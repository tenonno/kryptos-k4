use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const ENE_START: usize = 21;
const ENE_PT: &str = "EASTNORTHEAST";
const BC_START: usize = 63;
const BC_PT: &str = "BERLINCLOCK";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitModel {
    /// r_out(C) = r_in(P) + r_in(K) + d (mod N)  [shared PT+K input ranks, distinct arbitrary CT output]
    SplitCtOut,
    /// r_P(P) = r_C(C) - r_C(K) - d (mod N)      [historic ACA Quagmire IV: shared CT+K ranks, distinct PT]
    AcaQuag4PtOut,
}

impl SplitModel {
    fn from_str(s: &str) -> Self {
        match s {
            "split_ct_out" => SplitModel::SplitCtOut,
            "aca_quag4_pt_out" => SplitModel::AcaQuag4PtOut,
            _ => panic!("Unknown model: {}", s),
        }
    }
    fn as_str(&self) -> &'static str {
        match self {
            SplitModel::SplitCtOut => "split_ct_out",
            SplitModel::AcaQuag4PtOut => "aca_quag4_pt_out",
        }
    }
    /// Returns (out_ch, u_ch, v_ch, v_is_neg) such that r_out(out) = r_in(u) +/- r_in(v) + d.
    #[inline]
    fn canonical(&self, c: u8, p: u8, k: u8) -> (u8, u8, u8, bool) {
        match self {
            SplitModel::SplitCtOut => (c, p, k, false),
            SplitModel::AcaQuag4PtOut => (p, c, k, true),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EqTriple {
    c: u8,
    p: u8,
    k: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Status {
    Sat,
    Unsat,
    Unknown,
}

impl Status {
    fn as_str(&self) -> &'static str {
        match self {
            Status::Sat => "SAT",
            Status::Unsat => "UNSAT",
            Status::Unknown => "UNKNOWN",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Reason {
    SatWitness,
    F0EqOutCollision,
    F0OutInjCollision,
    F1InModPTriple,
    F1OutModPTriple,
    F2Mod2Inconsistent,
    F2Mod2Imbalanced,
    SExhausted,
    NodeLimit,
}

impl Reason {
    fn as_str(&self) -> &'static str {
        match self {
            Reason::SatWitness => "SAT_WITNESS",
            Reason::F0EqOutCollision => "F0_EQ_OUT_COLLISION",
            Reason::F0OutInjCollision => "F0_OUT_INJ_COLLISION",
            Reason::F1InModPTriple => "F1_IN_MODP_TRIPLE",
            Reason::F1OutModPTriple => "F1_OUT_MODP_TRIPLE",
            Reason::F2Mod2Inconsistent => "F2_MOD2_INCONSISTENT",
            Reason::F2Mod2Imbalanced => "F2_MOD2_IMBALANCED",
            Reason::SExhausted => "S_EXHAUSTED",
            Reason::NodeLimit => "UNKNOWN_NODE_LIMIT",
        }
    }
}

#[derive(Clone, Debug)]
struct SolveResult {
    status: Status,
    reason: Reason,
    active_vars: usize,
    distinct_out: usize,
    nullity_p: usize,
    nodes: u64,
    r_in: Option<Vec<u8>>,
    r_out: Option<Vec<u8>>,
}

#[inline]
fn inv_mod_p(a: u8, p: u8) -> u8 {
    let a = a % p;
    for x in 1..p {
        if ((a as u16 * x as u16) % p as u16) == 1 {
            return x;
        }
    }
    panic!("No inverse for {} mod {}", a, p);
}

#[inline]
fn add_mod(a: u8, b: u8, m: u8) -> u8 {
    let s = a + b;
    if s >= m { s - m } else { s }
}

#[inline]
fn sub_mod(a: u8, b: u8, m: u8) -> u8 {
    if a >= b { a - b } else { a + m - b }
}

struct Rng64(u64);
impl Rng64 {
    #[inline]
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn solve_gf2(rows: &[u32], m: usize) -> Option<u32> {
    let mut basis = [0u32; 27];
    let rhs_bit = 1u32 << m;
    for &orig in rows {
        let mut row = orig;
        while (row & (rhs_bit - 1)) != 0 {
            let col = row.trailing_zeros() as usize;
            if basis[col] != 0 {
                row ^= basis[col];
            } else {
                basis[col] = row;
                break;
            }
        }
        if (row & (rhs_bit - 1)) == 0 && (row & rhs_bit) != 0 {
            return None;
        }
    }
    let mut sol = 0u32;
    for col in (0..m).rev() {
        let row = basis[col];
        if row != 0 {
            let rhs = (row >> m) & 1;
            let higher = (row & !((1u32 << (col + 1)) - 1) & (rhs_bit - 1)) & sol;
            let val = rhs ^ (higher.count_ones() & 1);
            if val != 0 {
                sol |= 1u32 << col;
            }
        }
    }
    Some(sol)
}

fn analyze_gf2_rref(rows: &[u32], m: usize, p: u8) -> Result<Vec<u32>, Reason> {
    let mut mat: Vec<u32> = rows.to_vec();
    let rhs_bit = 1u32 << m;
    let mut pivot_row = 0usize;
    for col in 0..m {
        let bit = 1u32 << col;
        let mut found = None;
        for r in pivot_row..mat.len() {
            if (mat[r] & bit) != 0 {
                found = Some(r);
                break;
            }
        }
        if let Some(r) = found {
            mat.swap(pivot_row, r);
            let prow = mat[pivot_row];
            for r2 in 0..mat.len() {
                if r2 != pivot_row && (mat[r2] & bit) != 0 {
                    mat[r2] ^= prow;
                }
            }
            pivot_row += 1;
        }
    }
    let mut forced_0 = 0usize;
    let mut forced_1 = 0usize;
    for &row in &mat {
        let vars = row & (rhs_bit - 1);
        let rhs = (row & rhs_bit) != 0;
        if vars == 0 {
            if rhs {
                return Err(Reason::F2Mod2Inconsistent);
            }
        } else if vars.count_ones() == 1 {
            if rhs { forced_1 += 1; } else { forced_0 += 1; }
        }
    }
    if forced_0 > p as usize || forced_1 > p as usize {
        return Err(Reason::F2Mod2Imbalanced);
    }
    mat.truncate(pivot_row);
    Ok(mat)
}

fn extend_to_bijection(n: u8, active: &[u8], vals: &[u8]) -> Vec<u8> {
    let mut full = vec![255u8; n as usize];
    let mut used = [false; 32];
    for (&ch, &v) in active.iter().zip(vals.iter()) {
        full[ch as usize] = v;
        assert!(!used[v as usize], "Non-injective partial map!");
        used[v as usize] = true;
    }
    let mut nv = 0u8;
    for ch in 0..n as usize {
        if full[ch] == 255 {
            while used[nv as usize] {
                nv += 1;
            }
            full[ch] = nv;
            used[nv as usize] = true;
        }
    }
    full
}

fn verify_split_witness(eqs: &[EqTriple], model: SplitModel, n: u8, r_in: &[u8], r_out: &[u8]) -> bool {
    if r_in.len() != n as usize || r_out.len() != n as usize {
        return false;
    }
    let mut s1 = [false; 32];
    let mut s2 = [false; 32];
    for i in 0..n as usize {
        if r_in[i] >= n || r_out[i] >= n || s1[r_in[i] as usize] || s2[r_out[i] as usize] {
            return false;
        }
        s1[r_in[i] as usize] = true;
        s2[r_out[i] as usize] = true;
    }
    for &eq in eqs {
        let (out_ch, u_ch, v_ch, v_neg) = model.canonical(eq.c, eq.p, eq.k);
        let rhs = if v_neg {
            sub_mod(r_in[u_ch as usize], r_in[v_ch as usize], n)
        } else {
            add_mod(r_in[u_ch as usize], r_in[v_ch as usize], n)
        };
        if r_out[out_ch as usize] != rhs {
            return false;
        }
    }
    true
}

fn solve_split(
    eqs: &[EqTriple],
    model: SplitModel,
    p: u8,
    max_nodes: u64,
    rng_seed: u64,
) -> SolveResult {
    let n = 2 * p;
    if eqs.is_empty() {
        let id: Vec<u8> = (0..n).collect();
        return SolveResult {
            status: Status::Sat,
            reason: Reason::SatWitness,
            active_vars: 0,
            distinct_out: 0,
            nullity_p: 0,
            nodes: 0,
            r_in: Some(id.clone()),
            r_out: Some(id),
        };
    }

    // Group equations by out_ch: reps[out_ch] = first (u, v), diffs = list of ((u, v), (u0, v0))
    let mut rep_for_out: [Option<(u8, u8)>; 32] = [None; 32];
    let mut out_letters: Vec<u8> = Vec::new();
    let mut diff_pairs: Vec<(u8, u8, u8, u8)> = Vec::new(); // (u1, v1, u2, v2) meaning r(u1) +/- r(v1) = r(u2) +/- r(v2)
    let mut v_neg = false;

    for &eq in eqs {
        let (out_ch, u, v, neg) = model.canonical(eq.c, eq.p, eq.k);
        v_neg = neg;
        if let Some((u0, v0)) = rep_for_out[out_ch as usize] {
            // F0 Equal-out collision check
            if !neg {
                // r(u) + r(v) = r(u0) + r(v0)
                if (u == u0 && v != v0) || (u == v0 && v != u0) || (v == u0 && u != v0) || (v == v0 && u != u0) {
                    return SolveResult {
                        status: Status::Unsat,
                        reason: Reason::F0EqOutCollision,
                        active_vars: 0,
                        distinct_out: 0,
                        nullity_p: 0,
                        nodes: 0,
                        r_in: None,
                        r_out: None,
                    };
                }
            } else {
                // r(u) - r(v) = r(u0) - r(v0)
                if (u == u0 && v != v0) || (v == v0 && u != u0) || (u == v && u0 != v0) || (u != v && u0 == v0) {
                    return SolveResult {
                        status: Status::Unsat,
                        reason: Reason::F0EqOutCollision,
                        active_vars: 0,
                        distinct_out: 0,
                        nullity_p: 0,
                        nodes: 0,
                        r_in: None,
                        r_out: None,
                    };
                }
            }
            diff_pairs.push((u, v, u0, v0));
        } else {
            rep_for_out[out_ch as usize] = Some((u, v));
            out_letters.push(out_ch);
        }
    }

    // F0 Distinct-out output-injectivity check across ALL pairs of equations with different out_ch
    for i in 0..eqs.len() {
        let (o1, u1, v1, neg) = model.canonical(eqs[i].c, eqs[i].p, eqs[i].k);
        for j in (i + 1)..eqs.len() {
            let (o2, u2, v2, _) = model.canonical(eqs[j].c, eqs[j].p, eqs[j].k);
            if o1 != o2 {
                let same_expr = if !neg {
                    (u1 == u2 && v1 == v2) || (u1 == v2 && v1 == u2)
                } else {
                    (u1 == u2 && v1 == v2) || (u1 == v1 && u2 == v2)
                };
                if same_expr {
                    return SolveResult {
                        status: Status::Unsat,
                        reason: Reason::F0OutInjCollision,
                        active_vars: 0,
                        distinct_out: out_letters.len(),
                        nullity_p: 0,
                        nodes: 0,
                        r_in: None,
                        r_out: None,
                    };
                }
            }
        }
    }

    // Collect active input letters
    let mut letter_to_idx = [255u8; 32];
    let mut active_letters: Vec<u8> = Vec::with_capacity(n as usize);
    for &eq in eqs {
        let (_, u, v, _) = model.canonical(eq.c, eq.p, eq.k);
        for &ch in &[u, v] {
            if letter_to_idx[ch as usize] == 255 {
                letter_to_idx[ch as usize] = active_letters.len() as u8;
                active_letters.push(ch);
            }
        }
    }
    let m = active_letters.len();
    let n_out = out_letters.len();

    // Build linear system on r_in with translation gauge r_in[0] = 0 (100% sound!)
    let mut mat_p: Vec<Vec<u8>> = Vec::with_capacity(diff_pairs.len() + 1);
    let mut base_gf2_rows: Vec<u32> = Vec::with_capacity(diff_pairs.len() + 1);

    // Gauge row: r_in[0] = 0
    let mut g_row = vec![0u8; m];
    g_row[0] = 1;
    mat_p.push(g_row);
    base_gf2_rows.push(1u32 << 0);

    for &(u1, v1, u2, v2) in &diff_pairs {
        let iu1 = letter_to_idx[u1 as usize] as usize;
        let iv1 = letter_to_idx[v1 as usize] as usize;
        let iu2 = letter_to_idx[u2 as usize] as usize;
        let iv2 = letter_to_idx[v2 as usize] as usize;
        let mut row_p = vec![0u8; m];
        row_p[iu1] = add_mod(row_p[iu1], 1, p);
        if v_neg {
            row_p[iv1] = sub_mod(row_p[iv1], 1, p);
            row_p[iu2] = sub_mod(row_p[iu2], 1, p);
            row_p[iv2] = add_mod(row_p[iv2], 1, p);
        } else {
            row_p[iv1] = add_mod(row_p[iv1], 1, p);
            row_p[iu2] = sub_mod(row_p[iu2], 1, p);
            row_p[iv2] = sub_mod(row_p[iv2], 1, p);
        }
        mat_p.push(row_p);

        let row_2 = (1u32 << iu1) ^ (1u32 << iv1) ^ (1u32 << iu2) ^ (1u32 << iv2);
        if row_2 != 0 {
            base_gf2_rows.push(row_2);
        }
    }

    // Stage F1: RREF over F_p
    let mut pivot_cols: Vec<usize> = Vec::new();
    let mut is_pivot = vec![false; m];
    let mut pivot_row = 0usize;
    for col in 0..m {
        let mut found = None;
        for r in pivot_row..mat_p.len() {
            if mat_p[r][col] != 0 {
                found = Some(r);
                break;
            }
        }
        if let Some(r) = found {
            mat_p.swap(pivot_row, r);
            let inv = inv_mod_p(mat_p[pivot_row][col], p);
            for j in col..m {
                mat_p[pivot_row][j] = ((mat_p[pivot_row][j] as u16 * inv as u16) % p as u16) as u8;
            }
            for r2 in 0..mat_p.len() {
                if r2 != pivot_row && mat_p[r2][col] != 0 {
                    let factor = mat_p[r2][col];
                    for j in col..m {
                        let sub = ((factor as u16 * mat_p[pivot_row][j] as u16) % p as u16) as u8;
                        mat_p[r2][j] = sub_mod(mat_p[r2][j], sub, p);
                    }
                }
            }
            pivot_cols.push(col);
            is_pivot[col] = true;
            pivot_row += 1;
        }
    }
    let free_cols: Vec<usize> = (0..m).filter(|&c| !is_pivot[c]).collect();
    let k = free_cols.len();

    let mut expr: Vec<Vec<u8>> = vec![vec![0u8; k]; m];
    for (fi, &fc) in free_cols.iter().enumerate() {
        expr[fc][fi] = 1;
    }
    for (r, &pc) in pivot_cols.iter().enumerate() {
        for (fi, &fc) in free_cols.iter().enumerate() {
            let val = mat_p[r][fc];
            expr[pc][fi] = if val == 0 { 0 } else { p - val };
        }
    }

    // F1 input-letter identical expression check
    let mut forced_gf2_rows = base_gf2_rows.clone();
    let rhs_bit = 1u32 << m;
    let mut visited = vec![false; m];
    for i in 0..m {
        if visited[i] { continue; }
        let mut group = vec![i];
        visited[i] = true;
        for j in (i + 1)..m {
            if !visited[j] && expr[i] == expr[j] {
                visited[j] = true;
                group.push(j);
            }
        }
        if group.len() >= 3 {
            return SolveResult {
                status: Status::Unsat,
                reason: Reason::F1InModPTriple,
                active_vars: m,
                distinct_out: n_out,
                nullity_p: k,
                nodes: 0,
                r_in: None,
                r_out: None,
            };
        }
        if group.len() == 2 {
            forced_gf2_rows.push((1u32 << group[0]) | (1u32 << group[1]) | rhs_bit);
        }
    }

    // F1 output-sum expression check for distinct out_letters
    let mut out_uv_idx: Vec<(usize, usize)> = Vec::with_capacity(n_out);
    let mut out_expr: Vec<Vec<u8>> = Vec::with_capacity(n_out);
    for &och in &out_letters {
        let (u, v) = rep_for_out[och as usize].unwrap();
        let iu = letter_to_idx[u as usize] as usize;
        let iv = letter_to_idx[v as usize] as usize;
        out_uv_idx.push((iu, iv));
        let mut ovec = vec![0u8; k];
        for j in 0..k {
            ovec[j] = if v_neg {
                sub_mod(expr[iu][j], expr[iv][j], p)
            } else {
                add_mod(expr[iu][j], expr[iv][j], p)
            };
        }
        out_expr.push(ovec);
    }

    let mut vis_out = vec![false; n_out];
    for i in 0..n_out {
        if vis_out[i] { continue; }
        let mut group = vec![i];
        vis_out[i] = true;
        for j in (i + 1)..n_out {
            if !vis_out[j] && out_expr[i] == out_expr[j] {
                vis_out[j] = true;
                group.push(j);
            }
        }
        if group.len() >= 3 {
            return SolveResult {
                status: Status::Unsat,
                reason: Reason::F1OutModPTriple,
                active_vars: m,
                distinct_out: n_out,
                nullity_p: k,
                nodes: 0,
                r_in: None,
                r_out: None,
            };
        }
        if group.len() == 2 {
            let (iu1, iv1) = out_uv_idx[group[0]];
            let (iu2, iv2) = out_uv_idx[group[1]];
            let row = (1u32 << iu1) ^ (1u32 << iv1) ^ (1u32 << iu2) ^ (1u32 << iv2) ^ rhs_bit;
            forced_gf2_rows.push(row);
        }
    }

    // Stage F2: GF(2) RREF
    let reduced_gf2 = match analyze_gf2_rref(&forced_gf2_rows, m, p) {
        Ok(mat) => mat,
        Err(reason) => {
            return SolveResult {
                status: Status::Unsat,
                reason,
                active_vars: m,
                distinct_out: n_out,
                nullity_p: k,
                nodes: 0,
                r_in: None,
                r_out: None,
            };
        }
    };

    // Order free columns greedily for early pruning
    let mut col_order: Vec<usize> = Vec::with_capacity(k);
    let mut col_used = vec![false; k];
    let mut rem_deps: Vec<usize> = (0..m).map(|v| expr[v].iter().filter(|&&c| c != 0).count()).collect();
    for _ in 0..k {
        let mut best_c = 0usize;
        let mut best_score = (0usize, 0usize);
        let mut first = true;
        for c in 0..k {
            if col_used[c] { continue; }
            let mut nr = 0usize;
            let mut deg = 0usize;
            for v in 0..m {
                if expr[v][c] != 0 {
                    deg += 1;
                    if rem_deps[v] == 1 { nr += 1; }
                }
            }
            let sc = (nr, deg);
            if first || sc > best_score {
                first = false;
                best_score = sc;
                best_c = c;
            }
        }
        col_used[best_c] = true;
        col_order.push(best_c);
        for v in 0..m {
            if expr[v][best_c] != 0 { rem_deps[v] -= 1; }
        }
    }

    let mut expr_ord: Vec<Vec<u8>> = vec![vec![0u8; k]; m];
    for v in 0..m {
        for (nj, &oj) in col_order.iter().enumerate() {
            expr_ord[v][nj] = expr[v][oj];
        }
    }

    let mut ready_const: Vec<usize> = Vec::new();
    let mut ready_at: Vec<Vec<usize>> = vec![Vec::new(); k];
    for v in 0..m {
        let mut last = None;
        for j in 0..k {
            if expr_ord[v][j] != 0 { last = Some(j); }
        }
        match last {
            None => ready_const.push(v),
            Some(j) => ready_at[j].push(v),
        }
    }

    let mut count_mod_p = [0u8; 16];
    let mut r_p = [0u8; 32];
    for &v in &ready_const {
        r_p[v] = 0;
        count_mod_p[0] += 1;
        if count_mod_p[0] > 2 {
            return SolveResult {
                status: Status::Unsat,
                reason: Reason::F1InModPTriple,
                active_vars: m,
                distinct_out: n_out,
                nullity_p: k,
                nodes: 0,
                r_in: None,
                r_out: None,
            };
        }
    }

    let mut val_orders: Vec<Vec<u8>> = Vec::with_capacity(k);
    let mut rng = Rng64(if rng_seed == 0 { 0x123456789ABCDEF1 } else { rng_seed });
    for _ in 0..k {
        let mut vals: Vec<u8> = (0..p).collect();
        if rng_seed != 0 {
            for i in (1..vals.len()).rev() {
                let j = (rng.next() as usize) % (i + 1);
                vals.swap(i, j);
            }
        }
        val_orders.push(vals);
    }

    struct Ctx<'a> {
        m: usize,
        p: u8,
        n: u8,
        k: usize,
        v_neg: bool,
        active_letters: &'a [u8],
        out_letters: &'a [u8],
        out_uv_idx: &'a [(usize, usize)],
        eqs: &'a [EqTriple],
        model: SplitModel,
        expr_ord: &'a [Vec<u8>],
        ready_at: &'a [Vec<usize>],
        reduced_gf2: &'a [u32],
        val_orders: &'a [Vec<u8>],
        rng_seed: u64,
        max_nodes: u64,
        nodes: u64,
        hit_limit: bool,
        f_vals: [u8; 32],
        r_p: [u8; 32],
        count_mod_p: [u8; 16],
        found: Option<(Vec<u8>, Vec<u8>)>,
        gf2_buf: Vec<u32>,
    }

    fn dfs(ctx: &mut Ctx, depth: usize, nonzero_seen: bool) {
        if ctx.found.is_some() || ctx.hit_limit {
            return;
        }
        if depth == ctx.k {
            // Check output-sum mod-p counts <= 2
            let mut out_cnt = [0u8; 16];
            let mut out_first = [255u8; 16];
            ctx.gf2_buf.clear();
            ctx.gf2_buf.extend_from_slice(ctx.reduced_gf2);
            let rhs_bit = 1u32 << ctx.m;

            // Input-letter mod-p collisions
            let mut in_first = [255u8; 16];
            for v in 0..ctx.m {
                let res = ctx.r_p[v] as usize;
                if in_first[res] == 255 {
                    in_first[res] = v as u8;
                } else {
                    let u = in_first[res] as usize;
                    ctx.gf2_buf.push((1u32 << u) | (1u32 << v) | rhs_bit);
                }
            }

            // Output-sum mod-p collisions
            for (oi, &(iu, iv)) in ctx.out_uv_idx.iter().enumerate() {
                let s_p = if ctx.v_neg {
                    sub_mod(ctx.r_p[iu], ctx.r_p[iv], ctx.p)
                } else {
                    add_mod(ctx.r_p[iu], ctx.r_p[iv], ctx.p)
                } as usize;
                out_cnt[s_p] += 1;
                if out_cnt[s_p] > 2 {
                    return;
                }
                if out_first[s_p] == 255 {
                    out_first[s_p] = oi as u8;
                } else {
                    let oi0 = out_first[s_p] as usize;
                    let (iu0, iv0) = ctx.out_uv_idx[oi0];
                    let row = (1u32 << iu) ^ (1u32 << iv) ^ (1u32 << iu0) ^ (1u32 << iv0) ^ rhs_bit;
                    ctx.gf2_buf.push(row);
                }
            }

            if let Some(sol_2) = solve_gf2(&ctx.gf2_buf, ctx.m) {
                let mut r_in_v = vec![0u8; ctx.m];
                for v in 0..ctx.m {
                    let bit2 = ((sol_2 >> v) & 1) as u8;
                    let rp = ctx.r_p[v];
                    r_in_v[v] = if (rp & 1) == bit2 { rp } else { rp + ctx.p };
                }
                let full_in = extend_to_bijection(ctx.n, ctx.active_letters, &r_in_v);
                let mut out_vals = Vec::with_capacity(ctx.out_letters.len());
                for &(iu, iv) in ctx.out_uv_idx {
                    let val = if ctx.v_neg {
                        sub_mod(r_in_v[iu], r_in_v[iv], ctx.n)
                    } else {
                        add_mod(r_in_v[iu], r_in_v[iv], ctx.n)
                    };
                    out_vals.push(val);
                }
                let full_out = extend_to_bijection(ctx.n, ctx.out_letters, &out_vals);
                assert!(
                    verify_split_witness(ctx.eqs, ctx.model, ctx.n, &full_in, &full_out),
                    "Internal error: split witness failed verification!"
                );
                ctx.found = Some((full_in, full_out));
            }
            return;
        }

        let small: [u8; 2] = if ctx.rng_seed != 0 && (ctx.val_orders[depth][0] & 1) == 1 {
            [1, 0]
        } else {
            [0, 1]
        };
        let slice: &[u8] = if !nonzero_seen { &small } else { &ctx.val_orders[depth] };

        for &val in slice {
            if ctx.nodes >= ctx.max_nodes {
                ctx.hit_limit = true;
                return;
            }
            ctx.nodes += 1;
            ctx.f_vals[depth] = val;

            let mut ok = true;
            let mut assigned = 0usize;
            for &v in &ctx.ready_at[depth] {
                let mut sum = 0u16;
                let row = &ctx.expr_ord[v];
                for j in 0..=depth {
                    sum += row[j] as u16 * ctx.f_vals[j] as u16;
                }
                let rp = (sum % ctx.p as u16) as u8;
                ctx.r_p[v] = rp;
                ctx.count_mod_p[rp as usize] += 1;
                assigned += 1;
                if ctx.count_mod_p[rp as usize] > 2 {
                    ok = false;
                    break;
                }
            }
            if ok {
                dfs(ctx, depth + 1, nonzero_seen || val != 0);
            }
            for &v in &ctx.ready_at[depth][..assigned] {
                ctx.count_mod_p[ctx.r_p[v] as usize] -= 1;
            }
            if ctx.found.is_some() || ctx.hit_limit {
                return;
            }
        }
    }

    let mut ctx = Ctx {
        m,
        p,
        n,
        k,
        v_neg,
        active_letters: &active_letters,
        out_letters: &out_letters,
        out_uv_idx: &out_uv_idx,
        eqs,
        model,
        expr_ord: &expr_ord,
        ready_at: &ready_at,
        reduced_gf2: &reduced_gf2,
        val_orders: &val_orders,
        rng_seed,
        max_nodes,
        nodes: 0,
        hit_limit: false,
        f_vals: [0u8; 32],
        r_p,
        count_mod_p,
        found: None,
        gf2_buf: Vec::with_capacity(reduced_gf2.len() + 32),
    };

    dfs(&mut ctx, 0, false);

    if let Some((rin, rout)) = ctx.found {
        SolveResult {
            status: Status::Sat,
            reason: Reason::SatWitness,
            active_vars: m,
            distinct_out: n_out,
            nullity_p: k,
            nodes: ctx.nodes,
            r_in: Some(rin),
            r_out: Some(rout),
        }
    } else if ctx.hit_limit {
        SolveResult {
            status: Status::Unknown,
            reason: Reason::NodeLimit,
            active_vars: m,
            distinct_out: n_out,
            nullity_p: k,
            nodes: ctx.nodes,
            r_in: None,
            r_out: None,
        }
    } else {
        SolveResult {
            status: Status::Unsat,
            reason: Reason::SExhausted,
            active_vars: m,
            distinct_out: n_out,
            nullity_p: k,
            nodes: ctx.nodes,
            r_in: None,
            r_out: None,
        }
    }
}

fn r_to_alpha(r: &[u8]) -> String {
    let mut inv = vec![b'?'; r.len()];
    for (ch, &rk) in r.iter().enumerate() {
        inv[rk as usize] = b'A' + ch as u8;
    }
    String::from_utf8(inv).unwrap()
}

fn str_to_az(s: &str) -> Vec<u8> {
    s.bytes().filter(|b| b.is_ascii_alphabetic()).map(|b| b.to_ascii_uppercase() - b'A').collect()
}

fn shuffle_ct(ct: &[u8], seed: u64) -> Vec<u8> {
    let mut out = ct.to_vec();
    let mut rng = Rng64(seed ^ 0x9E3779B97F4A7C15);
    for i in (1..out.len()).rev() {
        let j = (rng.next() as usize) % (i + 1);
        out.swap(i, j);
    }
    out
}

/// Independent N=6 (composite 2*3) exhaustive brute-force oracle over all 6!=720 r_in permutations.
fn cmd_verify_small() {
    let n = 6u8;
    let p = 3u8;
    let mut rng = Rng64(2026120755);

    let brute_force = |eqs: &[EqTriple], model: SplitModel| -> bool {
        let mut perm: Vec<u8> = (0..n).collect();
        loop {
            let mut out_val = [255u8; 8];
            let mut used_val = [false; 8];
            let mut ok = true;
            for &eq in eqs {
                let (o, u, v, neg) = model.canonical(eq.c, eq.p, eq.k);
                let s = if neg {
                    sub_mod(perm[u as usize], perm[v as usize], n)
                } else {
                    add_mod(perm[u as usize], perm[v as usize], n)
                };
                if out_val[o as usize] == 255 {
                    if used_val[s as usize] {
                        ok = false;
                        break;
                    }
                    out_val[o as usize] = s;
                    used_val[s as usize] = true;
                } else if out_val[o as usize] != s {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
            let mut i = (n as usize) - 1;
            while i > 0 && perm[i - 1] >= perm[i] { i -= 1; }
            if i == 0 { break; }
            let mut j = (n as usize) - 1;
            while perm[j] <= perm[i - 1] { j -= 1; }
            perm.swap(i - 1, j);
            perm[i..].reverse();
        }
        false
    };

    let mut total = 0usize;
    let mut sat = 0usize;
    let mut unsat = 0usize;
    for model in [SplitModel::SplitCtOut, SplitModel::AcaQuag4PtOut] {
        for trial in 0..150 {
            let num_eq = 5 + (trial % 5);
            let eqs: Vec<EqTriple> = (0..num_eq)
                .map(|_| EqTriple {
                    c: (rng.next() % n as u64) as u8,
                    p: (rng.next() % n as u64) as u8,
                    k: (rng.next() % n as u64) as u8,
                })
                .collect();
            let bf = brute_force(&eqs, model);
            let res = solve_split(&eqs, model, p, 1_000_000, 0);
            assert_ne!(res.status, Status::Unknown);
            let got = res.status == Status::Sat;
            assert_eq!(bf, got, "N=6 split mismatch on {:?} trial {}", model, trial);
            if got { sat += 1; } else { unsat += 1; }
            total += 1;
        }
    }
    println!("{{\"oracle_n\":6,\"total\":{},\"sat\":{},\"unsat\":{},\"status\":\"PASS\"}}", total, sat, unsat);
}

fn cmd_solve_batch(args: &[String]) {
    let mut max_nodes: u64 = 200_000;
    let mut rng_seed: u64 = 12345;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-nodes" => { i += 1; max_nodes = args[i].parse().unwrap(); }
            "--seed" => { i += 1; rng_seed = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for (idx, line) in BufReader::new(stdin.lock()).lines().enumerate() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        let p: u8 = parts[0].parse().unwrap();
        let model = SplitModel::from_str(parts[1]);
        let mut eqs = Vec::new();
        if parts.len() > 2 {
            for item in parts[2].split(';') {
                if item.is_empty() { continue; }
                let nums: Vec<u8> = item.split(',').map(|x| x.parse().unwrap()).collect();
                eqs.push(EqTriple { c: nums[0], p: nums[1], k: nums[2] });
            }
        }
        let seed = if rng_seed == 0 { 0 } else { rng_seed.wrapping_add(idx as u64 * 9176) };
        let res = solve_split(&eqs, model, p, max_nodes, seed);
        let ain = res.r_in.as_ref().map(|r| format!("\"{}\"", r_to_alpha(r))).unwrap_or_else(|| "null".to_string());
        let aout = res.r_out.as_ref().map(|r| format!("\"{}\"", r_to_alpha(r))).unwrap_or_else(|| "null".to_string());
        writeln!(
            out,
            "{{\"status\":\"{}\",\"reason\":\"{}\",\"active_vars\":{},\"distinct_out\":{},\"nullity_p\":{},\"nodes\":{},\"alpha_in\":{},\"alpha_out\":{}}}",
            res.status.as_str(), res.reason.as_str(), res.active_vars, res.distinct_out, res.nullity_p, res.nodes, ain, aout
        ).unwrap();
    }
    out.flush().unwrap();
}

fn cmd_scan_windows(args: &[String]) {
    let mut text_path = String::new();
    let mut model = SplitModel::SplitCtOut;
    let mut start_off: usize = 0;
    let mut end_off: usize = usize::MAX;
    let mut max_nodes: u64 = 50_000;
    let mut threads: usize = 2;
    let mut shuffle_seed: Option<u64> = None;
    let mut use_ene = true;
    let mut use_bc = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--text" => { i += 1; text_path = args[i].clone(); }
            "--model" => { i += 1; model = SplitModel::from_str(&args[i]); }
            "--start" => { i += 1; start_off = args[i].parse().unwrap(); }
            "--end" => { i += 1; end_off = args[i].parse().unwrap(); }
            "--max-nodes" => { i += 1; max_nodes = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().min(2).max(1); }
            "--shuffle-seed" => { i += 1; shuffle_seed = Some(args[i].parse().unwrap()); }
            "--bc-only" => { use_ene = false; use_bc = true; }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut raw = String::new();
    File::open(&text_path).expect("open text").read_to_string(&mut raw).expect("read text");
    let text = Arc::new(str_to_az(&raw));
    let actual_end = end_off.min(text.len() - 96);
    let actual_start = start_off.min(actual_end);
    let n_win = actual_end - actual_start;

    let mut ct = str_to_az(K4_CT);
    if let Some(seed) = shuffle_seed {
        ct = shuffle_ct(&ct, seed);
    }
    let mut cribs = Vec::new();
    if use_ene {
        for (idx, p) in str_to_az(ENE_PT).into_iter().enumerate() {
            cribs.push((ENE_START + idx, ct[ENE_START + idx], p));
        }
    }
    if use_bc {
        for (idx, p) in str_to_az(BC_PT).into_iter().enumerate() {
            cribs.push((BC_START + idx, ct[BC_START + idx], p));
        }
    }
    let cribs = Arc::new(cribs);
    let next_idx = Arc::new(AtomicUsize::new(actual_start));

    #[derive(Default)]
    struct Stats {
        sat: usize,
        unsat: usize,
        unknown: usize,
        f0_eq: usize,
        f0_inj: usize,
        f1_in: usize,
        f1_out: usize,
        f2_inc: usize,
        f2_imb: usize,
        s_exh: usize,
        unk_nl: usize,
        total_nodes: u64,
        sat_sample: Vec<(usize, String, String, usize, usize, u64)>,
    }
    let global = Arc::new(Mutex::new(Stats::default()));
    let t0 = Instant::now();

    let mut handles = Vec::new();
    for _ in 0..threads {
        let text = Arc::clone(&text);
        let cribs = Arc::clone(&cribs);
        let next_idx = Arc::clone(&next_idx);
        let global = Arc::clone(&global);
        handles.push(thread::spawn(move || {
            let mut local = Stats::default();
            let mut eqs = Vec::with_capacity(cribs.len());
            loop {
                let off = next_idx.fetch_add(1, Ordering::Relaxed);
                if off >= actual_end { break; }
                eqs.clear();
                for &(pos, c_ch, p_ch) in cribs.iter() {
                    eqs.push(EqTriple { c: c_ch, p: p_ch, k: text[off + pos] });
                }
                let seed = ((off as u64).wrapping_mul(1000003)) ^ 0xA5A5A5A5;
                let res = solve_split(&eqs, model, 13, max_nodes, seed);
                local.total_nodes += res.nodes;
                match res.status {
                    Status::Sat => {
                        local.sat += 1;
                        if local.sat_sample.len() < 10 {
                            local.sat_sample.push((
                                off,
                                r_to_alpha(res.r_in.as_ref().unwrap()),
                                r_to_alpha(res.r_out.as_ref().unwrap()),
                                res.active_vars,
                                res.nullity_p,
                                res.nodes,
                            ));
                        }
                    }
                    Status::Unsat => local.unsat += 1,
                    Status::Unknown => local.unknown += 1,
                }
                match res.reason {
                    Reason::SatWitness => {}
                    Reason::F0EqOutCollision => local.f0_eq += 1,
                    Reason::F0OutInjCollision => local.f0_inj += 1,
                    Reason::F1InModPTriple => local.f1_in += 1,
                    Reason::F1OutModPTriple => local.f1_out += 1,
                    Reason::F2Mod2Inconsistent => local.f2_inc += 1,
                    Reason::F2Mod2Imbalanced => local.f2_imb += 1,
                    Reason::SExhausted => local.s_exh += 1,
                    Reason::NodeLimit => local.unk_nl += 1,
                }
            }
            let mut g = global.lock().unwrap();
            g.sat += local.sat;
            g.unsat += local.unsat;
            g.unknown += local.unknown;
            g.f0_eq += local.f0_eq;
            g.f0_inj += local.f0_inj;
            g.f1_in += local.f1_in;
            g.f1_out += local.f1_out;
            g.f2_inc += local.f2_inc;
            g.f2_imb += local.f2_imb;
            g.s_exh += local.s_exh;
            g.unk_nl += local.unk_nl;
            g.total_nodes += local.total_nodes;
            g.sat_sample.extend(local.sat_sample);
        }));
    }
    for h in handles { h.join().unwrap(); }
    let elapsed = t0.elapsed().as_secs_f64();
    let mut g = global.lock().unwrap();
    g.sat_sample.sort_by_key(|x| x.0);

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"model\": \"{}\", \"use_ene\": {}, \"use_bc\": {},\n", model.as_str(), use_ene, use_bc));
    json.push_str(&format!("  \"start\": {}, \"end\": {}, \"windows\": {}, \"elapsed_sec\": {:.4},\n", actual_start, actual_end, n_win, elapsed));
    json.push_str(&format!("  \"sat\": {}, \"unsat\": {}, \"unknown\": {}, \"total_nodes\": {},\n", g.sat, g.unsat, g.unknown, g.total_nodes));
    json.push_str(&format!(
        "  \"reasons\": {{\"F0_EQ_OUT_COLLISION\":{},\"F0_OUT_INJ_COLLISION\":{},\"F1_IN_MODP_TRIPLE\":{},\"F1_OUT_MODP_TRIPLE\":{},\"F2_MOD2_INCONSISTENT\":{},\"F2_MOD2_IMBALANCED\":{},\"S_EXHAUSTED\":{},\"UNKNOWN_NODE_LIMIT\":{}}},\n",
        g.f0_eq, g.f0_inj, g.f1_in, g.f1_out, g.f2_inc, g.f2_imb, g.s_exh, g.unk_nl
    ));
    json.push_str("  \"sat_sample\": [");
    for (idx, (off, ain, aout, av, np, nd)) in g.sat_sample.iter().take(10).enumerate() {
        if idx > 0 { json.push(','); }
        json.push_str(&format!(
            "{{\"offset\":{},\"alpha_in\":\"{}\",\"alpha_out\":\"{}\",\"active_vars\":{},\"nullity_p\":{},\"nodes\":{}}}",
            off, ain, aout, av, np, nd
        ));
    }
    json.push_str("]\n}\n");
    print!("{}", json);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: split_table_solver <verify-small|solve-batch|scan-windows> [args...]");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "verify-small" => cmd_verify_small(),
        "solve-batch" => cmd_solve_batch(&args[2..]),
        "scan-windows" => cmd_scan_windows(&args[2..]),
        other => { eprintln!("Unknown command: {}", other); std::process::exit(1); }
    }
}
