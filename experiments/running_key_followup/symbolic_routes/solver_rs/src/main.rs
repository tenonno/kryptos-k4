use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const CRIB_PT: &str = "EASTNORTHEASTBERLINCLOCK"; // 13 ENE (21..33) + 11 BC (63..73) = 24 chars

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SignMode {
    Vig,  // r(C) - r(P) - r(K) = d (K1/K2 primary)
    Beau, // r(K) - r(C) - r(P) = d
    Var,  // r(P) - r(C) - r(K) = d
}

impl SignMode {
    fn from_str(s: &str) -> Self {
        match s {
            "vig" | "vigenere" => SignMode::Vig,
            "beau" | "beaufort" => SignMode::Beau,
            "var" | "variant" => SignMode::Var,
            _ => panic!("Unknown sign mode: {}", s),
        }
    }
    fn as_str(&self) -> &'static str {
        match self {
            SignMode::Vig => "vig",
            SignMode::Beau => "beau",
            SignMode::Var => "var",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EqTriple {
    c: u8,
    p: u8,
    k: u8,
}

#[inline]
fn canonical_triple(eq: EqTriple, mode: SignMode) -> (u8, u8, u8) {
    match mode {
        SignMode::Vig => (eq.c, eq.p, eq.k),
        SignMode::Beau => (eq.k, eq.c, eq.p),
        SignMode::Var => (eq.p, eq.c, eq.k),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Reason {
    SatWitness,
    F0DoubleZero,
    F0PairCollision,
    F1ModPTripleCollision,
    F2Mod2Inconsistent,
    F2Mod2Imbalanced,
    SExhausted,
    NodeLimit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Status {
    Sat,
    Unsat,
    Unknown,
}

#[derive(Clone, Debug)]
struct SolveResult {
    status: Status,
    reason: Reason,
    active_vars: usize,
    nullity_p: usize,
    nodes: u64,
    witness_r: Option<Vec<u8>>,
    distinct_witnesses: Vec<Vec<u8>>,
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

fn analyze_gf2_rref(rows: &[u32], m: usize, p: u8) -> Result<(usize, Vec<u32>), Reason> {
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
            if rhs {
                forced_1 += 1;
            } else {
                forced_0 += 1;
            }
        }
    }
    if forced_0 > p as usize || forced_1 > p as usize {
        return Err(Reason::F2Mod2Imbalanced);
    }
    mat.truncate(pivot_row);
    Ok((pivot_row, mat))
}

fn verify_witness(eqs: &[EqTriple], mode: SignMode, n: u8, r: &[u8]) -> bool {
    if r.len() != n as usize {
        return false;
    }
    let mut seen = [false; 32];
    for &v in r {
        if v >= n || seen[v as usize] {
            return false;
        }
        seen[v as usize] = true;
    }
    for &eq in eqs {
        let (a, b, c) = canonical_triple(eq, mode);
        if r[a as usize] != add_mod(r[b as usize], r[c as usize], n) {
            return false;
        }
    }
    true
}

fn extend_to_full_bijection(n: u8, active_letters: &[u8], r_v: &[u8]) -> Vec<u8> {
    let mut full = vec![255u8; n as usize];
    let mut used = [false; 32];
    for (&ch, &val) in active_letters.iter().zip(r_v.iter()) {
        full[ch as usize] = val;
        assert!(!used[val as usize], "Non-injective partial assignment!");
        used[val as usize] = true;
    }
    let mut next_val = 0u8;
    for ch in 0..n as usize {
        if full[ch] == 255 {
            while used[next_val as usize] {
                next_val += 1;
            }
            full[ch] = next_val;
            used[next_val as usize] = true;
        }
    }
    full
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

/// Exact CRT + F_p/F_2 RREF + projective symmetry-breaking solver (identical verified core as symbolic_table).
fn solve_exact(
    eqs: &[EqTriple],
    mode: SignMode,
    p: u8,
    max_nodes: u64,
    max_witnesses: usize,
    rng_seed: u64,
) -> SolveResult {
    let n = 2 * p;
    let mut forced_zero: Option<u8> = None;
    let mut triples: Vec<(u8, u8, u8)> = Vec::with_capacity(eqs.len());
    for &eq in eqs {
        let (a, b, c) = canonical_triple(eq, mode);
        if a == b {
            if let Some(z) = forced_zero {
                if z != c {
                    return SolveResult {
                        status: Status::Unsat,
                        reason: Reason::F0DoubleZero,
                        active_vars: 0,
                        nullity_p: 0,
                        nodes: 0,
                        witness_r: None,
                        distinct_witnesses: vec![],
                    };
                }
            } else {
                forced_zero = Some(c);
            }
        }
        if a == c {
            if let Some(z) = forced_zero {
                if z != b {
                    return SolveResult {
                        status: Status::Unsat,
                        reason: Reason::F0DoubleZero,
                        active_vars: 0,
                        nullity_p: 0,
                        nodes: 0,
                        witness_r: None,
                        distinct_witnesses: vec![],
                    };
                }
            } else {
                forced_zero = Some(b);
            }
        }
        let (b_lo, b_hi) = if b <= c { (b, c) } else { (c, b) };
        for &(a2, b2, c2) in &triples {
            let (b2_lo, b2_hi) = if b2 <= c2 { (b2, c2) } else { (c2, b2) };
            if b_lo == b2_lo && b_hi == b2_hi && a != a2 {
                return SolveResult {
                    status: Status::Unsat,
                    reason: Reason::F0PairCollision,
                    active_vars: 0,
                    nullity_p: 0,
                    nodes: 0,
                    witness_r: None,
                    distinct_witnesses: vec![],
                };
            }
            if a == a2
                && (b == b2 && c != c2
                    || b == c2 && c != b2
                    || c == b2 && b != c2
                    || c == c2 && b != b2)
            {
                return SolveResult {
                    status: Status::Unsat,
                    reason: Reason::F0PairCollision,
                    active_vars: 0,
                    nullity_p: 0,
                    nodes: 0,
                    witness_r: None,
                    distinct_witnesses: vec![],
                };
            }
        }
        triples.push((a, b, c));
    }

    let mut letter_to_idx = [255u8; 32];
    let mut active_letters: Vec<u8> = Vec::with_capacity(n as usize);
    for &(a, b, c) in &triples {
        for &ch in &[a, b, c] {
            if letter_to_idx[ch as usize] == 255 {
                letter_to_idx[ch as usize] = active_letters.len() as u8;
                active_letters.push(ch);
            }
        }
    }
    let m = active_letters.len();
    if m == 0 {
        let w: Vec<u8> = (0..n).collect();
        return SolveResult {
            status: Status::Sat,
            reason: Reason::SatWitness,
            active_vars: 0,
            nullity_p: 0,
            nodes: 0,
            witness_r: Some(w.clone()),
            distinct_witnesses: vec![w],
        };
    }

    let mut mat_p: Vec<Vec<u8>> = Vec::with_capacity(triples.len());
    let mut base_gf2_rows: Vec<u32> = Vec::with_capacity(triples.len());
    for &(a, b, c) in &triples {
        let ia = letter_to_idx[a as usize] as usize;
        let ib = letter_to_idx[b as usize] as usize;
        let ic = letter_to_idx[c as usize] as usize;
        let mut row_p = vec![0u8; m];
        row_p[ia] = add_mod(row_p[ia], 1, p);
        row_p[ib] = sub_mod(row_p[ib], 1, p);
        row_p[ic] = sub_mod(row_p[ic], 1, p);
        mat_p.push(row_p);

        let mut row_2 = 0u32;
        row_2 ^= 1u32 << ia;
        row_2 ^= 1u32 << ib;
        row_2 ^= 1u32 << ic;
        if row_2 != 0 {
            base_gf2_rows.push(row_2);
        }
    }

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

    let mut forced_diff_pairs: Vec<(usize, usize)> = Vec::new();
    let mut visited = vec![false; m];
    for i in 0..m {
        if visited[i] {
            continue;
        }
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
                reason: Reason::F1ModPTripleCollision,
                active_vars: m,
                nullity_p: k,
                nodes: 0,
                witness_r: None,
                distinct_witnesses: vec![],
            };
        }
        if group.len() == 2 {
            forced_diff_pairs.push((group[0], group[1]));
        }
    }

    let rhs_bit = 1u32 << m;
    let mut gf2_rows_with_forced = base_gf2_rows.clone();
    for &(a, b) in &forced_diff_pairs {
        gf2_rows_with_forced.push((1u32 << a) | (1u32 << b) | rhs_bit);
    }
    let (_, reduced_gf2) = match analyze_gf2_rref(&gf2_rows_with_forced, m, p) {
        Ok(res) => res,
        Err(reason) => {
            return SolveResult {
                status: Status::Unsat,
                reason,
                active_vars: m,
                nullity_p: k,
                nodes: 0,
                witness_r: None,
                distinct_witnesses: vec![],
            };
        }
    };

    let mut col_order: Vec<usize> = Vec::with_capacity(k);
    let mut col_used = vec![false; k];
    let mut remaining_deps: Vec<usize> = (0..m)
        .map(|v| expr[v].iter().filter(|&&c| c != 0).count())
        .collect();
    for _ in 0..k {
        let mut best_c = 0usize;
        let mut best_score = (0usize, 0usize);
        let mut first = true;
        for c in 0..k {
            if col_used[c] {
                continue;
            }
            let mut newly_ready = 0usize;
            let mut deg = 0usize;
            for v in 0..m {
                if expr[v][c] != 0 {
                    deg += 1;
                    if remaining_deps[v] == 1 {
                        newly_ready += 1;
                    }
                }
            }
            let score = (newly_ready, deg);
            if first || score > best_score {
                first = false;
                best_score = score;
                best_c = c;
            }
        }
        col_used[best_c] = true;
        col_order.push(best_c);
        for v in 0..m {
            if expr[v][best_c] != 0 {
                remaining_deps[v] -= 1;
            }
        }
    }

    let mut expr_ord: Vec<Vec<u8>> = vec![vec![0u8; k]; m];
    for v in 0..m {
        for (new_j, &old_j) in col_order.iter().enumerate() {
            expr_ord[v][new_j] = expr[v][old_j];
        }
    }

    let mut ready_const: Vec<usize> = Vec::new();
    let mut ready_at: Vec<Vec<usize>> = vec![Vec::new(); k];
    for v in 0..m {
        let mut last: Option<usize> = None;
        for j in 0..k {
            if expr_ord[v][j] != 0 {
                last = Some(j);
            }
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
                reason: Reason::F1ModPTripleCollision,
                active_vars: m,
                nullity_p: k,
                nodes: 0,
                witness_r: None,
                distinct_witnesses: vec![],
            };
        }
    }

    let mut val_orders: Vec<Vec<u8>> = Vec::with_capacity(k);
    let mut rng = Rng64(if rng_seed == 0 { 1 } else { rng_seed });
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

    struct SearchCtx<'a> {
        m: usize,
        p: u8,
        n: u8,
        k: usize,
        active_letters: &'a [u8],
        eqs: &'a [EqTriple],
        mode: SignMode,
        expr_ord: &'a [Vec<u8>],
        ready_at: &'a [Vec<usize>],
        reduced_gf2: &'a [u32],
        val_orders: &'a [Vec<u8>],
        rng_seed: u64,
        max_nodes: u64,
        max_witnesses: usize,
        nodes: u64,
        hit_limit: bool,
        f_vals: [u8; 32],
        r_p: [u8; 32],
        count_mod_p: [u8; 16],
        witnesses: Vec<Vec<u8>>,
        gf2_buf: Vec<u32>,
    }

    fn dfs(ctx: &mut SearchCtx, depth: usize, nonzero_seen: bool) {
        if ctx.witnesses.len() >= ctx.max_witnesses || ctx.hit_limit {
            return;
        }
        if depth == ctx.k {
            let mut first_with_res = [255u8; 16];
            ctx.gf2_buf.clear();
            ctx.gf2_buf.extend_from_slice(ctx.reduced_gf2);
            let rhs_bit = 1u32 << ctx.m;
            for v in 0..ctx.m {
                let res = ctx.r_p[v] as usize;
                if first_with_res[res] == 255 {
                    first_with_res[res] = v as u8;
                } else {
                    let u = first_with_res[res] as usize;
                    ctx.gf2_buf.push((1u32 << u) | (1u32 << v) | rhs_bit);
                }
            }
            if let Some(sol_2) = solve_gf2(&ctx.gf2_buf, ctx.m) {
                let mut r_v = vec![0u8; ctx.m];
                for v in 0..ctx.m {
                    let bit2 = ((sol_2 >> v) & 1) as u8;
                    let rp = ctx.r_p[v];
                    r_v[v] = if (rp & 1) == bit2 { rp } else { rp + ctx.p };
                }
                let full_r = extend_to_full_bijection(ctx.n, ctx.active_letters, &r_v);
                assert!(verify_witness(ctx.eqs, ctx.mode, ctx.n, &full_r));
                ctx.witnesses.push(full_r);
            }
            return;
        }

        let try_vals_small: [u8; 2] = if ctx.rng_seed != 0 && (ctx.val_orders[depth][0] & 1) == 1 {
            [1, 0]
        } else {
            [0, 1]
        };
        let slice: &[u8] = if !nonzero_seen {
            &try_vals_small
        } else {
            &ctx.val_orders[depth]
        };

        for &val in slice {
            if ctx.nodes >= ctx.max_nodes {
                ctx.hit_limit = true;
                return;
            }
            ctx.nodes += 1;
            ctx.f_vals[depth] = val;

            let mut ok = true;
            let mut assigned_cnt = 0usize;
            for &v in &ctx.ready_at[depth] {
                let mut sum = 0u16;
                let row = &ctx.expr_ord[v];
                for j in 0..=depth {
                    sum += row[j] as u16 * ctx.f_vals[j] as u16;
                }
                let rp = (sum % ctx.p as u16) as u8;
                ctx.r_p[v] = rp;
                ctx.count_mod_p[rp as usize] += 1;
                assigned_cnt += 1;
                if ctx.count_mod_p[rp as usize] > 2 {
                    ok = false;
                    break;
                }
            }

            if ok {
                dfs(ctx, depth + 1, nonzero_seen || val != 0);
            }

            for &v in &ctx.ready_at[depth][..assigned_cnt] {
                let rp = ctx.r_p[v] as usize;
                ctx.count_mod_p[rp] -= 1;
            }

            if ctx.witnesses.len() >= ctx.max_witnesses || ctx.hit_limit {
                return;
            }
        }
    }

    let mut ctx = SearchCtx {
        m,
        p,
        n,
        k,
        active_letters: &active_letters,
        eqs,
        mode,
        expr_ord: &expr_ord,
        ready_at: &ready_at,
        reduced_gf2: &reduced_gf2,
        val_orders: &val_orders,
        rng_seed,
        max_nodes,
        max_witnesses,
        nodes: 0,
        hit_limit: false,
        f_vals: [0u8; 32],
        r_p,
        count_mod_p,
        witnesses: Vec::new(),
        gf2_buf: Vec::with_capacity(reduced_gf2.len() + p as usize + 2),
    };

    dfs(&mut ctx, 0, false);

    if !ctx.witnesses.is_empty() {
        let first = ctx.witnesses[0].clone();
        SolveResult {
            status: Status::Sat,
            reason: Reason::SatWitness,
            active_vars: m,
            nullity_p: k,
            nodes: ctx.nodes,
            witness_r: Some(first),
            distinct_witnesses: ctx.witnesses,
        }
    } else if ctx.hit_limit {
        SolveResult {
            status: Status::Unknown,
            reason: Reason::NodeLimit,
            active_vars: m,
            nullity_p: k,
            nodes: ctx.nodes,
            witness_r: None,
            distinct_witnesses: vec![],
        }
    } else {
        SolveResult {
            status: Status::Unsat,
            reason: Reason::SExhausted,
            active_vars: m,
            nullity_p: k,
            nodes: ctx.nodes,
            witness_r: None,
            distinct_witnesses: vec![],
        }
    }
}

fn r_to_alphabet_str(r: &[u8]) -> String {
    let n = r.len();
    let mut inv = vec![b'?'; n];
    for (ch, &rank) in r.iter().enumerate() {
        inv[rank as usize] = b'A' + ch as u8;
    }
    String::from_utf8(inv).unwrap()
}

fn str_to_bytes_az(s: &str) -> Vec<u8> {
    s.bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_uppercase() - b'A')
        .collect()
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

/// Exhaustive brute-force oracle for N=6 with non-identity route permutations,
/// BOTH composition orders (rk_then_trans, trans_then_rk), BOTH orientations (fwd, rev), and all 3 modes.
fn cmd_verify_route_small() {
    let n = 6u8;
    let p = 3u8;
    let len = 12usize;
    let crib_idx = [1usize, 2, 4, 7, 9, 10]; // 6 noncontiguous crib positions
    let mut rng = Rng64(2026120799);

    let brute_force = |eqs: &[EqTriple], mode: SignMode| -> bool {
        let mut perm: Vec<u8> = (0..n).collect();
        loop {
            for d in 0..n {
                let mut ok = true;
                for &eq in eqs {
                    let (a, b, c) = canonical_triple(eq, mode);
                    if perm[a as usize] != (perm[b as usize] + perm[c as usize] + d) % n {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return true;
                }
            }
            let mut i = (n as usize) - 1;
            while i > 0 && perm[i - 1] >= perm[i] {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            let mut j = (n as usize) - 1;
            while perm[j] <= perm[i - 1] {
                j -= 1;
            }
            perm.swap(i - 1, j);
            perm[i..].reverse();
        }
        false
    };

    let mut total = 0usize;
    let mut sat = 0usize;
    let mut unsat = 0usize;
    let mut planted_ok = 0usize;

    for order in ["rk_then_trans", "trans_then_rk"] {
        for orient in ["fwd", "rev"] {
            for mode in [SignMode::Vig, SignMode::Beau, SignMode::Var] {
                for trial in 0..10 {
                    // Random non-identity route perm r[0..len]
                    let mut r_route: Vec<usize> = (0..len).collect();
                    for i in (1..len).rev() {
                        let j = (rng.next() as usize) % (i + 1);
                        r_route.swap(i, j);
                    }
                    let pt: Vec<u8> = (0..len).map(|_| (rng.next() % n as u64) as u8).collect();
                    let key_win: Vec<u8> = (0..len).map(|_| (rng.next() % n as u64) as u8).collect();
                    let key_eff: Vec<u8> = if orient == "fwd" {
                        key_win.clone()
                    } else {
                        key_win.iter().rev().copied().collect()
                    };

                    let ct: Vec<u8> = if trial < 5 {
                        // Planted whole-message encryption with random rank perm & nonzero d
                        let mut rk: Vec<u8> = (0..n).collect();
                        for i in (1..n as usize).rev() {
                            let j = (rng.next() as usize) % (i + 1);
                            rk.swap(i, j);
                        }
                        let mut inv = vec![0u8; n as usize];
                        for (ch, &v) in rk.iter().enumerate() {
                            inv[v as usize] = ch as u8;
                        }
                        let d = (rng.next() % n as u64) as u8;
                        let enc_sub = |pv: u8, kv: u8| -> u8 {
                            match mode {
                                SignMode::Vig => inv[((rk[pv as usize] + rk[kv as usize] + d) % n) as usize],
                                SignMode::Beau => inv[((rk[kv as usize] + n - rk[pv as usize] + n - d) % n) as usize],
                                SignMode::Var => inv[((rk[pv as usize] + n - rk[kv as usize] + n - d) % n) as usize],
                            }
                        };
                        if order == "rk_then_trans" {
                            let mut out = vec![0u8; len];
                            for pos in 0..len {
                                out[r_route[pos]] = enc_sub(pt[pos], key_eff[pos]);
                            }
                            out
                        } else {
                            let mut mid = vec![0u8; len];
                            for pos in 0..len {
                                mid[r_route[pos]] = pt[pos];
                            }
                            (0..len).map(|j| enc_sub(mid[j], key_eff[j])).collect()
                        }
                    } else {
                        // Unrelated random ciphertext
                        (0..len).map(|_| (rng.next() % n as u64) as u8).collect()
                    };

                    // Build pointwise (c_pos, k_pos) equations on crib_idx
                    let mut eqs = Vec::new();
                    for &pos in &crib_idx {
                        let c_idx = r_route[pos];
                        let k_idx = if order == "rk_then_trans" {
                            if orient == "fwd" { pos } else { len - 1 - pos }
                        } else {
                            if orient == "fwd" { r_route[pos] } else { len - 1 - r_route[pos] }
                        };
                        eqs.push(EqTriple { c: ct[c_idx], p: pt[pos], k: key_win[k_idx] });
                    }

                    let bf = brute_force(&eqs, mode);
                    let res = solve_exact(&eqs, mode, p, 1_000_000, 1, 0);
                    assert_ne!(res.status, Status::Unknown);
                    let got = res.status == Status::Sat;
                    assert_eq!(bf, got, "Route N=6 mismatch! order={} orient={} mode={:?}", order, orient, mode);
                    if trial < 5 {
                        assert!(got, "Planted N=6 route failed!");
                        planted_ok += 1;
                    }
                    if got { sat += 1; } else { unsat += 1; }
                    total += 1;
                }
            }
        }
    }

    println!(
        "{{\"oracle_n\":6,\"total\":{},\"sat\":{},\"unsat\":{},\"planted_ok\":{},\"status\":\"PASS\"}}",
        total, sat, unsat, planted_ok
    );
}

#[derive(Clone)]
struct MapSpec {
    id: usize,
    label: String,
    c_pos: [usize; 24],
    k_pos: [usize; 24],
}

fn load_maps(path: &str) -> Vec<MapSpec> {
    let f = File::open(path).expect("open maps");
    let mut maps = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        let id: usize = parts[0].parse().unwrap();
        let label = parts[1].to_string();
        let cs: Vec<usize> = parts[2].split(',').map(|x| x.parse().unwrap()).collect();
        let ks: Vec<usize> = parts[3].split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(cs.len(), 24);
        assert_eq!(ks.len(), 24);
        let mut c_pos = [0usize; 24];
        let mut k_pos = [0usize; 24];
        c_pos.copy_from_slice(&cs);
        k_pos.copy_from_slice(&ks);
        maps.push(MapSpec { id, label, c_pos, k_pos });
    }
    maps
}

fn cmd_scan_maps(args: &[String]) {
    let mut text_path = String::new();
    let mut maps_path = String::new();
    let mut modes_str = "vig,beau,var".to_string();
    let mut max_nodes: u64 = 2_000_000;
    let mut max_witnesses: usize = 5;
    let mut threads: usize = 2;
    let mut shuffle_seed: Option<u64> = None;
    let mut ct_override: Option<String> = None;
    let mut out_path = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--text" => { i += 1; text_path = args[i].clone(); }
            "--maps" => { i += 1; maps_path = args[i].clone(); }
            "--modes" => { i += 1; modes_str = args[i].clone(); }
            "--max-nodes" => { i += 1; max_nodes = args[i].parse().unwrap(); }
            "--max-witnesses" => { i += 1; max_witnesses = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().min(2).max(1); }
            "--shuffle-seed" => { i += 1; shuffle_seed = Some(args[i].parse().unwrap()); }
            "--ct-override" => { i += 1; ct_override = Some(args[i].clone()); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut raw = String::new();
    File::open(&text_path).expect("open text").read_to_string(&mut raw).expect("read text");
    let text = Arc::new(str_to_bytes_az(&raw));
    let n_win = text.len() - 96;

    let mut ct = match ct_override {
        Some(ref s) => str_to_bytes_az(s),
        None => str_to_bytes_az(K4_CT),
    };
    assert_eq!(ct.len(), 97);
    if let Some(seed) = shuffle_seed {
        ct = shuffle_ct(&ct, seed);
    }
    let ct = Arc::new(ct);
    let pt_crib = Arc::new(str_to_bytes_az(CRIB_PT));

    let maps = load_maps(&maps_path);
    let modes: Vec<SignMode> = modes_str.split(',').map(SignMode::from_str).collect();

    // Build flat job list of (map_idx, mode)
    let mut jobs: Vec<(MapSpec, SignMode)> = Vec::new();
    for m in &maps {
        for &mode in &modes {
            jobs.push((m.clone(), mode));
        }
    }
    let jobs = Arc::new(jobs);
    let next_job = Arc::new(AtomicUsize::new(0));

    struct JobResult {
        map_id: usize,
        label: String,
        mode: SignMode,
        sat: usize,
        unsat: usize,
        unknown: usize,
        f0_dz: usize,
        f0_pc: usize,
        f1_t: usize,
        f2_inc: usize,
        f2_imb: usize,
        s_exh: usize,
        unk_nl: usize,
        total_nodes: u64,
        elapsed_sec: f64,
        sat_hits: Vec<(usize, String, usize, usize, u64, usize)>,
        unknown_sample: Vec<(usize, usize, u64)>,
    }

    let results: Arc<Mutex<Vec<JobResult>>> = Arc::new(Mutex::new(Vec::with_capacity(jobs.len())));
    let t0 = Instant::now();

    let mut handles = Vec::new();
    for _ in 0..threads {
        let text = Arc::clone(&text);
        let ct = Arc::clone(&ct);
        let pt_crib = Arc::clone(&pt_crib);
        let jobs = Arc::clone(&jobs);
        let next_job = Arc::clone(&next_job);
        let results = Arc::clone(&results);
        handles.push(thread::spawn(move || {
            let mut eqs = [EqTriple { c: 0, p: 0, k: 0 }; 24];
            loop {
                let ji = next_job.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs.len() {
                    break;
                }
                let (ref mspec, mode) = jobs[ji];
                let jt0 = Instant::now();
                let mut jr = JobResult {
                    map_id: mspec.id,
                    label: mspec.label.clone(),
                    mode,
                    sat: 0,
                    unsat: 0,
                    unknown: 0,
                    f0_dz: 0,
                    f0_pc: 0,
                    f1_t: 0,
                    f2_inc: 0,
                    f2_imb: 0,
                    s_exh: 0,
                    unk_nl: 0,
                    total_nodes: 0,
                    elapsed_sec: 0.0,
                    sat_hits: Vec::new(),
                    unknown_sample: Vec::new(),
                };
                // Pre-fill constant c and p for this map
                for q in 0..24 {
                    eqs[q].c = ct[mspec.c_pos[q]];
                    eqs[q].p = pt_crib[q];
                }
                for off in 0..n_win {
                    for q in 0..24 {
                        eqs[q].k = text[off + mspec.k_pos[q]];
                    }
                    let res = solve_exact(&eqs, mode, 13, max_nodes, max_witnesses, 0);
                    jr.total_nodes += res.nodes;
                    match res.status {
                        Status::Sat => {
                            jr.sat += 1;
                            if jr.sat_hits.len() < 50 {
                                let alpha = r_to_alphabet_str(res.witness_r.as_ref().unwrap());
                                jr.sat_hits.push((
                                    off,
                                    alpha,
                                    res.nullity_p,
                                    res.active_vars,
                                    res.nodes,
                                    res.distinct_witnesses.len(),
                                ));
                            }
                        }
                        Status::Unsat => jr.unsat += 1,
                        Status::Unknown => {
                            jr.unknown += 1;
                            if jr.unknown_sample.len() < 20 {
                                jr.unknown_sample.push((off, res.nullity_p, res.nodes));
                            }
                        }
                    }
                    match res.reason {
                        Reason::SatWitness => {}
                        Reason::F0DoubleZero => jr.f0_dz += 1,
                        Reason::F0PairCollision => jr.f0_pc += 1,
                        Reason::F1ModPTripleCollision => jr.f1_t += 1,
                        Reason::F2Mod2Inconsistent => jr.f2_inc += 1,
                        Reason::F2Mod2Imbalanced => jr.f2_imb += 1,
                        Reason::SExhausted => jr.s_exh += 1,
                        Reason::NodeLimit => jr.unk_nl += 1,
                    }
                }
                jr.elapsed_sec = jt0.elapsed().as_secs_f64();
                results.lock().unwrap().push(jr);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let total_elapsed = t0.elapsed().as_secs_f64();
    let mut res_vec = results.lock().unwrap();
    res_vec.sort_by_key(|x| (x.map_id, x.mode.as_str()));

    let mut tot_sat = 0usize;
    let mut tot_unsat = 0usize;
    let mut tot_unk = 0usize;
    let mut tot_nodes = 0u64;
    for r in res_vec.iter() {
        tot_sat += r.sat;
        tot_unsat += r.unsat;
        tot_unk += r.unknown;
        tot_nodes += r.total_nodes;
    }

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"windows_per_map\": {},\n", n_win));
    json.push_str(&format!("  \"num_jobs\": {}, \"threads\": {}, \"max_nodes\": {},\n", res_vec.len(), threads, max_nodes));
    json.push_str(&format!("  \"total_elapsed_sec\": {:.4},\n", total_elapsed));
    json.push_str(&format!("  \"total_sat\": {}, \"total_unsat\": {}, \"total_unknown\": {}, \"total_nodes\": {},\n", tot_sat, tot_unsat, tot_unk, tot_nodes));
    json.push_str("  \"jobs\": [\n");
    for (idx, r) in res_vec.iter().enumerate() {
        if idx > 0 { json.push_str(",\n"); }
        json.push_str("    {");
        json.push_str(&format!(
            "\"map_id\":{},\"label\":\"{}\",\"mode\":\"{}\",\"sat\":{},\"unsat\":{},\"unknown\":{},\"nodes\":{},\"elapsed_sec\":{:.4},\"reasons\":{{\"F0_DOUBLE_ZERO\":{},\"F0_PAIR_COLLISION\":{},\"F1_MODP_TRIPLE_COLLISION\":{},\"F2_MOD2_INCONSISTENT\":{},\"F2_MOD2_IMBALANCED\":{},\"S_EXHAUSTED\":{},\"UNKNOWN_NODE_LIMIT\":{}}},\"sat_hits\":[",
            r.map_id, r.label, r.mode.as_str(), r.sat, r.unsat, r.unknown, r.total_nodes, r.elapsed_sec,
            r.f0_dz, r.f0_pc, r.f1_t, r.f2_inc, r.f2_imb, r.s_exh, r.unk_nl
        ));
        for (hi, (off, alpha, np, av, nd, nw)) in r.sat_hits.iter().enumerate() {
            if hi > 0 { json.push(','); }
            json.push_str(&format!(
                "{{\"offset\":{},\"alphabet\":\"{}\",\"nullity_p\":{},\"active_vars\":{},\"nodes\":{},\"distinct_witnesses\":{}}}",
                off, alpha, np, av, nd, nw
            ));
        }
        json.push_str("],\"unknown_sample\":[");
        for (ui, (off, np, nd)) in r.unknown_sample.iter().enumerate() {
            if ui > 0 { json.push(','); }
            json.push_str(&format!("{{\"offset\":{},\"nullity_p\":{},\"nodes\":{}}}", off, np, nd));
        }
        json.push_str("]}");
    }
    json.push_str("\n  ]\n}\n");

    if !out_path.is_empty() {
        let mut f = File::create(&out_path).expect("create out");
        f.write_all(json.as_bytes()).expect("write out");
    } else {
        print!("{}", json);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: symbolic_routes_solver <verify-route-small|scan-maps> [args...]");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "verify-route-small" => cmd_verify_route_small(),
        "scan-maps" => cmd_scan_maps(&args[2..]),
        other => {
            eprintln!("Unknown command: {}", other);
            std::process::exit(1);
        }
    }
}
