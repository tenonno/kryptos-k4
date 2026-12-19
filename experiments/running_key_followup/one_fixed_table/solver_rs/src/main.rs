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
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaseKind {
    /// r_out(C) = r_in_fix(P) + r_in_fix(K) + d (r_out free)
    RoleAInFixed,
    /// r_P(P) = r_C_fix(C) - r_C_fix(K) - d (r_P free, ACA Quagmire I)
    RoleBInFixed,
    /// r_in(P) + r_in(K) + d = r_out_fix(C) (r_in free, d in {0, 1} by translation)
    RoleAOutFixed,
    /// r_C(C) - r_C(K) - d = r_P_fix(P) (r_C free, ACA Quagmire II, d in 0..N)
    RoleBOutFixed,
}

impl CaseKind {
    fn from_str(s: &str) -> Self {
        match s {
            "RoleA_in_fixed" => CaseKind::RoleAInFixed,
            "RoleB_in_fixed" => CaseKind::RoleBInFixed,
            "RoleA_out_fixed" => CaseKind::RoleAOutFixed,
            "RoleB_out_fixed" => CaseKind::RoleBOutFixed,
            _ => panic!("Unknown case: {}", s),
        }
    }
    fn as_str(&self) -> &'static str {
        match self {
            CaseKind::RoleAInFixed => "RoleA_in_fixed",
            CaseKind::RoleBInFixed => "RoleB_in_fixed",
            CaseKind::RoleAOutFixed => "RoleA_out_fixed",
            CaseKind::RoleBOutFixed => "RoleB_out_fixed",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct EqTriple {
    c: u8,
    p: u8,
    k: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

#[derive(Clone, Debug)]
struct SolveResult {
    status: Status,
    nodes: u64,
    witness_r: Option<Vec<u8>>,
    witness_d: u8,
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

fn alpha_to_ranks(alpha: &str) -> Vec<u8> {
    let n = alpha.len();
    let mut r = vec![0u8; n];
    for (rk, b) in alpha.bytes().enumerate() {
        r[(b - b'A') as usize] = rk as u8;
    }
    r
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

fn extend_to_bijection(n: u8, active: &[u8], vals: &[u8]) -> Vec<u8> {
    let mut full = vec![255u8; n as usize];
    let mut used = [false; 32];
    for (&ch, &v) in active.iter().zip(vals.iter()) {
        full[ch as usize] = v;
        assert!(!used[v as usize]);
        used[v as usize] = true;
    }
    let mut nv = 0u8;
    for ch in 0..n as usize {
        if full[ch] == 255 {
            while used[nv as usize] { nv += 1; }
            full[ch] = nv;
            used[nv as usize] = true;
        }
    }
    full
}

fn verify_one_fixed(eqs: &[EqTriple], kind: CaseKind, r_fix: &[u8], r_free: &[u8], d: u8, n: u8) -> bool {
    if r_free.len() != n as usize { return false; }
    let mut seen = [false; 32];
    for &v in r_free {
        if v >= n || seen[v as usize] { return false; }
        seen[v as usize] = true;
    }
    for &eq in eqs {
        let ok = match kind {
            CaseKind::RoleAInFixed => r_free[eq.c as usize] == add_mod(add_mod(r_fix[eq.p as usize], r_fix[eq.k as usize], n), d, n),
            CaseKind::RoleBInFixed => r_free[eq.p as usize] == sub_mod(sub_mod(r_fix[eq.c as usize], r_fix[eq.k as usize], n), d, n),
            CaseKind::RoleAOutFixed => add_mod(add_mod(r_free[eq.p as usize], r_free[eq.k as usize], n), d, n) == r_fix[eq.c as usize],
            CaseKind::RoleBOutFixed => sub_mod(sub_mod(r_free[eq.c as usize], r_free[eq.k as usize], n), d, n) == r_fix[eq.p as usize],
        };
        if !ok { return false; }
    }
    true
}

/// Case 1 & 2: Exact O(|I|) equality + injectivity check when output table is free.
fn solve_output_free(eqs: &[EqTriple], kind: CaseKind, r_fix: &[u8], n: u8) -> SolveResult {
    let mut out_val = [255u8; 32];
    let mut used_val = [false; 32];
    for &eq in eqs {
        let (out_ch, s) = match kind {
            CaseKind::RoleAInFixed => (eq.c, add_mod(r_fix[eq.p as usize], r_fix[eq.k as usize], n)),
            CaseKind::RoleBInFixed => (eq.p, sub_mod(r_fix[eq.c as usize], r_fix[eq.k as usize], n)),
            _ => unreachable!(),
        };
        if out_val[out_ch as usize] == 255 {
            if used_val[s as usize] {
                return SolveResult { status: Status::Unsat, nodes: 0, witness_r: None, witness_d: 0 };
            }
            out_val[out_ch as usize] = s;
            used_val[s as usize] = true;
        } else if out_val[out_ch as usize] != s {
            return SolveResult { status: Status::Unsat, nodes: 0, witness_r: None, witness_d: 0 };
        }
    }
    let mut active = Vec::new();
    let mut vals = Vec::new();
    for ch in 0..n as usize {
        if out_val[ch] != 255 {
            active.push(ch as u8);
            vals.push(out_val[ch]);
        }
    }
    let full = extend_to_bijection(n, &active, &vals);
    assert!(verify_one_fixed(eqs, kind, r_fix, &full, 0, n));
    SolveResult { status: Status::Sat, nodes: 0, witness_r: Some(full), witness_d: 0 }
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
            if val != 0 { sol |= 1u32 << col; }
        }
    }
    Some(sol)
}

fn analyze_gf2_rref(rows: &[u32], m: usize, p: u8) -> Option<Vec<u32>> {
    let mut mat: Vec<u32> = rows.to_vec();
    let rhs_bit = 1u32 << m;
    let mut pivot_row = 0usize;
    for col in 0..m {
        let bit = 1u32 << col;
        let mut found = None;
        for r in pivot_row..mat.len() {
            if (mat[r] & bit) != 0 { found = Some(r); break; }
        }
        if let Some(r) = found {
            mat.swap(pivot_row, r);
            let prow = mat[pivot_row];
            for r2 in 0..mat.len() {
                if r2 != pivot_row && (mat[r2] & bit) != 0 { mat[r2] ^= prow; }
            }
            pivot_row += 1;
        }
    }
    let mut f0 = 0usize;
    let mut f1 = 0usize;
    for &row in &mat {
        let vars = row & (rhs_bit - 1);
        let rhs = (row & rhs_bit) != 0;
        if vars == 0 {
            if rhs { return None; }
        } else if vars.count_ones() == 1 {
            if rhs { f1 += 1; } else { f0 += 1; }
        }
    }
    if f0 > p as usize || f1 > p as usize { return None; }
    mat.truncate(pivot_row);
    Some(mat)
}

/// Case 3: r_in(P_i) + r_in(K_i) = (r_out_fix(C_i) - d_par) mod 2p, d_par in {0, 1}.
/// Exact inhomogeneous CRT + RREF solver (no invalid scaling symmetry!).
fn solve_role_a_out_fixed(eqs: &[EqTriple], r_out_fix: &[u8], p: u8, max_nodes: u64, rng_seed: u64) -> SolveResult {
    let n = 2 * p;
    // Quick F0 pair collision check (independent of d_par!)
    for i in 0..eqs.len() {
        let b1 = r_out_fix[eqs[i].c as usize];
        let (u1, v1) = (eqs[i].p, eqs[i].k);
        for j in (i + 1)..eqs.len() {
            let b2 = r_out_fix[eqs[j].c as usize];
            let (u2, v2) = (eqs[j].p, eqs[j].k);
            if b1 == b2 {
                if (u1 == u2 && v1 != v2) || (u1 == v2 && v1 != u2) || (v1 == u2 && u1 != v2) || (v1 == v2 && u1 != u2) {
                    return SolveResult { status: Status::Unsat, nodes: 0, witness_r: None, witness_d: 0 };
                }
            } else if (u1 == u2 && v1 == v2) || (u1 == v2 && v1 == u2) {
                return SolveResult { status: Status::Unsat, nodes: 0, witness_r: None, witness_d: 0 };
            }
        }
    }

    let mut letter_to_idx = [255u8; 32];
    let mut active_letters: Vec<u8> = Vec::with_capacity(n as usize);
    for &eq in eqs {
        for &ch in &[eq.p, eq.k] {
            if letter_to_idx[ch as usize] == 255 {
                letter_to_idx[ch as usize] = active_letters.len() as u8;
                active_letters.push(ch);
            }
        }
    }
    let m = active_letters.len();
    if m == 0 {
        return SolveResult { status: Status::Sat, nodes: 0, witness_r: Some((0..n).collect()), witness_d: 0 };
    }

    let mut total_nodes = 0u64;
    let mut any_unknown = false;

    // Test both parity classes d_par in {0, 1} (exact cover of all d in 0..2p via translation t!)
    for d_par in 0..2u8 {
        // Build augmented matrix [A | rhs] mod p (cols 0..m are vars, col m is rhs)
        let mut mat_p: Vec<Vec<u8>> = Vec::with_capacity(eqs.len());
        let mut base_gf2: Vec<u32> = Vec::with_capacity(eqs.len());
        let rhs_bit = 1u32 << m;

        for &eq in eqs {
            let iu = letter_to_idx[eq.p as usize] as usize;
            let iv = letter_to_idx[eq.k as usize] as usize;
            let rhs_n = sub_mod(r_out_fix[eq.c as usize], d_par, n);
            let mut row_p = vec![0u8; m + 1];
            row_p[iu] = add_mod(row_p[iu], 1, p);
            row_p[iv] = add_mod(row_p[iv], 1, p);
            row_p[m] = rhs_n % p;
            mat_p.push(row_p);

            let mut r2 = (1u32 << iu) ^ (1u32 << iv);
            if (rhs_n & 1) != 0 { r2 |= rhs_bit; }
            base_gf2.push(r2);
        }

        // RREF over F_p
        let mut pivot_cols: Vec<usize> = Vec::new();
        let mut is_pivot = vec![false; m];
        let mut prow = 0usize;
        for col in 0..m {
            let mut found = None;
            for r in prow..mat_p.len() {
                if mat_p[r][col] != 0 { found = Some(r); break; }
            }
            if let Some(r) = found {
                mat_p.swap(prow, r);
                let inv = inv_mod_p(mat_p[prow][col], p);
                for j in col..=m {
                    mat_p[prow][j] = ((mat_p[prow][j] as u16 * inv as u16) % p as u16) as u8;
                }
                for r2 in 0..mat_p.len() {
                    if r2 != prow && mat_p[r2][col] != 0 {
                        let fac = mat_p[r2][col];
                        for j in col..=m {
                            let sub = ((fac as u16 * mat_p[prow][j] as u16) % p as u16) as u8;
                            mat_p[r2][j] = sub_mod(mat_p[r2][j], sub, p);
                        }
                    }
                }
                pivot_cols.push(col);
                is_pivot[col] = true;
                prow += 1;
            }
        }
        // Check inconsistency [0..0 | c != 0]
        let mut incons_p = false;
        for r in prow..mat_p.len() {
            if mat_p[r][m] != 0 { incons_p = true; break; }
        }
        if incons_p { continue; }

        let free_cols: Vec<usize> = (0..m).filter(|&c| !is_pivot[c]).collect();
        let k = free_cols.len();
        // Affine expression: r_p[v] = const_p[v] + sum_j expr[v][j] * f[j] (mod p)
        let mut const_p = vec![0u8; m];
        let mut expr: Vec<Vec<u8>> = vec![vec![0u8; k]; m];
        for (fi, &fc) in free_cols.iter().enumerate() {
            expr[fc][fi] = 1;
        }
        for (r, &pc) in pivot_cols.iter().enumerate() {
            const_p[pc] = mat_p[r][m];
            for (fi, &fc) in free_cols.iter().enumerate() {
                let val = mat_p[r][fc];
                expr[pc][fi] = if val == 0 { 0 } else { p - val };
            }
        }

        // Identical affine expressions mod p -> >=3 UNSAT, ==2 forces GF(2) disequality
        let mut forced_gf2 = base_gf2.clone();
        let mut vis = vec![false; m];
        let mut triple = false;
        for i in 0..m {
            if vis[i] { continue; }
            let mut grp = vec![i];
            vis[i] = true;
            for j in (i + 1)..m {
                if !vis[j] && const_p[i] == const_p[j] && expr[i] == expr[j] {
                    vis[j] = true;
                    grp.push(j);
                }
            }
            if grp.len() >= 3 { triple = true; break; }
            if grp.len() == 2 {
                forced_gf2.push((1u32 << grp[0]) | (1u32 << grp[1]) | rhs_bit);
            }
        }
        if triple { continue; }

        let reduced_gf2 = match analyze_gf2_rref(&forced_gf2, m, p) {
            Some(mat) => mat,
            None => continue,
        };

        // Greedy column order
        let mut col_order: Vec<usize> = Vec::with_capacity(k);
        let mut col_used = vec![false; k];
        let mut rem_deps: Vec<usize> = (0..m).map(|v| expr[v].iter().filter(|&&c| c != 0).count()).collect();
        for _ in 0..k {
            let mut best_c = 0usize;
            let mut best_sc = (0usize, 0usize);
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
                if first || (nr, deg) > best_sc {
                    first = false; best_sc = (nr, deg); best_c = c;
                }
            }
            col_used[best_c] = true;
            col_order.push(best_c);
            for v in 0..m { if expr[v][best_c] != 0 { rem_deps[v] -= 1; } }
        }
        let mut expr_ord: Vec<Vec<u8>> = vec![vec![0u8; k]; m];
        for v in 0..m {
            for (nj, &oj) in col_order.iter().enumerate() { expr_ord[v][nj] = expr[v][oj]; }
        }
        let mut ready_const: Vec<usize> = Vec::new();
        let mut ready_at: Vec<Vec<usize>> = vec![Vec::new(); k];
        for v in 0..m {
            let mut last = None;
            for j in 0..k { if expr_ord[v][j] != 0 { last = Some(j); } }
            match last {
                None => ready_const.push(v),
                Some(j) => ready_at[j].push(v),
            }
        }
        let mut count_mod_p = [0u8; 16];
        let mut r_p = [0u8; 32];
        let mut init_ok = true;
        for &v in &ready_const {
            let rp = const_p[v];
            r_p[v] = rp;
            count_mod_p[rp as usize] += 1;
            if count_mod_p[rp as usize] > 2 { init_ok = false; break; }
        }
        if !init_ok { continue; }

        let mut val_orders: Vec<Vec<u8>> = Vec::with_capacity(k);
        let mut rng = Rng64(if rng_seed == 0 { 1 } else { rng_seed ^ (d_par as u64 * 0x55555555) });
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
            m: usize, p: u8, n: u8, k: usize, d_par: u8,
            active_letters: &'a [u8], eqs: &'a [EqTriple], r_out_fix: &'a [u8],
            const_p: &'a [u8], expr_ord: &'a [Vec<u8>], ready_at: &'a [Vec<usize>],
            reduced_gf2: &'a [u32], val_orders: &'a [Vec<u8>],
            max_nodes: u64, nodes: u64, hit_limit: bool,
            f_vals: [u8; 32], r_p: [u8; 32], count_mod_p: [u8; 16],
            found: Option<Vec<u8>>, gf2_buf: Vec<u32>,
        }
        fn dfs(ctx: &mut Ctx, depth: usize) {
            if ctx.found.is_some() || ctx.hit_limit { return; }
            if depth == ctx.k {
                let mut first = [255u8; 16];
                ctx.gf2_buf.clear();
                ctx.gf2_buf.extend_from_slice(ctx.reduced_gf2);
                let rhs_bit = 1u32 << ctx.m;
                for v in 0..ctx.m {
                    let res = ctx.r_p[v] as usize;
                    if first[res] == 255 { first[res] = v as u8; }
                    else { ctx.gf2_buf.push((1u32 << first[res]) | (1u32 << v) | rhs_bit); }
                }
                if let Some(sol2) = solve_gf2(&ctx.gf2_buf, ctx.m) {
                    let mut rv = vec![0u8; ctx.m];
                    for v in 0..ctx.m {
                        let b2 = ((sol2 >> v) & 1) as u8;
                        let rp = ctx.r_p[v];
                        rv[v] = if (rp & 1) == b2 { rp } else { rp + ctx.p };
                    }
                    let full = extend_to_bijection(ctx.n, ctx.active_letters, &rv);
                    assert!(verify_one_fixed(ctx.eqs, CaseKind::RoleAOutFixed, ctx.r_out_fix, &full, ctx.d_par, ctx.n));
                    ctx.found = Some(full);
                }
                return;
            }
            for &val in &ctx.val_orders[depth] {
                if ctx.nodes >= ctx.max_nodes { ctx.hit_limit = true; return; }
                ctx.nodes += 1;
                ctx.f_vals[depth] = val;
                let mut ok = true;
                let mut assigned = 0usize;
                for &v in &ctx.ready_at[depth] {
                    let mut sum = ctx.const_p[v] as u16;
                    let row = &ctx.expr_ord[v];
                    for j in 0..=depth { sum += row[j] as u16 * ctx.f_vals[j] as u16; }
                    let rp = (sum % ctx.p as u16) as u8;
                    ctx.r_p[v] = rp;
                    ctx.count_mod_p[rp as usize] += 1;
                    assigned += 1;
                    if ctx.count_mod_p[rp as usize] > 2 { ok = false; break; }
                }
                if ok { dfs(ctx, depth + 1); }
                for &v in &ctx.ready_at[depth][..assigned] {
                    ctx.count_mod_p[ctx.r_p[v] as usize] -= 1;
                }
                if ctx.found.is_some() || ctx.hit_limit { return; }
            }
        }

        let mut ctx = Ctx {
            m, p, n, k, d_par,
            active_letters: &active_letters, eqs, r_out_fix,
            const_p: &const_p, expr_ord: &expr_ord, ready_at: &ready_at,
            reduced_gf2: &reduced_gf2, val_orders: &val_orders,
            max_nodes, nodes: 0, hit_limit: false,
            f_vals: [0u8; 32], r_p, count_mod_p,
            found: None, gf2_buf: Vec::with_capacity(reduced_gf2.len() + 16),
        };
        dfs(&mut ctx, 0);
        total_nodes += ctx.nodes;
        if let Some(full) = ctx.found {
            return SolveResult { status: Status::Sat, nodes: total_nodes, witness_r: Some(full), witness_d: d_par };
        }
        if ctx.hit_limit { any_unknown = true; }
    }

    if any_unknown {
        SolveResult { status: Status::Unknown, nodes: total_nodes, witness_r: None, witness_d: 0 }
    } else {
        SolveResult { status: Status::Unsat, nodes: total_nodes, witness_r: None, witness_d: 0 }
    }
}

/// Case 4: r_C(C_i) - r_C(K_i) = (r_P_fix(P_i) + d) mod N (ACA Quagmire II, exact graph-component solver).
fn solve_role_b_out_fixed(eqs: &[EqTriple], r_p_fix: &[u8], n: u8, max_nodes: u64) -> SolveResult {
    // Quick d-independent check: if (C_i, K_i) == (C_j, K_j) then P_i must equal P_j
    // Also if C_i == K_i, d is uniquely forced to (-r_P_fix(P_i)) mod N!
    let mut forced_d: Option<u8> = None;
    for i in 0..eqs.len() {
        let bi = r_p_fix[eqs[i].p as usize];
        if eqs[i].c == eqs[i].k {
            let d_req = sub_mod(0, bi, n);
            if let Some(prev) = forced_d {
                if prev != d_req {
                    return SolveResult { status: Status::Unsat, nodes: 0, witness_r: None, witness_d: 0 };
                }
            } else {
                forced_d = Some(d_req);
            }
        }
        for j in (i + 1)..eqs.len() {
            if eqs[i].c == eqs[j].c && eqs[i].k == eqs[j].k && bi != r_p_fix[eqs[j].p as usize] {
                return SolveResult { status: Status::Unsat, nodes: 0, witness_r: None, witness_d: 0 };
            }
        }
    }

    let d_start = forced_d.unwrap_or(0);
    let d_end = forced_d.map(|x| x + 1).unwrap_or(n);
    let mut total_nodes = 0u64;
    let mut any_unknown = false;

    // Build adjacency list structure once (weights depend on d)
    let mut active_mask = 0u32;
    for &eq in eqs {
        active_mask |= (1u32 << eq.c) | (1u32 << eq.k);
    }
    let full_mask = (1u32 << n) - 1;

    for d in d_start..d_end {
        let mut adj: [Vec<(u8, u8)>; 32] = Default::default();
        for &eq in eqs {
            let w = add_mod(r_p_fix[eq.p as usize], d, n); // r(c) - r(k) = w => r(c) = r(k) + w
            adj[eq.k as usize].push((eq.c, w));
            adj[eq.c as usize].push((eq.k, sub_mod(0, w, n)));
        }
        let mut rel = [255u8; 32];
        let mut comps: Vec<(u32, Vec<(u8, u8)>)> = Vec::new(); // (bitmask, vec of (letter, rel_val))
        let mut ok = true;
        for start in 0..n {
            if (active_mask & (1u32 << start)) == 0 || rel[start as usize] != 255 {
                continue;
            }
            let mut queue = vec![start];
            rel[start as usize] = 0;
            let mut cmask = 1u32 << 0;
            let mut members = vec![(start, 0u8)];
            let mut qi = 0;
            while qi < queue.len() && ok {
                let u = queue[qi];
                qi += 1;
                let ru = rel[u as usize];
                for &(v, w) in &adj[u as usize] {
                    let rv = add_mod(ru, w, n);
                    if rel[v as usize] == 255 {
                        if (cmask & (1u32 << rv)) != 0 {
                            ok = false; // Intra-component collision!
                            break;
                        }
                        rel[v as usize] = rv;
                        cmask |= 1u32 << rv;
                        members.push((v, rv));
                        queue.push(v);
                    } else if rel[v as usize] != rv {
                        ok = false; // Cycle contradiction!
                        break;
                    }
                }
            }
            if !ok { break; }
            comps.push((cmask, members));
        }
        if !ok { continue; }

        // Sort components largest-first for instant pruning
        comps.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

        // Backtrack shifts t_0 = 0, t_1..t_{c-1} in 0..n
        let mut shifts = vec![0u8; comps.len()];
        let mut nodes = 0u64;
        let mut hit_limit = false;

        fn pack_comps(
            idx: usize,
            used_mask: u32,
            comps: &[(u32, Vec<(u8, u8)>)],
            n: u8,
            full_mask: u32,
            shifts: &mut [u8],
            nodes: &mut u64,
            max_nodes: u64,
            hit_limit: &mut bool,
        ) -> bool {
            if idx == comps.len() {
                return true;
            }
            let m = comps[idx].0;
            let t_lim = if idx == 0 { 1 } else { n };
            for t in 0..t_lim {
                if *nodes >= max_nodes {
                    *hit_limit = true;
                    return false;
                }
                *nodes += 1;
                let rot = if t == 0 {
                    m
                } else {
                    ((m << t) | (m >> (n - t))) & full_mask
                };
                if (used_mask & rot) == 0 {
                    shifts[idx] = t;
                    if pack_comps(idx + 1, used_mask | rot, comps, n, full_mask, shifts, nodes, max_nodes, hit_limit) {
                        return true;
                    }
                    if *hit_limit { return false; }
                }
            }
            false
        }

        if pack_comps(0, 0, &comps, n, full_mask, &mut shifts, &mut nodes, max_nodes, &mut hit_limit) {
            total_nodes += nodes;
            let mut active = Vec::new();
            let mut vals = Vec::new();
            for (ci, (_, members)) in comps.iter().enumerate() {
                let sh = shifts[ci];
                for &(ch, rv) in members {
                    active.push(ch);
                    vals.push(add_mod(rv, sh, n));
                }
            }
            let full = extend_to_bijection(n, &active, &vals);
            assert!(verify_one_fixed(eqs, CaseKind::RoleBOutFixed, r_p_fix, &full, d, n));
            return SolveResult { status: Status::Sat, nodes: total_nodes, witness_r: Some(full), witness_d: d };
        }
        total_nodes += nodes;
        if hit_limit { any_unknown = true; }
    }

    if any_unknown {
        SolveResult { status: Status::Unknown, nodes: total_nodes, witness_r: None, witness_d: 0 }
    } else {
        SolveResult { status: Status::Unsat, nodes: total_nodes, witness_r: None, witness_d: 0 }
    }
}

fn solve_dispatch(eqs: &[EqTriple], kind: CaseKind, r_fix: &[u8], p: u8, max_nodes: u64, rng_seed: u64) -> SolveResult {
    let n = 2 * p;
    match kind {
        CaseKind::RoleAInFixed | CaseKind::RoleBInFixed => solve_output_free(eqs, kind, r_fix, n),
        CaseKind::RoleAOutFixed => solve_role_a_out_fixed(eqs, r_fix, p, max_nodes, rng_seed),
        CaseKind::RoleBOutFixed => solve_role_b_out_fixed(eqs, r_fix, n, max_nodes),
    }
}

/// Independent N=6 (composite 2*3) exhaustive 6!*6 = 4,320 brute-force oracle across all 4 cases.
fn cmd_verify_small() {
    let n = 6u8;
    let p = 3u8;
    let mut rng = Rng64(2026120788);

    let brute_force = |eqs: &[EqTriple], kind: CaseKind, r_fix: &[u8]| -> bool {
        let mut perm: Vec<u8> = (0..n).collect();
        loop {
            for d in 0..n {
                if verify_one_fixed(eqs, kind, r_fix, &perm, d, n) {
                    return true;
                }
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
    for kind in [CaseKind::RoleAInFixed, CaseKind::RoleBInFixed, CaseKind::RoleAOutFixed, CaseKind::RoleBOutFixed] {
        for trial in 0..100 {
            let mut r_fix: Vec<u8> = (0..n).collect();
            for i in (1..n as usize).rev() {
                let j = (rng.next() as usize) % (i + 1);
                r_fix.swap(i, j);
            }
            let eqs: Vec<EqTriple> = if trial < 30 {
                // Planted SAT with random r_free and random d
                let mut r_free: Vec<u8> = (0..n).collect();
                for i in (1..n as usize).rev() {
                    let j = (rng.next() as usize) % (i + 1);
                    r_free.swap(i, j);
                }
                let mut inv_fix = vec![0u8; n as usize];
                let mut inv_free = vec![0u8; n as usize];
                for ch in 0..n as usize {
                    inv_fix[r_fix[ch] as usize] = ch as u8;
                    inv_free[r_free[ch] as usize] = ch as u8;
                }
                let d = (rng.next() % n as u64) as u8;
                (0..6).map(|_| {
                    let x = (rng.next() % n as u64) as u8;
                    let y = (rng.next() % n as u64) as u8;
                    match kind {
                        CaseKind::RoleAInFixed => EqTriple { c: inv_free[add_mod(add_mod(r_fix[x as usize], r_fix[y as usize], n), d, n) as usize], p: x, k: y },
                        CaseKind::RoleBInFixed => EqTriple { c: x, p: inv_free[sub_mod(sub_mod(r_fix[x as usize], r_fix[y as usize], n), d, n) as usize], k: y },
                        CaseKind::RoleAOutFixed => EqTriple { c: inv_fix[add_mod(add_mod(r_free[x as usize], r_free[y as usize], n), d, n) as usize], p: x, k: y },
                        CaseKind::RoleBOutFixed => EqTriple { c: x, p: inv_fix[sub_mod(sub_mod(r_free[x as usize], r_free[y as usize], n), d, n) as usize], k: y },
                    }
                }).collect()
            } else {
                (0..6).map(|_| EqTriple {
                    c: (rng.next() % n as u64) as u8,
                    p: (rng.next() % n as u64) as u8,
                    k: (rng.next() % n as u64) as u8,
                }).collect()
            };

            let bf = brute_force(&eqs, kind, &r_fix);
            let res = solve_dispatch(&eqs, kind, &r_fix, p, 500_000, 0);
            assert_ne!(res.status, Status::Unknown);
            let got = res.status == Status::Sat;
            assert_eq!(bf, got, "N=6 mismatch on {:?} trial {}", kind, trial);
            if got { sat += 1; } else { unsat += 1; }
            total += 1;
        }
    }
    println!("{{\"oracle_n\":6,\"total\":{},\"sat\":{},\"unsat\":{},\"status\":\"PASS\"}}", total, sat, unsat);
}

fn cmd_scan_all(args: &[String]) {
    let mut text_path = String::new();
    let mut reverse_text = false;
    let mut max_nodes: u64 = 1_000_000;
    let mut threads: usize = 2;
    let mut shuffle_seed: Option<u64> = None;
    let mut ct_override: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--text" => { i += 1; text_path = args[i].clone(); }
            "--reverse" => { reverse_text = true; }
            "--max-nodes" => { i += 1; max_nodes = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().min(2).max(1); }
            "--shuffle-seed" => { i += 1; shuffle_seed = Some(args[i].parse().unwrap()); }
            "--ct-override" => { i += 1; ct_override = Some(args[i].clone()); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut raw = String::new();
    File::open(&text_path).expect("open text").read_to_string(&mut raw).expect("read text");
    let mut text_vec = str_to_az(&raw);
    if reverse_text { text_vec.reverse(); }
    let text = Arc::new(text_vec);
    let n_win = text.len() - 96;

    let mut ct = match ct_override {
        Some(ref s) => str_to_az(s),
        None => str_to_az(K4_CT),
    };
    if let Some(seed) = shuffle_seed {
        ct = shuffle_ct(&ct, seed);
    }
    let mut cribs = Vec::new();
    for (idx, p) in str_to_az(ENE_PT).into_iter().enumerate() {
        cribs.push((ENE_START + idx, ct[ENE_START + idx], p));
    }
    for (idx, p) in str_to_az(BC_PT).into_iter().enumerate() {
        cribs.push((BC_START + idx, ct[BC_START + idx], p));
    }
    let cribs = Arc::new(cribs);

    let r_std = alpha_to_ranks(STD_ALPHA);
    let r_kry = alpha_to_ranks(KRY_ALPHA);
    let jobs: Vec<(&'static str, CaseKind, Vec<u8>)> = vec![
        ("RoleA_in_STD", CaseKind::RoleAInFixed, r_std.clone()),
        ("RoleA_in_KRY", CaseKind::RoleAInFixed, r_kry.clone()),
        ("RoleA_out_STD", CaseKind::RoleAOutFixed, r_std.clone()),
        ("RoleA_out_KRY", CaseKind::RoleAOutFixed, r_kry.clone()),
        ("RoleB_in_STD", CaseKind::RoleBInFixed, r_std.clone()),
        ("RoleB_in_KRY", CaseKind::RoleBInFixed, r_kry.clone()),
        ("RoleB_out_STD", CaseKind::RoleBOutFixed, r_std),
        ("RoleB_out_KRY", CaseKind::RoleBOutFixed, r_kry),
    ];
    let jobs = Arc::new(jobs);
    let next_job = Arc::new(AtomicUsize::new(0));

    struct JobOut {
        idx: usize,
        name: &'static str,
        sat: usize,
        unsat: usize,
        unknown: usize,
        nodes: u64,
        elapsed_sec: f64,
        sat_hits: Vec<(usize, String, u8, u64)>,
    }
    let results: Arc<Mutex<Vec<JobOut>>> = Arc::new(Mutex::new(Vec::new()));
    let t0 = Instant::now();

    let mut handles = Vec::new();
    for _ in 0..threads {
        let text = Arc::clone(&text);
        let cribs = Arc::clone(&cribs);
        let jobs = Arc::clone(&jobs);
        let next_job = Arc::clone(&next_job);
        let results = Arc::clone(&results);
        handles.push(thread::spawn(move || {
            let mut eqs = Vec::with_capacity(24);
            loop {
                let ji = next_job.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs.len() { break; }
                let (name, kind, ref r_fix) = jobs[ji];
                let jt0 = Instant::now();
                let mut sat = 0usize;
                let mut unsat = 0usize;
                let mut unknown = 0usize;
                let mut nodes = 0u64;
                let mut sat_hits = Vec::new();
                for off in 0..n_win {
                    eqs.clear();
                    for &(pos, c_ch, p_ch) in cribs.iter() {
                        eqs.push(EqTriple { c: c_ch, p: p_ch, k: text[off + pos] });
                    }
                    let res = solve_dispatch(&eqs, kind, r_fix, 13, max_nodes, 0);
                    nodes += res.nodes;
                    match res.status {
                        Status::Sat => {
                            sat += 1;
                            if sat_hits.len() < 20 {
                                sat_hits.push((off, r_to_alpha(res.witness_r.as_ref().unwrap()), res.witness_d, res.nodes));
                            }
                        }
                        Status::Unsat => unsat += 1,
                        Status::Unknown => unknown += 1,
                    }
                }
                results.lock().unwrap().push(JobOut {
                    idx: ji, name, sat, unsat, unknown, nodes,
                    elapsed_sec: jt0.elapsed().as_secs_f64(), sat_hits,
                });
            }
        }));
    }
    for h in handles { h.join().unwrap(); }
    let mut rvec = results.lock().unwrap();
    rvec.sort_by_key(|x| x.idx);

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"windows\": {}, \"reversed\": {}, \"elapsed_sec\": {:.4},\n", n_win, reverse_text, t0.elapsed().as_secs_f64()));
    json.push_str("  \"models\": [\n");
    for (idx, r) in rvec.iter().enumerate() {
        if idx > 0 { json.push_str(",\n"); }
        json.push_str(&format!(
            "    {{\"name\":\"{}\",\"sat\":{},\"unsat\":{},\"unknown\":{},\"nodes\":{},\"elapsed_sec\":{:.4},\"sat_hits\":[",
            r.name, r.sat, r.unsat, r.unknown, r.nodes, r.elapsed_sec
        ));
        for (hi, (off, alpha, d, nd)) in r.sat_hits.iter().enumerate() {
            if hi > 0 { json.push(','); }
            json.push_str(&format!("{{\"offset\":{},\"alpha_free\":\"{}\",\"d\":{},\"nodes\":{}}}", off, alpha, d, nd));
        }
        json.push_str("]}");
    }
    json.push_str("\n  ]\n}\n");
    print!("{}", json);
}

fn cmd_solve_batch(args: &[String]) {
    let mut max_nodes: u64 = 100_000;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-nodes" => { i += 1; max_nodes = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    let r_std = alpha_to_ranks(STD_ALPHA);
    let r_kry = alpha_to_ranks(KRY_ALPHA);
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line in BufReader::new(stdin.lock()).lines() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        let kind = CaseKind::from_str(parts[0]);
        let r_fix = if parts[1] == "STD" { &r_std } else { &r_kry };
        let mut eqs = Vec::new();
        if parts.len() > 2 {
            for item in parts[2].split(';') {
                if item.is_empty() { continue; }
                let nums: Vec<u8> = item.split(',').map(|x| x.parse().unwrap()).collect();
                eqs.push(EqTriple { c: nums[0], p: nums[1], k: nums[2] });
            }
        }
        let res = solve_dispatch(&eqs, kind, r_fix, 13, max_nodes, 0);
        let alpha_s = res.witness_r.as_ref().map(|r| format!("\"{}\"", r_to_alpha(r))).unwrap_or_else(|| "null".to_string());
        writeln!(out, "{{\"status\":\"{}\",\"nodes\":{},\"d\":{},\"alpha_free\":{}}}", res.status.as_str(), res.nodes, res.witness_d, alpha_s).unwrap();
    }
    out.flush().unwrap();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: one_fixed_table_solver <verify-small|scan-all|solve-batch> [args...]");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "verify-small" => cmd_verify_small(),
        "scan-all" => cmd_scan_all(&args[2..]),
        "solve-batch" => cmd_solve_batch(&args[2..]),
        other => { eprintln!("Unknown command: {}", other); std::process::exit(1); }
    }
}
