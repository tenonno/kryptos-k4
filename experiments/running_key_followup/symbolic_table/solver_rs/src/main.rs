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
enum SignMode {
    Vig,  // r(C) - r(P) - r(K) = d (K1/K2 primary)
    Beau, // r(K) - r(C) - r(P) = d
    Var,  // r(P) - r(C) - r(K) = d
}

impl SignMode {
    fn from_str(s: &str) -> Self {
        match s {
            "vig" => SignMode::Vig,
            "beau" => SignMode::Beau,
            "var" => SignMode::Var,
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

/// Canonicalize equation to r(lhs) - r(rhs1) - r(rhs2) = 0 (mod N) in d=0 gauge.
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

impl Reason {
    fn as_str(&self) -> &'static str {
        match self {
            Reason::SatWitness => "SAT_WITNESS",
            Reason::F0DoubleZero => "F0_DOUBLE_ZERO",
            Reason::F0PairCollision => "F0_PAIR_COLLISION",
            Reason::F1ModPTripleCollision => "F1_MODP_TRIPLE_COLLISION",
            Reason::F2Mod2Inconsistent => "F2_MOD2_INCONSISTENT",
            Reason::F2Mod2Imbalanced => "F2_MOD2_IMBALANCED",
            Reason::SExhausted => "S_EXHAUSTED",
            Reason::NodeLimit => "UNKNOWN_NODE_LIMIT",
        }
    }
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

#[derive(Clone, Debug)]
struct SolveResult {
    status: Status,
    reason: Reason,
    active_vars: usize,
    rank_p: usize,
    nullity_p: usize,
    rank_2: usize,
    nullity_2: usize,
    nodes: u64,
    /// Full witness r[0..N] in Z/NZ (d=0 gauge), if SAT
    witness_r: Option<Vec<u8>>,
    /// Distinct gauge-inequivalent witnesses (if requested)
    distinct_witnesses: Vec<Vec<u8>>,
}

/// Modular inverse in F_p (p odd prime <= 13).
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

/// Fast GF(2) solver on m <= 26 variables using u32 bitmasks.
/// Bit 0..m-1 are variables, bit `m` is the RHS constant.
/// Returns Some(solution_bits) if consistent, None if inconsistent.
fn solve_gf2(rows: &[u32], m: usize) -> Option<u32> {
    let mut basis = [0u32; 27]; // pivot row for each column 0..m-1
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
            return None; // 0 = 1 contradiction
        }
    }
    // Back-substitute from col = m-1 down to 0.
    // Wait: our basis used trailing_zeros (lowest bit as pivot), so col 0 has lowest pivot,
    // meaning row `basis[col]` only has bits >= col! So back-substitute from col = m-1 down to 0.
    let mut sol = 0u32;
    for col in (0..m).rev() {
        let row = basis[col];
        if row != 0 {
            // bit `col` is 1. Compute parity of higher bits & sol, XOR rhs.
            let rhs = (row >> m) & 1;
            let higher = (row & !((1u32 << (col + 1)) - 1) & (rhs_bit - 1)) & sol;
            let val = rhs ^ (higher.count_ones() & 1);
            if val != 0 {
                sol |= 1u32 << col;
            }
        }
        // Free variable stays 0.
    }
    Some(sol)
}

/// Compute RREF of GF(2) augmented system to check consistency and forced 0/1 counts.
/// Returns Err(Reason) if UNSAT, or Ok((rank_2, rref_rows_with_rhs)).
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

/// Verify a full witness r[0..n] against all equations (d=0 gauge) and bijectivity.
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
        let lhs = r[a as usize];
        let rhs = add_mod(r[b as usize], r[c as usize], n);
        if lhs != rhs {
            return false;
        }
    }
    true
}

/// Extend an injective partial assignment r_v[0..m] on `active_letters[0..m]`
/// to a full bijection r[0..n].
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

/// Simple deterministic xorshift64 PRNG for randomized value orderings.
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

/// Exact solver for r(lhs) - r(rhs1) - r(rhs2) = 0 (mod 2*p).
/// `max_witnesses`: stop after finding this many gauge-inequivalent witnesses (normally 1).
/// `rng_seed`: if > 0, randomize value ordering of free variables (still 100% complete if exhaustive!).
fn solve_exact(
    eqs: &[EqTriple],
    mode: SignMode,
    p: u8,
    max_nodes: u64,
    max_witnesses: usize,
    rng_seed: u64,
) -> SolveResult {
    let n = 2 * p;
    // Stage F0: Direct algebraic equalities & pair collisions
    let mut forced_zero: Option<u8> = None;
    let mut triples: Vec<(u8, u8, u8)> = Vec::with_capacity(eqs.len());
    for &eq in eqs {
        let (a, b, c) = canonical_triple(eq, mode);
        // If a == b, then r(c) = 0; if a == c, then r(b) = 0.
        if a == b {
            if let Some(z) = forced_zero {
                if z != c {
                    return SolveResult {
                        status: Status::Unsat,
                        reason: Reason::F0DoubleZero,
                        active_vars: 0,
                        rank_p: 0,
                        nullity_p: 0,
                        rank_2: 0,
                        nullity_2: 0,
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
                        rank_p: 0,
                        nullity_p: 0,
                        rank_2: 0,
                        nullity_2: 0,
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
            // Same {b, c} => a must match
            if b_lo == b2_lo && b_hi == b2_hi && a != a2 {
                return SolveResult {
                    status: Status::Unsat,
                    reason: Reason::F0PairCollision,
                    active_vars: 0,
                    rank_p: 0,
                    nullity_p: 0,
                    rank_2: 0,
                    nullity_2: 0,
                    nodes: 0,
                    witness_r: None,
                    distinct_witnesses: vec![],
                };
            }
            // Same a and one of {b, c} => the other must match
            if a == a2 {
                if b == b2 && c != c2
                    || b == c2 && c != b2
                    || c == b2 && b != c2
                    || c == c2 && b != b2
                {
                    return SolveResult {
                        status: Status::Unsat,
                        reason: Reason::F0PairCollision,
                        active_vars: 0,
                        rank_p: 0,
                        nullity_p: 0,
                        rank_2: 0,
                        nullity_2: 0,
                        nodes: 0,
                        witness_r: None,
                        distinct_witnesses: vec![],
                    };
                }
            }
        }
        triples.push((a, b, c));
    }

    // Collect active letters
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
            rank_p: 0,
            nullity_p: 0,
            rank_2: 0,
            nullity_2: 0,
            nodes: 0,
            witness_r: Some(w.clone()),
            distinct_witnesses: vec![w],
        };
    }

    // Build matrices mod p and mod 2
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
    let rank_p = pivot_cols.len();
    let free_cols: Vec<usize> = (0..m).filter(|&c| !is_pivot[c]).collect();
    let k = free_cols.len();

    // Express every variable v in 0..m as expr[v][0..k] over F_p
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

    // Check identical expression vectors mod p -> >=3 is immediate UNSAT; ==2 forces GF(2) disequality!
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
                rank_p,
                nullity_p: k,
                rank_2: 0,
                nullity_2: 0,
                nodes: 0,
                witness_r: None,
                distinct_witnesses: vec![],
            };
        }
        if group.len() == 2 {
            forced_diff_pairs.push((group[0], group[1]));
        }
    }

    // Stage F2: GF(2) RREF with base equations + forced diff pairs
    let rhs_bit = 1u32 << m;
    let mut gf2_rows_with_forced = base_gf2_rows.clone();
    for &(a, b) in &forced_diff_pairs {
        gf2_rows_with_forced.push((1u32 << a) | (1u32 << b) | rhs_bit);
    }
    let (rank_2, reduced_gf2) = match analyze_gf2_rref(&gf2_rows_with_forced, m, p) {
        Ok(res) => res,
        Err(reason) => {
            return SolveResult {
                status: Status::Unsat,
                reason,
                active_vars: m,
                rank_p,
                nullity_p: k,
                rank_2: 0,
                nullity_2: 0,
                nodes: 0,
                witness_r: None,
                distinct_witnesses: vec![],
            };
        }
    };
    let nullity_2 = m - rank_2;

    // Order free variables to evaluate as many variables as early as possible:
    // Greedy: pick next free var that minimizes remaining unresolved dependencies / maximizes newly ready vars.
    let mut col_order: Vec<usize> = Vec::with_capacity(k);
    let mut col_used = vec![false; k];
    let mut remaining_deps: Vec<usize> = (0..m)
        .map(|v| expr[v].iter().filter(|&&c| c != 0).count())
        .collect();
    for _ in 0..k {
        let mut best_c = 0usize;
        let mut best_score = (0usize, 0usize); // (newly_ready_count, total_degree)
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

    // Reorder expr columns according to col_order
    let mut expr_ord: Vec<Vec<u8>> = vec![vec![0u8; k]; m];
    for v in 0..m {
        for (new_j, &old_j) in col_order.iter().enumerate() {
            expr_ord[v][new_j] = expr[v][old_j];
        }
    }

    // Precompute ready_at buckets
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

    // Stage S: Exact CRT backtracking search with projective unit symmetry breaking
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
                rank_p,
                nullity_p: k,
                rank_2,
                nullity_2,
                nodes: 0,
                witness_r: None,
                distinct_witnesses: vec![],
            };
        }
    }

    // Precompute per-depth value orderings (deterministic or shuffled if rng_seed > 0)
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
            // Leaf: every residue mod p has count <= 2.
            // Build GF(2) collision constraints for pairs with same r_p.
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
                // CRT combine r_2 and r_p into r_v in Z/(2p)Z
                let mut r_v = vec![0u8; ctx.m];
                for v in 0..ctx.m {
                    let bit2 = ((sol_2 >> v) & 1) as u8;
                    let rp = ctx.r_p[v];
                    let val = if (rp & 1) == bit2 { rp } else { rp + ctx.p };
                    r_v[v] = val;
                }
                let full_r = extend_to_full_bijection(ctx.n, ctx.active_letters, &r_v);
                assert!(
                    verify_witness(ctx.eqs, ctx.mode, ctx.n, &full_r),
                    "Internal error: reconstructed witness failed verification!"
                );
                ctx.witnesses.push(full_r);
            }
            return;
        }

        // Branch on f_vals[depth]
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

            // Evaluate ready variables at this depth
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

            // Undo count_mod_p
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
            rank_p,
            nullity_p: k,
            rank_2,
            nullity_2,
            nodes: ctx.nodes,
            witness_r: Some(first),
            distinct_witnesses: ctx.witnesses,
        }
    } else if ctx.hit_limit {
        SolveResult {
            status: Status::Unknown,
            reason: Reason::NodeLimit,
            active_vars: m,
            rank_p,
            nullity_p: k,
            rank_2,
            nullity_2,
            nodes: ctx.nodes,
            witness_r: None,
            distinct_witnesses: vec![],
        }
    } else {
        SolveResult {
            status: Status::Unsat,
            reason: Reason::SExhausted,
            active_vars: m,
            rank_p,
            nullity_p: k,
            rank_2,
            nullity_2,
            nodes: ctx.nodes,
            witness_r: None,
            distinct_witnesses: vec![],
        }
    }
}

/// Convert rank map r[ch] = rank into 26-char tableau alphabet string where alphabet[rank] = ch.
fn r_to_alphabet_str(r: &[u8]) -> String {
    let n = r.len();
    let mut inv = vec![b'?'; n];
    for (ch, &rank) in r.iter().enumerate() {
        inv[rank as usize] = b'A' + ch as u8;
    }
    String::from_utf8(inv).unwrap()
}

/// Exhaustive brute-force oracle for small N (e.g., N=6: 6! * 6 = 4,320 pairs (r, d)).
fn brute_force_small(eqs: &[EqTriple], mode: SignMode, n: u8) -> (bool, usize) {
    let mut perm: Vec<u8> = (0..n).collect();
    let mut sat_count = 0usize;
    loop {
        for d in 0..n {
            let mut ok = true;
            for &eq in eqs {
                let (a, b, c) = canonical_triple(eq, mode);
                let lhs = perm[a as usize];
                let rhs = (perm[b as usize] + perm[c as usize] + d) % n;
                if lhs != rhs {
                    ok = false;
                    break;
                }
            }
            if ok {
                sat_count += 1;
            }
        }
        // next_permutation
        let mut i = (n as usize).saturating_sub(1);
        while i > 0 && perm[i - 1] >= perm[i] {
            i -= 1;
        }
        if i == 0 {
            break;
        }
        let mut j = n as usize - 1;
        while perm[j] <= perm[i - 1] {
            j -= 1;
        }
        perm.swap(i - 1, j);
        perm[i..].reverse();
    }
    (sat_count > 0, sat_count)
}

/// Exhaustive brute-force domain of feasible plaintext letters p at query (c_q, k_q) given eqs.
fn brute_force_domain_small(eqs: &[EqTriple], mode: SignMode, n: u8, c_q: u8, k_q: u8) -> u32 {
    let mut mask = 0u32;
    for p_cand in 0..n {
        let mut ext = eqs.to_vec();
        ext.push(EqTriple {
            c: c_q,
            p: p_cand,
            k: k_q,
        });
        let (sat, _) = brute_force_small(&ext, mode, n);
        if sat {
            mask |= 1u32 << p_cand;
        }
    }
    mask
}

/// Verify solver against exhaustive brute-force oracle on N=6 (composite 2*3).
fn cmd_verify_small() {
    let n = 6u8;
    let p = 3u8;
    let mut rng = Rng64(20261207);
    let mut total = 0usize;
    let mut sat_n = 0usize;
    let mut unsat_n = 0usize;
    let mut domain_checks = 0usize;
    let mut non_unit_planted_ok = 0usize;

    // 1. 300 random instances of varying equation counts (3..7) across all 3 sign modes
    for mode in [SignMode::Vig, SignMode::Beau, SignMode::Var] {
        for trial in 0..100 {
            let num_eq = 3 + (trial % 5);
            let mut eqs = Vec::with_capacity(num_eq);
            for _ in 0..num_eq {
                eqs.push(EqTriple {
                    c: (rng.next() % n as u64) as u8,
                    p: (rng.next() % n as u64) as u8,
                    k: (rng.next() % n as u64) as u8,
                });
            }
            let (bf_sat, bf_cnt) = brute_force_small(&eqs, mode, n);
            let res = solve_exact(&eqs, mode, p, 1_000_000, 1, 0);
            assert_ne!(res.status, Status::Unknown, "N=6 should never timeout");
            let solver_sat = res.status == Status::Sat;
            assert_eq!(
                bf_sat, solver_sat,
                "MISMATCH on N=6 mode={:?} trial={}: bf={} (cnt={}) solver={:?} reason={:?}",
                mode, trial, bf_sat, bf_cnt, res.status, res.reason
            );
            if solver_sat {
                sat_n += 1;
                let w = res.witness_r.as_ref().unwrap();
                assert!(verify_witness(&eqs, mode, n, w));
                // Check gauge-invariant domain prediction on a random query (c_q, k_q)
                let c_q = (rng.next() % n as u64) as u8;
                let k_q = (rng.next() % n as u64) as u8;
                let bf_mask = brute_force_domain_small(&eqs, mode, n, c_q, k_q);
                let mut solver_mask = 0u32;
                for p_cand in 0..n {
                    let mut ext = eqs.clone();
                    ext.push(EqTriple {
                        c: c_q,
                        p: p_cand,
                        k: k_q,
                    });
                    let r2 = solve_exact(&ext, mode, p, 1_000_000, 1, 0);
                    assert_ne!(r2.status, Status::Unknown);
                    if r2.status == Status::Sat {
                        solver_mask |= 1u32 << p_cand;
                    }
                }
                assert_eq!(
                    bf_mask, solver_mask,
                    "DOMAIN MISMATCH on N=6 mode={:?} trial={}: bf={:06b} solver={:06b}",
                    mode, trial, bf_mask, solver_mask
                );
                domain_checks += 1;
            } else {
                unsat_n += 1;
            }
            // Check exact multiplicity of gauge group: bf_cnt must be divisible by n * phi(n) = 6 * 2 = 12
            assert_eq!(bf_cnt % 12, 0, "Gauge group size 12 must divide bf_cnt={}", bf_cnt);
            total += 1;
        }
    }

    // 2. Planted non-unit & nonzero-d instances on N=6 (r(0) in {0, 2, 3, 4} and d in 0..6)
    for r0_target in [0u8, 1, 2, 3, 4, 5] {
        for d in 0..n {
            let mut perm: Vec<u8> = (0..n).collect();
            let pos = perm.iter().position(|&x| x == r0_target).unwrap();
            perm.swap(0, pos);
            // shuffle rest
            for i in (2..n as usize).rev() {
                let j = 1 + (rng.next() as usize) % i;
                perm.swap(i, j);
            }
            let mut inv = vec![0u8; n as usize];
            for (ch, &rk) in perm.iter().enumerate() {
                inv[rk as usize] = ch as u8;
            }
            let mut eqs = Vec::new();
            for _ in 0..6 {
                let pv = (rng.next() % n as u64) as u8;
                let kv = (rng.next() % n as u64) as u8;
                let cv = inv[((perm[pv as usize] + perm[kv as usize] + d) % n) as usize];
                eqs.push(EqTriple { c: cv, p: pv, k: kv });
            }
            let res = solve_exact(&eqs, SignMode::Vig, p, 1_000_000, 1, 0);
            assert_eq!(res.status, Status::Sat, "Planted N=6 r0={} d={} failed!", r0_target, d);
            non_unit_planted_ok += 1;
        }
    }

    println!(
        "{{\"oracle_n\":6,\"total_random\":{},\"sat\":{},\"unsat\":{},\"domain_checks\":{},\"non_unit_planted_ok\":{},\"status\":\"PASS\"}}",
        total, sat_n, unsat_n, domain_checks, non_unit_planted_ok
    );
}

fn str_to_bytes_az(s: &str) -> Vec<u8> {
    s.bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_uppercase() - b'A')
        .collect()
}

fn make_k4_cribs(ct: &[u8], use_ene: bool, use_bc: bool) -> Vec<(usize, u8, u8)> {
    let mut out = Vec::new();
    if use_ene {
        let ene = str_to_bytes_az(ENE_PT);
        for (i, &p) in ene.iter().enumerate() {
            let pos = ENE_START + i;
            out.push((pos, ct[pos], p));
        }
    }
    if use_bc {
        let bc = str_to_bytes_az(BC_PT);
        for (i, &p) in bc.iter().enumerate() {
            let pos = BC_START + i;
            out.push((pos, ct[pos], p));
        }
    }
    out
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

/// Scan joint BC+ENE (or BC-only) over windows [start, end) of a text file using <= 2 threads.
fn cmd_scan_joint(args: &[String]) {
    let mut text_path = String::new();
    let mut start_off: usize = 0;
    let mut end_off: usize = usize::MAX;
    let mut mode = SignMode::Vig;
    let mut max_nodes: u64 = 2_000_000;
    let mut threads: usize = 2;
    let mut shuffle_seed: Option<u64> = None;
    let mut use_ene = true;
    let mut use_bc = true;
    let mut max_witnesses: usize = 1;
    let mut out_path = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--text" => { i += 1; text_path = args[i].clone(); }
            "--start" => { i += 1; start_off = args[i].parse().unwrap(); }
            "--end" => { i += 1; end_off = args[i].parse().unwrap(); }
            "--mode" => { i += 1; mode = SignMode::from_str(&args[i]); }
            "--max-nodes" => { i += 1; max_nodes = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().min(2).max(1); }
            "--shuffle-seed" => { i += 1; shuffle_seed = Some(args[i].parse().unwrap()); }
            "--bc-only" => { use_ene = false; use_bc = true; }
            "--max-witnesses" => { i += 1; max_witnesses = args[i].parse().unwrap(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut raw = String::new();
    File::open(&text_path)
        .expect("open text")
        .read_to_string(&mut raw)
        .expect("read text");
    let text = Arc::new(str_to_bytes_az(&raw));
    if text.len() < 97 {
        panic!("Text too short: {}", text.len());
    }
    let total_windows = text.len() - 96;
    let actual_end = end_off.min(total_windows);
    let actual_start = start_off.min(actual_end);
    let n_win = actual_end - actual_start;

    let mut ct = str_to_bytes_az(K4_CT);
    if let Some(seed) = shuffle_seed {
        ct = shuffle_ct(&ct, seed);
    }
    let cribs = Arc::new(make_k4_cribs(&ct, use_ene, use_bc));

    let t0 = Instant::now();
    let next_idx = Arc::new(AtomicUsize::new(actual_start));

    #[derive(Default)]
    struct Stats {
        sat: usize,
        unsat: usize,
        unknown: usize,
        f0_double_zero: usize,
        f0_pair_collision: usize,
        f1_modp_triple: usize,
        f2_mod2_inconsistent: usize,
        f2_mod2_imbalanced: usize,
        s_exhausted: usize,
        unknown_node_limit: usize,
        total_nodes: u64,
        nullity_p_hist: [usize; 27],
        sat_hits: Vec<(usize, String, usize, usize, u64, usize)>, // (offset, alpha, nullity_p, active_vars, nodes, n_distinct)
        unknown_offsets: Vec<(usize, usize, u64)>,
    }

    let global_stats = Arc::new(Mutex::new(Stats::default()));
    let mut handles = Vec::new();
    for _ in 0..threads {
        let text = Arc::clone(&text);
        let cribs = Arc::clone(&cribs);
        let next_idx = Arc::clone(&next_idx);
        let global_stats = Arc::clone(&global_stats);
        handles.push(thread::spawn(move || {
            let mut local = Stats::default();
            let mut eqs = Vec::with_capacity(cribs.len());
            loop {
                let batch_start = next_idx.fetch_add(256, Ordering::Relaxed);
                if batch_start >= actual_end {
                    break;
                }
                let batch_end = (batch_start + 256).min(actual_end);
                for off in batch_start..batch_end {
                    eqs.clear();
                    for &(pos, c_ch, p_ch) in cribs.iter() {
                        eqs.push(EqTriple {
                            c: c_ch,
                            p: p_ch,
                            k: text[off + pos],
                        });
                    }
                    let res = solve_exact(&eqs, mode, 13, max_nodes, max_witnesses, 0);
                    local.total_nodes += res.nodes;
                    if res.active_vars > 0 && res.nullity_p < 27 {
                        local.nullity_p_hist[res.nullity_p] += 1;
                    }
                    match res.status {
                        Status::Sat => {
                            local.sat += 1;
                            if local.sat_hits.len() < 200 {
                                let alpha = r_to_alphabet_str(res.witness_r.as_ref().unwrap());
                                local.sat_hits.push((
                                    off,
                                    alpha,
                                    res.nullity_p,
                                    res.active_vars,
                                    res.nodes,
                                    res.distinct_witnesses.len(),
                                ));
                            }
                        }
                        Status::Unsat => local.unsat += 1,
                        Status::Unknown => {
                            local.unknown += 1;
                            if local.unknown_offsets.len() < 200 {
                                local.unknown_offsets.push((off, res.nullity_p, res.nodes));
                            }
                        }
                    }
                    match res.reason {
                        Reason::SatWitness => {}
                        Reason::F0DoubleZero => local.f0_double_zero += 1,
                        Reason::F0PairCollision => local.f0_pair_collision += 1,
                        Reason::F1ModPTripleCollision => local.f1_modp_triple += 1,
                        Reason::F2Mod2Inconsistent => local.f2_mod2_inconsistent += 1,
                        Reason::F2Mod2Imbalanced => local.f2_mod2_imbalanced += 1,
                        Reason::SExhausted => local.s_exhausted += 1,
                        Reason::NodeLimit => local.unknown_node_limit += 1,
                    }
                }
            }
            let mut g = global_stats.lock().unwrap();
            g.sat += local.sat;
            g.unsat += local.unsat;
            g.unknown += local.unknown;
            g.f0_double_zero += local.f0_double_zero;
            g.f0_pair_collision += local.f0_pair_collision;
            g.f1_modp_triple += local.f1_modp_triple;
            g.f2_mod2_inconsistent += local.f2_mod2_inconsistent;
            g.f2_mod2_imbalanced += local.f2_mod2_imbalanced;
            g.s_exhausted += local.s_exhausted;
            g.unknown_node_limit += local.unknown_node_limit;
            g.total_nodes += local.total_nodes;
            for j in 0..27 {
                g.nullity_p_hist[j] += local.nullity_p_hist[j];
            }
            g.sat_hits.extend(local.sat_hits);
            g.unknown_offsets.extend(local.unknown_offsets);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let mut g = global_stats.lock().unwrap();
    g.sat_hits.sort_by_key(|x| x.0);
    g.unknown_offsets.sort_by_key(|x| x.0);

    // Format JSON output
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"mode\": \"{}\",\n", mode.as_str()));
    json.push_str(&format!("  \"use_ene\": {}, \"use_bc\": {},\n", use_ene, use_bc));
    json.push_str(&format!("  \"start\": {}, \"end\": {}, \"windows\": {},\n", actual_start, actual_end, n_win));
    json.push_str(&format!("  \"threads\": {}, \"max_nodes\": {},\n", threads, max_nodes));
    json.push_str(&format!("  \"elapsed_sec\": {:.4},\n", elapsed));
    json.push_str(&format!("  \"sat\": {}, \"unsat\": {}, \"unknown\": {},\n", g.sat, g.unsat, g.unknown));
    json.push_str(&format!("  \"total_nodes\": {},\n", g.total_nodes));
    json.push_str("  \"reasons\": {\n");
    json.push_str(&format!("    \"F0_DOUBLE_ZERO\": {},\n", g.f0_double_zero));
    json.push_str(&format!("    \"F0_PAIR_COLLISION\": {},\n", g.f0_pair_collision));
    json.push_str(&format!("    \"F1_MODP_TRIPLE_COLLISION\": {},\n", g.f1_modp_triple));
    json.push_str(&format!("    \"F2_MOD2_INCONSISTENT\": {},\n", g.f2_mod2_inconsistent));
    json.push_str(&format!("    \"F2_MOD2_IMBALANCED\": {},\n", g.f2_mod2_imbalanced));
    json.push_str(&format!("    \"S_EXHAUSTED\": {},\n", g.s_exhausted));
    json.push_str(&format!("    \"UNKNOWN_NODE_LIMIT\": {}\n", g.unknown_node_limit));
    json.push_str("  },\n");
    json.push_str("  \"nullity_p_hist\": {");
    let mut first_h = true;
    for (k, &cnt) in g.nullity_p_hist.iter().enumerate() {
        if cnt > 0 {
            if !first_h { json.push_str(", "); }
            first_h = false;
            json.push_str(&format!("\"{}\": {}", k, cnt));
        }
    }
    json.push_str("},\n");
    json.push_str("  \"sat_hits\": [");
    for (idx, (off, alpha, np, av, nd, nw)) in g.sat_hits.iter().take(50).enumerate() {
        if idx > 0 { json.push_str(", "); }
        json.push_str(&format!(
            "{{\"offset\":{},\"alphabet\":\"{}\",\"nullity_p\":{},\"active_vars\":{},\"nodes\":{},\"distinct_witnesses\":{}}}",
            off, alpha, np, av, nd, nw
        ));
    }
    json.push_str("],\n");
    json.push_str("  \"unknown_sample\": [");
    for (idx, (off, np, nd)) in g.unknown_offsets.iter().take(30).enumerate() {
        if idx > 0 { json.push_str(", "); }
        json.push_str(&format!("{{\"offset\":{},\"nullity_p\":{},\"nodes\":{}}}", off, np, nd));
    }
    json.push_str("]\n}\n");

    if !out_path.is_empty() {
        let mut f = File::create(&out_path).expect("create out");
        f.write_all(json.as_bytes()).expect("write out");
    } else {
        print!("{}", json);
    }
}

/// BC-only conditional/prediction diagnostic:
/// For each window in [start, end), check BC-only SAT (WITHOUT using ENE).
/// If BC-SAT, compute feasible/excluded/unknown letter domains at each of the 13 ENE positions.
fn cmd_bc_ene_domains(args: &[String]) {
    let mut text_path = String::new();
    let mut start_off: usize = 0;
    let mut end_off: usize = usize::MAX;
    let mut mode = SignMode::Vig;
    let mut max_nodes_bc: u64 = 100_000;
    let mut max_nodes_dom: u64 = 50_000;
    let mut n_witness_samples: usize = 64;
    let mut threads: usize = 2;
    let mut shuffle_seed: Option<u64> = None;
    let mut out_path = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--text" => { i += 1; text_path = args[i].clone(); }
            "--start" => { i += 1; start_off = args[i].parse().unwrap(); }
            "--end" => { i += 1; end_off = args[i].parse().unwrap(); }
            "--mode" => { i += 1; mode = SignMode::from_str(&args[i]); }
            "--max-nodes-bc" => { i += 1; max_nodes_bc = args[i].parse().unwrap(); }
            "--max-nodes-dom" => { i += 1; max_nodes_dom = args[i].parse().unwrap(); }
            "--samples" => { i += 1; n_witness_samples = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().min(2).max(1); }
            "--shuffle-seed" => { i += 1; shuffle_seed = Some(args[i].parse().unwrap()); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut raw = String::new();
    File::open(&text_path)
        .expect("open text")
        .read_to_string(&mut raw)
        .expect("read text");
    let text = Arc::new(str_to_bytes_az(&raw));
    let total_windows = text.len() - 96;
    let actual_end = end_off.min(total_windows);
    let actual_start = start_off.min(actual_end);
    let n_win = actual_end - actual_start;

    let mut ct = str_to_bytes_az(K4_CT);
    if let Some(seed) = shuffle_seed {
        ct = shuffle_ct(&ct, seed);
    }
    let ct = Arc::new(ct);
    let bc_cribs = Arc::new(make_k4_cribs(&ct, false, true));
    let ene_pt = Arc::new(str_to_bytes_az(ENE_PT));

    let t0 = Instant::now();
    let next_idx = Arc::new(AtomicUsize::new(actual_start));

    #[derive(Default)]
    struct DomStats {
        bc_sat: usize,
        bc_unsat: usize,
        bc_unknown: usize,
        bc_f0_double_zero: usize,
        bc_f0_pair_collision: usize,
        bc_f1_modp_triple: usize,
        bc_f2_mod2_inconsistent: usize,
        bc_f2_mod2_imbalanced: usize,
        bc_s_exhausted: usize,
        // Per ENE position aggregated across BC-SAT windows
        total_ene_slots: usize,
        forced_slots: usize,
        forced_correct: usize,
        any_exclusion_slots: usize,
        sum_feasible_size: usize,
        sum_excluded_size: usize,
        sum_unknown_size: usize,
        true_ene_feasible: usize,
        true_ene_excluded: usize,
        true_ene_unknown: usize,
        windows_with_any_ene_forced: usize,
        windows_with_any_ene_exclusion: usize,
        windows_all13_true_ene_feasible: usize,
        windows_any_true_ene_excluded: usize,
        forced_examples: Vec<(usize, usize, u8, u8)>, // (off, ene_idx, forced_p, true_p)
    }

    let global = Arc::new(Mutex::new(DomStats::default()));
    let mut handles = Vec::new();
    for _ in 0..threads {
        let text = Arc::clone(&text);
        let ct = Arc::clone(&ct);
        let bc_cribs = Arc::clone(&bc_cribs);
        let ene_pt = Arc::clone(&ene_pt);
        let next_idx = Arc::clone(&next_idx);
        let global = Arc::clone(&global);

        handles.push(thread::spawn(move || {
            let mut local = DomStats::default();
            let mut bc_eqs = Vec::with_capacity(11);
            let mut ext_eqs = Vec::with_capacity(12);
            loop {
                let off = next_idx.fetch_add(1, Ordering::Relaxed);
                if off >= actual_end {
                    break;
                }
                bc_eqs.clear();
                for &(pos, c_ch, p_ch) in bc_cribs.iter() {
                    bc_eqs.push(EqTriple {
                        c: c_ch,
                        p: p_ch,
                        k: text[off + pos],
                    });
                }
                let bc_res = solve_exact(&bc_eqs, mode, 13, max_nodes_bc, 1, 0);
                match bc_res.status {
                    Status::Unsat => {
                        local.bc_unsat += 1;
                        match bc_res.reason {
                            Reason::F0DoubleZero => local.bc_f0_double_zero += 1,
                            Reason::F0PairCollision => local.bc_f0_pair_collision += 1,
                            Reason::F1ModPTripleCollision => local.bc_f1_modp_triple += 1,
                            Reason::F2Mod2Inconsistent => local.bc_f2_mod2_inconsistent += 1,
                            Reason::F2Mod2Imbalanced => local.bc_f2_mod2_imbalanced += 1,
                            Reason::SExhausted => local.bc_s_exhausted += 1,
                            _ => {}
                        }
                        continue;
                    }
                    Status::Unknown => {
                        local.bc_unknown += 1;
                        continue;
                    }
                    Status::Sat => {
                        local.bc_sat += 1;
                    }
                }

                // Window survived BC! Now compute ENE domains WITHOUT using ENE_PT.
                let mut feas_mask = [0u32; 13];
                let mut excl_mask = [0u32; 13];
                let mut unkn_mask = [0u32; 13];

                // Step 1: Collect up to n_witness_samples diverse BC witnesses via randomized value orderings.
                let mark_witness = |r: &[u8], fm: &mut [u32; 13], em: &[u32; 13], um: &mut [u32; 13]| {
                    let mut inv = [0u8; 26];
                    for (ch, &rk) in r.iter().enumerate() {
                        inv[rk as usize] = ch as u8;
                    }
                    for j in 0..13 {
                        let pos = ENE_START + j;
                        let c_j = ct[pos];
                        let k_j = text[off + pos];
                        let p_rk = match mode {
                            SignMode::Vig => sub_mod(r[c_j as usize], r[k_j as usize], 26),
                            SignMode::Beau => sub_mod(r[k_j as usize], r[c_j as usize], 26),
                            SignMode::Var => add_mod(r[c_j as usize], r[k_j as usize], 26),
                        };
                        let p_ch = inv[p_rk as usize];
                        let bit = 1u32 << p_ch;
                        assert_eq!(em[j] & bit, 0, "Soundness bug: witnessed letter was marked excluded!");
                        fm[j] |= bit;
                        um[j] &= !bit;
                    }
                };
                mark_witness(bc_res.witness_r.as_ref().unwrap(), &mut feas_mask, &excl_mask, &mut unkn_mask);

                for s in 1..n_witness_samples {
                    let seed = ((off as u64).wrapping_mul(1000003)) ^ ((s as u64).wrapping_mul(9176)) ^ 0xCAFEBABE;
                    let wr = solve_exact(&bc_eqs, mode, 13, 5_000, 1, seed);
                    if let Some(ref w) = wr.witness_r {
                        mark_witness(w, &mut feas_mask, &excl_mask, &mut unkn_mask);
                    }
                }

                // Step 2: For any (j, p_cand) not yet proven feasible, run exact solver on BC + (c_j, p_cand, k_j).
                for j in 0..13 {
                    let pos = ENE_START + j;
                    let c_j = ct[pos];
                    let k_j = text[off + pos];
                    for p_cand in 0..26u8 {
                        if (feas_mask[j] & (1u32 << p_cand)) != 0 {
                            continue;
                        }
                        ext_eqs.clear();
                        ext_eqs.extend_from_slice(&bc_eqs);
                        ext_eqs.push(EqTriple {
                            c: c_j,
                            p: p_cand,
                            k: k_j,
                        });
                        let r2 = solve_exact(&ext_eqs, mode, 13, max_nodes_dom, 1, 0);
                        match r2.status {
                            Status::Sat => {
                                // Bonus: this witness also satisfies BC and marks all 13 positions!
                                mark_witness(r2.witness_r.as_ref().unwrap(), &mut feas_mask, &excl_mask, &mut unkn_mask);
                            }
                            Status::Unsat => {
                                excl_mask[j] |= 1u32 << p_cand;
                            }
                            Status::Unknown => {
                                unkn_mask[j] |= 1u32 << p_cand;
                            }
                        }
                    }
                }

                // Step 3: Aggregate diagnostics (and evaluate held-out ENE_PT strictly post-hoc).
                let mut win_any_forced = false;
                let mut win_any_excl = false;
                let mut win_all_true_feas = true;
                let mut win_any_true_excl = false;

                for j in 0..13 {
                    local.total_ene_slots += 1;
                    let fc = feas_mask[j].count_ones() as usize;
                    let ec = excl_mask[j].count_ones() as usize;
                    let uc = unkn_mask[j].count_ones() as usize;
                    assert_eq!(fc + ec + uc, 26);
                    local.sum_feasible_size += fc;
                    local.sum_excluded_size += ec;
                    local.sum_unknown_size += uc;

                    let true_p = ene_pt[j];
                    if fc == 1 && uc == 0 {
                        local.forced_slots += 1;
                        win_any_forced = true;
                        let forced_p = feas_mask[j].trailing_zeros() as u8;
                        if forced_p == true_p {
                            local.forced_correct += 1;
                        }
                        if local.forced_examples.len() < 40 {
                            local.forced_examples.push((off, j, forced_p, true_p));
                        }
                    }
                    if ec > 0 {
                        local.any_exclusion_slots += 1;
                        win_any_excl = true;
                    }
                    if (feas_mask[j] & (1u32 << true_p)) != 0 {
                        local.true_ene_feasible += 1;
                    } else if (excl_mask[j] & (1u32 << true_p)) != 0 {
                        local.true_ene_excluded += 1;
                        win_all_true_feas = false;
                        win_any_true_excl = true;
                    } else {
                        local.true_ene_unknown += 1;
                        win_all_true_feas = false;
                    }
                }
                if win_any_forced { local.windows_with_any_ene_forced += 1; }
                if win_any_excl { local.windows_with_any_ene_exclusion += 1; }
                if win_all_true_feas { local.windows_all13_true_ene_feasible += 1; }
                if win_any_true_excl { local.windows_any_true_ene_excluded += 1; }
            }

            let mut g = global.lock().unwrap();
            g.bc_sat += local.bc_sat;
            g.bc_unsat += local.bc_unsat;
            g.bc_unknown += local.bc_unknown;
            g.bc_f0_double_zero += local.bc_f0_double_zero;
            g.bc_f0_pair_collision += local.bc_f0_pair_collision;
            g.bc_f1_modp_triple += local.bc_f1_modp_triple;
            g.bc_f2_mod2_inconsistent += local.bc_f2_mod2_inconsistent;
            g.bc_f2_mod2_imbalanced += local.bc_f2_mod2_imbalanced;
            g.bc_s_exhausted += local.bc_s_exhausted;
            g.total_ene_slots += local.total_ene_slots;
            g.forced_slots += local.forced_slots;
            g.forced_correct += local.forced_correct;
            g.any_exclusion_slots += local.any_exclusion_slots;
            g.sum_feasible_size += local.sum_feasible_size;
            g.sum_excluded_size += local.sum_excluded_size;
            g.sum_unknown_size += local.sum_unknown_size;
            g.true_ene_feasible += local.true_ene_feasible;
            g.true_ene_excluded += local.true_ene_excluded;
            g.true_ene_unknown += local.true_ene_unknown;
            g.windows_with_any_ene_forced += local.windows_with_any_ene_forced;
            g.windows_with_any_ene_exclusion += local.windows_with_any_ene_exclusion;
            g.windows_all13_true_ene_feasible += local.windows_all13_true_ene_feasible;
            g.windows_any_true_ene_excluded += local.windows_any_true_ene_excluded;
            g.forced_examples.extend(local.forced_examples);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let mut g = global.lock().unwrap();
    g.forced_examples.sort_by_key(|x| (x.0, x.1));

    let denom = g.total_ene_slots.max(1) as f64;
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"mode\": \"{}\",\n", mode.as_str()));
    json.push_str(&format!("  \"start\": {}, \"end\": {}, \"windows\": {},\n", actual_start, actual_end, n_win));
    json.push_str(&format!("  \"threads\": {}, \"elapsed_sec\": {:.4},\n", threads, elapsed));
    json.push_str(&format!("  \"bc_sat\": {}, \"bc_unsat\": {}, \"bc_unknown\": {},\n", g.bc_sat, g.bc_unsat, g.bc_unknown));
    json.push_str("  \"bc_unsat_reasons\": {\n");
    json.push_str(&format!("    \"F0_DOUBLE_ZERO\": {},\n", g.bc_f0_double_zero));
    json.push_str(&format!("    \"F0_PAIR_COLLISION\": {},\n", g.bc_f0_pair_collision));
    json.push_str(&format!("    \"F1_MODP_TRIPLE_COLLISION\": {},\n", g.bc_f1_modp_triple));
    json.push_str(&format!("    \"F2_MOD2_INCONSISTENT\": {},\n", g.bc_f2_mod2_inconsistent));
    json.push_str(&format!("    \"F2_MOD2_IMBALANCED\": {},\n", g.bc_f2_mod2_imbalanced));
    json.push_str(&format!("    \"S_EXHAUSTED\": {}\n", g.bc_s_exhausted));
    json.push_str("  },\n");
    json.push_str(&format!("  \"total_ene_slots\": {},\n", g.total_ene_slots));
    json.push_str(&format!("  \"forced_slots\": {}, \"forced_correct\": {},\n", g.forced_slots, g.forced_correct));
    json.push_str(&format!("  \"any_exclusion_slots\": {},\n", g.any_exclusion_slots));
    json.push_str(&format!("  \"mean_feasible_domain\": {:.4},\n", g.sum_feasible_size as f64 / denom));
    json.push_str(&format!("  \"mean_excluded_domain\": {:.4},\n", g.sum_excluded_size as f64 / denom));
    json.push_str(&format!("  \"mean_unknown_domain\": {:.4},\n", g.sum_unknown_size as f64 / denom));
    json.push_str(&format!("  \"true_ene_feasible\": {}, \"true_ene_excluded\": {}, \"true_ene_unknown\": {},\n",
        g.true_ene_feasible, g.true_ene_excluded, g.true_ene_unknown));
    json.push_str(&format!("  \"windows_with_any_ene_forced\": {},\n", g.windows_with_any_ene_forced));
    json.push_str(&format!("  \"windows_with_any_ene_exclusion\": {},\n", g.windows_with_any_ene_exclusion));
    json.push_str(&format!("  \"windows_all13_true_ene_feasible\": {},\n", g.windows_all13_true_ene_feasible));
    json.push_str(&format!("  \"windows_any_true_ene_excluded\": {},\n", g.windows_any_true_ene_excluded));
    json.push_str("  \"forced_examples\": [");
    for (idx, (off, ej, fp, tp)) in g.forced_examples.iter().take(20).enumerate() {
        if idx > 0 { json.push_str(", "); }
        json.push_str(&format!(
            "{{\"offset\":{},\"ene_idx\":{},\"forced\":\"{}\",\"true_ene\":\"{}\"}}",
            off, ej, (b'A' + fp) as char, (b'A' + tp) as char
        ));
    }
    json.push_str("]\n}\n");

    if !out_path.is_empty() {
        let mut f = File::create(&out_path).expect("create out");
        f.write_all(json.as_bytes()).expect("write out");
    } else {
        print!("{}", json);
    }
}

/// Solve a batch of equation sets from stdin (lines of: `p mode c0,p0,k0;c1,p1,k1;...`)
fn cmd_solve_batch(args: &[String]) {
    let mut max_nodes: u64 = 2_000_000;
    let mut max_witnesses: usize = 1;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-nodes" => { i += 1; max_nodes = args[i].parse().unwrap(); }
            "--max-witnesses" => { i += 1; max_witnesses = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line in BufReader::new(stdin.lock()).lines() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        let p: u8 = parts[0].parse().unwrap();
        let mode = SignMode::from_str(parts[1]);
        let mut eqs = Vec::new();
        if parts.len() > 2 {
            for item in parts[2].split(';') {
                if item.is_empty() { continue; }
                let nums: Vec<u8> = item.split(',').map(|x| x.parse().unwrap()).collect();
                eqs.push(EqTriple { c: nums[0], p: nums[1], k: nums[2] });
            }
        }
        let res = solve_exact(&eqs, mode, p, max_nodes, max_witnesses, 0);
        let alpha_json = match res.witness_r {
            Some(ref r) => format!("\"{}\"", r_to_alphabet_str(r)),
            None => "null".to_string(),
        };
        writeln!(
            out,
            "{{\"status\":\"{}\",\"reason\":\"{}\",\"active_vars\":{},\"rank_p\":{},\"nullity_p\":{},\"rank_2\":{},\"nullity_2\":{},\"nodes\":{},\"alphabet\":{},\"distinct_witnesses\":{}}}",
            res.status.as_str(),
            res.reason.as_str(),
            res.active_vars,
            res.rank_p,
            res.nullity_p,
            res.rank_2,
            res.nullity_2,
            res.nodes,
            alpha_json,
            res.distinct_witnesses.len()
        ).unwrap();
    }
    out.flush().unwrap();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: symbolic_table_solver <verify-small|scan-joint|bc-ene-domains|solve-batch> [args...]");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "verify-small" => cmd_verify_small(),
        "scan-joint" => cmd_scan_joint(&args[2..]),
        "bc-ene-domains" => cmd_bc_ene_domains(&args[2..]),
        "solve-batch" => cmd_solve_batch(&args[2..]),
        other => {
            eprintln!("Unknown command: {}", other);
            std::process::exit(1);
        }
    }
}
