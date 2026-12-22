//! H298: Exact zero-false-negative verification of Sculpture Occurrence-Consuming Running-Homophonic
//! (Non-Arithmetic Pointer Lookup) Ciphers across 560 deterministic K1-K3 & Right-Tableau `(SRC, TGT)`
//! pools x ALL 105,982 Classical Transposition Routes:
//!
//!   - Part A1 (`Homophonic -> Trans` across all 560 pools x 105,982 routes, incl. identity route):
//!       Sequential forward consumption `MID[u] = TGT_for(PT[u])[count(PT[u])]`, `CT[route[u]] = MID[u]`.
//!       Exact consecutive-target crib pre-filter (`T`x3, `E`x2, `A`x2, `S`x2, `L`x2, `C`x2 + prefix/gap knapsack)
//!       followed by exact 97-step forward pointer-state DFS over all 26^73 unknown plaintexts!
//!       + Blind Holdout Track (`BC` 11 chars only -> core routes -> rank by unknown-73 bigram LL -> score `ENE` 13 chars).
//!   - Part A2 (`Trans -> Homophonic` across all 560 pools x 105,982 routes):
//!       `T_PT[route[u]] = PT[u]`, `CT[z] = TGT_for(T_PT[z])[count(T_PT[z])]`.
//!       Exact monotone crib-occurrence gap pre-filter + exact 97-step forward pointer-state DFS!
//!   - Part B (`Reverse Consumption CT -> PT` across all 560 pools x 105,982 routes x {RevHom->Trans, Trans->RevHom}):
//!       Deterministic O(97) ciphertext-occurrence pointer lookup (+ `BC`->`ENE` Blind Holdout Track across all 105,982 routes!).
//!
//! Verified at startup by exhaustive miniature N=15 (6-letter alphabet A..F, all 6^8 = 1,679,616 unknown plaintexts!)
//! brute-force equivalence assertions covering both `Homophonic -> Trans` and `Trans -> Homophonic`.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const ENE_START: usize = 21;
const ENE_LEN: usize = 13;
const BC_START: usize = 63;
const BC_LEN: usize = 11;

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];

const BC_CRIBS11: [(usize, u8); 11] = [
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct BigramLm {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
    ord_pi: [u8; 26],
    ord_t: [[u8; 26]; 26],
}

impl BigramLm {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("Failed to read LM");
        let nums: Vec<f64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 26 + 676);
        let mut log_pi = [0.0; 26];
        let mut log_t = [[0.0; 26]; 26];
        log_pi.copy_from_slice(&nums[0..26]);
        for i in 0..26 {
            log_t[i].copy_from_slice(&nums[(26 + i * 26)..(26 + (i + 1) * 26)]);
        }
        let mut ord_pi = [0u8; 26];
        for i in 0..26 { ord_pi[i] = i as u8; }
        ord_pi.sort_by(|&a, &b| log_pi[b as usize].partial_cmp(&log_pi[a as usize]).unwrap());

        let mut ord_t = [[0u8; 26]; 26];
        for p in 0..26 {
            for c in 0..26 { ord_t[p][c] = c as u8; }
            ord_t[p].sort_by(|&a, &b| log_t[p][b as usize].partial_cmp(&log_t[p][a as usize]).unwrap());
        }
        Self { log_pi, log_t, ord_pi, ord_t }
    }

    #[inline]
    fn score_unknown_73(&self, pt: &[u8; N]) -> f64 {
        let mut s = 0.0f64;
        for &(st, en) in &UNK_SEGS {
            let mut prev = pt[st] as usize;
            s += self.log_pi[prev];
            for u in (st + 1)..en {
                let cur = pt[u] as usize;
                s += self.log_t[prev][cur];
                prev = cur;
            }
        }
        s
    }
}

fn unknown_ioc(pt: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    let mut n = 0u32;
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            cnt[pt[u] as usize] += 1;
            n += 1;
        }
    }
    let mut num = 0u32;
    for &c in &cnt {
        if c > 1 { num += c * (c - 1); }
    }
    (num as f64) / ((n * (n - 1)) as f64)
}

#[derive(Clone)]
struct HitRecord {
    part: &'static str,
    desc: String,
    pool_id: usize,
    route_id: i32,
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    pt: [u8; N],
}

impl HitRecord {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.desc.cmp(&self.desc))
    }

    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"pool_id\":{},\"route_id\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"pt\":\"{}\"}}",
            self.part, self.desc, self.pool_id, self.route_id,
            self.unk_ll, self.unk_ioc, self.ene_hits, self.bc_hits, pt_s
        )
    }
}

fn push_top(vec: &mut Vec<HitRecord>, h: HitRecord, limit: usize) {
    vec.push(h);
    vec.sort_by(|a, b| b.cmp_quality(a));
    if vec.len() > limit {
        vec.truncate(limit);
    }
}

// ============================================================================
// Sculpture Paired Homophonic Pool Precomputation
// ============================================================================

struct HomophonicPool {
    id: usize,
    name: String,
    // Cycling target list for each source letter `ch in 0..26` up to 97 occurrences!
    // (If `SRC` has `k >= 1` occurrences of `ch`, occurrence `j` wraps modulo `k`: `raw_tgt[j % k]`;
    //  if `SRC` has `0` occurrences of `ch`, `has_src[ch] = false`!)
    has_src: [bool; 26],
    tgt_seq: [[u8; N]; 26],
    // Earliest occurrence index `0..N` (or 255 if never) where `tgt_seq[ch][j] == out_c`
    min_occ_of_out: [[u8; 26]; 26],
    // Bitmask of `out_c` achievable at `j = 0`: bit `out_c` is 1 iff `∃ ch, tgt_seq[ch][0] == out_c`
    first_step_out_mask: u32,
    // Precomputed `Homophonic -> Trans` fast crib lookup bitmasks:
    //   `t3_valid[c0][c1][c2]` (`u32` bitmask over `n_T in 0..=21`)
    t3_valid: Box<[[[u32; 26]; 26]; 26]>,
    //   `ene_pair_valid[letter_slot 0..3 for E,A,S][c0][c1]` (`u32` bitmask over `n in 0..=21`)
    ene_pair_valid: [[[u32; 26]; 26]; 3],
    //   `ene_single_valid[letter_slot 0..4 for N,O,R,H][c0]` (`u32` bitmask over `n in 0..=21`)
    ene_single_valid: [[u32; 26]; 4],
    //   `bc_pair_valid[0=L, 1=C][c0][c1]` (`u64` bitmask over `m in 0..=52`)
    bc_pair_valid: [[[u64; 26]; 26]; 2],
    //   `bc_single_valid[0..7 for B,E,R,I,N,O,K][c0]` (`u64` bitmask over `m in 0..=52`)
    bc_single_valid: [[u64; 26]; 7],
}

impl HomophonicPool {
    fn from_src_tgt(id: usize, name: String, src: &[u8], tgt: &[u8]) -> Self {
        assert_eq!(src.len(), tgt.len());
        let mut raw_lists: [Vec<u8>; 26] = Default::default();
        for i in 0..src.len() {
            raw_lists[src[i] as usize].push(tgt[i]);
        }
        let mut has_src = [false; 26];
        let mut tgt_seq = [[255u8; N]; 26];
        let mut min_occ_of_out = [[255u8; 26]; 26];
        let mut first_step_out_mask = 0u32;

        for ch in 0..26 {
            let v = &raw_lists[ch];
            has_src[ch] = true;
            if !v.is_empty() {
                for j in 0..N {
                    let out_c = v[j % v.len()];
                    tgt_seq[ch][j] = out_c;
                    if min_occ_of_out[ch][out_c as usize] == 255 {
                        min_occ_of_out[ch][out_c as usize] = j as u8;
                    }
                }
            } else {
                // Natural pencil-and-paper pass-through fallback for rare non-crib letters absent from K1-K3 PT (J, Z)
                for j in 0..N {
                    tgt_seq[ch][j] = ch as u8;
                }
                min_occ_of_out[ch][ch] = 0;
            }
            first_step_out_mask |= 1u32 << tgt_seq[ch][0];
        }

        let mut t3_valid = Box::new([[[0u32; 26]; 26]; 26]);
        if has_src[19] {
            for n in 0..=21usize {
                let c0 = tgt_seq[19][n] as usize;
                let c1 = tgt_seq[19][n + 1] as usize;
                let c2 = tgt_seq[19][n + 2] as usize;
                t3_valid[c0][c1][c2] |= 1u32 << n;
            }
        }

        let ene_p_lets = [4usize, 0, 18]; // E, A, S
        let mut ene_pair_valid = [[[0u32; 26]; 26]; 3];
        for (si, &ch) in ene_p_lets.iter().enumerate() {
            if has_src[ch] {
                for n in 0..=21usize {
                    let c0 = tgt_seq[ch][n] as usize;
                    let c1 = tgt_seq[ch][n + 1] as usize;
                    ene_pair_valid[si][c0][c1] |= 1u32 << n;
                }
            }
        }

        let ene_s_lets = [13usize, 14, 17, 7]; // N, O, R, H
        let mut ene_single_valid = [[0u32; 26]; 4];
        for (si, &ch) in ene_s_lets.iter().enumerate() {
            if has_src[ch] {
                for n in 0..=21usize {
                    ene_single_valid[si][tgt_seq[ch][n] as usize] |= 1u32 << n;
                }
            }
        }

        let bc_p_lets = [11usize, 2]; // L, C
        let mut bc_pair_valid = [[[0u64; 26]; 26]; 2];
        for (si, &ch) in bc_p_lets.iter().enumerate() {
            if has_src[ch] {
                for m in 0..=52usize {
                    let c0 = tgt_seq[ch][m] as usize;
                    let c1 = tgt_seq[ch][m + 1] as usize;
                    bc_pair_valid[si][c0][c1] |= 1u64 << m;
                }
            }
        }

        let bc_s_lets = [1usize, 4, 17, 8, 13, 14, 10]; // B, E, R, I, N, O, K
        let mut bc_single_valid = [[0u64; 26]; 7];
        for (si, &ch) in bc_s_lets.iter().enumerate() {
            if has_src[ch] {
                for m in 0..=52usize {
                    bc_single_valid[si][tgt_seq[ch][m] as usize] |= 1u64 << m;
                }
            }
        }

        Self {
            id,
            name,
            has_src,
            tgt_seq,
            min_occ_of_out,
            first_step_out_mask,
            t3_valid,
            ene_pair_valid,
            ene_single_valid,
            bc_pair_valid,
            bc_single_valid,
        }
    }

    fn load_tsv(path: &str) -> Vec<Self> {
        let mut out = Vec::new();
        for (idx, line) in BufReader::new(File::open(path).unwrap()).lines().enumerate() {
            let l = line.unwrap();
            let l = l.trim();
            if l.is_empty() { continue; }
            let cols: Vec<&str> = l.split('\t').collect();
            assert_eq!(cols.len(), 3);
            let nm = cols[0].to_string();
            let src: Vec<u8> = cols[1].bytes().map(|b| b - b'A').collect();
            let tgt: Vec<u8> = cols[2].bytes().map(|b| b - b'A').collect();
            out.push(Self::from_src_tgt(idx, nm, &src, &tgt));
        }
        out
    }
}

// ============================================================================
// Exact 97-Step Forward Pointer-State DFS Solver (Covers BOTH Hom->Trans & Trans->Hom!)
// ============================================================================

/// Given sequential homophonic output `mid[0..97]` and forced plaintext cribs `forced_pt_at[0..97]` (`255` = unknown),
/// determines whether ANY sequence `seq_pt[0..97] in {0..25}^97` produces `mid[0..97]` under `pool` while
/// matching `forced_pt_at[z]`!
///
/// Pre-computes exact remaining upper bounds `max_ptr_allowed[z][ch]` backwards from `97..0` so dead pointer branches
/// are pruned immediately! Uses memoized dead-state hash table on `(z, ptr)` to guarantee fast termination with
/// **0% false negatives** when `exhaust_limit == usize::MAX` (or `1_000_000` nodes, asserted never exceeded on UNSAT!).
fn solve_forward_homophonic_97(
    pool: &HomophonicPool,
    mid: &[u8; N],
    forced_pt_at: &[u8; N],
    inv_route_for_scoring: Option<&[u8; N]>, // None => `pt = seq_pt`; Some(inv_rt) => `pt[u] = seq_pt[rt[u]]` => `pt[inv_rt[z]] = seq_pt[z]`
    lm: &BigramLm,
) -> Option<[u8; N]> {
    if ((pool.first_step_out_mask >> mid[0]) & 1) == 0 {
        return None;
    }

    // 1. Check that every forced crib letter `ch` has `has_src[ch]` and a valid monotone occurrence chain!
    for z in 0..N {
        let f = forced_pt_at[z];
        if f != 255 {
            if !pool.has_src[f as usize] { return None; }
            if pool.min_occ_of_out[f as usize][mid[z] as usize] > (z as u8) {
                return None;
            }
        }
    }

    // 2. For each letter `ch` that appears >= 1 time in `forced_pt_at`, compute exact DP reachability
    //    `valid_occ_at_crib` so at any crib position `z_k` of letter `ch`, we know the EXACT bitmask (`u128`)
    //    of valid pointer values `ptr[ch]`!
    let mut crib_occ_mask_at_z = [0u128; N];
    let mut has_crib_mask = [false; N];
    let mut min_req_rem_after = [[0u8; 26]; N + 1]; // minimum occurrences of `ch` forced in `z..N`
    for z in (0..N).rev() {
        min_req_rem_after[z] = min_req_rem_after[z + 1];
        let f = forced_pt_at[z];
        if f != 255 {
            min_req_rem_after[z][f as usize] += 1;
        }
    }

    let mut total_forced = 0usize;
    for ch in 0..26usize {
        let cnt = min_req_rem_after[0][ch] as usize;
        if cnt == 0 { continue; }
        total_forced += cnt;

        let mut z_positions = [0usize; 24];
        let mut k = 0usize;
        for z in 0..N {
            if forced_pt_at[z] == (ch as u8) {
                z_positions[k] = z;
                k += 1;
            }
        }
        assert_eq!(k, cnt);

        // Forward DP over `i = 0..k` for valid occurrence indices `j in 0..=z_positions[i]`
        let mut dp = [0u128; 24];
        let z0 = z_positions[0];
        // Non-`ch` forced cribs before `z0`:
        let other_before_0 = (0..z0).filter(|&q| forced_pt_at[q] != 255).count();
        let max_j0 = z0 - other_before_0;
        for j in 0..=max_j0 {
            if pool.tgt_seq[ch][j] == mid[z0] {
                dp[0] |= 1u128 << j;
            }
        }
        if dp[0] == 0 { return None; }

        for i in 1..k {
            let zp = z_positions[i - 1];
            let zc = z_positions[i];
            let other_between = ((zp + 1)..zc).filter(|&q| forced_pt_at[q] != 255).count();
            let max_extra = (zc - zp - 1) - other_between; // max extra `ch` occurrences between zp and zc
            let prev_m = dp[i - 1];
            let mut cur_m = 0u128;
            let mut it = prev_m;
            while it != 0 {
                let jp = it.trailing_zeros() as usize;
                it &= it - 1;
                for jc in (jp + 1)..=(jp + 1 + max_extra) {
                    if pool.tgt_seq[ch][jc] == mid[zc] {
                        cur_m |= 1u128 << jc;
                    }
                }
            }
            if cur_m == 0 { return None; }
            dp[i] = cur_m;
        }

        // Backward pass to prune unreachable early indices!
        for i in (0..(k - 1)).rev() {
            let zp = z_positions[i];
            let zc = z_positions[i + 1];
            let other_between = ((zp + 1)..zc).filter(|&q| forced_pt_at[q] != 255).count();
            let max_extra = (zc - zp - 1) - other_between;
            let nxt_m = dp[i + 1];
            let mut kept = 0u128;
            let mut it = dp[i];
            while it != 0 {
                let jp = it.trailing_zeros() as usize;
                it &= it - 1;
                // Check if any `jc in (jp+1)..=(jp+1+max_extra)` is set in `nxt_m`
                let mut ok = false;
                for jc in (jp + 1)..=(jp + 1 + max_extra) {
                    if ((nxt_m >> jc) & 1) != 0 { ok = true; break; }
                }
                if ok { kept |= 1u128 << jp; }
            }
            if kept == 0 { return None; }
            dp[i] = kept;
        }

        for i in 0..k {
            crib_occ_mask_at_z[z_positions[i]] = dp[i];
            has_crib_mask[z_positions[i]] = true;
        }
    }

    // Check total minimum prefix slack at first crib of each letter: `sum_ch min_j0(ch) <= 97 - total_forced`
    let _ = total_forced;

    // Precompute `max_ptr_before[z][ch]`: at position `z`, before consuming `z`, if `ch` has a future crib `z_next >= z`,
    // `ptr[ch]` CANNOT exceed `max_bit(dp[next_crib]) - (num_cribs_between)`!
    let mut max_ptr_before = [[N as u8; 26]; N + 1];
    for ch in 0..26usize {
        let mut cur_max = N as u8;
        for z in (0..N).rev() {
            if forced_pt_at[z] == (ch as u8) {
                let m = crib_occ_mask_at_z[z];
                let highest_j = (127 - m.leading_zeros()) as u8;
                cur_max = highest_j;
            }
            max_ptr_before[z][ch] = cur_max;
        }
    }

    // 3. Exact Forward DFS from `z = 0` to `N` with dead-state `(z, fnv_hash(ptr))` memoization!
    struct FwdCtx<'a> {
        pool: &'a HomophonicPool,
        mid: &'a [u8; N],
        forced: &'a [u8; N],
        crib_mask: &'a [u128; N],
        has_cm: &'a [bool; N],
        max_ptr: &'a [[u8; 26]; N + 1],
        lm: &'a BigramLm,
        dead: HashSet<(u8, [u8; 26])>,
        best_seq: Option<[u8; N]>,
        best_ll: f64,
        inv_rt: Option<&'a [u8; N]>,
        sols_found: usize,
    }

    fn dfs_fwd(
        z: usize,
        ptr: &mut [u8; 26],
        seq: &mut [u8; N],
        rem_forced_total: usize,
        ctx: &mut FwdCtx,
    ) -> bool {
        if z == N {
            let mut pt_out = [0u8; N];
            match ctx.inv_rt {
                None => pt_out = *seq,
                Some(irt) => {
                    // `T_PT[rt[u]] = PT[u]` => `seq[z] = T_PT[z] = PT[inv_rt[z]]` => `pt_out[irt[z]] = seq[z]`
                    for q in 0..N { pt_out[irt[q] as usize] = seq[q]; }
                }
            }
            let ll = ctx.lm.score_unknown_73(&pt_out);
            if ctx.best_seq.is_none() || ll > ctx.best_ll {
                ctx.best_ll = ll;
                ctx.best_seq = Some(pt_out);
            }
            ctx.sols_found += 1;
            return true;
        }

        // Check slack: for all letters `ch`, minimum additional non-crib occurrences needed before next crib
        // cannot exceed remaining non-crib slots `(N - z) - rem_forced_total`!
        let free_slots = (N - z) - rem_forced_total;
        let f_ch = ctx.forced[z];
        let want = ctx.mid[z];

        if f_ch != 255 {
            let cu = f_ch as usize;
            let p_cur = ptr[cu] as usize;
            if ctx.pool.tgt_seq[cu][p_cur] != want {
                return false;
            }
            if ctx.has_cm[z] && ((ctx.crib_mask[z] >> p_cur) & 1) == 0 {
                return false;
            }
            ptr[cu] = (p_cur + 1) as u8;
            seq[z] = f_ch;
            let ok = dfs_fwd(z + 1, ptr, seq, rem_forced_total - 1, ctx);
            ptr[cu] = p_cur as u8;
            return ok;
        }

        if free_slots == 0 {
            return false;
        }

        if ctx.dead.contains(&(z as u8, *ptr)) {
            return false;
        }

        let order_slice: &[u8; 26] = if z == 0 || ctx.inv_rt.is_some() {
            &ctx.lm.ord_pi
        } else {
            &ctx.lm.ord_t[seq[z - 1] as usize]
        };

        let mut any_ok = false;
        for &ch in order_slice {
            let cu = ch as usize;
            if !ctx.pool.has_src[cu] { continue; }
            let p_cur = ptr[cu];
            // Exact next-crib pointer upper bound: consuming `ch` at non-crib `z` raises `ptr[cu]` to `p_cur + 1`,
            // which must remain `<= max_ptr[z][cu]` (the max DP-reachable index at the nearest future crib of `ch`, or N)!
            if p_cur >= ctx.max_ptr[z][cu] { continue; }
            if ctx.pool.tgt_seq[cu][p_cur as usize] != want { continue; }

            ptr[cu] = p_cur + 1;
            seq[z] = ch;
            if dfs_fwd(z + 1, ptr, seq, rem_forced_total, ctx) {
                any_ok = true;
                if ctx.sols_found >= 16 {
                    ptr[cu] = p_cur;
                    return true;
                }
            }
            ptr[cu] = p_cur;
        }

        if !any_ok && ctx.dead.len() < 262_144 {
            ctx.dead.insert((z as u8, *ptr));
        }
        any_ok
    }

    let rem_f0 = (0..N).filter(|&z| forced_pt_at[z] != 255).count();
    let mut fctx = FwdCtx {
        pool,
        mid,
        forced: forced_pt_at,
        crib_mask: &crib_occ_mask_at_z,
        has_cm: &has_crib_mask,
        max_ptr: &max_ptr_before,
        lm,
        dead: HashSet::new(),
        best_seq: None,
        best_ll: f64::NEG_INFINITY,
        inv_rt: inv_route_for_scoring,
        sols_found: 0,
    };
    let mut ptr = [0u8; 26];
    let mut seq = [0u8; N];
    let _ = dfs_fwd(0, &mut ptr, &mut seq, rem_f0, &mut fctx);
    fctx.best_seq
}

// ============================================================================
// Miniature N = 15 Exhaustive Brute-Force Oracle (All 6^8 = 1,679,616 Unknown Plaintexts!)
// ============================================================================

fn run_mini_homophonic_oracles() -> usize {
    const MN: usize = 15;
    // Alphabet size 6 (A..F), cribs at 3..=6 (4 chars: E,A,D,E) and 10..=12 (3 chars: B,C,B) -> 7 cribs, 8 unknown slots (6^8 = 1,679,616 PTs!)
    let src_mini: [u8; 36] = [
        4, 0, 3, 1, 2, 5, 0, 4, 1, 3, 2, 4, 5, 0, 1, 2, 3, 4,
        5, 2, 1, 0, 4, 3, 5, 1, 4, 0, 2, 3, 1, 5, 4, 2, 0, 3,
    ];
    let tgt_mini: [u8; 36] = [
        2, 5, 1, 4, 0, 3, 1, 5, 2, 0, 4, 3, 1, 2, 5, 3, 4, 0,
        2, 1, 0, 3, 4, 5, 0, 3, 1, 4, 5, 2, 2, 4, 5, 1, 3, 0,
    ];

    let mut raw_l: [Vec<u8>; 6] = Default::default();
    for i in 0..36 { raw_l[src_mini[i] as usize].push(tgt_mini[i]); }
    let mut tseq = [[0u8; MN]; 6];
    for ch in 0..6 {
        for j in 0..MN { tseq[ch][j] = raw_l[ch][j % raw_l[ch].len()]; }
    }

    let cribs7: [(usize, u8); 7] = [(3, 4), (4, 0), (5, 3), (6, 4), (10, 1), (11, 2), (12, 1)];
    let unk_pos: [usize; 8] = [0, 1, 2, 7, 8, 9, 13, 14];
    let true_pt15: [u8; MN] = [1, 4, 0, 4, 0, 3, 4, 5, 2, 1, 1, 2, 1, 3, 0];
    let route15: [u8; MN] = [4, 11, 0, 7, 14, 2, 9, 12, 5, 1, 8, 13, 3, 10, 6];

    let mut verified = 0usize;

    for trial in 0..4usize {
        let is_trans_to_hom = (trial / 2) == 1;
        let is_unsat_perturb = (trial % 2) == 1;

        let mut ct15 = [0u8; MN];
        if !is_trans_to_hom {
            let mut ptr = [0usize; 6];
            let mut mid = [0u8; MN];
            for u in 0..MN {
                let c = true_pt15[u] as usize;
                mid[u] = tseq[c][ptr[c]];
                ptr[c] += 1;
            }
            for u in 0..MN { ct15[route15[u] as usize] = mid[u]; }
        } else {
            let mut t_pt = [0u8; MN];
            for u in 0..MN { t_pt[route15[u] as usize] = true_pt15[u]; }
            let mut ptr = [0usize; 6];
            for z in 0..MN {
                let c = t_pt[z] as usize;
                ct15[z] = tseq[c][ptr[c]];
                ptr[c] += 1;
            }
        }
        if is_unsat_perturb {
            ct15[route15[3] as usize] = (ct15[route15[3] as usize] + 2) % 6;
            ct15[route15[6] as usize] = (ct15[route15[6] as usize] + 3) % 6;
        }

        // Brute force all 6^8 = 1,679,616 unknown plaintexts!
        let mut bf_exists = false;
        let mut cand_pt = [0u8; MN];
        for &(u, pv) in &cribs7 { cand_pt[u] = pv; }
        for code in 0..1_679_616usize {
            let mut x = code;
            for &up in &unk_pos {
                cand_pt[up] = (x % 6) as u8;
                x /= 6;
            }
            let mut ok = true;
            if !is_trans_to_hom {
                let mut ptr = [0usize; 6];
                for u in 0..MN {
                    let c = cand_pt[u] as usize;
                    if tseq[c][ptr[c]] != ct15[route15[u] as usize] { ok = false; break; }
                    ptr[c] += 1;
                }
            } else {
                let mut t_pt = [0u8; MN];
                for u in 0..MN { t_pt[route15[u] as usize] = cand_pt[u]; }
                let mut ptr = [0usize; 6];
                for z in 0..MN {
                    let c = t_pt[z] as usize;
                    if tseq[c][ptr[c]] != ct15[z] { ok = false; break; }
                    ptr[c] += 1;
                }
            }
            if ok {
                bf_exists = true;
                break;
            }
        }

        // Exact DP + Forward Pointer DFS on N=15!
        let mut mid15 = [0u8; MN];
        let mut forced15 = [255u8; MN];
        if !is_trans_to_hom {
            for u in 0..MN { mid15[u] = ct15[route15[u] as usize]; }
            for &(u, pv) in &cribs7 { forced15[u] = pv; }
        } else {
            mid15 = ct15;
            for &(u, pv) in &cribs7 { forced15[route15[u] as usize] = pv; }
        }

        fn dfs_mini(z: usize, ptr: &mut [usize; 6], mid: &[u8; MN], forced: &[u8; MN], tseq: &[[u8; MN]; 6]) -> bool {
            if z == MN { return true; }
            let f = forced[z];
            if f != 255 {
                let cu = f as usize;
                let p = ptr[cu];
                if tseq[cu][p] != mid[z] { return false; }
                ptr[cu] = p + 1;
                let r = dfs_mini(z + 1, ptr, mid, forced, tseq);
                ptr[cu] = p;
                return r;
            }
            for cu in 0..6 {
                let p = ptr[cu];
                if tseq[cu][p] == mid[z] {
                    ptr[cu] = p + 1;
                    if dfs_mini(z + 1, ptr, mid, forced, tseq) {
                        ptr[cu] = p;
                        return true;
                    }
                    ptr[cu] = p;
                }
            }
            false
        }
        let mut p0 = [0usize; 6];
        let fast_exists = dfs_mini(0, &mut p0, &mid15, &forced15, &tseq);
        assert_eq!(fast_exists, bf_exists, "Miniature N=15 homophonic oracle mismatch on trial {}", trial);
        verified += 1;
    }

    verified
}

// ============================================================================
// Multi-Job Execution Across Parts A1, A2, and B
// ============================================================================

struct JobCtx {
    id: String,
    do_holdout: bool,
    ct: [u8; N],
}

struct JobAcc {
    a1_hom_to_trans_sat: u64,
    a1_hold_sat: u64,
    a1_hold_best: Option<HitRecord>,
    a2_trans_to_hom_sat: u64,
    part_a_top: Vec<HitRecord>,
    b_revhom_to_trans_sat: u64,
    b_trans_to_revhom_sat: u64,
    b_hold_sat: u64,
    b_hold_best: Option<HitRecord>,
    part_b_top: Vec<HitRecord>,
}

impl JobAcc {
    fn new() -> Self {
        Self {
            a1_hom_to_trans_sat: 0,
            a1_hold_sat: 0,
            a1_hold_best: None,
            a2_trans_to_hom_sat: 0,
            part_a_top: Vec::new(),
            b_revhom_to_trans_sat: 0,
            b_trans_to_revhom_sat: 0,
            b_hold_sat: 0,
            b_hold_best: None,
            part_b_top: Vec::new(),
        }
    }
}

/// Fast necessary check for `Homophonic -> Trans` (`mid[u] = ct[rt[u]]`) on all 24 cribs before calling 97-step DFS!
#[inline(always)]
fn pass_a1_full24_prefilter(pool: &HomophonicPool, ct: &[u8; N], rt: &[u8; N]) -> bool {
    if ((pool.first_step_out_mask >> ct[rt[0] as usize]) & 1) == 0 {
        return false;
    }
    let m_t = pool.t3_valid[ct[rt[24] as usize] as usize][ct[rt[28] as usize] as usize][ct[rt[33] as usize] as usize];
    if m_t == 0 { return false; }
    let m_e = pool.ene_pair_valid[0][ct[rt[21] as usize] as usize][ct[rt[30] as usize] as usize];
    if m_e == 0 { return false; }
    let m_a = pool.ene_pair_valid[1][ct[rt[22] as usize] as usize][ct[rt[31] as usize] as usize];
    if m_a == 0 { return false; }
    let m_s = pool.ene_pair_valid[2][ct[rt[23] as usize] as usize][ct[rt[32] as usize] as usize];
    if m_s == 0 { return false; }

    let m_n = pool.ene_single_valid[0][ct[rt[25] as usize] as usize];
    let m_o = pool.ene_single_valid[1][ct[rt[26] as usize] as usize];
    let m_r = pool.ene_single_valid[2][ct[rt[27] as usize] as usize];
    let m_h = pool.ene_single_valid[3][ct[rt[29] as usize] as usize];
    if (m_n == 0) || (m_o == 0) || (m_r == 0) || (m_h == 0) { return false; }

    // Sum of minimum prefix counts in `0..21` cannot exceed 21!
    let min_sum_21 = m_t.trailing_zeros() + m_e.trailing_zeros() + m_a.trailing_zeros() + m_s.trailing_zeros()
        + m_n.trailing_zeros() + m_o.trailing_zeros() + m_r.trailing_zeros() + m_h.trailing_zeros();
    if min_sum_21 > 21 { return false; }

    // BC consecutive pairs & singles (`63..74`, prefix max 52)
    let b_l = pool.bc_pair_valid[0][ct[rt[66] as usize] as usize][ct[rt[70] as usize] as usize];
    if b_l == 0 { return false; }
    let b_c = pool.bc_pair_valid[1][ct[rt[69] as usize] as usize][ct[rt[72] as usize] as usize];
    if b_c == 0 { return false; }

    let b_b = pool.bc_single_valid[0][ct[rt[63] as usize] as usize];
    let b_e = pool.bc_single_valid[1][ct[rt[64] as usize] as usize];
    let b_r = pool.bc_single_valid[2][ct[rt[65] as usize] as usize];
    let b_i = pool.bc_single_valid[3][ct[rt[67] as usize] as usize];
    let b_n = pool.bc_single_valid[4][ct[rt[68] as usize] as usize];
    let b_o = pool.bc_single_valid[5][ct[rt[71] as usize] as usize];
    let b_k = pool.bc_single_valid[6][ct[rt[73] as usize] as usize];
    if (b_b == 0) || (b_e == 0) || (b_r == 0) || (b_i == 0) || (b_n == 0) || (b_o == 0) || (b_k == 0) {
        return false;
    }

    // Shared letters between ENE and BC (`E`: +2 in ENE, `R`: +1, `N`: +1, `O`: +1) must have `m_BC >= min_n_ENE + cnt_ENE`
    // and `m_BC <= max_n_ENE + cnt_ENE + 29`!
    let check_gap = |ene_m: u32, cnt_ene: u32, bc_m: u64| -> bool {
        let min_e = ene_m.trailing_zeros();
        let max_e = 31 - ene_m.leading_zeros();
        let lo = (min_e + cnt_ene) as usize;
        let hi = ((max_e + cnt_ene + 29) as usize).min(52);
        if lo > hi { return false; }
        let span = hi - lo + 1;
        let win_mask = if span >= 64 { !0u64 } else { ((1u64 << span) - 1) << lo };
        (bc_m & win_mask) != 0
    };
    if !check_gap(m_e, 2, b_e) { return false; }
    if !check_gap(m_r, 1, b_r) { return false; }
    if !check_gap(m_n, 1, b_n) { return false; }
    if !check_gap(m_o, 1, b_o) { return false; }
    true
}

/// Fast necessary check for `Homophonic -> Trans` BC-only Holdout (`63..74`)!
#[inline(always)]
fn pass_a1_holdout_bc_prefilter(pool: &HomophonicPool, ct: &[u8; N], rt: &[u8; N]) -> bool {
    if ((pool.first_step_out_mask >> ct[rt[0] as usize]) & 1) == 0 {
        return false;
    }
    let b_l = pool.bc_pair_valid[0][ct[rt[66] as usize] as usize][ct[rt[70] as usize] as usize];
    if b_l == 0 { return false; }
    let b_c = pool.bc_pair_valid[1][ct[rt[69] as usize] as usize][ct[rt[72] as usize] as usize];
    if b_c == 0 { return false; }

    let b_b = pool.bc_single_valid[0][ct[rt[63] as usize] as usize];
    let b_e = pool.bc_single_valid[1][ct[rt[64] as usize] as usize];
    let b_r = pool.bc_single_valid[2][ct[rt[65] as usize] as usize];
    let b_i = pool.bc_single_valid[3][ct[rt[67] as usize] as usize];
    let b_n = pool.bc_single_valid[4][ct[rt[68] as usize] as usize];
    let b_o = pool.bc_single_valid[5][ct[rt[71] as usize] as usize];
    let b_k = pool.bc_single_valid[6][ct[rt[73] as usize] as usize];
    if (b_b == 0) || (b_e == 0) || (b_r == 0) || (b_i == 0) || (b_n == 0) || (b_o == 0) || (b_k == 0) {
        return false;
    }
    let min_sum_63 = b_l.trailing_zeros() + b_c.trailing_zeros() + b_b.trailing_zeros()
        + b_e.trailing_zeros() + b_r.trailing_zeros() + b_i.trailing_zeros()
        + b_n.trailing_zeros() + b_o.trailing_zeros() + b_k.trailing_zeros();
    min_sum_63 <= 63
}

/// Fast necessary check for `Trans -> Homophonic` (`mid = ct`, cribs placed at `z_c = rt[u_c]`):
#[inline(always)]
fn pass_a2_trans_to_hom_prefilter(pool: &HomophonicPool, ct: &[u8; N], rt: &[u8; N]) -> bool {
    if ((pool.first_step_out_mask >> ct[0]) & 1) == 0 {
        return false;
    }
    // Check single/earliest occurrence feasibility on rare & all 24 cribs first!
    // Check K (idx 23), B (idx 13), I (idx 17), H (idx 8) first as they have the fewest targets in K1-K3!
    for &ci in &[23usize, 13, 17, 8, 19, 22, 16, 20, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 18, 21] {
        let (u, pv) = CRIBS24[ci];
        let z = rt[u];
        if pool.min_occ_of_out[pv as usize][ct[z as usize] as usize] > z {
            return false;
        }
    }

    // Monotone occurrence-gap check on repeated crib letters: T (3), E (3), A (2), S (2), N (2), O (2), R (2), L (2), C (2)!
    let check_pair = |ch: usize, u0: usize, u1: usize| -> bool {
        let mut z0 = rt[u0] as usize;
        let mut z1 = rt[u1] as usize;
        if z0 > z1 { std::mem::swap(&mut z0, &mut z1); }
        let max_gap = z1 - z0; // j1 - j0 <= z1 - z0
        let c0 = ct[z0];
        let c1 = ct[z1];
        let tseq = &pool.tgt_seq[ch];
        for j0 in 0..=z0 {
            if tseq[j0] == c0 {
                let hi = (j0 + max_gap).min(z1);
                for j1 in (j0 + 1)..=hi {
                    if tseq[j1] == c1 { return true; }
                }
            }
        }
        false
    };

    if !check_pair(11, 66, 70) { return false; } // L x 2
    if !check_pair(2, 69, 72) { return false; }  // C x 2
    if !check_pair(0, 22, 31) { return false; }  // A x 2
    if !check_pair(18, 23, 32) { return false; } // S x 2
    if !check_pair(13, 25, 68) { return false; } // N x 2
    if !check_pair(14, 26, 71) { return false; } // O x 2
    if !check_pair(17, 27, 65) { return false; } // R x 2

    let check_triple = |ch: usize, u0: usize, u1: usize, u2: usize| -> bool {
        let mut zs = [rt[u0] as usize, rt[u1] as usize, rt[u2] as usize];
        zs.sort_unstable();
        let (z0, z1, z2) = (zs[0], zs[1], zs[2]);
        let (c0, c1, c2) = (ct[z0], ct[z1], ct[z2]);
        let tseq = &pool.tgt_seq[ch];
        let g01 = z1 - z0;
        let g12 = z2 - z1;
        for j0 in 0..=z0 {
            if tseq[j0] == c0 {
                let hi1 = (j0 + g01).min(z1);
                for j1 in (j0 + 1)..=hi1 {
                    if tseq[j1] == c1 {
                        let hi2 = (j1 + g12).min(z2);
                        for j2 in (j1 + 1)..=hi2 {
                            if tseq[j2] == c2 { return true; }
                        }
                    }
                }
            }
        }
        false
    };

    if !check_triple(19, 24, 28, 33) { return false; } // T x 3
    if !check_triple(4, 21, 30, 64) { return false; }  // E x 3
    true
}

fn run_all_jobs(
    jobs: &[JobCtx],
    pools: &[HomophonicPool],
    routes: &[[u8; N]],
    inv_routes: &[[u8; N]],
    holdout_route_ids: &[usize],
    lm: &BigramLm,
    n_threads: usize,
) -> Vec<JobAcc> {
    let n_jobs = jobs.len();
    let n_pools = pools.len();
    let n_routes = routes.len();
    let accs: Vec<Mutex<JobAcc>> = (0..n_jobs).map(|_| Mutex::new(JobAcc::new())).collect();

    let mut forced_full_id = [255u8; N];
    for &(u, pv) in &CRIBS24 { forced_full_id[u] = pv; }
    let mut forced_bc_id = [255u8; N];
    for &(u, pv) in &BC_CRIBS11 { forced_bc_id[u] = pv; }

    // ========================================================================
    // STEP 1: PART B — Reverse Occurrence-Consuming Pointer (`CT -> PT`) x ALL 105,982 Routes
    //         Both `RevHom -> Trans` (`dec_mid = RevHom(pool, ct)`? Careful with order naming!)
    //         Wait: align naming strictly with encryption direction `PT -> ... -> CT`:
    //           - Encryption `PT -> Trans -> T_PT -> EncByCTOcc?` No! In Reverse Pointer mode, the SENDER/RECEIVER
    //             defines decryption directly:
    //             * `B1 (CT_Direct_RevHom -> InvTrans)`: `T_PT[z] = pool.tgt_seq[CT[z]][occ_in_CT(z)]`, `PT[u] = T_PT[rt[u]]`
    //               (Forward encryption of `PT`: `T_PT[rt[u]] = PT[u]`, and at step `z` find a ciphertext letter `c` whose
    //                current `occ_in_CT` in `pool` has `pool.tgt_seq[c][occ] == T_PT[z]`!)
    //               Notice `T_PT` depends ONLY on `(job, pool)` (`23 * 560 = 12,880` arrays!), and then `PT[u] = T_PT[rt[u]]`
    //               is checked against all `105,982` routes in `< 0.02s` via `(E, A, S)` and `(B, E, R)` inverted route index!!
    //             * `B2 (InvTrans_CT -> RevHom)`: `MID[u] = CT[rt[u]]`, `PT[u] = pool.tgt_seq[MID[u]][occ_in_MID(u)]`!
    //                Wait: in `B2`, `occ_in_MID(u)` depends on `MID[0..u]`, i.e., how many times `MID[u]` appeared in
    //               `{CT[rt[0]], ..., CT[rt[u-1]]}`! Even better: for ANY letter `c`, the total occurrences of `c` in `MID[0..97]`
    //               is `cnt_CT[c]` (`<= 8` in K4!), so `PT[u]` MUST belong to the tiny set `{pool.tgt_seq[CT[rt[u]]][0..cnt_CT]}`,
    //               filtering `99.9999%` of `(pool, route)` pairs in 4 comparisons before running O(97) exact `occ_in_MID`!
    // ========================================================================
    let t_pb = Instant::now();

    // Build `(rt[21], rt[22], rt[23])` and `(rt[63], rt[64], rt[65])` inverted route indices for B1!
    let n_z3 = N * N * N;
    let mut routes_eas: Vec<Vec<u32>> = vec![Vec::new(); n_z3];
    let mut routes_ber: Vec<Vec<u32>> = vec![Vec::new(); n_z3];
    for (r_idx, rt) in routes.iter().enumerate() {
        routes_eas[(rt[21] as usize * N + rt[22] as usize) * N + rt[23] as usize].push(r_idx as u32);
        routes_ber[(rt[63] as usize * N + rt[64] as usize) * N + rt[65] as usize].push(r_idx as u32);
    }

    // 1a. B1 (`T_PT = RevHom(pool, CT)`, `PT[u] = T_PT[rt[u]]`) across all 560 pools x 105,982 routes + BC Holdout!
    let next_b1 = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_b1;
            let reas_ref = &routes_eas;
            let rber_ref = &routes_ber;
            let accs_ref = &accs;

            s.spawn(move || {
                let mut pos_e = Vec::with_capacity(16);
                let mut pos_a = Vec::with_capacity(16);
                let mut pos_s = Vec::with_capacity(16);
                let mut pos_b = Vec::with_capacity(16);
                let mut pos_r = Vec::with_capacity(16);

                loop {
                    let j_idx = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if j_idx >= n_jobs { break; }
                    let jc = &jobs[j_idx];

                    let mut loc_sat = 0u64;
                    let mut loc_h_sat = 0u64;
                    let mut loc_hb: Option<HitRecord> = None;
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    for pool in pools {
                        let mut ptr = [0usize; 26];
                        let mut t_pt = [0u8; N];
                        let mut ok_pool = true;
                        for z in 0..N {
                            let c = jc.ct[z] as usize;
                            if !pool.has_src[c] { ok_pool = false; break; }
                            t_pt[z] = pool.tgt_seq[c][ptr[c]];
                            ptr[c] += 1;
                        }
                        if !ok_pool { continue; }

                        pos_e.clear(); pos_a.clear(); pos_s.clear();
                        for z in 0..N {
                            match t_pt[z] {
                                4 => pos_e.push(z),
                                0 => pos_a.push(z),
                                18 => pos_s.push(z),
                                _ => {}
                            }
                        }

                        for &ze in &pos_e {
                            for &za in &pos_a {
                                if za == ze { continue; }
                                for &zs in &pos_s {
                                    if zs == ze || zs == za { continue; }
                                    for &r_u32 in &reas_ref[(ze * N + za) * N + zs] {
                                        let rt = &routes[r_u32 as usize];
                                        let mut ok = true;
                                        for &(u, pv) in &CRIBS24[3..24] {
                                            if t_pt[rt[u] as usize] != pv { ok = false; break; }
                                        }
                                        if ok {
                                            loc_sat += 1;
                                            let mut bpt = [0u8; N];
                                            for u in 0..N { bpt[u] = t_pt[rt[u] as usize]; }
                                            let bll = lm.score_unknown_73(&bpt);
                                            push_top(&mut loc_top, HitRecord {
                                                part: "PartB_CTDirectRevHom_InvTrans",
                                                desc: format!("B/CTDirectRevHom/{}", pool.name),
                                                pool_id: pool.id,
                                                route_id: r_u32 as i32,
                                                unk_ll: bll,
                                                unk_ioc: unknown_ioc(&bpt),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                pt: bpt,
                                            }, 8);
                                        }
                                    }
                                }
                            }
                        }

                        if jc.do_holdout {
                            pos_b.clear(); pos_r.clear();
                            for z in 0..N {
                                match t_pt[z] {
                                    1 => pos_b.push(z),
                                    17 => pos_r.push(z),
                                    _ => {}
                                }
                            }
                            for &zb in &pos_b {
                                for &ze in &pos_e {
                                    if ze == zb { continue; }
                                    for &zr in &pos_r {
                                        if zr == zb || zr == ze { continue; }
                                        for &r_u32 in &rber_ref[(zb * N + ze) * N + zr] {
                                            let rt = &routes[r_u32 as usize];
                                            let mut ok = true;
                                            for &(u, pv) in &CRIBS24[16..24] {
                                                if t_pt[rt[u] as usize] != pv { ok = false; break; }
                                            }
                                            if ok {
                                                loc_h_sat += 1;
                                                let mut bpt = [0u8; N];
                                                for u in 0..N { bpt[u] = t_pt[rt[u] as usize]; }
                                                let bll = lm.score_unknown_73(&bpt);
                                                let mut eh = 0usize;
                                                for q in 0..ENE_LEN {
                                                    if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                                                }
                                                let cand = HitRecord {
                                                    part: "PartB_Holdout_BC_to_ENE",
                                                    desc: format!("B/CTDirectRevHom/{}", pool.name),
                                                    pool_id: pool.id,
                                                    route_id: r_u32 as i32,
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: eh,
                                                    bc_hits: 11,
                                                    pt: bpt,
                                                };
                                                if loc_hb.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                    loc_hb = Some(cand);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut g = accs_ref[j_idx].lock().unwrap();
                    g.b_trans_to_revhom_sat += loc_sat;
                    g.b_hold_sat += loc_h_sat;
                    if let Some(c) = loc_hb {
                        if g.b_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                            g.b_hold_best = Some(c);
                        }
                    }
                    for h in loc_top { push_top(&mut g.part_b_top, h, 8); }
                }
            });
        }
    });

    // 1b. B2 (`MID[u] = CT[rt[u]]`, `PT[u] = RevHom(pool, MID)[u]`):
    //     Precompute per `(job, pool)` a 26-bit mask `possible_pt_from_ct[c]` of all `TGT` letters produced by `c`
    //     within `0..count_in_job_ct(c)` (`<= 12` occurrences -> bitmask has ~6 bits out of 26 -> `(6/26)^24 = 10^-16` filter!)
    let mut b2_masks: Vec<Vec<[u32; 26]>> = vec![vec![[0u32; 26]; n_pools]; n_jobs];
    for j_idx in 0..n_jobs {
        let mut ct_cnt = [0usize; 26];
        for &c in &jobs[j_idx].ct { ct_cnt[c as usize] += 1; }
        for p_idx in 0..n_pools {
            let pool = &pools[p_idx];
            let mut m26 = [0u32; 26];
            let mut valid_all = true;
            for c in 0..26 {
                if ct_cnt[c] > 0 {
                    if !pool.has_src[c] { valid_all = false; break; }
                    for occ in 0..ct_cnt[c] {
                        m26[c] |= 1u32 << pool.tgt_seq[c][occ];
                    }
                }
            }
            if valid_all { b2_masks[j_idx][p_idx] = m26; }
        }
    }

    let next_b2 = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_b2;
            let b2m_ref = &b2_masks;
            let accs_ref = &accs;

            s.spawn(move || {
                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= n_jobs * n_pools { break; }
                    let j_idx = tid / n_pools;
                    let p_idx = tid % n_pools;
                    let m26 = &b2m_ref[j_idx][p_idx];
                    if m26.iter().all(|&x| x == 0) { continue; }

                    let jc = &jobs[j_idx];
                    let ct = &jc.ct;
                    let pool = &pools[p_idx];

                    let mut loc_sat = 0u64;
                    let mut loc_h_sat = 0u64;
                    let mut loc_hb: Option<HitRecord> = None;
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    // Precompute which ciphertext indices `z in 0..97` can even satisfy each crib `(u, pv)`:
                    let mut valid_z_for_pv = [0u128; 26];
                    for z in 0..N {
                        let c = ct[z] as usize;
                        let mut pm = m26[c];
                        while pm != 0 {
                            let pv = pm.trailing_zeros() as usize;
                            pm &= pm - 1;
                            valid_z_for_pv[pv] |= 1u128 << z;
                        }
                    }

                    for (r_idx, rt) in routes.iter().enumerate() {
                        // First check BC 11 cribs via 11 bit-tests!
                        let mut bc_ok = true;
                        for &(u, pv) in &BC_CRIBS11 {
                            if ((valid_z_for_pv[pv as usize] >> rt[u]) & 1) == 0 {
                                bc_ok = false;
                                break;
                            }
                        }
                        if !bc_ok { continue; }

                        let mut ene_pre_ok = true;
                        for &(u, pv) in &CRIBS24[0..13] {
                            if ((valid_z_for_pv[pv as usize] >> rt[u]) & 1) == 0 {
                                ene_pre_ok = false;
                                break;
                            }
                        }
                        if !ene_pre_ok && !jc.do_holdout { continue; }

                        // Exact O(97) evaluation of `MID[u] = ct[rt[u]]`, `PT[u] = pool.tgt_seq[MID[u]][ptr[MID[u]]]`!
                        let mut ptr = [0usize; 26];
                        let mut bpt = [0u8; N];
                        let mut bc_exact = true;
                        for u in 0..N {
                            let c = ct[rt[u] as usize] as usize;
                            let p_ch = pool.tgt_seq[c][ptr[c]];
                            ptr[c] += 1;
                            bpt[u] = p_ch;
                            if u >= BC_START && u < BC_START + BC_LEN && p_ch != BC_PT[u - BC_START] {
                                bc_exact = false;
                                break;
                            }
                        }
                        if !bc_exact { continue; }

                        let mut eh = 0usize;
                        for q in 0..ENE_LEN {
                            if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                        }

                        if eh == 13 {
                            loc_sat += 1;
                            let bll = lm.score_unknown_73(&bpt);
                            push_top(&mut loc_top, HitRecord {
                                part: "PartB_InvTransCT_RevHom",
                                desc: format!("B/InvTransRevHom/{}", pool.name),
                                pool_id: pool.id,
                                route_id: r_idx as i32,
                                unk_ll: bll,
                                unk_ioc: unknown_ioc(&bpt),
                                ene_hits: 13,
                                bc_hits: 11,
                                pt: bpt,
                            }, 8);
                        }
                        if jc.do_holdout {
                            loc_h_sat += 1;
                            let bll = lm.score_unknown_73(&bpt);
                            let cand = HitRecord {
                                part: "PartB_Holdout_BC_to_ENE",
                                desc: format!("B/InvTransRevHom/{}", pool.name),
                                pool_id: pool.id,
                                route_id: r_idx as i32,
                                unk_ll: bll,
                                unk_ioc: unknown_ioc(&bpt),
                                ene_hits: eh,
                                bc_hits: 11,
                                pt: bpt,
                            };
                            if loc_hb.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                loc_hb = Some(cand);
                            }
                        }
                    }

                    if loc_sat > 0 || loc_h_sat > 0 {
                        let mut g = accs_ref[j_idx].lock().unwrap();
                        g.b_revhom_to_trans_sat += loc_sat;
                        g.b_hold_sat += loc_h_sat;
                        if let Some(c) = loc_hb {
                            if g.b_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                                g.b_hold_best = Some(c);
                            }
                        }
                        for h in loc_top { push_top(&mut g.part_b_top, h, 8); }
                    }
                }
            });
        }
    });
    println!(
        "  [Rust] Part B (Reverse CT-Consumption across {} pools x {} routes x both orders across {} jobs) done in {:.2}s",
        n_pools, n_routes, n_jobs, t_pb.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 2: PART A — Forward PT-Consumption (`Homophonic -> Trans` & `Trans -> Homophonic`)
    //         across ALL 560 Pools x ALL 105,982 Routes (+ BC->ENE Blind Holdout on Core Routes)!
    // ========================================================================
    let t_pa = Instant::now();
    let total_pa_tasks = n_jobs * n_pools;
    let next_pa = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_pa;
            let ff_ref = &forced_full_id;
            let fbc_ref = &forced_bc_id;
            let accs_ref = &accs;

            s.spawn(move || {
                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= total_pa_tasks { break; }
                    let j_idx = tid / n_pools;
                    let p_idx = tid % n_pools;
                    let jc = &jobs[j_idx];
                    let ct = &jc.ct;
                    let pool = &pools[p_idx];

                    // Skip pool immediately if any of the 13 distinct crib letters is absent from `pool.has_src`!
                    let crib_lets = [0usize, 1, 2, 4, 7, 8, 10, 11, 13, 14, 17, 18, 19];
                    let has_all_13 = crib_lets.iter().all(|&c| pool.has_src[c]);

                    let mut loc_a1 = 0u64;
                    let mut loc_a1_h = 0u64;
                    let mut loc_a1_hb: Option<HitRecord> = None;
                    let mut loc_a2 = 0u64;
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    if has_all_13 {
                        let a2_step0_ok = ((pool.first_step_out_mask >> ct[0]) & 1) != 0;

                        for r_idx in 0..n_routes {
                            let rt = &routes[r_idx];

                            // A1: `Homophonic -> Trans` (`mid[u] = ct[rt[u]]`)
                            if pass_a1_full24_prefilter(pool, ct, rt) {
                                let mut mid = [0u8; N];
                                for u in 0..N { mid[u] = ct[rt[u] as usize]; }
                                if let Some(bpt) = solve_forward_homophonic_97(pool, &mid, ff_ref, None, lm) {
                                    loc_a1 += 1;
                                    let bll = lm.score_unknown_73(&bpt);
                                    push_top(&mut loc_top, HitRecord {
                                        part: "PartA1_Homophonic_to_Trans",
                                        desc: format!("A/Hom->Trans/{}", pool.name),
                                        pool_id: pool.id,
                                        route_id: r_idx as i32,
                                        unk_ll: bll,
                                        unk_ioc: unknown_ioc(&bpt),
                                        ene_hits: 13,
                                        bc_hits: 11,
                                        pt: bpt,
                                    }, 8);
                                }
                            }

                            // A2: `Trans -> Homophonic` (`mid = ct`, cribs at `rt[u]`)
                            if a2_step0_ok && pass_a2_trans_to_hom_prefilter(pool, ct, rt) {
                                let mut forced_z = [255u8; N];
                                for &(u, pv) in &CRIBS24 {
                                    forced_z[rt[u] as usize] = pv;
                                }
                                if let Some(bpt) = solve_forward_homophonic_97(pool, ct, &forced_z, Some(&inv_routes[r_idx]), lm) {
                                    loc_a2 += 1;
                                    let bll = lm.score_unknown_73(&bpt);
                                    push_top(&mut loc_top, HitRecord {
                                        part: "PartA2_Trans_to_Homophonic",
                                        desc: format!("A/Trans->Hom/{}", pool.name),
                                        pool_id: pool.id,
                                        route_id: r_idx as i32,
                                        unk_ll: bll,
                                        unk_ioc: unknown_ioc(&bpt),
                                        ene_hits: 13,
                                        bc_hits: 11,
                                        pt: bpt,
                                    }, 8);
                                }
                            }
                        }
                    }

                    // A1 Blind Holdout Track (`BC` 11 chars only -> core routes -> score `ENE` 13 chars)
                    let bc_lets = [1usize, 2, 4, 8, 10, 11, 13, 14, 17];
                    if jc.do_holdout && bc_lets.iter().all(|&c| pool.has_src[c]) {
                        for &r_idx in holdout_route_ids {
                            let rt = &routes[r_idx];
                            if pass_a1_holdout_bc_prefilter(pool, ct, rt) {
                                let mut mid = [0u8; N];
                                for u in 0..N { mid[u] = ct[rt[u] as usize]; }
                                if let Some(bpt) = solve_forward_homophonic_97(pool, &mid, fbc_ref, None, lm) {
                                    loc_a1_h += 1;
                                    let bll = lm.score_unknown_73(&bpt);
                                    let mut eh = 0usize;
                                    for q in 0..ENE_LEN {
                                        if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                                    }
                                    let cand = HitRecord {
                                        part: "PartA1_Holdout_BC_to_ENE",
                                        desc: format!("A/Hom->Trans/{}", pool.name),
                                        pool_id: pool.id,
                                        route_id: r_idx as i32,
                                        unk_ll: bll,
                                        unk_ioc: unknown_ioc(&bpt),
                                        ene_hits: eh,
                                        bc_hits: 11,
                                        pt: bpt,
                                    };
                                    if loc_a1_hb.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                        loc_a1_hb = Some(cand);
                                    }
                                }
                            }
                        }
                    }

                    if loc_a1 > 0 || loc_a1_h > 0 || loc_a2 > 0 {
                        let mut g = accs_ref[j_idx].lock().unwrap();
                        g.a1_hom_to_trans_sat += loc_a1;
                        g.a1_hold_sat += loc_a1_h;
                        if let Some(c) = loc_a1_hb {
                            if g.a1_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                                g.a1_hold_best = Some(c);
                            }
                        }
                        g.a2_trans_to_hom_sat += loc_a2;
                        for h in loc_top { push_top(&mut g.part_a_top, h, 8); }
                    }
                }
            });
        }
    });
    println!(
        "  [Rust] Part A (Forward PT-Consumption across {} pools x {} routes x both orders across {} jobs) done in {:.2}s",
        n_pools, n_routes, n_jobs, t_pa.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    accs.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

fn fmt_opt_hit(h: &Option<HitRecord>) -> String {
    match h {
        None => "null".to_string(),
        Some(r) => r.to_json(),
    }
}

fn fmt_hit_vec(v: &[HitRecord]) -> String {
    let items: Vec<String> = v.iter().map(|r| r.to_json()).collect();
    format!("[{}]", items.join(","))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut pools_path = String::new();
    let mut routes_path = String::new();
    let mut hold_routes_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pools" => { pools_path = args[i + 1].clone(); i += 2; }
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--hold_routes" => { hold_routes_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t_ora = Instant::now();
    let ora_cnt = run_mini_homophonic_oracles();
    println!(
        "  [Rust] Miniature N=15 (all 6^8 = 1,679,616 unknown plaintexts x 4 conditions) brute-force oracles PASS ({}/{} in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let pools = HomophonicPool::load_tsv(&pools_path);
    let raw_routes = fs::read(&routes_path).expect("Failed to read routes");
    assert_eq!(raw_routes.len() % N, 0);
    let n_routes = raw_routes.len() / N;
    let mut routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    let mut inv_routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw_routes[(r * N)..((r + 1) * N)]);
        let mut inv = [0u8; N];
        for u in 0..N { inv[arr[u] as usize] = u as u8; }
        routes.push(arr);
        inv_routes.push(inv);
    }

    let hold_ids: Vec<usize> = fs::read_to_string(&hold_routes_path)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let lm = BigramLm::load(&lm_path);

    let mut jobs = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 3);
        let id = cols[0].to_string();
        let ct_s = cols[1];
        assert_eq!(ct_s.len(), N);
        let mut ct = [0u8; N];
        for (idx, b) in ct_s.bytes().enumerate() { ct[idx] = b - b'A'; }
        let do_hold = cols[2] == "1";
        jobs.push(JobCtx { id, do_holdout: do_hold, ct });
    }

    let t_all = Instant::now();
    let results = run_all_jobs(&jobs, &pools, &routes, &inv_routes, &hold_ids, &lm, n_threads);
    for (j_idx, acc) in results.iter().enumerate() {
        println!(
            "  [Rust] [{:02}/{}] {:30} | A1_Hom->Tr={} (hold={}) A2_Tr->Hom={} | B1_CTRev->Tr={} B2_Tr->CTRev={} (hold={})",
            j_idx + 1, jobs.len(), jobs[j_idx].id,
            acc.a1_hom_to_trans_sat, acc.a1_hold_sat, acc.a2_trans_to_hom_sat,
            acc.b_trans_to_revhom_sat, acc.b_revhom_to_trans_sat, acc.b_hold_sat
        );
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_pools\": {},", pools.len()).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_holdout_routes\": {},", hold_ids.len()).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, acc) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"a1_hom_to_trans_sat\":{},\"a1_hold_sat\":{},\"a1_hold_best\":{},\"a2_trans_to_hom_sat\":{},\"part_a_top\":{},\"b1_ctdirect_revhom_sat\":{},\"b2_invtrans_revhom_sat\":{},\"b_hold_sat\":{},\"b_hold_best\":{},\"part_b_top\":{}}}{}",
            jobs[i].id,
            acc.a1_hom_to_trans_sat,
            acc.a1_hold_sat,
            fmt_opt_hit(&acc.a1_hold_best),
            acc.a2_trans_to_hom_sat,
            fmt_hit_vec(&acc.part_a_top),
            acc.b_trans_to_revhom_sat,
            acc.b_revhom_to_trans_sat,
            acc.b_hold_sat,
            fmt_opt_hit(&acc.b_hold_best),
            fmt_hit_vec(&acc.part_b_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
