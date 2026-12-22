//! H289 Exact Global Maximum English Log-Likelihood Solver over All 24-Crib Survivors in:
//!   Part A: All 7 surviving configurations of Single Ragged Columnar Transposition x Periodic Sub
//!           from `exact_column_frontier` (w=19 p=12, w=15 p=16 x4, w=16 p=15, w=16 p=16 Trans->Sub).
//!           Enumerates EVERY active column placement (zero node cap) + ALL free-column permutations
//!           + exact Viterbi-bounded Branch-and-Bound over any undetermined key residues.
//!   Part B: Non-commuting Double Polyalphabetic Substitution (`STD(p1) <-> KRYPTOS(p2)`, no trans)
//!           across all period pairs `p1, p2 in 2..=26` with `23 <= p1 + p2 <= 28` (1,080 canonical
//!           = 2,430 H70-mode settings). Solves EVERY survivor to its mathematically exact global
//!           maximum unknown-73 bigram log-likelihood via Viterbi Max-Sum Admissible Branch-and-Bound!
//!
//! Includes runtime brute-force optimality oracle verifying Viterbi BnB == exhaustive 26^3 enumeration.

use std::cmp::Ordering;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_NODES: usize = 32; // p1 + p2 <= 28
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIBS: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13), (69, 2),
    (70, 11), (71, 14), (72, 2), (73, 10),
];
const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct BigramLm {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl BigramLm {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("read LM");
        let nums: Vec<f64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 26 + 676);
        let mut log_pi = [0.0; 26];
        let mut log_t = [[0.0; 26]; 26];
        log_pi.copy_from_slice(&nums[0..26]);
        for i in 0..26 {
            log_t[i].copy_from_slice(&nums[(26 + i * 26)..(26 + (i + 1) * 26)]);
        }
        Self { log_pi, log_t }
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

    /// Mathematically exact admissible upper bound on `score_unknown_73(pt)` for any `pt`
    /// satisfying `(dom[u] >> pt[u]) & 1 == 1` at all unknown positions `u`, via Viterbi Max-Sum DP!
    #[inline]
    fn viterbi_upper_bound(&self, dom: &[u32; N]) -> f64 {
        let mut total_ub = 0.0f64;
        let mut dp_prev = [f64::NEG_INFINITY; 26];
        let mut dp_curr = [f64::NEG_INFINITY; 26];

        for &(st, en) in &UNK_SEGS {
            let m0 = dom[st];
            if m0.is_power_of_two() {
                let c0 = m0.trailing_zeros() as usize;
                dp_prev.fill(f64::NEG_INFINITY);
                dp_prev[c0] = self.log_pi[c0];
            } else {
                for a in 0..26 {
                    dp_prev[a] = if ((m0 >> a) & 1) != 0 {
                        self.log_pi[a]
                    } else {
                        f64::NEG_INFINITY
                    };
                }
            }

            let mut prev_mask = m0;
            for u in (st + 1)..en {
                let cur_mask = dom[u];
                if prev_mask.is_power_of_two() && cur_mask.is_power_of_two() {
                    let a = prev_mask.trailing_zeros() as usize;
                    let b = cur_mask.trailing_zeros() as usize;
                    let v = dp_prev[a] + self.log_t[a][b];
                    dp_prev[a] = f64::NEG_INFINITY;
                    dp_prev[b] = v;
                } else {
                    dp_curr.fill(f64::NEG_INFINITY);
                    let mut pm = prev_mask;
                    while pm != 0 {
                        let a = pm.trailing_zeros() as usize;
                        pm &= pm - 1;
                        let base_v = dp_prev[a];
                        let row = &self.log_t[a];
                        let mut cm = cur_mask;
                        while cm != 0 {
                            let b = cm.trailing_zeros() as usize;
                            cm &= cm - 1;
                            let cand = base_v + row[b];
                            if cand > dp_curr[b] {
                                dp_curr[b] = cand;
                            }
                        }
                    }
                    dp_prev = dp_curr;
                }
                prev_mask = cur_mask;
            }

            let mut seg_best = f64::NEG_INFINITY;
            let mut pm = prev_mask;
            while pm != 0 {
                let a = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                if dp_prev[a] > seg_best {
                    seg_best = dp_prev[a];
                }
            }
            total_ub += seg_best;
        }
        total_ub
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
        if c > 1 {
            num += c * (c - 1);
        }
    }
    (num as f64) / ((n * (n - 1)) as f64)
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AlphaData {
    name: &'static str,
    to_idx: [u8; 26],
    to_char: [u8; 26],
}

impl AlphaData {
    fn new(name: &'static str, s: &str) -> Self {
        let mut to_idx = [0u8; 26];
        let mut to_char = [0u8; 26];
        for (i, b) in s.bytes().enumerate() {
            let v = b - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        Self { name, to_idx, to_char }
    }
}

// ============================================================================
// PART A: Single Columnar Frontier 7 Settings — Complete Uncapped Optimization
// ============================================================================

#[derive(Clone, Copy)]
struct FrontierSpec {
    name: &'static str,
    w: usize,
    p: usize,
    alpha_idx: usize, // 0=STD, 1=KRY
    mode: u8,         // 0=Vig, 1=Beau
    sub_on_ct: bool,  // false = Sub->Trans, true = Trans->Sub
}

const FRONTIER_7: [FrontierSpec; 7] = [
    FrontierSpec { name: "w19_p12_KRY_Vig_SubTrans_fwd", w: 19, p: 12, alpha_idx: 1, mode: 0, sub_on_ct: false },
    FrontierSpec { name: "w15_p16_STD_Vig_SubTrans_fwd", w: 15, p: 16, alpha_idx: 0, mode: 0, sub_on_ct: false },
    FrontierSpec { name: "w15_p16_STD_Beau_SubTrans_fwd", w: 15, p: 16, alpha_idx: 0, mode: 1, sub_on_ct: false },
    FrontierSpec { name: "w15_p16_KRY_Vig_SubTrans_fwd", w: 15, p: 16, alpha_idx: 1, mode: 0, sub_on_ct: false },
    FrontierSpec { name: "w15_p16_KRY_Beau_SubTrans_fwd", w: 15, p: 16, alpha_idx: 1, mode: 1, sub_on_ct: false },
    FrontierSpec { name: "w16_p15_STD_Vig_SubTrans_fwd", w: 16, p: 15, alpha_idx: 0, mode: 0, sub_on_ct: false },
    FrontierSpec { name: "w16_p16_STD_Vig_TransSub_fwd", w: 16, p: 16, alpha_idx: 0, mode: 0, sub_on_ct: true },
];

fn gen_length_patterns(w: usize, rem: usize) -> Vec<u32> {
    let mut out = Vec::new();
    fn rec(pos: usize, w: usize, left: usize, cur: u32, out: &mut Vec<u32>) {
        if left == 0 {
            out.push(cur);
            return;
        }
        if pos + left > w {
            return;
        }
        rec(pos + 1, w, left - 1, cur | (1u32 << pos), out);
        rec(pos + 1, w, left, cur, out);
    }
    rec(0, w, rem, 0, &mut out);
    out
}

#[inline(always)]
fn k_req_val(pt_idx: u8, ct_idx: u8, mode: u8) -> u8 {
    if mode == 0 { (ct_idx + 26 - pt_idx) % 26 } else { (ct_idx + pt_idx) % 26 }
}

#[inline(always)]
fn dec_val(ct_idx: u8, k: u8, mode: u8) -> u8 {
    if mode == 0 { (ct_idx + 26 - k) % 26 } else { (k + 26 - ct_idx) % 26 }
}

#[derive(Clone, Copy, Default)]
struct SlotReq {
    valid: bool,
    len: u8,
    res: [u8; 3],
    kv: [u8; 3],
}

#[derive(Clone)]
struct PartAResult {
    spec_name: &'static str,
    w: usize,
    p: usize,
    active_assignments: u64,
    total_pi_key_solutions: u128,
    dfs_nodes: u64,
    bnb_nodes: u64,
    best_unk_ll: f64,
    best_unk_ioc: f64,
    best_pi: Vec<usize>,
    best_key: Vec<u8>,
    best_pt: [u8; N],
}

fn gen_small_perms(items: &[usize]) -> Vec<Vec<usize>> {
    if items.is_empty() {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    fn rec(rem: &[usize], cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if cur.len() == rem.len() {
            out.push(cur.clone());
            return;
        }
        for i in 0..rem.len() {
            if !used[i] {
                used[i] = true;
                cur.push(rem[i]);
                rec(rem, cur, used, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    let mut cur = Vec::with_capacity(items.len());
    let mut used = vec![false; items.len()];
    rec(items, &mut cur, &mut used, &mut out);
    out
}

/// Exact maximization over undetermined key residues `free_res` for a fixed permutation `pi`.
fn maximize_free_key_residues(
    ct_idx: &[u8; N],
    alpha: &AlphaData,
    pt_to_ct: &[usize; N],
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    base_key: &[u8; 20],
    lm: &BigramLm,
    bnb_nodes: &mut u64,
) -> (f64, [u8; 20], [u8; N]) {
    let free_res: Vec<usize> = (0..p).filter(|&r| base_key[r] == 255).collect();
    let mut key = *base_key;
    for &r in &free_res {
        key[r] = 0;
    }

    let decode_pt = |k: &[u8; 20]| -> [u8; N] {
        let mut pt = [0u8; N];
        for u in 0..N {
            let z = pt_to_ct[u];
            let res = if sub_on_ct { z % p } else { u % p };
            let pv = dec_val(ct_idx[z], k[res], mode);
            pt[u] = alpha.to_char[pv as usize];
        }
        pt
    };

    if free_res.is_empty() {
        let pt = decode_pt(&key);
        return (lm.score_unknown_73(&pt), key, pt);
    }
    if free_res.len() == 1 {
        let r0 = free_res[0];
        let mut best_ll = f64::NEG_INFINITY;
        let mut best_k = key;
        let mut best_pt = [0u8; N];
        for v in 0..26u8 {
            key[r0] = v;
            let pt = decode_pt(&key);
            let ll = lm.score_unknown_73(&pt);
            if ll > best_ll {
                best_ll = ll;
                best_k = key;
                best_pt = pt;
            }
        }
        return (best_ll, best_k, best_pt);
    }

    // Build initial strong lower bound via ICM coordinate ascent
    let mut best_k = key;
    let pt_init = decode_pt(&best_k);
    let mut best_ll = lm.score_unknown_73(&pt_init);
    for _pass in 0..4 {
        let mut imp = false;
        for &r in &free_res {
            let mut loc_v = best_k[r];
            for v in 0..26u8 {
                best_k[r] = v;
                let pt = decode_pt(&best_k);
                let ll = lm.score_unknown_73(&pt);
                if ll > best_ll + 1e-12 {
                    best_ll = ll;
                    loc_v = v;
                    imp = true;
                }
            }
            best_k[r] = loc_v;
        }
        if !imp { break; }
    }

    // Exact Branch-and-Bound with Viterbi Max-Sum Admissible Upper Bound
    let mut pos_res = [0usize; N];
    let mut base_dom = [0u32; N];
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            let z = pt_to_ct[u];
            let res = if sub_on_ct { z % p } else { u % p };
            pos_res[u] = res;
            if base_key[res] != 255 {
                let pch = alpha.to_char[dec_val(ct_idx[z], base_key[res], mode) as usize];
                base_dom[u] = 1u32 << pch;
            } else {
                base_dom[u] = 0x03ff_ffff;
            }
        }
    }

    // Map each residue to list of unknown positions using it
    let mut res_positions: Vec<Vec<usize>> = vec![Vec::new(); p];
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            res_positions[pos_res[u]].push(u);
        }
    }
    let mut ordered_free = free_res.clone();
    ordered_free.sort_by_key(|&r| std::cmp::Reverse(res_positions[r].len()));

    #[allow(clippy::too_many_arguments)]
    fn dfs_res_bnb(
        depth: usize,
        ordered_free: &[usize],
        res_positions: &[Vec<usize>],
        ct_idx: &[u8; N],
        alpha: &AlphaData,
        pt_to_ct: &[usize; N],
        mode: u8,
        lm: &BigramLm,
        dom: &mut [u32; N],
        cur_k: &mut [u8; 20],
        best_ll: &mut f64,
        best_k: &mut [u8; 20],
        bnb_nodes: &mut u64,
    ) {
        *bnb_nodes += 1;
        let ub = lm.viterbi_upper_bound(dom);
        if ub <= *best_ll + 1e-11 {
            return;
        }
        if depth == ordered_free.len() {
            // Exact evaluation (ub == exact score when all domains are singletons!)
            if ub > *best_ll {
                *best_ll = ub;
                *best_k = *cur_k;
            }
            return;
        }
        let r = ordered_free[depth];
        if res_positions[r].is_empty() {
            // Unused in unknown-73: value 0 achieves the identical score as all 26 values
            cur_k[r] = 0;
            dfs_res_bnb(depth + 1, ordered_free, res_positions, ct_idx, alpha, pt_to_ct, mode, lm, dom, cur_k, best_ll, best_k, bnb_nodes);
            return;
        }
        for kv in 0..26u8 {
            cur_k[r] = kv;
            for &u in &res_positions[r] {
                let z = pt_to_ct[u];
                let pch = alpha.to_char[dec_val(ct_idx[z], kv, mode) as usize];
                dom[u] = 1u32 << pch;
            }
            dfs_res_bnb(depth + 1, ordered_free, res_positions, ct_idx, alpha, pt_to_ct, mode, lm, dom, cur_k, best_ll, best_k, bnb_nodes);
        }
        for &u in &res_positions[r] {
            dom[u] = 0x03ff_ffff;
        }
    }

    let mut cur_k = *base_key;
    for &r in &ordered_free { cur_k[r] = 0; }
    let mut dom = base_dom;
    dfs_res_bnb(
        0, &ordered_free, &res_positions, ct_idx, alpha, pt_to_ct, mode, lm,
        &mut dom, &mut cur_k, &mut best_ll, &mut best_k, bnb_nodes,
    );
    let best_pt = decode_pt(&best_k);
    (best_ll, best_k, best_pt)
}

fn solve_part_a_setting(
    ct_std: &[u8; N],
    spec: &FrontierSpec,
    alphas: &[AlphaData; 2],
    lm: &BigramLm,
) -> PartAResult {
    let alpha = &alphas[spec.alpha_idx];
    let w = spec.w;
    let p = spec.p;
    let mode = spec.mode;
    let sub_on_ct = spec.sub_on_ct;

    let mut ct_idx = [0u8; N];
    for i in 0..N {
        ct_idx[i] = alpha.to_idx[ct_std[i] as usize];
    }
    let mut pt_crib_idx = [0u8; 24];
    for (ci, &(_, ch)) in CRIBS.iter().enumerate() {
        pt_crib_idx[ci] = alpha.to_idx[ch as usize];
    }

    let full_rows = N / w;
    let rem = N % w;
    let patterns = gen_length_patterns(w, rem);

    let mut col_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
    for (ci, &(pos, _)) in CRIBS.iter().enumerate() {
        col_cribs[pos % w].push((pos, pt_crib_idx[ci], pos / w));
    }
    let active_cols: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
    let free_long: Vec<usize> = (0..rem).filter(|&c| col_cribs[c].is_empty()).collect();
    let free_short: Vec<usize> = (rem..w).filter(|&c| col_cribs[c].is_empty()).collect();
    let fl_perms = gen_small_perms(&free_long);
    let fs_perms = gen_small_perms(&free_short);
    let free_col_mult = (fl_perms.len() * fs_perms.len()) as u128;

    let n_act = active_cols.len();
    let col_is_long: Vec<bool> = active_cols.iter().map(|&c| c < rem).collect();
    let col_ncribs: Vec<usize> = active_cols.iter().map(|&c| col_cribs[c].len()).collect();

    let mut dfs_nodes = 0u64;
    let mut bnb_nodes = 0u64;
    let mut active_assignments = 0u64;
    let mut total_pi_key_solutions: u128 = 0;

    let mut best_unk_ll = f64::NEG_INFINITY;
    let mut best_unk_ioc = 0.0f64;
    let mut best_pi: Vec<usize> = Vec::new();
    let mut best_key: Vec<u8> = Vec::new();
    let mut best_pt = [0u8; N];

    for &pat in &patterns {
        let mut off = [0usize; 24];
        let mut cur = 0usize;
        for k in 0..w {
            off[k] = cur;
            cur += full_rows + (((pat >> k) & 1) as usize);
        }
        let long_mask: u32 = pat;
        let short_mask: u32 = ((1u32 << w) - 1) & !pat;

        let mut slots = [[SlotReq::default(); 24]; 24];
        let mut init_dom = [0u32; 24];
        let mut pat_impossible = false;

        for ai in 0..n_act {
            let need_mask = if col_is_long[ai] { long_mask } else { short_mask };
            let mut dom = 0u32;
            for rank in 0..w {
                if ((need_mask >> rank) & 1) == 0 {
                    continue;
                }
                let base = off[rank];
                let mut sc = SlotReq { valid: true, len: 0, res: [0; 3], kv: [0; 3] };
                for &(pt_pos, pt_v, row) in &col_cribs[active_cols[ai]] {
                    let i_ct = base + row;
                    let res = (if sub_on_ct { i_ct % p } else { pt_pos % p }) as u8;
                    let req = k_req_val(pt_v, ct_idx[i_ct], mode);
                    let mut dup = false;
                    for j in 0..(sc.len as usize) {
                        if sc.res[j] == res {
                            if sc.kv[j] != req {
                                sc.valid = false;
                            }
                            dup = true;
                            break;
                        }
                    }
                    if !sc.valid { break; }
                    if !dup {
                        let l = sc.len as usize;
                        sc.res[l] = res;
                        sc.kv[l] = req;
                        sc.len += 1;
                    }
                }
                if sc.valid {
                    slots[ai][rank] = sc;
                    dom |= 1u32 << rank;
                }
            }
            if dom == 0 {
                pat_impossible = true;
                break;
            }
            init_dom[ai] = dom;
        }
        if pat_impossible {
            continue;
        }

        // Collect all valid active assignments for this length pattern
        let mut found_active: Vec<([Option<usize>; 24], [u8; 20])> = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn dfs_all(
            depth: usize,
            n_act: usize,
            active_cols: &[usize],
            col_ncribs: &[usize],
            slots: &[[SlotReq; 24]; 24],
            dom: &[u32; 24],
            placed_ai: u32,
            used_ranks: u32,
            assigned_pi: &mut [Option<usize>; 24],
            key: &mut [u8; 20],
            nodes: &mut u64,
            out: &mut Vec<([Option<usize>; 24], [u8; 20])>,
        ) {
            *nodes += 1;
            if depth == n_act {
                out.push((*assigned_pi, *key));
                return;
            }
            // MRV variable selection
            let mut best_ai = 0usize;
            let mut best_cnt = 99usize;
            let mut best_nc = 0usize;
            for ai in 0..n_act {
                if ((placed_ai >> ai) & 1) != 0 { continue; }
                let avail = dom[ai] & !used_ranks;
                let cnt = avail.count_ones() as usize;
                if cnt == 0 { return; }
                let nc = col_ncribs[ai];
                if cnt < best_cnt || (cnt == best_cnt && nc > best_nc) {
                    best_cnt = cnt;
                    best_nc = nc;
                    best_ai = ai;
                }
            }

            let mut avail = dom[best_ai] & !used_ranks;
            let next_placed = placed_ai | (1u32 << best_ai);
            while avail != 0 {
                let rank = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                let sc = &slots[best_ai][rank];
                let mut ok = true;
                let mut set_mask = 0u32;
                for i in 0..(sc.len as usize) {
                    let r = sc.res[i] as usize;
                    if key[r] == 255 {
                        key[r] = sc.kv[i];
                        set_mask |= 1u32 << r;
                    } else if key[r] != sc.kv[i] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let next_used = used_ranks | (1u32 << rank);
                    let mut next_dom = *dom;
                    let mut wipe = false;
                    for aj in 0..n_act {
                        if ((next_placed >> aj) & 1) != 0 { continue; }
                        let mut m = next_dom[aj] & !next_used;
                        let mut filt = 0u32;
                        while m != 0 {
                            let rk = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let sc2 = &slots[aj][rk];
                            let mut comp = sc2.valid;
                            if comp {
                                for k in 0..(sc2.len as usize) {
                                    let ck = key[sc2.res[k] as usize];
                                    if ck != 255 && ck != sc2.kv[k] {
                                        comp = false;
                                        break;
                                    }
                                }
                            }
                            if comp {
                                filt |= 1u32 << rk;
                            }
                        }
                        if filt == 0 {
                            wipe = true;
                            break;
                        }
                        next_dom[aj] = filt;
                    }
                    if !wipe {
                        assigned_pi[rank] = Some(active_cols[best_ai]);
                        dfs_all(
                            depth + 1, n_act, active_cols, col_ncribs, slots, &next_dom,
                            next_placed, next_used, assigned_pi, key, nodes, out,
                        );
                        assigned_pi[rank] = None;
                    }
                }
                let mut sm = set_mask;
                while sm != 0 {
                    let r = sm.trailing_zeros() as usize;
                    sm &= sm - 1;
                    key[r] = 255;
                }
            }
        }

        let mut assigned_pi = [None; 24];
        let mut key = [255u8; 20];
        dfs_all(
            0, n_act, &active_cols, &col_ncribs, &slots, &init_dom,
            0, 0, &mut assigned_pi, &mut key, &mut dfs_nodes, &mut found_active,
        );

        for (asg, k_base) in found_active {
            active_assignments += 1;
            let n_free_res = (0..p).filter(|&r| k_base[r] == 255).count() as u32;
            total_pi_key_solutions += free_col_mult * 26u128.pow(n_free_res);

            // Enumerate ALL free-column permutations (fl_perms x fs_perms) and exact-maximize free residues
            let free_long_ranks: Vec<usize> = (0..w).filter(|&rk| asg[rk].is_none() && ((pat >> rk) & 1) != 0).collect();
            let free_short_ranks: Vec<usize> = (0..w).filter(|&rk| asg[rk].is_none() && ((pat >> rk) & 1) == 0).collect();

            for flp in &fl_perms {
                for fsp in &fs_perms {
                    let mut pi = vec![0usize; w];
                    for rk in 0..w {
                        if let Some(c) = asg[rk] {
                            pi[rk] = c;
                        }
                    }
                    for (idx, &rk) in free_long_ranks.iter().enumerate() {
                        pi[rk] = flp[idx];
                    }
                    for (idx, &rk) in free_short_ranks.iter().enumerate() {
                        pi[rk] = fsp[idx];
                    }

                    let mut pt_to_ct = [0usize; N];
                    for rk in 0..w {
                        let c = pi[rk];
                        let clen = if c < rem { full_rows + 1 } else { full_rows };
                        let base = off[rk];
                        for r in 0..clen {
                            pt_to_ct[r * w + c] = base + r;
                        }
                    }

                    let (ll, opt_k, opt_pt) = maximize_free_key_residues(
                        &ct_idx, alpha, &pt_to_ct, p, mode, sub_on_ct, &k_base, lm, &mut bnb_nodes,
                    );
                    if ll > best_unk_ll {
                        best_unk_ll = ll;
                        best_unk_ioc = unknown_ioc(&opt_pt);
                        best_pi = pi;
                        best_key = opt_k[0..p].to_vec();
                        best_pt = opt_pt;
                    }
                }
            }
        }
    }

    PartAResult {
        spec_name: spec.name,
        w,
        p,
        active_assignments,
        total_pi_key_solutions,
        dfs_nodes,
        bnb_nodes,
        best_unk_ll,
        best_unk_ioc,
        best_pi,
        best_key,
        best_pt,
    }
}

// ============================================================================
// PART B: Non-Commuting Double Polyalphabetic (p1+p2 in 23..=28) Exact Viterbi BnB
// ============================================================================

struct Layer1D {
    enc: [[u8; 26]; 26],
    dec: [[u8; 26]; 26],
    kfp: [[u8; 26]; 26],
}

impl Layer1D {
    fn new(alpha: &str, mode: u8) -> Self {
        let b = alpha.as_bytes();
        let mut to_char = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for i in 0..26 {
            let v = b[i] - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        let mut enc = [[0u8; 26]; 26];
        let mut dec = [[0u8; 26]; 26];
        let mut kfp = [[0u8; 26]; 26];
        for p in 0..26 {
            let pi = to_idx[p] as usize;
            for k in 0..26 {
                let ci = if mode == 0 { (pi + k) % 26 } else { (k + 26 - pi) % 26 };
                enc[p][k] = to_char[ci];
            }
        }
        for c in 0..26 {
            let ci = to_idx[c] as usize;
            for k in 0..26 {
                let pi = if mode == 0 { (ci + 26 - k) % 26 } else { (k + 26 - ci) % 26 };
                dec[c][k] = to_char[pi];
            }
        }
        for p in 0..26 {
            let pi = to_idx[p] as usize;
            for c in 0..26 {
                let ci = to_idx[c] as usize;
                let k = if mode == 0 { (ci + 26 - pi) % 26 } else { (ci + pi) % 26 };
                kfp[p][c] = k as u8;
            }
        }
        Self { enc, dec, kfp }
    }
}

#[allow(dead_code)]
struct NonCommCfg {
    name: &'static str,
    mult: u64,
    dec_pair: [[[u8; 26]; 26]; 26],
    ef: [[[u8; 26]; 26]; 26],
    ei: [[[u8; 26]; 26]; 26],
}

impl NonCommCfg {
    fn new(name: &'static str, a1: &str, m1: u8, a2: &str, m2: u8, mult: u64) -> Self {
        let l1 = Layer1D::new(a1, m1);
        let l2 = Layer1D::new(a2, m2);
        let mut ef = [[[0u8; 26]; 26]; 26];
        let mut ei = [[[0u8; 26]; 26]; 26];
        let mut dec_pair = [[[0u8; 26]; 26]; 26];
        for pt in 0..26 {
            for ct in 0..26 {
                for x in 0..26 { ef[pt][ct][x] = l2.kfp[l1.enc[pt][x] as usize][ct]; }
                for y in 0..26 { ei[pt][ct][y] = l1.kfp[pt][l2.dec[ct][y] as usize]; }
            }
        }
        for ct in 0..26 {
            for x in 0..26 {
                for y in 0..26 {
                    dec_pair[ct][x][y] = l1.dec[l2.dec[ct][y] as usize][x];
                }
            }
        }
        Self { name, mult, dec_pair, ef, ei }
    }
}

fn build_8_noncomm_cfgs() -> Vec<NonCommCfg> {
    vec![
        NonCommCfg::new("STD(Vig)->KRY(Vig)", STD_ALPHA, 0, KRY_ALPHA, 0, 4),
        NonCommCfg::new("STD(Vig)->KRY(Beau)", STD_ALPHA, 0, KRY_ALPHA, 1, 2),
        NonCommCfg::new("STD(Beau)->KRY(Vig)", STD_ALPHA, 1, KRY_ALPHA, 0, 2),
        NonCommCfg::new("STD(Beau)->KRY(Beau)", STD_ALPHA, 1, KRY_ALPHA, 1, 1),
        NonCommCfg::new("KRY(Vig)->STD(Vig)", KRY_ALPHA, 0, STD_ALPHA, 0, 4),
        NonCommCfg::new("KRY(Vig)->STD(Beau)", KRY_ALPHA, 0, STD_ALPHA, 1, 2),
        NonCommCfg::new("KRY(Beau)->STD(Vig)", KRY_ALPHA, 1, STD_ALPHA, 0, 2),
        NonCommCfg::new("KRY(Beau)->STD(Beau)", KRY_ALPHA, 1, STD_ALPHA, 1, 1),
    ]
}

#[derive(Clone)]
struct PartBCand {
    cfg_idx: usize,
    p1: usize,
    p2: usize,
    total_key_pairs: u128,
    bnb_nodes: u64,
    unk_ll: f64,
    unk_ioc: f64,
    k1: Vec<u8>,
    k2: Vec<u8>,
    pt: [u8; N],
}

impl PartBCand {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.cfg_idx.cmp(&self.cfg_idx))
            .then_with(|| other.p1.cmp(&self.p1))
            .then_with(|| other.p2.cmp(&self.p2))
    }
}

/// Exact bipartite solver + exact Viterbi Max-Sum Branch-and-Bound over ALL valid component root tuples!
fn solve_part_b_exact_global_max(
    ct: &[u8; N],
    cfg_idx: usize,
    cfg: &NonCommCfg,
    p1: usize,
    p2: usize,
    lm: &BigramLm,
    force_bnb_for_oracle: bool,
) -> Option<PartBCand> {
    let n_nodes = p1 + p2;
    let mut deg = [0usize; MAX_NODES];
    let mut adj_to = [[0usize; 24]; MAX_NODES];
    let mut adj_pt = [[0u8; 24]; MAX_NODES];
    let mut adj_ct = [[0u8; 24]; MAX_NODES];
    let mut adj_dir = [[0u8; 24]; MAX_NODES];
    let mut adj_eid = [[0usize; 24]; MAX_NODES];

    for (eid, &(u_pos, pt)) in CRIBS.iter().enumerate() {
        let c = ct[u_pos];
        let u = u_pos % p1;
        let v = p1 + (u_pos % p2);
        let du = deg[u];
        adj_to[u][du] = v; adj_pt[u][du] = pt; adj_ct[u][du] = c; adj_dir[u][du] = 0; adj_eid[u][du] = eid;
        deg[u] += 1;
        let dv = deg[v];
        adj_to[v][dv] = u; adj_pt[v][dv] = pt; adj_ct[v][dv] = c; adj_dir[v][dv] = 1; adj_eid[v][dv] = eid;
        deg[v] += 1;
    }

    let mut visited = [false; MAX_NODES];
    let mut edge_used = [false; 24];
    let mut n_comps = 0usize;
    let mut comp_nodes: Vec<Vec<usize>> = Vec::new();
    let mut comp_cnt: Vec<usize> = Vec::new();
    let mut comp_assigns = Box::new([[[0u8; MAX_NODES]; 26]; MAX_NODES]);
    let mut node_comp = [0usize; MAX_NODES];
    let mut total_key_pairs: u128 = 1;

    for start in 0..n_nodes {
        if visited[start] { continue; }
        visited[start] = true;
        let mut q = vec![start];
        let mut qh = 0usize;
        let mut tree: Vec<(usize, usize, u8, u8, u8)> = Vec::new();
        let mut cycs: Vec<(usize, usize, u8, u8)> = Vec::new();
        while qh < q.len() {
            let cur = q[qh];
            qh += 1;
            node_comp[cur] = n_comps;
            for ei in 0..deg[cur] {
                let eid = adj_eid[cur][ei];
                if edge_used[eid] { continue; }
                edge_used[eid] = true;
                let nxt = adj_to[cur][ei];
                let pt = adj_pt[cur][ei];
                let cv = adj_ct[cur][ei];
                let dir = adj_dir[cur][ei];
                if !visited[nxt] {
                    visited[nxt] = true;
                    q.push(nxt);
                    tree.push((cur, nxt, pt, cv, dir));
                } else {
                    let (ul, vr) = if dir == 0 { (cur, nxt) } else { (nxt, cur) };
                    cycs.push((ul, vr, pt, cv));
                }
            }
        }

        let mut valid_idx = 0usize;
        let mut assign = [0u8; MAX_NODES];
        for r_val in 0..26u8 {
            assign[start] = r_val;
            for &(par, ch, pt, cv, dir) in &tree {
                let pv = assign[par] as usize;
                assign[ch] = if dir == 0 { cfg.ef[pt as usize][cv as usize][pv] } else { cfg.ei[pt as usize][cv as usize][pv] };
            }
            let mut ok = true;
            for &(ul, vr, pt, cv) in &cycs {
                if assign[vr] != cfg.ef[pt as usize][cv as usize][assign[ul] as usize] {
                    ok = false;
                    break;
                }
            }
            if ok {
                for &nd in &q {
                    comp_assigns[n_comps][valid_idx][nd] = assign[nd];
                }
                valid_idx += 1;
            }
        }
        if valid_idx == 0 {
            return None;
        }
        total_key_pairs *= valid_idx as u128;
        comp_nodes.push(q);
        comp_cnt.push(valid_idx);
        n_comps += 1;
    }

    let decode_sel = |sel: &[usize; MAX_NODES]| -> ([u8; MAX_NODES], [u8; N]) {
        let mut keys = [0u8; MAX_NODES];
        for c in 0..n_comps {
            let idx = sel[c];
            for &nd in &comp_nodes[c] {
                keys[nd] = comp_assigns[c][idx][nd];
            }
        }
        let mut pt = [0u8; N];
        for u in 0..N {
            let x = keys[u % p1] as usize;
            let y = keys[p1 + (u % p2)] as usize;
            pt[u] = cfg.dec_pair[ct[u] as usize][x][y];
        }
        (keys, pt)
    };

    if total_key_pairs <= 1024 && !force_bnb_for_oracle {
        let mut cur_sel = [0usize; MAX_NODES];
        let mut best_sel = [0usize; MAX_NODES];
        let mut best_ll = f64::NEG_INFINITY;
        let mut bnb_nodes = 0u64;
        loop {
            bnb_nodes += 1;
            let (_, pt) = decode_sel(&cur_sel);
            let ll = lm.score_unknown_73(&pt);
            if ll > best_ll {
                best_ll = ll;
                best_sel = cur_sel;
            }
            let mut carry = true;
            for c in (0..n_comps).rev() {
                if comp_cnt[c] <= 1 { continue; }
                cur_sel[c] += 1;
                if cur_sel[c] < comp_cnt[c] { carry = false; break; }
                cur_sel[c] = 0;
            }
            if carry { break; }
        }
        let (keys, best_pt) = decode_sel(&best_sel);
        return Some(PartBCand {
            cfg_idx, p1, p2, total_key_pairs, bnb_nodes,
            unk_ll: best_ll, unk_ioc: unknown_ioc(&best_pt),
            k1: keys[0..p1].to_vec(), k2: keys[p1..(p1 + p2)].to_vec(), pt: best_pt,
        });
    }

    // 1. Multi-start ICM coordinate ascent to obtain a tight initial lower bound `best_ll`
    let mut best_sel = [0usize; MAX_NODES];
    let mut best_ll = f64::NEG_INFINITY;
    for seed in 0..5usize {
        let mut cur_sel = [0usize; MAX_NODES];
        for c in 0..n_comps {
            cur_sel[c] = if seed == 0 { 0 } else { (c * 13 + seed * 7) % comp_cnt[c] };
        }
        let (_, pt0) = decode_sel(&cur_sel);
        let mut cur_ll = lm.score_unknown_73(&pt0);
        for _pass in 0..5 {
            let mut imp = false;
            for c in 0..n_comps {
                if comp_cnt[c] <= 1 { continue; }
                let orig = cur_sel[c];
                let mut loc_best = orig;
                for idx in 0..comp_cnt[c] {
                    if idx == orig { continue; }
                    cur_sel[c] = idx;
                    let (_, pt) = decode_sel(&cur_sel);
                    let ll = lm.score_unknown_73(&pt);
                    if ll > cur_ll + 1e-12 {
                        cur_ll = ll;
                        loc_best = idx;
                    }
                }
                cur_sel[c] = loc_best;
                if loc_best != orig { imp = true; }
            }
            if !imp { break; }
        }
        if cur_ll > best_ll {
            best_ll = cur_ll;
            best_sel = cur_sel;
        }
    }

    // 2. Precompute per-unknown-position masks for O(1) domain updates during Viterbi BnB!
    // For each unknown position u: left comp `cu`, right comp `cv`.
    // - `mask_both[u]`: union over all valid (idx_u, idx_v)
    // - `mask_left[u][idx_u]`: union over all valid idx_v given idx_u
    // - `mask_right[u][idx_v]`: union over all valid idx_u given idx_v
    // - `exact_char[u][idx_u][idx_v]`: exact singleton mask when both cu & cv are fixed
    let mut mask_both = [0u32; N];
    let mut mask_left = Box::new([[0u32; 26]; N]);
    let mut mask_right = Box::new([[0u32; 26]; N]);
    let mut exact_char = Box::new([[[0u32; 26]; 26]; N]);
    let mut comp_unk_pos: Vec<Vec<usize>> = vec![Vec::new(); n_comps];

    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            let un = u % p1;
            let vn = p1 + (u % p2);
            let cu = node_comp[un];
            let cv = node_comp[vn];
            comp_unk_pos[cu].push(u);
            if cv != cu {
                comp_unk_pos[cv].push(u);
            }
            let cval = ct[u] as usize;
            if cu == cv {
                let mut mb = 0u32;
                for idx in 0..comp_cnt[cu] {
                    let x = comp_assigns[cu][idx][un] as usize;
                    let y = comp_assigns[cu][idx][vn] as usize;
                    let m = 1u32 << cfg.dec_pair[cval][x][y];
                    mb |= m;
                    mask_left[u][idx] = m;
                    mask_right[u][idx] = m;
                    exact_char[u][idx][idx] = m;
                }
                mask_both[u] = mb;
            } else {
                let mut mb = 0u32;
                for i1 in 0..comp_cnt[cu] {
                    let x = comp_assigns[cu][i1][un] as usize;
                    let mut ml = 0u32;
                    for i2 in 0..comp_cnt[cv] {
                        let y = comp_assigns[cv][i2][vn] as usize;
                        let m = 1u32 << cfg.dec_pair[cval][x][y];
                        ml |= m;
                        mask_right[u][i2] |= m;
                        exact_char[u][i1][i2] = m;
                    }
                    mask_left[u][i1] = ml;
                    mb |= ml;
                }
                mask_both[u] = mb;
            }
        }
    }

    let mut free_comps: Vec<usize> = (0..n_comps).filter(|&c| comp_cnt[c] > 1).collect();
    free_comps.sort_by_key(|&c| std::cmp::Reverse(comp_unk_pos[c].len()));

    let mut fixed_sel: [Option<usize>; MAX_NODES] = [None; MAX_NODES];
    for c in 0..n_comps {
        if comp_cnt[c] == 1 {
            fixed_sel[c] = Some(0);
        }
    }

    let compute_pos_dom = |u: usize, fs: &[Option<usize>; MAX_NODES]| -> u32 {
        let cu = node_comp[u % p1];
        let cv = node_comp[p1 + (u % p2)];
        match (fs[cu], fs[cv]) {
            (Some(i1), Some(i2)) => exact_char[u][i1][i2],
            (Some(i1), None) => mask_left[u][i1],
            (None, Some(i2)) => mask_right[u][i2],
            (None, None) => mask_both[u],
        }
    };

    let mut dom = [0u32; N];
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            dom[u] = compute_pos_dom(u, &fixed_sel);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_comp_bnb(
        depth: usize,
        free_comps: &[usize],
        comp_cnt: &[usize],
        comp_unk_pos: &[Vec<usize>],
        node_comp: &[usize; MAX_NODES],
        p1: usize,
        p2: usize,
        mask_both: &[u32; N],
        mask_left: &[[u32; 26]; N],
        mask_right: &[[u32; 26]; N],
        exact_char: &[[[u32; 26]; 26]; N],
        lm: &BigramLm,
        fixed_sel: &mut [Option<usize>; MAX_NODES],
        dom: &mut [u32; N],
        best_ll: &mut f64,
        best_sel: &mut [usize; MAX_NODES],
        bnb_nodes: &mut u64,
    ) {
        *bnb_nodes += 1;
        let ub = lm.viterbi_upper_bound(dom);
        if ub <= *best_ll + 1e-11 {
            return;
        }
        if depth == free_comps.len() {
            if ub > *best_ll {
                *best_ll = ub;
                for (c, opt) in fixed_sel.iter().enumerate() {
                    if let Some(v) = opt {
                        best_sel[c] = *v;
                    }
                }
            }
            return;
        }

        let c = free_comps[depth];
        if comp_unk_pos[c].is_empty() {
            fixed_sel[c] = Some(0);
            dfs_comp_bnb(
                depth + 1, free_comps, comp_cnt, comp_unk_pos, node_comp, p1, p2,
                mask_both, mask_left, mask_right, exact_char, lm,
                fixed_sel, dom, best_ll, best_sel, bnb_nodes,
            );
            fixed_sel[c] = None;
            return;
        }

        // Save previous domains on affected positions
        let mut saved = Vec::with_capacity(comp_unk_pos[c].len());
        for &u in &comp_unk_pos[c] {
            saved.push((u, dom[u]));
        }

        for idx in 0..comp_cnt[c] {
            fixed_sel[c] = Some(idx);
            for &(u, _) in &saved {
                let cu = node_comp[u % p1];
                let cv = node_comp[p1 + (u % p2)];
                dom[u] = match (fixed_sel[cu], fixed_sel[cv]) {
                    (Some(i1), Some(i2)) => exact_char[u][i1][i2],
                    (Some(i1), None) => mask_left[u][i1],
                    (None, Some(i2)) => mask_right[u][i2],
                    (None, None) => mask_both[u],
                };
            }
            dfs_comp_bnb(
                depth + 1, free_comps, comp_cnt, comp_unk_pos, node_comp, p1, p2,
                mask_both, mask_left, mask_right, exact_char, lm,
                fixed_sel, dom, best_ll, best_sel, bnb_nodes,
            );
        }

        fixed_sel[c] = None;
        for (u, old_d) in saved {
            dom[u] = old_d;
        }
    }

    let mut bnb_nodes = 0u64;
    dfs_comp_bnb(
        0, &free_comps, &comp_cnt, &comp_unk_pos, &node_comp, p1, p2,
        &mask_both, &mask_left, &mask_right, &exact_char, lm,
        &mut fixed_sel, &mut dom, &mut best_ll, &mut best_sel, &mut bnb_nodes,
    );

    let (keys, best_pt) = decode_sel(&best_sel);
    Some(PartBCand {
        cfg_idx, p1, p2, total_key_pairs, bnb_nodes,
        unk_ll: best_ll, unk_ioc: unknown_ioc(&best_pt),
        k1: keys[0..p1].to_vec(), k2: keys[p1..(p1 + p2)].to_vec(), pt: best_pt,
    })
}

/// Runtime optimality oracle: verifies on a synthetic 26^3 (17,576 key pairs) problem
/// that `solve_part_b_exact_global_max(..., force_bnb_for_oracle=true)` matches brute-force
/// enumeration over all 17,576 valid root tuples to within 1e-10!
fn run_viterbi_bnb_oracle(cfgs: &[NonCommCfg], lm: &BigramLm) -> (u128, u64) {
    // Use p1=13, p2=14 on a planted valid ciphertext where 24 cribs leave >= 3 free components
    let cfg = &cfgs[0];
    let mut pt = [0u8; N];
    for i in 0..N { pt[i] = ((i * 7 + 3) % 26) as u8; }
    for &(pos, ch) in &CRIBS { pt[pos] = ch; }
    let p1 = 12usize;
    let p2 = 15usize; // gcd(12,15)=3 -> multiple disconnected components!
    let l1 = Layer1D::new(STD_ALPHA, 0);
    let l2 = Layer1D::new(KRY_ALPHA, 0);
    let k1 = [1u8, 4, 9, 16, 25, 10, 23, 12, 3, 22, 17, 14];
    let k2 = [2u8, 5, 11, 18, 0, 7, 19, 6, 15, 21, 8, 13, 24, 1, 20];
    let mut ct = [0u8; N];
    for u in 0..N {
        let mid = l1.enc[pt[u] as usize][k1[u % p1] as usize];
        ct[u] = l2.enc[mid as usize][k2[u % p2] as usize];
    }

    let bnb_res = solve_part_b_exact_global_max(&ct, 0, cfg, p1, p2, lm, true).expect("planted must be SAT");

    // Exhaustive enumeration over all valid assignments by calling with high threshold? Let's brute-force directly:
    // Verify via a direct component Cartesian product loop
    let n_nodes = p1 + p2;
    let mut deg = [0usize; MAX_NODES];
    let mut adj_to = [[0usize; 24]; MAX_NODES];
    let mut adj_pt = [[0u8; 24]; MAX_NODES];
    let mut adj_ct = [[0u8; 24]; MAX_NODES];
    let mut adj_dir = [[0u8; 24]; MAX_NODES];
    let mut adj_eid = [[0usize; 24]; MAX_NODES];
    for (eid, &(u_pos, pch)) in CRIBS.iter().enumerate() {
        let u = u_pos % p1;
        let v = p1 + (u_pos % p2);
        let du = deg[u];
        adj_to[u][du] = v; adj_pt[u][du] = pch; adj_ct[u][du] = ct[u_pos]; adj_dir[u][du] = 0; adj_eid[u][du] = eid;
        deg[u] += 1;
        let dv = deg[v];
        adj_to[v][dv] = u; adj_pt[v][dv] = pch; adj_ct[v][dv] = ct[u_pos]; adj_dir[v][dv] = 1; adj_eid[v][dv] = eid;
        deg[v] += 1;
    }
    let mut visited = [false; MAX_NODES];
    let mut edge_used = [false; 24];
    let mut comp_nodes = Vec::new();
    let mut comp_sols: Vec<Vec<[u8; MAX_NODES]>> = Vec::new();
    for start in 0..n_nodes {
        if visited[start] { continue; }
        visited[start] = true;
        let mut q = vec![start];
        let mut qh = 0usize;
        let mut tree = Vec::new();
        let mut cycs = Vec::new();
        while qh < q.len() {
            let cur = q[qh]; qh += 1;
            for ei in 0..deg[cur] {
                let eid = adj_eid[cur][ei];
                if edge_used[eid] { continue; }
                edge_used[eid] = true;
                let nxt = adj_to[cur][ei];
                if !visited[nxt] {
                    visited[nxt] = true; q.push(nxt);
                    tree.push((cur, nxt, adj_pt[cur][ei], adj_ct[cur][ei], adj_dir[cur][ei]));
                } else {
                    let (ul, vr) = if adj_dir[cur][ei] == 0 { (cur, nxt) } else { (nxt, cur) };
                    cycs.push((ul, vr, adj_pt[cur][ei], adj_ct[cur][ei]));
                }
            }
        }
        let mut sols = Vec::new();
        for rv in 0..26u8 {
            let mut asg = [0u8; MAX_NODES];
            asg[start] = rv;
            for &(par, ch, pch, cv, dir) in &tree {
                asg[ch] = if dir == 0 { cfg.ef[pch as usize][cv as usize][asg[par] as usize] }
                          else { cfg.ei[pch as usize][cv as usize][asg[par] as usize] };
            }
            if cycs.iter().all(|&(ul, vr, pch, cv)| asg[vr] == cfg.ef[pch as usize][cv as usize][asg[ul] as usize]) {
                sols.push(asg);
            }
        }
        comp_nodes.push(q);
        comp_sols.push(sols);
    }
    let mut cur_idx = vec![0usize; comp_sols.len()];
    let mut bf_max = f64::NEG_INFINITY;
    let mut bf_cnt = 0u128;
    loop {
        bf_cnt += 1;
        let mut keys = [0u8; MAX_NODES];
        for (ci, nds) in comp_nodes.iter().enumerate() {
            for &nd in nds { keys[nd] = comp_sols[ci][cur_idx[ci]][nd]; }
        }
        let mut dec_pt = [0u8; N];
        for u in 0..N {
            dec_pt[u] = cfg.dec_pair[ct[u] as usize][keys[u % p1] as usize][keys[p1 + (u % p2)] as usize];
        }
        let ll = lm.score_unknown_73(&dec_pt);
        if ll > bf_max { bf_max = ll; }
        let mut carry = true;
        for ci in (0..comp_sols.len()).rev() {
            if comp_sols[ci].len() <= 1 { continue; }
            cur_idx[ci] += 1;
            if cur_idx[ci] < comp_sols[ci].len() { carry = false; break; }
            cur_idx[ci] = 0;
        }
        if carry { break; }
    }
    assert_eq!(bnb_res.total_key_pairs, bf_cnt);
    assert!((bnb_res.unk_ll - bf_max).abs() < 1e-9, "BnB mismatch: {} vs {}", bnb_res.unk_ll, bf_max);
    (bf_cnt, bnb_res.bnb_nodes)
}

fn push_top_b(vec: &mut Vec<PartBCand>, c: PartBCand, limit: usize) {
    vec.push(c);
    vec.sort_by(|a, b| b.cmp_quality(a));
    if vec.len() > limit { vec.truncate(limit); }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--jobs" => { i += 1; jobs_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let lm = BigramLm::load(&lm_path);
    let alphas = [AlphaData::new("STD", STD_ALPHA), AlphaData::new("KRYPTOS", KRY_ALPHA)];
    let cfgs_b = build_8_noncomm_cfgs();

    let (ora_total, ora_bnb_nodes) = run_viterbi_bnb_oracle(&cfgs_b, &lm);
    eprintln!(
        "[solver] Viterbi Max-Sum BnB Optimality Oracle PASS (exhaustive={} key pairs solved in {} BnB nodes)!",
        ora_total, ora_bnb_nodes
    );

    // Format of jobs.tsv: `id \t ct97 \t run_part_a(0/1) \t run_part_b(0/1)`
    let jf = File::open(&jobs_path).expect("open jobs");
    let mut jobs: Vec<(String, [u8; N], bool, bool)> = Vec::new();
    for line in BufReader::new(jf).lines().map(|l| l.unwrap()) {
        let t = line.trim();
        if t.is_empty() { continue; }
        let parts: Vec<&str> = t.split('\t').collect();
        let b = parts[1].as_bytes();
        assert_eq!(b.len(), N);
        let mut ct = [0u8; N];
        for k in 0..N { ct[k] = b[k] - b'A'; }
        jobs.push((parts[0].to_string(), ct, parts[2] == "1", parts[3] == "1"));
    }

    let mut b_settings: Vec<(usize, usize, usize)> = Vec::new();
    for p1 in 2..=26 {
        for p2 in 2..=26 {
            let ps = p1 + p2;
            if (23..=28).contains(&ps) {
                for cfg_idx in 0..cfgs_b.len() {
                    b_settings.push((cfg_idx, p1, p2));
                }
            }
        }
    }

    let mut out_items = Vec::with_capacity(jobs.len());
    for (ji, (id, ct, do_a, do_b)) in jobs.iter().enumerate() {
        let t0 = Instant::now();

        // Part A
        let mut a_results: Vec<PartAResult> = Vec::new();
        if *do_a {
            let next_a = AtomicUsize::new(0);
            let res_a = Mutex::new(Vec::new());
            thread::scope(|s| {
                for _ in 0..threads.min(7) {
                    s.spawn(|| {
                        let mut loc = Vec::new();
                        loop {
                            let idx = next_a.fetch_add(1, AtomicOrdering::Relaxed);
                            if idx >= FRONTIER_7.len() { break; }
                            loc.push((idx, solve_part_a_setting(ct, &FRONTIER_7[idx], &alphas, &lm)));
                        }
                        res_a.lock().unwrap().extend(loc);
                    });
                }
            });
            let mut v = res_a.into_inner().unwrap();
            v.sort_by_key(|x| x.0);
            a_results = v.into_iter().map(|x| x.1).collect();
        }

        // Part B
        let mut b_sat_by_psum = [0u64; 29];
        let mut b_best_ll_by_psum = [f64::NEG_INFINITY; 29];
        let mut b_total_bnb_nodes = 0u64;
        let mut b_top: Vec<PartBCand> = Vec::new();

        if *do_b {
            let next_b = AtomicUsize::new(0);
            let res_b = Mutex::new((
                [0u64; 29],
                [f64::NEG_INFINITY; 29],
                0u64,
                Vec::<PartBCand>::new(),
            ));
            thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let mut l_cnt = [0u64; 29];
                        let mut l_bll = [f64::NEG_INFINITY; 29];
                        let mut l_nds = 0u64;
                        let mut l_top: Vec<PartBCand> = Vec::new();
                        loop {
                            let idx = next_b.fetch_add(1, AtomicOrdering::Relaxed);
                            if idx >= b_settings.len() { break; }
                            let (cfg_idx, p1, p2) = b_settings[idx];
                            if let Some(cand) = solve_part_b_exact_global_max(
                                ct, cfg_idx, &cfgs_b[cfg_idx], p1, p2, &lm, false,
                            ) {
                                let ps = p1 + p2;
                                l_cnt[ps] += 1;
                                if cand.unk_ll > l_bll[ps] {
                                    l_bll[ps] = cand.unk_ll;
                                }
                                l_nds += cand.bnb_nodes;
                                push_top_b(&mut l_top, cand, 15);
                            }
                        }
                        let mut g = res_b.lock().unwrap();
                        for ps in 23..=28 {
                            g.0[ps] += l_cnt[ps];
                            if l_bll[ps] > g.1[ps] { g.1[ps] = l_bll[ps]; }
                        }
                        g.2 += l_nds;
                        for c in l_top { push_top_b(&mut g.3, c, 15); }
                    });
                }
            });
            let g = res_b.into_inner().unwrap();
            b_sat_by_psum = g.0;
            b_best_ll_by_psum = g.1;
            b_total_bnb_nodes = g.2;
            b_top = g.3;
        }

        let el = t0.elapsed().as_secs_f64();
        let a_best = a_results.iter().map(|r| r.best_unk_ll).fold(f64::NEG_INFINITY, f64::max);
        let b_best = b_top.first().map(|c| c.unk_ll).unwrap_or(f64::NEG_INFINITY);
        let b_tot: u64 = b_sat_by_psum.iter().sum();
        eprintln!(
            "  [{}/{}] {}: partA_best_ll={:.2}, partB_sat={} (best_ll={:.2}, bnb_nodes={}) in {:.2}s",
            ji + 1, jobs.len(), id, a_best, b_tot, b_best, b_total_bnb_nodes, el
        );

        let a_json: Vec<String> = a_results.iter().map(|r| {
            if r.active_assignments == 0 {
                format!(
                    "{{\"spec\":\"{}\",\"w\":{},\"p\":{},\"active_assignments\":0,\"total_pi_key_solutions\":\"0\",\"dfs_nodes\":{},\"bnb_nodes\":0,\"best_unk_ll\":null}}",
                    r.spec_name, r.w, r.p, r.dfs_nodes
                )
            } else {
                let pt_s: String = r.best_pt.iter().map(|&v| (b'A' + v) as char).collect();
                let pi_s: Vec<String> = r.best_pi.iter().map(|v| v.to_string()).collect();
                let ks: Vec<String> = r.best_key.iter().map(|v| v.to_string()).collect();
                format!(
                    "{{\"spec\":\"{}\",\"w\":{},\"p\":{},\"active_assignments\":{},\"total_pi_key_solutions\":\"{}\",\"dfs_nodes\":{},\"bnb_nodes\":{},\"best_unk_ll\":{:.6},\"best_unk_ioc\":{:.6},\"best_pi\":[{}],\"best_key\":[{}],\"best_pt\":\"{}\"}}",
                    r.spec_name, r.w, r.p, r.active_assignments, r.total_pi_key_solutions,
                    r.dfs_nodes, r.bnb_nodes, r.best_unk_ll, r.best_unk_ioc,
                    pi_s.join(","), ks.join(","), pt_s
                )
            }
        }).collect();

        let b_top_json: Vec<String> = b_top.iter().map(|c| {
            let pt_s: String = c.pt.iter().map(|&v| (b'A' + v) as char).collect();
            let k1s: Vec<String> = c.k1.iter().map(|v| v.to_string()).collect();
            let k2s: Vec<String> = c.k2.iter().map(|v| v.to_string()).collect();
            format!(
                "{{\"cfg_idx\":{},\"cfg\":\"{}\",\"p1\":{},\"p2\":{},\"p_sum\":{},\"total_key_pairs\":\"{}\",\"bnb_nodes\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"k1\":[{}],\"k2\":[{}],\"pt\":\"{}\"}}",
                c.cfg_idx, cfgs_b[c.cfg_idx].name, c.p1, c.p2, c.p1 + c.p2,
                c.total_key_pairs, c.bnb_nodes, c.unk_ll, c.unk_ioc,
                k1s.join(","), k2s.join(","), pt_s
            )
        }).collect();

        let bps_cnt: Vec<String> = (23..=28).map(|ps| format!("\"{}\":{}", ps, b_sat_by_psum[ps])).collect();
        let bps_ll: Vec<String> = (23..=28).map(|ps| {
            let v = b_best_ll_by_psum[ps];
            if v.is_finite() { format!("\"{}\":{:.6}", ps, v) } else { format!("\"{}\":null", ps) }
        }).collect();

        out_items.push(format!(
            "{{\"id\":\"{}\",\"elapsed_sec\":{:.4},\"part_a\":[{}],\"part_b_sat_by_psum\":{{{}}},\"part_b_best_ll_by_psum\":{{{}}},\"part_b_bnb_nodes\":{},\"part_b_top\":[{}]}}",
            id, el, a_json.join(","), bps_cnt.join(","), bps_ll.join(","), b_total_bnb_nodes, b_top_json.join(",")
        ));
    }

    let mut out_f = File::create(&out_path).expect("create out");
    write!(
        out_f,
        "{{\"oracle_key_pairs\":\"{}\",\"oracle_bnb_nodes\":{},\"jobs\":[{}]}}\n",
        ora_total, ora_bnb_nodes, out_items.join(",")
    ).unwrap();
}
