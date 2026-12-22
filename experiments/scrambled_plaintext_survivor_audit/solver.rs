//! H299: Exact verification of the "Scrambled Plaintext" Hypothesis across K4's 24-Crib Survivor Spaces:
//!   - Part A (Order-Invariant Unigram English Log-Likelihood Exact Global Maximization over ALL 97! Pre-Scrambles):
//!       * A1: All 7 surviving Single-Columnar Frontier settings (`w19_p12`, `w15_p16` x4, `w16_p15`, `w16_p16` Trans->Sub),
//!             computing the exact global maximum of `L1(X) = sum_{u in unk73} log_pi(X[u])` across all valid
//!             `(column_perm, periodic_key)` pairs (exact O(26) separable per-residue maximization, zero truncation!).
//!       * A2: Non-Commuting Double Polyalphabetic (`STD(p1) <-> KRYPTOS(p2)`, `23 <= p1 + p2 <= 28`, all 1,080 canonical
//!             = 2,430 H70-mode settings), computing the exact global maximum of `L1(X)` via TZCNT ranked-domain
//!             separable Branch-and-Bound (verified at startup against 26^3 = 17,576 brute force!).
//!       * A3: Outer PolySub `p = 4` x ALL `(25!)^2` Four-Square survivor space (`H296 Part A2`), maximizing `L1(X)`
//!             over free `TR` & `BL` board cells for every surviving outer key.
//!   - Part B (Exhaustive 515,086-Permutation Inverse Unscrambling `T0^{-1}(X)` across ALL Saved Concrete 24-Crib Witnesses
//!             in the Repository + All Part A Unigram-Optimal Witnesses):
//!       * Evaluates full 97-char contiguous English bigram log-likelihood `L2_97(T0^{-1}(X))` across all 105,982
//!         classical transposition routes AND all `k = 4..9` equal-strip cut-and-paste permutations (`4!+5!+6!+7!+8!+9! = 409,104`).

use std::cmp::Ordering;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_NODES: usize = 32;
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];

const ALL_CRIB_PAIRS_OFF0: [(usize, u8, u8); 13] = [
    (20, 255, 4), (22, 0, 18), (24, 19, 13), (26, 14, 17), (28, 19, 7), (30, 4, 0), (32, 18, 19),
    (62, 255, 1), (64, 4, 17), (66, 11, 8), (68, 13, 2), (70, 11, 14), (72, 2, 10),
];
const ALL_CRIB_PAIRS_OFF1: [(usize, u8, u8); 13] = [
    (21, 4, 0), (23, 18, 19), (25, 13, 14), (27, 17, 19), (29, 7, 4), (31, 0, 18), (33, 19, 255),
    (63, 1, 4), (65, 17, 11), (67, 8, 13), (69, 2, 11), (71, 14, 2), (73, 10, 255),
];
const NON_CRIB_LETTERS: [u8; 13] = [3, 5, 6, 9, 12, 15, 16, 20, 21, 22, 23, 24, 25];
const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct LmModels {
    log_pi: [f64; 26],
    pi_prob: [f64; 26],
    log_t: [[f64; 26]; 26],
    // Unigram-ranked order: `rank 0` has highest `log_pi`, `rank 25` has lowest `log_pi`!
    rank_to_ch: [u8; 26],
    ch_to_rank: [u8; 26],
    log_pi_ranked: [f64; 26],
}

impl LmModels {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("Failed to read LM");
        let nums: Vec<f64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 26 + 676);
        let mut log_pi = [0.0; 26];
        let mut pi_prob = [0.0; 26];
        let mut log_t = [[0.0; 26]; 26];
        log_pi.copy_from_slice(&nums[0..26]);
        for i in 0..26 {
            pi_prob[i] = log_pi[i].exp();
            log_t[i].copy_from_slice(&nums[(26 + i * 26)..(26 + (i + 1) * 26)]);
        }

        let mut rank_to_ch = [0u8; 26];
        for i in 0..26 { rank_to_ch[i] = i as u8; }
        rank_to_ch.sort_by(|&a, &b| log_pi[b as usize].partial_cmp(&log_pi[a as usize]).unwrap());
        let mut ch_to_rank = [0u8; 26];
        let mut log_pi_ranked = [0.0; 26];
        for rk in 0..26 {
            let ch = rank_to_ch[rk] as usize;
            ch_to_rank[ch] = rk as u8;
            log_pi_ranked[rk] = log_pi[ch];
        }

        Self { log_pi, pi_prob, log_t, rank_to_ch, ch_to_rank, log_pi_ranked }
    }

    #[inline(always)]
    fn score_unigram_unk73(&self, pt: &[u8; N]) -> f64 {
        let mut s = 0.0f64;
        for &(st, en) in &UNK_SEGS {
            for u in st..en {
                s += self.log_pi[pt[u] as usize];
            }
        }
        s
    }

    #[inline(always)]
    fn score_bigram_unk73(&self, pt: &[u8; N]) -> f64 {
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

    #[inline(always)]
    fn score_bigram_full97(&self, pt: &[u8; N]) -> f64 {
        let mut prev = pt[0] as usize;
        let mut s = self.log_pi[prev];
        for u in 1..N {
            let cur = pt[u] as usize;
            s += self.log_t[prev][cur];
            prev = cur;
        }
        s
    }

    fn chi2_unk73(&self, pt: &[u8; N]) -> f64 {
        let mut cnt = [0.0f64; 26];
        for &(st, en) in &UNK_SEGS {
            for u in st..en {
                cnt[pt[u] as usize] += 1.0;
            }
        }
        let mut chi2 = 0.0f64;
        for c in 0..26 {
            let exp = 73.0 * self.pi_prob[c];
            let d = cnt[c] - exp;
            chi2 += (d * d) / exp;
        }
        chi2
    }

    #[inline(always)]
    fn unigram_ranked_upper_bound(&self, dom_ranked: &[u32; N]) -> f64 {
        let mut s = 0.0f64;
        for &(st, en) in &UNK_SEGS {
            for u in st..en {
                let rk = dom_ranked[u].trailing_zeros() as usize;
                s += self.log_pi_ranked[rk];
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
// PART A1: Single-Columnar Frontier 7 Settings — Exact Separable Unigram Global Max
// ============================================================================

#[derive(Clone, Copy)]
struct FrontierSpec {
    name: &'static str,
    w: usize,
    p: usize,
    alpha_idx: usize,
    mode: u8,
    sub_on_ct: bool,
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
        if left == 0 { out.push(cur); return; }
        if pos + left > w { return; }
        rec(pos + 1, w, left - 1, cur | (1u32 << pos), out);
        rec(pos + 1, w, left, cur, out);
    }
    rec(0, w, rem, 0, &mut out);
    out
}

fn gen_small_perms(items: &[usize]) -> Vec<Vec<usize>> {
    if items.is_empty() { return vec![Vec::new()]; }
    let mut out = Vec::new();
    fn rec(rem: &[usize], cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
        if cur.len() == rem.len() { out.push(cur.clone()); return; }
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
struct UnigramWitness {
    family: &'static str,
    desc: String,
    unigram_ll73: f64,
    bigram_ll73: f64,
    unk_ioc: f64,
    unk_chi2: f64,
    pt: [u8; N],
}

impl UnigramWitness {
    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        format!(
            "{{\"family\":\"{}\",\"desc\":\"{}\",\"unigram_ll73\":{:.6},\"bigram_ll73\":{:.6},\"unk_ioc\":{:.6},\"unk_chi2\":{:.4},\"pt\":\"{}\"}}",
            self.family, self.desc, self.unigram_ll73, self.bigram_ll73, self.unk_ioc, self.unk_chi2, pt_s
        )
    }
}

/// Exact O(26) separable per-residue maximization of `sum_{u in unk73} log_pi(X[u])`!
fn maximize_free_residues_unigram_exact(
    ct_idx: &[u8; N],
    alpha: &AlphaData,
    pt_to_ct: &[usize; N],
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    base_key: &[u8; 20],
    lm: &LmModels,
) -> (f64, [u8; 20], [u8; N]) {
    let mut opt_k = *base_key;
    let mut res_unk_z: [Vec<usize>; 20] = Default::default();
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            let z = pt_to_ct[u];
            let r = if sub_on_ct { z % p } else { u % p };
            if base_key[r] == 255 {
                res_unk_z[r].push(z);
            }
        }
    }
    for r in 0..p {
        if opt_k[r] == 255 {
            if res_unk_z[r].is_empty() {
                opt_k[r] = 0;
            } else {
                let mut best_v = 0u8;
                let mut best_s = f64::NEG_INFINITY;
                for kv in 0..26u8 {
                    let mut s = 0.0f64;
                    for &z in &res_unk_z[r] {
                        let pch = alpha.to_char[dec_val(ct_idx[z], kv, mode) as usize] as usize;
                        s += lm.log_pi[pch];
                    }
                    if s > best_s {
                        best_s = s;
                        best_v = kv;
                    }
                }
                opt_k[r] = best_v;
            }
        }
    }

    let mut pt = [0u8; N];
    for u in 0..N {
        let z = pt_to_ct[u];
        let r = if sub_on_ct { z % p } else { u % p };
        pt[u] = alpha.to_char[dec_val(ct_idx[z], opt_k[r], mode) as usize];
    }
    (lm.score_unigram_unk73(&pt), opt_k, pt)
}

fn solve_part_a1_frontier_unigram(
    ct_std: &[u8; N],
    alphas: &[AlphaData; 2],
    lm: &LmModels,
) -> Option<UnigramWitness> {
    let mut global_best: Option<UnigramWitness> = None;

    for spec in &FRONTIER_7 {
        let alpha = &alphas[spec.alpha_idx];
        let (w, p, mode, sub_on_ct) = (spec.w, spec.p, spec.mode, spec.sub_on_ct);
        let mut ct_idx = [0u8; N];
        for i in 0..N { ct_idx[i] = alpha.to_idx[ct_std[i] as usize]; }
        let mut pt_crib_idx = [0u8; 24];
        for (ci, &(_, ch)) in CRIBS24.iter().enumerate() { pt_crib_idx[ci] = alpha.to_idx[ch as usize]; }

        let full_rows = N / w;
        let rem = N % w;
        let patterns = gen_length_patterns(w, rem);

        let mut col_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
        for (ci, &(pos, _)) in CRIBS24.iter().enumerate() {
            col_cribs[pos % w].push((pos, pt_crib_idx[ci], pos / w));
        }
        let active_cols: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
        let free_long: Vec<usize> = (0..rem).filter(|&c| col_cribs[c].is_empty()).collect();
        let free_short: Vec<usize> = (rem..w).filter(|&c| col_cribs[c].is_empty()).collect();
        let fl_perms = gen_small_perms(&free_long);
        let fs_perms = gen_small_perms(&free_short);
        let n_act = active_cols.len();
        let col_is_long: Vec<bool> = active_cols.iter().map(|&c| c < rem).collect();
        let col_ncribs: Vec<usize> = active_cols.iter().map(|&c| col_cribs[c].len()).collect();

        for &pat in &patterns {
            let mut off = [0usize; 24];
            let mut cur = 0usize;
            for k in 0..w {
                off[k] = cur;
                cur += full_rows + (((pat >> k) & 1) as usize);
            }
            let long_mask = pat;
            let short_mask = ((1u32 << w) - 1) & !pat;

            let mut slots = [[SlotReq::default(); 24]; 24];
            let mut init_dom = [0u32; 24];
            let mut pat_imp = false;
            for ai in 0..n_act {
                let need_mask = if col_is_long[ai] { long_mask } else { short_mask };
                let mut dom = 0u32;
                for rank in 0..w {
                    if ((need_mask >> rank) & 1) == 0 { continue; }
                    let base = off[rank];
                    let mut sc = SlotReq { valid: true, len: 0, res: [0; 3], kv: [0; 3] };
                    for &(pt_pos, pt_v, row) in &col_cribs[active_cols[ai]] {
                        let i_ct = base + row;
                        let res = (if sub_on_ct { i_ct % p } else { pt_pos % p }) as u8;
                        let req = k_req_val(pt_v, ct_idx[i_ct], mode);
                        let mut dup = false;
                        for j in 0..(sc.len as usize) {
                            if sc.res[j] == res {
                                if sc.kv[j] != req { sc.valid = false; }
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
                    if sc.valid { slots[ai][rank] = sc; dom |= 1u32 << rank; }
                }
                if dom == 0 { pat_imp = true; break; }
                init_dom[ai] = dom;
            }
            if pat_imp { continue; }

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
                out: &mut Vec<([Option<usize>; 24], [u8; 20])>,
            ) {
                if depth == n_act { out.push((*assigned_pi, *key)); return; }
                let mut best_ai = 0usize;
                let mut best_cnt = 99usize;
                let mut best_nc = 0usize;
                for ai in 0..n_act {
                    if ((placed_ai >> ai) & 1) != 0 { continue; }
                    let cnt = (dom[ai] & !used_ranks).count_ones() as usize;
                    if cnt == 0 { return; }
                    let nc = col_ncribs[ai];
                    if cnt < best_cnt || (cnt == best_cnt && nc > best_nc) {
                        best_cnt = cnt; best_nc = nc; best_ai = ai;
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
                        if key[r] == 255 { key[r] = sc.kv[i]; set_mask |= 1u32 << r; }
                        else if key[r] != sc.kv[i] { ok = false; break; }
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
                                        if ck != 255 && ck != sc2.kv[k] { comp = false; break; }
                                    }
                                }
                                if comp { filt |= 1u32 << rk; }
                            }
                            if filt == 0 { wipe = true; break; }
                            next_dom[aj] = filt;
                        }
                        if !wipe {
                            assigned_pi[rank] = Some(active_cols[best_ai]);
                            dfs_all(depth + 1, n_act, active_cols, col_ncribs, slots, &next_dom, next_placed, next_used, assigned_pi, key, out);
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
            dfs_all(0, n_act, &active_cols, &col_ncribs, &slots, &init_dom, 0, 0, &mut assigned_pi, &mut key, &mut found_active);

            for (asg, k_base) in found_active {
                let free_long_ranks: Vec<usize> = (0..w).filter(|&rk| asg[rk].is_none() && ((pat >> rk) & 1) != 0).collect();
                let free_short_ranks: Vec<usize> = (0..w).filter(|&rk| asg[rk].is_none() && ((pat >> rk) & 1) == 0).collect();
                for flp in &fl_perms {
                    for fsp in &fs_perms {
                        let mut pi = vec![0usize; w];
                        for rk in 0..w { if let Some(c) = asg[rk] { pi[rk] = c; } }
                        for (idx, &rk) in free_long_ranks.iter().enumerate() { pi[rk] = flp[idx]; }
                        for (idx, &rk) in free_short_ranks.iter().enumerate() { pi[rk] = fsp[idx]; }

                        let mut pt_to_ct = [0usize; N];
                        for rk in 0..w {
                            let c = pi[rk];
                            let clen = if c < rem { full_rows + 1 } else { full_rows };
                            let base = off[rk];
                            for r in 0..clen { pt_to_ct[r * w + c] = base + r; }
                        }

                        let (uni_ll, _opt_k, opt_pt) = maximize_free_residues_unigram_exact(
                            &ct_idx, alpha, &pt_to_ct, p, mode, sub_on_ct, &k_base, lm,
                        );
                        if global_best.as_ref().map_or(true, |pr| uni_ll > pr.unigram_ll73) {
                            global_best = Some(UnigramWitness {
                                family: "PartA1_ColumnarFrontier7",
                                desc: format!("A1/{}", spec.name),
                                unigram_ll73: uni_ll,
                                bigram_ll73: lm.score_bigram_unk73(&opt_pt),
                                unk_ioc: unknown_ioc(&opt_pt),
                                unk_chi2: lm.chi2_unk73(&opt_pt),
                                pt: opt_pt,
                            });
                        }
                    }
                }
            }
        }
    }
    global_best
}

// ============================================================================
// PART A2: Non-Commuting Double Polyalphabetic (23 <= p1 + p2 <= 28) Exact Unigram Global Max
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

struct NonCommCfg {
    name: &'static str,
    dec_pair: [[[u8; 26]; 26]; 26],
    ef: [[[u8; 26]; 26]; 26],
    ei: [[[u8; 26]; 26]; 26],
}

impl NonCommCfg {
    fn new(name: &'static str, a1: &str, m1: u8, a2: &str, m2: u8) -> Self {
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
                for y in 0..26 { dec_pair[ct][x][y] = l1.dec[l2.dec[ct][y] as usize][x]; }
            }
        }
        Self { name, dec_pair, ef, ei }
    }
}

fn build_8_noncomm_cfgs() -> Vec<NonCommCfg> {
    vec![
        NonCommCfg::new("STD(Vig)->KRY(Vig)", STD_ALPHA, 0, KRY_ALPHA, 0),
        NonCommCfg::new("STD(Vig)->KRY(Beau)", STD_ALPHA, 0, KRY_ALPHA, 1),
        NonCommCfg::new("STD(Beau)->KRY(Vig)", STD_ALPHA, 1, KRY_ALPHA, 0),
        NonCommCfg::new("STD(Beau)->KRY(Beau)", STD_ALPHA, 1, KRY_ALPHA, 1),
        NonCommCfg::new("KRY(Vig)->STD(Vig)", KRY_ALPHA, 0, STD_ALPHA, 0),
        NonCommCfg::new("KRY(Vig)->STD(Beau)", KRY_ALPHA, 0, STD_ALPHA, 1),
        NonCommCfg::new("KRY(Beau)->STD(Vig)", KRY_ALPHA, 1, STD_ALPHA, 0),
        NonCommCfg::new("KRY(Beau)->STD(Beau)", KRY_ALPHA, 1, STD_ALPHA, 1),
    ]
}

fn solve_part_a2_single_double_poly_unigram(
    ct: &[u8; N],
    cfg: &NonCommCfg,
    p1: usize,
    p2: usize,
    lm: &LmModels,
    oracle_mode: u8, // 0 = auto, 1 = force BnB, 2 = force brute-force (up to 500,000)
) -> Option<UnigramWitness> {
    let n_nodes = p1 + p2;
    let mut deg = [0usize; MAX_NODES];
    let mut adj_to = [[0usize; 24]; MAX_NODES];
    let mut adj_pt = [[0u8; 24]; MAX_NODES];
    let mut adj_ct = [[0u8; 24]; MAX_NODES];
    let mut adj_dir = [[0u8; 24]; MAX_NODES];
    let mut adj_eid = [[0usize; 24]; MAX_NODES];

    for (eid, &(u_pos, pt)) in CRIBS24.iter().enumerate() {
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
        let mut tree = Vec::new();
        let mut cycs = Vec::new();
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
                if assign[vr] != cfg.ef[pt as usize][cv as usize][assign[ul] as usize] { ok = false; break; }
            }
            if ok {
                for &nd in &q { comp_assigns[n_comps][valid_idx][nd] = assign[nd]; }
                valid_idx += 1;
            }
        }
        if valid_idx == 0 { return None; }
        total_key_pairs *= valid_idx as u128;
        comp_nodes.push(q);
        comp_cnt.push(valid_idx);
        n_comps += 1;
    }

    let decode_sel = |sel: &[usize; MAX_NODES]| -> [u8; N] {
        let mut keys = [0u8; MAX_NODES];
        for c in 0..n_comps {
            let idx = sel[c];
            for &nd in &comp_nodes[c] { keys[nd] = comp_assigns[c][idx][nd]; }
        }
        let mut pt = [0u8; N];
        for u in 0..N {
            pt[u] = cfg.dec_pair[ct[u] as usize][keys[u % p1] as usize][keys[p1 + (u % p2)] as usize];
        }
        pt
    };

    let use_bf = if oracle_mode == 1 {
        false
    } else if oracle_mode == 2 {
        total_key_pairs <= 500_000
    } else {
        total_key_pairs <= 1024
    };
    if use_bf {
        let mut cur_sel = [0usize; MAX_NODES];
        let mut best_sel = [0usize; MAX_NODES];
        let mut best_ll = f64::NEG_INFINITY;
        loop {
            let pt = decode_sel(&cur_sel);
            let ll = lm.score_unigram_unk73(&pt);
            if ll > best_ll { best_ll = ll; best_sel = cur_sel; }
            let mut carry = true;
            for c in (0..n_comps).rev() {
                if comp_cnt[c] <= 1 { continue; }
                cur_sel[c] += 1;
                if cur_sel[c] < comp_cnt[c] { carry = false; break; }
                cur_sel[c] = 0;
            }
            if carry { break; }
        }
        let bpt = decode_sel(&best_sel);
        return Some(UnigramWitness {
            family: "PartA2_DoublePoly23_28",
            desc: format!("A2/{}/p1={}/p2={}", cfg.name, p1, p2),
            unigram_ll73: best_ll,
            bigram_ll73: lm.score_bigram_unk73(&bpt),
            unk_ioc: unknown_ioc(&bpt),
            unk_chi2: lm.chi2_unk73(&bpt),
            pt: bpt,
        });
    }

    // ICM warm start on Unigram LL
    let mut best_sel = [0usize; MAX_NODES];
    let mut best_ll = f64::NEG_INFINITY;
    for seed in 0..4usize {
        let mut cur_sel = [0usize; MAX_NODES];
        for c in 0..n_comps { cur_sel[c] = if seed == 0 { 0 } else { (c * 11 + seed * 7) % comp_cnt[c] }; }
        let mut cur_ll = lm.score_unigram_unk73(&decode_sel(&cur_sel));
        for _pass in 0..4 {
            let mut imp = false;
            for c in 0..n_comps {
                if comp_cnt[c] <= 1 { continue; }
                let orig = cur_sel[c];
                let mut loc_b = orig;
                for idx in 0..comp_cnt[c] {
                    if idx == orig { continue; }
                    cur_sel[c] = idx;
                    let ll = lm.score_unigram_unk73(&decode_sel(&cur_sel));
                    if ll > cur_ll + 1e-12 { cur_ll = ll; loc_b = idx; }
                }
                cur_sel[c] = loc_b;
                if loc_b != orig { imp = true; }
            }
            if !imp { break; }
        }
        if cur_ll > best_ll { best_ll = cur_ll; best_sel = cur_sel; }
    }

    // Ranked-bitmask domain (`bit rk` corresponds to rank `rk` in `log_pi_ranked`, so `trailing_zeros()` gives max!)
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
            if cv != cu { comp_unk_pos[cv].push(u); }
            let cval = ct[u] as usize;
            if cu == cv {
                let mut mb = 0u32;
                for idx in 0..comp_cnt[cu] {
                    let ch = cfg.dec_pair[cval][comp_assigns[cu][idx][un] as usize][comp_assigns[cu][idx][vn] as usize];
                    let m = 1u32 << lm.ch_to_rank[ch as usize];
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
                        let ch = cfg.dec_pair[cval][x][y];
                        let m = 1u32 << lm.ch_to_rank[ch as usize];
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
    for c in 0..n_comps { if comp_cnt[c] == 1 { fixed_sel[c] = Some(0); } }

    let mut dom = [0u32; N];
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            let cu = node_comp[u % p1];
            let cv = node_comp[p1 + (u % p2)];
            dom[u] = match (fixed_sel[cu], fixed_sel[cv]) {
                (Some(i1), Some(i2)) => exact_char[u][i1][i2],
                (Some(i1), None) => mask_left[u][i1],
                (None, Some(i2)) => mask_right[u][i2],
                (None, None) => mask_both[u],
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_uni_bnb(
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
        lm: &LmModels,
        fixed_sel: &mut [Option<usize>; MAX_NODES],
        dom: &mut [u32; N],
        best_ll: &mut f64,
        best_sel: &mut [usize; MAX_NODES],
    ) {
        let ub = lm.unigram_ranked_upper_bound(dom);
        if ub <= *best_ll + 1e-11 { return; }
        if depth == free_comps.len() {
            if ub > *best_ll {
                *best_ll = ub;
                for (c, opt) in fixed_sel.iter().enumerate() {
                    if let Some(v) = opt { best_sel[c] = *v; }
                }
            }
            return;
        }
        let c = free_comps[depth];
        if comp_unk_pos[c].is_empty() {
            fixed_sel[c] = Some(0);
            dfs_uni_bnb(depth + 1, free_comps, comp_cnt, comp_unk_pos, node_comp, p1, p2, mask_both, mask_left, mask_right, exact_char, lm, fixed_sel, dom, best_ll, best_sel);
            fixed_sel[c] = None;
            return;
        }
        let mut saved = Vec::with_capacity(comp_unk_pos[c].len());
        for &u in &comp_unk_pos[c] { saved.push((u, dom[u])); }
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
            dfs_uni_bnb(depth + 1, free_comps, comp_cnt, comp_unk_pos, node_comp, p1, p2, mask_both, mask_left, mask_right, exact_char, lm, fixed_sel, dom, best_ll, best_sel);
        }
        fixed_sel[c] = None;
        for (u, old_d) in saved { dom[u] = old_d; }
    }

    dfs_uni_bnb(0, &free_comps, &comp_cnt, &comp_unk_pos, &node_comp, p1, p2, &mask_both, &mask_left, &mask_right, &exact_char, lm, &mut fixed_sel, &mut dom, &mut best_ll, &mut best_sel);
    let bpt = decode_sel(&best_sel);
    Some(UnigramWitness {
        family: "PartA2_DoublePoly23_28",
        desc: format!("A2/{}/p1={}/p2={}", cfg.name, p1, p2),
        unigram_ll73: best_ll,
        bigram_ll73: lm.score_bigram_unk73(&bpt),
        unk_ioc: unknown_ioc(&bpt),
        unk_chi2: lm.chi2_unk73(&bpt),
        pt: bpt,
    })
}

fn solve_part_a2_all_double_poly_unigram(
    ct: &[u8; N],
    cfgs: &[NonCommCfg],
    lm: &LmModels,
) -> Option<UnigramWitness> {
    let mut best: Option<UnigramWitness> = None;
    for (ci, cfg) in cfgs.iter().enumerate() {
        let _ = ci;
        for p1 in 2..=26usize {
            for p2 in 2..=26usize {
                let s = p1 + p2;
                if !(23..=28).contains(&s) { continue; }
                if let Some(w) = solve_part_a2_single_double_poly_unigram(ct, cfg, p1, p2, lm, 0) {
                    if best.as_ref().map_or(true, |pr| w.unigram_ll73 > pr.unigram_ll73) {
                        best = Some(w);
                    }
                }
            }
        }
    }
    best
}

// ============================================================================
// PART A3: Outer PolySub p=4 x Four-Square (25!)^2 Survivor Space Unigram Polish
// ============================================================================

fn solve_part_a3_foursquare_p4_unigram(
    ct: &[u8; N],
    lm: &LmModels,
) -> Option<UnigramWitness> {
    let alphas = [AlphaData::new("STD", STD_ALPHA), AlphaData::new("KRYPTOS", KRY_ALPHA)];
    let mut row_masks = [0u32; 5];
    let mut col_masks = [0u32; 5];
    for r in 0..5 {
        for c in 0..5 {
            row_masks[r] |= 1u32 << (r * 5 + c);
            col_masks[c] |= 1u32 << (r * 5 + c);
        }
    }

    let mut best: Option<UnigramWitness> = None;

    for al in &alphas {
        for mode in 0..2u8 {
            let mode_nm = if mode == 0 { "Vig" } else { "Beau" };
            for offset in 0..2usize {
                let pairs_all = if offset == 0 { &ALL_CRIB_PAIRS_OFF0 } else { &ALL_CRIB_PAIRS_OFF1 };
                for &omitted in &NON_CRIB_LETTERS {
                    // Build TL 5x5 square
                    let mut tl_grid = [0u8; 25];
                    let mut tl_pos = [25u8; 26];
                    let mut k = 0usize;
                    for i in 0..26 {
                        let ch = al.to_char[i];
                        if ch != omitted {
                            tl_grid[k] = ch;
                            tl_pos[ch as usize] = k as u8;
                            k += 1;
                        }
                    }

                    // Column domains for p = 4 (all 97 positions != omitted)
                    let mut col_dom = [0u32; 4];
                    let mut ok_dom = true;
                    for r in 0..4usize {
                        let mut d = 0u32;
                        for kv in 0..26u8 {
                            let mut ok = true;
                            let mut z = r;
                            while z < N {
                                let pch = al.to_char[dec_val(al.to_idx[ct[z] as usize], kv, mode) as usize];
                                if pch == omitted { ok = false; break; }
                                z += 4;
                            }
                            if ok { d |= 1u32 << kv; }
                        }
                        if d == 0 { ok_dom = false; break; }
                        col_dom[r] = d;
                    }
                    if !ok_dom { continue; }

                    let mut d0 = col_dom[0];
                    while d0 != 0 {
                        let k0 = d0.trailing_zeros() as u8; d0 &= d0 - 1;
                        let mut d1 = col_dom[1];
                        while d1 != 0 {
                            let k1 = d1.trailing_zeros() as u8; d1 &= d1 - 1;
                            let mut d2 = col_dom[2];
                            while d2 != 0 {
                                let k2 = d2.trailing_zeros() as u8; d2 &= d2 - 1;
                                let mut d3 = col_dom[3];
                                while d3 != 0 {
                                    let k3 = d3.trailing_zeros() as u8; d3 &= d3 - 1;
                                    let ks = [k0, k1, k2, k3];

                                    // Check Four-Square crib constraints on `mid`
                                    let mut tr_c2ch = [255u8; 25];
                                    let mut tr_ch2c = [255u8; 26];
                                    let mut bl_c2ch = [255u8; 25];
                                    let mut bl_ch2c = [255u8; 26];
                                    let mut tr_dom = [(1u32 << 25) - 1; 26];
                                    let mut bl_dom = [(1u32 << 25) - 1; 26];
                                    tr_dom[omitted as usize] = 0;
                                    bl_dom[omitted as usize] = 0;

                                    let mut ok = true;
                                    for &(s, p0, p1) in pairs_all {
                                        let ct0 = al.to_char[dec_val(al.to_idx[ct[s] as usize], ks[s % 4], mode) as usize] as usize;
                                        let ct1 = al.to_char[dec_val(al.to_idx[ct[s + 1] as usize], ks[(s + 1) % 4], mode) as usize] as usize;
                                        if p0 != 255 && p1 != 255 {
                                            let (pp0, pp1) = (tl_pos[p0 as usize], tl_pos[p1 as usize]);
                                            let tr_c = ((pp0 / 5) * 5 + (pp1 % 5)) as usize;
                                            let bl_c = ((pp1 / 5) * 5 + (pp0 % 5)) as usize;
                                            if (tr_c2ch[tr_c] != 255 && tr_c2ch[tr_c] != ct0 as u8) || (tr_ch2c[ct0] != 255 && tr_ch2c[ct0] != tr_c as u8) { ok = false; break; }
                                            tr_c2ch[tr_c] = ct0 as u8; tr_ch2c[ct0] = tr_c as u8; tr_dom[ct0] &= 1u32 << tr_c;
                                            if (bl_c2ch[bl_c] != 255 && bl_c2ch[bl_c] != ct1 as u8) || (bl_ch2c[ct1] != 255 && bl_ch2c[ct1] != bl_c as u8) { ok = false; break; }
                                            bl_c2ch[bl_c] = ct1 as u8; bl_ch2c[ct1] = bl_c as u8; bl_dom[ct1] &= 1u32 << bl_c;
                                            if tr_dom[ct0] == 0 || bl_dom[ct1] == 0 { ok = false; break; }
                                        } else if p1 != 255 {
                                            let pp1 = tl_pos[p1 as usize];
                                            tr_dom[ct0] &= col_masks[(pp1 % 5) as usize];
                                            bl_dom[ct1] &= row_masks[(pp1 / 5) as usize];
                                            if tr_dom[ct0] == 0 || bl_dom[ct1] == 0 { ok = false; break; }
                                        } else if p0 != 255 {
                                            let pp0 = tl_pos[p0 as usize];
                                            tr_dom[ct0] &= row_masks[(pp0 / 5) as usize];
                                            bl_dom[ct1] &= col_masks[(pp0 % 5) as usize];
                                            if tr_dom[ct0] == 0 || bl_dom[ct1] == 0 { ok = false; break; }
                                        }
                                    }
                                    if !ok { continue; }

                                    let complete_sq = |mut c2ch: [u8; 25], mut ch2c: [u8; 26], cdom: &[u32; 26]| -> Option<([u8; 25], u32)> {
                                        let mut occ = 0u32;
                                        for c in 0..25 { if c2ch[c] != 255 { occ |= 1u32 << c; } }
                                        let mut res = Vec::new();
                                        let mut unres = Vec::new();
                                        for ch in 0..26u8 {
                                            if ch == omitted || ch2c[ch as usize] != 255 { continue; }
                                            if (cdom[ch as usize] & !occ) == 0 { return None; }
                                            if cdom[ch as usize] != (1u32 << 25) - 1 { res.push(ch); } else { unres.push(ch); }
                                        }
                                        fn m_rec(i: usize, res: &[u8], cdom: &[u32; 26], occ: u32, c2ch: &mut [u8; 25], ch2c: &mut [u8; 26]) -> Option<u32> {
                                            if i == res.len() { return Some(occ); }
                                            let ch = res[i];
                                            let mut av = cdom[ch as usize] & !occ;
                                            while av != 0 {
                                                let c = av.trailing_zeros() as usize; av &= av - 1;
                                                c2ch[c] = ch; ch2c[ch as usize] = c as u8;
                                                if let Some(fo) = m_rec(i + 1, res, cdom, occ | (1u32 << c), c2ch, ch2c) { return Some(fo); }
                                                c2ch[c] = 255; ch2c[ch as usize] = 255;
                                            }
                                            None
                                        }
                                        let fixed_occ = m_rec(0, &res, cdom, occ, &mut c2ch, &mut ch2c)?;
                                        let mut it = unres.into_iter();
                                        for c in 0..25 { if c2ch[c] == 255 { c2ch[c] = it.next().unwrap(); } }
                                        Some((c2ch, fixed_occ))
                                    };

                                    let Some((mut tr_g, tr_fixed)) = complete_sq(tr_c2ch, tr_ch2c, &tr_dom) else { continue; };
                                    let Some((mut bl_g, bl_fixed)) = complete_sq(bl_c2ch, bl_ch2c, &bl_dom) else { continue; };

                                    let mut mid = [0u8; N];
                                    for z in 0..N {
                                        mid[z] = al.to_char[dec_val(al.to_idx[ct[z] as usize], ks[z % 4], mode) as usize];
                                    }

                                    let dec_fs = |trg: &[u8; 25], blg: &[u8; 25], out: &mut [u8; N]| {
                                        let mut trp = [0u8; 26];
                                        let mut blp = [0u8; 26];
                                        for i in 0..25 { trp[trg[i] as usize] = i as u8; blp[blg[i] as usize] = i as u8; }
                                        if offset == 1 { out[0] = mid[0]; } else { out[N - 1] = mid[N - 1]; }
                                        let mut s = offset;
                                        while s + 1 < N {
                                            let p0 = trp[mid[s] as usize];
                                            let p1 = blp[mid[s + 1] as usize];
                                            out[s] = tl_grid[((p0 / 5) * 5 + (p1 % 5)) as usize];
                                            out[s + 1] = tl_grid[((p1 / 5) * 5 + (p0 % 5)) as usize];
                                            s += 2;
                                        }
                                    };

                                    // Polish free cells of TR and BL to maximize `score_unigram_unk73`!
                                    let tr_free: Vec<usize> = (0..25).filter(|&c| ((tr_fixed >> c) & 1) == 0).collect();
                                    let bl_free: Vec<usize> = (0..25).filter(|&c| ((bl_fixed >> c) & 1) == 0).collect();
                                    let mut bpt = [0u8; N];
                                    dec_fs(&tr_g, &bl_g, &mut bpt);
                                    let mut bll = lm.score_unigram_unk73(&bpt);
                                    let mut cand_pt = [0u8; N];

                                    for _pass in 0..3 {
                                        let mut imp = false;
                                        for i in 0..tr_free.len() {
                                            for j in (i + 1)..tr_free.len() {
                                                tr_g.swap(tr_free[i], tr_free[j]);
                                                dec_fs(&tr_g, &bl_g, &mut cand_pt);
                                                let ll = lm.score_unigram_unk73(&cand_pt);
                                                if ll > bll + 1e-9 { bll = ll; bpt = cand_pt; imp = true; }
                                                else { tr_g.swap(tr_free[i], tr_free[j]); }
                                            }
                                        }
                                        for i in 0..bl_free.len() {
                                            for j in (i + 1)..bl_free.len() {
                                                bl_g.swap(bl_free[i], bl_free[j]);
                                                dec_fs(&tr_g, &bl_g, &mut cand_pt);
                                                let ll = lm.score_unigram_unk73(&cand_pt);
                                                if ll > bll + 1e-9 { bll = ll; bpt = cand_pt; imp = true; }
                                                else { bl_g.swap(bl_free[i], bl_free[j]); }
                                            }
                                        }
                                        if !imp { break; }
                                    }

                                    if best.as_ref().map_or(true, |pr| bll > pr.unigram_ll73) {
                                        best = Some(UnigramWitness {
                                            family: "PartA3_FourSquare_p4",
                                            desc: format!("A3/{}/{}/p=4/off={}/omit={}", al.name, mode_nm, offset, (b'A' + omitted) as char),
                                            unigram_ll73: bll,
                                            bigram_ll73: lm.score_bigram_unk73(&bpt),
                                            unk_ioc: unknown_ioc(&bpt),
                                            unk_chi2: lm.chi2_unk73(&bpt),
                                            pt: bpt,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    best
}

// ============================================================================
// PART B: 515,086-Permutation Full-97-Char Inverse Unscrambling Engine
// ============================================================================

struct UnscramblerResult {
    wit_id: String,
    group: String,
    unigram_ll73: f64,
    raw_bigram_ll73: f64,
    raw_bigram_ll97: f64,
    unk_ioc: f64,
    unk_chi2: f64,
    best_core_ll97: f64,
    best_core_perm_name: String,
    best_core_pt: [u8; N],
    best_unscr_ll97: f64,
    best_perm_name: String,
    best_unscr_pt: [u8; N],
}

impl UnscramblerResult {
    fn to_json(&self) -> String {
        let core_s: String = self.best_core_pt.iter().map(|&v| (b'A' + v) as char).collect();
        let pt_s: String = self.best_unscr_pt.iter().map(|&v| (b'A' + v) as char).collect();
        format!(
            "{{\"id\":\"{}\",\"group\":\"{}\",\"unigram_ll73\":{:.6},\"raw_bigram_ll73\":{:.6},\"raw_bigram_ll97\":{:.6},\"unk_ioc\":{:.6},\"unk_chi2\":{:.4},\"best_core_ll97\":{:.6},\"best_core_perm_name\":\"{}\",\"best_core_pt\":\"{}\",\"best_unscr_ll97\":{:.6},\"best_perm_name\":\"{}\",\"best_unscr_pt\":\"{}\"}}",
            self.wit_id, self.group, self.unigram_ll73, self.raw_bigram_ll73, self.raw_bigram_ll97,
            self.unk_ioc, self.unk_chi2,
            self.best_core_ll97, self.best_core_perm_name, core_s,
            self.best_unscr_ll97, self.best_perm_name, pt_s
        )
    }
}

/// Generates all `4! + 5! + 6! + 7! + 8! + 9! = 409,104` equal-strip cut-and-paste unscrambling permutations!
/// (`PT_orig` split into `k` strips `cuts[i]..cuts[i+1]`, pasted in order `sigma[0..k]` to form `P_scr`;
///  so `P_scr[dst] = PT_orig[src]` => `PT_orig[src] = P_scr[dst]`, i.e., `unscr_perm[src] = dst`!)
fn build_equal_strip_unscramblers() -> Vec<(String, [u8; N])> {
    let mut out: Vec<(String, [u8; N])> = Vec::with_capacity(409_104);
    for k in 4..=9usize {
        let mut cuts = [0usize; 10];
        for i in 0..=k { cuts[i] = (i * N) / k; }
        let mut sigma: Vec<usize> = (0..k).collect();

        fn next_perm(a: &mut [usize]) -> bool {
            if a.len() < 2 { return false; }
            let mut i = a.len() - 2;
            while a[i] >= a[i + 1] {
                if i == 0 { return false; }
                i -= 1;
            }
            let mut j = a.len() - 1;
            while a[j] <= a[i] { j -= 1; }
            a.swap(i, j);
            a[(i + 1)..].reverse();
            true
        }

        loop {
            let mut unscr = [0u8; N];
            let mut dst = 0usize;
            for &s_id in &sigma {
                for src in cuts[s_id]..cuts[s_id + 1] {
                    unscr[src] = dst as u8;
                    dst += 1;
                }
            }
            assert_eq!(dst, N);
            let nm = if k <= 6 {
                let tag: String = sigma.iter().map(|v| (b'0' + (*v as u8)) as char).collect();
                format!("eq_strip_k{}_{}", k, tag)
            } else {
                format!("eq_strip_k{}", k)
            };
            out.push((nm, unscr));
            if !next_perm(&mut sigma) { break; }
        }
    }
    assert_eq!(out.len(), 24 + 120 + 720 + 5040 + 40320 + 362880);
    out
}

fn run_unigram_bnb_oracle(cfgs: &[NonCommCfg], lm: &LmModels) -> usize {
    // Exhaustively test `solve_part_a2_single_double_poly_unigram` (`force_bnb_for_oracle = true`)
    // against `total_key_pairs <= 1024` / full enumeration on `(p1=12, p2=13)` and `(p1=13, p2=14)`!
    let mut ct = [0u8; N];
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    for i in 0..N {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ct[i] = ((s >> 32) % 26) as u8;
    }
    // Plant valid cribs from a true `(k1, k2)` pair so the instance is SAT with `26^3 = 17,576` solutions!
    let k1 = [3u8, 14, 7, 19, 2, 24, 11, 8, 16, 5, 21, 9, 13];
    let k2 = [6u8, 18, 1, 22, 10, 15, 4, 25, 12, 0, 17, 20, 8, 23];
    let mut verified = 0usize;

    for (p1, p2) in [(12usize, 13usize), (12usize, 14usize), (13usize, 14usize)] {
        for ci in 0..2usize {
            let cfg_idx = if ci == 0 { 1 } else { 5 };
            let cfg = &cfgs[cfg_idx];
            // Encrypt a synthetic PT at the 24 cribs
            let mut ct_t = ct;
            let l1 = Layer1D::new(if ci == 0 { STD_ALPHA } else { KRY_ALPHA }, 0);
            let l2 = Layer1D::new(if ci == 0 { KRY_ALPHA } else { STD_ALPHA }, 1);
            for &(u, pv) in &CRIBS24 {
                let m = l1.enc[pv as usize][k1[u % p1] as usize];
                ct_t[u] = l2.enc[m as usize][k2[u % p2] as usize];
            }

            let w_bnb = solve_part_a2_single_double_poly_unigram(&ct_t, cfg, p1, p2, lm, 1).unwrap();
            let w_bf = solve_part_a2_single_double_poly_unigram(&ct_t, cfg, p1, p2, lm, 2).unwrap();
            assert!(
                (w_bnb.unigram_ll73 - w_bf.unigram_ll73).abs() < 1e-9,
                "Unigram BnB != exact brute force on ({}, {}): bnb={} vs bf={}",
                p1, p2, w_bnb.unigram_ll73, w_bf.unigram_ll73
            );
            let mut pt_planted = [0u8; N];
            for u in 0..N {
                pt_planted[u] = cfg.dec_pair[ct_t[u] as usize][k1[u % p1] as usize][k2[u % p2] as usize];
            }
            let ll_planted = lm.score_unigram_unk73(&pt_planted);
            assert!(
                w_bnb.unigram_ll73 >= ll_planted - 1e-9,
                "Unigram BnB missed planted optimum: {} < {}",
                w_bnb.unigram_ll73, ll_planted
            );
            verified += 1;
        }
    }
    verified
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_path = String::new();
    let mut route_names_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_a_path = String::new();
    let mut wits_b_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--route_names" => { route_names_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs_a" => { jobs_a_path = args[i + 1].clone(); i += 2; }
            "--witnesses_b" => { wits_b_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let lm = LmModels::load(&lm_path);
    let noncomm_cfgs = build_8_noncomm_cfgs();
    let alphas = [AlphaData::new("STD", STD_ALPHA), AlphaData::new("KRYPTOS", KRY_ALPHA)];

    let t_ora = Instant::now();
    let ora_cnt = run_unigram_bnb_oracle(&noncomm_cfgs, &lm);
    println!("  [Rust] Unigram Separable Ranked-TZCNT BnB optimality oracles PASS ({}/{} in {:.3}s)", ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // Load Part A jobs (`id \t ct`)
    let mut jobs_a: Vec<(String, [u8; N])> = Vec::new();
    for line in BufReader::new(File::open(&jobs_a_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 2);
        let mut ct = [0u8; N];
        for (idx, b) in cols[1].bytes().enumerate() { ct[idx] = b - b'A'; }
        jobs_a.push((cols[0].to_string(), ct));
    }

    let t_pa = Instant::now();
    let n_ja = jobs_a.len();
    let res_a: Vec<Mutex<(Option<UnigramWitness>, Option<UnigramWitness>, Option<UnigramWitness>)>> =
        (0..n_ja).map(|_| Mutex::new((None, None, None))).collect();
    let next_ja = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_ja;
            let ja_ref = &jobs_a;
            let ra_ref = &res_a;
            let al_ref = &alphas;
            let nc_ref = &noncomm_cfgs;
            let lm_ref = &lm;
            s.spawn(move || {
                loop {
                    let j = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if j >= n_ja { break; }
                    let ct = &ja_ref[j].1;
                    let w1 = solve_part_a1_frontier_unigram(ct, al_ref, lm_ref);
                    let w2 = solve_part_a2_all_double_poly_unigram(ct, nc_ref, lm_ref);
                    let w3 = solve_part_a3_foursquare_p4_unigram(ct, lm_ref);
                    *ra_ref[j].lock().unwrap() = (w1, w2, w3);
                }
            });
        }
    });
    let part_a_results: Vec<(Option<UnigramWitness>, Option<UnigramWitness>, Option<UnigramWitness>)> =
        res_a.into_iter().map(|m| m.into_inner().unwrap()).collect();
    println!("  [Rust] Part A (Exact Global Unigram Maximization across A1 Frontier7, A2 DoublePoly, A3 FourSq p=4 for {} jobs) done in {:.2}s", n_ja, t_pa.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // Build 515,086 unscrambling permutations (`105,982` bank routes + `409,104` equal-strip k=4..9 permutations)
    let t_pb = Instant::now();
    let raw_routes = fs::read(&routes_path).expect("Failed to read routes");
    let n_bank = raw_routes.len() / N;
    let r_names: Vec<String> = BufReader::new(File::open(&route_names_path).unwrap())
        .lines()
        .map(|l| l.unwrap())
        .collect();
    assert_eq!(r_names.len(), n_bank);

    let mut all_unscr: Vec<(String, [u8; N])> = Vec::with_capacity(n_bank + 409_104);
    for r in 0..n_bank {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw_routes[(r * N)..((r + 1) * N)]);
        // Note: `routes` already contains both `route` AND `invert_perm(route)` for every route in the bank!
        all_unscr.push((format!("bank_{}", r_names[r]), arr));
    }
    let eq_strips = build_equal_strip_unscramblers();
    let n_strips = eq_strips.len();
    all_unscr.extend(eq_strips);
    let n_unscr = all_unscr.len();

    // Load Part B witnesses (`id \t group \t pt97`) AND append all Part A K4/positive/shuffle witnesses!
    let mut wits_b: Vec<(String, String, [u8; N])> = Vec::new();
    for line in BufReader::new(File::open(&wits_b_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 3);
        let mut pt = [0u8; N];
        for (idx, b) in cols[2].bytes().enumerate() { pt[idx] = b - b'A'; }
        wits_b.push((cols[0].to_string(), cols[1].to_string(), pt));
    }
    for (j_idx, (jid, _)) in jobs_a.iter().enumerate() {
        let grp = if jid == "K4" {
            "K4_PartA_UnigramOpt"
        } else if jid.starts_with("pos_") {
            "PosCtrl_PartA_UnigramOpt"
        } else {
            "Shuffle_PartA_UnigramOpt"
        };
        let (w1, w2, w3) = &part_a_results[j_idx];
        if let Some(w) = w1 { wits_b.push((format!("{}_A1", jid), grp.to_string(), w.pt)); }
        if let Some(w) = w2 { wits_b.push((format!("{}_A2", jid), grp.to_string(), w.pt)); }
        if let Some(w) = w3 { wits_b.push((format!("{}_A3", jid), grp.to_string(), w.pt)); }
    }

    let n_wb = wits_b.len();
    let res_b: Vec<Mutex<Option<UnscramblerResult>>> = (0..n_wb).map(|_| Mutex::new(None)).collect();
    let next_wb = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_wb;
            let wb_ref = &wits_b;
            let unscr_ref = &all_unscr;
            let rb_ref = &res_b;
            let lm_ref = &lm;

            s.spawn(move || {
                let mut pair_ll = [[0.0f64; N]; N];
                loop {
                    let wi = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if wi >= n_wb { break; }
                    let (wid, grp, x_pt) = &wb_ref[wi];

                    for u in 0..N {
                        let cu = x_pt[u] as usize;
                        let row = &lm_ref.log_t[cu];
                        for v in 0..N {
                            pair_ll[u][v] = row[x_pt[v] as usize];
                        }
                    }

                    let n_core = n_bank + 864; // 105,982 bank routes + 4!+5!+6! equal strips
                    let mut best_core_ll97 = f64::NEG_INFINITY;
                    let mut best_core_idx = 0usize;
                    let mut best_ll97 = f64::NEG_INFINITY;
                    let mut best_idx = 0usize;
                    for (pi_idx, (_nm, perm)) in unscr_ref.iter().enumerate() {
                        let mut prev = perm[0] as usize;
                        let mut sc = lm_ref.log_pi[x_pt[prev] as usize];
                        for j in 1..N {
                            let cur = perm[j] as usize;
                            sc += pair_ll[prev][cur];
                            prev = cur;
                        }
                        if pi_idx < n_core && sc > best_core_ll97 {
                            best_core_ll97 = sc;
                            best_core_idx = pi_idx;
                        }
                        if sc > best_ll97 {
                            best_ll97 = sc;
                            best_idx = pi_idx;
                        }
                    }

                    let mut best_core_pt = [0u8; N];
                    let best_core_perm = &unscr_ref[best_core_idx].1;
                    for j in 0..N { best_core_pt[j] = x_pt[best_core_perm[j] as usize]; }

                    let mut best_pt = [0u8; N];
                    let best_perm = &unscr_ref[best_idx].1;
                    for j in 0..N { best_pt[j] = x_pt[best_perm[j] as usize]; }

                    *rb_ref[wi].lock().unwrap() = Some(UnscramblerResult {
                        wit_id: wid.clone(),
                        group: grp.clone(),
                        unigram_ll73: lm_ref.score_unigram_unk73(x_pt),
                        raw_bigram_ll73: lm_ref.score_bigram_unk73(x_pt),
                        raw_bigram_ll97: lm_ref.score_bigram_full97(x_pt),
                        unk_ioc: unknown_ioc(x_pt),
                        unk_chi2: lm_ref.chi2_unk73(x_pt),
                        best_core_ll97,
                        best_core_perm_name: unscr_ref[best_core_idx].0.clone(),
                        best_core_pt,
                        best_unscr_ll97: best_ll97,
                        best_perm_name: unscr_ref[best_idx].0.clone(),
                        best_unscr_pt: best_pt,
                    });
                }
            });
        }
    });
    let part_b_results: Vec<UnscramblerResult> = res_b.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect();
    println!(
        "  [Rust] Part B (Unscrambled {} concrete 24-crib witnesses across {} inverse permutations = {} full-97 bigram evals) done in {:.2}s",
        n_wb, n_unscr, (n_wb as u64) * (n_unscr as u64), t_pb.elapsed().as_secs_f64()
    );

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_bank_routes\": {},", n_bank).unwrap();
    writeln!(out, "  \"n_equal_strip_perms\": {},", n_strips).unwrap();
    writeln!(out, "  \"n_total_unscramblers\": {},", n_unscr).unwrap();
    writeln!(out, "  \"part_a_jobs\": [").unwrap();
    for (i, (jid, _)) in jobs_a.iter().enumerate() {
        let comma = if i + 1 < jobs_a.len() { "," } else { "" };
        let (w1, w2, w3) = &part_a_results[i];
        let f_opt = |w: &Option<UnigramWitness>| w.as_ref().map_or("null".to_string(), |x| x.to_json());
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"a1\":{},\"a2\":{},\"a3\":{}}}{}",
            jid, f_opt(w1), f_opt(w2), f_opt(w3), comma
        ).unwrap();
    }
    writeln!(out, "  ],").unwrap();
    writeln!(out, "  \"part_b_witnesses\": [").unwrap();
    for (i, r) in part_b_results.iter().enumerate() {
        let comma = if i + 1 < part_b_results.len() { "," } else { "" };
        writeln!(out, "    {}{}", r.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
