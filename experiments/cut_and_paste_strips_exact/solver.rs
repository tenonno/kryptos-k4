//! H294: Exact zero-false-negative verification of Cut-and-Paste Paper Strip Transpositions
//! x Periodic Polyalphabetic Substitution, closing H55 (which was exhaustive only for
//! EqualFwd k<=6 and EqualRev k=4 in `fwd` direction, ran 40k-100k step SA on k=7..14 and all
//! VarFwd/VarRev, and never tested `inv` direction where ciphertext is cut into strips):
//!
//!   - Part A1 (EqualFwd, no reversal): k = 4..16 (all k! orders up to 16! = 2.092e13)
//!             x {fwd, inv} x {Sub->Strips, Strips->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var}
//!             x p = 1..14 (all 26^p keys) + Blind Holdout (BC-only p = 2..5 -> score ENE)
//!   - Part A2 (EqualRev, per-strip reversal): k = 4..14 (all 2^k * k! signed orders up to
//!             2^14 * 14! = 1.428e15) x {fwd, inv} x both orders x {STD, KRYPTOS} x 3 modes
//!             x p = 1..12
//!   - Part B1 (Arbitrary Variable-Length Cuts):
//!             * k = 4, min_len >= 2: ALL C(92, 3) = 125,580 cut tuples x 2^4 * 4! = 48,222,720
//!               signed strip transpositions (100% of H55 k=4 VarFwd/VarRev in both fwd & inv!)
//!               x VarFwd p = 1..12 & VarRev p = 1..10
//!             * k = 5, min_len >= 6: ALL C(72, 4) = 1,028,790 cut tuples x 2^5 * 5! = 3,950,553,600
//!               signed strip transpositions (both fwd & inv by T_{k,min}^(-1) == T_{k,min})
//!               x VarFwd p = 1..10 & VarRev p = 1..8
//!   - Part B2 (24 Physical Sculpture-Row & Grid-Row Cut Partitions, k = 4..14):
//!             x {fwd, inv} x both orders x {STD, KRYPTOS} x 3 modes
//!             x VarFwd p = 1..14 & VarRev p = 1..12
//!
//! Verified at startup by:
//!   1. 16-condition exhaustive miniature N=19, k=5 (2^5 * 5! * 26^2 = 2,595,840 states/cond)
//!      brute-force oracle covering {Equal, Unequal} x {NoRev, AllowRev} x {fwd, inv} x {ST, TS}.
//!   2. Exhaustive variable-cut duality & solver oracle on N=14, k=3, min_len=3 (all C(7,2)=21
//!      cuts x 2^3 * 3! = 48 signed orders = 1,008 transpositions x 676 keys).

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
const MAX_K: usize = 16;
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_START: usize = 21;
const ENE_LEN: usize = 13;
const BC_START: usize = 63;
const BC_LEN: usize = 11;

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

const fn build_req_lut() -> [[[u8; 26]; 26]; 2] {
    let mut t = [[[0u8; 26]; 26]; 2];
    let mut pi = 0usize;
    while pi < 26 {
        let mut ci = 0usize;
        while ci < 26 {
            t[0][pi][ci] = ((ci + 26 - pi) % 26) as u8;
            t[1][pi][ci] = ((ci + pi) % 26) as u8;
            ci += 1;
        }
        pi += 1;
    }
    t
}

const fn build_dec_lut() -> [[[u8; 26]; 26]; 2] {
    let mut t = [[[0u8; 26]; 26]; 2];
    let mut ci = 0usize;
    while ci < 26 {
        let mut kv = 0usize;
        while kv < 26 {
            t[0][ci][kv] = ((ci + 26 - kv) % 26) as u8;
            t[1][ci][kv] = ((kv + 26 - ci) % 26) as u8;
            kv += 1;
        }
        ci += 1;
    }
    t
}

const fn build_mod_lut() -> [[u8; 100]; 16] {
    let mut t = [[0u8; 100]; 16];
    let mut p = 1usize;
    while p <= 15 {
        let mut x = 0usize;
        while x < 100 {
            t[p][x] = (x % p) as u8;
            x += 1;
        }
        p += 1;
    }
    t
}

const REQ_LUT: [[[u8; 26]; 26]; 2] = build_req_lut();
const DEC_LUT: [[[u8; 26]; 26]; 2] = build_dec_lut();
const MOD_LUT: [[u8; 100]; 16] = build_mod_lut();

#[derive(Clone)]
struct BigramLm {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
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

#[derive(Clone)]
struct AlphaMap {
    name: &'static str,
    to_idx: [u8; 26],
    to_char: [u8; 26],
}

impl AlphaMap {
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

#[derive(Clone)]
struct HitRecord {
    part: &'static str,
    desc: String,
    k: usize,
    p: usize,
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    cuts: Vec<usize>,
    order: Vec<usize>,
    rev: Vec<u8>,
    key: Vec<u8>,
    pt: [u8; N],
}

impl HitRecord {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.p.cmp(&self.p))
            .then_with(|| other.k.cmp(&self.k))
            .then_with(|| other.desc.cmp(&self.desc))
    }

    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        let cs: Vec<String> = self.cuts.iter().map(|v| v.to_string()).collect();
        let os: Vec<String> = self.order.iter().map(|v| v.to_string()).collect();
        let rs: Vec<String> = self.rev.iter().map(|v| v.to_string()).collect();
        let ks: Vec<String> = self.key.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"k\":{},\"p\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"cuts\":[{}],\"order\":[{}],\"rev\":[{}],\"key\":[{}],\"pt\":\"{}\"}}",
            self.part, self.desc, self.k, self.p, self.unk_ll, self.unk_ioc,
            self.ene_hits, self.bc_hits, cs.join(","), os.join(","), rs.join(","), ks.join(","), pt_s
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
// Strip Geometry & Reference Forward/Decryption Helpers
// ============================================================================

fn equal_cuts(n_len: usize, k: usize) -> Vec<usize> {
    let q = n_len / k;
    let rem = n_len % k;
    let mut cuts = Vec::with_capacity(k + 1);
    let mut pos = 0usize;
    for i in 0..k {
        cuts.push(pos);
        pos += q + if i < rem { 1 } else { 0 };
    }
    cuts.push(n_len);
    cuts
}

/// Build H55 fwd_map: strip `s = order[j]` (`cuts[s]..cuts[s+1]`) is pasted sequentially into `out_pos`.
/// - In `fwd` (`invert = false`): plaintext index `u` maps to ciphertext index `z = fwd_map[u]`.
/// - In `inv` (`invert = true`): ciphertext index `z` maps to plaintext index `u = fwd_map[z]`.
#[inline]
fn build_strip_fwd_map(cuts: &[usize], order: &[usize], rev: &[bool], out_map: &mut [usize]) {
    let k = order.len();
    let mut out_pos = 0usize;
    for j in 0..k {
        let s = order[j];
        let st = cuts[s];
        let en = cuts[s + 1];
        if !rev[s] {
            for in_pos in st..en {
                out_map[in_pos] = out_pos;
                out_pos += 1;
            }
        } else {
            for in_pos in (st..en).rev() {
                out_map[in_pos] = out_pos;
                out_pos += 1;
            }
        }
    }
}

fn decrypt_strips_97(
    cuts: &[usize],
    order: &[usize],
    rev: &[bool],
    invert: bool,
    sub_then_strips: bool,
    ct_idx: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    p: usize,
    key: &[u8],
) -> [u8; N] {
    let mut fmap = [0usize; N];
    build_strip_fwd_map(cuts, order, rev, &mut fmap);
    let d_lut = &DEC_LUT[mode as usize];
    let m_row = &MOD_LUT[p];
    let mut pt = [0u8; N];
    if !invert {
        // fwd: z = fmap[u]
        for u in 0..N {
            let z = fmap[u];
            let sl = m_row[if sub_then_strips { u } else { z }] as usize;
            let pi = d_lut[ct_idx[z] as usize][key[sl] as usize];
            pt[u] = alpha.to_char[pi as usize];
        }
    } else {
        // inv: u = fmap[z]
        for z in 0..N {
            let u = fmap[z];
            let sl = m_row[if sub_then_strips { u } else { z }] as usize;
            let pi = d_lut[ct_idx[z] as usize][key[sl] as usize];
            pt[u] = alpha.to_char[pi as usize];
        }
    }
    pt
}

/// Polish free key slots (`255`) AND non-crib strip permutations/reversals (preserving every crib offset!)
#[allow(clippy::too_many_arguments)]
fn polish_strip_witness_97(
    cuts: &[usize],
    init_order: &[usize],
    init_rev: &[bool],
    fixed_strip_mask: u16, // strips whose output offset & rev MUST NOT move!
    allow_rev: bool,
    invert: bool,
    sub_then_strips: bool,
    ct_idx: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    p: usize,
    base_key: &[u8],
    lm: &BigramLm,
) -> (Vec<usize>, Vec<u8>, Vec<u8>, [u8; N], f64) {
    let k = init_order.len();
    let mut order = init_order.to_vec();
    let mut rev = init_rev.to_vec();

    // Step 1: Optimize free key slots (`base_key[sl] == 255`)
    let free_slots: Vec<usize> = (0..p).filter(|&s| base_key[s] == 255).collect();
    let mut key: Vec<u8> = base_key[0..p].iter().map(|&v| if v == 255 { 0 } else { v }).collect();
    let mut best_pt = decrypt_strips_97(cuts, &order, &rev, invert, sub_then_strips, ct_idx, alpha, mode, p, &key);
    let mut best_ll = lm.score_unknown_73(&best_pt);

    if !free_slots.is_empty() {
        for _pass in 0..2 {
            for &sl in &free_slots {
                let mut bv = key[sl];
                for v in 0..26u8 {
                    key[sl] = v;
                    let pt = decrypt_strips_97(cuts, &order, &rev, invert, sub_then_strips, ct_idx, alpha, mode, p, &key);
                    let ll = lm.score_unknown_73(&pt);
                    if ll > best_ll {
                        best_ll = ll;
                        bv = v;
                        best_pt = pt;
                    }
                }
                key[sl] = bv;
            }
        }
    }

    // Step 2: Polish non-crib strips (flipping rev of non-crib strips if allow_rev, swapping two
    // non-crib strips of equal length anywhere, or swapping adjacent non-crib strips in the same gap!)
    for _pass in 0..2 {
        let mut improved = false;
        if allow_rev {
            for s in 0..k {
                if ((fixed_strip_mask >> s) & 1) != 0 { continue; }
                rev[s] = !rev[s];
                let pt = decrypt_strips_97(cuts, &order, &rev, invert, sub_then_strips, ct_idx, alpha, mode, p, &key);
                let ll = lm.score_unknown_73(&pt);
                if ll > best_ll + 1e-9 {
                    best_ll = ll;
                    best_pt = pt;
                    improved = true;
                } else {
                    rev[s] = !rev[s];
                }
            }
        }
        for i in 0..k {
            if ((fixed_strip_mask >> order[i]) & 1) != 0 { continue; }
            for j in (i + 1)..k {
                let si = order[i];
                let sj = order[j];
                if ((fixed_strip_mask >> si) & 1) != 0 || ((fixed_strip_mask >> sj) & 1) != 0 { continue; }
                let li = cuts[si + 1] - cuts[si];
                let lj = cuts[sj + 1] - cuts[sj];
                // Valid crib-offset-preserving swap iff li == lj OR no fixed strip sits between i and j!
                let same_gap = ((i + 1)..j).all(|m| ((fixed_strip_mask >> order[m]) & 1) == 0);
                if li != lj && !same_gap { continue; }
                order.swap(i, j);
                let pt = decrypt_strips_97(cuts, &order, &rev, invert, sub_then_strips, ct_idx, alpha, mode, p, &key);
                let ll = lm.score_unknown_73(&pt);
                if ll > best_ll + 1e-9 {
                    best_ll = ll;
                    best_pt = pt;
                    improved = true;
                } else {
                    order.swap(i, j);
                }
            }
        }
        if !improved { break; }
    }

    let rev_u8: Vec<u8> = rev.into_iter().map(|b| if b { 1 } else { 0 }).collect();
    (order, rev_u8, key, best_pt, best_ll)
}

// ============================================================================
// Exact Multi-Gap Subset-Sum Partition Verifier & Witness Builder
// ============================================================================

/// Given available non-crib strip IDs `avail_strips` (with lengths `cuts[s+1] - cuts[s]`) and
/// required gap lengths `gaps[0..n_gaps]` (whose sum equals `sum_{s in avail_strips} len(s)`),
/// check if `avail_strips` can be partitioned into `n_gaps` subsets matching `gaps`, and return
/// one concrete partition `Vec<Vec<usize>>` if possible!
fn partition_strips_into_gaps(cuts: &[usize], avail_strips: &[usize], gaps: &[usize]) -> Option<Vec<Vec<usize>>> {
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); gaps.len()];
    let mut rem_gaps = gaps.to_vec();

    // Sort available strips descending by length for instant pruning!
    let mut sorted_avail = avail_strips.to_vec();
    sorted_avail.sort_by_key(|&s| std::cmp::Reverse(cuts[s + 1] - cuts[s]));

    fn backtrack(
        idx: usize,
        sorted_avail: &[usize],
        cuts: &[usize],
        rem_gaps: &mut [usize],
        bins: &mut [Vec<usize>],
    ) -> bool {
        if idx == sorted_avail.len() {
            return rem_gaps.iter().all(|&g| g == 0);
        }
        let s = sorted_avail[idx];
        let len_s = cuts[s + 1] - cuts[s];
        for b in 0..rem_gaps.len() {
            if rem_gaps[b] < len_s { continue; }
            // Symmetry break: if two bins currently have identical remaining capacity, only try the first!
            if (0..b).any(|pb| rem_gaps[pb] == rem_gaps[b]) {
                continue;
            }
            rem_gaps[b] -= len_s;
            bins[b].push(s);
            if backtrack(idx + 1, sorted_avail, cuts, rem_gaps, bins) {
                return true;
            }
            bins[b].pop();
            rem_gaps[b] += len_s;
        }
        false
    }

    if backtrack(0, &sorted_avail, cuts, &mut rem_gaps, &mut bins) {
        Some(bins)
    } else {
        None
    }
}

// ============================================================================
// General Exact Fixed-Cut Crib-Strip Placement CSP (Works for ANY N <= 97, k <= 16!)
// ============================================================================

#[derive(Clone)]
struct CribStripInfo {
    strip_id: usize,
    start: usize,
    len: usize,
    cribs: Vec<(usize, u8)>, // (local offset d in 0..len, crib_pidx)
}

struct FixedCutPlan {
    n_len: usize,
    k: usize,
    cuts: Vec<usize>,
    lens: Vec<usize>,
    all_dp: u128,
    dp_without_one: [u128; MAX_K],
    // For fwd direction (depending on active crib mask, e.g. full 24 vs BC-only 11):
    crib_strips: Vec<CribStripInfo>, // sorted by cribs.len() DESC!
    zero_strips: Vec<usize>,
    zero_dp: u128,
    rem_any_dp: Vec<u128>, // rem_any_dp[idx] = subset sums of (zero_strips U crib_strips[idx+1..])
    cand_offs: Vec<Vec<usize>>,
}

impl FixedCutPlan {
    fn build(cuts: &[usize], crib_pidx: &[u8]) -> Self {
        let n_len = *cuts.last().unwrap();
        let k = cuts.len() - 1;
        assert!(n_len <= 100 && k <= MAX_K);
        let lens: Vec<usize> = (0..k).map(|s| cuts[s + 1] - cuts[s]).collect();

        let mut all_dp: u128 = 1;
        for &l in &lens {
            all_dp |= all_dp << l;
        }
        let mut dp_without_one = [0u128; MAX_K];
        for s in 0..k {
            let mut d = 1u128;
            for t in 0..k {
                if t != s { d |= d << lens[t]; }
            }
            dp_without_one[s] = d;
        }

        let mut crib_strips = Vec::new();
        let mut zero_strips = Vec::new();
        for s in 0..k {
            let st = cuts[s];
            let en = cuts[s + 1];
            let mut cr = Vec::new();
            for u in st..en {
                if crib_pidx[u] != 255 {
                    cr.push((u - st, crib_pidx[u]));
                }
            }
            if cr.is_empty() {
                zero_strips.push(s);
            } else {
                crib_strips.push(CribStripInfo {
                    strip_id: s,
                    start: st,
                    len: en - st,
                    cribs: cr,
                });
            }
        }
        // Heavy-first ordering: place strips with the MOST cribs first!
        crib_strips.sort_by(|a, b| b.cribs.len().cmp(&a.cribs.len()).then_with(|| a.strip_id.cmp(&b.strip_id)));

        let mut zero_dp: u128 = 1;
        for &zs in &zero_strips {
            zero_dp |= zero_dp << lens[zs];
        }

        let m = crib_strips.len();
        let mut rem_any_dp = vec![zero_dp; m];
        for idx in 0..m {
            let mut d = zero_dp;
            for nxt in (idx + 1)..m {
                d |= d << crib_strips[nxt].len;
            }
            rem_any_dp[idx] = d;
        }

        let mut cand_offs = Vec::with_capacity(m);
        for idx in 0..m {
            let s = crib_strips[idx].strip_id;
            let l = crib_strips[idx].len;
            let dwo = dp_without_one[s];
            let mut offs = Vec::new();
            for off in 0..=(n_len - l) {
                if ((dwo >> off) & 1) != 0 && ((dwo >> (n_len - l - off)) & 1) != 0 {
                    offs.push(off);
                }
            }
            cand_offs.push(offs);
        }

        Self {
            n_len,
            k,
            cuts: cuts.to_vec(),
            lens,
            all_dp,
            dp_without_one,
            crib_strips,
            zero_strips,
            zero_dp,
            rem_any_dp,
            cand_offs,
        }
    }

    /// Exact `fwd` solver (`z = fwd_map[u]`): returns `(partial_key[0..16], witness_order, witness_rev, fixed_strip_mask)`
    #[allow(clippy::too_many_arguments)]
    fn solve_fwd(
        &self,
        allow_rev: bool,
        sub_then_strips: bool,
        mode: u8,
        p: usize,
        ct_idx: &[u8],
        out_hits: &mut Vec<([u8; 16], Vec<usize>, Vec<bool>, u16)>,
    ) {
        let m = self.crib_strips.len();
        let mut placed: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(m); // (off, len, strip_id, rev)
        let mut occ_mask: u128 = 0;
        let mut key = [255u8; 16];
        let r_lut = &REQ_LUT[mode as usize];
        let m_row = &MOD_LUT[p];

        #[allow(clippy::too_many_arguments)]
        fn dfs_fwd_strips(
            idx: usize,
            plan: &FixedCutPlan,
            allow_rev: bool,
            sub_then_strips: bool,
            r_lut: &[[u8; 26]; 26],
            m_row: &[u8; 100],
            ct_idx: &[u8],
            occ_mask: u128,
            placed: &mut Vec<(usize, usize, usize, bool)>,
            key: &mut [u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>, Vec<bool>, u16)>,
        ) {
            if idx == plan.crib_strips.len() {
                // Sort placed crib strips by output offset and verify exact zero_strips multi-gap partition!
                let mut sorted_p = placed.clone();
                sorted_p.sort_unstable_by_key(|x| x.0);
                let mut gaps = Vec::with_capacity(sorted_p.len() + 1);
                let mut prev_end = 0usize;
                for &(off, len, _, _) in &sorted_p {
                    let g = off - prev_end;
                    if ((plan.zero_dp >> g) & 1) == 0 {
                        return;
                    }
                    gaps.push(g);
                    prev_end = off + len;
                }
                let last_g = plan.n_len - prev_end;
                if ((plan.zero_dp >> last_g) & 1) == 0 {
                    return;
                }
                gaps.push(last_g);

                if let Some(bins) = partition_strips_into_gaps(&plan.cuts, &plan.zero_strips, &gaps) {
                    let mut order = Vec::with_capacity(plan.k);
                    let mut rev = vec![false; plan.k];
                    let mut fmask = 0u16;
                    for (bi, &( _, _, sid, rv)) in sorted_p.iter().enumerate() {
                        order.extend_from_slice(&bins[bi]);
                        order.push(sid);
                        rev[sid] = rv;
                        fmask |= 1u16 << sid;
                    }
                    order.extend_from_slice(&bins[sorted_p.len()]);
                    out.push((*key, order, rev, fmask));
                }
                return;
            }

            let cs = &plan.crib_strips[idx];
            let l = cs.len;
            let base_mask: u128 = (1u128 << l) - 1;
            let rem_dp = plan.rem_any_dp[idx];
            let rev_hi = if allow_rev { 1u8 } else { 0u8 };

            for &off in &plan.cand_offs[idx] {
                let smask = base_mask << off;
                if (occ_mask & smask) != 0 {
                    continue;
                }
                // Quick gap check against nearest already-placed neighbors (and 0 / n_len) using rem_dp!
                let mut lo_bound = 0usize;
                let mut hi_bound = plan.n_len;
                for &(poff, plen, _, _) in placed.iter() {
                    if poff + plen <= off {
                        if poff + plen > lo_bound { lo_bound = poff + plen; }
                    } else if poff >= off + l {
                        if poff < hi_bound { hi_bound = poff; }
                    }
                }
                if ((rem_dp >> (off - lo_bound)) & 1) == 0 || ((rem_dp >> (hi_bound - (off + l))) & 1) == 0 {
                    continue;
                }

                for rv_u8 in 0..=rev_hi {
                    let rv = rv_u8 != 0;
                    let mut applied = [0u8; 16];
                    let mut n_app = 0usize;
                    let mut ok = true;
                    for &(d, pv) in &cs.cribs {
                        let u = cs.start + d;
                        let z = off + if !rv { d } else { l - 1 - d };
                        let sl = m_row[if sub_then_strips { u } else { z }] as usize;
                        let kv = r_lut[pv as usize][ct_idx[z] as usize];
                        let cur = key[sl];
                        if cur != 255 {
                            if cur != kv { ok = false; break; }
                        } else {
                            key[sl] = kv;
                            applied[n_app] = sl as u8;
                            n_app += 1;
                        }
                    }
                    if ok {
                        placed.push((off, l, cs.strip_id, rv));
                        dfs_fwd_strips(
                            idx + 1, plan, allow_rev, sub_then_strips, r_lut, m_row,
                            ct_idx, occ_mask | smask, placed, key, out,
                        );
                        placed.pop();
                    }
                    for a in 0..n_app {
                        key[applied[a] as usize] = 255;
                    }
                }
            }
        }

        dfs_fwd_strips(
            0, self, allow_rev, sub_then_strips, r_lut, m_row,
            ct_idx, occ_mask, &mut placed, &mut key, out_hits,
        );
    }

    /// Exact `inv` solver (`u = fwd_map[z]`): covers active plaintext crib intervals (1 or 2 blocks!)
    /// with concrete ciphertext strips `0..k`, then verifies exact multi-gap subset-sum partition!
    #[allow(clippy::too_many_arguments)]
    fn solve_inv(
        &self,
        crib_blocks: &[(usize, usize)], // sorted disjoint [start, end_inclusive] blocks of cribs!
        allow_rev: bool,
        sub_then_strips: bool,
        mode: u8,
        p: usize,
        ct_idx: &[u8],
        crib_pidx: &[u8],
        out_hits: &mut Vec<([u8; 16], Vec<usize>, Vec<bool>, u16)>,
    ) {
        assert!(!crib_blocks.is_empty() && crib_blocks.len() <= 2);
        let r_lut = &REQ_LUT[mode as usize];
        let m_row = &MOD_LUT[p];
        let mut key = [255u8; 16];
        let mut block0_strips: Vec<(usize, bool)> = Vec::with_capacity(self.k);
        let mut block1_strips: Vec<(usize, bool)> = Vec::with_capacity(self.k);

        #[inline(always)]
        fn check_placed_inv_strip(
            s: usize,
            rv: bool,
            out_pos: usize,
            cuts: &[usize],
            sub_then_strips: bool,
            r_lut: &[[u8; 26]; 26],
            m_row: &[u8; 100],
            ct_idx: &[u8],
            crib_pidx: &[u8],
            key: &mut [u8; 16],
            applied: &mut [u8; 16],
            n_app: &mut usize,
        ) -> bool {
            let st = cuts[s];
            let l = cuts[s + 1] - st;
            for d in 0..l {
                let u = out_pos + d;
                let pv = crib_pidx[u];
                if pv != 255 {
                    let z = if !rv { st + d } else { st + l - 1 - d };
                    let sl = m_row[if sub_then_strips { u } else { z }] as usize;
                    let kv = r_lut[pv as usize][ct_idx[z] as usize];
                    let cur = key[sl];
                    if cur != 255 {
                        if cur != kv { return false; }
                    } else {
                        key[sl] = kv;
                        applied[*n_app] = sl as u8;
                        *n_app += 1;
                    }
                }
            }
            true
        }

        #[inline]
        fn rem_dp_for_mask(plan: &FixedCutPlan, used_mask: u16) -> u128 {
            let mut d = 1u128;
            for s in 0..plan.k {
                if ((used_mask >> s) & 1) == 0 {
                    d |= d << plan.lens[s];
                }
            }
            d
        }

        #[allow(clippy::too_many_arguments)]
        fn finish_inv(
            plan: &FixedCutPlan,
            used_mask: u16,
            gaps: &[usize],
            b0: &[(usize, bool)],
            b1: &[(usize, bool)],
            has_mid_gap: bool,
            key: &[u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>, Vec<bool>, u16)>,
        ) {
            let avail: Vec<usize> = (0..plan.k).filter(|&s| ((used_mask >> s) & 1) == 0).collect();
            if let Some(bins) = partition_strips_into_gaps(&plan.cuts, &avail, gaps) {
                let mut order = Vec::with_capacity(plan.k);
                let mut rev = vec![false; plan.k];
                order.extend_from_slice(&bins[0]);
                for &(sid, rv) in b0 {
                    order.push(sid);
                    rev[sid] = rv;
                }
                if has_mid_gap {
                    order.extend_from_slice(&bins[1]);
                    for &(sid, rv) in b1 {
                        order.push(sid);
                        rev[sid] = rv;
                    }
                    order.extend_from_slice(&bins[2]);
                } else {
                    for &(sid, rv) in b1 {
                        order.push(sid);
                        rev[sid] = rv;
                    }
                    order.extend_from_slice(&bins[1]);
                }
                out.push((*key, order, rev, used_mask));
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_block1(
            cur_pos: usize,
            is_first_in_b1: bool,
            b1_start: usize,
            b1_end: usize,
            g0: usize,
            g1: usize,
            plan: &FixedCutPlan,
            allow_rev: bool,
            sub_then_strips: bool,
            r_lut: &[[u8; 26]; 26],
            m_row: &[u8; 100],
            ct_idx: &[u8],
            crib_pidx: &[u8],
            used_mask: u16,
            b0: &[(usize, bool)],
            b1: &mut Vec<(usize, bool)>,
            key: &mut [u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>, Vec<bool>, u16)>,
        ) {
            if cur_pos > b1_end {
                let g2 = plan.n_len - cur_pos;
                let rdp = rem_dp_for_mask(plan, used_mask);
                if ((rdp >> g0) & 1) == 0 || ((rdp >> g1) & 1) == 0 || ((rdp >> g2) & 1) == 0 {
                    return;
                }
                finish_inv(plan, used_mask, &[g0, g1, g2], b0, b1, true, key, out);
                return;
            }
            let rev_hi = if allow_rev { 1u8 } else { 0u8 };
            for s in 0..plan.k {
                if ((used_mask >> s) & 1) != 0 { continue; }
                let l = plan.lens[s];
                if cur_pos + l > plan.n_len { continue; }
                if is_first_in_b1 && cur_pos + l <= b1_start { continue; }
                for rv_u8 in 0..=rev_hi {
                    let rv = rv_u8 != 0;
                    let mut app = [0u8; 16];
                    let mut n_app = 0usize;
                    if check_placed_inv_strip(
                        s, rv, cur_pos, &plan.cuts, sub_then_strips, r_lut, m_row,
                        ct_idx, crib_pidx, key, &mut app, &mut n_app,
                    ) {
                        b1.push((s, rv));
                        dfs_block1(
                            cur_pos + l, false, b1_start, b1_end, g0, g1, plan, allow_rev,
                            sub_then_strips, r_lut, m_row, ct_idx, crib_pidx,
                            used_mask | (1u16 << s), b0, b1, key, out,
                        );
                        b1.pop();
                    }
                    for a in 0..n_app { key[app[a] as usize] = 255; }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_block0(
            cur_pos: usize,
            is_first_in_b0: bool,
            g0: usize,
            crib_blocks: &[(usize, usize)],
            plan: &FixedCutPlan,
            allow_rev: bool,
            sub_then_strips: bool,
            r_lut: &[[u8; 26]; 26],
            m_row: &[u8; 100],
            ct_idx: &[u8],
            crib_pidx: &[u8],
            used_mask: u16,
            b0: &mut Vec<(usize, bool)>,
            b1: &mut Vec<(usize, bool)>,
            key: &mut [u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>, Vec<bool>, u16)>,
        ) {
            let (b0_start, b0_end) = crib_blocks[0];
            if cur_pos > b0_end {
                if crib_blocks.len() == 1 {
                    let g1 = plan.n_len - cur_pos;
                    let rdp = rem_dp_for_mask(plan, used_mask);
                    if ((rdp >> g0) & 1) == 0 || ((rdp >> g1) & 1) == 0 { return; }
                    finish_inv(plan, used_mask, &[g0, g1], b0, &[], false, key, out);
                    return;
                }
                let (b1_start, b1_end) = crib_blocks[1];
                if cur_pos > b1_end {
                    // Single long strip(s) already covered BOTH block 0 and block 1!
                    let g1 = plan.n_len - cur_pos;
                    let rdp = rem_dp_for_mask(plan, used_mask);
                    if ((rdp >> g0) & 1) == 0 || ((rdp >> g1) & 1) == 0 { return; }
                    finish_inv(plan, used_mask, &[g0, g1], b0, &[], false, key, out);
                    return;
                }
                if cur_pos > b1_start {
                    // Already entered block 1 directly with zero middle gap! Keep extending to b1_end!
                    let rev_hi = if allow_rev { 1u8 } else { 0u8 };
                    for s in 0..plan.k {
                        if ((used_mask >> s) & 1) != 0 { continue; }
                        let l = plan.lens[s];
                        if cur_pos + l > plan.n_len { continue; }
                        for rv_u8 in 0..=rev_hi {
                            let rv = rv_u8 != 0;
                            let mut app = [0u8; 16];
                            let mut n_app = 0usize;
                            if check_placed_inv_strip(
                                s, rv, cur_pos, &plan.cuts, sub_then_strips, r_lut, m_row,
                                ct_idx, crib_pidx, key, &mut app, &mut n_app,
                            ) {
                                b0.push((s, rv));
                                dfs_block0(
                                    cur_pos + l, false, g0, crib_blocks, plan, allow_rev,
                                    sub_then_strips, r_lut, m_row, ct_idx, crib_pidx,
                                    used_mask | (1u16 << s), b0, b1, key, out,
                                );
                                b0.pop();
                            }
                            for a in 0..n_app { key[app[a] as usize] = 255; }
                        }
                    }
                    return;
                }
                // cur_pos <= b1_start: pick valid middle gap g1 in 0..=(b1_start - cur_pos)!
                let rdp = rem_dp_for_mask(plan, used_mask);
                if ((rdp >> g0) & 1) == 0 { return; }
                for p2 in cur_pos..=b1_start {
                    let g1 = p2 - cur_pos;
                    if ((rdp >> g1) & 1) == 0 { continue; }
                    b1.clear();
                    dfs_block1(
                        p2, true, b1_start, b1_end, g0, g1, plan, allow_rev,
                        sub_then_strips, r_lut, m_row, ct_idx, crib_pidx,
                        used_mask, b0, b1, key, out,
                    );
                }
                return;
            }

            let rev_hi = if allow_rev { 1u8 } else { 0u8 };
            for s in 0..plan.k {
                if ((used_mask >> s) & 1) != 0 { continue; }
                let l = plan.lens[s];
                if cur_pos + l > plan.n_len { continue; }
                if is_first_in_b0 && cur_pos + l <= b0_start { continue; }
                if ((plan.dp_without_one[s] >> g0) & 1) == 0 { continue; }
                for rv_u8 in 0..=rev_hi {
                    let rv = rv_u8 != 0;
                    let mut app = [0u8; 16];
                    let mut n_app = 0usize;
                    if check_placed_inv_strip(
                        s, rv, cur_pos, &plan.cuts, sub_then_strips, r_lut, m_row,
                        ct_idx, crib_pidx, key, &mut app, &mut n_app,
                    ) {
                        b0.push((s, rv));
                        dfs_block0(
                            cur_pos + l, false, g0, crib_blocks, plan, allow_rev,
                            sub_then_strips, r_lut, m_row, ct_idx, crib_pidx,
                            used_mask | (1u16 << s), b0, b1, key, out,
                        );
                        b0.pop();
                    }
                    for a in 0..n_app { key[app[a] as usize] = 255; }
                }
            }
        }

        let b0_start = crib_blocks[0].0;
        for p1 in 0..=b0_start {
            if ((self.all_dp >> p1) & 1) == 0 { continue; }
            block0_strips.clear();
            block1_strips.clear();
            dfs_block0(
                p1, true, p1, crib_blocks, self, allow_rev, sub_then_strips,
                r_lut, m_row, ct_idx, crib_pidx, 0u16,
                &mut block0_strips, &mut block1_strips, &mut key, out_hits,
            );
        }
    }
}

// ============================================================================
// Ultra-Fast Hoisted Small-k Arbitrary Variable-Cut Solver (k = 4 & k = 5)
// ============================================================================

/// Generate all cut tuples `[0, c_1, ..., c_{k-1}, n_len]` with every strip length >= min_len.
fn enumerate_variable_cuts(n_len: usize, k: usize, min_len: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(k + 1);
    cur.push(0);

    fn rec(step: usize, k: usize, n_len: usize, min_len: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if step == k {
            cur.push(n_len);
            out.push(cur.clone());
            cur.pop();
            return;
        }
        let prev = *cur.last().unwrap();
        let lo = prev + min_len;
        let hi = n_len - (k - step) * min_len;
        for c in lo..=hi {
            cur.push(c);
            rec(step + 1, k, n_len, min_len, cur, out);
            cur.pop();
        }
    }

    rec(1, k, n_len, min_len, &mut cur, &mut out);
    out
}

/// Compact pre-compiled crib-placement schedule for small k (k <= 5):
/// Because k <= 5 has at most 5! = 120 permutations, we pre-deduplicate ALL valid crib-strip
/// offset tuples `(off[cs_0], ..., off[cs_{m-1}])` for a cut partition ONCE outside all 23 jobs,
/// organizing them into a 2-level prefix tree `(off_0) -> Vec<(off_1, ..., witness_order)>`!
/// That way, `off_0` (which has 7..24 cribs!) prunes 95%-99.9% of branches AT LEVEL 1 across
/// all periods simultaneously using bitmasks, with ZERO per-job DP or sorting!
struct SmallKLevel1 {
    off0: u8,
    tails: Vec<([u8; 5], [u8; 5])>, // (offs[0..m], full_witness_order[0..k])
}

struct SmallKCompiledCut {
    k: u8,
    m: u8,
    fixed_mask: u16,
    cs_sid: [u8; 5],
    cs_len: [u8; 5],
    // Crib entries partitioned by crib strip 0..m: (u_pos, crib_idx, local_d)
    cs_cribs: [Vec<(u8, u8, u8)>; 5],
    lvl1: Vec<SmallKLevel1>,
}

fn compile_small_k_cut(cuts: &[usize], u_cribs: &[(usize, usize)]) -> SmallKCompiledCut {
    let k = cuts.len() - 1;
    assert!(k <= 5);
    let mut cstrips: Vec<(usize, usize, Vec<(u8, u8, u8)>)> = Vec::new();
    let mut fixed_mask = 0u16;
    for s in 0..k {
        let st = cuts[s];
        let en = cuts[s + 1];
        let mut cr = Vec::new();
        for &(u, cidx) in u_cribs {
            if u >= st && u < en {
                cr.push((u as u8, cidx as u8, (u - st) as u8));
            }
        }
        if !cr.is_empty() {
            fixed_mask |= 1u16 << s;
            cstrips.push((s, en - st, cr));
        }
    }
    cstrips.sort_by(|a, b| b.2.len().cmp(&a.2.len()).then_with(|| a.0.cmp(&b.0)));
    let m = cstrips.len();
    let mut cs_id = [0usize; 5];
    let mut cs_sid = [0u8; 5];
    let mut cs_len = [0u8; 5];
    let mut cs_cribs: [Vec<(u8, u8, u8)>; 5] = Default::default();
    for idx in 0..m {
        cs_id[idx] = cstrips[idx].0;
        cs_sid[idx] = cstrips[idx].0 as u8;
        cs_len[idx] = cstrips[idx].1 as u8;
        cs_cribs[idx] = cstrips[idx].2.clone();
    }

    let mut perm: Vec<usize> = (0..k).collect();
    let mut seen_offs: Vec<([u8; 5], [u8; 5])> = Vec::new();

    fn next_p(a: &mut [usize]) -> bool {
        let n = a.len();
        if n < 2 { return false; }
        let mut i = n - 2;
        while a[i] >= a[i + 1] {
            if i == 0 { return false; }
            i -= 1;
        }
        let mut j = n - 1;
        while a[j] <= a[i] { j -= 1; }
        a.swap(i, j);
        a[(i + 1)..].reverse();
        true
    }

    loop {
        let mut pos_of = [0u8; 5];
        let mut cur_off = 0usize;
        for &s in &perm {
            pos_of[s] = cur_off as u8;
            cur_off += cuts[s + 1] - cuts[s];
        }
        let mut offs = [0u8; 5];
        for idx in 0..m {
            offs[idx] = pos_of[cs_id[idx]];
        }
        let mut ord5 = [0u8; 5];
        for j in 0..k { ord5[j] = perm[j] as u8; }
        seen_offs.push((offs, ord5));
        if !next_p(&mut perm) { break; }
    }
    seen_offs.sort_unstable_by_key(|x| x.0);
    seen_offs.dedup_by_key(|x| x.0);

    let mut lvl1: Vec<SmallKLevel1> = Vec::new();
    for (offs, ord5) in seen_offs {
        if let Some(last) = lvl1.last_mut() {
            if last.off0 == offs[0] {
                last.tails.push((offs, ord5));
                continue;
            }
        }
        lvl1.push(SmallKLevel1 {
            off0: offs[0],
            tails: vec![(offs, ord5)],
        });
    }

    SmallKCompiledCut {
        k: k as u8,
        m: m as u8,
        fixed_mask,
        cs_sid,
        cs_len,
        cs_cribs,
        lvl1,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_small_k_compiled_cut<F>(
    cc: &SmallKCompiledCut,
    sub_then_strips: bool,
    mode: u8,
    max_p_fwd: usize,
    max_p_rev: usize,
    ct_idx: &[u8],
    crib_vals: &[u8],
    on_hit: &mut F,
) where
    F: FnMut(bool, usize, &[u8], &[usize], &[bool], u16),
{
    let m = cc.m as usize;
    let k = cc.k as usize;
    let r_lut = &REQ_LUT[mode as usize];
    let init_pmask_fwd: u16 = if max_p_fwd > 0 { ((1u16 << max_p_fwd) - 1) << 1 } else { 0 };
    let init_pmask_rev: u16 = if max_p_rev > 0 { ((1u16 << max_p_rev) - 1) << 1 } else { 0 };

    #[inline(always)]
    fn apply_strip_pmask(
        cribs: &[(u8, u8, u8)],
        off: usize,
        len: usize,
        rv: bool,
        sub_then_strips: bool,
        r_lut: &[[u8; 26]; 26],
        ct_idx: &[u8],
        crib_vals: &[u8],
        mut pmask: u16,
        keys: &mut [[u8; 13]; 13],
    ) -> u16 {
        for &(u_u8, cidx_u8, d_u8) in cribs {
            let u = u_u8 as usize;
            let d = d_u8 as usize;
            let z = off + if !rv { d } else { len - 1 - d };
            let kv = r_lut[crib_vals[cidx_u8 as usize] as usize][ct_idx[z] as usize];
            let pos = if sub_then_strips { u } else { z };
            let mut it = pmask;
            while it != 0 {
                let p = it.trailing_zeros() as usize;
                it &= it - 1;
                let sl = MOD_LUT[p][pos] as usize;
                let cur = keys[p][sl];
                if cur == 255 {
                    keys[p][sl] = kv;
                } else if cur != kv {
                    pmask &= !(1u16 << p);
                }
            }
            if pmask == 0 {
                break;
            }
        }
        pmask
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_tail<F>(
        idx: usize,
        m: usize,
        k: usize,
        cc: &SmallKCompiledCut,
        offs: &[u8; 5],
        ord5: &[u8; 5],
        sub_then_strips: bool,
        r_lut: &[[u8; 26]; 26],
        ct_idx: &[u8],
        crib_vals: &[u8],
        init_pmask_fwd: u16,
        init_pmask_rev: u16,
        rev_bits: u8,
        pmask: u16,
        keys: &[[u8; 13]; 13],
        on_hit: &mut F,
    ) where
        F: FnMut(bool, usize, &[u8], &[usize], &[bool], u16),
    {
        if idx == m {
            let mut order_arr = [0usize; 5];
            for j in 0..k { order_arr[j] = ord5[j] as usize; }
            let mut rev_arr = [false; 5];
            for c_i in 0..m {
                if ((rev_bits >> c_i) & 1) != 0 {
                    rev_arr[cc.cs_sid[c_i] as usize] = true;
                }
            }
            if rev_bits == 0 {
                let mut mf = pmask & init_pmask_fwd;
                while mf != 0 {
                    let p = mf.trailing_zeros() as usize;
                    mf &= mf - 1;
                    on_hit(false, p, &keys[p][0..p], &order_arr[0..k], &rev_arr[0..k], cc.fixed_mask);
                }
            }
            let mut mr = pmask & init_pmask_rev;
            while mr != 0 {
                let p = mr.trailing_zeros() as usize;
                mr &= mr - 1;
                on_hit(true, p, &keys[p][0..p], &order_arr[0..k], &rev_arr[0..k], cc.fixed_mask);
            }
            return;
        }

        let off = offs[idx] as usize;
        let len = cc.cs_len[idx] as usize;
        let cribs = &cc.cs_cribs[idx];
        let max_rv = if (pmask & init_pmask_rev) != 0 { 1u8 } else { 0u8 };

        for rv_u8 in 0..=max_rv {
            let base_pm = if rv_u8 == 0 { pmask } else { pmask & init_pmask_rev };
            if base_pm == 0 { continue; }
            let mut nxt_keys = *keys;
            let npm = apply_strip_pmask(
                cribs, off, len, rv_u8 != 0, sub_then_strips, r_lut, ct_idx, crib_vals, base_pm, &mut nxt_keys,
            );
            if npm != 0 {
                dfs_tail(
                    idx + 1, m, k, cc, offs, ord5, sub_then_strips, r_lut, ct_idx, crib_vals,
                    init_pmask_fwd, init_pmask_rev, rev_bits | (rv_u8 << idx), npm, &nxt_keys, on_hit,
                );
            }
        }
    }

    let l0 = cc.cs_len[0] as usize;
    let cribs0 = &cc.cs_cribs[0];
    let max_rv0 = if init_pmask_rev != 0 { 1u8 } else { 0u8 };

    for l1 in &cc.lvl1 {
        let off0 = l1.off0 as usize;
        for rv0 in 0..=max_rv0 {
            let start_pm = if rv0 == 0 { init_pmask_fwd | init_pmask_rev } else { init_pmask_rev };
            if start_pm == 0 { continue; }
            let mut keys0 = [[255u8; 13]; 13];
            let pm0 = apply_strip_pmask(
                cribs0, off0, l0, rv0 != 0, sub_then_strips, r_lut, ct_idx, crib_vals, start_pm, &mut keys0,
            );
            if pm0 == 0 {
                continue;
            }
            for &(ref offs, ref ord5) in &l1.tails {
                dfs_tail(
                    1, m, k, cc, offs, ord5, sub_then_strips, r_lut, ct_idx, crib_vals,
                    init_pmask_fwd, init_pmask_rev, rv0, pm0, &keys0, on_hit,
                );
            }
        }
    }
}

// ============================================================================
// Miniature Exhaustive Brute-Force Oracles (Executed at Startup)
// ============================================================================

fn run_mini_strip_oracles() -> usize {
    let mut verified = 0usize;

    // 1. Fixed-Cut Oracle: N = 19, k = 5 across {Equal, Unequal} x {NoRev, AllowRev} x {fwd, inv} x {ST, TS}
    //    (16 conditions x 3,840 signed permutations x 676 keys = up to 2,595,840 states/cond!)
    let ct19: [u8; 19] = [14, 3, 21, 8, 19, 0, 24, 11, 5, 17, 2, 13, 22, 9, 4, 18, 7, 25, 10];
    let mut crib19 = [255u8; 19];
    // Two disjoint crib blocks on N=19: [3..=6] (len 4) and [12..=15] (len 4) -> 8 cribs total
    for &(u, pv) in &[(3, 4), (4, 0), (5, 18), (6, 19), (12, 1), (13, 4), (14, 17), (15, 11)] {
        crib19[u] = pv;
    }
    let blocks19 = [(3usize, 6usize), (12usize, 15usize)];
    let p = 2usize;

    let cut_sets: [Vec<usize>; 2] = [
        equal_cuts(19, 5),            // [0, 4, 8, 12, 16, 19]
        vec![0, 3, 8, 11, 15, 19],    // unequal lengths [3, 5, 3, 4, 4]
    ];

    for cuts in &cut_sets {
        let plan = FixedCutPlan::build(cuts, &crib19);
        for &allow_rev in &[false, true] {
            // Precompute all 5! * (1 or 32) strip fwd_maps by direct brute force
            let mut perm = [0usize, 1, 2, 3, 4];
            let mut all_fmaps: Vec<[usize; 19]> = Vec::new();
            let rev_lim = if allow_rev { 32usize } else { 1usize };

            fn next_p5(a: &mut [usize; 5]) -> bool {
                let mut i = 3usize;
                while a[i] >= a[i + 1] {
                    if i == 0 { return false; }
                    i -= 1;
                }
                let mut j = 4usize;
                while a[j] <= a[i] { j -= 1; }
                a.swap(i, j);
                a[(i + 1)..].reverse();
                true
            }

            loop {
                for rmask in 0..rev_lim {
                    let mut rv = [false; 5];
                    for s in 0..5 { rv[s] = ((rmask >> s) & 1) != 0; }
                    let mut fm = [0usize; 19];
                    build_strip_fwd_map(cuts, &perm, &rv, &mut fm);
                    all_fmaps.push(fm);
                }
                if !next_p5(&mut perm) { break; }
            }

            for &invert in &[false, true] {
                for &st_order in &[true, false] {
                    let mut bf_keys: HashSet<[u8; 2]> = HashSet::new();
                    for fm in &all_fmaps {
                        let mut ks = [255u8; 2];
                        let mut ok = true;
                        if !invert {
                            for u in 0..19 {
                                let pv = crib19[u];
                                if pv != 255 {
                                    let z = fm[u];
                                    let sl = if st_order { u % p } else { z % p };
                                    let kv = REQ_LUT[0][pv as usize][ct19[z] as usize];
                                    if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                                    ks[sl] = kv;
                                }
                            }
                        } else {
                            for z in 0..19 {
                                let u = fm[z];
                                let pv = crib19[u];
                                if pv != 255 {
                                    let sl = if st_order { u % p } else { z % p };
                                    let kv = REQ_LUT[0][pv as usize][ct19[z] as usize];
                                    if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                                    ks[sl] = kv;
                                }
                            }
                        }
                        if ok {
                            for v0 in if ks[0] == 255 { 0..=25 } else { ks[0]..=ks[0] } {
                                for v1 in if ks[1] == 255 { 0..=25 } else { ks[1]..=ks[1] } {
                                    bf_keys.insert([v0, v1]);
                                }
                            }
                        }
                    }

                    let mut hits = Vec::new();
                    if !invert {
                        plan.solve_fwd(allow_rev, st_order, 0, p, &ct19, &mut hits);
                    } else {
                        plan.solve_inv(&blocks19, allow_rev, st_order, 0, p, &ct19, &crib19, &mut hits);
                    }
                    let mut fast_keys: HashSet<[u8; 2]> = HashSet::new();
                    for &(ka, ref ord, ref rv, _) in &hits {
                        // Verify returned witness `(ord, rv)` actually satisfies all cribs!
                        let mut fm = [0usize; 19];
                        build_strip_fwd_map(cuts, ord, rv, &mut fm);
                        for v0 in if ka[0] == 255 { 0..=25 } else { ka[0]..=ka[0] } {
                            for v1 in if ka[1] == 255 { 0..=25 } else { ka[1]..=ka[1] } {
                                let k2 = [v0, v1];
                                for x in 0..19 {
                                    let (u, z) = if !invert { (x, fm[x]) } else { (fm[x], x) };
                                    if crib19[u] != 255 {
                                        let sl = if st_order { u % p } else { z % p };
                                        assert_eq!(REQ_LUT[0][crib19[u] as usize][ct19[z] as usize], k2[sl]);
                                    }
                                }
                                fast_keys.insert(k2);
                            }
                        }
                    }
                    assert_eq!(fast_keys, bf_keys, "FixedCutPlan oracle mismatch!");
                    verified += 1;
                }
            }
        }
    }

    // 2. Arbitrary Variable-Cut Duality & SmallKCompiledCut Oracle on N = 14, k = 3, min_len = 3
    //    (all C(7, 2) = 21 cut tuples x 2^3 * 3! = 48 signed orders = 1,008 transpositions)
    let var_cuts14 = enumerate_variable_cuts(14, 3, 3);
    assert_eq!(var_cuts14.len(), 21);
    for &allow_rev in &[false, true] {
        let mut fwd_bijections: HashSet<[usize; 14]> = HashSet::new();
        let mut inv_bijections: HashSet<[usize; 14]> = HashSet::new();
        let rev_lim = if allow_rev { 8usize } else { 1usize };
        let perms3 = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        for cuts in &var_cuts14 {
            for perm in &perms3 {
                for rmask in 0..rev_lim {
                    let rv = [(rmask & 1) != 0, ((rmask >> 1) & 1) != 0, ((rmask >> 2) & 1) != 0];
                    let mut fm = [0usize; 14];
                    build_strip_fwd_map(cuts, perm, &rv, &mut fm);
                    let mut im = [0usize; 14];
                    for x in 0..14 { im[fm[x]] = x; }
                    fwd_bijections.insert(fm);
                    inv_bijections.insert(im);
                }
            }
        }
        // Mathematical duality check: T_{k, min}^(-1) == T_{k, min}!
        assert_eq!(fwd_bijections, inv_bijections, "Variable-cut fwd/inv bijection duality failed!");
    }

    // Also verify SmallKCompiledCut against brute force on N = 14, k = 3, min_len = 3 for p = 1..=3!
    let ct14: [u8; 14] = [8, 21, 4, 17, 11, 25, 2, 19, 6, 14, 0, 23, 9, 15];
    let u_cribs14 = vec![(2usize, 0usize), (3, 1), (4, 2), (9, 3), (10, 4), (11, 5)];
    let cvals14: [u8; 6] = [4, 0, 18, 1, 4, 17];
    for &st_order in &[true, false] {
        let mut bf_fwd_p: [HashSet<Vec<u8>>; 4] = Default::default();
        let mut bf_rev_p: [HashSet<Vec<u8>>; 4] = Default::default();
        let perms3 = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        for cuts in &var_cuts14 {
            for perm in &perms3 {
                for rmask in 0..8usize {
                    let rv = [(rmask & 1) != 0, ((rmask >> 1) & 1) != 0, ((rmask >> 2) & 1) != 0];
                    let mut fm = [0usize; 14];
                    build_strip_fwd_map(cuts, perm, &rv, &mut fm);
                    for p_t in 1..=3usize {
                        let mut ks = vec![255u8; p_t];
                        let mut ok = true;
                        for &(u, ci) in &u_cribs14 {
                            let z = fm[u];
                            let sl = if st_order { u % p_t } else { z % p_t };
                            let kv = REQ_LUT[0][cvals14[ci] as usize][ct14[z] as usize];
                            if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                            ks[sl] = kv;
                        }
                        if ok {
                            bf_rev_p[p_t].insert(ks.clone());
                            if rmask == 0 {
                                bf_fwd_p[p_t].insert(ks);
                            }
                        }
                    }
                }
            }
        }

        let mut fast_fwd_p: [HashSet<Vec<u8>>; 4] = Default::default();
        let mut fast_rev_p: [HashSet<Vec<u8>>; 4] = Default::default();
        for cuts in &var_cuts14 {
            let cc = compile_small_k_cut(cuts, &u_cribs14);
            eval_small_k_compiled_cut(&cc, st_order, 0, 3, 3, &ct14, &cvals14, &mut |is_rev, p_t, ksl, _, _, _| {
                if is_rev {
                    fast_rev_p[p_t].insert(ksl.to_vec());
                } else {
                    fast_fwd_p[p_t].insert(ksl.to_vec());
                }
            });
        }
        for p_t in 1..=3 {
            assert_eq!(fast_fwd_p[p_t], bf_fwd_p[p_t], "SmallKCompiledCut NoRev oracle mismatch!");
            assert_eq!(fast_rev_p[p_t], bf_rev_p[p_t], "SmallKCompiledCut AllowRev oracle mismatch!");
        }
        verified += 1;
    }

    verified
}

// ============================================================================
// Multi-Job Execution Across Parts A1, A2, B1, and B2
// ============================================================================

struct JobCtx {
    id: String,
    do_holdout: bool,
    ct_aidx: [[u8; N]; 2],
    crib_aidx: [[u8; N]; 2],
    crib24_vals: [[u8; 24]; 2],
    bc_only_aidx: [[u8; N]; 2],
}

struct JobAcc {
    a1_eq_fwd_by_p: [u64; 15], // p = 1..14 across k = 4..16
    a1_hold_sat: u64,
    a1_hold_best: Option<HitRecord>,
    a2_eq_rev_by_p: [u64; 13], // p = 1..12 across k = 4..14
    part_a_top: Vec<HitRecord>,
    b1_var4_fwd_by_p: [u64; 13], // p = 1..12
    b1_var4_rev_by_p: [u64; 11], // p = 1..10
    b1_var5_fwd_by_p: [u64; 11], // p = 1..10
    b1_var5_rev_by_p: [u64; 9],  // p = 1..8
    b2_phys_fwd_by_p: [u64; 15], // p = 1..14
    b2_phys_rev_by_p: [u64; 13], // p = 1..12
    part_b_top: Vec<HitRecord>,
}

impl JobAcc {
    fn new() -> Self {
        Self {
            a1_eq_fwd_by_p: [0; 15],
            a1_hold_sat: 0,
            a1_hold_best: None,
            a2_eq_rev_by_p: [0; 13],
            part_a_top: Vec::new(),
            b1_var4_fwd_by_p: [0; 13],
            b1_var4_rev_by_p: [0; 11],
            b1_var5_fwd_by_p: [0; 11],
            b1_var5_rev_by_p: [0; 9],
            b2_phys_fwd_by_p: [0; 15],
            b2_phys_rev_by_p: [0; 13],
            part_b_top: Vec::new(),
        }
    }
}

fn run_all_jobs(
    jobs: &[JobCtx],
    phys_catalog: &[(String, Vec<usize>)],
    alphas: &[AlphaMap; 2],
    lm: &BigramLm,
    n_threads: usize,
) -> Vec<JobAcc> {
    let n_jobs = jobs.len();
    let accs: Vec<Mutex<JobAcc>> = (0..n_jobs).map(|_| Mutex::new(JobAcc::new())).collect();

    let crib_blocks_24 = [(ENE_START, ENE_START + ENE_LEN - 1), (BC_START, BC_START + BC_LEN - 1)];
    let crib_blocks_bc = [(BC_START, BC_START + BC_LEN - 1)];

    // ========================================================================
    // STEP 1: PART A (EqualFwd k=4..16 p=1..14 + BC Holdout p=2..5, EqualRev k=4..14 p=1..12)
    //         AND PART B2 (24 Physical Sculpture/Grid Cut Partitions, VarFwd p=1..14 & VarRev p=1..12)
    // ========================================================================
    let t_fixed = Instant::now();

    // Build all fixed-cut specs: (is_equal, name, cuts, max_p_fwd, max_p_rev, do_hold)
    let mut fixed_specs: Vec<(bool, String, Vec<usize>, usize, usize, bool)> = Vec::new();
    for k in 4..=16usize {
        let max_pr = if k <= 14 { 12 } else { 0 };
        fixed_specs.push((true, format!("equal_k{}", k), equal_cuts(N, k), 14, max_pr, true));
    }
    for (pname, pcuts) in phys_catalog {
        fixed_specs.push((false, pname.clone(), pcuts.clone(), 14, 12, false));
    }

    // Build task list over (spec_idx, job_idx)
    let mut fixed_tasks = Vec::new();
    for s_idx in 0..fixed_specs.len() {
        for j_idx in 0..n_jobs {
            fixed_tasks.push((s_idx, j_idx));
        }
    }

    let next_ft = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_ft;
            let specs_ref = &fixed_specs;
            let tasks_ref = &fixed_tasks;
            let accs_ref = &accs;

            s.spawn(move || {
                let mut hits = Vec::new();
                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= tasks_ref.len() { break; }
                    let (s_idx, j_idx) = tasks_ref[tid];
                    let (is_eq, ref cname, ref cuts, max_pf, max_pr, spec_hold) = specs_ref[s_idx];
                    let k = cuts.len() - 1;
                    let jc = &jobs[j_idx];

                    let mut loc_a1 = [0u64; 15];
                    let mut loc_a1_hsat = 0u64;
                    let mut loc_a1_hbest: Option<HitRecord> = None;
                    let mut loc_a2 = [0u64; 13];
                    let mut loc_b2_f = [0u64; 15];
                    let mut loc_b2_r = [0u64; 13];
                    let mut loc_top_a: Vec<HitRecord> = Vec::new();
                    let mut loc_top_b: Vec<HitRecord> = Vec::new();

                    for ai in 0..2 {
                        let plan24 = FixedCutPlan::build(cuts, &jc.crib_aidx[ai]);
                        let plan_bc = if spec_hold && jc.do_holdout {
                            Some(FixedCutPlan::build(cuts, &jc.bc_only_aidx[ai]))
                        } else {
                            None
                        };
                        let ct_i = &jc.ct_aidx[ai];
                        let alpha = &alphas[ai];

                        for &invert in &[false, true] {
                            let dtag = if !invert { "fwd" } else { "inv" };
                            for &st_order in &[true, false] {
                                let otag = if st_order { "Sub->Strips" } else { "Strips->Sub" };
                                for mode in 0..2u8 {
                                    let mtag = if mode == 0 { "Vig" } else { "Beau" };

                                    // 1. NoRev (EqualFwd / PhysFwd) p = 1..=max_pf
                                    for p in 1..=max_pf {
                                        hits.clear();
                                        if !invert {
                                            plan24.solve_fwd(false, st_order, mode, p, ct_i, &mut hits);
                                        } else {
                                            plan24.solve_inv(&crib_blocks_24, false, st_order, mode, p, ct_i, &jc.crib_aidx[ai], &mut hits);
                                        }
                                        let n_h = hits.len() as u64;
                                        if is_eq { loc_a1[p] += n_h; } else { loc_b2_f[p] += n_h; }
                                        for (hi, &(ref ka, ref ord, ref rv, fmask)) in hits.iter().enumerate() {
                                            if hi >= 16 { break; }
                                            let (p_ord, p_rev, p_key, p_pt, p_ll) = polish_strip_witness_97(
                                                cuts, ord, rv, fmask, false, invert, st_order, ct_i, alpha, mode, p, &ka[0..p], lm,
                                            );
                                            let rec = HitRecord {
                                                part: if is_eq { "PartA1_EqualFwd" } else { "PartB2_PhysFwd" },
                                                desc: format!("{}/NoRev/{}/{}/{}/{}/p={}", cname, dtag, alpha.name, mtag, otag, p),
                                                k,
                                                p,
                                                unk_ll: p_ll,
                                                unk_ioc: unknown_ioc(&p_pt),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                cuts: cuts.clone(),
                                                order: p_ord,
                                                rev: p_rev,
                                                key: p_key,
                                                pt: p_pt,
                                            };
                                            if is_eq {
                                                push_top(&mut loc_top_a, rec, 8);
                                            } else {
                                                push_top(&mut loc_top_b, rec, 8);
                                            }
                                        }
                                    }

                                    // 2. AllowRev (EqualRev / PhysRev) p = 1..=max_pr
                                    for p in 1..=max_pr {
                                        hits.clear();
                                        if !invert {
                                            plan24.solve_fwd(true, st_order, mode, p, ct_i, &mut hits);
                                        } else {
                                            plan24.solve_inv(&crib_blocks_24, true, st_order, mode, p, ct_i, &jc.crib_aidx[ai], &mut hits);
                                        }
                                        let n_h = hits.len() as u64;
                                        if is_eq { loc_a2[p] += n_h; } else { loc_b2_r[p] += n_h; }
                                        for (hi, &(ref ka, ref ord, ref rv, fmask)) in hits.iter().enumerate() {
                                            if hi >= 16 { break; }
                                            let (p_ord, p_rev, p_key, p_pt, p_ll) = polish_strip_witness_97(
                                                cuts, ord, rv, fmask, true, invert, st_order, ct_i, alpha, mode, p, &ka[0..p], lm,
                                            );
                                            let rec = HitRecord {
                                                part: if is_eq { "PartA2_EqualRev" } else { "PartB2_PhysRev" },
                                                desc: format!("{}/AllowRev/{}/{}/{}/{}/p={}", cname, dtag, alpha.name, mtag, otag, p),
                                                k,
                                                p,
                                                unk_ll: p_ll,
                                                unk_ioc: unknown_ioc(&p_pt),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                cuts: cuts.clone(),
                                                order: p_ord,
                                                rev: p_rev,
                                                key: p_key,
                                                pt: p_pt,
                                            };
                                            if is_eq {
                                                push_top(&mut loc_top_a, rec, 8);
                                            } else {
                                                push_top(&mut loc_top_b, rec, 8);
                                            }
                                        }
                                    }

                                    // 3. Blind Holdout on Part A1 EqualFwd (BC-only 11 cribs, p = 2..5 -> score ENE)
                                    if let Some(ref p_bc) = plan_bc {
                                        for p in 2..=5usize {
                                            hits.clear();
                                            if !invert {
                                                p_bc.solve_fwd(false, st_order, mode, p, ct_i, &mut hits);
                                            } else {
                                                p_bc.solve_inv(&crib_blocks_bc, false, st_order, mode, p, ct_i, &jc.bc_only_aidx[ai], &mut hits);
                                            }
                                            loc_a1_hsat += hits.len() as u64;
                                            for &(ref ka, ref ord, ref rv, fmask) in &hits {
                                                let (p_ord, p_rev, p_key, p_pt, p_ll) = polish_strip_witness_97(
                                                    cuts, ord, rv, fmask, false, invert, st_order, ct_i, alpha, mode, p, &ka[0..p], lm,
                                                );
                                                let mut eh = 0usize;
                                                for q in 0..ENE_LEN {
                                                    if p_pt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                                                }
                                                let cand = HitRecord {
                                                    part: "PartA1_Holdout_BC_to_ENE",
                                                    desc: format!("{}/NoRev/{}/{}/{}/{}/p={}", cname, dtag, alpha.name, mtag, otag, p),
                                                    k,
                                                    p,
                                                    unk_ll: p_ll,
                                                    unk_ioc: unknown_ioc(&p_pt),
                                                    ene_hits: eh,
                                                    bc_hits: 11,
                                                    cuts: cuts.clone(),
                                                    order: p_ord,
                                                    rev: p_rev,
                                                    key: p_key,
                                                    pt: p_pt,
                                                };
                                                if loc_a1_hbest.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                    loc_a1_hbest = Some(cand);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut g = accs_ref[j_idx].lock().unwrap();
                    for p in 1..=14 {
                        g.a1_eq_fwd_by_p[p] += loc_a1[p];
                        g.b2_phys_fwd_by_p[p] += loc_b2_f[p];
                    }
                    g.a1_hold_sat += loc_a1_hsat;
                    if let Some(c) = loc_a1_hbest {
                        if g.a1_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                            g.a1_hold_best = Some(c);
                        }
                    }
                    for p in 1..=12 {
                        g.a2_eq_rev_by_p[p] += loc_a2[p];
                        g.b2_phys_rev_by_p[p] += loc_b2_r[p];
                    }
                    for h in loc_top_a { push_top(&mut g.part_a_top, h, 8); }
                    for h in loc_top_b { push_top(&mut g.part_b_top, h, 8); }
                }
            });
        }
    });
    println!(
        "  [Rust] Part A (EqualFwd k=4..16 up to 16!, EqualRev k=4..14 up to 2^14*14!) & Part B2 (24 physical cuts) done in {:.2}s",
        t_fixed.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 2: PART B1 — Arbitrary Variable-Length Cuts:
    //   - k = 4, min_len >= 2 (all C(92,3) = 125,580 cuts x 384 = 48.22M transpositions,
    //     VarFwd p = 1..12 & VarRev p = 1..10, covering both fwd & inv!)
    //   - k = 5, min_len >= 6 (all C(72,4) = 1,028,790 cuts x 3,840 = 3.951B transpositions,
    //     VarFwd p = 1..10 & VarRev p = 1..8, covering both fwd & inv!)
    // ========================================================================
    let mut u_cribs24: Vec<(usize, usize)> = Vec::with_capacity(24);
    for q in 0..ENE_LEN { u_cribs24.push((ENE_START + q, q)); }
    for q in 0..BC_LEN { u_cribs24.push((BC_START + q, ENE_LEN + q)); }

    for &(k_var, min_l, max_pf, max_pr, label_tag) in &[
        (4usize, 2usize, 12usize, 10usize, "var4_min2"),
        (5usize, 6usize, 10usize, 8usize, "var5_min6"),
    ] {
        let t_vk = Instant::now();
        let all_cuts = enumerate_variable_cuts(N, k_var, min_l);
        let total_cuts = all_cuts.len();
        let next_vc = AtomicUsize::new(0);

        thread::scope(|s| {
            for _ in 0..n_threads {
                let next_ref = &next_vc;
                let cuts_ref = &all_cuts;
                let u24_ref = &u_cribs24;
                let accs_ref = &accs;

                s.spawn(move || {
                    let mut loc_vf = vec![[0u64; 13]; n_jobs];
                    let mut loc_vr = vec![[0u64; 11]; n_jobs];
                    let mut loc_top: Vec<Vec<HitRecord>> = vec![Vec::new(); n_jobs];

                    loop {
                        let st = next_ref.fetch_add(256, AtomicOrdering::Relaxed);
                        if st >= total_cuts { break; }
                        let en = (st + 256).min(total_cuts);

                        for c_idx in st..en {
                            let cuts = &cuts_ref[c_idx];
                            // Compile cut schedule ONCE and reuse across all 23 jobs x 8 settings!
                            let cc = compile_small_k_cut(cuts, u24_ref);

                            for j_idx in 0..n_jobs {
                                let jc = &jobs[j_idx];
                                for ai in 0..2 {
                                    let ct_i = &jc.ct_aidx[ai];
                                    let cvals = &jc.crib24_vals[ai];
                                    let alpha = &alphas[ai];
                                    for &st_order in &[true, false] {
                                        let otag = if st_order { "Sub->Strips" } else { "Strips->Sub" };
                                        for mode in 0..2u8 {
                                            let mtag = if mode == 0 { "Vig" } else { "Beau" };

                                            eval_small_k_compiled_cut(
                                                &cc, st_order, mode, max_pf, max_pr, ct_i, cvals,
                                                &mut |is_rev, p, ksl, ord_sl, rev_sl, fmask| {
                                                    let cnt_now = if !is_rev {
                                                        loc_vf[j_idx][p] += 1;
                                                        loc_vf[j_idx][p]
                                                    } else {
                                                        loc_vr[j_idx][p] += 1;
                                                        loc_vr[j_idx][p]
                                                    };
                                                    if cnt_now <= 24 {
                                                        let (p_ord, p_rev, p_key, p_pt, p_ll) = polish_strip_witness_97(
                                                            cuts, ord_sl, rev_sl, fmask, is_rev, false,
                                                            st_order, ct_i, alpha, mode, p, ksl, lm,
                                                        );
                                                        let rmode = if is_rev { "AllowRev" } else { "NoRev" };
                                                        let pname = if k_var == 4 {
                                                            if is_rev { "PartB1_Var4Rev" } else { "PartB1_Var4Fwd" }
                                                        } else if is_rev {
                                                            "PartB1_Var5Rev"
                                                        } else {
                                                            "PartB1_Var5Fwd"
                                                        };
                                                        push_top(&mut loc_top[j_idx], HitRecord {
                                                            part: pname,
                                                            desc: format!("{}/{}/fwd/{}/{}/{}/p={}", label_tag, rmode, alpha.name, mtag, otag, p),
                                                            k: k_var,
                                                            p,
                                                            unk_ll: p_ll,
                                                            unk_ioc: unknown_ioc(&p_pt),
                                                            ene_hits: 13,
                                                            bc_hits: 11,
                                                            cuts: cuts.clone(),
                                                            order: p_ord,
                                                            rev: p_rev,
                                                            key: p_key,
                                                            pt: p_pt,
                                                        }, 8);
                                                    }
                                                },
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for j_idx in 0..n_jobs {
                        let mut g = accs_ref[j_idx].lock().unwrap();
                        if k_var == 4 {
                            for p in 1..=12 { g.b1_var4_fwd_by_p[p] += loc_vf[j_idx][p]; }
                            for p in 1..=10 { g.b1_var4_rev_by_p[p] += loc_vr[j_idx][p]; }
                        } else {
                            for p in 1..=10 { g.b1_var5_fwd_by_p[p] += loc_vf[j_idx][p]; }
                            for p in 1..=8 { g.b1_var5_rev_by_p[p] += loc_vr[j_idx][p]; }
                        }
                        for h in loc_top[j_idx].drain(..) {
                            push_top(&mut g.part_b_top, h, 8);
                        }
                    }
                });
            }
        });
        println!(
            "  [Rust] Part B1 ({} k={}, min_len={}, {} cuts across {} jobs) done in {:.2}s",
            label_tag, k_var, min_l, total_cuts, n_jobs, t_vk.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }

    accs.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

fn fmt_u64_slice(s: &[u64]) -> String {
    let v: Vec<String> = s.iter().map(|x| x.to_string()).collect();
    format!("[{}]", v.join(","))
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
    let mut phys_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--phys-cuts" => { phys_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t_ora = Instant::now();
    let ora_cnt = run_mini_strip_oracles();
    println!(
        "  [Rust] Miniature N=19 k=5 Fixed-Cut (16 conds x 2.60M states) + N=14 k=3 Variable-Cut Duality & CSP oracles PASS ({}/{} in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let alphas = [
        AlphaMap::new("STD", STD_ALPHA),
        AlphaMap::new("KRYPTOS", KRY_ALPHA),
    ];
    let lm = BigramLm::load(&lm_path);

    let mut phys_catalog: Vec<(String, Vec<usize>)> = Vec::new();
    for line in BufReader::new(File::open(&phys_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 2);
        let nm = parts[0].to_string();
        let cuts: Vec<usize> = parts[1].split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(*cuts.first().unwrap(), 0);
        assert_eq!(*cuts.last().unwrap(), N);
        phys_catalog.push((nm, cuts));
    }

    let mut jobs = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 3);
        let id = parts[0].to_string();
        let ct_s = parts[1];
        assert_eq!(ct_s.len(), N);
        let mut ct = [0u8; N];
        for (idx, b) in ct_s.bytes().enumerate() { ct[idx] = b - b'A'; }
        let do_hold = parts[2] == "1";

        let mut ct_aidx = [[0u8; N]; 2];
        let mut crib_aidx = [[255u8; N]; 2];
        let mut crib24_vals = [[0u8; 24]; 2];
        let mut bc_only_aidx = [[255u8; N]; 2];

        for ai in 0..2 {
            for z in 0..N { ct_aidx[ai][z] = alphas[ai].to_idx[ct[z] as usize]; }
            for q in 0..ENE_LEN {
                let pv = alphas[ai].to_idx[ENE_PT[q] as usize];
                crib_aidx[ai][ENE_START + q] = pv;
                crib24_vals[ai][q] = pv;
            }
            for q in 0..BC_LEN {
                let pv = alphas[ai].to_idx[BC_PT[q] as usize];
                crib_aidx[ai][BC_START + q] = pv;
                bc_only_aidx[ai][BC_START + q] = pv;
                crib24_vals[ai][ENE_LEN + q] = pv;
            }
        }
        jobs.push(JobCtx { id, do_holdout: do_hold, ct_aidx, crib_aidx, crib24_vals, bc_only_aidx });
    }

    let t_all = Instant::now();
    let results = run_all_jobs(&jobs, &phys_catalog, &alphas, &lm, n_threads);
    for (j_idx, acc) in results.iter().enumerate() {
        let a1: u64 = acc.a1_eq_fwd_by_p[1..=14].iter().sum();
        let a2: u64 = acc.a2_eq_rev_by_p[1..=12].iter().sum();
        let b1_4: u64 = acc.b1_var4_fwd_by_p[1..=12].iter().sum::<u64>() + acc.b1_var4_rev_by_p[1..=10].iter().sum::<u64>();
        let b1_5: u64 = acc.b1_var5_fwd_by_p[1..=10].iter().sum::<u64>() + acc.b1_var5_rev_by_p[1..=8].iter().sum::<u64>();
        let b2: u64 = acc.b2_phys_fwd_by_p[1..=14].iter().sum::<u64>() + acc.b2_phys_rev_by_p[1..=12].iter().sum::<u64>();
        println!(
            "  [Rust] [{:02}/{}] {:28} | A1_EqFwd={} (hold={}) A2_EqRev={} | B1_Var4={} B1_Var5={} B2_Phys={}",
            j_idx + 1, jobs.len(), jobs[j_idx].id,
            a1, acc.a1_hold_sat, a2, b1_4, b1_5, b2
        );
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_phys_cuts\": {},", phys_catalog.len()).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, acc) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"a1_eq_fwd_by_p\":{},\"a1_hold_sat\":{},\"a1_hold_best\":{},\"a2_eq_rev_by_p\":{},\"part_a_top\":{},\"b1_var4_fwd_by_p\":{},\"b1_var4_rev_by_p\":{},\"b1_var5_fwd_by_p\":{},\"b1_var5_rev_by_p\":{},\"b2_phys_fwd_by_p\":{},\"b2_phys_rev_by_p\":{},\"part_b_top\":{}}}{}",
            jobs[i].id,
            fmt_u64_slice(&acc.a1_eq_fwd_by_p[1..=14]),
            acc.a1_hold_sat,
            fmt_opt_hit(&acc.a1_hold_best),
            fmt_u64_slice(&acc.a2_eq_rev_by_p[1..=12]),
            fmt_hit_vec(&acc.part_a_top),
            fmt_u64_slice(&acc.b1_var4_fwd_by_p[1..=12]),
            fmt_u64_slice(&acc.b1_var4_rev_by_p[1..=10]),
            fmt_u64_slice(&acc.b1_var5_fwd_by_p[1..=10]),
            fmt_u64_slice(&acc.b1_var5_rev_by_p[1..=8]),
            fmt_u64_slice(&acc.b2_phys_fwd_by_p[1..=14]),
            fmt_u64_slice(&acc.b2_phys_rev_by_p[1..=12]),
            fmt_hit_vec(&acc.part_b_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
