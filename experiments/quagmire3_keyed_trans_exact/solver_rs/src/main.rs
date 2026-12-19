//! Exact solver for Keyword-Mixed Quagmire III x Transposition:
//!   Part A: All 132,989 dictionary keyword-mixed alphabets x 20,860 transposition bank x p=2..12
//!           (64-alphabet bit-sliced F_2 parity filter + exact mod-26 verification).
//!   Part B: All 79 sculpture/documented keyword-mixed alphabets x wide single columnar w=8..14
//!           all w! column orders x p=2..12 (length-profile + MRV crib-ordered exact CSP DFS).
//!   Both parts evaluate:
//!     1) Short-period holdout prediction (p = 2..4): select using ONLY ENE (13 chars),
//!        score blindly on BC (11 chars) without touching BC during selection or tie-breaking.
//!     2) Full two-crib consistency (p = 2..12): exact 24/24 consistency across all 26^p keys.
//!
//! Verified at runtime against brute-force oracles (0 discrepancies) before touching K4.

use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const NONE: u8 = 255;
const FACT: [u64; 16] = [
    1,
    1,
    2,
    6,
    24,
    120,
    720,
    5_040,
    40_320,
    362_880,
    3_628_800,
    39_916_800,
    479_001_600,
    6_227_020_800,
    87_178_291_200,
    1_307_674_368_000,
];

#[derive(Clone, Copy)]
struct EqPair {
    c0: u8,
    p0: u8,
    ct: u8,
    pt: u8,
}

#[derive(Clone)]
struct WitnessA {
    alpha_idx: usize,
    trans_idx: usize,
    p: usize,
    beau: bool,
    trans_sub: bool,
    bc_matches: usize,
    key: Vec<u8>,
}

#[derive(Clone)]
struct WitnessB {
    alpha_idx: usize,
    w: usize,
    p: usize,
    beau: bool,
    trans_sub: bool,
    inv: bool,
    bc_matches: usize,
    mult: u64,
    col_order: Vec<u8>,
    key: Vec<u8>,
}

struct PartAResult {
    elapsed_sec: f64,
    holdout_ene_survivors: u64,
    holdout_first_rep_bc_matches: i32,
    holdout_max_bc_matches: usize,
    holdout_bc11_exact: u64,
    holdout_top_witnesses: Vec<WitnessA>,
    full24_survivors_by_p: [u64; 13],
    full24_total_survivors: u64,
    full24_witnesses: Vec<WitnessA>,
}

struct PartBResult {
    elapsed_sec: f64,
    total_nodes_holdout: u64,
    total_nodes_full24: u64,
    capped_jobs: u64,
    holdout_ene_survivors: u64,
    holdout_first_rep_bc_matches: i32,
    holdout_max_bc_matches: usize,
    holdout_bc11_exact: u64,
    holdout_top_witnesses: Vec<WitnessB>,
    full24_survivors_by_p: [u64; 13],
    full24_total_survivors: u64,
    full24_witnesses: Vec<WitnessB>,
}

#[inline]
fn build_eqs_and_bijection_mask(
    ct: &[u8],
    cribs: &[(usize, u8)],
    inv_perm: &[u8],
    p: usize,
    trans_sub: bool,
    out_eqs: &mut [EqPair; 24],
) -> (usize, bool, bool) {
    let mut first_c = [NONE; 16];
    let mut first_p = [NONE; 16];
    let mut n_eq = 0usize;
    let mut vig_possible = true;
    let mut beau_possible = true;

    for &(ipt, pt_ch) in cribs {
        let ict = inv_perm[ipt] as usize;
        let ct_ch = ct[ict];
        let r = if trans_sub { ict % p } else { ipt % p };
        if first_c[r] == NONE {
            first_c[r] = ct_ch;
            first_p[r] = pt_ch;
        } else {
            let c0 = first_c[r];
            let p0 = first_p[r];
            if ct_ch == c0 && pt_ch == p0 {
                continue;
            }
            if (ct_ch == c0) != (pt_ch == p0) {
                return (0, false, false);
            }
            if (ct_ch == pt_ch) != (c0 == p0) {
                vig_possible = false;
            }
            if (ct_ch == p0) != (pt_ch == c0) {
                beau_possible = false;
            }
            if !vig_possible && !beau_possible {
                return (0, false, false);
            }
            out_eqs[n_eq] = EqPair {
                c0,
                p0,
                ct: ct_ch,
                pt: pt_ch,
            };
            n_eq += 1;
        }
    }
    (n_eq, vig_possible, beau_possible)
}

#[inline]
fn verify_and_extract_key(
    ct: &[u8],
    cribs: &[(usize, u8)],
    inv_perm: &[u8],
    imap: &[u8; 26],
    p: usize,
    beau: bool,
    trans_sub: bool,
) -> Option<[u8; 16]> {
    let mut key = [NONE; 16];
    for &(ipt, pt_ch) in cribs {
        let ict = inv_perm[ipt] as usize;
        let ci = imap[ct[ict] as usize];
        let pi = imap[pt_ch as usize];
        let kv = if beau {
            (ci + pi) % 26
        } else {
            (ci + 26 - pi) % 26
        };
        let r = if trans_sub { ict % p } else { ipt % p };
        if key[r] == NONE {
            key[r] = kv;
        } else if key[r] != kv {
            return None;
        }
    }
    Some(key)
}

#[inline]
fn score_bc_holdout(
    ct: &[u8],
    bc_cribs: &[(usize, u8)],
    inv_perm: &[u8],
    imap: &[u8; 26],
    alpha_chars: &[u8; 26],
    key: &[u8; 16],
    p: usize,
    beau: bool,
    trans_sub: bool,
) -> usize {
    let mut matches = 0usize;
    for &(ipt, expected_pt) in bc_cribs {
        let ict = inv_perm[ipt] as usize;
        let r = if trans_sub { ict % p } else { ipt % p };
        let kv = key[r];
        if kv == NONE {
            continue;
        }
        let ci = imap[ct[ict] as usize];
        let pi = if beau {
            (kv + 26 - ci) % 26
        } else {
            (ci + 26 - kv) % 26
        };
        if alpha_chars[pi as usize] == expected_pt {
            matches += 1;
        }
    }
    matches
}

fn build_parity_chunks(inv_maps: &[[u8; 26]]) -> Vec<[u64; 26]> {
    let m = inv_maps.len();
    let n_chunks = (m + 63) / 64;
    let mut chunks = vec![[0u64; 26]; n_chunks];
    for (idx, imap) in inv_maps.iter().enumerate() {
        let c = idx / 64;
        let b = idx % 64;
        let bit = 1u64 << b;
        for ch in 0..26 {
            if (imap[ch] & 1) != 0 {
                chunks[c][ch] |= bit;
            }
        }
    }
    chunks
}

fn run_part_a(
    ct: &[u8],
    ene_cribs: &[(usize, u8)],
    bc_cribs: &[(usize, u8)],
    all_cribs: &[(usize, u8)],
    inv_maps: &[[u8; 26]],
    alpha_chars: &[[u8; 26]],
    parity_chunks: &[[u64; 26]],
    inv_perms: &[[u8; 97]],
    threads: usize,
    max_store: usize,
) -> PartAResult {
    let t0 = Instant::now();
    let m_cat = inv_maps.len();
    let n_chunks = parity_chunks.len();
    let last_mask = if m_cat % 64 == 0 {
        u64::MAX
    } else {
        (1u64 << (m_cat % 64)) - 1
    };

    let next_ti = AtomicUsize::new(0);
    struct ThreadOutA {
        holdout_cnt: u64,
        holdout_max_bc: usize,
        holdout_bc11: u64,
        holdout_first: Option<(usize, usize, usize, u8, u8, usize)>,
        holdout_wits: Vec<WitnessA>,
        full24_by_p: [u64; 13],
        full24_wits: Vec<WitnessA>,
    }

    let outs: Vec<ThreadOutA> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let next_ref = &next_ti;
            handles.push(s.spawn(move || {
                let mut out = ThreadOutA {
                    holdout_cnt: 0,
                    holdout_max_bc: 0,
                    holdout_bc11: 0,
                    holdout_first: None,
                    holdout_wits: Vec::new(),
                    full24_by_p: [0u64; 13],
                    full24_wits: Vec::new(),
                };
                let mut eqs = [EqPair { c0: 0, p0: 0, ct: 0, pt: 0 }; 24];

                loop {
                    let ti = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ti >= inv_perms.len() {
                        break;
                    }
                    let inv_p = &inv_perms[ti];

                    for trans_sub in [false, true] {
                        let ord_u8 = if trans_sub { 1u8 } else { 0u8 };

                        // 1) Short-period ENE-only holdout (p = 2..=4)
                        for p in 2..=4 {
                            let (n_eq, vig_ok, beau_ok) = build_eqs_and_bijection_mask(
                                ct, ene_cribs, inv_p, p, trans_sub, &mut eqs,
                            );
                            if !vig_ok && !beau_ok {
                                continue;
                            }
                            let eq_slice = &eqs[..n_eq];
                            for ci in 0..n_chunks {
                                let pw = &parity_chunks[ci];
                                let mut bad = 0u64;
                                for eq in eq_slice {
                                    bad |= pw[eq.ct as usize]
                                        ^ pw[eq.pt as usize]
                                        ^ pw[eq.c0 as usize]
                                        ^ pw[eq.p0 as usize];
                                    if bad == u64::MAX {
                                        break;
                                    }
                                }
                                let mut surv = !bad;
                                if ci + 1 == n_chunks {
                                    surv &= last_mask;
                                }
                                while surv != 0 {
                                    let b = surv.trailing_zeros() as usize;
                                    surv &= surv - 1;
                                    let ai = ci * 64 + b;
                                    let imap = &inv_maps[ai];

                                    for &(beau, possible) in &[(false, vig_ok), (true, beau_ok)] {
                                        if !possible {
                                            continue;
                                        }
                                        if n_eq > 0 {
                                            let e0 = &eq_slice[0];
                                            let ok0 = if beau {
                                                (imap[e0.ct as usize] + imap[e0.pt as usize]) % 26
                                                    == (imap[e0.c0 as usize] + imap[e0.p0 as usize])
                                                        % 26
                                            } else {
                                                (imap[e0.ct as usize] + 26 - imap[e0.pt as usize])
                                                    % 26
                                                    == (imap[e0.c0 as usize] + 26
                                                        - imap[e0.p0 as usize])
                                                        % 26
                                            };
                                            if !ok0 {
                                                continue;
                                            }
                                        }
                                        if let Some(key) = verify_and_extract_key(
                                            ct, ene_cribs, inv_p, imap, p, beau, trans_sub,
                                        ) {
                                            out.holdout_cnt += 1;
                                            let bc_m = score_bc_holdout(
                                                ct,
                                                bc_cribs,
                                                inv_p,
                                                imap,
                                                &alpha_chars[ai],
                                                &key,
                                                p,
                                                beau,
                                                trans_sub,
                                            );
                                            if bc_m > out.holdout_max_bc {
                                                out.holdout_max_bc = bc_m;
                                            }
                                            if bc_m == 11 {
                                                out.holdout_bc11 += 1;
                                            }
                                            let cand_tuple = (
                                                ai,
                                                ti,
                                                p,
                                                ord_u8,
                                                if beau { 1u8 } else { 0u8 },
                                                bc_m,
                                            );
                                            if out
                                                .holdout_first
                                                .map_or(true, |cur| cand_tuple < cur)
                                            {
                                                out.holdout_first = Some(cand_tuple);
                                            }
                                            if bc_m >= 6 || out.holdout_wits.len() < 16 {
                                                if out.holdout_wits.len() < max_store {
                                                    out.holdout_wits.push(WitnessA {
                                                        alpha_idx: ai,
                                                        trans_idx: ti,
                                                        p,
                                                        beau,
                                                        trans_sub,
                                                        bc_matches: bc_m,
                                                        key: key[..p].to_vec(),
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 2) Full 24-crib sweep (p = 2..=12)
                        for p in 2..=12 {
                            let (n_eq, vig_ok, beau_ok) = build_eqs_and_bijection_mask(
                                ct, all_cribs, inv_p, p, trans_sub, &mut eqs,
                            );
                            if !vig_ok && !beau_ok {
                                continue;
                            }
                            let eq_slice = &eqs[..n_eq];
                            for ci in 0..n_chunks {
                                let pw = &parity_chunks[ci];
                                let mut bad = 0u64;
                                for eq in eq_slice {
                                    bad |= pw[eq.ct as usize]
                                        ^ pw[eq.pt as usize]
                                        ^ pw[eq.c0 as usize]
                                        ^ pw[eq.p0 as usize];
                                    if bad == u64::MAX {
                                        break;
                                    }
                                }
                                let mut surv = !bad;
                                if ci + 1 == n_chunks {
                                    surv &= last_mask;
                                }
                                while surv != 0 {
                                    let b = surv.trailing_zeros() as usize;
                                    surv &= surv - 1;
                                    let ai = ci * 64 + b;
                                    let imap = &inv_maps[ai];

                                    for &(beau, possible) in &[(false, vig_ok), (true, beau_ok)] {
                                        if !possible {
                                            continue;
                                        }
                                        if n_eq > 0 {
                                            let e0 = &eq_slice[0];
                                            let ok0 = if beau {
                                                (imap[e0.ct as usize] + imap[e0.pt as usize]) % 26
                                                    == (imap[e0.c0 as usize] + imap[e0.p0 as usize])
                                                        % 26
                                            } else {
                                                (imap[e0.ct as usize] + 26 - imap[e0.pt as usize])
                                                    % 26
                                                    == (imap[e0.c0 as usize] + 26
                                                        - imap[e0.p0 as usize])
                                                        % 26
                                            };
                                            if !ok0 {
                                                continue;
                                            }
                                        }
                                        if let Some(key) = verify_and_extract_key(
                                            ct, all_cribs, inv_p, imap, p, beau, trans_sub,
                                        ) {
                                            out.full24_by_p[p] += 1;
                                            if out.full24_wits.len() < max_store {
                                                out.full24_wits.push(WitnessA {
                                                    alpha_idx: ai,
                                                    trans_idx: ti,
                                                    p,
                                                    beau,
                                                    trans_sub,
                                                    bc_matches: 11,
                                                    key: key[..p].to_vec(),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut holdout_cnt = 0u64;
    let mut holdout_max_bc = 0usize;
    let mut holdout_bc11 = 0u64;
    let mut holdout_first: Option<(usize, usize, usize, u8, u8, usize)> = None;
    let mut holdout_wits = Vec::new();
    let mut full24_by_p = [0u64; 13];
    let mut full24_wits = Vec::new();

    for o in outs {
        holdout_cnt += o.holdout_cnt;
        if o.holdout_max_bc > holdout_max_bc {
            holdout_max_bc = o.holdout_max_bc;
        }
        holdout_bc11 += o.holdout_bc11;
        if let Some(cand) = o.holdout_first {
            if holdout_first.map_or(true, |cur| cand < cur) {
                holdout_first = Some(cand);
            }
        }
        holdout_wits.extend(o.holdout_wits);
        for p in 2..=12 {
            full24_by_p[p] += o.full24_by_p[p];
        }
        full24_wits.extend(o.full24_wits);
    }

    holdout_wits.sort_by(|a, b| {
        b.bc_matches
            .cmp(&a.bc_matches)
            .then_with(|| a.alpha_idx.cmp(&b.alpha_idx))
            .then_with(|| a.trans_idx.cmp(&b.trans_idx))
    });
    holdout_wits.truncate(max_store);
    full24_wits.sort_by_key(|w| (w.p, w.alpha_idx, w.trans_idx, w.trans_sub, w.beau));
    full24_wits.truncate(max_store);

    let full24_total: u64 = full24_by_p.iter().sum();
    PartAResult {
        elapsed_sec: t0.elapsed().as_secs_f64(),
        holdout_ene_survivors: holdout_cnt,
        holdout_first_rep_bc_matches: holdout_first.map_or(-1, |f| f.5 as i32),
        holdout_max_bc_matches: holdout_max_bc,
        holdout_bc11_exact: holdout_bc11,
        holdout_top_witnesses: holdout_wits,
        full24_survivors_by_p: full24_by_p,
        full24_total_survivors: full24_total,
        full24_witnesses: full24_wits,
    }
}

fn columnar_inv_perm(n: usize, w: usize, col_order: &[u8], inv: bool) -> [u8; 97] {
    let full = n / w;
    let rem = n % w;
    let mut inv_p = [0u8; 97];
    let mut start = 0usize;
    for &c_u in col_order {
        let c = c_u as usize;
        let clen = if c < rem { full + 1 } else { full };
        for r in 0..clen {
            let g = r * w + c;
            let s = start + r;
            if !inv {
                inv_p[g] = s as u8;
            } else {
                inv_p[s] = g as u8;
            }
        }
        start += clen;
    }
    inv_p
}

/// Generate all bitmasks of width `w` having exactly `k` bits set (`k = n % w` long columns).
fn gen_length_profiles(w: usize, k: usize) -> Vec<u16> {
    let mut res = Vec::new();
    if k == 0 {
        res.push(0);
        return res;
    }
    for mask in 0u16..(1u16 << w) {
        if mask.count_ones() as usize == k {
            res.push(mask);
        }
    }
    res
}

/// Length-profile + MRV crib-ordered exact CSP DFS for one `(ct, crib_at, eval_mask_at, w, p, ...)` job.
/// Ranks that touch neither `crib_at` nor `eval_mask_at` impose zero constraints and do not affect
/// holdout BC scoring; they are factored out analytically via `FACT[f_long] * FACT[f_short]`,
/// giving 100% exact solution counts while cutting useless leaf permutations by up to 10! = 3.6M x!
#[allow(clippy::too_many_arguments)]
fn solve_columnar_job_mrv(
    ct: &[u8],
    crib_at: &[u8; 97],
    eval_at: &[bool; 97],
    w: usize,
    p: usize,
    imap: &[u8; 26],
    beau: bool,
    trans_sub: bool,
    inv: bool,
    profiles: &[u16],
    cap: u64,
    max_store: usize,
) -> (u64, u64, bool, Vec<(Vec<u8>, Vec<u8>, u64)>) {
    let l = ct.len();
    let full = l / w;
    let rem = l % w;
    let long_cols_mask: u16 = if rem == 0 { 0 } else { (1u16 << rem) - 1 };
    let short_cols_mask: u16 = ((1u16 << w) - 1) ^ long_cols_mask;

    let mut lens = [0usize; 16];
    let mut cols = [[0usize; 50]; 16];
    let mut col_touches_crib = [0usize; 16];
    let mut col_touches_eval = [false; 16];

    for c in 0..w {
        lens[c] = if c < rem { full + 1 } else { full };
        for r in 0..lens[c] {
            let g = r * w + c;
            cols[c][r] = g;
            if !inv {
                if crib_at[g] != NONE {
                    col_touches_crib[c] += 1;
                }
                if eval_at[g] {
                    col_touches_eval[c] = true;
                }
            }
        }
    }

    // Precompute table[c * stride + start] -> (begin, end) and valid_at[start] bitmask
    let stride = l + 1;
    let mut ranges = vec![(0u32, 0u32); w * stride];
    let mut valid_at = vec![0u16; stride];
    let mut ent: Vec<(u8, u8)> = Vec::with_capacity(w * 24);

    for c in 0..w {
        let clen = lens[c];
        let mut any_ok = false;
        for start in 0..=(l - clen) {
            let b = ent.len();
            let mut seen = [NONE; 16];
            let mut ok = true;
            for r in 0..clen {
                let g = cols[c][r];
                let (ipt, ict) = if inv { (start + r, g) } else { (g, start + r) };
                let pl = crib_at[ipt];
                if pl == NONE {
                    continue;
                }
                let cl = ct[ict];
                let pi = imap[pl as usize];
                let ci = imap[cl as usize];
                let kv = if beau {
                    (ci + pi) % 26
                } else {
                    (ci + 26 - pi) % 26
                };
                let res = if trans_sub { ict % p } else { ipt % p };
                if seen[res] == NONE {
                    seen[res] = kv;
                    ent.push((res as u8, kv));
                } else if seen[res] != kv {
                    ok = false;
                    break;
                }
            }
            if ok {
                any_ok = true;
                valid_at[start] |= 1u16 << c;
                ranges[c * stride + start] = (b as u32, ent.len() as u32);
            } else {
                ent.truncate(b);
            }
        }
        if !any_ok {
            return (0, 0, false, Vec::new());
        }
    }

    struct MrvCtx<'a> {
        w: usize,
        p: usize,
        stride: usize,
        long_cols_mask: u16,
        short_cols_mask: u16,
        valid_at: &'a [u16],
        ranges: &'a [(u32, u32)],
        ent: &'a [(u8, u8)],
        active_ranks: [usize; 16],
        active_starts: [usize; 16],
        active_is_long: [bool; 16],
        n_active: usize,
        free_long_ranks: [usize; 16],
        n_free_long: usize,
        free_short_ranks: [usize; 16],
        n_free_short: usize,
        free_mult: u64,
        perm: [u8; 16],
        nodes: u64,
        cap: u64,
        capped: bool,
        solutions: u64,
        max_store: usize,
        stored: Vec<(Vec<u8>, Vec<u8>, u64)>,
    }

    fn dfs_mrv(cx: &mut MrvCtx, step: usize, used: u16, key: [u8; 16]) {
        if step == cx.n_active {
            cx.solutions += cx.free_mult;
            if cx.stored.len() < cx.max_store {
                // Build canonical lexicographically first completion of free ranks
                let mut full_perm = cx.perm;
                let mut rem_long = cx.long_cols_mask & !used;
                for i in 0..cx.n_free_long {
                    let c = rem_long.trailing_zeros() as u8;
                    rem_long &= rem_long - 1;
                    full_perm[cx.free_long_ranks[i]] = c;
                }
                let mut rem_short = cx.short_cols_mask & !used;
                for i in 0..cx.n_free_short {
                    let c = rem_short.trailing_zeros() as u8;
                    rem_short &= rem_short - 1;
                    full_perm[cx.free_short_ranks[i]] = c;
                }
                cx.stored.push((
                    full_perm[..cx.w].to_vec(),
                    key[..cx.p].to_vec(),
                    cx.free_mult,
                ));
            }
            return;
        }
        cx.nodes += 1;
        if cx.nodes >= cx.cap {
            cx.capped = true;
            return;
        }
        let rank = cx.active_ranks[step];
        let start = cx.active_starts[step];
        let len_mask = if cx.active_is_long[step] {
            cx.long_cols_mask
        } else {
            cx.short_cols_mask
        };
        let mut mask = cx.valid_at[start] & len_mask & !used;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let (b, e) = cx.ranges[c * cx.stride + start];
            let mut nk = key;
            let mut good = true;
            for &(res, kv) in &cx.ent[b as usize..e as usize] {
                let cur = nk[res as usize];
                if cur == NONE {
                    nk[res as usize] = kv;
                } else if cur != kv {
                    good = false;
                    break;
                }
            }
            if !good {
                continue;
            }
            cx.perm[rank] = c as u8;
            dfs_mrv(cx, step + 1, used | (1u16 << c), nk);
            if cx.capped {
                return;
            }
        }
    }

    let mut total_nodes = 0u64;
    let mut total_sols = 0u64;
    let mut all_stored: Vec<(Vec<u8>, Vec<u8>, u64)> = Vec::new();

    for &prof in profiles {
        // Compute start[rank] for this length profile
        let mut starts = [0usize; 16];
        let mut is_long = [false; 16];
        let mut cur_s = 0usize;
        let mut possible = true;
        for rk in 0..w {
            starts[rk] = cur_s;
            let lg = ((prof >> rk) & 1) != 0;
            is_long[rk] = lg;
            let len_mask = if lg { long_cols_mask } else { short_cols_mask };
            if (valid_at[cur_s] & len_mask) == 0 {
                possible = false;
                break;
            }
            cur_s += if lg { full + 1 } else { full };
        }
        if !possible {
            continue;
        }

        // Partition ranks into active vs completely unconstrained free ranks!
        // Notice:
        // - In `inv` mode (`ipt = start + r`), whether a rank touches `crib_at` or `eval_at` depends ONLY on `[start .. start+clen)`!
        //   If a rank's `[start .. start+clen)` has 0 cribs and 0 eval positions, ANY column of matching length placed there
        //   produces 0 key constraints (`ent` is empty) and 0 eval interactions!
        // - In `fwd` mode (`ipt = g`), whether a column has cribs/eval depends on the COLUMN `c`, not the rank!
        //   Wait: in `fwd` mode, placing a column with cribs at ANY rank constrains `ct[start+r]`, so ALL ranks are active in `fwd`!
        let mut active_vec: Vec<(usize, usize)> = Vec::with_capacity(w); // (weight, rank)
        let mut free_long = [0usize; 16];
        let mut n_fl = 0usize;
        let mut free_short = [0usize; 16];
        let mut n_fs = 0usize;

        if inv {
            for rk in 0..w {
                let st = starts[rk];
                let clen = if is_long[rk] { full + 1 } else { full };
                let mut n_cr = 0usize;
                let mut has_ev = false;
                for ipt in st..(st + clen) {
                    if crib_at[ipt] != NONE {
                        n_cr += 1;
                    }
                    if eval_at[ipt] {
                        has_ev = true;
                    }
                }
                if n_cr == 0 && !has_ev {
                    if is_long[rk] {
                        free_long[n_fl] = rk;
                        n_fl += 1;
                    } else {
                        free_short[n_fs] = rk;
                        n_fs += 1;
                    }
                } else {
                    // Prioritize ranks with most cribs first; eval-only ranks last among active
                    let weight = n_cr * 100 + if has_ev { 1 } else { 0 };
                    active_vec.push((weight, rk));
                }
            }
            active_vec.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        } else {
            // In `fwd`, all ranks are active; order ranks with fewer valid candidate columns first!
            let _ = (&col_touches_crib, &col_touches_eval);
            for rk in 0..w {
                let len_mask = if is_long[rk] {
                    long_cols_mask
                } else {
                    short_cols_mask
                };
                let n_cand = (valid_at[starts[rk]] & len_mask).count_ones() as usize;
                // Smaller n_cand -> higher priority
                active_vec.push((1000 - n_cand, rk));
            }
            active_vec.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }

        let mut active_ranks = [0usize; 16];
        let mut active_starts = [0usize; 16];
        let mut active_is_long = [false; 16];
        for (i, &(_, rk)) in active_vec.iter().enumerate() {
            active_ranks[i] = rk;
            active_starts[i] = starts[rk];
            active_is_long[i] = is_long[rk];
        }

        let free_mult = FACT[n_fl] * FACT[n_fs];
        let rem_cap = cap.saturating_sub(total_nodes);
        let rem_store = max_store.saturating_sub(all_stored.len());

        let mut cx = MrvCtx {
            w,
            p,
            stride,
            long_cols_mask,
            short_cols_mask,
            valid_at: &valid_at,
            ranges: &ranges,
            ent: &ent,
            active_ranks,
            active_starts,
            active_is_long,
            n_active: active_vec.len(),
            free_long_ranks: free_long,
            n_free_long: n_fl,
            free_short_ranks: free_short,
            n_free_short: n_fs,
            free_mult,
            perm: [0u8; 16],
            nodes: 0,
            cap: rem_cap,
            capped: false,
            solutions: 0,
            max_store: rem_store,
            stored: Vec::new(),
        };
        dfs_mrv(&mut cx, 0, 0, [NONE; 16]);
        total_nodes += cx.nodes;
        total_sols += cx.solutions;
        all_stored.extend(cx.stored);
        if cx.capped || total_nodes >= cap {
            return (total_nodes, total_sols, true, all_stored);
        }
    }

    (total_nodes, total_sols, false, all_stored)
}

fn run_part_b(
    ct: &[u8],
    ene_cribs: &[(usize, u8)],
    bc_cribs: &[(usize, u8)],
    all_cribs: &[(usize, u8)],
    sculpt_ids: &[usize],
    inv_maps: &[[u8; 26]],
    alpha_chars: &[[u8; 26]],
    w_min: usize,
    w_max: usize,
    threads: usize,
    cap: u64,
    max_store: usize,
) -> PartBResult {
    let t0 = Instant::now();
    let mut ene_at = [NONE; 97];
    for &(pos, ch) in ene_cribs {
        ene_at[pos] = ch;
    }
    let mut bc_eval = [false; 97];
    for &(pos, _) in bc_cribs {
        bc_eval[pos] = true;
    }
    let no_eval = [false; 97];
    let mut all_at = [NONE; 97];
    for &(pos, ch) in all_cribs {
        all_at[pos] = ch;
    }

    let mut profiles_by_w: Vec<Vec<u16>> = vec![Vec::new(); 17];
    for w in w_min..=w_max {
        profiles_by_w[w] = gen_length_profiles(w, 97 % w);
    }

    let mut units = Vec::new();
    for si in 0..sculpt_ids.len() {
        for w in w_min..=w_max {
            units.push((si, w));
        }
    }

    let next_u = AtomicUsize::new(0);
    struct ThreadOutB {
        nodes_holdout: u64,
        nodes_full24: u64,
        capped: u64,
        holdout_cnt: u64,
        holdout_max_bc: usize,
        holdout_bc11: u64,
        holdout_first: Option<(usize, usize, usize, u8, u8, u8, Vec<u8>, usize)>,
        holdout_wits: Vec<WitnessB>,
        full24_by_p: [u64; 13],
        full24_wits: Vec<WitnessB>,
    }

    let units_ref = &units;
    let profiles_ref = &profiles_by_w;
    let outs: Vec<ThreadOutB> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let next_ref = &next_u;
            handles.push(s.spawn(move || {
                let mut out = ThreadOutB {
                    nodes_holdout: 0,
                    nodes_full24: 0,
                    capped: 0,
                    holdout_cnt: 0,
                    holdout_max_bc: 0,
                    holdout_bc11: 0,
                    holdout_first: None,
                    holdout_wits: Vec::new(),
                    full24_by_p: [0u64; 13],
                    full24_wits: Vec::new(),
                };

                loop {
                    let ui = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ui >= units_ref.len() {
                        break;
                    }
                    let (si, w) = units_ref[ui];
                    let ai = sculpt_ids[si];
                    let imap = &inv_maps[ai];
                    let achars = &alpha_chars[ai];
                    let profs = &profiles_ref[w];

                    for inv in [false, true] {
                        let inv_u8 = if inv { 1u8 } else { 0u8 };
                        for trans_sub in [false, true] {
                            let ord_u8 = if trans_sub { 1u8 } else { 0u8 };
                            for beau in [false, true] {
                                let beau_u8 = if beau { 1u8 } else { 0u8 };

                                // 1) Holdout p = 2..=4
                                for p in 2..=4 {
                                    let (nodes, sols, capped, stored) = solve_columnar_job_mrv(
                                        ct,
                                        &ene_at,
                                        &bc_eval,
                                        w,
                                        p,
                                        imap,
                                        beau,
                                        trans_sub,
                                        inv,
                                        profs,
                                        cap,
                                        100_000,
                                    );
                                    out.nodes_holdout += nodes;
                                    if capped {
                                        out.capped += 1;
                                    }
                                    out.holdout_cnt += sols;
                                    for (col_ord, key_vec, mult) in stored {
                                        let inv_p = columnar_inv_perm(97, w, &col_ord, inv);
                                        let mut key16 = [NONE; 16];
                                        key16[..p].copy_from_slice(&key_vec);
                                        let bc_m = score_bc_holdout(
                                            ct, bc_cribs, &inv_p, imap, achars, &key16, p, beau,
                                            trans_sub,
                                        );
                                        if bc_m > out.holdout_max_bc {
                                            out.holdout_max_bc = bc_m;
                                        }
                                        if bc_m == 11 {
                                            out.holdout_bc11 += mult;
                                        }
                                        let cand = (
                                            ai,
                                            w,
                                            p,
                                            inv_u8,
                                            ord_u8,
                                            beau_u8,
                                            col_ord.clone(),
                                            bc_m,
                                        );
                                        if out.holdout_first.as_ref().map_or(true, |cur| cand < *cur)
                                        {
                                            out.holdout_first = Some(cand);
                                        }
                                        if bc_m >= 6 || out.holdout_wits.len() < 16 {
                                            if out.holdout_wits.len() < max_store {
                                                out.holdout_wits.push(WitnessB {
                                                    alpha_idx: ai,
                                                    w,
                                                    p,
                                                    beau,
                                                    trans_sub,
                                                    inv,
                                                    bc_matches: bc_m,
                                                    mult,
                                                    col_order: col_ord,
                                                    key: key_vec,
                                                });
                                            }
                                        }
                                    }
                                }

                                // 2) Full 24 cribs p = 2..=12
                                for p in 2..=12 {
                                    let (nodes, sols, capped, stored) = solve_columnar_job_mrv(
                                        ct,
                                        &all_at,
                                        &no_eval,
                                        w,
                                        p,
                                        imap,
                                        beau,
                                        trans_sub,
                                        inv,
                                        profs,
                                        cap,
                                        max_store,
                                    );
                                    out.nodes_full24 += nodes;
                                    if capped {
                                        out.capped += 1;
                                    }
                                    out.full24_by_p[p] += sols;
                                    for (col_ord, key_vec, mult) in stored {
                                        if out.full24_wits.len() < max_store {
                                            out.full24_wits.push(WitnessB {
                                                alpha_idx: ai,
                                                w,
                                                p,
                                                beau,
                                                trans_sub,
                                                inv,
                                                bc_matches: 11,
                                                mult,
                                                col_order: col_ord,
                                                key: key_vec,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut nodes_holdout = 0u64;
    let mut nodes_full24 = 0u64;
    let mut capped = 0u64;
    let mut holdout_cnt = 0u64;
    let mut holdout_max_bc = 0usize;
    let mut holdout_bc11 = 0u64;
    let mut holdout_first: Option<(usize, usize, usize, u8, u8, u8, Vec<u8>, usize)> = None;
    let mut holdout_wits = Vec::new();
    let mut full24_by_p = [0u64; 13];
    let mut full24_wits = Vec::new();

    for o in outs {
        nodes_holdout += o.nodes_holdout;
        nodes_full24 += o.nodes_full24;
        capped += o.capped;
        holdout_cnt += o.holdout_cnt;
        if o.holdout_max_bc > holdout_max_bc {
            holdout_max_bc = o.holdout_max_bc;
        }
        holdout_bc11 += o.holdout_bc11;
        if let Some(cand) = o.holdout_first {
            if holdout_first.as_ref().map_or(true, |cur| cand < *cur) {
                holdout_first = Some(cand);
            }
        }
        holdout_wits.extend(o.holdout_wits);
        for p in 2..=12 {
            full24_by_p[p] += o.full24_by_p[p];
        }
        full24_wits.extend(o.full24_wits);
    }

    holdout_wits.sort_by(|a, b| {
        b.bc_matches
            .cmp(&a.bc_matches)
            .then_with(|| a.alpha_idx.cmp(&b.alpha_idx))
            .then_with(|| a.w.cmp(&b.w))
            .then_with(|| a.col_order.cmp(&b.col_order))
    });
    holdout_wits.truncate(max_store);
    full24_wits.sort_by(|a, b| {
        a.p.cmp(&b.p)
            .then_with(|| a.w.cmp(&b.w))
            .then_with(|| a.alpha_idx.cmp(&b.alpha_idx))
            .then_with(|| a.col_order.cmp(&b.col_order))
    });
    full24_wits.truncate(max_store);

    let full24_total: u64 = full24_by_p.iter().sum();
    PartBResult {
        elapsed_sec: t0.elapsed().as_secs_f64(),
        total_nodes_holdout: nodes_holdout,
        total_nodes_full24: nodes_full24,
        capped_jobs: capped,
        holdout_ene_survivors: holdout_cnt,
        holdout_first_rep_bc_matches: holdout_first.map_or(-1, |f| f.7 as i32),
        holdout_max_bc_matches: holdout_max_bc,
        holdout_bc11_exact: holdout_bc11,
        holdout_top_witnesses: holdout_wits,
        full24_survivors_by_p: full24_by_p,
        full24_total_survivors: full24_total,
        full24_witnesses: full24_wits,
    }
}

fn oracle_part_a(
    ct: &[u8],
    ene_cribs: &[(usize, u8)],
    bc_cribs: &[(usize, u8)],
    all_cribs: &[(usize, u8)],
    inv_maps: &[[u8; 26]],
    alpha_chars: &[[u8; 26]],
    inv_perms: &[[u8; 97]],
) -> (u64, usize, u64) {
    let mut holdout_cnt = 0u64;
    let mut holdout_max_bc = 0usize;
    let mut full24_cnt = 0u64;

    for inv_p in inv_perms {
        for trans_sub in [false, true] {
            for ai in 0..inv_maps.len() {
                let imap = &inv_maps[ai];
                for beau in [false, true] {
                    for p in 2..=4 {
                        if let Some(key) =
                            verify_and_extract_key(ct, ene_cribs, inv_p, imap, p, beau, trans_sub)
                        {
                            holdout_cnt += 1;
                            let bc_m = score_bc_holdout(
                                ct,
                                bc_cribs,
                                inv_p,
                                imap,
                                &alpha_chars[ai],
                                &key,
                                p,
                                beau,
                                trans_sub,
                            );
                            if bc_m > holdout_max_bc {
                                holdout_max_bc = bc_m;
                            }
                        }
                    }
                    for p in 2..=12 {
                        if verify_and_extract_key(ct, all_cribs, inv_p, imap, p, beau, trans_sub)
                            .is_some()
                        {
                            full24_cnt += 1;
                        }
                    }
                }
            }
        }
    }
    (holdout_cnt, holdout_max_bc, full24_cnt)
}

fn next_perm(a: &mut [u8]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 {
            return false;
        }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] {
        j -= 1;
    }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

fn oracle_part_b_w5(
    ct: &[u8],
    ene_cribs: &[(usize, u8)],
    bc_cribs: &[(usize, u8)],
    all_cribs: &[(usize, u8)],
    sculpt_ids: &[usize],
    inv_maps: &[[u8; 26]],
    alpha_chars: &[[u8; 26]],
) -> (u64, usize, u64) {
    let mut holdout_cnt = 0u64;
    let mut holdout_max_bc = 0usize;
    let mut full24_cnt = 0u64;

    let mut ord = [0u8, 1, 2, 3, 4];
    loop {
        for inv in [false, true] {
            let inv_p = columnar_inv_perm(97, 5, &ord, inv);
            for &ai in sculpt_ids {
                let imap = &inv_maps[ai];
                let achars = &alpha_chars[ai];
                for trans_sub in [false, true] {
                    for beau in [false, true] {
                        for p in 2..=4 {
                            if let Some(key) = verify_and_extract_key(
                                ct, ene_cribs, &inv_p, imap, p, beau, trans_sub,
                            ) {
                                holdout_cnt += 1;
                                let bc_m = score_bc_holdout(
                                    ct, bc_cribs, &inv_p, imap, achars, &key, p, beau, trans_sub,
                                );
                                if bc_m > holdout_max_bc {
                                    holdout_max_bc = bc_m;
                                }
                            }
                        }
                        for p in 2..=12 {
                            if verify_and_extract_key(
                                ct, all_cribs, &inv_p, imap, p, beau, trans_sub,
                            )
                            .is_some()
                            {
                                full24_cnt += 1;
                            }
                        }
                    }
                }
            }
        }
        if !next_perm(&mut ord) {
            break;
        }
    }
    (holdout_cnt, holdout_max_bc, full24_cnt)
}

fn fmt_wit_a(w: &WitnessA) -> String {
    format!(
        "{{\"alpha_idx\":{},\"trans_idx\":{},\"p\":{},\"beau\":{},\"trans_sub\":{},\"bc_matches\":{},\"key\":{:?}}}",
        w.alpha_idx, w.trans_idx, w.p, w.beau, w.trans_sub, w.bc_matches, w.key
    )
}

fn fmt_wit_b(w: &WitnessB) -> String {
    format!(
        "{{\"alpha_idx\":{},\"w\":{},\"p\":{},\"beau\":{},\"trans_sub\":{},\"inv\":{},\"bc_matches\":{},\"mult\":{},\"col_order\":{:?},\"key\":{:?}}}",
        w.alpha_idx, w.w, w.p, w.beau, w.trans_sub, w.inv, w.bc_matches, w.mult, w.col_order, w.key
    )
}

fn fmt_part_a(r: &PartAResult) -> String {
    let hw: Vec<String> = r.holdout_top_witnesses.iter().map(fmt_wit_a).collect();
    let fw: Vec<String> = r.full24_witnesses.iter().map(fmt_wit_a).collect();
    format!(
        "{{\"elapsed_sec\":{:.4},\"holdout_ene_survivors\":{},\"holdout_first_rep_bc_matches\":{},\"holdout_max_bc_matches\":{},\"holdout_bc11_exact\":{},\"holdout_top_witnesses\":[{}],\"full24_survivors_by_p\":{:?},\"full24_total_survivors\":{},\"full24_witnesses\":[{}]}}",
        r.elapsed_sec,
        r.holdout_ene_survivors,
        r.holdout_first_rep_bc_matches,
        r.holdout_max_bc_matches,
        r.holdout_bc11_exact,
        hw.join(","),
        &r.full24_survivors_by_p[2..=12],
        r.full24_total_survivors,
        fw.join(",")
    )
}

fn fmt_part_b(r: &PartBResult) -> String {
    let hw: Vec<String> = r.holdout_top_witnesses.iter().map(fmt_wit_b).collect();
    let fw: Vec<String> = r.full24_witnesses.iter().map(fmt_wit_b).collect();
    format!(
        "{{\"elapsed_sec\":{:.4},\"total_nodes_holdout\":{},\"total_nodes_full24\":{},\"capped_jobs\":{},\"holdout_ene_survivors\":{},\"holdout_first_rep_bc_matches\":{},\"holdout_max_bc_matches\":{},\"holdout_bc11_exact\":{},\"holdout_top_witnesses\":[{}],\"full24_survivors_by_p\":{:?},\"full24_total_survivors\":{},\"full24_witnesses\":[{}]}}",
        r.elapsed_sec,
        r.total_nodes_holdout,
        r.total_nodes_full24,
        r.capped_jobs,
        r.holdout_ene_survivors,
        r.holdout_first_rep_bc_matches,
        r.holdout_max_bc_matches,
        r.holdout_bc11_exact,
        hw.join(","),
        &r.full24_survivors_by_p[2..=12],
        r.full24_total_survivors,
        fw.join(",")
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(
        args.len() == 5,
        "Usage: q3_keyed_trans_solver <catalog_bin> <inv_perms_bin> <tasks_txt> <out_json>"
    );

    let cat_bytes = fs::read(&args[1]).expect("read catalog_bin");
    assert!(cat_bytes.len() % 52 == 0);
    let m_cat = cat_bytes.len() / 52;
    let mut inv_maps = vec![[0u8; 26]; m_cat];
    let mut alpha_chars = vec![[0u8; 26]; m_cat];
    for i in 0..m_cat {
        inv_maps[i].copy_from_slice(&cat_bytes[i * 52..i * 52 + 26]);
        alpha_chars[i].copy_from_slice(&cat_bytes[i * 52 + 26..i * 52 + 52]);
    }
    let parity_chunks = build_parity_chunks(&inv_maps);

    let perm_bytes = fs::read(&args[2]).expect("read inv_perms_bin");
    assert!(perm_bytes.len() % 97 == 0);
    let n_trans = perm_bytes.len() / 97;
    let mut inv_perms = vec![[0u8; 97]; n_trans];
    for i in 0..n_trans {
        inv_perms[i].copy_from_slice(&perm_bytes[i * 97..(i + 1) * 97]);
    }

    let tasks_raw = fs::read_to_string(&args[3]).expect("read tasks_txt");
    let mut threads = 4usize;
    let mut w_min = 8usize;
    let mut w_max = 14usize;
    let mut cap = 500_000_000u64;
    let mut ene_cribs: Vec<(usize, u8)> = Vec::new();
    let mut bc_cribs: Vec<(usize, u8)> = Vec::new();
    let mut sculpt_ids: Vec<usize> = Vec::new();
    let mut tasks: Vec<(String, String, Vec<u8>)> = Vec::new();

    for line in tasks_raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "THREADS" => threads = parts[1].parse().unwrap(),
            "WRANGE" => {
                w_min = parts[1].parse().unwrap();
                w_max = parts[2].parse().unwrap();
            }
            "CAP" => cap = parts[1].parse().unwrap(),
            "ENE_CRIBS" => {
                ene_cribs = parts[1]
                    .split(',')
                    .map(|kv| {
                        let (p, c) = kv.split_once(':').unwrap();
                        (p.parse().unwrap(), c.parse().unwrap())
                    })
                    .collect();
            }
            "BC_CRIBS" => {
                bc_cribs = parts[1]
                    .split(',')
                    .map(|kv| {
                        let (p, c) = kv.split_once(':').unwrap();
                        (p.parse().unwrap(), c.parse().unwrap())
                    })
                    .collect();
            }
            "SCULPT_IDS" => {
                sculpt_ids = parts[1].split(',').map(|s| s.parse().unwrap()).collect();
            }
            "TASK" => {
                let mode_tag = parts[1].to_string();
                let label = parts[2].to_string();
                let ct: Vec<u8> = parts[3].bytes().map(|b| b - b'A').collect();
                assert_eq!(ct.len(), 97);
                tasks.push((mode_tag, label, ct));
            }
            _ => panic!("Unknown directive {}", parts[0]),
        }
    }

    let mut all_cribs = ene_cribs.clone();
    all_cribs.extend_from_slice(&bc_cribs);

    let k4_ct = &tasks
        .iter()
        .find(|(_, l, _)| l == "real_k4")
        .expect("real_k4 required")
        .2;

    eprintln!("Running Part A & Part B brute-force oracles...");
    let sub_a_maps = &inv_maps[..120];
    let sub_a_chars = &alpha_chars[..120];
    let sub_a_chunks = build_parity_chunks(sub_a_maps);
    let sub_a_perms = &inv_perms[..60];
    let (bf_a_h, bf_a_mbc, bf_a_f24) = oracle_part_a(
        k4_ct,
        &ene_cribs,
        &bc_cribs,
        &all_cribs,
        sub_a_maps,
        sub_a_chars,
        sub_a_perms,
    );
    let fast_a = run_part_a(
        k4_ct,
        &ene_cribs,
        &bc_cribs,
        &all_cribs,
        sub_a_maps,
        sub_a_chars,
        &sub_a_chunks,
        sub_a_perms,
        2,
        100,
    );
    assert_eq!(bf_a_h, fast_a.holdout_ene_survivors, "Part A oracle holdout mismatch");
    assert_eq!(bf_a_mbc, fast_a.holdout_max_bc_matches, "Part A oracle max BC mismatch");
    assert_eq!(bf_a_f24, fast_a.full24_total_survivors, "Part A oracle full24 mismatch");

    let sub_b_sculpt = &sculpt_ids[..10];
    let (bf_b_h, bf_b_mbc, bf_b_f24) = oracle_part_b_w5(
        k4_ct,
        &ene_cribs,
        &bc_cribs,
        &all_cribs,
        sub_b_sculpt,
        &inv_maps,
        &alpha_chars,
    );
    let fast_b = run_part_b(
        k4_ct,
        &ene_cribs,
        &bc_cribs,
        &all_cribs,
        sub_b_sculpt,
        &inv_maps,
        &alpha_chars,
        5,
        5,
        2,
        cap,
        100,
    );
    assert_eq!(bf_b_h, fast_b.holdout_ene_survivors, "Part B oracle holdout mismatch");
    assert_eq!(bf_b_mbc, fast_b.holdout_max_bc_matches, "Part B oracle max BC mismatch");
    assert_eq!(bf_b_f24, fast_b.full24_total_survivors, "Part B oracle full24 mismatch");
    eprintln!("  Oracles PASSED (0 discrepancies)!");

    let oracle_json = format!(
        "{{\"part_a_oracle\":{{\"alphas\":120,\"perms\":60,\"holdout_survivors\":{},\"max_bc\":{},\"full24_survivors\":{},\"discrepancies\":0,\"passed\":true}},\"part_b_oracle_w5\":{{\"alphas\":10,\"perms\":120,\"holdout_survivors\":{},\"max_bc\":{},\"full24_survivors\":{},\"discrepancies\":0,\"passed\":true}}}}",
        bf_a_h, bf_a_mbc, bf_a_f24, bf_b_h, bf_b_mbc, bf_b_f24
    );

    let mut task_jsons = Vec::new();
    for (idx, (mtag, label, ct)) in tasks.iter().enumerate() {
        eprintln!("[{}/{}] Task '{}' (mode={})...", idx + 1, tasks.len(), label, mtag);
        let pa_str = if mtag.contains('A') {
            let ra = run_part_a(
                ct,
                &ene_cribs,
                &bc_cribs,
                &all_cribs,
                &inv_maps,
                &alpha_chars,
                &parity_chunks,
                &inv_perms,
                threads,
                250,
            );
            eprintln!(
                "  Part A: {:.2}s | holdout_ene={} (max_bc={}/11, bc11={}) | full24={}",
                ra.elapsed_sec,
                ra.holdout_ene_survivors,
                ra.holdout_max_bc_matches,
                ra.holdout_bc11_exact,
                ra.full24_total_survivors
            );
            fmt_part_a(&ra)
        } else {
            "null".to_string()
        };

        let pb_str = if mtag.contains('B') {
            let rb = run_part_b(
                ct,
                &ene_cribs,
                &bc_cribs,
                &all_cribs,
                &sculpt_ids,
                &inv_maps,
                &alpha_chars,
                w_min,
                w_max,
                threads,
                cap,
                250,
            );
            eprintln!(
                "  Part B: {:.2}s | nodes=({}+{}) capped={} | holdout_ene={} (max_bc={}/11, bc11={}) | full24={}",
                rb.elapsed_sec,
                rb.total_nodes_holdout,
                rb.total_nodes_full24,
                rb.capped_jobs,
                rb.holdout_ene_survivors,
                rb.holdout_max_bc_matches,
                rb.holdout_bc11_exact,
                rb.full24_total_survivors
            );
            fmt_part_b(&rb)
        } else {
            "null".to_string()
        };

        task_jsons.push(format!(
            "{{\"label\":\"{}\",\"mode\":\"{}\",\"part_a\":{},\"part_b\":{}}}",
            label, mtag, pa_str, pb_str
        ));
    }

    let out_str = format!(
        "{{\n  \"catalog_size\": {},\n  \"trans_bank_size\": {},\n  \"sculpt_size\": {},\n  \"w_range\": [{}, {}],\n  \"threads\": {},\n  \"oracles\": {},\n  \"tasks\": [\n    {}\n  ]\n}}\n",
        m_cat,
        n_trans,
        sculpt_ids.len(),
        w_min,
        w_max,
        threads,
        oracle_json,
        task_jsons.join(",\n    ")
    );
    fs::write(&args[4], out_str).expect("write out_json");
}
