//! High-speed zero-allocation exact constraint solver for Single Ragged Columnar Transposition
//! x PT/CT-Autokey under One Ciphertext Error (`base`, `ct_sub`, `pt_sub`, `del`, `ins`)
//! and wide widths (`w = 2..14`).
//!
//! Verified at startup against a mandatory small-modulus (`M = 5`) exhaustive brute-force oracle
//! across all 5 error kinds and all 24 cipher settings (2,448 oracle checks, 0 discrepancies).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const WILD: u8 = 254;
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

#[derive(Clone)]
struct Variant {
    kind: &'static str,
    x: i32,
    shifts: [i32; 2],
    drop_idx: i32,
    ct_std: Vec<u8>,
    wild_pos: Option<usize>,
    cribs_std: Vec<(usize, u8)>,
}

#[derive(Clone)]
struct SolutionRecord {
    var_idx: usize,
    kind: &'static str,
    x: i32,
    shifts: [i32; 2],
    drop_idx: i32,
    w: usize,
    l: usize,
    alpha_idx: usize,
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
    route_count: u64,
    wild_fill_alpha_idx: u8,
    pi: Vec<usize>,
    primer: Vec<u8>,
}

#[derive(Default, Clone)]
struct CellAgg {
    jobs: u64,
    jobs_with_sol: u64,
    total_routes: u64,
    capped_jobs: u64,
    nodes: u64,
}

#[inline(always)]
fn enc_m(x: u8, s: u8, mode: u8, m: u8) -> u8 {
    match mode {
        0 => (x + s) % m,
        1 => (s + m - x) % m,
        _ => (x + m - s) % m,
    }
}

#[inline(always)]
fn dec_m(y: u8, s: u8, mode: u8, m: u8) -> u8 {
    match mode {
        0 => (y + m - s) % m,
        1 => (s + m - y) % m,
        _ => (y + s) % m,
    }
}

#[inline(always)]
fn req_s(x: u8, y: u8, mode: u8, m: u8) -> u8 {
    match mode {
        0 => (y + m - x) % m,
        1 => (y + x) % m,
        _ => (x + m - y) % m,
    }
}

#[inline]
fn build_pt_to_ct_stack(n: usize, w: usize, pi: &[usize], is_inv: bool, out: &mut [usize; 104]) {
    let full_rows = n / w;
    let rem = n % w;
    let mut off = 0usize;
    for &c in pi {
        let clen = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..clen {
            let g = r * w + c;
            let s = off + r;
            if !is_inv {
                out[g] = s;
            } else {
                out[s] = g;
            }
        }
        off += clen;
    }
}

#[allow(clippy::too_many_arguments)]
fn check_route_concrete(
    ct: &[u8],
    cribs: &[(usize, u8)],
    pt_to_ct: &[usize],
    l: usize,
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    m: u8,
) -> Option<[u8; 16]> {
    let n = ct.len();
    let mut primer = [NONE; 16];
    if !sub_on_ct && !ct_autokey {
        let mut y = [0u8; 104];
        for i in 0..n {
            y[i] = ct[pt_to_ct[i]];
        }
        let mut crib_map = [NONE; 104];
        for &(pos, pv) in cribs {
            crib_map[pos] = pv;
        }
        for r in 0..l {
            let mut first_pos = None;
            let mut pos = r;
            while pos < n {
                if crib_map[pos] != NONE {
                    first_pos = Some(pos);
                    break;
                }
                pos += l;
            }
            if let Some(fp) = first_pos {
                let mut x = crib_map[fp];
                let mut p2 = fp + l;
                while p2 < n {
                    x = dec_m(y[p2], x, mode, m);
                    if crib_map[p2] != NONE && x != crib_map[p2] {
                        return None;
                    }
                    p2 += l;
                }
                let mut xb = crib_map[fp];
                let mut pb = fp;
                while pb >= l {
                    xb = req_s(xb, y[pb], mode, m);
                    pb -= l;
                }
                primer[r] = req_s(xb, y[r], mode, m);
            } else {
                primer[r] = 0;
            }
        }
        Some(primer)
    } else if !sub_on_ct && ct_autokey {
        for &(pos, pv) in cribs {
            let yi = ct[pt_to_ct[pos]];
            if pos >= l {
                let yprev = ct[pt_to_ct[pos - l]];
                if yi != enc_m(pv, yprev, mode, m) {
                    return None;
                }
            } else {
                let req = req_s(pv, yi, mode, m);
                if primer[pos] == NONE {
                    primer[pos] = req;
                } else if primer[pos] != req {
                    return None;
                }
            }
        }
        for v in &mut primer[..l] {
            if *v == NONE {
                *v = 0;
            }
        }
        Some(primer)
    } else if sub_on_ct && ct_autokey {
        for &(pos, pv) in cribs {
            let j = pt_to_ct[pos];
            if j >= l {
                let xj = dec_m(ct[j], ct[j - l], mode, m);
                if xj != pv {
                    return None;
                }
            } else {
                let req = req_s(pv, ct[j], mode, m);
                if primer[j] == NONE {
                    primer[j] = req;
                } else if primer[j] != req {
                    return None;
                }
            }
        }
        for v in &mut primer[..l] {
            if *v == NONE {
                *v = 0;
            }
        }
        Some(primer)
    } else {
        for &(pos, pv) in cribs {
            let j = pt_to_ct[pos];
            let r = j % l;
            let mut xb = pv;
            let mut pb = j;
            while pb >= l {
                xb = req_s(xb, ct[pb], mode, m);
                pb -= l;
            }
            let kr = req_s(xb, ct[r], mode, m);
            if primer[r] == NONE {
                primer[r] = kr;
            } else if primer[r] != kr {
                return None;
            }
        }
        for v in &mut primer[..l] {
            if *v == NONE {
                *v = 0;
            }
        }
        Some(primer)
    }
}

#[allow(clippy::too_many_arguments)]
fn check_route_with_wild(
    ct: &[u8],
    wild_pos: Option<usize>,
    cribs: &[(usize, u8)],
    w: usize,
    pi: &[usize],
    l: usize,
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
    m: u8,
) -> Option<(u8, Vec<u8>)> {
    let n = ct.len();
    let mut pt_to_ct = [0usize; 104];
    build_pt_to_ct_stack(n, w, pi, is_inv, &mut pt_to_ct);
    match wild_pos {
        None => check_route_concrete(
            ct,
            cribs,
            &pt_to_ct[..n],
            l,
            mode,
            ct_autokey,
            sub_on_ct,
            m,
        )
        .map(|pr| (0, pr[..l].to_vec())),
        Some(wx) => {
            let mut ct_buf = [0u8; 104];
            ct_buf[..n].copy_from_slice(ct);
            for fill in 0..m {
                ct_buf[wx] = fill;
                if let Some(pr) = check_route_concrete(
                    &ct_buf[..n],
                    cribs,
                    &pt_to_ct[..n],
                    l,
                    mode,
                    ct_autokey,
                    sub_on_ct,
                    m,
                ) {
                    return Some((fill, pr[..l].to_vec()));
                }
            }
            None
        }
    }
}

fn gen_length_patterns(w: usize, rem: usize) -> Vec<u16> {
    let mut out = Vec::new();
    fn rec(pos: usize, w: usize, left: usize, cur: u16, out: &mut Vec<u16>) {
        if left == 0 {
            out.push(cur);
            return;
        }
        if pos + left > w {
            return;
        }
        rec(pos + 1, w, left - 1, cur | (1u16 << pos), out);
        rec(pos + 1, w, left, cur, out);
    }
    rec(0, w, rem, 0, &mut out);
    out
}

struct SolveOut {
    routes: u64,
    nodes: u64,
    capped: bool,
    witness: Option<(u8, Vec<usize>, Vec<u8>)>,
}

/// Fast zero-allocation exact solver for BOTH `Trans -> Sub` and `Sub -> Trans`.
#[allow(clippy::too_many_arguments)]
fn solve_autokey_col_with_wild(
    ct: &[u8],
    wild_pos: Option<usize>,
    cribs: &[(usize, u8)],
    w: usize,
    l: usize,
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
    m: u8,
    patterns: &[u16],
    node_cap: u64,
) -> SolveOut {
    let n = ct.len();
    let full_rows = n / w;
    let rem = n % w;
    let long_cols_mask: u16 = if rem == 0 { 0 } else { (1u16 << rem) - 1 };
    let short_cols_mask: u16 = ((1u16 << w) - 1) ^ long_cols_mask;

    let mut crib_map = [NONE; 104];
    for &(pos, pv) in cribs {
        crib_map[pos] = pv;
    }

    // =========================================================================
    // CASE 1: Trans -> Sub (CT-autokey or PT-autokey)
    // Single precomputation of `(c, start)` table without `pat` outer overhead!
    //Wait: to keep 100% MRV pruning & free-column factorial collapse (crucial for w=13,14!),
    // precompute `cell_ok[c][start]` and `cell_ent` ONCE, then do zero-alloc bitmask MRV over `patterns`!
    // =========================================================================
    if sub_on_ct {
        let mut x_ct_pre = [0u8; 104];
        let mut x_ct_valid = [false; 104];
        let mut primer_req = [[0u8; 26]; 104];
        let mut primer_slot = [0u8; 104];
        let mut primer_req_valid = [false; 104];

        if ct_autokey {
            for j in l..n {
                if ct[j] != WILD && ct[j - l] != WILD {
                    x_ct_pre[j] = dec_m(ct[j], ct[j - l], mode, m);
                    x_ct_valid[j] = true;
                }
            }
        } else {
            for r in 0..l {
                for kr in 0..(m as usize) {
                    let mut pos = r;
                    let mut x = 0u8;
                    let mut after_wild = false;
                    while pos < n {
                        if ct[pos] == WILD {
                            // At `wx = pos`, `K_after := mid[wx]` becomes an independent bijection variable (slot `l`)!
                            primer_req[pos][kr] = kr as u8;
                            if kr == 0 {
                                primer_slot[pos] = l as u8;
                                primer_req_valid[pos] = true;
                            }
                            x = kr as u8;
                            after_wild = true;
                            pos += l;
                            continue;
                        }
                        if pos == r {
                            x = dec_m(ct[r], kr as u8, mode, m);
                        } else {
                            x = dec_m(ct[pos], x, mode, m);
                        }
                        primer_req[pos][x as usize] = kr as u8;
                        if kr == 0 {
                            primer_slot[pos] = if after_wild { l as u8 } else { r as u8 };
                            primer_req_valid[pos] = true;
                        }
                        pos += l;
                    }
                }
            }
        }

        // Precompute `(c, start)` validity bitmask `valid_at[start]: u16` and primer entries ONCE!
        let mut valid_at = [0u16; 105];
        let mut ranges = [(0u16, 0u16); 16 * 105];
        let mut ent = [(0u8, 0u8); 4096];
        let mut ent_len = 0usize;

        for c in 0..w {
            let clen = if c < rem { full_rows + 1 } else { full_rows };
            let mut any_ok = false;
            for start in 0..=(n - clen) {
                let b = ent_len;
                let mut seen = [NONE; 17];
                let mut ok = true;
                for r in 0..clen {
                    let g = r * w + c;
                    let (ipt, j) = if is_inv { (start + r, g) } else { (g, start + r) };
                    let pv = crib_map[ipt];
                    if pv == NONE {
                        continue;
                    }
                    if ct_autokey {
                        if j >= l && x_ct_valid[j] && x_ct_pre[j] != pv {
                            ok = false;
                            break;
                        }
                    } else if primer_req_valid[j] {
                        let slot = primer_slot[j] as usize;
                        let kr = primer_req[j][pv as usize];
                        if seen[slot] == NONE {
                            seen[slot] = kr;
                            ent[ent_len] = (slot as u8, kr);
                            ent_len += 1;
                        } else if seen[slot] != kr {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    any_ok = true;
                    valid_at[start] |= 1u16 << c;
                    ranges[c * 105 + start] = (b as u16, ent_len as u16);
                } else {
                    ent_len = b;
                }
            }
            if !any_ok {
                return SolveOut {
                    routes: 0,
                    nodes: 0,
                    capped: false,
                    witness: None,
                };
            }
        }

        // Precompute crib counts per column (for `fwd`)
        let mut col_crib_cnt = [0usize; 16];
        if !is_inv {
            for &(pos, _) in cribs {
                col_crib_cnt[pos % w] += 1;
            }
        }

        struct TsCtx<'a> {
            ct: &'a [u8],
            wild_pos: Option<usize>,
            cribs: &'a [(usize, u8)],
            w: usize,
            l: usize,
            mode: u8,
            ct_autokey: bool,
            is_inv: bool,
            m: u8,
            pat: u16,
            long_cols_mask: u16,
            short_cols_mask: u16,
            ranges: &'a [(u16, u16); 16 * 105],
            ent: &'a [(u8, u8)],
            starts: [usize; 16],
            active_items: [usize; 16], // for fwd: col `c`; for inv: rank `k`
            item_targets: [u16; 16],   // for fwd: allowed ranks mask; for inv: allowed cols mask
            n_active: usize,
            leaf_mult: u64,
            assigned: [u8; 16], // assigned[rank] = col (NONE if unassigned)
            nodes: u64,
            cap: u64,
            capped: bool,
            routes: u64,
            witness: Option<(u8, Vec<usize>, Vec<u8>)>,
        }

        fn dfs_ts(cx: &mut TsCtx, step: usize, used_mask: u16, key: [u8; 17]) {
            if cx.capped {
                return;
            }
            if cx.nodes >= cx.cap {
                cx.capped = true;
                return;
            }
            cx.nodes += 1;
            if step == cx.n_active {
                // Complete canonical pi on stack
                let mut pi = [0usize; 16];
                let mut used_cols = 0u16;
                for rk in 0..cx.w {
                    if cx.assigned[rk] != NONE {
                        used_cols |= 1u16 << cx.assigned[rk];
                    }
                }
                let mut rem_l = cx.long_cols_mask & !used_cols;
                let mut rem_s = cx.short_cols_mask & !used_cols;
                for rk in 0..cx.w {
                    if cx.assigned[rk] != NONE {
                        pi[rk] = cx.assigned[rk] as usize;
                    } else if ((cx.pat >> rk) & 1) != 0 {
                        let c = rem_l.trailing_zeros() as usize;
                        rem_l &= rem_l - 1;
                        pi[rk] = c;
                    } else {
                        let c = rem_s.trailing_zeros() as usize;
                        rem_s &= rem_s - 1;
                        pi[rk] = c;
                    }
                }
                if let Some((fill, pr)) = check_route_with_wild(
                    cx.ct,
                    cx.wild_pos,
                    cx.cribs,
                    cx.w,
                    &pi[..cx.w],
                    cx.l,
                    cx.mode,
                    cx.ct_autokey,
                    true,
                    cx.is_inv,
                    cx.m,
                ) {
                    cx.routes += cx.leaf_mult;
                    if cx.witness.is_none() {
                        cx.witness = Some((fill, pi[..cx.w].to_vec(), pr));
                    }
                }
                return;
            }

            let mut mask = cx.item_targets[step] & !used_mask;
            while mask != 0 {
                let t = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let (c, rk) = if !cx.is_inv {
                    (cx.active_items[step], t)
                } else {
                    (t, cx.active_items[step])
                };
                let start = cx.starts[rk];
                let (b, e) = cx.ranges[c * 105 + start];
                let mut nk = key;
                let mut good = true;
                for &(res, kr) in &cx.ent[b as usize..e as usize] {
                    let cur = nk[res as usize];
                    if cur == NONE {
                        nk[res as usize] = kr;
                    } else if cur != kr {
                        good = false;
                        break;
                    }
                }
                if !good {
                    continue;
                }
                cx.assigned[rk] = c as u8;
                dfs_ts(cx, step + 1, used_mask | (1u16 << t), nk);
                cx.assigned[rk] = NONE;
                if cx.capped {
                    return;
                }
            }
        }

        let mut total_nodes = 0u64;
        let mut total_routes = 0u64;
        let mut witness: Option<(u8, Vec<usize>, Vec<u8>)> = None;

        for &pat in patterns {
            let mut starts = [0usize; 16];
            let mut cur = 0usize;
            let mut possible = true;
            for rk in 0..w {
                starts[rk] = cur;
                let lg = ((pat >> rk) & 1) != 0;
                let lm = if lg { long_cols_mask } else { short_cols_mask };
                if (valid_at[cur] & lm) == 0 {
                    possible = false;
                    break;
                }
                cur += if lg { full_rows + 1 } else { full_rows };
            }
            if !possible {
                continue;
            }

            let mut active_items = [0usize; 16];
            let mut item_targets = [0u16; 16];
            let mut n_act = 0usize;
            let mut used_long = 0usize;
            let mut used_short = 0usize;

            if !is_inv {
                // Items are columns `c` with `col_crib_cnt[c] > 0`; targets are matching-length ranks `rk`
                let mut buf = [(0usize, 0usize, 0u16); 16]; // (n_cand, c, rmask)
                for c in 0..w {
                    if col_crib_cnt[c] == 0 {
                        continue;
                    }
                    let is_lg = c < rem;
                    if is_lg {
                        used_long += 1;
                    } else {
                        used_short += 1;
                    }
                    let mut rmask = 0u16;
                    for rk in 0..w {
                        if (((pat >> rk) & 1) != 0) == is_lg
                            && ((valid_at[starts[rk]] >> c) & 1) != 0
                        {
                            rmask |= 1u16 << rk;
                        }
                    }
                    if rmask == 0 {
                        possible = false;
                        break;
                    }
                    buf[n_act] = (rmask.count_ones() as usize, c, rmask);
                    n_act += 1;
                }
                if !possible {
                    continue;
                }
                buf[..n_act].sort_by(|a, b| a.0.cmp(&b.0).then_with(|| col_crib_cnt[b.1].cmp(&col_crib_cnt[a.1])));
                for i in 0..n_act {
                    active_items[i] = buf[i].1;
                    item_targets[i] = buf[i].2;
                }
            } else {
                // Items are ranks `rk` containing >= 1 crib; targets are matching-length columns `c`
                let mut buf = [(0usize, 0usize, 0usize, 0u16); 16]; // (n_cand, n_cribs, rk, cmask)
                for rk in 0..w {
                    let is_lg = ((pat >> rk) & 1) != 0;
                    let clen = if is_lg { full_rows + 1 } else { full_rows };
                    let st = starts[rk];
                    let mut n_cr = 0usize;
                    for ipt in st..(st + clen) {
                        if crib_map[ipt] != NONE {
                            n_cr += 1;
                        }
                    }
                    if n_cr == 0 {
                        continue;
                    }
                    if is_lg {
                        used_long += 1;
                    } else {
                        used_short += 1;
                    }
                    let lm = if is_lg { long_cols_mask } else { short_cols_mask };
                    let cmask = valid_at[st] & lm;
                    if cmask == 0 {
                        possible = false;
                        break;
                    }
                    buf[n_act] = (cmask.count_ones() as usize, n_cr, rk, cmask);
                    n_act += 1;
                }
                if !possible {
                    continue;
                }
                buf[..n_act].sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
                for i in 0..n_act {
                    active_items[i] = buf[i].2;
                    item_targets[i] = buf[i].3;
                }
            }

            let leaf_mult = FACT[rem - used_long] * FACT[(w - rem) - used_short];
            let mut cx = TsCtx {
                ct,
                wild_pos,
                cribs,
                w,
                l,
                mode,
                ct_autokey,
                is_inv,
                m,
                pat,
                long_cols_mask,
                short_cols_mask,
                ranges: &ranges,
                ent: &ent[..ent_len],
                starts,
                active_items,
                item_targets,
                n_active: n_act,
                leaf_mult,
                assigned: [NONE; 16],
                nodes: 0,
                cap: node_cap.saturating_sub(total_nodes),
                capped: false,
                routes: 0,
                witness: None,
            };
            dfs_ts(&mut cx, 0, 0, [NONE; 17]);
            total_nodes += cx.nodes;
            total_routes += cx.routes;
            if witness.is_none() && cx.witness.is_some() {
                witness = cx.witness;
            }
            if cx.capped || total_nodes >= node_cap {
                return SolveOut {
                    routes: total_routes,
                    nodes: total_nodes,
                    capped: true,
                    witness,
                };
            }
        }

        return SolveOut {
            routes: total_routes,
            nodes: total_nodes,
            capped: false,
            witness,
        };
    }

    // =========================================================================
    // CASE 2: Sub -> Trans (CT-autokey or PT-autokey)
    // Precompute `valid_at[start]: u16` ONCE across all `(c, start)` using all
    // single-column / single-slice direct equations & internal chains!
    // =========================================================================
    let mut y_direct_req = [NONE; 104];
    let mut pt_chains = [(0usize, 0usize, 0u8, 0u8); 24];
    let mut n_chains = 0usize;

    if !ct_autokey {
        for &(pos, pv) in cribs {
            if pos >= l && crib_map[pos - l] != NONE {
                y_direct_req[pos] = enc_m(pv, crib_map[pos - l], mode, m);
            }
        }
        for r in 0..l {
            let mut prev: Option<(usize, u8)> = None;
            let mut p = r;
            while p < n {
                if crib_map[p] != NONE {
                    if let Some((i1, p1)) = prev {
                        pt_chains[n_chains] = (i1, p, p1, crib_map[p]);
                        n_chains += 1;
                    }
                    prev = Some((p, crib_map[p]));
                }
                p += l;
            }
        }
    }

    // Precompute `valid_at[start]` bitmask (bit `c` set iff column `c` placed at `start` satisfies
    // all constraints internal to that single column/slice!)
    let mut valid_at = [0u16; 105];
    for c in 0..w {
        let clen = if c < rem { full_rows + 1 } else { full_rows };
        let mut any_ok = false;
        for start in 0..=(n - clen) {
            let mut ok = true;
            if !ct_autokey {
                // 1) Direct y[ipt] == enc(P[ipt], P[ipt-L]) check!
                for r in 0..clen {
                    let (ipt, ict) = if is_inv { (start + r, r * w + c) } else { (r * w + c, start + r) };
                    let req = y_direct_req[ipt];
                    if req != NONE {
                        let cv = ct[ict];
                        if cv != WILD && cv != req {
                            ok = false;
                            break;
                        }
                    }
                }
                // 2) Multi-step PT chains completely contained inside this column/slice!
                if ok {
                    if is_inv {
                        let s_end = start + clen;
                        for &(i1, i2, p1, p2) in &pt_chains[..n_chains] {
                            if i1 + l >= start && i2 < s_end {
                                let mut x = p1;
                                let mut q = i1 + l;
                                let mut hw = false;
                                while q <= i2 {
                                    let cv = ct[(q - start) * w + c];
                                    if cv == WILD {
                                        hw = true;
                                        break;
                                    }
                                    x = dec_m(cv, x, mode, m);
                                    q += l;
                                }
                                if !hw && x != p2 {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    } else if l % w == 0 {
                        for &(i1, i2, p1, p2) in &pt_chains[..n_chains] {
                            if (i2 % w) == c {
                                let mut x = p1;
                                let mut q = i1 + l;
                                let mut hw = false;
                                while q <= i2 {
                                    let cv = ct[start + (q / w)];
                                    if cv == WILD {
                                        hw = true;
                                        break;
                                    }
                                    x = dec_m(cv, x, mode, m);
                                    q += l;
                                }
                                if !hw && x != p2 {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            } else {
                // CT-autokey internal pair checks!
                if is_inv {
                    let s_end = start + clen;
                    for &(pos, pv) in cribs {
                        if pos >= l && pos - l >= start && pos < s_end {
                            let c_cur = ct[(pos - start) * w + c];
                            let c_prv = ct[(pos - l - start) * w + c];
                            if c_cur != WILD && c_prv != WILD && c_cur != enc_m(pv, c_prv, mode, m)
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                } else if l % w == 0 {
                    for &(pos, pv) in cribs {
                        if pos >= l && (pos % w) == c {
                            let c_cur = ct[start + (pos / w)];
                            let c_prv = ct[start + ((pos - l) / w)];
                            if c_cur != WILD && c_prv != WILD && c_cur != enc_m(pv, c_prv, mode, m)
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if ok {
                any_ok = true;
                valid_at[start] |= 1u16 << c;
            }
        }
        if !any_ok {
            return SolveOut {
                routes: 0,
                nodes: 0,
                capped: false,
                witness: None,
            };
        }
    }

    // Zero-allocation stack structures for `Sub -> Trans` DFS over `patterns`
    #[derive(Clone, Copy)]
    struct CtCheck {
        pos: u8,
        prev: u8,
        pv: u8,
    }
    #[derive(Clone, Copy)]
    struct PtChain {
        i1: u8,
        i2: u8,
        p1: u8,
        p2: u8,
    }

    struct StCtx<'a> {
        ct: &'a [u8],
        wild_pos: Option<usize>,
        cribs: &'a [(usize, u8)],
        w: usize,
        full_rows: usize,
        rem: usize,
        l: usize,
        mode: u8,
        ct_autokey: bool,
        is_inv: bool,
        m: u8,
        pat: u16,
        long_cols_mask: u16,
        short_cols_mask: u16,
        starts: [usize; 16],
        lens: [usize; 16],
        unit_order: [usize; 16],
        allowed_targets: [u16; 16],
        active_len: usize,
        leaf_mult: u64,
        ct_checks: [CtCheck; 24],
        ct_range: [(u8, u8); 16],
        pt_ch_arr: [PtChain; 24],
        pt_range: [(u8, u8); 16],
        y_val: [u8; 104],
        assigned: [u8; 16], // assigned[rank] = col
        nodes: u64,
        cap: u64,
        capped: bool,
        routes: u64,
        witness: Option<(u8, Vec<usize>, Vec<u8>)>,
    }

    fn dfs_st(cx: &mut StCtx, step: usize, target_used: u16) {
        if cx.capped {
            return;
        }
        if cx.nodes >= cx.cap {
            cx.capped = true;
            return;
        }
        cx.nodes += 1;
        if step == cx.active_len {
            let mut pi = [0usize; 16];
            let mut used_cols = 0u16;
            for rk in 0..cx.w {
                if cx.assigned[rk] != NONE {
                    used_cols |= 1u16 << cx.assigned[rk];
                }
            }
            let mut rem_l = cx.long_cols_mask & !used_cols;
            let mut rem_s = cx.short_cols_mask & !used_cols;
            for rk in 0..cx.w {
                if cx.assigned[rk] != NONE {
                    pi[rk] = cx.assigned[rk] as usize;
                } else if ((cx.pat >> rk) & 1) != 0 {
                    let c = rem_l.trailing_zeros() as usize;
                    rem_l &= rem_l - 1;
                    pi[rk] = c;
                } else {
                    let c = rem_s.trailing_zeros() as usize;
                    rem_s &= rem_s - 1;
                    pi[rk] = c;
                }
            }
            if let Some((fill, pr)) = check_route_with_wild(
                cx.ct,
                cx.wild_pos,
                cx.cribs,
                cx.w,
                &pi[..cx.w],
                cx.l,
                cx.mode,
                cx.ct_autokey,
                false,
                cx.is_inv,
                cx.m,
            ) {
                cx.routes += cx.leaf_mult;
                if cx.witness.is_none() {
                    cx.witness = Some((fill, pi[..cx.w].to_vec(), pr));
                }
            }
            return;
        }

        let u = cx.unit_order[step];
        let ulen = if !cx.is_inv {
            if u < cx.rem {
                cx.full_rows + 1
            } else {
                cx.full_rows
            }
        } else {
            cx.lens[u]
        };

        let mut mask = cx.allowed_targets[step] & !target_used;
        while mask != 0 {
            let t = mask.trailing_zeros() as usize;
            mask &= mask - 1;

            if !cx.is_inv {
                let base = cx.starts[t];
                for r in 0..ulen {
                    cx.y_val[r * cx.w + u] = cx.ct[base + r];
                }
            } else {
                let base = cx.starts[u];
                for r in 0..ulen {
                    cx.y_val[base + r] = cx.ct[r * cx.w + t];
                }
            }

            let mut ok = true;
            if cx.ct_autokey {
                let (b, e) = cx.ct_range[step];
                for chk in &cx.ct_checks[b as usize..e as usize] {
                    let yp = cx.y_val[chk.pos as usize];
                    let yprev = cx.y_val[chk.prev as usize];
                    if yp != WILD && yprev != WILD && yp != enc_m(chk.pv, yprev, cx.mode, cx.m) {
                        ok = false;
                        break;
                    }
                }
            } else {
                let (b, e) = cx.pt_range[step];
                for chn in &cx.pt_ch_arr[b as usize..e as usize] {
                    let mut x = chn.p1;
                    let mut q = chn.i1 as usize + cx.l;
                    let i2 = chn.i2 as usize;
                    let mut hw = false;
                    while q <= i2 {
                        let yq = cx.y_val[q];
                        if yq == WILD {
                            hw = true;
                            break;
                        }
                        x = dec_m(yq, x, cx.mode, cx.m);
                        q += cx.l;
                    }
                    if !hw && x != chn.p2 {
                        ok = false;
                        break;
                    }
                }
            }

            if ok {
                let rk = if !cx.is_inv { t } else { u };
                let col = if !cx.is_inv { u } else { t };
                cx.assigned[rk] = col as u8;
                dfs_st(cx, step + 1, target_used | (1u16 << t));
                cx.assigned[rk] = NONE;
                if cx.capped {
                    return;
                }
            }
        }
    }

    let mut total_nodes = 0u64;
    let mut total_routes = 0u64;
    let mut witness: Option<(u8, Vec<usize>, Vec<u8>)> = None;

    for &pat in patterns {
        let mut starts = [0usize; 16];
        let mut lens = [0usize; 16];
        let mut cur = 0usize;
        let mut possible = true;
        for rk in 0..w {
            starts[rk] = cur;
            let lg = ((pat >> rk) & 1) != 0;
            lens[rk] = if lg { full_rows + 1 } else { full_rows };
            let lm = if lg { long_cols_mask } else { short_cols_mask };
            if (valid_at[cur] & lm) == 0 {
                possible = false;
                break;
            }
            cur += lens[rk];
        }
        if !possible {
            continue;
        }

        // Compute allowed target bitmask `u_allowed[u]` for each unit `u in 0..w`!
        let mut u_allowed = [0u16; 16];
        let mut unit_is_long = [false; 16];
        let mut pos_to_unit = [0u8; 104];

        if !is_inv {
            for c in 0..w {
                let is_lg = c < rem;
                unit_is_long[c] = is_lg;
                let clen = if is_lg { full_rows + 1 } else { full_rows };
                for r in 0..clen {
                    pos_to_unit[r * w + c] = c as u8;
                }
                let mut rmask = 0u16;
                for rk in 0..w {
                    if (((pat >> rk) & 1) != 0) == is_lg && ((valid_at[starts[rk]] >> c) & 1) != 0 {
                        rmask |= 1u16 << rk;
                    }
                }
                if rmask == 0 {
                    possible = false;
                    break;
                }
                u_allowed[c] = rmask;
            }
        } else {
            for rk in 0..w {
                let is_lg = ((pat >> rk) & 1) != 0;
                unit_is_long[rk] = is_lg;
                let st = starts[rk];
                for r in 0..lens[rk] {
                    pos_to_unit[st + r] = rk as u8;
                }
                let lm = if is_lg { long_cols_mask } else { short_cols_mask };
                let cmask = valid_at[st] & lm;
                if cmask == 0 {
                    possible = false;
                    break;
                }
                u_allowed[rk] = cmask;
            }
        }
        if !possible {
            continue;
        }

        // Build chain unit masks & unit_touched on stack
        let mut chain_umasks = [0u16; 24];
        let mut unit_touched = 0u16;
        if ct_autokey {
            for &(pos, _) in cribs {
                unit_touched |= 1u16 << pos_to_unit[pos];
                if pos >= l {
                    unit_touched |= 1u16 << pos_to_unit[pos - l];
                }
            }
        } else {
            for ci in 0..n_chains {
                let (i1, i2, _, _) = pt_chains[ci];
                let mut um = 0u16;
                let mut q = i1 + l;
                while q <= i2 {
                    um |= 1u16 << pos_to_unit[q];
                    q += l;
                }
                chain_umasks[ci] = um;
                unit_touched |= um;
            }
            for &(pos, _) in cribs {
                unit_touched |= 1u16 << pos_to_unit[pos];
            }
        }

        // Order active units (`unit_touched` bits) first using MRV (`u_allowed.count_ones()`) + immediate chain completions!
        let mut unit_order = [0usize; 16];
        let mut allowed_targets = [0u16; 16];
        let mut rem_active = unit_touched;
        let mut placed_mask = 0u16;
        let mut active_len = 0usize;

        while rem_active != 0 {
            let mut m_iter = rem_active;
            let mut best_u = 0usize;
            let mut best_key = (usize::MAX, 0usize, 0usize, 0usize); // min_cand (only when <= 2), max complete_1, max complete_2, min_cand_tie
            let mut first = true;
            while m_iter != 0 {
                let u = m_iter.trailing_zeros() as usize;
                m_iter &= m_iter - 1;
                let ubit = 1u16 << u;
                let n_cand = u_allowed[u].count_ones() as usize;
                let (mut c1, mut c2) = (0usize, 0usize);
                if ct_autokey {
                    for &(pos, _) in cribs {
                        if pos >= l {
                            let mr = (1u16 << pos_to_unit[pos]) | (1u16 << pos_to_unit[pos - l]);
                            if (mr & ubit) != 0 {
                                let unp = mr & !placed_mask;
                                if unp == ubit {
                                    c1 += 1;
                                } else {
                                    c2 += 1;
                                }
                            }
                        }
                    }
                } else {
                    for &cm in &chain_umasks[..n_chains] {
                        let unp = cm & !placed_mask;
                        if (unp & ubit) != 0 {
                            match unp.count_ones() {
                                1 => c1 += 1,
                                2 => c2 += 1,
                                _ => {}
                            }
                        }
                    }
                }
                // If n_cand == 1 (deterministic forced assignment!), ALWAYS pick it immediately!
                let forced_prio = if n_cand <= 1 {
                    0
                } else if c1 > 0 {
                    1
                } else if n_cand <= 3 {
                    2
                } else {
                    3
                };
                let cand_key = (forced_prio, usize::MAX - c1, usize::MAX - c2, n_cand);
                if first || cand_key < best_key {
                    best_key = cand_key;
                    best_u = u;
                    first = false;
                }
            }
            rem_active &= !(1u16 << best_u);
            placed_mask |= 1u16 << best_u;
            unit_order[active_len] = best_u;
            allowed_targets[active_len] = u_allowed[best_u];
            active_len += 1;
        }

        // Wait: what if an UNTOUCHED unit `u` has restricted `u_allowed[u]`?
        // Untouched units touch ZERO cribs and ZERO chain slots, so `valid_at` for an untouched unit is ALWAYS ALL 1s!
        // Thus untouched units have ZERO restrictions and factor cleanly as `FACT[rem - used_long] * FACT[(w - rem) - used_short]`!
        let mut used_long = 0usize;
        let mut used_short = 0usize;
        let mut unit_step = [w; 16];
        for s in 0..active_len {
            let u = unit_order[s];
            unit_step[u] = s;
            if unit_is_long[u] {
                used_long += 1;
            } else {
                used_short += 1;
            }
        }
        let leaf_mult = FACT[rem - used_long] * FACT[(w - rem) - used_short];

        // Pack triggered multi-unit checks flat on stack (zero Vec allocations!)
        let mut ct_checks = [CtCheck { pos: 0, prev: 0, pv: 0 }; 24];
        let mut ct_range = [(0u8, 0u8); 16];
        let mut pt_ch_arr = [PtChain { i1: 0, i2: 0, p1: 0, p2: 0 }; 24];
        let mut pt_range = [(0u8, 0u8); 16];

        if ct_autokey {
            let mut trig_of = [255u8; 24];
            for (ci, &(pos, _)) in cribs.iter().enumerate() {
                if pos >= l {
                    let u1 = pos_to_unit[pos] as usize;
                    let u2 = pos_to_unit[pos - l] as usize;
                    if u1 != u2 {
                        trig_of[ci] = unit_step[u1].max(unit_step[u2]) as u8;
                    }
                }
            }
            let mut cur_i = 0u8;
            for s in 0..active_len {
                let b = cur_i;
                for (ci, &(pos, pv)) in cribs.iter().enumerate() {
                    if trig_of[ci] == s as u8 {
                        ct_checks[cur_i as usize] = CtCheck {
                            pos: pos as u8,
                            prev: (pos - l) as u8,
                            pv,
                        };
                        cur_i += 1;
                    }
                }
                ct_range[s] = (b, cur_i);
            }
        } else {
            let mut trig_of = [255u8; 24];
            for ci in 0..n_chains {
                let um = chain_umasks[ci];
                // Single-unit chains were ALREADY checked in `valid_at`! Only trigger multi-unit chains (or if WILD might be involved, re-verified at leaf anyway)
                if um.count_ones() >= 2 {
                    let mut m_it = um;
                    let mut tr = 0usize;
                    while m_it != 0 {
                        let u = m_it.trailing_zeros() as usize;
                        m_it &= m_it - 1;
                        if unit_step[u] > tr {
                            tr = unit_step[u];
                        }
                    }
                    trig_of[ci] = tr as u8;
                }
            }
            let mut cur_i = 0u8;
            for s in 0..active_len {
                let b = cur_i;
                for ci in 0..n_chains {
                    if trig_of[ci] == s as u8 {
                        let (i1, i2, p1, p2) = pt_chains[ci];
                        pt_ch_arr[cur_i as usize] = PtChain {
                            i1: i1 as u8,
                            i2: i2 as u8,
                            p1,
                            p2,
                        };
                        cur_i += 1;
                    }
                }
                pt_range[s] = (b, cur_i);
            }
        }

        let mut cx = StCtx {
            ct,
            wild_pos,
            cribs,
            w,
            full_rows,
            rem,
            l,
            mode,
            ct_autokey,
            is_inv,
            m,
            pat,
            long_cols_mask,
            short_cols_mask,
            starts,
            lens,
            unit_order,
            allowed_targets,
            active_len,
            leaf_mult,
            ct_checks,
            ct_range,
            pt_ch_arr,
            pt_range,
            y_val: [NONE; 104],
            assigned: [NONE; 16],
            nodes: 0,
            cap: node_cap.saturating_sub(total_nodes),
            capped: false,
            routes: 0,
            witness: None,
        };
        dfs_st(&mut cx, 0, 0);
        total_nodes += cx.nodes;
        total_routes += cx.routes;
        if witness.is_none() && cx.witness.is_some() {
            witness = cx.witness;
        }
        if cx.capped || total_nodes >= node_cap {
            return SolveOut {
                routes: total_routes,
                nodes: total_nodes,
                capped: true,
                witness,
            };
        }
    }

    SolveOut {
        routes: total_routes,
        nodes: total_nodes,
        capped: false,
        witness,
    }
}

fn build_variants(
    ct_std: &[u8],
    crib_words: &[(i32, Vec<u8>)],
    kinds: &[String],
) -> Vec<Variant> {
    let n = ct_std.len();
    let total_cribs: usize = crib_words.iter().map(|(_, w)| w.len()).sum();
    let shift_convs = |d: i32| -> [[i32; 2]; 3] { [[0, 0], [0, d], [d, d]] };

    let make_cribs = |len: usize, shifts: [i32; 2], drop_idx: i32| -> Option<Vec<(usize, u8)>> {
        let mut out = Vec::with_capacity(total_cribs);
        let mut idx = 0i32;
        for (wi, (start, word)) in crib_words.iter().enumerate() {
            for (o, &ch) in word.iter().enumerate() {
                let pos = start + shifts[wi] + o as i32;
                if pos < 0 || pos as usize >= len {
                    return None;
                }
                if idx != drop_idx {
                    out.push((pos as usize, ch));
                }
                idx += 1;
            }
        }
        Some(out)
    };

    let mut vars = Vec::new();
    for k in kinds {
        match k.as_str() {
            "base" => {
                vars.push(Variant {
                    kind: "base",
                    x: -1,
                    shifts: [0, 0],
                    drop_idx: -1,
                    ct_std: ct_std.to_vec(),
                    wild_pos: None,
                    cribs_std: make_cribs(n, [0, 0], -1).unwrap(),
                });
            }
            "ct_sub" => {
                for x in 0..n {
                    let mut c = ct_std.to_vec();
                    c[x] = WILD;
                    vars.push(Variant {
                        kind: "ct_sub",
                        x: x as i32,
                        shifts: [0, 0],
                        drop_idx: -1,
                        ct_std: c,
                        wild_pos: Some(x),
                        cribs_std: make_cribs(n, [0, 0], -1).unwrap(),
                    });
                }
            }
            "pt_sub" => {
                for d in 0..(total_cribs as i32) {
                    vars.push(Variant {
                        kind: "pt_sub",
                        x: -1,
                        shifts: [0, 0],
                        drop_idx: d,
                        ct_std: ct_std.to_vec(),
                        wild_pos: None,
                        cribs_std: make_cribs(n, [0, 0], d).unwrap(),
                    });
                }
            }
            "del" => {
                for x in 0..=n {
                    let mut c = ct_std.to_vec();
                    c.insert(x, WILD);
                    for sh in shift_convs(1) {
                        if let Some(cr) = make_cribs(n + 1, sh, -1) {
                            vars.push(Variant {
                                kind: "del",
                                x: x as i32,
                                shifts: sh,
                                drop_idx: -1,
                                ct_std: c.clone(),
                                wild_pos: Some(x),
                                cribs_std: cr,
                            });
                        }
                    }
                }
            }
            "ins" => {
                for x in 0..n {
                    let mut c = ct_std.to_vec();
                    c.remove(x);
                    for sh in shift_convs(-1) {
                        if let Some(cr) = make_cribs(n - 1, sh, -1) {
                            vars.push(Variant {
                                kind: "ins",
                                x: x as i32,
                                shifts: sh,
                                drop_idx: -1,
                                ct_std: c.clone(),
                                wild_pos: None,
                                cribs_std: cr,
                            });
                        }
                    }
                }
            }
            _ => panic!("Unknown kind {}", k),
        }
    }
    vars
}

fn next_perm_usize(a: &mut [usize]) -> bool {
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

fn run_small_modulus_oracle() -> (usize, usize) {
    let m = 5u8;
    let ct_base: Vec<u8> = vec![3, 1, 4, 1, 0, 2, 4, 3, 0, 1, 2, 3, 4, 0, 2, 1, 4];
    let cribs_base: Vec<(i32, Vec<u8>)> = vec![(3, vec![1, 4, 0, 2]), (11, vec![3, 0, 4, 1])];
    let kinds = vec![
        "base".to_string(),
        "ct_sub".to_string(),
        "pt_sub".to_string(),
        "del".to_string(),
        "ins".to_string(),
    ];
    let all_vars = build_variants(&ct_base, &cribs_base, &kinds);

    let mut test_vars = Vec::new();
    for v in &all_vars {
        let keep = match v.kind {
            "base" => true,
            "ct_sub" => matches!(v.x, 0 | 4 | 7 | 12 | 16),
            "pt_sub" => matches!(v.drop_idx, 0 | 3 | 5 | 7),
            "del" => matches!(v.x, 0 | 5 | 11 | 17),
            "ins" => matches!(v.x, 0 | 4 | 10 | 16),
            _ => false,
        };
        if keep {
            test_vars.push(v.clone());
        }
    }

    let w = 4usize;
    let mut total_checks = 0usize;

    for v in &test_vars {
        let n = v.ct_std.len();
        let pats = gen_length_patterns(w, n % w);
        for l in 1..=3 {
            for mode in 0..3u8 {
                for ct_ak in [false, true] {
                    for sub_on_ct in [false, true] {
                        for is_inv in [false, true] {
                            total_checks += 1;
                            let fast = solve_autokey_col_with_wild(
                                &v.ct_std,
                                v.wild_pos,
                                &v.cribs_std,
                                w,
                                l,
                                mode,
                                ct_ak,
                                sub_on_ct,
                                is_inv,
                                m,
                                &pats,
                                50_000_000,
                            );
                            assert!(!fast.capped);

                            let mut bf_routes = 0u64;
                            let mut pi = [0usize, 1, 2, 3];
                            loop {
                                if check_route_with_wild(
                                    &v.ct_std,
                                    v.wild_pos,
                                    &v.cribs_std,
                                    w,
                                    &pi,
                                    l,
                                    mode,
                                    ct_ak,
                                    sub_on_ct,
                                    is_inv,
                                    m,
                                )
                                .is_some()
                                {
                                    bf_routes += 1;
                                }
                                if !next_perm_usize(&mut pi) {
                                    break;
                                }
                            }
                            assert_eq!(
                                fast.routes, bf_routes,
                                "Oracle mismatch on kind={} x={} l={} mode={} ct_ak={} sub_ct={} inv={}: fast={} vs bf={}",
                                v.kind, v.x, l, mode, ct_ak, sub_on_ct, is_inv, fast.routes, bf_routes
                            );
                        }
                    }
                }
            }
        }
    }
    (total_checks, 0)
}

struct TaskSummary {
    label: String,
    elapsed_sec: f64,
    cells: BTreeMap<(String, usize, usize), CellAgg>,
    solutions: Vec<SolutionRecord>,
}

fn run_task_sweep(
    label: &str,
    ct_std: &[u8],
    crib_words: &[(i32, Vec<u8>)],
    alpha_imaps: &[[u8; 26]],
    kinds: &[String],
    w_min: usize,
    w_max_err: usize,
    w_max_base: usize,
    l_min: usize,
    l_max: usize,
    node_cap: u64,
    max_sols: usize,
    threads: usize,
) -> TaskSummary {
    let t0 = Instant::now();
    let variants = build_variants(ct_std, crib_words, kinds);

    let mut pat_cache: BTreeMap<(usize, usize), Vec<u16>> = BTreeMap::new();
    for len in [ct_std.len().saturating_sub(1), ct_std.len(), ct_std.len() + 1] {
        for w in w_min..=w_max_base.max(w_max_err) {
            pat_cache.insert((w, len % w), gen_length_patterns(w, len % w));
        }
    }

    let mut units: Vec<(usize, usize)> = Vec::new();
    for (vi, v) in variants.iter().enumerate() {
        let hi_w = if v.kind == "base" { w_max_base } else { w_max_err };
        for w in w_min..=hi_w {
            units.push((vi, w));
        }
    }

    let next_u = AtomicUsize::new(0);
    let variants_ref = &variants;
    let units_ref = &units;
    let pat_ref = &pat_cache;

    let thread_outs: Vec<(BTreeMap<(String, usize, usize), CellAgg>, Vec<SolutionRecord>)> =
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                let next_ref = &next_u;
                handles.push(s.spawn(move || {
                    let mut loc_cells: BTreeMap<(String, usize, usize), CellAgg> = BTreeMap::new();
                    let mut loc_sols: Vec<SolutionRecord> = Vec::new();
                    let mut ct_mapped = [0u8; 104];
                    let mut cribs_mapped: Vec<(usize, u8)> = Vec::with_capacity(26);

                    loop {
                        let ui = next_ref.fetch_add(1, Ordering::Relaxed);
                        if ui >= units_ref.len() {
                            break;
                        }
                        if ui > 0 && ui % 1000 == 0 {
                            eprintln!("    progress: {}/{} units ({:.1}s)", ui, units_ref.len(), t0.elapsed().as_secs_f64());
                        }
                        let (vi, w) = units_ref[ui];
                        let v = &variants_ref[vi];
                        let n = v.ct_std.len();
                        let pats = pat_ref.get(&(w, n % w)).unwrap();

                        for (ai, imap) in alpha_imaps.iter().enumerate() {
                            for i in 0..n {
                                let ch = v.ct_std[i];
                                ct_mapped[i] = if ch == WILD { WILD } else { imap[ch as usize] };
                            }
                            cribs_mapped.clear();
                            for &(pos, pch) in &v.cribs_std {
                                cribs_mapped.push((pos, imap[pch as usize]));
                            }

                            for l in l_min..=l_max {
                                let cell = loc_cells
                                    .entry((v.kind.to_string(), w, l))
                                    .or_default();
                                for mode in 0..3u8 {
                                    for ct_ak in [false, true] {
                                        for sub_on_ct in [false, true] {
                                            for is_inv in [false, true] {
                                                let out = solve_autokey_col_with_wild(
                                                    &ct_mapped[..n],
                                                    v.wild_pos,
                                                    &cribs_mapped,
                                                    w,
                                                    l,
                                                    mode,
                                                    ct_ak,
                                                    sub_on_ct,
                                                    is_inv,
                                                    26,
                                                    pats,
                                                    node_cap,
                                                );
                                                cell.jobs += 1;
                                                cell.nodes += out.nodes;
                                                if out.capped {
                                                    cell.capped_jobs += 1;
                                                }
                                                if out.routes > 0 {
                                                    cell.jobs_with_sol += 1;
                                                    cell.total_routes += out.routes;
                                                    if loc_sols.len() < max_sols {
                                                        if let Some((fill, pi, pr)) = out.witness {
                                                            loc_sols.push(SolutionRecord {
                                                                var_idx: vi,
                                                                kind: v.kind,
                                                                x: v.x,
                                                                shifts: v.shifts,
                                                                drop_idx: v.drop_idx,
                                                                w,
                                                                l,
                                                                alpha_idx: ai,
                                                                mode,
                                                                ct_autokey: ct_ak,
                                                                sub_on_ct,
                                                                is_inv,
                                                                route_count: out.routes,
                                                                wild_fill_alpha_idx: fill,
                                                                pi,
                                                                primer: pr,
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
                    }
                    (loc_cells, loc_sols)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

    let mut grand_cells: BTreeMap<(String, usize, usize), CellAgg> = BTreeMap::new();
    let mut all_sols: Vec<SolutionRecord> = Vec::new();
    for (lc, ls) in thread_outs {
        for (k, v) in lc {
            let e = grand_cells.entry(k).or_default();
            e.jobs += v.jobs;
            e.jobs_with_sol += v.jobs_with_sol;
            e.total_routes += v.total_routes;
            e.capped_jobs += v.capped_jobs;
            e.nodes += v.nodes;
        }
        all_sols.extend(ls);
    }
    all_sols.sort_by_key(|s| {
        (
            s.var_idx,
            s.w,
            s.l,
            s.alpha_idx,
            s.mode,
            s.ct_autokey,
            s.sub_on_ct,
            s.is_inv,
        )
    });
    if all_sols.len() > max_sols {
        all_sols.truncate(max_sols);
    }

    TaskSummary {
        label: label.to_string(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
        cells: grand_cells,
        solutions: all_sols,
    }
}

fn fmt_task_json(ts: &TaskSummary) -> String {
    let mut cell_strs = Vec::new();
    let (mut tot_jobs, mut tot_jws, mut tot_routes, mut tot_cap, mut tot_nodes) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    for ((kind, w, l), c) in &ts.cells {
        tot_jobs += c.jobs;
        tot_jws += c.jobs_with_sol;
        tot_routes += c.total_routes;
        tot_cap += c.capped_jobs;
        tot_nodes += c.nodes;
        cell_strs.push(format!(
            "{{\"kind\":\"{}\",\"w\":{},\"l\":{},\"jobs\":{},\"jobs_with_sol\":{},\"total_routes\":{},\"capped\":{},\"nodes\":{}}}",
            kind, w, l, c.jobs, c.jobs_with_sol, c.total_routes, c.capped_jobs, c.nodes
        ));
    }
    let mut sol_strs = Vec::new();
    for s in &ts.solutions {
        sol_strs.push(format!(
            "{{\"kind\":\"{}\",\"x\":{},\"shifts\":[{},{}],\"drop_idx\":{},\"w\":{},\"l\":{},\"alpha_idx\":{},\"mode\":{},\"ct_autokey\":{},\"sub_on_ct\":{},\"is_inv\":{},\"route_count\":{},\"wild_fill_alpha_idx\":{},\"pi\":{:?},\"primer\":{:?}}}",
            s.kind, s.x, s.shifts[0], s.shifts[1], s.drop_idx, s.w, s.l, s.alpha_idx, s.mode, s.ct_autokey, s.sub_on_ct, s.is_inv, s.route_count, s.wild_fill_alpha_idx, s.pi, s.primer
        ));
    }
    format!(
        "{{\"label\":\"{}\",\"elapsed_sec\":{:.4},\"totals\":{{\"jobs\":{},\"jobs_with_sol\":{},\"total_routes\":{},\"capped\":{},\"nodes\":{}}},\"cells\":[{}],\"solutions\":[{}]}}",
        ts.label,
        ts.elapsed_sec,
        tot_jobs,
        tot_jws,
        tot_routes,
        tot_cap,
        tot_nodes,
        cell_strs.join(","),
        sol_strs.join(",")
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(
        args.len() == 3,
        "Usage: ct_error_autokey_solver <tasks_txt> <out_json>"
    );

    eprintln!("Running small-modulus (M=5) exhaustive brute-force oracle across all 5 error kinds...");
    let (orc_checks, orc_disc) = run_small_modulus_oracle();
    assert_eq!(orc_disc, 0);
    eprintln!(
        "  Small-modulus oracle PASSED ({} checks, 0 discrepancies)!",
        orc_checks
    );

    let raw = fs::read_to_string(&args[1]).expect("read tasks_txt");
    let mut threads = 4usize;
    let mut node_cap = 100_000_000u64;
    let mut max_sols = 5000usize;
    let mut alpha_imaps: Vec<[u8; 26]> = Vec::new();
    let mut crib_words: Vec<(i32, Vec<u8>)> = Vec::new();
    struct TaskReq {
        label: String,
        kinds: Vec<String>,
        wmin: usize,
        wmax_err: usize,
        wmax_base: usize,
        lmin: usize,
        lmax: usize,
        ct_std: Vec<u8>,
    }
    let mut reqs: Vec<TaskReq> = Vec::new();

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "THREADS" => threads = parts[1].parse().unwrap(),
            "CAP" => node_cap = parts[1].parse().unwrap(),
            "MAXSOL" => max_sols = parts[1].parse().unwrap(),
            "ALPHABET" => {
                let s = parts[1];
                assert_eq!(s.len(), 26);
                let mut imap = [0u8; 26];
                for (i, b) in s.bytes().enumerate() {
                    imap[(b - b'A') as usize] = i as u8;
                }
                alpha_imaps.push(imap);
            }
            "CRIB_WORDS" => {
                crib_words = parts[1]
                    .split(',')
                    .map(|cw| {
                        let (st, w) = cw.split_once(':').unwrap();
                        (
                            st.parse().unwrap(),
                            w.bytes().map(|b| b - b'A').collect::<Vec<u8>>(),
                        )
                    })
                    .collect();
            }
            "TASK" => {
                reqs.push(TaskReq {
                    label: parts[1].to_string(),
                    kinds: parts[2].split(',').map(|s| s.to_string()).collect(),
                    wmin: parts[3].parse().unwrap(),
                    wmax_err: parts[4].parse().unwrap(),
                    wmax_base: parts[5].parse().unwrap(),
                    lmin: parts[6].parse().unwrap(),
                    lmax: parts[7].parse().unwrap(),
                    ct_std: parts[8].bytes().map(|b| b - b'A').collect(),
                });
            }
            _ => panic!("Unknown directive {}", parts[0]),
        }
    }

    let mut out_tasks = Vec::new();
    for (idx, r) in reqs.iter().enumerate() {
        eprintln!(
            "[{}/{}] Running '{}' (kinds={:?}, w_err={}..={}, w_base={}..={}, L={}..={})...",
            idx + 1,
            reqs.len(),
            r.label,
            r.kinds,
            r.wmin,
            r.wmax_err,
            r.wmin,
            r.wmax_base,
            r.lmin,
            r.lmax
        );
        let ts = run_task_sweep(
            &r.label,
            &r.ct_std,
            &crib_words,
            &alpha_imaps,
            &r.kinds,
            r.wmin,
            r.wmax_err,
            r.wmax_base,
            r.lmin,
            r.lmax,
            node_cap,
            max_sols,
            threads,
        );
        let tot_sols: u64 = ts.cells.values().map(|c| c.jobs_with_sol).sum();
        let tot_cap: u64 = ts.cells.values().map(|c| c.capped_jobs).sum();
        let tot_nodes: u64 = ts.cells.values().map(|c| c.nodes).sum();
        eprintln!(
            "  -> {:.2}s | nodes={} | jobs_with_sol={} | capped={}",
            ts.elapsed_sec, tot_nodes, tot_sols, tot_cap
        );
        out_tasks.push(fmt_task_json(&ts));
    }

    let json_str = format!(
        "{{\n  \"small_modulus_oracle\": {{\"checks\": {}, \"discrepancies\": {}, \"passed\": true}},\n  \"threads\": {},\n  \"tasks\": [\n    {}\n  ]\n}}\n",
        orc_checks,
        orc_disc,
        threads,
        out_tasks.join(",\n    ")
    );
    fs::write(&args[2], json_str).expect("write out_json");
}
