//! H281 Exact Scanner: Sculpture / Tableau / K0-Morse Primary-Source Running Keys
//! x Double Transposition across ALL 3 substitution layers (`RK_T1_T2`, middle sandwich
//! `T1_RK_T2`, `T1_T2_RK`), combining every thematic / K3-rotation transposition `tau` with
//! EVERY column permutation `pi in S_w` for widths `w = 2..max_w` (up to `14! = 87,178,291,200`
//! column orders) in both `fwd` and `inv` directions and both `tau`-first / `sigma`-first roles.
//!
//! Uses lossless Monotone Lattice-Edge Chain (`Phi1`) and 56-Vertex Ragged-Offset State-DAG
//! (`Phi2`) solvers (zero `2^w` bitmask DP), verified on every startup by a 960-case scattered
//! brute-force oracle (`k = 13` and `k = 24` cribs across `w = 2..5`).

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_W: usize = 14;
const MAX_CRIBS: usize = 24;
const MAX_EDGES: usize = 112; // max for N=97, w<=14 is 97 edges (at w=13), fits in u128!
const MAX_VERTS: usize = 64;  // max for N=97, w<=14 is 56 vertices (at w=13)
const MAX_SEGS: usize = 112;  // max distinct (offset, is_long) segments is 77 (at w=13)

#[derive(Clone, Copy)]
struct AlphabetMap {
    to_rank: [u8; 26],
    to_letter: [u8; 26],
}

impl AlphabetMap {
    fn new(s: &str) -> Self {
        let bytes: Vec<u8> = s.bytes().filter(|b| *b >= b'A' && *b <= b'Z').collect();
        assert_eq!(bytes.len(), 26);
        let mut to_rank = [0u8; 26];
        let mut to_letter = [0u8; 26];
        for (i, &b) in bytes.iter().enumerate() {
            let ch = b - b'A';
            to_rank[ch as usize] = i as u8;
            to_letter[i] = ch;
        }
        Self { to_rank, to_letter }
    }
}

/// General linear substitution model across (possibly heterogeneous) CT, PT, Key alphabets:
///   Encryption: `rank_C(C) = (sp * rank_P(P) + sk * rank_K(K)) mod 26`
///   Decryption: `rank_P(P) = (sp * (rank_C(C) - sk * rank_K(K))) mod 26`
#[derive(Clone)]
struct SubModel {
    label: String,
    enc_table: [[u8; 26]; 26],
    dec_table: [[u8; 26]; 26],
}

impl SubModel {
    fn build_20_models(alphas: &[AlphabetMap; 2]) -> Vec<Self> {
        let combos: [(usize, usize, usize); 5] = [
            (0, 0, 0),
            (1, 1, 1),
            (1, 0, 0),
            (1, 0, 1),
            (0, 1, 0),
        ];
        let mut out = Vec::with_capacity(20);
        for &(ac, ap, ak) in &combos {
            for &sp in &[1i32, -1i32] {
                for &sk in &[1i32, -1i32] {
                    let an = |x: usize| if x == 0 { "STD" } else { "KRY" };
                    let sn = |s: i32| if s > 0 { "+" } else { "-" };
                    let label = format!(
                        "C:{}_P:{}{}_K:{}{}_d0",
                        an(ac),
                        sn(sp),
                        an(ap),
                        sn(sk),
                        an(ak)
                    );
                    let mut enc_table = [[0u8; 26]; 26];
                    let mut dec_table = [[0u8; 26]; 26];
                    for p_ch in 0..26usize {
                        let rp = alphas[ap].to_rank[p_ch] as i32;
                        for k_ch in 0..26usize {
                            let rk = alphas[ak].to_rank[k_ch] as i32;
                            let rc = (sp * rp + sk * rk).rem_euclid(26) as usize;
                            let c_ch = alphas[ac].to_letter[rc];
                            enc_table[p_ch][k_ch] = c_ch;
                            dec_table[c_ch as usize][k_ch] = p_ch as u8;
                        }
                    }
                    for p_ch in 0..26usize {
                        for k_ch in 0..26usize {
                            let c_ch = enc_table[p_ch][k_ch] as usize;
                            assert_eq!(dec_table[c_ch][k_ch] as usize, p_ch);
                        }
                    }
                    out.push(SubModel {
                        label,
                        enc_table,
                        dec_table,
                    });
                }
            }
        }
        assert_eq!(out.len(), 20);
        out
    }
}

#[derive(Clone)]
struct StreamItem {
    name: String,
    stride: usize,
    data: Vec<u8>,
}

#[derive(Clone)]
struct FixedPerm {
    name: String,
    map_u_to_v: [usize; N],
}

#[derive(Clone, Copy)]
struct SegmentDef {
    off: usize,
    len: usize,
    is_long: bool,
    edges_mask: u128, // all lattice edges sharing this exact `(off, is_long)` slice
}

#[derive(Clone, Copy)]
struct LatticeEdge {
    start_a: usize,
    start_b: usize,
    end_a: usize,
    end_b: usize,
    is_long: bool,
    seg_id: usize,
    to_v: usize,
}

#[derive(Clone)]
struct WidthMeta {
    w: usize,
    q: usize,
    r: usize,
    n_short: usize,
    col_len: [usize; MAX_W],
    full_long_cols: u16,
    full_short_cols: u16,
    goal_v: usize,
    segments: Vec<SegmentDef>,
    long_seg_ids: Vec<usize>,
    short_seg_ids: Vec<usize>,
    edges: Vec<LatticeEdge>,
    edge_compat: [u128; MAX_EDGES],
    out_long_edge: [u8; MAX_VERTS],  // 255 if none
    out_short_edge: [u8; MAX_VERTS], // 255 if none
}

impl WidthMeta {
    fn new(w: usize) -> Self {
        let q = N / w;
        let r = N % w;
        let n_short = w - r;
        let mut col_len = [0usize; MAX_W];
        for (c, slot) in col_len.iter_mut().enumerate().take(w) {
            *slot = if c < r { q + 1 } else { q };
        }
        let full_long_cols: u16 = if r == 0 { 0 } else { (1u16 << r) - 1 };
        let full_short_cols: u16 = ((1u16 << w) - 1) ^ full_long_cols;

        let n_verts = (r + 1) * (n_short + 1);
        assert!(n_verts <= MAX_VERTS);
        let vid_of = |a: usize, b: usize| -> usize { a * (n_short + 1) + b };
        let goal_v = vid_of(r, n_short);

        let mut segments: Vec<SegmentDef> = Vec::new();
        let mut seg_lookup = std::collections::HashMap::<(usize, bool), usize>::new();
        let mut edges: Vec<LatticeEdge> = Vec::new();
        let mut out_long_edge = [255u8; MAX_VERTS];
        let mut out_short_edge = [255u8; MAX_VERTS];

        for a in 0..=r {
            for b in 0..=n_short {
                let u_vid = vid_of(a, b);
                let off = a * (q + 1) + b * q;
                if a < r {
                    let key = (off, true);
                    let sid = *seg_lookup.entry(key).or_insert_with(|| {
                        let id = segments.len();
                        segments.push(SegmentDef {
                            off,
                            len: q + 1,
                            is_long: true,
                            edges_mask: 0,
                        });
                        id
                    });
                    let eid = edges.len();
                    segments[sid].edges_mask |= 1u128 << eid;
                    out_long_edge[u_vid] = eid as u8;
                    edges.push(LatticeEdge {
                        start_a: a,
                        start_b: b,
                        end_a: a + 1,
                        end_b: b,
                        is_long: true,
                        seg_id: sid,
                        to_v: vid_of(a + 1, b),
                    });
                }
                if b < n_short {
                    let key = (off, false);
                    let sid = *seg_lookup.entry(key).or_insert_with(|| {
                        let id = segments.len();
                        segments.push(SegmentDef {
                            off,
                            len: q,
                            is_long: false,
                            edges_mask: 0,
                        });
                        id
                    });
                    let eid = edges.len();
                    segments[sid].edges_mask |= 1u128 << eid;
                    out_short_edge[u_vid] = eid as u8;
                    edges.push(LatticeEdge {
                        start_a: a,
                        start_b: b,
                        end_a: a,
                        end_b: b + 1,
                        is_long: false,
                        seg_id: sid,
                        to_v: vid_of(a, b + 1),
                    });
                }
            }
        }
        assert!(edges.len() <= MAX_EDGES);
        assert!(segments.len() <= MAX_SEGS);

        let mut edge_compat = [0u128; MAX_EDGES];
        for i in 0..edges.len() {
            let ei = edges[i];
            let mut mask = 0u128;
            for (j, ej) in edges.iter().enumerate() {
                if i == j {
                    continue;
                }
                let i_before_j = ei.end_a <= ej.start_a && ei.end_b <= ej.start_b;
                let j_before_i = ej.end_a <= ei.start_a && ej.end_b <= ei.start_b;
                if i_before_j || j_before_i {
                    mask |= 1u128 << j;
                }
            }
            edge_compat[i] = mask;
        }

        let long_seg_ids: Vec<usize> = (0..segments.len())
            .filter(|&s| segments[s].is_long)
            .collect();
        let short_seg_ids: Vec<usize> = (0..segments.len())
            .filter(|&s| !segments[s].is_long)
            .collect();

        Self {
            w,
            q,
            r,
            n_short,
            col_len,
            full_long_cols,
            full_short_cols,
            goal_v,
            segments,
            long_seg_ids,
            short_seg_ids,
            edges,
            edge_compat,
            out_long_edge,
            out_short_edge,
        }
    }
}

#[derive(Clone)]
struct CribLayoutForWidth {
    // For Phi1 (`B_full = T_fwd(A_partial)`): active columns (`cribs > 0`) sorted descending by crib count
    active_cols: Vec<usize>,
    active_col_is_long: Vec<bool>,
    active_col_cribs: Vec<Vec<(usize, usize)>>, // (row, slot_idx)
    // For Phi2 (`B_partial = T_fwd(A_full)`): per `seg_id`, list of `(row, slot_idx)`
    seg_cribs: Vec<Vec<(usize, usize)>>,
    active_seg_ids: Vec<usize>,
    // Up to 6 mutually separated high-density anchors; each anchor is a list of `seg_id`s covering it
    anchor_seg_ids: Vec<Vec<usize>>,
}

impl CribLayoutForWidth {
    fn build(positions: &[usize], wm: &WidthMeta) -> Self {
        let w = wm.w;
        let mut col_cribs = vec![Vec::new(); w];
        let mut slot_at_pos = [255usize; N];
        for (slot, &p) in positions.iter().enumerate() {
            col_cribs[p % w].push((p / w, slot));
            slot_at_pos[p] = slot;
        }

        let mut act: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
        act.sort_by_key(|&c| std::cmp::Reverse(col_cribs[c].len()));
        let active_col_is_long: Vec<bool> = act.iter().map(|&c| c < wm.r).collect();
        let active_col_cribs: Vec<Vec<(usize, usize)>> =
            act.iter().map(|&c| col_cribs[c].clone()).collect();

        let n_segs = wm.segments.len();
        let mut seg_cribs = vec![Vec::new(); n_segs];
        for (sid, seg) in wm.segments.iter().enumerate() {
            for row in 0..seg.len {
                let sl = slot_at_pos[seg.off + row];
                if sl != 255 {
                    seg_cribs[sid].push((row, sl));
                }
            }
        }
        let active_seg_ids: Vec<usize> = (0..n_segs)
            .filter(|&sid| !seg_cribs[sid].is_empty())
            .collect();

        // Choose up to 6 separated constrained positions ordered by minimum crib count across covering segments
        let sep = wm.q.max(4);
        let mut scored_pos: Vec<((usize, usize), usize)> = positions
            .iter()
            .map(|&p| {
                let mut min_c = usize::MAX;
                let mut sum_c = 0usize;
                for (sid, s) in wm.segments.iter().enumerate() {
                    if s.off <= p && p < s.off + s.len {
                        let c = seg_cribs[sid].len();
                        if c < min_c {
                            min_c = c;
                        }
                        sum_c += c;
                    }
                }
                ((min_c, sum_c), p)
            })
            .collect();
        scored_pos.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut chosen_anchors: Vec<usize> = Vec::new();
        for &(_, p) in &scored_pos {
            if chosen_anchors.is_empty() || chosen_anchors.iter().all(|&ap| ap.abs_diff(p) >= sep) {
                chosen_anchors.push(p);
                if chosen_anchors.len() == 6 {
                    break;
                }
            }
        }
        if chosen_anchors.is_empty() && !positions.is_empty() {
            chosen_anchors.push(positions[0]);
        }

        let mut anchor_seg_ids = Vec::with_capacity(chosen_anchors.len());
        for &anc in &chosen_anchors {
            let cov: Vec<usize> = (0..n_segs)
                .filter(|&sid| {
                    let s = wm.segments[sid];
                    s.off <= anc && anc < s.off + s.len
                })
                .collect();
            anchor_seg_ids.push(cov);
        }

        Self {
            active_cols: act,
            active_col_is_long,
            active_col_cribs,
            seg_cribs,
            active_seg_ids,
            anchor_seg_ids,
        }
    }
}

fn apply_fwd_col_chars(a: &[u8; N], w: usize, pi: &[usize]) -> [u8; N] {
    let q = N / w;
    let r = N % w;
    let mut out = [0u8; N];
    let mut pos = 0usize;
    for &c in pi.iter().take(w) {
        let clen = if c < r { q + 1 } else { q };
        for row in 0..clen {
            out[pos] = a[row * w + c];
            pos += 1;
        }
    }
    debug_assert_eq!(pos, N);
    out
}

/// Reconstruct full permutation `pi[0..w]` from a pairwise-comparable set of active lattice edges.
fn reconstruct_pi_from_chain(
    wm: &WidthMeta,
    active_cols: &[usize],
    assigned_edge: &[usize; MAX_W],
) -> Vec<usize> {
    let m = active_cols.len();
    let mut pairs: [(usize, usize); MAX_W] = [(0, 0); MAX_W];
    for ai in 0..m {
        pairs[ai] = (assigned_edge[ai], active_cols[ai]);
    }
    pairs[0..m].sort_by_key(|&(eid, _)| wm.edges[eid].start_a + wm.edges[eid].start_b);

    let mut is_active = [false; MAX_W];
    for &c in active_cols {
        is_active[c] = true;
    }
    let mut unused_long = [0usize; MAX_W];
    let mut nl = 0usize;
    for c in 0..wm.r {
        if !is_active[c] {
            unused_long[nl] = c;
            nl += 1;
        }
    }
    let mut unused_short = [0usize; MAX_W];
    let mut ns = 0usize;
    for c in wm.r..wm.w {
        if !is_active[c] {
            unused_short[ns] = c;
            ns += 1;
        }
    }

    let mut pi = Vec::with_capacity(wm.w);
    let mut il = 0usize;
    let mut is = 0usize;
    let mut cur_a = 0usize;
    let mut cur_b = 0usize;

    for &(eid, col) in &pairs[0..m] {
        let e = wm.edges[eid];
        while cur_a < e.start_a {
            pi.push(unused_long[il]);
            il += 1;
            cur_a += 1;
        }
        while cur_b < e.start_b {
            pi.push(unused_short[is]);
            is += 1;
            cur_b += 1;
        }
        pi.push(col);
        cur_a = e.end_a;
        cur_b = e.end_b;
    }
    while cur_a < wm.r {
        pi.push(unused_long[il]);
        il += 1;
        cur_a += 1;
    }
    while cur_b < wm.n_short {
        pi.push(unused_short[is]);
        is += 1;
        cur_b += 1;
    }
    debug_assert_eq!(pi.len(), wm.w);
    pi
}

/// Generalized `Phi1`: Does there exist `pi in S_w` such that `b_full == T_{w, pi}^fwd(a_partial)`?
/// Uses Monotone Lattice-Edge Chain backtracking over active columns ONLY (zero `2^w` DP).
fn solve_phi1_gen(
    a_vals: &[u8],
    b_full: &[u8; N],
    wm: &WidthMeta,
    layout: &CribLayoutForWidth,
) -> Option<Vec<usize>> {
    let m = layout.active_cols.len();
    let mut col_dom = [0u128; MAX_W];

    for ai in 0..m {
        let cribs = &layout.active_col_cribs[ai];
        let seg_list = if layout.active_col_is_long[ai] {
            &wm.long_seg_ids
        } else {
            &wm.short_seg_ids
        };
        let mut dom = 0u128;
        for &sid in seg_list {
            let off = wm.segments[sid].off;
            let mut ok = true;
            for &(row, slot) in cribs {
                if b_full[off + row] != a_vals[slot] {
                    ok = false;
                    break;
                }
            }
            if ok {
                dom |= wm.segments[sid].edges_mask;
            }
        }
        if dom == 0 {
            return None;
        }
        col_dom[ai] = dom;
    }

    fn dfs_chain(
        placed_mask: u16,
        m: usize,
        col_dom: &[u128; MAX_W],
        edge_compat: &[u128; MAX_EDGES],
        assigned: &mut [usize; MAX_W],
    ) -> bool {
        let full = (1u16 << m) - 1;
        if placed_mask == full {
            return true;
        }
        let mut best_ai = 0usize;
        let mut best_cnt = u32::MAX;
        let mut rem = (!placed_mask) & full;
        while rem != 0 {
            let ai = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let cnt = col_dom[ai].count_ones();
            if cnt < best_cnt {
                best_cnt = cnt;
                best_ai = ai;
                if cnt <= 1 {
                    break;
                }
            }
        }
        if best_cnt == 0 {
            return false;
        }

        let next_placed = placed_mask | (1u16 << best_ai);
        let rem_after = (!next_placed) & full;
        let mut cand = col_dom[best_ai];
        while cand != 0 {
            let eid = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let compat = edge_compat[eid];

            let mut next_dom = *col_dom;
            let mut wipe = false;
            let mut r = rem_after;
            while r != 0 {
                let nj = r.trailing_zeros() as usize;
                r &= r - 1;
                let nd = col_dom[nj] & compat;
                if nd == 0 {
                    wipe = true;
                    break;
                }
                next_dom[nj] = nd;
            }
            if !wipe {
                assigned[best_ai] = eid;
                if dfs_chain(next_placed, m, &next_dom, edge_compat, assigned) {
                    return true;
                }
            }
        }
        false
    }

    let mut assigned = [0usize; MAX_W];
    if !dfs_chain(0, m, &col_dom, &wm.edge_compat, &mut assigned) {
        return None;
    }
    Some(reconstruct_pi_from_chain(wm, &layout.active_cols, &assigned))
}

/// Generalized `Phi2`: Does there exist `pi in S_w` such that `b_partial == T_{w, pi}^fwd(a_full)`?
/// Uses up to 6 separated crib-density anchors + 56-vertex Ragged-Offset State-DAG with crib-free
/// edge bypass (zero `2^w` bitmask DP).
fn solve_phi2_gen(
    a_full: &[u8; N],
    b_vals: &[u8],
    wm: &WidthMeta,
    layout: &CribLayoutForWidth,
) -> Option<Vec<usize>> {
    let w = wm.w;

    // 1. Multi-anchor fast rejection
    for cov in &layout.anchor_seg_ids {
        let mut anchor_ok = false;
        'anc_lp: for &sid in cov {
            let seg = wm.segments[sid];
            let cribs = &layout.seg_cribs[sid];
            let (c_start, c_end) = if seg.is_long { (0, wm.r) } else { (wm.r, w) };
            for c in c_start..c_end {
                let mut ok = true;
                for &(row, slot) in cribs {
                    if a_full[row * w + c] != b_vals[slot] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    anchor_ok = true;
                    break 'anc_lp;
                }
            }
        }
        if !anchor_ok {
            return None;
        }
    }

    // 2. Build valid column mask `u16` only for active segments (0-crib segments are O(1) full mask)
    let mut seg_cols = [0u16; MAX_SEGS];
    for &sid in &wm.long_seg_ids {
        seg_cols[sid] = wm.full_long_cols;
    }
    for &sid in &wm.short_seg_ids {
        seg_cols[sid] = wm.full_short_cols;
    }
    for &sid in &layout.active_seg_ids {
        let seg = wm.segments[sid];
        let cribs = &layout.seg_cribs[sid];
        let (c_start, c_end) = if seg.is_long { (0, wm.r) } else { (wm.r, w) };
        let mut cm = 0u16;
        for c in c_start..c_end {
            let mut ok = true;
            for &(row, slot) in cribs {
                if a_full[row * w + c] != b_vals[slot] {
                    ok = false;
                    break;
                }
            }
            if ok {
                cm |= 1u16 << c;
            }
        }
        seg_cols[sid] = cm;
    }

    // 3. Backward reachability on <= 56-vertex lattice DAG
    let mut can_reach = [false; MAX_VERTS];
    can_reach[wm.goal_v] = true;
    for vid in (0..wm.goal_v).rev() {
        let mut r = false;
        let el = wm.out_long_edge[vid];
        if el != 255 {
            let e = wm.edges[el as usize];
            if seg_cols[e.seg_id] != 0 && can_reach[e.to_v] {
                r = true;
            }
        }
        if !r {
            let es = wm.out_short_edge[vid];
            if es != 255 {
                let e = wm.edges[es as usize];
                if seg_cols[e.seg_id] != 0 && can_reach[e.to_v] {
                    r = true;
                }
            }
        }
        can_reach[vid] = r;
    }
    if !can_reach[0] {
        return None;
    }

    // 4. Exact DAG DFS bypassing 0-crib segments (`path_col[rank] = 255`)
    #[allow(clippy::too_many_arguments)]
    fn dfs_dag(
        rank: usize,
        vid: usize,
        used_cols: u16,
        wm: &WidthMeta,
        layout: &CribLayoutForWidth,
        seg_cols: &[u16; MAX_SEGS],
        can_reach: &[bool; MAX_VERTS],
        path_col: &mut [u8; MAX_W],
        path_long: &mut [bool; MAX_W],
    ) -> bool {
        if rank == wm.w {
            return true;
        }
        for &eb in &[wm.out_long_edge[vid], wm.out_short_edge[vid]] {
            if eb == 255 {
                continue;
            }
            let e = wm.edges[eb as usize];
            if !can_reach[e.to_v] || seg_cols[e.seg_id] == 0 {
                continue;
            }
            path_long[rank] = e.is_long;
            if layout.seg_cribs[e.seg_id].is_empty() {
                path_col[rank] = 255;
                if dfs_dag(
                    rank + 1,
                    e.to_v,
                    used_cols,
                    wm,
                    layout,
                    seg_cols,
                    can_reach,
                    path_col,
                    path_long,
                ) {
                    return true;
                }
            } else {
                let mut cm = seg_cols[e.seg_id] & !used_cols;
                while cm != 0 {
                    let c = cm.trailing_zeros() as usize;
                    cm &= cm - 1;
                    path_col[rank] = c as u8;
                    if dfs_dag(
                        rank + 1,
                        e.to_v,
                        used_cols | (1u16 << c),
                        wm,
                        layout,
                        seg_cols,
                        can_reach,
                        path_col,
                        path_long,
                    ) {
                        return true;
                    }
                }
            }
        }
        false
    }

    let mut path_col = [255u8; MAX_W];
    let mut path_long = [false; MAX_W];
    if !dfs_dag(
        0,
        0,
        0,
        wm,
        layout,
        &seg_cols,
        &can_reach,
        &mut path_col,
        &mut path_long,
    ) {
        return None;
    }

    let mut used_c = [false; MAX_W];
    for r in 0..w {
        if path_col[r] != 255 {
            used_c[path_col[r] as usize] = true;
        }
    }
    let mut rem_l = [0usize; MAX_W];
    let mut nl = 0usize;
    for c in 0..wm.r {
        if !used_c[c] {
            rem_l[nl] = c;
            nl += 1;
        }
    }
    let mut rem_s = [0usize; MAX_W];
    let mut ns = 0usize;
    for c in wm.r..w {
        if !used_c[c] {
            rem_s[ns] = c;
            ns += 1;
        }
    }
    let mut il = 0usize;
    let mut is = 0usize;
    let mut pi = vec![0usize; w];
    for r in 0..w {
        if path_col[r] != 255 {
            pi[r] = path_col[r] as usize;
        } else if path_long[r] {
            pi[r] = rem_l[il];
            il += 1;
        } else {
            pi[r] = rem_s[is];
            is += 1;
        }
    }
    Some(pi)
}

#[inline(always)]
fn hist_97(arr: &[u8; N]) -> [u8; 26] {
    let mut h = [0u8; 26];
    for &c in arr {
        h[c as usize] += 1;
    }
    h
}

#[inline(always)]
fn subset_fits_hist(vals: &[u8], full_hist: &[u8; 26]) -> bool {
    let mut need = [0u8; 26];
    for &c in vals {
        let idx = c as usize;
        let nxt = need[idx] + 1;
        if nxt > full_hist[idx] {
            return false;
        }
        need[idx] = nxt;
    }
    true
}

struct Rng64(u64);
impl Rng64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gen_range(&mut self, m: usize) -> usize {
        (self.next() as usize) % m
    }
    fn shuffle<T>(&mut self, s: &mut [T]) {
        for i in (1..s.len()).rev() {
            let j = self.gen_range(i + 1);
            s.swap(i, j);
        }
    }
}

fn next_lex_perm(a: &mut [usize]) -> bool {
    if a.len() < 2 {
        return false;
    }
    let mut i = a.len() - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = a.len() - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

/// 960-case startup oracle across `w = 2..5` and BOTH `k = 13` (Stage 1) and `k = 24` (Stage 2)
/// random scattered crib positions, verifying both `solve_phi1_gen` and `solve_phi2_gen` against
/// literal `w!` enumeration AND verifying returned witnesses satisfy all cribs.
fn run_scattered_phi_oracle(w_metas: &[WidthMeta]) -> (usize, usize) {
    let mut rng = Rng64(0x2810_2026_1219_ABCD);
    let mut passed = 0usize;
    let mut total = 0usize;
    let mut all_idx: Vec<usize> = (0..N).collect();

    for &k_cnt in &[13usize, 24usize] {
        for wm in w_metas.iter().filter(|m| m.w >= 2 && m.w <= 5) {
            let w = wm.w;
            for trial in 0..60usize {
                rng.shuffle(&mut all_idx);
                let mut pos_k: Vec<usize> = all_idx[0..k_cnt].to_vec();
                pos_k.sort_unstable();
                let layout = CribLayoutForWidth::build(&pos_k, wm);

                let mut a_rand = [0u8; N];
                for slot in &mut a_rand {
                    *slot = rng.gen_range(26) as u8;
                }
                let planted = trial % 2 == 0;
                let b_full: [u8; N] = if planted {
                    let mut pi: Vec<usize> = (0..w).collect();
                    rng.shuffle(&mut pi);
                    apply_fwd_col_chars(&a_rand, w, &pi)
                } else {
                    let mut br = [0u8; N];
                    for slot in &mut br {
                        *slot = rng.gen_range(26) as u8;
                    }
                    br
                };

                // 1. Phi1 check
                let a_vals: Vec<u8> = pos_k.iter().map(|&p| a_rand[p]).collect();
                let res1 = solve_phi1_gen(&a_vals, &b_full, wm, &layout);
                let mut slot_of_p = [255usize; N];
                for (sl, &p) in pos_k.iter().enumerate() {
                    slot_of_p[p] = sl;
                }
                if let Some(ref pi_w) = res1 {
                    let mut sorted = pi_w.clone();
                    sorted.sort_unstable();
                    assert_eq!(sorted, (0..w).collect::<Vec<_>>());
                    let mut pos = 0usize;
                    for &c in pi_w {
                        for row in 0..wm.col_len[c] {
                            let sl = slot_of_p[row * w + c];
                            if sl != 255 {
                                assert_eq!(b_full[pos], a_vals[sl]);
                            }
                            pos += 1;
                        }
                    }
                }
                let mut bf1 = false;
                let mut pi: Vec<usize> = (0..w).collect();
                loop {
                    let mut pos = 0usize;
                    let mut ok = true;
                    'col_lp: for &c in &pi {
                        for row in 0..wm.col_len[c] {
                            let sl = slot_of_p[row * w + c];
                            if sl != 255 && b_full[pos] != a_vals[sl] {
                                ok = false;
                                break 'col_lp;
                            }
                            pos += 1;
                        }
                    }
                    if ok {
                        bf1 = true;
                        break;
                    }
                    if !next_lex_perm(&mut pi) {
                        break;
                    }
                }
                assert_eq!(
                    res1.is_some(),
                    bf1,
                    "Phi1 oracle mismatch k={} w={} trial={}",
                    k_cnt,
                    w,
                    trial
                );
                total += 1;
                passed += 1;

                // 2. Phi2 check
                let b_vals: Vec<u8> = pos_k.iter().map(|&p| b_full[p]).collect();
                let res2 = solve_phi2_gen(&a_rand, &b_vals, wm, &layout);
                if let Some(ref pi_w) = res2 {
                    let mut sorted = pi_w.clone();
                    sorted.sort_unstable();
                    assert_eq!(sorted, (0..w).collect::<Vec<_>>());
                    let cand_b = apply_fwd_col_chars(&a_rand, w, pi_w);
                    for (sl, &p) in pos_k.iter().enumerate() {
                        assert_eq!(cand_b[p], b_vals[sl]);
                    }
                }
                let mut bf2 = false;
                let mut pi2: Vec<usize> = (0..w).collect();
                loop {
                    let cand_b = apply_fwd_col_chars(&a_rand, w, &pi2);
                    if pos_k
                        .iter()
                        .enumerate()
                        .all(|(sl, &p)| cand_b[p] == b_vals[sl])
                    {
                        bf2 = true;
                        break;
                    }
                    if !next_lex_perm(&mut pi2) {
                        break;
                    }
                }
                assert_eq!(
                    res2.is_some(),
                    bf2,
                    "Phi2 oracle mismatch k={} w={} trial={}",
                    k_cnt,
                    w,
                    trial
                );
                total += 1;
                passed += 1;
            }
        }
    }
    assert_eq!(total, 960);
    (passed, total)
}

#[derive(Clone)]
struct HitRecord {
    target_tag: String,
    pattern: &'static str,
    tau_name: String,
    sigma_w: usize,
    sigma_dir: &'static str,
    sigma_pi: Vec<usize>,
    stream_name: String,
    win_offset: usize,
    key_orient: &'static str,
    model_label: String,
}

struct TargetCipher {
    tag: String,
    ct: [u8; N],
    ct_hist: [u8; 26],
    ct_pull_by_tau: Vec<[u8; N]>,
}

fn fmt_usize_slice(v: &[usize]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut streams_manifest_path = String::new();
    let mut taus_path = String::new();
    let mut targets_path = String::new();
    let mut std_alpha_s = String::new();
    let mut kry_alpha_s = String::new();
    let mut cribs_spec_s = String::new();
    let mut out_path = String::new();
    let mut max_w = 14usize;
    let mut n_threads = 4usize;
    let mut max_hits_per_target = 4096usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--streams" => {
                streams_manifest_path = args[i + 1].clone();
                i += 2;
            }
            "--taus" => {
                taus_path = args[i + 1].clone();
                i += 2;
            }
            "--targets" => {
                targets_path = args[i + 1].clone();
                i += 2;
            }
            "--std-alpha" => {
                std_alpha_s = args[i + 1].clone();
                i += 2;
            }
            "--kry-alpha" => {
                kry_alpha_s = args[i + 1].clone();
                i += 2;
            }
            "--cribs" => {
                cribs_spec_s = args[i + 1].clone();
                i += 2;
            }
            "--max-w" => {
                max_w = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--threads" => {
                n_threads = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--max-hits" => {
                max_hits_per_target = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--out" => {
                out_path = args[i + 1].clone();
                i += 2;
            }
            other => panic!("unknown arg: {}", other),
        }
    }
    assert!(
        !streams_manifest_path.is_empty()
            && !taus_path.is_empty()
            && !targets_path.is_empty()
            && !std_alpha_s.is_empty()
            && !kry_alpha_s.is_empty()
            && !cribs_spec_s.is_empty()
            && !out_path.is_empty()
    );
    assert!((2..=MAX_W).contains(&max_w));

    let w_metas: Vec<WidthMeta> = (2..=max_w).map(WidthMeta::new).collect();
    let t_orc = Instant::now();
    let (orc_pass, orc_total) =
        run_scattered_phi_oracle(&(2..=5).map(WidthMeta::new).collect::<Vec<_>>());
    let orc_ms = t_orc.elapsed().as_millis() as u64;

    let alphas = [
        AlphabetMap::new(&std_alpha_s),
        AlphabetMap::new(&kry_alpha_s),
    ];
    let models = SubModel::build_20_models(&alphas);

    let mut crib_pairs: Vec<(usize, u8)> = Vec::new();
    for seg in cribs_spec_s.split(',') {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let mut sp = seg.split(':');
        let start: usize = sp.next().unwrap().parse().unwrap();
        let word = sp.next().unwrap();
        for (off, b) in word.bytes().enumerate() {
            crib_pairs.push((start + off, b - b'A'));
        }
    }
    crib_pairs.sort_by_key(|x| x.0);
    let k_cribs = crib_pairs.len();
    assert!((1..=MAX_CRIBS).contains(&k_cribs));
    let base_crib_pos: Vec<usize> = crib_pairs.iter().map(|x| x.0).collect();
    let base_crib_pt: Vec<u8> = crib_pairs.iter().map(|x| x.1).collect();

    let mut taus: Vec<FixedPerm> = Vec::new();
    for line in BufReader::new(File::open(&taus_path).unwrap()).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        let mut sp = t.split('\t');
        let name = sp.next().unwrap().to_string();
        let nums: Vec<usize> = sp
            .next()
            .unwrap()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(nums.len(), N);
        let mut arr = [0usize; N];
        arr.copy_from_slice(&nums);
        taus.push(FixedPerm {
            name,
            map_u_to_v: arr,
        });
    }

    let mut streams: Vec<StreamItem> = Vec::new();
    for line in BufReader::new(File::open(&streams_manifest_path).unwrap()).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        assert_eq!(parts.len(), 3);
        let data: Vec<u8> = parts[2]
            .bytes()
            .filter(|b| *b >= b'A' && *b <= b'Z')
            .map(|b| b - b'A')
            .collect();
        if data.len() >= N {
            streams.push(StreamItem {
                name: parts[0].to_string(),
                stride: parts[1].parse().unwrap(),
                data,
            });
        }
    }

    let mut raw_targets: Vec<(String, [u8; N])> = Vec::new();
    for line in BufReader::new(File::open(&targets_path).unwrap()).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() {
            continue;
        }
        let mut sp = t.split('\t');
        let tag = sp.next().unwrap().to_string();
        let cts = sp.next().unwrap();
        assert_eq!(cts.len(), N);
        let mut arr = [0u8; N];
        for (idx, b) in cts.bytes().enumerate() {
            arr[idx] = b - b'A';
        }
        raw_targets.push((tag, arr));
    }

    let targets: Vec<TargetCipher> = raw_targets
        .into_iter()
        .map(|(tag, ct)| {
            let ct_hist = hist_97(&ct);
            let ct_pull_by_tau = taus
                .iter()
                .map(|tau| {
                    let mut pull = [0u8; N];
                    for v in 0..N {
                        pull[v] = ct[tau.map_u_to_v[v]];
                    }
                    pull
                })
                .collect();
            TargetCipher {
                tag,
                ct,
                ct_hist,
                ct_pull_by_tau,
            }
        })
        .collect();

    let base_layouts: Vec<CribLayoutForWidth> = w_metas
        .iter()
        .map(|wm| CribLayoutForWidth::build(&base_crib_pos, wm))
        .collect();

    struct TauCribData {
        v_pos: Vec<usize>,
        orig_slots: Vec<usize>,
        pt_at_v: Vec<u8>,
        layouts: Vec<CribLayoutForWidth>,
    }

    let tau_crib_data: Vec<TauCribData> = taus
        .iter()
        .map(|tau| {
            let mut pairs: Vec<(usize, usize)> = base_crib_pos
                .iter()
                .enumerate()
                .map(|(sl, &u)| (tau.map_u_to_v[u], sl))
                .collect();
            pairs.sort_by_key(|x| x.0);
            let v_pos: Vec<usize> = pairs.iter().map(|x| x.0).collect();
            let orig_slots: Vec<usize> = pairs.iter().map(|x| x.1).collect();
            let pt_at_v: Vec<u8> = orig_slots.iter().map(|&sl| base_crib_pt[sl]).collect();
            let layouts = w_metas
                .iter()
                .map(|wm| CribLayoutForWidth::build(&v_pos, wm))
                .collect();
            TauCribData {
                v_pos,
                orig_slots,
                pt_at_v,
                layouts,
            }
        })
        .collect();

    struct WinTask {
        stream_idx: usize,
        offset: usize,
        is_rev: bool,
    }
    let mut tasks: Vec<WinTask> = Vec::new();
    for (si, st) in streams.iter().enumerate() {
        let mut off = 0usize;
        while off + N <= st.data.len() {
            tasks.push(WinTask {
                stream_idx: si,
                offset: off,
                is_rev: false,
            });
            tasks.push(WinTask {
                stream_idx: si,
                offset: off,
                is_rev: true,
            });
            off += st.stride;
        }
    }

    let total_directed_windows = tasks.len();
    let n_taus = taus.len();
    let n_widths = w_metas.len();

    let tasks_arc = Arc::new(tasks);
    let streams_arc = Arc::new(streams);
    let models_arc = Arc::new(models);
    let taus_arc = Arc::new(taus);
    let targets_arc = Arc::new(targets);
    let w_metas_arc = Arc::new(w_metas);
    let base_layouts_arc = Arc::new(base_layouts);
    let tau_crib_arc = Arc::new(tau_crib_data);
    let base_crib_pos_arc = Arc::new(base_crib_pos);
    let base_crib_pt_arc = Arc::new(base_crib_pt);

    let next_task = Arc::new(AtomicUsize::new(0));
    let hit_counts: Arc<Vec<AtomicUsize>> = Arc::new(
        (0..targets_arc.len())
            .map(|_| AtomicUsize::new(0))
            .collect(),
    );
    let hits_mutex: Arc<Mutex<Vec<HitRecord>>> = Arc::new(Mutex::new(Vec::new()));

    let t_scan = Instant::now();
    let mut handles = Vec::new();

    for _ in 0..n_threads {
        let tasks_c = Arc::clone(&tasks_arc);
        let streams_c = Arc::clone(&streams_arc);
        let models_c = Arc::clone(&models_arc);
        let taus_c = Arc::clone(&taus_arc);
        let targets_c = Arc::clone(&targets_arc);
        let w_metas_c = Arc::clone(&w_metas_arc);
        let base_lay_c = Arc::clone(&base_layouts_arc);
        let tau_crib_c = Arc::clone(&tau_crib_arc);
        let base_pos_c = Arc::clone(&base_crib_pos_arc);
        let base_pt_c = Arc::clone(&base_crib_pt_arc);
        let next_c = Arc::clone(&next_task);
        let hcnt_c = Arc::clone(&hit_counts);
        let hits_c = Arc::clone(&hits_mutex);

        handles.push(thread::spawn(move || {
            let mut key_win = [0u8; N];
            let mut y_base = [0u8; MAX_CRIBS];
            // Hoisted target-independent buffers per `ti`:
            let mut y_reord_by_tau = vec![[0u8; MAX_CRIBS]; n_taus];
            let mut a_mid_by_tau = vec![[0u8; MAX_CRIBS]; n_taus];
            let mut m_dec = [0u8; N];
            let mut b_pull = [0u8; N];
            let mut local_hits: Vec<HitRecord> = Vec::new();

            loop {
                let idx = next_c.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks_c.len() {
                    break;
                }
                let task = &tasks_c[idx];
                let st = &streams_c[task.stream_idx];
                let slice = &st.data[task.offset..(task.offset + N)];
                if !task.is_rev {
                    key_win.copy_from_slice(slice);
                } else {
                    for j in 0..N {
                        key_win[j] = slice[N - 1 - j];
                    }
                }
                let ko_str = if task.is_rev { "rev" } else { "fwd" };
                let pt_s = &base_pt_c[0..k_cribs];

                for mdl in models_c.iter() {
                    // Target-independent precomputations for this `(key_win, model)`
                    for sl in 0..k_cribs {
                        let u = base_pos_c[sl];
                        y_base[sl] = mdl.enc_table[base_pt_c[sl] as usize][key_win[u] as usize];
                    }
                    let y_s = &y_base[0..k_cribs];

                    for ti in 0..n_taus {
                        let tcd = &tau_crib_c[ti];
                        let yr_dst = &mut y_reord_by_tau[ti];
                        let am_dst = &mut a_mid_by_tau[ti];
                        for sl_v in 0..k_cribs {
                            yr_dst[sl_v] = y_s[tcd.orig_slots[sl_v]];
                            let v = tcd.v_pos[sl_v];
                            am_dst[sl_v] =
                                mdl.enc_table[tcd.pt_at_v[sl_v] as usize][key_win[v] as usize];
                        }
                    }

                    for (trg_i, trg) in targets_c.iter().enumerate() {
                        if hcnt_c[trg_i].load(Ordering::Relaxed) >= max_hits_per_target {
                            continue;
                        }

                        // ── Group A: Outer `RK_T1_T2` (`RK -> tau -> sigma` & `RK -> sigma -> tau`) ──
                        if subset_fits_hist(y_s, &trg.ct_hist) {
                            for ti in 0..n_taus {
                                let tcd = &tau_crib_c[ti];
                                let yr_s = &y_reord_by_tau[ti][0..k_cribs];
                                let ct_pull = &trg.ct_pull_by_tau[ti];

                                for wi in 0..n_widths {
                                    let wm = &w_metas_c[wi];
                                    let t_lay = &tcd.layouts[wi];
                                    let b_lay = &base_lay_c[wi];

                                    if let Some(pi) = solve_phi1_gen(yr_s, &trg.ct, wm, t_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "RK_tau_sigma",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "fwd",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                    if let Some(pi) = solve_phi2_gen(&trg.ct, yr_s, wm, t_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "RK_tau_sigma",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "inv",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }

                                    if let Some(pi) = solve_phi1_gen(y_s, ct_pull, wm, b_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "RK_sigma_tau",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "fwd",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                    if let Some(pi) = solve_phi2_gen(ct_pull, y_s, wm, b_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "RK_sigma_tau",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "inv",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                }
                            }
                        }

                        // ── Group B: Outer `T1_T2_RK` (`tau -> sigma -> RK` & `sigma -> tau -> RK`) ──
                        for z in 0..N {
                            m_dec[z] = mdl.dec_table[trg.ct[z] as usize][key_win[z] as usize];
                        }
                        let m_hist = hist_97(&m_dec);
                        if subset_fits_hist(pt_s, &m_hist) {
                            for ti in 0..n_taus {
                                let tcd = &tau_crib_c[ti];
                                let pt_v = &tcd.pt_at_v;
                                let tau_map = &taus_c[ti].map_u_to_v;
                                for v in 0..N {
                                    b_pull[v] = m_dec[tau_map[v]];
                                }

                                for wi in 0..n_widths {
                                    let wm = &w_metas_c[wi];
                                    let t_lay = &tcd.layouts[wi];
                                    let b_lay = &base_lay_c[wi];

                                    if let Some(pi) = solve_phi1_gen(pt_v, &m_dec, wm, t_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "tau_sigma_RK",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "fwd",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                    if let Some(pi) = solve_phi2_gen(&m_dec, pt_v, wm, t_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "tau_sigma_RK",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "inv",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }

                                    if let Some(pi) = solve_phi1_gen(pt_s, &b_pull, wm, b_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "sigma_tau_RK",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "fwd",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                    if let Some(pi) = solve_phi2_gen(&b_pull, pt_s, wm, b_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "sigma_tau_RK",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "inv",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                }
                            }
                        }

                        // ── Group C: Middle Sandwich `T1_RK_T2` (`tau -> RK -> sigma` & `sigma -> RK -> tau`) ──
                        for ti in 0..n_taus {
                            let tcd = &tau_crib_c[ti];
                            let am_s = &a_mid_by_tau[ti][0..k_cribs];
                            if subset_fits_hist(am_s, &trg.ct_hist) {
                                for wi in 0..n_widths {
                                    let wm = &w_metas_c[wi];
                                    let t_lay = &tcd.layouts[wi];
                                    if let Some(pi) = solve_phi1_gen(am_s, &trg.ct, wm, t_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "tau_RK_sigma",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "fwd",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                    if let Some(pi) = solve_phi2_gen(&trg.ct, am_s, wm, t_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "tau_RK_sigma",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "inv",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                }
                            }

                            let ct_pull = &trg.ct_pull_by_tau[ti];
                            for v in 0..N {
                                b_pull[v] = mdl.dec_table[ct_pull[v] as usize][key_win[v] as usize];
                            }
                            let bp_hist = hist_97(&b_pull);
                            if subset_fits_hist(pt_s, &bp_hist) {
                                for wi in 0..n_widths {
                                    let wm = &w_metas_c[wi];
                                    let b_lay = &base_lay_c[wi];
                                    if let Some(pi) = solve_phi1_gen(pt_s, &b_pull, wm, b_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "sigma_RK_tau",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "fwd",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                    if let Some(pi) = solve_phi2_gen(&b_pull, pt_s, wm, b_lay) {
                                        hcnt_c[trg_i].fetch_add(1, Ordering::Relaxed);
                                        local_hits.push(HitRecord {
                                            target_tag: trg.tag.clone(),
                                            pattern: "sigma_RK_tau",
                                            tau_name: taus_c[ti].name.clone(),
                                            sigma_w: wm.w,
                                            sigma_dir: "inv",
                                            sigma_pi: pi,
                                            stream_name: st.name.clone(),
                                            win_offset: task.offset,
                                            key_orient: ko_str,
                                            model_label: mdl.label.clone(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }

                if local_hits.len() >= 32 {
                    let mut g = hits_c.lock().unwrap();
                    g.append(&mut local_hits);
                }
            }

            if !local_hits.is_empty() {
                let mut g = hits_c.lock().unwrap();
                g.append(&mut local_hits);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    let elapsed_sec = t_scan.elapsed().as_secs_f64();
    let all_hits = hits_mutex.lock().unwrap();

    let width_evals_per_target =
        (total_directed_windows as u128) * 20 * (n_taus as u128) * 6 * 2 * (n_widths as u128);

    let mut f = File::create(&out_path).unwrap();
    writeln!(f, "{{").unwrap();
    writeln!(
        f,
        "  \"oracle_scattered_phi_w2_5\": {{\"passed\": {}, \"total\": {}, \"elapsed_ms\": {}}},",
        orc_pass, orc_total, orc_ms
    )
    .unwrap();
    writeln!(f, "  \"directed_windows\": {},", total_directed_windows).unwrap();
    writeln!(f, "  \"models_tested\": 20,").unwrap();
    writeln!(f, "  \"fixed_taus_tested\": {},", n_taus).unwrap();
    writeln!(f, "  \"max_w\": {},", max_w).unwrap();
    writeln!(
        f,
        "  \"width_dir_evals_per_target\": \"{}\",",
        width_evals_per_target
    )
    .unwrap();
    writeln!(f, "  \"elapsed_sec\": {:.4},", elapsed_sec).unwrap();
    writeln!(f, "  \"hits\": [").unwrap();
    for (i, h) in all_hits.iter().enumerate() {
        let comma = if i + 1 == all_hits.len() { "" } else { "," };
        writeln!(
            f,
            "    {{\"target_tag\": \"{}\", \"pattern\": \"{}\", \"tau_name\": \"{}\", \"sigma_w\": {}, \"sigma_dir\": \"{}\", \"sigma_pi\": [{}], \"stream_name\": \"{}\", \"win_offset\": {}, \"key_orient\": \"{}\", \"model_label\": \"{}\"}}{}",
            h.target_tag,
            h.pattern,
            h.tau_name,
            h.sigma_w,
            h.sigma_dir,
            fmt_usize_slice(&h.sigma_pi),
            h.stream_name,
            h.win_offset,
            h.key_orient,
            h.model_label,
            comma
        )
        .unwrap();
    }
    writeln!(f, "  ]").unwrap();
    writeln!(f, "}}").unwrap();
}
