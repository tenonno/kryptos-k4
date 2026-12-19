//! Exact exhaustive solver for double ragged unpadded columnar transposition x periodic substitution:
//!   - Part A: Same-width pairs (6,6), (7,7), (8,8), (9,9) across all (pi1, pi2) in S_w x S_w
//!   - Part B: K2 x K1 lengths (8,10) & (10,8) across middle layer T1_S_T2 and mixed directions
//!   - Part C: Consecutive pairs (7,8), (8,7), (8,9), (9,8) across short periods p = 2..4
//!   - Supports arbitrary crib subsets (e.g., 13-char EASTNORTHEAST holdout or full 24-char cribs)
//!     and multi-witness enumeration (`max_witnesses`).
//!
//! Mathematical lossless accelerations:
//!   1. Monotone Lattice-Edge Chain Theorem (`fwd` inner solver): collapses all C(w, rem) length
//!      patterns into a single 64-bit edge-domain search with O(1) bitmask forward checking and
//!      26-bit key-residue arc-consistency prefiltering (0-node rejection).
//!   2. Ragged-Offset State DAG with Crib-Free Edge Bypass (`inv` inner solver): prunes unreachable
//!      length paths via backward reachability and traverses crib-free segments without column
//!      branching.
//!   3. Exact Crib-Image Equivalence Class Compression (`inv1 == true` outer loop): groups S_{w1}
//!      permutations by their exact image vector on active crib indices.
//!
//! Verified at startup against a 1,440-case brute-force oracle on prime length N = 29 covering
//! same-width (4,4) and mixed-width (3,5), (5,3) across all 4 directions x 3 layers x 2 alphabets
//! x 2 modes x p = 2..6 on both planted-SAT and random instances.

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_W: usize = 12;
const MAX_P: usize = 16;
const MAX_N: usize = 128;

#[derive(Clone)]
struct AlphabetData {
    to_idx: [u8; 26],
}

impl AlphabetData {
    fn new(s: &str) -> Self {
        let mut to_idx = [0u8; 26];
        let bytes: Vec<u8> = s.bytes().filter(|b| *b >= b'A' && *b <= b'Z').collect();
        assert_eq!(bytes.len(), 26);
        for (i, &b) in bytes.iter().enumerate() {
            to_idx[(b - b'A') as usize] = i as u8;
        }
        Self { to_idx }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Layer {
    ST1T2,
    T1ST2,
    T1T2S,
}

impl Layer {
    fn name(self) -> &'static str {
        match self {
            Layer::ST1T2 => "S_T1_T2",
            Layer::T1ST2 => "T1_S_T2",
            Layer::T1T2S => "T1_T2_S",
        }
    }
    fn from_str(s: &str) -> Self {
        match s {
            "S_T1_T2" => Layer::ST1T2,
            "T1_S_T2" => Layer::T1ST2,
            "T1_T2_S" => Layer::T1T2S,
            _ => panic!("unknown layer: {}", s),
        }
    }
}

#[inline(always)]
fn k_req_val(pt_idx: u8, ct_idx: u8, mode: u8) -> u8 {
    if mode == 0 {
        (ct_idx + 26 - pt_idx) % 26
    } else {
        (ct_idx + pt_idx) % 26
    }
}

#[inline(always)]
fn enc_val(pt_idx: u8, k: u8, mode: u8) -> u8 {
    if mode == 0 {
        (pt_idx + k) % 26
    } else {
        (k + 26 - pt_idx) % 26
    }
}

#[inline(always)]
fn fill_stage_map(n: usize, w: usize, pi: &[usize], is_inv: bool, out: &mut [usize]) {
    let q = n / w;
    let rem = n % w;
    let mut off = 0usize;
    if !is_inv {
        for &col in pi.iter().take(w) {
            let len = if col < rem { q + 1 } else { q };
            for row in 0..len {
                out[row * w + col] = off + row;
            }
            off += len;
        }
    } else {
        for &col in pi.iter().take(w) {
            let len = if col < rem { q + 1 } else { q };
            for row in 0..len {
                out[off + row] = row * w + col;
            }
            off += len;
        }
    }
    debug_assert_eq!(off, n);
}

fn encrypt_double(
    pt_idx: &[u8],
    w1: usize,
    pi1: &[usize],
    inv1: bool,
    w2: usize,
    pi2: &[usize],
    inv2: bool,
    layer: Layer,
    key: &[u8],
    mode: u8,
) -> Vec<u8> {
    let n = pt_idx.len();
    let p = key.len();
    let mut t1 = vec![0usize; n];
    let mut t2 = vec![0usize; n];
    fill_stage_map(n, w1, pi1, inv1, &mut t1);
    fill_stage_map(n, w2, pi2, inv2, &mut t2);
    let mut ct = vec![0u8; n];
    for u in 0..n {
        let v = t1[u];
        let z = t2[v];
        let res = match layer {
            Layer::ST1T2 => u % p,
            Layer::T1ST2 => v % p,
            Layer::T1T2S => z % p,
        };
        ct[z] = enc_val(pt_idx[u], key[res], mode);
    }
    ct
}

fn verify_witness_on_cribs(
    n: usize,
    ct_idx: &[u8],
    cribs: &[(usize, u8)],
    w1: usize,
    pi1: &[usize],
    inv1: bool,
    w2: usize,
    pi2: &[usize],
    inv2: bool,
    layer: Layer,
    p: usize,
    mode: u8,
    key: &[u8],
) -> bool {
    if pi1.len() != w1 || pi2.len() != w2 || key.len() != p {
        return false;
    }
    let mut seen1 = 0u32;
    for &c in pi1 {
        if c >= w1 || (seen1 & (1 << c)) != 0 {
            return false;
        }
        seen1 |= 1 << c;
    }
    let mut seen2 = 0u32;
    for &c in pi2 {
        if c >= w2 || (seen2 & (1 << c)) != 0 {
            return false;
        }
        seen2 |= 1 << c;
    }
    let mut t1 = [0usize; MAX_N];
    let mut t2 = [0usize; MAX_N];
    fill_stage_map(n, w1, pi1, inv1, &mut t1[0..n]);
    fill_stage_map(n, w2, pi2, inv2, &mut t2[0..n]);
    for &(u, pt) in cribs {
        let v = t1[u];
        let z = t2[v];
        let res = match layer {
            Layer::ST1T2 => u % p,
            Layer::T1ST2 => v % p,
            Layer::T1T2S => z % p,
        };
        let kv = if key[res] == 255 { 0 } else { key[res] };
        if enc_val(pt, kv, mode) != ct_idx[z] {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct LatticeEdge {
    start_a: usize,
    start_b: usize,
    end_a: usize,
    end_b: usize,
    is_long: bool,
    base: usize,
    len: usize,
    to_v: usize,
}

#[derive(Clone)]
struct SingleStageTopology {
    n: usize,
    w: usize,
    rem: usize,
    n_short: usize,
    goal_v: usize,
    edges: Vec<LatticeEdge>,
    long_edges_mask: u64,
    short_edges_mask: u64,
    edge_compat: [u64; 64],
    out_long_edge: Vec<Option<usize>>,
    out_short_edge: Vec<Option<usize>>,
    full_long_cols: u32,
    full_short_cols: u32,
}

impl SingleStageTopology {
    fn new(n: usize, w: usize) -> Self {
        assert!(n <= MAX_N && w <= MAX_W && w >= 2);
        let q = n / w;
        let rem = n % w;
        let n_short = w - rem;
        let stride = n_short + 1;
        let v_id = |a: usize, b: usize| -> usize { a * stride + b };
        let n_verts = (rem + 1) * (n_short + 1);
        let goal_v = v_id(rem, n_short);

        let mut edges = Vec::new();
        let mut long_edges_mask = 0u64;
        let mut short_edges_mask = 0u64;
        let mut out_long_edge = vec![None; n_verts];
        let mut out_short_edge = vec![None; n_verts];

        for a in 0..=rem {
            for b in 0..=n_short {
                let vid = v_id(a, b);
                let base = a * (q + 1) + b * q;
                if a < rem {
                    let eid = edges.len();
                    assert!(eid < 64, "too many lattice edges for u64 mask");
                    edges.push(LatticeEdge {
                        start_a: a,
                        start_b: b,
                        end_a: a + 1,
                        end_b: b,
                        is_long: true,
                        base,
                        len: q + 1,
                        to_v: v_id(a + 1, b),
                    });
                    long_edges_mask |= 1u64 << eid;
                    out_long_edge[vid] = Some(eid);
                }
                if b < n_short {
                    let eid = edges.len();
                    assert!(eid < 64, "too many lattice edges for u64 mask");
                    edges.push(LatticeEdge {
                        start_a: a,
                        start_b: b,
                        end_a: a,
                        end_b: b + 1,
                        is_long: false,
                        base,
                        len: q,
                        to_v: v_id(a, b + 1),
                    });
                    short_edges_mask |= 1u64 << eid;
                    out_short_edge[vid] = Some(eid);
                }
            }
        }

        let mut edge_compat = [0u64; 64];
        for i in 0..edges.len() {
            let ei = edges[i];
            let mut m = 0u64;
            for j in 0..edges.len() {
                let ej = edges[j];
                let i_before_j = ei.end_a <= ej.start_a && ei.end_b <= ej.start_b;
                let j_before_i = ej.end_a <= ei.start_a && ej.end_b <= ei.start_b;
                if i_before_j || j_before_i {
                    m |= 1u64 << j;
                }
            }
            edge_compat[i] = m;
        }

        let full_long_cols = if rem == 0 { 0 } else { (1u32 << rem) - 1 };
        let full_short_cols = ((1u32 << w) - 1) ^ full_long_cols;

        Self {
            n,
            w,
            rem,
            n_short,
            goal_v,
            edges,
            long_edges_mask,
            short_edges_mask,
            edge_compat,
            out_long_edge,
            out_short_edge,
            full_long_cols,
            full_short_cols,
        }
    }
}

struct StageScratch {
    buckets: [[(usize, u8, i8); 24]; MAX_W],
    counts: [usize; MAX_W],
    active_cols: [usize; MAX_W],
    assigned_edge: [usize; MAX_W],
    key: [u8; MAX_P],
    // For `inv` DAG search:
    edge_cribs: [[(usize, u8, i8); 24]; 64],
    edge_crib_cnt: [usize; 64],
    edge_valid_cols: [u32; 64],
    path_col: [usize; MAX_W],
    path_is_long: [bool; MAX_W],
}

impl StageScratch {
    fn new() -> Self {
        Self {
            buckets: [[(0, 0, 0); 24]; MAX_W],
            counts: [0; MAX_W],
            active_cols: [0; MAX_W],
            assigned_edge: [0; MAX_W],
            key: [255; MAX_P],
            edge_cribs: [[(0, 0, 0); 24]; 64],
            edge_crib_cnt: [0; 64],
            edge_valid_cols: [0; 64],
            path_col: [255; MAX_W],
            path_is_long: [false; MAX_W],
        }
    }
}

fn reconstruct_pi_from_edges(
    topo: &SingleStageTopology,
    n_act: usize,
    active_cols: &[usize; MAX_W],
    assigned_edge: &[usize; MAX_W],
) -> Vec<usize> {
    let w = topo.w;
    let mut pairs: [(usize, usize); MAX_W] = [(0, 0); MAX_W];
    let mut used_col = [false; MAX_W];
    for ai in 0..n_act {
        let col = active_cols[ai];
        let eid = assigned_edge[ai];
        pairs[ai] = (col, eid);
        used_col[col] = true;
    }
    // Sort selected edges by rank = start_a + start_b
    for i in 1..n_act {
        let mut j = i;
        while j > 0 {
            let e_cur = topo.edges[pairs[j].1];
            let e_prev = topo.edges[pairs[j - 1].1];
            if e_cur.start_a + e_cur.start_b < e_prev.start_a + e_prev.start_b {
                pairs.swap(j, j - 1);
                j -= 1;
            } else {
                break;
            }
        }
    }

    let mut rem_long = [0usize; MAX_W];
    let mut n_rl = 0usize;
    for c in 0..topo.rem {
        if !used_col[c] {
            rem_long[n_rl] = c;
            n_rl += 1;
        }
    }
    let mut rem_short = [0usize; MAX_W];
    let mut n_rs = 0usize;
    for c in topo.rem..w {
        if !used_col[c] {
            rem_short[n_rs] = c;
            n_rs += 1;
        }
    }

    let mut pi = vec![0usize; w];
    let mut cur_a = 0usize;
    let mut cur_b = 0usize;
    let mut il = 0usize;
    let mut is = 0usize;

    for &(col, eid) in pairs.iter().take(n_act) {
        let e = topo.edges[eid];
        debug_assert!(cur_a <= e.start_a && cur_b <= e.start_b);
        while cur_a < e.start_a {
            pi[cur_a + cur_b] = rem_long[il];
            il += 1;
            cur_a += 1;
        }
        while cur_b < e.start_b {
            pi[cur_a + cur_b] = rem_short[is];
            is += 1;
            cur_b += 1;
        }
        pi[cur_a + cur_b] = col;
        cur_a = e.end_a;
        cur_b = e.end_b;
    }
    while cur_a < topo.rem {
        pi[cur_a + cur_b] = rem_long[il];
        il += 1;
        cur_a += 1;
    }
    while cur_b < topo.n_short {
        pi[cur_a + cur_b] = rem_short[is];
        is += 1;
        cur_b += 1;
    }
    debug_assert_eq!(il, n_rl);
    debug_assert_eq!(is, n_rs);
    pi
}

fn solve_single_stage(
    topo: &SingleStageTopology,
    is_inv: bool,
    p: usize,
    mode: u8,
    ct_eff: &[u8],
    out_res: &[u8],
    cribs: &[(usize, u8, i8)],
    scratch: &mut StageScratch,
    nodes: &mut u64,
    max_collect: usize,
    out_sols: &mut Vec<(Vec<usize>, Vec<u8>)>,
) {
    let w = topo.w;
    if !is_inv {
        for c in 0..w {
            scratch.counts[c] = 0;
        }
        let mut all_fres_fixed = true;
        for &(in_pos, pt, fres) in cribs {
            let c = in_pos % w;
            let idx = scratch.counts[c];
            scratch.buckets[c][idx] = (in_pos / w, pt, fres);
            scratch.counts[c] = idx + 1;
            if fres < 0 {
                all_fres_fixed = false;
            }
        }
        let mut n_act = 0usize;
        for c in 0..w {
            if scratch.counts[c] > 0 {
                scratch.active_cols[n_act] = c;
                n_act += 1;
            }
        }
        // Build edge domains for each active column
        let mut col_dom = [0u64; MAX_W];
        let mut global_key_mask = [(1u32 << 26) - 1; MAX_P];
        let mut col_res_used = [0u16; MAX_W];

        for ai in 0..n_act {
            let col = scratch.active_cols[ai];
            let cnt = scratch.counts[col];
            let cand = if col < topo.rem {
                topo.long_edges_mask
            } else {
                topo.short_edges_mask
            };
            let mut dom = 0u64;
            let mut local_key_union = [0u32; MAX_P];
            let mut res_used = 0u16;

            if all_fres_fixed {
                for i in 0..cnt {
                    res_used |= 1u16 << (scratch.buckets[col][i].2 as usize);
                }
            }

            let mut m = cand;
            while m != 0 {
                let eid = m.trailing_zeros() as usize;
                m &= m - 1;
                let base = topo.edges[eid].base;
                let mut ok = true;
                if cnt >= 2 {
                    let mut tmp_k = [255u8; MAX_P];
                    for i in 0..cnt {
                        let (row, pt, fres) = scratch.buckets[col][i];
                        let out_pos = base + row;
                        let res = if fres >= 0 {
                            fres as usize
                        } else {
                            out_res[out_pos] as usize
                        };
                        let kv = k_req_val(pt, ct_eff[out_pos], mode);
                        if tmp_k[res] == 255 {
                            tmp_k[res] = kv;
                        } else if tmp_k[res] != kv {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    dom |= 1u64 << eid;
                    if all_fres_fixed {
                        for i in 0..cnt {
                            let (row, pt, fres) = scratch.buckets[col][i];
                            let kv = k_req_val(pt, ct_eff[base + row], mode);
                            local_key_union[fres as usize] |= 1u32 << kv;
                        }
                    }
                }
            }
            if dom == 0 {
                return;
            }
            if all_fres_fixed {
                let mut rm = res_used;
                while rm != 0 {
                    let r = rm.trailing_zeros() as usize;
                    rm &= rm - 1;
                    global_key_mask[r] &= local_key_union[r];
                    if global_key_mask[r] == 0 {
                        return; // 0-node arc-consistency rejection!
                    }
                }
                col_res_used[ai] = res_used;
            }
            col_dom[ai] = dom;
        }

        // Second pass of AC-1 filtering when residues are fixed: prune edges requiring impossible keys
        if all_fres_fixed {
            for ai in 0..n_act {
                let col = scratch.active_cols[ai];
                let cnt = scratch.counts[col];
                let mut dom = col_dom[ai];
                let mut filtered = 0u64;
                while dom != 0 {
                    let eid = dom.trailing_zeros() as usize;
                    dom &= dom - 1;
                    let base = topo.edges[eid].base;
                    let mut ok = true;
                    for i in 0..cnt {
                        let (row, pt, fres) = scratch.buckets[col][i];
                        let kv = k_req_val(pt, ct_eff[base + row], mode);
                        if (global_key_mask[fres as usize] & (1u32 << kv)) == 0 {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        filtered |= 1u64 << eid;
                    }
                }
                if filtered == 0 {
                    return; // 0-node rejection after reverse key filter!
                }
                col_dom[ai] = filtered;
                // Tighten global_key_mask if domain shrank
                if filtered != col_dom[ai] && col_res_used[ai] != 0 {
                    // optional further tightening omitted for speed
                }
            }
        }

        for r in 0..p {
            scratch.key[r] = 255;
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_fwd_chain(
            placed_mask: u32,
            n_act: usize,
            p: usize,
            mode: u8,
            ct_eff: &[u8],
            out_res: &[u8],
            topo: &SingleStageTopology,
            dom: &[u64; MAX_W],
            sc: &mut StageScratch,
            nodes: &mut u64,
            max_collect: usize,
            out_sols: &mut Vec<(Vec<usize>, Vec<u8>)>,
        ) {
            *nodes += 1;
            if placed_mask == (1u32 << n_act) - 1 {
                let pi = reconstruct_pi_from_edges(topo, n_act, &sc.active_cols, &sc.assigned_edge);
                out_sols.push((pi, sc.key[0..p].to_vec()));
                return;
            }

            // Dynamic MRV: pick unplaced active column with smallest domain size (tie-break: more cribs)
            let mut best_ai = 0usize;
            let mut best_sz = u32::MAX;
            let mut best_cribs = 0usize;
            for ai in 0..n_act {
                if (placed_mask & (1u32 << ai)) != 0 {
                    continue;
                }
                let sz = dom[ai].count_ones();
                let ccnt = sc.counts[sc.active_cols[ai]];
                if sz < best_sz || (sz == best_sz && ccnt > best_cribs) {
                    best_sz = sz;
                    best_cribs = ccnt;
                    best_ai = ai;
                    if sz <= 1 {
                        break;
                    }
                }
            }

            let col = sc.active_cols[best_ai];
            let cnt = sc.counts[col];
            let mut em = dom[best_ai];
            let next_placed = placed_mask | (1u32 << best_ai);

            while em != 0 {
                let eid = em.trailing_zeros() as usize;
                em &= em - 1;

                // Forward-check lattice chain compatibility on all unplaced columns first (pure register ops)
                let compat = topo.edge_compat[eid];
                let mut next_dom = [0u64; MAX_W];
                let mut chain_ok = true;
                for aj in 0..n_act {
                    if (next_placed & (1u32 << aj)) != 0 {
                        continue;
                    }
                    let nd = dom[aj] & compat;
                    if nd == 0 {
                        chain_ok = false;
                        break;
                    }
                    next_dom[aj] = nd;
                }
                if !chain_ok {
                    continue;
                }

                // Check & bind key residues
                let base = topo.edges[eid].base;
                let mut set_mask = 0u16;
                let mut key_ok = true;
                for i in 0..cnt {
                    let (row, pt, fres) = sc.buckets[col][i];
                    let out_pos = base + row;
                    let res = if fres >= 0 {
                        fres as usize
                    } else {
                        out_res[out_pos] as usize
                    };
                    let kv = k_req_val(pt, ct_eff[out_pos], mode);
                    if sc.key[res] == 255 {
                        sc.key[res] = kv;
                        set_mask |= 1u16 << res;
                    } else if sc.key[res] != kv {
                        key_ok = false;
                        break;
                    }
                }

                if key_ok {
                    sc.assigned_edge[best_ai] = eid;
                    dfs_fwd_chain(
                        next_placed,
                        n_act,
                        p,
                        mode,
                        ct_eff,
                        out_res,
                        topo,
                        &next_dom,
                        sc,
                        nodes,
                        max_collect,
                        out_sols,
                    );
                }

                let mut m = set_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    sc.key[r] = 255;
                    m &= m - 1;
                }

                if out_sols.len() >= max_collect {
                    return;
                }
            }
        }

        dfs_fwd_chain(
            0,
            n_act,
            p,
            mode,
            ct_eff,
            out_res,
            topo,
            &col_dom,
            scratch,
            nodes,
            max_collect,
            out_sols,
        );
    } else {
        // `is_inv == true`: Ragged-Offset State DAG with Crib-Free Edge Bypass
        let n = topo.n;
        let mut crib_at = [(255u8, 0i8); MAX_N];
        for &(in_pos, pt, fres) in cribs {
            crib_at[in_pos] = (pt, fres);
        }

        let n_edges = topo.edges.len();
        for eid in 0..n_edges {
            let e = topo.edges[eid];
            let mut scnt = 0usize;
            for row in 0..e.len {
                let (pt, fres) = crib_at[e.base + row];
                if pt != 255 {
                    scratch.edge_cribs[eid][scnt] = (row, pt, fres);
                    scnt += 1;
                }
            }
            scratch.edge_crib_cnt[eid] = scnt;
            if scnt == 0 {
                scratch.edge_valid_cols[eid] = if e.is_long {
                    topo.full_long_cols
                } else {
                    topo.full_short_cols
                };
            } else if scnt == 1 {
                scratch.edge_valid_cols[eid] = if e.is_long {
                    topo.full_long_cols
                } else {
                    topo.full_short_cols
                };
            } else {
                let (c_start, c_end) = if e.is_long {
                    (0, topo.rem)
                } else {
                    (topo.rem, w)
                };
                let mut cm = 0u32;
                for col in c_start..c_end {
                    let mut tmp_k = [255u8; MAX_P];
                    let mut ok = true;
                    for i in 0..scnt {
                        let (row, pt, fres) = scratch.edge_cribs[eid][i];
                        let out_pos = row * w + col;
                        let res = if fres >= 0 {
                            fres as usize
                        } else {
                            out_res[out_pos] as usize
                        };
                        let kv = k_req_val(pt, ct_eff[out_pos], mode);
                        if tmp_k[res] == 255 {
                            tmp_k[res] = kv;
                        } else if tmp_k[res] != kv {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        cm |= 1u32 << col;
                    }
                }
                scratch.edge_valid_cols[eid] = cm;
            }
        }

        // Backward reachability on the state DAG
        let mut can_reach = [false; 64];
        can_reach[topo.goal_v] = true;
        for vid in (0..topo.goal_v).rev() {
            let mut r = false;
            if let Some(eid) = topo.out_long_edge[vid] {
                if scratch.edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                    r = true;
                }
            }
            if !r {
                if let Some(eid) = topo.out_short_edge[vid] {
                    if scratch.edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                        r = true;
                    }
                }
            }
            can_reach[vid] = r;
        }
        if !can_reach[0] {
            return; // 0-node DAG rejection!
        }

        for r in 0..p {
            scratch.key[r] = 255;
        }
        debug_assert!(n <= MAX_N);

        #[allow(clippy::too_many_arguments)]
        fn dfs_inv_dag(
            rank: usize,
            vid: usize,
            used_cols: u32,
            p: usize,
            mode: u8,
            ct_eff: &[u8],
            out_res: &[u8],
            can_reach: &[bool; 64],
            topo: &SingleStageTopology,
            sc: &mut StageScratch,
            nodes: &mut u64,
            max_collect: usize,
            out_sols: &mut Vec<(Vec<usize>, Vec<u8>)>,
        ) {
            *nodes += 1;
            let w = topo.w;
            if rank == w {
                let mut used_c = [false; MAX_W];
                for r in 0..w {
                    let c = sc.path_col[r];
                    if c != 255 {
                        used_c[c] = true;
                    }
                }
                let mut rem_l = [0usize; MAX_W];
                let mut nl = 0usize;
                for c in 0..topo.rem {
                    if !used_c[c] {
                        rem_l[nl] = c;
                        nl += 1;
                    }
                }
                let mut rem_s = [0usize; MAX_W];
                let mut ns = 0usize;
                for c in topo.rem..w {
                    if !used_c[c] {
                        rem_s[ns] = c;
                        ns += 1;
                    }
                }
                let mut il = 0usize;
                let mut is = 0usize;
                let mut pi = vec![0usize; w];
                for r in 0..w {
                    if sc.path_col[r] != 255 {
                        pi[r] = sc.path_col[r];
                    } else if sc.path_is_long[r] {
                        pi[r] = rem_l[il];
                        il += 1;
                    } else {
                        pi[r] = rem_s[is];
                        is += 1;
                    }
                }
                out_sols.push((pi, sc.key[0..p].to_vec()));
                return;
            }

            let try_edges = [topo.out_long_edge[vid], topo.out_short_edge[vid]];
            for eid in try_edges.iter().copied().flatten() {
                let next_v = topo.edges[eid].to_v;
                if !can_reach[next_v] || sc.edge_valid_cols[eid] == 0 {
                    continue;
                }
                let is_l = topo.edges[eid].is_long;
                sc.path_is_long[rank] = is_l;
                let cnt = sc.edge_crib_cnt[eid];

                if cnt == 0 {
                    // Crib-free segment: bypass column selection losslessly!
                    sc.path_col[rank] = 255;
                    dfs_inv_dag(
                        rank + 1,
                        next_v,
                        used_cols,
                        p,
                        mode,
                        ct_eff,
                        out_res,
                        can_reach,
                        topo,
                        sc,
                        nodes,
                        max_collect,
                        out_sols,
                    );
                    if out_sols.len() >= max_collect {
                        return;
                    }
                } else {
                    let mut cm = sc.edge_valid_cols[eid] & !used_cols;
                    while cm != 0 {
                        let col = cm.trailing_zeros() as usize;
                        cm &= cm - 1;

                        let mut set_mask = 0u16;
                        let mut ok = true;
                        for i in 0..cnt {
                            let (row, pt, fres) = sc.edge_cribs[eid][i];
                            let out_pos = row * w + col;
                            let res = if fres >= 0 {
                                fres as usize
                            } else {
                                out_res[out_pos] as usize
                            };
                            let kv = k_req_val(pt, ct_eff[out_pos], mode);
                            if sc.key[res] == 255 {
                                sc.key[res] = kv;
                                set_mask |= 1u16 << res;
                            } else if sc.key[res] != kv {
                                ok = false;
                                break;
                            }
                        }

                        if ok {
                            sc.path_col[rank] = col;
                            dfs_inv_dag(
                                rank + 1,
                                next_v,
                                used_cols | (1u32 << col),
                                p,
                                mode,
                                ct_eff,
                                out_res,
                                can_reach,
                                topo,
                                sc,
                                nodes,
                                max_collect,
                                out_sols,
                            );
                        }

                        let mut m = set_mask;
                        while m != 0 {
                            let r = m.trailing_zeros() as usize;
                            sc.key[r] = 255;
                            m &= m - 1;
                        }

                        if out_sols.len() >= max_collect {
                            return;
                        }
                    }
                }
            }
        }

        dfs_inv_dag(
            0,
            0,
            0,
            p,
            mode,
            ct_eff,
            out_res,
            &can_reach,
            topo,
            scratch,
            nodes,
            max_collect,
            out_sols,
        );
    }
}

struct PermIter {
    a: [usize; MAX_W],
    c: [usize; MAX_W],
    w: usize,
    i: usize,
    started: bool,
}

impl PermIter {
    fn new(w: usize) -> Self {
        let mut a = [0usize; MAX_W];
        for (k, slot) in a.iter_mut().enumerate().take(w) {
            *slot = k;
        }
        Self {
            a,
            c: [0; MAX_W],
            w,
            i: 0,
            started: false,
        }
    }
    #[inline(always)]
    fn next_perm(&mut self) -> Option<&[usize]> {
        if !self.started {
            self.started = true;
            return Some(&self.a[0..self.w]);
        }
        while self.i < self.w {
            if self.c[self.i] < self.i {
                if self.i % 2 == 0 {
                    self.a.swap(0, self.i);
                } else {
                    self.a.swap(self.c[self.i], self.i);
                }
                self.c[self.i] += 1;
                self.i = 0;
                return Some(&self.a[0..self.w]);
            } else {
                self.c[self.i] = 0;
                self.i += 1;
            }
        }
        None
    }
}

/// Precomputed unique equivalence classes for `T1` when `inv1 == true`:
/// stores `(representative_pi1, mapped_crib_positions)`.
struct OuterInvEquivTable {
    entries: Vec<(Vec<usize>, Vec<usize>)>,
}

impl OuterInvEquivTable {
    fn build(n: usize, w1: usize, crib_positions: &[usize]) -> Self {
        let mut map: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
        let mut tau = vec![0usize; n];
        let mut piter = PermIter::new(w1);
        while let Some(pi) = piter.next_perm() {
            fill_stage_map(n, w1, pi, true, &mut tau);
            let img: Vec<usize> = crib_positions.iter().map(|&u| tau[u]).collect();
            map.entry(img).or_insert_with(|| pi.to_vec());
        }
        let mut entries: Vec<(Vec<usize>, Vec<usize>)> =
            map.into_iter().map(|(img, pi)| (pi, img)).collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Self { entries }
    }
}

#[derive(Clone)]
struct Witness {
    pi1: Vec<usize>,
    pi2: Vec<usize>,
    key: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn solve_double(
    n: usize,
    ct_idx: &[u8],
    cribs_pt_idx: &[(usize, u8)],
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    p: usize,
    mode: u8,
    topo_w1: &SingleStageTopology,
    topo_w2: &SingleStageTopology,
    inv1_equiv: Option<&OuterInvEquivTable>,
    max_witnesses: usize,
    setting_deadline: Option<Instant>,
) -> (&'static str, u64, u64, Vec<Witness>) {
    let mut nodes = 0u64;
    let mut outer_checked = 0u64;
    let mut scratch = StageScratch::new();
    let mut witnesses: Vec<Witness> = Vec::new();
    let mut inner_sols: Vec<(Vec<usize>, Vec<u8>)> = Vec::new();

    let mut tau = vec![0usize; n];
    let mut buf_ct = vec![0u8; n];
    let mut out_res_modp: Vec<u8> = (0..n).map(|i| (i % p) as u8).collect();
    let mut buf_cribs = Vec::with_capacity(cribs_pt_idx.len());

    // Branch 1: Use compressed `T1` equivalence classes when `inv1 == true` and `max_witnesses == 1`
    if inv1 && max_witnesses == 1 {
        if let Some(eq_tbl) = inv1_equiv {
            for (pi1_rep, v_imgs) in &eq_tbl.entries {
                if (outer_checked & 63) == 0 {
                    if let Some(dl) = setting_deadline {
                        if Instant::now() >= dl {
                            return ("unresolved_timeout", outer_checked, nodes, witnesses);
                        }
                    }
                }
                outer_checked += 1;

                buf_cribs.clear();
                for (idx, &(u, pt)) in cribs_pt_idx.iter().enumerate() {
                    let v = v_imgs[idx];
                    let fres = match layer {
                        Layer::ST1T2 => (u % p) as i8,
                        Layer::T1ST2 => (v % p) as i8,
                        Layer::T1T2S => -1i8,
                    };
                    buf_cribs.push((v, pt, fres));
                }

                inner_sols.clear();
                solve_single_stage(
                    topo_w2,
                    inv2,
                    p,
                    mode,
                    ct_idx,
                    &out_res_modp,
                    &buf_cribs,
                    &mut scratch,
                    &mut nodes,
                    1,
                    &mut inner_sols,
                );
                if let Some((pi2, key)) = inner_sols.pop() {
                    assert!(
                        verify_witness_on_cribs(
                            n,
                            ct_idx,
                            cribs_pt_idx,
                            w1,
                            pi1_rep,
                            inv1,
                            w2,
                            &pi2,
                            inv2,
                            layer,
                            p,
                            mode,
                            &key
                        ),
                        "Witness self-check failed in compressed inv1 branch!"
                    );
                    witnesses.push(Witness {
                        pi1: pi1_rep.clone(),
                        pi2,
                        key,
                    });
                    return ("witness_found", outer_checked, nodes, witnesses);
                }
            }
            return ("exact_zero", outer_checked, nodes, witnesses);
        }
    }

    // Branch 2: Standard smaller-width outer enumeration
    if w1 <= w2 {
        let mut piter = PermIter::new(w1);
        while let Some(pi1) = piter.next_perm() {
            if (outer_checked & 63) == 0 {
                if let Some(dl) = setting_deadline {
                    if Instant::now() >= dl {
                        return ("unresolved_timeout", outer_checked, nodes, witnesses);
                    }
                }
            }
            outer_checked += 1;

            fill_stage_map(n, w1, pi1, inv1, &mut tau);
            buf_cribs.clear();
            for &(u, pt) in cribs_pt_idx {
                let v = tau[u];
                let fres = match layer {
                    Layer::ST1T2 => (u % p) as i8,
                    Layer::T1ST2 => (v % p) as i8,
                    Layer::T1T2S => -1i8,
                };
                buf_cribs.push((v, pt, fres));
            }

            inner_sols.clear();
            let rem_need = max_witnesses - witnesses.len();
            solve_single_stage(
                topo_w2,
                inv2,
                p,
                mode,
                ct_idx,
                &out_res_modp,
                &buf_cribs,
                &mut scratch,
                &mut nodes,
                rem_need,
                &mut inner_sols,
            );
            for (pi2, key) in inner_sols.drain(..) {
                assert!(
                    verify_witness_on_cribs(
                        n,
                        ct_idx,
                        cribs_pt_idx,
                        w1,
                        pi1,
                        inv1,
                        w2,
                        &pi2,
                        inv2,
                        layer,
                        p,
                        mode,
                        &key
                    ),
                    "Witness self-check failed in w1<=w2 branch!"
                );
                witnesses.push(Witness {
                    pi1: pi1.to_vec(),
                    pi2,
                    key,
                });
                if witnesses.len() >= max_witnesses {
                    return ("witness_found", outer_checked, nodes, witnesses);
                }
            }
        }
    } else {
        let mut piter = PermIter::new(w2);
        while let Some(pi2) = piter.next_perm() {
            if (outer_checked & 63) == 0 {
                if let Some(dl) = setting_deadline {
                    if Instant::now() >= dl {
                        return ("unresolved_timeout", outer_checked, nodes, witnesses);
                    }
                }
            }
            outer_checked += 1;

            fill_stage_map(n, w2, pi2, inv2, &mut tau);
            for v in 0..n {
                let z = tau[v];
                buf_ct[v] = ct_idx[z];
                if layer == Layer::T1T2S {
                    out_res_modp[v] = (z % p) as u8;
                }
            }
            if layer == Layer::T1ST2 {
                for (v, slot) in out_res_modp.iter_mut().enumerate().take(n) {
                    *slot = (v % p) as u8;
                }
            }
            buf_cribs.clear();
            for &(u, pt) in cribs_pt_idx {
                let fres = match layer {
                    Layer::ST1T2 => (u % p) as i8,
                    Layer::T1ST2 | Layer::T1T2S => -1i8,
                };
                buf_cribs.push((u, pt, fres));
            }

            inner_sols.clear();
            let rem_need = max_witnesses - witnesses.len();
            solve_single_stage(
                topo_w1,
                inv1,
                p,
                mode,
                &buf_ct,
                &out_res_modp,
                &buf_cribs,
                &mut scratch,
                &mut nodes,
                rem_need,
                &mut inner_sols,
            );
            for (pi1, key) in inner_sols.drain(..) {
                assert!(
                    verify_witness_on_cribs(
                        n,
                        ct_idx,
                        cribs_pt_idx,
                        w1,
                        &pi1,
                        inv1,
                        w2,
                        pi2,
                        inv2,
                        layer,
                        p,
                        mode,
                        &key
                    ),
                    "Witness self-check failed in w1>w2 branch!"
                );
                witnesses.push(Witness {
                    pi1,
                    pi2: pi2.to_vec(),
                    key,
                });
                if witnesses.len() >= max_witnesses {
                    return ("witness_found", outer_checked, nodes, witnesses);
                }
            }
        }
    }

    if witnesses.is_empty() {
        ("exact_zero", outer_checked, nodes, witnesses)
    } else {
        ("witness_found", outer_checked, nodes, witnesses)
    }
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

fn brute_oracle_exists(
    n: usize,
    ct_idx: &[u8],
    cribs: &[(usize, u8)],
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    p: usize,
    mode: u8,
) -> bool {
    let mut t1 = vec![0usize; n];
    let mut t2 = vec![0usize; n];
    let mut p1 = PermIter::new(w1);
    while let Some(pi1) = p1.next_perm() {
        fill_stage_map(n, w1, pi1, inv1, &mut t1);
        let mut p2 = PermIter::new(w2);
        while let Some(pi2) = p2.next_perm() {
            fill_stage_map(n, w2, pi2, inv2, &mut t2);
            let mut key = [255u8; MAX_P];
            let mut ok = true;
            for &(u, pt) in cribs {
                let v = t1[u];
                let z = t2[v];
                let res = match layer {
                    Layer::ST1T2 => u % p,
                    Layer::T1ST2 => v % p,
                    Layer::T1T2S => z % p,
                };
                let kv = k_req_val(pt, ct_idx[z], mode);
                if key[res] == 255 {
                    key[res] = kv;
                } else if key[res] != kv {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
    }
    false
}

/// Runs 1,440 brute-force equivalence checks on prime length N = 29:
///   Width pairs: same-width (4,4) and non-consecutive (3,5), (5,3)
///   All 4 directions x all 3 layers x 2 alphabets x 2 modes x p = 2..6 = 720 settings
///   Tested on BOTH planted-SAT instances (720) and random instances (720) = 1,440 checks.
fn run_n29_oracle(alphas: &[AlphabetData; 2]) -> (usize, usize, usize, usize) {
    let n = 29usize;
    let crib_pos = [4usize, 5, 6, 7, 8, 19, 20, 21];
    let mut rng = Rng64(0x2790_2026_1219_CAFE);

    let mut topos: HashMap<usize, SingleStageTopology> = HashMap::new();
    let mut eq_tbls: HashMap<usize, OuterInvEquivTable> = HashMap::new();
    for &w in &[3usize, 4, 5] {
        topos.insert(w, SingleStageTopology::new(n, w));
        eq_tbls.insert(w, OuterInvEquivTable::build(n, w, &crib_pos));
    }

    let mut total = 0usize;
    let mut passed = 0usize;
    let mut sat_cases = 0usize;
    let mut unsat_cases = 0usize;

    for &(w1, w2) in &[(4usize, 4usize), (3, 5), (5, 3)] {
        for &inv1 in &[false, true] {
            for &inv2 in &[false, true] {
                for &layer in &[Layer::ST1T2, Layer::T1ST2, Layer::T1T2S] {
                    for a_idx in 0..2 {
                        for mode in 0..2u8 {
                            for p in 2..=6usize {
                                for trial_planted in [true, false] {
                                    let pt_raw: Vec<u8> =
                                        (0..n).map(|_| rng.gen_range(26) as u8).collect();
                                    let pt_idx: Vec<u8> = pt_raw
                                        .iter()
                                        .map(|&c| alphas[a_idx].to_idx[c as usize])
                                        .collect();
                                    let cribs: Vec<(usize, u8)> =
                                        crib_pos.iter().map(|&u| (u, pt_idx[u])).collect();

                                    let ct_idx: Vec<u8> = if trial_planted {
                                        let mut pi1: Vec<usize> = (0..w1).collect();
                                        let mut pi2: Vec<usize> = (0..w2).collect();
                                        rng.shuffle(&mut pi1);
                                        rng.shuffle(&mut pi2);
                                        let key: Vec<u8> =
                                            (0..p).map(|_| rng.gen_range(26) as u8).collect();
                                        encrypt_double(
                                            &pt_idx, w1, &pi1, inv1, w2, &pi2, inv2, layer, &key,
                                            mode,
                                        )
                                    } else {
                                        (0..n).map(|_| rng.gen_range(26) as u8).collect()
                                    };

                                    let bf = brute_oracle_exists(
                                        n, &ct_idx, &cribs, w1, w2, inv1, inv2, layer, p, mode,
                                    );
                                    let (st, _, _, wits) = solve_double(
                                        n,
                                        &ct_idx,
                                        &cribs,
                                        w1,
                                        w2,
                                        inv1,
                                        inv2,
                                        layer,
                                        p,
                                        mode,
                                        &topos[&w1],
                                        &topos[&w2],
                                        if inv1 { Some(&eq_tbls[&w1]) } else { None },
                                        1,
                                        None,
                                    );
                                    let fast = st == "witness_found";
                                    total += 1;
                                    if bf {
                                        sat_cases += 1;
                                    } else {
                                        unsat_cases += 1;
                                    }
                                    if trial_planted {
                                        assert!(bf, "Planted N=29 oracle instance must be SAT!");
                                    }
                                    if bf == fast && (!fast || !wits.is_empty()) {
                                        passed += 1;
                                    } else {
                                        panic!(
                                            "ORACLE MISMATCH: w=({},{}) inv=({},{}) layer={:?} a={} mode={} p={} planted={} bf={} fast={}",
                                            w1, w2, inv1, inv2, layer, a_idx, mode, p, trial_planted, bf, fast
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (passed, total, sat_cases, unsat_cases)
}

struct JobSpec {
    job_id: usize,
    tag: String,
    ct_str: String,
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    alpha_idx: usize,
    mode: u8,
    p: usize,
    max_witnesses: usize,
}

struct JobOut {
    job_id: usize,
    tag: String,
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: &'static str,
    alpha_idx: usize,
    mode: u8,
    p: usize,
    status: &'static str,
    outer_checked: u64,
    nodes: u64,
    elapsed_ms: u64,
    witnesses: Vec<Witness>,
}

fn fmt_usize_slice(v: &[usize]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn fmt_u8_slice(v: &[u8]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut jobs_path = String::new();
    let mut std_alpha_s = String::new();
    let mut kry_alpha_s = String::new();
    let mut cribs_spec_s = String::new();
    let mut out_path = String::new();
    let mut n_threads = 4usize;
    let mut timeout_secs = 600u64;
    let mut n_len = 97usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--jobs" => {
                jobs_path = args[i + 1].clone();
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
                // Format: "21:EASTNORTHEAST,63:BERLINCLOCK" or "21:EASTNORTHEAST"
                cribs_spec_s = args[i + 1].clone();
                i += 2;
            }
            "--out" => {
                out_path = args[i + 1].clone();
                i += 2;
            }
            "--threads" => {
                n_threads = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--timeout-secs" => {
                timeout_secs = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--n-len" => {
                n_len = args[i + 1].parse().unwrap();
                i += 2;
            }
            other => panic!("unknown arg: {}", other),
        }
    }
    assert!(
        !jobs_path.is_empty()
            && !std_alpha_s.is_empty()
            && !kry_alpha_s.is_empty()
            && !cribs_spec_s.is_empty()
            && !out_path.is_empty(),
        "missing required CLI arguments"
    );

    let alphas = [
        AlphabetData::new(&std_alpha_s),
        AlphabetData::new(&kry_alpha_s),
    ];

    let t_oracle = Instant::now();
    let (oracle_pass, oracle_total, oracle_sat, oracle_unsat) = run_n29_oracle(&alphas);
    let oracle_ms = t_oracle.elapsed().as_millis() as u64;

    // Parse crib segments
    let mut crib_raw_chars: Vec<(usize, u8)> = Vec::new();
    for seg in cribs_spec_s.split(',') {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let mut parts = seg.split(':');
        let start_pos: usize = parts.next().unwrap().parse().unwrap();
        let word = parts.next().unwrap();
        for (off, b) in word.bytes().enumerate() {
            assert!(b >= b'A' && b <= b'Z');
            crib_raw_chars.push((start_pos + off, b - b'A'));
        }
    }
    crib_raw_chars.sort_by_key(|x| x.0);
    let crib_positions: Vec<usize> = crib_raw_chars.iter().map(|x| x.0).collect();

    let cribs_by_alpha: [Vec<(usize, u8)>; 2] = [
        crib_raw_chars
            .iter()
            .map(|&(pos, ch)| (pos, alphas[0].to_idx[ch as usize]))
            .collect(),
        crib_raw_chars
            .iter()
            .map(|&(pos, ch)| (pos, alphas[1].to_idx[ch as usize]))
            .collect(),
    ];

    // Parse job TSV:
    // tag \t ct_str \t w1 \t w2 \t inv1 \t inv2 \t layer \t alpha_idx \t mode \t p \t max_witnesses
    let file = File::open(&jobs_path).expect("failed to open jobs file");
    let reader = BufReader::new(file);
    let mut jobs = Vec::new();
    let mut widths_used: Vec<usize> = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        assert!(
            parts.len() >= 10,
            "bad job line {}: expected >=10 fields",
            idx
        );
        let ct_s = parts[1].to_string();
        assert_eq!(ct_s.len(), n_len);
        let w1: usize = parts[2].parse().unwrap();
        let w2: usize = parts[3].parse().unwrap();
        let max_w = if parts.len() >= 11 {
            parts[10].parse().unwrap()
        } else {
            1usize
        };
        if !widths_used.contains(&w1) {
            widths_used.push(w1);
        }
        if !widths_used.contains(&w2) {
            widths_used.push(w2);
        }
        jobs.push(JobSpec {
            job_id: jobs.len(),
            tag: parts[0].to_string(),
            ct_str: ct_s,
            w1,
            w2,
            inv1: parts[4].parse::<u8>().unwrap() != 0,
            inv2: parts[5].parse::<u8>().unwrap() != 0,
            layer: Layer::from_str(parts[6]),
            alpha_idx: parts[7].parse().unwrap(),
            mode: parts[8].parse().unwrap(),
            p: parts[9].parse().unwrap(),
            max_witnesses: max_w,
        });
    }

    // Precompute topologies & outer `inv1` equivalence tables once across all jobs
    let mut topos_map: HashMap<usize, SingleStageTopology> = HashMap::new();
    let mut eq_map: HashMap<usize, OuterInvEquivTable> = HashMap::new();
    for &w in &widths_used {
        topos_map.insert(w, SingleStageTopology::new(n_len, w));
        eq_map.insert(w, OuterInvEquivTable::build(n_len, w, &crib_positions));
    }

    let total_jobs = jobs.len();
    let jobs_arc = Arc::new(jobs);
    let alphas_arc = Arc::new(alphas);
    let cribs_arc = Arc::new(cribs_by_alpha);
    let topos_arc = Arc::new(topos_map);
    let eq_arc = Arc::new(eq_map);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let out_vec: Arc<Mutex<Vec<JobOut>>> = Arc::new(Mutex::new(Vec::with_capacity(total_jobs)));

    let t_start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..n_threads {
        let jobs_c = Arc::clone(&jobs_arc);
        let alphas_c = Arc::clone(&alphas_arc);
        let cribs_c = Arc::clone(&cribs_arc);
        let topos_c = Arc::clone(&topos_arc);
        let eq_c = Arc::clone(&eq_arc);
        let idx_c = Arc::clone(&next_idx);
        let out_c = Arc::clone(&out_vec);

        handles.push(thread::spawn(move || {
            let mut local_outs = Vec::new();
            loop {
                let j = idx_c.fetch_add(1, Ordering::Relaxed);
                if j >= jobs_c.len() {
                    break;
                }
                let job = &jobs_c[j];
                let alpha = &alphas_c[job.alpha_idx];
                let ct_idx: Vec<u8> = job
                    .ct_str
                    .bytes()
                    .map(|b| alpha.to_idx[(b - b'A') as usize])
                    .collect();

                let t0 = Instant::now();
                let dl = if timeout_secs > 0 {
                    Some(t0 + Duration::from_secs(timeout_secs))
                } else {
                    None
                };
                let (status, outer_checked, nodes, witnesses) = solve_double(
                    n_len,
                    &ct_idx,
                    &cribs_c[job.alpha_idx],
                    job.w1,
                    job.w2,
                    job.inv1,
                    job.inv2,
                    job.layer,
                    job.p,
                    job.mode,
                    &topos_c[&job.w1],
                    &topos_c[&job.w2],
                    if job.inv1 {
                        Some(&eq_c[&job.w1])
                    } else {
                        None
                    },
                    job.max_witnesses,
                    dl,
                );
                let elapsed_ms = t0.elapsed().as_millis() as u64;
                local_outs.push(JobOut {
                    job_id: job.job_id,
                    tag: job.tag.clone(),
                    w1: job.w1,
                    w2: job.w2,
                    inv1: job.inv1,
                    inv2: job.inv2,
                    layer: job.layer.name(),
                    alpha_idx: job.alpha_idx,
                    mode: job.mode,
                    p: job.p,
                    status,
                    outer_checked,
                    nodes,
                    elapsed_ms,
                    witnesses,
                });
                if local_outs.len() >= 128 {
                    let mut g = out_c.lock().unwrap();
                    g.append(&mut local_outs);
                }
            }
            if !local_outs.is_empty() {
                let mut g = out_c.lock().unwrap();
                g.append(&mut local_outs);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let total_sec = t_start.elapsed().as_secs_f64();

    let mut results = out_vec.lock().unwrap();
    results.sort_by_key(|r| r.job_id);

    let mut f = File::create(&out_path).expect("failed to create output json");
    writeln!(f, "{{").unwrap();
    writeln!(
        f,
        "  \"oracle_n29\": {{\"passed\": {}, \"total\": {}, \"sat_cases\": {}, \"unsat_cases\": {}, \"elapsed_ms\": {}}},",
        oracle_pass, oracle_total, oracle_sat, oracle_unsat, oracle_ms
    )
    .unwrap();
    writeln!(f, "  \"total_jobs\": {},", results.len()).unwrap();
    writeln!(f, "  \"threads\": {},", n_threads).unwrap();
    writeln!(f, "  \"total_elapsed_sec\": {:.4},", total_sec).unwrap();
    writeln!(f, "  \"jobs\": [").unwrap();
    for (idx, r) in results.iter().enumerate() {
        let comma = if idx + 1 == results.len() { "" } else { "," };
        let mut wits_s = String::from("[");
        for (wi, w) in r.witnesses.iter().enumerate() {
            if wi > 0 {
                wits_s.push_str(", ");
            }
            wits_s.push_str(&format!(
                "{{\"pi1\": [{}], \"pi2\": [{}], \"key\": [{}]}}",
                fmt_usize_slice(&w.pi1),
                fmt_usize_slice(&w.pi2),
                fmt_u8_slice(&w.key)
            ));
        }
        wits_s.push(']');
        writeln!(
            f,
            "    {{\"job_id\": {}, \"tag\": \"{}\", \"w1\": {}, \"w2\": {}, \"inv1\": {}, \"inv2\": {}, \"layer\": \"{}\", \"alpha_idx\": {}, \"mode\": {}, \"p\": {}, \"status\": \"{}\", \"outer_checked\": {}, \"nodes\": {}, \"elapsed_ms\": {}, \"witnesses\": {}}}{}",
            r.job_id,
            r.tag,
            r.w1,
            r.w2,
            r.inv1,
            r.inv2,
            r.layer,
            r.alpha_idx,
            r.mode,
            r.p,
            r.status,
            r.outer_checked,
            r.nodes,
            r.elapsed_ms,
            wits_s,
            comma
        )
        .unwrap();
    }
    writeln!(f, "  ]").unwrap();
    writeln!(f, "}}").unwrap();
}
