//! Exact exhaustive solver for double ragged unpadded columnar transposition x PT/CT-Autokey
//! across all unknown initial primers K in Z_m^L (L = 1..12), all 4 transposition directions,
//! all 3 substitution layers (S_T1_T2, middle sandwich T1_S_T2, T1_T2_S), STD/KRYPTOS alphabets,
//! and all 3 modes (Vig, Beau, Var).
//!
//! Verified at startup against a 1,728-case full brute-force oracle on prime length N = 19,
//! modulus M = 5 across (3,3), (3,4), (4,3) x all 4 directions x all 3 layers x PT/CT x 3 modes
//! x L = 1..4 (enumerating every pi1 x pi2 x 5^L primer tuple explicitly).

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_W: usize = 12;
const MAX_L: usize = 16;
const MAX_N: usize = 128;
const INVALID_REQ: u8 = 254;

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

/// mode: 0 = Vig (y = x + s), 1 = Beau (y = s - x), 2 = Var (y = x - s) mod m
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

fn autokey_sub_encrypt(x: &[u8], primer: &[u8], is_ct: bool, mode: u8, m: u8) -> Vec<u8> {
    let n = x.len();
    let l = primer.len();
    let mut y = vec![0u8; n];
    for i in 0..n {
        let s = if i < l {
            primer[i]
        } else if is_ct {
            y[i - l]
        } else {
            x[i - l]
        };
        y[i] = enc_m(x[i], s, mode, m);
    }
    y
}

#[allow(clippy::too_many_arguments)]
fn encrypt_double_autokey(
    pt_idx: &[u8],
    w1: usize,
    pi1: &[usize],
    inv1: bool,
    w2: usize,
    pi2: &[usize],
    inv2: bool,
    layer: Layer,
    is_ct: bool,
    primer: &[u8],
    mode: u8,
    m: u8,
) -> Vec<u8> {
    let n = pt_idx.len();
    let mut t1 = vec![0usize; n];
    let mut t2 = vec![0usize; n];
    fill_stage_map(n, w1, pi1, inv1, &mut t1);
    fill_stage_map(n, w2, pi2, inv2, &mut t2);

    match layer {
        Layer::ST1T2 => {
            let y = autokey_sub_encrypt(pt_idx, primer, is_ct, mode, m);
            let mut ct = vec![0u8; n];
            for u in 0..n {
                ct[t2[t1[u]]] = y[u];
            }
            ct
        }
        Layer::T1ST2 => {
            let mut x = vec![0u8; n];
            for u in 0..n {
                x[t1[u]] = pt_idx[u];
            }
            let y = autokey_sub_encrypt(&x, primer, is_ct, mode, m);
            let mut ct = vec![0u8; n];
            for v in 0..n {
                ct[t2[v]] = y[v];
            }
            ct
        }
        Layer::T1T2S => {
            let mut x = vec![0u8; n];
            for u in 0..n {
                x[t2[t1[u]]] = pt_idx[u];
            }
            autokey_sub_encrypt(&x, primer, is_ct, mode, m)
        }
    }
}

/// Given fixed `(pi1, pi2)`, reconstruct the initial primer `K[0..L-1]` (`255` for unconstrained
/// slots) and verify all cribs match under exact autokey decryption.
#[allow(clippy::too_many_arguments)]
fn recover_and_verify_primer(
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
    is_ct: bool,
    l: usize,
    mode: u8,
    m: u8,
) -> Option<Vec<u8>> {
    if pi1.len() != w1 || pi2.len() != w2 {
        return None;
    }
    let mut t1 = [0usize; MAX_N];
    let mut t2 = [0usize; MAX_N];
    fill_stage_map(n, w1, pi1, inv1, &mut t1[0..n]);
    fill_stage_map(n, w2, pi2, inv2, &mut t2[0..n]);

    // Align autokey input cribs `x_crib[0..n]` (255 if unknown) and full autokey output `y[0..n]`
    let mut x_crib = [255u8; MAX_N];
    let mut y = [0u8; MAX_N];
    match layer {
        Layer::ST1T2 => {
            for &(u, pt) in cribs {
                x_crib[u] = pt;
            }
            for u in 0..n {
                y[u] = ct_idx[t2[t1[u]]];
            }
        }
        Layer::T1ST2 => {
            for &(u, pt) in cribs {
                x_crib[t1[u]] = pt;
            }
            for v in 0..n {
                y[v] = ct_idx[t2[v]];
            }
        }
        Layer::T1T2S => {
            for &(u, pt) in cribs {
                x_crib[t2[t1[u]]] = pt;
            }
            y[0..n].copy_from_slice(ct_idx);
        }
    }

    let mut primer = vec![255u8; l];
    if is_ct {
        for r in 0..l {
            if x_crib[r] != 255 {
                primer[r] = req_s(x_crib[r], y[r], mode, m);
            }
        }
        // Verify all positions i = 0..n
        for i in 0..n {
            if x_crib[i] != 255 {
                let s = if i < l {
                    if primer[i] == 255 { 0 } else { primer[i] }
                } else {
                    y[i - l]
                };
                if dec_m(y[i], s, mode, m) != x_crib[i] {
                    return None;
                }
            }
        }
    } else {
        for r in 0..l {
            let mut first_crib_pos: Option<usize> = None;
            let mut idx = r;
            while idx < n {
                if x_crib[idx] != 255 {
                    first_crib_pos = Some(idx);
                    break;
                }
                idx += l;
            }
            if let Some(c0) = first_crib_pos {
                let mut cur_x = x_crib[c0];
                let mut pos = c0;
                while pos >= l {
                    cur_x = req_s(cur_x, y[pos], mode, m);
                    pos -= l;
                }
                debug_assert_eq!(pos, r);
                let k_r = req_s(cur_x, y[r], mode, m);
                primer[r] = k_r;

                // Forward-verify entire residue class r
                let mut s = k_r;
                let mut q = r;
                while q < n {
                    let x_dec = dec_m(y[q], s, mode, m);
                    if x_crib[q] != 255 && x_dec != x_crib[q] {
                        return None;
                    }
                    s = x_dec;
                    q += l;
                }
            }
        }
    }
    Some(primer)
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
                    assert!(eid < 64);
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
                    assert!(eid < 64);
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
    pi
}

// ─────────────────────────────────────────────────────────────────────────────
// TYPE I SINGLE-STAGE SOLVER (Output Y[0..n] fully known -> table lookup req_k0)
// ─────────────────────────────────────────────────────────────────────────────

struct Type1Scratch {
    buckets: [[(usize, u8); 24]; MAX_W],
    counts: [usize; MAX_W],
    active_cols: [usize; MAX_W],
    assigned_edge: [usize; MAX_W],
    key: [u8; MAX_L],
    edge_cribs: [[(usize, u8); 24]; 64],
    edge_crib_cnt: [usize; 64],
    edge_valid_cols: [u32; 64],
    path_col: [usize; MAX_W],
    path_is_long: [bool; MAX_W],
}

impl Type1Scratch {
    fn new() -> Self {
        Self {
            buckets: [[(0, 0); 24]; MAX_W],
            counts: [0; MAX_W],
            active_cols: [0; MAX_W],
            assigned_edge: [0; MAX_W],
            key: [255; MAX_L],
            edge_cribs: [[(0, 0); 24]; 64],
            edge_crib_cnt: [0; 64],
            edge_valid_cols: [0; 64],
            path_col: [255; MAX_W],
            path_is_long: [false; MAX_W],
        }
    }
}

/// Build `(p_eff, res_at_y, req_k0_at_y)` from known autokey output `y_known[0..n]`.
fn build_type1_tables_from_y(
    n: usize,
    y_known: &[u8],
    is_ct: bool,
    l: usize,
    mode: u8,
    m: u8,
    res_out: &mut [u8; MAX_N],
    req_out: &mut [[u8; 26]; MAX_N],
) -> usize {
    if is_ct {
        for idx in 0..n {
            res_out[idx] = 0;
            if idx < l {
                for pt in 0..(m as usize) {
                    req_out[idx][pt] = 0;
                }
            } else {
                let x_expected = dec_m(y_known[idx], y_known[idx - l], mode, m) as usize;
                for pt in 0..(m as usize) {
                    req_out[idx][pt] = if pt == x_expected { 0 } else { INVALID_REQ };
                }
            }
        }
        0usize
    } else {
        for r in 0..l {
            let mut idx = r;
            while idx < n {
                res_out[idx] = r as u8;
                idx += l;
            }
            for k0 in 0..m {
                let mut s = k0;
                let mut q = r;
                while q < n {
                    let x_val = dec_m(y_known[q], s, mode, m);
                    req_out[q][x_val as usize] = k0;
                    s = x_val;
                    q += l;
                }
            }
        }
        l
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_type1_stage(
    topo: &SingleStageTopology,
    is_inv: bool,
    p_eff: usize,
    res_at_out: &[u8; MAX_N],
    req_at_out: &[[u8; 26]; MAX_N],
    cribs: &[(usize, u8)],
    sc: &mut Type1Scratch,
    nodes: &mut u64,
    max_collect: usize,
    out_pis: &mut Vec<Vec<usize>>,
) {
    let w = topo.w;
    if !is_inv {
        for c in 0..w {
            sc.counts[c] = 0;
        }
        for &(in_pos, pt) in cribs {
            let c = in_pos % w;
            let idx = sc.counts[c];
            sc.buckets[c][idx] = (in_pos / w, pt);
            sc.counts[c] = idx + 1;
        }
        let mut n_act = 0usize;
        for c in 0..w {
            if sc.counts[c] > 0 {
                sc.active_cols[n_act] = c;
                n_act += 1;
            }
        }

        let mut col_dom = [0u64; MAX_W];
        for ai in 0..n_act {
            let col = sc.active_cols[ai];
            let cnt = sc.counts[col];
            let cand = if col < topo.rem {
                topo.long_edges_mask
            } else {
                topo.short_edges_mask
            };
            let mut dom = 0u64;
            let mut em = cand;
            while em != 0 {
                let eid = em.trailing_zeros() as usize;
                em &= em - 1;
                let base = topo.edges[eid].base;
                let mut ok = true;
                if p_eff == 0 {
                    for i in 0..cnt {
                        let (row, pt) = sc.buckets[col][i];
                        if req_at_out[base + row][pt as usize] == INVALID_REQ {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    let mut tmp_k = [255u8; MAX_L];
                    for i in 0..cnt {
                        let (row, pt) = sc.buckets[col][i];
                        let out_pos = base + row;
                        let kv = req_at_out[out_pos][pt as usize];
                        if kv == INVALID_REQ {
                            ok = false;
                            break;
                        }
                        let r = res_at_out[out_pos] as usize;
                        if tmp_k[r] == 255 {
                            tmp_k[r] = kv;
                        } else if tmp_k[r] != kv {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    dom |= 1u64 << eid;
                }
            }
            if dom == 0 {
                return;
            }
            col_dom[ai] = dom;
        }

        for r in 0..p_eff {
            sc.key[r] = 255;
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_t1_fwd(
            placed_mask: u32,
            n_act: usize,
            p_eff: usize,
            res_at_out: &[u8; MAX_N],
            req_at_out: &[[u8; 26]; MAX_N],
            topo: &SingleStageTopology,
            dom: &[u64; MAX_W],
            sc: &mut Type1Scratch,
            nodes: &mut u64,
            max_collect: usize,
            out_pis: &mut Vec<Vec<usize>>,
        ) {
            *nodes += 1;
            if placed_mask == (1u32 << n_act) - 1 {
                out_pis.push(reconstruct_pi_from_edges(
                    topo,
                    n_act,
                    &sc.active_cols,
                    &sc.assigned_edge,
                ));
                return;
            }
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

                let mut set_mask = 0u16;
                let mut key_ok = true;
                if p_eff > 0 {
                    let base = topo.edges[eid].base;
                    for i in 0..cnt {
                        let (row, pt) = sc.buckets[col][i];
                        let out_pos = base + row;
                        let r = res_at_out[out_pos] as usize;
                        let kv = req_at_out[out_pos][pt as usize];
                        if sc.key[r] == 255 {
                            sc.key[r] = kv;
                            set_mask |= 1u16 << r;
                        } else if sc.key[r] != kv {
                            key_ok = false;
                            break;
                        }
                    }
                }

                if key_ok {
                    sc.assigned_edge[best_ai] = eid;
                    dfs_t1_fwd(
                        next_placed,
                        n_act,
                        p_eff,
                        res_at_out,
                        req_at_out,
                        topo,
                        &next_dom,
                        sc,
                        nodes,
                        max_collect,
                        out_pis,
                    );
                }

                let mut m = set_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    sc.key[r] = 255;
                    m &= m - 1;
                }
                if out_pis.len() >= max_collect {
                    return;
                }
            }
        }

        dfs_t1_fwd(
            0,
            n_act,
            p_eff,
            res_at_out,
            req_at_out,
            topo,
            &col_dom,
            sc,
            nodes,
            max_collect,
            out_pis,
        );
    } else {
        let mut crib_at = [255u8; MAX_N];
        for &(in_pos, pt) in cribs {
            crib_at[in_pos] = pt;
        }
        let n_edges = topo.edges.len();
        for eid in 0..n_edges {
            let e = topo.edges[eid];
            let mut scnt = 0usize;
            for row in 0..e.len {
                let pt = crib_at[e.base + row];
                if pt != 255 {
                    sc.edge_cribs[eid][scnt] = (row, pt);
                    scnt += 1;
                }
            }
            sc.edge_crib_cnt[eid] = scnt;
            if scnt == 0 {
                sc.edge_valid_cols[eid] = if e.is_long {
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
                    let mut ok = true;
                    if p_eff == 0 {
                        for i in 0..scnt {
                            let (row, pt) = sc.edge_cribs[eid][i];
                            if req_at_out[row * w + col][pt as usize] == INVALID_REQ {
                                ok = false;
                                break;
                            }
                        }
                    } else {
                        let mut tmp_k = [255u8; MAX_L];
                        for i in 0..scnt {
                            let (row, pt) = sc.edge_cribs[eid][i];
                            let out_pos = row * w + col;
                            let kv = req_at_out[out_pos][pt as usize];
                            if kv == INVALID_REQ {
                                ok = false;
                                break;
                            }
                            let r = res_at_out[out_pos] as usize;
                            if tmp_k[r] == 255 {
                                tmp_k[r] = kv;
                            } else if tmp_k[r] != kv {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        cm |= 1u32 << col;
                    }
                }
                sc.edge_valid_cols[eid] = cm;
            }
        }

        let mut can_reach = [false; 64];
        can_reach[topo.goal_v] = true;
        for vid in (0..topo.goal_v).rev() {
            let mut r = false;
            if let Some(eid) = topo.out_long_edge[vid] {
                if sc.edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                    r = true;
                }
            }
            if !r {
                if let Some(eid) = topo.out_short_edge[vid] {
                    if sc.edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                        r = true;
                    }
                }
            }
            can_reach[vid] = r;
        }
        if !can_reach[0] {
            return;
        }

        for r in 0..p_eff {
            sc.key[r] = 255;
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_t1_inv(
            rank: usize,
            vid: usize,
            used_cols: u32,
            p_eff: usize,
            res_at_out: &[u8; MAX_N],
            req_at_out: &[[u8; 26]; MAX_N],
            can_reach: &[bool; 64],
            topo: &SingleStageTopology,
            sc: &mut Type1Scratch,
            nodes: &mut u64,
            max_collect: usize,
            out_pis: &mut Vec<Vec<usize>>,
        ) {
            *nodes += 1;
            let w = topo.w;
            if rank == w {
                let mut used_c = [false; MAX_W];
                for r in 0..w {
                    if sc.path_col[r] != 255 {
                        used_c[sc.path_col[r]] = true;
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
                out_pis.push(pi);
                return;
            }

            let try_edges = [topo.out_long_edge[vid], topo.out_short_edge[vid]];
            for eid in try_edges.iter().copied().flatten() {
                let next_v = topo.edges[eid].to_v;
                if !can_reach[next_v] || sc.edge_valid_cols[eid] == 0 {
                    continue;
                }
                sc.path_is_long[rank] = topo.edges[eid].is_long;
                let cnt = sc.edge_crib_cnt[eid];
                if cnt == 0 {
                    sc.path_col[rank] = 255;
                    dfs_t1_inv(
                        rank + 1,
                        next_v,
                        used_cols,
                        p_eff,
                        res_at_out,
                        req_at_out,
                        can_reach,
                        topo,
                        sc,
                        nodes,
                        max_collect,
                        out_pis,
                    );
                    if out_pis.len() >= max_collect {
                        return;
                    }
                } else {
                    let mut cm = sc.edge_valid_cols[eid] & !used_cols;
                    while cm != 0 {
                        let col = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        let mut set_mask = 0u16;
                        let mut ok = true;
                        if p_eff > 0 {
                            for i in 0..cnt {
                                let (row, pt) = sc.edge_cribs[eid][i];
                                let out_pos = row * w + col;
                                let r = res_at_out[out_pos] as usize;
                                let kv = req_at_out[out_pos][pt as usize];
                                if sc.key[r] == 255 {
                                    sc.key[r] = kv;
                                    set_mask |= 1u16 << r;
                                } else if sc.key[r] != kv {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            sc.path_col[rank] = col;
                            dfs_t1_inv(
                                rank + 1,
                                next_v,
                                used_cols | (1u32 << col),
                                p_eff,
                                res_at_out,
                                req_at_out,
                                can_reach,
                                topo,
                                sc,
                                nodes,
                                max_collect,
                                out_pis,
                            );
                        }
                        let mut m = set_mask;
                        while m != 0 {
                            let r = m.trailing_zeros() as usize;
                            sc.key[r] = 255;
                            m &= m - 1;
                        }
                        if out_pis.len() >= max_collect {
                            return;
                        }
                    }
                }
            }
        }

        dfs_t1_inv(
            0,
            0,
            0,
            p_eff,
            res_at_out,
            req_at_out,
            &can_reach,
            topo,
            sc,
            nodes,
            max_collect,
            out_pis,
        );
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TYPE II SINGLE-STAGE SOLVER (Input X constrained at cribs -> Autokey -> T_inner -> C_eff)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct TimeAutokeyRelations {
    /// `(time_i, expected_y)` from PT-autokey adjacent cribs `c_{j+1} == c_j + L`
    unary_time: Vec<(usize, u8)>,
    /// `(time_prev, time_cur, pt_cur)` from CT-autokey `time_cur >= L`
    binary_time: Vec<(usize, usize, u8)>,
    /// `(start_pt, end_pt, chain_times[c_j+L ..= c_{j+1}])` with `len >= 2` from PT-autokey
    chains_time: Vec<(u8, u8, Vec<usize>)>,
    /// Sorted unique time indices appearing in any constraint above
    active_times: Vec<usize>,
}

impl TimeAutokeyRelations {
    fn build(n: usize, time_cribs: &[(usize, u8)], is_ct: bool, l: usize, mode: u8, m: u8) -> Self {
        let mut unary_time = Vec::new();
        let mut binary_time = Vec::new();
        let mut chains_time = Vec::new();
        let mut active_flag = [false; MAX_N];

        if is_ct {
            for &(ti, pt) in time_cribs {
                if ti >= l {
                    binary_time.push((ti - l, ti, pt));
                    active_flag[ti - l] = true;
                    active_flag[ti] = true;
                }
            }
        } else {
            let mut crib_at = [255u8; MAX_N];
            for &(ti, pt) in time_cribs {
                crib_at[ti] = pt;
            }
            for r in 0..l {
                let mut prev_c: Option<(usize, u8)> = None;
                let mut q = r;
                while q < n {
                    if crib_at[q] != 255 {
                        let cur_pt = crib_at[q];
                        if let Some((c0, pt0)) = prev_c {
                            if q == c0 + l {
                                let req_y = enc_m(cur_pt, pt0, mode, m);
                                unary_time.push((q, req_y));
                                active_flag[q] = true;
                            } else {
                                let mut steps = Vec::new();
                                let mut s = c0 + l;
                                while s <= q {
                                    steps.push(s);
                                    active_flag[s] = true;
                                    s += l;
                                }
                                chains_time.push((pt0, cur_pt, steps));
                            }
                        }
                        prev_c = Some((q, cur_pt));
                    }
                    q += l;
                }
            }
        }

        let active_times: Vec<usize> = (0..n).filter(|&t| active_flag[t]).collect();
        Self {
            unary_time,
            binary_time,
            chains_time,
            active_times,
        }
    }
}

struct MappedBinaryEq {
    pos0: usize,
    pos1: usize,
    pt1: u8,
    req_ai_mask: u32,
    max_pos: usize,
}

struct MappedChainEq {
    start_pt: u8,
    end_pt: u8,
    steps_pos: [usize; MAX_N],
    n_steps: usize,
    req_ai_mask: u32,
    max_pos: usize,
}

#[allow(clippy::too_many_arguments)]
fn solve_type2_stage(
    topo: &SingleStageTopology,
    is_inv: bool,
    mode: u8,
    m: u8,
    ct_eff: &[u8],
    rels: &TimeAutokeyRelations,
    in_pos_of_time: &[usize], // identity `0..n` when Autokey is directly before inner stage
    nodes: &mut u64,
    max_collect: usize,
    out_pis: &mut Vec<Vec<usize>>,
) {
    let w = topo.w;

    if !is_inv {
        let mut is_act_col = [false; MAX_W];
        for &t in &rels.active_times {
            is_act_col[in_pos_of_time[t] % w] = true;
        }
        let mut active_cols = [0usize; MAX_W];
        let mut col_to_ai = [255usize; MAX_W];
        let mut n_act = 0usize;
        for c in 0..w {
            if is_act_col[c] {
                active_cols[n_act] = c;
                col_to_ai[c] = n_act;
                n_act += 1;
            }
        }
        if n_act == 0 {
            out_pis.push((0..w).collect());
            return;
        }

        // Group unary constraints by column
        let mut col_unaries: [Vec<(usize, u8)>; MAX_W] = Default::default();
        for &(t, req_y) in &rels.unary_time {
            let pos = in_pos_of_time[t];
            col_unaries[pos % w].push((pos / w, req_y));
        }

        let mut same_col_bins: [Vec<(usize, usize, u8)>; MAX_W] = Default::default();
        let mut cross_bins: Vec<MappedBinaryEq> = Vec::with_capacity(rels.binary_time.len());
        for &(t0, t1, pt1) in &rels.binary_time {
            let pos0 = in_pos_of_time[t0];
            let pos1 = in_pos_of_time[t1];
            let c0 = pos0 % w;
            let c1 = pos1 % w;
            if c0 == c1 {
                same_col_bins[c0].push((pos0 / w, pos1 / w, pt1));
            } else {
                let ai0 = col_to_ai[c0];
                let ai1 = col_to_ai[c1];
                cross_bins.push(MappedBinaryEq {
                    pos0,
                    pos1,
                    pt1,
                    req_ai_mask: (1u32 << ai0) | (1u32 << ai1),
                    max_pos: pos0.max(pos1),
                });
            }
        }

        let mut same_col_chains: [Vec<usize>; MAX_W] = Default::default();
        let mut all_chains: Vec<MappedChainEq> = Vec::with_capacity(rels.chains_time.len());
        let mut cross_chain_indices: Vec<usize> = Vec::new();

        for (start_pt, end_pt, steps_t) in &rels.chains_time {
            let mut steps_pos = [0usize; MAX_N];
            let mut mask = 0u32;
            let mut max_p = 0usize;
            for (idx, &t) in steps_t.iter().enumerate() {
                let pos = in_pos_of_time[t];
                steps_pos[idx] = pos;
                mask |= 1u32 << col_to_ai[pos % w];
                if pos > max_p {
                    max_p = pos;
                }
            }
            let cid = all_chains.len();
            all_chains.push(MappedChainEq {
                start_pt: *start_pt,
                end_pt: *end_pt,
                steps_pos,
                n_steps: steps_t.len(),
                req_ai_mask: mask,
                max_pos: max_p,
            });
            if mask.count_ones() == 1 {
                let only_ai = mask.trailing_zeros() as usize;
                same_col_chains[active_cols[only_ai]].push(cid);
            } else {
                cross_chain_indices.push(cid);
            }
        }

        // Build initial column edge domains
        let mut col_dom = [0u64; MAX_W];
        for ai in 0..n_act {
            let col = active_cols[ai];
            let cand = if col < topo.rem {
                topo.long_edges_mask
            } else {
                topo.short_edges_mask
            };
            let mut dom = 0u64;
            let mut em = cand;
            while em != 0 {
                let eid = em.trailing_zeros() as usize;
                em &= em - 1;
                let base = topo.edges[eid].base;
                let mut ok = true;
                for &(row, req_y) in &col_unaries[col] {
                    if ct_eff[base + row] != req_y {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for &(r0, r1, pt1) in &same_col_bins[col] {
                        if ct_eff[base + r1] != enc_m(pt1, ct_eff[base + r0], mode, m) {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    for &cid in &same_col_chains[col] {
                        let ch = &all_chains[cid];
                        let mut x = ch.start_pt;
                        for k in 0..(ch.n_steps - 1) {
                            let yv = ct_eff[base + ch.steps_pos[k] / w];
                            x = dec_m(yv, x, mode, m);
                        }
                        let y_end = ct_eff[base + ch.steps_pos[ch.n_steps - 1] / w];
                        if y_end != enc_m(ch.end_pt, x, mode, m) {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    dom |= 1u64 << eid;
                }
            }
            if dom == 0 {
                return;
            }
            col_dom[ai] = dom;
        }

        // 2-pass 26-bit Arc Consistency across cross-column binary constraints (CT-Autokey)
        if !cross_bins.is_empty() {
            for _pass in 0..2 {
                for cb in &cross_bins {
                    let c0 = cb.pos0 % w;
                    let r0 = cb.pos0 / w;
                    let c1 = cb.pos1 % w;
                    let r1 = cb.pos1 / w;
                    let ai0 = col_to_ai[c0];
                    let ai1 = col_to_ai[c1];

                    // Forward c0 -> c1
                    let mut allowed_y1 = 0u32;
                    let mut d0 = col_dom[ai0];
                    while d0 != 0 {
                        let eid = d0.trailing_zeros() as usize;
                        d0 &= d0 - 1;
                        let y0 = ct_eff[topo.edges[eid].base + r0];
                        allowed_y1 |= 1u32 << enc_m(cb.pt1, y0, mode, m);
                    }
                    let mut new_d1 = 0u64;
                    let mut d1 = col_dom[ai1];
                    while d1 != 0 {
                        let eid = d1.trailing_zeros() as usize;
                        d1 &= d1 - 1;
                        let y1 = ct_eff[topo.edges[eid].base + r1];
                        if (allowed_y1 & (1u32 << y1)) != 0 {
                            new_d1 |= 1u64 << eid;
                        }
                    }
                    if new_d1 == 0 {
                        return;
                    }
                    col_dom[ai1] = new_d1;

                    // Backward c1 -> c0
                    let mut allowed_y0 = 0u32;
                    let mut d1b = new_d1;
                    while d1b != 0 {
                        let eid = d1b.trailing_zeros() as usize;
                        d1b &= d1b - 1;
                        let y1 = ct_eff[topo.edges[eid].base + r1];
                        allowed_y0 |= 1u32 << req_s(cb.pt1, y1, mode, m);
                    }
                    let mut new_d0 = 0u64;
                    let mut d0b = col_dom[ai0];
                    while d0b != 0 {
                        let eid = d0b.trailing_zeros() as usize;
                        d0b &= d0b - 1;
                        let y0 = ct_eff[topo.edges[eid].base + r0];
                        if (allowed_y0 & (1u32 << y0)) != 0 {
                            new_d0 |= 1u64 << eid;
                        }
                    }
                    if new_d0 == 0 {
                        return;
                    }
                    col_dom[ai0] = new_d0;
                }
            }
        }

        let mut assigned_edge = [0usize; MAX_W];
        let mut assigned_base = [0usize; MAX_W];

        #[allow(clippy::too_many_arguments)]
        fn dfs_t2_fwd(
            placed_mask: u32,
            n_act: usize,
            mode: u8,
            m: u8,
            ct_eff: &[u8],
            topo: &SingleStageTopology,
            active_cols: &[usize; MAX_W],
            cross_bins: &[MappedBinaryEq],
            all_chains: &[MappedChainEq],
            cross_chain_indices: &[usize],
            dom: &[u64; MAX_W],
            assigned_edge: &mut [usize; MAX_W],
            assigned_base: &mut [usize; MAX_W],
            nodes: &mut u64,
            max_collect: usize,
            out_pis: &mut Vec<Vec<usize>>,
        ) {
            *nodes += 1;
            let w = topo.w;
            if placed_mask == (1u32 << n_act) - 1 {
                out_pis.push(reconstruct_pi_from_edges(
                    topo,
                    n_act,
                    active_cols,
                    assigned_edge,
                ));
                return;
            }

            // Dynamic MRV with readiness tie-breaking (prefer columns that immediately complete a constraint!)
            let mut best_ai = 0usize;
            let mut best_sz = u32::MAX;
            let mut best_ready = 0usize;
            let unplaced = !placed_mask;
            for ai in 0..n_act {
                let bit = 1u32 << ai;
                if (placed_mask & bit) != 0 {
                    continue;
                }
                let sz = dom[ai].count_ones();
                if sz <= best_sz {
                    let mut ready = 0usize;
                    for cb in cross_bins {
                        if (cb.req_ai_mask & unplaced) == bit {
                            ready += 2;
                        }
                    }
                    for &cid in cross_chain_indices {
                        let rem_m = all_chains[cid].req_ai_mask & unplaced;
                        if rem_m == bit {
                            ready += 2;
                        } else if (rem_m & bit) != 0 && rem_m.count_ones() == 2 {
                            ready += 1;
                        }
                    }
                    if sz < best_sz || ready > best_ready {
                        best_sz = sz;
                        best_ready = ready;
                        best_ai = ai;
                    }
                }
            }

            let bit_ai = 1u32 << best_ai;
            let col = active_cols[best_ai];
            let next_placed = placed_mask | bit_ai;
            let mut em = dom[best_ai];

            while em != 0 {
                let eid = em.trailing_zeros() as usize;
                em &= em - 1;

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

                assigned_base[col] = topo.edges[eid].base;
                let mut eq_ok = true;

                // Fire newly completed cross-column binary constraints
                for cb in cross_bins {
                    if (cb.req_ai_mask & unplaced) == bit_ai {
                        let y0 = ct_eff[assigned_base[cb.pos0 % w] + cb.pos0 / w];
                        let y1 = ct_eff[assigned_base[cb.pos1 % w] + cb.pos1 / w];
                        if y1 != enc_m(cb.pt1, y0, mode, m) {
                            eq_ok = false;
                            break;
                        }
                    }
                }

                // Fire newly completed cross-column PT chains
                if eq_ok {
                    for &cid in cross_chain_indices {
                        let ch = &all_chains[cid];
                        if (ch.req_ai_mask & unplaced) == bit_ai {
                            let mut x = ch.start_pt;
                            for k in 0..(ch.n_steps - 1) {
                                let p = ch.steps_pos[k];
                                let yv = ct_eff[assigned_base[p % w] + p / w];
                                x = dec_m(yv, x, mode, m);
                            }
                            let p_end = ch.steps_pos[ch.n_steps - 1];
                            let y_end = ct_eff[assigned_base[p_end % w] + p_end / w];
                            if y_end != enc_m(ch.end_pt, x, mode, m) {
                                eq_ok = false;
                                break;
                            }
                        }
                    }
                }

                if eq_ok {
                    assigned_edge[best_ai] = eid;
                    dfs_t2_fwd(
                        next_placed,
                        n_act,
                        mode,
                        m,
                        ct_eff,
                        topo,
                        active_cols,
                        cross_bins,
                        all_chains,
                        cross_chain_indices,
                        &next_dom,
                        assigned_edge,
                        assigned_base,
                        nodes,
                        max_collect,
                        out_pis,
                    );
                    if out_pis.len() >= max_collect {
                        return;
                    }
                }
            }
        }

        dfs_t2_fwd(
            0,
            n_act,
            mode,
            m,
            ct_eff,
            topo,
            &active_cols,
            &cross_bins,
            &all_chains,
            &cross_chain_indices,
            &col_dom,
            &mut assigned_edge,
            &mut assigned_base,
            nodes,
            max_collect,
            out_pis,
        );
    } else {
        // `is_inv == true`: State DAG with Crib/Chain-Free Edge Bypass and Max-Pos Constraint Firing
        let mut is_active_pos = [false; MAX_N];
        for &t in &rels.active_times {
            is_active_pos[in_pos_of_time[t]] = true;
        }
        let mut unary_at = [255u8; MAX_N];
        for &(t, req_y) in &rels.unary_time {
            let pos = in_pos_of_time[t];
            if unary_at[pos] != 255 && unary_at[pos] != req_y {
                return;
            }
            unary_at[pos] = req_y;
        }

        let mut mapped_bins: Vec<MappedBinaryEq> = Vec::with_capacity(rels.binary_time.len());
        for &(t0, t1, pt1) in &rels.binary_time {
            let pos0 = in_pos_of_time[t0];
            let pos1 = in_pos_of_time[t1];
            mapped_bins.push(MappedBinaryEq {
                pos0,
                pos1,
                pt1,
                req_ai_mask: 0,
                max_pos: pos0.max(pos1),
            });
        }

        let mut mapped_chains: Vec<MappedChainEq> = Vec::with_capacity(rels.chains_time.len());
        for (start_pt, end_pt, steps_t) in &rels.chains_time {
            let mut steps_pos = [0usize; MAX_N];
            let mut max_p = 0usize;
            for (idx, &t) in steps_t.iter().enumerate() {
                let pos = in_pos_of_time[t];
                steps_pos[idx] = pos;
                if pos > max_p {
                    max_p = pos;
                }
            }
            mapped_chains.push(MappedChainEq {
                start_pt: *start_pt,
                end_pt: *end_pt,
                steps_pos,
                n_steps: steps_t.len(),
                req_ai_mask: 0,
                max_pos: max_p,
            });
        }

        let n_edges = topo.edges.len();
        let mut edge_active_pos: [Vec<usize>; 64] = std::array::from_fn(|_| Vec::new());
        let mut edge_valid_cols = [0u32; 64];
        let mut edge_fire_bins: [Vec<usize>; 64] = std::array::from_fn(|_| Vec::new());
        let mut edge_fire_chains: [Vec<usize>; 64] = std::array::from_fn(|_| Vec::new());

        for eid in 0..n_edges {
            let e = topo.edges[eid];
            let end_p = e.base + e.len;
            for pos in e.base..end_p {
                if is_active_pos[pos] {
                    edge_active_pos[eid].push(pos);
                }
            }
            if edge_active_pos[eid].is_empty() {
                edge_valid_cols[eid] = if e.is_long {
                    topo.full_long_cols
                } else {
                    topo.full_short_cols
                };
            } else {
                // Collect constraints that fire at this edge (whose max_pos lies in [base, end_p))
                // Separate purely internal ones (all positions in [base, end_p)) for immediate bitmask pruning!
                let mut internal_bins = Vec::new();
                for (bi, cb) in mapped_bins.iter().enumerate() {
                    if cb.max_pos >= e.base && cb.max_pos < end_p {
                        if cb.pos0 >= e.base && cb.pos0 < end_p && cb.pos1 >= e.base && cb.pos1 < end_p {
                            internal_bins.push(bi);
                        } else {
                            edge_fire_bins[eid].push(bi);
                        }
                    }
                }
                let mut internal_chains = Vec::new();
                for (ci, ch) in mapped_chains.iter().enumerate() {
                    if ch.max_pos >= e.base && ch.max_pos < end_p {
                        let all_in = (0..ch.n_steps)
                            .all(|k| ch.steps_pos[k] >= e.base && ch.steps_pos[k] < end_p);
                        if all_in {
                            internal_chains.push(ci);
                        } else {
                            edge_fire_chains[eid].push(ci);
                        }
                    }
                }

                let (c_start, c_end) = if e.is_long {
                    (0, topo.rem)
                } else {
                    (topo.rem, w)
                };
                let mut cm = 0u32;
                for col in c_start..c_end {
                    let mut ok = true;
                    for &pos in &edge_active_pos[eid] {
                        if unary_at[pos] != 255 && ct_eff[(pos - e.base) * w + col] != unary_at[pos] {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        for &bi in &internal_bins {
                            let cb = &mapped_bins[bi];
                            let y0 = ct_eff[(cb.pos0 - e.base) * w + col];
                            let y1 = ct_eff[(cb.pos1 - e.base) * w + col];
                            if y1 != enc_m(cb.pt1, y0, mode, m) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        for &ci in &internal_chains {
                            let ch = &mapped_chains[ci];
                            let mut x = ch.start_pt;
                            for k in 0..(ch.n_steps - 1) {
                                let yv = ct_eff[(ch.steps_pos[k] - e.base) * w + col];
                                x = dec_m(yv, x, mode, m);
                            }
                            let y_end = ct_eff[(ch.steps_pos[ch.n_steps - 1] - e.base) * w + col];
                            if y_end != enc_m(ch.end_pt, x, mode, m) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        cm |= 1u32 << col;
                    }
                }
                edge_valid_cols[eid] = cm;
            }
        }

        let mut can_reach = [false; 64];
        can_reach[topo.goal_v] = true;
        for vid in (0..topo.goal_v).rev() {
            let mut r = false;
            if let Some(eid) = topo.out_long_edge[vid] {
                if edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                    r = true;
                }
            }
            if !r {
                if let Some(eid) = topo.out_short_edge[vid] {
                    if edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                        r = true;
                    }
                }
            }
            can_reach[vid] = r;
        }
        if !can_reach[0] {
            return;
        }

        // Build exact `(pos, y) -> valid_col_bitmask` over all start->goal reachable DAG edges,
        // prune `edge_valid_cols` via 1-pass DAG arc-consistency, and record O(1) lookaheads!
        // Lookahead tuple: `(local_pos, target_future_pos, map_table_26)`
        let mut reach_fwd = [false; 64];
        reach_fwd[0] = true;
        for vid in 0..topo.goal_v {
            if !reach_fwd[vid] {
                continue;
            }
            for opt_e in [topo.out_long_edge[vid], topo.out_short_edge[vid]] {
                if let Some(eid) = opt_e {
                    let nv = topo.edges[eid].to_v;
                    if edge_valid_cols[eid] != 0 && can_reach[nv] {
                        reach_fwd[nv] = true;
                    }
                }
            }
        }

        let mut pos_y_colmask = [[0u32; 26]; MAX_N];
        for vid in 0..topo.goal_v {
            if !reach_fwd[vid] {
                continue;
            }
            for opt_e in [topo.out_long_edge[vid], topo.out_short_edge[vid]] {
                if let Some(eid) = opt_e {
                    let e = topo.edges[eid];
                    if !can_reach[e.to_v] || edge_valid_cols[eid] == 0 {
                        continue;
                    }
                    let mut cm = edge_valid_cols[eid];
                    while cm != 0 {
                        let col = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        for &pos in &edge_active_pos[eid] {
                            let y = ct_eff[(pos - e.base) * w + col] as usize;
                            pos_y_colmask[pos][y] |= 1u32 << col;
                        }
                    }
                }
            }
        }

        struct InvLookahead {
            local_pos: usize,
            future_pos: usize,
            req_y_of_local_y: [u8; 26],
        }
        let mut edge_lookaheads: [Vec<InvLookahead>; 64] = std::array::from_fn(|_| Vec::new());

        for eid in 0..n_edges {
            if edge_active_pos[eid].is_empty() || edge_valid_cols[eid] == 0 {
                continue;
            }
            let e = topo.edges[eid];
            let end_p = e.base + e.len;

            for cb in &mapped_bins {
                if cb.pos0 >= e.base && cb.pos0 < end_p && cb.pos1 >= end_p {
                    let mut tbl = [0u8; 26];
                    for y0 in 0..m {
                        tbl[y0 as usize] = enc_m(cb.pt1, y0, mode, m);
                    }
                    edge_lookaheads[eid].push(InvLookahead {
                        local_pos: cb.pos0,
                        future_pos: cb.pos1,
                        req_y_of_local_y: tbl,
                    });
                } else if cb.pos1 >= e.base && cb.pos1 < end_p && cb.pos0 >= end_p {
                    let mut tbl = [0u8; 26];
                    for y1 in 0..m {
                        tbl[y1 as usize] = req_s(cb.pt1, y1, mode, m);
                    }
                    edge_lookaheads[eid].push(InvLookahead {
                        local_pos: cb.pos1,
                        future_pos: cb.pos0,
                        req_y_of_local_y: tbl,
                    });
                }
            }

            for ch in &mapped_chains {
                if ch.n_steps == 2 {
                    let pa = ch.steps_pos[0];
                    let pb = ch.steps_pos[1];
                    if pa >= e.base && pa < end_p && pb >= end_p {
                        let mut tbl = [0u8; 26];
                        for ya in 0..m {
                            let x1 = dec_m(ya, ch.start_pt, mode, m);
                            tbl[ya as usize] = enc_m(ch.end_pt, x1, mode, m);
                        }
                        edge_lookaheads[eid].push(InvLookahead {
                            local_pos: pa,
                            future_pos: pb,
                            req_y_of_local_y: tbl,
                        });
                    } else if pb >= e.base && pb < end_p && pa >= end_p {
                        let mut tbl = [0u8; 26];
                        for yb in 0..m {
                            let x1 = req_s(ch.end_pt, yb, mode, m);
                            tbl[yb as usize] = enc_m(x1, ch.start_pt, mode, m);
                        }
                        edge_lookaheads[eid].push(InvLookahead {
                            local_pos: pb,
                            future_pos: pa,
                            req_y_of_local_y: tbl,
                        });
                    }
                }
            }

            if !edge_lookaheads[eid].is_empty() {
                let mut cm = edge_valid_cols[eid];
                let mut filtered = 0u32;
                while cm != 0 {
                    let col = cm.trailing_zeros() as usize;
                    cm &= cm - 1;
                    let other_cols = !(1u32 << col);
                    let mut ok = true;
                    for la in &edge_lookaheads[eid] {
                        let ly = ct_eff[(la.local_pos - e.base) * w + col] as usize;
                        let ry = la.req_y_of_local_y[ly] as usize;
                        if (pos_y_colmask[la.future_pos][ry] & other_cols) == 0 {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        filtered |= 1u32 << col;
                    }
                }
                edge_valid_cols[eid] = filtered;
            }
        }

        // Recompute backward reachability after lookahead domain filtering!
        can_reach = [false; 64];
        can_reach[topo.goal_v] = true;
        for vid in (0..topo.goal_v).rev() {
            let mut r = false;
            if let Some(eid) = topo.out_long_edge[vid] {
                if edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                    r = true;
                }
            }
            if !r {
                if let Some(eid) = topo.out_short_edge[vid] {
                    if edge_valid_cols[eid] != 0 && can_reach[topo.edges[eid].to_v] {
                        r = true;
                    }
                }
            }
            can_reach[vid] = r;
        }
        if !can_reach[0] {
            return;
        }

        let mut out_of_in = [0usize; MAX_N];
        let mut path_col = [255usize; MAX_W];
        let mut path_is_long = [false; MAX_W];

        #[allow(clippy::too_many_arguments)]
        fn dfs_t2_inv(
            rank: usize,
            vid: usize,
            used_cols: u32,
            mode: u8,
            m: u8,
            ct_eff: &[u8],
            can_reach: &[bool; 64],
            topo: &SingleStageTopology,
            edge_active_pos: &[Vec<usize>; 64],
            edge_valid_cols: &[u32; 64],
            edge_fire_bins: &[Vec<usize>; 64],
            edge_fire_chains: &[Vec<usize>; 64],
            edge_lookaheads: &[Vec<InvLookahead>; 64],
            pos_y_colmask: &[[u32; 26]; MAX_N],
            mapped_bins: &[MappedBinaryEq],
            mapped_chains: &[MappedChainEq],
            out_of_in: &mut [usize; MAX_N],
            path_col: &mut [usize; MAX_W],
            path_is_long: &mut [bool; MAX_W],
            nodes: &mut u64,
            max_collect: usize,
            out_pis: &mut Vec<Vec<usize>>,
        ) {
            *nodes += 1;
            let w = topo.w;
            if rank == w {
                let mut used_c = [false; MAX_W];
                for r in 0..w {
                    if path_col[r] != 255 {
                        used_c[path_col[r]] = true;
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
                    if path_col[r] != 255 {
                        pi[r] = path_col[r];
                    } else if path_is_long[r] {
                        pi[r] = rem_l[il];
                        il += 1;
                    } else {
                        pi[r] = rem_s[is];
                        is += 1;
                    }
                }
                out_pis.push(pi);
                return;
            }

            let try_edges = [topo.out_long_edge[vid], topo.out_short_edge[vid]];
            for eid in try_edges.iter().copied().flatten() {
                let next_v = topo.edges[eid].to_v;
                if !can_reach[next_v] || edge_valid_cols[eid] == 0 {
                    continue;
                }
                let e = topo.edges[eid];
                path_is_long[rank] = e.is_long;

                if edge_active_pos[eid].is_empty() {
                    path_col[rank] = 255;
                    dfs_t2_inv(
                        rank + 1,
                        next_v,
                        used_cols,
                        mode,
                        m,
                        ct_eff,
                        can_reach,
                        topo,
                        edge_active_pos,
                        edge_valid_cols,
                        edge_fire_bins,
                        edge_fire_chains,
                        edge_lookaheads,
                        pos_y_colmask,
                        mapped_bins,
                        mapped_chains,
                        out_of_in,
                        path_col,
                        path_is_long,
                        nodes,
                        max_collect,
                        out_pis,
                    );
                    if out_pis.len() >= max_collect {
                        return;
                    }
                } else {
                    let mut cm = edge_valid_cols[eid] & !used_cols;
                    while cm != 0 {
                        let col = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        let next_used = used_cols | (1u32 << col);
                        let avail_future = !next_used;

                        let mut ok = true;
                        for la in &edge_lookaheads[eid] {
                            let ly = ct_eff[(la.local_pos - e.base) * w + col] as usize;
                            let ry = la.req_y_of_local_y[ly] as usize;
                            if (pos_y_colmask[la.future_pos][ry] & avail_future) == 0 {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            continue;
                        }

                        for &pos in &edge_active_pos[eid] {
                            out_of_in[pos] = (pos - e.base) * w + col;
                        }
                        for &bi in &edge_fire_bins[eid] {
                            let cb = &mapped_bins[bi];
                            let y0 = ct_eff[out_of_in[cb.pos0]];
                            let y1 = ct_eff[out_of_in[cb.pos1]];
                            if y1 != enc_m(cb.pt1, y0, mode, m) {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            for &ci in &edge_fire_chains[eid] {
                                let ch = &mapped_chains[ci];
                                let mut x = ch.start_pt;
                                for k in 0..(ch.n_steps - 1) {
                                    let yv = ct_eff[out_of_in[ch.steps_pos[k]]];
                                    x = dec_m(yv, x, mode, m);
                                }
                                let y_end = ct_eff[out_of_in[ch.steps_pos[ch.n_steps - 1]]];
                                if y_end != enc_m(ch.end_pt, x, mode, m) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            path_col[rank] = col;
                            dfs_t2_inv(
                                rank + 1,
                                next_v,
                                next_used,
                                mode,
                                m,
                                ct_eff,
                                can_reach,
                                topo,
                                edge_active_pos,
                                edge_valid_cols,
                                edge_fire_bins,
                                edge_fire_chains,
                                edge_lookaheads,
                                pos_y_colmask,
                                mapped_bins,
                                mapped_chains,
                                out_of_in,
                                path_col,
                                path_is_long,
                                nodes,
                                max_collect,
                                out_pis,
                            );
                            if out_pis.len() >= max_collect {
                                return;
                            }
                        }
                    }
                }
            }
        }

        dfs_t2_inv(
            0,
            0,
            0,
            mode,
            m,
            ct_eff,
            &can_reach,
            topo,
            &edge_active_pos,
            &edge_valid_cols,
            &edge_fire_bins,
            &edge_fire_chains,
            &edge_lookaheads,
            &pos_y_colmask,
            &mapped_bins,
            &mapped_chains,
            &mut out_of_in,
            &mut path_col,
            &mut path_is_long,
            nodes,
            max_collect,
            out_pis,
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
    primer: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn solve_double_autokey(
    n: usize,
    ct_idx: &[u8],
    cribs_pt_idx: &[(usize, u8)],
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    is_ct: bool,
    l: usize,
    mode: u8,
    m: u8,
    topo_w1: &SingleStageTopology,
    topo_w2: &SingleStageTopology,
    inv1_crib_equiv: Option<&OuterInvEquivTable>,
    max_witnesses: usize,
    setting_deadline: Option<Instant>,
) -> (&'static str, u64, u64, Vec<Witness>) {
    let mut nodes = 0u64;
    let mut outer_checked = 0u64;
    let mut witnesses: Vec<Witness> = Vec::new();
    let mut inner_pis: Vec<Vec<usize>> = Vec::new();

    match layer {
        Layer::T1T2S => {
            let mut sc = Type1Scratch::new();
            let mut res_z = [0u8; MAX_N];
            let mut req_z = [[0u8; 26]; MAX_N];
            let p_eff = build_type1_tables_from_y(
                n, ct_idx, is_ct, l, mode, m, &mut res_z, &mut req_z,
            );

            if inv1 && max_witnesses == 1 {
                if let Some(eq_tbl) = inv1_crib_equiv {
                    let mut buf_cribs = Vec::with_capacity(cribs_pt_idx.len());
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
                        for (idx, &(_, pt)) in cribs_pt_idx.iter().enumerate() {
                            buf_cribs.push((v_imgs[idx], pt));
                        }
                        inner_pis.clear();
                        solve_type1_stage(
                            topo_w2,
                            inv2,
                            p_eff,
                            &res_z,
                            &req_z,
                            &buf_cribs,
                            &mut sc,
                            &mut nodes,
                            1,
                            &mut inner_pis,
                        );
                        if let Some(pi2) = inner_pis.pop() {
                            let primer = recover_and_verify_primer(
                                n, ct_idx, cribs_pt_idx, w1, pi1_rep, inv1, w2, &pi2, inv2,
                                layer, is_ct, l, mode, m,
                            )
                            .expect("T1T2S compressed witness failed verification!");
                            witnesses.push(Witness {
                                pi1: pi1_rep.clone(),
                                pi2,
                                primer,
                            });
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
                    return ("exact_zero", outer_checked, nodes, witnesses);
                }
            }

            if w1 <= w2 {
                let mut tau = vec![0usize; n];
                let mut buf_cribs = Vec::with_capacity(cribs_pt_idx.len());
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
                        buf_cribs.push((tau[u], pt));
                    }
                    inner_pis.clear();
                    solve_type1_stage(
                        topo_w2,
                        inv2,
                        p_eff,
                        &res_z,
                        &req_z,
                        &buf_cribs,
                        &mut sc,
                        &mut nodes,
                        max_witnesses - witnesses.len(),
                        &mut inner_pis,
                    );
                    for pi2 in inner_pis.drain(..) {
                        let primer = recover_and_verify_primer(
                            n, ct_idx, cribs_pt_idx, w1, pi1, inv1, w2, &pi2, inv2, layer,
                            is_ct, l, mode, m,
                        )
                        .expect("T1T2S w1<=w2 witness failed verification!");
                        witnesses.push(Witness {
                            pi1: pi1.to_vec(),
                            pi2,
                            primer,
                        });
                        if witnesses.len() >= max_witnesses {
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
                }
            } else {
                let mut tau = vec![0usize; n];
                let mut res_v = [0u8; MAX_N];
                let mut req_v = [[0u8; 26]; MAX_N];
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
                        res_v[v] = res_z[z];
                        req_v[v] = req_z[z];
                    }
                    inner_pis.clear();
                    solve_type1_stage(
                        topo_w1,
                        inv1,
                        p_eff,
                        &res_v,
                        &req_v,
                        cribs_pt_idx,
                        &mut sc,
                        &mut nodes,
                        max_witnesses - witnesses.len(),
                        &mut inner_pis,
                    );
                    for pi1 in inner_pis.drain(..) {
                        let primer = recover_and_verify_primer(
                            n, ct_idx, cribs_pt_idx, w1, &pi1, inv1, w2, pi2, inv2, layer,
                            is_ct, l, mode, m,
                        )
                        .expect("T1T2S w1>w2 witness failed verification!");
                        witnesses.push(Witness {
                            pi1,
                            pi2: pi2.to_vec(),
                            primer,
                        });
                        if witnesses.len() >= max_witnesses {
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
                }
            }
        }

        Layer::T1ST2 => {
            // If `w2 <= w1` (and not using tiny `inv1` equivalence compression on smaller `w1`),
            // enumerate `T2` on the outside so `Y[v] = C[t2[v]]` is 100% known -> ultra-fast Type I!
            let use_inv1_eq = inv1
                && max_witnesses == 1
                && inv1_crib_equiv.is_some()
                && w1 <= w2;

            if use_inv1_eq {
                let eq_tbl = inv1_crib_equiv.unwrap();
                let id_pos: Vec<usize> = (0..n).collect();
                let mut v_cribs = Vec::with_capacity(cribs_pt_idx.len());
                for (pi1_rep, v_imgs) in &eq_tbl.entries {
                    if (outer_checked & 63) == 0 {
                        if let Some(dl) = setting_deadline {
                            if Instant::now() >= dl {
                                return ("unresolved_timeout", outer_checked, nodes, witnesses);
                            }
                        }
                    }
                    outer_checked += 1;
                    v_cribs.clear();
                    for (idx, &(_, pt)) in cribs_pt_idx.iter().enumerate() {
                        v_cribs.push((v_imgs[idx], pt));
                    }
                    let rels = TimeAutokeyRelations::build(n, &v_cribs, is_ct, l, mode, m);
                    inner_pis.clear();
                    solve_type2_stage(
                        topo_w2,
                        inv2,
                        mode,
                        m,
                        ct_idx,
                        &rels,
                        &id_pos,
                        &mut nodes,
                        1,
                        &mut inner_pis,
                    );
                    if let Some(pi2) = inner_pis.pop() {
                        let primer = recover_and_verify_primer(
                            n, ct_idx, cribs_pt_idx, w1, pi1_rep, inv1, w2, &pi2, inv2,
                            layer, is_ct, l, mode, m,
                        )
                        .expect("T1ST2 inv1-eq witness failed verification!");
                        witnesses.push(Witness {
                            pi1: pi1_rep.clone(),
                            pi2,
                            primer,
                        });
                        return ("witness_found", outer_checked, nodes, witnesses);
                    }
                }
                return ("exact_zero", outer_checked, nodes, witnesses);
            } else if w2 <= w1 {
                // Enumerate `T2` outside -> Type I on `T1`!
                let mut sc = Type1Scratch::new();
                let mut tau = vec![0usize; n];
                let mut y_known = [0u8; MAX_N];
                let mut res_v = [0u8; MAX_N];
                let mut req_v = [[0u8; 26]; MAX_N];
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
                        y_known[v] = ct_idx[tau[v]];
                    }
                    let p_eff = build_type1_tables_from_y(
                        n,
                        &y_known[0..n],
                        is_ct,
                        l,
                        mode,
                        m,
                        &mut res_v,
                        &mut req_v,
                    );
                    inner_pis.clear();
                    solve_type1_stage(
                        topo_w1,
                        inv1,
                        p_eff,
                        &res_v,
                        &req_v,
                        cribs_pt_idx,
                        &mut sc,
                        &mut nodes,
                        max_witnesses - witnesses.len(),
                        &mut inner_pis,
                    );
                    for pi1 in inner_pis.drain(..) {
                        let primer = recover_and_verify_primer(
                            n, ct_idx, cribs_pt_idx, w1, &pi1, inv1, w2, pi2, inv2, layer,
                            is_ct, l, mode, m,
                        )
                        .expect("T1ST2 w2<=w1 witness failed verification!");
                        witnesses.push(Witness {
                            pi1,
                            pi2: pi2.to_vec(),
                            primer,
                        });
                        if witnesses.len() >= max_witnesses {
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
                }
            } else {
                // `w1 < w2` (e.g. (7,8), (7,10), (8,10)): enumerate `T1` outside -> Type II on `T2`
                let id_pos: Vec<usize> = (0..n).collect();
                let mut tau = vec![0usize; n];
                let mut v_cribs = Vec::with_capacity(cribs_pt_idx.len());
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
                    v_cribs.clear();
                    for &(u, pt) in cribs_pt_idx {
                        v_cribs.push((tau[u], pt));
                    }
                    let rels = TimeAutokeyRelations::build(n, &v_cribs, is_ct, l, mode, m);
                    inner_pis.clear();
                    solve_type2_stage(
                        topo_w2,
                        inv2,
                        mode,
                        m,
                        ct_idx,
                        &rels,
                        &id_pos,
                        &mut nodes,
                        max_witnesses - witnesses.len(),
                        &mut inner_pis,
                    );
                    for pi2 in inner_pis.drain(..) {
                        let primer = recover_and_verify_primer(
                            n, ct_idx, cribs_pt_idx, w1, pi1, inv1, w2, &pi2, inv2, layer,
                            is_ct, l, mode, m,
                        )
                        .expect("T1ST2 w1<w2 witness failed verification!");
                        witnesses.push(Witness {
                            pi1: pi1.to_vec(),
                            pi2,
                            primer,
                        });
                        if witnesses.len() >= max_witnesses {
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
                }
            }
        }

        Layer::ST1T2 => {
            // Time axis is fixed at `0..n` -> build autokey relations ONCE for the entire setting!
            let rels = TimeAutokeyRelations::build(n, cribs_pt_idx, is_ct, l, mode, m);

            if w1 <= w2 {
                // Note: if `inv1 && max_witnesses == 1`, we can compress `S_{w1}` on `rels.active_times`!
                if inv1 && max_witnesses == 1 {
                    let eq_active = OuterInvEquivTable::build(n, w1, &rels.active_times);
                    let mut tau_map = vec![0usize; n];
                    for (pi1_rep, act_imgs) in &eq_active.entries {
                        if (outer_checked & 63) == 0 {
                            if let Some(dl) = setting_deadline {
                                if Instant::now() >= dl {
                                    return ("unresolved_timeout", outer_checked, nodes, witnesses);
                                }
                            }
                        }
                        outer_checked += 1;
                        for (idx, &t) in rels.active_times.iter().enumerate() {
                            tau_map[t] = act_imgs[idx];
                        }
                        inner_pis.clear();
                        solve_type2_stage(
                            topo_w2,
                            inv2,
                            mode,
                            m,
                            ct_idx,
                            &rels,
                            &tau_map,
                            &mut nodes,
                            1,
                            &mut inner_pis,
                        );
                        if let Some(pi2) = inner_pis.pop() {
                            let primer = recover_and_verify_primer(
                                n, ct_idx, cribs_pt_idx, w1, pi1_rep, inv1, w2, &pi2, inv2,
                                layer, is_ct, l, mode, m,
                            )
                            .expect("ST1T2 inv1-eq witness failed verification!");
                            witnesses.push(Witness {
                                pi1: pi1_rep.clone(),
                                pi2,
                                primer,
                            });
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
                    return ("exact_zero", outer_checked, nodes, witnesses);
                }

                let mut tau = vec![0usize; n];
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
                    inner_pis.clear();
                    solve_type2_stage(
                        topo_w2,
                        inv2,
                        mode,
                        m,
                        ct_idx,
                        &rels,
                        &tau,
                        &mut nodes,
                        max_witnesses - witnesses.len(),
                        &mut inner_pis,
                    );
                    for pi2 in inner_pis.drain(..) {
                        let primer = recover_and_verify_primer(
                            n, ct_idx, cribs_pt_idx, w1, pi1, inv1, w2, &pi2, inv2, layer,
                            is_ct, l, mode, m,
                        )
                        .expect("ST1T2 w1<=w2 witness failed verification!");
                        witnesses.push(Witness {
                            pi1: pi1.to_vec(),
                            pi2,
                            primer,
                        });
                        if witnesses.len() >= max_witnesses {
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
                }
            } else {
                let id_pos: Vec<usize> = (0..n).collect();
                let mut tau = vec![0usize; n];
                let mut buf_ct = vec![0u8; n];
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
                        buf_ct[v] = ct_idx[tau[v]];
                    }
                    inner_pis.clear();
                    solve_type2_stage(
                        topo_w1,
                        inv1,
                        mode,
                        m,
                        &buf_ct,
                        &rels,
                        &id_pos,
                        &mut nodes,
                        max_witnesses - witnesses.len(),
                        &mut inner_pis,
                    );
                    for pi1 in inner_pis.drain(..) {
                        let primer = recover_and_verify_primer(
                            n, ct_idx, cribs_pt_idx, w1, &pi1, inv1, w2, pi2, inv2, layer,
                            is_ct, l, mode, m,
                        )
                        .expect("ST1T2 w1>w2 witness failed verification!");
                        witnesses.push(Witness {
                            pi1,
                            pi2: pi2.to_vec(),
                            primer,
                        });
                        if witnesses.len() >= max_witnesses {
                            return ("witness_found", outer_checked, nodes, witnesses);
                        }
                    }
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

/// Literal full brute-force enumerator over every `(pi1, pi2, primer in Z_m^L)` for small modulus M = 5.
#[allow(clippy::too_many_arguments)]
fn brute_autokey_exists(
    n: usize,
    ct_idx: &[u8],
    cribs: &[(usize, u8)],
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    is_ct: bool,
    l: usize,
    mode: u8,
    m: u8,
) -> bool {
    let mut t1 = vec![0usize; n];
    let mut t2 = vec![0usize; n];
    let mut x_crib = [255u8; MAX_N];
    let mut y = [0u8; MAX_N];
    let n_primers = (m as usize).pow(l as u32);
    let mut primer = [0u8; MAX_L];

    let mut p1 = PermIter::new(w1);
    while let Some(pi1) = p1.next_perm() {
        fill_stage_map(n, w1, pi1, inv1, &mut t1);
        let mut p2 = PermIter::new(w2);
        while let Some(pi2) = p2.next_perm() {
            fill_stage_map(n, w2, pi2, inv2, &mut t2);

            for v in x_crib.iter_mut().take(n) {
                *v = 255;
            }
            match layer {
                Layer::ST1T2 => {
                    for &(u, pt) in cribs {
                        x_crib[u] = pt;
                    }
                    for u in 0..n {
                        y[u] = ct_idx[t2[t1[u]]];
                    }
                }
                Layer::T1ST2 => {
                    for &(u, pt) in cribs {
                        x_crib[t1[u]] = pt;
                    }
                    for v in 0..n {
                        y[v] = ct_idx[t2[v]];
                    }
                }
                Layer::T1T2S => {
                    for &(u, pt) in cribs {
                        x_crib[t2[t1[u]]] = pt;
                    }
                    y[0..n].copy_from_slice(ct_idx);
                }
            }

            // Explicitly test every single primer in Z_m^L by full forward decryption!
            for pid in 0..n_primers {
                let mut rem = pid;
                for slot in primer.iter_mut().take(l) {
                    *slot = (rem % (m as usize)) as u8;
                    rem /= m as usize;
                }
                let mut x_dec = [0u8; MAX_N];
                let mut ok = true;
                for i in 0..n {
                    let s = if i < l {
                        primer[i]
                    } else if is_ct {
                        y[i - l]
                    } else {
                        x_dec[i - l]
                    };
                    let xv = dec_m(y[i], s, mode, m);
                    if x_crib[i] != 255 && xv != x_crib[i] {
                        ok = false;
                        break;
                    }
                    x_dec[i] = xv;
                }
                if ok {
                    return true;
                }
            }
        }
    }
    false
}

/// Runs 1,728 exact brute-force oracle checks on prime length N = 19, modulus M = 5:
///   (3,3), (3,4), (4,3) x 4 dirs x 3 layers x PT/CT x 3 modes x L = 1..4 = 864 settings
///   tested on both planted-SAT (864) and random (864) instances = 1,728 total checks.
fn run_m5_n19_oracle() -> (usize, usize, usize, usize) {
    let n = 19usize;
    let m = 5u8;
    let crib_pos = [4usize, 5, 6, 7, 13, 14, 15];
    let mut rng = Rng64(0x2800_2026_1219_BEEF);

    let mut topos: HashMap<usize, SingleStageTopology> = HashMap::new();
    let mut eq_tbls: HashMap<usize, OuterInvEquivTable> = HashMap::new();
    for &w in &[3usize, 4] {
        topos.insert(w, SingleStageTopology::new(n, w));
        eq_tbls.insert(w, OuterInvEquivTable::build(n, w, &crib_pos));
    }

    let mut total = 0usize;
    let mut passed = 0usize;
    let mut sat_cnt = 0usize;
    let mut unsat_cnt = 0usize;

    for &(w1, w2) in &[(3usize, 3usize), (3, 4), (4, 3)] {
        for &inv1 in &[false, true] {
            for &inv2 in &[false, true] {
                for &layer in &[Layer::ST1T2, Layer::T1ST2, Layer::T1T2S] {
                    for &is_ct in &[false, true] {
                        for mode in 0..3u8 {
                            for l in 1..=4usize {
                                for planted in [true, false] {
                                    let pt_idx: Vec<u8> =
                                        (0..n).map(|_| rng.gen_range(m as usize) as u8).collect();
                                    let cribs: Vec<(usize, u8)> =
                                        crib_pos.iter().map(|&u| (u, pt_idx[u])).collect();

                                    let ct_idx: Vec<u8> = if planted {
                                        let mut pi1: Vec<usize> = (0..w1).collect();
                                        let mut pi2: Vec<usize> = (0..w2).collect();
                                        rng.shuffle(&mut pi1);
                                        rng.shuffle(&mut pi2);
                                        let primer: Vec<u8> = (0..l)
                                            .map(|_| rng.gen_range(m as usize) as u8)
                                            .collect();
                                        encrypt_double_autokey(
                                            &pt_idx, w1, &pi1, inv1, w2, &pi2, inv2, layer, is_ct,
                                            &primer, mode, m,
                                        )
                                    } else {
                                        (0..n).map(|_| rng.gen_range(m as usize) as u8).collect()
                                    };

                                    let bf = brute_autokey_exists(
                                        n, &ct_idx, &cribs, w1, w2, inv1, inv2, layer, is_ct, l,
                                        mode, m,
                                    );
                                    let (st, _, _, wits) = solve_double_autokey(
                                        n,
                                        &ct_idx,
                                        &cribs,
                                        w1,
                                        w2,
                                        inv1,
                                        inv2,
                                        layer,
                                        is_ct,
                                        l,
                                        mode,
                                        m,
                                        &topos[&w1],
                                        &topos[&w2],
                                        if inv1 { Some(&eq_tbls[&w1]) } else { None },
                                        1,
                                        None,
                                    );
                                    let fast = st == "witness_found";
                                    total += 1;
                                    if bf {
                                        sat_cnt += 1;
                                    } else {
                                        unsat_cnt += 1;
                                    }
                                    if planted {
                                        assert!(bf, "Planted M=5 oracle case must be SAT!");
                                    }
                                    if bf == fast && (!fast || !wits.is_empty()) {
                                        passed += 1;
                                    } else {
                                        panic!(
                                            "ORACLE MISMATCH: w=({},{}) inv=({},{}) layer={:?} is_ct={} mode={} l={} planted={} bf={} fast={}",
                                            w1, w2, inv1, inv2, layer, is_ct, mode, l, planted, bf, fast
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
    (passed, total, sat_cnt, unsat_cnt)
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
    is_ct: bool,
    alpha_idx: usize,
    mode: u8,
    l: usize,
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
    is_ct: bool,
    alpha_idx: usize,
    mode: u8,
    l: usize,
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

    let t_oracle = Instant::now();
    let (orc_pass, orc_total, orc_sat, orc_unsat) = run_m5_n19_oracle();
    let orc_ms = t_oracle.elapsed().as_millis() as u64;

    let alphas = [
        AlphabetData::new(&std_alpha_s),
        AlphabetData::new(&kry_alpha_s),
    ];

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

    // TSV format:
    // tag \t ct_str \t w1 \t w2 \t inv1 \t inv2 \t layer \t is_ct \t alpha_idx \t mode \t l \t max_witnesses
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
        assert!(parts.len() >= 11, "bad job line {}", idx);
        let ct_s = parts[1].to_string();
        assert_eq!(ct_s.len(), n_len);
        let w1: usize = parts[2].parse().unwrap();
        let w2: usize = parts[3].parse().unwrap();
        let max_w = if parts.len() >= 12 {
            parts[11].parse().unwrap()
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
            is_ct: parts[7].parse::<u8>().unwrap() != 0,
            alpha_idx: parts[8].parse().unwrap(),
            mode: parts[9].parse().unwrap(),
            l: parts[10].parse().unwrap(),
            max_witnesses: max_w,
        });
    }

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
                let (status, outer_checked, nodes, witnesses) = solve_double_autokey(
                    n_len,
                    &ct_idx,
                    &cribs_c[job.alpha_idx],
                    job.w1,
                    job.w2,
                    job.inv1,
                    job.inv2,
                    job.layer,
                    job.is_ct,
                    job.l,
                    job.mode,
                    26u8,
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
                    is_ct: job.is_ct,
                    alpha_idx: job.alpha_idx,
                    mode: job.mode,
                    l: job.l,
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
        "  \"oracle_m5_n19\": {{\"passed\": {}, \"total\": {}, \"sat_cases\": {}, \"unsat_cases\": {}, \"elapsed_ms\": {}}},",
        orc_pass, orc_total, orc_sat, orc_unsat, orc_ms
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
                "{{\"pi1\": [{}], \"pi2\": [{}], \"primer\": [{}]}}",
                fmt_usize_slice(&w.pi1),
                fmt_usize_slice(&w.pi2),
                fmt_u8_slice(&w.primer)
            ));
        }
        wits_s.push(']');
        writeln!(
            f,
            "    {{\"job_id\": {}, \"tag\": \"{}\", \"w1\": {}, \"w2\": {}, \"inv1\": {}, \"inv2\": {}, \"layer\": \"{}\", \"is_ct\": {}, \"alpha_idx\": {}, \"mode\": {}, \"l\": {}, \"status\": \"{}\", \"outer_checked\": {}, \"nodes\": {}, \"elapsed_ms\": {}, \"witnesses\": {}}}{}",
            r.job_id,
            r.tag,
            r.w1,
            r.w2,
            r.inv1,
            r.inv2,
            r.layer,
            r.is_ct,
            r.alpha_idx,
            r.mode,
            r.l,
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
