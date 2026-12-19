//! Targeted follow-up solver for the remaining 29 `unresolved_timeout` settings
//! in `Tier1C_cal_9_10` (`p = 9..12`), using the exact same solver functions as
//! `src/main.rs` (`solve_double_exists`, `exists_single_stage`, `fill_stage_map`, etc.).
//!
//! 8-thread parallel execution, 180s per-setting timeout, 12-minute global guard.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const N_K4: usize = 97;
const MAX_THREADS: usize = 8;
const PER_SETTING_TIMEOUT_SECS: u64 = 180;
const GLOBAL_WALL_LIMIT_SECS: u64 = 12 * 60;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIBS_K4: [(usize, u8); 24] = [
    (21, b'E' - b'A'), (22, b'A' - b'A'), (23, b'S' - b'A'), (24, b'T' - b'A'),
    (25, b'N' - b'A'), (26, b'O' - b'A'), (27, b'R' - b'A'), (28, b'T' - b'A'),
    (29, b'H' - b'A'), (30, b'E' - b'A'), (31, b'A' - b'A'), (32, b'S' - b'A'),
    (33, b'T' - b'A'),
    (63, b'B' - b'A'), (64, b'E' - b'A'), (65, b'R' - b'A'), (66, b'L' - b'A'),
    (67, b'I' - b'A'), (68, b'N' - b'A'), (69, b'C' - b'A'), (70, b'L' - b'A'),
    (71, b'O' - b'A'), (72, b'C' - b'A'), (73, b'K' - b'A'),
];

#[derive(Clone, Copy)]
struct AlphabetData {
    #[allow(dead_code)]
    name: &'static str,
    #[allow(dead_code)]
    to_char: [u8; 26],
    to_idx: [u8; 26],
}

impl AlphabetData {
    fn new(name: &'static str, s: &str) -> Self {
        let mut to_char = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for (i, b) in s.bytes().enumerate() {
            let v = b - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        Self { name, to_char, to_idx }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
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
}

fn dir_name(inv1: bool, inv2: bool) -> &'static str {
    match (inv1, inv2) {
        (false, false) => "fwd_fwd",
        (true, true) => "inv_inv",
        (false, true) => "fwd_inv",
        (true, false) => "inv_fwd",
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
fn dec_val(ct_idx: u8, k: u8, mode: u8) -> u8 {
    if mode == 0 {
        (ct_idx + 26 - k) % 26
    } else {
        (k + 26 - ct_idx) % 26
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

fn decrypt_double(
    ct_idx: &[u8],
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
    let n = ct_idx.len();
    let p = key.len();
    let mut t1 = vec![0usize; n];
    let mut t2 = vec![0usize; n];
    fill_stage_map(n, w1, pi1, inv1, &mut t1);
    fill_stage_map(n, w2, pi2, inv2, &mut t2);
    let mut pt = vec![0u8; n];
    for u in 0..n {
        let v = t1[u];
        let z = t2[v];
        let res = match layer {
            Layer::ST1T2 => u % p,
            Layer::T1ST2 => v % p,
            Layer::T1T2S => z % p,
        };
        pt[u] = dec_val(ct_idx[z], key[res], mode);
    }
    pt
}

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

/// Stack-allocated scratchpad for zero-allocation single-stage exact existence search.
struct StageScratch {
    buckets: [[(usize, u8, i8); 24]; 12],
    counts: [usize; 12],
    active: [usize; 12],
    off: [usize; 12],
    seg_end: [usize; 12],
    key: [u8; 16],
    assigned: [usize; 12],
}

impl StageScratch {
    fn new() -> Self {
        Self {
            buckets: [[(0, 0, 0); 24]; 12],
            counts: [0; 12],
            active: [0; 12],
            off: [0; 12],
            seg_end: [0; 12],
            key: [255; 16],
            assigned: [255; 12],
        }
    }
}

/// Exact existence + constructive witness search for a single stage of width w <= 12.
/// Stops immediately upon finding the first valid permutation.
fn exists_single_stage(
    n: usize,
    w: usize,
    is_inv: bool,
    p: usize,
    mode: u8,
    ct_eff: &[u8],
    out_res: &[u8],
    cribs: &[(usize, u8, i8)],
    patterns: &[u32],
    scratch: &mut StageScratch,
    nodes: &mut u64,
) -> Option<(Vec<usize>, Vec<u8>)> {
    let q = n / w;
    let rem = n % w;

    if !is_inv {
        for c in 0..w {
            scratch.counts[c] = 0;
        }
        for &(in_pos, pt, fres) in cribs {
            let c = in_pos % w;
            let idx = scratch.counts[c];
            scratch.buckets[c][idx] = (in_pos / w, pt, fres);
            scratch.counts[c] = idx + 1;
        }
        let mut n_act = 0usize;
        for c in 0..w {
            if scratch.counts[c] > 0 {
                scratch.active[n_act] = c;
                n_act += 1;
            }
        }
        // Insertion sort active columns descending by crib count (MRV)
        for i in 1..n_act {
            let mut j = i;
            while j > 0 && scratch.counts[scratch.active[j]] > scratch.counts[scratch.active[j - 1]] {
                scratch.active.swap(j, j - 1);
                j -= 1;
            }
        }

        fn dfs_fwd(
            depth: usize,
            n_act: usize,
            w: usize,
            rem: usize,
            pat: u32,
            used_ranks: u32,
            mode: u8,
            ct_eff: &[u8],
            out_res: &[u8],
            sc: &mut StageScratch,
            nodes: &mut u64,
        ) -> bool {
            *nodes += 1;
            if depth == n_act {
                return true;
            }
            let col = sc.active[depth];
            let need_long = col < rem;
            let cnt = sc.counts[col];

            for rank in 0..w {
                if (used_ranks & (1u32 << rank)) != 0 {
                    continue;
                }
                if (((pat >> rank) & 1) != 0) != need_long {
                    continue;
                }
                let base = sc.off[rank];
                let mut set_mask = 0u16;
                let mut ok = true;
                for i in 0..cnt {
                    let (row, pt, fres) = sc.buckets[col][i];
                    let out_pos = base + row;
                    let res = if fres >= 0 { fres as usize } else { out_res[out_pos] as usize };
                    let k = k_req_val(pt, ct_eff[out_pos], mode);
                    if sc.key[res] == 255 {
                        sc.key[res] = k;
                        set_mask |= 1u16 << res;
                    } else if sc.key[res] != k {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    sc.assigned[rank] = col;
                    if dfs_fwd(depth + 1, n_act, w, rem, pat, used_ranks | (1u32 << rank), mode, ct_eff, out_res, sc, nodes) {
                        return true;
                    }
                    sc.assigned[rank] = 255;
                }
                let mut m = set_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    sc.key[r] = 255;
                    m &= m - 1;
                }
            }
            false
        }

        for &pat in patterns {
            let mut cur = 0usize;
            for r in 0..w {
                scratch.off[r] = cur;
                cur += if ((pat >> r) & 1) != 0 { q + 1 } else { q };
                scratch.assigned[r] = 255;
            }
            for r in 0..p {
                scratch.key[r] = 255;
            }
            if dfs_fwd(0, n_act, w, rem, pat, 0, mode, ct_eff, out_res, scratch, nodes) {
                let mut pi = vec![255usize; w];
                let mut used_col = [false; 12];
                for r in 0..w {
                    if scratch.assigned[r] != 255 {
                        pi[r] = scratch.assigned[r];
                        used_col[pi[r]] = true;
                    }
                }
                let mut rem_long: Vec<usize> = (0..rem).filter(|&c| !used_col[c]).collect();
                let mut rem_short: Vec<usize> = (rem..w).filter(|&c| !used_col[c]).collect();
                for r in 0..w {
                    if pi[r] == 255 {
                        pi[r] = if ((pat >> r) & 1) != 0 { rem_long.pop().unwrap() } else { rem_short.pop().unwrap() };
                    }
                }
                return Some((pi, scratch.key[0..p].to_vec()));
            }
        }
    } else {
        fn dfs_inv(
            depth: usize,
            n_act: usize,
            w: usize,
            rem: usize,
            pat: u32,
            used_cols: u32,
            mode: u8,
            ct_eff: &[u8],
            out_res: &[u8],
            sc: &mut StageScratch,
            nodes: &mut u64,
        ) -> bool {
            *nodes += 1;
            if depth == n_act {
                return true;
            }
            let rank = sc.active[depth];
            let need_long = ((pat >> rank) & 1) != 0;
            let cnt = sc.counts[rank];
            let c_start = if need_long { 0 } else { rem };
            let c_end = if need_long { rem } else { w };

            for col in c_start..c_end {
                if (used_cols & (1u32 << col)) != 0 {
                    continue;
                }
                let mut set_mask = 0u16;
                let mut ok = true;
                for i in 0..cnt {
                    let (row, pt, fres) = sc.buckets[rank][i];
                    let out_pos = row * w + col;
                    let res = if fres >= 0 { fres as usize } else { out_res[out_pos] as usize };
                    let k = k_req_val(pt, ct_eff[out_pos], mode);
                    if sc.key[res] == 255 {
                        sc.key[res] = k;
                        set_mask |= 1u16 << res;
                    } else if sc.key[res] != k {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    sc.assigned[rank] = col;
                    if dfs_inv(depth + 1, n_act, w, rem, pat, used_cols | (1u32 << col), mode, ct_eff, out_res, sc, nodes) {
                        return true;
                    }
                    sc.assigned[rank] = 255;
                }
                let mut m = set_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    sc.key[r] = 255;
                    m &= m - 1;
                }
            }
            false
        }

        for &pat in patterns {
            let mut cur = 0usize;
            for r in 0..w {
                scratch.off[r] = cur;
                cur += if ((pat >> r) & 1) != 0 { q + 1 } else { q };
                scratch.seg_end[r] = cur;
                scratch.counts[r] = 0;
                scratch.assigned[r] = 255;
            }
            for &(in_pos, pt, fres) in cribs {
                let mut r_idx = 0usize;
                while in_pos >= scratch.seg_end[r_idx] {
                    r_idx += 1;
                }
                let idx = scratch.counts[r_idx];
                scratch.buckets[r_idx][idx] = (in_pos - scratch.off[r_idx], pt, fres);
                scratch.counts[r_idx] = idx + 1;
            }
            let mut n_act = 0usize;
            for r in 0..w {
                if scratch.counts[r] > 0 {
                    scratch.active[n_act] = r;
                    n_act += 1;
                }
            }
            for i in 1..n_act {
                let mut j = i;
                while j > 0 && scratch.counts[scratch.active[j]] > scratch.counts[scratch.active[j - 1]] {
                    scratch.active.swap(j, j - 1);
                    j -= 1;
                }
            }
            for r in 0..p {
                scratch.key[r] = 255;
            }
            if dfs_inv(0, n_act, w, rem, pat, 0, mode, ct_eff, out_res, scratch, nodes) {
                let mut pi = vec![255usize; w];
                let mut used_c = [false; 12];
                for r in 0..w {
                    if scratch.assigned[r] != 255 {
                        pi[r] = scratch.assigned[r];
                        used_c[pi[r]] = true;
                    }
                }
                let mut rem_long: Vec<usize> = (0..rem).filter(|&c| !used_c[c]).collect();
                let mut rem_short: Vec<usize> = (rem..w).filter(|&c| !used_c[c]).collect();
                for r in 0..w {
                    if pi[r] == 255 {
                        pi[r] = if ((pat >> r) & 1) != 0 { rem_long.pop().unwrap() } else { rem_short.pop().unwrap() };
                    }
                }
                return Some((pi, scratch.key[0..p].to_vec()));
            }
        }
    }
    None
}

#[derive(Clone)]
struct Witness {
    pi1: Vec<usize>,
    pi2: Vec<usize>,
    key: Vec<u8>,
}

/// Iterative Heap's algorithm permutation iterator (O(1) memory, zero heap allocs).
struct PermIter {
    a: [usize; 12],
    c: [usize; 12],
    w: usize,
    i: usize,
    started: bool,
}

impl PermIter {
    fn new(w: usize) -> Self {
        let mut a = [0usize; 12];
        for k in 0..w {
            a[k] = k;
        }
        Self { a, c: [0; 12], w, i: 0, started: false }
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

/// Exact existence/witness double-columnar solver with per-setting & global deadlines.
fn solve_double_exists(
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
    large_patterns: &[u32],
    setting_deadline: Option<Instant>,
    global_deadline: Option<Instant>,
) -> (&'static str, u64, u64, Option<Witness>) {
    let mut nodes = 0u64;
    let mut outer_checked = 0u64;
    let mut scratch = StageScratch::new();
    let mut tau = vec![0usize; n];
    let mut buf_ct = vec![0u8; n];
    let mut out_res_modp: Vec<u8> = (0..n).map(|i| (i % p) as u8).collect();
    let mut buf_cribs = Vec::with_capacity(cribs_pt_idx.len());

    let w_small = w1.min(w2);
    let mut piter = PermIter::new(w_small);

    while let Some(pi_s) = piter.next_perm() {
        if (outer_checked & 63) == 0 {
            let now = Instant::now();
            if let Some(dl) = setting_deadline {
                if now >= dl {
                    return ("unresolved_timeout", outer_checked, nodes, None);
                }
            }
            if let Some(gdl) = global_deadline {
                if now >= gdl {
                    return ("unresolved_timeout", outer_checked, nodes, None);
                }
            }
        }
        outer_checked += 1;

        if w1 <= w2 {
            fill_stage_map(n, w1, pi_s, inv1, &mut tau);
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
            if let Some((pi2, key)) = exists_single_stage(
                n, w2, inv2, p, mode, ct_idx, &out_res_modp,
                &buf_cribs, large_patterns, &mut scratch, &mut nodes,
            ) {
                return ("witness_found", outer_checked, nodes, Some(Witness { pi1: pi_s.to_vec(), pi2, key }));
            }
        } else {
            fill_stage_map(n, w2, pi_s, inv2, &mut tau);
            for v in 0..n {
                let z = tau[v];
                buf_ct[v] = ct_idx[z];
                if layer == Layer::T1T2S {
                    out_res_modp[v] = (z % p) as u8;
                }
            }
            if layer == Layer::T1ST2 {
                for v in 0..n {
                    out_res_modp[v] = (v % p) as u8;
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
            if let Some((pi1, key)) = exists_single_stage(
                n, w1, inv1, p, mode, &buf_ct, &out_res_modp,
                &buf_cribs, large_patterns, &mut scratch, &mut nodes,
            ) {
                return ("witness_found", outer_checked, nodes, Some(Witness { pi1, pi2: pi_s.to_vec(), key }));
            }
        }
    }

    ("exact_zero", outer_checked, nodes, None)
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
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next() as usize) % bound
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Phase 0A: Independent brute-force small-analog oracle (N=29, all 4 orientations, all 3 layers, 480 settings).
fn run_brute_oracle() -> (usize, usize) {
    let n = 29usize;
    let mut rng = Rng64(2026120711);
    let alphas = [
        AlphabetData::new("STD", STD_ALPHA),
        AlphabetData::new("KRYPTOS", KRY_ALPHA),
    ];
    let pt_raw: Vec<u8> = (0..n).map(|_| rng.gen_range(26) as u8).collect();
    let crib_positions = [3usize, 4, 5, 6, 7, 15, 16, 17, 18];
    let pats4 = gen_length_patterns(4, n % 4);

    let mut perms3 = Vec::new();
    let mut it3 = PermIter::new(3);
    while let Some(p) = it3.next_perm() { perms3.push(p.to_vec()); }
    let mut perms4 = Vec::new();
    let mut it4 = PermIter::new(4);
    while let Some(p) = it4.next_perm() { perms4.push(p.to_vec()); }

    let mut checked = 0usize;
    for &(w1, w2) in &[(3usize, 4usize), (4usize, 3usize)] {
        for &(inv1, inv2) in &[(false, false), (true, true), (false, true), (true, false)] {
            for &layer in &[Layer::ST1T2, Layer::T1ST2, Layer::T1T2S] {
                for alpha in &alphas {
                    for mode in 0..2u8 {
                        for p in 2..=6usize {
                            let ct_idx: Vec<u8> = if checked % 2 == 0 {
                                let k: Vec<u8> = (0..p).map(|_| rng.gen_range(26) as u8).collect();
                                let p3 = &perms3[rng.gen_range(perms3.len())];
                                let p4 = &perms4[rng.gen_range(perms4.len())];
                                let (a1, a2) = if w1 == 3 { (p3, p4) } else { (p4, p3) };
                                let pt_a: Vec<u8> = pt_raw.iter().map(|&c| alpha.to_idx[c as usize]).collect();
                                encrypt_double(&pt_a, w1, a1, inv1, w2, a2, inv2, layer, &k, mode)
                            } else {
                                (0..n).map(|_| rng.gen_range(26) as u8).collect()
                            };
                            let cribs_a: Vec<(usize, u8)> = crib_positions
                                .iter()
                                .map(|&u| (u, alpha.to_idx[pt_raw[u] as usize]))
                                .collect();

                            let mut brute_exists = false;
                            let (l1, l2) = if w1 == 3 { (&perms3, &perms4) } else { (&perms4, &perms3) };
                            let mut t1 = vec![0usize; n];
                            let mut t2 = vec![0usize; n];
                            'outer: for pi1 in l1 {
                                fill_stage_map(n, w1, pi1, inv1, &mut t1);
                                for pi2 in l2 {
                                    fill_stage_map(n, w2, pi2, inv2, &mut t2);
                                    let mut key = [255u8; 16];
                                    let mut ok = true;
                                    for &(u, pt) in &cribs_a {
                                        let v = t1[u];
                                        let z = t2[v];
                                        let res = match layer {
                                            Layer::ST1T2 => u % p,
                                            Layer::T1ST2 => v % p,
                                            Layer::T1T2S => z % p,
                                        };
                                        let k = k_req_val(pt, ct_idx[z], mode);
                                        if key[res] == 255 { key[res] = k; } else if key[res] != k { ok = false; break; }
                                    }
                                    if ok {
                                        brute_exists = true;
                                        break 'outer;
                                    }
                                }
                            }

                            let (status, _, _, wit) = solve_double_exists(
                                n, &ct_idx, &cribs_a, w1, w2, inv1, inv2, layer, p, mode, &pats4, None, None,
                            );
                            let fast_exists = status == "witness_found";
                            assert_eq!(fast_exists, brute_exists, "Oracle mismatch!");
                            if let Some(w) = wit {
                                let kf: Vec<u8> = w.key.iter().map(|&x| if x == 255 { 0 } else { x }).collect();
                                let dec = decrypt_double(&ct_idx, w1, &w.pi1, inv1, w2, &w.pi2, inv2, layer, &kf, mode);
                                for &(u, pt) in &cribs_a {
                                    assert_eq!(dec[u], pt);
                                }
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    (checked, checked)
}

/// Phase 0B: 4 planted 97-char K4-crib fixtures on (9,10) & (10,9) for p = 9..12 (run in parallel).
fn run_synthetic_97_fixtures_9_10() -> (usize, usize) {
    let mut rng = Rng64(20261206910);
    let alphas = [
        AlphabetData::new("STD", STD_ALPHA),
        AlphabetData::new("KRYPTOS", KRY_ALPHA),
    ];
    let pats10 = Arc::new(gen_length_patterns(10, N_K4 % 10));

    let cases: [(usize, usize, bool, bool, Layer, usize, usize, u8); 4] = [
        (9, 10, false, false, Layer::ST1T2, 9, 0, 0),   // (9,10) fwd_fwd S_T1_T2 STD Vig p=9
        (9, 10, false, false, Layer::T1T2S, 10, 1, 1),  // (9,10) fwd_fwd T1_T2_S KRYPTOS Beau p=10
        (9, 10, false, false, Layer::T1T2S, 11, 0, 1),  // (9,10) fwd_fwd T1_T2_S STD Beau p=11
        (10, 9, true, true, Layer::ST1T2, 12, 0, 0),    // (10,9) inv_inv S_T1_T2 STD Vig p=12
    ];

    let mut prepared = Vec::with_capacity(cases.len());
    for &(w1, w2, inv1, inv2, layer, p, alpha_i, mode) in &cases {
        let alpha = alphas[alpha_i];
        let mut pt_std = [0u8; N_K4];
        for c in pt_std.iter_mut() { *c = rng.gen_range(26) as u8; }
        for &(pos, ch) in &CRIBS_K4 { pt_std[pos] = ch; }
        let pt_idx: Vec<u8> = pt_std.iter().map(|&c| alpha.to_idx[c as usize]).collect();
        let mut pi1: Vec<usize> = (0..w1).collect();
        let mut pi2: Vec<usize> = (0..w2).collect();
        rng.shuffle(&mut pi1);
        rng.shuffle(&mut pi2);
        let key: Vec<u8> = (0..p).map(|_| rng.gen_range(26) as u8).collect();
        let ct_idx = encrypt_double(&pt_idx, w1, &pi1, inv1, w2, &pi2, inv2, layer, &key, mode);
        let cribs_a: Vec<(usize, u8)> = CRIBS_K4.iter().map(|&(u, c)| (u, alpha.to_idx[c as usize])).collect();
        prepared.push((w1, w2, inv1, inv2, layer, p, mode, ct_idx, cribs_a));
    }

    let mut handles = Vec::with_capacity(prepared.len());
    for (i, (w1, w2, inv1, inv2, layer, p, mode, ct_idx, cribs_a)) in prepared.into_iter().enumerate() {
        let lp = Arc::clone(&pats10);
        handles.push(thread::spawn(move || {
            let ts = Instant::now();
            let (status, outer_checked, nodes, wit) = solve_double_exists(
                N_K4, &ct_idx, &cribs_a, w1, w2, inv1, inv2, layer, p, mode, &lp,
                Some(Instant::now() + Duration::from_secs(180)), None,
            );
            assert_eq!(status, "witness_found", "Synthetic 97 (9,10) fixture {} failed (status={})!", i, status);
            let w = wit.expect("Witness missing!");
            let kf: Vec<u8> = w.key.iter().map(|&x| if x == 255 { 0 } else { x }).collect();
            let dec = decrypt_double(&ct_idx, w1, &w.pi1, inv1, w2, &w.pi2, inv2, layer, &kf, mode);
            for &(u, pt) in &cribs_a {
                assert_eq!(dec[u], pt, "Decrypted crib mismatch on synthetic fixture {} at pos {}", i, u);
            }
            println!(
                "  Synthetic fixture {}: ({},{}) {} {} p={} -> witness_found in {:.2}s (outer_checked={}, nodes={})",
                i, w1, w2, dir_name(inv1, inv2), layer.name(), p, ts.elapsed().as_secs_f64(), outer_checked, nodes
            );
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    (cases.len(), cases.len())
}

#[derive(Clone, Copy)]
struct Job {
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    alpha_i: usize, // 0=STD, 1=KRYPTOS
    mode: u8,       // 0=Vig, 1=Beau
    p: usize,
}

#[derive(Clone)]
struct JobResult {
    w1: usize,
    w2: usize,
    dir: &'static str,
    layer: &'static str,
    alpha: &'static str,
    mode: &'static str,
    p: usize,
    status: &'static str,
    outer_checked: u64,
    nodes: u64,
    elapsed_ms: u128,
    witness: Option<Witness>,
}

fn main() {
    let t_global = Instant::now();
    let global_deadline = t_global + Duration::from_secs(GLOBAL_WALL_LIMIT_SECS);

    println!("=== Phase 0A: Brute-Force Small-Analog Oracle (N=29, 480 settings) ===");
    let t0 = Instant::now();
    let (o_pass, o_tot) = run_brute_oracle();
    println!("Brute oracle: {}/{} PASS in {:.3}s", o_pass, o_tot, t0.elapsed().as_secs_f64());

    println!("\n=== Phase 0B: Synthetic 97-Char Planted Fixtures on (9,10) & (10,9), p=9..12 (4 cases, parallel) ===");
    let t1 = Instant::now();
    let (s_pass, s_tot) = run_synthetic_97_fixtures_9_10();
    println!("Synthetic 97-char (9,10) fixtures: {}/{} PASS in {:.3}s", s_pass, s_tot, t1.elapsed().as_secs_f64());

    let alphas = [
        AlphabetData::new("STD", STD_ALPHA),
        AlphabetData::new("KRYPTOS", KRY_ALPHA),
    ];
    let k4_std: Vec<u8> = K4_CT_STR.bytes().map(|b| b - b'A').collect();
    let k4_by_alpha: [Vec<u8>; 2] = [
        k4_std.iter().map(|&c| alphas[0].to_idx[c as usize]).collect(),
        k4_std.iter().map(|&c| alphas[1].to_idx[c as usize]).collect(),
    ];
    let cribs_by_alpha: [Vec<(usize, u8)>; 2] = [
        CRIBS_K4.iter().map(|&(u, c)| (u, alphas[0].to_idx[c as usize])).collect(),
        CRIBS_K4.iter().map(|&(u, c)| (u, alphas[1].to_idx[c as usize])).collect(),
    ];
    let pats10 = gen_length_patterns(10, N_K4 % 10);

    // Exact 29 `unresolved_timeout` settings from `results.json` (`Tier1C_cal_9_10`),
    // ordered longest-first (p=12 -> p=11 -> p=10 -> p=9) for optimal 8-thread load balancing.
    let jobs: Vec<Job> = vec![
        // p = 12 (9 settings)
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 1, p: 12 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 1, p: 12 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 0, p: 12 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 0, p: 12 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 0, mode: 1, p: 12 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 1, mode: 1, p: 12 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 0, mode: 0, p: 12 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 1, mode: 0, p: 12 },
        Job { w1: 10, w2: 9, inv1: true,  inv2: true,  layer: Layer::ST1T2, alpha_i: 0, mode: 0, p: 12 },
        // p = 11 (8 settings)
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 1, p: 11 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 1, p: 11 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 0, p: 11 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 0, p: 11 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 0, mode: 1, p: 11 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 1, mode: 1, p: 11 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 0, mode: 0, p: 11 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 1, mode: 0, p: 11 },
        // p = 10 (4 settings)
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 1, p: 10 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 1, p: 10 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 0, p: 10 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 0, p: 10 },
        // p = 9 (8 settings)
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 0, mode: 1, p: 9 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 1, mode: 1, p: 9 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 0, mode: 0, p: 9 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::ST1T2, alpha_i: 1, mode: 0, p: 9 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 1, p: 9 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 1, p: 9 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 0, mode: 0, p: 9 },
        Job { w1: 9, w2: 10, inv1: false, inv2: false, layer: Layer::T1T2S, alpha_i: 1, mode: 0, p: 9 },
    ];
    assert_eq!(jobs.len(), 29);

    println!(
        "\n=== Resolving {} remaining Tier1C_cal_9_10 settings ({} threads, {}s per-setting cap, {} min global cap) ===",
        jobs.len(), MAX_THREADS, PER_SETTING_TIMEOUT_SECS, GLOBAL_WALL_LIMIT_SECS / 60
    );

    let jobs_arc = Arc::new(jobs);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let done_cnt = Arc::new(AtomicUsize::new(0));
    let k4_arc = Arc::new(k4_by_alpha);
    let cribs_arc = Arc::new(cribs_by_alpha);
    let pats_arc = Arc::new(pats10);

    let mut handles = Vec::new();
    for _ in 0..MAX_THREADS {
        let jc = Arc::clone(&jobs_arc);
        let ic = Arc::clone(&next_idx);
        let dc = Arc::clone(&done_cnt);
        let kc = Arc::clone(&k4_arc);
        let cc = Arc::clone(&cribs_arc);
        let pc = Arc::clone(&pats_arc);

        handles.push(thread::spawn(move || {
            let mut local = Vec::new();
            loop {
                let idx = ic.fetch_add(1, Ordering::Relaxed);
                if idx >= jc.len() {
                    break;
                }
                let j = jc[idx];
                let ts = Instant::now();
                let sdl = ts + Duration::from_secs(PER_SETTING_TIMEOUT_SECS);
                let (status, outer_checked, nodes, wit) = solve_double_exists(
                    N_K4, &kc[j.alpha_i], &cc[j.alpha_i],
                    j.w1, j.w2, j.inv1, j.inv2, j.layer, j.p, j.mode,
                    &pc, Some(sdl), Some(global_deadline),
                );
                let elapsed_ms = ts.elapsed().as_millis();
                let d = dc.fetch_add(1, Ordering::Relaxed) + 1;
                let dir_s = dir_name(j.inv1, j.inv2);
                let alpha_s = if j.alpha_i == 0 { "STD" } else { "KRYPTOS" };
                let mode_s = if j.mode == 0 { "Vig" } else { "Beau" };
                println!(
                    "  [{:2}/29] ({:2},{:2}) {:7} {:7} {:7} {:4} p={:2} -> {:18} outer={:6} nodes={:10} time={:.2}s",
                    d, j.w1, j.w2, dir_s, j.layer.name(), alpha_s, mode_s, j.p,
                    status, outer_checked, nodes, elapsed_ms as f64 / 1000.0
                );
                if let Some(ref w) = wit {
                    println!("    *** WITNESS FOUND: pi1={:?} pi2={:?} key={:?}", w.pi1, w.pi2, w.key);
                }
                local.push(JobResult {
                    w1: j.w1,
                    w2: j.w2,
                    dir: dir_s,
                    layer: j.layer.name(),
                    alpha: alpha_s,
                    mode: mode_s,
                    p: j.p,
                    status,
                    outer_checked,
                    nodes,
                    elapsed_ms,
                    witness: wit,
                });
            }
            local
        }));
    }

    let mut results = Vec::with_capacity(29);
    for h in handles {
        results.extend(h.join().unwrap());
    }

    // Sort deterministically for clean JSON output
    results.sort_by(|a, b| {
        a.p.cmp(&b.p)
            .then_with(|| a.w1.cmp(&b.w1))
            .then_with(|| a.layer.cmp(b.layer))
            .then_with(|| a.alpha.cmp(b.alpha))
            .then_with(|| a.mode.cmp(b.mode))
    });

    let ex0 = results.iter().filter(|r| r.status == "exact_zero").count();
    let wit = results.iter().filter(|r| r.status == "witness_found").count();
    let unr = results.iter().filter(|r| r.status == "unresolved_timeout").count();
    let sched_ex0: usize = results.iter().filter(|r| r.status == "exact_zero").map(|r| if r.mode == "Vig" { 2 } else { 1 }).sum();
    let sched_wit: usize = results.iter().filter(|r| r.status == "witness_found").map(|r| if r.mode == "Vig" { 2 } else { 1 }).sum();
    let sched_unr: usize = results.iter().filter(|r| r.status == "unresolved_timeout").map(|r| if r.mode == "Vig" { 2 } else { 1 }).sum();
    let total_nodes: u64 = results.iter().map(|r| r.nodes).sum();
    let sum_ms: u128 = results.iter().map(|r| r.elapsed_ms).sum();

    println!("\n=== resolve_9_10 Summary ===");
    println!(
        "  29 settings (44 schedules): exact_zero={} (scheds={}) | witness_found={} (scheds={}) | unresolved_timeout={} (scheds={})",
        ex0, sched_ex0, wit, sched_wit, unr, sched_unr
    );
    println!(
        "  Combined Tier1C_cal_9_10 (128 settings / 192 schedules): exact_zero={}/128 ({}/192) | witness_found={}/128 | unresolved={}/128",
        99 + ex0, 148 + sched_ex0, wit, unr
    );
    println!(
        "  Combined Calibration 768-schedule tally: exact_zero={}/768 | witness_found={}/768 | unresolved_timeout={}/768",
        532 + sched_ex0, sched_wit, 236 - sched_ex0 - sched_wit
    );
    println!("  Total DFS nodes: {} | Sum setting ms: {} | Wall time: {:.2}s", total_nodes, sum_ms, t_global.elapsed().as_secs_f64());

    let mut rec_json = Vec::with_capacity(results.len());
    for r in &results {
        let w_str = match &r.witness {
            Some(w) => format!("{{\"pi1\":{:?},\"pi2\":{:?},\"key\":{:?}}}", w.pi1, w.pi2, w.key),
            None => "null".to_string(),
        };
        rec_json.push(format!(
            "    {{\"tier\":\"Tier1C_cal_9_10\",\"group\":\"calibration_768_outer\",\"cal_pair\":\"(9,10)\",\"w1\":{},\"w2\":{},\"dir\":\"{}\",\"layer\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"p\":{},\"status\":\"{}\",\"outer_checked\":{},\"nodes\":{},\"elapsed_ms\":{},\"witness\":{}}}",
            r.w1, r.w2, r.dir, r.layer, r.alpha, r.mode, r.p,
            r.status, r.outer_checked, r.nodes, r.elapsed_ms, w_str
        ));
    }

    let out_json = format!(
        "{{\n  \"max_threads\": {},\n  \"per_setting_timeout_secs\": {},\n  \"global_wall_limit_secs\": {},\n  \"brute_oracle\": {{\"passed\": {}, \"total\": {}}},\n  \"synthetic_97_fixtures_9_10\": {{\"passed\": {}, \"total\": {}}},\n  \"followup_29_summary\": {{\n    \"total_settings\": 29,\n    \"exact_zero\": {},\n    \"witness_found\": {},\n    \"unresolved_timeout\": {},\n    \"total_schedules\": 44,\n    \"sched_exact_zero\": {},\n    \"sched_witness\": {},\n    \"sched_unresolved\": {},\n    \"nodes\": {},\n    \"sum_ms\": {}\n  }},\n  \"combined_tier1c_9_10\": {{\n    \"total_settings\": 128,\n    \"exact_zero\": {},\n    \"witness_found\": {},\n    \"unresolved_timeout\": {},\n    \"total_schedules\": 192,\n    \"sched_exact_zero\": {},\n    \"sched_witness\": {},\n    \"sched_unresolved\": {}\n  }},\n  \"combined_calibration_768\": {{\n    \"total_schedules\": 768,\n    \"exact_zero_schedules\": {},\n    \"witness_found_schedules\": {},\n    \"unresolved_timeout_schedules\": {}\n  }},\n  \"total_elapsed_sec\": {:.3},\n  \"settings\": [\n{}\n  ]\n}}\n",
        MAX_THREADS,
        PER_SETTING_TIMEOUT_SECS,
        GLOBAL_WALL_LIMIT_SECS,
        o_pass, o_tot,
        s_pass, s_tot,
        ex0, wit, unr, sched_ex0, sched_wit, sched_unr, total_nodes, sum_ms,
        99 + ex0, wit, unr, 148 + sched_ex0, sched_wit, sched_unr,
        532 + sched_ex0, sched_wit, 236 - sched_ex0 - sched_wit,
        t_global.elapsed().as_secs_f64(),
        rec_json.join(",\n")
    );
    fs::write(Path::new("resolve_9_10_results.json"), out_json)
        .expect("Failed to write resolve_9_10_results.json");
    println!("Saved resolve_9_10_results.json");
}
