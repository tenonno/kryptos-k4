//! Resumable prefix-pair sharded continuation solver for:
//!   1. The 30 remaining unresolved (9,10) calibration outer-layer settings (44/192 schedules)
//!   2. Predeclared low-p (10,11) calibration outer-layer settings: p=5 (16 settings), p=6 (16 settings)
//!
//! Strictly <= 2 threads, global wall-clock cap 44 min (< 50 min budget),
//! per-tuple JSONL checkpoints under checkpoints/, exact certified partial coverage.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const N_K4: usize = 97;
const MAX_THREADS: usize = 2;
const GLOBAL_WALL_LIMIT_SECS: u64 = 44 * 60; // strictly < 50 min budget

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

const FACT: [u64; 12] = [
    1, 1, 2, 6, 24, 120, 720, 5_040, 40_320, 362_880, 3_628_800, 39_916_800,
];

#[derive(Clone, Copy)]
struct AlphabetData {
    to_idx: [u8; 26],
}

impl AlphabetData {
    fn new(s: &str) -> Self {
        let mut to_idx = [0u8; 26];
        for (i, b) in s.bytes().enumerate() {
            to_idx[(b - b'A') as usize] = i as u8;
        }
        Self { to_idx }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layer {
    ST1T2,
    T1T2S,
}

impl Layer {
    fn name(self) -> &'static str {
        match self {
            Layer::ST1T2 => "S_T1_T2",
            Layer::T1T2S => "T1_T2_S",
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

struct StageScratch {
    buckets: [[(usize, u8, i8); 24]; 12],
    counts: [usize; 12],
    active: [usize; 12],
    valid_base: [u128; 12],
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
            valid_base: [0; 12],
            off: [0; 12],
            seg_end: [0; 12],
            key: [255; 16],
            assigned: [255; 12],
        }
    }
}

/// Exact single-stage existence + witness solver with O(1) self-consistency bitmask pruning for fwd.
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
        for i in 1..n_act {
            let mut j = i;
            while j > 0 && scratch.counts[scratch.active[j]] > scratch.counts[scratch.active[j - 1]] {
                scratch.active.swap(j, j - 1);
                j -= 1;
            }
        }

        // Precompute u128 self-consistency bitmask valid_base[col] over all valid segment offsets
        for idx_a in 0..n_act {
            let col = scratch.active[idx_a];
            let cnt = scratch.counts[col];
            let col_len = if col < rem { q + 1 } else { q };
            let max_base = n - col_len;
            if cnt <= 1 {
                scratch.valid_base[col] = u128::MAX;
                continue;
            }
            let mut mask = 0u128;
            for base in 0..=max_base {
                let mut ok = true;
                let mut tmp_k = [255u8; 16];
                for i in 0..cnt {
                    let (row, pt, fres) = scratch.buckets[col][i];
                    let out_pos = base + row;
                    let res = if fres >= 0 { fres as usize } else { out_res[out_pos] as usize };
                    let k = k_req_val(pt, ct_eff[out_pos], mode);
                    if tmp_k[res] == 255 {
                        tmp_k[res] = k;
                    } else if tmp_k[res] != k {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    mask |= 1u128 << base;
                }
            }
            scratch.valid_base[col] = mask;
            if mask == 0 {
                // Early global prune: this active column has ZERO self-consistent offsets!
                return None;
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
            let vmask = sc.valid_base[col];

            for rank in 0..w {
                if (used_ranks & (1u32 << rank)) != 0 {
                    continue;
                }
                if (((pat >> rank) & 1) != 0) != need_long {
                    continue;
                }
                let base = sc.off[rank];
                if ((vmask >> base) & 1) == 0 {
                    continue;
                }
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

/// Iterative Heap's algorithm over the suffix `a[2..w]` with fixed prefix `(a[0], a[1])`.
struct ShardPermIter {
    a: [usize; 12],
    c: [usize; 12],
    w: usize,
    m: usize, // w - 2
    i: usize,
    started: bool,
}

impl ShardPermIter {
    fn new(w: usize, p0: usize, p1: usize) -> Self {
        let mut a = [0usize; 12];
        a[0] = p0;
        a[1] = p1;
        let mut pos = 2;
        for v in 0..w {
            if v != p0 && v != p1 {
                a[pos] = v;
                pos += 1;
            }
        }
        Self { a, c: [0; 12], w, m: w - 2, i: 0, started: false }
    }

    #[inline(always)]
    fn next_perm(&mut self) -> Option<&[usize]> {
        if !self.started {
            self.started = true;
            return Some(&self.a[0..self.w]);
        }
        while self.i < self.m {
            if self.c[self.i] < self.i {
                if self.i % 2 == 0 {
                    self.a.swap(2, 2 + self.i);
                } else {
                    self.a.swap(2 + self.c[self.i], 2 + self.i);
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

#[derive(Clone)]
struct Witness {
    pi1: Vec<usize>,
    pi2: Vec<usize>,
    key: Vec<u8>,
}

/// Build canonical list of prefix-pair shards (p0, p1) with p0 != p1 for width w_small.
fn shard_pairs(w_small: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(w_small * (w_small - 1));
    for a in 0..w_small {
        for b in 0..w_small {
            if a != b {
                out.push((a, b));
            }
        }
    }
    out
}

/// Run ONE exact prefix-pair shard `(p0, p1)` of a double-columnar setting.
/// Returns `Ok((nodes, Option<Witness>))` if the entire shard completed, or `Err(nodes)` if deadline hit mid-shard.
fn run_one_shard(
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
    p0: usize,
    p1: usize,
    deadline: Option<Instant>,
) -> Result<(u64, Option<Witness>), u64> {
    let w_small = w1.min(w2);
    let mut iter = ShardPermIter::new(w_small, p0, p1);
    let mut scratch = StageScratch::new();
    let mut tau = vec![0usize; n];
    let mut buf_ct = vec![0u8; n];
    let mut out_res_modp: Vec<u8> = (0..n).map(|i| (i % p) as u8).collect();
    let mut buf_cribs = Vec::with_capacity(cribs_pt_idx.len());
    let mut nodes = 0u64;
    let mut checked = 0u64;

    while let Some(pi_s) = iter.next_perm() {
        if (checked & 63) == 0 {
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    return Err(nodes);
                }
            }
        }
        checked += 1;

        if w1 <= w2 {
            fill_stage_map(n, w1, pi_s, inv1, &mut tau);
            buf_cribs.clear();
            for &(u, pt) in cribs_pt_idx {
                let v = tau[u];
                let fres = match layer {
                    Layer::ST1T2 => (u % p) as i8,
                    Layer::T1T2S => -1i8,
                };
                buf_cribs.push((v, pt, fres));
            }
            if let Some((pi2, key)) = exists_single_stage(
                n, w2, inv2, p, mode, ct_idx, &out_res_modp,
                &buf_cribs, large_patterns, &mut scratch, &mut nodes,
            ) {
                return Ok((nodes, Some(Witness { pi1: pi_s.to_vec(), pi2, key })));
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
            buf_cribs.clear();
            for &(u, pt) in cribs_pt_idx {
                let fres = match layer {
                    Layer::ST1T2 => (u % p) as i8,
                    Layer::T1T2S => -1i8,
                };
                buf_cribs.push((u, pt, fres));
            }
            if let Some((pi1, key)) = exists_single_stage(
                n, w1, inv1, p, mode, &buf_ct, &out_res_modp,
                &buf_cribs, large_patterns, &mut scratch, &mut nodes,
            ) {
                return Ok((nodes, Some(Witness { pi1, pi2: pi_s.to_vec(), key })));
            }
        }
    }
    Ok((nodes, None))
}

#[derive(Clone)]
struct TupleJob {
    priority: &'static str,
    cal_pair: &'static str,
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    alpha_i: usize,
    mode: u8,
    p: usize,
    timeout_secs: u64,
}

impl TupleJob {
    fn dir(&self) -> &'static str {
        if self.inv1 { "inv_inv" } else { "fwd_fwd" }
    }
    fn alpha(&self) -> &'static str {
        if self.alpha_i == 0 { "STD" } else { "KRYPTOS" }
    }
    fn mode_name(&self) -> &'static str {
        if self.mode == 0 { "Vig" } else { "Beau" }
    }
    fn slug(&self) -> String {
        format!(
            "{}_{}_{}_{}_{}_{}_p{}",
            self.w1, self.w2, self.dir(), self.layer.name(), self.alpha(), self.mode_name(), self.p
        )
    }
}

struct TupleOutcome {
    job: TupleJob,
    status: &'static str, // "exact_zero", "witness_found", "unresolved_partial"
    completed_shards: usize,
    total_shards: usize,
    completed_outer_perms: u64,
    total_outer_perms: u64,
    nodes: u64,
    elapsed_ms: u128,
    witness: Option<Witness>,
}

/// Load already-completed shard indices from a tuple's JSONL checkpoint file.
fn load_completed_shards(ckpt_path: &Path) -> (HashSet<usize>, u64) {
    let mut done = HashSet::new();
    let mut nodes_acc = 0u64;
    if let Ok(content) = fs::read_to_string(ckpt_path) {
        for line in content.lines() {
            if let Some(pos) = line.find("\"shard\":") {
                let rest = &line[pos + 8..];
                let num_s: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(sid) = num_s.parse::<usize>() {
                    done.insert(sid);
                }
            }
            if let Some(pos) = line.find("\"nodes\":") {
                let rest = &line[pos + 8..];
                let num_s: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(n) = num_s.parse::<u64>() {
                    nodes_acc += n;
                }
            }
        }
    }
    (done, nodes_acc)
}

/// Parse the 30 unresolved Tier1C_cal_9_10 settings directly from results.json (zero hardcoding).
fn load_unresolved_9_10_from_results(path: &Path) -> Vec<TupleJob> {
    let text = fs::read_to_string(path).expect("Missing experiments/exact_calibration_routes/results.json");
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.contains("\"tier\":\"Tier1C_cal_9_10\"") || !line.contains("\"status\":\"unresolved_timeout\"") {
            continue;
        }
        let get_str = |key: &str| -> String {
            let pat = format!("\"{}\":\"", key);
            let i = line.find(&pat).unwrap() + pat.len();
            let rest = &line[i..];
            let j = rest.find('"').unwrap();
            rest[..j].to_string()
        };
        let get_usize = |key: &str| -> usize {
            let pat = format!("\"{}\":", key);
            let i = line.find(&pat).unwrap() + pat.len();
            let rest = &line[i..];
            let s: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            s.parse().unwrap()
        };
        let w1 = get_usize("w1");
        let w2 = get_usize("w2");
        let dir = get_str("dir");
        let layer_s = get_str("layer");
        let alpha_s = get_str("alpha");
        let mode_s = get_str("mode");
        let p = get_usize("p");
        let is_inv = dir == "inv_inv";
        let layer = if layer_s == "S_T1_T2" { Layer::ST1T2 } else { Layer::T1T2S };
        let alpha_i = if alpha_s == "STD" { 0 } else { 1 };
        let mode = if mode_s == "Vig" { 0 } else { 1 };
        out.push(TupleJob {
            priority: "P1_cal_9_10_remaining",
            cal_pair: "(9,10)",
            w1, w2, inv1: is_inv, inv2: is_inv, layer, alpha_i, mode, p,
            timeout_secs: 120,
        });
    }
    out.sort_by_key(|j| (j.p, j.inv1, j.layer as usize, j.alpha_i, j.mode));
    assert_eq!(out.len(), 30, "Expected 30 unresolved (9,10) settings in results.json");
    out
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

/// 97-letter planted controls at each period range ((9,10) p=9,10,11,12 and (10,11) p=5,6)
/// run through the EXACT sharded solver under the same time caps.
fn run_planted_controls(
    alphas: &[AlphabetData; 2],
    cribs_by_alpha: &[Vec<(usize, u8)>; 2],
    pats10: &[u32],
    pats11: &[u32],
) -> Vec<String> {
    let mut rng = Rng64(2026120777);
    let specs: [(usize, usize, bool, Layer, usize, u8, usize, u64); 6] = [
        (9, 10, false, Layer::ST1T2, 0, 0, 9, 120),
        (10, 9, true, Layer::ST1T2, 1, 1, 10, 120),
        (9, 10, false, Layer::T1T2S, 0, 1, 11, 120),
        (9, 10, false, Layer::ST1T2, 1, 0, 12, 120),
        (10, 11, false, Layer::ST1T2, 0, 0, 5, 90),
        (11, 10, true, Layer::T1T2S, 1, 1, 6, 90),
    ];

    let mut summaries = Vec::new();
    for (idx, &(w1, w2, is_inv, layer, alpha_i, mode, p, cap_s)) in specs.iter().enumerate() {
        let mut pt_std = [0u8; N_K4];
        for c in pt_std.iter_mut() { *c = rng.gen_range(26) as u8; }
        for &(pos, ch) in &CRIBS_K4 { pt_std[pos] = ch; }
        let pt_idx: Vec<u8> = pt_std.iter().map(|&c| alphas[alpha_i].to_idx[c as usize]).collect();

        let mut pi1: Vec<usize> = (0..w1).collect();
        let mut pi2: Vec<usize> = (0..w2).collect();
        rng.shuffle(&mut pi1);
        rng.shuffle(&mut pi2);
        // Place small-axis planted permutation in shard 3 (non-trivial early/mid shard so 97-char test verifies sharding + cap!)
        let w_s = w1.min(w2);
        if w1 <= w2 {
            // Put (0, 4) as prefix of pi1 (shard index 3)
            let pos0 = pi1.iter().position(|&x| x == 0).unwrap();
            pi1.swap(0, pos0);
            let pos4 = pi1.iter().position(|&x| x == 4).unwrap();
            pi1.swap(1, pos4);
        } else {
            let pos0 = pi2.iter().position(|&x| x == 0).unwrap();
            pi2.swap(0, pos0);
            let pos4 = pi2.iter().position(|&x| x == 4).unwrap();
            pi2.swap(1, pos4);
        }

        let key: Vec<u8> = (0..p).map(|_| rng.gen_range(26) as u8).collect();
        let ct_idx = encrypt_double(&pt_idx, w1, &pi1, is_inv, w2, &pi2, is_inv, layer, &key, mode);

        let lp = if w1.max(w2) == 10 { pats10 } else { pats11 };
        let shards = shard_pairs(w_s);
        let ts = Instant::now();
        let dl = ts + Duration::from_secs(cap_s);
        let mut found_wit: Option<Witness> = None;
        let mut shards_run = 0usize;
        for &(p0, p1) in &shards {
            shards_run += 1;
            match run_one_shard(
                N_K4, &ct_idx, &cribs_by_alpha[alpha_i], w1, w2, is_inv, is_inv, layer, p, mode, lp,
                p0, p1, Some(dl),
            ) {
                Ok((_, Some(w))) => {
                    found_wit = Some(w);
                    break;
                }
                Ok((_, None)) => {}
                Err(_) => break,
            }
        }
        let w = found_wit.unwrap_or_else(|| panic!("Planted control {} failed within {}s cap!", idx, cap_s));
        let kf: Vec<u8> = w.key.iter().map(|&x| if x == 255 { 0 } else { x }).collect();
        let dec = decrypt_double(&ct_idx, w1, &w.pi1, is_inv, w2, &w.pi2, is_inv, layer, &kf, mode);
        for &(u, pt) in &cribs_by_alpha[alpha_i] {
            assert_eq!(dec[u], pt);
        }
        let ms = ts.elapsed().as_millis();
        println!(
            "  Control {}: ({},{}) {} {} p={} cap={}s -> RECOVERED in shard {}/{} ({}ms)",
            idx + 1, w1, w2, if is_inv { "inv_inv" } else { "fwd_fwd" }, layer.name(), p, cap_s, shards_run, shards.len(), ms
        );
        summaries.push(format!(
            "    {{\"case\":{},\"w1\":{},\"w2\":{},\"dir\":\"{}\",\"layer\":\"{}\",\"p\":{},\"cap_sec\":{},\"recovered\":true,\"shards_run\":{},\"elapsed_ms\":{}}}",
            idx + 1, w1, w2, if is_inv { "inv_inv" } else { "fwd_fwd" }, layer.name(), p, cap_s, shards_run, ms
        ));
    }
    summaries
}

fn main() {
    let t_global = Instant::now();
    let global_deadline = t_global + Duration::from_secs(GLOBAL_WALL_LIMIT_SECS);

    let alphas = [AlphabetData::new(STD_ALPHA), AlphabetData::new(KRY_ALPHA)];
    let k4_std: Vec<u8> = K4_CT_STR.bytes().map(|b| b - b'A').collect();
    let k4_by_alpha: [Vec<u8>; 2] = [
        k4_std.iter().map(|&c| alphas[0].to_idx[c as usize]).collect(),
        k4_std.iter().map(|&c| alphas[1].to_idx[c as usize]).collect(),
    ];
    let cribs_by_alpha: [Vec<(usize, u8)>; 2] = [
        CRIBS_K4.iter().map(|&(u, c)| (u, alphas[0].to_idx[c as usize])).collect(),
        CRIBS_K4.iter().map(|&(u, c)| (u, alphas[1].to_idx[c as usize])).collect(),
    ];

    let pats10 = Arc::new(gen_length_patterns(10, N_K4 % 10));
    let pats11 = Arc::new(gen_length_patterns(11, N_K4 % 11));

    println!("=== 1. 97-Letter Planted Controls (at each period range & time cap) ===");
    let ctrl_json = run_planted_controls(&alphas, &cribs_by_alpha, &pats10, &pats11);

    // Build continuation queue:
    //   Priority 1: 30 remaining unresolved (9,10) settings from results.json
    //   Priority 2: 16 (10,11) p=5 settings (cap 90s)
    //   Priority 3: 16 (10,11) p=6 settings (cap 90s)
    let mut jobs = load_unresolved_9_10_from_results(Path::new("results.json"));
    for p in [5usize, 6usize] {
        let pri = if p == 5 { "P2A_cal_10_11_p5" } else { "P2B_cal_10_11_p6" };
        for &(w1, w2, is_inv) in &[(10usize, 11usize, false), (11usize, 10usize, true)] {
            for &layer in &[Layer::ST1T2, Layer::T1T2S] {
                for alpha_i in 0..2usize {
                    for mode in 0..2u8 {
                        jobs.push(TupleJob {
                            priority: pri,
                            cal_pair: "(10,11)",
                            w1, w2, inv1: is_inv, inv2: is_inv, layer, alpha_i, mode, p,
                            timeout_secs: 90,
                        });
                    }
                }
            }
        }
    }
    assert_eq!(jobs.len(), 62);

    let ckpt_dir = Path::new("checkpoints");
    fs::create_dir_all(ckpt_dir).expect("Failed to create checkpoints/");

    println!(
        "\n=== 2. Running 62 Sharded Continuation Tuples (30 remaining (9,10) + 16 (10,11) p=5 + 16 (10,11) p=6, {} threads max, global cap {} min) ===",
        MAX_THREADS, GLOBAL_WALL_LIMIT_SECS / 60
    );

    let jobs_arc = Arc::new(jobs);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let k4_arc = Arc::new(k4_by_alpha);
    let cribs_arc = Arc::new(cribs_by_alpha);

    let mut handles = Vec::new();
    for _ in 0..MAX_THREADS {
        let jc = Arc::clone(&jobs_arc);
        let ic = Arc::clone(&next_idx);
        let kc = Arc::clone(&k4_arc);
        let cc = Arc::clone(&cribs_arc);
        let p10 = Arc::clone(&pats10);
        let p11 = Arc::clone(&pats11);

        handles.push(thread::spawn(move || {
            let mut local = Vec::new();
            loop {
                let idx = ic.fetch_add(1, Ordering::Relaxed);
                if idx >= jc.len() {
                    break;
                }
                let j = jc[idx].clone();
                let w_s = j.w1.min(j.w2);
                let shards = shard_pairs(w_s);
                let total_shards = shards.len();
                let perms_per_shard = FACT[w_s - 2];
                let total_outer_perms = FACT[w_s];
                let ckpt_path = Path::new("checkpoints").join(format!("{}.jsonl", j.slug()));
                let (mut done_set, mut nodes_acc) = load_completed_shards(&ckpt_path);

                let ts = Instant::now();
                let sdl = (ts + Duration::from_secs(j.timeout_secs)).min(global_deadline);
                let lp: &[u32] = if j.w1.max(j.w2) == 10 { &p10 } else { &p11 };

                let mut found_wit: Option<Witness> = None;
                let mut timed_out = false;

                for (sid, &(p0, p1)) in shards.iter().enumerate() {
                    if done_set.contains(&sid) {
                        continue;
                    }
                    if Instant::now() >= sdl {
                        timed_out = true;
                        break;
                    }
                    let t_sh = Instant::now();
                    match run_one_shard(
                        N_K4, &kc[j.alpha_i], &cc[j.alpha_i],
                        j.w1, j.w2, j.inv1, j.inv2, j.layer, j.p, j.mode, lp,
                        p0, p1, Some(sdl),
                    ) {
                        Ok((sh_nodes, Some(w))) => {
                            nodes_acc += sh_nodes;
                            found_wit = Some(w);
                            break;
                        }
                        Ok((sh_nodes, None)) => {
                            nodes_acc += sh_nodes;
                            done_set.insert(sid);
                            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&ckpt_path) {
                                let _ = writeln!(
                                    f,
                                    "{{\"shard\":{},\"prefix\":[{},{}],\"status\":\"exact_zero\",\"nodes\":{},\"ms\":{}}}",
                                    sid, p0, p1, sh_nodes, t_sh.elapsed().as_millis()
                                );
                            }
                        }
                        Err(partial_nodes) => {
                            nodes_acc += partial_nodes;
                            timed_out = true;
                            break;
                        }
                    }
                }

                let status = if found_wit.is_some() {
                    "witness_found"
                } else if done_set.len() == total_shards {
                    "exact_zero"
                } else {
                    let _ = timed_out;
                    "unresolved_partial"
                };
                let completed_shards = done_set.len();
                let completed_outer_perms = (completed_shards as u64) * perms_per_shard;
                let ms = ts.elapsed().as_millis();
                println!(
                    "  [{}] {:44} -> {:18} ({:2}/{:2} shards = {:5.1}%) nodes={:11} {}ms",
                    j.priority, j.slug(), status, completed_shards, total_shards,
                    100.0 * (completed_shards as f64) / (total_shards as f64),
                    nodes_acc, ms
                );
                local.push(TupleOutcome {
                    job: j,
                    status,
                    completed_shards,
                    total_shards,
                    completed_outer_perms,
                    total_outer_perms,
                    nodes: nodes_acc,
                    elapsed_ms: ms,
                    witness: found_wit,
                });
            }
            local
        }));
    }

    let mut outcomes = Vec::with_capacity(62);
    for h in handles {
        outcomes.extend(h.join().unwrap());
    }
    outcomes.sort_by_key(|o| (o.job.priority, o.job.p, o.job.inv1, o.job.layer as usize, o.job.alpha_i, o.job.mode));

    // Print priority summaries
    println!("\n=== Continuation Summary ===");
    let mut p1_closed_can = 0usize;
    let mut p1_closed_sched = 0usize;
    let mut p2a_closed_can = 0usize;
    let mut p2a_closed_sched = 0usize;
    let mut p2b_closed_can = 0usize;
    let mut p2b_closed_sched = 0usize;

    for pri in ["P1_cal_9_10_remaining", "P2A_cal_10_11_p5", "P2B_cal_10_11_p6"] {
        let sub: Vec<&TupleOutcome> = outcomes.iter().filter(|o| o.job.priority == pri).collect();
        let ex0 = sub.iter().filter(|o| o.status == "exact_zero").count();
        let wit = sub.iter().filter(|o| o.status == "witness_found").count();
        let unr = sub.iter().filter(|o| o.status == "unresolved_partial").count();
        let sched_ex0: usize = sub.iter().filter(|o| o.status == "exact_zero").map(|o| if o.job.mode == 0 { 2 } else { 1 }).sum();
        let sched_tot: usize = sub.iter().map(|o| if o.job.mode == 0 { 2 } else { 1 }).sum();
        let mean_pct: f64 = sub.iter().map(|o| 100.0 * (o.completed_shards as f64) / (o.total_shards as f64)).sum::<f64>() / (sub.len() as f64);
        println!(
            "  {:24}: exact_zero={:2}/{:2} canonical ({:2}/{:2} scheds) | witness={} | unresolved_partial={:2} | mean_certified_coverage={:.1}%",
            pri, ex0, sub.len(), sched_ex0, sched_tot, wit, unr, mean_pct
        );
        if pri == "P1_cal_9_10_remaining" { p1_closed_can = ex0; p1_closed_sched = sched_ex0; }
        if pri == "P2A_cal_10_11_p5" { p2a_closed_can = ex0; p2a_closed_sched = sched_ex0; }
        if pri == "P2B_cal_10_11_p6" { p2b_closed_can = ex0; p2b_closed_sched = sched_ex0; }
    }

    // Combined totals across ALL 512 canonical (= 768 calibration schedules)
    // Prior closed: 128 (7,8) + 128 (8,9) + 98 (9,10) = 354 canonical (= 192 + 192 + 148 = 532 schedules)
    let comb_can_closed = 354 + p1_closed_can + p2a_closed_can + p2b_closed_can;
    let comb_can_unres = 512 - comb_can_closed;
    let comb_sched_closed = 532 + p1_closed_sched + p2a_closed_sched + p2b_closed_sched;
    let comb_sched_unres = 768 - comb_sched_closed;
    let comb_vig_dup_closed = comb_sched_closed - comb_can_closed; // Variant schedules closed by Vig equivalence
    println!(
        "\nCOMBINED CALIBRATION TOTALS: canonical exact_zero={}/512 (unresolved={}/512) | schedules exact_zero={}/768 (unresolved={}/768, of which {} are duplicated Variant labels)",
        comb_can_closed, comb_can_unres, comb_sched_closed, comb_sched_unres, comb_vig_dup_closed
    );

    // Save JSON
    let mut rec_json = Vec::new();
    for o in &outcomes {
        let w_str = match &o.witness {
            Some(w) => format!("{{\"pi1\":{:?},\"pi2\":{:?},\"key\":{:?}}}", w.pi1, w.pi2, w.key),
            None => "null".to_string(),
        };
        let sched_mult = if o.job.mode == 0 { 2 } else { 1 };
        rec_json.push(format!(
            "    {{\"priority\":\"{}\",\"slug\":\"{}\",\"cal_pair\":\"{}\",\"w1\":{},\"w2\":{},\"dir\":\"{}\",\"layer\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"schedule_weight\":{},\"p\":{},\"status\":\"{}\",\"completed_shards\":{},\"total_shards\":{},\"certified_pct\":{:.2},\"completed_outer_perms\":{},\"total_outer_perms\":{},\"nodes\":{},\"elapsed_ms\":{},\"witness\":{}}}",
            o.job.priority, o.job.slug(), o.job.cal_pair, o.job.w1, o.job.w2, o.job.dir(), o.job.layer.name(),
            o.job.alpha(), o.job.mode_name(), sched_mult, o.job.p, o.status,
            o.completed_shards, o.total_shards, 100.0 * (o.completed_shards as f64) / (o.total_shards as f64),
            o.completed_outer_perms, o.total_outer_perms, o.nodes, o.elapsed_ms, w_str
        ));
    }

    let out_json = format!(
        "{{\n  \"max_threads\": {},\n  \"global_wall_limit_sec\": {},\n  \"total_elapsed_sec\": {:.3},\n  \"planted_controls\": [\n{}\n  ],\n  \"combined_calibration_totals\": {{\n    \"canonical_total\": 512,\n    \"canonical_exact_zero\": {},\n    \"canonical_unresolved\": {},\n    \"schedules_total\": 768,\n    \"schedules_exact_zero\": {},\n    \"schedules_unresolved\": {},\n    \"duplicated_variant_schedules_exact_zero\": {},\n    \"newly_closed_9_10_canonical\": {},\n    \"newly_closed_9_10_schedules\": {},\n    \"newly_closed_10_11_p5_canonical\": {},\n    \"newly_closed_10_11_p5_schedules\": {},\n    \"newly_closed_10_11_p6_canonical\": {},\n    \"newly_closed_10_11_p6_schedules\": {}\n  }},\n  \"outcomes\": [\n{}\n  ]\n}}\n",
        MAX_THREADS, GLOBAL_WALL_LIMIT_SECS, t_global.elapsed().as_secs_f64(),
        ctrl_json.join(",\n"),
        comb_can_closed, comb_can_unres,
        comb_sched_closed, comb_sched_unres, comb_vig_dup_closed,
        p1_closed_can, p1_closed_sched,
        p2a_closed_can, p2a_closed_sched,
        p2b_closed_can, p2b_closed_sched,
        rec_json.join(",\n")
    );
    fs::write(Path::new("continuation_results.json"), out_json).expect("Failed to write continuation_results.json");
    println!("Saved experiments/exact_calibration_routes/continuation_results.json (total {:.2}s)", t_global.elapsed().as_secs_f64());
}
