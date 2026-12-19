//! Exact exhaustive solver for non-consecutive width pairs in double ragged unpadded
//! columnar transposition:
//!   - (7, 9) & (9, 7): all 4 orientations x all 3 substitution layers x p = 2..12
//!   - (7, 10) & (10, 7): all 4 orientations x all 3 substitution layers x p = 2..12
//!   - (8, 10) & (10, 8): fwd_fwd & inv_inv x outer layers (S_T1_T2, T1_T2_S) x p = 2..12
//!
//! All K4 ciphertext, alphabets, and cribs are passed at runtime from `k4/data.py`.
//! Includes N=29 prime (3,5)&(5,3) 480-setting brute-force oracle.

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const N_K4: usize = 97;
const PER_SETTING_TIMEOUT_SECS: u64 = 180;

#[derive(Clone)]
struct AlphabetData {
    name: &'static str,
    to_idx: [u8; 26],
}

impl AlphabetData {
    fn new(name: &'static str, s: &str) -> Self {
        let mut to_idx = [0u8; 26];
        let bytes: Vec<u8> = s.bytes().filter(|b| *b >= b'A' && *b <= b'Z').collect();
        assert_eq!(bytes.len(), 26);
        for (i, &b) in bytes.iter().enumerate() {
            to_idx[(b - b'A') as usize] = i as u8;
        }
        Self { name, to_idx }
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
    fn from_str(s: &str) -> Self {
        match s {
            "S_T1_T2" => Layer::ST1T2,
            "T1_S_T2" => Layer::T1ST2,
            "T1_T2_S" => Layer::T1T2S,
            _ => panic!("bad layer: {}", s),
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

fn gen_reachable_offsets(n: usize, w: usize) -> Vec<usize> {
    let q = n / w;
    let rem = n % w;
    let mut offs = Vec::new();
    for a in 0..=rem {
        for b in 0..=(w - rem) {
            if a + b < w {
                offs.push(a * (q + 1) + b * q);
            }
        }
    }
    offs.sort_unstable();
    offs.dedup();
    offs
}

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
    reach_offs: &[usize],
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

        // Fast pattern-independent offset mask precheck on all active columns with >= 2 cribs!
        // `valid_off_mask[col]` has bit `base` set iff column `col` alone has no internal key conflict at `base`.
        let mut valid_off_mask = [u128::MAX; 12];
        if n <= 120 {
            for ai in 0..n_act {
                let col = scratch.active[ai];
                let cnt = scratch.counts[col];
                if cnt < 2 {
                    break; // sorted descending, remaining columns have <= 1 crib (always internally consistent)
                }
                let clen = if col < rem { q + 1 } else { q };
                let mut mask = 0u128;
                for &base in reach_offs {
                    if base + clen > n {
                        continue;
                    }
                    let mut tmp_k = [255u8; 16];
                    let mut ok = true;
                    for i in 0..cnt {
                        let (row, pt, fres) = scratch.buckets[col][i];
                        let out_pos = base + row;
                        let res = if fres >= 0 { fres as usize } else { out_res[out_pos] as usize };
                        let kv = k_req_val(pt, ct_eff[out_pos], mode);
                        if tmp_k[res] == 255 {
                            tmp_k[res] = kv;
                        } else if tmp_k[res] != kv {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        mask |= 1u128 << base;
                    }
                }
                if mask == 0 {
                    return None; // Immediate rejection across ALL 120 length patterns!
                }
                valid_off_mask[col] = mask;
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
            valid_off_mask: &[u128; 12],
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
            let vom = valid_off_mask[col];

            for rank in 0..w {
                if (used_ranks & (1u32 << rank)) != 0 {
                    continue;
                }
                if (((pat >> rank) & 1) != 0) != need_long {
                    continue;
                }
                let base = sc.off[rank];
                if (vom & (1u128 << base)) == 0 {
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
                    if dfs_fwd(
                        depth + 1,
                        n_act,
                        w,
                        rem,
                        pat,
                        used_ranks | (1u32 << rank),
                        mode,
                        ct_eff,
                        out_res,
                        valid_off_mask,
                        sc,
                        nodes,
                    ) {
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
            if dfs_fwd(
                0,
                n_act,
                w,
                rem,
                pat,
                0,
                mode,
                ct_eff,
                out_res,
                &valid_off_mask,
                scratch,
                nodes,
            ) {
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
                        pi[r] = if ((pat >> r) & 1) != 0 {
                            rem_long.pop().unwrap()
                        } else {
                            rem_short.pop().unwrap()
                        };
                    }
                }
                return Some((pi, scratch.key[0..p].to_vec()));
            }
        }
    } else {
        fn dfs_inv(
            depth: usize,
            n_act: usize,
            pat: u32,
            used_cols: u32,
            w: usize,
            mode: u8,
            ct_eff: &[u8],
            out_res: &[u8],
            valid_col_mask: &[u32; 12],
            sc: &mut StageScratch,
            nodes: &mut u64,
        ) -> bool {
            *nodes += 1;
            if depth == n_act {
                return true;
            }
            let rank = sc.active[depth];
            let cnt = sc.counts[rank];
            let mut cm = valid_col_mask[rank] & !used_cols;

            while cm != 0 {
                let col = cm.trailing_zeros() as usize;
                cm &= cm - 1;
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
                    if dfs_inv(
                        depth + 1,
                        n_act,
                        pat,
                        used_cols | (1u32 << col),
                        w,
                        mode,
                        ct_eff,
                        out_res,
                        valid_col_mask,
                        sc,
                        nodes,
                    ) {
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

        // Precompute valid column bitmasks per reachable `(offset, is_long)` segment once across all patterns!
        let full_long_mask: u32 = (1u32 << rem) - 1;
        let full_short_mask: u32 = ((1u32 << w) - 1) ^ full_long_mask;
        let mut seg_valid_cols = [[0u32; 128]; 2];
        if n < 128 {
            let mut crib_at_pos = [(255u8, 0i8); 128];
            for &(in_pos, pt, fres) in cribs {
                crib_at_pos[in_pos] = (pt, fres);
            }
            for &base in reach_offs {
                for is_long_i in 0..2usize {
                    let slen = if is_long_i == 1 { q + 1 } else { q };
                    if base + slen > n {
                        continue;
                    }
                    let mut seg_cribs = [(0usize, 0u8, 0i8); 24];
                    let mut scnt = 0usize;
                    for row in 0..slen {
                        let (pt, fres) = crib_at_pos[base + row];
                        if pt != 255 {
                            seg_cribs[scnt] = (row, pt, fres);
                            scnt += 1;
                        }
                    }
                    if scnt < 2 {
                        seg_valid_cols[is_long_i][base] = if is_long_i == 1 { full_long_mask } else { full_short_mask };
                        continue;
                    }
                    let (c_start, c_end) = if is_long_i == 1 { (0, rem) } else { (rem, w) };
                    let mut cm = 0u32;
                    for col in c_start..c_end {
                        let mut tmp_k = [255u8; 16];
                        let mut ok = true;
                        for i in 0..scnt {
                            let (row, pt, fres) = seg_cribs[i];
                            let out_pos = row * w + col;
                            let res = if fres >= 0 { fres as usize } else { out_res[out_pos] as usize };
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
                    seg_valid_cols[is_long_i][base] = cm;
                }
            }
        }

        for &pat in patterns {
            let mut cur = 0usize;
            let mut valid_col_mask = [0u32; 12];
            let mut pat_ok = true;
            for r in 0..w {
                let is_l = ((pat >> r) & 1) as usize;
                if n < 128 {
                    let cm = seg_valid_cols[is_l][cur];
                    if cm == 0 {
                        pat_ok = false;
                        break;
                    }
                    valid_col_mask[r] = cm;
                } else {
                    valid_col_mask[r] = if is_l == 1 { full_long_mask } else { full_short_mask };
                }
                scratch.off[r] = cur;
                cur += if is_l == 1 { q + 1 } else { q };
                scratch.seg_end[r] = cur;
                scratch.counts[r] = 0;
                scratch.assigned[r] = 255;
            }
            if !pat_ok {
                continue;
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
            if dfs_inv(
                0,
                n_act,
                pat,
                0,
                w,
                mode,
                ct_eff,
                out_res,
                &valid_col_mask,
                scratch,
                nodes,
            ) {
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
                        pi[r] = if ((pat >> r) & 1) != 0 {
                            rem_long.pop().unwrap()
                        } else {
                            rem_short.pop().unwrap()
                        };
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
    large_reach_offs: &[usize],
    setting_deadline: Option<Instant>,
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
            if let Some(dl) = setting_deadline {
                if Instant::now() >= dl {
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
                n,
                w2,
                inv2,
                p,
                mode,
                ct_idx,
                &out_res_modp,
                &buf_cribs,
                large_patterns,
                large_reach_offs,
                &mut scratch,
                &mut nodes,
            ) {
                return (
                    "witness_found",
                    outer_checked,
                    nodes,
                    Some(Witness { pi1: pi_s.to_vec(), pi2, key }),
                );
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
                n,
                w1,
                inv1,
                p,
                mode,
                &buf_ct,
                &out_res_modp,
                &buf_cribs,
                large_patterns,
                large_reach_offs,
                &mut scratch,
                &mut nodes,
            ) {
                return (
                    "witness_found",
                    outer_checked,
                    nodes,
                    Some(Witness { pi1, pi2: pi_s.to_vec(), key }),
                );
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
}

/// Non-consecutive small-analog brute-force oracle: N=29 prime, widths (3, 5) & (5, 3),
/// all 4 orientations x all 3 layers x 2 alphabets x 2 modes x p = 2..6 = 480 settings!
fn run_nonconsecutive_brute_oracle(alphas: &[AlphabetData; 2]) -> (usize, usize) {
    let n = 29usize;
    let mut rng = Rng64(2026120877);
    let pt_raw: Vec<u8> = (0..n).map(|_| rng.gen_range(26) as u8).collect();
    let crib_positions = [3usize, 4, 5, 6, 7, 15, 16, 17, 18];
    let pats5 = gen_length_patterns(5, n % 5);
    let offs5 = gen_reachable_offsets(n, 5);

    let mut perms3 = Vec::new();
    let mut it3 = PermIter::new(3);
    while let Some(p) = it3.next_perm() {
        perms3.push(p.to_vec());
    }
    let mut perms5 = Vec::new();
    let mut it5 = PermIter::new(5);
    while let Some(p) = it5.next_perm() {
        perms5.push(p.to_vec());
    }

    let mut checked = 0usize;
    for &(w1, w2) in &[(3usize, 5usize), (5usize, 3usize)] {
        for &(inv1, inv2) in &[(false, false), (true, true), (false, true), (true, false)] {
            for &layer in &[Layer::ST1T2, Layer::T1ST2, Layer::T1T2S] {
                for alpha in alphas {
                    for mode in 0..2u8 {
                        for p in 2..=6usize {
                            // Alternate planted SAT and random CT
                            let ct_idx: Vec<u8> = if checked % 2 == 0 {
                                let pi1 = if w1 == 3 {
                                    &perms3[rng.gen_range(perms3.len())]
                                } else {
                                    &perms5[rng.gen_range(perms5.len())]
                                };
                                let pi2 = if w2 == 3 {
                                    &perms3[rng.gen_range(perms3.len())]
                                } else {
                                    &perms5[rng.gen_range(perms5.len())]
                                };
                                let key: Vec<u8> = (0..p).map(|_| rng.gen_range(26) as u8).collect();
                                let pt_a: Vec<u8> = pt_raw.iter().map(|&c| alpha.to_idx[c as usize]).collect();
                                encrypt_double(&pt_a, w1, pi1, inv1, w2, pi2, inv2, layer, &key, mode)
                            } else {
                                (0..n).map(|_| rng.gen_range(26) as u8).collect()
                            };

                            let cribs_a: Vec<(usize, u8)> = crib_positions
                                .iter()
                                .map(|&pos| (pos, alpha.to_idx[pt_raw[pos] as usize]))
                                .collect();

                            let (status, _, _, _) = solve_double_exists(
                                n,
                                &ct_idx,
                                &cribs_a,
                                w1,
                                w2,
                                inv1,
                                inv2,
                                layer,
                                p,
                                mode,
                                &pats5,
                                &offs5,
                                None,
                            );

                            // Exhaustive 3! x 5! = 720 brute-force check
                            let p_list1 = if w1 == 3 { &perms3 } else { &perms5 };
                            let p_list2 = if w2 == 3 { &perms3 } else { &perms5 };
                            let mut bf_exists = false;
                            let mut t1 = [0usize; 29];
                            let mut t2 = [0usize; 29];
                            'outer: for pi1 in p_list1 {
                                fill_stage_map(n, w1, pi1, inv1, &mut t1);
                                for pi2 in p_list2 {
                                    fill_stage_map(n, w2, pi2, inv2, &mut t2);
                                    let mut key_req = [255u8; 8];
                                    let mut ok = true;
                                    for &(u, pt_v) in &cribs_a {
                                        let v = t1[u];
                                        let z = t2[v];
                                        let res = match layer {
                                            Layer::ST1T2 => u % p,
                                            Layer::T1ST2 => v % p,
                                            Layer::T1T2S => z % p,
                                        };
                                        let kv = k_req_val(pt_v, ct_idx[z], mode);
                                        if key_req[res] == 255 {
                                            key_req[res] = kv;
                                        } else if key_req[res] != kv {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        bf_exists = true;
                                        break 'outer;
                                    }
                                }
                            }
                            assert_eq!(status == "witness_found", bf_exists, "Oracle mismatch at setting {}", checked);
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    (checked, checked)
}

#[derive(Clone)]
struct JobSpec {
    job_id: usize,
    tag: String,
    ct_a: Vec<u8>,
    cribs_a: Vec<(usize, u8)>,
    w1: usize,
    w2: usize,
    inv1: bool,
    inv2: bool,
    layer: Layer,
    alpha_name: &'static str,
    mode: u8,
    p: usize,
}

#[derive(Clone)]
struct JobOut {
    job_id: usize,
    tag: String,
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

fn str_to_az(s: &str) -> Vec<u8> {
    s.bytes()
        .filter(|b| *b >= b'A' && *b <= b'Z')
        .map(|b| b - b'A')
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut jobs_tsv = String::new();
    let mut std_str = String::new();
    let mut kry_str = String::new();
    let mut crib_str = String::new();
    let mut out_path = String::new();
    let mut threads: usize = 4;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--jobs" => { i += 1; jobs_tsv = args[i].clone(); }
            "--std-alpha" => { i += 1; std_str = args[i].clone(); }
            "--kry-alpha" => { i += 1; kry_str = args[i].clone(); }
            "--crib-pt" => { i += 1; crib_str = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().clamp(1, 4); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let alphas = [
        AlphabetData::new("STD", &std_str),
        AlphabetData::new("KRYPTOS", &kry_str),
    ];

    let t_ora = Instant::now();
    let (ora_pass, ora_tot) = run_nonconsecutive_brute_oracle(&alphas);
    let ora_sec = t_ora.elapsed().as_secs_f64();

    let crib_bytes = str_to_az(&crib_str);
    assert_eq!(crib_bytes.len(), 24);
    let crib_positions = [
        21usize, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
        63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    ];

    // TSV format: `tag \t ct97 \t w1 \t w2 \t inv1(0/1) \t inv2(0/1) \t layer \t alpha(0/1) \t mode(0/1) \t p`
    let f = File::open(&jobs_tsv).expect("open jobs");
    let mut jobs = Vec::new();
    for (jid, line) in BufReader::new(f).lines().enumerate() {
        let line = line.unwrap();
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        let tag = parts[0].to_string();
        let ct_raw = str_to_az(parts[1]);
        assert_eq!(ct_raw.len(), N_K4);
        let w1: usize = parts[2].parse().unwrap();
        let w2: usize = parts[3].parse().unwrap();
        let inv1 = parts[4] == "1";
        let inv2 = parts[5] == "1";
        let layer = Layer::from_str(parts[6]);
        let alpha_i: usize = parts[7].parse().unwrap();
        let mode: u8 = parts[8].parse().unwrap();
        let p: usize = parts[9].parse().unwrap();

        let ct_a: Vec<u8> = ct_raw.iter().map(|&c| alphas[alpha_i].to_idx[c as usize]).collect();
        let cribs_a: Vec<(usize, u8)> = crib_positions
            .iter()
            .zip(crib_bytes.iter())
            .map(|(&pos, &ch)| (pos, alphas[alpha_i].to_idx[ch as usize]))
            .collect();

        jobs.push(JobSpec {
            job_id: jid,
            tag,
            ct_a,
            cribs_a,
            w1,
            w2,
            inv1,
            inv2,
            layer,
            alpha_name: alphas[alpha_i].name,
            mode,
            p,
        });
    }

    let pats9 = Arc::new(gen_length_patterns(9, N_K4 % 9));
    let offs9 = Arc::new(gen_reachable_offsets(N_K4, 9));
    let pats10 = Arc::new(gen_length_patterns(10, N_K4 % 10));
    let offs10 = Arc::new(gen_reachable_offsets(N_K4, 10));

    let jobs_arc = Arc::new(jobs);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let out_vec: Arc<Mutex<Vec<JobOut>>> = Arc::new(Mutex::new(Vec::with_capacity(jobs_arc.len())));

    let t0 = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..threads {
        let jobs_c = Arc::clone(&jobs_arc);
        let next_c = Arc::clone(&next_idx);
        let out_c = Arc::clone(&out_vec);
        let p9 = Arc::clone(&pats9);
        let o9 = Arc::clone(&offs9);
        let p10 = Arc::clone(&pats10);
        let o10 = Arc::clone(&offs10);

        handles.push(thread::spawn(move || {
            let mut local = Vec::new();
            loop {
                let idx = next_c.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs_c.len() {
                    break;
                }
                let j = &jobs_c[idx];
                let w_max = j.w1.max(j.w2);
                let (lp, lo) = if w_max == 9 {
                    (&p9[..], &o9[..])
                } else if w_max == 10 {
                    (&p10[..], &o10[..])
                } else {
                    panic!("unsupported w_max {}", w_max);
                };
                let ts = Instant::now();
                let dl = Some(ts + Duration::from_secs(PER_SETTING_TIMEOUT_SECS));
                let (st, oc, nds, wit) = solve_double_exists(
                    N_K4,
                    &j.ct_a,
                    &j.cribs_a,
                    j.w1,
                    j.w2,
                    j.inv1,
                    j.inv2,
                    j.layer,
                    j.p,
                    j.mode,
                    lp,
                    lo,
                    dl,
                );
                local.push(JobOut {
                    job_id: j.job_id,
                    tag: j.tag.clone(),
                    w1: j.w1,
                    w2: j.w2,
                    dir: dir_name(j.inv1, j.inv2),
                    layer: j.layer.name(),
                    alpha: j.alpha_name,
                    mode: if j.mode == 0 { "Vig" } else { "Beau" },
                    p: j.p,
                    status: st,
                    outer_checked: oc,
                    nodes: nds,
                    elapsed_ms: ts.elapsed().as_millis(),
                    witness: wit,
                });
            }
            out_c.lock().unwrap().extend(local);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    let total_sec = t0.elapsed().as_secs_f64();
    let mut results = out_vec.lock().unwrap();
    results.sort_by_key(|r| r.job_id);

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"oracle_n29_3_5\": {{\"passed\": {}, \"total\": {}, \"elapsed_sec\": {:.4}}},\n", ora_pass, ora_tot, ora_sec));
    json.push_str(&format!("  \"total_jobs\": {},\n", results.len()));
    json.push_str(&format!("  \"total_elapsed_sec\": {:.4},\n", total_sec));
    json.push_str("  \"jobs\": [\n");
    for (idx, r) in results.iter().enumerate() {
        if idx > 0 {
            json.push_str(",\n");
        }
        let wit_str = match &r.witness {
            None => "null".to_string(),
            Some(w) => format!(
                "{{\"pi1\":{:?},\"pi2\":{:?},\"key\":{:?}}}",
                w.pi1, w.pi2, w.key
            ),
        };
        json.push_str(&format!(
            "    {{\"job_id\":{},\"tag\":\"{}\",\"w1\":{},\"w2\":{},\"dir\":\"{}\",\"layer\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"p\":{},\"status\":\"{}\",\"outer_checked\":{},\"nodes\":{},\"elapsed_ms\":{},\"witness\":{}}}",
            r.job_id,
            r.tag,
            r.w1,
            r.w2,
            r.dir,
            r.layer,
            r.alpha,
            r.mode,
            r.p,
            r.status,
            r.outer_checked,
            r.nodes,
            r.elapsed_ms,
            wit_str
        ));
    }
    json.push_str("\n  ]\n}\n");

    if !out_path.is_empty() {
        let mut out_f = File::create(&out_path).expect("create out");
        out_f.write_all(json.as_bytes()).expect("write out");
    } else {
        print!("{}", json);
    }
}
