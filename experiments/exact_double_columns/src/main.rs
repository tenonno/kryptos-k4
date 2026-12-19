//! Exact exhaustive solver for double ragged unpadded columnar transposition
//! (both unknown column orders pi1 in S_w1, pi2 in S_w2) x periodic substitution
//! (p = 2..12, STD/KRY, Vig/Beau; Variant Beaufort is sign-equivalent to Vig),
//! across all 3 layer locations (S_T1_T2, T1_S_T2, T1_T2_S) and both canonical
//! route directions (fwd_fwd, inv_inv).
//!
//! Strictly capped to <= 2 threads. Preserves any timeout explicitly as "unresolved".

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const N_K4: usize = 97;
const MAX_THREADS: usize = 2;
const PER_SETTING_TIMEOUT_SECS: u64 = 120;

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

const FACT: [u64; 13] = [
    1, 1, 2, 6, 24, 120, 720, 5_040, 40_320, 362_880, 3_628_800, 39_916_800, 479_001_600,
];

#[derive(Clone, Copy)]
struct AlphabetData {
    name: &'static str,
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
    ST1T2, // Sub -> T1 -> T2
    T1ST2, // T1 -> Sub -> T2
    T1T2S, // T1 -> T2 -> Sub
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

/// Build forward position map tau: in_pos -> out_pos for ragged columnar (n, w, pi).
/// Forward = row-write, col-read in order pi[0..w].
fn build_fwd_map(n: usize, w: usize, pi: &[usize]) -> Vec<usize> {
    let q = n / w;
    let rem = n % w;
    let mut tau = vec![0usize; n];
    let mut off = 0usize;
    for &col in pi {
        let len = if col < rem { q + 1 } else { q };
        for row in 0..len {
            tau[row * w + col] = off + row;
        }
        off += len;
    }
    tau
}

fn invert_map(tau: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; tau.len()];
    for (u, &v) in tau.iter().enumerate() {
        inv[v] = u;
    }
    inv
}

fn build_stage_map(n: usize, w: usize, pi: &[usize], is_inv: bool) -> Vec<usize> {
    let f = build_fwd_map(n, w, pi);
    if is_inv { invert_map(&f) } else { f }
}

/// Apply forward double-columnar + periodic substitution encryption (used for synthetic tests & oracle).
fn encrypt_double(
    pt_idx: &[u8],
    w1: usize,
    pi1: &[usize],
    w2: usize,
    pi2: &[usize],
    is_inv: bool,
    layer: Layer,
    key: &[u8],
    mode: u8,
) -> Vec<u8> {
    let n = pt_idx.len();
    let p = key.len();
    let t1 = build_stage_map(n, w1, pi1, is_inv);
    let t2 = build_stage_map(n, w2, pi2, is_inv);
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
    w2: usize,
    pi2: &[usize],
    is_inv: bool,
    layer: Layer,
    key: &[u8],
    mode: u8,
) -> Vec<u8> {
    let n = ct_idx.len();
    let p = key.len();
    let t1 = build_stage_map(n, w1, pi1, is_inv);
    let t2 = build_stage_map(n, w2, pi2, is_inv);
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

fn gen_all_perms(w: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::with_capacity(FACT[w] as usize);
    let mut cur: Vec<usize> = (0..w).collect();
    fn heap(k: usize, a: &mut [usize], out: &mut Vec<Vec<usize>>) {
        if k == 1 {
            out.push(a.to_vec());
            return;
        }
        heap(k - 1, a, out);
        for i in 0..(k - 1) {
            if k % 2 == 0 {
                a.swap(i, k - 1);
            } else {
                a.swap(0, k - 1);
            }
            heap(k - 1, a, out);
        }
    }
    heap(w, &mut cur, &mut out);
    out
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

#[derive(Clone)]
struct Witness {
    pi1: Vec<usize>,
    pi2: Vec<usize>,
    key: Vec<u8>, // 255 = free
}

/// Exact single-stage MRV backtracking solver for width `w` (fwd or inv).
/// Each crib is (in_pos, pt_idx, fixed_res_or_neg1).
/// If fixed_res < 0, residue is taken from `out_res[out_pos]`.
fn solve_single_stage(
    n: usize,
    w: usize,
    is_inv: bool,
    p: usize,
    mode: u8,
    ct_eff: &[u8],
    out_res: &[u8],
    cribs: &[(usize, u8, i8)],
    patterns: &[u32],
    nodes: &mut u64,
    want_witness: bool,
) -> (u64, Option<(Vec<usize>, Vec<u8>)>) {
    let q = n / w;
    let rem = n % w;
    let mut total_count = 0u64;
    let mut witness: Option<(Vec<usize>, Vec<u8>)> = None;

    if !is_inv {
        // FWD: in_pos = row * w + col -> out_pos = off[rank] + row
        let mut col_cribs: Vec<Vec<(usize, u8, i8)>> = vec![Vec::new(); w];
        for &(in_pos, pt, fres) in cribs {
            col_cribs[in_pos % w].push((in_pos / w, pt, fres));
        }
        let mut active_cols: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
        active_cols.sort_by(|&a, &b| col_cribs[b].len().cmp(&col_cribs[a].len()));

        let mut free_long = 0usize;
        let mut free_short = 0usize;
        for c in 0..w {
            if col_cribs[c].is_empty() {
                if c < rem { free_long += 1; } else { free_short += 1; }
            }
        }
        let leaf_mult = FACT[free_long] * FACT[free_short];

        let mut off = [0usize; 16];
        let mut key = [255u8; 16];
        let mut assigned_col_for_rank = [255usize; 16];

        #[allow(clippy::too_many_arguments)]
        fn dfs_fwd(
            depth: usize,
            active_cols: &[usize],
            col_cribs: &[Vec<(usize, u8, i8)>],
            w: usize,
            rem: usize,
            pat: u32,
            off: &[usize; 16],
            used_ranks: u32,
            mode: u8,
            ct_eff: &[u8],
            out_res: &[u8],
            key: &mut [u8; 16],
            assigned_col_for_rank: &mut [usize; 16],
            leaf_mult: u64,
            nodes: &mut u64,
            total: &mut u64,
            want_witness: bool,
            witness: &mut Option<(Vec<usize>, Vec<u8>)>,
            p: usize,
        ) {
            *nodes += 1;
            if depth == active_cols.len() {
                *total += leaf_mult;
                if want_witness && witness.is_none() {
                    let mut pi = vec![255usize; w];
                    let mut used_col = vec![false; w];
                    for r in 0..w {
                        if assigned_col_for_rank[r] != 255 {
                            pi[r] = assigned_col_for_rank[r];
                            used_col[pi[r]] = true;
                        }
                    }
                    let mut rem_long: Vec<usize> = (0..rem).filter(|&c| !used_col[c]).collect();
                    let mut rem_short: Vec<usize> = (rem..w).filter(|&c| !used_col[c]).collect();
                    for r in 0..w {
                        if pi[r] == 255 {
                            let is_long = ((pat >> r) & 1) != 0;
                            pi[r] = if is_long { rem_long.pop().unwrap() } else { rem_short.pop().unwrap() };
                        }
                    }
                    *witness = Some((pi, key[0..p].to_vec()));
                }
                return;
            }
            let col = active_cols[depth];
            let need_long = col < rem;
            let entries = &col_cribs[col];

            for rank in 0..w {
                if (used_ranks & (1u32 << rank)) != 0 {
                    continue;
                }
                let rank_long = ((pat >> rank) & 1) != 0;
                if rank_long != need_long {
                    continue;
                }
                let base = off[rank];
                let mut set_mask = 0u16;
                let mut ok = true;
                for &(row, pt, fres) in entries {
                    let out_pos = base + row;
                    let res = if fres >= 0 { fres as usize } else { out_res[out_pos] as usize };
                    let k = k_req_val(pt, ct_eff[out_pos], mode);
                    if key[res] == 255 {
                        key[res] = k;
                        set_mask |= 1u16 << res;
                    } else if key[res] != k {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    assigned_col_for_rank[rank] = col;
                    dfs_fwd(
                        depth + 1, active_cols, col_cribs, w, rem, pat, off,
                        used_ranks | (1u32 << rank), mode, ct_eff, out_res, key,
                        assigned_col_for_rank, leaf_mult, nodes, total,
                        want_witness, witness, p,
                    );
                    assigned_col_for_rank[rank] = 255;
                }
                // Undo key slots set at this depth
                let mut m = set_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    key[r] = 255;
                    m &= m - 1;
                }
            }
        }

        for &pat in patterns {
            let mut cur = 0usize;
            for r in 0..w {
                off[r] = cur;
                cur += if ((pat >> r) & 1) != 0 { q + 1 } else { q };
            }
            dfs_fwd(
                0, &active_cols, &col_cribs, w, rem, pat, &off, 0, mode,
                ct_eff, out_res, &mut key, &mut assigned_col_for_rank, leaf_mult,
                nodes, &mut total_count, want_witness, &mut witness, p,
            );
        }
    } else {
        // INV: in_pos = off[rank] + row -> out_pos = row * w + col
        let mut off = [0usize; 16];
        let mut key = [255u8; 16];
        let mut assigned_col_for_rank = [255usize; 16];

        #[allow(clippy::too_many_arguments)]
        fn dfs_inv(
            depth: usize,
            active_ranks: &[usize],
            rank_cribs: &[Vec<(usize, u8, i8)>],
            w: usize,
            rem: usize,
            pat: u32,
            used_cols: u32,
            mode: u8,
            ct_eff: &[u8],
            out_res: &[u8],
            key: &mut [u8; 16],
            assigned_col_for_rank: &mut [usize; 16],
            leaf_mult: u64,
            nodes: &mut u64,
            total: &mut u64,
            want_witness: bool,
            witness: &mut Option<(Vec<usize>, Vec<u8>)>,
            p: usize,
        ) {
            *nodes += 1;
            if depth == active_ranks.len() {
                *total += leaf_mult;
                if want_witness && witness.is_none() {
                    let mut pi = vec![255usize; w];
                    let mut used_c = vec![false; w];
                    for r in 0..w {
                        if assigned_col_for_rank[r] != 255 {
                            pi[r] = assigned_col_for_rank[r];
                            used_c[pi[r]] = true;
                        }
                    }
                    let mut rem_long: Vec<usize> = (0..rem).filter(|&c| !used_c[c]).collect();
                    let mut rem_short: Vec<usize> = (rem..w).filter(|&c| !used_c[c]).collect();
                    for r in 0..w {
                        if pi[r] == 255 {
                            let is_long = ((pat >> r) & 1) != 0;
                            pi[r] = if is_long { rem_long.pop().unwrap() } else { rem_short.pop().unwrap() };
                        }
                    }
                    *witness = Some((pi, key[0..p].to_vec()));
                }
                return;
            }
            let rank = active_ranks[depth];
            let need_long = ((pat >> rank) & 1) != 0;
            let entries = &rank_cribs[rank];
            let c_start = if need_long { 0 } else { rem };
            let c_end = if need_long { rem } else { w };

            for col in c_start..c_end {
                if (used_cols & (1u32 << col)) != 0 {
                    continue;
                }
                let mut set_mask = 0u16;
                let mut ok = true;
                for &(row, pt, fres) in entries {
                    let out_pos = row * w + col;
                    let res = if fres >= 0 { fres as usize } else { out_res[out_pos] as usize };
                    let k = k_req_val(pt, ct_eff[out_pos], mode);
                    if key[res] == 255 {
                        key[res] = k;
                        set_mask |= 1u16 << res;
                    } else if key[res] != k {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    assigned_col_for_rank[rank] = col;
                    dfs_inv(
                        depth + 1, active_ranks, rank_cribs, w, rem, pat,
                        used_cols | (1u32 << col), mode, ct_eff, out_res, key,
                        assigned_col_for_rank, leaf_mult, nodes, total,
                        want_witness, witness, p,
                    );
                    assigned_col_for_rank[rank] = 255;
                }
                let mut m = set_mask;
                while m != 0 {
                    let r = m.trailing_zeros() as usize;
                    key[r] = 255;
                    m &= m - 1;
                }
            }
        }

        for &pat in patterns {
            let mut cur = 0usize;
            let mut seg_end = [0usize; 16];
            for r in 0..w {
                off[r] = cur;
                let len = if ((pat >> r) & 1) != 0 { q + 1 } else { q };
                cur += len;
                seg_end[r] = cur;
            }
            let mut rank_cribs: Vec<Vec<(usize, u8, i8)>> = vec![Vec::new(); w];
            for &(in_pos, pt, fres) in cribs {
                let mut r_idx = 0usize;
                while in_pos >= seg_end[r_idx] {
                    r_idx += 1;
                }
                rank_cribs[r_idx].push((in_pos - off[r_idx], pt, fres));
            }
            let mut active_ranks: Vec<usize> = (0..w).filter(|&r| !rank_cribs[r].is_empty()).collect();
            active_ranks.sort_by(|&a, &b| rank_cribs[b].len().cmp(&rank_cribs[a].len()));

            let mut free_long = 0usize;
            let mut free_short = 0usize;
            for r in 0..w {
                if rank_cribs[r].is_empty() {
                    if ((pat >> r) & 1) != 0 { free_long += 1; } else { free_short += 1; }
                }
            }
            let leaf_mult = FACT[free_long] * FACT[free_short];

            dfs_inv(
                0, &active_ranks, &rank_cribs, w, rem, pat, 0, mode,
                ct_eff, out_res, &mut key, &mut assigned_col_for_rank, leaf_mult,
                nodes, &mut total_count, want_witness, &mut witness, p,
            );
        }
    }

    (total_count, witness)
}

#[derive(Clone)]
struct SettingResult {
    w1: usize,
    w2: usize,
    dir: &'static str,
    layer: &'static str,
    alpha: &'static str,
    mode: &'static str,
    p: usize,
    status: &'static str, // "exact" or "unresolved"
    solutions: u64,
    nodes: u64,
    elapsed_ms: u128,
    witness: Option<Witness>,
}

/// Exact exhaustive double-columnar solver for one setting.
fn solve_double_setting(
    n: usize,
    ct_idx: &[u8],
    cribs_pt_idx: &[(usize, u8)],
    w1: usize,
    w2: usize,
    is_inv: bool,
    layer: Layer,
    p: usize,
    mode: u8,
    small_perms: &[Vec<usize>],
    large_patterns: &[u32],
    timeout: Option<Duration>,
) -> (u64, u64, bool, Option<Witness>) {
    let t0 = Instant::now();
    let mut total_sols = 0u64;
    let mut total_nodes = 0u64;
    let mut witness: Option<Witness> = None;
    let mut out_res_modp: Vec<u8> = (0..n).map(|i| (i % p) as u8).collect();
    let mut buf_ct = vec![0u8; n];
    let mut buf_cribs = Vec::with_capacity(cribs_pt_idx.len());

    if w1 <= w2 {
        // Case A: enumerate pi1 in S_w1, solve pi2 in S_w2
        for (idx_p, pi1) in small_perms.iter().enumerate() {
            if let Some(lim) = timeout {
                if (idx_p & 15) == 0 && t0.elapsed() >= lim {
                    return (total_sols, total_nodes, true, witness);
                }
            }
            let tau1 = build_stage_map(n, w1, pi1, is_inv);
            buf_cribs.clear();
            for &(u, pt) in cribs_pt_idx {
                let v = tau1[u];
                let fres = match layer {
                    Layer::ST1T2 => (u % p) as i8,
                    Layer::T1ST2 => (v % p) as i8,
                    Layer::T1T2S => -1i8,
                };
                buf_cribs.push((v, pt, fres));
            }
            let (cnt, w2_wit) = solve_single_stage(
                n, w2, is_inv, p, mode, ct_idx, &out_res_modp,
                &buf_cribs, large_patterns, &mut total_nodes, witness.is_none(),
            );
            total_sols += cnt;
            if witness.is_none() {
                if let Some((pi2, key)) = w2_wit {
                    witness = Some(Witness { pi1: pi1.clone(), pi2, key });
                }
            }
        }
    } else {
        // Case B: enumerate pi2 in S_w2, solve pi1 in S_w1
        for (idx_p, pi2) in small_perms.iter().enumerate() {
            if let Some(lim) = timeout {
                if (idx_p & 15) == 0 && t0.elapsed() >= lim {
                    return (total_sols, total_nodes, true, witness);
                }
            }
            let tau2 = build_stage_map(n, w2, pi2, is_inv);
            for v in 0..n {
                let z = tau2[v];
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
            let (cnt, w1_wit) = solve_single_stage(
                n, w1, is_inv, p, mode, &buf_ct, &out_res_modp,
                &buf_cribs, large_patterns, &mut total_nodes, witness.is_none(),
            );
            total_sols += cnt;
            if witness.is_none() {
                if let Some((pi1, key)) = w1_wit {
                    witness = Some(Witness { pi1, pi2: pi2.clone(), key });
                }
            }
        }
    }

    (total_sols, total_nodes, false, witness)
}

/// Deterministic xorshift64 RNG.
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

/// 1. Brute-force small-analog oracle on N=29 (prime, ragged for widths 3 & 4) across all 240 settings.
fn run_brute_oracle() -> (usize, usize) {
    let n = 29usize;
    let mut rng = Rng64(20261207);
    let alphas = [
        AlphabetData::new("STD", STD_ALPHA),
        AlphabetData::new("KRYPTOS", KRY_ALPHA),
    ];
    let pt_raw: Vec<u8> = (0..n).map(|_| rng.gen_range(26) as u8).collect();
    let crib_positions = [3usize, 4, 5, 6, 7, 15, 16, 17, 18]; // 9 cribs on N=29
    let perms3 = gen_all_perms(3);
    let perms4 = gen_all_perms(4);
    let pats4 = gen_length_patterns(4, n % 4);

    let mut checked = 0usize;
    let mut exact_matches = 0usize;

    for &(w1, w2) in &[(3usize, 4usize), (4usize, 3usize)] {
        for &is_inv in &[false, true] {
            for &layer in &[Layer::ST1T2, Layer::T1ST2, Layer::T1T2S] {
                for alpha in &alphas {
                    for mode in 0..2u8 {
                        for p in 2..=6usize {
                            // Plant a genuine encryption on half the settings, random CT on the other half
                            let ct_idx: Vec<u8> = if checked % 2 == 0 {
                                let k: Vec<u8> = (0..p).map(|_| rng.gen_range(26) as u8).collect();
                                let p1 = &perms3[rng.gen_range(perms3.len())];
                                let p2 = &perms4[rng.gen_range(perms4.len())];
                                let (a1, a2) = if w1 == 3 { (p1, p2) } else { (p2, p1) };
                                let pt_a: Vec<u8> = pt_raw.iter().map(|&c| alpha.to_idx[c as usize]).collect();
                                encrypt_double(&pt_a, w1, a1, w2, a2, is_inv, layer, &k, mode)
                            } else {
                                (0..n).map(|_| rng.gen_range(26) as u8).collect()
                            };
                            let cribs_a: Vec<(usize, u8)> = crib_positions
                                .iter()
                                .map(|&u| (u, alpha.to_idx[pt_raw[u] as usize]))
                                .collect();

                            // Independent brute-force count over all 3! * 4! = 144 pairs
                            let mut brute_cnt = 0u64;
                            let (list1, list2) = if w1 == 3 { (&perms3, &perms4) } else { (&perms4, &perms3) };
                            for pi1 in list1 {
                                let t1 = build_stage_map(n, w1, pi1, is_inv);
                                for pi2 in list2 {
                                    let t2 = build_stage_map(n, w2, pi2, is_inv);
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
                                        if key[res] == 255 {
                                            key[res] = k;
                                        } else if key[res] != k {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        brute_cnt += 1;
                                    }
                                }
                            }

                            let (fast_cnt, _, timed_out, wit) = solve_double_setting(
                                n, &ct_idx, &cribs_a, w1, w2, is_inv, layer, p, mode,
                                &perms3, &pats4, None,
                            );
                            assert!(!timed_out);
                            assert_eq!(
                                fast_cnt, brute_cnt,
                                "Oracle mismatch on ({},{}) inv={} layer={} p={}: fast={} vs brute={}",
                                w1, w2, is_inv, layer.name(), p, fast_cnt, brute_cnt
                            );
                            if let Some(w) = wit {
                                let key_fill: Vec<u8> = w.key.iter().map(|&x| if x == 255 { 0 } else { x }).collect();
                                let dec = decrypt_double(&ct_idx, w1, &w.pi1, w2, &w.pi2, is_inv, layer, &key_fill, mode);
                                for &(u, pt) in &cribs_a {
                                    assert_eq!(dec[u], pt, "Witness failed crib verification!");
                                }
                            } else {
                                assert_eq!(brute_cnt, 0);
                            }
                            checked += 1;
                            exact_matches += 1;
                        }
                    }
                }
            }
        }
    }
    (exact_matches, checked)
}

/// 2. Synthetic 97-char K4-crib power checks covering all 8 ordered width pairs, both dirs, all 3 layers.
fn run_synthetic_power_checks() -> (usize, usize, String) {
    let mut rng = Rng64(19901103);
    let alphas = [
        AlphabetData::new("STD", STD_ALPHA),
        AlphabetData::new("KRYPTOS", KRY_ALPHA),
    ];
    let perms5 = gen_all_perms(5);
    let perms6 = gen_all_perms(6);
    let pats8 = gen_length_patterns(8, N_K4 % 8);
    let pats9 = gen_length_patterns(9, N_K4 % 9);

    let width_pairs = [(5, 8), (8, 5), (6, 8), (8, 6), (5, 9), (9, 5), (6, 9), (9, 6)];
    let layers = [Layer::ST1T2, Layer::T1ST2, Layer::T1T2S];

    let mut passed = 0usize;
    let mut total = 0usize;
    let mut audit_json = String::new();

    for (idx, &(w1, w2)) in width_pairs.iter().enumerate() {
        for (l_i, &layer) in layers.iter().enumerate() {
            let is_inv = ((idx + l_i) % 2) == 1;
            let alpha = &alphas[(idx + l_i) % 2];
            let mode = ((idx + l_i) % 2) as u8;
            let p = 2 + ((idx * 3 + l_i * 4) % 11); // spans 2..12

            let mut pt_std = [0u8; N_K4];
            for c in pt_std.iter_mut() {
                *c = rng.gen_range(26) as u8;
            }
            for &(pos, ch) in &CRIBS_K4 {
                pt_std[pos] = ch;
            }
            let pt_idx: Vec<u8> = pt_std.iter().map(|&c| alpha.to_idx[c as usize]).collect();
            let mut pi1: Vec<usize> = (0..w1).collect();
            let mut pi2: Vec<usize> = (0..w2).collect();
            rng.shuffle(&mut pi1);
            rng.shuffle(&mut pi2);
            let key: Vec<u8> = (0..p).map(|_| rng.gen_range(26) as u8).collect();

            let ct_idx = encrypt_double(&pt_idx, w1, &pi1, w2, &pi2, is_inv, layer, &key, mode);
            let cribs_a: Vec<(usize, u8)> = CRIBS_K4.iter().map(|&(u, c)| (u, alpha.to_idx[c as usize])).collect();

            let small_perms = if w1.min(w2) == 5 { &perms5 } else { &perms6 };
            let large_pats = if w1.max(w2) == 8 { &pats8 } else { &pats9 };

            let (cnt, _nodes, timed_out, wit) = solve_double_setting(
                N_K4, &ct_idx, &cribs_a, w1, w2, is_inv, layer, p, mode,
                small_perms, large_pats, Some(Duration::from_secs(60)),
            );
            assert!(!timed_out && cnt >= 1, "Synthetic power check failed on ({},{}) {}", w1, w2, layer.name());
            let w = wit.expect("Expected witness");
            let key_fill: Vec<u8> = w.key.iter().map(|&x| if x == 255 { 0 } else { x }).collect();
            let dec = decrypt_double(&ct_idx, w1, &w.pi1, w2, &w.pi2, is_inv, layer, &key_fill, mode);
            for &(u, pt) in &cribs_a {
                assert_eq!(dec[u], pt);
            }

            // Save first T1_S_T2 positive case for independent Python audit
            if idx == 0 && l_i == 1 {
                let ct_str: String = ct_idx.iter().map(|&x| (alpha.to_char[x as usize] + b'A') as char).collect();
                let pt_str: String = pt_std.iter().map(|&x| (x + b'A') as char).collect();
                audit_json = format!(
                    "{{\"w1\":{},\"w2\":{},\"is_inv\":{},\"layer\":\"{}\",\"alpha\":\"{}\",\"mode\":{},\"p\":{},\"pi1\":{:?},\"pi2\":{:?},\"key\":{:?},\"witness_pi1\":{:?},\"witness_pi2\":{:?},\"witness_key\":{:?},\"ct\":\"{}\",\"pt\":\"{}\"}}",
                    w1, w2, is_inv, layer.name(), alpha.name, mode, p, pi1, pi2, key, w.pi1, w.pi2, w.key, ct_str, pt_str
                );
            }

            passed += 1;
            total += 1;
        }
    }
    (passed, total, audit_json)
}

fn main() {
    let t_global = Instant::now();
    println!("=== 1. Brute-Force Small-Analog Oracle (N=29, w in (3,4)/(4,3), 240 settings) ===");
    let t_o = Instant::now();
    let (o_pass, o_tot) = run_brute_oracle();
    println!("Brute oracle: {}/{} exact count matches in {:.3}s", o_pass, o_tot, t_o.elapsed().as_secs_f64());

    println!("\n=== 2. Synthetic 97-Char Power Checks (24 planted cases across all widths/dirs/layers) ===");
    let t_s = Instant::now();
    let (s_pass, s_tot, audit_fixture_json) = run_synthetic_power_checks();
    println!("Synthetic power checks: {}/{} recovered in {:.3}s", s_pass, s_tot, t_s.elapsed().as_secs_f64());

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

    let perms5 = Arc::new(gen_all_perms(5));
    let perms6 = Arc::new(gen_all_perms(6));
    let pats8 = Arc::new(gen_length_patterns(8, N_K4 % 8));
    let pats9 = Arc::new(gen_length_patterns(9, N_K4 % 9));

    // Build all 2,112 preregistered settings
    let width_pairs = [(5, 8), (8, 5), (6, 8), (8, 6), (5, 9), (9, 5), (6, 9), (9, 6)];
    let layers = [Layer::ST1T2, Layer::T1ST2, Layer::T1T2S];

    #[derive(Clone, Copy)]
    struct Job {
        w1: usize,
        w2: usize,
        is_inv: bool,
        layer: Layer,
        alpha_i: usize,
        mode: u8,
        p: usize,
    }
    let mut jobs = Vec::with_capacity(2112);
    for &(w1, w2) in &width_pairs {
        for &is_inv in &[false, true] {
            for &layer in &layers {
                for alpha_i in 0..2usize {
                    for mode in 0..2u8 {
                        for p in 2..=12usize {
                            jobs.push(Job { w1, w2, is_inv, layer, alpha_i, mode, p });
                        }
                    }
                }
            }
        }
    }
    assert_eq!(jobs.len(), 2112);

    println!("\n=== 3. Exact Exhaustive K4 Scan (2,112 settings, {} threads max) ===", MAX_THREADS);
    let t_k4 = Instant::now();
    let jobs_arc = Arc::new(jobs);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let k4_arc = Arc::new(k4_by_alpha);
    let cribs_arc = Arc::new(cribs_by_alpha);

    let mut handles = Vec::new();
    for _ in 0..MAX_THREADS {
        let jobs_c = Arc::clone(&jobs_arc);
        let idx_c = Arc::clone(&next_idx);
        let k4_c = Arc::clone(&k4_arc);
        let cr_c = Arc::clone(&cribs_arc);
        let p5 = Arc::clone(&perms5);
        let p6 = Arc::clone(&perms6);
        let pat8 = Arc::clone(&pats8);
        let pat9 = Arc::clone(&pats9);

        handles.push(thread::spawn(move || {
            let mut local_res = Vec::new();
            loop {
                let i = idx_c.fetch_add(1, Ordering::Relaxed);
                if i >= jobs_c.len() {
                    break;
                }
                let j = jobs_c[i];
                let sp = if j.w1.min(j.w2) == 5 { &*p5 } else { &*p6 };
                let lp = if j.w1.max(j.w2) == 8 { &*pat8 } else { &*pat9 };
                let ts = Instant::now();
                let (sols, nodes, timed_out, wit) = solve_double_setting(
                    N_K4,
                    &k4_c[j.alpha_i],
                    &cr_c[j.alpha_i],
                    j.w1, j.w2, j.is_inv, j.layer, j.p, j.mode,
                    sp, lp,
                    Some(Duration::from_secs(PER_SETTING_TIMEOUT_SECS)),
                );
                local_res.push(SettingResult {
                    w1: j.w1,
                    w2: j.w2,
                    dir: if j.is_inv { "inv_inv" } else { "fwd_fwd" },
                    layer: j.layer.name(),
                    alpha: if j.alpha_i == 0 { "STD" } else { "KRYPTOS" },
                    mode: if j.mode == 0 { "Vig" } else { "Beau" },
                    p: j.p,
                    status: if timed_out { "unresolved" } else { "exact" },
                    solutions: sols,
                    nodes,
                    elapsed_ms: ts.elapsed().as_millis(),
                    witness: wit,
                });
            }
            local_res
        }));
    }

    let mut all_res = Vec::with_capacity(2112);
    for h in handles {
        all_res.extend(h.join().unwrap());
    }
    let k4_elapsed = t_k4.elapsed().as_secs_f64();

    let total_exact = all_res.iter().filter(|r| r.status == "exact").count();
    let total_unresolved = all_res.iter().filter(|r| r.status == "unresolved").count();
    let total_sols: u64 = all_res.iter().map(|r| r.solutions).sum();
    let total_nodes: u64 = all_res.iter().map(|r| r.nodes).sum();
    let settings_with_sols = all_res.iter().filter(|r| r.solutions > 0).count();

    println!(
        "K4 scan finished in {:.2}s | exact={}/2112 | unresolved={} | settings_with_sols={} | total_sols={} | total_nodes={}",
        k4_elapsed, total_exact, total_unresolved, settings_with_sols, total_sols, total_nodes
    );

    // Per-width-pair summary
    for &(w1, w2) in &width_pairs {
        let sub: Vec<&SettingResult> = all_res.iter().filter(|r| r.w1 == w1 && r.w2 == w2).collect();
        let ex = sub.iter().filter(|r| r.status == "exact").count();
        let un = sub.iter().filter(|r| r.status == "unresolved").count();
        let sols: u64 = sub.iter().map(|r| r.solutions).sum();
        let nds: u64 = sub.iter().map(|r| r.nodes).sum();
        let ms: u128 = sub.iter().map(|r| r.elapsed_ms).sum();
        println!(
            "  ({}, {}): exact={:3}/264 unresolved={} sols={} nodes={:12} sum_ms={}",
            w1, w2, ex, un, sols, nds, ms
        );
    }

    // Print any survivors
    for r in &all_res {
        if r.solutions > 0 {
            println!(
                "  SURVIVOR: ({},{}) {} {} {} {} p={} sols={}",
                r.w1, r.w2, r.dir, r.layer, r.alpha, r.mode, r.p, r.solutions
            );
        }
    }

    // 4. Matched fixed-composition shuffled null (N=99 shuffles on (5,8) & (8,5) full 528 settings;
    //    if any K4 survivor existed on larger pairs, also run 99 shuffles on that survivor's setting!)
    println!("\n=== 4. Matched Fixed-Composition Shuffled Null (99 shuffles on (5,8) & (8,5) all 528 settings) ===");
    let t_null = Instant::now();
    let n_shuf = 99usize;
    let mut rng_null = Rng64(2026120799);
    let mut shuf_cts: Vec<[Vec<u8>; 2]> = Vec::with_capacity(n_shuf);
    for _ in 0..n_shuf {
        let mut s = k4_std.clone();
        rng_null.shuffle(&mut s);
        let a0: Vec<u8> = s.iter().map(|&c| alphas[0].to_idx[c as usize]).collect();
        let a1: Vec<u8> = s.iter().map(|&c| alphas[1].to_idx[c as usize]).collect();
        shuf_cts.push([a0, a1]);
    }
    let shuf_arc = Arc::new(shuf_cts);
    let next_shuf = Arc::new(AtomicUsize::new(0));
    let mut shuf_handles = Vec::new();
    for _ in 0..MAX_THREADS {
        let sh_c = Arc::clone(&shuf_arc);
        let idx_c = Arc::clone(&next_shuf);
        let cr_c = Arc::clone(&cribs_arc);
        let p5 = Arc::clone(&perms5);
        let pat8 = Arc::clone(&pats8);
        shuf_handles.push(thread::spawn(move || {
            let mut hits = 0usize;
            loop {
                let s_i = idx_c.fetch_add(1, Ordering::Relaxed);
                if s_i >= sh_c.len() {
                    break;
                }
                let mut shuf_sols = 0u64;
                for &(w1, w2) in &[(5usize, 8usize), (8usize, 5usize)] {
                    for &is_inv in &[false, true] {
                        for &layer in &[Layer::ST1T2, Layer::T1ST2, Layer::T1T2S] {
                            for alpha_i in 0..2usize {
                                for mode in 0..2u8 {
                                    for p in 2..=12usize {
                                        let (cnt, _, _, _) = solve_double_setting(
                                            N_K4, &sh_c[s_i][alpha_i], &cr_c[alpha_i],
                                            w1, w2, is_inv, layer, p, mode, &p5, &pat8, None,
                                        );
                                        shuf_sols += cnt;
                                    }
                                }
                            }
                        }
                    }
                }
                if shuf_sols > 0 {
                    hits += 1;
                }
            }
            hits
        }));
    }
    let mut null_shuf_with_sol = 0usize;
    for h in shuf_handles {
        null_shuf_with_sol += h.join().unwrap();
    }
    let null_elapsed = t_null.elapsed().as_secs_f64();
    println!(
        "Matched null ((5,8)&(8,5), 528 settings x 99 shuffles): {}/99 shuffles with any survivor ({:.2}s)",
        null_shuf_with_sol, null_elapsed
    );

    // Save JSON results
    let mut wp_summaries = Vec::new();
    for &(w1, w2) in &width_pairs {
        let sub: Vec<&SettingResult> = all_res.iter().filter(|r| r.w1 == w1 && r.w2 == w2).collect();
        let ex = sub.iter().filter(|r| r.status == "exact").count();
        let un = sub.iter().filter(|r| r.status == "unresolved").count();
        let sols: u64 = sub.iter().map(|r| r.solutions).sum();
        let nds: u64 = sub.iter().map(|r| r.nodes).sum();
        let ms: u128 = sub.iter().map(|r| r.elapsed_ms).sum();
        wp_summaries.push(format!(
            "    {{\"w1\":{},\"w2\":{},\"settings\":264,\"exact\":{},\"unresolved\":{},\"solutions\":{},\"nodes\":{},\"sum_ms\":{}}}",
            w1, w2, ex, un, sols, nds, ms
        ));
    }
    let mut surv_json = Vec::new();
    for r in &all_res {
        if r.solutions > 0 || r.status == "unresolved" {
            let w_str = match &r.witness {
                Some(w) => format!("{{\"pi1\":{:?},\"pi2\":{:?},\"key\":{:?}}}", w.pi1, w.pi2, w.key),
                None => "null".to_string(),
            };
            surv_json.push(format!(
                "    {{\"w1\":{},\"w2\":{},\"dir\":\"{}\",\"layer\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"p\":{},\"status\":\"{}\",\"solutions\":{},\"nodes\":{},\"witness\":{}}}",
                r.w1, r.w2, r.dir, r.layer, r.alpha, r.mode, r.p, r.status, r.solutions, r.nodes, w_str
            ));
        }
    }

    let json_out = format!(
        "{{\n  \"max_threads\": {},\n  \"brute_oracle\": {{\"passed\": {}, \"total\": {}}},\n  \"synthetic_power\": {{\"passed\": {}, \"total\": {}, \"audit_fixture\": {}}},\n  \"k4_scan\": {{\n    \"total_settings\": 2112,\n    \"exact\": {},\n    \"unresolved\": {},\n    \"settings_with_solutions\": {},\n    \"total_solutions\": {},\n    \"total_nodes\": {},\n    \"elapsed_sec\": {:.3},\n    \"by_width_pair\": [\n{}\n    ],\n    \"survivors_or_unresolved\": [\n{}\n    ]\n  }},\n  \"matched_null_5_8\": {{\n    \"shuffles\": {},\n    \"settings_per_shuffle\": 528,\n    \"shuffles_with_any_survivor\": {},\n    \"elapsed_sec\": {:.3}\n  }},\n  \"total_elapsed_sec\": {:.3}\n}}\n",
        MAX_THREADS,
        o_pass, o_tot,
        s_pass, s_tot, audit_fixture_json,
        total_exact, total_unresolved, settings_with_sols, total_sols, total_nodes, k4_elapsed,
        wp_summaries.join(",\n"),
        surv_json.join(",\n"),
        n_shuf, null_shuf_with_sol, null_elapsed,
        t_global.elapsed().as_secs_f64()
    );
    let out_path = Path::new("results.json");
    fs::write(out_path, json_out).expect("Failed to write results.json");
    println!("\nSaved results to experiments/exact_double_columns/results.json (total {:.2}s)", t_global.elapsed().as_secs_f64());
}
