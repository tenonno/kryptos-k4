//! Exact backtracking solver for classical single ragged columnar transposition
//! (unknown column order, width w = 9..12) x periodic substitution (p = 2..12,
//! STD/KRY alphabets, Vig/Beau; Variant Beaufort is sign-equivalent to Vig),
//! covering both composition orders (Sub->Trans, Trans->Sub) and both route
//! directions (fwd: row-write/col-read, inv: col-write/row-read).
//!
//! Strictly capped to <= 2 logical threads.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_THREADS: usize = 2;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

// 24 official K4 cribs: (0-indexed pos, STD letter 0..25)
const CRIBS: [(usize, u8); 24] = [
    (21, b'E' - b'A'),
    (22, b'A' - b'A'),
    (23, b'S' - b'A'),
    (24, b'T' - b'A'),
    (25, b'N' - b'A'),
    (26, b'O' - b'A'),
    (27, b'R' - b'A'),
    (28, b'T' - b'A'),
    (29, b'H' - b'A'),
    (30, b'E' - b'A'),
    (31, b'A' - b'A'),
    (32, b'S' - b'A'),
    (33, b'T' - b'A'),
    (63, b'B' - b'A'),
    (64, b'E' - b'A'),
    (65, b'R' - b'A'),
    (66, b'L' - b'A'),
    (67, b'I' - b'A'),
    (68, b'N' - b'A'),
    (69, b'C' - b'A'),
    (70, b'L' - b'A'),
    (71, b'O' - b'A'),
    (72, b'C' - b'A'),
    (73, b'K' - b'A'),
];

const FACT: [u64; 17] = [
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
    20_922_789_888_000,
];

#[derive(Clone, Copy)]
struct AlphabetData {
    name: &'static str,
    to_char: [u8; 26], // idx -> STD 0..25
    to_idx: [u8; 26],  // STD 0..25 -> idx
}

impl AlphabetData {
    fn new(name: &'static str, alpha_str: &str) -> Self {
        let mut to_char = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for (i, b) in alpha_str.bytes().enumerate() {
            let v = b - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        Self {
            name,
            to_char,
            to_idx,
        }
    }
}

#[inline(always)]
fn k_req_val(pt_idx: u8, ct_idx: u8, mode: u8) -> u8 {
    // mode 0 = Vig: ct = (pt + k) % 26  => k = (ct - pt) % 26
    // mode 1 = Beau: ct = (k - pt) % 26 => k = (ct + pt) % 26
    if mode == 0 {
        (ct_idx + 26 - pt_idx) % 26
    } else {
        (ct_idx + pt_idx) % 26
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
fn enc_val(pt_idx: u8, k: u8, mode: u8) -> u8 {
    if mode == 0 {
        (pt_idx + k) % 26
    } else {
        (k + 26 - pt_idx) % 26
    }
}

fn compute_ioc(pt_std: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    for &c in pt_std {
        cnt[c as usize] += 1;
    }
    let num: u32 = cnt.iter().map(|&v| v * v.saturating_sub(1)).sum();
    (num as f64) / ((N * (N - 1)) as f64)
}

/// Generate all binary length patterns of length `w` with exactly `rem` ones (long cols).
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

#[derive(Clone, Debug)]
struct ExampleFit {
    pi: Vec<usize>,
    key_str: String,
    undetermined_residues: usize,
    crib_free_cols: usize,
    forced_hidden_letters: usize,
    ioc: f64,
    pt_forced_mask: String,
}

#[derive(Clone, Debug)]
struct SettingResult {
    w: usize,
    p: usize,
    alpha: &'static str,
    mode: &'static str,
    order: &'static str,
    dir: &'static str,
    exact_order_count: u64,
    crib_assignment_count: u64,
    dfs_nodes: u64,
    min_forced_hidden: usize,
    max_forced_hidden: usize,
    examples: Vec<ExampleFit>,
}

/// Reconstruct a concrete example (filling any crib-free columns deterministically in ascending order,
/// and any undetermined key residues with 0, while masking undetermined hidden plaintext as '?').
#[allow(clippy::too_many_arguments)]
fn build_example(
    ct_idx: &[u8; N],
    alpha: &AlphabetData,
    w: usize,
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    is_inv: bool,
    assigned_pi: &[Option<usize>],
    pat: u32,
    key: &[u8; 16],
) -> ExampleFit {
    let full_rows = N / w;
    let rem = N % w;

    // Collect used columns
    let mut used_col = vec![false; w];
    let mut crib_free_cols = 0usize;
    for &opt in assigned_pi {
        if let Some(c) = opt {
            used_col[c] = true;
        } else {
            crib_free_cols += 1;
        }
    }

    let mut free_long: Vec<usize> = (0..rem).filter(|&c| !used_col[c]).collect();
    let mut free_short: Vec<usize> = (rem..w).filter(|&c| !used_col[c]).collect();
    let mut pi = vec![0usize; w];
    let mut rank_fixed = vec![false; w];
    for k in 0..w {
        if let Some(c) = assigned_pi[k] {
            pi[k] = c;
            rank_fixed[k] = true;
        } else if ((pat >> k) & 1) == 1 {
            pi[k] = free_long.remove(0);
        } else {
            pi[k] = free_short.remove(0);
        }
    }

    let mut off = vec![0usize; w];
    let mut cur = 0usize;
    for k in 0..w {
        off[k] = cur;
        cur += if pi[k] < rem { full_rows + 1 } else { full_rows };
    }
    assert_eq!(cur, N);

    let mut is_crib = [false; N];
    for &(pos, _) in &CRIBS {
        is_crib[pos] = true;
    }

    let mut pt_std = [0u8; N];
    let mut pt_forced = vec![b'?'; N];
    let mut forced_hidden = 0usize;

    for k in 0..w {
        let c = pi[k];
        let clen = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..clen {
            let (i_pt, i_ct) = if !is_inv {
                (r * w + c, off[k] + r)
            } else {
                (off[k] + r, r * w + c)
            };
            let res = if sub_on_ct { i_ct % p } else { i_pt % p };
            let kv = key[res];
            let pv = dec_val(ct_idx[i_ct], if kv == 255 { 0 } else { kv }, mode);
            let ch_std = alpha.to_char[pv as usize];
            pt_std[i_pt] = ch_std;
            let pos_forced = rank_fixed[k] && kv != 255;
            if pos_forced {
                pt_forced[i_pt] = b'A' + ch_std;
                if !is_crib[i_pt] {
                    forced_hidden += 1;
                }
            }
        }
    }

    // Verify all 24 cribs match exactly!
    for &(pos, expected_std) in &CRIBS {
        assert_eq!(pt_std[pos], expected_std, "Example failed crib verification!");
    }

    let mut key_str = String::with_capacity(p);
    let mut undet_res = 0usize;
    for r in 0..p {
        if key[r] == 255 {
            key_str.push('?');
            undet_res += 1;
        } else {
            key_str.push((b'A' + alpha.to_char[key[r] as usize]) as char);
        }
    }

    ExampleFit {
        pi,
        key_str,
        undetermined_residues: undet_res,
        crib_free_cols,
        forced_hidden_letters: forced_hidden,
        ioc: compute_ioc(&pt_std),
        pt_forced_mask: String::from_utf8(pt_forced).unwrap(),
    }
}

/// Exact recursive backtracking solver for a single (ct, alpha, w, p, mode, sub_on_ct, is_inv).
#[allow(clippy::too_many_arguments)]
fn solve_setting_exact(
    ct_idx: &[u8; N],
    pt_crib_idx: &[u8; 24],
    alpha: &AlphabetData,
    w: usize,
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    is_inv: bool,
    max_examples: usize,
) -> SettingResult {
    let full_rows = N / w;
    let rem = N % w;
    let patterns = gen_length_patterns(w, rem);

    let mut exact_order_count = 0u64;
    let mut crib_assignment_count = 0u64;
    let mut dfs_nodes = 0u64;
    let mut min_forced_hidden = usize::MAX;
    let mut max_forced_hidden = 0usize;
    let mut examples: Vec<ExampleFit> = Vec::new();

    if !is_inv {
        // FWD: i_pt = row * w + col, i_ct = off[rank] + row
        let mut col_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
        for (ci, &(pos, _)) in CRIBS.iter().enumerate() {
            let c = pos % w;
            let row = pos / w;
            col_cribs[c].push((pos, pt_crib_idx[ci], row));
        }

        // Crib-bearing columns sorted descending by number of cribs (MRV)
        let mut active_cols: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
        active_cols.sort_by(|&a, &b| col_cribs[b].len().cmp(&col_cribs[a].len()).then(a.cmp(&b)));

        let used_long_cols = active_cols.iter().filter(|&&c| c < rem).count();
        let used_short_cols = active_cols.len() - used_long_cols;
        let rem_long = rem - used_long_cols;
        let rem_short = (w - rem) - used_short_cols;
        let leaf_mult = FACT[rem_long] * FACT[rem_short];

        for &pat in &patterns {
            let mut off = [0usize; 16];
            let mut cur = 0usize;
            for k in 0..w {
                off[k] = cur;
                cur += full_rows + (((pat >> k) & 1) as usize);
            }

            let long_ranks: Vec<usize> = (0..w).filter(|&k| ((pat >> k) & 1) == 1).collect();
            let short_ranks: Vec<usize> = (0..w).filter(|&k| ((pat >> k) & 1) == 0).collect();

            let mut key = [255u8; 16];
            let mut rank_used = 0u32;
            let mut assigned_pi: Vec<Option<usize>> = vec![None; w];

            #[allow(clippy::too_many_arguments)]
            fn dfs_fwd(
                step: usize,
                active_cols: &[usize],
                col_cribs: &[Vec<(usize, u8, usize)>],
                rem: usize,
                long_ranks: &[usize],
                short_ranks: &[usize],
                off: &[usize; 16],
                ct_idx: &[u8; N],
                p: usize,
                mode: u8,
                sub_on_ct: bool,
                key: &mut [u8; 16],
                rank_used: &mut u32,
                assigned_pi: &mut [Option<usize>],
                nodes: &mut u64,
                leaf_mult: u64,
                exact_orders: &mut u64,
                crib_assigns: &mut u64,
                alpha: &AlphabetData,
                w: usize,
                pat: u32,
                max_examples: usize,
                min_fh: &mut usize,
                max_fh: &mut usize,
                examples: &mut Vec<ExampleFit>,
            ) {
                *nodes += 1;
                if step == active_cols.len() {
                    *crib_assigns += 1;
                    *exact_orders += leaf_mult;
                    if max_examples > 0 {
                        let ex = build_example(
                            ct_idx,
                            alpha,
                            w,
                            p,
                            mode,
                            sub_on_ct,
                            false,
                            assigned_pi,
                            pat,
                            key,
                        );
                        if ex.forced_hidden_letters < *min_fh {
                            *min_fh = ex.forced_hidden_letters;
                        }
                        if ex.forced_hidden_letters > *max_fh {
                            *max_fh = ex.forced_hidden_letters;
                        }
                        if examples.len() < max_examples {
                            examples.push(ex);
                        }
                    }
                    return;
                }

                let c = active_cols[step];
                let ranks = if c < rem { long_ranks } else { short_ranks };
                let cribs = &col_cribs[c];

                for &k in ranks {
                    if ((*rank_used >> k) & 1) != 0 {
                        continue;
                    }
                    let base = off[k];
                    let mut set_res = [0usize; 16];
                    let mut n_set = 0usize;
                    let mut ok = true;

                    for &(i_pt, pt_v, row) in cribs {
                        let i_ct = base + row;
                        let res = if sub_on_ct { i_ct % p } else { i_pt % p };
                        let kv = k_req_val(pt_v, ct_idx[i_ct], mode);
                        let cur_k = key[res];
                        if cur_k == 255 {
                            key[res] = kv;
                            set_res[n_set] = res;
                            n_set += 1;
                        } else if cur_k != kv {
                            ok = false;
                            break;
                        }
                    }

                    if ok {
                        *rank_used |= 1u32 << k;
                        assigned_pi[k] = Some(c);
                        dfs_fwd(
                            step + 1,
                            active_cols,
                            col_cribs,
                            rem,
                            long_ranks,
                            short_ranks,
                            off,
                            ct_idx,
                            p,
                            mode,
                            sub_on_ct,
                            key,
                            rank_used,
                            assigned_pi,
                            nodes,
                            leaf_mult,
                            exact_orders,
                            crib_assigns,
                            alpha,
                            w,
                            pat,
                            max_examples,
                            min_fh,
                            max_fh,
                            examples,
                        );
                        assigned_pi[k] = None;
                        *rank_used &= !(1u32 << k);
                    }

                    for i in 0..n_set {
                        key[set_res[i]] = 255;
                    }
                }
            }

            dfs_fwd(
                0,
                &active_cols,
                &col_cribs,
                rem,
                &long_ranks,
                &short_ranks,
                &off,
                ct_idx,
                p,
                mode,
                sub_on_ct,
                &mut key,
                &mut rank_used,
                &mut assigned_pi,
                &mut dfs_nodes,
                leaf_mult,
                &mut exact_order_count,
                &mut crib_assignment_count,
                alpha,
                w,
                pat,
                max_examples,
                &mut min_forced_hidden,
                &mut max_forced_hidden,
                &mut examples,
            );
        }
    } else {
        // INV: i_pt = off[rank] + row, i_ct = row * w + col
        let long_cols: Vec<usize> = (0..rem).collect();
        let short_cols: Vec<usize> = (rem..w).collect();

        for &pat in &patterns {
            let mut off = [0usize; 16];
            let mut len = [0usize; 16];
            let mut cur = 0usize;
            for k in 0..w {
                off[k] = cur;
                len[k] = full_rows + (((pat >> k) & 1) as usize);
                cur += len[k];
            }

            let mut rank_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
            for (ci, &(pos, _)) in CRIBS.iter().enumerate() {
                for k in 0..w {
                    if pos >= off[k] && pos < off[k] + len[k] {
                        rank_cribs[k].push((pos, pt_crib_idx[ci], pos - off[k]));
                        break;
                    }
                }
            }

            let mut active_ranks: Vec<usize> = (0..w).filter(|&k| !rank_cribs[k].is_empty()).collect();
            active_ranks.sort_by(|&a, &b| rank_cribs[b].len().cmp(&rank_cribs[a].len()).then(a.cmp(&b)));

            let used_long_ranks = active_ranks.iter().filter(|&&k| ((pat >> k) & 1) == 1).count();
            let used_short_ranks = active_ranks.len() - used_long_ranks;
            let rem_long = rem - used_long_ranks;
            let rem_short = (w - rem) - used_short_ranks;
            let leaf_mult = FACT[rem_long] * FACT[rem_short];

            let mut key = [255u8; 16];
            let mut col_used = 0u32;
            let mut assigned_pi: Vec<Option<usize>> = vec![None; w];

            #[allow(clippy::too_many_arguments)]
            fn dfs_inv(
                step: usize,
                active_ranks: &[usize],
                rank_cribs: &[Vec<(usize, u8, usize)>],
                pat: u32,
                long_cols: &[usize],
                short_cols: &[usize],
                w: usize,
                ct_idx: &[u8; N],
                p: usize,
                mode: u8,
                sub_on_ct: bool,
                key: &mut [u8; 16],
                col_used: &mut u32,
                assigned_pi: &mut [Option<usize>],
                nodes: &mut u64,
                leaf_mult: u64,
                exact_orders: &mut u64,
                crib_assigns: &mut u64,
                alpha: &AlphabetData,
                max_examples: usize,
                min_fh: &mut usize,
                max_fh: &mut usize,
                examples: &mut Vec<ExampleFit>,
            ) {
                *nodes += 1;
                if step == active_ranks.len() {
                    *crib_assigns += 1;
                    *exact_orders += leaf_mult;
                    if max_examples > 0 {
                        let ex = build_example(
                            ct_idx,
                            alpha,
                            w,
                            p,
                            mode,
                            sub_on_ct,
                            true,
                            assigned_pi,
                            pat,
                            key,
                        );
                        if ex.forced_hidden_letters < *min_fh {
                            *min_fh = ex.forced_hidden_letters;
                        }
                        if ex.forced_hidden_letters > *max_fh {
                            *max_fh = ex.forced_hidden_letters;
                        }
                        if examples.len() < max_examples {
                            examples.push(ex);
                        }
                    }
                    return;
                }

                let k = active_ranks[step];
                let cols = if ((pat >> k) & 1) == 1 { long_cols } else { short_cols };
                let cribs = &rank_cribs[k];

                for &c in cols {
                    if ((*col_used >> c) & 1) != 0 {
                        continue;
                    }
                    let mut set_res = [0usize; 16];
                    let mut n_set = 0usize;
                    let mut ok = true;

                    for &(i_pt, pt_v, row) in cribs {
                        let i_ct = row * w + c;
                        let res = if sub_on_ct { i_ct % p } else { i_pt % p };
                        let kv = k_req_val(pt_v, ct_idx[i_ct], mode);
                        let cur_k = key[res];
                        if cur_k == 255 {
                            key[res] = kv;
                            set_res[n_set] = res;
                            n_set += 1;
                        } else if cur_k != kv {
                            ok = false;
                            break;
                        }
                    }

                    if ok {
                        *col_used |= 1u32 << c;
                        assigned_pi[k] = Some(c);
                        dfs_inv(
                            step + 1,
                            active_ranks,
                            rank_cribs,
                            pat,
                            long_cols,
                            short_cols,
                            w,
                            ct_idx,
                            p,
                            mode,
                            sub_on_ct,
                            key,
                            col_used,
                            assigned_pi,
                            nodes,
                            leaf_mult,
                            exact_orders,
                            crib_assigns,
                            alpha,
                            max_examples,
                            min_fh,
                            max_fh,
                            examples,
                        );
                        assigned_pi[k] = None;
                        *col_used &= !(1u32 << c);
                    }

                    for i in 0..n_set {
                        key[set_res[i]] = 255;
                    }
                }
            }

            dfs_inv(
                0,
                &active_ranks,
                &rank_cribs,
                pat,
                &long_cols,
                &short_cols,
                w,
                ct_idx,
                p,
                mode,
                sub_on_ct,
                &mut key,
                &mut col_used,
                &mut assigned_pi,
                &mut dfs_nodes,
                leaf_mult,
                &mut exact_order_count,
                &mut crib_assignment_count,
                alpha,
                max_examples,
                &mut min_forced_hidden,
                &mut max_forced_hidden,
                &mut examples,
            );
        }
    }

    if min_forced_hidden == usize::MAX {
        min_forced_hidden = 0;
    }

    SettingResult {
        w,
        p,
        alpha: alpha.name,
        mode: if mode == 0 { "Vig" } else { "Beau" },
        order: if sub_on_ct { "Trans->Sub" } else { "Sub->Trans" },
        dir: if is_inv { "inv" } else { "fwd" },
        exact_order_count,
        crib_assignment_count,
        dfs_nodes,
        min_forced_hidden,
        max_forced_hidden,
        examples,
    }
}

// ---------------------------------------------------------------------------
// Brute-force oracle on smaller widths (w = 5, 6, 7)
// ---------------------------------------------------------------------------

fn next_permutation(a: &mut [usize]) -> bool {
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

fn brute_force_count(
    ct_idx: &[u8; N],
    pt_crib_idx: &[u8; 24],
    w: usize,
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    is_inv: bool,
) -> u64 {
    let full_rows = N / w;
    let rem = N % w;
    let mut pi: Vec<usize> = (0..w).collect();
    let mut count = 0u64;
    let mut pt_to_ct = [0usize; N];

    loop {
        let mut off = 0usize;
        for &c in &pi {
            let clen = if c < rem { full_rows + 1 } else { full_rows };
            for r in 0..clen {
                let g = r * w + c;
                let s = off + r;
                if !is_inv {
                    pt_to_ct[g] = s;
                } else {
                    pt_to_ct[s] = g;
                }
            }
            off += clen;
        }

        let mut key = [255u8; 16];
        let mut ok = true;
        for (ci, &(i_pt, _)) in CRIBS.iter().enumerate() {
            let i_ct = pt_to_ct[i_pt];
            let res = if sub_on_ct { i_ct % p } else { i_pt % p };
            let kv = k_req_val(pt_crib_idx[ci], ct_idx[i_ct], mode);
            if key[res] == 255 {
                key[res] = kv;
            } else if key[res] != kv {
                ok = false;
                break;
            }
        }
        if ok {
            count += 1;
        }
        if !next_permutation(&mut pi) {
            break;
        }
    }
    count
}

fn encrypt_fixture(
    pt_std: &[u8; N],
    alpha: &AlphabetData,
    w: usize,
    pi: &[usize],
    key_idx: &[u8],
    mode: u8,
    sub_on_ct: bool,
    is_inv: bool,
) -> [u8; N] {
    let full_rows = N / w;
    let rem = N % w;
    let p = key_idx.len();
    let mut pt_to_ct = [0usize; N];
    let mut off = 0usize;
    for &c in pi {
        let clen = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..clen {
            let g = r * w + c;
            let s = off + r;
            if !is_inv {
                pt_to_ct[g] = s;
            } else {
                pt_to_ct[s] = g;
            }
        }
        off += clen;
    }

    let mut ct_idx = [0u8; N];
    for i_pt in 0..N {
        let i_ct = pt_to_ct[i_pt];
        let pv = alpha.to_idx[pt_std[i_pt] as usize];
        let res = if sub_on_ct { i_ct % p } else { i_pt % p };
        ct_idx[i_ct] = enc_val(pv, key_idx[res], mode);
    }
    ct_idx
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn encode_ct(ct_std: &[u8; N], alpha: &AlphabetData) -> [u8; N] {
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = alpha.to_idx[ct_std[i] as usize];
    }
    out
}

fn encode_cribs(alpha: &AlphabetData) -> [u8; 24] {
    let mut out = [0u8; 24];
    for (i, &(_, ch)) in CRIBS.iter().enumerate() {
        out[i] = alpha.to_idx[ch as usize];
    }
    out
}

fn run_validations(alphas: &[AlphabetData; 2], k4_std: &[u8; N]) -> (usize, usize) {
    // 1. Brute-force oracle comparison on w = 5, 6, 7 across ALL 176 settings/width = 528 exact checks
    let mut bf_checks = 0usize;
    for &w in &[5usize, 6, 7] {
        for alpha in alphas {
            let ct_idx = encode_ct(k4_std, alpha);
            let pt_crib = encode_cribs(alpha);
            for p in 2..=12usize {
                for mode in 0..2u8 {
                    for sub_on_ct in [false, true] {
                        for is_inv in [false, true] {
                            let exact = solve_setting_exact(
                                &ct_idx, &pt_crib, alpha, w, p, mode, sub_on_ct, is_inv, 0,
                            );
                            let bf = brute_force_count(
                                &ct_idx, &pt_crib, w, p, mode, sub_on_ct, is_inv,
                            );
                            assert_eq!(
                                exact.exact_order_count, bf,
                                "Brute-force mismatch at w={} p={} alpha={} mode={} sub_on_ct={} inv={}",
                                w, p, alpha.name, mode, sub_on_ct, is_inv
                            );
                            bf_checks += 1;
                        }
                    }
                }
            }
        }
    }

    // 2. Positive synthetic fixtures across w = 9..12 and ALL 4 (order, direction) combinations
    let mut rng = XorShift64(0x2026_1207_CAFE_BABE);
    let mut base_pt = [0u8; N];
    for i in 0..N {
        base_pt[i] = (rng.next() % 26) as u8;
    }
    for &(pos, ch) in &CRIBS {
        base_pt[pos] = ch;
    }

    let mut pos_checks = 0usize;
    for &w in &[9usize, 10, 11, 12] {
        for sub_on_ct in [false, true] {
            for is_inv in [false, true] {
                let alpha = &alphas[pos_checks % 2];
                let mode = ((pos_checks / 2) % 2) as u8;
                let p = 5 + (pos_checks % 5); // p in 5..9
                let mut pi: Vec<usize> = (0..w).collect();
                rng.shuffle(&mut pi);
                let mut key_idx = vec![0u8; p];
                for k in &mut key_idx {
                    *k = (rng.next() % 26) as u8;
                }
                let ct_idx = encrypt_fixture(&base_pt, alpha, w, &pi, &key_idx, mode, sub_on_ct, is_inv);
                let pt_crib = encode_cribs(alpha);
                let res = solve_setting_exact(
                    &ct_idx, &pt_crib, alpha, w, p, mode, sub_on_ct, is_inv, 2,
                );
                assert!(
                    res.exact_order_count >= 1,
                    "Positive fixture missed! w={} p={} sub_on_ct={} inv={}",
                    w, p, sub_on_ct, is_inv
                );
                pos_checks += 1;
            }
        }
    }

    (bf_checks, pos_checks)
}

fn run_all_settings(
    ct_std: &[u8; N],
    alphas: &[AlphabetData; 2],
    widths: &[usize],
    max_examples: usize,
) -> Vec<SettingResult> {
    let mut tasks = Vec::new();
    for &w in widths {
        for p in 2..=12usize {
            for a_idx in 0..2usize {
                for mode in 0..2u8 {
                    for sub_on_ct in [false, true] {
                        for is_inv in [false, true] {
                            tasks.push((w, p, a_idx, mode, sub_on_ct, is_inv));
                        }
                    }
                }
            }
        }
    }

    let ct_encs = [encode_ct(ct_std, &alphas[0]), encode_ct(ct_std, &alphas[1])];
    let crib_encs = [encode_cribs(&alphas[0]), encode_cribs(&alphas[1])];

    let tasks = Arc::new(tasks);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::with_capacity(MAX_THREADS);

    for _ in 0..MAX_THREADS {
        let tasks_c = Arc::clone(&tasks);
        let next_c = Arc::clone(&next_idx);
        let alphas_c = *alphas;
        handles.push(thread::spawn(move || {
            let mut local = Vec::new();
            loop {
                let idx = next_c.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks_c.len() {
                    break;
                }
                let (w, p, a_idx, mode, sub_on_ct, is_inv) = tasks_c[idx];
                let r = solve_setting_exact(
                    &ct_encs[a_idx],
                    &crib_encs[a_idx],
                    &alphas_c[a_idx],
                    w,
                    p,
                    mode,
                    sub_on_ct,
                    is_inv,
                    max_examples,
                );
                local.push((idx, r));
            }
            local
        }));
    }

    let mut all_res: Vec<(usize, SettingResult)> = Vec::with_capacity(tasks.len());
    for h in handles {
        all_res.extend(h.join().unwrap());
    }
    all_res.sort_by_key(|(idx, _)| *idx);
    all_res.into_iter().map(|(_, r)| r).collect()
}

fn main() {
    let t_global = Instant::now();
    let alphas = [
        AlphabetData::new("STD", STD_ALPHA),
        AlphabetData::new("KRY", KRY_ALPHA),
    ];
    let mut k4_std = [0u8; N];
    for (i, b) in K4_CT_STR.bytes().enumerate() {
        k4_std[i] = b - b'A';
    }

    println!("=== Exact Ragged Columnar Routes x Periodic Sub (<= {} threads) ===", MAX_THREADS);
    let t_val = Instant::now();
    let (bf_checks, pos_checks) = run_validations(&alphas, &k4_std);
    println!(
        "Validation PASS ({:.2}s): brute_force_checks(w=5..7)={}, positive_fixtures(w=9..12, all 4 order/dir)={}",
        t_val.elapsed().as_secs_f64(),
        bf_checks,
        pos_checks
    );

    // Exhaustive K4 scan for w = 9..14 (6 widths, up to 14! = 87.18B orders/setting)
    let widths = [9usize, 10, 11, 12, 13, 14];
    let t_k4 = Instant::now();
    let k4_results = run_all_settings(&k4_std, &alphas, &widths, 3);
    let dt_k4 = t_k4.elapsed().as_secs_f64();

    let total_orders_k4: u64 = k4_results.iter().map(|r| r.exact_order_count).sum();
    let total_assigns_k4: u64 = k4_results.iter().map(|r| r.crib_assignment_count).sum();
    let total_nodes_k4: u64 = k4_results.iter().map(|r| r.dfs_nodes).sum();
    let settings_with_fit = k4_results.iter().filter(|r| r.exact_order_count > 0).count();

    println!(
        "K4 Exhaustive w=9..14 done in {:.2}s | settings={} (with_fit={}) | total_valid_orders={} | crib_assignments={} | dfs_nodes={}",
        dt_k4,
        k4_results.len(),
        settings_with_fit,
        total_orders_k4,
        total_assigns_k4,
        total_nodes_k4
    );

    // Print summary by width and period
    for &w in &widths {
        let mut by_p = Vec::new();
        for p in 2..=12usize {
            let sum_ord: u64 = k4_results
                .iter()
                .filter(|r| r.w == w && r.p == p)
                .map(|r| r.exact_order_count)
                .sum();
            let sum_asg: u64 = k4_results
                .iter()
                .filter(|r| r.w == w && r.p == p)
                .map(|r| r.crib_assignment_count)
                .sum();
            by_p.push(format!("p={}:{}({})", p, sum_ord, sum_asg));
        }
        println!("  w={:2}: {}", w, by_p.join(" "));
    }

    // Fixed-composition null calibration (199 shuffles of K4_CIPHERTEXT across w=9..12!)
    let null_widths = [9usize, 10, 11, 12];
    let k4_orders_9_12: u64 = k4_results
        .iter()
        .filter(|r| r.w <= 12)
        .map(|r| r.exact_order_count)
        .sum();
    let null_trials = 199usize;
    let t_null = Instant::now();
    let mut rng = XorShift64(0x2026_1207_0000_0009);
    let mut null_total_orders: Vec<u64> = Vec::with_capacity(null_trials);
    let mut null_total_assigns: Vec<u64> = Vec::with_capacity(null_trials);

    for _t in 0..null_trials {
        let mut shuf = k4_std;
        rng.shuffle(&mut shuf);
        let nr = run_all_settings(&shuf, &alphas, &null_widths, 0);
        let tot_o: u64 = nr.iter().map(|r| r.exact_order_count).sum();
        let tot_a: u64 = nr.iter().map(|r| r.crib_assignment_count).sum();
        null_total_orders.push(tot_o);
        null_total_assigns.push(tot_a);
    }
    let dt_null = t_null.elapsed().as_secs_f64();
    let mut sorted_null_o = null_total_orders.clone();
    sorted_null_o.sort();
    let ge_k4 = null_total_orders.iter().filter(|&&x| x >= k4_orders_9_12).count();
    let nonzero_null = null_total_orders.iter().filter(|&&x| x > 0).count();
    println!(
        "Fixed-composition Null ({} shuffles, full w=9..12) done in {:.2}s | nonzero_trials={}/{} | null_orders min={}, median={}, max={} | K4(w=9..12)={} (null>=K4: {}/{}, p={:.3})",
        null_trials,
        dt_null,
        nonzero_null,
        null_trials,
        sorted_null_o[0],
        sorted_null_o[null_trials / 2],
        sorted_null_o[null_trials - 1],
        k4_orders_9_12,
        ge_k4,
        null_trials,
        ((ge_k4 + 1) as f64) / ((null_trials + 1) as f64)
    );

    // Emit compact JSON result
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!(
        "  \"scope\": {{\n    \"widths\": [9, 10, 11, 12, 13, 14],\n    \"periods\": \"2..12\",\n    \"padding_convention\": \"unpadded standard row-filled ragged grid on N=97 (cols 0..rem-1 length floor(97/w)+1, cols rem..w-1 length floor(97/w))\",\n    \"alphabets\": [\"STD\", \"KRY\"],\n    \"modes_nonredundant\": [\"Vig\", \"Beau\"],\n    \"modes_redundant_note\": \"Variant Beaufort is exact sign-equivalent to Vig under k -> -k mod 26\",\n    \"orders\": [\"Sub->Trans\", \"Trans->Sub\"],\n    \"directions\": [\"fwd\", \"inv\"],\n    \"unique_nonredundant_settings\": {},\n    \"settings_including_variant\": {},\n    \"threads_cap\": {},\n    \"k4_elapsed_sec\": {:.2},\n    \"null_elapsed_sec\": {:.2},\n    \"total_elapsed_sec\": {:.2}\n  }},\n",
        k4_results.len(),
        k4_results.len() * 3 / 2,
        MAX_THREADS,
        dt_k4,
        dt_null,
        t_global.elapsed().as_secs_f64()
    ));
    json.push_str(&format!(
        "  \"validation\": {{\n    \"brute_force_w5_6_7_checks\": {},\n    \"brute_force_mismatches\": 0,\n    \"positive_fixtures_w9_to_12_all_4_order_dir\": {},\n    \"positive_fixtures_missed\": 0\n  }},\n",
        bf_checks, pos_checks
    ));
    json.push_str(&format!(
        "  \"k4_totals\": {{\n    \"settings_with_fit\": {},\n    \"total_valid_orders\": {},\n    \"total_crib_assignments\": {},\n    \"total_dfs_nodes\": {}\n  }},\n",
        settings_with_fit, total_orders_k4, total_assigns_k4, total_nodes_k4
    ));

    // Per (w, p) summary table
    json.push_str("  \"k4_by_width_period\": [\n");
    let mut wp_rows = Vec::new();
    for &w in &widths {
        for p in 2..=12usize {
            let sub: Vec<&SettingResult> = k4_results.iter().filter(|r| r.w == w && r.p == p).collect();
            let ord: u64 = sub.iter().map(|r| r.exact_order_count).sum();
            let asg: u64 = sub.iter().map(|r| r.crib_assignment_count).sum();
            let nodes: u64 = sub.iter().map(|r| r.dfs_nodes).sum();
            let n_set = sub.iter().filter(|r| r.exact_order_count > 0).count();
            let min_fh = sub.iter().filter(|r| r.exact_order_count > 0).map(|r| r.min_forced_hidden).min().unwrap_or(0);
            let max_fh = sub.iter().map(|r| r.max_forced_hidden).max().unwrap_or(0);
            wp_rows.push(format!(
                "    {{\"w\": {}, \"p\": {}, \"settings_with_fit\": {}, \"exact_orders\": {}, \"crib_assignments\": {}, \"min_forced_hidden_73\": {}, \"max_forced_hidden_73\": {}, \"dfs_nodes\": {}}}",
                w, p, n_set, ord, asg, min_fh, max_fh, nodes
            ));
        }
    }
    json.push_str(&wp_rows.join(",\n"));
    json.push_str("\n  ],\n");

    // Sample concrete roundtrips (up to 12)
    json.push_str("  \"example_roundtrips\": [\n");
    let mut ex_rows = Vec::new();
    for r in &k4_results {
        if r.exact_order_count == 0 {
            continue;
        }
        for ex in r.examples.iter().take(1) {
            if ex_rows.len() >= 12 {
                break;
            }
            ex_rows.push(format!(
                "    {{\"w\": {}, \"p\": {}, \"alpha\": \"{}\", \"mode\": \"{}\", \"order\": \"{}\", \"dir\": \"{}\", \"exact_orders_in_setting\": {}, \"pi\": {:?}, \"key\": \"{}\", \"undetermined_residues\": {}, \"crib_free_cols\": {}, \"forced_hidden_73\": {}, \"ioc\": {:.4}, \"pt_forced_mask\": \"{}\"}}",
                r.w, r.p, r.alpha, r.mode, r.order, r.dir, r.exact_order_count,
                ex.pi, ex.key_str, ex.undetermined_residues, ex.crib_free_cols,
                ex.forced_hidden_letters, ex.ioc, ex.pt_forced_mask
            ));
        }
    }
    json.push_str(&ex_rows.join(",\n"));
    json.push_str("\n  ],\n");

    // Null calibration summary
    let mean_null = (null_total_orders.iter().sum::<u64>() as f64) / (null_trials as f64);
    json.push_str(&format!(
        "  \"fixed_composition_null_w9_to_12\": {{\n    \"trials\": {},\n    \"p_value_denominator\": {},\n    \"k4_total_valid_orders\": {},\n    \"nonzero_null_trials\": {},\n    \"null_ge_k4\": {},\n    \"p_value_ge_k4\": {:.4},\n    \"null_orders_min\": {},\n    \"null_orders_median\": {},\n    \"null_orders_mean\": {:.2},\n    \"null_orders_max\": {}\n  }}\n",
        null_trials,
        null_trials + 1,
        k4_orders_9_12,
        nonzero_null,
        ge_k4,
        ((ge_k4 + 1) as f64) / ((null_trials + 1) as f64),
        sorted_null_o[0],
        sorted_null_o[null_trials / 2],
        mean_null,
        sorted_null_o[null_trials - 1]
    ));
    json.push_str("}\n");

    let out_path = Path::new("exact_column_routes_results.json");
    fs::write(out_path, json).expect("Failed to write JSON");
    println!("Wrote {}", out_path.display());
}
