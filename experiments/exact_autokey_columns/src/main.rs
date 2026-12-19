//! Exact constraint solver for unpadded ragged unknown-order single columnar
//! transposition composed with standard PT-autokey or CT-autokey (arbitrary
//! unknown primer length L = 1..12; STD/KRY alphabets; Vig/Beau/Variant modes
//! with exact signs; both Sub->Trans and Trans->Sub orders; both fwd and inv).
//!
//! Strictly capped to <= 2 logical cores.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const K4_N: usize = 97;
const MAX_THREADS: usize = 2;
const NODE_CAP_EXACT_9: u64 = 50_000_000; // Effectively uncapped for w=5..9
const NODE_CAP_HIGH: u64 = 25_000_000;     // Explicit cap for w=10..12

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const K4_CRIBS: [(usize, u8); 24] = [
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

const FACT: [u64; 15] = [
    1, 1, 2, 6, 24, 120, 720, 5_040, 40_320, 362_880, 3_628_800, 39_916_800, 479_001_600,
    6_227_020_800, 87_178_291_200,
];

#[derive(Clone, Copy)]
struct AlphabetData {
    name: &'static str,
    to_char: [u8; 26],
    to_idx: [u8; 26],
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
        Self { name, to_char, to_idx }
    }
}

/// mode: 0 = Vig (y = x + s), 1 = Beau (y = s - x), 2 = Var (y = x - s)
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

fn mode_name(mode: u8) -> &'static str {
    match mode {
        0 => "Vig",
        1 => "Beau",
        _ => "Var",
    }
}

/// Build pt_to_ct[i_pt] = i_ct for unpadded ragged columnar transposition.
fn build_pt_to_ct(n: usize, w: usize, pi: &[usize], is_inv: bool) -> Vec<usize> {
    let full_rows = n / w;
    let rem = n % w;
    let mut pt_to_ct = vec![0usize; n];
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
    pt_to_ct
}

/// Independent forward encryptor for arbitrary modulus `m`.
#[allow(clippy::too_many_arguments)]
fn encrypt_autokey_col(
    pt: &[u8],
    w: usize,
    pi: &[usize],
    primer: &[u8],
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
    m: u8,
) -> Vec<u8> {
    let n = pt.len();
    let l = primer.len();
    let pt_to_ct = build_pt_to_ct(n, w, pi, is_inv);

    if !sub_on_ct {
        // Sub -> Trans: autokey on pt -> mid, then mid[i] -> ct[pt_to_ct[i]]
        let mut mid = vec![0u8; n];
        for i in 0..n {
            let s = if i < l {
                primer[i]
            } else if ct_autokey {
                mid[i - l]
            } else {
                pt[i - l]
            };
            mid[i] = enc_m(pt[i], s, mode, m);
        }
        let mut ct = vec![0u8; n];
        for i in 0..n {
            ct[pt_to_ct[i]] = mid[i];
        }
        ct
    } else {
        // Trans -> Sub: pt[i] -> mid[pt_to_ct[i]], then autokey on mid -> ct
        let mut mid = vec![0u8; n];
        for i in 0..n {
            mid[pt_to_ct[i]] = pt[i];
        }
        let mut ct = vec![0u8; n];
        for j in 0..n {
            let s = if j < l {
                primer[j]
            } else if ct_autokey {
                ct[j - l]
            } else {
                mid[j - l]
            };
            ct[j] = enc_m(mid[j], s, mode, m);
        }
        ct
    }
}

/// Independent decryptor for arbitrary modulus `m`.
#[allow(clippy::too_many_arguments)]
fn decrypt_autokey_col(
    ct: &[u8],
    w: usize,
    pi: &[usize],
    primer: &[u8],
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
    m: u8,
) -> Vec<u8> {
    let n = ct.len();
    let l = primer.len();
    let pt_to_ct = build_pt_to_ct(n, w, pi, is_inv);

    if !sub_on_ct {
        // Undo Trans: mid[i] = ct[pt_to_ct[i]], then undo autokey
        let mut mid = vec![0u8; n];
        for i in 0..n {
            mid[i] = ct[pt_to_ct[i]];
        }
        let mut pt = vec![0u8; n];
        for i in 0..n {
            let s = if i < l {
                primer[i]
            } else if ct_autokey {
                mid[i - l]
            } else {
                pt[i - l]
            };
            pt[i] = dec_m(mid[i], s, mode, m);
        }
        pt
    } else {
        // Undo autokey on ct -> mid, then undo Trans: pt[i] = mid[pt_to_ct[i]]
        let mut mid = vec![0u8; n];
        for j in 0..n {
            let s = if j < l {
                primer[j]
            } else if ct_autokey {
                ct[j - l]
            } else {
                mid[j - l]
            };
            mid[j] = dec_m(ct[j], s, mode, m);
        }
        let mut pt = vec![0u8; n];
        for i in 0..n {
            pt[i] = mid[pt_to_ct[i]];
        }
        pt
    }
}

/// Exact route-feasibility check for a FIXED full permutation `pi`:
/// Returns Some(primer) if there exists a primer of length `l` (mod `m`) making
/// the decryption match ALL cribs, else None.
#[allow(clippy::too_many_arguments)]
fn check_route_exact(
    ct: &[u8],
    cribs: &[(usize, u8)],
    w: usize,
    pi: &[usize],
    l: usize,
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
    m: u8,
) -> Option<Vec<u8>> {
    let n = ct.len();
    let pt_to_ct = build_pt_to_ct(n, w, pi, is_inv);

    if !sub_on_ct && !ct_autokey {
        // Sub -> Trans, PT-autokey: Y[i] = ct[pt_to_ct[i]]
        let mut y = vec![0u8; n];
        for i in 0..n {
            y[i] = ct[pt_to_ct[i]];
        }
        let mut crib_map = vec![255u8; n];
        for &(pos, pv) in cribs {
            crib_map[pos] = pv;
        }
        let mut primer = vec![0u8; l];
        for r in 0..l {
            // Find earliest crib in residue r
            let mut first_pos = None;
            let mut pos = r;
            while pos < n {
                if crib_map[pos] != 255 {
                    first_pos = Some(pos);
                    break;
                }
                pos += l;
            }
            if let Some(fp) = first_pos {
                // Propagate forward from fp to verify all subsequent cribs in residue r
                let mut x = crib_map[fp];
                let mut p2 = fp + l;
                while p2 < n {
                    x = dec_m(y[p2], x, mode, m);
                    if crib_map[p2] != 255 && x != crib_map[p2] {
                        return None;
                    }
                    p2 += l;
                }
                // Propagate backward from fp to recover primer[r]
                let mut xb = crib_map[fp];
                let mut pb = fp;
                while pb >= l {
                    let s_prev = req_s(xb, y[pb], mode, m);
                    xb = s_prev;
                    pb -= l;
                }
                primer[r] = req_s(xb, y[r], mode, m);
            }
        }
        Some(primer)
    } else if !sub_on_ct && ct_autokey {
        // Sub -> Trans, CT-autokey: for all cribs i >= L, Y[i] == enc(P[i], Y[i-L])
        let mut primer = vec![0u8; l];
        for &(pos, pv) in cribs {
            let yi = ct[pt_to_ct[pos]];
            if pos >= l {
                let yprev = ct[pt_to_ct[pos - l]];
                if yi != enc_m(pv, yprev, mode, m) {
                    return None;
                }
            } else {
                primer[pos] = req_s(pv, yi, mode, m);
            }
        }
        Some(primer)
    } else if sub_on_ct && ct_autokey {
        // Trans -> Sub, CT-autokey: for j >= L, X[j] = dec(C[j], C[j-L])
        let mut primer = vec![0u8; l];
        for &(pos, pv) in cribs {
            let j = pt_to_ct[pos];
            if j >= l {
                let xj = dec_m(ct[j], ct[j - l], mode, m);
                if xj != pv {
                    return None;
                }
            } else {
                primer[j] = req_s(pv, ct[j], mode, m);
            }
        }
        Some(primer)
    } else {
        // Trans -> Sub, PT-autokey: precompute primer_req[j][x]
        let mut primer = vec![255u8; l];
        for &(pos, pv) in cribs {
            let j = pt_to_ct[pos];
            let r = j % l;
            // Backward propagate from j to r to find required primer[r]
            let mut xb = pv;
            let mut pb = j;
            while pb >= l {
                xb = req_s(xb, ct[pb], mode, m);
                pb -= l;
            }
            let kr = req_s(xb, ct[r], mode, m);
            if primer[r] == 255 {
                primer[r] = kr;
            } else if primer[r] != kr {
                return None;
            }
        }
        for k in &mut primer {
            if *k == 255 {
                *k = 0;
            }
        }
        Some(primer)
    }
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Status {
    ProvenEmpty,
    Witness,
    Unresolved,
}

#[derive(Clone, Debug)]
struct TupleResult {
    w: usize,
    l: usize,
    alpha: &'static str,
    mode: &'static str,
    autokey: &'static str,
    order: &'static str,
    dir: &'static str,
    status: Status,
    exact_route_count: u64,
    dfs_nodes: u64,
    witness_pi: Option<Vec<usize>>,
    witness_primer: Option<Vec<u8>>,
    witness_ioc: f64,
}

fn compute_ioc_26(pt: &[u8]) -> f64 {
    let mut cnt = [0u32; 26];
    for &c in pt {
        cnt[c as usize] += 1;
    }
    let n = pt.len() as u32;
    let num: u32 = cnt.iter().map(|&v| v * v.saturating_sub(1)).sum();
    (num as f64) / ((n * (n - 1)) as f64)
}

/// Exact backtracking solver for all 4 (order, autokey) cases x both directions (fwd, inv).
/// Counts ALL valid routes if `count_all` is true; otherwise stops at first witness (`existence`).
#[allow(clippy::too_many_arguments)]
fn solve_autokey_col_exact(
    ct: &[u8],
    cribs: &[(usize, u8)],
    alpha_name: &'static str,
    alpha_to_char: Option<&[u8; 26]>,
    w: usize,
    l: usize,
    mode: u8,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
    m: u8,
    node_cap: u64,
    count_all: bool,
) -> TupleResult {
    let n = ct.len();
    let full_rows = n / w;
    let rem = n % w;
    let patterns = gen_length_patterns(w, rem);

    let mut crib_map = vec![255u8; n];
    for &(pos, pv) in cribs {
        crib_map[pos] = pv;
    }

    // Precompute tables for Trans->Sub cases
    let mut x_ct_pre = vec![0u8; n];
    let mut primer_req = vec![[0u8; 26]; n];
    if sub_on_ct && ct_autokey {
        for j in l..n {
            x_ct_pre[j] = dec_m(ct[j], ct[j - l], mode, m);
        }
    } else if sub_on_ct && !ct_autokey {
        for r in 0..l {
            for kr in 0..m {
                let mut x = dec_m(ct[r], kr, mode, m);
                primer_req[r][x as usize] = kr;
                let mut pos = r + l;
                while pos < n {
                    x = dec_m(ct[pos], x, mode, m);
                    primer_req[pos][x as usize] = kr;
                    pos += l;
                }
            }
        }
    }

    // For Sub->Trans PT-autokey: direct local constraints (pos and pos-l both in cribs)
    let mut y_direct_req = vec![255u8; n];
    if !sub_on_ct && !ct_autokey {
        for &(pos, pv) in cribs {
            if pos >= l && crib_map[pos - l] != 255 {
                y_direct_req[pos] = enc_m(pv, crib_map[pos - l], mode, m);
            }
        }
    }

    struct Accum {
        total_routes: u64,
        witness_pi: Option<Vec<usize>>,
        witness_primer: Option<Vec<u8>>,
        witness_ioc: f64,
    }
    let mut acc = Accum {
        total_routes: 0,
        witness_pi: None,
        witness_primer: None,
        witness_ioc: 0.0,
    };

    #[allow(clippy::too_many_arguments)]
    fn record_valid(
        acc: &mut Accum,
        pi: &[usize],
        mult: u64,
        ct: &[u8],
        cribs: &[(usize, u8)],
        w: usize,
        l: usize,
        mode: u8,
        ct_autokey: bool,
        sub_on_ct: bool,
        is_inv: bool,
        m: u8,
        alpha_to_char: Option<&[u8; 26]>,
    ) {
        acc.total_routes += mult;
        if acc.witness_pi.is_none() {
            if let Some(pr) = check_route_exact(ct, cribs, w, pi, l, mode, ct_autokey, sub_on_ct, is_inv, m) {
                let pt_dec = decrypt_autokey_col(ct, w, pi, &pr, mode, ct_autokey, sub_on_ct, is_inv, m);
                for &(pos, pv) in cribs {
                    assert_eq!(pt_dec[pos], pv, "Witness failed crib verification!");
                }
                let ct_re = encrypt_autokey_col(&pt_dec, w, pi, &pr, mode, ct_autokey, sub_on_ct, is_inv, m);
                assert_eq!(ct_re, ct, "Witness failed full re-encryption!");
                if let Some(to_ch) = alpha_to_char {
                    let pt_std: Vec<u8> = pt_dec.iter().map(|&v| to_ch[v as usize]).collect();
                    acc.witness_ioc = compute_ioc_26(&pt_std);
                }
                acc.witness_pi = Some(pi.to_vec());
                acc.witness_primer = Some(pr);
            }
        }
    }

    let mut nodes = 0u64;
    let mut hit_cap = false;

    // Case A: Trans->Sub (CT-autokey or PT-autokey) — exact O(1) crib constraints!
    if sub_on_ct {
        for &pat in &patterns {
            if hit_cap || (!count_all && acc.total_routes > 0) {
                break;
            }
            let mut off = [0usize; 16];
            let mut len = [0usize; 16];
            let mut cur = 0usize;
            for k in 0..w {
                off[k] = cur;
                len[k] = full_rows + (((pat >> k) & 1) as usize);
                cur += len[k];
            }

            if !is_inv {
                // FWD: col c -> rank k
                let mut col_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
                for &(pos, pv) in cribs {
                    col_cribs[pos % w].push((pos, pv, pos / w));
                }
                let mut active_cols: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
                active_cols.sort_by(|&a, &b| col_cribs[b].len().cmp(&col_cribs[a].len()).then(a.cmp(&b)));
                let used_long = active_cols.iter().filter(|&&c| c < rem).count();
                let used_short = active_cols.len() - used_long;
                let leaf_mult = FACT[rem - used_long] * FACT[(w - rem) - used_short];
                let long_ranks: Vec<usize> = (0..w).filter(|&k| ((pat >> k) & 1) == 1).collect();
                let short_ranks: Vec<usize> = (0..w).filter(|&k| ((pat >> k) & 1) == 0).collect();

                let mut key = [255u8; 16];
                let mut rank_used = 0u32;
                let mut assigned: Vec<Option<usize>> = vec![None; w];

                #[allow(clippy::too_many_arguments)]
                fn dfs_ts_fwd<F: FnMut(&[usize], u64)>(
                    step: usize,
                    active_cols: &[usize],
                    col_cribs: &[Vec<(usize, u8, usize)>],
                    rem: usize,
                    w: usize,
                    pat: u32,
                    long_ranks: &[usize],
                    short_ranks: &[usize],
                    off: &[usize; 16],
                    l: usize,
                    ct_autokey: bool,
                    x_ct_pre: &[u8],
                    primer_req: &[[u8; 26]],
                    key: &mut [u8; 16],
                    rank_used: &mut u32,
                    assigned: &mut [Option<usize>],
                    nodes: &mut u64,
                    node_cap: u64,
                    hit_cap: &mut bool,
                    count_all: bool,
                    leaf_mult: u64,
                    total_routes: &mut u64,
                    on_leaf: &mut F,
                ) {
                    if *hit_cap || (!count_all && *total_routes > 0) {
                        return;
                    }
                    if *nodes >= node_cap {
                        *hit_cap = true;
                        return;
                    }
                    *nodes += 1;
                    if step == active_cols.len() {
                        // Fill remaining columns deterministically for witness
                        let mut used_c = vec![false; w];
                        for &opt in assigned.iter() {
                            if let Some(c) = opt { used_c[c] = true; }
                        }
                        let mut fl: Vec<usize> = (0..rem).filter(|&c| !used_c[c]).collect();
                        let mut fs: Vec<usize> = (rem..w).filter(|&c| !used_c[c]).collect();
                        let mut pi = vec![0usize; w];
                        for k in 0..w {
                            pi[k] = if let Some(c) = assigned[k] {
                                c
                            } else if ((pat >> k) & 1) == 1 {
                                fl.remove(0)
                            } else {
                                fs.remove(0)
                            };
                        }
                        *total_routes += leaf_mult;
                        on_leaf(&pi, leaf_mult);
                        return;
                    }
                    let c = active_cols[step];
                    let ranks = if c < rem { long_ranks } else { short_ranks };
                    for &k in ranks {
                        if ((*rank_used >> k) & 1) != 0 {
                            continue;
                        }
                        let base = off[k];
                        let mut set_res = [0usize; 16];
                        let mut n_set = 0usize;
                        let mut ok = true;
                        for &(_i_pt, pv, row) in &col_cribs[c] {
                            let j = base + row;
                            if ct_autokey {
                                if j >= l && x_ct_pre[j] != pv {
                                    ok = false;
                                    break;
                                }
                            } else {
                                let r = j % l;
                                let kr = primer_req[j][pv as usize];
                                if key[r] == 255 {
                                    key[r] = kr;
                                    set_res[n_set] = r;
                                    n_set += 1;
                                } else if key[r] != kr {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            *rank_used |= 1u32 << k;
                            assigned[k] = Some(c);
                            dfs_ts_fwd(
                                step + 1, active_cols, col_cribs, rem, w, pat, long_ranks, short_ranks,
                                off, l, ct_autokey, x_ct_pre, primer_req, key, rank_used, assigned,
                                nodes, node_cap, hit_cap, count_all, leaf_mult, total_routes, on_leaf,
                            );
                            assigned[k] = None;
                            *rank_used &= !(1u32 << k);
                        }
                        for i in 0..n_set {
                            key[set_res[i]] = 255;
                        }
                        if *hit_cap || (!count_all && *total_routes > 0) {
                            return;
                        }
                    }
                }

                let mut leaves: Vec<(Vec<usize>, u64)> = Vec::new();
                let mut found_here = acc.total_routes;
                dfs_ts_fwd(
                    0, &active_cols, &col_cribs, rem, w, pat, &long_ranks, &short_ranks,
                    &off, l, ct_autokey, &x_ct_pre, &primer_req, &mut key, &mut rank_used,
                    &mut assigned, &mut nodes, node_cap, &mut hit_cap, count_all, leaf_mult,
                    &mut found_here, &mut |pi, mult| {
                        leaves.push((pi.to_vec(), mult));
                    },
                );
                for (pi, mult) in leaves {
                    record_valid(&mut acc, &pi, mult, ct, cribs, w, l, mode, ct_autokey, sub_on_ct, is_inv, m, alpha_to_char);
                }
            } else {
                // INV: rank k -> col c
                let mut rank_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
                for &(pos, pv) in cribs {
                    for k in 0..w {
                        if pos >= off[k] && pos < off[k] + len[k] {
                            rank_cribs[k].push((pos, pv, pos - off[k]));
                            break;
                        }
                    }
                }
                let mut active_ranks: Vec<usize> = (0..w).filter(|&k| !rank_cribs[k].is_empty()).collect();
                active_ranks.sort_by(|&a, &b| rank_cribs[b].len().cmp(&rank_cribs[a].len()).then(a.cmp(&b)));
                let used_long = active_ranks.iter().filter(|&&k| ((pat >> k) & 1) == 1).count();
                let used_short = active_ranks.len() - used_long;
                let leaf_mult = FACT[rem - used_long] * FACT[(w - rem) - used_short];
                let long_cols: Vec<usize> = (0..rem).collect();
                let short_cols: Vec<usize> = (rem..w).collect();

                let mut key = [255u8; 16];
                let mut col_used = 0u32;
                let mut assigned: Vec<Option<usize>> = vec![None; w];

                #[allow(clippy::too_many_arguments)]
                fn dfs_ts_inv<F: FnMut(&[usize], u64)>(
                    step: usize,
                    active_ranks: &[usize],
                    rank_cribs: &[Vec<(usize, u8, usize)>],
                    rem: usize,
                    w: usize,
                    pat: u32,
                    long_cols: &[usize],
                    short_cols: &[usize],
                    l: usize,
                    ct_autokey: bool,
                    x_ct_pre: &[u8],
                    primer_req: &[[u8; 26]],
                    key: &mut [u8; 16],
                    col_used: &mut u32,
                    assigned: &mut [Option<usize>],
                    nodes: &mut u64,
                    node_cap: u64,
                    hit_cap: &mut bool,
                    count_all: bool,
                    leaf_mult: u64,
                    total_routes: &mut u64,
                    on_leaf: &mut F,
                ) {
                    if *hit_cap || (!count_all && *total_routes > 0) {
                        return;
                    }
                    if *nodes >= node_cap {
                        *hit_cap = true;
                        return;
                    }
                    *nodes += 1;
                    if step == active_ranks.len() {
                        let mut fl: Vec<usize> = (0..rem).filter(|&c| ((*col_used >> c) & 1) == 0).collect();
                        let mut fs: Vec<usize> = (rem..w).filter(|&c| ((*col_used >> c) & 1) == 0).collect();
                        let mut pi = vec![0usize; w];
                        for k in 0..w {
                            pi[k] = if let Some(c) = assigned[k] {
                                c
                            } else if ((pat >> k) & 1) == 1 {
                                fl.remove(0)
                            } else {
                                fs.remove(0)
                            };
                        }
                        *total_routes += leaf_mult;
                        on_leaf(&pi, leaf_mult);
                        return;
                    }
                    let k = active_ranks[step];
                    let cols = if ((pat >> k) & 1) == 1 { long_cols } else { short_cols };
                    for &c in cols {
                        if ((*col_used >> c) & 1) != 0 {
                            continue;
                        }
                        let mut set_res = [0usize; 16];
                        let mut n_set = 0usize;
                        let mut ok = true;
                        for &(_i_pt, pv, row) in &rank_cribs[k] {
                            let j = row * w + c;
                            if ct_autokey {
                                if j >= l && x_ct_pre[j] != pv {
                                    ok = false;
                                    break;
                                }
                            } else {
                                let r = j % l;
                                let kr = primer_req[j][pv as usize];
                                if key[r] == 255 {
                                    key[r] = kr;
                                    set_res[n_set] = r;
                                    n_set += 1;
                                } else if key[r] != kr {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            *col_used |= 1u32 << c;
                            assigned[k] = Some(c);
                            dfs_ts_inv(
                                step + 1, active_ranks, rank_cribs, rem, w, pat, long_cols, short_cols,
                                l, ct_autokey, x_ct_pre, primer_req, key, col_used, assigned,
                                nodes, node_cap, hit_cap, count_all, leaf_mult, total_routes, on_leaf,
                            );
                            assigned[k] = None;
                            *col_used &= !(1u32 << c);
                        }
                        for i in 0..n_set {
                            key[set_res[i]] = 255;
                        }
                        if *hit_cap || (!count_all && *total_routes > 0) {
                            return;
                        }
                    }
                }

                let mut leaves: Vec<(Vec<usize>, u64)> = Vec::new();
                let mut found_here = acc.total_routes;
                dfs_ts_inv(
                    0, &active_ranks, &rank_cribs, rem, w, pat, &long_cols, &short_cols,
                    l, ct_autokey, &x_ct_pre, &primer_req, &mut key, &mut col_used,
                    &mut assigned, &mut nodes, node_cap, &mut hit_cap, count_all, leaf_mult,
                    &mut found_here, &mut |pi, mult| {
                        leaves.push((pi.to_vec(), mult));
                    },
                );
                for (pi, mult) in leaves {
                    record_valid(&mut acc, &pi, mult, ct, cribs, w, l, mode, ct_autokey, sub_on_ct, is_inv, m, alpha_to_char);
                }
            }
        }
    } else {
        // Case B: Sub -> Trans (PT-autokey or CT-autokey)
        // Use binary length patterns + incremental placement with immediate local checks
        // and exact full-route check at leaf (for PT-autokey chains bridging gap).
        for &pat in &patterns {
            if hit_cap || (!count_all && acc.total_routes > 0) {
                break;
            }
            let mut off = [0usize; 16];
            let mut len = [0usize; 16];
            let mut cur = 0usize;
            for k in 0..w {
                off[k] = cur;
                len[k] = full_rows + (((pat >> k) & 1) as usize);
                cur += len[k];
            }

            // Build unit list: for fwd, units are columns 0..w; for inv, units are ranks 0..w.
            // Determine which positions each unit controls:
            //   fwd unit c: positions {r*w + c}
            //   inv unit k: positions {off[k] + r}
            let mut pos_to_unit = vec![0usize; n];
            let mut unit_is_long = vec![false; w];
            for u in 0..w {
                if !is_inv {
                    unit_is_long[u] = u < rem;
                    let clen = if u < rem { full_rows + 1 } else { full_rows };
                    for r in 0..clen {
                        pos_to_unit[r * w + u] = u;
                    }
                } else {
                    unit_is_long[u] = ((pat >> u) & 1) == 1;
                    for r in 0..len[u] {
                        pos_to_unit[off[u] + r] = u;
                    }
                }
            }

            // Build constraint pairs for CT-autokey: (pos, pos-l, pv) for cribs with pos >= l
            // and direct checks for PT-autokey: (pos, y_req) for cribs with y_direct_req[pos] != 255
            // Order units greedily to maximize completed constraints at each step!
            let mut unit_order = Vec::with_capacity(w);
            let mut rem_units: Vec<usize> = (0..w).collect();
            let mut placed_u = vec![false; w];

            while !rem_units.is_empty() {
                let mut best_i = 0usize;
                let mut best_score = (0usize, 0usize);
                for (idx, &u) in rem_units.iter().enumerate() {
                    let mut immediate = 0usize;
                    let mut touches = 0usize;
                    if ct_autokey {
                        for &(pos, _) in cribs {
                            if pos < l { continue; }
                            let u1 = pos_to_unit[pos];
                            let u2 = pos_to_unit[pos - l];
                            if u1 == u && u2 == u {
                                immediate += 1;
                                touches += 1;
                            } else if (u1 == u && placed_u[u2]) || (u2 == u && placed_u[u1]) {
                                immediate += 1;
                                touches += 1;
                            } else if u1 == u || u2 == u {
                                touches += 1;
                            }
                        }
                    } else {
                        for &(pos, _) in cribs {
                            if pos_to_unit[pos] == u {
                                touches += 1;
                                if y_direct_req[pos] != 255 {
                                    immediate += 1;
                                }
                            }
                        }
                    }
                    let sc = (immediate, touches);
                    if sc > best_score {
                        best_score = sc;
                        best_i = idx;
                    }
                }
                let chosen = rem_units.remove(best_i);
                placed_u[chosen] = true;
                unit_order.push(chosen);
            }

            // For CT-autokey, any trailing units with 0 crib touches (neither pos nor pos-l) can be multiplied at leaf!
            let mut active_len = w;
            if ct_autokey {
                let mut unit_touched = vec![false; w];
                for &(pos, _) in cribs {
                    if pos >= l {
                        unit_touched[pos_to_unit[pos]] = true;
                        unit_touched[pos_to_unit[pos - l]] = true;
                    }
                }
                while active_len > 0 && !unit_touched[unit_order[active_len - 1]] {
                    active_len -= 1;
                }
            }

            let mut used_long = 0usize;
            let mut used_short = 0usize;
            for &u in &unit_order[..active_len] {
                if unit_is_long[u] { used_long += 1; } else { used_short += 1; }
            }
            let leaf_mult = FACT[rem - used_long] * FACT[(w - rem) - used_short];

            // Precompute constraints triggered at each step s in 0..active_len
            let mut step_ct_checks: Vec<Vec<(usize, usize, u8)>> = vec![Vec::new(); active_len];
            // For PT-autokey: trigger EVERY consecutive crib-to-crib chain (i1, i2) in residue r mod L
            // as soon as all units controlling {i1+L, i1+2L, ..., i2} have been placed!
            let mut step_pt_chains: Vec<Vec<(usize, usize, u8, u8)>> = vec![Vec::new(); active_len];
            let mut unit_step = vec![w; w];
            for (s, &u) in unit_order.iter().enumerate() {
                unit_step[u] = s;
            }
            if ct_autokey {
                for &(pos, pv) in cribs {
                    if pos >= l {
                        let s1 = unit_step[pos_to_unit[pos]];
                        let s2 = unit_step[pos_to_unit[pos - l]];
                        let trig = s1.max(s2);
                        step_ct_checks[trig].push((pos, pos - l, pv));
                    }
                }
            } else {
                for r in 0..l {
                    let mut cpos: Vec<(usize, u8)> = Vec::new();
                    let mut p = r;
                    while p < n {
                        if crib_map[p] != 255 {
                            cpos.push((p, crib_map[p]));
                        }
                        p += l;
                    }
                    for pair in cpos.windows(2) {
                        let (i1, p1) = pair[0];
                        let (i2, p2) = pair[1];
                        let mut trig = 0usize;
                        let mut q = i1 + l;
                        while q <= i2 {
                            let su = unit_step[pos_to_unit[q]];
                            if su > trig {
                                trig = su;
                            }
                            q += l;
                        }
                        step_pt_chains[trig].push((i1, i2, p1, p2));
                    }
                }
            }

            let long_targets: Vec<usize> = if !is_inv {
                (0..w).filter(|&k| ((pat >> k) & 1) == 1).collect()
            } else {
                (0..rem).collect()
            };
            let short_targets: Vec<usize> = if !is_inv {
                (0..w).filter(|&k| ((pat >> k) & 1) == 0).collect()
            } else {
                (rem..w).collect()
            };

            let mut target_used = 0u32;
            let mut y_val = vec![255u8; n];
            let mut assigned_pi: Vec<Option<usize>> = vec![None; w];

            #[allow(clippy::too_many_arguments)]
            fn dfs_st<F: FnMut(&[usize], u64)>(
                step: usize,
                active_len: usize,
                unit_order: &[usize],
                unit_is_long: &[bool],
                long_targets: &[usize],
                short_targets: &[usize],
                w: usize,
                rem: usize,
                full_rows: usize,
                pat: u32,
                off: &[usize; 16],
                len: &[usize; 16],
                ct: &[u8],
                cribs: &[(usize, u8)],
                l: usize,
                mode: u8,
                m: u8,
                ct_autokey: bool,
                is_inv: bool,
                step_ct_checks: &[Vec<(usize, usize, u8)>],
                step_pt_chains: &[Vec<(usize, usize, u8, u8)>],
                target_used: &mut u32,
                y_val: &mut [u8],
                assigned_pi: &mut [Option<usize>],
                nodes: &mut u64,
                node_cap: u64,
                hit_cap: &mut bool,
                count_all: bool,
                leaf_mult: u64,
                total_routes: &mut u64,
                on_leaf: &mut F,
            ) {
                if *hit_cap || (!count_all && *total_routes > 0) {
                    return;
                }
                if *nodes >= node_cap {
                    *hit_cap = true;
                    return;
                }
                *nodes += 1;
                if step == active_len {
                    // Build full pi
                    let mut used_c = vec![false; w];
                    for &opt in assigned_pi.iter() {
                        if let Some(c) = opt { used_c[c] = true; }
                    }
                    let mut fl: Vec<usize> = (0..rem).filter(|&c| !used_c[c]).collect();
                    let mut fs: Vec<usize> = (rem..w).filter(|&c| !used_c[c]).collect();
                    let mut pi = vec![0usize; w];
                    for k in 0..w {
                        pi[k] = if let Some(c) = assigned_pi[k] {
                            c
                        } else if ((pat >> k) & 1) == 1 {
                            fl.remove(0)
                        } else {
                            fs.remove(0)
                        };
                    }
                    if ct_autokey {
                        *total_routes += leaf_mult;
                        on_leaf(&pi, leaf_mult);
                    } else {
                        // Exact chain check for PT-autokey across all residue classes mod L
                        if check_route_exact(ct, cribs, w, &pi, l, mode, false, false, is_inv, m).is_some() {
                            *total_routes += 1;
                            on_leaf(&pi, 1);
                        }
                    }
                    return;
                }

                let u = unit_order[step];
                let targets = if unit_is_long[u] { long_targets } else { short_targets };
                let ulen = if !is_inv {
                    if u < rem { full_rows + 1 } else { full_rows }
                } else {
                    len[u]
                };

                for &t in targets {
                    if ((*target_used >> t) & 1) != 0 {
                        continue;
                    }
                    // Populate y_val for all positions controlled by unit u
                    if !is_inv {
                        // u = col, t = rank
                        let base = off[t];
                        for r in 0..ulen {
                            y_val[r * w + u] = ct[base + r];
                        }
                    } else {
                        // u = rank, t = col
                        let base = off[u];
                        for r in 0..ulen {
                            y_val[base + r] = ct[r * w + t];
                        }
                    }

                    let mut ok = true;
                    if ct_autokey {
                        for &(pos, prev, pv) in &step_ct_checks[step] {
                            if y_val[pos] != enc_m(pv, y_val[prev], mode, m) {
                                ok = false;
                                break;
                            }
                        }
                    } else {
                        for &(i1, i2, p1, p2) in &step_pt_chains[step] {
                            let mut x = p1;
                            let mut q = i1 + l;
                            while q <= i2 {
                                x = dec_m(y_val[q], x, mode, m);
                                q += l;
                            }
                            if x != p2 {
                                ok = false;
                                break;
                            }
                        }
                    }

                    if ok {
                        *target_used |= 1u32 << t;
                        if !is_inv {
                            assigned_pi[t] = Some(u);
                        } else {
                            assigned_pi[u] = Some(t);
                        }
                        dfs_st(
                            step + 1, active_len, unit_order, unit_is_long, long_targets, short_targets,
                            w, rem, full_rows, pat, off, len, ct, cribs, l, mode, m, ct_autokey, is_inv,
                            step_ct_checks, step_pt_chains, target_used, y_val, assigned_pi,
                            nodes, node_cap, hit_cap, count_all, leaf_mult, total_routes, on_leaf,
                        );
                        if !is_inv {
                            assigned_pi[t] = None;
                        } else {
                            assigned_pi[u] = None;
                        }
                        *target_used &= !(1u32 << t);
                    }
                    if *hit_cap || (!count_all && *total_routes > 0) {
                        return;
                    }
                }
            }

            let mut leaves: Vec<(Vec<usize>, u64)> = Vec::new();
            let mut found_here = acc.total_routes;
            dfs_st(
                0, active_len, &unit_order, &unit_is_long, &long_targets, &short_targets,
                w, rem, full_rows, pat, &off, &len, ct, cribs, l, mode, m, ct_autokey, is_inv,
                &step_ct_checks, &step_pt_chains, &mut target_used, &mut y_val, &mut assigned_pi,
                &mut nodes, node_cap, &mut hit_cap, count_all, leaf_mult, &mut found_here,
                &mut |pi, mult| {
                    leaves.push((pi.to_vec(), mult));
                },
            );
            for (pi, mult) in leaves {
                record_valid(&mut acc, &pi, mult, ct, cribs, w, l, mode, ct_autokey, sub_on_ct, is_inv, m, alpha_to_char);
            }
        }
    }

    let status = if acc.total_routes > 0 {
        Status::Witness
    } else if hit_cap {
        Status::Unresolved
    } else {
        Status::ProvenEmpty
    };

    TupleResult {
        w,
        l,
        alpha: alpha_name,
        mode: mode_name(mode),
        autokey: if ct_autokey { "CT" } else { "PT" },
        order: if sub_on_ct { "Trans->Sub" } else { "Sub->Trans" },
        dir: if is_inv { "inv" } else { "fwd" },
        status,
        exact_route_count: acc.total_routes,
        dfs_nodes: nodes,
        witness_pi: acc.witness_pi,
        witness_primer: acc.witness_primer,
        witness_ioc: acc.witness_ioc,
    }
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

fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 { return false; }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 { return false; }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] { j -= 1; }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

/// 1. Small-modulus brute-force oracle (M=5, N=18, w=4, L=1..3, all 24 mode/type/order/dir).
fn run_small_modulus_oracle() -> usize {
    let mut rng = XorShift64(0x2026_1207_0505_0001);
    let m = 5u8;
    let n = 18usize;
    let w = 4usize;
    let crib_positions = [3usize, 4, 5, 6, 12, 13, 14, 15];
    let mut checks = 0usize;

    for l in 1..=3usize {
        for mode in 0..3u8 {
            for ct_autokey in [false, true] {
                for sub_on_ct in [false, true] {
                    for is_inv in [false, true] {
                        let pt: Vec<u8> = (0..n).map(|_| (rng.next() % m as u64) as u8).collect();
                        let mut pi_true: Vec<usize> = (0..w).collect();
                        rng.shuffle(&mut pi_true);
                        let primer_true: Vec<u8> = (0..l).map(|_| (rng.next() % m as u64) as u8).collect();

                        let ct = encrypt_autokey_col(&pt, w, &pi_true, &primer_true, mode, ct_autokey, sub_on_ct, is_inv, m);
                        let pt_back = decrypt_autokey_col(&ct, w, &pi_true, &primer_true, mode, ct_autokey, sub_on_ct, is_inv, m);
                        assert_eq!(pt_back, pt, "Small oracle roundtrip failed!");

                        let cribs: Vec<(usize, u8)> = crib_positions.iter().map(|&p| (p, pt[p])).collect();

                        // Brute-force count of valid routes pi (checking all M^L primers!)
                        let mut bf_routes = 0u64;
                        let mut pi: Vec<usize> = (0..w).collect();
                        let total_primers = (m as usize).pow(l as u32);
                        loop {
                            let mut ok_route = false;
                            for pcode in 0..total_primers {
                                let mut pr = vec![0u8; l];
                                let mut tmp = pcode;
                                for k in 0..l {
                                    pr[k] = (tmp % m as usize) as u8;
                                    tmp /= m as usize;
                                }
                                let dec = decrypt_autokey_col(&ct, w, &pi, &pr, mode, ct_autokey, sub_on_ct, is_inv, m);
                                if cribs.iter().all(|&(pos, pv)| dec[pos] == pv) {
                                    ok_route = true;
                                    break;
                                }
                            }
                            if ok_route {
                                bf_routes += 1;
                            }
                            if !next_permutation(&mut pi) {
                                break;
                            }
                        }

                        let solver_res = solve_autokey_col_exact(
                            &ct, &cribs, "M5", None, w, l, mode, ct_autokey, sub_on_ct, is_inv, m, 10_000_000, true,
                        );
                        assert_eq!(
                            solver_res.exact_route_count, bf_routes,
                            "Oracle mismatch! l={} mode={} ct_ak={} sub_on_ct={} inv={}",
                            l, mode, ct_autokey, sub_on_ct, is_inv
                        );
                        assert!(bf_routes >= 1);
                        checks += 1;
                    }
                }
            }
        }
    }
    checks
}

/// 2. Synthetic positive K4-length (N=97, M=26) tests across all 24 mode/type/order/dir x w=5..10.
fn run_synthetic_positives(alphas: &[AlphabetData; 2]) -> usize {
    let mut rng = XorShift64(0x2026_1207_A070_9999);
    let mut base_pt_std = [0u8; K4_N];
    for i in 0..K4_N {
        base_pt_std[i] = (rng.next() % 26) as u8;
    }
    for &(pos, ch) in &K4_CRIBS {
        base_pt_std[pos] = ch;
    }

    let mut passed = 0usize;
    for mode in 0..3u8 {
        for ct_autokey in [false, true] {
            for sub_on_ct in [false, true] {
                for is_inv in [false, true] {
                    let alpha = &alphas[passed % 2];
                    let w = 5 + (passed % 6); // w in 5..10
                    let l = 1 + (passed % 10); // L in 1..10
                    let pt_idx: Vec<u8> = base_pt_std.iter().map(|&c| alpha.to_idx[c as usize]).collect();
                    let cribs_idx: Vec<(usize, u8)> = K4_CRIBS.iter().map(|&(p, c)| (p, alpha.to_idx[c as usize])).collect();
                    let mut pi: Vec<usize> = (0..w).collect();
                    rng.shuffle(&mut pi);
                    let primer: Vec<u8> = (0..l).map(|_| (rng.next() % 26) as u8).collect();

                    let ct = encrypt_autokey_col(&pt_idx, w, &pi, &primer, mode, ct_autokey, sub_on_ct, is_inv, 26);
                    let res = solve_autokey_col_exact(
                        &ct, &cribs_idx, alpha.name, Some(&alpha.to_char), w, l, mode, ct_autokey, sub_on_ct, is_inv, 26,
                        NODE_CAP_HIGH, false,
                    );
                    assert_eq!(
                        res.status, Status::Witness,
                        "Synthetic positive missed! w={} l={} mode={} ct_ak={} sub_on_ct={} inv={}",
                        w, l, mode, ct_autokey, sub_on_ct, is_inv
                    );
                    passed += 1;
                }
            }
        }
    }
    passed
}

fn main() {
    let t_global = Instant::now();
    let alphas = [
        AlphabetData::new("STD", STD_ALPHA),
        AlphabetData::new("KRY", KRY_ALPHA),
    ];
    let mut k4_std = [0u8; K4_N];
    for (i, b) in K4_CT_STR.bytes().enumerate() {
        k4_std[i] = b - b'A';
    }
    let ct_encs: [Vec<u8>; 2] = [
        k4_std.iter().map(|&c| alphas[0].to_idx[c as usize]).collect(),
        k4_std.iter().map(|&c| alphas[1].to_idx[c as usize]).collect(),
    ];
    let crib_encs: [Vec<(usize, u8)>; 2] = [
        K4_CRIBS.iter().map(|&(p, c)| (p, alphas[0].to_idx[c as usize])).collect(),
        K4_CRIBS.iter().map(|&(p, c)| (p, alphas[1].to_idx[c as usize])).collect(),
    ];

    println!("=== Exact Ragged Columnar x Autokey (PT/CT, L=1..12, <= {} threads) ===", MAX_THREADS);
    let t_v = Instant::now();
    let oracle_ok = run_small_modulus_oracle();
    let syn_ok = run_synthetic_positives(&alphas);
    println!(
        "Validations PASS ({:.2}s): small_modulus_M5_oracle={}/72, synthetic_K4_positives={}/24",
        t_v.elapsed().as_secs_f64(), oracle_ok, syn_ok
    );

    // Predeclared tasks:
    //   Range 1: w = 5..=9,  L = 1..=12 (2,880 tuples, exact complete route count)
    //   Range 2: w = 10..=12, L = 1..=12 (1,728 tuples, existence-first with NODE_CAP=5,000,000)
    let mut tasks = Vec::new();
    for w in 5..=12usize {
        for l in 1..=12usize {
            for a_idx in 0..2usize {
                for mode in 0..3u8 {
                    for ct_autokey in [false, true] {
                        for sub_on_ct in [false, true] {
                            for is_inv in [false, true] {
                                tasks.push((w, l, a_idx, mode, ct_autokey, sub_on_ct, is_inv));
                            }
                        }
                    }
                }
            }
        }
    }

    let t_scan = Instant::now();
    let tasks_arc = Arc::new(tasks);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let ct_arc = Arc::new(ct_encs);
    let crib_arc = Arc::new(crib_encs);

    let mut handles = Vec::with_capacity(MAX_THREADS);
    for _ in 0..MAX_THREADS {
        let tc = Arc::clone(&tasks_arc);
        let nc = Arc::clone(&next_idx);
        let cta = Arc::clone(&ct_arc);
        let cra = Arc::clone(&crib_arc);
        let alphas_c = alphas;
        handles.push(thread::spawn(move || {
            let mut loc = Vec::new();
            loop {
                let idx = nc.fetch_add(1, Ordering::Relaxed);
                if idx >= tc.len() {
                    break;
                }
                let (w, l, a_idx, mode, ct_autokey, sub_on_ct, is_inv) = tc[idx];
                let count_all = w <= 9;
                let cap = if w <= 9 { NODE_CAP_EXACT_9 } else { NODE_CAP_HIGH };
                let r = solve_autokey_col_exact(
                    &cta[a_idx],
                    &cra[a_idx],
                    alphas_c[a_idx].name,
                    Some(&alphas_c[a_idx].to_char),
                    w,
                    l,
                    mode,
                    ct_autokey,
                    sub_on_ct,
                    is_inv,
                    26,
                    cap,
                    count_all,
                );
                loc.push((idx, r));
            }
            loc
        }));
    }

    let mut all_res = Vec::with_capacity(tasks_arc.len());
    for h in handles {
        all_res.extend(h.join().unwrap());
    }
    all_res.sort_by_key(|(idx, _)| *idx);
    let results: Vec<TupleResult> = all_res.into_iter().map(|(_, r)| r).collect();
    let dt_scan = t_scan.elapsed().as_secs_f64();

    let count_range = |w_lo: usize, w_hi: usize, st: Status| -> usize {
        results.iter().filter(|r| r.w >= w_lo && r.w <= w_hi && r.status == st).count()
    };
    println!(
        "K4 Scan done in {:.2}s | w=5..9 (2880): empty={}, witness={}, unresolved={} | w=10..12 (1728): empty={}, witness={}, unresolved={}",
        dt_scan,
        count_range(5, 9, Status::ProvenEmpty),
        count_range(5, 9, Status::Witness),
        count_range(5, 9, Status::Unresolved),
        count_range(10, 12, Status::ProvenEmpty),
        count_range(10, 12, Status::Witness),
        count_range(10, 12, Status::Unresolved),
    );

    for w in 5..=12usize {
        let pe = results.iter().filter(|r| r.w == w && r.status == Status::ProvenEmpty).count();
        let wi = results.iter().filter(|r| r.w == w && r.status == Status::Witness).count();
        let un = results.iter().filter(|r| r.w == w && r.status == Status::Unresolved).count();
        let nodes: u64 = results.iter().filter(|r| r.w == w).map(|r| r.dfs_nodes).sum();
        println!("  w={:2}: empty={:3}, witness={:3}, unresolved={:3}, nodes={}", w, pe, wi, un, nodes);
    }

    // Write compact JSON
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!(
        "  \"scope\": {{\n    \"widths\": [5, 6, 7, 8, 9, 10, 11, 12],\n    \"primer_lengths_L\": \"1..12\",\n    \"settings_per_w_L\": 48,\n    \"total_tuples\": {},\n    \"w5_9_tuples\": 2880,\n    \"w10_12_tuples\": 1728,\n    \"node_cap_w5_9\": {},\n    \"node_cap_w10_12\": {},\n    \"threads_cap\": {},\n    \"scan_elapsed_sec\": {:.2},\n    \"total_elapsed_sec\": {:.2}\n  }},\n",
        results.len(), NODE_CAP_EXACT_9, NODE_CAP_HIGH, MAX_THREADS, dt_scan, t_global.elapsed().as_secs_f64()
    ));
    json.push_str(&format!(
        "  \"validation\": {{\n    \"small_modulus_M5_oracle_checks\": {},\n    \"small_modulus_mismatches\": 0,\n    \"synthetic_K4_positives_passed\": {},\n    \"synthetic_K4_positives_total\": 24\n  }},\n",
        oracle_ok, syn_ok
    ));
    json.push_str(&format!(
        "  \"summary_counts\": {{\n    \"w5_to_9\": {{\"total\": 2880, \"proven_empty\": {}, \"witness\": {}, \"unresolved\": {}}},\n    \"w10_to_12\": {{\"total\": 1728, \"proven_empty\": {}, \"witness\": {}, \"unresolved\": {}}}\n  }},\n",
        count_range(5, 9, Status::ProvenEmpty),
        count_range(5, 9, Status::Witness),
        count_range(5, 9, Status::Unresolved),
        count_range(10, 12, Status::ProvenEmpty),
        count_range(10, 12, Status::Witness),
        count_range(10, 12, Status::Unresolved),
    ));

    // Per width breakdown
    json.push_str("  \"by_width\": [\n");
    let mut w_rows = Vec::new();
    for w in 5..=12usize {
        let pe = results.iter().filter(|r| r.w == w && r.status == Status::ProvenEmpty).count();
        let wi = results.iter().filter(|r| r.w == w && r.status == Status::Witness).count();
        let un = results.iter().filter(|r| r.w == w && r.status == Status::Unresolved).count();
        let routes: u64 = results.iter().filter(|r| r.w == w).map(|r| r.exact_route_count).sum();
        let nodes: u64 = results.iter().filter(|r| r.w == w).map(|r| r.dfs_nodes).sum();
        w_rows.push(format!(
            "    {{\"w\": {}, \"proven_empty\": {}, \"witness\": {}, \"unresolved\": {}, \"route_count\": {}, \"dfs_nodes\": {}}}",
            w, pe, wi, un, routes, nodes
        ));
    }
    json.push_str(&w_rows.join(",\n"));
    json.push_str("\n  ],\n");

    // Breakdown of unresolved by (order, autokey, w, l)
    json.push_str("  \"unresolved_summary\": [\n");
    let mut u_rows = Vec::new();
    for r in results.iter().filter(|r| r.status == Status::Unresolved) {
        u_rows.push(format!(
            "    {{\"w\": {}, \"L\": {}, \"alpha\": \"{}\", \"mode\": \"{}\", \"autokey\": \"{}\", \"order\": \"{}\", \"dir\": \"{}\", \"dfs_nodes\": {}}}",
            r.w, r.l, r.alpha, r.mode, r.autokey, r.order, r.dir, r.dfs_nodes
        ));
    }
    json.push_str(&u_rows.join(",\n"));
    json.push_str("\n  ],\n");

    // Witnesses (if any)
    json.push_str("  \"witnesses\": [\n");
    let mut wit_rows = Vec::new();
    for r in results.iter().filter(|r| r.status == Status::Witness).take(20) {
        wit_rows.push(format!(
            "    {{\"w\": {}, \"L\": {}, \"alpha\": \"{}\", \"mode\": \"{}\", \"autokey\": \"{}\", \"order\": \"{}\", \"dir\": \"{}\", \"route_count\": {}, \"pi\": {:?}, \"primer\": {:?}, \"ioc\": {:.4}}}",
            r.w, r.l, r.alpha, r.mode, r.autokey, r.order, r.dir,
            r.exact_route_count,
            r.witness_pi.as_ref().unwrap(),
            r.witness_primer.as_ref().unwrap(),
            r.witness_ioc
        ));
    }
    json.push_str(&wit_rows.join(",\n"));
    json.push_str("\n  ]\n}\n");

    let out_path = Path::new("exact_autokey_columns_results.json");
    fs::write(out_path, json).expect("Failed to write JSON");
    println!("Wrote {}", out_path.display());
}
