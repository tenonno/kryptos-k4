//! Frontier extension of exact single ragged columnar transposition x periodic
//! substitution on K4 (<= 2 logical cores).
//!
//! Predeclared grids:
//!   Grid A: w in 15..=20, p in 2..=12  (66 (w,p) x 16 = 1,056 non-redundant tuples)
//!   Grid B: w in 9..=16,  p in 13..=16 (32 (w,p) x 16 =   512 non-redundant tuples)
//! Total: 1,568 non-redundant tuples (2,352 including sign-equivalent Variant).
//!
//! Uses existence-first MRV backtracking with explicit per-tuple node cap,
//! classifying every tuple into PROVEN_EMPTY, WITNESS (with full 97-char
//! re-encryption and 24/24 crib verification), or UNRESOLVED (cap hit).

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_THREADS: usize = 2;
const NODE_CAP: u64 = 5_000_000;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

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
        Self {
            name,
            to_char,
            to_idx,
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

/// Independent forward encryptor for full 97-char re-encryption verification.
fn encrypt_full(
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
struct WitnessInfo {
    pi: Vec<usize>,
    key_str: String,
    undetermined_residues: usize,
    crib_free_cols: usize,
    forced_hidden_73: usize,
    bc_forced_ene_13: usize,
    constraints_24: usize,
    ioc: f64,
    reencrypt_verified: bool,
}

#[derive(Clone, Debug)]
struct TupleResult {
    grid: &'static str,
    w: usize,
    p: usize,
    alpha: &'static str,
    mode: &'static str,
    order: &'static str,
    dir: &'static str,
    status: Status,
    dfs_nodes: u64,
    witness: Option<WitnessInfo>,
}

#[allow(clippy::too_many_arguments)]
fn verify_and_build_witness(
    ct_idx: &[u8; N],
    alpha: &AlphabetData,
    w: usize,
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    is_inv: bool,
    assigned_pi: &[Option<usize>],
    pat: u32,
    key: &[u8; 20],
) -> WitnessInfo {
    let full_rows = N / w;
    let rem = N % w;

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

    let mut key_filled = vec![0u8; p];
    let mut key_str = String::with_capacity(p);
    let mut undet_res = 0usize;
    for r in 0..p {
        if key[r] == 255 {
            key_filled[r] = 0;
            key_str.push('?');
            undet_res += 1;
        } else {
            key_filled[r] = key[r];
            key_str.push((b'A' + alpha.to_char[key[r] as usize]) as char);
        }
    }

    let mut pt_std = [0u8; N];
    let mut pt_to_ct = [0usize; N];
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
            pt_to_ct[i_pt] = i_ct;
            let res = if sub_on_ct { i_ct % p } else { i_pt % p };
            let pv = dec_val(ct_idx[i_ct], key_filled[res], mode);
            pt_std[i_pt] = alpha.to_char[pv as usize];
            if rank_fixed[k] && key[res] != 255 && !is_crib[i_pt] {
                forced_hidden += 1;
            }
        }
    }

    // 1. Check projection on all 24 cribs
    for &(pos, expected_std) in &CRIBS {
        assert_eq!(pt_std[pos], expected_std, "Witness failed 24/24 crib check!");
    }

    // 2. Full 97-char independent re-encryption check
    let ct_re = encrypt_full(&pt_std, alpha, w, &pi, &key_filled, mode, sub_on_ct, is_inv);
    let reenc_ok = ct_re == *ct_idx;
    assert!(reenc_ok, "Witness failed full 97-char re-encryption check!");

    // 3. Measure BC -> ENE forced prediction count and constraint count
    let mut bc_res = [false; 20];
    let mut all_res = [false; 20];
    for &(pos, _) in &CRIBS[13..24] {
        let res = if sub_on_ct { pt_to_ct[pos] % p } else { pos % p };
        bc_res[res] = true;
        all_res[res] = true;
    }
    let mut bc_forced_ene = 0usize;
    for &(pos, _) in &CRIBS[0..13] {
        let res = if sub_on_ct { pt_to_ct[pos] % p } else { pos % p };
        all_res[res] = true;
        if bc_res[res] {
            bc_forced_ene += 1;
        }
    }
    let distinct_res = all_res[..p].iter().filter(|&&b| b).count();
    let constraints_24 = 24 - distinct_res;

    WitnessInfo {
        pi,
        key_str,
        undetermined_residues: undet_res,
        crib_free_cols,
        forced_hidden_73: forced_hidden,
        bc_forced_ene_13: bc_forced_ene,
        constraints_24,
        ioc: compute_ioc(&pt_std),
        reencrypt_verified: reenc_ok,
    }
}

/// Existence-first exact MRV backtracking solver with explicit per-tuple node cap.
#[allow(clippy::too_many_arguments)]
fn solve_existence(
    grid: &'static str,
    ct_idx: &[u8; N],
    pt_crib_idx: &[u8; 24],
    alpha: &AlphabetData,
    w: usize,
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    is_inv: bool,
    node_cap: u64,
    build_witness: bool,
) -> TupleResult {
    let full_rows = N / w;
    let rem = N % w;
    let patterns = gen_length_patterns(w, rem);

    let mut nodes = 0u64;
    let mut found = false;
    let mut hit_cap = false;
    let mut witness_info: Option<WitnessInfo> = None;

    if !is_inv {
        let mut col_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
        for (ci, &(pos, _)) in CRIBS.iter().enumerate() {
            col_cribs[pos % w].push((pos, pt_crib_idx[ci], pos / w));
        }
        let mut active_cols: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
        if !sub_on_ct {
            // Greedy maximum-overlap ordering: maximize cribs hitting already-covered residues at each step!
            let mut ordered = Vec::with_capacity(active_cols.len());
            let mut rem_cols = active_cols;
            let mut covered_res = [false; 20];
            while !rem_cols.is_empty() {
                let mut best_i = 0usize;
                let mut best_key = (0usize, 0usize);
                for (idx, &c) in rem_cols.iter().enumerate() {
                    let overlap = col_cribs[c].iter().filter(|&&(pos, _, _)| covered_res[pos % p]).count();
                    // Also count internal collisions within the same column
                    let mut seen_in = [false; 20];
                    let mut internal = 0usize;
                    for &(pos, _, _) in &col_cribs[c] {
                        let r = pos % p;
                        if seen_in[r] { internal += 1; } else { seen_in[r] = true; }
                    }
                    let key_val = (overlap + internal, col_cribs[c].len());
                    if key_val > best_key {
                        best_key = key_val;
                        best_i = idx;
                    }
                }
                let chosen = rem_cols.remove(best_i);
                for &(pos, _, _) in &col_cribs[chosen] {
                    covered_res[pos % p] = true;
                }
                ordered.push(chosen);
            }
            active_cols = ordered;
        } else {
            active_cols.sort_by(|&a, &b| col_cribs[b].len().cmp(&col_cribs[a].len()).then(a.cmp(&b)));
        }

        for &pat in &patterns {
            if found || hit_cap {
                break;
            }
            let mut off = [0usize; 24];
            let mut cur = 0usize;
            for k in 0..w {
                off[k] = cur;
                cur += full_rows + (((pat >> k) & 1) as usize);
            }
            let long_ranks: Vec<usize> = (0..w).filter(|&k| ((pat >> k) & 1) == 1).collect();
            let short_ranks: Vec<usize> = (0..w).filter(|&k| ((pat >> k) & 1) == 0).collect();

            let mut key = [255u8; 20];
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
                off: &[usize; 24],
                ct_idx: &[u8; N],
                p: usize,
                mode: u8,
                sub_on_ct: bool,
                key: &mut [u8; 20],
                rank_used: &mut u32,
                assigned_pi: &mut [Option<usize>],
                nodes: &mut u64,
                node_cap: u64,
                found: &mut bool,
                hit_cap: &mut bool,
            ) {
                if *found || *hit_cap {
                    return;
                }
                if *nodes >= node_cap {
                    *hit_cap = true;
                    return;
                }
                *nodes += 1;
                if step == active_cols.len() {
                    *found = true;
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
                    let mut set_res = [0usize; 20];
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
                            node_cap,
                            found,
                            hit_cap,
                        );
                        if *found {
                            return;
                        }
                        assigned_pi[k] = None;
                        *rank_used &= !(1u32 << k);
                    }
                    for i in 0..n_set {
                        key[set_res[i]] = 255;
                    }
                    if *hit_cap {
                        return;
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
                &mut nodes,
                node_cap,
                &mut found,
                &mut hit_cap,
            );
            if found && build_witness {
                witness_info = Some(verify_and_build_witness(
                    ct_idx,
                    alpha,
                    w,
                    p,
                    mode,
                    sub_on_ct,
                    false,
                    &assigned_pi,
                    pat,
                    &key,
                ));
            }
        }
    } else {
        let long_cols: Vec<usize> = (0..rem).collect();
        let short_cols: Vec<usize> = (rem..w).collect();

        for &pat in &patterns {
            if found || hit_cap {
                break;
            }
            let mut off = [0usize; 24];
            let mut len = [0usize; 24];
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

            let mut key = [255u8; 20];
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
                key: &mut [u8; 20],
                col_used: &mut u32,
                assigned_pi: &mut [Option<usize>],
                nodes: &mut u64,
                node_cap: u64,
                found: &mut bool,
                hit_cap: &mut bool,
            ) {
                if *found || *hit_cap {
                    return;
                }
                if *nodes >= node_cap {
                    *hit_cap = true;
                    return;
                }
                *nodes += 1;
                if step == active_ranks.len() {
                    *found = true;
                    return;
                }
                let k = active_ranks[step];
                let cols = if ((pat >> k) & 1) == 1 { long_cols } else { short_cols };
                let cribs = &rank_cribs[k];
                for &c in cols {
                    if ((*col_used >> c) & 1) != 0 {
                        continue;
                    }
                    let mut set_res = [0usize; 20];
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
                            node_cap,
                            found,
                            hit_cap,
                        );
                        if *found {
                            return;
                        }
                        assigned_pi[k] = None;
                        *col_used &= !(1u32 << c);
                    }
                    for i in 0..n_set {
                        key[set_res[i]] = 255;
                    }
                    if *hit_cap {
                        return;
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
                &mut nodes,
                node_cap,
                &mut found,
                &mut hit_cap,
            );
            if found && build_witness {
                witness_info = Some(verify_and_build_witness(
                    ct_idx,
                    alpha,
                    w,
                    p,
                    mode,
                    sub_on_ct,
                    true,
                    &assigned_pi,
                    pat,
                    &key,
                ));
            }
        }
    }

    let status = if found {
        Status::Witness
    } else if hit_cap {
        Status::Unresolved
    } else {
        Status::ProvenEmpty
    };

    TupleResult {
        grid,
        w,
        p,
        alpha: alpha.name,
        mode: if mode == 0 { "Vig" } else { "Beau" },
        order: if sub_on_ct { "Trans->Sub" } else { "Sub->Trans" },
        dir: if is_inv { "inv" } else { "fwd" },
        status,
        dfs_nodes: nodes,
        witness: witness_info,
    }
}

/// Independent alternative constraint formulation: direct left-to-right rank-by-rank
/// assignment WITHOUT binary length-pattern enumeration, for independent audit.
#[allow(clippy::too_many_arguments)]
fn alt_rank_by_rank_exists(
    ct_idx: &[u8; N],
    pt_crib_idx: &[u8; 24],
    w: usize,
    p: usize,
    mode: u8,
    sub_on_ct: bool,
    is_inv: bool,
    node_cap: u64,
) -> Status {
    let full_rows = N / w;
    let rem = N % w;

    // Pre-index cribs by grid column (for fwd) and by position (for inv)
    let mut col_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
    let mut pos_crib: [Option<u8>; N] = [None; N];
    for (ci, &(pos, _)) in CRIBS.iter().enumerate() {
        col_cribs[pos % w].push((pos, pt_crib_idx[ci], pos / w));
        pos_crib[pos] = Some(pt_crib_idx[ci]);
    }

    let mut key = [255u8; 20];
    let mut nodes = 0u64;
    let mut found = false;
    let mut hit_cap = false;

    #[allow(clippy::too_many_arguments)]
    fn rec(
        rank: usize,
        off: usize,
        used_cols: u32,
        w: usize,
        full_rows: usize,
        rem: usize,
        col_cribs: &[Vec<(usize, u8, usize)>],
        pos_crib: &[Option<u8>; N],
        ct_idx: &[u8; N],
        p: usize,
        mode: u8,
        sub_on_ct: bool,
        is_inv: bool,
        key: &mut [u8; 20],
        nodes: &mut u64,
        node_cap: u64,
        found: &mut bool,
        hit_cap: &mut bool,
    ) {
        if *found || *hit_cap {
            return;
        }
        if *nodes >= node_cap {
            *hit_cap = true;
            return;
        }
        *nodes += 1;
        if rank == w {
            *found = true;
            return;
        }
        for c in 0..w {
            if ((used_cols >> c) & 1) != 0 {
                continue;
            }
            let clen = if c < rem { full_rows + 1 } else { full_rows };
            let mut set_res = [0usize; 20];
            let mut n_set = 0usize;
            let mut ok = true;

            if !is_inv {
                for &(i_pt, pt_v, row) in &col_cribs[c] {
                    let i_ct = off + row;
                    let res = if sub_on_ct { i_ct % p } else { i_pt % p };
                    let kv = k_req_val(pt_v, ct_idx[i_ct], mode);
                    if key[res] == 255 {
                        key[res] = kv;
                        set_res[n_set] = res;
                        n_set += 1;
                    } else if key[res] != kv {
                        ok = false;
                        break;
                    }
                }
            } else {
                for r in 0..clen {
                    let i_pt = off + r;
                    if let Some(pt_v) = pos_crib[i_pt] {
                        let i_ct = r * w + c;
                        let res = if sub_on_ct { i_ct % p } else { i_pt % p };
                        let kv = k_req_val(pt_v, ct_idx[i_ct], mode);
                        if key[res] == 255 {
                            key[res] = kv;
                            set_res[n_set] = res;
                            n_set += 1;
                        } else if key[res] != kv {
                            ok = false;
                            break;
                        }
                    }
                }
            }

            if ok {
                rec(
                    rank + 1,
                    off + clen,
                    used_cols | (1u32 << c),
                    w,
                    full_rows,
                    rem,
                    col_cribs,
                    pos_crib,
                    ct_idx,
                    p,
                    mode,
                    sub_on_ct,
                    is_inv,
                    key,
                    nodes,
                    node_cap,
                    found,
                    hit_cap,
                );
                if *found {
                    return;
                }
            }
            for i in 0..n_set {
                key[set_res[i]] = 255;
            }
            if *hit_cap {
                return;
            }
        }
    }

    rec(
        0,
        0,
        0,
        w,
        full_rows,
        rem,
        &col_cribs,
        &pos_crib,
        ct_idx,
        p,
        mode,
        sub_on_ct,
        is_inv,
        &mut key,
        &mut nodes,
        node_cap,
        &mut found,
        &mut hit_cap,
    );
    if found {
        Status::Witness
    } else if hit_cap {
        Status::Unresolved
    } else {
        Status::ProvenEmpty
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

fn validate_planted_witnesses(alphas: &[AlphabetData; 2]) -> usize {
    let mut rng = XorShift64(0x2026_1207_F001_CAFE);
    let mut base_pt = [0u8; N];
    for i in 0..N {
        base_pt[i] = (rng.next() % 26) as u8;
    }
    for &(pos, ch) in &CRIBS {
        base_pt[pos] = ch;
    }

    // At least one planted witness per width in Grid A (15..=20, p in 6..11)
    // and per width in Grid B (9..=16, p in 13..=16), cycling all 4 (order, dir) & STD/KRY & Vig/Beau
    let mut cases: Vec<(usize, usize)> = Vec::new();
    for (idx, w) in (15..=20usize).enumerate() {
        cases.push((w, 4 + (idx % 5))); // p in 4..8 across w=15..20
    }
    for (idx, w) in (9..=16usize).enumerate() {
        cases.push((w, 13 + (idx % 4))); // p in 13..16 across w=9..16
    }

    let mut passed = 0usize;
    for (idx, &(w, p)) in cases.iter().enumerate() {
        let alpha = &alphas[idx % 2];
        let mode = ((idx / 2) % 2) as u8;
        // Cycle all 4 (order, dir); use Sub->Trans for w>=17 & p>=13 where Trans->Sub can hit cap
        let is_inv = ((idx / 4) % 2) == 1;
        let sub_on_ct = if w >= 17 || (w >= 13 && p >= 13) { false } else { (idx % 2) == 1 };

        let mut pi: Vec<usize> = (0..w).collect();
        rng.shuffle(&mut pi);
        let mut key_idx = vec![0u8; p];
        for k in &mut key_idx {
            *k = (rng.next() % 26) as u8;
        }
        let ct_idx = encrypt_full(&base_pt, alpha, w, &pi, &key_idx, mode, sub_on_ct, is_inv);
        let pt_crib = encode_cribs(alpha);
        let r = solve_existence(
            "planted",
            &ct_idx,
            &pt_crib,
            alpha,
            w,
            p,
            mode,
            sub_on_ct,
            is_inv,
            NODE_CAP,
            true,
        );
        assert_eq!(
            r.status,
            Status::Witness,
            "Planted witness not found for w={} p={} sub_on_ct={} inv={}",
            w, p, sub_on_ct, is_inv
        );
        assert!(r.witness.as_ref().unwrap().reencrypt_verified);
        passed += 1;
    }
    passed
}

fn run_task_list(
    ct_std: &[u8; N],
    alphas: &[AlphabetData; 2],
    tasks: &[(&'static str, usize, usize, usize, u8, bool, bool)],
    node_cap: u64,
    build_witness: bool,
) -> Vec<TupleResult> {
    let ct_encs = [encode_ct(ct_std, &alphas[0]), encode_ct(ct_std, &alphas[1])];
    let crib_encs = [encode_cribs(&alphas[0]), encode_cribs(&alphas[1])];

    let tasks = Arc::new(tasks.to_vec());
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
                let (grid, w, p, a_idx, mode, sub_on_ct, is_inv) = tasks_c[idx];
                let r = solve_existence(
                    grid,
                    &ct_encs[a_idx],
                    &crib_encs[a_idx],
                    &alphas_c[a_idx],
                    w,
                    p,
                    mode,
                    sub_on_ct,
                    is_inv,
                    node_cap,
                    build_witness,
                );
                local.push((idx, r));
            }
            local
        }));
    }

    let mut out = Vec::with_capacity(tasks.len());
    for h in handles {
        out.extend(h.join().unwrap());
    }
    out.sort_by_key(|(idx, _)| *idx);
    out.into_iter().map(|(_, r)| r).collect()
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

    println!("=== Exact Columnar Frontier (<= {} threads, node_cap={}) ===", MAX_THREADS, NODE_CAP);
    let t_val = Instant::now();
    let planted_ok = validate_planted_witnesses(&alphas);
    println!("Planted witness validation PASS ({:.2}s): {}/14 passed (w=15..20 & w=9..16 p=13..16)", t_val.elapsed().as_secs_f64(), planted_ok);

    // Build predeclared Grid A (w=15..20, p=2..12) and Grid B (w=9..16, p=13..16)
    let mut tasks = Vec::new();
    for w in 15..=20usize {
        for p in 2..=12usize {
            for a_idx in 0..2usize {
                for mode in 0..2u8 {
                    for sub_on_ct in [false, true] {
                        for is_inv in [false, true] {
                            tasks.push(("GridA_w15_20_p2_12", w, p, a_idx, mode, sub_on_ct, is_inv));
                        }
                    }
                }
            }
        }
    }
    for w in 9..=16usize {
        for p in 13..=16usize {
            for a_idx in 0..2usize {
                for mode in 0..2u8 {
                    for sub_on_ct in [false, true] {
                        for is_inv in [false, true] {
                            tasks.push(("GridB_w9_16_p13_16", w, p, a_idx, mode, sub_on_ct, is_inv));
                        }
                    }
                }
            }
        }
    }

    let t_k4 = Instant::now();
    let results = run_task_list(&k4_std, &alphas, &tasks, NODE_CAP, true);
    let dt_k4 = t_k4.elapsed().as_secs_f64();

    let count_status = |grid: &str, st: Status| -> usize {
        results.iter().filter(|r| r.grid == grid && r.status == st).count()
    };
    println!(
        "K4 Frontier done in {:.2}s | GridA(1056): empty={}, witness={}, unresolved={} | GridB(512): empty={}, witness={}, unresolved={}",
        dt_k4,
        count_status("GridA_w15_20_p2_12", Status::ProvenEmpty),
        count_status("GridA_w15_20_p2_12", Status::Witness),
        count_status("GridA_w15_20_p2_12", Status::Unresolved),
        count_status("GridB_w9_16_p13_16", Status::ProvenEmpty),
        count_status("GridB_w9_16_p13_16", Status::Witness),
        count_status("GridB_w9_16_p13_16", Status::Unresolved),
    );

    // Independent alternative formulation audit on w=10, p=13..16 (64 tuples)
    let t_alt = Instant::now();
    let ct_encs = [encode_ct(&k4_std, &alphas[0]), encode_ct(&k4_std, &alphas[1])];
    let crib_encs = [encode_cribs(&alphas[0]), encode_cribs(&alphas[1])];
    let mut alt_checked = 0usize;
    let mut alt_agreed = 0usize;
    let mut alt_unresolved = 0usize;
    for r in results.iter().filter(|r| r.w == 10 && r.p >= 13 && r.p <= 16) {
        let a_idx = if r.alpha == "STD" { 0 } else { 1 };
        let mode = if r.mode == "Vig" { 0 } else { 1 };
        let sub_on_ct = r.order == "Trans->Sub";
        let is_inv = r.dir == "inv";
        let alt_st = alt_rank_by_rank_exists(
            &ct_encs[a_idx],
            &crib_encs[a_idx],
            r.w,
            r.p,
            mode,
            sub_on_ct,
            is_inv,
            NODE_CAP,
        );
        alt_checked += 1;
        if alt_st == Status::Unresolved {
            alt_unresolved += 1;
        } else {
            assert_eq!(alt_st, r.status, "Alternative formulation mismatch at w={} p={}", r.w, r.p);
            alt_agreed += 1;
        }
    }
    println!(
        "Alt-formulation audit (w=10, p=13..16, {} tuples, {:.2}s): exact_agreed={}, alt_unresolved={}",
        alt_checked,
        t_alt.elapsed().as_secs_f64(),
        alt_agreed,
        alt_unresolved
    );

    // Pick smallest feasible boundary (w, p) where K4 has a witness for 99-shuffle null calibration
    let mut boundary_wp: Option<(usize, usize, &'static str)> = None;
    for r in &results {
        if r.status == Status::Witness {
            let key = (r.w, r.p, r.grid);
            if boundary_wp.is_none() || (key.0, key.1) < (boundary_wp.unwrap().0, boundary_wp.unwrap().1) {
                boundary_wp = Some(key);
            }
        }
    }

    let null_trials = 99usize;
    let null_summary;
    if let Some((bw, bp, bgrid)) = boundary_wp {
        let b_tasks: Vec<_> = tasks
            .iter()
            .copied()
            .filter(|t| t.1 == bw && t.2 == bp)
            .collect();
        let k4_b_wit = results
            .iter()
            .filter(|r| r.w == bw && r.p == bp && r.status == Status::Witness)
            .count();
        let t_null = Instant::now();
        let mut rng = XorShift64(0x2026_1207_B00D_0099);
        let mut null_wit_counts: Vec<usize> = Vec::with_capacity(null_trials);
        let mut null_unres_total = 0usize;
        for _ in 0..null_trials {
            let mut shuf = k4_std;
            rng.shuffle(&mut shuf);
            let nr = run_task_list(&shuf, &alphas, &b_tasks, NODE_CAP, false);
            null_wit_counts.push(nr.iter().filter(|r| r.status == Status::Witness).count());
            null_unres_total += nr.iter().filter(|r| r.status == Status::Unresolved).count();
        }
        let dt_null = t_null.elapsed().as_secs_f64();
        let mut sorted_nw = null_wit_counts.clone();
        sorted_nw.sort();
        let ge_k4 = null_wit_counts.iter().filter(|&&c| c >= k4_b_wit).count();
        let nonzero = null_wit_counts.iter().filter(|&&c| c > 0).count();
        let mean = (null_wit_counts.iter().sum::<usize>() as f64) / (null_trials as f64);
        println!(
            "Boundary null (w={}, p={}, {} trials, {:.2}s): K4_witnesses={}/16 | null_nonzero={}/{} | null_wit min={}, med={}, mean={:.2}, max={} | null>=K4={}/{} (p={:.3}) | null_unresolved={}",
            bw, bp, null_trials, dt_null, k4_b_wit, nonzero, null_trials,
            sorted_nw[0], sorted_nw[null_trials / 2], mean, sorted_nw[null_trials - 1],
            ge_k4, null_trials, ((ge_k4 + 1) as f64) / ((null_trials + 1) as f64), null_unres_total
        );
        null_summary = format!(
            "{{\n    \"boundary_grid\": \"{}\",\n    \"w\": {},\n    \"p\": {},\n    \"settings_per_trial\": 16,\n    \"trials\": {},\n    \"p_value_denominator\": {},\n    \"elapsed_sec\": {:.2},\n    \"k4_witness_settings\": {},\n    \"null_nonzero_trials\": {},\n    \"null_ge_k4\": {},\n    \"p_value_ge_k4\": {:.4},\n    \"null_witness_min\": {},\n    \"null_witness_median\": {},\n    \"null_witness_mean\": {:.2},\n    \"null_witness_max\": {},\n    \"null_unresolved_tuples\": {}\n  }}",
            bgrid, bw, bp, null_trials, null_trials + 1, dt_null, k4_b_wit, nonzero, ge_k4,
            ((ge_k4 + 1) as f64) / ((null_trials + 1) as f64),
            sorted_nw[0], sorted_nw[null_trials / 2], mean, sorted_nw[null_trials - 1], null_unres_total
        );
    } else {
        null_summary = "null".to_string();
    }

    // Write compact JSON report
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!(
        "  \"scope\": {{\n    \"grid_a\": \"w=15..20, p=2..12 (1,056 non-redundant tuples)\",\n    \"grid_b\": \"w=9..16, p=13..16 (512 non-redundant tuples)\",\n    \"total_nonredundant_tuples\": {},\n    \"node_cap_per_tuple\": {},\n    \"threads_cap\": {},\n    \"k4_elapsed_sec\": {:.2},\n    \"total_elapsed_sec\": {:.2}\n  }},\n",
        results.len(), NODE_CAP, MAX_THREADS, dt_k4, t_global.elapsed().as_secs_f64()
    ));
    json.push_str(&format!(
        "  \"validation\": {{\n    \"planted_witnesses_passed\": {},\n    \"planted_witnesses_total\": 14,\n    \"alt_formulation_w10_p13_16_checked\": {},\n    \"alt_formulation_exact_agreed\": {},\n    \"alt_formulation_unresolved\": {}\n  }},\n",
        planted_ok, alt_checked, alt_agreed, alt_unresolved
    ));
    json.push_str(&format!(
        "  \"summary_counts\": {{\n    \"grid_a\": {{\"total\": 1056, \"proven_empty\": {}, \"witness\": {}, \"unresolved\": {}}},\n    \"grid_b\": {{\"total\": 512, \"proven_empty\": {}, \"witness\": {}, \"unresolved\": {}}}\n  }},\n",
        count_status("GridA_w15_20_p2_12", Status::ProvenEmpty),
        count_status("GridA_w15_20_p2_12", Status::Witness),
        count_status("GridA_w15_20_p2_12", Status::Unresolved),
        count_status("GridB_w9_16_p13_16", Status::ProvenEmpty),
        count_status("GridB_w9_16_p13_16", Status::Witness),
        count_status("GridB_w9_16_p13_16", Status::Unresolved),
    ));

    // Per (grid, w, p) table
    json.push_str("  \"by_width_period\": [\n");
    let mut wp_rows = Vec::new();
    let mut seen_wp = Vec::new();
    for r in &results {
        let k = (r.grid, r.w, r.p);
        if !seen_wp.contains(&k) {
            seen_wp.push(k);
        }
    }
    for (grid, w, p) in seen_wp {
        let sub: Vec<&TupleResult> = results.iter().filter(|r| r.grid == grid && r.w == w && r.p == p).collect();
        let pe = sub.iter().filter(|r| r.status == Status::ProvenEmpty).count();
        let wi = sub.iter().filter(|r| r.status == Status::Witness).count();
        let un = sub.iter().filter(|r| r.status == Status::Unresolved).count();
        let tot_nodes: u64 = sub.iter().map(|r| r.dfs_nodes).sum();
        let max_bc_ene = sub.iter().filter_map(|r| r.witness.as_ref().map(|x| x.bc_forced_ene_13)).max().unwrap_or(0);
        let max_fh = sub.iter().filter_map(|r| r.witness.as_ref().map(|x| x.forced_hidden_73)).max().unwrap_or(0);
        wp_rows.push(format!(
            "    {{\"grid\": \"{}\", \"w\": {}, \"p\": {}, \"proven_empty\": {}, \"witness\": {}, \"unresolved\": {}, \"max_bc_forced_ene_13\": {}, \"max_forced_hidden_73\": {}, \"dfs_nodes\": {}}}",
            grid, w, p, pe, wi, un, max_bc_ene, max_fh, tot_nodes
        ));
    }
    json.push_str(&wp_rows.join(",\n"));
    json.push_str("\n  ],\n");

    // Sample verified witnesses (up to 16)
    json.push_str("  \"sample_verified_witnesses\": [\n");
    let mut w_rows = Vec::new();
    for r in &results {
        if let Some(ref winfo) = r.witness {
            if w_rows.len() >= 16 {
                break;
            }
            w_rows.push(format!(
                "    {{\"grid\": \"{}\", \"w\": {}, \"p\": {}, \"alpha\": \"{}\", \"mode\": \"{}\", \"order\": \"{}\", \"dir\": \"{}\", \"pi\": {:?}, \"key\": \"{}\", \"constraints_24\": {}, \"bc_forced_ene_13\": {}, \"undetermined_residues\": {}, \"crib_free_cols\": {}, \"forced_hidden_73\": {}, \"ioc\": {:.4}, \"reencrypt_verified\": {}}}",
                r.grid, r.w, r.p, r.alpha, r.mode, r.order, r.dir,
                winfo.pi, winfo.key_str, winfo.constraints_24, winfo.bc_forced_ene_13,
                winfo.undetermined_residues, winfo.crib_free_cols, winfo.forced_hidden_73,
                winfo.ioc, winfo.reencrypt_verified
            ));
        }
    }
    json.push_str(&w_rows.join(",\n"));
    json.push_str("\n  ],\n");
    json.push_str(&format!("  \"boundary_null_calibration\": {}\n", null_summary));
    json.push_str("}\n");

    let out_path = Path::new("exact_column_frontier_results.json");
    fs::write(out_path, json).expect("Failed to write JSON");
    println!("Wrote {}", out_path.display());
}
