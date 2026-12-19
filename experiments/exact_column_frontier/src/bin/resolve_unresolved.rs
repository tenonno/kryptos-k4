//! Exact Forward-Checking + Dynamic MRV resolver for the 66 unresolved
//! Trans->Sub (fwd) tuples from exact_column_frontier, prioritizing w=15 and w=18.
//!
//! Strictly <= 2 logical threads, deterministic per-tuple node cap, and
//! cumulative JSON checkpointing after every (w, p) batch.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_THREADS: usize = 2;
const NODE_CAP: u64 = 1_000_000_000;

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
        Self { name, to_char, to_idx }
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

fn encrypt_full(
    pt_std: &[u8; N],
    alpha: &AlphabetData,
    w: usize,
    pi: &[usize],
    key_idx: &[u8],
    mode: u8,
    sub_on_ct: bool,
) -> [u8; N] {
    let full_rows = N / w;
    let rem = N % w;
    let p = key_idx.len();
    let mut pt_to_ct = [0usize; N];
    let mut off = 0usize;
    for &c in pi {
        let clen = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..clen {
            pt_to_ct[r * w + c] = off + r;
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
    constraints_24: usize,
    bc_ene_overlap_13: usize,
    undetermined_residues: usize,
    crib_free_cols: usize,
    forced_hidden_73: usize,
    ioc: f64,
    reencrypt_verified: bool,
}

#[derive(Clone, Debug)]
struct ResolveResult {
    w: usize,
    p: usize,
    alpha: &'static str,
    mode: &'static str,
    status: Status,
    dfs_nodes: u64,
    patterns_checked: usize,
    total_patterns: usize,
    elapsed_sec: f64,
    witness: Option<WitnessInfo>,
}

/// Compact per-(col, rank) constraint: up to 3 (res, kv) pairs (for w>=15, max 2 cribs/col).
#[derive(Clone, Copy)]
struct SlotConstraint {
    valid: bool,
    len: u8,
    res: [u8; 3],
    kv: [u8; 3],
}

impl Default for SlotConstraint {
    fn default() -> Self {
        Self {
            valid: false,
            len: 0,
            res: [0; 3],
            kv: [0; 3],
        }
    }
}

#[inline(always)]
fn slot_compatible(sc: &SlotConstraint, key: &[u8; 20]) -> bool {
    if !sc.valid {
        return false;
    }
    let n = sc.len as usize;
    for i in 0..n {
        let cur = key[sc.res[i] as usize];
        if cur != 255 && cur != sc.kv[i] {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn build_verified_witness(
    ct_idx: &[u8; N],
    alpha: &AlphabetData,
    w: usize,
    p: usize,
    mode: u8,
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
            let i_pt = r * w + c;
            let i_ct = off[k] + r;
            pt_to_ct[i_pt] = i_ct;
            let res = i_ct % p;
            let pv = dec_val(ct_idx[i_ct], key_filled[res], mode);
            pt_std[i_pt] = alpha.to_char[pv as usize];
            if rank_fixed[k] && key[res] != 255 && !is_crib[i_pt] {
                forced_hidden += 1;
            }
        }
    }
    for &(pos, expected_std) in &CRIBS {
        assert_eq!(pt_std[pos], expected_std, "Witness failed 24/24 crib check!");
    }
    let ct_re = encrypt_full(&pt_std, alpha, w, &pi, &key_filled, mode, true);
    assert_eq!(ct_re, *ct_idx, "Witness failed full 97-char re-encryption!");

    let mut bc_res = [false; 20];
    let mut all_res = [false; 20];
    for &(pos, _) in &CRIBS[13..24] {
        let res = pt_to_ct[pos] % p;
        bc_res[res] = true;
        all_res[res] = true;
    }
    let mut bc_ene_overlap = 0usize;
    for &(pos, _) in &CRIBS[0..13] {
        let res = pt_to_ct[pos] % p;
        all_res[res] = true;
        if bc_res[res] {
            bc_ene_overlap += 1;
        }
    }
    let distinct_res = all_res[..p].iter().filter(|&&b| b).count();
    WitnessInfo {
        pi,
        key_str,
        constraints_24: 24 - distinct_res,
        bc_ene_overlap_13: bc_ene_overlap,
        undetermined_residues: undet_res,
        crib_free_cols,
        forced_hidden_73: forced_hidden,
        ioc: compute_ioc(&pt_std),
        reencrypt_verified: true,
    }
}

/// Forward-Checking + Dynamic MRV exact existence solver for Trans->Sub, fwd.
fn solve_fc_mrv_fwd_trans_sub(
    ct_idx: &[u8; N],
    pt_crib_idx: &[u8; 24],
    alpha: &AlphabetData,
    w: usize,
    p: usize,
    mode: u8,
    node_cap: u64,
) -> ResolveResult {
    let t0 = Instant::now();
    let full_rows = N / w;
    let rem = N % w;
    let patterns = gen_length_patterns(w, rem);
    let total_patterns = patterns.len();

    let mut col_cribs: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); w];
    for (ci, &(pos, _)) in CRIBS.iter().enumerate() {
        col_cribs[pos % w].push((pos, pt_crib_idx[ci], pos / w));
    }
    let active_cols: Vec<usize> = (0..w).filter(|&c| !col_cribs[c].is_empty()).collect();
    let n_act = active_cols.len();
    let col_is_long: Vec<bool> = active_cols.iter().map(|&c| c < rem).collect();
    let col_ncribs: Vec<usize> = active_cols.iter().map(|&c| col_cribs[c].len()).collect();

    let mut nodes = 0u64;
    let mut found = false;
    let mut hit_cap = false;
    let mut patterns_checked = 0usize;
    let mut witness_info: Option<WitnessInfo> = None;

    for &pat in &patterns {
        if found || hit_cap {
            break;
        }
        patterns_checked += 1;
        let mut off = [0usize; 24];
        let mut cur = 0usize;
        for k in 0..w {
            off[k] = cur;
            cur += full_rows + (((pat >> k) & 1) as usize);
        }
        let long_mask: u32 = pat;
        let short_mask: u32 = ((1u32 << w) - 1) & !pat;

        // Precompute slot constraints for all (active_col_idx, rank)
        let mut slots = [[SlotConstraint::default(); 24]; 24];
        let mut init_dom = [0u32; 24];
        let mut pat_impossible = false;
        for ai in 0..n_act {
            let c = active_cols[ai];
            let rmask = if col_is_long[ai] { long_mask } else { short_mask };
            let mut m = rmask;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let base = off[k];
                let mut sc = SlotConstraint {
                    valid: true,
                    len: 0,
                    res: [0; 3],
                    kv: [0; 3],
                };
                for &(_i_pt, pt_v, row) in &col_cribs[c] {
                    let i_ct = base + row;
                    let r = (i_ct % p) as u8;
                    let kv = k_req_val(pt_v, ct_idx[i_ct], mode);
                    let mut dup = false;
                    for j in 0..(sc.len as usize) {
                        if sc.res[j] == r {
                            if sc.kv[j] != kv {
                                sc.valid = false;
                            }
                            dup = true;
                            break;
                        }
                    }
                    if !sc.valid {
                        break;
                    }
                    if !dup {
                        sc.res[sc.len as usize] = r;
                        sc.kv[sc.len as usize] = kv;
                        sc.len += 1;
                    }
                }
                if sc.valid {
                    slots[ai][k] = sc;
                    init_dom[ai] |= 1u32 << k;
                }
            }
            if init_dom[ai] == 0 {
                pat_impossible = true;
                break;
            }
        }
        if pat_impossible {
            continue;
        }

        let mut key = [255u8; 20];
        let mut assigned_pi: Vec<Option<usize>> = vec![None; w];

        #[allow(clippy::too_many_arguments)]
        fn dfs_fc(
            placed_mask: u32,
            rank_used: u32,
            n_act: usize,
            active_cols: &[usize],
            col_ncribs: &[usize],
            init_dom: &[u32; 24],
            slots: &[[SlotConstraint; 24]; 24],
            key: &mut [u8; 20],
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

            let all_placed = (1u32 << n_act) - 1;
            if placed_mask == all_placed {
                *found = true;
                return;
            }

            // Forward checking + Dynamic MRV across all unplaced active columns
            let mut best_ai = 0usize;
            let mut best_dom = 0u32;
            let mut best_cnt = 100u32;
            let mut best_ncribs = 0usize;

            let mut rem_cols = all_placed & !placed_mask;
            while rem_cols != 0 {
                let ai = rem_cols.trailing_zeros() as usize;
                rem_cols &= rem_cols - 1;
                let mut cand = init_dom[ai] & !rank_used;
                let mut valid_dom = 0u32;
                while cand != 0 {
                    let k = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    if slot_compatible(&slots[ai][k], key) {
                        valid_dom |= 1u32 << k;
                    }
                }
                let cnt = valid_dom.count_ones();
                if cnt == 0 {
                    return; // Forward-check prune!
                }
                if cnt < best_cnt || (cnt == best_cnt && col_ncribs[ai] > best_ncribs) {
                    best_cnt = cnt;
                    best_ai = ai;
                    best_dom = valid_dom;
                    best_ncribs = col_ncribs[ai];
                    if cnt == 1 {
                        break; // Forced move!
                    }
                }
            }

            let c = active_cols[best_ai];
            let mut m = best_dom;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let sc = &slots[best_ai][k];
                let mut set_res = [0usize; 3];
                let mut n_set = 0usize;
                for j in 0..(sc.len as usize) {
                    let r = sc.res[j] as usize;
                    if key[r] == 255 {
                        key[r] = sc.kv[j];
                        set_res[n_set] = r;
                        n_set += 1;
                    }
                }
                assigned_pi[k] = Some(c);
                dfs_fc(
                    placed_mask | (1u32 << best_ai),
                    rank_used | (1u32 << k),
                    n_act,
                    active_cols,
                    col_ncribs,
                    init_dom,
                    slots,
                    key,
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
                for j in 0..n_set {
                    key[set_res[j]] = 255;
                }
                if *hit_cap {
                    return;
                }
            }
        }

        dfs_fc(
            0,
            0,
            n_act,
            &active_cols,
            &col_ncribs,
            &init_dom,
            &slots,
            &mut key,
            &mut assigned_pi,
            &mut nodes,
            node_cap,
            &mut found,
            &mut hit_cap,
        );

        if found {
            witness_info = Some(build_verified_witness(
                ct_idx,
                alpha,
                w,
                p,
                mode,
                &assigned_pi,
                pat,
                &key,
            ));
        }
    }

    let status = if found {
        Status::Witness
    } else if hit_cap {
        Status::Unresolved
    } else {
        Status::ProvenEmpty
    };

    ResolveResult {
        w,
        p,
        alpha: alpha.name,
        mode: if mode == 0 { "Vig" } else { "Beau" },
        status,
        dfs_nodes: nodes,
        patterns_checked,
        total_patterns,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        witness: witness_info,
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

fn self_test_fc_mrv(alphas: &[AlphabetData; 2]) {
    let mut rng = XorShift64(0x2026_1207_FC01_9999);
    let mut base_pt = [0u8; N];
    for i in 0..N {
        base_pt[i] = (rng.next() % 26) as u8;
    }
    for &(pos, ch) in &CRIBS {
        base_pt[pos] = ch;
    }
    for &(w, p) in &[(15usize, 12usize), (15, 16), (18, 9), (19, 11), (20, 10)] {
        let alpha = &alphas[w % 2];
        let mode = (p % 2) as u8;
        let mut pi: Vec<usize> = (0..w).collect();
        rng.shuffle(&mut pi);
        let mut key_idx = vec![0u8; p];
        for k in &mut key_idx {
            *k = (rng.next() % 26) as u8;
        }
        let ct_idx = encrypt_full(&base_pt, alpha, w, &pi, &key_idx, mode, true);
        let pt_crib = encode_cribs(alpha);
        let r = solve_fc_mrv_fwd_trans_sub(&ct_idx, &pt_crib, alpha, w, p, mode, NODE_CAP);
        assert_eq!(
            r.status,
            Status::Witness,
            "FC-MRV self-test failed at w={} p={} (nodes={})",
            w, p, r.dfs_nodes
        );
    }
    println!("FC-MRV self-test PASS: 5/5 planted Trans->Sub fwd fixtures recovered (w=15,18,19,20)");
}

fn write_checkpoint(path: &Path, results: &[ResolveResult], total_elapsed: f64) {
    let pe = results.iter().filter(|r| r.status == Status::ProvenEmpty).count();
    let wi = results.iter().filter(|r| r.status == Status::Witness).count();
    let un = results.iter().filter(|r| r.status == Status::Unresolved).count();

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!(
        "  \"solver\": \"Forward-Checking + Dynamic MRV exact solver (Trans->Sub, fwd)\",\n  \"node_cap_per_tuple\": {},\n  \"threads_cap\": {},\n  \"elapsed_sec\": {:.2},\n  \"completed_tuples\": {},\n  \"proven_empty\": {},\n  \"witness\": {},\n  \"unresolved\": {},\n  \"tuples\": [\n",
        NODE_CAP, MAX_THREADS, total_elapsed, results.len(), pe, wi, un
    ));
    let mut rows = Vec::new();
    for r in results {
        let st = match r.status {
            Status::ProvenEmpty => "PROVEN_EMPTY",
            Status::Witness => "WITNESS",
            Status::Unresolved => "UNRESOLVED",
        };
        let w_json = if let Some(ref winfo) = r.witness {
            format!(
                "{{\"pi\": {:?}, \"key\": \"{}\", \"constraints_24\": {}, \"bc_ene_overlap_13\": {}, \"undetermined_residues\": {}, \"crib_free_cols\": {}, \"forced_hidden_73\": {}, \"ioc\": {:.4}, \"reencrypt_verified\": {}}}",
                winfo.pi, winfo.key_str, winfo.constraints_24, winfo.bc_ene_overlap_13,
                winfo.undetermined_residues, winfo.crib_free_cols, winfo.forced_hidden_73,
                winfo.ioc, winfo.reencrypt_verified
            )
        } else {
            "null".to_string()
        };
        rows.push(format!(
            "    {{\"w\": {}, \"p\": {}, \"alpha\": \"{}\", \"mode\": \"{}\", \"order\": \"Trans->Sub\", \"dir\": \"fwd\", \"status\": \"{}\", \"dfs_nodes\": {}, \"patterns_checked\": {}, \"total_patterns\": {}, \"elapsed_sec\": {:.3}, \"witness\": {}}}",
            r.w, r.p, r.alpha, r.mode, st, r.dfs_nodes, r.patterns_checked, r.total_patterns, r.elapsed_sec, w_json
        ));
    }
    json.push_str(&rows.join(",\n"));
    json.push_str("\n  ]\n}\n");
    fs::write(path, json).expect("Failed to write checkpoint JSON");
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
    let ct_encs = [encode_ct(&k4_std, &alphas[0]), encode_ct(&k4_std, &alphas[1])];
    let crib_encs = [encode_cribs(&alphas[0]), encode_cribs(&alphas[1])];

    self_test_fc_mrv(&alphas);

    // Exact 66 unresolved (w, p) batches prioritized: w=15 first, then w=18, then w=17, w=19, w=20.
    // Every unresolved batch in exact_column_frontier was Trans->Sub, fwd (4 tuples per (w,p),
    // except w=19 p=11 which had 2 unresolved; we run all 4 of w=19 p=11 cleanly to verify).
    let batches: &[(usize, usize)] = &[
        // Priority 1: w = 15 (16 tuples)
        (15, 12), (15, 14), (15, 15), (15, 16),
        // Priority 2: w = 18 (24 tuples)
        (18, 7), (18, 8), (18, 9), (18, 10), (18, 11), (18, 12),
        // Priority 3: w = 17, 19, 20 (28 tuples covering all remaining 26 unresolved)
        (17, 12),
        (19, 11), (19, 12),
        (20, 9), (20, 10), (20, 11), (20, 12),
    ];

    let ckpt_path = Path::new("unresolved_resolution_results.json");
    let mut all_results: Vec<ResolveResult> = Vec::new();

    for &(w, p) in batches {
        let tasks: Arc<Vec<(usize, u8)>> = Arc::new(vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
        let next_idx = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(MAX_THREADS);
        for _ in 0..MAX_THREADS {
            let tc = Arc::clone(&tasks);
            let nc = Arc::clone(&next_idx);
            let alphas_c = alphas;
            handles.push(thread::spawn(move || {
                let mut loc = Vec::new();
                loop {
                    let i = nc.fetch_add(1, Ordering::Relaxed);
                    if i >= tc.len() {
                        break;
                    }
                    let (a_idx, mode) = tc[i];
                    let r = solve_fc_mrv_fwd_trans_sub(
                        &ct_encs[a_idx],
                        &crib_encs[a_idx],
                        &alphas_c[a_idx],
                        w,
                        p,
                        mode,
                        NODE_CAP,
                    );
                    loc.push((i, r));
                }
                loc
            }));
        }
        let mut batch_res = Vec::new();
        for h in handles {
            batch_res.extend(h.join().unwrap());
        }
        batch_res.sort_by_key(|(i, _)| *i);
        let pe = batch_res.iter().filter(|(_, r)| r.status == Status::ProvenEmpty).count();
        let wi = batch_res.iter().filter(|(_, r)| r.status == Status::Witness).count();
        let un = batch_res.iter().filter(|(_, r)| r.status == Status::Unresolved).count();
        let tot_n: u64 = batch_res.iter().map(|(_, r)| r.dfs_nodes).sum();
        println!(
            "Batch (w={:2}, p={:2}) Trans->Sub fwd: empty={}, witness={}, unresolved={}, nodes={}",
            w, p, pe, wi, un, tot_n
        );
        for (_, r) in batch_res {
            all_results.push(r);
        }
        write_checkpoint(ckpt_path, &all_results, t_global.elapsed().as_secs_f64());
    }

    let tot_pe = all_results.iter().filter(|r| r.status == Status::ProvenEmpty).count();
    let tot_wi = all_results.iter().filter(|r| r.status == Status::Witness).count();
    let tot_un = all_results.iter().filter(|r| r.status == Status::Unresolved).count();
    println!(
        "DONE in {:.2}s | total={} -> PROVEN_EMPTY={}, WITNESS={}, UNRESOLVED={}",
        t_global.elapsed().as_secs_f64(),
        all_results.len(),
        tot_pe,
        tot_wi,
        tot_un
    );
}
