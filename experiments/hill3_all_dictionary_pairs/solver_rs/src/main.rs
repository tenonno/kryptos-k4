//! Exact 3x3 Invertible Affine Hill solver over all M x M x 3 dictionary alphabet pairs.
//! Inputs (ciphertext, cribs, and 132,989 x 26 inverse alphabet maps) are supplied at runtime
//! by the Python driver from `k4/data.py` — no hand-transcribed constants.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const INV13: [u8; 13] = [0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12];

#[derive(Clone, Copy)]
struct CribEq {
    c0: usize,
    c1: usize,
    c2: usize,
    pch: usize,
}

#[derive(Clone, Default)]
struct BucketCounts {
    gf2: u64,
    gf13_r0: u64,
    gf13_all3: u64,
    inv_z26: u64,
}

impl BucketCounts {
    fn add(&mut self, o: &BucketCounts) {
        self.gf2 += o.gf2;
        self.gf13_r0 += o.gf13_r0;
        self.gf13_all3 += o.gf13_all3;
        self.inv_z26 += o.inv_z26;
    }
}

#[derive(Clone)]
struct WitnessPair {
    align: usize,
    pt_idx: usize,
    ct_idx: usize,
    bucket: &'static str,
    w2: [[u8; 4]; 3],
    w13: [[u8; 4]; 3],
}

/// Classify an ordered pair (pt_idx, ct_idx) into one of the 4 disjoint accounting buckets:
/// 0: diagonal (pt == ct) -> hill3_keyword_prediction (398,967)
/// 1: KRYPTOS on either side (pt != ct) -> hill3_one_fixed_alphabet (797,928)
/// 2: sculpture_78 on either side (excl KRYPTOS & diagonal) -> hill3_sculpture_dictionary_pairs (62,219,898)
/// 3: strictly new dictionary x dictionary (both non-sculpture, pt != ct) -> 52,994,805,570
#[inline(always)]
fn classify_pair(pt_idx: usize, ct_idx: usize, flags: &[u8]) -> usize {
    if pt_idx == ct_idx {
        0
    } else if ((flags[pt_idx] | flags[ct_idx]) & 1) != 0 {
        1
    } else if ((flags[pt_idx] | flags[ct_idx]) & 2) != 0 {
        2
    } else {
        3
    }
}

fn bucket_name(b: usize) -> &'static str {
    match b {
        0 => "diagonal_shared",
        1 => "kryptos_one_side",
        2 => "sculpture_x_dict",
        _ => "new_dict_x_dict",
    }
}

/// Exact GF(2) column space of 4 bitmask columns (each <= 16 elements).
fn gf2_colspace_masks(cols: [u32; 4]) -> Vec<u32> {
    let mut basis: Vec<u32> = Vec::with_capacity(4);
    for &v in &cols {
        let mut cur = v;
        for &b in &basis {
            if (cur ^ b) < cur {
                cur ^= b;
            }
        }
        if cur != 0 {
            basis.push(cur);
        }
    }
    let mut span = Vec::with_capacity(1 << basis.len());
    span.push(0u32);
    for b in basis {
        let len = span.len();
        for i in 0..len {
            span.push(span[i] ^ b);
        }
    }
    span
}

/// Exact Gaussian elimination for X * u = y (mod p), where X is m x 4 (m <= 12), p in {2, 13}.
/// Returns Some((particular, basis_vecs)) if consistent, else None.
#[inline]
fn solve_row_mod_p(x: &[[u8; 4]], y: &[u8], p: u8) -> Option<([u8; 4], Vec<[u8; 4]>)> {
    let m = x.len();
    let mut aug = [[0u8; 5]; 12];
    for i in 0..m {
        aug[i][0] = x[i][0] % p;
        aug[i][1] = x[i][1] % p;
        aug[i][2] = x[i][2] % p;
        aug[i][3] = x[i][3] % p;
        aug[i][4] = y[i] % p;
    }

    let mut piv_cols = [0usize; 4];
    let mut n_piv = 0usize;
    let mut row = 0usize;

    for col in 0..4 {
        let mut piv = None;
        for r in row..m {
            if aug[r][col] != 0 {
                piv = Some(r);
                break;
            }
        }
        let Some(piv_r) = piv else { continue };
        aug.swap(row, piv_r);
        let inv_v = if p == 2 { 1 } else { INV13[aug[row][col] as usize] };
        if inv_v != 1 {
            for c in col..5 {
                aug[row][c] = ((aug[row][c] as u16 * inv_v as u16) % p as u16) as u8;
            }
        }
        for r in 0..m {
            if r != row && aug[r][col] != 0 {
                let fac = aug[r][col] as u16;
                for c in col..5 {
                    let sub = (fac * aug[row][c] as u16) % p as u16;
                    aug[r][c] = ((aug[r][c] as u16 + p as u16 - sub) % p as u16) as u8;
                }
            }
        }
        piv_cols[n_piv] = col;
        n_piv += 1;
        row += 1;
    }

    for r in row..m {
        if aug[r][4] != 0 {
            return None;
        }
    }

    let mut part = [0u8; 4];
    let mut is_piv = [false; 4];
    for r in 0..n_piv {
        let pc = piv_cols[r];
        part[pc] = aug[r][4];
        is_piv[pc] = true;
    }

    let mut basis = Vec::with_capacity(4 - n_piv);
    for fc in 0..4 {
        if is_piv[fc] {
            continue;
        }
        let mut vec = [0u8; 4];
        vec[fc] = 1;
        for r in 0..n_piv {
            let pc = piv_cols[r];
            vec[pc] = (p - (aug[r][fc] % p)) % p;
        }
        basis.push(vec);
    }
    Some((part, basis))
}

#[inline(always)]
fn det3_mod(r0: &[u8; 4], r1: &[u8; 4], r2: &[u8; 4], p: i32) -> i32 {
    let (a, b, c) = (r0[0] as i32, r0[1] as i32, r0[2] as i32);
    let (d, e, f) = (r1[0] as i32, r1[1] as i32, r1[2] as i32);
    let (g, h, i) = (r2[0] as i32, r2[1] as i32, r2[2] as i32);
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    ((det % p) + p) % p
}

/// 100% deterministic exact check for existence of (r0, r1, r2) in S0 x S1 x S2 with det != 0 mod p.
/// Because det(r0, r1, r2) is multilinear (hence multi-affine on the affine row spaces),
/// det is non-zero somewhere on S0 x S1 x S2 iff it is non-zero on the affine generator sets
/// G_k = {part_k} U {part_k + b | b in basis_k} (at most 4 x 4 x 4 = 64 triples!).
#[inline]
fn find_invertible_witness_mod_p(
    sols: &[([u8; 4], Vec<[u8; 4]>); 3],
    p: u8,
) -> Option<[[u8; 4]; 3]> {
    let mut gens: [Vec<[u8; 4]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for r in 0..3 {
        let (part, basis) = &sols[r];
        gens[r].push(*part);
        for b in basis {
            let mut v = [0u8; 4];
            for j in 0..4 {
                v[j] = (part[j] + b[j]) % p;
            }
            gens[r].push(v);
        }
    }
    let pi = p as i32;
    for g0 in &gens[0] {
        for g1 in &gens[1] {
            for g2 in &gens[2] {
                if det3_mod(g0, g1, g2, pi) != 0 {
                    return Some([*g0, *g1, *g2]);
                }
            }
        }
    }
    None
}

fn build_row_eqs(cribs: &[(usize, usize)], align: usize, n_total: usize) -> [Vec<CribEq>; 3] {
    let mut by_row: [Vec<CribEq>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for &(pos, pch) in cribs {
        assert!(pos >= align, "crib before align");
        let r = (pos - align) % 3;
        let blk = pos - r;
        assert!(blk + 3 <= n_total);
        by_row[r].push(CribEq {
            c0: blk,
            c1: blk + 1,
            c2: blk + 2,
            pch,
        });
    }
    by_row
}

fn check_pair_exact(
    pt_idx: usize,
    ct_idx: usize,
    align: usize,
    by_row: &[Vec<CribEq>; 3],
    ct_std: &[u8],
    inv_maps: &[[u8; 26]],
    flags: &[u8],
) -> (bool, bool, Option<WitnessPair>) {
    let pt_imap = &inv_maps[pt_idx];
    let ct_imap = &inv_maps[ct_idx];

    // Row 0 mod 13 first (rejects >99.98% immediately)
    let mut sols13_vec: Vec<([u8; 4], Vec<[u8; 4]>)> = Vec::with_capacity(3);
    for r in 0..3 {
        let eqs = &by_row[r];
        let mut x13 = [[0u8; 4]; 12];
        let mut y13 = [0u8; 12];
        for (i, eq) in eqs.iter().enumerate() {
            x13[i] = [
                ct_imap[ct_std[eq.c0] as usize] % 13,
                ct_imap[ct_std[eq.c1] as usize] % 13,
                ct_imap[ct_std[eq.c2] as usize] % 13,
                1,
            ];
            y13[i] = pt_imap[eq.pch] % 13;
        }
        match solve_row_mod_p(&x13[..eqs.len()], &y13[..eqs.len()], 13) {
            Some(sol) => sols13_vec.push(sol),
            None => return (r > 0, false, None),
        }
    }

    let sols13: [([u8; 4], Vec<[u8; 4]>); 3] = [
        sols13_vec[0].clone(),
        sols13_vec[1].clone(),
        sols13_vec[2].clone(),
    ];
    let Some(w13) = find_invertible_witness_mod_p(&sols13, 13) else {
        return (true, true, None);
    };

    // Solve GF(2) and verify invertible GL_3(F_2)
    let mut sols2_vec: Vec<([u8; 4], Vec<[u8; 4]>)> = Vec::with_capacity(3);
    for r in 0..3 {
        let eqs = &by_row[r];
        let mut x2 = [[0u8; 4]; 12];
        let mut y2 = [0u8; 12];
        for (i, eq) in eqs.iter().enumerate() {
            x2[i] = [
                ct_imap[ct_std[eq.c0] as usize] & 1,
                ct_imap[ct_std[eq.c1] as usize] & 1,
                ct_imap[ct_std[eq.c2] as usize] & 1,
                1,
            ];
            y2[i] = pt_imap[eq.pch] & 1;
        }
        let sol = solve_row_mod_p(&x2[..eqs.len()], &y2[..eqs.len()], 2)
            .expect("GF(2) must be consistent for signature-join survivor");
        sols2_vec.push(sol);
    }
    let sols2: [([u8; 4], Vec<[u8; 4]>); 3] = [
        sols2_vec[0].clone(),
        sols2_vec[1].clone(),
        sols2_vec[2].clone(),
    ];
    let Some(w2) = find_invertible_witness_mod_p(&sols2, 2) else {
        return (true, true, None);
    };

    let b = classify_pair(pt_idx, ct_idx, flags);
    (
        true,
        true,
        Some(WitnessPair {
            align,
            pt_idx,
            ct_idx,
            bucket: bucket_name(b),
            w2,
            w13,
        }),
    )
}

struct SweepResult {
    elapsed_sec: f64,
    unique_ct_sigs: [usize; 3],
    unique_pt_sigs: [usize; 3],
    buckets: [BucketCounts; 4],
    total: BucketCounts,
    witnesses: Vec<WitnessPair>,
}

fn sweep_ciphertext_all_pairs(
    ct_std: &[u8],
    cribs: &[(usize, usize)],
    inv_maps: &[[u8; 26]],
    flags: &[u8],
    subset_ids: Option<&[usize]>,
    threads: usize,
) -> SweepResult {
    let t0 = Instant::now();
    let n_total = ct_std.len();
    let active_ids: Vec<usize> = match subset_ids {
        Some(s) => s.to_vec(),
        None => (0..inv_maps.len()).collect(),
    };

    let mut unique_ct_sigs = [0usize; 3];
    let mut unique_pt_sigs = [0usize; 3];
    let mut grand_buckets: [BucketCounts; 4] = Default::default();
    let mut all_witnesses: Vec<WitnessPair> = Vec::new();

    for align in 0..3 {
        let by_row = build_row_eqs(cribs, align, n_total);
        let k1 = by_row[1].len();
        let k2 = by_row[2].len();
        let sh0 = k1 + k2;

        // Distinct CT letters appearing in crib blocks
        let mut seen_ct = [false; 26];
        for r in 0..3 {
            for eq in &by_row[r] {
                seen_ct[ct_std[eq.c0] as usize] = true;
                seen_ct[ct_std[eq.c1] as usize] = true;
                seen_ct[ct_std[eq.c2] as usize] = true;
            }
        }
        let mut ct_letters = Vec::new();
        let mut l2b = [0usize; 26];
        for ch in 0..26 {
            if seen_ct[ch] {
                l2b[ch] = ct_letters.len();
                ct_letters.push(ch);
            }
        }

        // Index PT alphabets by 24-bit parity pattern y_all
        let mut pt_by_y2: HashMap<u32, Vec<u32>> = HashMap::with_capacity(8192);
        for &pid in &active_ids {
            let imap = &inv_maps[pid];
            let mut y_outs = [0u32; 3];
            for r in 0..3 {
                let mut acc = 0u32;
                for (i, eq) in by_row[r].iter().enumerate() {
                    acc |= ((imap[eq.pch] & 1) as u32) << i;
                }
                y_outs[r] = acc;
            }
            let y_all = (y_outs[0] << sh0) | (y_outs[1] << k2) | y_outs[2];
            pt_by_y2.entry(y_all).or_default().push(pid as u32);
        }
        unique_pt_sigs[align] = pt_by_y2.len();

        // Group CT alphabets by parity signature on crib block CT letters
        let mut sig_to_cts: HashMap<u32, Vec<u32>> = HashMap::with_capacity(16384);
        for &cid in &active_ids {
            let imap = &inv_maps[cid];
            let mut sig = 0u32;
            for (bi, &ch) in ct_letters.iter().enumerate() {
                sig |= ((imap[ch] & 1) as u32) << bi;
            }
            sig_to_cts.entry(sig).or_default().push(cid as u32);
        }
        unique_ct_sigs[align] = sig_to_cts.len();

        let ct_groups: Vec<(u32, Vec<u32>)> = sig_to_cts.into_iter().collect();
        let next_idx = AtomicUsize::new(0);
        let pt_by_y2_ref = &pt_by_y2;
        let ct_groups_ref = &ct_groups;
        let by_row_ref = &by_row;

        let thread_results: Vec<([BucketCounts; 4], Vec<WitnessPair>)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                let next_ref = &next_idx;
                handles.push(s.spawn(move || {
                    let mut loc_buckets: [BucketCounts; 4] = Default::default();
                    let mut loc_wit: Vec<WitnessPair> = Vec::new();

                    loop {
                        let gi = next_ref.fetch_add(1, Ordering::Relaxed);
                        if gi >= ct_groups_ref.len() {
                            break;
                        }
                        let (sig, ct_list) = &ct_groups_ref[gi];

                        // Build ColSpace(X_0), ColSpace(X_1), ColSpace(X_2)
                        let mut c_spaces: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                        for r in 0..3 {
                            let eqs = &by_row_ref[r];
                            let (mut c0m, mut c1m, mut c2m, mut c3m) = (0u32, 0u32, 0u32, 0u32);
                            for (i, eq) in eqs.iter().enumerate() {
                                let bit = 1u32 << i;
                                if ((sig >> l2b[ct_std[eq.c0] as usize]) & 1) != 0 {
                                    c0m |= bit;
                                }
                                if ((sig >> l2b[ct_std[eq.c1] as usize]) & 1) != 0 {
                                    c1m |= bit;
                                }
                                if ((sig >> l2b[ct_std[eq.c2] as usize]) & 1) != 0 {
                                    c2m |= bit;
                                }
                                c3m |= bit;
                            }
                            c_spaces[r] = gf2_colspace_masks([c0m, c1m, c2m, c3m]);
                        }

                        for &v0 in &c_spaces[0] {
                            let base0 = v0 << sh0;
                            for &v1 in &c_spaces[1] {
                                let base01 = base0 | (v1 << k2);
                                for &v2 in &c_spaces[2] {
                                    let Some(pt_list) = pt_by_y2_ref.get(&(base01 | v2)) else {
                                        continue;
                                    };
                                    for &pt_u in pt_list {
                                        let pt_id = pt_u as usize;
                                        for &ct_u in ct_list {
                                            let ct_id = ct_u as usize;
                                            let b = classify_pair(pt_id, ct_id, flags);
                                            loc_buckets[b].gf2 += 1;
                                            let (r0_ok, all3_ok, wit) = check_pair_exact(
                                                pt_id, ct_id, align, by_row_ref, ct_std, inv_maps,
                                                flags,
                                            );
                                            if r0_ok {
                                                loc_buckets[b].gf13_r0 += 1;
                                            }
                                            if all3_ok {
                                                loc_buckets[b].gf13_all3 += 1;
                                            }
                                            if let Some(w) = wit {
                                                loc_buckets[b].inv_z26 += 1;
                                                loc_wit.push(w);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (loc_buckets, loc_wit)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (lb, lw) in thread_results {
            for b in 0..4 {
                grand_buckets[b].add(&lb[b]);
            }
            all_witnesses.extend(lw);
        }
    }

    let mut total = BucketCounts::default();
    for b in 0..4 {
        total.add(&grand_buckets[b]);
    }
    all_witnesses.sort_by_key(|w| (w.align, w.pt_idx, w.ct_idx));

    SweepResult {
        elapsed_sec: t0.elapsed().as_secs_f64(),
        unique_ct_sigs,
        unique_pt_sigs,
        buckets: grand_buckets,
        total,
        witnesses: all_witnesses,
    }
}

/// Exhaustive brute-force oracle over `subset_ids` x `subset_ids` x 3 aligns without signature grouping.
fn brute_force_oracle(
    ct_std: &[u8],
    cribs: &[(usize, usize)],
    inv_maps: &[[u8; 26]],
    flags: &[u8],
    subset_ids: &[usize],
) -> (u64, u64, Vec<(usize, usize, usize)>) {
    let n_total = ct_std.len();
    let mut bf_gf2 = 0u64;
    let mut bf_inv = 0u64;
    let mut inv_triples = Vec::new();

    for align in 0..3 {
        let by_row = build_row_eqs(cribs, align, n_total);
        for &pt_id in subset_ids {
            let pt_imap = &inv_maps[pt_id];
            for &ct_id in subset_ids {
                let ct_imap = &inv_maps[ct_id];
                let mut gf2_ok = true;
                for r in 0..3 {
                    let eqs = &by_row[r];
                    let mut x2 = [[0u8; 4]; 12];
                    let mut y2 = [0u8; 12];
                    for (i, eq) in eqs.iter().enumerate() {
                        x2[i] = [
                            ct_imap[ct_std[eq.c0] as usize] & 1,
                            ct_imap[ct_std[eq.c1] as usize] & 1,
                            ct_imap[ct_std[eq.c2] as usize] & 1,
                            1,
                        ];
                        y2[i] = pt_imap[eq.pch] & 1;
                    }
                    if solve_row_mod_p(&x2[..eqs.len()], &y2[..eqs.len()], 2).is_none() {
                        gf2_ok = false;
                        break;
                    }
                }
                if !gf2_ok {
                    continue;
                }
                bf_gf2 += 1;
                let (_, _, wit) =
                    check_pair_exact(pt_id, ct_id, align, &by_row, ct_std, inv_maps, flags);
                if wit.is_some() {
                    bf_inv += 1;
                    inv_triples.push((align, pt_id, ct_id));
                }
            }
        }
    }
    inv_triples.sort();
    (bf_gf2, bf_inv, inv_triples)
}

fn format_bucket_json(b: &BucketCounts) -> String {
    format!(
        "{{\"gf2\":{},\"gf13_r0\":{},\"gf13_all3\":{},\"inv_z26\":{}}}",
        b.gf2, b.gf13_r0, b.gf13_all3, b.inv_z26
    )
}

fn format_sweep_json(label: &str, res: &SweepResult) -> String {
    let mut wit_strs = Vec::new();
    for w in &res.witnesses {
        wit_strs.push(format!(
            "{{\"align\":{},\"pt_idx\":{},\"ct_idx\":{},\"bucket\":\"{}\",\"w2\":{:?},\"w13\":{:?}}}",
            w.align, w.pt_idx, w.ct_idx, w.bucket, w.w2, w.w13
        ));
    }
    format!(
        "{{\"label\":\"{}\",\"elapsed_sec\":{:.4},\"unique_ct_sigs\":[{},{},{}],\"unique_pt_sigs\":[{},{},{}],\"total\":{},\"buckets\":{{\"diagonal_shared\":{},\"kryptos_one_side\":{},\"sculpture_x_dict\":{},\"new_dict_x_dict\":{}}},\"witnesses\":[{}]}}",
        label,
        res.elapsed_sec,
        res.unique_ct_sigs[0],
        res.unique_ct_sigs[1],
        res.unique_ct_sigs[2],
        res.unique_pt_sigs[0],
        res.unique_pt_sigs[1],
        res.unique_pt_sigs[2],
        format_bucket_json(&res.total),
        format_bucket_json(&res.buckets[0]),
        format_bucket_json(&res.buckets[1]),
        format_bucket_json(&res.buckets[2]),
        format_bucket_json(&res.buckets[3]),
        wit_strs.join(",")
    )
}

/// Simple line-oriented task file parser (avoids serde dependency):
/// Line 1: THREADS <n>
/// Line 2: CRIBS <pos:ch_idx,pos:ch_idx,...>
/// Line 3: ORACLE_IDS <id0,id1,...>
/// Subsequent lines: TASK <label> <97-char A-Z ciphertext>
fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(
        args.len() == 4,
        "Usage: hill3_all_dict_solver <catalog_bin> <tasks_txt> <out_json>"
    );
    let cat_bytes = fs::read(&args[1]).expect("read catalog_bin");
    assert!(cat_bytes.len() % 27 == 0, "catalog_bin must be N * 27 bytes");
    let m_cat = cat_bytes.len() / 27;
    let mut inv_maps = vec![[0u8; 26]; m_cat];
    let mut flags = vec![0u8; m_cat];
    for i in 0..m_cat {
        inv_maps[i].copy_from_slice(&cat_bytes[i * 27..i * 27 + 26]);
        flags[i] = cat_bytes[i * 27 + 26];
    }

    let tasks_raw = fs::read_to_string(&args[2]).expect("read tasks_txt");
    let mut threads = 4usize;
    let mut cribs: Vec<(usize, usize)> = Vec::new();
    let mut oracle_ids: Vec<usize> = Vec::new();
    let mut tasks: Vec<(String, Vec<u8>)> = Vec::new();

    for line in tasks_raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "THREADS" => threads = parts[1].parse().unwrap(),
            "CRIBS" => {
                cribs = parts[1]
                    .split(',')
                    .map(|kv| {
                        let (p, c) = kv.split_once(':').unwrap();
                        (p.parse().unwrap(), c.parse().unwrap())
                    })
                    .collect();
            }
            "ORACLE_IDS" => {
                oracle_ids = parts[1].split(',').map(|s| s.parse().unwrap()).collect();
            }
            "TASK" => {
                let label = parts[1].to_string();
                let ct: Vec<u8> = parts[2].bytes().map(|b| b - b'A').collect();
                tasks.push((label, ct));
            }
            _ => panic!("Unknown directive: {}", parts[0]),
        }
    }

    let k4_task = tasks
        .iter()
        .find(|(l, _)| l == "real_k4")
        .expect("real_k4 task required");

    // 1. Small-catalog brute-force oracle on real_k4 + first planted positive
    let mut oracle_reports = Vec::new();
    for (olabel, oct) in [
        ("oracle_k4", &k4_task.1),
        ("oracle_planted_1", &tasks[0].1),
    ] {
        // Ensure oracle_ids includes any true planted pair if present by testing fixed oracle_ids
        let (bf_gf2, bf_inv, bf_triples) =
            brute_force_oracle(oct, &cribs, &inv_maps, &flags, &oracle_ids);
        let sj = sweep_ciphertext_all_pairs(
            oct,
            &cribs,
            &inv_maps,
            &flags,
            Some(&oracle_ids),
            threads.min(2),
        );
        let mut sj_triples: Vec<(usize, usize, usize)> = sj
            .witnesses
            .iter()
            .map(|w| (w.align, w.pt_idx, w.ct_idx))
            .collect();
        sj_triples.sort();
        assert_eq!(bf_gf2, sj.total.gf2, "Oracle GF(2) mismatch on {}", olabel);
        assert_eq!(
            bf_inv, sj.total.inv_z26,
            "Oracle inv_z26 mismatch on {}",
            olabel
        );
        assert_eq!(
            bf_triples, sj_triples,
            "Oracle witness triples mismatch on {}",
            olabel
        );
        oracle_reports.push(format!(
            "{{\"label\":\"{}\",\"subset_size\":{},\"settings_checked\":{},\"bf_gf2\":{},\"sig_gf2\":{},\"bf_inv_z26\":{},\"sig_inv_z26\":{},\"discrepancies\":0,\"passed\":true}}",
            olabel,
            oracle_ids.len(),
            oracle_ids.len() * oracle_ids.len() * 3,
            bf_gf2,
            sj.total.gf2,
            bf_inv,
            sj.total.inv_z26
        ));
    }

    // 2. Full M x M x 3 sweeps for all tasks
    let mut task_jsons = Vec::new();
    for (idx, (label, ct)) in tasks.iter().enumerate() {
        eprintln!(
            "[{}/{}] Running full {}x{}x3 sweep for '{}' ({} threads)...",
            idx + 1,
            tasks.len(),
            m_cat,
            m_cat,
            label,
            threads
        );
        let res = sweep_ciphertext_all_pairs(ct, &cribs, &inv_maps, &flags, None, threads);
        eprintln!(
            "  -> {:.2}s | GF(2)={} | GF(13)_r0={} | GF(13)_all3={} | inv_Z26={}",
            res.elapsed_sec,
            res.total.gf2,
            res.total.gf13_r0,
            res.total.gf13_all3,
            res.total.inv_z26
        );
        task_jsons.push(format_sweep_json(label, &res));
    }

    let out_json = format!(
        "{{\n  \"catalog_size\": {},\n  \"threads\": {},\n  \"oracles\": [{}],\n  \"tasks\": [\n    {}\n  ]\n}}\n",
        m_cat,
        threads,
        oracle_reports.join(", "),
        task_jsons.join(",\n    ")
    );
    fs::write(&args[3], out_json).expect("write out_json");
}
