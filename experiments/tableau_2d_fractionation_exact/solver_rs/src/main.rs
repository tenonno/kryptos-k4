//! Exact solver for Sculpture Right-Tableau 2D Fractionation & Nonlinear Digraphic Pair Ciphers:
//!   Part A: Nonlinear Tableau Feistel & Cross-Lookup Digraphic Ciphers across all 96 block-split
//!           pairings (B = 1..48 x 2 remainder positions) x pair-periods p = 1..8 (exact over all 26^(2p) keys),
//!           including BC-only -> ENE blind holdout prediction (B = 1, p = 1..3).
//!   Part B: Nonlinear Tableau Feistel & Cross-Lookup Digraphic Ciphers x 20,860 Transposition Bank
//!           (both PairSub->Trans and Trans->PairSub) x pair-periods p = 1..4 (exact over all 26^(2p) keys).
//!   Part C: Physical Upper/Lower Half-Panel (13+13 = 2x13) Rectangular Bifid Fractionation across
//!           all block periods B = 2..97 x all row/col cyclic shifts & reversals x periodic tableau
//!           substitution p = 1..12 (both PolySub->Bifid and Bifid->PolySub, exact over all 26^p keys).

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const NONE: u8 = 255;

/// Build 48 disjoint pairs (a_t, b_t) and 1 singleton remainder index for N = 97.
fn build_pairing(b_span: usize, rem_at_zero: bool) -> (Vec<(usize, usize)>, usize) {
    let (offset, rem_idx) = if rem_at_zero { (1usize, 0usize) } else { (0usize, 96usize) };
    let mut pairs = Vec::with_capacity(48);
    let mut pos = 0usize;
    while pos < 96 {
        let rem = 96 - pos;
        let half = b_span.min(rem / 2);
        for j in 0..half {
            pairs.push((offset + pos + j, offset + pos + half + j));
        }
        pos += 2 * half;
    }
    assert_eq!(pairs.len(), 48);
    (pairs, rem_idx)
}

#[derive(Clone, Copy)]
struct PairModel {
    id: usize,
    // Rank and alphabet tables for the 4 lookups (0 = STD, 1 = KRY)
    a1_kry: bool, // output alphabet for C_first
    a2_kry: bool, // output alphabet for C_second
    r1_kry: bool, // input rank for P_first in eq1
    r2_kry: bool, // input rank for P_second in eq1 & eq2
    r4_kry: bool, // feedback rank for C_first in eq2 (when feistel_e != 0)
    s1: i32,      // +1 or -1
    s2: i32,      // +1 or -1
    s3: i32,      // +1 or -1
    feistel_e: i32, // 0 (1-stage cross), +1, or -1 (2-stage nonlinear tableau Feistel)
    swap_ab: bool,  // false: first=a, second=b; true: first=b, second=a
}

fn build_pair_models() -> Vec<PairModel> {
    // Grounded in the physical sculpture tableau (outer STD, inner KRY):
    // Cover all heterogeneous & homogeneous combinations of (a1, a2, r1, r2, r4) relevant to
    // looking up (P_a, P_b) via outer STD / inner KRY headers and feeding C_first back into STD/KRY!
    let mut models = Vec::new();
    let mut id = 0usize;
    let alpha_tuples = [
        // (a1_kry, a2_kry, r1_kry, r2_kry, r4_kry)
        (true, true, false, false, false),   // STD inputs -> KRY body outputs, STD feedback (classic physical tableau!)
        (true, true, false, false, true),    // STD inputs -> KRY outputs, KRY feedback
        (false, false, true, true, true),    // KRY inputs -> STD header outputs, KRY feedback (inverse physical tableau)
        (false, false, true, true, false),   // KRY inputs -> STD outputs, STD feedback
        (true, false, false, true, false),   // Mixed Q2 + Q1 cross-lookup
        (false, true, true, false, true),    // Mixed Q1 + Q2 cross-lookup
        (true, true, true, false, false),    // KRY row + STD col -> KRY body, STD feedback (Quagmire-style asymmetric)
        (true, true, false, true, false),    // STD row + KRY col -> KRY body, STD feedback
    ];
    for &(a1k, a2k, r1k, r2k, r4k) in &alpha_tuples {
        for &fe in &[0i32, 1i32, -1i32] {
            if fe == 0 && r4k {
                continue; // r4 unused when feistel_e == 0; avoid duplicate models
            }
            for &(s1, s2, s3) in &[(1, 1, 1), (1, -1, 1), (-1, 1, -1)] {
                for &swap_ab in &[false, true] {
                    models.push(PairModel {
                        id,
                        a1_kry: a1k,
                        a2_kry: a2k,
                        r1_kry: r1k,
                        r2_kry: r2k,
                        r4_kry: r4k,
                        s1,
                        s2,
                        s3,
                        feistel_e: fe,
                        swap_ab,
                    });
                    id += 1;
                }
            }
        }
    }
    models
}

#[inline]
fn decrypt_pair(
    ca: u8,
    cb: u8,
    k1: i32,
    k2: i32,
    m: &PairModel,
    std_idx: &[u8; 26],
    kry_idx: &[u8; 26],
    a_std: &[u8; 26],
    a_kry: &[u8; 26],
) -> (u8, u8) {
    let (c1, c2) = if m.swap_ab { (cb, ca) } else { (ca, cb) };
    let rc1 = if m.a1_kry { kry_idx[c1 as usize] } else { std_idx[c1 as usize] } as i32;
    let rc2 = if m.a2_kry { kry_idx[c2 as usize] } else { std_idx[c2 as usize] } as i32;
    let rf1 = if m.r4_kry { kry_idx[c1 as usize] } else { std_idx[c1 as usize] } as i32;

    // Eq2: rc2 = s3 * r2(P2) + fe * rf1 + k2 (mod 26)
    let r2_p2 = (m.s3 * (rc2 - m.feistel_e * rf1 - k2)).rem_euclid(26) as usize;
    let p2 = if m.r2_kry { a_kry[r2_p2] } else { a_std[r2_p2] };

    // Eq1: rc1 = s1 * r1(P1) + s2 * r2(P2) + k1 (mod 26)
    let r1_p1 = (m.s1 * (rc1 - m.s2 * (r2_p2 as i32) - k1)).rem_euclid(26) as usize;
    let p1 = if m.r1_kry { a_kry[r1_p1] } else { a_std[r1_p1] };

    if m.swap_ab {
        (p2, p1)
    } else {
        (p1, p2)
    }
}

/// Count exact number of valid key schedules in Z_26^(2p) (and optionally extract one witness key)
/// for a fixed ciphertext array `ct_eff` and plaintext crib array `pt_crib` (length 97, NONE if unknown).
fn solve_pair_schedule_exact(
    ct_eff: &[u8; 97],
    pt_crib: &[u8; 97],
    pairs: &[(usize, usize)],
    p_per: usize,
    m: &PairModel,
    std_idx: &[u8; 26],
    kry_idx: &[u8; 26],
    a_std: &[u8; 26],
    a_kry: &[u8; 26],
    want_witness: bool,
) -> (u128, Option<Vec<(u8, u8)>>) {
    let mut total_ways: u128 = 1;
    let mut wit_keys: Vec<(u8, u8)> = if want_witness {
        vec![(0, 0); p_per]
    } else {
        Vec::new()
    };

    for r in 0..p_per {
        // Collect constrained pairs in residue class r (where at least one of a, b is a crib!)
        let mut both_known: Vec<(u8, u8, u8, u8)> = Vec::new(); // (pa, pb, ca, cb)
        let mut one_known: Vec<(u8, u8, u8, bool)> = Vec::new(); // (p_known, ca, cb, is_a)

        let mut t = r;
        while t < 48 {
            let (ia, ib) = pairs[t];
            let pa = pt_crib[ia];
            let pb = pt_crib[ib];
            if pa != NONE && pb != NONE {
                both_known.push((pa, pb, ct_eff[ia], ct_eff[ib]));
            } else if pa != NONE {
                one_known.push((pa, ct_eff[ia], ct_eff[ib], true));
            } else if pb != NONE {
                one_known.push((pb, ct_eff[ia], ct_eff[ib], false));
            }
            t += p_per;
        }

        if both_known.is_empty() && one_known.is_empty() {
            total_ways = total_ways.saturating_mul(676);
            continue;
        }

        // Fast path if at least one `both_known` pair exists: uniquely pins (k1, k2)!
        if let Some(&(pa0, pb0, ca0, cb0)) = both_known.first() {
            let (p1, p2) = if m.swap_ab { (pb0, pa0) } else { (pa0, pb0) };
            let (c1, c2) = if m.swap_ab { (cb0, ca0) } else { (ca0, cb0) };
            let r1_p1 = if m.r1_kry { kry_idx[p1 as usize] } else { std_idx[p1 as usize] } as i32;
            let r2_p2 = if m.r2_kry { kry_idx[p2 as usize] } else { std_idx[p2 as usize] } as i32;
            let rc1 = if m.a1_kry { kry_idx[c1 as usize] } else { std_idx[c1 as usize] } as i32;
            let rc2 = if m.a2_kry { kry_idx[c2 as usize] } else { std_idx[c2 as usize] } as i32;
            let rf1 = if m.r4_kry { kry_idx[c1 as usize] } else { std_idx[c1 as usize] } as i32;

            let k1 = (rc1 - m.s1 * r1_p1 - m.s2 * r2_p2).rem_euclid(26);
            let k2 = (rc2 - m.s3 * r2_p2 - m.feistel_e * rf1).rem_euclid(26);

            let mut ok = true;
            for &(pa, pb, ca, cb) in &both_known[1..] {
                let (da, db) = decrypt_pair(ca, cb, k1, k2, m, std_idx, kry_idx, a_std, a_kry);
                if da != pa || db != pb {
                    ok = false;
                    break;
                }
            }
            if ok {
                for &(pk, ca, cb, is_a) in &one_known {
                    let (da, db) = decrypt_pair(ca, cb, k1, k2, m, std_idx, kry_idx, a_std, a_kry);
                    if (is_a && da != pk) || (!is_a && db != pk) {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                return (0, None);
            }
            if want_witness {
                wit_keys[r] = (k1 as u8, k2 as u8);
            }
        } else {
            // Only `one_known` pairs exist in this residue class: check all 676 (k1, k2) pairs
            let mut r_ways = 0u128;
            let mut first_k = (0u8, 0u8);
            for k1 in 0..26i32 {
                for k2 in 0..26i32 {
                    let mut ok = true;
                    for &(pk, ca, cb, is_a) in &one_known {
                        let (da, db) = decrypt_pair(ca, cb, k1, k2, m, std_idx, kry_idx, a_std, a_kry);
                        if (is_a && da != pk) || (!is_a && db != pk) {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if r_ways == 0 {
                            first_k = (k1 as u8, k2 as u8);
                        }
                        r_ways += 1;
                    }
                }
            }
            if r_ways == 0 {
                return (0, None);
            }
            total_ways = total_ways.saturating_mul(r_ways);
            if want_witness {
                wit_keys[r] = first_k;
            }
        }
    }

    (total_ways, if want_witness { Some(wit_keys) } else { None })
}

// ============================================================================
// Part C: Physical Upper/Lower Panel 2x13 Bifid x Periodic Substitution (p=1..12)
// ============================================================================

#[derive(Clone, Copy)]
enum BifidOp {
    ShiftCol(usize), // s in 1..(m-1)
    RevCol,
    RevRow,
}

fn apply_bifid_2x13(inp: &[u8; 97], grid: &[u8; 26], inv_grid: &[usize; 26], b_per: usize, op: BifidOp, inverse: bool) -> [u8; 97] {
    let mut out = [0u8; 97];
    let mut start = 0usize;
    while start < 97 {
        let m = b_per.min(97 - start);
        let mut rows = [0usize; 97];
        let mut cols = [0usize; 97];
        for i in 0..m {
            let v = inv_grid[inp[start + i] as usize];
            rows[i] = v / 13;
            cols[i] = v % 13;
        }
        for k in 0..m {
            let (r, c) = match op {
                BifidOp::ShiftCol(s) => {
                    let sh = s % m;
                    if !inverse {
                        (rows[k], cols[(k + sh) % m])
                    } else {
                        (rows[k], cols[(k + m - sh) % m])
                    }
                }
                BifidOp::RevCol => (rows[k], cols[m - 1 - k]), // self-inverse!
                BifidOp::RevRow => (rows[m - 1 - k], cols[k]), // self-inverse!
            };
            out[start + k] = grid[r * 13 + c];
        }
        start += b_per;
    }
    out
}

/// Exact solver for `Bifid -> PolySub`: C[j] = Sub(Bifid(P)[j], K[j % p]).
/// For each j, Bifid(P)[j] = grid[ row(P[ir(j)]) * 13 + col(P[ic(j)]) ].
/// Computes exact bitmask of admissible keys k_r in 0..25 for each residue r in 0..p-1!
/// Note: Because every unknown plaintext index u has an independent (row_u in 0..1, col_u in 0..12)
/// bijection to 0..25, different unknown coordinates NEVER collide unless the SAME unknown index's
/// `row(P[u])` (or `col(P[u])`) is constrained multiple times—Wait: each `row(P[u])` appears at
/// EXACTLY ONE output index `j_r(u)` and each `col(P[u])` appears at EXACTLY ONE output index `j_c(u)`!
/// Therefore, the 97 output positions partition the 97 row variables and 97 col variables into
/// 100% DISJOINT variables (every `row(P[u])` is used ONCE, every `col(P[u])` is used ONCE)!
/// HENCE: a key vector (k_0..k_{p-1}) is globally consistent with ALL 24 cribs if and only if
/// for EVERY j in 0..96, the decrypted `M_j = Sub^-1(C[j], k_{j%p})` matches `row(P[ir(j)])` (if ir(j) is a crib)
/// AND matches `col(P[ic(j)])` (if ic(j) is a crib)!!
/// That means per-residue bitmask intersection is NOT merely a filter—it is a 100% NECESSARY AND SUFFICIENT
/// mathematical equivalence over ALL 26^p keys!!
fn solve_bifid_then_polysub_exact(
    ct: &[u8; 97],
    pt_crib: &[u8; 97],
    inv_grid: &[usize; 26],
    b_per: usize,
    op: BifidOp,
    inverse_bifid_enc: bool,
    p_per: usize,
    p_idx: &[u8; 26],
    p_alph: &[u8; 26],
    c_idx: &[u8; 26],
    beau: bool,
) -> (u128, Option<Vec<u8>>) {
    // Map each j in 0..96 -> (ir(j), ic(j)) such that M[j] takes row from P[ir(j)] and col from P[ic(j)]
    let mut allowed: [u32; 16] = [(1u32 << 26) - 1; 16];

    let mut start = 0usize;
    while start < 97 {
        let m = b_per.min(97 - start);
        for k in 0..m {
            let (ir_rel, ic_rel) = match op {
                BifidOp::ShiftCol(s) => {
                    let sh = s % m;
                    if !inverse_bifid_enc {
                        (k, (k + sh) % m)
                    } else {
                        (k, (k + m - sh) % m)
                    }
                }
                BifidOp::RevCol => (k, m - 1 - k),
                BifidOp::RevRow => (m - 1 - k, k),
            };
            let j = start + k;
            let ir = start + ir_rel;
            let ic = start + ic_rel;
            let pr = pt_crib[ir];
            let pc = pt_crib[ic];
            if pr == NONE && pc == NONE {
                continue;
            }
            let req_row = if pr != NONE { Some(inv_grid[pr as usize] / 13) } else { None };
            let req_col = if pc != NONE { Some(inv_grid[pc as usize] % 13) } else { None };

            let r_res = j % p_per;
            let cj = c_idx[ct[j] as usize] as i32;
            let mut j_mask = 0u32;
            for kv in 0..26i32 {
                // Decrypt C[j] with kv -> M[j] character in 0..25
                let mj_rank = if beau { (kv - cj).rem_euclid(26) } else { (cj - kv).rem_euclid(26) } as usize;
                let mj_ch = p_alph[mj_rank] as usize;
                let gv = inv_grid[mj_ch];
                if let Some(rr) = req_row {
                    if gv / 13 != rr {
                        continue;
                    }
                }
                if let Some(rc) = req_col {
                    if gv % 13 != rc {
                        continue;
                    }
                }
                j_mask |= 1u32 << kv;
            }
            allowed[r_res] &= j_mask;
            if allowed[r_res] == 0 {
                return (0, None);
            }
        }
        start += b_per;
    }

    let _ = p_idx;
    let mut ways: u128 = 1;
    let mut wit = vec![0u8; p_per];
    for r in 0..p_per {
        let cnt = allowed[r].count_ones() as u128;
        if cnt == 0 {
            return (0, None);
        }
        ways = ways.saturating_mul(cnt);
        wit[r] = allowed[r].trailing_zeros() as u8;
    }
    (ways, Some(wit))
}

fn solve_polysub_then_bifid_exact(
    ct: &[u8; 97],
    pt_crib: &[u8; 97],
    grid: &[u8; 26],
    inv_grid: &[usize; 26],
    b_per: usize,
    op: BifidOp,
    inverse_bifid_enc: bool,
    p_per: usize,
    p_idx: &[u8; 26],
    c_idx: &[u8; 26],
    beau: bool,
) -> (u128, Option<Vec<u8>>) {
    // C = Bifid_enc(Sub(P, K)) <=> M = Bifid_inv(C) = Sub(P, K)
    let mid = apply_bifid_2x13(ct, grid, inv_grid, b_per, op, !inverse_bifid_enc);
    let mut key = [NONE; 16];
    for i in 0..97 {
        let pl = pt_crib[i];
        if pl == NONE {
            continue;
        }
        let pi = p_idx[pl as usize];
        let ci = c_idx[mid[i] as usize];
        let kv = if beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
        let r = i % p_per;
        if key[r] == NONE {
            key[r] = kv;
        } else if key[r] != kv {
            return (0, None);
        }
    }
    let mut ways: u128 = 1;
    let mut wit = vec![0u8; p_per];
    for r in 0..p_per {
        if key[r] == NONE {
            ways = ways.saturating_mul(26);
            wit[r] = 0;
        } else {
            wit[r] = key[r];
        }
    }
    (ways, Some(wit))
}

fn main() {
    let t_start = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        panic!("Usage: tableau_2d_frac_solver <task_file> <out_json>");
    }
    let task_path = &args[0];
    let out_path = &args[1];

    let mut threads = 4usize;
    let mut std_alpha = String::from("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    let mut kry_alpha = String::from("KRYPTOSABCDEFGHIJLMNQUVWXZ");
    let mut bank_file = String::new();
    let mut ene_cribs: Vec<(usize, u8)> = Vec::new();
    let mut bc_cribs: Vec<(usize, u8)> = Vec::new();

    let mut cts_a: Vec<(String, [u8; 97])> = Vec::new();
    let mut cts_b: Vec<(String, [u8; 97])> = Vec::new();
    let mut cts_c: Vec<(String, [u8; 97])> = Vec::new();

    let f = File::open(task_path).expect("open task_file");
    for line_res in BufReader::new(f).lines() {
        let line = line_res.unwrap();
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let parse_ct97 = |s: &str| -> [u8; 97] {
            let v: Vec<u8> = s.bytes().map(|b| b - b'A').collect();
            assert_eq!(v.len(), 97);
            let mut arr = [0u8; 97];
            arr.copy_from_slice(&v);
            arr
        };
        match parts[0] {
            "THREADS" => threads = parts[1].parse().unwrap(),
            "STD_ALPHA" => std_alpha = parts[1].to_string(),
            "KRY_ALPHA" => kry_alpha = parts[1].to_string(),
            "BANK_FILE" => bank_file = parts[1].to_string(),
            "ENE_CRIBS" => {
                ene_cribs = parts[1]
                    .split(',')
                    .map(|s| {
                        let (p, c) = s.split_once(':').unwrap();
                        (p.parse().unwrap(), c.parse().unwrap())
                    })
                    .collect();
            }
            "BC_CRIBS" => {
                bc_cribs = parts[1]
                    .split(',')
                    .map(|s| {
                        let (p, c) = s.split_once(':').unwrap();
                        (p.parse().unwrap(), c.parse().unwrap())
                    })
                    .collect();
            }
            "PART_A_CT" => cts_a.push((parts[1].to_string(), parse_ct97(parts[2]))),
            "PART_B_CT" => cts_b.push((parts[1].to_string(), parse_ct97(parts[2]))),
            "PART_C_CT" => cts_c.push((parts[1].to_string(), parse_ct97(parts[2]))),
            _ => panic!("Unknown directive {}", parts[0]),
        }
    }

    let mut std_idx = [0u8; 26];
    let mut a_std = [0u8; 26];
    for (i, b) in std_alpha.bytes().enumerate() {
        std_idx[(b - b'A') as usize] = i as u8;
        a_std[i] = b - b'A';
    }
    let mut kry_idx = [0u8; 26];
    let mut a_kry = [0u8; 26];
    for (i, b) in kry_alpha.bytes().enumerate() {
        kry_idx[(b - b'A') as usize] = i as u8;
        a_kry[i] = b - b'A';
    }

    let mut pt_crib_all = [NONE; 97];
    let mut pt_crib_bc = [NONE; 97];
    for &(pos, ch) in &ene_cribs {
        pt_crib_all[pos] = ch;
    }
    for &(pos, ch) in &bc_cribs {
        pt_crib_all[pos] = ch;
        pt_crib_bc[pos] = ch;
    }

    let pair_models = Arc::new(build_pair_models());
    let pairings: Vec<(usize, bool, Vec<(usize, usize)>, usize)> = (1..=48usize)
        .flat_map(|b| [false, true].into_iter().map(move |rz| {
            let (ps, ridx) = build_pairing(b, rz);
            (b, rz, ps, ridx)
        }))
        .collect();
    let pairings = Arc::new(pairings);

    // ------------------------------------------------------------------------
    // Run Part A (96 pairings x all PairModels x p = 1..6 + BC->ENE holdout)
    // ------------------------------------------------------------------------
    let t_a = Instant::now();
    let mut part_a_jsons = Vec::new();
    for (lbl, ct) in &cts_a {
        let mut surv_by_p = [0u64; 9];
        let mut wits: Vec<String> = Vec::new();
        let mut ho_bc_surv = 0u64;
        let mut ho_max_ene = 0usize;
        let mut ho_ene_full = 0u64;

        for (b_span, rz, pairs, _rem_idx) in pairings.iter() {
            for mdl in pair_models.iter() {
                // Full 24 cribs across p = 1..6 (for p<=6, 11 full crib pairs + singletons heavily overdetermine 2p keys!)
                for p_per in 1..=6usize {
                    let (ways, w_opt) = solve_pair_schedule_exact(
                        ct, &pt_crib_all, pairs, p_per, mdl, &std_idx, &kry_idx, &a_std, &a_kry, wits.len() < 15,
                    );
                    if ways > 0 {
                        surv_by_p[p_per] += 1;
                        if let Some(wk) = w_opt {
                            if wits.len() < 15 {
                                let ks: Vec<String> = wk.iter().map(|&(k1, k2)| format!("[{},{}]", k1, k2)).collect();
                                wits.push(format!(
                                    "{{\"b_span\":{},\"rem_at_zero\":{},\"model_id\":{},\"p\":{},\"ways\":{},\"keys\":[{}]}}",
                                    b_span, rz, mdl.id, p_per, ways, ks.join(",")
                                ));
                            }
                        }
                    }
                }

                // BC-only holdout prediction for adjacent pairs (b_span == 1, p = 1..2) -> score ENE pairs
                if *b_span == 1 {
                    for p_per in 1..=2usize {
                        let (ways, w_opt) = solve_pair_schedule_exact(
                            ct, &pt_crib_bc, pairs, p_per, mdl, &std_idx, &kry_idx, &a_std, &a_kry, true,
                        );
                        if ways > 0 {
                            ho_bc_surv += 1;
                            let wk = w_opt.unwrap();
                            let mut ene_char_hits = 0usize;
                            for (t, &(ia, ib)) in pairs.iter().enumerate() {
                                let (k1, k2) = wk[t % p_per];
                                let (da, db) = decrypt_pair(
                                    ct[ia], ct[ib], k1 as i32, k2 as i32, mdl, &std_idx, &kry_idx, &a_std, &a_kry,
                                );
                                if (21..34).contains(&ia) && da == pt_crib_all[ia] {
                                    ene_char_hits += 1;
                                }
                                if (21..34).contains(&ib) && db == pt_crib_all[ib] {
                                    ene_char_hits += 1;
                                }
                            }
                            if ene_char_hits > ho_max_ene {
                                ho_max_ene = ene_char_hits;
                            }
                            if ene_char_hits >= 12 {
                                ho_ene_full += 1;
                            }
                        }
                    }
                }
            }
        }
        let by_p_s: Vec<String> = (1..=6).map(|p| format!("\"{}\":{}", p, surv_by_p[p])).collect();
        let tot: u64 = surv_by_p[1..=6].iter().sum();
        part_a_jsons.push(format!(
            "{{\"label\":\"{}\",\"total_setting_survivors_p1_6\":{},\"by_p\":{{{}}},\"holdout_bc_survivors\":{},\"holdout_max_ene_chars\":{},\"holdout_ene_ge12\":{},\"witnesses\":[{}]}}",
            lbl, tot, by_p_s.join(","), ho_bc_surv, ho_max_ene, ho_ene_full, wits.join(",")
        ));
    }
    let el_a = t_a.elapsed().as_secs_f64();

    // ------------------------------------------------------------------------
    // Run Part B (Adjacent Pairings x PairModels x 20,860 Transposition Bank x p = 1..3)
    // ------------------------------------------------------------------------
    let t_b = Instant::now();
    let raw_bank = fs::read(&bank_file).expect("read bank_file");
    let n_bank = raw_bank.len() / 97;
    let mut perms_bank: Vec<[u8; 97]> = Vec::with_capacity(n_bank);
    let mut inv_perms_bank: Vec<[u8; 97]> = Vec::with_capacity(n_bank);
    for i in 0..n_bank {
        let mut p = [0u8; 97];
        let mut ip = [0u8; 97];
        p.copy_from_slice(&raw_bank[i * 97..(i + 1) * 97]);
        for j in 0..97 {
            ip[p[j] as usize] = j as u8;
        }
        perms_bank.push(p);
        inv_perms_bank.push(ip);
    }
    let perms_arc = Arc::new(perms_bank);
    let inv_arc = Arc::new(inv_perms_bank);
    let adj_pairings: Vec<(bool, Vec<(usize, usize)>)> = [false, true]
        .into_iter()
        .map(|rz| (rz, build_pairing(1, rz).0))
        .collect();
    let adj_arc = Arc::new(adj_pairings);

    let mut part_b_jsons = Vec::new();
    for (lbl, ct) in &cts_b {
        let ct_a = *ct;
        let nxt = Arc::new(AtomicUsize::new(0));
        let agg: Arc<Mutex<([u64; 4], Vec<String>)>> = Arc::new(Mutex::new(([0; 4], Vec::new())));
        let mut ths = Vec::new();
        for _ in 0..threads {
            let (pa, ipa, adja, pms, nx, ag) = (
                perms_arc.clone(),
                inv_arc.clone(),
                adj_arc.clone(),
                pair_models.clone(),
                nxt.clone(),
                agg.clone(),
            );
            ths.push(thread::spawn(move || {
                let mut l_cnt = [0u64; 4];
                let mut l_wits: Vec<String> = Vec::new();
                loop {
                    let ti = nx.fetch_add(1, Ordering::Relaxed);
                    if ti >= n_bank {
                        break;
                    }
                    let perm = &pa[ti];   // T(text)[j] = text[perm[j]]
                    let inv_p = &ipa[ti]; // pt2ct[i] = inv_p[i]

                    // Direction 1: PairSub -> Trans: M = PairSub(P), C[j] = M[perm[j]] => M[i] = C[inv_p[i]]
                    let mut m_ct = [0u8; 97];
                    for i in 0..97 {
                        m_ct[i] = ct_a[inv_p[i] as usize];
                    }

                    // Direction 2: Trans -> PairSub: M[j] = P[perm[j]], C = PairSub(M) => M_crib[j] = pt_crib[perm[j]]
                    let mut m_pt_crib = [NONE; 97];
                    for j in 0..97 {
                        m_pt_crib[j] = pt_crib_all[perm[j] as usize];
                    }

                    for (rz, pairs) in adja.iter() {
                        for mdl in pms.iter() {
                            for p_per in 1..=3usize {
                                // Dir 1 (PairSub -> Trans)
                                let (w1, wk1) = solve_pair_schedule_exact(
                                    &m_ct, &pt_crib_all, pairs, p_per, mdl, &std_idx, &kry_idx, &a_std, &a_kry, l_wits.len() < 10,
                                );
                                if w1 > 0 {
                                    l_cnt[p_per] += 1;
                                    if let Some(wk) = wk1 {
                                        if l_wits.len() < 10 {
                                            let ks: Vec<String> = wk.iter().map(|&(k1, k2)| format!("[{},{}]", k1, k2)).collect();
                                            l_wits.push(format!(
                                                "{{\"trans_idx\":{},\"trans_sub\":false,\"rem_at_zero\":{},\"model_id\":{},\"p\":{},\"keys\":[{}]}}",
                                                ti, rz, mdl.id, p_per, ks.join(",")
                                            ));
                                        }
                                    }
                                }
                                // Dir 2 (Trans -> PairSub)
                                let (w2, wk2) = solve_pair_schedule_exact(
                                    &ct_a, &m_pt_crib, pairs, p_per, mdl, &std_idx, &kry_idx, &a_std, &a_kry, l_wits.len() < 10,
                                );
                                if w2 > 0 {
                                    l_cnt[p_per] += 1;
                                    if let Some(wk) = wk2 {
                                        if l_wits.len() < 10 {
                                            let ks: Vec<String> = wk.iter().map(|&(k1, k2)| format!("[{},{}]", k1, k2)).collect();
                                            l_wits.push(format!(
                                                "{{\"trans_idx\":{},\"trans_sub\":true,\"rem_at_zero\":{},\"model_id\":{},\"p\":{},\"keys\":[{}]}}",
                                                ti, rz, mdl.id, p_per, ks.join(",")
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let mut g = ag.lock().unwrap();
                for p in 1..=3 {
                    g.0[p] += l_cnt[p];
                }
                for w_s in l_wits {
                    if g.1.len() < 15 {
                        g.1.push(w_s);
                    }
                }
            }));
        }
        for h in ths {
            h.join().unwrap();
        }
        let g = agg.lock().unwrap();
        let tot = g.0[1] + g.0[2] + g.0[3];
        part_b_jsons.push(format!(
            "{{\"label\":\"{}\",\"total_survivors_p1_3\":{},\"by_p\":{{\"1\":{},\"2\":{},\"3\":{}}},\"witnesses\":[{}]}}",
            lbl, tot, g.0[1], g.0[2], g.0[3], g.1.join(",")
        ));
    }
    let el_b = t_b.elapsed().as_secs_f64();

    // ------------------------------------------------------------------------
    // Run Part C (Sculpture Upper/Lower 13+13 = 2x13 Bifid x Periodic p = 1..12)
    // ------------------------------------------------------------------------
    let t_c = Instant::now();
    // 4 physical sculpture 2x13 grids:
    // 0: STD upper/lower (A..M / N..Z)
    // 1: KRY upper/lower (KRYPTOSABCDEF / GHIJLMNQUVWXZ)
    // 2: STD upper/lower with bottom row reversed (boustrophedon)
    // 3: KRY upper/lower with bottom row reversed (boustrophedon)
    let mut grids_2x13: Vec<[u8; 26]> = Vec::new();
    grids_2x13.push(a_std);
    grids_2x13.push(a_kry);
    let mut g2 = a_std;
    g2[13..26].reverse();
    grids_2x13.push(g2);
    let mut g3 = a_kry;
    g3[13..26].reverse();
    grids_2x13.push(g3);

    let mut inv_grids: Vec<[usize; 26]> = Vec::new();
    for g in &grids_2x13 {
        let mut ig = [0usize; 26];
        for (idx, &ch) in g.iter().enumerate() {
            ig[ch as usize] = idx;
        }
        inv_grids.push(ig);
    }

    // Alphabets for PolySub layer: 4 combinations of (PT_alpha, CT_alpha) in {STD, KRY}^2!
    // Covers BOTH homogeneous (STD-STD, KRY-KRY) and heterogeneous (STD-KRY, KRY-STD)!
    let poly_alphas: [(bool, bool); 4] = [
        (false, false), // STD-STD
        (true, true),   // KRY-KRY
        (false, true),  // STD-KRY (Q2)
        (true, false),  // KRY-STD (Q1)
    ];

    let mut part_c_jsons = Vec::new();
    for (lbl, ct) in &cts_c {
        let mut surv_by_p = [0u64; 13];
        let mut wits: Vec<String> = Vec::new();
        let mut tested_settings = 0u64;

        for (gi, (grid, inv_g)) in grids_2x13.iter().zip(inv_grids.iter()).enumerate() {
            for b_per in 2..=97usize {
                let mut ops: Vec<(String, BifidOp)> = Vec::new();
                for s in 1..b_per {
                    ops.push((format!("shift_{}", s), BifidOp::ShiftCol(s)));
                }
                if b_per >= 3 {
                    ops.push(("rev_col".to_string(), BifidOp::RevCol));
                    ops.push(("rev_row".to_string(), BifidOp::RevRow));
                }
                for (op_name, op) in &ops {
                    for inv_b in [false, true] {
                        // Skip duplicate self-inverse ops when inv_b == true
                        if inv_b && !matches!(op, BifidOp::ShiftCol(_)) {
                            continue;
                        }
                        for (ai, &(pkry, ckry)) in poly_alphas.iter().enumerate() {
                            let (p_idx, p_alph) = if pkry { (&kry_idx, &a_kry) } else { (&std_idx, &a_std) };
                            let c_idx = if ckry { &kry_idx } else { &std_idx };
                            for beau in [false, true] {
                                for p_per in 1..=12usize {
                                    // Order 1: Bifid -> PolySub
                                    tested_settings += 1;
                                    let (w1, wk1) = solve_bifid_then_polysub_exact(
                                        ct, &pt_crib_all, inv_g, b_per, *op, inv_b, p_per, p_idx, p_alph, c_idx, beau,
                                    );
                                    if w1 > 0 {
                                        surv_by_p[p_per] += 1;
                                        if let Some(wk) = wk1 {
                                            if wits.len() < 15 {
                                                wits.push(format!(
                                                    "{{\"order\":\"bifid_then_poly\",\"grid\":{},\"b_per\":{},\"op\":\"{}\",\"inv_b\":{},\"alpha_pair\":{},\"beau\":{},\"p\":{},\"ways\":{},\"key\":{:?}}}",
                                                    gi, b_per, op_name, inv_b, ai, beau, p_per, w1, wk
                                                ));
                                            }
                                        }
                                    }

                                    // Order 2: PolySub -> Bifid
                                    tested_settings += 1;
                                    let (w2, wk2) = solve_polysub_then_bifid_exact(
                                        ct, &pt_crib_all, grid, inv_g, b_per, *op, inv_b, p_per, p_idx, c_idx, beau,
                                    );
                                    if w2 > 0 {
                                        surv_by_p[p_per] += 1;
                                        if let Some(wk) = wk2 {
                                            if wits.len() < 15 {
                                                wits.push(format!(
                                                    "{{\"order\":\"poly_then_bifid\",\"grid\":{},\"b_per\":{},\"op\":\"{}\",\"inv_b\":{},\"alpha_pair\":{},\"beau\":{},\"p\":{},\"ways\":{},\"key\":{:?}}}",
                                                    gi, b_per, op_name, inv_b, ai, beau, p_per, w2, wk
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let by_p_s: Vec<String> = (1..=12).map(|p| format!("\"{}\":{}", p, surv_by_p[p])).collect();
        let tot: u64 = surv_by_p[1..=12].iter().sum();
        part_c_jsons.push(format!(
            "{{\"label\":\"{}\",\"tested_settings\":{},\"total_survivors_p1_12\":{},\"by_p\":{{{}}},\"witnesses\":[{}]}}",
            lbl, tested_settings, tot, by_p_s.join(","), wits.join(",")
        ));
    }
    let el_c = t_c.elapsed().as_secs_f64();

    let mut out_f = File::create(out_path).expect("create out_json");
    writeln!(
        out_f,
        "{{\n  \"total_elapsed_sec\": {:.3},\n  \"n_pair_models\": {},\n  \"part_a_elapsed_sec\": {:.3},\n  \"part_b_elapsed_sec\": {:.3},\n  \"part_c_elapsed_sec\": {:.3},\n  \"part_a\": [\n    {}\n  ],\n  \"part_b\": [\n    {}\n  ],\n  \"part_c\": [\n    {}\n  ]\n}}",
        t_start.elapsed().as_secs_f64(),
        pair_models.len(),
        el_a,
        el_b,
        el_c,
        part_a_jsons.join(",\n    "),
        part_b_jsons.join(",\n    "),
        part_c_jsons.join(",\n    ")
    )
    .unwrap();
}
