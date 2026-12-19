//! Fast Exact Scanner for Sculpture Marker & Tableau Indirect Mechanisms:
//!   1. Wide Columnar Transpositions (W = 15..32 derived deterministically from sculpture rows,
//!      STD<->KRY converted marker phrases, K1-K3 instruction phrases, and anomaly-coordinate
//!      affine decimations; both 97-char and 98-char with leading '?') x ALL 4 alphabet pairs
//!      (STD/KRY homogeneous & heterogeneous) x:
//!        - Periodic substitution p = 1..12 (exact over all 26^p keys + BC-only -> ENE holdout)
//!        - PT/CT-Autokey L = 1..12 (all 26^L primers, both STD & KRY feedback axes, all 4 sign pairs)
//!   2. Non-uniform Marker-Offset Running Keys & Blank-Skip / Pass-Through Tableau Overlays
//!      x ALL 32 (A_C, A_P, A_K, sp, sk) models (with arbitrary constant shift d in Z_26) x 92 route maps!

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const NONE: u8 = 255;

#[derive(Clone)]
struct RouteMap {
    id: usize,
    c_pos: [usize; 24],
    k_pos: [usize; 24],
}

#[derive(Clone, Copy)]
struct Model32 {
    id: usize,
    ac: u8, // 0=STD, 1=KRY
    ap: u8,
    ak: u8,
    sp: i32,
    sk: i32,
}

fn build_32_models() -> Vec<Model32> {
    let mut out = Vec::with_capacity(32);
    let mut id = 0usize;
    for ac in 0..=1u8 {
        for ap in 0..=1u8 {
            for ak in 0..=1u8 {
                for &(sp, sk) in &[(1, 1), (-1, 1), (1, -1), (-1, -1)] {
                    out.push(Model32 { id, ac, ap, ak, sp, sk });
                    id += 1;
                }
            }
        }
    }
    out
}

/// Evaluate a set of fixed permutations `inv_perms` (each length `n`, where `n` is 97 or 98;
/// `pt2ct[ipt] = inv_perm[ipt]`) against `ct` (length `n`, with `WILD=255` allowed for '?' at index 0 in 98-char mode)
/// under all 4 alphabet pairs x Periodic (p=1..12 + BC->ENE holdout) AND PT/CT-Autokey (L=1..12).
fn eval_wide_perms_ct(
    label: &str,
    n: usize,
    ct: &[u8],
    ene_cribs: &[(usize, u8)],
    bc_cribs: &[(usize, u8)],
    inv_perms: &[Vec<u8>],
    std_idx: &[u8; 26],
    a_std: &[u8; 26],
    kry_idx: &[u8; 26],
    a_kry: &[u8; 26],
) -> String {
    let mut all_cribs = ene_cribs.to_vec();
    all_cribs.extend_from_slice(bc_cribs);
    let mut crib_at = vec![NONE; n];
    for &(pos, ch) in &all_cribs {
        crib_at[pos] = ch;
    }

    let alpha_pairs: [(bool, bool); 4] = [
        (false, false), // STD, STD
        (true, true),   // KRY, KRY
        (false, true),  // STD, KRY (Q2)
        (true, false),  // KRY, STD (Q1)
    ];

    let mut per_by_p = [0u64; 13];
    let mut ho_bc_surv = 0u64;
    let mut ho_max_ene = 0usize;
    let mut ho_ene13 = 0u64;
    let mut ak_ct_hits = 0u64;
    let mut ak_pt_hits = 0u64;
    let mut wits: Vec<String> = Vec::new();

    // 1) Periodic p = 1..12 + BC-only holdout across all periods p = 1..10 (and max_ene across all p=1..12!)
    for (ti, pt2ct) in inv_perms.iter().enumerate() {
        for (ap_id, &(pkry, ckry)) in alpha_pairs.iter().enumerate() {
            let p_idx = if pkry { kry_idx } else { std_idx };
            let c_idx = if ckry { kry_idx } else { std_idx };
            for beau in [false, true] {
                for trans_sub in [false, true] {
                    for p in 1..=12usize {
                        // Full 24 cribs
                        let mut key = [NONE; 16];
                        let mut ok = true;
                        for &(ipt, pl) in &all_cribs {
                            let ict = pt2ct[ipt] as usize;
                            let cl = ct[ict];
                            if cl == NONE {
                                continue; // '?' wildcard in 98-char layout
                            }
                            let pi = p_idx[pl as usize];
                            let ci = c_idx[cl as usize];
                            let kv = if beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                            let r = if trans_sub { ict % p } else { ipt % p };
                            if key[r] == NONE {
                                key[r] = kv;
                            } else if key[r] != kv {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            per_by_p[p] += 1;
                            if p <= 9 && wits.len() < 15 {
                                wits.push(format!(
                                    "{{\"kind\":\"periodic\",\"perm_idx\":{},\"n\":{},\"ap\":{},\"beau\":{},\"trans_sub\":{},\"p\":{},\"key\":{:?}}}",
                                    ti, n, ap_id, beau, trans_sub, p, &key[..p]
                                ));
                            }
                        }

                        // BC-only holdout prediction (p = 1..8: train strictly on BC 11 chars, score determined ENE chars!)
                        if p <= 8 {
                            let mut bkey = [NONE; 16];
                            let mut bok = true;
                            for &(ipt, pl) in bc_cribs {
                                let ict = pt2ct[ipt] as usize;
                                let cl = ct[ict];
                                if cl == NONE {
                                    continue;
                                }
                                let pi = p_idx[pl as usize];
                                let ci = c_idx[cl as usize];
                                let kv = if beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                                let r = if trans_sub { ict % p } else { ipt % p };
                                if bkey[r] == NONE {
                                    bkey[r] = kv;
                                } else if bkey[r] != kv {
                                    bok = false;
                                    break;
                                }
                            }
                            if bok {
                                ho_bc_surv += 1;
                                let mut eh = 0usize;
                                for &(ipt, pl) in ene_cribs {
                                    let ict = pt2ct[ipt] as usize;
                                    let cl = ct[ict];
                                    if cl == NONE {
                                        continue;
                                    }
                                    let r = if trans_sub { ict % p } else { ipt % p };
                                    let kv = bkey[r];
                                    if kv != NONE {
                                        let pi = p_idx[pl as usize];
                                        let ci = c_idx[cl as usize];
                                        let req = if beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                                        if kv == req {
                                            eh += 1;
                                        }
                                    }
                                }
                                if eh > ho_max_ene {
                                    ho_max_ene = eh;
                                }
                                if eh == 13 {
                                    ho_ene13 += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2) PT/CT-Autokey (L = 1..12) across all 4 (A_P, A_C) x 2 A_K x 4 signs x 2 orders!
    // Prebuild enc/dec tables for the 32 autokey alphabet-sign configs
    struct AkTbl {
        ap_id: usize,
        ak_kry: bool,
        sp: i32,
        sk: i32,
        enc: [[u8; 26]; 26],
        dec: [[u8; 26]; 26],
    }
    let mut ak_tbls: Vec<AkTbl> = Vec::with_capacity(32);
    for (ap_id, &(pkry, ckry)) in alpha_pairs.iter().enumerate() {
        let (r_p, a_p) = if pkry { (kry_idx, a_kry) } else { (std_idx, a_std) };
        let (r_c, a_c) = if ckry { (kry_idx, a_kry) } else { (std_idx, a_std) };
        for ak_kry in [false, true] {
            if pkry == ckry && ak_kry != pkry {
                // Still valid hybrid feedback! Keep all 32!
            }
            let r_k = if ak_kry { kry_idx } else { std_idx };
            for &(sp, sk) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
                let mut enc = [[0u8; 26]; 26];
                let mut dec = [[0u8; 26]; 26];
                for x in 0..26 {
                    for f in 0..26 {
                        let yc = (sp * (r_p[x] as i32) + sk * (r_k[f] as i32)).rem_euclid(26) as usize;
                        enc[x][f] = a_c[yc];
                    }
                }
                for y in 0..26 {
                    for f in 0..26 {
                        let xp = (sp * ((r_c[y] as i32) - sk * (r_k[f] as i32))).rem_euclid(26) as usize;
                        dec[y][f] = a_p[xp];
                    }
                }
                ak_tbls.push(AkTbl { ap_id, ak_kry, sp, sk, enc, dec });
            }
        }
    }

    // For 98-char mode where ct[0] == NONE ('?'), check all 26 substitutions for '?' (or for 97-char mode run once)
    let wild_pos: Option<usize> = ct.iter().position(|&c| c == NONE);
    let fill_range: Vec<u8> = if wild_pos.is_some() { (0..26u8).collect() } else { vec![0u8] };

    for &fill_ch in &fill_range {
        let mut ct_filled = ct.to_vec();
        if let Some(wp) = wild_pos {
            ct_filled[wp] = fill_ch;
        }
        for tbl in &ak_tbls {
            for lag in 1..=12usize {
                // Precompute Trans->Sub CT-AK fixed plaintext array once per (tbl, lag)!
                let mut ts_ctak_pt = vec![0u8; n];
                for j in lag..n {
                    ts_ctak_pt[j] = tbl.dec[ct_filled[j] as usize][ct_filled[j - lag] as usize];
                }
                // Precompute Trans->Sub PT-AK req_x0[j][ch] once per (tbl, lag)!
                let mut ts_ptak_req = vec![[NONE; 26]; n];
                for r in 0..lag {
                    for x0 in 0..26u8 {
                        let mut cur = x0;
                        let mut j = r;
                        while j < n {
                            if j > r {
                                cur = tbl.dec[ct_filled[j] as usize][cur as usize];
                            }
                            ts_ptak_req[j][cur as usize] = x0;
                            j += lag;
                        }
                    }
                }

                for (ti, pt2ct) in inv_perms.iter().enumerate() {
                    // A. Trans -> Sub, CT-AK (require >= 20 non-primer cribs constrained so primer drop doesn't trivially match;
                    //    actually check EXACT consistency, and record non_primer_eqs!)
                    let mut ok_ts_ct = true;
                    let mut eqs_ts_ct = 0usize;
                    for &(ipt, pl) in &all_cribs {
                        let ict = pt2ct[ipt] as usize;
                        if ict >= lag {
                            eqs_ts_ct += 1;
                            if ts_ctak_pt[ict] != pl {
                                ok_ts_ct = false;
                                break;
                            }
                        }
                    }
                    if ok_ts_ct {
                        ak_ct_hits += 1;
                        if wits.len() < 15 {
                            wits.push(format!(
                                "{{\"kind\":\"ct_ak_trans_sub\",\"perm_idx\":{},\"n\":{},\"fill\":{},\"ap\":{},\"ak_kry\":{},\"sp\":{},\"sk\":{},\"lag\":{},\"eqs\":{}}}",
                                ti, n, fill_ch, tbl.ap_id, tbl.ak_kry, tbl.sp, tbl.sk, lag, eqs_ts_ct
                            ));
                        }
                    }

                    // B. Trans -> Sub, PT-AK
                    let mut seen_x0 = [NONE; 16];
                    let mut ok_ts_pt = true;
                    for &(ipt, pl) in &all_cribs {
                        let ict = pt2ct[ipt] as usize;
                        let req = ts_ptak_req[ict][pl as usize];
                        let r = ict % lag;
                        if seen_x0[r] == NONE {
                            seen_x0[r] = req;
                        } else if seen_x0[r] != req {
                            ok_ts_pt = false;
                            break;
                        }
                    }
                    if ok_ts_pt {
                        ak_pt_hits += 1;
                        if wits.len() < 15 {
                            wits.push(format!(
                                "{{\"kind\":\"pt_ak_trans_sub\",\"perm_idx\":{},\"n\":{},\"fill\":{},\"ap\":{},\"ak_kry\":{},\"sp\":{},\"sk\":{},\"lag\":{}}}",
                                ti, n, fill_ch, tbl.ap_id, tbl.ak_kry, tbl.sp, tbl.sk, lag
                            ));
                        }
                    }

                    // C. Sub -> Trans, CT-AK (all K4 cribs have ipt >= 21 > 12 >= lag!)
                    let mut ok_st_ct = true;
                    for &(ipt, pl) in &all_cribs {
                        if ipt >= lag {
                            let y_prev = ct_filled[pt2ct[ipt - lag] as usize] as usize;
                            let y_cur = ct_filled[pt2ct[ipt] as usize];
                            if tbl.enc[pl as usize][y_prev] != y_cur {
                                ok_st_ct = false;
                                break;
                            }
                        }
                    }
                    if ok_st_ct {
                        ak_ct_hits += 1;
                        if wits.len() < 15 {
                            wits.push(format!(
                                "{{\"kind\":\"ct_ak_sub_trans\",\"perm_idx\":{},\"n\":{},\"fill\":{},\"ap\":{},\"ak_kry\":{},\"sp\":{},\"sk\":{},\"lag\":{}}}",
                                ti, n, fill_ch, tbl.ap_id, tbl.ak_kry, tbl.sp, tbl.sk, lag
                            ));
                        }
                    }

                    // D. Sub -> Trans, PT-AK
                    let mut ok_st_pt = true;
                    for r in 0..lag {
                        let mut prev: Option<usize> = None;
                        let mut i = r;
                        while i < n {
                            if crib_at[i] != NONE {
                                if let Some(i1) = prev {
                                    let mut x = crib_at[i1] as usize;
                                    let mut q = i1 + lag;
                                    while q <= i {
                                        let yq = ct_filled[pt2ct[q] as usize] as usize;
                                        x = tbl.dec[yq][x] as usize;
                                        q += lag;
                                    }
                                    if x as u8 != crib_at[i] {
                                        ok_st_pt = false;
                                        break;
                                    }
                                }
                                prev = Some(i);
                            }
                            i += lag;
                        }
                        if !ok_st_pt {
                            break;
                        }
                    }
                    if ok_st_pt {
                        ak_pt_hits += 1;
                        if wits.len() < 15 {
                            wits.push(format!(
                                "{{\"kind\":\"pt_ak_sub_trans\",\"perm_idx\":{},\"n\":{},\"fill\":{},\"ap\":{},\"ak_kry\":{},\"sp\":{},\"sk\":{},\"lag\":{}}}",
                                ti, n, fill_ch, tbl.ap_id, tbl.ak_kry, tbl.sp, tbl.sk, lag
                            ));
                        }
                    }
                }
            }
        }
    }

    let by_p_s: Vec<String> = (1..=12).map(|p| format!("\"{}\":{}", p, per_by_p[p])).collect();
    let per_p1_9: u64 = per_by_p[1..=9].iter().sum();
    format!(
        "{{\"label\":\"{}\",\"n\":{},\"periodic_p1_9\":{},\"periodic_by_p\":{{{}}},\"holdout_bc_survivors\":{},\"holdout_max_ene\":{},\"holdout_ene13\":{},\"ak_ct_hits\":{},\"ak_pt_hits\":{},\"witnesses\":[{}]}}",
        label,
        n,
        per_p1_9,
        by_p_s.join(","),
        ho_bc_surv,
        ho_max_ene,
        ho_ene13,
        ak_ct_hits,
        ak_pt_hits,
        wits.join(",")
    )
}

/// Evaluate a bank of 97-char running keys (each `u8` in `0..25`, or `254` meaning pass-through cell where C == P_mapped!)
/// across ALL 32 models (with arbitrary constant shift d in Z_26) x ALL 92 route maps!
fn eval_rk_streams_ct(
    label: &str,
    ct: &[u8; 97],
    crib_pt_24: &[u8; 24], // 13 ENE + 11 BC
    keys_97: &[[u8; 97]],
    maps: &[RouteMap],
    models: &[Model32],
    ranks: &[[u8; 26]; 2],
) -> String {
    let mut full24_hits = 0u64;
    let mut bc11_hits = 0u64;
    let mut bc11_max_ene = 0usize;
    let mut wits: Vec<String> = Vec::new();

    for (ki, kstream) in keys_97.iter().enumerate() {
        for mp in maps {
            for mdl in models {
                let rc = &ranks[mdl.ac as usize];
                let rp = &ranks[mdl.ap as usize];
                let rk = &ranks[mdl.ak as usize];

                // Check BC (indices 13..24 of crib_pt_24) for common constant offset d in 0..25!
                // Note: if kch == 254 (blank pass-through cell), require rc[C] == (mdl.sp * rp[P]) mod 26 (or skip constraint?
                // Wait: pass-through means C at that cell is unshifted by K, i.e., K_rank = 0 => d_req = (rc[C] - sp*rp[P]) mod 26
                // OR pure identity C_ch == P_ch independent of d! Let's handle 254 as literal pass-through `rc[c_ch] == rp[p_ch]`!).
                let mut d_bc: u8 = NONE;
                let mut bc_ok = true;
                for idx in 13..24usize {
                    let c_ch = ct[mp.c_pos[idx]];
                    let p_ch = crib_pt_24[idx];
                    let k_ch = kstream[mp.k_pos[idx]];
                    if k_ch == 254 {
                        if rc[c_ch as usize] != rp[p_ch as usize] {
                            bc_ok = false;
                            break;
                        }
                        continue;
                    }
                    let req_d = ((rc[c_ch as usize] as i32)
                        - mdl.sp * (rp[p_ch as usize] as i32)
                        - mdl.sk * (rk[k_ch as usize] as i32))
                        .rem_euclid(26) as u8;
                    if d_bc == NONE {
                        d_bc = req_d;
                    } else if d_bc != req_d {
                        bc_ok = false;
                        break;
                    }
                }
                if !bc_ok {
                    continue;
                }
                bc11_hits += 1;
                let eff_d = if d_bc == NONE { 0 } else { d_bc };
                let mut ene_score = 0usize;
                for idx in 0..13usize {
                    let c_ch = ct[mp.c_pos[idx]];
                    let p_ch = crib_pt_24[idx];
                    let k_ch = kstream[mp.k_pos[idx]];
                    if k_ch == 254 {
                        if rc[c_ch as usize] == rp[p_ch as usize] {
                            ene_score += 1;
                        }
                    } else {
                        let req_d = ((rc[c_ch as usize] as i32)
                            - mdl.sp * (rp[p_ch as usize] as i32)
                            - mdl.sk * (rk[k_ch as usize] as i32))
                            .rem_euclid(26) as u8;
                        if req_d == eff_d {
                            ene_score += 1;
                        }
                    }
                }
                if ene_score > bc11_max_ene {
                    bc11_max_ene = ene_score;
                }
                if ene_score == 13 {
                    full24_hits += 1;
                    if wits.len() < 15 {
                        wits.push(format!(
                            "{{\"key_idx\":{},\"map_id\":{},\"model_id\":{},\"d\":{}}}",
                            ki, mp.id, mdl.id, eff_d
                        ));
                    }
                }
            }
        }
    }

    format!(
        "{{\"label\":\"{}\",\"full24_hits\":{},\"bc11_hits\":{},\"bc11_max_ene\":{},\"witnesses\":[{}]}}",
        label,
        full24_hits,
        bc11_hits,
        bc11_max_ene,
        wits.join(",")
    )
}

fn main() {
    let t_start = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        panic!("Usage: tableau_marker_solver <task_file> <out_json>");
    }
    let task_path = &args[0];
    let out_path = &args[1];

    let mut threads = 4usize;
    let mut std_alpha = String::from("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    let mut kry_alpha = String::from("KRYPTOSABCDEFGHIJLMNQUVWXZ");
    let mut perm97_file = String::new();
    let mut perm98_file = String::new();
    let mut rk_b_file = String::new();
    let mut rk_c_file = String::new();
    let mut rk98_file = String::new();
    let mut maps_file = String::new();
    let mut ene_cribs: Vec<(usize, u8)> = Vec::new();
    let mut bc_cribs: Vec<(usize, u8)> = Vec::new();

    let mut cts_a97: Vec<(String, Vec<u8>)> = Vec::new();
    let mut cts_a98: Vec<(String, Vec<u8>)> = Vec::new();
    let mut cts_b: Vec<(String, [u8; 97])> = Vec::new();
    let mut cts_c: Vec<(String, [u8; 97])> = Vec::new();
    let mut cts_c98: Vec<(String, [u8; 98])> = Vec::new();

    let f = File::open(task_path).expect("open task_file");
    for line_res in BufReader::new(f).lines() {
        let line = line_res.unwrap();
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let parse_vec = |s: &str| -> Vec<u8> {
            s.bytes().map(|b| if b == b'?' { NONE } else { b - b'A' }).collect()
        };
        let parse_97 = |s: &str| -> [u8; 97] {
            let v = parse_vec(s);
            assert_eq!(v.len(), 97);
            let mut a = [0u8; 97];
            a.copy_from_slice(&v);
            a
        };
        let parse_98 = |s: &str| -> [u8; 98] {
            let v = parse_vec(s);
            assert_eq!(v.len(), 98);
            let mut a = [0u8; 98];
            a.copy_from_slice(&v);
            a
        };
        match parts[0] {
            "THREADS" => threads = parts[1].parse().unwrap(),
            "STD_ALPHA" => std_alpha = parts[1].to_string(),
            "KRY_ALPHA" => kry_alpha = parts[1].to_string(),
            "PERM97_FILE" => perm97_file = parts[1].to_string(),
            "PERM98_FILE" => perm98_file = parts[1].to_string(),
            "RK_B_FILE" => rk_b_file = parts[1].to_string(),
            "RK_C_FILE" => rk_c_file = parts[1].to_string(),
            "RK98_FILE" => rk98_file = parts[1].to_string(),
            "MAPS_FILE" => maps_file = parts[1].to_string(),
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
            "A97_CT" => cts_a97.push((parts[1].to_string(), parse_vec(parts[2]))),
            "A98_CT" => cts_a98.push((parts[1].to_string(), parse_vec(parts[2]))),
            "B_CT" => cts_b.push((parts[1].to_string(), parse_97(parts[2]))),
            "C_CT" => cts_c.push((parts[1].to_string(), parse_97(parts[2]))),
            "C98_CT" => cts_c98.push((parts[1].to_string(), parse_98(parts[2]))),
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
    let ranks = [std_idx, kry_idx];
    let models32 = Arc::new(build_32_models());

    let mut crib_pt_24 = [0u8; 24];
    for (i, &(_, ch)) in ene_cribs.iter().enumerate() {
        crib_pt_24[i] = ch;
    }
    for (i, &(_, ch)) in bc_cribs.iter().enumerate() {
        crib_pt_24[13 + i] = ch;
    }

    // Load maps_92.tsv
    let mut maps: Vec<RouteMap> = Vec::new();
    for line in fs::read_to_string(&maps_file).unwrap().lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let mid: usize = cols[0].parse().unwrap();
        let cv: Vec<usize> = cols[2].split(',').map(|x| x.parse().unwrap()).collect();
        let kv: Vec<usize> = cols[3].split(',').map(|x| x.parse().unwrap()).collect();
        let mut c_pos = [0usize; 24];
        let mut k_pos = [0usize; 24];
        c_pos.copy_from_slice(&cv);
        k_pos.copy_from_slice(&kv);
        maps.push(RouteMap { id: mid, c_pos, k_pos });
    }
    let maps_arc = Arc::new(maps);

    let load_perms = |path: &str, len: usize| -> Vec<Vec<u8>> {
        let raw = fs::read(path).unwrap();
        assert_eq!(raw.len() % len, 0);
        raw.chunks_exact(len).map(|c| c.to_vec()).collect()
    };
    let perms97 = Arc::new(load_perms(&perm97_file, 97));
    let perms98 = Arc::new(load_perms(&perm98_file, 98));

    let load_keys97 = |path: &str| -> Vec<[u8; 97]> {
        let raw = fs::read(path).unwrap();
        assert_eq!(raw.len() % 97, 0);
        raw.chunks_exact(97)
            .map(|c| {
                let mut a = [0u8; 97];
                a.copy_from_slice(c);
                a
            })
            .collect()
    };
    let keys_b = Arc::new(load_keys97(&rk_b_file));
    let keys_c = Arc::new(load_keys97(&rk_c_file));
    let raw98 = fs::read(&rk98_file).unwrap();
    assert_eq!(raw98.len() % 98, 0);
    let keys98: Vec<[u8; 98]> = raw98
        .chunks_exact(98)
        .map(|c| {
            let mut a = [0u8; 98];
            a.copy_from_slice(c);
            a
        })
        .collect();

    // Part A (97-char & 98-char wide columnar permutations in parallel over CTs)
    let t_a = Instant::now();
    let run_a_group = |cts: Vec<(String, Vec<u8>)>,
                       n: usize,
                       p_arc: Arc<Vec<Vec<u8>>>,
                       ene_v: Vec<(usize, u8)>,
                       bc_v: Vec<(usize, u8)>|
     -> Vec<String> {
        let cts_arc = Arc::new(cts);
        let ene_a = Arc::new(ene_v);
        let bc_a = Arc::new(bc_v);
        let out_v: Arc<Mutex<Vec<(usize, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let nxt = Arc::new(AtomicUsize::new(0));
        let mut hs = Vec::new();
        for _ in 0..threads {
            let (ca, pa, ea, ba, ov, nx) = (
                cts_arc.clone(),
                p_arc.clone(),
                ene_a.clone(),
                bc_a.clone(),
                out_v.clone(),
                nxt.clone(),
            );
            hs.push(thread::spawn(move || {
                loop {
                    let idx = nx.fetch_add(1, Ordering::Relaxed);
                    if idx >= ca.len() {
                        break;
                    }
                    let (lbl, ct_vec) = &ca[idx];
                    let js = eval_wide_perms_ct(lbl, n, ct_vec, &ea, &ba, &pa, &std_idx, &a_std, &kry_idx, &a_kry);
                    ov.lock().unwrap().push((idx, js));
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
        let mut v = out_v.lock().unwrap().clone();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|x| x.1).collect()
    };

    let ene98: Vec<(usize, u8)> = ene_cribs.iter().map(|&(p, c)| (p + 1, c)).collect();
    let bc98: Vec<(usize, u8)> = bc_cribs.iter().map(|&(p, c)| (p + 1, c)).collect();
    let a97_jsons = run_a_group(cts_a97, 97, perms97.clone(), ene_cribs.clone(), bc_cribs.clone());
    let a98_jsons = run_a_group(cts_a98, 98, perms98.clone(), ene98.clone(), bc98.clone());
    let el_a = t_a.elapsed().as_secs_f64();

    // Part B & Part C (97-char running keys x 32 models x 92 maps in parallel over CTs)
    let run_rk_group = |cts: Vec<(String, [u8; 97])>, k_arc: Arc<Vec<[u8; 97]>>| -> Vec<String> {
        let cts_arc = Arc::new(cts);
        let out_v: Arc<Mutex<Vec<(usize, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let nxt = Arc::new(AtomicUsize::new(0));
        let mut hs = Vec::new();
        for _ in 0..threads {
            let (ca, ka, ma, mda, ov, nx) = (
                cts_arc.clone(),
                k_arc.clone(),
                maps_arc.clone(),
                models32.clone(),
                out_v.clone(),
                nxt.clone(),
            );
            hs.push(thread::spawn(move || {
                loop {
                    let idx = nx.fetch_add(1, Ordering::Relaxed);
                    if idx >= ca.len() {
                        break;
                    }
                    let (lbl, ct_a) = &ca[idx];
                    let js = eval_rk_streams_ct(lbl, ct_a, &crib_pt_24, &ka, &ma, &mda, &ranks);
                    ov.lock().unwrap().push((idx, js));
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
        let mut v = out_v.lock().unwrap().clone();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|x| x.1).collect()
    };

    let t_b = Instant::now();
    let b_jsons = run_rk_group(cts_b, keys_b.clone());
    let el_b = t_b.elapsed().as_secs_f64();

    let t_c = Instant::now();
    let c_jsons = run_rk_group(cts_c, keys_c.clone());

    // Also evaluate 98-char ('?' + K4) direct & reversed 2D tableau overlays (cribs at +1: 22..35 and 64..75)
    let mut c98_jsons = Vec::new();
    for (lbl, ct98) in &cts_c98 {
        let mut full24_hits = 0u64;
        let mut bc11_hits = 0u64;
        let mut bc11_max_ene = 0usize;
        let mut wits = Vec::new();
        // Direct alignment (pos == pos) and reversed key alignment (97 - pos) on 98-char block
        for rev_k in [false, true] {
            for (ki, ks) in keys98.iter().enumerate() {
                for mdl in models32.iter() {
                    let rc = &ranks[mdl.ac as usize];
                    let rp = &ranks[mdl.ap as usize];
                    let rk = &ranks[mdl.ak as usize];
                    let mut d_bc: u8 = NONE;
                    let mut bok = true;
                    for &(pos, pch) in &bc98 {
                        let c_ch = ct98[pos];
                        let k_ch = ks[if rev_k { 97 - pos } else { pos }];
                        if k_ch == 254 {
                            if rc[c_ch as usize] != rp[pch as usize] {
                                bok = false;
                                break;
                            }
                            continue;
                        }
                        let req_d = ((rc[c_ch as usize] as i32)
                            - mdl.sp * (rp[pch as usize] as i32)
                            - mdl.sk * (rk[k_ch as usize] as i32))
                            .rem_euclid(26) as u8;
                        if d_bc == NONE {
                            d_bc = req_d;
                        } else if d_bc != req_d {
                            bok = false;
                            break;
                        }
                    }
                    if !bok {
                        continue;
                    }
                    bc11_hits += 1;
                    let eff_d = if d_bc == NONE { 0 } else { d_bc };
                    let mut es = 0usize;
                    for &(pos, pch) in &ene98 {
                        let c_ch = ct98[pos];
                        let k_ch = ks[if rev_k { 97 - pos } else { pos }];
                        if k_ch == 254 {
                            if rc[c_ch as usize] == rp[pch as usize] {
                                es += 1;
                            }
                        } else {
                            let req_d = ((rc[c_ch as usize] as i32)
                                - mdl.sp * (rp[pch as usize] as i32)
                                - mdl.sk * (rk[k_ch as usize] as i32))
                                .rem_euclid(26) as u8;
                            if req_d == eff_d {
                                es += 1;
                            }
                        }
                    }
                    if es > bc11_max_ene {
                        bc11_max_ene = es;
                    }
                    if es == 13 {
                        full24_hits += 1;
                        if wits.len() < 10 {
                            wits.push(format!(
                                "{{\"key98_idx\":{},\"rev_k\":{},\"model_id\":{},\"d\":{}}}",
                                ki, rev_k, mdl.id, eff_d
                            ));
                        }
                    }
                }
            }
        }
        c98_jsons.push(format!(
            "{{\"label\":\"{}\",\"full24_hits\":{},\"bc11_hits\":{},\"bc11_max_ene\":{},\"witnesses\":[{}]}}",
            lbl, full24_hits, bc11_hits, bc11_max_ene, wits.join(",")
        ));
    }
    let el_c = t_c.elapsed().as_secs_f64();

    let mut out_f = File::create(out_path).expect("create out_json");
    writeln!(
        out_f,
        "{{\n  \"total_elapsed_sec\": {:.3},\n  \"n_perms97\": {},\n  \"n_perms98\": {},\n  \"n_keys_b\": {},\n  \"n_keys_c\": {},\n  \"n_keys98\": {},\n  \"part_a_elapsed_sec\": {:.3},\n  \"part_b_elapsed_sec\": {:.3},\n  \"part_c_elapsed_sec\": {:.3},\n  \"part_a97\": [\n    {}\n  ],\n  \"part_a98\": [\n    {}\n  ],\n  \"part_b\": [\n    {}\n  ],\n  \"part_c\": [\n    {}\n  ],\n  \"part_c98\": [\n    {}\n  ]\n}}",
        t_start.elapsed().as_secs_f64(),
        perms97.len(),
        perms98.len(),
        keys_b.len(),
        keys_c.len(),
        keys98.len(),
        el_a,
        el_b,
        el_c,
        a97_jsons.join(",\n    "),
        a98_jsons.join(",\n    "),
        b_jsons.join(",\n    "),
        c_jsons.join(",\n    "),
        c98_jsons.join(",\n    ")
    )
    .unwrap();
}
