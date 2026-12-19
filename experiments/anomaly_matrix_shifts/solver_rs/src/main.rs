use std::env;
use std::fs::File;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const K4_CT: &[u8] = b"OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &[u8] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIB_ENE_START: usize = 21;
const CRIB_ENE: &[u8] = b"EASTNORTHEAST";
const CRIB_BC_START: usize = 63;
const CRIB_BC: &[u8] = b"BERLINCLOCK";

#[derive(Clone)]
struct CribSet {
    len: usize,
    // (pos, pt_std, pt_kry)
    all: Vec<(usize, u8, u8)>,
    bc: Vec<(usize, u8, u8)>,
    ene: Vec<(usize, u8, u8)>,
}

fn char_to_idx(alpha: &[u8], ch: u8) -> u8 {
    for (i, &c) in alpha.iter().enumerate() {
        if c == ch {
            return i as u8;
        }
    }
    255
}

fn build_alpha_map(alpha: &[u8]) -> [u8; 256] {
    let mut map = [255u8; 256];
    for (i, &c) in alpha.iter().enumerate() {
        map[c as usize] = i as u8;
    }
    map
}

fn make_cribs(offset: usize, total_len: usize) -> CribSet {
    let std_map = build_alpha_map(STD_ALPHA);
    let kry_map = build_alpha_map(KRY_ALPHA);
    let mut all = Vec::with_capacity(24);
    let mut ene = Vec::with_capacity(13);
    let mut bc = Vec::with_capacity(11);
    for (i, &ch) in CRIB_ENE.iter().enumerate() {
        let pos = CRIB_ENE_START + i + offset;
        let item = (pos, std_map[ch as usize], kry_map[ch as usize]);
        all.push(item);
        ene.push(item);
    }
    for (i, &ch) in CRIB_BC.iter().enumerate() {
        let pos = CRIB_BC_START + i + offset;
        let item = (pos, std_map[ch as usize], kry_map[ch as usize]);
        all.push(item);
        bc.push(item);
    }
    CribSet { len: total_len, all, bc, ene }
}

// Compute permutation pi: output[j] = input[pi[j]]
// Also inv_pi: inv_pi[pi[j]] = j
fn invert_perm(pi: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; pi.len()];
    for (j, &i) in pi.iter().enumerate() {
        inv[i] = j;
    }
    inv
}

// Build matrix row-shifted permutation for arbitrary row lengths
// read_mode: 0=row, 1=col, 2=snake, 3=rev_row
fn build_row_shift_perm(row_lens: &[usize], shifts: &[usize], read_mode: usize) -> Vec<usize> {
    let n: usize = row_lens.iter().sum();
    let max_w = *row_lens.iter().max().unwrap_or(&0);
    let mut rows: Vec<Vec<usize>> = Vec::with_capacity(row_lens.len());
    let mut cursor = 0usize;
    for (r, &rl) in row_lens.iter().enumerate() {
        let s = if rl > 0 { shifts[r] % rl } else { 0 };
        let mut row = Vec::with_capacity(rl);
        for c in 0..rl {
            row.push(cursor + (c + s) % rl);
        }
        rows.push(row);
        cursor += rl;
    }
    let mut pi = Vec::with_capacity(n);
    match read_mode {
        0 => {
            for row in &rows {
                pi.extend_from_slice(row);
            }
        }
        1 => {
            for c in 0..max_w {
                for row in &rows {
                    if c < row.len() {
                        pi.push(row[c]);
                    }
                }
            }
        }
        2 => {
            for (r, row) in rows.iter().enumerate() {
                if r % 2 == 0 {
                    pi.extend_from_slice(row);
                } else {
                    for &v in row.iter().rev() {
                        pi.push(v);
                    }
                }
            }
        }
        3 => {
            for row in rows.iter().rev() {
                pi.extend_from_slice(row);
            }
        }
        _ => unreachable!(),
    }
    pi
}

// Build column-shifted permutation for rectangular width w (len n)
// read_mode: 0=row, 1=col, 2=snake, 3=rev_row
fn build_col_shift_perm(n: usize, w: usize, shifts: &[usize], read_mode: usize) -> Vec<usize> {
    let n_rows = (n + w - 1) / w;
    // Build columns
    let mut cols: Vec<Vec<usize>> = Vec::with_capacity(w);
    for c in 0..w {
        let mut col = Vec::new();
        for r in 0..n_rows {
            let idx = r * w + c;
            if idx < n {
                col.push(idx);
            }
        }
        let h = col.len();
        let s = if h > 0 { shifts[c % shifts.len()] % h } else { 0 };
        let mut shifted = Vec::with_capacity(h);
        for i in 0..h {
            shifted.push(col[(i + s) % h]);
        }
        cols.push(shifted);
    }
    let mut pi = Vec::with_capacity(n);
    match read_mode {
        0 => {
            for r in 0..n_rows {
                for c in 0..w {
                    if r < cols[c].len() {
                        pi.push(cols[c][r]);
                    }
                }
            }
        }
        1 => {
            for col in &cols {
                pi.extend_from_slice(col);
            }
        }
        2 => {
            for r in 0..n_rows {
                if r % 2 == 0 {
                    for c in 0..w {
                        if r < cols[c].len() {
                            pi.push(cols[c][r]);
                        }
                    }
                } else {
                    for c in (0..w).rev() {
                        if r < cols[c].len() {
                            pi.push(cols[c][r]);
                        }
                    }
                }
            }
        }
        3 => {
            for r in (0..n_rows).rev() {
                for c in 0..w {
                    if r < cols[c].len() {
                        pi.push(cols[c][r]);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    pi
}

#[derive(Clone, Debug)]
struct Hit {
    part: String,
    desc: String,
    cipher_kind: String,
    order: String,
    dir: String,
    alpha: String,
    mode: String,
    param: usize,
    extra: String,
}

// Check periodic (p=1..12) and CT-autokey (L=1..12) and PT-autokey (L=1..12, min_pairs>=6)
// Given pairs: (sub_pos, pt_std, pt_kry, ct_std, ct_kry)
// and full sub_ct_std / sub_ct_kry array of length N for CT-autokey.
fn check_substitutions(
    pairs: &[(usize, u8, u8, u8, u8)],
    sub_ct_std: &[u8],
    sub_ct_kry: &[u8],
    check_q3_arbitrary: bool,
    part: &str,
    desc: &str,
    order: &str,
    dir: &str,
    hits: &mut Vec<Hit>,
) {
    // Reject if any crib landed on non-letter ('?' -> 255)
    for &(_, _, _, cs, _) in pairs {
        if cs == 255 {
            return;
        }
    }

    // 1. Periodic p=1..12 for STD/KRYPTOS x Vig/Beau/Var
    for alpha_id in 0..2 {
        let alpha_name = if alpha_id == 0 { "STD" } else { "KRYPTOS" };
        for mode_id in 0..3 {
            let mode_name = match mode_id {
                0 => "Vig",
                1 => "Beau",
                _ => "Var",
            };
            let mut kvals = [0u8; 24];
            let mut tpos = [0usize; 24];
            for (idx, &(t, ps, pk, cs, ck)) in pairs.iter().enumerate() {
                let p = if alpha_id == 0 { ps } else { pk };
                let c = if alpha_id == 0 { cs } else { ck };
                let k = match mode_id {
                    0 => (c + 26 - p) % 26,
                    1 => (c + p) % 26,
                    _ => (p + 26 - c) % 26,
                };
                kvals[idx] = k;
                tpos[idx] = t;
            }
            for period in 1..=12usize {
                let mut seen = [255u8; 12];
                let mut ok = true;
                for idx in 0..24 {
                    let r = tpos[idx] % period;
                    let k = kvals[idx];
                    if seen[r] == 255 {
                        seen[r] = k;
                    } else if seen[r] != k {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    hits.push(Hit {
                        part: part.to_string(),
                        desc: desc.to_string(),
                        cipher_kind: "periodic".to_string(),
                        order: order.to_string(),
                        dir: dir.to_string(),
                        alpha: alpha_name.to_string(),
                        mode: mode_name.to_string(),
                        param: period,
                        extra: format!("key={:?}", &seen[..period]),
                    });
                }
            }
        }
    }

    // 2. Arbitrary-alphabet Quagmire III necessary check (bijection + fixed-point consistency)
    if check_q3_arbitrary {
        for period in 1..=12usize {
            let mut ok = true;
            for r in 0..period {
                let mut p2c = [255u8; 26];
                let mut c2p = [255u8; 26];
                let mut has_fixed = false;
                let mut has_nonfixed = false;
                for &(t, ps, _, cs, _) in pairs {
                    if t % period != r {
                        continue;
                    }
                    if ps == cs {
                        has_fixed = true;
                    } else {
                        has_nonfixed = true;
                    }
                    if p2c[ps as usize] == 255 {
                        p2c[ps as usize] = cs;
                    } else if p2c[ps as usize] != cs {
                        ok = false;
                        break;
                    }
                    if c2p[cs as usize] == 255 {
                        c2p[cs as usize] = ps;
                    } else if c2p[cs as usize] != ps {
                        ok = false;
                        break;
                    }
                }
                if !ok || (has_fixed && has_nonfixed) {
                    ok = false;
                    break;
                }
            }
            if ok {
                hits.push(Hit {
                    part: part.to_string(),
                    desc: desc.to_string(),
                    cipher_kind: "q3_arbitrary_nec".to_string(),
                    order: order.to_string(),
                    dir: dir.to_string(),
                    alpha: "ARBITRARY".to_string(),
                    mode: "Q3".to_string(),
                    param: period,
                    extra: "passed_bijection_and_fixedpoint".to_string(),
                });
            }
        }
    }

    // 3. CT-Autokey (L=1..12): for all crib t >= L, K[t] = sub_ct[t - L]
    for alpha_id in 0..2 {
        let alpha_name = if alpha_id == 0 { "STD" } else { "KRYPTOS" };
        let sub_ct = if alpha_id == 0 { sub_ct_std } else { sub_ct_kry };
        for mode_id in 0..3 {
            let mode_name = match mode_id {
                0 => "Vig",
                1 => "Beau",
                _ => "Var",
            };
            for lag in 1..=12usize {
                let mut ok = true;
                let mut checked = 0usize;
                for &(t, ps, pk, cs, ck) in pairs {
                    if t < lag {
                        continue;
                    }
                    let k = sub_ct[t - lag];
                    if k == 255 {
                        ok = false;
                        break;
                    }
                    let p = if alpha_id == 0 { ps } else { pk };
                    let c = if alpha_id == 0 { cs } else { ck };
                    let expected_c = match mode_id {
                        0 => (p + k) % 26,
                        1 => (k + 26 - p) % 26,
                        _ => (p + 26 - k) % 26,
                    };
                    if c != expected_c {
                        ok = false;
                        break;
                    }
                    checked += 1;
                }
                if ok && checked >= 12 {
                    hits.push(Hit {
                        part: part.to_string(),
                        desc: desc.to_string(),
                        cipher_kind: "ct_autokey".to_string(),
                        order: order.to_string(),
                        dir: dir.to_string(),
                        alpha: alpha_name.to_string(),
                        mode: mode_name.to_string(),
                        param: lag,
                        extra: format!("checked={}", checked),
                    });
                }
            }
        }
    }

    // 4. PT-Autokey (L=1..10, requires >= 6 constrained crib pairs)
    let mut pt_by_pos_std = [255u8; 100];
    let mut pt_by_pos_kry = [255u8; 100];
    for &(t, ps, pk, _, _) in pairs {
        pt_by_pos_std[t] = ps;
        pt_by_pos_kry[t] = pk;
    }
    for alpha_id in 0..2 {
        let alpha_name = if alpha_id == 0 { "STD" } else { "KRYPTOS" };
        let pt_pos = if alpha_id == 0 { &pt_by_pos_std } else { &pt_by_pos_kry };
        for mode_id in 0..3 {
            let mode_name = match mode_id {
                0 => "Vig",
                1 => "Beau",
                _ => "Var",
            };
            for lag in 1..=10usize {
                let mut ok = true;
                let mut checked = 0usize;
                for &(t, ps, pk, cs, ck) in pairs {
                    if t < lag {
                        continue;
                    }
                    let k = pt_pos[t - lag];
                    if k == 255 {
                        continue;
                    }
                    let p = if alpha_id == 0 { ps } else { pk };
                    let c = if alpha_id == 0 { cs } else { ck };
                    let expected_c = match mode_id {
                        0 => (p + k) % 26,
                        1 => (k + 26 - p) % 26,
                        _ => (p + 26 - k) % 26,
                    };
                    if c != expected_c {
                        ok = false;
                        break;
                    }
                    checked += 1;
                }
                if ok && checked >= 6 {
                    hits.push(Hit {
                        part: part.to_string(),
                        desc: desc.to_string(),
                        cipher_kind: "pt_autokey".to_string(),
                        order: order.to_string(),
                        dir: dir.to_string(),
                        alpha: alpha_name.to_string(),
                        mode: mode_name.to_string(),
                        param: lag,
                        extra: format!("checked={}", checked),
                    });
                }
            }
        }
    }
}

fn eval_perm_both_orders(
    pi: &[usize],
    ct_std: &[u8],
    ct_kry: &[u8],
    cribs: &CribSet,
    check_q3_arbitrary: bool,
    part: &str,
    desc: &str,
    hits: &mut Vec<Hit>,
) {
    let inv = invert_perm(pi);
    let n = pi.len();
    let mut sub_ct_std = vec![0u8; n];
    let mut sub_ct_kry = vec![0u8; n];
    let mut pairs = Vec::with_capacity(24);

    // Evaluate both dir="fwd" (using pi, inv) and dir="inv" (using inv, pi)
    for dir_id in 0..2 {
        let (p_use, inv_use, dir_name): (&[usize], &[usize], &str) = if dir_id == 0 {
            (pi, &inv[..], "fwd")
        } else {
            (&inv[..], pi, "inv")
        };

        // Order 1: Sub -> Trans: M[i] = C[inv_use[i]], sub_pos = i
        for i in 0..n {
            let j = inv_use[i];
            sub_ct_std[i] = ct_std[j];
            sub_ct_kry[i] = ct_kry[j];
        }
        pairs.clear();
        for &(i, ps, pk) in &cribs.all {
            pairs.push((i, ps, pk, sub_ct_std[i], sub_ct_kry[i]));
        }
        check_substitutions(
            &pairs, &sub_ct_std, &sub_ct_kry, check_q3_arbitrary,
            part, desc, "Sub->Trans", dir_name, hits,
        );

        // Order 2: Trans -> Sub: M[j] = P[p_use[j]] => crib i lands at j = inv_use[i], sub_pos = j, ct = C[j]
        pairs.clear();
        for &(i, ps, pk) in &cribs.all {
            let j = inv_use[i];
            pairs.push((j, ps, pk, ct_std[j], ct_kry[j]));
        }
        check_substitutions(
            &pairs, ct_std, ct_kry, check_q3_arbitrary,
            part, desc, "Trans->Sub", dir_name, hits,
        );
        let _ = p_use;
    }
}

// Part C holdout: select best periodic (p=1..12) using BERLINCLOCK (11 chars) ONLY,
// then score EASTNORTHEAST (13 chars) on the selected candidates.
#[derive(Clone, Debug)]
struct HoldoutResult {
    best_bc: usize,
    bc_exact_count: usize,
    best_ene_among_best_bc: usize,
    top_desc: String,
}

fn run_part_c_holdout(
    perms: &[(String, Vec<usize>)],
    ct_std: &[u8],
    ct_kry: &[u8],
    cribs: &CribSet,
) -> HoldoutResult {
    let mut best_bc = 0usize;
    let mut bc_exact_count = 0usize;
    let mut best_ene_among_best_bc = 0usize;
    let mut top_desc = String::new();

    for (desc, pi) in perms {
        let inv = invert_perm(pi);
        for dir_id in 0..2 {
            let (inv_use, dir_name): (&[usize], &str) = if dir_id == 0 { (&inv[..], "fwd") } else { (pi, "inv") };
            for order_id in 0..2 {
                let order_name = if order_id == 0 { "Sub->Trans" } else { "Trans->Sub" };
                for alpha_id in 0..2 {
                    let ct = if alpha_id == 0 { ct_std } else { ct_kry };
                    for mode_id in 0..3 {
                        for period in 1..=12usize {
                            // Vote key for each residue using BC ONLY (deterministic tie-break: smallest key 0..25)
                            let mut counts = [[0u8; 26]; 12];
                            let mut bc_pos_k = [(0usize, 0u8); 11];
                            for (idx, &(i, ps, pk)) in cribs.bc.iter().enumerate() {
                                let t = if order_id == 0 { i } else { inv_use[i] };
                                let c = ct[inv_use[i]];
                                let p = if alpha_id == 0 { ps } else { pk };
                                let k = match mode_id {
                                    0 => (c + 26 - p) % 26,
                                    1 => (c + p) % 26,
                                    _ => (p + 26 - c) % 26,
                                };
                                counts[t % period][k as usize] += 1;
                                bc_pos_k[idx] = (t % period, k);
                            }
                            let mut key = [0u8; 12];
                            let mut has_res = [false; 12];
                            for r in 0..period {
                                let mut best_k = 0u8;
                                let mut best_c = 0u8;
                                for k in 0..26u8 {
                                    if counts[r][k as usize] > best_c {
                                        best_c = counts[r][k as usize];
                                        best_k = k;
                                    }
                                }
                                if best_c > 0 {
                                    key[r] = best_k;
                                    has_res[r] = true;
                                }
                            }
                            let mut bc_hits = 0usize;
                            for &(r, k) in &bc_pos_k {
                                if key[r] == k {
                                    bc_hits += 1;
                                }
                            }
                            if bc_hits == 11 {
                                bc_exact_count += 1;
                            }
                            if bc_hits >= best_bc {
                                // Score ENE strictly on residues determined by BC
                                let mut ene_hits = 0usize;
                                for &(i, ps, pk) in &cribs.ene {
                                    let t = if order_id == 0 { i } else { inv_use[i] };
                                    let r = t % period;
                                    if !has_res[r] {
                                        continue;
                                    }
                                    let c = ct[inv_use[i]];
                                    let p = if alpha_id == 0 { ps } else { pk };
                                    let k = key[r];
                                    let pred_c = match mode_id {
                                        0 => (p + k) % 26,
                                        1 => (k + 26 - p) % 26,
                                        _ => (p + 26 - k) % 26,
                                    };
                                    if pred_c == c {
                                        ene_hits += 1;
                                    }
                                }
                                if bc_hits > best_bc {
                                    best_bc = bc_hits;
                                    best_ene_among_best_bc = ene_hits;
                                    top_desc = format!(
                                        "{}|{}|{}|a{}|m{}|p={}",
                                        desc, dir_name, order_name, alpha_id, mode_id, period
                                    );
                                } else if ene_hits > best_ene_among_best_bc {
                                    best_ene_among_best_bc = ene_hits;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    HoldoutResult {
        best_bc,
        bc_exact_count,
        best_ene_among_best_bc,
        top_desc,
    }
}

fn generate_part_b_perms(n: usize, widths: &[usize]) -> Vec<(String, Vec<usize>)> {
    let mut perms = Vec::new();
    for &w in widths {
        let n_rows = (n + w - 1) / w;
        let mut row_lens = vec![w; n_rows];
        let rem = n % w;
        if rem != 0 {
            row_lens[n_rows - 1] = rem;
        }
        // Row linear shear: s_r = (s0 + r * d) % rl
        for s0 in 0..w {
            for d in 0..w {
                let shifts: Vec<usize> = (0..n_rows).map(|r| s0 + r * d).collect();
                for rm in 0..4 {
                    let pi = build_row_shift_perm(&row_lens, &shifts, rm);
                    perms.push((format!("B_row_n{}_w{}_s{}_d{}_rm{}", n, w, s0, d, rm), pi));
                }
            }
        }
        // Col linear shear: s_c = (s0 + c * d) % h
        for s0 in 0..n_rows {
            for d in 0..n_rows {
                let shifts: Vec<usize> = (0..w).map(|c| s0 + c * d).collect();
                for rm in 0..4 {
                    let pi = build_col_shift_perm(n, w, &shifts, rm);
                    perms.push((format!("B_col_n{}_w{}_s{}_d{}_rm{}", n, w, s0, d, rm), pi));
                }
            }
        }
    }
    perms
}

fn generate_part_c_perms(n: usize) -> Vec<(String, Vec<usize>)> {
    let std_map = build_alpha_map(STD_ALPHA);
    let kry_map = build_alpha_map(KRY_ALPHA);
    let mut shift_seqs: Vec<(String, Vec<usize>)> = vec![
        ("YAR_cols_1b".into(), vec![4, 5, 7]),
        ("YAR_cols_0b".into(), vec![3, 4, 6]),
        ("YARL_cols_1b".into(), vec![4, 5, 7, 32]),
        ("YARL_cols_0b".into(), vec![3, 4, 6, 31]),
        ("MIS_rows".into(), vec![2, 6, 17]),
        ("MIS_cols".into(), vec![25, 25, 28]),
        ("MIS_ptpos".into(), vec![57, 116, 11]),
        ("ROW15_COL25".into(), vec![15, 25, 15, 25]),
    ];
    let words = [
        "YAR", "YARL", "XKL", "CHB", "XKLE", "CHBR",
        "KTA", "DNK", "AEH", "QUA", "JQK", "UVH", "LOE", "EHT", "RFL",
    ];
    for w in words {
        let s_vec: Vec<usize> = w.bytes().map(|b| std_map[b as usize] as usize).collect();
        let k_vec: Vec<usize> = w.bytes().map(|b| kry_map[b as usize] as usize).collect();
        shift_seqs.push((format!("{}_std", w), s_vec));
        shift_seqs.push((format!("{}_kry", w), k_vec));
    }

    let mut perms = Vec::new();
    for w in 7..=32usize {
        let n_rows = (n + w - 1) / w;
        let mut row_lens = vec![w; n_rows];
        let rem = n % w;
        if rem != 0 {
            row_lens[n_rows - 1] = rem;
        }
        for (name, seq) in &shift_seqs {
            let r_shifts: Vec<usize> = (0..n_rows).map(|r| seq[r % seq.len()]).collect();
            let c_shifts: Vec<usize> = (0..w).map(|c| seq[c % seq.len()]).collect();
            for rm in 0..4 {
                perms.push((
                    format!("C_row_w{}_{}_rm{}", w, name, rm),
                    build_row_shift_perm(&row_lens, &r_shifts, rm),
                ));
                perms.push((
                    format!("C_col_w{}_{}_rm{}", w, name, rm),
                    build_col_shift_perm(n, w, &c_shifts, rm),
                ));
            }
        }
    }
    // Also K4 physical 4-row [4,31,31,31]
    let phys = vec![4, 31, 31, 31];
    for (name, seq) in &shift_seqs {
        let r_shifts: Vec<usize> = (0..4).map(|r| seq[r % seq.len()]).collect();
        for rm in 0..4 {
            perms.push((
                format!("C_phys_{}_rm{}", name, rm),
                build_row_shift_perm(&phys, &r_shifts, rm),
            ));
        }
    }
    perms
}

fn run_part_a_for_ct(
    ct_bytes: &[u8],
    cribs: &CribSet,
    n_threads: usize,
) -> (usize, Vec<Hit>) {
    let std_map = build_alpha_map(STD_ALPHA);
    let kry_map = build_alpha_map(KRY_ALPHA);
    let ct_std: Vec<u8> = ct_bytes.iter().map(|&b| std_map[b as usize]).collect();
    let ct_kry: Vec<u8> = ct_bytes.iter().map(|&b| kry_map[b as usize]).collect();

    let layouts: Vec<(&str, [usize; 4])> = vec![
        ("phys_4_31_31_31", [4, 31, 31, 31]),
        ("w31_31_31_31_4", [31, 31, 31, 4]),
        ("w25_25_25_25_22", [25, 25, 25, 22]),
        ("w28_28_28_28_13", [28, 28, 28, 13]),
        ("w32_32_32_32_1", [32, 32, 32, 1]),
    ];

    // Flatten jobs by (layout_idx, s0, s1)
    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    let mut total_shifts = 0usize;
    for (li, &(_, rl)) in layouts.iter().enumerate() {
        total_shifts += rl[0] * rl[1] * rl[2] * rl[3];
        for s0 in 0..rl[0] {
            for s1 in 0..rl[1] {
                jobs.push((li, s0, s1));
            }
        }
    }

    let jobs = Arc::new(jobs);
    let layouts = Arc::new(layouts);
    let ct_std = Arc::new(ct_std);
    let ct_kry = Arc::new(ct_kry);
    let cribs = Arc::new(cribs.clone());
    let all_hits = Arc::new(Mutex::new(Vec::<Hit>::new()));
    let next_idx = Arc::new(Mutex::new(0usize));

    let mut handles = Vec::new();
    for _ in 0..n_threads {
        let jobs = Arc::clone(&jobs);
        let layouts = Arc::clone(&layouts);
        let ct_std = Arc::clone(&ct_std);
        let ct_kry = Arc::clone(&ct_kry);
        let cribs = Arc::clone(&cribs);
        let all_hits = Arc::clone(&all_hits);
        let next_idx = Arc::clone(&next_idx);

        handles.push(thread::spawn(move || {
            let mut local_hits = Vec::new();
            loop {
                let start = {
                    let mut guard = next_idx.lock().unwrap();
                    let cur = *guard;
                    if cur >= jobs.len() {
                        break;
                    }
                    *guard = (cur + 16).min(jobs.len());
                    cur
                };
                let end = (start + 16).min(jobs.len());
                for ji in start..end {
                    let (li, s0, s1) = jobs[ji];
                    let (lname, rl) = layouts[li];
                    for s2 in 0..rl[2] {
                        for s3 in 0..rl[3] {
                            let shifts = [s0, s1, s2, s3];
                            for rm in 0..2 {
                                let pi = build_row_shift_perm(&rl, &shifts, rm);
                                let desc = format!(
                                    "{}_s{}_{}_{}_{}_rm{}",
                                    lname, s0, s1, s2, s3, rm
                                );
                                eval_perm_both_orders(
                                    &pi, &ct_std, &ct_kry, &cribs, false,
                                    "PartA", &desc, &mut local_hits,
                                );
                            }
                        }
                    }
                }
            }
            if !local_hits.is_empty() {
                all_hits.lock().unwrap().extend(local_hits);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let hits = Arc::try_unwrap(all_hits).unwrap().into_inner().unwrap();
    (total_shifts, hits)
}

fn run_perm_list_parallel(
    perms: &[(String, Vec<usize>)],
    ct_bytes: &[u8],
    cribs: &CribSet,
    check_q3_arbitrary: bool,
    part_name: &str,
    n_threads: usize,
) -> Vec<Hit> {
    let std_map = build_alpha_map(STD_ALPHA);
    let kry_map = build_alpha_map(KRY_ALPHA);
    let ct_std: Vec<u8> = ct_bytes.iter().map(|&b| std_map[b as usize]).collect();
    let ct_kry: Vec<u8> = ct_bytes.iter().map(|&b| kry_map[b as usize]).collect();

    let n = perms.len();
    let chunk = (n + n_threads - 1) / n_threads;
    let all_hits = Arc::new(Mutex::new(Vec::<Hit>::new()));
    let mut handles = Vec::new();

    for t in 0..n_threads {
        let s = t * chunk;
        let e = (s + chunk).min(n);
        if s >= e {
            continue;
        }
        let slice: Vec<(String, Vec<usize>)> = perms[s..e].to_vec();
        let ct_std = ct_std.clone();
        let ct_kry = ct_kry.clone();
        let cribs = cribs.clone();
        let part = part_name.to_string();
        let all_hits = Arc::clone(&all_hits);

        handles.push(thread::spawn(move || {
            let mut local_hits = Vec::new();
            for (desc, pi) in &slice {
                eval_perm_both_orders(
                    pi, &ct_std, &ct_kry, &cribs, check_q3_arbitrary,
                    &part, desc, &mut local_hits,
                );
            }
            if !local_hits.is_empty() {
                all_hits.lock().unwrap().extend(local_hits);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    Arc::try_unwrap(all_hits).unwrap().into_inner().unwrap()
}

// Simple deterministic PRNG (xorshift64*) for shuffles
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn shuffle(&mut self, arr: &mut [u8]) {
        for i in (1..arr.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            arr.swap(i, j);
        }
    }
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("full");
    let n_threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(12);
    let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("results_rust.json");

    let t0 = Instant::now();
    let cribs97 = make_cribs(0, 97);
    let cribs98 = make_cribs(1, 98);

    if mode == "single" {
        // single <threads> <out_path> <ct_override>
        let ct_str = args.get(4).expect("missing ct_override");
        let ct_bytes = ct_str.as_bytes();
        let cribs = if ct_bytes.len() == 98 { &cribs98 } else { &cribs97 };
        let (_, hits_a) = if ct_bytes.len() == 97 {
            run_part_a_for_ct(ct_bytes, cribs, n_threads)
        } else {
            (0, Vec::new())
        };
        let widths_b: Vec<usize> = if ct_bytes.len() == 97 {
            (7..=32).collect()
        } else {
            vec![7, 14, 15, 17, 25, 28, 31, 32]
        };
        let perms_b = generate_part_b_perms(ct_bytes.len(), &widths_b);
        let hits_b = run_perm_list_parallel(&perms_b, ct_bytes, cribs, true, "PartB", n_threads);
        let perms_c = if ct_bytes.len() == 97 {
            generate_part_c_perms(97)
        } else {
            Vec::new()
        };
        let hits_c = if !perms_c.is_empty() {
            run_perm_list_parallel(&perms_c, ct_bytes, cribs, true, "PartC", n_threads)
        } else {
            Vec::new()
        };
        let std_map = build_alpha_map(STD_ALPHA);
        let kry_map = build_alpha_map(KRY_ALPHA);
        let ct_std: Vec<u8> = ct_bytes.iter().map(|&b| std_map[b as usize]).collect();
        let ct_kry: Vec<u8> = ct_bytes.iter().map(|&b| kry_map[b as usize]).collect();
        let holdout = if !perms_c.is_empty() {
            Some(run_part_c_holdout(&perms_c, &ct_std, &ct_kry, cribs))
        } else {
            None
        };

        let mut f = File::create(out_path).unwrap();
        writeln!(f, "{{").unwrap();
        writeln!(f, "  \"elapsed_sec\": {:.3},", t0.elapsed().as_secs_f64()).unwrap();
        writeln!(f, "  \"hits_a_count\": {},", hits_a.len()).unwrap();
        writeln!(f, "  \"hits_b_count\": {},", hits_b.len()).unwrap();
        writeln!(f, "  \"hits_c_count\": {},", hits_c.len()).unwrap();
        if let Some(hr) = holdout {
            writeln!(f, "  \"part_c_holdout\": {{\"best_bc\": {}, \"bc_exact_count\": {}, \"best_ene\": {}, \"top_desc\": \"{}\"}},",
                hr.best_bc, hr.bc_exact_count, hr.best_ene_among_best_bc, json_escape(&hr.top_desc)).unwrap();
        }
        let mut all = Vec::new();
        all.extend(hits_a.into_iter().filter(|h| h.cipher_kind != "q3_arbitrary_nec").take(20));
        all.extend(hits_b.into_iter().filter(|h| h.cipher_kind != "q3_arbitrary_nec").take(20));
        all.extend(hits_c.into_iter().filter(|h| h.cipher_kind != "q3_arbitrary_nec").take(20));
        writeln!(f, "  \"sample_hits\": [").unwrap();
        for (i, h) in all.iter().enumerate() {
            let comma = if i + 1 < all.len() { "," } else { "" };
            writeln!(
                f,
                "    {{\"part\":\"{}\",\"desc\":\"{}\",\"kind\":\"{}\",\"order\":\"{}\",\"dir\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"param\":{},\"extra\":\"{}\"}}{}",
                h.part, json_escape(&h.desc), h.cipher_kind, h.order, h.dir, h.alpha, h.mode, h.param, json_escape(&h.extra), comma
            ).unwrap();
        }
        writeln!(f, "  ]").unwrap();
        writeln!(f, "}}").unwrap();
        return;
    }

    // Full mode: K4 (97 + 98) + shuffles (5 for Part A, 100 for Part B & C)
    eprintln!("[Part A] Running 4-row independent shifts on K4 (97)...");
    let (part_a_shifts, hits_a_k4) = run_part_a_for_ct(K4_CT, &cribs97, n_threads);
    eprintln!("[Part A] K4 done in {:.2}s: {} shifts, {} hits", t0.elapsed().as_secs_f64(), part_a_shifts, hits_a_k4.len());

    let t_b = Instant::now();
    let widths_b97: Vec<usize> = (7..=32).collect();
    let perms_b97 = generate_part_b_perms(97, &widths_b97);
    let hits_b97_k4 = run_perm_list_parallel(&perms_b97, K4_CT, &cribs97, true, "PartB97", n_threads);

    let mut k4_98 = Vec::with_capacity(98);
    k4_98.push(b'?');
    k4_98.extend_from_slice(K4_CT);
    let widths_b98 = vec![7, 14, 15, 17, 25, 28, 31, 32];
    let perms_b98 = generate_part_b_perms(98, &widths_b98);
    let hits_b98_k4 = run_perm_list_parallel(&perms_b98, &k4_98, &cribs98, true, "PartB98", n_threads);
    eprintln!("[Part B] K4 done in {:.2}s: perms97={}, hits97={}, perms98={}, hits98={}",
        t_b.elapsed().as_secs_f64(), perms_b97.len(), hits_b97_k4.len(), perms_b98.len(), hits_b98_k4.len());

    let t_c = Instant::now();
    let perms_c = generate_part_c_perms(97);
    let hits_c_k4 = run_perm_list_parallel(&perms_c, K4_CT, &cribs97, true, "PartC", n_threads);
    let std_map = build_alpha_map(STD_ALPHA);
    let kry_map = build_alpha_map(KRY_ALPHA);
    let k4_std: Vec<u8> = K4_CT.iter().map(|&b| std_map[b as usize]).collect();
    let k4_kry: Vec<u8> = K4_CT.iter().map(|&b| kry_map[b as usize]).collect();
    let holdout_k4 = run_part_c_holdout(&perms_c, &k4_std, &k4_kry, &cribs97);
    eprintln!("[Part C] K4 done in {:.2}s: perms={}, hits={}, holdout_bc={}/11 (exact={}), best_ene={}/13",
        t_c.elapsed().as_secs_f64(), perms_c.len(), hits_c_k4.len(),
        holdout_k4.best_bc, holdout_k4.bc_exact_count, holdout_k4.best_ene_among_best_bc);

    // Negative controls: shuffles
    let mut rng = Rng(20261208_0805u64);
    let mut shuf_a_hits = 0usize;
    let mut shuf_a_with_hits = 0usize;
    for s in 0..5 {
        let mut buf = K4_CT.to_vec();
        rng.shuffle(&mut buf);
        let (_, hs) = run_part_a_for_ct(&buf, &cribs97, n_threads);
        if !hs.is_empty() {
            shuf_a_with_hits += 1;
            shuf_a_hits += hs.len();
        }
        eprintln!("[Shuffle PartA {}/5] hits={}", s + 1, hs.len());
    }

    let mut shuf_b_hits_non_q3 = 0usize;
    let mut shuf_b_hits_q3 = 0usize;
    let mut shuf_c_hits_non_q3 = 0usize;
    let mut shuf_c_hits_q3 = 0usize;
    let mut shuf_c_holdout_ge_ene = 0usize;
    let mut shuf_c_holdout_max_ene = 0usize;

    for _ in 0..100 {
        let mut buf = K4_CT.to_vec();
        rng.shuffle(&mut buf);
        let hb = run_perm_list_parallel(&perms_b97, &buf, &cribs97, true, "ShufB", n_threads);
        for h in &hb {
            if h.cipher_kind == "q3_arbitrary_nec" {
                shuf_b_hits_q3 += 1;
            } else {
                shuf_b_hits_non_q3 += 1;
            }
        }
        let hc = run_perm_list_parallel(&perms_c, &buf, &cribs97, true, "ShufC", n_threads);
        for h in &hc {
            if h.cipher_kind == "q3_arbitrary_nec" {
                shuf_c_hits_q3 += 1;
            } else {
                shuf_c_hits_non_q3 += 1;
            }
        }
        let b_std: Vec<u8> = buf.iter().map(|&b| std_map[b as usize]).collect();
        let b_kry: Vec<u8> = buf.iter().map(|&b| kry_map[b as usize]).collect();
        let hr = run_part_c_holdout(&perms_c, &b_std, &b_kry, &cribs97);
        if hr.best_ene_among_best_bc >= holdout_k4.best_ene_among_best_bc {
            shuf_c_holdout_ge_ene += 1;
        }
        if hr.best_ene_among_best_bc > shuf_c_holdout_max_ene {
            shuf_c_holdout_max_ene = hr.best_ene_among_best_bc;
        }
    }

    let count_kind = |v: &[Hit], k: &str| v.iter().filter(|h| h.cipher_kind == k).count();

    let mut f = File::create(out_path).unwrap();
    writeln!(f, "{{").unwrap();
    writeln!(f, "  \"elapsed_sec\": {:.3},", t0.elapsed().as_secs_f64()).unwrap();
    writeln!(f, "  \"threads\": {},", n_threads).unwrap();
    writeln!(f, "  \"part_a\": {{").unwrap();
    writeln!(f, "    \"total_row_shift_tuples\": {},", part_a_shifts).unwrap();
    writeln!(f, "    \"total_perms\": {},", part_a_shifts * 2).unwrap();
    writeln!(f, "    \"k4_hits_total\": {},", hits_a_k4.len()).unwrap();
    writeln!(f, "    \"k4_hits_periodic\": {},", count_kind(&hits_a_k4, "periodic")).unwrap();
    writeln!(f, "    \"k4_hits_ct_autokey\": {},", count_kind(&hits_a_k4, "ct_autokey")).unwrap();
    writeln!(f, "    \"k4_hits_pt_autokey\": {},", count_kind(&hits_a_k4, "pt_autokey")).unwrap();
    writeln!(f, "    \"shuffles_tested\": 5,").unwrap();
    writeln!(f, "    \"shuffles_with_hits\": {},", shuf_a_with_hits).unwrap();
    writeln!(f, "    \"shuffles_total_hits\": {}", shuf_a_hits).unwrap();
    writeln!(f, "  }},").unwrap();
    writeln!(f, "  \"part_b\": {{").unwrap();
    writeln!(f, "    \"perms_97\": {},", perms_b97.len()).unwrap();
    writeln!(f, "    \"perms_98\": {},", perms_b98.len()).unwrap();
    writeln!(f, "    \"k4_97_hits_non_q3\": {},", hits_b97_k4.iter().filter(|h| h.cipher_kind != "q3_arbitrary_nec").count()).unwrap();
    writeln!(f, "    \"k4_97_hits_q3_nec\": {},", count_kind(&hits_b97_k4, "q3_arbitrary_nec")).unwrap();
    writeln!(f, "    \"k4_98_hits_non_q3\": {},", hits_b98_k4.iter().filter(|h| h.cipher_kind != "q3_arbitrary_nec").count()).unwrap();
    writeln!(f, "    \"k4_98_hits_q3_nec\": {},", count_kind(&hits_b98_k4, "q3_arbitrary_nec")).unwrap();
    writeln!(f, "    \"shuffles_tested\": 100,").unwrap();
    writeln!(f, "    \"shuffles_hits_non_q3\": {},", shuf_b_hits_non_q3).unwrap();
    writeln!(f, "    \"shuffles_hits_q3_nec\": {}", shuf_b_hits_q3).unwrap();
    writeln!(f, "  }},").unwrap();
    writeln!(f, "  \"part_c\": {{").unwrap();
    writeln!(f, "    \"perms_97\": {},", perms_c.len()).unwrap();
    writeln!(f, "    \"k4_hits_non_q3\": {},", hits_c_k4.iter().filter(|h| h.cipher_kind != "q3_arbitrary_nec").count()).unwrap();
    writeln!(f, "    \"k4_hits_q3_nec\": {},", count_kind(&hits_c_k4, "q3_arbitrary_nec")).unwrap();
    writeln!(f, "    \"holdout_k4\": {{\"best_bc\": {}, \"bc_exact_count\": {}, \"best_ene\": {}, \"top_desc\": \"{}\"}},",
        holdout_k4.best_bc, holdout_k4.bc_exact_count, holdout_k4.best_ene_among_best_bc, json_escape(&holdout_k4.top_desc)).unwrap();
    writeln!(f, "    \"shuffles_tested\": 100,").unwrap();
    writeln!(f, "    \"shuffles_hits_non_q3\": {},", shuf_c_hits_non_q3).unwrap();
    writeln!(f, "    \"shuffles_hits_q3_nec\": {},", shuf_c_hits_q3).unwrap();
    writeln!(f, "    \"shuffles_holdout_ge_k4_ene\": {},", shuf_c_holdout_ge_ene).unwrap();
    writeln!(f, "    \"shuffles_holdout_max_ene\": {}", shuf_c_holdout_max_ene).unwrap();
    writeln!(f, "  }},").unwrap();

    let mut all_k4 = Vec::new();
    all_k4.extend(hits_a_k4.into_iter().take(50));
    all_k4.extend(hits_b97_k4.into_iter().take(50));
    all_k4.extend(hits_b98_k4.into_iter().take(50));
    all_k4.extend(hits_c_k4.into_iter().take(50));
    writeln!(f, "  \"k4_hits\": [").unwrap();
    for (i, h) in all_k4.iter().enumerate() {
        let comma = if i + 1 < all_k4.len() { "," } else { "" };
        writeln!(
            f,
            "    {{\"part\":\"{}\",\"desc\":\"{}\",\"kind\":\"{}\",\"order\":\"{}\",\"dir\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"param\":{},\"extra\":\"{}\"}}{}",
            h.part, json_escape(&h.desc), h.cipher_kind, h.order, h.dir, h.alpha, h.mode, h.param, json_escape(&h.extra), comma
        ).unwrap();
    }
    writeln!(f, "  ]").unwrap();
    writeln!(f, "}}").unwrap();
    eprintln!("All done in {:.2}s! Wrote {}", t0.elapsed().as_secs_f64(), out_path);
}
