//! Exhaustive Exact 1-Ciphertext-Error Robustness Solver for Coupled ACA Nicodemus
//! (5-row blocks, N = 97 no padding, widths w = 8, 9, 10, 12 variants:
//!  {STD, KRYPTOS} sub_alpha x {STD, KRYPTOS} sort_alpha x {Vig, VarBeau, Beau}).
//!
//! For each enumerated column order (confirmed by actual counted leaves):
//!   - Losslessly tests all 23-of-24 crib subsets (equivalent to 1 CT substitution at a
//!     crib-mapped CT index j_err = sigma[i_err], after verifying c_new != ct[j_err] and
//!     coupled stable-sort feasibility of the reconstructed keyword K).
//!   - Also records exact 0-error hits separately so synthetics with 0-error keys are
//!     explicitly distinguished from genuine 1-error repairs.

use std::env;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const BLOCK_SIZE: usize = 5;
const STD_ALPHA: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIB_POS: [usize; 24] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
];
const CRIB_CHARS: &[u8; 24] = b"EASTNORTHEASTBERLINCLOCK";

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

fn alpha_index(alpha: &[u8; 26], ch: u8) -> u8 {
    for i in 0..26 { if alpha[i] == ch { return i as u8; } }
    panic!("bad char");
}

#[inline]
fn nicodemus_sigma(w: usize, col_order: &[usize], sigma: &mut [u8; N]) {
    let num_rows = (N + w - 1) / w;
    let mut ct_pos = 0u8;
    let mut r0 = 0usize;
    while r0 < num_rows {
        let r1 = (r0 + BLOCK_SIZE).min(num_rows);
        for &col in col_order {
            for r in r0..r1 {
                let pt_pos = r * w + col;
                if pt_pos < N {
                    sigma[pt_pos] = ct_pos;
                    ct_pos += 1;
                }
            }
        }
        r0 += BLOCK_SIZE;
    }
    debug_assert_eq!(ct_pos as usize, N);
}

#[inline]
fn coupled_sort_feasible(w: usize, col_order: &[usize], rank_of_col: &[u8; 10]) -> bool {
    let c0 = col_order[0];
    let mut min_r: i16 = if rank_of_col[c0] < 26 { rank_of_col[c0] as i16 } else { 0 };
    for t in 1..w {
        let prev_c = col_order[t - 1];
        let cur_c = col_order[t];
        let req = min_r + if prev_c > cur_c { 1 } else { 0 };
        if req >= 26 { return false; }
        let rk = rank_of_col[cur_c];
        if rk < 26 {
            if (rk as i16) < req { return false; }
            min_r = rk as i16;
        } else {
            min_r = req;
        }
    }
    true
}

#[derive(Clone)]
struct Witness {
    width: usize,
    col_order: Vec<usize>,
    sub_alpha: &'static str,
    sort_alpha: &'static str,
    mode: &'static str,
    is_canonical: bool,
    n_errors: u8,          // 0 or 1
    err_pt_pos: i16,       // 0-based PT crib index dropped, or -1 if 0-error
    err_ct_pos: i16,       // 0-based CT index replaced, or -1 if 0-error
    orig_ct_ch: char,
    new_ct_ch: char,
    key_chars: String,
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
    let mut ct_str = String::new();
    let mut threads: usize = 6;
    let mut min_w: usize = 8;
    let mut max_w: usize = 10;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ct" => { i += 1; ct_str = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            "--min-w" => { i += 1; min_w = args[i].parse().unwrap(); }
            "--max-w" => { i += 1; max_w = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    assert_eq!(ct_str.len(), N);
    let ct_bytes: [u8; N] = ct_str.as_bytes().try_into().unwrap();

    let alphas = [STD_ALPHA, KRY_ALPHA];
    let alpha_names = ["STD", "KRYPTOS"];
    let mode_names = ["Vig", "VarBeau", "Beau"];

    let mut ct_idx = [[0u8; N]; 2];
    let mut crib_idx = [[0u8; 24]; 2];
    for a in 0..2 {
        for (p, &b) in ct_bytes.iter().enumerate() { ct_idx[a][p] = alpha_index(alphas[a], b); }
        for ci in 0..24 { crib_idx[a][ci] = alpha_index(alphas[a], CRIB_CHARS[ci]); }
    }

    let mut sort_rank = [[[0u8; 26]; 2]; 2];
    for sub_a in 0..2 {
        for sort_a in 0..2 {
            for k in 0..26 {
                sort_rank[sub_a][sort_a][k] = alpha_index(alphas[sort_a], alphas[sub_a][k]);
            }
        }
    }

    let mut per_width_json = Vec::new();
    let mut all_witnesses: Vec<Witness> = Vec::new();

    for w in min_w..=max_w {
        let tw = Instant::now();
        // Precompute which crib indices ci belong to each column c in 0..w
        let mut col_cribs: Vec<Vec<usize>> = vec![Vec::new(); w];
        for ci in 0..24 { col_cribs[CRIB_POS[ci] % w].push(ci); }
        // Sanity: for w in 8..=10, every column has >= 2 cribs (ENE has 13, BC has 11)
        for c in 0..w { assert!(col_cribs[c].len() >= 2); }
        let col_cribs_arc = Arc::new(col_cribs);

        #[derive(Default)]
        struct WAgg {
            counted_orders: u64,
            can_evals: u64,
            ext_evals: u64,
            can_0err_hits: u64,
            ext_0err_hits: u64,
            can_1err_col_ok: u64,
            ext_1err_col_ok: u64,
            can_1err_hits: u64,
            ext_1err_hits: u64,
            witnesses: Vec<Witness>,
        }

        let wagg = Arc::new(Mutex::new(WAgg::default()));
        let next_c0 = Arc::new(Mutex::new(0usize));

        let mut handles = Vec::new();
        for _ in 0..threads.min(w).max(1) {
            let wa = Arc::clone(&wagg);
            let nc = Arc::clone(&next_c0);
            let cc = Arc::clone(&col_cribs_arc);
            handles.push(thread::spawn(move || {
                let mut local = WAgg::default();
                let mut sigma = [0u8; N];
                let mut k_ci = [0u8; 24];
                loop {
                    let c0 = {
                        let mut g = nc.lock().unwrap();
                        if *g >= w { break; }
                        let v = *g; *g += 1; v
                    };
                    let mut rest: Vec<usize> = (0..w).filter(|&x| x != c0).collect();
                    let mut ord = vec![0usize; w];
                    ord[0] = c0;
                    loop {
                        for k in 0..(w - 1) { ord[k + 1] = rest[k]; }
                        local.counted_orders += 1;
                        nicodemus_sigma(w, &ord, &mut sigma);

                        for sub_a in 0..2 {
                            for mode in 0..3 {
                                for ci in 0..24 {
                                    let j = sigma[CRIB_POS[ci]] as usize;
                                    let cv = ct_idx[sub_a][j];
                                    let pv = crib_idx[sub_a][ci];
                                    k_ci[ci] = match mode {
                                        0 => (cv + 26 - pv) % 26,
                                        1 => (pv + 26 - cv) % 26,
                                        _ => (cv + pv) % 26,
                                    };
                                }

                                // Analyze column-by-column mismatches
                                let mut bad_cols = 0usize;
                                let mut bad_col_id = 0usize;
                                let mut col_maj = [0u8; 10];
                                // Candidate drops for the single bad column: up to 2 (drop_ci, new_col_k)
                                let mut drop_cands = [(0usize, 0u8); 2];
                                let mut n_drops = 0usize;
                                let mut impossible = false;

                                for c in 0..w {
                                    let cis = &cc[c];
                                    let m = cis.len(); // 2 or 3
                                    let v0 = k_ci[cis[0]];
                                    let mut all_eq = true;
                                    for idx in 1..m {
                                        if k_ci[cis[idx]] != v0 { all_eq = false; break; }
                                    }
                                    if all_eq {
                                        col_maj[c] = v0;
                                    } else {
                                        bad_cols += 1;
                                        if bad_cols > 1 { impossible = true; break; }
                                        bad_col_id = c;
                                        if m == 2 {
                                            // Either crib can be the single outlier!
                                            drop_cands[0] = (cis[0], k_ci[cis[1]]);
                                            drop_cands[1] = (cis[1], k_ci[cis[0]]);
                                            n_drops = 2;
                                        } else {
                                            // m == 3 (or 4): check if exactly 1 outlier differs from the rest
                                            let mut found_maj = false;
                                            for drop_i in 0..m {
                                                let ref_v = k_ci[cis[if drop_i == 0 { 1 } else { 0 }]];
                                                let mut ok_rest = true;
                                                for j_i in 0..m {
                                                    if j_i != drop_i && k_ci[cis[j_i]] != ref_v {
                                                        ok_rest = false; break;
                                                    }
                                                }
                                                if ok_rest {
                                                    drop_cands[0] = (cis[drop_i], ref_v);
                                                    n_drops = 1;
                                                    found_maj = true;
                                                    break;
                                                }
                                            }
                                            if !found_maj { impossible = true; break; }
                                        }
                                    }
                                }

                                for sort_a in 0..2 {
                                    let is_can = sub_a == 0 && sort_a == 0 && mode == 0;
                                    if is_can { local.can_evals += 1; } else { local.ext_evals += 1; }
                                    if impossible { continue; }

                                    if bad_cols == 0 {
                                        let mut rk = [255u8; 10];
                                        for c in 0..w { rk[c] = sort_rank[sub_a][sort_a][col_maj[c] as usize]; }
                                        if coupled_sort_feasible(w, &ord, &rk) {
                                            if is_can { local.can_0err_hits += 1; } else { local.ext_0err_hits += 1; }
                                            let ks: String = (0..w).map(|c| alphas[sub_a][col_maj[c] as usize] as char).collect();
                                            local.witnesses.push(Witness {
                                                width: w, col_order: ord.clone(),
                                                sub_alpha: alpha_names[sub_a], sort_alpha: alpha_names[sort_a],
                                                mode: mode_names[mode], is_canonical: is_can,
                                                n_errors: 0, err_pt_pos: -1, err_ct_pos: -1,
                                                orig_ct_ch: '-', new_ct_ch: '-', key_chars: ks,
                                            });
                                        }
                                    } else {
                                        // Exactly 1 bad column, 1 or 2 candidate single-crib drops
                                        if is_can { local.can_1err_col_ok += n_drops as u64; }
                                        else { local.ext_1err_col_ok += n_drops as u64; }
                                        for di in 0..n_drops {
                                            let (drop_ci, new_kv) = drop_cands[di];
                                            let mut col_k = col_maj;
                                            col_k[bad_col_id] = new_kv;
                                            let mut rk = [255u8; 10];
                                            for c in 0..w { rk[c] = sort_rank[sub_a][sort_a][col_k[c] as usize]; }
                                            if coupled_sort_feasible(w, &ord, &rk) {
                                                // Reconstruct exact physical CT index and replacement letter
                                                let pt_p = CRIB_POS[drop_ci];
                                                let ct_p = sigma[pt_p] as usize;
                                                let pv = crib_idx[sub_a][drop_ci];
                                                let new_cv = match mode {
                                                    0 => (pv + new_kv) % 26,
                                                    1 => (pv + 26 - new_kv) % 26,
                                                    _ => (new_kv + 26 - pv) % 26,
                                                };
                                                let new_ch = alphas[sub_a][new_cv as usize] as char;
                                                let orig_ch = ct_bytes[ct_p] as char;
                                                debug_assert_ne!(new_ch, orig_ch);
                                                if is_can { local.can_1err_hits += 1; } else { local.ext_1err_hits += 1; }
                                                let ks: String = (0..w).map(|c| alphas[sub_a][col_k[c] as usize] as char).collect();
                                                local.witnesses.push(Witness {
                                                    width: w, col_order: ord.clone(),
                                                    sub_alpha: alpha_names[sub_a], sort_alpha: alpha_names[sort_a],
                                                    mode: mode_names[mode], is_canonical: is_can,
                                                    n_errors: 1, err_pt_pos: pt_p as i16, err_ct_pos: ct_p as i16,
                                                    orig_ct_ch: orig_ch, new_ct_ch: new_ch, key_chars: ks,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !next_permutation(&mut rest) { break; }
                    }
                }
                let mut g = wa.lock().unwrap();
                g.counted_orders += local.counted_orders;
                g.can_evals += local.can_evals;
                g.ext_evals += local.ext_evals;
                g.can_0err_hits += local.can_0err_hits;
                g.ext_0err_hits += local.ext_0err_hits;
                g.can_1err_col_ok += local.can_1err_col_ok;
                g.ext_1err_col_ok += local.ext_1err_col_ok;
                g.can_1err_hits += local.can_1err_hits;
                g.ext_1err_hits += local.ext_1err_hits;
                g.witnesses.extend(local.witnesses);
            }));
        }
        for h in handles { h.join().unwrap(); }

        let wa = Arc::try_unwrap(wagg).ok().unwrap().into_inner().unwrap();
        let expected_fact: u64 = (1..=(w as u64)).product();
        assert_eq!(wa.counted_orders, expected_fact, "Leaf count mismatch for w={}", w);
        all_witnesses.extend(wa.witnesses);
        per_width_json.push(format!(
            "{{\"width\":{},\"counted_orders\":{},\"can_evals\":{},\"ext_evals\":{},\"can_0err_hits\":{},\"ext_0err_hits\":{},\"can_1err_col_ok\":{},\"ext_1err_col_ok\":{},\"can_1err_hits\":{},\"ext_1err_hits\":{},\"elapsed_s\":{:.3}}}",
            w, wa.counted_orders, wa.can_evals, wa.ext_evals,
            wa.can_0err_hits, wa.ext_0err_hits, wa.can_1err_col_ok, wa.ext_1err_col_ok,
            wa.can_1err_hits, wa.ext_1err_hits, tw.elapsed().as_secs_f64()
        ));
    }

    let wits_json: Vec<String> = all_witnesses.iter().map(|h| {
        format!(
            "{{\"width\":{},\"col_order\":{:?},\"sub_alpha\":\"{}\",\"sort_alpha\":\"{}\",\"mode\":\"{}\",\"is_canonical\":{},\"n_errors\":{},\"err_pt_pos\":{},\"err_ct_pos\":{},\"orig_ct_ch\":\"{}\",\"new_ct_ch\":\"{}\",\"key_chars\":\"{}\"}}",
            h.width, h.col_order, h.sub_alpha, h.sort_alpha, h.mode, h.is_canonical,
            h.n_errors, h.err_pt_pos, h.err_ct_pos, h.orig_ct_ch, h.new_ct_ch, h.key_chars
        )
    }).collect();

    println!(
        "{{\"elapsed_s\":{:.3},\"total_witnesses\":{},\"per_width\":[{}],\"witnesses\":[{}]}}",
        t0.elapsed().as_secs_f64(), all_witnesses.len(), per_width_json.join(","), wits_json.join(",")
    );
}
