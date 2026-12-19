//! Exhaustive Exact Coupled ACA Nicodemus Solver for widths w = 8, 9, 10 (5-row blocks, N = 97, no padding).
//!
//! Uses H09 `nicodemus_pi` gather convention (identical to official ACA Nicodemus.pdf):
//!   - Write plaintext row-by-row into `w` columns (97 letters, no padding).
//!   - Encrypt column `c` with keyword letter K[c] under `sub_alpha` in {STD, KRYPTOS}
//!     and `mode` in {Vig, VarBeau, Beau}.
//!   - Reorder columns by `col_order` (stable sort of K under `sort_alpha` in {STD, KRYPTOS},
//!     ties broken left-to-right), then take off 5 rows at a time down each column in order.
//!
//! For each enumerated column order (confirmed by actual counted leaves):
//!   1. Derive each column's key letter K[c] from the 24 official cribs (contradiction -> reject).
//!   2. Run exact O(w) minimum-rank feasibility DP to verify whether there exists a keyword K
//!      (filling any unconstrained columns) that stably sorts to `col_order` under `sort_alpha`.
//!   3. Separate Canonical (STD/STD/Vig) from the 11 Extension settings.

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

/// Build decryption gather `sigma` (M[i] = C[sigma[i]]) for ACA Nicodemus (5-row blocks, no padding).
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

/// Exact O(w) rank-order feasibility DP for stable left-to-right sorting.
/// `rank_of_col[c]` is in 0..25 if column c's key letter is fixed, or 255 if unconstrained.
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
struct Hit {
    width: usize,
    col_order: Vec<usize>,
    sub_alpha: &'static str,
    sort_alpha: &'static str,
    mode: &'static str,
    is_canonical: bool,
    key_chars: String, // '?' for unconstrained column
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

    // Precompute ciphertext & crib indices under STD (0) and KRYPTOS (1)
    let alphas = [STD_ALPHA, KRY_ALPHA];
    let alpha_names = ["STD", "KRYPTOS"];
    let mode_names = ["Vig", "VarBeau", "Beau"];

    let mut ct_idx = [[0u8; N]; 2];
    let mut crib_idx = [[0u8; 24]; 2];
    for a in 0..2 {
        for (p, b) in ct_str.bytes().enumerate() { ct_idx[a][p] = alpha_index(alphas[a], b); }
        for ci in 0..24 { crib_idx[a][ci] = alpha_index(alphas[a], CRIB_CHARS[ci]); }
    }

    // Conversion table: sort_rank[sub_a][sort_a][sub_k] = rank of alphas[sub_a][sub_k] in alphas[sort_a]
    let mut sort_rank = [[[0u8; 26]; 2]; 2];
    for sub_a in 0..2 {
        for sort_a in 0..2 {
            for k in 0..26 {
                let ch = alphas[sub_a][k];
                sort_rank[sub_a][sort_a][k] = alpha_index(alphas[sort_a], ch);
            }
        }
    }

    let mut per_width_json = Vec::new();
    let mut all_hits: Vec<Hit> = Vec::new();

    for w in min_w..=max_w {
        let tw = Instant::now();
        // Precompute column index for each crib position
        let mut crib_col = [0usize; 24];
        for ci in 0..24 { crib_col[ci] = CRIB_POS[ci] % w; }

        #[derive(Default)]
        struct WAgg {
            counted_orders: u64,
            counted_canonical_evals: u64,
            counted_extension_evals: u64,
            col_consistent_canonical: u64,
            col_consistent_extension: u64,
            hits: Vec<Hit>,
        }

        let wagg = Arc::new(Mutex::new(WAgg::default()));
        let next_c0 = Arc::new(Mutex::new(0usize));

        let mut handles = Vec::new();
        for _ in 0..threads.min(w).max(1) {
            let wa = Arc::clone(&wagg);
            let nc = Arc::clone(&next_c0);
            handles.push(thread::spawn(move || {
                let mut local = WAgg::default();
                let mut sigma = [0u8; N];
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

                        // For each sub_alpha in {STD, KRYPTOS} and mode in {Vig, VarBeau, Beau}:
                        for sub_a in 0..2 {
                            for mode in 0..3 {
                                let mut col_k = [255u8; 10];
                                let mut ok = true;
                                for ci in 0..24 {
                                    let j = sigma[CRIB_POS[ci]] as usize;
                                    let cv = ct_idx[sub_a][j];
                                    let pv = crib_idx[sub_a][ci];
                                    let kv = match mode {
                                        0 => (cv + 26 - pv) % 26, // Vig: C = P + K
                                        1 => (pv + 26 - cv) % 26, // VarBeau: C = P - K -> K = P - C
                                        _ => (cv + pv) % 26,      // Beau: C = K - P -> K = C + P
                                    };
                                    let c = crib_col[ci];
                                    if col_k[c] == 255 {
                                        col_k[c] = kv;
                                    } else if col_k[c] != kv {
                                        ok = false;
                                        break;
                                    }
                                }
                                for sort_a in 0..2 {
                                    let is_can = sub_a == 0 && sort_a == 0 && mode == 0;
                                    if is_can { local.counted_canonical_evals += 1; }
                                    else { local.counted_extension_evals += 1; }
                                    if !ok { continue; }
                                    if is_can { local.col_consistent_canonical += 1; }
                                    else { local.col_consistent_extension += 1; }

                                    let mut rk = [255u8; 10];
                                    for c in 0..w {
                                        if col_k[c] < 26 {
                                            rk[c] = sort_rank[sub_a][sort_a][col_k[c] as usize];
                                        }
                                    }
                                    if coupled_sort_feasible(w, &ord, &rk) {
                                        let key_str: String = (0..w).map(|c| {
                                            if col_k[c] < 26 { alphas[sub_a][col_k[c] as usize] as char } else { '?' }
                                        }).collect();
                                        local.hits.push(Hit {
                                            width: w,
                                            col_order: ord.clone(),
                                            sub_alpha: alpha_names[sub_a],
                                            sort_alpha: alpha_names[sort_a],
                                            mode: mode_names[mode],
                                            is_canonical: is_can,
                                            key_chars: key_str,
                                        });
                                    }
                                }
                            }
                        }
                        if !next_permutation(&mut rest) { break; }
                    }
                }
                let mut g = wa.lock().unwrap();
                g.counted_orders += local.counted_orders;
                g.counted_canonical_evals += local.counted_canonical_evals;
                g.counted_extension_evals += local.counted_extension_evals;
                g.col_consistent_canonical += local.col_consistent_canonical;
                g.col_consistent_extension += local.col_consistent_extension;
                g.hits.extend(local.hits);
            }));
        }
        for h in handles { h.join().unwrap(); }

        let wa = Arc::try_unwrap(wagg).ok().unwrap().into_inner().unwrap();
        let expected_fact: u64 = (1..=(w as u64)).product();
        assert_eq!(wa.counted_orders, expected_fact, "Leaf count mismatch for w={}", w);
        let can_hits = wa.hits.iter().filter(|h| h.is_canonical).count();
        let ext_hits = wa.hits.len() - can_hits;
        all_hits.extend(wa.hits);
        per_width_json.push(format!(
            "{{\"width\":{},\"counted_orders\":{},\"canonical_evals\":{},\"extension_evals\":{},\"col_consistent_canonical\":{},\"col_consistent_extension\":{},\"canonical_hits\":{},\"extension_hits\":{},\"elapsed_s\":{:.3}}}",
            w, wa.counted_orders, wa.counted_canonical_evals, wa.counted_extension_evals,
            wa.col_consistent_canonical, wa.col_consistent_extension, can_hits, ext_hits,
            tw.elapsed().as_secs_f64()
        ));
    }

    let hits_json: Vec<String> = all_hits.iter().map(|h| {
        format!(
            "{{\"width\":{},\"col_order\":{:?},\"sub_alpha\":\"{}\",\"sort_alpha\":\"{}\",\"mode\":\"{}\",\"is_canonical\":{},\"key_chars\":\"{}\"}}",
            h.width, h.col_order, h.sub_alpha, h.sort_alpha, h.mode, h.is_canonical, h.key_chars
        )
    }).collect();

    println!(
        "{{\"elapsed_s\":{:.3},\"total_hits\":{},\"per_width\":[{}],\"hits\":[{}]}}",
        t0.elapsed().as_secs_f64(), all_hits.len(), per_width_json.join(","), hits_json.join(",")
    );
}
