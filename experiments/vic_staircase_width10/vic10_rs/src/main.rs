//! Exhaustive Exact Width-10 Solver for H17 Character-Level VIC Staircase Transposition
//! (w = 10 ONLY: ALL 10! = 3,628,800 column orders x 2 boundaries x 2 directions
//!  = 14,515,200 raw maps x 88 periodic models = 1,277,337,600 exact 24-crib evaluations).
//!
//! Buffer audit for w = 10, N = 97:
//!   - num_rows = ceil(97 / 10) = 10 -> num_rows * w = 100 <= GRID_CAP (256).
//!   - tri_r/tri_c/rem_r/rem_c: fixed [u8; 97], n_tri + n_rem == 97.
//!   - slot_val: fixed [u8; 12] for periods p = 2..=12.
//!   - Uniqueness hash set intentionally omitted (uniqueness_unmeasured = true).
//!   - Enumeration confirmed by actual counted leaves (counted_col_orders, counted_raw_maps,
//!     counted_raw_evals), NOT factorial formula alone.

use std::env;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const W: usize = 10;
const GRID_CAP: usize = 256; // 10 * 10 = 100 <= 256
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

/// Bit-for-bit match of H17 `vic_disrupted_src(col_order, inclusive, length=97)` at w = 10.
#[inline]
fn vic_disrupted_src_w10(col_order: &[usize; W], inclusive: bool, out_src: &mut [u8; N]) {
    let num_rows = (N + W - 1) / W; // 10
    debug_assert!(num_rows * W <= GRID_CAP);
    let mut tri_r = [0u8; N];
    let mut tri_c = [0u8; N];
    let mut rem_r = [0u8; N];
    let mut rem_c = [0u8; N];
    let mut n_tri = 0usize;
    let mut n_rem = 0usize;

    let mut k_idx = 0usize;
    let mut stop = col_order[0];
    for r in 0..num_rows {
        let row_len = W.min(N - r * W);
        let cut = if inclusive { (stop + 1).min(row_len) } else { stop.min(row_len) };
        for c in 0..cut {
            tri_r[n_tri] = r as u8;
            tri_c[n_tri] = c as u8;
            n_tri += 1;
        }
        for c in cut..row_len {
            rem_r[n_rem] = r as u8;
            rem_c[n_rem] = c as u8;
            n_rem += 1;
        }
        stop += 1;
        if (inclusive && stop >= W) || (!inclusive && stop > W) {
            k_idx = (k_idx + 1) % W;
            stop = col_order[k_idx];
        }
    }
    debug_assert_eq!(n_tri + n_rem, N);

    let mut grid = [0u8; GRID_CAP];
    let mut pt_idx = 0u8;
    for i in 0..n_tri {
        grid[(tri_r[i] as usize) * W + (tri_c[i] as usize)] = pt_idx;
        pt_idx += 1;
    }
    for i in 0..n_rem {
        grid[(rem_r[i] as usize) * W + (rem_c[i] as usize)] = pt_idx;
        pt_idx += 1;
    }

    let mut pos = 0usize;
    for &c in col_order {
        for r in 0..num_rows {
            if r * W + c < N {
                out_src[pos] = grid[r * W + c];
                pos += 1;
            }
        }
    }
    debug_assert_eq!(pos, N);
}

#[inline]
fn invert_perm(src: &[u8; N], inv: &mut [u8; N]) {
    for j in 0..N {
        inv[src[j] as usize] = j as u8;
    }
}

#[derive(Clone)]
struct Hit {
    col_order: [usize; W],
    inclusive: bool,
    dir: &'static str,
    order: &'static str,
    alpha: &'static str,
    mode: &'static str,
    period: usize,
    key_slots: Vec<i16>,
}

/// Exact 88-model periodic check on a single decryption gather map `sigma` (M[i] = C[sigma[i]]).
/// Returns number of periodic models evaluated (always 88).
#[inline]
fn check_sigma_88(
    sigma: &[u8; N],
    ct_std: &[u8; N],
    ct_kry: &[u8; N],
    crib_std: &[u8; 24],
    crib_kry: &[u8; 24],
    col_order: &[usize; W],
    inclusive: bool,
    dir: &'static str,
    hits: &mut Vec<Hit>,
) -> u64 {
    let mut c_s = [0u8; 24];
    let mut c_k = [0u8; 24];
    let mut sig_p = [0usize; 24];
    for ci in 0..24 {
        let j = sigma[CRIB_POS[ci]] as usize;
        sig_p[ci] = j;
        c_s[ci] = ct_std[j];
        c_k[ci] = ct_kry[j];
    }

    let mut reqs = [[0u8; 24]; 4];
    for ci in 0..24 {
        reqs[0][ci] = (c_s[ci] + 26 - crib_std[ci]) % 26; // STD Vig
        reqs[1][ci] = (c_s[ci] + crib_std[ci]) % 26;      // STD Beau
        reqs[2][ci] = (c_k[ci] + 26 - crib_kry[ci]) % 26; // KRY Vig
        reqs[3][ci] = (c_k[ci] + crib_kry[ci]) % 26;      // KRY Beau
    }

    let alpha_names = ["STD", "STD", "KRYPTOS", "KRYPTOS"];
    let mode_names = ["Vig", "Beau", "Vig", "Beau"];
    let mut evals = 0u64;

    for p in 2..=12usize {
        // Sub->Trans
        for am in 0..4 {
            evals += 1;
            let mut slot_val = [255u8; 12];
            let mut ok = true;
            for ci in 0..24 {
                let s = CRIB_POS[ci] % p;
                let v = reqs[am][ci];
                if slot_val[s] == 255 {
                    slot_val[s] = v;
                } else if slot_val[s] != v {
                    ok = false;
                    break;
                }
            }
            if ok {
                let ks: Vec<i16> = (0..p).map(|s| if slot_val[s] == 255 { -1 } else { slot_val[s] as i16 }).collect();
                hits.push(Hit {
                    col_order: *col_order, inclusive, dir,
                    order: "Sub->Trans", alpha: alpha_names[am], mode: mode_names[am],
                    period: p, key_slots: ks,
                });
            }
        }
        // Trans->Sub
        for am in 0..4 {
            evals += 1;
            let mut slot_val = [255u8; 12];
            let mut ok = true;
            for ci in 0..24 {
                let s = sig_p[ci] % p;
                let v = reqs[am][ci];
                if slot_val[s] == 255 {
                    slot_val[s] = v;
                } else if slot_val[s] != v {
                    ok = false;
                    break;
                }
            }
            if ok {
                let ks: Vec<i16> = (0..p).map(|s| if slot_val[s] == 255 { -1 } else { slot_val[s] as i16 }).collect();
                hits.push(Hit {
                    col_order: *col_order, inclusive, dir,
                    order: "Trans->Sub", alpha: alpha_names[am], mode: mode_names[am],
                    period: p, key_slots: ks,
                });
            }
        }
    }
    evals
}

fn alpha_index(alpha: &[u8; 26], ch: u8) -> u8 {
    for i in 0..26 { if alpha[i] == ch { return i as u8; } }
    panic!("bad char");
}

#[derive(Default)]
struct Agg {
    counted_col_orders: u64,
    counted_raw_maps: u64,
    counted_raw_evals: u64,
    hits: Vec<Hit>,
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
    let mut ct_str = String::new();
    let mut threads: usize = 6;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ct" => { i += 1; ct_str = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    assert_eq!(ct_str.len(), N);

    let mut ct_std = [0u8; N];
    let mut ct_kry = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() {
        ct_std[idx] = alpha_index(STD_ALPHA, b);
        ct_kry[idx] = alpha_index(KRY_ALPHA, b);
    }
    let mut crib_std = [0u8; 24];
    let mut crib_kry = [0u8; 24];
    for ci in 0..24 {
        crib_std[ci] = alpha_index(STD_ALPHA, CRIB_CHARS[ci]);
        crib_kry[ci] = alpha_index(KRY_ALPHA, CRIB_CHARS[ci]);
    }

    // Partition by first element c0 in 0..10 (each branch has 9! = 362,880 leaves)
    let agg = Arc::new(Mutex::new(Agg::default()));
    let next_c0 = Arc::new(Mutex::new(0usize));

    let mut handles = Vec::new();
    for _ in 0..threads.min(W).max(1) {
        let ag = Arc::clone(&agg);
        let nc = Arc::clone(&next_c0);
        handles.push(thread::spawn(move || {
            let mut local = Agg::default();
            let mut src = [0u8; N];
            let mut inv = [0u8; N];
            loop {
                let c0 = {
                    let mut g = nc.lock().unwrap();
                    if *g >= W { break; }
                    let v = *g; *g += 1; v
                };
                let mut rest: Vec<usize> = (0..W).filter(|&x| x != c0).collect();
                let mut ord = [0usize; W];
                ord[0] = c0;
                loop {
                    for k in 0..(W - 1) { ord[k + 1] = rest[k]; }
                    local.counted_col_orders += 1;
                    for &incl in &[true, false] {
                        vic_disrupted_src_w10(&ord, incl, &mut src);
                        invert_perm(&src, &mut inv);
                        local.counted_raw_maps += 2;
                        local.counted_raw_evals += check_sigma_88(
                            &inv, &ct_std, &ct_kry, &crib_std, &crib_kry, &ord, incl, "fwd", &mut local.hits,
                        );
                        local.counted_raw_evals += check_sigma_88(
                            &src, &ct_std, &ct_kry, &crib_std, &crib_kry, &ord, incl, "inv", &mut local.hits,
                        );
                    }
                    if !next_permutation(&mut rest) { break; }
                }
            }
            let mut g = ag.lock().unwrap();
            g.counted_col_orders += local.counted_col_orders;
            g.counted_raw_maps += local.counted_raw_maps;
            g.counted_raw_evals += local.counted_raw_evals;
            g.hits.extend(local.hits);
        }));
    }
    for h in handles { h.join().unwrap(); }

    let g = Arc::try_unwrap(agg).ok().unwrap().into_inner().unwrap();
    assert_eq!(g.counted_col_orders, 3_628_800, "Leaf count mismatch!");
    assert_eq!(g.counted_raw_maps, 14_515_200, "Raw map count mismatch!");
    assert_eq!(g.counted_raw_evals, 1_277_337_600, "Raw eval count mismatch!");

    let hits_json: Vec<String> = g.hits.iter().map(|h| {
        format!(
            "{{\"width\":10,\"col_order\":{:?},\"inclusive\":{},\"dir\":\"{}\",\"order\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"period\":{},\"key_slots\":{:?}}}",
            h.col_order, h.inclusive, h.dir, h.order, h.alpha, h.mode, h.period, h.key_slots
        )
    }).collect();

    println!(
        "{{\"width\":10,\"uniqueness_unmeasured\":true,\"counted_col_orders\":{},\"counted_raw_maps\":{},\"counted_raw_evals\":{},\"total_hits\":{},\"elapsed_s\":{:.3},\"hits\":[{}]}}",
        g.counted_col_orders, g.counted_raw_maps, g.counted_raw_evals, g.hits.len(),
        t0.elapsed().as_secs_f64(), hits_json.join(",")
    );
}
