//! Exhaustive Exact Solver for H17 Character-Level VIC Staircase (Disrupted) Transposition
//! (widths w = 7, 8, 9; ALL 7! + 8! + 9! = 408,240 column orders x 2 boundaries x 2 directions)
//! x Periodic Polyalphabetic Substitution (p = 2..12, STD/KRYPTOS, Vig/Beau, Sub->Trans & Trans->Sub).
//!
//! Matches H17 `vic_disrupted_src(col_order, inclusive, length=97)` bit-for-bit.
//! Also reports exact unique-permutation counts per width (deduplicating equivalent 97-char maps).

use std::collections::HashSet;
use std::env;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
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

/// Bit-for-bit match of H17 `vic_disrupted_src(col_order, inclusive, length=97)`.
#[inline]
fn vic_disrupted_src(col_order: &[usize], inclusive: bool, out_src: &mut [u8; N]) {
    let w = col_order.len();
    let num_rows = (N + w - 1) / w;
    let mut tri_r = [0u8; N];
    let mut tri_c = [0u8; N];
    let mut rem_r = [0u8; N];
    let mut rem_c = [0u8; N];
    let mut n_tri = 0usize;
    let mut n_rem = 0usize;

    let mut k_idx = 0usize;
    let mut stop = col_order[0];
    for r in 0..num_rows {
        let row_len = w.min(N - r * w);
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
        if (inclusive && stop >= w) || (!inclusive && stop > w) {
            k_idx = (k_idx + 1) % w;
            stop = col_order[k_idx];
        }
    }

    let mut grid = [0u8; 16 * 16]; // max num_rows=14, max w=9 -> 14*9=126 <= 256
    let mut pt_idx = 0u8;
    for i in 0..n_tri {
        grid[(tri_r[i] as usize) * w + (tri_c[i] as usize)] = pt_idx;
        pt_idx += 1;
    }
    for i in 0..n_rem {
        grid[(rem_r[i] as usize) * w + (rem_c[i] as usize)] = pt_idx;
        pt_idx += 1;
    }

    let mut pos = 0usize;
    for &c in col_order {
        for r in 0..num_rows {
            if r * w + c < N {
                out_src[pos] = grid[r * w + c];
                pos += 1;
            }
        }
    }
}

#[inline]
fn invert_perm(src: &[u8; N], inv: &mut [u8; N]) {
    for j in 0..N {
        inv[src[j] as usize] = j as u8;
    }
}

#[derive(Clone)]
struct Hit {
    width: usize,
    col_order: Vec<usize>,
    inclusive: bool,
    dir: &'static str,
    order: &'static str,
    alpha: &'static str,
    mode: &'static str,
    period: usize,
    key_slots: Vec<i16>, // -1 if free
}

/// Check all 88 periodic models (2 orders x 2 alphas x 2 modes x 11 periods p=2..12)
/// on a single decryption gather map `sigma` (M[i] = C[sigma[i]]).
#[inline]
fn check_sigma_88(
    sigma: &[u8; N],
    ct_std: &[u8; N],
    ct_kry: &[u8; N],
    crib_std: &[u8; 24],
    crib_kry: &[u8; 24],
    width: usize,
    col_order: &[usize],
    inclusive: bool,
    dir: &'static str,
    hits: &mut Vec<Hit>,
) {
    // Pre-gather ciphertext indices at the 24 crib positions
    let mut c_s = [0u8; 24];
    let mut c_k = [0u8; 24];
    let mut sig_p = [0usize; 24];
    for ci in 0..24 {
        let j = sigma[CRIB_POS[ci]] as usize;
        sig_p[ci] = j;
        c_s[ci] = ct_std[j];
        c_k[ci] = ct_kry[j];
    }

    // 4 (alpha, mode) key-requirement vectors of length 24
    let mut reqs = [[0u8; 24]; 4];
    for ci in 0..24 {
        reqs[0][ci] = (c_s[ci] + 26 - crib_std[ci]) % 26; // STD Vig
        reqs[1][ci] = (c_s[ci] + crib_std[ci]) % 26;      // STD Beau
        reqs[2][ci] = (c_k[ci] + 26 - crib_kry[ci]) % 26; // KRY Vig
        reqs[3][ci] = (c_k[ci] + crib_kry[ci]) % 26;      // KRY Beau
    }

    let alpha_names = ["STD", "STD", "KRYPTOS", "KRYPTOS"];
    let mode_names = ["Vig", "Beau", "Vig", "Beau"];

    // Order 0: Sub->Trans (slot = CRIB_POS[ci] % p)
    // Order 1: Trans->Sub (slot = sig_p[ci] % p)
    for p in 2..=12usize {
        // Sub->Trans
        for am in 0..4 {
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
                    width, col_order: col_order.to_vec(), inclusive, dir,
                    order: "Sub->Trans", alpha: alpha_names[am], mode: mode_names[am],
                    period: p, key_slots: ks,
                });
            }
        }
        // Trans->Sub
        for am in 0..4 {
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
                    width, col_order: col_order.to_vec(), inclusive, dir,
                    order: "Trans->Sub", alpha: alpha_names[am], mode: mode_names[am],
                    period: p, key_slots: ks,
                });
            }
        }
    }
}

fn alpha_index(alpha: &[u8; 26], ch: u8) -> u8 {
    for i in 0..26 { if alpha[i] == ch { return i as u8; } }
    panic!("bad char");
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
    let mut ct_str = String::new();
    let mut threads: usize = 6;
    let mut count_unique = false;
    let mut min_w: usize = 7;
    let mut max_w: usize = 9;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ct" => { i += 1; ct_str = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            "--count-unique" => { count_unique = true; }
            "--min-w" => { i += 1; min_w = args[i].parse().unwrap(); }
            "--max-w" => { i += 1; max_w = args[i].parse().unwrap(); }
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

    let mut per_width_json = Vec::new();
    let mut all_hits: Vec<Hit> = Vec::new();
    let mut global_unique: HashSet<[u8; N]> = HashSet::new();

    for w in min_w..=max_w {
        let tw = Instant::now();
        // Partition by first element c0 in 0..w for clean parallel execution
        let width_hits = Arc::new(Mutex::new(Vec::<Hit>::new()));
        let width_unique = Arc::new(Mutex::new(HashSet::<[u8; N]>::new()));
        let next_c0 = Arc::new(Mutex::new(0usize));

        let mut handles = Vec::new();
        for _ in 0..threads.min(w).max(1) {
            let wh = Arc::clone(&width_hits);
            let wu = Arc::clone(&width_unique);
            let nc = Arc::clone(&next_c0);
            handles.push(thread::spawn(move || {
                let mut local_hits = Vec::new();
                let mut local_uniq: HashSet<[u8; N]> = HashSet::new();
                let mut src = [0u8; N];
                let mut inv = [0u8; N];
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
                        for &incl in &[true, false] {
                            vic_disrupted_src(&ord, incl, &mut src);
                            invert_perm(&src, &mut inv);
                            if count_unique {
                                local_uniq.insert(inv);
                                local_uniq.insert(src);
                            }
                            // fwd: encryption uses src -> decryption gather sigma = inv
                            check_sigma_88(&inv, &ct_std, &ct_kry, &crib_std, &crib_kry, w, &ord, incl, "fwd", &mut local_hits);
                            // inv: encryption uses inv -> decryption gather sigma = src
                            check_sigma_88(&src, &ct_std, &ct_kry, &crib_std, &crib_kry, w, &ord, incl, "inv", &mut local_hits);
                        }
                        if !next_permutation(&mut rest) { break; }
                    }
                }
                wh.lock().unwrap().extend(local_hits);
                if count_unique {
                    wu.lock().unwrap().extend(local_uniq);
                }
            }));
        }
        for h in handles { h.join().unwrap(); }

        let wh = Arc::try_unwrap(width_hits).ok().unwrap().into_inner().unwrap();
        let wu = Arc::try_unwrap(width_unique).ok().unwrap().into_inner().unwrap();
        let fact: u64 = (1..=(w as u64)).product();
        let raw_maps = fact * 4;
        let raw_evals = raw_maps * 88;
        let uniq_cnt = wu.len();
        if count_unique {
            global_unique.extend(wu);
        }
        let n_hits_w = wh.len();
        all_hits.extend(wh);
        per_width_json.push(format!(
            "{{\"width\":{},\"col_orders\":{},\"raw_maps\":{},\"unique_maps\":{},\"raw_evals\":{},\"hits\":{},\"elapsed_s\":{:.3}}}",
            w, fact, raw_maps, uniq_cnt, raw_evals, n_hits_w, tw.elapsed().as_secs_f64()
        ));
    }

    let hits_json: Vec<String> = all_hits.iter().map(|h| {
        format!(
            "{{\"width\":{},\"col_order\":{:?},\"inclusive\":{},\"dir\":\"{}\",\"order\":\"{}\",\"alpha\":\"{}\",\"mode\":\"{}\",\"period\":{},\"key_slots\":{:?}}}",
            h.width, h.col_order, h.inclusive, h.dir, h.order, h.alpha, h.mode, h.period, h.key_slots
        )
    }).collect();

    println!(
        "{{\"elapsed_s\":{:.3},\"global_unique_maps\":{},\"total_hits\":{},\"per_width\":[{}],\"hits\":[{}]}}",
        t0.elapsed().as_secs_f64(),
        global_unique.len(),
        all_hits.len(),
        per_width_json.join(","),
        hits_json.join(",")
    );
}
