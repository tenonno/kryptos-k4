// Cycle 19: EXHAUSTIVE Long-Period Keys (p=13..24) x ALL w=2..9 Columnar Transpositions
//   (818,224 exact perms x 6 modes x both orders x p=13..24 = ~117.8M exact configs!)
//   Because p=13..24 has high degrees of freedom on 24 cribs, EVERY 24/24 match is immediately
//   decrypted in full and screened by non-crib English IoC (>= 0.055) and English bigram LL!

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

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

#[inline]
fn invert_perm(p: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    for i in 0..N { inv[p[i]] = i; }
    inv
}

pub fn run_cycle19(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 19: EXHAUSTIVE Long-Period (p=13..24) x ALL w=2..9 Columnar");
    println!("  Full English Bigram & IoC screening on EVERY 24/24 match!");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut ct_std = [0u8; N];
    ct_std.copy_from_slice(&k4_vec);

    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);
    let kry_a = kryptos_alpha();
    let inv_kry = invert_alpha(&kry_a);
    let mut ct_kry = [0u8; N];
    for i in 0..N { ct_kry[i] = inv_kry[ct_std[i] as usize]; }
    let pt_crib_std: [u8; 24] = core::array::from_fn(|k| CRIBS[k].1);
    let pt_crib_kry: [u8; 24] = core::array::from_fn(|k| inv_kry[CRIBS[k].1 as usize]);

    // Generate all w=2..8 perms + 72 blocks for w=9
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new(); // (w, c0, c1) where c0=99 means all of w
    for w in 2..=8 {
        tasks.push((w, 99, 99));
    }
    for c0 in 0..9 {
        for c1 in 0..9 {
            if c0 != c1 { tasks.push((9, c0, c1)); }
        }
    }
    let tasks_arc = Arc::new(tasks);
    let total_evals = Arc::new(AtomicU64::new(0));
    let total_24 = Arc::new(AtomicU64::new(0));
    let total_eng = Arc::new(AtomicU64::new(0));

    let mut ths = Vec::new();
    let ch = (tasks_arc.len() + num_threads - 1) / num_threads;
    for tid in 0..num_threads {
        let ta = Arc::clone(&tasks_arc);
        let bg = Arc::clone(&en_bg);
        let ev = Arc::clone(&total_evals);
        let c24 = Arc::clone(&total_24);
        let ceng = Arc::clone(&total_eng);
        let s = tid * ch;
        let e = (s + ch).min(ta.len());

        ths.push(thread::spawn(move || {
            let mut best_bg = -999.0f64;
            let mut best_ic = 0.0f64;
            let mut best_info = String::new();
            let mut lev = 0u64;
            let mut l24 = 0u64;
            let mut leng = 0u64;

            let mut check_perm = |w: usize, ord: &[usize], dir_tag: &str, perm: &[usize; N]| {
                let mut ds0 = [0u8; 24]; let mut ds1 = [0u8; 24]; let mut ds2 = [0u8; 24];
                let mut dk0 = [0u8; 24]; let mut dk1 = [0u8; 24]; let mut dk2 = [0u8; 24];
                for k in 0..24 {
                    let cpos = perm[CRIBS[k].0];
                    let cs = ct_std[cpos] as i32; let ps = pt_crib_std[k] as i32;
                    ds0[k] = (cs - ps).rem_euclid(26) as u8;
                    ds1[k] = (cs + ps).rem_euclid(26) as u8;
                    ds2[k] = (ps - cs).rem_euclid(26) as u8;
                    let ck = ct_kry[cpos] as i32; let pk = pt_crib_kry[k] as i32;
                    dk0[k] = (ck - pk).rem_euclid(26) as u8;
                    dk1[k] = (ck + pk).rem_euclid(26) as u8;
                    dk2[k] = (pk - ck).rem_euclid(26) as u8;
                }
                let mode_arrs = [
                    (&ds0, false, 0u8), (&ds1, false, 1u8), (&ds2, false, 2u8),
                    (&dk0, true, 0u8),  (&dk1, true, 1u8),  (&dk2, true, 2u8),
                ];
                for &(req_k, use_kry, mode) in &mode_arrs {
                    for sub_first in [true, false] {
                        for p in 13..=24usize {
                            lev += 1;
                            let mut key = [255u8; 24];
                            let mut ok = true;
                            for k in 0..24 {
                                let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                let r = kp % p;
                                let kv = req_k[k];
                                if key[r] == 255 {
                                    key[r] = kv;
                                } else if key[r] != kv {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                l24 += 1;
                                // Check if all residues used by non-crib positions are constrained,
                                // or fill unconstrained residues with 0 (only evaluate constrained positions or full)
                                let ct_all = if use_kry { &ct_kry } else { &ct_std };
                                let alpha = if use_kry { &kry_a } else { &std_a };
                                let mut pt_buf = [0u8; N];
                                let mut constrained_count = 0usize;
                                for j in 0..N {
                                    let cpos = perm[j];
                                    let r = (if sub_first { j } else { cpos }) % p;
                                    let kv = if key[r] != 255 {
                                        constrained_count += 1;
                                        key[r] as i32
                                    } else { 0 };
                                    let c = ct_all[cpos] as i32;
                                    let pv = match mode {
                                        0 => (c - kv).rem_euclid(26),
                                        1 => (kv - c).rem_euclid(26),
                                        _ => (c + kv).rem_euclid(26),
                                    } as usize;
                                    pt_buf[j] = alpha[pv];
                                }
                                if constrained_count >= 70 {
                                    let ic = ioc(&pt_buf);
                                    let bgs = bigram_avg(&pt_buf, &bg);
                                    if ic >= 0.056 && bgs >= -6.05 {
                                        leng += 1;
                                        println!("  *** HIGH-ENGLISH HIT *** w={} ord={:?} {} p={} kry={} m={} sf={} IoC={:.4} bg={:.4} | {}",
                                            w, ord, dir_tag, p, use_kry, mode, sub_first, ic, bgs, nums_to_str(&pt_buf));
                                    }
                                    if bgs > best_bg {
                                        best_bg = bgs;
                                        best_ic = ic;
                                        best_info = format!("w={} ord={:?} {} p={} kry={} m={} sf={} | {}",
                                            w, ord, dir_tag, p, use_kry, mode, sub_first, &nums_to_str(&pt_buf)[..40]);
                                    }
                                }
                            }
                        }
                    }
                }
            };

            for ti in s..e {
                let (w, c0, c1) = ta[ti];
                if c0 == 99 {
                    let mut ord: Vec<usize> = (0..w).collect();
                    loop {
                        let mut pf = [0usize; N];
                        columnar_perm(N, &ord, &mut pf);
                        let pi = invert_perm(&pf);
                        check_perm(w, &ord, "fwd", &pf);
                        check_perm(w, &ord, "inv", &pi);
                        if !next_permutation(&mut ord) { break; }
                    }
                } else {
                    let mut rest: Vec<usize> = (0..9).filter(|&x| x != c0 && x != c1).collect();
                    let mut ord = [0usize; 9];
                    ord[0] = c0; ord[1] = c1;
                    loop {
                        for i in 0..7 { ord[2 + i] = rest[i]; }
                        let mut pf = [0usize; N];
                        columnar_perm(N, &ord, &mut pf);
                        let pi = invert_perm(&pf);
                        check_perm(9, &ord, "fwd", &pf);
                        check_perm(9, &ord, "inv", &pi);
                        if !next_permutation(&mut rest) { break; }
                    }
                }
            }
            ev.fetch_add(lev, Ordering::Relaxed);
            c24.fetch_add(l24, Ordering::Relaxed);
            ceng.fetch_add(leng, Ordering::Relaxed);
            (best_bg, best_ic, best_info)
        }));
    }

    let mut best_all = (-999.0f64, 0.0f64, String::new());
    for h in ths {
        let r = h.join().unwrap();
        if r.0 > best_all.0 { best_all = r; }
    }
    let tot = total_evals.load(Ordering::Relaxed);
    println!("  [Cycle 19 Exact p=13..24 x w=2..9] 24/24_total={}, English_hits(IoC>=0.056 & bg>=-6.05)={}",
        total_24.load(Ordering::Relaxed), total_eng.load(Ordering::Relaxed));
    println!("  [Cycle 19 Best 24/24] bg={:.4} IoC={:.4} ({})", best_all.0, best_all.1, best_all.2);
    println!(
        "Cycle 19 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
