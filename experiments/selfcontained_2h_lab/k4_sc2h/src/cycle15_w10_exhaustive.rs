// Cycle 15: EXHAUSTIVE Width-10 Columnar Transposition (ALL 10! = 3,628,800 perms x fwd/inv = 7,257,600 perms!)
//   100% Exact (ZERO SA approximation!) against Periodic Polyalphabetic p=2..12 x 6 modes x both orders
//   = 958,003,200 exact configurations!
//   Also records any >= 22/24 hit with full English bigram & IoC + strict CV!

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

pub fn run_cycle15(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 15: EXHAUSTIVE Width-10 Columnar (ALL 10!x2 = 7,257,600 perms!)");
    println!("  Exact Periodic p=2..12 x 6 modes x both orders = 958,003,200 configs");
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

    // Partition 10! by first 2 columns (10 * 9 = 90 blocks of 8! = 40,320 perms each)
    let mut blocks: Vec<(usize, usize)> = Vec::with_capacity(90);
    for c0 in 0..10 {
        for c1 in 0..10 {
            if c0 != c1 { blocks.push((c0, c1)); }
        }
    }
    let blocks_arc = Arc::new(blocks);
    let total_evals = Arc::new(AtomicU64::new(0));
    let hits_24 = Arc::new(AtomicU64::new(0));
    let hits_23 = Arc::new(AtomicU64::new(0));

    let mut ths = Vec::new();
    let ch = (blocks_arc.len() + num_threads - 1) / num_threads;
    for tid in 0..num_threads {
        let ba = Arc::clone(&blocks_arc);
        let bg = Arc::clone(&en_bg);
        let ev = Arc::clone(&total_evals);
        let h24 = Arc::clone(&hits_24);
        let h23 = Arc::clone(&hits_23);
        let s = tid * ch;
        let e = (s + ch).min(ba.len());

        ths.push(thread::spawn(move || {
            let mut best = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
            let mut lev = 0u64;
            let mut l24 = 0u64;
            let mut l23 = 0u64;

            for bi in s..e {
                let (c0, c1) = ba[bi];
                let mut rest: Vec<usize> = (0..10).filter(|&x| x != c0 && x != c1).collect();
                let mut ord = [0usize; 10];
                ord[0] = c0;
                ord[1] = c1;

                loop {
                    for i in 0..8 { ord[2 + i] = rest[i]; }
                    let mut pf = [0usize; N];
                    columnar_perm(N, &ord, &mut pf);
                    let pi = invert_perm(&pf);

                    for (dir_tag, perm) in [("fwd", &pf), ("inv", &pi)] {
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
                                for p in 2..=12usize {
                                    lev += 1;
                                    let mut votes = [[0u8; 26]; 12];
                                    for k in 0..24 {
                                        let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                        votes[kp % p][req_k[k] as usize] += 1;
                                    }
                                    let mut hits = 0usize;
                                    for r in 0..p {
                                        let mut bv = 0u8;
                                        for kv in 0..26 { if votes[r][kv] > bv { bv = votes[r][kv]; } }
                                        hits += bv as usize;
                                    }
                                    if hits >= 23 {
                                        if hits == 24 { l24 += 1; } else { l23 += 1; }
                                        // Full decrypt & English check
                                        let mut votes_e = [[0u8; 26]; 12];
                                        for k in 0..13 {
                                            let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                            votes_e[kp % p][req_k[k] as usize] += 1;
                                        }
                                        let mut key = [0u8; 12]; let mut key_e = [255u8; 12];
                                        for r in 0..p {
                                            let mut bv = 0u8; let mut bk = 0u8;
                                            let mut bve = 0u8; let mut bke = 255u8;
                                            for kv in 0..26 {
                                                if votes[r][kv] > bv { bv = votes[r][kv]; bk = kv as u8; }
                                                if votes_e[r][kv] > bve { bve = votes_e[r][kv]; bke = kv as u8; }
                                            }
                                            key[r] = bk; key_e[r] = bke;
                                        }
                                        let mut cv = 0usize;
                                        for k in 13..24 {
                                            let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                            if key_e[kp % p] == req_k[k] { cv += 1; }
                                        }
                                        let ct_all = if use_kry { &ct_kry } else { &ct_std };
                                        let alpha = if use_kry { &kry_a } else { &std_a };
                                        let mut pt_buf = [0u8; N];
                                        for j in 0..N {
                                            let cpos = perm[j];
                                            let c = ct_all[cpos] as i32;
                                            let kv = key[(if sub_first { j } else { cpos }) % p] as i32;
                                            let pv = match mode {
                                                0 => (c - kv).rem_euclid(26),
                                                1 => (kv - c).rem_euclid(26),
                                                _ => (c + kv).rem_euclid(26),
                                            } as usize;
                                            pt_buf[j] = alpha[pv];
                                        }
                                        let bg_sc = bigram_avg(&pt_buf, &bg);
                                        let ic = ioc(&pt_buf);
                                        // Alert immediately if English-like!
                                        if hits == 24 && ic >= 0.055 {
                                            println!("  *** BREAKTHROUGH ALERT *** w=10 ord={:?} {} kry={} m={} sf={} p={} IoC={:.4} bg={:.4} | {}",
                                                ord, dir_tag, use_kry, mode, sub_first, p, ic, bg_sc, nums_to_str(&pt_buf));
                                        }
                                        if hits > best.0 || (hits == best.0 && bg_sc > best.2) {
                                            best = (hits, cv, bg_sc, ic,
                                                format!("ord={:?} {} kry={} m={} sf={} p={} | {}", ord, dir_tag, use_kry, mode, sub_first, p, &nums_to_str(&pt_buf)[..40]));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if !next_permutation(&mut rest) { break; }
                }
            }
            ev.fetch_add(lev, Ordering::Relaxed);
            h24.fetch_add(l24, Ordering::Relaxed);
            h23.fetch_add(l23, Ordering::Relaxed);
            best
        }));
    }

    let mut best_all = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
    for h in ths {
        let r = h.join().unwrap();
        if r.0 > best_all.0 || (r.0 == best_all.0 && r.2 > best_all.2) { best_all = r; }
    }
    let tot = total_evals.load(Ordering::Relaxed);
    println!("  [Cycle 15 Exact w=10] hits_24={}, hits_23={}", hits_24.load(Ordering::Relaxed), hits_23.load(Ordering::Relaxed));
    println!("  [Cycle 15 Best] crib={}/24 CV={}/11 bg={:.4} IoC={:.4} ({})",
        best_all.0, best_all.1, best_all.2, best_all.3, best_all.4);
    println!(
        "Cycle 15 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
