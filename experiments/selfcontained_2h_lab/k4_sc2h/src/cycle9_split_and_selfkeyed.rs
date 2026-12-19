// Cycle 9: Self-Contained Split-K4 Independent 2-Stage (all 30 cut points between cribs)
//          + Self-Keyed Columnar Transposition (K4's own substrings as transposition key)
//          + Data-Dependent Jumping Transposition x Periodic Sub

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

fn eval_slice_col_sub(
    ct_slice: &[u8],
    cribs_local: &[(usize, u8)],
    alpha: &[u8; 26],
    en_bg: &[f64; 676],
    max_w: usize,
    max_p: usize,
) -> (usize, f64, f64, String, u64) {
    let m = ct_slice.len();
    let target = cribs_local.len();
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = String::new();
    let mut evals = 0u64;

    let mut perm = vec![0usize; m];
    let mut inv_p = vec![0usize; m];
    let mut pt_buf = vec![0u8; m];

    for w in 2..=max_w {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            columnar_perm(m, &ord, &mut perm);
            for i in 0..m { inv_p[perm[i]] = i; }
            for p_use in [&perm, &inv_p] {
                for mode in 0u8..3 {
                    let mut req = [0u8; 16];
                    for (k, &(pos, pv)) in cribs_local.iter().enumerate() {
                        let c = ct_slice[p_use[pos]] as i32;
                        req[k] = match mode {
                            0 => (c - pv as i32).rem_euclid(26),
                            1 => (c + pv as i32).rem_euclid(26),
                            _ => (pv as i32 - c).rem_euclid(26),
                        } as u8;
                    }
                    for p in 2..=max_p {
                        evals += 1;
                        let mut votes = [[0u8; 26]; 8];
                        for (k, &(pos, _)) in cribs_local.iter().enumerate() {
                            votes[pos % p][req[k] as usize] += 1;
                        }
                        let mut hits = 0usize;
                        let mut key = [0u8; 8];
                        for r in 0..p {
                            let mut bv = 0u8;
                            let mut bk = 0u8;
                            for kv in 0..26 {
                                if votes[r][kv] > bv { bv = votes[r][kv]; bk = kv as u8; }
                            }
                            hits += bv as usize;
                            key[r] = bk;
                        }
                        if hits == target {
                            for j in 0..m {
                                let c = ct_slice[p_use[j]] as i32;
                                let kv = key[j % p] as i32;
                                let pv = match mode {
                                    0 => (c - kv).rem_euclid(26),
                                    1 => (kv - c).rem_euclid(26),
                                    _ => (c + kv).rem_euclid(26),
                                } as usize;
                                pt_buf[j] = alpha[pv];
                            }
                            let bg = bigram_avg(&pt_buf, en_bg);
                            let ic = ioc(&pt_buf);
                            if hits > best_c || (hits == best_c && bg > best_bg) {
                                best_c = hits;
                                best_bg = bg;
                                best_ic = ic;
                                best_pt = nums_to_str(&pt_buf);
                            }
                        } else if hits > best_c {
                            best_c = hits;
                        }
                    }
                }
            }
            if !next_permutation(&mut ord) { break; }
        }
    }
    (best_c, best_bg, best_ic, best_pt, evals)
}

pub fn run_cycle9(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 9: Split-K4 Independent 2-Stage & Self-Keyed / Jumping Trans");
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

    // --- 9A: Split-K4 at all 30 cut points (34..=63) with independent w=2..6 Col x Sub (p=2..5) ---
    let evals_9a = Arc::new(AtomicU64::new(0));
    let mut ths = Vec::new();
    let cuts: Vec<usize> = (34..=63).collect();
    let cuts_arc = Arc::new(cuts);
    let ch = (cuts_arc.len() + num_threads - 1) / num_threads;

    for tid in 0..num_threads {
        let ca = Arc::clone(&cuts_arc);
        let bg = Arc::clone(&en_bg);
        let ev = Arc::clone(&evals_9a);
        let s = tid * ch;
        let e = (s + ch).min(ca.len());
        ths.push(thread::spawn(move || {
            let mut best_left = (0usize, -999.0f64, 0.0f64, String::new(), 0usize);
            let mut best_right = (0usize, -999.0f64, 0.0f64, String::new(), 0usize);
            for ci in s..e {
                let cut = ca[ci];
                for use_kry in [false, true] {
                    let ct_all = if use_kry { &ct_kry } else { &ct_std };
                    let alpha = if use_kry { &kry_a } else { &std_a };
                    let inv_a = if use_kry { inv_kry } else { std_a };
                    let left_cribs: Vec<(usize, u8)> = CRIBS[0..13].iter().map(|&(p, ch)| (p, inv_a[ch as usize])).collect();
                    let right_cribs: Vec<(usize, u8)> = CRIBS[13..24].iter().map(|&(p, ch)| (p - cut, inv_a[ch as usize])).collect();

                    let (lc, lbg, lic, lpt, lev) = eval_slice_col_sub(&ct_all[..cut], &left_cribs, alpha, &bg, 6, 5);
                    let (rc, rbg, ric, rpt, rev) = eval_slice_col_sub(&ct_all[cut..], &right_cribs, alpha, &bg, 6, 5);
                    ev.fetch_add(lev + rev, Ordering::Relaxed);

                    if lc > best_left.0 || (lc == best_left.0 && lbg > best_left.1) {
                        best_left = (lc, lbg, lic, lpt, cut);
                    }
                    if rc > best_right.0 || (rc == best_right.0 && rbg > best_right.1) {
                        best_right = (rc, rbg, ric, rpt, cut);
                    }
                }
            }
            (best_left, best_right)
        }));
    }
    let mut bl = (0usize, -999.0f64, 0.0f64, String::new(), 0usize);
    let mut br = (0usize, -999.0f64, 0.0f64, String::new(), 0usize);
    for h in ths {
        let (l, r) = h.join().unwrap();
        if l.0 > bl.0 || (l.0 == bl.0 && l.1 > bl.1) { bl = l; }
        if r.0 > br.0 || (r.0 == br.0 && r.1 > br.1) { br = r; }
    }
    println!(
        "  [9A Split-K4 Left  (30 cuts, w=2..6, p=2..5)] best={}/13 bg={:.4} IoC={:.4} cut={} | {}",
        bl.0, bl.1, bl.2, bl.4, if bl.3.len() > 36 { &bl.3[..36] } else { &bl.3 }
    );
    println!(
        "  [9A Split-K4 Right (30 cuts, w=2..6, p=2..5)] best={}/11 bg={:.4} IoC={:.4} cut={} | {}",
        br.0, br.1, br.2, br.4, if br.3.len() > 36 { &br.3[..36] } else { &br.3 }
    );

    // --- 9B: Self-Keyed Columnar (K4's own substrings of len w=4..16 as transposition keyword) ---
    let mut evals_9b = 0u64;
    let mut best_9b = (0usize, -999.0f64, 0.0f64, String::new());
    for w in 4..=16usize {
        for start in 0..=(N - w) {
            let mut pairs: Vec<(u8, usize)> = (0..w).map(|i| (ct_std[start + i], i)).collect();
            pairs.sort();
            let ord: Vec<usize> = pairs.into_iter().map(|(_, i)| i).collect();
            let mut perm = [0usize; N];
            columnar_perm(N, &ord, &mut perm);
            let mut inv_p = [0usize; N];
            for i in 0..N { inv_p[perm[i]] = i; }

            for p_use in [&perm, &inv_p] {
                for use_kry in [false, true] {
                    let ct_all = if use_kry { &ct_kry } else { &ct_std };
                    let alpha = if use_kry { &kry_a } else { &std_a };
                    let inv_a = if use_kry { inv_kry } else { std_a };
                    for mode in 0u8..3 {
                        let mut req = [0u8; 24];
                        for k in 0..24 {
                            let c = ct_all[p_use[CRIBS[k].0]] as i32;
                            let pv = inv_a[CRIBS[k].1 as usize] as i32;
                            req[k] = match mode {
                                0 => (c - pv).rem_euclid(26),
                                1 => (c + pv).rem_euclid(26),
                                _ => (pv - c).rem_euclid(26),
                            } as u8;
                        }
                        for p in 2..=12 {
                            evals_9b += 1;
                            let mut votes = [[0u8; 26]; 12];
                            for k in 0..24 { votes[CRIBS[k].0 % p][req[k] as usize] += 1; }
                            let mut hits = 0usize;
                            let mut key = [0u8; 12];
                            for r in 0..p {
                                let mut bv = 0u8; let mut bk = 0u8;
                                for kv in 0..26 { if votes[r][kv] > bv { bv = votes[r][kv]; bk = kv as u8; } }
                                hits += bv as usize; key[r] = bk;
                            }
                            if hits > best_9b.0 {
                                let mut pt_buf = [0u8; N];
                                for j in 0..N {
                                    let c = ct_all[p_use[j]] as i32;
                                    let kv = key[j % p] as i32;
                                    let pv = match mode {
                                        0 => (c - kv).rem_euclid(26),
                                        1 => (kv - c).rem_euclid(26),
                                        _ => (c + kv).rem_euclid(26),
                                    } as usize;
                                    pt_buf[j] = alpha[pv];
                                }
                                best_9b = (hits, bigram_avg(&pt_buf, &en_bg), ioc(&pt_buf), nums_to_str(&pt_buf));
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "  [9B Self-Keyed Columnar ({} evals)] best={:2}/24 bg={:.4} IoC={:.4}",
        evals_9b, best_9b.0, best_9b.1, best_9b.2
    );

    // --- 9C: Data-Dependent Jumping Transposition (step forward by (CT[cur]+off) skipping visited) ---
    let mut evals_9c = 0u64;
    let mut best_9c = (0usize, -999.0f64, 0.0f64);
    for start in 0..N {
        for off in 1..=26usize {
            let mut visited = [false; N];
            let mut perm = [0usize; N];
            let mut cur = start;
            for step_i in 0..N {
                perm[step_i] = cur;
                visited[cur] = true;
                if step_i + 1 < N {
                    let mut jumps = (ct_std[cur] as usize) + off;
                    while jumps > 0 {
                        cur = (cur + 1) % N;
                        if !visited[cur] { jumps -= 1; }
                    }
                }
            }
            let mut inv_p = [0usize; N];
            for i in 0..N { inv_p[perm[i]] = i; }
            for p_use in [&perm, &inv_p] {
                for use_kry in [false, true] {
                    let ct_all = if use_kry { &ct_kry } else { &ct_std };
                    let inv_a = if use_kry { inv_kry } else { std_a };
                    for mode in 0u8..3 {
                        let mut req = [0u8; 24];
                        for k in 0..24 {
                            let c = ct_all[p_use[CRIBS[k].0]] as i32;
                            let pv = inv_a[CRIBS[k].1 as usize] as i32;
                            req[k] = match mode {
                                0 => (c - pv).rem_euclid(26),
                                1 => (c + pv).rem_euclid(26),
                                _ => (pv - c).rem_euclid(26),
                            } as u8;
                        }
                        for p in 2..=10 {
                            evals_9c += 1;
                            let mut votes = [[0u8; 26]; 10];
                            for k in 0..24 { votes[CRIBS[k].0 % p][req[k] as usize] += 1; }
                            let mut hits = 0usize;
                            for r in 0..p {
                                let mut bv = 0u8;
                                for kv in 0..26 { if votes[r][kv] > bv { bv = votes[r][kv]; } }
                                hits += bv as usize;
                            }
                            if hits > best_9c.0 {
                                best_9c = (hits, 0.0, 0.0);
                            }
                        }
                    }
                }
            }
        }
    }
    println!("  [9C Data-Dependent Jumping Trans ({} evals)] best={:2}/24", evals_9c, best_9c.0);

    let tot = evals_9a.load(Ordering::Relaxed) + evals_9b + evals_9c;
    println!(
        "Cycle 9 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
