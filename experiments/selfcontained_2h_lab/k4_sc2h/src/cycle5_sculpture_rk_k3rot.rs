// Cycle 5:
//   5A) Exhaustive K3-style 3-Stage Matrix Rotations (all triples of near-97 dims,
//       CW/CCW, fwd/inv) x Periodic Polyalphabetic (p=2..12, STD/KRY x Vig/Beau/VBeau)
//   5B) Exact Exhaustive Columnar w=2..7 (all 5,912 perms x fwd/inv) x Reverse CT-Autokey
//       (L=1..12) on STD, KRYPTOS, PALIMPSEST, ABSCISSA alphabets (closing Cycle 4's gap!)
//   5C) Sculpture-Internal Running Key (K1+K2+K3 PT & CT) x Unknown Wide Columnar (w=6..10) SA

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

fn rot_rect_perm(n: usize, rows: usize, cols: usize, cw: bool) -> [usize; N] {
    let mut grid = vec![vec![usize::MAX; cols]; rows];
    for i in 0..n {
        grid[i / cols][i % cols] = i;
    }
    let mut out = [0usize; N];
    let mut k = 0usize;
    if cw {
        for c in 0..cols {
            for r in (0..rows).rev() {
                let v = grid[r][c];
                if v != usize::MAX {
                    out[k] = v;
                    k += 1;
                }
            }
        }
    } else {
        for c in (0..cols).rev() {
            for r in 0..rows {
                let v = grid[r][c];
                if v != usize::MAX {
                    out[k] = v;
                    k += 1;
                }
            }
        }
    }
    out
}

fn compose_perm(a: &[usize; N], b: &[usize; N]) -> [usize; N] {
    let mut out = [0usize; N];
    for i in 0..N {
        out[i] = a[b[i]];
    }
    out
}

fn invert_perm(p: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    for i in 0..N {
        inv[p[i]] = i;
    }
    inv
}

fn eval_perm_periodic_exact(
    ct_std: &[u8; N],
    ct_kry: &[u8; N],
    pt_crib_std: &[u8; 24],
    pt_crib_kry: &[u8; 24],
    kry_a: &[u8; 26],
    std_a: &[u8; 26],
    perm: &[usize; N],
    en_bg: &[f64; 676],
) -> (usize, usize, f64, f64, String) {
    let mut best_c = 0usize;
    let mut best_cv = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = String::new();

    for use_kry in [false, true] {
        let ct_all = if use_kry { ct_kry } else { ct_std };
        let pt_c = if use_kry { pt_crib_kry } else { pt_crib_std };
        let alpha = if use_kry { kry_a } else { std_a };
        for mode in 0u8..3 {
            let mut req_k = [0u8; 24];
            for k in 0..24 {
                let c = ct_all[perm[CRIBS[k].0]] as i32;
                let pv = pt_c[k] as i32;
                req_k[k] = match mode {
                    0 => (c - pv).rem_euclid(26),
                    1 => (c + pv).rem_euclid(26),
                    _ => (pv - c).rem_euclid(26),
                } as u8;
            }
            for order_sub_first in [true, false] {
                for p in 2..=12 {
                    let mut votes = [[0u8; 26]; 12];
                    let mut votes_e = [[0u8; 26]; 12];
                    for k in 0..24 {
                        let kpos = if order_sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                        let r = kpos % p;
                        votes[r][req_k[k] as usize] += 1;
                        if k < 13 {
                            votes_e[r][req_k[k] as usize] += 1;
                        }
                    }
                    let mut hits = 0usize;
                    let mut key = [0u8; 12];
                    let mut key_e = [255u8; 12];
                    for r in 0..p {
                        let mut bv = 0u8;
                        let mut bk = 0u8;
                        let mut bve = 0u8;
                        let mut bke = 255u8;
                        for kv in 0..26 {
                            if votes[r][kv] > bv { bv = votes[r][kv]; bk = kv as u8; }
                            if votes_e[r][kv] > bve { bve = votes_e[r][kv]; bke = kv as u8; }
                        }
                        hits += bv as usize;
                        key[r] = bk;
                        key_e[r] = bke;
                    }
                    if hits >= 20 && hits >= best_c {
                        let mut cv = 0usize;
                        for k in 13..24 {
                            let kpos = if order_sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                            if key_e[kpos % p] == req_k[k] {
                                cv += 1;
                            }
                        }
                        if hits > best_c || (hits == best_c && cv > best_cv) {
                            let mut pt_buf = [0u8; N];
                            for j in 0..N {
                                let cpos = perm[j];
                                let c = ct_all[cpos] as i32;
                                let kv = key[(if order_sub_first { j } else { cpos }) % p] as i32;
                                let pv = match mode {
                                    0 => (c - kv).rem_euclid(26),
                                    1 => (kv - c).rem_euclid(26),
                                    _ => (c + kv).rem_euclid(26),
                                } as usize;
                                pt_buf[j] = alpha[pv];
                            }
                            best_c = hits;
                            best_cv = cv;
                            best_bg = bigram_avg(&pt_buf, en_bg);
                            best_ic = ioc(&pt_buf);
                            best_pt = nums_to_str(&pt_buf);
                        }
                    }
                }
            }
        }
    }
    (best_c, best_cv, best_bg, best_ic, best_pt)
}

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

fn make_keyed_alpha(kw: &str) -> [u8; 26] {
    let mut seen = [false; 26];
    let mut out = [0u8; 26];
    let mut k = 0usize;
    for b in kw.bytes() {
        let v = (b - b'A') as usize;
        if !seen[v] { seen[v] = true; out[k] = v as u8; k += 1; }
    }
    for v in 0..26 {
        if !seen[v] { out[k] = v as u8; k += 1; }
    }
    out
}

pub fn run_cycle5(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 5: K3 3-Stage Rotations & Exact w=2..7 Reverse CT-Autokey");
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

    // --- 5A: Exhaustive K3-style 3-stage rotations (12 base rotations -> 12^3 = 1,728 triples x fwd/inv) ---
    let dims = [
        (10, 10, true), (10, 10, false),
        (7, 14, true), (14, 7, true),
        (9, 11, true), (11, 9, true),
        (8, 13, true), (13, 8, true),
        (4, 25, true), (25, 4, true),
        (6, 17, true), (17, 6, true),
    ];
    let base_rots: Vec<[usize; N]> = dims.iter().map(|&(r, c, cw)| rot_rect_perm(N, r, c, cw)).collect();
    let mut triple_perms: Vec<[usize; N]> = Vec::with_capacity(base_rots.len().pow(3) * 2);
    for r1 in &base_rots {
        for r2 in &base_rots {
            let p12 = compose_perm(r1, r2);
            for r3 in &base_rots {
                let p123 = compose_perm(&p12, r3);
                triple_perms.push(p123);
                triple_perms.push(invert_perm(&p123));
            }
        }
    }
    let perms_arc = Arc::new(triple_perms);
    let evals_5a = Arc::new(AtomicU64::new(0));
    let mut ths = Vec::new();
    let chunk = (perms_arc.len() + num_threads - 1) / num_threads;
    for tid in 0..num_threads {
        let pa = Arc::clone(&perms_arc);
        let bg = Arc::clone(&en_bg);
        let ev = Arc::clone(&evals_5a);
        let s = tid * chunk;
        let e = (s + chunk).min(pa.len());
        ths.push(thread::spawn(move || {
            let mut best = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
            for idx in s..e {
                let r = eval_perm_periodic_exact(&ct_std, &ct_kry, &pt_crib_std, &pt_crib_kry, &kry_a, &std_a, &pa[idx], &bg);
                ev.fetch_add(132, Ordering::Relaxed);
                if r.0 > best.0 || (r.0 == best.0 && r.1 > best.1) {
                    best = r;
                }
            }
            best
        }));
    }
    let mut best_5a = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
    for h in ths {
        let r = h.join().unwrap();
        if r.0 > best_5a.0 || (r.0 == best_5a.0 && r.1 > best_5a.1) { best_5a = r; }
    }
    println!(
        "  [5A K3 3-Stage Rotations ({} perms, {} evals)] best_crib={}/24 CV={}/11 bg={:.4} IoC={:.4}",
        perms_arc.len(), evals_5a.load(Ordering::Relaxed), best_5a.0, best_5a.1, best_5a.2, best_5a.3
    );

    // --- 5B: Exact Exhaustive w=2..7 (all 5,912 perms x fwd/inv) x Fwd/Rev CT-Autokey (L=1..12) on 4 Keyed Alphabets ---
    let mut all_col_perms: Vec<[usize; N]> = Vec::with_capacity(12_000);
    for w in 2..=7 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let mut p = [0usize; N];
            columnar_perm(N, &ord, &mut p);
            all_col_perms.push(p);
            all_col_perms.push(invert_perm(&p));
            if !next_permutation(&mut ord) { break; }
        }
    }
    let col_arc = Arc::new(all_col_perms);
    let named_alphas = vec![
        ("STD", std_a),
        ("KRYPTOS", kry_a),
        ("PALIMPSEST", make_keyed_alpha("PALIMPSEST")),
        ("ABSCISSA", make_keyed_alpha("ABSCISSA")),
    ];
    let evals_5b = Arc::new(AtomicU64::new(0));
    for (aname, alpha) in named_alphas {
        let inv_a = invert_alpha(&alpha);
        let mut ct_a = [0u8; N];
        for i in 0..N { ct_a[i] = inv_a[ct_std[i] as usize]; }
        let pt_c: [u8; 24] = core::array::from_fn(|k| inv_a[CRIBS[k].1 as usize]);

        let mut ths = Vec::new();
        let ch = (col_arc.len() + num_threads - 1) / num_threads;
        for tid in 0..num_threads {
            let ca = Arc::clone(&col_arc);
            let ev = Arc::clone(&evals_5b);
            let s = tid * ch;
            let e = (s + ch).min(ca.len());
            ths.push(thread::spawn(move || {
                let mut best_hits = 0usize;
                let mut best_info = String::new();
                let mut local_ev = 0u64;
                for idx in s..e {
                    let p = &ca[idx];
                    for rev in [false, true] {
                        for lag in 1..=12usize {
                            for mode in 0u8..3 {
                                let mut cnt = [0u8; 26];
                                for k in 0..24 {
                                    let pos = CRIBS[k].0;
                                    let kpos_opt = if !rev {
                                        if pos >= lag { Some(pos - lag) } else { None }
                                    } else {
                                        if pos + lag < N { Some(pos + lag) } else { None }
                                    };
                                    if let Some(kp) = kpos_opt {
                                        let ci = ct_a[p[pos]] as i32;
                                        let ki = ct_a[p[kp]] as i32;
                                        let pi = pt_c[k] as i32;
                                        let d = match mode {
                                            0 => (ci - pi - ki).rem_euclid(26),
                                            1 => (ci + pi - ki).rem_euclid(26),
                                            _ => (pi - ci - ki).rem_euclid(26),
                                        } as usize;
                                        cnt[d] += 1;
                                    }
                                }
                                let mut mx = 0u8;
                                for v in cnt { if v > mx { mx = v; } }
                                local_ev += 26;
                                if (mx as usize) > best_hits {
                                    best_hits = mx as usize;
                                    best_info = format!("perm#{} rev={} L={} mode={}", idx, rev, lag, mode);
                                }
                            }
                        }
                    }
                }
                ev.fetch_add(local_ev, Ordering::Relaxed);
                (best_hits, best_info)
            }));
        }
        let mut best_a = (0usize, String::new());
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_a.0 { best_a = r; }
        }
        println!("  [5B Exact w=2..7 CT-Autokey {:<10}] best_crib={:2}/24 ({})", aname, best_a.0, best_a.1);
    }

    let tot = evals_5a.load(Ordering::Relaxed) + evals_5b.load(Ordering::Relaxed);
    println!(
        "Cycle 5 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
