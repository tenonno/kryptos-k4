// Track 1: Book-Free Running Key Reverse-Inference with Unknown 26-letter Alphabet
// (Quagmire III) x English & German Bigram Models + Literary Soft-Crib ('THE')
// + Null-Model Calibration (Shuffled K4) & Synthetic Positive Control.

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// Recover 24-char running key (13 + 11) under Quagmire III with alphabet `alpha`
// mode 0: Vig  (K_idx = (C_idx - P_idx) mod 26)
// mode 1: Beau (K_idx = (C_idx + P_idx) mod 26)
// mode 2: VBeau(K_idx = (P_idx - C_idx) mod 26)
#[inline]
fn eval_rk_q3(
    ct: &[u8; N],
    perm: &[usize; N],
    inv_a: &[u8; 26],
    alpha: &[u8; 26],
    mode: u8,
    bg_table: &[f64; 676],
    include_the: bool,
) -> (f64, [u8; 27]) {
    let mut keys = [0u8; 27];
    // Segment 1: EASTNORTHEAST (indices 0..13 in CRIBS -> pos 21..33)
    for k in 0..13 {
        let (pos, pt_ch) = CRIBS[k];
        let ci = inv_a[ct[perm[pos]] as usize] as i32;
        let pi = inv_a[pt_ch as usize] as i32;
        let ki = match mode {
            0 => (ci - pi).rem_euclid(26),
            1 => (ci + pi).rem_euclid(26),
            _ => (pi - ci).rem_euclid(26),
        } as usize;
        keys[k] = alpha[ki];
    }
    // Optional soft crib 'THE' at 60..62 -> keys[13..16]
    let mut score = 0.0;
    for k in 0..12 {
        score += bg_table[(keys[k] as usize) * 26 + (keys[k + 1] as usize)];
    }

    if include_the {
        for k in 0..3 {
            let (pos, pt_ch) = SOFT_THE[k];
            let ci = inv_a[ct[perm[pos]] as usize] as i32;
            let pi = inv_a[pt_ch as usize] as i32;
            let ki = match mode {
                0 => (ci - pi).rem_euclid(26),
                1 => (ci + pi).rem_euclid(26),
                _ => (pi - ci).rem_euclid(26),
            } as usize;
            keys[13 + k] = alpha[ki];
        }
        for k in 0..11 {
            let (pos, pt_ch) = CRIBS[13 + k];
            let ci = inv_a[ct[perm[pos]] as usize] as i32;
            let pi = inv_a[pt_ch as usize] as i32;
            let ki = match mode {
                0 => (ci - pi).rem_euclid(26),
                1 => (ci + pi).rem_euclid(26),
                _ => (pi - ci).rem_euclid(26),
            } as usize;
            keys[16 + k] = alpha[ki];
        }
        // Contiguous 14-char segment: THE + BERLINCLOCK (13 bigrams)
        for k in 13..26 {
            score += bg_table[(keys[k] as usize) * 26 + (keys[k + 1] as usize)];
        }
        (score / 25.0, keys)
    } else {
        for k in 0..11 {
            let (pos, pt_ch) = CRIBS[13 + k];
            let ci = inv_a[ct[perm[pos]] as usize] as i32;
            let pi = inv_a[pt_ch as usize] as i32;
            let ki = match mode {
                0 => (ci - pi).rem_euclid(26),
                1 => (ci + pi).rem_euclid(26),
                _ => (pi - ci).rem_euclid(26),
            } as usize;
            keys[13 + k] = alpha[ki];
        }
        for k in 13..23 {
            score += bg_table[(keys[k] as usize) * 26 + (keys[k + 1] as usize)];
        }
        (score / 22.0, keys)
    }
}

fn sa_unknown_alpha_rk(
    ct: [u8; N],
    bg_table: &[f64; 676],
    mode: u8,
    include_the: bool,
    with_col_w: Option<usize>,
    restarts: usize,
    steps_per_restart: usize,
    seed_base: u64,
    counter: &AtomicU64,
) -> (f64, String, String, Vec<usize>) {
    let mut best_sc = -999.0f64;
    let mut best_alpha = [0u8; 26];
    let mut best_keys = [0u8; 27];
    let mut best_col: Vec<usize> = Vec::new();
    let mut rng = Rng64::new(seed_base);

    let mut id_perm = [0usize; N];
    for i in 0..N {
        id_perm[i] = i;
    }

    for r in 0..restarts {
        let mut alpha = [0u8; 26];
        for i in 0..26 {
            alpha[i] = i as u8;
        }
        for i in (1..26).rev() {
            let j = rng.gen_usize(i + 1);
            alpha.swap(i, j);
        }
        let mut inv_a = invert_alpha(&alpha);

        let mut col_ord: Vec<usize> = match with_col_w {
            Some(w) => {
                let mut v: Vec<usize> = (0..w).collect();
                for i in (1..w).rev() {
                    let j = rng.gen_usize(i + 1);
                    v.swap(i, j);
                }
                v
            }
            None => Vec::new(),
        };
        let mut perm = id_perm;
        if let Some(_) = with_col_w {
            columnar_perm(N, &col_ord, &mut perm);
        }

        let (mut cur_sc, mut cur_keys) = eval_rk_q3(&ct, &perm, &inv_a, &alpha, mode, bg_table, include_the);
        let mut local_evals = 1u64;

        let t0 = 0.65f64;
        let t1 = 0.015f64;
        let ratio = (t1 / t0).powf(1.0 / (steps_per_restart as f64));
        let mut temp = t0;

        for step in 0..steps_per_restart {
            let do_col = with_col_w.is_some() && (step % 4 == 0);
            if do_col {
                let w = col_ord.len();
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a {
                    b += 1;
                }
                col_ord.swap(a, b);
                let mut new_perm = [0usize; N];
                columnar_perm(N, &col_ord, &mut new_perm);
                let (new_sc, new_keys) = eval_rk_q3(&ct, &new_perm, &inv_a, &alpha, mode, bg_table, include_the);
                local_evals += 1;
                let diff = new_sc - cur_sc;
                if diff >= 0.0 || rng.gen_f64() < (diff / temp).exp() {
                    cur_sc = new_sc;
                    cur_keys = new_keys;
                    perm = new_perm;
                } else {
                    col_ord.swap(a, b);
                }
            } else {
                let a = rng.gen_usize(26);
                let mut b = rng.gen_usize(25);
                if b >= a {
                    b += 1;
                }
                let ca = alpha[a] as usize;
                let cb = alpha[b] as usize;
                alpha.swap(a, b);
                inv_a[ca] = b as u8;
                inv_a[cb] = a as u8;
                let (new_sc, new_keys) = eval_rk_q3(&ct, &perm, &inv_a, &alpha, mode, bg_table, include_the);
                local_evals += 1;
                let diff = new_sc - cur_sc;
                if diff >= 0.0 || rng.gen_f64() < (diff / temp).exp() {
                    cur_sc = new_sc;
                    cur_keys = new_keys;
                } else {
                    alpha.swap(a, b);
                    inv_a[ca] = a as u8;
                    inv_a[cb] = b as u8;
                }
            }
            if cur_sc > best_sc {
                best_sc = cur_sc;
                best_alpha = alpha;
                best_keys = cur_keys;
                best_col = col_ord.clone();
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
        let _ = r;
    }

    let klen = if include_the { 27 } else { 24 };
    let key_str = if include_the {
        format!("{} | {}", nums_to_str(&best_keys[0..13]), nums_to_str(&best_keys[13..klen]))
    } else {
        format!("{} | {}", nums_to_str(&best_keys[0..13]), nums_to_str(&best_keys[13..24]))
    };
    (best_sc, nums_to_str(&best_alpha), key_str, best_col)
}

pub fn run_track1(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("TRACK 1: Book-Free Running Key Reverse-Inference (EN & DE + Soft 'THE')");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let de_bg = Arc::new(build_de_bigram_table());

    let k3_v = str_to_nums(K3_BENCH_97);
    let k2_v = str_to_nums(K2_BENCH_97);
    let de_v = str_to_nums(DE_BENCH_97);
    println!("Benchmarks (avg bigram LL):");
    println!("  English K3: {:.4} | English K2: {:.4} | German Weltzeituhr: {:.4}",
        bigram_avg(&k3_v, &en_bg), bigram_avg(&k2_v, &en_bg), bigram_avg(&de_v, &de_bg));

    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    // 1. Synthetic Positive Control: encrypt K2 plaintext with K3 running key under KRYPTOS alpha (Vig)
    let kry = kryptos_alpha();
    let inv_kry = invert_alpha(&kry);
    let mut syn_pt = k2_v.clone();
    for &(pos, ch) in &CRIBS {
        syn_pt[pos] = ch;
    }
    let mut syn_ct = [0u8; N];
    for i in 0..N {
        let pi = inv_kry[syn_pt[i] as usize] as usize;
        let ki = inv_kry[k3_v[i] as usize] as usize;
        syn_ct[i] = kry[(pi + ki) % 26];
    }
    let dummy_cnt = AtomicU64::new(0);
    let (syn_sc, _syn_a, syn_k, _) = sa_unknown_alpha_rk(syn_ct, &en_bg, 0, false, None, 24, 25_000, 7777, &dummy_cnt);
    println!("[Synthetic Control] Planted K3-RK under KRYPTOS alpha -> SA best EN bigram={:.4}, recovered={}", syn_sc, syn_k);

    // 2. Null Model Calibration: 16 shuffled K4 ciphertexts (standalone Q3, EN, mode 0)
    let mut null_scores = Vec::new();
    let null_cnt = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for tid in 0..num_threads {
        let bg = Arc::clone(&en_bg);
        let cnt = Arc::clone(&null_cnt);
        let mut shuf = k4_ct;
        let mut rng = Rng64::new(900_000 + tid as u64);
        for i in (1..N).rev() {
            let j = rng.gen_usize(i + 1);
            shuf.swap(i, j);
        }
        handles.push(thread::spawn(move || {
            let (sc, _, _, _) = sa_unknown_alpha_rk(shuf, &bg, 0, false, None, 12, 20_000, 10_000 + tid as u64, &cnt);
            sc
        }));
    }
    for h in handles {
        null_scores.push(h.join().unwrap());
    }
    let null_mean = null_scores.iter().sum::<f64>() / (null_scores.len() as f64);
    let null_std = (null_scores.iter().map(|&x| (x - null_mean).powi(2)).sum::<f64>() / (null_scores.len() as f64)).sqrt().max(1e-6);
    let null_max = null_scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    println!("[Null Calibration (16 shuffled K4)] mean={:.4}, std={:.4}, max={:.4}", null_mean, null_std, null_max);

    // 3. Full K4 Production Runs across (EN/DE) x (24-crib / 27-crib with 'THE') x (standalone / col w=6..10) x (Vig/Beau/VBeau)
    let total_evals = Arc::new(AtomicU64::new(0));
    let configs: Vec<(&str, bool, bool, Option<usize>)> = vec![
        ("EN_24_standalone", true, false, None),
        ("EN_27_withTHE_standalone", true, true, None),
        ("DE_24_standalone", false, false, None),
        ("EN_24_col_w7", true, false, Some(7)),
        ("EN_24_col_w8", true, false, Some(8)),
        ("EN_24_col_w9", true, false, Some(9)),
        ("EN_24_col_w10", true, false, Some(10)),
        ("DE_24_col_w8", false, false, Some(8)),
    ];

    for (label, is_en, inc_the, col_w) in configs {
        let mut best_all = (-999.0f64, String::new(), String::new(), Vec::new(), 0u8);
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = if is_en { Arc::clone(&en_bg) } else { Arc::clone(&de_bg) };
            let cnt = Arc::clone(&total_evals);
            let mode = (tid % 3) as u8;
            ths.push(thread::spawn(move || {
                let restarts = if col_w.is_some() { 16 } else { 20 };
                let steps = if col_w.is_some() { 30_000 } else { 25_000 };
                let (sc, al, ks, col) = sa_unknown_alpha_rk(
                    k4_ct, &bg, mode, inc_the, col_w, restarts, steps,
                    50_000 + (tid as u64) * 131 + (if is_en { 0 } else { 7777 }),
                    &cnt,
                );
                (sc, al, ks, col, mode)
            }));
        }
        for h in ths {
            let res = h.join().unwrap();
            if res.0 > best_all.0 {
                best_all = res;
            }
        }
        let z = (best_all.0 - null_mean) / null_std;
        println!(
            "  [{:<24}] best_bg={:.4} (z={:+.2}) mode={} col={:?} | key='{}'",
            label, best_all.0, z, best_all.4, best_all.3, best_all.2
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Track 1 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
