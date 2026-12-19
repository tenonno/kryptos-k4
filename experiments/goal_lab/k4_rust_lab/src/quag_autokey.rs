//! Mode 3: 16-Thread Parallel SA for Arbitrary 26-Letter Alphabet Quagmire III & IV
//! Autokey (CT-Autokey and PT-Autokey, L = 1..10, Vig/Beau/Var).
//!
//! Because CT-Autokey uses CT[i-L] (known for all 24 crib positions since 21 >= 10),
//! every candidate 26-letter alphabet (or pair of alphabets for Quag IV) gives
//! 24 exact primer-free equations AND full 97-char plaintext reconstruction with
//! English bigram + IoC scoring!

use crate::common::{compute_bigram_score, compute_ioc, K4Data, Rng, CRIB_POS, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Evaluate Quagmire III/IV CT-Autokey (24 equations, primer-free) + optional full decrypt.
/// `pos_pt[ch]` = index (0..25) of plaintext letter `ch` in PT alphabet.
/// `pos_ct[ch]` = index (0..25) of ciphertext letter `ch` in CT alphabet.
/// Enc: pos_ct[C_i] = (pos_pt[P_i] + pos_ct[C_{i-L}] + shift) mod 26 (Vig)
#[inline(always)]
fn score_quag_ct_autokey(
    data: &K4Data,
    pos_pt: &[u8; 26],
    pos_ct: &[u8; 26],
    lag: usize,
    mode: u8,
) -> (u8, u8) {
    let mut shift_counts = [0u8; 26];
    let mut best_c = 0u8;
    let mut best_sh = 0u8;
    for i in 0..24 {
        let p_pos = CRIB_POS[i];
        let c_cur = pos_ct[data.ct_std[p_pos] as usize];
        let c_prev = pos_ct[data.ct_std[p_pos - lag] as usize];
        let p_cur = pos_pt[data.pt_std[i] as usize];
        let sh = match mode {
            0 => (c_cur + 52 - p_cur - c_prev) % 26, // Vig: C = P + C_{i-L} + sh
            1 => (c_cur + p_cur + 26 - c_prev) % 26, // Beau: C = C_{i-L} - P + sh
            _ => (p_cur + 52 - c_cur - c_prev) % 26, // Var: C = P - C_{i-L} - sh
        };
        let s = sh as usize;
        shift_counts[s] += 1;
        if shift_counts[s] > best_c {
            best_c = shift_counts[s];
            best_sh = sh;
        }
    }
    (best_c, best_sh)
}

/// Evaluate Quagmire III/IV PT-Autokey (24 - 2*L equations inside ENE and BC, primer-free).
#[inline(always)]
fn score_quag_pt_autokey(
    data: &K4Data,
    pos_pt: &[u8; 26],
    pos_ct: &[u8; 26],
    lag: usize,
    mode: u8,
) -> (u8, u8, u8) {
    let mut shift_counts = [0u8; 26];
    let mut best_c = 0u8;
    let mut best_sh = 0u8;
    let mut total = 0u8;

    // ENE: j = lag..13
    for j in lag..13 {
        total += 1;
        let c_cur = pos_ct[data.ct_std[CRIB_POS[j]] as usize];
        let p_cur = pos_pt[data.pt_std[j] as usize];
        let p_prev = pos_pt[data.pt_std[j - lag] as usize];
        let sh = match mode {
            0 => (c_cur + 52 - p_cur - p_prev) % 26,
            1 => (c_cur + p_cur + 26 - p_prev) % 26,
            _ => (p_cur + 52 - c_cur - p_prev) % 26,
        };
        let s = sh as usize;
        shift_counts[s] += 1;
        if shift_counts[s] > best_c {
            best_c = shift_counts[s];
            best_sh = sh;
        }
    }
    // BC: j = 13+lag..24
    for j in (13 + lag)..24 {
        total += 1;
        let c_cur = pos_ct[data.ct_std[CRIB_POS[j]] as usize];
        let p_cur = pos_pt[data.pt_std[j] as usize];
        let p_prev = pos_pt[data.pt_std[j - lag] as usize];
        let sh = match mode {
            0 => (c_cur + 52 - p_cur - p_prev) % 26,
            1 => (c_cur + p_cur + 26 - p_prev) % 26,
            _ => (p_cur + 52 - c_cur - p_prev) % 26,
        };
        let s = sh as usize;
        shift_counts[s] += 1;
        if shift_counts[s] > best_c {
            best_c = shift_counts[s];
            best_sh = sh;
        }
    }
    (best_c, total, best_sh)
}

fn decrypt_ct_autokey_full(
    data: &K4Data,
    alpha_pt: &[u8; 26],
    pos_ct: &[u8; 26],
    lag: usize,
    mode: u8,
    shift: u8,
) -> (String, f64, f32) {
    let mut pt_std = [0u8; N];
    let mut s = String::with_capacity(N);
    for i in 0..N {
        let c_cur = pos_ct[data.ct_std[i] as usize];
        let c_prev = if i >= lag {
            pos_ct[data.ct_std[i - lag] as usize]
        } else {
            0
        };
        let p_idx = match mode {
            0 => (c_cur + 52 - c_prev - shift) % 26,
            1 => (c_prev + shift + 26 - c_cur) % 26,
            _ => (c_cur + c_prev + shift) % 26,
        };
        let ch = alpha_pt[p_idx as usize];
        pt_std[i] = ch;
        s.push((b'A' + ch) as char);
    }
    let ioc = compute_ioc(&pt_std);
    let bg = compute_bigram_score(&pt_std, &data.bigram);
    (s, ioc, bg)
}

#[derive(Clone)]
struct BestHit {
    score: u8,
    total: u8,
    ioc: f64,
    bg: f32,
    desc: String,
    pt: String,
}

pub fn run_quag_autokey_sa(threads: usize, steps_per_restart: usize, restarts_per_thread: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let total_evals = Arc::new(AtomicU64::new(0));
    let global_best_ct = Arc::new(Mutex::new(BestHit {
        score: 0,
        total: 24,
        ioc: 0.0,
        bg: -99.0,
        desc: String::new(),
        pt: String::new(),
    }));
    let global_best_pt = Arc::new(Mutex::new(BestHit {
        score: 0,
        total: 22,
        ioc: 0.0,
        bg: -99.0,
        desc: String::new(),
        pt: String::new(),
    }));

    println!("========================================================================");
    println!("[Mode 3: Arbitrary 26-Letter Quagmire III & IV Autokey (CT & PT) Parallel SA]");
    println!(
        "  Threads={} | Restarts/thread={} | Steps/restart={}",
        threads, restarts_per_thread, steps_per_restart
    );

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let total_evals = Arc::clone(&total_evals);
            let global_best_ct = Arc::clone(&global_best_ct);
            let global_best_pt = Arc::clone(&global_best_pt);

            s.spawn(move || {
                let mut rng = Rng::new(0xA070_4E11_0000_0003u64 ^ ((tid as u64) << 32));
                let mut local_evals = 0u64;

                for restart in 0..restarts_per_thread {
                    let is_quag4 = (restart & 1) == 1;
                    let is_pt_ak = ((restart >> 1) & 1) == 1;
                    let lag = 1 + ((restart + tid) % 8); // L = 1..8
                    let mode = ((restart >> 2) % 3) as u8;

                    let mut alpha_pt = [0u8; 26];
                    let mut alpha_ct = [0u8; 26];
                    for i in 0..26 {
                        alpha_pt[i] = i as u8;
                        alpha_ct[i] = i as u8;
                    }
                    rng.shuffle(&mut alpha_pt);
                    if is_quag4 {
                        rng.shuffle(&mut alpha_ct);
                    } else {
                        alpha_ct = alpha_pt;
                    }

                    let mut pos_pt = [0u8; 26];
                    let mut pos_ct = [0u8; 26];
                    for i in 0..26 {
                        pos_pt[alpha_pt[i] as usize] = i as u8;
                        pos_ct[alpha_ct[i] as usize] = i as u8;
                    }

                    let (mut cur_sc, total_eq, mut cur_sh) = if is_pt_ak {
                        score_quag_pt_autokey(&data, &pos_pt, &pos_ct, lag, mode)
                    } else {
                        let (sc, sh) = score_quag_ct_autokey(&data, &pos_pt, &pos_ct, lag, mode);
                        (sc, 24u8, sh)
                    };
                    local_evals += 1;

                    let mut cur_e = cur_sc as f64;
                    if !is_pt_ak && cur_sc >= 16 {
                        let (_, _, bg) = decrypt_ct_autokey_full(&data, &alpha_pt, &pos_ct, lag, mode, cur_sh);
                        cur_e += (bg as f64 + 8.0) * 0.6;
                    }

                    for step in 0..steps_per_restart {
                        let temp = 1.2 * (0.03f64 / 1.2).powf((step as f64) / (steps_per_restart as f64));
                        let swap_ct_only = is_quag4 && rng.gen_range(2) == 1;
                        let a = rng.gen_range(26);
                        let mut b = rng.gen_range(26);
                        while b == a {
                            b = rng.gen_range(26);
                        }

                        if swap_ct_only {
                            alpha_ct.swap(a, b);
                            pos_ct[alpha_ct[a] as usize] = a as u8;
                            pos_ct[alpha_ct[b] as usize] = b as u8;
                        } else if is_quag4 {
                            alpha_pt.swap(a, b);
                            pos_pt[alpha_pt[a] as usize] = a as u8;
                            pos_pt[alpha_pt[b] as usize] = b as u8;
                        } else {
                            alpha_pt.swap(a, b);
                            alpha_ct.swap(a, b);
                            pos_pt[alpha_pt[a] as usize] = a as u8;
                            pos_pt[alpha_pt[b] as usize] = b as u8;
                            pos_ct[alpha_ct[a] as usize] = a as u8;
                            pos_ct[alpha_ct[b] as usize] = b as u8;
                        }

                        let (sc, _, sh) = if is_pt_ak {
                            score_quag_pt_autokey(&data, &pos_pt, &pos_ct, lag, mode)
                        } else {
                            let (sc, sh) = score_quag_ct_autokey(&data, &pos_pt, &pos_ct, lag, mode);
                            (sc, 24u8, sh)
                        };
                        local_evals += 1;

                        let mut e = sc as f64;
                        let mut bg_val = -99.0f32;
                        let mut ioc_val = 0.0f64;
                        let mut pt_str = String::new();
                        if !is_pt_ak && sc >= 18 {
                            let (p, ioc, bg) = decrypt_ct_autokey_full(&data, &alpha_pt, &pos_ct, lag, mode, sh);
                            pt_str = p;
                            ioc_val = ioc;
                            bg_val = bg;
                            e += (bg as f64 + 8.0) * 0.6;
                        }

                        let delta = e - cur_e;
                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_sc = sc;
                            cur_sh = sh;
                            cur_e = e;

                            if !is_pt_ak && sc >= 22 {
                                let mut gb = global_best_ct.lock().unwrap();
                                if sc > gb.score || (sc == gb.score && bg_val > gb.bg) {
                                    *gb = BestHit {
                                        score: sc,
                                        total: 24,
                                        ioc: ioc_val,
                                        bg: bg_val,
                                        desc: format!(
                                            "{} CT-AK L={} mode={} sh={}",
                                            if is_quag4 { "Quag4" } else { "Quag3" },
                                            lag,
                                            ["vig", "beau", "var"][mode as usize],
                                            sh
                                        ),
                                        pt: pt_str,
                                    };
                                }
                            } else if is_pt_ak && sc == total_eq && total_eq >= 16 {
                                let mut gb = global_best_pt.lock().unwrap();
                                if total_eq > gb.score || (total_eq == gb.score && !is_quag4) {
                                    *gb = BestHit {
                                        score: sc,
                                        total: total_eq,
                                        ioc: 0.0,
                                        bg: 0.0,
                                        desc: format!(
                                            "{} PT-AK L={} mode={} sh={} ({}/{})",
                                            if is_quag4 { "Quag4" } else { "Quag3" },
                                            lag,
                                            ["vig", "beau", "var"][mode as usize],
                                            sh,
                                            sc,
                                            total_eq
                                        ),
                                        pt: String::new(),
                                    };
                                }
                            }
                        } else {
                            // Revert
                            if swap_ct_only {
                                alpha_ct.swap(a, b);
                                pos_ct[alpha_ct[a] as usize] = a as u8;
                                pos_ct[alpha_ct[b] as usize] = b as u8;
                            } else if is_quag4 {
                                alpha_pt.swap(a, b);
                                pos_pt[alpha_pt[a] as usize] = a as u8;
                                pos_pt[alpha_pt[b] as usize] = b as u8;
                            } else {
                                alpha_pt.swap(a, b);
                                alpha_ct.swap(a, b);
                                pos_pt[alpha_pt[a] as usize] = a as u8;
                                pos_pt[alpha_pt[b] as usize] = b as u8;
                                pos_ct[alpha_ct[a] as usize] = a as u8;
                                pos_ct[alpha_ct[b] as usize] = b as u8;
                            }
                        }
                    }

                    if !is_pt_ak {
                        let mut gb = global_best_ct.lock().unwrap();
                        if cur_sc > gb.score {
                            let (p, ioc, bg) = decrypt_ct_autokey_full(&data, &alpha_pt, &pos_ct, lag, mode, cur_sh);
                            *gb = BestHit {
                                score: cur_sc,
                                total: 24,
                                ioc,
                                bg,
                                desc: format!(
                                    "{} CT-AK L={} mode={} sh={}",
                                    if is_quag4 { "Quag4" } else { "Quag3" },
                                    lag,
                                    ["vig", "beau", "var"][mode as usize],
                                    cur_sh
                                ),
                                pt: p,
                            };
                        }
                    }
                }
                total_evals.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    let evals = total_evals.load(Ordering::Relaxed);
    let secs = t0.elapsed().as_secs_f64();
    let gb_ct = global_best_ct.lock().unwrap();
    let gb_pt = global_best_pt.lock().unwrap();
    println!(
        "  Done in {:.2}s | Total evals: {} ({:.0}/s)",
        secs,
        evals,
        (evals as f64) / secs.max(1e-6)
    );
    println!(
        "  Best CT-Autokey: {}/{} (IoC={:.4}, BG={:.3}) | {}",
        gb_ct.score, gb_ct.total, gb_ct.ioc, gb_ct.bg, gb_ct.desc
    );
    if !gb_ct.pt.is_empty() {
        println!("    Preview: {}", gb_ct.pt);
    }
    println!(
        "  Best PT-Autokey: {}/{} | {}",
        gb_pt.score, gb_pt.total, gb_pt.desc
    );
}
