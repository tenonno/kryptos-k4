// Cycle 14:
//   14A) Unknown 26-letter S-Box 2-Tap Nonlinear Feedback (C[i] = P[i] + S[C[i-d1]] +/- S[C[i-d2]] + k)
//        x Unknown Columnar Transposition (w=6..9) via 16-thread Rust SA (+ synthetic control)
//   14B) Unknown-Wiring 2-Rotor Paper Disk (unknown rotor1 + KRYPTOS rotor2, arbitrary notch 0..25)
//        x Unknown Columnar Transposition (w=6..8) via 16-thread Rust SA

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn decrypt_2tap_sbox(
    ct_re: &[u8; N],
    sbox: &[u8; 26],
    d1: usize,
    d2: usize,
    sub_second: bool,
    koff: i32,
    out: &mut [u8; N],
) {
    for i in 0..N {
        let ci = ct_re[i] as i32;
        let t1 = if i >= d1 { sbox[ct_re[i - d1] as usize] as i32 } else { 0 };
        let t2 = if i >= d2 { sbox[ct_re[i - d2] as usize] as i32 } else { 0 };
        let fb = if sub_second { t1 - t2 } else { t1 + t2 };
        out[i] = (ci - fb - koff).rem_euclid(26) as u8;
    }
}

#[inline]
fn score_pt(pt: &[u8; N], en_bg: &[f64; 676]) -> (usize, f64, f64, f64) {
    let mut hits = 0usize;
    for &(pos, ch) in &CRIBS {
        if pt[pos] == ch { hits += 1; }
    }
    let bg = bigram_avg(pt, en_bg);
    let ic = ioc(pt);
    let obj = (hits as f64) * 3.5 + bg * 4.5 + ic * 25.0;
    (hits, bg, ic, obj)
}

fn sa_2tap_sbox_trans(
    ct: [u8; N],
    d1: usize,
    d2: usize,
    sub_second: bool,
    w: usize,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut perm = [0usize; N];
    let mut nperm = [0usize; N];
    let mut ct_re = [0u8; N];
    let mut nct_re = [0u8; N];
    let mut pt_buf = [0u8; N];

    for r in 0..restarts {
        let mut sbox: [u8; 26] = if r % 3 == 0 {
            kryptos_alpha()
        } else {
            let mut a: [u8; 26] = core::array::from_fn(|i| i as u8);
            for i in (1..26).rev() { let j = rng.gen_usize(i + 1); a.swap(i, j); }
            a
        };
        let mut koff = rng.gen_usize(26) as i32;
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() { let j = rng.gen_usize(i + 1); col_ord.swap(i, j); }
        columnar_perm(N, &col_ord, &mut perm);
        for i in 0..N { ct_re[i] = ct[perm[i]]; }
        decrypt_2tap_sbox(&ct_re, &sbox, d1, d2, sub_second, koff, &mut pt_buf);
        let (mut cc, mut cbg, mut cic, mut cobj) = score_pt(&pt_buf, en_bg);
        let mut lev = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let mv = st % 10;
            if mv == 0 {
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                for i in 0..N { nct_re[i] = ct[nperm[i]]; }
                decrypt_2tap_sbox(&nct_re, &sbox, d1, d2, sub_second, koff, &mut pt_buf);
                lev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                    perm = nperm; ct_re = nct_re;
                } else {
                    col_ord.swap(a, b);
                }
            } else if mv == 1 {
                let old_k = koff;
                koff = rng.gen_usize(26) as i32;
                decrypt_2tap_sbox(&ct_re, &sbox, d1, d2, sub_second, koff, &mut pt_buf);
                lev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    koff = old_k;
                }
            } else {
                let a = rng.gen_usize(26);
                let mut b = rng.gen_usize(25);
                if b >= a { b += 1; }
                sbox.swap(a, b);
                decrypt_2tap_sbox(&ct_re, &sbox, d1, d2, sub_second, koff, &mut pt_buf);
                lev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    sbox.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                decrypt_2tap_sbox(&ct_re, &sbox, d1, d2, sub_second, koff, &mut best_pt);
            }
            temp *= ratio;
        }
        counter.fetch_add(lev, Ordering::Relaxed);
    }
    (best_c, best_bg, best_ic, nums_to_str(&best_pt))
}

#[inline]
fn decrypt_2rotor_notch(
    ct_re: &[u8; N],
    inv_r1: &[u8; 26],
    inv_r2: &[u8; 26],
    p1_0: usize,
    p2_0: usize,
    notch: usize,
    out: &mut [u8; N],
) {
    let mut s1 = p1_0;
    let mut s2 = p2_0;
    for i in 0..N {
        let c = ct_re[i] as usize;
        let x2 = (inv_r2[(c + s2) % 26] as usize + 26 - s2) % 26;
        let x1 = (inv_r1[(x2 + s1) % 26] as usize + 26 - s1) % 26;
        out[i] = x1 as u8;
        if s1 == notch {
            s2 = (s2 + 1) % 26;
        }
        s1 = (s1 + 1) % 26;
    }
}

fn sa_2rotor_trans(
    ct: [u8; N],
    w: usize,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String) {
    let mut rng = Rng64::new(seed);
    let kry = kryptos_alpha();
    let inv_r2 = invert_alpha(&kry);
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut perm = [0usize; N];
    let mut nperm = [0usize; N];
    let mut ct_re = [0u8; N];
    let mut nct_re = [0u8; N];
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut r1: [u8; 26] = core::array::from_fn(|i| i as u8);
        for i in (1..26).rev() { let j = rng.gen_usize(i + 1); r1.swap(i, j); }
        let mut inv_r1 = invert_alpha(&r1);
        let mut p1_0 = rng.gen_usize(26);
        let mut p2_0 = rng.gen_usize(26);
        let mut notch = rng.gen_usize(26);
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() { let j = rng.gen_usize(i + 1); col_ord.swap(i, j); }
        columnar_perm(N, &col_ord, &mut perm);
        for i in 0..N { ct_re[i] = ct[perm[i]]; }
        decrypt_2rotor_notch(&ct_re, &inv_r1, &inv_r2, p1_0, p2_0, notch, &mut pt_buf);
        let (mut cc, mut cbg, mut cic, mut cobj) = score_pt(&pt_buf, en_bg);
        let mut lev = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let mv = st % 12;
            if mv == 0 {
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                for i in 0..N { nct_re[i] = ct[nperm[i]]; }
                decrypt_2rotor_notch(&nct_re, &inv_r1, &inv_r2, p1_0, p2_0, notch, &mut pt_buf);
                lev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                    perm = nperm; ct_re = nct_re;
                } else {
                    col_ord.swap(a, b);
                }
            } else if mv == 1 {
                let (op1, op2, on) = (p1_0, p2_0, notch);
                match rng.gen_usize(3) {
                    0 => p1_0 = rng.gen_usize(26),
                    1 => p2_0 = rng.gen_usize(26),
                    _ => notch = rng.gen_usize(26),
                }
                decrypt_2rotor_notch(&ct_re, &inv_r1, &inv_r2, p1_0, p2_0, notch, &mut pt_buf);
                lev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    p1_0 = op1; p2_0 = op2; notch = on;
                }
            } else {
                let a = rng.gen_usize(26);
                let mut b = rng.gen_usize(25);
                if b >= a { b += 1; }
                inv_r1.swap(a, b);
                decrypt_2rotor_notch(&ct_re, &inv_r1, &inv_r2, p1_0, p2_0, notch, &mut pt_buf);
                lev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    inv_r1.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                decrypt_2rotor_notch(&ct_re, &inv_r1, &inv_r2, p1_0, p2_0, notch, &mut best_pt);
            }
            temp *= ratio;
        }
        counter.fetch_add(lev, Ordering::Relaxed);
    }
    (best_c, best_bg, best_ic, nums_to_str(&best_pt))
}

pub fn run_cycle14(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 14: 2-Tap Nonlinear S-Box Feedback & Unknown 2-Rotor x Trans SA");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let total_evals = Arc::new(AtomicU64::new(0));

    // --- 14A: 2-Tap S-Box Feedback x Columnar Trans ---
    println!("--- 14A: 2-Tap Nonlinear S-Box Feedback x Columnar SA ---");
    for &(d1, d2, sub2, w) in &[
        (1, 2, false, 7), (1, 2, true, 7), (1, 3, false, 8),
        (1, 7, false, 7), (1, 7, true, 8), (2, 5, false, 8), (3, 7, false, 8),
    ] {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            ths.push(thread::spawn(move || {
                sa_2tap_sbox_trans(
                    k4_ct, d1, d2, sub2, w, &bg,
                    24, 70_000,
                    1_400_000 + tid as u64 * 431 + (d1 * 100 + d2 * 10 + w) as u64,
                    &cnt,
                )
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) { best_all = r; }
        }
        println!("  [14A 2Tap ({},{}) op={} w={}] crib={:2}/24 bg={:.4} IoC={:.4} | {}",
            d1, d2, if sub2 { "-" } else { "+" }, w, best_all.0, best_all.1, best_all.2, &best_all.3[..42]);
    }

    // --- 14B: Unknown-Wiring 2-Rotor + Notch x Columnar Trans ---
    println!("--- 14B: Unknown-Wiring 2-Rotor + Notch x Columnar SA ---");
    for w in [6usize, 7, 8, 9] {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            ths.push(thread::spawn(move || {
                sa_2rotor_trans(k4_ct, w, &bg, 24, 80_000, 1_450_000 + tid as u64 * 463 + w as u64, &cnt)
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) { best_all = r; }
        }
        println!("  [14B 2-Rotor+Notch w={}] crib={:2}/24 bg={:.4} IoC={:.4} | {}",
            w, best_all.0, best_all.1, best_all.2, &best_all.3[..42]);
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 14 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
