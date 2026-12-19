// Cycle 4: Self-Contained Unknown 26-letter Quagmire III CT-Autokey (L=1..10, fwd & rev)
//          x Unknown Columnar Transposition (w=6..10) via 16-thread Rust SA
//          + Synthetic Positive Control.

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn decrypt_quag3_ct_autokey(
    ct_re: &[u8; N],
    alpha: &[u8; 26],
    inv_a: &[u8; 26],
    lag: usize,
    reverse_dir: bool,
    mode: u8,
    key_off: i32,
    out: &mut [u8; N],
) {
    for i in 0..N {
        let ci = inv_a[ct_re[i] as usize] as i32;
        let ki = if !reverse_dir {
            if i >= lag { inv_a[ct_re[i - lag] as usize] as i32 } else { 0 }
        } else {
            if i + lag < N { inv_a[ct_re[i + lag] as usize] as i32 } else { 0 }
        };
        let eff_k = (ki + key_off).rem_euclid(26);
        let pi = match mode {
            0 => (ci - eff_k).rem_euclid(26),
            1 => (eff_k - ci).rem_euclid(26),
            _ => (ci + eff_k).rem_euclid(26),
        } as usize;
        out[i] = alpha[pi];
    }
}

#[inline]
fn score_pt(pt: &[u8; N], en_bg: &[f64; 676]) -> (usize, f64, f64, f64) {
    let mut hits = 0usize;
    for &(pos, ch) in &CRIBS {
        if pt[pos] == ch {
            hits += 1;
        }
    }
    let bg = bigram_avg(pt, en_bg);
    let ic = ioc(pt);
    let obj = (hits as f64) * 3.5 + bg * 4.5 + ic * 25.0;
    (hits, bg, ic, obj)
}

fn sa_quag_autokey_trans(
    ct: [u8; N],
    lag: usize,
    reverse_dir: bool,
    mode: u8,
    col_w: usize,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String, Vec<usize>, i32) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut best_col = vec![0usize; col_w];
    let mut best_koff = 0i32;

    let mut perm = [0usize; N];
    let mut nperm = [0usize; N];
    let mut ct_re = [0u8; N];
    let mut nct_re = [0u8; N];
    let mut pt_buf = [0u8; N];

    for r in 0..restarts {
        let mut alpha: [u8; 26] = if r % 3 == 0 {
            kryptos_alpha()
        } else {
            let mut a: [u8; 26] = core::array::from_fn(|i| i as u8);
            for i in (1..26).rev() {
                let j = rng.gen_usize(i + 1);
                a.swap(i, j);
            }
            a
        };
        let mut inv_a = invert_alpha(&alpha);
        let mut koff = rng.gen_usize(26) as i32;
        let mut col_ord: Vec<usize> = (0..col_w).collect();
        for i in (1..col_w).rev() {
            let j = rng.gen_usize(i + 1);
            col_ord.swap(i, j);
        }
        columnar_perm(N, &col_ord, &mut perm);
        for i in 0..N { ct_re[i] = ct[perm[i]]; }
        decrypt_quag3_ct_autokey(&ct_re, &alpha, &inv_a, lag, reverse_dir, mode, koff, &mut pt_buf);
        let (mut cc, mut cbg, mut cic, mut cobj) = score_pt(&pt_buf, en_bg);
        let mut local_evals = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let mv = st % 10;
            if mv == 0 {
                let a = rng.gen_usize(col_w);
                let mut b = rng.gen_usize(col_w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                for i in 0..N { nct_re[i] = ct[nperm[i]]; }
                decrypt_quag3_ct_autokey(&nct_re, &alpha, &inv_a, lag, reverse_dir, mode, koff, &mut pt_buf);
                local_evals += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                    perm = nperm;
                    ct_re = nct_re;
                } else {
                    col_ord.swap(a, b);
                }
            } else if mv == 1 {
                let old_k = koff;
                koff = rng.gen_usize(26) as i32;
                decrypt_quag3_ct_autokey(&ct_re, &alpha, &inv_a, lag, reverse_dir, mode, koff, &mut pt_buf);
                local_evals += 1;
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
                let ca = alpha[a] as usize;
                let cb = alpha[b] as usize;
                alpha.swap(a, b);
                inv_a[ca] = b as u8;
                inv_a[cb] = a as u8;
                decrypt_quag3_ct_autokey(&ct_re, &alpha, &inv_a, lag, reverse_dir, mode, koff, &mut pt_buf);
                local_evals += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    alpha.swap(a, b);
                    inv_a[ca] = a as u8;
                    inv_a[cb] = b as u8;
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                decrypt_quag3_ct_autokey(&ct_re, &alpha, &inv_a, lag, reverse_dir, mode, koff, &mut best_pt);
                best_col = col_ord.clone();
                best_koff = koff;
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
    }
    (best_c, best_bg, best_ic, nums_to_str(&best_pt), best_col, best_koff)
}

pub fn run_cycle4(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 4: Unknown Quagmire III CT-Autokey (fwd & rev) x Trans SA");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    // Synthetic Positive Control: KRYPTOS CT-Autokey L=5, koff=3 -> col w=7
    {
        let mut syn_pt = [0u8; N];
        syn_pt.copy_from_slice(&str_to_nums(K3_BENCH_97));
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let kry = kryptos_alpha();
        let inv_kry = invert_alpha(&kry);
        let mut mid = [0u8; N];
        for i in 0..N {
            let pi = inv_kry[syn_pt[i] as usize] as i32;
            let ki = if i >= 5 { inv_kry[mid[i - 5] as usize] as i32 } else { 0 };
            mid[i] = kry[((pi + ki + 3) % 26) as usize];
        }
        let col = vec![3, 0, 5, 1, 6, 2, 4];
        let mut perm = [0usize; N];
        columnar_perm(N, &col, &mut perm);
        let mut syn_ct = [0u8; N];
        for i in 0..N { syn_ct[perm[i]] = mid[i]; }
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _, scol, skoff) =
            sa_quag_autokey_trans(syn_ct, 5, false, 0, 7, &en_bg, 24, 50_000, 44444, &dummy);
        println!("  [Synthetic Control Q3 CT-Autokey L=5,w=7] recovered crib={}/24 bg={:.4} IoC={:.4} col={:?} koff={}",
            sc, sbg, sic, scol, skoff);
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let configs = [
        (3, false, 7), (4, false, 7), (5, false, 7), (6, false, 8), (7, false, 8), (8, false, 9),
        (3, true, 7),  (5, true, 7),  (6, true, 8),  (7, true, 8),
    ];

    for &(lag, rev, col_w) in &configs {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), Vec::new(), 0i32);
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let mode = (tid % 3) as u8;
            ths.push(thread::spawn(move || {
                sa_quag_autokey_trans(
                    k4_ct, lag, rev, mode, col_w, &bg,
                    16, 55_000,
                    400_000 + tid as u64 * 269 + (lag * 100 + col_w * 10 + if rev { 1 } else { 0 }) as u64,
                    &cnt,
                )
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) {
                best_all = r;
            }
        }
        println!(
            "  [Q3-CTAuto L={} rev={} w={}] crib={:2}/24 bg={:.4} IoC={:.4} | {}",
            lag, if rev { "Y" } else { "N" }, col_w, best_all.0, best_all.1, best_all.2, &best_all.3[..48]
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 4 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
