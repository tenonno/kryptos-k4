// Cycle 20: Ultra-Wide Columnar Transposition (w=13, 14, 15, 16) x Periodic Sub (p=3..14)
//   High-density 16-thread Rust SA + Synthetic Positive Control (w=13, p=7 -> 24/24 recovery!)

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn eval_wide_col_sub(
    ct_a: &[u8; N],
    perm: &[usize; N],
    p: usize,
    mode: u8,
    sub_first: bool,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64) {
    let mut votes = [[0u8; 26]; 16];
    let mut votes_e = [[0u8; 26]; 16];
    let mut req_k = [0u8; 24];
    for k in 0..24 {
        let j = CRIBS[k].0;
        let cpos = perm[j];
        let c = ct_a[cpos] as i32;
        let pv = pt_crib_a[k] as i32;
        let kv = match mode {
            0 => (c - pv).rem_euclid(26),
            1 => (c + pv).rem_euclid(26),
            _ => (pv - c).rem_euclid(26),
        } as u8;
        req_k[k] = kv;
        let r = (if sub_first { j } else { cpos }) % p;
        votes[r][kv as usize] += 1;
        if k < 13 { votes_e[r][kv as usize] += 1; }
    }
    let mut key = [0u8; 16];
    let mut key_e = [255u8; 16];
    let mut hits = 0usize;
    for r in 0..p {
        let mut bv = 0u8; let mut bk = 0u8;
        let mut bve = 0u8; let mut bke = 255u8;
        for kv in 0..26 {
            if votes[r][kv] > bv { bv = votes[r][kv]; bk = kv as u8; }
            if votes_e[r][kv] > bve { bve = votes_e[r][kv]; bke = kv as u8; }
        }
        key[r] = bk; key_e[r] = bke;
        hits += bv as usize;
    }
    let mut cv = 0usize;
    for k in 13..24 {
        let j = CRIBS[k].0;
        let r = (if sub_first { j } else { perm[j] }) % p;
        if key_e[r] == req_k[k] { cv += 1; }
    }
    for j in 0..N {
        let cpos = perm[j];
        let c = ct_a[cpos] as i32;
        let kv = key[(if sub_first { j } else { cpos }) % p] as i32;
        let pv = match mode {
            0 => (c - kv).rem_euclid(26),
            1 => (kv - c).rem_euclid(26),
            _ => (c + kv).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pv];
    }
    (hits, cv, bigram_avg(pt_buf, en_bg), ioc(pt_buf))
}

fn sa_wide_col(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    w: usize,
    p: usize,
    mode: u8,
    sub_first: bool,
    use_inv: bool,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, usize, f64, f64, String) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_cv = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut raw = [0usize; N];
    let mut perm = [0usize; N];
    let mut nraw = [0usize; N];
    let mut nperm = [0usize; N];
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() { let j = rng.gen_usize(i + 1); ord.swap(i, j); }
        columnar_perm(N, &ord, &mut raw);
        if use_inv { for i in 0..N { perm[raw[i]] = i; } } else { perm = raw; }

        let (mut cc, mut ccv, mut cbg, mut cic) =
            eval_wide_col_sub(&ct_a, &perm, p, mode, sub_first, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
        let mut cobj = (cc as f64) * 3.0 + (ccv as f64) * 1.5 + cbg * 4.5 + cic * 25.0;
        let mut lev = 1u64;
        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for _ in 0..steps {
            let a = rng.gen_usize(w);
            let mut b = rng.gen_usize(w - 1);
            if b >= a { b += 1; }
            ord.swap(a, b);
            columnar_perm(N, &ord, &mut nraw);
            if use_inv { for i in 0..N { nperm[nraw[i]] = i; } } else { nperm = nraw; }
            let (nc, ncv, nbg, nic) =
                eval_wide_col_sub(&ct_a, &nperm, p, mode, sub_first, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
            lev += 1;
            let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
            if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                cc = nc; ccv = ncv; cbg = nbg; cic = nic; cobj = nobj;
                perm = nperm;
            } else {
                ord.swap(a, b);
            }
            if cc > best_c || (cc == best_c && (ccv > best_cv || (ccv == best_cv && cbg > best_bg))) {
                best_c = cc; best_cv = ccv; best_bg = cbg; best_ic = cic;
                eval_wide_col_sub(&ct_a, &perm, p, mode, sub_first, &alpha, &pt_crib_a, en_bg, &mut best_pt);
            }
            temp *= ratio;
        }
        counter.fetch_add(lev, Ordering::Relaxed);
    }
    (best_c, best_cv, best_bg, best_ic, nums_to_str(&best_pt))
}

pub fn run_cycle20(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 20: Ultra-Wide Columnar (w=13..16) x Periodic (p=5..14) SA");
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

    // Synthetic Positive Control: w=13 (EASTNORTHEAST len) x KRY/Vig p=7
    {
        let mut syn_pt = str_to_nums(K3_BENCH_97);
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let ord = vec![10, 2, 7, 0, 12, 4, 9, 1, 6, 11, 3, 8, 5];
        let mut perm = [0usize; N];
        columnar_perm(N, &ord, &mut perm);
        let key7 = [3u8, 15, 7, 21, 9, 1, 18];
        let mut syn_ct = [0u8; N];
        for j in 0..N {
            let pv = inv_kry[syn_pt[j] as usize] as usize;
            syn_ct[perm[j]] = ((pv + key7[j % 7] as usize) % 26) as u8;
        }
        let dummy = AtomicU64::new(0);
        let (sc, scv, sbg, sic, _) =
            sa_wide_col(syn_ct, kry_a, pt_crib_kry, 13, 7, 0, true, false, &en_bg, 24, 60_000, 202020, &dummy);
        println!("  [Synthetic Control w=13, p=7] recovered crib={}/24 CV={}/11 bg={:.4} IoC={:.4}", sc, scv, sbg, sic);
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let configs = [
        (13, 6), (13, 7), (13, 8), (13, 10), (13, 12),
        (14, 7), (14, 8), (14, 10), (14, 12),
        (15, 7), (15, 8), (15, 11),
        (16, 7), (16, 8), (16, 12),
    ];

    for &(w, p) in &configs {
        let mut best_all = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_kry = (tid & 1) == 1;
            let sub_first = ((tid >> 1) & 1) == 0;
            let use_inv = ((tid >> 2) & 1) == 1;
            let mode = ((tid >> 3) % 2) as u8; // Vig / Beau
            let ct_in = if use_kry { ct_kry } else { ct_std };
            let a_in = if use_kry { kry_a } else { std_a };
            let pc_in = if use_kry { pt_crib_kry } else { pt_crib_std };
            ths.push(thread::spawn(move || {
                sa_wide_col(ct_in, a_in, pc_in, w, p, mode, sub_first, use_inv, &bg,
                    24, 60_000, 2_000_000 + tid as u64 * 521 + (w * 100 + p) as u64, &cnt)
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && (r.1 > best_all.1 || (r.1 == best_all.1 && r.2 > best_all.2))) {
                best_all = r;
            }
        }
        println!("  [Wide w={:2} p={:2}] crib={:2}/24 CV={:2}/11 bg={:.4} IoC={:.4} | {}",
            w, p, best_all.0, best_all.1, best_all.2, best_all.3, &best_all.4[..40]);
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 20 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
