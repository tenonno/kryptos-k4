// Track 4 (Audit & Gap Closure):
//   4A) Dedicated German Null Calibration for Track 1 (verify DE_24 -4.03 is overfitting noise)
//   4B) Post-Encryption Ciphertext Null Insertion (1..4 nulls inserted AFTER Sub+Trans,
//       so plaintext crib positions 21..33 & 63..73 stay fixed while ANY 1..4 positions
//       of the 97-char CT can be removed before inverting Trans+Sub!)

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn eval_post_ct_nulls(
    ct_a: &[u8; N],
    null_mask: &[bool; N],
    col_order: &[usize],
    p: usize,
    mode: u8,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
    order_sub_first: bool,
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64, usize) {
    let mut kept = [0u8; N];
    let mut m_len = 0usize;
    for i in 0..N {
        if !null_mask[i] {
            kept[m_len] = ct_a[i];
            m_len += 1;
        }
    }
    let mut perm = [0usize; N];
    columnar_perm(m_len, col_order, &mut perm[..m_len]);

    let mut votes = [[0u8; 26]; 12];
    for k in 0..24 {
        let j = CRIBS[k].0; // fixed plaintext crib positions!
        let cpos = perm[j];
        let c = kept[cpos] as i32;
        let pv = pt_crib_a[k] as i32;
        let kv = match mode {
            0 => (c - pv).rem_euclid(26),
            1 => (c + pv).rem_euclid(26),
            _ => (pv - c).rem_euclid(26),
        } as usize;
        let k_idx = if order_sub_first { j % p } else { cpos % p };
        votes[k_idx][kv] += 1;
    }

    let mut key = [0u8; 12];
    let mut crib_hits = 0usize;
    for r in 0..p {
        let mut bv = 0u8;
        let mut bk = 0u8;
        for kv in 0..26 {
            if votes[r][kv] > bv {
                bv = votes[r][kv];
                bk = kv as u8;
            }
        }
        key[r] = bk;
        crib_hits += bv as usize;
    }

    for j in 0..m_len {
        let cpos = perm[j];
        let c = kept[cpos] as i32;
        let kv = key[if order_sub_first { j % p } else { cpos % p }] as i32;
        let pv = match mode {
            0 => (c - kv).rem_euclid(26),
            1 => (kv - c).rem_euclid(26),
            _ => (c + kv).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pv];
    }

    let mut soft_hits = 0usize;
    for &(pos, ch) in &SOFT_THE {
        if pt_buf[pos] == ch {
            soft_hits += 1;
        }
    }
    let bg = bigram_avg(&pt_buf[..m_len], en_bg);
    let ic = ioc(&pt_buf[..m_len]);
    (crib_hits, soft_hits, bg, ic, m_len)
}

fn sa_post_ct_nulls(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    k_nulls: usize,
    w: usize,
    p: usize,
    mode: u8,
    order_sub_first: bool,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String, Vec<usize>, Vec<usize>) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = String::new();
    let mut best_nulls: Vec<usize> = Vec::new();
    let mut best_col: Vec<usize> = Vec::new();
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut null_mask = [false; N];
        let mut null_pos = Vec::with_capacity(k_nulls);
        while null_pos.len() < k_nulls {
            let cand = rng.gen_usize(N);
            if !null_mask[cand] {
                null_mask[cand] = true;
                null_pos.push(cand);
            }
        }
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() {
            let j = rng.gen_usize(i + 1);
            col_ord.swap(i, j);
        }

        let (mut cc, mut cs, mut cbg, mut cic, mut cm) = eval_post_ct_nulls(
            &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
        );
        let mut cobj = (cc as f64) * 3.0 + (cs as f64) * 0.4 + cbg * 4.0;
        let mut local_evals = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.04f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            if (st % 3) == 0 {
                let ni = rng.gen_usize(k_nulls);
                let old_p = null_pos[ni];
                let mut new_p = rng.gen_usize(N);
                while null_mask[new_p] {
                    new_p = rng.gen_usize(N);
                }
                null_mask[old_p] = false;
                null_mask[new_p] = true;
                null_pos[ni] = new_p;
                let (nc, ns, nbg, nic, nm) = eval_post_ct_nulls(
                    &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
                );
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cs = ns; cbg = nbg; cic = nic; cm = nm; cobj = nobj;
                } else {
                    null_mask[new_p] = false;
                    null_mask[old_p] = true;
                    null_pos[ni] = old_p;
                }
            } else {
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                let (nc, ns, nbg, nic, nm) = eval_post_ct_nulls(
                    &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
                );
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cs = ns; cbg = nbg; cic = nic; cm = nm; cobj = nobj;
                } else {
                    col_ord.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                eval_post_ct_nulls(
                    &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
                );
                best_pt = nums_to_str(&pt_buf[..cm]);
                best_nulls = null_pos.clone();
                best_nulls.sort();
                best_col = col_ord.clone();
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
        let _ = (cs, cic, cm);
    }
    (best_c, best_bg, best_ic, best_pt, best_nulls, best_col)
}

pub fn run_track4(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("TRACK 4 (AUDIT): German Null Calibration & Post-CT Null Insertion");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let de_bg = Arc::new(build_de_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    // 4A: German Null Calibration (16 shuffled K4 under DE bigram)
    let mut de_nulls = Vec::new();
    let mut handles = Vec::new();
    for tid in 0..num_threads {
        let bg = Arc::clone(&de_bg);
        let mut shuf = k4_ct;
        let mut rng = Rng64::new(777_000 + tid as u64);
        for i in (1..N).rev() {
            let j = rng.gen_usize(i + 1);
            shuf.swap(i, j);
        }
        handles.push(thread::spawn(move || {
            let mut best_sc = -999.0f64;
            let mut r2 = Rng64::new(888_000 + tid as u64);
            for _ in 0..12 {
                let mut alpha: [u8; 26] = core::array::from_fn(|i| i as u8);
                for i in (1..26).rev() { let j = r2.gen_usize(i + 1); alpha.swap(i, j); }
                let mut inv_a = invert_alpha(&alpha);
                let eval_fn = |inv: &[u8; 26], al: &[u8; 26]| -> f64 {
                    let mut ks = [0u8; 24];
                    for k in 0..24 {
                        let (pos, pt_ch) = CRIBS[k];
                        let ci = inv[shuf[pos] as usize] as i32;
                        let pi = inv[pt_ch as usize] as i32;
                        ks[k] = al[(ci + pi).rem_euclid(26) as usize];
                    }
                    let mut s = 0.0;
                    for k in 0..12 { s += bg[(ks[k] as usize) * 26 + (ks[k + 1] as usize)]; }
                    for k in 13..23 { s += bg[(ks[k] as usize) * 26 + (ks[k + 1] as usize)]; }
                    s / 22.0
                };
                let mut cur = eval_fn(&inv_a, &alpha);
                let mut temp = 0.65f64;
                let ratio = (0.015f64 / 0.65f64).powf(1.0 / 20_000.0);
                for _ in 0..20_000 {
                    let a = r2.gen_usize(26);
                    let mut b = r2.gen_usize(25);
                    if b >= a { b += 1; }
                    let ca = alpha[a] as usize;
                    let cb = alpha[b] as usize;
                    alpha.swap(a, b);
                    inv_a[ca] = b as u8;
                    inv_a[cb] = a as u8;
                    let nxt = eval_fn(&inv_a, &alpha);
                    if nxt >= cur || r2.gen_f64() < ((nxt - cur) / temp).exp() {
                        cur = nxt;
                        if cur > best_sc { best_sc = cur; }
                    } else {
                        alpha.swap(a, b);
                        inv_a[ca] = a as u8;
                        inv_a[cb] = b as u8;
                    }
                    temp *= ratio;
                }
            }
            best_sc
        }));
    }
    for h in handles { de_nulls.push(h.join().unwrap()); }
    let d_mean = de_nulls.iter().sum::<f64>() / (de_nulls.len() as f64);
    let d_std = (de_nulls.iter().map(|&x| (x - d_mean).powi(2)).sum::<f64>() / (de_nulls.len() as f64)).sqrt().max(1e-6);
    let d_max = de_nulls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let k4_de_z = (-4.0345 - d_mean) / d_std;
    println!("[4A German Null Calibration (16 shuffled K4)] mean={:.4}, std={:.4}, max={:.4} -> K4 DE_24 (-4.0345) true z={:+.2}",
        d_mean, d_std, d_max, k4_de_z);

    // 4B: Post-Encryption CT Null Insertion (1..4 nulls at ANY 97 positions, fixed PT cribs)
    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);
    let kry_a = kryptos_alpha();
    let inv_kry = invert_alpha(&kry_a);
    let mut ct_kry = [0u8; N];
    for i in 0..N { ct_kry[i] = inv_kry[k4_ct[i] as usize]; }
    let pt_crib_std: [u8; 24] = core::array::from_fn(|k| CRIBS[k].1);
    let pt_crib_kry: [u8; 24] = core::array::from_fn(|k| inv_kry[CRIBS[k].1 as usize]);

    // Synthetic Positive Control: 95-char PT with fixed cribs at 21..33 & 63..73 -> Sub+Trans -> insert 2 CT nulls at 25 and 70!
    {
        let mut core_pt = str_to_nums(K3_BENCH_97)[..95].to_vec();
        for &(pos, ch) in &CRIBS { core_pt[pos] = ch; }
        let col_ord = vec![3, 0, 5, 1, 6, 2, 4]; // w=7
        let mut perm = [0usize; 95];
        columnar_perm(95, &col_ord, &mut perm);
        let key6 = [5u8, 12, 1, 18, 9, 4];
        let mut kept = [0u8; 95];
        for j in 0..95 {
            let pv = inv_kry[core_pt[j] as usize] as usize;
            kept[perm[j]] = ((pv + key6[j % 6] as usize) % 26) as u8;
        }
        let mut syn_ct = [0u8; N];
        let mut ki = 0usize;
        for i in 0..N {
            if i == 25 || i == 70 { syn_ct[i] = 17; } else { syn_ct[i] = kept[ki]; ki += 1; }
        }
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _, sn, scol) = sa_post_ct_nulls(
            syn_ct, kry_a, pt_crib_kry, 2, 7, 6, 0, true, &en_bg, 20, 40_000, 424242, &dummy,
        );
        println!("  [4B Synthetic Control: 2 post-CT nulls@25,70 + w=7 + p=6] recovered crib={}/24 bg={:.4} IoC={:.4} nulls={:?} col={:?}",
            sc, sbg, sic, sn, scol);
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let configs = [
        (1, 7, 6), (1, 8, 6), (1, 8, 7), (1, 9, 7),
        (2, 7, 6), (2, 8, 6), (2, 8, 7), (2, 9, 7),
        (3, 8, 6), (3, 8, 7), (4, 8, 7),
    ];
    for &(k_nulls, w, p) in &configs {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), Vec::new(), Vec::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_kry = (tid & 1) == 1;
            let sub_first = ((tid >> 1) & 1) == 0;
            let mode = ((tid >> 2) % 3) as u8;
            let ct_in = if use_kry { ct_kry } else { k4_ct };
            let a_in = if use_kry { kry_a } else { std_a };
            let pc_in = if use_kry { pt_crib_kry } else { pt_crib_std };
            ths.push(thread::spawn(move || {
                sa_post_ct_nulls(
                    ct_in, a_in, pc_in, k_nulls, w, p, mode, sub_first, &bg,
                    12, 35_000,
                    650_000 + tid as u64 * 257 + (k_nulls * 1000 + w * 10 + p) as u64,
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
        let preview = if best_all.3.len() >= 48 { &best_all.3[..48] } else { &best_all.3 };
        println!(
            "  [PostCT-Nulls={} w={} p={}] best_crib={:2}/24 bg={:.4} IoC={:.4} nulls={:?} | {}",
            k_nulls, w, p, best_all.0, best_all.1, best_all.2, best_all.4, preview
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Track 4 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
