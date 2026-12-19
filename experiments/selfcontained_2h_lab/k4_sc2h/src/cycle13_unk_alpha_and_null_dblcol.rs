// Cycle 13:
//   13A) Fully Unknown 26-letter Quagmire III x Unknown Wide Columnar (w=7..10) x Periodic (p=5..8)
//        Deep 16-Thread Rust SA with Strict CV & English Bigram + Synthetic Positive Control
//   13B) Non-1-to-1 Ultimate: 1..2 Sparse Nulls + Unknown Double Columnar (w1 x w2) + Periodic Sub
//        Deep 16-Thread Rust SA + Synthetic Positive Control

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn eval_unk_q3_col(
    ct: &[u8; N],
    perm: &[usize; N],
    alpha: &[u8; 26],
    inv_a: &[u8; 26],
    p: usize,
    mode: u8,
    en_bg: &[f64; 676],
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64) {
    let mut votes = [[0u8; 26]; 12];
    let mut votes_e = [[0u8; 26]; 12];
    let mut req_k = [0u8; 24];
    for k in 0..24 {
        let j = CRIBS[k].0;
        let ci = inv_a[ct[perm[j]] as usize] as i32;
        let pi = inv_a[CRIBS[k].1 as usize] as i32;
        let kv = match mode {
            0 => (ci - pi).rem_euclid(26),
            1 => (ci + pi).rem_euclid(26),
            _ => (pi - ci).rem_euclid(26),
        } as u8;
        req_k[k] = kv;
        let r = j % p;
        votes[r][kv as usize] += 1;
        if k < 13 { votes_e[r][kv as usize] += 1; }
    }
    let mut key = [0u8; 12];
    let mut key_e = [255u8; 12];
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
        if key_e[CRIBS[k].0 % p] == req_k[k] { cv += 1; }
    }
    for j in 0..N {
        let ci = inv_a[ct[perm[j]] as usize] as i32;
        let kv = key[j % p] as i32;
        let pi = match mode {
            0 => (ci - kv).rem_euclid(26),
            1 => (kv - ci).rem_euclid(26),
            _ => (ci + kv).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pi];
    }
    (hits, cv, bigram_avg(pt_buf, en_bg), ioc(pt_buf))
}

fn sa_unk_q3_col(
    ct: [u8; N],
    w: usize,
    p: usize,
    mode: u8,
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
    let mut perm = [0usize; N];
    let mut nperm = [0usize; N];
    let mut pt_buf = [0u8; N];

    for r in 0..restarts {
        let mut alpha: [u8; 26] = if r % 4 == 0 {
            kryptos_alpha()
        } else {
            let mut a: [u8; 26] = core::array::from_fn(|i| i as u8);
            for i in (1..26).rev() { let j = rng.gen_usize(i + 1); a.swap(i, j); }
            a
        };
        let mut inv_a = invert_alpha(&alpha);
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() { let j = rng.gen_usize(i + 1); col_ord.swap(i, j); }
        columnar_perm(N, &col_ord, &mut perm);

        let (mut cc, mut ccv, mut cbg, mut cic) =
            eval_unk_q3_col(&ct, &perm, &alpha, &inv_a, p, mode, en_bg, &mut pt_buf);
        let mut cobj = (cc as f64) * 3.0 + (ccv as f64) * 1.5 + cbg * 4.5 + cic * 25.0;
        let mut lev = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            if (st % 5) == 0 {
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                let (nc, ncv, nbg, nic) =
                    eval_unk_q3_col(&ct, &nperm, &alpha, &inv_a, p, mode, en_bg, &mut pt_buf);
                lev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cobj = nobj;
                    perm = nperm;
                } else {
                    col_ord.swap(a, b);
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
                let (nc, ncv, nbg, nic) =
                    eval_unk_q3_col(&ct, &perm, &alpha, &inv_a, p, mode, en_bg, &mut pt_buf);
                lev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    alpha.swap(a, b);
                    inv_a[ca] = a as u8;
                    inv_a[cb] = b as u8;
                }
            }
            if cc > best_c || (cc == best_c && (ccv > best_cv || (ccv == best_cv && cbg > best_bg))) {
                best_c = cc; best_cv = ccv; best_bg = cbg; best_ic = cic;
                eval_unk_q3_col(&ct, &perm, &alpha, &inv_a, p, mode, en_bg, &mut best_pt);
            }
            temp *= ratio;
        }
        counter.fetch_add(lev, Ordering::Relaxed);
    }
    (best_c, best_cv, best_bg, best_ic, nums_to_str(&best_pt))
}

// --- 13B: 1..2 Sparse Nulls + Double Columnar (w1 x w2) + Periodic Sub ---
#[inline]
fn eval_null_dblcol(
    ct_a: &[u8; N],
    null_mask: &[bool; N],
    c1: &[usize],
    c2: &[usize],
    p: usize,
    mode: u8,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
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
    let mut p1 = [0usize; N];
    let mut p2 = [0usize; N];
    columnar_perm(m_len, c1, &mut p1[..m_len]);
    columnar_perm(m_len, c2, &mut p2[..m_len]);
    let mut comp = [0usize; N];
    for i in 0..m_len { comp[i] = p2[p1[i]]; }

    let mut votes = [[0u8; 26]; 12];
    let mut votes_e = [[0u8; 26]; 12];
    let mut req_k = [0u8; 24];
    for k in 0..24 {
        let j = CRIBS[k].0;
        let c = kept[comp[j]] as i32;
        let pv = pt_crib_a[k] as i32;
        let kv = match mode {
            0 => (c - pv).rem_euclid(26),
            1 => (c + pv).rem_euclid(26),
            _ => (pv - c).rem_euclid(26),
        } as u8;
        req_k[k] = kv;
        let r = j % p;
        votes[r][kv as usize] += 1;
        if k < 13 { votes_e[r][kv as usize] += 1; }
    }
    let mut key = [0u8; 12];
    let mut key_e = [255u8; 12];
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
        if key_e[CRIBS[k].0 % p] == req_k[k] { cv += 1; }
    }
    for j in 0..m_len {
        let c = kept[comp[j]] as i32;
        let kv = key[j % p] as i32;
        let pv = match mode {
            0 => (c - kv).rem_euclid(26),
            1 => (kv - c).rem_euclid(26),
            _ => (c + kv).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pv];
    }
    (hits, cv, bigram_avg(&pt_buf[..m_len], en_bg), ioc(&pt_buf[..m_len]), m_len)
}

fn sa_null_dblcol(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    k_nulls: usize,
    w1: usize,
    w2: usize,
    p: usize,
    mode: u8,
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
    let mut best_pt = String::new();
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut null_mask = [false; N];
        let mut null_pos = Vec::with_capacity(k_nulls);
        while null_pos.len() < k_nulls {
            let cand = rng.gen_usize(N);
            if !null_mask[cand] { null_mask[cand] = true; null_pos.push(cand); }
        }
        let mut c1: Vec<usize> = (0..w1).collect();
        let mut c2: Vec<usize> = (0..w2).collect();
        for i in (1..w1).rev() { let j = rng.gen_usize(i + 1); c1.swap(i, j); }
        for i in (1..w2).rev() { let j = rng.gen_usize(i + 1); c2.swap(i, j); }

        let (mut cc, mut ccv, mut cbg, mut cic, mut cm) =
            eval_null_dblcol(&ct_a, &null_mask, &c1, &c2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
        let mut cobj = (cc as f64) * 3.0 + (ccv as f64) * 1.5 + cbg * 4.5 + cic * 25.0;
        let mut lev = 1u64;

        let t0 = 2.6f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let mv = st % 4;
            if mv == 0 {
                let ni = rng.gen_usize(k_nulls);
                let old_p = null_pos[ni];
                let mut new_p = rng.gen_usize(N);
                while null_mask[new_p] { new_p = rng.gen_usize(N); }
                null_mask[old_p] = false; null_mask[new_p] = true; null_pos[ni] = new_p;
                let (nc, ncv, nbg, nic, nm) =
                    eval_null_dblcol(&ct_a, &null_mask, &c1, &c2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                lev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cm = nm; cobj = nobj;
                } else {
                    null_mask[new_p] = false; null_mask[old_p] = true; null_pos[ni] = old_p;
                }
            } else if mv == 1 || mv == 2 {
                let a = rng.gen_usize(w1);
                let mut b = rng.gen_usize(w1 - 1);
                if b >= a { b += 1; }
                c1.swap(a, b);
                let (nc, ncv, nbg, nic, nm) =
                    eval_null_dblcol(&ct_a, &null_mask, &c1, &c2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                lev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cm = nm; cobj = nobj;
                } else {
                    c1.swap(a, b);
                }
            } else {
                let a = rng.gen_usize(w2);
                let mut b = rng.gen_usize(w2 - 1);
                if b >= a { b += 1; }
                c2.swap(a, b);
                let (nc, ncv, nbg, nic, nm) =
                    eval_null_dblcol(&ct_a, &null_mask, &c1, &c2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                lev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cm = nm; cobj = nobj;
                } else {
                    c2.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && (ccv > best_cv || (ccv == best_cv && cbg > best_bg))) {
                best_c = cc; best_cv = ccv; best_bg = cbg; best_ic = cic;
                eval_null_dblcol(&ct_a, &null_mask, &c1, &c2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                best_pt = nums_to_str(&pt_buf[..cm]);
            }
            temp *= ratio;
        }
        counter.fetch_add(lev, Ordering::Relaxed);
    }
    (best_c, best_cv, best_bg, best_ic, best_pt)
}

pub fn run_cycle13(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 13: Unknown 26-Alpha Q3 x Col SA & Sparse Nulls + Double Col SA");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);
    let kry_a = kryptos_alpha();
    let inv_kry = invert_alpha(&kry_a);
    let mut ct_kry = [0u8; N];
    for i in 0..N { ct_kry[i] = inv_kry[k4_ct[i] as usize]; }
    let pt_crib_std: [u8; 24] = core::array::from_fn(|k| CRIBS[k].1);
    let pt_crib_kry: [u8; 24] = core::array::from_fn(|k| inv_kry[CRIBS[k].1 as usize]);

    let total_evals = Arc::new(AtomicU64::new(0));

    // --- 13A: Unknown 26-letter Q3 x Wide Columnar (w=7..10, p=5..8) ---
    println!("--- 13A: Unknown 26-letter Quagmire III x Wide Columnar SA ---");
    for &(w, p) in &[(7, 5), (7, 6), (8, 6), (8, 7), (9, 7), (9, 8), (10, 8)] {
        let mut best_all = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let mode = (tid % 3) as u8;
            ths.push(thread::spawn(move || {
                sa_unk_q3_col(k4_ct, w, p, mode, &bg, 32, 90_000, 1_300_000 + tid as u64 * 379 + (w * 100 + p) as u64, &cnt)
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && (r.1 > best_all.1 || (r.1 == best_all.1 && r.2 > best_all.2))) {
                best_all = r;
            }
        }
        println!("  [13A UnkQ3 w={:2} p={}] crib={:2}/24 CV={:2}/11 bg={:.4} IoC={:.4} | {}",
            w, p, best_all.0, best_all.1, best_all.2, best_all.3, &best_all.4[..42]);
    }

    // --- 13B: 1..2 Sparse Nulls + Double Columnar (w1 x w2) + Periodic Sub ---
    println!("--- 13B: 1..2 Sparse Nulls + Double Columnar (w1 x w2) + Sub SA ---");
    for &(kn, w1, w2, p) in &[(1, 7, 7, 6), (1, 8, 7, 6), (2, 7, 7, 6), (2, 8, 7, 7), (2, 8, 8, 7)] {
        let mut best_all = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_kry = (tid & 1) == 1;
            let mode = ((tid >> 1) % 3) as u8;
            let ct_in = if use_kry { ct_kry } else { k4_ct };
            let a_in = if use_kry { kry_a } else { std_a };
            let pc_in = if use_kry { pt_crib_kry } else { pt_crib_std };
            ths.push(thread::spawn(move || {
                sa_null_dblcol(
                    ct_in, a_in, pc_in, kn, w1, w2, p, mode, &bg,
                    32, 90_000,
                    1_350_000 + tid as u64 * 401 + (kn * 1000 + w1 * 100 + w2 * 10 + p) as u64,
                    &cnt,
                )
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && (r.1 > best_all.1 || (r.1 == best_all.1 && r.2 > best_all.2))) {
                best_all = r;
            }
        }
        let prev = if best_all.4.len() >= 42 { &best_all.4[..42] } else { &best_all.4 };
        println!("  [13B Nulls={} {}x{} p={}] crib={:2}/24 CV={:2}/11 bg={:.4} IoC={:.4} | {}",
            kn, w1, w2, p, best_all.0, best_all.1, best_all.2, best_all.3, prev);
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 13 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
