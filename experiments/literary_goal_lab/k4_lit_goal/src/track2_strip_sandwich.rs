// Track 2: Unknown Strip Cipher (M-138-A style K=8..12 strips, offset +1) x Transposition
//          AND Unknown 3-Stage Sandwich (Trans1 -> Sub -> Trans2)
//          with English Bigram + Literary Soft-Crib ('THE') fitness & Synthetic Controls.

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Track 2A: Unknown K-Strip Cipher (each strip is a 26-cycle, common slide +1) x Columnar Trans
// ---------------------------------------------------------------------------

#[inline]
fn eval_strip_trans(
    ct: &[u8; N],
    perm: &[usize; N],
    strips: &[[u8; 26]],
    inv_strips: &[[u8; 26]],
    k_strips: usize,
    en_bg: &[f64; 676],
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64) {
    // Decrypt: PT[i] = strip_s[(inv_strip_s[CT[perm[i]]] - 1) mod 26], where s = i % k_strips
    for i in 0..N {
        let s = i % k_strips;
        let c = ct[perm[i]] as usize;
        let idx = inv_strips[s][c];
        let p_idx = if idx == 0 { 25 } else { idx - 1 };
        pt_buf[i] = strips[s][p_idx as usize];
    }
    let mut crib_hits = 0usize;
    for &(pos, ch) in &CRIBS {
        if pt_buf[pos] == ch {
            crib_hits += 1;
        }
    }
    let mut soft_hits = 0usize;
    for &(pos, ch) in &SOFT_THE {
        if pt_buf[pos] == ch {
            soft_hits += 1;
        }
    }
    let bg = bigram_avg(pt_buf, en_bg);
    let ic = ioc(pt_buf);
    (crib_hits, soft_hits, bg, ic)
}

fn sa_strip_trans(
    ct: [u8; N],
    k_strips: usize,
    col_w: usize,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String, Vec<usize>) {
    let mut rng = Rng64::new(seed);
    let mut best_crib = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut best_col = vec![0usize; col_w];

    let mut pt_buf = [0u8; N];
    let mut perm = [0usize; N];

    for _ in 0..restarts {
        let mut strips = vec![[0u8; 26]; k_strips];
        let mut inv_strips = vec![[0u8; 26]; k_strips];
        for s in 0..k_strips {
            for i in 0..26 {
                strips[s][i] = i as u8;
            }
            for i in (1..26).rev() {
                let j = rng.gen_usize(i + 1);
                strips[s].swap(i, j);
            }
            inv_strips[s] = invert_alpha(&strips[s]);
        }
        let mut col_ord: Vec<usize> = (0..col_w).collect();
        for i in (1..col_w).rev() {
            let j = rng.gen_usize(i + 1);
            col_ord.swap(i, j);
        }
        columnar_perm(N, &col_ord, &mut perm);

        let (mut cur_c, mut cur_s, mut cur_bg, mut cur_ic) =
            eval_strip_trans(&ct, &perm, &strips, &inv_strips, k_strips, en_bg, &mut pt_buf);
        let mut cur_obj = (cur_c as f64) * 3.0 + (cur_s as f64) * 0.4 + cur_bg * 4.0;
        let mut local_evals = 1u64;

        let t0 = 2.0f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            if st % 12 == 0 {
                let a = rng.gen_usize(col_w);
                let mut b = rng.gen_usize(col_w - 1);
                if b >= a {
                    b += 1;
                }
                col_ord.swap(a, b);
                let mut new_perm = [0usize; N];
                columnar_perm(N, &col_ord, &mut new_perm);
                let (nc, ns, nbg, nic) =
                    eval_strip_trans(&ct, &new_perm, &strips, &inv_strips, k_strips, en_bg, &mut pt_buf);
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cur_obj || rng.gen_f64() < ((nobj - cur_obj) / temp).exp() {
                    cur_c = nc; cur_s = ns; cur_bg = nbg; cur_ic = nic; cur_obj = nobj;
                    perm = new_perm;
                } else {
                    col_ord.swap(a, b);
                }
            } else {
                let s = rng.gen_usize(k_strips);
                let a = rng.gen_usize(26);
                let mut b = rng.gen_usize(25);
                if b >= a {
                    b += 1;
                }
                let ca = strips[s][a] as usize;
                let cb = strips[s][b] as usize;
                strips[s].swap(a, b);
                inv_strips[s][ca] = b as u8;
                inv_strips[s][cb] = a as u8;
                let (nc, ns, nbg, nic) =
                    eval_strip_trans(&ct, &perm, &strips, &inv_strips, k_strips, en_bg, &mut pt_buf);
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cur_obj || rng.gen_f64() < ((nobj - cur_obj) / temp).exp() {
                    cur_c = nc; cur_s = ns; cur_bg = nbg; cur_ic = nic; cur_obj = nobj;
                } else {
                    strips[s].swap(a, b);
                    inv_strips[s][ca] = a as u8;
                    inv_strips[s][cb] = b as u8;
                }
            }
            if cur_c > best_crib || (cur_c == best_crib && cur_bg > best_bg) {
                best_crib = cur_c;
                best_bg = cur_bg;
                best_ic = cur_ic;
                eval_strip_trans(&ct, &perm, &strips, &inv_strips, k_strips, en_bg, &mut best_pt);
                best_col = col_ord.clone();
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
        let _ = (cur_s, cur_ic);
    }
    (best_crib, best_bg, best_ic, nums_to_str(&best_pt), best_col)
}

// ---------------------------------------------------------------------------
// Track 2B: Unknown Sandwich (Trans1 -> Periodic Sub -> Trans2)
// ---------------------------------------------------------------------------

#[inline]
fn eval_sandwich(
    ct_a: &[u8; N],
    inv1: &[usize; N],
    inv2: &[usize; N],
    p: usize,
    mode: u8,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64) {
    // Encryption: mid[inv1[j]] = PT[j]; sub_mid[m] = Sub(mid[m], key[m % p]); CT[inv2[m]] = sub_mid[m]
    // So CT[inv2[inv1[j]]] = Sub(PT[j], key[inv1[j] % p]).
    let mut votes = [[0u8; 26]; 12];
    for k in 0..24 {
        let j = CRIBS[k].0;
        let m = inv1[j];
        let c = ct_a[inv2[m]] as i32;
        let pv = pt_crib_a[k] as i32;
        let kv = match mode {
            0 => (c - pv).rem_euclid(26),
            1 => (c + pv).rem_euclid(26),
            _ => (pv - c).rem_euclid(26),
        } as usize;
        votes[m % p][kv] += 1;
    }
    let mut key = [0u8; 12];
    let mut crib_hits = 0usize;
    for r in 0..p {
        let mut best_v = 0u8;
        let mut best_k = 0u8;
        for kv in 0..26 {
            if votes[r][kv] > best_v {
                best_v = votes[r][kv];
                best_k = kv as u8;
            }
        }
        key[r] = best_k;
        crib_hits += best_v as usize;
    }
    // Reconstruct full plaintext in standard A..Z
    for j in 0..N {
        let m = inv1[j];
        let c = ct_a[inv2[m]] as i32;
        let kv = key[m % p] as i32;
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
    let bg = bigram_avg(pt_buf, en_bg);
    let ic = ioc(pt_buf);
    (crib_hits, soft_hits, bg, ic)
}

fn invert_perm_arr(p: &[usize; N], inv: &mut [usize; N]) {
    for i in 0..N {
        inv[p[i]] = i;
    }
}

fn sa_sandwich(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    w1: usize,
    w2: usize,
    p: usize,
    mode: u8,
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
    let mut pt_buf = [0u8; N];

    let mut p1 = [0usize; N];
    let mut p2 = [0usize; N];
    let mut inv1 = [0usize; N];
    let mut inv2 = [0usize; N];
    let mut np1 = [0usize; N];
    let mut np2 = [0usize; N];
    let mut ninv1 = [0usize; N];
    let mut ninv2 = [0usize; N];

    for _ in 0..restarts {
        let mut c1: Vec<usize> = (0..w1).collect();
        let mut c2: Vec<usize> = (0..w2).collect();
        for i in (1..w1).rev() { let j = rng.gen_usize(i + 1); c1.swap(i, j); }
        for i in (1..w2).rev() { let j = rng.gen_usize(i + 1); c2.swap(i, j); }
        columnar_perm(N, &c1, &mut p1);
        columnar_perm(N, &c2, &mut p2);
        invert_perm_arr(&p1, &mut inv1);
        invert_perm_arr(&p2, &mut inv2);

        let (mut cc, mut cs, mut cbg, mut cic) =
            eval_sandwich(&ct_a, &inv1, &inv2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
        let mut cobj = (cc as f64) * 3.0 + (cs as f64) * 0.4 + cbg * 4.0;
        let mut local_evals = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.05f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let edit_first = (st & 1) == 0;
            if edit_first {
                let a = rng.gen_usize(w1);
                let mut b = rng.gen_usize(w1 - 1);
                if b >= a { b += 1; }
                c1.swap(a, b);
                columnar_perm(N, &c1, &mut np1);
                invert_perm_arr(&np1, &mut ninv1);
                let (nc, ns, nbg, nic) =
                    eval_sandwich(&ct_a, &ninv1, &inv2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cs = ns; cbg = nbg; cic = nic; cobj = nobj;
                    inv1 = ninv1;
                } else {
                    c1.swap(a, b);
                }
            } else {
                let a = rng.gen_usize(w2);
                let mut b = rng.gen_usize(w2 - 1);
                if b >= a { b += 1; }
                c2.swap(a, b);
                columnar_perm(N, &c2, &mut np2);
                invert_perm_arr(&np2, &mut ninv2);
                let (nc, ns, nbg, nic) =
                    eval_sandwich(&ct_a, &inv1, &ninv2, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cs = ns; cbg = nbg; cic = nic; cobj = nobj;
                    inv2 = ninv2;
                } else {
                    c2.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                eval_sandwich(&ct_a, &inv1, &inv2, p, mode, &alpha, &pt_crib_a, en_bg, &mut best_pt);
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
        let _ = (cs, cic);
    }
    (best_c, best_bg, best_ic, nums_to_str(&best_pt))
}

pub fn run_track2(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("TRACK 2: Unknown Strips x Trans & Unknown 3-Stage Sandwich SA");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let total_evals = Arc::new(AtomicU64::new(0));

    // --- Track 2A: Unknown K-strips (K=8, 10, 12) x Columnar w=6..9 ---
    println!("--- Track 2A: Unknown K-Strip Cipher (offset +1) x Columnar Trans ---");
    for &(k_strips, col_w) in &[(8, 7), (10, 7), (10, 8), (10, 9), (12, 8)] {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), Vec::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            ths.push(thread::spawn(move || {
                sa_strip_trans(k4_ct, k_strips, col_w, &bg, 10, 40_000, 200_000 + tid as u64 * 97 + (k_strips * 100 + col_w) as u64, &cnt)
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) {
                best_all = r;
            }
        }
        println!(
            "  [Strips K={:2} x w={}] best_crib={:2}/24 bg={:.4} IoC={:.4} col={:?} | {}",
            k_strips, col_w, best_all.0, best_all.1, best_all.2, best_all.4, &best_all.3[..48]
        );
    }

    // --- Track 2B: Unknown 3-Stage Sandwich (Trans1 -> Sub -> Trans2) ---
    println!("--- Track 2B: Unknown 3-Stage Sandwich (Col w1 -> Sub p -> Col w2) ---");
    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);
    let kry_a = kryptos_alpha();
    let inv_kry = invert_alpha(&kry_a);

    let mut ct_kry = [0u8; N];
    for i in 0..N { ct_kry[i] = inv_kry[k4_ct[i] as usize]; }
    let pt_crib_std: [u8; 24] = core::array::from_fn(|k| CRIBS[k].1);
    let pt_crib_kry: [u8; 24] = core::array::from_fn(|k| inv_kry[CRIBS[k].1 as usize]);

    // Synthetic Positive Control for Sandwich: w1=7 -> KRY/Vig p=6 -> w2=7
    {
        let mut syn_pt = str_to_nums(K3_BENCH_97);
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let c1 = vec![3, 0, 5, 1, 6, 2, 4];
        let c2 = vec![5, 2, 0, 6, 1, 4, 3];
        let mut p1 = [0usize; N];
        let mut p2 = [0usize; N];
        columnar_perm(N, &c1, &mut p1);
        columnar_perm(N, &c2, &mut p2);
        let mut inv1 = [0usize; N];
        let mut inv2 = [0usize; N];
        invert_perm_arr(&p1, &mut inv1);
        invert_perm_arr(&p2, &mut inv2);
        let key6 = [4u8, 11, 2, 19, 7, 15];
        let mut syn_ct_a = [0u8; N];
        for j in 0..N {
            let m = inv1[j];
            let pv = inv_kry[syn_pt[j] as usize] as usize;
            let cv = (pv + key6[m % 6] as usize) % 26;
            syn_ct_a[inv2[m]] = cv as u8;
        }
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _spt) = sa_sandwich(syn_ct_a, kry_a, pt_crib_kry, 7, 7, 6, 0, &en_bg, 20, 35_000, 12345, &dummy);
        println!("  [Synthetic Sandwich w1=7,p=6,w2=7] recovered crib={}/24 bg={:.4} IoC={:.4}", sc, sbg, sic);
    }

    let sand_configs = [
        (6, 6, 6), (7, 7, 6), (7, 8, 6), (8, 7, 7), (8, 8, 7), (9, 8, 8), (9, 9, 8),
    ];
    for &(w1, w2, p) in &sand_configs {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), 0usize);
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
                let (c, b, ic, s) = sa_sandwich(
                    ct_in, a_in, pc_in, w1, w2, p, mode, &bg, 12, 35_000,
                    300_000 + tid as u64 * 173 + (w1 * 100 + w2 * 10 + p) as u64,
                    &cnt,
                );
                (c, b, ic, s, tid)
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) {
                best_all = r;
            }
        }
        println!(
            "  [Sandwich w1={} x p={} x w2={}] best_crib={:2}/24 bg={:.4} IoC={:.4} | {}",
            w1, p, w2, best_all.0, best_all.1, best_all.2, &best_all.3[..48]
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Track 2 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
