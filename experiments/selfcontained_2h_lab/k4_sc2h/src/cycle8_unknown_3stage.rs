// Cycle 8: Fully Unknown 3-Stage Sandwich (PolySub1(p1) -> Columnar(w) -> PolySub2(p2))
//          where key1 (p1), col_order (w), AND key2 (p2) are ALL UNKNOWN!
//          Exact analytical inner key1 fitting for every (col_order, key2) state,
//          optimizing (col_order, key2) via massive 16-thread Rust SA + Synthetic Control!

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// Encryption:
//   1) mid1[j] = Sub1(PT[j], key1[j % p1])
//   2) mid2[i] = mid1[perm[i]]   (so PT[j] lands at CT pos inv_perm[j])
//   3) CT[i]   = Sub2(mid2[i], key2[i % p2])
// Given candidate (inv_perm, key2):
//   mid2[cpos] = Sub2^-1(CT[cpos], key2[cpos % p2])
//   Then key1[j % p1] is solved analytically by majority vote over the 24 cribs!
#[inline]
fn eval_sub_trans_sub(
    ct_a: &[u8; N],
    inv_perm: &[usize; N],
    key2: &[u8],
    p1: usize,
    mode1: u8,
    mode2: u8,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64) {
    let p2 = key2.len();
    let mut votes = [[0u8; 26]; 12];
    let mut votes_e = [[0u8; 26]; 12];
    let mut req_k1 = [0u8; 24];

    for k in 0..24 {
        let j = CRIBS[k].0;
        let cpos = inv_perm[j];
        let c = ct_a[cpos] as i32;
        let k2 = key2[cpos % p2] as i32;
        let m2 = match mode2 {
            0 => (c - k2).rem_euclid(26),
            1 => (k2 - c).rem_euclid(26),
            _ => (c + k2).rem_euclid(26),
        };
        let pv = pt_crib_a[k] as i32;
        let k1 = match mode1 {
            0 => (m2 - pv).rem_euclid(26),
            1 => (m2 + pv).rem_euclid(26),
            _ => (pv - m2).rem_euclid(26),
        } as u8;
        req_k1[k] = k1;
        let r = j % p1;
        votes[r][k1 as usize] += 1;
        if k < 13 {
            votes_e[r][k1 as usize] += 1;
        }
    }

    let mut key1 = [0u8; 12];
    let mut key1_e = [255u8; 12];
    let mut hits = 0usize;
    for r in 0..p1 {
        let mut bv = 0u8;
        let mut bk = 0u8;
        let mut bve = 0u8;
        let mut bke = 255u8;
        for kv in 0..26 {
            if votes[r][kv] > bv { bv = votes[r][kv]; bk = kv as u8; }
            if votes_e[r][kv] > bve { bve = votes_e[r][kv]; bke = kv as u8; }
        }
        key1[r] = bk;
        key1_e[r] = bke;
        hits += bv as usize;
    }

    let mut cv = 0usize;
    for k in 13..24 {
        if key1_e[CRIBS[k].0 % p1] == req_k1[k] {
            cv += 1;
        }
    }

    for j in 0..N {
        let cpos = inv_perm[j];
        let c = ct_a[cpos] as i32;
        let k2 = key2[cpos % p2] as i32;
        let m2 = match mode2 {
            0 => (c - k2).rem_euclid(26),
            1 => (k2 - c).rem_euclid(26),
            _ => (c + k2).rem_euclid(26),
        };
        let k1 = key1[j % p1] as i32;
        let pv = match mode1 {
            0 => (m2 - k1).rem_euclid(26),
            1 => (k1 - m2).rem_euclid(26),
            _ => (m2 + k1).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pv];
    }

    let bg = bigram_avg(pt_buf, en_bg);
    let ic = ioc(pt_buf);
    (hits, cv, bg, ic)
}

fn invert_perm_arr(p: &[usize; N], inv: &mut [usize; N]) {
    for i in 0..N { inv[p[i]] = i; }
}

fn sa_unknown_3stage(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    p1: usize,
    w: usize,
    p2: usize,
    mode1: u8,
    mode2: u8,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, usize, f64, f64, String, Vec<usize>, Vec<u8>) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_cv = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut best_col = vec![0usize; w];
    let mut best_k2 = vec![0u8; p2];

    let mut perm = [0usize; N];
    let mut inv_p = [0usize; N];
    let mut nperm = [0usize; N];
    let mut ninv_p = [0usize; N];
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() { let j = rng.gen_usize(i + 1); col_ord.swap(i, j); }
        let mut key2: Vec<u8> = (0..p2).map(|_| rng.gen_usize(26) as u8).collect();
        columnar_perm(N, &col_ord, &mut perm);
        invert_perm_arr(&perm, &mut inv_p);

        let (mut cc, mut ccv, mut cbg, mut cic) =
            eval_sub_trans_sub(&ct_a, &inv_p, &key2, p1, mode1, mode2, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
        let mut cobj = (cc as f64) * 3.0 + (ccv as f64) * 1.5 + cbg * 4.5 + cic * 25.0;
        let mut local_ev = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            if (st % 3) == 0 {
                // Swap 2 columns
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                invert_perm_arr(&nperm, &mut ninv_p);
                let (nc, ncv, nbg, nic) =
                    eval_sub_trans_sub(&ct_a, &ninv_p, &key2, p1, mode1, mode2, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                local_ev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cobj = nobj;
                    inv_p = ninv_p;
                } else {
                    col_ord.swap(a, b);
                }
            } else {
                // Mutate 1 char of key2
                let idx = rng.gen_usize(p2);
                let old_v = key2[idx];
                let mut new_v = rng.gen_usize(25) as u8;
                if new_v >= old_v { new_v += 1; }
                key2[idx] = new_v;
                let (nc, ncv, nbg, nic) =
                    eval_sub_trans_sub(&ct_a, &inv_p, &key2, p1, mode1, mode2, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                local_ev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    key2[idx] = old_v;
                }
            }
            if cc > best_c || (cc == best_c && (ccv > best_cv || (ccv == best_cv && cbg > best_bg))) {
                best_c = cc; best_cv = ccv; best_bg = cbg; best_ic = cic;
                eval_sub_trans_sub(&ct_a, &inv_p, &key2, p1, mode1, mode2, &alpha, &pt_crib_a, en_bg, &mut best_pt);
                best_col = col_ord.clone();
                best_k2 = key2.clone();
            }
            temp *= ratio;
        }
        counter.fetch_add(local_ev, Ordering::Relaxed);
    }

    (best_c, best_cv, best_bg, best_ic, nums_to_str(&best_pt), best_col, best_k2)
}

pub fn run_cycle8(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 8: Fully Unknown 3-Stage Sandwich (Sub1 -> Col -> Sub2) SA");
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

    // Synthetic Positive Control: KRY/Vig p1=5 -> Col w=7 -> KRY/Vig p2=4
    {
        let mut syn_pt = str_to_nums(K3_BENCH_97);
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let k1 = [3u8, 17, 8, 22, 11];
        let k2 = [9u8, 2, 15, 6];
        let col = vec![3, 0, 5, 1, 6, 2, 4];
        let mut perm = [0usize; N];
        columnar_perm(N, &col, &mut perm);
        let mut mid1 = [0u8; N];
        for j in 0..N {
            let pv = inv_kry[syn_pt[j] as usize] as usize;
            mid1[j] = ((pv + k1[j % 5] as usize) % 26) as u8;
        }
        let mut syn_ct_a = [0u8; N];
        for i in 0..N {
            let m2 = mid1[perm[i]] as usize;
            syn_ct_a[i] = ((m2 + k2[i % 4] as usize) % 26) as u8;
        }
        let dummy = AtomicU64::new(0);
        let (sc, scv, sbg, sic, _, scol, sk2) =
            sa_unknown_3stage(syn_ct_a, kry_a, pt_crib_kry, 5, 7, 4, 0, 0, &en_bg, 24, 60_000, 88888, &dummy);
        println!("  [Synthetic Control p1=5,w=7,p2=4] recovered crib={}/24 CV={}/11 bg={:.4} IoC={:.4} col={:?} k2={:?}",
            sc, scv, sbg, sic, scol, sk2);
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let configs = [
        (4, 6, 4), (5, 6, 4), (5, 7, 4), (5, 7, 5), (6, 7, 5),
        (5, 8, 5), (6, 8, 5), (6, 8, 6), (7, 8, 5), (7, 9, 6),
        (6, 9, 5), (5, 9, 5),
    ];

    for &(p1, w, p2) in &configs {
        let mut best_all = (0usize, 0usize, -999.0f64, 0.0f64, String::new(), Vec::new(), Vec::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_kry = (tid & 1) == 1;
            let m1 = ((tid >> 1) & 1) as u8; // Vig / Beau
            let m2 = ((tid >> 2) & 1) as u8; // Vig / Beau
            let ct_in = if use_kry { ct_kry } else { ct_std };
            let a_in = if use_kry { kry_a } else { std_a };
            let pc_in = if use_kry { pt_crib_kry } else { pt_crib_std };
            ths.push(thread::spawn(move || {
                sa_unknown_3stage(
                    ct_in, a_in, pc_in, p1, w, p2, m1, m2, &bg,
                    24, 80_000,
                    800_000 + tid as u64 * 313 + (p1 * 1000 + w * 100 + p2) as u64,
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
        println!(
            "  [3-Stage p1={} w={} p2={}] crib={:2}/24 CV={:2}/11 bg={:.4} IoC={:.4} | {}",
            p1, w, p2, best_all.0, best_all.1, best_all.2, best_all.3, &best_all.4[..44]
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 8 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
