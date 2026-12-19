// Cycle 16:
//   16A) 2-Stage LFSR / Gromark Keystream (K[i] = (K[i-L] + K[i-L+1]) mod 26, unknown L-char primer)
//        x Unknown Columnar Transposition (w=6..9) via 16-thread Rust SA (+ synthetic control)
//   16B) Weltzeituhr 4-Ring Cylinder (97 = 4x24 + 1, 4 independent ring rotations 0..23)
//        x Unknown Columnar Transposition (w=6..8) + Periodic Sub (p=4..8) via 16-thread Rust SA

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn gen_gromark_key(primer: &[u8], out: &mut [u8; N]) {
    let l = primer.len();
    for i in 0..l { out[i] = primer[i]; }
    for i in l..N {
        let s = out[i - l] + out[i - l + 1];
        out[i] = if s >= 26 { s - 26 } else { s };
    }
}

#[inline]
fn eval_gromark_col(
    ct_a: &[u8; N],
    perm: &[usize; N],
    primer: &[u8],
    mode: u8,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
    pt_buf: &mut [u8; N],
) -> (usize, f64, f64, f64) {
    let mut ks = [0u8; N];
    gen_gromark_key(primer, &mut ks);
    let mut hits = 0usize;
    for k in 0..24 {
        let j = CRIBS[k].0;
        let c = ct_a[perm[j]] as i32;
        let kv = ks[j] as i32;
        let pv = match mode {
            0 => (c - kv).rem_euclid(26),
            1 => (kv - c).rem_euclid(26),
            _ => (c + kv).rem_euclid(26),
        } as u8;
        if pv == pt_crib_a[k] { hits += 1; }
    }
    for j in 0..N {
        let c = ct_a[perm[j]] as i32;
        let kv = ks[j] as i32;
        let pv = match mode {
            0 => (c - kv).rem_euclid(26),
            1 => (kv - c).rem_euclid(26),
            _ => (c + kv).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pv];
    }
    let bg = bigram_avg(pt_buf, en_bg);
    let ic = ioc(pt_buf);
    let obj = (hits as f64) * 3.5 + bg * 4.5 + ic * 25.0;
    (hits, bg, ic, obj)
}

fn sa_gromark_col(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    l_primer: usize,
    w: usize,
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
    let mut perm = [0usize; N];
    let mut nperm = [0usize; N];
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut primer: Vec<u8> = (0..l_primer).map(|_| rng.gen_usize(26) as u8).collect();
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() { let j = rng.gen_usize(i + 1); col_ord.swap(i, j); }
        columnar_perm(N, &col_ord, &mut perm);

        let (mut cc, mut cbg, mut cic, mut cobj) =
            eval_gromark_col(&ct_a, &perm, &primer, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
        let mut lev = 1u64;
        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            if (st % 3) == 0 {
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                let (nc, nbg, nic, nobj) =
                    eval_gromark_col(&ct_a, &nperm, &primer, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                lev += 1;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                    perm = nperm;
                } else {
                    col_ord.swap(a, b);
                }
            } else {
                let idx = rng.gen_usize(l_primer);
                let old_v = primer[idx];
                let mut new_v = rng.gen_usize(25) as u8;
                if new_v >= old_v { new_v += 1; }
                primer[idx] = new_v;
                let (nc, nbg, nic, nobj) =
                    eval_gromark_col(&ct_a, &perm, &primer, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                lev += 1;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    primer[idx] = old_v;
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                eval_gromark_col(&ct_a, &perm, &primer, mode, &alpha, &pt_crib_a, en_bg, &mut best_pt);
            }
            temp *= ratio;
        }
        counter.fetch_add(lev, Ordering::Relaxed);
    }
    (best_c, best_bg, best_ic, nums_to_str(&best_pt))
}

// --- 16B: Weltzeituhr 4-Ring Cylinder (97 = 4*24 + 1) x Columnar Trans + Periodic Sub ---
#[inline]
fn build_welt_perm(rots: &[usize; 4], anchor_first: bool, out: &mut [usize; N]) {
    let base = if anchor_first { 1 } else { 0 };
    if anchor_first {
        out[0] = 0;
    } else {
        out[96] = 96;
    }
    for ring in 0..4 {
        let r = rots[ring];
        for j in 0..24 {
            out[base + ring * 24 + j] = base + ring * 24 + ((j + r) % 24);
        }
    }
}

#[inline]
fn eval_welt_col_sub(
    ct_a: &[u8; N],
    rots: &[usize; 4],
    anchor_first: bool,
    col_perm: &[usize; N],
    p: usize,
    mode: u8,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64) {
    let mut wp = [0usize; N];
    build_welt_perm(rots, anchor_first, &mut wp);
    let mut votes = [[0u8; 26]; 12];
    let mut votes_e = [[0u8; 26]; 12];
    let mut req_k = [0u8; 24];
    for k in 0..24 {
        let j = CRIBS[k].0;
        let c = ct_a[col_perm[wp[j]]] as i32;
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
    for j in 0..N {
        let c = ct_a[col_perm[wp[j]]] as i32;
        let kv = key[j % p] as i32;
        let pv = match mode {
            0 => (c - kv).rem_euclid(26),
            1 => (kv - c).rem_euclid(26),
            _ => (c + kv).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pv];
    }
    (hits, cv, bigram_avg(pt_buf, en_bg), ioc(pt_buf))
}

fn sa_welt_col_sub(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    w: usize,
    p: usize,
    mode: u8,
    anchor_first: bool,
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
    let mut cperm = [0usize; N];
    let mut ncperm = [0usize; N];
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut rots = [rng.gen_usize(24), rng.gen_usize(24), rng.gen_usize(24), rng.gen_usize(24)];
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() { let j = rng.gen_usize(i + 1); col_ord.swap(i, j); }
        columnar_perm(N, &col_ord, &mut cperm);

        let (mut cc, mut ccv, mut cbg, mut cic) =
            eval_welt_col_sub(&ct_a, &rots, anchor_first, &cperm, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
        let mut cobj = (cc as f64) * 3.0 + (ccv as f64) * 1.5 + cbg * 4.5 + cic * 25.0;
        let mut lev = 1u64;
        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            if (st & 1) == 0 {
                let ri = rng.gen_usize(4);
                let old_r = rots[ri];
                rots[ri] = rng.gen_usize(24);
                let (nc, ncv, nbg, nic) =
                    eval_welt_col_sub(&ct_a, &rots, anchor_first, &cperm, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                lev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    rots[ri] = old_r;
                }
            } else {
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut ncperm);
                let (nc, ncv, nbg, nic) =
                    eval_welt_col_sub(&ct_a, &rots, anchor_first, &ncperm, p, mode, &alpha, &pt_crib_a, en_bg, &mut pt_buf);
                lev += 1;
                let nobj = (nc as f64) * 3.0 + (ncv as f64) * 1.5 + nbg * 4.5 + nic * 25.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; ccv = ncv; cbg = nbg; cic = nic; cobj = nobj;
                    cperm = ncperm;
                } else {
                    col_ord.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && (ccv > best_cv || (ccv == best_cv && cbg > best_bg))) {
                best_c = cc; best_cv = ccv; best_bg = cbg; best_ic = cic;
                eval_welt_col_sub(&ct_a, &rots, anchor_first, &cperm, p, mode, &alpha, &pt_crib_a, en_bg, &mut best_pt);
            }
            temp *= ratio;
        }
        counter.fetch_add(lev, Ordering::Relaxed);
    }
    (best_c, best_cv, best_bg, best_ic, nums_to_str(&best_pt))
}

pub fn run_cycle16(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 16: 2-Stage Gromark/LFSR x Col & Weltzeituhr 4-Ring x Col SA");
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

    // Synthetic Positive Control for 16A: Gromark L=5 -> Col w=7 (KRYPTOS)
    {
        let mut syn_pt = str_to_nums(K3_BENCH_97);
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let primer = [3u8, 11, 7, 19, 5];
        let mut ks = [0u8; N];
        gen_gromark_key(&primer, &mut ks);
        let col = vec![3, 0, 5, 1, 6, 2, 4];
        let mut perm = [0usize; N];
        columnar_perm(N, &col, &mut perm);
        let mut syn_ct = [0u8; N];
        for j in 0..N {
            let pv = inv_kry[syn_pt[j] as usize] as usize;
            syn_ct[perm[j]] = ((pv + ks[j] as usize) % 26) as u8;
        }
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _) = sa_gromark_col(syn_ct, kry_a, pt_crib_kry, 5, 7, 0, &en_bg, 24, 50_000, 161616, &dummy);
        println!("  [Synthetic Control 16A Gromark L=5 + w=7] recovered crib={}/24 bg={:.4} IoC={:.4}", sc, sbg, sic);
    }

    let total_evals = Arc::new(AtomicU64::new(0));

    println!("--- 16A: 2-Stage Gromark/LFSR (L=3..7) x Columnar (w=6..9) SA ---");
    for &(l_p, w) in &[(3, 7), (4, 7), (5, 7), (5, 8), (6, 8), (7, 8), (5, 9)] {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_kry = (tid & 1) == 1;
            let mode = ((tid >> 1) % 3) as u8;
            let ct_in = if use_kry { ct_kry } else { ct_std };
            let a_in = if use_kry { kry_a } else { std_a };
            let pc_in = if use_kry { pt_crib_kry } else { pt_crib_std };
            ths.push(thread::spawn(move || {
                sa_gromark_col(ct_in, a_in, pc_in, l_p, w, mode, &bg, 24, 60_000, 1_600_000 + tid as u64 * 487 + (l_p * 100 + w) as u64, &cnt)
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) { best_all = r; }
        }
        println!("  [16A Gromark L={} w={}] crib={:2}/24 bg={:.4} IoC={:.4} | {}",
            l_p, w, best_all.0, best_all.1, best_all.2, &best_all.3[..42]);
    }

    println!("--- 16B: Weltzeituhr 4-Ring Cylinder x Columnar (w=6..8) x Sub (p=5..8) SA ---");
    for &(w, p) in &[(6, 5), (7, 6), (7, 7), (8, 6), (8, 7), (8, 8)] {
        let mut best_all = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_kry = (tid & 1) == 1;
            let anc_first = ((tid >> 1) & 1) == 1;
            let mode = ((tid >> 2) % 3) as u8;
            let ct_in = if use_kry { ct_kry } else { ct_std };
            let a_in = if use_kry { kry_a } else { std_a };
            let pc_in = if use_kry { pt_crib_kry } else { pt_crib_std };
            ths.push(thread::spawn(move || {
                sa_welt_col_sub(ct_in, a_in, pc_in, w, p, mode, anc_first, &bg, 24, 60_000, 1_650_000 + tid as u64 * 509 + (w * 100 + p) as u64, &cnt)
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && (r.1 > best_all.1 || (r.1 == best_all.1 && r.2 > best_all.2))) {
                best_all = r;
            }
        }
        println!("  [16B Welt4Ring x w={} p={}] crib={:2}/24 CV={:2}/11 bg={:.4} IoC={:.4} | {}",
            w, p, best_all.0, best_all.1, best_all.2, best_all.3, &best_all.4[..42]);
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 16 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
