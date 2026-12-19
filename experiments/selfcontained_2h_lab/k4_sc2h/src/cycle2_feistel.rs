// Cycle 2: Paper-and-Pencil Multi-Char Block Nonlinear Feistel (B=2, 3, 4, 5)
//          with Unknown 26-letter S-Box (or KRYPTOS/STD) x Unknown Columnar Transposition (w=6..10)
//          via 16-thread Rust SA + Synthetic Positive Control.

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// Decrypt one block of size B in-place: reverse of 1-round cyclic Feistel:
// Encryption: for k in 0..B: x[(k+1)%B] = (x[(k+1)%B] + sbox[x[k]] + key_off) mod 26
// Decryption: for k in (0..B).rev(): x[(k+1)%B] = (x[(k+1)%B] - sbox[x[k]] - key_off) mod 26
#[inline]
fn feistel_decrypt_buf(
    ct_re: &[u8; N],
    sbox: &[u8; 26],
    b_size: usize,
    phase: usize,
    key_off: u8,
    rounds: usize,
    out: &mut [u8; N],
) {
    out.copy_from_slice(ct_re);
    for _ in 0..rounds {
        let mut i = phase;
        while i + b_size <= N {
            for k in (0..b_size).rev() {
                let src = out[i + k] as usize;
                let dst_idx = i + ((k + 1) % b_size);
                let sub = (sbox[src] as i32) + (key_off as i32);
                out[dst_idx] = ((out[dst_idx] as i32) - sub).rem_euclid(26) as u8;
            }
            i += b_size;
        }
    }
}

#[inline]
fn feistel_encrypt_buf(
    pt: &[u8; N],
    sbox: &[u8; 26],
    b_size: usize,
    phase: usize,
    key_off: u8,
    rounds: usize,
    out: &mut [u8; N],
) {
    out.copy_from_slice(pt);
    for _ in 0..rounds {
        let mut i = phase;
        while i + b_size <= N {
            for k in 0..b_size {
                let src = out[i + k] as usize;
                let dst_idx = i + ((k + 1) % b_size);
                let add = (sbox[src] as i32) + (key_off as i32);
                out[dst_idx] = ((out[dst_idx] as i32) + add).rem_euclid(26) as u8;
            }
            i += b_size;
        }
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

fn sa_feistel_trans(
    ct: [u8; N],
    b_size: usize,
    phase: usize,
    rounds: usize,
    col_w: usize,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String, String, Vec<usize>, u8) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut best_sbox = [0u8; 26];
    let mut best_col = vec![0usize; col_w];
    let mut best_koff = 0u8;

    let mut perm = [0usize; N];
    let mut ct_re = [0u8; N];
    let mut pt_buf = [0u8; N];
    let mut nperm = [0usize; N];
    let mut nct_re = [0u8; N];

    for r in 0..restarts {
        let mut sbox: [u8; 26] = if r % 3 == 0 {
            kryptos_alpha()
        } else {
            let mut a: [u8; 26] = core::array::from_fn(|i| i as u8);
            for i in (1..26).rev() {
                let j = rng.gen_usize(i + 1);
                a.swap(i, j);
            }
            a
        };
        let mut koff = (rng.gen_usize(26)) as u8;
        let mut col_ord: Vec<usize> = (0..col_w).collect();
        for i in (1..col_w).rev() {
            let j = rng.gen_usize(i + 1);
            col_ord.swap(i, j);
        }
        columnar_perm(N, &col_ord, &mut perm);
        for i in 0..N { ct_re[i] = ct[perm[i]]; }
        feistel_decrypt_buf(&ct_re, &sbox, b_size, phase, koff, rounds, &mut pt_buf);
        let (mut cc, mut cbg, mut cic, mut cobj) = score_pt(&pt_buf, en_bg);
        let mut local_evals = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let mv = st % 10;
            if mv == 0 {
                // Swap 2 columns
                let a = rng.gen_usize(col_w);
                let mut b = rng.gen_usize(col_w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                for i in 0..N { nct_re[i] = ct[nperm[i]]; }
                feistel_decrypt_buf(&nct_re, &sbox, b_size, phase, koff, rounds, &mut pt_buf);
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
                // Mutate key_off
                let old_k = koff;
                koff = rng.gen_usize(26) as u8;
                feistel_decrypt_buf(&ct_re, &sbox, b_size, phase, koff, rounds, &mut pt_buf);
                local_evals += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    koff = old_k;
                }
            } else {
                // Swap 2 entries in S-box
                let a = rng.gen_usize(26);
                let mut b = rng.gen_usize(25);
                if b >= a { b += 1; }
                sbox.swap(a, b);
                feistel_decrypt_buf(&ct_re, &sbox, b_size, phase, koff, rounds, &mut pt_buf);
                local_evals += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    sbox.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                feistel_decrypt_buf(&ct_re, &sbox, b_size, phase, koff, rounds, &mut best_pt);
                best_sbox = sbox;
                best_col = col_ord.clone();
                best_koff = koff;
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
    }

    (best_c, best_bg, best_ic, nums_to_str(&best_pt), nums_to_str(&best_sbox), best_col, best_koff)
}

pub fn run_cycle2(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 2: Paper-and-Pencil Multi-Char Block Feistel (B=2..5) x Trans SA");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    // Synthetic Positive Control: B=3, rounds=1, KRYPTOS S-box, koff=5, w=7 columnar
    {
        let mut syn_pt = [0u8; N];
        syn_pt.copy_from_slice(&str_to_nums(K3_BENCH_97));
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let kry = kryptos_alpha();
        let mut mid = [0u8; N];
        feistel_encrypt_buf(&syn_pt, &kry, 3, 0, 5, 1, &mut mid);
        let col = vec![3, 0, 5, 1, 6, 2, 4];
        let mut perm = [0usize; N];
        columnar_perm(N, &col, &mut perm);
        let mut syn_ct = [0u8; N];
        for i in 0..N { syn_ct[perm[i]] = mid[i]; }
        // Verify exact roundtrip
        let mut chk_re = [0u8; N];
        for i in 0..N { chk_re[i] = syn_ct[perm[i]]; }
        let mut chk_pt = [0u8; N];
        feistel_decrypt_buf(&chk_re, &kry, 3, 0, 5, 1, &mut chk_pt);
        assert_eq!(chk_pt, syn_pt, "Feistel round-trip mismatch!");
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _, _, scol, skoff) =
            sa_feistel_trans(syn_ct, 3, 0, 1, 7, &en_bg, 24, 60_000, 11111, &dummy);
        println!("  [Synthetic Control B=3,r=1,w=7] recovered crib={}/24 bg={:.4} IoC={:.4} col={:?} koff={}",
            sc, sbg, sic, scol, skoff);
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let configs = [
        (2, 0, 1, 7), (2, 1, 1, 8), (2, 0, 2, 7),
        (3, 0, 1, 7), (3, 1, 1, 8), (3, 2, 1, 8), (3, 0, 2, 7), (3, 0, 1, 9),
        (4, 0, 1, 7), (4, 1, 1, 8), (4, 0, 2, 8),
        (5, 0, 1, 7), (5, 0, 1, 8),
    ];

    for &(b_size, phase, rounds, col_w) in &configs {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), String::new(), Vec::new(), 0u8);
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            ths.push(thread::spawn(move || {
                sa_feistel_trans(
                    k4_ct, b_size, phase, rounds, col_w, &bg,
                    20, 60_000,
                    200_000 + tid as u64 * 199 + (b_size * 1000 + phase * 100 + rounds * 10 + col_w) as u64,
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
            "  [Feistel B={} ph={} r={} w={}] crib={:2}/24 bg={:.4} IoC={:.4} | {}",
            b_size, phase, rounds, col_w, best_all.0, best_all.1, best_all.2, &best_all.3[..48]
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 2 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
