// Cycle 3: Self-Contained Global-Transposition Fractionation (3x3x3 -> 291 coords)
//          with Unknown Wide Columnar Transposition (w=5..14) x Unknown 26-letter Alphabet
//          via 16-thread Rust SA + Synthetic Positive Control.

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const M291: usize = 291; // 3 * 97

#[inline]
fn frac291_decrypt(
    ct: &[u8; N],
    alpha: &[u8; 26],
    inv_a: &[u8; 26],
    perm291: &[usize; M291],
    stacked: bool,
    out: &mut [u8; N],
) {
    let mut s = [0u8; M291];
    if stacked {
        for i in 0..N {
            let v = inv_a[ct[i] as usize];
            s[i] = v / 9;
            s[N + i] = (v / 3) % 3;
            s[2 * N + i] = v % 3;
        }
    } else {
        for i in 0..N {
            let v = inv_a[ct[i] as usize];
            s[3 * i] = v / 9;
            s[3 * i + 1] = (v / 3) % 3;
            s[3 * i + 2] = v % 3;
        }
    }
    let mut d = [0u8; M291];
    for i in 0..M291 {
        d[i] = s[perm291[i]];
    }
    if stacked {
        for i in 0..N {
            let v = (d[i] * 9 + d[N + i] * 3 + d[2 * N + i]) % 26;
            out[i] = alpha[v as usize];
        }
    } else {
        for i in 0..N {
            let v = (d[3 * i] * 9 + d[3 * i + 1] * 3 + d[3 * i + 2]) % 26;
            out[i] = alpha[v as usize];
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

fn invert_perm291(p: &[usize; M291], inv: &mut [usize; M291]) {
    for i in 0..M291 {
        inv[p[i]] = i;
    }
}

fn sa_global_frac(
    ct: [u8; N],
    col_w: usize,
    stacked: bool,
    use_inv_perm: bool,
    fix_alpha: Option<[u8; 26]>,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String, Vec<usize>) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut best_col = vec![0usize; col_w];

    let mut raw_p = [0usize; M291];
    let mut perm = [0usize; M291];
    let mut nraw_p = [0usize; M291];
    let mut nperm = [0usize; M291];
    let mut pt_buf = [0u8; N];

    for r in 0..restarts {
        let mut alpha = match fix_alpha {
            Some(a) => a,
            None => {
                if r % 3 == 0 {
                    kryptos_alpha()
                } else {
                    let mut a: [u8; 26] = core::array::from_fn(|i| i as u8);
                    for i in (1..26).rev() {
                        let j = rng.gen_usize(i + 1);
                        a.swap(i, j);
                    }
                    a
                }
            }
        };
        let mut inv_a = invert_alpha(&alpha);
        let mut col_ord: Vec<usize> = (0..col_w).collect();
        for i in (1..col_w).rev() {
            let j = rng.gen_usize(i + 1);
            col_ord.swap(i, j);
        }
        columnar_perm(M291, &col_ord, &mut raw_p);
        if use_inv_perm { invert_perm291(&raw_p, &mut perm); } else { perm = raw_p; }

        frac291_decrypt(&ct, &alpha, &inv_a, &perm, stacked, &mut pt_buf);
        let (mut cc, mut cbg, mut cic, mut cobj) = score_pt(&pt_buf, en_bg);
        let mut local_evals = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let do_col = fix_alpha.is_some() || (st % 5 == 0);
            if do_col {
                let a = rng.gen_usize(col_w);
                let mut b = rng.gen_usize(col_w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(M291, &col_ord, &mut nraw_p);
                if use_inv_perm { invert_perm291(&nraw_p, &mut nperm); } else { nperm = nraw_p; }
                frac291_decrypt(&ct, &alpha, &inv_a, &nperm, stacked, &mut pt_buf);
                local_evals += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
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
                frac291_decrypt(&ct, &alpha, &inv_a, &perm, stacked, &mut pt_buf);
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
                frac291_decrypt(&ct, &alpha, &inv_a, &perm, stacked, &mut best_pt);
                best_col = col_ord.clone();
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
    }
    (best_c, best_bg, best_ic, nums_to_str(&best_pt), best_col)
}

pub fn run_cycle3(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 3: Global-Transposition Fractionation (3x3x3 -> 291) SA");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let kry = kryptos_alpha();
    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);

    // Synthetic Positive Control: KRYPTOS 3x3x3 stacked -> col w=8 -> recombine (note: only values < 26)
    {
        let mut syn_pt = [0u8; N];
        syn_pt.copy_from_slice(&str_to_nums(K3_BENCH_97));
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let inv_kry = invert_alpha(&kry);
        let mut s = [0u8; M291];
        for i in 0..N {
            let v = inv_kry[syn_pt[i] as usize];
            s[i] = v / 9;
            s[N + i] = (v / 3) % 3;
            s[2 * N + i] = v % 3;
        }
        let col = vec![4, 1, 6, 0, 7, 2, 5, 3];
        let mut p291 = [0usize; M291];
        columnar_perm(M291, &col, &mut p291);
        let mut enc = [0u8; M291];
        for i in 0..M291 { enc[i] = s[p291[i]]; }
        let mut syn_ct = [0u8; N];
        for i in 0..N {
            let v = (enc[i] * 9 + enc[N + i] * 3 + enc[2 * N + i]) % 26;
            syn_ct[i] = kry[v as usize];
        }
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _, scol) = sa_global_frac(syn_ct, 8, true, true, Some(kry), &en_bg, 24, 30_000, 33333, &dummy);
        println!("  [Synthetic Control 3x3x3 KRY w=8] recovered crib={}/24 bg={:.4} IoC={:.4} col={:?}",
            sc, sbg, sic, scol);
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let configs: Vec<(&str, usize, bool, Option<[u8; 26]>)> = vec![
        ("KRY_stack_w6", 6, true, Some(kry)),
        ("KRY_stack_w7", 7, true, Some(kry)),
        ("KRY_stack_w8", 8, true, Some(kry)),
        ("KRY_stack_w9", 9, true, Some(kry)),
        ("KRY_stack_w10", 10, true, Some(kry)),
        ("KRY_inter_w7", 7, false, Some(kry)),
        ("KRY_inter_w8", 8, false, Some(kry)),
        ("KRY_inter_w9", 9, false, Some(kry)),
        ("STD_stack_w7", 7, true, Some(std_a)),
        ("STD_stack_w8", 8, true, Some(std_a)),
        ("UNK_stack_w7", 7, true, None),
        ("UNK_stack_w8", 8, true, None),
        ("UNK_inter_w8", 8, false, None),
    ];

    for (label, w, stacked, fix_a) in configs {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), Vec::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_inv = (tid & 1) == 1;
            ths.push(thread::spawn(move || {
                sa_global_frac(
                    k4_ct, w, stacked, use_inv, fix_a, &bg,
                    16, 40_000,
                    300_000 + tid as u64 * 223 + (w * 100 + if stacked { 1 } else { 0 }) as u64,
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
            "  [{:<14}] crib={:2}/24 bg={:.4} IoC={:.4} col={:?} | {}",
            label, best_all.0, best_all.1, best_all.2, best_all.4, &best_all.3[..48]
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Cycle 3 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
