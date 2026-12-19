// Cycle 6:
//   6A) Dynamic Self-Modifying Paper Alphabets (MTF / MTB / Swap-Right / Rotate-by-Char)
//       x Unknown Columnar Transposition (w=6..10) via 16-thread Rust SA (+ synthetic control)
//   6B) Self-Contained 2-Rotor Paper Disk Cipher (KRYPTOS/PALIMPSEST/ABSCISSA/STD rotors,
//       all 26x26 initial offsets, stepping notch) x Exact Columnar w=2..6 (all 872 perms x fwd/inv)

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// Decrypt with dynamic self-modifying alphabet:
// rule 0: MTF_ct (move CT char to front)
// rule 1: MTB_ct (move CT char to back)
// rule 2: SWAP_R_ct (swap CT char with right neighbor)
// rule 3: ROT_BY_CT (rotate table left by (ci + 1))
#[inline]
fn dynamic_decrypt(
    ct_re: &[u8; N],
    base_alpha: &[u8; 26],
    rule: u8,
    shift: usize,
    out: &mut [u8; N],
) {
    let mut tab = *base_alpha;
    for i in 0..N {
        let ch = ct_re[i];
        let mut ci = 0usize;
        while ci < 26 && tab[ci] != ch {
            ci += 1;
        }
        let pi = (ci + 26 - shift) % 26;
        out[i] = tab[pi];
        match rule {
            0 => {
                // MTF
                let v = tab[ci];
                let mut k = ci;
                while k > 0 {
                    tab[k] = tab[k - 1];
                    k -= 1;
                }
                tab[0] = v;
            }
            1 => {
                // MTB
                let v = tab[ci];
                for k in ci..25 {
                    tab[k] = tab[k + 1];
                }
                tab[25] = v;
            }
            2 => {
                // SWAP_R
                let nxt = (ci + 1) % 26;
                tab.swap(ci, nxt);
            }
            _ => {
                // ROT_BY_CT
                let rot = (ci + 1) % 26;
                tab.rotate_left(rot);
            }
        }
    }
}

#[inline]
fn dynamic_encrypt(
    pt: &[u8; N],
    base_alpha: &[u8; 26],
    rule: u8,
    shift: usize,
    out: &mut [u8; N],
) {
    let mut tab = *base_alpha;
    for i in 0..N {
        let ch = pt[i];
        let mut pi = 0usize;
        while pi < 26 && tab[pi] != ch {
            pi += 1;
        }
        let ci = (pi + shift) % 26;
        out[i] = tab[ci];
        match rule {
            0 => {
                let v = tab[ci];
                let mut k = ci;
                while k > 0 { tab[k] = tab[k - 1]; k -= 1; }
                tab[0] = v;
            }
            1 => {
                let v = tab[ci];
                for k in ci..25 { tab[k] = tab[k + 1]; }
                tab[25] = v;
            }
            2 => {
                let nxt = (ci + 1) % 26;
                tab.swap(ci, nxt);
            }
            _ => {
                let rot = (ci + 1) % 26;
                tab.rotate_left(rot);
            }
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

fn sa_dynamic_trans(
    ct: [u8; N],
    base_alpha: [u8; 26],
    rule: u8,
    col_w: usize,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String, Vec<usize>, usize) {
    let mut rng = Rng64::new(seed);
    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = [0u8; N];
    let mut best_col = vec![0usize; col_w];
    let mut best_sh = 1usize;

    let mut perm = [0usize; N];
    let mut nperm = [0usize; N];
    let mut ct_re = [0u8; N];
    let mut nct_re = [0u8; N];
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut col_ord: Vec<usize> = (0..col_w).collect();
        for i in (1..col_w).rev() {
            let j = rng.gen_usize(i + 1);
            col_ord.swap(i, j);
        }
        let mut sh = 1 + rng.gen_usize(25);
        columnar_perm(N, &col_ord, &mut perm);
        for i in 0..N { ct_re[i] = ct[perm[i]]; }
        dynamic_decrypt(&ct_re, &base_alpha, rule, sh, &mut pt_buf);
        let (mut cc, mut cbg, mut cic, mut cobj) = score_pt(&pt_buf, en_bg);
        let mut local_ev = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.03f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            if (st % 5) == 0 {
                let old_sh = sh;
                sh = 1 + rng.gen_usize(25);
                dynamic_decrypt(&ct_re, &base_alpha, rule, sh, &mut pt_buf);
                local_ev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                } else {
                    sh = old_sh;
                }
            } else {
                let a = rng.gen_usize(col_w);
                let mut b = rng.gen_usize(col_w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                columnar_perm(N, &col_ord, &mut nperm);
                for i in 0..N { nct_re[i] = ct[nperm[i]]; }
                dynamic_decrypt(&nct_re, &base_alpha, rule, sh, &mut pt_buf);
                local_ev += 1;
                let (nc, nbg, nic, nobj) = score_pt(&pt_buf, en_bg);
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cbg = nbg; cic = nic; cobj = nobj;
                    perm = nperm;
                    ct_re = nct_re;
                } else {
                    col_ord.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                dynamic_decrypt(&ct_re, &base_alpha, rule, sh, &mut best_pt);
                best_col = col_ord.clone();
                best_sh = sh;
            }
            temp *= ratio;
        }
        counter.fetch_add(local_ev, Ordering::Relaxed);
    }
    (best_c, best_bg, best_ic, nums_to_str(&best_pt), best_col, best_sh)
}

fn make_keyed_alpha(kw: &str) -> [u8; 26] {
    let mut seen = [false; 26];
    let mut out = [0u8; 26];
    let mut k = 0usize;
    for b in kw.bytes() {
        let v = (b - b'A') as usize;
        if !seen[v] { seen[v] = true; out[k] = v as u8; k += 1; }
    }
    for v in 0..26 {
        if !seen[v] { out[k] = v as u8; k += 1; }
    }
    out
}

fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 { return false; }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 { return false; }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] { j -= 1; }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

pub fn run_cycle6(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 6: Dynamic Paper-Alphabet x Trans SA & 2-Rotor x Col Exact");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);
    let kry_a = kryptos_alpha();

    // Synthetic Positive Control for 6A: KRYPTOS MTF (rule=0, sh=7) -> col w=7
    {
        let mut syn_pt = [0u8; N];
        syn_pt.copy_from_slice(&str_to_nums(K3_BENCH_97));
        for &(pos, ch) in &CRIBS { syn_pt[pos] = ch; }
        let mut mid = [0u8; N];
        dynamic_encrypt(&syn_pt, &kry_a, 0, 7, &mut mid);
        let col = vec![3, 0, 5, 1, 6, 2, 4];
        let mut perm = [0usize; N];
        columnar_perm(N, &col, &mut perm);
        let mut syn_ct = [0u8; N];
        for i in 0..N { syn_ct[perm[i]] = mid[i]; }
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _, scol, ssh) = sa_dynamic_trans(syn_ct, kry_a, 0, 7, &en_bg, 20, 25_000, 66666, &dummy);
        println!("  [Synthetic Control 6A MTF KRY w=7 sh=7] recovered crib={}/24 bg={:.4} IoC={:.4} col={:?} sh={}",
            sc, sbg, sic, scol, ssh);
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let rule_names = ["MTF", "MTB", "SWAP_R", "ROT_CT"];
    for (aname, alpha) in [("KRY", kry_a), ("STD", std_a)] {
        for rule in 0u8..4 {
            for col_w in [7usize, 8, 9] {
                let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), Vec::new(), 0usize);
                let mut ths = Vec::new();
                for tid in 0..num_threads {
                    let bg = Arc::clone(&en_bg);
                    let cnt = Arc::clone(&total_evals);
                    ths.push(thread::spawn(move || {
                        sa_dynamic_trans(
                            k4_ct, alpha, rule, col_w, &bg,
                            12, 30_000,
                            600_000 + tid as u64 * 281 + (rule as u64) * 1000 + col_w as u64,
                            &cnt,
                        )
                    }));
                }
                for h in ths {
                    let r = h.join().unwrap();
                    if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) { best_all = r; }
                }
                if best_all.0 >= 10 || col_w == 8 {
                    println!(
                        "  [6A Dyn {:<3} {:<6} w={}] crib={:2}/24 bg={:.4} IoC={:.4} sh={:2} | {}",
                        aname, rule_names[rule as usize], col_w, best_all.0, best_all.1, best_all.2, best_all.5, &best_all.3[..44]
                    );
                }
            }
        }
    }

    // --- 6B: Self-Contained 2-Rotor Paper Disk (KRYPTOS, PALIMPSEST, ABSCISSA, BERLINCLOCK) x Exact w=2..6 ---
    let rotors = vec![
        ("KRY", kry_a),
        ("PAL", make_keyed_alpha("PALIMPSEST")),
        ("ABS", make_keyed_alpha("ABSCISSA")),
        ("BER", make_keyed_alpha("BERLINCLOCK")),
    ];
    let inv_rotors: Vec<[u8; 26]> = rotors.iter().map(|(_, r)| invert_alpha(r)).collect();

    let mut perms_w6: Vec<[usize; N]> = Vec::with_capacity(1800);
    for w in 2..=6 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let mut p = [0usize; N];
            columnar_perm(N, &ord, &mut p);
            perms_w6.push(p);
            let mut inv = [0usize; N];
            for i in 0..N { inv[p[i]] = i; }
            perms_w6.push(inv);
            if !next_permutation(&mut ord) { break; }
        }
    }
    let perms_arc = Arc::new(perms_w6);
    let rotors_arc = Arc::new(rotors);
    let inv_arc = Arc::new(inv_rotors);
    let evals_6b = Arc::new(AtomicU64::new(0));

    let mut ths = Vec::new();
    let ch = (perms_arc.len() + num_threads - 1) / num_threads;
    for tid in 0..num_threads {
        let pa = Arc::clone(&perms_arc);
        let ra = Arc::clone(&rotors_arc);
        let ia = Arc::clone(&inv_arc);
        let ev = Arc::clone(&evals_6b);
        let s = tid * ch;
        let e = (s + ch).min(pa.len());
        ths.push(thread::spawn(move || {
            let mut best_c = 0usize;
            let mut best_meta = String::new();
            let mut local_ev = 0u64;
            for idx in s..e {
                let perm = &pa[idx];
                // Pre-extract CT at 24 crib positions
                let mut ct_c = [0u8; 24];
                for k in 0..24 { ct_c[k] = k4_ct[perm[CRIBS[k].0]]; }
                for r1_i in 0..ra.len() {
                    let ir1 = &ia[r1_i];
                    for r2_i in 0..ra.len() {
                        let ir2 = &ia[r2_i];
                        // Fast rotor 1 (steps every char) + slow rotor 2 (steps every 26 chars)
                        for p1_0 in 0..26usize {
                            for p2_0 in 0..26usize {
                                local_ev += 1;
                                let mut hits = 0usize;
                                for k in 0..24 {
                                    let pos = CRIBS[k].0;
                                    let s1 = (p1_0 + pos) % 26;
                                    let s2 = (p2_0 + (p1_0 + pos) / 26) % 26;
                                    // Decrypt through rotor2^-1 then rotor1^-1
                                    let c = ct_c[k] as usize;
                                    let x2 = (ir2[(c + s2) % 26] as usize + 26 - s2) % 26;
                                    let x1 = (ir1[(x2 + s1) % 26] as usize + 26 - s1) % 26;
                                    if x1 as u8 == CRIBS[k].1 {
                                        hits += 1;
                                    }
                                }
                                if hits > best_c {
                                    best_c = hits;
                                    best_meta = format!("perm#{} {}+{} p1={} p2={}", idx, ra[r1_i].0, ra[r2_i].0, p1_0, p2_0);
                                }
                            }
                        }
                    }
                }
            }
            ev.fetch_add(local_ev, Ordering::Relaxed);
            (best_c, best_meta)
        }));
    }
    let mut best_6b = (0usize, String::new());
    for h in ths {
        let r = h.join().unwrap();
        if r.0 > best_6b.0 { best_6b = r; }
    }
    println!(
        "  [6B 2-Rotor Paper Disk x Exact w=2..6 ({} evals)] best_crib={}/24 ({})",
        evals_6b.load(Ordering::Relaxed), best_6b.0, best_6b.1
    );

    let tot = total_evals.load(Ordering::Relaxed) + evals_6b.load(Ordering::Relaxed);
    println!(
        "Cycle 6 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
