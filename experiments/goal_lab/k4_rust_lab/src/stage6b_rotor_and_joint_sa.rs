//! Mode 13:
//!   A. Exhaustive Alberti / Rotating-Dial Progressive Key x 11,872 Transpositions:
//!      Tests k_eff(i) = k[i % p] + (i / m) * d (mod 26) for m in {1, 4, 6, 7, 12, 24},
//!      d in 1..25, p in 1..10, STD/KRY x Vig/Beau/Var x 11,872 transpositions (Col w=2..7 + Weltzeituhr).
//!      (Covers rotating cipher disks + transposition!)
//!   B. Joint Arbitrary 26-Letter Alphabet (26!) x Unknown Columnar/Weltzeituhr Transposition
//!      English-Guided 16-Thread Parallel SA:
//!      Simultaneously optimizes an unknown 26-letter Quagmire III alphabet AND an unknown
//!      columnar (w=5..14) or Weltzeituhr-24 permutation using crib score + English bigram + IoC!

use crate::common::{compute_bigram_score, compute_ioc, K4Data, Rng, CRIB_POS, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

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

fn columnar_perm(order: &[usize], out: &mut [usize; N]) {
    let w = order.len();
    let full_rows = N / w;
    let rem = N % w;
    let mut pos = 0usize;
    for &c in order {
        let col_len = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..col_len {
            out[pos] = r * w + c;
            pos += 1;
        }
    }
}

fn invert_perm(p: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    for i in 0..N { inv[p[i]] = i; }
    inv
}

fn build_transpositions() -> Vec<(String, [usize; N])> {
    let mut perms = Vec::with_capacity(11900);
    for w in 2..=7 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let mut p = [0usize; N];
            columnar_perm(&ord, &mut p);
            let inv = invert_perm(&p);
            perms.push((format!("col_w{}_{:?}_enc", w, ord), p));
            perms.push((format!("col_w{}_{:?}_dec", w, ord), inv));
            if !next_permutation(&mut ord) { break; }
        }
    }
    for shear in 0..24 {
        let mut p = [0usize; N];
        let mut pos = 0usize;
        for c in 0..24 {
            for r in 0..4 {
                p[pos] = r * 24 + ((c + r * shear) % 24);
                pos += 1;
            }
        }
        p[96] = 96;
        perms.push((format!("W24_sh{}", shear), p));
        perms.push((format!("W24_sh{}_inv", shear), invert_perm(&p)));
    }
    perms
}

pub fn run_rotor_and_joint_sa(threads: usize, joint_steps: usize, joint_restarts: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let perms = Arc::new(build_transpositions());

    // --- PART A: Rotating-Dial Progressive Key x 11,872 Transpositions ---
    println!("========================================================================");
    println!("[Mode 13A: Rotating-Dial Progressive Key (m=1,4,6,7,12,24; d=1..25) x 11,872 Trans]");
    let m_vals: &[usize] = &[1, 4, 6, 7, 12, 24];
    let next_pi = Arc::new(AtomicU64::new(0));
    let total_a = Arc::new(AtomicU64::new(0));
    let hits_a = Arc::new(Mutex::new(Vec::<String>::new()));
    let best_a = Arc::new(Mutex::new((0u8, String::new())));

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let perms = Arc::clone(&perms);
            let next_pi = Arc::clone(&next_pi);
            let total_a = Arc::clone(&total_a);
            let hits_a = Arc::clone(&hits_a);
            let best_a = Arc::clone(&best_a);

            s.spawn(move || {
                let mut local_evals = 0u64;
                let mut lb_sc = 0u8;
                let mut lb_desc = String::new();

                loop {
                    let pi = next_pi.fetch_add(1, Ordering::Relaxed) as usize;
                    if pi >= perms.len() { break; }
                    let (pname, perm) = &perms[pi];

                    for use_kry in [false, true] {
                        let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
                        let pt = if use_kry { &data.pt_kry } else { &data.pt_std };

                        let mut base_k = [[0u8; 24]; 3];
                        for i in 0..24 {
                            let c = ct[perm[CRIB_POS[i]]];
                            let p = pt[i];
                            base_k[0][i] = (c + 26 - p) % 26;
                            base_k[1][i] = (c + p) % 26;
                            base_k[2][i] = (p + 26 - c) % 26;
                        }

                        for &m in m_vals {
                            let mut blk = [0u8; 24];
                            for i in 0..24 {
                                blk[i] = ((CRIB_POS[i] / m) % 26) as u8;
                            }
                            for d in 1..26u8 {
                                let mut shift = [0u8; 24];
                                for i in 0..24 {
                                    shift[i] = ((blk[i] as u16 * d as u16) % 26) as u8;
                                }
                                for mode in 0..3usize {
                                    let mut rem = [0u8; 24];
                                    for i in 0..24 {
                                        rem[i] = (base_k[mode][i] + 26 - shift[i]) % 26;
                                    }
                                    for p in 1..=9usize {
                                        local_evals += 1;
                                        let mut sc = 0u8;
                                        for r in 0..p {
                                            let mut cnt = [0u8; 26];
                                            let mut mc = 0u8;
                                            for i in 0..24 {
                                                if CRIB_POS[i] % p == r {
                                                    let v = rem[i] as usize;
                                                    cnt[v] += 1;
                                                    if cnt[v] > mc { mc = cnt[v]; }
                                                }
                                            }
                                            sc += mc;
                                        }
                                        if sc == 24 {
                                            let msg = format!(
                                                "24/24 | ProgDial(m={},d={}) {}/{}/p={} + {}",
                                                m, d, if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode], p, pname
                                            );
                                            let mut h = hits_a.lock().unwrap();
                                            if h.len() < 20 { h.push(msg); }
                                        }
                                        if sc > lb_sc {
                                            lb_sc = sc;
                                            lb_desc = format!(
                                                "ProgDial(m={},d={}) {}/{}/p={} + {}",
                                                m, d, if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode], p, pname
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                total_a.fetch_add(local_evals, Ordering::Relaxed);
                let mut gb = best_a.lock().unwrap();
                if lb_sc > gb.0 { *gb = (lb_sc, lb_desc); }
            });
        }
    });

    let secs_a = t0.elapsed().as_secs_f64();
    let ea = total_a.load(Ordering::Relaxed);
    let ha = hits_a.lock().unwrap();
    let ba = best_a.lock().unwrap();
    println!(
        "  Done in {:.2}s | Configs: {} ({:.0}/s) | 24/24 hits: {} | Best: {}/24 {}",
        secs_a, ea, (ea as f64) / secs_a.max(1e-6), ha.len(), ba.0, ba.1
    );
    for h in ha.iter().take(5) { println!("    {}", h); }

    // --- PART B: Joint Arbitrary 26-Letter Quagmire III x Unknown Columnar Transposition SA ---
    let t1 = Instant::now();
    println!("========================================================================");
    println!("[Mode 13B: Joint Arbitrary 26-Letter Quagmire III x Unknown Columnar (w=5..14) English-Guided SA]");
    let total_b = Arc::new(AtomicU64::new(0));
    let best_b = Arc::new(Mutex::new((-1e9f64, 0u8, 0.0f64, -99.0f32, String::new(), String::new())));

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let total_b = Arc::clone(&total_b);
            let best_b = Arc::clone(&best_b);

            s.spawn(move || {
                let mut rng = Rng::new(0x13B0_9046_0000_0013u64 ^ ((tid as u64) << 32));
                let mut perm = [0usize; N];
                let mut pt_buf = [0u8; N];
                let mut local_evals = 0u64;

                let eval_joint = |alpha: &[u8; 26], pos_a: &[u8; 26], perm: &[usize; N], mode: u8, p: usize, sub_on_ct: bool, pt_out: &mut [u8; N]| -> (u8, f64, f32) {
                    let mut k_req = [0u8; 24];
                    let mut k_idx = [0usize; 24];
                    for i in 0..24 {
                        let pos = CRIB_POS[i];
                        let src = perm[pos];
                        let c = pos_a[data.ct_std[src] as usize];
                        let pt = pos_a[data.pt_std[i] as usize];
                        k_req[i] = match mode {
                            0 => (c + 26 - pt) % 26,
                            1 => (c + pt) % 26,
                            _ => (pt + 26 - c) % 26,
                        };
                        k_idx[i] = if sub_on_ct { src % p } else { pos % p };
                    }
                    let mut key = [0u8; 14];
                    let mut sc = 0u8;
                    for r in 0..p {
                        let mut cnt = [0u8; 26];
                        let mut bv = 0u8;
                        let mut bc = 0u8;
                        for i in 0..24 {
                            if k_idx[i] == r {
                                let v = k_req[i] as usize;
                                cnt[v] += 1;
                                if cnt[v] > bc { bc = cnt[v]; bv = v as u8; }
                            }
                        }
                        key[r] = bv;
                        sc += bc;
                    }
                    for i in 0..N {
                        let src = perm[i];
                        let c = pos_a[data.ct_std[src] as usize];
                        let k = key[if sub_on_ct { src % p } else { i % p }];
                        let pv = match mode {
                            0 => (c + 26 - k) % 26,
                            1 => (k + 26 - c) % 26,
                            _ => (c + k) % 26,
                        };
                        pt_out[i] = alpha[pv as usize];
                    }
                    let ioc = compute_ioc(pt_out);
                    let bg = compute_bigram_score(pt_out, &data.bigram);
                    (sc, ioc, bg)
                };

                for restart in 0..joint_restarts {
                    let w = 5 + ((restart + tid) % 10); // w = 5..14
                    let p = 5 + ((restart / 2 + tid) % 7); // p = 5..11
                    let mode = (restart % 3) as u8;
                    let sub_on_ct = ((restart >> 2) & 1) == 1;
                    let invert = ((restart >> 3) & 1) == 1;

                    let mut alpha = [0u8; 26];
                    for i in 0..26 { alpha[i] = i as u8; }
                    rng.shuffle(&mut alpha);
                    let mut pos_a = [0u8; 26];
                    for i in 0..26 { pos_a[alpha[i] as usize] = i as u8; }

                    let mut ord: Vec<usize> = (0..w).collect();
                    rng.shuffle(&mut ord);
                    columnar_perm(&ord, &mut perm);
                    if invert { perm = invert_perm(&perm); }

                    let (sc, ioc, bg) = eval_joint(&alpha, &pos_a, &perm, mode, p, sub_on_ct, &mut pt_buf);
                    local_evals += 1;
                    let mut cur_e = 4.5 * (sc as f64) + 12.0 * ((bg as f64) + 8.5) + 150.0 * ioc;

                    for step in 0..joint_steps {
                        let temp = 4.0 * (0.08f64 / 4.0).powf((step as f64) / (joint_steps as f64));
                        let mut_alpha = rng.gen_range(2) == 0;
                        let a: usize;
                        let b: usize;
                        if mut_alpha {
                            a = rng.gen_range(26);
                            let mut bb = rng.gen_range(26);
                            while bb == a { bb = rng.gen_range(26); }
                            b = bb;
                            alpha.swap(a, b);
                            pos_a[alpha[a] as usize] = a as u8;
                            pos_a[alpha[b] as usize] = b as u8;
                        } else {
                            a = rng.gen_range(w);
                            let mut bb = rng.gen_range(w);
                            while bb == a { bb = rng.gen_range(w); }
                            b = bb;
                            ord.swap(a, b);
                            columnar_perm(&ord, &mut perm);
                            if invert { perm = invert_perm(&perm); }
                        }

                        let (sc2, ioc2, bg2) = eval_joint(&alpha, &pos_a, &perm, mode, p, sub_on_ct, &mut pt_buf);
                        local_evals += 1;
                        let e2 = 4.5 * (sc2 as f64) + 12.0 * ((bg2 as f64) + 8.5) + 150.0 * ioc2;
                        let delta = e2 - cur_e;

                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_e = e2;
                            if sc2 >= 23 && (bg2 > -6.1 || ioc2 > 0.056) {
                                let mut gb = best_b.lock().unwrap();
                                if e2 > gb.0 {
                                    let pt_s: String = pt_buf.iter().map(|&v| (b'A' + v) as char).collect();
                                    let al_s: String = alpha.iter().map(|&v| (b'A' + v) as char).collect();
                                    *gb = (
                                        e2, sc2, ioc2, bg2,
                                        format!("JointQ3({}) Col(w={}) inv={} {}/p={}/{}", al_s, w, invert, ["vig", "beau", "var"][mode as usize], p, if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }),
                                        pt_s,
                                    );
                                }
                            }
                        } else {
                            if mut_alpha {
                                alpha.swap(a, b);
                                pos_a[alpha[a] as usize] = a as u8;
                                pos_a[alpha[b] as usize] = b as u8;
                            } else {
                                ord.swap(a, b);
                                columnar_perm(&ord, &mut perm);
                                if invert { perm = invert_perm(&perm); }
                            }
                        }
                    }
                }
                total_b.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    let secs_b = t1.elapsed().as_secs_f64();
    let eb = total_b.load(Ordering::Relaxed);
    let gb = best_b.lock().unwrap();
    println!(
        "  Done in {:.2}s | Joint evals: {} ({:.0}/s)",
        secs_b, eb, (eb as f64) / secs_b.max(1e-6)
    );
    println!(
        "  Best Joint Q3xCol: {}/24 (IoC={:.4}, BG={:.3}) | {}",
        gb.1, gb.2, gb.3, gb.4
    );
    if !gb.5.is_empty() {
        println!("    PT: {}", gb.5);
    }
}
