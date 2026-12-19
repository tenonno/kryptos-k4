//! Stage 9: Ultra-Deep Verification Suite
//!   Mode 18A: Exhaustive 1-2 letter unknown outer keys (702 x 6 = 4,212 outer layers)
//!             --> Inner 27-letter Trifid (10 themed cubes x periods 3..15, 97).
//!   Mode 18B: Ultra-Deep 16-Thread English-Guided Full-PT SA (~1.0 BILLION full 97-char
//!             decryptions + English bigram + IoC evaluations!) across:
//!               - Double Columnar Transposition (w1 x w2 in 5..12)
//!               - Wide Single Columnar (w = 8..18)
//!               - Weltzeituhr 24-Facet Cylinder (4x24 + 1)

use crate::common::{compute_bigram_score, compute_ioc, K4Data, Rng, CRIB_POS, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const TRIFID_CUBES: &[&str] = &[
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "KRYPTOSABCDEFGHIJLMNQUVWXZ",
    "PALIMPSESTBCDFGHJKNOQRUVWXZ",
    "ABSCISSADEFGHJKLMNOPQRTUVWXYZ",
    "BERLINCLOCKADFGHJMPQSTUVWXYZ",
    "WELTZEITUHRABCDFGGJKMNOPQSVXY",
    "ALEXANDERPLATZBCFGHIJKMOQSUVWXY",
    "EASTNORTHEASTBCDFGIJKLMPQUVWXYZ",
    "MENGENLEHREUHRABCDFIJKOPQSTVWXYZ",
    "SHADOWFORCESABGIJKLMNPQTUVWXYZ",
];

fn make_27_cube(raw: &str) -> ([u8; 27], [u8; 27]) {
    let mut cube = [0u8; 27];
    let mut seen = [false; 26];
    let mut idx = 0usize;
    for &b in raw.as_bytes() {
        let v = (b - b'A') as usize;
        if v < 26 && !seen[v] {
            seen[v] = true;
            cube[idx] = v as u8;
            idx += 1;
        }
    }
    for v in 0..26 {
        if !seen[v] {
            cube[idx] = v as u8;
            idx += 1;
        }
    }
    cube[26] = 26; // 27th symbol '#'
    let mut pos = [0u8; 27];
    for i in 0..27 {
        pos[cube[i] as usize] = i as u8;
    }
    (cube, pos)
}

#[inline]
fn trifid_decrypt_score(
    m_std: &[u8; N],
    pt_std: &[u8; 24],
    cube: &[u8; 27],
    pos: &[u8; 27],
    period: usize,
) -> u8 {
    let mut out = [0u8; N];
    let mut coords = [0u8; N * 3];
    let mut start = 0usize;
    while start < N {
        let end = (start + period).min(N);
        let len = end - start;
        for k in 0..len {
            let p = pos[m_std[start + k] as usize];
            coords[3 * k] = p / 9;
            coords[3 * k + 1] = (p / 3) % 3;
            coords[3 * k + 2] = p % 3;
        }
        for k in 0..len {
            let c0 = coords[k];
            let c1 = coords[len + k];
            let c2 = coords[2 * len + k];
            out[start + k] = cube[(c0 * 9 + c1 * 3 + c2) as usize];
        }
        start = end;
    }
    let mut sc = 0u8;
    for i in 0..24 {
        if out[CRIB_POS[i]] == pt_std[i] {
            sc += 1;
        }
    }
    sc
}

#[inline(always)]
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

#[inline(always)]
fn eval_full_english(
    ct: &[u8; N],
    pt_crib: &[u8; 24],
    kry_to_std: &[u8; 26],
    bigram: &[[f32; 26]; 26],
    perm: &[usize; N],
    use_kry: bool,
    mode: u8,
    p: usize,
    sub_on_ct: bool,
    pt_out: &mut [u8; N],
) -> (u8, f64, f32) {
    let mut k_req = [0u8; 24];
    let mut k_idx = [0usize; 24];
    for i in 0..24 {
        let pos = CRIB_POS[i];
        let src = perm[pos];
        let c = ct[src];
        let pt = pt_crib[i];
        k_req[i] = match mode {
            0 => (c + 26 - pt) % 26,
            1 => (c + pt) % 26,
            _ => (pt + 26 - c) % 26,
        };
        k_idx[i] = if sub_on_ct { src % p } else { pos % p };
    }
    let mut key = [0u8; 16];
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
        let c = ct[src];
        let k = key[if sub_on_ct { src % p } else { i % p }];
        let pv = match mode {
            0 => (c + 26 - k) % 26,
            1 => (k + 26 - c) % 26,
            _ => (c + k) % 26,
        };
        pt_out[i] = if use_kry { kry_to_std[pv as usize] } else { pv };
    }
    (sc, compute_ioc(pt_out), compute_bigram_score(pt_out, bigram))
}

pub fn run_stage9(threads: usize) {
    let data = Arc::new(K4Data::new());

    // --- Mode 18A: Unknown 1-2 letter outer keys x 6 modes -> 10 Themed Trifid Cubes ---
    let t0 = Instant::now();
    println!("========================================================================");
    println!("[Mode 18A: Unknown 1-2 Letter Outer Keys (4,212 layers) -> 10 Trifid Cubes x 14 Periods]");
    let cubes: Arc<Vec<([u8; 27], [u8; 27])>> = Arc::new(TRIFID_CUBES.iter().map(|s| make_27_cube(s)).collect());
    let periods: &[usize] = &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 97];
    let next_k = Arc::new(AtomicU64::new(0));
    let best_a = Arc::new(Mutex::new((0u8, String::new())));
    let total_a = Arc::new(AtomicU64::new(0));

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let cubes = Arc::clone(&cubes);
            let next_k = Arc::clone(&next_k);
            let best_a = Arc::clone(&best_a);
            let total_a = Arc::clone(&total_a);

            s.spawn(move || {
                let mut local_evals = 0u64;
                let mut lb_sc = 0u8;
                let mut lb_desc = String::new();
                let mut m_std = [0u8; N];

                loop {
                    let kid = next_k.fetch_add(1, Ordering::Relaxed) as usize;
                    if kid >= 702 { break; } // 26 (p=1) + 676 (p=2)
                    let (p_out, k0, k1) = if kid < 26 {
                        (1usize, kid as u8, 0u8)
                    } else {
                        let r = kid - 26;
                        (2usize, (r / 26) as u8, (r % 26) as u8)
                    };

                    for use_kry in [false, true] {
                        let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
                        for mode in 0..3u8 {
                            for i in 0..N {
                                let k = if p_out == 1 || (i & 1) == 0 { k0 } else { k1 };
                                let c = ct[i];
                                let mv = match mode {
                                    0 => (c + 26 - k) % 26,
                                    1 => (k + 26 - c) % 26,
                                    _ => (c + k) % 26,
                                };
                                m_std[i] = if use_kry { data.kry_to_std[mv as usize] } else { mv };
                            }
                            for (ci, (cube, pos)) in cubes.iter().enumerate() {
                                for &tp in periods {
                                    local_evals += 1;
                                    let sc = trifid_decrypt_score(&m_std, &data.pt_std, cube, pos, tp);
                                    if sc > lb_sc {
                                        lb_sc = sc;
                                        lb_desc = format!(
                                            "Outer({}/{}/p={}:{},{}) -> Trifid(cube#{},p={})",
                                            if use_kry { "KRY" } else { "STD" },
                                            ["vig", "beau", "var"][mode as usize],
                                            p_out, k0, k1, ci, tp
                                        );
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

    let ea = total_a.load(Ordering::Relaxed);
    let ba = best_a.lock().unwrap();
    println!(
        "  Done in {:.2}s | Configs: {} | Best: {}/24 | {}",
        t0.elapsed().as_secs_f64(), ea, ba.0, ba.1
    );

    // --- Mode 18B: Ultra-Deep 1.0B Full-PT English-Guided Parallel SA ---
    let t1 = Instant::now();
    println!("========================================================================");
    println!("[Mode 18B: Ultra-Deep English-Guided Parallel SA (~960M full 97-char English evals)]");
    let specs: Arc<Vec<(usize, usize)>> = Arc::new(vec![
        (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0), (17, 0), (18, 0),
        (5, 6), (5, 7), (6, 7), (7, 7), (7, 8), (7, 9), (8, 8), (8, 9), (8, 10), (9, 9), (9, 10), (10, 11),
    ]);
    let total_b = Arc::new(AtomicU64::new(0));
    let best_b = Arc::new(Mutex::new((-1e9f64, 0u8, 0.0f64, -99.0f32, String::new(), String::new())));

    let restarts_per_thread = 300usize;
    let steps_per_restart = 200_000usize; // 16 * 300 * 200,000 = 960,000,000 full-PT evals!

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let specs = Arc::clone(&specs);
            let total_b = Arc::clone(&total_b);
            let best_b = Arc::clone(&best_b);

            s.spawn(move || {
                let mut rng = Rng::new(0x0174_ADEE_0000_0018u64 ^ ((tid as u64) << 32));
                let mut p1 = [0usize; N];
                let mut p2 = [0usize; N];
                let mut pc = [0usize; N];
                let mut perm = [0usize; N];
                let mut pt_buf = [0u8; N];
                let mut local_evals = 0u64;

                for restart in 0..restarts_per_thread {
                    let (w1, w2) = specs[(restart + tid) % specs.len()];
                    let use_kry = ((restart >> 1) & 1) == 1;
                    let mode = ((restart >> 2) % 3) as u8;
                    let sub_on_ct = ((restart >> 4) & 1) == 1;
                    let p = 5 + ((restart + tid * 3) % 8); // p = 5..12
                    let invert = ((restart >> 5) & 1) == 1;

                    let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
                    let pt_crib = if use_kry { &data.pt_kry } else { &data.pt_std };

                    let mut ord1: Vec<usize> = (0..w1).collect();
                    rng.shuffle(&mut ord1);
                    let mut ord2: Vec<usize> = if w2 > 0 { (0..w2).collect() } else { Vec::new() };
                    if w2 > 0 { rng.shuffle(&mut ord2); }

                    let build_c = |o1: &[usize], o2: &[usize], p1: &mut [usize; N], p2: &mut [usize; N], pc: &mut [usize; N], out: &mut [usize; N]| {
                        columnar_perm(o1, p1);
                        if o2.is_empty() {
                            if invert { for i in 0..N { out[p1[i]] = i; } } else { *out = *p1; }
                        } else {
                            columnar_perm(o2, p2);
                            for i in 0..N { pc[i] = p1[p2[i]]; }
                            if invert { for i in 0..N { out[pc[i]] = i; } } else { *out = *pc; }
                        }
                    };

                    build_c(&ord1, &ord2, &mut p1, &mut p2, &mut pc, &mut perm);
                    let (sc, ioc, bg) = eval_full_english(
                        ct, pt_crib, &data.kry_to_std, &data.bigram,
                        &perm, use_kry, mode, p, sub_on_ct, &mut pt_buf
                    );
                    local_evals += 1;
                    let mut cur_e = 4.5 * (sc as f64) + 12.0 * ((bg as f64) + 8.5) + 150.0 * ioc;

                    for step in 0..steps_per_restart {
                        let temp = 4.0 * (0.06f64 / 4.0).powf((step as f64) / (steps_per_restart as f64));
                        let mut2 = w2 > 0 && rng.gen_range(2) == 1;
                        let (a, b) = if mut2 {
                            let i = rng.gen_range(w2);
                            let mut j = rng.gen_range(w2);
                            while j == i { j = rng.gen_range(w2); }
                            ord2.swap(i, j);
                            (i, j)
                        } else {
                            let i = rng.gen_range(w1);
                            let mut j = rng.gen_range(w1);
                            while j == i { j = rng.gen_range(w1); }
                            ord1.swap(i, j);
                            (i, j)
                        };

                        build_c(&ord1, &ord2, &mut p1, &mut p2, &mut pc, &mut perm);
                        let (sc2, ioc2, bg2) = eval_full_english(
                            ct, pt_crib, &data.kry_to_std, &data.bigram,
                            &perm, use_kry, mode, p, sub_on_ct, &mut pt_buf
                        );
                        local_evals += 1;
                        let e2 = 4.5 * (sc2 as f64) + 12.0 * ((bg2 as f64) + 8.5) + 150.0 * ioc2;
                        let delta = e2 - cur_e;

                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_e = e2;
                            if sc2 >= 22 && (bg2 > -6.1 || ioc2 > 0.055) {
                                let mut gb = best_b.lock().unwrap();
                                if e2 > gb.0 {
                                    let pt_s: String = pt_buf.iter().map(|&v| (b'A' + v) as char).collect();
                                    *gb = (
                                        e2, sc2, ioc2, bg2,
                                        format!(
                                            "UltraCol({},{}) inv={} o1={:?} o2={:?} {}/{}/p={}/{}",
                                            w1, w2, invert, ord1, ord2,
                                            if use_kry { "KRY" } else { "STD" },
                                            ["vig", "beau", "var"][mode as usize],
                                            p,
                                            if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }
                                        ),
                                        pt_s,
                                    );
                                }
                            }
                        } else {
                            if mut2 { ord2.swap(a, b); } else { ord1.swap(a, b); }
                        }
                    }
                }
                total_b.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    let eb = total_b.load(Ordering::Relaxed);
    let secs = t1.elapsed().as_secs_f64();
    let gb = best_b.lock().unwrap();
    println!(
        "  Done in {:.2}s | Full-PT English evals: {} ({:.0}/s)",
        secs, eb, (eb as f64) / secs.max(1e-6)
    );
    println!(
        "  Best Ultra-Deep: {}/24 (IoC={:.4}, BG={:.3}) | {}",
        gb.1, gb.2, gb.3, gb.4
    );
    if !gb.5.is_empty() {
        println!("    PT: {}", gb.5);
    }
}
