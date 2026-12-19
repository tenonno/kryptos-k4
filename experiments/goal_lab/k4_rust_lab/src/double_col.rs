//! Mode 2: Large-scale 16-thread Parallel SA for Wide Single Columnar (w=9..18)
//! and Double Columnar Transposition (w1 x w2 in 5..12) combined with periodic
//! polyalphabetic substitution (focusing on both Sub->Trans and Trans->Sub).

use crate::common::{reconstruct_periodic, score_perm_periodic, K4Data, Rng, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Compute incomplete columnar transposition permutation (write row-wise, read column-wise by `order`).
#[inline]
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

#[inline]
fn invert_perm(p: &[usize; N], inv: &mut [usize; N]) {
    for i in 0..N {
        inv[p[i]] = i;
    }
}

#[inline]
fn compose_perm(p1: &[usize; N], p2: &[usize; N], out: &mut [usize; N]) {
    for i in 0..N {
        out[i] = p1[p2[i]];
    }
}

#[inline]
fn eval_perm_best(data: &K4Data, perm: &[usize; N], max_p: usize) -> (u8, u8, bool, u8, usize, bool) {
    let mut best_sc = 0u8;
    let mut best_cv = 0u8;
    let mut best_kry = false;
    let mut best_mode = 0u8;
    let mut best_p = 2usize;
    let mut best_sub = false;

    for use_kry in [false, true] {
        let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
        let pt = if use_kry { &data.pt_kry } else { &data.pt_std };
        for mode in 0..3u8 {
            for sub_on_ct in [false, true] {
                for p in 2..=max_p {
                    let (sc, cv) = score_perm_periodic(ct, pt, perm, mode, p, sub_on_ct);
                    if sc > best_sc || (sc == best_sc && cv > best_cv) {
                        best_sc = sc;
                        best_cv = cv;
                        best_kry = use_kry;
                        best_mode = mode;
                        best_p = p;
                        best_sub = sub_on_ct;
                    }
                }
            }
        }
    }
    (best_sc, best_cv, best_kry, best_mode, best_p, best_sub)
}

#[derive(Clone)]
struct BestHit {
    score: u8,
    cv: u8,
    ioc: f64,
    bg: f32,
    desc: String,
    pt: String,
}

pub fn run_double_col_sa(threads: usize, steps_per_restart: usize, restarts_per_thread: usize, max_p: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let total_evals = Arc::new(AtomicU64::new(0));
    let global_best = Arc::new(Mutex::new(BestHit {
        score: 0,
        cv: 0,
        ioc: 0.0,
        bg: -99.0,
        desc: String::new(),
        pt: String::new(),
    }));
    let hits_24 = Arc::new(Mutex::new(Vec::<BestHit>::new()));

    // Width pairs for Double Columnar (plus single wide w=9..18 represented by w2=0)
    let specs: Vec<(usize, usize)> = vec![
        (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0), (17, 0), (18, 0),
        (5, 6), (5, 7), (6, 7), (7, 7), (7, 8), (7, 9), (7, 10), (7, 11),
        (8, 8), (8, 9), (8, 10), (8, 11), (9, 9), (9, 10), (9, 11), (10, 10), (10, 11), (11, 12),
    ];
    let specs = Arc::new(specs);

    println!("========================================================================");
    println!("[Mode 2: Wide Single (w=9..18) & Double Columnar (w1 x w2) Parallel SA]");
    println!(
        "  Threads={} | Specs={} | Restarts/thread={} | Steps/restart={} | max_p={}",
        threads,
        specs.len(),
        restarts_per_thread,
        steps_per_restart,
        max_p
    );

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let specs = Arc::clone(&specs);
            let total_evals = Arc::clone(&total_evals);
            let global_best = Arc::clone(&global_best);
            let hits_24 = Arc::clone(&hits_24);

            s.spawn(move || {
                let mut rng = Rng::new(0xD0B1_EC01_0000_0007u64 ^ ((tid as u64) << 32));
                let mut p1 = [0usize; N];
                let mut p2 = [0usize; N];
                let mut p_comp = [0usize; N];
                let mut perm = [0usize; N];
                let mut local_evals = 0u64;

                for restart in 0..restarts_per_thread {
                    let (w1, w2) = specs[(tid + restart) % specs.len()];
                    let invert = (restart & 1) == 1;

                    let mut ord1: Vec<usize> = (0..w1).collect();
                    rng.shuffle(&mut ord1);
                    let mut ord2: Vec<usize> = if w2 > 0 { (0..w2).collect() } else { Vec::new() };
                    if w2 > 0 {
                        rng.shuffle(&mut ord2);
                    }

                    let build = |o1: &[usize], o2: &[usize], p1: &mut [usize; N], p2: &mut [usize; N], pc: &mut [usize; N], out: &mut [usize; N]| {
                        columnar_perm(o1, p1);
                        if o2.is_empty() {
                            if invert {
                                invert_perm(p1, out);
                            } else {
                                *out = *p1;
                            }
                        } else {
                            columnar_perm(o2, p2);
                            compose_perm(p1, p2, pc);
                            if invert {
                                invert_perm(pc, out);
                            } else {
                                *out = *pc;
                            }
                        }
                    };

                    build(&ord1, &ord2, &mut p1, &mut p2, &mut p_comp, &mut perm);
                    let (mut cur_sc, mut cur_cv, mut cur_kry, mut cur_mode, mut cur_p, mut cur_sub) =
                        eval_perm_best(&data, &perm, max_p);
                    local_evals += 1;
                    let mut cur_e = (cur_sc as f64) + 0.18 * (cur_cv as f64);

                    for step in 0..steps_per_restart {
                        let temp = 1.5 * (0.04f64 / 1.5).powf((step as f64) / (steps_per_restart as f64));
                        let mutate_second = w2 > 0 && rng.gen_range(2) == 1;
                        let (i, j) = if mutate_second {
                            let a = rng.gen_range(w2);
                            let mut b = rng.gen_range(w2);
                            while b == a {
                                b = rng.gen_range(w2);
                            }
                            ord2.swap(a, b);
                            (a, b)
                        } else {
                            let a = rng.gen_range(w1);
                            let mut b = rng.gen_range(w1);
                            while b == a {
                                b = rng.gen_range(w1);
                            }
                            ord1.swap(a, b);
                            (a, b)
                        };

                        build(&ord1, &ord2, &mut p1, &mut p2, &mut p_comp, &mut perm);
                        let (sc, cv, kry, mode, p, sub) = eval_perm_best(&data, &perm, max_p);
                        local_evals += 1;
                        let e = (sc as f64) + 0.18 * (cv as f64);
                        let delta = e - cur_e;

                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_sc = sc;
                            cur_cv = cv;
                            cur_kry = kry;
                            cur_mode = mode;
                            cur_p = p;
                            cur_sub = sub;
                            cur_e = e;

                            if sc >= 22 {
                                let (pt, ioc, bg) = reconstruct_periodic(&data, &perm, kry, mode, p, sub);
                                let hit = BestHit {
                                    score: sc,
                                    cv,
                                    ioc,
                                    bg,
                                    desc: format!(
                                        "Col({},{}) inv={} o1={:?} o2={:?} {}/{}/p={}/{}",
                                        w1,
                                        w2,
                                        invert,
                                        ord1,
                                        ord2,
                                        if kry { "KRY" } else { "STD" },
                                        ["vig", "beau", "var"][mode as usize],
                                        p,
                                        if sub { "Sub->Tr" } else { "Tr->Sub" }
                                    ),
                                    pt,
                                };
                                if sc == 24 {
                                    let mut h24 = hits_24.lock().unwrap();
                                    if h24.len() < 20 {
                                        h24.push(hit.clone());
                                    }
                                }
                                let mut gb = global_best.lock().unwrap();
                                if sc > gb.score || (sc == gb.score && (cv > gb.cv || (cv == gb.cv && bg > gb.bg))) {
                                    *gb = hit;
                                }
                            }
                        } else {
                            if mutate_second {
                                ord2.swap(i, j);
                            } else {
                                ord1.swap(i, j);
                            }
                        }
                    }

                    {
                        let mut gb = global_best.lock().unwrap();
                        if cur_sc > gb.score {
                            build(&ord1, &ord2, &mut p1, &mut p2, &mut p_comp, &mut perm);
                            let (pt, ioc, bg) = reconstruct_periodic(&data, &perm, cur_kry, cur_mode, cur_p, cur_sub);
                            *gb = BestHit {
                                score: cur_sc,
                                cv: cur_cv,
                                ioc,
                                bg,
                                desc: format!(
                                    "Col({},{}) inv={} {}/{}/p={}/{}",
                                    w1,
                                    w2,
                                    invert,
                                    if cur_kry { "KRY" } else { "STD" },
                                    ["vig", "beau", "var"][cur_mode as usize],
                                    cur_p,
                                    if cur_sub { "Sub->Tr" } else { "Tr->Sub" }
                                ),
                                pt,
                            };
                        }
                    }
                }
                total_evals.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    let evals = total_evals.load(Ordering::Relaxed);
    let secs = t0.elapsed().as_secs_f64();
    let gb = global_best.lock().unwrap();
    let h24 = hits_24.lock().unwrap();
    println!(
        "  Done in {:.2}s | Perm evals: {} ({:.0}/s) | Config evals: ~{}",
        secs,
        evals,
        (evals as f64) / secs.max(1e-6),
        evals * (12 * (max_p - 1)) as u64
    );
    println!(
        "  Best: {}/24 (CV={}/11, IoC={:.4}, BG={:.3}) | {}",
        gb.score, gb.cv, gb.ioc, gb.bg, gb.desc
    );
    if !gb.pt.is_empty() {
        println!("  Preview: {}", gb.pt);
    }
    println!("  Total 24/24 hits captured: {}", h24.len());
    for (i, h) in h24.iter().take(5).enumerate() {
        println!(
            "    [24/24 #{}] CV={}/11 IoC={:.4} BG={:.3} | {} | {}",
            i + 1,
            h.cv,
            h.ioc,
            h.bg,
            h.desc,
            h.pt
        );
    }
}
