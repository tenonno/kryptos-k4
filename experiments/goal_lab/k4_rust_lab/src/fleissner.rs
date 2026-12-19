//! Mode 1: Large-scale 16-thread Parallel SA for Fleissner Turning Grilles
//! (10x10 with 3 movable/fixed nulls, and 7x7x2 with 1 movable/fixed null)
//! combined with periodic polyalphabetic substitution (STD/KRY x Vig/Beau/Var, p=2..14).

use crate::common::{reconstruct_periodic, score_perm_periodic, K4Data, Rng, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Precomputed 25 orbits of a 10x10 turning grille (each orbit has 4 cells under 90-deg CW rotation).
fn build_orbits_10x10() -> [[usize; 4]; 25] {
    let mut orbits = [[0usize; 4]; 25];
    let mut idx = 0;
    for r in 0..5 {
        for c in 0..5 {
            let p0 = r * 10 + c;
            let p1 = c * 10 + (9 - r);
            let p2 = (9 - r) * 10 + (9 - c);
            let p3 = (9 - c) * 10 + r;
            orbits[idx] = [p0, p1, p2, p3];
            idx += 1;
        }
    }
    orbits
}

/// Build 97-char permutation from 10x10 grille orbit choices `rot[0..25]` and 3 null cell indices.
/// `ccw`: false=CW, true=CCW; `invert`: false=enc, true=dec.
#[inline]
fn grille_10x10_to_perm(
    orbits: &[[usize; 4]; 25],
    rot: &[u8; 25],
    nulls: &[usize; 3],
    ccw: bool,
    invert: bool,
    out_perm: &mut [usize; N],
) {
    // For each of 4 turns t=0..3, collect the 25 open cells sorted in reading order (row-major).
    let mut order_100 = [0usize; 100];
    let mut pos = 0usize;
    let mut holes = [0usize; 25];
    for t in 0..4 {
        let turn = if ccw { (4 - t) & 3 } else { t };
        for o in 0..25 {
            holes[o] = orbits[o][((rot[o] as usize) + turn) & 3];
        }
        holes.sort_unstable();
        for &cell in &holes {
            order_100[pos] = cell;
            pos += 1;
        }
    }
    // Map 100 cells -> 97 indices by skipping the 3 null cells
    let mut cell_to_97 = [usize::MAX; 100];
    let mut k = 0usize;
    for cell in 0..100 {
        if cell == nulls[0] || cell == nulls[1] || cell == nulls[2] {
            continue;
        }
        cell_to_97[cell] = k;
        k += 1;
    }
    let mut fwd = [0usize; N];
    let mut out_i = 0usize;
    for &cell in &order_100 {
        let mapped = cell_to_97[cell];
        if mapped != usize::MAX {
            fwd[out_i] = mapped;
            out_i += 1;
        }
    }
    if invert {
        for i in 0..N {
            out_perm[fwd[i]] = i;
        }
    } else {
        *out_perm = fwd;
    }
}

/// Evaluate best periodic score across p in 2..=12, 6 modes, and both orders (Sub->Tr, Tr->Sub).
#[inline]
fn eval_perm_best(data: &K4Data, perm: &[usize; N], max_p: usize) -> (u8, u8, bool, u8, usize, bool) {
    let mut best_sc = 0u8;
    let mut best_cv = 0u8;
    let mut best_kry = false;
    let mut best_mode = 0u8;
    let mut best_p = 2usize;
    let mut best_sub_on_ct = false;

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
                        best_sub_on_ct = sub_on_ct;
                    }
                }
            }
        }
    }
    (best_sc, best_cv, best_kry, best_mode, best_p, best_sub_on_ct)
}

#[derive(Clone)]
struct BestHit {
    score: u8,
    cv: u8,
    ioc: f64,
    bg: f32,
    desc: String,
    pt_preview: String,
}

pub fn run_fleissner_sa(threads: usize, steps_per_restart: usize, restarts_per_thread: usize, max_p: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let orbits = Arc::new(build_orbits_10x10());
    let total_evals = Arc::new(AtomicU64::new(0));
    let global_best = Arc::new(Mutex::new(BestHit {
        score: 0,
        cv: 0,
        ioc: 0.0,
        bg: -99.0,
        desc: String::new(),
        pt_preview: String::new(),
    }));
    let hits_24 = Arc::new(Mutex::new(Vec::<BestHit>::new()));

    println!("========================================================================");
    println!("[Mode 1: Fleissner 10x10 Turning Grille Parallel SA]");
    println!(
        "  Threads={} | Restarts/thread={} | Steps/restart={} | max_p={}",
        threads, restarts_per_thread, steps_per_restart, max_p
    );

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let orbits = Arc::clone(&orbits);
            let total_evals = Arc::clone(&total_evals);
            let global_best = Arc::clone(&global_best);
            let hits_24 = Arc::clone(&hits_24);

            s.spawn(move || {
                let mut rng = Rng::new(0xF1E1_5500_0000_0001u64 ^ ((tid as u64) << 32));
                let mut perm = [0usize; N];
                let mut local_evals = 0u64;

                for restart in 0..restarts_per_thread {
                    let ccw = (restart & 1) == 1;
                    let invert = ((restart >> 1) & 1) == 1;
                    let movable_nulls = ((restart >> 2) & 1) == 1;

                    let mut rot = [0u8; 25];
                    for r in &mut rot {
                        *r = rng.gen_range(4) as u8;
                    }
                    let mut nulls = if movable_nulls {
                        let a = rng.gen_range(100);
                        let mut b = rng.gen_range(100);
                        while b == a {
                            b = rng.gen_range(100);
                        }
                        let mut c = rng.gen_range(100);
                        while c == a || c == b {
                            c = rng.gen_range(100);
                        }
                        [a, b, c]
                    } else if (restart & 8) == 0 {
                        [97, 98, 99] // trailing 3 nulls
                    } else {
                        [0, 1, 2] // leading 3 nulls
                    };

                    grille_10x10_to_perm(&orbits, &rot, &nulls, ccw, invert, &mut perm);
                    let (mut cur_sc, mut cur_cv, mut cur_kry, mut cur_mode, mut cur_p, mut cur_sub) =
                        eval_perm_best(&data, &perm, max_p);
                    local_evals += 1;

                    let mut cur_energy = (cur_sc as f64) + 0.15 * (cur_cv as f64);

                    for step in 0..steps_per_restart {
                        let temp = 1.6 * (0.04f64 / 1.6).powf((step as f64) / (steps_per_restart as f64));

                        // Propose move: either change 1 orbit rotation, or (if movable) move 1 null
                        let move_null = movable_nulls && rng.gen_range(5) == 0;
                        let mut old_rot_idx = 0usize;
                        let mut old_rot_val = 0u8;
                        let mut old_null_idx = 0usize;
                        let mut old_null_val = 0usize;

                        if move_null {
                            old_null_idx = rng.gen_range(3);
                            old_null_val = nulls[old_null_idx];
                            let mut cand = rng.gen_range(100);
                            while cand == nulls[0] || cand == nulls[1] || cand == nulls[2] {
                                cand = rng.gen_range(100);
                            }
                            nulls[old_null_idx] = cand;
                        } else {
                            old_rot_idx = rng.gen_range(25);
                            old_rot_val = rot[old_rot_idx];
                            rot[old_rot_idx] = (old_rot_val + 1 + (rng.gen_range(3) as u8)) & 3;
                        }

                        grille_10x10_to_perm(&orbits, &rot, &nulls, ccw, invert, &mut perm);
                        let (sc, cv, kry, mode, p, sub) = eval_perm_best(&data, &perm, max_p);
                        local_evals += 1;

                        let energy = (sc as f64) + 0.15 * (cv as f64);
                        let delta = energy - cur_energy;
                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_sc = sc;
                            cur_cv = cv;
                            cur_kry = kry;
                            cur_mode = mode;
                            cur_p = p;
                            cur_sub = sub;
                            cur_energy = energy;

                            if sc >= 22 {
                                let (pt, ioc, bg) = reconstruct_periodic(&data, &perm, kry, mode, p, sub);
                                let hit = BestHit {
                                    score: sc,
                                    cv,
                                    ioc,
                                    bg,
                                    desc: format!(
                                        "Fleissner10x10 ccw={} inv={} nulls={:?} {}/{}/p={}/{}",
                                        ccw,
                                        invert,
                                        nulls,
                                        if kry { "KRY" } else { "STD" },
                                        ["vig", "beau", "var"][mode as usize],
                                        p,
                                        if sub { "Sub->Tr" } else { "Tr->Sub" }
                                    ),
                                    pt_preview: pt,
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
                            // Revert
                            if move_null {
                                nulls[old_null_idx] = old_null_val;
                            } else {
                                rot[old_rot_idx] = old_rot_val;
                            }
                        }
                    }

                    // Update global best at end of restart if needed
                    {
                        let mut gb = global_best.lock().unwrap();
                        if cur_sc > gb.score {
                            grille_10x10_to_perm(&orbits, &rot, &nulls, ccw, invert, &mut perm);
                            let (pt, ioc, bg) = reconstruct_periodic(&data, &perm, cur_kry, cur_mode, cur_p, cur_sub);
                            *gb = BestHit {
                                score: cur_sc,
                                cv: cur_cv,
                                ioc,
                                bg,
                                desc: format!(
                                    "Fleissner10x10 ccw={} inv={} nulls={:?} {}/{}/p={}/{}",
                                    ccw,
                                    invert,
                                    nulls,
                                    if cur_kry { "KRY" } else { "STD" },
                                    ["vig", "beau", "var"][cur_mode as usize],
                                    cur_p,
                                    if cur_sub { "Sub->Tr" } else { "Tr->Sub" }
                                ),
                                pt_preview: pt,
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
        "  Done in {:.2}s | Grille evals: {} ({:.0}/s) | Config evals: ~{}",
        secs,
        evals,
        (evals as f64) / secs.max(1e-6),
        evals * (12 * (max_p - 1)) as u64
    );
    println!(
        "  Best: {}/24 (CV={}/11, IoC={:.4}, BG={:.3}) | {}",
        gb.score, gb.cv, gb.ioc, gb.bg, gb.desc
    );
    if !gb.pt_preview.is_empty() {
        println!("  Preview: {}", gb.pt_preview);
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
            h.pt_preview
        );
    }
}
