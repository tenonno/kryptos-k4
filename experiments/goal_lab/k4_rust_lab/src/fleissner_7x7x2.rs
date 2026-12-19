//! Mode 7: Large-Scale 16-Thread Parallel SA for 7x7x2 Fleissner Turning Grille
//! (98 cells = two 7x7 grids of 49 cells each; each 7x7 grid has 12 4-cell orbits + 1 fixed center).
//! Tests both shared-grille (same 12-orbit stencil for both halves) and independent-grille (24 orbits),
//! with fixed (lead/trail '?') and movable 1-null cell positions.

use crate::common::{reconstruct_periodic, score_perm_periodic, K4Data, Rng, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Build the 12 4-cell orbits of a 7x7 grid (excluding center cell 24 = (3,3)).
fn build_orbits_7x7() -> [[usize; 4]; 12] {
    let mut orbits = [[0usize; 4]; 12];
    let mut idx = 0;
    for r in 0..3 {
        for c in 0..4 {
            let p0 = r * 7 + c;
            let p1 = c * 7 + (6 - r);
            let p2 = (6 - r) * 7 + (6 - c);
            let p3 = (6 - c) * 7 + r;
            orbits[idx] = [p0, p1, p2, p3];
            idx += 1;
        }
    }
    orbits
}

#[inline]
fn grille_7x7x2_to_perm(
    orbits: &[[usize; 4]; 12],
    rot1: &[u8; 12],
    rot2: &[u8; 12],
    null_cell: usize,
    ccw: bool,
    invert: bool,
    out_perm: &mut [usize; N],
) {
    let mut order_98 = [0usize; 98];
    let mut pos = 0usize;
    let mut holes = [0usize; 12];

    // Grid 1 (cells 0..49, center = 24)
    for t in 0..4 {
        let turn = if ccw { (4 - t) & 3 } else { t };
        for o in 0..12 {
            holes[o] = orbits[o][((rot1[o] as usize) + turn) & 3];
        }
        holes.sort_unstable();
        for &cell in &holes {
            order_98[pos] = cell;
            pos += 1;
        }
    }
    order_98[pos] = 24; // fixed center of grid 1
    pos += 1;

    // Grid 2 (cells 49..98, center = 49 + 24 = 73)
    for t in 0..4 {
        let turn = if ccw { (4 - t) & 3 } else { t };
        for o in 0..12 {
            holes[o] = 49 + orbits[o][((rot2[o] as usize) + turn) & 3];
        }
        holes.sort_unstable();
        for &cell in &holes {
            order_98[pos] = cell;
            pos += 1;
        }
    }
    order_98[pos] = 73;

    // Map 98 cells -> 97 indices skipping `null_cell`
    let mut fwd = [0usize; N];
    let mut out_i = 0usize;
    for &cell in &order_98 {
        if cell == null_cell {
            continue;
        }
        let mapped = if cell < null_cell { cell } else { cell - 1 };
        fwd[out_i] = mapped;
        out_i += 1;
    }

    if invert {
        for i in 0..N {
            out_perm[fwd[i]] = i;
        }
    } else {
        *out_perm = fwd;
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

pub fn run_fleissner_7x7x2_sa(threads: usize, steps_per_restart: usize, restarts_per_thread: usize, max_p: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let orbits = Arc::new(build_orbits_7x7());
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

    println!("========================================================================");
    println!("[Mode 7: Fleissner 7x7x2 (98-cell) Turning Grille Parallel SA]");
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
                let mut rng = Rng::new(0x7702_F1E1_0000_0007u64 ^ ((tid as u64) << 32));
                let mut perm = [0usize; N];
                let mut local_evals = 0u64;

                for restart in 0..restarts_per_thread {
                    let shared = (restart & 1) == 0;
                    let ccw = ((restart >> 1) & 1) == 1;
                    let invert = ((restart >> 2) & 1) == 1;
                    let movable_null = ((restart >> 3) & 1) == 1;

                    let mut rot1 = [0u8; 12];
                    let mut rot2 = [0u8; 12];
                    for i in 0..12 {
                        rot1[i] = rng.gen_range(4) as u8;
                        rot2[i] = if shared { rot1[i] } else { rng.gen_range(4) as u8 };
                    }
                    let mut null_cell = if movable_null {
                        rng.gen_range(98)
                    } else if (restart & 16) == 0 {
                        0 // leading '?'
                    } else {
                        97 // trailing null
                    };

                    grille_7x7x2_to_perm(&orbits, &rot1, &rot2, null_cell, ccw, invert, &mut perm);
                    let (mut cur_sc, mut cur_cv, _, _, _, _) = eval_perm_best(&data, &perm, max_p);
                    local_evals += 1;
                    let mut cur_e = (cur_sc as f64) + 0.15 * (cur_cv as f64);

                    for step in 0..steps_per_restart {
                        let temp = 1.5 * (0.04f64 / 1.5).powf((step as f64) / (steps_per_restart as f64));
                        let move_null = movable_null && rng.gen_range(8) == 0;
                        let old_null = null_cell;
                        let mut which_g = 0usize;
                        let mut oidx = 0usize;
                        let mut old_r = 0u8;

                        if move_null {
                            null_cell = rng.gen_range(98);
                        } else {
                            oidx = rng.gen_range(12);
                            which_g = if shared { 0 } else { rng.gen_range(2) };
                            if which_g == 0 {
                                old_r = rot1[oidx];
                                let nr = (old_r + 1 + (rng.gen_range(3) as u8)) & 3;
                                rot1[oidx] = nr;
                                if shared {
                                    rot2[oidx] = nr;
                                }
                            } else {
                                old_r = rot2[oidx];
                                rot2[oidx] = (old_r + 1 + (rng.gen_range(3) as u8)) & 3;
                            }
                        }

                        grille_7x7x2_to_perm(&orbits, &rot1, &rot2, null_cell, ccw, invert, &mut perm);
                        let (sc, cv, kry, mode, p, sub) = eval_perm_best(&data, &perm, max_p);
                        local_evals += 1;
                        let e = (sc as f64) + 0.15 * (cv as f64);
                        let delta = e - cur_e;

                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_sc = sc;
                            cur_cv = cv;
                            cur_e = e;

                            if sc >= 22 {
                                let (pt, ioc, bg) = reconstruct_periodic(&data, &perm, kry, mode, p, sub);
                                let hit = BestHit {
                                    score: sc,
                                    cv,
                                    ioc,
                                    bg,
                                    desc: format!(
                                        "Fleissner7x7x2 shared={} ccw={} inv={} null={} {}/{}/p={}/{}",
                                        shared, ccw, invert, null_cell,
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
                            if move_null {
                                null_cell = old_null;
                            } else if which_g == 0 {
                                rot1[oidx] = old_r;
                                if shared {
                                    rot2[oidx] = old_r;
                                }
                            } else {
                                rot2[oidx] = old_r;
                            }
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
        "  Best (>=22): {}/24 (CV={}/11, IoC={:.4}, BG={:.3}) | {}",
        gb.score, gb.cv, gb.ioc, gb.bg, gb.desc
    );
    if !gb.pt.is_empty() {
        println!("  Preview: {}", gb.pt);
    }
    println!("  Total 24/24 hits captured: {}", h24.len());
    for (i, h) in h24.iter().take(5).enumerate() {
        println!(
            "    [24/24 #{}] CV={}/11 IoC={:.4} BG={:.3} | {} | {}",
            i + 1, h.cv, h.ioc, h.bg, h.desc, h.pt
        );
    }
}
