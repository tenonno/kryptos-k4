//! Mode 8: Weltzeituhr 24-Facet Arbitrary Column Permutation (24! space)
//! + 4-Ring Independent Rotation Parallel SA combined with periodic substitution.
//!
//! Models a 4x24 (+1) Weltzeituhr cylinder where:
//!   - The 24 timezone facets are read in an arbitrary secret order (e.g. keyed by a
//!     city list, clock sequence, or keyword of length 24)
//!   - Each of the 4 rings can independently rotate by rot[r] in 0..23
//!   - Combined with periodic polyalphabetic substitution (p=2..12, 6 modes, both orders).

use crate::common::{reconstruct_periodic, score_perm_periodic, K4Data, Rng, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[inline]
fn build_weltzeituhr_perm(
    col_order: &[usize; 24],
    rots: &[usize; 4],
    col_read: bool,
    lead_extra: bool,
    invert: bool,
    out: &mut [usize; N],
) {
    let offset = if lead_extra { 1usize } else { 0usize };
    let extra_idx = if lead_extra { 0usize } else { 96usize };
    let mut fwd = [0usize; N];
    if lead_extra {
        fwd[0] = extra_idx;
    }
    let write_base = if lead_extra { 1usize } else { 0usize };

    if col_read {
        let mut pos = write_base;
        for &c in col_order {
            for r in 0..4 {
                let src_c = (c + rots[r]) % 24;
                fwd[pos] = offset + r * 24 + src_c;
                pos += 1;
            }
        }
    } else {
        let mut pos = write_base;
        for r in 0..4 {
            let rot = rots[r];
            for &c in col_order {
                let src_c = (c + rot) % 24;
                fwd[pos] = offset + r * 24 + src_c;
                pos += 1;
            }
        }
    }
    if !lead_extra {
        fwd[96] = extra_idx;
    }
    if invert {
        for i in 0..N {
            out[fwd[i]] = i;
        }
    } else {
        *out = fwd;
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

pub fn run_weltzeituhr_24col_sa(threads: usize, steps_per_restart: usize, restarts_per_thread: usize, max_p: usize) {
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

    println!("========================================================================");
    println!("[Mode 8: Weltzeituhr 24-Facet Arbitrary Order + 4-Ring Rotation Parallel SA]");
    println!(
        "  Threads={} | Restarts/thread={} | Steps/restart={} | max_p={}",
        threads, restarts_per_thread, steps_per_restart, max_p
    );

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let total_evals = Arc::clone(&total_evals);
            let global_best = Arc::clone(&global_best);
            let hits_24 = Arc::clone(&hits_24);

            s.spawn(move || {
                let mut rng = Rng::new(0x2424_BE17_0000_0008u64 ^ ((tid as u64) << 32));
                let mut perm = [0usize; N];
                let mut local_evals = 0u64;

                for restart in 0..restarts_per_thread {
                    let col_read = (restart & 1) == 0;
                    let lead_extra = ((restart >> 1) & 1) == 1;
                    let invert = ((restart >> 2) & 1) == 1;
                    let use_rots = ((restart >> 3) & 1) == 1;

                    let mut col_order = [0usize; 24];
                    for i in 0..24 {
                        col_order[i] = i;
                    }
                    rng.shuffle(&mut col_order);

                    let mut rots = [0usize; 4];
                    if use_rots {
                        for r in &mut rots {
                            *r = rng.gen_range(24);
                        }
                    }

                    build_weltzeituhr_perm(&col_order, &rots, col_read, lead_extra, invert, &mut perm);
                    let (mut cur_sc, mut cur_cv, _, _, _, _) = eval_perm_best(&data, &perm, max_p);
                    local_evals += 1;
                    let mut cur_e = (cur_sc as f64) + 0.18 * (cur_cv as f64);

                    for step in 0..steps_per_restart {
                        let temp = 1.5 * (0.04f64 / 1.5).powf((step as f64) / (steps_per_restart as f64));
                        let mut_rot = use_rots && rng.gen_range(4) == 0;
                        let mut a = 0usize;
                        let mut b = 0usize;
                        let mut ridx = 0usize;
                        let mut old_r = 0usize;

                        if mut_rot {
                            ridx = rng.gen_range(4);
                            old_r = rots[ridx];
                            rots[ridx] = rng.gen_range(24);
                        } else {
                            a = rng.gen_range(24);
                            b = rng.gen_range(24);
                            while b == a {
                                b = rng.gen_range(24);
                            }
                            col_order.swap(a, b);
                        }

                        build_weltzeituhr_perm(&col_order, &rots, col_read, lead_extra, invert, &mut perm);
                        let (sc, cv, kry, mode, p, sub) = eval_perm_best(&data, &perm, max_p);
                        local_evals += 1;
                        let e = (sc as f64) + 0.18 * (cv as f64);
                        let delta = e - cur_e;

                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_sc = sc;
                            cur_cv = cv;
                            cur_e = e;

                            if sc >= 23 {
                                let (pt, ioc, bg) = reconstruct_periodic(&data, &perm, kry, mode, p, sub);
                                let hit = BestHit {
                                    score: sc,
                                    cv,
                                    ioc,
                                    bg,
                                    desc: format!(
                                        "W24 {} {} inv={} rots={:?} {}/{}/p={}/{}",
                                        if col_read { "col" } else { "row" },
                                        if lead_extra { "lead1" } else { "trail1" },
                                        invert, rots,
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
                            if mut_rot {
                                rots[ridx] = old_r;
                            } else {
                                col_order.swap(a, b);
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
        "  Done in {:.2}s | Perm evals: {} ({:.0}/s) | Config evals: ~{}",
        secs,
        evals,
        (evals as f64) / secs.max(1e-6),
        evals * (12 * (max_p - 1)) as u64
    );
    println!(
        "  Best (>=23): {}/24 (CV={}/11, IoC={:.4}, BG={:.3}) | {}",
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
