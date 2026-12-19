//! Mode 5: Exhaustive 16-Thread Search of Weltzeituhr 4-Ring Independent Rotation
//! Cylinder (24^4 = 331,776 ring states x row/col reads x enc/dec x lead/trail extra char
//! = 2,654,208 unique cylinder permutations x periodic polyalphabetic p=1..12 x 6 modes x 2 orders).

use crate::common::{reconstruct_periodic, score_perm_periodic, K4Data, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Clone)]
struct BestHit {
    score: u8,
    cv: u8,
    ioc: f64,
    bg: f32,
    desc: String,
    pt: String,
}

#[inline]
fn build_4ring_perm(
    r0: usize,
    r1: usize,
    r2: usize,
    r3: usize,
    col_read: bool,
    lead_extra: bool,
    invert: bool,
    out: &mut [usize; N],
) {
    let rots = [r0, r1, r2, r3];
    let offset = if lead_extra { 1usize } else { 0usize };
    let extra_idx = if lead_extra { 0usize } else { 96usize };
    let mut fwd = [0usize; N];

    if lead_extra {
        fwd[0] = extra_idx;
    }
    let write_base = if lead_extra { 1usize } else { 0usize };

    if col_read {
        // Read column-wise (24 timezone facets, 4 rings down each facet)
        let mut pos = write_base;
        for c in 0..24 {
            for r in 0..4 {
                let src_c = (c + rots[r]) % 24;
                fwd[pos] = offset + r * 24 + src_c;
                pos += 1;
            }
        }
    } else {
        // Read row-wise (each of 4 rings cyclically rotated independently)
        let mut pos = write_base;
        for r in 0..4 {
            let rot = rots[r];
            for c in 0..24 {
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

pub fn run_weltzeituhr_4ring(threads: usize, max_p: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let total_perms = Arc::new(AtomicU64::new(0));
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
    println!("[Mode 5: Exhaustive Weltzeituhr 4-Ring Independent Rotation (24^4 = 331,776 states)]");
    println!("  Threads={} | max_p={} | Modes: row/col x lead/trail x enc/dec", threads, max_p);

    // Parallelize over r0 in 0..24 (24 chunks)
    let next_r0 = Arc::new(AtomicU64::new(0));

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let total_perms = Arc::clone(&total_perms);
            let global_best = Arc::clone(&global_best);
            let hits_24 = Arc::clone(&hits_24);
            let next_r0 = Arc::clone(&next_r0);

            s.spawn(move || {
                let mut perm = [0usize; N];
                let mut local_perms = 0u64;

                loop {
                    let r0 = next_r0.fetch_add(1, Ordering::Relaxed) as usize;
                    if r0 >= 24 {
                        break;
                    }
                    for r1 in 0..24 {
                        for r2 in 0..24 {
                            for r3 in 0..24 {
                                for col_read in [false, true] {
                                    for lead_extra in [false, true] {
                                        for invert in [false, true] {
                                            build_4ring_perm(r0, r1, r2, r3, col_read, lead_extra, invert, &mut perm);
                                            local_perms += 1;

                                            // Fast check across 6 modes x p=2..=max_p x 2 orders
                                            for use_kry in [false, true] {
                                                let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
                                                let pt = if use_kry { &data.pt_kry } else { &data.pt_std };
                                                for mode in 0..3u8 {
                                                    for sub_on_ct in [false, true] {
                                                        for p in 2..=max_p {
                                                            let (sc, cv) = score_perm_periodic(ct, pt, &perm, mode, p, sub_on_ct);
                                                            if sc >= 22 {
                                                                let (pt_str, ioc, bg) = reconstruct_periodic(&data, &perm, use_kry, mode, p, sub_on_ct);
                                                                let hit = BestHit {
                                                                    score: sc,
                                                                    cv,
                                                                    ioc,
                                                                    bg,
                                                                    desc: format!(
                                                                        "4Ring({},{},{},{}) {} {} inv={} {}/{}/p={}/{}",
                                                                        r0, r1, r2, r3,
                                                                        if col_read { "col" } else { "row" },
                                                                        if lead_extra { "lead1" } else { "trail1" },
                                                                        invert,
                                                                        if use_kry { "KRY" } else { "STD" },
                                                                        ["vig", "beau", "var"][mode as usize],
                                                                        p,
                                                                        if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }
                                                                    ),
                                                                    pt: pt_str,
                                                                };
                                                                if sc == 24 {
                                                                    let mut h24 = hits_24.lock().unwrap();
                                                                    if h24.len() < 30 {
                                                                        h24.push(hit.clone());
                                                                    }
                                                                }
                                                                let mut gb = global_best.lock().unwrap();
                                                                if sc > gb.score || (sc == gb.score && (cv > gb.cv || (cv == gb.cv && bg > gb.bg))) {
                                                                    *gb = hit;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                total_perms.fetch_add(local_perms, Ordering::Relaxed);
            });
        }
    });

    let perms_done = total_perms.load(Ordering::Relaxed);
    let secs = t0.elapsed().as_secs_f64();
    let gb = global_best.lock().unwrap();
    let h24 = hits_24.lock().unwrap();
    println!(
        "  Done in {:.2}s | Perms: {} ({:.0}/s) | Config evals: ~{}",
        secs,
        perms_done,
        (perms_done as f64) / secs.max(1e-6),
        perms_done * (12 * (max_p - 1)) as u64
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
