//! Mode 4: Hill 2x2 Cipher (Sculpture Extra-'L' -> "HILL") x Unknown Wide/Double
//! Columnar Transposition & Turning Grille SA (16-thread parallel).
//!
//! For any candidate transposition T (yielding intermediate M = T^{-1}(CT)):
//! Inside the two cribs, we have 10 complete aligned 2-letter pairs (even or odd
//! alignment):
//!   Even alignment (pair starts at 2k):
//!     ENE: (22,23)='AS', (24,25)='TN', (26,27)='OR', (28,29)='TH', (30,31)='EA', (32,33)='ST' (6 pairs)
//!     BC:  (64,65)='ER', (66,67)='LI', (68,69)='NC', (70,71)='LO', (72,73)='CK' (5 pairs) -> 11 pairs = 22 chars!
//!   Odd alignment (pair starts at 2k+1):
//!     ENE: (21,22)='EA', (23,24)='ST', (25,26)='NO', (27,28)='RT', (29,30)='HE', (31,32)='AS' (6 pairs)
//!     BC:  (63,64)='BE', (65,66)='RL', (67,68)='IN', (69,70)='CL', (71,72)='OC' (5 pairs) -> 11 pairs = 22 chars!
//!
//! Using just TWO plaintext pairs whose 2x2 matrix P is invertible mod 26, the
//! unique candidate Hill 2x2 matrix A = C * P^{-1} (mod 26) is solved in O(1),
//! and IMMEDIATELY verified against ALL 11 pairs (22 chars)! Zero degrees of freedom!

use crate::common::{compute_bigram_score, compute_ioc, K4Data, Rng, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const INV26: [i32; 26] = [
    0, 1, 0, 9, 0, 21, 0, 15, 0, 3, 0, 19, 0, 0, 0, 7, 0, 23, 0, 11, 0, 5, 0, 17, 0, 25,
];

/// Precomputed invertible pair-basis for even and odd alignments (both STD and KRYPTOS).
struct HillBasis {
    /// All 11 pair start positions in 0..97
    pair_pos: [usize; 11],
    /// Plaintext values for the 11 pairs: (p0, p1)
    pt_pairs: [(i32, i32); 11],
    /// Index of two pairs (i0, i1) whose PT matrix [[p0a, p0b], [p1a, p1b]] is invertible mod 26,
    /// plus its precomputed inverse mod 26: [[inv00, inv01], [inv10, inv11]].
    basis_idx: (usize, usize),
    p_inv: [[i32; 2]; 2],
}

fn build_hill_basis(data: &K4Data, use_kry: bool, odd_align: bool) -> HillBasis {
    let pair_pos: [usize; 11] = if odd_align {
        [21, 23, 25, 27, 29, 31, 63, 65, 67, 69, 71]
    } else {
        [22, 24, 26, 28, 30, 32, 64, 66, 68, 70, 72]
    };
    let pt_arr = if use_kry { &data.pt_kry } else { &data.pt_std };
    let mut pt_pairs = [(0i32, 0i32); 11];
    for k in 0..11 {
        let p = pair_pos[k];
        // Map position p to index in CRIB_POS
        let idx0 = if p < 40 { p - 21 } else { 13 + (p - 63) };
        pt_pairs[k] = (pt_arr[idx0] as i32, pt_arr[idx0 + 1] as i32);
    }
    // Find first invertible pair of columns (i0, i1)
    for i0 in 0..11 {
        for i1 in (i0 + 1)..11 {
            let (a, c) = pt_pairs[i0];
            let (b, d) = pt_pairs[i1];
            let det = ((a * d - b * c) % 26 + 26) % 26;
            let inv_d = INV26[det as usize];
            if inv_d != 0 {
                let p_inv = [
                    [((d * inv_d) % 26 + 26) % 26, (((-b) * inv_d) % 26 + 26) % 26],
                    [(((-c) * inv_d) % 26 + 26) % 26, ((a * inv_d) % 26 + 26) % 26],
                ];
                return HillBasis {
                    pair_pos,
                    pt_pairs,
                    basis_idx: (i0, i1),
                    p_inv,
                };
            }
        }
    }
    unreachable!("Always has an invertible 2x2 plaintext basis");
}

/// Score a permutation under Hill 2x2 (returns matched chars out of 22, and the 2x2 matrix A).
#[inline(always)]
fn score_hill_2x2(ct: &[u8; N], perm: &[usize; N], basis: &HillBasis) -> (u8, [[i32; 2]; 2]) {
    let (i0, i1) = basis.basis_idx;
    let pos0 = basis.pair_pos[i0];
    let pos1 = basis.pair_pos[i1];
    let c00 = ct[perm[pos0]] as i32;
    let c10 = ct[perm[pos0 + 1]] as i32;
    let c01 = ct[perm[pos1]] as i32;
    let c11 = ct[perm[pos1 + 1]] as i32;

    // A = C * P^{-1} (mod 26)
    let pi = &basis.p_inv;
    let a00 = (c00 * pi[0][0] + c01 * pi[1][0]) % 26;
    let a01 = (c00 * pi[0][1] + c01 * pi[1][1]) % 26;
    let a10 = (c10 * pi[0][0] + c11 * pi[1][0]) % 26;
    let a11 = (c10 * pi[0][1] + c11 * pi[1][1]) % 26;

    // Require A to be invertible mod 26
    let det_a = ((a00 * a11 - a01 * a10) % 26 + 26) % 26;
    if INV26[det_a as usize] == 0 {
        return (0, [[0; 2]; 2]);
    }

    let mut matched = 0u8;
    for k in 0..11 {
        let p = basis.pair_pos[k];
        let (x, y) = basis.pt_pairs[k];
        let pred0 = (a00 * x + a01 * y) % 26;
        let pred1 = (a10 * x + a11 * y) % 26;
        if pred0 == ct[perm[p]] as i32 {
            matched += 1;
        }
        if pred1 == ct[perm[p + 1]] as i32 {
            matched += 1;
        }
    }
    (matched, [[a00, a01], [a10, a11]])
}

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

pub fn run_hill_trans_sa(threads: usize, steps_per_restart: usize, restarts_per_thread: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let bases = Arc::new([
        build_hill_basis(&data, false, false),
        build_hill_basis(&data, false, true),
        build_hill_basis(&data, true, false),
        build_hill_basis(&data, true, true),
    ]);
    let total_evals = Arc::new(AtomicU64::new(0));
    let global_best = Arc::new(Mutex::new((0u8, String::new())));

    let specs: Vec<(usize, usize)> = vec![
        (7, 0), (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0),
        (5, 6), (5, 7), (6, 7), (7, 7), (7, 8), (8, 8), (8, 9), (9, 10), (10, 11),
    ];
    let specs = Arc::new(specs);

    println!("========================================================================");
    println!("[Mode 4: Hill 2x2 (Extra-'L' HILL Clue) x Wide/Double Columnar Parallel SA]");
    println!(
        "  Threads={} | Specs={} | Restarts/thread={} | Steps/restart={}",
        threads,
        specs.len(),
        restarts_per_thread,
        steps_per_restart
    );

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let bases = Arc::clone(&bases);
            let specs = Arc::clone(&specs);
            let total_evals = Arc::clone(&total_evals);
            let global_best = Arc::clone(&global_best);

            s.spawn(move || {
                let mut rng = Rng::new(0x4111_2222_0000_0004u64 ^ ((tid as u64) << 32));
                let mut p1 = [0usize; N];
                let mut p2 = [0usize; N];
                let mut pc = [0usize; N];
                let mut perm = [0usize; N];
                let mut local_evals = 0u64;

                let eval_all_4 = |perm: &[usize; N]| -> (u8, usize, [[i32; 2]; 2]) {
                    let mut best = 0u8;
                    let mut best_bi = 0usize;
                    let mut best_a = [[0i32; 2]; 2];
                    for bi in 0..4 {
                        let ct = if bi < 2 { &data.ct_std } else { &data.ct_kry };
                        let (sc, a) = score_hill_2x2(ct, perm, &bases[bi]);
                        if sc > best {
                            best = sc;
                            best_bi = bi;
                            best_a = a;
                        }
                    }
                    (best, best_bi, best_a)
                };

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
                            if invert { invert_perm(p1, out); } else { *out = *p1; }
                        } else {
                            columnar_perm(o2, p2);
                            compose_perm(p1, p2, pc);
                            if invert { invert_perm(pc, out); } else { *out = *pc; }
                        }
                    };

                    build(&ord1, &ord2, &mut p1, &mut p2, &mut pc, &mut perm);
                    let (mut cur_sc, _, _) = eval_all_4(&perm);
                    local_evals += 1;

                    for step in 0..steps_per_restart {
                        let temp = 1.4 * (0.05f64 / 1.4).powf((step as f64) / (steps_per_restart as f64));
                        let mut_second = w2 > 0 && rng.gen_range(2) == 1;
                        let (i, j) = if mut_second {
                            let a = rng.gen_range(w2);
                            let mut b = rng.gen_range(w2);
                            while b == a { b = rng.gen_range(w2); }
                            ord2.swap(a, b);
                            (a, b)
                        } else {
                            let a = rng.gen_range(w1);
                            let mut b = rng.gen_range(w1);
                            while b == a { b = rng.gen_range(w1); }
                            ord1.swap(a, b);
                            (a, b)
                        };

                        build(&ord1, &ord2, &mut p1, &mut p2, &mut pc, &mut perm);
                        let (sc, bi, mat_a) = eval_all_4(&perm);
                        local_evals += 1;

                        let delta = (sc as f64) - (cur_sc as f64);
                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_sc = sc;
                            if sc >= 14 {
                                let mut gb = global_best.lock().unwrap();
                                if sc > gb.0 {
                                    let bname = ["STD/even", "STD/odd", "KRY/even", "KRY/odd"][bi];
                                    *gb = (
                                        sc,
                                        format!(
                                            "Hill2x2({}) A={:?} Col({},{}) inv={} o1={:?} o2={:?}",
                                            bname, mat_a, w1, w2, invert, ord1, ord2
                                        ),
                                    );
                                }
                            }
                        } else {
                            if mut_second { ord2.swap(i, j); } else { ord1.swap(i, j); }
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
    println!(
        "  Done in {:.2}s | Perm evals: {} ({:.0}/s) | Hill evals: {}",
        secs,
        evals,
        (evals as f64) / secs.max(1e-6),
        evals * 4
    );
    println!("  Best: {}/22 | {}", gb.0, gb.1);
}
