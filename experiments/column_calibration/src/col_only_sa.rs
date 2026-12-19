//! Documented Column-Only Adaptation of Mode 9 (`english_guided_sa.rs`).
//!
//! Differences from upstream `experiments/goal_lab/k4_rust_lab/src/english_guided_sa.rs`:
//! 1. Restricted strictly to double-columnar + periodic substitution (no Weltzeituhr-24 / world clock,
//!    no single-columnar widths). Preserves the four planted width pairs:
//!    (7, 8), (8, 9), (9, 10), (10, 11).
//! 2. Explicitly enumerates all 768 relevant parameter schedules:
//!      4 width pairs x 2 alphabets (STD/KRY) x 3 modes (Vig/Beau/Var)
//!      x 8 periods (5..=12) x 2 sub orders (Tr->Sub / Sub->Tr) x 2 invert flags = 768.
//! 3. Decouples thread count from parameter coverage and RNG streams:
//!    each (schedule_id, restart_idx) pair has a deterministic seed derived from
//!    (base_seed, schedule_id, restart_idx), and reductions use deterministic tie-breaking.
//!    Thread count is hard-capped at <= 3 logical cores and only controls wall-clock speed.
//! 4. Preserves the exact upstream `eval_full_english`, `columnar_perm`, SA energy
//!    `4.0 * sc + 12.0 * (bg + 8.5) + 160.0 * ioc`, temperature schedule
//!    `4.0 * (0.08 / 4.0)^(step / steps)`, move operator, and original column gate
//!    `sc >= 21 && (bg > -6.3 || ioc > 0.052)`.
//! 5. Observation-only reporting of unexposed-73-letter English metrics (`bg73`, `ioc73`, `eng73`)
//!    on the top raw candidate and top originally-gated candidate.

mod common;

use crate::common::{compute_bigram_score, compute_ioc, K4Data, Rng, CRIB_POS, N};
use std::env;
use std::io::{self, BufRead};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const WIDTH_PAIRS: [(usize, usize); 4] = [(7, 8), (8, 9), (9, 10), (10, 11)];
const NUM_SCHEDULES: usize = 4 * 2 * 3 * 8 * 2 * 2; // 768
const MAX_THREADS: usize = 3;

/// Exact 73 unexposed plaintext positions: [0..21), [34..63), [74..97).
const UNEXPOSED_POS: [usize; 73] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 62,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96,
];

/// Exact 70 within-segment unexposed bigram start positions (both i and i+1 are unexposed).
const UNEXPOSED_BG_START: [usize; 70] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
];

#[derive(Clone, Copy)]
struct Schedule {
    id: usize,
    w1: usize,
    w2: usize,
    use_kry: bool,
    mode: u8,
    p: usize,
    sub_on_ct: bool,
    invert: bool,
}

fn enumerate_schedules() -> Vec<Schedule> {
    let mut out = Vec::with_capacity(NUM_SCHEDULES);
    let mut id = 0usize;
    for &(w1, w2) in &WIDTH_PAIRS {
        for &use_kry in &[false, true] {
            for mode in 0u8..3u8 {
                for p in 5usize..=12usize {
                    for &sub_on_ct in &[false, true] {
                        for &invert in &[false, true] {
                            out.push(Schedule {
                                id,
                                w1,
                                w2,
                                use_kry,
                                mode,
                                p,
                                sub_on_ct,
                                invert,
                            });
                            id += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(out.len(), NUM_SCHEDULES);
    out
}

/// Exact upstream `eval_full_english` from `english_guided_sa.rs`.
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
) -> (u8, u8, f64, f32) {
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
    let mut crib_sc = 0u8;
    let mut cv_hits = 0u8;
    for r in 0..p {
        let mut counts = [0u8; 26];
        let mut ene_counts = [0u8; 26];
        let mut has_ene = false;
        let mut best_v = 0u8;
        let mut best_c = 0u8;
        for i in 0..24 {
            if k_idx[i] == r {
                let v = k_req[i] as usize;
                counts[v] += 1;
                if counts[v] > best_c {
                    best_c = counts[v];
                    best_v = v as u8;
                }
                if i < 13 {
                    ene_counts[v] += 1;
                    has_ene = true;
                }
            }
        }
        key[r] = best_v;
        crib_sc += best_c;
        if has_ene {
            let mut ev = 0u8;
            let mut ec = 0u8;
            for v in 0..26 {
                if ene_counts[v] > ec {
                    ec = ene_counts[v];
                    ev = v as u8;
                }
            }
            for i in 13..24 {
                if k_idx[i] == r && k_req[i] == ev {
                    cv_hits += 1;
                }
            }
        }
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

    let ioc = compute_ioc(pt_out);
    let bg = compute_bigram_score(pt_out, bigram);
    (crib_sc, cv_hits, ioc, bg)
}

/// Exact upstream `columnar_perm` from `english_guided_sa.rs`.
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
fn build_double_col(
    o1: &[usize],
    o2: &[usize],
    invert: bool,
    p1: &mut [usize; N],
    p2: &mut [usize; N],
    pc: &mut [usize; N],
    out: &mut [usize; N],
) {
    columnar_perm(o1, p1);
    columnar_perm(o2, p2);
    for i in 0..N {
        pc[i] = p1[p2[i]];
    }
    if invert {
        for i in 0..N {
            out[pc[i]] = i;
        }
    } else {
        *out = *pc;
    }
}

/// Compute unexposed-73-letter IoC, 70-bigram mean log-score, and composite English score.
fn compute_unexposed73_metrics(pt: &[u8; N], bigram: &[[f32; 26]; 26]) -> (f64, f64, f64) {
    let mut cnt = [0u32; 26];
    for &pos in &UNEXPOSED_POS {
        cnt[pt[pos] as usize] += 1;
    }
    let mut num = 0u32;
    for &c in &cnt {
        num += c * c.saturating_sub(1);
    }
    let ioc73 = (num as f64) / ((73 * 72) as f64);

    let mut bg_sum = 0.0f64;
    for &pos in &UNEXPOSED_BG_START {
        bg_sum += bigram[pt[pos] as usize][pt[pos + 1] as usize] as f64;
    }
    let bg73 = bg_sum / 70.0;
    let eng73 = 12.0 * (bg73 + 8.5) + 160.0 * ioc73;
    (ioc73, bg73, eng73)
}

fn pt_to_string(arr: &[u8; N]) -> String {
    let mut s = String::with_capacity(N);
    for &v in arr {
        s.push((b'A' + v) as char);
    }
    s
}

#[derive(Clone)]
struct Candidate {
    valid: bool,
    energy: f64,
    score: u8,
    cv: u8,
    ioc: f64,
    bg: f32,
    schedule_id: usize,
    restart_idx: usize,
    pt: [u8; N],
}

impl Candidate {
    fn empty() -> Self {
        Self {
            valid: false,
            energy: f64::NEG_INFINITY,
            score: 0,
            cv: 0,
            ioc: 0.0,
            bg: -99.0,
            schedule_id: usize::MAX,
            restart_idx: usize::MAX,
            pt: [0u8; N],
        }
    }

    #[inline(always)]
    fn is_better_than(&self, other: &Self) -> bool {
        if !self.valid {
            return false;
        }
        if !other.valid {
            return true;
        }
        if self.energy != other.energy {
            return self.energy > other.energy;
        }
        if self.schedule_id != other.schedule_id {
            return self.schedule_id < other.schedule_id;
        }
        if self.restart_idx != other.restart_idx {
            return self.restart_idx < other.restart_idx;
        }
        self.pt < other.pt
    }
}

fn schedule_desc(s: &Schedule) -> String {
    format!(
        "Col({},{}) inv={} {}/{}/p={}/{}",
        s.w1,
        s.w2,
        s.invert,
        if s.use_kry { "KRY" } else { "STD" },
        ["vig", "beau", "var"][s.mode as usize],
        s.p,
        if s.sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }
    )
}

fn parse_u8_az(s: &str, expected_len: usize) -> Vec<u8> {
    let b = s.as_bytes();
    assert_eq!(b.len(), expected_len, "Unexpected length {}", b.len());
    b.iter()
        .map(|&ch| {
            assert!(ch >= b'A' && ch <= b'Z', "Non A-Z byte {}", ch);
            ch - b'A'
        })
        .collect()
}

fn run_score_only(data: &K4Data) {
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let pt_str = parts.next().unwrap();
        let crib_str = parts.next().unwrap();
        let pt_vec = parse_u8_az(pt_str, N);
        let crib_vec = parse_u8_az(crib_str, 24);
        let mut pt = [0u8; N];
        pt.copy_from_slice(&pt_vec);
        let sc = CRIB_POS
            .iter()
            .enumerate()
            .filter(|&(j, &pos)| pt[pos] == crib_vec[j])
            .count();
        let ioc97 = compute_ioc(&pt);
        let bg97 = compute_bigram_score(&pt, &data.bigram) as f64;
        let energy97 = 4.0 * (sc as f64) + 12.0 * (bg97 + 8.5) + 160.0 * ioc97;
        let (ioc73, bg73, eng73) = compute_unexposed73_metrics(&pt, &data.bigram);
        println!(
            "{} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8}",
            sc, bg97, ioc97, energy97, bg73, ioc73, eng73
        );
    }
}

fn run_search(
    ct_str: &str,
    crib_str: &str,
    threads: usize,
    steps_per_restart: usize,
    restarts_per_schedule: usize,
    base_seed: u64,
) {
    assert!(
        threads >= 1 && threads <= MAX_THREADS,
        "threads must be in 1..={}",
        MAX_THREADS
    );
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let ct_std_vec = parse_u8_az(ct_str, N);
    let crib_std_vec = parse_u8_az(crib_str, 24);

    let mut ct_std = [0u8; N];
    let mut ct_kry = [0u8; N];
    for i in 0..N {
        ct_std[i] = ct_std_vec[i];
        ct_kry[i] = data.std_to_kry[ct_std[i] as usize];
    }
    let mut pt_std = [0u8; 24];
    let mut pt_kry = [0u8; 24];
    for i in 0..24 {
        pt_std[i] = crib_std_vec[i];
        pt_kry[i] = data.std_to_kry[pt_std[i] as usize];
    }

    let schedules = Arc::new(enumerate_schedules());
    let total_units = NUM_SCHEDULES * restarts_per_schedule;
    let next_unit = Arc::new(AtomicUsize::new(0));
    let total_evals = Arc::new(AtomicU64::new(0));
    let global_raw = Arc::new(Mutex::new(Candidate::empty()));
    let global_gated = Arc::new(Mutex::new(Candidate::empty()));

    // Precompute temperature lookup table (identical formula to upstream)
    let temps: Arc<Vec<f64>> = Arc::new(
        (0..steps_per_restart)
            .map(|step| 4.0 * (0.08f64 / 4.0).powf((step as f64) / (steps_per_restart as f64)))
            .collect(),
    );

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let schedules = Arc::clone(&schedules);
            let next_unit = Arc::clone(&next_unit);
            let total_evals = Arc::clone(&total_evals);
            let global_raw = Arc::clone(&global_raw);
            let global_gated = Arc::clone(&global_gated);
            let temps = Arc::clone(&temps);

            s.spawn(move || {
                let mut perm = [0usize; N];
                let mut p1 = [0usize; N];
                let mut p2 = [0usize; N];
                let mut pc = [0usize; N];
                let mut pt_buf = [0u8; N];
                let mut local_evals = 0u64;
                let mut local_raw = Candidate::empty();
                let mut local_gated = Candidate::empty();

                loop {
                    let unit = next_unit.fetch_add(1, Ordering::Relaxed);
                    if unit >= total_units {
                        break;
                    }
                    let sched_id = unit % NUM_SCHEDULES;
                    let restart_idx = unit / NUM_SCHEDULES;
                    let sched = schedules[sched_id];

                    // Deterministic schedule-and-restart-indexed seed (invariant to thread count)
                    let seed = base_seed
                        ^ (sched_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (restart_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let mut rng = Rng::new(seed);

                    let ct = if sched.use_kry { &ct_kry } else { &ct_std };
                    let pt_crib = if sched.use_kry { &pt_kry } else { &pt_std };

                    let mut ord1: Vec<usize> = (0..sched.w1).collect();
                    rng.shuffle(&mut ord1);
                    let mut ord2: Vec<usize> = (0..sched.w2).collect();
                    rng.shuffle(&mut ord2);

                    build_double_col(&ord1, &ord2, sched.invert, &mut p1, &mut p2, &mut pc, &mut perm);
                    let (sc, cv, ioc, bg) = eval_full_english(
                        ct,
                        pt_crib,
                        &data.kry_to_std,
                        &data.bigram,
                        &perm,
                        sched.use_kry,
                        sched.mode,
                        sched.p,
                        sched.sub_on_ct,
                        &mut pt_buf,
                    );
                    local_evals += 1;
                    let mut cur_e = 4.0 * (sc as f64) + 12.0 * ((bg as f64) + 8.5) + 160.0 * ioc;

                    let init_cand = Candidate {
                        valid: true,
                        energy: cur_e,
                        score: sc,
                        cv,
                        ioc,
                        bg,
                        schedule_id: sched_id,
                        restart_idx,
                        pt: pt_buf,
                    };
                    if init_cand.is_better_than(&local_raw) {
                        local_raw = init_cand;
                    }

                    for step in 0..steps_per_restart {
                        let temp = temps[step];
                        let mut_2 = rng.gen_range(2) == 1;
                        let (a, b) = if mut_2 {
                            let i = rng.gen_range(sched.w2);
                            let mut j = rng.gen_range(sched.w2);
                            while j == i {
                                j = rng.gen_range(sched.w2);
                            }
                            ord2.swap(i, j);
                            (i, j)
                        } else {
                            let i = rng.gen_range(sched.w1);
                            let mut j = rng.gen_range(sched.w1);
                            while j == i {
                                j = rng.gen_range(sched.w1);
                            }
                            ord1.swap(i, j);
                            (i, j)
                        };

                        build_double_col(&ord1, &ord2, sched.invert, &mut p1, &mut p2, &mut pc, &mut perm);
                        let (sc2, cv2, ioc2, bg2) = eval_full_english(
                            ct,
                            pt_crib,
                            &data.kry_to_std,
                            &data.bigram,
                            &perm,
                            sched.use_kry,
                            sched.mode,
                            sched.p,
                            sched.sub_on_ct,
                            &mut pt_buf,
                        );
                        local_evals += 1;
                        let e2 = 4.0 * (sc2 as f64) + 12.0 * ((bg2 as f64) + 8.5) + 160.0 * ioc2;

                        if e2 >= local_raw.energy || !local_raw.valid {
                            let cand = Candidate {
                                valid: true,
                                energy: e2,
                                score: sc2,
                                cv: cv2,
                                ioc: ioc2,
                                bg: bg2,
                                schedule_id: sched_id,
                                restart_idx,
                                pt: pt_buf,
                            };
                            if cand.is_better_than(&local_raw) {
                                local_raw = cand;
                            }
                        }

                        let delta = e2 - cur_e;
                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_e = e2;
                            // Exact original Mode 9 column acceptance gate (line 380)
                            if sc2 >= 21 && (bg2 > -6.3 || ioc2 > 0.052) {
                                if e2 >= local_gated.energy || !local_gated.valid {
                                    let cand = Candidate {
                                        valid: true,
                                        energy: e2,
                                        score: sc2,
                                        cv: cv2,
                                        ioc: ioc2,
                                        bg: bg2,
                                        schedule_id: sched_id,
                                        restart_idx,
                                        pt: pt_buf,
                                    };
                                    if cand.is_better_than(&local_gated) {
                                        local_gated = cand;
                                    }
                                }
                            }
                        } else if mut_2 {
                            ord2.swap(a, b);
                        } else {
                            ord1.swap(a, b);
                        }
                    }
                }

                total_evals.fetch_add(local_evals, Ordering::Relaxed);
                {
                    let mut gr = global_raw.lock().unwrap();
                    if local_raw.is_better_than(&gr) {
                        *gr = local_raw;
                    }
                }
                {
                    let mut gg = global_gated.lock().unwrap();
                    if local_gated.is_better_than(&gg) {
                        *gg = local_gated;
                    }
                }
            });
        }
    });

    let evals = total_evals.load(Ordering::Relaxed);
    let secs = t0.elapsed().as_secs_f64();
    let expected_evals = (total_units as u64) * ((steps_per_restart + 1) as u64);
    assert_eq!(evals, expected_evals);

    let raw = global_raw.lock().unwrap();
    let gated = global_gated.lock().unwrap();
    assert!(raw.valid);

    let (raw_ioc73, raw_bg73, raw_eng73) = compute_unexposed73_metrics(&raw.pt, &data.bigram);
    let raw_desc = schedule_desc(&schedules[raw.schedule_id]);
    let raw_pt_str = pt_to_string(&raw.pt);

    let (gated_flag, g_sc, g_cv, g_ioc97, g_bg97, g_e97, g_ioc73, g_bg73, g_eng73, g_sched, g_desc, g_pt) =
        if gated.valid {
            let (gi73, gb73, ge73) = compute_unexposed73_metrics(&gated.pt, &data.bigram);
            (
                1u8,
                gated.score,
                gated.cv,
                gated.ioc,
                gated.bg as f64,
                gated.energy,
                gi73,
                gb73,
                ge73,
                gated.schedule_id as i64,
                schedule_desc(&schedules[gated.schedule_id]),
                pt_to_string(&gated.pt),
            )
        } else {
            (0u8, 0, 0, 0.0, -99.0, -1e9, 0.0, -99.0, -1e9, -1, String::from("none"), String::new())
        };

    // Single machine-readable JSON line
    println!(
        "{{\"evals\":{},\"secs\":{:.4},\"threads\":{},\"schedules\":{},\"restarts_per_schedule\":{},\"steps_per_restart\":{},\"base_seed\":{},\"raw\":{{\"score\":{},\"cv\":{},\"ioc97\":{:.8},\"bg97\":{:.8},\"energy97\":{:.8},\"ioc73\":{:.8},\"bg73\":{:.8},\"eng73\":{:.8},\"schedule_id\":{},\"desc\":\"{}\",\"pt\":\"{}\"}},\"orig_gated\":{{\"accepted\":{},\"score\":{},\"cv\":{},\"ioc97\":{:.8},\"bg97\":{:.8},\"energy97\":{:.8},\"ioc73\":{:.8},\"bg73\":{:.8},\"eng73\":{:.8},\"schedule_id\":{},\"desc\":\"{}\",\"pt\":\"{}\"}}}}",
        evals,
        secs,
        threads,
        NUM_SCHEDULES,
        restarts_per_schedule,
        steps_per_restart,
        base_seed,
        raw.score,
        raw.cv,
        raw.ioc,
        raw.bg as f64,
        raw.energy,
        raw_ioc73,
        raw_bg73,
        raw_eng73,
        raw.schedule_id,
        raw_desc,
        raw_pt_str,
        gated_flag == 1,
        g_sc,
        g_cv,
        g_ioc97,
        g_bg97,
        g_e97,
        g_ioc73,
        g_bg73,
        g_eng73,
        g_sched,
        g_desc,
        g_pt
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() == 2 && args[1] == "--score-only" {
        let data = K4Data::new();
        run_score_only(&data);
        return;
    }
    if args.len() != 7 {
        eprintln!(
            "Usage:\n  {} --score-only\n  {} <ct97> <crib24> <threads:1..=3> <steps_per_restart> <restarts_per_schedule> <base_seed_u64>",
            args[0], args[0]
        );
        std::process::exit(2);
    }
    let ct = &args[1];
    let crib = &args[2];
    let threads: usize = args[3].parse().expect("invalid threads");
    let steps: usize = args[4].parse().expect("invalid steps");
    let restarts: usize = args[5].parse().expect("invalid restarts");
    let base_seed: u64 = args[6].parse().expect("invalid base_seed");
    run_search(ct, crib, threads, steps, restarts, base_seed);
}
