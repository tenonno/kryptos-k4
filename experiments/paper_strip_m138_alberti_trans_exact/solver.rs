//! H301: Exact Zero-False-Negative Verification of Paper-Strip Frame Ciphers (M-138-A / M-94 / Bazeries),
//!       Alberti Sliding Disks / Paper Strips (Periodic, CT-Triggered, PT-Triggered, & All 26! Inner Wheels),
//!       and Non-Reflector Hebern 1-Rotor (All 26! Wirings) x 105,982-Route Transposition Bank:
//!   - Part A1: Unconstrained 64-Strip Box (`STD`, `KRYPTOS`, reverses, 30 STD-keyed + 30 KRY-keyed strips),
//!              Fixed Offset `d in 1..=25`, Frame Width `B = 2..=12`, Both Orders (`Strip->Trans` & `Trans->Strip`),
//!              exact `u64` bitmask + Hall Bipartite Matching (`distinct strips`) + `BC -> ENE` blind holdout (`B=2..=6`).
//!   - Part A2: Historical US Army M-138-A / M-94 Keyed Strip-Order Frame (`B in {10,12,15,20,24,25,26,28,30}`)
//!              across 64 keyworded strip-loading sequences, allowing INDEPENDENT per-block reading column
//!              re-alignment `(d_0, d_1, d_2, ...) in {1..=25}^K` x 105,982 routes x Both Orders!
//!   - Part B1: Periodic Alberti Sliding Disk / Strip (`k = 1..=20`, `step = 1..=25`):
//!              * ALL `26!` Arbitrary Unknown Inner Wheels (`A_out in {STD, KRYPTOS}`, `2` signs) x 105,982 routes x Both Orders!
//!              * Concrete `8 x 8 = 64` keyworded `(A_out, A_in)` pairs (`phase = 0..k-1`, `r0 = 0..25`) x 105,982 routes (`Sub->Trans`).
//!   - Part B2: Triggered Sliding Strip / Alberti Disk (`31` letter/marker trigger sets x `pre/post` stepping x `step = 1..=25`):
//!              * `Trans -> Alberti` CT-Triggered over ALL `26!` Arbitrary Inner Wheels (`A_out in {STD, KRYPTOS}`, `2` signs) x 105,982 routes!
//!              * `Alberti -> Trans` PT-Triggered over ALL `26^73` Unknown Plaintexts (`{STD, KRY, PALIMPSEST, ABSCISSA}^2` pairs) x 105,982 routes!
//!   - Part C:  Non-Reflector Hebern 1-Rotor over ALL `26!` Arbitrary Rotor Wirings (`{STD, KRYPTOS}` stators, `step = 1..=25`)
//!              x 105,982 routes x Both Orders!

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];
const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];
const M138_WIDTHS: [usize; 9] = [10, 12, 15, 20, 24, 25, 26, 28, 30];

#[derive(Clone)]
struct LmModels {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl LmModels {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("Failed to read LM");
        let nums: Vec<f64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 26 + 676);
        let mut log_pi = [0.0; 26];
        let mut log_t = [[0.0; 26]; 26];
        log_pi.copy_from_slice(&nums[0..26]);
        for i in 0..26 {
            log_t[i].copy_from_slice(&nums[(26 + i * 26)..(26 + (i + 1) * 26)]);
        }
        Self { log_pi, log_t }
    }

    #[inline(always)]
    fn score_unk73(&self, pt: &[u8; N]) -> f64 {
        let mut s = 0.0f64;
        for &(st, en) in &UNK_SEGS {
            let mut prev = pt[st] as usize;
            s += self.log_pi[prev];
            for u in (st + 1)..en {
                let cur = pt[u] as usize;
                s += self.log_t[prev][cur];
                prev = cur;
            }
        }
        s
    }
}

#[derive(Clone)]
struct StripAlpha {
    name: String,
    to_char: [u8; 26],
    to_idx: [u8; 26],
    // `enc[p][d]` = `to_char[(to_idx[p] + d) % 26]`
    enc: [[u8; 26]; 26],
    // `dec[c][d]` = `to_char[(to_idx[c] + 26 - d) % 26]`
    dec: [[u8; 26]; 26],
}

impl StripAlpha {
    fn new(name: String, s: &str) -> Self {
        let b = s.as_bytes();
        assert_eq!(b.len(), 26);
        let mut to_char = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for i in 0..26 {
            let v = b[i] - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        let mut enc = [[0u8; 26]; 26];
        let mut dec = [[0u8; 26]; 26];
        for ch in 0..26 {
            let idx = to_idx[ch] as usize;
            for d in 0..26 {
                enc[ch][d] = to_char[(idx + d) % 26];
                dec[ch][d] = to_char[(idx + 26 - d) % 26];
            }
        }
        Self { name, to_char, to_idx, enc, dec }
    }
}

/// Exact polynomial-time augmenting-path bipartite matching on `b <= 12` slots into `64` strips!
/// Guaranteed O(b^2) worst-case (never exponential on Hall violations!), 100% exact.
fn match_distinct_strips(b: usize, masks: &[u64; 12]) -> Option<[usize; 12]> {
    for i in 0..b {
        if masks[i] == 0 { return None; }
    }
    let mut strip_owner = [255u8; 64];
    let mut slot_strip = [0usize; 12];

    fn aug(r: usize, masks: &[u64; 12], vis_slots: &mut u32, vis_strips: &mut u64, strip_owner: &mut [u8; 64], slot_strip: &mut [usize; 12]) -> bool {
        *vis_slots |= 1u32 << r;
        let mut avail = masks[r] & !(*vis_strips);
        // Fast pass: try any completely free strip first!
        while avail != 0 {
            let s = avail.trailing_zeros() as usize;
            avail &= avail - 1;
            if strip_owner[s] == 255 {
                strip_owner[s] = r as u8;
                slot_strip[r] = s;
                return true;
            }
        }
        // Augmenting pass: try reassigning already-owned strips
        let mut avail2 = masks[r] & !(*vis_strips);
        while avail2 != 0 {
            let s = avail2.trailing_zeros() as usize;
            avail2 &= avail2 - 1;
            *vis_strips |= 1u64 << s;
            let prev_r = strip_owner[s] as usize;
            if ((*vis_slots >> prev_r) & 1) == 0 && aug(prev_r, masks, vis_slots, vis_strips, strip_owner, slot_strip) {
                strip_owner[s] = r as u8;
                slot_strip[r] = s;
                return true;
            }
        }
        false
    }

    for r in 0..b {
        let mut vs = 0u32;
        let mut vst = 0u64;
        if !aug(r, masks, &mut vs, &mut vst, &mut strip_owner, &mut slot_strip) {
            return None;
        }
    }
    Some(slot_strip)
}

/// Check if `(x[0..24] -> y[0..24])` on `0..25` is a valid partial bijection in `S_26`,
/// and if so return an `S_26` completion `map_x_to_y: [u8; 26]`!
#[inline(always)]
fn check_bijection_24(xs: &[u8; 24], ys: &[u8; 24]) -> bool {
    let mut x2y = [255u8; 26];
    let mut used_y = 0u32;
    for i in 0..24 {
        let x = xs[i] as usize;
        let y = ys[i];
        let prev = x2y[x];
        if prev == 255 {
            if (used_y & (1u32 << y)) != 0 { return false; }
            x2y[x] = y;
            used_y |= 1u32 << y;
        } else if prev != y {
            return false;
        }
    }
    true
}

fn complete_bijection_24(xs: &[u8; 24], ys: &[u8; 24]) -> [u8; 26] {
    let mut x2y = [255u8; 26];
    let mut used_y = 0u32;
    for i in 0..24 {
        let x = xs[i] as usize;
        let y = ys[i];
        x2y[x] = y;
        used_y |= 1u32 << y;
    }
    let mut rem = ((1u32 << 26) - 1) & !used_y;
    for x in 0..26 {
        if x2y[x] == 255 {
            let y = rem.trailing_zeros() as u8;
            rem &= rem - 1;
            x2y[x] = y;
        }
    }
    x2y
}

#[inline(always)]
fn pack_diffs_13(vals: &[u8; 13]) -> u64 {
    let v0 = vals[0];
    let mut sig = 0u64;
    for i in 1..13 {
        let d = (vals[i] + 26 - v0) % 26;
        sig |= (d as u64) << ((i - 1) * 5);
    }
    sig
}

#[inline(always)]
fn pack_diffs_11(vals: &[u8; 11]) -> u64 {
    let v0 = vals[0];
    let mut sig = 0u64;
    for i in 1..11 {
        let d = (vals[i] + 26 - v0) % 26;
        sig |= (d as u64) << ((i - 1) * 5);
    }
    sig
}

#[derive(Clone)]
struct HitWitness {
    family: &'static str,
    desc: String,
    ene_hits: usize,
    bc_hits: usize,
    unk_ll: f64,
    pt: [u8; N],
}

impl HitWitness {
    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        format!(
            "{{\"family\":\"{}\",\"desc\":\"{}\",\"ene_hits\":{},\"bc_hits\":{},\"unk_ll\":{:.6},\"pt\":\"{}\"}}",
            self.family, self.desc, self.ene_hits, self.bc_hits, self.unk_ll, pt_s
        )
    }
}

#[derive(Clone)]
struct JobSummary {
    id: String,
    a1_fixed_m138_b2_12: [u64; 11],       // B = 2..=12 distinct-strip hits across 105,982 routes x both orders
    a1_holdout_b2_6_bc_hits: u64,
    a1_holdout_b2_6_best_ene: usize,
    a2_realigned_m138_9widths: [u64; 9],  // B in {10,12,15,20,24,25,26,28,30} per-block independent offset hits
    b1_alberti_per_26fact_hits: u64,      // Periodic Alberti x All 26! inner wheels x 105,982 routes x both orders
    b1_alberti_per_64pair_ph_hits: u64,   // Periodic Alberti x 64 concrete pairs x all phases x 105,982 routes
    b2_alberti_ct_trig_26fact_hits: u64,  // CT-Triggered Alberti (31 triggers) x All 26! inner wheels x 105,982 routes
    b2_alberti_pt_trig_hits: u64,         // PT-Triggered Alberti (31 triggers, all 26^73 PTs) x 105,982 routes
    c_hebern_1rotor_26fact_hits: u64,     // Hebern 1-Rotor All 26! wirings x 105,982 routes x both orders
    best_a: Option<HitWitness>,
    best_b: Option<HitWitness>,
    best_c: Option<HitWitness>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a1_fixed_m138_b2_12: [0; 11],
            a1_holdout_b2_6_bc_hits: 0,
            a1_holdout_b2_6_best_ene: 0,
            a2_realigned_m138_9widths: [0; 9],
            b1_alberti_per_26fact_hits: 0,
            b1_alberti_per_64pair_ph_hits: 0,
            b2_alberti_ct_trig_26fact_hits: 0,
            b2_alberti_pt_trig_hits: 0,
            c_hebern_1rotor_26fact_hits: 0,
            best_a: None,
            best_b: None,
            best_c: None,
        }
    }

    fn to_json(&self) -> String {
        let f_opt = |w: &Option<HitWitness>| w.as_ref().map_or("null".to_string(), |x| x.to_json());
        let a1_s: Vec<String> = self.a1_fixed_m138_b2_12.iter().map(|v| v.to_string()).collect();
        let a2_s: Vec<String> = self.a2_realigned_m138_9widths.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"id\":\"{}\",\"a1_fixed_m138_b2_12\":[{}],\"a1_holdout_b2_6_bc_hits\":{},\"a1_holdout_b2_6_best_ene\":{},\"a2_realigned_m138_9widths\":[{}],\"b1_alberti_per_26fact_hits\":{},\"b1_alberti_per_64pair_ph_hits\":{},\"b2_alberti_ct_trig_26fact_hits\":{},\"b2_alberti_pt_trig_hits\":{},\"c_hebern_1rotor_26fact_hits\":{},\"best_a\":{},\"best_b\":{},\"best_c\":{}}}",
            self.id,
            a1_s.join(","),
            self.a1_holdout_b2_6_bc_hits,
            self.a1_holdout_b2_6_best_ene,
            a2_s.join(","),
            self.b1_alberti_per_26fact_hits,
            self.b1_alberti_per_64pair_ph_hits,
            self.b2_alberti_ct_trig_26fact_hits,
            self.b2_alberti_pt_trig_hits,
            self.c_hebern_1rotor_26fact_hits,
            f_opt(&self.best_a),
            f_opt(&self.best_b),
            f_opt(&self.best_c),
        )
    }
}

// Precomputed PT-Triggered Alberti signature entry (`Alberti -> Trans`)
#[derive(Clone, Copy)]
struct PtTrigSig {
    ene_sig: u64,
    bc_sig: u64,
    out_id: u8,
    sign_mode: u8, // 0 = `+` (`c_in = p_out + s`), 1 = `-` (`c_in = -p_out + s`)
    trig_id: u8,
    post_step: u8, // 0 = pre-step on PT[u], 1 = post-step on PT[u-1]
    step: u8,
    ene_base0: u8,
    bc_base0: u8,
    ene_end_steps: u8, // total steps triggered across `21..34` entering `34`
}

// Precomputed Periodic-Phase Alberti signature (`Alberti -> Trans`, `k=1..=20, ph=0..k, step=1..=25`)
#[derive(Clone, Copy)]
struct PerPhaseSig {
    ene_sig: u64,
    bc_sig: u64,
    diff_63_21: u8, // required `(v_bc[0] - v_ene[0]) mod 26`
    out_id: u8,
    sign_mode: u8,
    k: u8,
    ph: u8,
    step: u8,
    s21: u8,
}

fn build_31_triggers(kry: &StripAlpha) -> Vec<(String, u32)> {
    let mut out = Vec::with_capacity(31);
    for c in 0..26u8 {
        out.push((format!("ch_{}", (b'A' + c) as char), 1u32 << c));
    }
    let mask_of = |s: &str| -> u32 {
        s.bytes().fold(0u32, |acc, b| acc | (1u32 << (b - b'A')))
    };
    out.push(("AEIOU".to_string(), mask_of("AEIOU")));
    out.push(("KRYPTOS".to_string(), mask_of("KRYPTOS")));
    out.push(("YAR".to_string(), mask_of("YAR")));
    out.push(("YARL".to_string(), mask_of("YARL")));
    out.push(("QUAE".to_string(), mask_of("QUAE")));
    let _ = kry;
    assert_eq!(out.len(), 31);
    out
}

fn run_startup_oracles(strips: &[StripAlpha], strip_mask: &[[[u64; 26]; 26]; 26]) -> usize {
    let mut checks = 0usize;

    // Oracle 1: `match_distinct_strips` vs brute-force k-permutations on 6 strips x width B = 4!
    let sub_mask6: u64 = (1u64 << 6) - 1;
    let mut rng = 0x9494_2026_ABCD_EF01u64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };
    for _ in 0..50 {
        let mut masks = [0u64; 12];
        for r in 0..4 { masks[r] = (next_u() & sub_mask6) as u64; }
        let res = match_distinct_strips(4, &masks);
        let mut bf = false;
        'bf4: for s0 in 0..6 {
            if ((masks[0] >> s0) & 1) == 0 { continue; }
            for s1 in 0..6 {
                if s1 == s0 || ((masks[1] >> s1) & 1) == 0 { continue; }
                for s2 in 0..6 {
                    if s2 == s0 || s2 == s1 || ((masks[2] >> s2) & 1) == 0 { continue; }
                    for s3 in 0..6 {
                        if s3 == s0 || s3 == s1 || s3 == s2 || ((masks[3] >> s3) & 1) == 0 { continue; }
                        bf = true;
                        break 'bf4;
                    }
                }
            }
        }
        assert_eq!(res.is_some(), bf);
        checks += 1;
    }

    // Oracle 2: `strip_mask[p][c][d]` exact consistency with `strips[s].enc[p][d] == c` & `dec[c][d] == p`!
    for s in 0..strips.len() {
        for p in 0..26 {
            for d in 1..26 {
                let c = strips[s].enc[p][d] as usize;
                assert_eq!(strips[s].dec[c][d] as usize, p);
                assert!(((strip_mask[p][c][d] >> s) & 1) != 0);
            }
        }
    }
    checks += 1;

    // Oracle 3: PT-Triggered miniature brute-force oracle (`N_mini = 11`, unknown middle gap of length 3
    // over 4-letter alphabet `0..4`, `4^3 = 64` unknown middle strings!)
    for trial in 0..25usize {
        let trig_mask: u32 = 1u32 << (trial % 4);
        let step = (1 + (trial * 3) % 3) as u8; // mod 4
        let post = (trial % 2) == 1;
        // Cribs at `1..4` (`len 3`) and `7..10` (`len 3`), unknown at `0` (`1`) and `4..7` (`3`) and `10` (`1`)
        let mut pt_true = [0u8; 11];
        for i in 0..11 { pt_true[i] = (next_u() % 4) as u8; }
        let r0 = (next_u() % 4) as u8;
        let enc_mini = |pt: &[u8; 11], r_init: u8| -> [u8; 11] {
            let mut s = r_init;
            let mut ct = [0u8; 11];
            for u in 0..11 {
                if !post && ((trig_mask >> pt[u]) & 1) != 0 { s = (s + step) % 4; }
                ct[u] = (pt[u] + s) % 4;
                if post && ((trig_mask >> pt[u]) & 1) != 0 { s = (s + step) % 4; }
            }
            ct
        };
        let mut ct_test = enc_mini(&pt_true, r0);
        if trial % 3 == 2 {
            // Corrupt 1 crib ciphertext to test UNSAT cases too!
            ct_test[8] = (ct_test[8] + 1) % 4;
        }
        let crib_a = [pt_true[1], pt_true[2], pt_true[3]];
        let crib_b = [pt_true[7], pt_true[8], pt_true[9]];

        // Brute force over all `r_init in 0..4` and all `4^4 = 256` unknown prefix+middle strings (`u=0, 4, 5, 6`)!
        let mut bf_ok = false;
        'bfm: for r_try in 0..4u8 {
            for mask_u in 0..256usize {
                let mut p_try = [0u8; 11];
                p_try[0] = (mask_u & 3) as u8;
                p_try[1..4].copy_from_slice(&crib_a);
                p_try[4] = ((mask_u >> 2) & 3) as u8;
                p_try[5] = ((mask_u >> 4) & 3) as u8;
                p_try[6] = ((mask_u >> 6) & 3) as u8;
                p_try[7..10].copy_from_slice(&crib_b);
                let c_out = enc_mini(&p_try, r_try);
                if c_out[1..4] == ct_test[1..4] && c_out[7..10] == ct_test[7..10] {
                    bf_ok = true;
                    break 'bfm;
                }
            }
        }

        // Analytic solver (exact analog of Part B2 PT-triggered filter: intra-crib diffs + `m in 0..=3` triggers in `4..7`!)
        let mut loc_a = [0u8; 3];
        let mut cur = 0u8;
        for i in 0..3 {
            if !post && ((trig_mask >> crib_a[i]) & 1) != 0 { cur = (cur + step) % 4; }
            loc_a[i] = cur;
            if post && ((trig_mask >> crib_a[i]) & 1) != 0 { cur = (cur + step) % 4; }
        }
        let end_a = cur;
        let mut loc_b = [0u8; 3];
        let mut cur_b = 0u8;
        for i in 0..3 {
            if !post && ((trig_mask >> crib_b[i]) & 1) != 0 { cur_b = (cur_b + step) % 4; }
            loc_b[i] = cur_b;
            if post && ((trig_mask >> crib_b[i]) & 1) != 0 { cur_b = (cur_b + step) % 4; }
        }
        let mut req_a = [0u8; 3];
        let mut req_b = [0u8; 3];
        for i in 0..3 { req_a[i] = (ct_test[1 + i] + 4 - crib_a[i]) % 4; }
        for i in 0..3 { req_b[i] = (ct_test[7 + i] + 4 - crib_b[i]) % 4; }
        let s_a0 = (req_a[0] + 4 - loc_a[0]) % 4;
        let s_b0 = (req_b[0] + 4 - loc_b[0]) % 4;
        let intra_ok = (0..3).all(|i| (s_a0 + loc_a[i]) % 4 == req_a[i])
            && (0..3).all(|i| (s_b0 + loc_b[i]) % 4 == req_b[i]);
        // Can `m` triggers occur in the 3 unknown letters `4..7`?
        // Since `trig_mask` has 1 of 4 letters (neither empty nor all-4), ANY `m in 0..=3` is achievable!
        let gap_ok = (0..=3u8).any(|m| (s_a0 + end_a + m * step) % 4 == s_b0);
        let analytic_ok = intra_ok && gap_ok;
        assert_eq!(analytic_ok, bf_ok, "PT-trig miniature oracle mismatch on trial {}", trial);
        checks += 1;
    }

    checks
}

fn solve_single_job(
    job_id: &str,
    ct: &[u8; N],
    routes: &[[u8; N]],
    route_names: &[String],
    strips: &[StripAlpha],
    strip_mask: &[[[u64; 26]; 26]; 26],
    m138_orders: &[[Vec<usize>; 9]], // 64 keyword strip-loading orders for each of the 9 widths!
    m138_order_names: &[String],
    triggers: &[(String, u32)],
    per_ph_by_ene: &[(u64, usize)],
    per_ph_list: &[PerPhaseSig],
    pt_trig_by_ene: &[(u64, usize)],
    pt_trig_list: &[PtTrigSig],
    lm: &LmModels,
    n_threads: usize,
) -> JobSummary {
    let n_routes = routes.len();

    // Precompute CT trigger prefix counts for this `ct` across all 31 triggers x 2 timings (`pre` / `post`)!
    // `ct_trig_shift[trig_id][post][z]` = cumulative triggers mod 26 at CT index `z` (for `step = 1`)!
    let mut ct_trig_cnt = [[[0u8; N]; 2]; 31];
    for (ti, (_, tmask)) in triggers.iter().enumerate() {
        let mut c_pre = 0u8;
        let mut c_post = 0u8;
        for z in 0..N {
            let hit = ((*tmask >> ct[z]) & 1) as u8;
            c_pre = (c_pre + hit) % 26;
            ct_trig_cnt[ti][0][z] = c_pre;
            ct_trig_cnt[ti][1][z] = c_post;
            c_post = (c_post + hit) % 26;
        }
    }

    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();
    let next_chunk = AtomicUsize::new(0);
    let chunk_sz = 256usize;

    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_chunk;
            let p_mtx = &partials[tid];
            let ct_tc = &ct_trig_cnt;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut inv_rt = [0usize; N];

                loop {
                    let r_start = next_ref.fetch_add(chunk_sz, Ordering::Relaxed);
                    if r_start >= n_routes { break; }
                    let r_end = (r_start + chunk_sz).min(n_routes);

                    for r_id in r_start..r_end {
                        let rt = &routes[r_id];
                        for u in 0..N { inv_rt[rt[u] as usize] = u; }

                        let mut c_at_crib = [0u8; 24];
                        let mut z_at_crib = [0usize; 24];
                        for (ci, &(u, _)) in CRIBS24.iter().enumerate() {
                            let z = rt[u] as usize;
                            z_at_crib[ci] = z;
                            c_at_crib[ci] = ct[z];
                        }

                        // ====================================================================
                        // PART A1: Unconstrained 64-Strip Box, Fixed Offset `d=1..=25`, `B=2..=12`
                        // ====================================================================
                        for order_mode in 0..2u8 {
                            // `order_mode == 0`: `Strip -> Trans` (`pos = u`)
                            // `order_mode == 1`: `Trans -> Strip` (`pos = z = rt[u]`)
                            for d in 1..26usize {
                                let mut crib_sm = [0u64; 24];
                                let mut all_nonempty = true;
                                for (ci, &(_, pv)) in CRIBS24.iter().enumerate() {
                                    let m = strip_mask[pv as usize][c_at_crib[ci] as usize][d];
                                    if m == 0 { all_nonempty = false; break; }
                                    crib_sm[ci] = m;
                                }

                                if all_nonempty {
                                    for b in 2..=12usize {
                                        let mut slot_m = [u64::MAX; 12];
                                        let mut ok_b = true;
                                        for (ci, &(u, _)) in CRIBS24.iter().enumerate() {
                                            let pos = if order_mode == 0 { u } else { z_at_crib[ci] };
                                            let sl = pos % b;
                                            slot_m[sl] &= crib_sm[ci];
                                            if slot_m[sl] == 0 { ok_b = false; break; }
                                        }
                                        if !ok_b { continue; }
                                        if let Some(asg) = match_distinct_strips(b, &slot_m) {
                                            rep.a1_fixed_m138_b2_12[b - 2] += 1;
                                            if b <= 9 || rep.a1_fixed_m138_b2_12[b - 2] <= 64 {
                                                let mut pt = [0u8; N];
                                                for u in 0..N {
                                                    let z = rt[u] as usize;
                                                    let sl = (if order_mode == 0 { u } else { z }) % b;
                                                    pt[u] = strips[asg[sl]].dec[ct[z] as usize][d];
                                                }
                                                let ull = lm.score_unk73(&pt);
                                                if rep.best_a.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                    rep.best_a = Some(HitWitness {
                                                        family: "PartA1_M138_FixedOffset",
                                                        desc: format!("A1/B={}/d={}/ord={}/rt={}", b, d, if order_mode == 0 { "SubTrans" } else { "TransSub" }, route_names[r_id]),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        unk_ll: ull,
                                                        pt,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }

                                // Holdout (`B = 2..=6`): select ONLY using `BC` (`13..24`), score on `ENE` (`0..13`)!
                                let mut bc_ok_all = true;
                                let mut bc_sm = [0u64; 11];
                                for i in 0..11 {
                                    let m = strip_mask[BC_PT[i] as usize][c_at_crib[13 + i] as usize][d];
                                    if m == 0 { bc_ok_all = false; break; }
                                    bc_sm[i] = m;
                                }
                                if bc_ok_all {
                                    for b in 2..=6usize {
                                        let mut slot_m = [u64::MAX; 12];
                                        let mut ok_b = true;
                                        for i in 0..11 {
                                            let u = 63 + i;
                                            let pos = if order_mode == 0 { u } else { z_at_crib[13 + i] };
                                            let sl = pos % b;
                                            slot_m[sl] &= bc_sm[i];
                                            if slot_m[sl] == 0 { ok_b = false; break; }
                                        }
                                        if !ok_b { continue; }
                                        if let Some(asg) = match_distinct_strips(b, &slot_m) {
                                            rep.a1_holdout_b2_6_bc_hits += 1;
                                            let mut ene_m = 0usize;
                                            for i in 0..13 {
                                                let u = 21 + i;
                                                let z = rt[u] as usize;
                                                let sl = (if order_mode == 0 { u } else { z }) % b;
                                                if strips[asg[sl]].dec[ct[z] as usize][d] == ENE_PT[i] {
                                                    ene_m += 1;
                                                }
                                            }
                                            if ene_m > rep.a1_holdout_b2_6_best_ene {
                                                rep.a1_holdout_b2_6_best_ene = ene_m;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ====================================================================
                        // PART A2: US Army M-138-A Keyed Strip Order + Per-Block Independent Offsets `d_blk in 1..=25`
                        // ====================================================================
                        for (wi, &b_w) in M138_WIDTHS.iter().enumerate() {
                            for order_mode in 0..2u8 {
                                for (ko_idx, kw_orders) in m138_orders.iter().enumerate() {
                                    let seq = &kw_orders[wi]; // length `b_w`, indices into `strips[0..64]`
                                    // Up to 10 blocks (`97 / 10 + 1 = 10`); each block has a unique required `d_blk in 1..=25`
                                    let mut blk_d = [0u8; 10]; // 0 = unset, 1..=25 = fixed
                                    let mut ok_seq = true;
                                    for (ci, &(u, pv)) in CRIBS24.iter().enumerate() {
                                        let pos = if order_mode == 0 { u } else { z_at_crib[ci] };
                                        let blk = pos / b_w;
                                        let sl = pos % b_w;
                                        let st = &strips[seq[sl]];
                                        let req_d = (st.to_idx[c_at_crib[ci] as usize] + 26 - st.to_idx[pv as usize]) % 26;
                                        if req_d == 0 { ok_seq = false; break; } // M-138-A non-zero offset column!
                                        if blk_d[blk] == 0 {
                                            blk_d[blk] = req_d;
                                        } else if blk_d[blk] != req_d {
                                            ok_seq = false;
                                            break;
                                        }
                                    }
                                    if ok_seq {
                                        rep.a2_realigned_m138_9widths[wi] += 1;
                                        // Decode full 97-char PT (any block with 0 cribs picks best-LM `d_blk in 1..=25`)!
                                        let n_blks = (N + b_w - 1) / b_w;
                                        for blk in 0..n_blks {
                                            if blk_d[blk] == 0 {
                                                let mut best_d = 1u8;
                                                let mut best_s = f64::NEG_INFINITY;
                                                for d_try in 1..=25u8 {
                                                    let mut sc = 0.0f64;
                                                    let p_st = blk * b_w;
                                                    let p_en = ((blk + 1) * b_w).min(N);
                                                    for pos in p_st..p_en {
                                                        let (u, z) = if order_mode == 0 { (pos, rt[pos] as usize) } else { (inv_rt[pos], pos) };
                                                        let _ = u;
                                                        let pch = strips[seq[pos % b_w]].dec[ct[z] as usize][d_try as usize];
                                                        sc += lm.log_pi[pch as usize];
                                                    }
                                                    if sc > best_s { best_s = sc; best_d = d_try; }
                                                }
                                                blk_d[blk] = best_d;
                                            }
                                        }
                                        let mut pt = [0u8; N];
                                        for u in 0..N {
                                            let z = rt[u] as usize;
                                            let pos = if order_mode == 0 { u } else { z };
                                            let d_b = blk_d[pos / b_w] as usize;
                                            pt[u] = strips[seq[pos % b_w]].dec[ct[z] as usize][d_b];
                                        }
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_a.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                            rep.best_a = Some(HitWitness {
                                                family: "PartA2_M138_PerBlockRealigned",
                                                desc: format!("A2/B={}/kw={}/ord={}/rt={}", b_w, m138_order_names[ko_idx], if order_mode == 0 { "SubTrans" } else { "TransSub" }, route_names[r_id]),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                unk_ll: ull,
                                                pt,
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        // ====================================================================
                        // PART B1a: Periodic Alberti over ALL `26!` Arbitrary Inner Wheels (`k=1..=20, step=1..=25, ph=0`)
                        // ====================================================================
                        for out_id in 0..2usize {
                            let a_out = &strips[out_id];
                            for sign_mode in 0..2u8 {
                                let mut po_c = [0u8; 24];
                                for (ci, &(_, pv)) in CRIBS24.iter().enumerate() {
                                    let po = a_out.to_idx[pv as usize];
                                    po_c[ci] = if sign_mode == 0 { po } else { (26 - po) % 26 };
                                }
                                for order_mode in 0..2u8 {
                                    for k in 1..=20usize {
                                        let mut q_pos = [0usize; 24];
                                        for ci in 0..24 {
                                            let pos = if order_mode == 0 { CRIBS24[ci].0 } else { z_at_crib[ci] };
                                            q_pos[ci] = (pos / k) % 26;
                                        }
                                        'st_b1: for step in 1..=25usize {
                                            let mut x2y = [255u8; 26];
                                            let mut used_y = 0u32;
                                            let mut xs = [0u8; 24];
                                            for ci in 0..24 {
                                                let x = (po_c[ci] as usize + q_pos[ci] * step) % 26;
                                                let y = c_at_crib[ci];
                                                let prev = x2y[x];
                                                if prev == 255 {
                                                    if (used_y & (1u32 << y)) != 0 { continue 'st_b1; }
                                                    x2y[x] = y;
                                                    used_y |= 1u32 << y;
                                                } else if prev != y {
                                                    continue 'st_b1;
                                                }
                                                xs[ci] = x as u8;
                                            }
                                            rep.b1_alberti_per_26fact_hits += 1;
                                            let x2c = complete_bijection_24(&xs, &c_at_crib);
                                            let mut c2x = [0u8; 26];
                                            for idx in 0..26 { c2x[x2c[idx] as usize] = idx as u8; }
                                            let mut pt = [0u8; N];
                                            for u in 0..N {
                                                let z = rt[u] as usize;
                                                let pos = if order_mode == 0 { u } else { z };
                                                let sh = (((pos / k) * step) % 26) as u8;
                                                let xv = c2x[ct[z] as usize];
                                                let base = (xv + 26 - sh) % 26;
                                                let po = if sign_mode == 0 { base } else { (26 - base) % 26 };
                                                pt[u] = a_out.to_char[po as usize];
                                            }
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                rep.best_b = Some(HitWitness {
                                                    family: "PartB1a_PeriodicAlberti_26FactInner",
                                                    desc: format!("B1a/out={}/sign={}/ord={}/k={}/step={}/rt={}", a_out.name, sign_mode, order_mode, k, step, route_names[r_id]),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    unk_ll: ull,
                                                    pt,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ====================================================================
                        // PART B1b & PART B2b: `Alberti -> Trans` O(1) Hash Lookup for:
                        //   - B1b: 8x8 = 64 Concrete Disk Pairs x Periodic (`k=1..=20, ALL phases 0..k-1, step=1..=25, r0=0..25`)
                        //   - B2b: 4x4 = 16 Concrete Disk Pairs x PT-Triggered (`31` triggers x `pre/post` x `step=1..=25`, ALL `26^73` PTs!)
                        // ====================================================================
                        for in_id in 0..8usize {
                            let a_in = &strips[in_id];
                            let mut cin_e = [0u8; 13];
                            let mut cin_b = [0u8; 11];
                            for i in 0..13 { cin_e[i] = a_in.to_idx[c_at_crib[i] as usize]; }
                            for i in 0..11 { cin_b[i] = a_in.to_idx[c_at_crib[13 + i] as usize]; }
                            let sig_e = pack_diffs_13(&cin_e);
                            let sig_b = pack_diffs_11(&cin_b);

                            // Probe B1b (`8` outers x `8` inners = `64` pairs, all phases!)
                            let mut idx = per_ph_by_ene.partition_point(|x| x.0 < sig_e);
                            while idx < per_ph_by_ene.len() && per_ph_by_ene[idx].0 == sig_e {
                                let ps = &per_ph_list[per_ph_by_ene[idx].1];
                                if ps.bc_sig == sig_b {
                                    let d21 = (cin_e[0] + 26 - ps.s21) % 26;
                                    let req_b0 = (ps.s21 + ps.diff_63_21 + d21) % 26;
                                    if cin_b[0] == req_b0 {
                                        rep.b1_alberti_per_64pair_ph_hits += 1;
                                        let a_out = &strips[ps.out_id as usize];
                                        let mut pt = [0u8; N];
                                        for u in 0..N {
                                            let z = rt[u] as usize;
                                            let sh = ((((u + ps.ph as usize) / (ps.k as usize)) * (ps.step as usize)) % 26) as u8;
                                            let s_tot = (d21 + sh) % 26;
                                            let base = (a_in.to_idx[ct[z] as usize] + 26 - s_tot) % 26;
                                            let po = if ps.sign_mode == 0 { base } else { (26 - base) % 26 };
                                            pt[u] = a_out.to_char[po as usize];
                                        }
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                            rep.best_b = Some(HitWitness {
                                                family: "PartB1b_PeriodicAlberti_64PairsAllPhases",
                                                desc: format!("B1b/out={}/in={}/sign={}/k={}/ph={}/step={}/r0={}/rt={}", a_out.name, a_in.name, ps.sign_mode, ps.k, ps.ph, ps.step, d21, route_names[r_id]),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                unk_ll: ull,
                                                pt,
                                            });
                                        }
                                    }
                                }
                                idx += 1;
                            }

                            // Probe B2b (`4` outers x `4` inners = `16` pairs, PT-Triggered over ALL `26^73` PTs!)
                            if in_id < 4 {
                                let mut idx2 = pt_trig_by_ene.partition_point(|x| x.0 < sig_e);
                                while idx2 < pt_trig_by_ene.len() && pt_trig_by_ene[idx2].0 == sig_e {
                                    let ts = &pt_trig_list[pt_trig_by_ene[idx2].1];
                                    if ts.bc_sig == sig_b {
                                        let s21 = (cin_e[0] + 26 - ts.ene_base0) % 26;
                                        let s63 = (cin_b[0] + 26 - ts.bc_base0) % 26;
                                        // Check if there exists `m in 0..=29` trigger occurrences in `34..63`!
                                        let mut m_found = None;
                                        for m in 0..=29u8 {
                                            if ((s21 as usize + ts.ene_end_steps as usize + (m as usize) * (ts.step as usize)) % 26) as u8 == s63 {
                                                m_found = Some(m);
                                                break;
                                            }
                                        }
                                        if let Some(m_mid) = m_found {
                                            rep.b2_alberti_pt_trig_hits += 1;
                                            // Exact greedy/sequential decoding of segments `[21..63]` (forward from `s21`)
                                            // and `[63..97]` (forward from `s63`) and `[0..21]` (backward from `s21`)!
                                            let a_out = &strips[ts.out_id as usize];
                                            let tmask = triggers[ts.trig_id as usize].1;
                                            let post = ts.post_step != 0;
                                            let step = ts.step;
                                            let mut pt = [0u8; N];

                                            let dec_one = |c_ch: u8, s_cur: u8| -> u8 {
                                                let base = (a_in.to_idx[c_ch as usize] + 26 - s_cur) % 26;
                                                let po = if ts.sign_mode == 0 { base } else { (26 - base) % 26 };
                                                a_out.to_char[po as usize]
                                            };

                                            // Forward decode `u = 21..63` starting at state `s_enter_21 = s21`!
                                            let mut s_cur = s21;
                                            for u in 21..63 {
                                                let c_ch = ct[rt[u] as usize];
                                                let pch = if !post {
                                                    // Try non-trigger (`s_cur`) vs trigger (`s_cur + step`)
                                                    let p_no = dec_one(c_ch, s_cur);
                                                    let s_tr = (s_cur + step) % 26;
                                                    let p_tr = dec_one(c_ch, s_tr);
                                                    let ok_no = ((tmask >> p_no) & 1) == 0;
                                                    let ok_tr = ((tmask >> p_tr) & 1) != 0;
                                                    if u < 34 {
                                                        if ((tmask >> ENE_PT[u - 21]) & 1) != 0 { s_cur = s_tr; }
                                                        ENE_PT[u - 21]
                                                    } else if ok_tr && (!ok_no || lm.log_pi[p_tr as usize] > lm.log_pi[p_no as usize]) {
                                                        s_cur = s_tr;
                                                        p_tr
                                                    } else {
                                                        p_no
                                                    }
                                                } else {
                                                    let p = dec_one(c_ch, s_cur);
                                                    if ((tmask >> p) & 1) != 0 { s_cur = (s_cur + step) % 26; }
                                                    p
                                                };
                                                pt[u] = pch;
                                            }
                                            // Forward decode `u = 63..97` starting at `s63`!
                                            let mut s_cur2 = s63;
                                            for u in 63..N {
                                                let c_ch = ct[rt[u] as usize];
                                                let pch = if !post {
                                                    let p_no = dec_one(c_ch, s_cur2);
                                                    let s_tr = (s_cur2 + step) % 26;
                                                    let p_tr = dec_one(c_ch, s_tr);
                                                    let ok_no = ((tmask >> p_no) & 1) == 0;
                                                    let ok_tr = ((tmask >> p_tr) & 1) != 0;
                                                    if u < 74 {
                                                        if ((tmask >> BC_PT[u - 63]) & 1) != 0 { s_cur2 = s_tr; }
                                                        BC_PT[u - 63]
                                                    } else if ok_tr && (!ok_no || lm.log_pi[p_tr as usize] > lm.log_pi[p_no as usize]) {
                                                        s_cur2 = s_tr;
                                                        p_tr
                                                    } else {
                                                        p_no
                                                    }
                                                } else {
                                                    let p = dec_one(c_ch, s_cur2);
                                                    if ((tmask >> p) & 1) != 0 { s_cur2 = (s_cur2 + step) % 26; }
                                                    p
                                                };
                                                pt[u] = pch;
                                            }
                                            // Backward decode `u = 0..21` ending at `s21`!
                                            let mut s_back = s21;
                                            for u in (0..21).rev() {
                                                let c_ch = ct[rt[u] as usize];
                                                if !post {
                                                    // At `u`, `s_used = s_back`; if `p` was a trigger, `s_before = s_back - step`, else `s_back`!
                                                    let p = dec_one(c_ch, s_back);
                                                    if ((tmask >> p) & 1) != 0 { s_back = (s_back + 26 - step) % 26; }
                                                    pt[u] = p;
                                                } else {
                                                    // Post-step: if `p` was a trigger, `s_used = s_back - step`, else `s_used = s_back`!
                                                    let p_no = dec_one(c_ch, s_back);
                                                    let s_prev = (s_back + 26 - step) % 26;
                                                    let p_tr = dec_one(c_ch, s_prev);
                                                    let ok_no = ((tmask >> p_no) & 1) == 0;
                                                    let ok_tr = ((tmask >> p_tr) & 1) != 0;
                                                    if ok_tr && (!ok_no || lm.log_pi[p_tr as usize] > lm.log_pi[p_no as usize]) {
                                                        s_back = s_prev;
                                                        pt[u] = p_tr;
                                                    } else {
                                                        pt[u] = p_no;
                                                    }
                                                }
                                            }
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                rep.best_b = Some(HitWitness {
                                                    family: "PartB2b_PT_Triggered_Alberti",
                                                    desc: format!("B2b/out={}/in={}/trig={}/post={}/step={}/m_mid={}/rt={}", a_out.name, a_in.name, triggers[ts.trig_id as usize].0, ts.post_step, step, m_mid, route_names[r_id]),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    unk_ll: ull,
                                                    pt,
                                                });
                                            }
                                        }
                                    }
                                    idx2 += 1;
                                }
                            }
                        }

                        // ====================================================================
                        // PART B2a: `Trans -> Alberti` CT-Triggered (`31` triggers x `pre/post` x `step=1..=25`)
                        //           over ALL `26!` Arbitrary Inner Wheels (`A_out in {STD, KRYPTOS}`, `2` signs)!
                        // ====================================================================
                        for ti in 0..31usize {
                            for post in 0..2usize {
                                let t_arr = &ct_tc[ti][post];
                                let mut tz = [0usize; 24];
                                for ci in 0..24 { tz[ci] = t_arr[z_at_crib[ci]] as usize; }
                                for out_id in 0..2usize {
                                    let a_out = &strips[out_id];
                                    for sign_mode in 0..2u8 {
                                        let mut po_c = [0usize; 24];
                                        for (ci, &(_, pv)) in CRIBS24.iter().enumerate() {
                                            let po = a_out.to_idx[pv as usize] as usize;
                                            po_c[ci] = if sign_mode == 0 { po } else { (26 - po) % 26 };
                                        }
                                        'st_b2: for step in 1..=25usize {
                                            let mut x2y = [255u8; 26];
                                            let mut used_y = 0u32;
                                            let mut xs = [0u8; 24];
                                            for ci in 0..24 {
                                                let x = (po_c[ci] + tz[ci] * step) % 26;
                                                let y = c_at_crib[ci];
                                                let prev = x2y[x];
                                                if prev == 255 {
                                                    if (used_y & (1u32 << y)) != 0 { continue 'st_b2; }
                                                    x2y[x] = y;
                                                    used_y |= 1u32 << y;
                                                } else if prev != y {
                                                    continue 'st_b2;
                                                }
                                                xs[ci] = x as u8;
                                            }
                                            rep.b2_alberti_ct_trig_26fact_hits += 1;
                                            let x2c = complete_bijection_24(&xs, &c_at_crib);
                                            let mut c2x = [0u8; 26];
                                            for idx in 0..26 { c2x[x2c[idx] as usize] = idx as u8; }
                                            let mut pt = [0u8; N];
                                            for u in 0..N {
                                                let z = rt[u] as usize;
                                                let sh = ((t_arr[z] as usize * step) % 26) as u8;
                                                let base = (c2x[ct[z] as usize] + 26 - sh) % 26;
                                                let po = if sign_mode == 0 { base } else { (26 - base) % 26 };
                                                pt[u] = a_out.to_char[po as usize];
                                            }
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                rep.best_b = Some(HitWitness {
                                                    family: "PartB2a_CT_Triggered_Alberti_26FactInner",
                                                    desc: format!("B2a/out={}/trig={}/post={}/sign={}/step={}/rt={}", a_out.name, triggers[ti].0, post, sign_mode, step, route_names[r_id]),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    unk_ll: ull,
                                                    pt,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ====================================================================
                        // PART C: Non-Reflector Hebern 1-Rotor (ALL `26!` Arbitrary Wirings)
                        // ====================================================================
                        for stator_id in 0..2usize {
                            let st = &strips[stator_id];
                            for order_mode in 0..2u8 {
                                'st_c: for step in 1..=25usize {
                                    let mut x2y = [255u8; 26];
                                    let mut used_y = 0u32;
                                    let mut xs = [0u8; 24];
                                    let mut ys = [0u8; 24];
                                    for (ci, &(u, pv)) in CRIBS24.iter().enumerate() {
                                        let pos = if order_mode == 0 { u } else { z_at_crib[ci] };
                                        let sh = (pos * step) % 26;
                                        let x = (st.to_idx[pv as usize] as usize + sh) % 26;
                                        let y = ((st.to_idx[c_at_crib[ci] as usize] as usize + sh) % 26) as u8;
                                        let prev = x2y[x];
                                        if prev == 255 {
                                            if (used_y & (1u32 << y)) != 0 { continue 'st_c; }
                                            x2y[x] = y;
                                            used_y |= 1u32 << y;
                                        } else if prev != y {
                                            continue 'st_c;
                                        }
                                        xs[ci] = x as u8;
                                        ys[ci] = y;
                                    }
                                    rep.c_hebern_1rotor_26fact_hits += 1;
                                    let w_map = complete_bijection_24(&xs, &ys);
                                    let mut inv_w = [0u8; 26];
                                    for idx in 0..26 { inv_w[w_map[idx] as usize] = idx as u8; }
                                    let mut pt = [0u8; N];
                                    for u in 0..N {
                                        let z = rt[u] as usize;
                                        let pos = if order_mode == 0 { u } else { z };
                                        let sh = ((pos * step) % 26) as u8;
                                        let yv = (st.to_idx[ct[z] as usize] + sh) % 26;
                                        let xv = inv_w[yv as usize];
                                        let pi = (xv + 26 - sh) % 26;
                                        pt[u] = st.to_char[pi as usize];
                                    }
                                    let ull = lm.score_unk73(&pt);
                                    if rep.best_c.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                        rep.best_c = Some(HitWitness {
                                            family: "PartC_Hebern1Rotor_26Fact",
                                            desc: format!("C/stator={}/ord={}/step={}/rt={}", st.name, order_mode, step, route_names[r_id]),
                                            ene_hits: 13,
                                            bc_hits: 11,
                                            unk_ll: ull,
                                            pt,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    let mut out = JobSummary::new(job_id.to_string());
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        for i in 0..11 { out.a1_fixed_m138_b2_12[i] += loc.a1_fixed_m138_b2_12[i]; }
        out.a1_holdout_b2_6_bc_hits += loc.a1_holdout_b2_6_bc_hits;
        if loc.a1_holdout_b2_6_best_ene > out.a1_holdout_b2_6_best_ene {
            out.a1_holdout_b2_6_best_ene = loc.a1_holdout_b2_6_best_ene;
        }
        for i in 0..9 { out.a2_realigned_m138_9widths[i] += loc.a2_realigned_m138_9widths[i]; }
        out.b1_alberti_per_26fact_hits += loc.b1_alberti_per_26fact_hits;
        out.b1_alberti_per_64pair_ph_hits += loc.b1_alberti_per_64pair_ph_hits;
        out.b2_alberti_ct_trig_26fact_hits += loc.b2_alberti_ct_trig_26fact_hits;
        out.b2_alberti_pt_trig_hits += loc.b2_alberti_pt_trig_hits;
        out.c_hebern_1rotor_26fact_hits += loc.c_hebern_1rotor_26fact_hits;

        if let Some(w) = loc.best_a {
            if out.best_a.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_a = Some(w); }
        }
        if let Some(w) = loc.best_b {
            if out.best_b.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_b = Some(w); }
        }
        if let Some(w) = loc.best_c {
            if out.best_c.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_c = Some(w); }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_path = String::new();
    let mut route_names_path = String::new();
    let mut strips_path = String::new();
    let mut m138_orders_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--route_names" => { route_names_path = args[i + 1].clone(); i += 2; }
            "--strips" => { strips_path = args[i + 1].clone(); i += 2; }
            "--m138_orders" => { m138_orders_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let lm = LmModels::load(&lm_path);

    // Load 64 strips (`name \t alpha26`)
    let mut strips: Vec<StripAlpha> = Vec::new();
    for line in BufReader::new(File::open(&strips_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 2);
        strips.push(StripAlpha::new(cols[0].to_string(), cols[1]));
    }
    assert_eq!(strips.len(), 64);

    // Build `strip_mask[p][c][d]: u64`
    let mut strip_mask = Box::new([[[0u64; 26]; 26]; 26]);
    for (s_id, st) in strips.iter().enumerate() {
        for p in 0..26 {
            for d in 1..26 {
                let c = st.enc[p][d] as usize;
                strip_mask[p][c][d] |= 1u64 << s_id;
            }
        }
    }

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&strips, &strip_mask);
    println!("  [Rust] Startup exactness oracles PASS ({}/{} checks in {:.3}s)", ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // Load 64 M-138-A keyworded strip-loading sequences across 9 widths (`name \t w0_csv \t ... \t w8_csv`)
    let mut m138_orders: Vec<[Vec<usize>; 9]> = Vec::new();
    let mut m138_order_names: Vec<String> = Vec::new();
    for line in BufReader::new(File::open(&m138_orders_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 10);
        m138_order_names.push(cols[0].to_string());
        let mut arr: [Vec<usize>; 9] = Default::default();
        for wi in 0..9 {
            arr[wi] = cols[1 + wi].split(',').map(|x| x.parse().unwrap()).collect();
            assert_eq!(arr[wi].len(), M138_WIDTHS[wi]);
        }
        m138_orders.push(arr);
    }

    let triggers = build_31_triggers(&strips[1]);

    // Precompute Periodic-Phase Alberti (`B1b`: `out_id in 0..8`, `sign in 0..2`, `k in 1..=20`, `ph in 0..k`, `step in 1..=25`)
    let mut per_ph_list: Vec<PerPhaseSig> = Vec::new();
    for out_id in 0..8u8 {
        let a_out = &strips[out_id as usize];
        for sign_mode in 0..2u8 {
            for k in 1..=20usize {
                for ph in 0..k {
                    for step in 1..=25usize {
                        let mut ve = [0u8; 13];
                        let mut vb = [0u8; 11];
                        for i in 0..13 {
                            let u = 21 + i;
                            let sh = (((u + ph) / k) * step) % 26;
                            let po = a_out.to_idx[ENE_PT[i] as usize] as usize;
                            let base = if sign_mode == 0 { po } else { (26 - po) % 26 };
                            ve[i] = ((base + sh) % 26) as u8;
                        }
                        for i in 0..11 {
                            let u = 63 + i;
                            let sh = (((u + ph) / k) * step) % 26;
                            let po = a_out.to_idx[BC_PT[i] as usize] as usize;
                            let base = if sign_mode == 0 { po } else { (26 - po) % 26 };
                            vb[i] = ((base + sh) % 26) as u8;
                        }
                        per_ph_list.push(PerPhaseSig {
                            ene_sig: pack_diffs_13(&ve),
                            bc_sig: pack_diffs_11(&vb),
                            diff_63_21: (vb[0] + 26 - ve[0]) % 26,
                            out_id,
                            sign_mode,
                            k: k as u8,
                            ph: ph as u8,
                            step: step as u8,
                            s21: ve[0],
                        });
                    }
                }
            }
        }
    }
    let mut per_ph_by_ene: Vec<(u64, usize)> = per_ph_list.iter().enumerate().map(|(i, s)| (s.ene_sig, i)).collect();
    per_ph_by_ene.sort_unstable_by_key(|x| x.0);

    // Precompute PT-Triggered Alberti (`B2b`: `out_id in 0..4`, `sign in 0..2`, `trig in 0..31`, `post in 0..2`, `step in 1..=25`)
    let mut pt_trig_list: Vec<PtTrigSig> = Vec::new();
    for out_id in 0..4u8 {
        let a_out = &strips[out_id as usize];
        for sign_mode in 0..2u8 {
            for (ti, (_, tmask)) in triggers.iter().enumerate() {
                for post in 0..2u8 {
                    let is_post = post != 0;
                    for step in 1..=25u8 {
                        let mut ve = [0u8; 13];
                        let mut cur_e = 0u8;
                        for i in 0..13 {
                            let p_ch = ENE_PT[i];
                            if !is_post && ((*tmask >> p_ch) & 1) != 0 { cur_e = (cur_e + step) % 26; }
                            let po = a_out.to_idx[p_ch as usize];
                            let base = if sign_mode == 0 { po } else { (26 - po) % 26 };
                            ve[i] = (base + cur_e) % 26;
                            if is_post && ((*tmask >> p_ch) & 1) != 0 { cur_e = (cur_e + step) % 26; }
                        }
                        let mut vb = [0u8; 11];
                        let mut cur_b = 0u8;
                        for i in 0..11 {
                            let p_ch = BC_PT[i];
                            if !is_post && ((*tmask >> p_ch) & 1) != 0 { cur_b = (cur_b + step) % 26; }
                            let po = a_out.to_idx[p_ch as usize];
                            let base = if sign_mode == 0 { po } else { (26 - po) % 26 };
                            vb[i] = (base + cur_b) % 26;
                            if is_post && ((*tmask >> p_ch) & 1) != 0 { cur_b = (cur_b + step) % 26; }
                        }
                        pt_trig_list.push(PtTrigSig {
                            ene_sig: pack_diffs_13(&ve),
                            bc_sig: pack_diffs_11(&vb),
                            out_id,
                            sign_mode,
                            trig_id: ti as u8,
                            post_step: post,
                            step,
                            ene_base0: ve[0],
                            bc_base0: vb[0],
                            ene_end_steps: cur_e,
                        });
                    }
                }
            }
        }
    }
    let mut pt_trig_by_ene: Vec<(u64, usize)> = pt_trig_list.iter().enumerate().map(|(i, s)| (s.ene_sig, i)).collect();
    pt_trig_by_ene.sort_unstable_by_key(|x| x.0);

    // Load routes
    let raw_routes = fs::read(&routes_path).expect("Failed to read routes");
    let n_routes = raw_routes.len() / N;
    let mut routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw_routes[(r * N)..((r + 1) * N)]);
        routes.push(arr);
    }
    let route_names: Vec<String> = BufReader::new(File::open(&route_names_path).unwrap())
        .lines()
        .map(|l| l.unwrap())
        .collect();
    assert_eq!(route_names.len(), n_routes);

    // Load jobs (`id \t ct97`)
    let mut jobs: Vec<(String, [u8; N])> = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 2);
        let mut ct = [0u8; N];
        for (idx, b) in cols[1].bytes().enumerate() { ct[idx] = b - b'A'; }
        jobs.push((cols[0].to_string(), ct));
    }

    let t_run = Instant::now();
    let mut summaries: Vec<JobSummary> = Vec::with_capacity(jobs.len());
    for (ji, (jid, ct)) in jobs.iter().enumerate() {
        let js = solve_single_job(
            jid, ct, &routes, &route_names, &strips, &strip_mask,
            &m138_orders, &m138_order_names, &triggers,
            &per_ph_by_ene, &per_ph_list, &pt_trig_by_ene, &pt_trig_list,
            &lm, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across Parts A1, A2, B1, B2, C x {} routes in {:.2}s", jobs.len(), n_routes, t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_strips\": {},", strips.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
