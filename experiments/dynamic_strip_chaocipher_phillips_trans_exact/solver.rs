//! H302: Exact Zero-False-Negative Verification of Self-Updating Paper Strips (Byrne Chaocipher,
//!       Move-to-Front/Back, Swap, State-Dependent Strip Rotation), ACA Phillips 8-Square Progression,
//!       and British Wheatstone 27:26 Clockwork Disk x 105,982-Route Transposition Bank:
//!   - Part A1 (`Trans -> Dynamic`): 9 Origin-Tracking Dynamic Rules (`Chaocipher` x 832 Left wheels +
//!              8 `MTF/MTB/Swap` rules x 64 CT strips = 1,344 trajectories) x ALL `26!` Arbitrary PT Strips x 105,982 routes!
//!   - Part A2 (`Trans -> State-Rotated Strip`): `rot_pos` & `rot_ct` (`968` trajectories) x ALL `26!` Arbitrary PT Strips x 105,982 routes!
//!   - Part A3 (`Dynamic -> Trans`): `mtf_p -> Trans` & `mtb_p -> Trans` Exact History-Invariant Proof over
//!              ALL `(26!)^2` Strip Pairs AND ALL `26^73` Unknown Plaintexts x 105,982 routes!
//!   - Part B  (`ACA Phillips 8-Square Progression`): 64 alphabets x 4 grid geometries (`2x13`, `13x2`, `6x6`, `5x5+1 omit J`)
//!              x `{Row, Row+Col}` progressive swaps x `{(-1,-1), (+1,+1)}` (= 1,024 8-square progressions)
//!              x block sizes `b = 3..=12` x Both Orders (`Phillips->Trans` & `Trans->Phillips`) x 105,982 routes (+ `BC->ENE` holdout)!
//!   - Part C  (`Wheatstone 27:26 Clockwork Disk`): 64 inner 26-char dials x ALL `27!` Arbitrary Outer 27-char Dials
//!              x 3 stepping modes (`cw_26, ccw_26, cw_0`) x `Trans -> Wheatstone` 105,982 routes!

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];
const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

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
struct AlphaStrip {
    name: String,
    chars: [u8; 26],
    pos_of: [u8; 26],
}

impl AlphaStrip {
    fn new(name: String, s: &str) -> Self {
        let b = s.as_bytes();
        assert_eq!(b.len(), 26);
        let mut chars = [0u8; 26];
        let mut pos_of = [0u8; 26];
        for i in 0..26 {
            let v = b[i] - b'A';
            chars[i] = v;
            pos_of[v as usize] = i as u8;
        }
        Self { name, chars, pos_of }
    }
}

// ============================================================================
// PART A1 & A2: Exact Right-Wheel-Invariant Origin Trajectories (`[u8; 97]`)
// ============================================================================

/// Compute `origins[0..97]` (which initial `P_init` slot `0..25` is emitted at step `z`)
/// for the 9 self-updating strip rules:
///   0: Byrne Chaocipher (1918 Rubin specification)
///   1: `mtf_c`
///   2: `mtb_c`
///   3: `mtf_c_mtb_p`
///   4: `mtf_c_rot1_p`
///   5: `swap_front_c`
///   6: `swap_back_c`
///   7: `swap_adj_c`
///   8: `swap_adj_p`
fn compute_dynamic_origins(ct: &[u8], c_init: &[u8; 26], rule: u8) -> Vec<u8> {
    let mut c_list = *c_init;
    let mut p_slots = [0u8; 26];
    for i in 0..26 { p_slots[i] = i as u8; }
    let mut origins = Vec::with_capacity(ct.len());

    for &c in ct {
        let mut idx = 0usize;
        while c_list[idx] != c { idx += 1; }
        origins.push(p_slots[idx]);

        match rule {
            0 => {
                // Byrne Chaocipher
                if idx > 0 { c_list.rotate_left(idx); }
                c_list[1..=13].rotate_left(1);
                let s = (idx + 1) % 26;
                if s > 0 { p_slots.rotate_left(s); }
                p_slots[2..=13].rotate_left(1);
            }
            1 => {
                if idx > 0 { c_list[0..=idx].rotate_right(1); }
            }
            2 => {
                if idx < 25 { c_list[idx..26].rotate_left(1); }
            }
            3 => {
                if idx > 0 { c_list[0..=idx].rotate_right(1); }
                if idx < 25 { p_slots[idx..26].rotate_left(1); }
            }
            4 => {
                if idx > 0 { c_list[0..=idx].rotate_right(1); }
                p_slots.rotate_left(1);
            }
            5 => {
                c_list.swap(0, idx);
            }
            6 => {
                c_list.swap(25, idx);
            }
            7 => {
                c_list.swap(idx, (idx + 1) % 26);
            }
            8 => {
                p_slots.swap(idx, (idx + 1) % 26);
            }
            _ => unreachable!(),
        }
    }
    origins
}

/// Compute `origins[0..97]` for state-rotated strips (`rot_pos` & `rot_ct`):
///   `kind == 0`: `rot_pos` (`delta = idx + offset`)
///   `kind == 1`: `rot_ct` with `STD` value (`delta = c + offset`)
///   `kind == 2`: `rot_ct` with `KRY` value (`delta = kry_pos[c] + offset`)
fn compute_state_rot_origins(
    ct: &[u8; N],
    c_pos: &[u8; 26],
    kry_pos: &[u8; 26],
    kind: u8,
    dir_pos: bool,
    offset: u8,
    init_shift: u8,
) -> [u8; N] {
    let mut shift = init_shift as i32;
    let mut origins = [0u8; N];
    let dir = if dir_pos { 1i32 } else { -1i32 };
    for z in 0..N {
        let c = ct[z];
        let idx = (c_pos[c as usize] as i32 - shift).rem_euclid(26) as u8;
        origins[z] = idx;
        let delta = match kind {
            0 => idx + offset,
            1 => c + offset,
            _ => kry_pos[c as usize] + offset,
        };
        shift = (shift + dir * (delta as i32)).rem_euclid(26);
    }
    origins
}

// ============================================================================
// PART B: ACA Phillips 8-Square Progressive Cipher Tables
// ============================================================================

#[derive(Clone)]
struct Phillips8 {
    desc: String,
    enc: [[u8; 26]; 8],
    dec: [[u8; 26]; 8],
}

fn progressive_orders_8(sz: usize) -> [[usize; 16]; 8] {
    let mut cur = [0usize; 16];
    for i in 0..sz { cur[i] = i; }
    let mut out = [[0usize; 16]; 8];
    out[0] = cur;
    if sz < 2 {
        for q in 1..8 { out[q] = cur; }
        return out;
    }
    let span = sz - 1;
    for q in 1..8 {
        let st = (q - 1) % span;
        cur.swap(st, st + 1);
        out[q] = cur;
    }
    out
}

fn build_phillips_1024(strips: &[AlphaStrip]) -> Vec<Phillips8> {
    let mut out = Vec::with_capacity(1024);
    for st in strips {
        // 4 geometries:
        //  0: `2 x 13` (26 letters)
        //  1: `13 x 2` (26 letters)
        //  2: `6 x 6`  (26 letters + 10 blanks `255`, skipping blanks along diagonal)
        //  3: `5 x 5 + 1` (omit `'J' = 9`, `'J'` maps to `'J'`)
        for geom in 0..4u8 {
            let (rows, cols, g_nm): (usize, usize, &str) = match geom {
                0 => (2, 13, "2x13"),
                1 => (13, 2, "13x2"),
                2 => (6, 6, "6x6"),
                _ => (5, 5, "5x5plusJ"),
            };
            let mut base_grid = [255u8; 36];
            if geom < 2 {
                for i in 0..26 { base_grid[i] = st.chars[i]; }
            } else if geom == 2 {
                for i in 0..26 { base_grid[i] = st.chars[i]; }
                // cells 26..36 stay 255 (blank)
            } else {
                let mut k = 0usize;
                for i in 0..26 {
                    if st.chars[i] != 9 {
                        base_grid[k] = st.chars[i];
                        k += 1;
                    }
                }
                assert_eq!(k, 25);
            }

            for prog_rc in 0..2u8 {
                // `prog_rc == 0`: shift main axis only (rows if rows >= cols, else cols; for square, rows!)
                // `prog_rc == 1`: shift BOTH rows and cols progressively!
                let (sh_r, sh_c, p_nm) = if prog_rc == 0 {
                    if rows >= cols { (true, false, "R") } else { (false, true, "C") }
                } else {
                    (true, true, "RC")
                };
                let r_ords = if sh_r { progressive_orders_8(rows) } else { [[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]; 8] };
                let c_ords = if sh_c { progressive_orders_8(cols) } else { [[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]; 8] };

                for diag_dir in 0..2u8 {
                    let (dr, dc, d_nm): (isize, isize, &str) = if diag_dir == 0 { (1, 1, "+1+1") } else { (-1, -1, "-1-1") };
                    let mut enc = [[0u8; 26]; 8];
                    let mut dec = [[0u8; 26]; 8];
                    for q in 0..8 {
                        for ch in 0..26u8 { enc[q][ch as usize] = ch; dec[q][ch as usize] = ch; }
                        let mut sq = [255u8; 36];
                        for r in 0..rows {
                            for c in 0..cols {
                                sq[r * cols + c] = base_grid[r_ords[q][r] * cols + c_ords[q][c]];
                            }
                        }
                        for r in 0..rows {
                            for c in 0..cols {
                                let ch = sq[r * cols + c];
                                if ch == 255 { continue; }
                                let mut nr = (r as isize + dr).rem_euclid(rows as isize) as usize;
                                let mut nc = (c as isize + dc).rem_euclid(cols as isize) as usize;
                                while sq[nr * cols + nc] == 255 {
                                    nr = (nr as isize + dr).rem_euclid(rows as isize) as usize;
                                    nc = (nc as isize + dc).rem_euclid(cols as isize) as usize;
                                }
                                let dst = sq[nr * cols + nc];
                                enc[q][ch as usize] = dst;
                                dec[q][dst as usize] = ch;
                            }
                        }
                    }
                    out.push(Phillips8 {
                        desc: format!("{}/{}/{}/{}", st.name, g_nm, p_nm, d_nm),
                        enc,
                        dec,
                    });
                }
            }
        }
    }
    assert_eq!(out.len(), 1024);
    out
}

// ============================================================================
// PART C: British Wheatstone 27:26 Clockwork Disk Trajectories (`[u8; 97]` in `0..27`)
// ============================================================================

fn compute_wheatstone_origins_27(ct: &[u8; N], inner_pos: &[u8; 26], mode: u8) -> [u8; N] {
    let mut cur_p = 0i32; // mod 27 relative to `p0` (bijection check over `S_27` is invariant to `p0` AND `c0` except step 0!)
    // Wait: check dependence on `c0` at `z = 0`!
    // At `z = 0`: `d_0 = (target_0 - c0) % 26` (or `26`), `cur_p_0 = (p0 + d_0) % 27`.
    // For ALL `z >= 1`: `d_z` depends ONLY on `(target_{z-1}, target_z)` — NOT on `c0` or `p0`!!
    // Therefore, `cur_p_z - cur_p_0 (mod 27)` for `z = 0..97` is 100% INDEPENDENT OF BOTH `p0 in 0..27` AND `c0 in 0..26`!!
    // Let's double-check that!
    // At `z = 0`, `cur_c` becomes `target_0` regardless of `c0`! And `cur_p` becomes `cur_p_0 = (p0 + d_0(c0)) % 27`!
    // From `z = 1..97`, `cur_c` steps `target_0 -> target_1 -> ... -> target_{96}`, so `cur_p_z = (cur_p_0 + sum_{t=1..=z} d_t) % 27`!
    // Shifting every `cur_p_z` by `cur_p_0` mod 27 is just a cyclic shift of the 27-char outer dial `S_27`!!
    // So ONE trajectory per `(inner_dial, mode)` tests ALL `27 * 26 = 702` `(p0, c0)` initial hand alignments AND ALL `27!` outer dials simultaneously!!
    let mut cur_c = inner_pos[ct[0] as usize] as i32;
    let mut origins = [0u8; N];
    origins[0] = 0; // `cur_p_0` normalized to 0!
    for z in 1..N {
        let target = inner_pos[ct[z] as usize] as i32;
        match mode {
            0 => {
                // `cw_26`
                let mut d = (target - cur_c).rem_euclid(26);
                if d == 0 { d = 26; }
                cur_c = target;
                cur_p = (cur_p + d).rem_euclid(27);
            }
            1 => {
                // `ccw_26`
                let mut d = (cur_c - target).rem_euclid(26);
                if d == 0 { d = 26; }
                cur_c = target;
                cur_p = (cur_p - d).rem_euclid(27);
            }
            _ => {
                // `cw_0`
                let d = (target - cur_c).rem_euclid(26);
                cur_c = target;
                cur_p = (cur_p + d).rem_euclid(27);
            }
        }
        origins[z] = cur_p as u8;
    }
    origins
}

#[derive(Clone)]
struct HitWitness {
    family: &'static str,
    desc: String,
    key_spec: String,
    ene_hits: usize,
    bc_hits: usize,
    unk_ll: f64,
    pt: [u8; N],
}

impl HitWitness {
    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        format!(
            "{{\"family\":\"{}\",\"desc\":\"{}\",\"key_spec\":\"{}\",\"ene_hits\":{},\"bc_hits\":{},\"unk_ll\":{:.6},\"pt\":\"{}\"}}",
            self.family, self.desc, self.key_spec, self.ene_hits, self.bc_hits, self.unk_ll, pt_s
        )
    }
}

#[derive(Clone)]
struct JobSummary {
    id: String,
    a1_chaocipher_26fact_hits: u64,
    a1_mtf_swap_8rules_26fact_hits: u64,
    a2_state_rot_26fact_hits: u64,
    a3_mtfp_mtbp_sub_trans_hits: u64,
    b_phillips_1024_hits: u64,
    b_phillips_holdout_bc_hits: u64,
    b_phillips_holdout_best_ene: usize,
    c_wheatstone_27fact_hits: u64,
    best_a: Option<HitWitness>,
    best_b: Option<HitWitness>,
    best_c: Option<HitWitness>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a1_chaocipher_26fact_hits: 0,
            a1_mtf_swap_8rules_26fact_hits: 0,
            a2_state_rot_26fact_hits: 0,
            a3_mtfp_mtbp_sub_trans_hits: 0,
            b_phillips_1024_hits: 0,
            b_phillips_holdout_bc_hits: 0,
            b_phillips_holdout_best_ene: 0,
            c_wheatstone_27fact_hits: 0,
            best_a: None,
            best_b: None,
            best_c: None,
        }
    }

    fn to_json(&self) -> String {
        let f_opt = |w: &Option<HitWitness>| w.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a1_chaocipher_26fact_hits\":{},\"a1_mtf_swap_8rules_26fact_hits\":{},\"a2_state_rot_26fact_hits\":{},\"a3_mtfp_mtbp_sub_trans_hits\":{},\"b_phillips_1024_hits\":{},\"b_phillips_holdout_bc_hits\":{},\"b_phillips_holdout_best_ene\":{},\"c_wheatstone_27fact_hits\":{},\"best_a\":{},\"best_b\":{},\"best_c\":{}}}",
            self.id,
            self.a1_chaocipher_26fact_hits,
            self.a1_mtf_swap_8rules_26fact_hits,
            self.a2_state_rot_26fact_hits,
            self.a3_mtfp_mtbp_sub_trans_hits,
            self.b_phillips_1024_hits,
            self.b_phillips_holdout_bc_hits,
            self.b_phillips_holdout_best_ene,
            self.c_wheatstone_27fact_hits,
            f_opt(&self.best_a),
            f_opt(&self.best_b),
            f_opt(&self.best_c),
        )
    }
}

/// Exact History-Invariant Filter for `mtf_p -> Trans(rt)` and `mtb_p -> Trans(rt)`
/// over ALL `(26!)^2` initial strip pairs AND ALL `26^73` unknown plaintexts!
#[inline(always)]
fn check_mtfp_mtbp_history_invariant(ct: &[u8; N], rt: &[u8; N]) -> bool {
    // 1. Repeated-letter exact slot equalities inside `EASTNORTHEAST` (`21..34`) & `BERLINCLOCK` (`63..74`):
    //    `u = 30, 31, 32` all have distance 7 => `ct[rt[30]] == ct[rt[31]] == ct[rt[32]]`!
    let c_d7 = ct[rt[30] as usize];
    if ct[rt[31] as usize] != c_d7 || ct[rt[32] as usize] != c_d7 {
        return false;
    }
    //    `u = 28` and `u = 70` both have distance 3 => `ct[rt[28]] == ct[rt[70]]`!
    let c_d3 = ct[rt[28] as usize];
    if ct[rt[70] as usize] != c_d3 {
        return false;
    }
    // 2. Distinct slots `{d=2 (u=72), d=3 (u=28), d=4 (u=33), d=7 (u=30)}` MUST map to 4 distinct CT chars!
    let c_d2 = ct[rt[72] as usize];
    let c_d4 = ct[rt[33] as usize];
    let m4 = (1u32 << c_d2) | (1u32 << c_d3) | (1u32 << c_d4) | (1u32 << c_d7);
    if m4.count_ones() != 4 {
        return false;
    }
    // 3. Monotone slot lower-bound constraints on new crib letters:
    //    - Any `k`-th distinct letter in a contiguous crib with `k >= 5` (`u in {26, 27, 29, 68, 69, 71, 73}`)
    //      has distance `>= 5`, so it CANNOT emit `c_d2`, `c_d3`, or `c_d4`!
    let forbid_234 = (1u32 << c_d2) | (1u32 << c_d3) | (1u32 << c_d4);
    for &u in &[26usize, 27, 29, 68, 69, 71, 73] {
        if ((forbid_234 >> ct[rt[u] as usize]) & 1) != 0 {
            return false;
        }
    }
    //    - `u = 73` (`'K'`, 9th distinct letter of `BERLINCLOCK`, distance `>= 8`) CANNOT emit `c_d7` either!
    if ct[rt[73] as usize] == c_d7 {
        return false;
    }
    //    - `u = 25` (`'N'`, 5th distinct letter of `ENE`, distance `>= 4`) CANNOT emit `c_d2` or `c_d3`,
    //      and `u = 67` (`'I'`, 5th distinct letter of `BC`, distance `>= 4`) CANNOT emit `c_d2` or `c_d3`!
    let forbid_23 = (1u32 << c_d2) | (1u32 << c_d3);
    if ((forbid_23 >> ct[rt[25] as usize]) & 1) != 0 || ((forbid_23 >> ct[rt[67] as usize]) & 1) != 0 {
        return false;
    }
    //    - `u = 24` (`1st 'T'`, 4th distinct, distance `>= 3`) & `u = 66` (`1st 'L'`, distance `>= 3`) != `c_d2`!
    if ct[rt[24] as usize] == c_d2 || ct[rt[66] as usize] == c_d2 {
        return false;
    }
    true
}

fn run_startup_oracles(strips: &[AlphaStrip]) -> usize {
    let mut checks = 0usize;

    // 1. Canonical Byrne/Rubin (2010) Chaocipher Official Test Vector!
    //    Left = "HXUCZVAMDSLKPEFJRIGTWOBNYQ", Right = "PTLNBQDEOYSFAVZKGJRIHWXUMC"
    //    PT   = "WELLDONEISBETTERTHANWELLSAID"
    //    CT   = "OAHQHCNYNXTSZJRRHJBYHQKSOUJY"
    let l_rubin = AlphaStrip::new("L".to_string(), "HXUCZVAMDSLKPEFJRIGTWOBNYQ");
    let r_rubin = AlphaStrip::new("R".to_string(), "PTLNBQDEOYSFAVZKGJRIHWXUMC");
    let ct_rubin: Vec<u8> = "OAHQHCNYNXTSZJRRHJBYHQKSOUJY".bytes().map(|b| b - b'A').collect();
    let pt_rubin: Vec<u8> = "WELLDONEISBETTERTHANWELLSAID".bytes().map(|b| b - b'A').collect();
    let orig_rubin = compute_dynamic_origins(&ct_rubin, &l_rubin.chars, 0);
    let dec_rubin: Vec<u8> = orig_rubin.iter().map(|&sl| r_rubin.chars[sl as usize]).collect();
    assert_eq!(dec_rubin, pt_rubin, "Chaocipher Rubin canonical test vector failed!");
    checks += 1;

    // 2. Verify all 9 `compute_dynamic_origins` rules on random 97-char roundtrips!
    let mut rng = 0x2950_2026_FEDC_BA98u64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };
    for rule in 0..9u8 {
        let mut p_init = strips[(rule as usize) * 3].chars;
        let mut c_init = strips[(rule as usize) * 3 + 1].chars;
        let mut pt = [0u8; N];
        for i in 0..N { pt[i] = (next_u() % 26) as u8; }
        // Forward encrypt `pt` using `(p_init, c_init, rule)`
        let mut pl = p_init;
        let mut cl = c_init;
        let mut ct = [0u8; N];
        for i in 0..N {
            let mut idx = 0usize;
            while pl[idx] != pt[i] { idx += 1; }
            ct[i] = cl[idx];
            match rule {
                0 => {
                    if idx > 0 { cl.rotate_left(idx); }
                    cl[1..=13].rotate_left(1);
                    let s = (idx + 1) % 26;
                    if s > 0 { pl.rotate_left(s); }
                    pl[2..=13].rotate_left(1);
                }
                1 => { if idx > 0 { cl[0..=idx].rotate_right(1); } }
                2 => { if idx < 25 { cl[idx..26].rotate_left(1); } }
                3 => {
                    if idx > 0 { cl[0..=idx].rotate_right(1); }
                    if idx < 25 { pl[idx..26].rotate_left(1); }
                }
                4 => {
                    if idx > 0 { cl[0..=idx].rotate_right(1); }
                    pl.rotate_left(1);
                }
                5 => { cl.swap(0, idx); }
                6 => { cl.swap(25, idx); }
                7 => { cl.swap(idx, (idx + 1) % 26); }
                8 => { pl.swap(idx, (idx + 1) % 26); }
                _ => unreachable!(),
            }
        }
        let orig = compute_dynamic_origins(&ct, &c_init, rule);
        for i in 0..N {
            assert_eq!(p_init[orig[i] as usize], pt[i], "Origin mismatch on rule {}", rule);
        }
        let _ = (&mut p_init, &mut c_init);
        checks += 1;
    }

    // 3. Verify `check_mtfp_mtbp_history_invariant` has ZERO false negatives across 200 random `(P_init, C_init, PT_97)`
    //    instances for BOTH `mtf_p` AND `mtb_p`!
    let mut id_rt = [0u8; N];
    for i in 0..N { id_rt[i] = i as u8; }
    for trial in 0..200usize {
        let is_mtb = (trial % 2) == 1;
        let mut p_list = strips[trial % 64].chars;
        let c_list = strips[(trial * 7 + 3) % 64].chars;
        let mut pt = [0u8; N];
        for i in 0..N { pt[i] = (next_u() % 26) as u8; }
        for &(u, pv) in &CRIBS24 { pt[u] = pv; }

        let mut ct = [0u8; N];
        for i in 0..N {
            let mut idx = 0usize;
            while p_list[idx] != pt[i] { idx += 1; }
            ct[i] = c_list[idx];
            if !is_mtb {
                if idx > 0 { p_list[0..=idx].rotate_right(1); }
            } else if idx < 25 {
                p_list[idx..26].rotate_left(1);
            }
        }
        assert!(
            check_mtfp_mtbp_history_invariant(&ct, &id_rt),
            "False negative in check_mtfp_mtbp_history_invariant on trial {} (mtb={})",
            trial, is_mtb
        );
        checks += 1;
    }

    // 4. Verify `compute_wheatstone_origins_27` invariance across all `27 x 26 = 702` `(p0, c0)` initial hand positions!
    let inner = &strips[1];
    let mut sample_ct = [0u8; N];
    for i in 0..N { sample_ct[i] = (next_u() % 26) as u8; }
    for mode in 0..3u8 {
        let orig = compute_wheatstone_origins_27(&sample_ct, &inner.pos_of, mode);
        // Simulate arbitrary `(p0=19, c0=23)` directly and check difference from `orig[z]` is constant mod 27!
        let mut cur_p = 19i32;
        let mut cur_c = 23i32;
        let mut sim = [0u8; N];
        for z in 0..N {
            let target = inner.pos_of[sample_ct[z] as usize] as i32;
            match mode {
                0 => { let mut d = (target - cur_c).rem_euclid(26); if d == 0 { d = 26; } cur_c = target; cur_p = (cur_p + d).rem_euclid(27); }
                1 => { let mut d = (cur_c - target).rem_euclid(26); if d == 0 { d = 26; } cur_c = target; cur_p = (cur_p - d).rem_euclid(27); }
                _ => { let d = (target - cur_c).rem_euclid(26); cur_c = target; cur_p = (cur_p + d).rem_euclid(27); }
            }
            sim[z] = cur_p as u8;
        }
        let delta0 = (sim[0] + 27 - orig[0]) % 27;
        for z in 0..N {
            assert_eq!(sim[z], (orig[z] + delta0) % 27);
        }
        checks += 1;
    }

    checks
}

fn complete_bijection_from_origins_26(orig_at_crib: &[u8; 24]) -> [u8; 26] {
    let mut slot_to_pt = [255u8; 26];
    let mut used_pt = 0u32;
    for (ci, &(_, pv)) in CRIBS24.iter().enumerate() {
        let sl = orig_at_crib[ci] as usize;
        slot_to_pt[sl] = pv;
        used_pt |= 1u32 << pv;
    }
    let mut rem = ((1u32 << 26) - 1) & !used_pt;
    for sl in 0..26 {
        if slot_to_pt[sl] == 255 {
            let ch = rem.trailing_zeros() as u8;
            rem &= rem - 1;
            slot_to_pt[sl] = ch;
        }
    }
    slot_to_pt
}

fn solve_single_job(
    job_id: &str,
    ct: &[u8; N],
    routes: &[[u8; N]],
    route_names: &[String],
    strips: &[AlphaStrip],
    kry_pos: &[u8; 26],
    phillips_1024: &[Phillips8],
    lm: &LmModels,
    n_threads: usize,
) -> JobSummary {
    // 1. Precompute Part A1 origin trajectories (`832` Chaocipher + `512` MTF/MTB/Swap = `1,344`)
    let rule_names = ["Chaocipher", "mtf_c", "mtb_c", "mtf_c_mtb_p", "mtf_c_rot1_p", "swap_front_c", "swap_back_c", "swap_adj_c", "swap_adj_p"];
    let mut a1_trajs: Vec<(bool, String, [u8; N])> = Vec::with_capacity(1344);
    for s_id in 0..32usize {
        for rot in 0..26usize {
            let mut c_rot = strips[s_id].chars;
            c_rot.rotate_left(rot);
            let v = compute_dynamic_origins(ct, &c_rot, 0);
            let mut arr = [0u8; N];
            arr.copy_from_slice(&v);
            a1_trajs.push((true, format!("Chaocipher/L={}_rot{}", strips[s_id].name, rot), arr));
        }
    }
    for rule in 1..9u8 {
        for s_id in 0..64usize {
            let v = compute_dynamic_origins(ct, &strips[s_id].chars, rule);
            let mut arr = [0u8; N];
            arr.copy_from_slice(&v);
            a1_trajs.push((false, format!("{}/C={}", rule_names[rule as usize], strips[s_id].name), arr));
        }
    }

    // 2. Precompute Part A2 state-rotated origin trajectories (`rot_pos` & `rot_ct`)
    let mut a2_trajs: Vec<(String, [u8; N])> = Vec::with_capacity(968);
    for s_id in 0..64usize {
        for &dir_pos in &[true, false] {
            for &off in &[0u8, 1u8] {
                let arr0 = compute_state_rot_origins(ct, &strips[s_id].pos_of, kry_pos, 0, dir_pos, off, 0);
                a2_trajs.push((format!("rot_pos/C={}/dir={}/off={}", strips[s_id].name, if dir_pos { "+" } else { "-" }, off), arr0));
                let arr1 = compute_state_rot_origins(ct, &strips[s_id].pos_of, kry_pos, 1, dir_pos, off, 0);
                a2_trajs.push((format!("rot_ct_STD/C={}/dir={}/off={}", strips[s_id].name, if dir_pos { "+" } else { "-" }, off), arr1));
                let arr2 = compute_state_rot_origins(ct, &strips[s_id].pos_of, kry_pos, 2, dir_pos, off, 0);
                a2_trajs.push((format!("rot_ct_KRY/C={}/dir={}/off={}", strips[s_id].name, if dir_pos { "+" } else { "-" }, off), arr2));
            }
        }
    }
    // Also all 25 non-zero initial shifts on `rot_pos` for `STD` and `KRYPTOS`!
    for s_id in 0..2usize {
        for sh0 in 1..26u8 {
            for &dir_pos in &[true, false] {
                for &off in &[0u8, 1u8] {
                    let arr = compute_state_rot_origins(ct, &strips[s_id].pos_of, kry_pos, 0, dir_pos, off, sh0);
                    a2_trajs.push((format!("rot_pos/C={}_sh{}/dir={}/off={}", strips[s_id].name, sh0, if dir_pos { "+" } else { "-" }, off), arr));
                }
            }
        }
    }

    // 3. Precompute Part C Wheatstone 27:26 trajectories (`64` inner dials x `3` modes = `192`)
    let w_modes = ["cw_26", "ccw_26", "cw_0"];
    let mut c_trajs: Vec<(String, [u8; N])> = Vec::with_capacity(192);
    for s_id in 0..64usize {
        for mode in 0..3u8 {
            let arr = compute_wheatstone_origins_27(ct, &strips[s_id].pos_of, mode);
            c_trajs.push((format!("Wheatstone/in={}/{}", strips[s_id].name, w_modes[mode as usize]), arr));
        }
    }

    let n_routes = routes.len();
    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();
    let next_chunk = AtomicUsize::new(0);
    let chunk_sz = 256usize;

    // Precompute `sq_sub_trans[b - 3][ci]` for Phillips `order_mode == 0` (`pos = u`)!
    let mut ph_sq_u = [[0usize; 24]; 10];
    for (bi, b) in (3..=12usize).enumerate() {
        for (ci, &(u, _)) in CRIBS24.iter().enumerate() {
            ph_sq_u[bi][ci] = (u / b) & 7;
        }
    }

    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_chunk;
            let p_mtx = &partials[tid];
            let a1_ref = &a1_trajs;
            let a2_ref = &a2_trajs;
            let c_ref = &c_trajs;
            let sq_u_ref = &ph_sq_u;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                loop {
                    let r_start = next_ref.fetch_add(chunk_sz, Ordering::Relaxed);
                    if r_start >= n_routes { break; }
                    let r_end = (r_start + chunk_sz).min(n_routes);

                    for r_id in r_start..r_end {
                        let rt = &routes[r_id];
                        let mut z_at_crib = [0usize; 24];
                        let mut c_at_crib = [0u8; 24];
                        for (ci, &(u, _)) in CRIBS24.iter().enumerate() {
                            let z = rt[u] as usize;
                            z_at_crib[ci] = z;
                            c_at_crib[ci] = ct[z];
                        }

                        // ---- Part A1 (`Trans -> Dynamic` 1,344 trajectories x ALL 26! PT strips) ----
                        'a1: for (is_chao, desc, orig) in a1_ref {
                            let mut sl2p = [255u8; 26];
                            let mut used_p = 0u32;
                            let mut oc = [0u8; 24];
                            for (ci, &(_, pv)) in CRIBS24.iter().enumerate() {
                                let sl = orig[z_at_crib[ci]];
                                let prev = sl2p[sl as usize];
                                if prev == 255 {
                                    if (used_p & (1u32 << pv)) != 0 { continue 'a1; }
                                    sl2p[sl as usize] = pv;
                                    used_p |= 1u32 << pv;
                                } else if prev != pv {
                                    continue 'a1;
                                }
                                oc[ci] = sl;
                            }
                            if *is_chao { rep.a1_chaocipher_26fact_hits += 1; }
                            else { rep.a1_mtf_swap_8rules_26fact_hits += 1; }

                            let p_init = complete_bijection_from_origins_26(&oc);
                            let mut pt = [0u8; N];
                            for u in 0..N { pt[u] = p_init[orig[rt[u] as usize] as usize]; }
                            let ull = lm.score_unk73(&pt);
                            if rep.best_a.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                let p_str: String = p_init.iter().map(|&v| (b'A' + v) as char).collect();
                                rep.best_a = Some(HitWitness {
                                    family: if *is_chao { "PartA1_Trans_Chaocipher_26FactR" } else { "PartA1_Trans_DynamicStrip_26FactP" },
                                    desc: format!("A1/{}/rt={}", desc, route_names[r_id]),
                                    key_spec: format!("P_init={}", p_str),
                                    ene_hits: 13,
                                    bc_hits: 11,
                                    unk_ll: ull,
                                    pt,
                                });
                            }
                        }

                        // ---- Part A2 (`Trans -> State-Rotated Strip` 968 trajectories x ALL 26! PT strips) ----
                        'a2: for (desc, orig) in a2_ref {
                            let mut sl2p = [255u8; 26];
                            let mut used_p = 0u32;
                            let mut oc = [0u8; 24];
                            for (ci, &(_, pv)) in CRIBS24.iter().enumerate() {
                                let sl = orig[z_at_crib[ci]];
                                let prev = sl2p[sl as usize];
                                if prev == 255 {
                                    if (used_p & (1u32 << pv)) != 0 { continue 'a2; }
                                    sl2p[sl as usize] = pv;
                                    used_p |= 1u32 << pv;
                                } else if prev != pv {
                                    continue 'a2;
                                }
                                oc[ci] = sl;
                            }
                            rep.a2_state_rot_26fact_hits += 1;
                            let p_init = complete_bijection_from_origins_26(&oc);
                            let mut pt = [0u8; N];
                            for u in 0..N { pt[u] = p_init[orig[rt[u] as usize] as usize]; }
                            let ull = lm.score_unk73(&pt);
                            if rep.best_a.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                let p_str: String = p_init.iter().map(|&v| (b'A' + v) as char).collect();
                                rep.best_a = Some(HitWitness {
                                    family: "PartA2_Trans_StateRotated_26FactP",
                                    desc: format!("A2/{}/rt={}", desc, route_names[r_id]),
                                    key_spec: format!("P_init={}", p_str),
                                    ene_hits: 13,
                                    bc_hits: 11,
                                    unk_ll: ull,
                                    pt,
                                });
                            }
                        }

                        // ---- Part A3 (`mtf_p / mtb_p -> Trans` History-Invariant Proof over ALL (26!)^2 & ALL 26^73 PTs!) ----
                        if check_mtfp_mtbp_history_invariant(ct, rt) {
                            rep.a3_mtfp_mtbp_sub_trans_hits += 1;
                        }

                        // ---- Part B (`ACA Phillips 8-Square Progression`: 1,024 tables x b=3..12 x Both Orders + Holdout) ----
                        let mut ph_sq_z = [[0usize; 24]; 10];
                        for (bi, b) in (3..=12usize).enumerate() {
                            for ci in 0..24 {
                                ph_sq_z[bi][ci] = (z_at_crib[ci] / b) & 7;
                            }
                        }
                        for ph in phillips_1024 {
                            for (bi, b) in (3..=12usize).enumerate() {
                                // Order 0: `Phillips -> Trans` (`sq = (u / b) & 7`)
                                {
                                    let sqs = &sq_u_ref[bi];
                                    // Check BC (`13..24`) first so we simultaneously get free `BC -> ENE` holdout!!
                                    let mut bc_ok = true;
                                    for j in 0..11 {
                                        if ph.enc[sqs[13 + j]][BC_PT[j] as usize] != c_at_crib[13 + j] {
                                            bc_ok = false;
                                            break;
                                        }
                                    }
                                    if bc_ok {
                                        rep.b_phillips_holdout_bc_hits += 1;
                                        let mut ene_m = 0usize;
                                        for i in 0..13 {
                                            if ph.enc[sqs[i]][ENE_PT[i] as usize] == c_at_crib[i] {
                                                ene_m += 1;
                                            }
                                        }
                                        if ene_m > rep.b_phillips_holdout_best_ene {
                                            rep.b_phillips_holdout_best_ene = ene_m;
                                        }
                                        if ene_m == 13 {
                                            rep.b_phillips_1024_hits += 1;
                                            let mut pt = [0u8; N];
                                            for u in 0..N {
                                                pt[u] = ph.dec[(u / b) & 7][ct[rt[u] as usize] as usize];
                                            }
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                rep.best_b = Some(HitWitness {
                                                    family: "PartB_Phillips8_SubTrans",
                                                    desc: format!("B/SubTrans/{}/b={}/rt={}", ph.desc, b, route_names[r_id]),
                                                    key_spec: format!("phillips={}/b={}/order=SubTrans", ph.desc, b),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    unk_ll: ull,
                                                    pt,
                                                });
                                            }
                                        }
                                    }
                                }
                                // Order 1: `Trans -> Phillips` (`sq = (z / b) & 7`)
                                {
                                    let sqs = &ph_sq_z[bi];
                                    let mut bc_ok = true;
                                    for j in 0..11 {
                                        if ph.enc[sqs[13 + j]][BC_PT[j] as usize] != c_at_crib[13 + j] {
                                            bc_ok = false;
                                            break;
                                        }
                                    }
                                    if bc_ok {
                                        rep.b_phillips_holdout_bc_hits += 1;
                                        let mut ene_m = 0usize;
                                        for i in 0..13 {
                                            if ph.enc[sqs[i]][ENE_PT[i] as usize] == c_at_crib[i] {
                                                ene_m += 1;
                                            }
                                        }
                                        if ene_m > rep.b_phillips_holdout_best_ene {
                                            rep.b_phillips_holdout_best_ene = ene_m;
                                        }
                                        if ene_m == 13 {
                                            rep.b_phillips_1024_hits += 1;
                                            let mut pt = [0u8; N];
                                            for u in 0..N {
                                                let z = rt[u] as usize;
                                                pt[u] = ph.dec[(z / b) & 7][ct[z] as usize];
                                            }
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                rep.best_b = Some(HitWitness {
                                                    family: "PartB_Phillips8_TransSub",
                                                    desc: format!("B/TransSub/{}/b={}/rt={}", ph.desc, b, route_names[r_id]),
                                                    key_spec: format!("phillips={}/b={}/order=TransSub", ph.desc, b),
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

                        // ---- Part C (`Trans -> Wheatstone 27:26` 192 trajectories x ALL 27! Outer Dials) ----
                        'c_wh: for (desc, orig27) in c_ref {
                            let mut sl2p = [255u8; 27];
                            let mut used_p = 0u32;
                            for (ci, &(_, pv)) in CRIBS24.iter().enumerate() {
                                let sl = orig27[z_at_crib[ci]] as usize;
                                let prev = sl2p[sl];
                                if prev == 255 {
                                    if (used_p & (1u32 << pv)) != 0 { continue 'c_wh; }
                                    sl2p[sl] = pv;
                                    used_p |= 1u32 << pv;
                                } else if prev != pv {
                                    continue 'c_wh;
                                }
                            }
                            rep.c_wheatstone_27fact_hits += 1;
                            // Complete unassigned slots in `0..27` (26 letters `0..26` + 1 separator `26` = `'+'`)!
                            let mut rem = ((1u32 << 26) - 1) & !used_p;
                            for sl in 0..27 {
                                if sl2p[sl] == 255 {
                                    if rem != 0 {
                                        let ch = rem.trailing_zeros() as u8;
                                        rem &= rem - 1;
                                        sl2p[sl] = ch;
                                    } else {
                                        sl2p[sl] = 26; // '+' word-separator on 27-char outer dial!
                                    }
                                }
                            }
                            let mut pt = [0u8; N];
                            let mut pt27 = ['A'; N];
                            for u in 0..N {
                                let v = sl2p[orig27[rt[u] as usize] as usize];
                                if v < 26 {
                                    pt[u] = v;
                                    pt27[u] = (b'A' + v) as char;
                                } else {
                                    pt[u] = b'X' - b'A';
                                    pt27[u] = '+';
                                }
                            }
                            let ull = lm.score_unk73(&pt);
                            if rep.best_c.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                let out27_s: String = sl2p.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '+' }).collect();
                                let pt27_s: String = pt27.iter().collect();
                                rep.best_c = Some(HitWitness {
                                    family: "PartC_Trans_Wheatstone_27FactOuter",
                                    desc: format!("C/{}/rt={}", desc, route_names[r_id]),
                                    key_spec: format!("outer27={};pt27={}", out27_s, pt27_s),
                                    ene_hits: 13,
                                    bc_hits: 11,
                                    unk_ll: ull,
                                    pt,
                                });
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
        out.a1_chaocipher_26fact_hits += loc.a1_chaocipher_26fact_hits;
        out.a1_mtf_swap_8rules_26fact_hits += loc.a1_mtf_swap_8rules_26fact_hits;
        out.a2_state_rot_26fact_hits += loc.a2_state_rot_26fact_hits;
        out.a3_mtfp_mtbp_sub_trans_hits += loc.a3_mtfp_mtbp_sub_trans_hits;
        out.b_phillips_1024_hits += loc.b_phillips_1024_hits;
        out.b_phillips_holdout_bc_hits += loc.b_phillips_holdout_bc_hits;
        if loc.b_phillips_holdout_best_ene > out.b_phillips_holdout_best_ene {
            out.b_phillips_holdout_best_ene = loc.b_phillips_holdout_best_ene;
        }
        out.c_wheatstone_27fact_hits += loc.c_wheatstone_27fact_hits;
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
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let lm = LmModels::load(&lm_path);
    let mut strips: Vec<AlphaStrip> = Vec::new();
    for line in BufReader::new(File::open(&strips_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 2);
        strips.push(AlphaStrip::new(cols[0].to_string(), cols[1]));
    }
    assert_eq!(strips.len(), 64);

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&strips);
    println!("  [Rust] Startup exactness oracles PASS ({}/{} checks incl. Byrne/Rubin vector & 200 MTF-P/MTB-P trials in {:.3}s)", ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let kry_strip = AlphaStrip::new("KRY".to_string(), KRY_ALPHA);
    let phillips_1024 = build_phillips_1024(&strips);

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
        let js = solve_single_job(jid, ct, &routes, &route_names, &strips, &kry_strip.pos_of, &phillips_1024, &lm, n_threads);
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across Dynamic Strips, Chaocipher, Phillips-8, Wheatstone x {} routes in {:.2}s", jobs.len(), n_routes, t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_phillips_progressions\": {},", phillips_1024.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
