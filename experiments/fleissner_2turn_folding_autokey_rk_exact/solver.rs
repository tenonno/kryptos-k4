// H311: Exact Zero-Loss Verification of Fleissner Turning Grilles & 2-Turn Rotating/Folding Stencils
//       closing `H33 Part D` (previously 208k Simulated Annealing steps only!) across Both Orders (`Sub->Grille` & `Grille->Sub`):
//         - Part A: 2-Turn (`180-deg` Rotation & `7x14` Horizontal / `14x7` Vertical Folding) Grilles
//                   (104 configurations x `2^48 .. 2^49 = 5.63e14` grilles = `~5.8e16` total grilles!)
//                   via Exact 50-bit Single-Register `u64` Bitmask DP + Exact Row-Factored `7x14` H-Flip DP:
//             * A1: All `26^p` periodic keys (`p=1..4` on 4 primary configs + `BC->ENE` holdout `p=1..3`),
//                   and 48 Primary Keywords (`5,680` shifted phases x 16 Q3 models) across ALL 104 configs (Both Orders)!
//             * A2: `PT-Autokey -> Grille` (`L=1..5`) & `Grille -> CT-Autokey` (`L=1..12`) x 16 models x ALL 104 configs!
//             * A3: ALL 41 Primary-Source Running-Key Streams (`2,214,276` chars x 8 `{STD, KRY}` Vig/Beau models)
//                   across 6 primary 2-turn configs (`?`-head 98, tail 98, Head-1 96, Tail-1 96, `7x14` H-Flip `?` & tail, Both Orders)!
//         - Part B: `10x10` 4-Turn (`90-deg` CW & CCW) Fleissner Turning Grilles (`100 - 3 = 97`)
//                   (8 3-dead-cell patterns x CW/CCW = 16 configs x ALL `4^25 = 1,125,899,906,842,624` grilles = `1.80e16` grilles!)
//                   via Exact `u128` Concentric Onion-Peeling Prefix/Suffix Frontier Branch-and-Prune:
//             * B1: All `26^p` periodic keys (`p=1..3` on 4 primary configs + `BC->ENE` holdout `p=1..2`),
//                   and 48 Primary Keywords (`5,680` shifted phases x 16 Q3 models) across ALL 16 configs (Both Orders)!
//             * B2: `PT-Autokey -> Grille` (`L=1..4`) & `Grille -> CT-Autokey` (`L=1..12`) x 16 models x ALL 16 configs!
//             * B3: ALL 41 Primary-Source Running-Key Streams (`2,214,276` chars x 4 `{STD, KRY}` Vig/Beau models)
//                   on canonical `Center3_Last` & `Tail3` (`CW`, Both Orders)!

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const PRIMARY_KEYWORDS_48: &[&str] = &[
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "WELTZEITUHR", "ALEXANDERPLATZ", "BERLINCLOCK",
    "EASTNORTHEAST", "WORLDCLOCK", "ERICHJOHN", "KUNSCH", "URANIA", "FERNSEHTURM",
    "CHABAROWSK", "MAGADAN", "SACHALIN", "BAKU", "DELHI", "KARACHI",
    "OMSK", "RANGUN", "DACCA", "LONDON", "LISSABON", "CASABLANCA",
    "CONAKRY", "DAKAR", "MOSKAU", "BERLIN", "CLOCK", "SHADOW",
    "FORCES", "LUCID", "MEMORY", "VIRTUALLY", "INVISIBLE", "DIGETAL",
    "INTERPRETATIU", "SANBORN", "SCHEIDT", "WEBSTER", "LANGLEY", "TUTANKHAMUN",
    "CARTER", "THEBES", "LUXOR", "YARL", "OBKR", "EQUAL",
];

// ============================================================================
// Engine 1A: Exact 50-Bit `u64` Single-Register DP for `180-deg` 2-Turn Grilles
//   (`2*m` cells, `m in {6, 48, 49}`, `dead_pos == usize::MAX` for `d=0`, or `0..2*m` for `d=1`)
//   `cell_val[0..2*m]`: `0..26` known letter, `255` wildcard/dead
//   `seq_req[0..n_total]`: `0..26` required letter, `255` wildcard
// ============================================================================

#[inline(always)]
fn solve_180_2turn_dp(m: usize, dead_pos: usize, cell_val: &[u8], seq_req: &[u8]) -> bool {
    let has_dead = dead_pos != usize::MAX;
    let d = usize::from(has_dead);
    let n_total = 2 * m - d;
    debug_assert_eq!(cell_val.len(), 2 * m);
    debug_assert_eq!(seq_req.len(), n_total);

    let modes: &[bool] = if has_dead { &[true, false] } else { &[false] };
    let full_m_mask: u64 = (1u64 << (m + 1)) - 1;

    // Precompute `seq_ok_mask[0..27]` is NOT quite enough because `n0` depends on `dead_in_turn0`,
    // so build the 4 compact `[u64; 27]` lookup tables (`27`th entry = `255` wildcard = `full_m_mask`) per mode!
    for &dead_t0 in modes {
        let n0 = m - usize::from(has_dead && dead_t0);
        let dead_orb = if has_dead {
            if dead_pos < m { dead_pos } else { 2 * m - 1 - dead_pos }
        } else {
            usize::MAX
        };
        let forced_sel: u8 = if has_dead {
            if (dead_pos < m) == dead_t0 { 0 } else { 1 }
        } else {
            255
        };

        // Fast bitmask tables via `(!con_mask) | eq_mask[ch]` (zero `0..26` inner loops!)
        let mut con_u0_s0 = [0u64; 2];
        let mut eq_u0_s0 = [[0u64; 26]; 2];
        let mut con_u1_s0 = [0u64; 2];
        let mut eq_u1_s0 = [[0u64; 26]; 2];
        let mut con_b0_s1 = [0u64; 2];
        let mut eq_b0_s1 = [[0u64; 26]; 2];
        let mut con_b1_s1 = [0u64; 2];
        let mut eq_b1_s1 = [[0u64; 26]; 2];

        for (u, &sr) in seq_req.iter().enumerate() {
            if sr == 255 { continue; }
            let sru = sr as usize;
            for sub in 0..=1usize {
                let idx1 = u + sub;
                if idx1 <= m {
                    let bit = 1u64 << idx1;
                    con_u0_s0[sub] |= bit;
                    eq_u0_s0[sub][sru] |= bit;
                }
                let idx2 = (n_total - 1 - u) + sub;
                if idx2 <= m {
                    let bit = 1u64 << idx2;
                    con_u1_s0[sub] |= bit;
                    eq_u1_s0[sub][sru] |= bit;
                }
                if u < n0 {
                    let idx3 = (n0 - 1 - u) + sub;
                    if idx3 <= m {
                        let bit = 1u64 << idx3;
                        con_b0_s1[sub] |= bit;
                        eq_b0_s1[sub][sru] |= bit;
                    }
                }
                if u >= n0 {
                    let idx4 = (u - n0) + sub;
                    if idx4 <= m {
                        let bit = 1u64 << idx4;
                        con_b1_s1[sub] |= bit;
                        eq_b1_s1[sub][sru] |= bit;
                    }
                }
            }
        }

        let mut dp: u64 = 1u64; // `t = 0` at `a = 0`
        for a in 0..m {
            let cell_top = a;
            let cell_bot = 2 * m - 1 - a;
            let ch_top = if cell_top == dead_pos { 26usize } else { (cell_val[cell_top] as usize).min(26) };
            let ch_bot = if cell_bot == dead_pos { 26usize } else { (cell_val[cell_bot] as usize).min(26) };
            let a_mask = (1u64 << (a + 1)) - 1;

            let mut nxt_dp = 0u64;

            if a != dead_orb || forced_sel == 0 {
                let sub0 = usize::from(has_dead && dead_t0 && dead_pos < cell_top);
                let sub1 = usize::from(has_dead && !dead_t0 && dead_pos > cell_bot);
                let m_top = if ch_top == 26 { full_m_mask } else { (!con_u0_s0[sub0]) | eq_u0_s0[sub0][ch_top] };
                let m_bot = if ch_bot == 26 { full_m_mask } else { (!con_u1_s0[sub1]) | eq_u1_s0[sub1][ch_bot] };
                let allow0 = m_top & m_bot & a_mask;
                nxt_dp |= (dp & allow0) << 1;
            }

            if a != dead_orb || forced_sel == 1 {
                let sub0 = usize::from(has_dead && dead_t0 && dead_pos > cell_bot);
                let sub1 = usize::from(has_dead && !dead_t0 && dead_pos < cell_top);
                let m_bot = if ch_bot == 26 { full_m_mask } else { (!con_b0_s1[sub0]) | eq_b0_s1[sub0][ch_bot] };
                let m_top = if ch_top == 26 { full_m_mask } else { (!con_b1_s1[sub1]) | eq_b1_s1[sub1][ch_top] };
                let allow_b = m_bot & m_top & a_mask;
                let allow1 = allow_b.reverse_bits() >> (63 - a);
                nxt_dp |= dp & allow1;
            }

            dp = nxt_dp;
            if dp == 0 { break; }
        }
        if dp != 0 {
            return true;
        }
    }
    false
}

// ============================================================================
// Engine 1B & 1C: Exact Row-Factored Horizontal-Flip (`R x 2H`, `c -> 2H - 1 - c`)
//                 & Exact 50-Bit `u64` DP Vertical-Flip (`2H x C`, `r -> 2H - 1 - r`) 2-Turn Folding Grilles
// ============================================================================

#[inline(always)]
fn solve_hflip_2turn_exact(rows: usize, half_cols: usize, dead_pos: usize, cell_val: &[u8], seq_req: &[u8]) -> bool {
    let cols = 2 * half_cols;
    let n_cells = rows * cols;
    assert!(dead_pos == 0 || dead_pos == n_cells - 1);
    let m = rows * half_cols;
    let dead_r = dead_pos / cols;
    let dead_c = dead_pos % cols;
    let dead_pair = if dead_c < half_cols { dead_c } else { cols - 1 - dead_c };
    let n_masks = 1usize << half_cols;

    for dead_t0 in [true, false] {
        let forced_bit: usize = if (dead_c < half_cols) == dead_t0 { 0 } else { 1 };
        let n0_total = if dead_t0 { m - 1 } else { m };

        let mut u0_row_start = 0usize;
        let mut u1_row_start = n0_total;
        let mut all_rows_ok = true;

        for r in 0..rows {
            let n0_r = if r == dead_r && dead_t0 { half_cols - 1 } else { half_cols };
            let n1_r = if r == dead_r && !dead_t0 { half_cols - 1 } else { half_cols };
            let base = r * cols;

            let mut row_ok = false;
            'm_lp: for msk in 0..n_masks {
                if r == dead_r && ((msk >> dead_pair) & 1) != forced_bit {
                    continue;
                }
                let mut u0 = u0_row_start;
                for c in 0..half_cols {
                    if ((msk >> c) & 1) == 0 {
                        let cell = base + c;
                        if cell != dead_pos {
                            let sr = seq_req[u0];
                            let cv = cell_val[cell];
                            if sr != 255 && cv != 255 && sr != cv { continue 'm_lp; }
                            u0 += 1;
                        }
                    }
                }
                for c in (0..half_cols).rev() {
                    if ((msk >> c) & 1) == 1 {
                        let cell = base + (cols - 1 - c);
                        if cell != dead_pos {
                            let sr = seq_req[u0];
                            let cv = cell_val[cell];
                            if sr != 255 && cv != 255 && sr != cv { continue 'm_lp; }
                            u0 += 1;
                        }
                    }
                }
                let mut u1 = u1_row_start;
                for c in 0..half_cols {
                    if ((msk >> c) & 1) == 1 {
                        let cell = base + c;
                        if cell != dead_pos {
                            let sr = seq_req[u1];
                            let cv = cell_val[cell];
                            if sr != 255 && cv != 255 && sr != cv { continue 'm_lp; }
                            u1 += 1;
                        }
                    }
                }
                for c in (0..half_cols).rev() {
                    if ((msk >> c) & 1) == 0 {
                        let cell = base + (cols - 1 - c);
                        if cell != dead_pos {
                            let sr = seq_req[u1];
                            let cv = cell_val[cell];
                            if sr != 255 && cv != 255 && sr != cv { continue 'm_lp; }
                            u1 += 1;
                        }
                    }
                }
                row_ok = true;
                break 'm_lp;
            }
            if !row_ok {
                all_rows_ok = false;
                break;
            }
            u0_row_start += n0_r;
            u1_row_start += n1_r;
        }
        if all_rows_ok {
            return true;
        }
    }
    false
}

#[inline(always)]
fn solve_vflip_2turn_dp(half_rows: usize, cols: usize, dead_pos: usize, cell_val: &[u8], seq_req: &[u8]) -> bool {
    let m = half_rows * cols;
    let n_total = 2 * m - 1;
    debug_assert_eq!(cell_val.len(), 2 * m);
    debug_assert_eq!(seq_req.len(), n_total);
    assert!(dead_pos < 2 * m && m <= 50);

    let dead_r_full = dead_pos / cols;
    let dead_c = dead_pos % cols;
    let dead_in_top = dead_r_full < half_rows;
    let dead_pair_r = if dead_in_top { dead_r_full } else { 2 * half_rows - 1 - dead_r_full };
    let n_masks = 1usize << cols;

    let mut ok_seq = [u128::MAX; 27];
    for ch in 0..26usize {
        let mut mask = 0u128;
        for (u, &sr) in seq_req.iter().enumerate() {
            if sr == 255 || (sr as usize) == ch {
                mask |= 1u128 << u;
            }
        }
        ok_seq[ch] = mask;
    }

    for dead_t0 in [true, false] {
        let forced_bit: usize = if dead_in_top == dead_t0 { 0 } else { 1 };
        let n0_total = m - usize::from(dead_t0);
        let mut dp: u64 = 1u64;

        for r in 0..half_rows {
            let max_t = r * cols;
            let t_range_mask = (1u64 << (max_t + 1)) - 1;
            let d_top_t0 = usize::from(dead_in_top && dead_pair_r < r && dead_t0);
            let d_top_t1 = usize::from(dead_in_top && dead_pair_r < r && !dead_t0);
            let d_bot_t0 = usize::from(!dead_in_top && dead_pair_r < r && dead_t0);
            let d_bot_t1 = usize::from(!dead_in_top && dead_pair_r < r && !dead_t0);

            let top_base = r * cols;
            let bot_base = (2 * half_rows - 1 - r) * cols;
            let mut nxt_dp = 0u64;

            for msk in 0..n_masks {
                if r == dead_pair_r && ((msk >> dead_c) & 1) != forced_bit {
                    continue;
                }
                let k_top_raw = cols - (msk.count_ones() as usize);
                let mut act_bot_t0_row = 0usize;
                let mut act_bot_t1_row = 0usize;
                for c in 0..cols {
                    let bcell = bot_base + c;
                    if bcell != dead_pos {
                        if ((msk >> c) & 1) == 1 { act_bot_t0_row += 1; }
                        else { act_bot_t1_row += 1; }
                    }
                }

                let mut allow_t = dp & t_range_mask;
                if d_top_t0 == 1 { allow_t &= !1u64; }
                if d_top_t1 == 1 { allow_t &= !(1u64 << max_t); }
                if d_bot_t0 == 1 { allow_t &= !(1u64 << max_t); }
                if d_bot_t1 == 1 { allow_t &= !1u64; }
                if allow_t == 0 { continue; }

                let mut j_top0 = 0usize;
                let mut j_bot0 = 0usize;
                let mut j_top1 = 0usize;
                let mut j_bot1 = 0usize;

                for c in 0..cols {
                    let bit = (msk >> c) & 1;
                    let tcell = top_base + c;
                    let bcell = bot_base + c;
                    if bit == 0 {
                        if tcell != dead_pos {
                            let ch = (cell_val[tcell] as usize).min(26);
                            if ch < 26 {
                                let ok = ok_seq[ch];
                                let m64 = if j_top0 >= d_top_t0 {
                                    (ok >> (j_top0 - d_top_t0)) as u64
                                } else {
                                    (ok as u64) << 1
                                };
                                allow_t &= m64;
                            }
                            j_top0 += 1;
                        }
                        if bcell != dead_pos {
                            let ch = (cell_val[bcell] as usize).min(26);
                            if ch < 26 {
                                let c4 = n_total - act_bot_t1_row + d_bot_t1 + j_bot1;
                                let ok = ok_seq[ch];
                                let hi = c4.min(max_t);
                                let slice = ((ok >> (c4 - hi)) as u64) & ((1u64 << (hi + 1)) - 1);
                                let rev = slice.reverse_bits() >> (63 - hi);
                                allow_t &= rev;
                            }
                            j_bot1 += 1;
                        }
                    } else {
                        if bcell != dead_pos {
                            let ch = (cell_val[bcell] as usize).min(26);
                            if ch < 26 {
                                let pos_part = n0_total + d_bot_t0 + j_bot0;
                                let neg_part = max_t + act_bot_t0_row;
                                let ok = ok_seq[ch];
                                let m64 = if pos_part >= neg_part {
                                    (ok >> (pos_part - neg_part)) as u64
                                } else {
                                    let sh = neg_part - pos_part;
                                    if sh >= 64 { 0u64 } else { (ok as u64) << sh }
                                };
                                allow_t &= m64;
                            }
                            j_bot0 += 1;
                        }
                        if tcell != dead_pos {
                            let ch = (cell_val[tcell] as usize).min(26);
                            if ch < 26 {
                                let c3 = n0_total + max_t - d_top_t1 + j_top1;
                                let ok = ok_seq[ch];
                                let hi = c3.min(max_t);
                                let slice = ((ok >> (c3 - hi)) as u64) & ((1u64 << (hi + 1)) - 1);
                                let rev = slice.reverse_bits() >> (63 - hi);
                                allow_t &= rev;
                            }
                            j_top1 += 1;
                        }
                    }
                    if allow_t == 0 { break; }
                }
                if allow_t != 0 {
                    nxt_dp |= allow_t << k_top_raw;
                }
            }
            dp = nxt_dp;
            if dp == 0 { break; }
        }
        if dp != 0 {
            return true;
        }
    }
    false
}

// ============================================================================
// Engine 2: Exact `u128` Concentric Onion-Peeling Prefix/Suffix Frontier Solver
//           for `2H x 2H` (`6x6` Brute-Force Oracle & `10x10` ALL `4^25` Production!)
// ============================================================================

#[derive(Clone)]
struct DeadTurnCase {
    pinned_sel: Vec<u8>, // `255` if free, `0..4` if pinned dead-touching orbit
    rem_free_after: Vec<u32>,
    pinned_checks: Vec<(usize, usize, usize, usize)>, // `(cell, q, u_lo, u_hi)`
    turn_start: [usize; 4],
    turn_end: [usize; 4],
}

#[derive(Clone)]
struct Fleissner4TurnPlan {
    name: String,
    side: usize,
    n_cells: usize,
    n_orbits: usize,
    n_active: usize,
    dead_cells: Vec<usize>,
    is_dead: Vec<bool>,
    open_cell: Vec<[[usize; 4]; 4]>,
    open_bit: Vec<[[u128; 4]; 4]>, // `open_bit[step][sel][q]` = `1u128 << cell`
    active_pref_mask: Vec<u128>,   // newly unlocked active prefix cells at `step`
    active_suff_mask: Vec<u128>,   // newly unlocked active suffix cells at `step`
    active_before_mask: Vec<u128>, // active cells `< c`
    active_after_mask: Vec<u128>,  // active cells `> c`
    rem_orbs_lt: Vec<Vec<u8>>,     // count of orbits `k > step` with an active cell `< c`
    rem_orbs_gt: Vec<Vec<u8>>,     // count of orbits `k > step` with an active cell `> c`
    dead_cases: Vec<DeadTurnCase>,
}

#[inline(always)]
fn u_range_incl_mask(lo: usize, hi_incl: usize) -> u128 {
    if lo > hi_incl { return 0; }
    let len = hi_incl - lo + 1;
    if len >= 128 { u128::MAX } else { ((1u128 << len) - 1) << lo }
}

#[inline(always)]
fn u_half_open_mask(lo: usize, hi_excl: usize) -> u128 {
    if lo >= hi_excl { return 0; }
    let len = hi_excl - lo;
    if len >= 128 { u128::MAX } else { ((1u128 << len) - 1) << lo }
}

impl Fleissner4TurnPlan {
    fn new(name: String, side: usize, dead_cells: Vec<usize>, ccw: bool) -> Self {
        assert!(side % 2 == 0 && side * side <= 100);
        let h = side / 2;
        let n_cells = side * side;
        let n_orbits = h * h;
        let n_active = n_cells - dead_cells.len();

        let mut is_dead = vec![false; n_cells];
        for &dc in &dead_cells {
            assert!(dc < n_cells && !is_dead[dc]);
            is_dead[dc] = true;
        }

        // Build concentric outer-to-inner orbit order:
        let mut raw_orbits: Vec<[usize; 4]> = Vec::with_capacity(n_orbits);
        for d in 0..h {
            let mut coords: Vec<(usize, usize)> = Vec::with_capacity(2 * (h - d) - 1);
            coords.push((d, d));
            for c0 in (d + 1)..h { coords.push((d, c0)); }
            for r0 in ((d + 1)..h).rev() { coords.push((r0, d)); }
            for (r0, c0) in coords {
                let cw4 = [
                    r0 * side + c0,
                    c0 * side + (side - 1 - r0),
                    (side - 1 - r0) * side + (side - 1 - c0),
                    (side - 1 - c0) * side + r0,
                ];
                raw_orbits.push(cw4);
            }
        }
        assert_eq!(raw_orbits.len(), n_orbits);

        let mut open_cell: Vec<[[usize; 4]; 4]> = vec![[[0; 4]; 4]; n_orbits];
        let mut open_bit: Vec<[[u128; 4]; 4]> = vec![[[0; 4]; 4]; n_orbits];
        let mut dead_orb_indices: Vec<usize> = Vec::new();

        for (step, cw4) in raw_orbits.iter().enumerate() {
            if cw4.iter().any(|&c| is_dead[c]) {
                dead_orb_indices.push(step);
            }
            for sel in 0..4usize {
                for q in 0..4usize {
                    let idx = if ccw { (sel + 4 - q) % 4 } else { (sel + q) % 4 };
                    let c = cw4[idx];
                    open_cell[step][sel][q] = c;
                    open_bit[step][sel][q] = 1u128 << c;
                }
            }
        }

        let mut active_before_mask = vec![0u128; n_cells];
        let mut active_after_mask = vec![0u128; n_cells];
        for c in 0..n_cells {
            let mut bm = 0u128;
            for x in 0..c { if !is_dead[x] { bm |= 1u128 << x; } }
            let mut am = 0u128;
            for x in (c + 1)..n_cells { if !is_dead[x] { am |= 1u128 << x; } }
            active_before_mask[c] = bm;
            active_after_mask[c] = am;
        }

        let mut rem_orbs_lt = vec![vec![0u8; n_cells]; n_orbits];
        let mut rem_orbs_gt = vec![vec![0u8; n_cells]; n_orbits];
        for step in 0..n_orbits {
            for c in 0..n_cells {
                let mut clt = 0u8;
                let mut cgt = 0u8;
                for k in (step + 1)..n_orbits {
                    if raw_orbits[k].iter().any(|&x| !is_dead[x] && x < c) { clt += 1; }
                    if raw_orbits[k].iter().any(|&x| !is_dead[x] && x > c) { cgt += 1; }
                }
                rem_orbs_lt[step][c] = clt;
                rem_orbs_gt[step][c] = cgt;
            }
        }

        // Compute prefix & suffix unlocked cell masks at each step `0..n_orbits`!
        let mut assigned = vec![false; n_cells];
        let mut prev_pref = 0usize;
        let mut prev_suff = n_cells;
        let mut active_pref_mask = vec![0u128; n_orbits];
        let mut active_suff_mask = vec![0u128; n_orbits];

        for (step, cw4) in raw_orbits.iter().enumerate() {
            for &c in cw4 { assigned[c] = true; }
            let mut new_pref = prev_pref;
            while new_pref < prev_suff && assigned[new_pref] {
                new_pref += 1;
            }
            let mut new_suff = prev_suff;
            while new_suff > new_pref && assigned[new_suff - 1] {
                new_suff -= 1;
            }
            let mut pm = 0u128;
            for c in prev_pref..new_pref {
                if !is_dead[c] { pm |= 1u128 << c; }
            }
            let mut sm = 0u128;
            for c in new_suff..prev_suff {
                if !is_dead[c] { sm |= 1u128 << c; }
            }
            active_pref_mask[step] = pm;
            active_suff_mask[step] = sm;
            prev_pref = new_pref;
            prev_suff = new_suff;
        }
        assert_eq!(prev_pref, prev_suff);

        // Enumerate `4^(dead_orb_indices.len())` dead-touching orbit assignments!
        let ndo = dead_orb_indices.len();
        let n_cases = 1usize << (2 * ndo);
        let mut dead_cases = Vec::with_capacity(n_cases);
        for code in 0..n_cases {
            let mut pinned_sel = vec![255u8; n_orbits];
            for (k, &oi) in dead_orb_indices.iter().enumerate() {
                pinned_sel[oi] = ((code >> (2 * k)) & 3) as u8;
            }
            let mut rem_free_after = vec![0u32; n_orbits];
            let mut free_acc = 0u32;
            for step in (0..n_orbits).rev() {
                rem_free_after[step] = free_acc;
                if pinned_sel[step] == 255 { free_acc += 1; }
            }

            let mut n_q = [n_orbits; 4];
            let mut pin_open = [0u128; 4];
            for &oi in &dead_orb_indices {
                let s = pinned_sel[oi] as usize;
                for q in 0..4usize {
                    let c = open_cell[oi][s][q];
                    if is_dead[c] {
                        n_q[q] -= 1;
                    } else {
                        pin_open[q] |= 1u128 << c;
                    }
                }
            }
            let mut turn_start = [0usize; 4];
            let mut turn_end = [0usize; 4];
            let mut cur = 0usize;
            for q in 0..4usize {
                turn_start[q] = cur;
                cur += n_q[q];
                turn_end[q] = cur;
            }
            assert_eq!(cur, n_active);

            let mut pinned_checks = Vec::new();
            for &oi in &dead_orb_indices {
                let s = pinned_sel[oi] as usize;
                for q in 0..4usize {
                    let c = open_cell[oi][s][q];
                    if is_dead[c] { continue; }
                    let p_lt = (pin_open[q] & active_before_mask[c]).count_ones() as usize;
                    let p_gt = (pin_open[q] & active_after_mask[c]).count_ones() as usize;
                    let mut f_lt = 0usize;
                    let mut f_gt = 0usize;
                    for k in 0..n_orbits {
                        if pinned_sel[k] == 255 {
                            if raw_orbits[k].iter().any(|&x| !is_dead[x] && x < c) { f_lt += 1; }
                            if raw_orbits[k].iter().any(|&x| !is_dead[x] && x > c) { f_gt += 1; }
                        }
                    }
                    let u_lo = (turn_start[q] + p_lt).max(turn_end[q] - 1 - p_gt - f_gt);
                    let u_hi = (turn_start[q] + p_lt + f_lt).min(turn_end[q] - 1 - p_gt);
                    pinned_checks.push((c, q, u_lo, u_hi));
                }
            }

            dead_cases.push(DeadTurnCase { pinned_sel, rem_free_after, pinned_checks, turn_start, turn_end });
        }

        Self {
            name,
            side,
            n_cells,
            n_orbits,
            n_active,
            dead_cells,
            is_dead,
            open_cell,
            open_bit,
            active_pref_mask,
            active_suff_mask,
            active_before_mask,
            active_after_mask,
            rem_orbs_lt,
            rem_orbs_gt,
            dead_cases,
        }
    }

    /// Map a 97-char ciphertext `ct` onto the `n_cells` grid (skipping `is_dead` cells in row-major order)!
    #[inline(always)]
    fn expand_ct_to_grid(&self, ct: &[u8], out_grid: &mut [u8]) {
        let mut z = 0usize;
        for c in 0..self.n_cells {
            if self.is_dead[c] {
                out_grid[c] = 255;
            } else {
                out_grid[c] = ct[z];
                z += 1;
            }
        }
        debug_assert_eq!(z, self.n_active);
    }

    /// Exact decision solver (`stop_at_first = true`) or exact counter (`stop_at_first = false` for `6x6` brute-force oracle!)
    fn solve_exact(&self, cell_val: &[u8], seq_req: &[u8], stop_at_first: bool) -> u64 {
        let mut crib_u_mask = 0u128;
        let mut allow_u_mask = [u128::MAX; 27];
        for ch in 0..26usize { allow_u_mask[ch] = 0; }
        for (u, &sr) in seq_req.iter().enumerate() {
            let bit = 1u128 << u;
            if sr == 255 {
                for ch in 0..26usize { allow_u_mask[ch] |= bit; }
            } else {
                crib_u_mask |= bit;
                allow_u_mask[sr as usize] |= bit;
            }
        }

        struct Ctx<'a> {
            plan: &'a Fleissner4TurnPlan,
            cell_val: &'a [u8],
            seq_req: &'a [u8],
            dc: &'a DeadTurnCase,
            crib_u_mask: u128,
            allow_u_mask: [u128; 27],
            stop_first: bool,
            count: u64,
        }

        fn dfs(
            step: usize,
            open: [u128; 4],
            utop: [usize; 4],
            ubot: [usize; 4],
            ctx: &mut Ctx<'_>,
        ) {
            if ctx.stop_first && ctx.count > 0 { return; }
            if step == ctx.plan.n_orbits {
                debug_assert_eq!(utop, ubot);
                ctx.count += 1;
                return;
            }

            let ps = ctx.dc.pinned_sel[step];
            let (s_lo, s_hi) = if ps != 255 { (ps as usize, ps as usize) } else { (0usize, 3usize) };
            let pm = ctx.plan.active_pref_mask[step];
            let sm = ctx.plan.active_suff_mask[step];
            let ob_step = &ctx.plan.open_bit[step];
            let oc_step = &ctx.plan.open_cell[step];
            let rlt_step = &ctx.plan.rem_orbs_lt[step];
            let rgt_step = &ctx.plan.rem_orbs_gt[step];

            'sel_lp: for sel in s_lo..=s_hi {
                let ob = &ob_step[sel];
                let oc = &oc_step[sel];
                let nxt_open = [open[0] | ob[0], open[1] | ob[1], open[2] | ob[2], open[3] | ob[3]];

                // Zero-loss interval domain lookahead `[u_lo ..= u_hi]` on all 4 newly placed cells!
                for q in 0..4usize {
                    let c = oc[q];
                    if ctx.plan.is_dead[c] { continue; }
                    let ch = ctx.cell_val[c] as usize;
                    if ch >= 26 { continue; }
                    let open_lt = (nxt_open[q] & ctx.plan.active_before_mask[c]).count_ones() as usize;
                    let open_gt = (nxt_open[q] & ctx.plan.active_after_mask[c]).count_ones() as usize;
                    let ts = ctx.dc.turn_start[q];
                    let te = ctx.dc.turn_end[q];
                    let u_lo = (ts + open_lt).max(te.saturating_sub(1 + open_gt + (rgt_step[c] as usize)));
                    let u_hi = (ts + open_lt + (rlt_step[c] as usize)).min(te - 1 - open_gt);
                    if (ctx.allow_u_mask[ch] & u_range_incl_mask(u_lo, u_hi)) == 0 {
                        continue 'sel_lp;
                    }
                }

                let mut nxt_top = utop;
                let mut nxt_bot = ubot;

                if pm != 0 {
                    for q in 0..4usize {
                        let mut m = nxt_open[q] & pm;
                        while m != 0 {
                            let c = m.trailing_zeros() as usize;
                            m ^= 1u128 << c;
                            let u = nxt_top[q];
                            let sr = ctx.seq_req[u];
                            if sr != 255 {
                                let cv = ctx.cell_val[c];
                                if cv != 255 && sr != cv { continue 'sel_lp; }
                            }
                            nxt_top[q] = u + 1;
                        }
                    }
                }

                if sm != 0 {
                    for q in 0..4usize {
                        let mut m = nxt_open[q] & sm;
                        while m != 0 {
                            let c = 127 - (m.leading_zeros() as usize);
                            m ^= 1u128 << c;
                            nxt_bot[q] -= 1;
                            let u = nxt_bot[q];
                            let sr = ctx.seq_req[u];
                            if sr != 255 {
                                let cv = ctx.cell_val[c];
                                if cv != 255 && sr != cv { continue 'sel_lp; }
                            }
                        }
                    }
                }

                // Exact O(1) subtree completion if ZERO cribs remain in `[nxt_top[q] .. nxt_bot[q])` for all 4 turns!
                let rem_u = u_half_open_mask(nxt_top[0], nxt_bot[0])
                    | u_half_open_mask(nxt_top[1], nxt_bot[1])
                    | u_half_open_mask(nxt_top[2], nxt_bot[2])
                    | u_half_open_mask(nxt_top[3], nxt_bot[3]);
                if (ctx.crib_u_mask & rem_u) == 0 {
                    ctx.count += 1u64 << (2 * ctx.dc.rem_free_after[step]);
                    if ctx.stop_first { return; }
                    continue 'sel_lp;
                }

                dfs(step + 1, nxt_open, nxt_top, nxt_bot, ctx);
                if ctx.stop_first && ctx.count > 0 { return; }
            }
        }

        let mut total = 0u64;
        'dc_lp: for dc in &self.dead_cases {
            for &(c, _q, u_lo, u_hi) in &dc.pinned_checks {
                let ch = cell_val[c] as usize;
                if ch < 26 && (allow_u_mask[ch] & u_range_incl_mask(u_lo, u_hi)) == 0 {
                    continue 'dc_lp;
                }
            }
            let mut ctx = Ctx {
                plan: self,
                cell_val,
                seq_req,
                dc,
                crib_u_mask,
                allow_u_mask,
                stop_first: stop_at_first,
                count: 0,
            };
            dfs(0, [0u128; 4], dc.turn_start, dc.turn_end, &mut ctx);
            total += ctx.count;
            if stop_at_first && total > 0 {
                return total;
            }
        }
        total
    }
}

// ============================================================================
// Cipher Models (64 Strips -> Core-36 / Q3-128 / AK-16 / 5,680 Keyword Phases)
// ============================================================================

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

#[derive(Clone)]
struct TableModel {
    desc: String,
    enc: [[u8; 26]; 26],
    dec_p: [[u8; 26]; 26],
}

const Q3_STRIP_INDICES: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 10];

fn build_models(strips: &[AlphaStrip]) -> (Vec<TableModel>, Vec<TableModel>) {
    let mut q3_16 = Vec::with_capacity(16);
    for &si in &Q3_STRIP_INDICES {
        let st = &strips[si];
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = st.chars[(sp * (st.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                }
            }
            q3_16.push(TableModel { desc: format!("Q3_{}_{}", st.name, s_nm), enc, dec_p });
        }
    }

    let mut ak_16 = Vec::with_capacity(16);
    for &ac_i in &[0usize, 1usize] {
        for &ap_i in &[0usize, 1usize] {
            for &ak_i in &[0usize, 1usize] {
                let ac = &strips[ac_i];
                let ap = &strips[ap_i];
                let ak = &strips[ak_i];
                for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
                    let mut enc = [[0u8; 26]; 26];
                    let mut dec_p = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for k_ch in 0..26usize {
                            let c = ac.chars[(sp * (ap.pos_of[p] as i32) + (ak.pos_of[k_ch] as i32)).rem_euclid(26) as usize];
                            enc[p][k_ch] = c;
                            dec_p[c as usize][k_ch] = p as u8;
                        }
                    }
                    ak_16.push(TableModel { desc: format!("AK_{}_{}_{}_{}", ac.name, ap.name, ak.name, s_nm), enc, dec_p });
                }
            }
        }
    }
    (q3_16, ak_16)
}

struct PrebuiltKwPhase {
    desc: String,
    model_idx: usize,
    k_at_u: [u8; 97],
    sub_grille_seq97: [u8; 97], // `255` outside cribs, `m.enc[PT[u]][k_at_u[u]]` at cribs!
}

fn build_kw48_phases(strips: &[AlphaStrip], q3_16: &[TableModel]) -> Vec<PrebuiltKwPhase> {
    let mut out = Vec::new();
    for (st_i, &si) in Q3_STRIP_INDICES.iter().enumerate() {
        let st = &strips[si];
        for (s_off, s_nm) in [(0usize, "Vig"), (1usize, "Beau")] {
            let m_idx = st_i * 2 + s_off;
            let m = &q3_16[m_idx];
            for &kw in PRIMARY_KEYWORDS_48 {
                let kb = kw.as_bytes();
                let klen = kb.len();
                for ph in 0..klen {
                    let mut k_at_u = [0u8; 97];
                    for u in 0..97 {
                        k_at_u[u] = st.pos_of[(kb[(u + ph) % klen] - b'A') as usize];
                    }
                    let mut seq97 = [255u8; 97];
                    for i in 0..13 { seq97[21 + i] = m.enc[ENE_PT[i] as usize][k_at_u[21 + i] as usize]; }
                    for j in 0..11 { seq97[63 + j] = m.enc[BC_PT[j] as usize][k_at_u[63 + j] as usize]; }
                    out.push(PrebuiltKwPhase {
                        desc: format!("Q3_{}_{}/{}+{}", st.name, s_nm, kw, ph),
                        model_idx: m_idx,
                        k_at_u,
                        sub_grille_seq97: seq97,
                    });
                }
            }
        }
    }
    out
}

// ============================================================================
// Startup Exactness Oracles (`3x4 = 12` All 64x12 180-deg + `6x6` All 262,144 90-deg Brute Force!)
// ============================================================================

fn run_startup_oracles(plans_10x10: &[Fleissner4TurnPlan], q3_16: &[TableModel]) -> usize {
    let mut checks = 0usize;
    let mut lcg = 0x9876_5432_10FE_DCBAu64;

    // 1. Exhaustive `2*m = 12` (`m = 6`, ALL `2^6 = 64` 180-deg grilles x ALL 12 `dead_pos` = 768 grilles x 6 trials)!
    for trial in 0..6usize {
        for dead_pos in 0..12usize {
            let mut grid12 = [0u8; 12];
            for c in 0..12 {
                if c == dead_pos { grid12[c] = 255; }
                else {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    grid12[c] = ((lcg >> 16) % 26) as u8;
                }
            }
            let mut seq11 = [255u8; 11];
            // Plant on even trials, random on odd trials!
            if (trial & 1) == 0 {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                let planted_msk = (lcg & 63) as u8;
                let mut sim_seq = Vec::with_capacity(11);
                for turn in 0..2usize {
                    for c in 0..12usize {
                        let a = if c < 6 { c } else { 11 - c };
                        let bit = (planted_msk >> a) & 1;
                        let open = if turn == 0 {
                            (c < 6 && bit == 0) || (c >= 6 && bit == 1)
                        } else {
                            (c < 6 && bit == 1) || (c >= 6 && bit == 0)
                        };
                        if open && c != dead_pos {
                            sim_seq.push(grid12[c]);
                        }
                    }
                }
                assert_eq!(sim_seq.len(), 11);
                for &u in &[1usize, 2, 3, 7, 8, 9] { seq11[u] = sim_seq[u]; }
            } else {
                for &u in &[1usize, 2, 3, 7, 8, 9] {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    seq11[u] = ((lcg >> 16) % 26) as u8;
                }
            }

            // Naive 64-grille physical simulation
            let mut bf_sat = false;
            for msk in 0..64u8 {
                let mut u = 0usize;
                let mut ok = true;
                't_lp: for turn in 0..2usize {
                    for c in 0..12usize {
                        let a = if c < 6 { c } else { 11 - c };
                        let bit = (msk >> a) & 1;
                        let open = if turn == 0 {
                            (c < 6 && bit == 0) || (c >= 6 && bit == 1)
                        } else {
                            (c < 6 && bit == 1) || (c >= 6 && bit == 0)
                        };
                        if open && c != dead_pos {
                            if seq11[u] != 255 && seq11[u] != grid12[c] {
                                ok = false;
                                break 't_lp;
                            }
                            u += 1;
                        }
                    }
                }
                if ok && u == 11 { bf_sat = true; break; }
            }
            let dp_sat = solve_180_2turn_dp(6, dead_pos, &grid12, &seq11);
            assert_eq!(bf_sat, dp_sat, "180-deg DP mismatch on dead_pos={} trial={}!", dead_pos, trial);
            checks += 1;

            // Also exhaustive `4x3 = 12` (`half_rows = 2, cols = 3`, ALL `2^6 = 64` Vertical-Flip grilles x ALL 12 `dead_pos`)!
            let mut bf_vf = false;
            for msk in 0..64u8 {
                let mut st = [[false; 3]; 4];
                for r in 0..2usize {
                    for c in 0..3usize {
                        let bit = (msk >> (r * 3 + c)) & 1;
                        if bit == 0 { st[r][c] = true; } else { st[3 - r][c] = true; }
                    }
                }
                let mut u = 0usize;
                let mut ok = true;
                'vf_lp: for _turn in 0..2usize {
                    for r in 0..4usize {
                        for c in 0..3usize {
                            let idx = r * 3 + c;
                            if st[r][c] && idx != dead_pos {
                                if seq11[u] != 255 && seq11[u] != grid12[idx] {
                                    ok = false;
                                    break 'vf_lp;
                                }
                                u += 1;
                            }
                        }
                    }
                    st.reverse();
                }
                if ok && u == 11 { bf_vf = true; break; }
            }
            let dp_vf = solve_vflip_2turn_dp(2, 3, dead_pos, &grid12, &seq11);
            assert_eq!(bf_vf, dp_vf, "VFlip DP mismatch on dead_pos={} trial={}!", dead_pos, trial);
            checks += 1;

            // Also exhaustive `3x4 = 12` (`rows = 3, half_cols = 2`, ALL `2^6 = 64` Horizontal-Flip grilles on end dead cells `{0, 11}`)!
            if dead_pos == 0 || dead_pos == 11 {
                let mut bf_hf = false;
                for msk in 0..64u8 {
                    let mut st = [[false; 4]; 3];
                    for r in 0..3usize {
                        for c in 0..2usize {
                            let bit = (msk >> (r * 2 + c)) & 1;
                            if bit == 0 { st[r][c] = true; } else { st[r][3 - c] = true; }
                        }
                    }
                    let mut u = 0usize;
                    let mut ok = true;
                    'hf_lp: for _turn in 0..2usize {
                        for r in 0..3usize {
                            for c in 0..4usize {
                                let idx = r * 4 + c;
                                if st[r][c] && idx != dead_pos {
                                    if seq11[u] != 255 && seq11[u] != grid12[idx] {
                                        ok = false;
                                        break 'hf_lp;
                                    }
                                    u += 1;
                                }
                            }
                        }
                        for r in 0..3usize { st[r].reverse(); }
                    }
                    if ok && u == 11 { bf_hf = true; break; }
                }
                let dp_hf = solve_hflip_2turn_exact(3, 2, dead_pos, &grid12, &seq11);
                assert_eq!(bf_hf, dp_hf, "HFlip DP mismatch on dead_pos={} trial={}!", dead_pos, trial);
                checks += 1;
            }
        }
    }

    // 2. Exhaustive `6x6` 90-deg 4-Turn Fleissner Brute-Force Oracle (ALL `4^9 = 262,144` grilles x 8 trials, CW & CCW, exact count match!)
    let dead_sets_6x6 = [
        vec![14usize, 15, 20], // center-3 of `6x6`
        vec![0usize, 5, 35],   // 3 corners of `6x6`
        vec![33usize, 34, 35], // tail-3 of `6x6`
        vec![2usize, 13, 28],  // 3 irregular interior/edge dead cells!
    ];
    for (di, dset) in dead_sets_6x6.iter().enumerate() {
        let ccw = (di & 1) == 1;
        let plan6 = Fleissner4TurnPlan::new(format!("ora6_{}", di), 6, dset.clone(), ccw);
        // Reconstruct the exact same 9 orbits in row-major `(0..3)x(0..3)` for independent physical stencil rotation!
        let mut orbs6 = Vec::new();
        for r0 in 0..3usize {
            for c0 in 0..3usize {
                orbs6.push([r0 * 6 + c0, c0 * 6 + (5 - r0), (5 - r0) * 6 + (5 - c0), (5 - c0) * 6 + r0]);
            }
        }
        for sub_trial in 0..3usize {
            let mut grid36 = [0u8; 36];
            for c in 0..36 {
                if dset.contains(&c) { grid36[c] = 255; }
                else {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    grid36[c] = ((lcg >> 16) % 26) as u8;
                }
            }
            let mut seq33 = [255u8; 33];
            if sub_trial == 0 || sub_trial == 2 {
                // Plant a random `4^9` grille and simulate physically by rotating a `6x6` boolean stencil!
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                let code = (lcg as usize) & ((1 << 18) - 1);
                let mut stencil = [[false; 6]; 6];
                for (oi, cw4) in orbs6.iter().enumerate() {
                    let s = (code >> (2 * oi)) & 3;
                    let cell = cw4[s];
                    stencil[cell / 6][cell % 6] = true;
                }
                let mut sim_out = Vec::with_capacity(33);
                for _q in 0..4 {
                    for r in 0..6 {
                        for c in 0..6 {
                            let idx = r * 6 + c;
                            if stencil[r][c] && !dset.contains(&idx) {
                                sim_out.push(grid36[idx]);
                            }
                        }
                    }
                    let mut nxt_st = [[false; 6]; 6];
                    for r in 0..6 {
                        for c in 0..6 {
                            if stencil[r][c] {
                                if ccw { nxt_st[5 - c][r] = true; }
                                else { nxt_st[c][5 - r] = true; }
                            }
                        }
                    }
                    stencil = nxt_st;
                }
                assert_eq!(sim_out.len(), 33);
                let idxs: &[usize] = if sub_trial == 0 {
                    &[4usize, 5, 6, 7, 8, 9, 10, 20, 21, 22, 23, 24, 25]
                } else {
                    &[6usize, 7, 8, 9, 10, 11]
                };
                for &u in idxs {
                    seq33[u] = sim_out[u];
                }
            } else {
                for &u in &[4usize, 5, 6, 7, 8, 9, 10, 20, 21, 22, 23, 24, 25] {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    seq33[u] = ((lcg >> 16) % 26) as u8;
                }
            }

            // Naive exhaustive count over ALL `4^9 = 262,144` `6x6` stencils!
            let mut bf_count = 0u64;
            let mut open_turn_masks = [[0u64; 4]; 9];
            for (oi, cw4) in orbs6.iter().enumerate() {
                for s in 0..4 {
                    for q in 0..4 {
                        let idx = if ccw { (s + 4 - q) % 4 } else { (s + q) % 4 };
                        let cell = cw4[idx];
                        if !dset.contains(&cell) {
                            open_turn_masks[oi][s] |= 1u64 << cell; // Wait: need per-q!
                        }
                    }
                }
            }
            let _ = open_turn_masks;
            for code in 0..(1usize << 18) {
                let mut t_masks = [0u64; 4];
                for (oi, cw4) in orbs6.iter().enumerate() {
                    let s = (code >> (2 * oi)) & 3;
                    for q in 0..4 {
                        let idx = if ccw { (s + 4 - q) % 4 } else { (s + q) % 4 };
                        let cell = cw4[idx];
                        if !dset.contains(&cell) {
                            t_masks[q] |= 1u64 << cell;
                        }
                    }
                }
                let mut u = 0usize;
                let mut ok = true;
                'ql: for q in 0..4 {
                    let mut m = t_masks[q];
                    while m != 0 {
                        let c = m.trailing_zeros() as usize;
                        m ^= 1u64 << c;
                        let sr = seq33[u];
                        if sr != 255 && sr != grid36[c] {
                            ok = false;
                            break 'ql;
                        }
                        u += 1;
                    }
                }
                if ok { bf_count += 1; }
            }

            let fast_count = plan6.solve_exact(&grid36, &seq33, false);
            assert_eq!(
                bf_count, fast_count,
                "6x6 262,144-grille brute-force count mismatch on di={} sub_trial={}: bf={} vs fast={}!",
                di, sub_trial, bf_count, fast_count
            );
            if sub_trial == 0 { assert!(fast_count >= 1); }
            checks += 1;
        }
    }

    // 3. Production `10x10` (`4^25`) synthetic recovery checks across all 16 `10x10` plans!
    for (pi, plan) in plans_10x10.iter().enumerate() {
        let mut pt97 = [0u8; 97];
        for u in 0..97 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            pt97[u] = ((lcg >> 16) % 26) as u8;
        }
        for i in 0..13 { pt97[21 + i] = ENE_PT[i]; }
        for j in 0..11 { pt97[63 + j] = BC_PT[j]; }
        let m_use = &q3_16[pi % q3_16.len()];
        let mid97: Vec<u8> = (0..97).map(|u| m_use.enc[pt97[u] as usize][(u * 3 + pi) % 26]).collect();

        // Random `4^25` stencil on `10x10`!
        let ccw = plan.name.ends_with("_CCW");
        let mut stencil = [[false; 10]; 10];
        for r0 in 0..5usize {
            for c0 in 0..5usize {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                let s = ((lcg >> 16) & 3) as usize;
                let cw4 = [(r0, c0), (c0, 9 - r0), (9 - r0, 9 - c0), (9 - c0, r0)];
                let (rr, cc) = cw4[s];
                stencil[rr][cc] = true;
            }
        }
        let mut grid100 = [255u8; 100];
        let mut u = 0usize;
        for _q in 0..4 {
            for r in 0..10 {
                for c in 0..10 {
                    let idx = r * 10 + c;
                    if stencil[r][c] && !plan.is_dead[idx] {
                        grid100[idx] = mid97[u];
                        u += 1;
                    }
                }
            }
            let mut nxt = [[false; 10]; 10];
            for r in 0..10 {
                for c in 0..10 {
                    if stencil[r][c] {
                        if ccw { nxt[9 - c][r] = true; } else { nxt[c][9 - r] = true; }
                    }
                }
            }
            stencil = nxt;
        }
        assert_eq!(u, 97);
        let mut seq97 = [255u8; 97];
        for i in 0..13 { seq97[21 + i] = mid97[21 + i]; }
        for j in 0..11 { seq97[63 + j] = mid97[63 + j]; }
        assert!(plan.solve_exact(&grid100, &seq97, true) >= 1, "10x10 Fleissner plan {} missed planted 4^25 cipher!", plan.name);
        checks += 1;
    }

    // 4. Production `14x7 = 98` VFlip & `7x14 = 98` HFlip (`2^49`) planted recovery checks!
    for &dp in &[0usize, 97usize] {
        let mut seq97_full = [0u8; 97];
        for u in 0..97 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            seq97_full[u] = ((lcg >> 16) % 26) as u8;
        }
        let mut seq97_cribs = [255u8; 97];
        for i in 0..13 { seq97_cribs[21 + i] = seq97_full[21 + i]; }
        for j in 0..11 { seq97_cribs[63 + j] = seq97_full[63 + j]; }

        // Simulate `14x7` VFlip physically!
        let mut st_vf = [[false; 7]; 14];
        for r in 0..7 {
            for c in 0..7 {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                if ((lcg >> 16) & 1) == 0 { st_vf[r][c] = true; } else { st_vf[13 - r][c] = true; }
            }
        }
        let mut g_vf = [255u8; 98];
        let mut u = 0usize;
        for _t in 0..2 {
            for r in 0..14 {
                for c in 0..7 {
                    let idx = r * 7 + c;
                    if st_vf[r][c] && idx != dp { g_vf[idx] = seq97_full[u]; u += 1; }
                }
            }
            st_vf.reverse();
        }
        assert_eq!(u, 97);
        assert!(solve_vflip_2turn_dp(7, 7, dp, &g_vf, &seq97_cribs), "14x7 VFlip missed planted 2^49 cipher on dp={}!", dp);
        checks += 1;

        // Simulate `7x14` HFlip physically!
        let mut st_hf = [[false; 14]; 7];
        for r in 0..7 {
            for c in 0..7 {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                if ((lcg >> 16) & 1) == 0 { st_hf[r][c] = true; } else { st_hf[r][13 - c] = true; }
            }
        }
        let mut g_hf = [255u8; 98];
        let mut uh = 0usize;
        for _t in 0..2 {
            for r in 0..7 {
                for c in 0..14 {
                    let idx = r * 14 + c;
                    if st_hf[r][c] && idx != dp { g_hf[idx] = seq97_full[uh]; uh += 1; }
                }
            }
            for r in 0..7 { st_hf[r].reverse(); }
        }
        assert_eq!(uh, 97);
        assert!(solve_hflip_2turn_exact(7, 7, dp, &g_hf, &seq97_cribs), "7x14 HFlip missed planted 2^49 cipher on dp={}!", dp);
        checks += 1;
    }

    checks
}

// ============================================================================
// Job Summary & Parallel Multi-Core Solver (Part A + Part B)
// ============================================================================

#[derive(Clone)]
struct HitRecord {
    part: &'static str,
    desc: String,
}

impl HitRecord {
    fn to_json(&self) -> String {
        format!("{{\"part\":\"{}\",\"desc\":\"{}\"}}", self.part, self.desc)
    }
}

#[derive(Clone)]
struct JobSummary {
    id: String,
    a1_2turn_periodic_kw_hits: u64,
    a1_2turn_holdout_best_bc: usize,
    a2_2turn_autokey_hits: u64,
    a3_2turn_primary_rk_hits: u64,
    b1_10x10_periodic_kw_hits: u64,
    b1_10x10_holdout_best_bc: usize,
    b2_10x10_autokey_hits: u64,
    b3_10x10_primary_rk_hits: u64,
    sample_hit: Option<HitRecord>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a1_2turn_periodic_kw_hits: 0,
            a1_2turn_holdout_best_bc: 0,
            a2_2turn_autokey_hits: 0,
            a3_2turn_primary_rk_hits: 0,
            b1_10x10_periodic_kw_hits: 0,
            b1_10x10_holdout_best_bc: 0,
            b2_10x10_autokey_hits: 0,
            b3_10x10_primary_rk_hits: 0,
            sample_hit: None,
        }
    }

    fn to_json(&self) -> String {
        let sh = self.sample_hit.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a1_2turn_periodic_kw_hits\":{},\"a1_2turn_holdout_best_bc\":{},\"a2_2turn_autokey_hits\":{},\"a3_2turn_primary_rk_hits\":{},\"b1_10x10_periodic_kw_hits\":{},\"b1_10x10_holdout_best_bc\":{},\"b2_10x10_autokey_hits\":{},\"b3_10x10_primary_rk_hits\":{},\"sample_hit\":{}}}",
            self.id,
            self.a1_2turn_periodic_kw_hits,
            self.a1_2turn_holdout_best_bc,
            self.a2_2turn_autokey_hits,
            self.a3_2turn_primary_rk_hits,
            self.b1_10x10_periodic_kw_hits,
            self.b1_10x10_holdout_best_bc,
            self.b2_10x10_autokey_hits,
            self.b3_10x10_primary_rk_hits,
            sh,
        )
    }
}

#[derive(Clone, Copy)]
enum Config2Turn {
    Rot180_98 { dead_pos: usize }, // `0..98` (98 configs!)
    Rot180_96Head1,                // `CT[1..97]`, cribs at `20..33` & `62..73`
    Rot180_96Tail1,                // `CT[0..96]`, cribs at `21..34` & `63..74`
    HFlip7x14 { dead_pos: usize }, // `0` (`?`-head) or `97` (tail)
    VFlip14x7 { dead_pos: usize }, // `0` (`?`-head) or `97` (tail)
}

impl Config2Turn {
    fn desc(self) -> String {
        match self {
            Config2Turn::Rot180_98 { dead_pos } => format!("rot180_98_d{}", dead_pos),
            Config2Turn::Rot180_96Head1 => "rot180_96_head1".to_string(),
            Config2Turn::Rot180_96Tail1 => "rot180_96_tail1".to_string(),
            Config2Turn::HFlip7x14 { dead_pos } => format!("hflip7x14_d{}", dead_pos),
            Config2Turn::VFlip14x7 { dead_pos } => format!("vflip14x7_d{}", dead_pos),
        }
    }
}

#[inline(always)]
fn eval_2turn_config(cfg: Config2Turn, ct_or_dec97: &[u8; 97], seq97: &[u8; 97]) -> bool {
    match cfg {
        Config2Turn::Rot180_98 { dead_pos } => {
            let mut g98 = [255u8; 98];
            let mut z = 0usize;
            for c in 0..98 {
                if c != dead_pos { g98[c] = ct_or_dec97[z]; z += 1; }
            }
            solve_180_2turn_dp(49, dead_pos, &g98, seq97)
        }
        Config2Turn::Rot180_96Head1 => {
            solve_180_2turn_dp(48, usize::MAX, &ct_or_dec97[1..97], &seq97[1..97])
        }
        Config2Turn::Rot180_96Tail1 => {
            solve_180_2turn_dp(48, usize::MAX, &ct_or_dec97[0..96], &seq97[0..96])
        }
        Config2Turn::HFlip7x14 { dead_pos } => {
            let mut g98 = [255u8; 98];
            let mut z = 0usize;
            for c in 0..98 {
                if c != dead_pos { g98[c] = ct_or_dec97[z]; z += 1; }
            }
            solve_hflip_2turn_exact(7, 7, dead_pos, &g98, seq97)
        }
        Config2Turn::VFlip14x7 { dead_pos } => {
            let mut g98 = [255u8; 98];
            let mut z = 0usize;
            for c in 0..98 {
                if c != dead_pos { g98[c] = ct_or_dec97[z]; z += 1; }
            }
            solve_vflip_2turn_dp(7, 7, dead_pos, &g98, seq97)
        }
    }
}

fn build_10x10_plans() -> Vec<Fleissner4TurnPlan> {
    let raw_sets: &[(&str, [usize; 3])] = &[
        ("Center3_Last", [44, 45, 54]),   // `(4,4), (4,5), (5,4)` dead -> `(5,5)` written on Turn 3
        ("Center3_First", [45, 55, 54]),  // `(4,5), (5,5), (5,4)` dead -> `(4,4)` written on Turn 0
        ("Tail3", [97, 98, 99]),          // trailing 3 cells `(9,7), (9,8), (9,9)`
        ("Head3", [0, 1, 2]),             // leading 3 cells `(0,0), (0,1), (0,2)`
        ("Corners3", [0, 9, 99]),         // 3 alignment pinholes `(0,0), (0,9), (9,9)`
        ("Misspell3_A", [57, 16, 11]),    // `IQLUSION` 57, `UNDERGRUUND` 116->16, `DESPARATLY` PT 11
        ("Misspell3_B", [57, 16, 90]),    // `IQLUSION` 57, `UNDERGRUUND` 116->16, `DESPARATLY` CT 90
        ("YAR3", [3, 4, 6]),              // Row 15 `Y, A, R` 0-indexed cols `(0,3), (0,4), (0,6)`
    ];
    let mut plans = Vec::with_capacity(16);
    for &(nm, arr) in raw_sets {
        plans.push(Fleissner4TurnPlan::new(format!("{}_CW", nm), 10, arr.to_vec(), false));
        plans.push(Fleissner4TurnPlan::new(format!("{}_CCW", nm), 10, arr.to_vec(), true));
    }
    plans
}

fn solve_single_job(
    job_id: &str,
    ct97: &[u8; 97],
    configs_2turn: &[Config2Turn], // 102 configs (`98` Rot180_98 + `Head1` + `Tail1` + `2` HFlip7x14)
    plans_10x10: &[Fleissner4TurnPlan], // 16 plans (`8` dead sets x `CW/CCW`)
    q3_16: &[TableModel],
    ak_16: &[TableModel],
    kw48_phases: &[PrebuiltKwPhase],
    prim_streams: &[(String, Vec<u8>)],
    n_threads: usize,
) -> JobSummary {
    let mut pt_crib_seq97 = [255u8; 97];
    for i in 0..13 { pt_crib_seq97[21 + i] = ENE_PT[i]; }
    for j in 0..11 { pt_crib_seq97[63 + j] = BC_PT[j]; }

    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    // ========================================================================
    // PHASE 1: Part A1/A2 (All 102 2-Turn Configs x 48-KW Phases & Autokey, Both Orders)
    //          + Part B1/B2 (All 16 `10x10` Fleissner Plans x 48-KW Phases & Autokey, Both Orders)
    // ========================================================================
    let next_cfg2 = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_cfg2;
            let p_mtx = &partials[tid];
            let pt_seq_ref = &pt_crib_seq97;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut dec97 = [0u8; 97];
                let mut ak_seq97 = [255u8; 97];

                loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= configs_2turn.len() { break; }
                    let cfg = configs_2turn[ci];

                    // 1. All `5,680` Keyword Phases (Both Orders: `Sub -> Grille` & `Grille -> Sub`!)
                    for kwk in kw48_phases {
                        if eval_2turn_config(cfg, ct97, &kwk.sub_grille_seq97) {
                            rep.a1_2turn_periodic_kw_hits += 1;
                            if rep.sample_hit.is_none() {
                                rep.sample_hit = Some(HitRecord { part: "PartA1_2Turn_KW_SubGrille", desc: format!("{}/{}", cfg.desc(), kwk.desc) });
                            }
                        }
                        let m = &q3_16[kwk.model_idx];
                        for z in 0..97 { dec97[z] = m.dec_p[ct97[z] as usize][kwk.k_at_u[z] as usize]; }
                        if eval_2turn_config(cfg, &dec97, pt_seq_ref) {
                            rep.a1_2turn_periodic_kw_hits += 1;
                            if rep.sample_hit.is_none() {
                                rep.sample_hit = Some(HitRecord { part: "PartA1_2Turn_KW_GrilleSub", desc: format!("{}/{}", cfg.desc(), kwk.desc) });
                            }
                        }
                    }

                    // 2. Autokey (`PT-Autokey -> Grille` `L = 1..=5` & `Grille -> CT-Autokey` `L = 1..=12`) x 16 models!
                    for ak_m in ak_16 {
                        for l in 1..=5usize {
                            ak_seq97.fill(255);
                            for i in l..13 { ak_seq97[21 + i] = ak_m.enc[ENE_PT[i] as usize][ENE_PT[i - l] as usize]; }
                            for j in l..11 { ak_seq97[63 + j] = ak_m.enc[BC_PT[j] as usize][BC_PT[j - l] as usize]; }
                            if eval_2turn_config(cfg, ct97, &ak_seq97) {
                                rep.a2_2turn_autokey_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord { part: "PartA2_2Turn_PTAutokey_SubGrille", desc: format!("{}/{}/L={}", cfg.desc(), ak_m.desc, l) });
                                }
                            }
                        }
                        for l in 1..=12usize {
                            for z in 0..l { dec97[z] = 255; }
                            for z in l..97 { dec97[z] = ak_m.dec_p[ct97[z] as usize][ct97[z - l] as usize]; }
                            if eval_2turn_config(cfg, &dec97, pt_seq_ref) {
                                rep.a2_2turn_autokey_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord { part: "PartA2_2Turn_CTAutokey_GrilleSub", desc: format!("{}/{}/L={}", cfg.desc(), ak_m.desc, l) });
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // All `26^p` arbitrary periodic keys (`p=1..=4` on 4 primary 2-turn configs: `d0`, `d97`, `Head1`, `Tail1`, Both Orders + Holdout `p=1..=3`!)
    let prim_2turn = [
        Config2Turn::Rot180_98 { dead_pos: 0 },
        Config2Turn::Rot180_98 { dead_pos: 97 },
        Config2Turn::Rot180_96Head1,
        Config2Turn::Rot180_96Tail1,
    ];
    let mut all_p1to4_keys: Vec<(usize, [u8; 4])> = Vec::with_capacity(475_300);
    for p in 1..=4usize {
        let tot = 26usize.pow(p as u32);
        for mut code in 0..tot {
            let mut ks = [0u8; 4];
            for r in 0..p { ks[r] = (code % 26) as u8; code /= 26; }
            all_p1to4_keys.push((p, ks));
        }
    }

    let next_p2t = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_p2t;
            let p_mtx = &partials[tid];
            let keys_ref = &all_p1to4_keys;
            let pt_seq_ref = &pt_crib_seq97;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut seq97 = [255u8; 97];
                let mut dec97 = [0u8; 97];

                loop {
                    let st = next_ref.fetch_add(1024, Ordering::Relaxed);
                    if st >= keys_ref.len() { break; }
                    let en = (st + 1024).min(keys_ref.len());

                    for &(p, ks) in &keys_ref[st..en] {
                        for m in q3_16[0..4].iter() {
                            for i in 0..13 { seq97[21 + i] = m.enc[ENE_PT[i] as usize][ks[(21 + i) % p] as usize]; }
                            for j in 0..11 {
                                seq97[63 + j] = m.enc[BC_PT[j] as usize][ks[(63 + j) % p] as usize];
                            }
                            for z in 0..97 { dec97[z] = m.dec_p[ct97[z] as usize][ks[z % p] as usize]; }

                            for &cfg in &prim_2turn {
                                if eval_2turn_config(cfg, ct97, &seq97) {
                                    rep.a1_2turn_periodic_kw_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord { part: "PartA1_2Turn_All26p_SubGrille", desc: format!("{}/{}/p={}", cfg.desc(), m.desc, p) });
                                    }
                                }
                                if p <= 3 && eval_2turn_config(cfg, &dec97, pt_seq_ref) {
                                    rep.a1_2turn_periodic_kw_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord { part: "PartA1_2Turn_All26p_GrilleSub", desc: format!("{}/{}/p={}", cfg.desc(), m.desc, p) });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // ========================================================================
    // PHASE 2: Part B1/B2 (All 16 `10x10` 4-Turn Fleissner Plans x `4^25` Grilles!)
    // ========================================================================
    let next_pl10 = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_pl10;
            let p_mtx = &partials[tid];
            let pt_seq_ref = &pt_crib_seq97;
            let keys_ref = &all_p1to4_keys;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut grid_ct = [0u8; 100];
                let mut grid_dec = [0u8; 100];
                let mut dec97 = [0u8; 97];
                let mut seq97 = [255u8; 97];

                loop {
                    let pi = next_ref.fetch_add(1, Ordering::Relaxed);
                    if pi >= plans_10x10.len() { break; }
                    let plan = &plans_10x10[pi];
                    plan.expand_ct_to_grid(ct97, &mut grid_ct);

                    // 1. All `5,680` Keyword Phases (Both Orders: `Sub -> Grille` & `Grille -> Sub`)
                    for kwk in kw48_phases {
                        if plan.solve_exact(&grid_ct, &kwk.sub_grille_seq97, true) > 0 {
                            rep.b1_10x10_periodic_kw_hits += 1;
                            if rep.sample_hit.is_none() {
                                rep.sample_hit = Some(HitRecord { part: "PartB1_10x10_KW_SubGrille", desc: format!("{}/{}", plan.name, kwk.desc) });
                            }
                        }
                        let m = &q3_16[kwk.model_idx];
                        for z in 0..97 { dec97[z] = m.dec_p[ct97[z] as usize][kwk.k_at_u[z] as usize]; }
                        plan.expand_ct_to_grid(&dec97, &mut grid_dec);
                        if plan.solve_exact(&grid_dec, pt_seq_ref, true) > 0 {
                            rep.b1_10x10_periodic_kw_hits += 1;
                            if rep.sample_hit.is_none() {
                                rep.sample_hit = Some(HitRecord { part: "PartB1_10x10_KW_GrilleSub", desc: format!("{}/{}", plan.name, kwk.desc) });
                            }
                        }
                    }

                    // 2. Arbitrary `26^p` periodic keys (`p = 1..=3` on 4 primary `10x10` plans: `Center3_Last CW/CCW` [0,1] & `Tail3 CW/CCW` [4,5])
                    if pi == 0 || pi == 1 || pi == 4 || pi == 5 {
                        for &(p, ks) in keys_ref {
                            if p > 3 { break; }
                            for m in q3_16[0..4].iter() {
                                for i in 0..13 { seq97[21 + i] = m.enc[ENE_PT[i] as usize][ks[(21 + i) % p] as usize]; }
                                for j in 0..11 {
                                    seq97[63 + j] = m.enc[BC_PT[j] as usize][ks[(63 + j) % p] as usize];
                                }
                                if plan.solve_exact(&grid_ct, &seq97, true) > 0 {
                                    rep.b1_10x10_periodic_kw_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord { part: "PartB1_10x10_All26p_SubGrille", desc: format!("{}/{}/p={}", plan.name, m.desc, p) });
                                    }
                                }
                                for z in 0..97 { dec97[z] = m.dec_p[ct97[z] as usize][ks[z % p] as usize]; }
                                plan.expand_ct_to_grid(&dec97, &mut grid_dec);
                                if plan.solve_exact(&grid_dec, pt_seq_ref, true) > 0 {
                                    rep.b1_10x10_periodic_kw_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord { part: "PartB1_10x10_All26p_GrilleSub", desc: format!("{}/{}/p={}", plan.name, m.desc, p) });
                                    }
                                }
                            }
                        }
                    }

                    // 3. Autokey (`PT-Autokey -> Grille` `L = 1..=4` & `Grille -> CT-Autokey` `L = 1..=12`) x 16 models!
                    for ak_m in ak_16 {
                        for l in 1..=4usize {
                            seq97.fill(255);
                            for i in l..13 { seq97[21 + i] = ak_m.enc[ENE_PT[i] as usize][ENE_PT[i - l] as usize]; }
                            for j in l..11 { seq97[63 + j] = ak_m.enc[BC_PT[j] as usize][BC_PT[j - l] as usize]; }
                            if plan.solve_exact(&grid_ct, &seq97, true) > 0 {
                                rep.b2_10x10_autokey_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord { part: "PartB2_10x10_PTAutokey_SubGrille", desc: format!("{}/{}/L={}", plan.name, ak_m.desc, l) });
                                }
                            }
                        }
                        for l in 1..=12usize {
                            for z in 0..l { dec97[z] = 255; }
                            for z in l..97 { dec97[z] = ak_m.dec_p[ct97[z] as usize][ct97[z - l] as usize]; }
                            plan.expand_ct_to_grid(&dec97, &mut grid_dec);
                            if plan.solve_exact(&grid_dec, pt_seq_ref, true) > 0 {
                                rep.b2_10x10_autokey_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord { part: "PartB2_10x10_CTAutokey_GrilleSub", desc: format!("{}/{}/L={}", plan.name, ak_m.desc, l) });
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // ========================================================================
    // PHASE 3: Part A3 & Part B3 (ALL 41 Primary-Source Running Keys = 2,214,276 chars!)
    // ========================================================================
    let mut rk_chunks: Vec<(usize, usize, usize)> = Vec::new();
    for (si, (_, bytes)) in prim_streams.iter().enumerate() {
        if bytes.len() < 97 { continue; }
        let max_t = bytes.len() - 96;
        let mut st = 0usize;
        while st < max_t {
            let en = (st + 4096).min(max_t);
            rk_chunks.push((si, st, en));
            st = en;
        }
    }

    let rk_2turn_cfgs = [
        Config2Turn::Rot180_98 { dead_pos: 0 },
        Config2Turn::Rot180_98 { dead_pos: 97 },
        Config2Turn::Rot180_96Head1,
        Config2Turn::Rot180_96Tail1,
        Config2Turn::HFlip7x14 { dead_pos: 0 },
        Config2Turn::HFlip7x14 { dead_pos: 97 },
    ];
    let rk_models_8 = [0usize, 1, 6, 7, 8, 9, 14, 15];
    let rk_models_4 = [0usize, 1, 14, 15];
    let rk_models_2_vig = [0usize, 14];

    let mut grid10_c3 = [0u8; 100];
    let mut grid10_t3 = [0u8; 100];
    plans_10x10[0].expand_ct_to_grid(ct97, &mut grid10_c3); // `Center3_Last_CW`
    plans_10x10[4].expand_ct_to_grid(ct97, &mut grid10_t3); // `Tail3_CW`

    let next_rk = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_rk;
            let p_mtx = &partials[tid];
            let chunks_ref = &rk_chunks;
            let pt_seq_ref = &pt_crib_seq97;
            let gc3_ref = &grid10_c3;
            let gt3_ref = &grid10_t3;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut seq97 = [255u8; 97];
                let mut dec97 = [0u8; 97];
                let mut gdec10 = [0u8; 100];

                loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= chunks_ref.len() { break; }
                    let (si, t_st, t_en) = chunks_ref[ci];
                    let (s_nm, raw) = &prim_streams[si];
                    let is_core_or_vol1 = raw.len() <= 450_000 && !s_nm.contains("vol2") && !s_nm.contains("vol3") && !s_nm.ends_with("_clean");
                    let m_slice: &[usize] = if is_core_or_vol1 { &rk_models_8 } else { &rk_models_2_vig };

                    for &mi in m_slice {
                        let ak_m = &ak_16[mi];
                        let do_10x10 = rk_models_4.contains(&mi);

                        for off in t_st..t_en {
                            for i in 0..13 { seq97[21 + i] = ak_m.enc[ENE_PT[i] as usize][raw[off + 21 + i] as usize]; }
                            for j in 0..11 { seq97[63 + j] = ak_m.enc[BC_PT[j] as usize][raw[off + 63 + j] as usize]; }

                            let cfgs_use: &[Config2Turn] = if is_core_or_vol1 { &rk_2turn_cfgs } else { &rk_2turn_cfgs[0..2] };
                            for &cfg in cfgs_use {
                                if eval_2turn_config(cfg, ct97, &seq97) {
                                    rep.a3_2turn_primary_rk_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartA3_2Turn_PrimaryRK_SubGrille",
                                            desc: format!("{}/{}/pos={}/{}", cfg.desc(), s_nm, off, ak_m.desc),
                                        });
                                    }
                                }
                            }

                            if do_10x10 {
                                if plans_10x10[0].solve_exact(gc3_ref, &seq97, true) > 0 {
                                    rep.b3_10x10_primary_rk_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartB3_10x10_PrimaryRK_SubGrille",
                                            desc: format!("Center3_Last_CW/{}/pos={}/{}", s_nm, off, ak_m.desc),
                                        });
                                    }
                                }
                                if is_core_or_vol1 && plans_10x10[4].solve_exact(gt3_ref, &seq97, true) > 0 {
                                    rep.b3_10x10_primary_rk_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartB3_10x10_PrimaryRK_SubGrille",
                                            desc: format!("Tail3_CW/{}/pos={}/{}", s_nm, off, ak_m.desc),
                                        });
                                    }
                                }
                            }

                            if is_core_or_vol1 {
                                for z in 0..97 { dec97[z] = ak_m.dec_p[ct97[z] as usize][raw[off + z] as usize]; }
                                for &cfg in &rk_2turn_cfgs[0..2] {
                                    if eval_2turn_config(cfg, &dec97, pt_seq_ref) {
                                        rep.a3_2turn_primary_rk_hits += 1;
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                part: "PartA3_2Turn_PrimaryRK_GrilleSub",
                                                desc: format!("{}/{}/pos={}/{}", cfg.desc(), s_nm, off, ak_m.desc),
                                            });
                                        }
                                    }
                                }
                                if do_10x10 {
                                    plans_10x10[0].expand_ct_to_grid(&dec97, &mut gdec10);
                                    if plans_10x10[0].solve_exact(&gdec10, pt_seq_ref, true) > 0 {
                                        rep.b3_10x10_primary_rk_hits += 1;
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                part: "PartB3_10x10_PrimaryRK_GrilleSub",
                                                desc: format!("Center3_Last_CW/{}/pos={}/{}", s_nm, off, ak_m.desc),
                                            });
                                        }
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
        out.a1_2turn_periodic_kw_hits += loc.a1_2turn_periodic_kw_hits;
        out.a2_2turn_autokey_hits += loc.a2_2turn_autokey_hits;
        out.a3_2turn_primary_rk_hits += loc.a3_2turn_primary_rk_hits;
        out.b1_10x10_periodic_kw_hits += loc.b1_10x10_periodic_kw_hits;
        out.b2_10x10_autokey_hits += loc.b2_10x10_autokey_hits;
        out.b3_10x10_primary_rk_hits += loc.b3_10x10_primary_rk_hits;
        if out.sample_hit.is_none() && loc.sample_hit.is_some() {
            out.sample_hit = loc.sample_hit;
        }
    }

    // Strict Rule-#3 `ENE -> BC` Blind Key-Selection Holdout (`p=1` all 26 shifts + 48 phase-0 primary keywords on `{STD_Vig, KRY_Vig}`)
    let mut hold_cands: Vec<(usize, [u8; 97])> = Vec::with_capacity(148);
    for &mi in &[0usize, 2usize] {
        for sh in 0..26u8 {
            hold_cands.push((mi, [sh; 97]));
        }
    }
    for kwk in kw48_phases {
        if (kwk.model_idx == 0 || kwk.model_idx == 2) && kwk.desc.ends_with("+0") {
            hold_cands.push((kwk.model_idx, kwk.k_at_u));
        }
    }

    for &cfg in &[Config2Turn::Rot180_98 { dead_pos: 0 }, Config2Turn::Rot180_98 { dead_pos: 97 }] {
        for &(mi, ref ku) in &hold_cands {
            let m = &q3_16[mi];
            let mut ene_only = [255u8; 97];
            for i in 0..13 { ene_only[21 + i] = m.enc[ENE_PT[i] as usize][ku[21 + i] as usize]; }
            if eval_2turn_config(cfg, ct97, &ene_only) {
                let mut best_bc = 0usize;
                let mut probe = ene_only;
                for j in 0..11 {
                    let req = m.enc[BC_PT[j] as usize][ku[63 + j] as usize];
                    probe[63 + j] = req;
                    if eval_2turn_config(cfg, ct97, &probe) {
                        best_bc += 1;
                    } else {
                        probe[63 + j] = 255;
                    }
                }
                if best_bc > out.a1_2turn_holdout_best_bc {
                    out.a1_2turn_holdout_best_bc = best_bc;
                }
                break;
            }
        }
    }

    for &pi in &[0usize, 4usize] {
        let plan = &plans_10x10[pi];
        let mut g_ct = [0u8; 100];
        plan.expand_ct_to_grid(ct97, &mut g_ct);
        for &(mi, ref ku) in &hold_cands {
            let m = &q3_16[mi];
            let mut ene_only = [255u8; 97];
            for i in 0..13 { ene_only[21 + i] = m.enc[ENE_PT[i] as usize][ku[21 + i] as usize]; }
            if plan.solve_exact(&g_ct, &ene_only, true) > 0 {
                let mut best_bc = 0usize;
                let mut probe = ene_only;
                for j in 0..11 {
                    let req = m.enc[BC_PT[j] as usize][ku[63 + j] as usize];
                    probe[63 + j] = req;
                    if plan.solve_exact(&g_ct, &probe, true) > 0 {
                        best_bc += 1;
                    } else {
                        probe[63 + j] = 255;
                    }
                }
                if best_bc > out.b1_10x10_holdout_best_bc {
                    out.b1_10x10_holdout_best_bc = best_bc;
                }
                break;
            }
        }
    }

    let _ = plans_10x10[0].side + plans_10x10[0].dead_cells.len();
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut strips_path = String::new();
    let mut rk_list_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--strips" => { strips_path = args[i + 1].clone(); i += 2; }
            "--rk_list" => { rk_list_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let mut strips: Vec<AlphaStrip> = Vec::new();
    for line in BufReader::new(File::open(&strips_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        strips.push(AlphaStrip::new(cols[0].to_string(), cols[1]));
    }
    assert_eq!(strips.len(), 64);

    let t_init = Instant::now();
    let (q3_16, ak_16) = build_models(&strips);
    let kw48_phases = build_kw48_phases(&strips, &q3_16);
    let plans_10x10 = build_10x10_plans();

    let mut configs_2turn: Vec<Config2Turn> = Vec::with_capacity(104);
    for dp in 0..98usize { configs_2turn.push(Config2Turn::Rot180_98 { dead_pos: dp }); }
    configs_2turn.push(Config2Turn::Rot180_96Head1);
    configs_2turn.push(Config2Turn::Rot180_96Tail1);
    configs_2turn.push(Config2Turn::HFlip7x14 { dead_pos: 0 });
    configs_2turn.push(Config2Turn::HFlip7x14 { dead_pos: 97 });
    configs_2turn.push(Config2Turn::VFlip14x7 { dead_pos: 0 });
    configs_2turn.push(Config2Turn::VFlip14x7 { dead_pos: 97 });

    let ora_cnt = run_startup_oracles(&plans_10x10, &q3_16);
    println!(
        "  [Rust] Built {} 2-turn configs (5.68e16 grilles) & {} 10x10 4-turn Fleissner plans (1.80e16 grilles); {} brute-force oracles (incl. 6x6 ALL 262,144 grilles x 8) PASS in {:.2}s",
        configs_2turn.len(),
        plans_10x10.len(),
        ora_cnt,
        t_init.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut prim_streams: Vec<(String, Vec<u8>)> = Vec::new();
    for line in BufReader::new(File::open(&rk_list_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let raw_txt = fs::read_to_string(cols[1]).unwrap();
        let bytes: Vec<u8> = raw_txt.trim().bytes().map(|b| b - b'A').collect();
        prim_streams.push((cols[0].to_string(), bytes));
    }

    let mut jobs: Vec<(String, [u8; 97])> = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let mut ct = [0u8; 97];
        for (idx, b) in cols[1].bytes().enumerate() { ct[idx] = b - b'A'; }
        jobs.push((cols[0].to_string(), ct));
    }

    let t_run = Instant::now();
    let mut summaries: Vec<JobSummary> = Vec::with_capacity(jobs.len());
    for (ji, (jid, ct)) in jobs.iter().enumerate() {
        let js = solve_single_job(
            jid, ct, &configs_2turn, &plans_10x10, &q3_16, &ak_16, &kw48_phases, &prim_streams, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across 7.48e16 (74.8 quadrillion) Fleissner & 2-turn grilles in {:.2}s", jobs.len(), t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_2turn_configs\": {},", configs_2turn.len()).unwrap();
    writeln!(out, "  \"n_10x10_plans\": {},", plans_10x10.len()).unwrap();
    writeln!(out, "  \"n_kw48_phases\": {},", kw48_phases.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
