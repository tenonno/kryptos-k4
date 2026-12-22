// H303: Exact Zero-Loss Verification of:
//   - Part A: 26-Letter Visual Matrix Rectangle-Corner Digraphs (Playfair, Seriated Playfair,
//             Horizontal/Vertical Two-Square, Four-Square) across 5 Geometries
//             (`2x13`, `13x2`, `3x9` skip-1, `6x5` & `5x6` Sculpture-width 30-cell skip-4)
//             x 105,982 Transposition Routes x Both Orders + BC->ENE Blind Holdout
//   - Part B: Sculpture Split-Panel `2x13` & `13x2` 2D Coordinate Re-pairing Fractionation:
//             * B1: Arbitrary Unknown ALL 26! `2x13` Grids (`S1 == S2 in S_26`) via Exact
//                   Necessary-and-Sufficient Column-Capacity-2 + Signed-Row-2-Coloring +
//                   13-Subset-Sum Bitmask-DP Theorem (verified vs 2x3 all-720 brute-force oracle)
//             * B2: Conjugated-Matrix `2x13` & `13x2` CM-Bifid (`S1 != S2`: 64x64=4,096 pairs in
//                   Frac->Trans, 64+256=320 pairs in Trans->Frac, plus exact (26!)^2 capacity audit)
//             across 5 coordinate schedules x 24 block periods B in {2..24, 97} x 105,982 Routes
//   - Part C: Physical Carved Right-Tableau (`26x26` Standard & Row-N Extra-L Right-Edge-Aligned
//             + 64 Keyword Tableaux) Nonlinear 2-Finger Block Cascade across 11 periods
//             B in {2,3,4,5,6,7,8,10,12,16,97} x 105,982 Routes x Both Orders + BC->ENE Holdout.

use std::convert::TryInto;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_START: usize = 21;
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_START: usize = 63;
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13), (69, 2),
    (70, 11), (71, 14), (72, 2), (73, 10),
];

const UNK73: [usize; 73] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92,
    93, 94, 95, 96,
];

const BIFID_PERIODS: [usize; 24] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 97,
];
const SER_SPANS: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12];
const CASCADE_PERIODS: [usize; 11] = [2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 97];

struct LmModels {
    init_lp: [f64; 26],
    bg_lp: [[f64; 26]; 26],
}

impl LmModels {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("Failed to read LM");
        let nums: Vec<f64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 26 + 676);
        let mut init_lp = [0.0f64; 26];
        let mut bg_lp = [[0.0f64; 26]; 26];
        init_lp.copy_from_slice(&nums[0..26]);
        for i in 0..26 {
            bg_lp[i].copy_from_slice(&nums[(26 + i * 26)..(26 + (i + 1) * 26)]);
        }
        Self { init_lp, bg_lp }
    }

    #[inline(always)]
    fn score_unk73(&self, pt: &[u8; N]) -> f64 {
        let mut s = self.init_lp[pt[UNK73[0]] as usize];
        for k in 1..73 {
            let u_prev = UNK73[k - 1];
            let u_cur = UNK73[k];
            if u_cur == u_prev + 1 {
                s += self.bg_lp[pt[u_prev] as usize][pt[u_cur] as usize];
            } else {
                s += self.init_lp[pt[u_cur] as usize];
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
// PART A: 26-Letter Visual Matrix Digraphs (`Playfair`, `Two-Square`, `Four-Square`)
// ============================================================================

#[derive(Clone)]
struct DigraphTable {
    kind: u8, // 0 = Playfair, 1 = TwoSquare, 2 = FourSquare
    desc: String,
    enc: [u16; 676], // `(c1 << 8) | c2`
    dec: [u16; 676], // `(p1 << 8) | p2`
    enc_1: [u8; 26], // singleton transform for the 97th unpaired letter (`c = enc_1[p]`)
    dec_1: [u8; 26],
}

#[derive(Clone)]
struct GridGeom {
    rows: usize,
    cols: usize,
    name: &'static str,
    row_len: [usize; 16],
    col_len: [usize; 16],
}

impl GridGeom {
    fn new(rows: usize, cols: usize, name: &'static str) -> Self {
        let mut row_len = [0usize; 16];
        let mut col_len = [0usize; 16];
        for idx in 0..26 {
            let r = idx / cols;
            let c = idx % cols;
            row_len[r] += 1;
            col_len[c] += 1;
        }
        Self { rows, cols, name, row_len, col_len }
    }
}

fn build_playfair_table(st: &AlphaStrip, g: &GridGeom, blank_rule: u8) -> DigraphTable {
    let mut grid = [255u8; 32];
    let mut pr = [0usize; 26];
    let mut pc = [0usize; 26];
    for idx in 0..26 {
        let ch = st.chars[idx];
        grid[idx] = ch;
        pr[ch as usize] = idx / g.cols;
        pc[ch as usize] = idx % g.cols;
    }
    let mut enc = [0u16; 676];
    let mut dec = [u16::MAX; 676];
    for p1 in 0..26usize {
        for p2 in 0..26usize {
            let (c1_out, c2_out): (u8, u8) = if p1 == p2 {
                let nxt = st.chars[((st.pos_of[p1] as usize) + 1) % 26];
                (nxt, nxt)
            } else {
                let (r1, c1) = (pr[p1], pc[p1]);
                let (r2, c2) = (pr[p2], pc[p2]);
                if r1 == r2 {
                    let rl = g.row_len[r1];
                    (grid[r1 * g.cols + ((c1 + 1) % rl)], grid[r2 * g.cols + ((c2 + 1) % rl)])
                } else if c1 == c2 {
                    let cl = g.col_len[c1];
                    (grid[((r1 + 1) % cl) * g.cols + c1], grid[((r2 + 1) % cl) * g.cols + c2])
                } else {
                    let x1 = grid[r1 * g.cols + c2];
                    let x2 = grid[r2 * g.cols + c1];
                    if x1 != 255 && x2 != 255 {
                        (x1, x2)
                    } else if blank_rule == 0 {
                        (p2 as u8, p1 as u8)
                    } else {
                        (p1 as u8, p2 as u8)
                    }
                }
            };
            let p_idx = p1 * 26 + p2;
            let c_idx = (c1_out as usize) * 26 + (c2_out as usize);
            enc[p_idx] = ((c1_out as u16) << 8) | (c2_out as u16);
            dec[c_idx] = ((p1 as u16) << 8) | (p2 as u16);
        }
    }
    let mut enc_1 = [0u8; 26];
    let mut dec_1 = [0u8; 26];
    for p in 0..26u8 { enc_1[p as usize] = p; dec_1[p as usize] = p; }
    DigraphTable {
        kind: 0,
        desc: format!("PF/{}/{}/br{}", g.name, st.name, blank_rule),
        enc,
        dec,
        enc_1,
        dec_1,
    }
}

fn build_twosquare_table(s1: &AlphaStrip, s2: &AlphaStrip, g: &GridGeom, orient: u8) -> DigraphTable {
    let mut g1 = [255u8; 32];
    let mut g2 = [255u8; 32];
    let mut r1_of = [0usize; 26];
    let mut c1_of = [0usize; 26];
    let mut r2_of = [0usize; 26];
    let mut c2_of = [0usize; 26];
    for idx in 0..26 {
        let a = s1.chars[idx];
        let b = s2.chars[idx];
        g1[idx] = a;
        g2[idx] = b;
        r1_of[a as usize] = idx / g.cols;
        c1_of[a as usize] = idx % g.cols;
        r2_of[b as usize] = idx / g.cols;
        c2_of[b as usize] = idx % g.cols;
    }
    let mut enc = [0u16; 676];
    let mut dec = [u16::MAX; 676];
    for p1 in 0..26usize {
        for p2 in 0..26usize {
            let (r1, c1) = (r1_of[p1], c1_of[p1]);
            let (r2, c2) = (r2_of[p2], c2_of[p2]);
            let (c1_out, c2_out): (u8, u8) = if orient == 0 {
                // Horizontal Two-Square: `c_out1 in S2`, `c_out2 in S1`
                let x1 = g2[r1 * g.cols + c2];
                let x2 = g1[r2 * g.cols + c1];
                if x1 != 255 && x2 != 255 {
                    (x1, x2)
                } else {
                    (g2[r2 * g.cols + c2], g1[r1 * g.cols + c1])
                }
            } else {
                // Vertical Two-Square: `c_out1 in S1`, `c_out2 in S2`
                if c1 == c2 {
                    let cl = g.col_len[c1];
                    (g1[((r1 + 1) % cl) * g.cols + c1], g2[((r2 + 1) % cl) * g.cols + c2])
                } else {
                    let x1 = g1[r1 * g.cols + c2];
                    let x2 = g2[r2 * g.cols + c1];
                    if x1 != 255 && x2 != 255 {
                        (x1, x2)
                    } else {
                        (g1[r1 * g.cols + c1], g2[r2 * g.cols + c2])
                    }
                }
            };
            let p_idx = p1 * 26 + p2;
            let c_idx = (c1_out as usize) * 26 + (c2_out as usize);
            enc[p_idx] = ((c1_out as u16) << 8) | (c2_out as u16);
            dec[c_idx] = ((p1 as u16) << 8) | (p2 as u16);
        }
    }
    let mut enc_1 = [0u8; 26];
    let mut dec_1 = [0u8; 26];
    for p in 0..26u8 { enc_1[p as usize] = p; dec_1[p as usize] = p; }
    DigraphTable {
        kind: 1,
        desc: format!("2SQ/{}/{}/{}/{}", g.name, if orient == 0 { "H" } else { "V" }, s1.name, s2.name),
        enc,
        dec,
        enc_1,
        dec_1,
    }
}

fn build_foursquare_table(
    sul: &AlphaStrip,
    sur: &AlphaStrip,
    sll: &AlphaStrip,
    slr: &AlphaStrip,
    g: &GridGeom,
) -> DigraphTable {
    let mut gur = [255u8; 32];
    let mut gll = [255u8; 32];
    let mut rul = [0usize; 26];
    let mut cul = [0usize; 26];
    let mut rlr = [0usize; 26];
    let mut clr = [0usize; 26];
    for idx in 0..26 {
        let a = sul.chars[idx];
        let d = slr.chars[idx];
        gur[idx] = sur.chars[idx];
        gll[idx] = sll.chars[idx];
        rul[a as usize] = idx / g.cols;
        cul[a as usize] = idx % g.cols;
        rlr[d as usize] = idx / g.cols;
        clr[d as usize] = idx % g.cols;
    }
    let mut enc = [0u16; 676];
    let mut dec = [u16::MAX; 676];
    for p1 in 0..26usize {
        for p2 in 0..26usize {
            let (r1, c1) = (rul[p1], cul[p1]);
            let (r2, c2) = (rlr[p2], clr[p2]);
            let x1 = gur[r1 * g.cols + c2];
            let x2 = gll[r2 * g.cols + c1];
            let (c1_out, c2_out) = if x1 != 255 && x2 != 255 {
                (x1, x2)
            } else {
                (gur[r2 * g.cols + c2], gll[r1 * g.cols + c1])
            };
            let p_idx = p1 * 26 + p2;
            let c_idx = (c1_out as usize) * 26 + (c2_out as usize);
            enc[p_idx] = ((c1_out as u16) << 8) | (c2_out as u16);
            dec[c_idx] = ((p1 as u16) << 8) | (p2 as u16);
        }
    }
    let mut enc_1 = [0u8; 26];
    let mut dec_1 = [0u8; 26];
    for p in 0..26u8 { enc_1[p as usize] = p; dec_1[p as usize] = p; }
    DigraphTable {
        kind: 2,
        desc: format!("4SQ/{}/{}/{}/{}/{}", g.name, sul.name, sur.name, sll.name, slr.name),
        enc,
        dec,
        enc_1,
        dec_1,
    }
}

#[derive(Clone)]
struct Pairing97 {
    span: usize,
    rem_at_zero: bool,
    desc: String,
    pairs: [(usize, usize); 48],
    rem_idx: usize,
    // Pre-extracted crib checks for `Digraph -> Trans`!
    // Each entry: `(is_pair, u_a, u_b, check_first, p_a, check_second, p_b, is_ene_mask, is_bc_mask)`
    crib_ops: Vec<(bool, usize, usize, bool, u8, bool, u8)>,
    bc_ops: Vec<(bool, usize, usize, bool, u8, bool, u8)>,
    ene_ops: Vec<(bool, usize, usize, bool, u8, bool, u8)>,
    // Anchor complete pair inside ENE (for `s <= 6`) and inside BC (for `s <= 5`):
    ene_anchor: Option<(usize, usize, u8, u8)>,
    bc_anchor: Option<(usize, usize, u8, u8)>,
}

fn build_pairing97(span: usize, rem_at_zero: bool) -> Pairing97 {
    let (offset, rem_idx) = if rem_at_zero { (1usize, 0usize) } else { (0usize, 96usize) };
    let mut pairs = [(0usize, 0usize); 48];
    let mut k = 0usize;
    let mut pos = 0usize;
    while pos < 96 {
        let rem = 96 - pos;
        let half = span.min(rem / 2);
        for j in 0..half {
            pairs[k] = (offset + pos + j, offset + pos + half + j);
            k += 1;
        }
        pos += 2 * half;
    }
    assert_eq!(k, 48);

    let mut crib_at = [255u8; N];
    for &(u, pv) in &CRIBS24 { crib_at[u] = pv; }
    let is_ene = |u: usize| (21..34).contains(&u);
    let is_bc = |u: usize| (63..74).contains(&u);

    let mut crib_ops = Vec::new();
    let mut bc_ops = Vec::new();
    let mut ene_ops = Vec::new();
    let mut ene_anchor = None;
    let mut bc_anchor = None;

    for &(ua, ub) in &pairs {
        let ca = crib_at[ua];
        let cb = crib_at[ub];
        if ca != 255 || cb != 255 {
            crib_ops.push((true, ua, ub, ca != 255, ca, cb != 255, cb));
        }
        if (is_bc(ua) && ca != 255) || (is_bc(ub) && cb != 255) {
            bc_ops.push((true, ua, ub, is_bc(ua), ca, is_bc(ub), cb));
        }
        if (is_ene(ua) && ca != 255) || (is_ene(ub) && cb != 255) {
            ene_ops.push((true, ua, ub, is_ene(ua), ca, is_ene(ub), cb));
        }
        if ene_anchor.is_none() && is_ene(ua) && is_ene(ub) {
            ene_anchor = Some((ua, ub, ca, cb));
        }
        if bc_anchor.is_none() && is_bc(ua) && is_bc(ub) {
            bc_anchor = Some((ua, ub, ca, cb));
        }
    }
    if crib_at[rem_idx] != 255 {
        let cr = crib_at[rem_idx];
        crib_ops.push((false, rem_idx, rem_idx, true, cr, false, 0));
    }

    Pairing97 {
        span,
        rem_at_zero,
        desc: format!("s{}_{}", span, if rem_at_zero { "rem0" } else { "rem96" }),
        pairs,
        rem_idx,
        crib_ops,
        bc_ops,
        ene_ops,
        ene_anchor,
        bc_anchor,
    }
}

// ============================================================================
// PART B: Exact `2 x K` All-(2K)! Necessary & Sufficient Bitmask-DP Solver
// ============================================================================

fn solve_2xk_exact(
    k_cols: usize,
    col_eqs: &[(u8, u8)],
    row_eqs: &[(u8, u8)],
) -> Option<Vec<u8>> {
    let n_sym = 2 * k_cols;
    assert!(n_sym <= 26);
    let mut partner = [255u8; 26];
    for &(a, b) in col_eqs {
        if a == b { continue; }
        let ua = a as usize;
        let ub = b as usize;
        let pa = partner[ua];
        if pa == b { continue; }
        if pa != 255 || partner[ub] != 255 {
            return None;
        }
        partner[ua] = b;
        partner[ub] = a;
    }

    // Signed Union-Find on `0..n_sym` for row 2-coloring!
    let mut parent = [0u8; 26];
    let mut parity = [0u8; 26];
    for x in 0..n_sym { parent[x] = x as u8; }

    fn find_s(x: usize, parent: &mut [u8; 26], parity: &mut [u8; 26]) -> (usize, u8) {
        let p = parent[x] as usize;
        if p == x {
            return (x, 0);
        }
        let (r, px) = find_s(p, parent, parity);
        parent[x] = r as u8;
        parity[x] ^= px;
        (r, parity[x])
    }

    let mut union_s = |a: usize, b: usize, req_xor: u8| -> bool {
        let (ra, xa) = find_s(a, &mut parent, &mut parity);
        let (rb, xb) = find_s(b, &mut parent, &mut parity);
        if ra == rb {
            return (xa ^ xb) == req_xor;
        }
        parent[ra] = rb as u8;
        parity[ra] = xa ^ xb ^ req_xor;
        true
    };

    for &(a, b) in row_eqs {
        if !union_s(a as usize, b as usize, 0) {
            return None;
        }
    }
    for a in 0..n_sym {
        let b = partner[a];
        if b != 255 && (a as u8) < b {
            if !union_s(a, b as usize, 1) {
                return None;
            }
        }
    }

    let mut root_of = [0usize; 26];
    let mut col_of = [0u8; 26];
    let mut root_to_cid = [255u8; 26];
    let mut cnt0 = [0usize; 26];
    let mut cnt1 = [0usize; 26];
    let mut n_comp = 0usize;

    for x in 0..n_sym {
        let (r, cx) = find_s(x, &mut parent, &mut parity);
        root_of[x] = r;
        col_of[x] = cx;
        if root_to_cid[r] == 255 {
            root_to_cid[r] = n_comp as u8;
            n_comp += 1;
        }
        let cid = root_to_cid[r] as usize;
        if cx == 0 { cnt0[cid] += 1; } else { cnt1[cid] += 1; }
    }

    let mut dp_hist = [0u32; 27];
    dp_hist[0] = 1u32;
    for q in 0..n_comp {
        dp_hist[q + 1] = (dp_hist[q] << cnt0[q]) | (dp_hist[q] << cnt1[q]);
    }
    if ((dp_hist[n_comp] >> k_cols) & 1) == 0 {
        return None;
    }

    // Reconstruct concrete `2 x K` grid (`2 * k_cols` bytes)!
    let mut flip_cid = [0u8; 26];
    let mut w = k_cols;
    for q in (0..n_comp).rev() {
        if w >= cnt0[q] && ((dp_hist[q] >> (w - cnt0[q])) & 1) != 0 {
            flip_cid[q] = 0;
            w -= cnt0[q];
        } else {
            flip_cid[q] = 1;
            w -= cnt1[q];
        }
    }
    assert_eq!(w, 0);

    let mut row_x = [0u8; 26];
    for x in 0..n_sym {
        let cid = root_to_cid[root_of[x]] as usize;
        row_x[x] = col_of[x] ^ flip_cid[cid];
    }

    let mut grid = vec![255u8; n_sym];
    let mut col_idx = 0usize;
    for a in 0..n_sym {
        let b = partner[a];
        if b != 255 && (a as u8) < b {
            let ub = b as usize;
            assert_ne!(row_x[a], row_x[ub]);
            if row_x[a] == 0 {
                grid[col_idx] = a as u8;
                grid[k_cols + col_idx] = ub as u8;
            } else {
                grid[col_idx] = ub as u8;
                grid[k_cols + col_idx] = a as u8;
            }
            col_idx += 1;
        }
    }
    let mut rem_r0 = Vec::new();
    let mut rem_r1 = Vec::new();
    for x in 0..n_sym {
        if partner[x] == 255 {
            if row_x[x] == 0 { rem_r0.push(x as u8); } else { rem_r1.push(x as u8); }
        }
    }
    assert_eq!(rem_r0.len(), k_cols - col_idx);
    assert_eq!(rem_r1.len(), k_cols - col_idx);
    for j in 0..rem_r0.len() {
        grid[col_idx + j] = rem_r0[j];
        grid[k_cols + col_idx + j] = rem_r1[j];
    }
    Some(grid)
}

#[derive(Clone)]
struct BifidSchedule {
    period: usize,
    mode: u8, // 0=shift_col1, 1=shift_col2, 2=rev_col, 3=rev_row, 4=half_swap_col
    desc: String,
    r_src: [usize; N],
    c_src: [usize; N],
}

fn build_bifid_schedule(period: usize, mode: u8) -> BifidSchedule {
    let m_nm = match mode {
        0 => "shift_col1",
        1 => "shift_col2",
        2 => "rev_col",
        3 => "rev_row",
        _ => "half_swap_col",
    };
    let mut r_src = [0usize; N];
    let mut c_src = [0usize; N];
    let mut start = 0usize;
    while start < N {
        let m = period.min(N - start);
        for i in 0..m {
            match mode {
                0 => {
                    r_src[start + i] = start + i;
                    c_src[start + i] = start + ((i + m - 1) % m);
                }
                1 => {
                    r_src[start + i] = start + i;
                    let back = (i + 2 * m - (2 % m)) % m;
                    c_src[start + i] = start + back;
                }
                2 => {
                    r_src[start + i] = start + i;
                    c_src[start + i] = start + (m - 1 - i);
                }
                3 => {
                    r_src[start + i] = start + (m - 1 - i);
                    c_src[start + i] = start + i;
                }
                _ => {
                    let h = m / 2;
                    r_src[start + i] = start + i;
                    let partner = if i < h {
                        i + h
                    } else if i < 2 * h {
                        i - h
                    } else {
                        i
                    };
                    c_src[start + i] = start + partner;
                }
            }
        }
        start += m;
    }
    BifidSchedule {
        period,
        mode,
        desc: format!("B{}_{}", period, m_nm),
        r_src,
        c_src,
    }
}

fn encrypt_cm_bifid(pt: &[u8; N], s1: &[u8; 26], pos1: &[u8; 26], s2: &[u8; 26], cols: usize, sch: &BifidSchedule) -> [u8; N] {
    let _ = s1;
    let mut out = [0u8; N];
    let mut start = 0usize;
    while start < N {
        let m = sch.period.min(N - start);
        let mut r = [0usize; N];
        let mut c = [0usize; N];
        for i in 0..m {
            let p = pos1[pt[start + i] as usize] as usize;
            r[i] = p / cols;
            c[i] = p % cols;
        }
        for i in 0..m {
            let (nr, nc) = match sch.mode {
                0 => (r[i], c[(i + 1) % m]),
                1 => (r[i], c[(i + 2) % m]),
                2 => (r[i], c[m - 1 - i]),
                3 => (r[m - 1 - i], c[i]),
                _ => {
                    let h = m / 2;
                    let pc = if i < h { i + h } else if i < 2 * h { i - h } else { i };
                    (r[i], c[pc])
                }
            };
            out[start + i] = s2[nr * cols + nc];
        }
        start += m;
    }
    out
}

#[inline(always)]
fn decrypt_cm_bifid_stream(ct: &[u8; N], s1: &[u8; 26], pos2: &[u8; 26], cols: usize, sch: &BifidSchedule) -> [u8; N] {
    let mut out = [0u8; N];
    for i in 0..N {
        let pr = (pos2[ct[sch.r_src[i]] as usize] as usize) / cols;
        let pc = (pos2[ct[sch.c_src[i]] as usize] as usize) % cols;
        out[i] = s1[pr * cols + pc];
    }
    out
}

/// Exact capacity-2 + row-bipartiteness check for arbitrary `(S1, S2) in (26!)^2` (`2x13` if `is_2x13` else `13x2`).
/// Note: in `Frac -> Trans` (`ca[ci] = mid[r_src[u]]`, `cb[ci] = mid[c_src[u]]`),
/// `E` is at `ci = 0, 9, 14` and `T` is at `ci = 3, 7, 12`!
#[inline(always)]
fn check_cm_any_26fact_pair(ca: &[u8; 24], cb: &[u8; 24], is_2x13: bool) -> bool {
    // Fast O(1) 3-repeat pigeonhole prefilter: in `2x13`, each column of `S2` holds <= 2 letters;
    // in `13x2`, each row of `S2` holds <= 2 letters!
    let cap2_arr = if is_2x13 { cb } else { ca };
    let e0 = cap2_arr[0];
    let e1 = cap2_arr[9];
    let e2 = cap2_arr[14];
    if e0 != e1 && e0 != e2 && e1 != e2 {
        return false;
    }
    let t0 = cap2_arr[3];
    let t1 = cap2_arr[7];
    let t2 = cap2_arr[12];
    if t0 != t1 && t0 != t2 && t1 != t2 {
        return false;
    }

    // Full 52-node capacity-2 Union-Find on the size-2 axis (`0..26` in S1, `26..52` in S2)!
    let mut par = [0u8; 52];
    let mut cnt1 = [0u8; 52];
    let mut cnt2 = [0u8; 52];
    for x in 0..26 { par[x] = x as u8; cnt1[x] = 1; }
    for x in 26..52 { par[x] = x as u8; cnt2[x] = 1; }

    fn find52(mut x: usize, par: &mut [u8; 52]) -> usize {
        while par[x] as usize != x {
            let gp = par[par[x] as usize];
            par[x] = gp;
            x = gp as usize;
        }
        x
    }

    for ci in 0..24 {
        let p = CRIBS24[ci].1 as usize;
        let q = 26 + (cap2_arr[ci] as usize);
        let rp = find52(p, &mut par);
        let rq = find52(q, &mut par);
        if rp != rq {
            let n1 = cnt1[rp] + cnt1[rq];
            let n2 = cnt2[rp] + cnt2[rq];
            if n1 > 2 || n2 > 2 {
                return false;
            }
            par[rp] = rq as u8;
            cnt1[rq] = n1;
            cnt2[rq] = n2;
        }
    }

    // Signed 52-node 2-coloring on the size-13 axis (2 rows in `2x13`, or 2 cols in `13x2`)!
    let cap13_arr = if is_2x13 { ca } else { cb };
    let mut rpar = [0u8; 52];
    let mut rxor = [0u8; 52];
    for x in 0..52 { rpar[x] = x as u8; }

    fn find_s52(x: usize, rpar: &mut [u8; 52], rxor: &mut [u8; 52]) -> (usize, u8) {
        let p = rpar[x] as usize;
        if p == x { return (x, 0); }
        let (r, px) = find_s52(p, rpar, rxor);
        rpar[x] = r as u8;
        rxor[x] ^= px;
        (r, rxor[x])
    }

    let mut union_s52 = |a: usize, b: usize, req: u8| -> bool {
        let (ra, xa) = find_s52(a, &mut rpar, &mut rxor);
        let (rb, xb) = find_s52(b, &mut rpar, &mut rxor);
        if ra == rb { return (xa ^ xb) == req; }
        rpar[ra] = rb as u8;
        rxor[ra] = xa ^ xb ^ req;
        true
    };

    for ci in 0..24 {
        let p = CRIBS24[ci].1 as usize;
        let q = 26 + (cap13_arr[ci] as usize);
        if !union_s52(p, q, 0) {
            return false;
        }
    }
    // Any two distinct S1 letters (or two distinct S2 letters) in the same size-2 component MUST have opposite color!
    let mut first_s1 = [255u8; 52];
    let mut first_s2 = [255u8; 52];
    for x in 0..26 {
        let r = find52(x, &mut par);
        if first_s1[r] == 255 {
            first_s1[r] = x as u8;
        } else if !union_s52(first_s1[r] as usize, x, 1) {
            return false;
        }
    }
    for x in 26..52 {
        let r = find52(x, &mut par);
        if first_s2[r] == 255 {
            first_s2[r] = x as u8;
        } else if !union_s52(first_s2[r] as usize, x, 1) {
            return false;
        }
    }
    true
}

// ============================================================================
// PART C: Physical Carved Right-Tableau (incl. Row-N Extra-L) Block Cascade
// ============================================================================

#[derive(Clone)]
struct LatinCascadeOp {
    desc: String,
    f_enc: [[u8; 26]; 26],   // `u = f_enc[x][y]`
    f_inv_y: [[u8; 26]; 26], // `y = f_inv_y[x][u]`
}

fn build_latin_ops(strips: &[AlphaStrip], kry_pos: &[u8; 26]) -> Vec<LatinCascadeOp> {
    let mut ops = Vec::with_capacity(260);
    let kry = &strips[1].chars;

    // 1. Physical Right-Edge Extra-L Tableau (`TABLEAU_ROWS[1..27][-26:]`: rows `0..26` shift `+4`, except `r == 13` ['N'] shifts `+5`!)
    {
        let mut body = [[0u8; 26]; 26];
        let mut inv_c = [[0u8; 26]; 26];
        for r in 0..26usize {
            let sh = if r == 13 { 5usize } else { 4usize };
            for c in 0..26usize {
                let ch = kry[(r + sh + c) % 26];
                body[r][c] = ch;
                inv_c[r][ch as usize] = c as u8;
            }
        }
        ops.push(LatinCascadeOp { desc: "ExtraL_RightEdge/RowSTD_ScanBody".to_string(), f_enc: inv_c, f_inv_y: body });
        ops.push(LatinCascadeOp { desc: "ExtraL_RightEdge/RowSTD_ColSTD".to_string(), f_enc: body, f_inv_y: inv_c });
        let mut body_k = [[0u8; 26]; 26];
        let mut inv_ck = [[0u8; 26]; 26];
        for x in 0..26usize {
            let r = kry_pos[x] as usize;
            body_k[x] = body[r];
            inv_ck[x] = inv_c[r];
        }
        ops.push(LatinCascadeOp { desc: "ExtraL_RightEdge/RowKRY_ScanBody".to_string(), f_enc: inv_ck, f_inv_y: body_k });
        ops.push(LatinCascadeOp { desc: "ExtraL_RightEdge/RowKRY_ColSTD".to_string(), f_enc: body_k, f_inv_y: inv_ck });
    }

    // 2. All 64 Keyword Tableaux (`body[r][c] = S_k[(r + c) % 26]`, including `S_1 = KRYPTOS` standard Left-Edge Right-Tableau!)
    for st in strips {
        let mut body = [[0u8; 26]; 26];
        let mut inv_c = [[0u8; 26]; 26];
        for r in 0..26usize {
            for c in 0..26usize {
                let ch = st.chars[(r + c) % 26];
                body[r][c] = ch;
                inv_c[r][ch as usize] = c as u8;
            }
        }
        ops.push(LatinCascadeOp { desc: format!("Tab_{}/RowSTD_ScanBody", st.name), f_enc: inv_c, f_inv_y: body });
        ops.push(LatinCascadeOp { desc: format!("Tab_{}/RowSTD_ColSTD", st.name), f_enc: body, f_inv_y: inv_c });
        let mut body_k = [[0u8; 26]; 26];
        let mut inv_ck = [[0u8; 26]; 26];
        for x in 0..26usize {
            let r = kry_pos[x] as usize;
            body_k[x] = body[r];
            inv_ck[x] = inv_c[r];
        }
        ops.push(LatinCascadeOp { desc: format!("Tab_{}/RowKRY_ScanBody", st.name), f_enc: inv_ck, f_inv_y: body_k });
        ops.push(LatinCascadeOp { desc: format!("Tab_{}/RowKRY_ColSTD", st.name), f_enc: body_k, f_inv_y: inv_ck });
    }
    assert_eq!(ops.len(), 260);
    ops
}

fn encrypt_cascade(pt: &[u8; N], op: &LatinCascadeOp, period: usize, rev_dir: bool) -> [u8; N] {
    let mut u_out = [0u8; N];
    let mut start = 0usize;
    while start < N {
        let m = period.min(N - start);
        if m == 1 {
            u_out[start] = op.f_enc[0][pt[start] as usize];
        } else if !rev_dir {
            u_out[start] = op.f_enc[pt[start + m - 1] as usize][pt[start] as usize];
            for i in 1..m {
                u_out[start + i] = op.f_enc[u_out[start + i - 1] as usize][pt[start + i] as usize];
            }
        } else {
            u_out[start + m - 1] = op.f_enc[pt[start] as usize][pt[start + m - 1] as usize];
            for i in (0..(m - 1)).rev() {
                u_out[start + i] = op.f_enc[u_out[start + i + 1] as usize][pt[start + i] as usize];
            }
        }
        start += m;
    }
    u_out
}

fn decrypt_cascade(u_in: &[u8; N], op: &LatinCascadeOp, period: usize, rev_dir: bool) -> [u8; N] {
    let mut pt = [0u8; N];
    let mut start = 0usize;
    while start < N {
        let m = period.min(N - start);
        if m == 1 {
            pt[start] = op.f_inv_y[0][u_in[start] as usize];
        } else if !rev_dir {
            let p_last = op.f_inv_y[u_in[start + m - 2] as usize][u_in[start + m - 1] as usize];
            pt[start + m - 1] = p_last;
            for i in 1..(m - 1) {
                pt[start + i] = op.f_inv_y[u_in[start + i - 1] as usize][u_in[start + i] as usize];
            }
            pt[start] = op.f_inv_y[p_last as usize][u_in[start] as usize];
        } else {
            let p_first = op.f_inv_y[u_in[start + 1] as usize][u_in[start] as usize];
            pt[start] = p_first;
            for i in 1..(m - 1) {
                pt[start + i] = op.f_inv_y[u_in[start + i + 1] as usize][u_in[start + i] as usize];
            }
            pt[start + m - 1] = op.f_inv_y[p_first as usize][u_in[start + m - 1] as usize];
        }
        start += m;
    }
    pt
}

#[inline(always)]
fn decrypt_cascade_at(u_idx: usize, ct: &[u8; N], rt: &[u8; N], op: &LatinCascadeOp, period: usize, rev_dir: bool) -> u8 {
    let start = (u_idx / period) * period;
    let m = period.min(N - start);
    if m == 1 {
        return op.f_inv_y[0][ct[rt[start] as usize] as usize];
    }
    let i = u_idx - start;
    if !rev_dir {
        if i >= 1 {
            op.f_inv_y[ct[rt[u_idx - 1] as usize] as usize][ct[rt[u_idx] as usize] as usize]
        } else {
            let p_last = op.f_inv_y[ct[rt[start + m - 2] as usize] as usize][ct[rt[start + m - 1] as usize] as usize];
            op.f_inv_y[p_last as usize][ct[rt[start] as usize] as usize]
        }
    } else if i + 1 < m {
        op.f_inv_y[ct[rt[u_idx + 1] as usize] as usize][ct[rt[u_idx] as usize] as usize]
    } else {
        let p_first = op.f_inv_y[ct[rt[start + 1] as usize] as usize][ct[rt[start] as usize] as usize];
        op.f_inv_y[p_first as usize][ct[rt[start + m - 1] as usize] as usize]
    }
}

// ============================================================================
// Witnesses & Job Summary
// ============================================================================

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
    a1_playfair_26_hits: u64,
    a2_twosquare_26_hits: u64,
    a3_foursquare_26_hits: u64,
    a_holdout_bc_hits: u64,
    a_holdout_best_ene: usize,
    b1_bifid_2x13_26fact_hits: u64,
    b2_cmbifid_fixed_pairs_hits: u64,
    b2_cmbifid_any_26fact_pair_survivors: u64,
    c_tableau_cascade_hits: u64,
    c_holdout_bc_hits: u64,
    c_holdout_best_ene: usize,
    best_a: Option<HitWitness>,
    best_b: Option<HitWitness>,
    best_c: Option<HitWitness>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a1_playfair_26_hits: 0,
            a2_twosquare_26_hits: 0,
            a3_foursquare_26_hits: 0,
            a_holdout_bc_hits: 0,
            a_holdout_best_ene: 0,
            b1_bifid_2x13_26fact_hits: 0,
            b2_cmbifid_fixed_pairs_hits: 0,
            b2_cmbifid_any_26fact_pair_survivors: 0,
            c_tableau_cascade_hits: 0,
            c_holdout_bc_hits: 0,
            c_holdout_best_ene: 0,
            best_a: None,
            best_b: None,
            best_c: None,
        }
    }

    fn to_json(&self) -> String {
        let f_opt = |w: &Option<HitWitness>| w.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a1_playfair_26_hits\":{},\"a2_twosquare_26_hits\":{},\"a3_foursquare_26_hits\":{},\"a_holdout_bc_hits\":{},\"a_holdout_best_ene\":{},\"b1_bifid_2x13_26fact_hits\":{},\"b2_cmbifid_fixed_pairs_hits\":{},\"b2_cmbifid_any_26fact_pair_survivors\":{},\"c_tableau_cascade_hits\":{},\"c_holdout_bc_hits\":{},\"c_holdout_best_ene\":{},\"best_a\":{},\"best_b\":{},\"best_c\":{}}}",
            self.id,
            self.a1_playfair_26_hits,
            self.a2_twosquare_26_hits,
            self.a3_foursquare_26_hits,
            self.a_holdout_bc_hits,
            self.a_holdout_best_ene,
            self.b1_bifid_2x13_26fact_hits,
            self.b2_cmbifid_fixed_pairs_hits,
            self.b2_cmbifid_any_26fact_pair_survivors,
            self.c_tableau_cascade_hits,
            self.c_holdout_bc_hits,
            self.c_holdout_best_ene,
            f_opt(&self.best_a),
            f_opt(&self.best_b),
            f_opt(&self.best_c),
        )
    }
}

// ============================================================================
// Startup Exactness Oracles
// ============================================================================

fn run_startup_oracles(
    digraphs: &[DigraphTable],
    bifid_scheds: &[BifidSchedule],
    latin_ops: &[LatinCascadeOp],
    strips: &[AlphaStrip],
) -> usize {
    let mut checks = 0usize;

    // Oracle 1: Verify EVERY single one of the 4,608 Digraph tables is a 676 -> 676 exact bijection!
    for dt in digraphs {
        for p_idx in 0..676usize {
            let c_pack = dt.enc[p_idx];
            let c_idx = ((c_pack >> 8) as usize) * 26 + ((c_pack & 0xFF) as usize);
            let p_back = dt.dec[c_idx];
            assert_ne!(p_back, u16::MAX, "Non-surjective digraph table {}", dt.desc);
            let pb_idx = ((p_back >> 8) as usize) * 26 + ((p_back & 0xFF) as usize);
            assert_eq!(pb_idx, p_idx, "Digraph inverse mismatch on {}", dt.desc);
        }
    }
    checks += digraphs.len();

    // Oracle 2: Exact `solve_2xk_exact` (`K = 3`, `n_sym = 6`) vs brute-force ALL `6! = 720` `2x3` grids across 300 random trials!
    let mut perms6: Vec<[u8; 6]> = Vec::with_capacity(720);
    fn gen_p6(cur: &mut [u8; 6], idx: usize, out: &mut Vec<[u8; 6]>) {
        if idx == 6 {
            out.push(*cur);
            return;
        }
        for i in idx..6 {
            cur.swap(idx, i);
            gen_p6(cur, idx + 1, out);
            cur.swap(idx, i);
        }
    }
    let mut init6 = [0, 1, 2, 3, 4, 5];
    gen_p6(&mut init6, 0, &mut perms6);
    assert_eq!(perms6.len(), 720);

    let mut rng = 0x2960_2026_FEDC_BA98u64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };

    for trial in 0..300usize {
        let n_ce = 1 + (trial % 6);
        let n_re = 1 + ((trial * 3) % 6);
        let mut col_eqs = Vec::with_capacity(n_ce);
        let mut row_eqs = Vec::with_capacity(n_re);
        for _ in 0..n_ce {
            col_eqs.push(((next_u() % 6) as u8, (next_u() % 6) as u8));
        }
        for _ in 0..n_re {
            row_eqs.push(((next_u() % 6) as u8, (next_u() % 6) as u8));
        }

        let res = solve_2xk_exact(3, &col_eqs, &row_eqs);
        let mut bf_sat = false;
        'bf6: for g in &perms6 {
            let mut pos = [0usize; 6];
            for idx in 0..6 { pos[g[idx] as usize] = idx; }
            for &(a, b) in &col_eqs {
                if (pos[a as usize] % 3) != (pos[b as usize] % 3) { continue 'bf6; }
            }
            for &(a, b) in &row_eqs {
                if (pos[a as usize] / 3) != (pos[b as usize] / 3) { continue 'bf6; }
            }
            bf_sat = true;
            break 'bf6;
        }
        assert_eq!(res.is_some(), bf_sat, "2x3 exact solver vs 720-perm brute-force mismatch on trial {}", trial);
        if let Some(g) = res {
            let mut seen = 0u8;
            let mut pos = [0usize; 6];
            for idx in 0..6 {
                seen |= 1u8 << g[idx];
                pos[g[idx] as usize] = idx;
            }
            assert_eq!(seen, (1u8 << 6) - 1);
            for &(a, b) in &col_eqs {
                assert_eq!(pos[a as usize] % 3, pos[b as usize] % 3);
            }
            for &(a, b) in &row_eqs {
                assert_eq!(pos[a as usize] / 3, pos[b as usize] / 3);
            }
        }
        checks += 1;
    }

    // Oracle 3: Verify ALL 120 Bifid/CM-Bifid schedules (`2x13` & `13x2`) roundtrip 97 chars identically!
    let mut pt_rand = [0u8; N];
    for i in 0..N { pt_rand[i] = (next_u() % 26) as u8; }
    for sch in bifid_scheds {
        for &cols in &[13usize, 2usize] {
            let ct_b = encrypt_cm_bifid(&pt_rand, &strips[2].chars, &strips[2].pos_of, &strips[5].chars, cols, sch);
            let dec_b = decrypt_cm_bifid_stream(&ct_b, &strips[2].chars, &strips[5].pos_of, cols, sch);
            assert_eq!(dec_b, pt_rand, "CM-Bifid roundtrip mismatch on {}", sch.desc);
            checks += 1;
        }
    }

    // Oracle 4: Verify ALL 11 periods x both directions x Extra-L & Keyword Cascade roundtrip + prime anchors (23, 30, 67, 70)!
    let mut id_rt = [0u8; N];
    for i in 0..N { id_rt[i] = i as u8; }
    for &op_idx in &[0usize, 1, 2, 3, 4, 7, 15] {
        let op = &latin_ops[op_idx];
        for &per in &CASCADE_PERIODS {
            for &rev in &[false, true] {
                let u_enc = encrypt_cascade(&pt_rand, op, per, rev);
                let p_dec = decrypt_cascade(&u_enc, op, per, rev);
                assert_eq!(p_dec, pt_rand, "Cascade roundtrip mismatch on {} B={} rev={}", op.desc, per, rev);
                for u_i in 0..N {
                    assert_eq!(decrypt_cascade_at(u_i, &u_enc, &id_rt, op, per, rev), pt_rand[u_i]);
                }
                if !rev {
                    assert_eq!(op.f_inv_y[u_enc[22] as usize][u_enc[23] as usize], pt_rand[23]);
                    assert_eq!(op.f_inv_y[u_enc[66] as usize][u_enc[67] as usize], pt_rand[67]);
                } else {
                    assert_eq!(op.f_inv_y[u_enc[31] as usize][u_enc[30] as usize], pt_rand[30]);
                    assert_eq!(op.f_inv_y[u_enc[71] as usize][u_enc[70] as usize], pt_rand[70]);
                }
                checks += 1;
            }
        }
    }

    checks
}

// ============================================================================
// Route Pair Bucket Index (`97 x 97 = 9,409` flat CSR buckets!)
// ============================================================================

struct RouteBuckets {
    offsets: [u32; 9410],
    ids: Vec<u32>,
}

impl RouteBuckets {
    fn build(routes: &[[u8; N]], ua: usize, ub: usize) -> Self {
        let mut counts = [0u32; 9409];
        for rt in routes {
            let key = (rt[ua] as usize) * N + (rt[ub] as usize);
            counts[key] += 1;
        }
        let mut offsets = [0u32; 9410];
        let mut sum = 0u32;
        for k in 0..9409 {
            offsets[k] = sum;
            sum += counts[k];
        }
        offsets[9409] = sum;
        let mut cur = offsets;
        let mut ids = vec![0u32; routes.len()];
        for (r_id, rt) in routes.iter().enumerate() {
            let key = (rt[ua] as usize) * N + (rt[ub] as usize);
            let pos = cur[key] as usize;
            ids[pos] = r_id as u32;
            cur[key] += 1;
        }
        Self { offsets, ids }
    }

    #[inline(always)]
    fn slice(&self, za: usize, zb: usize) -> &[u32] {
        let key = za * N + zb;
        let s = self.offsets[key] as usize;
        let e = self.offsets[key + 1] as usize;
        &self.ids[s..e]
    }
}

fn decrypt_digraph_stream(ct: &[u8; N], dt: &DigraphTable, pr: &Pairing97) -> [u8; N] {
    let mut out = [0u8; N];
    for &(ua, ub) in &pr.pairs {
        let pk = dt.dec[(ct[ua] as usize) * 26 + (ct[ub] as usize)];
        out[ua] = (pk >> 8) as u8;
        out[ub] = (pk & 0xFF) as u8;
    }
    out[pr.rem_idx] = dt.dec_1[ct[pr.rem_idx] as usize];
    out
}

fn decrypt_digraph_sub_trans(ct: &[u8; N], rt: &[u8; N], dt: &DigraphTable, pr: &Pairing97) -> [u8; N] {
    let mut pt = [0u8; N];
    for &(ua, ub) in &pr.pairs {
        let ca = ct[rt[ua] as usize] as usize;
        let cb = ct[rt[ub] as usize] as usize;
        let pk = dt.dec[ca * 26 + cb];
        pt[ua] = (pk >> 8) as u8;
        pt[ub] = (pk & 0xFF) as u8;
    }
    pt[pr.rem_idx] = dt.dec_1[ct[rt[pr.rem_idx] as usize] as usize];
    pt
}

fn solve_single_job(
    job_id: &str,
    ct: &[u8; N],
    routes: &[[u8; N]],
    route_names: &[String],
    strips: &[AlphaStrip],
    digraphs: &[DigraphTable],   // `0..512` = Playfair, `512..2560` = TwoSquare, `2560..4608` = FourSquare
    pairings: &[Pairing97],      // `0..20` (`0,1` are `s=1`; `0..12` are `s=1..6`; `12..20` are `s=7..12`)
    b_21_22: &RouteBuckets,      // for `Trans -> Sub` ENE `(21='E', 22='A')`
    b_63_64: &RouteBuckets,      // for `Trans -> Sub` BC  `(63='B', 64='E')`
    b_pair_ene: &[Option<RouteBuckets>], // for `Digraph -> Trans` `p_id in 0..12` (`s <= 6`)
    b_pair_bc: &[Option<RouteBuckets>],  // for `Digraph -> Trans` `p_id in 0..2` (`s == 1` holdout)
    b_22_23: &RouteBuckets,      // for `Cascade -> Trans` fwd (`u=22, 23`)
    b_30_31: &RouteBuckets,      // for `Cascade -> Trans` rev (`u=30, 31`)
    b_66_67: &RouteBuckets,      // for `Cascade -> Trans` fwd BC holdout (`u=66, 67`)
    b_70_71: &RouteBuckets,      // for `Cascade -> Trans` rev BC holdout (`u=70, 71`)
    bifid_scheds: &[BifidSchedule],
    latin_ops: &[LatinCascadeOp],
    lm: &LmModels,
    n_threads: usize,
) -> JobSummary {
    // Positions of each ciphertext letter `0..26` in `ct`
    let mut ct_pos: [Vec<usize>; 26] = Default::default();
    for z in 0..N {
        ct_pos[ct[z] as usize].push(z);
    }

    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    // ========================================================================
    // PHASE 1: Part A Digraphs (`s=1..6` via exact CSR pair-buckets + `Trans -> Digraph` all `s`)
    //          + Part B2 (`Trans -> CM-Bifid` 640 pairs x 120 schedules)
    //          + Part C  (`Cascade -> Trans` & `Trans -> Cascade` 5,720 schemes + Holdout)
    // ========================================================================

    // Build flat list of `(dt_idx, p_idx)` tasks for Part A:
    // Playfair (`0..512`) uses ALL `20` pairings; TwoSquare & FourSquare (`512..4608`) use `p_idx in 0..2` (`s=1`)!
    let mut part_a_tasks: Vec<(usize, usize)> = Vec::with_capacity(512 * 20 + 4096 * 2);
    for dt_i in 0..512usize {
        for p_i in 0..20usize {
            part_a_tasks.push((dt_i, p_i));
        }
    }
    for dt_i in 512..digraphs.len() {
        part_a_tasks.push((dt_i, 0));
        part_a_tasks.push((dt_i, 1));
    }

    let next_a = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_a;
            let p_mtx = &partials[tid];
            let tasks_ref = &part_a_tasks;
            let ct_pos_ref = &ct_pos;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut tr_pos_e = Vec::with_capacity(16);
                let mut tr_pos_a = Vec::with_capacity(16);
                let mut tr_pos_b = Vec::with_capacity(16);

                loop {
                    let t_start = next_ref.fetch_add(128, Ordering::Relaxed);
                    if t_start >= tasks_ref.len() { break; }
                    let t_end = (t_start + 128).min(tasks_ref.len());

                    for &(dt_i, p_i) in &tasks_ref[t_start..t_end] {
                        let dt = &digraphs[dt_i];
                        let pr = &pairings[p_i];

                        // ---- Order 1: `Trans -> Digraph` (`tr = Digraph^{-1}(CT)`) ----
                        let tr = decrypt_digraph_stream(ct, dt, pr);
                        tr_pos_e.clear();
                        tr_pos_a.clear();
                        tr_pos_b.clear();
                        for z in 0..N {
                            match tr[z] {
                                4 => tr_pos_e.push(z),
                                0 => tr_pos_a.push(z),
                                1 => tr_pos_b.push(z),
                                _ => {}
                            }
                        }
                        for &z21 in &tr_pos_e {
                            for &z22 in &tr_pos_a {
                                if z21 == z22 { continue; }
                                for &r_u32 in b_21_22.slice(z21, z22) {
                                    let r_id = r_u32 as usize;
                                    let rt = &routes[r_id];
                                    let mut ok = true;
                                    for ci in 2..24 {
                                        let (u, pv) = CRIBS24[ci];
                                        if tr[rt[u] as usize] != pv { ok = false; break; }
                                    }
                                    if ok {
                                        match dt.kind {
                                            0 => rep.a1_playfair_26_hits += 1,
                                            1 => rep.a2_twosquare_26_hits += 1,
                                            _ => rep.a3_foursquare_26_hits += 1,
                                        }
                                        let mut pt = [0u8; N];
                                        for u in 0..N { pt[u] = tr[rt[u] as usize]; }
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_a.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                            let fam = match dt.kind {
                                                0 => "PartA1_Playfair26_TransSub",
                                                1 => "PartA2_TwoSquare26_TransSub",
                                                _ => "PartA3_FourSquare26_TransSub",
                                            };
                                            rep.best_a = Some(HitWitness {
                                                family: fam,
                                                desc: format!("A/TransSub/{}/{}/rt={}", dt.desc, pr.desc, route_names[r_id]),
                                                key_spec: format!("digraph={};pair={};order=TransSub", dt.desc, pr.desc),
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

                        // `Trans -> Digraph` Holdout (`s == 1`, `p_i < 2`): select ONLY on `BC` (`63..74`), score `ENE`!
                        if p_i < 2 {
                            for &z63 in &tr_pos_b {
                                for &z64 in &tr_pos_e {
                                    if z63 == z64 { continue; }
                                    for &r_u32 in b_63_64.slice(z63, z64) {
                                        let rt = &routes[r_u32 as usize];
                                        let mut bc_ok = true;
                                        for j in 2..11 {
                                            if tr[rt[BC_START + j] as usize] != BC_PT[j] { bc_ok = false; break; }
                                        }
                                        if bc_ok {
                                            rep.a_holdout_bc_hits += 1;
                                            let mut ene_m = 0usize;
                                            for i in 0..13 {
                                                if tr[rt[ENE_START + i] as usize] == ENE_PT[i] { ene_m += 1; }
                                            }
                                            if ene_m > rep.a_holdout_best_ene {
                                                rep.a_holdout_best_ene = ene_m;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ---- Order 0 (`Digraph -> Trans`) for `p_i < 12` (`s <= 6`, has ENE complete anchor pair!) ----
                        if p_i < 12 {
                            let (_, _, pa, pb) = pr.ene_anchor.unwrap();
                            let c_pack = dt.enc[(pa as usize) * 26 + (pb as usize)];
                            let ca = (c_pack >> 8) as usize;
                            let cb = (c_pack & 0xFF) as usize;
                            let bkt = b_pair_ene[p_i].as_ref().unwrap();
                            for &za in &ct_pos_ref[ca] {
                                for &zb in &ct_pos_ref[cb] {
                                    if za == zb { continue; }
                                    'rt_chk: for &r_u32 in bkt.slice(za, zb) {
                                        let r_id = r_u32 as usize;
                                        let rt = &routes[r_id];
                                        for &(is_p, ua, ub, chk1, p1, chk2, p2) in &pr.crib_ops {
                                            if is_p {
                                                let pk = dt.dec[(ct[rt[ua] as usize] as usize) * 26 + (ct[rt[ub] as usize] as usize)];
                                                if chk1 && ((pk >> 8) as u8) != p1 { continue 'rt_chk; }
                                                if chk2 && ((pk & 0xFF) as u8) != p2 { continue 'rt_chk; }
                                            } else if dt.dec_1[ct[rt[ua] as usize] as usize] != p1 {
                                                continue 'rt_chk;
                                            }
                                        }
                                        match dt.kind {
                                            0 => rep.a1_playfair_26_hits += 1,
                                            1 => rep.a2_twosquare_26_hits += 1,
                                            _ => rep.a3_foursquare_26_hits += 1,
                                        }
                                        let pt = decrypt_digraph_sub_trans(ct, rt, dt, pr);
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_a.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                            let fam = match dt.kind {
                                                0 => "PartA1_Playfair26_SubTrans",
                                                1 => "PartA2_TwoSquare26_SubTrans",
                                                _ => "PartA3_FourSquare26_SubTrans",
                                            };
                                            rep.best_a = Some(HitWitness {
                                                family: fam,
                                                desc: format!("A/SubTrans/{}/{}/rt={}", dt.desc, pr.desc, route_names[r_id]),
                                                key_spec: format!("digraph={};pair={};order=SubTrans", dt.desc, pr.desc),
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

                        // `Digraph -> Trans` Holdout (`s == 1`, `p_i < 2`): select ONLY on `BC`, score `ENE`!
                        if p_i < 2 {
                            let (_, _, pa, pb) = pr.bc_anchor.unwrap();
                            let c_pack = dt.enc[(pa as usize) * 26 + (pb as usize)];
                            let ca = (c_pack >> 8) as usize;
                            let cb = (c_pack & 0xFF) as usize;
                            let bkt = b_pair_bc[p_i].as_ref().unwrap();
                            for &za in &ct_pos_ref[ca] {
                                for &zb in &ct_pos_ref[cb] {
                                    if za == zb { continue; }
                                    'bc_chk: for &r_u32 in bkt.slice(za, zb) {
                                        let rt = &routes[r_u32 as usize];
                                        for &(_, ua, ub, chk1, p1, chk2, p2) in &pr.bc_ops {
                                            let pk = dt.dec[(ct[rt[ua] as usize] as usize) * 26 + (ct[rt[ub] as usize] as usize)];
                                            if chk1 && ((pk >> 8) as u8) != p1 { continue 'bc_chk; }
                                            if chk2 && ((pk & 0xFF) as u8) != p2 { continue 'bc_chk; }
                                        }
                                        rep.a_holdout_bc_hits += 1;
                                        let mut ene_m = 0usize;
                                        for &(_, ua, ub, chk1, p1, chk2, p2) in &pr.ene_ops {
                                            let pk = dt.dec[(ct[rt[ua] as usize] as usize) * 26 + (ct[rt[ub] as usize] as usize)];
                                            if chk1 && ((pk >> 8) as u8) == p1 { ene_m += 1; }
                                            if chk2 && ((pk & 0xFF) as u8) == p2 { ene_m += 1; }
                                        }
                                        if ene_m > rep.a_holdout_best_ene {
                                            rep.a_holdout_best_ene = ene_m;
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

    // ========================================================================
    // PHASE 2: Part B2 `Trans -> CM-Bifid` (`320` grid pairs x `2` geoms `2x13, 13x2` x `120` scheds = `76,800` streams)
    //          + Part C (`5,720` Physical Right-Tableau Block Cascade schemes: BOTH `Trans -> Cascade` & `Cascade -> Trans` + Holdout)
    // ========================================================================

    // Build the 320 `(s1_idx, s2_idx)` pairs for `Trans -> CM-Bifid` (`64` `S1==S2` + `240` `S1!=S2` in `0..16`, deduplicated = `304` unique pairs!)
    let mut cm_trans_pairs: Vec<(usize, usize)> = Vec::with_capacity(304);
    for i in 0..64usize { cm_trans_pairs.push((i, i)); }
    for i in 0..16usize {
        for j in 0..16usize {
            if i != j { cm_trans_pairs.push((i, j)); }
        }
    }

    let next_b2t = AtomicUsize::new(0);
    let total_b2t = cm_trans_pairs.len() * 2; // x 2 geometries (`2x13`, `13x2`)
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_b2t;
            let p_mtx = &partials[tid];
            let pairs_ref = &cm_trans_pairs;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut tr_e = Vec::with_capacity(16);
                let mut tr_a = Vec::with_capacity(16);

                loop {
                    let idx = next_ref.fetch_add(4, Ordering::Relaxed);
                    if idx >= total_b2t { break; }
                    let end = (idx + 4).min(total_b2t);

                    for task_i in idx..end {
                        let (s1_i, s2_i) = pairs_ref[task_i / 2];
                        let is_2x13 = (task_i % 2) == 0;
                        let cols = if is_2x13 { 13usize } else { 2usize };
                        let g_nm = if is_2x13 { "2x13" } else { "13x2" };
                        let s1 = &strips[s1_i];
                        let s2 = &strips[s2_i];

                        for sch in bifid_scheds {
                            let tr = decrypt_cm_bifid_stream(ct, &s1.chars, &s2.pos_of, cols, sch);
                            tr_e.clear();
                            tr_a.clear();
                            for z in 0..N {
                                if tr[z] == 4 { tr_e.push(z); }
                                else if tr[z] == 0 { tr_a.push(z); }
                            }
                            for &z21 in &tr_e {
                                for &z22 in &tr_a {
                                    if z21 == z22 { continue; }
                                    for &r_u32 in b_21_22.slice(z21, z22) {
                                        let r_id = r_u32 as usize;
                                        let rt = &routes[r_id];
                                        let mut ok = true;
                                        for ci in 2..24 {
                                            let (u, pv) = CRIBS24[ci];
                                            if tr[rt[u] as usize] != pv { ok = false; break; }
                                        }
                                        if ok {
                                            rep.b2_cmbifid_fixed_pairs_hits += 1;
                                            let mut pt = [0u8; N];
                                            for u in 0..N { pt[u] = tr[rt[u] as usize]; }
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_b.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                                rep.best_b = Some(HitWitness {
                                                    family: "PartB2_CMBifid_TransSub",
                                                    desc: format!("B2/TransSub/{}/{}/{}/{}/rt={}", g_nm, s1.name, s2.name, sch.desc, route_names[r_id]),
                                                    key_spec: format!("geom={};s1={};s2={};sched={};order=TransSub", g_nm, s1.name, s2.name, sch.desc),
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
                    }
                }
            });
        }
    });

    // Part C (`260` Latin ops x `11` periods x `2` directions = `5,720` schemes, BOTH orders + Holdout!)
    let next_c = AtomicUsize::new(0);
    let total_c = latin_ops.len() * CASCADE_PERIODS.len() * 2;
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_c;
            let p_mtx = &partials[tid];
            let ct_pos_ref = &ct_pos;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut tr_e = Vec::with_capacity(16);
                let mut tr_a = Vec::with_capacity(16);
                let mut tr_b = Vec::with_capacity(16);

                loop {
                    let c_start = next_ref.fetch_add(32, Ordering::Relaxed);
                    if c_start >= total_c { break; }
                    let c_end = (c_start + 32).min(total_c);

                    for c_task in c_start..c_end {
                        let rev_dir = (c_task & 1) == 1;
                        let rem = c_task >> 1;
                        let per = CASCADE_PERIODS[rem % CASCADE_PERIODS.len()];
                        let op = &latin_ops[rem / CASCADE_PERIODS.len()];
                        let dir_nm = if rev_dir { "rev" } else { "fwd" };

                        // ---- Order 1: `Trans -> Cascade` ----
                        let tr = decrypt_cascade(ct, op, per, rev_dir);
                        tr_e.clear();
                        tr_a.clear();
                        tr_b.clear();
                        for z in 0..N {
                            match tr[z] {
                                4 => tr_e.push(z),
                                0 => tr_a.push(z),
                                1 => tr_b.push(z),
                                _ => {}
                            }
                        }
                        for &z21 in &tr_e {
                            for &z22 in &tr_a {
                                if z21 == z22 { continue; }
                                for &r_u32 in b_21_22.slice(z21, z22) {
                                    let r_id = r_u32 as usize;
                                    let rt = &routes[r_id];
                                    let mut ok = true;
                                    for ci in 2..24 {
                                        let (u, pv) = CRIBS24[ci];
                                        if tr[rt[u] as usize] != pv { ok = false; break; }
                                    }
                                    if ok {
                                        rep.c_tableau_cascade_hits += 1;
                                        let mut pt = [0u8; N];
                                        for u in 0..N { pt[u] = tr[rt[u] as usize]; }
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_c.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                            rep.best_c = Some(HitWitness {
                                                family: "PartC_TableauCascade_TransSub",
                                                desc: format!("C/TransSub/{}/B={}/{}/rt={}", op.desc, per, dir_nm, route_names[r_id]),
                                                key_spec: format!("op={};B={};dir={};order=TransSub", op.desc, per, dir_nm),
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
                        // `Trans -> Cascade` BC->ENE holdout
                        for &z63 in &tr_b {
                            for &z64 in &tr_e {
                                if z63 == z64 { continue; }
                                for &r_u32 in b_63_64.slice(z63, z64) {
                                    let rt = &routes[r_u32 as usize];
                                    let mut bc_ok = true;
                                    for j in 2..11 {
                                        if tr[rt[BC_START + j] as usize] != BC_PT[j] { bc_ok = false; break; }
                                    }
                                    if bc_ok {
                                        rep.c_holdout_bc_hits += 1;
                                        let mut ene_m = 0usize;
                                        for i in 0..13 {
                                            if tr[rt[ENE_START + i] as usize] == ENE_PT[i] { ene_m += 1; }
                                        }
                                        if ene_m > rep.c_holdout_best_ene {
                                            rep.c_holdout_best_ene = ene_m;
                                        }
                                    }
                                }
                            }
                        }

                        // ---- Order 0: `Cascade -> Trans` (via prime-index exact 26-pair anchor!) ----
                        if !rev_dir {
                            // Prime `23` (`PT[23] = 18 = 'S'`): `f_inv_y[U[22]][U[23]] == 18`, i.e. `U[23] = f_enc[U[22]][18]`!
                            for u22 in 0..26usize {
                                let u23 = op.f_enc[u22][18] as usize;
                                for &z22 in &ct_pos_ref[u22] {
                                    for &z23 in &ct_pos_ref[u23] {
                                        if z22 == z23 { continue; }
                                        'cas_f: for &r_u32 in b_22_23.slice(z22, z23) {
                                            let r_id = r_u32 as usize;
                                            let rt = &routes[r_id];
                                            // Check quick non-boundary crib `u=29` or `u=25` first!
                                            for &(u_c, pv) in &CRIBS24 {
                                                if u_c == 23 { continue; }
                                                if decrypt_cascade_at(u_c, ct, rt, op, per, false) != pv {
                                                    continue 'cas_f;
                                                }
                                            }
                                            rep.c_tableau_cascade_hits += 1;
                                            let mut u_mid = [0u8; N];
                                            for u in 0..N { u_mid[u] = ct[rt[u] as usize]; }
                                            let pt = decrypt_cascade(&u_mid, op, per, false);
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_c.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                                rep.best_c = Some(HitWitness {
                                                    family: "PartC_TableauCascade_SubTrans",
                                                    desc: format!("C/SubTrans/{}/B={}/fwd/rt={}", op.desc, per, route_names[r_id]),
                                                    key_spec: format!("op={};B={};dir=fwd;order=SubTrans", op.desc, per),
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
                            // `Cascade -> Trans` fwd BC->ENE holdout via prime `67` (`PT[67] = 8 = 'I'`)!
                            for u66 in 0..26usize {
                                let u67 = op.f_enc[u66][8] as usize;
                                for &z66 in &ct_pos_ref[u66] {
                                    for &z67 in &ct_pos_ref[u67] {
                                        if z66 == z67 { continue; }
                                        'cas_fbc: for &r_u32 in b_66_67.slice(z66, z67) {
                                            let rt = &routes[r_u32 as usize];
                                            for j in 0..11 {
                                                let u_c = BC_START + j;
                                                if u_c == 67 { continue; }
                                                if decrypt_cascade_at(u_c, ct, rt, op, per, false) != BC_PT[j] {
                                                    continue 'cas_fbc;
                                                }
                                            }
                                            rep.c_holdout_bc_hits += 1;
                                            let mut ene_m = 0usize;
                                            for i in 0..13 {
                                                if decrypt_cascade_at(ENE_START + i, ct, rt, op, per, false) == ENE_PT[i] {
                                                    ene_m += 1;
                                                }
                                            }
                                            if ene_m > rep.c_holdout_best_ene {
                                                rep.c_holdout_best_ene = ene_m;
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            // Prime `31`: `u = 30` (`PT[30] = 4 = 'E'`), `U[30] = f_enc[U[31]][4]`!
                            for u31 in 0..26usize {
                                let u30 = op.f_enc[u31][4] as usize;
                                for &z30 in &ct_pos_ref[u30] {
                                    for &z31 in &ct_pos_ref[u31] {
                                        if z30 == z31 { continue; }
                                        'cas_r: for &r_u32 in b_30_31.slice(z30, z31) {
                                            let r_id = r_u32 as usize;
                                            let rt = &routes[r_id];
                                            for &(u_c, pv) in &CRIBS24 {
                                                if u_c == 30 { continue; }
                                                if decrypt_cascade_at(u_c, ct, rt, op, per, true) != pv {
                                                    continue 'cas_r;
                                                }
                                            }
                                            rep.c_tableau_cascade_hits += 1;
                                            let mut u_mid = [0u8; N];
                                            for u in 0..N { u_mid[u] = ct[rt[u] as usize]; }
                                            let pt = decrypt_cascade(&u_mid, op, per, true);
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_c.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                                rep.best_c = Some(HitWitness {
                                                    family: "PartC_TableauCascade_SubTrans",
                                                    desc: format!("C/SubTrans/{}/B={}/rev/rt={}", op.desc, per, route_names[r_id]),
                                                    key_spec: format!("op={};B={};dir=rev;order=SubTrans", op.desc, per),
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
                            // `Cascade -> Trans` rev BC->ENE holdout via prime `71` (`u = 70`, `PT[70] = 11 = 'L'`)!
                            for u71 in 0..26usize {
                                let u70 = op.f_enc[u71][11] as usize;
                                for &z70 in &ct_pos_ref[u70] {
                                    for &z71 in &ct_pos_ref[u71] {
                                        if z70 == z71 { continue; }
                                        'cas_rbc: for &r_u32 in b_70_71.slice(z70, z71) {
                                            let rt = &routes[r_u32 as usize];
                                            for j in 0..11 {
                                                let u_c = BC_START + j;
                                                if u_c == 70 { continue; }
                                                if decrypt_cascade_at(u_c, ct, rt, op, per, true) != BC_PT[j] {
                                                    continue 'cas_rbc;
                                                }
                                            }
                                            rep.c_holdout_bc_hits += 1;
                                            let mut ene_m = 0usize;
                                            for i in 0..13 {
                                                if decrypt_cascade_at(ENE_START + i, ct, rt, op, per, true) == ENE_PT[i] {
                                                    ene_m += 1;
                                                }
                                            }
                                            if ene_m > rep.c_holdout_best_ene {
                                                rep.c_holdout_best_ene = ene_m;
                                            }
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

    // ========================================================================
    // PHASE 3: Route-Parallel Pass over ALL 105,982 Routes:
    //   - Part A1 `Playfair -> Trans` for wide seriation `s in {7, 8, 10, 12}` (`p_i in 12..20`, `512 x 8 = 4,096` checks)
    //   - Part B1 Arbitrary ALL 26! `2x13` Grids (`S1 == S2 in S_26`) x 120 schedules x Both Orders
    //   - Part B2 `CM-Bifid -> Trans` across ALL `64 x 64 = 4,096` `(S1, S2)` pairs (`2x13` & `13x2`) x 120 schedules
    //             gated by exact `(26!)^2` capacity-2 + row-2-coloring necessary theorem!
    // ========================================================================

    let n_routes = routes.len();
    let next_r = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_r;
            let p_mtx = &partials[tid];

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut col_eqs = [(0u8, 0u8); 24];
                let mut row_eqs = [(0u8, 0u8); 24];
                let mut ca_arr = [0u8; 24];
                let mut cb_arr = [0u8; 24];

                loop {
                    let r_start = next_ref.fetch_add(128, Ordering::Relaxed);
                    if r_start >= n_routes { break; }
                    let r_end = (r_start + 128).min(n_routes);

                    for r_id in r_start..r_end {
                        let rt = &routes[r_id];
                        let mut mid = [0u8; N];
                        for u in 0..N { mid[u] = ct[rt[u] as usize]; }

                        // 1. Part A1 wide seriation `s in {7, 8, 10, 12}` (`p_i in 12..20`) `Playfair -> Trans`
                        for p_i in 12..20usize {
                            let pr = &pairings[p_i];
                            let mut packed_ops = [0usize; 32];
                            let n_ops = pr.crib_ops.len();
                            for (oi, &(is_p, ua, ub, _, _, _, _)) in pr.crib_ops.iter().enumerate() {
                                if is_p {
                                    packed_ops[oi] = (mid[ua] as usize) * 26 + (mid[ub] as usize);
                                } else {
                                    packed_ops[oi] = mid[ua] as usize;
                                }
                            }
                            'pf_wide: for dt_i in 0..512usize {
                                let dt = &digraphs[dt_i];
                                for oi in 0..n_ops {
                                    let (is_p, _, _, chk1, p1, chk2, p2) = pr.crib_ops[oi];
                                    if is_p {
                                        let pk = dt.dec[packed_ops[oi]];
                                        if chk1 && ((pk >> 8) as u8) != p1 { continue 'pf_wide; }
                                        if chk2 && ((pk & 0xFF) as u8) != p2 { continue 'pf_wide; }
                                    } else if dt.dec_1[packed_ops[oi]] != p1 {
                                        continue 'pf_wide;
                                    }
                                }
                                rep.a1_playfair_26_hits += 1;
                                let pt = decrypt_digraph_sub_trans(ct, rt, dt, pr);
                                let ull = lm.score_unk73(&pt);
                                if rep.best_a.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                    rep.best_a = Some(HitWitness {
                                        family: "PartA1_Playfair26_SubTrans",
                                        desc: format!("A/SubTrans/{}/{}/rt={}", dt.desc, pr.desc, route_names[r_id]),
                                        key_spec: format!("digraph={};pair={};order=SubTrans", dt.desc, pr.desc),
                                        ene_hits: 13,
                                        bc_hits: 11,
                                        unk_ll: ull,
                                        pt,
                                    });
                                }
                            }
                        }

                        // 2. Part B1 (Arbitrary ALL 26! `2x13` Grids, Both Orders) & Part B2 (`CM-Bifid -> Trans` 4,096 pairs)
                        for sch in bifid_scheds {
                            // ---- Order 0: `Frac -> Trans` (`mid[k] = ct[rt[k]]`) ----
                            for ci in 0..24 {
                                let (u, pv) = CRIBS24[ci];
                                let ca = mid[sch.r_src[u]];
                                let cb = mid[sch.c_src[u]];
                                ca_arr[ci] = ca;
                                cb_arr[ci] = cb;
                                row_eqs[ci] = (pv, ca);
                                col_eqs[ci] = (pv, cb);
                            }

                            // B1 Order 0: Arbitrary 26! `2x13` grid (`S1 == S2`)
                            if let Some(g_vec) = solve_2xk_exact(13, &col_eqs, &row_eqs) {
                                rep.b1_bifid_2x13_26fact_hits += 1;
                                let mut s_grid = [0u8; 26];
                                let mut pos_g = [0u8; 26];
                                for idx in 0..26 {
                                    s_grid[idx] = g_vec[idx];
                                    pos_g[g_vec[idx] as usize] = idx as u8;
                                }
                                let pt = decrypt_cm_bifid_stream(&mid, &s_grid, &pos_g, 13, sch);
                                let ull = lm.score_unk73(&pt);
                                if rep.best_b.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                    let gs: String = s_grid.iter().map(|&v| (b'A' + v) as char).collect();
                                    rep.best_b = Some(HitWitness {
                                        family: "PartB1_Bifid2x13_26Fact_SubTrans",
                                        desc: format!("B1/SubTrans/2x13_26Fact/{}/rt={}", sch.desc, route_names[r_id]),
                                        key_spec: format!("grid2x13={};sched={};order=SubTrans", gs, sch.desc),
                                        ene_hits: 13,
                                        bc_hits: 11,
                                        unk_ll: ull,
                                        pt,
                                    });
                                }
                            }

                            // B2 Order 0 (`2x13` CM-Bifid across ALL 64 x 64 = 4,096 `(S1, S2)` pairs!)
                            if check_cm_any_26fact_pair(&ca_arr, &cb_arr, true) {
                                rep.b2_cmbifid_any_26fact_pair_survivors += 1;
                                // Match valid S2 (`0..64`) and S1 (`0..64`) using `E` & `T` filter!
                                for s1 in strips {
                                    let mut req_r2 = [0u8; 24];
                                    let mut req_c2 = [0u8; 24];
                                    for ci in 0..24 {
                                        let p1 = s1.pos_of[CRIBS24[ci].1 as usize];
                                        req_r2[ci] = p1 / 13;
                                        req_c2[ci] = p1 % 13;
                                    }
                                    's2_2x13: for s2 in strips {
                                        for ci in 0..24 {
                                            let p2a = s2.pos_of[ca_arr[ci] as usize];
                                            if (p2a / 13) != req_r2[ci] { continue 's2_2x13; }
                                            let p2b = s2.pos_of[cb_arr[ci] as usize];
                                            if (p2b % 13) != req_c2[ci] { continue 's2_2x13; }
                                        }
                                        rep.b2_cmbifid_fixed_pairs_hits += 1;
                                        let pt = decrypt_cm_bifid_stream(&mid, &s1.chars, &s2.pos_of, 13, sch);
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_b.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                            rep.best_b = Some(HitWitness {
                                                family: "PartB2_CMBifid_SubTrans",
                                                desc: format!("B2/SubTrans/2x13/{}/{}/{}/rt={}", s1.name, s2.name, sch.desc, route_names[r_id]),
                                                key_spec: format!("geom=2x13;s1={};s2={};sched={};order=SubTrans", s1.name, s2.name, sch.desc),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                unk_ll: ull,
                                                pt,
                                            });
                                        }
                                    }
                                }
                            }

                            // B2 Order 0 (`13x2` CM-Bifid across ALL 64 x 64 = 4,096 `(S1, S2)` pairs!)
                            if check_cm_any_26fact_pair(&ca_arr, &cb_arr, false) {
                                for s1 in strips {
                                    let mut req_r2 = [0u8; 24];
                                    let mut req_c2 = [0u8; 24];
                                    for ci in 0..24 {
                                        let p1 = s1.pos_of[CRIBS24[ci].1 as usize];
                                        req_r2[ci] = p1 / 2;
                                        req_c2[ci] = p1 % 2;
                                    }
                                    's2_13x2: for s2 in strips {
                                        for ci in 0..24 {
                                            let p2a = s2.pos_of[ca_arr[ci] as usize];
                                            if (p2a / 2) != req_r2[ci] { continue 's2_13x2; }
                                            let p2b = s2.pos_of[cb_arr[ci] as usize];
                                            if (p2b % 2) != req_c2[ci] { continue 's2_13x2; }
                                        }
                                        rep.b2_cmbifid_fixed_pairs_hits += 1;
                                        let pt = decrypt_cm_bifid_stream(&mid, &s1.chars, &s2.pos_of, 2, sch);
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_b.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                            rep.best_b = Some(HitWitness {
                                                family: "PartB2_CMBifid_SubTrans",
                                                desc: format!("B2/SubTrans/13x2/{}/{}/{}/rt={}", s1.name, s2.name, sch.desc, route_names[r_id]),
                                                key_spec: format!("geom=13x2;s1={};s2={};sched={};order=SubTrans", s1.name, s2.name, sch.desc),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                unk_ll: ull,
                                                pt,
                                            });
                                        }
                                    }
                                }
                            }

                            // ---- Order 1 (`Trans -> Frac`) for B1 Arbitrary ALL 26! `2x13` Grids ----
                            for ci in 0..24 {
                                let (u, pv) = CRIBS24[ci];
                                let z = rt[u] as usize;
                                row_eqs[ci] = (pv, ct[sch.r_src[z]]);
                                col_eqs[ci] = (pv, ct[sch.c_src[z]]);
                            }
                            if let Some(g_vec) = solve_2xk_exact(13, &col_eqs, &row_eqs) {
                                rep.b1_bifid_2x13_26fact_hits += 1;
                                let mut s_grid = [0u8; 26];
                                let mut pos_g = [0u8; 26];
                                for idx in 0..26 {
                                    s_grid[idx] = g_vec[idx];
                                    pos_g[g_vec[idx] as usize] = idx as u8;
                                }
                                let tr = decrypt_cm_bifid_stream(ct, &s_grid, &pos_g, 13, sch);
                                let mut pt = [0u8; N];
                                for u in 0..N { pt[u] = tr[rt[u] as usize]; }
                                let ull = lm.score_unk73(&pt);
                                if rep.best_b.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                    let gs: String = s_grid.iter().map(|&v| (b'A' + v) as char).collect();
                                    rep.best_b = Some(HitWitness {
                                        family: "PartB1_Bifid2x13_26Fact_TransSub",
                                        desc: format!("B1/TransSub/2x13_26Fact/{}/rt={}", sch.desc, route_names[r_id]),
                                        key_spec: format!("grid2x13={};sched={};order=TransSub", gs, sch.desc),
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
            });
        }
    });

    let mut out = JobSummary::new(job_id.to_string());
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        out.a1_playfair_26_hits += loc.a1_playfair_26_hits;
        out.a2_twosquare_26_hits += loc.a2_twosquare_26_hits;
        out.a3_foursquare_26_hits += loc.a3_foursquare_26_hits;
        out.a_holdout_bc_hits += loc.a_holdout_bc_hits;
        if loc.a_holdout_best_ene > out.a_holdout_best_ene {
            out.a_holdout_best_ene = loc.a_holdout_best_ene;
        }
        out.b1_bifid_2x13_26fact_hits += loc.b1_bifid_2x13_26fact_hits;
        out.b2_cmbifid_fixed_pairs_hits += loc.b2_cmbifid_fixed_pairs_hits;
        out.b2_cmbifid_any_26fact_pair_survivors += loc.b2_cmbifid_any_26fact_pair_survivors;
        out.c_tableau_cascade_hits += loc.c_tableau_cascade_hits;
        out.c_holdout_bc_hits += loc.c_holdout_bc_hits;
        if loc.c_holdout_best_ene > out.c_holdout_best_ene {
            out.c_holdout_best_ene = loc.c_holdout_best_ene;
        }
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

    // Build 5 geometries for 26-letter visual matrices
    let g_2x13 = GridGeom::new(2, 13, "2x13");
    let g_13x2 = GridGeom::new(13, 2, "13x2");
    let g_3x9 = GridGeom::new(3, 9, "3x9");
    let g_6x5 = GridGeom::new(6, 5, "6x5");
    let g_5x6 = GridGeom::new(5, 6, "5x6");

    let mut digraphs: Vec<DigraphTable> = Vec::with_capacity(4608);
    // A1: 512 Playfair tables (`64` strips x [`2x13, 13x2` (br0) + `3x9, 6x5, 5x6` (br0, br1)] = `64 * 8 = 512`)
    for st in &strips {
        digraphs.push(build_playfair_table(st, &g_2x13, 0));
        digraphs.push(build_playfair_table(st, &g_13x2, 0));
        for g in [&g_3x9, &g_6x5, &g_5x6] {
            digraphs.push(build_playfair_table(st, g, 0));
            digraphs.push(build_playfair_table(st, g, 1));
        }
    }
    assert_eq!(digraphs.len(), 512);

    // A2: 2,048 Two-Square tables (`16 x 16 = 256` core grid pairs x `4` geoms `2x13, 13x2, 6x5, 5x6` x `2` orientations `H, V`)
    for g in [&g_2x13, &g_13x2, &g_6x5, &g_5x6] {
        for orient in 0..2u8 {
            for i1 in 0..16usize {
                for i2 in 0..16usize {
                    digraphs.push(build_twosquare_table(&strips[i1], &strips[i2], g, orient));
                }
            }
        }
    }
    assert_eq!(digraphs.len(), 512 + 2048);

    // A3: 2,048 Four-Square tables (`2` outer bases `(STD, STD)` & `(KRY, KRY)` x `16 x 16 = 256` `(SUR, SLL)` = `512` x `4` geoms)
    for g in [&g_2x13, &g_13x2, &g_6x5, &g_5x6] {
        for &base_i in &[0usize, 1usize] {
            for i1 in 0..16usize {
                for i2 in 0..16usize {
                    digraphs.push(build_foursquare_table(&strips[base_i], &strips[i1], &strips[i2], &strips[base_i], g));
                }
            }
        }
    }
    assert_eq!(digraphs.len(), 4608);

    // Build 20 pairings (`SER_SPANS` x `[rem96, rem0]`)
    let mut pairings: Vec<Pairing97> = Vec::with_capacity(20);
    for &sp in &SER_SPANS {
        pairings.push(build_pairing97(sp, false));
        pairings.push(build_pairing97(sp, true));
    }
    assert_eq!(pairings.len(), 20);

    // Build 120 Bifid / CM-Bifid schedules (`24` periods x `5` modes)
    let mut bifid_scheds: Vec<BifidSchedule> = Vec::with_capacity(120);
    for &per in &BIFID_PERIODS {
        for mode in 0..5u8 {
            bifid_scheds.push(build_bifid_schedule(per, mode));
        }
    }
    assert_eq!(bifid_scheds.len(), 120);

    let kry_strip = AlphaStrip::new("KRY".to_string(), KRY_ALPHA);
    let latin_ops = build_latin_ops(&strips, &kry_strip.pos_of);

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&digraphs, &bifid_scheds, &latin_ops, &strips);
    println!(
        "  [Rust] Startup exactness oracles PASS ({}/{} checks incl. 4,608 bijections & 300 2x3-vs-720-perm trials in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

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

    // Precompute CSR route buckets ONCE across all 21 jobs!
    let t_bkt = Instant::now();
    let b_21_22 = RouteBuckets::build(&routes, 21, 22);
    let b_63_64 = RouteBuckets::build(&routes, 63, 64);
    let mut b_pair_ene: Vec<Option<RouteBuckets>> = Vec::with_capacity(12);
    for p_i in 0..12usize {
        let (ua, ub, _, _) = pairings[p_i].ene_anchor.expect("s <= 6 must have ENE complete anchor");
        b_pair_ene.push(Some(RouteBuckets::build(&routes, ua, ub)));
    }
    let mut b_pair_bc: Vec<Option<RouteBuckets>> = Vec::with_capacity(2);
    for p_i in 0..2usize {
        let (ua, ub, _, _) = pairings[p_i].bc_anchor.expect("s == 1 must have BC complete anchor");
        b_pair_bc.push(Some(RouteBuckets::build(&routes, ua, ub)));
    }
    let b_22_23 = RouteBuckets::build(&routes, 22, 23);
    let b_30_31 = RouteBuckets::build(&routes, 30, 31);
    let b_66_67 = RouteBuckets::build(&routes, 66, 67);
    let b_70_71 = RouteBuckets::build(&routes, 70, 71);
    println!("  [Rust] Built 20 CSR route-pair indexes over {} routes in {:.3}s", n_routes, t_bkt.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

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
            jid, ct, &routes, &route_names, &strips, &digraphs, &pairings,
            &b_21_22, &b_63_64, &b_pair_ene, &b_pair_bc,
            &b_22_23, &b_30_31, &b_66_67, &b_70_71,
            &bifid_scheds, &latin_ops, &lm, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!(
        "  [Rust] Solved {} jobs across 26-Letter Digraphs, 2x13 26! & CM-Bifid, and Extra-L Tableau Cascade x {} routes in {:.2}s",
        jobs.len(), n_routes, t_run.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_digraph_tables\": {},", digraphs.len()).unwrap();
    writeln!(out, "  \"n_bifid_schedules\": {},", bifid_scheds.len()).unwrap();
    writeln!(out, "  \"n_cascade_schemes\": {},", latin_ops.len() * CASCADE_PERIODS.len() * 2).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
