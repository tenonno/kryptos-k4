// H312: Exact Zero-Loss Verification of ACA Word-Boundary Interrupted Keys & Arbitrary Unknown `26!`
//       Mixed-Alphabet Quagmire III across the 105,982-Route Transposition Bank + Wide Columnar (`w=7..16`)
//       (Closing Both `Frontier A` and `Frontier B` of `H41` Simulated Annealing!):
//
//   - Part A: ACA Word-Boundary Interrupted Key ("Key resets to `K[0]` at every English word start")
//             x 105,982 Transposition Routes (Both Orders: `Sub -> Trans` & `Trans -> Sub`):
//       * A1: Arbitrary unknown key `K` (periodic wrap `p = 2..12` AND non-periodic unbounded phrase key `p = inf`)
//             across all canonical & run-on compound word-split schedules (`m <= 13` effective key slots)
//             x 16 Quagmire III / heterogeneous `{STD, KRYPTOS}` models + Strict Rule-#3 `ENE -> BC` Blind Holdout
//             + Exact Viterbi DP Optimal Word-Segmentation Plaintext Decoder!
//       * A2: 48 Primary Keywords x 64 Keyed Quagmire III Strips x ALL 648 `(E_split, pre_e=0..8, B_split, pre_b=0..8)`
//             word-boundary schedules x ALL 105,982 Routes, PLUS Primary-Source Phrase Prefixes (`len = 24`)
//             extracted from the 41 Primary Streams (`2,214,276` chars) x Core Classical/Wide-Columnar Routes!
//   - Part B: Arbitrary Unknown `26! = 4.03e26` Mixed-Alphabet Quagmire III (`Vig/Var` & `Beau` on `A in S_26`)
//             via Exact `Z_26 = Z_2 x Z_13` Cycle-RREF + `Aff(1, 26)` Gauge Fixing + Disjoint Bitmask Component Packing
//             + Exact `26x26` Hungarian Maximum-Weight Bipartite Matching Global-Max English Audit:
//       * B1: ALL `26!` alphabets x Periodic Key (`Sub -> Trans`: ALL 105,982 routes x `p = 2..5` + 4,096 core/wide-col routes `p = 6`;
//                                                `Trans -> Sub`: ALL 105,982 routes x `p = 2..4` + 4,096 core/wide-col routes `p = 5..6`)!
//       * B2: ALL `26!` alphabets x ACA Word-Boundary Interrupted Key (`EAST|NORTH|EAST`+`BERLIN|CLOCK` `m=6`
//             and `EAST|NORTHEAST`+`BERLIN|CLOCK` `m=9`, non-periodic `p = inf`) x ALL 105,982 Routes!

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const CRIB_POS: [usize; 24] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
];
const CRIB_PT: [u8; 24] = [
    4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19,
    1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10,
];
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

const ENG_UNI: [f64; 26] = [
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153,
    0.772, 4.025, 2.406, 6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056,
    2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
];

const TOP_BIGRAMS: &[(&str, f64)] = &[
    ("TH", 3.56), ("HE", 3.07), ("IN", 2.43), ("ER", 2.05), ("AN", 1.99),
    ("RE", 1.85), ("ON", 1.76), ("AT", 1.49), ("EN", 1.45), ("ND", 1.35),
    ("TI", 1.34), ("ES", 1.34), ("OR", 1.28), ("TE", 1.20), ("OF", 1.17),
    ("ED", 1.17), ("IS", 1.13), ("IT", 1.12), ("AL", 1.09), ("AR", 1.07),
    ("ST", 1.05), ("TO", 1.04), ("NT", 1.04), ("NG", 0.95), ("SE", 0.93),
    ("HA", 0.93), ("AS", 0.87), ("OU", 0.87), ("IO", 0.83), ("LE", 0.83),
    ("VE", 0.83), ("CO", 0.79), ("ME", 0.79), ("DE", 0.76), ("HI", 0.76),
    ("RI", 0.73), ("RO", 0.73), ("IC", 0.70), ("NE", 0.69), ("EA", 0.69),
    ("RA", 0.69), ("CE", 0.65), ("LI", 0.62), ("CH", 0.60), ("LL", 0.58),
    ("BE", 0.58), ("MA", 0.57), ("SI", 0.55), ("OM", 0.55), ("UR", 0.54),
    ("CA", 0.54), ("EL", 0.53), ("TA", 0.53), ("LA", 0.53), ("NS", 0.51),
    ("DI", 0.50), ("FO", 0.49), ("HO", 0.48), ("PE", 0.48), ("EC", 0.48),
    ("PR", 0.47), ("NO", 0.47), ("CT", 0.46), ("US", 0.45), ("AC", 0.45),
    ("OT", 0.44), ("IL", 0.43), ("TR", 0.43), ("LY", 0.43), ("NC", 0.42),
    ("ET", 0.41), ("UT", 0.41), ("SS", 0.41), ("SO", 0.40), ("RS", 0.40),
    ("UN", 0.40), ("LO", 0.39), ("WA", 0.39), ("GE", 0.39), ("IE", 0.39),
    ("WH", 0.38), ("EE", 0.38), ("WI", 0.37), ("EM", 0.37), ("AD", 0.37),
    ("OL", 0.37), ("RT", 0.36), ("PO", 0.36), ("WE", 0.36), ("NA", 0.35),
    ("UL", 0.35), ("NI", 0.34), ("TS", 0.34), ("MO", 0.34), ("OW", 0.33),
    ("PA", 0.32), ("IM", 0.32), ("MI", 0.32), ("AI", 0.32), ("SH", 0.32),
];

struct FrozenEnglishLm {
    uni_ln: [f64; 26],
    bi_cond_ln: [[f64; 26]; 26], // `ln P(b | a)`
    unk_mask: [bool; N],
}

impl FrozenEnglishLm {
    fn new() -> Self {
        let s_u: f64 = ENG_UNI.iter().sum();
        let mut p_u = [0.0f64; 26];
        let mut uni_ln = [0.0f64; 26];
        for i in 0..26 {
            p_u[i] = ENG_UNI[i] / s_u;
            uni_ln[i] = p_u[i].ln();
        }
        let mut joint = [[0.0f64; 26]; 26];
        let mut has = [[false; 26]; 26];
        let mut top_s = 0.0f64;
        for &(bg, pct) in TOP_BIGRAMS {
            let b = bg.as_bytes();
            let a = (b[0] - b'A') as usize;
            let c = (b[1] - b'A') as usize;
            joint[a][c] = pct / 100.0;
            has[a][c] = true;
            top_s += joint[a][c];
        }
        let rem = (1.0 - top_s).max(0.08);
        let mut back_s = 0.0f64;
        for a in 0..26 {
            for b in 0..26 {
                if !has[a][b] { back_s += p_u[a] * p_u[b] + 1e-5; }
            }
        }
        for a in 0..26 {
            for b in 0..26 {
                if !has[a][b] {
                    joint[a][b] = rem * (p_u[a] * p_u[b] + 1e-5) / back_s;
                }
            }
        }
        let mut bi_cond_ln = [[0.0f64; 26]; 26];
        for a in 0..26 {
            let rs: f64 = joint[a].iter().sum();
            for b in 0..26 {
                bi_cond_ln[a][b] = (joint[a][b] / rs).ln();
            }
        }
        let mut unk_mask = [true; N];
        for &cp in &CRIB_POS { unk_mask[cp] = false; }
        Self { uni_ln, bi_cond_ln, unk_mask }
    }

    fn score_unk73(&self, pt: &[u8; N]) -> (f64, f64) {
        let mut l1 = 0.0f64;
        let mut l2 = 0.0f64;
        for u in 0..N {
            if self.unk_mask[u] {
                l1 += self.uni_ln[pt[u] as usize];
                if u == 0 {
                    l2 += self.uni_ln[pt[0] as usize];
                } else {
                    l2 += self.bi_cond_ln[pt[u - 1] as usize][pt[u] as usize];
                }
            }
        }
        (l1, l2)
    }
}

fn pt_to_string(pt: &[u8; N]) -> String {
    pt.iter().map(|&x| (b'A' + x) as char).collect()
}

// ============================================================================
// Exact `D x D` (`D <= 26`) Hungarian Maximum-Weight Bipartite Matching
// ============================================================================

fn hungarian_max_weight(d: usize, weights: &[[f64; 26]; 26]) -> [usize; 26] {
    if d == 0 { return [0usize; 26]; }
    // Convert max-weight to min-cost (`cost[i][j] = max_w - weights[i][j] >= 0`), 1-indexed `1..=d`
    let mut max_w = f64::NEG_INFINITY;
    for i in 0..d {
        for j in 0..d {
            if weights[i][j] > max_w { max_w = weights[i][j]; }
        }
    }
    let mut cost = [[0.0f64; 27]; 27];
    for i in 0..d {
        for j in 0..d {
            cost[i + 1][j + 1] = (max_w - weights[i][j]).max(0.0);
        }
    }
    let mut u = [0.0f64; 27];
    let mut v = [0.0f64; 27];
    let mut p = [0usize; 27];
    let mut way = [0usize; 27];

    for i in 1..=d {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = [f64::INFINITY; 27];
        let mut used = [false; 27];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=d {
                if !used[j] {
                    let cur = cost[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=d {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 { break; }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 { break; }
        }
    }
    let mut ans = [0usize; 26];
    for j in 1..=d {
        if p[j] > 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    ans
}

// ============================================================================
// Engine B: Exact `S_{2*p_odd}` (`M = 6` Brute-Force Oracle & `M = 26` All-`26!` Production!)
//           Quagmire III Solver (`!is_beau`: `r(C) - r(P) = s_b`, `is_beau`: `r(C) + r(P) = s_b`)
// ============================================================================

#[inline(always)]
fn mod_inv_u8(a: u8, p: u8) -> u8 {
    let a = a % p;
    for x in 1..p {
        if ((a as u16 * x as u16) % (p as u16)) == 1 { return x; }
    }
    panic!("no modular inverse");
}

#[derive(Clone)]
struct S2pSolution {
    pinned_r: [u8; 26], // `255` if letter not in active `V`, else `0..M`
    shifts: [u8; 16],
}

fn solve_s2p_mrv_dfs(
    p_odd: usize,
    is_beau: bool,
    m_slots: usize,
    p_arr: &[u8],
    c_arr: &[u8],
    slot_arr: &[u8],
) -> Option<S2pSolution> {
    let m_sz = 2 * p_odd;
    let m_i32 = m_sz as i32;
    let p_u8 = p_odd as u8;
    let sigma: i32 = if is_beau { -1 } else { 1 };
    let k_len = p_arr.len();

    #[derive(Clone, Copy)]
    struct DfsState {
        r_val: [u8; 26],
        used_r: u32,
        s_val: [u8; 16],
    }

    let propagate = |st: &mut DfsState| -> bool {
        loop {
            let mut changed = false;
            for i in 0..k_len {
                let pv = p_arr[i] as usize;
                let cv = c_arr[i] as usize;
                let b = slot_arr[i] as usize;
                let rp = st.r_val[pv];
                let rc = st.r_val[cv];
                let sb = st.s_val[b];

                if is_beau && pv == cv && sb != 255 && (sb & 1) != 0 {
                    return false;
                }
                if rp != 255 && rc != 255 {
                    let req_s = (rc as i32 - sigma * (rp as i32)).rem_euclid(m_i32) as u8;
                    if sb == 255 {
                        st.s_val[b] = req_s;
                        changed = true;
                    } else if sb != req_s {
                        return false;
                    }
                } else if rp != 255 && sb != 255 {
                    let req_rc = (sigma * (rp as i32) + (sb as i32)).rem_euclid(m_i32) as u8;
                    if rc == 255 {
                        if ((st.used_r >> req_rc) & 1) != 0 { return false; }
                        st.r_val[cv] = req_rc;
                        st.used_r |= 1u32 << req_rc;
                        changed = true;
                    } else if rc != req_rc {
                        return false;
                    }
                } else if rc != 255 && sb != 255 {
                    let req_rp = (sigma * ((rc as i32) - (sb as i32))).rem_euclid(m_i32) as u8;
                    if rp == 255 {
                        if ((st.used_r >> req_rp) & 1) != 0 { return false; }
                        st.r_val[pv] = req_rp;
                        st.used_r |= 1u32 << req_rp;
                        changed = true;
                    } else if rp != req_rp {
                        return false;
                    }
                }
            }
            if !changed { break; }
        }
        true
    };

    let mut deg = [0usize; 26];
    for i in 0..k_len {
        deg[p_arr[i] as usize] += 1;
        deg[c_arr[i] as usize] += 1;
    }

    fn rec(
        mut st: DfsState,
        m_sz: usize,
        m_i32: i32,
        p_u8: u8,
        is_beau: bool,
        sigma: i32,
        m_slots: usize,
        p_arr: &[u8],
        c_arr: &[u8],
        slot_arr: &[u8],
        deg: &[usize; 26],
        prop: &dyn Fn(&mut DfsState) -> bool,
    ) -> Option<DfsState> {
        if !prop(&mut st) { return None; }

        // Check if all edges are satisfied (all endpoints & used slots assigned!)
        let mut all_done = true;
        for i in 0..p_arr.len() {
            if st.r_val[p_arr[i] as usize] == 255
                || st.r_val[c_arr[i] as usize] == 255
                || st.s_val[slot_arr[i] as usize] == 255
            {
                all_done = false;
                break;
            }
        }
        if all_done {
            for b in 0..m_slots {
                if st.s_val[b] == 255 { st.s_val[b] = 0; }
            }
            return Some(st);
        }

        // Check if odd-unit scaling gauge `u in Z_M^x` is still unused (`val % p_u8 == 0` for all assigned `r` & `s`)!
        let mut unit_gauge_avail = true;
        for v in 0..m_sz {
            if st.r_val[v] != 255 && (st.r_val[v] % p_u8) != 0 {
                unit_gauge_avail = false;
                break;
            }
        }
        if unit_gauge_avail {
            for b in 0..m_slots {
                if st.s_val[b] != 255 && (st.s_val[b] % p_u8) != 0 {
                    unit_gauge_avail = false;
                    break;
                }
            }
        }

        // Priority 1: Pick an unassigned `s[b]` touching at least one assigned vertex `r[pv]` or `r[cv]` (with highest slot incidence)!
        let mut best_b = None;
        let mut best_b_score = 0usize;
        let mut anchor_edge_for_b = [usize::MAX; 16];
        let mut slot_cnt = [0usize; 16];
        for i in 0..p_arr.len() {
            let b = slot_arr[i] as usize;
            if st.s_val[b] != 255 { continue; }
            slot_cnt[b] += 1;
            let pv = p_arr[i] as usize;
            let cv = c_arr[i] as usize;
            if st.r_val[pv] != 255 || st.r_val[cv] != 255 {
                anchor_edge_for_b[b] = i;
            }
        }
        for b in 0..m_slots {
            if anchor_edge_for_b[b] != usize::MAX && slot_cnt[b] > best_b_score {
                best_b_score = slot_cnt[b];
                best_b = Some((b, anchor_edge_for_b[b]));
            }
        }

        if let Some((b, ei)) = best_b {
            let pv = p_arr[ei] as usize;
            let cv = c_arr[ei] as usize;
            for sv in 0..(m_sz as u8) {
                if unit_gauge_avail && (sv % p_u8) > 1 { continue; }
                // Quick pre-check on anchor edge `ei`!
                if st.r_val[pv] != 255 {
                    let req_rc = (sigma * (st.r_val[pv] as i32) + (sv as i32)).rem_euclid(m_i32) as u8;
                    if cv != pv && st.r_val[cv] == 255 && ((st.used_r >> req_rc) & 1) != 0 { continue; }
                } else {
                    let req_rp = (sigma * ((st.r_val[cv] as i32) - (sv as i32))).rem_euclid(m_i32) as u8;
                    if pv != cv && st.r_val[pv] == 255 && ((st.used_r >> req_rp) & 1) != 0 { continue; }
                }
                let mut nxt = st;
                nxt.s_val[b] = sv;
                if let Some(sol) = rec(nxt, m_sz, m_i32, p_u8, is_beau, sigma, m_slots, p_arr, c_arr, slot_arr, deg, prop) {
                    return Some(sol);
                }
            }
            return None;
        }

        // Priority 2: Start a new connected component — pick highest-degree unassigned active vertex `v_root`!
        let mut best_v = None;
        let mut best_deg = 0usize;
        for v in 0..m_sz {
            if st.r_val[v] == 255 && deg[v] > best_deg {
                best_deg = deg[v];
                best_v = Some(v);
            }
        }
        let v_root = best_v.unwrap();
        // In `!is_beau`, if `st.used_r == 0` (very first vertex assigned!), translation gauge fixes `r[v_root] = 0`!
        if !is_beau && st.used_r == 0 {
            let mut nxt = st;
            nxt.r_val[v_root] = 0;
            nxt.used_r |= 1;
            return rec(nxt, m_sz, m_i32, p_u8, is_beau, sigma, m_slots, p_arr, c_arr, slot_arr, deg, prop);
        }

        for rv in 0..(m_sz as u8) {
            if ((st.used_r >> rv) & 1) != 0 { continue; }
            if unit_gauge_avail && (rv % p_u8) > 1 { continue; }
            let mut nxt = st;
            nxt.r_val[v_root] = rv;
            nxt.used_r |= 1u32 << rv;
            if let Some(sol) = rec(nxt, m_sz, m_i32, p_u8, is_beau, sigma, m_slots, p_arr, c_arr, slot_arr, deg, prop) {
                return Some(sol);
            }
        }
        None
    }

    let mut init = DfsState {
        r_val: [255u8; 26],
        used_r: 0,
        s_val: [255u8; 16],
    };
    if !is_beau {
        for i in 0..k_len {
            if p_arr[i] == c_arr[i] {
                let b = slot_arr[i] as usize;
                if init.s_val[b] != 255 && init.s_val[b] != 0 { return None; }
                init.s_val[b] = 0;
            }
        }
    }
    rec(init, m_sz, m_i32, p_u8, is_beau, sigma, m_slots, p_arr, c_arr, slot_arr, &deg, &propagate)
        .map(|sol| S2pSolution { pinned_r: sol.r_val, shifts: sol.s_val })
}

fn solve_s2p_q3(
    p_odd: usize,
    is_beau: bool,
    m_slots: usize,
    p_arr: &[u8],
    c_arr: &[u8],
    slot_arr: &[u8],
) -> Option<S2pSolution> {
    let m_sz = 2 * p_odd;
    let k_len = p_arr.len();
    debug_assert_eq!(c_arr.len(), k_len);
    debug_assert_eq!(slot_arr.len(), k_len);
    assert!(m_slots <= 16 && m_sz <= 26);

    // ---- Step 1: Ultra-Fast F0 Within-Slot Bijection & Fixed-Point Filter ----
    let mut slot_p2c = [[255u8; 26]; 16];
    let mut slot_c2p = [[255u8; 26]; 16];
    let mut slot_zero = [0u8; 16]; // for `!is_beau`: 1 = has P==C, 2 = has P!=C; for `is_beau`: bitmask/count of fixed points!
    let mut beau_fp_mask = [0u32; 16];

    for i in 0..k_len {
        let pv = p_arr[i] as usize;
        let cv = c_arr[i] as usize;
        let b = slot_arr[i] as usize;
        if !is_beau {
            let pr_c = slot_p2c[b][pv];
            if pr_c != 255 && (pr_c as usize) != cv { return None; }
            let pr_p = slot_c2p[b][cv];
            if pr_p != 255 && (pr_p as usize) != pv { return None; }
            slot_p2c[b][pv] = cv as u8;
            slot_c2p[b][cv] = pv as u8;
            if pv == cv {
                if slot_zero[b] == 2 { return None; }
                slot_zero[b] = 1;
            } else {
                if slot_zero[b] == 1 { return None; }
                slot_zero[b] = 2;
            }
        } else {
            // Involution `r(C) + r(P) == s_b`: both `(P -> C)` and `(C -> P)` must hold!
            for &(x, y) in &[(pv, cv), (cv, pv)] {
                let pr_y = slot_p2c[b][x];
                if pr_y != 255 && (pr_y as usize) != y { return None; }
                slot_p2c[b][x] = y as u8;
            }
            if pv == cv {
                beau_fp_mask[b] |= 1u32 << pv;
                if beau_fp_mask[b].count_ones() > 2 { return None; }
            }
        }
    }

    // ---- Step 2: Build Connected Components & Spanning-Tree Potentials ----
    // Edge `i`: `r(C_i) == sigma * r(P_i) + s_{b_i} (mod M)`, where `sigma = -1` if `is_beau` else `+1`.
    let sigma: i32 = if is_beau { -1 } else { 1 };
    let m_i32 = m_sz as i32;

    let mut active_mask = 0u32;
    let mut adj: [Vec<(usize, u8, bool)>; 26] = Default::default(); // `(nbr, slot, is_fwd_p_to_c)`
    for i in 0..k_len {
        let pv = p_arr[i] as usize;
        let cv = c_arr[i] as usize;
        let b = slot_arr[i];
        active_mask |= (1u32 << pv) | (1u32 << cv);
        adj[pv].push((cv, b, true));
        if cv != pv {
            adj[cv].push((pv, b, false));
        }
    }

    let mut comp_of = [255u8; 26];
    let mut eps_of = [1i32; 26]; // `+1` or `-1`
    let mut alpha_of = [[0i32; 16]; 26]; // `r(v) = eps[v] * t_c + sum_k alpha[v][k] * s_k (mod M)`
    let mut comp_verts: Vec<Vec<usize>> = Vec::new();

    for root in 0..m_sz {
        if ((active_mask >> root) & 1) == 0 || comp_of[root] != 255 {
            continue;
        }
        let cid = comp_verts.len();
        comp_of[root] = cid as u8;
        eps_of[root] = 1;
        let mut verts = vec![root];
        let mut q_idx = 0usize;
        while q_idx < verts.len() {
            let u = verts[q_idx];
            q_idx += 1;
            for &(w, b_u8, is_fwd) in &adj[u] {
                if comp_of[w] != 255 { continue; }
                comp_of[w] = cid as u8;
                let b = b_u8 as usize;
                // Both forward (`r(w) = sigma * r(u) + s_b`) and backward (`r(u) = sigma * r(w) + s_b => r(w) = sigma * (r(u) - s_b)`):
                eps_of[w] = sigma * eps_of[u];
                for k in 0..m_slots {
                    alpha_of[w][k] = (sigma * alpha_of[u][k]).rem_euclid(m_i32);
                }
                let add_b = if is_fwd { 1i32 } else { -sigma };
                alpha_of[w][b] = (alpha_of[w][b] + add_b).rem_euclid(m_i32);
                verts.push(w);
            }
        }
        comp_verts.push(verts);
    }
    let n_comps = comp_verts.len();

    // ---- Step 3: Extract Pure-`s` Cycle Equations (`coeff_root == 0`) & Odd-Cycle Root Equations (`coeff_root == +/- 2`) ----
    let mut pure_s_eqs: Vec<[i32; 16]> = Vec::new();
    // For `is_beau`, a component might have multiple odd cycles `(eps_C + eps_P == +/- 2)`:
    // If component `c` has odd cycles `2*t_c + L_1(s) == 0` and `2*t_c + L_2(s) == 0`, their difference `L_1(s) - L_2(s) == 0 (mod M)` IS a pure-`s` equation!
    // AND `2*t_c + L_1(s) == 0 (mod 2*p_odd)` ALSO forces `L_1(s) == 0 (mod 2)` (a pure-`s` GF(2) parity equation!!)!
    let mut first_odd_cycle_per_comp: Vec<Option<[i32; 16]>> = vec![None; n_comps];
    let mut gf2_extra_eqs: Vec<u32> = Vec::new();

    for i in 0..k_len {
        let pv = p_arr[i] as usize;
        let cv = c_arr[i] as usize;
        let b = slot_arr[i] as usize;
        let cid = comp_of[pv] as usize;
        debug_assert_eq!(cid, comp_of[cv] as usize);

        // Equation: `r(cv) - sigma * r(pv) - s_b == 0 (mod M)`
        let c_root = eps_of[cv] - sigma * eps_of[pv]; // `0`, `+2`, or `-2`!
        let mut row = [0i32; 16];
        for k in 0..m_slots {
            row[k] = (alpha_of[cv][k] - sigma * alpha_of[pv][k] - if k == b { 1 } else { 0 }).rem_euclid(m_i32);
        }

        if c_root == 0 {
            if row.iter().any(|&v| v != 0) {
                pure_s_eqs.push(row);
            }
        } else {
            // `c_root` is `+2` or `-2`; normalize to `+2 * t_c + norm_row(s) == 0 (mod M)`!
            let sign = if c_root == 2 { 1i32 } else { -1i32 };
            let mut norm_row = [0i32; 16];
            let mut parity_mask = 0u32;
            for k in 0..m_slots {
                norm_row[k] = (sign * row[k]).rem_euclid(m_i32);
                if (norm_row[k] & 1) == 1 {
                    parity_mask |= 1u32 << k;
                }
            }
            // Since `2 * t_c` is even, `norm_row(s)` MUST be even (`parity_mask` XOR == 0 in GF(2)!)
            gf2_extra_eqs.push(parity_mask);

            if let Some(ref base_odd) = first_odd_cycle_per_comp[cid] {
                let mut diff = [0i32; 16];
                for k in 0..m_slots {
                    diff[k] = (norm_row[k] - base_odd[k]).rem_euclid(m_i32);
                }
                if diff.iter().any(|&v| v != 0) {
                    pure_s_eqs.push(diff);
                }
            } else {
                first_odd_cycle_per_comp[cid] = Some(norm_row);
            }
        }
    }
    // Also in `!is_beau`, any slot with `slot_zero[b] == 1` has `s_b == 0 (mod M)`!
    if !is_beau {
        for b in 0..m_slots {
            if slot_zero[b] == 1 {
                let mut r0 = [0i32; 16];
                r0[b] = 1;
                pure_s_eqs.push(r0);
            }
        }
    }

    // ---- Step 4: Homogeneous GF(2) Basis & GF(p_odd) RREF on `s[0..m_slots]` ----
    let mut gf2_basis = [0u32; 16];
    let insert_gf2 = |mut r_msk: u32, basis: &mut [u32; 16]| {
        while r_msk != 0 {
            let col = r_msk.trailing_zeros() as usize;
            if basis[col] != 0 {
                r_msk ^= basis[col];
            } else {
                basis[col] = r_msk;
                break;
            }
        }
    };
    for eq in &pure_s_eqs {
        let mut msk = 0u32;
        for k in 0..m_slots {
            if (eq[k] & 1) != 0 { msk |= 1u32 << k; }
        }
        insert_gf2(msk, &mut gf2_basis);
    }
    for &msk in &gf2_extra_eqs {
        insert_gf2(msk, &mut gf2_basis);
    }
    let mut gf2_free_cols = Vec::new();
    for col in 0..m_slots {
        if gf2_basis[col] == 0 { gf2_free_cols.push(col); }
    }
    // Enumerate all `2^(gf2_free_cols.len())` valid parity vectors `s_mod2`!
    let n_gf2_sols = 1usize << gf2_free_cols.len();
    let mut valid_s_mod2: Vec<[u8; 16]> = Vec::with_capacity(n_gf2_sols);
    for code in 0..n_gf2_sols {
        let mut bits = 0u32;
        for (fi, &fc) in gf2_free_cols.iter().enumerate() {
            if ((code >> fi) & 1) == 1 { bits |= 1u32 << fc; }
        }
        for col in (0..m_slots).rev() {
            if gf2_basis[col] != 0 {
                let rest = gf2_basis[col] & !(1u32 << col);
                if ((rest & bits).count_ones() & 1) == 1 {
                    bits |= 1u32 << col;
                }
            }
        }
        let mut arr2 = [0u8; 16];
        for k in 0..m_slots { arr2[k] = ((bits >> k) & 1) as u8; }
        valid_s_mod2.push(arr2);
    }

    // GF(p_odd) RREF on `pure_s_eqs`
    let p_u8 = p_odd as u8;
    let mut mat_p: Vec<[u8; 16]> = pure_s_eqs
        .iter()
        .map(|eq| {
            let mut r = [0u8; 16];
            for k in 0..m_slots { r[k] = eq[k].rem_euclid(p_odd as i32) as u8; }
            r
        })
        .collect();
    let n_rows = mat_p.len();
    let mut piv_row_for_col = [255usize; 16];
    let mut r_piv = 0usize;
    for col in 0..m_slots {
        let mut found = None;
        for r in r_piv..n_rows {
            if mat_p[r][col] != 0 { found = Some(r); break; }
        }
        if let Some(fr) = found {
            mat_p.swap(r_piv, fr);
            let inv = mod_inv_u8(mat_p[r_piv][col], p_u8);
            for c2 in 0..m_slots {
                mat_p[r_piv][c2] = ((mat_p[r_piv][c2] as u16 * inv as u16) % (p_u8 as u16)) as u8;
            }
            for r in 0..n_rows {
                if r != r_piv && mat_p[r][col] != 0 {
                    let fac = mat_p[r][col];
                    for c2 in 0..m_slots {
                        let sub = ((fac as u16 * mat_p[r_piv][c2] as u16) % (p_u8 as u16)) as u8;
                        mat_p[r][c2] = (mat_p[r][c2] + p_u8 - sub) % p_u8;
                    }
                }
            }
            piv_row_for_col[col] = r_piv;
            r_piv += 1;
        }
    }

    let mut free_p_cols = Vec::new();
    for col in 0..m_slots {
        if piv_row_for_col[col] == 255 { free_p_cols.push(col); }
    }
    let nul_p = free_p_cols.len();

    // When `nul_p >= 3` or `gf2_free_cols.len() > 5` (high-nullity forest/tree, e.g. `m = 9`),
    // delegate immediately to exact MRV Edge-Propagation DFS (`O(1)` microseconds instead of `13^(nul_p-1)` bulk enumeration)!
    if nul_p >= 3 || gf2_free_cols.len() > 5 {
        return solve_s2p_mrv_dfs(p_odd, is_beau, m_slots, p_arr, c_arr, slot_arr);
    }

    // Generate projective `s_mod_p` candidates (`0` vector + first non-zero free coordinate gauge-fixed to `1`!)
    let mut valid_s_mod_p: Vec<[u8; 16]> = Vec::new();
    valid_s_mod_p.push([0u8; 16]); // zero mod p_odd
    for lead_fi in 0..nul_p {
        let rem_dims = nul_p - 1 - lead_fi;
        let tot = p_odd.pow(rem_dims as u32);
        for mut code in 0..tot {
            let mut sp = [0u8; 16];
            sp[free_p_cols[lead_fi]] = 1; // gauge-fixed via odd unit `u in Z_{2*p_odd}^x`!
            for idx in (lead_fi + 1)..nul_p {
                sp[free_p_cols[idx]] = (code % p_odd) as u8;
                code /= p_odd;
            }
            for col in 0..m_slots {
                let pr = piv_row_for_col[col];
                if pr != 255 {
                    let mut sum = 0u16;
                    for &fc in &free_p_cols {
                        sum += (mat_p[pr][fc] as u16) * (sp[fc] as u16);
                    }
                    let rem = (sum % (p_odd as u16)) as u8;
                    sp[col] = if rem == 0 { 0 } else { p_u8 - rem };
                }
            }
            valid_s_mod_p.push(sp);
        }
    }

    // Order components by descending vertex count for instant disjoint-bitmask packing!
    let mut comp_order: Vec<usize> = (0..n_comps).collect();
    comp_order.sort_by_key(|&c| std::cmp::Reverse(comp_verts[c].len()));

    // ---- Step 5: Combine CRT `(s_mod_p, s_mod_2)` -> `s in Z_M^m` & Pack Disjoint Component Footprints! ----
    // CRT formula in `Z_{2*p_odd}` (since `p_odd` is odd, `p_odd == 1 (mod 2)`):
    // `x == a (mod p_odd)` and `x == b (mod 2)` => `x = a` if `(a & 1) == b` else `a + p_odd`!
    for sp in &valid_s_mod_p {
        's2_lp: for s2 in &valid_s_mod2 {
            let mut s = [0u8; 16];
            for k in 0..m_slots {
                let a = sp[k];
                let b = s2[k];
                let val = if (a & 1) == b { a } else { a + p_u8 };
                if !is_beau && slot_zero[k] == 2 && val == 0 {
                    continue 's2_lp; // non-zero slot cannot have `s_k == 0`!
                }
                s[k] = val;
            }

            // Build valid `(root_t, footprint_mask)` list for each component in `comp_order`!
            let mut comp_footprints: Vec<Vec<(u8, u32)>> = Vec::with_capacity(n_comps);
            for (ord_idx, &cid) in comp_order.iter().enumerate() {
                let verts = &comp_verts[cid];
                // In `!is_beau`, translation gauge fixes `t = 0` for the very first component `ord_idx == 0`!
                let (t_lo, t_hi) = if !is_beau && ord_idx == 0 { (0usize, 0usize) } else { (0usize, m_sz - 1) };

                // Precompute `delta[v] = sum_k alpha[v][k] * s[k] (mod M)` for `v` in `verts`
                let mut deltas = [0i32; 26];
                for &v in verts {
                    let mut acc = 0i32;
                    for k in 0..m_slots {
                        acc += alpha_of[v][k] * (s[k] as i32);
                    }
                    deltas[v] = acc.rem_euclid(m_i32);
                }
                let odd_rhs: Option<i32> = first_odd_cycle_per_comp[cid].as_ref().map(|nr| {
                    let mut acc = 0i32;
                    for k in 0..m_slots { acc += nr[k] * (s[k] as i32); }
                    acc.rem_euclid(m_i32)
                });

                let mut fps = Vec::new();
                't_lp: for t in t_lo..=t_hi {
                    if let Some(orhs) = odd_rhs {
                        if ((2 * (t as i32) + orhs).rem_euclid(m_i32)) != 0 {
                            continue 't_lp;
                        }
                    }
                    let mut fmask = 0u32;
                    for &v in verts {
                        let rv = (eps_of[v] * (t as i32) + deltas[v]).rem_euclid(m_i32) as u32;
                        let bit = 1u32 << rv;
                        if (fmask & bit) != 0 {
                            continue 't_lp; // intra-component collision!
                        }
                        fmask |= bit;
                    }
                    fps.push((t as u8, fmask));
                }
                if fps.is_empty() {
                    continue 's2_lp;
                }
                comp_footprints.push(fps);
            }

            // Disjoint bitmask packing DFS across `comp_footprints[0..n_comps]`!
            fn pack_dfs(
                idx: usize,
                used: u32,
                fps_all: &[Vec<(u8, u32)>],
                chosen_t: &mut [u8],
            ) -> bool {
                if idx == fps_all.len() { return true; }
                for &(t_val, fmask) in &fps_all[idx] {
                    if (used & fmask) == 0 {
                        chosen_t[idx] = t_val;
                        if pack_dfs(idx + 1, used | fmask, fps_all, chosen_t) {
                            return true;
                        }
                    }
                }
                false
            }

            let mut chosen_t = vec![0u8; n_comps];
            if pack_dfs(0, 0u32, &comp_footprints, &mut chosen_t) {
                let mut pinned_r = [255u8; 26];
                for (ord_idx, &cid) in comp_order.iter().enumerate() {
                    let t_c = chosen_t[ord_idx] as i32;
                    for &v in &comp_verts[cid] {
                        let mut acc = eps_of[v] * t_c;
                        for k in 0..m_slots {
                            acc += alpha_of[v][k] * (s[k] as i32);
                        }
                        pinned_r[v] = acc.rem_euclid(m_i32) as u8;
                    }
                }
                // Self-verify all `k_len` equations & injectivity!
                let mut seen = 0u32;
                for v in 0..m_sz {
                    if pinned_r[v] != 255 {
                        let bit = 1u32 << pinned_r[v];
                        debug_assert_eq!(seen & bit, 0);
                        seen |= bit;
                    }
                }
                for i in 0..k_len {
                    let rp = pinned_r[p_arr[i] as usize] as i32;
                    let rc = pinned_r[c_arr[i] as usize] as i32;
                    let sb = s[slot_arr[i] as usize] as i32;
                    debug_assert_eq!((rc - sigma * rp - sb).rem_euclid(m_i32), 0);
                }
                return Some(S2pSolution { pinned_r, shifts: s });
            }
        }
    }
    None
}

/// Complete a partial `S2pSolution` (`M = 26`) into a concrete 26-letter permutation `r_full: [u8; 26]`
/// via exact `D x D` Hungarian maximum-weight bipartite matching maximizing unknown-73 English unigram likelihood,
/// and return `(pt97, alpha26_str, key_shifts_vec, l1_unk73, l2_unk73)`!
fn complete_s26_witness_hungarian(
    sol: &S2pSolution,
    is_beau: bool,
    m_slots: usize,
    ct97: &[u8; N],
    rt: &[u8; N],
    inv_rt: &[u8; N],
    sub_then_trans: bool,
    slot_for_pos: &[u8; N], // `slot_for_pos[u]` if `sub_then_trans`, else `slot_for_pos[z]` at `z = inv_rt[u]`
    lm: &FrozenEnglishLm,
) -> ([u8; N], String, Vec<u8>, f64, f64) {
    let sigma: i32 = if is_beau { -1 } else { 1 };
    let mut used_ranks = [false; 26];
    let mut unpinned_letters = Vec::new();
    for ch in 0..26usize {
        if sol.pinned_r[ch] != 255 {
            used_ranks[sol.pinned_r[ch] as usize] = true;
        } else {
            unpinned_letters.push(ch);
        }
    }
    let mut free_ranks = Vec::new();
    for rk in 0..26usize {
        if !used_ranks[rk] { free_ranks.push(rk); }
    }
    let d = unpinned_letters.len();
    assert_eq!(d, free_ranks.len());

    // Count how many unknown plaintext positions `u` with PINNED `c_ch` demand each `free_ranks[j]`!
    let mut rank_demand = [0usize; 26];
    for u in 0..N {
        if !lm.unk_mask[u] { continue; }
        let (c_ch, sl) = if sub_then_trans {
            (ct97[rt[u] as usize] as usize, slot_for_pos[u] as usize)
        } else {
            let z = inv_rt[u] as usize;
            (ct97[z] as usize, slot_for_pos[z] as usize)
        };
        if sol.pinned_r[c_ch] != 255 {
            let rc = sol.pinned_r[c_ch] as i32;
            let sb = sol.shifts[sl] as i32;
            let rp = (sigma * (rc - sb)).rem_euclid(26) as usize;
            rank_demand[rp] += 1;
        }
    }

    let mut weights = [[0.0f64; 26]; 26];
    for (i, &let_ch) in unpinned_letters.iter().enumerate() {
        for (j, &rk) in free_ranks.iter().enumerate() {
            weights[i][j] = (rank_demand[rk] as f64) * lm.uni_ln[let_ch];
        }
    }
    let match_j = hungarian_max_weight(d, &weights);

    let mut r_full = sol.pinned_r;
    for i in 0..d {
        r_full[unpinned_letters[i]] = free_ranks[match_j[i]] as u8;
    }

    // Build inverse strip `alpha[rank] = letter`
    let mut alpha = [0u8; 26];
    for ch in 0..26usize {
        alpha[r_full[ch] as usize] = ch as u8;
    }

    // Decrypt full 97-char plaintext!
    let mut pt97 = [0u8; N];
    for u in 0..N {
        let (c_ch, sl) = if sub_then_trans {
            (ct97[rt[u] as usize] as usize, slot_for_pos[u] as usize)
        } else {
            let z = inv_rt[u] as usize;
            (ct97[z] as usize, slot_for_pos[z] as usize)
        };
        let rc = r_full[c_ch] as i32;
        let sb = sol.shifts[sl] as i32;
        let rp = (sigma * (rc - sb)).rem_euclid(26) as usize;
        pt97[u] = alpha[rp];
    }
    for k in 0..24 {
        assert_eq!(pt97[CRIB_POS[k]], CRIB_PT[k], "S26 decrypted crib mismatch at k={}!", k);
    }
    let (l1, l2) = lm.score_unk73(&pt97);
    let alpha_str: String = alpha.iter().map(|&x| (b'A' + x) as char).collect();
    let shifts_vec = sol.shifts[0..m_slots].to_vec();
    (pt97, alpha_str, shifts_vec, l1, l2)
}

// ============================================================================
// Engine A: ACA Word-Boundary Interrupted Key Schedules & Viterbi Word-Segmentation Decoder
// ============================================================================

#[derive(Clone)]
struct CribSlotPartition {
    label: String,
    m_slots: usize,
    slot24: [u8; 24],
    eq_pairs: Vec<(u8, u8)>, // `(idx, first_idx_of_same_slot)` (`24 - m_slots` equations!)
    ene_resets: [bool; 13],  // `ene_resets[i] == true` if a word break occurs right before `21 + i` (`i >= 1`, or `i == 0` if `pre_e == 0`)
    bc_resets: [bool; 11],
    period_wrap: usize,      // `26` for unbounded `p = inf`, else `2..=12`
}

fn raw_word_offsets_24(e_mode: usize, pre_e: usize, b_mode: usize, pre_b: usize) -> ([usize; 24], [bool; 13], [bool; 11]) {
    // `e_mode`: 0 = `EASTNORTHEAST`, 1 = `EAST|NORTHEAST` (4), 2 = `EASTNORTH|EAST` (9), 3 = `EAST|NORTH|EAST` (4, 9)
    // `b_mode`: 0 = `BERLINCLOCK`, 1 = `BERLIN|CLOCK` (6)
    let mut e_res = [false; 13];
    if pre_e == 0 { e_res[0] = true; }
    if e_mode == 1 || e_mode == 3 { e_res[4] = true; }
    if e_mode == 2 || e_mode == 3 { e_res[9] = true; }

    let mut b_res = [false; 11];
    if pre_b == 0 { b_res[0] = true; }
    if b_mode == 1 { b_res[6] = true; }

    let mut raw = [0usize; 24];
    let mut cur = pre_e;
    for i in 0..13 {
        if i > 0 && e_res[i] { cur = 0; }
        else if i > 0 { cur += 1; }
        raw[i] = cur;
    }
    let mut curb = pre_b;
    for j in 0..11 {
        if j > 0 && b_res[j] { curb = 0; }
        else if j > 0 { curb += 1; }
        raw[13 + j] = curb;
    }
    (raw, e_res, b_res)
}

fn build_dedup_crib_partitions() -> Vec<CribSlotPartition> {
    let e_names = ["ENE1", "E_NE", "EN_E", "E_N_E"];
    let b_names = ["BC1", "B_C"];
    let periods = [26usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]; // `26` = unbounded `p = inf`!

    let mut seen: HashSet<[u8; 24]> = HashSet::new();
    let mut out: Vec<CribSlotPartition> = Vec::new();

    // 1. All 8 canonical word-start patterns (`pre_e = 0, pre_b = 0`) across `p = inf, 2..12`
    // 2. Run-on prefix attachments (`pre_e in 0..=6, pre_b in 0..=6`) on split patterns where `m_slots <= 12` (`>= 12` equations = 56.4 bits!)
    for &p in &periods {
        for em in 0..4usize {
            for bm in 0..2usize {
                let max_pre = if em == 0 && bm == 0 { 0usize } else { 6usize };
                for pe in 0..=max_pre {
                    for pb in 0..=max_pre {
                        let (raw, e_res, b_res) = raw_word_offsets_24(em, pe, bm, pb);
                        // Canonicalize slot indices by first appearance AND check effective slot count!
                        let mut actual_max_slot = 0usize;
                        let mut actual_slot = [0u8; 24];
                        let mut remap = [255u8; 32];
                        let mut canon = [0u8; 24];
                        let mut m_cnt = 0usize;
                        for k in 0..24 {
                            let s_val = if p == 26 { raw[k] } else { raw[k] % p };
                            if s_val + 1 > actual_max_slot { actual_max_slot = s_val + 1; }
                            actual_slot[k] = s_val as u8;
                            if remap[s_val] == 255 {
                                remap[s_val] = m_cnt as u8;
                                m_cnt += 1;
                            }
                            canon[k] = remap[s_val];
                        }
                        let is_canon_start = pe == 0 && pb == 0;
                        if !is_canon_start && m_cnt > 12 {
                            continue; // Require `24 - m >= 12` equations (`56.4 bits`) on multi-offset run-on search!
                        }
                        if m_cnt > 13 || actual_max_slot > 22 {
                            continue;
                        }
                        if seen.insert(canon) {
                            let mut first_of = [255u8; 24];
                            let mut eq_pairs = Vec::new();
                            for k in 0..24 {
                                let c = canon[k] as usize;
                                if first_of[c] == 255 {
                                    first_of[c] = k as u8;
                                } else {
                                    eq_pairs.push((k as u8, first_of[c]));
                                }
                            }
                            let p_tag = if p == 26 { "inf".to_string() } else { format!("p{}", p) };
                            out.push(CribSlotPartition {
                                label: format!("{}+{}_pe{}_pb{}_{}", e_names[em], b_names[bm], pe, pb, p_tag),
                                m_slots: actual_max_slot,
                                slot24: actual_slot,
                                eq_pairs,
                                ene_resets: e_res,
                                bc_resets: b_res,
                                period_wrap: p,
                            });
                        }
                    }
                }
            }
        }
    }
    out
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

#[derive(Clone)]
struct TableModel {
    desc: String,
    enc: [[u8; 26]; 26],      // `enc[p][k_shift] = c`
    dec_p: [[u8; 26]; 26],    // `dec_p[c][k_shift] = p`
    req_k: [[u8; 26]; 26],    // `req_k[p][c] = unique k_shift in 0..26`!
}

const Q3_CORE8_INDICES: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 10]; // incl. `STD_WELTZEITUHR`!

fn build_all_strip_models(strips: &[AlphaStrip]) -> (Vec<TableModel>, Vec<TableModel>) {
    // 1. `core_16`: 8 core strips x `{Vig, Beau}` (16 Quagmire III models)
    let mut core_16 = Vec::with_capacity(16);
    for &si in &Q3_CORE8_INDICES {
        let st = &strips[si];
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            let mut req_k = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = st.chars[(sp * (st.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            core_16.push(TableModel { desc: format!("Q3_{}_{}", st.name, s_nm), enc, dec_p, req_k });
        }
    }

    // 2. `all_128`: ALL 64 strips x `{Vig, Beau}` for Part A2!
    let mut all_128 = Vec::with_capacity(128);
    for st in strips {
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            let mut req_k = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = st.chars[(sp * (st.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            all_128.push(TableModel { desc: format!("Q3_{}_{}", st.name, s_nm), enc, dec_p, req_k });
        }
    }
    (core_16, all_128)
}

/// Exact Viterbi DP Word-Segmentation Decoder for Word-Boundary Interrupted Key (`Sub -> Trans`)!
/// Given `(ct97, rt, mdl, part, known_key_slots[0..m_slots])`:
///   1. Any unpinned key slot in `0..m_slots` is initialized to maximize English unigram score.
///   2. Viterbi DP over `u = 0..97`, state `ki in 0..m_slots`:
///      - Inside `21..34` and `63..74`, `ki` is locked to `part.slot24`!
///      - Outside cribs (`1..21, 34..63, 74..97`), at each step `u` from `ki_prev`, `ki` can EITHER:
///        * Reset to `0` (start a new word! Mild word-break prior `-1.15`, i.e., ~1 break per 5 letters), OR
///        * Advance to `next_ki` (`ki_prev + 1` if `< m_slots`, or `(ki_prev + 1) % part.period_wrap` if periodic).
///   Returns `(pt97, full_key_vec, reset_positions, l1_unk73, l2_unk73)`.
fn viterbi_decode_interrupted_pt(
    ct97: &[u8; N],
    rt: &[u8; N],
    mdl: &TableModel,
    part: &CribSlotPartition,
    pinned_key: &[u8; 26], // `255` if unpinned
    lm: &FrozenEnglishLm,
) -> ([u8; N], Vec<u8>, Vec<usize>, f64, f64) {
    let m = part.m_slots.max(2);
    let mut key = [0u8; 26];
    for s in 0..m {
        if pinned_key[s] != 255 {
            key[s] = pinned_key[s];
        } else {
            // Pick shift maximizing average English unigram across unknown ciphertext positions
            let mut best_k = 0u8;
            let mut best_sc = f64::NEG_INFINITY;
            for kv in 0..26u8 {
                let mut sc = 0.0f64;
                for u in 0..N {
                    if lm.unk_mask[u] {
                        let p_ch = mdl.dec_p[ct97[rt[u] as usize] as usize][kv as usize];
                        sc += lm.uni_ln[p_ch as usize];
                    }
                }
                if sc > best_sc { best_sc = sc; best_k = kv; }
            }
            key[s] = best_k;
        }
    }

    let mut forced_slot = [255u8; N];
    for i in 0..13 { forced_slot[21 + i] = part.slot24[i]; }
    for j in 0..11 { forced_slot[63 + j] = part.slot24[13 + j]; }

    let mut dp = [[f64::NEG_INFINITY; 26]; N];
    let mut back_prev = [[0u8; 26]; N];
    let mut dec_at = [[0u8; 26]; N];
    for u in 0..N {
        let c_ch = ct97[rt[u] as usize] as usize;
        for s in 0..m {
            dec_at[u][s] = mdl.dec_p[c_ch][key[s] as usize];
        }
    }

    // `u = 0` starts at `ki = 0` (start of message!)
    dp[0][0] = lm.uni_ln[dec_at[0][0] as usize];
    const WORD_RESET_PRIOR: f64 = -0.35;

    for u in 1..N {
        let fs = forced_slot[u];
        for prev_s in 0..m {
            let prev_sc = dp[u - 1][prev_s];
            if prev_sc == f64::NEG_INFINITY { continue; }
            let p_prev = dec_at[u - 1][prev_s] as usize;

            // Physical transitions only: `0` (word reset!) or `(prev_s + 1) % m` (continue word!)
            let mut cands = [(0usize, WORD_RESET_PRIOR); 2];
            let mut n_cands = 0usize;
            if fs == 255 || fs == 0 {
                cands[n_cands] = (0usize, if fs == 255 { WORD_RESET_PRIOR } else { 0.0 });
                n_cands += 1;
            }
            let adv = (prev_s + 1) % m;
            if adv != 0 && (fs == 255 || (fs as usize) == adv) {
                cands[n_cands] = (adv, 0.0);
                n_cands += 1;
            }

            for &(ns, pen) in &cands[0..n_cands] {
                let p_cur = dec_at[u][ns] as usize;
                let step_ll = if lm.unk_mask[u] {
                    lm.bi_cond_ln[p_prev][p_cur] + pen
                } else {
                    0.0
                };
                let cand_sc = prev_sc + step_ll;
                if cand_sc > dp[u][ns] {
                    dp[u][ns] = cand_sc;
                    back_prev[u][ns] = prev_s as u8;
                }
            }
        }
    }

    let mut best_end_s = 0usize;
    let mut best_end_sc = f64::NEG_INFINITY;
    for s in 0..m {
        if dp[N - 1][s] > best_end_sc {
            best_end_sc = dp[N - 1][s];
            best_end_s = s;
        }
    }

    let mut slots_chosen = [0usize; N];
    let mut cur_s = best_end_s;
    for u in (0..N).rev() {
        slots_chosen[u] = cur_s;
        if u > 0 { cur_s = back_prev[u][cur_s] as usize; }
    }

    let mut pt97 = [0u8; N];
    let mut resets = Vec::new();
    for u in 0..N {
        pt97[u] = dec_at[u][slots_chosen[u]];
        if u > 0 && slots_chosen[u] == 0 {
            resets.push(u);
        }
    }
    for k in 0..24 {
        assert_eq!(pt97[CRIB_POS[k]], CRIB_PT[k], "Viterbi interrupted crib mismatch at k={}!", k);
    }
    let _ = (part.ene_resets[0], part.bc_resets[0]);
    let (l1, l2) = lm.score_unk73(&pt97);
    (pt97, key[0..m].to_vec(), resets, l1, l2)
}

// ============================================================================
// Prebuilt Part A2 Known-Keyword / Primary-Source Expected-24-Crib Hash Table!
// ============================================================================
// In `Sub -> Trans` (and `Trans -> Sub` when key resets on untransposed word breaks!),
// ANY known `(strip_model, keyword/phrase, 648_word_schedule)` deterministically produces an
// EXACT 24-letter intermediate ciphertext vector `exp_c24: [u8; 24]`!
// Storing all unique `exp_c24` vectors in an O(1) 4-gram `(c0, c1, c2, c3)` hash/bucket index
// lets us test ALL 105,982 transposition routes against MILLIONS of `(strip, keyword, schedule)`
// tuples in a SINGLE pass of 4 array lookups per route (~2 milliseconds per job!!)!

struct PrebuiltA2Index {
    n_tuples_indexed: usize,
    // `26^4 = 456,976` buckets: `head[h]` -> index into `entries` (`u32::MAX` if empty)
    head: Vec<u32>,
    entries: Vec<A2Entry>,
}

struct A2Entry {
    next: u32,
    exp_c24: [u8; 24],
    model_idx: u16, // index into `all_128`
    key_shifts: [u8; 24], // exact `k_shift` used at `0..24`, plus full key for Viterbi
    key_full: Vec<u8>,
    e_mode: u8,
    pre_e: u8,
    b_mode: u8,
    pre_b: u8,
    desc: String,
}

impl PrebuiltA2Index {
    fn build(
        strips: &[AlphaStrip],
        all_128: &[TableModel],
        primary_phrases: &[(String, Vec<u8>)], // `(name, 22-char phrase bytes)`
    ) -> Self {
        let mut head = vec![u32::MAX; 26 * 26 * 26 * 26];
        let mut entries: Vec<A2Entry> = Vec::new();
        let mut seen_c24: HashSet<[u8; 24]> = HashSet::new();
        let mut n_tuples = 0usize;

        // Precompute all `4 x 9 x 2 x 9 = 648` raw word-offset schedules!
        let mut scheds_648 = Vec::with_capacity(648);
        for em in 0..4usize {
            for pe in 0..=8usize {
                for bm in 0..2usize {
                    for pb in 0..=8usize {
                        let (raw, _, _) = raw_word_offsets_24(em, pe, bm, pb);
                        scheds_648.push((em as u8, pe as u8, bm as u8, pb as u8, raw));
                    }
                }
            }
        }

        // 1. ALL 128 `(64 strips x {Vig, Beau})` x 48 Primary Keywords x ALL 648 schedules = `3,981,312` tuples!
        for (st_i, st) in strips.iter().enumerate() {
            for s_off in 0..2usize {
                let midx = st_i * 2 + s_off;
                let mdl = &all_128[midx];
                for &kw in PRIMARY_KEYWORDS_48 {
                    let kb = kw.as_bytes();
                    let klen = kb.len();
                    let mut kw_shifts = Vec::with_capacity(klen);
                    for &ch in kb {
                        kw_shifts.push(st.pos_of[(ch - b'A') as usize]);
                    }
                    for &(em, pe, bm, pb, ref raw) in &scheds_648 {
                        n_tuples += 1;
                        let mut exp_c24 = [0u8; 24];
                        let mut k24 = [0u8; 24];
                        for i in 0..24 {
                            let ks = kw_shifts[raw[i] % klen];
                            k24[i] = ks;
                            exp_c24[i] = mdl.enc[CRIB_PT[i] as usize][ks as usize];
                        }
                        if seen_c24.insert(exp_c24) {
                            let h = (((exp_c24[0] as usize) * 26 + (exp_c24[1] as usize)) * 26 + (exp_c24[2] as usize)) * 26 + (exp_c24[3] as usize);
                            let idx = entries.len() as u32;
                            entries.push(A2Entry {
                                next: head[h],
                                exp_c24,
                                model_idx: midx as u16,
                                key_shifts: k24,
                                key_full: kw_shifts.clone(),
                                e_mode: em,
                                pre_e: pe,
                                b_mode: bm,
                                pre_b: pb,
                                desc: format!("{}/{}/e{}p{}_b{}p{}", mdl.desc, kw, em, pe, bm, pb),
                            });
                            head[h] = idx;
                        }
                    }
                }
            }
        }

        // 2. Primary-Source Opening / Distinct Phrase Keys (`primary_phrases`) x 4 core `{STD, KRYPTOS} x {Vig, Beau}` models
        //    x 8 canonical word-start schedules (`pe=0, pb=0`, non-periodic phrase reset)!
        let canon_8: Vec<(u8, u8, [usize; 24])> = (0..4u8)
            .flat_map(|em| (0..2u8).map(move |bm| {
                let (raw, _, _) = raw_word_offsets_24(em as usize, 0, bm as usize, 0);
                (em, bm, raw)
            }))
            .collect();

        for &(st_i, midx) in &[(0usize, 0usize), (0, 1), (1, 2), (1, 3)] {
            let st = &strips[st_i];
            let mdl = &all_128[midx];
            for (p_nm, p_bytes) in primary_phrases {
                if p_bytes.len() < 14 { continue; }
                let mut ph_shifts: Vec<u8> = p_bytes.iter().map(|&b| st.pos_of[b as usize]).collect();
                ph_shifts.truncate(22);
                let plen = ph_shifts.len();
                for &(em, bm, ref raw) in &canon_8 {
                    n_tuples += 1;
                    let mut exp_c24 = [0u8; 24];
                    let mut k24 = [0u8; 24];
                    for i in 0..24 {
                        let ks = ph_shifts[raw[i] % plen];
                        k24[i] = ks;
                        exp_c24[i] = mdl.enc[CRIB_PT[i] as usize][ks as usize];
                    }
                    if seen_c24.insert(exp_c24) {
                        let h = (((exp_c24[0] as usize) * 26 + (exp_c24[1] as usize)) * 26 + (exp_c24[2] as usize)) * 26 + (exp_c24[3] as usize);
                        let idx = entries.len() as u32;
                        entries.push(A2Entry {
                            next: head[h],
                            exp_c24,
                            model_idx: midx as u16,
                            key_shifts: k24,
                            key_full: ph_shifts.clone(),
                            e_mode: em,
                            pre_e: 0,
                            b_mode: bm,
                            pre_b: 0,
                            desc: format!("{}/phrase:{}/e{}_b{}", mdl.desc, p_nm, em, bm),
                        });
                        head[h] = idx;
                    }
                }
            }
        }

        Self { n_tuples_indexed: n_tuples, head, entries }
    }
}

// ============================================================================
// Startup Exactness Oracles (`S_6` All `720 x 6^m` Brute Force + `N=18` Interrupted Brute Force!)
// ============================================================================

fn run_startup_oracles(
    parts_a1: &[CribSlotPartition],
    core_16: &[TableModel],
    routes: &[(String, [u8; N], [u8; N])],
    lm: &FrozenEnglishLm,
) -> usize {
    let mut checks = 0usize;
    let mut lcg = 0x1357_9BDF_2468_ACE0u64;

    // 1. Exhaustive `S_6` (`M = 6`, `p_odd = 3`, ALL `6! = 720` permutations x ALL `6^m` shift vectors)
    //    comparing naive brute force against `solve_s2p_q3(3, is_beau, ...)` across 60 trials!
    //    Generate all `6! = 720` permutations of `0..6`:
    let mut perms6: Vec<[u8; 6]> = Vec::with_capacity(720);
    fn gen_p6(cur: &mut [u8; 6], used: u8, depth: usize, out: &mut Vec<[u8; 6]>) {
        if depth == 6 { out.push(*cur); return; }
        for v in 0..6u8 {
            if ((used >> v) & 1) == 0 {
                cur[depth] = v;
                gen_p6(cur, used | (1 << v), depth + 1, out);
            }
        }
    }
    gen_p6(&mut [0u8; 6], 0, 0, &mut perms6);
    assert_eq!(perms6.len(), 720);

    for trial in 0..80usize {
        let is_beau = (trial & 1) == 1;
        let m_slots = 2 + (trial % 4); // `2, 3, 4, or 5` slots (incl. `m = 5` high-nullity forest!)
        let k_len = if m_slots == 5 { 7usize } else { 9usize };
        let mut p_arr = [0u8; 9];
        let mut c_arr = [0u8; 9];
        let mut slot_arr = [0u8; 9];

        for i in 0..k_len {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            p_arr[i] = ((lcg >> 16) % 6) as u8;
            slot_arr[i] = (i % m_slots) as u8;
        }
        if trial < 40 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r_true = perms6[(lcg as usize) % 720];
            let mut inv_r = [0u8; 6];
            for x in 0..6 { inv_r[r_true[x] as usize] = x as u8; }
            let mut s_true = [0u8; 6];
            for b in 0..m_slots {
                if trial % 6 == 0 {
                    s_true[b] = if (b & 1) == 0 { 0 } else { 3 };
                } else {
                    lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                    s_true[b] = ((lcg >> 16) % 6) as u8;
                }
            }
            for i in 0..k_len {
                let rp = r_true[p_arr[i] as usize] as i32;
                let sb = s_true[slot_arr[i] as usize] as i32;
                let rc = if is_beau { (-rp + sb).rem_euclid(6) } else { (rp + sb).rem_euclid(6) };
                c_arr[i] = inv_r[rc as usize];
            }
        } else {
            for i in 0..k_len {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                c_arr[i] = ((lcg >> 16) % 6) as u8;
            }
        }

        let mut bf_sat = false;
        'perm_lp: for r in &perms6 {
            let mut s_seen = [255u8; 6];
            for i in 0..k_len {
                let b = slot_arr[i] as usize;
                let rp = r[p_arr[i] as usize] as i32;
                let rc = r[c_arr[i] as usize] as i32;
                let req_s = if is_beau { (rc + rp).rem_euclid(6) as u8 } else { (rc - rp).rem_euclid(6) as u8 };
                if s_seen[b] != 255 && s_seen[b] != req_s {
                    continue 'perm_lp;
                }
                s_seen[b] = req_s;
            }
            bf_sat = true;
            break;
        }

        let fast_sat = solve_s2p_q3(3, is_beau, m_slots, &p_arr[0..k_len], &c_arr[0..k_len], &slot_arr[0..k_len]).is_some();
        let mrv_sat = solve_s2p_mrv_dfs(3, is_beau, m_slots, &p_arr[0..k_len], &c_arr[0..k_len], &slot_arr[0..k_len]).is_some();
        assert_eq!(bf_sat, fast_sat, "S_6 RREF mismatch on trial={} is_beau={} m_slots={}!", trial, is_beau, m_slots);
        assert_eq!(bf_sat, mrv_sat, "S_6 MRV-DFS mismatch on trial={} is_beau={} m_slots={}!", trial, is_beau, m_slots);
        if trial < 40 { assert!(fast_sat && mrv_sat); }
        checks += 1;
    }

    // 2. Miniature `N = 18` Word-Boundary Interrupted Key Brute-Force Oracle (`26^3 = 17,576` keys x 10 trials)!
    let crib6_pos = [3usize, 4, 5, 11, 12, 13];
    let crib6_pt = [4u8, 0, 18, 1, 4, 17];
    let slot6 = [0u8, 1, 0, 0, 1, 2]; // word resets at pos 3, 5, 11 -> eqs: `(0,2)`, `(0,3)`, `(1,4)`!
    let eq6 = [(2usize, 0usize), (3, 0), (4, 1)];
    for trial in 0..10usize {
        let mdl = &core_16[trial % core_16.len()];
        let mut ct18 = [0u8; 18];
        if (trial & 1) == 0 {
            let ks = [(trial as u8 * 7) % 26, (trial as u8 * 11 + 3) % 26, (trial as u8 * 5 + 9) % 26];
            for k in 0..6 {
                ct18[crib6_pos[k]] = mdl.enc[crib6_pt[k] as usize][ks[slot6[k] as usize] as usize];
            }
        } else {
            for c in &mut ct18 {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                *c = ((lcg >> 16) % 26) as u8;
            }
        }
        let mut bf = false;
        'k_lp: for k0 in 0..26u8 {
            for k1 in 0..26u8 {
                for k2 in 0..26u8 {
                    let ks = [k0, k1, k2];
                    let mut ok = true;
                    for j in 0..6 {
                        if mdl.enc[crib6_pt[j] as usize][ks[slot6[j] as usize] as usize] != ct18[crib6_pos[j]] {
                            ok = false;
                            break;
                        }
                    }
                    if ok { bf = true; break 'k_lp; }
                }
            }
        }
        let mut req6 = [0u8; 6];
        for j in 0..6 { req6[j] = mdl.req_k[crib6_pt[j] as usize][ct18[crib6_pos[j]] as usize]; }
        let fast = eq6.iter().all(|&(a, b)| req6[a] == req6[b]);
        assert_eq!(bf, fast, "N=18 interrupted key brute-force mismatch on trial={}!", trial);
        checks += 1;
    }

    // 3. Production 97-char Random `26!` Alphabet + Transposition + Hungarian Completion Checks (20 trials: Vig/Beau x Sub->Trans/Trans->Sub)!
    for trial in 0..20usize {
        let is_beau = (trial & 1) == 1;
        let sub_then_trans = (trial & 2) == 0;
        let p = 3 + (trial % 3); // `p = 3, 4, 5`
        let (_, ref rt, ref inv_rt) = routes[(trial * 997) % routes.len()];

        // Generate random 26-letter permutation `alpha` (`r_true[alpha[i]] = i`)
        let mut alpha = [0u8; 26];
        for x in 0..26 { alpha[x] = x as u8; }
        for x in (1..26).rev() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let y = (lcg as usize) % (x + 1);
            alpha.swap(x, y);
        }
        let mut r_true = [0u8; 26];
        for i in 0..26 { r_true[alpha[i] as usize] = i as u8; }

        let mut pt97 = [0u8; N];
        for u in 0..N {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            pt97[u] = ((lcg >> 16) % 26) as u8;
        }
        for k in 0..24 { pt97[CRIB_POS[k]] = CRIB_PT[k]; }

        let mut s_true = [0u8; 8];
        for b in 0..p {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            s_true[b] = ((lcg >> 16) % 26) as u8;
        }

        let mut ct97 = [0u8; N];
        let mut slot_pos = [0u8; N];
        for pos in 0..N { slot_pos[pos] = (pos % p) as u8; }
        if sub_then_trans {
            let mut mid = [0u8; N];
            for u in 0..N {
                let rp = r_true[pt97[u] as usize] as i32;
                let sb = s_true[u % p] as i32;
                let rc = if is_beau { (-rp + sb).rem_euclid(26) } else { (rp + sb).rem_euclid(26) };
                mid[u] = alpha[rc as usize];
            }
            for z in 0..N { ct97[z] = mid[inv_rt[z] as usize]; } // `mid[u] == ct97[rt[u]]`!
        } else {
            // `Trans -> Sub`: `mid[z] = pt97[inv_rt[z]]` -> `pt97[u]` sits at `z = inv_rt[u]`?
            // Let's check convention (`apply_route_py` in repo: `out[i] = text[perm[i]]`, so `rt` maps `out_idx -> in_idx` or `in_idx -> out_idx`!):
            // Note: in `Sub -> Trans`, `ct[rt[u]] = mid[u]`, i.e., `mid_to_ct(mid)` puts `mid[u]` at `ct[rt[u]]` (`ct[z] = mid[inv_rt[z]]`)!
            // In `Trans -> Sub`, applying the EXACT SAME transposition `mid_t[rt[u]] = pt97[u]` (`mid_t[z] = pt97[inv_rt[z]]`),
            // and then encrypting `ct97[z] = Enc(mid_t[z], key[z % p])` puts `pt97[u]` at `ct97[rt[u]]` with key slot `rt[u] % p`!
            // Wait: what if `Trans` is `mid_t[z] = pt97[rt[z]]` (`pt97[u]` sits at `z = inv_rt[u]` with key slot `inv_rt[u] % p`)?
            // Because our 105,982-route bank contains EVERY route AND ITS EXACT INVERSE (`rt` AND `inv_rt`), testing `z = inv_rt[u]` across all 105,982 routes covers BOTH!
            for z in 0..N {
                let p_ch = pt97[rt[z] as usize]; // `pt97[u]` is at `z = inv_rt[u]`!
                let rp = r_true[p_ch as usize] as i32;
                let sb = s_true[z % p] as i32;
                let rc = if is_beau { (-rp + sb).rem_euclid(26) } else { (rp + sb).rem_euclid(26) };
                ct97[z] = alpha[rc as usize];
            }
        }

        let mut c24 = [0u8; 24];
        let mut sl24 = [0u8; 24];
        for k in 0..24 {
            let u = CRIB_POS[k];
            if sub_then_trans {
                c24[k] = ct97[rt[u] as usize];
                sl24[k] = (u % p) as u8;
            } else {
                let z = inv_rt[u] as usize;
                c24[k] = ct97[z];
                sl24[k] = (z % p) as u8;
            }
        }
        let sol = solve_s2p_q3(13, is_beau, p, &CRIB_PT, &c24, &sl24)
            .expect("97-char planted S_26 cipher missed!");
        let (dec_pt, _, _, _, _) = complete_s26_witness_hungarian(
            &sol, is_beau, p, &ct97, rt, inv_rt, sub_then_trans, &slot_pos, lm,
        );
        for k in 0..24 { assert_eq!(dec_pt[CRIB_POS[k]], CRIB_PT[k]); }
        checks += 1;
    }

    let _ = parts_a1.len();
    checks
}

// ============================================================================
// Job Summary & Parallel Multi-Core Solver (Part A + Part B)
// ============================================================================

#[derive(Clone)]
struct WitnessRecord {
    part: &'static str,
    desc: String,
    route: String,
    order: &'static str,
    alphabet: String,
    key_shifts: Vec<u8>,
    resets: Vec<usize>,
    unk73_uni_ll: f64,
    unk73_bi_ll: f64,
    pt97: String,
}

impl WitnessRecord {
    fn to_json(&self) -> String {
        let ks_s = self.key_shifts.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let rs_s = self.resets.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"route\":\"{}\",\"order\":\"{}\",\"alphabet\":\"{}\",\"key_shifts\":[{}],\"resets\":[{}],\"unk73_uni_ll\":{:.4},\"unk73_bi_ll\":{:.4},\"pt97\":\"{}\"}}",
            self.part, self.desc, self.route, self.order, self.alphabet, ks_s, rs_s, self.unk73_uni_ll, self.unk73_bi_ll, self.pt97
        )
    }
}

#[derive(Clone)]
struct JobSummary {
    id: String,
    a1_word_interrupted_arb_hits: u64,
    a1_holdout_ene_to_bc_hits: usize,
    a2_word_interrupted_kw_phrase_hits: u64,
    b1_s26_periodic_p2to4_hits: u64,
    b1_s26_periodic_p5to6_hits: u64,
    b2_s26_word_interrupted_hits: u64,
    best_a_witness: Option<WitnessRecord>,
    best_b_witness: Option<WitnessRecord>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a1_word_interrupted_arb_hits: 0,
            a1_holdout_ene_to_bc_hits: 0,
            a2_word_interrupted_kw_phrase_hits: 0,
            b1_s26_periodic_p2to4_hits: 0,
            b1_s26_periodic_p5to6_hits: 0,
            b2_s26_word_interrupted_hits: 0,
            best_a_witness: None,
            best_b_witness: None,
        }
    }

    fn to_json(&self) -> String {
        let wa = self.best_a_witness.as_ref().map_or("null".to_string(), |w| w.to_json());
        let wb = self.best_b_witness.as_ref().map_or("null".to_string(), |w| w.to_json());
        format!(
            "{{\"id\":\"{}\",\"a1_word_interrupted_arb_hits\":{},\"a1_holdout_ene_to_bc_hits\":{},\"a2_word_interrupted_kw_phrase_hits\":{},\"b1_s26_periodic_p2to4_hits\":{},\"b1_s26_periodic_p5to6_hits\":{},\"b2_s26_word_interrupted_hits\":{},\"best_a_witness\":{},\"best_b_witness\":{}}}",
            self.id,
            self.a1_word_interrupted_arb_hits,
            self.a1_holdout_ene_to_bc_hits,
            self.a2_word_interrupted_kw_phrase_hits,
            self.b1_s26_periodic_p2to4_hits,
            self.b1_s26_periodic_p5to6_hits,
            self.b2_s26_word_interrupted_hits,
            wa,
            wb,
        )
    }
}

fn solve_single_job(
    job_id: &str,
    ct97: &[u8; N],
    routes: &[(String, [u8; N], [u8; N])], // `(name, rt, inv_rt)`: in `Sub -> Trans`, `mid[u] = ct[rt[u]]`; since bank is closed under inverse, `rt` covers both `Sub->Trans` and `Trans->Sub` for `u`-indexed resets, while `inv_rt[u] % p` covers `Trans->Sub` for `z`-indexed periodic schedules!
    core_route_indices: &[usize], // 4,096 core classical/wide-columnar `w=7..16` routes for `p=5..6` `Trans->Sub` & `p=6` `Sub->Trans`
    parts_a1: &[CribSlotPartition],
    strips: &[AlphaStrip],
    core_16: &[TableModel],
    all_128: &[TableModel],
    a2_index: &PrebuiltA2Index,
    lm: &FrozenEnglishLm,
    n_threads: usize,
) -> JobSummary {
    // Precompute `slot_pos_per_p[p][pos] = (pos % p) as u8` for `p = 2..=6`
    let mut slot_pos_p = [[0u8; N]; 7];
    for p in 2..=6usize {
        for pos in 0..N { slot_pos_p[p][pos] = (pos % p) as u8; }
    }
    let sub_sl24_p: [[u8; 24]; 7] = {
        let mut arr = [[0u8; 24]; 7];
        for p in 2..=6usize {
            for k in 0..24 { arr[p][k] = (CRIB_POS[k] % p) as u8; }
        }
        arr
    };

    // Canonical B2 word-interrupted slot vectors (`EAST|NORTH|EAST`+`BERLIN|CLOCK` `m=6` & `EAST|NORTHEAST`+`BERLIN|CLOCK` `m=9`)
    let (raw_b2_6, _, _) = raw_word_offsets_24(3, 0, 1, 0);
    let (raw_b2_9, _, _) = raw_word_offsets_24(1, 0, 1, 0);
    let mut b2_sl6 = [0u8; 24];
    let mut b2_sl9 = [0u8; 24];
    for k in 0..24 { b2_sl6[k] = raw_b2_6[k] as u8; b2_sl9[k] = raw_b2_9[k] as u8; }
    let mut b2_pos6 = [0u8; N];
    let mut b2_pos9 = [0u8; N];
    for u in 0..N { b2_pos6[u] = (u % 6) as u8; b2_pos9[u] = (u % 9) as u8; }
    for i in 0..13 { b2_pos6[21 + i] = b2_sl6[i]; b2_pos9[21 + i] = b2_sl9[i]; }
    for j in 0..11 { b2_pos6[63 + j] = b2_sl6[13 + j]; b2_pos9[63 + j] = b2_sl9[13 + j]; }

    let mut is_core_route = vec![false; routes.len()];
    for &ri in core_route_indices { is_core_route[ri] = true; }

    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    let next_rt = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_rt;
            let p_mtx = &partials[tid];
            let is_core_ref = &is_core_route;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut c24_rt = [0u8; 24];
                let mut k_req = [0u8; 24];
                let mut trans_sub_sl24 = [0u8; 24];

                loop {
                    let st = next_ref.fetch_add(128, Ordering::Relaxed);
                    if st >= routes.len() { break; }
                    let en = (st + 128).min(routes.len());

                    for ri in st..en {
                        let (ref r_name, ref rt, ref inv_rt) = routes[ri];
                        let is_core = is_core_ref[ri];

                        for k in 0..24 {
                            c24_rt[k] = ct97[rt[CRIB_POS[k]] as usize];
                        }

                        // ---- 1. Part A2: O(1) 4-gram Hash Lookup against ALL 3,981,312+ Known-KW / Primary-Phrase Schedules! ----
                        const MAX_THREAD_WITNESS_DECODES: u64 = 128;
                        let h4 = (((c24_rt[0] as usize) * 26 + (c24_rt[1] as usize)) * 26 + (c24_rt[2] as usize)) * 26 + (c24_rt[3] as usize);
                        let mut cur_e = a2_index.head[h4];
                        while cur_e != u32::MAX {
                            let ent = &a2_index.entries[cur_e as usize];
                            if ent.exp_c24 == c24_rt {
                                rep.a2_word_interrupted_kw_phrase_hits += 1;
                                if rep.a2_word_interrupted_kw_phrase_hits <= MAX_THREAD_WITNESS_DECODES {
                                    let mdl = &all_128[ent.model_idx as usize];
                                    let (raw, e_res, b_res) = raw_word_offsets_24(
                                        ent.e_mode as usize, ent.pre_e as usize, ent.b_mode as usize, ent.pre_b as usize,
                                    );
                                    let klen = ent.key_full.len();
                                    let mut sl24 = [0u8; 24];
                                    for k in 0..24 { sl24[k] = (raw[k] % klen) as u8; }
                                    let tmp_part = CribSlotPartition {
                                        label: ent.desc.clone(),
                                        m_slots: klen.min(25),
                                        slot24: sl24,
                                        eq_pairs: Vec::new(),
                                        ene_resets: e_res,
                                        bc_resets: b_res,
                                        period_wrap: klen.min(25),
                                    };
                                    let mut pk = [255u8; 26];
                                    for (si, &kv) in ent.key_full.iter().take(25).enumerate() { pk[si] = kv; }
                                    let (pt97, k_vec, resets, l1, l2) = viterbi_decode_interrupted_pt(ct97, rt, mdl, &tmp_part, &pk, lm);
                                    if rep.best_a_witness.as_ref().map_or(true, |w| l2 > w.unk73_bi_ll) {
                                        rep.best_a_witness = Some(WitnessRecord {
                                            part: "PartA2_KnownKW_or_PrimaryPhrase",
                                            desc: ent.desc.clone(),
                                            route: r_name.clone(),
                                            order: "Sub->Trans",
                                            alphabet: mdl.desc.clone(),
                                            key_shifts: k_vec,
                                            resets,
                                            unk73_uni_ll: l1,
                                            unk73_bi_ll: l2,
                                            pt97: pt_to_string(&pt97),
                                        });
                                    }
                                }
                            }
                            cur_e = ent.next;
                        }

                        // ---- 2. Part A1: Arbitrary Unknown Key (`p = 2..12` & non-periodic `p = inf`) x 16 Models x All Deduplicated Partitions! ----
                        for (mi, mdl) in core_16.iter().enumerate() {
                            for k in 0..24 {
                                k_req[k] = mdl.req_k[CRIB_PT[k] as usize][c24_rt[k] as usize];
                            }
                            'p_lp: for part in parts_a1 {
                                for &(a, b) in &part.eq_pairs {
                                    if k_req[a as usize] != k_req[b as usize] {
                                        continue 'p_lp;
                                    }
                                }
                                rep.a1_word_interrupted_arb_hits += 1;
                                if rep.a1_word_interrupted_arb_hits <= MAX_THREAD_WITNESS_DECODES {
                                    let mut pk = [255u8; 26];
                                    for k in 0..24 { pk[part.slot24[k] as usize] = k_req[k]; }
                                    let (pt97, k_vec, resets, l1, l2) = viterbi_decode_interrupted_pt(ct97, rt, mdl, part, &pk, lm);
                                    if rep.best_a_witness.as_ref().map_or(true, |w| l2 > w.unk73_bi_ll) {
                                        let st_al = String::from_utf8_lossy(&strips[Q3_CORE8_INDICES[mi / 2]].chars.map(|x| b'A' + x)).into_owned();
                                        rep.best_a_witness = Some(WitnessRecord {
                                            part: "PartA1_ArbitraryKey_WordInterrupted",
                                            desc: format!("{}/{}", mdl.desc, part.label),
                                            route: r_name.clone(),
                                            order: "Sub->Trans",
                                            alphabet: st_al,
                                            key_shifts: k_vec,
                                            resets,
                                            unk73_uni_ll: l1,
                                            unk73_bi_ll: l2,
                                            pt97: pt_to_string(&pt97),
                                        });
                                    }
                                }
                            }
                        }

                        // ---- 3. Part B1: ALL `26!` Unknown Mixed-Alphabet Quagmire III x Periodic Key (Both Orders!) ----
                        let max_p_sub = if is_core { 6usize } else { 5usize };
                        for p in 2..=max_p_sub {
                            for is_beau in [false, true] {
                                if let Some(sol) = solve_s2p_q3(13, is_beau, p, &CRIB_PT, &c24_rt, &sub_sl24_p[p]) {
                                    let tot_b1 = if p <= 4 {
                                        rep.b1_s26_periodic_p2to4_hits += 1;
                                        rep.b1_s26_periodic_p2to4_hits
                                    } else {
                                        rep.b1_s26_periodic_p5to6_hits += 1;
                                        rep.b1_s26_periodic_p5to6_hits
                                    };
                                    if tot_b1 <= MAX_THREAD_WITNESS_DECODES {
                                        let (pt97, al_s, sh_v, l1, l2) = complete_s26_witness_hungarian(
                                            &sol, is_beau, p, ct97, rt, inv_rt, true, &slot_pos_p[p], lm,
                                        );
                                        if rep.best_b_witness.as_ref().map_or(true, |w| l1 > w.unk73_uni_ll) {
                                            rep.best_b_witness = Some(WitnessRecord {
                                                part: if p <= 4 { "PartB1_S26_SubTrans_p2to4" } else { "PartB1_S26_SubTrans_p5to6" },
                                                desc: format!("S26_{}/p={}", if is_beau { "Beau" } else { "Vig" }, p),
                                                route: r_name.clone(),
                                                order: "Sub->Trans",
                                                alphabet: al_s,
                                                key_shifts: sh_v,
                                                resets: Vec::new(),
                                                unk73_uni_ll: l1,
                                                unk73_bi_ll: l2,
                                                pt97: pt_to_string(&pt97),
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        // `Trans -> Sub` (`pt[u]` sits at `z = inv_rt[u]`, key slot = `inv_rt[u] % p`!)
                        let mut c24_inv = [0u8; 24];
                        for k in 0..24 { c24_inv[k] = ct97[inv_rt[CRIB_POS[k]] as usize]; }
                        let max_p_ts = if is_core { 6usize } else { 4usize };
                        for p in 2..=max_p_ts {
                            for k in 0..24 {
                                trans_sub_sl24[k] = ((inv_rt[CRIB_POS[k]] as usize) % p) as u8;
                            }
                            for is_beau in [false, true] {
                                if let Some(sol) = solve_s2p_q3(13, is_beau, p, &CRIB_PT, &c24_inv, &trans_sub_sl24) {
                                    let tot_b1 = if p <= 4 {
                                        rep.b1_s26_periodic_p2to4_hits += 1;
                                        rep.b1_s26_periodic_p2to4_hits
                                    } else {
                                        rep.b1_s26_periodic_p5to6_hits += 1;
                                        rep.b1_s26_periodic_p5to6_hits
                                    };
                                    if tot_b1 <= MAX_THREAD_WITNESS_DECODES {
                                        let (pt97, al_s, sh_v, l1, l2) = complete_s26_witness_hungarian(
                                            &sol, is_beau, p, ct97, rt, inv_rt, false, &slot_pos_p[p], lm,
                                        );
                                        if rep.best_b_witness.as_ref().map_or(true, |w| l1 > w.unk73_uni_ll) {
                                            rep.best_b_witness = Some(WitnessRecord {
                                                part: if p <= 4 { "PartB1_S26_TransSub_p2to4" } else { "PartB1_S26_TransSub_p5to6" },
                                                desc: format!("S26_{}/p={}", if is_beau { "Beau" } else { "Vig" }, p),
                                                route: r_name.clone(),
                                                order: "Trans->Sub",
                                                alphabet: al_s,
                                                key_shifts: sh_v,
                                                resets: Vec::new(),
                                                unk73_uni_ll: l1,
                                                unk73_bi_ll: l2,
                                                pt97: pt_to_string(&pt97),
                                            });
                                        }
                                    }
                                }
                            }
                        }

                        // ---- 4. Part B2: ALL `26!` Unknown Mixed-Alphabet Quagmire III x ACA Word-Boundary Interrupted Key (`m=6` & `m=9`)! ----
                        for &(m_sl, ref sl24, ref pos_sl, tag) in &[
                            (6usize, b2_sl6, b2_pos6, "E_N_E+B_C"),
                            (9usize, b2_sl9, b2_pos9, "E_NE+B_C"),
                        ] {
                            for is_beau in [false, true] {
                                if m_sl == 9 && is_beau && !is_core {
                                    continue;
                                }
                                if let Some(sol) = solve_s2p_q3(13, is_beau, m_sl, &CRIB_PT, &c24_rt, sl24) {
                                    rep.b2_s26_word_interrupted_hits += 1;
                                    if rep.b2_s26_word_interrupted_hits <= MAX_THREAD_WITNESS_DECODES {
                                        let (pt97, al_s, sh_v, l1, l2) = complete_s26_witness_hungarian(
                                            &sol, is_beau, m_sl, ct97, rt, inv_rt, true, pos_sl, lm,
                                        );
                                        if rep.best_b_witness.as_ref().map_or(true, |w| l1 > w.unk73_uni_ll) {
                                            rep.best_b_witness = Some(WitnessRecord {
                                                part: "PartB2_S26_WordInterrupted",
                                                desc: format!("S26_{}/WordInt_{}", if is_beau { "Beau" } else { "Vig" }, tag),
                                                route: r_name.clone(),
                                                order: "Sub->Trans",
                                                alphabet: al_s,
                                                key_shifts: sh_v,
                                                resets: Vec::new(),
                                                unk73_uni_ll: l1,
                                                unk73_bi_ll: l2,
                                                pt97: pt_to_string(&pt97),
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
        out.a1_word_interrupted_arb_hits += loc.a1_word_interrupted_arb_hits;
        out.a2_word_interrupted_kw_phrase_hits += loc.a2_word_interrupted_kw_phrase_hits;
        out.b1_s26_periodic_p2to4_hits += loc.b1_s26_periodic_p2to4_hits;
        out.b1_s26_periodic_p5to6_hits += loc.b1_s26_periodic_p5to6_hits;
        out.b2_s26_word_interrupted_hits += loc.b2_s26_word_interrupted_hits;
        if let Some(wa) = loc.best_a_witness {
            if out.best_a_witness.as_ref().map_or(true, |cur| wa.unk73_bi_ll > cur.unk73_bi_ll) {
                out.best_a_witness = Some(wa);
            }
        }
        if let Some(wb) = loc.best_b_witness {
            if out.best_b_witness.as_ref().map_or(true, |cur| wb.unk73_uni_ll > cur.unk73_uni_ll) {
                out.best_b_witness = Some(wb);
            }
        }
    }

    // ---- Strict Rule-#3 `ENE -> BC` Blind Holdout on `EAST|NORTH|EAST` (`13` chars on `5` key slots = `8` internal equations = `37.6 bits`!) ----
    // Select ONLY the first `(core_route, {STD, KRYPTOS} Vig/Beau)` candidate passing `EAST|NORTH|EAST` (`0..13` slots `[0,1,2,3, 0,1,2,3,4, 0,1,2,3]`),
    // WITHOUT looking at `BERLINCLOCK` at all during selection or tie-breaking, then score `BERLIN|CLOCK` (`0..11`)!
    let ene_slots_5: [usize; 13] = [0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3];
    let ene_eqs_8: [(usize, usize); 8] = [(4, 0), (5, 1), (6, 2), (7, 3), (9, 0), (10, 1), (11, 2), (12, 3)];
    let bc_slots_6: [usize; 11] = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]; // `BERLIN | CLOCK` (`5` sits at `N` [68], `0..4` pinned by ENE!)

    'hold_lp: for &ri in &core_route_indices[0..core_route_indices.len().min(2048)] {
        let (_, ref rt, _) = routes[ri];
        for mi in 0..4usize {
            let mdl = &core_16[mi];
            let mut ke = [0u8; 13];
            for i in 0..13 {
                ke[i] = mdl.req_k[ENE_PT[i] as usize][ct97[rt[21 + i] as usize] as usize];
            }
            if ene_eqs_8.iter().all(|&(a, b)| ke[a] == ke[b]) {
                // Selected FIRST `ENE`-consistent `(route, model, K[0..5])` completely blind to `BC`!
                let pinned5 = [ke[0], ke[1], ke[2], ke[3], ke[8]];
                // Score on `BERLIN|CLOCK` (`63..74`): positions `j != 5` (`10` chars) compare directly against `pinned5[bc_slots_6[j]]`,
                // and `j == 5` (`K[5]`) is free (`+1` iff `K[5]` exists in `0..26`, i.e., `1` if any of the 10 pinned matched -> exact char count with optimal unpinned `K[5]`? No — NEVER use `BC` to choose `K[5]`! Choose `K[5]` by unknown-73 unigram likelihood ONLY, blind to `BC`!!):
                let mut best_k5 = 0u8;
                let mut best_u_sc = f64::NEG_INFINITY;
                for kv in 0..26u8 {
                    let mut sc = 0.0f64;
                    for u in 0..N {
                        if u < 21 || (u >= 34 && u < 63) || u >= 74 {
                            let p_ch = mdl.dec_p[ct97[rt[u] as usize] as usize][kv as usize];
                            sc += lm.uni_ln[p_ch as usize];
                        }
                    }
                    if sc > best_u_sc { best_u_sc = sc; best_k5 = kv; }
                }
                let k6 = [pinned5[0], pinned5[1], pinned5[2], pinned5[3], pinned5[4], best_k5];
                let mut bc_hits = 0usize;
                for j in 0..11 {
                    let p_pred = mdl.dec_p[ct97[rt[63 + j] as usize] as usize][k6[bc_slots_6[j]] as usize];
                    if p_pred == BC_PT[j] { bc_hits += 1; }
                }
                out.a1_holdout_ene_to_bc_hits = bc_hits;
                break 'hold_lp; // NEVER inspect further candidates or tie-break using `BC`!
            }
        }
    }

    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut strips_path = String::new();
    let mut routes_path = String::new();
    let mut phrases_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--strips" => { strips_path = args[i + 1].clone(); i += 2; }
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--phrases" => { phrases_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t_init = Instant::now();
    let lm = FrozenEnglishLm::new();

    let mut strips: Vec<AlphaStrip> = Vec::new();
    for line in BufReader::new(File::open(&strips_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        strips.push(AlphaStrip::new(cols[0].to_string(), cols[1]));
    }
    assert_eq!(strips.len(), 64);

    let mut routes: Vec<(String, [u8; N], [u8; N])> = Vec::new();
    let mut core_route_indices: Vec<usize> = Vec::new();
    for line in BufReader::new(File::open(&routes_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let is_core = cols[1] == "1";
        let nums: Vec<u8> = cols[2].split(',').map(|x| x.parse::<u8>().unwrap()).collect();
        assert_eq!(nums.len(), N);
        let mut rt = [0u8; N];
        let mut inv_rt = [0u8; N];
        for u in 0..N {
            rt[u] = nums[u];
            inv_rt[nums[u] as usize] = u as u8;
        }
        let idx = routes.len();
        if is_core { core_route_indices.push(idx); }
        routes.push((cols[0].to_string(), rt, inv_rt));
    }

    let mut primary_phrases: Vec<(String, Vec<u8>)> = Vec::new();
    for line in BufReader::new(File::open(&phrases_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let b: Vec<u8> = cols[1].bytes().map(|c| c - b'A').collect();
        primary_phrases.push((cols[0].to_string(), b));
    }

    let (core_16, all_128) = build_all_strip_models(&strips);
    let parts_a1 = build_dedup_crib_partitions();
    let a2_index = PrebuiltA2Index::build(&strips, &all_128, &primary_phrases);
    let ora_cnt = run_startup_oracles(&parts_a1, &core_16, &routes, &lm);

    println!(
        "  [Rust] Loaded {} routes ({} core/wide-col), {} dedup A1 partitions, {} A2 tuples ({} unique 24-crib targets); {} brute-force oracles (incl. 60 S_6 720-perm checks) PASS in {:.2}s",
        routes.len(),
        core_route_indices.len(),
        parts_a1.len(),
        a2_index.n_tuples_indexed,
        a2_index.entries.len(),
        ora_cnt,
        t_init.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut jobs: Vec<(String, [u8; N])> = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let mut ct = [0u8; N];
        for (idx, b) in cols[1].bytes().enumerate() { ct[idx] = b - b'A'; }
        jobs.push((cols[0].to_string(), ct));
    }
    let _ = HashMap::<u8, u8>::new();

    let t_run = Instant::now();
    let mut summaries: Vec<JobSummary> = Vec::with_capacity(jobs.len());
    for (ji, (jid, ct)) in jobs.iter().enumerate() {
        let js = solve_single_job(
            jid, ct, &routes, &core_route_indices, &parts_a1, &strips, &core_16, &all_128, &a2_index, &lm, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across Word-Interrupted & All-26! Quagmire III x {} routes in {:.2}s", jobs.len(), routes.len(), t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", routes.len()).unwrap();
    writeln!(out, "  \"n_core_routes\": {},", core_route_indices.len()).unwrap();
    writeln!(out, "  \"n_a1_dedup_partitions\": {},", parts_a1.len()).unwrap();
    writeln!(out, "  \"n_a2_tuples_indexed\": {},", a2_index.n_tuples_indexed).unwrap();
    writeln!(out, "  \"n_a2_unique_targets\": {},", a2_index.entries.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
