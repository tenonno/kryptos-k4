//! H293 Exact solver for Fleissner 90-degree Turning Grilles x Polyalphabetic Substitution,
//! closing H33 Family D (which previously ran only 1,800 Python SA steps on a subset of modes):
//!   - Part A: 7x7x2 Shared Physical Stencil (all 4^12 = 16,777,216 grilles)
//!             x {CW, CCW} x {center_first, center_last} x {fwd, inv} x {Sub->Trans, Trans->Sub}
//!             x {STD, KRYPTOS} x {Vig, Beau, Var} x p = 1..15 (all 26^p keys)
//!             + Blind Holdout track (BC-only p = 2..5 -> rank by unknown-73 bigram LL -> score ENE)
//!   - Part B: 7x7x2 Independent Two-Stencil Grilles (all 4^24 = 2.815e14 grilles, exact block
//!             factorization hash-join) x {CW, CCW} x {center_first, center_last} x {fwd, inv}
//!             x {Sub->Trans, Trans->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var} x p = 1..10
//!   - Part C: 10x10 Turning Grille (3 nulls -> 97 chars, all 4^25 = 1.126e15 grilles)
//!             x {CW, CCW} x {pad_end, pad_start} x {fwd, inv} x {Sub->Trans, Trans->Sub}
//!             x {STD, KRYPTOS} x {Vig, Beau, Var}:
//!             * C1: All 26^p arbitrary keys for p = 1..4 (fwd & inv) + p = 5 (inv, via 539-profile
//!                   12-cold-orbit exact DP compression)
//!             * C2: All 96 documented Kryptos/Weltzeituhr/Berlin/Carter keywords (p = 3..20, fwd & inv)
//!
//! Verified at startup by a 16-condition exhaustive miniature 6x6 turning-grille oracle
//! (36 cells - 3 nulls = 33 chars, all 4^9 = 262,144 grilles x 26^2 = 676 keys = 177.2M states/cond).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_START: usize = 21;
const ENE_LEN: usize = 13;
const BC_START: usize = 63;
const BC_LEN: usize = 11;

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct BigramLm {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl BigramLm {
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

    #[inline]
    fn score_unknown_73(&self, pt: &[u8; N]) -> f64 {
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

fn unknown_ioc(pt: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    let mut n = 0u32;
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            cnt[pt[u] as usize] += 1;
            n += 1;
        }
    }
    let mut num = 0u32;
    for &c in &cnt {
        if c > 1 {
            num += c * (c - 1);
        }
    }
    (num as f64) / ((n * (n - 1)) as f64)
}

#[derive(Clone)]
struct AlphaMap {
    name: &'static str,
    to_idx: [u8; 26],
    to_char: [u8; 26],
}

impl AlphaMap {
    fn new(name: &'static str, s: &str) -> Self {
        let mut to_idx = [0u8; 26];
        let mut to_char = [0u8; 26];
        for (i, b) in s.bytes().enumerate() {
            let v = b - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        Self { name, to_idx, to_char }
    }
}

#[derive(Clone)]
struct HitRecord {
    part: &'static str,
    desc: String,
    p: usize,
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    choices: Vec<u8>,
    key: Vec<u8>,
    pt: [u8; N],
}

impl HitRecord {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.p.cmp(&self.p))
            .then_with(|| other.desc.cmp(&self.desc))
    }

    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        let cs: Vec<String> = self.choices.iter().map(|v| v.to_string()).collect();
        let ks: Vec<String> = self.key.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"p\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"choices\":[{}],\"key\":[{}],\"pt\":\"{}\"}}",
            self.part, self.desc, self.p, self.unk_ll, self.unk_ioc,
            self.ene_hits, self.bc_hits, cs.join(","), ks.join(","), pt_s
        )
    }
}

fn push_top(vec: &mut Vec<HitRecord>, h: HitRecord, limit: usize) {
    vec.push(h);
    vec.sort_by(|a, b| b.cmp_quality(a));
    if vec.len() > limit {
        vec.truncate(limit);
    }
}

const fn build_req_lut() -> [[[u8; 26]; 26]; 2] {
    let mut t = [[[0u8; 26]; 26]; 2];
    let mut pi = 0usize;
    while pi < 26 {
        let mut ci = 0usize;
        while ci < 26 {
            t[0][pi][ci] = ((ci + 26 - pi) % 26) as u8;
            t[1][pi][ci] = ((ci + pi) % 26) as u8;
            ci += 1;
        }
        pi += 1;
    }
    t
}

const fn build_enc_lut() -> [[[u8; 26]; 26]; 2] {
    let mut t = [[[0u8; 26]; 26]; 2];
    let mut pi = 0usize;
    while pi < 26 {
        let mut kv = 0usize;
        while kv < 26 {
            t[0][pi][kv] = ((pi + kv) % 26) as u8;
            t[1][pi][kv] = ((kv + 26 - pi) % 26) as u8;
            kv += 1;
        }
        pi += 1;
    }
    t
}

const fn build_dec_lut() -> [[[u8; 26]; 26]; 2] {
    let mut t = [[[0u8; 26]; 26]; 2];
    let mut ci = 0usize;
    while ci < 26 {
        let mut kv = 0usize;
        while kv < 26 {
            t[0][ci][kv] = ((ci + 26 - kv) % 26) as u8;
            t[1][ci][kv] = ((kv + 26 - ci) % 26) as u8;
            kv += 1;
        }
        ci += 1;
    }
    t
}

const fn build_mod_lut() -> [[u8; 100]; 21] {
    let mut t = [[0u8; 100]; 21];
    let mut p = 1usize;
    while p <= 20 {
        let mut x = 0usize;
        while x < 100 {
            t[p][x] = (x % p) as u8;
            x += 1;
        }
        p += 1;
    }
    t
}

const REQ_LUT: [[[u8; 26]; 26]; 2] = build_req_lut();
const ENC_LUT: [[[u8; 26]; 26]; 2] = build_enc_lut();
const DEC_LUT: [[[u8; 26]; 26]; 2] = build_dec_lut();
const MOD_LUT: [[u8; 100]; 21] = build_mod_lut();

#[inline(always)]
fn dec_2mode_idx(ci: u8, kv: u8, mode: u8) -> u8 {
    DEC_LUT[mode as usize][ci as usize][kv as usize]
}

#[inline(always)]
fn req_key_2mode_idx(pi: u8, ci: u8, mode: u8) -> u8 {
    REQ_LUT[mode as usize][pi as usize][ci as usize]
}

fn fill_free_slots_fleissner(
    base_k: &[u8],
    len_k: usize,
    pt_fn: &dyn Fn(&[u8]) -> [u8; N],
    lm: &BigramLm,
) -> (Vec<u8>, [u8; N], f64) {
    let free_slots: Vec<usize> = (0..len_k).filter(|&s| base_k[s] == 255).collect();
    let mut cur_k: Vec<u8> = base_k[0..len_k].iter().map(|&x| if x == 255 { 0 } else { x }).collect();
    if free_slots.is_empty() {
        let pt = pt_fn(&cur_k);
        let ll = lm.score_unknown_73(&pt);
        return (cur_k, pt, ll);
    }
    if free_slots.len() == 1 {
        let sl = free_slots[0];
        let mut bk = cur_k.clone();
        let mut bpt = [0u8; N];
        let mut bll = f64::NEG_INFINITY;
        for v in 0..26u8 {
            cur_k[sl] = v;
            let pt = pt_fn(&cur_k);
            let ll = lm.score_unknown_73(&pt);
            if ll > bll { bll = ll; bk = cur_k.clone(); bpt = pt; }
        }
        return (bk, bpt, bll);
    }
    let mut bpt = pt_fn(&cur_k);
    let mut bll = lm.score_unknown_73(&bpt);
    for _pass in 0..2 {
        for &sl in &free_slots {
            let mut bv = cur_k[sl];
            for v in 0..26u8 {
                cur_k[sl] = v;
                let pt = pt_fn(&cur_k);
                let ll = lm.score_unknown_73(&pt);
                if ll > bll { bll = ll; bv = v; bpt = pt; }
            }
            cur_k[sl] = bv;
        }
    }
    (cur_k, bpt, bll)
}

// ============================================================================
// Orbit Geometry Builders (for 6x6 Oracle, 7x7x2, and 10x10)
// ============================================================================

fn rotate_cw(mut r: usize, mut c: usize, m: usize, steps: usize) -> (usize, usize) {
    for _ in 0..(steps % 4) {
        let nr = c;
        let nc = m - 1 - r;
        r = nr;
        c = nc;
    }
    (r, c)
}

struct EvenGrilleGeom {
    m: usize,
    n_cells: usize,
    n_orbits: usize,
    n_active: usize,
    orbs: Vec<[usize; 4]>,
    orb_id: Vec<usize>,
    orb_phase: Vec<u8>,
}

impl EvenGrilleGeom {
    fn new(m: usize) -> Self {
        assert_eq!(m % 2, 0);
        let half = m / 2;
        let n_cells = m * m;
        let n_orbits = half * half;
        let n_active = n_cells - 3;
        let mut orbs = Vec::with_capacity(n_orbits);
        let mut orb_id = vec![0usize; n_cells];
        let mut orb_phase = vec![0u8; n_cells];
        let mut k = 0usize;
        for r in 0..half {
            for c in 0..half {
                let mut arr = [0usize; 4];
                for s in 0..4 {
                    let (rr, cc) = rotate_cw(r, c, m, s);
                    let g = rr * m + cc;
                    arr[s] = g;
                    orb_id[g] = k;
                    orb_phase[g] = s as u8;
                }
                orbs.push(arr);
                k += 1;
            }
        }
        Self { m, n_cells, n_orbits, n_active, orbs, orb_id, orb_phase }
    }

    /// Reference H33 enc_perm builder: enc[row_idx] = step_idx
    fn build_enc_perm(&self, choices: &[u8], ccw: bool, pad_start: bool) -> Vec<usize> {
        let rot_seq = if ccw { [0usize, 3, 2, 1] } else { [0, 1, 2, 3] };
        let mut pos_seq = Vec::with_capacity(self.n_cells);
        for &rot in &rot_seq {
            let mut cells: Vec<usize> = (0..self.n_orbits)
                .map(|k| self.orbs[k][((choices[k] as usize) + rot) & 3])
                .collect();
            cells.sort_unstable();
            pos_seq.extend(cells);
        }
        let active = if pad_start {
            &pos_seq[3..self.n_cells]
        } else {
            &pos_seq[0..self.n_active]
        };
        let mut grid = vec![usize::MAX; self.n_cells];
        for (pt_idx, &cell) in active.iter().enumerate() {
            grid[cell] = pt_idx;
        }
        grid.into_iter().filter(|&v| v != usize::MAX).collect()
    }
}

struct Grille7x7Geom {
    orb_id: [u8; 49],
    orb_phase: [u8; 49],
}

impl Grille7x7Geom {
    fn new() -> Self {
        let mut orb_id = [255u8; 49];
        let mut orb_phase = [0u8; 49];
        let mut k = 0u8;
        for r in 0..3 {
            for c in 0..4 {
                for s in 0..4 {
                    let (rr, cc) = rotate_cw(r, c, 7, s);
                    let g = rr * 7 + cc;
                    orb_id[g] = k;
                    orb_phase[g] = s as u8;
                }
                k += 1;
            }
        }
        assert_eq!(k, 12);
        Self { orb_id, orb_phase }
    }

    /// O(49) sort-free construction of Block 1 (49 chars) & Block 2 (48 chars) enc & inv_enc maps!
    /// Block 1: b1_enc[z1] = u1, b1_inv[u1] = z1 (u1, z1 in 0..49)
    /// Block 2: b2_enc[z2] = u2, b2_inv[u2] = z2 (u2, z2 in 0..48; add +49 for global 49..97)
    #[inline(always)]
    fn decode_code_blocks(
        &self,
        code: u32,
        ccw: bool,
        center_first: bool,
        b1_enc: &mut [u8; 49],
        b1_inv: &mut [u8; 49],
        b2_enc: &mut [u8; 48],
        b2_inv: &mut [u8; 48],
    ) {
        let mut cnt1 = if center_first {
            [1u8, 13, 25, 37]
        } else {
            [0u8, 12, 24, 36]
        };
        let mut cnt2 = [0u8, 12, 24, 36];
        for g in 0..49usize {
            if g == 24 {
                let u1 = if center_first { 0u8 } else { 48u8 };
                b1_enc[24] = u1;
                b1_inv[u1 as usize] = 24;
                continue;
            }
            let oid = self.orb_id[g] as u32;
            let phs = self.orb_phase[g];
            let ck = ((code >> (2 * oid)) & 3) as u8;
            let t = if ccw { (ck.wrapping_sub(phs)) & 3 } else { (phs.wrapping_sub(ck)) & 3 } as usize;
            let u1 = cnt1[t];
            cnt1[t] += 1;
            b1_enc[g] = u1;
            b1_inv[u1 as usize] = g as u8;

            let u2 = cnt2[t];
            cnt2[t] += 1;
            let z2 = if g < 24 { g } else { g - 1 };
            b2_enc[z2] = u2;
            b2_inv[u2 as usize] = z2 as u8;
        }
    }
}

fn code12_to_vec(code: u32) -> Vec<u8> {
    (0..12).map(|k| ((code >> (2 * k)) & 3) as u8).collect()
}

// ============================================================================
// Exact M x M Bidirectional Fixed-Key Sweep (fwd direction, for 6x6 & 10x10)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn check_fixed_key_even_fwd(
    geom: &EvenGrilleGeom,
    ccw: bool,
    pad_start: bool,
    sub_then_trans: bool,
    mode: u8,
    p: usize,
    key: &[u8],
    ct_idx: &[u8],
    crib_pidx: &[u8],
    out_choices: &mut Vec<Vec<u8>>,
) {
    let half_cells = geom.n_cells / 2;
    let n_orb = geom.n_orbits;
    let n_act = geom.n_active;
    let mut choice = [255u8; 25];
    let mut lo_cnt = [0usize; 4];
    let mut hi_cnt = [0usize; 4];

    // Precompute 1-byte L1 lookup so dfs_fwd does ZERO `% p` or `% 26` operations!
    let mut pre_arr = [255u8; 100];
    if sub_then_trans {
        for u in 0..n_act {
            let pv = crib_pidx[u];
            if pv != 255 {
                let kv = key[MOD_LUT[p][u] as usize];
                pre_arr[u] = ENC_LUT[mode as usize][pv as usize][kv as usize];
            }
        }
    } else {
        for z in 0..n_act {
            let kv = key[MOD_LUT[p][z] as usize];
            pre_arr[z] = DEC_LUT[mode as usize][ct_idx[z] as usize][kv as usize];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_fwd(
        d: usize,
        half_cells: usize,
        n_orb: usize,
        n_act: usize,
        geom: &EvenGrilleGeom,
        ccw: bool,
        pad_start: bool,
        sub_then_trans: bool,
        pre_arr: &[u8; 100],
        ct_idx: &[u8],
        crib_pidx: &[u8],
        choice: &mut [u8; 25],
        lo_cnt: &mut [usize; 4],
        hi_cnt: &mut [usize; 4],
        out: &mut Vec<Vec<u8>>,
    ) {
        if d == half_cells {
            out.push(choice[0..n_orb].to_vec());
            return;
        }
        let tg = d;
        let bg = geom.n_cells - 1 - d;
        let oid = geom.orb_id[tg];
        let phs = geom.orb_phase[tg];
        let c_cur = choice[oid];
        let (c_lo, c_hi) = if c_cur != 255 { (c_cur, c_cur) } else { (0, 3) };

        for ck in c_lo..=c_hi {
            let t_top = (if ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
            let t_bot = (t_top + 2) & 3;

            let raw_top = n_orb * t_top + lo_cnt[t_top];
            if !pad_start {
                if raw_top < n_act {
                    let u_top = raw_top;
                    if sub_then_trans {
                        let rc = pre_arr[u_top];
                        if rc != 255 {
                            let z_top = tg - lo_cnt[3].saturating_sub(n_orb - 3);
                            if ct_idx[z_top] != rc { continue; }
                        }
                    } else {
                        let pv = crib_pidx[u_top];
                        if pv != 255 {
                            let z_top = tg - lo_cnt[3].saturating_sub(n_orb - 3);
                            if pre_arr[z_top] != pv { continue; }
                        }
                    }
                }
            } else if raw_top >= 3 {
                let u_top = raw_top - 3;
                if sub_then_trans {
                    let rc = pre_arr[u_top];
                    if rc != 255 {
                        let z_top = tg - lo_cnt[0].min(3);
                        if ct_idx[z_top] != rc { continue; }
                    }
                } else {
                    let pv = crib_pidx[u_top];
                    if pv != 255 {
                        let z_top = tg - lo_cnt[0].min(3);
                        if pre_arr[z_top] != pv { continue; }
                    }
                }
            }

            let raw_bot = n_orb * t_bot + (n_orb - 1 - hi_cnt[t_bot]);
            if !pad_start {
                if raw_bot < n_act {
                    let u_bot = raw_bot;
                    if sub_then_trans {
                        let rc2 = pre_arr[u_bot];
                        if rc2 != 255 {
                            let z_bot = bg - (3 - hi_cnt[3].min(3));
                            if ct_idx[z_bot] != rc2 { continue; }
                        }
                    } else {
                        let pv2 = crib_pidx[u_bot];
                        if pv2 != 255 {
                            let z_bot = bg - (3 - hi_cnt[3].min(3));
                            if pre_arr[z_bot] != pv2 { continue; }
                        }
                    }
                }
            } else if raw_bot >= 3 {
                let u_bot = raw_bot - 3;
                if sub_then_trans {
                    let rc2 = pre_arr[u_bot];
                    if rc2 != 255 {
                        let z_bot = bg - (3 - hi_cnt[0].saturating_sub(n_orb - 3));
                        if ct_idx[z_bot] != rc2 { continue; }
                    }
                } else {
                    let pv2 = crib_pidx[u_bot];
                    if pv2 != 255 {
                        let z_bot = bg - (3 - hi_cnt[0].saturating_sub(n_orb - 3));
                        if pre_arr[z_bot] != pv2 { continue; }
                    }
                }
            }

            if c_cur == 255 { choice[oid] = ck; }
            lo_cnt[t_top] += 1;
            hi_cnt[t_bot] += 1;
            dfs_fwd(
                d + 1, half_cells, n_orb, n_act, geom, ccw, pad_start, sub_then_trans,
                &pre_arr, ct_idx, crib_pidx, choice, lo_cnt, hi_cnt, out,
            );
            lo_cnt[t_top] -= 1;
            hi_cnt[t_bot] -= 1;
            if c_cur == 255 { choice[oid] = 255; }
        }
    }

    dfs_fwd(
        0, half_cells, n_orb, n_act, geom, ccw, pad_start, sub_then_trans,
        &pre_arr, ct_idx, crib_pidx, &mut choice, &mut lo_cnt, &mut hi_cnt, out_choices,
    );
}

// ============================================================================
// Exact Hot/Cold Profile-Collapsed Inv Solver (for BOTH 6x6 Oracle & 10x10!)
// ============================================================================

#[derive(Clone)]
struct ColdProfile {
    pre: [u8; 4],
    mid: [u8; 4],
    witness_cold: Vec<(usize, u8)>,
}

struct HotColdInvPlan {
    ccw: bool,
    z1_start: usize,
    z1_end: usize,
    z2_start: usize,
    z2_end: usize,
    cold_profiles: Vec<ColdProfile>,
    hpre_table: Vec<([u8; 4], Vec<(usize, u8)>)>,
    hot_mid_cells: Vec<(usize, usize, u8)>, // (z1_end < g < z2_start, oid, phase)
    rem_hot_after_z1: Vec<usize>,           // any hot orbits not yet touched by <= z1_end
}

impl HotColdInvPlan {
    fn build(geom: &EvenGrilleGeom, z1_start: usize, z1_end: usize, z2_start: usize, z2_end: usize, ccw: bool) -> Self {
        assert!(z1_end + 1 <= z2_start);
        let is_hot_cell = |g: usize| (g >= z1_start && g <= z1_end) || (g >= z2_start && g <= z2_end);
        let mut hot_orbs = Vec::new();
        let mut cold_orbs = Vec::new();
        for oid in 0..geom.n_orbits {
            if geom.orbs[oid].iter().any(|&g| is_hot_cell(g)) {
                hot_orbs.push(oid);
            } else {
                cold_orbs.push(oid);
            }
        }

        // Exact DP over cold_orbs
        let mut dp: HashMap<([u8; 4], [u8; 4]), Vec<(usize, u8)>> = HashMap::new();
        dp.insert(([0; 4], [0; 4]), Vec::new());
        for &oid in &cold_orbs {
            let mut nxt: HashMap<([u8; 4], [u8; 4]), Vec<(usize, u8)>> = HashMap::new();
            for ck in 0..4u8 {
                let mut p_add = [0u8; 4];
                let mut m_add = [0u8; 4];
                for s in 0..4usize {
                    let g = geom.orbs[oid][s];
                    let phs = s as u8;
                    let t = (if ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                    if g < z1_start {
                        p_add[t] += 1;
                    } else if g > z1_end && g < z2_start {
                        m_add[t] += 1;
                    }
                }
                for ((ap, am), w) in &dp {
                    let np = [ap[0] + p_add[0], ap[1] + p_add[1], ap[2] + p_add[2], ap[3] + p_add[3]];
                    let nm = [am[0] + m_add[0], am[1] + m_add[1], am[2] + m_add[2], am[3] + m_add[3]];
                    nxt.entry((np, nm)).or_insert_with(|| {
                        let mut nw = w.clone();
                        nw.push((oid, ck));
                        nw
                    });
                }
            }
            dp = nxt;
        }
        let mut cold_profiles: Vec<ColdProfile> = dp
            .into_iter()
            .map(|((pre, mid), witness_cold)| ColdProfile { pre, mid, witness_cold })
            .collect();
        cold_profiles.sort_by_key(|cp| (cp.pre, cp.mid));

        let mut hot_pre_set = HashSet::new();
        let mut hot_pre_cells = Vec::new();
        let mut hot_mid_cells = Vec::new();
        for &oid in &hot_orbs {
            for s in 0..4 {
                let g = geom.orbs[oid][s];
                if g < z1_start {
                    hot_pre_set.insert(oid);
                    hot_pre_cells.push((g, oid, s as u8));
                } else if g > z1_end && g < z2_start {
                    hot_mid_cells.push((g, oid, s as u8));
                }
            }
        }
        let mut hot_pre_orbs: Vec<usize> = hot_pre_set.into_iter().collect();
        hot_pre_orbs.sort_unstable();

        // Precompute hot_pre assignments ONCE at plan construction!
        let n_hpre = hot_pre_orbs.len();
        let max_hpre_code = 1usize << (2 * n_hpre);
        let mut hpre_table: Vec<([u8; 4], Vec<(usize, u8)>)> = Vec::with_capacity(max_hpre_code);
        for code in 0..max_hpre_code {
            let mut assign = Vec::with_capacity(n_hpre);
            let mut cmap = [0u8; 25];
            for (idx, &oid) in hot_pre_orbs.iter().enumerate() {
                let ck = ((code >> (2 * idx)) & 3) as u8;
                assign.push((oid, ck));
                cmap[oid] = ck;
            }
            let mut cnt_add = [0u8; 4];
            for &(_, oid, phs) in &hot_pre_cells {
                let ck = cmap[oid];
                let t = (if ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                cnt_add[t] += 1;
            }
            hpre_table.push((cnt_add, assign));
        }

        let mut touched_le_z1: HashSet<usize> = hot_pre_orbs.iter().copied().collect();
        for g in z1_start..=z1_end {
            touched_le_z1.insert(geom.orb_id[g]);
        }
        let mut rem_hot_after_z1 = Vec::new();
        for &oid in &hot_orbs {
            if !touched_le_z1.contains(&oid) {
                rem_hot_after_z1.push(oid);
            }
        }

        Self {
            ccw,
            z1_start,
            z1_end,
            z2_start,
            z2_end,
            cold_profiles,
            hpre_table,
            hot_mid_cells,
            rem_hot_after_z1,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_inv(
        &self,
        geom: &EvenGrilleGeom,
        pad_start: bool,
        sub_then_trans: bool,
        mode: u8,
        p: usize,
        fixed_key: Option<&[u8]>,
        ct_idx: &[u8],
        crib_pidx: &[u8],
        out_hits: &mut Vec<([u8; 20], Vec<u8>)>,
    ) {
        let n_orb = geom.n_orbits;
        let n_act = geom.n_active;
        let mut choice = [255u8; 25];
        let mut key = [255u8; 20];
        if let Some(fk) = fixed_key {
            key[0..p].copy_from_slice(&fk[0..p]);
        }

        #[inline(always)]
        fn eval_cell_inv(
            g: usize,
            t: usize,
            cnt: &[u8; 4],
            n_orb: usize,
            n_act: usize,
            pad_start: bool,
            sub_then_trans: bool,
            mode: u8,
            p: usize,
            ct_idx: &[u8],
            crib_pidx: &[u8],
            key: &mut [u8; 20],
            applied: &mut [u8; 4],
            n_app: &mut usize,
        ) -> bool {
            let c_t = cnt[t] as usize;
            let raw_step = n_orb * t + c_t;
            if !pad_start {
                if raw_step >= n_act {
                    return true;
                }
                let nulls_lt = (cnt[3] as usize).saturating_sub(n_orb - 3);
                let u = g - nulls_lt;
                let z = raw_step;
                let pv = crib_pidx[u];
                if pv != 255 {
                    let sl = MOD_LUT[p][if sub_then_trans { u } else { z }] as usize;
                    let kv = REQ_LUT[mode as usize][pv as usize][ct_idx[z] as usize];
                    if key[sl] != 255 {
                        if key[sl] != kv { return false; }
                    } else {
                        key[sl] = kv;
                        applied[*n_app] = sl as u8;
                        *n_app += 1;
                    }
                }
            } else {
                if raw_step < 3 {
                    return true;
                }
                let nulls_lt = (cnt[0] as usize).min(3);
                let u = g - nulls_lt;
                let z = raw_step - 3;
                let pv = crib_pidx[u];
                if pv != 255 {
                    let sl = MOD_LUT[p][if sub_then_trans { u } else { z }] as usize;
                    let kv = REQ_LUT[mode as usize][pv as usize][ct_idx[z] as usize];
                    if key[sl] != 255 {
                        if key[sl] != kv { return false; }
                    } else {
                        key[sl] = kv;
                        applied[*n_app] = sl as u8;
                        *n_app += 1;
                    }
                }
            }
            true
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_rem_and_z2(
            rem_idx: usize,
            plan: &HotColdInvPlan,
            cp: &ColdProfile,
            geom: &EvenGrilleGeom,
            n_orb: usize,
            n_act: usize,
            pad_start: bool,
            sub_then_trans: bool,
            mode: u8,
            p: usize,
            ct_idx: &[u8],
            crib_pidx: &[u8],
            cnt_after_z1: [u8; 4],
            choice: &mut [u8; 25],
            key: &mut [u8; 20],
            out: &mut Vec<([u8; 20], Vec<u8>)>,
        ) {
            if rem_idx < plan.rem_hot_after_z1.len() {
                let oid = plan.rem_hot_after_z1[rem_idx];
                for ck in 0..4u8 {
                    choice[oid] = ck;
                    dfs_rem_and_z2(
                        rem_idx + 1, plan, cp, geom, n_orb, n_act, pad_start,
                        sub_then_trans, mode, p, ct_idx, crib_pidx, cnt_after_z1, choice, key, out,
                    );
                }
                choice[oid] = 255;
                return;
            }
            let mut cnt = [
                cnt_after_z1[0] + cp.mid[0],
                cnt_after_z1[1] + cp.mid[1],
                cnt_after_z1[2] + cp.mid[2],
                cnt_after_z1[3] + cp.mid[3],
            ];
            for &(_, oid, phs) in &plan.hot_mid_cells {
                let ck = choice[oid];
                let t = (if plan.ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                cnt[t] += 1;
            }

            let mut applied_z2 = [0u8; 16];
            let mut n_app2 = 0usize;
            let mut ok = true;
            for g in plan.z2_start..=plan.z2_end {
                let oid = geom.orb_id[g];
                let phs = geom.orb_phase[g];
                let ck = choice[oid];
                let t = (if plan.ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                let mut app1 = [0u8; 4];
                let mut na1 = 0usize;
                if !eval_cell_inv(
                    g, t, &cnt, n_orb, n_act, pad_start, sub_then_trans,
                    mode, p, ct_idx, crib_pidx, key, &mut app1, &mut na1,
                ) {
                    ok = false;
                    break;
                }
                for a in 0..na1 {
                    applied_z2[n_app2] = app1[a];
                    n_app2 += 1;
                }
                cnt[t] += 1;
            }
            if ok {
                let mut full_ch = choice[0..n_orb].to_vec();
                for &(c_oid, c_ck) in &cp.witness_cold {
                    full_ch[c_oid] = c_ck;
                }
                out.push((*key, full_ch));
            }
            for a in 0..n_app2 {
                key[applied_z2[a] as usize] = 255;
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_z1(
            g: usize,
            plan: &HotColdInvPlan,
            cp: &ColdProfile,
            geom: &EvenGrilleGeom,
            n_orb: usize,
            n_act: usize,
            pad_start: bool,
            sub_then_trans: bool,
            mode: u8,
            p: usize,
            ct_idx: &[u8],
            crib_pidx: &[u8],
            mut cnt: [u8; 4],
            choice: &mut [u8; 25],
            key: &mut [u8; 20],
            out: &mut Vec<([u8; 20], Vec<u8>)>,
        ) {
            if g > plan.z1_end {
                dfs_rem_and_z2(
                    0, plan, cp, geom, n_orb, n_act, pad_start,
                    sub_then_trans, mode, p, ct_idx, crib_pidx, cnt, choice, key, out,
                );
                return;
            }
            let oid = geom.orb_id[g];
            let phs = geom.orb_phase[g];
            let c_cur = choice[oid];
            let (c_lo, c_hi) = if c_cur != 255 { (c_cur, c_cur) } else { (0, 3) };
            for ck in c_lo..=c_hi {
                let t = (if plan.ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                let mut app = [0u8; 4];
                let mut n_app = 0usize;
                if eval_cell_inv(
                    g, t, &cnt, n_orb, n_act, pad_start, sub_then_trans,
                    mode, p, ct_idx, crib_pidx, key, &mut app, &mut n_app,
                ) {
                    if c_cur == 255 { choice[oid] = ck; }
                    cnt[t] += 1;
                    dfs_z1(
                        g + 1, plan, cp, geom, n_orb, n_act, pad_start,
                        sub_then_trans, mode, p, ct_idx, crib_pidx, cnt, choice, key, out,
                    );
                    cnt[t] -= 1;
                    if c_cur == 255 { choice[oid] = 255; }
                }
                for a in 0..n_app {
                    key[app[a] as usize] = 255;
                }
            }
        }

        for cp in &self.cold_profiles {
            for (h_add, h_assign) in &self.hpre_table {
                for &(oid, ck) in h_assign {
                    choice[oid] = ck;
                }
                let cnt0 = [
                    cp.pre[0] + h_add[0],
                    cp.pre[1] + h_add[1],
                    cp.pre[2] + h_add[2],
                    cp.pre[3] + h_add[3],
                ];
                dfs_z1(
                    self.z1_start, self, cp, geom, n_orb, n_act, pad_start,
                    sub_then_trans, mode, p, ct_idx, crib_pidx, cnt0, &mut choice, &mut key, out_hits,
                );
                for &(oid, _) in h_assign {
                    choice[oid] = 255;
                }
            }
        }
    }

    /// Single-pass 256-bit register-batched solver over up to 256 fixed periodic keyword schedules simultaneously!
    #[allow(clippy::too_many_arguments)]
    fn solve_inv_multi_fixed_keys(
        &self,
        geom: &EvenGrilleGeom,
        pad_start: bool,
        sub_then_trans: bool,
        mode: u8,
        kw_keys: &[&[u8]],
        ct_idx: &[u8],
        crib_pidx: &[u8],
        out_hits: &mut Vec<(usize, Vec<u8>)>,
    ) {
        let n_kw = kw_keys.len();
        if n_kw == 0 { return; }
        assert!(n_kw <= 256);

        let n_orb = geom.n_orbits;
        let n_act = geom.n_active;

        // Precompute flat bitmask table: valid_mask[pos_idx 0..100][kv 0..26] -> [u128; 2]
        // where bit `wi` is 1 iff kw_keys[wi][pos_idx % kw_keys[wi].len()] == kv!
        let mut valid_mask = [[[0u128; 2]; 26]; 100];
        let mut init_mask = [0u128; 2];
        for (wi, &ksl) in kw_keys.iter().enumerate() {
            let p = ksl.len();
            let bank = wi >> 7;
            let bit = 1u128 << (wi & 127);
            init_mask[bank] |= bit;
            for pos in 0..n_act {
                let kv = ksl[MOD_LUT[p][pos] as usize] as usize;
                valid_mask[pos][kv][bank] |= bit;
            }
        }

        let mut choice = [255u8; 25];

        #[inline(always)]
        fn filter_cell_multi(
            g: usize,
            t: usize,
            cnt: &[u8; 4],
            n_orb: usize,
            n_act: usize,
            pad_start: bool,
            sub_then_trans: bool,
            mode: u8,
            ct_idx: &[u8],
            crib_pidx: &[u8],
            valid_mask: &[[[u128; 2]; 26]; 100],
            mut mask: [u128; 2],
        ) -> [u128; 2] {
            let c_t = cnt[t] as usize;
            let raw_step = n_orb * t + c_t;
            if !pad_start {
                if raw_step >= n_act { return mask; }
                let nulls_lt = (cnt[3] as usize).saturating_sub(n_orb - 3);
                let u = g - nulls_lt;
                let pv = crib_pidx[u];
                if pv != 255 {
                    let z = raw_step;
                    let kv = REQ_LUT[mode as usize][pv as usize][ct_idx[z] as usize] as usize;
                    let pos = if sub_then_trans { u } else { z };
                    let vm = &valid_mask[pos][kv];
                    mask[0] &= vm[0];
                    mask[1] &= vm[1];
                }
            } else {
                if raw_step < 3 { return mask; }
                let nulls_lt = (cnt[0] as usize).min(3);
                let u = g - nulls_lt;
                let pv = crib_pidx[u];
                if pv != 255 {
                    let z = raw_step - 3;
                    let kv = REQ_LUT[mode as usize][pv as usize][ct_idx[z] as usize] as usize;
                    let pos = if sub_then_trans { u } else { z };
                    let vm = &valid_mask[pos][kv];
                    mask[0] &= vm[0];
                    mask[1] &= vm[1];
                }
            }
            mask
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_rem_and_z2_multi(
            rem_idx: usize,
            plan: &HotColdInvPlan,
            cp: &ColdProfile,
            geom: &EvenGrilleGeom,
            n_orb: usize,
            n_act: usize,
            pad_start: bool,
            sub_then_trans: bool,
            mode: u8,
            ct_idx: &[u8],
            crib_pidx: &[u8],
            valid_mask: &[[[u128; 2]; 26]; 100],
            cnt_after_z1: [u8; 4],
            mut mask: [u128; 2],
            choice: &mut [u8; 25],
            out: &mut Vec<(usize, Vec<u8>)>,
        ) {
            if rem_idx < plan.rem_hot_after_z1.len() {
                let oid = plan.rem_hot_after_z1[rem_idx];
                for ck in 0..4u8 {
                    choice[oid] = ck;
                    dfs_rem_and_z2_multi(
                        rem_idx + 1, plan, cp, geom, n_orb, n_act, pad_start,
                        sub_then_trans, mode, ct_idx, crib_pidx, valid_mask,
                        cnt_after_z1, mask, choice, out,
                    );
                }
                choice[oid] = 255;
                return;
            }
            let mut cnt = [
                cnt_after_z1[0] + cp.mid[0],
                cnt_after_z1[1] + cp.mid[1],
                cnt_after_z1[2] + cp.mid[2],
                cnt_after_z1[3] + cp.mid[3],
            ];
            for &(_, oid, phs) in &plan.hot_mid_cells {
                let ck = choice[oid];
                let t = (if plan.ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                cnt[t] += 1;
            }

            for g in plan.z2_start..=plan.z2_end {
                let oid = geom.orb_id[g];
                let phs = geom.orb_phase[g];
                let ck = choice[oid];
                let t = (if plan.ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                mask = filter_cell_multi(
                    g, t, &cnt, n_orb, n_act, pad_start, sub_then_trans,
                    mode, ct_idx, crib_pidx, valid_mask, mask,
                );
                if (mask[0] | mask[1]) == 0 {
                    return;
                }
                cnt[t] += 1;
            }

            let mut full_ch = choice[0..n_orb].to_vec();
            for &(c_oid, c_ck) in &cp.witness_cold {
                full_ch[c_oid] = c_ck;
            }
            for bank in 0..2 {
                let mut m = mask[bank];
                while m != 0 {
                    let bit_idx = m.trailing_zeros() as usize;
                    let wi = (bank << 7) + bit_idx;
                    out.push((wi, full_ch.clone()));
                    m &= m - 1;
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_z1_multi(
            g: usize,
            plan: &HotColdInvPlan,
            cp: &ColdProfile,
            geom: &EvenGrilleGeom,
            n_orb: usize,
            n_act: usize,
            pad_start: bool,
            sub_then_trans: bool,
            mode: u8,
            ct_idx: &[u8],
            crib_pidx: &[u8],
            valid_mask: &[[[u128; 2]; 26]; 100],
            mut cnt: [u8; 4],
            mask: [u128; 2],
            choice: &mut [u8; 25],
            out: &mut Vec<(usize, Vec<u8>)>,
        ) {
            if g > plan.z1_end {
                dfs_rem_and_z2_multi(
                    0, plan, cp, geom, n_orb, n_act, pad_start,
                    sub_then_trans, mode, ct_idx, crib_pidx, valid_mask,
                    cnt, mask, choice, out,
                );
                return;
            }
            let oid = geom.orb_id[g];
            let phs = geom.orb_phase[g];
            let c_cur = choice[oid];
            let (c_lo, c_hi) = if c_cur != 255 { (c_cur, c_cur) } else { (0, 3) };
            for ck in c_lo..=c_hi {
                let t = (if plan.ccw { ck.wrapping_sub(phs) } else { phs.wrapping_sub(ck) } & 3) as usize;
                let nmask = filter_cell_multi(
                    g, t, &cnt, n_orb, n_act, pad_start, sub_then_trans,
                    mode, ct_idx, crib_pidx, valid_mask, mask,
                );
                if (nmask[0] | nmask[1]) != 0 {
                    if c_cur == 255 { choice[oid] = ck; }
                    cnt[t] += 1;
                    dfs_z1_multi(
                        g + 1, plan, cp, geom, n_orb, n_act, pad_start,
                        sub_then_trans, mode, ct_idx, crib_pidx, valid_mask,
                        cnt, nmask, choice, out,
                    );
                    cnt[t] -= 1;
                    if c_cur == 255 { choice[oid] = 255; }
                }
            }
        }

        for cp in &self.cold_profiles {
            for (h_add, h_assign) in &self.hpre_table {
                for &(oid, ck) in h_assign {
                    choice[oid] = ck;
                }
                let cnt0 = [
                    cp.pre[0] + h_add[0],
                    cp.pre[1] + h_add[1],
                    cp.pre[2] + h_add[2],
                    cp.pre[3] + h_add[3],
                ];
                dfs_z1_multi(
                    self.z1_start, self, cp, geom, n_orb, n_act, pad_start,
                    sub_then_trans, mode, ct_idx, crib_pidx, &valid_mask,
                    cnt0, init_mask, &mut choice, out_hits,
                );
                for &(oid, _) in h_assign {
                    choice[oid] = 255;
                }
            }
        }
    }
}

// ============================================================================
// Miniature 6x6 Turning-Grille Exhaustive Brute-Force Oracle (16 Conditions)
// ============================================================================

fn run_mini_6x6_fleissner_oracle() -> usize {
    let geom6 = EvenGrilleGeom::new(6); // 36 cells -> 33 active + 3 nulls, 9 orbits (4^9 = 262,144 grilles)
    let p = 2usize;
    let ct: [u8; 33] = [
        17, 4, 22, 9, 13, 0, 25, 8, 19, 3, 14, 21, 6, 11, 24, 1, 16,
        7, 20, 12, 5, 23, 10, 2, 18, 15, 4, 11, 8, 21, 0, 19, 14,
    ];
    // Two crib blocks on 33 chars: u in 5..=8 (len 4 -> z1 in 5..=11) and u in 22..=25 (len 4 -> z2 in 22..=28)
    let mut crib_p = [255u8; 33];
    for &(u, pv) in &[(5, 4), (6, 0), (7, 18), (8, 19), (22, 1), (23, 4), (24, 17), (25, 11)] {
        crib_p[u] = pv;
    }

    let plan6_cw = HotColdInvPlan::build(&geom6, 5, 11, 22, 28, false);
    let plan6_ccw = HotColdInvPlan::build(&geom6, 5, 11, 22, 28, true);

    // Precompute all 4^9 = 262,144 enc_perms for the 4 (ccw, pad_start) combos once
    let mut verified = 0usize;
    for &ccw in &[false, true] {
        let plan = if ccw { &plan6_ccw } else { &plan6_cw };
        for &pad_start in &[false, true] {
            let mut all_enc: Vec<Vec<usize>> = Vec::with_capacity(262_144);
            for code in 0..(1u32 << 18) {
                let mut ch = [0u8; 9];
                for k in 0..9 { ch[k] = ((code >> (2 * k)) & 3) as u8; }
                all_enc.push(geom6.build_enc_perm(&ch, ccw, pad_start));
            }

            for &invert in &[false, true] {
                for &st_order in &[true, false] {
                    // 1. Brute force over all 262,144 grilles x 676 keys = 177,209,344 states!
                    let mut bf_keys: HashSet<[u8; 2]> = HashSet::new();
                    for enc in &all_enc {
                        // In fwd: enc[z] = u; in inv: enc[u] = z!
                        let mut pairs = [(0usize, 0usize, 0u8); 8];
                        let mut idx_p = 0usize;
                        if !invert {
                            for (z, &u) in enc.iter().enumerate() {
                                if crib_p[u] != 255 {
                                    pairs[idx_p] = (u, z, crib_p[u]);
                                    idx_p += 1;
                                }
                            }
                        } else {
                            for (u, &z) in enc.iter().enumerate() {
                                if crib_p[u] != 255 {
                                    pairs[idx_p] = (u, z, crib_p[u]);
                                    idx_p += 1;
                                }
                            }
                        }
                        let mut ks = [255u8; 2];
                        let mut ok = true;
                        for &(u, z, pv) in &pairs {
                            let sl = if st_order { u % p } else { z % p };
                            let kv = req_key_2mode_idx(pv, ct[z], 0);
                            if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                            ks[sl] = kv;
                        }
                        if ok {
                            for v0 in if ks[0] == 255 { 0..=25 } else { ks[0]..=ks[0] } {
                                for v1 in if ks[1] == 255 { 0..=25 } else { ks[1]..=ks[1] } {
                                    bf_keys.insert([v0, v1]);
                                }
                            }
                        }
                    }

                    // 2. Fast exact solver
                    let mut fast_keys: HashSet<[u8; 2]> = HashSet::new();
                    if !invert {
                        let mut out_ch = Vec::new();
                        for k0 in 0..26u8 {
                            for k1 in 0..26u8 {
                                let key = [k0, k1];
                                out_ch.clear();
                                check_fixed_key_even_fwd(
                                    &geom6, ccw, pad_start, st_order, 0, p, &key, &ct, &crib_p, &mut out_ch,
                                );
                                if !out_ch.is_empty() {
                                    fast_keys.insert(key);
                                }
                            }
                        }
                    } else {
                        let mut hits = Vec::new();
                        plan.solve_inv(&geom6, pad_start, st_order, 0, p, None, &ct, &crib_p, &mut hits);
                        for &(ka, _) in &hits {
                            for v0 in if ka[0] == 255 { 0..=25 } else { ka[0]..=ka[0] } {
                                for v1 in if ka[1] == 255 { 0..=25 } else { ka[1]..=ka[1] } {
                                    fast_keys.insert([v0, v1]);
                                }
                            }
                        }

                        // Also cross-verify solve_inv_multi_fixed_keys over all 676 p=2 keys against brute force!
                        let mut all_p2_keys: Vec<[u8; 2]> = Vec::with_capacity(676);
                        for k0 in 0..26u8 {
                            for k1 in 0..26u8 {
                                all_p2_keys.push([k0, k1]);
                            }
                        }
                        let mut multi_keys: HashSet<[u8; 2]> = HashSet::new();
                        for chunk in all_p2_keys.chunks(256) {
                            let refs: Vec<&[u8]> = chunk.iter().map(|a| &a[..]).collect();
                            let mut mhits = Vec::new();
                            plan.solve_inv_multi_fixed_keys(&geom6, pad_start, st_order, 0, &refs, &ct, &crib_p, &mut mhits);
                            for (wi, _) in mhits {
                                multi_keys.insert(chunk[wi]);
                            }
                        }
                        assert_eq!(multi_keys, bf_keys, "Oracle 6x6 multi_fixed_keys mismatch!");
                    }
                    assert_eq!(fast_keys, bf_keys, "Oracle 6x6 Fleissner mismatch on ccw={} pad={} inv={} st={}", ccw, pad_start, invert, st_order);
                    verified += 1;
                }
            }
        }
    }
    verified
}

// ============================================================================
// Decryption Helpers for Full 97-Char Fleissner Candidates
// ============================================================================

fn decrypt_with_enc_perm(
    enc: &[usize], // enc[row_idx] = step_idx
    invert: bool,
    sub_then_trans: bool,
    ct_idx: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    p: usize,
    key: &[u8],
) -> [u8; N] {
    let mut pt = [0u8; N];
    if !invert {
        // fwd: enc[z] = u
        for z in 0..N {
            let u = enc[z];
            let sl = if sub_then_trans { u % p } else { z % p };
            let pi = dec_2mode_idx(ct_idx[z], key[sl], mode);
            pt[u] = alpha.to_char[pi as usize];
        }
    } else {
        // inv: enc[u] = z
        for u in 0..N {
            let z = enc[u];
            let sl = if sub_then_trans { u % p } else { z % p };
            let pi = dec_2mode_idx(ct_idx[z], key[sl], mode);
            pt[u] = alpha.to_char[pi as usize];
        }
    }
    pt
}

fn build_7x7x2_enc_vec(g7: &Grille7x7Geom, c1: u32, c2: u32, ccw: bool, center_first: bool) -> Vec<usize> {
    let mut b1_enc = [0u8; 49];
    let mut b1_inv = [0u8; 49];
    let mut b2_enc = [0u8; 48];
    let mut b2_inv = [0u8; 48];
    g7.decode_code_blocks(c1, ccw, center_first, &mut b1_enc, &mut b1_inv, &mut b2_enc, &mut b2_inv);
    let mut out = Vec::with_capacity(N);
    for z in 0..49 { out.push(b1_enc[z] as usize); }
    if c1 != c2 {
        g7.decode_code_blocks(c2, ccw, center_first, &mut b1_enc, &mut b1_inv, &mut b2_enc, &mut b2_inv);
    }
    for z in 0..48 { out.push(49 + b2_enc[z] as usize); }
    out
}

// ============================================================================
// Multi-Job Execution Across Parts A, B, and C
// ============================================================================

struct JobCtx {
    id: String,
    do_holdout: bool,
    ct_aidx: [[u8; N]; 2],
    crib_aidx: [[u8; N]; 2],
}

struct JobAcc {
    part_a_sat_by_p: [u64; 16],
    part_a_hold_sat: u64,
    part_a_hold_best: Option<HitRecord>,
    part_a_top: Vec<HitRecord>,
    part_b_sat_by_p: [u64; 11],
    part_b_top: Vec<HitRecord>,
    part_c_arb_sat_by_p: [u64; 6],
    part_c_kw_sat: u64,
    part_c_top: Vec<HitRecord>,
}

impl JobAcc {
    fn new() -> Self {
        Self {
            part_a_sat_by_p: [0; 16],
            part_a_hold_sat: 0,
            part_a_hold_best: None,
            part_a_top: Vec::new(),
            part_b_sat_by_p: [0; 11],
            part_b_top: Vec::new(),
            part_c_arb_sat_by_p: [0; 6],
            part_c_kw_sat: 0,
            part_c_top: Vec::new(),
        }
    }
}

fn run_all_jobs(
    jobs: &[JobCtx],
    kw_words: &[(String, Vec<u8>)], // (word, std_bytes 0..25)
    alphas: &[AlphaMap; 2],
    lm: &BigramLm,
    n_threads: usize,
) -> Vec<JobAcc> {
    let n_jobs = jobs.len();
    let accs: Vec<Mutex<JobAcc>> = (0..n_jobs).map(|_| Mutex::new(JobAcc::new())).collect();
    let g7 = Grille7x7Geom::new();

    // Precompute Sub->Trans slots and TWO distinct residue-collision pairs for every p in 1..=15
    // (1/676 = 0.148% survival before any inner loop, ZERO `%` divisions!)
    let u24: [usize; 24] = [
        21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
        63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    ];
    let mut st_slots = [[0u8; 24]; 16];
    let mut st_pair1 = [(0usize, 0usize); 16];
    let mut st_pair2 = [(0usize, 0usize); 16];
    for p in 1..=15usize {
        let mut first = [255u8; 16];
        let mut n_pairs = 0usize;
        for idx in 0..24 {
            let sl = MOD_LUT[p][u24[idx]];
            st_slots[p][idx] = sl;
            if first[sl as usize] != 255 {
                if n_pairs == 0 {
                    st_pair1[p] = (first[sl as usize] as usize, idx);
                } else if n_pairs == 1 {
                    st_pair2[p] = (first[sl as usize] as usize, idx);
                }
                n_pairs += 1;
            } else {
                first[sl as usize] = idx as u8;
            }
        }
        assert!(n_pairs >= 2);
    }

    // ========================================================================
    // STEP 1: PART A — 7x7x2 Shared Stencil (all 4^12 = 16,777,216 grilles, p = 1..15 + holdout p = 2..5)
    // Stream 0..16,777,216 ONCE per (ccw, center_first), amortizing grille decode & collision pairs across all 23 jobs!
    // ========================================================================
    let t_pa = Instant::now();
    for &ccw in &[false, true] {
        for &center_first in &[false, true] {
            let next_c = AtomicUsize::new(0);
            let total_codes = 1usize << 24;
            let rtag = if ccw { "CCW" } else { "CW" };
            let ctag = if center_first { "cFirst" } else { "cLast" };

            thread::scope(|s| {
                for _ in 0..n_threads {
                    let next_ref = &next_c;
                    let accs_ref = &accs;
                    let g7_ref = &g7;
                    let st_slots_ref = &st_slots;
                    let st_p1_ref = &st_pair1;
                    let st_p2_ref = &st_pair2;

                    s.spawn(move || {
                        let mut b1_enc = [0u8; 49];
                        let mut b1_inv = [0u8; 49];
                        let mut b2_enc = [0u8; 48];
                        let mut b2_inv = [0u8; 48];

                        let mut loc_sat = vec![[0u64; 16]; n_jobs];
                        let mut loc_hsat = vec![0u64; n_jobs];
                        let mut loc_hbest: Vec<Option<HitRecord>> = vec![None; n_jobs];
                        let mut loc_top: Vec<Vec<HitRecord>> = vec![Vec::new(); n_jobs];

                        let mut ts_slots = [[0u8; 24]; 16];
                        let mut ts_p1 = [(0u8, 0u8); 16];
                        let mut ts_p2 = [(0u8, 0u8); 16];
                        let mut h_ts_p1 = [(0u8, 0u8); 6];
                        let mut h_ts_p2 = [(0u8, 0u8); 6];

                        loop {
                            let st = next_ref.fetch_add(4096, AtomicOrdering::Relaxed);
                            if st >= total_codes { break; }
                            let en = (st + 4096).min(total_codes);

                            for code in st..en {
                                g7_ref.decode_code_blocks(
                                    code as u32, ccw, center_first,
                                    &mut b1_enc, &mut b1_inv, &mut b2_enc, &mut b2_inv,
                                );

                                for &invert in &[false, true] {
                                    let mut z24 = [0usize; 24];
                                    if !invert {
                                        for k in 0..ENE_LEN {
                                            z24[k] = b1_inv[ENE_START + k] as usize;
                                        }
                                        for k in 0..BC_LEN {
                                            z24[ENE_LEN + k] = 49 + b2_inv[(BC_START + k) - 49] as usize;
                                        }
                                    } else {
                                        for k in 0..ENE_LEN {
                                            z24[k] = b1_enc[ENE_START + k] as usize;
                                        }
                                        for k in 0..BC_LEN {
                                            z24[ENE_LEN + k] = 49 + b2_enc[(BC_START + k) - 49] as usize;
                                        }
                                    }

                                    // Hoist Trans->Sub slot & 2-pair collision extraction ONCE for all 92 (job, ai, mode) combos!
                                    for p in 1..=15usize {
                                        let m_row = &MOD_LUT[p];
                                        let mut first = [255u8; 16];
                                        let mut np = 0usize;
                                        for idx in 0..24 {
                                            let sl = m_row[z24[idx]];
                                            ts_slots[p][idx] = sl;
                                            let f = first[sl as usize];
                                            if f != 255 {
                                                if np == 0 {
                                                    ts_p1[p] = (f, idx as u8);
                                                    np = 1;
                                                } else if np == 1 {
                                                    ts_p2[p] = (f, idx as u8);
                                                    np = 2;
                                                }
                                            } else {
                                                first[sl as usize] = idx as u8;
                                            }
                                        }
                                    }
                                    for p in 2..=5usize {
                                        let mut first = [255u8; 6];
                                        let mut np = 0usize;
                                        for idx in ENE_LEN..24 {
                                            let sl = ts_slots[p][idx];
                                            let f = first[sl as usize];
                                            if f != 255 {
                                                if np == 0 {
                                                    h_ts_p1[p] = (f, idx as u8);
                                                    np = 1;
                                                } else if np == 1 {
                                                    h_ts_p2[p] = (f, idx as u8);
                                                    np = 2;
                                                }
                                            } else {
                                                first[sl as usize] = idx as u8;
                                            }
                                        }
                                    }

                                    for j_idx in 0..n_jobs {
                                        let jc = &jobs[j_idx];
                                        for ai in 0..2 {
                                            let ct_i = &jc.ct_aidx[ai];
                                            let cr_i = &jc.crib_aidx[ai];
                                            for mode in 0..2u8 {
                                                let r_lut = &REQ_LUT[mode as usize];
                                                let mut rk24 = [0u8; 24];
                                                for k in 0..ENE_LEN {
                                                    rk24[k] = r_lut[cr_i[ENE_START + k] as usize][ct_i[z24[k]] as usize];
                                                }
                                                for k in 0..BC_LEN {
                                                    rk24[ENE_LEN + k] = r_lut[cr_i[BC_START + k] as usize][ct_i[z24[ENE_LEN + k]] as usize];
                                                }

                                                // 1. Sub->Trans (p = 1..15)
                                                for p in 1..=15usize {
                                                    let (a1, b1) = st_p1_ref[p];
                                                    if rk24[a1] != rk24[b1] { continue; }
                                                    let (a2, b2) = st_p2_ref[p];
                                                    if rk24[a2] != rk24[b2] { continue; }

                                                    let s_row = &st_slots_ref[p];
                                                    let mut ks = [255u8; 16];
                                                    let mut ok = true;
                                                    for idx24 in 0..24 {
                                                        let sl = s_row[idx24] as usize;
                                                        let rk = rk24[idx24];
                                                        if ks[sl] != 255 && ks[sl] != rk { ok = false; break; }
                                                        ks[sl] = rk;
                                                    }
                                                    if ok {
                                                        loc_sat[j_idx][p] += 1;
                                                        let enc_v = build_7x7x2_enc_vec(g7_ref, code as u32, code as u32, ccw, center_first);
                                                        let dtag = if !invert { "fwd" } else { "inv" };
                                                        let mtag = if mode == 0 { "Vig" } else { "Beau" };
                                                        let (bk, bpt, bll) = fill_free_slots_fleissner(
                                                            &ks[0..p], p,
                                                            &|ksl| decrypt_with_enc_perm(&enc_v, invert, true, ct_i, &alphas[ai], mode, p, ksl),
                                                            lm,
                                                        );
                                                        push_top(&mut loc_top[j_idx], HitRecord {
                                                            part: "PartA_7x7x2_shared",
                                                            desc: format!("7x7x2_shr/{}/{}/{}/{}/{}/Sub->Trans/p={}", rtag, ctag, dtag, alphas[ai].name, mtag, p),
                                                            p,
                                                            unk_ll: bll,
                                                            unk_ioc: unknown_ioc(&bpt),
                                                            ene_hits: 13,
                                                            bc_hits: 11,
                                                            choices: code12_to_vec(code as u32),
                                                            key: bk,
                                                            pt: bpt,
                                                        }, 8);
                                                    }
                                                }

                                                // 2. Trans->Sub (p = 1..15)
                                                for p in 1..=15usize {
                                                    let (a1, b1) = ts_p1[p];
                                                    if rk24[a1 as usize] != rk24[b1 as usize] { continue; }
                                                    let (a2, b2) = ts_p2[p];
                                                    if rk24[a2 as usize] != rk24[b2 as usize] { continue; }

                                                    let s_row = &ts_slots[p];
                                                    let mut ks = [255u8; 16];
                                                    let mut ok = true;
                                                    for idx24 in 0..24 {
                                                        let sl = s_row[idx24] as usize;
                                                        let rk = rk24[idx24];
                                                        if ks[sl] != 255 && ks[sl] != rk { ok = false; break; }
                                                        ks[sl] = rk;
                                                    }
                                                    if ok {
                                                        loc_sat[j_idx][p] += 1;
                                                        let enc_v = build_7x7x2_enc_vec(g7_ref, code as u32, code as u32, ccw, center_first);
                                                        let dtag = if !invert { "fwd" } else { "inv" };
                                                        let mtag = if mode == 0 { "Vig" } else { "Beau" };
                                                        let (bk, bpt, bll) = fill_free_slots_fleissner(
                                                            &ks[0..p], p,
                                                            &|ksl| decrypt_with_enc_perm(&enc_v, invert, false, ct_i, &alphas[ai], mode, p, ksl),
                                                            lm,
                                                        );
                                                        push_top(&mut loc_top[j_idx], HitRecord {
                                                            part: "PartA_7x7x2_shared",
                                                            desc: format!("7x7x2_shr/{}/{}/{}/{}/{}/Trans->Sub/p={}", rtag, ctag, dtag, alphas[ai].name, mtag, p),
                                                            p,
                                                            unk_ll: bll,
                                                            unk_ioc: unknown_ioc(&bpt),
                                                            ene_hits: 13,
                                                            bc_hits: 11,
                                                            choices: code12_to_vec(code as u32),
                                                            key: bk,
                                                            pt: bpt,
                                                        }, 8);
                                                    }
                                                }

                                                // 3. Holdout BC-only (11 cribs, p = 2..5)
                                                if jc.do_holdout {
                                                    for p in 2..=5usize {
                                                        // Sub->Trans BC-only (2-pair early reject: 13 vs 13+p AND 14 vs 14+p!)
                                                        if rk24[ENE_LEN] == rk24[ENE_LEN + p] && rk24[ENE_LEN + 1] == rk24[ENE_LEN + 1 + p] {
                                                            let s_row = &st_slots_ref[p];
                                                            let mut ks = [255u8; 8];
                                                            let mut ok = true;
                                                            for idx24 in ENE_LEN..24 {
                                                                let sl = s_row[idx24] as usize;
                                                                let rk = rk24[idx24];
                                                                if ks[sl] != 255 && ks[sl] != rk { ok = false; break; }
                                                                ks[sl] = rk;
                                                            }
                                                            if ok {
                                                                loc_hsat[j_idx] += 1;
                                                                let enc_v = build_7x7x2_enc_vec(g7_ref, code as u32, code as u32, ccw, center_first);
                                                                let dtag = if !invert { "fwd" } else { "inv" };
                                                                let mtag = if mode == 0 { "Vig" } else { "Beau" };
                                                                let (bk, bpt, bll) = fill_free_slots_fleissner(
                                                                    &ks[0..p], p,
                                                                    &|ksl| decrypt_with_enc_perm(&enc_v, invert, true, ct_i, &alphas[ai], mode, p, ksl),
                                                                    lm,
                                                                );
                                                                let mut eh = 0usize;
                                                                for k in 0..ENE_LEN {
                                                                    if bpt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                                                }
                                                                let cand = HitRecord {
                                                                    part: "PartA_holdout_bc_to_ene",
                                                                    desc: format!("7x7x2_shr/{}/{}/{}/{}/{}/Sub->Trans/p={}", rtag, ctag, dtag, alphas[ai].name, mtag, p),
                                                                    p,
                                                                    unk_ll: bll,
                                                                    unk_ioc: unknown_ioc(&bpt),
                                                                    ene_hits: eh,
                                                                    bc_hits: 11,
                                                                    choices: code12_to_vec(code as u32),
                                                                    key: bk,
                                                                    pt: bpt,
                                                                };
                                                                if loc_hbest[j_idx].as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                                    loc_hbest[j_idx] = Some(cand);
                                                                }
                                                            }
                                                        }
                                                        // Trans->Sub BC-only (2-pair hoisted early reject!)
                                                        let (ha1, hb1) = h_ts_p1[p];
                                                        let (ha2, hb2) = h_ts_p2[p];
                                                        if rk24[ha1 as usize] == rk24[hb1 as usize] && rk24[ha2 as usize] == rk24[hb2 as usize] {
                                                            let s_row = &ts_slots[p];
                                                            let mut ks2 = [255u8; 8];
                                                            let mut ok2 = true;
                                                            for idx24 in ENE_LEN..24 {
                                                                let sl = s_row[idx24] as usize;
                                                                let rk = rk24[idx24];
                                                                if ks2[sl] != 255 && ks2[sl] != rk { ok2 = false; break; }
                                                                ks2[sl] = rk;
                                                            }
                                                            if ok2 {
                                                                loc_hsat[j_idx] += 1;
                                                                let enc_v = build_7x7x2_enc_vec(g7_ref, code as u32, code as u32, ccw, center_first);
                                                                let dtag = if !invert { "fwd" } else { "inv" };
                                                                let mtag = if mode == 0 { "Vig" } else { "Beau" };
                                                                let (bk, bpt, bll) = fill_free_slots_fleissner(
                                                                    &ks2[0..p], p,
                                                                    &|ksl| decrypt_with_enc_perm(&enc_v, invert, false, ct_i, &alphas[ai], mode, p, ksl),
                                                                    lm,
                                                                );
                                                                let mut eh = 0usize;
                                                                for k in 0..ENE_LEN {
                                                                    if bpt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                                                }
                                                                let cand = HitRecord {
                                                                    part: "PartA_holdout_bc_to_ene",
                                                                    desc: format!("7x7x2_shr/{}/{}/{}/{}/{}/Trans->Sub/p={}", rtag, ctag, dtag, alphas[ai].name, mtag, p),
                                                                    p,
                                                                    unk_ll: bll,
                                                                    unk_ioc: unknown_ioc(&bpt),
                                                                    ene_hits: eh,
                                                                    bc_hits: 11,
                                                                    choices: code12_to_vec(code as u32),
                                                                    key: bk,
                                                                    pt: bpt,
                                                                };
                                                                if loc_hbest[j_idx].as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                                    loc_hbest[j_idx] = Some(cand);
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

                        for j_idx in 0..n_jobs {
                            let mut g = accs_ref[j_idx].lock().unwrap();
                            for p in 1..=15 { g.part_a_sat_by_p[p] += loc_sat[j_idx][p]; }
                            g.part_a_hold_sat += loc_hsat[j_idx];
                            if let Some(c) = loc_hbest[j_idx].take() {
                                if g.part_a_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                                    g.part_a_hold_best = Some(c);
                                }
                            }
                            for h in loc_top[j_idx].drain(..) {
                                push_top(&mut g.part_a_top, h, 8);
                            }
                        }
                    });
                }
            });
        }
    }
    println!("  [Rust] Part A (7x7x2 Shared, 4^12 grilles x p=1..15 across {} jobs) done in {:.2}s", n_jobs, t_pa.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 2: PART B — 7x7x2 Independent 2-Stencil (all 4^24 = 2.815e14 grilles, p = 1..10)
    // Exact Block-1 (ENE 13 cribs -> ~950 survivors max at p=10!) x Block-2 (BC 11 cribs) Join!
    // ========================================================================
    let t_pb = Instant::now();
    // Indexed by [job][invert][ai][mode][st_order][p] -> Vec<([u8; 10], u32, bool)> (partial_key, code1, center_first)
    for &ccw in &[false, true] {
        let rtag = if ccw { "CCW" } else { "CW" };
        // Collect ALL Block 1 survivors across center_first in {false, true}
        let b1_store: Mutex<Vec<([u8; 10], u32, bool, usize, bool, usize, u8, bool, usize)>> = Mutex::new(Vec::new());

        for &center_first in &[false, true] {
            let next_c1 = AtomicUsize::new(0);
            let total_codes = 1usize << 24;
            thread::scope(|s| {
                for _ in 0..n_threads {
                    let next_ref = &next_c1;
                    let store_ref = &b1_store;
                    let g7_ref = &g7;
                    let st_slots_ref = &st_slots;
                    s.spawn(move || {
                        let mut b1_enc = [0u8; 49];
                        let mut b1_inv = [0u8; 49];
                        let mut b2_enc = [0u8; 48];
                        let mut b2_inv = [0u8; 48];
                        let mut loc_vec = Vec::new();
                        let mut b1_ts_slots = [[0u8; ENE_LEN]; 11];
                        let mut b1_ts_p1 = [(0u8, 0u8); 11];
                        let mut b1_ts_p2 = [(0u8, 0u8); 11];

                        loop {
                            let st = next_ref.fetch_add(4096, AtomicOrdering::Relaxed);
                            if st >= total_codes { break; }
                            let en = (st + 4096).min(total_codes);
                            for code1 in st..en {
                                g7_ref.decode_code_blocks(
                                    code1 as u32, ccw, center_first,
                                    &mut b1_enc, &mut b1_inv, &mut b2_enc, &mut b2_inv,
                                );
                                for &invert in &[false, true] {
                                    let mut z_ene = [0usize; ENE_LEN];
                                    if !invert {
                                        for k in 0..ENE_LEN { z_ene[k] = b1_inv[ENE_START + k] as usize; }
                                    } else {
                                        for k in 0..ENE_LEN { z_ene[k] = b1_enc[ENE_START + k] as usize; }
                                    }

                                    // Hoist Block 1 Trans->Sub slots & 2-pair collisions ONCE outside all 92 (job, ai, mode) combos!
                                    for p in 1..=10usize {
                                        let m_row = &MOD_LUT[p];
                                        let mut first = [255u8; 11];
                                        let mut np = 0usize;
                                        for k in 0..ENE_LEN {
                                            let sl = m_row[z_ene[k]];
                                            b1_ts_slots[p][k] = sl;
                                            let f = first[sl as usize];
                                            if f != 255 {
                                                if np == 0 {
                                                    b1_ts_p1[p] = (f, k as u8);
                                                    np = 1;
                                                } else if np == 1 {
                                                    b1_ts_p2[p] = (f, k as u8);
                                                    np = 2;
                                                }
                                            } else {
                                                first[sl as usize] = k as u8;
                                            }
                                        }
                                    }

                                    for j_idx in 0..n_jobs {
                                        let jc = &jobs[j_idx];
                                        for ai in 0..2 {
                                            let ct_i = &jc.ct_aidx[ai];
                                            let cr_i = &jc.crib_aidx[ai];
                                            for mode in 0..2u8 {
                                                let r_lut = &REQ_LUT[mode as usize];
                                                let mut rk_ene = [0u8; ENE_LEN];
                                                for k in 0..ENE_LEN {
                                                    rk_ene[k] = r_lut[cr_i[ENE_START + k] as usize][ct_i[z_ene[k]] as usize];
                                                }
                                                // Sub->Trans p = 1..10 (2-pair reject: 0 vs p AND (1 vs 1+p for p<=9, 2 vs 12 for p=10)!)
                                                for p in 1..=10usize {
                                                    if rk_ene[0] != rk_ene[p] { continue; }
                                                    if rk_ene[1] != rk_ene[1 + if p <= 9 { p } else { 10 }] { continue; }
                                                    let s_row = &st_slots_ref[p];
                                                    let mut ks = [255u8; 10];
                                                    let mut ok = true;
                                                    for k in 0..ENE_LEN {
                                                        let sl = s_row[k] as usize;
                                                        if ks[sl] != 255 && ks[sl] != rk_ene[k] { ok = false; break; }
                                                        ks[sl] = rk_ene[k];
                                                    }
                                                    if ok {
                                                        loc_vec.push((ks, code1 as u32, center_first, j_idx, invert, ai, mode, true, p));
                                                    }
                                                }
                                                // Trans->Sub p = 1..10 (2-pair hoisted reject!)
                                                for p in 1..=10usize {
                                                    let (a1, b1) = b1_ts_p1[p];
                                                    if rk_ene[a1 as usize] != rk_ene[b1 as usize] { continue; }
                                                    let (a2, b2) = b1_ts_p2[p];
                                                    if rk_ene[a2 as usize] != rk_ene[b2 as usize] { continue; }
                                                    let s_row = &b1_ts_slots[p];
                                                    let mut ks = [255u8; 10];
                                                    let mut ok = true;
                                                    for k in 0..ENE_LEN {
                                                        let sl = s_row[k] as usize;
                                                        if ks[sl] != 255 && ks[sl] != rk_ene[k] { ok = false; break; }
                                                        ks[sl] = rk_ene[k];
                                                    }
                                                    if ok {
                                                        loc_vec.push((ks, code1 as u32, center_first, j_idx, invert, ai, mode, false, p));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        store_ref.lock().unwrap().extend(loc_vec);
                    });
                }
            });
        }

        // Organize Block 1 survivors into flat buckets: bucket_id = ((((j_idx*2 + inv)*2 + ai)*2 + mode)*2 + st)*11 + p
        let total_buckets = n_jobs * 2 * 2 * 2 * 2 * 11;
        let mut buckets: Vec<Vec<([u8; 10], u32, bool)>> = vec![Vec::new(); total_buckets];
        let mut active_job_inv: Vec<bool> = vec![false; n_jobs * 2];
        for (ks, c1, cf, j_idx, inv, ai, mode, st, p) in b1_store.into_inner().unwrap() {
            let b_id = (((((j_idx * 2 + (inv as usize)) * 2 + ai) * 2 + (mode as usize)) * 2 + (st as usize)) * 11) + p;
            buckets[b_id].push((ks, c1, cf));
            active_job_inv[j_idx * 2 + (inv as usize)] = true;
        }

        // Stream Block 2 (0..16,777,216; center_first does NOT affect Block 2!) and join against non-empty buckets!
        let next_c2 = AtomicUsize::new(0);
        let total_codes = 1usize << 24;
        thread::scope(|s| {
            for _ in 0..n_threads {
                let next_ref = &next_c2;
                let buckets_ref = &buckets;
                let active_ref = &active_job_inv;
                let accs_ref = &accs;
                let g7_ref = &g7;

                s.spawn(move || {
                    let mut b1_enc = [0u8; 49];
                    let mut b1_inv = [0u8; 49];
                    let mut b2_enc = [0u8; 48];
                    let mut b2_inv = [0u8; 48];

                    let mut loc_sat = vec![[0u64; 11]; n_jobs];
                    let mut loc_top: Vec<Vec<HitRecord>> = vec![Vec::new(); n_jobs];

                    loop {
                        let st = next_ref.fetch_add(4096, AtomicOrdering::Relaxed);
                        if st >= total_codes { break; }
                        let en = (st + 4096).min(total_codes);
                        for code2 in st..en {
                            g7_ref.decode_code_blocks(
                                code2 as u32, ccw, false,
                                &mut b1_enc, &mut b1_inv, &mut b2_enc, &mut b2_inv,
                            );
                            for &invert in &[false, true] {
                                let mut z_bc = [0usize; BC_LEN];
                                if !invert {
                                    for k in 0..BC_LEN { z_bc[k] = 49 + b2_inv[(BC_START + k) - 49] as usize; }
                                } else {
                                    for k in 0..BC_LEN { z_bc[k] = 49 + b2_enc[(BC_START + k) - 49] as usize; }
                                }

                                for j_idx in 0..n_jobs {
                                    if !active_ref[j_idx * 2 + (invert as usize)] { continue; }
                                    let jc = &jobs[j_idx];
                                    for ai in 0..2 {
                                        let ct_i = &jc.ct_aidx[ai];
                                        let cr_i = &jc.crib_aidx[ai];
                                        for mode in 0..2u8 {
                                            let r_lut = &REQ_LUT[mode as usize];
                                            let mut rk_bc = [0u8; BC_LEN];
                                            for k in 0..BC_LEN {
                                                rk_bc[k] = r_lut[cr_i[BC_START + k] as usize][ct_i[z_bc[k]] as usize];
                                            }
                                            let base_b = ((((j_idx * 2 + (invert as usize)) * 2 + ai) * 2 + (mode as usize)) * 2);

                                            // Sub->Trans p = 1..10
                                            for p in 1..=10usize {
                                                let b_vec = &buckets_ref[(base_b + 1) * 11 + p];
                                                if b_vec.is_empty() { continue; }
                                                if rk_bc[0] != rk_bc[p] { continue; }
                                                if p <= 9 && rk_bc[1] != rk_bc[1 + p] { continue; }
                                                let mut ks2 = [255u8; 10];
                                                let mut ok = true;
                                                for k in 0..BC_LEN {
                                                    let sl = MOD_LUT[p][BC_START + k] as usize;
                                                    if ks2[sl] != 255 && ks2[sl] != rk_bc[k] { ok = false; break; }
                                                    ks2[sl] = rk_bc[k];
                                                }
                                                if !ok { continue; }
                                                for &(ref ks1, c1, cf) in b_vec {
                                                    if ks1[0..p] == ks2[0..p] {
                                                        loc_sat[j_idx][p] += 1;
                                                        if loc_sat[j_idx][p] <= 64 {
                                                            let enc_v = build_7x7x2_enc_vec(g7_ref, c1, code2 as u32, ccw, cf);
                                                            let ctag = if cf { "cFirst" } else { "cLast" };
                                                            let dtag = if !invert { "fwd" } else { "inv" };
                                                            let mtag = if mode == 0 { "Vig" } else { "Beau" };
                                                            let bpt = decrypt_with_enc_perm(&enc_v, invert, true, ct_i, &alphas[ai], mode, p, &ks1[0..p]);
                                                            let bll = lm.score_unknown_73(&bpt);
                                                            let mut ch24 = code12_to_vec(c1);
                                                            ch24.extend(code12_to_vec(code2 as u32));
                                                            push_top(&mut loc_top[j_idx], HitRecord {
                                                                part: "PartB_7x7x2_independent",
                                                                desc: format!("7x7x2_ind/{}/{}/{}/{}/{}/Sub->Trans/p={}", rtag, ctag, dtag, alphas[ai].name, mtag, p),
                                                                p,
                                                                unk_ll: bll,
                                                                unk_ioc: unknown_ioc(&bpt),
                                                                ene_hits: 13,
                                                                bc_hits: 11,
                                                                choices: ch24,
                                                                key: ks1[0..p].to_vec(),
                                                                pt: bpt,
                                                            }, 8);
                                                        }
                                                    }
                                                }
                                            }

                                            // Trans->Sub p = 1..10
                                            for p in 1..=10usize {
                                                let b_vec = &buckets_ref[base_b * 11 + p];
                                                if b_vec.is_empty() { continue; }
                                                let mut ks2 = [255u8; 10];
                                                let mut ok = true;
                                                for k in 0..BC_LEN {
                                                    let sl = MOD_LUT[p][z_bc[k]] as usize;
                                                    if ks2[sl] != 255 && ks2[sl] != rk_bc[k] { ok = false; break; }
                                                    ks2[sl] = rk_bc[k];
                                                }
                                                if !ok { continue; }
                                                for &(ref ks1, c1, cf) in b_vec {
                                                    let mut merged = [255u8; 10];
                                                    let mut compat = true;
                                                    for sl in 0..p {
                                                        if ks1[sl] != 255 && ks2[sl] != 255 && ks1[sl] != ks2[sl] {
                                                            compat = false;
                                                            break;
                                                        }
                                                        merged[sl] = if ks1[sl] != 255 { ks1[sl] } else { ks2[sl] };
                                                    }
                                                    if compat {
                                                        loc_sat[j_idx][p] += 1;
                                                        if loc_sat[j_idx][p] <= 64 {
                                                            let enc_v = build_7x7x2_enc_vec(g7_ref, c1, code2 as u32, ccw, cf);
                                                            let ctag = if cf { "cFirst" } else { "cLast" };
                                                            let dtag = if !invert { "fwd" } else { "inv" };
                                                            let mtag = if mode == 0 { "Vig" } else { "Beau" };
                                                            let (bk, bpt, bll) = fill_free_slots_fleissner(
                                                                &merged[0..p], p,
                                                                &|ksl| decrypt_with_enc_perm(&enc_v, invert, false, ct_i, &alphas[ai], mode, p, ksl),
                                                                lm,
                                                            );
                                                            let mut ch24 = code12_to_vec(c1);
                                                            ch24.extend(code12_to_vec(code2 as u32));
                                                            push_top(&mut loc_top[j_idx], HitRecord {
                                                                part: "PartB_7x7x2_independent",
                                                                desc: format!("7x7x2_ind/{}/{}/{}/{}/{}/Trans->Sub/p={}", rtag, ctag, dtag, alphas[ai].name, mtag, p),
                                                                p,
                                                                unk_ll: bll,
                                                                unk_ioc: unknown_ioc(&bpt),
                                                                ene_hits: 13,
                                                                bc_hits: 11,
                                                                choices: ch24,
                                                                key: bk,
                                                                pt: bpt,
                                                            }, 8);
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

                    for j_idx in 0..n_jobs {
                        let mut g = accs_ref[j_idx].lock().unwrap();
                        for p in 1..=10 { g.part_b_sat_by_p[p] += loc_sat[j_idx][p]; }
                        for h in loc_top[j_idx].drain(..) {
                            push_top(&mut g.part_b_top, h, 8);
                        }
                    }
                });
            }
        });
    }
    println!("  [Rust] Part B (7x7x2 Independent, 4^24 = 2.815e14 grilles x p=1..10 across {} jobs) done in {:.2}s", n_jobs, t_pb.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 3: PART C — 10x10 Turning Grille (4^25 = 1.126e15 grilles)
    // ========================================================================
    let t_pc = Instant::now();
    let geom10 = EvenGrilleGeom::new(10);
    let plan10_cw = HotColdInvPlan::build(&geom10, 21, 36, 63, 76, false);
    let plan10_ccw = HotColdInvPlan::build(&geom10, 21, 36, 63, 76, true);

    // Pre-generate all arbitrary keys for p = 1..4 (475,254 keys)
    let mut arb_keys_p1_4: Vec<(usize, [u8; 4])> = Vec::with_capacity(475_254);
    for v0 in 0..26u8 { arb_keys_p1_4.push((1, [v0, 0, 0, 0])); }
    for v0 in 0..26u8 {
        for v1 in 0..26u8 { arb_keys_p1_4.push((2, [v0, v1, 0, 0])); }
    }
    for v0 in 0..26u8 {
        for v1 in 0..26u8 {
            for v2 in 0..26u8 { arb_keys_p1_4.push((3, [v0, v1, v2, 0])); }
        }
    }
    for v0 in 0..26u8 {
        for v1 in 0..26u8 {
            for v2 in 0..26u8 {
                for v3 in 0..26u8 { arb_keys_p1_4.push((4, [v0, v1, v2, v3])); }
            }
        }
    }

    // Build task list for Part C across (job_idx, ccw, pad_start, ai, mode, st_order)
    let mut tasks_c = Vec::new();
    for j_idx in 0..n_jobs {
        for &ccw in &[false, true] {
            for &pad_start in &[false, true] {
                for ai in 0..2 {
                    for mode in 0..2u8 {
                        for &st_order in &[true, false] {
                            tasks_c.push((j_idx, ccw, pad_start, ai, mode, st_order));
                        }
                    }
                }
            }
        }
    }

    let next_tc = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_tc;
            let tasks_ref = &tasks_c;
            let accs_ref = &accs;
            let geom_ref = &geom10;
            let p_cw_ref = &plan10_cw;
            let p_ccw_ref = &plan10_ccw;
            let arb_ref = &arb_keys_p1_4;

            s.spawn(move || {
                let mut out_ch = Vec::new();
                let mut inv_hits = Vec::new();

                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= tasks_ref.len() { break; }
                    let (j_idx, ccw, pad_start, ai, mode, st_order) = tasks_ref[tid];
                    let jc = &jobs[j_idx];
                    let ct_i = &jc.ct_aidx[ai];
                    let cr_i = &jc.crib_aidx[ai];
                    let alpha = &alphas[ai];

                    let rtag = if ccw { "CCW" } else { "CW" };
                    let ptag = if pad_start { "padStart" } else { "padEnd" };
                    let mtag = if mode == 0 { "Vig" } else { "Beau" };
                    let otag = if st_order { "Sub->Trans" } else { "Trans->Sub" };
                    let plan = if ccw { p_ccw_ref } else { p_cw_ref };

                    let mut loc_arb = [0u64; 6];
                    let mut loc_kw = 0u64;
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    // 1. C1_fwd: Arbitrary keys p = 1..4 in fwd direction
                    for &(p, ref ka) in arb_ref.iter() {
                        out_ch.clear();
                        check_fixed_key_even_fwd(
                            geom_ref, ccw, pad_start, st_order, mode, p, &ka[0..p], ct_i, cr_i, &mut out_ch,
                        );
                        for ch_v in &out_ch {
                            loc_arb[p] += 1;
                            if loc_arb[p] <= 32 {
                                let enc_v = geom_ref.build_enc_perm(ch_v, ccw, pad_start);
                                let bpt = decrypt_with_enc_perm(&enc_v, false, st_order, ct_i, alpha, mode, p, &ka[0..p]);
                                let bll = lm.score_unknown_73(&bpt);
                                push_top(&mut loc_top, HitRecord {
                                    part: "PartC1_10x10_arb_key",
                                    desc: format!("10x10/{}/{}/fwd/{}/{}/{}/p={}", rtag, ptag, alpha.name, mtag, otag, p),
                                    p,
                                    unk_ll: bll,
                                    unk_ioc: unknown_ioc(&bpt),
                                    ene_hits: 13,
                                    bc_hits: 11,
                                    choices: ch_v.clone(),
                                    key: ka[0..p].to_vec(),
                                    pt: bpt,
                                }, 8);
                            }
                        }
                    }

                    // 2. C1_inv: Arbitrary keys p = 1..5 in inv direction (identical across K4, all positives, and all shuffles)
                    for p in 1..=5usize {
                        inv_hits.clear();
                        plan.solve_inv(geom_ref, pad_start, st_order, mode, p, None, ct_i, cr_i, &mut inv_hits);
                        for &(ref ka, ref ch_v) in &inv_hits {
                            loc_arb[p] += 1;
                            if loc_arb[p] <= 32 {
                                let enc_v = geom_ref.build_enc_perm(ch_v, ccw, pad_start);
                                let (bk, bpt, bll) = fill_free_slots_fleissner(
                                    &ka[0..p], p,
                                    &|ksl| decrypt_with_enc_perm(&enc_v, true, st_order, ct_i, alpha, mode, p, ksl),
                                    lm,
                                );
                                push_top(&mut loc_top, HitRecord {
                                    part: "PartC1_10x10_arb_key",
                                    desc: format!("10x10/{}/{}/inv/{}/{}/{}/p={}", rtag, ptag, alpha.name, mtag, otag, p),
                                    p,
                                    unk_ll: bll,
                                    unk_ioc: unknown_ioc(&bpt),
                                    ene_hits: 13,
                                    bc_hits: 11,
                                    choices: ch_v.clone(),
                                    key: bk,
                                    pt: bpt,
                                }, 8);
                            }
                        }
                    }

                    // 3. C2: All 96 Documented Keywords (p = 3..20) in BOTH fwd & inv (including Variant negation!)
                    // Build flat list of <= 192 keyword schedules so `inv` runs in ONE 256-bit register-batched pass!
                    let mut kw_entries: Vec<(&str, &str, Vec<u8>, Vec<u8>)> = Vec::with_capacity(kw_words.len() * 2);
                    for (wname, wbytes) in kw_words {
                        let p = wbytes.len();
                        let mut k_pos = Vec::with_capacity(p);
                        let mut k_neg = Vec::with_capacity(p);
                        for idx_w in 0..p {
                            let kv = alpha.to_idx[wbytes[idx_w] as usize];
                            k_pos.push(kv);
                            k_neg.push((26 - kv) % 26);
                        }
                        if mode == 0 {
                            kw_entries.push((wname.as_str(), "Vig", k_pos.clone(), k_pos.clone()));
                            kw_entries.push((wname.as_str(), "Var", k_neg, k_pos));
                        } else {
                            kw_entries.push((wname.as_str(), "Beau", k_pos.clone(), k_pos));
                        }
                    }

                    // C2 fwd (85.4 nodes/key)
                    for (wname, vlabel, kslice, rep_key) in &kw_entries {
                        let p = kslice.len();
                        out_ch.clear();
                        check_fixed_key_even_fwd(
                            geom_ref, ccw, pad_start, st_order, mode, p, kslice, ct_i, cr_i, &mut out_ch,
                        );
                        for ch_v in &out_ch {
                            loc_kw += 1;
                            let enc_v = geom_ref.build_enc_perm(ch_v, ccw, pad_start);
                            let bpt = decrypt_with_enc_perm(&enc_v, false, st_order, ct_i, alpha, mode, p, kslice);
                            let bll = lm.score_unknown_73(&bpt);
                            push_top(&mut loc_top, HitRecord {
                                part: "PartC2_10x10_doc_kw",
                                desc: format!("10x10/{}/{}/fwd/{}/{}/{}/kw={}", rtag, ptag, alpha.name, vlabel, otag, wname),
                                p,
                                unk_ll: bll,
                                unk_ioc: unknown_ioc(&bpt),
                                ene_hits: 13,
                                bc_hits: 11,
                                choices: ch_v.clone(),
                                key: rep_key.clone(),
                                pt: bpt,
                            }, 8);
                        }
                    }

                    // C2 inv (SINGLE 256-bit register-batched pass across all <= 192 keyword schedules!)
                    let kw_refs: Vec<&[u8]> = kw_entries.iter().map(|e| e.2.as_slice()).collect();
                    let mut mhits = Vec::new();
                    plan.solve_inv_multi_fixed_keys(geom_ref, pad_start, st_order, mode, &kw_refs, ct_i, cr_i, &mut mhits);
                    for (wi, ch_v) in mhits {
                        let (wname, vlabel, ref kslice, ref rep_key) = kw_entries[wi];
                        let p = kslice.len();
                        loc_kw += 1;
                        let enc_v = geom_ref.build_enc_perm(&ch_v, ccw, pad_start);
                        let bpt = decrypt_with_enc_perm(&enc_v, true, st_order, ct_i, alpha, mode, p, kslice);
                        let bll = lm.score_unknown_73(&bpt);
                        push_top(&mut loc_top, HitRecord {
                            part: "PartC2_10x10_doc_kw",
                            desc: format!("10x10/{}/{}/inv/{}/{}/{}/kw={}", rtag, ptag, alpha.name, vlabel, otag, wname),
                            p,
                            unk_ll: bll,
                            unk_ioc: unknown_ioc(&bpt),
                            ene_hits: 13,
                            bc_hits: 11,
                            choices: ch_v,
                            key: rep_key.clone(),
                            pt: bpt,
                        }, 8);
                    }

                    let mut g = accs_ref[j_idx].lock().unwrap();
                    for p in 1..=5 { g.part_c_arb_sat_by_p[p] += loc_arb[p]; }
                    g.part_c_kw_sat += loc_kw;
                    for h in loc_top { push_top(&mut g.part_c_top, h, 8); }
                }
            });
        }
    });
    println!("  [Rust] Part C (10x10, 4^25 = 1.126e15 grilles across {} jobs) done in {:.2}s", n_jobs, t_pc.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    accs.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

fn fmt_u64_slice(s: &[u64]) -> String {
    let v: Vec<String> = s.iter().map(|x| x.to_string()).collect();
    format!("[{}]", v.join(","))
}

fn fmt_opt_hit(h: &Option<HitRecord>) -> String {
    match h {
        None => "null".to_string(),
        Some(r) => r.to_json(),
    }
}

fn fmt_hit_vec(v: &[HitRecord]) -> String {
    let items: Vec<String> = v.iter().map(|r| r.to_json()).collect();
    format!("[{}]", items.join(","))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut kw_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--keywords" => { kw_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t_ora = Instant::now();
    let oracle_checks = run_mini_6x6_fleissner_oracle();
    println!(
        "  [Rust] Miniature 6x6 Fleissner (4^9 = 262,144 grilles x 676 keys = 177.2M states/cond) oracles PASS ({}/{} in {:.3}s)",
        oracle_checks, oracle_checks, t_ora.elapsed().as_secs_f64()
    );

    let alphas = [
        AlphaMap::new("STD", STD_ALPHA),
        AlphaMap::new("KRYPTOS", KRY_ALPHA),
    ];
    let lm = BigramLm::load(&lm_path);

    let mut kw_words: Vec<(String, Vec<u8>)> = Vec::new();
    for line in BufReader::new(File::open(&kw_path).unwrap()).lines() {
        let l = line.unwrap();
        let w = l.trim();
        if w.is_empty() { continue; }
        let b: Vec<u8> = w.bytes().map(|c| c - b'A').collect();
        kw_words.push((w.to_string(), b));
    }

    let mut jobs = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 3);
        let id = parts[0].to_string();
        let ct_s = parts[1];
        assert_eq!(ct_s.len(), N);
        let mut ct = [0u8; N];
        for (k, b) in ct_s.bytes().enumerate() { ct[k] = b - b'A'; }
        let do_hold = parts[2] == "1";

        let mut ct_aidx = [[0u8; N]; 2];
        let mut crib_aidx = [[255u8; N]; 2];
        for ai in 0..2 {
            for z in 0..N { ct_aidx[ai][z] = alphas[ai].to_idx[ct[z] as usize]; }
            for k in 0..ENE_LEN { crib_aidx[ai][ENE_START + k] = alphas[ai].to_idx[ENE_PT[k] as usize]; }
            for k in 0..BC_LEN { crib_aidx[ai][BC_START + k] = alphas[ai].to_idx[BC_PT[k] as usize]; }
        }
        jobs.push(JobCtx { id, do_holdout: do_hold, ct_aidx, crib_aidx });
    }

    let t_all = Instant::now();
    let results = run_all_jobs(&jobs, &kw_words, &alphas, &lm, n_threads);
    for (j_idx, acc) in results.iter().enumerate() {
        let pa: u64 = acc.part_a_sat_by_p[1..=15].iter().sum();
        let pb: u64 = acc.part_b_sat_by_p[1..=10].iter().sum();
        let pc1: u64 = acc.part_c_arb_sat_by_p[1..=5].iter().sum();
        println!(
            "  [Rust] [{:02}/{}] {:28} | PartA={} (hold={}) PartB={} PartC1(arb)={} PartC2(kw96)={}",
            j_idx + 1, jobs.len(), jobs[j_idx].id,
            pa, acc.part_a_hold_sat, pb, pc1, acc.part_c_kw_sat
        );
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", oracle_checks).unwrap();
    writeln!(out, "  \"n_keywords\": {},", kw_words.len()).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, acc) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"part_a_sat_by_p\":{},\"part_a_hold_sat\":{},\"part_a_hold_best\":{},\"part_a_top\":{},\"part_b_sat_by_p\":{},\"part_b_top\":{},\"part_c_arb_sat_by_p\":{},\"part_c_kw_sat\":{},\"part_c_top\":{}}}{}",
            jobs[i].id,
            fmt_u64_slice(&acc.part_a_sat_by_p[1..=15]),
            acc.part_a_hold_sat,
            fmt_opt_hit(&acc.part_a_hold_best),
            fmt_hit_vec(&acc.part_a_top),
            fmt_u64_slice(&acc.part_b_sat_by_p[1..=10]),
            fmt_hit_vec(&acc.part_b_top),
            fmt_u64_slice(&acc.part_c_arb_sat_by_p[1..=5]),
            acc.part_c_kw_sat,
            fmt_hit_vec(&acc.part_c_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
