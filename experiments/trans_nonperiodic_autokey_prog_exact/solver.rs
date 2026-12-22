//! H295: Exact zero-false-negative verification of Transposition x Non-Periodic Substitution
//! (Progressive Key & Plaintext/Ciphertext Autokey), closing H38 (heuristic SA) and complementing H106:
//!
//!   - Part A: 105,982-route classical transposition bank x Progressive Key (p = 1..15, delta = 1..25):
//!             * A1 BlockProg (H38 formula): K_i = (K_{i % p} + delta * floor(i / p)) mod 26
//!               + Blind Holdout track (BC-only p = 1..4, delta = 1..25 -> rank by unk_ll -> score ENE)
//!             * A2 LinearProg: K_i = (K_{i % p} + delta * i) mod 26
//!             across {Sub->Trans, Trans->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var}
//!             using O(1) 25-bit VALID_DELTAS algebraic collision bitmask solving!
//!   - Part B: 105,982-route classical transposition bank x Autokey (L = 1..15, all 26^L primers):
//!             * B1 PT-Autokey (substitution-input feedback, up to 26^15 = 1.68e21 primers)
//!             * B2 CT-Autokey (substitution-output feedback, up to 26^15 primers)
//!             across {Sub->Trans, Trans->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var}
//!   - Part C: Wide Single Columnar w = 9..14 (all w! permutations up to 14! = 87,178,291,200)
//!             x {fwd, inv} x {STD, KRYPTOS} x {Vig, Beau, Var}:
//!             * C1 (closing H38 Family B): BlockProg (p = 1..12, delta = 1..25) x {Sub->Trans, Trans->Sub}
//!             * C2: Trans->Sub x {PT-Autokey, CT-Autokey} (L = 1..12, all 26^L primers)
//!
//! Verified at startup by an exhaustive miniature N = 19, w = 5 (all 5! = 120 perms x {fwd, inv}
//! x 26^2 = 676 keys/primers) brute-force oracle across all 4 cipher mechanisms x 3 modes x 2 orders.

use std::cmp::Ordering;
use std::collections::HashSet;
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

const U24: [usize; 24] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
];

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

// 3-mode tables: 0 = Vig (C = P + K), 1 = Beau (C = K - P), 2 = Var (C = P - K)
const fn build_enc3_lut() -> [[[u8; 26]; 26]; 3] {
    let mut t = [[[0u8; 26]; 26]; 3];
    let mut p = 0usize;
    while p < 26 {
        let mut k = 0usize;
        while k < 26 {
            t[0][p][k] = ((p + k) % 26) as u8;
            t[1][p][k] = ((k + 26 - p) % 26) as u8;
            t[2][p][k] = ((p + 26 - k) % 26) as u8;
            k += 1;
        }
        p += 1;
    }
    t
}

const fn build_dec3_lut() -> [[[u8; 26]; 26]; 3] {
    let mut t = [[[0u8; 26]; 26]; 3];
    let mut c = 0usize;
    while c < 26 {
        let mut k = 0usize;
        while k < 26 {
            t[0][c][k] = ((c + 26 - k) % 26) as u8;
            t[1][c][k] = ((k + 26 - c) % 26) as u8;
            t[2][c][k] = ((c + k) % 26) as u8;
            k += 1;
        }
        c += 1;
    }
    t
}

const fn build_req3_lut() -> [[[u8; 26]; 26]; 3] {
    let mut t = [[[0u8; 26]; 26]; 3];
    let mut p = 0usize;
    while p < 26 {
        let mut c = 0usize;
        while c < 26 {
            t[0][p][c] = ((c + 26 - p) % 26) as u8;
            t[1][p][c] = ((c + p) % 26) as u8;
            t[2][p][c] = ((p + 26 - c) % 26) as u8;
            c += 1;
        }
        p += 1;
    }
    t
}

const fn build_mod_lut() -> [[u8; 100]; 16] {
    let mut t = [[0u8; 100]; 16];
    let mut p = 1usize;
    while p <= 15 {
        let mut x = 0usize;
        while x < 100 {
            t[p][x] = (x % p) as u8;
            x += 1;
        }
        p += 1;
    }
    t
}

const fn build_div_lut() -> [[u8; 100]; 16] {
    let mut t = [[0u8; 100]; 16];
    let mut p = 1usize;
    while p <= 15 {
        let mut x = 0usize;
        while x < 100 {
            t[p][x] = (x / p) as u8;
            x += 1;
        }
        p += 1;
    }
    t
}

/// VALID_DELTAS[dm][drk]: bit `d` (for d in 1..=25) is 1 iff `(d * dm) % 26 == drk`!
const fn build_valid_deltas() -> [[u32; 26]; 26] {
    let mut t = [[0u32; 26]; 26];
    let mut dm = 0usize;
    while dm < 26 {
        let mut d = 1usize;
        while d <= 25 {
            let drk = (d * dm) % 26;
            t[dm][drk] |= 1u32 << d;
            d += 1;
        }
        dm += 1;
    }
    t
}

const ENC3_LUT: [[[u8; 26]; 26]; 3] = build_enc3_lut();
const DEC3_LUT: [[[u8; 26]; 26]; 3] = build_dec3_lut();
const REQ3_LUT: [[[u8; 26]; 26]; 3] = build_req3_lut();
const MOD_LUT: [[u8; 100]; 16] = build_mod_lut();
const DIV_LUT: [[u8; 100]; 16] = build_div_lut();
const VALID_DELTAS: [[u32; 26]; 26] = build_valid_deltas();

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
    param: usize, // p or L
    delta: usize, // 1..25 for Prog, 0 for Autokey
    route_id: i32, // >= 0 for bank route index, -1 for wide columnar
    col_perm: Vec<usize>,
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    key: Vec<u8>,
    pt: [u8; N],
}

impl HitRecord {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.param.cmp(&self.param))
            .then_with(|| other.desc.cmp(&self.desc))
    }

    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        let cps: Vec<String> = self.col_perm.iter().map(|v| v.to_string()).collect();
        let ks: Vec<String> = self.key.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"param\":{},\"delta\":{},\"route_id\":{},\"col_perm\":[{}],\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"key\":[{}],\"pt\":\"{}\"}}",
            self.part, self.desc, self.param, self.delta, self.route_id,
            cps.join(","), self.unk_ll, self.unk_ioc, self.ene_hits, self.bc_hits,
            ks.join(","), pt_s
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

fn fill_free_slots_97(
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
// Exact Decryption & PT-Autokey Algebraic Unfolding Helpers (General Length n_len)
// ============================================================================

/// Compute PT-Autokey base sequence `u0[0..n_len]` from substitution output `sub_out[0..n_len]`:
///   u0[i] = dec(sub_out[i], 0) for i < l
///   u0[i] = dec(sub_out[i], u0[i - l]) for i >= l
/// Then for every i = m * l + r:
///   - mode3 == 0 (Vig): sub_in[i] = (u0[i] - primer[r]) mod 26 if m is even, (u0[i] + primer[r]) mod 26 if m is odd!
///   - mode3 == 1 (Beau) or 2 (Var): sub_in[i] = (u0[i] + primer[r]) mod 26 ALWAYS!
#[inline]
fn build_pt_autokey_u0(sub_out: &[u8], n_len: usize, mode3: usize, l: usize, u0: &mut [u8]) {
    let d_lut = &DEC3_LUT[mode3];
    for i in 0..l {
        u0[i] = d_lut[sub_out[i] as usize][0];
    }
    for i in l..n_len {
        u0[i] = d_lut[sub_out[i] as usize][u0[i - l] as usize];
    }
}

#[inline(always)]
fn req_primer_from_u0(u0_val: u8, target_in: u8, mode3: usize, block_m: u8) -> u8 {
    if mode3 == 0 && (block_m & 1) == 0 {
        (u0_val + 26 - target_in) % 26
    } else {
        (target_in + 26 - u0_val) % 26
    }
}

fn decrypt_prog_97(
    route: &[u8; N], // route[u] = z
    sub_then_trans: bool,
    is_linear: bool,
    ct_idx: &[u8; N],
    alpha: &AlphaMap,
    mode3: usize,
    p: usize,
    delta: usize,
    key: &[u8],
) -> [u8; N] {
    let d_lut = &DEC3_LUT[mode3];
    let mut pt = [0u8; N];
    for u in 0..N {
        let z = route[u] as usize;
        let pos = if sub_then_trans { u } else { z };
        let mult = if is_linear { pos } else { pos / p };
        let kv = ((key[pos % p] as usize) + delta * mult) % 26;
        let pi = d_lut[ct_idx[z] as usize][kv];
        pt[u] = alpha.to_char[pi as usize];
    }
    pt
}

fn decrypt_autokey_97(
    route: &[u8; N], // route[u] = z
    sub_then_trans: bool,
    is_ct_ak: bool,
    ct_idx: &[u8; N],
    alpha: &AlphaMap,
    mode3: usize,
    l: usize,
    primer: &[u8],
) -> [u8; N] {
    let d_lut = &DEC3_LUT[mode3];
    let mut pt = [0u8; N];
    if sub_then_trans {
        let mut mid = [0u8; N];
        for u in 0..N { mid[u] = ct_idx[route[u] as usize]; }
        let mut p_idx = [0u8; N];
        for u in 0..N {
            let kv = if u < l {
                primer[u]
            } else if is_ct_ak {
                mid[u - l]
            } else {
                p_idx[u - l]
            };
            p_idx[u] = d_lut[mid[u] as usize][kv as usize];
            pt[u] = alpha.to_char[p_idx[u] as usize];
        }
    } else {
        let mut mid = [0u8; N];
        for z in 0..N {
            let kv = if z < l {
                primer[z]
            } else if is_ct_ak {
                ct_idx[z - l]
            } else {
                mid[z - l]
            };
            mid[z] = d_lut[ct_idx[z] as usize][kv as usize];
        }
        for u in 0..N {
            pt[u] = alpha.to_char[mid[route[u] as usize] as usize];
        }
    }
    pt
}

/// Build `route[u] = z` for single columnar width `w`, reading order `col_order[0..w]` (`rank -> col`),
/// in `fwd` (`invert = false`: write PT row-by-row, read CT col-by-col in `col_order`) or
/// `inv` (`invert = true`: inverse bijection, write CT col-by-col in `col_order`, read PT row-by-row).
fn build_columnar_route(n_len: usize, w: usize, col_order: &[usize], invert: bool, out_route: &mut [u8]) {
    let q = n_len / w;
    let rem = n_len % w;
    let mut off_of_col = [0usize; 20];
    let mut cur = 0usize;
    for &c in col_order {
        off_of_col[c] = cur;
        cur += q + if c < rem { 1 } else { 0 };
    }
    if !invert {
        for u in 0..n_len {
            let z = off_of_col[u % w] + (u / w);
            out_route[u] = z as u8;
        }
    } else {
        for z in 0..n_len {
            let u = off_of_col[z % w] + (z / w);
            out_route[u] = z as u8;
        }
    }
}

// ============================================================================
// Exact Solvers on a Fixed Route (for 105,982-Route Bank & Brute-Force Oracles)
// ============================================================================

struct RouteCribPlan {
    n_cribs: usize,
    u_list: Vec<usize>,
    // For Sub->Trans: st_slots[p][idx], st_block_m[p][idx], st_lin_m[idx], and up to 3 collision pairs per p!
    st_slots: [[u8; 24]; 16],
    st_div: [[u8; 24]; 16],
    st_lin_mod26: [u8; 24],
    st_pairs: [Vec<(u8, u8)>; 16],
}

impl RouteCribPlan {
    fn build(u_list: &[usize]) -> Self {
        let n_cribs = u_list.len();
        let mut st_slots = [[0u8; 24]; 16];
        let mut st_div = [[0u8; 24]; 16];
        let mut st_lin_mod26 = [0u8; 24];
        for (i, &u) in u_list.iter().enumerate() {
            st_lin_mod26[i] = (u % 26) as u8;
        }
        let mut st_pairs: [Vec<(u8, u8)>; 16] = Default::default();
        for p in 1..=15usize {
            let mut first = [255u8; 16];
            for (i, &u) in u_list.iter().enumerate() {
                let sl = MOD_LUT[p][u];
                st_slots[p][i] = sl;
                st_div[p][i] = DIV_LUT[p][u];
                if first[sl as usize] != 255 {
                    if st_pairs[p].len() < 3 {
                        st_pairs[p].push((first[sl as usize], i as u8));
                    }
                } else {
                    first[sl as usize] = i as u8;
                }
            }
        }
        Self {
            n_cribs,
            u_list: u_list.to_vec(),
            st_slots,
            st_div,
            st_lin_mod26,
            st_pairs,
        }
    }
}

/// Exact Progressive-Key check on fixed `z_cribs[0..n_cribs]` using O(1) `VALID_DELTAS` bitmask!
/// Covers mode2 in {0 (Vig, which also covers Var via delta' = 26 - delta!), 1 (Beau)}.
#[inline]
#[allow(clippy::too_many_arguments)]
fn check_prog_on_zcribs(
    n_cribs: usize,
    slots: &[u8; 24],
    mult_mod26: &[u8; 24],
    pairs: &[(u8, u8)],
    base_rk: &[u8; 24],
    p: usize,
    out_hits: &mut Vec<(usize /* delta 1..=25 */, [u8; 16])>,
) {
    let mut dmask: u32 = 0x03FF_FFFE; // bits 1..=25
    for &(a_u8, b_u8) in pairs {
        let a = a_u8 as usize;
        let b = b_u8 as usize;
        let dm = ((mult_mod26[b] as usize) + 26 - (mult_mod26[a] as usize)) % 26;
        let drk = ((base_rk[b] as usize) + 26 - (base_rk[a] as usize)) % 26;
        dmask &= VALID_DELTAS[dm][drk];
        if dmask == 0 {
            return;
        }
    }

    while dmask != 0 {
        let delta = dmask.trailing_zeros() as usize;
        dmask &= dmask - 1;
        let mut ks = [255u8; 16];
        let mut ok = true;
        for idx in 0..n_cribs {
            let sl = slots[idx] as usize;
            let sh = (delta * (mult_mod26[idx] as usize)) % 26;
            let kv = ((base_rk[idx] as usize) + 26 - sh) % 26 as usize;
            if ks[sl] != 255 {
                if ks[sl] != kv as u8 {
                    ok = false;
                    break;
                }
            } else {
                ks[sl] = kv as u8;
            }
        }
        if ok {
            let _ = p;
            out_hits.push((delta, ks));
        }
    }
}

// ============================================================================
// Part C: Wide Single Columnar (w = 9..14, all w! up to 14! = 87.2B, fwd & inv)
// ============================================================================

struct WideColPlan {
    w: usize,
    n_len: usize,
    q: usize,
    rem: usize,
    col_len: [usize; 16],
    // For fwd direction: cribs in each column c (row, u_pos, crib_idx24)
    col_cribs: [Vec<(usize, usize, usize)>; 16],
    // Reachable offsets for any column c (`off = r * q + a`):
    valid_col_offs: [Vec<(usize, usize, usize)>; 16], // (off, a_long_before, b_short_before)
}

impl WideColPlan {
    fn build(n_len: usize, w: usize, u_cribs: &[usize]) -> Self {
        let q = n_len / w;
        let rem = n_len % w;
        let mut col_len = [0usize; 16];
        for c in 0..w {
            col_len[c] = q + if c < rem { 1 } else { 0 };
        }
        let mut col_cribs: [Vec<(usize, usize, usize)>; 16] = Default::default();
        for (cidx, &u) in u_cribs.iter().enumerate() {
            col_cribs[u % w].push((u / w, u, cidx));
        }

        let mut valid_col_offs: [Vec<(usize, usize, usize)>; 16] = Default::default();
        for c in 0..w {
            let max_long = rem - if c < rem { 1 } else { 0 };
            let max_short = (w - rem) - if c >= rem { 1 } else { 0 };
            let mut offs = Vec::new();
            for a in 0..=max_long {
                for b in 0..=max_short {
                    offs.push((a * (q + 1) + b * q, a, b));
                }
            }
            offs.sort_unstable_by_key(|x| x.0);
            offs.dedup_by_key(|x| x.0);
            valid_col_offs[c] = offs;
        }

        Self { w, n_len, q, rem, col_len, col_cribs, valid_col_offs }
    }

    /// Reconstruct a concrete `col_order[0..w]` witness from placed `(off, col_id)` pairs!
    fn reconstruct_order_from_placed(&self, placed: &[(usize, usize)]) -> Option<Vec<usize>> {
        let mut sorted_p = placed.to_vec();
        sorted_p.sort_unstable_by_key(|x| x.0);
        let mut used = [false; 16];
        for &(_, c) in &sorted_p { used[c] = true; }
        let mut rem_long: Vec<usize> = (0..self.rem).filter(|&c| !used[c]).collect();
        let mut rem_short: Vec<usize> = (self.rem..self.w).filter(|&c| !used[c]).collect();

        let mut order = Vec::with_capacity(self.w);
        let mut cur_off = 0usize;

        let fill_gap = |mut gap: usize, rl: &mut Vec<usize>, rs: &mut Vec<usize>, ord: &mut Vec<usize>| -> bool {
            // Find `(a, b)` with `a <= rl.len()`, `b <= rs.len()`, `a*(q+1) + b*q == gap`
            let mut found = None;
            for a in 0..=rl.len() {
                let sub = a * (self.q + 1);
                if sub > gap { break; }
                let rem_g = gap - sub;
                if rem_g % self.q == 0 {
                    let b = rem_g / self.q;
                    if b <= rs.len() {
                        found = Some((a, b));
                        break;
                    }
                }
            }
            if let Some((a, b)) = found {
                for _ in 0..a { ord.push(rl.pop().unwrap()); }
                for _ in 0..b { ord.push(rs.pop().unwrap()); }
                gap -= a * (self.q + 1) + b * self.q;
                debug_assert_eq!(gap, 0);
                true
            } else {
                false
            }
        };

        for &(off, cid) in &sorted_p {
            if off < cur_off { return None; }
            if !fill_gap(off - cur_off, &mut rem_long, &mut rem_short, &mut order) {
                return None;
            }
            order.push(cid);
            cur_off = off + self.col_len[cid];
        }
        if !fill_gap(self.n_len - cur_off, &mut rem_long, &mut rem_short, &mut order) {
            return None;
        }
        assert_eq!(order.len(), self.w);
        Some(order)
    }

    /// Solve `fwd` Wide Columnar + `Sub->Trans` Periodic-on-Effective-Crib (`CT[z]` vs `eff_crib[cidx]`, slot `u % p`)
    /// using Collision-Maximizing Column Ordering!
    fn solve_fwd_sub_trans_eff(
        &self,
        mode2: usize,
        p: usize,
        ct_idx: &[u8],
        eff_crib: &[u8], // length u_cribs.len()
        out_hits: &mut Vec<([u8; 16], Vec<usize>)>,
    ) {
        // Order crib-bearing columns to maximize residue collisions on `u % p`!
        let mut active_cols: Vec<usize> = (0..self.w).filter(|&c| !self.col_cribs[c].is_empty()).collect();
        let mut ordered_cols: Vec<usize> = Vec::with_capacity(active_cols.len());
        let mut seen_res = [false; 16];

        while !active_cols.is_empty() {
            let mut best_idx = 0usize;
            let mut best_score = (0usize, 0usize);
            for (i, &c) in active_cols.iter().enumerate() {
                let mut col_seen = seen_res;
                let mut collisions = 0usize;
                for &(_, u, _) in &self.col_cribs[c] {
                    let sl = MOD_LUT[p][u] as usize;
                    if col_seen[sl] {
                        collisions += 1;
                    } else {
                        col_seen[sl] = true;
                    }
                }
                let sc = (collisions, self.col_cribs[c].len());
                if sc > best_score {
                    best_score = sc;
                    best_idx = i;
                }
            }
            let chosen = active_cols.swap_remove(best_idx);
            for &(_, u, _) in &self.col_cribs[chosen] {
                seen_res[MOD_LUT[p][u] as usize] = true;
            }
            ordered_cols.push(chosen);
        }

        let r_lut = &REQ3_LUT[mode2];
        let m_row = &MOD_LUT[p];
        let mut key = [255u8; 16];
        let mut placed: Vec<(usize, usize)> = Vec::with_capacity(ordered_cols.len());

        #[allow(clippy::too_many_arguments)]
        fn dfs_col_st(
            step: usize,
            ordered_cols: &[usize],
            plan: &WideColPlan,
            r_lut: &[[u8; 26]; 26],
            m_row: &[u8; 100],
            ct_idx: &[u8],
            eff_crib: &[u8],
            occ_mask: u128,
            placed: &mut Vec<(usize, usize)>,
            key: &mut [u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>)>,
        ) {
            if step == ordered_cols.len() {
                if let Some(ord) = plan.reconstruct_order_from_placed(placed) {
                    out.push((*key, ord));
                }
                return;
            }
            let c = ordered_cols[step];
            let l = plan.col_len[c];
            let base_m: u128 = (1u128 << l) - 1;

            for &(off, _, _) in &plan.valid_col_offs[c] {
                let sm = base_m << off;
                if (occ_mask & sm) != 0 { continue; }
                let mut app = [0u8; 8];
                let mut n_app = 0usize;
                let mut ok = true;
                for &(row, u, cidx) in &plan.col_cribs[c] {
                    let z = off + row;
                    let sl = m_row[u] as usize;
                    let kv = r_lut[eff_crib[cidx] as usize][ct_idx[z] as usize];
                    let cur = key[sl];
                    if cur != 255 {
                        if cur != kv { ok = false; break; }
                    } else {
                        key[sl] = kv;
                        app[n_app] = sl as u8;
                        n_app += 1;
                    }
                }
                if ok {
                    placed.push((off, c));
                    dfs_col_st(
                        step + 1, ordered_cols, plan, r_lut, m_row, ct_idx, eff_crib,
                        occ_mask | sm, placed, key, out,
                    );
                    placed.pop();
                }
                for a in 0..n_app { key[app[a] as usize] = 255; }
            }
        }

        dfs_col_st(
            0, &ordered_cols, self, r_lut, m_row, ct_idx, eff_crib,
            0u128, &mut placed, &mut key, out_hits,
        );
    }

    /// Solve `fwd` Wide Columnar + `Trans->Sub` given pre-unfolded `u0[0..n_len]`
    /// (covers `BlockProg`, `PT-Autokey`, AND `CT-Autokey` via `is_ct_ak`!).
    #[allow(clippy::too_many_arguments)]
    fn solve_fwd_trans_sub_u0(
        &self,
        is_ct_ak: bool,
        alt_vig_sign: bool, // true ONLY for PT-Autokey + Vig (mode3 == 0)
        neg_vig_sign: bool, // true ONLY for BlockProg + Vig (mode3 == 0)
        p_or_l: usize,
        u0: &[u8],          // u0[z] for BlockProg/PT-AK, or u_fixed[z] for CT-AK (z >= L)
        ct_idx: &[u8],      // needed for CT-AK when z < L!
        mode3: usize,
        crib_vals: &[u8],
        out_hits: &mut Vec<([u8; 16], Vec<usize>)>,
    ) {
        let mut key = [255u8; 16];
        let mut order = [0usize; 16];

        #[allow(clippy::too_many_arguments)]
        fn dfs_ltr(
            rank: usize,
            cur_off: usize,
            used_mask: u16,
            plan: &WideColPlan,
            is_ct_ak: bool,
            alt_vig_sign: bool,
            neg_vig_sign: bool,
            p_or_l: usize,
            u0: &[u8],
            ct_idx: &[u8],
            mode3: usize,
            crib_vals: &[u8],
            order: &mut [usize; 16],
            key: &mut [u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>)>,
        ) {
            if rank == plan.w {
                out.push((*key, order[0..plan.w].to_vec()));
                return;
            }
            let m_row = &MOD_LUT[p_or_l];
            let d_row = &DIV_LUT[p_or_l];

            for c in 0..plan.w {
                if ((used_mask >> c) & 1) != 0 { continue; }
                let mut app = [0u8; 8];
                let mut n_app = 0usize;
                let mut ok = true;

                for &(row, _, cidx) in &plan.col_cribs[c] {
                    let z = cur_off + row;
                    let target = crib_vals[cidx];
                    if is_ct_ak {
                        if z >= p_or_l {
                            if u0[z] != target { ok = false; break; }
                        } else {
                            let kv = REQ3_LUT[mode3][target as usize][ct_idx[z] as usize];
                            if key[z] != 255 && key[z] != kv { ok = false; break; }
                            if key[z] == 255 {
                                key[z] = kv;
                                app[n_app] = z as u8;
                                n_app += 1;
                            }
                        }
                    } else {
                        let sl = m_row[z] as usize;
                        let kv = if alt_vig_sign {
                            if (d_row[z] & 1) == 0 {
                                (u0[z] + 26 - target) % 26
                            } else {
                                (target + 26 - u0[z]) % 26
                            }
                        } else if neg_vig_sign {
                            (u0[z] + 26 - target) % 26
                        } else {
                            (target + 26 - u0[z]) % 26
                        };
                        let cur = key[sl];
                        if cur != 255 {
                            if cur != kv { ok = false; break; }
                        } else {
                            key[sl] = kv;
                            app[n_app] = sl as u8;
                            n_app += 1;
                        }
                    }
                }

                if ok {
                    order[rank] = c;
                    dfs_ltr(
                        rank + 1, cur_off + plan.col_len[c], used_mask | (1u16 << c),
                        plan, is_ct_ak, alt_vig_sign, neg_vig_sign, p_or_l,
                        u0, ct_idx, mode3, crib_vals, order, key, out,
                    );
                }
                for a in 0..n_app { key[app[a] as usize] = 255; }
            }
        }

        dfs_ltr(
            0, 0, 0u16, self, is_ct_ak, alt_vig_sign, neg_vig_sign, p_or_l,
            u0, ct_idx, mode3, crib_vals, &mut order, &mut key, out_hits,
        );
    }

    /// Solve `inv` Wide Columnar (`u = off[c] + row`, `z = row * w + c`) by covering ONLY the
    /// active plaintext crib blocks (`crib_blocks`: 1 or 2 blocks!) with 2-3 columns each!
    /// Works for:
    ///   - `Sub->Trans` BlockProg (via `eff_crib_at_u[0..n_len]`, `slot = u % p`)
    ///   - `Trans->Sub` BlockProg / PT-Autokey / CT-Autokey (via `u0[0..n_len]`, `slot = z % p`)
    #[allow(clippy::too_many_arguments)]
    fn solve_inv_blocks(
        &self,
        crib_blocks: &[(usize, usize)],
        sub_then_trans: bool,
        is_ct_ak: bool,
        alt_vig_sign: bool,
        neg_vig_sign: bool,
        mode3: usize,
        p_or_l: usize,
        ct_idx: &[u8],
        u0: &[u8],
        crib_at_u: &[u8], // 255 for non-crib, else effective_crib (for ST) or true crib (for TS)
        out_hits: &mut Vec<([u8; 16], Vec<usize>)>,
    ) {
        let mut key = [255u8; 16];
        let mut placed: Vec<(usize, usize)> = Vec::with_capacity(self.w);

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn check_inv_col(
            c: usize,
            off_u: usize,
            plan: &WideColPlan,
            sub_then_trans: bool,
            is_ct_ak: bool,
            alt_vig_sign: bool,
            neg_vig_sign: bool,
            mode3: usize,
            p_or_l: usize,
            ct_idx: &[u8],
            u0: &[u8],
            crib_at_u: &[u8],
            key: &mut [u8; 16],
            app: &mut [u8; 16],
            n_app: &mut usize,
        ) -> bool {
            let l = plan.col_len[c];
            let m_row = &MOD_LUT[p_or_l];
            let d_row = &DIV_LUT[p_or_l];
            let r_lut = &REQ3_LUT[mode3];

            for row in 0..l {
                let u = off_u + row;
                let target = crib_at_u[u];
                if target == 255 { continue; }
                let z = row * plan.w + c;
                if sub_then_trans {
                    let sl = m_row[u] as usize;
                    let kv = r_lut[target as usize][ct_idx[z] as usize];
                    if key[sl] != 255 {
                        if key[sl] != kv { return false; }
                    } else {
                        key[sl] = kv;
                        app[*n_app] = sl as u8;
                        *n_app += 1;
                    }
                } else if is_ct_ak {
                    if z >= p_or_l {
                        if u0[z] != target { return false; }
                    } else {
                        let kv = r_lut[target as usize][ct_idx[z] as usize];
                        if key[z] != 255 {
                            if key[z] != kv { return false; }
                        } else {
                            key[z] = kv;
                            app[*n_app] = z as u8;
                            *n_app += 1;
                        }
                    }
                } else {
                    let sl = m_row[z] as usize;
                    let kv = if alt_vig_sign {
                        if (d_row[z] & 1) == 0 {
                            (u0[z] + 26 - target) % 26
                        } else {
                            (target + 26 - u0[z]) % 26
                        }
                    } else if neg_vig_sign {
                        (u0[z] + 26 - target) % 26
                    } else {
                        (target + 26 - u0[z]) % 26
                    };
                    if key[sl] != 255 {
                        if key[sl] != kv { return false; }
                    } else {
                        key[sl] = kv;
                        app[*n_app] = sl as u8;
                        *n_app += 1;
                    }
                }
            }
            true
        }

        #[inline]
        fn can_make_gap(q: usize, gap: usize, rem_long: usize, rem_short: usize) -> bool {
            for a in 0..=rem_long {
                let s = a * (q + 1);
                if s > gap { break; }
                let rg = gap - s;
                if rg % q == 0 && (rg / q) <= rem_short {
                    return true;
                }
            }
            false
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_inv_b1(
            cur_u: usize,
            first_b1: bool,
            b1_start: usize,
            b1_end: usize,
            used_mask: u16,
            rem_long: usize,
            rem_short: usize,
            plan: &WideColPlan,
            sub_then_trans: bool,
            is_ct_ak: bool,
            alt_vig_sign: bool,
            neg_vig_sign: bool,
            mode3: usize,
            p_or_l: usize,
            ct_idx: &[u8],
            u0: &[u8],
            crib_at_u: &[u8],
            placed: &mut Vec<(usize, usize)>,
            key: &mut [u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>)>,
        ) {
            if cur_u > b1_end {
                if !can_make_gap(plan.q, plan.n_len - cur_u, rem_long, rem_short) {
                    return;
                }
                if let Some(ord) = plan.reconstruct_order_from_placed(placed) {
                    out.push((*key, ord));
                }
                return;
            }
            for c in 0..plan.w {
                if ((used_mask >> c) & 1) != 0 { continue; }
                let l = plan.col_len[c];
                if cur_u + l > plan.n_len { continue; }
                if first_b1 && cur_u + l <= b1_start { continue; }
                let is_l = c < plan.rem;
                if is_l && rem_long == 0 { continue; }
                if !is_l && rem_short == 0 { continue; }

                let mut app = [0u8; 16];
                let mut n_app = 0usize;
                if check_inv_col(
                    c, cur_u, plan, sub_then_trans, is_ct_ak, alt_vig_sign, neg_vig_sign,
                    mode3, p_or_l, ct_idx, u0, crib_at_u, key, &mut app, &mut n_app,
                ) {
                    placed.push((cur_u, c));
                    dfs_inv_b1(
                        cur_u + l, false, b1_start, b1_end, used_mask | (1u16 << c),
                        rem_long - (is_l as usize), rem_short - ((!is_l) as usize),
                        plan, sub_then_trans, is_ct_ak, alt_vig_sign, neg_vig_sign,
                        mode3, p_or_l, ct_idx, u0, crib_at_u, placed, key, out,
                    );
                    placed.pop();
                }
                for a in 0..n_app { key[app[a] as usize] = 255; }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_inv_b0(
            cur_u: usize,
            first_b0: bool,
            crib_blocks: &[(usize, usize)],
            used_mask: u16,
            rem_long: usize,
            rem_short: usize,
            plan: &WideColPlan,
            sub_then_trans: bool,
            is_ct_ak: bool,
            alt_vig_sign: bool,
            neg_vig_sign: bool,
            mode3: usize,
            p_or_l: usize,
            ct_idx: &[u8],
            u0: &[u8],
            crib_at_u: &[u8],
            placed: &mut Vec<(usize, usize)>,
            key: &mut [u8; 16],
            out: &mut Vec<([u8; 16], Vec<usize>)>,
        ) {
            let (b0_start, b0_end) = crib_blocks[0];
            if cur_u > b0_end {
                if crib_blocks.len() == 1 {
                    if can_make_gap(plan.q, plan.n_len - cur_u, rem_long, rem_short) {
                        if let Some(ord) = plan.reconstruct_order_from_placed(placed) {
                            out.push((*key, ord));
                        }
                    }
                    return;
                }
                let (b1_start, b1_end) = crib_blocks[1];
                if cur_u > b1_end {
                    if can_make_gap(plan.q, plan.n_len - cur_u, rem_long, rem_short) {
                        if let Some(ord) = plan.reconstruct_order_from_placed(placed) {
                            out.push((*key, ord));
                        }
                    }
                    return;
                }
                if cur_u > b1_start {
                    dfs_inv_b1(
                        cur_u, false, b1_start, b1_end, used_mask, rem_long, rem_short,
                        plan, sub_then_trans, is_ct_ak, alt_vig_sign, neg_vig_sign,
                        mode3, p_or_l, ct_idx, u0, crib_at_u, placed, key, out,
                    );
                    return;
                }
                // Pick gap `a*(q+1) + b*q` between cur_u and p2 <= b1_start!
                let mut seen_p2 = [false; 100];
                for a in 0..=rem_long {
                    for b in 0..=rem_short {
                        let g1 = a * (plan.q + 1) + b * plan.q;
                        let p2 = cur_u + g1;
                        if p2 <= b1_start && !seen_p2[p2] {
                            seen_p2[p2] = true;
                            dfs_inv_b1(
                                p2, true, b1_start, b1_end, used_mask,
                                rem_long - a, rem_short - b,
                                plan, sub_then_trans, is_ct_ak, alt_vig_sign, neg_vig_sign,
                                mode3, p_or_l, ct_idx, u0, crib_at_u, placed, key, out,
                            );
                        }
                    }
                }
                return;
            }

            for c in 0..plan.w {
                if ((used_mask >> c) & 1) != 0 { continue; }
                let l = plan.col_len[c];
                if cur_u + l > plan.n_len { continue; }
                if first_b0 && cur_u + l <= b0_start { continue; }
                let is_l = c < plan.rem;
                if is_l && rem_long == 0 { continue; }
                if !is_l && rem_short == 0 { continue; }

                let mut app = [0u8; 16];
                let mut n_app = 0usize;
                if check_inv_col(
                    c, cur_u, plan, sub_then_trans, is_ct_ak, alt_vig_sign, neg_vig_sign,
                    mode3, p_or_l, ct_idx, u0, crib_at_u, key, &mut app, &mut n_app,
                ) {
                    placed.push((cur_u, c));
                    dfs_inv_b0(
                        cur_u + l, false, crib_blocks, used_mask | (1u16 << c),
                        rem_long - (is_l as usize), rem_short - ((!is_l) as usize),
                        plan, sub_then_trans, is_ct_ak, alt_vig_sign, neg_vig_sign,
                        mode3, p_or_l, ct_idx, u0, crib_at_u, placed, key, out,
                    );
                    placed.pop();
                }
                for a in 0..n_app { key[app[a] as usize] = 255; }
            }
        }

        let b0_start = crib_blocks[0].0;
        let mut seen_p1 = [false; 100];
        for a in 0..=self.rem {
            for b in 0..=(self.w - self.rem) {
                let p1 = a * (self.q + 1) + b * self.q;
                if p1 <= b0_start && !seen_p1[p1] {
                    seen_p1[p1] = true;
                    placed.clear();
                    dfs_inv_b0(
                        p1, true, crib_blocks, 0u16, self.rem - a, (self.w - self.rem) - b,
                        self, sub_then_trans, is_ct_ak, alt_vig_sign, neg_vig_sign,
                        mode3, p_or_l, ct_idx, u0, crib_at_u, &mut placed, &mut key, out_hits,
                    );
                }
            }
        }
    }
}

// ============================================================================
// Miniature N = 19, w = 5 Exhaustive Brute-Force Oracle (All Mechanisms & Solvers)
// ============================================================================

fn run_mini_nonper_oracle() -> usize {
    let n19 = 19usize;
    let w5 = 5usize;
    let p2 = 2usize;
    let ct19: [u8; 19] = [16, 4, 23, 9, 12, 0, 21, 7, 18, 3, 14, 25, 6, 11, 20, 1, 15, 8, 22];
    let u_cribs19: [usize; 8] = [3, 4, 5, 6, 12, 13, 14, 15];
    let cvals19: [u8; 8] = [4, 0, 18, 19, 1, 4, 17, 11];
    let blocks19 = [(3usize, 6usize), (12usize, 15usize)];

    // Precompute all 5! = 120 columnar routes for fwd and inv
    let mut perms5: Vec<[usize; 5]> = Vec::with_capacity(120);
    let mut cur_p = [0usize, 1, 2, 3, 4];
    fn next_p5(a: &mut [usize; 5]) -> bool {
        let mut i = 3usize;
        while a[i] >= a[i + 1] {
            if i == 0 { return false; }
            i -= 1;
        }
        let mut j = 4usize;
        while a[j] <= a[i] { j -= 1; }
        a.swap(i, j);
        a[(i + 1)..].reverse();
        true
    }
    loop {
        perms5.push(cur_p);
        if !next_p5(&mut cur_p) { break; }
    }

    let rplan19 = RouteCribPlan::build(&u_cribs19);
    let cplan19 = WideColPlan::build(n19, w5, &u_cribs19);
    let mut verified = 0usize;

    for &invert in &[false, true] {
        let mut routes120: Vec<[u8; 19]> = Vec::with_capacity(120);
        for pm in &perms5 {
            let mut rt = [0u8; 19];
            build_columnar_route(n19, w5, pm, invert, &mut rt);
            routes120.push(rt);
        }

        // 1. Progressive Key Oracle (BlockProg & LinearProg across all deltas 1..=25 tested at delta=7 and 19=26-7, mode3 in 0..3, ST & TS)
        for &is_linear in &[false, true] {
            for &st_order in &[true, false] {
                for mode2 in 0..2usize {
                    // Brute force all (delta in {7, 19}, key in 26^2) over all 120 routes
                    let mut bf_prog: HashSet<(usize, [u8; 2])> = HashSet::new();
                    for rt in &routes120 {
                        for &delta in &[7usize, 19usize] {
                            for k0 in 0..26u8 {
                                for k1 in 0..26u8 {
                                    let ka = [k0, k1];
                                    let mut ok = true;
                                    for (ci, &u) in u_cribs19.iter().enumerate() {
                                        let z = rt[u] as usize;
                                        let pos = if st_order { u } else { z };
                                        let mult = if is_linear { pos } else { pos / p2 };
                                        let kv = ((ka[pos % p2] as usize) + delta * mult) % 26;
                                        let pi = DEC3_LUT[mode2][ct19[z] as usize][kv];
                                        if pi != cvals19[ci] { ok = false; break; }
                                    }
                                    if ok { bf_prog.insert((delta, ka)); }
                                }
                            }
                        }
                    }

                    // Check Route-Bank VALID_DELTAS solver
                    let mut rb_prog: HashSet<(usize, [u8; 2])> = HashSet::new();
                    for rt in &routes120 {
                        let mut base_rk = [0u8; 24];
                        for (ci, &u) in u_cribs19.iter().enumerate() {
                            base_rk[ci] = REQ3_LUT[mode2][cvals19[ci] as usize][ct19[rt[u] as usize] as usize];
                        }
                        let mut phits = Vec::new();
                        if st_order {
                            let mults = if is_linear { &rplan19.st_lin_mod26 } else { &rplan19.st_div[p2] };
                            check_prog_on_zcribs(8, &rplan19.st_slots[p2], mults, &rplan19.st_pairs[p2], &base_rk, p2, &mut phits);
                        } else {
                            let mut ts_slots = [0u8; 24];
                            let mut ts_mults = [0u8; 24];
                            let mut ts_pairs = Vec::new();
                            let mut first = [255u8; 16];
                            for (ci, &u) in u_cribs19.iter().enumerate() {
                                let z = rt[u] as usize;
                                let sl = MOD_LUT[p2][z];
                                ts_slots[ci] = sl;
                                ts_mults[ci] = if is_linear { (z % 26) as u8 } else { DIV_LUT[p2][z] };
                                if first[sl as usize] != 255 {
                                    if ts_pairs.len() < 3 { ts_pairs.push((first[sl as usize], ci as u8)); }
                                } else {
                                    first[sl as usize] = ci as u8;
                                }
                            }
                            check_prog_on_zcribs(8, &ts_slots, &ts_mults, &ts_pairs, &base_rk, p2, &mut phits);
                        }
                        for (d, ka) in phits {
                            if d == 7 || d == 19 {
                                for v0 in if ka[0] == 255 { 0..=25 } else { ka[0]..=ka[0] } {
                                    for v1 in if ka[1] == 255 { 0..=25 } else { ka[1]..=ka[1] } {
                                        rb_prog.insert((d, [v0, v1]));
                                    }
                                }
                            }
                        }
                    }
                    assert_eq!(rb_prog, bf_prog, "Route-bank Prog VALID_DELTAS oracle mismatch!");
                    verified += 1;

                    // Also check WideColPlan solver on BlockProg!
                    if !is_linear {
                        let mut wc_prog: HashSet<(usize, [u8; 2])> = HashSet::new();
                        for &delta in &[7usize, 19usize] {
                            let mut chits = Vec::new();
                            if !invert {
                                if st_order {
                                    let mut eff = [0u8; 8];
                                    for (ci, &u) in u_cribs19.iter().enumerate() {
                                        let sh = ((u / p2) * delta) % 26;
                                        eff[ci] = if mode2 == 0 {
                                            ((cvals19[ci] as usize + sh) % 26) as u8
                                        } else {
                                            ((cvals19[ci] as usize + 26 - sh) % 26) as u8
                                        };
                                    }
                                    cplan19.solve_fwd_sub_trans_eff(mode2, p2, &ct19, &eff, &mut chits);
                                } else {
                                    let mut u0 = [0u8; 19];
                                    for z in 0..n19 {
                                        let sh = (((z / p2) * delta) % 26) as u8;
                                        u0[z] = DEC3_LUT[mode2][ct19[z] as usize][sh as usize];
                                    }
                                    cplan19.solve_fwd_trans_sub_u0(false, false, mode2 == 0, p2, &u0, &ct19, mode2, &cvals19, &mut chits);
                                }
                            } else if st_order {
                                let mut eff_u = [255u8; 19];
                                for (ci, &u) in u_cribs19.iter().enumerate() {
                                    let sh = ((u / p2) * delta) % 26;
                                    eff_u[u] = if mode2 == 0 {
                                        ((cvals19[ci] as usize + sh) % 26) as u8
                                    } else {
                                        ((cvals19[ci] as usize + 26 - sh) % 26) as u8
                                    };
                                }
                                cplan19.solve_inv_blocks(&blocks19, true, false, false, false, mode2, p2, &ct19, &ct19, &eff_u, &mut chits);
                            } else {
                                let mut u0 = [0u8; 19];
                                for z in 0..n19 {
                                    let sh = (((z / p2) * delta) % 26) as u8;
                                    u0[z] = DEC3_LUT[mode2][ct19[z] as usize][sh as usize];
                                }
                                let mut cr_u = [255u8; 19];
                                for (ci, &u) in u_cribs19.iter().enumerate() { cr_u[u] = cvals19[ci]; }
                                cplan19.solve_inv_blocks(&blocks19, false, false, false, mode2 == 0, mode2, p2, &ct19, &u0, &cr_u, &mut chits);
                            }
                            for (ka, _) in chits {
                                for v0 in if ka[0] == 255 { 0..=25 } else { ka[0]..=ka[0] } {
                                    for v1 in if ka[1] == 255 { 0..=25 } else { ka[1]..=ka[1] } {
                                        wc_prog.insert((delta, [v0, v1]));
                                    }
                                }
                            }
                        }
                        assert_eq!(wc_prog, bf_prog, "WideColPlan BlockProg oracle mismatch!");
                        verified += 1;
                    }
                }
            }
        }

        // 2. PT-Autokey & CT-Autokey Oracle across mode3 in 0..3 (Vig, Beau, Var) and Trans->Sub (both Route-Bank & WideColPlan) + Sub->Trans (Route-Bank)!
        let mut cr_u19 = [255u8; 19];
        for (ci, &u) in u_cribs19.iter().enumerate() { cr_u19[u] = cvals19[ci]; }

        for &is_ct_ak in &[false, true] {
            for mode3 in 0..3usize {
                for &st_order in &[true, false] {
                    let mut bf_ak: HashSet<[u8; 2]> = HashSet::new();
                    for rt in &routes120 {
                        for k0 in 0..26u8 {
                            for k1 in 0..26u8 {
                                let pr = [k0, k1];
                                let mut ok = true;
                                if st_order {
                                    let mut mid = [0u8; 19];
                                    for u in 0..n19 { mid[u] = ct19[rt[u] as usize]; }
                                    let mut p_out = [0u8; 19];
                                    for u in 0..n19 {
                                        let kv = if u < p2 { pr[u] } else if is_ct_ak { mid[u - p2] } else { p_out[u - p2] };
                                        p_out[u] = DEC3_LUT[mode3][mid[u] as usize][kv as usize];
                                        if cr_u19[u] != 255 && p_out[u] != cr_u19[u] { ok = false; break; }
                                    }
                                } else {
                                    let mut mid = [0u8; 19];
                                    for z in 0..n19 {
                                        let kv = if z < p2 { pr[z] } else if is_ct_ak { ct19[z - p2] } else { mid[z - p2] };
                                        mid[z] = DEC3_LUT[mode3][ct19[z] as usize][kv as usize];
                                    }
                                    for (ci, &u) in u_cribs19.iter().enumerate() {
                                        if mid[rt[u] as usize] != cvals19[ci] { ok = false; break; }
                                    }
                                }
                                if ok { bf_ak.insert(pr); }
                            }
                        }
                    }

                    // Route-bank Autokey unfolding check
                    let mut rb_ak: HashSet<[u8; 2]> = HashSet::new();
                    for rt in &routes120 {
                        let mut ks = [255u8; 2];
                        let mut ok = true;
                        if st_order {
                            if is_ct_ak {
                                for (ci, &u) in u_cribs19.iter().enumerate() {
                                    let z = rt[u] as usize;
                                    if u >= p2 {
                                        let prev_z = rt[u - p2] as usize;
                                        if DEC3_LUT[mode3][ct19[z] as usize][ct19[prev_z] as usize] != cvals19[ci] {
                                            ok = false; break;
                                        }
                                    } else {
                                        let kv = REQ3_LUT[mode3][cvals19[ci] as usize][ct19[z] as usize];
                                        if ks[u] != 255 && ks[u] != kv { ok = false; break; }
                                        ks[u] = kv;
                                    }
                                }
                            } else {
                                let mut mid = [0u8; 19];
                                for u in 0..n19 { mid[u] = ct19[rt[u] as usize]; }
                                let mut u0 = [0u8; 19];
                                build_pt_autokey_u0(&mid, n19, mode3, p2, &mut u0);
                                for (ci, &u) in u_cribs19.iter().enumerate() {
                                    let sl = u % p2;
                                    let kv = req_primer_from_u0(u0[u], cvals19[ci], mode3, (u / p2) as u8);
                                    if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                                    ks[sl] = kv;
                                }
                            }
                        } else if is_ct_ak {
                            for (ci, &u) in u_cribs19.iter().enumerate() {
                                let z = rt[u] as usize;
                                if z >= p2 {
                                    if DEC3_LUT[mode3][ct19[z] as usize][ct19[z - p2] as usize] != cvals19[ci] {
                                        ok = false; break;
                                    }
                                } else {
                                    let kv = REQ3_LUT[mode3][cvals19[ci] as usize][ct19[z] as usize];
                                    if ks[z] != 255 && ks[z] != kv { ok = false; break; }
                                    ks[z] = kv;
                                }
                            }
                        } else {
                            let mut u0 = [0u8; 19];
                            build_pt_autokey_u0(&ct19, n19, mode3, p2, &mut u0);
                            for (ci, &u) in u_cribs19.iter().enumerate() {
                                let z = rt[u] as usize;
                                let sl = z % p2;
                                let kv = req_primer_from_u0(u0[z], cvals19[ci], mode3, (z / p2) as u8);
                                if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                                ks[sl] = kv;
                            }
                        }
                        if ok {
                            for v0 in if ks[0] == 255 { 0..=25 } else { ks[0]..=ks[0] } {
                                for v1 in if ks[1] == 255 { 0..=25 } else { ks[1]..=ks[1] } {
                                    rb_ak.insert([v0, v1]);
                                }
                            }
                        }
                    }
                    assert_eq!(rb_ak, bf_ak, "Route-bank Autokey oracle mismatch!");
                    verified += 1;

                    // WideColPlan Trans->Sub Autokey check (Part C2)
                    if !st_order {
                        let mut u0 = [0u8; 19];
                        if is_ct_ak {
                            for z in p2..n19 {
                                u0[z] = DEC3_LUT[mode3][ct19[z] as usize][ct19[z - p2] as usize];
                            }
                        } else {
                            build_pt_autokey_u0(&ct19, n19, mode3, p2, &mut u0);
                        }
                        let mut chits = Vec::new();
                        if !invert {
                            cplan19.solve_fwd_trans_sub_u0(is_ct_ak, !is_ct_ak && mode3 == 0, false, p2, &u0, &ct19, mode3, &cvals19, &mut chits);
                        } else {
                            cplan19.solve_inv_blocks(&blocks19, false, is_ct_ak, !is_ct_ak && mode3 == 0, false, mode3, p2, &ct19, &u0, &cr_u19, &mut chits);
                        }
                        let mut wc_ak: HashSet<[u8; 2]> = HashSet::new();
                        for (ka, _) in chits {
                            for v0 in if ka[0] == 255 { 0..=25 } else { ka[0]..=ka[0] } {
                                for v1 in if ka[1] == 255 { 0..=25 } else { ka[1]..=ka[1] } {
                                    wc_ak.insert([v0, v1]);
                                }
                            }
                        }
                        assert_eq!(wc_ak, bf_ak, "WideColPlan Trans->Sub Autokey oracle mismatch!");
                        verified += 1;
                    }
                }
            }
        }
    }
    verified
}

// ============================================================================
// Multi-Job Execution Across Parts A, B, and C
// ============================================================================

struct JobCtx {
    id: String,
    do_holdout: bool,
    ct_aidx: [[u8; N]; 2],
    crib24_vals: [[u8; 24]; 2],
    crib_at_u: [[u8; N]; 2],
    // Precomputed Trans->Sub Autokey unfolded sequences [ai][mode3][L 1..=15][z]
    ts_ptak_u0: [[[[u8; N]; 16]; 3]; 2],
    ts_ctak_ufix: [[[[u8; N]; 16]; 3]; 2],
}

struct JobAcc {
    a1_block_prog_by_p: [u64; 16], // p = 1..15
    a1_hold_sat: u64,
    a1_hold_best: Option<HitRecord>,
    a2_lin_prog_by_p: [u64; 16],   // p = 1..15
    part_a_top: Vec<HitRecord>,
    b1_pt_ak_by_l: [u64; 16],      // L = 1..15
    b2_ct_ak_by_l: [u64; 16],      // L = 1..15
    part_b_top: Vec<HitRecord>,
    c1_wide_prog_by_p: [u64; 13],  // p = 1..12 across w = 9..14
    c2_wide_ptak_by_l: [u64; 13],  // L = 1..12 across w = 9..14
    c2_wide_ctak_by_l: [u64; 13],  // L = 1..12 across w = 9..14
    part_c_top: Vec<HitRecord>,
}

impl JobAcc {
    fn new() -> Self {
        Self {
            a1_block_prog_by_p: [0; 16],
            a1_hold_sat: 0,
            a1_hold_best: None,
            a2_lin_prog_by_p: [0; 16],
            part_a_top: Vec::new(),
            b1_pt_ak_by_l: [0; 16],
            b2_ct_ak_by_l: [0; 16],
            part_b_top: Vec::new(),
            c1_wide_prog_by_p: [0; 13],
            c2_wide_ptak_by_l: [0; 13],
            c2_wide_ctak_by_l: [0; 13],
            part_c_top: Vec::new(),
        }
    }
}

fn run_all_jobs(
    jobs: &[JobCtx],
    routes: &[[u8; N]],
    alphas: &[AlphaMap; 2],
    lm: &BigramLm,
    n_threads: usize,
) -> Vec<JobAcc> {
    let n_jobs = jobs.len();
    let n_routes = routes.len();
    let accs: Vec<Mutex<JobAcc>> = (0..n_jobs).map(|_| Mutex::new(JobAcc::new())).collect();

    let rplan24 = RouteCribPlan::build(&U24);
    let rplan_bc = RouteCribPlan::build(&U24[ENE_LEN..24]);

    // Precompute zero-parameter crib chains for PT-Autokey Sub->Trans (L = 1..=15):
    // Each chain is `(start_u, steps)` where `start_u + steps * L` is ANOTHER crib!
    let ptak_st_chains: [((usize, usize), (usize, usize)); 16] = [
        ((0, 0), (0, 0)),
        ((21, 1), (22, 1)), // L = 1
        ((21, 1), (22, 1)), // L = 2
        ((21, 1), (22, 1)), // L = 3
        ((21, 1), (22, 1)), // L = 4
        ((21, 1), (22, 1)), // L = 5
        ((21, 1), (22, 1)), // L = 6
        ((21, 1), (22, 1)), // L = 7
        ((21, 1), (22, 1)), // L = 8
        ((21, 1), (22, 1)), // L = 9
        ((21, 1), (22, 1)), // L = 10
        ((21, 1), (22, 1)), // L = 11
        ((21, 1), (27, 3)), // L = 12: 21->33 (1 step) & 27->39->51->63 (3 steps)
        ((24, 3), (25, 3)), // L = 13: 24->37->50->63 & 25->38->51->64 (3 steps)
        ((21, 3), (22, 3)), // L = 14: 21->35->49->63 & 22->36->50->64 (3 steps)
        ((21, 3), (22, 3)), // L = 15: 21->36->51->66 & 22->37->52->67 (3 steps)
    ];

    // ========================================================================
    // STEP 1: PARTS A & B — 105,982-Route Classical Bank x Progressive Key & Autokey
    // Stream routes ONCE across all 23 jobs, hoisting route geometry & collision pairs!
    // ========================================================================
    let t_ab = Instant::now();
    let next_r = AtomicUsize::new(0);

    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_r;
            let accs_ref = &accs;
            let rp24_ref = &rplan24;
            let rpbc_ref = &rplan_bc;
            let chains_ref = &ptak_st_chains;

            s.spawn(move || {
                let mut loc_a1 = vec![[0u64; 16]; n_jobs];
                let mut loc_a1_hsat = vec![0u64; n_jobs];
                let mut loc_a1_hbest: Vec<Option<HitRecord>> = vec![None; n_jobs];
                let mut loc_a2 = vec![[0u64; 16]; n_jobs];
                let mut loc_top_a: Vec<Vec<HitRecord>> = vec![Vec::new(); n_jobs];

                let mut loc_b1 = vec![[0u64; 16]; n_jobs];
                let mut loc_b2 = vec![[0u64; 16]; n_jobs];
                let mut loc_top_b: Vec<Vec<HitRecord>> = vec![Vec::new(); n_jobs];

                let mut ts_slots = [[0u8; 24]; 16];
                let mut ts_div = [[0u8; 24]; 16];
                let mut ts_lin_mod26 = [0u8; 24];
                let mut ts_p1 = [(0u8, 0u8); 16];
                let mut ts_p2 = [(0u8, 0u8); 16];

                let mut bc_ts_slots = [[0u8; 24]; 5];
                let mut bc_ts_div = [[0u8; 24]; 5];
                let mut bc_ts_pairs: [Vec<(u8, u8)>; 5] = Default::default();
                let mut phits = Vec::with_capacity(8);

                loop {
                    let st = next_ref.fetch_add(256, AtomicOrdering::Relaxed);
                    if st >= n_routes { break; }
                    let en = (st + 256).min(n_routes);

                    for r_idx in st..en {
                        let rt = &routes[r_idx];
                        let mut z24 = [0usize; 24];
                        for k in 0..24 {
                            let z = rt[U24[k]] as usize;
                            z24[k] = z;
                            ts_lin_mod26[k] = (z % 26) as u8;
                        }

                        // Hoist Trans->Sub slots, div, and 2 collision pairs ONCE per route (reused across all 23 jobs!)
                        for p in 1..=15usize {
                            let m_row = &MOD_LUT[p];
                            let d_row = &DIV_LUT[p];
                            let mut first = [255u8; 16];
                            let mut np = 0usize;
                            for k in 0..24 {
                                let z = z24[k];
                                let sl = m_row[z];
                                ts_slots[p][k] = sl;
                                ts_div[p][k] = d_row[z];
                                let f = first[sl as usize];
                                if f != 255 {
                                    if np == 0 {
                                        ts_p1[p] = (f, k as u8);
                                        np = 1;
                                    } else if np == 1 {
                                        ts_p2[p] = (f, k as u8);
                                        np = 2;
                                    }
                                } else {
                                    first[sl as usize] = k as u8;
                                }
                            }
                        }

                        // Hoist BC-only (11 cribs, k = 13..24) Trans->Sub pairs for holdout p = 1..=4
                        for p in 1..=4usize {
                            bc_ts_pairs[p].clear();
                            let mut first = [255u8; 5];
                            for k in 0..BC_LEN {
                                let sl = ts_slots[p][ENE_LEN + k];
                                bc_ts_slots[p][k] = sl;
                                bc_ts_div[p][k] = ts_div[p][ENE_LEN + k];
                                if first[sl as usize] != 255 {
                                    if bc_ts_pairs[p].len() < 3 {
                                        bc_ts_pairs[p].push((first[sl as usize], k as u8));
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
                                let cvals = &jc.crib24_vals[ai];
                                let cr_u = &jc.crib_at_u[ai];
                                let alpha = &alphas[ai];

                                // ------------------------------------------------
                                // PART A: Progressive Key (mode2 in 0..2 covers Vig, Beau, AND Var!)
                                // ------------------------------------------------
                                for mode2 in 0..2usize {
                                    let r_lut = &REQ3_LUT[mode2];
                                    let mtag = if mode2 == 0 { "Vig" } else { "Beau" };
                                    let mut base_rk = [0u8; 24];
                                    for k in 0..24 {
                                        base_rk[k] = r_lut[cvals[k] as usize][ct_i[z24[k]] as usize];
                                    }

                                    // 1. Sub->Trans BlockProg & LinearProg (p = 1..15)
                                    for p in 1..=15usize {
                                        // A1 Sub->Trans BlockProg
                                        phits.clear();
                                        check_prog_on_zcribs(
                                            24, &rp24_ref.st_slots[p], &rp24_ref.st_div[p],
                                            &rp24_ref.st_pairs[p], &base_rk, p, &mut phits,
                                        );
                                        for &(delta, ref ks) in &phits {
                                            loc_a1[j_idx][p] += 1;
                                            if loc_a1[j_idx][p] <= 32 {
                                                let (bk, bpt, bll) = fill_free_slots_97(
                                                    &ks[0..p], p,
                                                    &|ksl| decrypt_prog_97(rt, true, false, ct_i, alpha, mode2, p, delta, ksl),
                                                    lm,
                                                );
                                                push_top(&mut loc_top_a[j_idx], HitRecord {
                                                    part: "PartA1_BlockProg",
                                                    desc: format!("bank/BlockProg/{}/{}/Sub->Trans/p={}/d={}", alpha.name, mtag, p, delta),
                                                    param: p,
                                                    delta,
                                                    route_id: r_idx as i32,
                                                    col_perm: Vec::new(),
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: bk,
                                                    pt: bpt,
                                                }, 8);
                                            }
                                        }

                                        // A2 Sub->Trans LinearProg
                                        phits.clear();
                                        check_prog_on_zcribs(
                                            24, &rp24_ref.st_slots[p], &rp24_ref.st_lin_mod26,
                                            &rp24_ref.st_pairs[p], &base_rk, p, &mut phits,
                                        );
                                        for &(delta, ref ks) in &phits {
                                            loc_a2[j_idx][p] += 1;
                                            if loc_a2[j_idx][p] <= 32 {
                                                let (bk, bpt, bll) = fill_free_slots_97(
                                                    &ks[0..p], p,
                                                    &|ksl| decrypt_prog_97(rt, true, true, ct_i, alpha, mode2, p, delta, ksl),
                                                    lm,
                                                );
                                                push_top(&mut loc_top_a[j_idx], HitRecord {
                                                    part: "PartA2_LinearProg",
                                                    desc: format!("bank/LinearProg/{}/{}/Sub->Trans/p={}/d={}", alpha.name, mtag, p, delta),
                                                    param: p,
                                                    delta,
                                                    route_id: r_idx as i32,
                                                    col_perm: Vec::new(),
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: bk,
                                                    pt: bpt,
                                                }, 8);
                                            }
                                        }

                                        // A1 & A2 Trans->Sub (2 hoisted pairs!)
                                        let pairs_ts = [ts_p1[p], ts_p2[p]];
                                        phits.clear();
                                        check_prog_on_zcribs(
                                            24, &ts_slots[p], &ts_div[p],
                                            &pairs_ts, &base_rk, p, &mut phits,
                                        );
                                        for &(delta, ref ks) in &phits {
                                            loc_a1[j_idx][p] += 1;
                                            if loc_a1[j_idx][p] <= 32 {
                                                let (bk, bpt, bll) = fill_free_slots_97(
                                                    &ks[0..p], p,
                                                    &|ksl| decrypt_prog_97(rt, false, false, ct_i, alpha, mode2, p, delta, ksl),
                                                    lm,
                                                );
                                                push_top(&mut loc_top_a[j_idx], HitRecord {
                                                    part: "PartA1_BlockProg",
                                                    desc: format!("bank/BlockProg/{}/{}/Trans->Sub/p={}/d={}", alpha.name, mtag, p, delta),
                                                    param: p,
                                                    delta,
                                                    route_id: r_idx as i32,
                                                    col_perm: Vec::new(),
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: bk,
                                                    pt: bpt,
                                                }, 8);
                                            }
                                        }

                                        phits.clear();
                                        check_prog_on_zcribs(
                                            24, &ts_slots[p], &ts_lin_mod26,
                                            &pairs_ts, &base_rk, p, &mut phits,
                                        );
                                        for &(delta, ref ks) in &phits {
                                            loc_a2[j_idx][p] += 1;
                                            if loc_a2[j_idx][p] <= 32 {
                                                let (bk, bpt, bll) = fill_free_slots_97(
                                                    &ks[0..p], p,
                                                    &|ksl| decrypt_prog_97(rt, false, true, ct_i, alpha, mode2, p, delta, ksl),
                                                    lm,
                                                );
                                                push_top(&mut loc_top_a[j_idx], HitRecord {
                                                    part: "PartA2_LinearProg",
                                                    desc: format!("bank/LinearProg/{}/{}/Trans->Sub/p={}/d={}", alpha.name, mtag, p, delta),
                                                    param: p,
                                                    delta,
                                                    route_id: r_idx as i32,
                                                    col_perm: Vec::new(),
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: bk,
                                                    pt: bpt,
                                                }, 8);
                                            }
                                        }
                                    }

                                    // 2. Part A1 Holdout: BC-only (11 cribs) BlockProg p = 1..=4 -> score ENE
                                    if jc.do_holdout {
                                        let mut bc_rk = [0u8; 24];
                                        bc_rk[0..BC_LEN].copy_from_slice(&base_rk[ENE_LEN..24]);
                                        for p in 1..=4usize {
                                            // Sub->Trans BC-only
                                            phits.clear();
                                            check_prog_on_zcribs(
                                                BC_LEN, &rpbc_ref.st_slots[p], &rpbc_ref.st_div[p],
                                                &rpbc_ref.st_pairs[p], &bc_rk, p, &mut phits,
                                            );
                                            for &(delta, ref ks) in &phits {
                                                loc_a1_hsat[j_idx] += 1;
                                                let (bk, bpt, bll) = fill_free_slots_97(
                                                    &ks[0..p], p,
                                                    &|ksl| decrypt_prog_97(rt, true, false, ct_i, alpha, mode2, p, delta, ksl),
                                                    lm,
                                                );
                                                let mut eh = 0usize;
                                                for q in 0..ENE_LEN {
                                                    if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                                                }
                                                let cand = HitRecord {
                                                    part: "PartA1_Holdout_BC_to_ENE",
                                                    desc: format!("bank/BlockProg/{}/{}/Sub->Trans/p={}/d={}", alpha.name, mtag, p, delta),
                                                    param: p,
                                                    delta,
                                                    route_id: r_idx as i32,
                                                    col_perm: Vec::new(),
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: eh,
                                                    bc_hits: 11,
                                                    key: bk,
                                                    pt: bpt,
                                                };
                                                if loc_a1_hbest[j_idx].as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                    loc_a1_hbest[j_idx] = Some(cand);
                                                }
                                            }

                                            // Trans->Sub BC-only
                                            phits.clear();
                                            check_prog_on_zcribs(
                                                BC_LEN, &bc_ts_slots[p], &bc_ts_div[p],
                                                &bc_ts_pairs[p], &bc_rk, p, &mut phits,
                                            );
                                            for &(delta, ref ks) in &phits {
                                                loc_a1_hsat[j_idx] += 1;
                                                let (bk, bpt, bll) = fill_free_slots_97(
                                                    &ks[0..p], p,
                                                    &|ksl| decrypt_prog_97(rt, false, false, ct_i, alpha, mode2, p, delta, ksl),
                                                    lm,
                                                );
                                                let mut eh = 0usize;
                                                for q in 0..ENE_LEN {
                                                    if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                                                }
                                                let cand = HitRecord {
                                                    part: "PartA1_Holdout_BC_to_ENE",
                                                    desc: format!("bank/BlockProg/{}/{}/Trans->Sub/p={}/d={}", alpha.name, mtag, p, delta),
                                                    param: p,
                                                    delta,
                                                    route_id: r_idx as i32,
                                                    col_perm: Vec::new(),
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: eh,
                                                    bc_hits: 11,
                                                    key: bk,
                                                    pt: bpt,
                                                };
                                                if loc_a1_hbest[j_idx].as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                    loc_a1_hbest[j_idx] = Some(cand);
                                                }
                                            }
                                        }
                                    }
                                }

                                // ------------------------------------------------
                                // PART B: PT-Autokey & CT-Autokey (L = 1..15, all 3 modes Vig/Beau/Var!)
                                // ------------------------------------------------
                                for mode3 in 0..3usize {
                                    let d_lut = &DEC3_LUT[mode3];
                                    let r_lut = &REQ3_LUT[mode3];
                                    let mtag = match mode3 { 0 => "Vig", 1 => "Beau", _ => "Var" };

                                    for l in 1..=15usize {
                                        // 1. B2 CT-Autokey Sub->Trans (all 24 cribs have u >= 21 > l, 100% parameter-free!)
                                        {
                                            let mut ok = true;
                                            for k in 0..24 {
                                                let u = U24[k];
                                                let z = z24[k];
                                                let prev_z = rt[u - l] as usize;
                                                if d_lut[ct_i[z] as usize][ct_i[prev_z] as usize] != cvals[k] {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if ok {
                                                loc_b2[j_idx][l] += 1;
                                                if loc_b2[j_idx][l] <= 32 {
                                                    let dummy = [255u8; 16];
                                                    let (bk, bpt, bll) = fill_free_slots_97(
                                                        &dummy[0..l], l,
                                                        &|ksl| decrypt_autokey_97(rt, true, true, ct_i, alpha, mode3, l, ksl),
                                                        lm,
                                                    );
                                                    push_top(&mut loc_top_b[j_idx], HitRecord {
                                                        part: "PartB2_CT_Autokey",
                                                        desc: format!("bank/CT-AK/{}/{}/Sub->Trans/L={}", alpha.name, mtag, l),
                                                        param: l,
                                                        delta: 0,
                                                        route_id: r_idx as i32,
                                                        col_perm: Vec::new(),
                                                        unk_ll: bll,
                                                        unk_ioc: unknown_ioc(&bpt),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        key: bk,
                                                        pt: bpt,
                                                    }, 8);
                                                }
                                            }
                                        }

                                        // 2. B2 CT-Autokey Trans->Sub (precomputed ufix for z >= l!)
                                        {
                                            let ufix = &jc.ts_ctak_ufix[ai][mode3][l];
                                            let mut ks = [255u8; 16];
                                            let mut ok = true;
                                            for k in 0..24 {
                                                let z = z24[k];
                                                let target = cvals[k];
                                                if z >= l {
                                                    if ufix[z] != target { ok = false; break; }
                                                } else {
                                                    let kv = r_lut[target as usize][ct_i[z] as usize];
                                                    if ks[z] != 255 && ks[z] != kv { ok = false; break; }
                                                    ks[z] = kv;
                                                }
                                            }
                                            if ok {
                                                loc_b2[j_idx][l] += 1;
                                                if loc_b2[j_idx][l] <= 32 {
                                                    let (bk, bpt, bll) = fill_free_slots_97(
                                                        &ks[0..l], l,
                                                        &|ksl| decrypt_autokey_97(rt, false, true, ct_i, alpha, mode3, l, ksl),
                                                        lm,
                                                    );
                                                    push_top(&mut loc_top_b[j_idx], HitRecord {
                                                        part: "PartB2_CT_Autokey",
                                                        desc: format!("bank/CT-AK/{}/{}/Trans->Sub/L={}", alpha.name, mtag, l),
                                                        param: l,
                                                        delta: 0,
                                                        route_id: r_idx as i32,
                                                        col_perm: Vec::new(),
                                                        unk_ll: bll,
                                                        unk_ioc: unknown_ioc(&bpt),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        key: bk,
                                                        pt: bpt,
                                                    }, 8);
                                                }
                                            }
                                        }

                                        // 3. B1 PT-Autokey Trans->Sub (precomputed u0 + hoisted 2-pair early rejection!)
                                        {
                                            let u0 = &jc.ts_ptak_u0[ai][mode3][l];
                                            let (a1, b1) = ts_p1[l];
                                            let (a2, b2) = ts_p2[l];
                                            let s_row = &ts_slots[l];
                                            let d_row = &ts_div[l];
                                            let ka1 = req_primer_from_u0(u0[z24[a1 as usize]], cvals[a1 as usize], mode3, d_row[a1 as usize]);
                                            let kb1 = req_primer_from_u0(u0[z24[b1 as usize]], cvals[b1 as usize], mode3, d_row[b1 as usize]);
                                            if ka1 == kb1 {
                                                let ka2 = req_primer_from_u0(u0[z24[a2 as usize]], cvals[a2 as usize], mode3, d_row[a2 as usize]);
                                                let kb2 = req_primer_from_u0(u0[z24[b2 as usize]], cvals[b2 as usize], mode3, d_row[b2 as usize]);
                                                if ka2 == kb2 {
                                                    let mut ks = [255u8; 16];
                                                    let mut ok = true;
                                                    for k in 0..24 {
                                                        let sl = s_row[k] as usize;
                                                        let kv = req_primer_from_u0(u0[z24[k]], cvals[k], mode3, d_row[k]);
                                                        if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                                                        ks[sl] = kv;
                                                    }
                                                    if ok {
                                                        loc_b1[j_idx][l] += 1;
                                                        if loc_b1[j_idx][l] <= 32 {
                                                            let (bk, bpt, bll) = fill_free_slots_97(
                                                                &ks[0..l], l,
                                                                &|ksl| decrypt_autokey_97(rt, false, false, ct_i, alpha, mode3, l, ksl),
                                                                lm,
                                                            );
                                                            push_top(&mut loc_top_b[j_idx], HitRecord {
                                                                part: "PartB1_PT_Autokey",
                                                                desc: format!("bank/PT-AK/{}/{}/Trans->Sub/L={}", alpha.name, mtag, l),
                                                                param: l,
                                                                delta: 0,
                                                                route_id: r_idx as i32,
                                                                col_perm: Vec::new(),
                                                                unk_ll: bll,
                                                                unk_ioc: unknown_ioc(&bpt),
                                                                ene_hits: 13,
                                                                bc_hits: 11,
                                                                key: bk,
                                                                pt: bpt,
                                                            }, 8);
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                        // 4. B1 PT-Autokey Sub->Trans (2 zero-parameter crib chains reject 675/676 before unfolding!)
                                        {
                                            let ((u_s1, st1), (u_s2, st2)) = chains_ref[l];
                                            let mut p_cur1 = cr_u[u_s1];
                                            let mut pos1 = u_s1;
                                            for _ in 0..st1 {
                                                pos1 += l;
                                                p_cur1 = d_lut[ct_i[rt[pos1] as usize] as usize][p_cur1 as usize];
                                            }
                                            if p_cur1 == cr_u[pos1] {
                                                let mut p_cur2 = cr_u[u_s2];
                                                let mut pos2 = u_s2;
                                                for _ in 0..st2 {
                                                    pos2 += l;
                                                    p_cur2 = d_lut[ct_i[rt[pos2] as usize] as usize][p_cur2 as usize];
                                                }
                                                if p_cur2 == cr_u[pos2] {
                                                    let mut mid = [0u8; N];
                                                    for u in 0..N { mid[u] = ct_i[rt[u] as usize]; }
                                                    let mut u0 = [0u8; N];
                                                    build_pt_autokey_u0(&mid, N, mode3, l, &mut u0);
                                                    let s_row = &rp24_ref.st_slots[l];
                                                    let d_row = &rp24_ref.st_div[l];
                                                    let mut ks = [255u8; 16];
                                                    let mut ok = true;
                                                    for k in 0..24 {
                                                        let u = U24[k];
                                                        let sl = s_row[k] as usize;
                                                        let kv = req_primer_from_u0(u0[u], cvals[k], mode3, d_row[k]);
                                                        if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                                                        ks[sl] = kv;
                                                    }
                                                    if ok {
                                                        loc_b1[j_idx][l] += 1;
                                                        if loc_b1[j_idx][l] <= 32 {
                                                            let (bk, bpt, bll) = fill_free_slots_97(
                                                                &ks[0..l], l,
                                                                &|ksl| decrypt_autokey_97(rt, true, false, ct_i, alpha, mode3, l, ksl),
                                                                lm,
                                                            );
                                                            push_top(&mut loc_top_b[j_idx], HitRecord {
                                                                part: "PartB1_PT_Autokey",
                                                                desc: format!("bank/PT-AK/{}/{}/Sub->Trans/L={}", alpha.name, mtag, l),
                                                                param: l,
                                                                delta: 0,
                                                                route_id: r_idx as i32,
                                                                col_perm: Vec::new(),
                                                                unk_ll: bll,
                                                                unk_ioc: unknown_ioc(&bpt),
                                                                ene_hits: 13,
                                                                bc_hits: 11,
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
                }

                for j_idx in 0..n_jobs {
                    let mut g = accs_ref[j_idx].lock().unwrap();
                    for p in 1..=15 {
                        g.a1_block_prog_by_p[p] += loc_a1[j_idx][p];
                        g.a2_lin_prog_by_p[p] += loc_a2[j_idx][p];
                        g.b1_pt_ak_by_l[p] += loc_b1[j_idx][p];
                        g.b2_ct_ak_by_l[p] += loc_b2[j_idx][p];
                    }
                    g.a1_hold_sat += loc_a1_hsat[j_idx];
                    if let Some(c) = loc_a1_hbest[j_idx].take() {
                        if g.a1_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                            g.a1_hold_best = Some(c);
                        }
                    }
                    for h in loc_top_a[j_idx].drain(..) { push_top(&mut g.part_a_top, h, 8); }
                    for h in loc_top_b[j_idx].drain(..) { push_top(&mut g.part_b_top, h, 8); }
                }
            });
        }
    });
    println!(
        "  [Rust] Parts A & B (105,982 routes x BlockProg/LinearProg p=1..15 & PT/CT-Autokey L=1..15 across {} jobs) done in {:.2}s",
        n_jobs, t_ab.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 2: PART C — Wide Single Columnar w = 9..14 (all w! up to 14! = 87.2B, fwd & inv)
    //   - C1: BlockProg (p = 1..12, delta = 1..25) x {Sub->Trans, Trans->Sub}
    //   - C2: Trans->Sub x {PT-Autokey, CT-Autokey} (L = 1..12)
    // ========================================================================
    let t_c = Instant::now();
    let crib_blocks_24 = [(ENE_START, ENE_START + ENE_LEN - 1), (BC_START, BC_START + BC_LEN - 1)];
    let col_plans: Vec<WideColPlan> = (9..=14usize).map(|w| WideColPlan::build(N, w, &U24)).collect();

    let mut tasks_c = Vec::new();
    for j_idx in 0..n_jobs {
        for w_idx in 0..col_plans.len() {
            for ai in 0..2 {
                for &invert in &[false, true] {
                    tasks_c.push((j_idx, w_idx, ai, invert));
                }
            }
        }
    }

    let next_tc = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_tc;
            let tasks_ref = &tasks_c;
            let cplans_ref = &col_plans;
            let accs_ref = &accs;

            s.spawn(move || {
                let mut chits = Vec::new();
                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= tasks_ref.len() { break; }
                    let (j_idx, w_idx, ai, invert) = tasks_ref[tid];
                    let cplan = &cplans_ref[w_idx];
                    let w = cplan.w;
                    let jc = &jobs[j_idx];
                    let ct_i = &jc.ct_aidx[ai];
                    let cvals = &jc.crib24_vals[ai];
                    let cr_u = &jc.crib_at_u[ai];
                    let alpha = &alphas[ai];
                    let dtag = if !invert { "fwd" } else { "inv" };

                    let mut loc_c1 = [0u64; 13];
                    let mut loc_c2_pt = [0u64; 13];
                    let mut loc_c2_ct = [0u64; 13];
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    // 1. C1: BlockProg (p = 1..12, delta = 1..25, mode2 in 0..2 covers Vig/Beau/Var!)
                    for mode2 in 0..2usize {
                        let mtag = if mode2 == 0 { "Vig" } else { "Beau" };
                        for p in 1..=12usize {
                            for delta in 1..=25usize {
                                // 1a. Sub->Trans
                                chits.clear();
                                if !invert {
                                    let mut eff24 = [0u8; 24];
                                    for k in 0..24 {
                                        let sh = ((U24[k] / p) * delta) % 26;
                                        eff24[k] = if mode2 == 0 {
                                            ((cvals[k] as usize + sh) % 26) as u8
                                        } else {
                                            ((cvals[k] as usize + 26 - sh) % 26) as u8
                                        };
                                    }
                                    cplan.solve_fwd_sub_trans_eff(mode2, p, ct_i, &eff24, &mut chits);
                                } else {
                                    let mut eff_u = [255u8; N];
                                    for k in 0..24 {
                                        let u = U24[k];
                                        let sh = ((u / p) * delta) % 26;
                                        eff_u[u] = if mode2 == 0 {
                                            ((cvals[k] as usize + sh) % 26) as u8
                                        } else {
                                            ((cvals[k] as usize + 26 - sh) % 26) as u8
                                        };
                                    }
                                    cplan.solve_inv_blocks(&crib_blocks_24, true, false, false, false, mode2, p, ct_i, ct_i, &eff_u, &mut chits);
                                }
                                for (hi, &(ref ka, ref ord)) in chits.iter().enumerate() {
                                    loc_c1[p] += 1;
                                    if hi < 8 {
                                        let mut rt = [0u8; N];
                                        build_columnar_route(N, w, ord, invert, &mut rt);
                                        let (bk, bpt, bll) = fill_free_slots_97(
                                            &ka[0..p], p,
                                            &|ksl| decrypt_prog_97(&rt, true, false, ct_i, alpha, mode2, p, delta, ksl),
                                            lm,
                                        );
                                        push_top(&mut loc_top, HitRecord {
                                            part: "PartC1_WideCol_BlockProg",
                                            desc: format!("col_w{}_{}/BlockProg/{}/{}/Sub->Trans/p={}/d={}", w, dtag, alpha.name, mtag, p, delta),
                                            param: p,
                                            delta,
                                            route_id: -1,
                                            col_perm: ord.clone(),
                                            unk_ll: bll,
                                            unk_ioc: unknown_ioc(&bpt),
                                            ene_hits: 13,
                                            bc_hits: 11,
                                            key: bk,
                                            pt: bpt,
                                        }, 8);
                                    }
                                }

                                // 1b. Trans->Sub
                                let mut u0 = [0u8; N];
                                for z in 0..N {
                                    let sh = (((z / p) * delta) % 26) as u8;
                                    u0[z] = DEC3_LUT[mode2][ct_i[z] as usize][sh as usize];
                                }
                                chits.clear();
                                if !invert {
                                    cplan.solve_fwd_trans_sub_u0(false, false, mode2 == 0, p, &u0, ct_i, mode2, cvals, &mut chits);
                                } else {
                                    cplan.solve_inv_blocks(&crib_blocks_24, false, false, false, mode2 == 0, mode2, p, ct_i, &u0, cr_u, &mut chits);
                                }
                                for (hi, &(ref ka, ref ord)) in chits.iter().enumerate() {
                                    loc_c1[p] += 1;
                                    if hi < 8 {
                                        let mut rt = [0u8; N];
                                        build_columnar_route(N, w, ord, invert, &mut rt);
                                        let (bk, bpt, bll) = fill_free_slots_97(
                                            &ka[0..p], p,
                                            &|ksl| decrypt_prog_97(&rt, false, false, ct_i, alpha, mode2, p, delta, ksl),
                                            lm,
                                        );
                                        push_top(&mut loc_top, HitRecord {
                                            part: "PartC1_WideCol_BlockProg",
                                            desc: format!("col_w{}_{}/BlockProg/{}/{}/Trans->Sub/p={}/d={}", w, dtag, alpha.name, mtag, p, delta),
                                            param: p,
                                            delta,
                                            route_id: -1,
                                            col_perm: ord.clone(),
                                            unk_ll: bll,
                                            unk_ioc: unknown_ioc(&bpt),
                                            ene_hits: 13,
                                            bc_hits: 11,
                                            key: bk,
                                            pt: bpt,
                                        }, 8);
                                    }
                                }
                            }
                        }
                    }

                    // 2. C2: Trans->Sub PT-Autokey & CT-Autokey (L = 1..12, all 3 modes Vig/Beau/Var!)
                    for mode3 in 0..3usize {
                        let mtag = match mode3 { 0 => "Vig", 1 => "Beau", _ => "Var" };
                        for l in 1..=12usize {
                            // PT-Autokey Trans->Sub
                            let u0_pt = &jc.ts_ptak_u0[ai][mode3][l];
                            chits.clear();
                            if !invert {
                                cplan.solve_fwd_trans_sub_u0(false, mode3 == 0, false, l, u0_pt, ct_i, mode3, cvals, &mut chits);
                            } else {
                                cplan.solve_inv_blocks(&crib_blocks_24, false, false, mode3 == 0, false, mode3, l, ct_i, u0_pt, cr_u, &mut chits);
                            }
                            for (hi, &(ref ka, ref ord)) in chits.iter().enumerate() {
                                loc_c2_pt[l] += 1;
                                if hi < 8 {
                                    let mut rt = [0u8; N];
                                    build_columnar_route(N, w, ord, invert, &mut rt);
                                    let (bk, bpt, bll) = fill_free_slots_97(
                                        &ka[0..l], l,
                                        &|ksl| decrypt_autokey_97(&rt, false, false, ct_i, alpha, mode3, l, ksl),
                                        lm,
                                    );
                                    push_top(&mut loc_top, HitRecord {
                                        part: "PartC2_WideCol_PT_Autokey",
                                        desc: format!("col_w{}_{}/PT-AK/{}/{}/Trans->Sub/L={}", w, dtag, alpha.name, mtag, l),
                                        param: l,
                                        delta: 0,
                                        route_id: -1,
                                        col_perm: ord.clone(),
                                        unk_ll: bll,
                                        unk_ioc: unknown_ioc(&bpt),
                                        ene_hits: 13,
                                        bc_hits: 11,
                                        key: bk,
                                        pt: bpt,
                                    }, 8);
                                }
                            }

                            // CT-Autokey Trans->Sub
                            let ufix_ct = &jc.ts_ctak_ufix[ai][mode3][l];
                            chits.clear();
                            if !invert {
                                cplan.solve_fwd_trans_sub_u0(true, false, false, l, ufix_ct, ct_i, mode3, cvals, &mut chits);
                            } else {
                                cplan.solve_inv_blocks(&crib_blocks_24, false, true, false, false, mode3, l, ct_i, ufix_ct, cr_u, &mut chits);
                            }
                            for (hi, &(ref ka, ref ord)) in chits.iter().enumerate() {
                                loc_c2_ct[l] += 1;
                                if hi < 8 {
                                    let mut rt = [0u8; N];
                                    build_columnar_route(N, w, ord, invert, &mut rt);
                                    let (bk, bpt, bll) = fill_free_slots_97(
                                        &ka[0..l], l,
                                        &|ksl| decrypt_autokey_97(&rt, false, true, ct_i, alpha, mode3, l, ksl),
                                        lm,
                                    );
                                    push_top(&mut loc_top, HitRecord {
                                        part: "PartC2_WideCol_CT_Autokey",
                                        desc: format!("col_w{}_{}/CT-AK/{}/{}/Trans->Sub/L={}", w, dtag, alpha.name, mtag, l),
                                        param: l,
                                        delta: 0,
                                        route_id: -1,
                                        col_perm: ord.clone(),
                                        unk_ll: bll,
                                        unk_ioc: unknown_ioc(&bpt),
                                        ene_hits: 13,
                                        bc_hits: 11,
                                        key: bk,
                                        pt: bpt,
                                    }, 8);
                                }
                            }
                        }
                    }

                    let mut g = accs_ref[j_idx].lock().unwrap();
                    for x in 1..=12 {
                        g.c1_wide_prog_by_p[x] += loc_c1[x];
                        g.c2_wide_ptak_by_l[x] += loc_c2_pt[x];
                        g.c2_wide_ctak_by_l[x] += loc_c2_ct[x];
                    }
                    for h in loc_top { push_top(&mut g.part_c_top, h, 8); }
                }
            });
        }
    });
    println!(
        "  [Rust] Part C (Wide Columnar w=9..14 all w! up to 14! = 87.2B x fwd/inv across {} jobs) done in {:.2}s",
        n_jobs, t_c.elapsed().as_secs_f64()
    );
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
    let mut routes_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t_ora = Instant::now();
    let ora_cnt = run_mini_nonper_oracle();
    println!(
        "  [Rust] Miniature N=19 w=5 (5! = 120 perms x fwd/inv x 676 keys) Prog & Autokey brute-force oracles PASS ({}/{} in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let raw_routes = fs::read(&routes_path).expect("Failed to read routes.bin");
    assert_eq!(raw_routes.len() % N, 0);
    let n_routes = raw_routes.len() / N;
    let mut routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw_routes[(r * N)..((r + 1) * N)]);
        routes.push(arr);
    }

    let alphas = [
        AlphaMap::new("STD", STD_ALPHA),
        AlphaMap::new("KRYPTOS", KRY_ALPHA),
    ];
    let lm = BigramLm::load(&lm_path);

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
        for (idx, b) in ct_s.bytes().enumerate() { ct[idx] = b - b'A'; }
        let do_hold = parts[2] == "1";

        let mut ct_aidx = [[0u8; N]; 2];
        let mut crib24_vals = [[0u8; 24]; 2];
        let mut crib_at_u = [[255u8; N]; 2];
        let mut ts_ptak_u0 = [[[[0u8; N]; 16]; 3]; 2];
        let mut ts_ctak_ufix = [[[[0u8; N]; 16]; 3]; 2];

        for ai in 0..2 {
            for z in 0..N { ct_aidx[ai][z] = alphas[ai].to_idx[ct[z] as usize]; }
            for q in 0..ENE_LEN {
                let pv = alphas[ai].to_idx[ENE_PT[q] as usize];
                crib24_vals[ai][q] = pv;
                crib_at_u[ai][ENE_START + q] = pv;
            }
            for q in 0..BC_LEN {
                let pv = alphas[ai].to_idx[BC_PT[q] as usize];
                crib24_vals[ai][ENE_LEN + q] = pv;
                crib_at_u[ai][BC_START + q] = pv;
            }
            for mode3 in 0..3 {
                for len_l in 1..=15 {
                    build_pt_autokey_u0(&ct_aidx[ai], N, mode3, len_l, &mut ts_ptak_u0[ai][mode3][len_l]);
                    for z in len_l..N {
                        ts_ctak_ufix[ai][mode3][len_l][z] =
                            DEC3_LUT[mode3][ct_aidx[ai][z] as usize][ct_aidx[ai][z - len_l] as usize];
                    }
                }
            }
        }
        jobs.push(JobCtx {
            id,
            do_holdout: do_hold,
            ct_aidx,
            crib24_vals,
            crib_at_u,
            ts_ptak_u0,
            ts_ctak_ufix,
        });
    }

    let t_all = Instant::now();
    let results = run_all_jobs(&jobs, &routes, &alphas, &lm, n_threads);
    for (j_idx, acc) in results.iter().enumerate() {
        let a1: u64 = acc.a1_block_prog_by_p[1..=15].iter().sum();
        let a2: u64 = acc.a2_lin_prog_by_p[1..=15].iter().sum();
        let b1: u64 = acc.b1_pt_ak_by_l[1..=15].iter().sum();
        let b2: u64 = acc.b2_ct_ak_by_l[1..=15].iter().sum();
        let c1: u64 = acc.c1_wide_prog_by_p[1..=12].iter().sum();
        let c2p: u64 = acc.c2_wide_ptak_by_l[1..=12].iter().sum();
        let c2c: u64 = acc.c2_wide_ctak_by_l[1..=12].iter().sum();
        println!(
            "  [Rust] [{:02}/{}] {:28} | A1_Blk={} (hold={}) A2_Lin={} | B1_PTAK={} B2_CTAK={} | C1_Prog={} C2_PT={} C2_CT={}",
            j_idx + 1, jobs.len(), jobs[j_idx].id,
            a1, acc.a1_hold_sat, a2, b1, b2, c1, c2p, c2c
        );
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, acc) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"a1_block_prog_by_p\":{},\"a1_hold_sat\":{},\"a1_hold_best\":{},\"a2_lin_prog_by_p\":{},\"part_a_top\":{},\"b1_pt_ak_by_l\":{},\"b2_ct_ak_by_l\":{},\"part_b_top\":{},\"c1_wide_prog_by_p\":{},\"c2_wide_ptak_by_l\":{},\"c2_wide_ctak_by_l\":{},\"part_c_top\":{}}}{}",
            jobs[i].id,
            fmt_u64_slice(&acc.a1_block_prog_by_p[1..=15]),
            acc.a1_hold_sat,
            fmt_opt_hit(&acc.a1_hold_best),
            fmt_u64_slice(&acc.a2_lin_prog_by_p[1..=15]),
            fmt_hit_vec(&acc.part_a_top),
            fmt_u64_slice(&acc.b1_pt_ak_by_l[1..=15]),
            fmt_u64_slice(&acc.b2_ct_ak_by_l[1..=15]),
            fmt_hit_vec(&acc.part_b_top),
            fmt_u64_slice(&acc.c1_wide_prog_by_p[1..=12]),
            fmt_u64_slice(&acc.c2_wide_ptak_by_l[1..=12]),
            fmt_u64_slice(&acc.c2_wide_ctak_by_l[1..=12]),
            fmt_hit_vec(&acc.part_c_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
