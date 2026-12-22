//! H291 Exact solver closing three remaining structural blind spots:
//!   Family 1: Periodic Affine Polyalphabetic (C_i = a_{i%p} * P_i + b_{i%p} mod 26, all 312^p keys)
//!             x 105,982 transpositions x {Trans->Sub, Sub->Trans} x {STD, KRYPTOS}^2 x p = 2..11
//!             + Blind Holdout track (BC-only p = 2..3 -> rank by unknown-73 bigram LL -> score ENE)
//!   Family 2: CBC Previous-Character Feedback + Periodic Key x 105,982 transpositions:
//!             - 2A: CT/MID-feedback (C_i = s_P*P_i + K_{i%p} + s_F*C_{i-L}, covering ALL 26^L arbitrary IVs)
//!                   x {Trans->Sub, Sub->Trans} x {STD, KRYPTOS} x 4 sign combos x L=1..12 x p=2..12
//!             - 2B: PT-feedback (MID_u = s_P*P_u + K_{u%p} + s_F*P_{u-L}) x Sub->Trans
//!                   x {STD, KRYPTOS} x 4 sign combos x (L=1..11, p=2..11, p+L<=13)
//!   Family 3: All 96 documented Sculpture / Kryptos / Berlin / Carter / Cyrillic-Projector
//!             keyword-mixed alphabets x 1,032 core routes x 4 stateful families in BOTH orders:
//!             - 3A: PT-triggered irregular key stepping (28 trigs x 3 rules x p=2..9, both orders)
//!             - 3B: CT/MID-triggered irregular key stepping (28 trigs x 3 rules x p=2..12, both orders)
//!             - 3C: Base-26 carry/borrow propagation (3 ops x LTR/RTL x p=2..12 x c0 in {0,1}, both orders)
//!             - 3D: Dynamic dual-key multiplexer (6 trigs x 9 drive/counter configs x p0,p1 in 1..7, p0+p1<=11)
//!
//! Verified at startup by 18 exhaustive N=23 brute-force oracles across all families.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const ALL26: u32 = (1u32 << 26) - 1;
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const A12: [u8; 12] = [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25];
const INV12: [u8; 12] = [1, 9, 21, 15, 3, 19, 7, 23, 11, 5, 17, 25];

const ENE_START: usize = 21;
const ENE_LEN: usize = 13;
const BC_START: usize = 63;
const BC_LEN: usize = 11;

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19]; // EASTNORTHEAST
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];         // BERLINCLOCK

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
    name: String,
    to_idx: [u8; 26],
    to_char: [u8; 26],
}

impl AlphaMap {
    fn new(name: &str, s: &str) -> Self {
        let mut to_idx = [0u8; 26];
        let mut to_char = [0u8; 26];
        for (i, b) in s.bytes().enumerate() {
            let v = b - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        Self { name: name.to_string(), to_idx, to_char }
    }
}

#[derive(Clone)]
struct HitRecord {
    family: &'static str,
    r_idx: usize,
    desc: String,
    p: usize,
    init_state: usize,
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
            .then_with(|| other.r_idx.cmp(&self.r_idx))
            .then_with(|| other.p.cmp(&self.p))
            .then_with(|| other.init_state.cmp(&self.init_state))
            .then_with(|| other.desc.cmp(&self.desc))
    }

    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        let ks: Vec<String> = self.key.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"family\":\"{}\",\"r_idx\":{},\"desc\":\"{}\",\"p\":{},\"init_state\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"key\":[{}],\"pt\":\"{}\"}}",
            self.family, self.r_idx, self.desc, self.p, self.init_state,
            self.unk_ll, self.unk_ioc, self.ene_hits, self.bc_hits, ks.join(","), pt_s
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

// ============================================================================
// FAMILY 1: Periodic Affine Polyalphabetic Helpers
// ============================================================================

fn build_diff_amask() -> [[u16; 26]; 26] {
    let mut tab = [[0u16; 26]; 26];
    for dp in 0..26usize {
        for dc in 0..26usize {
            let mut m = 0u16;
            for (k, &a) in A12.iter().enumerate() {
                if ((a as usize) * dp) % 26 == dc {
                    m |= 1u16 << k;
                }
            }
            tab[dp][dc] = m;
        }
    }
    tab
}

#[inline(always)]
fn affine_b_from_m(m_idx: usize, p0: u8, c0: u8) -> u8 {
    let prod = ((A12[m_idx] as u16) * (p0 as u16)) % 26;
    ((c0 as u16 + 26 - prod) % 26) as u8
}

#[inline(always)]
fn affine_dec_idx(ci: u8, m_idx: usize, b: u8) -> u8 {
    let diff = (ci as u16 + 26 - b as u16) % 26;
    (((INV12[m_idx] as u16) * diff) % 26) as u8
}

fn optimize_affine_columns(
    p: usize,
    col_has: &[bool; 12],
    col_p0: &[u8; 12],
    col_c0: &[u8; 12],
    col_amask: &[u16; 12],
    pt_fn: &dyn Fn(&[(usize, u8)]) -> [u8; N],
    lm: &BigramLm,
) -> (Vec<u8>, [u8; N], f64) {
    // Build allowed (m_idx, b) choices per column
    let mut choices: Vec<Vec<(usize, u8)>> = Vec::with_capacity(p);
    let mut cur: Vec<(usize, u8)> = Vec::with_capacity(p);
    for col in 0..p {
        let mut v = Vec::new();
        if col_has[col] {
            let mut am = col_amask[col];
            while am != 0 {
                let m_idx = am.trailing_zeros() as usize;
                am &= am - 1;
                let b = affine_b_from_m(m_idx, col_p0[col], col_c0[col]);
                v.push((m_idx, b));
            }
        } else {
            for m_idx in 0..12 {
                for b in 0..26u8 {
                    v.push((m_idx, b));
                }
            }
        }
        cur.push(v[0]);
        choices.push(v);
    }

    let mut best_pt = pt_fn(&cur);
    let mut best_ll = lm.score_unknown_73(&best_pt);
    let any_multi = choices.iter().any(|c| c.len() > 1);
    if any_multi {
        for _pass in 0..2 {
            for col in 0..p {
                if choices[col].len() <= 1 {
                    continue;
                }
                let mut best_pair = cur[col];
                for &cand in &choices[col] {
                    cur[col] = cand;
                    let pt = pt_fn(&cur);
                    let ll = lm.score_unknown_73(&pt);
                    if ll > best_ll {
                        best_ll = ll;
                        best_pair = cand;
                        best_pt = pt;
                    }
                }
                cur[col] = best_pair;
            }
        }
    }
    let mut key_bytes = Vec::with_capacity(2 * p);
    for &(m_idx, b) in &cur {
        key_bytes.push(A12[m_idx]);
        key_bytes.push(b);
    }
    (key_bytes, best_pt, best_ll)
}

// ============================================================================
// FAMILY 2 & 3 Shared Helpers
// ============================================================================

#[inline(always)]
fn step_rule(s: usize, triggered: bool, rule: usize, p: usize) -> usize {
    if triggered {
        match rule {
            0 => 0,
            1 => s,
            _ => (s + 2) % p,
        }
    } else {
        (s + 1) % p
    }
}

#[inline(always)]
fn dec_2mode(c_std: u8, kv: u8, alpha: &AlphaMap, mode: u8) -> u8 {
    let ci = alpha.to_idx[c_std as usize];
    let pi = if mode == 0 {
        (ci + 26 - kv) % 26
    } else {
        (kv + 26 - ci) % 26
    };
    alpha.to_char[pi as usize]
}

#[inline(always)]
fn req_key_2mode(p_std: u8, c_std: u8, alpha: &AlphaMap, mode: u8) -> u8 {
    let pi = alpha.to_idx[p_std as usize];
    let ci = alpha.to_idx[c_std as usize];
    if mode == 0 {
        (ci + 26 - pi) % 26
    } else {
        (ci + pi) % 26
    }
}

fn fill_free_slots_best(
    pt_fn: &dyn Fn(&[u8]) -> [u8; N],
    base_key: &[u8],
    len_k: usize,
    lm: &BigramLm,
) -> (Vec<u8>, [u8; N], f64) {
    let free_slots: Vec<usize> = (0..len_k).filter(|&s| base_key[s] == 255).collect();
    let mut cur_key: Vec<u8> = base_key[0..len_k]
        .iter()
        .map(|&x| if x == 255 { 0 } else { x })
        .collect();

    if free_slots.is_empty() {
        let pt = pt_fn(&cur_key);
        let ll = lm.score_unknown_73(&pt);
        return (cur_key, pt, ll);
    }
    if free_slots.len() == 1 {
        let sl = free_slots[0];
        let mut best_k = cur_key.clone();
        let mut best_pt = [0u8; N];
        let mut best_ll = f64::NEG_INFINITY;
        for v in 0..26u8 {
            cur_key[sl] = v;
            let pt = pt_fn(&cur_key);
            let ll = lm.score_unknown_73(&pt);
            if ll > best_ll {
                best_ll = ll;
                best_k = cur_key.clone();
                best_pt = pt;
            }
        }
        return (best_k, best_pt, best_ll);
    }
    if free_slots.len() == 2 {
        let (s0, s1) = (free_slots[0], free_slots[1]);
        let mut best_k = cur_key.clone();
        let mut best_pt = [0u8; N];
        let mut best_ll = f64::NEG_INFINITY;
        for v0 in 0..26u8 {
            cur_key[s0] = v0;
            for v1 in 0..26u8 {
                cur_key[s1] = v1;
                let pt = pt_fn(&cur_key);
                let ll = lm.score_unknown_73(&pt);
                if ll > best_ll {
                    best_ll = ll;
                    best_k = cur_key.clone();
                    best_pt = pt;
                }
            }
        }
        return (best_k, best_pt, best_ll);
    }
    let mut best_pt = pt_fn(&cur_key);
    let mut best_ll = lm.score_unknown_73(&best_pt);
    for _pass in 0..2 {
        for &sl in &free_slots {
            let mut best_v = cur_key[sl];
            for v in 0..26u8 {
                cur_key[sl] = v;
                let pt = pt_fn(&cur_key);
                let ll = lm.score_unknown_73(&pt);
                if ll > best_ll {
                    best_ll = ll;
                    best_v = v;
                    best_pt = pt;
                }
            }
            cur_key[sl] = best_v;
        }
    }
    (cur_key, best_pt, best_ll)
}

#[inline(always)]
fn cbc_req_key(pi: u8, ci: u8, fi: u8, s_p_neg: bool, s_f_neg: bool) -> u8 {
    // ci = (s_P * pi + kv + s_F * fi) % 26 => kv = (ci - s_P * pi - s_F * fi) % 26
    let mut acc = ci as i32;
    acc += if !s_p_neg { -(pi as i32) } else { pi as i32 };
    acc += if !s_f_neg { -(fi as i32) } else { fi as i32 };
    (((acc % 26) + 26) % 26) as u8
}

#[inline(always)]
fn cbc_dec_idx(ci: u8, kv: u8, fi: u8, s_p_neg: bool, s_f_neg: bool) -> u8 {
    // s_P * pi = ci - kv - s_F * fi
    let mut rhs = (ci as i32) - (kv as i32);
    rhs += if !s_f_neg { -(fi as i32) } else { fi as i32 };
    let val = if !s_p_neg { rhs } else { -rhs };
    (((val % 26) + 26) % 26) as u8
}

#[inline(always)]
fn cbc_req_iv(pi: u8, ci: u8, kv: u8, s_p_neg: bool, s_f_neg: bool) -> u8 {
    // s_F * iv = ci - s_P * pi - kv
    let mut rhs = (ci as i32) - (kv as i32);
    rhs += if !s_p_neg { -(pi as i32) } else { pi as i32 };
    let val = if !s_f_neg { rhs } else { -rhs };
    (((val % 26) + 26) % 26) as u8
}

fn build_28_triggers() -> (Vec<String>, Vec<u32>) {
    let mut names = Vec::with_capacity(28);
    let mut masks = Vec::with_capacity(28);
    for c in 0..26u8 {
        names.push(((b'A' + c) as char).to_string());
        masks.push(1u32 << c);
    }
    names.push("AEIOU".to_string());
    let mut mv = 0u32;
    for &b in b"AEIOU" { mv |= 1u32 << (b - b'A'); }
    masks.push(mv);

    names.push("KRYPTOS".to_string());
    let mut mk = 0u32;
    for &b in b"KRYPTOS" { mk |= 1u32 << (b - b'A'); }
    masks.push(mk);
    (names, masks)
}

fn build_6_dyn_triggers(std_a: &AlphaMap, kry_a: &AlphaMap) -> ([&'static str; 6], [u32; 6]) {
    let names = [
        "KRYPTOS_7", "VOWELS_5", "FIRST_HALF_AM", "STD_ODD", "KRY_ODD", "YARLW_5",
    ];
    let mut masks = [0u32; 6];
    for &b in b"KRYPTOS" { masks[0] |= 1u32 << (b - b'A'); }
    for &b in b"AEIOU" { masks[1] |= 1u32 << (b - b'A'); }
    for c in 0..13u8 { masks[2] |= 1u32 << c; }
    for c in 0..26u8 {
        if std_a.to_idx[c as usize] % 2 == 1 { masks[3] |= 1u32 << c; }
        if kry_a.to_idx[c as usize] % 2 == 1 { masks[4] |= 1u32 << c; }
    }
    for &b in b"YARLW" { masks[5] |= 1u32 << (b - b'A'); }
    (names, masks)
}

#[inline]
fn propagate_and_check_dom(dom: &mut [u32; 12], req_mask: u32, p: usize) -> bool {
    loop {
        let mut u_all = 0u32;
        let mut sing_req = 0u32;
        for i in 0..p {
            let d = dom[i];
            if d == 0 { return false; }
            u_all |= d;
            if (d & (d - 1)) == 0 {
                sing_req |= d & req_mask;
            }
        }
        if (u_all & req_mask) != req_mask {
            return false;
        }
        let unplaced = req_mask & !sing_req;
        if unplaced == 0 {
            return true;
        }
        let rem_cnt = unplaced.count_ones() as usize;
        let mut cap_idx = [0usize; 12];
        let mut cap_len = 0usize;
        for i in 0..p {
            let d = dom[i];
            if (d & (d - 1)) != 0 && (d & unplaced) != 0 {
                cap_idx[cap_len] = i;
                cap_len += 1;
            }
        }
        if cap_len < rem_cnt {
            return false;
        }
        let mut changed = false;
        if cap_len == rem_cnt {
            for k in 0..cap_len {
                let j = cap_idx[k];
                let nd = dom[j] & unplaced;
                if nd != dom[j] {
                    dom[j] = nd;
                    changed = true;
                }
            }
        }
        if !changed {
            return true;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn domain_dfs_subspan(
    z: usize,
    z_last: usize,
    st: usize,
    dom: &[u32; 12],
    req_z: &[u8],
    pt_z: &[u8],
    tkv: &[u32],
    req_mask: u32,
    trig_mask: u32,
    rule: usize,
    p: usize,
    out_doms: &mut Vec<(usize, [u32; 12])>,
    s_first: usize,
) {
    if z > z_last {
        out_doms.push((s_first, *dom));
        return;
    }
    let rk = req_z[z];
    if rk != 255 {
        let bit = 1u32 << rk;
        if (dom[st] & bit) == 0 { return; }
        let mut ndom = *dom;
        ndom[st] = bit;
        if !propagate_and_check_dom(&mut ndom, req_mask, p) { return; }
        let tr = ((trig_mask >> pt_z[z]) & 1) != 0;
        let ns = step_rule(st, tr, rule, p);
        domain_dfs_subspan(z + 1, z_last, ns, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first);
    } else {
        let tm = tkv[z];
        let m0 = dom[st] & !tm;
        let m1 = dom[st] & tm;
        let ns0 = (st + 1) % p;
        let ns1 = step_rule(st, true, rule, p);
        if ns0 == ns1 {
            let mc = m0 | m1;
            if mc != 0 {
                let mut ndom = *dom;
                ndom[st] = mc;
                if propagate_and_check_dom(&mut ndom, req_mask, p) {
                    domain_dfs_subspan(z + 1, z_last, ns0, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first);
                }
            }
        } else {
            if m0 != 0 {
                let mut ndom = *dom;
                ndom[st] = m0;
                if propagate_and_check_dom(&mut ndom, req_mask, p) {
                    domain_dfs_subspan(z + 1, z_last, ns0, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first);
                }
            }
            if m1 != 0 {
                let mut ndom = *dom;
                ndom[st] = m1;
                if propagate_and_check_dom(&mut ndom, req_mask, p) {
                    domain_dfs_subspan(z + 1, z_last, ns1, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn full_causal_dfs_from_dom(
    z: usize,
    n_len: usize,
    st: usize,
    z_first: usize,
    s_first: usize,
    stream_ct: &[u8],
    req_z: &[u8],
    pt_z: &[u8],
    dom: &[u32; 12],
    alpha: &AlphaMap,
    mode: u8,
    trig_mask: u32,
    rule: usize,
    p: usize,
    s0: usize,
    key: &mut [u8; 12],
    out_sols: &mut Vec<(usize, [u8; 12])>,
) {
    if z == z_first && st != s_first { return; }
    if z == n_len {
        out_sols.push((s0, *key));
        return;
    }
    let rk = req_z[z];
    if rk != 255 {
        if ((dom[st] >> rk) & 1) == 0 { return; }
        let tr = ((trig_mask >> pt_z[z]) & 1) != 0;
        let ns = step_rule(st, tr, rule, p);
        if key[st] != 255 {
            if key[st] == rk {
                full_causal_dfs_from_dom(z + 1, n_len, ns, z_first, s_first, stream_ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols);
            }
        } else {
            key[st] = rk;
            full_causal_dfs_from_dom(z + 1, n_len, ns, z_first, s_first, stream_ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols);
            key[st] = 255;
        }
    } else if key[st] != 255 {
        let pch = dec_2mode(stream_ct[z], key[st], alpha, mode);
        let tr = ((trig_mask >> pch) & 1) != 0;
        let ns = step_rule(st, tr, rule, p);
        full_causal_dfs_from_dom(z + 1, n_len, ns, z_first, s_first, stream_ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols);
    } else {
        let mut cm = dom[st];
        while cm != 0 {
            let kv = cm.trailing_zeros() as u8;
            cm &= cm - 1;
            key[st] = kv;
            let pch = dec_2mode(stream_ct[z], kv, alpha, mode);
            let tr = ((trig_mask >> pch) & 1) != 0;
            let ns = step_rule(st, tr, rule, p);
            full_causal_dfs_from_dom(z + 1, n_len, ns, z_first, s_first, stream_ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols);
        }
        key[st] = 255;
    }
}

#[inline(always)]
fn carry_req_step(pv: u8, cv: u8, c_in: u8, op: u8) -> (u8, u8) {
    match op {
        0 => {
            let sum_pc = pv + c_in;
            let kv = (cv + 26 - (sum_pc % 26)) % 26;
            let c_out = (pv + kv + c_in) / 26;
            (kv, c_out)
        }
        1 => {
            let kv = (pv + 52 - c_in - cv) % 26;
            let c_out = if (pv as i32) - (kv as i32) - (c_in as i32) < 0 { 1 } else { 0 };
            (kv, c_out)
        }
        _ => {
            let kv = (cv + pv + c_in) % 26;
            let c_out = if (kv as i32) - (pv as i32) - (c_in as i32) < 0 { 1 } else { 0 };
            (kv, c_out)
        }
    }
}

#[inline(always)]
fn carry_dec_step(cv: u8, kv: u8, c_in: u8, op: u8) -> (u8, u8) {
    match op {
        0 => {
            let d = (cv as i32) - (kv as i32) - (c_in as i32);
            let pv = ((d % 26) + 26) % 26;
            let c_out = ((pv as u8) + kv + c_in) / 26;
            (pv as u8, c_out)
        }
        1 => {
            let s = (cv as u16) + (kv as u16) + (c_in as u16);
            let pv = (s % 26) as u8;
            let c_out = if (pv as i32) - (kv as i32) - (c_in as i32) < 0 { 1 } else { 0 };
            (pv, c_out)
        }
        _ => {
            let d = (kv as i32) - (cv as i32) - (c_in as i32);
            let pv = (((d % 26) + 26) % 26) as u8;
            let c_out = if (kv as i32) - (pv as i32) - (c_in as i32) < 0 { 1 } else { 0 };
            (pv, c_out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn carry_stream_dfs(
    step_i: usize,
    n_len: usize,
    rtl: bool,
    c_cur: u8,
    stream_cidx: &[u8],
    crib_pidx: &[u8],
    res_masks: &[u32; 16],
    op: u8,
    p: usize,
    c0: u8,
    key: &mut [u8; 16],
    out_sols: &mut Vec<(u8, [u8; 16])>,
) {
    if step_i == n_len {
        out_sols.push((c0, *key));
        return;
    }
    let idx = if !rtl { step_i } else { n_len - 1 - step_i };
    let r = idx % p;
    let cv = stream_cidx[idx];
    let exp_p = crib_pidx[idx];
    if key[r] != 255 {
        let (pv, cn) = carry_dec_step(cv, key[r], c_cur, op);
        if exp_p != 255 && pv != exp_p { return; }
        carry_stream_dfs(step_i + 1, n_len, rtl, cn, stream_cidx, crib_pidx, res_masks, op, p, c0, key, out_sols);
    } else if exp_p != 255 {
        let (kv, cn) = carry_req_step(exp_p, cv, c_cur, op);
        if ((res_masks[r] >> kv) & 1) != 0 {
            key[r] = kv;
            carry_stream_dfs(step_i + 1, n_len, rtl, cn, stream_cidx, crib_pidx, res_masks, op, p, c0, key, out_sols);
            key[r] = 255;
        }
    } else {
        let mut cm = res_masks[r];
        while cm != 0 {
            let kv = cm.trailing_zeros() as u8;
            cm &= cm - 1;
            let (_, cn) = carry_dec_step(cv, kv, c_cur, op);
            key[r] = kv;
            carry_stream_dfs(step_i + 1, n_len, rtl, cn, stream_cidx, crib_pidx, res_masks, op, p, c0, key, out_sols);
        }
        key[r] = 255;
    }
}

#[allow(clippy::too_many_arguments)]
fn dual_pt_prev_dfs_seg(
    u: usize,
    u_end: usize,
    prev_p: u8,
    exp_exit_bit: u8,
    mid_ct: &[u8],
    alpha: &AlphaMap,
    mode: u8,
    tmask: u32,
    p0: usize,
    p1: usize,
    k_comb: &mut [u8; 16],
    out_keys: &mut Vec<[u8; 16]>,
) {
    if u == u_end {
        if (((tmask >> prev_p) & 1) as u8) == exp_exit_bit {
            out_keys.push(*k_comb);
        }
        return;
    }
    let b = ((tmask >> prev_p) & 1) as usize;
    let sl = if b == 0 { u % p0 } else { p0 + (u % p1) };
    if k_comb[sl] != 255 {
        let pch = dec_2mode(mid_ct[u], k_comb[sl], alpha, mode);
        dual_pt_prev_dfs_seg(u + 1, u_end, pch, exp_exit_bit, mid_ct, alpha, mode, tmask, p0, p1, k_comb, out_keys);
    } else {
        for kv in 0..26u8 {
            k_comb[sl] = kv;
            let pch = dec_2mode(mid_ct[u], kv, alpha, mode);
            dual_pt_prev_dfs_seg(u + 1, u_end, pch, exp_exit_bit, mid_ct, alpha, mode, tmask, p0, p1, k_comb, out_keys);
        }
        k_comb[sl] = 255;
    }
}

// ============================================================================
// Runtime Small-Scale Exhaustive Brute-Force Oracles (18 Checks at N = 23)
// ============================================================================

fn run_small_scale_oracles(std_a: &AlphaMap, kry_a: &AlphaMap, diff_amask: &[[u16; 26]; 26]) -> usize {
    let n_sm = 23usize;
    let ct: [u8; 23] = [
        19, 4, 14, 21, 7, 2, 11, 25, 8, 16, 3, 22, 10, 5, 18, 1, 24, 9, 13, 0, 20, 6, 15,
    ];
    let scattered: [(usize, u8); 7] = [
        (1, 4), (5, 0), (9, 18), (12, 19), (15, 1), (18, 4), (20, 17),
    ];
    let mut verified = 0usize;

    // 1. Oracle Fam 1 (4 checks): Periodic Affine p=2 across all 4 {STD, KRY}^2 pairs vs 312^2 = 97,344 brute force
    let pair_alphas = [(std_a, std_a), (kry_a, kry_a), (std_a, kry_a), (kry_a, std_a)];
    for &(ap, ac) in &pair_alphas {
        let p = 2usize;
        let mut bf_cnt = 0u64;
        for m0 in 0..12 {
            for b0 in 0..26u8 {
                for m1 in 0..12 {
                    for b1 in 0..26u8 {
                        let ok = scattered.iter().all(|&(z, p_std)| {
                            let pi = ap.to_idx[p_std as usize];
                            let ci = ac.to_idx[ct[z] as usize];
                            let (m, b) = if z % 2 == 0 { (m0, b0) } else { (m1, b1) };
                            (((A12[m] as u16) * (pi as u16) + (b as u16)) % 26) as u8 == ci
                        });
                        if ok { bf_cnt += 1; }
                    }
                }
            }
        }
        let mut col_has = [false; 12];
        let mut col_p0 = [0u8; 12];
        let mut col_c0 = [0u8; 12];
        let mut col_amask = [0u16; 12];
        let mut ok_fast = true;
        for &(z, p_std) in &scattered {
            let col = z % p;
            let pi = ap.to_idx[p_std as usize];
            let ci = ac.to_idx[ct[z] as usize];
            if !col_has[col] {
                col_has[col] = true;
                col_p0[col] = pi;
                col_c0[col] = ci;
                col_amask[col] = 0x0FFF;
            } else {
                let dp = ((pi + 26 - col_p0[col]) % 26) as usize;
                let dc = ((ci + 26 - col_c0[col]) % 26) as usize;
                col_amask[col] &= diff_amask[dp][dc];
                if col_amask[col] == 0 {
                    ok_fast = false;
                    break;
                }
            }
        }
        let fast_cnt: u64 = if !ok_fast {
            0
        } else {
            (0..p).map(|c| if col_has[c] { col_amask[c].count_ones() as u64 } else { 312 }).product()
        };
        assert_eq!(fast_cnt, bf_cnt, "Oracle Affine mismatch");
        verified += 1;
    }

    // 2. Oracle Fam 2A (4 checks): CBC CT-feedback arbitrary IV (p=2, L=2, all 26^4 (K, IV) pairs)
    for sp_neg in [false, true] {
        for sf_neg in [false, true] {
            let p = 2usize;
            let lag = 2usize;
            let mut bf_keys = HashSet::new();
            for k0 in 0..26u8 {
                for k1 in 0..26u8 {
                    for iv0 in 0..26u8 {
                        for iv1 in 0..26u8 {
                            let key = [k0, k1];
                            let iv = [iv0, iv1];
                            let ok = scattered.iter().all(|&(z, p_std)| {
                                let ci = kry_a.to_idx[ct[z] as usize];
                                let fi = if z >= lag { kry_a.to_idx[ct[z - lag] as usize] } else { iv[z] };
                                let pi = cbc_dec_idx(ci, key[z % p], fi, sp_neg, sf_neg);
                                kry_a.to_char[pi as usize] == p_std
                            });
                            if ok {
                                bf_keys.insert(key);
                            }
                        }
                    }
                }
            }
            let mut fast_keys = HashSet::new();
            let mut ks = [255u8; 2];
            let mut ok = true;
            for &(z, p_std) in &scattered {
                if z < lag { continue; } // arbitrary IV absorbs z < lag!
                let pi = kry_a.to_idx[p_std as usize];
                let ci = kry_a.to_idx[ct[z] as usize];
                let fi = kry_a.to_idx[ct[z - lag] as usize];
                let kv = cbc_req_key(pi, ci, fi, sp_neg, sf_neg);
                let sl = z % p;
                if ks[sl] != 255 && ks[sl] != kv {
                    ok = false;
                    break;
                }
                ks[sl] = kv;
            }
            if ok {
                let mut cands = vec![ks];
                for sl in 0..p {
                    if cands[0][sl] == 255 {
                        let mut nxt = Vec::new();
                        for ca in &cands {
                            for v in 0..26u8 { let mut cl = *ca; cl[sl] = v; nxt.push(cl); }
                        }
                        cands = nxt;
                    }
                }
                for ca in cands { fast_keys.insert(ca); }
            }
            assert_eq!(fast_keys, bf_keys, "Oracle CBC-CT arbitrary IV mismatch");
            verified += 1;
        }
    }

    // 3. Oracle Fam 2B (4 checks): CBC PT-feedback (p=3, L=2, contiguous blocks 4..9 and 15..20)
    let pt_blocks: [(usize, u8); 10] = [
        (4, 4), (5, 0), (6, 18), (7, 19), (8, 13),
        (15, 1), (16, 4), (17, 17), (18, 11), (19, 8),
    ];
    // Plant a valid ciphertext for each sign combo and verify exact unique recovery vs 26^3 * 26^2 brute force
    for (idx_s, &(sp_neg, sf_neg)) in [(false, false), (false, true), (true, false), (true, true)].iter().enumerate() {
        let p = 3usize;
        let lag = 2usize;
        let true_k = [(3 + idx_s as u8) % 26, (17 + idx_s as u8) % 26, (9 + idx_s as u8) % 26];
        let true_iv = [5u8, 12u8];
        let mut true_pt_i = [0u8; 23];
        for u in 0..n_sm {
            true_pt_i[u] = ((u * 7 + 3) % 26) as u8;
        }
        for &(u, ps) in &pt_blocks {
            true_pt_i[u] = ps;
        }
        let mut syn_c = [0u8; 23];
        for u in 0..n_sm {
            let fi = if u >= lag { true_pt_i[u - lag] } else { true_iv[u] };
            let mut v = true_k[u % p] as i32;
            v += if !sp_neg { true_pt_i[u] as i32 } else { -(true_pt_i[u] as i32) };
            v += if !sf_neg { fi as i32 } else { -(fi as i32) };
            syn_c[u] = (((v % 26) + 26) % 26) as u8;
        }
        let mut bf_keys = HashSet::new();
        for k0 in 0..26u8 {
            for k1 in 0..26u8 {
                for k2 in 0..26u8 {
                    let key = [k0, k1, k2];
                    // From block 1 (4..9), forward propagate 9..20 without needing IV!
                    // Also check all IVs (iv0, iv1) for completeness:
                    let mut any_iv = false;
                    for iv0 in 0..26u8 {
                        for iv1 in 0..26u8 {
                            let mut dec_p = [0u8; 23];
                            for u in 0..n_sm {
                                let fi = if u >= lag { dec_p[u - lag] } else if u == 0 { iv0 } else { iv1 };
                                dec_p[u] = cbc_dec_idx(syn_c[u], key[u % p], fi, sp_neg, sf_neg);
                            }
                            if pt_blocks.iter().all(|&(u, ps)| dec_p[u] == ps) {
                                any_iv = true;
                                break;
                            }
                        }
                        if any_iv { break; }
                    }
                    if any_iv {
                        bf_keys.insert(key);
                    }
                }
            }
        }
        // Fast exact solver: block 1 has len 5, lag=2 => 5-2 = 3 consecutive equations (u=6,7,8), pinning all p=3 slots!
        let mut ks = [255u8; 3];
        let mut ok = true;
        for u in (4 + lag)..=8 {
            let pi = true_pt_i[u];
            let fi = true_pt_i[u - lag];
            let kv = cbc_req_key(pi, syn_c[u], fi, sp_neg, sf_neg);
            if ks[u % p] != 255 && ks[u % p] != kv { ok = false; break; }
            ks[u % p] = kv;
        }
        if ok {
            for u in (15 + lag)..=19 {
                let pi = true_pt_i[u];
                let fi = true_pt_i[u - lag];
                let kv = cbc_req_key(pi, syn_c[u], fi, sp_neg, sf_neg);
                if ks[u % p] != 255 && ks[u % p] != kv { ok = false; break; }
            }
        }
        let mut fast_keys = HashSet::new();
        if ok {
            let mut dec_p = [0u8; 23];
            for u in 4..=8 { dec_p[u] = true_pt_i[u]; }
            for u in 9..=19 {
                dec_p[u] = cbc_dec_idx(syn_c[u], ks[u % p], dec_p[u - lag], sp_neg, sf_neg);
            }
            if (15..=19).all(|u| dec_p[u] == true_pt_i[u]) {
                fast_keys.insert(ks);
            }
        }
        assert!(!bf_keys.is_empty());
        assert_eq!(fast_keys, bf_keys, "Oracle CBC-PT mismatch");
        verified += 1;
    }

    // 4. Oracle Fam 3 (6 checks): Keyed alphabet ("SHADOW" mixed alphabet) PT-stepping & Carry vs 26^3 brute force
    let shadow_a = AlphaMap::new("SHADOW", "SHADOWBCEFGIJKLMNPQRTUVXYZ");
    let mut req_z = [255u8; 23];
    let mut pt_z = [255u8; 23];
    let mut req_mask = 0u32;
    for &(z, pch) in &scattered {
        let kv = req_key_2mode(pch, ct[z], &shadow_a, 1);
        req_z[z] = kv;
        pt_z[z] = pch;
        req_mask |= 1u32 << kv;
    }
    let z_first = scattered[0].0;
    let z_last = scattered[scattered.len() - 1].0;
    let p = 3usize;
    let tmask = (1u32 << 0) | (1u32 << 4) | (1u32 << 18);
    for rule in 0..3 {
        let mut bf_set = HashSet::new();
        for s0 in 0..p {
            for k0 in 0..26u8 {
                for k1 in 0..26u8 {
                    for k2 in 0..26u8 {
                        let key = [k0, k1, k2];
                        let mut s = s0;
                        let mut ok = true;
                        for z in 0..n_sm {
                            let pch = dec_2mode(ct[z], key[s], &shadow_a, 1);
                            if pt_z[z] != 255 && pch != pt_z[z] { ok = false; break; }
                            s = step_rule(s, ((tmask >> pch) & 1) != 0, rule, p);
                        }
                        if ok { bf_set.insert((s0, key)); }
                    }
                }
            }
        }
        let mut sol_set = HashSet::new();
        if (req_mask.count_ones() as usize) <= p {
            let mut tkv = [0u32; 23];
            for z in z_first..=z_last {
                if req_z[z] == 255 {
                    let mut mm = 0u32;
                    for kv in 0..26u8 {
                        let pch = dec_2mode(ct[z], kv, &shadow_a, 1);
                        if ((tmask >> pch) & 1) != 0 { mm |= 1u32 << kv; }
                    }
                    tkv[z] = mm;
                }
            }
            let mut init_dom = [ALL26; 12];
            if (req_mask.count_ones() as usize) == p {
                for j in 0..p { init_dom[j] = req_mask; }
            }
            let mut dom_hits = Vec::new();
            for sf in 0..p {
                let mut d0 = init_dom;
                if propagate_and_check_dom(&mut d0, req_mask, p) {
                    domain_dfs_subspan(z_first, z_last, sf, &d0, &req_z, &pt_z, &tkv, req_mask, tmask, rule, p, &mut dom_hits, sf);
                }
            }
            let mut raw = Vec::new();
            for (sf, dom) in dom_hits {
                for s0 in 0..p {
                    let mut kw = [255u8; 12];
                    full_causal_dfs_from_dom(0, n_sm, s0, z_first, sf, &ct, &req_z, &pt_z, &dom, &shadow_a, 1, tmask, rule, p, s0, &mut kw, &mut raw);
                }
            }
            for (s0, ka) in raw {
                let mut cands = vec![[ka[0], ka[1], ka[2]]];
                for sl in 0..p {
                    if cands[0][sl] == 255 {
                        let mut nxt = Vec::new();
                        for ca in &cands {
                            for v in 0..26u8 { let mut cl = *ca; cl[sl] = v; nxt.push(cl); }
                        }
                        cands = nxt;
                    }
                }
                for ca in cands { sol_set.insert((s0, ca)); }
            }
        }
        assert_eq!(sol_set, bf_set, "Oracle Keyed-Alpha PT-step mismatch");
        verified += 1;
    }
    let mut sh_cidx = [0u8; 23];
    for z in 0..n_sm { sh_cidx[z] = shadow_a.to_idx[ct[z] as usize]; }
    let mut sh_pidx = [255u8; 23];
    for &(z, pch) in &scattered { sh_pidx[z] = shadow_a.to_idx[pch as usize]; }
    for op in 0..3u8 {
        let mut bf_set = HashSet::new();
        for c0 in 0..2u8 {
            for k0 in 0..26u8 {
                for k1 in 0..26u8 {
                    for k2 in 0..26u8 {
                        let key = [k0, k1, k2];
                        let mut c = c0;
                        let mut ok = true;
                        for z in (0..n_sm).rev() {
                            let (pv, cn) = carry_dec_step(sh_cidx[z], key[z % p], c, op);
                            if sh_pidx[z] != 255 && pv != sh_pidx[z] { ok = false; break; }
                            c = cn;
                        }
                        if ok { bf_set.insert((c0, key)); }
                    }
                }
            }
        }
        let mut sol_set = HashSet::new();
        let mut rm = [ALL26; 16];
        let mut ok_rm = true;
        for &(z, pch) in &scattered {
            let pv = shadow_a.to_idx[pch as usize];
            let (kv0, _) = carry_req_step(pv, sh_cidx[z], 0, op);
            let (kv1, _) = carry_req_step(pv, sh_cidx[z], 1, op);
            rm[z % p] &= (1u32 << kv0) | (1u32 << kv1);
            if rm[z % p] == 0 { ok_rm = false; break; }
        }
        if ok_rm {
            let mut raw = Vec::new();
            for c0 in 0..2u8 {
                let mut kw = [255u8; 16];
                carry_stream_dfs(0, n_sm, true, c0, &sh_cidx, &sh_pidx, &rm, op, p, c0, &mut kw, &mut raw);
            }
            for (c0, ka) in raw {
                let mut cands = vec![[ka[0], ka[1], ka[2]]];
                for sl in 0..p {
                    if cands[0][sl] == 255 {
                        let mut nxt = Vec::new();
                        for ca in &cands {
                            for v in 0..26u8 { let mut cl = *ca; cl[sl] = v; nxt.push(cl); }
                        }
                        cands = nxt;
                    }
                }
                for ca in cands { sol_set.insert((c0, ca)); }
            }
        }
        assert_eq!(sol_set, bf_set, "Oracle Keyed-Alpha Carry RTL mismatch");
        verified += 1;
    }

    verified
}

// ============================================================================
// Precomputed Outer CT Trajectories for Family 3B
// ============================================================================

struct OuterCtTraj {
    by_p: Vec<Vec<Vec<Vec<[u8; N]>>>>,
}

impl OuterCtTraj {
    fn build(ct: &[u8; N], trig_masks: &[u32]) -> Self {
        let nt = trig_masks.len();
        let mut by_p = vec![Vec::new(); 13];
        for p in 2..=12 {
            let mut tp = vec![vec![Vec::with_capacity(p); 3]; nt];
            for ti in 0..nt {
                let tm = trig_masks[ti];
                for rule in 0..3 {
                    for s0 in 0..p {
                        let mut arr = [0u8; N];
                        let mut s = s0;
                        for z in 0..N {
                            arr[z] = s as u8;
                            s = step_rule(s, ((tm >> ct[z]) & 1) != 0, rule, p);
                        }
                        tp[ti][rule].push(arr);
                    }
                }
            }
            by_p[p] = tp;
        }
        Self { by_p }
    }
}

struct JobSummary {
    id: String,
    // Family 1: Affine
    fam1_sat_settings_by_p: [u64; 12],
    fam1_sat_keys_by_p: [u64; 12],
    fam1_hold_bc_sat: u64,
    fam1_hold_best: Option<HitRecord>,
    fam1_top: Vec<HitRecord>,
    // Family 2: CBC (2A CT-feedback + 2B PT-feedback)
    fam2a_sat_by_p: [u64; 13],
    fam2b_sat_by_p: [u64; 12],
    fam2_top: Vec<HitRecord>,
    // Family 3: 96 Keyed Alphabets x 1,032 Core Routes x 4 Stateful Mechanisms
    fam3a_sat: u64,
    fam3b_sat: u64,
    fam3c_sat: u64,
    fam3d_sat: u64,
    fam3_top: Vec<HitRecord>,
    elapsed_sec: f64,
}

#[allow(clippy::too_many_arguments)]
fn solve_job(
    job_id: &str,
    ct: &[u8; N],
    do_holdout: bool,
    full_routes: &[[u8; N]],
    core_routes: &[[u8; N]],
    std_kry: &[AlphaMap; 2],
    keyed_alphas: &[AlphaMap],
    diff_amask: &[[u16; 26]; 26],
    trig28_names: &[String],
    trig28_masks: &[u32],
    dyn6_names: &[&'static str; 6],
    dyn6_masks: &[u32; 6],
    lm: &BigramLm,
    n_threads: usize,
) -> JobSummary {
    let t0 = Instant::now();
    let n_full = full_routes.len();
    let n_core = core_routes.len();
    let n_ka = keyed_alphas.len();
    let total_f3_tasks = n_ka * n_core;

    let mut cribs_24 = [(0usize, 0u8); 24];
    for k in 0..ENE_LEN { cribs_24[k] = (ENE_START + k, ENE_PT[k]); }
    for k in 0..BC_LEN { cribs_24[ENE_LEN + k] = (BC_START + k, BC_PT[k]); }

    let mut ct_sk_idx = [[0u8; N]; 2];
    let mut crib_sk_idx = [[0u8; 24]; 2];
    for ai in 0..2 {
        for z in 0..N { ct_sk_idx[ai][z] = std_kry[ai].to_idx[ct[z] as usize]; }
        for k in 0..24 { crib_sk_idx[ai][k] = std_kry[ai].to_idx[cribs_24[k].1 as usize]; }
    }

    // ========================================================================
    // PHASE 1: Families 1 & 2 across all 105,982 full_routes
    // ========================================================================
    let next_r = AtomicUsize::new(0);
    let shared_12 = Mutex::new((
        [0u64; 12], [0u64; 12], 0u64, None::<HitRecord>, Vec::<HitRecord>::new(),
        [0u64; 13], [0u64; 12], Vec::<HitRecord>::new(),
    ));

    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_r;
            let sh_ref = &shared_12;
            let ct_idx_ref = &ct_sk_idx;
            let cr_idx_ref = &crib_sk_idx;

            s.spawn(move || {
                let mut l_f1_set = [0u64; 12];
                let mut l_f1_keys = [0u64; 12];
                let mut l_f1_hsat = 0u64;
                let mut l_f1_hbest: Option<HitRecord> = None;
                let mut l_f1_top: Vec<HitRecord> = Vec::new();

                let mut l_f2a_p = [0u64; 13];
                let mut l_f2b_p = [0u64; 12];
                let mut l_f2_top: Vec<HitRecord> = Vec::new();

                loop {
                    let st = next_ref.fetch_add(256, AtomicOrdering::Relaxed);
                    if st >= n_full { break; }
                    let en = (st + 256).min(n_full);

                    for r_idx in st..en {
                        let route = &full_routes[r_idx];
                        let mut crib_z = [0usize; 24];
                        for k in 0..24 { crib_z[k] = route[cribs_24[k].0] as usize; }

                        let mut mid_sk_idx = [[0u8; N]; 2];
                        for ai in 0..2 {
                            for u in 0..N {
                                mid_sk_idx[ai][u] = ct_idx_ref[ai][route[u] as usize];
                            }
                        }

                        // ── FAMILY 1: Periodic Affine Polyalphabetic (p = 2..11 + holdout p = 2..3) ──
                        for ap_i in 0..2 {
                            let ap = &std_kry[ap_i];
                            let p_24 = &cr_idx_ref[ap_i];
                            for ac_i in 0..2 {
                                let ac = &std_kry[ac_i];
                                let c_outer = &ct_idx_ref[ac_i];
                                let c_mid = &mid_sk_idx[ac_i];

                                for ord in 0..2 {
                                    // ord 0 = Trans->Sub (pos = crib_z[k], ci = c_outer[pos])
                                    // ord 1 = Sub->Trans (pos = cribs_24[k].0, ci = c_mid[pos])
                                    for p in 2..=11 {
                                        let mut col_has = [false; 12];
                                        let mut col_p0 = [0u8; 12];
                                        let mut col_c0 = [0u8; 12];
                                        let mut col_amask = [0u16; 12];
                                        let mut ok = true;
                                        for k in 0..24 {
                                            let pos = if ord == 0 { crib_z[k] } else { cribs_24[k].0 };
                                            let col = pos % p;
                                            let pi = p_24[k];
                                            let ci = c_mid[cribs_24[k].0]; // Note: c_outer[route[u]] == c_mid[u]!
                                            if !col_has[col] {
                                                col_has[col] = true;
                                                col_p0[col] = pi;
                                                col_c0[col] = ci;
                                                col_amask[col] = 0x0FFF;
                                            } else {
                                                let dp = ((pi + 26 - col_p0[col]) % 26) as usize;
                                                let dc = ((ci + 26 - col_c0[col]) % 26) as usize;
                                                col_amask[col] &= diff_amask[dp][dc];
                                                if col_amask[col] == 0 {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                        if ok {
                                            l_f1_set[p] += 1;
                                            let n_keys: u64 = (0..p)
                                                .map(|c| if col_has[c] { col_amask[c].count_ones() as u64 } else { 312 })
                                                .product();
                                            l_f1_keys[p] += n_keys;
                                            let oname = if ord == 0 { "Trans->Sub" } else { "Sub->Trans" };
                                            let (best_k, best_pt, best_ll) = optimize_affine_columns(
                                                p, &col_has, &col_p0, &col_c0, &col_amask,
                                                &|pairs| {
                                                    let mut pt = [0u8; N];
                                                    if ord == 0 {
                                                        for u in 0..N {
                                                            let z = route[u] as usize;
                                                            let (m_idx, b) = pairs[z % p];
                                                            let pi = affine_dec_idx(c_outer[z], m_idx, b);
                                                            pt[u] = ap.to_char[pi as usize];
                                                        }
                                                    } else {
                                                        for u in 0..N {
                                                            let (m_idx, b) = pairs[u % p];
                                                            let pi = affine_dec_idx(c_mid[u], m_idx, b);
                                                            pt[u] = ap.to_char[pi as usize];
                                                        }
                                                    }
                                                    pt
                                                },
                                                lm,
                                            );
                                            push_top(&mut l_f1_top, HitRecord {
                                                family: "F1_periodic_affine",
                                                r_idx,
                                                desc: format!("{}/{}_{}", oname, ap.name, ac.name),
                                                p,
                                                init_state: 0,
                                                unk_ll: best_ll,
                                                unk_ioc: unknown_ioc(&best_pt),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                key: best_k,
                                                pt: best_pt,
                                            }, 12);
                                        }
                                    }

                                    // Holdout BC-only (11 cribs, p = 2..3) -> score ENE
                                    if do_holdout {
                                        for p in 2..=3 {
                                            let mut col_has = [false; 12];
                                            let mut col_p0 = [0u8; 12];
                                            let mut col_c0 = [0u8; 12];
                                            let mut col_amask = [0u16; 12];
                                            let mut ok = true;
                                            for k in ENE_LEN..24 {
                                                let pos = if ord == 0 { crib_z[k] } else { cribs_24[k].0 };
                                                let col = pos % p;
                                                let pi = p_24[k];
                                                let ci = c_mid[cribs_24[k].0];
                                                if !col_has[col] {
                                                    col_has[col] = true;
                                                    col_p0[col] = pi;
                                                    col_c0[col] = ci;
                                                    col_amask[col] = 0x0FFF;
                                                } else {
                                                    let dp = ((pi + 26 - col_p0[col]) % 26) as usize;
                                                    let dc = ((ci + 26 - col_c0[col]) % 26) as usize;
                                                    col_amask[col] &= diff_amask[dp][dc];
                                                    if col_amask[col] == 0 {
                                                        ok = false;
                                                        break;
                                                    }
                                                }
                                            }
                                            if ok {
                                                l_f1_hsat += 1;
                                                let oname = if ord == 0 { "Trans->Sub" } else { "Sub->Trans" };
                                                let (best_k, best_pt, best_ll) = optimize_affine_columns(
                                                    p, &col_has, &col_p0, &col_c0, &col_amask,
                                                    &|pairs| {
                                                        let mut pt = [0u8; N];
                                                        if ord == 0 {
                                                            for u in 0..N {
                                                                let z = route[u] as usize;
                                                                let (m_idx, b) = pairs[z % p];
                                                                let pi = affine_dec_idx(c_outer[z], m_idx, b);
                                                                pt[u] = ap.to_char[pi as usize];
                                                            }
                                                        } else {
                                                            for u in 0..N {
                                                                let (m_idx, b) = pairs[u % p];
                                                                let pi = affine_dec_idx(c_mid[u], m_idx, b);
                                                                pt[u] = ap.to_char[pi as usize];
                                                            }
                                                        }
                                                        pt
                                                    },
                                                    lm,
                                                );
                                                let mut eh = 0usize;
                                                for k in 0..ENE_LEN {
                                                    if best_pt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                                }
                                                let cand = HitRecord {
                                                    family: "F1_holdout_bc_to_ene",
                                                    r_idx,
                                                    desc: format!("{}/{}_{}", oname, ap.name, ac.name),
                                                    p,
                                                    init_state: 0,
                                                    unk_ll: best_ll,
                                                    unk_ioc: unknown_ioc(&best_pt),
                                                    ene_hits: eh,
                                                    bc_hits: 11,
                                                    key: best_k,
                                                    pt: best_pt,
                                                };
                                                if l_f1_hbest.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                    l_f1_hbest = Some(cand);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ── FAMILY 2A: CBC CT/MID-Feedback (L = 1..12, p = 2..12, all 26^L arbitrary IVs) ──
                        for ai in 0..2 {
                            let alpha = &std_kry[ai];
                            let p_24 = &cr_idx_ref[ai];
                            let c_outer = &ct_idx_ref[ai];
                            let c_mid = &mid_sk_idx[ai];

                            for ord in 0..2 {
                                let stream = if ord == 0 { c_outer } else { c_mid };
                                for lag in 1..=12usize {
                                    for s_idx in 0..4u8 {
                                        let sp_neg = (s_idx & 2) != 0;
                                        let sf_neg = (s_idx & 1) != 0;
                                        // Collect constraints from cribs at pos >= lag (valid for ANY IV in Z_26^L!)
                                        let mut eq_pos = [0usize; 24];
                                        let mut eq_kv = [0u8; 24];
                                        let mut n_eq = 0usize;
                                        for k in 0..24 {
                                            let pos = if ord == 0 { crib_z[k] } else { cribs_24[k].0 };
                                            if pos >= lag {
                                                let kv = cbc_req_key(p_24[k], stream[pos], stream[pos - lag], sp_neg, sf_neg);
                                                eq_pos[n_eq] = pos;
                                                eq_kv[n_eq] = kv;
                                                n_eq += 1;
                                            }
                                        }
                                        for p in 2..=12usize {
                                            let mut ks = [255u8; 16];
                                            let mut ok = true;
                                            for e in 0..n_eq {
                                                let sl = eq_pos[e] % p;
                                                if ks[sl] != 255 && ks[sl] != eq_kv[e] {
                                                    ok = false;
                                                    break;
                                                }
                                                ks[sl] = eq_kv[e];
                                            }
                                            if ok {
                                                l_f2a_p[p] += 1;
                                                let sname = match s_idx { 0 => "pp", 1 => "pm", 2 => "mp", _ => "mm" };
                                                let oname = if ord == 0 { "Trans->Sub" } else { "Sub->Trans" };
                                                // Build combined [K[0..p], IV[0..lag]]:
                                                // First test if IV=[0; lag] satisfies any cribs at pos < lag; if not, pin IV[pos] at cribs pos < lag!
                                                let mut base_comb = [255u8; 28];
                                                for sl in 0..p { base_comb[sl] = ks[sl]; }
                                                let mut zero_iv_ok = true;
                                                for k in 0..24 {
                                                    let pos = if ord == 0 { crib_z[k] } else { cribs_24[k].0 };
                                                    if pos < lag {
                                                        let kv_use = if ks[pos % p] == 255 { 0 } else { ks[pos % p] };
                                                        let req_iv = cbc_req_iv(p_24[k], stream[pos], kv_use, sp_neg, sf_neg);
                                                        if req_iv != 0 { zero_iv_ok = false; }
                                                    }
                                                }
                                                if zero_iv_ok {
                                                    for j in 0..lag { base_comb[p + j] = 0; }
                                                } else {
                                                    // Pin free key slots at pos < lag to 0 first if unassigned, then pin IV[pos] at cribs < lag
                                                    for k in 0..24 {
                                                        let pos = if ord == 0 { crib_z[k] } else { cribs_24[k].0 };
                                                        if pos < lag {
                                                            if base_comb[pos % p] == 255 { base_comb[pos % p] = 0; }
                                                            let req_iv = cbc_req_iv(p_24[k], stream[pos], base_comb[pos % p], sp_neg, sf_neg);
                                                            base_comb[p + pos] = req_iv;
                                                        }
                                                    }
                                                }
                                                let tot_len = p + lag;
                                                let (best_kiv, best_pt, best_ll) = fill_free_slots_best(
                                                    &|kiv| {
                                                        let mut dec_stream = [0u8; N];
                                                        for pos in 0..N {
                                                            let fi = if pos >= lag { stream[pos - lag] } else { kiv[p + pos] };
                                                            let pi = cbc_dec_idx(stream[pos], kiv[pos % p], fi, sp_neg, sf_neg);
                                                            dec_stream[pos] = alpha.to_char[pi as usize];
                                                        }
                                                        if ord == 0 {
                                                            let mut pt = [0u8; N];
                                                            for u in 0..N { pt[u] = dec_stream[route[u] as usize]; }
                                                            pt
                                                        } else {
                                                            dec_stream
                                                        }
                                                    },
                                                    &base_comb[0..tot_len],
                                                    tot_len,
                                                    lm,
                                                );
                                                push_top(&mut l_f2_top, HitRecord {
                                                    family: "F2A_cbc_ct_feedback",
                                                    r_idx,
                                                    desc: format!("{}/{}/{}/L={}", oname, alpha.name, sname, lag),
                                                    p,
                                                    init_state: lag,
                                                    unk_ll: best_ll,
                                                    unk_ioc: unknown_ioc(&best_pt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: best_kiv,
                                                    pt: best_pt,
                                                }, 12);
                                            }
                                        }
                                    }
                                }
                            }

                            // ── FAMILY 2B: CBC PT-Feedback x Sub->Trans (L=1..11, p=2..11, p+L<=13) ──
                            for lag in 1..=11usize {
                                let p_max = (13 - lag).min(11);
                                if p_max < 2 { continue; }
                                for s_idx in 0..4u8 {
                                    let sp_neg = (s_idx & 2) != 0;
                                    let sf_neg = (s_idx & 1) != 0;

                                    // Compute required key values inside ENE[21+lag..=33] and BC[63+lag..=73]
                                    let mut ene_kv = [0u8; 13];
                                    for off in lag..ENE_LEN {
                                        let u = ENE_START + off;
                                        ene_kv[off] = cbc_req_key(p_24[off], c_mid[u], p_24[off - lag], sp_neg, sf_neg);
                                    }
                                    let mut bc_kv = [0u8; 11];
                                    if lag < BC_LEN {
                                        for off in lag..BC_LEN {
                                            let u = BC_START + off;
                                            bc_kv[off] = cbc_req_key(p_24[ENE_LEN + off], c_mid[u], p_24[ENE_LEN + off - lag], sp_neg, sf_neg);
                                        }
                                    }

                                    for p in 2..=p_max {
                                        // Since p <= 13 - lag, ENE[21+lag..=33] pins ALL p residues!
                                        let mut ks = [255u8; 12];
                                        let mut ok = true;
                                        for off in lag..ENE_LEN {
                                            let sl = (ENE_START + off) % p;
                                            let kv = ene_kv[off];
                                            if ks[sl] != 255 && ks[sl] != kv { ok = false; break; }
                                            ks[sl] = kv;
                                        }
                                        if !ok { continue; }
                                        if lag < BC_LEN {
                                            for off in lag..BC_LEN {
                                                let sl = (BC_START + off) % p;
                                                if ks[sl] != bc_kv[off] { ok = false; break; }
                                            }
                                            if !ok { continue; }
                                        }
                                        // Exact forward propagation u = 34..=73 from known ENE[34-lag..=33]
                                        let mut p_idx_arr = [0u8; N];
                                        for k in 0..ENE_LEN {
                                            p_idx_arr[ENE_START + k] = p_24[k];
                                        }
                                        let mut bc_ok = true;
                                        for u in (ENE_START + ENE_LEN)..=(BC_START + BC_LEN - 1) {
                                            let pi = cbc_dec_idx(c_mid[u], ks[u % p], p_idx_arr[u - lag], sp_neg, sf_neg);
                                            p_idx_arr[u] = pi;
                                            if u >= BC_START && pi != p_24[ENE_LEN + (u - BC_START)] {
                                                bc_ok = false;
                                                break;
                                            }
                                        }
                                        if !bc_ok { continue; }

                                        // Exact survivor! Recover suffix 74..96 forward AND prefix 20..=0 backward, plus IV[0..lag]!
                                        l_f2b_p[p] += 1;
                                        for u in (BC_START + BC_LEN)..N {
                                            p_idx_arr[u] = cbc_dec_idx(c_mid[u], ks[u % p], p_idx_arr[u - lag], sp_neg, sf_neg);
                                        }
                                        for prev_u in (0..ENE_START).rev() {
                                            let u = prev_u + lag;
                                            p_idx_arr[prev_u] = cbc_req_iv(p_idx_arr[u], c_mid[u], ks[u % p], sp_neg, sf_neg);
                                        }
                                        let mut iv_vec = Vec::with_capacity(p + lag);
                                        iv_vec.extend_from_slice(&ks[0..p]);
                                        for u in 0..lag {
                                            let iv_u = cbc_req_iv(p_idx_arr[u], c_mid[u], ks[u % p], sp_neg, sf_neg);
                                            iv_vec.push(iv_u);
                                        }
                                        let mut pt_std = [0u8; N];
                                        for u in 0..N {
                                            pt_std[u] = alpha.to_char[p_idx_arr[u] as usize];
                                        }
                                        let ll = lm.score_unknown_73(&pt_std);
                                        let sname = match s_idx { 0 => "pp", 1 => "pm", 2 => "mp", _ => "mm" };
                                        push_top(&mut l_f2_top, HitRecord {
                                            family: "F2B_cbc_pt_feedback",
                                            r_idx,
                                            desc: format!("Sub->Trans/{}/{}/L={}", alpha.name, sname, lag),
                                            p,
                                            init_state: lag,
                                            unk_ll: ll,
                                            unk_ioc: unknown_ioc(&pt_std),
                                            ene_hits: 13,
                                            bc_hits: 11,
                                            key: iv_vec,
                                            pt: pt_std,
                                        }, 12);
                                    }
                                }
                            }
                        }
                    }
                }

                let mut g = sh_ref.lock().unwrap();
                for p in 2..=11 {
                    g.0[p] += l_f1_set[p];
                    g.1[p] += l_f1_keys[p];
                }
                g.2 += l_f1_hsat;
                if let Some(cand) = l_f1_hbest {
                    if g.3.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                        g.3 = Some(cand);
                    }
                }
                for h in l_f1_top { push_top(&mut g.4, h, 12); }

                for p in 2..=12 { g.5[p] += l_f2a_p[p]; }
                for p in 2..=11 { g.6[p] += l_f2b_p[p]; }
                for h in l_f2_top { push_top(&mut g.7, h, 12); }
            });
        }
    });

    // ========================================================================
    // PHASE 2: Family 3 — 96 Keyed Alphabets x 1,032 Core Routes x 4 Stateful
    // ========================================================================
    let outer_traj = OuterCtTraj::build(ct, trig28_masks);
    let mut outer_ch_bit = [[[0u8; N]; 2]; 6];
    let mut outer_ch_loc = [[[0usize; N]; 2]; 6];
    for ti in 0..6 {
        let mask = dyn6_masks[ti];
        for drv in 0..2 {
            let mut cnt = [0usize; 2];
            for z in 0..N {
                let ref_ch = if drv == 0 { ct[z] } else if z > 0 { ct[z - 1] } else { 0 };
                let b = ((mask >> ref_ch) & 1) as usize;
                outer_ch_bit[ti][drv][z] = b as u8;
                outer_ch_loc[ti][drv][z] = cnt[b];
                cnt[b] += 1;
            }
        }
    }

    let mut pt_prev_int = [(0usize, 0u8, 0u8); 22];
    for k in 1..ENE_LEN { pt_prev_int[k - 1] = (ENE_START + k, ENE_PT[k], ENE_PT[k - 1]); }
    for k in 1..BC_LEN { pt_prev_int[12 + k - 1] = (BC_START + k, BC_PT[k], BC_PT[k - 1]); }

    let mut pairs_11: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 12];
    for p0 in 1..=7 {
        for p1 in 1..=7 {
            if p0 + p1 <= 11 {
                pairs_11[p0 + p1].push((p0, p1));
            }
        }
    }

    let next_f3 = AtomicUsize::new(0);
    let shared_3 = Mutex::new((0u64, 0u64, 0u64, 0u64, Vec::<HitRecord>::new()));

    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_f3;
            let sh_ref = &shared_3;
            let o_traj_ref = &outer_traj;
            let o_bit_ref = &outer_ch_bit;
            let o_loc_ref = &outer_ch_loc;
            let pairs_ref = &pairs_11;

            s.spawn(move || {
                let mut l_3a = 0u64;
                let mut l_3b = 0u64;
                let mut l_3c = 0u64;
                let mut l_3d = 0u64;
                let mut l_3_top: Vec<HitRecord> = Vec::new();

                let mut dom_hits = Vec::new();
                let mut raw_sols = Vec::new();
                let mut carry_sols = Vec::new();

                loop {
                    let st = next_ref.fetch_add(128, AtomicOrdering::Relaxed);
                    if st >= total_f3_tasks { break; }
                    let en = (st + 128).min(total_f3_tasks);

                    for task_id in st..en {
                        let a_idx = task_id / n_core;
                        let cr_idx = task_id % n_core;
                        let alpha = &keyed_alphas[a_idx];
                        let route = &core_routes[cr_idx];

                        let mut mid_ct = [0u8; N];
                        for u in 0..N { mid_ct[u] = ct[route[u] as usize]; }

                        for mode in 0..2u8 {
                            let mname = if mode == 0 { "Vig" } else { "Beau" };
                            let mut req_24 = [0u8; 24];
                            let mut mask_24 = 0u32;
                            for k in 0..24 {
                                let (u, ps) = cribs_24[k];
                                let kv = req_key_2mode(ps, mid_ct[u], alpha, mode);
                                req_24[k] = kv;
                                mask_24 |= 1u32 << kv;
                            }
                            let d_24 = mask_24.count_ones() as usize;

                            // ── 3A: PT-Triggered Irregular Key Stepping (p = 2..9, BOTH orders) ──
                            if d_24 <= 9 {
                                let p_min = d_24.max(2);
                                for ord in 0..2 {
                                    // ord 0 = Trans->Sub (on ct), ord 1 = Sub->Trans (on mid_ct)
                                    let stream_ct: &[u8; N] = if ord == 0 { ct } else { &mid_ct };
                                    let oname = if ord == 0 { "Trans->Sub" } else { "Sub->Trans" };
                                    let mut req_pos = [255u8; N];
                                    let mut pt_pos = [255u8; N];
                                    let mut p_first = N;
                                    let mut p_last = 0usize;
                                    for k in 0..24 {
                                        let (u, ps) = cribs_24[k];
                                        let pos = if ord == 0 { route[u] as usize } else { u };
                                        req_pos[pos] = req_24[k];
                                        pt_pos[pos] = ps;
                                        if pos < p_first { p_first = pos; }
                                        if pos > p_last { p_last = pos; }
                                    }
                                    for ti in 0..28 {
                                        let tmask = trig28_masks[ti];
                                        let mut tkv = [0u32; N];
                                        for pos in p_first..=p_last {
                                            if req_pos[pos] == 255 {
                                                let mut mm = 0u32;
                                                for kv in 0..26u8 {
                                                    let pch = dec_2mode(stream_ct[pos], kv, alpha, mode);
                                                    if ((tmask >> pch) & 1) != 0 { mm |= 1u32 << kv; }
                                                }
                                                tkv[pos] = mm;
                                            }
                                        }
                                        for p in p_min..=9 {
                                            let mut init_dom = [ALL26; 12];
                                            if d_24 == p {
                                                for j in 0..p { init_dom[j] = mask_24; }
                                            }
                                            for rule in 0..3 {
                                                dom_hits.clear();
                                                for sf in 0..p {
                                                    let mut d0 = init_dom;
                                                    if propagate_and_check_dom(&mut d0, mask_24, p) {
                                                        domain_dfs_subspan(
                                                            p_first, p_last, sf, &d0, &req_pos, &pt_pos, &tkv,
                                                            mask_24, tmask, rule, p, &mut dom_hits, sf,
                                                        );
                                                    }
                                                }
                                                if !dom_hits.is_empty() {
                                                    raw_sols.clear();
                                                    for &(sf, ref dom) in &dom_hits {
                                                        for s0 in 0..p {
                                                            let mut kw = [255u8; 12];
                                                            full_causal_dfs_from_dom(
                                                                0, N, s0, p_first, sf, stream_ct, &req_pos, &pt_pos,
                                                                dom, alpha, mode, tmask, rule, p, s0, &mut kw, &mut raw_sols,
                                                            );
                                                        }
                                                    }
                                                    if !raw_sols.is_empty() {
                                                        raw_sols.sort_unstable();
                                                        raw_sols.dedup();
                                                        let rname = match rule { 0 => "reset", 1 => "hold", _ => "double" };
                                                        for &(s0, ref ka) in &raw_sols {
                                                            l_3a += 1;
                                                            let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                                &|kslice| {
                                                                    let mut dec_s = [0u8; N];
                                                                    let mut st_cur = s0;
                                                                    for pos in 0..N {
                                                                        let pch = dec_2mode(stream_ct[pos], kslice[st_cur], alpha, mode);
                                                                        dec_s[pos] = pch;
                                                                        st_cur = step_rule(st_cur, ((tmask >> pch) & 1) != 0, rule, p);
                                                                    }
                                                                    if ord == 0 {
                                                                        let mut pt = [0u8; N];
                                                                        for u in 0..N { pt[u] = dec_s[route[u] as usize]; }
                                                                        pt
                                                                    } else {
                                                                        dec_s
                                                                    }
                                                                },
                                                                &ka[0..p],
                                                                p,
                                                                lm,
                                                            );
                                                            push_top(&mut l_3_top, HitRecord {
                                                                family: "F3A_keyed_pt_step",
                                                                r_idx: cr_idx,
                                                                desc: format!("{}/{}/{}/{}/trig={}", oname, alpha.name, mname, rname, trig28_names[ti]),
                                                                p,
                                                                init_state: s0,
                                                                unk_ll: best_ll,
                                                                unk_ioc: unknown_ioc(&best_pt),
                                                                ene_hits: 13,
                                                                bc_hits: 11,
                                                                key: best_k,
                                                                pt: best_pt,
                                                            }, 12);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // ── 3B: CT/MID-Triggered Irregular Key Stepping (p = 2..12, BOTH orders) ──
                            if d_24 <= 12 {
                                let p_min = d_24.max(2);
                                let mut crib_z = [0usize; 24];
                                for k in 0..24 { crib_z[k] = route[cribs_24[k].0] as usize; }

                                // Trans->Sub
                                for p in p_min..=12 {
                                    let tp = &o_traj_ref.by_p[p];
                                    for ti in 0..28 {
                                        for rule in 0..3 {
                                            for s0 in 0..p {
                                                let traj = &tp[ti][rule][s0];
                                                let mut ks = [255u8; 16];
                                                let mut ok = true;
                                                for k in 0..24 {
                                                    let sl = traj[crib_z[k]] as usize;
                                                    let rk = req_24[k];
                                                    if ks[sl] != 255 && ks[sl] != rk { ok = false; break; }
                                                    ks[sl] = rk;
                                                }
                                                if ok {
                                                    l_3b += 1;
                                                    let rname = match rule { 0 => "reset", 1 => "hold", _ => "double" };
                                                    let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                        &|kslice| {
                                                            let mut pt = [0u8; N];
                                                            for u in 0..N {
                                                                let z = route[u] as usize;
                                                                pt[u] = dec_2mode(ct[z], kslice[traj[z] as usize], alpha, mode);
                                                            }
                                                            pt
                                                        },
                                                        &ks[0..p],
                                                        p,
                                                        lm,
                                                    );
                                                    push_top(&mut l_3_top, HitRecord {
                                                        family: "F3B_keyed_ct_step",
                                                        r_idx: cr_idx,
                                                        desc: format!("Trans->Sub/{}/{}/{}/trig={}", alpha.name, mname, rname, trig28_names[ti]),
                                                        p,
                                                        init_state: s0,
                                                        unk_ll: best_ll,
                                                        unk_ioc: unknown_ioc(&best_pt),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        key: best_k,
                                                        pt: best_pt,
                                                    }, 12);
                                                }
                                            }
                                        }
                                    }
                                }

                                // Sub->Trans
                                let mut req_u_full = [255u8; N];
                                for k in 0..24 { req_u_full[cribs_24[k].0] = req_24[k]; }
                                for ti in 0..28 {
                                    let tm = trig28_masks[ti];
                                    let mut mtrig = [false; N];
                                    for u in 0..N { mtrig[u] = ((tm >> mid_ct[u]) & 1) != 0; }
                                    for p in p_min..=12 {
                                        for rule in 0..3 {
                                            for s0 in 0..p {
                                                let mut ks = [255u8; 16];
                                                let mut st_cur = s0;
                                                let mut ok = true;
                                                for u in 0..=73 {
                                                    let rk = req_u_full[u];
                                                    if rk != 255 {
                                                        if ks[st_cur] != 255 && ks[st_cur] != rk { ok = false; break; }
                                                        ks[st_cur] = rk;
                                                    }
                                                    st_cur = step_rule(st_cur, mtrig[u], rule, p);
                                                }
                                                if ok {
                                                    l_3b += 1;
                                                    let mut traj_u = [0u8; N];
                                                    let mut st2 = s0;
                                                    for u in 0..N {
                                                        traj_u[u] = st2 as u8;
                                                        st2 = step_rule(st2, mtrig[u], rule, p);
                                                    }
                                                    let rname = match rule { 0 => "reset", 1 => "hold", _ => "double" };
                                                    let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                        &|kslice| {
                                                            let mut pt = [0u8; N];
                                                            for u in 0..N {
                                                                pt[u] = dec_2mode(mid_ct[u], kslice[traj_u[u] as usize], alpha, mode);
                                                            }
                                                            pt
                                                        },
                                                        &ks[0..p],
                                                        p,
                                                        lm,
                                                    );
                                                    push_top(&mut l_3_top, HitRecord {
                                                        family: "F3B_keyed_ct_step",
                                                        r_idx: cr_idx,
                                                        desc: format!("Sub->Trans/{}/{}/{}/trig={}", alpha.name, mname, rname, trig28_names[ti]),
                                                        p,
                                                        init_state: s0,
                                                        unk_ll: best_ll,
                                                        unk_ioc: unknown_ioc(&best_pt),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        key: best_k,
                                                        pt: best_pt,
                                                    }, 12);
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // ── 3D: Dynamic Dual-Key Multiplexer (p0, p1 in 1..7, p0+p1 <= 11) ──
                            if d_24 <= 11 {
                                let psum_min = d_24.max(2);
                                for ti in 0..6 {
                                    let tmask = dyn6_masks[ti];
                                    let tname = dyn6_names[ti];

                                    // Trans->Sub (ct_curr / ct_prev x global / local)
                                    for drv in 0..2 {
                                        let mut c24 = [(0usize, 0usize, 0u8, 0u8); 24];
                                        for k in 0..24 {
                                            let z = route[cribs_24[k].0] as usize;
                                            c24[k] = (z, o_loc_ref[ti][drv][z], o_bit_ref[ti][drv][z], req_24[k]);
                                        }
                                        for use_loc in 0..2 {
                                            for psum in psum_min..=11 {
                                                for &(p0, p1) in &pairs_ref[psum] {
                                                    let mut kc = [255u8; 16];
                                                    let mut ok = true;
                                                    for &(z, lcnt, b, rk) in &c24 {
                                                        let sl = if b == 0 {
                                                            if use_loc == 0 { z % p0 } else { lcnt % p0 }
                                                        } else {
                                                            p0 + if use_loc == 0 { z % p1 } else { lcnt % p1 }
                                                        };
                                                        if kc[sl] != 255 && kc[sl] != rk { ok = false; break; }
                                                        kc[sl] = rk;
                                                    }
                                                    if ok {
                                                        l_3d += 1;
                                                        let dname = if drv == 0 { "ct_curr" } else { "ct_prev" };
                                                        let cname = if use_loc == 0 { "global" } else { "local" };
                                                        let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                            &|kslice| {
                                                                let mut pt = [0u8; N];
                                                                for u in 0..N {
                                                                    let z = route[u] as usize;
                                                                    let b = o_bit_ref[ti][drv][z];
                                                                    let lcnt = o_loc_ref[ti][drv][z];
                                                                    let sl = if b == 0 {
                                                                        if use_loc == 0 { z % p0 } else { lcnt % p0 }
                                                                    } else {
                                                                        p0 + if use_loc == 0 { z % p1 } else { lcnt % p1 }
                                                                    };
                                                                    pt[u] = dec_2mode(ct[z], kslice[sl], alpha, mode);
                                                                }
                                                                pt
                                                            },
                                                            &kc[0..psum],
                                                            psum,
                                                            lm,
                                                        );
                                                        push_top(&mut l_3_top, HitRecord {
                                                            family: "F3D_keyed_dual_mux",
                                                            r_idx: cr_idx,
                                                            desc: format!("Trans->Sub/{}/{}/{}/{}/{}/p0={},p1={}", alpha.name, mname, tname, dname, cname, p0, p1),
                                                            p: p0,
                                                            init_state: p1,
                                                            unk_ll: best_ll,
                                                            unk_ioc: unknown_ioc(&best_pt),
                                                            ene_hits: 13,
                                                            bc_hits: 11,
                                                            key: best_k,
                                                            pt: best_pt,
                                                        }, 12);
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    // Sub->Trans (mid_curr / mid_prev x global / local)
                                    for drv in 0..2 {
                                        let mut m_bit = [0u8; N];
                                        let mut m_loc = [0usize; N];
                                        let mut cnt = [0usize; 2];
                                        for u in 0..N {
                                            let ref_c = if drv == 0 { mid_ct[u] } else if u > 0 { mid_ct[u - 1] } else { 0 };
                                            let b = ((tmask >> ref_c) & 1) as usize;
                                            m_bit[u] = b as u8;
                                            m_loc[u] = cnt[b];
                                            cnt[b] += 1;
                                        }
                                        let mut c24 = [(0usize, 0usize, 0u8, 0u8); 24];
                                        for k in 0..24 {
                                            let u = cribs_24[k].0;
                                            c24[k] = (u, m_loc[u], m_bit[u], req_24[k]);
                                        }
                                        for use_loc in 0..2 {
                                            for psum in psum_min..=11 {
                                                for &(p0, p1) in &pairs_ref[psum] {
                                                    let mut kc = [255u8; 16];
                                                    let mut ok = true;
                                                    for &(u, lcnt, b, rk) in &c24 {
                                                        let sl = if b == 0 {
                                                            if use_loc == 0 { u % p0 } else { lcnt % p0 }
                                                        } else {
                                                            p0 + if use_loc == 0 { u % p1 } else { lcnt % p1 }
                                                        };
                                                        if kc[sl] != 255 && kc[sl] != rk { ok = false; break; }
                                                        kc[sl] = rk;
                                                    }
                                                    if ok {
                                                        l_3d += 1;
                                                        let dname = if drv == 0 { "mid_curr" } else { "mid_prev" };
                                                        let cname = if use_loc == 0 { "global" } else { "local" };
                                                        let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                            &|kslice| {
                                                                let mut pt = [0u8; N];
                                                                for u in 0..N {
                                                                    let b = m_bit[u];
                                                                    let lcnt = m_loc[u];
                                                                    let sl = if b == 0 {
                                                                        if use_loc == 0 { u % p0 } else { lcnt % p0 }
                                                                    } else {
                                                                        p0 + if use_loc == 0 { u % p1 } else { lcnt % p1 }
                                                                    };
                                                                    pt[u] = dec_2mode(mid_ct[u], kslice[sl], alpha, mode);
                                                                }
                                                                pt
                                                            },
                                                            &kc[0..psum],
                                                            psum,
                                                            lm,
                                                        );
                                                        push_top(&mut l_3_top, HitRecord {
                                                            family: "F3D_keyed_dual_mux",
                                                            r_idx: cr_idx,
                                                            desc: format!("Sub->Trans/{}/{}/{}/{}/{}/p0={},p1={}", alpha.name, mname, tname, dname, cname, p0, p1),
                                                            p: p0,
                                                            init_state: p1,
                                                            unk_ll: best_ll,
                                                            unk_ioc: unknown_ioc(&best_pt),
                                                            ene_hits: 13,
                                                            bc_hits: 11,
                                                            key: best_k,
                                                            pt: best_pt,
                                                        }, 12);
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    // Sub->Trans pt_prev x global
                                    let mut int_22 = [(0usize, 0u8, 0u8); 22];
                                    for j in 0..22 {
                                        let (u, cur_p, prv_p) = pt_prev_int[j];
                                        let b = ((tmask >> prv_p) & 1) as u8;
                                        let rk = req_key_2mode(cur_p, mid_ct[u], alpha, mode);
                                        int_22[j] = (u, b, rk);
                                    }
                                    let rk_21 = req_24[0];
                                    let rk_63 = req_24[ENE_LEN];
                                    for psum in psum_min..=11 {
                                        for &(p0, p1) in &pairs_ref[psum] {
                                            let mut base_k = [255u8; 16];
                                            let mut ok_int = true;
                                            for &(u, b, rk) in &int_22 {
                                                let sl = if b == 0 { u % p0 } else { p0 + (u % p1) };
                                                if base_k[sl] != 255 && base_k[sl] != rk { ok_int = false; break; }
                                                base_k[sl] = rk;
                                            }
                                            if !ok_int { continue; }
                                            let mut valid_keys: Vec<[u8; 16]> = Vec::new();
                                            for b_21 in 0..2u8 {
                                                for b_63 in 0..2u8 {
                                                    let mut kw = base_k;
                                                    let sl_21 = if b_21 == 0 { ENE_START % p0 } else { p0 + (ENE_START % p1) };
                                                    if kw[sl_21] != 255 && kw[sl_21] != rk_21 { continue; }
                                                    kw[sl_21] = rk_21;

                                                    let sl_63 = if b_63 == 0 { BC_START % p0 } else { p0 + (BC_START % p1) };
                                                    if kw[sl_63] != 255 && kw[sl_63] != rk_63 { continue; }
                                                    kw[sl_63] = rk_63;

                                                    let mut seg1 = Vec::new();
                                                    dual_pt_prev_dfs_seg(0, ENE_START, 0, b_21, &mid_ct, alpha, mode, tmask, p0, p1, &mut kw, &mut seg1);
                                                    for mut k_after1 in seg1 {
                                                        dual_pt_prev_dfs_seg(
                                                            ENE_START + ENE_LEN, BC_START, ENE_PT[ENE_LEN - 1], b_63,
                                                            &mid_ct, alpha, mode, tmask, p0, p1, &mut k_after1, &mut valid_keys,
                                                        );
                                                    }
                                                }
                                            }
                                            if !valid_keys.is_empty() {
                                                valid_keys.sort_unstable();
                                                valid_keys.dedup();
                                                for kf in valid_keys {
                                                    l_3d += 1;
                                                    let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                        &|kslice| {
                                                            let mut pt = [0u8; N];
                                                            let mut prev_p = 0u8;
                                                            for u in 0..N {
                                                                let b = ((tmask >> prev_p) & 1) as usize;
                                                                let sl = if b == 0 { u % p0 } else { p0 + (u % p1) };
                                                                let pch = dec_2mode(mid_ct[u], kslice[sl], alpha, mode);
                                                                pt[u] = pch;
                                                                prev_p = pch;
                                                            }
                                                            pt
                                                        },
                                                        &kf[0..psum],
                                                        psum,
                                                        lm,
                                                    );
                                                    push_top(&mut l_3_top, HitRecord {
                                                        family: "F3D_keyed_dual_mux",
                                                        r_idx: cr_idx,
                                                        desc: format!("Sub->Trans/{}/{}/{}/pt_prev/global/p0={},p1={}", alpha.name, mname, tname, p0, p1),
                                                        p: p0,
                                                        init_state: p1,
                                                        unk_ll: best_ll,
                                                        unk_ioc: unknown_ioc(&best_pt),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        key: best_k,
                                                        pt: best_pt,
                                                    }, 12);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ── 3C: Base-26 Carry/Borrow Arithmetic (p = 2..12, BOTH orders) ──
                        let mut ct_aidx = [0u8; N];
                        let mut mid_aidx = [0u8; N];
                        for z in 0..N { ct_aidx[z] = alpha.to_idx[ct[z] as usize]; }
                        for u in 0..N { mid_aidx[u] = ct_aidx[route[u] as usize]; }

                        for ord in 0..2 {
                            let stream_cidx: &[u8; N] = if ord == 0 { &ct_aidx } else { &mid_aidx };
                            let oname = if ord == 0 { "Trans->Sub" } else { "Sub->Trans" };
                            for op in 0..3u8 {
                                let mut c_masks = [(0usize, 0u8, 0u32); 24];
                                for k in 0..24 {
                                    let (u, ps) = cribs_24[k];
                                    let pos = if ord == 0 { route[u] as usize } else { u };
                                    let pv = alpha.to_idx[ps as usize];
                                    let cv = stream_cidx[pos];
                                    let (kv0, _) = carry_req_step(pv, cv, 0, op);
                                    let (kv1, _) = carry_req_step(pv, cv, 1, op);
                                    c_masks[k] = (pos, pv, (1u32 << kv0) | (1u32 << kv1));
                                }
                                for p in 2..=12 {
                                    let mut rm = [ALL26; 16];
                                    let mut ok_rm = true;
                                    for &(pos, _, mz) in &c_masks {
                                        let r = pos % p;
                                        rm[r] &= mz;
                                        if rm[r] == 0 { ok_rm = false; break; }
                                    }
                                    if !ok_rm { continue; }

                                    let mut crib_pidx = [255u8; N];
                                    for &(pos, pv, _) in &c_masks { crib_pidx[pos] = pv; }
                                    let op_name = match op { 0 => "ADD", 1 => "SUB_PK", _ => "SUB_KP" };
                                    for &rtl in &[false, true] {
                                        carry_sols.clear();
                                        for c0 in 0..2u8 {
                                            let mut kw = [255u8; 16];
                                            carry_stream_dfs(
                                                0, N, rtl, c0, stream_cidx, &crib_pidx, &rm, op, p, c0, &mut kw, &mut carry_sols,
                                            );
                                        }
                                        if !carry_sols.is_empty() {
                                            carry_sols.sort_unstable();
                                            carry_sols.dedup();
                                            let dir_name = if !rtl { "LTR" } else { "RTL" };
                                            for &(c0, ref ka) in &carry_sols {
                                                l_3c += 1;
                                                let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                    &|kslice| {
                                                        let mut dec_s = [0u8; N];
                                                        let mut c = c0;
                                                        if !rtl {
                                                            for pos in 0..N {
                                                                let (pv, cn) = carry_dec_step(stream_cidx[pos], kslice[pos % p], c, op);
                                                                dec_s[pos] = alpha.to_char[pv as usize];
                                                                c = cn;
                                                            }
                                                        } else {
                                                            for pos in (0..N).rev() {
                                                                let (pv, cn) = carry_dec_step(stream_cidx[pos], kslice[pos % p], c, op);
                                                                dec_s[pos] = alpha.to_char[pv as usize];
                                                                c = cn;
                                                            }
                                                        }
                                                        if ord == 0 {
                                                            let mut pt = [0u8; N];
                                                            for u in 0..N { pt[u] = dec_s[route[u] as usize]; }
                                                            pt
                                                        } else {
                                                            dec_s
                                                        }
                                                    },
                                                    &ka[0..p],
                                                    p,
                                                    lm,
                                                );
                                                push_top(&mut l_3_top, HitRecord {
                                                    family: "F3C_keyed_carry",
                                                    r_idx: cr_idx,
                                                    desc: format!("{}/{}/{}/{}", oname, alpha.name, op_name, dir_name),
                                                    p,
                                                    init_state: c0 as usize,
                                                    unk_ll: best_ll,
                                                    unk_ioc: unknown_ioc(&best_pt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: best_k,
                                                    pt: best_pt,
                                                }, 12);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let mut g = sh_ref.lock().unwrap();
                g.0 += l_3a;
                g.1 += l_3b;
                g.2 += l_3c;
                g.3 += l_3d;
                for h in l_3_top { push_top(&mut g.4, h, 12); }
            });
        }
    });

    let g12 = shared_12.into_inner().unwrap();
    let g3 = shared_3.into_inner().unwrap();

    JobSummary {
        id: job_id.to_string(),
        fam1_sat_settings_by_p: g12.0,
        fam1_sat_keys_by_p: g12.1,
        fam1_hold_bc_sat: g12.2,
        fam1_hold_best: g12.3,
        fam1_top: g12.4,
        fam2a_sat_by_p: g12.5,
        fam2b_sat_by_p: g12.6,
        fam2_top: g12.7,
        fam3a_sat: g3.0,
        fam3b_sat: g3.1,
        fam3c_sat: g3.2,
        fam3d_sat: g3.3,
        fam3_top: g3.4,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn load_routes_bin(path: &str) -> Vec<[u8; N]> {
    let mut f = File::open(path).expect("Failed to open routes bin");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).unwrap();
    assert_eq!(buf.len() % N, 0);
    let count = buf.len() / N;
    let mut routes = Vec::with_capacity(count);
    for i in 0..count {
        let mut r = [0u8; N];
        r.copy_from_slice(&buf[(i * N)..((i + 1) * N)]);
        routes.push(r);
    }
    routes
}

fn load_alphas_tsv(path: &str) -> Vec<AlphaMap> {
    let f = File::open(path).expect("Failed to open alphas.tsv");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1].len(), 26);
        out.push(AlphaMap::new(parts[0], parts[1]));
    }
    out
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
    let mut full_routes_path = String::new();
    let mut core_routes_path = String::new();
    let mut alphas_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--full-routes" => { full_routes_path = args[i + 1].clone(); i += 2; }
            "--core-routes" => { core_routes_path = args[i + 1].clone(); i += 2; }
            "--alphas" => { alphas_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let std_kry = [
        AlphaMap::new("STD", STD_ALPHA),
        AlphaMap::new("KRYPTOS", KRY_ALPHA),
    ];
    let diff_amask = build_diff_amask();

    let t_ora = Instant::now();
    let oracle_checks = run_small_scale_oracles(&std_kry[0], &std_kry[1], &diff_amask);
    println!(
        "  [Rust] Small-scale N=23 exhaustive brute-force oracles PASS ({}/{} across Families 1, 2, 3 in {:.3}s)",
        oracle_checks, oracle_checks, t_ora.elapsed().as_secs_f64()
    );

    let full_routes = load_routes_bin(&full_routes_path);
    let core_routes = load_routes_bin(&core_routes_path);
    let keyed_alphas = load_alphas_tsv(&alphas_path);
    let lm = BigramLm::load(&lm_path);
    let (trig28_names, trig28_masks) = build_28_triggers();
    let (dyn6_names, dyn6_masks) = build_6_dyn_triggers(&std_kry[0], &std_kry[1]);

    let jf = File::open(&jobs_path).expect("Failed to open jobs.tsv");
    let mut jobs = Vec::new();
    for line in BufReader::new(jf).lines() {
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
        jobs.push((id, ct, do_hold));
    }

    let t_all = Instant::now();
    let mut summaries = Vec::with_capacity(jobs.len());
    for (idx_j, (jid, ct, do_hold)) in jobs.iter().enumerate() {
        let sum = solve_job(
            jid, ct, *do_hold, &full_routes, &core_routes, &std_kry, &keyed_alphas,
            &diff_amask, &trig28_names, &trig28_masks, &dyn6_names, &dyn6_masks, &lm, n_threads,
        );
        let f1_tot: u64 = sum.fam1_sat_settings_by_p[2..=11].iter().sum();
        let f2a_tot: u64 = sum.fam2a_sat_by_p[2..=12].iter().sum();
        let f2b_tot: u64 = sum.fam2b_sat_by_p[2..=11].iter().sum();
        println!(
            "  [Rust] [{:02}/{}] {:26} | F1={} (hold={}) F2A={} F2B={} F3=({},{},{},{}) | {:.2}s",
            idx_j + 1, jobs.len(), sum.id,
            f1_tot, sum.fam1_hold_bc_sat,
            f2a_tot, f2b_tot,
            sum.fam3a_sat, sum.fam3b_sat, sum.fam3c_sat, sum.fam3d_sat,
            sum.elapsed_sec
        );
        summaries.push(sum);
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", oracle_checks).unwrap();
    writeln!(out, "  \"n_full_routes\": {},", full_routes.len()).unwrap();
    writeln!(out, "  \"n_core_routes\": {},", core_routes.len()).unwrap();
    writeln!(out, "  \"n_keyed_alphas\": {},", keyed_alphas.len()).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, s) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"elapsed_sec\":{:.4},\"fam1_sat_settings_by_p\":{},\"fam1_sat_keys_by_p\":{},\"fam1_hold_bc_sat\":{},\"fam1_hold_best\":{},\"fam1_top\":{},\"fam2a_sat_by_p\":{},\"fam2b_sat_by_p\":{},\"fam2_top\":{},\"fam3a_sat\":{},\"fam3b_sat\":{},\"fam3c_sat\":{},\"fam3d_sat\":{},\"fam3_top\":{}}}{}",
            s.id,
            s.elapsed_sec,
            fmt_u64_slice(&s.fam1_sat_settings_by_p[2..=11]),
            fmt_u64_slice(&s.fam1_sat_keys_by_p[2..=11]),
            s.fam1_hold_bc_sat,
            fmt_opt_hit(&s.fam1_hold_best),
            fmt_hit_vec(&s.fam1_top),
            fmt_u64_slice(&s.fam2a_sat_by_p[2..=12]),
            fmt_u64_slice(&s.fam2b_sat_by_p[2..=11]),
            fmt_hit_vec(&s.fam2_top),
            s.fam3a_sat,
            s.fam3b_sat,
            s.fam3c_sat,
            s.fam3d_sat,
            fmt_hit_vec(&s.fam3_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
