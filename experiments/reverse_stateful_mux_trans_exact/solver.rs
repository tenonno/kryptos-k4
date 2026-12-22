//! H290 Exact solver for four remaining stateful / multiplexed hand-cipher families
//! combined with the 105,982-route classical transposition bank:
//!   Family A: Plaintext-triggered irregular key stepping (Reset / Hold / DoubleStep) x Trans->Sub (p = 2..10)
//!             + Blind Holdout track (BC-only p = 2..5 -> rank by unknown-73 bigram LL -> score ENE)
//!   Family B: Ciphertext / Intermediate-triggered irregular key stepping (Reset / Hold / DoubleStep)
//!             x Trans->Sub & Sub->Trans (p = 2..13)
//!             + Blind Holdout track (BC-only p = 2..7 -> rank by unknown-73 bigram LL -> score ENE)
//!   Family C: Base-26 carry/borrow-propagating polyalphabetic arithmetic (ADD, SUB_PK, SUB_KP x LTR/RTL)
//!             x Trans->Sub (p = 2..12, initial carry c0 in {0, 1})
//!   Family D: Dynamic dual-key multiplexer (independent periodic keys K0[..p0] & K1[..p1], H116 Part C)
//!             x Trans->Sub & Sub->Trans (ct_curr, ct_prev, mid_curr, mid_prev: p0,p1 in 1..8, p0+p1<=12;
//!             Sub->Trans pt_prev x global: p0,p1 in 1..8, p0+p1<=11)
//!
//! Every family runs with zero false negatives (exact mathematical pruning verified against 21
//! small-scale N=23 exhaustive brute-force oracles at startup).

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

#[inline(always)]
fn step_rule(s: usize, triggered: bool, rule: usize, p: usize) -> usize {
    if triggered {
        match rule {
            0 => 0,             // Reset
            1 => s,             // Hold
            _ => (s + 2) % p,   // DoubleStep
        }
    } else {
        (s + 1) % p
    }
}

#[inline(always)]
fn dec_2mode(c_std: u8, kv: u8, alpha: &AlphaMap, mode: u8) -> u8 {
    // mode 0 = Vig (also covers Var via K' = -K mod 26), mode 1 = Beau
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

fn build_28_triggers() -> (Vec<String>, Vec<u32>) {
    let mut names = Vec::with_capacity(28);
    let mut masks = Vec::with_capacity(28);
    for c in 0..26u8 {
        names.push(((b'A' + c) as char).to_string());
        masks.push(1u32 << c);
    }
    names.push("AEIOU".to_string());
    let mut mv = 0u32;
    for &b in b"AEIOU" {
        mv |= 1u32 << (b - b'A');
    }
    masks.push(mv);

    names.push("KRYPTOS".to_string());
    let mut mk = 0u32;
    for &b in b"KRYPTOS" {
        mk |= 1u32 << (b - b'A');
    }
    masks.push(mk);
    (names, masks)
}

fn build_6_dyn_triggers(alphas: &[AlphaMap; 2]) -> ([&'static str; 6], [u32; 6]) {
    let names = [
        "KRYPTOS_7",
        "VOWELS_5",
        "FIRST_HALF_AM",
        "STD_ODD",
        "KRY_ODD",
        "YARLW_5",
    ];
    let mut masks = [0u32; 6];
    for &b in b"KRYPTOS" { masks[0] |= 1u32 << (b - b'A'); }
    for &b in b"AEIOU" { masks[1] |= 1u32 << (b - b'A'); }
    for c in 0..13u8 { masks[2] |= 1u32 << c; }
    for c in 0..26u8 {
        if alphas[0].to_idx[c as usize] % 2 == 1 { masks[3] |= 1u32 << c; }
        if alphas[1].to_idx[c as usize] % 2 == 1 { masks[4] |= 1u32 << c; }
    }
    for &b in b"YARLW" { masks[5] |= 1u32 << (b - b'A'); }
    (names, masks)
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
    // Coordinate ascent for >= 3 free slots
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

// ============================================================================
// FAMILY A: Plaintext-triggered irregular key stepping x Trans->Sub
// ============================================================================

/// Exact Hall-cardinality fixpoint propagation over slot bitmasks `dom[0..p]`.
/// Zero false negatives even when duplicate key values exist across slots.
#[inline]
fn propagate_and_check_dom(dom: &mut [u32; 12], req_mask: u32, p: usize) -> bool {
    loop {
        let mut u_all = 0u32;
        let mut sing_req = 0u32;
        for i in 0..p {
            let d = dom[i];
            if d == 0 {
                return false;
            }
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
        if (dom[st] & bit) == 0 {
            return;
        }
        let mut ndom = *dom;
        ndom[st] = bit;
        if !propagate_and_check_dom(&mut ndom, req_mask, p) {
            return;
        }
        let tr = ((trig_mask >> pt_z[z]) & 1) != 0;
        let ns = step_rule(st, tr, rule, p);
        domain_dfs_subspan(
            z + 1, z_last, ns, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first,
        );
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
                    domain_dfs_subspan(
                        z + 1, z_last, ns0, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first,
                    );
                }
            }
        } else {
            if m0 != 0 {
                let mut ndom = *dom;
                ndom[st] = m0;
                if propagate_and_check_dom(&mut ndom, req_mask, p) {
                    domain_dfs_subspan(
                        z + 1, z_last, ns0, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first,
                    );
                }
            }
            if m1 != 0 {
                let mut ndom = *dom;
                ndom[st] = m1;
                if propagate_and_check_dom(&mut ndom, req_mask, p) {
                    domain_dfs_subspan(
                        z + 1, z_last, ns1, &ndom, req_z, pt_z, tkv, req_mask, trig_mask, rule, p, out_doms, s_first,
                    );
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
    ct: &[u8],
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
    if z == z_first && st != s_first {
        return;
    }
    if z == n_len {
        out_sols.push((s0, *key));
        return;
    }
    let rk = req_z[z];
    if rk != 255 {
        if ((dom[st] >> rk) & 1) == 0 {
            return;
        }
        let tr = ((trig_mask >> pt_z[z]) & 1) != 0;
        let ns = step_rule(st, tr, rule, p);
        if key[st] != 255 {
            if key[st] == rk {
                full_causal_dfs_from_dom(
                    z + 1, n_len, ns, z_first, s_first, ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols,
                );
            }
        } else {
            key[st] = rk;
            full_causal_dfs_from_dom(
                z + 1, n_len, ns, z_first, s_first, ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols,
            );
            key[st] = 255;
        }
    } else if key[st] != 255 {
        let pch = dec_2mode(ct[z], key[st], alpha, mode);
        let tr = ((trig_mask >> pch) & 1) != 0;
        let ns = step_rule(st, tr, rule, p);
        full_causal_dfs_from_dom(
            z + 1, n_len, ns, z_first, s_first, ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols,
        );
    } else {
        let mut cm = dom[st];
        while cm != 0 {
            let kv = cm.trailing_zeros() as u8;
            cm &= cm - 1;
            key[st] = kv;
            let pch = dec_2mode(ct[z], kv, alpha, mode);
            let tr = ((trig_mask >> pch) & 1) != 0;
            let ns = step_rule(st, tr, rule, p);
            full_causal_dfs_from_dom(
                z + 1, n_len, ns, z_first, s_first, ct, req_z, pt_z, dom, alpha, mode, trig_mask, rule, p, s0, key, out_sols,
            );
        }
        key[st] = 255;
    }
}

fn decrypt_trans_to_sub_pt_step(
    ct: &[u8; N],
    route: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    trig_mask: u32,
    rule: usize,
    p: usize,
    key: &[u8],
    s0: usize,
) -> [u8; N] {
    let mut t_pt = [0u8; N];
    let mut s = s0;
    for z in 0..N {
        let kv = key[s];
        let pch = dec_2mode(ct[z], kv, alpha, mode);
        t_pt[z] = pch;
        let tr = ((trig_mask >> pch) & 1) != 0;
        s = step_rule(s, tr, rule, p);
    }
    let mut pt = [0u8; N];
    for u in 0..N {
        pt[u] = t_pt[route[u] as usize];
    }
    pt
}

// ============================================================================
// FAMILY C: Base-26 carry/borrow propagation x Trans->Sub (p = 2..12)
// ============================================================================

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
fn carry_trans_sub_dfs(
    step_i: usize,
    n_len: usize,
    rtl: bool,
    c_cur: u8,
    ct_idx: &[u8],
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
    let z = if !rtl { step_i } else { n_len - 1 - step_i };
    let r = z % p;
    let cv = ct_idx[z];
    let exp_p = crib_pidx[z];
    if key[r] != 255 {
        let (pv, cn) = carry_dec_step(cv, key[r], c_cur, op);
        if exp_p != 255 && pv != exp_p {
            return;
        }
        carry_trans_sub_dfs(
            step_i + 1, n_len, rtl, cn, ct_idx, crib_pidx, res_masks, op, p, c0, key, out_sols,
        );
    } else if exp_p != 255 {
        // Crib position pins key[r] uniquely given c_cur!
        let (kv, cn) = carry_req_step(exp_p, cv, c_cur, op);
        if ((res_masks[r] >> kv) & 1) != 0 {
            key[r] = kv;
            carry_trans_sub_dfs(
                step_i + 1, n_len, rtl, cn, ct_idx, crib_pidx, res_masks, op, p, c0, key, out_sols,
            );
            key[r] = 255;
        }
    } else {
        let mut cm = res_masks[r];
        while cm != 0 {
            let kv = cm.trailing_zeros() as u8;
            cm &= cm - 1;
            let (_, cn) = carry_dec_step(cv, kv, c_cur, op);
            key[r] = kv;
            carry_trans_sub_dfs(
                step_i + 1, n_len, rtl, cn, ct_idx, crib_pidx, res_masks, op, p, c0, key, out_sols,
            );
        }
        key[r] = 255;
    }
}

fn decrypt_trans_to_sub_carry(
    ct_idx: &[u8; N],
    route: &[u8; N],
    alpha: &AlphaMap,
    op: u8,
    rtl: bool,
    p: usize,
    key: &[u8],
    c0: u8,
) -> [u8; N] {
    let mut t_pt = [0u8; N];
    let mut c = c0;
    if !rtl {
        for z in 0..N {
            let (pv, cn) = carry_dec_step(ct_idx[z], key[z % p], c, op);
            t_pt[z] = alpha.to_char[pv as usize];
            c = cn;
        }
    } else {
        for z in (0..N).rev() {
            let (pv, cn) = carry_dec_step(ct_idx[z], key[z % p], c, op);
            t_pt[z] = alpha.to_char[pv as usize];
            c = cn;
        }
    }
    let mut pt = [0u8; N];
    for u in 0..N {
        pt[u] = t_pt[route[u] as usize];
    }
    pt
}

// ============================================================================
// FAMILY D: Dynamic Dual-Key Multiplexer (K0[..p0], K1[..p1]) Causal pt_prev DFS
// ============================================================================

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
    k_comb: &mut [u8; 16], // [0..p0] = K0, [p0..p0+p1] = K1
    out_keys: &mut Vec<[u8; 16]>,
) {
    if u == u_end {
        let b_exit = ((tmask >> prev_p) & 1) as u8;
        if b_exit == exp_exit_bit {
            out_keys.push(*k_comb);
        }
        return;
    }
    let b = ((tmask >> prev_p) & 1) as usize;
    let sl = if b == 0 { u % p0 } else { p0 + (u % p1) };
    if k_comb[sl] != 255 {
        let pch = dec_2mode(mid_ct[u], k_comb[sl], alpha, mode);
        dual_pt_prev_dfs_seg(
            u + 1, u_end, pch, exp_exit_bit, mid_ct, alpha, mode, tmask, p0, p1, k_comb, out_keys,
        );
    } else {
        for kv in 0..26u8 {
            k_comb[sl] = kv;
            let pch = dec_2mode(mid_ct[u], kv, alpha, mode);
            dual_pt_prev_dfs_seg(
                u + 1, u_end, pch, exp_exit_bit, mid_ct, alpha, mode, tmask, p0, p1, k_comb, out_keys,
            );
        }
        k_comb[sl] = 255;
    }
}

// ============================================================================
// Runtime Small-Scale Exhaustive Brute-Force Oracles (21 Checks at N = 23)
// ============================================================================

fn run_small_scale_oracles(alphas: &[AlphaMap; 2]) -> usize {
    let n_sm = 23usize;
    let p = 3usize;
    let ct: [u8; 23] = [
        19, 4, 14, 21, 7, 2, 11, 25, 8, 16, 3, 22, 10, 5, 18, 1, 24, 9, 13, 0, 20, 6, 15,
    ];
    // Scattered crib positions simulating Trans->Sub non-contiguous cribs
    let scattered_cribs: [(usize, u8); 7] = [
        (2, 4), (5, 0), (9, 18), (12, 19), (15, 1), (18, 4), (20, 17),
    ];
    let mut verified = 0usize;

    // 1. Oracle A (6 checks): Trans->Sub PT-triggered stepping (Domain-Bitmask DFS + Full Causal DFS)
    let mut req_z = [255u8; 23];
    let mut pt_z = [255u8; 23];
    let mut req_mask = 0u32;
    for &(z, pch) in &scattered_cribs {
        let kv = req_key_2mode(pch, ct[z], &alphas[0], 0);
        req_z[z] = kv;
        pt_z[z] = pch;
        req_mask |= 1u32 << kv;
    }
    let z_first = scattered_cribs[0].0;
    let z_last = scattered_cribs[scattered_cribs.len() - 1].0;
    let trig_list = [1u32 << 4, (1 << 0) | (1 << 4) | (1 << 8) | (1 << 14) | (1 << 20)];
    for &tmask in &trig_list {
        for rule in 0..3 {
            let mut bf_set = HashSet::new();
            for s0 in 0..p {
                for k0 in 0..26u8 {
                    for k1 in 0..26u8 {
                        for k2 in 0..26u8 {
                            let key = [k0, k1, k2];
                            let mut s = s0;
                            let mut pt = [0u8; 23];
                            for z in 0..n_sm {
                                let pch = dec_2mode(ct[z], key[s], &alphas[0], 0);
                                pt[z] = pch;
                                s = step_rule(s, ((tmask >> pch) & 1) != 0, rule, p);
                            }
                            if scattered_cribs.iter().all(|&(z, exp)| pt[z] == exp) {
                                bf_set.insert((s0, key));
                            }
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
                            let pch = dec_2mode(ct[z], kv, &alphas[0], 0);
                            if ((tmask >> pch) & 1) != 0 {
                                mm |= 1u32 << kv;
                            }
                        }
                        tkv[z] = mm;
                    }
                }
                let mut init_dom = [ALL26; 12];
                if (req_mask.count_ones() as usize) == p {
                    for j in 0..p {
                        init_dom[j] = req_mask;
                    }
                }
                let mut dom_hits = Vec::new();
                for sf in 0..p {
                    let mut d0 = init_dom;
                    if propagate_and_check_dom(&mut d0, req_mask, p) {
                        domain_dfs_subspan(
                            z_first, z_last, sf, &d0, &req_z, &pt_z, &tkv, req_mask, tmask, rule, p, &mut dom_hits, sf,
                        );
                    }
                }
                let mut raw_sols = Vec::new();
                for (sf, dom) in dom_hits {
                    for s0 in 0..p {
                        let mut kw = [255u8; 12];
                        full_causal_dfs_from_dom(
                            0, n_sm, s0, z_first, sf, &ct, &req_z, &pt_z, &dom, &alphas[0], 0, tmask, rule, p, s0, &mut kw, &mut raw_sols,
                        );
                    }
                }
                for (s0, ka) in raw_sols {
                    let mut cands = vec![[ka[0], ka[1], ka[2]]];
                    for sl in 0..p {
                        if cands[0][sl] == 255 {
                            let mut nxt = Vec::new();
                            for c_arr in &cands {
                                for v in 0..26u8 {
                                    let mut cl = *c_arr;
                                    cl[sl] = v;
                                    nxt.push(cl);
                                }
                            }
                            cands = nxt;
                        }
                    }
                    for ca in cands {
                        sol_set.insert((s0, ca));
                    }
                }
            }
            assert_eq!(sol_set, bf_set, "Oracle A mismatch");
            verified += 1;
        }
    }

    // 2. Oracle B (4 checks): CT-triggered irregular stepping
    for &tmask in &trig_list {
        for rule in 0..2 {
            let mut bf_set = HashSet::new();
            for s0 in 0..p {
                for k0 in 0..26u8 {
                    for k1 in 0..26u8 {
                        for k2 in 0..26u8 {
                            let key = [k0, k1, k2];
                            let mut s = s0;
                            let mut ok = true;
                            for z in 0..n_sm {
                                if pt_z[z] != 255 {
                                    let pch = dec_2mode(ct[z], key[s], &alphas[0], 1);
                                    if pch != pt_z[z] {
                                        ok = false;
                                        break;
                                    }
                                }
                                s = step_rule(s, ((tmask >> ct[z]) & 1) != 0, rule, p);
                            }
                            if ok {
                                bf_set.insert((s0, key));
                            }
                        }
                    }
                }
            }
            let mut sol_set = HashSet::new();
            for s0 in 0..p {
                let mut traj = [0u8; 23];
                let mut s = s0;
                for z in 0..n_sm {
                    traj[z] = s as u8;
                    s = step_rule(s, ((tmask >> ct[z]) & 1) != 0, rule, p);
                }
                let mut ks = [255u8; 3];
                let mut ok = true;
                for &(z, pch) in &scattered_cribs {
                    let req = req_key_2mode(pch, ct[z], &alphas[0], 1);
                    let sl = traj[z] as usize;
                    if ks[sl] != 255 && ks[sl] != req {
                        ok = false;
                        break;
                    }
                    ks[sl] = req;
                }
                if ok {
                    let mut cands = vec![ks];
                    for sl in 0..p {
                        if cands[0][sl] == 255 {
                            let mut nxt = Vec::new();
                            for c_arr in &cands {
                                for v in 0..26u8 {
                                    let mut cl = *c_arr;
                                    cl[sl] = v;
                                    nxt.push(cl);
                                }
                            }
                            cands = nxt;
                        }
                    }
                    for ca in cands {
                        sol_set.insert((s0, ca));
                    }
                }
            }
            assert_eq!(sol_set, bf_set, "Oracle B mismatch");
            verified += 1;
        }
    }

    // 3. Oracle C (6 checks): Trans->Sub Base-26 Carry (ADD/SUB_PK/SUB_KP x LTR/RTL)
    let mut crib_pidx = [255u8; 23];
    for &(z, pch) in &scattered_cribs {
        crib_pidx[z] = pch;
    }
    for op in 0..3u8 {
        for &rtl in &[false, true] {
            let mut bf_set = HashSet::new();
            for c0 in 0..2u8 {
                for k0 in 0..26u8 {
                    for k1 in 0..26u8 {
                        for k2 in 0..26u8 {
                            let key = [k0, k1, k2];
                            let mut c = c0;
                            let mut pt = [0u8; 23];
                            if !rtl {
                                for z in 0..n_sm {
                                    let (pv, cn) = carry_dec_step(ct[z], key[z % p], c, op);
                                    pt[z] = pv;
                                    c = cn;
                                }
                            } else {
                                for z in (0..n_sm).rev() {
                                    let (pv, cn) = carry_dec_step(ct[z], key[z % p], c, op);
                                    pt[z] = pv;
                                    c = cn;
                                }
                            }
                            if scattered_cribs.iter().all(|&(z, exp)| pt[z] == exp) {
                                bf_set.insert((c0, key));
                            }
                        }
                    }
                }
            }

            let mut sol_set = HashSet::new();
            let mut rm = [ALL26; 16];
            let mut ok_rm = true;
            for &(z, pv) in &scattered_cribs {
                let (kv0, _) = carry_req_step(pv, ct[z], 0, op);
                let (kv1, _) = carry_req_step(pv, ct[z], 1, op);
                let r = z % p;
                rm[r] &= (1u32 << kv0) | (1u32 << kv1);
                if rm[r] == 0 {
                    ok_rm = false;
                    break;
                }
            }
            if ok_rm {
                let mut raw = Vec::new();
                for c0 in 0..2u8 {
                    let mut kw = [255u8; 16];
                    carry_trans_sub_dfs(
                        0, n_sm, rtl, c0, &ct, &crib_pidx, &rm, op, p, c0, &mut kw, &mut raw,
                    );
                }
                for (c0, ka) in raw {
                    let mut cands = vec![[ka[0], ka[1], ka[2]]];
                    for sl in 0..p {
                        if cands[0][sl] == 255 {
                            let mut nxt = Vec::new();
                            for c_arr in &cands {
                                for v in 0..26u8 {
                                    let mut cl = *c_arr;
                                    cl[sl] = v;
                                    nxt.push(cl);
                                }
                            }
                            cands = nxt;
                        }
                    }
                    for ca in cands {
                        sol_set.insert((c0, ca));
                    }
                }
            }
            assert_eq!(sol_set, bf_set, "Oracle C mismatch");
            verified += 1;
        }
    }

    // 4. Oracle D (5 checks): Dual-Key Multiplexer (p0=2, p1=2) including causal pt_prev x global
    let p0 = 2usize;
    let p1 = 2usize;
    let contig_cribs: [(usize, u8); 8] = [
        (4, 4), (5, 0), (6, 18), (7, 19), (14, 1), (15, 4), (16, 17), (17, 11),
    ];
    let tmask_d = (1u32 << 0) | (1u32 << 4) | (1u32 << 8) | (1u32 << 14) | (1u32 << 18) | (1u32 << 19);
    // 4 checks: (ct_curr/ct_prev) x (global/local)
    for drv in 0..2 {
        for use_loc in 0..2 {
            let mut bf_set = HashSet::new();
            for a0 in 0..26u8 {
                for a1 in 0..26u8 {
                    for b0 in 0..26u8 {
                        for b1 in 0..26u8 {
                            let kc = [a0, a1, b0, b1];
                            let mut cnt = [0usize; 2];
                            let mut ok = true;
                            for u in 0..n_sm {
                                let ref_c = if drv == 0 { ct[u] } else if u > 0 { ct[u - 1] } else { 0 };
                                let ch = ((tmask_d >> ref_c) & 1) as usize;
                                let sl = if ch == 0 {
                                    if use_loc == 0 { u % p0 } else { cnt[0] % p0 }
                                } else {
                                    p0 + if use_loc == 0 { u % p1 } else { cnt[1] % p1 }
                                };
                                cnt[ch] += 1;
                                for &(cu, exp_p) in &contig_cribs {
                                    if cu == u {
                                        if dec_2mode(ct[u], kc[sl], &alphas[0], 0) != exp_p {
                                            ok = false;
                                        }
                                    }
                                }
                                if !ok { break; }
                            }
                            if ok {
                                bf_set.insert(kc);
                            }
                        }
                    }
                }
            }
            let mut ch_b = [0usize; 23];
            let mut ch_l = [0usize; 23];
            let mut cnt = [0usize; 2];
            for u in 0..n_sm {
                let ref_c = if drv == 0 { ct[u] } else if u > 0 { ct[u - 1] } else { 0 };
                let ch = ((tmask_d >> ref_c) & 1) as usize;
                ch_b[u] = ch;
                ch_l[u] = cnt[ch];
                cnt[ch] += 1;
            }
            let mut sol_set = HashSet::new();
            let mut ks = [255u8; 4];
            let mut ok = true;
            for &(u, exp_p) in &contig_cribs {
                let req = req_key_2mode(exp_p, ct[u], &alphas[0], 0);
                let ch = ch_b[u];
                let sl = if ch == 0 {
                    if use_loc == 0 { u % p0 } else { ch_l[u] % p0 }
                } else {
                    p0 + if use_loc == 0 { u % p1 } else { ch_l[u] % p1 }
                };
                if ks[sl] != 255 && ks[sl] != req {
                    ok = false;
                    break;
                }
                ks[sl] = req;
            }
            if ok {
                let mut cands = vec![ks];
                for sl in 0..4 {
                    if cands[0][sl] == 255 {
                        let mut nxt = Vec::new();
                        for ca in &cands {
                            for v in 0..26u8 {
                                let mut cl = *ca;
                                cl[sl] = v;
                                nxt.push(cl);
                            }
                        }
                        cands = nxt;
                    }
                }
                for ca in cands {
                    sol_set.insert(ca);
                }
            }
            assert_eq!(sol_set, bf_set, "Oracle D CT mismatch");
            verified += 1;
        }
    }
    // 5th check in Oracle D: pt_prev x global
    {
        let mut bf_set = HashSet::new();
        for a0 in 0..26u8 {
            for a1 in 0..26u8 {
                for b0 in 0..26u8 {
                    for b1 in 0..26u8 {
                        let kc = [a0, a1, b0, b1];
                        let mut prev_p = 0u8;
                        let mut pt = [0u8; 23];
                        for u in 0..n_sm {
                            let ch = ((tmask_d >> prev_p) & 1) as usize;
                            let sl = if ch == 0 { u % p0 } else { p0 + (u % p1) };
                            let pch = dec_2mode(ct[u], kc[sl], &alphas[0], 0);
                            pt[u] = pch;
                            prev_p = pch;
                        }
                        if contig_cribs.iter().all(|&(cu, exp)| pt[cu] == exp) {
                            bf_set.insert(kc);
                        }
                    }
                }
            }
        }
        let mut sol_set = HashSet::new();
        // Interior cribs: (5,0) prev=4; (6,18) prev=0; (7,19) prev=18; (15,4) prev=1; (16,17) prev=4; (17,11) prev=17
        let interior: [(usize, u8, u8); 6] = [
            (5, 0, 4), (6, 18, 0), (7, 19, 18), (15, 4, 1), (16, 17, 4), (17, 11, 17),
        ];
        let mut base_k = [255u8; 16];
        let mut ok_int = true;
        for &(u, cur_p, prv_p) in &interior {
            let ch = ((tmask_d >> prv_p) & 1) as usize;
            let sl = if ch == 0 { u % p0 } else { p0 + (u % p1) };
            let req = req_key_2mode(cur_p, ct[u], &alphas[0], 0);
            if base_k[sl] != 255 && base_k[sl] != req {
                ok_int = false;
                break;
            }
            base_k[sl] = req;
        }
        if ok_int {
            for b_a in 0..2u8 {
                for b_b in 0..2u8 {
                    let mut kw = base_k;
                    let sl_a = if b_a == 0 { 4 % p0 } else { p0 + (4 % p1) };
                    let req_a = req_key_2mode(4, ct[4], &alphas[0], 0);
                    if kw[sl_a] != 255 && kw[sl_a] != req_a { continue; }
                    kw[sl_a] = req_a;

                    let sl_b = if b_b == 0 { 14 % p0 } else { p0 + (14 % p1) };
                    let req_b = req_key_2mode(1, ct[14], &alphas[0], 0);
                    if kw[sl_b] != 255 && kw[sl_b] != req_b { continue; }
                    kw[sl_b] = req_b;

                    let mut seg1 = Vec::new();
                    dual_pt_prev_dfs_seg(0, 4, 0, b_a, &ct, &alphas[0], 0, tmask_d, p0, p1, &mut kw, &mut seg1);
                    for mut k1 in seg1 {
                        let mut seg2 = Vec::new();
                        dual_pt_prev_dfs_seg(8, 14, 19, b_b, &ct, &alphas[0], 0, tmask_d, p0, p1, &mut k1, &mut seg2);
                        for kf in seg2 {
                            let mut cands = vec![[kf[0], kf[1], kf[2], kf[3]]];
                            for sl in 0..4 {
                                if cands[0][sl] == 255 {
                                    let mut nxt = Vec::new();
                                    for ca in &cands {
                                        for v in 0..26u8 {
                                            let mut cl = *ca;
                                            cl[sl] = v;
                                            nxt.push(cl);
                                        }
                                    }
                                    cands = nxt;
                                }
                            }
                            for ca in cands {
                                sol_set.insert(ca);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(sol_set, bf_set, "Oracle D pt_prev mismatch");
        verified += 1;
    }

    verified
}

// ============================================================================
// Full 97-Char Job Execution Across All 105,982 Routes
// ============================================================================

struct OuterCtTraj {
    // [p][ti][rule][s0] -> [u8; N], p in 2..=13
    by_p: Vec<Vec<Vec<Vec<[u8; N]>>>>,
}

impl OuterCtTraj {
    fn build(ct: &[u8; N], trig_masks: &[u32]) -> Self {
        let nt = trig_masks.len();
        let mut by_p = vec![Vec::new(); 14];
        for p in 2..=13 {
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
    // Family A
    fam_a_pigeonhole_tuples_le10: u64,
    fam_a_sat_by_p: [u64; 11],
    fam_a_hold_bc_sat: u64,
    fam_a_hold_best: Option<HitRecord>,
    fam_a_top: Vec<HitRecord>,
    // Family B
    fam_b_sat_by_p: [u64; 14],
    fam_b_hold_bc_sat: u64,
    fam_b_hold_best: Option<HitRecord>,
    fam_b_top: Vec<HitRecord>,
    // Family C
    fam_c_res_mask_surv_by_p: [u64; 13],
    fam_c_sat_by_p: [u64; 13],
    fam_c_top: Vec<HitRecord>,
    // Family D
    fam_d_sat_by_psum: [u64; 13],
    fam_d_top: Vec<HitRecord>,
    elapsed_sec: f64,
}

fn solve_job(
    job_id: &str,
    ct: &[u8; N],
    do_holdout: bool,
    routes: &[[u8; N]],
    alphas: &[AlphaMap; 2],
    trig28_names: &[String],
    trig28_masks: &[u32],
    dyn6_names: &[&'static str; 6],
    dyn6_masks: &[u32; 6],
    lm: &BigramLm,
    n_threads: usize,
) -> JobSummary {
    let t0 = Instant::now();
    let n_routes = routes.len();
    let outer_traj = OuterCtTraj::build(ct, trig28_masks);

    // Precompute outer CT channel streams for Family D Trans->Sub (ct_curr / ct_prev)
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

    // Precompute CT indices under STD & KRYPTOS for Family C
    let mut ct_alpha_idx = [[0u8; N]; 2];
    for a_i in 0..2 {
        for z in 0..N {
            ct_alpha_idx[a_i][z] = alphas[a_i].to_idx[ct[z] as usize];
        }
    }

    // Precompute 24 crib tuples (u, p_std)
    let mut cribs_24 = [(0usize, 0u8); 24];
    for k in 0..ENE_LEN {
        cribs_24[k] = (ENE_START + k, ENE_PT[k]);
    }
    for k in 0..BC_LEN {
        cribs_24[ENE_LEN + k] = (BC_START + k, BC_PT[k]);
    }

    // Precompute 22 interior cribs for Sub->Trans pt_prev (u in 22..=33 and 64..=73)
    let mut pt_prev_int = [(0usize, 0u8, 0u8); 22];
    for k in 1..ENE_LEN {
        pt_prev_int[k - 1] = (ENE_START + k, ENE_PT[k], ENE_PT[k - 1]);
    }
    for k in 1..BC_LEN {
        pt_prev_int[12 + k - 1] = (BC_START + k, BC_PT[k], BC_PT[k - 1]);
    }

    // Precompute (p0, p1) pairs grouped by p_sum = p0 + p1 in 2..=12 (p0, p1 in 1..=8)
    let mut pairs_by_sum: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 13];
    for p0 in 1..=8 {
        for p1 in 1..=8 {
            if p0 + p1 <= 12 {
                pairs_by_sum[p0 + p1].push((p0, p1));
            }
        }
    }

    let next_idx = AtomicUsize::new(0);
    let shared = Mutex::new((
        0u64,
        [0u64; 11], 0u64, None::<HitRecord>, Vec::<HitRecord>::new(),
        [0u64; 14], 0u64, None::<HitRecord>, Vec::<HitRecord>::new(),
        [0u64; 13], [0u64; 13], Vec::<HitRecord>::new(),
        [0u64; 13], Vec::<HitRecord>::new(),
    ));

    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_idx;
            let shared_ref = &shared;
            let outer_traj_ref = &outer_traj;
            let outer_bit_ref = &outer_ch_bit;
            let outer_loc_ref = &outer_ch_loc;
            let ct_aidx_ref = &ct_alpha_idx;
            let pairs_ref = &pairs_by_sum;

            s.spawn(move || {
                let mut loc_a_pig = 0u64;
                let mut loc_a_p = [0u64; 11];
                let mut loc_a_hold_sat = 0u64;
                let mut loc_a_hold_best: Option<HitRecord> = None;
                let mut loc_a_top: Vec<HitRecord> = Vec::new();

                let mut loc_b_p = [0u64; 14];
                let mut loc_b_hold_sat = 0u64;
                let mut loc_b_hold_best: Option<HitRecord> = None;
                let mut loc_b_top: Vec<HitRecord> = Vec::new();

                let mut loc_c_rm = [0u64; 13];
                let mut loc_c_p = [0u64; 13];
                let mut loc_c_top: Vec<HitRecord> = Vec::new();

                let mut loc_d_p = [0u64; 13];
                let mut loc_d_top: Vec<HitRecord> = Vec::new();

                let mut dom_hits = Vec::new();
                let mut raw_sols = Vec::new();
                let mut carry_sols = Vec::new();

                loop {
                    let start = next_ref.fetch_add(256, AtomicOrdering::Relaxed);
                    if start >= n_routes {
                        break;
                    }
                    let end = (start + 256).min(n_routes);

                    for r_idx in start..end {
                        let route = &routes[r_idx];
                        let mut mid_ct = [0u8; N];
                        for u in 0..N {
                            mid_ct[u] = ct[route[u] as usize];
                        }

                        // Precompute Families A, B, D per (alpha, canonical mode in 0..2)
                        for a_i in 0..2 {
                            let alpha = &alphas[a_i];
                            for mode in 0..2u8 {
                                let mname = if mode == 0 { "Vig" } else { "Beau" };
                                let mut req_24_u = [0u8; 24];
                                let mut mask_24 = 0u32;
                                let mut mask_bc = 0u32;
                                for idx_c in 0..24 {
                                    let (u, p_s) = cribs_24[idx_c];
                                    let kv = req_key_2mode(p_s, mid_ct[u], alpha, mode);
                                    req_24_u[idx_c] = kv;
                                    mask_24 |= 1u32 << kv;
                                    if idx_c >= ENE_LEN {
                                        mask_bc |= 1u32 << kv;
                                    }
                                }
                                let d_24 = mask_24.count_ones() as usize;
                                let d_bc = mask_bc.count_ones() as usize;

                                // ────────────────────────────────────────────────────
                                // FAMILY A: Trans->Sub PT-triggered stepping (p=2..10)
                                // ────────────────────────────────────────────────────
                                if d_24 <= 10 {
                                    loc_a_pig += 1;
                                    let mut req_z = [255u8; N];
                                    let mut pt_z = [255u8; N];
                                    let mut z_first = N;
                                    let mut z_last = 0usize;
                                    for idx_c in 0..24 {
                                        let (u, p_s) = cribs_24[idx_c];
                                        let z = route[u] as usize;
                                        req_z[z] = req_24_u[idx_c];
                                        pt_z[z] = p_s;
                                        if z < z_first { z_first = z; }
                                        if z > z_last { z_last = z; }
                                    }
                                    let p_min = d_24.max(2);
                                    for ti in 0..28 {
                                        let tmask = trig28_masks[ti];
                                        let mut tkv = [0u32; N];
                                        for z in z_first..=z_last {
                                            if req_z[z] == 255 {
                                                let mut mm = 0u32;
                                                for kv in 0..26u8 {
                                                    let pch = dec_2mode(ct[z], kv, alpha, mode);
                                                    if ((tmask >> pch) & 1) != 0 {
                                                        mm |= 1u32 << kv;
                                                    }
                                                }
                                                tkv[z] = mm;
                                            }
                                        }
                                        for p in p_min..=10 {
                                            let mut init_dom = [ALL26; 12];
                                            if d_24 == p {
                                                for j in 0..p {
                                                    init_dom[j] = mask_24;
                                                }
                                            }
                                            for rule in 0..3 {
                                                dom_hits.clear();
                                                for sf in 0..p {
                                                    let mut d0 = init_dom;
                                                    if propagate_and_check_dom(&mut d0, mask_24, p) {
                                                        domain_dfs_subspan(
                                                            z_first, z_last, sf, &d0, &req_z, &pt_z, &tkv,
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
                                                                0, N, s0, z_first, sf, ct, &req_z, &pt_z,
                                                                dom, alpha, mode, tmask, rule, p, s0, &mut kw, &mut raw_sols,
                                                            );
                                                        }
                                                    }
                                                    if !raw_sols.is_empty() {
                                                        raw_sols.sort_unstable();
                                                        raw_sols.dedup();
                                                        let rname = match rule { 0 => "reset", 1 => "hold", _ => "double" };
                                                        for &(s0, ref ka) in &raw_sols {
                                                            loc_a_p[p] += 1;
                                                            let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                                &|kslice| decrypt_trans_to_sub_pt_step(ct, route, alpha, mode, tmask, rule, p, kslice, s0),
                                                                &ka[0..p],
                                                                p,
                                                                lm,
                                                            );
                                                            push_top(&mut loc_a_top, HitRecord {
                                                                family: "A_trans_sub_pt_step",
                                                                r_idx,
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
                                    }
                                }

                                // FAMILY A Holdout: BC-only (11 cribs, p = 2..5) -> score ENE
                                if do_holdout && d_bc <= 5 {
                                    let mut req_z = [255u8; N];
                                    let mut pt_z = [255u8; N];
                                    let mut z_first = N;
                                    let mut z_last = 0usize;
                                    for k in 0..BC_LEN {
                                        let u = BC_START + k;
                                        let z = route[u] as usize;
                                        req_z[z] = req_24_u[ENE_LEN + k];
                                        pt_z[z] = BC_PT[k];
                                        if z < z_first { z_first = z; }
                                        if z > z_last { z_last = z; }
                                    }
                                    let p_min = d_bc.max(2);
                                    for ti in 0..28 {
                                        let tmask = trig28_masks[ti];
                                        let mut tkv = [0u32; N];
                                        for z in z_first..=z_last {
                                            if req_z[z] == 255 {
                                                let mut mm = 0u32;
                                                for kv in 0..26u8 {
                                                    let pch = dec_2mode(ct[z], kv, alpha, mode);
                                                    if ((tmask >> pch) & 1) != 0 {
                                                        mm |= 1u32 << kv;
                                                    }
                                                }
                                                tkv[z] = mm;
                                            }
                                        }
                                        for p in p_min..=5 {
                                            let mut init_dom = [ALL26; 12];
                                            if d_bc == p {
                                                for j in 0..p {
                                                    init_dom[j] = mask_bc;
                                                }
                                            }
                                            for rule in 0..3 {
                                                dom_hits.clear();
                                                for sf in 0..p {
                                                    let mut d0 = init_dom;
                                                    if propagate_and_check_dom(&mut d0, mask_bc, p) {
                                                        domain_dfs_subspan(
                                                            z_first, z_last, sf, &d0, &req_z, &pt_z, &tkv,
                                                            mask_bc, tmask, rule, p, &mut dom_hits, sf,
                                                        );
                                                    }
                                                }
                                                if !dom_hits.is_empty() {
                                                    raw_sols.clear();
                                                    for &(sf, ref dom) in &dom_hits {
                                                        for s0 in 0..p {
                                                            let mut kw = [255u8; 12];
                                                            full_causal_dfs_from_dom(
                                                                0, N, s0, z_first, sf, ct, &req_z, &pt_z,
                                                                dom, alpha, mode, tmask, rule, p, s0, &mut kw, &mut raw_sols,
                                                            );
                                                        }
                                                    }
                                                    if !raw_sols.is_empty() {
                                                        raw_sols.sort_unstable();
                                                        raw_sols.dedup();
                                                        let rname = match rule { 0 => "reset", 1 => "hold", _ => "double" };
                                                        for &(s0, ref ka) in &raw_sols {
                                                            loc_a_hold_sat += 1;
                                                            let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                                &|kslice| decrypt_trans_to_sub_pt_step(ct, route, alpha, mode, tmask, rule, p, kslice, s0),
                                                                &ka[0..p],
                                                                p,
                                                                lm,
                                                            );
                                                            let mut eh = 0usize;
                                                            for k in 0..ENE_LEN {
                                                                if best_pt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                                            }
                                                            let cand = HitRecord {
                                                                family: "A_holdout_bc_to_ene",
                                                                r_idx,
                                                                desc: format!("Trans->Sub/{}/{}/{}/trig={}", alpha.name, mname, rname, trig28_names[ti]),
                                                                p,
                                                                init_state: s0,
                                                                unk_ll: best_ll,
                                                                unk_ioc: unknown_ioc(&best_pt),
                                                                ene_hits: eh,
                                                                bc_hits: 11,
                                                                key: best_k,
                                                                pt: best_pt,
                                                            };
                                                            if loc_a_hold_best.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                                loc_a_hold_best = Some(cand);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // ────────────────────────────────────────────────────
                                // FAMILY B: CT / MID-triggered stepping (p = 2..13)
                                // ────────────────────────────────────────────────────
                                if d_24 <= 13 {
                                    let p_min = d_24.max(2);
                                    // B.1 Trans->Sub (CT[z] triggers)
                                    let mut crib_z = [0usize; 24];
                                    for idx_c in 0..24 {
                                        crib_z[idx_c] = route[cribs_24[idx_c].0] as usize;
                                    }
                                    for p in p_min..=13 {
                                        let tp = &outer_traj_ref.by_p[p];
                                        for ti in 0..28 {
                                            for rule in 0..3 {
                                                for s0 in 0..p {
                                                    let traj = &tp[ti][rule][s0];
                                                    let mut ks = [255u8; 16];
                                                    let mut ok = true;
                                                    for idx_c in 0..24 {
                                                        let sl = traj[crib_z[idx_c]] as usize;
                                                        let rk = req_24_u[idx_c];
                                                        if ks[sl] != 255 && ks[sl] != rk {
                                                            ok = false;
                                                            break;
                                                        }
                                                        ks[sl] = rk;
                                                    }
                                                    if ok {
                                                        loc_b_p[p] += 1;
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
                                                        push_top(&mut loc_b_top, HitRecord {
                                                            family: "B_ct_step",
                                                            r_idx,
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

                                    // B.2 Sub->Trans (MID[u] triggers)
                                    let mut req_u_full = [255u8; N];
                                    for idx_c in 0..24 {
                                        req_u_full[cribs_24[idx_c].0] = req_24_u[idx_c];
                                    }
                                    for ti in 0..28 {
                                        let tm = trig28_masks[ti];
                                        let mut mtrig = [false; N];
                                        for u in 0..N {
                                            mtrig[u] = ((tm >> mid_ct[u]) & 1) != 0;
                                        }
                                        for p in p_min..=13 {
                                            for rule in 0..3 {
                                                for s0 in 0..p {
                                                    let mut ks = [255u8; 16];
                                                    let mut s = s0;
                                                    let mut ok = true;
                                                    for u in 0..=73 {
                                                        let rk = req_u_full[u];
                                                        if rk != 255 {
                                                            if ks[s] != 255 && ks[s] != rk {
                                                                ok = false;
                                                                break;
                                                            }
                                                            ks[s] = rk;
                                                        }
                                                        s = step_rule(s, mtrig[u], rule, p);
                                                    }
                                                    if ok {
                                                        loc_b_p[p] += 1;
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
                                                        push_top(&mut loc_b_top, HitRecord {
                                                            family: "B_ct_step",
                                                            r_idx,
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

                                // FAMILY B Holdout: BC-only (11 cribs, p = 2..7) -> score ENE
                                if do_holdout && d_bc <= 7 {
                                    let p_min = d_bc.max(2);
                                    let mut bc_z = [0usize; BC_LEN];
                                    for k in 0..BC_LEN {
                                        bc_z[k] = route[BC_START + k] as usize;
                                    }
                                    // B.1 Holdout Trans->Sub
                                    for p in p_min..=7 {
                                        let tp = &outer_traj_ref.by_p[p];
                                        for ti in 0..28 {
                                            for rule in 0..3 {
                                                for s0 in 0..p {
                                                    let traj = &tp[ti][rule][s0];
                                                    let mut ks = [255u8; 16];
                                                    let mut ok = true;
                                                    for k in 0..BC_LEN {
                                                        let sl = traj[bc_z[k]] as usize;
                                                        let rk = req_24_u[ENE_LEN + k];
                                                        if ks[sl] != 255 && ks[sl] != rk {
                                                            ok = false;
                                                            break;
                                                        }
                                                        ks[sl] = rk;
                                                    }
                                                    if ok {
                                                        loc_b_hold_sat += 1;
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
                                                        let mut eh = 0usize;
                                                        for k in 0..ENE_LEN {
                                                            if best_pt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                                        }
                                                        let cand = HitRecord {
                                                            family: "B_holdout_bc_to_ene",
                                                            r_idx,
                                                            desc: format!("Trans->Sub/{}/{}/{}/trig={}", alpha.name, mname, rname, trig28_names[ti]),
                                                            p,
                                                            init_state: s0,
                                                            unk_ll: best_ll,
                                                            unk_ioc: unknown_ioc(&best_pt),
                                                            ene_hits: eh,
                                                            bc_hits: 11,
                                                            key: best_k,
                                                            pt: best_pt,
                                                        };
                                                        if loc_b_hold_best.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                            loc_b_hold_best = Some(cand);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // B.2 Holdout Sub->Trans
                                    for ti in 0..28 {
                                        let tm = trig28_masks[ti];
                                        let mut mtrig = [false; N];
                                        for u in 0..N {
                                            mtrig[u] = ((tm >> mid_ct[u]) & 1) != 0;
                                        }
                                        for p in p_min..=7 {
                                            for rule in 0..3 {
                                                for s0 in 0..p {
                                                    let mut ks = [255u8; 16];
                                                    let mut s = s0;
                                                    let mut ok = true;
                                                    for u in 0..=73 {
                                                        if u >= BC_START {
                                                            let rk = req_24_u[ENE_LEN + (u - BC_START)];
                                                            if ks[s] != 255 && ks[s] != rk {
                                                                ok = false;
                                                                break;
                                                            }
                                                            ks[s] = rk;
                                                        }
                                                        s = step_rule(s, mtrig[u], rule, p);
                                                    }
                                                    if ok {
                                                        loc_b_hold_sat += 1;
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
                                                        let mut eh = 0usize;
                                                        for k in 0..ENE_LEN {
                                                            if best_pt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                                        }
                                                        let cand = HitRecord {
                                                            family: "B_holdout_bc_to_ene",
                                                            r_idx,
                                                            desc: format!("Sub->Trans/{}/{}/{}/trig={}", alpha.name, mname, rname, trig28_names[ti]),
                                                            p,
                                                            init_state: s0,
                                                            unk_ll: best_ll,
                                                            unk_ioc: unknown_ioc(&best_pt),
                                                            ene_hits: eh,
                                                            bc_hits: 11,
                                                            key: best_k,
                                                            pt: best_pt,
                                                        };
                                                        if loc_b_hold_best.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                            loc_b_hold_best = Some(cand);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // ────────────────────────────────────────────────────
                                // FAMILY D: Dual-Key Multiplexer (p0+p1 <= 12)
                                // ────────────────────────────────────────────────────
                                if d_24 <= 12 {
                                    let psum_min = d_24.max(2);
                                    for ti in 0..6 {
                                        let tmask = dyn6_masks[ti];
                                        let tname = dyn6_names[ti];

                                        // D.1 Trans->Sub (ct_curr / ct_prev x global / local)
                                        for drv in 0..2 {
                                            let mut c24 = [(0usize, 0usize, 0u8, 0u8); 24];
                                            for idx_c in 0..24 {
                                                let z = route[cribs_24[idx_c].0] as usize;
                                                c24[idx_c] = (
                                                    z,
                                                    outer_loc_ref[ti][drv][z],
                                                    outer_bit_ref[ti][drv][z],
                                                    req_24_u[idx_c],
                                                );
                                            }
                                            for use_loc in 0..2 {
                                                for psum in psum_min..=12 {
                                                    for &(p0, p1) in &pairs_ref[psum] {
                                                        let mut kc = [255u8; 16];
                                                        let mut ok = true;
                                                        for &(z, lcnt, b, rk) in &c24 {
                                                            let sl = if b == 0 {
                                                                if use_loc == 0 { z % p0 } else { lcnt % p0 }
                                                            } else {
                                                                p0 + if use_loc == 0 { z % p1 } else { lcnt % p1 }
                                                            };
                                                            if kc[sl] != 255 && kc[sl] != rk {
                                                                ok = false;
                                                                break;
                                                            }
                                                            kc[sl] = rk;
                                                        }
                                                        if ok {
                                                            loc_d_p[psum] += 1;
                                                            let dname = if drv == 0 { "ct_curr" } else { "ct_prev" };
                                                            let cname = if use_loc == 0 { "global" } else { "local" };
                                                            let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                                &|kslice| {
                                                                    let mut pt = [0u8; N];
                                                                    for u in 0..N {
                                                                        let z = route[u] as usize;
                                                                        let b = outer_bit_ref[ti][drv][z];
                                                                        let lcnt = outer_loc_ref[ti][drv][z];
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
                                                            push_top(&mut loc_d_top, HitRecord {
                                                                family: "D_dual_key_mux",
                                                                r_idx,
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

                                        // D.2 Sub->Trans (mid_curr / mid_prev x global / local)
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
                                            for idx_c in 0..24 {
                                                let u = cribs_24[idx_c].0;
                                                c24[idx_c] = (u, m_loc[u], m_bit[u], req_24_u[idx_c]);
                                            }
                                            for use_loc in 0..2 {
                                                for psum in psum_min..=12 {
                                                    for &(p0, p1) in &pairs_ref[psum] {
                                                        let mut kc = [255u8; 16];
                                                        let mut ok = true;
                                                        for &(u, lcnt, b, rk) in &c24 {
                                                            let sl = if b == 0 {
                                                                if use_loc == 0 { u % p0 } else { lcnt % p0 }
                                                            } else {
                                                                p0 + if use_loc == 0 { u % p1 } else { lcnt % p1 }
                                                            };
                                                            if kc[sl] != 255 && kc[sl] != rk {
                                                                ok = false;
                                                                break;
                                                            }
                                                            kc[sl] = rk;
                                                        }
                                                        if ok {
                                                            loc_d_p[psum] += 1;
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
                                                            push_top(&mut loc_d_top, HitRecord {
                                                                family: "D_dual_key_mux",
                                                                r_idx,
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

                                        // D.3 Sub->Trans pt_prev x global (p0 + p1 <= 11), exact 4-case + causal DFS
                                        if d_24 <= 11 {
                                            let mut int_22 = [(0usize, 0u8, 0u8); 22];
                                            for j in 0..22 {
                                                let (u, cur_p, prv_p) = pt_prev_int[j];
                                                let b = ((tmask >> prv_p) & 1) as u8;
                                                let rk = req_key_2mode(cur_p, mid_ct[u], alpha, mode);
                                                int_22[j] = (u, b, rk);
                                            }
                                            let rk_21 = req_24_u[0];
                                            let rk_63 = req_24_u[ENE_LEN];
                                            for psum in psum_min..=11 {
                                                for &(p0, p1) in &pairs_ref[psum] {
                                                    let mut base_k = [255u8; 16];
                                                    let mut ok_int = true;
                                                    for &(u, b, rk) in &int_22 {
                                                        let sl = if b == 0 { u % p0 } else { p0 + (u % p1) };
                                                        if base_k[sl] != 255 && base_k[sl] != rk {
                                                            ok_int = false;
                                                            break;
                                                        }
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
                                                            dual_pt_prev_dfs_seg(
                                                                0, ENE_START, 0, b_21, &mid_ct, alpha, mode, tmask, p0, p1, &mut kw, &mut seg1,
                                                            );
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
                                                            loc_d_p[psum] += 1;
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
                                                            push_top(&mut loc_d_top, HitRecord {
                                                                family: "D_dual_key_mux",
                                                                r_idx,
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
                            }
                        }

                        // ────────────────────────────────────────────────────────────────
                        // FAMILY C: Trans->Sub Base-26 Carry/Borrow Arithmetic (p = 2..12)
                        // ────────────────────────────────────────────────────────────────
                        for a_i in 0..2 {
                            let alpha = &alphas[a_i];
                            let c_idx = &ct_aidx_ref[a_i];
                            for op in 0..3u8 {
                                let mut crib_z_masks = [(0usize, 0u8, 0u32); 24];
                                for idx_c in 0..24 {
                                    let (u, p_s) = cribs_24[idx_c];
                                    let z = route[u] as usize;
                                    let pv = alpha.to_idx[p_s as usize];
                                    let cv = c_idx[z];
                                    let (kv0, _) = carry_req_step(pv, cv, 0, op);
                                    let (kv1, _) = carry_req_step(pv, cv, 1, op);
                                    crib_z_masks[idx_c] = (z, pv, (1u32 << kv0) | (1u32 << kv1));
                                }
                                for p in 2..=12 {
                                    let mut rm = [ALL26; 16];
                                    let mut ok_rm = true;
                                    for &(z, _, mz) in &crib_z_masks {
                                        let r = z % p;
                                        rm[r] &= mz;
                                        if rm[r] == 0 {
                                            ok_rm = false;
                                            break;
                                        }
                                    }
                                    if !ok_rm {
                                        continue;
                                    }
                                    loc_c_rm[p] += 1;
                                    let mut crib_pidx = [255u8; N];
                                    for &(z, pv, _) in &crib_z_masks {
                                        crib_pidx[z] = pv;
                                    }
                                    let op_name = match op { 0 => "ADD", 1 => "SUB_PK", _ => "SUB_KP" };
                                    for &rtl in &[false, true] {
                                        carry_sols.clear();
                                        for c0 in 0..2u8 {
                                            let mut kw = [255u8; 16];
                                            carry_trans_sub_dfs(
                                                0, N, rtl, c0, c_idx, &crib_pidx, &rm, op, p, c0, &mut kw, &mut carry_sols,
                                            );
                                        }
                                        if !carry_sols.is_empty() {
                                            carry_sols.sort_unstable();
                                            carry_sols.dedup();
                                            let dir_name = if !rtl { "LTR" } else { "RTL" };
                                            for &(c0, ref ka) in &carry_sols {
                                                loc_c_p[p] += 1;
                                                let (best_k, best_pt, best_ll) = fill_free_slots_best(
                                                    &|kslice| decrypt_trans_to_sub_carry(c_idx, route, alpha, op, rtl, p, kslice, c0),
                                                    &ka[0..p],
                                                    p,
                                                    lm,
                                                );
                                                push_top(&mut loc_c_top, HitRecord {
                                                    family: "C_trans_sub_carry",
                                                    r_idx,
                                                    desc: format!("Trans->Sub/{}/{}/{}", alpha.name, op_name, dir_name),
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

                // Merge thread-local results
                let mut g = shared_ref.lock().unwrap();
                g.0 += loc_a_pig;
                for p in 2..=10 { g.1[p] += loc_a_p[p]; }
                g.2 += loc_a_hold_sat;
                if let Some(cand) = loc_a_hold_best {
                    if g.3.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                        g.3 = Some(cand);
                    }
                }
                for h in loc_a_top { push_top(&mut g.4, h, 12); }

                for p in 2..=13 { g.5[p] += loc_b_p[p]; }
                g.6 += loc_b_hold_sat;
                if let Some(cand) = loc_b_hold_best {
                    if g.7.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                        g.7 = Some(cand);
                    }
                }
                for h in loc_b_top { push_top(&mut g.8, h, 12); }

                for p in 2..=12 {
                    g.9[p] += loc_c_rm[p];
                    g.10[p] += loc_c_p[p];
                }
                for h in loc_c_top { push_top(&mut g.11, h, 12); }

                for psum in 2..=12 { g.12[psum] += loc_d_p[psum]; }
                for h in loc_d_top { push_top(&mut g.13, h, 12); }
            });
        }
    });

    let g = shared.into_inner().unwrap();
    JobSummary {
        id: job_id.to_string(),
        fam_a_pigeonhole_tuples_le10: g.0,
        fam_a_sat_by_p: g.1,
        fam_a_hold_bc_sat: g.2,
        fam_a_hold_best: g.3,
        fam_a_top: g.4,
        fam_b_sat_by_p: g.5,
        fam_b_hold_bc_sat: g.6,
        fam_b_hold_best: g.7,
        fam_b_top: g.8,
        fam_c_res_mask_surv_by_p: g.9,
        fam_c_sat_by_p: g.10,
        fam_c_top: g.11,
        fam_d_sat_by_psum: g.12,
        fam_d_top: g.13,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn load_routes_bin(path: &str) -> Vec<[u8; N]> {
    let mut f = File::open(path).expect("Failed to open routes.bin");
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
            "--routes-bin" => { routes_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let alphas = [
        AlphaMap::new("STD", STD_ALPHA),
        AlphaMap::new("KRYPTOS", KRY_ALPHA),
    ];

    let t_ora = Instant::now();
    let oracle_checks = run_small_scale_oracles(&alphas);
    println!(
        "  [Rust] Small-scale N=23 exhaustive brute-force oracles PASS ({}/{} across Families A, B, C, D in {:.3}s)",
        oracle_checks,
        oracle_checks,
        t_ora.elapsed().as_secs_f64()
    );

    let routes = load_routes_bin(&routes_path);
    let lm = BigramLm::load(&lm_path);
    let (trig28_names, trig28_masks) = build_28_triggers();
    let (dyn6_names, dyn6_masks) = build_6_dyn_triggers(&alphas);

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
        for (k, b) in ct_s.bytes().enumerate() {
            ct[k] = b - b'A';
        }
        let do_hold = parts[2] == "1";
        jobs.push((id, ct, do_hold));
    }

    let t_all = Instant::now();
    let mut summaries = Vec::with_capacity(jobs.len());
    for (idx_j, (jid, ct, do_hold)) in jobs.iter().enumerate() {
        let sum = solve_job(
            jid, ct, *do_hold, &routes, &alphas, &trig28_names, &trig28_masks,
            &dyn6_names, &dyn6_masks, &lm, n_threads,
        );
        let a_tot: u64 = sum.fam_a_sat_by_p[2..=10].iter().sum();
        let b_tot: u64 = sum.fam_b_sat_by_p[2..=13].iter().sum();
        let c_tot: u64 = sum.fam_c_sat_by_p[2..=12].iter().sum();
        let d_tot: u64 = sum.fam_d_sat_by_psum[2..=12].iter().sum();
        println!(
            "  [Rust] [{:02}/{}] {:14} | A={} (hold={}) B={} (hold={}) C={} D={} | {:.2}s",
            idx_j + 1, jobs.len(), sum.id,
            a_tot, sum.fam_a_hold_bc_sat,
            b_tot, sum.fam_b_hold_bc_sat,
            c_tot, d_tot, sum.elapsed_sec
        );
        summaries.push(sum);
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", oracle_checks).unwrap();
    writeln!(out, "  \"n_routes\": {},", routes.len()).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, s) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"elapsed_sec\":{:.4},\"fam_a_pigeonhole_tuples_le10\":{},\"fam_a_sat_by_p\":{},\"fam_a_hold_bc_sat\":{},\"fam_a_hold_best\":{},\"fam_a_top\":{},\"fam_b_sat_by_p\":{},\"fam_b_hold_bc_sat\":{},\"fam_b_hold_best\":{},\"fam_b_top\":{},\"fam_c_res_mask_surv_by_p\":{},\"fam_c_sat_by_p\":{},\"fam_c_top\":{},\"fam_d_sat_by_psum\":{},\"fam_d_top\":{}}}{}",
            s.id,
            s.elapsed_sec,
            s.fam_a_pigeonhole_tuples_le10,
            fmt_u64_slice(&s.fam_a_sat_by_p[2..=10]),
            s.fam_a_hold_bc_sat,
            fmt_opt_hit(&s.fam_a_hold_best),
            fmt_hit_vec(&s.fam_a_top),
            fmt_u64_slice(&s.fam_b_sat_by_p[2..=13]),
            s.fam_b_hold_bc_sat,
            fmt_opt_hit(&s.fam_b_hold_best),
            fmt_hit_vec(&s.fam_b_top),
            fmt_u64_slice(&s.fam_c_res_mask_surv_by_p[2..=12]),
            fmt_u64_slice(&s.fam_c_sat_by_p[2..=12]),
            fmt_hit_vec(&s.fam_c_top),
            fmt_u64_slice(&s.fam_d_sat_by_psum[2..=12]),
            fmt_hit_vec(&s.fam_d_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
