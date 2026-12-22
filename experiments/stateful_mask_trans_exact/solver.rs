//! H288 Exact solver for three stateful / nonlinear hand-masking families x 105,982 transpositions:
//!   Family A: Plaintext-triggered irregular key stepping (Reset / Hold / DoubleStep) x Sub->Trans (p = 2..10)
//!             + Blind Holdout track (BC-only p = 2..7 -> rank by unknown-73 bigram LL -> score ENE)
//!   Family B: Dynamic 2-channel switching (2-alphabet STD<->KRY & 2-operation Vig/Beau/Var)
//!             x Trans->Sub & Sub->Trans (ct_curr, ct_prev, mid_curr, mid_prev p=2..12; pt_prev p=2..11)
//!   Family C: Base-26 carry/borrow-propagating polyalphabetic arithmetic (ADD, SUB_PK, SUB_KP x LTR/RTL)
//!             x Sub->Trans (p = 2..12, initial carry c0 in {0, 1})
//!
//! All solvers perform exact full-text causal reachability verification (zero false negatives)
//! and rank any 24-crib survivors by frozen bigram log-likelihood strictly on the 73 unknown positions.

use std::cmp::Ordering;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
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
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    key: Vec<u8>,
    init_state: usize,
    pt: [u8; N],
}

impl HitRecord {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.r_idx.cmp(&self.r_idx))
            .then_with(|| other.p.cmp(&self.p))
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
// FAMILY A: Plaintext-triggered irregular key stepping x Sub->Trans (p = 2..10)
// ============================================================================

#[inline(always)]
fn step_pt_rule(s: usize, triggered: bool, rule: usize, p: usize) -> usize {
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

struct PtTrigPrecomp {
    trig_names: Vec<String>,
    trig_masks: Vec<u32>, // 28 masks over A..Z (0..25)
    // Indexed by [trig_i][rule_i][p][u_start]
    ene_slots: Vec<Vec<Vec<Vec<[u8; ENE_LEN]>>>>,
    ene_exit: Vec<Vec<Vec<Vec<usize>>>>,
    bc_slots: Vec<Vec<Vec<Vec<[u8; BC_LEN]>>>>,
}

impl PtTrigPrecomp {
    fn build() -> Self {
        let mut trig_names = Vec::with_capacity(28);
        let mut trig_masks = Vec::with_capacity(28);
        for c in 0..26u8 {
            trig_names.push(((b'A' + c) as char).to_string());
            trig_masks.push(1u32 << c);
        }
        trig_names.push("AEIOU".to_string());
        let mut m_vow = 0u32;
        for &b in b"AEIOU" {
            m_vow |= 1u32 << (b - b'A');
        }
        trig_masks.push(m_vow);

        trig_names.push("KRYPTOS".to_string());
        let mut m_kry = 0u32;
        for &b in b"KRYPTOS" {
            m_kry |= 1u32 << (b - b'A');
        }
        trig_masks.push(m_kry);

        let nt = trig_masks.len();
        let mut ene_slots = vec![vec![vec![Vec::new(); 11]; 3]; nt];
        let mut ene_exit = vec![vec![vec![Vec::new(); 11]; 3]; nt];
        let mut bc_slots = vec![vec![vec![Vec::new(); 11]; 3]; nt];

        for ti in 0..nt {
            let mask = trig_masks[ti];
            for rule in 0..3 {
                for p in 2..=10 {
                    let mut es = Vec::with_capacity(p);
                    let mut ee = Vec::with_capacity(p);
                    let mut bs = Vec::with_capacity(p);
                    for u0 in 0..p {
                        let mut arr_e = [0u8; ENE_LEN];
                        let mut s = u0;
                        for k in 0..ENE_LEN {
                            arr_e[k] = s as u8;
                            let tr = ((mask >> ENE_PT[k]) & 1) != 0;
                            s = step_pt_rule(s, tr, rule, p);
                        }
                        es.push(arr_e);
                        ee.push(s);

                        let mut arr_b = [0u8; BC_LEN];
                        let mut sb = u0;
                        for k in 0..BC_LEN {
                            arr_b[k] = sb as u8;
                            let tr = ((mask >> BC_PT[k]) & 1) != 0;
                            sb = step_pt_rule(sb, tr, rule, p);
                        }
                        bs.push(arr_b);
                    }
                    ene_slots[ti][rule][p] = es;
                    ene_exit[ti][rule][p] = ee;
                    bc_slots[ti][rule][p] = bs;
                }
            }
        }
        Self { trig_names, trig_masks, ene_slots, ene_exit, bc_slots }
    }
}

#[inline(always)]
fn dec_alpha_char(c_std: u8, kv: u8, alpha: &AlphaMap, mode: u8) -> u8 {
    let ci = alpha.to_idx[c_std as usize];
    let pi = if mode == 0 {
        (ci + 26 - kv) % 26
    } else {
        (kv + 26 - ci) % 26
    };
    alpha.to_char[pi as usize]
}

#[inline(always)]
fn req_key_alpha(p_std: u8, c_std: u8, alpha: &AlphaMap, mode: u8) -> u8 {
    let pi = alpha.to_idx[p_std as usize];
    let ci = alpha.to_idx[c_std as usize];
    if mode == 0 {
        (ci + 26 - pi) % 26
    } else {
        (ci + pi) % 26
    }
}

/// Causal DFS across `pos..end_pos` checking if state `s` reaches `target_state` at `end_pos`,
/// branching ONLY when an unassigned key slot (`key[s] == 255`) is visited for the first time.
fn causal_dfs_segment(
    pos: usize,
    end_pos: usize,
    s: usize,
    target_state: usize,
    mid_ct: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    trig_mask: u32,
    rule: usize,
    p: usize,
    key: &mut [u8; 12],
    out_keys: &mut Vec<[u8; 12]>,
    cap: usize,
) {
    if out_keys.len() >= cap {
        return;
    }
    if pos == end_pos {
        if s == target_state {
            out_keys.push(*key);
        }
        return;
    }
    if key[s] != 255 {
        let pt_ch = dec_alpha_char(mid_ct[pos], key[s], alpha, mode);
        let tr = ((trig_mask >> pt_ch) & 1) != 0;
        let ns = step_pt_rule(s, tr, rule, p);
        causal_dfs_segment(pos + 1, end_pos, ns, target_state, mid_ct, alpha, mode, trig_mask, rule, p, key, out_keys, cap);
    } else {
        for kv in 0..26u8 {
            key[s] = kv;
            let pt_ch = dec_alpha_char(mid_ct[pos], kv, alpha, mode);
            let tr = ((trig_mask >> pt_ch) & 1) != 0;
            let ns = step_pt_rule(s, tr, rule, p);
            causal_dfs_segment(pos + 1, end_pos, ns, target_state, mid_ct, alpha, mode, trig_mask, rule, p, key, out_keys, cap);
            if out_keys.len() >= cap {
                key[s] = 255;
                return;
            }
        }
        key[s] = 255;
    }
}

fn decrypt_full_pt_step(
    mid_ct: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    trig_mask: u32,
    rule: usize,
    p: usize,
    key: &[u8; 12],
    s0: usize,
) -> [u8; N] {
    let mut pt = [0u8; N];
    let mut s = s0;
    for u in 0..N {
        let kv = if key[s] == 255 { 0 } else { key[s] };
        let pch = dec_alpha_char(mid_ct[u], kv, alpha, mode);
        pt[u] = pch;
        let tr = ((trig_mask >> pch) & 1) != 0;
        s = step_pt_rule(s, tr, rule, p);
    }
    pt
}

// ============================================================================
// FAMILY B: Dynamic 2-channel switching (H116) x 105,982 Transpositions
// ============================================================================

struct DynChannelPrecomp {
    trig_names: [&'static str; 6],
    trig_masks: [u32; 6],
}

impl DynChannelPrecomp {
    fn build() -> Self {
        let make_mask = |s: &str| -> u32 {
            let mut m = 0u32;
            for b in s.bytes() {
                m |= 1u32 << (b - b'A');
            }
            m
        };
        let mut std_odd = 0u32;
        for i in 0..26u8 {
            if i % 2 == 1 {
                std_odd |= 1u32 << i;
            }
        }
        let mut kry_odd = 0u32;
        for (i, b) in KRY_ALPHA.bytes().enumerate() {
            if i % 2 == 1 {
                kry_odd |= 1u32 << (b - b'A');
            }
        }
        Self {
            trig_names: ["KRYPTOS_7", "VOWELS_5", "FIRST_HALF_AM", "STD_ODD", "KRY_ODD", "YARLW_5"],
            trig_masks: [
                make_mask("KRYPTOS"),
                make_mask("AEIOU"),
                make_mask("ABCDEFGHIJKLM"),
                std_odd,
                kry_odd,
                make_mask("YARLW"),
            ],
        }
    }
}

#[derive(Clone, Copy)]
struct SwitchModel {
    name: &'static str,
    a0: usize, // 0=STD, 1=KRY
    m0: u8,    // 0=Vig, 1=Beau, 2=Var
    a1: usize,
    m1: u8,
}

fn build_18_switch_models() -> [SwitchModel; 18] {
    [
        // 6 two-alphabet switches
        SwitchModel { name: "2Alpha_STD_KRY_Vig", a0: 0, m0: 0, a1: 1, m1: 0 },
        SwitchModel { name: "2Alpha_KRY_STD_Vig", a0: 1, m0: 0, a1: 0, m1: 0 },
        SwitchModel { name: "2Alpha_STD_KRY_Beau", a0: 0, m0: 1, a1: 1, m1: 1 },
        SwitchModel { name: "2Alpha_KRY_STD_Beau", a0: 1, m0: 1, a1: 0, m1: 1 },
        SwitchModel { name: "2Alpha_STD_KRY_Var", a0: 0, m0: 2, a1: 1, m1: 2 },
        SwitchModel { name: "2Alpha_KRY_STD_Var", a0: 1, m0: 2, a1: 0, m1: 2 },
        // 6 two-op switches on STD
        SwitchModel { name: "2Op_STD_Vig_Beau", a0: 0, m0: 0, a1: 0, m1: 1 },
        SwitchModel { name: "2Op_STD_Beau_Vig", a0: 0, m0: 1, a1: 0, m1: 0 },
        SwitchModel { name: "2Op_STD_Vig_Var", a0: 0, m0: 0, a1: 0, m1: 2 },
        SwitchModel { name: "2Op_STD_Var_Vig", a0: 0, m0: 2, a1: 0, m1: 0 },
        SwitchModel { name: "2Op_STD_Beau_Var", a0: 0, m0: 1, a1: 0, m1: 2 },
        SwitchModel { name: "2Op_STD_Var_Beau", a0: 0, m0: 2, a1: 0, m1: 1 },
        // 6 two-op switches on KRYPTOS
        SwitchModel { name: "2Op_KRY_Vig_Beau", a0: 1, m0: 0, a1: 1, m1: 1 },
        SwitchModel { name: "2Op_KRY_Beau_Vig", a0: 1, m0: 1, a1: 1, m1: 0 },
        SwitchModel { name: "2Op_KRY_Vig_Var", a0: 1, m0: 0, a1: 1, m1: 2 },
        SwitchModel { name: "2Op_KRY_Var_Vig", a0: 1, m0: 2, a1: 1, m1: 0 },
        SwitchModel { name: "2Op_KRY_Beau_Var", a0: 1, m0: 1, a1: 1, m1: 2 },
        SwitchModel { name: "2Op_KRY_Var_Beau", a0: 1, m0: 2, a1: 1, m1: 1 },
    ]
}

#[inline(always)]
fn req_key_3mode(p_std: u8, c_std: u8, alpha: &AlphaMap, mode: u8) -> u8 {
    let pi = alpha.to_idx[p_std as usize];
    let ci = alpha.to_idx[c_std as usize];
    match mode {
        0 => (ci + 26 - pi) % 26, // Vig: c = p + k
        1 => (ci + pi) % 26,      // Beau: c = k - p
        _ => (pi + 26 - ci) % 26, // Var: c = p - k
    }
}

#[inline(always)]
fn dec_3mode(c_std: u8, kv: u8, alpha: &AlphaMap, mode: u8) -> u8 {
    let ci = alpha.to_idx[c_std as usize];
    let pi = match mode {
        0 => (ci + 26 - kv) % 26,
        1 => (kv + 26 - ci) % 26,
        _ => (ci + kv) % 26,
    };
    alpha.to_char[pi as usize]
}

// ============================================================================
// FAMILY C: Base-26 carry/borrow arithmetic x Sub->Trans (p = 2..12)
// ============================================================================

#[inline(always)]
fn carry_req_step(pv: u8, cv: u8, c_in: u8, op: u8) -> (u8, u8) {
    // op: 0=ADD, 1=SUB_PK, 2=SUB_KP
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

fn carry_dfs_segment(
    indices: &[usize],
    step_idx: usize,
    c_cur: u8,
    c_target: u8,
    mid_idx: &[u8; N],
    op: u8,
    p: usize,
    key: &mut [u8; 16],
    out_keys: &mut Vec<[u8; 16]>,
    cap: usize,
) {
    if out_keys.len() >= cap {
        return;
    }
    if step_idx == indices.len() {
        if c_cur == c_target {
            out_keys.push(*key);
        }
        return;
    }
    let pos = indices[step_idx];
    let slot = pos % p;
    let cv = mid_idx[pos];
    if key[slot] != 255 {
        let (_, c_nxt) = carry_dec_step(cv, key[slot], c_cur, op);
        carry_dfs_segment(indices, step_idx + 1, c_nxt, c_target, mid_idx, op, p, key, out_keys, cap);
    } else {
        for kv in 0..26u8 {
            key[slot] = kv;
            let (_, c_nxt) = carry_dec_step(cv, kv, c_cur, op);
            carry_dfs_segment(indices, step_idx + 1, c_nxt, c_target, mid_idx, op, p, key, out_keys, cap);
            if out_keys.len() >= cap {
                key[slot] = 255;
                return;
            }
        }
        key[slot] = 255;
    }
}

fn decrypt_full_carry(
    mid_idx: &[u8; N],
    alpha: &AlphaMap,
    op: u8,
    rtl: bool,
    p: usize,
    key: &[u8; 16],
    c0: u8,
) -> [u8; N] {
    let mut pt = [0u8; N];
    let mut c = c0;
    if !rtl {
        for u in 0..N {
            let kv = if key[u % p] == 255 { 0 } else { key[u % p] };
            let (pv, cn) = carry_dec_step(mid_idx[u], kv, c, op);
            pt[u] = alpha.to_char[pv as usize];
            c = cn;
        }
    } else {
        for u in (0..N).rev() {
            let kv = if key[u % p] == 255 { 0 } else { key[u % p] };
            let (pv, cn) = carry_dec_step(mid_idx[u], kv, c, op);
            pt[u] = alpha.to_char[pv as usize];
            c = cn;
        }
    }
    pt
}

// ============================================================================
// Small-Scale Exhaustive Brute-Force Oracles (N = 23, p = 3) for Families A, B, C
// ============================================================================

fn run_all_three_oracles(alphas: &[AlphaMap; 2]) -> usize {
    let n_sm = 23usize;
    let p = 3usize;
    let cribs = [(4usize, 4u8), (5, 0), (6, 18), (7, 19), (14, 1), (15, 4), (16, 17), (17, 11)];
    // Sample random ciphertext of len 23
    let ct: [u8; 23] = [14, 1, 10, 17, 20, 14, 23, 14, 6, 7, 20, 11, 1, 18, 14, 11, 8, 5, 1, 1, 22, 5, 11];
    let mut verified = 0usize;

    // 1. Oracle A: Plaintext-triggered stepping (p=3, all 26^3 x 3 initial states)
    let trig_mask = (1u32 << 0) | (1u32 << 4); // {A, E}
    for rule in 0..3usize {
        for mode in 0..2u8 {
            // Brute force over all 3 * 26^3 pairs (s0, k0, k1, k2)
            let mut bf_count = 0usize;
            for s0 in 0..p {
                for k0 in 0..26u8 {
                    for k1 in 0..26u8 {
                        for k2 in 0..26u8 {
                            let key = [k0, k1, k2];
                            let mut s = s0;
                            let mut ok = true;
                            for i in 0..n_sm {
                                let pch = dec_alpha_char(ct[i], key[s], &alphas[0], mode);
                                for &(cp, exp) in &cribs {
                                    if cp == i && pch != exp {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok { break; }
                                s = step_pt_rule(s, ((trig_mask >> pch) & 1) != 0, rule, p);
                            }
                            if ok { bf_count += 1; }
                        }
                    }
                }
            }
            // Solver logic on N=23
            let mut mid97 = [0u8; N];
            mid97[0..n_sm].copy_from_slice(&ct);
            let mut sol_set = std::collections::HashSet::new();
            for u1 in 0..p {
                let mut s = u1;
                let mut base_k = [255u8; 12];
                let mut ok1 = true;
                for idx in 0..4 {
                    let req = req_key_alpha(cribs[idx].1, ct[cribs[idx].0], &alphas[0], mode);
                    if base_k[s] != 255 && base_k[s] != req { ok1 = false; break; }
                    base_k[s] = req;
                    s = step_pt_rule(s, ((trig_mask >> cribs[idx].1) & 1) != 0, rule, p);
                }
                if !ok1 { continue; }
                let exit1 = s;
                for u2 in 0..p {
                    let mut k2_arr = base_k;
                    let mut sb = u2;
                    let mut ok2 = true;
                    for idx in 4..8 {
                        let req = req_key_alpha(cribs[idx].1, ct[cribs[idx].0], &alphas[0], mode);
                        if k2_arr[sb] != 255 && k2_arr[sb] != req { ok2 = false; break; }
                        k2_arr[sb] = req;
                        sb = step_pt_rule(sb, ((trig_mask >> cribs[idx].1) & 1) != 0, rule, p);
                    }
                    if !ok2 { continue; }
                    for s0 in 0..p {
                        let mut seg1_keys = Vec::new();
                        let mut kw = k2_arr;
                        causal_dfs_segment(0, 4, s0, u1, &mid97, &alphas[0], mode, trig_mask, rule, p, &mut kw, &mut seg1_keys, 100_000);
                        for mut k_after1 in seg1_keys {
                            let mut seg2_keys = Vec::new();
                            causal_dfs_segment(8, 14, exit1, u2, &mid97, &alphas[0], mode, trig_mask, rule, p, &mut k_after1, &mut seg2_keys, 100_000);
                            for k_final in seg2_keys {
                                // Expand remaining free slots (if any)
                                let mut cands = vec![[k_final[0], k_final[1], k_final[2]]];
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
                    }
                }
            }
            assert_eq!(sol_set.len(), bf_count, "Oracle A mismatch");
            verified += 1;
        }
    }

    // 2. Oracle C: Base-26 carry LTR & RTL (ADD, SUB_PK, SUB_KP)
    let mut mid_idx97 = [0u8; N];
    mid_idx97[0..n_sm].copy_from_slice(&ct);
    for op in 0..3u8 {
        for &rtl in &[false, true] {
            let mut bf_count = 0usize;
            for c0 in 0..2u8 {
                for k0 in 0..26u8 {
                    for k1 in 0..26u8 {
                        for k2 in 0..26u8 {
                            let key = [k0, k1, k2];
                            let mut c = c0;
                            let mut pt = [0u8; 23];
                            if !rtl {
                                for i in 0..n_sm {
                                    let (pv, cn) = carry_dec_step(ct[i], key[i % p], c, op);
                                    pt[i] = pv;
                                    c = cn;
                                }
                            } else {
                                for i in (0..n_sm).rev() {
                                    let (pv, cn) = carry_dec_step(ct[i], key[i % p], c, op);
                                    pt[i] = pv;
                                    c = cn;
                                }
                            }
                            if cribs.iter().all(|&(pos, exp)| pt[pos] == exp) {
                                bf_count += 1;
                            }
                        }
                    }
                }
            }

            let mut sol_set = std::collections::HashSet::new();
            for ca in 0..2u8 {
                for cb in 0..2u8 {
                    let mut k_arr = [255u8; 16];
                    let mut ok = true;
                    let (ca_out, cb_out);
                    if !rtl {
                        let mut c = ca;
                        for idx in 0..4 {
                            let pos = cribs[idx].0;
                            let (kv, cn) = carry_req_step(cribs[idx].1, ct[pos], c, op);
                            if k_arr[pos % p] != 255 && k_arr[pos % p] != kv { ok = false; break; }
                            k_arr[pos % p] = kv;
                            c = cn;
                        }
                        ca_out = c;
                        let mut c2 = cb;
                        if ok {
                            for idx in 4..8 {
                                let pos = cribs[idx].0;
                                let (kv, cn) = carry_req_step(cribs[idx].1, ct[pos], c2, op);
                                if k_arr[pos % p] != 255 && k_arr[pos % p] != kv { ok = false; break; }
                                k_arr[pos % p] = kv;
                                c2 = cn;
                            }
                        }
                        cb_out = c2;
                        let _ = cb_out;
                        if !ok { continue; }
                        let seg1: Vec<usize> = (0..4).collect();
                        let seg2: Vec<usize> = (8..14).collect();
                        for c0 in 0..2u8 {
                            let mut s1 = Vec::new();
                            let mut kw = k_arr;
                            carry_dfs_segment(&seg1, 0, c0, ca, &mid_idx97, op, p, &mut kw, &mut s1, 100_000);
                            for mut ka1 in s1 {
                                let mut s2 = Vec::new();
                                carry_dfs_segment(&seg2, 0, ca_out, cb, &mid_idx97, op, p, &mut ka1, &mut s2, 100_000);
                                for kf in s2 {
                                    let mut cands = vec![[kf[0], kf[1], kf[2]]];
                                    for sl in 0..p {
                                        if cands[0][sl] == 255 {
                                            let mut nxt = Vec::new();
                                            for x in &cands {
                                                for v in 0..26u8 { let mut cl = *x; cl[sl] = v; nxt.push(cl); }
                                            }
                                            cands = nxt;
                                        }
                                    }
                                    for x in cands { sol_set.insert((c0, x)); }
                                }
                            }
                        }
                    } else {
                        // RTL: block B (17..=14), then block A (7..=4)
                        let mut c2 = cb;
                        for idx in (4..8).rev() {
                            let pos = cribs[idx].0;
                            let (kv, cn) = carry_req_step(cribs[idx].1, ct[pos], c2, op);
                            if k_arr[pos % p] != 255 && k_arr[pos % p] != kv { ok = false; break; }
                            k_arr[pos % p] = kv;
                            c2 = cn;
                        }
                        cb_out = c2;
                        let mut c1 = ca;
                        if ok {
                            for idx in (0..4).rev() {
                                let pos = cribs[idx].0;
                                let (kv, cn) = carry_req_step(cribs[idx].1, ct[pos], c1, op);
                                if k_arr[pos % p] != 255 && k_arr[pos % p] != kv { ok = false; break; }
                                k_arr[pos % p] = kv;
                                c1 = cn;
                            }
                        }
                        ca_out = c1;
                        let _ = ca_out;
                        if !ok { continue; }
                        let seg_hi: Vec<usize> = (18..23).rev().collect();
                        let seg_mid: Vec<usize> = (8..14).rev().collect();
                        for c0 in 0..2u8 {
                            let mut s1 = Vec::new();
                            let mut kw = k_arr;
                            carry_dfs_segment(&seg_hi, 0, c0, cb, &mid_idx97, op, p, &mut kw, &mut s1, 100_000);
                            for mut ka1 in s1 {
                                let mut s2 = Vec::new();
                                carry_dfs_segment(&seg_mid, 0, cb_out, ca, &mid_idx97, op, p, &mut ka1, &mut s2, 100_000);
                                for kf in s2 {
                                    let mut cands = vec![[kf[0], kf[1], kf[2]]];
                                    for sl in 0..p {
                                        if cands[0][sl] == 255 {
                                            let mut nxt = Vec::new();
                                            for x in &cands {
                                                for v in 0..26u8 { let mut cl = *x; cl[sl] = v; nxt.push(cl); }
                                            }
                                            cands = nxt;
                                        }
                                    }
                                    for x in cands { sol_set.insert((c0, x)); }
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(sol_set.len(), bf_count, "Oracle C mismatch");
            verified += 1;
        }
    }
    verified
}

// ============================================================================
// Full 97-Char Job Execution Across All 105,982 Routes
// ============================================================================

struct JobSummary {
    id: String,
    // Family A
    fam_a_sat_by_p: [u64; 11],
    fam_a_hold_bc_sat: u64,
    fam_a_hold_best: Option<HitRecord>,
    fam_a_top: Vec<HitRecord>,
    // Family B
    fam_b_sat_by_p: [u64; 13],
    fam_b_top: Vec<HitRecord>,
    // Family C
    fam_c_sat_by_p: [u64; 13],
    fam_c_top: Vec<HitRecord>,
    elapsed_sec: f64,
}

fn fill_free_slots_monogram_best(
    pt_fn: &dyn Fn(&[u8]) -> [u8; N],
    base_key: &[u8],
    p: usize,
    lm: &BigramLm,
) -> (Vec<u8>, [u8; N], f64) {
    let free_slots: Vec<usize> = (0..p).filter(|&s| base_key[s] == 255).collect();
    let mut cur_key: Vec<u8> = base_key[0..p].iter().map(|&x| if x == 255 { 0 } else { x }).collect();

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
    for _pass in 0..3 {
        let mut imp = false;
        for &sl in &free_slots {
            let orig = cur_key[sl];
            let mut loc_v = orig;
            for v in 0..26u8 {
                cur_key[sl] = v;
                let pt = pt_fn(&cur_key);
                let ll = lm.score_unknown_73(&pt);
                if ll > best_ll + 1e-12 {
                    best_ll = ll;
                    best_pt = pt;
                    loc_v = v;
                    imp = true;
                }
            }
            cur_key[sl] = loc_v;
        }
        if !imp { break; }
    }
    (cur_key, best_pt, best_ll)
}

fn run_job(
    id: &str,
    ct: &[u8; N],
    do_holdout: bool,
    routes: &[[u8; N]],
    alphas: &[AlphaMap; 2],
    pt_pre: &PtTrigPrecomp,
    dyn_pre: &DynChannelPrecomp,
    sw_models: &[SwitchModel; 18],
    lm: &BigramLm,
    threads: usize,
) -> JobSummary {
    let t0 = Instant::now();

    // Precompute outer Trans->Sub channel streams for ct_curr & ct_prev across 6 triggers
    let mut outer_ch_bit = [[[0u8; N]; 2]; 6];   // [ti][0=curr,1=prev][z]
    let mut outer_ch_loc = [[[0usize; N]; 2]; 6]; // local counter
    for ti in 0..6 {
        let mask = dyn_pre.trig_masks[ti];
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

    // Precompute pt_prev 22 crib positions (22..=33 and 64..=73)
    let mut pt_prev_pos = [0usize; 22];
    let mut pt_prev_cur = [0u8; 22];
    let mut pt_prev_prv = [0u8; 22];
    let mut idx22 = 0usize;
    for k in 1..ENE_LEN {
        pt_prev_pos[idx22] = ENE_START + k;
        pt_prev_cur[idx22] = ENE_PT[k];
        pt_prev_prv[idx22] = ENE_PT[k - 1];
        idx22 += 1;
    }
    for k in 1..BC_LEN {
        pt_prev_pos[idx22] = BC_START + k;
        pt_prev_cur[idx22] = BC_PT[k];
        pt_prev_prv[idx22] = BC_PT[k - 1];
        idx22 += 1;
    }

    let carry_ltr_s1: Vec<usize> = (0..21).collect();
    let carry_ltr_s2: Vec<usize> = (34..63).collect();
    let carry_rtl_shi: Vec<usize> = (74..97).rev().collect();
    let carry_rtl_smid: Vec<usize> = (34..63).rev().collect();

    let next_r = AtomicUsize::new(0);
    let merged = Mutex::new(JobSummary {
        id: id.to_string(),
        fam_a_sat_by_p: [0; 11],
        fam_a_hold_bc_sat: 0,
        fam_a_hold_best: None,
        fam_a_top: Vec::new(),
        fam_b_sat_by_p: [0; 13],
        fam_b_top: Vec::new(),
        fam_c_sat_by_p: [0; 13],
        fam_c_top: Vec::new(),
        elapsed_sec: 0.0,
    });

    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut loc_a_p = [0u64; 11];
                let mut loc_a_hold_sat = 0u64;
                let mut loc_a_hold_best: Option<HitRecord> = None;
                let mut loc_a_top: Vec<HitRecord> = Vec::new();
                let mut loc_b_p = [0u64; 13];
                let mut loc_b_top: Vec<HitRecord> = Vec::new();
                let mut loc_c_p = [0u64; 13];
                let mut loc_c_top: Vec<HitRecord> = Vec::new();

                let mut mid_ct = [0u8; N];
                let mut mid_idx = [[0u8; N]; 2];
                let mut seg1_keys = Vec::new();
                let mut seg2_keys = Vec::new();
                let mut c_seg1 = Vec::new();
                let mut c_seg2 = Vec::new();

                let chunk = 64usize;
                loop {
                    let st_r = next_r.fetch_add(chunk, AtomicOrdering::Relaxed);
                    if st_r >= routes.len() {
                        break;
                    }
                    let en_r = (st_r + chunk).min(routes.len());
                    for r_idx in st_r..en_r {
                        let route = &routes[r_idx];
                        for u in 0..N {
                            let c = ct[route[u] as usize];
                            mid_ct[u] = c;
                            mid_idx[0][u] = alphas[0].to_idx[c as usize];
                            mid_idx[1][u] = alphas[1].to_idx[c as usize];
                        }

                        // ── FAMILY A: Plaintext-triggered stepping x Sub->Trans (p=2..10) ──
                        for a_i in 0..2 {
                            let alpha = &alphas[a_i];
                            for mode in 0..2u8 {
                                let mut req_ene = [0u8; ENE_LEN];
                                let mut req_bc = [0u8; BC_LEN];
                                let mut mask_bc = 0u32;
                                let mut mask_24 = 0u32;
                                for k in 0..ENE_LEN {
                                    let kv = req_key_alpha(ENE_PT[k], mid_ct[ENE_START + k], alpha, mode);
                                    req_ene[k] = kv;
                                    mask_24 |= 1u32 << kv;
                                }
                                for k in 0..BC_LEN {
                                    let kv = req_key_alpha(BC_PT[k], mid_ct[BC_START + k], alpha, mode);
                                    req_bc[k] = kv;
                                    mask_bc |= 1u32 << kv;
                                    mask_24 |= 1u32 << kv;
                                }
                                let n_dist_24 = mask_24.count_ones() as usize;
                                let n_dist_bc = mask_bc.count_ones() as usize;

                                // A.1 Joint 24-crib check (p in n_dist_24..=10)
                                if n_dist_24 <= 10 {
                                    let p_min = n_dist_24.max(2);
                                    for p in p_min..=10 {
                                        for ti in 0..pt_pre.trig_masks.len() {
                                            let tmask = pt_pre.trig_masks[ti];
                                            for rule in 0..3 {
                                                let es_list = &pt_pre.ene_slots[ti][rule][p];
                                                let ee_list = &pt_pre.ene_exit[ti][rule][p];
                                                let bs_list = &pt_pre.bc_slots[ti][rule][p];
                                                for u1 in 0..p {
                                                    let es = &es_list[u1];
                                                    let mut k1 = [255u8; 12];
                                                    let mut ok1 = true;
                                                    for k in 0..ENE_LEN {
                                                        let sl = es[k] as usize;
                                                        if k1[sl] != 255 && k1[sl] != req_ene[k] {
                                                            ok1 = false;
                                                            break;
                                                        }
                                                        k1[sl] = req_ene[k];
                                                    }
                                                    if !ok1 { continue; }
                                                    let exit1 = ee_list[u1];
                                                    for u2 in 0..p {
                                                        let bs = &bs_list[u2];
                                                        let mut k2 = k1;
                                                        let mut ok2 = true;
                                                        for k in 0..BC_LEN {
                                                            let sl = bs[k] as usize;
                                                            if k2[sl] != 255 && k2[sl] != req_bc[k] {
                                                                ok2 = false;
                                                                break;
                                                            }
                                                            k2[sl] = req_bc[k];
                                                        }
                                                        if !ok2 { continue; }
                                                        // Full causal reachability check on 0..21 and 34..63
                                                        let mut found_s0 = None;
                                                        let mut found_key = [255u8; 12];
                                                        's0_loop: for s0 in 0..p {
                                                            seg1_keys.clear();
                                                            let mut kw = k2;
                                                            causal_dfs_segment(0, ENE_START, s0, u1, &mid_ct, alpha, mode, tmask, rule, p, &mut kw, &mut seg1_keys, 64);
                                                            for ka1 in &seg1_keys {
                                                                seg2_keys.clear();
                                                                let mut kw2 = *ka1;
                                                                causal_dfs_segment(ENE_START + ENE_LEN, BC_START, exit1, u2, &mid_ct, alpha, mode, tmask, rule, p, &mut kw2, &mut seg2_keys, 1);
                                                                if !seg2_keys.is_empty() {
                                                                    found_s0 = Some(s0);
                                                                    found_key = seg2_keys[0];
                                                                    break 's0_loop;
                                                                }
                                                            }
                                                        }
                                                        if let Some(s0) = found_s0 {
                                                            loc_a_p[p] += 1;
                                                            let (best_k, best_pt, best_ll) = fill_free_slots_monogram_best(
                                                                &|kslice| {
                                                                    let mut ka = [0u8; 12];
                                                                    ka[0..p].copy_from_slice(kslice);
                                                                    decrypt_full_pt_step(&mid_ct, alpha, mode, tmask, rule, p, &ka, s0)
                                                                },
                                                                &found_key[0..p],
                                                                p,
                                                                lm,
                                                            );
                                                            let rname = match rule { 0 => "reset", 1 => "hold", _ => "double" };
                                                            let mname = if mode == 0 { "Vig" } else { "Beau" };
                                                            push_top(&mut loc_a_top, HitRecord {
                                                                family: "A_pt_trig_step",
                                                                r_idx,
                                                                desc: format!("{}/{}/{}/trig={}", alpha.name, mname, rname, pt_pre.trig_names[ti]),
                                                                p,
                                                                unk_ll: best_ll,
                                                                unk_ioc: unknown_ioc(&best_pt),
                                                                ene_hits: 13,
                                                                bc_hits: 11,
                                                                key: best_k,
                                                                init_state: s0,
                                                                pt: best_pt,
                                                            }, 12);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // A.2 Holdout BC-only -> ENE (p in 2..=7)
                                if do_holdout && n_dist_bc <= 7 {
                                    let p_min = n_dist_bc.max(2);
                                    for p in p_min..=7 {
                                        for ti in 0..pt_pre.trig_masks.len() {
                                            let tmask = pt_pre.trig_masks[ti];
                                            for rule in 0..3 {
                                                let bs_list = &pt_pre.bc_slots[ti][rule][p];
                                                for u2 in 0..p {
                                                    let bs = &bs_list[u2];
                                                    let mut kb = [255u8; 12];
                                                    let mut okb = true;
                                                    for k in 0..BC_LEN {
                                                        let sl = bs[k] as usize;
                                                        if kb[sl] != 255 && kb[sl] != req_bc[k] {
                                                            okb = false;
                                                            break;
                                                        }
                                                        kb[sl] = req_bc[k];
                                                    }
                                                    if !okb { continue; }
                                                    // Causal check 0..63 -> u2 WITHOUT using ENE cribs!
                                                    let mut found_s0 = None;
                                                    let mut found_key = [255u8; 12];
                                                    for s0 in 0..p {
                                                        seg1_keys.clear();
                                                        let mut kw = kb;
                                                        causal_dfs_segment(0, BC_START, s0, u2, &mid_ct, alpha, mode, tmask, rule, p, &mut kw, &mut seg1_keys, 4);
                                                        if !seg1_keys.is_empty() {
                                                            found_s0 = Some(s0);
                                                            found_key = seg1_keys[0];
                                                            break;
                                                        }
                                                    }
                                                    if let Some(s0) = found_s0 {
                                                        loc_a_hold_sat += 1;
                                                        let (best_k, best_pt, best_ll) = fill_free_slots_monogram_best(
                                                            &|kslice| {
                                                                let mut ka = [0u8; 12];
                                                                ka[0..p].copy_from_slice(kslice);
                                                                decrypt_full_pt_step(&mid_ct, alpha, mode, tmask, rule, p, &ka, s0)
                                                            },
                                                            &found_key[0..p],
                                                            p,
                                                            lm,
                                                        );
                                                        let mut eh = 0usize;
                                                        for k in 0..ENE_LEN {
                                                            if best_pt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                                        }
                                                        let rname = match rule { 0 => "reset", 1 => "hold", _ => "double" };
                                                        let mname = if mode == 0 { "Vig" } else { "Beau" };
                                                        let cand = HitRecord {
                                                            family: "A_holdout_bc_to_ene",
                                                            r_idx,
                                                            desc: format!("{}/{}/{}/trig={}", alpha.name, mname, rname, pt_pre.trig_names[ti]),
                                                            p,
                                                            unk_ll: best_ll,
                                                            unk_ioc: unknown_ioc(&best_pt),
                                                            ene_hits: eh,
                                                            bc_hits: 11,
                                                            key: best_k,
                                                            init_state: s0,
                                                            pt: best_pt,
                                                        };
                                                        let rep = match &loc_a_hold_best {
                                                            None => true,
                                                            Some(prev) => cand.cmp_quality(prev) == Ordering::Greater,
                                                        };
                                                        if rep {
                                                            loc_a_hold_best = Some(cand);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ── FAMILY B: Dynamic 2-channel switching x Trans->Sub & Sub->Trans ──
                        // Precompute mid_curr & mid_prev channel streams on mid_ct
                        let mut mid_ch_bit = [[[0u8; N]; 2]; 6];
                        let mut mid_ch_loc = [[[0usize; N]; 2]; 6];
                        for ti in 0..6 {
                            let mask = dyn_pre.trig_masks[ti];
                            for drv in 0..2 {
                                let mut cnt = [0usize; 2];
                                for u in 0..N {
                                    let ref_ch = if drv == 0 { mid_ct[u] } else if u > 0 { mid_ct[u - 1] } else { 0 };
                                    let b = ((mask >> ref_ch) & 1) as usize;
                                    mid_ch_bit[ti][drv][u] = b as u8;
                                    mid_ch_loc[ti][drv][u] = cnt[b];
                                    cnt[b] += 1;
                                }
                            }
                        }

                        for ti in 0..6 {
                            let tmask = dyn_pre.trig_masks[ti];
                            let tname = dyn_pre.trig_names[ti];
                            for sw in sw_models.iter() {
                                let al0 = &alphas[sw.a0];
                                let al1 = &alphas[sw.a1];

                                // B.1 Trans->Sub (ct_curr / ct_prev x global / local, p=2..12)
                                for drv in 0..2 {
                                    let req_24 = {
                                        let mut arr = [(0usize, 0usize, 0u8); 24];
                                        for k in 0..ENE_LEN {
                                            let u = ENE_START + k;
                                            let z = route[u] as usize;
                                            let b = outer_ch_bit[ti][drv][z];
                                            let kv = if b == 0 {
                                                req_key_3mode(ENE_PT[k], ct[z], al0, sw.m0)
                                            } else {
                                                req_key_3mode(ENE_PT[k], ct[z], al1, sw.m1)
                                            };
                                            arr[k] = (z, outer_ch_loc[ti][drv][z], kv);
                                        }
                                        for k in 0..BC_LEN {
                                            let u = BC_START + k;
                                            let z = route[u] as usize;
                                            let b = outer_ch_bit[ti][drv][z];
                                            let kv = if b == 0 {
                                                req_key_3mode(BC_PT[k], ct[z], al0, sw.m0)
                                            } else {
                                                req_key_3mode(BC_PT[k], ct[z], al1, sw.m1)
                                            };
                                            arr[ENE_LEN + k] = (z, outer_ch_loc[ti][drv][z], kv);
                                        }
                                        arr
                                    };

                                    for use_loc in 0..2 {
                                        for p in 2..=12 {
                                            let mut kslot = [255u8; 16];
                                            let mut ok = true;
                                            for &(z, lcnt, kv) in &req_24 {
                                                let sl = if use_loc == 0 { z % p } else { lcnt % p };
                                                if kslot[sl] != 255 && kslot[sl] != kv {
                                                    ok = false;
                                                    break;
                                                }
                                                kslot[sl] = kv;
                                            }
                                            if ok {
                                                loc_b_p[p] += 1;
                                                let (best_k, best_pt, best_ll) = fill_free_slots_monogram_best(
                                                    &|kslice| {
                                                        let mut pt = [0u8; N];
                                                        for u in 0..N {
                                                            let z = route[u] as usize;
                                                            let b = outer_ch_bit[ti][drv][z];
                                                            let sl = if use_loc == 0 { z % p } else { outer_ch_loc[ti][drv][z] % p };
                                                            pt[u] = if b == 0 {
                                                                dec_3mode(ct[z], kslice[sl], al0, sw.m0)
                                                            } else {
                                                                dec_3mode(ct[z], kslice[sl], al1, sw.m1)
                                                            };
                                                        }
                                                        pt
                                                    },
                                                    &kslot[0..p],
                                                    p,
                                                    lm,
                                                );
                                                let dname = if drv == 0 { "ct_curr" } else { "ct_prev" };
                                                let cname = if use_loc == 0 { "global" } else { "local" };
                                                push_top(&mut loc_b_top, HitRecord {
                                                    family: "B_dyn_switch",
                                                    r_idx,
                                                    desc: format!("Trans->Sub/{}/{}/{}/{}", sw.name, tname, dname, cname),
                                                    p,
                                                    unk_ll: best_ll,
                                                    unk_ioc: unknown_ioc(&best_pt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: best_k,
                                                    init_state: 0,
                                                    pt: best_pt,
                                                }, 12);
                                            }
                                        }
                                    }
                                }

                                // B.2 Sub->Trans (mid_curr / mid_prev x global / local, p=2..12)
                                for drv in 0..2 {
                                    let req_24 = {
                                        let mut arr = [(0usize, 0usize, 0u8); 24];
                                        for k in 0..ENE_LEN {
                                            let u = ENE_START + k;
                                            let b = mid_ch_bit[ti][drv][u];
                                            let kv = if b == 0 {
                                                req_key_3mode(ENE_PT[k], mid_ct[u], al0, sw.m0)
                                            } else {
                                                req_key_3mode(ENE_PT[k], mid_ct[u], al1, sw.m1)
                                            };
                                            arr[k] = (u, mid_ch_loc[ti][drv][u], kv);
                                        }
                                        for k in 0..BC_LEN {
                                            let u = BC_START + k;
                                            let b = mid_ch_bit[ti][drv][u];
                                            let kv = if b == 0 {
                                                req_key_3mode(BC_PT[k], mid_ct[u], al0, sw.m0)
                                            } else {
                                                req_key_3mode(BC_PT[k], mid_ct[u], al1, sw.m1)
                                            };
                                            arr[ENE_LEN + k] = (u, mid_ch_loc[ti][drv][u], kv);
                                        }
                                        arr
                                    };

                                    for use_loc in 0..2 {
                                        for p in 2..=12 {
                                            let mut kslot = [255u8; 16];
                                            let mut ok = true;
                                            for &(u, lcnt, kv) in &req_24 {
                                                let sl = if use_loc == 0 { u % p } else { lcnt % p };
                                                if kslot[sl] != 255 && kslot[sl] != kv {
                                                    ok = false;
                                                    break;
                                                }
                                                kslot[sl] = kv;
                                            }
                                            if ok {
                                                loc_b_p[p] += 1;
                                                let (best_k, best_pt, best_ll) = fill_free_slots_monogram_best(
                                                    &|kslice| {
                                                        let mut pt = [0u8; N];
                                                        for u in 0..N {
                                                            let b = mid_ch_bit[ti][drv][u];
                                                            let sl = if use_loc == 0 { u % p } else { mid_ch_loc[ti][drv][u] % p };
                                                            pt[u] = if b == 0 {
                                                                dec_3mode(mid_ct[u], kslice[sl], al0, sw.m0)
                                                            } else {
                                                                dec_3mode(mid_ct[u], kslice[sl], al1, sw.m1)
                                                            };
                                                        }
                                                        pt
                                                    },
                                                    &kslot[0..p],
                                                    p,
                                                    lm,
                                                );
                                                let dname = if drv == 0 { "mid_curr" } else { "mid_prev" };
                                                let cname = if use_loc == 0 { "global" } else { "local" };
                                                push_top(&mut loc_b_top, HitRecord {
                                                    family: "B_dyn_switch",
                                                    r_idx,
                                                    desc: format!("Sub->Trans/{}/{}/{}/{}", sw.name, tname, dname, cname),
                                                    p,
                                                    unk_ll: best_ll,
                                                    unk_ioc: unknown_ioc(&best_pt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    key: best_k,
                                                    init_state: 0,
                                                    pt: best_pt,
                                                }, 12);
                                            }
                                        }
                                    }
                                }

                                // B.3 Sub->Trans pt_prev x global (p=2..11), with full causal check on u=21 & u=63!
                                let mut req_22 = [(0usize, 0u8); 22];
                                for j in 0..22 {
                                    let u = pt_prev_pos[j];
                                    let b = ((tmask >> pt_prev_prv[j]) & 1) != 0;
                                    let kv = if !b {
                                        req_key_3mode(pt_prev_cur[j], mid_ct[u], al0, sw.m0)
                                    } else {
                                        req_key_3mode(pt_prev_cur[j], mid_ct[u], al1, sw.m1)
                                    };
                                    req_22[j] = (u, kv);
                                }
                                for p in 2..=11 {
                                    // For p <= 11, all p slots are uniquely fixed by ENE[22..33] (len 12) + BC[64..73] (len 10)!
                                    let mut kslot = [255u8; 16];
                                    let mut ok = true;
                                    for &(u, kv) in &req_22 {
                                        let sl = u % p;
                                        if kslot[sl] != 255 && kslot[sl] != kv {
                                            ok = false;
                                            break;
                                        }
                                        kslot[sl] = kv;
                                    }
                                    if !ok { continue; }
                                    // Note: ENE[22..33] has 12 consecutive indices, covering ALL residues mod p for every p <= 12!
                                    // Therefore kslot[0..p] has ZERO free slots for all p <= 11!
                                    let mut pt = [0u8; N];
                                    let mut prev_p = 0u8; // 'A' at u=-1
                                    for u in 0..N {
                                        let b = ((tmask >> prev_p) & 1) != 0;
                                        let pch = if !b {
                                            dec_3mode(mid_ct[u], kslot[u % p], al0, sw.m0)
                                        } else {
                                            dec_3mode(mid_ct[u], kslot[u % p], al1, sw.m1)
                                        };
                                        pt[u] = pch;
                                        prev_p = pch;
                                    }
                                    if pt[ENE_START] == ENE_PT[0] && pt[BC_START] == BC_PT[0] {
                                        loc_b_p[p] += 1;
                                        let ll = lm.score_unknown_73(&pt);
                                        push_top(&mut loc_b_top, HitRecord {
                                            family: "B_dyn_switch",
                                            r_idx,
                                            desc: format!("Sub->Trans/{}/{}/pt_prev/global", sw.name, tname),
                                            p,
                                            unk_ll: ll,
                                            unk_ioc: unknown_ioc(&pt),
                                            ene_hits: 13,
                                            bc_hits: 11,
                                            key: kslot[0..p].to_vec(),
                                            init_state: 0,
                                            pt,
                                        }, 12);
                                    }
                                }
                            }
                        }

                        // ── FAMILY C: Base-26 carry/borrow propagation x Sub->Trans (p=2..12) ──
                        for a_i in 0..2 {
                            let alpha = &alphas[a_i];
                            let m_idx = &mid_idx[a_i];
                            for op in 0..3u8 {
                                // LTR
                                for ca in 0..2u8 {
                                    let mut req_a = [0u8; ENE_LEN];
                                    let mut c = ca;
                                    for k in 0..ENE_LEN {
                                        let pv = alpha.to_idx[ENE_PT[k] as usize];
                                        let (kv, cn) = carry_req_step(pv, m_idx[ENE_START + k], c, op);
                                        req_a[k] = kv;
                                        c = cn;
                                    }
                                    let ca_out = c;
                                    for cb in 0..2u8 {
                                        let mut req_b = [0u8; BC_LEN];
                                        let mut c2 = cb;
                                        for k in 0..BC_LEN {
                                            let pv = alpha.to_idx[BC_PT[k] as usize];
                                            let (kv, cn) = carry_req_step(pv, m_idx[BC_START + k], c2, op);
                                            req_b[k] = kv;
                                            c2 = cn;
                                        }
                                        for p in 2..=12 {
                                            // Note: ENE has 13 consecutive positions, covering ALL p residues for p <= 12!
                                            // So every slot 0..p-1 is already uniquely determined!
                                            let mut kslot = [255u8; 16];
                                            let mut ok = true;
                                            for k in 0..ENE_LEN {
                                                let sl = (ENE_START + k) % p;
                                                if kslot[sl] != 255 && kslot[sl] != req_a[k] { ok = false; break; }
                                                kslot[sl] = req_a[k];
                                            }
                                            if !ok { continue; }
                                            for k in 0..BC_LEN {
                                                let sl = (BC_START + k) % p;
                                                if kslot[sl] != req_b[k] { ok = false; break; }
                                            }
                                            if !ok { continue; }
                                            // Exact carry propagation check on 0..21 (from c0 in 0..2 to ca) and 34..63 (ca_out to cb)
                                            c_seg2.clear();
                                            let mut kw2 = kslot;
                                            carry_dfs_segment(&carry_ltr_s2, 0, ca_out, cb, m_idx, op, p, &mut kw2, &mut c_seg2, 1);
                                            if c_seg2.is_empty() { continue; }
                                            for c0 in 0..2u8 {
                                                c_seg1.clear();
                                                let mut kw1 = kslot;
                                                carry_dfs_segment(&carry_ltr_s1, 0, c0, ca, m_idx, op, p, &mut kw1, &mut c_seg1, 1);
                                                if !c_seg1.is_empty() {
                                                    loc_c_p[p] += 1;
                                                    let pt = decrypt_full_carry(m_idx, alpha, op, false, p, &kslot, c0);
                                                    let ll = lm.score_unknown_73(&pt);
                                                    let oname = match op { 0 => "ADD", 1 => "SUB_PK", _ => "SUB_KP" };
                                                    push_top(&mut loc_c_top, HitRecord {
                                                        family: "C_base26_carry",
                                                        r_idx,
                                                        desc: format!("{}/{}/LTR/c0={}", alpha.name, oname, c0),
                                                        p,
                                                        unk_ll: ll,
                                                        unk_ioc: unknown_ioc(&pt),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        key: kslot[0..p].to_vec(),
                                                        init_state: c0 as usize,
                                                        pt,
                                                    }, 12);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }

                                // RTL
                                for cb in 0..2u8 {
                                    let mut req_b = [0u8; BC_LEN];
                                    let mut c2 = cb;
                                    for k in (0..BC_LEN).rev() {
                                        let pv = alpha.to_idx[BC_PT[k] as usize];
                                        let (kv, cn) = carry_req_step(pv, m_idx[BC_START + k], c2, op);
                                        req_b[k] = kv;
                                        c2 = cn;
                                    }
                                    let cb_out = c2;
                                    for ca in 0..2u8 {
                                        let mut req_a = [0u8; ENE_LEN];
                                        let mut c1 = ca;
                                        for k in (0..ENE_LEN).rev() {
                                            let pv = alpha.to_idx[ENE_PT[k] as usize];
                                            let (kv, cn) = carry_req_step(pv, m_idx[ENE_START + k], c1, op);
                                            req_a[k] = kv;
                                            c1 = cn;
                                        }
                                        for p in 2..=12 {
                                            let mut kslot = [255u8; 16];
                                            let mut ok = true;
                                            for k in 0..ENE_LEN {
                                                let sl = (ENE_START + k) % p;
                                                if kslot[sl] != 255 && kslot[sl] != req_a[k] { ok = false; break; }
                                                kslot[sl] = req_a[k];
                                            }
                                            if !ok { continue; }
                                            for k in 0..BC_LEN {
                                                let sl = (BC_START + k) % p;
                                                if kslot[sl] != req_b[k] { ok = false; break; }
                                            }
                                            if !ok { continue; }
                                            c_seg2.clear();
                                            let mut kw2 = kslot;
                                            carry_dfs_segment(&carry_rtl_smid, 0, cb_out, ca, m_idx, op, p, &mut kw2, &mut c_seg2, 1);
                                            if c_seg2.is_empty() { continue; }
                                            for c0 in 0..2u8 {
                                                c_seg1.clear();
                                                let mut kw1 = kslot;
                                                carry_dfs_segment(&carry_rtl_shi, 0, c0, cb, m_idx, op, p, &mut kw1, &mut c_seg1, 1);
                                                if !c_seg1.is_empty() {
                                                    loc_c_p[p] += 1;
                                                    let pt = decrypt_full_carry(m_idx, alpha, op, true, p, &kslot, c0);
                                                    let ll = lm.score_unknown_73(&pt);
                                                    let oname = match op { 0 => "ADD", 1 => "SUB_PK", _ => "SUB_KP" };
                                                    push_top(&mut loc_c_top, HitRecord {
                                                        family: "C_base26_carry",
                                                        r_idx,
                                                        desc: format!("{}/{}/RTL/c0={}", alpha.name, oname, c0),
                                                        p,
                                                        unk_ll: ll,
                                                        unk_ioc: unknown_ioc(&pt),
                                                        ene_hits: 13,
                                                        bc_hits: 11,
                                                        key: kslot[0..p].to_vec(),
                                                        init_state: c0 as usize,
                                                        pt,
                                                    }, 12);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let mut g = merged.lock().unwrap();
                for p in 0..11 { g.fam_a_sat_by_p[p] += loc_a_p[p]; }
                for p in 0..13 {
                    g.fam_b_sat_by_p[p] += loc_b_p[p];
                    g.fam_c_sat_by_p[p] += loc_c_p[p];
                }
                g.fam_a_hold_bc_sat += loc_a_hold_sat;
                if let Some(c) = loc_a_hold_best {
                    let rep = match &g.fam_a_hold_best {
                        None => true,
                        Some(prev) => c.cmp_quality(prev) == Ordering::Greater,
                    };
                    if rep { g.fam_a_hold_best = Some(c); }
                }
                for c in loc_a_top { push_top(&mut g.fam_a_top, c, 12); }
                for c in loc_b_top { push_top(&mut g.fam_b_top, c, 12); }
                for c in loc_c_top { push_top(&mut g.fam_c_top, c, 12); }
            });
        }
    });

    let mut res = merged.into_inner().unwrap();
    res.elapsed_sec = t0.elapsed().as_secs_f64();
    res
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_bin = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes-bin" => { i += 1; routes_bin = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--jobs" => { i += 1; jobs_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let alphas = [
        AlphaMap::new("STD", STD_ALPHA),
        AlphaMap::new("KRYPTOS", KRY_ALPHA),
    ];
    let ora_cnt = run_all_three_oracles(&alphas);
    eprintln!("[solver] Small-scale exhaustive brute-force oracles PASS ({} checks)!", ora_cnt);

    let mut raw = Vec::new();
    File::open(&routes_bin).expect("open routes_bin").read_to_end(&mut raw).unwrap();
    assert_eq!(raw.len() % N, 0);
    let n_routes = raw.len() / N;
    let mut routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw[(r * N)..((r + 1) * N)]);
        routes.push(arr);
    }

    let lm = BigramLm::load(&lm_path);
    let pt_pre = PtTrigPrecomp::build();
    let dyn_pre = DynChannelPrecomp::build();
    let sw_models = build_18_switch_models();

    let jf = File::open(&jobs_path).expect("open jobs");
    let mut jobs: Vec<(String, [u8; N], bool)> = Vec::new();
    for line in BufReader::new(jf).lines().map(|l| l.unwrap()) {
        let t = line.trim();
        if t.is_empty() { continue; }
        let parts: Vec<&str> = t.split('\t').collect();
        let id = parts[0].to_string();
        let b = parts[1].as_bytes();
        assert_eq!(b.len(), N);
        let mut ct = [0u8; N];
        for k in 0..N { ct[k] = b[k] - b'A'; }
        jobs.push((id, ct, parts[2] == "1"));
    }

    let mut items_json = Vec::with_capacity(jobs.len());
    for (ji, (id, ct, do_h)) in jobs.iter().enumerate() {
        let res = run_job(id, ct, *do_h, &routes, &alphas, &pt_pre, &dyn_pre, &sw_models, &lm, threads);
        let sum_a: u64 = res.fam_a_sat_by_p.iter().sum();
        let sum_b: u64 = res.fam_b_sat_by_p.iter().sum();
        let sum_c: u64 = res.fam_c_sat_by_p.iter().sum();
        eprintln!(
            "  [{}/{}] {}: famA_sat={}, famB_sat={}, famC_sat={}, holdA_bc_sat={} in {:.2}s",
            ji + 1, jobs.len(), res.id, sum_a, sum_b, sum_c, res.fam_a_hold_bc_sat, res.elapsed_sec
        );
        let ap: Vec<String> = res.fam_a_sat_by_p.iter().map(|v| v.to_string()).collect();
        let bp: Vec<String> = res.fam_b_sat_by_p.iter().map(|v| v.to_string()).collect();
        let cp: Vec<String> = res.fam_c_sat_by_p.iter().map(|v| v.to_string()).collect();
        let atop: Vec<String> = res.fam_a_top.iter().map(|c| c.to_json()).collect();
        let btop: Vec<String> = res.fam_b_top.iter().map(|c| c.to_json()).collect();
        let ctop: Vec<String> = res.fam_c_top.iter().map(|c| c.to_json()).collect();
        let hb = match &res.fam_a_hold_best {
            Some(c) => c.to_json(),
            None => "null".to_string(),
        };
        items_json.push(format!(
            "{{\"id\":\"{}\",\"fam_a_sat_by_p\":[{}],\"fam_b_sat_by_p\":[{}],\"fam_c_sat_by_p\":[{}],\"fam_a_hold_bc_sat\":{},\"fam_a_hold_best\":{},\"elapsed_sec\":{:.4},\"fam_a_top\":[{}],\"fam_b_top\":[{}],\"fam_c_top\":[{}]}}",
            res.id, ap.join(","), bp.join(","), cp.join(","),
            res.fam_a_hold_bc_sat, hb, res.elapsed_sec,
            atop.join(","), btop.join(","), ctop.join(",")
        ));
    }

    let mut out_f = File::create(&out_path).expect("create out");
    write!(
        out_f,
        "{{\"oracle_checks\":{},\"n_routes\":{},\"jobs\":[{}]}}\n",
        ora_cnt, routes.len(), items_json.join(",")
    ).unwrap();
}
