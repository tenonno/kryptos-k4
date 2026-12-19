// H285 Exact 98-Character (1-Dropped-Letter / K2-Style Error & 7x14 Rectangle) Solver Engine.
// Strictly capped to <= 4 worker threads per AGENTS.md.
//
// Subcommands:
//   1. eval-part-a : N=98 K3-lineage exact-rectangle (7x14, 14x7, 2x49, 49x2) multi-stage rotations
//                    & rectangular routes x all 294 (drop d in 0..98, shift in 0..3) hypotheses
//                    across S_26 bijection, Homo/Hetero Periodic p=1..14, All 64 Autokey L=1..12,
//                    and 29 Primary Sculpture/Tableau/K0 Running-Key 98-char windows x 832 laws.
//   2. eval-part-b : N=98 Single Columnar (w=2..11 all w!) x Right-Tableau Heterogeneous STD x KRYPTOS
//                    Periodic p=2..10 (u128 98-drop bit-parallel) & All 32 Heterogeneous Non-Linear
//                    PT/CT-Autokey laws L=1..10 x all 294 1-drop hypotheses.
//   3. eval-part-c : N=98 Double Columnar (8 width pairs incl. exact 14x7 rectangle 7x7:
//                    (6,6),(6,7),(7,6),(6,8),(8,6),(7,7),(7,8),(8,7)) x all 6 layer/order patterns
//                    x all 4 directions x 8 Homo/Hetero modes x Periodic p=2..9 x all 294 1-drop
//                    hypotheses via exact `Slot98` u128 98-drop bit-parallel branch-and-bound!
//
// Startup self-test verifies `Slot98` u128 bit-parallel double/single columnar and 1-drop Autokey
// against naive per-drop brute-force enumeration on N=14 -> 13 (100% exact match asserted).

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N97: usize = 97;
const N98: usize = 98;
const ALL98_MASK: u128 = (1u128 << 98) - 1;

const STD_STR: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_STR: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19]; // EASTNORTHEAST
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];          // BERLINCLOCK

// 3 official crib-alignment shifts in 98-char plaintext P98:
//   shift 0: (21, 63) -> (0, 0)
//   shift 1: (21, 64) -> (0, +1)
//   shift 2: (22, 64) -> (+1, +1)
const SHIFT_STARTS: [(usize, usize); 3] = [(21, 63), (21, 64), (22, 64)];

const PATTERN_NAMES: [&str; 6] = [
    "S_tau_sigma",
    "tau_S_sigma",
    "tau_sigma_S",
    "S_sigma_tau",
    "sigma_S_tau",
    "sigma_tau_S",
];

#[derive(Clone)]
struct Target97 {
    name: String,
    ct97: [u8; N97],
}

#[derive(Clone)]
struct LmTables {
    log_pi: [f64; 26],
    log_tr: [[f64; 26]; 26],
}

impl LmTables {
    // Score 98-char candidate strictly OUTSIDE the union of held-out BERLINCLOCK spans [63..75)!
    #[inline]
    fn score_non_bc98(&self, pt98: &[u8; N98]) -> f64 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        let mut prev: u8 = 255;
        for &ch in &pt98[0..63] {
            if ch < 26 {
                sum += if prev < 26 { self.log_tr[prev as usize][ch as usize] } else { self.log_pi[ch as usize] };
                cnt += 1;
                prev = ch;
            } else {
                prev = 255;
            }
        }
        prev = 255;
        for &ch in &pt98[75..N98] {
            if ch < 26 {
                sum += if prev < 26 { self.log_tr[prev as usize][ch as usize] } else { self.log_pi[ch as usize] };
                cnt += 1;
                prev = ch;
            } else {
                prev = 255;
            }
        }
        if cnt == 0 { -1e18 } else { sum / (cnt as f64) }
    }
}

fn load_lm(path: &str) -> LmTables {
    let txt = fs::read_to_string(path).expect("read lm");
    let vals: Vec<f64> = txt.split_whitespace().map(|s| s.parse::<f64>().unwrap()).collect();
    assert_eq!(vals.len(), 26 + 676);
    let mut log_pi = [0.0f64; 26];
    let mut log_tr = [[0.0f64; 26]; 26];
    for i in 0..26 { log_pi[i] = vals[i]; }
    for i in 0..26 {
        for j in 0..26 { log_tr[i][j] = vals[26 + i * 26 + j]; }
    }
    LmTables { log_pi, log_tr }
}

fn load_targets97(path: &str) -> Vec<Target97> {
    let f = File::open(path).expect("open targets");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() { continue; }
        let mut sp = t.split('\t');
        let name = sp.next().unwrap().to_string();
        let s = sp.next().unwrap().as_bytes();
        assert_eq!(s.len(), N97);
        let mut ct97 = [0u8; N97];
        for i in 0..N97 { ct97[i] = s[i] - b'A'; }
        out.push(Target97 { name, ct97 });
    }
    out
}

fn alpha_tables() -> ([[u8; 26]; 2], [[u8; 26]; 2]) {
    let alphas = [*STD_STR, *KRY_STR];
    let mut idx_to_std = [[0u8; 26]; 2];
    let mut std_to_rank = [[0u8; 26]; 2];
    for a in 0..2 {
        for r in 0..26 {
            let ch = alphas[a][r] - b'A';
            idx_to_std[a][r] = ch;
            std_to_rank[a][ch as usize] = r as u8;
        }
    }
    (idx_to_std, std_to_rank)
}

// 8 Periodic modes: 0..4 = homogeneous (STD->STD +-, KRY->KRY +-), 4..8 = heterogeneous (STD->KRY +-, KRY->STD +-)
fn build_per_tables() -> ([[[u8; 26]; 26]; 8], [[[u8; 26]; 26]; 8]) {
    let (idx_to_std, std_to_rank) = alpha_tables();
    let pairs: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];
    let mut req_per = [[[0u8; 26]; 26]; 8];
    let mut dec_per = [[[0u8; 26]; 26]; 8];
    for (p_i, &(ap, ac)) in pairs.iter().enumerate() {
        for (s_i, &sp) in [1i32, -1i32].iter().enumerate() {
            let mid = p_i * 2 + s_i;
            for c_std in 0..26usize {
                let rc = std_to_rank[ac][c_std] as i32;
                for p_std in 0..26usize {
                    let rp = std_to_rank[ap][p_std] as i32;
                    req_per[mid][c_std][p_std] = (rc - sp * rp).rem_euclid(26) as u8;
                }
                for kv in 0..26i32 {
                    let rp = (sp * (rc - kv)).rem_euclid(26) as usize;
                    dec_per[mid][c_std][kv as usize] = idx_to_std[ap][rp];
                }
            }
        }
    }
    (req_per, dec_per)
}

struct AutokeyLaw {
    is_ct: bool,
    is_hetero: bool,
    enc_fb: [[u8; 26]; 26],
    dec_fb: [[u8; 26]; 26],
    dec_k: [[u8; 26]; 26],
    req_fb_pt: [[u8; 26]; 26],
}

fn build_autokey_64() -> Vec<AutokeyLaw> {
    let (idx_to_std, std_to_rank) = alpha_tables();
    let pairs: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];
    let signs: [(i32, i32); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    let mut laws = Vec::with_capacity(64);
    for &(ap, ac) in pairs.iter() {
        for &is_ct in &[false, true] {
            for ak in 0..2usize {
                for &(sp, sk) in signs.iter() {
                    let mut enc_fb = [[0u8; 26]; 26];
                    let mut dec_fb = [[0u8; 26]; 26];
                    let mut dec_k = [[0u8; 26]; 26];
                    let mut req_fb_pt = [[0u8; 26]; 26];
                    for p_std in 0..26usize {
                        let rp = std_to_rank[ap][p_std] as i32;
                        for fb_std in 0..26usize {
                            let rfb = std_to_rank[ak][fb_std] as i32;
                            enc_fb[p_std][fb_std] = idx_to_std[ac][(sp * rp + sk * rfb).rem_euclid(26) as usize];
                        }
                    }
                    for c_std in 0..26usize {
                        let rc = std_to_rank[ac][c_std] as i32;
                        for fb_std in 0..26usize {
                            let rfb = std_to_rank[ak][fb_std] as i32;
                            dec_fb[c_std][fb_std] = idx_to_std[ap][(sp * (rc - sk * rfb)).rem_euclid(26) as usize];
                        }
                        for kv in 0..26i32 {
                            dec_k[c_std][kv as usize] = idx_to_std[ap][(sp * (rc - sk * kv)).rem_euclid(26) as usize];
                        }
                        for p_std in 0..26usize {
                            let rp = std_to_rank[ap][p_std] as i32;
                            let kv = (sk * (rc - sp * rp)).rem_euclid(26) as usize;
                            req_fb_pt[c_std][p_std] = idx_to_std[ak][kv];
                        }
                    }
                    laws.push(AutokeyLaw {
                        is_ct,
                        is_hetero: ap != ac,
                        enc_fb,
                        dec_fb,
                        dec_k,
                        req_fb_pt,
                    });
                }
            }
        }
    }
    laws
}

// ---------------------------------------------------------------------------
// Exact `Slot98` 3-Pair u128 Bit-Parallel Periodic Key-Slot State
// Simultaneously tracks ALL N_len drop positions d in 0..N_len in O(1) instructions!
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct Slot98 {
    uncon: u128,
    n: u8,
    kv: [u8; 3],
    msk: [u128; 3],
}

impl Slot98 {
    #[inline]
    fn new(all_mask: u128) -> Self {
        Slot98 { uncon: all_mask, n: 0, kv: [0; 3], msk: [0; 3] }
    }

    #[inline]
    fn add_bits(&mut self, k: u8, bits: u128) {
        if bits == 0 { return; }
        for idx in 0..(self.n as usize) {
            if self.kv[idx] == k {
                self.msk[idx] |= bits;
                return;
            }
        }
        let idx = self.n as usize;
        debug_assert!(idx < 3);
        self.kv[idx] = k;
        self.msk[idx] = bits;
        self.n += 1;
    }

    // Apply crib constraint at ciphertext index `c_idx` (0..n_len) against `ct_short` (len n_len - 1):
    //   - For d > c_idx: C_full[c_idx] == ct_short[c_idx]     -> requires `req_gt`
    //   - For d < c_idx: C_full[c_idx] == ct_short[c_idx - 1] -> requires `req_lt`
    //   - For d == c_idx: C_full[c_idx] is wildcard           -> unconstrained!
    #[inline]
    fn apply(&mut self, c_idx: usize, req_lt: u8, req_gt: u8, all_mask: u128, alive: &mut u128) -> bool {
        let bit_eq = 1u128 << c_idx;
        let mask_lt = bit_eq - 1;
        let mask_gt = all_mask ^ (mask_lt | bit_eq);

        let n_cur = self.n as usize;
        for idx in 0..n_cur {
            let k = self.kv[idx];
            let m = self.msk[idx] & *alive;
            let mut m_new = m & bit_eq;
            if k == req_lt { m_new |= m & mask_lt; }
            if k == req_gt { m_new |= m & mask_gt; }
            self.msk[idx] = m_new;
        }

        let unc = self.uncon & *alive;
        if unc != 0 {
            let new_lt = unc & mask_lt;
            let new_gt = unc & mask_gt;
            self.uncon = unc & bit_eq;
            self.add_bits(req_lt, new_lt);
            self.add_bits(req_gt, new_gt);
        }

        let mut surv = self.uncon;
        for idx in 0..(self.n as usize) {
            surv |= self.msk[idx];
        }
        *alive &= surv;
        *alive != 0
    }

    fn key_for_drop(&self, d: usize) -> u8 {
        let bit = 1u128 << d;
        for idx in 0..(self.n as usize) {
            if (self.msk[idx] & bit) != 0 {
                return self.kv[idx];
            }
        }
        0 // unconstrained slot defaults to 0 ('A')
    }
}

#[derive(Clone)]
struct Stage1Best98 {
    found: bool,
    score: f64,
    key_tuple: (usize, usize, usize),
    shift_id: usize, // 0, 1, or 2 -> determines BC start (63, 64, 64)
    desc: String,
    pt98_str: String,
}

impl Stage1Best98 {
    fn empty() -> Self {
        Stage1Best98 {
            found: false,
            score: -1e30,
            key_tuple: (usize::MAX, usize::MAX, usize::MAX),
            shift_id: 0,
            desc: String::new(),
            pt98_str: String::new(),
        }
    }

    fn consider<F: FnOnce() -> String>(
        &mut self,
        score: f64,
        kt: (usize, usize, usize),
        shift_id: usize,
        pt98: &[u8; N98],
        make_desc: F,
    ) {
        let take = if !self.found {
            true
        } else if (score - self.score).abs() > 1e-12 {
            score > self.score
        } else {
            kt < self.key_tuple
        };
        if take {
            self.found = true;
            self.score = score;
            self.key_tuple = kt;
            self.shift_id = shift_id;
            self.desc = make_desc();
            self.pt98_str = pt98_to_string(pt98);
        }
    }

    fn merge(&mut self, o: &Stage1Best98) {
        if !o.found { return; }
        let take = if !self.found {
            true
        } else if (o.score - self.score).abs() > 1e-12 {
            o.score > self.score
        } else {
            o.key_tuple < self.key_tuple
        };
        if take { *self = o.clone(); }
    }
}

fn pt98_to_string(pt: &[u8; N98]) -> String {
    let mut s = String::with_capacity(N98);
    for &b in pt.iter() {
        s.push(if b < 26 { (b + b'A') as char } else { '?' });
    }
    s
}

fn build_crib98_array(shift_id: usize, ene_only: bool) -> ([u8; N98], Vec<(usize, u8)>) {
    let (s_ene, s_bc) = SHIFT_STARTS[shift_id];
    let mut arr = [255u8; N98];
    let mut vec_out = Vec::with_capacity(24);
    for k in 0..13 {
        arr[s_ene + k] = ENE_PT[k];
        vec_out.push((s_ene + k, ENE_PT[k]));
    }
    if !ene_only {
        for k in 0..11 {
            arr[s_bc + k] = BC_PT[k];
            vec_out.push((s_bc + k, BC_PT[k]));
        }
    }
    (arr, vec_out)
}

#[inline]
fn expand_ct98_with_wild(ct97: &[u8; N97], d: usize) -> [u8; N98] {
    let mut out = [255u8; N98];
    for j in 0..d { out[j] = ct97[j]; }
    out[d] = 255;
    for j in (d + 1)..N98 { out[j] = ct97[j - 1]; }
    out
}

// ---------------------------------------------------------------------------
// Startup Brute-Force Oracle on N_ORC = 14 -> 13 (1 dropped char at any d in 0..14)!
// Verifies Slot98 u128 bit-parallel double/single columnar AND 1-drop Autokey!
// ---------------------------------------------------------------------------
fn run_startup_n14_oracle() -> (usize, usize) {
    const NO: usize = 14;
    const NS: usize = 13;
    let all_m: u128 = (1u128 << NO) - 1;
    let tau: [usize; NO] = [4, 13, 1, 9, 0, 11, 6, 12, 2, 7, 10, 3, 8, 5];
    let mut tau_inv = [0usize; NO];
    for u in 0..NO { tau_inv[tau[u]] = u; }
    let cribs: [(usize, u8); 7] = [(1, 4), (2, 0), (4, 18), (6, 19), (9, 1), (11, 17), (13, 10)];
    let mut crib_at = [255u8; NO];
    for &(pos, ch) in &cribs { crib_at[pos] = ch; }

    let (req_per, _) = build_per_tables();
    let mut seed: u64 = 0x2026121985;
    let mut next_u8 = || -> u8 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 32) % 26) as u8
    };

    let mut total_checks = 0usize;
    let mut passed_checks = 0usize;

    for w in 2..=4usize {
        let mut perms: Vec<Vec<usize>> = Vec::new();
        fn gen_p(w: usize, cur: &mut Vec<usize>, used: u32, out: &mut Vec<Vec<usize>>) {
            if cur.len() == w { out.push(cur.clone()); return; }
            for c in 0..w {
                if (used & (1 << c)) == 0 {
                    cur.push(c);
                    gen_p(w, cur, used | (1 << c), out);
                    cur.pop();
                }
            }
        }
        gen_p(w, &mut Vec::new(), 0, &mut perms);
        let q = NO / w;
        let rem = NO % w;

        for pattern in 0..6usize {
            for &is_inv in &[false, true] {
                for p_len in 2..=3usize {
                    let mid = (pattern + w + p_len) % 8;
                    for &plant in &[false, true] {
                        total_checks += 1;
                        let mut ct13 = [0u8; NS];
                        for i in 0..NS { ct13[i] = next_u8(); }
                        let planted_d = (pattern * 5 + w + p_len) % NO;

                        if plant {
                            let pi = &perms[(pattern + p_len) % perms.len()];
                            let mut key = [0u8; 3];
                            for k in 0..p_len { key[k] = next_u8(); }
                            let mut pt14 = [0u8; NO];
                            for i in 0..NO { pt14[i] = if crib_at[i] < 26 { crib_at[i] } else { next_u8() }; }
                            let apply_sub = |inp: &[u8; NO]| -> [u8; NO] {
                                let mut out = [0u8; NO];
                                for idx in 0..NO {
                                    for c_cand in 0..26u8 {
                                        if req_per[mid][c_cand as usize][inp[idx] as usize] == key[idx % p_len] {
                                            out[idx] = c_cand;
                                            break;
                                        }
                                    }
                                }
                                out
                            };
                            let apply_tau = |inp: &[u8; NO]| -> [u8; NO] {
                                let mut out = [0u8; NO];
                                for u in 0..NO { out[tau[u]] = inp[u]; }
                                out
                            };
                            let apply_sig = |inp: &[u8; NO]| -> [u8; NO] {
                                let mut out = [0u8; NO];
                                let mut off = 0usize;
                                for &col in pi.iter() {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let g = r * w + col;
                                        let s = off + r;
                                        if !is_inv { out[s] = inp[g]; } else { out[g] = inp[s]; }
                                    }
                                    off += clen;
                                }
                                out
                            };
                            let ct14 = match pattern {
                                0 => apply_sig(&apply_tau(&apply_sub(&pt14))),
                                1 => apply_sig(&apply_sub(&apply_tau(&pt14))),
                                2 => apply_sub(&apply_sig(&apply_tau(&pt14))),
                                3 => apply_tau(&apply_sig(&apply_sub(&pt14))),
                                4 => apply_tau(&apply_sub(&apply_sig(&pt14))),
                                5 => apply_sub(&apply_tau(&apply_sig(&pt14))),
                                _ => unreachable!(),
                            };
                            // Delete 1 character at planted_d!
                            let mut cur = 0;
                            for j in 0..NO {
                                if j != planted_d {
                                    ct13[cur] = ct14[j];
                                    cur += 1;
                                }
                            }
                        }

                        // Naive per-drop x per-perm brute force: compute exact set of valid (pi_idx, d) pairs!
                        let mut bf_masks = vec![0u128; perms.len()];
                        for (p_idx_perm, pi) in perms.iter().enumerate() {
                            for d in 0..NO {
                                let mut ks = [255u8; 3];
                                let mut ok = true;
                                let mut off = 0usize;
                                'clp: for &col in pi.iter() {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let g = r * w + col;
                                        let s = off + r;
                                        let (a, b) = if !is_inv { (g, s) } else { (s, g) };
                                        let (p_pos, c_pos, sl) = match pattern {
                                            0 => { let p = tau_inv[a]; (p, b, p % p_len) }
                                            1 => { let p = tau_inv[a]; (p, b, a % p_len) }
                                            2 => { let p = tau_inv[a]; (p, b, b % p_len) }
                                            3 => { let c = tau[b]; (a, c, a % p_len) }
                                            4 => { let c = tau[b]; (a, c, b % p_len) }
                                            5 => { let c = tau[b]; (a, c, c % p_len) }
                                            _ => unreachable!(),
                                        };
                                        let pch = crib_at[p_pos];
                                        if pch < 26 && c_pos != d {
                                            let c_byte = if c_pos < d { ct13[c_pos] } else { ct13[c_pos - 1] };
                                            let req = req_per[mid][c_byte as usize][pch as usize];
                                            if ks[sl] == 255 { ks[sl] = req; } else if ks[sl] != req { ok = false; break 'clp; }
                                        }
                                    }
                                    off += clen;
                                }
                                if ok { bf_masks[p_idx_perm] |= 1u128 << d; }
                            }
                        }

                        // `Slot98` u128 bit-parallel evaluation per perm!
                        for (p_idx_perm, pi) in perms.iter().enumerate() {
                            let mut slots = [Slot98::new(all_m); 3];
                            let mut alive = all_m;
                            let mut off = 0usize;
                            'slp: for &col in pi.iter() {
                                let clen = if col < rem { q + 1 } else { q };
                                for r in 0..clen {
                                    let g = r * w + col;
                                    let s = off + r;
                                    let (a, b) = if !is_inv { (g, s) } else { (s, g) };
                                    let (p_pos, c_pos, sl) = match pattern {
                                        0 => { let p = tau_inv[a]; (p, b, p % p_len) }
                                        1 => { let p = tau_inv[a]; (p, b, a % p_len) }
                                        2 => { let p = tau_inv[a]; (p, b, b % p_len) }
                                        3 => { let c = tau[b]; (a, c, a % p_len) }
                                        4 => { let c = tau[b]; (a, c, b % p_len) }
                                        5 => { let c = tau[b]; (a, c, c % p_len) }
                                        _ => unreachable!(),
                                    };
                                    let pch = crib_at[p_pos];
                                    if pch < 26 {
                                        let req_lt = if c_pos > 0 { req_per[mid][ct13[c_pos - 1] as usize][pch as usize] } else { 0 };
                                        let req_gt = if c_pos < NS { req_per[mid][ct13[c_pos] as usize][pch as usize] } else { 0 };
                                        if !slots[sl].apply(c_pos, req_lt, req_gt, all_m, &mut alive) {
                                            break 'slp;
                                        }
                                    }
                                }
                                off += clen;
                            }
                            assert_eq!(alive, bf_masks[p_idx_perm], "Slot98 u128 mismatch vs naive per-drop brute force!");
                        }
                        if plant {
                            let any_planted = bf_masks.iter().any(|&m| (m & (1u128 << planted_d)) != 0);
                            assert!(any_planted, "Planted 1-drop case missed!");
                        }
                        passed_checks += 1;
                    }
                }
            }
        }
    }

    // Second half of startup oracle: N=14 -> 13 1-drop Autokey (all 4 tts x is_ct modes, homo & hetero)
    // verified against naive `14 drops x 26 fill letters x 26^L primers` brute-force encryption!
    let ak_laws = build_autokey_64();
    let s_ene14 = 3usize;
    let ak_cribs: [(usize, u8); 7] = [(3, 4), (4, 0), (5, 18), (6, 19), (10, 1), (11, 17), (12, 10)];
    let mut ak_crib_at = [255u8; NO];
    for &(pos, ch) in &ak_cribs { ak_crib_at[pos] = ch; }

    for w in 3..=4usize {
        let mut perms: Vec<Vec<usize>> = Vec::new();
        fn gen_p2(w: usize, cur: &mut Vec<usize>, used: u32, out: &mut Vec<Vec<usize>>) {
            if cur.len() == w { out.push(cur.clone()); return; }
            for c in 0..w {
                if (used & (1 << c)) == 0 {
                    cur.push(c);
                    gen_p2(w, cur, used | (1 << c), out);
                    cur.pop();
                }
            }
        }
        gen_p2(w, &mut Vec::new(), 0, &mut perms);
        let q = NO / w;
        let rem = NO % w;

        // Pick 8 laws spanning (homo/hetero) x (PT/CT) x signs
        for &lid in &[0usize, 5, 8, 14, 33, 38, 42, 47] {
            let law = &ak_laws[lid];
            for &tts in &[false, true] {
                for &is_inv in &[false, true] {
                    for l_len in 1..=2usize {
                        for &plant in &[false, true] {
                            total_checks += 1;
                            let mut ct13 = [0u8; NS];
                            for i in 0..NS { ct13[i] = next_u8(); }
                            let planted_d = (lid * 3 + w + l_len + (tts as usize) * 5 + (is_inv as usize) * 7) % NO;

                            if plant {
                                let pi_cols = &perms[(lid + l_len + (tts as usize)) % perms.len()];
                                let mut map_p2c = [0usize; NO];
                                let mut off = 0usize;
                                for &col in pi_cols.iter() {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                        map_p2c[p_i] = c_i;
                                    }
                                    off += clen;
                                }
                                let mut pt14 = [0u8; NO];
                                for i in 0..NO { pt14[i] = if ak_crib_at[i] < 26 { ak_crib_at[i] } else { next_u8() }; }
                                let mut primer = [0u8; 3];
                                for k in 0..l_len { primer[k] = next_u8(); }
                                let enc_ak = |inp: &[u8; NO]| -> [u8; NO] {
                                    let mut out = [0u8; NO];
                                    for idx in 0..NO {
                                        if idx < l_len {
                                            for c_cand in 0..26u8 {
                                                if law.dec_k[c_cand as usize][primer[idx] as usize] == inp[idx] {
                                                    out[idx] = c_cand;
                                                    break;
                                                }
                                            }
                                        } else {
                                            let fb = if law.is_ct { out[idx - l_len] } else { inp[idx - l_len] };
                                            out[idx] = law.enc_fb[inp[idx] as usize][fb as usize];
                                        }
                                    }
                                    out
                                };
                                let ct14 = if !tts {
                                    let m = enc_ak(&pt14);
                                    let mut c = [0u8; NO];
                                    for i in 0..NO { c[map_p2c[i]] = m[i]; }
                                    c
                                } else {
                                    let mut m = [0u8; NO];
                                    for i in 0..NO { m[map_p2c[i]] = pt14[i]; }
                                    enc_ak(&m)
                                };
                                let mut cur = 0;
                                for j in 0..NO {
                                    if j != planted_d { ct13[cur] = ct14[j]; cur += 1; }
                                }
                            }

                            // 1) Naive ground-truth: enumerate (pi_idx, d in 0..14, fill in 0..26, primer in 26^L)!
                            let n_primers = if l_len == 1 { 26usize } else { 676usize };
                            let mut bf_masks = vec![0u128; perms.len()];
                            for (p_idx_perm, pi_cols) in perms.iter().enumerate() {
                                let mut map_p2c = [0usize; NO];
                                let mut map_c2p = [0usize; NO];
                                let mut off = 0usize;
                                for &col in pi_cols.iter() {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                        map_p2c[p_i] = c_i;
                                        map_c2p[c_i] = p_i;
                                    }
                                    off += clen;
                                }
                                for d in 0..NO {
                                    let mut ct14 = [0u8; NO];
                                    for j in 0..d { ct14[j] = ct13[j]; }
                                    for j in (d + 1)..NO { ct14[j] = ct13[j - 1]; }
                                    let mut found_d = false;
                                    'flp: for fill in 0..26u8 {
                                        ct14[d] = fill;
                                        for pr_id in 0..n_primers {
                                            let pr = [(pr_id % 26) as u8, (pr_id / 26) as u8];
                                            if !tts {
                                                let mut m = [0u8; NO];
                                                for i in 0..NO { m[i] = ct14[map_p2c[i]]; }
                                                let mut p = [0u8; NO];
                                                let mut ok = true;
                                                for i in 0..NO {
                                                    p[i] = if i < l_len {
                                                        law.dec_k[m[i] as usize][pr[i] as usize]
                                                    } else {
                                                        let fb = if law.is_ct { m[i - l_len] } else { p[i - l_len] };
                                                        law.dec_fb[m[i] as usize][fb as usize]
                                                    };
                                                    if ak_crib_at[i] < 26 && p[i] != ak_crib_at[i] { ok = false; break; }
                                                }
                                                if ok { found_d = true; break 'flp; }
                                            } else {
                                                let mut m = [0u8; NO];
                                                let mut ok = true;
                                                for j in 0..NO {
                                                    m[j] = if j < l_len {
                                                        law.dec_k[ct14[j] as usize][pr[j] as usize]
                                                    } else {
                                                        let fb = if law.is_ct { ct14[j - l_len] } else { m[j - l_len] };
                                                        law.dec_fb[ct14[j] as usize][fb as usize]
                                                    };
                                                    let p_i = map_c2p[j];
                                                    if ak_crib_at[p_i] < 26 && m[j] != ak_crib_at[p_i] { ok = false; break; }
                                                }
                                                if ok { found_d = true; break 'flp; }
                                            }
                                        }
                                    }
                                    if found_d { bf_masks[p_idx_perm] |= 1u128 << d; }
                                }
                            }

                            // 2) Test u128 bit-parallel masks + exact 1-drop Autokey solver logic!
                            for (p_idx_perm, pi_cols) in perms.iter().enumerate() {
                                let mut map_p2c = [0usize; NO];
                                let mut off = 0usize;
                                for &col in pi_cols.iter() {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                        map_p2c[p_i] = c_i;
                                    }
                                    off += clen;
                                }

                                // First verify u128 necessary bitmask NEVER has false negatives!
                                let mut u_alive = all_m;
                                if !tts && !law.is_ct {
                                    for &(p_i, pch) in ak_cribs.iter() {
                                        if p_i >= l_len && ak_crib_at[p_i - l_len] < 26 {
                                            let exp = law.enc_fb[pch as usize][ak_crib_at[p_i - l_len] as usize];
                                            u_alive &= u128_single_eq_mask(&ct13, NO, map_p2c[p_i], exp, all_m);
                                        }
                                    }
                                } else if !tts && law.is_ct {
                                    for &(p_i, pch) in ak_cribs.iter() {
                                        if p_i >= l_len {
                                            u_alive &= u128_pair_st_ct_mask(&ct13, NO, map_p2c[p_i], map_p2c[p_i - l_len], pch, law, all_m);
                                        }
                                    }
                                } else if tts && law.is_ct {
                                    for &(p_i, pch) in ak_cribs.iter() {
                                        let c_i = map_p2c[p_i];
                                        if c_i >= l_len {
                                            u_alive &= u128_ts_ct_mask(&ct13, NO, c_i, c_i - l_len, pch, law, all_m);
                                        }
                                    }
                                }
                                assert_eq!(bf_masks[p_idx_perm] & !u_alive, 0, "u128 Autokey mask false negative!");

                                // Second verify exact leaf solver matches bf_masks 100% bit-for-bit!
                                let mut solver_m = 0u128;
                                let mut rm = u_alive;
                                while rm != 0 {
                                    let d = rm.trailing_zeros() as usize;
                                    rm &= rm - 1;
                                    let mut ct14w = [255u8; NO];
                                    for j in 0..d { ct14w[j] = ct13[j]; }
                                    for j in (d + 1)..NO { ct14w[j] = ct13[j - 1]; }

                                    let hit = if !tts {
                                        let mut found = false;
                                        let mut ct14 = ct14w;
                                        for fill in 0..26u8 {
                                            ct14[d] = fill;
                                            if law.is_ct {
                                                let mut ok = true;
                                                for &(p_i, pch) in ak_cribs.iter() {
                                                    if p_i >= l_len && ct14[map_p2c[p_i]] != law.enc_fb[pch as usize][ct14[map_p2c[p_i - l_len]] as usize] {
                                                        ok = false; break;
                                                    }
                                                }
                                                if ok { found = true; break; }
                                            } else {
                                                let mut pt = [0u8; NO];
                                                for k in 0..4 { pt[s_ene14 + k] = ak_crib_at[s_ene14 + k]; }
                                                let mut ok = true;
                                                for o2 in l_len..4 {
                                                    if ct14[map_p2c[s_ene14 + o2]] != law.enc_fb[pt[s_ene14 + o2] as usize][pt[s_ene14 + o2 - l_len] as usize] {
                                                        ok = false; break;
                                                    }
                                                }
                                                if !ok { continue; }
                                                for idx in (l_len..(s_ene14 + l_len)).rev() {
                                                    pt[idx - l_len] = law.req_fb_pt[ct14[map_p2c[idx]] as usize][pt[idx] as usize];
                                                }
                                                for idx in (s_ene14 + 4)..NO {
                                                    pt[idx] = law.dec_fb[ct14[map_p2c[idx]] as usize][pt[idx - l_len] as usize];
                                                }
                                                for &(p_i, pch) in ak_cribs.iter() {
                                                    if pt[p_i] != pch { ok = false; break; }
                                                }
                                                if ok { found = true; break; }
                                            }
                                        }
                                        found
                                    } else if law.is_ct {
                                        let mut found = false;
                                        let mut ct14 = ct14w;
                                        for fill in 0..26u8 {
                                            ct14[d] = fill;
                                            let mut ok = true;
                                            for &(p_i, pch) in ak_cribs.iter() {
                                                let j = map_p2c[p_i];
                                                if j >= l_len && law.dec_fb[ct14[j] as usize][ct14[j - l_len] as usize] != pch {
                                                    ok = false; break;
                                                }
                                            }
                                            if ok { found = true; break; }
                                        }
                                        found
                                    } else {
                                        // Exact L+1 chain-variable PT-Autokey Trans_then_Sub!
                                        let r_d = d % l_len;
                                        let mut c_vars: [Vec<(usize, u8)>; 4] = Default::default();
                                        for &(p_i, pch) in ak_cribs.iter() {
                                            let j = map_p2c[p_i];
                                            let r = j % l_len;
                                            let vid = if r == r_d && j >= d { l_len } else { r };
                                            c_vars[vid].push((j, pch));
                                        }
                                        let mut all_ok = true;
                                        for vid in 0..=l_len {
                                            if c_vars[vid].len() <= 1 { continue; }
                                            let max_j = c_vars[vid].iter().map(|x| x.0).max().unwrap();
                                            let mut valid = 0u32;
                                            if vid < l_len {
                                                for kv in 0..26usize {
                                                    let mut j = vid;
                                                    let mut mc = law.dec_k[ct14w[j] as usize][kv];
                                                    let mut ok = c_vars[vid].iter().all(|&(cj, cp)| cj != j || mc == cp);
                                                    j += l_len;
                                                    while ok && j <= max_j {
                                                        mc = law.dec_fb[ct14w[j] as usize][mc as usize];
                                                        ok = c_vars[vid].iter().all(|&(cj, cp)| cj != j || mc == cp);
                                                        j += l_len;
                                                    }
                                                    if ok { valid |= 1u32 << kv; }
                                                }
                                            } else {
                                                for md in 0..26u8 {
                                                    let mut j = d;
                                                    let mut mc = md;
                                                    let mut ok = c_vars[vid].iter().all(|&(cj, cp)| cj != j || mc == cp);
                                                    j += l_len;
                                                    while ok && j <= max_j {
                                                        mc = law.dec_fb[ct14w[j] as usize][mc as usize];
                                                        ok = c_vars[vid].iter().all(|&(cj, cp)| cj != j || mc == cp);
                                                        j += l_len;
                                                    }
                                                    if ok { valid |= 1u32 << (md as usize); }
                                                }
                                            }
                                            if valid == 0 { all_ok = false; break; }
                                        }
                                        all_ok
                                    };
                                    if hit { solver_m |= 1u128 << d; }
                                }
                                assert_eq!(solver_m, bf_masks[p_idx_perm], "Autokey 1-drop exact solver mismatch vs naive brute force!");
                            }
                            if plant {
                                let any_p = bf_masks.iter().any(|&m| (m & (1u128 << planted_d)) != 0);
                                assert!(any_p, "Planted 1-drop Autokey case missed!");
                            }
                            passed_checks += 1;
                        }
                    }
                }
            }
        }
    }

    (passed_checks, total_checks)
}

// ---------------------------------------------------------------------------
// u128 98-Drop Bit-Parallel Helpers for Autokey (Zero False Negatives!)
// ---------------------------------------------------------------------------
#[inline]
fn u128_single_eq_mask(ct_short: &[u8], n_full: usize, c_i: usize, exp: u8, all_mask: u128) -> u128 {
    let n_short = n_full - 1;
    let bit_eq = 1u128 << c_i;
    let mut m = bit_eq;
    if c_i > 0 && ct_short[c_i - 1] == exp {
        m |= bit_eq - 1;
    }
    if c_i < n_short && ct_short[c_i] == exp {
        m |= all_mask ^ ((bit_eq << 1) - 1);
    }
    m
}

#[inline]
fn u128_pair_st_ct_mask(
    ct_short: &[u8],
    n_full: usize,
    c_1: usize,
    c_0: usize,
    pch: u8,
    law: &AutokeyLaw,
    all_mask: u128,
) -> u128 {
    let n_short = n_full - 1;
    let mut m = (1u128 << c_1) | (1u128 << c_0);
    let (lo, hi) = if c_0 < c_1 { (c_0, c_1) } else { (c_1, c_0) };
    if lo > 0 {
        let b1 = ct_short[c_1 - 1];
        let b0 = ct_short[c_0 - 1];
        if b1 == law.enc_fb[pch as usize][b0 as usize] {
            m |= (1u128 << lo) - 1;
        }
    }
    if hi > lo + 1 {
        let (b1, b0) = if c_0 < c_1 {
            (ct_short[c_1 - 1], ct_short[c_0])
        } else {
            (ct_short[c_1], ct_short[c_0 - 1])
        };
        if b1 == law.enc_fb[pch as usize][b0 as usize] {
            m |= ((1u128 << hi) - 1) ^ ((1u128 << (lo + 1)) - 1);
        }
    }
    if hi < n_short {
        let b1 = ct_short[c_1];
        let b0 = ct_short[c_0];
        if b1 == law.enc_fb[pch as usize][b0 as usize] {
            m |= all_mask ^ ((1u128 << (hi + 1)) - 1);
        }
    }
    m
}

#[inline]
fn u128_ts_ct_mask(
    ct_short: &[u8],
    n_full: usize,
    c_1: usize,
    c_0: usize, // c_0 = c_1 - l_len < c_1
    pch: u8,
    law: &AutokeyLaw,
    all_mask: u128,
) -> u128 {
    let n_short = n_full - 1;
    let mut m = (1u128 << c_1) | (1u128 << c_0);
    if c_0 > 0 {
        if law.dec_fb[ct_short[c_1 - 1] as usize][ct_short[c_0 - 1] as usize] == pch {
            m |= (1u128 << c_0) - 1;
        }
    }
    if c_1 > c_0 + 1 {
        if law.dec_fb[ct_short[c_1 - 1] as usize][ct_short[c_0] as usize] == pch {
            m |= ((1u128 << c_1) - 1) ^ ((1u128 << (c_0 + 1)) - 1);
        }
    }
    if c_1 < n_short {
        if law.dec_fb[ct_short[c_1] as usize][ct_short[c_0] as usize] == pch {
            m |= all_mask ^ ((1u128 << (c_1 + 1)) - 1);
        }
    }
    m
}

// ---------------------------------------------------------------------------
// Exact Full-98 Autokey Verification Given Perm `pi` (`C98[pi[i]]` <-> `P98[i]`) and 1 Wildcard `d`
// Tests all 26 fill letters for `C98[d]` ONLY when fast non-`d` pre-checks pass!
// ---------------------------------------------------------------------------
#[inline]
fn check_perm98_autokey_exact(
    ct98_wild: &[u8; N98],
    d: usize,
    pi: &[u8; N98],
    crib_list: &[(usize, u8)], // length 13 (ENE) or 24 (ENE+BC), sorted so 0..13 is ENE!
    s_ene: usize,
    law: &AutokeyLaw,
    l_len: usize,
    trans_then_sub: bool,
) -> Option<[u8; N98]> {
    if !trans_then_sub {
        // Sub_then_Trans: M_i = C98[pi[i]], M = Autokey(P98)
        // Fast pre-filter inside ENE [s_ene + l_len .. s_ene + 13):
        for off in l_len..13 {
            let i_cur = s_ene + off;
            let c_cur = ct98_wild[pi[i_cur] as usize];
            if c_cur == 255 { continue; }
            if !law.is_ct {
                let p_fb = ENE_PT[off - l_len];
                if c_cur != law.enc_fb[ENE_PT[off] as usize][p_fb as usize] {
                    return None;
                }
            } else {
                let c_fb = ct98_wild[pi[i_cur - l_len] as usize];
                if c_fb < 26 && c_cur != law.enc_fb[ENE_PT[off] as usize][c_fb as usize] {
                    return None;
                }
            }
        }
        // Passed fast filter! Verify across all 26 values of the single dropped ciphertext letter C98[d]!
        let mut ct98 = *ct98_wild;
        for fill in 0..26u8 {
            ct98[d] = fill;
            if law.is_ct {
                let mut ok = true;
                for &(p_idx, pch) in crib_list.iter() {
                    if p_idx >= l_len {
                        let m_cur = ct98[pi[p_idx] as usize];
                        let m_fb = ct98[pi[p_idx - l_len] as usize];
                        if m_cur != law.enc_fb[pch as usize][m_fb as usize] {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    let mut pt = [255u8; N98];
                    for idx in l_len..N98 {
                        pt[idx] = law.dec_fb[ct98[pi[idx] as usize] as usize][ct98[pi[idx - l_len] as usize] as usize];
                    }
                    for &(p_idx, pch) in crib_list.iter() { pt[p_idx] = pch; }
                    return Some(pt);
                }
            } else {
                // PT-Autokey Sub_then_Trans: ENE fixes all L residue chains across 0..98!
                let mut pt = [0u8; N98];
                for k in 0..13 { pt[s_ene + k] = ENE_PT[k]; }
                let mut ok = true;
                for off in l_len..13 {
                    if ct98[pi[s_ene + off] as usize] != law.enc_fb[ENE_PT[off] as usize][ENE_PT[off - l_len] as usize] {
                        ok = false;
                        break;
                    }
                }
                if !ok { continue; }
                for idx in (l_len..(s_ene + l_len)).rev() {
                    pt[idx - l_len] = law.req_fb_pt[ct98[pi[idx] as usize] as usize][pt[idx] as usize];
                }
                for idx in (s_ene + 13)..N98 {
                    pt[idx] = law.dec_fb[ct98[pi[idx] as usize] as usize][pt[idx - l_len] as usize];
                }
                for &(p_idx, pch) in crib_list.iter() {
                    if pt[p_idx] != pch { ok = false; break; }
                }
                if ok { return Some(pt); }
            }
        }
        None
    } else {
        // Trans_then_Sub: M_{pi[i]} = P98[i], C98 = Autokey(M)
        if law.is_ct {
            // Fast precheck for all cribs with j >= l_len && j != d && j - l_len != d!
            for &(p_idx, pch) in crib_list.iter() {
                let j = pi[p_idx] as usize;
                if j >= l_len && j != d && (j - l_len) != d {
                    if law.dec_fb[ct98_wild[j] as usize][ct98_wild[j - l_len] as usize] != pch {
                        return None;
                    }
                }
            }
            let mut ct98 = *ct98_wild;
            for fill in 0..26u8 {
                ct98[d] = fill;
                let mut ok = true;
                for &(p_idx, pch) in crib_list.iter() {
                    let j = pi[p_idx] as usize;
                    if j >= l_len && law.dec_fb[ct98[j] as usize][ct98[j - l_len] as usize] != pch {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let mut pt = [255u8; N98];
                    for idx in 0..N98 {
                        let j = pi[idx] as usize;
                        if j >= l_len {
                            pt[idx] = law.dec_fb[ct98[j] as usize][ct98[j - l_len] as usize];
                        }
                    }
                    for &(p_idx, pch) in crib_list.iter() { pt[p_idx] = pch; }
                    return Some(pt);
                }
            }
            None
        } else {
            // Trans_then_Sub PT-Autokey: L + 1 independent 26-bit chain variables!
            // Variable `r` (0..l_len) for j % l_len == r with (r != d % l_len || j < d);
            // Variable `l_len` for j % l_len == d % l_len with j >= d (value = M_d in 0..26)!
            let r_d = d % l_len;
            let mut var_masks = [(1u32 << 26) - 1; 13];
            // Only compute chains on demand or precompute once? Wait: evaluating 26 chain traces of length ~10
            // ONLY for the cribs takes ~80 operations — or even simpler, trace each residue r that contains >= 2 cribs!
            let mut cribs_in_var: [Vec<(usize, u8)>; 13] = Default::default();
            for &(p_idx, pch) in crib_list.iter() {
                let j = pi[p_idx] as usize;
                let r = j % l_len;
                let vid = if r == r_d && j >= d { l_len } else { r };
                cribs_in_var[vid].push((j, pch));
            }
            for vid in 0..=l_len {
                if cribs_in_var[vid].is_empty() { continue; }
                // Single crib in a free variable always has >= 1 valid primer/M_d value (bijection)!
                if cribs_in_var[vid].len() == 1 && crib_list.len() == 24 {
                    // Still find a valid value if all other vars pass; check >= 2 cribs first for instant prune!
                    continue;
                }
                let mut valid = 0u32;
                if vid < l_len {
                    let max_j = cribs_in_var[vid].iter().map(|x| x.0).max().unwrap();
                    for kv in 0..26usize {
                        let mut j = vid;
                        let mut m_cur = law.dec_k[ct98_wild[j] as usize][kv];
                        let mut ok = true;
                        for &(cj, cp) in cribs_in_var[vid].iter() {
                            if cj == j && m_cur != cp { ok = false; break; }
                        }
                        if ok {
                            j += l_len;
                            while j <= max_j {
                                m_cur = law.dec_fb[ct98_wild[j] as usize][m_cur as usize];
                                for &(cj, cp) in cribs_in_var[vid].iter() {
                                    if cj == j && m_cur != cp { ok = false; break; }
                                }
                                if !ok { break; }
                                j += l_len;
                            }
                        }
                        if ok { valid |= 1u32 << kv; }
                    }
                } else {
                    let max_j = cribs_in_var[vid].iter().map(|x| x.0).max().unwrap();
                    for md in 0..26u8 {
                        let mut j = d;
                        let mut m_cur = md;
                        let mut ok = true;
                        for &(cj, cp) in cribs_in_var[vid].iter() {
                            if cj == j && m_cur != cp { ok = false; break; }
                        }
                        if ok {
                            j += l_len;
                            while j <= max_j {
                                m_cur = law.dec_fb[ct98_wild[j] as usize][m_cur as usize];
                                for &(cj, cp) in cribs_in_var[vid].iter() {
                                    if cj == j && m_cur != cp { ok = false; break; }
                                }
                                if !ok { break; }
                                j += l_len;
                            }
                        }
                        if ok { valid |= 1u32 << (md as usize); }
                    }
                }
                if valid == 0 { return None; }
                var_masks[vid] = valid;
            }
            // Reconstruct full 98-char plaintext for uniquely determined variables!
            for vid in 0..=l_len {
                if cribs_in_var[vid].len() == 1 {
                    let (cj, cp) = cribs_in_var[vid][0];
                    let mut valid = 0u32;
                    if vid < l_len {
                        for kv in 0..26usize {
                            let mut j = vid;
                            let mut m_cur = law.dec_k[ct98_wild[j] as usize][kv];
                            while j < cj {
                                j += l_len;
                                m_cur = law.dec_fb[ct98_wild[j] as usize][m_cur as usize];
                            }
                            if m_cur == cp { valid |= 1u32 << kv; }
                        }
                    } else {
                        for md in 0..26u8 {
                            let mut j = d;
                            let mut m_cur = md;
                            while j < cj {
                                j += l_len;
                                m_cur = law.dec_fb[ct98_wild[j] as usize][m_cur as usize];
                            }
                            if m_cur == cp { valid |= 1u32 << (md as usize); }
                        }
                    }
                    if valid == 0 { return None; }
                    var_masks[vid] = valid;
                }
            }
            let mut m_arr = [255u8; N98];
            for r in 0..l_len {
                if var_masks[r].count_ones() >= 1 && !cribs_in_var[r].is_empty() {
                    let kv = var_masks[r].trailing_zeros() as usize;
                    let mut j = r;
                    let lim = if r == r_d { d } else { N98 };
                    if j < lim {
                        let mut m_cur = law.dec_k[ct98_wild[j] as usize][kv];
                        m_arr[j] = m_cur;
                        j += l_len;
                        while j < lim {
                            m_cur = law.dec_fb[ct98_wild[j] as usize][m_cur as usize];
                            m_arr[j] = m_cur;
                            j += l_len;
                        }
                    }
                }
            }
            if var_masks[l_len].count_ones() >= 1 && !cribs_in_var[l_len].is_empty() {
                let md = var_masks[l_len].trailing_zeros() as u8;
                let mut j = d;
                let mut m_cur = md;
                m_arr[j] = m_cur;
                j += l_len;
                while j < N98 {
                    m_cur = law.dec_fb[ct98_wild[j] as usize][m_cur as usize];
                    m_arr[j] = m_cur;
                    j += l_len;
                }
            }
            let mut pt = [255u8; N98];
            for idx in 0..N98 { pt[idx] = m_arr[pi[idx] as usize]; }
            for &(p_idx, pch) in crib_list.iter() { pt[p_idx] = pch; }
            Some(pt)
        }
    }
}

// ---------------------------------------------------------------------------
// SUBCOMMAND 1: eval-part-a (N=98 K3-Lineage Exact-Rectangle Permutations x All 294 Drops)
// ---------------------------------------------------------------------------
fn cmd_eval_part_a(args: &[String]) {
    let mut perms_bin = String::new();
    let mut rk_wins98_bin = String::new();
    let mut targets_tsv = String::new();
    let mut lm_path = String::new();
    let mut out_path = String::new();
    let mut threads = 4usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--perms98-bin" => { i += 1; perms_bin = args[i].clone(); }
            "--rk98-bin" => { i += 1; rk_wins98_bin = args[i].clone(); }
            "--targets" => { i += 1; targets_tsv = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    threads = threads.min(4).max(1);

    let (orc_p, orc_t) = run_startup_n14_oracle();

    let raw_perms = fs::read(&perms_bin).expect("read perms98");
    assert_eq!(raw_perms.len() % N98, 0);
    let n_perms = raw_perms.len() / N98;

    let rk_wins = fs::read(&rk_wins98_bin).expect("read rk98");
    assert_eq!(rk_wins.len() % N98, 0);
    let n_rk_wins = rk_wins.len() / N98;

    let targets = load_targets97(&targets_tsv);
    let n_targets = targets.len();
    let lm = Arc::new(load_lm(&lm_path));
    let (req_per, dec_per) = build_per_tables();
    let ak_laws = Arc::new(build_autokey_64());

    // 32 RK lookup models x algebraic shift solver (covers all 832 laws!)
    let (idx_to_std, std_to_rank) = alpha_tables();
    let signs: [(i32, i32); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    let mut base_diff = [[[0u8; 26]; 26]; 32];
    let mut sk_rk = [[0u8; 26]; 32];
    let mut dec_832 = vec![[[0u8; 26]; 26]; 832];
    for ac in 0..2 {
        for ap in 0..2 {
            for ak in 0..2 {
                for (si, &(sp, sk)) in signs.iter().enumerate() {
                    let mid = (((ac * 2 + ap) * 2 + ak) * 4) + si;
                    for k_std in 0..26usize {
                        sk_rk[mid][k_std] = (sk * (std_to_rank[ak][k_std] as i32)).rem_euclid(26) as u8;
                    }
                    for c_std in 0..26usize {
                        let rc = std_to_rank[ac][c_std] as i32;
                        for p_std in 0..26usize {
                            let rp = std_to_rank[ap][p_std] as i32;
                            base_diff[mid][c_std][p_std] = (rc - sp * rp).rem_euclid(26) as u8;
                        }
                    }
                    for d in 0..26i32 {
                        let lid = mid * 26 + (d as usize);
                        for c_std in 0..26usize {
                            let rc = std_to_rank[ac][c_std] as i32;
                            for k_std in 0..26usize {
                                let rk = std_to_rank[ak][k_std] as i32;
                                let rp = (sp * (rc - sk * rk - d)).rem_euclid(26) as usize;
                                dec_832[lid][c_std][k_std] = idx_to_std[ap][rp];
                            }
                        }
                    }
                }
            }
        }
    }

    let perms_arc = Arc::new(raw_perms);
    let rkw_arc = Arc::new(rk_wins);
    let targets_arc = Arc::new(targets);
    let req_p_arc = Arc::new(req_per);
    let dec_p_arc = Arc::new(dec_per);
    let bd_arc = Arc::new(base_diff);
    let sk_arc = Arc::new(sk_rk);
    let d832_arc = Arc::new(dec_832);

    let chunk = (n_perms + threads - 1) / threads;
    let mut handles = Vec::new();

    for th in 0..threads {
        let p_start = th * chunk;
        let p_end = ((th + 1) * chunk).min(n_perms);
        let perms_c = Arc::clone(&perms_arc);
        let rkw_c = Arc::clone(&rkw_arc);
        let targets_c = Arc::clone(&targets_arc);
        let lm_c = Arc::clone(&lm);
        let req_p = Arc::clone(&req_p_arc);
        let dec_p = Arc::clone(&dec_p_arc);
        let ak_c = Arc::clone(&ak_laws);
        let bd_c = Arc::clone(&bd_arc);
        let sk_c = Arc::clone(&sk_arc);
        let d832_c = Arc::clone(&d832_arc);

        handles.push(thread::spawn(move || {
            let mut s1_best = vec![Stage1Best98::empty(); n_targets];
            let mut s1_ene_cnt = vec![0u64; n_targets];
            let mut s2_mono = vec![0u64; n_targets];
            let mut s2_per = vec![0u64; n_targets];
            let mut s2_ak = vec![0u64; n_targets];
            let mut s2_rk = vec![0u64; n_targets];
            let mut s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];

            let crib24_by_sh: [([u8; N98], Vec<(usize, u8)>); 3] = [
                build_crib98_array(0, false),
                build_crib98_array(1, false),
                build_crib98_array(2, false),
            ];
            let ene13_by_sh: [([u8; N98], Vec<(usize, u8)>); 2] = [
                build_crib98_array(0, true), // s_ene = 21 (covers shift 0 and shift 1!)
                build_crib98_array(2, true), // s_ene = 22 (covers shift 2!)
            ];

            for pi_idx in p_start..p_end {
                let mut pi = [0u8; N98];
                pi.copy_from_slice(&perms_c[pi_idx * N98..(pi_idx + 1) * N98]);

                for ti in 0..n_targets {
                    let ct97 = &targets_c[ti].ct97;

                    // 1) A1 (Mono S_26) & A2 (Periodic p=1..=14) via `Slot98` / direct loop
                    for sh in 0..3usize {
                        let (_, ref clist24) = crib24_by_sh[sh];

                        // A2 Periodic p=1..=14 across ALL 98 drops simultaneously using Slot98 u128!
                        for mid in 0..8usize {
                            let r_tbl = &req_p[mid];
                            for order in 0..2usize {
                                for p_len in 1..=14usize {
                                    let mut slots = [Slot98::new(ALL98_MASK); 14];
                                    let mut alive = ALL98_MASK;
                                    for &(p_idx, pch) in clist24.iter() {
                                        let c_idx = pi[p_idx] as usize;
                                        let sl = if order == 0 { p_idx % p_len } else { c_idx % p_len };
                                        let req_lt = if c_idx > 0 { r_tbl[ct97[c_idx - 1] as usize][pch as usize] } else { 0 };
                                        let req_gt = if c_idx < N97 { r_tbl[ct97[c_idx] as usize][pch as usize] } else { 0 };
                                        if !slots[sl].apply(c_idx, req_lt, req_gt, ALL98_MASK, &mut alive) {
                                            break;
                                        }
                                    }
                                    if alive != 0 {
                                        let mut rem = alive;
                                        while rem != 0 {
                                            let d = rem.trailing_zeros() as usize;
                                            rem &= rem - 1;
                                            s2_per[ti] += 1;
                                            if s2_hits[ti].len() < 48 {
                                                let ct98w = expand_ct98_with_wild(ct97, d);
                                                let mut pt = [255u8; N98];
                                                for idx in 0..N98 {
                                                    let c_idx = pi[idx] as usize;
                                                    let sl = if order == 0 { idx % p_len } else { c_idx % p_len };
                                                    let kv = slots[sl].key_for_drop(d);
                                                    if ct98w[c_idx] < 26 {
                                                        pt[idx] = dec_p[mid][ct98w[c_idx] as usize][kv as usize];
                                                    }
                                                }
                                                for &(p_idx, pch) in clist24.iter() { pt[p_idx] = pch; }
                                                s2_hits[ti].push(format!(
                                                    "kind=A2_per\tperm={}\tdrop={}\tshift={}\tmid={}\tord={}\tp={}\tpt98={}",
                                                    pi_idx, d, sh, mid, order, p_len, pt98_to_string(&pt)
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Stage 1 holdout on A2 Periodic (p = 1..=3, ENE only!)
                        if sh == 0 || sh == 2 {
                            let ene_sh_idx = if sh == 0 { 0 } else { 1 };
                            let (_, ref clist13) = ene13_by_sh[ene_sh_idx];
                            for mid in 0..8usize {
                                let r_tbl = &req_p[mid];
                                for order in 0..2usize {
                                    for p_len in 1..=3usize {
                                        let mut slots = [Slot98::new(ALL98_MASK); 4];
                                        let mut alive = ALL98_MASK;
                                        for &(p_idx, pch) in clist13.iter() {
                                            let c_idx = pi[p_idx] as usize;
                                            let sl = if order == 0 { p_idx % p_len } else { c_idx % p_len };
                                            let req_lt = if c_idx > 0 { r_tbl[ct97[c_idx - 1] as usize][pch as usize] } else { 0 };
                                            let req_gt = if c_idx < N97 { r_tbl[ct97[c_idx] as usize][pch as usize] } else { 0 };
                                            if !slots[sl].apply(c_idx, req_lt, req_gt, ALL98_MASK, &mut alive) {
                                                break;
                                            }
                                        }
                                        let mut rem = alive;
                                        while rem != 0 {
                                            let d = rem.trailing_zeros() as usize;
                                            rem &= rem - 1;
                                            s1_ene_cnt[ti] += 1;
                                            let ct98w = expand_ct98_with_wild(ct97, d);
                                            let mut pt = [255u8; N98];
                                            for idx in 0..N98 {
                                                let c_idx = pi[idx] as usize;
                                                let sl = if order == 0 { idx % p_len } else { c_idx % p_len };
                                                let kv = slots[sl].key_for_drop(d);
                                                if ct98w[c_idx] < 26 {
                                                    pt[idx] = dec_p[mid][ct98w[c_idx] as usize][kv as usize];
                                                }
                                            }
                                            for &(p_idx, pch) in clist13.iter() { pt[p_idx] = pch; }
                                            let sc = lm_c.score_non_bc98(&pt);
                                            let code = ((((sh * 8 + mid) * 2 + order) * 4 + p_len) * 100) + d;
                                            // Note: if sh==0, both (21,63) and (21,64) share s_ene=21; pick shift_id=0 (or if d < 63, shift 0 vs 1)
                                            let eff_sh = if sh == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };
                                            s1_best[ti].consider(sc, (0, pi_idx, code), eff_sh, &pt, || {
                                                format!("A2_per|perm={}|drop={}|sh={}|mid={}|ord={}|p={}", pi_idx, d, eff_sh, mid, order, p_len)
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2) Per-drop d in 0..98 for A1 (Mono S_26), A3 (64 Autokey L=1..12), and A4 (Primary RK 98-char windows)
                    for d in 0..N98 {
                        let ct98w = expand_ct98_with_wild(ct97, d);

                        // Stage 1 ENE-only checks for two ENE starts (s_ene=21 -> sh_i=0, s_ene=22 -> sh_i=1)
                        let mut ene_mono_ok = [false; 2];
                        for (sh_i, &sh_rep) in [0usize, 2usize].iter().enumerate() {
                            let (_, ref clist13) = ene13_by_sh[sh_i];
                            let eff_sh = if sh_rep == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };

                            // A1 Mono S_26 ENE
                            let mut c2p = [255u8; 26];
                            let mut p2c = [255u8; 26];
                            let mut ok = true;
                            for &(p_idx, pch) in clist13.iter() {
                                let c = ct98w[pi[p_idx] as usize];
                                if c == 255 { continue; }
                                if (c2p[c as usize] != 255 && c2p[c as usize] != pch)
                                    || (p2c[pch as usize] != 255 && p2c[pch as usize] != c)
                                {
                                    ok = false;
                                    break;
                                }
                                c2p[c as usize] = pch;
                                p2c[pch as usize] = c;
                            }
                            if ok {
                                ene_mono_ok[sh_i] = true;
                                s1_ene_cnt[ti] += 1;
                                let mut pt = [255u8; N98];
                                for idx in 0..N98 {
                                    let c = ct98w[pi[idx] as usize];
                                    if c < 26 { pt[idx] = c2p[c as usize]; }
                                }
                                for &(p_idx, pch) in clist13.iter() { pt[p_idx] = pch; }
                                let sc = lm_c.score_non_bc98(&pt);
                                s1_best[ti].consider(sc, (1, pi_idx, sh_i * 100 + d), eff_sh, &pt, || {
                                    format!("A1_mono|perm={}|drop={}|sh={}", pi_idx, d, eff_sh)
                                });
                            }
                        }

                        // A1 Mono S_26 Stage 2 (only if ENE passed!)
                        for sh in 0..3usize {
                            let sh_i = if sh < 2 { 0 } else { 1 };
                            if !ene_mono_ok[sh_i] { continue; }
                            let (_, ref clist24) = crib24_by_sh[sh];
                            let mut c2p = [255u8; 26];
                            let mut p2c = [255u8; 26];
                            let mut ok = true;
                            for &(p_idx, pch) in clist24.iter() {
                                let c = ct98w[pi[p_idx] as usize];
                                if c == 255 { continue; }
                                if (c2p[c as usize] != 255 && c2p[c as usize] != pch)
                                    || (p2c[pch as usize] != 255 && p2c[pch as usize] != c)
                                {
                                    ok = false;
                                    break;
                                }
                                c2p[c as usize] = pch;
                                p2c[pch as usize] = c;
                            }
                            if ok {
                                s2_mono[ti] += 1;
                                if s2_hits[ti].len() < 48 {
                                    let mut pt = [255u8; N98];
                                    for idx in 0..N98 {
                                        let c = ct98w[pi[idx] as usize];
                                        if c < 26 { pt[idx] = c2p[c as usize]; }
                                    }
                                    for &(p_idx, pch) in clist24.iter() { pt[p_idx] = pch; }
                                    s2_hits[ti].push(format!(
                                        "kind=A1_mono\tperm={}\tdrop={}\tshift={}\tpt98={}",
                                        pi_idx, d, sh, pt98_to_string(&pt)
                                    ));
                                }
                            }
                        }
                    }

                    // 2b) A3 Autokey L=1..=12 across all 64 laws x both orders x all 294 drops
                    //     with u128 98-drop bit-parallel ENE prefilter (100% lossless)!
                    for (sh_i, &sh_rep) in [0usize, 2usize].iter().enumerate() {
                        let s_ene = SHIFT_STARTS[sh_rep].0;
                        let (_, ref clist13) = ene13_by_sh[sh_i];
                        let sh_cands: &[usize] = if sh_i == 0 { &[0, 1] } else { &[2] };

                        for (lid, law) in ak_c.iter().enumerate() {
                            for &tts in &[false, true] {
                                for l_len in 1..=12usize {
                                    let mut u_alive = ALL98_MASK;
                                    if !tts && !law.is_ct {
                                        for off in l_len..13 {
                                            let exp = law.enc_fb[ENE_PT[off] as usize][ENE_PT[off - l_len] as usize];
                                            u_alive &= u128_single_eq_mask(ct97, N98, pi[s_ene + off] as usize, exp, ALL98_MASK);
                                            if u_alive == 0 { break; }
                                        }
                                    } else if !tts && law.is_ct {
                                        for off in l_len..13 {
                                            u_alive &= u128_pair_st_ct_mask(
                                                ct97, N98,
                                                pi[s_ene + off] as usize,
                                                pi[s_ene + off - l_len] as usize,
                                                ENE_PT[off], law, ALL98_MASK,
                                            );
                                            if u_alive == 0 { break; }
                                        }
                                    } else if tts && law.is_ct {
                                        for &(p_idx, pch) in clist13.iter() {
                                            let c_i = pi[p_idx] as usize;
                                            if c_i >= l_len {
                                                u_alive &= u128_ts_ct_mask(ct97, N98, c_i, c_i - l_len, pch, law, ALL98_MASK);
                                                if u_alive == 0 { break; }
                                            }
                                        }
                                    }

                                    let mut rm = u_alive;
                                    while rm != 0 {
                                        let d = rm.trailing_zeros() as usize;
                                        rm &= rm - 1;
                                        let ct98w = expand_ct98_with_wild(ct97, d);
                                        let eff_sh = if sh_rep == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };

                                        if l_len <= 2 {
                                            if let Some(pt1) = check_perm98_autokey_exact(&ct98w, d, &pi, clist13, s_ene, law, l_len, tts) {
                                                s1_ene_cnt[ti] += 1;
                                                let sc = lm_c.score_non_bc98(&pt1);
                                                let code = (((sh_i * 64 + lid) * 2 + (tts as usize)) * 16 + l_len) * 100 + d;
                                                s1_best[ti].consider(sc, (2, pi_idx, code), eff_sh, &pt1, || {
                                                    format!("A3_ak|perm={}|drop={}|sh={}|lid={}|tts={}|L={}", pi_idx, d, eff_sh, lid, tts as usize, l_len)
                                                });
                                            }
                                        }
                                        for &sh24 in sh_cands {
                                            let (_, ref clist24) = crib24_by_sh[sh24];
                                            if let Some(pt2) = check_perm98_autokey_exact(&ct98w, d, &pi, clist24, s_ene, law, l_len, tts) {
                                                s2_ak[ti] += 1;
                                                if s2_hits[ti].len() < 48 {
                                                    s2_hits[ti].push(format!(
                                                        "kind=A3_ak\tperm={}\tdrop={}\tshift={}\tlid={}\ttts={}\tL={}\tpt98={}",
                                                        pi_idx, d, sh24, lid, tts as usize, l_len, pt98_to_string(&pt2)
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 3) A4 Primary Sculpture/Tableau/K0 98-char Running Keys x 832 laws (both orders)
                    //    via `Slot98` u128 98-drop bit-parallel shift solver (68x speedup, 100% lossless)!
                    for (sh_i, &sh_rep) in [0usize, 2usize].iter().enumerate() {
                        let (_, ref clist13) = ene13_by_sh[sh_i];
                        let sh_cands: &[usize] = if sh_i == 0 { &[0, 1] } else { &[2] };

                        for wi in 0..n_rk_wins {
                            let kw = &rkw_c[wi * N98..(wi + 1) * N98];
                            for order in 0..2usize {
                                for mid in 0..32usize {
                                    let bd = &bd_c[mid];
                                    let sk_arr = &sk_c[mid];
                                    let mut slot = Slot98::new(ALL98_MASK);
                                    let mut alive = ALL98_MASK;

                                    for &(p_idx, pch) in clist13.iter() {
                                        let c_idx = pi[p_idx] as usize;
                                        let kb = (if order == 0 { kw[p_idx] } else { kw[c_idx] }) as usize;
                                        let s = sk_arr[kb];
                                        let r_lt = if c_idx > 0 {
                                            let b = bd[ct97[c_idx - 1] as usize][pch as usize];
                                            if b >= s { b - s } else { b + 26 - s }
                                        } else { 0 };
                                        let r_gt = if c_idx < N97 {
                                            let b = bd[ct97[c_idx] as usize][pch as usize];
                                            if b >= s { b - s } else { b + 26 - s }
                                        } else { 0 };
                                        if !slot.apply(c_idx, r_lt, r_gt, ALL98_MASK, &mut alive) {
                                            break;
                                        }
                                    }

                                    if alive == 0 { continue; }
                                    let mut rm = alive;
                                    while rm != 0 {
                                        let d = rm.trailing_zeros() as usize;
                                        rm &= rm - 1;
                                        let d_sh = slot.key_for_drop(d);
                                        let lid = mid * 26 + (d_sh as usize);
                                        let ct98w = expand_ct98_with_wild(ct97, d);
                                        let eff_sh = if sh_rep == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };

                                        s1_ene_cnt[ti] += 1;
                                        let mut pt = [255u8; N98];
                                        for idx in 0..N98 {
                                            let c_idx = pi[idx] as usize;
                                            let cb = ct98w[c_idx];
                                            if cb < 26 {
                                                let kb = if order == 0 { kw[idx] } else { kw[c_idx] };
                                                pt[idx] = d832_c[lid][cb as usize][kb as usize];
                                            }
                                        }
                                        for &(p_idx, pch) in clist13.iter() { pt[p_idx] = pch; }
                                        let sc = lm_c.score_non_bc98(&pt);
                                        let code = ((((wi * 2 + order) * 32 + mid) * 2 + sh_i) * 100) + d;
                                        s1_best[ti].consider(sc, (3, pi_idx, code), eff_sh, &pt, || {
                                            format!("A4_rk|perm={}|drop={}|sh={}|win={}|ord={}|lid={}", pi_idx, d, eff_sh, wi, order, lid)
                                        });

                                        for &sh24 in sh_cands {
                                            let (_, ref clist24) = crib24_by_sh[sh24];
                                            let mut bc_ok = true;
                                            for &(p_idx, pch) in clist24.iter().skip(13) {
                                                let c_idx = pi[p_idx] as usize;
                                                let cb = ct98w[c_idx];
                                                if cb == 255 { continue; }
                                                let kb = if order == 0 { kw[p_idx] } else { kw[c_idx] };
                                                let b = bd[cb as usize][pch as usize];
                                                let s = sk_arr[kb as usize];
                                                let di = if b >= s { b - s } else { b + 26 - s };
                                                if di != d_sh { bc_ok = false; break; }
                                            }
                                            if bc_ok {
                                                s2_rk[ti] += 1;
                                                if s2_hits[ti].len() < 48 {
                                                    let mut pt2 = pt;
                                                    for &(p_idx, pch) in clist24.iter() { pt2[p_idx] = pch; }
                                                    s2_hits[ti].push(format!(
                                                        "kind=A4_rk\tperm={}\tdrop={}\tshift={}\twin={}\tord={}\tlid={}\tpt98={}",
                                                        pi_idx, d, sh24, wi, order, lid, pt98_to_string(&pt2)
                                                    ));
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
            (s1_best, s1_ene_cnt, s2_mono, s2_per, s2_ak, s2_rk, s2_hits)
        }));
    }

    let mut f_s1 = vec![Stage1Best98::empty(); n_targets];
    let mut f_ene = vec![0u64; n_targets];
    let (mut fm, mut fp, mut fa, mut fr) = (vec![0u64; n_targets], vec![0u64; n_targets], vec![0u64; n_targets], vec![0u64; n_targets]);
    let mut f_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];

    for h in handles {
        let (b1, ce, cm, cp, ca, cr, hs) = h.join().unwrap();
        for ti in 0..n_targets {
            f_ene[ti] += ce[ti];
            fm[ti] += cm[ti]; fp[ti] += cp[ti]; fa[ti] += ca[ti]; fr[ti] += cr[ti];
            for s in hs[ti].iter() { if f_hits[ti].len() < 96 { f_hits[ti].push(s.clone()); } }
            f_s1[ti].merge(&b1[ti]);
        }
    }

    let mut f = File::create(&out_path).unwrap();
    writeln!(f, "ORACLE_PASS\t{}\tORACLE_TOTAL\t{}\tN_PERMS98\t{}\tN_RK98_WINS\t{}", orc_p, orc_t, n_perms, n_rk_wins).unwrap();
    for ti in 0..n_targets {
        writeln!(
            f,
            "TARGET\t{}\tS1_ENE_HITS\t{}\tS1_FOUND\t{}\tS1_SHIFT\t{}\tS1_SCORE\t{:.8}\tS1_DESC\t{}\tS1_PT98\t{}\tS2_MONO\t{}\tS2_PER\t{}\tS2_AK\t{}\tS2_RK\t{}",
            targets_arc[ti].name,
            f_ene[ti],
            if f_s1[ti].found { 1 } else { 0 },
            f_s1[ti].shift_id,
            f_s1[ti].score,
            if f_s1[ti].found { &f_s1[ti].desc } else { "NONE" },
            if f_s1[ti].found { &f_s1[ti].pt98_str } else { "NONE" },
            fm[ti], fp[ti], fa[ti], fr[ti]
        ).unwrap();
        for w in f_hits[ti].iter() {
            writeln!(f, "WITNESS\t{}\t{}", targets_arc[ti].name, w).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// SUBCOMMAND 2: eval-part-b (N=98 Single Columnar x Heterogeneous STD x KRYPTOS x All 294 Drops)
//   B1: w = 2..=11, Periodic p = 2..=10 (via Slot98 u128 98-drop bit-parallel DFS!)
//   B2: w = 2..=10, All 32 Heterogeneous PT/CT-Autokey laws L = 1..=10 x all 294 drops!
// ---------------------------------------------------------------------------
fn cmd_eval_part_b(args: &[String]) {
    let mut targets_tsv = String::new();
    let mut lm_path = String::new();
    let mut out_path = String::new();
    let mut max_w_per = 11usize;
    let mut max_w_ak = 10usize;
    let mut threads = 4usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--targets" => { i += 1; targets_tsv = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--max-w-per" => { i += 1; max_w_per = args[i].parse().unwrap(); }
            "--max-w-ak" => { i += 1; max_w_ak = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    threads = threads.min(4).max(1);

    let (orc_p, orc_t) = run_startup_n14_oracle();
    let targets = Arc::new(load_targets97(&targets_tsv));
    let n_targets = targets.len();
    let lm = Arc::new(load_lm(&lm_path));
    let (req_per, dec_per) = build_per_tables();
    let hetero_ak: Vec<(usize, AutokeyLaw)> = build_autokey_64()
        .into_iter()
        .enumerate()
        .filter(|(_, l)| l.is_hetero)
        .collect();
    assert_eq!(hetero_ak.len(), 32);

    // Build work units across (target_idx, kind_part) so 4 threads stay 100% balanced!
    // Work item:
    //   (0, ti, w, sh)     -> B1 Periodic (mid in 4..8 hetero!) via Slot98 u128!
    //   (1, ti, h_idx, sh) -> B2 Autokey u128 98-drop bit-parallel (!tts PT, !tts CT, tts CT) across w=2..=max_w_ak, L=1..=10!
    //   (2, ti, d, sh)     -> B2 Autokey tts PT (16 laws, L+1 26-bit chain masks across all 24 cribs)!
    let mut jobs: Vec<(u8, usize, usize, usize)> = Vec::new();
    for ti in 0..n_targets {
        for w in 2..=max_w_per {
            for sh in 0..3 { jobs.push((0, ti, w, sh)); }
        }
        for h_idx in 0..32 {
            for sh in 0..3 { jobs.push((1, ti, h_idx, sh)); }
        }
        for d in 0..N98 {
            for sh in 0..3 { jobs.push((2, ti, d, sh)); }
        }
    }

    let jobs_arc = Arc::new(jobs);
    let req_arc = Arc::new(req_per);
    let dec_arc = Arc::new(dec_per);
    let hak_arc = Arc::new(hetero_ak);
    let n_jobs = jobs_arc.len();
    let mut handles = Vec::new();

    for th in 0..threads {
        let jobs_c = Arc::clone(&jobs_arc);
        let targets_c = Arc::clone(&targets);
        let lm_c = Arc::clone(&lm);
        let req_c = Arc::clone(&req_arc);
        let dec_c = Arc::clone(&dec_arc);
        let hak_c = Arc::clone(&hak_arc);

        handles.push(thread::spawn(move || {
            let mut s1_best = vec![Stage1Best98::empty(); n_targets];
            let mut s1_ene = vec![0u64; n_targets];
            let mut s2_per = vec![0u64; n_targets];
            let mut s2_ak = vec![0u64; n_targets];
            let mut s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];
            let mut nodes = 0u64;

            for j_idx in (th..n_jobs).step_by(threads) {
                let (j_kind, ti, param_a, sh) = jobs_c[j_idx];
                let ct97 = &targets_c[ti].ct97;
                let (crib24_at, clist24) = build_crib98_array(sh, false);
                let (ene13_at, clist13) = build_crib98_array(sh, true);
                let s_ene = SHIFT_STARTS[sh].0;

                if j_kind == 0 {
                    // B1: Single Columnar w = param_a, Hetero Periodic mid in 4..8, p = 2..=10 via Slot98!
                    let w = param_a;
                    let q = N98 / w;
                    let rem = N98 % w;
                    let mut fwd_c24: Vec<Vec<(usize, u8)>> = vec![Vec::new(); w];
                    let mut fwd_e13: Vec<Vec<(usize, u8)>> = vec![Vec::new(); w];
                    for col in 0..w {
                        let clen = if col < rem { q + 1 } else { q };
                        for r in 0..clen {
                            let g = r * w + col;
                            if crib24_at[g] < 26 { fwd_c24[col].push((r, crib24_at[g])); }
                            if ene13_at[g] < 26 { fwd_e13[col].push((r, ene13_at[g])); }
                        }
                    }

                    for &is_inv in &[false, true] {
                        for order in 0..2usize {
                            for mid in 4..8usize {
                                let r_tbl = &req_c[mid];
                                for p_len in 2..=10usize {
                                    let mut pi_st = [0usize; 14];
                                    #[allow(clippy::too_many_arguments)]
                                    fn dfs_b1(
                                        rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                        is_inv: bool, order: usize, p_len: usize, mid: usize, sh: usize,
                                        crib_at: &[u8; N98], fwd_rows: &[Vec<(usize, u8)>],
                                        ct97: &[u8; N97], r_tbl: &[[u8; 26]; 26], dec_all: &[[[u8; 26]; 26]; 8],
                                        slots: [Slot98; 10], alive: u128, pi_st: &mut [usize; 14],
                                        nodes: &mut u64, out_cnt: &mut u64, out_hits: &mut Vec<String>,
                                    ) {
                                        if rk == w {
                                            let mut rm = alive;
                                            while rm != 0 {
                                                let d = rm.trailing_zeros() as usize;
                                                rm &= rm - 1;
                                                *out_cnt += 1;
                                                if out_hits.len() < 32 {
                                                    let ct98w = expand_ct98_with_wild(ct97, d);
                                                    let mut pt = [0u8; N98];
                                                    let mut o2 = 0usize;
                                                    for &col in &pi_st[0..w] {
                                                        let clen = if col < rem { q + 1 } else { q };
                                                        for r in 0..clen {
                                                            let g = r * w + col;
                                                            let s = o2 + r;
                                                            let (p_i, c_i) = if !is_inv { (g, s) } else { (s, g) };
                                                            let sl = if order == 0 { p_i % p_len } else { c_i % p_len };
                                                            let kv = slots[sl].key_for_drop(d);
                                                            pt[p_i] = if ct98w[c_i] < 26 { dec_all[mid][ct98w[c_i] as usize][kv as usize] } else if crib_at[p_i] < 26 { crib_at[p_i] } else { 0 };
                                                        }
                                                        o2 += clen;
                                                    }
                                                    let ps: Vec<String> = pi_st[0..w].iter().map(|x| x.to_string()).collect();
                                                    out_hits.push(format!(
                                                        "kind=B1_hetero_per\tw={}\tdir={}\tord={}\tdrop={}\tshift={}\tmid={}\tp={}\tpi={}\tpt98={}",
                                                        w, if is_inv { "inv" } else { "fwd" }, order, d, sh, mid, p_len, ps.join(","), pt98_to_string(&pt)
                                                    ));
                                                }
                                            }
                                            return;
                                        }
                                        for col in 0..w {
                                            if (used & (1 << col)) != 0 { continue; }
                                            *nodes += 1;
                                            let clen = if col < rem { q + 1 } else { q };
                                            let mut sl_n = slots;
                                            let mut al_n = alive;
                                            let mut ok = true;
                                            if !is_inv {
                                                for &(r, pch) in fwd_rows[col].iter() {
                                                    let p_i = r * w + col;
                                                    let c_i = off + r;
                                                    let sl = if order == 0 { p_i % p_len } else { c_i % p_len };
                                                    let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                    let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                    if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                }
                                            } else {
                                                for r in 0..clen {
                                                    let p_i = off + r;
                                                    let pch = crib_at[p_i];
                                                    if pch < 26 {
                                                        let c_i = r * w + col;
                                                        let sl = if order == 0 { p_i % p_len } else { c_i % p_len };
                                                        let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                        let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                        if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                    }
                                                }
                                            }
                                            if ok {
                                                pi_st[rk] = col;
                                                dfs_b1(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, order, p_len, mid, sh, crib_at, fwd_rows, ct97, r_tbl, dec_all, sl_n, al_n, pi_st, nodes, out_cnt, out_hits);
                                            }
                                        }
                                    }

                                    dfs_b1(
                                        0, w, q, rem, 0, 0, is_inv, order, p_len, mid, sh,
                                        &crib24_at, &fwd_c24, ct97, r_tbl, &dec_c,
                                        [Slot98::new(ALL98_MASK); 10], ALL98_MASK, &mut pi_st,
                                        &mut nodes, &mut s2_per[ti], &mut s2_hits[ti],
                                    );

                                    // Stage 1 holdout for w <= 7, p <= 3 (only sh in {0, 2})
                                    if w <= 7 && p_len <= 3 && (sh == 0 || sh == 2) {
                                        #[allow(clippy::too_many_arguments)]
                                        fn dfs_b1_s1(
                                            rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                            is_inv: bool, order: usize, p_len: usize, mid: usize, sh: usize,
                                            ene_at: &[u8; N98], fwd_rows: &[Vec<(usize, u8)>],
                                            ct97: &[u8; N97], r_tbl: &[[u8; 26]; 26], dec_all: &[[[u8; 26]; 26]; 8],
                                            lm: &LmTables, slots: [Slot98; 4], alive: u128, pi_st: &mut [usize; 14],
                                            ene_cnt: &mut u64, best: &mut Stage1Best98,
                                        ) {
                                            if rk == w {
                                                let mut rm = alive;
                                                while rm != 0 {
                                                    let d = rm.trailing_zeros() as usize;
                                                    rm &= rm - 1;
                                                    *ene_cnt += 1;
                                                    let ct98w = expand_ct98_with_wild(ct97, d);
                                                    let mut pt = [255u8; N98];
                                                    let mut o2 = 0usize;
                                                    for &col in &pi_st[0..w] {
                                                        let clen = if col < rem { q + 1 } else { q };
                                                        for r in 0..clen {
                                                            let g = r * w + col;
                                                            let s = o2 + r;
                                                            let (p_i, c_i) = if !is_inv { (g, s) } else { (s, g) };
                                                            let sl = if order == 0 { p_i % p_len } else { c_i % p_len };
                                                            let kv = slots[sl].key_for_drop(d);
                                                            if ct98w[c_i] < 26 {
                                                                pt[p_i] = dec_all[mid][ct98w[c_i] as usize][kv as usize];
                                                            } else if ene_at[p_i] < 26 {
                                                                pt[p_i] = ene_at[p_i];
                                                            }
                                                        }
                                                        o2 += clen;
                                                    }
                                                    let sc = lm.score_non_bc98(&pt);
                                                    let eff_sh = if sh == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };
                                                    let mut lex_pi = 0usize;
                                                    for &c in &pi_st[0..w] { lex_pi = lex_pi * 10 + c; }
                                                    let code = (((((w * 2 + (is_inv as usize)) * 2 + order) * 8 + mid) * 4 + p_len) * 100) + d;
                                                    best.consider(sc, (0, code, lex_pi), eff_sh, &pt, || {
                                                        format!("B1_per|w={}|inv={}|ord={}|mid={}|p={}|drop={}|sh={}", w, is_inv as usize, order, mid, p_len, d, eff_sh)
                                                    });
                                                }
                                                return;
                                            }
                                            for col in 0..w {
                                                if (used & (1 << col)) != 0 { continue; }
                                                let clen = if col < rem { q + 1 } else { q };
                                                let mut sl_n = slots;
                                                let mut al_n = alive;
                                                let mut ok = true;
                                                if !is_inv {
                                                    for &(r, pch) in fwd_rows[col].iter() {
                                                        let p_i = r * w + col;
                                                        let c_i = off + r;
                                                        let sl = if order == 0 { p_i % p_len } else { c_i % p_len };
                                                        let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                        let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                        if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                    }
                                                } else {
                                                    for r in 0..clen {
                                                        let p_i = off + r;
                                                        let pch = ene_at[p_i];
                                                        if pch < 26 {
                                                            let c_i = r * w + col;
                                                            let sl = if order == 0 { p_i % p_len } else { c_i % p_len };
                                                            let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                            let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                            if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                        }
                                                    }
                                                }
                                                if ok {
                                                    pi_st[rk] = col;
                                                    dfs_b1_s1(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, order, p_len, mid, sh, ene_at, fwd_rows, ct97, r_tbl, dec_all, lm, sl_n, al_n, pi_st, ene_cnt, best);
                                                }
                                            }
                                        }
                                        dfs_b1_s1(
                                            0, w, q, rem, 0, 0, is_inv, order, p_len, mid, sh,
                                            &ene13_at, &fwd_e13, ct97, r_tbl, &dec_c, &lm_c,
                                            [Slot98::new(ALL98_MASK); 4], ALL98_MASK, &mut pi_st,
                                            &mut s1_ene[ti], &mut s1_best[ti],
                                        );
                                    }
                                }
                            }
                        }
                    }
                } else if j_kind == 1 {
                    // B2 (u128 98-drop bit-parallel!): Single Columnar w = 2..=max_w_ak, L = 1..=10
                    // Covers:
                    //   - !tts && !law.is_ct (Sub_then_Trans PT-Autokey)
                    //   - !tts &&  law.is_ct (Sub_then_Trans CT-Autokey)
                    //   -  tts &&  law.is_ct (Trans_then_Sub CT-Autokey)
                    let (lid, ref law) = hak_c[param_a];
                    let s_bc = SHIFT_STARTS[sh].1;
                    let tts_modes: &[bool] = if law.is_ct { &[false, true] } else { &[false] };

                    for l_len in 1..=10usize {
                        let mut exp_m_st_pt = [255u8; N98];
                        let mut single_eq_masks = [[0u128; 26]; N98];
                        let mut ts_ct_masks = [[ALL98_MASK; 26]; N98];

                        if !law.is_ct {
                            for off in l_len..13 {
                                exp_m_st_pt[s_ene + off] = law.enc_fb[ENE_PT[off] as usize][ENE_PT[off - l_len] as usize];
                            }
                            for off in l_len..11 {
                                exp_m_st_pt[s_bc + off] = law.enc_fb[BC_PT[off] as usize][BC_PT[off - l_len] as usize];
                            }
                            for c_i in 0..N98 {
                                for exp in 0..26u8 {
                                    single_eq_masks[c_i][exp as usize] = u128_single_eq_mask(ct97, N98, c_i, exp, ALL98_MASK);
                                }
                            }
                        } else {
                            for c_i in l_len..N98 {
                                for pch in 0..26u8 {
                                    ts_ct_masks[c_i][pch as usize] = u128_ts_ct_mask(ct97, N98, c_i, c_i - l_len, pch, law, ALL98_MASK);
                                }
                            }
                        }

                        for w in 2..=max_w_ak {
                            let q = N98 / w;
                            let rem = N98 % w;
                            for &is_inv in &[false, true] {
                                for &tts in tts_modes {
                                    let mut pi_col = [0usize; 14];
                                    let mut map_p2c = [255u8; N98];

                                    #[allow(clippy::too_many_arguments)]
                                    fn dfs_b2_u128(
                                        rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                        is_inv: bool, tts: bool, sh: usize, s_ene: usize, lid: usize, l_len: usize,
                                        law: &AutokeyLaw, ct97: &[u8; N97], crib_at: &[u8; N98], clist24: &[(usize, u8)],
                                        exp_m_st_pt: &[u8; N98], single_eq_masks: &[[u128; 26]; N98], ts_ct_masks: &[[u128; 26]; N98],
                                        alive: u128, map_p2c: &mut [u8; N98], pi_col: &mut [usize; 14],
                                        nodes: &mut u64, out_cnt: &mut u64, out_hits: &mut Vec<String>,
                                    ) {
                                        if rk == w {
                                            let mut rm = alive;
                                            while rm != 0 {
                                                let d = rm.trailing_zeros() as usize;
                                                rm &= rm - 1;
                                                let ct98w = expand_ct98_with_wild(ct97, d);
                                                if let Some(pt) = check_perm98_autokey_exact(&ct98w, d, map_p2c, clist24, s_ene, law, l_len, tts) {
                                                    *out_cnt += 1;
                                                    if out_hits.len() < 32 {
                                                        let ps: Vec<String> = pi_col[0..w].iter().map(|x| x.to_string()).collect();
                                                        out_hits.push(format!(
                                                            "kind=B2_hetero_ak\tw={}\tdir={}\ttts={}\tdrop={}\tshift={}\tlid={}\tL={}\tpi={}\tpt98={}",
                                                            w, if is_inv { "inv" } else { "fwd" }, tts as usize, d, sh, lid, l_len, ps.join(","), pt98_to_string(&pt)
                                                        ));
                                                    }
                                                }
                                            }
                                            return;
                                        }
                                        for col in 0..w {
                                            if (used & (1 << col)) != 0 { continue; }
                                            *nodes += 1;
                                            let clen = if col < rem { q + 1 } else { q };
                                            let mut al_n = alive;
                                            for r in 0..clen {
                                                let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                                map_p2c[p_i] = c_i as u8;
                                            }
                                            for r in 0..clen {
                                                let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                                let pch = crib_at[p_i];
                                                if !tts {
                                                    if !law.is_ct {
                                                        let exp = exp_m_st_pt[p_i];
                                                        if exp < 26 {
                                                            al_n &= single_eq_masks[c_i][exp as usize];
                                                            if al_n == 0 { break; }
                                                        }
                                                    } else {
                                                        if pch < 26 && p_i >= l_len {
                                                            let c_fb = map_p2c[p_i - l_len];
                                                            if c_fb < 98 {
                                                                al_n &= u128_pair_st_ct_mask(ct97, N98, c_i, c_fb as usize, pch, law, ALL98_MASK);
                                                                if al_n == 0 { break; }
                                                            }
                                                        }
                                                        if p_i + l_len < N98 && crib_at[p_i + l_len] < 26 {
                                                            let c_nx = map_p2c[p_i + l_len];
                                                            if c_nx < 98 {
                                                                al_n &= u128_pair_st_ct_mask(ct97, N98, c_nx as usize, c_i, crib_at[p_i + l_len], law, ALL98_MASK);
                                                                if al_n == 0 { break; }
                                                            }
                                                        }
                                                    }
                                                } else if pch < 26 {
                                                    al_n &= ts_ct_masks[c_i][pch as usize];
                                                    if al_n == 0 { break; }
                                                }
                                            }
                                            if al_n != 0 {
                                                pi_col[rk] = col;
                                                dfs_b2_u128(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, tts, sh, s_ene, lid, l_len, law, ct97, crib_at, clist24, exp_m_st_pt, single_eq_masks, ts_ct_masks, al_n, map_p2c, pi_col, nodes, out_cnt, out_hits);
                                            }
                                            for r in 0..clen {
                                                let p_i = if !is_inv { r * w + col } else { off + r };
                                                map_p2c[p_i] = 255;
                                            }
                                        }
                                    }

                                    dfs_b2_u128(
                                        0, w, q, rem, 0, 0, is_inv, tts, sh, s_ene, lid, l_len,
                                        law, ct97, &crib24_at, &clist24, &exp_m_st_pt, &single_eq_masks, &ts_ct_masks,
                                        ALL98_MASK, &mut map_p2c, &mut pi_col, &mut nodes, &mut s2_ak[ti], &mut s2_hits[ti],
                                    );

                                    // Stage 1 holdout on w <= 6, L <= 2 (sh in {0, 2})
                                    if w <= 6 && l_len <= 2 && (sh == 0 || sh == 2) {
                                        #[allow(clippy::too_many_arguments)]
                                        fn dfs_b2_u128_s1(
                                            rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                            is_inv: bool, tts: bool, sh: usize, s_ene: usize, lid: usize, l_len: usize,
                                            law: &AutokeyLaw, ct97: &[u8; N97], ene_at: &[u8; N98], clist13: &[(usize, u8)],
                                            exp_m_st_pt: &[u8; N98], single_eq_masks: &[[u128; 26]; N98], ts_ct_masks: &[[u128; 26]; N98],
                                            lm: &LmTables, alive: u128, map_p2c: &mut [u8; N98], pi_col: &mut [usize; 14],
                                            ene_cnt: &mut u64, best: &mut Stage1Best98,
                                        ) {
                                            if rk == w {
                                                let mut rm = alive;
                                                while rm != 0 {
                                                    let d = rm.trailing_zeros() as usize;
                                                    rm &= rm - 1;
                                                    let ct98w = expand_ct98_with_wild(ct97, d);
                                                    if let Some(pt) = check_perm98_autokey_exact(&ct98w, d, map_p2c, clist13, s_ene, law, l_len, tts) {
                                                        *ene_cnt += 1;
                                                        let sc = lm.score_non_bc98(&pt);
                                                        let eff_sh = if sh == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };
                                                        let mut lex_pi = 0usize;
                                                        for &c in &pi_col[0..w] { lex_pi = lex_pi * 10 + c; }
                                                        let code = (((((w * 2 + (is_inv as usize)) * 2 + (tts as usize)) * 64 + lid) * 4 + l_len) * 100) + d;
                                                        best.consider(sc, (1, code, lex_pi), eff_sh, &pt, || {
                                                            format!("B2_ak|w={}|inv={}|tts={}|lid={}|L={}|drop={}|sh={}", w, is_inv as usize, tts as usize, lid, l_len, d, eff_sh)
                                                        });
                                                    }
                                                }
                                                return;
                                            }
                                            for col in 0..w {
                                                if (used & (1 << col)) != 0 { continue; }
                                                let clen = if col < rem { q + 1 } else { q };
                                                let mut al_n = alive;
                                                for r in 0..clen {
                                                    let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                                    map_p2c[p_i] = c_i as u8;
                                                }
                                                for r in 0..clen {
                                                    let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                                    let pch = ene_at[p_i];
                                                    if !tts {
                                                        if !law.is_ct {
                                                            if pch < 26 && p_i >= s_ene + l_len {
                                                                al_n &= single_eq_masks[c_i][exp_m_st_pt[p_i] as usize];
                                                                if al_n == 0 { break; }
                                                            }
                                                        } else {
                                                            if pch < 26 && p_i >= l_len {
                                                                let c_fb = map_p2c[p_i - l_len];
                                                                if c_fb < 98 {
                                                                    al_n &= u128_pair_st_ct_mask(ct97, N98, c_i, c_fb as usize, pch, law, ALL98_MASK);
                                                                    if al_n == 0 { break; }
                                                                }
                                                            }
                                                            if p_i + l_len < N98 && ene_at[p_i + l_len] < 26 {
                                                                let c_nx = map_p2c[p_i + l_len];
                                                                if c_nx < 98 {
                                                                    al_n &= u128_pair_st_ct_mask(ct97, N98, c_nx as usize, c_i, ene_at[p_i + l_len], law, ALL98_MASK);
                                                                    if al_n == 0 { break; }
                                                                }
                                                            }
                                                        }
                                                    } else if pch < 26 {
                                                        al_n &= ts_ct_masks[c_i][pch as usize];
                                                        if al_n == 0 { break; }
                                                    }
                                                }
                                                if al_n != 0 {
                                                    pi_col[rk] = col;
                                                    dfs_b2_u128_s1(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, tts, sh, s_ene, lid, l_len, law, ct97, ene_at, clist13, exp_m_st_pt, single_eq_masks, ts_ct_masks, lm, al_n, map_p2c, pi_col, ene_cnt, best);
                                                }
                                                for r in 0..clen {
                                                    let p_i = if !is_inv { r * w + col } else { off + r };
                                                    map_p2c[p_i] = 255;
                                                }
                                            }
                                        }
                                        dfs_b2_u128_s1(
                                            0, w, q, rem, 0, 0, is_inv, tts, sh, s_ene, lid, l_len,
                                            law, ct97, &ene13_at, &clist13, &exp_m_st_pt, &single_eq_masks, &ts_ct_masks,
                                            &lm_c, ALL98_MASK, &mut map_p2c, &mut pi_col, &mut s1_ene[ti], &mut s1_best[ti],
                                        );
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // j_kind == 2: B2 Trans_then_Sub PT-Autokey (tts == true && !law.is_ct, 16 hetero laws)
                    // Precomputes L + 1 independent 26-bit chain masks `ts_pt_mask[j][pch]` so ALL 24 cribs prune immediately!
                    let d = param_a;
                    let ct98w = expand_ct98_with_wild(ct97, d);

                    for &(lid, ref law) in hak_c.iter() {
                        if law.is_ct { continue; }
                        for l_len in 1..=10usize {
                            let r_d = d % l_len;
                            let mut ts_pt_mask = [[0u32; 26]; N98];
                            for r in 0..l_len {
                                let lim = if r == r_d { d } else { N98 };
                                for kv in 0..26usize {
                                    let mut j = r;
                                    if j < lim {
                                        let mut mc = law.dec_k[ct98w[j] as usize][kv];
                                        ts_pt_mask[j][mc as usize] |= 1u32 << kv;
                                        j += l_len;
                                        while j < lim {
                                            mc = law.dec_fb[ct98w[j] as usize][mc as usize];
                                            ts_pt_mask[j][mc as usize] |= 1u32 << kv;
                                            j += l_len;
                                        }
                                    }
                                }
                            }
                            for md in 0..26u8 {
                                let mut j = d;
                                let mut mc = md;
                                ts_pt_mask[j][mc as usize] |= 1u32 << (md as usize);
                                j += l_len;
                                while j < N98 {
                                    mc = law.dec_fb[ct98w[j] as usize][mc as usize];
                                    ts_pt_mask[j][mc as usize] |= 1u32 << (md as usize);
                                    j += l_len;
                                }
                            }

                            for w in 2..=max_w_ak {
                                let q = N98 / w;
                                let rem = N98 % w;
                                for &is_inv in &[false, true] {
                                    let mut pi_col = [0usize; 14];
                                    let mut map_p2c = [255u8; N98];
                                    let vm_init = [(1u32 << 26) - 1; 11];

                                    #[allow(clippy::too_many_arguments)]
                                    fn dfs_b2_tspt(
                                        rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                        is_inv: bool, d: usize, sh: usize, s_ene: usize, lid: usize, l_len: usize, r_d: usize,
                                        law: &AutokeyLaw, crib_at: &[u8; N98], clist24: &[(usize, u8)],
                                        ct98w: &[u8; N98], ts_pt_mask: &[[u32; 26]; N98],
                                        v_masks: [u32; 11], map_p2c: &mut [u8; N98], pi_col: &mut [usize; 14],
                                        nodes: &mut u64, out_cnt: &mut u64, out_hits: &mut Vec<String>,
                                    ) {
                                        if rk == w {
                                            if let Some(pt) = check_perm98_autokey_exact(ct98w, d, map_p2c, clist24, s_ene, law, l_len, true) {
                                                *out_cnt += 1;
                                                if out_hits.len() < 32 {
                                                    let ps: Vec<String> = pi_col[0..w].iter().map(|x| x.to_string()).collect();
                                                    out_hits.push(format!(
                                                        "kind=B2_hetero_ak\tw={}\tdir={}\ttts=1\tdrop={}\tshift={}\tlid={}\tL={}\tpi={}\tpt98={}",
                                                        w, if is_inv { "inv" } else { "fwd" }, d, sh, lid, l_len, ps.join(","), pt98_to_string(&pt)
                                                    ));
                                                }
                                            }
                                            return;
                                        }
                                        for col in 0..w {
                                            if (used & (1 << col)) != 0 { continue; }
                                            *nodes += 1;
                                            let clen = if col < rem { q + 1 } else { q };
                                            let mut vm = v_masks;
                                            let mut ok = true;
                                            for r in 0..clen {
                                                let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                                map_p2c[p_i] = c_i as u8;
                                                let pch = crib_at[p_i];
                                                if pch < 26 {
                                                    let res = c_i % l_len;
                                                    let vid = if res == r_d && c_i >= d { l_len } else { res };
                                                    vm[vid] &= ts_pt_mask[c_i][pch as usize];
                                                    if vm[vid] == 0 { ok = false; break; }
                                                }
                                            }
                                            if ok {
                                                pi_col[rk] = col;
                                                dfs_b2_tspt(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, d, sh, s_ene, lid, l_len, r_d, law, crib_at, clist24, ct98w, ts_pt_mask, vm, map_p2c, pi_col, nodes, out_cnt, out_hits);
                                            }
                                            for r in 0..clen {
                                                let p_i = if !is_inv { r * w + col } else { off + r };
                                                map_p2c[p_i] = 255;
                                            }
                                        }
                                    }

                                    dfs_b2_tspt(
                                        0, w, q, rem, 0, 0, is_inv, d, sh, s_ene, lid, l_len, r_d,
                                        law, &crib24_at, &clist24, &ct98w, &ts_pt_mask,
                                        vm_init, &mut map_p2c, &mut pi_col, &mut nodes, &mut s2_ak[ti], &mut s2_hits[ti],
                                    );

                                    if w <= 6 && l_len <= 2 && (sh == 0 || sh == 2) {
                                        #[allow(clippy::too_many_arguments)]
                                        fn dfs_b2_tspt_s1(
                                            rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                            is_inv: bool, d: usize, sh: usize, s_ene: usize, lid: usize, l_len: usize, r_d: usize,
                                            law: &AutokeyLaw, ene_at: &[u8; N98], clist13: &[(usize, u8)],
                                            ct98w: &[u8; N98], ts_pt_mask: &[[u32; 26]; N98], lm: &LmTables,
                                            v_masks: [u32; 11], map_p2c: &mut [u8; N98], pi_col: &mut [usize; 14],
                                            ene_cnt: &mut u64, best: &mut Stage1Best98,
                                        ) {
                                            if rk == w {
                                                if let Some(pt) = check_perm98_autokey_exact(ct98w, d, map_p2c, clist13, s_ene, law, l_len, true) {
                                                    *ene_cnt += 1;
                                                    let sc = lm.score_non_bc98(&pt);
                                                    let eff_sh = if sh == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };
                                                    let mut lex_pi = 0usize;
                                                    for &c in &pi_col[0..w] { lex_pi = lex_pi * 10 + c; }
                                                    let code = (((((w * 2 + (is_inv as usize)) * 2 + 1) * 64 + lid) * 4 + l_len) * 100) + d;
                                                    best.consider(sc, (1, code, lex_pi), eff_sh, &pt, || {
                                                        format!("B2_ak|w={}|inv={}|tts=1|lid={}|L={}|drop={}|sh={}", w, is_inv as usize, lid, l_len, d, eff_sh)
                                                    });
                                                }
                                                return;
                                            }
                                            for col in 0..w {
                                                if (used & (1 << col)) != 0 { continue; }
                                                let clen = if col < rem { q + 1 } else { q };
                                                let mut vm = v_masks;
                                                let mut ok = true;
                                                for r in 0..clen {
                                                    let (p_i, c_i) = if !is_inv { (r * w + col, off + r) } else { (off + r, r * w + col) };
                                                    map_p2c[p_i] = c_i as u8;
                                                    let pch = ene_at[p_i];
                                                    if pch < 26 {
                                                        let res = c_i % l_len;
                                                        let vid = if res == r_d && c_i >= d { l_len } else { res };
                                                        vm[vid] &= ts_pt_mask[c_i][pch as usize];
                                                        if vm[vid] == 0 { ok = false; break; }
                                                    }
                                                }
                                                if ok {
                                                    pi_col[rk] = col;
                                                    dfs_b2_tspt_s1(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, d, sh, s_ene, lid, l_len, r_d, law, ene_at, clist13, ct98w, ts_pt_mask, lm, vm, map_p2c, pi_col, ene_cnt, best);
                                                }
                                                for r in 0..clen {
                                                    let p_i = if !is_inv { r * w + col } else { off + r };
                                                    map_p2c[p_i] = 255;
                                                }
                                            }
                                        }
                                        dfs_b2_tspt_s1(
                                            0, w, q, rem, 0, 0, is_inv, d, sh, s_ene, lid, l_len, r_d,
                                            law, &ene13_at, &clist13, &ct98w, &ts_pt_mask, &lm_c,
                                            vm_init, &mut map_p2c, &mut pi_col, &mut s1_ene[ti], &mut s1_best[ti],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (s1_best, s1_ene, s2_per, s2_ak, s2_hits, nodes)
        }));
    }

    let mut f_s1 = vec![Stage1Best98::empty(); n_targets];
    let mut f_ene = vec![0u64; n_targets];
    let (mut fp, mut fa) = (vec![0u64; n_targets], vec![0u64; n_targets]);
    let mut f_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];
    let mut tot_nodes = 0u64;

    for h in handles {
        let (b1, ce, cp, ca, hs, nd) = h.join().unwrap();
        tot_nodes += nd;
        for ti in 0..n_targets {
            f_ene[ti] += ce[ti]; fp[ti] += cp[ti]; fa[ti] += ca[ti];
            for s in hs[ti].iter() { if f_hits[ti].len() < 64 { f_hits[ti].push(s.clone()); } }
            f_s1[ti].merge(&b1[ti]);
        }
    }

    let mut f = File::create(&out_path).unwrap();
    writeln!(f, "ORACLE_PASS\t{}\tORACLE_TOTAL\t{}\tMAX_W_PER\t{}\tMAX_W_AK\t{}\tNODES\t{}", orc_p, orc_t, max_w_per, max_w_ak, tot_nodes).unwrap();
    for ti in 0..n_targets {
        writeln!(
            f,
            "TARGET\t{}\tS1_ENE_HITS\t{}\tS1_FOUND\t{}\tS1_SHIFT\t{}\tS1_SCORE\t{:.8}\tS1_DESC\t{}\tS1_PT98\t{}\tS2_PER\t{}\tS2_AK\t{}",
            targets[ti].name,
            f_ene[ti],
            if f_s1[ti].found { 1 } else { 0 },
            f_s1[ti].shift_id,
            f_s1[ti].score,
            if f_s1[ti].found { &f_s1[ti].desc } else { "NONE" },
            if f_s1[ti].found { &f_s1[ti].pt98_str } else { "NONE" },
            fp[ti], fa[ti]
        ).unwrap();
        for w in f_hits[ti].iter() {
            writeln!(f, "WITNESS\t{}\t{}", targets[ti].name, w).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// SUBCOMMAND 3: eval-part-c (N=98 Double Columnar incl. Exact 14x7 Rectangle 7x7 x All 294 Drops!)
//   Covers ALL 8 width pairs: (6,6), (6,7), (7,6), (6,8), (8,6), (7,7), (7,8), (8,7)
//   across all 4 directions, all 3 substitution layers, all 8 Homo/Hetero modes, p = 2..=max_p
//   using `Slot98` u128 98-drop bit-parallel branch-and-bound!
//   Note on canonical pairing without double-counting equal widths:
//     - Outer w1 = 6 (720 perms x 2 dirs = 1,440 taus):
//         * w2 = 6: patterns 0..3 ONLY (since w1 == w2, patterns 3..6 are identical to 0..3!)
//         * w2 = 7: ALL 6 patterns (0..3 covers (6,7); 3..6 covers (7,6)!)
//         * w2 = 8: ALL 6 patterns (0..3 covers (6,8); 3..6 covers (8,6)!)
//     - Outer w1 = 7 (5,040 perms x 2 dirs = 10,080 taus):
//         * w2 = 7: patterns 0..3 ONLY (`98 = 7 * 14` EXACT ZERO-REMAINDER RECTANGLE IN BOTH STAGES!)
//         * w2 = 8: ALL 6 patterns (0..3 covers (7,8); 3..6 covers (8,7)!)
// ---------------------------------------------------------------------------
fn gen_all_col_taus98(w1: usize) -> Vec<(String, [usize; N98], [usize; N98])> {
    let mut perms: Vec<Vec<usize>> = Vec::new();
    fn gp(w: usize, cur: &mut Vec<usize>, used: u32, out: &mut Vec<Vec<usize>>) {
        if cur.len() == w { out.push(cur.clone()); return; }
        for c in 0..w {
            if (used & (1 << c)) == 0 {
                cur.push(c);
                gp(w, cur, used | (1 << c), out);
                cur.pop();
            }
        }
    }
    gp(w1, &mut Vec::new(), 0, &mut perms);

    let q = N98 / w1;
    let rem = N98 % w1;
    let mut out = Vec::with_capacity(perms.len() * 2);
    for pi in perms {
        let ps: Vec<String> = pi.iter().map(|x| x.to_string()).collect();
        let p_lbl = ps.join(",");
        for &is_inv in &[false, true] {
            let mut mp = [0usize; N98];
            let mut inv = [0usize; N98];
            let mut off = 0usize;
            for &col in pi.iter() {
                let clen = if col < rem { q + 1 } else { q };
                for r in 0..clen {
                    let g = r * w1 + col;
                    let s = off + r;
                    if !is_inv { mp[g] = s; } else { mp[s] = g; }
                }
                off += clen;
            }
            for u in 0..N98 { inv[mp[u]] = u; }
            let d_s = if is_inv { "inv" } else { "fwd" };
            out.push((format!("w{}_{}_{}", w1, d_s, p_lbl), mp, inv));
        }
    }
    out
}

fn cmd_eval_part_c(args: &[String]) {
    let mut targets_tsv = String::new();
    let mut lm_path = String::new();
    let mut out_path = String::new();
    let mut max_p = 9usize;
    let mut max_w2_for_7 = 8usize;
    let mut threads = 4usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--targets" => { i += 1; targets_tsv = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--max-p" => { i += 1; max_p = args[i].parse().unwrap(); }
            "--max-w2-7" => { i += 1; max_w2_for_7 = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    threads = threads.min(4).max(1);

    let t_orc = Instant::now();
    let (orc_p, orc_t) = run_startup_n14_oracle();
    let orc_ms = t_orc.elapsed().as_millis();

    let targets = Arc::new(load_targets97(&targets_tsv));
    let n_targets = targets.len();
    let lm = Arc::new(load_lm(&lm_path));
    let (req_per, dec_per) = build_per_tables();

    // Build combined outer tau list: (tau_id, w1, label, mp, inv, allowed_w2_and_pat_limit)
    let mut all_taus: Vec<(usize, String, [usize; N98], [usize; N98])> = Vec::new();
    for (lbl, mp, inv) in gen_all_col_taus98(6) {
        all_taus.push((6, lbl, mp, inv));
    }
    for (lbl, mp, inv) in gen_all_col_taus98(7) {
        all_taus.push((7, lbl, mp, inv));
    }

    let n_taus = all_taus.len();
    let taus_arc = Arc::new(all_taus);
    let req_arc = Arc::new(req_per);
    let dec_arc = Arc::new(dec_per);

    let mut handles = Vec::new();
    for th in 0..threads {
        let taus_c = Arc::clone(&taus_arc);
        let targets_c = Arc::clone(&targets);
        let lm_c = Arc::clone(&lm);
        let req_c = Arc::clone(&req_arc);
        let dec_c = Arc::clone(&dec_arc);

        handles.push(thread::spawn(move || {
            let mut s1_best = vec![Stage1Best98::empty(); n_targets];
            let mut s1_ene = vec![0u64; n_targets];
            let mut s2_cnt = vec![0u64; n_targets];
            let mut s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];
            let mut nodes = 0u64;

            let crib24_by_sh = [
                build_crib98_array(0, false).0,
                build_crib98_array(1, false).0,
                build_crib98_array(2, false).0,
            ];
            let ene13_by_sh = [
                build_crib98_array(0, true).0,
                build_crib98_array(2, true).0,
            ];

            for tau_i in (th..n_taus).step_by(threads) {
                let (w1, ref t_lbl, ref tau, ref tau_inv) = taus_c[tau_i];
                let w2_end = if w1 == 6 { 8 } else { max_w2_for_7 };

                for w2 in w1..=w2_end {
                    let q = N98 / w2;
                    let rem = N98 % w2;
                    let n_pats = if w1 == w2 { 3usize } else { 6usize };

                    for pattern in 0..n_pats {
                        for (dir_i, &is_inv) in [false, true].iter().enumerate() {
                            // Precompute fwd crib rows for each shift sh=0..3!
                            let mut fwd_c24: [Vec<Vec<(usize, usize, u8)>>; 3] = [
                                vec![Vec::new(); w2],
                                vec![Vec::new(); w2],
                                vec![Vec::new(); w2],
                            ];
                            let mut fwd_e13: [Vec<Vec<(usize, usize, u8)>>; 2] = [
                                vec![Vec::new(); w2],
                                vec![Vec::new(); w2],
                            ];
                            if !is_inv {
                                for col in 0..w2 {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let a = r * w2 + col;
                                        let p_idx = if pattern < 3 { tau_inv[a] } else { a };
                                        for sh in 0..3 {
                                            let pch = crib24_by_sh[sh][p_idx];
                                            if pch < 26 { fwd_c24[sh][col].push((r, p_idx, pch)); }
                                        }
                                        for sh_e in 0..2 {
                                            let pch = ene13_by_sh[sh_e][p_idx];
                                            if pch < 26 { fwd_e13[sh_e][col].push((r, p_idx, pch)); }
                                        }
                                    }
                                }
                            }

                            for ti in 0..n_targets {
                                let ct97 = &targets_c[ti].ct97;

                                // Stage 2 exact 24-crib across sh=0..3, p=2..=max_p, mid=0..8 (all 98 drops in parallel!)
                                for sh in 0..3usize {
                                    let c24_at = &crib24_by_sh[sh];
                                    let fw_rows = &fwd_c24[sh];

                                    for p_len in 2..=max_p {
                                        for mid in 0..8usize {
                                            let r_tbl = &req_c[mid];
                                            let mut pi_st = [0usize; 10];

                                            #[allow(clippy::too_many_arguments)]
                                            fn dfs_c_s2(
                                                rk: usize, w2: usize, q: usize, rem: usize, off: usize, used: u32,
                                                is_inv: bool, pattern: usize, p_len: usize, mid: usize, sh: usize,
                                                t_lbl: &str, tau: &[usize; N98], tau_inv: &[usize; N98],
                                                c24_at: &[u8; N98], fw_rows: &[Vec<(usize, usize, u8)>],
                                                ct97: &[u8; N97], r_tbl: &[[u8; 26]; 26], dec_all: &[[[u8; 26]; 26]; 8],
                                                slots: [Slot98; 10], alive: u128, pi_st: &mut [usize; 10],
                                                nodes: &mut u64, out_cnt: &mut u64, out_hits: &mut Vec<String>,
                                            ) {
                                                if rk == w2 {
                                                    let mut rm = alive;
                                                    while rm != 0 {
                                                        let d = rm.trailing_zeros() as usize;
                                                        rm &= rm - 1;
                                                        *out_cnt += 1;
                                                        if out_hits.len() < 32 {
                                                            let ct98w = expand_ct98_with_wild(ct97, d);
                                                            let mut pt = [0u8; N98];
                                                            let mut o2 = 0usize;
                                                            for &col in &pi_st[0..w2] {
                                                                let clen = if col < rem { q + 1 } else { q };
                                                                for r in 0..clen {
                                                                    let g = r * w2 + col;
                                                                    let s = o2 + r;
                                                                    let (a, b) = if !is_inv { (g, s) } else { (s, g) };
                                                                    let (p_i, c_i, sl) = match pattern {
                                                                        0 => { let p = tau_inv[a]; (p, b, p % p_len) }
                                                                        1 => { let p = tau_inv[a]; (p, b, a % p_len) }
                                                                        2 => { let p = tau_inv[a]; (p, b, b % p_len) }
                                                                        3 => { let c = tau[b]; (a, c, a % p_len) }
                                                                        4 => { let c = tau[b]; (a, c, b % p_len) }
                                                                        5 => { let c = tau[b]; (a, c, c % p_len) }
                                                                        _ => unreachable!(),
                                                                    };
                                                                    let kv = slots[sl].key_for_drop(d);
                                                                    pt[p_i] = if ct98w[c_i] < 26 { dec_all[mid][ct98w[c_i] as usize][kv as usize] } else if c24_at[p_i] < 26 { c24_at[p_i] } else { 0 };
                                                                }
                                                                o2 += clen;
                                                            }
                                                            let ps: Vec<String> = pi_st[0..w2].iter().map(|x| x.to_string()).collect();
                                                            out_hits.push(format!(
                                                                "kind=C_dbl_col\tpattern={}\ttau1={}\tw2={}\tdir2={}\tpi2={}\tdrop={}\tshift={}\tmid={}\tp={}\tpt98={}",
                                                                PATTERN_NAMES[pattern], t_lbl, w2, if is_inv { "inv" } else { "fwd" }, ps.join(","), d, sh, mid, p_len, pt98_to_string(&pt)
                                                            ));
                                                        }
                                                    }
                                                    return;
                                                }
                                                for col in 0..w2 {
                                                    if (used & (1 << col)) != 0 { continue; }
                                                    *nodes += 1;
                                                    let clen = if col < rem { q + 1 } else { q };
                                                    let mut sl_n = slots;
                                                    let mut al_n = alive;
                                                    let mut ok = true;
                                                    if !is_inv {
                                                        for &(r, p_i, pch) in fw_rows[col].iter() {
                                                            let a = r * w2 + col;
                                                            let b = off + r;
                                                            let (c_i, sl) = match pattern {
                                                                0 => (b, p_i % p_len),
                                                                1 => (b, a % p_len),
                                                                2 => (b, b % p_len),
                                                                3 => (tau[b], a % p_len),
                                                                4 => (tau[b], b % p_len),
                                                                5 => { let c = tau[b]; (c, c % p_len) }
                                                                _ => unreachable!(),
                                                            };
                                                            let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                            let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                            if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                        }
                                                    } else {
                                                        for r in 0..clen {
                                                            let a = off + r;
                                                            let p_i = if pattern < 3 { tau_inv[a] } else { a };
                                                            let pch = c24_at[p_i];
                                                            if pch < 26 {
                                                                let b = r * w2 + col;
                                                                let (c_i, sl) = match pattern {
                                                                    0 => (b, p_i % p_len),
                                                                    1 => (b, a % p_len),
                                                                    2 => (b, b % p_len),
                                                                    3 => (tau[b], a % p_len),
                                                                    4 => (tau[b], b % p_len),
                                                                    5 => { let c = tau[b]; (c, c % p_len) }
                                                                    _ => unreachable!(),
                                                                };
                                                                let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                                let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                                if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                            }
                                                        }
                                                    }
                                                    if ok {
                                                        pi_st[rk] = col;
                                                        dfs_c_s2(rk + 1, w2, q, rem, off + clen, used | (1 << col), is_inv, pattern, p_len, mid, sh, t_lbl, tau, tau_inv, c24_at, fw_rows, ct97, r_tbl, dec_all, sl_n, al_n, pi_st, nodes, out_cnt, out_hits);
                                                    }
                                                }
                                            }

                                            dfs_c_s2(
                                                0, w2, q, rem, 0, 0, is_inv, pattern, p_len, mid, sh,
                                                t_lbl, tau, tau_inv, c24_at, fw_rows, ct97, r_tbl, &dec_c,
                                                [Slot98::new(ALL98_MASK); 10], ALL98_MASK, &mut pi_st,
                                                &mut nodes, &mut s2_cnt[ti], &mut s2_hits[ti],
                                            );
                                        }
                                    }
                                }

                                // Stage 1 holdout (`EASTNORTHEAST` 13 chars ONLY -> blind `BERLINCLOCK`) on (6,6) and exact rectangle (7,7), p = 2
                                if w1 == w2 && p_max_s1_ok(max_p) {
                                    for sh_e in 0..2usize {
                                        let sh_rep = if sh_e == 0 { 0 } else { 2 };
                                        let e13_at = &ene13_by_sh[sh_e];
                                        let fw_e = &fwd_e13[sh_e];
                                        let p_len = 2usize;
                                        for mid in 0..8usize {
                                            let r_tbl = &req_c[mid];
                                            let mut pi_st = [0usize; 10];
                                            let set_code = (((pattern * 2 + dir_i) * 8 + mid) * 2) + sh_e;

                                            #[allow(clippy::too_many_arguments)]
                                            fn dfs_c_s1(
                                                rk: usize, w2: usize, q: usize, rem: usize, off: usize, used: u32,
                                                is_inv: bool, pattern: usize, p_len: usize, mid: usize, sh_rep: usize,
                                                tau_i: usize, set_code: usize, t_lbl: &str, tau: &[usize; N98], tau_inv: &[usize; N98],
                                                e13_at: &[u8; N98], fw_e: &[Vec<(usize, usize, u8)>],
                                                ct97: &[u8; N97], r_tbl: &[[u8; 26]; 26], dec_all: &[[[u8; 26]; 26]; 8],
                                                lm: &LmTables, slots: [Slot98; 3], alive: u128, pi_st: &mut [usize; 10],
                                                ene_cnt: &mut u64, best: &mut Stage1Best98,
                                            ) {
                                                if rk == w2 {
                                                    let mut rm = alive;
                                                    while rm != 0 {
                                                        let d = rm.trailing_zeros() as usize;
                                                        rm &= rm - 1;
                                                        *ene_cnt += 1;
                                                        let ct98w = expand_ct98_with_wild(ct97, d);
                                                        let mut pt = [255u8; N98];
                                                        let mut o2 = 0usize;
                                                        for &col in &pi_st[0..w2] {
                                                            let clen = if col < rem { q + 1 } else { q };
                                                            for r in 0..clen {
                                                                let g = r * w2 + col;
                                                                let s = o2 + r;
                                                                let (a, b) = if !is_inv { (g, s) } else { (s, g) };
                                                                let (p_i, c_i, sl) = match pattern {
                                                                    0 => { let p = tau_inv[a]; (p, b, p % p_len) }
                                                                    1 => { let p = tau_inv[a]; (p, b, a % p_len) }
                                                                    2 => { let p = tau_inv[a]; (p, b, b % p_len) }
                                                                    _ => unreachable!(),
                                                                };
                                                                let kv = slots[sl].key_for_drop(d);
                                                                if ct98w[c_i] < 26 {
                                                                    pt[p_i] = dec_all[mid][ct98w[c_i] as usize][kv as usize];
                                                                } else if e13_at[p_i] < 26 {
                                                                    pt[p_i] = e13_at[p_i];
                                                                }
                                                            }
                                                            o2 += clen;
                                                        }
                                                        let sc = lm.score_non_bc98(&pt);
                                                        let eff_sh = if sh_rep == 2 { 2 } else if d >= 21 && d < 64 { 1 } else { 0 };
                                                        let mut lex = d;
                                                        for &c in &pi_st[0..w2] { lex = lex * 10 + c; }
                                                        best.consider(sc, (tau_i, set_code, lex), eff_sh, &pt, || {
                                                            let ps: Vec<String> = pi_st[0..w2].iter().map(|x| x.to_string()).collect();
                                                            format!("C_s1|{}|{}|w2={}|inv={}|pi2={}|mid={}|drop={}|sh={}", PATTERN_NAMES[pattern], t_lbl, w2, is_inv as usize, ps.join(","), mid, d, eff_sh)
                                                        });
                                                    }
                                                    return;
                                                }
                                                for col in 0..w2 {
                                                    if (used & (1 << col)) != 0 { continue; }
                                                    let clen = if col < rem { q + 1 } else { q };
                                                    let mut sl_n = slots;
                                                    let mut al_n = alive;
                                                    let mut ok = true;
                                                    if !is_inv {
                                                        for &(r, p_i, pch) in fw_e[col].iter() {
                                                            let a = r * w2 + col;
                                                            let b = off + r;
                                                            let (c_i, sl) = match pattern {
                                                                0 => (b, p_i % p_len),
                                                                1 => (b, a % p_len),
                                                                2 => (b, b % p_len),
                                                                _ => unreachable!(),
                                                            };
                                                            let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                            let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                            if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                        }
                                                    } else {
                                                        for r in 0..clen {
                                                            let a = off + r;
                                                            let p_i = tau_inv[a];
                                                            let pch = e13_at[p_i];
                                                            if pch < 26 {
                                                                let b = r * w2 + col;
                                                                let (c_i, sl) = match pattern {
                                                                    0 => (b, p_i % p_len),
                                                                    1 => (b, a % p_len),
                                                                    2 => (b, b % p_len),
                                                                    _ => unreachable!(),
                                                                };
                                                                let r_lt = if c_i > 0 { r_tbl[ct97[c_i - 1] as usize][pch as usize] } else { 0 };
                                                                let r_gt = if c_i < N97 { r_tbl[ct97[c_i] as usize][pch as usize] } else { 0 };
                                                                if !sl_n[sl].apply(c_i, r_lt, r_gt, ALL98_MASK, &mut al_n) { ok = false; break; }
                                                            }
                                                        }
                                                    }
                                                    if ok {
                                                        pi_st[rk] = col;
                                                        dfs_c_s1(rk + 1, w2, q, rem, off + clen, used | (1 << col), is_inv, pattern, p_len, mid, sh_rep, tau_i, set_code, t_lbl, tau, tau_inv, e13_at, fw_e, ct97, r_tbl, dec_all, lm, sl_n, al_n, pi_st, ene_cnt, best);
                                                    }
                                                }
                                            }
                                            dfs_c_s1(
                                                0, w2, q, rem, 0, 0, is_inv, pattern, p_len, mid, sh_rep,
                                                tau_i, set_code, t_lbl, tau, tau_inv, e13_at, fw_e,
                                                ct97, r_tbl, &dec_c, &lm_c, [Slot98::new(ALL98_MASK); 3], ALL98_MASK,
                                                &mut pi_st, &mut s1_ene[ti], &mut s1_best[ti],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (s1_best, s1_ene, s2_cnt, s2_hits, nodes)
        }));
    }

    let mut f_s1 = vec![Stage1Best98::empty(); n_targets];
    let mut f_ene = vec![0u64; n_targets];
    let mut f_s2 = vec![0u64; n_targets];
    let mut f_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];
    let mut tot_nodes = 0u64;

    for h in handles {
        let (b1, ce, c2, hs, nd) = h.join().unwrap();
        tot_nodes += nd;
        for ti in 0..n_targets {
            f_ene[ti] += ce[ti]; f_s2[ti] += c2[ti];
            for s in hs[ti].iter() { if f_hits[ti].len() < 64 { f_hits[ti].push(s.clone()); } }
            f_s1[ti].merge(&b1[ti]);
        }
    }

    let mut f = File::create(&out_path).unwrap();
    writeln!(f, "ORACLE_PASS\t{}\tORACLE_TOTAL\t{}\tORACLE_MS\t{}\tN_OUTER_TAUS\t{}\tMAX_P\t{}\tNODES\t{}", orc_p, orc_t, orc_ms, n_taus, max_p, tot_nodes).unwrap();
    for ti in 0..n_targets {
        writeln!(
            f,
            "TARGET\t{}\tS1_ENE_HITS\t{}\tS1_FOUND\t{}\tS1_SHIFT\t{}\tS1_SCORE\t{:.8}\tS1_DESC\t{}\tS1_PT98\t{}\tS2_HITS\t{}",
            targets[ti].name,
            f_ene[ti],
            if f_s1[ti].found { 1 } else { 0 },
            f_s1[ti].shift_id,
            f_s1[ti].score,
            if f_s1[ti].found { &f_s1[ti].desc } else { "NONE" },
            if f_s1[ti].found { &f_s1[ti].pt98_str } else { "NONE" },
            f_s2[ti]
        ).unwrap();
        for w in f_hits[ti].iter() {
            writeln!(f, "WITNESS\t{}\t{}", targets[ti].name, w).unwrap();
        }
    }
}

#[inline]
fn p_max_s1_ok(max_p: usize) -> bool { max_p >= 2 }

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(args.len() >= 2, "Need subcommand");
    match args[1].as_str() {
        "eval-part-a" => cmd_eval_part_a(&args[2..]),
        "eval-part-b" => cmd_eval_part_b(&args[2..]),
        "eval-part-c" => cmd_eval_part_c(&args[2..]),
        "self-test" => {
            let (p, t) = run_startup_n14_oracle();
            println!("SELF_TEST_OK: {}/{}", p, t);
        }
        other => panic!("Unknown subcommand: {}", other),
    }
}
