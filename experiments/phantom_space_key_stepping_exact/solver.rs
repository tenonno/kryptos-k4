// H307: Exact Zero-Loss Verification of Phantom Word-Space Key-Stepping
//       ("Invisible Word Spaces Consume Key Letters Before Stripping")
//       x 105,982-Route Transposition Bank:
//   - Part A: Periodic & 64-Keyword Quagmire III / Hetero Tableau:
//             * 36 core models x p = 2..13 x ALL 26 non-zero crib boundary patterns `(g1,g2,g3) in {0,1,2}^3 \ {(0,0,0)}`
//               x ALL middle space phases `phi_bc in 0..p` x 105,982 routes
//             * ALL 128 64-strip Quagmire III models x p = 2..10 x 5 English word-space patterns
//               `{(1,0,1),(1,1,1),(0,0,1),(1,0,0),(1,1,0)}` x ALL middle phases x 105,982 routes
//             * Strict `BC -> ENE` blind holdout (`p = 2..5`)!
//   - Part B: All 41 Primary-Source Running-Key Streams (`2,214,276` chars) x ALL 9 `(g1,g2)` x ALL 3 `g3`
//             x middle space counts `w_mid in 0..=40` (with at least 1 space in `(g1,g2,g3,w_mid)`)
//             x ALL 832 `{STD, KRY}^3 x 4 signs x 26 shifts` models x 105,982 routes via 60-bit hash-join!
//   - Part C: Phantom-Space PT-Autokey (`L = 1..8`) & CT-Autokey (`L = 1..7`) over ALL 26^L primers
//             x ALL 26 separator letters `A..Z` x `{E_NE+B_C, E_N_E+B_C}` x 16 models x 105,982 routes!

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
    req_k: [[u8; 26]; 26], // `k = req_k[p][c]` in `0..26`
    enc: [[u8; 26]; 26],   // `c = enc[p][k]`
    dec_p: [[u8; 26]; 26], // `p = dec_p[c][k]`
}

fn build_q3_and_hetero_models(strips: &[AlphaStrip]) -> (Vec<TableModel>, Vec<TableModel>, Vec<TableModel>) {
    // 1. 128 Q3 models (`64` strips x `Vig: C=S[(S(P)+k)%26]` & `Beau: C=S[(-S(P)+k)%26]`)
    let mut q3_128 = Vec::with_capacity(128);
    for st in strips {
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut req_k = [[0u8; 26]; 26];
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c_idx = (sp * (st.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize;
                    let c = st.chars[c_idx];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            q3_128.push(TableModel {
                desc: format!("Q3_{}_{}", st.name, s_nm),
                req_k,
                enc,
                dec_p,
            });
        }
    }

    // 2. 4 Hetero `{STD, KRY}` outer-border models (`ac != ap`)
    let mut hetero_4 = Vec::with_capacity(4);
    for &(ac_i, ap_i) in &[(0usize, 1usize), (1usize, 0usize)] {
        let ac = &strips[ac_i];
        let ap = &strips[ap_i];
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut req_k = [[0u8; 26]; 26];
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c_idx = (sp * (ap.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize;
                    let c = ac.chars[c_idx];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            hetero_4.push(TableModel {
                desc: format!("Het_{}_{}_{}", ac.name, ap.name, s_nm),
                req_k,
                enc,
                dec_p,
            });
        }
    }

    // Core 36 = first 32 of `q3_128` (16 core alphabets x 2 signs) + `hetero_4`!
    let mut core_36 = Vec::with_capacity(36);
    core_36.extend_from_slice(&q3_128[0..32]);
    core_36.extend_from_slice(&hetero_4);

    // 16 Autokey models (`{STD, KRY}^3 x {Vig, Beau}` where `k` is letter `0..26` mapped via `ak_pos`)
    let mut autokey_16 = Vec::with_capacity(16);
    for &ac_i in &[0usize, 1usize] {
        for &ap_i in &[0usize, 1usize] {
            for &ak_i in &[0usize, 1usize] {
                let ac = &strips[ac_i];
                let ap = &strips[ap_i];
                let ak = &strips[ak_i];
                for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
                    let mut req_k = [[0u8; 26]; 26];
                    let mut enc = [[0u8; 26]; 26];
                    let mut dec_p = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for k_ch in 0..26usize {
                            let kv = ak.pos_of[k_ch] as i32;
                            let c_idx = (sp * (ap.pos_of[p] as i32) + kv).rem_euclid(26) as usize;
                            let c = ac.chars[c_idx];
                            enc[p][k_ch] = c;
                            dec_p[c as usize][k_ch] = p as u8;
                            req_k[p][c as usize] = k_ch as u8;
                        }
                    }
                    autokey_16.push(TableModel {
                        desc: format!("AK_{}_{}_{}_{}", ac.name, ap.name, ak.name, s_nm),
                        req_k,
                        enc,
                        dec_p,
                    });
                }
            }
        }
    }

    (core_36, q3_128, autokey_16)
}

// ============================================================================
// Precomputed Intra-ENE & BC Residue Schedules for Fast Early-Abort Part A!
// ============================================================================

#[derive(Clone)]
struct EnePeriodSched {
    p: usize,
    g1: u8,
    g2: u8,
    res_ene: [u8; 13],
    eq_pairs: Vec<(usize, usize)>, // `(i_prev, i_cur)` with `res_ene[i_prev] == res_ene[i_cur]`!
}

fn build_ene_period_scheds(max_p: usize) -> Vec<EnePeriodSched> {
    let mut out = Vec::new();
    for p in 2..=max_p {
        for g1 in 0..=2u8 {
            for g2 in 0..=2u8 {
                let mut res_ene = [0u8; 13];
                let mut first_at = [255u8; 16];
                let mut eq_pairs = Vec::new();
                for i in 0..13usize {
                    let kpos = i + if i >= 4 { g1 as usize } else { 0 } + if i >= 9 { g2 as usize } else { 0 };
                    let r = (kpos % p) as u8;
                    res_ene[i] = r;
                    if first_at[r as usize] == 255 {
                        first_at[r as usize] = i as u8;
                    } else {
                        eq_pairs.push((first_at[r as usize] as usize, i));
                    }
                }
                out.push(EnePeriodSched { p, g1, g2, res_ene, eq_pairs });
            }
        }
    }
    out
}

#[inline(always)]
fn bc_res(j: usize, g3: u8, phi: usize, p: usize) -> usize {
    (phi + j + if j >= 6 { g3 as usize } else { 0 }) % p
}

// ============================================================================
// Part B: 16 Shift-Equivalence Models + 60-bit Signature Table for 41 Primary Streams
// ============================================================================

#[derive(Clone)]
struct ShiftModel16 {
    ac_nm: &'static str,
    ap_nm: &'static str,
    sp: i32,
    sk: i32,
    req_ak: [[u8; 26]; 26],
    dec_p_from_akd: [[u8; 26]; 26],
}

fn build_16_shift_models() -> (Vec<ShiftModel16>, [u8; 26]) {
    let mut std_arr = [0u8; 26];
    for i in 0..26 { std_arr[i] = i as u8; }
    let mut kry = [0u8; 26];
    let mut kry_pos = [0u8; 26];
    for (i, b) in KRY_ALPHA.bytes().enumerate() {
        let v = b - b'A';
        kry[i] = v;
        kry_pos[v as usize] = i as u8;
    }
    let mut out = Vec::with_capacity(16);
    for ac_k in [false, true] {
        let ac_pos = if ac_k { &kry_pos } else { &std_arr };
        let ac_nm = if ac_k { "KRY" } else { "STD" };
        for ap_k in [false, true] {
            let ap_chars = if ap_k { &kry } else { &std_arr };
            let ap_pos = if ap_k { &kry_pos } else { &std_arr };
            let ap_nm = if ap_k { "KRY" } else { "STD" };
            for &sp in &[1i32, -1i32] {
                for &sk in &[1i32, -1i32] {
                    let mut req_ak = [[0u8; 26]; 26];
                    let mut dec_p_from_akd = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for c in 0..26usize {
                            req_ak[p][c] = (sk * ((ac_pos[c] as i32) - sp * (ap_pos[p] as i32))).rem_euclid(26) as u8;
                        }
                    }
                    for c in 0..26usize {
                        for akd in 0..26usize {
                            let ap_idx = (sp * ((ac_pos[c] as i32) - sk * (akd as i32))).rem_euclid(26) as usize;
                            dec_p_from_akd[c][akd] = ap_chars[ap_idx];
                        }
                    }
                    out.push(ShiftModel16 { ac_nm, ap_nm, sp, sk, req_ak, dec_p_from_akd });
                }
            }
        }
    }
    (out, kry_pos)
}

const BLOOM_BITS_LOG2: usize = 24;
const BLOOM_WORDS: usize = 1usize << (BLOOM_BITS_LOG2 - 6);
const GOLDEN64: u64 = 0x9E37_79B9_7F4A_7C15;

struct SigJoinTable {
    bloom: Vec<u64>,
    entries: Vec<(u64, u32)>,
}

impl SigJoinTable {
    fn build_ene(ct: &[u8; N], routes: &[[u8; N]], sm16: &[ShiftModel16]) -> Self {
        let mut bloom = vec![0u64; BLOOM_WORDS];
        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(routes.len() * 16);
        for (r_id, rt) in routes.iter().enumerate() {
            let mut c_ene = [0usize; 13];
            for i in 0..13 { c_ene[i] = ct[rt[ENE_START + i] as usize] as usize; }
            for (mi, sm) in sm16.iter().enumerate() {
                let mut sig = 0u64;
                let mut prev = sm.req_ak[ENE_PT[0] as usize][c_ene[0]] as i32;
                for i in 1..13 {
                    let cur = sm.req_ak[ENE_PT[i] as usize][c_ene[i]] as i32;
                    let diff = (cur - prev).rem_euclid(26) as u64;
                    sig = (sig << 5) | diff;
                    prev = cur;
                }
                let h = (sig.wrapping_mul(GOLDEN64) >> (64 - BLOOM_BITS_LOG2)) as usize;
                bloom[h >> 6] |= 1u64 << (h & 63);
                entries.push((sig, ((r_id as u32) << 4) | (mi as u32)));
            }
        }
        entries.sort_unstable_by_key(|x| x.0);
        Self { bloom, entries }
    }

    #[inline(always)]
    fn lookup_range(&self, sig: u64) -> &[(u64, u32)] {
        let h = (sig.wrapping_mul(GOLDEN64) >> (64 - BLOOM_BITS_LOG2)) as usize;
        if ((self.bloom[h >> 6] >> (h & 63)) & 1) == 0 {
            return &[];
        }
        let lo = self.entries.partition_point(|x| x.0 < sig);
        let mut hi = lo;
        while hi < self.entries.len() && self.entries[hi].0 == sig {
            hi += 1;
        }
        &self.entries[lo..hi]
    }
}

// ============================================================================
// Part C: Exact Intra-Crib Phantom-Space Autokey Consistency Checker
// ============================================================================

/// Check Phantom-Space PT-Autokey (`L in 1..=8`) across ALL 26 separator letters `sep in 0..26`!
/// `two_ene_spaces == false`: `EAST [sep] NORTHEAST` + `BERLIN [sep] CLOCK`
/// `two_ene_spaces == true` : `EAST [sep] NORTH [sep] EAST` + `BERLIN [sep] CLOCK`
#[inline(always)]
fn check_phantom_pt_autokey(
    req_ene: &[u8; 13],
    req_bc: &[u8; 11],
    l: usize,
    two_ene_spaces: bool,
) -> Option<u8> {
    // Spaced ENE slots: `255` denotes `[sep]`, `< 13` denotes index `0..13` into `ENE_PT` / `req_ene`!
    let ene_map_1: [u8; 14] = [0, 1, 2, 3, 255, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let ene_map_2: [u8; 15] = [0, 1, 2, 3, 255, 4, 5, 6, 7, 8, 255, 9, 10, 11, 12];
    let bc_map: [u8; 12] = [0, 1, 2, 3, 4, 5, 255, 6, 7, 8, 9, 10];

    let emap: &[u8] = if two_ene_spaces { &ene_map_2 } else { &ene_map_1 };
    let mut forced_sep: u8 = 255;

    for q in l..emap.len() {
        let idx_cur = emap[q];
        if idx_cur == 255 { continue; }
        let req_k = req_ene[idx_cur as usize];
        let idx_prev = emap[q - l];
        if idx_prev == 255 {
            if forced_sep == 255 {
                forced_sep = req_k;
            } else if forced_sep != req_k {
                return None;
            }
        } else if ENE_PT[idx_prev as usize] != req_k {
            return None;
        }
    }

    for q in l..bc_map.len() {
        let idx_cur = bc_map[q];
        if idx_cur == 255 { continue; }
        let req_k = req_bc[idx_cur as usize];
        let idx_prev = bc_map[q - l];
        if idx_prev == 255 {
            if forced_sep == 255 {
                forced_sep = req_k;
            } else if forced_sep != req_k {
                return None;
            }
        } else if BC_PT[idx_prev as usize] != req_k {
            return None;
        }
    }

    Some(if forced_sep == 255 { b'X' - b'A' } else { forced_sep })
}

/// Check Phantom-Space CT-Autokey (`L in 1..=7`) across ALL 26 separator letters `sep in 0..26`!
#[inline(always)]
fn check_phantom_ct_autokey(
    c_ene: &[u8; 13],
    c_bc: &[u8; 11],
    req_ene: &[u8; 13],
    req_bc: &[u8; 11],
    enc_tbl: &[[u8; 26]; 26],
    l: usize,
    two_ene_spaces: bool,
) -> Option<u8> {
    let ene_map_1: [u8; 14] = [0, 1, 2, 3, 255, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let ene_map_2: [u8; 15] = [0, 1, 2, 3, 255, 4, 5, 6, 7, 8, 255, 9, 10, 11, 12];
    let bc_map: [u8; 12] = [0, 1, 2, 3, 4, 5, 255, 6, 7, 8, 9, 10];
    let emap: &[u8] = if two_ene_spaces { &ene_map_2 } else { &ene_map_1 };

    // 1. First check all `sep`-independent pairs (`emap[q] != 255 && emap[q - l] != 255`)!
    for q in l..emap.len() {
        let ic = emap[q];
        let ip = emap[q - l];
        if ic != 255 && ip != 255 && req_ene[ic as usize] != c_ene[ip as usize] {
            return None;
        }
    }
    for q in l..bc_map.len() {
        let ic = bc_map[q];
        let ip = bc_map[q - l];
        if ic != 255 && ip != 255 && req_bc[ic as usize] != c_bc[ip as usize] {
            return None;
        }
    }

    // 2. When `q_sep >= l`, the dropped ciphertext at `q_sep` is `enc_tbl[sep][c_prev]`!
    // Check that at least one `sep in 0..26` satisfies all known-key separator slots simultaneously!
    let mut valid_sep_mask: u32 = (1u32 << 26) - 1;
    // ENE sep at `q = 4`: if `l <= 4` and `4 + l < emap.len()` and `emap[4 + l] != 255`
    if l <= 4 {
        let ic = emap[4 + l];
        if ic != 255 {
            let k_at_4 = c_ene[4 - l];
            let need_c4 = req_ene[ic as usize];
            let mut m = 0u32;
            for sep in 0..26usize {
                if enc_tbl[sep][k_at_4 as usize] == need_c4 {
                    m |= 1u32 << sep;
                }
            }
            valid_sep_mask &= m;
            if valid_sep_mask == 0 { return None; }
        }
    }
    // ENE second sep at `q = 10` (`two_ene_spaces`): if `10 >= l` and `10 + l < 15` and `10 - l != 4`
    if two_ene_spaces && l <= 4 && (10 + l) < 15 && (10 - l) != 4 {
        let ic = emap[10 + l];
        let ip4 = emap[10 - l];
        if ic != 255 && ip4 != 255 {
            let k_at_10 = c_ene[ip4 as usize];
            let need_c10 = req_ene[ic as usize];
            let mut m = 0u32;
            for sep in 0..26usize {
                if enc_tbl[sep][k_at_10 as usize] == need_c10 {
                    m |= 1u32 << sep;
                }
            }
            valid_sep_mask &= m;
            if valid_sep_mask == 0 { return None; }
        }
    }
    // BC sep at `q = 6`: if `l <= 5` (`6 + l <= 11`, `6 - l in 0..6`!)
    if l <= 5 {
        let ic = bc_map[6 + l];
        let k_at_6 = c_bc[6 - l];
        let need_c6 = req_bc[ic as usize];
        let mut m = 0u32;
        for sep in 0..26usize {
            if enc_tbl[sep][k_at_6 as usize] == need_c6 {
                m |= 1u32 << sep;
            }
        }
        valid_sep_mask &= m;
        if valid_sep_mask == 0 { return None; }
    }

    Some(valid_sep_mask.trailing_zeros() as u8)
}

// ============================================================================
// Startup Exactness Oracles
// ============================================================================

fn run_startup_oracles(
    core_36: &[TableModel],
    sm16: &[ShiftModel16],
    kry_pos: &[u8; 26],
    autokey_16: &[TableModel],
) -> usize {
    let mut checks = 0usize;

    for m in core_36 {
        for p in 0..26 {
            for k in 0..26 {
                let c = m.enc[p][k] as usize;
                assert_eq!(m.dec_p[c][k] as usize, p);
                assert_eq!(m.req_k[p][c] as usize, k);
            }
        }
        checks += 1;
    }

    // Oracle 2: Miniature brute-force check of Phantom-Space Periodic consistency (`p=3`, `4^3=64` keys x all `w_mid`)!
    let mut rng = 0x3000_2026_55AA_CC33u64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };
    for trial in 0..50usize {
        let g1 = (trial % 3) as usize;
        let g2 = ((trial / 3) % 3) as usize;
        let g3 = ((trial / 9) % 3) as usize;
        let p = 3usize;
        let mut req_e = [0u8; 13];
        let mut req_b = [0u8; 11];
        if trial % 2 == 0 {
            let key = [(next_u() % 4) as u8, (next_u() % 4) as u8, (next_u() % 4) as u8];
            let w_mid = (next_u() % 11) as usize;
            for i in 0..13 {
                let kp = i + if i >= 4 { g1 } else { 0 } + if i >= 9 { g2 } else { 0 };
                req_e[i] = key[kp % p];
            }
            let base_b = 13 + g1 + g2 + 29 + w_mid;
            for j in 0..11 {
                let kp = base_b + j + if j >= 6 { g3 } else { 0 };
                req_b[j] = key[kp % p];
            }
        } else {
            for i in 0..13 { req_e[i] = (next_u() % 4) as u8; }
            for j in 0..11 { req_b[j] = (next_u() % 4) as u8; }
        }
        let mut bf = false;
        'bf_p3: for k0 in 0..4u8 {
            for k1 in 0..4u8 {
                for k2 in 0..4u8 {
                    let key = [k0, k1, k2];
                    for phi in 0..3usize {
                        let ok_e = (0..13).all(|i| {
                            let kp = i + if i >= 4 { g1 } else { 0 } + if i >= 9 { g2 } else { 0 };
                            req_e[i] == key[kp % 3]
                        });
                        if !ok_e { continue; }
                        let ok_b = (0..11).all(|j| {
                            let kp = phi + j + if j >= 6 { g3 } else { 0 };
                            req_b[j] == key[kp % 3]
                        });
                        if ok_b { bf = true; break 'bf_p3; }
                    }
                }
            }
        }
        // Residue solver
        let mut slot_e = [255u8; 3];
        let mut e_ok = true;
        for i in 0..13 {
            let r = (i + if i >= 4 { g1 } else { 0 } + if i >= 9 { g2 } else { 0 }) % 3;
            if slot_e[r] == 255 { slot_e[r] = req_e[i]; }
            else if slot_e[r] != req_e[i] { e_ok = false; break; }
        }
        let mut an = false;
        if e_ok {
            for phi in 0..3usize {
                let mut slot = slot_e;
                let mut b_ok = true;
                for j in 0..11 {
                    let r = (phi + j + if j >= 6 { g3 } else { 0 }) % 3;
                    if slot[r] == 255 { slot[r] = req_b[j]; }
                    else if slot[r] != req_b[j] { b_ok = false; break; }
                }
                if b_ok { an = true; break; }
            }
        }
        assert_eq!(an, bf);
        checks += 1;
    }

    // Oracle 3: Phantom-Space PT & CT Autokey planted roundtrip verification (zero false negatives!)
    for &two_sp in &[false, true] {
        for l in 1..=7usize {
            let sep = ((l * 5 + 3) % 26) as u8;
            let m = &autokey_16[l % 16];
            // Build a full spaced plaintext: 21 pre + 5 spaces + ENE(14/15) + 29 mid + 6 spaces + BC(12) + 23 tail!
            let mut sp_pt: Vec<u8> = Vec::new();
            let mut is_sep: Vec<bool> = Vec::new();
            for i in 0..21 {
                sp_pt.push(((i * 7 + 1) % 26) as u8);
                is_sep.push(false);
                if i % 4 == 3 { sp_pt.push(sep); is_sep.push(true); }
            }
            for i in 0..13 {
                if i == 4 || (two_sp && i == 9) { sp_pt.push(sep); is_sep.push(true); }
                sp_pt.push(ENE_PT[i]);
                is_sep.push(false);
            }
            for i in 0..29 {
                if i % 5 == 0 { sp_pt.push(sep); is_sep.push(true); }
                sp_pt.push(((i * 11 + 2) % 26) as u8);
                is_sep.push(false);
            }
            for j in 0..11 {
                if j == 6 { sp_pt.push(sep); is_sep.push(true); }
                sp_pt.push(BC_PT[j]);
                is_sep.push(false);
            }
            for i in 0..23 {
                sp_pt.push(((i * 3 + 9) % 26) as u8);
                is_sep.push(false);
            }
            let primer: Vec<u8> = (0..l).map(|q| ((q * 13 + 4) % 26) as u8).collect();

            // 1. PT-Autokey encrypt spaced, then strip separators!
            let mut ct_pt_ak = Vec::with_capacity(N);
            for q in 0..sp_pt.len() {
                let kv = if q < l { primer[q] } else { sp_pt[q - l] };
                let c = m.enc[sp_pt[q] as usize][kv as usize];
                if !is_sep[q] { ct_pt_ak.push(c); }
            }
            assert_eq!(ct_pt_ak.len(), N);
            let mut req_e = [0u8; 13];
            let mut req_b = [0u8; 11];
            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][ct_pt_ak[21 + i] as usize]; }
            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][ct_pt_ak[63 + j] as usize]; }
            assert!(check_phantom_pt_autokey(&req_e, &req_b, l, two_sp).is_some());

            // 2. CT-Autokey encrypt spaced, then strip separators!
            let mut sp_ct = vec![0u8; sp_pt.len()];
            let mut ct_ct_ak = Vec::with_capacity(N);
            for q in 0..sp_pt.len() {
                let kv = if q < l { primer[q] } else { sp_ct[q - l] };
                let c = m.enc[sp_pt[q] as usize][kv as usize];
                sp_ct[q] = c;
                if !is_sep[q] { ct_ct_ak.push(c); }
            }
            assert_eq!(ct_ct_ak.len(), N);
            let mut ce = [0u8; 13];
            let mut cb = [0u8; 11];
            for i in 0..13 {
                ce[i] = ct_ct_ak[21 + i];
                req_e[i] = m.req_k[ENE_PT[i] as usize][ce[i] as usize];
            }
            for j in 0..11 {
                cb[j] = ct_ct_ak[63 + j];
                req_b[j] = m.req_k[BC_PT[j] as usize][cb[j] as usize];
            }
            assert!(check_phantom_ct_autokey(&ce, &cb, &req_e, &req_b, &m.enc, l, two_sp).is_some());
            checks += 2;
        }
    }

    let _ = (sm16, kry_pos);
    checks
}

// ============================================================================
// Job Summary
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
    a_periodic_p2_11_hits: u64,
    a_periodic_p12_hits: u64,
    a_periodic_p13_hits: u64,
    a_q3_64strips_p2_10_hits: u64,
    a_holdout_p2_5_bc_hits: u64,
    a_holdout_p2_5_best_ene: usize,
    b_primary_rk_41streams_hits: u64,
    c_pt_autokey_L1_8_hits: u64,
    c_ct_autokey_L1_7_hits: u64,
    sample_hit: Option<HitRecord>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a_periodic_p2_11_hits: 0,
            a_periodic_p12_hits: 0,
            a_periodic_p13_hits: 0,
            a_q3_64strips_p2_10_hits: 0,
            a_holdout_p2_5_bc_hits: 0,
            a_holdout_p2_5_best_ene: 0,
            b_primary_rk_41streams_hits: 0,
            c_pt_autokey_L1_8_hits: 0,
            c_ct_autokey_L1_7_hits: 0,
            sample_hit: None,
        }
    }

    fn to_json(&self) -> String {
        let sh = self.sample_hit.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a_periodic_p2_11_hits\":{},\"a_periodic_p12_hits\":{},\"a_periodic_p13_hits\":{},\"a_q3_64strips_p2_10_hits\":{},\"a_holdout_p2_5_bc_hits\":{},\"a_holdout_p2_5_best_ene\":{},\"b_primary_rk_41streams_hits\":{},\"c_pt_autokey_L1_8_hits\":{},\"c_ct_autokey_L1_7_hits\":{},\"sample_hit\":{}}}",
            self.id,
            self.a_periodic_p2_11_hits,
            self.a_periodic_p12_hits,
            self.a_periodic_p13_hits,
            self.a_q3_64strips_p2_10_hits,
            self.a_holdout_p2_5_bc_hits,
            self.a_holdout_p2_5_best_ene,
            self.b_primary_rk_41streams_hits,
            self.c_pt_autokey_L1_8_hits,
            self.c_ct_autokey_L1_7_hits,
            sh,
        )
    }
}

fn solve_single_job(
    job_id: &str,
    ct: &[u8; N],
    routes: &[[u8; N]],
    route_names: &[String],
    core_36: &[TableModel],
    extra_q3_96: &[TableModel], // `q3_128[32..128]`
    autokey_16: &[TableModel],
    ene_scheds_13: &[EnePeriodSched],
    ene_scheds_eng10: &[(EnePeriodSched, u8)], // `(sched, g3)` for the 5 English patterns x `p=2..=10`
    prim_streams: &[(String, Vec<u8>)],
    sm16: &[ShiftModel16],
    kry_pos: &[u8; 26],
    n_threads: usize,
) -> JobSummary {
    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    // ========================================================================
    // PHASE 1: Route-Parallel Pass over ALL 105,982 Routes:
    //   - Part A: 36 Core Models x p=2..13 x ALL 26 patterns x ALL `phi_bc` + Holdout `p=2..5`
    //             + 96 Extra Keyed Q3 Models x p=2..10 x 5 English Word-Space Patterns x ALL `phi_bc`
    //   - Part C: Phantom-Space PT-Autokey (`L=1..8`) & CT-Autokey (`L=1..7`) x 16 Models
    // ========================================================================

    let n_routes = routes.len();
    let next_r = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_r;
            let p_mtx = &partials[tid];

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut c_ene = [0u8; 13];
                let mut c_bc = [0u8; 11];
                let mut req_e = [0u8; 13];
                let mut req_b = [0u8; 11];

                loop {
                    let r_start = next_ref.fetch_add(128, Ordering::Relaxed);
                    if r_start >= n_routes { break; }
                    let r_end = (r_start + 128).min(n_routes);

                    for r_id in r_start..r_end {
                        let rt = &routes[r_id];
                        for i in 0..13 { c_ene[i] = ct[rt[ENE_START + i] as usize]; }
                        for j in 0..11 { c_bc[j] = ct[rt[BC_START + j] as usize]; }

                        // ---- 1A. Core 36 Models x p=2..13 x ALL 26 patterns + Holdout p=2..5 ----
                        for (mi, m) in core_36.iter().enumerate() {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                            'es_loop: for es in ene_scheds_13 {
                                for &(ia, ib) in &es.eq_pairs {
                                    if req_e[ia] != req_e[ib] { continue 'es_loop; }
                                }
                                let p = es.p;
                                let mut base_slot = [255u8; 16];
                                for i in 0..13 { base_slot[es.res_ene[i] as usize] = req_e[i]; }

                                for g3 in 0..=2u8 {
                                    if es.g1 == 0 && es.g2 == 0 && g3 == 0 {
                                        continue; // `(0,0,0)` is spaceless!
                                    }
                                    'phi_loop: for phi in 0..p {
                                        let mut slot = base_slot;
                                        for j in 0..11 {
                                            let r = bc_res(j, g3, phi, p);
                                            let prev = slot[r];
                                            let v = req_b[j];
                                            if prev == 255 {
                                                slot[r] = v;
                                            } else if prev != v {
                                                continue 'phi_loop;
                                            }
                                        }
                                        if p <= 11 {
                                            rep.a_periodic_p2_11_hits += 1;
                                        } else if p == 12 {
                                            rep.a_periodic_p12_hits += 1;
                                        } else {
                                            rep.a_periodic_p13_hits += 1;
                                        }
                                        if p <= 11 {
                                            rep.a_q3_64strips_p2_10_hits += if p <= 10 && mi < 32 { 1 } else { 0 };
                                        }
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                part: "PartA_Core36",
                                                desc: format!(
                                                    "A/{}/p={}/g=({},{},{})/phi={}/rt={}",
                                                    m.desc, p, es.g1, es.g2, g3, phi, route_names[r_id]
                                                ),
                                            });
                                        }
                                    }
                                }
                            }

                            // Holdout (`p = 2..=5`, `g3 in {1, 2}`: `BERLIN [g3] CLOCK` fills ALL `p <= 5` residues!):
                            // Select ONLY on `BC`, then score max `ENE` across `(g1, g2) in {0,1,2}^2` & `phi_e in 0..p`!
                            if mi < 8 {
                                for p in 2..=5usize {
                                    for g3 in 1..=2u8 {
                                        let mut slot_bc = [255u8; 8];
                                        let mut bc_ok = true;
                                        for j in 0..11 {
                                            let r = bc_res(j, g3, 0, p);
                                            if slot_bc[r] == 255 {
                                                slot_bc[r] = req_b[j];
                                            } else if slot_bc[r] != req_b[j] {
                                                bc_ok = false;
                                                break;
                                            }
                                        }
                                        if bc_ok {
                                            rep.a_holdout_p2_5_bc_hits += 1;
                                            for g1 in 0..=2u8 {
                                                for g2 in 0..=2u8 {
                                                    for phi_e in 0..p {
                                                        let mut em = 0usize;
                                                        for i in 0..13 {
                                                            let r = (phi_e + i + if i >= 4 { g1 as usize } else { 0 } + if i >= 9 { g2 as usize } else { 0 }) % p;
                                                            if slot_bc[r] == req_e[i] { em += 1; }
                                                        }
                                                        if em > rep.a_holdout_p2_5_best_ene {
                                                            rep.a_holdout_p2_5_best_ene = em;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // ---- 1B. Extra 96 Keyed Quagmire III Models x p=2..10 x 5 English Patterns ----
                        for m in extra_q3_96 {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                            'eq3_loop: for (es, g3) in ene_scheds_eng10 {
                                for &(ia, ib) in &es.eq_pairs {
                                    if req_e[ia] != req_e[ib] { continue 'eq3_loop; }
                                }
                                let p = es.p;
                                let mut base_slot = [255u8; 16];
                                for i in 0..13 { base_slot[es.res_ene[i] as usize] = req_e[i]; }
                                'phi_q3: for phi in 0..p {
                                    let mut slot = base_slot;
                                    for j in 0..11 {
                                        let r = bc_res(j, *g3, phi, p);
                                        let prev = slot[r];
                                        let v = req_b[j];
                                        if prev == 255 {
                                            slot[r] = v;
                                        } else if prev != v {
                                            continue 'phi_q3;
                                        }
                                    }
                                    rep.a_q3_64strips_p2_10_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartA_ExtraQ3",
                                            desc: format!(
                                                "A_Q3/{}/p={}/g=({},{},{})/phi={}/rt={}",
                                                m.desc, p, es.g1, es.g2, g3, phi, route_names[r_id]
                                            ),
                                        });
                                    }
                                }
                            }
                        }

                        // ---- 1C. Phantom-Space PT-Autokey (`L=1..8`) & CT-Autokey (`L=1..7`) x 16 Models ----
                        for m in autokey_16 {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                            for &two_sp in &[false, true] {
                                for l in 1..=8usize {
                                    if let Some(sep) = check_phantom_pt_autokey(&req_e, &req_b, l, two_sp) {
                                        rep.c_pt_autokey_L1_8_hits += 1;
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                part: "PartC_PT_Autokey",
                                                desc: format!(
                                                    "C_PT/{}/L={}/two_sp={}/sep={}/rt={}",
                                                    m.desc, l, two_sp, (b'A' + sep) as char, route_names[r_id]
                                                ),
                                            });
                                        }
                                    }
                                }
                                for l in 1..=7usize {
                                    if let Some(sep) = check_phantom_ct_autokey(&c_ene, &c_bc, &req_e, &req_b, &m.enc, l, two_sp) {
                                        rep.c_ct_autokey_L1_7_hits += 1;
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                part: "PartC_CT_Autokey",
                                                desc: format!(
                                                    "C_CT/{}/L={}/two_sp={}/sep={}/rt={}",
                                                    m.desc, l, two_sp, (b'A' + sep) as char, route_names[r_id]
                                                ),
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

    // ========================================================================
    // PHASE 2: Part B (`Phantom-Space Primary-Source Running Keys`: ALL 41 streams = 2.21M chars
    //                  x 9 `(g1, g2)` x 3 `g3` x `w_mid in 0..=40` x 832 models x 105,982 routes!)
    // ========================================================================

    let ene_join = SigJoinTable::build_ene(ct, routes, sm16);
    // Build chunk tasks `(stream_idx, start_offset, end_offset)` of ~16,384 chars for load balance!
    let mut rk_chunks: Vec<(usize, usize, usize)> = Vec::new();
    for (si, (_, bytes)) in prim_streams.iter().enumerate() {
        if bytes.len() < 120 { continue; }
        let max_t = bytes.len() - 17; // enough for `13 + g1 + g2` (`<= 17`)!
        let mut st = 0usize;
        while st < max_t {
            let en = (st + 16384).min(max_t);
            rk_chunks.push((si, st, en));
            st = en;
        }
    }

    let next_rk = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_rk;
            let p_mtx = &partials[tid];
            let ej_ref = &ene_join;
            let chunks_ref = &rk_chunks;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();

                loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= chunks_ref.len() { break; }
                    let (si, t_start, t_end) = chunks_ref[ci];
                    let (s_nm, raw) = &prim_streams[si];
                    let slen = raw.len();

                    for ak_k in [false, true] {
                        let ak_nm = if ak_k { "KRY" } else { "STD" };
                        for g1 in 0..=2usize {
                            for g2 in 0..=2usize {
                                // Offsets of the 13 ENE letters from `t`:
                                let mut offs_e = [0usize; 13];
                                for i in 0..13 {
                                    offs_e[i] = i + if i >= 4 { g1 } else { 0 } + if i >= 9 { g2 } else { 0 };
                                }

                                for t in t_start..t_end {
                                    if t + offs_e[12] >= slen { break; }
                                    let mut sig = 0u64;
                                    let mut prev = if ak_k { kry_pos[raw[t] as usize] as i32 } else { raw[t] as i32 };
                                    for i in 1..13 {
                                        let kv = raw[t + offs_e[i]] as usize;
                                        let cur = if ak_k { kry_pos[kv] as i32 } else { kv as i32 };
                                        let diff = (cur - prev).rem_euclid(26) as u64;
                                        sig = (sig << 5) | diff;
                                        prev = cur;
                                    }

                                    let matches = ej_ref.lookup_range(sig);
                                    if matches.is_empty() { continue; }

                                    let v0 = if ak_k { kry_pos[raw[t] as usize] as i32 } else { raw[t] as i32 };
                                    for &(_, rm_id) in matches {
                                        let r_id = (rm_id >> 4) as usize;
                                        let mi = (rm_id & 0xF) as usize;
                                        let rt = &routes[r_id];
                                        let sm = &sm16[mi];
                                        let req21 = sm.req_ak[ENE_PT[0] as usize][ct[rt[21] as usize] as usize] as i32;
                                        let sk_d = (req21 - v0).rem_euclid(26);

                                        // Precompute the 11 required `(A_K(K_bc[j]))` values for `BERLINCLOCK`!
                                        let mut need_bc_ak = [0u8; 11];
                                        for j in 0..11 {
                                            let u = BC_START + j;
                                            let rj = sm.req_ak[BC_PT[j] as usize][ct[rt[u] as usize] as usize] as i32;
                                            need_bc_ak[j] = (rj - sk_d).rem_euclid(26) as u8;
                                        }

                                        // Scan ALL `w_mid in 0..=40` and `g3 in 0..=2`!
                                        let base_bc0 = t + 13 + g1 + g2 + 29;
                                        for w_mid in 0..=40usize {
                                            let tb = base_bc0 + w_mid;
                                            if tb + 10 >= slen { break; }
                                            // Check first 6 chars `BERLIN` (`j = 0..6`, independent of `g3`!)
                                            let mut b6_ok = true;
                                            for j in 0..6 {
                                                let kv = raw[tb + j] as usize;
                                                let akv = if ak_k { kry_pos[kv] } else { kv as u8 };
                                                if akv != need_bc_ak[j] { b6_ok = false; break; }
                                            }
                                            if !b6_ok { continue; }
                                            for g3 in 0..=2usize {
                                                if g1 == 0 && g2 == 0 && g3 == 0 && w_mid == 0 {
                                                    continue; // `(0,0,0,0)` is spaceless!
                                                }
                                                if tb + 10 + g3 >= slen { continue; }
                                                let mut c5_ok = true;
                                                for j in 6..11 {
                                                    let kv = raw[tb + j + g3] as usize;
                                                    let akv = if ak_k { kry_pos[kv] } else { kv as u8 };
                                                    if akv != need_bc_ak[j] { c5_ok = false; break; }
                                                }
                                                if c5_ok {
                                                    rep.b_primary_rk_41streams_hits += 1;
                                                    if rep.sample_hit.is_none() {
                                                        let d_shift = (sm.sk * sk_d).rem_euclid(26);
                                                        rep.sample_hit = Some(HitRecord {
                                                            part: "PartB_PrimaryRK",
                                                            desc: format!(
                                                                "B/{}/t={}/g=({},{},{})/wmid={}/ac={}/ap={}/ak={}/sp={}/sk={}/d={}/rt={}",
                                                                s_nm, t, g1, g2, g3, w_mid, sm.ac_nm, sm.ap_nm, ak_nm, sm.sp, sm.sk, d_shift, route_names[r_id]
                                                            ),
                                                        });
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
            });
        }
    });

    let mut out = JobSummary::new(job_id.to_string());
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        out.a_periodic_p2_11_hits += loc.a_periodic_p2_11_hits;
        out.a_periodic_p12_hits += loc.a_periodic_p12_hits;
        out.a_periodic_p13_hits += loc.a_periodic_p13_hits;
        out.a_q3_64strips_p2_10_hits += loc.a_q3_64strips_p2_10_hits;
        out.a_holdout_p2_5_bc_hits += loc.a_holdout_p2_5_bc_hits;
        if loc.a_holdout_p2_5_best_ene > out.a_holdout_p2_5_best_ene {
            out.a_holdout_p2_5_best_ene = loc.a_holdout_p2_5_best_ene;
        }
        out.b_primary_rk_41streams_hits += loc.b_primary_rk_41streams_hits;
        out.c_pt_autokey_L1_8_hits += loc.c_pt_autokey_L1_8_hits;
        out.c_ct_autokey_L1_7_hits += loc.c_ct_autokey_L1_7_hits;
        if out.sample_hit.is_none() && loc.sample_hit.is_some() {
            out.sample_hit = loc.sample_hit;
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_path = String::new();
    let mut route_names_path = String::new();
    let mut strips_path = String::new();
    let mut rk_list_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--route_names" => { route_names_path = args[i + 1].clone(); i += 2; }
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

    let (core_36, q3_128, autokey_16) = build_q3_and_hetero_models(&strips);
    let extra_q3_96 = q3_128[32..128].to_vec();
    let (sm16, kry_pos) = build_16_shift_models();

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&core_36, &sm16, &kry_pos, &autokey_16);
    println!("  [Rust] Startup exactness oracles PASS ({}/{} checks in {:.3}s)", ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let ene_scheds_13 = build_ene_period_scheds(13);
    let eng_pats: [(u8, u8, u8); 5] = [(1, 0, 1), (1, 1, 1), (0, 0, 1), (1, 0, 0), (1, 1, 0)];
    let mut ene_scheds_eng10 = Vec::new();
    for es in &ene_scheds_13 {
        if es.p <= 10 {
            for &(g1, g2, g3) in &eng_pats {
                if es.g1 == g1 && es.g2 == g2 {
                    ene_scheds_eng10.push((es.clone(), g3));
                }
            }
        }
    }

    let mut prim_streams: Vec<(String, Vec<u8>)> = Vec::new();
    let mut total_rk_chars: usize = 0;
    for line in BufReader::new(File::open(&rk_list_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let nm = cols[0].to_string();
        let raw_txt = fs::read_to_string(cols[1]).expect("Failed to read primary stream file");
        let bytes: Vec<u8> = raw_txt.trim().bytes().map(|b| b - b'A').collect();
        total_rk_chars += bytes.len();
        prim_streams.push((nm, bytes));
    }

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

    println!(
        "  [Rust] Loaded {} primary streams ({} chars) & {} routes across Parts A, B, C",
        prim_streams.len(), total_rk_chars, n_routes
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

    let t_run = Instant::now();
    let mut summaries: Vec<JobSummary> = Vec::with_capacity(jobs.len());
    for (ji, (jid, ct)) in jobs.iter().enumerate() {
        let js = solve_single_job(
            jid, ct, &routes, &route_names, &core_36, &extra_q3_96, &autokey_16,
            &ene_scheds_13, &ene_scheds_eng10, &prim_streams, &sm16, &kry_pos, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across Phantom-Space Periodic/Q3, 41-Stream RK & Autokey in {:.2}s", jobs.len(), t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_primary_streams\": {},", prim_streams.len()).unwrap();
    writeln!(out, "  \"total_primary_chars\": {},", total_rk_chars).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
