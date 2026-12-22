// H305: Exact Zero-Loss Verification of Sculpture Two-Layer Cross-Tableau Keys
//       (`434=434` Lower-Half `YAR <-> Extra-L` Alignment, K1-K3 CT x PT Dual Stream,
//        Self-Lag Anomaly Crossings, & S-Curve Screen Overlays: `K_t = F(A_{s1+t}, B_{s2+t})`)
//       x 105,982-Route Transposition Bank:
//   - Part A (`CrossKey -> Trans`): ALL ~4.6 Million 97-char 2-layer cross-tableau key windows
//             across 4 physical Right-Tableau cross operations (incl. Row-N Extra-L)
//             x ALL 832 `{STD, KRY}^3 x 4 signs x 26 shifts` cipher models x ALL 105,982 routes
//             (~400 Trillion configurations!) via exact 60-bit 12-difference rolling hash-join,
//             plus strict `BC -> ENE` 50-bit blind holdout on primary aligned/anomaly streams!
//   - Part B (`Trans -> CrossKey`): Primary synced (`434=434`, `CT123 x PT123`, `Upper x Lower`,
//             `K0 x K3`) & anomaly-lag (`[1,2,4,5,7,11,15,25,28,31,32,57,59,115,116]`) 97-char
//             cross-keys x 32 `{STD, KRY}^3 x 4 signs` (`d=0`) models x ALL 105,982 routes
//             via L2-resident 64-bit 5-crib CSR route index!

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const MASK60: u64 = (1u64 << 60) - 1;
const MASK50: u64 = (1u64 << 50) - 1;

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

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct LmModels {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl LmModels {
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

    #[inline(always)]
    fn score_unk73(&self, pt: &[u8; N]) -> f64 {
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

// ============================================================================
// 4 Physical Right-Tableau Cross-Lookup Operations `F(a, b) -> k`
// ============================================================================

#[derive(Clone)]
struct CrossOp4 {
    name: &'static str,
    tbl: [[u8; 26]; 26],
}

fn build_4_cross_ops() -> (Vec<CrossOp4>, [u8; 26], [u8; 26]) {
    let mut kry = [0u8; 26];
    let mut kry_pos = [0u8; 26];
    for (i, b) in KRY_ALPHA.bytes().enumerate() {
        let v = b - b'A';
        kry[i] = v;
        kry_pos[v as usize] = i as u8;
    }
    let specs: [(&'static str, usize); 4] = [
        ("RowSTD_ColSTD_BodyKRY", 0),
        ("RowSTD_ScanBodyKRY_ColSTD", 1),
        ("RowKRY_ColKRY_BodySTD", 2),
        ("ExtraL_RightEdge_Body", 3),
    ];
    let mut out = Vec::with_capacity(4);
    for &(name, id) in &specs {
        let mut tbl = [[0u8; 26]; 26];
        for a in 0..26usize {
            for b in 0..26usize {
                tbl[a][b] = match id {
                    0 => kry[(a + b) % 26],
                    1 => ((kry_pos[b] as usize + 26 - a) % 26) as u8,
                    2 => ((kry_pos[a] as usize + kry_pos[b] as usize) % 26) as u8,
                    _ => {
                        let sh = if a == 13 { 5usize } else { 4usize };
                        kry[(a + sh + b) % 26]
                    }
                };
            }
        }
        out.push(CrossOp4 { name, tbl });
    }
    (out, kry, kry_pos)
}

// ============================================================================
// 16 Route-Side `(A_C, A_P, s_p, s_k)` Shift-Equivalence Classes
//   `A_C_pos(C) = (s_p * A_P_pos(P) + s_k * A_K_pos(K) + d) mod 26`
//   => `A_K_pos(K) + s_k * d == s_k * (A_C_pos(C) - s_p * A_P_pos(P)) mod 26 = req_ak[P][C]`!
//   Paired with `A_K in {STD, KRY}` on the keystream side, this covers ALL `16 x 2 x 26 = 832` models!
// ============================================================================

#[derive(Clone)]
struct ShiftModel16 {
    ac_nm: &'static str,
    ap_nm: &'static str,
    sp: i32,
    sk: i32,
    req_ak: [[u8; 26]; 26], // `req_ak[p][c] = (sk * (ac_pos[c] - sp * ap_pos[p])) mod 26`
    // `dec_p[c][ak_plus_sk_d]` where `ak_plus_sk_d = (ak_pos[k] + sk * d) mod 26`!
    dec_p_from_akd: [[u8; 26]; 26],
}

fn build_16_shift_models(kry: &[u8; 26], kry_pos: &[u8; 26]) -> Vec<ShiftModel16> {
    let mut std_arr = [0u8; 26];
    for i in 0..26 { std_arr[i] = i as u8; }

    let mut out = Vec::with_capacity(16);
    for ac_k in [false, true] {
        let ac_pos = if ac_k { kry_pos } else { &std_arr };
        let ac_nm = if ac_k { "KRY" } else { "STD" };
        for ap_k in [false, true] {
            let ap_chars = if ap_k { kry } else { &std_arr };
            let ap_pos = if ap_k { kry_pos } else { &std_arr };
            let ap_nm = if ap_k { "KRY" } else { "STD" };
            for &sp in &[1i32, -1i32] {
                for &sk in &[1i32, -1i32] {
                    let mut req_ak = [[0u8; 26]; 26];
                    let mut dec_p_from_akd = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for c in 0..26usize {
                            let r = (sk * ((ac_pos[c] as i32) - sp * (ap_pos[p] as i32))).rem_euclid(26) as u8;
                            req_ak[p][c] = r;
                        }
                    }
                    // Since `ac_pos[c] - sp * ap_pos[p] == sk * akd (mod 26)`,
                    // `ap_pos[p] == sp * (ac_pos[c] - sk * akd) (mod 26)`!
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
    assert_eq!(out.len(), 16);
    out
}

/// 32 `d = 0` explicit models for Part B (`Trans -> CrossKey`)!
#[derive(Clone)]
struct Model32ZeroShift {
    desc: String,
    enc: [[u8; 26]; 26],
    dec_p: [[u8; 26]; 26],
}

fn build_32_zero_shift_models(shift_models: &[ShiftModel16], kry_pos: &[u8; 26]) -> Vec<Model32ZeroShift> {
    let mut out = Vec::with_capacity(32);
    for sm in shift_models {
        for ak_k in [false, true] {
            let ak_nm = if ak_k { "KRY" } else { "STD" };
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            for c in 0..26usize {
                for k in 0..26usize {
                    let ak_v = if ak_k { kry_pos[k] as usize } else { k };
                    let p = sm.dec_p_from_akd[c][ak_v];
                    dec_p[c][k] = p;
                    enc[p as usize][k] = c as u8;
                }
            }
            let s_tag = match (sm.sp, sm.sk) {
                (1, 1) => "P+K",
                (1, -1) => "P-K",
                (-1, 1) => "-P+K",
                _ => "-P-K",
            };
            out.push(Model32ZeroShift {
                desc: format!("{}_{}_{}_{}", sm.ac_nm, sm.ap_nm, ak_nm, s_tag),
                enc,
                dec_p,
            });
        }
    }
    assert_eq!(out.len(), 32);
    out
}

// ============================================================================
// Sorted 60-bit Signature Index + L2-Resident 2 MB Bloom Presence Filter!
// ============================================================================

const BLOOM_BITS_LOG2: usize = 24; // 2^24 bits = 16,777,216 bits = 2 MB!
const BLOOM_WORDS: usize = 1usize << (BLOOM_BITS_LOG2 - 6);
const GOLDEN64: u64 = 0x9E37_79B9_7F4A_7C15;

struct SigJoinTable {
    bloom: Vec<u64>,
    entries: Vec<(u64, u32)>, // sorted by `sig`! `rm_id = (r_id << 4) | m16_id`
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

    fn build_bc(ct: &[u8; N], routes: &[[u8; N]], sm16: &[ShiftModel16]) -> Self {
        let mut bloom = vec![0u64; BLOOM_WORDS];
        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(routes.len() * 16);
        for (r_id, rt) in routes.iter().enumerate() {
            let mut c_bc = [0usize; 11];
            for j in 0..11 { c_bc[j] = ct[rt[BC_START + j] as usize] as usize; }
            for (mi, sm) in sm16.iter().enumerate() {
                let mut sig = 0u64;
                let mut prev = sm.req_ak[BC_PT[0] as usize][c_bc[0]] as i32;
                for j in 1..11 {
                    let cur = sm.req_ak[BC_PT[j] as usize][c_bc[j]] as i32;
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
    fn might_contain(&self, sig: u64) -> bool {
        let h = (sig.wrapping_mul(GOLDEN64) >> (64 - BLOOM_BITS_LOG2)) as usize;
        ((self.bloom[h >> 6] >> (h & 63)) & 1) != 0
    }

    #[inline(always)]
    fn lookup_range(&self, sig: u64) -> &[(u64, u32)] {
        if !self.might_contain(sig) {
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

// L2-Resident 64-bit 5-Crib CSR Route Index for Part B (`Trans -> CrossKey`)
struct FastRouteBuckets5 {
    offsets: [u32; 9410],
    packed: Vec<u64>,
}

impl FastRouteBuckets5 {
    fn build(routes: &[[u8; N]], u0: usize, u1: usize, u2: usize, u3: usize, u4: usize) -> Self {
        let mut counts = [0u32; 9409];
        for rt in routes {
            let key = (rt[u0] as usize) * N + (rt[u1] as usize);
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
        let mut packed = vec![0u64; routes.len()];
        for (r_id, rt) in routes.iter().enumerate() {
            let key = (rt[u0] as usize) * N + (rt[u1] as usize);
            let pos = cur[key] as usize;
            packed[pos] = (r_id as u64)
                | ((rt[u2] as u64) << 20)
                | ((rt[u3] as u64) << 27)
                | ((rt[u4] as u64) << 34);
            cur[key] += 1;
        }
        Self { offsets, packed }
    }

    #[inline(always)]
    fn slice(&self, z0: usize, z1: usize) -> &[u64] {
        let key = z0 * N + z1;
        let s = self.offsets[key] as usize;
        let e = self.offsets[key + 1] as usize;
        &self.packed[s..e]
    }
}

// ============================================================================
// Diagonal 2-Stream Cross-Tableau Task Specification
//   Given `stream_a` (len LA) and `stream_b` (len LB), for every fixed `(s1_0, s2_0)`
//   diagonal start (`s1_0 == 0` or `s2_0 == 0`) with overlap length `L_diag >= 97`,
//   `diag[t] = cross_op(A[s1_0 + t], B[s2_0 + t])` has `L_diag - 97 + 1` contiguous
//   97-char windows scanned in O(1) per character via rolling 60-bit difference signature!
// ============================================================================

#[derive(Clone)]
struct DiagonalTask {
    pair_name: String,
    a_idx: usize,
    b_idx: usize,
    s1_0: usize,
    s2_0: usize,
    len_diag: usize,
    is_holdout_primary: bool, // synced or anomaly lag (`delta in {0,1,2,4,5,7,11,15,25,28,31,32,57,59,115,116}`)
}

#[derive(Clone)]
struct PrimaryWindow97 {
    desc: String,
    op_name: &'static str,
    k: [u8; N],
}

// ============================================================================
// Startup Exactness Oracles
// ============================================================================

fn run_startup_oracles(
    sm16: &[ShiftModel16],
    m32: &[Model32ZeroShift],
    kry_pos: &[u8; 26],
) -> usize {
    let mut checks = 0usize;

    // Oracle 1: Verify `m32` models roundtrip!
    for m in m32 {
        for p in 0..26usize {
            for k in 0..26usize {
                let c = m.enc[p][k] as usize;
                assert_eq!(m.dec_p[c][k] as usize, p);
            }
        }
        checks += 1;
    }

    // Oracle 2: 60-bit rolling difference hash-join vs brute-force all `16 x 2 x 26 = 832` models x routes x windows!
    let mut rng = 0x2980_2026_CAFE_BEEFu64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };

    let mut routes_mini = Vec::with_capacity(8);
    for _ in 0..8 {
        let mut rt = [0u8; N];
        for i in 0..N { rt[i] = i as u8; }
        for i in (1..N).rev() {
            let j = (next_u() as usize) % (i + 1);
            rt.swap(i, j);
        }
        routes_mini.push(rt);
    }

    // Stream of length 110 (`14` 97-char windows!)
    let mut stream = [0u8; 110];
    for i in 0..110 { stream[i] = (next_u() % 26) as u8; }

    for trial in 0..10usize {
        let mut ct = [0u8; N];
        for i in 0..N { ct[i] = (next_u() % 26) as u8; }

        if trial % 2 == 0 {
            // Plant a true shifted solution at window `w = trial % 14`, model `(mi, ak_k, d)`, route `r_t`!
            let w = trial % 14;
            let mi = (trial * 3) % 16;
            let ak_k = (trial % 4) >= 2;
            let d = ((trial * 7 + 5) % 26) as i32;
            let r_t = trial % 8;
            let sm = &sm16[mi];
            let rt = &routes_mini[r_t];
            for &(u, pv) in &CRIBS24 {
                let kv = stream[w + u];
                let ak_v = if ak_k { kry_pos[kv as usize] as i32 } else { kv as i32 };
                let akd = (ak_v + sm.sk * d).rem_euclid(26) as usize;
                // Find `c` with `dec_p_from_akd[c][akd] == pv`!
                let mut c_found = 255u8;
                for c in 0..26u8 {
                    if sm.dec_p_from_akd[c as usize][akd] == pv {
                        c_found = c;
                        break;
                    }
                }
                assert_ne!(c_found, 255);
                ct[rt[u] as usize] = c_found;
            }
        }

        // Brute force all `14` windows x `8` routes x `16` sm x `2` ak_k x `26` d!
        let mut bf_hits = 0usize;
        for w in 0..14usize {
            for rt in &routes_mini {
                for sm in sm16 {
                    for ak_k in [false, true] {
                        for d in 0..26i32 {
                            let mut ok = true;
                            for &(u, pv) in &CRIBS24 {
                                let kv = stream[w + u];
                                let ak_v = if ak_k { kry_pos[kv as usize] as i32 } else { kv as i32 };
                                let akd = (ak_v + sm.sk * d).rem_euclid(26) as usize;
                                if sm.dec_p_from_akd[ct[rt[u] as usize] as usize][akd] != pv {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok { bf_hits += 1; }
                        }
                    }
                }
            }
        }

        // Rolling 60-bit hash-join solver!
        let tbl = SigJoinTable::build_ene(&ct, &routes_mini, sm16);
        let mut hj_hits = 0usize;
        for ak_k in [false, true] {
            let mut vals = [0u8; 110];
            for i in 0..110 {
                vals[i] = if ak_k { kry_pos[stream[i] as usize] } else { stream[i] };
            }
            let mut sig = 0u64;
            for t in 21..33 {
                let diff = ((vals[t + 1] as i32) - (vals[t] as i32)).rem_euclid(26) as u64;
                sig = (sig << 5) | diff;
            }
            for w in 0..14usize {
                if w > 0 {
                    let t_new = w + 32;
                    let diff = ((vals[t_new + 1] as i32) - (vals[t_new] as i32)).rem_euclid(26) as u64;
                    sig = ((sig << 5) | diff) & MASK60;
                }
                for &(_, rm_id) in tbl.lookup_range(sig) {
                    let r_id = (rm_id >> 4) as usize;
                    let mi = (rm_id & 0xF) as usize;
                    let rt = &routes_mini[r_id];
                    let sm = &sm16[mi];
                    let req0 = sm.req_ak[ENE_PT[0] as usize][ct[rt[21] as usize] as usize] as i32;
                    let sk_d = (req0 - (vals[w + 21] as i32)).rem_euclid(26);
                    let mut bc_ok = true;
                    for j in 0..11 {
                        let u = BC_START + j;
                        let req_j = sm.req_ak[BC_PT[j] as usize][ct[rt[u] as usize] as usize] as i32;
                        if ((vals[w + u] as i32 + sk_d).rem_euclid(26)) != req_j {
                            bc_ok = false;
                            break;
                        }
                    }
                    if bc_ok { hj_hits += 1; }
                }
            }
        }
        assert_eq!(hj_hits, bf_hits, "60-bit rolling hash-join mismatch on trial {}", trial);
        checks += 1;
    }

    checks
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
    a_cross_key_sub_trans_hits: u64,
    a_holdout_bc_hits: u64,
    a_holdout_best_ene: usize,
    b_cross_key_trans_sub_hits: u64,
    best_a: Option<HitWitness>,
    best_b: Option<HitWitness>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a_cross_key_sub_trans_hits: 0,
            a_holdout_bc_hits: 0,
            a_holdout_best_ene: 0,
            b_cross_key_trans_sub_hits: 0,
            best_a: None,
            best_b: None,
        }
    }

    fn to_json(&self) -> String {
        let f_opt = |w: &Option<HitWitness>| w.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a_cross_key_sub_trans_hits\":{},\"a_holdout_bc_hits\":{},\"a_holdout_best_ene\":{},\"b_cross_key_trans_sub_hits\":{},\"best_a\":{},\"best_b\":{}}}",
            self.id,
            self.a_cross_key_sub_trans_hits,
            self.a_holdout_bc_hits,
            self.a_holdout_best_ene,
            self.b_cross_key_trans_sub_hits,
            f_opt(&self.best_a),
            f_opt(&self.best_b),
        )
    }
}

fn solve_single_job(
    job_id: &str,
    ct: &[u8; N],
    routes: &[[u8; N]],
    route_names: &[String],
    streams: &[(String, Vec<u8>)],
    diags: &[DiagonalTask],
    prim_b_windows: &[PrimaryWindow97],
    cross_ops: &[CrossOp4],
    sm16: &[ShiftModel16],
    m32: &[Model32ZeroShift],
    kry_pos: &[u8; 26],
    b_ene5: &FastRouteBuckets5,
    lm: &LmModels,
    n_threads: usize,
) -> JobSummary {
    let ene_join = SigJoinTable::build_ene(ct, routes, sm16);
    let bc_join = SigJoinTable::build_bc(ct, routes, sm16);

    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    // ========================================================================
    // PHASE 1: Part A (`CrossKey -> Trans` across ALL ~4.6M 2-layer windows x 832 models x 105,982 routes
    //                  + `BC -> ENE` 50-bit blind holdout on primary/anomaly-lag diagonals!)
    // ========================================================================

    let next_d = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_d;
            let p_mtx = &partials[tid];
            let ej_ref = &ene_join;
            let bj_ref = &bc_join;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut k_raw = Vec::with_capacity(1024);
                let mut vals = Vec::with_capacity(1024);

                loop {
                    let d_start = next_ref.fetch_add(16, Ordering::Relaxed);
                    if d_start >= diags.len() { break; }
                    let d_end = (d_start + 16).min(diags.len());

                    for dt in &diags[d_start..d_end] {
                        let sa = &streams[dt.a_idx].1;
                        let sb = &streams[dt.b_idx].1;
                        let ld = dt.len_diag;
                        let n_win = ld - N + 1;

                        for op in cross_ops {
                            k_raw.clear();
                            for t in 0..ld {
                                k_raw.push(op.tbl[sa[dt.s1_0 + t] as usize][sb[dt.s2_0 + t] as usize]);
                            }

                            for ak_k in [false, true] {
                                let ak_nm = if ak_k { "KRY" } else { "STD" };
                                vals.clear();
                                if ak_k {
                                    for &kv in &k_raw { vals.push(kry_pos[kv as usize]); }
                                } else {
                                    vals.extend_from_slice(&k_raw);
                                }

                                // 1. Rolling 60-bit ENE difference scan (`u = 21..34`)!
                                let mut sig60 = 0u64;
                                for t in 21..33 {
                                    let diff = ((vals[t + 1] as i32) - (vals[t] as i32)).rem_euclid(26) as u64;
                                    sig60 = (sig60 << 5) | diff;
                                }
                                for w in 0..n_win {
                                    if w > 0 {
                                        let tn = w + 32;
                                        let diff = ((vals[tn + 1] as i32) - (vals[tn] as i32)).rem_euclid(26) as u64;
                                        sig60 = ((sig60 << 5) | diff) & MASK60;
                                    }
                                    for &(_, rm_id) in ej_ref.lookup_range(sig60) {
                                        let r_id = (rm_id >> 4) as usize;
                                        let mi = (rm_id & 0xF) as usize;
                                        let rt = &routes[r_id];
                                        let sm = &sm16[mi];
                                        let req21 = sm.req_ak[ENE_PT[0] as usize][ct[rt[21] as usize] as usize] as i32;
                                        let sk_d = (req21 - (vals[w + 21] as i32)).rem_euclid(26);
                                        let mut bc_ok = true;
                                        for j in 0..11 {
                                            let u = BC_START + j;
                                            let req_j = sm.req_ak[BC_PT[j] as usize][ct[rt[u] as usize] as usize] as i32;
                                            if ((vals[w + u] as i32 + sk_d).rem_euclid(26)) != req_j {
                                                bc_ok = false;
                                                break;
                                            }
                                        }
                                        if bc_ok {
                                            rep.a_cross_key_sub_trans_hits += 1;
                                            let mut pt = [0u8; N];
                                            for u in 0..N {
                                                let akd = ((vals[w + u] as i32 + sk_d).rem_euclid(26)) as usize;
                                                pt[u] = sm.dec_p_from_akd[ct[rt[u] as usize] as usize][akd];
                                            }
                                            let ull = lm.score_unk73(&pt);
                                            if rep.best_a.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                let d_shift = (sm.sk * sk_d).rem_euclid(26);
                                                let k_str: String = k_raw[w..w + N].iter().map(|&v| (b'A' + v) as char).collect();
                                                rep.best_a = Some(HitWitness {
                                                    family: "PartA_TwoLayerCrossKey_SubTrans",
                                                    desc: format!(
                                                        "A/SubTrans/{}/s1={}/s2={}/{}/ac={}/ap={}/ak={}/sp={}/sk={}/d={}/rt={}",
                                                        dt.pair_name, dt.s1_0 + w, dt.s2_0 + w, op.name,
                                                        sm.ac_nm, sm.ap_nm, ak_nm, sm.sp, sm.sk, d_shift, route_names[r_id]
                                                    ),
                                                    key_spec: format!(
                                                        "k97={};ac={};ap={};ak={};sp={};sk={};d={};order=SubTrans",
                                                        k_str, sm.ac_nm, sm.ap_nm, ak_nm, sm.sp, sm.sk, d_shift
                                                    ),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    unk_ll: ull,
                                                    pt,
                                                });
                                            }
                                        }
                                    }
                                }

                                // 2. Blind Holdout (`BC` 50-bit 10-difference signature ONLY -> score `ENE`!)
                                if dt.is_holdout_primary {
                                    let mut sig50 = 0u64;
                                    for t in 63..73 {
                                        let diff = ((vals[t + 1] as i32) - (vals[t] as i32)).rem_euclid(26) as u64;
                                        sig50 = (sig50 << 5) | diff;
                                    }
                                    for w in 0..n_win {
                                        if w > 0 {
                                            let tn = w + 72;
                                            let diff = ((vals[tn + 1] as i32) - (vals[tn] as i32)).rem_euclid(26) as u64;
                                            sig50 = ((sig50 << 5) | diff) & MASK50;
                                        }
                                        for &(_, rm_id) in bj_ref.lookup_range(sig50) {
                                            let r_id = (rm_id >> 4) as usize;
                                            let mi = (rm_id & 0xF) as usize;
                                            let rt = &routes[r_id];
                                            let sm = &sm16[mi];
                                            let req63 = sm.req_ak[BC_PT[0] as usize][ct[rt[63] as usize] as usize] as i32;
                                            let sk_d = (req63 - (vals[w + 63] as i32)).rem_euclid(26);
                                            rep.a_holdout_bc_hits += 1;
                                            let mut ene_m = 0usize;
                                            for i in 0..13 {
                                                let u = ENE_START + i;
                                                let akd = ((vals[w + u] as i32 + sk_d).rem_euclid(26)) as usize;
                                                if sm.dec_p_from_akd[ct[rt[u] as usize] as usize][akd] == ENE_PT[i] {
                                                    ene_m += 1;
                                                }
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
                }
            });
        }
    });

    // ========================================================================
    // PHASE 2: Part B (`Trans -> CrossKey` across primary synced & anomaly-lag 97-char windows
    //                  x 32 `d=0` models x ALL 105,982 routes via 5-crib CSR route index!)
    // ========================================================================

    let next_b = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_b;
            let p_mtx = &partials[tid];

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut tr = [0u8; N];
                let mut pos_e = [0usize; 32];
                let mut pos_a = [0usize; 32];

                loop {
                    let b_start = next_ref.fetch_add(32, Ordering::Relaxed);
                    if b_start >= prim_b_windows.len() { break; }
                    let b_end = (b_start + 32).min(prim_b_windows.len());

                    for pw in &prim_b_windows[b_start..b_end] {
                        for m in m32 {
                            let mut ne = 0usize;
                            let mut na = 0usize;
                            let mut mask_s = 0u128;
                            let mut mask_t = 0u128;
                            let mut mask_n = 0u128;

                            for z in 0..N {
                                let p = m.dec_p[ct[z] as usize][pw.k[z] as usize];
                                tr[z] = p;
                                match p {
                                    4 => { if ne < 32 { pos_e[ne] = z; ne += 1; } }
                                    0 => { if na < 32 { pos_a[na] = z; na += 1; } }
                                    18 => { mask_s |= 1u128 << z; }
                                    19 => { mask_t |= 1u128 << z; }
                                    13 => { mask_n |= 1u128 << z; }
                                    _ => {}
                                }
                            }

                            if ne > 0 && na > 0 && mask_s != 0 && mask_t != 0 && mask_n != 0 {
                                for ie in 0..ne {
                                    let z21 = pos_e[ie];
                                    for ia in 0..na {
                                        let z22 = pos_a[ia];
                                        if z21 == z22 { continue; }
                                        for &pack in b_ene5.slice(z21, z22) {
                                            let z23 = ((pack >> 20) & 0x7F) as usize;
                                            let z24 = ((pack >> 27) & 0x7F) as usize;
                                            let z25 = ((pack >> 34) & 0x7F) as usize;
                                            if (((mask_s >> z23) & (mask_t >> z24) & (mask_n >> z25)) & 1) == 0 {
                                                continue;
                                            }
                                            let r_id = (pack & 0xF_FFFF) as usize;
                                            let rt = &routes[r_id];
                                            let mut ok = true;
                                            for ci in 5..24 {
                                                let (u, pv) = CRIBS24[ci];
                                                if tr[rt[u] as usize] != pv {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if ok {
                                                rep.b_cross_key_trans_sub_hits += 1;
                                                let mut pt = [0u8; N];
                                                for u in 0..N { pt[u] = tr[rt[u] as usize]; }
                                                let ull = lm.score_unk73(&pt);
                                                if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                    let k_str: String = pw.k.iter().map(|&v| (b'A' + v) as char).collect();
                                                    let parts: Vec<&str> = m.desc.split('_').collect();
                                                    let (sp, sk) = match parts[3] {
                                                        "P+K" => (1, 1),
                                                        "P-K" => (1, -1),
                                                        "-P+K" => (-1, 1),
                                                        _ => (-1, -1),
                                                    };
                                                    rep.best_b = Some(HitWitness {
                                                        family: "PartB_TwoLayerCrossKey_TransSub",
                                                        desc: format!("B/TransSub/{}/{}/{}/rt={}", pw.desc, pw.op_name, m.desc, route_names[r_id]),
                                                        key_spec: format!(
                                                            "k97={};ac={};ap={};ak={};sp={};sk={};d=0;order=TransSub",
                                                            k_str, parts[0], parts[1], parts[2], sp, sk
                                                        ),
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
                }
            });
        }
    });

    let mut out = JobSummary::new(job_id.to_string());
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        out.a_cross_key_sub_trans_hits += loc.a_cross_key_sub_trans_hits;
        out.a_holdout_bc_hits += loc.a_holdout_bc_hits;
        if loc.a_holdout_best_ene > out.a_holdout_best_ene {
            out.a_holdout_best_ene = loc.a_holdout_best_ene;
        }
        out.b_cross_key_trans_sub_hits += loc.b_cross_key_trans_sub_hits;
        if let Some(w) = loc.best_a {
            if out.best_a.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_a = Some(w); }
        }
        if let Some(w) = loc.best_b {
            if out.best_b.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_b = Some(w); }
        }
    }
    out
}

fn is_anomaly_delta(d: usize) -> bool {
    matches!(d, 0 | 1 | 2 | 4 | 5 | 7 | 11 | 15 | 25 | 28 | 31 | 32 | 57 | 59 | 115 | 116)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_path = String::new();
    let mut route_names_path = String::new();
    let mut streams_path = String::new();
    let mut pairs_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--route_names" => { route_names_path = args[i + 1].clone(); i += 2; }
            "--streams" => { streams_path = args[i + 1].clone(); i += 2; }
            "--pairs" => { pairs_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let lm = LmModels::load(&lm_path);
    let (cross_ops, kry, kry_pos) = build_4_cross_ops();
    let sm16 = build_16_shift_models(&kry, &kry_pos);
    let m32 = build_32_zero_shift_models(&sm16, &kry_pos);

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&sm16, &m32, &kry_pos);
    println!(
        "  [Rust] Startup exactness oracles PASS ({}/{} checks incl. 60-bit rolling hash-join vs 832-model brute-force in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut streams: Vec<(String, Vec<u8>)> = Vec::new();
    for line in BufReader::new(File::open(&streams_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 2);
        let bytes: Vec<u8> = cols[1].bytes().map(|b| b - b'A').collect();
        streams.push((cols[0].to_string(), bytes));
    }

    // Read pair specs: `pair_name \t a_idx \t b_idx \t mode`
    // where `mode == "all"` (all `(s1, s2)` pairs), `"self_pos_lags"` (`s2 > s1`), or `"synced"` (`s1 == s2`)!
    let mut diags: Vec<DiagonalTask> = Vec::new();
    let mut prim_b_windows: Vec<PrimaryWindow97> = Vec::new();
    let mut total_part_a_windows: u64 = 0;

    for line in BufReader::new(File::open(&pairs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 4);
        let p_nm = cols[0].to_string();
        let ai: usize = cols[1].parse().unwrap();
        let bi: usize = cols[2].parse().unwrap();
        let mode = cols[3];
        let la = streams[ai].1.len();
        let lb = streams[bi].1.len();
        assert!(la >= N && lb >= N);

        match mode {
            "all" => {
                // `s1_0 == 0, s2_0 in 0..=lb-N` + `s2_0 == 0, s1_0 in 1..=la-N`
                for s2_0 in 0..=(lb - N) {
                    let ld = la.min(lb - s2_0);
                    let hp = is_anomaly_delta(s2_0);
                    total_part_a_windows += ((ld - N + 1) as u64) * 4;
                    diags.push(DiagonalTask {
                        pair_name: p_nm.clone(), a_idx: ai, b_idx: bi, s1_0: 0, s2_0, len_diag: ld, is_holdout_primary: hp,
                    });
                }
                for s1_0 in 1..=(la - N) {
                    let ld = (la - s1_0).min(lb);
                    let hp = is_anomaly_delta(s1_0);
                    total_part_a_windows += ((ld - N + 1) as u64) * 4;
                    diags.push(DiagonalTask {
                        pair_name: p_nm.clone(), a_idx: ai, b_idx: bi, s1_0, s2_0: 0, len_diag: ld, is_holdout_primary: hp,
                    });
                }
            }
            "self_pos_lags" => {
                for lag in 1..=(lb - N) {
                    let ld = la.min(lb - lag);
                    let hp = is_anomaly_delta(lag);
                    total_part_a_windows += ((ld - N + 1) as u64) * 4;
                    diags.push(DiagonalTask {
                        pair_name: p_nm.clone(), a_idx: ai, b_idx: bi, s1_0: 0, s2_0: lag, len_diag: ld, is_holdout_primary: hp,
                    });
                }
            }
            "synced" => {
                let ld = la.min(lb);
                total_part_a_windows += ((ld - N + 1) as u64) * 4;
                diags.push(DiagonalTask {
                    pair_name: p_nm.clone(), a_idx: ai, b_idx: bi, s1_0: 0, s2_0: 0, len_diag: ld, is_holdout_primary: true,
                });
            }
            other => panic!("Unknown pair mode: {}", other),
        }

        // Populate Part B primary windows (`s1 == s2` synced all windows, plus anomaly lags at structural starts `0, 56, 63, 115, end-N`)!
        let sa = &streams[ai].1;
        let sb = &streams[bi].1;
        if mode != "self_pos_lags" {
            let ld = la.min(lb);
            // Sample every window on `434` / `synced`, or step 1 on all synced diagonals!
            for w in 0..=(ld - N) {
                for op in &cross_ops {
                    let mut k = [0u8; N];
                    for t in 0..N { k[t] = op.tbl[sa[w + t] as usize][sb[w + t] as usize]; }
                    prim_b_windows.push(PrimaryWindow97 {
                        desc: format!("{}/sync_w={}", p_nm, w),
                        op_name: op.name,
                        k,
                    });
                }
            }
        }
        for &lag in &[1usize, 2, 4, 5, 7, 11, 15, 25, 28, 31, 32, 57, 59, 115, 116] {
            if lag + N <= lb {
                let max_w = (la - N).min(lb - lag - N);
                let mut starts = vec![0usize, max_w];
                for &st in &[4usize, 14, 24, 31, 56, 63, 89, 115, 336, 432] {
                    if st <= max_w { starts.push(st); }
                }
                starts.sort_unstable();
                starts.dedup();
                for w in starts {
                    for op in &cross_ops {
                        let mut k = [0u8; N];
                        for t in 0..N { k[t] = op.tbl[sa[w + t] as usize][sb[w + lag + t] as usize]; }
                        prim_b_windows.push(PrimaryWindow97 {
                            desc: format!("{}/s1={}_s2={}", p_nm, w, w + lag),
                            op_name: op.name,
                            k,
                        });
                    }
                }
            }
        }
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

    let b_ene5 = FastRouteBuckets5::build(&routes, 21, 22, 23, 24, 25);
    println!(
        "  [Rust] Prepared {} 2-layer diagonals ({} Part-A cross-key windows x 832 models x {} routes) & {} Part-B primary windows",
        diags.len(), total_part_a_windows, n_routes, prim_b_windows.len()
    );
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
            jid, ct, &routes, &route_names, &streams, &diags, &prim_b_windows,
            &cross_ops, &sm16, &m32, &kry_pos, &b_ene5, &lm, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!(
        "  [Rust] Solved {} jobs across {} 2-layer cross-tableau keys x {} routes in {:.2}s",
        jobs.len(), total_part_a_windows, n_routes, t_run.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_diagonals\": {},", diags.len()).unwrap();
    writeln!(out, "  \"n_part_a_cross_key_windows\": {},", total_part_a_windows).unwrap();
    writeln!(out, "  \"n_part_b_primary_windows\": {},", prim_b_windows.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
