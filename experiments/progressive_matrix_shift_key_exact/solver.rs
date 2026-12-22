// H306: Exact Zero-Loss Verification of Progressive Matrix-Shift, Row-Shifted Right-Tableau
//       (incl. Row-N Extra-L), and Sheared K3-Matrix Non-Periodic 97-Char Key Generators
//       (`"Original Matrix + Shifts"` Key-Generator Model) x 105,982-Route Transposition Bank:
//   - Part A (`MatrixKey -> Trans`): ALL ~3.2M+ non-periodic 97-char matrix-shift key windows
//             across M1 (26-letter progressive pass-shifted matrices), M2 (keyword/anomaly/shear
//             row-shifted 26x26, 26x30 & Extra-L Right-Tableau column/boustrophedon/diagonal reads),
//             and M3 (row-sheared & anomaly-shifted K3 14x24, 24x14, 42x8, 8x42 matrices)
//             x ALL 832 `{STD, KRY}^3 x 4 signs x 26 shifts` models x ALL 105,982 routes
//             via exact 60-bit 12-difference rolling hash-join + strict `BC -> ENE` 50-bit holdout!
//   - Part B (`Trans -> MatrixKey`): Primary `w = 0` leading 97-char keys across M1, M2, M3
//             x 32 `{STD, KRY}^3 x 4 signs` (`d = 0`) models x ALL 105,982 routes via
//             L2-resident 64-bit 5-crib CSR route index!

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

#[derive(Clone)]
struct Model32ZeroShift {
    desc: String,
    enc: [[u8; 26]; 26],
    dec_p: [[u8; 26]; 26],
}

fn build_32_zero_shift_models(sm16: &[ShiftModel16], kry_pos: &[u8; 26]) -> Vec<Model32ZeroShift> {
    let mut out = Vec::with_capacity(32);
    for sm in sm16 {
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
    out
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

#[derive(Clone)]
struct MatrixStream {
    fam: u8, // 0 = M1 (26-letter progressive matrix), 1 = M2 (Row-shifted Right-Tableau), 2 = M3 (Sheared K3 Matrix)
    name: String,
    is_prim: bool, // evaluate `w == 0` in holdout & Part B (`Trans -> MatrixKey`)
    bytes: Vec<u8>,
}

fn run_startup_oracles(sm16: &[ShiftModel16], m32: &[Model32ZeroShift], kry_pos: &[u8; 26]) -> usize {
    let mut checks = 0usize;
    for m in m32 {
        for p in 0..26usize {
            for k in 0..26usize {
                let c = m.enc[p][k] as usize;
                assert_eq!(m.dec_p[c][k] as usize, p);
            }
        }
        checks += 1;
    }

    let mut rng = 0x2990_2026_ABCD_4321u64;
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

    let mut stream = [0u8; 108];
    for i in 0..108 { stream[i] = (next_u() % 26) as u8; }

    for trial in 0..10usize {
        let mut ct = [0u8; N];
        for i in 0..N { ct[i] = (next_u() % 26) as u8; }
        if trial % 2 == 0 {
            let w = trial % 12;
            let mi = (trial * 5) % 16;
            let ak_k = (trial % 4) >= 2;
            let d = ((trial * 11 + 3) % 26) as i32;
            let sm = &sm16[mi];
            let rt = &routes_mini[trial % 8];
            for &(u, pv) in &CRIBS24 {
                let kv = stream[w + u];
                let ak_v = if ak_k { kry_pos[kv as usize] as i32 } else { kv as i32 };
                let akd = (ak_v + sm.sk * d).rem_euclid(26) as usize;
                let c = (0..26u8).find(|&c| sm.dec_p_from_akd[c as usize][akd] == pv).unwrap();
                ct[rt[u] as usize] = c;
            }
        }
        let mut bf_hits = 0usize;
        for w in 0..12usize {
            for rt in &routes_mini {
                for sm in sm16 {
                    for ak_k in [false, true] {
                        for d in 0..26i32 {
                            let ok = CRIBS24.iter().all(|&(u, pv)| {
                                let kv = stream[w + u];
                                let ak_v = if ak_k { kry_pos[kv as usize] as i32 } else { kv as i32 };
                                let akd = (ak_v + sm.sk * d).rem_euclid(26) as usize;
                                sm.dec_p_from_akd[ct[rt[u] as usize] as usize][akd] == pv
                            });
                            if ok { bf_hits += 1; }
                        }
                    }
                }
            }
        }
        let tbl = SigJoinTable::build_ene(&ct, &routes_mini, sm16);
        let mut hj_hits = 0usize;
        for ak_k in [false, true] {
            let mut vals = [0u8; 108];
            for i in 0..108 { vals[i] = if ak_k { kry_pos[stream[i] as usize] } else { stream[i] }; }
            let mut sig = 0u64;
            for t in 21..33 {
                sig = (sig << 5) | (((vals[t + 1] as i32) - (vals[t] as i32)).rem_euclid(26) as u64);
            }
            for w in 0..12usize {
                if w > 0 {
                    let tn = w + 32;
                    sig = ((sig << 5) | (((vals[tn + 1] as i32) - (vals[tn] as i32)).rem_euclid(26) as u64)) & MASK60;
                }
                for &(_, rm_id) in tbl.lookup_range(sig) {
                    let rt = &routes_mini[(rm_id >> 4) as usize];
                    let sm = &sm16[(rm_id & 0xF) as usize];
                    let req0 = sm.req_ak[ENE_PT[0] as usize][ct[rt[21] as usize] as usize] as i32;
                    let sk_d = (req0 - (vals[w + 21] as i32)).rem_euclid(26);
                    let bc_ok = (0..11).all(|j| {
                        let u = BC_START + j;
                        let req_j = sm.req_ak[BC_PT[j] as usize][ct[rt[u] as usize] as usize] as i32;
                        ((vals[w + u] as i32 + sk_d).rem_euclid(26)) == req_j
                    });
                    if bc_ok { hj_hits += 1; }
                }
            }
        }
        assert_eq!(hj_hits, bf_hits);
        checks += 1;
    }
    checks
}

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
    a_m1_prog26_hits: u64,
    a_m2_shifted_tableau_hits: u64,
    a_m3_sheared_k3_hits: u64,
    a_holdout_bc_hits: u64,
    a_holdout_best_ene: usize,
    b_trans_sub_hits: u64,
    best_a: Option<HitWitness>,
    best_b: Option<HitWitness>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a_m1_prog26_hits: 0,
            a_m2_shifted_tableau_hits: 0,
            a_m3_sheared_k3_hits: 0,
            a_holdout_bc_hits: 0,
            a_holdout_best_ene: 0,
            b_trans_sub_hits: 0,
            best_a: None,
            best_b: None,
        }
    }

    fn to_json(&self) -> String {
        let f_opt = |w: &Option<HitWitness>| w.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a_m1_prog26_hits\":{},\"a_m2_shifted_tableau_hits\":{},\"a_m3_sheared_k3_hits\":{},\"a_holdout_bc_hits\":{},\"a_holdout_best_ene\":{},\"b_trans_sub_hits\":{},\"best_a\":{},\"best_b\":{}}}",
            self.id,
            self.a_m1_prog26_hits,
            self.a_m2_shifted_tableau_hits,
            self.a_m3_sheared_k3_hits,
            self.a_holdout_bc_hits,
            self.a_holdout_best_ene,
            self.b_trans_sub_hits,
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
    mstreams: &[MatrixStream],
    prim_indices: &[usize],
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

    // PHASE 1: Part A (`MatrixKey -> Trans` across ALL matrix-shift streams x 832 models x 105,982 routes + Holdout)
    let next_s = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_s;
            let p_mtx = &partials[tid];
            let ej_ref = &ene_join;
            let bj_ref = &bc_join;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut vals = Vec::with_capacity(1024);

                loop {
                    let s_start = next_ref.fetch_add(64, Ordering::Relaxed);
                    if s_start >= mstreams.len() { break; }
                    let s_end = (s_start + 64).min(mstreams.len());

                    for ms in &mstreams[s_start..s_end] {
                        let ls = ms.bytes.len();
                        let n_win = ls - N + 1;

                        for ak_k in [false, true] {
                            let ak_nm = if ak_k { "KRY" } else { "STD" };
                            vals.clear();
                            if ak_k {
                                for &kv in &ms.bytes { vals.push(kry_pos[kv as usize]); }
                            } else {
                                vals.extend_from_slice(&ms.bytes);
                            }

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
                                        match ms.fam {
                                            0 => rep.a_m1_prog26_hits += 1,
                                            1 => rep.a_m2_shifted_tableau_hits += 1,
                                            _ => rep.a_m3_sheared_k3_hits += 1,
                                        }
                                        let mut pt = [0u8; N];
                                        for u in 0..N {
                                            let akd = ((vals[w + u] as i32 + sk_d).rem_euclid(26)) as usize;
                                            pt[u] = sm.dec_p_from_akd[ct[rt[u] as usize] as usize][akd];
                                        }
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_a.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                            let d_shift = (sm.sk * sk_d).rem_euclid(26);
                                            let k_str: String = ms.bytes[w..w + N].iter().map(|&v| (b'A' + v) as char).collect();
                                            let fam_s = match ms.fam {
                                                0 => "PartA_M1_ProgressiveMatrix26_SubTrans",
                                                1 => "PartA_M2_RowShiftedTableau_SubTrans",
                                                _ => "PartA_M3_ShearedK3Matrix_SubTrans",
                                            };
                                            rep.best_a = Some(HitWitness {
                                                family: fam_s,
                                                desc: format!(
                                                    "A/SubTrans/{}/w={}/ac={}/ap={}/ak={}/sp={}/sk={}/d={}/rt={}",
                                                    ms.name, w, sm.ac_nm, sm.ap_nm, ak_nm, sm.sp, sm.sk, d_shift, route_names[r_id]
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

                            // Holdout (`w == 0` on `is_prim` streams: select ONLY on `BC` 50-bit signature, score `ENE`!)
                            if ms.is_prim {
                                let mut sig50 = 0u64;
                                for t in 63..73 {
                                    let diff = ((vals[t + 1] as i32) - (vals[t] as i32)).rem_euclid(26) as u64;
                                    sig50 = (sig50 << 5) | diff;
                                }
                                let sig50 = sig50 & MASK50;
                                for &(_, rm_id) in bj_ref.lookup_range(sig50) {
                                    let r_id = (rm_id >> 4) as usize;
                                    let mi = (rm_id & 0xF) as usize;
                                    let rt = &routes[r_id];
                                    let sm = &sm16[mi];
                                    let req63 = sm.req_ak[BC_PT[0] as usize][ct[rt[63] as usize] as usize] as i32;
                                    let sk_d = (req63 - (vals[63] as i32)).rem_euclid(26);
                                    rep.a_holdout_bc_hits += 1;
                                    let mut ene_m = 0usize;
                                    for i in 0..13 {
                                        let u = ENE_START + i;
                                        let akd = ((vals[u] as i32 + sk_d).rem_euclid(26)) as usize;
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
            });
        }
    });

    // PHASE 2: Part B (`Trans -> MatrixKey` across primary `w = 0` keys x 32 `d=0` models x 105,982 routes!)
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
                    if b_start >= prim_indices.len() { break; }
                    let b_end = (b_start + 32).min(prim_indices.len());

                    for &si in &prim_indices[b_start..b_end] {
                        let ms = &mstreams[si];
                        let k = &ms.bytes[..N];

                        for m in m32 {
                            let mut ne = 0usize;
                            let mut na = 0usize;
                            let mut mask_s = 0u128;
                            let mut mask_t = 0u128;
                            let mut mask_n = 0u128;

                            for z in 0..N {
                                let p = m.dec_p[ct[z] as usize][k[z] as usize];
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
                                                rep.b_trans_sub_hits += 1;
                                                let mut pt = [0u8; N];
                                                for u in 0..N { pt[u] = tr[rt[u] as usize]; }
                                                let ull = lm.score_unk73(&pt);
                                                if rep.best_b.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                    let k_str: String = k.iter().map(|&v| (b'A' + v) as char).collect();
                                                    let parts: Vec<&str> = m.desc.split('_').collect();
                                                    let (sp, sk) = match parts[3] {
                                                        "P+K" => (1, 1),
                                                        "P-K" => (1, -1),
                                                        "-P+K" => (-1, 1),
                                                        _ => (-1, -1),
                                                    };
                                                    rep.best_b = Some(HitWitness {
                                                        family: "PartB_MatrixShiftKey_TransSub",
                                                        desc: format!("B/TransSub/{}/w=0/{}/rt={}", ms.name, m.desc, route_names[r_id]),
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
        out.a_m1_prog26_hits += loc.a_m1_prog26_hits;
        out.a_m2_shifted_tableau_hits += loc.a_m2_shifted_tableau_hits;
        out.a_m3_sheared_k3_hits += loc.a_m3_sheared_k3_hits;
        out.a_holdout_bc_hits += loc.a_holdout_bc_hits;
        if loc.a_holdout_best_ene > out.a_holdout_best_ene {
            out.a_holdout_best_ene = loc.a_holdout_best_ene;
        }
        out.b_trans_sub_hits += loc.b_trans_sub_hits;
        if let Some(w) = loc.best_a {
            if out.best_a.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_a = Some(w); }
        }
        if let Some(w) = loc.best_b {
            if out.best_b.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_b = Some(w); }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_path = String::new();
    let mut route_names_path = String::new();
    let mut streams_path = String::new();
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
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let lm = LmModels::load(&lm_path);
    let (sm16, kry_pos) = build_16_shift_models();
    let m32 = build_32_zero_shift_models(&sm16, &kry_pos);

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&sm16, &m32, &kry_pos);
    println!("  [Rust] Startup exactness oracles PASS ({}/{} checks in {:.3}s)", ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut mstreams: Vec<MatrixStream> = Vec::new();
    let mut prim_indices: Vec<usize> = Vec::new();
    let mut total_windows: u64 = 0;

    for line in BufReader::new(File::open(&streams_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 4);
        let fam: u8 = cols[0].parse().unwrap();
        let is_prim = cols[1] == "1";
        let name = cols[2].to_string();
        let bytes: Vec<u8> = cols[3].bytes().map(|b| b - b'A').collect();
        assert!(bytes.len() >= N);
        total_windows += (bytes.len() - N + 1) as u64;
        if is_prim {
            prim_indices.push(mstreams.len());
        }
        mstreams.push(MatrixStream { fam, name, is_prim, bytes });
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
        "  [Rust] Loaded {} matrix-shift streams ({} Part-A windows x 832 models x {} routes) & {} Part-B primary w=0 keys",
        mstreams.len(), total_windows, n_routes, prim_indices.len()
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
            jid, ct, &routes, &route_names, &mstreams, &prim_indices,
            &sm16, &m32, &kry_pos, &b_ene5, &lm, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!(
        "  [Rust] Solved {} jobs across {} matrix-shift key windows x {} routes in {:.2}s",
        jobs.len(), total_windows, n_routes, t_run.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_matrix_streams\": {},", mstreams.len()).unwrap();
    writeln!(out, "  \"n_part_a_windows\": {},", total_windows).unwrap();
    writeln!(out, "  \"n_part_b_primary_keys\": {},", prim_indices.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
