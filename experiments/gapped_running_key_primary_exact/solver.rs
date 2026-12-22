//! H300: Exact Zero-False-Negative Verification of Gapped / Interrupted Primary-Source Running Keys:
//!   - Part A (`RK -> Trans` Corpus-Wide O(1) First-Difference Hash-Join):
//!       * Covers ALL 105,982 classical & physical transposition routes x ALL 32 `{STD, KRYPTOS}^3 x 4 signs`
//!         x ALL 26 constant indicator shifts `d in Z_26` (= 832 shift-equations) x BOTH key directions (`fwd/rev`)
//!         x UNBOUNDED corpus-wide inter-crib gap `\Delta in (-\infty, +\infty)` (any word/line/paragraph/page jump
//!         or two-document split key across the ~3.0M-char primary-source corpus!).
//!   - Part B (`Trans -> RK` & Non-Contiguous Position Maps):
//!       * B1: Canonical 92 maps + extended non-92 `Trans -> RK` classical maps x 832 models x unbounded `\Delta`.
//!       * B2: Canonical 92 maps x 832 models x simultaneous intra-crib typo tolerance (`ENE >= 12/13` AND `BC >= 10/11`)
//!             across wide word/line/paragraph gaps `\Delta in [-256, +256]` via exact 2-half Pigeonhole indexing.
//!   - Part C (Arbitrary Unknown `26!` Shared Alphabet `A in S_26` x 26 Shifts x `{Vig, Beau, Var}` x 92 Maps):
//!       * Tests 40 non-zero word/phrase & panel-line inter-crib jumps `\Delta in ([-16..+16] \ {0}) U {+-24, +-30, +-31, +-62}`
//!         across all core primary streams via exact `Aff(1, 2p)` gauge-reduced (`d'=0`, `Z_{2p}^x` orbits `{0, 1, 2, p}`)
//!         + homogeneous `GF(2)` parity-weight + `GF(p)` multiplicity-2 RREF + domain-propagation CSP (`UNKNOWN = 0`,
//!         verified at startup against 200 exhaustive `6! x 6 = 4,320` brute-force trials on `M = 2*3 = 6`!).

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19]; // EASTNORTHEAST (0-based 21..34)
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];          // BERLINCLOCK   (0-based 63..74)
const CRIB24_PT: [u8; 24] = [
    4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19,
    1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10,
];
const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

const PART_C_GAPS: [isize; 40] = [
    -62, -31, -30, -24,
    -16, -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    24, 30, 31, 62,
];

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

#[derive(Clone, Copy)]
struct Alpha26 {
    name: &'static str,
    to_idx: [u8; 26],
    to_char: [u8; 26],
}

impl Alpha26 {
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

/// 32 Tableau-Sign Models: `r_C(C) == sp * r_P(P) + sk * r_K(K) + d (mod 26)`
/// Isolating `r_K(K)`: `r_K(K) == (sk * r_C(C) - (sk * sp) * r_P(P) + d_prime) mod 26`,
/// where `d_prime = (-sk * d) mod 26` and `d = (-sk * d_prime) mod 26`!
/// Decoding `P` from `(C, K, d_prime)`:
/// `r_P(P) == (sk * sp) * (sk * r_C(C) - r_K(K) + d_prime) == (sp * r_C(C) - (sp * sk) * r_K(K) + sp * sk * d_prime) mod 26`.
#[derive(Clone, Copy)]
struct Model32 {
    id: usize,
    ac: usize,
    ap: usize,
    ak: usize,
    sp: i32,
    sk: i32,
}

impl Model32 {
    fn build_all() -> Vec<Self> {
        let mut out = Vec::with_capacity(32);
        let signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
        let mut id = 0usize;
        for ac in 0..2 {
            for ap in 0..2 {
                for ak in 0..2 {
                    for &(sp, sk) in &signs {
                        out.push(Self { id, ac, ap, ak, sp, sk });
                        id += 1;
                    }
                }
            }
        }
        out
    }

    fn label(&self, alphas: &[Alpha26; 2]) -> String {
        let s_str = match (self.sp, self.sk) {
            (1, 1) => "Vig(++ )",
            (-1, 1) => "Beau(-+)",
            (1, -1) => "Var(+-)",
            _ => "Comp(--)",
        };
        format!("C:{}/P:{}/K:{}/{}", alphas[self.ac].name, alphas[self.ap].name, alphas[self.ak].name, s_str.trim())
    }

    #[inline(always)]
    fn req_v(&self, c_std: u8, p_std: u8, alphas: &[Alpha26; 2]) -> u8 {
        let rc = alphas[self.ac].to_idx[c_std as usize] as i32;
        let rp = alphas[self.ap].to_idx[p_std as usize] as i32;
        let v = self.sk * rc - (self.sk * self.sp) * rp;
        v.rem_euclid(26) as u8
    }

    #[inline(always)]
    fn dec_p(&self, c_std: u8, k_std: u8, d_prime: u8, alphas: &[Alpha26; 2]) -> u8 {
        let rc = alphas[self.ac].to_idx[c_std as usize] as i32;
        let rk = alphas[self.ak].to_idx[k_std as usize] as i32;
        let inner = self.sk * rc - rk + (d_prime as i32);
        let rp = ((self.sk * self.sp) * inner).rem_euclid(26) as usize;
        alphas[self.ap].to_char[rp]
    }
}

#[derive(Clone)]
struct StreamData {
    id: usize,
    name: String,
    part_c_core: bool,
    raw: Vec<u8>,       // 0..25 STD
    rk_idx: [Vec<u8>; 2], // pre-mapped through STD (`ak=0`) and KRYPTOS (`ak=1`)
}

#[derive(Clone)]
struct Map97 {
    id: usize,
    label: String,
    is_canonical_92: bool,
    c_pos: [usize; N],
    k_pos: [usize; N],
    c24: [usize; 24],
    k24: [usize; 24],
    k_ene_min: isize,
    k_ene_max: isize,
    k_bc_min: isize,
    k_bc_max: isize,
}

impl Map97 {
    fn from_97(id: usize, label: String, is_canonical_92: bool, c_pos: [usize; N], k_pos: [usize; N]) -> Self {
        let mut c24 = [0usize; 24];
        let mut k24 = [0usize; 24];
        for i in 0..13 {
            c24[i] = c_pos[21 + i];
            k24[i] = k_pos[21 + i];
        }
        for i in 0..11 {
            c24[13 + i] = c_pos[63 + i];
            k24[13 + i] = k_pos[63 + i];
        }
        let k_ene_min = *k24[0..13].iter().min().unwrap() as isize;
        let k_ene_max = *k24[0..13].iter().max().unwrap() as isize;
        let k_bc_min = *k24[13..24].iter().min().unwrap() as isize;
        let k_bc_max = *k24[13..24].iter().max().unwrap() as isize;
        Self { id, label, is_canonical_92, c_pos, k_pos, c24, k24, k_ene_min, k_ene_max, k_bc_min, k_bc_max }
    }
}

#[inline(always)]
fn pack_diffs_13(vals: &[u8; 13]) -> u64 {
    let v0 = vals[0];
    let mut sig = 0u64;
    for i in 1..13 {
        let d = (vals[i] + 26 - v0) % 26;
        sig |= (d as u64) << ((i - 1) * 5);
    }
    sig
}

#[inline(always)]
fn pack_diffs_11(vals: &[u8; 11]) -> u64 {
    let v0 = vals[0];
    let mut sig = 0u64;
    for i in 1..11 {
        let d = (vals[i] + 26 - v0) % 26;
        sig |= (d as u64) << ((i - 1) * 5);
    }
    sig
}

// ============================================================================
// PART A: Corpus-Wide O(1) First-Difference Hash-Join Index (60-bit & 50-bit u64)
// ============================================================================

const BLOOM_BITS_LOG2: usize = 26; // 2^26 bits = 67,108,864 bits = 8 MB
const BLOOM_WORDS: usize = 1 << (BLOOM_BITS_LOG2 - 6);
const BLOOM_MASK: usize = (1 << BLOOM_BITS_LOG2) - 1;

#[derive(Clone, Copy)]
struct CorpusLoc {
    sig: u64,
    stream_id: u16,
    rev_dir: u8, // 0 = fwd (`KEY[off + i]`), 1 = rev (`KEY[off + L - 1 - i]`)
    first_rk: u8,
    offset: u32, // start of the L-char slice in `stream.raw`
}

struct CorpusDiffIndex {
    bloom: Vec<u64>,
    entries: Vec<CorpusLoc>,
}

impl CorpusDiffIndex {
    fn build_13(streams: &[StreamData], ak: usize) -> Self {
        let total_cap: usize = streams.iter().map(|s| s.raw.len().saturating_sub(12) * 2).sum();
        let mut entries = Vec::with_capacity(total_cap);
        let mut bloom = vec![0u64; BLOOM_WORDS];

        for st in streams {
            let rk = &st.rk_idx[ak];
            if rk.len() < 13 { continue; }
            let lim = rk.len() - 12;
            let mut buf = [0u8; 13];
            for off in 0..lim {
                // fwd
                buf.copy_from_slice(&rk[off..(off + 13)]);
                let sig_f = pack_diffs_13(&buf);
                Self::bloom_set(&mut bloom, sig_f);
                entries.push(CorpusLoc {
                    sig: sig_f,
                    stream_id: st.id as u16,
                    rev_dir: 0,
                    first_rk: buf[0],
                    offset: off as u32,
                });
                // rev
                for j in 0..13 { buf[j] = rk[off + 12 - j]; }
                let sig_r = pack_diffs_13(&buf);
                Self::bloom_set(&mut bloom, sig_r);
                entries.push(CorpusLoc {
                    sig: sig_r,
                    stream_id: st.id as u16,
                    rev_dir: 1,
                    first_rk: buf[0],
                    offset: off as u32,
                });
            }
        }
        entries.sort_unstable_by_key(|e| e.sig);
        Self { bloom, entries }
    }

    fn build_11(streams: &[StreamData], ak: usize) -> Self {
        let total_cap: usize = streams.iter().map(|s| s.raw.len().saturating_sub(10) * 2).sum();
        let mut entries = Vec::with_capacity(total_cap);
        let mut bloom = vec![0u64; BLOOM_WORDS];

        for st in streams {
            let rk = &st.rk_idx[ak];
            if rk.len() < 11 { continue; }
            let lim = rk.len() - 10;
            let mut buf = [0u8; 11];
            for off in 0..lim {
                buf.copy_from_slice(&rk[off..(off + 11)]);
                let sig_f = pack_diffs_11(&buf);
                Self::bloom_set(&mut bloom, sig_f);
                entries.push(CorpusLoc {
                    sig: sig_f,
                    stream_id: st.id as u16,
                    rev_dir: 0,
                    first_rk: buf[0],
                    offset: off as u32,
                });
                for j in 0..11 { buf[j] = rk[off + 10 - j]; }
                let sig_r = pack_diffs_11(&buf);
                Self::bloom_set(&mut bloom, sig_r);
                entries.push(CorpusLoc {
                    sig: sig_r,
                    stream_id: st.id as u16,
                    rev_dir: 1,
                    first_rk: buf[0],
                    offset: off as u32,
                });
            }
        }
        entries.sort_unstable_by_key(|e| e.sig);
        Self { bloom, entries }
    }

    #[inline(always)]
    fn bloom_hashes(sig: u64) -> (usize, usize) {
        let h1 = (sig.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 38) as usize & BLOOM_MASK;
        let h2 = (sig.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 38) as usize & BLOOM_MASK;
        (h1, h2)
    }

    #[inline(always)]
    fn bloom_set(bloom: &mut [u64], sig: u64) {
        let (h1, h2) = Self::bloom_hashes(sig);
        bloom[h1 >> 6] |= 1u64 << (h1 & 63);
        bloom[h2 >> 6] |= 1u64 << (h2 & 63);
    }

    #[inline(always)]
    fn query(&self, sig: u64) -> &[CorpusLoc] {
        let (h1, h2) = Self::bloom_hashes(sig);
        if ((self.bloom[h1 >> 6] >> (h1 & 63)) & 1) == 0 { return &[]; }
        if ((self.bloom[h2 >> 6] >> (h2 & 63)) & 1) == 0 { return &[]; }
        let idx = self.entries.partition_point(|e| e.sig < sig);
        if idx >= self.entries.len() || self.entries[idx].sig != sig {
            return &[];
        }
        let mut end = idx + 1;
        while end < self.entries.len() && self.entries[end].sig == sig {
            end += 1;
        }
        &self.entries[idx..end]
    }
}

#[derive(Clone)]
struct GappedCandidate {
    part: &'static str,
    desc: String,
    ene_hits: usize,
    bc_hits: usize,
    delta: isize,
    u_split: usize,
    unk_ll: f64,
    pt: [u8; N],
}

impl GappedCandidate {
    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"ene_hits\":{},\"bc_hits\":{},\"delta\":{},\"u_split\":{},\"unk_ll\":{:.6},\"pt\":\"{}\"}}",
            self.part, self.desc, self.ene_hits, self.bc_hits, self.delta, self.u_split, self.unk_ll, pt_s
        )
    }
}

#[derive(Default, Clone)]
struct JobReport {
    job_id: String,
    // Part A (`RK -> Trans` x 105,982 routes x 832 models x unbounded gap)
    a_ene_13_hits: u64,
    a_bc_11_hits: u64,
    a_same_route_model_d_gapped_pairs: u64,
    a_contiguous_24_hits: u64,
    a_bc_holdout_best_ene_hits: usize,
    a_bc_holdout_best_unk_ll: Option<f64>,
    a_best: Option<GappedCandidate>,
    // Part B1 (`Trans -> RK` & 92+extended maps x 832 models x unbounded gap)
    b1_ene_13_hits: u64,
    b1_bc_11_hits: u64,
    b1_same_map_model_d_gapped_pairs: u64,
    b1_contiguous_24_hits: u64,
    b1_best: Option<GappedCandidate>,
    // Part B2 (92 maps x 832 models x `ENE>=12/13 & BC>=10/11` x `\Delta in [-256, +256]`)
    b2_gapped_err_hits: u64,
    b2_best: Option<GappedCandidate>,
    // Part C (`S_26` arbitrary shared alphabet x 92 maps x 3 modes x 40 non-zero gaps on core primary streams)
    c_tested: bool,
    c_gapped_sat_hits: u64,
    c_unknown_hits: u64,
    c_best: Option<GappedCandidate>,
}

impl JobReport {
    fn to_json(&self) -> String {
        let f_opt = |c: &Option<GappedCandidate>| c.as_ref().map_or("null".to_string(), |x| x.to_json());
        let f_f64 = |v: Option<f64>| v.map_or("null".to_string(), |x| format!("{:.6}", x));
        format!(
            "{{\"id\":\"{}\",\"a_ene_13_hits\":{},\"a_bc_11_hits\":{},\"a_gapped_24_pairs\":{},\"a_contiguous_24_hits\":{},\"a_bc_holdout_best_ene_hits\":{},\"a_bc_holdout_best_unk_ll\":{},\"a_best\":{},\"b1_ene_13_hits\":{},\"b1_bc_11_hits\":{},\"b1_gapped_24_pairs\":{},\"b1_contiguous_24_hits\":{},\"b1_best\":{},\"b2_gapped_err_hits\":{},\"b2_best\":{},\"c_tested\":{},\"c_gapped_sat_hits\":{},\"c_unknown_hits\":{},\"c_best\":{}}}",
            self.job_id,
            self.a_ene_13_hits, self.a_bc_11_hits, self.a_same_route_model_d_gapped_pairs, self.a_contiguous_24_hits,
            self.a_bc_holdout_best_ene_hits, f_f64(self.a_bc_holdout_best_unk_ll), f_opt(&self.a_best),
            self.b1_ene_13_hits, self.b1_bc_11_hits, self.b1_same_map_model_d_gapped_pairs, self.b1_contiguous_24_hits, f_opt(&self.b1_best),
            self.b2_gapped_err_hits, f_opt(&self.b2_best),
            self.c_tested, self.c_gapped_sat_hits, self.c_unknown_hits, f_opt(&self.c_best),
        )
    }
}

/// Reconstruct 97-char PT for `RK -> Trans` (`pt_to_ct = route`) given an ENE corpus anchor and BC corpus anchor
fn reconstruct_part_a_gapped_pt(
    ct: &[u8; N],
    route: &[u8; N],
    mdl: &Model32,
    d_prime: u8,
    st_ene: &StreamData,
    off_ene: usize,
    rev_ene: bool,
    st_bc: &StreamData,
    off_bc: usize,
    rev_bc: bool,
    alphas: &[Alpha26; 2],
    lm: &LmModels,
) -> (usize, isize, f64, [u8; N]) {
    // Anchor in stream1 so `u = 21..34` maps to `off_ene..off_ene+13` (fwd) or `off_ene+12..=off_ene` (rev)
    // For fwd: `key_idx_1(u) = off_ene as isize + (u as isize - 21)`
    // For rev: `key_idx_1(u) = (off_ene + 12) as isize - (u as isize - 21)`
    // For BC (`u = 63..74`):
    // For fwd: `key_idx_2(u) = off_bc as isize + (u as isize - 63)`
    // For rev: `key_idx_2(u) = (off_bc + 10) as isize - (u as isize - 63)`
    let get_k1 = |u: usize| -> u8 {
        let idx = if !rev_ene {
            (off_ene as isize) + (u as isize - 21)
        } else {
            (off_ene as isize + 12) - (u as isize - 21)
        };
        let clamped = idx.rem_euclid(st_ene.raw.len() as isize) as usize;
        st_ene.raw[clamped]
    };
    let get_k2 = |u: usize| -> u8 {
        let idx = if !rev_bc {
            (off_bc as isize) + (u as isize - 63)
        } else {
            (off_bc as isize + 10) - (u as isize - 63)
        };
        let clamped = idx.rem_euclid(st_bc.raw.len() as isize) as usize;
        st_bc.raw[clamped]
    };

    let delta = if st_ene.id == st_bc.id && rev_ene == rev_bc {
        if !rev_ene {
            (off_bc as isize) - ((off_ene as isize) + 42)
        } else {
            ((off_bc as isize) + 10) - ((off_ene as isize + 12) - 42)
        }
    } else {
        999_999
    };

    let mut pt1 = [0u8; N];
    let mut pt2 = [0u8; N];
    for u in 0..N {
        let c_ch = ct[route[u] as usize];
        pt1[u] = mdl.dec_p(c_ch, get_k1(u), d_prime, alphas);
        pt2[u] = mdl.dec_p(c_ch, get_k2(u), d_prime, alphas);
    }

    let mut best_split = 48usize;
    let mut best_ll = f64::NEG_INFINITY;
    let mut best_pt = pt1;
    let splits: &[usize] = if delta == 0 { &[63] } else { &[34, 40, 45, 48, 52, 57, 63] };
    for &sp in splits {
        let mut cand = [0u8; N];
        cand[0..sp].copy_from_slice(&pt1[0..sp]);
        cand[sp..N].copy_from_slice(&pt2[sp..N]);
        let ll = lm.score_unk73(&cand);
        if ll > best_ll {
            best_ll = ll;
            best_split = sp;
            best_pt = cand;
        }
    }
    (best_split, delta, best_ll, best_pt)
}

fn solve_part_a_all_jobs(
    jobs: &[(String, [u8; N], bool)],
    routes: &[[u8; N]],
    route_names: &[String],
    models: &[Model32],
    alphas: &[Alpha26; 2],
    streams: &[StreamData],
    idx_ene: &[CorpusDiffIndex; 2],
    idx_bc: &[CorpusDiffIndex; 2],
    lm: &LmModels,
    reports: &mut [JobReport],
    n_threads: usize,
) {
    let n_routes = routes.len();
    let partials: Vec<Mutex<Vec<JobReport>>> = (0..n_threads)
        .map(|_| {
            let mut v = Vec::with_capacity(jobs.len());
            for (jid, _, _) in jobs {
                let mut jr = JobReport::default();
                jr.job_id = jid.clone();
                jr.a_bc_holdout_best_unk_ll = None;
                v.push(jr);
            }
            Mutex::new(v)
        })
        .collect();

    let next_chunk = AtomicUsize::new(0);
    let chunk_sz = 256usize;

    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_chunk;
            let p_mtx = &partials[tid];
            s.spawn(move || {
                let mut loc_reps = p_mtx.lock().unwrap();
                let mut v_ene = [0u8; 13];
                let mut v_bc = [0u8; 11];

                loop {
                    let r_start = next_ref.fetch_add(chunk_sz, Ordering::Relaxed);
                    if r_start >= n_routes { break; }
                    let r_end = (r_start + chunk_sz).min(n_routes);

                    for r_id in r_start..r_end {
                        let rt = &routes[r_id];
                        for (j_idx, (_jid, ct, _)) in jobs.iter().enumerate() {
                            let rep = &mut loc_reps[j_idx];
                            let mut c_ene = [0u8; 13];
                            let mut c_bc = [0u8; 11];
                            for i in 0..13 { c_ene[i] = ct[rt[21 + i] as usize]; }
                            for i in 0..11 { c_bc[i] = ct[rt[63 + i] as usize]; }

                            for mdl in models {
                                for i in 0..13 { v_ene[i] = mdl.req_v(c_ene[i], ENE_PT[i], alphas); }
                                for i in 0..11 { v_bc[i] = mdl.req_v(c_bc[i], BC_PT[i], alphas); }

                                let sig_e = pack_diffs_13(&v_ene);
                                let sig_b = pack_diffs_11(&v_bc);

                                let hits_e = idx_ene[mdl.ak].query(sig_e);
                                let hits_b = idx_bc[mdl.ak].query(sig_b);

                                rep.a_ene_13_hits += hits_e.len() as u64;
                                rep.a_bc_11_hits += hits_b.len() as u64;

                                // BC-only holdout check (blind to ENE!)
                                if !hits_b.is_empty() {
                                    for hb in hits_b.iter().take(4) {
                                        let d_p = (hb.first_rk + 26 - v_bc[0]) % 26;
                                        let st_b = &streams[hb.stream_id as usize];
                                        let (_, _, unk_ll, pt_cont) = reconstruct_part_a_gapped_pt(
                                            ct, rt, mdl, d_p,
                                            st_b,
                                            if hb.rev_dir == 0 { (hb.offset as usize).saturating_sub(42) } else { hb.offset as usize + 40 },
                                            hb.rev_dir != 0,
                                            st_b, hb.offset as usize, hb.rev_dir != 0,
                                            alphas, lm,
                                        );
                                        // Exact contiguous check without clamping distortion
                                        let mut pt_c = [0u8; N];
                                        let valid_cont = if hb.rev_dir == 0 {
                                            (hb.offset as isize) - 63 >= 0 && (hb.offset as usize) + 33 < st_b.raw.len()
                                        } else {
                                            (hb.offset as isize) + 10 - 33 >= 0 && (hb.offset as usize) + 10 + 63 < st_b.raw.len()
                                        };
                                        if valid_cont {
                                            for u in 0..N {
                                                let k_idx = if hb.rev_dir == 0 {
                                                    (hb.offset as isize + (u as isize - 63)) as usize
                                                } else {
                                                    (hb.offset as isize + 10 - (u as isize - 63)) as usize
                                                };
                                                pt_c[u] = mdl.dec_p(ct[rt[u] as usize], st_b.raw[k_idx], d_p, alphas);
                                            }
                                            let mut ene_m = 0usize;
                                            for k in 0..13 { if pt_c[21 + k] == ENE_PT[k] { ene_m += 1; } }
                                            let ll_c = lm.score_unk73(&pt_c);
                                            if ene_m > rep.a_bc_holdout_best_ene_hits
                                                || (ene_m == rep.a_bc_holdout_best_ene_hits && rep.a_bc_holdout_best_unk_ll.map_or(true, |pr| ll_c > pr))
                                            {
                                                rep.a_bc_holdout_best_ene_hits = ene_m;
                                                rep.a_bc_holdout_best_unk_ll = Some(ll_c);
                                            }
                                        } else if rep.a_bc_holdout_best_unk_ll.is_none() {
                                            rep.a_bc_holdout_best_unk_ll = Some(unk_ll);
                                            let _ = pt_cont;
                                        }
                                    }
                                }

                                if !hits_e.is_empty() && !hits_b.is_empty() {
                                    // Match pairs sharing the exact same shift `d_prime`!
                                    for he in hits_e {
                                        let dp_e = (he.first_rk + 26 - v_ene[0]) % 26;
                                        for hb in hits_b {
                                            let dp_b = (hb.first_rk + 26 - v_bc[0]) % 26;
                                            if dp_e != dp_b { continue; }
                                            rep.a_same_route_model_d_gapped_pairs += 1;
                                            let is_contig = he.stream_id == hb.stream_id && he.rev_dir == hb.rev_dir && (
                                                (he.rev_dir == 0 && hb.offset == he.offset + 42)
                                                || (he.rev_dir == 1 && he.offset == hb.offset + 40)
                                            );
                                            if is_contig { rep.a_contiguous_24_hits += 1; }

                                            let (u_sp, delta, unk_ll, pt) = reconstruct_part_a_gapped_pt(
                                                ct, rt, mdl, dp_e,
                                                &streams[he.stream_id as usize], he.offset as usize, he.rev_dir != 0,
                                                &streams[hb.stream_id as usize], hb.offset as usize, hb.rev_dir != 0,
                                                alphas, lm,
                                            );
                                            if rep.a_best.as_ref().map_or(true, |pr| unk_ll > pr.unk_ll) {
                                                rep.a_best = Some(GappedCandidate {
                                                    part: "PartA_RK_Then_Trans_105k",
                                                    desc: format!(
                                                        "A/rt={}/{}/d'={}/ene={}:{}({})/bc={}:{}({})",
                                                        route_names[r_id], mdl.label(alphas), dp_e,
                                                        streams[he.stream_id as usize].name, he.offset, if he.rev_dir == 0 { "fwd" } else { "rev" },
                                                        streams[hb.stream_id as usize].name, hb.offset, if hb.rev_dir == 0 { "fwd" } else { "rev" },
                                                    ),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    delta,
                                                    u_split: u_sp,
                                                    unk_ll,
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
            });
        }
    });

    for p_mtx in partials {
        let loc_v = p_mtx.into_inner().unwrap();
        for (j, lr) in loc_v.into_iter().enumerate() {
            let dst = &mut reports[j];
            dst.a_ene_13_hits += lr.a_ene_13_hits;
            dst.a_bc_11_hits += lr.a_bc_11_hits;
            dst.a_same_route_model_d_gapped_pairs += lr.a_same_route_model_d_gapped_pairs;
            dst.a_contiguous_24_hits += lr.a_contiguous_24_hits;
            if lr.a_bc_holdout_best_ene_hits > dst.a_bc_holdout_best_ene_hits
                || (lr.a_bc_holdout_best_ene_hits == dst.a_bc_holdout_best_ene_hits
                    && lr.a_bc_holdout_best_unk_ll.unwrap_or(f64::NEG_INFINITY) > dst.a_bc_holdout_best_unk_ll.unwrap_or(f64::NEG_INFINITY))
            {
                dst.a_bc_holdout_best_ene_hits = lr.a_bc_holdout_best_ene_hits;
                dst.a_bc_holdout_best_unk_ll = lr.a_bc_holdout_best_unk_ll;
            }
            if let Some(c) = lr.a_best {
                if dst.a_best.as_ref().map_or(true, |pr| c.unk_ll > pr.unk_ll) {
                    dst.a_best = Some(c);
                }
            }
        }
    }
}

// ============================================================================
// PART B1 & B2: Non-Contiguous Position Maps (Unbounded Single-Crib + 1-Err Wide Gap)
// ============================================================================

fn reconstruct_map_gapped_pt(
    ct: &[u8; N],
    mp: &Map97,
    mdl: &Model32,
    d_prime: u8,
    st_ene: &StreamData,
    s_ene: isize,
    st_bc: &StreamData,
    s_bc: isize,
    alphas: &[Alpha26; 2],
    lm: &LmModels,
) -> (usize, isize, usize, usize, f64, [u8; N]) {
    let delta = if st_ene.id == st_bc.id { s_bc - s_ene } else { 999_999 };
    let mut pt1 = [0u8; N];
    let mut pt2 = [0u8; N];
    for u in 0..N {
        let c_ch = ct[mp.c_pos[u]];
        let idx1 = (s_ene + mp.k_pos[u] as isize).rem_euclid(st_ene.raw.len() as isize) as usize;
        let idx2 = (s_bc + mp.k_pos[u] as isize).rem_euclid(st_bc.raw.len() as isize) as usize;
        pt1[u] = mdl.dec_p(c_ch, st_ene.raw[idx1], d_prime, alphas);
        pt2[u] = mdl.dec_p(c_ch, st_bc.raw[idx2], d_prime, alphas);
    }
    let mut ene_m = 0usize;
    for i in 0..13 { if pt1[21 + i] == ENE_PT[i] { ene_m += 1; } }
    let mut bc_m = 0usize;
    for i in 0..11 { if pt2[63 + i] == BC_PT[i] { bc_m += 1; } }

    let mut best_sp = 48usize;
    let mut best_ll = f64::NEG_INFINITY;
    let mut best_pt = pt1;
    let splits: &[usize] = if delta == 0 { &[63] } else { &[34, 41, 48, 55, 63] };
    for &sp in splits {
        let mut cand = [0u8; N];
        cand[0..sp].copy_from_slice(&pt1[0..sp]);
        cand[sp..N].copy_from_slice(&pt2[sp..N]);
        let ll = lm.score_unk73(&cand);
        if ll > best_ll {
            best_ll = ll;
            best_sp = sp;
            best_pt = cand;
        }
    }
    (best_sp, delta, ene_m, bc_m, best_ll, best_pt)
}

fn solve_part_b_all_jobs(
    jobs: &[(String, [u8; N], bool)],
    maps: &[Map97],
    models: &[Model32],
    alphas: &[Alpha26; 2],
    streams: &[StreamData],
    lm: &LmModels,
    reports: &mut [JobReport],
    n_threads: usize,
) {
    let n_maps = maps.len();
    let partials: Vec<Mutex<Vec<JobReport>>> = (0..n_threads)
        .map(|_| {
            let mut v = Vec::with_capacity(jobs.len());
            for (jid, _, _) in jobs {
                let mut jr = JobReport::default();
                jr.job_id = jid.clone();
                v.push(jr);
            }
            Mutex::new(v)
        })
        .collect();

    let next_map = AtomicUsize::new(0);

    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_map;
            let p_mtx = &partials[tid];
            s.spawn(move || {
                let mut loc_reps = p_mtx.lock().unwrap();
                const B3_SZ: usize = 26 * 26 * 26; // 17,576
                const B5_SZ: usize = 26 * 26 * 26 * 26 * 26; // 11,881,376
                let mut b1_ene_bits = [0u64; (B3_SZ + 63) / 64];
                let mut b1_bc_bits = [0u64; (B3_SZ + 63) / 64];
                let mut b2_left_bits = vec![0u64; (B5_SZ + 63) / 64];
                let mut b2_right_bits = vec![0u64; (B5_SZ + 63) / 64];

                loop {
                    let m_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if m_idx >= n_maps { break; }
                    let mp = &maps[m_idx];

                    for ak in 0..2usize {
                        let ak_models: Vec<&Model32> = models.iter().filter(|m| m.ak == ak).collect();

                        // ---- Build batched B1 3-diff L1 bitsets & lookup tables across all jobs x 16 models ----
                        b1_ene_bits.fill(0);
                        b1_bc_bits.fill(0);
                        let mut ene_targets: Vec<(u32, usize, usize, u64, u8)> = Vec::with_capacity(jobs.len() * 16);
                        let mut bc_targets: Vec<(u32, usize, usize, u64, u8)> = Vec::with_capacity(jobs.len() * 16);

                        // Also build B2 5-diff bitsets if `mp.is_canonical_92`
                        let mut b2_left_targets: Vec<(u32, usize, usize, [u8; 13])> = Vec::new();
                        let mut b2_right_targets: Vec<(u32, usize, usize, [u8; 13])> = Vec::new();
                        let mut b2_bc_req: Vec<[u8; 11]> = Vec::with_capacity(jobs.len() * 16);
                        let mut touched_l: Vec<usize> = Vec::new();
                        let mut touched_r: Vec<usize> = Vec::new();

                        for (j_idx, (_, ct, _)) in jobs.iter().enumerate() {
                            for (mi, mdl) in ak_models.iter().enumerate() {
                                let mut ve = [0u8; 13];
                                let mut vb = [0u8; 11];
                                for i in 0..13 { ve[i] = mdl.req_v(ct[mp.c24[i]], ENE_PT[i], alphas); }
                                for i in 0..11 { vb[i] = mdl.req_v(ct[mp.c24[13 + i]], BC_PT[i], alphas); }

                                let code3_e = (((ve[1] + 26 - ve[0]) % 26) as usize) * 676
                                    + (((ve[2] + 26 - ve[0]) % 26) as usize) * 26
                                    + (((ve[3] + 26 - ve[0]) % 26) as usize);
                                let code3_b = (((vb[1] + 26 - vb[0]) % 26) as usize) * 676
                                    + (((vb[2] + 26 - vb[0]) % 26) as usize) * 26
                                    + (((vb[3] + 26 - vb[0]) % 26) as usize);
                                b1_ene_bits[code3_e >> 6] |= 1u64 << (code3_e & 63);
                                b1_bc_bits[code3_b >> 6] |= 1u64 << (code3_b & 63);
                                ene_targets.push((code3_e as u32, j_idx, mdl.id, pack_diffs_13(&ve), ve[0]));
                                bc_targets.push((code3_b as u32, j_idx, mdl.id, pack_diffs_11(&vb), vb[0]));

                                if mp.is_canonical_92 {
                                    b2_bc_req.push(vb); // index `j_idx * 16 + mi`
                                    // Left 6 positions `0..6` (5 diffs relative to `ve[0]`)
                                    let mut cl = 0usize;
                                    for t in 1..6 { cl = cl * 26 + (((ve[t] + 26 - ve[0]) % 26) as usize); }
                                    if (b2_left_bits[cl >> 6] >> (cl & 63)) & 1 == 0 {
                                        if b2_left_bits[cl >> 6] == 0 { touched_l.push(cl >> 6); }
                                        b2_left_bits[cl >> 6] |= 1u64 << (cl & 63);
                                    }
                                    b2_left_targets.push((cl as u32, j_idx, mi, ve));

                                    // Right 7 positions `6..13` (first 5 diffs `7..12` relative to `ve[6]`)
                                    let mut cr = 0usize;
                                    for t in 7..12 { cr = cr * 26 + (((ve[t] + 26 - ve[6]) % 26) as usize); }
                                    if (b2_right_bits[cr >> 6] >> (cr & 63)) & 1 == 0 {
                                        if b2_right_bits[cr >> 6] == 0 { touched_r.push(cr >> 6); }
                                        b2_right_bits[cr >> 6] |= 1u64 << (cr & 63);
                                    }
                                    b2_right_targets.push((cr as u32, j_idx, mi, ve));
                                }
                            }
                        }
                        ene_targets.sort_unstable_by_key(|x| x.0);
                        bc_targets.sort_unstable_by_key(|x| x.0);
                        if mp.is_canonical_92 {
                            b2_left_targets.sort_unstable_by_key(|x| x.0);
                            b2_right_targets.sort_unstable_by_key(|x| x.0);
                        }

                        // Collect B1 single-crib hits per `(j_idx, mdl_id)` across all streams: `(stream_id, s_off, d_prime)`
                        let mut found_ene: Vec<Vec<(usize, isize, u8)>> = vec![Vec::new(); jobs.len() * 32];
                        let mut found_bc: Vec<Vec<(usize, isize, u8)>> = vec![Vec::new(); jobs.len() * 32];

                        let k0_e = mp.k24[0] as isize;
                        let k1_e = mp.k24[1] as isize;
                        let k2_e = mp.k24[2] as isize;
                        let k3_e = mp.k24[3] as isize;

                        let k0_b = mp.k24[13] as isize;
                        let k1_b = mp.k24[14] as isize;
                        let k2_b = mp.k24[15] as isize;
                        let k3_b = mp.k24[16] as isize;

                        for st in streams {
                            let rk = &st.rk_idx[ak];
                            let slen = rk.len() as isize;

                            // 1. Scan ENE (`B1` 13/13 + `B2` >=12/13)
                            let s_e_min = -mp.k_ene_min;
                            let s_e_max = slen - 1 - mp.k_ene_max;
                            for s in s_e_min..=s_e_max {
                                let r0 = rk[(s + k0_e) as usize];
                                let d1 = ((rk[(s + k1_e) as usize] + 26 - r0) % 26) as usize;
                                let d2 = ((rk[(s + k2_e) as usize] + 26 - r0) % 26) as usize;
                                let d3 = ((rk[(s + k3_e) as usize] + 26 - r0) % 26) as usize;
                                let c3 = d1 * 676 + d2 * 26 + d3;

                                if ((b1_ene_bits[c3 >> 6] >> (c3 & 63)) & 1) != 0 {
                                    let mut rk13 = [0u8; 13];
                                    for i in 0..13 { rk13[i] = rk[(s + mp.k24[i] as isize) as usize]; }
                                    let sig = pack_diffs_13(&rk13);
                                    let c3_u = c3 as u32;
                                    let mut idx = ene_targets.partition_point(|x| x.0 < c3_u);
                                    while idx < ene_targets.len() && ene_targets[idx].0 == c3_u {
                                        let (_, j_idx, mdl_id, t_sig, v0) = ene_targets[idx];
                                        if t_sig == sig {
                                            let dp = (r0 + 26 - v0) % 26;
                                            found_ene[j_idx * 32 + mdl_id].push((st.id, s, dp));
                                        }
                                        idx += 1;
                                    }
                                }

                                if mp.is_canonical_92 {
                                    let d4 = ((rk[(s + mp.k24[4] as isize) as usize] + 26 - r0) % 26) as usize;
                                    let d5 = ((rk[(s + mp.k24[5] as isize) as usize] + 26 - r0) % 26) as usize;
                                    let cl = ((d1 * 26 + d2) * 26 + d3) * 676 + d4 * 26 + d5;

                                    let r6 = rk[(s + mp.k24[6] as isize) as usize];
                                    let mut cr = 0usize;
                                    for t in 7..12 {
                                        cr = cr * 26 + (((rk[(s + mp.k24[t] as isize) as usize] + 26 - r6) % 26) as usize);
                                    }

                                    let hit_l = ((b2_left_bits[cl >> 6] >> (cl & 63)) & 1) != 0;
                                    let hit_r = ((b2_right_bits[cr >> 6] >> (cr & 63)) & 1) != 0;
                                    if hit_l || hit_r {
                                        let mut rk13 = [0u8; 13];
                                        for i in 0..13 { rk13[i] = rk[(s + mp.k24[i] as isize) as usize]; }

                                        let mut check_cand = |j_idx: usize, mi: usize, ve: &[u8; 13], anchor_i: usize| {
                                            let dp = (rk13[anchor_i] + 26 - ve[anchor_i]) % 26;
                                            let mut m_ene = 0usize;
                                            for i in 0..13 {
                                                if rk13[i] == (ve[i] + dp) % 26 { m_ene += 1; }
                                            }
                                            if m_ene < 12 { return; }
                                            // Avoid double-counting 13/13 when called from `hit_r`!
                                            if anchor_i == 6 && m_ene == 13 { return; }

                                            let vb = &b2_bc_req[j_idx * 16 + mi];
                                            let sb_lo = (s - 256).max(-mp.k_bc_min);
                                            let sb_hi = (s + 256).min(slen - 1 - mp.k_bc_max);
                                            for sb in sb_lo..=sb_hi {
                                                let mut errs = 0usize;
                                                for bi in 0..11 {
                                                    let rkb = rk[(sb + mp.k24[13 + bi] as isize) as usize];
                                                    if rkb != (vb[bi] + dp) % 26 {
                                                        errs += 1;
                                                        if errs > 1 { break; }
                                                    }
                                                }
                                                if errs <= 1 {
                                                    let rep = &mut loc_reps[j_idx];
                                                    rep.b2_gapped_err_hits += 1;
                                                    let mdl = ak_models[mi];
                                                    let (u_sp, delta, em, bm, ull, pt) = reconstruct_map_gapped_pt(
                                                        &jobs[j_idx].1, mp, mdl, dp, st, s, st, sb, alphas, lm,
                                                    );
                                                    if rep.b2_best.as_ref().map_or(true, |pr| (em + bm, (ull * 1e4) as i64) > (pr.ene_hits + pr.bc_hits, (pr.unk_ll * 1e4) as i64)) {
                                                        rep.b2_best = Some(GappedCandidate {
                                                            part: "PartB2_92Maps_1ErrEach_Gap256",
                                                            desc: format!("B2/map={}:{}/{}/d'={}/st={}/s={}/sb={}", mp.id, mp.label, mdl.label(alphas), dp, st.name, s, sb),
                                                            ene_hits: em,
                                                            bc_hits: bm,
                                                            delta,
                                                            u_split: u_sp,
                                                            unk_ll: ull,
                                                            pt,
                                                        });
                                                    }
                                                }
                                            }
                                        };

                                        if hit_l {
                                            let cl_u = cl as u32;
                                            let mut idx = b2_left_targets.partition_point(|x| x.0 < cl_u);
                                            while idx < b2_left_targets.len() && b2_left_targets[idx].0 == cl_u {
                                                let (_, j_idx, mi, ref ve) = b2_left_targets[idx];
                                                check_cand(j_idx, mi, ve, 0);
                                                idx += 1;
                                            }
                                        }
                                        if hit_r {
                                            let cr_u = cr as u32;
                                            let mut idx = b2_right_targets.partition_point(|x| x.0 < cr_u);
                                            while idx < b2_right_targets.len() && b2_right_targets[idx].0 == cr_u {
                                                let (_, j_idx, mi, ref ve) = b2_right_targets[idx];
                                                check_cand(j_idx, mi, ve, 6);
                                                idx += 1;
                                            }
                                        }
                                    }
                                }
                            }

                            // 2. Scan BC (`B1` 11/11)
                            let s_b_min = -mp.k_bc_min;
                            let s_b_max = slen - 1 - mp.k_bc_max;
                            for sb in s_b_min..=s_b_max {
                                let r0 = rk[(sb + k0_b) as usize];
                                let d1 = ((rk[(sb + k1_b) as usize] + 26 - r0) % 26) as usize;
                                let d2 = ((rk[(sb + k2_b) as usize] + 26 - r0) % 26) as usize;
                                let d3 = ((rk[(sb + k3_b) as usize] + 26 - r0) % 26) as usize;
                                let c3 = d1 * 676 + d2 * 26 + d3;

                                if ((b1_bc_bits[c3 >> 6] >> (c3 & 63)) & 1) != 0 {
                                    let mut rk11 = [0u8; 11];
                                    for i in 0..11 { rk11[i] = rk[(sb + mp.k24[13 + i] as isize) as usize]; }
                                    let sig = pack_diffs_11(&rk11);
                                    let c3_u = c3 as u32;
                                    let mut idx = bc_targets.partition_point(|x| x.0 < c3_u);
                                    while idx < bc_targets.len() && bc_targets[idx].0 == c3_u {
                                        let (_, j_idx, mdl_id, t_sig, v0) = bc_targets[idx];
                                        if t_sig == sig {
                                            let dp = (r0 + 26 - v0) % 26;
                                            found_bc[j_idx * 32 + mdl_id].push((st.id, sb, dp));
                                        }
                                        idx += 1;
                                    }
                                }
                            }
                        }

                        for w_idx in touched_l { b2_left_bits[w_idx] = 0; }
                        for w_idx in touched_r { b2_right_bits[w_idx] = 0; }

                        // Aggregate B1 hits & cross-pair any `ENE 13/13` + `BC 11/11` sharing `d_prime`!
                        for j_idx in 0..jobs.len() {
                            let rep = &mut loc_reps[j_idx];
                            for &mdl in &ak_models {
                                let he_list = &found_ene[j_idx * 32 + mdl.id];
                                let hb_list = &found_bc[j_idx * 32 + mdl.id];
                                rep.b1_ene_13_hits += he_list.len() as u64;
                                rep.b1_bc_11_hits += hb_list.len() as u64;
                                if !he_list.is_empty() && !hb_list.is_empty() {
                                    for &(st_e, s_e, dp_e) in he_list {
                                        for &(st_b, s_b, dp_b) in hb_list {
                                            if dp_e != dp_b { continue; }
                                            rep.b1_same_map_model_d_gapped_pairs += 1;
                                            if st_e == st_b && s_e == s_b {
                                                rep.b1_contiguous_24_hits += 1;
                                            }
                                            let (u_sp, delta, em, bm, ull, pt) = reconstruct_map_gapped_pt(
                                                &jobs[j_idx].1, mp, mdl, dp_e,
                                                &streams[st_e], s_e, &streams[st_b], s_b, alphas, lm,
                                            );
                                            if rep.b1_best.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                rep.b1_best = Some(GappedCandidate {
                                                    part: "PartB1_NonContigMaps_UnboundedGap",
                                                    desc: format!("B1/map={}:{}/{}/d'={}/ene={}:{}/bc={}:{}", mp.id, mp.label, mdl.label(alphas), dp_e, streams[st_e].name, s_e, streams[st_b].name, s_b),
                                                    ene_hits: em,
                                                    bc_hits: bm,
                                                    delta,
                                                    u_split: u_sp,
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
            });
        }
    });

    for p_mtx in partials {
        let loc_v = p_mtx.into_inner().unwrap();
        for (j, lr) in loc_v.into_iter().enumerate() {
            let dst = &mut reports[j];
            dst.b1_ene_13_hits += lr.b1_ene_13_hits;
            dst.b1_bc_11_hits += lr.b1_bc_11_hits;
            dst.b1_same_map_model_d_gapped_pairs += lr.b1_same_map_model_d_gapped_pairs;
            dst.b1_contiguous_24_hits += lr.b1_contiguous_24_hits;
            dst.b2_gapped_err_hits += lr.b2_gapped_err_hits;
            if let Some(c) = lr.b1_best {
                if dst.b1_best.as_ref().map_or(true, |pr| c.unk_ll > pr.unk_ll) { dst.b1_best = Some(c); }
            }
            if let Some(c) = lr.b2_best {
                if dst.b2_best.as_ref().map_or(true, |pr| (c.ene_hits + c.bc_hits, (c.unk_ll * 1e4) as i64) > (pr.ene_hits + pr.bc_hits, (pr.unk_ll * 1e4) as i64)) {
                    dst.b2_best = Some(c);
                }
            }
        }
    }
}

// ============================================================================
// PART C: Exact Aff(1, 2p)-Gauge S_{2p} Gapped Running-Key CSP (UNKNOWN = 0!)
// ============================================================================
// Canonical equation (`d' = 0` gauge): `r(X_i) == (r(Y_i) + r(Z_i)) mod (2*p)` for `r in S_{2*p}`.
// Shared between `p = 3` (`M = 6`, verified against 6! x 6 = 4,320 brute force!) and `p = 13` (`M = 26`).

#[inline(always)]
fn mod_p_inv(a: u8, p: u8) -> u8 {
    let a = a % p;
    for x in 1..p {
        if ((a as u16 * x as u16) % (p as u16)) == 1 { return x; }
    }
    panic!("no inv");
}

fn solve_s2p_canonical(p_odd: usize, triples: &[(u8, u8, u8)]) -> Option<[u8; 26]> {
    let m_sz = 2 * p_odd;
    // 1. Collect active variables & check F0 immediate functional/zero contradictions
    let mut var_to_idx = [255u8; 26];
    let mut idx_to_var = [0u8; 26];
    let mut k_vars = 0usize;
    let mut forced_zero: Option<u8> = None;

    // Pair table for `(min(Y,Z), max(Y,Z)) -> X`
    let mut yz_to_x = [[255u8; 26]; 26];
    // Pair table for `(X, Y) -> Z`
    let mut xy_to_z = [[255u8; 26]; 26];

    let mut dedup_triples: [(u8, u8, u8); 24] = [(0, 0, 0); 24];
    let mut n_tr = 0usize;

    for &(x, y0, z0) in triples {
        let (y, z) = if y0 <= z0 { (y0, z0) } else { (z0, y0) };
        if x == y {
            // r(z) == 0
            if let Some(fz) = forced_zero { if fz != z { return None; } }
            forced_zero = Some(z);
        }
        if x == z {
            if let Some(fz) = forced_zero { if fz != y { return None; } }
            forced_zero = Some(y);
        }
        let prev_x = yz_to_x[y as usize][z as usize];
        if prev_x != 255 {
            if prev_x != x { return None; }
            continue; // exact duplicate triple
        }
        yz_to_x[y as usize][z as usize] = x;

        let prev_z1 = xy_to_z[x as usize][y as usize];
        if prev_z1 != 255 && prev_z1 != z { return None; }
        xy_to_z[x as usize][y as usize] = z;

        let prev_z2 = xy_to_z[x as usize][z as usize];
        if prev_z2 != 255 && prev_z2 != y { return None; }
        xy_to_z[x as usize][z as usize] = y;

        for v in [x, y, z] {
            if var_to_idx[v as usize] == 255 {
                var_to_idx[v as usize] = k_vars as u8;
                idx_to_var[k_vars] = v;
                k_vars += 1;
            }
        }
        dedup_triples[n_tr] = (var_to_idx[x as usize], var_to_idx[y as usize], var_to_idx[z as usize]);
        n_tr += 1;
    }

    // 2. Homogeneous GF(2) upper-triangular XOR basis (`rhs_bit = 1 << k_vars`, RHS = 0)
    let rhs_bit = 1u32 << k_vars;
    let mask_vars = rhs_bit - 1;
    let mut gf2_hom_basis = [0u32; 27];
    let mut gf2_hom_rank = 0usize;
    let insert_gf2 = |mut row: u32, basis: &mut [u32; 27], rank: &mut usize| -> bool {
        while (row & mask_vars) != 0 {
            let col = (row & mask_vars).trailing_zeros() as usize;
            if basis[col] != 0 {
                row ^= basis[col];
            } else {
                basis[col] = row;
                *rank += 1;
                return true;
            }
        }
        row != rhs_bit
    };

    for t in 0..n_tr {
        let (ix, iy, iz) = dedup_triples[t];
        let row = (1u32 << ix) ^ (1u32 << iy) ^ (1u32 << iz);
        if !insert_gf2(row, &mut gf2_hom_basis, &mut gf2_hom_rank) { return None; }
    }
    if k_vars - gf2_hom_rank == 0 && k_vars > p_odd {
        return None; // Unique parity solution is `0^k`, impossible when `k > p_odd`!
    }
    let fz_idx: Option<usize> = forced_zero.map(|v| var_to_idx[v as usize] as usize);
    if let Some(fzi) = fz_idx {
        if !insert_gf2(1u32 << fzi, &mut gf2_hom_basis, &mut gf2_hom_rank) { return None; }
    }

    // 3. Homogeneous GF(p_odd) full RREF (`A_p * r_p == 0 mod p_odd`)
    let p_u8 = p_odd as u8;
    let mut mat_p = [[0u8; 26]; 24];
    for t in 0..n_tr {
        let (ix, iy, iz) = dedup_triples[t];
        mat_p[t][ix as usize] = (mat_p[t][ix as usize] + 1) % p_u8;
        mat_p[t][iy as usize] = (mat_p[t][iy as usize] + p_u8 - 1) % p_u8;
        mat_p[t][iz as usize] = (mat_p[t][iz as usize] + p_u8 - 1) % p_u8;
    }
    let mut piv_row_for_col = [255u8; 26];
    let mut r_piv = 0usize;
    for col in 0..k_vars {
        let mut found = None;
        for r in r_piv..n_tr {
            if mat_p[r][col] != 0 { found = Some(r); break; }
        }
        if let Some(fr) = found {
            mat_p.swap(r_piv, fr);
            let inv = mod_p_inv(mat_p[r_piv][col], p_u8);
            for c2 in 0..k_vars {
                mat_p[r_piv][c2] = ((mat_p[r_piv][c2] as u16 * inv as u16) % (p_u8 as u16)) as u8;
            }
            for r in 0..n_tr {
                if r != r_piv && mat_p[r][col] != 0 {
                    let factor = mat_p[r][col];
                    for c2 in 0..k_vars {
                        let sub = ((factor as u16 * mat_p[r_piv][c2] as u16) % (p_u8 as u16)) as u8;
                        mat_p[r][c2] = (mat_p[r][c2] + p_u8 - sub) % p_u8;
                    }
                }
            }
            piv_row_for_col[col] = r_piv as u8;
            r_piv += 1;
        }
    }
    let nul_p = k_vars - r_piv;
    if nul_p == 0 && k_vars > 2 {
        return None;
    }

    let mut free_cols = [0usize; 26];
    let mut n_fc = 0usize;
    let mut piv_cols = [0usize; 26];
    let mut n_pc = 0usize;
    for col in 0..k_vars {
        if piv_row_for_col[col] == 255 {
            free_cols[n_fc] = col;
            n_fc += 1;
        } else {
            piv_cols[n_pc] = col;
            n_pc += 1;
        }
    }
    assert_eq!(n_fc, nul_p);

    // Group pivot columns by the last free-variable index `fi` they depend on (`255` = forced `0 mod p`)
    let mut pivs_at_fi: [[u8; 26]; 27] = [[0u8; 26]; 27]; // bucket `nul_p` holds `255` (no free deps)
    let mut pivs_at_len = [0usize; 27];
    for pi in 0..n_pc {
        let pc = piv_cols[pi];
        let r = piv_row_for_col[pc] as usize;
        let mut last_fi = nul_p;
        for fi in 0..nul_p {
            if mat_p[r][free_cols[fi]] != 0 {
                last_fi = fi;
            }
        }
        let b = last_fi;
        pivs_at_fi[b][pivs_at_len[b]] = pc as u8;
        pivs_at_len[b] += 1;
    }
    if pivs_at_len[nul_p] > 2 {
        return None; // > 2 variables unconditionally forced to `0 mod p`!
    }

    // 4. Exact CRT Projective Kernel Search `(ker A_p / F_p^x) x solve_gf2` (ZERO Z_{2p} backtracking!)
    struct CrtCtx<'a> {
        p_odd: usize,
        p_u8: u8,
        m_sz: usize,
        k_vars: usize,
        nul_p: usize,
        rhs_bit: u32,
        mask_vars: u32,
        fz_idx: Option<usize>,
        free_cols: &'a [usize; 26],
        piv_row_for_col: &'a [u8; 26],
        mat_p: &'a [[u8; 26]; 24],
        pivs_at_fi: &'a [[u8; 26]; 27],
        pivs_at_len: &'a [usize; 27],
        gf2_hom_basis: &'a [u32; 27],
    }

    let mut res_cnt = [0u8; 16];
    let mut res_u = [0u8; 16];
    let mut res_v = [0u8; 16];
    let mut rp_vals = [0u8; 26];
    let mut free_vals = [0u8; 26];

    // Pre-assign constant `0 mod p` pivots (`bucket == nul_p`)
    for i in 0..pivs_at_len[nul_p] {
        let pc = pivs_at_fi[nul_p][i];
        let c = res_cnt[0] as usize;
        if c == 0 { res_u[0] = pc; } else { res_v[0] = pc; }
        res_cnt[0] += 1;
        rp_vals[pc as usize] = 0;
    }

    fn dfs_crt(
        fi: usize,
        has_nz: bool,
        ctx: &CrtCtx<'_>,
        free_vals: &mut [u8; 26],
        rp_vals: &mut [u8; 26],
        res_cnt: &mut [u8; 16],
        res_u: &mut [u8; 16],
        res_v: &mut [u8; 16],
    ) -> Option<[u8; 26]> {
        if fi == ctx.nul_p {
            if !has_nz && ctx.k_vars > 2 {
                return None;
            }
            // Solve inhomogeneous GF(2) parity system: `r_2(u) ^ r_2(v) == 1` for every `res_cnt[a] == 2`!
            let mut b2 = *ctx.gf2_hom_basis;
            for a in 0..ctx.p_odd {
                if res_cnt[a] == 2 {
                    let mut row = (1u32 << (res_u[a] as usize)) ^ (1u32 << (res_v[a] as usize)) ^ ctx.rhs_bit;
                    while (row & ctx.mask_vars) != 0 {
                        let c = (row & ctx.mask_vars).trailing_zeros() as usize;
                        if b2[c] != 0 {
                            row ^= b2[c];
                        } else {
                            b2[c] = row;
                            row = 0;
                            break;
                        }
                    }
                    if row == ctx.rhs_bit {
                        return None;
                    }
                }
            }
            // Back-substitute GF(2) parities & lift via CRT `x = (p * x_2 + (p + 1) * x_p) mod (2p)`!
            let mut sol_2 = 0u32;
            for col in (0..ctx.k_vars).rev() {
                let brow = b2[col];
                if brow != 0 {
                    let rhs = (brow >> ctx.k_vars) & 1;
                    let higher = ((brow & ctx.mask_vars) >> (col + 1)) & (sol_2 >> (col + 1));
                    if (rhs ^ (higher.count_ones() & 1)) != 0 {
                        sol_2 |= 1u32 << col;
                    }
                }
            }
            let mut out = [0u8; 26];
            for c in 0..ctx.k_vars {
                let x2 = ((sol_2 >> c) & 1) as usize;
                let xp = rp_vals[c] as usize;
                out[c] = ((ctx.p_odd * x2 + (ctx.p_odd + 1) * xp) % ctx.m_sz) as u8;
            }
            return Some(out);
        }

        // Projective canonicalization over `F_p^x`: first nonzero free variable is fixed to `1`!
        let max_fv = if has_nz { ctx.p_u8 - 1 } else { 1 };
        let fc = ctx.free_cols[fi];
        for fv in 0..=max_fv {
            let next_nz = has_nz || (fv != 0);
            if fi + 1 == ctx.nul_p && !next_nz && ctx.k_vars > 2 {
                continue;
            }
            if ctx.fz_idx == Some(fc) && fv != 0 {
                continue;
            }
            let fvu = fv as usize;
            if res_cnt[fvu] >= 2 {
                continue;
            }

            free_vals[fi] = fv;
            if res_cnt[fvu] == 0 { res_u[fvu] = fc as u8; } else { res_v[fvu] = fc as u8; }
            res_cnt[fvu] += 1;
            rp_vals[fc] = fv;

            let mut added_pivs = [(0u8, 0u8); 26];
            let mut n_added = 0usize;
            let mut ok = true;
            for i in 0..ctx.pivs_at_len[fi] {
                let pc = ctx.pivs_at_fi[fi][i] as usize;
                let r = ctx.piv_row_for_col[pc] as usize;
                let mut sum = 0u16;
                for j in 0..=fi {
                    sum += (ctx.mat_p[r][ctx.free_cols[j]] as u16) * (free_vals[j] as u16);
                }
                let rem = (sum % (ctx.p_u8 as u16)) as u8;
                let pv = if rem == 0 { 0 } else { ctx.p_u8 - rem };
                if ctx.fz_idx == Some(pc) && pv != 0 {
                    ok = false;
                    break;
                }
                let pvu = pv as usize;
                if res_cnt[pvu] >= 2 {
                    ok = false;
                    break;
                }
                if res_cnt[pvu] == 0 { res_u[pvu] = pc as u8; } else { res_v[pvu] = pc as u8; }
                res_cnt[pvu] += 1;
                rp_vals[pc] = pv;
                added_pivs[n_added] = (pc as u8, pv);
                n_added += 1;
            }

            if ok {
                if let Some(sol) = dfs_crt(fi + 1, next_nz, ctx, free_vals, rp_vals, res_cnt, res_u, res_v) {
                    return Some(sol);
                }
            }

            for j in 0..n_added {
                res_cnt[added_pivs[j].1 as usize] -= 1;
            }
            res_cnt[fvu] -= 1;
        }
        None
    }

    let ctx = CrtCtx {
        p_odd,
        p_u8,
        m_sz,
        k_vars,
        nul_p,
        rhs_bit,
        mask_vars,
        fz_idx,
        free_cols: &free_cols,
        piv_row_for_col: &piv_row_for_col,
        mat_p: &mat_p,
        pivs_at_fi: &pivs_at_fi,
        pivs_at_len: &pivs_at_len,
        gf2_hom_basis: &gf2_hom_basis,
    };

    let sol_idx = dfs_crt(0, false, &ctx, &mut free_vals, &mut rp_vals, &mut res_cnt, &mut res_u, &mut res_v)?;

    // Complete unassigned letters in `0..m_sz` arbitrarily to a full bijection `r_full[0..26]`!
    let mut r_full = [255u8; 26];
    let mut used = 0u32;
    for c in 0..k_vars {
        let v_orig = idx_to_var[c] as usize;
        r_full[v_orig] = sol_idx[c];
        used |= 1u32 << sol_idx[c];
    }
    let mut rem_mask = ((1u32 << m_sz) - 1) & !used;
    for ch in 0..m_sz {
        if r_full[ch] == 255 {
            let v = rem_mask.trailing_zeros() as u8;
            rem_mask &= rem_mask - 1;
            r_full[ch] = v;
        }
    }
    Some(r_full)
}

fn solve_part_c_selected_jobs(
    jobs: &[(String, [u8; N], bool)],
    maps_92: &[Map97],
    streams: &[StreamData],
    lm: &LmModels,
    reports: &mut [JobReport],
    n_threads: usize,
) {
    let core_streams: Vec<&StreamData> = streams.iter().filter(|s| s.part_c_core).collect();
    let active_jobs: Vec<usize> = (0..jobs.len()).filter(|&j| jobs[j].2).collect();
    for &j in &active_jobs { reports[j].c_tested = true; }

    // Work units: `(job_idx, map_idx)`
    let mut units: Vec<(usize, usize)> = Vec::with_capacity(active_jobs.len() * maps_92.len());
    for &j in &active_jobs {
        for (mi, mp) in maps_92.iter().enumerate() {
            if mp.is_canonical_92 {
                units.push((j, mi));
            }
        }
    }

    let partials: Vec<Mutex<Vec<(u64, Option<GappedCandidate>)>>> = (0..n_threads)
        .map(|_| Mutex::new(vec![(0u64, None); jobs.len()]))
        .collect();
    let next_u = AtomicUsize::new(0);

    // Precompute intra-ENE equal-P pairs (`0..13`), intra-BC equal-P pairs (`13..24`), and cross equal-P pairs!
    let mut ene_eq_p: Vec<(usize, usize)> = Vec::new();
    for i in 0..13 {
        for j in (i + 1)..13 {
            if CRIB24_PT[i] == CRIB24_PT[j] { ene_eq_p.push((i, j)); }
        }
    }
    let mut bc_eq_p: Vec<(usize, usize)> = Vec::new();
    for i in 13..24 {
        for j in (i + 1)..24 {
            if CRIB24_PT[i] == CRIB24_PT[j] { bc_eq_p.push((i - 13, j - 13)); }
        }
    }
    let mut cross_eq_p: Vec<(usize, usize)> = Vec::new();
    for i in 0..13 {
        for j in 13..24 {
            if CRIB24_PT[i] == CRIB24_PT[j] { cross_eq_p.push((i, j)); }
        }
    }

    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_u;
            let p_mtx = &partials[tid];
            let units_ref = &units;
            let c_streams = &core_streams;
            let eq_e = &ene_eq_p;
            let eq_b = &bc_eq_p;
            let eq_x = &cross_eq_p;

            s.spawn(move || {
                let mut loc = p_mtx.lock().unwrap();
                loop {
                    let ui = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ui >= units_ref.len() { break; }
                    let (j_idx, m_idx) = units_ref[ui];
                    let ct = &jobs[j_idx].1;
                    let mp = &maps_92[m_idx];

                    let mut c24 = [0u8; 24];
                    for i in 0..24 { c24[i] = ct[mp.c24[i]]; }

                    // Intra-ENE equal-C pairs with `P_i != P_j` => requires `K_i != K_j` in ALL 3 modes!
                    let mut ene_neq_k: Vec<(usize, usize)> = Vec::new();
                    let mut ene_eq_k: Vec<(usize, usize)> = Vec::new();
                    for &(i, j) in eq_e {
                        if c24[i] == c24[j] { ene_eq_k.push((i, j)); } else { ene_neq_k.push((i, j)); }
                    }
                    for i in 0..13 {
                        for j in (i + 1)..13 {
                            if c24[i] == c24[j] && CRIB24_PT[i] != CRIB24_PT[j] {
                                ene_neq_k.push((i, j));
                            }
                        }
                    }

                    let mut bc_neq_k: Vec<(usize, usize)> = Vec::new();
                    let mut bc_eq_k: Vec<(usize, usize)> = Vec::new();
                    for &(i, j) in eq_b {
                        if c24[13 + i] == c24[13 + j] { bc_eq_k.push((i, j)); } else { bc_neq_k.push((i, j)); }
                    }
                    for i in 0..11 {
                        for j in (i + 1)..11 {
                            if c24[13 + i] == c24[13 + j] && CRIB24_PT[13 + i] != CRIB24_PT[13 + j] {
                                bc_neq_k.push((i, j));
                            }
                        }
                    }

                    let mut cross_neq_k: Vec<(usize, usize)> = Vec::new();
                    let mut cross_eq_k: Vec<(usize, usize)> = Vec::new();
                    for &(i, j) in eq_x {
                        if c24[i] == c24[j] { cross_eq_k.push((i, j)); } else { cross_neq_k.push((i, j)); }
                    }
                    for i in 0..13 {
                        for j in 13..24 {
                            if c24[i] == c24[j] && CRIB24_PT[i] != CRIB24_PT[j] {
                                cross_neq_k.push((i, j));
                            }
                        }
                    }

                    for st in c_streams {
                        let raw = &st.raw;
                        let slen = raw.len() as isize;
                        let s_e_min = -mp.k_ene_min;
                        let s_e_max = slen - 1 - mp.k_ene_max;
                        let s_b_min = -mp.k_bc_min;
                        let s_b_max = slen - 1 - mp.k_bc_max;
                        if s_e_min > s_e_max || s_b_min > s_b_max { continue; }

                        let b_len = (s_b_max - s_b_min + 1) as usize;
                        let mut bc_ok = vec![false; b_len];
                        let mut bc_gf2_rows: Vec<([u32; 11], u32)> = vec![([0u32; 11], 0u32); b_len];
                        let mut ene_base_cp_mask = 0u32;
                        for i in 0..13 { ene_base_cp_mask |= (1u32 << c24[i]) | (1u32 << CRIB24_PT[i]); }
                        let mut bc_base_cp_mask = 0u32;
                        for i in 13..24 { bc_base_cp_mask |= (1u32 << c24[i]) | (1u32 << CRIB24_PT[i]); }

                        for sb in s_b_min..=s_b_max {
                            let mut ok = true;
                            for &(i, j) in &bc_eq_k {
                                if raw[(sb + mp.k24[13 + i] as isize) as usize] != raw[(sb + mp.k24[13 + j] as isize) as usize] {
                                    ok = false; break;
                                }
                            }
                            if ok {
                                for &(i, j) in &bc_neq_k {
                                    if raw[(sb + mp.k24[13 + i] as isize) as usize] == raw[(sb + mp.k24[13 + j] as isize) as usize] {
                                        ok = false; break;
                                    }
                                }
                            }
                            let mut kb = [0u8; 11];
                            if ok {
                                for i in 0..11 { kb[i] = raw[(sb + mp.k24[13 + i] as isize) as usize]; }
                                'bceqk: for i in 0..11 {
                                    for j in (i + 1)..11 {
                                        if kb[i] == kb[j] && ((c24[13 + i] == c24[13 + j]) != (CRIB24_PT[13 + i] == CRIB24_PT[13 + j])) {
                                            ok = false;
                                            break 'bceqk;
                                        }
                                    }
                                }
                            }
                            let idx_b = (sb - s_b_min) as usize;
                            bc_ok[idx_b] = ok;
                            if ok {
                                let mut r11 = [0u32; 11];
                                let mut am = bc_base_cp_mask;
                                for i in 0..11 {
                                    let kv = kb[i];
                                    am |= 1u32 << kv;
                                    r11[i] = (1u32 << c24[13 + i]) ^ (1u32 << CRIB24_PT[13 + i]) ^ (1u32 << kv);
                                }
                                bc_gf2_rows[idx_b] = (r11, am);
                            }
                        }

                        let mut k24 = [0u8; 24];
                        let mut triples = [(0u8, 0u8, 0u8); 24];

                        for se in s_e_min..=s_e_max {
                            let mut ok_e = true;
                            for &(i, j) in &ene_eq_k {
                                if raw[(se + mp.k24[i] as isize) as usize] != raw[(se + mp.k24[j] as isize) as usize] {
                                    ok_e = false; break;
                                }
                            }
                            if !ok_e { continue; }
                            for &(i, j) in &ene_neq_k {
                                if raw[(se + mp.k24[i] as isize) as usize] == raw[(se + mp.k24[j] as isize) as usize] {
                                    ok_e = false; break;
                                }
                            }
                            if !ok_e { continue; }

                            for i in 0..13 { k24[i] = raw[(se + mp.k24[i] as isize) as usize]; }
                            // Also check intra-ENE `K_i == K_j => (C_i == C_j <=> P_i == P_j)`!
                            for i in 0..13 {
                                for j in (i + 1)..13 {
                                    if k24[i] == k24[j] && ((c24[i] == c24[j]) != (CRIB24_PT[i] == CRIB24_PT[j])) {
                                        ok_e = false; break;
                                    }
                                }
                                if !ok_e { break; }
                            }
                            if !ok_e { continue; }

                            // Pre-reduce ENE's 13 mode-invariant GF(2) rows into upper-triangular basis ONCE per `se`!
                            let mut ene_basis = [0u32; 26];
                            let mut ene_rank = 0usize;
                            let mut ene_am = ene_base_cp_mask;
                            for i in 0..13 {
                                ene_am |= 1u32 << k24[i];
                                let mut row = (1u32 << c24[i]) ^ (1u32 << CRIB24_PT[i]) ^ (1u32 << k24[i]);
                                while row != 0 {
                                    let col = row.trailing_zeros() as usize;
                                    if ene_basis[col] != 0 { row ^= ene_basis[col]; }
                                    else { ene_basis[col] = row; ene_rank += 1; break; }
                                }
                            }

                            for &delta in &PART_C_GAPS {
                                let sb = se + delta;
                                if sb < s_b_min || sb > s_b_max { continue; }
                                let idx_b = (sb - s_b_min) as usize;
                                if !bc_ok[idx_b] { continue; }

                                // 1. Cheap cross-block equality/inequality checks FIRST!
                                let mut ok_x = true;
                                for &(i, j) in &cross_eq_k {
                                    if k24[i] != raw[(sb + mp.k24[j] as isize) as usize] { ok_x = false; break; }
                                }
                                if !ok_x { continue; }
                                for &(i, j) in &cross_neq_k {
                                    if k24[i] == raw[(sb + mp.k24[j] as isize) as usize] { ok_x = false; break; }
                                }
                                if !ok_x { continue; }

                                for i in 0..11 { k24[13 + i] = raw[(sb + mp.k24[13 + i] as isize) as usize]; }

                                'eqk: for i in 0..13 {
                                    for j in 13..24 {
                                        if k24[i] == k24[j] && ((c24[i] == c24[j]) != (CRIB24_PT[i] == CRIB24_PT[j])) {
                                            ok_x = false;
                                            break 'eqk;
                                        }
                                    }
                                }
                                if !ok_x { continue; }

                                // 2. Fast mode-shared 11-row upper-triangular GF(2) rank filter (3 instructions/row)!
                                let (ref r11, bc_am) = bc_gf2_rows[idx_b];
                                let tot_vars = (ene_am | bc_am).count_ones() as usize;
                                let mut basis = ene_basis;
                                let mut rank = ene_rank;
                                for &r_in in r11 {
                                    let mut row = r_in;
                                    while row != 0 {
                                        let col = row.trailing_zeros() as usize;
                                        if basis[col] != 0 { row ^= basis[col]; }
                                        else { basis[col] = row; rank += 1; break; }
                                    }
                                }
                                if tot_vars == rank && tot_vars > 13 {
                                    continue;
                                }

                                // Test all 3 modes: 0 = Vig `(C, P, K)`, 1 = Beau `(K, C, P)`, 2 = Var `(P, C, K)`
                                for mode in 0..3u8 {
                                    for i in 0..24 {
                                        triples[i] = match mode {
                                            0 => (c24[i], CRIB24_PT[i], k24[i]),
                                            1 => (k24[i], c24[i], CRIB24_PT[i]),
                                            _ => (CRIB24_PT[i], c24[i], k24[i]),
                                        };
                                    }
                                    if let Some(r_map) = solve_s2p_canonical(13, &triples) {
                                        loc[j_idx].0 += 1;
                                        let mut inv_r = [0u8; 26];
                                        for ch in 0..26 { inv_r[r_map[ch] as usize] = ch as u8; }

                                        let mut pt1 = [0u8; N];
                                        let mut pt2 = [0u8; N];
                                        for u in 0..N {
                                            let cv = r_map[ct[mp.c_pos[u]] as usize];
                                            let k1 = r_map[raw[(se + mp.k_pos[u] as isize).rem_euclid(slen) as usize] as usize];
                                            let k2 = r_map[raw[(sb + mp.k_pos[u] as isize).rem_euclid(slen) as usize] as usize];
                                            let pv1 = match mode {
                                                0 => (cv + 26 - k1) % 26,
                                                1 => (k1 + 26 - cv) % 26,
                                                _ => (cv + k1) % 26,
                                            };
                                            let pv2 = match mode {
                                                0 => (cv + 26 - k2) % 26,
                                                1 => (k2 + 26 - cv) % 26,
                                                _ => (cv + k2) % 26,
                                            };
                                            pt1[u] = inv_r[pv1 as usize];
                                            pt2[u] = inv_r[pv2 as usize];
                                        }
                                        let mode_nm = match mode { 0 => "vig", 1 => "beau", _ => "var" };
                                        for &sp in &[34usize, 48, 63] {
                                            let mut cand = [0u8; N];
                                            cand[0..sp].copy_from_slice(&pt1[0..sp]);
                                            cand[sp..N].copy_from_slice(&pt2[sp..N]);
                                            let ull = lm.score_unk73(&cand);
                                            if loc[j_idx].1.as_ref().map_or(true, |pr| ull > pr.unk_ll) {
                                                let alpha_s: String = inv_r.iter().map(|&v| (b'A' + v) as char).collect();
                                                loc[j_idx].1 = Some(GappedCandidate {
                                                    part: "PartC_ArbitraryS26_GappedRK",
                                                    desc: format!("C/map={}:{}/mode={}/st={}/se={}/delta={}/alpha={}", mp.id, mp.label, mode_nm, st.name, se, delta, alpha_s),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    delta,
                                                    u_split: sp,
                                                    unk_ll: ull,
                                                    pt: cand,
                                                });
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

    for p_mtx in partials {
        let loc_v = p_mtx.into_inner().unwrap();
        for (j, (cnt, cand)) in loc_v.into_iter().enumerate() {
            reports[j].c_gapped_sat_hits += cnt;
            if let Some(c) = cand {
                if reports[j].c_best.as_ref().map_or(true, |pr| c.unk_ll > pr.unk_ll) {
                    reports[j].c_best = Some(c);
                }
            }
        }
    }
}

// ============================================================================
// STARTUP SMALL-SCALE BRUTE-FORCE ORACLES
// ============================================================================

fn run_startup_oracles(alphas: &[Alpha26; 2], models: &[Model32]) -> usize {
    let mut total_checks = 0usize;

    // 1. Oracle 1 (`M = 2*3 = 6`: `solve_s2p_canonical(3, ...)` vs exhaustive `6! x 6 = 4,320` brute force across 200 trials!)
    let mut perms6: Vec<[u8; 6]> = Vec::with_capacity(720);
    {
        fn gen6(cur: &mut Vec<u8>, used: &mut [bool; 6], out: &mut Vec<[u8; 6]>) {
            if cur.len() == 6 {
                let mut a = [0u8; 6];
                a.copy_from_slice(cur);
                out.push(a);
                return;
            }
            for v in 0..6 {
                if !used[v] {
                    used[v] = true;
                    cur.push(v as u8);
                    gen6(cur, used, out);
                    cur.pop();
                    used[v] = false;
                }
            }
        }
        gen6(&mut Vec::new(), &mut [false; 6], &mut perms6);
    }
    assert_eq!(perms6.len(), 720);

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };

    for trial in 0..200usize {
        let n_eq = 6 + (trial % 10);
        let mut trs: Vec<(u8, u8, u8)> = Vec::with_capacity(n_eq);
        if trial % 2 == 0 {
            // Planted SAT instance with random `r in S_6` and `d in 0..6`!
            let r_true = &perms6[(next_u() as usize) % 720];
            let mut inv = [0u8; 6];
            for i in 0..6 { inv[r_true[i] as usize] = i as u8; }
            let d_true = (next_u() % 6) as u8;
            for _ in 0..n_eq {
                let y = (next_u() % 6) as u8;
                let z = (next_u() % 6) as u8;
                let rx = (r_true[y as usize] + r_true[z as usize] + d_true) % 6;
                trs.push((inv[rx as usize], y, z));
            }
            // Corrupt 1 equation on half of the planted trials to test near-SAT contradictions!
            if trial % 4 == 2 {
                let bad_x = (trs[0].0 + 1 + (next_u() % 5) as u8) % 6;
                trs[0].0 = bad_x;
            }
        } else {
            for _ in 0..n_eq {
                trs.push(((next_u() % 6) as u8, (next_u() % 6) as u8, (next_u() % 6) as u8));
            }
        }

        let csp_res = solve_s2p_canonical(3, &trs);
        let mut bf_sat = false;
        'bf: for r in &perms6 {
            for d in 0..6u8 {
                if trs.iter().all(|&(x, y, z)| (r[x as usize] + 6 - ((r[y as usize] + r[z as usize]) % 6)) % 6 == d) {
                    bf_sat = true;
                    break 'bf;
                }
            }
        }
        assert_eq!(
            csp_res.is_some(),
            bf_sat,
            "S_6 CSP mismatch on trial {}: csp={} vs bf={}",
            trial, csp_res.is_some(), bf_sat
        );
        if let Some(sol) = csp_res {
            let mut seen = 0u32;
            for i in 0..6 { seen |= 1u32 << sol[i]; }
            assert_eq!(seen, (1 << 6) - 1);
            for &(x, y, z) in &trs {
                assert_eq!(sol[x as usize], (sol[y as usize] + sol[z as usize]) % 6);
            }
        }
        total_checks += 1;
    }

    // 2. Oracle 2 (`Part A` 60-bit/50-bit Hash-Index vs Naive `d in 0..26` Brute Force on synthetic stream!)
    let mut raw_st = vec![0u8; 220];
    for i in 0..220 { raw_st[i] = (next_u() % 26) as u8; }
    let st0 = StreamData {
        id: 0,
        name: "ora_st".to_string(),
        part_c_core: false,
        rk_idx: [
            raw_st.iter().map(|&c| alphas[0].to_idx[c as usize]).collect(),
            raw_st.iter().map(|&c| alphas[1].to_idx[c as usize]).collect(),
        ],
        raw: raw_st.clone(),
    };
    let idx13 = [CorpusDiffIndex::build_13(std::slice::from_ref(&st0), 0), CorpusDiffIndex::build_13(std::slice::from_ref(&st0), 1)];
    for m_i in [0usize, 5, 13, 22, 31] {
        let mdl = &models[m_i];
        // Plant an ENE window at offset 47 (reversed) with shift `d_prime = 19`
        let dp_plant = 19u8;
        let mut c13 = [0u8; 13];
        for i in 0..13 {
            let k_ch = raw_st[47 + 12 - i];
            // Invert `dec_p`: find `c_ch` s.t. `mdl.dec_p(c_ch, k_ch, dp_plant) == ENE_PT[i]`
            let mut found_c = 255u8;
            for c_try in 0..26u8 {
                if mdl.dec_p(c_try, k_ch, dp_plant, alphas) == ENE_PT[i] { found_c = c_try; break; }
            }
            c13[i] = found_c;
        }
        let mut ve = [0u8; 13];
        for i in 0..13 { ve[i] = mdl.req_v(c13[i], ENE_PT[i], alphas); }
        let hits = idx13[mdl.ak].query(pack_diffs_13(&ve));

        // Naive brute force over `(rev_dir in 0..2, off in 0..=207, dp in 0..26)`
        let mut bf_cnt = 0usize;
        for rev in 0..2u8 {
            for off in 0..=(220 - 13) {
                for dp in 0..26u8 {
                    let ok = (0..13).all(|i| {
                        let k_ch = if rev == 0 { raw_st[off + i] } else { raw_st[off + 12 - i] };
                        mdl.dec_p(c13[i], k_ch, dp, alphas) == ENE_PT[i]
                    });
                    if ok { bf_cnt += 1; }
                }
            }
        }
        assert!(bf_cnt >= 1 && hits.len() == bf_cnt, "Part A hash oracle mismatch: {} vs {}", hits.len(), bf_cnt);
        total_checks += 1;
    }

    // 3. Oracle 3 (`Part B2` 2-Half Pigeonhole `ENE >= 12/13 & BC >= 10/11` vs Naive 3-Loop Brute Force!)
    {
        let mut id_pos = [0usize; N];
        for idx in 0..N { id_pos[idx] = idx; }
        let mp0 = Map97::from_97(0, "id".to_string(), true, id_pos, id_pos);
        let mdl = &models[9]; // cross-alphabet model
        let dp_true = 14u8;
        let s_true = 25usize;
        let delta_true = 17isize;
        let sb_true = (s_true as isize + delta_true) as usize;
        let mut ct_syn = [0u8; N];
        for idx in 0..N { ct_syn[idx] = (next_u() % 26) as u8; }
        // Plant ENE at `s_true` with 1 intentional error at i=4, and BC at `sb_true` with 1 intentional error at j=7!
        for i in 0..13 {
            let k_ch = st0.raw[s_true + mp0.k24[i]];
            let want_p = if i == 4 { (ENE_PT[i] + 1) % 26 } else { ENE_PT[i] };
            for c_try in 0..26u8 {
                if mdl.dec_p(c_try, k_ch, dp_true, alphas) == want_p { ct_syn[mp0.c24[i]] = c_try; break; }
            }
        }
        for j in 0..11 {
            let k_ch = st0.raw[sb_true + mp0.k24[13 + j]];
            let want_p = if j == 7 { (BC_PT[j] + 1) % 26 } else { BC_PT[j] };
            for c_try in 0..26u8 {
                if mdl.dec_p(c_try, k_ch, dp_true, alphas) == want_p { ct_syn[mp0.c24[13 + j]] = c_try; break; }
            }
        }
        let lm_dummy = LmModels { log_pi: [-3.2; 26], log_t: [[-3.2; 26]; 26] };
        let jobs_ora = vec![("ora_b2".to_string(), ct_syn, false)];
        let mut rep_ora = vec![JobReport::default()];
        solve_part_b_all_jobs(&jobs_ora, std::slice::from_ref(&mp0), models, alphas, std::slice::from_ref(&st0), &lm_dummy, &mut rep_ora, 1);

        // Naive brute force over all `32` models x `s_e` x `s_b in [s_e-256..=s_e+256]` x `dp in 0..26`
        let mut bf_b2 = 0u64;
        let slen = st0.raw.len() as isize;
        for m_ref in models {
            let mut ve = [0u8; 13];
            let mut vb = [0u8; 11];
            for i in 0..13 { ve[i] = m_ref.req_v(ct_syn[mp0.c24[i]], ENE_PT[i], alphas); }
            for i in 0..11 { vb[i] = m_ref.req_v(ct_syn[mp0.c24[13 + i]], BC_PT[i], alphas); }
            let rk = &st0.rk_idx[m_ref.ak];
            for se in (-mp0.k_ene_min)..=(slen - 1 - mp0.k_ene_max) {
                for dp in 0..26u8 {
                    let me = (0..13).filter(|&i| rk[(se + mp0.k24[i] as isize) as usize] == (ve[i] + dp) % 26).count();
                    if me >= 12 {
                        let lo = (se - 256).max(-mp0.k_bc_min);
                        let hi = (se + 256).min(slen - 1 - mp0.k_bc_max);
                        for sb in lo..=hi {
                            let mb = (0..11).filter(|&j| rk[(sb + mp0.k24[13 + j] as isize) as usize] == (vb[j] + dp) % 26).count();
                            if mb >= 10 { bf_b2 += 1; }
                        }
                    }
                }
            }
        }
        assert!(bf_b2 >= 1 && rep_ora[0].b2_gapped_err_hits == bf_b2, "Part B2 Pigeonhole oracle mismatch: {} vs {}", rep_ora[0].b2_gapped_err_hits, bf_b2);
        total_checks += 1;
    }

    total_checks
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_path = String::new();
    let mut route_names_path = String::new();
    let mut maps_path = String::new();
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
            "--maps" => { maps_path = args[i + 1].clone(); i += 2; }
            "--streams" => { streams_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let alphas = [Alpha26::new("STD", STD_ALPHA), Alpha26::new("KRY", KRY_ALPHA)];
    let models = Model32::build_all();
    let lm = LmModels::load(&lm_path);

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&alphas, &models);
    println!("  [Rust] Startup exactness oracles PASS ({}/{} checks incl. 200 S_6 brute-force trials in {:.3}s)", ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // Load routes (`105,982`)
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

    // Load maps (`id \t is_canon92 \t label \t c97 \t k97`)
    let mut maps: Vec<Map97> = Vec::new();
    for line in BufReader::new(File::open(&maps_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 5);
        let id: usize = cols[0].parse().unwrap();
        let is_c92 = cols[1] == "1";
        let label = cols[2].to_string();
        let cv: Vec<usize> = cols[3].split(',').map(|x| x.parse().unwrap()).collect();
        let kv: Vec<usize> = cols[4].split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(cv.len(), N);
        assert_eq!(kv.len(), N);
        let mut ca = [0usize; N];
        let mut ka = [0usize; N];
        ca.copy_from_slice(&cv);
        ka.copy_from_slice(&kv);
        maps.push(Map97::from_97(id, label, is_c92, ca, ka));
    }

    // Load streams (`name \t part_c_core \t alpha_file_path`)
    let mut streams: Vec<StreamData> = Vec::new();
    for line in BufReader::new(File::open(&streams_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 3);
        let name = cols[0].to_string();
        let part_c_core = cols[1] == "1";
        let txt = fs::read_to_string(cols[2]).expect("Failed to read stream alpha");
        let raw: Vec<u8> = txt.bytes().filter(|b| b.is_ascii_uppercase()).map(|b| b - b'A').collect();
        let rk0: Vec<u8> = raw.iter().map(|&c| alphas[0].to_idx[c as usize]).collect();
        let rk1: Vec<u8> = raw.iter().map(|&c| alphas[1].to_idx[c as usize]).collect();
        let sid = streams.len();
        streams.push(StreamData { id: sid, name, part_c_core, raw, rk_idx: [rk0, rk1] });
    }
    let total_chars: usize = streams.iter().map(|s| s.raw.len()).sum();
    let core_chars: usize = streams.iter().filter(|s| s.part_c_core).map(|s| s.raw.len()).sum();
    println!("  [Rust] Loaded {} primary streams ({} chars total, {} core chars) & {} position maps", streams.len(), total_chars, core_chars, maps.len());
    let _ = std::io::stdout().flush();

    // Load jobs (`id \t run_part_c \t ct97`)
    let mut jobs: Vec<(String, [u8; N], bool)> = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 3);
        let mut ct = [0u8; N];
        for (idx, b) in cols[2].bytes().enumerate() { ct[idx] = b - b'A'; }
        jobs.push((cols[0].to_string(), ct, cols[1] == "1"));
    }

    let mut reports: Vec<JobReport> = jobs
        .iter()
        .map(|(id, _, _)| {
            let mut r = JobReport::default();
            r.job_id = id.clone();
            r
        })
        .collect();

    // ---- Execute Part A ----
    let t_idx = Instant::now();
    let idx_ene = [CorpusDiffIndex::build_13(&streams, 0), CorpusDiffIndex::build_13(&streams, 1)];
    let idx_bc = [CorpusDiffIndex::build_11(&streams, 0), CorpusDiffIndex::build_11(&streams, 1)];
    println!(
        "  [Rust] Built Part A 60-bit/50-bit corpus diff indexes ({} ENE entries, {} BC entries) in {:.2}s",
        idx_ene[0].entries.len(), idx_bc[0].entries.len(), t_idx.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let t_pa = Instant::now();
    solve_part_a_all_jobs(&jobs, &routes, &route_names, &models, &alphas, &streams, &idx_ene, &idx_bc, &lm, &mut reports, n_threads);
    println!("  [Rust] Part A (105,982 routes x 832 models x unbounded gap across {} jobs) done in {:.2}s", jobs.len(), t_pa.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // Drop Part A indexes to free ~140 MB before Part B/C
    drop(idx_ene);
    drop(idx_bc);

    // ---- Execute Part B1 & B2 ----
    let t_pb = Instant::now();
    solve_part_b_all_jobs(&jobs, &maps, &models, &alphas, &streams, &lm, &mut reports, n_threads);
    println!("  [Rust] Part B1+B2 ({} maps unbounded + 92 maps 1-err/crib x [-256,+256] gap) done in {:.2}s", maps.len(), t_pb.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    // ---- Execute Part C ----
    let t_pc = Instant::now();
    solve_part_c_selected_jobs(&jobs, &maps, &streams, &lm, &mut reports, n_threads);
    println!("  [Rust] Part C (Arbitrary S_26 x 92 maps x 3 modes x 40 non-zero gaps on core streams) done in {:.2}s", t_pc.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"total_corpus_chars\": {},", total_chars).unwrap();
    writeln!(out, "  \"part_c_core_chars\": {},", core_chars).unwrap();
    writeln!(out, "  \"n_streams\": {},", streams.len()).unwrap();
    writeln!(out, "  \"n_routes_part_a\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_maps_part_b1\": {},", maps.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, r) in reports.iter().enumerate() {
        let comma = if i + 1 < reports.len() { "," } else { "" };
        writeln!(out, "    {}{}", r.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
