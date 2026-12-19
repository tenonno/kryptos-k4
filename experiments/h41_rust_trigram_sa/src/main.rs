use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

// Real English 97-char benchmarks (K3 prefix & K2 prefix) and K1 (63 chars)
const K3_BENCH_97: &str =
    "SLOWLYDESPARATLYSLOWLYTHEREMAINSOFPASSAGEDEBRISTHATENCUMBEREDTHELOWERPARTOFTHEDOORWAYWASREMOVEDWI";
const K2_BENCH_97: &str =
    "ITWASTOTALLYINVISIBLEHOWSTHATPOSSIBLETHEYUSEDTHEEARTHSMAGNETICFIELDXTHEINFORMATIONWASGATHEREDANDT";
const K1_BENCH_63: &str =
    "BETWEENSUBTLESHADINGANDTHEABSENCEOFLIGHTLIESTHENUANCEOFIQLUSION";

// 24 official K4 cribs: (0-indexed pos, plaintext char 0..25)
const CRIBS: [(usize, u8); 24] = [
    (21, b'E' - b'A'),
    (22, b'A' - b'A'),
    (23, b'S' - b'A'),
    (24, b'T' - b'A'),
    (25, b'N' - b'A'),
    (26, b'O' - b'A'),
    (27, b'R' - b'A'),
    (28, b'T' - b'A'),
    (29, b'H' - b'A'),
    (30, b'E' - b'A'),
    (31, b'A' - b'A'),
    (32, b'S' - b'A'),
    (33, b'T' - b'A'),
    (63, b'B' - b'A'),
    (64, b'E' - b'A'),
    (65, b'R' - b'A'),
    (66, b'L' - b'A'),
    (67, b'I' - b'A'),
    (68, b'N' - b'A'),
    (69, b'C' - b'A'),
    (70, b'L' - b'A'),
    (71, b'O' - b'A'),
    (72, b'C' - b'A'),
    (73, b'K' - b'A'),
];

// Standard English unigram frequencies (percent, Peter Norvig / Google Books)
const ENG_UNI: [f64; 26] = [
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153,
    0.772, 4.025, 2.406, 6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056,
    2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
];

// Top English bigrams (pair, frequency in percent)
const TOP_BIGRAMS: [(&str, f64); 120] = [
    ("TH", 3.56), ("HE", 3.07), ("IN", 2.43), ("ER", 2.05), ("AN", 1.99),
    ("RE", 1.85), ("ON", 1.76), ("AT", 1.49), ("EN", 1.45), ("ND", 1.35),
    ("TI", 1.34), ("ES", 1.34), ("OR", 1.28), ("TE", 1.20), ("OF", 1.17),
    ("ED", 1.17), ("IS", 1.13), ("IT", 1.12), ("AL", 1.09), ("AR", 1.07),
    ("ST", 1.05), ("TO", 1.04), ("NT", 1.04), ("NG", 0.95), ("SE", 0.93),
    ("HA", 0.93), ("AS", 0.87), ("OU", 0.87), ("IO", 0.83), ("LE", 0.83),
    ("VE", 0.83), ("CO", 0.79), ("ME", 0.79), ("DE", 0.76), ("HI", 0.76),
    ("RI", 0.73), ("RO", 0.73), ("IC", 0.70), ("NE", 0.69), ("EA", 0.69),
    ("RA", 0.69), ("CE", 0.65), ("LI", 0.62), ("CH", 0.60), ("LL", 0.58),
    ("BE", 0.58), ("MA", 0.57), ("SI", 0.55), ("OM", 0.55), ("UR", 0.54),
    ("CA", 0.54), ("EL", 0.53), ("TA", 0.53), ("LA", 0.53), ("NS", 0.51),
    ("DI", 0.50), ("FO", 0.49), ("HO", 0.48), ("PE", 0.48), ("EC", 0.48),
    ("PR", 0.47), ("NO", 0.47), ("CT", 0.46), ("US", 0.45), ("AC", 0.45),
    ("OT", 0.44), ("IL", 0.43), ("TR", 0.43), ("LY", 0.43), ("NC", 0.42),
    ("ET", 0.41), ("UT", 0.41), ("SS", 0.41), ("SO", 0.40), ("RS", 0.40),
    ("UN", 0.40), ("LO", 0.39), ("WA", 0.39), ("GE", 0.39), ("IE", 0.39),
    ("WH", 0.38), ("EE", 0.38), ("WI", 0.37), ("EM", 0.37), ("AD", 0.37),
    ("OL", 0.37), ("RT", 0.36), ("PO", 0.36), ("WE", 0.36), ("NA", 0.35),
    ("UL", 0.35), ("NI", 0.34), ("TS", 0.34), ("MO", 0.34), ("OW", 0.33),
    ("PA", 0.32), ("IM", 0.32), ("MI", 0.32), ("AI", 0.32), ("SH", 0.32),
    ("IR", 0.32), ("SU", 0.31), ("ID", 0.30), ("OS", 0.29), ("IV", 0.29),
    ("IA", 0.29), ("AM", 0.28), ("FI", 0.28), ("CI", 0.28), ("VI", 0.27),
    ("PL", 0.26), ("IG", 0.26), ("TU", 0.26), ("EV", 0.26), ("LD", 0.25),
    ("RY", 0.25), ("MP", 0.24), ("FE", 0.24), ("BL", 0.23), ("AB", 0.23),
];

// Top-150 English trigrams (trigram, frequency in percent; Norvig / English corpus)
const TOP_TRIGRAMS: [(&str, f64); 150] = [
    ("THE", 1.81), ("AND", 0.73), ("ING", 0.72), ("ENT", 0.42), ("ION", 0.42),
    ("HER", 0.36), ("FOR", 0.34), ("THA", 0.33), ("NTH", 0.33), ("INT", 0.32),
    ("ERE", 0.31), ("TIO", 0.31), ("TER", 0.30), ("EST", 0.28), ("ERS", 0.28),
    ("ATI", 0.26), ("HAT", 0.26), ("ATE", 0.25), ("ALL", 0.25), ("ETH", 0.24),
    ("HES", 0.24), ("VER", 0.24), ("HIS", 0.24), ("OFT", 0.22), ("ITH", 0.21),
    ("FTH", 0.21), ("STH", 0.21), ("OTH", 0.21), ("RES", 0.21), ("ONT", 0.20),
    ("DTH", 0.20), ("ARE", 0.20), ("REA", 0.19), ("EAR", 0.19), ("WAS", 0.19),
    ("SIN", 0.19), ("STO", 0.19), ("TTH", 0.19), ("STA", 0.19), ("THI", 0.19),
    ("TIN", 0.18), ("TED", 0.18), ("WIT", 0.18), ("SAN", 0.18), ("EDI", 0.18),
    ("RTH", 0.18), ("EVE", 0.18), ("CON", 0.18), ("COM", 0.18), ("ONE", 0.17),
    ("OUR", 0.17), ("PRO", 0.17), ("YOU", 0.17), ("NOT", 0.17), ("ORT", 0.17),
    ("AVE", 0.17), ("MEN", 0.17), ("NDE", 0.17), ("ONS", 0.17), ("STR", 0.16),
    ("OUT", 0.16), ("IST", 0.16), ("INE", 0.16), ("OME", 0.16), ("MAN", 0.16),
    ("PER", 0.16), ("DIN", 0.16), ("NCE", 0.16), ("IVE", 0.16), ("ART", 0.16),
    ("ILL", 0.15), ("ESS", 0.15), ("IND", 0.15), ("ROM", 0.15), ("FRO", 0.15),
    ("HAV", 0.15), ("HIN", 0.15), ("HEN", 0.15), ("ORE", 0.15), ("LES", 0.15),
    ("AIN", 0.15), ("UND", 0.15), ("EAS", 0.15), ("CAN", 0.15), ("TRA", 0.14),
    ("TOR", 0.14), ("RAT", 0.14), ("PRE", 0.14), ("WHO", 0.14), ("ANT", 0.14),
    ("CTI", 0.14), ("BLE", 0.14), ("DIS", 0.14), ("ECT", 0.14), ("END", 0.14),
    ("OUT", 0.14), ("USE", 0.14), ("DER", 0.14), ("PAR", 0.14), ("BUT", 0.14),
    ("AGE", 0.13), ("HAS", 0.13), ("WHI", 0.13), ("HIC", 0.13), ("ICH", 0.13),
    ("RED", 0.13), ("MOR", 0.13), ("SEN", 0.13), ("AST", 0.13), ("SER", 0.13),
    ("RAN", 0.13), ("SIO", 0.13), ("TAN", 0.13), ("WER", 0.13), ("NES", 0.13),
    ("OUS", 0.13), ("LAN", 0.13), ("CAL", 0.13), ("TEN", 0.13), ("LAT", 0.12),
    ("LIN", 0.12), ("PRI", 0.12), ("NAL", 0.12), ("NAT", 0.12), ("ANG", 0.12),
    ("NOR", 0.12), ("BER", 0.12), ("ERA", 0.12), ("SHE", 0.12), ("ANS", 0.12),
    ("TIC", 0.12), ("ICA", 0.12), ("ACE", 0.12), ("ACT", 0.12), ("INS", 0.12),
    ("MIN", 0.12), ("POS", 0.12), ("REC", 0.12), ("INC", 0.12), ("DES", 0.12),
    ("LOW", 0.11), ("WOR", 0.11), ("OLD", 0.11), ("NEW", 0.11), ("DAY", 0.11),
    ("WAY", 0.11), ("MAY", 0.11), ("ANY", 0.11), ("NOW", 0.11), ("TWO", 0.11),
];

struct LangModel {
    uni_logp: [f32; 26],
    // Indexed by (a << 10) | (b << 5) | c
    tri_logp: Vec<f32>,
}

impl LangModel {
    fn new() -> Self {
        // 1. Normalized unigram probabilities
        let uni_sum: f64 = ENG_UNI.iter().sum();
        let mut p_uni = [0.0f64; 26];
        let mut uni_logp = [0.0f32; 26];
        for i in 0..26 {
            p_uni[i] = ENG_UNI[i] / uni_sum;
            uni_logp[i] = p_uni[i].ln() as f32;
        }

        // 2. Build smoothed 26x26 bigram probability matrix P(a, b)
        let mut p_bi = [[0.0f64; 26]; 26];
        let mut in_top_bi = [[false; 26]; 26];
        let mut top_bi_sum = 0.0f64;
        for &(s, pct) in &TOP_BIGRAMS {
            let b = s.as_bytes();
            let a = (b[0] - b'A') as usize;
            let c = (b[1] - b'A') as usize;
            if !in_top_bi[a][c] {
                p_bi[a][c] = pct / 100.0;
                in_top_bi[a][c] = true;
                top_bi_sum += p_bi[a][c];
            }
        }
        // Remaining probability mass distributed via unigram product with floor
        let rem_bi = (1.0 - top_bi_sum).max(0.05);
        let mut back_bi_sum = 0.0f64;
        for a in 0..26 {
            for b in 0..26 {
                if !in_top_bi[a][b] {
                    back_bi_sum += p_uni[a] * p_uni[b] + 1e-5;
                }
            }
        }
        for a in 0..26 {
            for b in 0..26 {
                if !in_top_bi[a][b] {
                    p_bi[a][b] = rem_bi * (p_uni[a] * p_uni[b] + 1e-5) / back_bi_sum;
                }
            }
        }
        // Conditional P(b | a)
        let mut p_cond = [[0.0f64; 26]; 26];
        for a in 0..26 {
            let row_sum: f64 = p_bi[a].iter().sum();
            for b in 0..26 {
                p_cond[a][b] = p_bi[a][b] / row_sum;
            }
        }

        // 3. Build 26x26x26 trigram model from Top-150 trigrams + Markov bigram backoff
        let mut p_tri = vec![0.0f64; 26 * 26 * 26];
        let mut in_top_tri = vec![false; 26 * 26 * 26];
        let mut top_tri_sum = 0.0f64;
        for &(s, pct) in &TOP_TRIGRAMS {
            let b = s.as_bytes();
            let i0 = (b[0] - b'A') as usize;
            let i1 = (b[1] - b'A') as usize;
            let i2 = (b[2] - b'A') as usize;
            let idx = i0 * 676 + i1 * 26 + i2;
            if !in_top_tri[idx] {
                p_tri[idx] = pct / 100.0;
                in_top_tri[idx] = true;
                top_tri_sum += p_tri[idx];
            }
        }
        let rem_tri = (1.0 - top_tri_sum).max(0.1);
        let mut back_tri_sum = 0.0f64;
        for a in 0..26 {
            for b in 0..26 {
                for c in 0..26 {
                    let idx = a * 676 + b * 26 + c;
                    if !in_top_tri[idx] {
                        let est = p_bi[a][b] * p_cond[b][c] + 1e-7;
                        p_tri[idx] = est;
                        back_tri_sum += est;
                    }
                }
            }
        }
        let mut tri_logp = vec![-15.0f32; 32768];
        for a in 0..26 {
            for b in 0..26 {
                for c in 0..26 {
                    let idx = a * 676 + b * 26 + c;
                    let prob = if in_top_tri[idx] {
                        p_tri[idx]
                    } else {
                        rem_tri * p_tri[idx] / back_tri_sum
                    };
                    let bit_idx = (a << 10) | (b << 5) | c;
                    tri_logp[bit_idx] = prob.max(1e-9).ln() as f32;
                }
            }
        }

        LangModel { uni_logp, tri_logp }
    }

    #[inline(always)]
    fn score_slice(&self, text: &[u8]) -> f32 {
        if text.len() < 3 {
            return 0.0;
        }
        let tbl = self.tri_logp.as_slice();
        let mut idx = ((text[0] as usize) << 5) | (text[1] as usize);
        let mut sum = 0.0f32;
        for &c in &text[2..] {
            idx = ((idx & 1023) << 5) | (c as usize);
            // SAFETY: a, b, c are always in 0..26, so idx < 32768
            sum += unsafe { *tbl.get_unchecked(idx) };
        }
        sum
    }
}

#[inline(always)]
fn ioc_slice(text: &[u8]) -> f64 {
    let mut counts = [0u32; 26];
    for &c in text {
        counts[c as usize] += 1;
    }
    let mut num = 0u64;
    for &cnt in &counts {
        num += (cnt as u64) * (cnt.saturating_sub(1) as u64);
    }
    let n = text.len() as u64;
    (num as f64) / ((n * (n - 1)) as f64)
}

fn str_to_nums(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b - b'A').collect()
}

fn nums_to_str(v: &[u8]) -> String {
    v.iter().map(|&c| (c + b'A') as char).collect()
}

// Fast deterministic PRNG (xoshiro256**)
struct Rng {
    s: [u64; 4],
}

impl Rng {
    fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            *slot = z ^ (z >> 31);
        }
        Rng { s }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline(always)]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }

    fn shuffle(&mut self, slice: &mut [u8]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

// ============================================================================
// Columnar Transposition helpers
// ============================================================================

#[inline]
fn build_columnar_dec_map(w: usize, perm: &[u8], dec_map: &mut [u8; N]) {
    let base_len = N / w;
    let rem = N % w;
    let mut out_idx = 0usize;
    for j in 0..w {
        let col = perm[j] as usize;
        let col_len = base_len + if col < rem { 1 } else { 0 };
        let mut in_idx = col;
        for _ in 0..col_len {
            dec_map[in_idx] = out_idx as u8;
            in_idx += w;
            out_idx += 1;
        }
    }
}

fn encrypt_frontier_a(
    pt: &[u8; N],
    alpha: &[u8; 26],
    key: &[u8],
    w: usize,
    perm: &[u8],
    dir_trans_sub: bool,
) -> [u8; N] {
    let mut inv_alpha = [0u8; 26];
    for i in 0..26 {
        inv_alpha[alpha[i] as usize] = i as u8;
    }
    let mut dec_map = [0u8; N];
    build_columnar_dec_map(w, perm, &mut dec_map);
    let mut enc_map = [0u8; N];
    for i in 0..N {
        enc_map[dec_map[i] as usize] = i as u8;
    }
    let p = key.len();
    let mut out = [0u8; N];
    if !dir_trans_sub {
        // Sub -> Trans
        let mut mid = [0u8; N];
        for i in 0..N {
            let v = (inv_alpha[pt[i] as usize] + key[i % p]) % 26;
            mid[i] = alpha[v as usize];
        }
        for o in 0..N {
            out[o] = mid[enc_map[o] as usize];
        }
    } else {
        // Trans -> Sub
        let mut mid = [0u8; N];
        for o in 0..N {
            mid[o] = pt[enc_map[o] as usize];
        }
        for o in 0..N {
            let v = (inv_alpha[mid[o] as usize] + key[o % p]) % 26;
            out[o] = alpha[v as usize];
        }
    }
    out
}

#[inline]
fn eval_frontier_a(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    alpha: &[u8; 26],
    inv_alpha: &[u8; 26],
    dec_map: &[u8; N],
    p: usize,
    dir_trans_sub: bool,
    lm: &LangModel,
    pt_out: &mut [u8; N],
    key_out: &mut [u8; 12],
) -> (usize, f32) {
    // Vote on required key shift per slot 0..p
    let mut counts = [[0u8; 26]; 12];
    let mut slot_has_crib = [false; 12];
    let mut slot_best_cnt = [0u8; 12];
    let mut slot_best_k = [0u8; 12];

    if !dir_trans_sub {
        // Sub -> Trans: M[pos] = CT[dec_map[pos]], slot = pos % p
        for &(pos, p_ch) in cribs {
            let slot = pos % p;
            let c_ch = ct[dec_map[pos] as usize];
            let req_k = (inv_alpha[c_ch as usize] + 26 - inv_alpha[p_ch as usize]) % 26;
            let c = counts[slot][req_k as usize] + 1;
            counts[slot][req_k as usize] = c;
            slot_has_crib[slot] = true;
            if c > slot_best_cnt[slot] {
                slot_best_cnt[slot] = c;
                slot_best_k[slot] = req_k;
            }
        }
    } else {
        // Trans -> Sub: M[j] = P[pos] where j = dec_map[pos], slot = j % p
        for &(pos, p_ch) in cribs {
            let j = dec_map[pos] as usize;
            let slot = j % p;
            let c_ch = ct[j];
            let req_k = (inv_alpha[c_ch as usize] + 26 - inv_alpha[p_ch as usize]) % 26;
            let c = counts[slot][req_k as usize] + 1;
            counts[slot][req_k as usize] = c;
            slot_has_crib[slot] = true;
            if c > slot_best_cnt[slot] {
                slot_best_cnt[slot] = c;
                slot_best_k[slot] = req_k;
            }
        }
    }

    let mut crib_matches = 0usize;
    for s in 0..p {
        if slot_has_crib[s] {
            crib_matches += slot_best_cnt[s] as usize;
            key_out[s] = slot_best_k[s];
        } else {
            // Unigram-optimal key for unconstrained slot
            let mut best_k = 0u8;
            let mut best_u = f32::NEG_INFINITY;
            for k in 0..26u8 {
                let mut u = 0.0f32;
                let mut idx = s;
                while idx < N {
                    let c_ch = if !dir_trans_sub {
                        ct[dec_map[idx] as usize]
                    } else {
                        ct[idx]
                    };
                    let v = (inv_alpha[c_ch as usize] + 26 - k) % 26;
                    u += lm.uni_logp[alpha[v as usize] as usize];
                    idx += p;
                }
                if u > best_u {
                    best_u = u;
                    best_k = k;
                }
            }
            key_out[s] = best_k;
        }
    }

    // Decrypt all 97 chars
    if !dir_trans_sub {
        for i in 0..N {
            let c_ch = ct[dec_map[i] as usize];
            let v = (inv_alpha[c_ch as usize] + 26 - key_out[i % p]) % 26;
            pt_out[i] = alpha[v as usize];
        }
    } else {
        for i in 0..N {
            let j = dec_map[i] as usize;
            let c_ch = ct[j];
            let v = (inv_alpha[c_ch as usize] + 26 - key_out[j % p]) % 26;
            pt_out[i] = alpha[v as usize];
        }
    }

    let tri = lm.score_slice(pt_out);
    (crib_matches, tri)
}

#[derive(Clone)]
struct BestA {
    dir_trans_sub: bool,
    w: usize,
    p: usize,
    cribs: usize,
    tri_score: f32,
    ioc: f64,
    alpha: [u8; 26],
    perm: [u8; 14],
    key: [u8; 12],
    pt: [u8; N],
}

impl Default for BestA {
    fn default() -> Self {
        BestA {
            dir_trans_sub: false,
            w: 7,
            p: 4,
            cribs: 0,
            tri_score: f32::NEG_INFINITY,
            ioc: 0.0,
            alpha: [0; 26],
            perm: [0; 14],
            key: [0; 12],
            pt: [0; N],
        }
    }
}

fn run_frontier_a_task(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    dir_trans_sub: bool,
    w: usize,
    p: usize,
    restarts: usize,
    steps: usize,
    lm: &LangModel,
    rng: &mut Rng,
) -> (BestA, BestA, u64) {
    let mut best_overall = BestA::default();
    let mut best_hi_crib = BestA::default();
    let mut evals = 0u64;

    const W_CRIB: f32 = 28.0;
    let t_start: f32 = 18.0;
    let t_end: f32 = 0.35;
    let cool_factor: f32 = (t_end / t_start).powf(256.0 / (steps as f32));

    let mut pt = [0u8; N];
    let mut key = [0u8; 12];
    let mut dec_map = [0u8; N];
    let mut cand_dec_map = [0u8; N];

    for r in 0..restarts {
        let mut alpha = [0u8; 26];
        for i in 0..26 {
            alpha[i] = i as u8;
        }
        if r == 0 {
            // Start 1st restart from KRYPTOS alphabet
            for (i, b) in KRYPTOS_ALPHA_STR.bytes().enumerate() {
                alpha[i] = b - b'A';
            }
        } else {
            rng.shuffle(&mut alpha);
        }
        let mut inv_alpha = [0u8; 26];
        for i in 0..26 {
            inv_alpha[alpha[i] as usize] = i as u8;
        }

        let mut perm = [0u8; 14];
        for i in 0..w {
            perm[i] = i as u8;
        }
        rng.shuffle(&mut perm[..w]);
        build_columnar_dec_map(w, &perm[..w], &mut dec_map);

        let (mut cur_cribs, mut cur_tri) = eval_frontier_a(
            ct, cribs, &alpha, &inv_alpha, &dec_map, p, dir_trans_sub, lm, &mut pt, &mut key,
        );
        let mut cur_obj = (cur_cribs as f32) * W_CRIB + cur_tri;
        evals += 1;

        let mut temp = t_start;
        let mut inv_temp = 1.0 / temp;

        for step in 0..steps {
            if (step & 255) == 255 {
                temp *= cool_factor;
                inv_temp = 1.0 / temp;
            }

            let move_roll = rng.next_usize(100);
            if move_roll < 55 {
                // Swap 2 letters in alpha
                let i = rng.next_usize(26);
                let mut j = rng.next_usize(25);
                if j >= i {
                    j += 1;
                }
                let ai = alpha[i];
                let aj = alpha[j];
                alpha[i] = aj;
                alpha[j] = ai;
                inv_alpha[ai as usize] = j as u8;
                inv_alpha[aj as usize] = i as u8;

                let (c_cribs, c_tri) = eval_frontier_a(
                    ct, cribs, &alpha, &inv_alpha, &dec_map, p, dir_trans_sub, lm, &mut pt, &mut key,
                );
                evals += 1;
                let c_obj = (c_cribs as f32) * W_CRIB + c_tri;
                let delta = c_obj - cur_obj;

                if delta >= 0.0 || rng.next_f32() < (delta * inv_temp).exp() {
                    cur_cribs = c_cribs;
                    cur_tri = c_tri;
                    cur_obj = c_obj;

                    if cur_obj > (best_overall.cribs as f32) * W_CRIB + best_overall.tri_score {
                        best_overall = BestA {
                            dir_trans_sub,
                            w,
                            p,
                            cribs: cur_cribs,
                            tri_score: cur_tri,
                            ioc: ioc_slice(&pt),
                            alpha,
                            perm,
                            key,
                            pt,
                        };
                    }
                    if cur_cribs >= 22
                        && (cur_cribs > best_hi_crib.cribs
                            || (cur_cribs == best_hi_crib.cribs && cur_tri > best_hi_crib.tri_score))
                    {
                        best_hi_crib = BestA {
                            dir_trans_sub,
                            w,
                            p,
                            cribs: cur_cribs,
                            tri_score: cur_tri,
                            ioc: ioc_slice(&pt),
                            alpha,
                            perm,
                            key,
                            pt,
                        };
                    }
                } else {
                    // Revert alpha
                    alpha[i] = ai;
                    alpha[j] = aj;
                    inv_alpha[ai as usize] = i as u8;
                    inv_alpha[aj as usize] = j as u8;
                }
            } else {
                // Mutate perm
                let mut cand_perm = perm;
                if move_roll < 90 {
                    // Swap 2 columns
                    let i = rng.next_usize(w);
                    let mut j = rng.next_usize(w - 1);
                    if j >= i {
                        j += 1;
                    }
                    cand_perm.swap(i, j);
                } else {
                    // Reverse a sub-slice of perm
                    let i = rng.next_usize(w);
                    let j = rng.next_usize(w);
                    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                    cand_perm[lo..=hi].reverse();
                }
                build_columnar_dec_map(w, &cand_perm[..w], &mut cand_dec_map);

                let (c_cribs, c_tri) = eval_frontier_a(
                    ct, cribs, &alpha, &inv_alpha, &cand_dec_map, p, dir_trans_sub, lm, &mut pt,
                    &mut key,
                );
                evals += 1;
                let c_obj = (c_cribs as f32) * W_CRIB + c_tri;
                let delta = c_obj - cur_obj;

                if delta >= 0.0 || rng.next_f32() < (delta * inv_temp).exp() {
                    perm = cand_perm;
                    dec_map = cand_dec_map;
                    cur_cribs = c_cribs;
                    cur_tri = c_tri;
                    cur_obj = c_obj;

                    if cur_obj > (best_overall.cribs as f32) * W_CRIB + best_overall.tri_score {
                        best_overall = BestA {
                            dir_trans_sub,
                            w,
                            p,
                            cribs: cur_cribs,
                            tri_score: cur_tri,
                            ioc: ioc_slice(&pt),
                            alpha,
                            perm,
                            key,
                            pt,
                        };
                    }
                    if cur_cribs >= 22
                        && (cur_cribs > best_hi_crib.cribs
                            || (cur_cribs == best_hi_crib.cribs && cur_tri > best_hi_crib.tri_score))
                    {
                        best_hi_crib = BestA {
                            dir_trans_sub,
                            w,
                            p,
                            cribs: cur_cribs,
                            tri_score: cur_tri,
                            ioc: ioc_slice(&pt),
                            alpha,
                            perm,
                            key,
                            pt,
                        };
                    }
                }
            }
        }
    }

    (best_overall, best_hi_crib, evals)
}

// ============================================================================
// Frontier B: Interrupted Key (KRYPTOS / STD x Vig / Beau / Var, p=6..14)
// ============================================================================

#[derive(Clone, Copy)]
enum Mode {
    Vig = 0,
    Beau = 1,
    Var = 2,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Vig => "Vig",
            Mode::Beau => "Beau",
            Mode::Var => "Var",
        }
    }
}

fn encrypt_interrupted(
    pt: &[u8; N],
    alpha: &[u8; 26],
    mode: Mode,
    key: &[u8],
    reset: &[bool; N],
) -> [u8; N] {
    let mut inv = [0u8; 26];
    for i in 0..26 {
        inv[alpha[i] as usize] = i as u8;
    }
    let p = key.len();
    let mut ct = [0u8; N];
    let mut ki = 0usize;
    for i in 0..N {
        if i == 0 || reset[i] {
            ki = 0;
        } else {
            ki += 1;
            if ki == p {
                ki = 0;
            }
        }
        let pv = inv[pt[i] as usize];
        let kv = key[ki];
        let cv = match mode {
            Mode::Vig => (pv + kv) % 26,
            Mode::Beau => (kv + 26 - pv) % 26,
            Mode::Var => (pv + 26 - kv) % 26,
        };
        ct[i] = alpha[cv as usize];
    }
    ct
}

#[inline]
fn eval_interrupted(
    ct_idx: &[u8; N],
    crib_p_idx: &[(usize, u8); 24],
    alpha: &[u8; 26],
    mode: Mode,
    p: usize,
    reset: &[bool; N],
    lm: &LangModel,
    pt_out: &mut [u8; N],
    key_out: &mut [u8; 14],
) -> (usize, f32) {
    let mut ki_arr = [0u8; N];
    let mut ki = 0usize;
    for i in 0..N {
        if i == 0 || reset[i] {
            ki = 0;
        } else {
            ki += 1;
            if ki == p {
                ki = 0;
            }
        }
        ki_arr[i] = ki as u8;
    }

    let mut counts = [[0u8; 26]; 14];
    let mut slot_has = [false; 14];
    let mut slot_best_cnt = [0u8; 14];
    let mut slot_best_k = [0u8; 14];

    for &(pos, p_idx) in crib_p_idx {
        let slot = ki_arr[pos] as usize;
        let c_idx = ct_idx[pos];
        let req_k = match mode {
            Mode::Vig => (c_idx + 26 - p_idx) % 26,
            Mode::Beau => (c_idx + p_idx) % 26,
            Mode::Var => (p_idx + 26 - c_idx) % 26,
        };
        let c = counts[slot][req_k as usize] + 1;
        counts[slot][req_k as usize] = c;
        slot_has[slot] = true;
        if c > slot_best_cnt[slot] {
            slot_best_cnt[slot] = c;
            slot_best_k[slot] = req_k;
        }
    }

    let mut crib_matches = 0usize;
    for s in 0..p {
        if slot_has[s] {
            crib_matches += slot_best_cnt[s] as usize;
            key_out[s] = slot_best_k[s];
        } else {
            // Unigram-optimal key for unconstrained slot
            let mut best_k = 0u8;
            let mut best_u = f32::NEG_INFINITY;
            for k in 0..26u8 {
                let mut u = 0.0f32;
                for i in 0..N {
                    if ki_arr[i] as usize == s {
                        let c_idx = ct_idx[i];
                        let p_idx = match mode {
                            Mode::Vig => (c_idx + 26 - k) % 26,
                            Mode::Beau => (k + 26 - c_idx) % 26,
                            Mode::Var => (c_idx + k) % 26,
                        };
                        u += lm.uni_logp[alpha[p_idx as usize] as usize];
                    }
                }
                if u > best_u {
                    best_u = u;
                    best_k = k;
                }
            }
            key_out[s] = best_k;
        }
    }

    for i in 0..N {
        let c_idx = ct_idx[i];
        let k = key_out[ki_arr[i] as usize];
        let p_idx = match mode {
            Mode::Vig => (c_idx + 26 - k) % 26,
            Mode::Beau => (k + 26 - c_idx) % 26,
            Mode::Var => (c_idx + k) % 26,
        };
        pt_out[i] = alpha[p_idx as usize];
    }

    let tri = lm.score_slice(pt_out);
    (crib_matches, tri)
}

#[derive(Clone)]
struct BestB {
    alpha_name: &'static str,
    mode: Mode,
    p: usize,
    cribs: usize,
    tri_score: f32,
    ioc: f64,
    num_resets: usize,
    resets: Vec<usize>,
    key: [u8; 14],
    pt: [u8; N],
}

impl Default for BestB {
    fn default() -> Self {
        BestB {
            alpha_name: "STD",
            mode: Mode::Vig,
            p: 6,
            cribs: 0,
            tri_score: f32::NEG_INFINITY,
            ioc: 0.0,
            num_resets: 0,
            resets: Vec::new(),
            key: [0; 14],
            pt: [0; N],
        }
    }
}

fn run_frontier_b_task(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    alpha_name: &'static str,
    alpha: &[u8; 26],
    mode: Mode,
    p: usize,
    restarts: usize,
    steps: usize,
    lm: &LangModel,
    rng: &mut Rng,
) -> (BestB, BestB, u64) {
    let mut inv = [0u8; 26];
    for i in 0..26 {
        inv[alpha[i] as usize] = i as u8;
    }
    let mut ct_idx = [0u8; N];
    for i in 0..N {
        ct_idx[i] = inv[ct[i] as usize];
    }
    let mut crib_p_idx = [(0usize, 0u8); 24];
    for i in 0..24 {
        crib_p_idx[i] = (cribs[i].0, inv[cribs[i].1 as usize]);
    }

    const W_CRIB: f32 = 28.0;
    const RESET_PENALTY: f32 = 2.0;
    const MAX_RESETS: usize = 16;

    let t_start: f32 = 15.0;
    let t_end: f32 = 0.30;
    let cool_factor: f32 = (t_end / t_start).powf(256.0 / (steps as f32));

    let mut best_overall = BestB::default();
    let mut best_hi_crib = BestB::default();
    let mut evals = 0u64;

    let mut pt = [0u8; N];
    let mut key = [0u8; 14];

    for _ in 0..restarts {
        let mut reset = [false; N];
        reset[0] = true;
        let init_r = 2 + rng.next_usize(8);
        let mut num_resets = 0usize;
        for _ in 0..init_r {
            let pos = 1 + rng.next_usize(N - 1);
            if !reset[pos] {
                reset[pos] = true;
                num_resets += 1;
            }
        }

        let (mut cur_cribs, mut cur_tri) =
            eval_interrupted(&ct_idx, &crib_p_idx, alpha, mode, p, &reset, lm, &mut pt, &mut key);
        let mut cur_obj =
            (cur_cribs as f32) * W_CRIB + cur_tri - (num_resets as f32) * RESET_PENALTY;
        evals += 1;

        let mut temp = t_start;
        let mut inv_temp = 1.0 / temp;

        for step in 0..steps {
            if (step & 255) == 255 {
                temp *= cool_factor;
                inv_temp = 1.0 / temp;
            }

            let mut cand_reset = reset;
            let mut cand_num = num_resets;

            let roll = rng.next_usize(100);
            if roll < 40 && cand_num > 0 {
                // Slide a random existing reset by +/- 1..=3
                let mut target = rng.next_usize(cand_num);
                let mut old_pos = 1;
                for pos in 1..N {
                    if cand_reset[pos] {
                        if target == 0 {
                            old_pos = pos;
                            break;
                        }
                        target -= 1;
                    }
                }
                let shift_opts: [isize; 6] = [-3, -2, -1, 1, 2, 3];
                let d = shift_opts[rng.next_usize(6)];
                let new_pos = (old_pos as isize + d).clamp(1, (N - 1) as isize) as usize;
                if !cand_reset[new_pos] {
                    cand_reset[old_pos] = false;
                    cand_reset[new_pos] = true;
                } else {
                    continue;
                }
            } else if roll < 75 {
                // Toggle a random position in 1..N
                let pos = 1 + rng.next_usize(N - 1);
                if cand_reset[pos] {
                    cand_reset[pos] = false;
                    cand_num -= 1;
                } else if cand_num < MAX_RESETS {
                    cand_reset[pos] = true;
                    cand_num += 1;
                } else {
                    // Replace a random existing reset
                    let mut target = rng.next_usize(cand_num);
                    for p0 in 1..N {
                        if cand_reset[p0] {
                            if target == 0 {
                                cand_reset[p0] = false;
                                break;
                            }
                            target -= 1;
                        }
                    }
                    cand_reset[pos] = true;
                }
            } else if cand_num > 0 {
                // Move an existing reset to a random new position
                let mut target = rng.next_usize(cand_num);
                let mut old_pos = 1;
                for p0 in 1..N {
                    if cand_reset[p0] {
                        if target == 0 {
                            old_pos = p0;
                            break;
                        }
                        target -= 1;
                    }
                }
                let new_pos = 1 + rng.next_usize(N - 1);
                if !cand_reset[new_pos] {
                    cand_reset[old_pos] = false;
                    cand_reset[new_pos] = true;
                } else {
                    continue;
                }
            } else {
                let pos = 1 + rng.next_usize(N - 1);
                cand_reset[pos] = true;
                cand_num = 1;
            }

            let (c_cribs, c_tri) = eval_interrupted(
                &ct_idx,
                &crib_p_idx,
                alpha,
                mode,
                p,
                &cand_reset,
                lm,
                &mut pt,
                &mut key,
            );
            evals += 1;
            let c_obj = (c_cribs as f32) * W_CRIB + c_tri - (cand_num as f32) * RESET_PENALTY;
            let delta = c_obj - cur_obj;

            if delta >= 0.0 || rng.next_f32() < (delta * inv_temp).exp() {
                reset = cand_reset;
                num_resets = cand_num;
                cur_cribs = c_cribs;
                cur_tri = c_tri;
                cur_obj = c_obj;

                let best_overall_obj = (best_overall.cribs as f32) * W_CRIB
                    + best_overall.tri_score
                    - (best_overall.num_resets as f32) * RESET_PENALTY;
                if cur_obj > best_overall_obj {
                    let resets_vec: Vec<usize> = (1..N).filter(|&i| reset[i]).collect();
                    best_overall = BestB {
                        alpha_name,
                        mode,
                        p,
                        cribs: cur_cribs,
                        tri_score: cur_tri,
                        ioc: ioc_slice(&pt),
                        num_resets,
                        resets: resets_vec,
                        key,
                        pt,
                    };
                }
                if cur_cribs >= 22
                    && (cur_cribs > best_hi_crib.cribs
                        || (cur_cribs == best_hi_crib.cribs && cur_tri > best_hi_crib.tri_score))
                {
                    let resets_vec: Vec<usize> = (1..N).filter(|&i| reset[i]).collect();
                    best_hi_crib = BestB {
                        alpha_name,
                        mode,
                        p,
                        cribs: cur_cribs,
                        tri_score: cur_tri,
                        ioc: ioc_slice(&pt),
                        num_resets,
                        resets: resets_vec,
                        key,
                        pt,
                    };
                }
            }
        }
    }

    (best_overall, best_hi_crib, evals)
}

fn main() {
    let t_total = Instant::now();
    let lm = LangModel::new();

    // Parse K4 ciphertext and verify cribs alignment
    let ct_vec = str_to_nums(K4_CT_STR);
    assert_eq!(ct_vec.len(), N);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&ct_vec);
    assert_eq!(&K4_CT_STR[21..34], "FLRVQQPRNGKSS");
    assert_eq!(&K4_CT_STR[63..74], "NYPVTTMZFPK");

    let mut std_alpha = [0u8; 26];
    let mut kry_alpha = [0u8; 26];
    for (i, b) in STD_ALPHA_STR.bytes().enumerate() {
        std_alpha[i] = b - b'A';
    }
    for (i, b) in KRYPTOS_ALPHA_STR.bytes().enumerate() {
        kry_alpha[i] = b - b'A';
    }

    println!("=========================================================================");
    println!("H41: Rust 16-Thread Trigram-Scored SA (Quagmire III x ColTrans & IntKey)");
    println!("=========================================================================");

    // ------------------------------------------------------------------------
    // 1. English Benchmark Calibration
    // ------------------------------------------------------------------------
    let k3_nums = str_to_nums(K3_BENCH_97);
    let k2_nums = str_to_nums(K2_BENCH_97);
    let k1_nums = str_to_nums(K1_BENCH_63);
    let k3_tri = lm.score_slice(&k3_nums);
    let k2_tri = lm.score_slice(&k2_nums);
    let k1_tri_scaled = lm.score_slice(&k1_nums) * (95.0 / 61.0);
    let k4_tri = lm.score_slice(&k4_ct);

    let mut bench_rng = Rng::from_seed(42);
    let mut rand_scores = Vec::with_capacity(2000);
    let mut uni_scores = Vec::with_capacity(2000);
    // Cumulative unigram distribution for English-unigram random sampling
    let uni_total: f64 = ENG_UNI.iter().sum();
    let mut uni_cdf = [0.0f64; 26];
    let mut acc = 0.0;
    for i in 0..26 {
        acc += ENG_UNI[i] / uni_total;
        uni_cdf[i] = acc;
    }
    let mut buf = [0u8; N];
    for _ in 0..2000 {
        for x in &mut buf {
            *x = bench_rng.next_usize(26) as u8;
        }
        rand_scores.push(lm.score_slice(&buf));
        for x in &mut buf {
            let u = bench_rng.next_f32() as f64;
            let mut ch = 25u8;
            for i in 0..26 {
                if u <= uni_cdf[i] {
                    ch = i as u8;
                    break;
                }
            }
            *x = ch;
        }
        uni_scores.push(lm.score_slice(&buf));
    }
    let rand_mean: f32 = rand_scores.iter().sum::<f32>() / (rand_scores.len() as f32);
    let rand_std: f32 = (rand_scores
        .iter()
        .map(|x| (x - rand_mean).powi(2))
        .sum::<f32>()
        / (rand_scores.len() as f32))
        .sqrt();
    let uni_mean: f32 = uni_scores.iter().sum::<f32>() / (uni_scores.len() as f32);
    let uni_std: f32 = (uni_scores
        .iter()
        .map(|x| (x - uni_mean).powi(2))
        .sum::<f32>()
        / (uni_scores.len() as f32))
        .sqrt();

    println!("\n[1] English Trigram Benchmark Calibration (97-char total log-likelihood, 95 trigrams):");
    println!(
        "  K3 prefix (97ch, Real English) : tri = {:8.2} ({:.3}/tri), IoC = {:.4}",
        k3_tri,
        k3_tri / 95.0,
        ioc_slice(&k3_nums)
    );
    println!(
        "  K2 prefix (97ch, Real English) : tri = {:8.2} ({:.3}/tri), IoC = {:.4}",
        k2_tri,
        k2_tri / 95.0,
        ioc_slice(&k2_nums)
    );
    println!(
        "  K1 scaled (63->97ch, English)  : tri = {:8.2} ({:.3}/tri), IoC = {:.4}",
        k1_tri_scaled,
        k1_tri_scaled / 95.0,
        ioc_slice(&k1_nums)
    );
    println!(
        "  English-Unigram Shuffled (97ch): tri = {:8.2} +/- {:.2}",
        uni_mean, uni_std
    );
    println!(
        "  Uniform Random (97ch)          : tri = {:8.2} +/- {:.2}",
        rand_mean, rand_std
    );
    println!(
        "  K4 Ciphertext (97ch)           : tri = {:8.2}, IoC = {:.4}",
        k4_tri,
        ioc_slice(&k4_ct)
    );

    // ------------------------------------------------------------------------
    // 2. Synthetic Roundtrip Verification (A & B)
    // ------------------------------------------------------------------------
    println!("\n[2] Synthetic Roundtrip & Recovery Verification:");
    let mut k3_arr = [0u8; N];
    k3_arr.copy_from_slice(&k3_nums);
    let mut syn_cribs = [(0usize, 0u8); 24];
    for (idx, &(pos, _)) in CRIBS.iter().enumerate() {
        syn_cribs[idx] = (pos, k3_arr[pos]);
    }

    // 2A: Algebraic roundtrip for Sub->Trans and Trans->Sub
    let mut syn_alpha = std_alpha;
    bench_rng.shuffle(&mut syn_alpha);
    let mut syn_inv = [0u8; 26];
    for i in 0..26 {
        syn_inv[syn_alpha[i] as usize] = i as u8;
    }
    let syn_key_a = [3u8, 17, 5, 22, 11, 0, 19]; // p=7
    let mut syn_perm = [0u8; 14];
    for i in 0..9 {
        syn_perm[i] = i as u8;
    }
    bench_rng.shuffle(&mut syn_perm[..9]);
    let mut syn_dec_map = [0u8; N];
    build_columnar_dec_map(9, &syn_perm[..9], &mut syn_dec_map);

    for &dir in &[false, true] {
        let syn_ct = encrypt_frontier_a(&k3_arr, &syn_alpha, &syn_key_a, 9, &syn_perm[..9], dir);
        let mut pt_rec = [0u8; N];
        let mut key_rec = [0u8; 12];
        let (cm, tri) = eval_frontier_a(
            &syn_ct,
            &syn_cribs,
            &syn_alpha,
            &syn_inv,
            &syn_dec_map,
            7,
            dir,
            &lm,
            &mut pt_rec,
            &mut key_rec,
        );
        assert_eq!(cm, 24, "Frontier A synthetic crib mismatch");
        assert_eq!(pt_rec, k3_arr, "Frontier A synthetic exact roundtrip failed");
        println!(
            "  Frontier A ({}) roundtrip OK: cribs = {}/24, tri = {:.2} (exact match)",
            if dir { "Trans->Sub" } else { "Sub->Trans" },
            cm,
            tri
        );
    }

    // 2B: Synthetic roundtrip + SA recovery for Interrupted Key
    let mut syn_reset = [false; N];
    syn_reset[0] = true;
    for &rp in &[14usize, 32, 51, 70, 84] {
        syn_reset[rp] = true;
    }
    let syn_key_b = [4u8, 11, 19, 2, 23, 8, 15, 6]; // p=8
    let syn_ct_b = encrypt_interrupted(&k3_arr, &kry_alpha, Mode::Vig, &syn_key_b, &syn_reset);
    let (syn_best_b, _, _) = run_frontier_b_task(
        &syn_ct_b,
        &syn_cribs,
        "KRYPTOS",
        &kry_alpha,
        Mode::Vig,
        8,
        4,
        40_000,
        &lm,
        &mut bench_rng,
    );
    let syn_exact_chars = syn_best_b
        .pt
        .iter()
        .zip(k3_arr.iter())
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "  Frontier B (KRYPTOS Vig p=8, 5 resets) SA recovery: cribs = {}/24, tri = {:.2}, exact_chars = {}/97",
        syn_best_b.cribs, syn_best_b.tri_score, syn_exact_chars
    );

    // ------------------------------------------------------------------------
    // 3. Frontier A Search (16 Threads)
    // ------------------------------------------------------------------------
    println!("\n[3] Running Frontier A (Unknown S_26 Quagmire III p=4..12 x ColTrans w=7..14, both dirs)...");
    let t_a = Instant::now();
    let mut tasks_a: Vec<(bool, usize, usize)> = Vec::new();
    for &dir in &[false, true] {
        for w in 7..=14 {
            for p in 4..=12 {
                tasks_a.push((dir, w, p));
            }
        }
    }
    let a_restarts = 6usize;
    let a_steps = 150_000usize;

    let mut results_a: Vec<(BestA, BestA, u64)> = Vec::new();
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(NUM_THREADS);
        for tid in 0..NUM_THREADS {
            let my_tasks: Vec<(bool, usize, usize)> = tasks_a
                .iter()
                .enumerate()
                .filter(|(i, _)| i % NUM_THREADS == tid)
                .map(|(_, &t)| t)
                .collect();
            let lm_ref = &lm;
            let ct_ref = &k4_ct;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(0xA41_0000 + (tid as u64) * 7919);
                let mut local_best = BestA::default();
                let mut local_hi = BestA::default();
                let mut local_evals = 0u64;
                for (dir, w, p) in my_tasks {
                    let (b_all, b_hi, ev) = run_frontier_a_task(
                        ct_ref, &CRIBS, dir, w, p, a_restarts, a_steps, lm_ref, &mut rng,
                    );
                    local_evals += ev;
                    if (b_all.cribs as f32) * 28.0 + b_all.tri_score
                        > (local_best.cribs as f32) * 28.0 + local_best.tri_score
                    {
                        local_best = b_all;
                    }
                    if b_hi.cribs > local_hi.cribs
                        || (b_hi.cribs == local_hi.cribs && b_hi.tri_score > local_hi.tri_score)
                    {
                        local_hi = b_hi;
                    }
                }
                (local_best, local_hi, local_evals)
            }));
        }
        for h in handles {
            results_a.push(h.join().unwrap());
        }
    });

    let mut global_best_a = BestA::default();
    let mut global_hi_a = BestA::default();
    let mut total_evals_a = 0u64;
    let mut hi_crib_list_a: Vec<BestA> = Vec::new();
    for (b_all, b_hi, ev) in results_a {
        total_evals_a += ev;
        if (b_all.cribs as f32) * 28.0 + b_all.tri_score
            > (global_best_a.cribs as f32) * 28.0 + global_best_a.tri_score
        {
            global_best_a = b_all;
        }
        if b_hi.cribs >= 22 {
            hi_crib_list_a.push(b_hi.clone());
            if b_hi.cribs > global_hi_a.cribs
                || (b_hi.cribs == global_hi_a.cribs && b_hi.tri_score > global_hi_a.tri_score)
            {
                global_hi_a = b_hi;
            }
        }
    }
    let dt_a = t_a.elapsed().as_secs_f64();
    println!(
        "  Frontier A done in {:.2}s | evals = {} ({:.2}M/s)",
        dt_a,
        total_evals_a,
        (total_evals_a as f64) / dt_a / 1e6
    );
    println!(
        "  Best A overall: dir={} w={} p={} | cribs={}/24 | tri={:.2} ({:.3}/tri) | IoC={:.4}",
        if global_best_a.dir_trans_sub { "Trans->Sub" } else { "Sub->Trans" },
        global_best_a.w,
        global_best_a.p,
        global_best_a.cribs,
        global_best_a.tri_score,
        global_best_a.tri_score / 95.0,
        global_best_a.ioc
    );
    println!("    alpha = {}", nums_to_str(&global_best_a.alpha));
    println!("    perm  = {:?}", &global_best_a.perm[..global_best_a.w]);
    println!("    key   = {:?}", &global_best_a.key[..global_best_a.p]);
    println!("    pt    = {}", nums_to_str(&global_best_a.pt));
    if global_hi_a.cribs >= 22 {
        hi_crib_list_a.sort_by(|x, y| {
            y.tri_score
                .partial_cmp(&x.tri_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        println!(
            "  Best A with cribs>=22 (top trigram among {} thread-bests):",
            hi_crib_list_a.len()
        );
        for (idx, cand) in hi_crib_list_a.iter().take(3).enumerate() {
            println!(
                "    #{}: dir={} w={} p={} | cribs={}/24 | tri={:.2} | IoC={:.4} | pt={}",
                idx + 1,
                if cand.dir_trans_sub { "Trans->Sub" } else { "Sub->Trans" },
                cand.w,
                cand.p,
                cand.cribs,
                cand.tri_score,
                cand.ioc,
                nums_to_str(&cand.pt)
            );
        }
    }

    // ------------------------------------------------------------------------
    // 4. Frontier B Search (16 Threads)
    // ------------------------------------------------------------------------
    println!("\n[4] Running Frontier B (Interrupted Key: STD/KRYPTOS x Vig/Beau/Var, p=6..14)...");
    let t_b = Instant::now();
    let mut tasks_b: Vec<(&'static str, [u8; 26], Mode, usize)> = Vec::new();
    for &(aname, alpha) in &[("STD", std_alpha), ("KRYPTOS", kry_alpha)] {
        for &mode in &[Mode::Vig, Mode::Beau, Mode::Var] {
            for p in 6..=14 {
                tasks_b.push((aname, alpha, mode, p));
            }
        }
    }
    let b_restarts = 10usize;
    let b_steps = 160_000usize;

    let mut results_b: Vec<(BestB, BestB, u64)> = Vec::new();
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(NUM_THREADS);
        for tid in 0..NUM_THREADS {
            let my_tasks: Vec<(&'static str, [u8; 26], Mode, usize)> = tasks_b
                .iter()
                .enumerate()
                .filter(|(i, _)| i % NUM_THREADS == tid)
                .map(|(_, &t)| t)
                .collect();
            let lm_ref = &lm;
            let ct_ref = &k4_ct;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(0xB41_0000 + (tid as u64) * 104729);
                let mut local_best = BestB::default();
                let mut local_hi = BestB::default();
                let mut local_evals = 0u64;
                for (aname, alpha, mode, p) in my_tasks {
                    let (b_all, b_hi, ev) = run_frontier_b_task(
                        ct_ref, &CRIBS, aname, &alpha, mode, p, b_restarts, b_steps, lm_ref,
                        &mut rng,
                    );
                    local_evals += ev;
                    let obj_all =
                        (b_all.cribs as f32) * 28.0 + b_all.tri_score - (b_all.num_resets as f32) * 2.0;
                    let obj_loc = (local_best.cribs as f32) * 28.0 + local_best.tri_score
                        - (local_best.num_resets as f32) * 2.0;
                    if obj_all > obj_loc {
                        local_best = b_all;
                    }
                    if b_hi.cribs > local_hi.cribs
                        || (b_hi.cribs == local_hi.cribs && b_hi.tri_score > local_hi.tri_score)
                    {
                        local_hi = b_hi;
                    }
                }
                (local_best, local_hi, local_evals)
            }));
        }
        for h in handles {
            results_b.push(h.join().unwrap());
        }
    });

    let mut global_best_b = BestB::default();
    let mut global_hi_b = BestB::default();
    let mut total_evals_b = 0u64;
    let mut hi_crib_list_b: Vec<BestB> = Vec::new();
    for (b_all, b_hi, ev) in results_b {
        total_evals_b += ev;
        let obj_all =
            (b_all.cribs as f32) * 28.0 + b_all.tri_score - (b_all.num_resets as f32) * 2.0;
        let obj_loc = (global_best_b.cribs as f32) * 28.0 + global_best_b.tri_score
            - (global_best_b.num_resets as f32) * 2.0;
        if obj_all > obj_loc {
            global_best_b = b_all;
        }
        if b_hi.cribs >= 22 {
            hi_crib_list_b.push(b_hi.clone());
            if b_hi.cribs > global_hi_b.cribs
                || (b_hi.cribs == global_hi_b.cribs && b_hi.tri_score > global_hi_b.tri_score)
            {
                global_hi_b = b_hi;
            }
        }
    }
    let dt_b = t_b.elapsed().as_secs_f64();
    println!(
        "  Frontier B done in {:.2}s | evals = {} ({:.2}M/s)",
        dt_b,
        total_evals_b,
        (total_evals_b as f64) / dt_b / 1e6
    );
    println!(
        "  Best B overall: {} {} p={} resets={} | cribs={}/24 | tri={:.2} ({:.3}/tri) | IoC={:.4}",
        global_best_b.alpha_name,
        global_best_b.mode.name(),
        global_best_b.p,
        global_best_b.num_resets,
        global_best_b.cribs,
        global_best_b.tri_score,
        global_best_b.tri_score / 95.0,
        global_best_b.ioc
    );
    println!("    resets = {:?}", global_best_b.resets);
    println!("    key    = {:?}", &global_best_b.key[..global_best_b.p]);
    println!("    pt     = {}", nums_to_str(&global_best_b.pt));
    if global_hi_b.cribs >= 22 {
        hi_crib_list_b.sort_by(|x, y| {
            y.tri_score
                .partial_cmp(&x.tri_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        println!(
            "  Best B with cribs>=22 (top trigram among {} thread-bests):",
            hi_crib_list_b.len()
        );
        for (idx, cand) in hi_crib_list_b.iter().take(3).enumerate() {
            println!(
                "    #{}: {} {} p={} resets={} | cribs={}/24 | tri={:.2} | IoC={:.4} | pt={}",
                idx + 1,
                cand.alpha_name,
                cand.mode.name(),
                cand.p,
                cand.num_resets,
                cand.cribs,
                cand.tri_score,
                cand.ioc,
                nums_to_str(&cand.pt)
            );
        }
    }

    // ------------------------------------------------------------------------
    // 5. Summary
    // ------------------------------------------------------------------------
    let total_evals = total_evals_a + total_evals_b;
    let total_dt = t_total.elapsed().as_secs_f64();
    let eng_bench_avg = (k3_tri + k2_tri) * 0.5;
    let top_tri_a = hi_crib_list_a
        .first()
        .map(|c| c.tri_score)
        .unwrap_or(f32::NEG_INFINITY);
    let top_tri_b = hi_crib_list_b
        .first()
        .map(|c| c.tri_score)
        .unwrap_or(f32::NEG_INFINITY);
    let best_hi_tri = top_tri_a.max(top_tri_b);
    let best_cribs = global_best_a.cribs.max(global_best_b.cribs);

    println!("\n=========================================================================");
    println!("SUMMARY H41:");
    println!(
        "  Total states evaluated : {} (A: {}, B: {})",
        total_evals, total_evals_a, total_evals_b
    );
    println!("  Total wall runtime     : {:.2}s (A: {:.2}s, B: {:.2}s)", total_dt, dt_a, dt_b);
    println!("  Best cribs achieved    : {}/24", best_cribs);
    println!(
        "  Best trigram (cribs>=22): {:.2} vs Real English avg (K2/K3) = {:.2} (gap = {:+.2})",
        best_hi_tri,
        eng_bench_avg,
        best_hi_tri - eng_bench_avg
    );
    println!(
        "  Real English threshold : K3={:.2}, K2={:.2} | Random={:.2} | UniShuf={:.2}",
        k3_tri, k2_tri, rand_mean, uni_mean
    );
    println!("=========================================================================");
}
