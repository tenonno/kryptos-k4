use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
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

const MOD26: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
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
    tri_logp: Vec<f32>,
}

impl LangModel {
    fn new() -> Self {
        let uni_sum: f64 = ENG_UNI.iter().sum();
        let mut p_uni = [0.0f64; 26];
        for i in 0..26 {
            p_uni[i] = ENG_UNI[i] / uni_sum;
        }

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

        let mut p_cond = [[0.0f64; 26]; 26];
        for a in 0..26 {
            let row_sum: f64 = p_bi[a].iter().sum();
            for b in 0..26 {
                p_cond[a][b] = p_bi[a][b] / row_sum;
            }
        }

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

        LangModel { tri_logp }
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

fn inv_perm(p: &[u8; 26]) -> [u8; 26] {
    let mut inv = [0u8; 26];
    for i in 0..26 {
        inv[p[i] as usize] = i as u8;
    }
    inv
}

fn kry_maps() -> ([u8; 26], [u8; 26]) {
    let mut fwd = [0u8; 26];
    for (i, b) in KRYPTOS_ALPHA_STR.bytes().enumerate() {
        fwd[i] = b - b'A';
    }
    let inv = inv_perm(&fwd);
    (fwd, inv)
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

    fn random_perm(&mut self) -> [u8; 26] {
        let mut p = [0u8; 26];
        for i in 0..26 {
            p[i] = i as u8;
        }
        for i in (1..26).rev() {
            let j = self.next_usize(i + 1);
            p.swap(i, j);
        }
        p
    }
}

#[derive(Clone)]
struct Schedule {
    part: &'static str,
    name: String,
    use_kry: bool,
    p1: [u8; N],
    p2: [u8; N],
    // Precomputed for fast decryption
    c_in: [u8; N],
    delta: [u8; N],
    neg_p1: [u8; N],
    kry_fwd: [u8; 26],
}

impl Schedule {
    fn new(
        part: &'static str,
        name: String,
        use_kry: bool,
        p1: [u8; N],
        p2: [u8; N],
        ct_std: &[u8; N],
    ) -> Self {
        let (kry_fwd, kry_inv) = kry_maps();
        let mut c_in = [0u8; N];
        let mut delta = [0u8; N];
        let mut neg_p1 = [0u8; N];
        for i in 0..N {
            let c_work = if use_kry {
                kry_inv[ct_std[i] as usize]
            } else {
                ct_std[i]
            };
            c_in[i] = MOD26[(c_work + p2[i]) as usize];
            delta[i] = MOD26[(p1[i] + 26 - p2[i]) as usize];
            neg_p1[i] = MOD26[(26 - p1[i]) as usize];
        }
        Schedule {
            part,
            name,
            use_kry,
            p1,
            p2,
            c_in,
            delta,
            neg_p1,
            kry_fwd,
        }
    }

    fn encrypt(&self, pt_std: &[u8; N], r1: &[u8; 26], r2: &[u8; 26]) -> [u8; N] {
        let (kry_fwd, kry_inv) = kry_maps();
        let mut ct_std = [0u8; N];
        for i in 0..N {
            let p_work = if self.use_kry {
                kry_inv[pt_std[i] as usize]
            } else {
                pt_std[i]
            };
            let u = MOD26[(r1[MOD26[(p_work + self.p1[i]) as usize] as usize] + 26 - self.p1[i]) as usize];
            let c_work =
                MOD26[(r2[MOD26[(u + self.p2[i]) as usize] as usize] + 26 - self.p2[i]) as usize];
            ct_std[i] = if self.use_kry {
                kry_fwd[c_work as usize]
            } else {
                c_work
            };
        }
        ct_std
    }

    #[inline(always)]
    fn decrypt_into(&self, d1: &[u8; 26], d2: &[u8; 26], out: &mut [u8; N]) {
        if !self.use_kry {
            for i in 0..N {
                unsafe {
                    let c = *self.c_in.get_unchecked(i) as usize;
                    let d2_out = *d2.get_unchecked(c);
                    let u_in = *MOD26.get_unchecked((d2_out + *self.delta.get_unchecked(i)) as usize) as usize;
                    let d1_out = *d1.get_unchecked(u_in);
                    *out.get_unchecked_mut(i) =
                        *MOD26.get_unchecked((d1_out + *self.neg_p1.get_unchecked(i)) as usize);
                }
            }
        } else {
            for i in 0..N {
                unsafe {
                    let c = *self.c_in.get_unchecked(i) as usize;
                    let d2_out = *d2.get_unchecked(c);
                    let u_in = *MOD26.get_unchecked((d2_out + *self.delta.get_unchecked(i)) as usize) as usize;
                    let d1_out = *d1.get_unchecked(u_in);
                    let p_work =
                        *MOD26.get_unchecked((d1_out + *self.neg_p1.get_unchecked(i)) as usize) as usize;
                    *out.get_unchecked_mut(i) = *self.kry_fwd.get_unchecked(p_work);
                }
            }
        }
    }
}

#[inline(always)]
fn eval_candidate(
    pt: &[u8; N],
    cribs: &[(usize, u8); 24],
    lm: &LangModel,
    crib_weight: f32,
) -> (f32, u8, f32, f32) {
    // 1. Crib count
    let mut cm: u8 = 0;
    for &(pos, ch) in cribs {
        if unsafe { *pt.get_unchecked(pos) } == ch {
            cm += 1;
        }
    }
    // 2. Trigram LL
    let tri = lm.score_slice(pt);
    // 3. IoC
    let mut counts = [0u32; 26];
    for &c in pt.iter() {
        unsafe {
            *counts.get_unchecked_mut(c as usize) += 1;
        }
    }
    let mut num = 0u32;
    for &cnt in &counts {
        num += cnt * cnt.saturating_sub(1);
    }
    let ioc = (num as f32) * (1.0 / (97.0 * 96.0));
    let score = tri + crib_weight * (cm as f32) + 400.0 * ioc;
    (score, cm, tri, ioc)
}

#[derive(Clone)]
struct SaResult {
    part: &'static str,
    sched_idx: usize,
    name: String,
    best_score: f32,
    best_cribs: u8,
    best_tri: f32,
    best_ioc: f32,
    best_d1: [u8; 26],
    best_d2: [u8; 26],
    best_pt: [u8; N],
}

fn run_sa_on_schedule(
    sched_idx: usize,
    sched: &Schedule,
    cribs: &[(usize, u8); 24],
    lm: &LangModel,
    restarts: usize,
    steps_per_restart: usize,
    t_start: f32,
    t_end: f32,
    crib_weight: f32,
    seed: u64,
    init_pair: Option<([u8; 26], [u8; 26])>,
    eval_counter: &AtomicU64,
) -> SaResult {
    let mut rng = Rng::from_seed(seed);
    let mut best_score = f32::NEG_INFINITY;
    let mut best_cribs = 0u8;
    let mut best_tri = f32::NEG_INFINITY;
    let mut best_ioc = 0.0f32;
    let mut best_d1 = [0u8; 26];
    let mut best_d2 = [0u8; 26];
    let mut best_pt = [0u8; N];

    let mut pt_buf = [0u8; N];
    let mut local_evals: u64 = 0;

    // Exponential cooling factor per step
    let cool = (t_end / t_start).powf(1.0 / (steps_per_restart as f32));

    for r in 0..restarts {
        let (mut d1, mut d2) = if r == 0 {
            if let Some((i1, i2)) = init_pair {
                (i1, i2)
            } else {
                (rng.random_perm(), rng.random_perm())
            }
        } else {
            (rng.random_perm(), rng.random_perm())
        };

        sched.decrypt_into(&d1, &d2, &mut pt_buf);
        let (mut cur_score, mut cur_cm, mut cur_tri, mut cur_ioc) =
            eval_candidate(&pt_buf, cribs, lm, crib_weight);
        local_evals += 1;

        if cur_score > best_score {
            best_score = cur_score;
            best_cribs = cur_cm;
            best_tri = cur_tri;
            best_ioc = cur_ioc;
            best_d1 = d1;
            best_d2 = d2;
            best_pt = pt_buf;
        }

        let mut temp = t_start;
        for _step in 0..steps_per_restart {
            let move_roll = rng.next_usize(20);
            let mut a1 = 0usize;
            let mut b1 = 0usize;
            let mut a2 = 0usize;
            let mut b2 = 0usize;

            if move_roll < 9 {
                // Swap 2 entries in D1
                a1 = rng.next_usize(26);
                b1 = rng.next_usize(25);
                if b1 >= a1 {
                    b1 += 1;
                }
                d1.swap(a1, b1);
            } else if move_roll < 18 {
                // Swap 2 entries in D2
                a2 = rng.next_usize(26);
                b2 = rng.next_usize(25);
                if b2 >= a2 {
                    b2 += 1;
                }
                d2.swap(a2, b2);
            } else {
                // Simultaneous swap in D1 and D2
                a1 = rng.next_usize(26);
                b1 = rng.next_usize(25);
                if b1 >= a1 {
                    b1 += 1;
                }
                a2 = rng.next_usize(26);
                b2 = rng.next_usize(25);
                if b2 >= a2 {
                    b2 += 1;
                }
                d1.swap(a1, b1);
                d2.swap(a2, b2);
            }

            sched.decrypt_into(&d1, &d2, &mut pt_buf);
            let (new_score, new_cm, new_tri, new_ioc) =
                eval_candidate(&pt_buf, cribs, lm, crib_weight);
            local_evals += 1;

            let delta = new_score - cur_score;
            let accept = if delta >= 0.0 {
                true
            } else {
                let p = (delta / temp).exp();
                rng.next_f32() < p
            };

            if accept {
                cur_score = new_score;
                cur_cm = new_cm;
                cur_tri = new_tri;
                cur_ioc = new_ioc;
                if cur_score > best_score {
                    best_score = cur_score;
                    best_cribs = cur_cm;
                    best_tri = cur_tri;
                    best_ioc = cur_ioc;
                    best_d1 = d1;
                    best_d2 = d2;
                    best_pt = pt_buf;
                }
            } else {
                // Revert move
                if move_roll < 9 {
                    d1.swap(a1, b1);
                } else if move_roll < 18 {
                    d2.swap(a2, b2);
                } else {
                    d1.swap(a1, b1);
                    d2.swap(a2, b2);
                }
            }
            temp *= cool;
        }
    }

    eval_counter.fetch_add(local_evals, Ordering::Relaxed);

    SaResult {
        part: sched.part,
        sched_idx,
        name: sched.name.clone(),
        best_score,
        best_cribs,
        best_tri,
        best_ioc,
        best_d1,
        best_d2,
        best_pt,
    }
}

fn build_schedules(ct_std: &[u8; N]) -> Vec<Schedule> {
    let mut scheds = Vec::new();

    // =========================================================================
    // PART A: Standard Odometer 2-Rotor
    // R1 steps every char (p1[i] = i % 26), R2 steps every N_step chars
    // N_step in {13, 19, 23, 25, 26}, all phases ph in 0..N_step-1 (STD stator)
    // Plus N_step = 26, all 26 phases on KRYPTOS stator
    // =========================================================================
    for &n_step in &[13usize, 19, 23, 25, 26] {
        for ph in 0..n_step {
            let mut p1 = [0u8; N];
            let mut p2 = [0u8; N];
            for i in 0..N {
                p1[i] = (i % 26) as u8;
                p2[i] = (((i + ph) / n_step) % 26) as u8;
            }
            scheds.push(Schedule::new(
                "A_Odo",
                format!("Odo(STD) N={} ph={}", n_step, ph),
                false,
                p1,
                p2,
                ct_std,
            ));
        }
    }
    // KRYPTOS stator for N=26 (all 26 notch phases)
    for ph in 0..26usize {
        let mut p1 = [0u8; N];
        let mut p2 = [0u8; N];
        for i in 0..N {
            p1[i] = (i % 26) as u8;
            p2[i] = (((i + ph) / 26) % 26) as u8;
        }
        scheds.push(Schedule::new(
            "A_Odo",
            format!("Odo(KRY) N=26 ph={}", ph),
            true,
            p1,
            p2,
            ct_std,
        ));
    }

    // =========================================================================
    // PART B: Coprime Stepping 2-Rotor
    // B1: R1 steps by s1, R2 steps by s2 every char (coprime s1 != s2, plus s1=1 even s2)
    // B2: R1 steps by 1 every char, R2 steps every k in {2, 3, 5, 7, 11} chars (all phases)
    // =========================================================================
    let coprime26: [usize; 12] = [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25];
    for &s1 in &coprime26 {
        for &s2 in &coprime26 {
            if s1 == s2 {
                continue;
            }
            let mut p1 = [0u8; N];
            let mut p2 = [0u8; N];
            for i in 0..N {
                p1[i] = ((i * s1) % 26) as u8;
                p2[i] = ((i * s2) % 26) as u8;
            }
            scheds.push(Schedule::new(
                "B_Coprime",
                format!("Coprime(STD) s1={} s2={}", s1, s2),
                false,
                p1,
                p2,
                ct_std,
            ));
        }
    }
    // Also s1=1 with even s2 in 2..=24
    for s2 in (2..=24usize).step_by(2) {
        let mut p1 = [0u8; N];
        let mut p2 = [0u8; N];
        for i in 0..N {
            p1[i] = (i % 26) as u8;
            p2[i] = ((i * s2) % 26) as u8;
        }
        scheds.push(Schedule::new(
            "B_Coprime",
            format!("Step(STD) s1=1 s2={}", s2),
            false,
            p1,
            p2,
            ct_std,
        ));
    }
    // B2: R2 steps every k in {2, 3, 5, 7, 11} chars, all phases
    for &k in &[2usize, 3, 5, 7, 11] {
        for ph in 0..k {
            let mut p1 = [0u8; N];
            let mut p2 = [0u8; N];
            for i in 0..N {
                p1[i] = (i % 26) as u8;
                p2[i] = (((i + ph) / k) % 26) as u8;
            }
            scheds.push(Schedule::new(
                "B_Coprime",
                format!("EveryK(STD) k={} ph={}", k, ph),
                false,
                p1,
                p2,
                ct_std,
            ));
        }
    }

    // =========================================================================
    // PART C: Irregular-Notch & State-Driven 2-Rotor
    // C1: CT-triggered R2 stepping (all 26 single letters + 6 multi-letter sets)
    // C2: Double-notch R1 stepping (Enigma VI-VIII style + asymmetric gaps)
    // =========================================================================
    // C1a: Single-letter CT trigger (post-step: if ct[i-1] == trig, R2 advances)
    for trig in 0..26u8 {
        let mut p1 = [0u8; N];
        let mut p2 = [0u8; N];
        let mut r2 = 0usize;
        for i in 0..N {
            p1[i] = (i % 26) as u8;
            p2[i] = (r2 % 26) as u8;
            if ct_std[i] == trig {
                r2 += 1;
            }
        }
        scheds.push(Schedule::new(
            "C_Irreg",
            format!("CTTrig(STD) ch={}", (trig + b'A') as char),
            false,
            p1,
            p2,
            ct_std,
        ));
    }
    // C1b: Multi-letter CT trigger sets
    let trig_sets: [(&str, &str); 6] = [
        ("VOWELS", "AEIOU"),
        ("ETAOIN", "ETAOIN"),
        ("KRYPTOS", "KRYPTOS"),
        ("BERLIN", "BERLIN"),
        ("CLOCK", "CLOCK"),
        ("FIRST13", "ABCDEFGHIJKLM"),
    ];
    for &(tname, chars) in &trig_sets {
        let mut mask = [false; 26];
        for b in chars.bytes() {
            mask[(b - b'A') as usize] = true;
        }
        let mut p1 = [0u8; N];
        let mut p2 = [0u8; N];
        let mut r2 = 0usize;
        for i in 0..N {
            p1[i] = (i % 26) as u8;
            p2[i] = (r2 % 26) as u8;
            if mask[ct_std[i] as usize] {
                r2 += 1;
            }
        }
        scheds.push(Schedule::new(
            "C_Irreg",
            format!("CTSet(STD) {}", tname),
            false,
            p1,
            p2,
            ct_std,
        ));
    }
    // C2: Double-notch R1 stepping: R2 steps whenever (i + ph) % 26 is in {0, gap}
    // Gaps: 7, 9, 11, 13 (8 phases each -> 32 schedules)
    for &gap in &[7usize, 9, 11, 13] {
        for ph_idx in 0..8usize {
            let ph = (ph_idx * 3) % 26;
            let mut p1 = [0u8; N];
            let mut p2 = [0u8; N];
            let mut r2 = 0usize;
            for i in 0..N {
                let pos = (i + ph) % 26;
                if i > 0 && (pos == 0 || pos == gap) {
                    r2 += 1;
                }
                p1[i] = (i % 26) as u8;
                p2[i] = (r2 % 26) as u8;
            }
            scheds.push(Schedule::new(
                "C_Irreg",
                format!("DblNotch(STD) gap={} ph={}", gap, ph),
                false,
                p1,
                p2,
                ct_std,
            ));
        }
    }

    scheds
}

fn run_verification(lm: &LangModel, eval_counter: &AtomicU64) -> (f32, f32) {
    println!("=== VERIFICATION & CALIBRATION ===");

    // 1. Trigram benchmark check
    let k3_nums = str_to_nums(K3_BENCH_97);
    let k2_nums = str_to_nums(K2_BENCH_97);
    let k1_nums = str_to_nums(K1_BENCH_63);
    let k3_tri = lm.score_slice(&k3_nums);
    let k2_tri = lm.score_slice(&k2_nums);
    let k1_tri = lm.score_slice(&k1_nums);
    let k3_ioc = ioc_slice(&k3_nums);
    let mean_eng_97 = 0.5 * (k3_tri + k2_tri);
    println!(
        "  [Bench] K3_97 tri={:.1} IoC={:.4} | K2_97 tri={:.1} | Mean_97={:.1} (expected -759.9) | K1_63 tri={:.1}",
        k3_tri, k3_ioc, k2_tri, mean_eng_97, k1_tri
    );
    assert!(
        (mean_eng_97 - (-759.9)).abs() < 0.2,
        "Mean English 97-char trigram score mismatch: {}",
        mean_eng_97
    );

    // 2. Synthetic roundtrip self-test (STD & KRYPTOS stators, odometer & coprime)
    let mut rng = Rng::from_seed(0x49_2026_1207);
    let mut pt_arr = [0u8; N];
    pt_arr.copy_from_slice(&k3_nums);
    let r1 = rng.random_perm();
    let r2 = rng.random_perm();
    let d1 = inv_perm(&r1);
    let d2 = inv_perm(&r2);

    for &(use_kry, label) in &[(false, "Odo-STD"), (true, "Odo-KRY")] {
        let mut p1 = [0u8; N];
        let mut p2 = [0u8; N];
        for i in 0..N {
            p1[i] = (i % 26) as u8;
            p2[i] = (((i + 7) / 26) % 26) as u8;
        }
        let dummy_ct = [0u8; N];
        let enc_sched = Schedule::new("Test", label.to_string(), use_kry, p1, p2, &dummy_ct);
        let ct = enc_sched.encrypt(&pt_arr, &r1, &r2);
        let dec_sched = Schedule::new("Test", label.to_string(), use_kry, p1, p2, &ct);
        let mut dec_pt = [0u8; N];
        dec_sched.decrypt_into(&d1, &d2, &mut dec_pt);
        assert_eq!(dec_pt, pt_arr, "Roundtrip failed for {}", label);
    }
    // Coprime roundtrip
    {
        let mut p1 = [0u8; N];
        let mut p2 = [0u8; N];
        for i in 0..N {
            p1[i] = ((i * 3) % 26) as u8;
            p2[i] = ((i * 7) % 26) as u8;
        }
        let dummy_ct = [0u8; N];
        let enc_sched = Schedule::new("Test", "Coprime".to_string(), false, p1, p2, &dummy_ct);
        let ct = enc_sched.encrypt(&pt_arr, &r1, &r2);
        let dec_sched = Schedule::new("Test", "Coprime".to_string(), false, p1, p2, &ct);
        let mut dec_pt = [0u8; N];
        dec_sched.decrypt_into(&d1, &d2, &mut dec_pt);
        assert_eq!(dec_pt, pt_arr, "Roundtrip failed for Coprime");
    }
    println!("  [Roundtrip] Exact 2-rotor encrypt/decrypt PASSED (Odo-STD, Odo-KRY, Coprime)");

    // 3. Synthetic SA recovery test on K3_BENCH_97 encrypted with unknown (R1, R2)
    //    and Null/Random-CT overfitting control with the same 24 crib positions.
    let mut synth_cribs = [(0usize, 0u8); 24];
    for (idx, &(pos, _)) in CRIBS.iter().enumerate() {
        synth_cribs[idx] = (pos, pt_arr[pos]);
    }
    let mut p1_s = [0u8; N];
    let mut p2_s = [0u8; N];
    for i in 0..N {
        p1_s[i] = (i % 26) as u8;
        p2_s[i] = (((i + 5) / 26) % 26) as u8;
    }
    let dummy_ct = [0u8; N];
    let enc_s = Schedule::new("Synth", "SynthOdo26".to_string(), false, p1_s, p2_s, &dummy_ct);
    let synth_ct = enc_s.encrypt(&pt_arr, &r1, &r2);
    let synth_sched = Schedule::new("Synth", "SynthOdo26".to_string(), false, p1_s, p2_s, &synth_ct);

    let synth_res = run_sa_on_schedule(
        0,
        &synth_sched,
        &synth_cribs,
        lm,
        6,
        400_000,
        20.0,
        0.25,
        30.0,
        0xBEEF_0001,
        None,
        eval_counter,
    );
    let exact_chars = synth_res
        .best_pt
        .iter()
        .zip(pt_arr.iter())
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "  [Synth-SA] K3 encrypted w/ unknown (R1,R2): cribs={}/24 tri={:.1} IoC={:.4} exact={}/97",
        synth_res.best_cribs, synth_res.best_tri, synth_res.best_ioc, exact_chars
    );
    println!("             PT: {}", nums_to_str(&synth_res.best_pt));

    // Null/Random-CT control (measures overfitting ceiling of (D1, D2) with 24 cribs)
    let mut rand_ct = [0u8; N];
    for i in 0..N {
        rand_ct[i] = rng.next_usize(26) as u8;
    }
    let null_sched = Schedule::new("Null", "NullCtrl".to_string(), false, p1_s, p2_s, &rand_ct);
    let null_res = run_sa_on_schedule(
        0,
        &null_sched,
        &CRIBS,
        lm,
        6,
        400_000,
        20.0,
        0.25,
        30.0,
        0xBEEF_0002,
        None,
        eval_counter,
    );
    println!(
        "  [Null-SA]  Random CT w/ K4 cribs (overfit ceiling): cribs={}/24 tri={:.1} IoC={:.4}",
        null_res.best_cribs, null_res.best_tri, null_res.best_ioc
    );
    println!("             PT: {}", nums_to_str(&null_res.best_pt));

    (synth_res.best_tri, null_res.best_tri)
}

fn main() {
    let t0 = Instant::now();
    println!("========================================================================");
    println!("H49: Rust 16-Thread SA for Unknown-Wiring 2-Rotor Non-Reflector Machine");
    println!("     & Irregular-Notch State Machine (Kryptos K4)");
    println!("========================================================================");

    let lm = Arc::new(LangModel::new());
    let eval_counter = Arc::new(AtomicU64::new(0));

    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let (synth_tri, null_tri) = run_verification(&lm, &eval_counter);

    // Build all schedules for Parts A, B, C
    let schedules = Arc::new(build_schedules(&k4_ct));
    let n_a = schedules.iter().filter(|s| s.part == "A_Odo").count();
    let n_b = schedules.iter().filter(|s| s.part == "B_Coprime").count();
    let n_c = schedules.iter().filter(|s| s.part == "C_Irreg").count();
    println!(
        "\n=== SWEEP CONFIG ===\n  Threads: {} | Total schedules: {} (A_Odo={}, B_Coprime={}, C_Irreg={})",
        NUM_THREADS,
        schedules.len(),
        n_a,
        n_b,
        n_c
    );

    // Stage 1: 16-thread work-stealing SA across all 368 schedules
    // 3 restarts x 300,000 steps = 900,000 states per schedule (~331M states total)
    let restarts_s1 = 3usize;
    let steps_s1 = 300_000usize;
    let next_idx = Arc::new(AtomicUsize::new(0));

    let t_s1 = Instant::now();
    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let scheds_c = Arc::clone(&schedules);
        let lm_c = Arc::clone(&lm);
        let next_c = Arc::clone(&next_idx);
        let eval_c = Arc::clone(&eval_counter);
        handles.push(thread::spawn(move || {
            let mut local_results = Vec::new();
            loop {
                let idx = next_c.fetch_add(1, Ordering::Relaxed);
                if idx >= scheds_c.len() {
                    break;
                }
                let seed = 0x4900_0000_0000_0001u64
                    .wrapping_add((idx as u64).wrapping_mul(0x9e3779b97f4a7c15))
                    .wrapping_add(tid as u64);
                let res = run_sa_on_schedule(
                    idx,
                    &scheds_c[idx],
                    &CRIBS,
                    &lm_c,
                    restarts_s1,
                    steps_s1,
                    20.0,
                    0.25,
                    30.0,
                    seed,
                    None,
                    &eval_c,
                );
                local_results.push(res);
            }
            local_results
        }));
    }

    let mut all_results: Vec<SaResult> = Vec::with_capacity(schedules.len());
    for h in handles {
        all_results.extend(h.join().unwrap());
    }
    let dt_s1 = t_s1.elapsed().as_secs_f64();
    println!(
        "  Stage 1 complete in {:.2}s ({:.1}M evals so far)",
        dt_s1,
        (eval_counter.load(Ordering::Relaxed) as f64) / 1e6
    );

    // Sort all results by best_score descending
    all_results.sort_by(|a, b| b.best_score.partial_cmp(&a.best_score).unwrap());

    // Stage 2: Deep 16-thread polish of top 16 schedules (4 restarts x 1,000,000 steps each)
    let top_k = NUM_THREADS.min(all_results.len());
    let top_seeds: Vec<SaResult> = all_results[..top_k].to_vec();
    let t_s2 = Instant::now();
    let mut polish_handles = Vec::with_capacity(top_k);
    for (rank, cand) in top_seeds.into_iter().enumerate() {
        let scheds_c = Arc::clone(&schedules);
        let lm_c = Arc::clone(&lm);
        let eval_c = Arc::clone(&eval_counter);
        polish_handles.push(thread::spawn(move || {
            let seed = 0x49FF_0000_0000_0001u64
                .wrapping_add((rank as u64).wrapping_mul(0x517cc1b727220a95));
            let polished = run_sa_on_schedule(
                cand.sched_idx,
                &scheds_c[cand.sched_idx],
                &CRIBS,
                &lm_c,
                4,
                1_000_000,
                16.0,
                0.20,
                35.0,
                seed,
                Some((cand.best_d1, cand.best_d2)),
                &eval_c,
            );
            if polished.best_score > cand.best_score {
                polished
            } else {
                cand
            }
        }));
    }

    let mut polished_top: Vec<SaResult> = Vec::with_capacity(top_k);
    for h in polish_handles {
        polished_top.push(h.join().unwrap());
    }
    let dt_s2 = t_s2.elapsed().as_secs_f64();
    println!(
        "  Stage 2 (deep polish top {}) complete in {:.2}s",
        top_k, dt_s2
    );

    // Merge polished results back into all_results
    for p in &polished_top {
        if let Some(slot) = all_results.iter_mut().find(|r| r.sched_idx == p.sched_idx) {
            if p.best_score > slot.best_score {
                *slot = p.clone();
            }
        }
    }
    all_results.sort_by(|a, b| b.best_score.partial_cmp(&a.best_score).unwrap());

    // Per-part summaries
    println!("\n=== PER-PART BEST RESULTS ===");
    for &part in &["A_Odo", "B_Coprime", "C_Irreg"] {
        let part_res: Vec<&SaResult> = all_results.iter().filter(|r| r.part == part).collect();
        let best = part_res[0];
        let max_crib = part_res.iter().map(|r| r.best_cribs).max().unwrap_or(0);
        let cnt_24 = part_res.iter().filter(|r| r.best_cribs == 24).count();
        let mean_tri: f32 =
            part_res.iter().map(|r| r.best_tri).sum::<f32>() / (part_res.len() as f32);
        println!(
            "  [{}] count={} | 24/24_crib_schedules={} (max_crib={}) | best_tri={:.1} mean_tri={:.1} best_ioc={:.4}",
            part,
            part_res.len(),
            cnt_24,
            max_crib,
            best.best_tri,
            mean_tri,
            best.best_ioc
        );
        println!(
            "        Best: {} | cribs={}/24 tri={:.1} IoC={:.4}",
            best.name, best.best_cribs, best.best_tri, best.best_ioc
        );
        println!("        PT:   {}", nums_to_str(&best.best_pt));
    }

    println!("\n=== TOP 10 OVERALL CANDIDATES ===");
    for (rank, r) in all_results.iter().take(10).enumerate() {
        let r1_fwd = inv_perm(&r.best_d1);
        let r2_fwd = inv_perm(&r.best_d2);
        println!(
            "  #{:2} [{}] {:28} | cribs={:2}/24 | tri={:6.1} | IoC={:.4} | score={:6.1}",
            rank + 1,
            r.part,
            r.name,
            r.best_cribs,
            r.best_tri,
            r.best_ioc,
            r.best_score
        );
        if rank < 3 {
            println!("      PT: {}", nums_to_str(&r.best_pt));
            println!(
                "      R1: {}  R2: {}",
                nums_to_str(&r1_fwd),
                nums_to_str(&r2_fwd)
            );
        }
    }

    let total_evals = eval_counter.load(Ordering::Relaxed);
    let total_dt = t0.elapsed().as_secs_f64();
    let global_best = &all_results[0];
    let global_max_crib = all_results.iter().map(|r| r.best_cribs).max().unwrap_or(0);
    let global_best_tri = all_results
        .iter()
        .map(|r| r.best_tri)
        .fold(f32::NEG_INFINITY, f32::max);
    let global_best_ioc = all_results
        .iter()
        .map(|r| r.best_ioc)
        .fold(0.0f32, f32::max);

    // Decision criterion:
    // True English 97-char text scores ~ -759.9 (K3_BENCH_97).
    // Because (D1, D2) has ~176.8 bits of freedom vs 112.8 bits of crib constraints,
    // ANY schedule can hit 24/24 cribs and overfit trigram LL up to `null_tri`.
    // A genuine signal must significantly exceed `null_tri` (e.g. > null_tri + 35.0 and > -820.0)
    // and produce readable English words outside the cribs.
    let status = if global_best.best_cribs == 24
        && global_best.best_tri > -815.0
        && global_best.best_tri > null_tri + 35.0
    {
        "promising"
    } else {
        "ruled_out_standalone"
    };

    println!("\n=== H49 FINAL SUMMARY ===");
    println!("  Total states evaluated : {} ({:.2}M)", total_evals, (total_evals as f64) / 1e6);
    println!("  Total runtime          : {:.2}s ({:.2}M states/s)", total_dt, (total_evals as f64) / 1e6 / total_dt);
    println!("  Global crib_best       : {}/24", global_max_crib);
    println!("  Best candidate         : {} [{}]", global_best.name, global_best.part);
    println!("  Best candidate trigram : {:.1} (global max tri={:.1})", global_best.best_tri, global_best_tri);
    println!("  Best candidate IoC     : {:.4} (global max IoC={:.4})", global_best.best_ioc, global_best_ioc);
    println!("  Benchmarks             : Mean_Eng97=-759.9 (K3=-762.9, K2=-756.9) | Synth-SA={:.1} | Null-Overfit={:.1}", synth_tri, null_tri);
    println!("  Recommended status     : {}", status);
}
