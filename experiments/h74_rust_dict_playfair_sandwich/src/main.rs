use std::collections::HashSet;
use std::fs;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const K3_BENCH_97: &str =
    "SLOWLYDESPARATLYSLOWLYTHEREMAINSOFPASSAGEDEBRISTHATENCUMBEREDTHELOWERPARTOFTHEDOORWAYWASREMOVEDWI";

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

const CRIB_DIGRAMS_OFF0: [(usize, u8, u8); 11] = [
    (22, b'A' - b'A', b'S' - b'A'),
    (24, b'T' - b'A', b'N' - b'A'),
    (26, b'O' - b'A', b'R' - b'A'),
    (28, b'T' - b'A', b'H' - b'A'),
    (30, b'E' - b'A', b'A' - b'A'),
    (32, b'S' - b'A', b'T' - b'A'),
    (64, b'E' - b'A', b'R' - b'A'),
    (66, b'L' - b'A', b'I' - b'A'),
    (68, b'N' - b'A', b'C' - b'A'),
    (70, b'L' - b'A', b'O' - b'A'),
    (72, b'C' - b'A', b'K' - b'A'),
];

const CRIB_DIGRAMS_OFF1: [(usize, u8, u8); 11] = [
    (21, b'E' - b'A', b'A' - b'A'),
    (23, b'S' - b'A', b'T' - b'A'),
    (25, b'N' - b'A', b'O' - b'A'),
    (27, b'R' - b'A', b'T' - b'A'),
    (29, b'H' - b'A', b'E' - b'A'),
    (31, b'A' - b'A', b'S' - b'A'),
    (63, b'B' - b'A', b'E' - b'A'),
    (65, b'R' - b'A', b'L' - b'A'),
    (67, b'I' - b'A', b'N' - b'A'),
    (69, b'C' - b'A', b'L' - b'A'),
    (71, b'O' - b'A', b'C' - b'A'),
];

const ALL_CRIB_PAIRS_OFF0: [(usize, u8, u8); 13] = [
    (20, 255, b'E' - b'A'),
    (22, b'A' - b'A', b'S' - b'A'),
    (24, b'T' - b'A', b'N' - b'A'),
    (26, b'O' - b'A', b'R' - b'A'),
    (28, b'T' - b'A', b'H' - b'A'),
    (30, b'E' - b'A', b'A' - b'A'),
    (32, b'S' - b'A', b'T' - b'A'),
    (62, 255, b'B' - b'A'),
    (64, b'E' - b'A', b'R' - b'A'),
    (66, b'L' - b'A', b'I' - b'A'),
    (68, b'N' - b'A', b'C' - b'A'),
    (70, b'L' - b'A', b'O' - b'A'),
    (72, b'C' - b'A', b'K' - b'A'),
];

const ALL_CRIB_PAIRS_OFF1: [(usize, u8, u8); 13] = [
    (21, b'E' - b'A', b'A' - b'A'),
    (23, b'S' - b'A', b'T' - b'A'),
    (25, b'N' - b'A', b'O' - b'A'),
    (27, b'R' - b'A', b'T' - b'A'),
    (29, b'H' - b'A', b'E' - b'A'),
    (31, b'A' - b'A', b'S' - b'A'),
    (33, b'T' - b'A', 255),
    (63, b'B' - b'A', b'E' - b'A'),
    (65, b'R' - b'A', b'L' - b'A'),
    (67, b'I' - b'A', b'N' - b'A'),
    (69, b'C' - b'A', b'L' - b'A'),
    (71, b'O' - b'A', b'C' - b'A'),
    (73, b'K' - b'A', 255),
];

const NON_CRIB_LETTERS: [u8; 13] = [
    b'J' - b'A', b'Q' - b'A', b'X' - b'A', b'Z' - b'A', b'D' - b'A',
    b'F' - b'A', b'G' - b'A', b'M' - b'A', b'P' - b'A', b'U' - b'A',
    b'V' - b'A', b'W' - b'A', b'Y' - b'A',
];

const CRIB_LETTER_MASK: u32 = (1 << (b'A' - b'A'))
    | (1 << (b'B' - b'A'))
    | (1 << (b'C' - b'A'))
    | (1 << (b'E' - b'A'))
    | (1 << (b'H' - b'A'))
    | (1 << (b'I' - b'A'))
    | (1 << (b'K' - b'A'))
    | (1 << (b'L' - b'A'))
    | (1 << (b'N' - b'A'))
    | (1 << (b'O' - b'A'))
    | (1 << (b'R' - b'A'))
    | (1 << (b'S' - b'A'))
    | (1 << (b'T' - b'A'));

const MODE6_NAMES: [&str; 6] = [
    "STD-Vig", "STD-Beau", "STD-Var", "KRY-Vig", "KRY-Beau", "KRY-Var",
];

// Standard English unigram frequencies (percent, Norvig)
const ENG_UNI: [f64; 26] = [
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153,
    0.772, 4.025, 2.406, 6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056,
    2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
];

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
        let mut tri_logp = vec![-12.0f32; 32 * 32 * 32];
        for a in 0..26 {
            for b in 0..26 {
                for c in 0..26 {
                    let idx = a * 676 + b * 26 + c;
                    let prob = if in_top_tri[idx] {
                        p_tri[idx]
                    } else {
                        rem_tri * p_tri[idx] / back_tri_sum
                    };
                    tri_logp[(a << 10) | (b << 5) | c] = prob.max(1e-9).ln() as f32;
                }
            }
        }
        Self { tri_logp }
    }

    #[inline(always)]
    fn score_trigrams(&self, text: &[u8; N]) -> f32 {
        let mut s = 0.0f32;
        for i in 0..(N - 2) {
            let idx = ((text[i] as usize) << 10)
                | ((text[i + 1] as usize) << 5)
                | (text[i + 2] as usize);
            s += unsafe { *self.tri_logp.get_unchecked(idx) };
        }
        s
    }
}

#[inline(always)]
fn calc_ioc(text: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    for &c in text {
        cnt[c as usize] += 1;
    }
    let mut num = 0u64;
    for &n in &cnt {
        num += (n as u64) * (n.saturating_sub(1) as u64);
    }
    (num as f64) / ((N * (N - 1)) as f64)
}

#[inline(always)]
fn score_cribs_text(text: &[u8; N]) -> u8 {
    let mut m = 0u8;
    for &(pos, ch) in &CRIBS {
        if text[pos] == ch {
            m += 1;
        }
    }
    m
}

fn bytes_to_string(text: &[u8; N]) -> String {
    text.iter().map(|&c| (c + b'A') as char).collect()
}

fn str_to_arr97(s: &str) -> [u8; N] {
    let mut a = [0u8; N];
    for (i, b) in s.bytes().take(N).enumerate() {
        a[i] = b - b'A';
    }
    a
}

#[derive(Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };
        Self { state: s }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    #[inline(always)]
    fn gen_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    #[inline(always)]
    fn gen_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

struct PolyTables {
    dec_lut: [[[u8; 26]; 26]; 6],
    enc_lut: [[[u8; 26]; 26]; 6],
    alpha_chars: [[u8; 26]; 2],
    alpha_inv: [[u8; 26]; 2],
}

impl PolyTables {
    fn new() -> Self {
        let mut alpha_chars = [[0u8; 26]; 2];
        let mut alpha_inv = [[0u8; 26]; 2];
        for (a_id, s) in [STD_ALPHA_STR, KRYPTOS_ALPHA_STR].iter().enumerate() {
            for (i, b) in s.bytes().enumerate() {
                let c = b - b'A';
                alpha_chars[a_id][i] = c;
                alpha_inv[a_id][c as usize] = i as u8;
            }
        }
        let mut dec_lut = [[[0u8; 26]; 26]; 6];
        let mut enc_lut = [[[0u8; 26]; 26]; 6];
        for a_id in 0..2 {
            let alpha = &alpha_chars[a_id];
            let inv = &alpha_inv[a_id];
            for c in 0..26 {
                let ci = inv[c] as usize;
                for k in 0..26 {
                    // 0: Vig  enc: (pi + k) % 26, dec: (ci - k) % 26
                    dec_lut[a_id * 3 + 0][c][k] = alpha[(ci + 26 - k) % 26];
                    enc_lut[a_id * 3 + 0][c][k] = alpha[(ci + k) % 26];
                    // 1: Beau enc: (k - pi) % 26, dec: (k - ci) % 26
                    dec_lut[a_id * 3 + 1][c][k] = alpha[(k + 26 - ci) % 26];
                    enc_lut[a_id * 3 + 1][c][k] = alpha[(k + 26 - ci) % 26];
                    // 2: Var  enc: (pi - k) % 26, dec: (ci + k) % 26
                    dec_lut[a_id * 3 + 2][c][k] = alpha[(ci + k) % 26];
                    enc_lut[a_id * 3 + 2][c][k] = alpha[(ci + 26 - k) % 26];
                }
            }
        }
        Self { dec_lut, enc_lut, alpha_chars, alpha_inv }
    }

    fn encode_word(&self, word: &str, a_id: usize) -> Vec<u8> {
        let inv = &self.alpha_inv[a_id];
        word.bytes().map(|b| inv[(b - b'A') as usize]).collect()
    }
}

#[inline(always)]
fn peel_outer(ct: &[u8; N], lut: &[[u8; 26]; 26], key: &[u8], mid: &mut [u8; N]) -> u32 {
    let p = key.len();
    let mut mask = 0u32;
    let mut ki = 0;
    for i in 0..N {
        let c = unsafe { *lut.get_unchecked(ct[i] as usize).get_unchecked(*key.get_unchecked(ki) as usize) };
        mid[i] = c;
        mask |= 1u32 << c;
        ki += 1;
        if ki == p {
            ki = 0;
        }
    }
    mask
}

#[inline(always)]
fn apply_poly(input: &[u8; N], lut: &[[u8; 26]; 26], key: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    let p = key.len();
    for i in 0..N {
        out[i] = lut[input[i] as usize][key[i % p] as usize];
    }
    out
}

#[inline(always)]
fn pick_omitted_from_missing(missing_mask: u32) -> u8 {
    for &c in &NON_CRIB_LETTERS {
        if (missing_mask & (1u32 << c)) != 0 {
            return c;
        }
    }
    for c in 0..26u8 {
        if (missing_mask & (1u32 << c)) != 0 {
            return c;
        }
    }
    b'J' - b'A'
}

// ============================================================================
// Playfair & Four-Square 5x5 helpers
// ============================================================================
fn build_grid_from_keyword(kw: &str, omitted: u8) -> ([u8; 25], [u8; 26]) {
    let mut seen = [false; 26];
    seen[omitted as usize] = true;
    let mut grid = [0u8; 25];
    let mut idx = 0;
    for b in kw.bytes() {
        let c = b - b'A';
        if !seen[c as usize] {
            seen[c as usize] = true;
            grid[idx] = c;
            idx += 1;
        }
    }
    for c in 0..26u8 {
        if !seen[c as usize] {
            seen[c as usize] = true;
            grid[idx] = c;
            idx += 1;
        }
    }
    let mut pos = [25u8; 26];
    for i in 0..25 {
        pos[grid[i] as usize] = i as u8;
    }
    (grid, pos)
}

fn build_alpha25_grid(alpha: &[u8; 26], omitted: u8) -> ([u8; 25], [u8; 26]) {
    let mut grid = [0u8; 25];
    let mut pos = [25u8; 26];
    let mut idx = 0;
    for &c in alpha {
        if c != omitted {
            grid[idx] = c;
            pos[c as usize] = idx as u8;
            idx += 1;
        }
    }
    (grid, pos)
}

fn random_grid(omitted: u8, rng: &mut Rng) -> ([u8; 25], [u8; 26]) {
    let mut grid = [0u8; 25];
    let mut idx = 0;
    for c in 0..26u8 {
        if c != omitted {
            grid[idx] = c;
            idx += 1;
        }
    }
    for i in (1..25).rev() {
        let j = rng.gen_usize(i + 1);
        grid.swap(i, j);
    }
    let mut pos = [25u8; 26];
    for i in 0..25 {
        pos[grid[i] as usize] = i as u8;
    }
    (grid, pos)
}

fn playfair_encrypt(pt: &[u8; N], grid: &[u8; 25], pos: &[u8; 26], offset: usize) -> [u8; N] {
    let mut ct = *pt;
    let mut i = offset;
    while i + 1 < N {
        let pa = pos[pt[i] as usize];
        let pb = pos[pt[i + 1] as usize];
        let (ra, ca) = (pa / 5, pa % 5);
        let (rb, cb) = (pb / 5, pb % 5);
        if ra == rb {
            ct[i] = grid[(ra * 5 + (ca + 1) % 5) as usize];
            ct[i + 1] = grid[(rb * 5 + (cb + 1) % 5) as usize];
        } else if ca == cb {
            ct[i] = grid[(((ra + 1) % 5) * 5 + ca) as usize];
            ct[i + 1] = grid[(((rb + 1) % 5) * 5 + cb) as usize];
        } else {
            ct[i] = grid[(ra * 5 + cb) as usize];
            ct[i + 1] = grid[(rb * 5 + ca) as usize];
        }
        i += 2;
    }
    ct
}

#[inline(always)]
fn playfair_decrypt_full(
    mid: &[u8; N],
    grid: &[u8; 25],
    pos: &[u8; 26],
    offset: usize,
    pt: &mut [u8; N],
) {
    if offset == 1 {
        pt[0] = mid[0];
    } else {
        pt[N - 1] = mid[N - 1];
    }
    let mut i = offset;
    while i + 1 < N {
        let pa = pos[mid[i] as usize];
        let pb = pos[mid[i + 1] as usize];
        let ra = pa / 5;
        let ca = pa % 5;
        let rb = pb / 5;
        let cb = pb % 5;
        if ra == rb {
            pt[i] = grid[(ra * 5 + (ca + 4) % 5) as usize];
            pt[i + 1] = grid[(rb * 5 + (cb + 4) % 5) as usize];
        } else if ca == cb {
            pt[i] = grid[(((ra + 4) % 5) * 5 + ca) as usize];
            pt[i + 1] = grid[(((rb + 4) % 5) * 5 + cb) as usize];
        } else {
            pt[i] = grid[(ra * 5 + cb) as usize];
            pt[i + 1] = grid[(rb * 5 + ca) as usize];
        }
        i += 2;
    }
}

#[inline(always)]
fn playfair_score_cribs_only(
    mid: &[u8; N],
    grid: &[u8; 25],
    pos: &[u8; 26],
    offset: usize,
) -> u8 {
    let pairs = if offset == 0 {
        &ALL_CRIB_PAIRS_OFF0
    } else {
        &ALL_CRIB_PAIRS_OFF1
    };
    let mut m = 0u8;
    for &(s, p0_exp, p1_exp) in pairs {
        let pa = pos[mid[s] as usize];
        let pb = pos[mid[s + 1] as usize];
        let ra = pa / 5;
        let ca = pa % 5;
        let rb = pb / 5;
        let cb = pb % 5;
        let (d0, d1) = if ra == rb {
            (
                grid[(ra * 5 + (ca + 4) % 5) as usize],
                grid[(rb * 5 + (cb + 4) % 5) as usize],
            )
        } else if ca == cb {
            (
                grid[(((ra + 4) % 5) * 5 + ca) as usize],
                grid[(((rb + 4) % 5) * 5 + cb) as usize],
            )
        } else {
            (grid[(ra * 5 + cb) as usize], grid[(rb * 5 + ca) as usize])
        };
        if d0 == p0_exp {
            m += 1;
        }
        if d1 == p1_exp {
            m += 1;
        }
    }
    m
}

#[inline(always)]
fn check_playfair_filter(mid: &[u8; N], offset: usize, missing_mask: u32) -> bool {
    let mut i = offset;
    while i + 1 < N {
        if mid[i] == mid[i + 1] {
            return false;
        }
        i += 2;
    }
    let digrams = if offset == 0 {
        &CRIB_DIGRAMS_OFF0
    } else {
        &CRIB_DIGRAMS_OFF1
    };
    let crib_has_missing = (missing_mask & CRIB_LETTER_MASK) != 0;
    let mut seen_ct = [0u16; 11];
    let mut n_clean = 0usize;
    for &(s, p0, p1) in digrams {
        if crib_has_missing
            && (((missing_mask >> p0) & 1) != 0 || ((missing_mask >> p1) & 1) != 0)
        {
            continue;
        }
        let c0 = mid[s];
        let c1 = mid[s + 1];
        if p0 == c0 || p1 == c1 {
            return false;
        }
        if p0 == c1 && p1 == c0 {
            return false;
        }
        let code = ((c0 as u16) << 5) | (c1 as u16);
        for k in 0..n_clean {
            if seen_ct[k] == code {
                return false;
            }
        }
        seen_ct[n_clean] = code;
        n_clean += 1;
    }
    true
}

#[inline(always)]
fn check_foursquare_exact(
    mid: &[u8; N],
    tl_pos: &[u8; 26],
    offset: usize,
    missing_mask: u32,
) -> bool {
    let digrams = if offset == 0 {
        &CRIB_DIGRAMS_OFF0
    } else {
        &CRIB_DIGRAMS_OFF1
    };
    let crib_has_missing = (missing_mask & CRIB_LETTER_MASK) != 0;
    let mut tr_cell_to_ch = [255u8; 25];
    let mut tr_ch_to_cell = [255u8; 26];
    let mut bl_cell_to_ch = [255u8; 25];
    let mut bl_ch_to_cell = [255u8; 26];

    for &(s, p0, p1) in digrams {
        if crib_has_missing
            && (((missing_mask >> p0) & 1) != 0 || ((missing_mask >> p1) & 1) != 0)
        {
            continue;
        }
        let pp0 = tl_pos[p0 as usize];
        let pp1 = tl_pos[p1 as usize];
        if pp0 == 25 || pp1 == 25 {
            continue;
        }
        let r0 = pp0 / 5;
        let c0 = pp0 % 5;
        let r1 = pp1 / 5;
        let c1 = pp1 % 5;
        let tr_cell = (r0 * 5 + c1) as usize;
        let bl_cell = (r1 * 5 + c0) as usize;
        let ct0 = mid[s];
        let ct1 = mid[s + 1];

        if tr_cell_to_ch[tr_cell] != 255 && tr_cell_to_ch[tr_cell] != ct0 {
            return false;
        }
        if tr_ch_to_cell[ct0 as usize] != 255 && tr_ch_to_cell[ct0 as usize] != tr_cell as u8 {
            return false;
        }
        tr_cell_to_ch[tr_cell] = ct0;
        tr_ch_to_cell[ct0 as usize] = tr_cell as u8;

        if bl_cell_to_ch[bl_cell] != 255 && bl_cell_to_ch[bl_cell] != ct1 {
            return false;
        }
        if bl_ch_to_cell[ct1 as usize] != 255 && bl_ch_to_cell[ct1 as usize] != bl_cell as u8 {
            return false;
        }
        bl_cell_to_ch[bl_cell] = ct1;
        bl_ch_to_cell[ct1 as usize] = bl_cell as u8;
    }
    true
}

#[inline(always)]
fn foursquare_decrypt_full(
    mid: &[u8; N],
    tl_grid: &[u8; 25],
    tr_pos: &[u8; 26],
    bl_pos: &[u8; 26],
    offset: usize,
    pt: &mut [u8; N],
) {
    if offset == 1 {
        pt[0] = mid[0];
    } else {
        pt[N - 1] = mid[N - 1];
    }
    let mut i = offset;
    while i + 1 < N {
        let pa = tr_pos[mid[i] as usize];
        let pb = bl_pos[mid[i + 1] as usize];
        let r0 = pa / 5;
        let c1 = pa % 5;
        let r1 = pb / 5;
        let c0 = pb % 5;
        pt[i] = tl_grid[(r0 * 5 + c0) as usize];
        pt[i + 1] = tl_grid[(r1 * 5 + c1) as usize];
        i += 2;
    }
}

enum GridMove {
    SwapCells(usize, usize),
    SwapRows(usize, usize),
    SwapCols(usize, usize),
}

#[inline(always)]
fn apply_grid_move(grid: &mut [u8; 25], pos: &mut [u8; 26], mv: &GridMove) {
    match *mv {
        GridMove::SwapCells(a, b) => {
            let ca = grid[a];
            let cb = grid[b];
            grid[a] = cb;
            grid[b] = ca;
            pos[ca as usize] = b as u8;
            pos[cb as usize] = a as u8;
        }
        GridMove::SwapRows(r1, r2) => {
            for c in 0..5 {
                let a = r1 * 5 + c;
                let b = r2 * 5 + c;
                let ca = grid[a];
                let cb = grid[b];
                grid[a] = cb;
                grid[b] = ca;
                pos[ca as usize] = b as u8;
                pos[cb as usize] = a as u8;
            }
        }
        GridMove::SwapCols(c1, c2) => {
            for r in 0..5 {
                let a = r * 5 + c1;
                let b = r * 5 + c2;
                let ca = grid[a];
                let cb = grid[b];
                grid[a] = cb;
                grid[b] = ca;
                pos[ca as usize] = b as u8;
                pos[cb as usize] = a as u8;
            }
        }
    }
}

#[inline(always)]
fn random_grid_move(rng: &mut Rng) -> GridMove {
    let r = rng.gen_usize(100);
    if r < 88 {
        let a = rng.gen_usize(25);
        let mut b = rng.gen_usize(24);
        if b >= a {
            b += 1;
        }
        GridMove::SwapCells(a, b)
    } else if r < 94 {
        let a = rng.gen_usize(5);
        let mut b = rng.gen_usize(4);
        if b >= a {
            b += 1;
        }
        GridMove::SwapRows(a, b)
    } else {
        let a = rng.gen_usize(5);
        let mut b = rng.gen_usize(4);
        if b >= a {
            b += 1;
        }
        GridMove::SwapCols(a, b)
    }
}

fn playfair_fast_crib_sa(
    mid: &[u8; N],
    offset: usize,
    omitted: u8,
    steps: usize,
    rng: &mut Rng,
) -> (u8, [u8; 25]) {
    let (mut grid, mut pos) = random_grid(omitted, rng);
    let mut cur = playfair_score_cribs_only(mid, &grid, &pos, offset);
    let mut best = cur;
    let mut best_grid = grid;

    let t0 = 2.5f32;
    let t1 = 0.08f32;
    let ratio = (t1 / t0).ln();

    for step in 0..steps {
        let mv = random_grid_move(rng);
        apply_grid_move(&mut grid, &mut pos, &mv);
        let cand = playfair_score_cribs_only(mid, &grid, &pos, offset);
        let diff = (cand as i32 - cur as i32) as f32;
        if diff >= 0.0 {
            cur = cand;
            if cand > best {
                best = cand;
                best_grid = grid;
                if best == 24 {
                    break;
                }
            }
        } else {
            let temp = t0 * (ratio * (step as f32) / (steps as f32)).exp();
            if rng.gen_f32() < (diff / temp).exp() {
                cur = cand;
            } else {
                apply_grid_move(&mut grid, &mut pos, &mv);
            }
        }
    }
    (best, best_grid)
}

fn playfair_deep_sa(
    mid: &[u8; N],
    offset: usize,
    omitted: u8,
    lm: &LangModel,
    restarts: usize,
    steps: usize,
    rng: &mut Rng,
) -> (u8, f32, f64, [u8; N]) {
    let mut best_crib = 0u8;
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_tri = f32::NEG_INFINITY;
    let mut best_pt = [0u8; N];
    let mut pt = [0u8; N];

    let t0 = 18.0f32;
    let t1 = 0.25f32;
    let ratio = (t1 / t0).ln();

    for _ in 0..restarts {
        let (mut grid, mut pos) = random_grid(omitted, rng);
        playfair_decrypt_full(mid, &grid, &pos, offset, &mut pt);
        let mut cur_crib = score_cribs_text(&pt);
        let mut cur_tri = lm.score_trigrams(&pt);
        let mut cur_obj = (cur_crib as f32) * 35.0 + cur_tri;

        if cur_obj > best_obj {
            best_obj = cur_obj;
            best_crib = cur_crib;
            best_tri = cur_tri;
            best_pt = pt;
        }

        for step in 0..steps {
            let mv = random_grid_move(rng);
            apply_grid_move(&mut grid, &mut pos, &mv);
            playfair_decrypt_full(mid, &grid, &pos, offset, &mut pt);
            let cand_crib = score_cribs_text(&pt);
            let cand_tri = lm.score_trigrams(&pt);
            let cand_obj = (cand_crib as f32) * 35.0 + cand_tri;
            let diff = cand_obj - cur_obj;
            if diff >= 0.0 {
                cur_obj = cand_obj;
                cur_crib = cand_crib;
                cur_tri = cand_tri;
                if cand_obj > best_obj {
                    best_obj = cand_obj;
                    best_crib = cand_crib;
                    best_tri = cand_tri;
                    best_pt = pt;
                }
            } else {
                let temp = t0 * (ratio * (step as f32) / (steps as f32)).exp();
                if rng.gen_f32() < (diff / temp).exp() {
                    cur_obj = cand_obj;
                    cur_crib = cand_crib;
                    cur_tri = cand_tri;
                } else {
                    apply_grid_move(&mut grid, &mut pos, &mv);
                }
            }
        }
    }
    let ioc = calc_ioc(&best_pt);
    (best_crib, best_tri, ioc, best_pt)
}

fn build_foursquare_pinned_grids(
    mid: &[u8; N],
    tl_pos: &[u8; 26],
    offset: usize,
    omitted: u8,
    missing_mask: u32,
    rng: &mut Rng,
) -> ([u8; 25], [u8; 26], [bool; 25], [u8; 25], [u8; 26], [bool; 25]) {
    let digrams = if offset == 0 {
        &CRIB_DIGRAMS_OFF0
    } else {
        &CRIB_DIGRAMS_OFF1
    };
    let crib_has_missing = (missing_mask & CRIB_LETTER_MASK) != 0;
    let mut tr_grid = [255u8; 25];
    let mut tr_used = [false; 26];
    let mut tr_pin = [false; 25];
    let mut bl_grid = [255u8; 25];
    let mut bl_used = [false; 26];
    let mut bl_pin = [false; 25];
    tr_used[omitted as usize] = true;
    bl_used[omitted as usize] = true;

    for &(s, p0, p1) in digrams {
        if crib_has_missing
            && (((missing_mask >> p0) & 1) != 0 || ((missing_mask >> p1) & 1) != 0)
        {
            continue;
        }
        let pp0 = tl_pos[p0 as usize];
        let pp1 = tl_pos[p1 as usize];
        if pp0 == 25 || pp1 == 25 {
            continue;
        }
        let tr_cell = ((pp0 / 5) * 5 + (pp1 % 5)) as usize;
        let bl_cell = ((pp1 / 5) * 5 + (pp0 % 5)) as usize;
        let ct0 = mid[s];
        let ct1 = mid[s + 1];
        if ct0 != omitted && tr_grid[tr_cell] == 255 && !tr_used[ct0 as usize] {
            tr_grid[tr_cell] = ct0;
            tr_used[ct0 as usize] = true;
            tr_pin[tr_cell] = true;
        }
        if ct1 != omitted && bl_grid[bl_cell] == 255 && !bl_used[ct1 as usize] {
            bl_grid[bl_cell] = ct1;
            bl_used[ct1 as usize] = true;
            bl_pin[bl_cell] = true;
        }
    }

    let mut tr_rem: Vec<u8> = (0..26u8).filter(|&c| !tr_used[c as usize]).collect();
    let mut bl_rem: Vec<u8> = (0..26u8).filter(|&c| !bl_used[c as usize]).collect();
    for i in (1..tr_rem.len()).rev() {
        let j = rng.gen_usize(i + 1);
        tr_rem.swap(i, j);
    }
    for i in (1..bl_rem.len()).rev() {
        let j = rng.gen_usize(i + 1);
        bl_rem.swap(i, j);
    }
    let mut ti = 0;
    let mut bi = 0;
    for cell in 0..25 {
        if tr_grid[cell] == 255 {
            tr_grid[cell] = tr_rem[ti];
            ti += 1;
        }
        if bl_grid[cell] == 255 {
            bl_grid[cell] = bl_rem[bi];
            bi += 1;
        }
    }
    let mut tr_pos = [25u8; 26];
    let mut bl_pos = [25u8; 26];
    for cell in 0..25 {
        tr_pos[tr_grid[cell] as usize] = cell as u8;
        bl_pos[bl_grid[cell] as usize] = cell as u8;
    }
    (tr_grid, tr_pos, tr_pin, bl_grid, bl_pos, bl_pin)
}

fn foursquare_pinned_sa(
    mid: &[u8; N],
    tl_grid: &[u8; 25],
    tl_pos: &[u8; 26],
    offset: usize,
    omitted: u8,
    missing_mask: u32,
    lm: &LangModel,
    restarts: usize,
    steps: usize,
    rng: &mut Rng,
) -> (u8, f32, f64, [u8; N]) {
    let mut best_crib = 0u8;
    let mut best_obj = f32::NEG_INFINITY;
    let mut best_tri = f32::NEG_INFINITY;
    let mut best_pt = [0u8; N];
    let mut pt = [0u8; N];

    let t0 = 12.0f32;
    let t1 = 0.2f32;
    let ratio = (t1 / t0).ln();

    for _ in 0..restarts {
        let (mut tr_grid, mut tr_pos, tr_pin, mut bl_grid, mut bl_pos, bl_pin) =
            build_foursquare_pinned_grids(mid, tl_pos, offset, omitted, missing_mask, rng);
        let tr_free: Vec<usize> = (0..25).filter(|&c| !tr_pin[c]).collect();
        let bl_free: Vec<usize> = (0..25).filter(|&c| !bl_pin[c]).collect();
        if tr_free.len() < 2 || bl_free.len() < 2 {
            continue;
        }

        foursquare_decrypt_full(mid, tl_grid, &tr_pos, &bl_pos, offset, &mut pt);
        let mut cur_crib = score_cribs_text(&pt);
        let mut cur_tri = lm.score_trigrams(&pt);
        let mut cur_obj = (cur_crib as f32) * 35.0 + cur_tri;
        if cur_obj > best_obj {
            best_obj = cur_obj;
            best_crib = cur_crib;
            best_tri = cur_tri;
            best_pt = pt;
        }

        for step in 0..steps {
            let pick_tr = (rng.next_u64() & 1) == 0;
            let (a, b) = if pick_tr {
                let ia = rng.gen_usize(tr_free.len());
                let mut ib = rng.gen_usize(tr_free.len() - 1);
                if ib >= ia {
                    ib += 1;
                }
                (tr_free[ia], tr_free[ib])
            } else {
                let ia = rng.gen_usize(bl_free.len());
                let mut ib = rng.gen_usize(bl_free.len() - 1);
                if ib >= ia {
                    ib += 1;
                }
                (bl_free[ia], bl_free[ib])
            };
            let mv = GridMove::SwapCells(a, b);
            if pick_tr {
                apply_grid_move(&mut tr_grid, &mut tr_pos, &mv);
            } else {
                apply_grid_move(&mut bl_grid, &mut bl_pos, &mv);
            }
            foursquare_decrypt_full(mid, tl_grid, &tr_pos, &bl_pos, offset, &mut pt);
            let cand_crib = score_cribs_text(&pt);
            let cand_tri = lm.score_trigrams(&pt);
            let cand_obj = (cand_crib as f32) * 35.0 + cand_tri;
            let diff = cand_obj - cur_obj;
            if diff >= 0.0 {
                cur_obj = cand_obj;
                cur_crib = cand_crib;
                cur_tri = cand_tri;
                if cand_obj > best_obj {
                    best_obj = cand_obj;
                    best_crib = cand_crib;
                    best_tri = cand_tri;
                    best_pt = pt;
                }
            } else {
                let temp = t0 * (ratio * (step as f32) / (steps as f32)).exp();
                if rng.gen_f32() < (diff / temp).exp() {
                    cur_obj = cand_obj;
                    cur_crib = cand_crib;
                    cur_tri = cand_tri;
                } else if pick_tr {
                    apply_grid_move(&mut tr_grid, &mut tr_pos, &mv);
                } else {
                    apply_grid_move(&mut bl_grid, &mut bl_pos, &mv);
                }
            }
        }
    }
    let ioc = calc_ioc(&best_pt);
    (best_crib, best_tri, ioc, best_pt)
}

// ============================================================================
// Part B: Transpositions & Analytical Inner Periodic Solver (p = 1..=12)
// ============================================================================
#[derive(Clone)]
struct Transposition {
    name: String,
    src_full: [u8; N],  // dec: X[i] = Y[src_full[i]]
    src_crib: [u8; 24], // dec at crib positions: X[CRIBS[k].0] = Y[src_crib[k]]
}

fn invert_perm(p: &[u8; N]) -> [u8; N] {
    let mut inv = [0u8; N];
    for i in 0..N {
        inv[p[i] as usize] = i as u8;
    }
    inv
}

fn columnar_enc_perm(perm: &[usize]) -> [u8; N] {
    // Encryption: write row-by-row into w columns, read out by columns in `perm` order.
    // Y[out] = X[in], so for decryption X[in] = Y[out] => src_full[in] = out.
    let w = perm.len();
    let full_rows = N / w;
    let rem = N % w;
    let mut src_full = [0u8; N];
    let mut out_idx = 0usize;
    for &col in perm {
        let col_len = full_rows + if col < rem { 1 } else { 0 };
        for r in 0..col_len {
            let in_idx = r * w + col;
            src_full[in_idx] = out_idx as u8;
            out_idx += 1;
        }
    }
    assert_eq!(out_idx, N);
    src_full
}

fn next_permutation(a: &mut [usize]) -> bool {
    if a.len() < 2 {
        return false;
    }
    let mut i = a.len() - 2;
    while a[i] >= a[i + 1] {
        if i == 0 {
            return false;
        }
        i -= 1;
    }
    let mut j = a.len() - 1;
    while a[j] <= a[i] {
        j -= 1;
    }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

fn grid_rot_perm(rows: usize, cols: usize, pad_start: usize, op: usize) -> [u8; N] {
    // Write 0..N into rows*cols grid starting at `pad_start` (empty cells = 255).
    // Read out according to op:
    // 0: 90° CW  (for c in 0..cols, for r in (0..rows).rev())
    // 1: 90° CCW (for c in (0..cols).rev(), for r in 0..rows)
    // 2: 180°    (for r in (0..rows).rev(), for c in (0..cols).rev())
    // 3: Transp  (for c in 0..cols, for r in 0..rows)
    // 4: MirH    (for r in 0..rows, for c in (0..cols).rev())
    // 5: MirV    (for r in (0..rows).rev(), for c in 0..cols)
    let mut grid = vec![255u8; rows * cols];
    for i in 0..N {
        grid[pad_start + i] = i as u8;
    }
    let mut src_full = [0u8; N];
    let mut out_idx = 0usize;
    let mut emit = |r: usize, c: usize| {
        let v = grid[r * cols + c];
        if v != 255 {
            src_full[v as usize] = out_idx as u8;
            out_idx += 1;
        }
    };
    match op {
        0 => {
            for c in 0..cols {
                for r in (0..rows).rev() {
                    emit(r, c);
                }
            }
        }
        1 => {
            for c in (0..cols).rev() {
                for r in 0..rows {
                    emit(r, c);
                }
            }
        }
        2 => {
            for r in (0..rows).rev() {
                for c in (0..cols).rev() {
                    emit(r, c);
                }
            }
        }
        3 => {
            for c in 0..cols {
                for r in 0..rows {
                    emit(r, c);
                }
            }
        }
        4 => {
            for r in 0..rows {
                for c in (0..cols).rev() {
                    emit(r, c);
                }
            }
        }
        _ => {
            for r in (0..rows).rev() {
                for c in 0..cols {
                    emit(r, c);
                }
            }
        }
    }
    assert_eq!(out_idx, N);
    src_full
}

fn compose_perm(p1: &[u8; N], p2: &[u8; N]) -> [u8; N] {
    // Apply p1 then p2: out[i] = p2[p1[i]]
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = p2[p1[i] as usize];
    }
    out
}

fn build_transpositions() -> Vec<Transposition> {
    let mut res = Vec::new();
    let mut seen: HashSet<[u8; N]> = HashSet::new();

    let mut add = |name: String, src_full: [u8; N]| {
        if seen.insert(src_full) {
            let mut src_crib = [0u8; 24];
            for (k, &(pos, _)) in CRIBS.iter().enumerate() {
                src_crib[k] = src_full[pos];
            }
            res.push(Transposition { name, src_full, src_crib });
        }
    };

    // 1. Columnar w = 2..=5 (all 152 perms, both fwd and inv)
    for w in 2..=5 {
        let mut perm: Vec<usize> = (0..w).collect();
        loop {
            let p_fwd = columnar_enc_perm(&perm);
            let p_inv = invert_perm(&p_fwd);
            let pstr: String = perm.iter().map(|d| (b'0' + *d as u8) as char).collect();
            add(format!("Col{}_{}_fwd", w, pstr), p_fwd);
            add(format!("Col{}_{}_inv", w, pstr), p_inv);
            if !next_permutation(&mut perm) {
                break;
            }
        }
    }

    // 2. K3-style 98/99/100 grid rotations (single + double rotations)
    let dims: [(usize, usize, usize); 13] = [
        (7, 14, 98), (14, 7, 98), (2, 49, 98), (49, 2, 98),
        (9, 11, 99), (11, 9, 99), (3, 33, 99), (33, 3, 99),
        (10, 10, 100), (4, 25, 100), (25, 4, 100), (5, 20, 100), (20, 5, 100),
    ];
    let op_names = ["CW90", "CCW90", "R180", "TR", "MH", "MV"];
    for &(r, c, sz) in &dims {
        let max_pad = sz - N;
        for &pad in &[0usize, max_pad] {
            for op in 0..6 {
                let p = grid_rot_perm(r, c, pad, op);
                let pi = invert_perm(&p);
                add(format!("K3_{}x{}_p{}_{}_fwd", r, c, pad, op_names[op]), p);
                add(format!("K3_{}x{}_p{}_{}_inv", r, c, pad, op_names[op]), pi);
            }
        }
    }
    // K3-style double 90° rotations across paired shapes
    let dbl_pairs: [((usize, usize), (usize, usize)); 6] = [
        ((7, 14), (14, 7)),
        ((7, 14), (2, 49)),
        ((9, 11), (11, 9)),
        ((9, 11), (3, 33)),
        ((10, 10), (5, 20)),
        ((4, 25), (5, 20)),
    ];
    for &((r1, c1), (r2, c2)) in &dbl_pairs {
        for op1 in 0..2 {
            let p1 = grid_rot_perm(r1, c1, 0, op1);
            for op2 in 0..2 {
                let p2 = grid_rot_perm(r2, c2, 0, op2);
                let pc = compose_perm(&p1, &p2);
                let pci = invert_perm(&pc);
                add(format!("K3D_{}x{}_{}_{}x{}_{}_fwd", r1, c1, op_names[op1], r2, c2, op_names[op2]), pc);
                add(format!("K3D_{}x{}_{}_{}x{}_{}_inv", r1, c1, op_names[op1], r2, c2, op_names[op2]), pci);
            }
        }
    }

    res
}

struct PeriodCheck {
    p: usize,
    // Each constraint: (idx_a, idx_b, exp_vig_std, exp_beau_std, exp_vig_kry, exp_beau_kry)
    pairs: Vec<(usize, usize, u8, u8, u8, u8)>,
}

fn build_period_checks(ptables: &PolyTables, max_p: usize) -> Vec<PeriodCheck> {
    let inv_kry = &ptables.alpha_inv[1];
    let mut checks = Vec::with_capacity(max_p);
    for p in 1..=max_p {
        let mut first_in_cls = [255usize; 16];
        let mut pairs = Vec::new();
        for (idx, &(pos, ch_std)) in CRIBS.iter().enumerate() {
            let cls = pos % p;
            if first_in_cls[cls] == 255 {
                first_in_cls[cls] = idx;
            } else {
                let a = first_in_cls[cls];
                let b = idx;
                let pa_std = CRIBS[a].1;
                let pb_std = ch_std;
                let pa_kry = inv_kry[pa_std as usize];
                let pb_kry = inv_kry[pb_std as usize];

                // Vig/Var: inv[X[a]] - inv[X[b]] == inv[P[a]] - inv[P[b]] (mod 26)
                let exp_vig_std = (pa_std + 26 - pb_std) % 26;
                let exp_vig_kry = (pa_kry + 26 - pb_kry) % 26;
                // Beau: inv[X[a]] - inv[X[b]] == inv[P[b]] - inv[P[a]] (mod 26)
                let exp_beau_std = (pb_std + 26 - pa_std) % 26;
                let exp_beau_kry = (pb_kry + 26 - pa_kry) % 26;

                pairs.push((a, b, exp_vig_std, exp_beau_std, exp_vig_kry, exp_beau_kry));
            }
        }
        checks.push(PeriodCheck { p, pairs });
    }
    checks
}

fn compute_exact_crib_best_for_period(
    x_idx: &[u8; 24],
    p_idx: &[u8; 24],
    p: usize,
    is_beau: bool,
) -> u8 {
    let mut total = 0u8;
    for cls in 0..p {
        let mut counts = [0u8; 26];
        let mut best_c = 0u8;
        for i in 0..24 {
            if CRIBS[i].0 % p == cls {
                let k = if is_beau {
                    (x_idx[i] + p_idx[i]) % 26
                } else {
                    (x_idx[i] + 26 - p_idx[i]) % 26
                };
                counts[k as usize] += 1;
                if counts[k as usize] > best_c {
                    best_c = counts[k as usize];
                }
            }
        }
        total += best_c;
    }
    total
}

fn reconstruct_inner_key_and_pt(
    y: &[u8; N],
    trans: &Transposition,
    p: usize,
    inner_a_id: usize,
    is_beau: bool,
    ptables: &PolyTables,
) -> (String, [u8; N]) {
    let mut x = [0u8; N];
    for i in 0..N {
        x[i] = y[trans.src_full[i] as usize];
    }
    let inv = &ptables.alpha_inv[inner_a_id];
    let alpha = &ptables.alpha_chars[inner_a_id];
    let mut key = vec![0u8; p];
    for &(pos, pt_ch) in &CRIBS {
        let xi = inv[x[pos] as usize];
        let pi = inv[pt_ch as usize];
        let k = if is_beau {
            (xi + pi) % 26
        } else {
            (xi + 26 - pi) % 26
        };
        key[pos % p] = k;
    }
    let inner_mode6 = inner_a_id * 3 + if is_beau { 1 } else { 0 };
    let pt = apply_poly(&x, &ptables.dec_lut[inner_mode6], &key);
    let key_str: String = key.iter().map(|&k| (alpha[k as usize] + b'A') as char).collect();
    (key_str, pt)
}

// ============================================================================
// Synthetic Self-Tests (Part A & Part B)
// ============================================================================
fn build_synthetic_pt() -> [u8; N] {
    let mut pt = str_to_arr97(K3_BENCH_97);
    for &(pos, ch) in &CRIBS {
        pt[pos] = ch;
    }
    // Replace J with I
    for c in pt.iter_mut() {
        if *c == b'J' - b'A' {
            *c = b'I' - b'A';
        }
    }
    // Fix any doubled even digram outside cribs
    let mut is_crib = [false; N];
    for &(pos, _) in &CRIBS {
        is_crib[pos] = true;
    }
    let mut i = 0;
    while i + 1 < N {
        if pt[i] == pt[i + 1] {
            if !is_crib[i + 1] {
                pt[i + 1] = b'X' - b'A';
            } else if !is_crib[i] {
                pt[i] = b'X' - b'A';
            }
        }
        i += 2;
    }
    pt
}

fn run_selftest_a(ptables: &PolyTables, lm: &LangModel) -> bool {
    let pt = build_synthetic_pt();
    let (grid, pos) = build_grid_from_keyword("KRYPTOS", b'J' - b'A');
    let mid_true = playfair_encrypt(&pt, &grid, &pos, 0);
    let key = ptables.encode_word("PALIMPSEST", 0);
    let ct = apply_poly(&mid_true, &ptables.enc_lut[0], &key);

    // Peel outer Vig("PALIMPSEST")
    let mut mid = [0u8; N];
    let mask = peel_outer(&ct, &ptables.dec_lut[0], &key, &mut mid);
    let uniq = mask.count_ones();
    let missing_mask = ((1u32 << 26) - 1) & !mask;
    let pf_ok = uniq <= 25 && check_playfair_filter(&mid, 0, missing_mask);
    let omitted = pick_omitted_from_missing(missing_mask);

    let mut rng = Rng::new(0x123456789ABCDEF0);
    let (best_crib, best_tri, best_ioc, rec_pt) =
        playfair_deep_sa(&mid, 0, omitted, lm, 12, 60_000, &mut rng);

    let true_tri = lm.score_trigrams(&pt);
    let exact_match = rec_pt == pt;
    let char_acc = pt.iter().zip(rec_pt.iter()).filter(|(a, b)| a == b).count();
    let passed = pf_ok && best_crib == 24 && best_tri > true_tri - 30.0 && char_acc >= 80;
    println!(
        "[Self-Test A: Playfair(KRYPTOS) -> Vig(PALIMPSEST)] uniq={} pf_filter={} crib={}/24 char_acc={}/97 tri_ll={:.1} (true={:.1}) ioc={:.4} exact_pt={} => {}",
        uniq, pf_ok, best_crib, char_acc, best_tri, true_tri, best_ioc, exact_match, if passed { "PASS" } else { "FAIL" }
    );
    println!("  True PT: {}", bytes_to_string(&pt));
    println!("  Rec  PT: {}", bytes_to_string(&rec_pt));
    passed
}

fn run_selftest_b(
    ptables: &PolyTables,
    lm: &LangModel,
    transpositions: &[Transposition],
    period_checks: &[PeriodCheck],
) -> bool {
    let pt = build_synthetic_pt();
    // Encrypt: PT --[Vig("BERLIN")]--> X --[Col(5, [2,0,4,1,3])]--> Y --[Vig("ABSCISSA")]--> CT
    let inner_key = ptables.encode_word("BERLIN", 0);
    let x = apply_poly(&pt, &ptables.enc_lut[0], &inner_key);

    let col_src = columnar_enc_perm(&[2, 0, 4, 1, 3]);
    let mut y = [0u8; N];
    for in_idx in 0..N {
        y[col_src[in_idx] as usize] = x[in_idx];
    }

    let outer_key = ptables.encode_word("ABSCISSA", 0);
    let ct = apply_poly(&y, &ptables.enc_lut[0], &outer_key);

    // Run Part B analytical detector on peeled CT with outer "ABSCISSA" (STD-Vig)
    let mut y_peeled = [0u8; N];
    peel_outer(&ct, &ptables.dec_lut[0], &outer_key, &mut y_peeled);
    let mut found = false;
    let mut rec_key = String::new();
    let mut rec_trans = String::new();
    let mut rec_pt = [0u8; N];

    for t in transpositions {
        let mut xs = [0u8; 24];
        for k in 0..24 {
            xs[k] = y_peeled[t.src_crib[k] as usize];
        }
        for pc in period_checks {
            let mut ok_vig = true;
            for &(a, b, exp_vs, _, _, _) in &pc.pairs {
                if (xs[a] + 26 - xs[b]) % 26 != exp_vs {
                    ok_vig = false;
                    break;
                }
            }
            if ok_vig {
                let (kstr, rpt) = reconstruct_inner_key_and_pt(&y_peeled, t, pc.p, 0, false, ptables);
                if kstr == "BERLIN" && rpt == pt {
                    found = true;
                    rec_key = kstr;
                    rec_trans = t.name.clone();
                    rec_pt = rpt;
                    break;
                }
            }
        }
        if found {
            break;
        }
    }
    let tri = lm.score_trigrams(&rec_pt);
    let ioc = calc_ioc(&rec_pt);
    println!(
        "[Self-Test B: Vig(BERLIN) -> Col5(20413) -> Vig(ABSCISSA)] found={} trans={} inner_key={} tri_ll={:.1} ioc={:.4} => {}",
        found, rec_trans, rec_key, tri, ioc, if found { "PASS" } else { "FAIL" }
    );
    found
}

// ============================================================================
// Main
// ============================================================================
struct WordEntry {
    word: String,
    key_std: Vec<u8>,
    key_kry: Vec<u8>,
}

#[derive(Clone)]
struct PfSurvivor {
    word_idx: usize,
    mode6: usize,
    offset: usize,
    omitted: u8,
}

#[derive(Clone)]
struct FsSurvivor {
    word_idx: usize,
    mode6: usize,
    offset: usize,
    tl_alpha: usize,
    omitted: u8,
}

#[allow(dead_code)]
#[derive(Clone)]
struct PartAResult {
    kind: &'static str,
    word: String,
    mode6: usize,
    offset: usize,
    tl_alpha: usize,
    crib: u8,
    tri_ll: f32,
    ioc: f64,
    pt: String,
}

#[allow(dead_code)]
#[derive(Clone)]
struct PartBHit {
    word: String,
    outer_mode6: usize,
    trans_name: String,
    p: usize,
    inner_alpha: usize,
    is_beau: bool,
    inner_key: String,
    crib: u8,
    tri_ll: f32,
    ioc: f64,
    pt: String,
}

fn main() {
    let t_total = Instant::now();
    println!("=== Experiment H74: 169k Dict Outer Layer x (Playfair / Four-Square) & 3-Stage Sandwich ===");

    let k4_ct = str_to_arr97(K4_CT_STR);
    let ptables = Arc::new(PolyTables::new());
    let lm = Arc::new(LangModel::new());

    // Load wordlist
    let wl_path = "data/enable1_4_16.txt";
    let raw = fs::read_to_string(wl_path).expect("Failed to read enable1_4_16.txt");
    let words: Vec<WordEntry> = raw
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|w| WordEntry {
            word: w.to_string(),
            key_std: ptables.encode_word(w, 0),
            key_kry: ptables.encode_word(w, 1),
        })
        .collect();
    let n_words = words.len();
    let words = Arc::new(words);
    println!("Loaded {} dictionary words from {}", n_words, wl_path);

    let transpositions = Arc::new(build_transpositions());
    let period_checks = Arc::new(build_period_checks(&ptables, 12));
    println!(
        "Built {} unique transpositions (Col w=2..5 fwd/inv + K3 98/99/100 rotations) and {} inner period checks (p=1..=12)",
        transpositions.len(),
        period_checks.len()
    );

    // ------------------------------------------------------------------------
    // Synthetic Self-Tests
    // ------------------------------------------------------------------------
    println!("\n--- Synthetic Self-Tests ---");
    let ok_a = run_selftest_a(&ptables, &lm);
    let ok_b = run_selftest_b(&ptables, &lm, &transpositions, &period_checks);
    assert!(ok_a && ok_b, "Self-tests failed!");

    // ------------------------------------------------------------------------
    // Part A: 169,426 Dict x 6 Modes -> Playfair & Four-Square Filter + SA
    // ------------------------------------------------------------------------
    println!("\n--- Part A: 169k Dict Outer Layer -> 5x5 Playfair & Four-Square ---");
    let t_a = Instant::now();

    // Precompute TL=BR pos tables for all 26 possible omitted letters x 2 alphabets
    let mut tl_grids = [[[0u8; 25]; 26]; 2];
    let mut tl_poses = [[[25u8; 26]; 26]; 2];
    for a_id in 0..2 {
        for om in 0..26u8 {
            let (g, p) = build_alpha25_grid(&ptables.alpha_chars[a_id], om);
            tl_grids[a_id][om as usize] = g;
            tl_poses[a_id][om as usize] = p;
        }
    }
    let tl_grids = Arc::new(tl_grids);
    let tl_poses = Arc::new(tl_poses);

    // Phase A1: 16-thread filter sweep over all 169,426 x 6 = 1,016,556 outer layers
    let chunk_size = (n_words + NUM_THREADS - 1) / NUM_THREADS;
    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * chunk_size;
        let end = (start + chunk_size).min(n_words);
        let words_c = Arc::clone(&words);
        let ptables_c = Arc::clone(&ptables);
        let tl_poses_c = Arc::clone(&tl_poses);
        handles.push(thread::spawn(move || {
            let mut cnt_le25 = 0u64;
            let mut pf_surv: Vec<PfSurvivor> = Vec::new();
            let mut fs_surv: Vec<FsSurvivor> = Vec::new();
            let mut mid = [0u8; N];
            for wi in start..end {
                let we = &words_c[wi];
                for mode6 in 0..6 {
                    let key = if mode6 < 3 { &we.key_std } else { &we.key_kry };
                    let mask = peel_outer(&k4_ct, &ptables_c.dec_lut[mode6], key, &mut mid);
                    if mask.count_ones() <= 25 {
                        cnt_le25 += 1;
                        let missing_mask = ((1u32 << 26) - 1) & !mask;
                        let omitted = pick_omitted_from_missing(missing_mask);
                        for offset in 0..2 {
                            if check_playfair_filter(&mid, offset, missing_mask) {
                                pf_surv.push(PfSurvivor { word_idx: wi, mode6, offset, omitted });
                            }
                            for tl_a in 0..2 {
                                if check_foursquare_exact(&mid, &tl_poses_c[tl_a][omitted as usize], offset, missing_mask) {
                                    fs_surv.push(FsSurvivor { word_idx: wi, mode6, offset, tl_alpha: tl_a, omitted });
                                }
                            }
                        }
                    }
                }
            }
            (cnt_le25, pf_surv, fs_surv)
        }));
    }

    let mut total_le25 = 0u64;
    let mut all_pf_surv: Vec<PfSurvivor> = Vec::new();
    let mut all_fs_surv: Vec<FsSurvivor> = Vec::new();
    for h in handles {
        let (c25, pf, fs) = h.join().unwrap();
        total_le25 += c25;
        all_pf_surv.extend(pf);
        all_fs_surv.extend(fs);
    }
    let total_outer_a = (n_words as u64) * 6;
    println!(
        "Phase A1 Filter ({:.2}s): outer_layers={}, <=25_unique={} ({:.2}%), Playfair_surv={}, FourSquare_surv={}",
        t_a.elapsed().as_secs_f64(),
        total_outer_a,
        total_le25,
        100.0 * (total_le25 as f64) / (total_outer_a as f64),
        all_pf_surv.len(),
        all_fs_surv.len()
    );

    // Phase A2: Playfair fast crib SA on all survivors -> Deep Trigram+Crib SA on top 128
    let t_a2 = Instant::now();
    let pf_surv_arc = Arc::new(all_pf_surv);
    let n_pf = pf_surv_arc.len();
    let pf_chunk = (n_pf + NUM_THREADS - 1) / NUM_THREADS;
    let mut pf_handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * pf_chunk;
        let end = (start + pf_chunk).min(n_pf);
        let surv_c = Arc::clone(&pf_surv_arc);
        let words_c = Arc::clone(&words);
        let ptables_c = Arc::clone(&ptables);
        pf_handles.push(thread::spawn(move || {
            let mut rng = Rng::new(0xA200_0000 + (tid as u64) * 0x9E3779B9);
            let mut scored: Vec<(u8, usize)> = Vec::with_capacity(end.saturating_sub(start));
            let mut mid = [0u8; N];
            let fast_steps = if n_pf > 40_000 { 800 } else { 2_000 };
            for i in start..end {
                let s = &surv_c[i];
                let we = &words_c[s.word_idx];
                let key = if s.mode6 < 3 { &we.key_std } else { &we.key_kry };
                peel_outer(&k4_ct, &ptables_c.dec_lut[s.mode6], key, &mut mid);
                let (c_score, _) = playfair_fast_crib_sa(&mid, s.offset, s.omitted, fast_steps, &mut rng);
                scored.push((c_score, i));
            }
            scored
        }));
    }
    let mut pf_scored: Vec<(u8, usize)> = Vec::with_capacity(n_pf);
    for h in pf_handles {
        pf_scored.extend(h.join().unwrap());
    }
    pf_scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let top_pf_n = pf_scored.len().min(128);
    let top_pf_indices: Arc<Vec<usize>> = Arc::new(pf_scored[..top_pf_n].iter().map(|x| x.1).collect());

    let mut pf_deep_handles = Vec::with_capacity(NUM_THREADS);
    let deep_chunk = (top_pf_n + NUM_THREADS - 1) / NUM_THREADS;
    for tid in 0..NUM_THREADS {
        let start = tid * deep_chunk;
        let end = (start + deep_chunk).min(top_pf_n);
        let idxs_c = Arc::clone(&top_pf_indices);
        let surv_c = Arc::clone(&pf_surv_arc);
        let words_c = Arc::clone(&words);
        let ptables_c = Arc::clone(&ptables);
        let lm_c = Arc::clone(&lm);
        pf_deep_handles.push(thread::spawn(move || {
            let mut rng = Rng::new(0xA2D0_0000 + (tid as u64) * 0x517CC1B7);
            let mut res: Vec<PartAResult> = Vec::new();
            let mut mid = [0u8; N];
            for idx_pos in start..end {
                let s = &surv_c[idxs_c[idx_pos]];
                let we = &words_c[s.word_idx];
                let key = if s.mode6 < 3 { &we.key_std } else { &we.key_kry };
                peel_outer(&k4_ct, &ptables_c.dec_lut[s.mode6], key, &mut mid);
                let (crib, tri_ll, ioc, pt) =
                    playfair_deep_sa(&mid, s.offset, s.omitted, &lm_c, 6, 25_000, &mut rng);
                res.push(PartAResult {
                    kind: "Playfair",
                    word: we.word.clone(),
                    mode6: s.mode6,
                    offset: s.offset,
                    tl_alpha: 0,
                    crib,
                    tri_ll,
                    ioc,
                    pt: bytes_to_string(&pt),
                });
            }
            res
        }));
    }
    let mut pf_results: Vec<PartAResult> = Vec::new();
    for h in pf_deep_handles {
        pf_results.extend(h.join().unwrap());
    }
    pf_results.sort_by(|a, b| {
        b.crib.cmp(&a.crib).then_with(|| b.tri_ll.partial_cmp(&a.tri_ll).unwrap())
    });
    println!(
        "Phase A2 Playfair SA ({:.2}s): screened={}, deep_SA={}",
        t_a2.elapsed().as_secs_f64(),
        n_pf,
        top_pf_n
    );
    for (rank, r) in pf_results.iter().take(5).enumerate() {
        println!(
            "  PF#{}: word={} mode={} off={} crib={}/24 tri_ll={:.1} ioc={:.4} pt={}",
            rank + 1, r.word, MODE6_NAMES[r.mode6], r.offset, r.crib, r.tri_ll, r.ioc, r.pt
        );
    }

    // Phase A3: Four-Square pinned SA on all survivors (up to 2500)
    let t_a3 = Instant::now();
    let fs_surv_arc = Arc::new(all_fs_surv);
    let n_fs = fs_surv_arc.len();
    let run_fs = n_fs.min(2500);
    let fs_chunk = (run_fs + NUM_THREADS - 1) / NUM_THREADS;
    let mut fs_handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * fs_chunk;
        let end = (start + fs_chunk).min(run_fs);
        let surv_c = Arc::clone(&fs_surv_arc);
        let words_c = Arc::clone(&words);
        let ptables_c = Arc::clone(&ptables);
        let lm_c = Arc::clone(&lm);
        let tl_grids_c = Arc::clone(&tl_grids);
        let tl_poses_c = Arc::clone(&tl_poses);
        fs_handles.push(thread::spawn(move || {
            let mut rng = Rng::new(0xA300_0000 + (tid as u64) * 0xBF58476D);
            let mut res: Vec<PartAResult> = Vec::new();
            let mut mid = [0u8; N];
            for i in start..end {
                let s = &surv_c[i];
                let we = &words_c[s.word_idx];
                let key = if s.mode6 < 3 { &we.key_std } else { &we.key_kry };
                let mask = peel_outer(&k4_ct, &ptables_c.dec_lut[s.mode6], key, &mut mid);
                let missing_mask = ((1u32 << 26) - 1) & !mask;
                let (crib, tri_ll, ioc, pt) = foursquare_pinned_sa(
                    &mid,
                    &tl_grids_c[s.tl_alpha][s.omitted as usize],
                    &tl_poses_c[s.tl_alpha][s.omitted as usize],
                    s.offset,
                    s.omitted,
                    missing_mask,
                    &lm_c,
                    2,
                    15_000,
                    &mut rng,
                );
                res.push(PartAResult {
                    kind: "FourSquare",
                    word: we.word.clone(),
                    mode6: s.mode6,
                    offset: s.offset,
                    tl_alpha: s.tl_alpha,
                    crib,
                    tri_ll,
                    ioc,
                    pt: bytes_to_string(&pt),
                });
            }
            res
        }));
    }
    let mut fs_results: Vec<PartAResult> = Vec::new();
    for h in fs_handles {
        fs_results.extend(h.join().unwrap());
    }
    fs_results.sort_by(|a, b| {
        b.crib.cmp(&a.crib).then_with(|| b.tri_ll.partial_cmp(&a.tri_ll).unwrap())
    });
    println!(
        "Phase A3 Four-Square SA ({:.2}s): total_surv={}, deep_SA={}",
        t_a3.elapsed().as_secs_f64(),
        n_fs,
        run_fs
    );
    for (rank, r) in fs_results.iter().take(5).enumerate() {
        let tl_name = if r.tl_alpha == 0 { "STD" } else { "KRY" };
        println!(
            "  FS#{}: word={} mode={} off={} TL={} crib={}/24 tri_ll={:.1} ioc={:.4} pt={}",
            rank + 1, r.word, MODE6_NAMES[r.mode6], r.offset, tl_name, r.crib, r.tri_ll, r.ioc, r.pt
        );
    }

    // ------------------------------------------------------------------------
    // Part B: 3-Stage Sandwich: DictPoly(169k x 6) -> Trans(~400) -> InnerPoly(p=1..12 x 6)
    // ------------------------------------------------------------------------
    println!("\n--- Part B: 3-Stage Sandwich [DictPoly(169k x 6) -> Trans -> InnerPoly(p=1..12)] ---");
    let t_b = Instant::now();

    let mut crib_p_std = [0u8; 24];
    let mut crib_p_kry = [0u8; 24];
    for i in 0..24 {
        crib_p_std[i] = CRIBS[i].1;
        crib_p_kry[i] = ptables.alpha_inv[1][CRIBS[i].1 as usize];
    }

    let mut b_handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * chunk_size;
        let end = (start + chunk_size).min(n_words);
        let words_c = Arc::clone(&words);
        let ptables_c = Arc::clone(&ptables);
        let trans_c = Arc::clone(&transpositions);
        let pchecks_c = Arc::clone(&period_checks);
        let lm_c = Arc::clone(&lm);
        b_handles.push(thread::spawn(move || {
            let mut exact_hits: Vec<PartBHit> = Vec::new();
            let mut best_near_crib = 0u8;
            let mut best_near_info = String::new();
            let mut y_std = [0u8; N];
            let mut y_kry = [0u8; N];
            let inv_kry = &ptables_c.alpha_inv[1];

            // Flatten first pairs for ultra-fast inner loop
            let mut xs = [0u8; 24];
            let mut xk = [0u8; 24];

            for wi in start..end {
                let we = &words_c[wi];
                for outer_mode6 in 0..6 {
                    let key = if outer_mode6 < 3 { &we.key_std } else { &we.key_kry };
                    peel_outer(&k4_ct, &ptables_c.dec_lut[outer_mode6], key, &mut y_std);
                    for i in 0..N {
                        y_kry[i] = unsafe { *inv_kry.get_unchecked(y_std[i] as usize) };
                    }

                    for t in trans_c.iter() {
                        for k in 0..24 {
                            let idx = unsafe { *t.src_crib.get_unchecked(k) as usize };
                            xs[k] = unsafe { *y_std.get_unchecked(idx) };
                            xk[k] = unsafe { *y_kry.get_unchecked(idx) };
                        }

                        for pc in pchecks_c.iter() {
                            let pairs = &pc.pairs;
                            let (a0, b0, evs0, ebs0, evk0, ebk0) = unsafe { *pairs.get_unchecked(0) };

                            // STD check
                            let d0s = (xs[a0] + 26 - xs[b0]) % 26;
                            if d0s == evs0 {
                                let mut matched = 1usize;
                                for &(a, b, evs, _, _, _) in &pairs[1..] {
                                    if (xs[a] + 26 - xs[b]) % 26 == evs {
                                        matched += 1;
                                    } else {
                                        break;
                                    }
                                }
                                if matched == pairs.len() {
                                    let (kstr, pt) = reconstruct_inner_key_and_pt(&y_std, t, pc.p, 0, false, &ptables_c);
                                    exact_hits.push(PartBHit {
                                        word: we.word.clone(),
                                        outer_mode6,
                                        trans_name: t.name.clone(),
                                        p: pc.p,
                                        inner_alpha: 0,
                                        is_beau: false,
                                        inner_key: kstr,
                                        crib: 24,
                                        tri_ll: lm_c.score_trigrams(&pt),
                                        ioc: calc_ioc(&pt),
                                        pt: bytes_to_string(&pt),
                                    });
                                } else if matched >= 5 {
                                    let cb = compute_exact_crib_best_for_period(&xs, &crib_p_std, pc.p, false);
                                    if cb > best_near_crib {
                                        best_near_crib = cb;
                                        best_near_info = format!(
                                            "word={} outer={} trans={} p={} inner=STD-Vig/Var",
                                            we.word, MODE6_NAMES[outer_mode6], t.name, pc.p
                                        );
                                    }
                                }
                            }
                            if d0s == ebs0 {
                                let mut matched = 1usize;
                                for &(a, b, _, ebs, _, _) in &pairs[1..] {
                                    if (xs[a] + 26 - xs[b]) % 26 == ebs {
                                        matched += 1;
                                    } else {
                                        break;
                                    }
                                }
                                if matched == pairs.len() {
                                    let (kstr, pt) = reconstruct_inner_key_and_pt(&y_std, t, pc.p, 0, true, &ptables_c);
                                    exact_hits.push(PartBHit {
                                        word: we.word.clone(),
                                        outer_mode6,
                                        trans_name: t.name.clone(),
                                        p: pc.p,
                                        inner_alpha: 0,
                                        is_beau: true,
                                        inner_key: kstr,
                                        crib: 24,
                                        tri_ll: lm_c.score_trigrams(&pt),
                                        ioc: calc_ioc(&pt),
                                        pt: bytes_to_string(&pt),
                                    });
                                } else if matched >= 5 {
                                    let cb = compute_exact_crib_best_for_period(&xs, &crib_p_std, pc.p, true);
                                    if cb > best_near_crib {
                                        best_near_crib = cb;
                                        best_near_info = format!(
                                            "word={} outer={} trans={} p={} inner=STD-Beau",
                                            we.word, MODE6_NAMES[outer_mode6], t.name, pc.p
                                        );
                                    }
                                }
                            }

                            // KRYPTOS check
                            let d0k = (xk[a0] + 26 - xk[b0]) % 26;
                            if d0k == evk0 {
                                let mut matched = 1usize;
                                for &(a, b, _, _, evk, _) in &pairs[1..] {
                                    if (xk[a] + 26 - xk[b]) % 26 == evk {
                                        matched += 1;
                                    } else {
                                        break;
                                    }
                                }
                                if matched == pairs.len() {
                                    let (kstr, pt) = reconstruct_inner_key_and_pt(&y_std, t, pc.p, 1, false, &ptables_c);
                                    exact_hits.push(PartBHit {
                                        word: we.word.clone(),
                                        outer_mode6,
                                        trans_name: t.name.clone(),
                                        p: pc.p,
                                        inner_alpha: 1,
                                        is_beau: false,
                                        inner_key: kstr,
                                        crib: 24,
                                        tri_ll: lm_c.score_trigrams(&pt),
                                        ioc: calc_ioc(&pt),
                                        pt: bytes_to_string(&pt),
                                    });
                                } else if matched >= 5 {
                                    let cb = compute_exact_crib_best_for_period(&xk, &crib_p_kry, pc.p, false);
                                    if cb > best_near_crib {
                                        best_near_crib = cb;
                                        best_near_info = format!(
                                            "word={} outer={} trans={} p={} inner=KRY-Vig/Var",
                                            we.word, MODE6_NAMES[outer_mode6], t.name, pc.p
                                        );
                                    }
                                }
                            }
                            if d0k == ebk0 {
                                let mut matched = 1usize;
                                for &(a, b, _, _, _, ebk) in &pairs[1..] {
                                    if (xk[a] + 26 - xk[b]) % 26 == ebk {
                                        matched += 1;
                                    } else {
                                        break;
                                    }
                                }
                                if matched == pairs.len() {
                                    let (kstr, pt) = reconstruct_inner_key_and_pt(&y_std, t, pc.p, 1, true, &ptables_c);
                                    exact_hits.push(PartBHit {
                                        word: we.word.clone(),
                                        outer_mode6,
                                        trans_name: t.name.clone(),
                                        p: pc.p,
                                        inner_alpha: 1,
                                        is_beau: true,
                                        inner_key: kstr,
                                        crib: 24,
                                        tri_ll: lm_c.score_trigrams(&pt),
                                        ioc: calc_ioc(&pt),
                                        pt: bytes_to_string(&pt),
                                    });
                                } else if matched >= 5 {
                                    let cb = compute_exact_crib_best_for_period(&xk, &crib_p_kry, pc.p, true);
                                    if cb > best_near_crib {
                                        best_near_crib = cb;
                                        best_near_info = format!(
                                            "word={} outer={} trans={} p={} inner=KRY-Beau",
                                            we.word, MODE6_NAMES[outer_mode6], t.name, pc.p
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (exact_hits, best_near_crib, best_near_info)
        }));
    }

    let mut all_b_hits: Vec<PartBHit> = Vec::new();
    let mut global_near_crib = 0u8;
    let mut global_near_info = String::new();
    for h in b_handles {
        let (hits, nc, ni) = h.join().unwrap();
        all_b_hits.extend(hits);
        if nc > global_near_crib {
            global_near_crib = nc;
            global_near_info = ni;
        }
    }

    let n_trans = transpositions.len() as u64;
    let total_b_pairs = (n_words as u64) * 6 * n_trans;
    // 12 periods x 6 inner modes (Vig, Var, Beau x STD, KRY)
    let total_b_configs = total_b_pairs * 12 * 6;
    println!(
        "Part B Done ({:.2}s): outer_x_trans={} ({} words x 6 modes x {} trans), inner_configs={} (p=1..12 x 6 modes)",
        t_b.elapsed().as_secs_f64(),
        total_b_pairs,
        n_words,
        n_trans,
        total_b_configs
    );
    println!("  Exact 24/24 hits: {}", all_b_hits.len());
    for (i, hit) in all_b_hits.iter().take(10).enumerate() {
        let ia = if hit.inner_alpha == 0 { "STD" } else { "KRY" };
        let im = if hit.is_beau { "Beau" } else { "Vig/Var" };
        println!(
            "  HIT#{}: word={} outer={} trans={} p={} inner={}-{} key={} tri_ll={:.1} ioc={:.4} pt={}",
            i + 1, hit.word, MODE6_NAMES[hit.outer_mode6], hit.trans_name, hit.p, ia, im, hit.inner_key, hit.tri_ll, hit.ioc, hit.pt
        );
    }
    println!(
        "  Best near-miss (5+ prefix pairs): crib={}/24 ({})",
        global_near_crib, global_near_info
    );

    println!("\n=== Total Runtime: {:.2}s ===", t_total.elapsed().as_secs_f64());
}
