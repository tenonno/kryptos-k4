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

// Complete crib digrams for offset 0 (11 digrams) and offset 1 (11 digrams)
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

// All 13 digram start positions touching any crib for offset 0 and offset 1
// Format: (pos, p0_opt (255=none), p1_opt (255=none))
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

// Letters NOT in cribs (13 letters): D, F, G, J, M, P, Q, U, V, W, X, Y, Z
const NON_CRIB_LETTERS: [u8; 13] = [
    b'J' - b'A',
    b'Q' - b'A',
    b'X' - b'A',
    b'Z' - b'A',
    b'D' - b'A',
    b'F' - b'A',
    b'G' - b'A',
    b'M' - b'A',
    b'P' - b'A',
    b'U' - b'A',
    b'V' - b'A',
    b'W' - b'A',
    b'Y' - b'A',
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
    tri_logp: Vec<f32>, // indexed by (a << 10) | (b << 5) | c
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
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline(always)]
    fn gen_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    #[inline(always)]
    fn gen_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
}

fn str_to_ids(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b - b'A').collect()
}

fn ids_to_string(ids: &[u8]) -> String {
    ids.iter().map(|&c| (c + b'A') as char).collect()
}

fn compute_ioc(text: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    for &c in text {
        cnt[c as usize] += 1;
    }
    let num: u32 = cnt.iter().map(|&v| v * v.saturating_sub(1)).sum();
    (num as f64) / ((N * (N - 1)) as f64)
}

#[inline(always)]
fn count_cribs(pt: &[u8; N]) -> u8 {
    let mut m = 0u8;
    for &(pos, ch) in &CRIBS {
        if pt[pos] == ch {
            m += 1;
        }
    }
    m
}

// 6 outer modes: (alpha_id 0=STD, 1=KRY) x (mode 0=Vig, 1=Beau, 2=Var)
const MODE_NAMES: [&str; 6] = [
    "STD-Vig", "STD-Beau", "STD-Var", "KRY-Vig", "KRY-Beau", "KRY-Var",
];

struct OuterTables {
    // dec_lut[mode6][ct_char][key_idx] -> mid_char
    dec_lut: [[[u8; 26]; 26]; 6],
    alpha_chars: [[u8; 26]; 2],
}

impl OuterTables {
    fn new() -> Self {
        let std_a = str_to_ids(STD_ALPHA_STR);
        let kry_a = str_to_ids(KRYPTOS_ALPHA_STR);
        let alphas = [&std_a, &kry_a];
        let mut dec_lut = [[[0u8; 26]; 26]; 6];
        let mut alpha_chars = [[0u8; 26]; 2];

        for a_id in 0..2 {
            let alpha = alphas[a_id];
            let mut inv = [0usize; 26];
            for i in 0..26 {
                alpha_chars[a_id][i] = alpha[i];
                inv[alpha[i] as usize] = i;
            }
            for c in 0..26 {
                let ci = inv[c];
                for k in 0..26 {
                    // Vig: (ci - k) mod 26
                    dec_lut[a_id * 3 + 0][c][k] = alpha[(ci + 26 - k) % 26];
                    // Beau: (k - ci) mod 26
                    dec_lut[a_id * 3 + 1][c][k] = alpha[(k + 26 - ci) % 26];
                    // Var: (ci + k) mod 26
                    dec_lut[a_id * 3 + 2][c][k] = alpha[(ci + k) % 26];
                }
            }
        }
        Self { dec_lut, alpha_chars }
    }

    fn key_to_string(&self, mode6: usize, key: &[u8]) -> String {
        let a_id = mode6 / 3;
        key.iter()
            .map(|&k| (self.alpha_chars[a_id][k as usize] + b'A') as char)
            .collect()
    }
}

#[inline(always)]
fn peel_outer(ct: &[u8; N], lut: &[[u8; 26]; 26], key: &[u8], mid: &mut [u8; N]) -> u32 {
    let p = key.len();
    let mut mask = 0u32;
    for i in 0..N {
        let c = lut[ct[i] as usize][key[i % p] as usize];
        mid[i] = c;
        mask |= 1u32 << c;
    }
    mask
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
// Playfair 5x5 helpers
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
    merge_pos: u8,
    pt: &mut [u8; N],
) -> (u8, u8) {
    // Returns (omitted_hits, doubled_ct_pairs)
    let mut omitted_hits = 0u8;
    let mut doubled = 0u8;
    if offset == 1 {
        pt[0] = mid[0];
        if pos[mid[0] as usize] == 25 {
            omitted_hits += 1;
        }
    } else {
        pt[N - 1] = mid[N - 1];
        if pos[mid[N - 1] as usize] == 25 {
            omitted_hits += 1;
        }
    }
    let mut i = offset;
    while i + 1 < N {
        let a = mid[i];
        let b = mid[i + 1];
        if a == b {
            doubled += 1;
        }
        let mut pa = pos[a as usize];
        let mut pb = pos[b as usize];
        if pa == 25 {
            omitted_hits += 1;
            pa = merge_pos;
        }
        if pb == 25 {
            omitted_hits += 1;
            pb = merge_pos;
        }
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
    (omitted_hits, doubled)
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

// ============================================================================
// Four-Square 5x5 helpers (TL = BR fixed STD or KRYPTOS, TR and BL keyed)
// ============================================================================
#[inline(always)]
fn foursquare_decrypt_full(
    mid: &[u8; N],
    tl_grid: &[u8; 25],
    tr_pos: &[u8; 26],
    bl_pos: &[u8; 26],
    offset: usize,
    merge_pos_tr: u8,
    merge_pos_bl: u8,
    pt: &mut [u8; N],
) -> u8 {
    let mut omitted_hits = 0u8;
    if offset == 1 {
        pt[0] = mid[0];
        if tr_pos[mid[0] as usize] == 25 {
            omitted_hits += 1;
        }
    } else {
        pt[N - 1] = mid[N - 1];
        if tr_pos[mid[N - 1] as usize] == 25 {
            omitted_hits += 1;
        }
    }
    let mut i = offset;
    while i + 1 < N {
        let mut pa = tr_pos[mid[i] as usize];
        let mut pb = bl_pos[mid[i + 1] as usize];
        if pa == 25 {
            omitted_hits += 1;
            pa = merge_pos_tr;
        }
        if pb == 25 {
            omitted_hits += 1;
            pb = merge_pos_bl;
        }
        let r0 = pa / 5;
        let c1 = pa % 5;
        let r1 = pb / 5;
        let c0 = pb % 5;
        pt[i] = tl_grid[(r0 * 5 + c0) as usize];
        pt[i + 1] = tl_grid[(r1 * 5 + c1) as usize];
        i += 2;
    }
    omitted_hits
}

// Exact necessary & sufficient check for Four-Square with fixed TL=BR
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

// ============================================================================
// Part A Necessary Filter Check (Playfair)
// ============================================================================
#[inline(always)]
fn check_playfair_filter(mid: &[u8; N], offset: usize, missing_mask: u32) -> bool {
    // 1. Zero doubled CT digrams across all 48 pairs
    let mut i = offset;
    while i + 1 < N {
        if mid[i] == mid[i + 1] {
            return false;
        }
        i += 2;
    }
    // 2. Crib digram checks: no fixed letter, no swap (a,b)->(b,a), bijection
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
        // No fixed-position letter in Playfair
        if p0 == c0 || p1 == c1 {
            return false;
        }
        // In 5x5 Playfair, (a,b) can NEVER encrypt to (b,a)
        if p0 == c1 && p1 == c0 {
            return false;
        }
        // All 11 crib PT digrams are distinct, so bijection <=> all CT digrams distinct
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

// ============================================================================
// Grid Mutation Helper (in-place + undo)
// ============================================================================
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
fn sample_grid_move(rng: &mut Rng) -> GridMove {
    let r = rng.gen_usize(100);
    if r < 82 {
        let a = rng.gen_usize(25);
        let mut b = rng.gen_usize(24);
        if b >= a {
            b += 1;
        }
        GridMove::SwapCells(a, b)
    } else if r < 91 {
        let r1 = rng.gen_usize(5);
        let mut r2 = rng.gen_usize(4);
        if r2 >= r1 {
            r2 += 1;
        }
        GridMove::SwapRows(r1, r2)
    } else {
        let c1 = rng.gen_usize(5);
        let mut c2 = rng.gen_usize(4);
        if c2 >= c1 {
            c2 += 1;
        }
        GridMove::SwapCols(c1, c2)
    }
}

// Fast Playfair crib-only SA for screening Part A survivors
fn fast_playfair_crib_sa(
    mid: &[u8; N],
    offset: usize,
    omitted: u8,
    steps: usize,
    rng: &mut Rng,
) -> u8 {
    let (mut grid, mut pos) = random_grid(omitted, rng);
    let mut cur = playfair_score_cribs_only(mid, &grid, &pos, offset) as f32;
    let mut best = cur as u8;

    let t0 = 1.6f32;
    let t1 = 0.08f32;
    let decay = (t1 / t0).powf(1.0 / (steps as f32));
    let mut temp = t0;

    for _ in 0..steps {
        let mv = sample_grid_move(rng);
        apply_grid_move(&mut grid, &mut pos, &mv);
        let ns = playfair_score_cribs_only(mid, &grid, &pos, offset) as f32;
        let diff = ns - cur;
        if diff >= 0.0 || rng.gen_f32() < (diff / temp).exp() {
            cur = ns;
            if ns as u8 > best {
                best = ns as u8;
                if best == 24 {
                    break;
                }
            }
        } else {
            apply_grid_move(&mut grid, &mut pos, &mv);
        }
        temp *= decay;
    }
    best
}

#[derive(Clone)]
struct Solution {
    label: String,
    cribs: u8,
    tri_ll: f32,
    ioc: f64,
    score: f32,
    pt: [u8; N],
    omitted_hits: u8,
}

impl Solution {
    fn empty() -> Self {
        Self {
            label: String::new(),
            cribs: 0,
            tri_ll: -9999.0,
            ioc: 0.0,
            score: -99999.0,
            pt: [0u8; N],
            omitted_hits: 99,
        }
    }
}

// Deep Playfair Trigram + Crib SA for promoted Part A survivors & Self-Test
fn deep_playfair_sa(
    mid: &[u8; N],
    offset: usize,
    omitted: u8,
    lm: &LangModel,
    restarts: usize,
    steps: usize,
    seed: u64,
    label: String,
) -> Solution {
    let mut rng = Rng::new(seed);
    let mut best = Solution::empty();
    let mut pt = [0u8; N];

    for _ in 0..restarts {
        let (mut grid, mut pos) = random_grid(omitted, &mut rng);
        let merge_pos = if pos[(b'I' - b'A') as usize] < 25 {
            pos[(b'I' - b'A') as usize]
        } else {
            0
        };
        let (oh, _) = playfair_decrypt_full(mid, &grid, &pos, offset, merge_pos, &mut pt);
        let mut cur_cribs = count_cribs(&pt);
        let mut cur_tri = lm.score_trigrams(&pt);
        let mut cur_score = 24.0 * (cur_cribs as f32) + cur_tri;

        if cur_score > best.score {
            best = Solution {
                label: label.clone(),
                cribs: cur_cribs,
                tri_ll: cur_tri,
                ioc: compute_ioc(&pt),
                score: cur_score,
                pt,
                omitted_hits: oh,
            };
        }

        let t0 = 18.0f32;
        let t1 = 0.25f32;
        let decay = (t1 / t0).powf(1.0 / (steps as f32));
        let mut temp = t0;

        for _ in 0..steps {
            let mv = sample_grid_move(&mut rng);
            apply_grid_move(&mut grid, &mut pos, &mv);
            let (oh2, _) = playfair_decrypt_full(mid, &grid, &pos, offset, merge_pos, &mut pt);
            let nc = count_cribs(&pt);
            let nt = lm.score_trigrams(&pt);
            let ns = 24.0 * (nc as f32) + nt;
            let diff = ns - cur_score;
            if diff >= 0.0 || rng.gen_f32() < (diff / temp).exp() {
                cur_cribs = nc;
                cur_tri = nt;
                cur_score = ns;
                if ns > best.score {
                    best = Solution {
                        label: label.clone(),
                        cribs: cur_cribs,
                        tri_ll: cur_tri,
                        ioc: compute_ioc(&pt),
                        score: cur_score,
                        pt,
                        omitted_hits: oh2,
                    };
                }
            } else {
                apply_grid_move(&mut grid, &mut pos, &mv);
            }
            temp *= decay;
        }
    }
    best
}

// Deep Four-Square Trigram + Crib SA for Part A exact Four-Square survivors
fn deep_foursquare_sa(
    mid: &[u8; N],
    tl_grid: &[u8; 25],
    offset: usize,
    omitted: u8,
    lm: &LangModel,
    restarts: usize,
    steps: usize,
    seed: u64,
    label: String,
) -> Solution {
    let mut rng = Rng::new(seed);
    let mut best = Solution::empty();
    let mut pt = [0u8; N];

    for _ in 0..restarts {
        let (mut tr_grid, mut tr_pos) = random_grid(omitted, &mut rng);
        let (mut bl_grid, mut bl_pos) = random_grid(omitted, &mut rng);
        let oh = foursquare_decrypt_full(mid, tl_grid, &tr_pos, &bl_pos, offset, 0, 0, &mut pt);
        let mut cur_cribs = count_cribs(&pt);
        let mut cur_tri = lm.score_trigrams(&pt);
        let mut cur_score = 24.0 * (cur_cribs as f32) + cur_tri;

        if cur_score > best.score {
            best = Solution {
                label: label.clone(),
                cribs: cur_cribs,
                tri_ll: cur_tri,
                ioc: compute_ioc(&pt),
                score: cur_score,
                pt,
                omitted_hits: oh,
            };
        }

        let t0 = 18.0f32;
        let t1 = 0.25f32;
        let decay = (t1 / t0).powf(1.0 / (steps as f32));
        let mut temp = t0;

        for _ in 0..steps {
            let which = rng.gen_usize(2);
            let mv = sample_grid_move(&mut rng);
            if which == 0 {
                apply_grid_move(&mut tr_grid, &mut tr_pos, &mv);
            } else {
                apply_grid_move(&mut bl_grid, &mut bl_pos, &mv);
            }
            let oh2 =
                foursquare_decrypt_full(mid, tl_grid, &tr_pos, &bl_pos, offset, 0, 0, &mut pt);
            let nc = count_cribs(&pt);
            let nt = lm.score_trigrams(&pt);
            let ns = 24.0 * (nc as f32) + nt;
            let diff = ns - cur_score;
            if diff >= 0.0 || rng.gen_f32() < (diff / temp).exp() {
                cur_cribs = nc;
                cur_tri = nt;
                cur_score = ns;
                if ns > best.score {
                    best = Solution {
                        label: label.clone(),
                        cribs: cur_cribs,
                        tri_ll: cur_tri,
                        ioc: compute_ioc(&pt),
                        score: cur_score,
                        pt,
                        omitted_hits: oh2,
                    };
                }
            } else if which == 0 {
                apply_grid_move(&mut tr_grid, &mut tr_pos, &mv);
            } else {
                apply_grid_move(&mut bl_grid, &mut bl_pos, &mv);
            }
            temp *= decay;
        }
    }
    best
}

// ============================================================================
// Part A: Exhaustive p = 2, 3, 4 Sweep
// ============================================================================
#[derive(Clone)]
struct PfSurvivor {
    mode6: usize,
    key_len: usize,
    key: [u8; 4],
    offset: usize,
    omitted: u8,
    fast_cribs: u8,
}

#[derive(Clone)]
struct FsSurvivor {
    mode6: usize,
    key_len: usize,
    key: [u8; 4],
    offset: usize,
    omitted: u8,
    tl_alpha_id: usize,
}

struct PartAStats {
    total_outer: u64,
    le25_count: u64,
    pf_filter_count: u64,
    fs_filter_count: u64,
    fast_sa_evals: u64,
    deep_sa_evals: u64,
    best_pf: Solution,
    best_fs: Solution,
    pf_survivors_by_p: [u64; 5],
    fs_survivors_by_p: [u64; 5],
}

fn run_part_a(
    ct: &[u8; N],
    tables: &Arc<OuterTables>,
    lm: &Arc<LangModel>,
    periods: &[usize],
    run_sa: bool,
) -> PartAStats {
    // Build all (mode6, p) tasks for parallel execution over outer key first-digits
    // For p=4, split across 26*6 = 156 chunks; for p=2,3 include in chunks
    #[derive(Clone, Copy)]
    struct Chunk {
        mode6: usize,
        p: usize,
        k0: u8,
    }
    let mut chunks = Vec::new();
    for &p in periods {
        for mode6 in 0..6 {
            for k0 in 0..26u8 {
                chunks.push(Chunk { mode6, p, k0 });
            }
        }
    }
    let chunks = Arc::new(chunks);
    let ct_copy = *ct;

    // Step 1: Exhaustive filter sweep across 16 threads
    let mut handles = Vec::new();
    for tid in 0..NUM_THREADS {
        let chunks = Arc::clone(&chunks);
        let tables = Arc::clone(tables);
        handles.push(thread::spawn(move || {
            let mut total_outer = 0u64;
            let mut le25_count = 0u64;
            let mut pf_filter_count = 0u64;
            let mut fs_filter_count = 0u64;
            let mut pf_by_p = [0u64; 5];
            let mut fs_by_p = [0u64; 5];
            let mut pf_unique_survs: Vec<PfSurvivor> = Vec::new();
            let mut fs_unique_survs: Vec<FsSurvivor> = Vec::new();
            let mut mid = [0u8; N];

            // Precompute TL grids for STD (0) and KRYPTOS (1) for all 26 omitted letters
            let mut tl_pos_cache = [[[25u8; 26]; 26]; 2];
            for a_id in 0..2 {
                for om in 0..26u8 {
                    let (_, pmap) = build_alpha25_grid(&tables.alpha_chars[a_id], om);
                    tl_pos_cache[a_id][om as usize] = pmap;
                }
            }

            let mut idx = tid;
            while idx < chunks.len() {
                let ch = chunks[idx];
                let lut = &tables.dec_lut[ch.mode6];
                // Var (mode%3==2) is identical to Vig (mode%3==0) with negated key;
                // we still count all 6 modes exactly, and only push unique (mode%3 != 2) to SA.
                let is_unique_mode = (ch.mode6 % 3) != 2;

                let mut process_key = |key_slice: &[u8], key4: [u8; 4]| {
                    total_outer += 1;
                    let mask = peel_outer(&ct_copy, lut, key_slice, &mut mid);
                    if mask.count_ones() <= 25 {
                        le25_count += 1;
                        let missing_mask = (!mask) & ((1u32 << 26) - 1);
                        let omitted = pick_omitted_from_missing(missing_mask);

                        for offset in 0..2 {
                            if check_playfair_filter(&mid, offset, missing_mask) {
                                pf_filter_count += 1;
                                pf_by_p[ch.p] += 1;
                                if is_unique_mode {
                                    pf_unique_survs.push(PfSurvivor {
                                        mode6: ch.mode6,
                                        key_len: ch.p,
                                        key: key4,
                                        offset,
                                        omitted,
                                        fast_cribs: 0,
                                    });
                                }
                            }
                            // Check exact Four-Square for TL=STD and TL=KRYPTOS
                            let tl_a = ch.mode6 / 3;
                            if check_foursquare_exact(
                                &mid,
                                &tl_pos_cache[tl_a][omitted as usize],
                                offset,
                                missing_mask,
                            ) {
                                fs_filter_count += 1;
                                fs_by_p[ch.p] += 1;
                                if is_unique_mode {
                                    fs_unique_survs.push(FsSurvivor {
                                        mode6: ch.mode6,
                                        key_len: ch.p,
                                        key: key4,
                                        offset,
                                        omitted,
                                        tl_alpha_id: tl_a,
                                    });
                                }
                            }
                        }
                    }
                };

                match ch.p {
                    2 => {
                        for k1 in 0..26u8 {
                            let k = [ch.k0, k1, 0, 0];
                            process_key(&k[..2], k);
                        }
                    }
                    3 => {
                        for k1 in 0..26u8 {
                            for k2 in 0..26u8 {
                                let k = [ch.k0, k1, k2, 0];
                                process_key(&k[..3], k);
                            }
                        }
                    }
                    4 => {
                        for k1 in 0..26u8 {
                            for k2 in 0..26u8 {
                                for k3 in 0..26u8 {
                                    let k = [ch.k0, k1, k2, k3];
                                    process_key(&k[..4], k);
                                }
                            }
                        }
                    }
                    _ => {}
                }

                idx += NUM_THREADS;
            }
            (
                total_outer,
                le25_count,
                pf_filter_count,
                fs_filter_count,
                pf_by_p,
                fs_by_p,
                pf_unique_survs,
                fs_unique_survs,
            )
        }));
    }

    let mut total_outer = 0u64;
    let mut le25_count = 0u64;
    let mut pf_filter_count = 0u64;
    let mut fs_filter_count = 0u64;
    let mut pf_by_p = [0u64; 5];
    let mut fs_by_p = [0u64; 5];
    let mut pf_survs: Vec<PfSurvivor> = Vec::new();
    let mut fs_survs: Vec<FsSurvivor> = Vec::new();

    for h in handles {
        let (to, le, pf, fs, pbp, fbp, pvec, fvec) = h.join().unwrap();
        total_outer += to;
        le25_count += le;
        pf_filter_count += pf;
        fs_filter_count += fs;
        for p in 0..5 {
            pf_by_p[p] += pbp[p];
            fs_by_p[p] += fbp[p];
        }
        pf_survs.extend(pvec);
        fs_survs.extend(fvec);
    }

    let mut fast_sa_evals = 0u64;
    let mut deep_sa_evals = 0u64;
    let mut best_pf = Solution::empty();
    let mut best_fs = Solution::empty();

    if !run_sa {
        return PartAStats {
            total_outer,
            le25_count,
            pf_filter_count,
            fs_filter_count,
            fast_sa_evals,
            deep_sa_evals,
            best_pf,
            best_fs,
            pf_survivors_by_p: pf_by_p,
            fs_survivors_by_p: fs_by_p,
        };
    }

    // Step 2: Fast Playfair crib-SA screening on EVERY unique Playfair survivor
    let pf_survs_arc = Arc::new(pf_survs);
    let fast_steps = 3000usize;
    let mut handles2 = Vec::new();
    for tid in 0..NUM_THREADS {
        let survs = Arc::clone(&pf_survs_arc);
        let tables = Arc::clone(tables);
        handles2.push(thread::spawn(move || {
            let mut rng = Rng::new(0x123456789ABCDEF0 ^ ((tid as u64 + 1) * 0x9E3779B97F4A7C15));
            let mut local_top: Vec<PfSurvivor> = Vec::new();
            let mut evals = 0u64;
            let mut mid = [0u8; N];
            let mut i = tid;
            while i < survs.len() {
                let mut s = survs[i].clone();
                peel_outer(
                    &ct_copy,
                    &tables.dec_lut[s.mode6],
                    &s.key[..s.key_len],
                    &mut mid,
                );
                let fc = fast_playfair_crib_sa(&mid, s.offset, s.omitted, fast_steps, &mut rng);
                evals += fast_steps as u64;
                s.fast_cribs = fc;
                if fc >= 15 {
                    local_top.push(s);
                }
                i += NUM_THREADS;
            }
            (evals, local_top)
        }));
    }

    let mut promoted_pf: Vec<PfSurvivor> = Vec::new();
    for h in handles2 {
        let (ev, top) = h.join().unwrap();
        fast_sa_evals += ev;
        promoted_pf.extend(top);
    }
    promoted_pf.sort_by(|a, b| b.fast_cribs.cmp(&a.fast_cribs));
    if promoted_pf.len() > 256 {
        promoted_pf.truncate(256);
    }

    // Step 3: Screen ALL unique Four-Square survivors with fast trigram+crib SA (zero truncation!)
    let fs_survs_arc = Arc::new(fs_survs);
    let fs_fast_steps = 2500usize;
    let mut handles_fs = Vec::new();
    for tid in 0..NUM_THREADS {
        let survs = Arc::clone(&fs_survs_arc);
        let tables = Arc::clone(tables);
        let lm = Arc::clone(lm);
        handles_fs.push(thread::spawn(move || {
            let mut rng = Rng::new(0x0F1E2D3C4B5A6978 ^ ((tid as u64 + 1) * 0x9E3779B97F4A7C15));
            let mut scored: Vec<(f32, usize)> = Vec::new();
            let mut evals = 0u64;
            let mut mid = [0u8; N];
            let mut i = tid;
            while i < survs.len() {
                let s = &survs[i];
                peel_outer(
                    &ct_copy,
                    &tables.dec_lut[s.mode6],
                    &s.key[..s.key_len],
                    &mut mid,
                );
                let (tl_grid, _) = build_alpha25_grid(&tables.alpha_chars[s.tl_alpha_id], s.omitted);
                let sol = deep_foursquare_sa(
                    &mid,
                    &tl_grid,
                    s.offset,
                    s.omitted,
                    &lm,
                    1,
                    fs_fast_steps,
                    rng.next_u64(),
                    String::new(),
                );
                evals += fs_fast_steps as u64;
                scored.push((sol.score, i));
                i += NUM_THREADS;
            }
            (evals, scored)
        }));
    }
    let mut fs_ranked: Vec<(f32, usize)> = Vec::new();
    for h in handles_fs {
        let (ev, sc) = h.join().unwrap();
        fast_sa_evals += ev;
        fs_ranked.extend(sc);
    }
    fs_ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let promoted_fs: Vec<FsSurvivor> = fs_ranked
        .into_iter()
        .take(256)
        .map(|(_, idx)| fs_survs_arc[idx].clone())
        .collect();

    // Step 4: Deep Trigram+Crib SA on top-256 Playfair & top-256 Four-Square survivors
    let promoted_pf = Arc::new(promoted_pf);
    let promoted_fs = Arc::new(promoted_fs);
    let deep_pf_restarts = 4usize;
    let deep_pf_steps = 60_000usize;
    let deep_fs_restarts = 2usize;
    let deep_fs_steps = 50_000usize;

    let mut handles3 = Vec::new();
    for tid in 0..NUM_THREADS {
        let pf_list = Arc::clone(&promoted_pf);
        let fs_list = Arc::clone(&promoted_fs);
        let tables = Arc::clone(tables);
        let lm = Arc::clone(lm);
        handles3.push(thread::spawn(move || {
            let mut local_best_pf = Solution::empty();
            let mut local_best_fs = Solution::empty();
            let mut evals = 0u64;
            let mut mid = [0u8; N];

            let mut i = tid;
            while i < pf_list.len() {
                let s = &pf_list[i];
                peel_outer(
                    &ct_copy,
                    &tables.dec_lut[s.mode6],
                    &s.key[..s.key_len],
                    &mut mid,
                );
                let kstr = tables.key_to_string(s.mode6, &s.key[..s.key_len]);
                let label = format!(
                    "PF({},p={},K={},off={},omit={})",
                    MODE_NAMES[s.mode6],
                    s.key_len,
                    kstr,
                    s.offset,
                    (s.omitted + b'A') as char
                );
                let sol = deep_playfair_sa(
                    &mid,
                    s.offset,
                    s.omitted,
                    &lm,
                    deep_pf_restarts,
                    deep_pf_steps,
                    0xA5A5A5A5 ^ ((i as u64 + 1) * 0x517CC1B727220A95),
                    label,
                );
                evals += (deep_pf_restarts * deep_pf_steps) as u64;
                if sol.score > local_best_pf.score {
                    local_best_pf = sol;
                }
                i += NUM_THREADS;
            }

            let mut j = tid;
            while j < fs_list.len() {
                let s = &fs_list[j];
                peel_outer(
                    &ct_copy,
                    &tables.dec_lut[s.mode6],
                    &s.key[..s.key_len],
                    &mut mid,
                );
                let (tl_grid, _) = build_alpha25_grid(&tables.alpha_chars[s.tl_alpha_id], s.omitted);
                let kstr = tables.key_to_string(s.mode6, &s.key[..s.key_len]);
                let label = format!(
                    "FS({},p={},K={},off={},omit={})",
                    MODE_NAMES[s.mode6],
                    s.key_len,
                    kstr,
                    s.offset,
                    (s.omitted + b'A') as char
                );
                let sol = deep_foursquare_sa(
                    &mid,
                    &tl_grid,
                    s.offset,
                    s.omitted,
                    &lm,
                    deep_fs_restarts,
                    deep_fs_steps,
                    0x5A5A5A5A ^ ((j as u64 + 1) * 0x517CC1B727220A95),
                    label,
                );
                evals += (deep_fs_restarts * deep_fs_steps) as u64;
                if sol.score > local_best_fs.score {
                    local_best_fs = sol;
                }
                j += NUM_THREADS;
            }

            (evals, local_best_pf, local_best_fs)
        }));
    }

    for h in handles3 {
        let (ev, bpf, bfs) = h.join().unwrap();
        deep_sa_evals += ev;
        if bpf.score > best_pf.score {
            best_pf = bpf;
        }
        if bfs.score > best_fs.score {
            best_fs = bfs;
        }
    }

    PartAStats {
        total_outer,
        le25_count,
        pf_filter_count,
        fs_filter_count,
        fast_sa_evals,
        deep_sa_evals,
        best_pf,
        best_fs,
        pf_survivors_by_p: pf_by_p,
        fs_survivors_by_p: fs_by_p,
    }
}

// ============================================================================
// Part B: 16-Thread Joint SA for p = 5, 6, 7 (Outer Vig/Beau + Inner PF / FS)
// ============================================================================
struct PartBStats {
    total_evals: u64,
    best_pf: Solution,
    best_fs: Solution,
    best_by_p: [Solution; 8],
}

fn run_part_b(ct: &[u8; N], tables: &Arc<OuterTables>, lm: &Arc<LangModel>) -> PartBStats {
    // 48 configs: p in {5,6,7} x mode in {0,1,3,4} (STD/KRY x Vig/Beau) x offset in {0,1} x cipher in {PF, FS}
    #[derive(Clone, Copy)]
    struct Job {
        p: usize,
        mode6: usize,
        offset: usize,
        is_fs: bool,
        restart_id: usize,
    }
    let mut jobs = Vec::new();
    let restarts_per_cfg = 8usize; // 48 * 8 = 384 chains
    for p in 5..=7 {
        for &mode6 in &[0usize, 1, 3, 4] {
            for offset in 0..2 {
                for is_fs in [false, true] {
                    for r in 0..restarts_per_cfg {
                        jobs.push(Job {
                            p,
                            mode6,
                            offset,
                            is_fs,
                            restart_id: r,
                        });
                    }
                }
            }
        }
    }

    let jobs = Arc::new(jobs);
    let ct_copy = *ct;
    let steps_per_chain = 300_000usize; // 384 * 300k = 115.2M joint SA states!

    let mut handles = Vec::new();
    for tid in 0..NUM_THREADS {
        let jobs = Arc::clone(&jobs);
        let tables = Arc::clone(tables);
        let lm = Arc::clone(lm);
        handles.push(thread::spawn(move || {
            let mut rng = Rng::new(0xCAFEBABE13370001 ^ ((tid as u64 + 1) * 0x9E3779B97F4A7C15));
            let mut evals = 0u64;
            let mut best_pf = Solution::empty();
            let mut best_fs = Solution::empty();
            let mut best_by_p: [Solution; 8] = std::array::from_fn(|_| Solution::empty());
            let mut mid = [0u8; N];
            let mut pt = [0u8; N];

            let mut idx = tid;
            while idx < jobs.len() {
                let job = jobs[idx];
                let lut = &tables.dec_lut[job.mode6];
                let mut key = [0u8; 7];
                for j in 0..job.p {
                    key[j] = rng.gen_usize(26) as u8;
                }
                // Half restarts fix omitted='J', half pick random non-crib letter
                let omitted = if job.restart_id % 2 == 0 {
                    b'J' - b'A'
                } else {
                    NON_CRIB_LETTERS[rng.gen_usize(NON_CRIB_LETTERS.len())]
                };

                peel_outer(&ct_copy, lut, &key[..job.p], &mut mid);

                let t0 = 24.0f32;
                let t1 = 0.25f32;
                let decay = (t1 / t0).powf(1.0 / (steps_per_chain as f32));
                let mut temp = t0;

                if !job.is_fs {
                    // Playfair Joint SA
                    let (mut grid, mut pos) = random_grid(omitted, &mut rng);
                    let merge_pos = if pos[(b'I' - b'A') as usize] < 25 {
                        pos[(b'I' - b'A') as usize]
                    } else {
                        0
                    };
                    let (mut oh, mut dbl) =
                        playfair_decrypt_full(&mid, &grid, &pos, job.offset, merge_pos, &mut pt);
                    let mut cur_cribs = count_cribs(&pt);
                    let mut cur_tri = lm.score_trigrams(&pt);
                    let mut cur_score = 22.0 * (cur_cribs as f32) + cur_tri
                        - 28.0 * (oh as f32)
                        - 14.0 * (dbl as f32);

                    for _ in 0..steps_per_chain {
                        let r = rng.gen_usize(100);
                        if r < 24 {
                            // Mutate 1 outer key char
                            let kpos = rng.gen_usize(job.p);
                            let old_k = key[kpos];
                            let mut new_k = rng.gen_usize(25) as u8;
                            if new_k >= old_k {
                                new_k += 1;
                            }
                            key[kpos] = new_k;
                            peel_outer(&ct_copy, lut, &key[..job.p], &mut mid);
                            let (noh, ndbl) = playfair_decrypt_full(
                                &mid, &grid, &pos, job.offset, merge_pos, &mut pt,
                            );
                            let nc = count_cribs(&pt);
                            let nt = lm.score_trigrams(&pt);
                            let ns = 22.0 * (nc as f32) + nt
                                - 28.0 * (noh as f32)
                                - 14.0 * (ndbl as f32);
                            let diff = ns - cur_score;
                            if diff >= 0.0 || rng.gen_f32() < (diff / temp).exp() {
                                cur_cribs = nc;
                                cur_tri = nt;
                                cur_score = ns;
                                oh = noh;
                                dbl = ndbl;
                                if cur_score > best_pf.score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_pf = Solution {
                                        label: format!(
                                            "JointPF({},p={},K={},off={},omit={},dbl={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char,
                                            dbl
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                                if cur_score > best_by_p[job.p].score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_by_p[job.p] = Solution {
                                        label: format!(
                                            "JointPF({},p={},K={},off={},omit={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                            } else {
                                key[kpos] = old_k;
                                peel_outer(&ct_copy, lut, &key[..job.p], &mut mid);
                            }
                        } else {
                            // Mutate 5x5 Playfair grid
                            let mv = sample_grid_move(&mut rng);
                            apply_grid_move(&mut grid, &mut pos, &mv);
                            let mp = if pos[(b'I' - b'A') as usize] < 25 {
                                pos[(b'I' - b'A') as usize]
                            } else {
                                0
                            };
                            let (noh, ndbl) =
                                playfair_decrypt_full(&mid, &grid, &pos, job.offset, mp, &mut pt);
                            let nc = count_cribs(&pt);
                            let nt = lm.score_trigrams(&pt);
                            let ns = 22.0 * (nc as f32) + nt
                                - 28.0 * (noh as f32)
                                - 14.0 * (ndbl as f32);
                            let diff = ns - cur_score;
                            if diff >= 0.0 || rng.gen_f32() < (diff / temp).exp() {
                                cur_cribs = nc;
                                cur_tri = nt;
                                cur_score = ns;
                                oh = noh;
                                dbl = ndbl;
                                if cur_score > best_pf.score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_pf = Solution {
                                        label: format!(
                                            "JointPF({},p={},K={},off={},omit={},dbl={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char,
                                            dbl
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                                if cur_score > best_by_p[job.p].score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_by_p[job.p] = Solution {
                                        label: format!(
                                            "JointPF({},p={},K={},off={},omit={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                            } else {
                                apply_grid_move(&mut grid, &mut pos, &mv);
                            }
                        }
                        temp *= decay;
                    }
                    let _ = (oh, dbl);
                } else {
                    // Four-Square Joint SA
                    let tl_a = job.mode6 / 3;
                    let (tl_grid, _) = build_alpha25_grid(&tables.alpha_chars[tl_a], omitted);
                    let (mut tr_grid, mut tr_pos) = random_grid(omitted, &mut rng);
                    let (mut bl_grid, mut bl_pos) = random_grid(omitted, &mut rng);
                    let mut oh = foursquare_decrypt_full(
                        &mid, &tl_grid, &tr_pos, &bl_pos, job.offset, 0, 0, &mut pt,
                    );
                    let mut cur_cribs = count_cribs(&pt);
                    let mut cur_tri = lm.score_trigrams(&pt);
                    let mut cur_score =
                        22.0 * (cur_cribs as f32) + cur_tri - 28.0 * (oh as f32);

                    for _ in 0..steps_per_chain {
                        let r = rng.gen_usize(100);
                        if r < 22 {
                            let kpos = rng.gen_usize(job.p);
                            let old_k = key[kpos];
                            let mut new_k = rng.gen_usize(25) as u8;
                            if new_k >= old_k {
                                new_k += 1;
                            }
                            key[kpos] = new_k;
                            peel_outer(&ct_copy, lut, &key[..job.p], &mut mid);
                            let noh = foursquare_decrypt_full(
                                &mid, &tl_grid, &tr_pos, &bl_pos, job.offset, 0, 0, &mut pt,
                            );
                            let nc = count_cribs(&pt);
                            let nt = lm.score_trigrams(&pt);
                            let ns = 22.0 * (nc as f32) + nt - 28.0 * (noh as f32);
                            let diff = ns - cur_score;
                            if diff >= 0.0 || rng.gen_f32() < (diff / temp).exp() {
                                cur_cribs = nc;
                                cur_tri = nt;
                                cur_score = ns;
                                oh = noh;
                                if cur_score > best_fs.score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_fs = Solution {
                                        label: format!(
                                            "JointFS({},p={},K={},off={},omit={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                                if cur_score > best_by_p[job.p].score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_by_p[job.p] = Solution {
                                        label: format!(
                                            "JointFS({},p={},K={},off={},omit={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                            } else {
                                key[kpos] = old_k;
                                peel_outer(&ct_copy, lut, &key[..job.p], &mut mid);
                            }
                        } else {
                            let which = rng.gen_usize(2);
                            let mv = sample_grid_move(&mut rng);
                            if which == 0 {
                                apply_grid_move(&mut tr_grid, &mut tr_pos, &mv);
                            } else {
                                apply_grid_move(&mut bl_grid, &mut bl_pos, &mv);
                            }
                            let noh = foursquare_decrypt_full(
                                &mid, &tl_grid, &tr_pos, &bl_pos, job.offset, 0, 0, &mut pt,
                            );
                            let nc = count_cribs(&pt);
                            let nt = lm.score_trigrams(&pt);
                            let ns = 22.0 * (nc as f32) + nt - 28.0 * (noh as f32);
                            let diff = ns - cur_score;
                            if diff >= 0.0 || rng.gen_f32() < (diff / temp).exp() {
                                cur_cribs = nc;
                                cur_tri = nt;
                                cur_score = ns;
                                oh = noh;
                                if cur_score > best_fs.score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_fs = Solution {
                                        label: format!(
                                            "JointFS({},p={},K={},off={},omit={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                                if cur_score > best_by_p[job.p].score {
                                    let kstr = tables.key_to_string(job.mode6, &key[..job.p]);
                                    best_by_p[job.p] = Solution {
                                        label: format!(
                                            "JointFS({},p={},K={},off={},omit={})",
                                            MODE_NAMES[job.mode6],
                                            job.p,
                                            kstr,
                                            job.offset,
                                            (omitted + b'A') as char
                                        ),
                                        cribs: cur_cribs,
                                        tri_ll: cur_tri,
                                        ioc: compute_ioc(&pt),
                                        score: cur_score,
                                        pt,
                                        omitted_hits: oh,
                                    };
                                }
                            } else if which == 0 {
                                apply_grid_move(&mut tr_grid, &mut tr_pos, &mv);
                            } else {
                                apply_grid_move(&mut bl_grid, &mut bl_pos, &mv);
                            }
                        }
                        temp *= decay;
                    }
                    let _ = oh;
                }
                evals += steps_per_chain as u64;
                idx += NUM_THREADS;
            }
            (evals, best_pf, best_fs, best_by_p)
        }));
    }

    let mut total_evals = 0u64;
    let mut best_pf = Solution::empty();
    let mut best_fs = Solution::empty();
    let mut best_by_p: [Solution; 8] = std::array::from_fn(|_| Solution::empty());

    for h in handles {
        let (ev, bpf, bfs, bbp) = h.join().unwrap();
        total_evals += ev;
        if bpf.score > best_pf.score {
            best_pf = bpf;
        }
        if bfs.score > best_fs.score {
            best_fs = bfs;
        }
        for p in 5..=7 {
            if bbp[p].score > best_by_p[p].score {
                best_by_p[p] = bbp[p].clone();
            }
        }
    }

    PartBStats {
        total_evals,
        best_pf,
        best_fs,
        best_by_p,
    }
}

// ============================================================================
// Synthetic Roundtrip Self-Test: Playfair(KRYPTOS) -> Vig(STD, "BLUE", p=4)
// ============================================================================
fn run_synthetic_selftest(tables: &Arc<OuterTables>, lm: &Arc<LangModel>) -> bool {
    let t0 = Instant::now();
    // Build realistic 97-char English PT with exact K4 cribs spliced in, no J, no doubled pairs at off=0
    let mut pt = [0u8; N];
    let bench = str_to_ids(K3_BENCH_97);
    for i in 0..N {
        pt[i] = if bench[i] == b'J' - b'A' {
            b'I' - b'A'
        } else {
            bench[i]
        };
    }
    for &(pos, ch) in &CRIBS {
        pt[pos] = ch;
    }
    // Fix any doubled PT digrams outside cribs at offset=0
    let mut i = 0;
    while i + 1 < N {
        if pt[i] == pt[i + 1] {
            pt[i + 1] = b'X' - b'A';
        }
        i += 2;
    }
    let true_pt_str = ids_to_string(&pt);
    let true_tri = lm.score_trigrams(&pt);

    // Inner Playfair(KRYPTOS, omit=J, off=0)
    let omitted = b'J' - b'A';
    let (pf_grid, pf_pos) = build_grid_from_keyword("KRYPTOS", omitted);
    let mid = playfair_encrypt(&pt, &pf_grid, &pf_pos, 0);

    // Outer Vigenere(STD, "BLUE") encrypt: C = (M + K) mod 26
    let outer_key = [b'B' - b'A', b'L' - b'A', b'U' - b'A', b'E' - b'A'];
    let mut syn_ct = [0u8; N];
    for j in 0..N {
        syn_ct[j] = (mid[j] + outer_key[j % 4]) % 26;
    }

    // Run Part A exhaustive p=4 sweep on syn_ct!
    let stats = run_part_a(&syn_ct, tables, lm, &[4], true);
    let exact_matches = stats
        .best_pf
        .pt
        .iter()
        .zip(pt.iter())
        .filter(|(a, b)| a == b)
        .count();

    let passed = stats.best_pf.cribs == 24 && exact_matches >= 70 && stats.best_pf.label.contains("K=BLUE");
    println!("=== SYNTHETIC ROUNDTRIP SELF-TEST (Playfair(KRYPTOS) -> Vig(STD, BLUE, p=4)) ===");
    println!("  True PT (97c)   : {} (tri_ll={:.2})", true_pt_str, true_tri);
    println!(
        "  Part A p=4 sweep: outer={} | <=25={} | pf_filter={} | time={:.2}s",
        stats.total_outer,
        stats.le25_count,
        stats.pf_filter_count,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Recovered best  : {} | cribs={}/24 | tri_ll={:.2} | ioc={:.4} | char_acc={}/97",
        stats.best_pf.label,
        stats.best_pf.cribs,
        stats.best_pf.tri_ll,
        stats.best_pf.ioc,
        exact_matches
    );
    println!("  Recovered PT    : {}", ids_to_string(&stats.best_pf.pt));
    println!(
        "  Self-test status: {}",
        if passed { "PASS" } else { "PARTIAL/FAIL" }
    );
    println!();
    passed
}

fn main() {
    let t_all = Instant::now();
    let lm = Arc::new(LangModel::new());
    let tables = Arc::new(OuterTables::new());
    let k4_vec = str_to_ids(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    println!("=============================================================================");
    println!("H61: Rust 16-Thread Exhaustive/SA for Short Periodic Vig(p=2..7) x PF/FS");
    println!("=============================================================================");
    println!(
        "K4 CT ({} chars), 24 cribs, {} threads\n",
        N, NUM_THREADS
    );

    // 1. Synthetic Self-Test
    let _selftest_ok = run_synthetic_selftest(&tables, &lm);

    // 2. Part A on Real K4 (Exact Exhaustive p=2,3,4 x 6 modes = 2,851,368 outer layers)
    let t_a = Instant::now();
    let part_a = run_part_a(&k4_ct, &tables, &lm, &[2, 3, 4], true);
    let dur_a = t_a.elapsed().as_secs_f64();

    println!("=== PART A: Exact Exhaustive Sweep on K4 (p = 2, 3, 4 x STD/KRY x Vig/Beau/Var) ===");
    println!(
        "  Total outer layers : {} (time={:.2}s)",
        part_a.total_outer, dur_a
    );
    println!(
        "  <= 25 unique chars : {} ({:.2}%)",
        part_a.le25_count,
        100.0 * (part_a.le25_count as f64) / (part_a.total_outer as f64)
    );
    println!(
        "  Playfair filter    : {} (p=2: {}, p=3: {}, p=4: {})",
        part_a.pf_filter_count,
        part_a.pf_survivors_by_p[2],
        part_a.pf_survivors_by_p[3],
        part_a.pf_survivors_by_p[4]
    );
    println!(
        "  Four-Square exact  : {} (p=2: {}, p=3: {}, p=4: {})",
        part_a.fs_filter_count,
        part_a.fs_survivors_by_p[2],
        part_a.fs_survivors_by_p[3],
        part_a.fs_survivors_by_p[4]
    );
    println!(
        "  Part A SA evals    : fast_crib_SA={} + deep_trigram_SA={}",
        part_a.fast_sa_evals, part_a.deep_sa_evals
    );
    println!(
        "  Best Playfair      : {} | cribs={}/24 | tri_ll={:.2} | ioc={:.4}",
        part_a.best_pf.label, part_a.best_pf.cribs, part_a.best_pf.tri_ll, part_a.best_pf.ioc
    );
    println!("    PT: {}", ids_to_string(&part_a.best_pf.pt));
    println!(
        "  Best Four-Square   : {} | cribs={}/24 | tri_ll={:.2} | ioc={:.4}",
        part_a.best_fs.label, part_a.best_fs.cribs, part_a.best_fs.tri_ll, part_a.best_fs.ioc
    );
    println!("    PT: {}\n", ids_to_string(&part_a.best_fs.pt));

    // 3. Part B on Real K4 (16-Thread Joint SA for p = 5, 6, 7)
    let t_b = Instant::now();
    let part_b = run_part_b(&k4_ct, &tables, &lm);
    let dur_b = t_b.elapsed().as_secs_f64();

    println!("=== PART B: 16-Thread Joint SA on K4 (p = 5, 6, 7 x STD/KRY x Vig/Beau x PF/FS) ===");
    println!(
        "  Total Joint SA evals: {} (time={:.2}s)",
        part_b.total_evals, dur_b
    );
    println!(
        "  Best Joint Playfair : {} | cribs={}/24 | tri_ll={:.2} | ioc={:.4} | omit_hits={}",
        part_b.best_pf.label,
        part_b.best_pf.cribs,
        part_b.best_pf.tri_ll,
        part_b.best_pf.ioc,
        part_b.best_pf.omitted_hits
    );
    println!("    PT: {}", ids_to_string(&part_b.best_pf.pt));
    println!(
        "  Best Joint Four-Sq  : {} | cribs={}/24 | tri_ll={:.2} | ioc={:.4} | omit_hits={}",
        part_b.best_fs.label,
        part_b.best_fs.cribs,
        part_b.best_fs.tri_ll,
        part_b.best_fs.ioc,
        part_b.best_fs.omitted_hits
    );
    println!("    PT: {}", ids_to_string(&part_b.best_fs.pt));
    for p in 5..=7 {
        let s = &part_b.best_by_p[p];
        println!(
            "  Best p={}           : {} | cribs={}/24 | tri_ll={:.2} | ioc={:.4} | omit_hits={}",
            p, s.label, s.cribs, s.tri_ll, s.ioc, s.omitted_hits
        );
    }

    let total_states = part_a.total_outer + part_a.fast_sa_evals + part_a.deep_sa_evals + part_b.total_evals;
    println!("\n=== SUMMARY ===");
    println!("  Total states evaluated : {}", total_states);
    println!("  Total elapsed time     : {:.2}s", t_all.elapsed().as_secs_f64());
}
