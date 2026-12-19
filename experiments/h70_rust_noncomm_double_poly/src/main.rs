use std::sync::atomic::{AtomicUsize, Ordering};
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
    uni_logp: [f32; 26],
}

impl LangModel {
    fn new() -> Self {
        let uni_sum: f64 = ENG_UNI.iter().sum();
        let mut p_uni = [0.0f64; 26];
        let mut uni_logp = [0.0f32; 26];
        for i in 0..26 {
            p_uni[i] = ENG_UNI[i] / uni_sum;
            uni_logp[i] = p_uni[i].ln() as f32;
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
        Self { tri_logp, uni_logp }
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
fn calc_ioc(text: &[u8; N]) -> f32 {
    let mut counts = [0u32; 26];
    for &c in text {
        counts[c as usize] += 1;
    }
    let mut num = 0u32;
    for &cnt in &counts {
        num += cnt * cnt.saturating_sub(1);
    }
    num as f32 / (N * (N - 1)) as f32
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
        (self.next_u64() % bound as u64) as usize
    }

    #[inline(always)]
    fn gen_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AlphaKind {
    Std,
    Kry,
}

impl AlphaKind {
    fn name(&self) -> &'static str {
        match self {
            AlphaKind::Std => "STD",
            AlphaKind::Kry => "KRY",
        }
    }

    fn tables(&self) -> ([u8; 26], [u8; 26]) {
        let s = match self {
            AlphaKind::Std => STD_ALPHA_STR.as_bytes(),
            AlphaKind::Kry => KRYPTOS_ALPHA_STR.as_bytes(),
        };
        let mut to_char = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for i in 0..26 {
            let c = s[i] - b'A';
            to_char[i] = c;
            to_idx[c as usize] = i as u8;
        }
        (to_char, to_idx)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Vig,
    Beau,
    Var,
}

impl Mode {
    fn name(&self) -> &'static str {
        match self {
            Mode::Vig => "Vig",
            Mode::Beau => "Beau",
            Mode::Var => "Var",
        }
    }

    const ALL: [Mode; 3] = [Mode::Vig, Mode::Beau, Mode::Var];
}

#[derive(Clone)]
struct LayerTables {
    alpha: AlphaKind,
    mode: Mode,
    to_char: [u8; 26],
    to_idx: [u8; 26],
    enc: [[u8; 26]; 26],          // enc[pt][k] -> ct
    dec: [[u8; 26]; 26],          // dec[ct][k] -> pt
    key_from_pair: [[u8; 26]; 26], // key_from_pair[pt][ct] -> k
}

impl LayerTables {
    fn new(alpha: AlphaKind, mode: Mode) -> Self {
        let (to_char, to_idx) = alpha.tables();
        let mut enc = [[0u8; 26]; 26];
        let mut dec = [[0u8; 26]; 26];
        let mut key_from_pair = [[0u8; 26]; 26];

        for p in 0..26usize {
            let pi = to_idx[p] as usize;
            for k in 0..26usize {
                let ci = match mode {
                    Mode::Vig => (pi + k) % 26,
                    Mode::Beau => (k + 26 - pi) % 26,
                    Mode::Var => (pi + 26 - k) % 26,
                };
                enc[p][k] = to_char[ci];
            }
        }
        for c in 0..26usize {
            let ci = to_idx[c] as usize;
            for k in 0..26usize {
                let pi = match mode {
                    Mode::Vig => (ci + 26 - k) % 26,
                    Mode::Beau => (k + 26 - ci) % 26,
                    Mode::Var => (ci + k) % 26,
                };
                dec[c][k] = to_char[pi];
            }
        }
        for p in 0..26usize {
            let pi = to_idx[p] as usize;
            for c in 0..26usize {
                let ci = to_idx[c] as usize;
                let k = match mode {
                    Mode::Vig => (ci + 26 - pi) % 26,
                    Mode::Beau => (ci + pi) % 26,
                    Mode::Var => (pi + 26 - ci) % 26,
                };
                key_from_pair[p][c] = k as u8;
            }
        }

        Self {
            alpha,
            mode,
            to_char,
            to_idx,
            enc,
            dec,
            key_from_pair,
        }
    }

    fn key_str_to_shifts(&self, key: &str) -> Vec<u8> {
        key.bytes().map(|b| self.to_idx[(b - b'A') as usize]).collect()
    }

    fn shifts_to_key_str(&self, shifts: &[u8]) -> String {
        shifts
            .iter()
            .map(|&k| (b'A' + self.to_char[k as usize]) as char)
            .collect()
    }
}

#[derive(Clone)]
struct CipherConfig {
    l1: LayerTables,
    l2: LayerTables,
    label: String,
    req_k1: [[u8; 26]; 24], // req_k1[crib_j][k2] -> required k1 shift
}

impl CipherConfig {
    fn new(a1: AlphaKind, m1: Mode, a2: AlphaKind, m2: Mode, ct: &[u8; N]) -> Self {
        let l1 = LayerTables::new(a1, m1);
        let l2 = LayerTables::new(a2, m2);
        let label = format!("{}({})->{}({})", a1.name(), m1.name(), a2.name(), m2.name());
        let mut req_k1 = [[0u8; 26]; 24];
        for (j, &(pos, pt)) in CRIBS.iter().enumerate() {
            let c = ct[pos] as usize;
            for k2 in 0..26usize {
                let mid = l2.dec[c][k2] as usize;
                req_k1[j][k2] = l1.key_from_pair[pt as usize][mid];
            }
        }
        Self {
            l1,
            l2,
            label,
            req_k1,
        }
    }

    fn encrypt(&self, pt: &[u8; N], k1: &[u8], k2: &[u8]) -> [u8; N] {
        let p1 = k1.len();
        let p2 = k2.len();
        let mut out = [0u8; N];
        for i in 0..N {
            let mid = self.l1.enc[pt[i] as usize][k1[i % p1] as usize];
            out[i] = self.l2.enc[mid as usize][k2[i % p2] as usize];
        }
        out
    }

    #[inline(always)]
    fn decrypt(&self, ct: &[u8; N], k1: &[u8], k2: &[u8], out: &mut [u8; N]) {
        let p1 = k1.len();
        let p2 = k2.len();
        for i in 0..N {
            let mid = unsafe {
                *self
                    .l2
                    .dec
                    .get_unchecked(ct[i] as usize)
                    .get_unchecked(k2[i % p2] as usize)
            };
            out[i] = unsafe {
                *self
                    .l1
                    .dec
                    .get_unchecked(mid as usize)
                    .get_unchecked(k1[i % p1] as usize)
            };
        }
    }
}

fn parse_text_97(s: &str) -> [u8; N] {
    let b = s.as_bytes();
    assert_eq!(b.len(), N);
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = b[i] - b'A';
    }
    out
}

fn format_text_97(t: &[u8; N]) -> String {
    t.iter().map(|&c| (b'A' + c) as char).collect()
}

fn count_cribs(pt: &[u8; N]) -> usize {
    let mut m = 0;
    for &(pos, ch) in &CRIBS {
        if pt[pos] == ch {
            m += 1;
        }
    }
    m
}

// Precomputed crib grouping for a fixed period p1
#[derive(Clone)]
struct Period1Plan {
    p1: usize,
    // Equality pairs (j1, j2) that must all match for 24/24 exact hit
    eq_pairs: Vec<(usize, usize)>,
    // For each residue r in 0..p1: list of crib indices j in 0..24
    crib_groups: Vec<Vec<usize>>,
    // For each residue r in 0..p1: list of text positions i in 0..N with i % p1 == r
    pos_groups: Vec<Vec<usize>>,
}

impl Period1Plan {
    fn new(p1: usize) -> Self {
        let mut crib_groups = vec![Vec::new(); p1];
        for (j, &(pos, _)) in CRIBS.iter().enumerate() {
            crib_groups[pos % p1].push(j);
        }
        let mut eq_pairs = Vec::new();
        for g in &crib_groups {
            if g.len() >= 2 {
                let first = g[0];
                for &other in &g[1..] {
                    eq_pairs.push((first, other));
                }
            }
        }
        let mut pos_groups = vec![Vec::new(); p1];
        for i in 0..N {
            pos_groups[i % p1].push(i);
        }
        Self {
            p1,
            eq_pairs,
            crib_groups,
            pos_groups,
        }
    }

    #[inline(always)]
    fn is_exact_24(&self, k1_req: &[u8; 24]) -> bool {
        for &(j1, j2) in &self.eq_pairs {
            if unsafe { *k1_req.get_unchecked(j1) != *k1_req.get_unchecked(j2) } {
                return false;
            }
        }
        true
    }

    // Fast exact maximum crib matches over all K1 of length p1
    #[inline(always)]
    fn max_crib_matches(&self, k1_req: &[u8; 24]) -> usize {
        let mut total = 0usize;
        for g in &self.crib_groups {
            let len = g.len();
            if len == 0 {
                continue;
            } else if len == 1 {
                total += 1;
            } else if len == 2 {
                let a = unsafe { *k1_req.get_unchecked(g[0]) };
                let b = unsafe { *k1_req.get_unchecked(g[1]) };
                total += if a == b { 2 } else { 1 };
            } else if len == 3 {
                let a = unsafe { *k1_req.get_unchecked(g[0]) };
                let b = unsafe { *k1_req.get_unchecked(g[1]) };
                let c = unsafe { *k1_req.get_unchecked(g[2]) };
                total += if a == b && b == c {
                    3
                } else if a == b || a == c || b == c {
                    2
                } else {
                    1
                };
            } else {
                let mut best = 1usize;
                for i in 0..len {
                    let v = unsafe { *k1_req.get_unchecked(g[i]) };
                    let mut cnt = 1usize;
                    for j in (i + 1)..len {
                        if unsafe { *k1_req.get_unchecked(g[j]) } == v {
                            cnt += 1;
                        }
                    }
                    if cnt > best {
                        best = cnt;
                    }
                }
                total += best;
            }
        }
        total
    }

    // Analytically solve optimal K1[0..p1] on the 24 cribs, breaking ties via English unigram LL
    fn solve_k1(
        &self,
        cfg: &CipherConfig,
        ct: &[u8; N],
        k2: &[u8],
        k1_req: &[u8; 24],
        lm: &LangModel,
        k1_out: &mut [u8],
    ) -> usize {
        let p2 = k2.len();
        let mut total_cribs = 0usize;

        for r in 0..self.p1 {
            let g = &self.crib_groups[r];
            let len = g.len();
            if len == 0 {
                // Unconstrained residue (e.g. p1=14, r=6): pick k1 maximizing unigram LL
                let mut best_k = 0u8;
                let mut best_u = f32::NEG_INFINITY;
                for cand in 0..26u8 {
                    let mut u = 0.0f32;
                    for &pos in &self.pos_groups[r] {
                        let mid = cfg.l2.dec[ct[pos] as usize][k2[pos % p2] as usize];
                        let pt = cfg.l1.dec[mid as usize][cand as usize];
                        u += lm.uni_logp[pt as usize];
                    }
                    if u > best_u {
                        best_u = u;
                        best_k = cand;
                    }
                }
                k1_out[r] = best_k;
            } else if len == 1 {
                k1_out[r] = k1_req[g[0]];
                total_cribs += 1;
            } else if len == 2 {
                let a = k1_req[g[0]];
                let b = k1_req[g[1]];
                if a == b {
                    k1_out[r] = a;
                    total_cribs += 2;
                } else {
                    total_cribs += 1;
                    let mut ua = 0.0f32;
                    let mut ub = 0.0f32;
                    for &pos in &self.pos_groups[r] {
                        let mid = cfg.l2.dec[ct[pos] as usize][k2[pos % p2] as usize] as usize;
                        ua += lm.uni_logp[cfg.l1.dec[mid][a as usize] as usize];
                        ub += lm.uni_logp[cfg.l1.dec[mid][b as usize] as usize];
                    }
                    k1_out[r] = if ua >= ub { a } else { b };
                }
            } else {
                // Find mode(s) among g
                let mut best_cnt = 0usize;
                let mut cands = [0u8; 12];
                let mut n_cands = 0usize;
                for i in 0..len {
                    let v = k1_req[g[i]];
                    // skip if already seen
                    let mut seen = false;
                    for prev in 0..i {
                        if k1_req[g[prev]] == v {
                            seen = true;
                            break;
                        }
                    }
                    if seen {
                        continue;
                    }
                    let mut cnt = 1usize;
                    for j in (i + 1)..len {
                        if k1_req[g[j]] == v {
                            cnt += 1;
                        }
                    }
                    if cnt > best_cnt {
                        best_cnt = cnt;
                        cands[0] = v;
                        n_cands = 1;
                    } else if cnt == best_cnt {
                        cands[n_cands] = v;
                        n_cands += 1;
                    }
                }
                total_cribs += best_cnt;
                if n_cands == 1 {
                    k1_out[r] = cands[0];
                } else {
                    let mut best_k = cands[0];
                    let mut best_u = f32::NEG_INFINITY;
                    for ci in 0..n_cands {
                        let cand = cands[ci];
                        let mut u = 0.0f32;
                        for &pos in &self.pos_groups[r] {
                            let mid = cfg.l2.dec[ct[pos] as usize][k2[pos % p2] as usize] as usize;
                            u += lm.uni_logp[cfg.l1.dec[mid][cand as usize] as usize];
                        }
                        if u > best_u {
                            best_u = u;
                            best_k = cand;
                        }
                    }
                    k1_out[r] = best_k;
                }
            }
        }
        total_cribs
    }
}

#[derive(Clone)]
struct Candidate {
    label: String,
    p1: usize,
    p2: usize,
    k1_str: String,
    k2_str: String,
    cribs: usize,
    trigram: f32,
    ioc: f32,
    combined: f32,
    pt: String,
}

impl Candidate {
    fn empty() -> Self {
        Self {
            label: String::new(),
            p1: 0,
            p2: 0,
            k1_str: String::new(),
            k2_str: String::new(),
            cribs: 0,
            trigram: f32::NEG_INFINITY,
            ioc: 0.0,
            combined: f32::NEG_INFINITY,
            pt: String::new(),
        }
    }
}

fn build_all_configs(ct: &[u8; N]) -> Vec<CipherConfig> {
    let mut configs = Vec::with_capacity(18);
    let orders = [
        (AlphaKind::Std, AlphaKind::Kry),
        (AlphaKind::Kry, AlphaKind::Std),
    ];
    for &(a1, a2) in &orders {
        for &m1 in &Mode::ALL {
            for &m2 in &Mode::ALL {
                configs.push(CipherConfig::new(a1, m1, a2, m2, ct));
            }
        }
    }
    configs
}

fn run_sa_single(
    cfg: &CipherConfig,
    ct: &[u8; N],
    plan: &Period1Plan,
    p2: usize,
    lm: &LangModel,
    restarts: usize,
    steps_per_restart: usize,
    seed: u64,
) -> (Candidate, usize, u64) {
    let p1 = plan.p1;
    let mut rng = Rng::new(seed);
    let mut best = Candidate::empty();
    let mut exact_hits = 0usize;
    let mut evals = 0u64;

    let mut crib_r2 = [0usize; 24];
    for (j, &(pos, _)) in CRIBS.iter().enumerate() {
        crib_r2[j] = pos % p2;
    }

    let mut k2 = vec![0u8; p2];
    let mut k1 = vec![0u8; p1];
    let mut k1_req = [0u8; 24];
    let mut pt = [0u8; N];

    let t_start: f32 = 25.0;
    let t_end: f32 = 0.5;
    let cool_ratio = (t_end / t_start).powf(1.0 / (steps_per_restart as f32));

    let crib_w: f32 = 25.0;
    let ioc_w: f32 = 1500.0;

    for _restart in 0..restarts {
        for i in 0..p2 {
            k2[i] = rng.gen_usize(26) as u8;
        }
        for j in 0..24 {
            k1_req[j] = cfg.req_k1[j][k2[crib_r2[j]] as usize];
        }
        let mut cur_cribs = plan.solve_k1(cfg, ct, &k2, &k1_req, lm, &mut k1);
        cfg.decrypt(ct, &k1, &k2, &mut pt);
        let mut cur_tri = lm.score_trigrams(&pt);
        let mut cur_ioc = calc_ioc(&pt);
        let mut cur_score = crib_w * cur_cribs as f32 + cur_tri + ioc_w * cur_ioc;
        evals += 1;

        if cur_cribs == 24 {
            exact_hits += 1;
        }
        if cur_score > best.combined {
            best = Candidate {
                label: cfg.label.clone(),
                p1,
                p2,
                k1_str: cfg.l1.shifts_to_key_str(&k1),
                k2_str: cfg.l2.shifts_to_key_str(&k2),
                cribs: cur_cribs,
                trigram: cur_tri,
                ioc: cur_ioc,
                combined: cur_score,
                pt: format_text_97(&pt),
            };
        }

        let mut temp = t_start;
        for _step in 0..steps_per_restart {
            let two_move = rng.gen_usize(100) < 15 && p2 >= 2;
            let idx1 = rng.gen_usize(p2);
            let old1 = k2[idx1];
            let mut new1 = rng.gen_usize(25) as u8;
            if new1 >= old1 {
                new1 += 1;
            }
            k2[idx1] = new1;

            let mut idx2 = 0usize;
            let mut old2 = 0u8;
            if two_move {
                idx2 = rng.gen_usize(p2 - 1);
                if idx2 >= idx1 {
                    idx2 += 1;
                }
                old2 = k2[idx2];
                let mut new2 = rng.gen_usize(25) as u8;
                if new2 >= old2 {
                    new2 += 1;
                }
                k2[idx2] = new2;
            }

            for j in 0..24 {
                k1_req[j] = unsafe {
                    *cfg.req_k1
                        .get_unchecked(j)
                        .get_unchecked(*k2.get_unchecked(*crib_r2.get_unchecked(j)) as usize)
                };
            }
            let new_cribs = plan.solve_k1(cfg, ct, &k2, &k1_req, lm, &mut k1);
            cfg.decrypt(ct, &k1, &k2, &mut pt);
            let new_tri = lm.score_trigrams(&pt);
            let new_ioc = calc_ioc(&pt);
            let new_score = crib_w * new_cribs as f32 + new_tri + ioc_w * new_ioc;
            evals += 1;

            let delta = new_score - cur_score;
            let accept = if delta >= 0.0 {
                true
            } else {
                rng.gen_f32() < (delta / temp).exp()
            };

            if accept {
                cur_cribs = new_cribs;
                cur_tri = new_tri;
                cur_ioc = new_ioc;
                cur_score = new_score;

                if cur_cribs == 24 {
                    exact_hits += 1;
                }
                if cur_score > best.combined {
                    best = Candidate {
                        label: cfg.label.clone(),
                        p1,
                        p2,
                        k1_str: cfg.l1.shifts_to_key_str(&k1),
                        k2_str: cfg.l2.shifts_to_key_str(&k2),
                        cribs: cur_cribs,
                        trigram: cur_tri,
                        ioc: cur_ioc,
                        combined: cur_score,
                        pt: format_text_97(&pt),
                    };
                }
            } else {
                k2[idx1] = old1;
                if two_move {
                    k2[idx2] = old2;
                }
            }

            temp *= cool_ratio;
        }
    }

    (best, exact_hits, evals)
}

fn run_self_tests(lm: &LangModel) {
    println!("=== Synthetic Roundtrip & Recovery Self-Tests ===");

    // Build synthetic 97-char English plaintext containing the 24 official K4 cribs
    let mut synth_pt = parse_text_97(K3_BENCH_97);
    for &(pos, ch) in &CRIBS {
        synth_pt[pos] = ch;
    }
    let synth_pt_str = format_text_97(&synth_pt);
    assert_eq!(count_cribs(&synth_pt), 24);

    // Test 1: STD Vig("BERLIN", p1=6) -> KRYPTOS Vig("BLUE", p2=4)
    let cfg_fwd = CipherConfig::new(AlphaKind::Std, Mode::Vig, AlphaKind::Kry, Mode::Vig, &[0; N]);
    let cfg_rev = CipherConfig::new(AlphaKind::Kry, Mode::Vig, AlphaKind::Std, Mode::Vig, &[0; N]);

    let k1_t1 = cfg_fwd.l1.key_str_to_shifts("BERLIN");
    let k2_t1 = cfg_fwd.l2.key_str_to_shifts("BLUE");
    let synth_ct_t1 = cfg_fwd.encrypt(&synth_pt, &k1_t1, &k2_t1);
    let synth_ct_rev = cfg_rev.encrypt(&synth_pt, &k2_t1, &k1_t1);

    // Verify non-commutativity
    assert_ne!(
        synth_ct_t1, synth_ct_rev,
        "STD->KRY and KRY->STD must NOT commute!"
    );

    // Verify direct roundtrip
    let mut dec_t1 = [0u8; N];
    cfg_fwd.decrypt(&synth_ct_t1, &k1_t1, &k2_t1, &mut dec_t1);
    assert_eq!(dec_t1, synth_pt, "Direct roundtrip failed!");

    // Exact Part A recovery on synth_ct_t1 (p2 = 4, p1 = 6)
    let cfg_t1 = CipherConfig::new(
        AlphaKind::Std,
        Mode::Vig,
        AlphaKind::Kry,
        Mode::Vig,
        &synth_ct_t1,
    );
    let plan6 = Period1Plan::new(6);
    let mut crib_r2 = [0usize; 24];
    for (j, &(pos, _)) in CRIBS.iter().enumerate() {
        crib_r2[j] = pos % 4;
    }
    let mut found_t1 = false;
    let mut t1_recovered = 0usize;
    let mut k1_req = [0u8; 24];
    let mut k1_sol = [0u8; 6];
    let mut pt_buf = [0u8; N];
    for a in 0..26u8 {
        for b in 0..26u8 {
            for c in 0..26u8 {
                for d in 0..26u8 {
                    let k2 = [a, b, c, d];
                    for j in 0..24 {
                        k1_req[j] = cfg_t1.req_k1[j][k2[crib_r2[j]] as usize];
                    }
                    if plan6.is_exact_24(&k1_req) {
                        plan6.solve_k1(&cfg_t1, &synth_ct_t1, &k2, &k1_req, lm, &mut k1_sol);
                        cfg_t1.decrypt(&synth_ct_t1, &k1_sol, &k2, &mut pt_buf);
                        let matches = (0..N).filter(|&i| pt_buf[i] == synth_pt[i]).count();
                        if matches == N {
                            found_t1 = true;
                            t1_recovered = matches;
                            println!(
                                "[PASS] Test 1 (Exact p1=6, p2=4): K1={} K2={} -> {}/97 exact recovery (non-commutativity verified)",
                                cfg_t1.l1.shifts_to_key_str(&k1_sol),
                                cfg_t1.l2.shifts_to_key_str(&k2),
                                matches
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(found_t1 && t1_recovered == N, "Test 1 exact recovery failed!");

    // Test 2a: STD Vig("KRYPTOS", p1=7) -> KRYPTOS Vig("PALIMPS", p2=7) via SA
    let k1_t2 = cfg_fwd.l1.key_str_to_shifts("KRYPTOS");
    let k2_t2 = cfg_fwd.l2.key_str_to_shifts("PALIMPS");
    let synth_ct_t2 = cfg_fwd.encrypt(&synth_pt, &k1_t2, &k2_t2);
    let cfg_t2 = CipherConfig::new(
        AlphaKind::Std,
        Mode::Vig,
        AlphaKind::Kry,
        Mode::Vig,
        &synth_ct_t2,
    );
    let plan7 = Period1Plan::new(7);
    let (cand_t2, _, _) = run_sa_single(&cfg_t2, &synth_ct_t2, &plan7, 7, lm, 4, 15_000, 0xCAFE_BABE_77);
    let t2_matches = cand_t2
        .pt
        .bytes()
        .zip(synth_pt_str.bytes())
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "[{}] Test 2a (SA p1=7, p2=7): K1={} K2={} cribs={}/24 tri={:.1} ioc={:.4} -> {}/97 recovery",
        if t2_matches == N { "PASS" } else { "FAIL" },
        cand_t2.k1_str,
        cand_t2.k2_str,
        cand_t2.cribs,
        cand_t2.trigram,
        cand_t2.ioc,
        t2_matches
    );
    assert_eq!(t2_matches, N, "Test 2a SA recovery (p1=7, p2=7) failed!");

    // Test 2b: Coprime SA check: STD Vig("KRYPTOS", p1=7) -> KRYPTOS Vig("SHADOW", p2=6)
    let k2_t2b = cfg_fwd.l2.key_str_to_shifts("SHADOW");
    let synth_ct_t2b = cfg_fwd.encrypt(&synth_pt, &k1_t2, &k2_t2b);
    let cfg_t2b = CipherConfig::new(
        AlphaKind::Std,
        Mode::Vig,
        AlphaKind::Kry,
        Mode::Vig,
        &synth_ct_t2b,
    );
    let (cand_t2b, _, _) = run_sa_single(&cfg_t2b, &synth_ct_t2b, &plan7, 6, lm, 4, 25_000, 0xDEAD_BEEF_76);
    let t2b_matches = cand_t2b
        .pt
        .bytes()
        .zip(synth_pt_str.bytes())
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "[{}] Test 2b (Coprime SA p1=7, p2=6): K1={} K2={} cribs={}/24 tri={:.1} ioc={:.4} -> {}/97 recovery",
        if t2b_matches == N { "PASS" } else { "FAIL" },
        cand_t2b.k1_str,
        cand_t2b.k2_str,
        cand_t2b.cribs,
        cand_t2b.trigram,
        cand_t2b.ioc,
        t2b_matches
    );
    assert_eq!(t2b_matches, N, "Test 2b SA recovery (p1=7, p2=6) failed!");
}

fn main() {
    let t_total = Instant::now();
    let lm = Arc::new(LangModel::new());
    let k4_ct = parse_text_97(K4_CT_STR);
    let k3_bench = parse_text_97(K3_BENCH_97);
    let k3_tri = lm.score_trigrams(&k3_bench);
    let k3_ioc = calc_ioc(&k3_bench);
    let k4_ioc = calc_ioc(&k4_ct);

    println!("=================================================================");
    println!("H70: Non-Commutative Mixed-Alphabet Double Polyalphabetic (Rust 16-Thread)");
    println!("     Layer 1: STD(p1) <-> Layer 2: KRYPTOS(p2) (both orders, 9 mode pairs)");
    println!(
        "Benchmarks: K3_97 Trigram LL = {:.1} (IoC = {:.4}) | K4 CT IoC = {:.4}",
        k3_tri, k3_ioc, k4_ioc
    );
    println!("=================================================================\n");

    run_self_tests(&lm);

    let configs = Arc::new(build_all_configs(&k4_ct));
    let plans: Arc<Vec<Period1Plan>> = Arc::new((0..=14).map(|p| if p >= 2 { Period1Plan::new(p) } else { Period1Plan::new(1) }).collect());

    // =========================================================================
    // PART A: Exact Exhaustive Search for p2 in {2, 3, 4} x p1 in {2..14}
    //         (+ Bonus Exact 24/24 Sweep for p2 = 5 x p1 in {2..14})
    // =========================================================================
    println!("\n=== Part A: Exact Exhaustive Search (p2 in {{2,3,4}} x p1 in {{2..14}}, 18 configs) ===");
    let t_part_a = Instant::now();

    // Work units: 18 configs x 26 first-key values = 468 work units
    let next_unit = Arc::new(AtomicUsize::new(0));
    let total_units = configs.len() * 26;

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for _tid in 0..NUM_THREADS {
        let configs = Arc::clone(&configs);
        let plans = Arc::clone(&plans);
        let lm = Arc::clone(&lm);
        let next_unit = Arc::clone(&next_unit);

        handles.push(thread::spawn(move || {
            let mut exact_hits: Vec<Candidate> = Vec::new();
            let mut best_by_crib = Candidate::empty();
            let mut best_by_combined = Candidate::empty();
            let mut k2_evals = 0u64;
            let mut pair_evals = 0u64;

            let mut k1_req = [0u8; 24];
            let mut k1_sol = [0u8; 15];
            let mut pt_buf = [0u8; N];

            // Precompute crib_r2 for p2 = 2, 3, 4
            let mut crib_r2_2 = [0usize; 24];
            let mut crib_r2_3 = [0usize; 24];
            let mut crib_r2_4 = [0usize; 24];
            for (j, &(pos, _)) in CRIBS.iter().enumerate() {
                crib_r2_2[j] = pos % 2;
                crib_r2_3[j] = pos % 3;
                crib_r2_4[j] = pos % 4;
            }

            loop {
                let u = next_unit.fetch_add(1, Ordering::Relaxed);
                if u >= total_units {
                    break;
                }
                let cfg_idx = u / 26;
                let a = (u % 26) as u8;
                let cfg = &configs[cfg_idx];

                // Helper closure to evaluate a fixed K2 across all p1 in 2..=14
                let mut eval_k2 = |k2: &[u8], crib_r2: &[usize; 24]| {
                    k2_evals += 1;
                    for j in 0..24 {
                        k1_req[j] = unsafe {
                            *cfg.req_k1
                                .get_unchecked(j)
                                .get_unchecked(*k2.get_unchecked(*crib_r2.get_unchecked(j)) as usize)
                        };
                    }
                    for p1 in 2..=14usize {
                        pair_evals += 1;
                        let plan = &plans[p1];
                        let is_24 = plan.is_exact_24(&k1_req);
                        let cribs = if is_24 {
                            24
                        } else {
                            plan.max_crib_matches(&k1_req)
                        };

                        if is_24 || cribs >= 18 || cribs > best_by_crib.cribs {
                            let solved_cribs =
                                plan.solve_k1(cfg, &k4_ct, k2, &k1_req, &lm, &mut k1_sol[..p1]);
                            cfg.decrypt(&k4_ct, &k1_sol[..p1], k2, &mut pt_buf);
                            let tri = lm.score_trigrams(&pt_buf);
                            let ioc = calc_ioc(&pt_buf);
                            let combined = 25.0 * solved_cribs as f32 + tri + 1500.0 * ioc;
                            let cand = Candidate {
                                label: cfg.label.clone(),
                                p1,
                                p2: k2.len(),
                                k1_str: cfg.l1.shifts_to_key_str(&k1_sol[..p1]),
                                k2_str: cfg.l2.shifts_to_key_str(k2),
                                cribs: solved_cribs,
                                trigram: tri,
                                ioc,
                                combined,
                                pt: format_text_97(&pt_buf),
                            };
                            if solved_cribs == 24 {
                                exact_hits.push(cand.clone());
                            }
                            if solved_cribs > best_by_crib.cribs
                                || (solved_cribs == best_by_crib.cribs
                                    && tri > best_by_crib.trigram)
                            {
                                best_by_crib = cand.clone();
                            }
                            if combined > best_by_combined.combined {
                                best_by_combined = cand;
                            }
                        }
                    }
                };

                // p2 = 2
                for b in 0..26u8 {
                    eval_k2(&[a, b], &crib_r2_2);
                }
                // p2 = 3
                for b in 0..26u8 {
                    for c in 0..26u8 {
                        eval_k2(&[a, b, c], &crib_r2_3);
                    }
                }
                // p2 = 4
                for b in 0..26u8 {
                    for c in 0..26u8 {
                        for d in 0..26u8 {
                            eval_k2(&[a, b, c, d], &crib_r2_4);
                        }
                    }
                }
            }

            (exact_hits, best_by_crib, best_by_combined, k2_evals, pair_evals)
        }));
    }

    let mut part_a_exact_hits = Vec::new();
    let mut part_a_best_crib = Candidate::empty();
    let mut part_a_best_comb = Candidate::empty();
    let mut part_a_k2_evals = 0u64;
    let mut part_a_pair_evals = 0u64;

    for h in handles {
        let (hits, bc, bcomb, ke, pe) = h.join().unwrap();
        part_a_exact_hits.extend(hits);
        part_a_k2_evals += ke;
        part_a_pair_evals += pe;
        if bc.cribs > part_a_best_crib.cribs
            || (bc.cribs == part_a_best_crib.cribs && bc.trigram > part_a_best_crib.trigram)
        {
            part_a_best_crib = bc;
        }
        if bcomb.combined > part_a_best_comb.combined {
            part_a_best_comb = bcomb;
        }
    }
    let dt_a = t_part_a.elapsed().as_secs_f64();
    println!(
        "Part A (p2=2..4) done in {:.2}s | K2 keys tested: {} | (K2, p1) pairs: {} | Exact 24/24 hits: {}",
        dt_a,
        part_a_k2_evals,
        part_a_pair_evals,
        part_a_exact_hits.len()
    );
    println!(
        "  Best by Cribs:    {} p1={} p2={} K1={} K2={} | cribs={}/24 tri={:.1} ioc={:.4}",
        part_a_best_crib.label,
        part_a_best_crib.p1,
        part_a_best_crib.p2,
        part_a_best_crib.k1_str,
        part_a_best_crib.k2_str,
        part_a_best_crib.cribs,
        part_a_best_crib.trigram,
        part_a_best_crib.ioc
    );
    println!("    PT: {}", part_a_best_crib.pt);
    println!(
        "  Best by Combined: {} p1={} p2={} K1={} K2={} | cribs={}/24 tri={:.1} ioc={:.4}",
        part_a_best_comb.label,
        part_a_best_comb.p1,
        part_a_best_comb.p2,
        part_a_best_comb.k1_str,
        part_a_best_comb.k2_str,
        part_a_best_comb.cribs,
        part_a_best_comb.trigram,
        part_a_best_comb.ioc
    );
    println!("    PT: {}", part_a_best_comb.pt);

    // Bonus Exact 24/24 Sweep for p2 = 5 (26^5 = 11,881,376 keys x 18 configs = 213.86M K2 keys!)
    println!("\n=== Part A Bonus: Exact 24/24 Exhaustive Sweep (p2 = 5 x p1 in {{2..14}}, 18 configs) ===");
    let t_part_a5 = Instant::now();
    let next_unit5 = Arc::new(AtomicUsize::new(0));
    let mut handles5 = Vec::with_capacity(NUM_THREADS);
    for _tid in 0..NUM_THREADS {
        let configs = Arc::clone(&configs);
        let plans = Arc::clone(&plans);
        let lm = Arc::clone(&lm);
        let next_unit5 = Arc::clone(&next_unit5);

        handles5.push(thread::spawn(move || {
            let mut exact_hits: Vec<Candidate> = Vec::new();
            let mut k2_evals = 0u64;
            let mut k1_req = [0u8; 24];
            let mut k1_sol = [0u8; 15];
            let mut pt_buf = [0u8; N];
            let mut crib_r2_5 = [0usize; 24];
            for (j, &(pos, _)) in CRIBS.iter().enumerate() {
                crib_r2_5[j] = pos % 5;
            }

            loop {
                let u = next_unit5.fetch_add(1, Ordering::Relaxed);
                if u >= total_units {
                    break;
                }
                let cfg_idx = u / 26;
                let a = (u % 26) as u8;
                let cfg = &configs[cfg_idx];

                for b in 0..26u8 {
                    for c in 0..26u8 {
                        for d in 0..26u8 {
                            for e in 0..26u8 {
                                let k2 = [a, b, c, d, e];
                                k2_evals += 1;
                                for j in 0..24 {
                                    k1_req[j] = unsafe {
                                        *cfg.req_k1
                                            .get_unchecked(j)
                                            .get_unchecked(*k2.get_unchecked(*crib_r2_5.get_unchecked(j)) as usize)
                                    };
                                }
                                for p1 in 2..=14usize {
                                    let plan = &plans[p1];
                                    if plan.is_exact_24(&k1_req) {
                                        let solved_cribs = plan.solve_k1(
                                            cfg,
                                            &k4_ct,
                                            &k2,
                                            &k1_req,
                                            &lm,
                                            &mut k1_sol[..p1],
                                        );
                                        cfg.decrypt(&k4_ct, &k1_sol[..p1], &k2, &mut pt_buf);
                                        let tri = lm.score_trigrams(&pt_buf);
                                        let ioc = calc_ioc(&pt_buf);
                                        let combined =
                                            25.0 * solved_cribs as f32 + tri + 1500.0 * ioc;
                                        exact_hits.push(Candidate {
                                            label: cfg.label.clone(),
                                            p1,
                                            p2: 5,
                                            k1_str: cfg.l1.shifts_to_key_str(&k1_sol[..p1]),
                                            k2_str: cfg.l2.shifts_to_key_str(&k2),
                                            cribs: solved_cribs,
                                            trigram: tri,
                                            ioc,
                                            combined,
                                            pt: format_text_97(&pt_buf),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (exact_hits, k2_evals)
        }));
    }
    let mut part_a5_hits = Vec::new();
    let mut part_a5_k2_evals = 0u64;
    for h in handles5 {
        let (hits, ke) = h.join().unwrap();
        part_a5_hits.extend(hits);
        part_a5_k2_evals += ke;
    }
    let dt_a5 = t_part_a5.elapsed().as_secs_f64();
    println!(
        "Part A Bonus (p2=5) done in {:.2}s | K2 keys tested: {} | Exact 24/24 hits: {}",
        dt_a5,
        part_a5_k2_evals,
        part_a5_hits.len()
    );
    for hit in &part_a5_hits {
        println!(
            "  [24/24 HIT] {} p1={} p2={} K1={} K2={} tri={:.1} ioc={:.4} PT={}",
            hit.label, hit.p1, hit.p2, hit.k1_str, hit.k2_str, hit.trigram, hit.ioc, hit.pt
        );
    }

    // =========================================================================
    // PART B: 16-Thread Trigram SA for p1, p2 in 5..=12 across all 18 configs
    // =========================================================================
    println!("\n=== Part B: 16-Thread Trigram SA (p1, p2 in 5..=12, 18 configs = 1,152 tasks) ===");
    let t_part_b = Instant::now();

    let mut tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(18 * 8 * 8);
    for cfg_idx in 0..configs.len() {
        for p1 in 5..=12usize {
            for p2 in 5..=12usize {
                tasks.push((cfg_idx, p1, p2));
            }
        }
    }
    let tasks = Arc::new(tasks);
    let next_task = Arc::new(AtomicUsize::new(0));

    let restarts_per_task = 6usize;
    let steps_per_restart = 25_000usize; // 150,000 SA steps per task -> 172.8M total SA states

    let mut handles_b = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let configs = Arc::clone(&configs);
        let plans = Arc::clone(&plans);
        let lm = Arc::clone(&lm);
        let tasks = Arc::clone(&tasks);
        let next_task = Arc::clone(&next_task);

        handles_b.push(thread::spawn(move || {
            let mut top_cands: Vec<Candidate> = Vec::new();
            let mut best_by_crib = Candidate::empty();
            let mut total_exact = 0usize;
            let mut total_evals = 0u64;

            loop {
                let idx = next_task.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let (cfg_idx, p1, p2) = tasks[idx];
                let cfg = &configs[cfg_idx];
                let plan = &plans[p1];
                let seed = 0x70_0000_0001u64
                    .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_add(tid as u64);

                let (cand, hits, evals) = run_sa_single(
                    cfg,
                    &k4_ct,
                    plan,
                    p2,
                    &lm,
                    restarts_per_task,
                    steps_per_restart,
                    seed,
                );
                total_exact += hits;
                total_evals += evals;

                if cand.cribs > best_by_crib.cribs
                    || (cand.cribs == best_by_crib.cribs && cand.trigram > best_by_crib.trigram)
                {
                    best_by_crib = cand.clone();
                }

                top_cands.push(cand);
                if top_cands.len() > 20 {
                    top_cands.sort_by(|a, b| b.combined.partial_cmp(&a.combined).unwrap());
                    top_cands.truncate(10);
                }
            }
            (top_cands, best_by_crib, total_exact, total_evals)
        }));
    }

    let mut all_top_b = Vec::new();
    let mut part_b_best_crib = Candidate::empty();
    let mut part_b_exact = 0usize;
    let mut part_b_evals = 0u64;

    for h in handles_b {
        let (tc, bc, ex, ev) = h.join().unwrap();
        all_top_b.extend(tc);
        part_b_exact += ex;
        part_b_evals += ev;
        if bc.cribs > part_b_best_crib.cribs
            || (bc.cribs == part_b_best_crib.cribs && bc.trigram > part_b_best_crib.trigram)
        {
            part_b_best_crib = bc;
        }
    }
    all_top_b.sort_by(|a, b| b.combined.partial_cmp(&a.combined).unwrap());
    let dt_b = t_part_b.elapsed().as_secs_f64();

    println!(
        "Part B (SA p1,p2=5..12) done in {:.2}s | SA states evaluated: {} | Exact 24/24 hits: {}",
        dt_b, part_b_evals, part_b_exact
    );
    println!(
        "  Best by Cribs: {} p1={} p2={} K1={} K2={} | cribs={}/24 tri={:.1} ioc={:.4}",
        part_b_best_crib.label,
        part_b_best_crib.p1,
        part_b_best_crib.p2,
        part_b_best_crib.k1_str,
        part_b_best_crib.k2_str,
        part_b_best_crib.cribs,
        part_b_best_crib.trigram,
        part_b_best_crib.ioc
    );
    println!("    PT: {}", part_b_best_crib.pt);

    println!("\n  Top 5 Part B SA Candidates (by Combined Score):");
    for (rank, c) in all_top_b.iter().take(5).enumerate() {
        println!(
            "  #{}: {} p1={} p2={} K1={} K2={} | cribs={}/24 tri={:.1} ioc={:.4} comb={:.1}",
            rank + 1,
            c.label,
            c.p1,
            c.p2,
            c.k1_str,
            c.k2_str,
            c.cribs,
            c.trigram,
            c.ioc,
            c.combined
        );
        println!("      PT: {}", c.pt);
    }

    let dt_total = t_total.elapsed().as_secs_f64();
    println!("\n=================================================================");
    println!("H70 SUMMARY");
    println!("  Total Runtime: {:.2}s (Part A p2=2..4: {:.2}s, Bonus p2=5: {:.2}s, Part B SA: {:.2}s)", dt_total, dt_a, dt_a5, dt_b);
    println!("  Part A (p2=2..4) K2 keys: {} | (K2, p1) pairs: {} | Exact 24/24: {}", part_a_k2_evals, part_a_pair_evals, part_a_exact_hits.len());
    println!("  Part A Bonus (p2=5) K2 keys: {} | Exact 24/24: {}", part_a5_k2_evals, part_a5_hits.len());
    println!("  Part B (SA p1,p2=5..12) states: {} | Exact 24/24: {}", part_b_evals, part_b_exact);
    let overall_best_crib = if part_b_best_crib.cribs >= part_a_best_crib.cribs {
        &part_b_best_crib
    } else {
        &part_a_best_crib
    };
    let overall_best_tri = all_top_b
        .first()
        .map(|c| c.trigram)
        .unwrap_or(f32::NEG_INFINITY)
        .max(part_a_best_comb.trigram);
    println!(
        "  Overall crib_best: {}/24 | Best Trigram LL: {:.1} (vs K3 English {:.1}) | IoC: {:.4}",
        overall_best_crib.cribs, overall_best_tri, k3_tri, overall_best_crib.ioc
    );
    println!("=================================================================");
}
