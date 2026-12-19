use std::sync::atomic::{AtomicU64, Ordering};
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

// Top-150 English trigrams (trigram, frequency in percent)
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
    tri_logp: Vec<f32>,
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
    if n < 2 {
        0.0
    } else {
        (num as f64) / ((n * (n - 1)) as f64)
    }
}

fn str_to_u8(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b - b'A').collect()
}

fn u8_to_string(v: &[u8]) -> String {
    v.iter().map(|&c| (c + b'A') as char).collect()
}

// Fast xorshift64* PRNG
#[derive(Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng {
            state: seed.wrapping_add(0x9E3779B97F4A7C15),
        }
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
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
}

// Polyalphabetic substitution modes
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubMode {
    Vigenere = 0,
    Beaufort = 1,
    VarBeaufort = 2,
    QuagmireIII = 3,
}

impl SubMode {
    const ALL: [SubMode; 4] = [
        SubMode::Vigenere,
        SubMode::Beaufort,
        SubMode::VarBeaufort,
        SubMode::QuagmireIII,
    ];
    fn name(&self) -> &'static str {
        match self {
            SubMode::Vigenere => "Vig",
            SubMode::Beaufort => "Beau",
            SubMode::VarBeaufort => "VarBeau",
            SubMode::QuagmireIII => "Quag3",
        }
    }
}

// Precomputed substitution tables for O(1) lookup:
// key_tbl[mode][pt][ct] -> k in 0..26
// dec_tbl[mode][ct][k] -> pt in 0..26
// enc_tbl[mode][pt][k] -> ct in 0..26
struct SubTables {
    key_tbl: [[[u8; 26]; 26]; 4],
    dec_tbl: [[[u8; 26]; 26]; 4],
    enc_tbl: [[[u8; 26]; 26]; 4],
}

impl SubTables {
    fn new() -> Self {
        let mut ka_idx = [0usize; 26];
        let mut ka_chr = [0u8; 26];
        for (i, b) in KRYPTOS_ALPHA_STR.bytes().enumerate() {
            let c = (b - b'A') as usize;
            ka_idx[c] = i;
            ka_chr[i] = c as u8;
        }

        let mut key_tbl = [[[0u8; 26]; 26]; 4];
        let mut dec_tbl = [[[0u8; 26]; 26]; 4];
        let mut enc_tbl = [[[0u8; 26]; 26]; 4];

        for pt in 0..26usize {
            for k in 0..26usize {
                // 0: Vigenere: ct = (pt + k) % 26
                let ct0 = (pt + k) % 26;
                enc_tbl[0][pt][k] = ct0 as u8;
                dec_tbl[0][ct0][k] = pt as u8;
                key_tbl[0][pt][ct0] = k as u8;

                // 1: Beaufort: ct = (k - pt) % 26
                let ct1 = (k + 26 - pt) % 26;
                enc_tbl[1][pt][k] = ct1 as u8;
                dec_tbl[1][ct1][k] = pt as u8;
                key_tbl[1][pt][ct1] = k as u8;

                // 2: VarBeaufort: ct = (pt - k) % 26
                let ct2 = (pt + 26 - k) % 26;
                enc_tbl[2][pt][k] = ct2 as u8;
                dec_tbl[2][ct2][k] = pt as u8;
                key_tbl[2][pt][ct2] = k as u8;

                // 3: Quagmire III (KRYPTOS alphabet): pos(ct) = (pos(pt) + k) % 26
                let ct3 = ka_chr[(ka_idx[pt] + k) % 26] as usize;
                enc_tbl[3][pt][k] = ct3 as u8;
                dec_tbl[3][ct3][k] = pt as u8;
                key_tbl[3][pt][ct3] = k as u8;
            }
        }

        SubTables {
            key_tbl,
            dec_tbl,
            enc_tbl,
        }
    }
}

// Transposition representation:
// Forward encryption: out[k] = in[enc_map[k]]
// Inverse decryption: in[i] = out[dec_map[i]]  (where dec_map[enc_map[k]] = k)
fn invert_map(enc_map: &[usize; N]) -> [usize; N] {
    let mut dec_map = [0usize; N];
    for k in 0..N {
        dec_map[enc_map[k]] = k;
    }
    dec_map
}

// Standard columnar transposition: write row-by-row into grid of width w,
// read column perm[0], perm[1], ..., perm[w-1] top-to-bottom.
#[inline(always)]
fn build_columnar_maps(w: usize, perm: &[usize], enc_map: &mut [usize; N], dec_map: &mut [usize; N]) {
    let mut out_idx = 0usize;
    for &col in &perm[..w] {
        let mut pos = col;
        while pos < N {
            enc_map[out_idx] = pos;
            dec_map[pos] = out_idx;
            out_idx += 1;
            pos += w;
        }
    }
}

// K3-style matrix rotation map for padded length L (98, 99, 100) with dimensions (rows, cols).
// Plaintext chars 0..97 are written row-major into the rows x cols grid; cells >= 97 are empty/skipped.
// rot_type:
//   0 = 90 deg CW (K3 standard: cols 0..C, rows R-1..0)
//   1 = 90 deg CCW (cols C-1..0, rows 0..R)
//   2 = Transpose (cols 0..C, rows 0..R)
fn build_matrix_rot_enc(rows: usize, cols: usize, rot_type: u8) -> [usize; N] {
    let mut enc = [0usize; N];
    let mut out = 0usize;
    match rot_type {
        0 => {
            for c in 0..cols {
                for r in (0..rows).rev() {
                    let pos = r * cols + c;
                    if pos < N {
                        enc[out] = pos;
                        out += 1;
                    }
                }
            }
        }
        1 => {
            for c in (0..cols).rev() {
                for r in 0..rows {
                    let pos = r * cols + c;
                    if pos < N {
                        enc[out] = pos;
                        out += 1;
                    }
                }
            }
        }
        _ => {
            for c in 0..cols {
                for r in 0..rows {
                    let pos = r * cols + c;
                    if pos < N {
                        enc[out] = pos;
                        out += 1;
                    }
                }
            }
        }
    }
    assert_eq!(out, N);
    enc
}

// Compose two forward maps: first apply m1, then apply m2.
// out[k] = m1_out[m2[k]] = in[m1[m2[k]]]
fn compose_enc(m1: &[usize; N], m2: &[usize; N]) -> [usize; N] {
    let mut res = [0usize; N];
    for k in 0..N {
        res[k] = m1[m2[k]];
    }
    res
}

struct MatrixMap {
    name: String,
    dec_map: [usize; N],
}

fn build_k3_matrix_maps() -> Vec<MatrixMap> {
    let mut maps = Vec::new();
    let specs: &[(&str, usize, usize, &[u8])] = &[
        // L = 98
        ("98:7x14", 7, 14, &[0, 1, 2]),
        ("98:14x7", 14, 7, &[0, 1, 2]),
        // L = 99
        ("99:9x11", 9, 11, &[0, 1, 2]),
        ("99:11x9", 11, 9, &[0, 1, 2]),
        // L = 100
        ("100:10x10", 10, 10, &[0, 1, 2]),
        ("100:5x20", 5, 20, &[0, 1]),
        ("100:20x5", 20, 5, &[0, 1]),
        ("100:4x25", 4, 25, &[0, 1]),
        ("100:25x4", 25, 4, &[0, 1]),
    ];
    let rot_names = ["CW", "CCW", "T"];
    for &(label, r, c, rots) in specs {
        for &rt in rots {
            let enc = build_matrix_rot_enc(r, c, rt);
            maps.push(MatrixMap {
                name: format!("{}-{}", label, rot_names[rt as usize]),
                dec_map: invert_map(&enc),
            });
        }
    }
    // Double K3-style 90 deg CW rotations
    let double_specs: &[(&str, (usize, usize), (usize, usize))] = &[
        ("98:7x14->14x7-2CW", (7, 14), (14, 7)),
        ("98:14x7->7x14-2CW", (14, 7), (7, 14)),
        ("99:9x11->11x9-2CW", (9, 11), (11, 9)),
        ("99:11x9->9x11-2CW", (11, 9), (9, 11)),
        ("100:5x20->10x10-2CW", (5, 20), (10, 10)),
        ("100:10x10->5x20-2CW", (10, 10), (5, 20)),
        ("100:4x25->10x10-2CW", (4, 25), (10, 10)),
        ("100:10x10->4x25-2CW", (10, 10), (4, 25)),
    ];
    for &(label, (r1, c1), (r2, c2)) in double_specs {
        let m1 = build_matrix_rot_enc(r1, c1, 0);
        let m2 = build_matrix_rot_enc(r2, c2, 0);
        let enc = compose_enc(&m1, &m2);
        maps.push(MatrixMap {
            name: label.to_string(),
            dec_map: invert_map(&enc),
        });
    }
    maps
}

// Encrypt PT -> Trans1 -> PolySub(p, mode, key) -> Trans2 -> CT
fn encrypt_sandwich(
    pt: &[u8; N],
    t1_enc: &[usize; N],
    t2_enc: &[usize; N],
    mode: SubMode,
    key: &[u8],
    sub: &SubTables,
) -> [u8; N] {
    let p = key.len();
    let m = mode as usize;
    let mut m2 = [0u8; N];
    for i in 0..N {
        let m1_i = pt[t1_enc[i]] as usize;
        m2[i] = sub.enc_tbl[m][m1_i][key[i % p] as usize];
    }
    let mut ct = [0u8; N];
    for k in 0..N {
        ct[k] = m2[t2_enc[k]];
    }
    ct
}

// Analytical optimal key solver + full decryption + scoring for Trans1 -> PolySub(p) -> Trans2.
// Given t1_dec (PT[j] = M1[t1_dec[j]]) and t2_dec (M2[i] = CT[t2_dec[i]]):
// Returns (objective_score, crib_matches, tri_ll, ioc, key[0..p], pt[0..97])
#[inline(always)]
fn eval_sandwich(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    t1_dec: &[usize; N],
    t2_dec: &[usize; N],
    p: usize,
    mode: SubMode,
    sub: &SubTables,
    lm: &LangModel,
    pt_out: &mut [u8; N],
    key_out: &mut [u8; 16],
) -> (f32, u8, f32, f64) {
    let m = mode as usize;
    let key_tbl = &sub.key_tbl[m];
    let dec_tbl = &sub.dec_tbl[m];

    // Step 1: Vote on required key per residue class from the 24 cribs
    let mut votes = [[0u8; 26]; 12];
    let mut max_v = [0u8; 12];
    let mut best_k = [0u8; 12];
    let mut has_tie = [false; 12];

    for &(j, pt_c) in cribs {
        let i = unsafe { *t1_dec.get_unchecked(j) };
        let r = i % p;
        let ct_c = unsafe { *ct.get_unchecked(*t2_dec.get_unchecked(i)) };
        let req_k = unsafe { *key_tbl.get_unchecked(pt_c as usize).get_unchecked(ct_c as usize) };
        let v = votes[r][req_k as usize] + 1;
        votes[r][req_k as usize] = v;
        if v > max_v[r] {
            max_v[r] = v;
            best_k[r] = req_k;
            has_tie[r] = false;
        } else if v == max_v[r] {
            has_tie[r] = true;
        }
    }

    let mut crib_matches: u8 = 0;
    for r in 0..p {
        crib_matches += max_v[r];
    }

    // Step 2: For residue classes with 0 crib votes or tied max votes, break ties using unigram LL
    for r in 0..p {
        if max_v[r] == 0 {
            let mut best_u = -1e30f32;
            let mut bk = 0u8;
            for k in 0..26usize {
                let mut u = 0.0f32;
                let mut i = r;
                while i < N {
                    let ct_c = unsafe { *ct.get_unchecked(*t2_dec.get_unchecked(i)) };
                    let pt_c = unsafe { *dec_tbl.get_unchecked(ct_c as usize).get_unchecked(k) };
                    u += unsafe { *lm.uni_logp.get_unchecked(pt_c as usize) };
                    i += p;
                }
                if u > best_u {
                    best_u = u;
                    bk = k as u8;
                }
            }
            best_k[r] = bk;
        } else if has_tie[r] {
            let mv = max_v[r];
            let mut best_u = -1e30f32;
            let mut bk = best_k[r];
            for k in 0..26usize {
                if votes[r][k] == mv {
                    let mut u = 0.0f32;
                    let mut i = r;
                    while i < N {
                        let ct_c = unsafe { *ct.get_unchecked(*t2_dec.get_unchecked(i)) };
                        let pt_c = unsafe { *dec_tbl.get_unchecked(ct_c as usize).get_unchecked(k) };
                        u += unsafe { *lm.uni_logp.get_unchecked(pt_c as usize) };
                        i += p;
                    }
                    if u > best_u {
                        best_u = u;
                        bk = k as u8;
                    }
                }
            }
            best_k[r] = bk;
        }
        key_out[r] = best_k[r];
    }

    // Step 3: Decrypt all 97 chars into pt_out
    // PT[j] = M1[i] = dec_tbl[CT[t2_dec[i]]][best_k[i % p]] where i = t1_dec[j]
    for j in 0..N {
        let i = unsafe { *t1_dec.get_unchecked(j) };
        let ct_c = unsafe { *ct.get_unchecked(*t2_dec.get_unchecked(i)) };
        let k = unsafe { *best_k.get_unchecked(i % p) };
        unsafe {
            *pt_out.get_unchecked_mut(j) =
                *dec_tbl.get_unchecked(ct_c as usize).get_unchecked(k as usize);
        }
    }

    let tri_ll = lm.score_slice(pt_out);
    let ioc = ioc_slice(pt_out);
    let obj = (crib_matches as f32) * 35.0 + tri_ll + (ioc as f32) * 1500.0;
    (obj, crib_matches, tri_ll, ioc)
}

// Fast crib-only prefilter for exhaustive search (Part B w=5,6,7)
#[inline(always)]
fn fast_crib_count(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    t1_dec: &[usize; N],
    t2_dec: &[usize; N],
    p: usize,
    mode: SubMode,
    sub: &SubTables,
) -> u8 {
    let key_tbl = &sub.key_tbl[mode as usize];
    let mut votes = [[0u8; 26]; 12];
    let mut max_v = [0u8; 12];
    for &(j, pt_c) in cribs {
        let i = unsafe { *t1_dec.get_unchecked(j) };
        let r = i % p;
        let ct_c = unsafe { *ct.get_unchecked(*t2_dec.get_unchecked(i)) };
        let req_k = unsafe { *key_tbl.get_unchecked(pt_c as usize).get_unchecked(ct_c as usize) };
        let v = votes[r][req_k as usize] + 1;
        votes[r][req_k as usize] = v;
        if v > max_v[r] {
            max_v[r] = v;
        }
    }
    let mut sum = 0u8;
    for r in 0..p {
        sum += max_v[r];
    }
    sum
}

#[derive(Clone)]
struct Candidate {
    score: f32,
    cribs: u8,
    tri_ll: f32,
    ioc: f64,
    desc: String,
    key_str: String,
    pt_str: String,
}

impl Candidate {
    fn empty() -> Self {
        Candidate {
            score: -1e30,
            cribs: 0,
            tri_ll: -1e30,
            ioc: 0.0,
            desc: String::new(),
            key_str: String::new(),
            pt_str: String::new(),
        }
    }
}

fn shuffle_perm(perm: &mut [usize], rng: &mut Rng) {
    let w = perm.len();
    for i in (1..w).rev() {
        let j = rng.gen_usize(i + 1);
        perm.swap(i, j);
    }
}

fn mutate_perm(perm: &mut [usize], w: usize, rng: &mut Rng) {
    let r = rng.gen_usize(20);
    if r < 12 {
        // Random swap
        let a = rng.gen_usize(w);
        let mut b = rng.gen_usize(w - 1);
        if b >= a {
            b += 1;
        }
        perm.swap(a, b);
    } else if r < 16 {
        // Adjacent swap
        let a = rng.gen_usize(w - 1);
        perm.swap(a, a + 1);
    } else {
        // Remove and re-insert
        let a = rng.gen_usize(w);
        let mut b = rng.gen_usize(w - 1);
        if b >= a {
            b += 1;
        }
        let val = perm[a];
        if a < b {
            for idx in a..b {
                perm[idx] = perm[idx + 1];
            }
        } else {
            for idx in (b + 1..=a).rev() {
                perm[idx] = perm[idx - 1];
            }
        }
        perm[b] = val;
    }
}

// Run joint SA on Columnar(w1) -> PolySub(p, mode) -> Columnar(w2)
fn run_sa_double_col(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    w1: usize,
    w2: usize,
    p: usize,
    mode: SubMode,
    restarts: usize,
    steps: usize,
    seed: u64,
    sub: &SubTables,
    lm: &LangModel,
    counter: &AtomicU64,
) -> (Candidate, Candidate) {
    let mut rng = Rng::new(seed);
    let mut best_obj = Candidate::empty();
    let mut best_crib = Candidate::empty();

    let mut enc1 = [0usize; N];
    let mut dec1 = [0usize; N];
    let mut enc2 = [0usize; N];
    let mut dec2 = [0usize; N];
    let mut cand_enc1 = [0usize; N];
    let mut cand_dec1 = [0usize; N];
    let mut cand_enc2 = [0usize; N];
    let mut cand_dec2 = [0usize; N];

    let mut pt_buf = [0u8; N];
    let mut key_buf = [0u8; 16];

    let t_start = 42.0f32;
    let t_end = 1.2f32;
    let cool = (t_end / t_start).powf(1.0 / (steps as f32));

    let mut local_evals = 0u64;

    for _ in 0..restarts {
        let mut p1 = [0usize; 16];
        let mut p2 = [0usize; 16];
        for i in 0..w1 {
            p1[i] = i;
        }
        for i in 0..w2 {
            p2[i] = i;
        }
        shuffle_perm(&mut p1[..w1], &mut rng);
        shuffle_perm(&mut p2[..w2], &mut rng);

        build_columnar_maps(w1, &p1, &mut enc1, &mut dec1);
        build_columnar_maps(w2, &p2, &mut enc2, &mut dec2);

        let (mut cur_obj, cur_cribs, cur_tri, cur_ioc) =
            eval_sandwich(ct, cribs, &dec1, &dec2, p, mode, sub, lm, &mut pt_buf, &mut key_buf);
        local_evals += 1;

        if cur_obj > best_obj.score {
            best_obj = Candidate {
                score: cur_obj,
                cribs: cur_cribs,
                tri_ll: cur_tri,
                ioc: cur_ioc,
                desc: format!(
                    "Col({})->{}({})->Col({}) p1={:?} p2={:?}",
                    w1,
                    mode.name(),
                    p,
                    w2,
                    &p1[..w1],
                    &p2[..w2]
                ),
                key_str: u8_to_string(&key_buf[..p]),
                pt_str: u8_to_string(&pt_buf),
            };
        }
        if cur_cribs > best_crib.cribs
            || (cur_cribs == best_crib.cribs && cur_tri > best_crib.tri_ll)
        {
            best_crib = Candidate {
                score: cur_obj,
                cribs: cur_cribs,
                tri_ll: cur_tri,
                ioc: cur_ioc,
                desc: format!(
                    "Col({})->{}({})->Col({}) p1={:?} p2={:?}",
                    w1,
                    mode.name(),
                    p,
                    w2,
                    &p1[..w1],
                    &p2[..w2]
                ),
                key_str: u8_to_string(&key_buf[..p]),
                pt_str: u8_to_string(&pt_buf),
            };
        }

        let mut temp = t_start;
        let mut np1 = p1;
        let mut np2 = p2;

        for _ in 0..steps {
            let which = rng.gen_usize(20);
            let mut changed1 = false;
            let mut changed2 = false;
            if which < 9 {
                np1 = p1;
                mutate_perm(&mut np1, w1, &mut rng);
                build_columnar_maps(w1, &np1, &mut cand_enc1, &mut cand_dec1);
                changed1 = true;
            } else if which < 18 {
                np2 = p2;
                mutate_perm(&mut np2, w2, &mut rng);
                build_columnar_maps(w2, &np2, &mut cand_enc2, &mut cand_dec2);
                changed2 = true;
            } else {
                np1 = p1;
                np2 = p2;
                mutate_perm(&mut np1, w1, &mut rng);
                mutate_perm(&mut np2, w2, &mut rng);
                build_columnar_maps(w1, &np1, &mut cand_enc1, &mut cand_dec1);
                build_columnar_maps(w2, &np2, &mut cand_enc2, &mut cand_dec2);
                changed1 = true;
                changed2 = true;
            }

            let d1 = if changed1 { &cand_dec1 } else { &dec1 };
            let d2 = if changed2 { &cand_dec2 } else { &dec2 };

            let (new_obj, new_cribs, new_tri, new_ioc) =
                eval_sandwich(ct, cribs, d1, d2, p, mode, sub, lm, &mut pt_buf, &mut key_buf);
            local_evals += 1;

            let delta = new_obj - cur_obj;
            if delta >= 0.0 || rng.gen_f32() < (delta / temp).exp() {
                if changed1 {
                    p1 = np1;
                    dec1 = cand_dec1;
                }
                if changed2 {
                    p2 = np2;
                    dec2 = cand_dec2;
                }
                cur_obj = new_obj;

                if new_obj > best_obj.score {
                    best_obj = Candidate {
                        score: new_obj,
                        cribs: new_cribs,
                        tri_ll: new_tri,
                        ioc: new_ioc,
                        desc: format!(
                            "Col({})->{}({})->Col({}) p1={:?} p2={:?}",
                            w1,
                            mode.name(),
                            p,
                            w2,
                            &p1[..w1],
                            &p2[..w2]
                        ),
                        key_str: u8_to_string(&key_buf[..p]),
                        pt_str: u8_to_string(&pt_buf),
                    };
                }
                if new_cribs > best_crib.cribs
                    || (new_cribs == best_crib.cribs && new_tri > best_crib.tri_ll)
                {
                    best_crib = Candidate {
                        score: new_obj,
                        cribs: new_cribs,
                        tri_ll: new_tri,
                        ioc: new_ioc,
                        desc: format!(
                            "Col({})->{}({})->Col({}) p1={:?} p2={:?}",
                            w1,
                            mode.name(),
                            p,
                            w2,
                            &p1[..w1],
                            &p2[..w2]
                        ),
                        key_str: u8_to_string(&key_buf[..p]),
                        pt_str: u8_to_string(&pt_buf),
                    };
                }
            }
            temp *= cool;
        }
    }

    counter.fetch_add(local_evals, Ordering::Relaxed);
    (best_obj, best_crib)
}

// Next lexicographical permutation
fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 {
            return false;
        }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] {
        j -= 1;
    }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

// Part B: Exhaustive search for w = 5, 6, 7 with fixed K3-Matrix map
// forward_dir = true:  K3-Matrix -> PolySub(p) -> Columnar(w)
// forward_dir = false: Columnar(w) -> PolySub(p) -> K3-Matrix
fn run_exhaustive_k3_col(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    mat: &MatrixMap,
    forward_dir: bool,
    w: usize,
    p: usize,
    mode: SubMode,
    sub: &SubTables,
    lm: &LangModel,
    counter: &AtomicU64,
) -> (Candidate, Candidate) {
    let mut perm = [0usize; 12];
    for i in 0..w {
        perm[i] = i;
    }
    let mut col_enc = [0usize; N];
    let mut col_dec = [0usize; N];
    let mut pt_buf = [0u8; N];
    let mut key_buf = [0u8; 16];

    let mut best_obj = Candidate::empty();
    let mut best_crib = Candidate::empty();
    let mut local_evals = 0u64;

    // Fast crib threshold: only compute full trigram score if cribs >= max(10, best_crib - 3)
    // (or always when w <= 6)
    let use_prefilter = w >= 7;

    loop {
        build_columnar_maps(w, &perm, &mut col_enc, &mut col_dec);
        let (d1, d2) = if forward_dir {
            (&mat.dec_map, &col_dec)
        } else {
            (&col_dec, &mat.dec_map)
        };
        local_evals += 1;

        let do_full = if use_prefilter {
            let c = fast_crib_count(ct, cribs, d1, d2, p, mode, sub);
            c >= 12 || c + 2 >= best_crib.cribs
        } else {
            true
        };

        if do_full {
            let (obj, c, tri, ioc) =
                eval_sandwich(ct, cribs, d1, d2, p, mode, sub, lm, &mut pt_buf, &mut key_buf);
            if obj > best_obj.score {
                let desc = if forward_dir {
                    format!(
                        "K3({})->{}({})->Col({}) p={:?}",
                        mat.name,
                        mode.name(),
                        p,
                        w,
                        &perm[..w]
                    )
                } else {
                    format!(
                        "Col({})->{}({})->K3({}) p={:?}",
                        w,
                        mode.name(),
                        p,
                        mat.name,
                        &perm[..w]
                    )
                };
                best_obj = Candidate {
                    score: obj,
                    cribs: c,
                    tri_ll: tri,
                    ioc,
                    desc,
                    key_str: u8_to_string(&key_buf[..p]),
                    pt_str: u8_to_string(&pt_buf),
                };
            }
            if c > best_crib.cribs || (c == best_crib.cribs && tri > best_crib.tri_ll) {
                let desc = if forward_dir {
                    format!(
                        "K3({})->{}({})->Col({}) p={:?}",
                        mat.name,
                        mode.name(),
                        p,
                        w,
                        &perm[..w]
                    )
                } else {
                    format!(
                        "Col({})->{}({})->K3({}) p={:?}",
                        w,
                        mode.name(),
                        p,
                        mat.name,
                        &perm[..w]
                    )
                };
                best_crib = Candidate {
                    score: obj,
                    cribs: c,
                    tri_ll: tri,
                    ioc,
                    desc,
                    key_str: u8_to_string(&key_buf[..p]),
                    pt_str: u8_to_string(&pt_buf),
                };
            }
        }

        if !next_permutation(&mut perm[..w]) {
            break;
        }
    }

    counter.fetch_add(local_evals, Ordering::Relaxed);
    (best_obj, best_crib)
}

// Part B: SA for w = 8, 9, 10 with fixed K3-Matrix map
fn run_sa_k3_col(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    mat: &MatrixMap,
    forward_dir: bool,
    w: usize,
    p: usize,
    mode: SubMode,
    restarts: usize,
    steps: usize,
    seed: u64,
    sub: &SubTables,
    lm: &LangModel,
    counter: &AtomicU64,
) -> (Candidate, Candidate) {
    let mut rng = Rng::new(seed);
    let mut best_obj = Candidate::empty();
    let mut best_crib = Candidate::empty();

    let mut col_enc = [0usize; N];
    let mut col_dec = [0usize; N];
    let mut cand_enc = [0usize; N];
    let mut cand_dec = [0usize; N];
    let mut pt_buf = [0u8; N];
    let mut key_buf = [0u8; 16];

    let t_start = 40.0f32;
    let t_end = 1.2f32;
    let cool = (t_end / t_start).powf(1.0 / (steps as f32));

    let mut local_evals = 0u64;

    for _ in 0..restarts {
        let mut perm = [0usize; 12];
        for i in 0..w {
            perm[i] = i;
        }
        shuffle_perm(&mut perm[..w], &mut rng);
        build_columnar_maps(w, &perm, &mut col_enc, &mut col_dec);

        let (d1, d2) = if forward_dir {
            (&mat.dec_map, &col_dec)
        } else {
            (&col_dec, &mat.dec_map)
        };

        let (mut cur_obj, cur_c, cur_tri, cur_ioc) =
            eval_sandwich(ct, cribs, d1, d2, p, mode, sub, lm, &mut pt_buf, &mut key_buf);
        local_evals += 1;

        let make_desc = |pm: &[usize]| {
            if forward_dir {
                format!("K3({})->{}({})->Col({}) p={:?}", mat.name, mode.name(), p, w, pm)
            } else {
                format!("Col({})->{}({})->K3({}) p={:?}", w, mode.name(), p, mat.name, pm)
            }
        };

        if cur_obj > best_obj.score {
            best_obj = Candidate {
                score: cur_obj,
                cribs: cur_c,
                tri_ll: cur_tri,
                ioc: cur_ioc,
                desc: make_desc(&perm[..w]),
                key_str: u8_to_string(&key_buf[..p]),
                pt_str: u8_to_string(&pt_buf),
            };
        }
        if cur_c > best_crib.cribs || (cur_c == best_crib.cribs && cur_tri > best_crib.tri_ll) {
            best_crib = Candidate {
                score: cur_obj,
                cribs: cur_c,
                tri_ll: cur_tri,
                ioc: cur_ioc,
                desc: make_desc(&perm[..w]),
                key_str: u8_to_string(&key_buf[..p]),
                pt_str: u8_to_string(&pt_buf),
            };
        }

        let mut temp = t_start;
        for _ in 0..steps {
            let mut nperm = perm;
            mutate_perm(&mut nperm, w, &mut rng);
            build_columnar_maps(w, &nperm, &mut cand_enc, &mut cand_dec);

            let (nd1, nd2) = if forward_dir {
                (&mat.dec_map, &cand_dec)
            } else {
                (&cand_dec, &mat.dec_map)
            };

            let (new_obj, new_c, new_tri, new_ioc) =
                eval_sandwich(ct, cribs, nd1, nd2, p, mode, sub, lm, &mut pt_buf, &mut key_buf);
            local_evals += 1;

            let delta = new_obj - cur_obj;
            if delta >= 0.0 || rng.gen_f32() < (delta / temp).exp() {
                perm = nperm;
                col_dec = cand_dec;
                cur_obj = new_obj;

                if new_obj > best_obj.score {
                    best_obj = Candidate {
                        score: new_obj,
                        cribs: new_c,
                        tri_ll: new_tri,
                        ioc: new_ioc,
                        desc: make_desc(&perm[..w]),
                        key_str: u8_to_string(&key_buf[..p]),
                        pt_str: u8_to_string(&pt_buf),
                    };
                }
                if new_c > best_crib.cribs
                    || (new_c == best_crib.cribs && new_tri > best_crib.tri_ll)
                {
                    best_crib = Candidate {
                        score: new_obj,
                        cribs: new_c,
                        tri_ll: new_tri,
                        ioc: new_ioc,
                        desc: make_desc(&perm[..w]),
                        key_str: u8_to_string(&key_buf[..p]),
                        pt_str: u8_to_string(&pt_buf),
                    };
                }
            }
            temp *= cool;
        }
    }

    counter.fetch_add(local_evals, Ordering::Relaxed);
    (best_obj, best_crib)
}

fn verify_synthetic(sub: &SubTables, lm: &LangModel) -> bool {
    println!("=== Synthetic Roundtrip & SA Recovery Verification ===");
    let k3_vec = str_to_u8(K3_BENCH_97);
    let mut pt_true = [0u8; N];
    pt_true.copy_from_slice(&k3_vec);

    // Build synthetic 24 cribs at the exact K4 positions (21..34 and 63..74)
    let mut syn_cribs = [(0usize, 0u8); 24];
    for (idx, &(pos, _)) in CRIBS.iter().enumerate() {
        syn_cribs[idx] = (pos, pt_true[pos]);
    }

    let counter = AtomicU64::new(0);

    // Test 1: Columnar(7) -> Vigenere(7) -> Columnar(8)
    let p1_true = [3, 0, 5, 2, 6, 1, 4];
    let p2_true = [5, 1, 7, 3, 0, 6, 2, 4];
    let key_true = str_to_u8("KRYPTOS");
    let mut enc1 = [0usize; N];
    let mut dec1 = [0usize; N];
    let mut enc2 = [0usize; N];
    let mut dec2 = [0usize; N];
    build_columnar_maps(7, &p1_true, &mut enc1, &mut dec1);
    build_columnar_maps(8, &p2_true, &mut enc2, &mut dec2);

    let syn_ct1 = encrypt_sandwich(&pt_true, &enc1, &enc2, SubMode::Vigenere, &key_true, sub);
    let mut pt_check = [0u8; N];
    let mut key_check = [0u8; 16];
    let (_, c1, tri1, ioc1) = eval_sandwich(
        &syn_ct1,
        &syn_cribs,
        &dec1,
        &dec2,
        7,
        SubMode::Vigenere,
        sub,
        lm,
        &mut pt_check,
        &mut key_check,
    );
    let exact1 = pt_check == pt_true && c1 == 24;
    println!(
        "  [Roundtrip A] Col(7)->Vig(7)->Col(8): exact={} cribs={}/24 tri={:.1} ioc={:.4} key={}",
        exact1,
        c1,
        tri1,
        ioc1,
        u8_to_string(&key_check[..7])
    );

    // Run SA recovery on Test 1
    let (sa_best, _) = run_sa_double_col(
        &syn_ct1,
        &syn_cribs,
        7,
        8,
        7,
        SubMode::Vigenere,
        6,
        35_000,
        12345,
        sub,
        lm,
        &counter,
    );
    let sa_ok1 = sa_best.cribs == 24 && sa_best.pt_str == K3_BENCH_97;
    println!(
        "  [SA Recovery A] exact={} cribs={}/24 tri={:.1} ioc={:.4} key={} desc={}",
        sa_ok1, sa_best.cribs, sa_best.tri_ll, sa_best.ioc, sa_best.key_str, sa_best.desc
    );

    // Test 2: K3-Matrix(98:7x14-CW) -> QuagmireIII(6) -> Columnar(7)
    let k3_enc = build_matrix_rot_enc(7, 14, 0);
    let k3_dec = invert_map(&k3_enc);
    let mat = MatrixMap {
        name: "98:7x14-CW".to_string(),
        dec_map: k3_dec,
    };
    let p_col = [4, 1, 6, 0, 5, 2, 3];
    let key2 = str_to_u8("BERLIN");
    build_columnar_maps(7, &p_col, &mut enc2, &mut dec2);
    let syn_ct2 = encrypt_sandwich(&pt_true, &k3_enc, &enc2, SubMode::QuagmireIII, &key2, sub);

    let (ex_best, _) = run_exhaustive_k3_col(
        &syn_ct2,
        &syn_cribs,
        &mat,
        true,
        7,
        6,
        SubMode::QuagmireIII,
        sub,
        lm,
        &counter,
    );
    let ex_ok2 = ex_best.cribs == 24 && ex_best.pt_str == K3_BENCH_97;
    println!(
        "  [Exhaustive B] K3(98:7x14-CW)->Quag3(6)->Col(7): exact={} cribs={}/24 tri={:.1} ioc={:.4} key={}",
        ex_ok2, ex_best.cribs, ex_best.tri_ll, ex_best.ioc, ex_best.key_str
    );

    exact1 && sa_ok1 && ex_ok2
}

fn main() {
    let t0 = Instant::now();
    let lm = LangModel::new();
    let sub = SubTables::new();

    let k4_vec = str_to_u8(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    // Benchmarks
    let k3_b = str_to_u8(K3_BENCH_97);
    let k2_b = str_to_u8(K2_BENCH_97);
    let k1_b = str_to_u8(K1_BENCH_63);
    println!("================================================================");
    println!("H48: Rust 16-Thread Trigram-Scored SA for Trans1 -> PolySub -> Trans2");
    println!("================================================================");
    println!(
        "English Benchmarks: K3(97) tri={:.1} ioc={:.4} | K2(97) tri={:.1} ioc={:.4} | K1(63) tri={:.1} ioc={:.4}",
        lm.score_slice(&k3_b),
        ioc_slice(&k3_b),
        lm.score_slice(&k2_b),
        ioc_slice(&k2_b),
        lm.score_slice(&k1_b),
        ioc_slice(&k1_b),
    );
    println!(
        "K4 CT raw:          tri={:.1} ioc={:.4}",
        lm.score_slice(&k4_ct),
        ioc_slice(&k4_ct)
    );

    let ok = verify_synthetic(&sub, &lm);
    println!("Synthetic verification passed: {}\n", ok);
    assert!(ok, "Synthetic verification failed!");

    let total_states = AtomicU64::new(0);

    // =========================================================================
    // PART A: Columnar(w1) -> PolySub(p=3..12) -> Columnar(w2)
    // =========================================================================
    let t_part_a = Instant::now();
    let pairs: &[(usize, usize)] = &[
        (5, 7),
        (7, 5),
        (6, 7),
        (7, 6),
        (7, 7),
        (7, 8),
        (8, 7),
        (8, 9),
        (7, 14),
    ];

    let mut tasks_a: Vec<(usize, usize, usize, SubMode, usize, usize)> = Vec::new();
    for &(w1, w2) in pairs {
        // Scale SA budget slightly higher for larger widths
        let (restarts, steps) = if w2 == 14 || (w1 == 8 && w2 == 9) {
            (6, 45_000)
        } else {
            (4, 30_000)
        };
        for p in 3..=12usize {
            for &mode in &SubMode::ALL {
                tasks_a.push((w1, w2, p, mode, restarts, steps));
            }
        }
    }

    let mut results_a: Vec<(Candidate, Candidate)> = Vec::new();
    thread::scope(|s| {
        let mut handles = Vec::new();
        let chunk_size = (tasks_a.len() + NUM_THREADS - 1) / NUM_THREADS;
        for (tid, chunk) in tasks_a.chunks(chunk_size).enumerate() {
            let ct_ref = &k4_ct;
            let sub_ref = &sub;
            let lm_ref = &lm;
            let cnt_ref = &total_states;
            handles.push(s.spawn(move || {
                let mut local_res = Vec::with_capacity(chunk.len());
                for (idx, &(w1, w2, p, mode, restarts, steps)) in chunk.iter().enumerate() {
                    let seed = ((tid as u64) << 32)
                        ^ ((idx as u64) << 16)
                        ^ ((w1 as u64) << 8)
                        ^ (w2 as u64)
                        ^ ((p as u64) << 24)
                        ^ ((mode as u64) << 48)
                        ^ 0xA5A5_5A5A_1234_5678;
                    let res = run_sa_double_col(
                        ct_ref,
                        &CRIBS,
                        w1,
                        w2,
                        p,
                        mode,
                        restarts,
                        steps,
                        seed,
                        sub_ref,
                        lm_ref,
                        cnt_ref,
                    );
                    local_res.push(res);
                }
                local_res
            }));
        }
        for h in handles {
            results_a.extend(h.join().unwrap());
        }
    });

    let states_a = total_states.load(Ordering::Relaxed);
    let dt_a = t_part_a.elapsed().as_secs_f64();

    let mut all_a_obj: Vec<Candidate> = results_a.iter().map(|(a, _)| a.clone()).collect();
    let mut all_a_crib: Vec<Candidate> = results_a.iter().map(|(_, b)| b.clone()).collect();
    all_a_obj.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
    all_a_crib.sort_by(|x, y| {
        y.cribs
            .cmp(&x.cribs)
            .then_with(|| y.tri_ll.partial_cmp(&x.tri_ll).unwrap())
    });

    println!(
        "=== Part A: Columnar(w1) -> PolySub(3..12) -> Columnar(w2) ==="
    );
    println!(
        "Evaluated: {} states in {:.2}s ({:.2}M states/s)",
        states_a,
        dt_a,
        (states_a as f64) / dt_a / 1e6
    );
    println!("Top 5 by Objective (crib + tri_ll + ioc):");
    for (i, c) in all_a_obj.iter().take(5).enumerate() {
        println!(
            "  #{}: cribs={:2}/24 tri={:6.1} ioc={:.4} score={:7.1} | {} | key={}",
            i + 1,
            c.cribs,
            c.tri_ll,
            c.ioc,
            c.score,
            c.desc,
            c.key_str
        );
        println!("      PT: {}", c.pt_str);
    }
    println!("Top 5 by Crib Count:");
    for (i, c) in all_a_crib.iter().take(5).enumerate() {
        println!(
            "  #{}: cribs={:2}/24 tri={:6.1} ioc={:.4} score={:7.1} | {} | key={}",
            i + 1,
            c.cribs,
            c.tri_ll,
            c.ioc,
            c.score,
            c.desc,
            c.key_str
        );
        println!("      PT: {}", c.pt_str);
    }

    let high_crib_a: Vec<&Candidate> = all_a_crib.iter().filter(|c| c.cribs >= 22).collect();
    println!("Part A candidates with cribs >= 22: {}\n", high_crib_a.len());

    // =========================================================================
    // PART B: K3-Matrix-Rotation(98/99/100) <-> PolySub(3..12) <-> Columnar(5..10)
    // =========================================================================
    let t_part_b = Instant::now();
    let k3_maps = build_k3_matrix_maps();
    println!(
        "=== Part B: K3-Matrix-Rotation ({} maps, 98/99/100) <-> PolySub(3..12) <-> Columnar(5..10) ===",
        k3_maps.len()
    );

    // Tasks: (map_idx, forward_dir, w, p, mode)
    let mut tasks_b: Vec<(usize, bool, usize, usize, SubMode)> = Vec::new();
    for m_idx in 0..k3_maps.len() {
        for &fwd in &[true, false] {
            for w in 5..=10usize {
                for p in 3..=12usize {
                    for &mode in &SubMode::ALL {
                        tasks_b.push((m_idx, fwd, w, p, mode));
                    }
                }
            }
        }
    }

    let mut results_b: Vec<(Candidate, Candidate)> = Vec::new();
    thread::scope(|s| {
        let mut handles = Vec::new();
        let chunk_size = (tasks_b.len() + NUM_THREADS - 1) / NUM_THREADS;
        for (tid, chunk) in tasks_b.chunks(chunk_size).enumerate() {
            let ct_ref = &k4_ct;
            let sub_ref = &sub;
            let lm_ref = &lm;
            let maps_ref = &k3_maps;
            let cnt_ref = &total_states;
            handles.push(s.spawn(move || {
                let mut local_res = Vec::with_capacity(chunk.len());
                for (idx, &(m_idx, fwd, w, p, mode)) in chunk.iter().enumerate() {
                    let mat = &maps_ref[m_idx];
                    let res = if w <= 7 {
                        run_exhaustive_k3_col(
                            ct_ref, &CRIBS, mat, fwd, w, p, mode, sub_ref, lm_ref, cnt_ref,
                        )
                    } else {
                        let (restarts, steps) = match w {
                            8 => (2, 1800),
                            9 => (2, 2400),
                            _ => (2, 3000),
                        };
                        let seed = ((tid as u64) << 32)
                            ^ ((idx as u64) << 16)
                            ^ ((m_idx as u64) << 8)
                            ^ (w as u64)
                            ^ ((p as u64) << 24)
                            ^ 0x55AA_AA55_8765_4321;
                        run_sa_k3_col(
                            ct_ref, &CRIBS, mat, fwd, w, p, mode, restarts, steps, seed, sub_ref,
                            lm_ref, cnt_ref,
                        )
                    };
                    local_res.push(res);
                }
                local_res
            }));
        }
        for h in handles {
            results_b.extend(h.join().unwrap());
        }
    });

    let states_total = total_states.load(Ordering::Relaxed);
    let states_b = states_total - states_a;
    let dt_b = t_part_b.elapsed().as_secs_f64();

    let mut all_b_obj: Vec<Candidate> = results_b.iter().map(|(a, _)| a.clone()).collect();
    let mut all_b_crib: Vec<Candidate> = results_b.iter().map(|(_, b)| b.clone()).collect();
    all_b_obj.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
    all_b_crib.sort_by(|x, y| {
        y.cribs
            .cmp(&x.cribs)
            .then_with(|| y.tri_ll.partial_cmp(&x.tri_ll).unwrap())
    });

    println!(
        "Evaluated: {} states in {:.2}s ({:.2}M states/s) [w=5..7 EXHAUSTIVE, w=8..10 SA]",
        states_b,
        dt_b,
        (states_b as f64) / dt_b / 1e6
    );
    println!("Top 5 by Objective (crib + tri_ll + ioc):");
    for (i, c) in all_b_obj.iter().take(5).enumerate() {
        println!(
            "  #{}: cribs={:2}/24 tri={:6.1} ioc={:.4} score={:7.1} | {} | key={}",
            i + 1,
            c.cribs,
            c.tri_ll,
            c.ioc,
            c.score,
            c.desc,
            c.key_str
        );
        println!("      PT: {}", c.pt_str);
    }
    println!("Top 5 by Crib Count:");
    for (i, c) in all_b_crib.iter().take(5).enumerate() {
        println!(
            "  #{}: cribs={:2}/24 tri={:6.1} ioc={:.4} score={:7.1} | {} | key={}",
            i + 1,
            c.cribs,
            c.tri_ll,
            c.ioc,
            c.score,
            c.desc,
            c.key_str
        );
        println!("      PT: {}", c.pt_str);
    }

    let high_crib_b: Vec<&Candidate> = all_b_crib.iter().filter(|c| c.cribs >= 22).collect();
    println!("Part B candidates with cribs >= 22: {}\n", high_crib_b.len());

    // Overall summary
    let dt_total = t0.elapsed().as_secs_f64();
    let best_overall_obj = if all_a_obj[0].score >= all_b_obj[0].score {
        &all_a_obj[0]
    } else {
        &all_b_obj[0]
    };
    let best_overall_crib = if all_a_crib[0].cribs > all_b_crib[0].cribs
        || (all_a_crib[0].cribs == all_b_crib[0].cribs
            && all_a_crib[0].tri_ll >= all_b_crib[0].tri_ll)
    {
        &all_a_crib[0]
    } else {
        &all_b_crib[0]
    };

    println!("================================================================");
    println!("H48 OVERALL SUMMARY");
    println!("================================================================");
    println!("Total states evaluated: {} ({:.2}M)", states_total, states_total as f64 / 1e6);
    println!("Total runtime:          {:.2}s ({:.2}M states/s)", dt_total, states_total as f64 / dt_total / 1e6);
    println!(
        "Best by Objective:      cribs={}/24 | tri={:.1} (Eng=-759.9) | ioc={:.4} | {}",
        best_overall_obj.cribs, best_overall_obj.tri_ll, best_overall_obj.ioc, best_overall_obj.desc
    );
    println!(
        "Best by Crib Count:     cribs={}/24 | tri={:.1} (Eng=-759.9) | ioc={:.4} | {}",
        best_overall_crib.cribs, best_overall_crib.tri_ll, best_overall_crib.ioc, best_overall_crib.desc
    );
    println!("Candidates with cribs >= 22: {}", high_crib_a.len() + high_crib_b.len());
}
