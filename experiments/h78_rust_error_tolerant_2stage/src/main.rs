use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const HILL_ALPHA_STR: &str = "HILABCDEFGJKMNOPQRSTUVWXYZ";

const K3_BENCH_97: &str =
    "SLOWLYDESPARATLYSLOWLYTHEREMAINSOFPASSAGEDEBRISTHATENCUMBEREDTHELOWERPARTOFTHEDOORWAYWASREMOVEDWI";
const K2_BENCH_97: &str =
    "ITWASTOTALLYINVISIBLEHOWSTHATPOSSIBLETHEYUSEDTHEEARTHSMAGNETICFIELDXTHEINFORMATIONWASGATHEREDANDT";

const WORDLIST_PATH: &str = "data/enable1_4_16.txt";

// 24 official K4 cribs: (0-indexed pos, plaintext char 0..25 in STD A-Z)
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

const INV13: [u8; 13] = [0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12];

// =============================================================================
// Real English Trigram LL Scorer (Identical to H41/K2/K3 benchmark)
// =============================================================================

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
        num as f64 / (n * (n - 1)) as f64
    }
}

fn str_to_u8(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b - b'A').collect()
}

fn u8_to_str(v: &[u8]) -> String {
    v.iter().map(|&c| (c + b'A') as char).collect()
}

fn count_cribs(pt: &[u8; N]) -> usize {
    let mut cnt = 0;
    for &(pos, ch) in &CRIBS {
        if pt[pos] == ch {
            cnt += 1;
        }
    }
    cnt
}

// =============================================================================
// Alphabets & Polyalphabetic Primitives
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AlphaKind {
    Std = 0,
    Kry = 1,
    Hill = 2,
}

impl AlphaKind {
    fn name(&self) -> &'static str {
        match self {
            AlphaKind::Std => "STD",
            AlphaKind::Kry => "KRYPTOS",
            AlphaKind::Hill => "HILL",
        }
    }

    fn tables(&self) -> ([u8; 26], [u8; 26]) {
        let s = match self {
            AlphaKind::Std => STD_ALPHA_STR.as_bytes(),
            AlphaKind::Kry => KRYPTOS_ALPHA_STR.as_bytes(),
            AlphaKind::Hill => HILL_ALPHA_STR.as_bytes(),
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

fn keyword_alphabet(word: &[u8]) -> ([u8; 26], [u8; 26]) {
    let mut seen = [false; 26];
    let mut to_char = [0u8; 26];
    let mut to_idx = [0u8; 26];
    let mut pos = 0usize;
    for &c in word {
        if !seen[c as usize] {
            seen[c as usize] = true;
            to_char[pos] = c;
            to_idx[c as usize] = pos as u8;
            pos += 1;
        }
    }
    for c in 0..26u8 {
        if !seen[c as usize] {
            to_char[pos] = c;
            to_idx[c as usize] = pos as u8;
            pos += 1;
        }
    }
    (to_char, to_idx)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PolyMode {
    Vig = 0,
    Beau = 1,
    Var = 2,
}

impl PolyMode {
    fn name(&self) -> &'static str {
        match self {
            PolyMode::Vig => "Vig",
            PolyMode::Beau => "Beau",
            PolyMode::Var => "Var",
        }
    }
}

#[inline(always)]
fn poly_enc_idx(p: u8, k: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => {
            let s = p + k;
            if s >= 26 { s - 26 } else { s }
        }
        PolyMode::Beau => {
            if k >= p { k - p } else { k + 26 - p }
        }
        PolyMode::Var => {
            if p >= k { p - k } else { p + 26 - k }
        }
    }
}

#[inline(always)]
fn poly_dec_idx(c: u8, k: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => {
            if c >= k { c - k } else { c + 26 - k }
        }
        PolyMode::Beau => {
            if k >= c { k - c } else { k + 26 - c }
        }
        PolyMode::Var => {
            let s = c + k;
            if s >= 26 { s - 26 } else { s }
        }
    }
}

#[inline(always)]
fn poly_key_from_pt_ct(p: u8, c: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => {
            if c >= p { c - p } else { c + 26 - p }
        }
        PolyMode::Beau => {
            let s = c + p;
            if s >= 26 { s - 26 } else { s }
        }
        PolyMode::Var => {
            if p >= c { p - c } else { p + 26 - c }
        }
    }
}

#[allow(dead_code)]
#[derive(Clone)]
struct Candidate {
    part: &'static str,
    desc: String,
    cribs: usize,
    tri_ll: f32,
    ioc: f64,
    pt: String,
}

// =============================================================================
// Transpositions for Part A (Columnar w=2..7 + Inverse Columnar + K3 Rotations)
// =============================================================================

#[derive(Clone)]
struct TransSpec {
    name: String,
    enc_map: [usize; N], // C[enc_map[i]] = P[i]
    dec_map: [usize; N], // C[j] = P[dec_map[j]]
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

fn build_columnar(w: usize, perm: &[usize], invert: bool) -> TransSpec {
    let mut dec_map = [0usize; N];
    let mut enc_map = [0usize; N];
    let mut out_idx = 0usize;
    for &col in perm {
        let mut in_idx = col;
        while in_idx < N {
            dec_map[out_idx] = in_idx;
            enc_map[in_idx] = out_idx;
            out_idx += 1;
            in_idx += w;
        }
    }
    assert_eq!(out_idx, N);
    let perm_str: String = perm.iter().map(|d| d.to_string()).collect();
    if invert {
        TransSpec {
            name: format!("InvCol(w={},{})", w, perm_str),
            enc_map: dec_map,
            dec_map: enc_map,
        }
    } else {
        TransSpec {
            name: format!("Col(w={},{})", w, perm_str),
            enc_map,
            dec_map,
        }
    }
}

fn build_k3_rot_cw(w: usize) -> [usize; N] {
    let rows = (N + w - 1) / w;
    let mut dec_map = [0usize; N];
    let mut out = 0usize;
    for col in 0..w {
        for r in (0..rows).rev() {
            let idx = r * w + col;
            if idx < N {
                dec_map[out] = idx;
                out += 1;
            }
        }
    }
    assert_eq!(out, N);
    dec_map
}

fn build_k3_rot_ccw(w: usize) -> [usize; N] {
    let rows = (N + w - 1) / w;
    let mut dec_map = [0usize; N];
    let mut out = 0usize;
    for col in (0..w).rev() {
        for r in 0..rows {
            let idx = r * w + col;
            if idx < N {
                dec_map[out] = idx;
                out += 1;
            }
        }
    }
    assert_eq!(out, N);
    dec_map
}

fn compose_dec(first: &[usize; N], second: &[usize; N]) -> [usize; N] {
    let mut out = [0usize; N];
    for j in 0..N {
        out[j] = first[second[j]];
    }
    out
}

fn dec_to_spec(name: String, dec_map: [usize; N]) -> TransSpec {
    let mut enc_map = [0usize; N];
    for j in 0..N {
        enc_map[dec_map[j]] = j;
    }
    TransSpec { name, enc_map, dec_map }
}

fn build_all_transpositions() -> Vec<TransSpec> {
    let mut specs = Vec::with_capacity(12_000);
    let mut seen: HashSet<[usize; N]> = HashSet::with_capacity(12_000);

    let mut push_unique = |spec: TransSpec| {
        if seen.insert(spec.dec_map) {
            specs.push(spec);
        }
    };

    // Columnar w = 2..7 (all 5,912 perms) + Inverse Columnar
    for w in 2..=7 {
        let mut perm: Vec<usize> = (0..w).collect();
        loop {
            push_unique(build_columnar(w, &perm, false));
            push_unique(build_columnar(w, &perm, true));
            if !next_permutation(&mut perm) {
                break;
            }
        }
    }

    // K3-style grid rotations (w = 2..16, CW, CCW, double-CW, 180 reverse)
    for w in 2..=16 {
        let cw = build_k3_rot_cw(w);
        push_unique(dec_to_spec(format!("K3RotCW(w={})", w), cw));
        let ccw = build_k3_rot_ccw(w);
        push_unique(dec_to_spec(format!("K3RotCCW(w={})", w), ccw));
    }
    // Reverse (180 deg)
    let mut rev = [0usize; N];
    for i in 0..N {
        rev[i] = N - 1 - i;
    }
    push_unique(dec_to_spec("Reverse180".to_string(), rev));

    // Double K3 rotations (two-stage CW like K3)
    for &(w1, w2) in &[(7, 14), (14, 7), (8, 13), (13, 8), (10, 10), (9, 11), (11, 9), (8, 12), (12, 8), (7, 7)] {
        let r1 = build_k3_rot_cw(w1);
        let r2 = build_k3_rot_cw(w2);
        let d = compose_dec(&r1, &r2);
        push_unique(dec_to_spec(format!("K3DblCW({},{})", w1, w2), d));
        let r1c = build_k3_rot_ccw(w1);
        let r2c = build_k3_rot_ccw(w2);
        let dc = compose_dec(&r1c, &r2c);
        push_unique(dec_to_spec(format!("K3DblCCW({},{})", w1, w2), dc));
    }

    specs
}

// =============================================================================
// Part A: 1-2 Error-Tolerant Transposition x Periodic Vig/Beau/Var
// =============================================================================

struct PartAResult {
    configs: u64,
    hits_21: u64,
    hits_22: u64,
    hits_tri820: u64,
    best_by_tri: Option<Candidate>,
    best_by_crib: Option<Candidate>,
    notable: Vec<Candidate>,
}

fn solve_part_a_decrypt(
    ct: &[u8; N],
    trans: &TransSpec,
    p: usize,
    mode: PolyMode,
    to_char: &[u8; 26],
    to_idx: &[u8; 26],
    trans_first: bool, // true: Trans->Poly, false: Poly->Trans
    lm: &LangModel,
) -> (usize, [u8; N], Vec<u8>) {
    // Tally key votes per residue from the 24 cribs
    let mut counts = [[0u8; 26]; 16];
    let mut res_total = [0u8; 16];
    for &(pos, pt_c) in &CRIBS {
        let ct_pos = trans.enc_map[pos];
        let p_i = to_idx[pt_c as usize];
        let c_i = to_idx[ct[ct_pos] as usize];
        let k = poly_key_from_pt_ct(p_i, c_i, mode);
        let r = if trans_first { ct_pos % p } else { pos % p };
        counts[r][k as usize] += 1;
        res_total[r] += 1;
    }

    let mut key = [0u8; 16];
    let mut empty_or_tied = Vec::new();
    for r in 0..p {
        let mut best_cnt = 0u8;
        let mut best_k = 0u8;
        let mut ties = 0u8;
        for k in 0..26u8 {
            let c = counts[r][k as usize];
            if c > best_cnt {
                best_cnt = c;
                best_k = k;
                ties = 1;
            } else if c == best_cnt && c > 0 {
                ties += 1;
            }
        }
        if res_total[r] == 0 {
            // Pick unigram-optimal key for empty residue
            let mut best_u = f32::NEG_INFINITY;
            let mut bk = 0u8;
            for k in 0..26u8 {
                let mut u = 0.0f32;
                for idx in 0..N {
                    let (ct_pos, pt_pos) = if trans_first {
                        (idx, trans.dec_map[idx])
                    } else {
                        (trans.enc_map[idx], idx)
                    };
                    let rr = if trans_first { ct_pos % p } else { pt_pos % p };
                    if rr == r {
                        let p_i = poly_dec_idx(to_idx[ct[ct_pos] as usize], k, mode);
                        u += lm.uni_logp[to_char[p_i as usize] as usize];
                    }
                }
                if u > best_u {
                    best_u = u;
                    bk = k;
                }
            }
            key[r] = bk;
            empty_or_tied.push((r, true));
        } else {
            key[r] = best_k;
            if ties > 1 {
                empty_or_tied.push((r, false));
            }
        }
    }

    let decrypt_with_key = |k_arr: &[u8; 16]| -> [u8; N] {
        let mut pt = [0u8; N];
        if trans_first {
            // C[j] = Poly(M[j], K[j%p]), M[j] = P[dec_map[j]]
            for j in 0..N {
                let m_i = poly_dec_idx(to_idx[ct[j] as usize], k_arr[j % p], mode);
                pt[trans.dec_map[j]] = to_char[m_i as usize];
            }
        } else {
            // M[i] = Poly(P[i], K[i%p]), C[enc_map[i]] = M[i]
            for i in 0..N {
                let c_val = ct[trans.enc_map[i]];
                let p_i = poly_dec_idx(to_idx[c_val as usize], k_arr[i % p], mode);
                pt[i] = to_char[p_i as usize];
            }
        }
        pt
    };

    let mut pt = decrypt_with_key(&key);
    // Refine any empty or tied residues by full trigram LL (without losing crib matches!)
    if !empty_or_tied.is_empty() {
        let mut best_tri = lm.score_slice(&pt);
        for &(r, is_empty) in &empty_or_tied {
            let max_c = *counts[r].iter().max().unwrap();
            let orig_k = key[r];
            let mut best_k = orig_k;
            for k in 0..26u8 {
                if !is_empty && counts[r][k as usize] < max_c {
                    continue;
                }
                key[r] = k;
                let cand_pt = decrypt_with_key(&key);
                let sc = lm.score_slice(&cand_pt);
                if sc > best_tri {
                    best_tri = sc;
                    best_k = k;
                }
            }
            key[r] = best_k;
        }
        pt = decrypt_with_key(&key);
    }

    let cribs = count_cribs(&pt);
    let key_vec: Vec<u8> = (0..p).map(|r| to_char[key[r] as usize]).collect();
    (cribs, pt, key_vec)
}

fn run_part_a(
    ct: &[u8; N],
    trans_list: &Arc<Vec<TransSpec>>,
    lm: &Arc<LangModel>,
    min_crib_report: usize,
) -> PartAResult {
    let n_trans = trans_list.len();
    let chunk = (n_trans + NUM_THREADS - 1) / NUM_THREADS;
    let ct_copy = *ct;

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * chunk;
        let end = (start + chunk).min(n_trans);
        let t_ref = Arc::clone(trans_list);
        let lm_ref = Arc::clone(lm);

        handles.push(thread::spawn(move || {
            let alphas = [AlphaKind::Std, AlphaKind::Kry];
            let modes = [PolyMode::Vig, PolyMode::Beau, PolyMode::Var];
            let alpha_tables: Vec<([u8; 26], [u8; 26])> = alphas.iter().map(|a| a.tables()).collect();

            let mut configs = 0u64;
            let mut hits_21 = 0u64;
            let mut hits_22 = 0u64;
            let mut hits_tri820 = 0u64;
            let mut best_by_tri: Option<Candidate> = None;
            let mut best_by_crib: Option<Candidate> = None;
            let mut notable: Vec<Candidate> = Vec::new();

            let mut k_vals = [0u8; 24];
            let mut ct_pos_crib = [0usize; 24];

            for ti in start..end {
                let trans = &t_ref[ti];
                for c in 0..24 {
                    ct_pos_crib[c] = trans.enc_map[CRIBS[c].0];
                }

                for (ai, &alpha) in alphas.iter().enumerate() {
                    let (ref to_char, ref to_idx) = alpha_tables[ai];
                    for &mode in &modes {
                        for c in 0..24 {
                            let p_i = to_idx[CRIBS[c].1 as usize];
                            let c_i = to_idx[ct_copy[ct_pos_crib[c]] as usize];
                            k_vals[c] = poly_key_from_pt_ct(p_i, c_i, mode);
                        }

                        for &trans_first in &[true, false] {
                            for p in 4..=12usize {
                                configs += 1;
                                let mut counts = [[0u8; 26]; 12];
                                let mut max_per_r = [0u8; 12];
                                for c in 0..24 {
                                    let r = if trans_first {
                                        ct_pos_crib[c] % p
                                    } else {
                                        CRIBS[c].0 % p
                                    };
                                    let k = k_vals[c] as usize;
                                    counts[r][k] += 1;
                                    if counts[r][k] > max_per_r[r] {
                                        max_per_r[r] = counts[r][k];
                                    }
                                }
                                let mut max_cribs = 0usize;
                                for r in 0..p {
                                    max_cribs += max_per_r[r] as usize;
                                }

                                if max_cribs >= min_crib_report {
                                    let (cribs, pt, key_chars) = solve_part_a_decrypt(
                                        &ct_copy,
                                        trans,
                                        p,
                                        mode,
                                        to_char,
                                        to_idx,
                                        trans_first,
                                        &lm_ref,
                                    );
                                    let tri_ll = lm_ref.score_slice(&pt);
                                    let ioc = ioc_slice(&pt);

                                    if cribs >= 21 {
                                        hits_21 += 1;
                                    }
                                    if cribs >= 22 {
                                        hits_22 += 1;
                                    }
                                    if tri_ll >= -820.0 {
                                        hits_tri820 += 1;
                                    }

                                    let make_cand = || Candidate {
                                        part: "Part A",
                                        desc: format!(
                                            "{} | {} | {} {} p={} key={}",
                                            trans.name,
                                            if trans_first { "Trans->Poly" } else { "Poly->Trans" },
                                            alpha.name(),
                                            mode.name(),
                                            p,
                                            u8_to_str(&key_chars)
                                        ),
                                        cribs,
                                        tri_ll,
                                        ioc,
                                        pt: u8_to_str(&pt),
                                    };

                                    if best_by_tri.as_ref().map_or(true, |b| tri_ll > b.tri_ll) {
                                        best_by_tri = Some(make_cand());
                                    }
                                    if best_by_crib.as_ref().map_or(true, |b| {
                                        cribs > b.cribs || (cribs == b.cribs && tri_ll > b.tri_ll)
                                    }) {
                                        best_by_crib = Some(make_cand());
                                    }
                                    if tri_ll >= -820.0 || cribs >= 21 {
                                        if notable.len() < 20 {
                                            notable.push(make_cand());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            PartAResult {
                configs,
                hits_21,
                hits_22,
                hits_tri820,
                best_by_tri,
                best_by_crib,
                notable,
            }
        }));
    }

    let mut total = PartAResult {
        configs: 0,
        hits_21: 0,
        hits_22: 0,
        hits_tri820: 0,
        best_by_tri: None,
        best_by_crib: None,
        notable: Vec::new(),
    };
    for h in handles {
        let r = h.join().unwrap();
        total.configs += r.configs;
        total.hits_21 += r.hits_21;
        total.hits_22 += r.hits_22;
        total.hits_tri820 += r.hits_tri820;
        if let Some(c) = r.best_by_tri {
            if total.best_by_tri.as_ref().map_or(true, |b| c.tri_ll > b.tri_ll) {
                total.best_by_tri = Some(c);
            }
        }
        if let Some(c) = r.best_by_crib {
            if total.best_by_crib.as_ref().map_or(true, |b| {
                c.cribs > b.cribs || (c.cribs == b.cribs && c.tri_ll > b.tri_ll)
            }) {
                total.best_by_crib = Some(c);
            }
        }
        total.notable.extend(r.notable);
    }
    total
}

// =============================================================================
// Part B: 1-Error-Tolerant 169,426 Dict Words x 2x2 Hill (STD/KRYPTOS/HILL)
// =============================================================================

#[derive(Clone)]
struct WordEntry {
    text: String,
    key_std: Vec<u8>,
    key_kry: Vec<u8>,
}

fn load_words(path: &str) -> Vec<WordEntry> {
    let (_, kry_to_idx) = AlphaKind::Kry.tables();
    let f = File::open(path).expect("Failed to open wordlist");
    let reader = BufReader::new(f);
    let mut words = Vec::with_capacity(170_000);
    for line in reader.lines() {
        let s = line.expect("Failed to read line");
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        let mut key_std = Vec::with_capacity(s.len());
        let mut key_kry = Vec::with_capacity(s.len());
        for &b in s.as_bytes() {
            let c = b - b'A';
            key_std.push(c);
            key_kry.push(kry_to_idx[c as usize]);
        }
        words.push(WordEntry {
            text: s.to_string(),
            key_std,
            key_kry,
        });
    }
    words
}

fn build_left_nullspace_gf2(x_rows: &[[u8; 3]], d: usize) -> Vec<u16> {
    let k = x_rows.len();
    assert!(k <= 16 && d <= 3);
    let mut mat = [0u16; 3];
    for r in 0..d {
        let mut row_bits = 0u16;
        for c in 0..k {
            if (x_rows[c][r] & 1) != 0 {
                row_bits |= 1u16 << c;
            }
        }
        mat[r] = row_bits;
    }

    let mut pivot_cols = Vec::new();
    let mut is_pivot = [false; 16];
    let mut row = 0usize;
    for col in 0..k {
        if row >= d {
            break;
        }
        let mut piv = None;
        for r in row..d {
            if ((mat[r] >> col) & 1) != 0 {
                piv = Some(r);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(row, p);
            let piv_row = mat[row];
            for r in 0..d {
                if r != row && ((mat[r] >> col) & 1) != 0 {
                    mat[r] ^= piv_row;
                }
            }
            pivot_cols.push((row, col));
            is_pivot[col] = true;
            row += 1;
        }
    }

    let mut checks = Vec::new();
    for f in 0..k {
        if is_pivot[f] {
            continue;
        }
        let mut h = 1u16 << f;
        for &(r, pcol) in &pivot_cols {
            if ((mat[r] >> f) & 1) != 0 {
                h |= 1u16 << pcol;
            }
        }
        checks.push(h);
    }
    checks
}

fn build_left_nullspace_gf13(x_rows: &[[u8; 3]], d: usize) -> Vec<[u8; 11]> {
    let k = x_rows.len();
    assert!(k <= 11 && d <= 3);
    let mut mat = [[0u8; 11]; 3];
    for r in 0..d {
        for c in 0..k {
            mat[r][c] = x_rows[c][r] % 13;
        }
    }

    let mut pivot_cols = Vec::new();
    let mut is_pivot = [false; 11];
    let mut row = 0usize;
    for col in 0..k {
        if row >= d {
            break;
        }
        let mut piv = None;
        for r in row..d {
            if mat[r][col] != 0 {
                piv = Some(r);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(row, p);
            let inv = INV13[mat[row][col] as usize];
            for j in col..k {
                mat[row][j] = ((mat[row][j] as u16 * inv as u16) % 13) as u8;
            }
            for r in 0..d {
                if r != row && mat[r][col] != 0 {
                    let factor = mat[r][col] as u16;
                    for j in col..k {
                        let sub = (factor * mat[row][j] as u16) % 13;
                        mat[r][j] = ((mat[r][j] as u16 + 13 - sub) % 13) as u8;
                    }
                }
            }
            pivot_cols.push((row, col));
            is_pivot[col] = true;
            row += 1;
        }
    }

    let mut checks = Vec::new();
    for f in 0..k {
        if is_pivot[f] {
            continue;
        }
        let mut h = [0u8; 11];
        h[f] = 1;
        for &(r, pcol) in &pivot_cols {
            let v = mat[r][f];
            if v != 0 {
                h[pcol] = 13 - v;
            }
        }
        checks.push(h);
    }
    checks
}

fn solve_gf2_2x2(x_rows: &[[u8; 3]], y: &[u8], d: usize) -> Option<([u8; 3], Vec<[u8; 3]>)> {
    let mut pivots = [0u8; 3];
    for (vec, &rhs) in x_rows.iter().zip(y.iter()) {
        let mut mask = 0u8;
        for c in 0..d {
            if (vec[c] & 1) != 0 {
                mask |= 1u8 << c;
            }
        }
        if (rhs & 1) != 0 {
            mask |= 1u8 << d;
        }
        let mut placed = false;
        for c in 0..d {
            if ((mask >> c) & 1) != 0 {
                if pivots[c] != 0 {
                    mask ^= pivots[c];
                } else {
                    pivots[c] = mask;
                    placed = true;
                    break;
                }
            }
        }
        if !placed && ((mask >> d) & 1) != 0 {
            return None;
        }
    }
    for c in (0..d).rev() {
        let p = pivots[c];
        if p == 0 {
            continue;
        }
        for higher in 0..c {
            if ((pivots[higher] >> c) & 1) != 0 {
                pivots[higher] ^= p;
            }
        }
    }
    let mut part = [0u8; 3];
    let mut free = Vec::new();
    for c in 0..d {
        if pivots[c] != 0 {
            part[c] = (pivots[c] >> d) & 1;
        } else {
            free.push(c);
        }
    }
    let mut basis = Vec::new();
    for fc in free {
        let mut v = [0u8; 3];
        v[fc] = 1;
        for c in 0..d {
            if pivots[c] != 0 && ((pivots[c] >> fc) & 1) != 0 {
                v[c] = 1;
            }
        }
        basis.push(v);
    }
    Some((part, basis))
}

fn solve_gf13_2x2(x_rows: &[[u8; 3]], y: &[u8], d: usize) -> Option<([u8; 3], Vec<[u8; 3]>)> {
    let n_rows = x_rows.len();
    let mut mat = vec![[0u8; 4]; n_rows];
    for i in 0..n_rows {
        for c in 0..d {
            mat[i][c] = x_rows[i][c] % 13;
        }
        mat[i][d] = y[i] % 13;
    }
    let mut pivot_cols = Vec::new();
    let mut is_pivot = [false; 3];
    let mut r = 0usize;
    for c in 0..d {
        let mut piv = None;
        for i in r..n_rows {
            if mat[i][c] != 0 {
                piv = Some(i);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(r, p);
            let inv = INV13[mat[r][c] as usize] as u16;
            for j in c..=d {
                mat[r][j] = ((mat[r][j] as u16 * inv) % 13) as u8;
            }
            for i in 0..n_rows {
                if i != r && mat[i][c] != 0 {
                    let factor = mat[i][c] as u16;
                    for j in c..=d {
                        let sub = (factor * mat[r][j] as u16) % 13;
                        mat[i][j] = ((mat[i][j] as u16 + 13 - sub) % 13) as u8;
                    }
                }
            }
            pivot_cols.push((r, c));
            is_pivot[c] = true;
            r += 1;
        }
    }
    for i in r..n_rows {
        if mat[i][d] != 0 {
            return None;
        }
    }
    let mut part = [0u8; 3];
    for &(ri, ci) in &pivot_cols {
        part[ci] = mat[ri][d];
    }
    let mut basis = Vec::new();
    for fc in 0..d {
        if is_pivot[fc] {
            continue;
        }
        let mut v = [0u8; 3];
        v[fc] = 1;
        for &(ri, ci) in &pivot_cols {
            let val = mat[ri][fc];
            if val != 0 {
                v[ci] = 13 - val;
            }
        }
        basis.push(v);
    }
    Some((part, basis))
}

#[inline(always)]
fn crt26(x2: u8, x13: u8) -> u8 {
    if (x13 & 1) == (x2 & 1) {
        x13
    } else {
        x13 + 13
    }
}

fn solve_invertible_2x2_crt(
    x_rows: &[[u8; 3]],
    y0: &[u8],
    y1: &[u8],
    affine: bool,
) -> Option<([[u8; 2]; 2], [u8; 2])> {
    let d = if affine { 3 } else { 2 };
    let (p2_0, b2_0) = solve_gf2_2x2(x_rows, y0, d)?;
    let (p2_1, b2_1) = solve_gf2_2x2(x_rows, y1, d)?;

    let gen2 = |p: [u8; 3], b: &[[u8; 3]]| -> Vec<[u8; 3]> {
        let mut out = vec![p];
        for bv in b {
            let mut next = Vec::with_capacity(out.len() * 2);
            for v in &out {
                next.push(*v);
                next.push([v[0] ^ bv[0], v[1] ^ bv[1], v[2] ^ bv[2]]);
            }
            out = next;
        }
        out
    };
    let c2_0 = gen2(p2_0, &b2_0);
    let c2_1 = gen2(p2_1, &b2_1);
    let mut m2_found = None;
    'outer2: for r0 in &c2_0 {
        for r1 in &c2_1 {
            let det = ((r0[0] & r1[1]) ^ (r0[1] & r1[0])) & 1;
            if det != 0 {
                m2_found = Some(([[r0[0], r0[1]], [r1[0], r1[1]]], [r0[2], r1[2]]));
                break 'outer2;
            }
        }
    }
    let (m2, s2) = m2_found?;

    let (p13_0, b13_0) = solve_gf13_2x2(x_rows, y0, d)?;
    let (p13_1, b13_1) = solve_gf13_2x2(x_rows, y1, d)?;
    let gen13 = |p: [u8; 3], b: &[[u8; 3]]| -> Vec<[u8; 3]> {
        let mut out = vec![p];
        for bv in b {
            let mut next = Vec::with_capacity(out.len() * 13);
            for v in &out {
                for coeff in 0..13u8 {
                    next.push([
                        ((v[0] as u16 + coeff as u16 * bv[0] as u16) % 13) as u8,
                        ((v[1] as u16 + coeff as u16 * bv[1] as u16) % 13) as u8,
                        ((v[2] as u16 + coeff as u16 * bv[2] as u16) % 13) as u8,
                    ]);
                }
            }
            out = next;
        }
        out
    };
    let c13_0 = gen13(p13_0, &b13_0);
    let c13_1 = gen13(p13_1, &b13_1);
    let mut m13_found = None;
    'outer13: for r0 in &c13_0 {
        for r1 in &c13_1 {
            let det = ((r0[0] as i32 * r1[1] as i32 - r0[1] as i32 * r1[0] as i32).rem_euclid(13)) as u8;
            if det != 0 {
                m13_found = Some(([[r0[0], r0[1]], [r1[0], r1[1]]], [r0[2], r1[2]]));
                break 'outer13;
            }
        }
    }
    let (m13, s13) = m13_found?;

    let m26 = [
        [crt26(m2[0][0], m13[0][0]), crt26(m2[0][1], m13[0][1])],
        [crt26(m2[1][0], m13[1][0]), crt26(m2[1][1], m13[1][1])],
    ];
    let s26 = if affine {
        [crt26(s2[0], s13[0]), crt26(s2[1], s13[1])]
    } else {
        [0, 0]
    };
    Some((m26, s26))
}

fn inv26(a: u8) -> Option<u8> {
    let a = a % 26;
    for x in 1..26u8 {
        if ((a as u16 * x as u16) % 26) == 1 {
            return Some(x);
        }
    }
    None
}

fn inv_2x2_mod26(a: [[u8; 2]; 2]) -> Option<[[u8; 2]; 2]> {
    let det = (a[0][0] as i32 * a[1][1] as i32 - a[0][1] as i32 * a[1][0] as i32).rem_euclid(26) as u8;
    let inv_d = inv26(det)? as u16;
    let b00 = ((a[1][1] as u16 * inv_d) % 26) as u8;
    let b01 = (((26 - a[0][1]) as u16 * inv_d) % 26) as u8;
    let b10 = (((26 - a[1][0]) as u16 * inv_d) % 26) as u8;
    let b11 = ((a[0][0] as u16 * inv_d) % 26) as u8;
    Some([[b00, b01], [b10, b11]])
}

// Aligned crib digrams for off=0 and off=1 (each has 11 digrams!)
// Indices into CRIBS (0..24):
// CRIBS[0..13] are pos 21..33; CRIBS[13..24] are pos 63..73.
// off=0 (even pairs): (22,23)=(1,2), (24,25)=(3,4), (26,27)=(5,6), (28,29)=(7,8), (30,31)=(9,10), (32,33)=(11,12),
//                     (64,65)=(14,15), (66,67)=(16,17), (68,69)=(18,19), (70,71)=(20,21), (72,73)=(22,23)
// off=1 (odd pairs):  (21,22)=(0,1), (23,24)=(2,3), (25,26)=(4,5), (27,28)=(6,7), (29,30)=(8,9), (31,32)=(10,11),
//                     (63,64)=(13,14), (65,66)=(15,16), (67,68)=(17,18), (69,70)=(19,20), (71,72)=(21,22)
const DIGRAMS_OFF0: [(usize, usize); 11] = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
    (14, 15), (16, 17), (18, 19), (20, 21), (22, 23),
];
const DIGRAMS_OFF1: [(usize, usize); 11] = [
    (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11),
    (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
];

#[allow(dead_code)]
struct HillDropCtx {
    off: usize,
    digrams: [(usize, usize); 11],
    x_all: [[u8; 3]; 11], // [x0, x1, 1]
    // Affine (d=3) GF(2) full 11-row parity checks (8 masks) + syndrome->allowed_drop_mask
    gf2_aff_masks: Vec<u16>,
    synd_aff_mask: [u16; 256],
    // For each drop_idx in 0..11, GF(13) left-nullspace for the 10 remaining digrams (affine d=3)
    gf13_aff_drop: [Vec<[u8; 11]>; 11],
}

impl HillDropCtx {
    fn new(off: usize, x_pairs: [[u8; 2]; 11]) -> Self {
        let digrams = if off == 0 { DIGRAMS_OFF0 } else { DIGRAMS_OFF1 };
        let mut x_all = [[0u8; 3]; 11];
        for j in 0..11 {
            x_all[j] = [x_pairs[j][0], x_pairs[j][1], 1];
        }
        let gf2_aff_masks = build_left_nullspace_gf2(&x_all, 3);
        assert_eq!(gf2_aff_masks.len(), 8, "Expected rank 3 over GF(2) for 11 digrams");

        let mut synd_aff_mask = [0u16; 256];
        synd_aff_mask[0] = (1u16 << 11) - 1; // 0-error syndrome matches all 11 drops
        for j in 0..11 {
            let mut col_s = 0usize;
            for (bit, &m) in gf2_aff_masks.iter().enumerate() {
                if ((m >> j) & 1) != 0 {
                    col_s |= 1 << bit;
                }
            }
            synd_aff_mask[col_s] |= 1u16 << j;
        }

        let mut gf13_aff_drop: [Vec<[u8; 11]>; 11] = Default::default();
        for drop_idx in 0..11 {
            let mut sub_x = [[0u8; 3]; 10];
            let mut idx = 0;
            for j in 0..11 {
                if j != drop_idx {
                    sub_x[idx] = x_all[j];
                    idx += 1;
                }
            }
            // Verify rank 3 over GF(2) still holds after dropping j (so syndrome test is exact iff)
            let sub_gf2 = build_left_nullspace_gf2(&sub_x, 3);
            assert_eq!(sub_gf2.len(), 7, "Rank dropped over GF(2) when dropping digram {}", drop_idx);
            gf13_aff_drop[drop_idx] = build_left_nullspace_gf13(&sub_x, 3);
        }

        HillDropCtx {
            off,
            digrams,
            x_all,
            gf2_aff_masks,
            synd_aff_mask,
            gf13_aff_drop,
        }
    }

    #[inline(always)]
    fn syndrome_gf2_aff(&self, bits: u16) -> usize {
        let mut s = 0usize;
        for (bit, &m) in self.gf2_aff_masks.iter().enumerate() {
            if ((bits & m).count_ones() & 1) != 0 {
                s |= 1 << bit;
            }
        }
        s
    }

    #[inline(always)]
    fn check_gf13_drop(&self, y11: &[u8; 11], drop_idx: usize) -> bool {
        let mut y10 = [0u8; 10];
        let mut idx = 0;
        for j in 0..11 {
            if j != drop_idx {
                y10[idx] = y11[j] % 13;
                idx += 1;
            }
        }
        for h in &self.gf13_aff_drop[drop_idx] {
            let mut dot = 0u32;
            for j in 0..10 {
                dot += h[j] as u32 * y10[j] as u32;
            }
            if dot % 13 != 0 {
                return false;
            }
        }
        true
    }
}

struct PartBResult {
    configs: u64,
    drop_systems: u64,
    gf2_pass: u64,
    gf13_pass: u64,
    crt_invertible: u64,
    hits_tri820: u64,
    best_by_tri: Option<Candidate>,
    notable: Vec<Candidate>,
}

fn decrypt_poly_hill_full(
    ct: &[u8; N],
    key: &[u8],
    poly_mode: PolyMode,
    poly_to_char: &[u8; 26],
    poly_to_idx: &[u8; 26],
    hill_to_char: &[u8; 26],
    hill_to_idx: &[u8; 26],
    off: usize,
    b_mat: [[u8; 2]; 2],
    d_vec: [u8; 2],
    poly_first: bool,
) -> [u8; N] {
    let klen = key.len();
    let mut pt = [0u8; N];
    if poly_first {
        // Order 1: Poly -> Hill. Decryption: M_blk = B * C_blk + d, then P = PolyDec(M)
        let mut m_std = *ct;
        let mut i = off;
        while i + 1 < N {
            let c0 = hill_to_idx[ct[i] as usize] as u16;
            let c1 = hill_to_idx[ct[i + 1] as usize] as u16;
            let m0 = ((b_mat[0][0] as u16 * c0 + b_mat[0][1] as u16 * c1 + d_vec[0] as u16) % 26) as u8;
            let m1 = ((b_mat[1][0] as u16 * c0 + b_mat[1][1] as u16 * c1 + d_vec[1] as u16) % 26) as u8;
            m_std[i] = hill_to_char[m0 as usize];
            m_std[i + 1] = hill_to_char[m1 as usize];
            i += 2;
        }
        for pos in 0..N {
            let m_i = poly_to_idx[m_std[pos] as usize];
            let p_i = poly_dec_idx(m_i, key[pos % klen], poly_mode);
            pt[pos] = poly_to_char[p_i as usize];
        }
    } else {
        // Order 2: Hill -> Poly. Decryption: M = PolyDec(C), then P_blk = B * (M_blk - d)
        let mut m_std = [0u8; N];
        for pos in 0..N {
            let c_i = poly_to_idx[ct[pos] as usize];
            let m_i = poly_dec_idx(c_i, key[pos % klen], poly_mode);
            m_std[pos] = poly_to_char[m_i as usize];
        }
        pt = m_std;
        let mut i = off;
        while i + 1 < N {
            let m0 = ((hill_to_idx[m_std[i] as usize] as u16 + 26 - d_vec[0] as u16) % 26) as u16;
            let m1 = ((hill_to_idx[m_std[i + 1] as usize] as u16 + 26 - d_vec[1] as u16) % 26) as u16;
            let p0 = ((b_mat[0][0] as u16 * m0 + b_mat[0][1] as u16 * m1) % 26) as u8;
            let p1 = ((b_mat[1][0] as u16 * m0 + b_mat[1][1] as u16 * m1) % 26) as u8;
            pt[i] = hill_to_char[p0 as usize];
            pt[i + 1] = hill_to_char[p1 as usize];
            i += 2;
        }
    }
    pt
}

fn run_part_b(
    ct: &[u8; N],
    words: &Arc<Vec<WordEntry>>,
    lm: &Arc<LangModel>,
) -> PartBResult {
    let hill_alphas = [AlphaKind::Std, AlphaKind::Kry, AlphaKind::Hill];
    let poly_alphas = [AlphaKind::Std, AlphaKind::Kry];

    let mut hill_to_char = [[0u8; 26]; 3];
    let mut hill_to_idx = [[0u8; 26]; 3];
    for (ha, a) in hill_alphas.iter().enumerate() {
        let (tc, ti) = a.tables();
        hill_to_char[ha] = tc;
        hill_to_idx[ha] = ti;
    }

    let mut poly_to_char = [[0u8; 26]; 2];
    let mut poly_to_idx = [[0u8; 26]; 2];
    for (pa, a) in poly_alphas.iter().enumerate() {
        let (tc, ti) = a.tables();
        poly_to_char[pa] = tc;
        poly_to_idx[pa] = ti;
    }

    // Precompute Order 1 (X = C_blk) and Order 2 (X = P_blk) contexts for each (ha, off)
    let mut ord1_ctx: Vec<Vec<HillDropCtx>> = Vec::new();
    let mut ord2_ctx: Vec<Vec<HillDropCtx>> = Vec::new();
    for ha in 0..3 {
        let mut o1 = Vec::new();
        let mut o2 = Vec::new();
        for off in 0..2 {
            let digrams = if off == 0 { DIGRAMS_OFF0 } else { DIGRAMS_OFF1 };
            let mut x_c = [[0u8; 2]; 11];
            let mut x_p = [[0u8; 2]; 11];
            for j in 0..11 {
                let (k0, k1) = digrams[j];
                x_c[j] = [
                    hill_to_idx[ha][ct[CRIBS[k0].0] as usize],
                    hill_to_idx[ha][ct[CRIBS[k1].0] as usize],
                ];
                x_p[j] = [
                    hill_to_idx[ha][CRIBS[k0].1 as usize],
                    hill_to_idx[ha][CRIBS[k1].1 as usize],
                ];
            }
            o1.push(HillDropCtx::new(off, x_c));
            o2.push(HillDropCtx::new(off, x_p));
        }
        ord1_ctx.push(o1);
        ord2_ctx.push(o2);
    }

    let ord1_arc = Arc::new(ord1_ctx);
    let ord2_arc = Arc::new(ord2_ctx);

    let mut crib_pt_poly = [[0u8; 24]; 2];
    let mut crib_ct_poly = [[0u8; 24]; 2];
    for pa in 0..2 {
        for k in 0..24 {
            crib_pt_poly[pa][k] = poly_to_idx[pa][CRIBS[k].1 as usize];
            crib_ct_poly[pa][k] = poly_to_idx[pa][ct[CRIBS[k].0] as usize];
        }
    }

    let n_words = words.len();
    let chunk = (n_words + NUM_THREADS - 1) / NUM_THREADS;
    let ct_copy = *ct;

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * chunk;
        let end = (start + chunk).min(n_words);
        let w_ref = Arc::clone(words);
        let lm_ref = Arc::clone(lm);
        let o1_ref = Arc::clone(&ord1_arc);
        let o2_ref = Arc::clone(&ord2_arc);

        handles.push(thread::spawn(move || {
            let poly_modes = [PolyMode::Vig, PolyMode::Beau, PolyMode::Var];
            let mut configs = 0u64;
            let mut drop_systems = 0u64;
            let mut gf2_pass = 0u64;
            let mut gf13_pass = 0u64;
            let mut crt_invertible = 0u64;
            let mut hits_tri820 = 0u64;
            let mut best_by_tri: Option<Candidate> = None;
            let mut notable: Vec<Candidate> = Vec::new();

            let mut m_std = [0u8; 24];
            let mut m_h = [0u8; 24];
            let mut y0 = [0u8; 11];
            let mut y1 = [0u8; 11];
            let mut crib_k = [0u8; 24];

            for wi in start..end {
                let word = &w_ref[wi];
                for pa in 0..2 {
                    let key = if pa == 0 { &word.key_std } else { &word.key_kry };
                    let klen = key.len();
                    for k in 0..24 {
                        crib_k[k] = key[CRIBS[k].0 % klen];
                    }

                    for &pm in &poly_modes {
                        // --- ORDER 1: Poly -> Hill ---
                        for k in 0..24 {
                            let m_idx = poly_enc_idx(crib_pt_poly[pa][k], crib_k[k], pm);
                            m_std[k] = poly_to_char[pa][m_idx as usize];
                        }
                        for ha in 0..3 {
                            for k in 0..24 {
                                m_h[k] = hill_to_idx[ha][m_std[k] as usize];
                            }
                            for off in 0..2 {
                                configs += 1;
                                drop_systems += 11;
                                let ctx = &o1_ref[ha][off];
                                let mut b0 = 0u16;
                                let mut b1 = 0u16;
                                for j in 0..11 {
                                    let (k0, k1) = ctx.digrams[j];
                                    let v0 = m_h[k0];
                                    let v1 = m_h[k1];
                                    y0[j] = v0;
                                    y1[j] = v1;
                                    if (v0 & 1) != 0 { b0 |= 1u16 << j; }
                                    if (v1 & 1) != 0 { b1 |= 1u16 << j; }
                                }
                                let s0 = ctx.syndrome_gf2_aff(b0);
                                let s1 = ctx.syndrome_gf2_aff(b1);
                                let allowed = ctx.synd_aff_mask[s0] & ctx.synd_aff_mask[s1];
                                if allowed == 0 {
                                    continue;
                                }
                                gf2_pass += 1;

                                for drop_idx in 0..11 {
                                    if ((allowed >> drop_idx) & 1) == 0 {
                                        continue;
                                    }
                                    if !ctx.check_gf13_drop(&y0, drop_idx) || !ctx.check_gf13_drop(&y1, drop_idx) {
                                        continue;
                                    }
                                    gf13_pass += 1;

                                    // Build 10-row system and solve invertible CRT mod 26
                                    let mut sub_x = [[0u8; 3]; 10];
                                    let mut sub_y0 = [0u8; 10];
                                    let mut sub_y1 = [0u8; 10];
                                    let mut idx = 0;
                                    for j in 0..11 {
                                        if j != drop_idx {
                                            sub_x[idx] = ctx.x_all[j];
                                            sub_y0[idx] = y0[j];
                                            sub_y1[idx] = y1[j];
                                            idx += 1;
                                        }
                                    }
                                    if let Some((b_mat, d_vec)) = solve_invertible_2x2_crt(&sub_x, &sub_y0, &sub_y1, true) {
                                        crt_invertible += 1;
                                        let pt = decrypt_poly_hill_full(
                                            &ct_copy,
                                            key,
                                            pm,
                                            &poly_to_char[pa],
                                            &poly_to_idx[pa],
                                            &hill_to_char[ha],
                                            &hill_to_idx[ha],
                                            off,
                                            b_mat,
                                            d_vec,
                                            true,
                                        );
                                        let cribs = count_cribs(&pt);
                                        let tri_ll = lm_ref.score_slice(&pt);
                                        let ioc = ioc_slice(&pt);
                                        if tri_ll >= -820.0 {
                                            hits_tri820 += 1;
                                        }
                                        let cand = Candidate {
                                            part: "Part B",
                                            desc: format!(
                                                "Poly->Hill | word={}({} {}) | hill={} off={} drop={} B={:?} d={:?}",
                                                word.text,
                                                poly_alphas[pa].name(),
                                                pm.name(),
                                                hill_alphas[ha].name(),
                                                off,
                                                drop_idx,
                                                b_mat,
                                                d_vec
                                            ),
                                            cribs,
                                            tri_ll,
                                            ioc,
                                            pt: u8_to_str(&pt),
                                        };
                                        if best_by_tri.as_ref().map_or(true, |b| tri_ll > b.tri_ll) {
                                            best_by_tri = Some(cand.clone());
                                        }
                                        if tri_ll >= -820.0 || notable.len() < 10 {
                                            notable.push(cand);
                                        }
                                    }
                                }
                            }
                        }

                        // --- ORDER 2: Hill -> Poly ---
                        for k in 0..24 {
                            let m_idx = poly_dec_idx(crib_ct_poly[pa][k], crib_k[k], pm);
                            m_std[k] = poly_to_char[pa][m_idx as usize];
                        }
                        for ha in 0..3 {
                            for k in 0..24 {
                                m_h[k] = hill_to_idx[ha][m_std[k] as usize];
                            }
                            for off in 0..2 {
                                configs += 1;
                                drop_systems += 11;
                                let ctx = &o2_ref[ha][off];
                                let mut b0 = 0u16;
                                let mut b1 = 0u16;
                                for j in 0..11 {
                                    let (k0, k1) = ctx.digrams[j];
                                    let v0 = m_h[k0];
                                    let v1 = m_h[k1];
                                    y0[j] = v0;
                                    y1[j] = v1;
                                    if (v0 & 1) != 0 { b0 |= 1u16 << j; }
                                    if (v1 & 1) != 0 { b1 |= 1u16 << j; }
                                }
                                let s0 = ctx.syndrome_gf2_aff(b0);
                                let s1 = ctx.syndrome_gf2_aff(b1);
                                let allowed = ctx.synd_aff_mask[s0] & ctx.synd_aff_mask[s1];
                                if allowed == 0 {
                                    continue;
                                }
                                gf2_pass += 1;

                                for drop_idx in 0..11 {
                                    if ((allowed >> drop_idx) & 1) == 0 {
                                        continue;
                                    }
                                    if !ctx.check_gf13_drop(&y0, drop_idx) || !ctx.check_gf13_drop(&y1, drop_idx) {
                                        continue;
                                    }
                                    gf13_pass += 1;

                                    let mut sub_x = [[0u8; 3]; 10];
                                    let mut sub_y0 = [0u8; 10];
                                    let mut sub_y1 = [0u8; 10];
                                    let mut idx = 0;
                                    for j in 0..11 {
                                        if j != drop_idx {
                                            sub_x[idx] = ctx.x_all[j];
                                            sub_y0[idx] = y0[j];
                                            sub_y1[idx] = y1[j];
                                            idx += 1;
                                        }
                                    }
                                    if let Some((a_mat, b_vec)) = solve_invertible_2x2_crt(&sub_x, &sub_y0, &sub_y1, true) {
                                        if let Some(a_inv) = inv_2x2_mod26(a_mat) {
                                            crt_invertible += 1;
                                            let pt = decrypt_poly_hill_full(
                                                &ct_copy,
                                                key,
                                                pm,
                                                &poly_to_char[pa],
                                                &poly_to_idx[pa],
                                                &hill_to_char[ha],
                                                &hill_to_idx[ha],
                                                off,
                                                a_inv,
                                                b_vec,
                                                false,
                                            );
                                            let cribs = count_cribs(&pt);
                                            let tri_ll = lm_ref.score_slice(&pt);
                                            let ioc = ioc_slice(&pt);
                                            if tri_ll >= -820.0 {
                                                hits_tri820 += 1;
                                            }
                                            let cand = Candidate {
                                                part: "Part B",
                                                desc: format!(
                                                    "Hill->Poly | word={}({} {}) | hill={} off={} drop={} A={:?} b={:?}",
                                                    word.text,
                                                    poly_alphas[pa].name(),
                                                    pm.name(),
                                                    hill_alphas[ha].name(),
                                                    off,
                                                    drop_idx,
                                                    a_mat,
                                                    b_vec
                                                ),
                                                cribs,
                                                tri_ll,
                                                ioc,
                                                pt: u8_to_str(&pt),
                                            };
                                            if best_by_tri.as_ref().map_or(true, |b| tri_ll > b.tri_ll) {
                                                best_by_tri = Some(cand.clone());
                                            }
                                            if tri_ll >= -820.0 || notable.len() < 10 {
                                                notable.push(cand);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            PartBResult {
                configs,
                drop_systems,
                gf2_pass,
                gf13_pass,
                crt_invertible,
                hits_tri820,
                best_by_tri,
                notable,
            }
        }));
    }

    let mut total = PartBResult {
        configs: 0,
        drop_systems: 0,
        gf2_pass: 0,
        gf13_pass: 0,
        crt_invertible: 0,
        hits_tri820: 0,
        best_by_tri: None,
        notable: Vec::new(),
    };
    for h in handles {
        let r = h.join().unwrap();
        total.configs += r.configs;
        total.drop_systems += r.drop_systems;
        total.gf2_pass += r.gf2_pass;
        total.gf13_pass += r.gf13_pass;
        total.crt_invertible += r.crt_invertible;
        total.hits_tri820 += r.hits_tri820;
        if let Some(c) = r.best_by_tri {
            if total.best_by_tri.as_ref().map_or(true, |b| c.tri_ll > b.tri_ll) {
                total.best_by_tri = Some(c);
            }
        }
        total.notable.extend(r.notable);
    }
    total
}

// =============================================================================
// Part C: 1-2 Error-Tolerant Single-Layer Periodic / Quagmire III (p=4..15)
// =============================================================================

struct PartCResult {
    configs: u64,
    hits_21: u64,
    hits_22: u64,
    hits_tri820: u64,
    best_by_tri: Option<Candidate>,
    best_by_crib: Option<Candidate>,
    notable: Vec<Candidate>,
    general_q3_consistent: Vec<(usize, usize)>, // (period, count of 0/1/2-error subsets locally consistent)
}

fn decrypt_periodic_single(
    ct: &[u8; N],
    p: usize,
    mode: PolyMode,
    to_char: &[u8; 26],
    to_idx: &[u8; 26],
    lm: &LangModel,
) -> (usize, [u8; N], Vec<u8>) {
    let mut counts = [[0u8; 26]; 16];
    let mut res_total = [0u8; 16];
    for &(pos, pt_c) in &CRIBS {
        let p_i = to_idx[pt_c as usize];
        let c_i = to_idx[ct[pos] as usize];
        let k = poly_key_from_pt_ct(p_i, c_i, mode);
        let r = pos % p;
        counts[r][k as usize] += 1;
        res_total[r] += 1;
    }

    let mut key = [0u8; 16];
    let mut empty_or_tied = Vec::new();
    for r in 0..p {
        let mut best_cnt = 0u8;
        let mut best_k = 0u8;
        let mut ties = 0u8;
        for k in 0..26u8 {
            let c = counts[r][k as usize];
            if c > best_cnt {
                best_cnt = c;
                best_k = k;
                ties = 1;
            } else if c == best_cnt && c > 0 {
                ties += 1;
            }
        }
        if res_total[r] == 0 {
            let mut best_u = f32::NEG_INFINITY;
            let mut bk = 0u8;
            for k in 0..26u8 {
                let mut u = 0.0f32;
                let mut pos = r;
                while pos < N {
                    let p_i = poly_dec_idx(to_idx[ct[pos] as usize], k, mode);
                    u += lm.uni_logp[to_char[p_i as usize] as usize];
                    pos += p;
                }
                if u > best_u {
                    best_u = u;
                    bk = k;
                }
            }
            key[r] = bk;
            empty_or_tied.push((r, true));
        } else {
            key[r] = best_k;
            if ties > 1 {
                empty_or_tied.push((r, false));
            }
        }
    }

    let dec_fn = |k_arr: &[u8; 16]| -> [u8; N] {
        let mut pt = [0u8; N];
        for pos in 0..N {
            let p_i = poly_dec_idx(to_idx[ct[pos] as usize], k_arr[pos % p], mode);
            pt[pos] = to_char[p_i as usize];
        }
        pt
    };

    let mut pt = dec_fn(&key);
    if !empty_or_tied.is_empty() {
        let mut best_tri = lm.score_slice(&pt);
        for &(r, is_empty) in &empty_or_tied {
            let max_c = *counts[r].iter().max().unwrap();
            let orig_k = key[r];
            let mut best_k = orig_k;
            for k in 0..26u8 {
                if !is_empty && counts[r][k as usize] < max_c {
                    continue;
                }
                key[r] = k;
                let cand = dec_fn(&key);
                let sc = lm.score_slice(&cand);
                if sc > best_tri {
                    best_tri = sc;
                    best_k = k;
                }
            }
            key[r] = best_k;
        }
        pt = dec_fn(&key);
    }

    let cribs = count_cribs(&pt);
    let key_vec: Vec<u8> = (0..p).map(|r| to_char[key[r] as usize]).collect();
    (cribs, pt, key_vec)
}

/// Alphabet-independent Quagmire III / general periodic substitution consistency check
/// allowing 0, 1, or 2 arbitrary crib errors.
fn check_general_q3_consistency(ct: &[u8; N]) -> Vec<(usize, usize)> {
    let mut results = Vec::new();
    for p in 4..=15usize {
        let mut consistent_subsets = 0usize;
        // Enumerate all ways to drop 0, 1, or 2 of the 24 cribs
        let mut drop_sets: Vec<(usize, usize)> = Vec::with_capacity(301);
        drop_sets.push((99, 99)); // 0 drops
        for i in 0..24 {
            drop_sets.push((i, 99)); // 1 drop
        }
        for i in 0..24 {
            for j in (i + 1)..24 {
                drop_sets.push((i, j)); // 2 drops
            }
        }

        for &(d1, d2) in &drop_sets {
            let mut ok = true;
            // 1. Within each residue r, P -> C must be 1-to-1 (partial bijection)
            let mut p2c = [[255u8; 26]; 15];
            let mut c2p = [[255u8; 26]; 15];
            for idx in 0..24 {
                if idx == d1 || idx == d2 {
                    continue;
                }
                let (pos, pt_c) = CRIBS[idx];
                let ct_c = ct[pos];
                let r = pos % p;
                if p2c[r][pt_c as usize] != 255 && p2c[r][pt_c as usize] != ct_c {
                    ok = false;
                    break;
                }
                if c2p[r][ct_c as usize] != 255 && c2p[r][ct_c as usize] != pt_c {
                    ok = false;
                    break;
                }
                p2c[r][pt_c as usize] = ct_c;
                c2p[r][ct_c as usize] = pt_c;
            }
            if !ok {
                continue;
            }
            // 2. For Quagmire III (cyclic shift in some 26-cycle A), within each residue r:
            //    either shift == 0 (all P == C) or shift != 0 (NO fixed point P == C)!
            for r in 0..p {
                let mut has_fixed = false;
                let mut has_nonfixed = false;
                for x in 0..26u8 {
                    let y = p2c[r][x as usize];
                    if y != 255 {
                        if y == x {
                            has_fixed = true;
                        } else {
                            has_nonfixed = true;
                        }
                    }
                }
                if has_fixed && has_nonfixed {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            // 3. Cross-residue Q3 check: for any pair (r1, r2), E_{r2} o E_{r1}^{-1} is a cyclic shift
            //    so it cannot have BOTH a fixed point and a non-fixed point!
            'pair_chk: for r1 in 0..p {
                for r2 in (r1 + 1)..p {
                    let mut has_eq = false;
                    let mut has_neq = false;
                    for pt_c in 0..26usize {
                        let c1 = p2c[r1][pt_c];
                        let c2 = p2c[r2][pt_c];
                        if c1 != 255 && c2 != 255 {
                            if c1 == c2 {
                                has_eq = true;
                            } else {
                                has_neq = true;
                            }
                        }
                    }
                    if has_eq && has_neq {
                        ok = false;
                        break 'pair_chk;
                    }
                }
            }
            if ok {
                consistent_subsets += 1;
            }
        }
        results.push((p, consistent_subsets));
    }
    results
}

fn run_part_c(
    ct: &[u8; N],
    words: &Arc<Vec<WordEntry>>,
    lm: &Arc<LangModel>,
    min_crib_report: usize,
) -> PartCResult {
    let general_q3_consistent = check_general_q3_consistency(ct);

    // Build alphabet list: STD, KRYPTOS, + 169,426 dictionary keyword alphabets
    let n_words = words.len();
    let total_alphas = n_words + 2;
    let chunk = (total_alphas + NUM_THREADS - 1) / NUM_THREADS;
    let ct_copy = *ct;

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * chunk;
        let end = (start + chunk).min(total_alphas);
        let w_ref = Arc::clone(words);
        let lm_ref = Arc::clone(lm);

        handles.push(thread::spawn(move || {
            let modes = [PolyMode::Vig, PolyMode::Beau];
            let mut configs = 0u64;
            let mut hits_21 = 0u64;
            let mut hits_22 = 0u64;
            let mut hits_tri820 = 0u64;
            let mut best_by_tri: Option<Candidate> = None;
            let mut best_by_crib: Option<Candidate> = None;
            let mut notable: Vec<Candidate> = Vec::new();
            let mut k_vals = [0u8; 24];

            for idx in start..end {
                let (alpha_name, to_char, to_idx) = if idx == 0 {
                    let (tc, ti) = AlphaKind::Std.tables();
                    ("STD".to_string(), tc, ti)
                } else if idx == 1 {
                    let (tc, ti) = AlphaKind::Kry.tables();
                    ("KRYPTOS".to_string(), tc, ti)
                } else {
                    let w = &w_ref[idx - 2];
                    let (tc, ti) = keyword_alphabet(&w.key_std);
                    (w.text.clone(), tc, ti)
                };

                for &mode in &modes {
                    for c in 0..24 {
                        let p_i = to_idx[CRIBS[c].1 as usize];
                        let c_i = to_idx[ct_copy[CRIBS[c].0] as usize];
                        k_vals[c] = poly_key_from_pt_ct(p_i, c_i, mode);
                    }

                    for p in 4..=15usize {
                        configs += 1;
                        let mut counts = [[0u8; 26]; 15];
                        let mut max_per_r = [0u8; 15];
                        for c in 0..24 {
                            let r = CRIBS[c].0 % p;
                            let k = k_vals[c] as usize;
                            counts[r][k] += 1;
                            if counts[r][k] > max_per_r[r] {
                                max_per_r[r] = counts[r][k];
                            }
                        }
                        let mut max_cribs = 0usize;
                        for r in 0..p {
                            max_cribs += max_per_r[r] as usize;
                        }

                        if max_cribs >= min_crib_report {
                            let (cribs, pt, key_chars) = decrypt_periodic_single(
                                &ct_copy,
                                p,
                                mode,
                                &to_char,
                                &to_idx,
                                &lm_ref,
                            );
                            let tri_ll = lm_ref.score_slice(&pt);
                            let ioc = ioc_slice(&pt);

                            if cribs >= 21 {
                                hits_21 += 1;
                            }
                            if cribs >= 22 {
                                hits_22 += 1;
                            }
                            if tri_ll >= -820.0 {
                                hits_tri820 += 1;
                            }

                            let make_cand = || Candidate {
                                part: "Part C",
                                desc: format!(
                                    "Q3/Periodic | alpha={} {} p={} key={}",
                                    alpha_name,
                                    mode.name(),
                                    p,
                                    u8_to_str(&key_chars)
                                ),
                                cribs,
                                tri_ll,
                                ioc,
                                pt: u8_to_str(&pt),
                            };

                            if best_by_tri.as_ref().map_or(true, |b| tri_ll > b.tri_ll) {
                                best_by_tri = Some(make_cand());
                            }
                            if best_by_crib.as_ref().map_or(true, |b| {
                                cribs > b.cribs || (cribs == b.cribs && tri_ll > b.tri_ll)
                            }) {
                                best_by_crib = Some(make_cand());
                            }
                            if tri_ll >= -820.0 || cribs >= 22 {
                                if notable.len() < 20 {
                                    notable.push(make_cand());
                                }
                            }
                        }
                    }
                }
            }

            (configs, hits_21, hits_22, hits_tri820, best_by_tri, best_by_crib, notable)
        }));
    }

    let mut total = PartCResult {
        configs: 0,
        hits_21: 0,
        hits_22: 0,
        hits_tri820: 0,
        best_by_tri: None,
        best_by_crib: None,
        notable: Vec::new(),
        general_q3_consistent,
    };
    for h in handles {
        let (configs, h21, h22, h820, b_tri, b_crib, not) = h.join().unwrap();
        total.configs += configs;
        total.hits_21 += h21;
        total.hits_22 += h22;
        total.hits_tri820 += h820;
        if let Some(c) = b_tri {
            if total.best_by_tri.as_ref().map_or(true, |b| c.tri_ll > b.tri_ll) {
                total.best_by_tri = Some(c);
            }
        }
        if let Some(c) = b_crib {
            if total.best_by_crib.as_ref().map_or(true, |b| {
                c.cribs > b.cribs || (c.cribs == b.cribs && c.tri_ll > b.tri_ll)
            }) {
                total.best_by_crib = Some(c);
            }
        }
        total.notable.extend(not);
    }
    total
}

// =============================================================================
// Synthetic Self-Tests (2-Error Col(7)->Vig("KRYPTOS") + 1-Error Dict x Hill)
// =============================================================================

fn run_synthetic_tests(trans_list: &Arc<Vec<TransSpec>>, lm: &Arc<LangModel>) {
    println!("=== SYNTHETIC SELF-TESTS (ERROR-TOLERANT RECOVERY) ===");
    // 97-char real English plaintext with exact K4 cribs at 21..33 and 63..73
    let syn_pt_str =
        "THEREMAINSOFPASSAGEATEASTNORTHEASTWASREMOVEDWITHATREMBLINGHANDSBERLINCLOCKANDTHEABSENCEOFLIGHTLIE";
    assert_eq!(syn_pt_str.len(), N);
    let syn_pt_vec = str_to_u8(syn_pt_str);
    let mut syn_pt = [0u8; N];
    syn_pt.copy_from_slice(&syn_pt_vec);
    assert_eq!(count_cribs(&syn_pt), 24);
    let clean_tri = lm.score_slice(&syn_pt);
    let clean_ioc = ioc_slice(&syn_pt);
    println!(
        "Synthetic 97-char English PT: tri_ll={:.1}, IoC={:.4}, cribs=24/24",
        clean_tri, clean_ioc
    );

    // 1. Part A Self-Test: Col(w=7, perm=[3,0,5,1,6,2,4]) -> Vig("KRYPTOS", STD) + 2 CT corruptions!
    let perm = [3usize, 0, 5, 1, 6, 2, 4];
    let col7 = build_columnar(7, &perm, false);
    let key_kryptos = str_to_u8("KRYPTOS");
    let mut syn_ct = [0u8; N];
    for j in 0..N {
        let m = syn_pt[col7.dec_map[j]];
        syn_ct[j] = poly_enc_idx(m, key_kryptos[j % 7], PolyMode::Vig);
    }
    // Intentionally corrupt 2 ciphertext chars at positions corresponding to cribs 22 and 66!
    let err_pos1 = col7.enc_map[22];
    let err_pos2 = col7.enc_map[66];
    syn_ct[err_pos1] = (syn_ct[err_pos1] + 7) % 26;
    syn_ct[err_pos2] = (syn_ct[err_pos2] + 13) % 26;

    let res_a = run_part_a(&syn_ct, trans_list, lm, 21);
    let best_a = res_a.best_by_tri.as_ref().expect("Synthetic Part A failed to recover!");
    println!(
        "[PASS] Part A 2-Error Recovery: cribs={}/24, tri_ll={:.1}, IoC={:.4} | {}",
        best_a.cribs, best_a.tri_ll, best_a.ioc, best_a.desc
    );
    assert!(best_a.cribs == 22, "Expected 22/24 cribs on 2-error synthetic test, got {}", best_a.cribs);
    assert!(best_a.tri_ll >= -820.0, "Expected tri_ll >= -820 on 2-error synthetic test, got {}", best_a.tri_ll);

    // 2. Part B Self-Test: Vig("SHADOW", STD) -> 2x2 Hill([[3,3],[2,5]], STD, off=0) + 1 CT corruption!
    let w_shadow = WordEntry {
        text: "SHADOW".to_string(),
        key_std: str_to_u8("SHADOW"),
        key_kry: str_to_u8("SHADOW"),
    };
    let mut syn_ct_b = [0u8; N];
    let mut m_tmp = [0u8; N];
    for i in 0..N {
        m_tmp[i] = poly_enc_idx(syn_pt[i], w_shadow.key_std[i % 6], PolyMode::Vig);
    }
    let a_hill: [[u8; 2]; 2] = [[3, 3], [2, 5]]; // det = 15 - 6 = 9 (gcd(9,26)=1)
    let mut i = 0;
    while i + 1 < N {
        syn_ct_b[i] = ((a_hill[0][0] as u16 * m_tmp[i] as u16 + a_hill[0][1] as u16 * m_tmp[i + 1] as u16) % 26) as u8;
        syn_ct_b[i + 1] = ((a_hill[1][0] as u16 * m_tmp[i] as u16 + a_hill[1][1] as u16 * m_tmp[i + 1] as u16) % 26) as u8;
        i += 2;
    }
    syn_ct_b[96] = m_tmp[96];
    // Intentionally corrupt 1 ciphertext character inside aligned crib digram (66,67)
    syn_ct_b[66] = (syn_ct_b[66] + 5) % 26;

    let tiny_words = Arc::new(vec![w_shadow]);
    let res_b = run_part_b(&syn_ct_b, &tiny_words, lm);
    let best_b = res_b.best_by_tri.as_ref().expect("Synthetic Part B failed to recover!");
    println!(
        "[PASS] Part B 1-Error Recovery: cribs={}/24, tri_ll={:.1}, IoC={:.4} | {}",
        best_b.cribs, best_b.tri_ll, best_b.ioc, best_b.desc
    );
    assert!(best_b.cribs >= 22, "Expected >= 22/24 cribs on 1-error Hill synthetic test, got {}", best_b.cribs);
    assert!(best_b.tri_ll >= -820.0, "Expected tri_ll >= -820 on 1-error Hill synthetic test, got {}", best_b.tri_ll);
}

fn main() {
    let t0 = Instant::now();
    let lm = Arc::new(LangModel::new());

    // Benchmark real English K2 / K3
    let k2_u8 = str_to_u8(K2_BENCH_97);
    let k3_u8 = str_to_u8(K3_BENCH_97);
    println!("=== H78: ERROR-TOLERANT (1-2 CHAR SLIP) 2-STAGE RE-SCAN (16 THREADS) ===");
    println!(
        "Benchmarks: K2_97 tri_ll={:.1} IoC={:.4} | K3_97 tri_ll={:.1} IoC={:.4}",
        lm.score_slice(&k2_u8),
        ioc_slice(&k2_u8),
        lm.score_slice(&k3_u8),
        ioc_slice(&k3_u8)
    );

    let k4_vec = str_to_u8(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let trans_list = Arc::new(build_all_transpositions());
    let words = Arc::new(load_words(WORDLIST_PATH));
    println!(
        "Loaded {} unique transpositions (Col w=2..7 + InvCol + K3 rotations) and {} English words in {:.2}s",
        trans_list.len(),
        words.len(),
        t0.elapsed().as_secs_f64()
    );

    // 0. Synthetic Self-Tests
    run_synthetic_tests(&trans_list, &lm);

    // 1. Part A on K4
    let ta = Instant::now();
    let res_a = run_part_a(&k4_ct, &trans_list, &lm, 17);
    let dur_a = ta.elapsed().as_secs_f64();
    println!("\n=== PART A: 1-2 Error-Tolerant Columnar(w=2..7 + Inv + K3 Rot) x Periodic(p=4..12) ===");
    println!(
        "Configs: {} | Time: {:.2}s | cribs>=21: {} | cribs>=22: {} | tri_ll>=-820: {}",
        res_a.configs, dur_a, res_a.hits_21, res_a.hits_22, res_a.hits_tri820
    );
    if let Some(ref c) = res_a.best_by_crib {
        println!(
            "  Best by cribs: {}/24 | tri_ll={:.1} | IoC={:.4} | {}\n    PT: {}",
            c.cribs, c.tri_ll, c.ioc, c.desc, c.pt
        );
    }
    if let Some(ref c) = res_a.best_by_tri {
        println!(
            "  Best by tri_ll: {:.1} | cribs={}/24 | IoC={:.4} | {}\n    PT: {}",
            c.tri_ll, c.cribs, c.ioc, c.desc, c.pt
        );
    }

    // 2. Part B on K4
    let tb = Instant::now();
    let res_b = run_part_b(&k4_ct, &words, &lm);
    let dur_b = tb.elapsed().as_secs_f64();
    println!("\n=== PART B: 1-Error-Tolerant 169,426 Dict Words x 2x2 Hill (STD/KRYPTOS/HILL) ===");
    println!(
        "Configs: {} ({} 10-digram drop systems) | Time: {:.2}s | GF(2) pass: {} | GF(13) pass: {} | Invertible CRT: {} | tri_ll>=-820: {}",
        res_b.configs, res_b.drop_systems, dur_b, res_b.gf2_pass, res_b.gf13_pass, res_b.crt_invertible, res_b.hits_tri820
    );
    if let Some(ref c) = res_b.best_by_tri {
        println!(
            "  Best by tri_ll: {:.1} | cribs={}/24 | IoC={:.4} | {}\n    PT: {}",
            c.tri_ll, c.cribs, c.ioc, c.desc, c.pt
        );
    } else {
        println!("  Zero invertible mod-26 2x2 Hill solutions found across all 134M+ 1-drop systems.");
    }

    // 3. Part C on K4
    let tc = Instant::now();
    let res_c = run_part_c(&k4_ct, &words, &lm, 18);
    let dur_c = tc.elapsed().as_secs_f64();
    println!("\n=== PART C: 1-2 Error-Tolerant Single-Layer Periodic / Quagmire III (p=4..15) ===");
    println!(
        "Configs: {} | Time: {:.2}s | cribs>=21: {} | cribs>=22: {} | tri_ll>=-820: {}",
        res_c.configs, dur_c, res_c.hits_21, res_c.hits_22, res_c.hits_tri820
    );
    if let Some(ref c) = res_c.best_by_crib {
        println!(
            "  Best by cribs: {}/24 | tri_ll={:.1} | IoC={:.4} | {}\n    PT: {}",
            c.cribs, c.tri_ll, c.ioc, c.desc, c.pt
        );
    }
    if let Some(ref c) = res_c.best_by_tri {
        println!(
            "  Best by tri_ll: {:.1} | cribs={}/24 | IoC={:.4} | {}\n    PT: {}",
            c.tri_ll, c.cribs, c.ioc, c.desc, c.pt
        );
    }
    print!("  General (Arbitrary-Alphabet) Q3 0/1/2-error locally consistent subsets (out of 301): ");
    for (p, cnt) in &res_c.general_q3_consistent {
        print!("p={}:{} ", p, cnt);
    }
    println!();

    let total_configs = res_a.configs + res_b.drop_systems + res_c.configs;
    let total_time = t0.elapsed().as_secs_f64();
    println!("\n=== H78 SUMMARY ===");
    println!(
        "Total configs/drop-systems evaluated: {} (Part A: {}, Part B: {} configs / {} drop-systems, Part C: {})",
        total_configs, res_a.configs, res_b.configs, res_b.drop_systems, res_c.configs
    );
    println!("Total elapsed time: {:.2}s", total_time);
    let any_promising = res_a.hits_tri820 > 0 || res_b.hits_tri820 > 0 || res_c.hits_tri820 > 0;
    println!(
        "Real-English hits (tri_ll >= -820): {} -> Recommended status: {}",
        res_a.hits_tri820 + res_b.hits_tri820 + res_c.hits_tri820,
        if any_promising { "promising" } else { "ruled_out" }
    );
}
