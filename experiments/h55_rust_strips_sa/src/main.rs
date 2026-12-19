use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_K: usize = 14;
const MIN_STRIP_LEN: usize = 2;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const K3_BENCH_97: &str =
    "SLOWLYDESPARATLYSLOWLYTHEREMAINSOFPASSAGEDEBRISTHATENCUMBEREDTHELOWERPARTOFTHEDOORWAYWASREMOVEDWI";
const K2_BENCH_97: &str =
    "ITWASTOTALLYINVISIBLEHOWSTHATPOSSIBLETHEYUSEDTHEEARTHSMAGNETICFIELDXTHEINFORMATIONWASGATHEREDANDT";

// 24 official K4 cribs: (0-indexed pos, plaintext char 0..25)
const K4_CRIBS: [(usize, u8); 24] = [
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

const K_VALUES: [usize; 9] = [4, 5, 6, 7, 8, 9, 10, 12, 14];

// Standard English unigram frequencies (percent, Norvig / Google Books)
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

// Top-150 English trigrams (matches h41 benchmark: ~ -759.9 for 97-char English)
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
    fn score_97(&self, text: &[u8; N]) -> f32 {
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
fn compute_ioc(text: &[u8; N]) -> f64 {
    let mut counts = [0u32; 26];
    for &c in text {
        counts[c as usize] += 1;
    }
    let mut num = 0u64;
    for &cnt in &counts {
        num += (cnt as u64) * (cnt.saturating_sub(1) as u64);
    }
    (num as f64) / ((N * (N - 1)) as f64)
}

#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(0xBF58476D1CE4E5B9);
        Rng { state: if s == 0 { 0xCAFEBABE12345678 } else { s } }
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
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AlphaKind {
    Std,
    Kryptos,
}

impl AlphaKind {
    fn name(self) -> &'static str {
        match self {
            AlphaKind::Std => "STD",
            AlphaKind::Kryptos => "KRYPTOS",
        }
    }
    fn letters(self) -> &'static str {
        match self {
            AlphaKind::Std => STD_ALPHA_STR,
            AlphaKind::Kryptos => KRYPTOS_ALPHA_STR,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PolyVariant {
    Vig,
    Beau,
    Var,
}

impl PolyVariant {
    fn name(self) -> &'static str {
        match self {
            PolyVariant::Vig => "Vig",
            PolyVariant::Beau => "Beau",
            PolyVariant::Var => "Var",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayerOrder {
    SubThenStrips,
    StripsThenSub,
}

impl LayerOrder {
    fn name(self) -> &'static str {
        match self {
            LayerOrder::SubThenStrips => "Sub->Strips",
            LayerOrder::StripsThenSub => "Strips->Sub",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StripMode {
    EqualFwd,
    EqualRev,
    VarFwd,
    VarRev,
}

impl StripMode {
    fn name(self) -> &'static str {
        match self {
            StripMode::EqualFwd => "EqualFwd",
            StripMode::EqualRev => "EqualRev",
            StripMode::VarFwd => "VarFwd",
            StripMode::VarRev => "VarRev",
        }
    }
    fn allow_rev(self) -> bool {
        matches!(self, StripMode::EqualRev | StripMode::VarRev)
    }
    fn var_cuts(self) -> bool {
        matches!(self, StripMode::VarFwd | StripMode::VarRev)
    }
}

struct PolyTables {
    enc: [[u8; 26]; 26],      // [pt_ch][key_idx] -> ct_ch
    dec: [[u8; 26]; 26],      // [ct_ch][key_idx] -> pt_ch
    req_key: [[u8; 26]; 26],  // [ct_ch][pt_ch] -> key_idx
    p2a: [u8; 26],            // key_idx -> display letter
    uni_dec: [[f32; 26]; 26], // [ct_ch][key_idx] -> uni_logp[dec[ct_ch][key_idx]]
}

impl PolyTables {
    fn new(alpha: AlphaKind, variant: PolyVariant, lm: &LangModel) -> Self {
        let bytes = alpha.letters().as_bytes();
        let mut p2a = [0u8; 26];
        let mut a2p = [0usize; 26];
        for i in 0..26 {
            let ch = bytes[i] - b'A';
            p2a[i] = ch;
            a2p[ch as usize] = i;
        }
        let mut enc = [[0u8; 26]; 26];
        let mut dec = [[0u8; 26]; 26];
        let mut req_key = [[0u8; 26]; 26];
        let mut uni_dec = [[0.0f32; 26]; 26];

        for p_ch in 0..26usize {
            let p_i = a2p[p_ch];
            for k_i in 0..26usize {
                let c_i = match variant {
                    PolyVariant::Vig => (p_i + k_i) % 26,
                    PolyVariant::Beau => (k_i + 26 - p_i) % 26,
                    PolyVariant::Var => (p_i + 26 - k_i) % 26,
                };
                let c_ch = p2a[c_i];
                enc[p_ch][k_i] = c_ch;
                dec[c_ch as usize][k_i] = p_ch as u8;
                req_key[c_ch as usize][p_ch] = k_i as u8;
            }
        }
        for c_ch in 0..26usize {
            for k_i in 0..26usize {
                uni_dec[c_ch][k_i] = lm.uni_logp[dec[c_ch][k_i] as usize];
            }
        }

        PolyTables {
            enc,
            dec,
            req_key,
            p2a,
            uni_dec,
        }
    }
}

#[derive(Clone)]
struct StripState {
    k: usize,
    cuts: [usize; MAX_K + 1],
    order: [usize; MAX_K],
    rev: [bool; MAX_K],
}

impl StripState {
    fn equal_init(k: usize) -> Self {
        let mut cuts = [0usize; MAX_K + 1];
        let q = N / k;
        let rem = N % k;
        let mut pos = 0;
        for i in 0..k {
            cuts[i] = pos;
            pos += q + if i < rem { 1 } else { 0 };
        }
        cuts[k] = N;
        let mut order = [0usize; MAX_K];
        for i in 0..k {
            order[i] = i;
        }
        StripState {
            k,
            cuts,
            order,
            rev: [false; MAX_K],
        }
    }

    fn random_init(k: usize, mode: StripMode, rng: &mut Rng) -> Self {
        let mut st = Self::equal_init(k);
        // Shuffle order
        for i in (1..k).rev() {
            let j = rng.next_usize(i + 1);
            st.order.swap(i, j);
        }
        if mode.allow_rev() {
            for i in 0..k {
                st.rev[i] = (rng.next_u64() & 1) != 0;
            }
        }
        if mode.var_cuts() {
            // Randomize cut points with MIN_STRIP_LEN
            for _ in 0..(k * 4) {
                let idx = 1 + rng.next_usize(k - 1);
                let lo = st.cuts[idx - 1] + MIN_STRIP_LEN;
                let hi = st.cuts[idx + 1] - MIN_STRIP_LEN;
                if hi >= lo {
                    st.cuts[idx] = lo + rng.next_usize(hi - lo + 1);
                }
            }
        }
        st
    }

    // Build fwd_map such that encryption is Y[fwd_map[i]] = X[i] and decryption is X[i] = Y[fwd_map[i]].
    #[inline(always)]
    fn build_fwd_map(&self, fwd_map: &mut [usize; N]) {
        let mut out_pos = 0usize;
        for j in 0..self.k {
            let s = self.order[j];
            let start = self.cuts[s];
            let end = self.cuts[s + 1];
            if !self.rev[s] {
                for in_pos in start..end {
                    fwd_map[in_pos] = out_pos;
                    out_pos += 1;
                }
            } else {
                for in_pos in (start..end).rev() {
                    fwd_map[in_pos] = out_pos;
                    out_pos += 1;
                }
            }
        }
    }
}

fn encrypt_full(
    pt: &[u8; N],
    st: &StripState,
    key: &[usize],
    tbl: &PolyTables,
    layer: LayerOrder,
) -> [u8; N] {
    let p = key.len();
    let mut fwd_map = [0usize; N];
    st.build_fwd_map(&mut fwd_map);
    let mut ct = [0u8; N];
    match layer {
        LayerOrder::SubThenStrips => {
            let mut mid = [0u8; N];
            for i in 0..N {
                mid[i] = tbl.enc[pt[i] as usize][key[i % p]];
            }
            for i in 0..N {
                ct[fwd_map[i]] = mid[i];
            }
        }
        LayerOrder::StripsThenSub => {
            let mut mid = [0u8; N];
            for i in 0..N {
                mid[fwd_map[i]] = pt[i];
            }
            for j in 0..N {
                ct[j] = tbl.enc[mid[j] as usize][key[j % p]];
            }
        }
    }
    ct
}

fn decrypt_full(
    ct: &[u8; N],
    st: &StripState,
    key: &[usize],
    tbl: &PolyTables,
    layer: LayerOrder,
) -> [u8; N] {
    let p = key.len();
    let mut fwd_map = [0usize; N];
    st.build_fwd_map(&mut fwd_map);
    let mut pt = [0u8; N];
    match layer {
        LayerOrder::SubThenStrips => {
            for i in 0..N {
                let m = ct[fwd_map[i]];
                pt[i] = tbl.dec[m as usize][key[i % p]];
            }
        }
        LayerOrder::StripsThenSub => {
            let mut mid = [0u8; N];
            for j in 0..N {
                mid[j] = tbl.dec[ct[j] as usize][key[j % p]];
            }
            for i in 0..N {
                pt[i] = mid[fwd_map[i]];
            }
        }
    }
    pt
}

const W_CRIB: f32 = 28.0;
const W_IOC: f32 = 400.0;

struct EvalContext<'a> {
    ct: &'a [u8; N],
    cribs: &'a [(usize, u8); 24],
    lm: &'a LangModel,
    tbl: &'a PolyTables,
    p: usize,
    layer: LayerOrder,
    // Precomputed for StripsThenSub: uni_ct[r][k] = sum_{j % p == r} uni_logp[dec(ct[j], k)]
    uni_ct: [[f32; 26]; 12],
}

impl<'a> EvalContext<'a> {
    fn new(
        ct: &'a [u8; N],
        cribs: &'a [(usize, u8); 24],
        lm: &'a LangModel,
        tbl: &'a PolyTables,
        p: usize,
        layer: LayerOrder,
    ) -> Self {
        let mut uni_ct = [[0.0f32; 26]; 12];
        if layer == LayerOrder::StripsThenSub {
            for j in 0..N {
                let r = j % p;
                let c = ct[j] as usize;
                for k in 0..26 {
                    uni_ct[r][k] += tbl.uni_dec[c][k];
                }
            }
        }
        EvalContext {
            ct,
            cribs,
            lm,
            tbl,
            p,
            layer,
            uni_ct,
        }
    }

    #[inline(always)]
    fn evaluate(
        &self,
        st: &StripState,
        fwd_map: &mut [usize; N],
        pt: &mut [u8; N],
        best_key: &mut [usize; 12],
    ) -> (f32, u8, f32, f64) {
        st.build_fwd_map(fwd_map);
        let p = self.p;
        let mut votes = [[0u8; 26]; 12];
        let mut max_v = [0u8; 12];

        match self.layer {
            LayerOrder::SubThenStrips => {
                let mut mid = [0u8; N];
                for i in 0..N {
                    mid[i] = self.ct[fwd_map[i]];
                }
                for &(pos, pch) in self.cribs {
                    let r = pos % p;
                    let k = self.tbl.req_key[mid[pos] as usize][pch as usize] as usize;
                    let v = votes[r][k] + 1;
                    votes[r][k] = v;
                    if v > max_v[r] {
                        max_v[r] = v;
                    }
                }
                let mut crib_hits = 0u8;
                for r in 0..p {
                    let mv = max_v[r];
                    crib_hits += mv;
                    let mut best_k = 0usize;
                    let mut best_u = -1e9f32;
                    for k in 0..26 {
                        if votes[r][k] == mv {
                            let mut u = 0.0f32;
                            let mut pos = r;
                            while pos < N {
                                u += self.tbl.uni_dec[mid[pos] as usize][k];
                                pos += p;
                            }
                            if u > best_u {
                                best_u = u;
                                best_k = k;
                            }
                        }
                    }
                    best_key[r] = best_k;
                }
                for i in 0..N {
                    pt[i] = self.tbl.dec[mid[i] as usize][best_key[i % p]];
                }
                let tri = self.lm.score_97(pt);
                let ioc = compute_ioc(pt);
                let energy = W_CRIB * (crib_hits as f32) + tri + W_IOC * (ioc as f32);
                (energy, crib_hits, tri, ioc)
            }
            LayerOrder::StripsThenSub => {
                for &(pos, pch) in self.cribs {
                    let j = fwd_map[pos];
                    let r = j % p;
                    let k = self.tbl.req_key[self.ct[j] as usize][pch as usize] as usize;
                    let v = votes[r][k] + 1;
                    votes[r][k] = v;
                    if v > max_v[r] {
                        max_v[r] = v;
                    }
                }
                let mut crib_hits = 0u8;
                for r in 0..p {
                    let mv = max_v[r];
                    crib_hits += mv;
                    let mut best_k = 0usize;
                    let mut best_u = -1e9f32;
                    for k in 0..26 {
                        if votes[r][k] == mv {
                            let u = self.uni_ct[r][k];
                            if u > best_u {
                                best_u = u;
                                best_k = k;
                            }
                        }
                    }
                    best_key[r] = best_k;
                }
                let mut mid = [0u8; N];
                for j in 0..N {
                    mid[j] = self.tbl.dec[self.ct[j] as usize][best_key[j % p]];
                }
                for i in 0..N {
                    pt[i] = mid[fwd_map[i]];
                }
                let tri = self.lm.score_97(pt);
                let ioc = compute_ioc(pt);
                let energy = W_CRIB * (crib_hits as f32) + tri + W_IOC * (ioc as f32);
                (energy, crib_hits, tri, ioc)
            }
        }
    }

    // Polish key[0..p] using exact trigram + crib coordinate ascent for the best found strip state
    fn polish_key(
        &self,
        st: &StripState,
        key: &mut [usize; 12],
    ) -> (f32, u8, f32, f64, [u8; N]) {
        let p = self.p;
        let mut best_pt = decrypt_full(self.ct, st, &key[..p], self.tbl, self.layer);
        let count_cribs = |pt: &[u8; N]| -> u8 {
            let mut h = 0u8;
            for &(pos, ch) in self.cribs {
                if pt[pos] == ch {
                    h += 1;
                }
            }
            h
        };
        let mut best_hits = count_cribs(&best_pt);
        let mut best_tri = self.lm.score_97(&best_pt);
        let mut best_ioc = compute_ioc(&best_pt);
        let mut best_e = W_CRIB * (best_hits as f32) + best_tri + W_IOC * (best_ioc as f32);

        for _pass in 0..2 {
            let mut improved = false;
            for r in 0..p {
                let orig_k = key[r];
                let mut best_k = orig_k;
                for cand_k in 0..26 {
                    if cand_k == orig_k {
                        continue;
                    }
                    key[r] = cand_k;
                    let pt = decrypt_full(self.ct, st, &key[..p], self.tbl, self.layer);
                    let hits = count_cribs(&pt);
                    let tri = self.lm.score_97(&pt);
                    let ioc = compute_ioc(&pt);
                    let e = W_CRIB * (hits as f32) + tri + W_IOC * (ioc as f32);
                    if e > best_e {
                        best_e = e;
                        best_hits = hits;
                        best_tri = tri;
                        best_ioc = ioc;
                        best_pt = pt;
                        best_k = cand_k;
                        improved = true;
                    }
                }
                key[r] = best_k;
            }
            if !improved {
                break;
            }
        }
        (best_e, best_hits, best_tri, best_ioc, best_pt)
    }
}

#[derive(Clone)]
struct Candidate {
    energy: f32,
    crib_hits: u8,
    tri_ll: f32,
    ioc: f64,
    k: usize,
    p: usize,
    alpha: AlphaKind,
    variant: PolyVariant,
    layer: LayerOrder,
    mode: StripMode,
    key: [usize; 12],
    state: StripState,
    pt: [u8; N],
}

fn mutate_state(st: &mut StripState, mode: StripMode, rng: &mut Rng) {
    let k = st.k;
    let roll = rng.next_usize(100);
    let var_cuts = mode.var_cuts();
    let allow_rev = mode.allow_rev();

    if var_cuts && roll < 32 {
        // Mutate cut points
        if rng.next_usize(100) < 75 {
            // Single cut shift
            let idx = 1 + rng.next_usize(k - 1);
            let lo = st.cuts[idx - 1] + MIN_STRIP_LEN;
            let hi = st.cuts[idx + 1] - MIN_STRIP_LEN;
            if hi > lo {
                if rng.next_usize(100) < 70 {
                    // Small local step +-1..3
                    let delta = (rng.next_usize(3) + 1) as isize;
                    let dir = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
                    let nv = (st.cuts[idx] as isize + dir * delta).clamp(lo as isize, hi as isize) as usize;
                    if nv != st.cuts[idx] {
                        st.cuts[idx] = nv;
                        return;
                    }
                }
                st.cuts[idx] = lo + rng.next_usize(hi - lo + 1);
            }
        } else if k >= 3 {
            // Shift two adjacent cuts together by +-1 or +-2
            let idx = 1 + rng.next_usize(k - 2);
            let dir: isize = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
            let step: isize = if (rng.next_u64() & 1) == 0 { 1 } else { 2 };
            let d = dir * step;
            let c1 = st.cuts[idx] as isize + d;
            let c2 = st.cuts[idx + 1] as isize + d;
            if c1 >= (st.cuts[idx - 1] + MIN_STRIP_LEN) as isize
                && c2 <= (st.cuts[idx + 2] - MIN_STRIP_LEN) as isize
            {
                st.cuts[idx] = c1 as usize;
                st.cuts[idx + 1] = c2 as usize;
            }
        }
    } else if allow_rev && roll >= 82 {
        // Flip reversal of one strip
        let idx = rng.next_usize(k);
        st.rev[idx] = !st.rev[idx];
    } else {
        let sub = rng.next_usize(100);
        if sub < 50 {
            // Swap two positions in order
            let a = rng.next_usize(k);
            let mut b = rng.next_usize(k - 1);
            if b >= a {
                b += 1;
            }
            st.order.swap(a, b);
        } else if sub < 85 {
            // Relocate strip from a to b
            let a = rng.next_usize(k);
            let mut b = rng.next_usize(k - 1);
            if b >= a {
                b += 1;
            }
            let val = st.order[a];
            if a < b {
                for i in a..b {
                    st.order[i] = st.order[i + 1];
                }
            } else {
                for i in (b..a).rev() {
                    st.order[i + 1] = st.order[i];
                }
            }
            st.order[b] = val;
        } else {
            // Reverse a subsegment of order (2-opt)
            let mut a = rng.next_usize(k);
            let mut b = rng.next_usize(k);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            if a == b {
                b = (a + 1) % k;
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
            }
            st.order[a..=b].reverse();
        }
    }
}

fn run_sa(
    ctx: &EvalContext,
    k: usize,
    mode: StripMode,
    alpha: AlphaKind,
    variant: PolyVariant,
    restarts: usize,
    steps_per_restart: usize,
    seed: u64,
    states_counter: &mut u64,
) -> Candidate {
    let mut rng = Rng::new(seed);
    let mut fwd_map = [0usize; N];
    let mut pt = [0u8; N];
    let mut key_buf = [0usize; 12];

    let mut global_best: Option<Candidate> = None;

    let t_start: f32 = 18.0;
    let t_end: f32 = 0.25;
    let cooling = (t_end / t_start).powf(1.0 / (steps_per_restart.max(1) as f32));

    for _r in 0..restarts {
        let mut cur = StripState::random_init(k, mode, &mut rng);
        let (mut cur_e, mut cur_h, mut cur_tri, mut cur_ioc) =
            ctx.evaluate(&cur, &mut fwd_map, &mut pt, &mut key_buf);
        *states_counter += 1;

        let mut best_st = cur.clone();
        let mut best_key = key_buf;
        let mut best_e = cur_e;

        let mut temp = t_start;
        for _step in 0..steps_per_restart {
            let mut prop = cur.clone();
            mutate_state(&mut prop, mode, &mut rng);
            let (pe, ph, ptri, pioc) =
                ctx.evaluate(&prop, &mut fwd_map, &mut pt, &mut key_buf);
            *states_counter += 1;

            let delta = pe - cur_e;
            if delta >= 0.0 || rng.next_f32() < (delta / temp).exp() {
                cur = prop;
                cur_e = pe;
                cur_h = ph;
                cur_tri = ptri;
                cur_ioc = pioc;
                if cur_e > best_e {
                    best_e = cur_e;
                    best_st = cur.clone();
                    best_key = key_buf;
                }
            }
            temp *= cooling;
        }

        let _ = (cur_h, cur_tri, cur_ioc);
        // Polish key with exact trigram coordinate ascent
        let (pe, ph, ptri, pioc, ppt) = ctx.polish_key(&best_st, &mut best_key);
        let is_better = match &global_best {
            None => true,
            Some(gb) => pe > gb.energy,
        };
        if is_better {
            global_best = Some(Candidate {
                energy: pe,
                crib_hits: ph,
                tri_ll: ptri,
                ioc: pioc,
                k,
                p: ctx.p,
                alpha,
                variant,
                layer: ctx.layer,
                mode,
                key: best_key,
                state: best_st,
                pt: ppt,
            });
        }
    }

    global_best.unwrap()
}

// Exhaustive search for small k in EqualFwd (k <= 6) and EqualRev (k == 4)
fn next_perm(a: &mut [usize]) -> bool {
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

fn run_exhaustive_equal(
    ctx: &EvalContext,
    k: usize,
    mode: StripMode,
    alpha: AlphaKind,
    variant: PolyVariant,
    states_counter: &mut u64,
) -> Candidate {
    let mut st = StripState::equal_init(k);
    let mut fwd_map = [0usize; N];
    let mut pt = [0u8; N];
    let mut key_buf = [0usize; 12];

    let mut best_e = -1e18f32;
    let mut best_st = st.clone();
    let mut best_key = [0usize; 12];

    let rev_limit: usize = if mode.allow_rev() { 1usize << k } else { 1 };
    loop {
        for mask in 0..rev_limit {
            for i in 0..k {
                st.rev[i] = ((mask >> i) & 1) != 0;
            }
            let (e, _, _, _) = ctx.evaluate(&st, &mut fwd_map, &mut pt, &mut key_buf);
            *states_counter += 1;
            if e > best_e {
                best_e = e;
                best_st = st.clone();
                best_key = key_buf;
            }
        }
        if !next_perm(&mut st.order[..k]) {
            break;
        }
    }

    let (pe, ph, ptri, pioc, ppt) = ctx.polish_key(&best_st, &mut best_key);
    Candidate {
        energy: pe,
        crib_hits: ph,
        tri_ll: ptri,
        ioc: pioc,
        k,
        p: ctx.p,
        alpha,
        variant,
        layer: ctx.layer,
        mode,
        key: best_key,
        state: best_st,
        pt: ppt,
    }
}

fn parse_97(s: &str) -> [u8; N] {
    let b = s.as_bytes();
    assert_eq!(b.len(), N);
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = b[i] - b'A';
    }
    out
}

fn to_string_97(arr: &[u8; N]) -> String {
    let mut s = String::with_capacity(N);
    for &c in arr {
        s.push((c + b'A') as char);
    }
    s
}

fn key_to_string(key: &[usize], tbl: &PolyTables) -> String {
    let mut s = String::with_capacity(key.len());
    for &k in key {
        s.push((tbl.p2a[k] + b'A') as char);
    }
    s
}

fn run_self_tests(lm: &LangModel) -> bool {
    println!("=== Self-Test 1: Exact Roundtrip Verification ===");
    let k3_pt = parse_97(K3_BENCH_97);
    let k2_pt = parse_97(K2_BENCH_97);
    let k3_tri = lm.score_97(&k3_pt);
    let k2_tri = lm.score_97(&k2_pt);
    println!(
        "Benchmarks: K3_97 tri_ll = {:.2} (IoC={:.4}), K2_97 tri_ll = {:.2} (IoC={:.4})",
        k3_tri,
        compute_ioc(&k3_pt),
        k2_tri,
        compute_ioc(&k2_pt)
    );

    let mut rng = Rng::new(42);
    for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
        for &variant in &[PolyVariant::Vig, PolyVariant::Beau, PolyVariant::Var] {
            let tbl = PolyTables::new(alpha, variant, lm);
            for &layer in &[LayerOrder::SubThenStrips, LayerOrder::StripsThenSub] {
                for &mode in &[
                    StripMode::EqualFwd,
                    StripMode::EqualRev,
                    StripMode::VarFwd,
                    StripMode::VarRev,
                ] {
                    let st = StripState::random_init(7, mode, &mut rng);
                    let key = [3usize, 11, 20, 5, 17, 0, 9];
                    let ct = encrypt_full(&k3_pt, &st, &key, &tbl, layer);
                    let dec = decrypt_full(&ct, &st, &key, &tbl, layer);
                    assert_eq!(dec, k3_pt, "Roundtrip failed!");
                }
            }
        }
    }
    println!("Roundtrip PASSED across all 24 (Alpha x Variant x Layer x StripMode) combos.");

    // Synthetic cribs at the exact K4 crib positions (21..34, 63..74) using K3_BENCH_97
    let mut syn_cribs = [(0usize, 0u8); 24];
    for (idx, &(pos, _)) in K4_CRIBS.iter().enumerate() {
        syn_cribs[idx] = (pos, k3_pt[pos]);
    }

    println!("\n=== Self-Test 2A: SA Recovery (EqualRev k=7 + KRYPTOS Vig p=7, Sub->Strips) ===");
    let tbl_kv = PolyTables::new(AlphaKind::Kryptos, PolyVariant::Vig, lm);
    let mut true_st1 = StripState::equal_init(7);
    true_st1.order[..7].copy_from_slice(&[4, 1, 6, 0, 5, 2, 3]);
    true_st1.rev[..7].copy_from_slice(&[false, true, false, false, true, false, true]);
    let true_key1 = [0usize, 1, 2, 3, 4, 5, 6]; // "KRYPTOS" in KRYPTOS alphabet
    let syn_ct1 = encrypt_full(&k3_pt, &true_st1, &true_key1, &tbl_kv, LayerOrder::SubThenStrips);
    let ctx1 = EvalContext::new(
        &syn_ct1,
        &syn_cribs,
        lm,
        &tbl_kv,
        7,
        LayerOrder::SubThenStrips,
    );
    let mut states1 = 0u64;
    let res1 = run_sa(
        &ctx1,
        7,
        StripMode::EqualRev,
        AlphaKind::Kryptos,
        PolyVariant::Vig,
        6,
        35_000,
        12345,
        &mut states1,
    );
    println!(
        "Recovered: cribs={}/24, tri_ll={:.2} (target {:.2}), IoC={:.4}, key={}, exact_match={}",
        res1.crib_hits,
        res1.tri_ll,
        k3_tri,
        res1.ioc,
        key_to_string(&res1.key[..7], &tbl_kv),
        res1.pt == k3_pt
    );
    println!("  PT: {}", to_string_97(&res1.pt));

    println!("\n=== Self-Test 2B: SA Recovery (VarFwd k=7 + KRYPTOS Vig p=7, Strips->Sub) ===");
    let mut true_st2 = StripState::equal_init(7);
    true_st2.cuts[..8].copy_from_slice(&[0, 11, 25, 39, 51, 68, 82, 97]);
    true_st2.order[..7].copy_from_slice(&[2, 5, 0, 6, 3, 1, 4]);
    let true_key2 = [10usize, 3, 19, 7, 22, 1, 14];
    let syn_ct2 = encrypt_full(&k3_pt, &true_st2, &true_key2, &tbl_kv, LayerOrder::StripsThenSub);
    let ctx2 = EvalContext::new(
        &syn_ct2,
        &syn_cribs,
        lm,
        &tbl_kv,
        7,
        LayerOrder::StripsThenSub,
    );
    let mut states2 = 0u64;
    let res2 = run_sa(
        &ctx2,
        7,
        StripMode::VarFwd,
        AlphaKind::Kryptos,
        PolyVariant::Vig,
        8,
        50_000,
        67890,
        &mut states2,
    );
    println!(
        "Recovered: cribs={}/24, tri_ll={:.2} (target {:.2}), IoC={:.4}, key={}, exact_match={}",
        res2.crib_hits,
        res2.tri_ll,
        k3_tri,
        res2.ioc,
        key_to_string(&res2.key[..7], &tbl_kv),
        res2.pt == k3_pt
    );
    println!("  PT: {}", to_string_97(&res2.pt));

    let ok = res1.crib_hits == 24 && res1.tri_ll > -780.0 && res2.crib_hits == 24 && res2.tri_ll > -780.0;
    println!("Self-Test Verdict: {}\n", if ok { "PASSED" } else { "FAILED" });
    ok
}

#[derive(Clone, Copy)]
struct Task {
    k: usize,
    p: usize,
    alpha: AlphaKind,
    variant: PolyVariant,
    layer: LayerOrder,
    mode: StripMode,
}

fn main() {
    let t0 = Instant::now();
    let lm = Arc::new(LangModel::new());

    let self_ok = run_self_tests(&lm);
    assert!(self_ok, "Self-test failed! Aborting K4 scan.");

    let k4_ct = Arc::new(parse_97(K4_CT_STR));

    // Precompute PolyTables for all 6 (Alpha, Variant) pairs
    let mut tables_vec = Vec::new();
    for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
        for &variant in &[PolyVariant::Vig, PolyVariant::Beau, PolyVariant::Var] {
            tables_vec.push((alpha, variant, PolyTables::new(alpha, variant, &lm)));
        }
    }
    let tables = Arc::new(tables_vec);

    let mut tasks = Vec::new();
    for &k in &K_VALUES {
        for p in 1..=12usize {
            for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
                for &variant in &[PolyVariant::Vig, PolyVariant::Beau, PolyVariant::Var] {
                    if p == 1 && variant == PolyVariant::Var {
                        continue; // Identical to Vig at p=1
                    }
                    for &layer in &[LayerOrder::SubThenStrips, LayerOrder::StripsThenSub] {
                        for &mode in &[
                            StripMode::EqualFwd,
                            StripMode::EqualRev,
                            StripMode::VarFwd,
                            StripMode::VarRev,
                        ] {
                            tasks.push(Task {
                                k,
                                p,
                                alpha,
                                variant,
                                layer,
                                mode,
                            });
                        }
                    }
                }
            }
        }
    }

    let total_tasks = tasks.len();
    println!(
        "=== H55 K4 Scan: {} tasks across {} threads (k in {:?}, p=1..12, STD/KRYPTOS, Vig/Beau/Var, both orders, Equal/Var x Fwd/Rev) ===",
        total_tasks, NUM_THREADS, K_VALUES
    );

    let tasks = Arc::new(tasks);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let total_states = Arc::new(AtomicU64::new(0));

    let scan_t0 = Instant::now();
    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let lm = Arc::clone(&lm);
        let k4_ct = Arc::clone(&k4_ct);
        let tables = Arc::clone(&tables);
        let tasks = Arc::clone(&tasks);
        let next_idx = Arc::clone(&next_idx);
        let total_states = Arc::clone(&total_states);

        handles.push(thread::spawn(move || {
            let mut local_states = 0u64;
            let mut top_cands: Vec<Candidate> = Vec::with_capacity(32);

            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let task = tasks[idx];
                let tbl = &tables
                    .iter()
                    .find(|(a, v, _)| *a == task.alpha && *v == task.variant)
                    .unwrap()
                    .2;

                let ctx = EvalContext::new(&k4_ct, &K4_CRIBS, &lm, tbl, task.p, task.layer);
                let seed = ((idx as u64 + 1) * 0x9E3779B97F4A7C15) ^ ((tid as u64 + 1) * 0xBF58476D1CE4E5B9);

                let cand = if (task.mode == StripMode::EqualFwd && task.k <= 6)
                    || (task.mode == StripMode::EqualRev && task.k == 4)
                {
                    run_exhaustive_equal(&ctx, task.k, task.mode, task.alpha, task.variant, &mut local_states)
                } else {
                    let (restarts, steps) = match task.mode {
                        StripMode::EqualFwd => (2, 10_000 + task.k * 1_500),
                        StripMode::EqualRev => (2, 14_000 + task.k * 2_000),
                        StripMode::VarFwd => (3, 18_000 + task.k * 2_000),
                        StripMode::VarRev => (3, 22_000 + task.k * 2_500),
                    };
                    run_sa(
                        &ctx,
                        task.k,
                        task.mode,
                        task.alpha,
                        task.variant,
                        restarts,
                        steps,
                        seed,
                        &mut local_states,
                    )
                };

                if top_cands.len() < 16 {
                    top_cands.push(cand);
                    top_cands.sort_by(|a, b| b.energy.partial_cmp(&a.energy).unwrap());
                } else if cand.energy > top_cands.last().unwrap().energy {
                    *top_cands.last_mut().unwrap() = cand;
                    top_cands.sort_by(|a, b| b.energy.partial_cmp(&a.energy).unwrap());
                }
            }

            total_states.fetch_add(local_states, Ordering::Relaxed);
            top_cands
        }));
    }

    let mut all_top: Vec<Candidate> = Vec::new();
    for h in handles {
        all_top.extend(h.join().unwrap());
    }
    all_top.sort_by(|a, b| b.energy.partial_cmp(&a.energy).unwrap());

    let states = total_states.load(Ordering::Relaxed);
    let scan_sec = scan_t0.elapsed().as_secs_f64();
    let total_sec = t0.elapsed().as_secs_f64();

    let best_crib = all_top.iter().map(|c| c.crib_hits).max().unwrap_or(0);
    let best_tri = all_top
        .iter()
        .map(|c| c.tri_ll)
        .fold(f32::NEG_INFINITY, f32::max);
    let best_ioc = all_top
        .iter()
        .map(|c| c.ioc)
        .fold(0.0f64, f64::max);

    println!("\n=== H55 Summary ===");
    println!(
        "Total states evaluated: {} ({:.2}M states/sec)",
        states,
        (states as f64) / 1e6 / scan_sec.max(1e-6)
    );
    println!("Scan runtime: {:.2}s | Total runtime: {:.2}s", scan_sec, total_sec);
    println!(
        "Best overall: crib_best={}/24 | best_tri_ll={:.2} (English benchmark: -759.9) | best_ioc={:.4}",
        best_crib, best_tri, best_ioc
    );

    println!("\n=== Top 12 Candidates by Composite Energy ===");
    for (rank, c) in all_top.iter().take(12).enumerate() {
        let tbl = &tables
            .iter()
            .find(|(a, v, _)| *a == c.alpha && *v == c.variant)
            .unwrap()
            .2;
        println!(
            "#{:02}: E={:7.2} | cribs={:2}/24 | tri={:7.2} | IoC={:.4} | k={:2} p={:2} {} {} {} {} | key={}",
            rank + 1,
            c.energy,
            c.crib_hits,
            c.tri_ll,
            c.ioc,
            c.k,
            c.p,
            c.alpha.name(),
            c.variant.name(),
            c.layer.name(),
            c.mode.name(),
            key_to_string(&c.key[..c.p], tbl)
        );
        println!("     cuts={:?} order={:?}", &c.state.cuts[..=c.k], &c.state.order[..c.k]);
        println!("     PT={}", to_string_97(&c.pt));
    }
}
