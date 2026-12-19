use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_FACETS: usize = 24;
const NUM_RINGS: usize = 4;
const NUM_THREADS: usize = 16;

const W_CRIB: f32 = 22.0;
const W_IOC: f32 = 800.0;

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

fn str_to_arr(s: &str) -> [u8; N] {
    let mut out = [0u8; N];
    let b = s.as_bytes();
    assert_eq!(b.len(), N);
    for i in 0..N {
        out[i] = b[i] - b'A';
    }
    out
}

fn arr_to_str(a: &[u8; N]) -> String {
    let mut s = String::with_capacity(N);
    for &c in a {
        s.push((c + b'A') as char);
    }
    s
}

#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let s = seed
            .wrapping_mul(0x9E3779B97F4A7C15)
            .wrapping_add(0xBF58476D1CE4E5B9);
        Rng {
            state: if s == 0 { 0xCAFEBABE12345678 } else { s },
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

struct PolyTables {
    enc: [[u8; 26]; 26],
    dec: [[u8; 26]; 26],
    req_key: [[u8; 26]; 26],
    p2a: [u8; 26],
    uni_dec: [[f32; 26]; 26],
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    End1,   // 4x24 + 1 (pivot at 96)
    Start1, // 1 + 4x24 (pivot at 0)
}

impl Layout {
    fn name(self) -> &'static str {
        match self {
            Layout::End1 => "4x24+1",
            Layout::Start1 => "1+4x24",
        }
    }
    #[inline(always)]
    fn offset(self) -> usize {
        match self {
            Layout::End1 => 0,
            Layout::Start1 => 1,
        }
    }
    #[inline(always)]
    fn pivot(self) -> usize {
        match self {
            Layout::End1 => 96,
            Layout::Start1 => 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Readout {
    ColRead,
    RingRead,
}

impl Readout {
    fn name(self) -> &'static str {
        match self {
            Readout::ColRead => "ColRead",
            Readout::RingRead => "RingRead",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyModel {
    // Part A: Periodic p=1..12
    SubThenTrans(usize),
    TransThenSub(usize),
    // Part B: 24-Facet key models (sym in {6, 8, 12, 24})
    FacetRotCoupled(usize), // slot = ((src_col - rot[row]) mod 24) % sym
    FacetKeyShift(usize),   // slot = ((src_col - rot[row]) mod 24) % sym, shift = rot[row] % 26
    FacetPostTrans(usize),  // slot = output_facet_k % sym (Trans->Sub facet key)
}

impl KeyModel {
    fn num_slots(self) -> usize {
        match self {
            KeyModel::SubThenTrans(p)
            | KeyModel::TransThenSub(p)
            | KeyModel::FacetRotCoupled(p)
            | KeyModel::FacetKeyShift(p)
            | KeyModel::FacetPostTrans(p) => p,
        }
    }

    fn label(self) -> String {
        match self {
            KeyModel::SubThenTrans(p) => format!("Sub->Trans(p={})", p),
            KeyModel::TransThenSub(p) => format!("Trans->Sub(p={})", p),
            KeyModel::FacetRotCoupled(s) => format!("RotCoupled(sym={})", s),
            KeyModel::FacetKeyShift(s) => format!("KeyShift(sym={})", s),
            KeyModel::FacetPostTrans(s) => format!("PostFacet(sym={})", s),
        }
    }

    fn has_shift(self) -> bool {
        matches!(self, KeyModel::FacetKeyShift(_))
    }
}

#[derive(Clone, Copy)]
struct WeltState {
    perm: [usize; NUM_FACETS],
    rot: [usize; NUM_RINGS],
    // For fixed cyclic cylinder (Part B1)
    start: usize,
    rev: bool,
}

impl WeltState {
    fn identity() -> Self {
        let mut perm = [0usize; NUM_FACETS];
        for i in 0..NUM_FACETS {
            perm[i] = i;
        }
        WeltState {
            perm,
            rot: [0; NUM_RINGS],
            start: 0,
            rev: false,
        }
    }

    fn random(fixed_cyclic: bool, rng: &mut Rng) -> Self {
        let mut st = Self::identity();
        if fixed_cyclic {
            st.start = rng.next_usize(NUM_FACETS);
            st.rev = (rng.next_u64() & 1) != 0;
            st.sync_cyclic_perm();
        } else {
            for i in (1..NUM_FACETS).rev() {
                let j = rng.next_usize(i + 1);
                st.perm.swap(i, j);
            }
        }
        for r in 0..NUM_RINGS {
            st.rot[r] = rng.next_usize(NUM_FACETS);
        }
        st
    }

    #[inline(always)]
    fn sync_cyclic_perm(&mut self) {
        if !self.rev {
            for k in 0..NUM_FACETS {
                self.perm[k] = (self.start + k) % NUM_FACETS;
            }
        } else {
            for k in 0..NUM_FACETS {
                self.perm[k] = (self.start + NUM_FACETS - k) % NUM_FACETS;
            }
        }
    }

    #[inline(always)]
    fn mutate(&mut self, fixed_cyclic: bool, rng: &mut Rng) {
        if fixed_cyclic {
            let r = rng.next_usize(100);
            if r < 65 {
                let row = rng.next_usize(NUM_RINGS);
                let delta = 1 + rng.next_usize(NUM_FACETS - 1);
                self.rot[row] = (self.rot[row] + delta) % NUM_FACETS;
            } else if r < 80 {
                let delta = 1 + rng.next_usize(NUM_FACETS - 1);
                for row in 0..NUM_RINGS {
                    self.rot[row] = (self.rot[row] + delta) % NUM_FACETS;
                }
            } else if r < 93 {
                self.start = rng.next_usize(NUM_FACETS);
                self.sync_cyclic_perm();
            } else {
                self.rev = !self.rev;
                self.sync_cyclic_perm();
            }
        } else {
            let r = rng.next_usize(100);
            if r < 52 {
                // Swap two facets in perm
                let a = rng.next_usize(NUM_FACETS);
                let mut b = rng.next_usize(NUM_FACETS - 1);
                if b >= a {
                    b += 1;
                }
                self.perm.swap(a, b);
            } else if r < 72 {
                // Rotate one ring
                let row = rng.next_usize(NUM_RINGS);
                let delta = 1 + rng.next_usize(NUM_FACETS - 1);
                self.rot[row] = (self.rot[row] + delta) % NUM_FACETS;
            } else if r < 85 {
                // Reverse segment of perm (2-opt)
                let mut a = rng.next_usize(NUM_FACETS);
                let mut b = rng.next_usize(NUM_FACETS);
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                if a == b {
                    b = (a + 1) % NUM_FACETS;
                    self.perm.swap(a, b);
                } else {
                    self.perm[a..=b].reverse();
                }
            } else if r < 94 {
                // 3-cycle in perm
                let a = rng.next_usize(NUM_FACETS);
                let b = rng.next_usize(NUM_FACETS);
                let c = rng.next_usize(NUM_FACETS);
                let tmp = self.perm[a];
                self.perm[a] = self.perm[b];
                self.perm[b] = self.perm[c];
                self.perm[c] = tmp;
            } else {
                // Shift all 4 rings or cyclic rotate perm
                if (rng.next_u64() & 1) == 0 {
                    let delta = 1 + rng.next_usize(NUM_FACETS - 1);
                    for row in 0..NUM_RINGS {
                        self.rot[row] = (self.rot[row] + delta) % NUM_FACETS;
                    }
                } else {
                    let s = 1 + rng.next_usize(NUM_FACETS - 1);
                    self.perm.rotate_left(s);
                }
            }
        }
    }
}

#[inline(always)]
fn build_mapping(
    state: &WeltState,
    layout: Layout,
    readout: Readout,
    key_model: KeyModel,
    dst: &mut [usize; N],
    slot: &mut [usize; N],
    shift: &mut [usize; N],
) {
    let offset = layout.offset();
    let pivot = layout.pivot();
    dst[pivot] = pivot;

    for k in 0..NUM_FACETS {
        let f = state.perm[k];
        for row in 0..NUM_RINGS {
            let src_col = (f + state.rot[row]) % NUM_FACETS;
            let pt_pos = offset + row * NUM_FACETS + src_col;
            let ct_pos = match readout {
                Readout::ColRead => offset + k * NUM_RINGS + row,
                Readout::RingRead => offset + row * NUM_FACETS + k,
            };
            dst[pt_pos] = ct_pos;
            match key_model {
                KeyModel::SubThenTrans(p) => {
                    slot[pt_pos] = pt_pos % p;
                    shift[pt_pos] = 0;
                }
                KeyModel::TransThenSub(p) => {
                    slot[pt_pos] = ct_pos % p;
                    shift[pt_pos] = 0;
                }
                KeyModel::FacetRotCoupled(sym) => {
                    slot[pt_pos] = f % sym;
                    shift[pt_pos] = 0;
                }
                KeyModel::FacetKeyShift(sym) => {
                    slot[pt_pos] = f % sym;
                    shift[pt_pos] = state.rot[row];
                }
                KeyModel::FacetPostTrans(sym) => {
                    slot[pt_pos] = k % sym;
                    shift[pt_pos] = 0;
                }
            }
        }
    }

    match key_model {
        KeyModel::SubThenTrans(p) => {
            slot[pivot] = pivot % p;
            shift[pivot] = 0;
        }
        KeyModel::TransThenSub(p) => {
            slot[pivot] = pivot % p;
            shift[pivot] = 0;
        }
        KeyModel::FacetRotCoupled(_)
        | KeyModel::FacetKeyShift(_)
        | KeyModel::FacetPostTrans(_) => {
            slot[pivot] = 0;
            shift[pivot] = 0;
        }
    }
}

fn encrypt_with_model(
    pt: &[u8; N],
    state: &WeltState,
    layout: Layout,
    readout: Readout,
    key_model: KeyModel,
    poly: &PolyTables,
    key: &[usize],
) -> [u8; N] {
    let mut dst = [0usize; N];
    let mut slot = [0usize; N];
    let mut shift = [0usize; N];
    build_mapping(state, layout, readout, key_model, &mut dst, &mut slot, &mut shift);

    let mut ct = [0u8; N];
    for j in 0..N {
        let k_eff = (key[slot[j]] + shift[j]) % 26;
        ct[dst[j]] = poly.enc[pt[j] as usize][k_eff];
    }
    ct
}

fn decrypt_with_model(
    ct: &[u8; N],
    state: &WeltState,
    layout: Layout,
    readout: Readout,
    key_model: KeyModel,
    poly: &PolyTables,
    key: &[usize],
) -> [u8; N] {
    let mut dst = [0usize; N];
    let mut slot = [0usize; N];
    let mut shift = [0usize; N];
    build_mapping(state, layout, readout, key_model, &mut dst, &mut slot, &mut shift);

    let mut pt = [0u8; N];
    for j in 0..N {
        let k_eff = (key[slot[j]] + shift[j]) % 26;
        pt[j] = poly.dec[ct[dst[j]] as usize][k_eff];
    }
    pt
}

struct EvalResult {
    score: f32,
    tri_ll: f32,
    ioc: f64,
    cribs: usize,
    key: [usize; 24],
    pt: [u8; N],
}

#[inline(always)]
fn eval_state(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    state: &WeltState,
    layout: Layout,
    readout: Readout,
    key_model: KeyModel,
    poly: &PolyTables,
    lm: &LangModel,
) -> (f32, f32, f64, usize) {
    let num_slots = key_model.num_slots();
    let has_shift = key_model.has_shift();

    let mut dst = [0usize; N];
    let mut slot = [0usize; N];
    let mut shift = [0usize; N];
    build_mapping(state, layout, readout, key_model, &mut dst, &mut slot, &mut shift);

    let mut crib_votes = [[0u8; 26]; 24];
    let mut slot_has_crib = [false; 24];
    for &(pos, pt_ch) in cribs {
        let s = slot[pos];
        let c_ch = ct[dst[pos]] as usize;
        let k_eff = poly.req_key[c_ch][pt_ch as usize] as usize;
        let k_base = if has_shift {
            (k_eff + 26 - shift[pos]) % 26
        } else {
            k_eff
        };
        crib_votes[s][k_base] += 1;
        slot_has_crib[s] = true;
    }

    let mut key = [0usize; 24];
    let mut needs_uni = [false; 24];
    let mut max_vote = [0u8; 24];
    let mut total_cribs = 0usize;
    let mut any_needs_uni = false;

    for s in 0..num_slots {
        if !slot_has_crib[s] {
            needs_uni[s] = true;
            any_needs_uni = true;
            continue;
        }
        let mut best_v = 0u8;
        let mut best_k = 0usize;
        let mut ties = 0u8;
        let votes = &crib_votes[s];
        for k in 0..26 {
            let v = votes[k];
            if v > best_v {
                best_v = v;
                best_k = k;
                ties = 1;
            } else if v == best_v && v > 0 {
                ties += 1;
            }
        }
        total_cribs += best_v as usize;
        max_vote[s] = best_v;
        if ties == 1 {
            key[s] = best_k;
        } else {
            needs_uni[s] = true;
            any_needs_uni = true;
        }
    }

    if any_needs_uni {
        let mut uni_sum = [[0.0f32; 26]; 24];
        for j in 0..N {
            let s = slot[j];
            if needs_uni[s] {
                let c_ch = ct[dst[j]] as usize;
                let row = &poly.uni_dec[c_ch];
                let sh = shift[j];
                if sh == 0 {
                    for k in 0..26 {
                        uni_sum[s][k] += row[k];
                    }
                } else {
                    for k in 0..26 {
                        let ke = k + sh;
                        let ke = if ke >= 26 { ke - 26 } else { ke };
                        uni_sum[s][k] += row[ke];
                    }
                }
            }
        }
        for s in 0..num_slots {
            if needs_uni[s] {
                let mv = max_vote[s];
                let mut best_u = f32::NEG_INFINITY;
                let mut best_k = 0usize;
                for k in 0..26 {
                    if mv == 0 || crib_votes[s][k] == mv {
                        if uni_sum[s][k] > best_u {
                            best_u = uni_sum[s][k];
                            best_k = k;
                        }
                    }
                }
                key[s] = best_k;
            }
        }
    }

    let mut pt = [0u8; N];
    if !has_shift {
        for j in 0..N {
            pt[j] = poly.dec[ct[dst[j]] as usize][key[slot[j]]];
        }
    } else {
        for j in 0..N {
            let mut ke = key[slot[j]] + shift[j];
            if ke >= 26 {
                ke -= 26;
            }
            pt[j] = poly.dec[ct[dst[j]] as usize][ke];
        }
    }

    let tri_ll = lm.score_97(&pt);
    let ioc = compute_ioc(&pt);
    let score = (total_cribs as f32) * W_CRIB + tri_ll + (ioc as f32) * W_IOC;
    (score, tri_ll, ioc, total_cribs)
}

fn eval_and_polish(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    state: &WeltState,
    layout: Layout,
    readout: Readout,
    key_model: KeyModel,
    poly: &PolyTables,
    lm: &LangModel,
) -> EvalResult {
    let num_slots = key_model.num_slots();
    let has_shift = key_model.has_shift();
    let mut dst = [0usize; N];
    let mut slot = [0usize; N];
    let mut shift = [0usize; N];
    build_mapping(state, layout, readout, key_model, &mut dst, &mut slot, &mut shift);

    let mut crib_votes = [[0u8; 26]; 24];
    for &(pos, pt_ch) in cribs {
        let s = slot[pos];
        let c_ch = ct[dst[pos]] as usize;
        let k_eff = poly.req_key[c_ch][pt_ch as usize] as usize;
        let k_base = if has_shift {
            (k_eff + 26 - shift[pos]) % 26
        } else {
            k_eff
        };
        crib_votes[s][k_base] += 1;
    }

    let mut key = [0usize; 24];
    let mut max_vote = [0u8; 24];
    let mut total_cribs = 0usize;
    for s in 0..num_slots {
        let mut best_v = 0u8;
        for k in 0..26 {
            if crib_votes[s][k] > best_v {
                best_v = crib_votes[s][k];
            }
        }
        max_vote[s] = best_v;
        total_cribs += best_v as usize;

        let mut best_u = f32::NEG_INFINITY;
        let mut best_k = 0usize;
        for k in 0..26 {
            if best_v == 0 || crib_votes[s][k] == best_v {
                let mut u = 0.0f32;
                for j in 0..N {
                    if slot[j] == s {
                        let ke = (k + shift[j]) % 26;
                        u += poly.uni_dec[ct[dst[j]] as usize][ke];
                    }
                }
                if u > best_u {
                    best_u = u;
                    best_k = k;
                }
            }
        }
        key[s] = best_k;
    }

    // 2-pass trigram coordinate ascent polish (preserving max crib matches)
    let mut pt = [0u8; N];
    for j in 0..N {
        pt[j] = poly.dec[ct[dst[j]] as usize][(key[slot[j]] + shift[j]) % 26];
    }
    let mut best_tri = lm.score_97(&pt);
    for _pass in 0..2 {
        let mut improved = false;
        for s in 0..num_slots {
            let mv = max_vote[s];
            // Check if there are multiple eligible keys
            let mut eligible = 0usize;
            for k in 0..26 {
                if mv == 0 || crib_votes[s][k] == mv {
                    eligible += 1;
                }
            }
            if eligible <= 1 {
                continue;
            }
            let orig_k = key[s];
            let mut best_k = orig_k;
            for k in 0..26 {
                if mv == 0 || crib_votes[s][k] == mv {
                    key[s] = k;
                    for j in 0..N {
                        if slot[j] == s {
                            pt[j] = poly.dec[ct[dst[j]] as usize][(k + shift[j]) % 26];
                        }
                    }
                    let t = lm.score_97(&pt);
                    if t > best_tri + 1e-4 {
                        best_tri = t;
                        best_k = k;
                        improved = true;
                    }
                }
            }
            key[s] = best_k;
            for j in 0..N {
                if slot[j] == s {
                    pt[j] = poly.dec[ct[dst[j]] as usize][(best_k + shift[j]) % 26];
                }
            }
        }
        if !improved {
            break;
        }
    }

    let tri_ll = lm.score_97(&pt);
    let ioc = compute_ioc(&pt);
    let score = (total_cribs as f32) * W_CRIB + tri_ll + (ioc as f32) * W_IOC;
    EvalResult {
        score,
        tri_ll,
        ioc,
        cribs: total_cribs,
        key,
        pt,
    }
}

#[derive(Clone)]
struct Config {
    part: &'static str,
    fixed_cyclic: bool,
    alpha: AlphaKind,
    variant: PolyVariant,
    layout: Layout,
    readout: Readout,
    key_model: KeyModel,
}

impl Config {
    fn desc(&self) -> String {
        format!(
            "[{}] {} {} {} {} {} {}",
            self.part,
            if self.fixed_cyclic { "Cyclic24" } else { "PermS24" },
            self.layout.name(),
            self.readout.name(),
            self.alpha.name(),
            self.variant.name(),
            self.key_model.label()
        )
    }
}

#[derive(Clone)]
struct BestRecord {
    config: Config,
    score: f32,
    tri_ll: f32,
    ioc: f64,
    cribs: usize,
    key_str: String,
    rot: [usize; NUM_RINGS],
    perm: [usize; NUM_FACETS],
    pt_str: String,
}

fn run_sa_for_config(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    cfg: &Config,
    poly: &PolyTables,
    lm: &LangModel,
    restarts: usize,
    steps_per_restart: usize,
    seed: u64,
    eval_counter: &AtomicU64,
    early_stop: Option<&AtomicBool>,
) -> BestRecord {
    let mut rng = Rng::new(seed);
    let mut best_score = f32::NEG_INFINITY;
    let mut best_state = WeltState::identity();
    let mut local_evals = 0u64;

    let t_start: f32 = 28.0;
    let t_end: f32 = 0.35;
    let ratio = (t_end / t_start).ln();

    for _r in 0..restarts {
        if let Some(flag) = early_stop {
            if flag.load(Ordering::Relaxed) {
                break;
            }
        }
        let mut cur = WeltState::random(cfg.fixed_cyclic, &mut rng);
        let (mut cur_score, mut cur_tri, _, mut cur_cribs) = eval_state(
            ct,
            cribs,
            &cur,
            cfg.layout,
            cfg.readout,
            cfg.key_model,
            poly,
            lm,
        );
        local_evals += 1;

        if cur_score > best_score {
            best_score = cur_score;
            best_state = cur;
        }

        let inv_steps = 1.0f32 / (steps_per_restart as f32);
        let mut temp = t_start;
        for step in 0..steps_per_restart {
            if (step & 255) == 0 {
                temp = t_start * (ratio * (step as f32) * inv_steps).exp();
                if let Some(flag) = early_stop {
                    if flag.load(Ordering::Relaxed) {
                        break;
                    }
                }
            }
            let mut cand = cur;
            cand.mutate(cfg.fixed_cyclic, &mut rng);
            let (cand_score, cand_tri, _, cand_cribs) = eval_state(
                ct,
                cribs,
                &cand,
                cfg.layout,
                cfg.readout,
                cfg.key_model,
                poly,
                lm,
            );
            local_evals += 1;

            let delta = cand_score - cur_score;
            if delta >= 0.0 || rng.next_f32() < (delta / temp).exp() {
                cur = cand;
                cur_score = cand_score;
                cur_tri = cand_tri;
                cur_cribs = cand_cribs;
                if cur_score > best_score {
                    best_score = cur_score;
                    best_state = cur;
                    if let Some(flag) = early_stop {
                        if cur_cribs == 24 && cur_tri > -780.0 {
                            flag.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            }
        }
        let _ = (cur_tri, cur_cribs);
    }

    eval_counter.fetch_add(local_evals, Ordering::Relaxed);

    let res = eval_and_polish(
        ct,
        cribs,
        &best_state,
        cfg.layout,
        cfg.readout,
        cfg.key_model,
        poly,
        lm,
    );
    let num_slots = cfg.key_model.num_slots();
    let mut key_str = String::with_capacity(num_slots);
    for s in 0..num_slots {
        key_str.push((poly.p2a[res.key[s]] + b'A') as char);
    }

    BestRecord {
        config: cfg.clone(),
        score: res.score,
        tri_ll: res.tri_ll,
        ioc: res.ioc,
        cribs: res.cribs,
        key_str,
        rot: best_state.rot,
        perm: best_state.perm,
        pt_str: arr_to_str(&res.pt),
    }
}

fn run_batch(
    ct: [u8; N],
    cribs: [(usize, u8); 24],
    configs: Vec<Config>,
    restarts: usize,
    steps_per_restart: usize,
    base_seed: u64,
    lm: Arc<LangModel>,
    eval_counter: Arc<AtomicU64>,
) -> Vec<BestRecord> {
    let total = configs.len();
    let configs = Arc::new(configs);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let results = Arc::new(Mutex::new(Vec::with_capacity(total)));

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let configs = Arc::clone(&configs);
        let next_idx = Arc::clone(&next_idx);
        let results = Arc::clone(&results);
        let lm = Arc::clone(&lm);
        let eval_counter = Arc::clone(&eval_counter);

        handles.push(thread::spawn(move || {
            // Precompute all 6 PolyTables per thread
            let polys = [
                PolyTables::new(AlphaKind::Std, PolyVariant::Vig, &lm),
                PolyTables::new(AlphaKind::Std, PolyVariant::Beau, &lm),
                PolyTables::new(AlphaKind::Std, PolyVariant::Var, &lm),
                PolyTables::new(AlphaKind::Kryptos, PolyVariant::Vig, &lm),
                PolyTables::new(AlphaKind::Kryptos, PolyVariant::Beau, &lm),
                PolyTables::new(AlphaKind::Kryptos, PolyVariant::Var, &lm),
            ];
            let mut local_res = Vec::new();
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                let cfg = &configs[idx];
                let pidx = match (cfg.alpha, cfg.variant) {
                    (AlphaKind::Std, PolyVariant::Vig) => 0,
                    (AlphaKind::Std, PolyVariant::Beau) => 1,
                    (AlphaKind::Std, PolyVariant::Var) => 2,
                    (AlphaKind::Kryptos, PolyVariant::Vig) => 3,
                    (AlphaKind::Kryptos, PolyVariant::Beau) => 4,
                    (AlphaKind::Kryptos, PolyVariant::Var) => 5,
                };
                let seed = base_seed
                    .wrapping_add((idx as u64).wrapping_mul(0x517CC1B727220A95))
                    .wrapping_add((tid as u64).wrapping_mul(0x9E3779B97F4A7C15));
                let rec = run_sa_for_config(
                    &ct,
                    &cribs,
                    cfg,
                    &polys[pidx],
                    &lm,
                    restarts,
                    steps_per_restart,
                    seed,
                    &eval_counter,
                    None,
                );
                local_res.push(rec);
            }
            let mut guard = results.lock().unwrap();
            guard.extend(local_res);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    Arc::try_unwrap(results).ok().unwrap().into_inner().unwrap()
}

fn run_self_test(lm: Arc<LangModel>, eval_counter: Arc<AtomicU64>) -> bool {
    let k3_pt = str_to_arr(K3_BENCH_97);
    let k3_tri = lm.score_97(&k3_pt);
    let k3_ioc = compute_ioc(&k3_pt);

    // 1. Roundtrip verification across layouts, readouts, key models, alphas, variants
    let mut rng = Rng::new(2026057);
    let test_state = WeltState::random(false, &mut rng);
    let key24: [usize; 24] = [
        3, 14, 15, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 11,
    ];
    for &layout in &[Layout::End1, Layout::Start1] {
        for &readout in &[Readout::ColRead, Readout::RingRead] {
            for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
                for &variant in &[PolyVariant::Vig, PolyVariant::Beau, PolyVariant::Var] {
                    let poly = PolyTables::new(alpha, variant, &lm);
                    for &km in &[
                        KeyModel::SubThenTrans(7),
                        KeyModel::TransThenSub(7),
                        KeyModel::FacetRotCoupled(12),
                        KeyModel::FacetKeyShift(8),
                        KeyModel::FacetPostTrans(6),
                    ] {
                        let ct = encrypt_with_model(
                            &k3_pt,
                            &test_state,
                            layout,
                            readout,
                            km,
                            &poly,
                            &key24[..km.num_slots()],
                        );
                        let dec = decrypt_with_model(
                            &ct,
                            &test_state,
                            layout,
                            readout,
                            km,
                            &poly,
                            &key24[..km.num_slots()],
                        );
                        if dec != k3_pt {
                            println!("SELF-TEST ROUNDTRIP FAILED!");
                            return false;
                        }
                    }
                }
            }
        }
    }
    println!("Self-Test [1/2] Roundtrip verification: PASS (all 120 combinations exact)");

    // 2. SA recovery self-test: 97 = 4x24 + 1, ColRead, KRYPTOS Vig p=7, Sub->Trans
    let poly_kv = PolyTables::new(AlphaKind::Kryptos, PolyVariant::Vig, &lm);
    let mut gt_state = WeltState::identity();
    gt_state.perm = [
        17, 3, 22, 8, 14, 0, 19, 11, 5, 23, 1, 16, 9, 20, 6, 13, 2, 18, 10, 4, 21, 7, 15, 12,
    ];
    gt_state.rot = [5, 13, 19, 7];
    let gt_key = [12, 4, 19, 2, 15, 8, 21]; // 7-char key
    let synth_ct = encrypt_with_model(
        &k3_pt,
        &gt_state,
        Layout::End1,
        Readout::ColRead,
        KeyModel::SubThenTrans(7),
        &poly_kv,
        &gt_key,
    );
    let mut synth_cribs = [(0usize, 0u8); 24];
    for (i, &(pos, _)) in K4_CRIBS.iter().enumerate() {
        synth_cribs[i] = (pos, k3_pt[pos]);
    }

    let cfg = Config {
        part: "SELF",
        fixed_cyclic: false,
        alpha: AlphaKind::Kryptos,
        variant: PolyVariant::Vig,
        layout: Layout::End1,
        readout: Readout::ColRead,
        key_model: KeyModel::SubThenTrans(7),
    };

    let t0 = Instant::now();
    let early_stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let lm = Arc::clone(&lm);
        let eval_counter = Arc::clone(&eval_counter);
        let early_stop = Arc::clone(&early_stop);
        let cfg = cfg.clone();
        handles.push(thread::spawn(move || {
            let poly = PolyTables::new(AlphaKind::Kryptos, PolyVariant::Vig, &lm);
            run_sa_for_config(
                &synth_ct,
                &synth_cribs,
                &cfg,
                &poly,
                &lm,
                3,
                160_000,
                999_001 + (tid as u64) * 7919,
                &eval_counter,
                Some(&early_stop),
            )
        }));
    }
    let mut best: Option<BestRecord> = None;
    for h in handles {
        let rec = h.join().unwrap();
        if best.as_ref().map_or(true, |b| rec.score > b.score) {
            best = Some(rec);
        }
    }
    let best = best.unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let ok = best.cribs == 24 && best.tri_ll > -780.0;
    println!(
        "Self-Test [2/2] SA Recovery (4x24+1 ColRead KRYPTOS Vig p=7): {} in {:.2}s | cribs={}/24 tri={:.2} (target {:.2}) ioc={:.4} (target {:.4}) key={}",
        if ok { "PASS" } else { "FAIL" },
        dt,
        best.cribs,
        best.tri_ll,
        k3_tri,
        best.ioc,
        k3_ioc,
        best.key_str
    );
    println!("  Recovered PT: {}", best.pt_str);
    ok
}

fn print_top(title: &str, recs: &[BestRecord], n: usize) {
    println!("\n=== {} ===", title);
    for (i, r) in recs.iter().take(n).enumerate() {
        println!(
            "  #{}: score={:.2} cribs={:2}/24 tri={:.2} ioc={:.4} key={} rot={:?} | {}",
            i + 1,
            r.score,
            r.cribs,
            r.tri_ll,
            r.ioc,
            r.key_str,
            r.rot,
            r.config.desc()
        );
        println!("      PT: {}", r.pt_str);
    }
}

fn main() {
    let total_t0 = Instant::now();
    let lm = Arc::new(LangModel::new());
    let eval_counter = Arc::new(AtomicU64::new(0));

    let k4_ct = str_to_arr(K4_CT_STR);
    let k3_pt = str_to_arr(K3_BENCH_97);
    let k2_pt = str_to_arr(K2_BENCH_97);

    println!("=========================================================================");
    println!("Experiment H57: Weltzeituhr 24-Facet Rotating Ring & S_24 Perm SA (16T)");
    println!("=========================================================================");
    println!(
        "Benchmarks (97 chars): K3 tri={:.2} ioc={:.4} | K2 tri={:.2} ioc={:.4} | K4_CT tri={:.2} ioc={:.4}",
        lm.score_97(&k3_pt),
        compute_ioc(&k3_pt),
        lm.score_97(&k2_pt),
        compute_ioc(&k2_pt),
        lm.score_97(&k4_ct),
        compute_ioc(&k4_ct)
    );

    // 0. Verification Self-Test
    let self_ok = run_self_test(Arc::clone(&lm), Arc::clone(&eval_counter));
    if !self_ok {
        println!("WARNING: Self-test did not fully pass!");
    }

    // 1. Part A: Arbitrary 24-Facet Perm (S_24) + 4-Ring Rotations x Periodic Poly (p=1..12)
    let t_a = Instant::now();
    let mut configs_a = Vec::new();
    for p in 1..=12usize {
        for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
            for &variant in &[PolyVariant::Vig, PolyVariant::Beau, PolyVariant::Var] {
                for &layout in &[Layout::End1, Layout::Start1] {
                    for &readout in &[Readout::ColRead, Readout::RingRead] {
                        for &km in &[KeyModel::SubThenTrans(p), KeyModel::TransThenSub(p)] {
                            configs_a.push(Config {
                                part: "A",
                                fixed_cyclic: false,
                                alpha,
                                variant,
                                layout,
                                readout,
                                key_model: km,
                            });
                        }
                    }
                }
            }
        }
    }
    let evals_before_a = eval_counter.load(Ordering::Relaxed);
    let mut res_a = run_batch(
        k4_ct,
        K4_CRIBS,
        configs_a,
        2,
        120_000,
        0xA570_0001,
        Arc::clone(&lm),
        Arc::clone(&eval_counter),
    );
    res_a.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap());

    // Deep polish top-16 configs from Part A
    let top_a_cfgs: Vec<Config> = res_a.iter().take(16).map(|r| r.config.clone()).collect();
    let res_a_deep = run_batch(
        k4_ct,
        K4_CRIBS,
        top_a_cfgs,
        4,
        250_000,
        0xA570_BEEF,
        Arc::clone(&lm),
        Arc::clone(&eval_counter),
    );
    res_a.extend(res_a_deep);
    res_a.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
    let evals_a = eval_counter.load(Ordering::Relaxed) - evals_before_a;
    let dt_a = t_a.elapsed().as_secs_f64();
    println!(
        "\n[Part A] S_24 + 4-Ring Rot x Periodic Poly (p=1..12, 576 configs + top-16 deep): {} states in {:.2}s ({:.2}M/s)",
        evals_a,
        dt_a,
        (evals_a as f64) / dt_a / 1e6
    );
    print_top("Part A Top-5 by Composite Score", &res_a, 5);

    let mut res_a_by_tri = res_a.clone();
    res_a_by_tri.sort_by(|x, y| y.tri_ll.partial_cmp(&x.tri_ll).unwrap());
    print_top("Part A Top-3 by Trigram LL", &res_a_by_tri, 3);

    // 2. Part B1: Physical Fixed Cyclic 24-Facet Cylinder + 4-Ring Rot + Key-Per-Facet (sym 6,8,12,24)
    let t_b1 = Instant::now();
    let mut configs_b1 = Vec::new();
    for &sym in &[6usize, 8, 12, 24] {
        for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
            for &variant in &[PolyVariant::Vig, PolyVariant::Beau, PolyVariant::Var] {
                for &layout in &[Layout::End1, Layout::Start1] {
                    for &readout in &[Readout::ColRead, Readout::RingRead] {
                        for &km in &[
                            KeyModel::FacetRotCoupled(sym),
                            KeyModel::FacetKeyShift(sym),
                            KeyModel::FacetPostTrans(sym),
                        ] {
                            configs_b1.push(Config {
                                part: "B1",
                                fixed_cyclic: true,
                                alpha,
                                variant,
                                layout,
                                readout,
                                key_model: km,
                            });
                        }
                    }
                }
            }
        }
    }
    let evals_before_b1 = eval_counter.load(Ordering::Relaxed);
    let mut res_b1 = run_batch(
        k4_ct,
        K4_CRIBS,
        configs_b1,
        2,
        35_000,
        0xB157_0001,
        Arc::clone(&lm),
        Arc::clone(&eval_counter),
    );
    res_b1.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
    let evals_b1 = eval_counter.load(Ordering::Relaxed) - evals_before_b1;
    let dt_b1 = t_b1.elapsed().as_secs_f64();
    println!(
        "\n[Part B1] Fixed Cyclic 24-Facet + 4-Ring Rot + Key-Per-Facet (sym=6,8,12,24, 288 configs): {} states in {:.2}s ({:.2}M/s)",
        evals_b1,
        dt_b1,
        (evals_b1 as f64) / dt_b1 / 1e6
    );
    let b1_sym_le12: Vec<BestRecord> = res_b1
        .iter()
        .filter(|r| r.config.key_model.num_slots() <= 12)
        .cloned()
        .collect();
    let b1_sym_24: Vec<BestRecord> = res_b1
        .iter()
        .filter(|r| r.config.key_model.num_slots() == 24)
        .cloned()
        .collect();
    print_top("Part B1 (sym <= 12) Top-3", &b1_sym_le12, 3);
    print_top("Part B1 (sym = 24) Top-3", &b1_sym_24, 3);

    // 3. Part B2: Arbitrary S_24 + 4-Ring Rot + Key-Per-Facet (sym=6,8,12,24)
    let t_b2 = Instant::now();
    let mut configs_b2 = Vec::new();
    for &sym in &[6usize, 8, 12, 24] {
        for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
            for &variant in &[PolyVariant::Vig, PolyVariant::Beau, PolyVariant::Var] {
                for &layout in &[Layout::End1, Layout::Start1] {
                    for &readout in &[Readout::ColRead, Readout::RingRead] {
                        for &km in &[
                            KeyModel::FacetRotCoupled(sym),
                            KeyModel::FacetKeyShift(sym),
                            KeyModel::FacetPostTrans(sym),
                        ] {
                            configs_b2.push(Config {
                                part: "B2",
                                fixed_cyclic: false,
                                alpha,
                                variant,
                                layout,
                                readout,
                                key_model: km,
                            });
                        }
                    }
                }
            }
        }
    }
    let evals_before_b2 = eval_counter.load(Ordering::Relaxed);
    let mut res_b2 = run_batch(
        k4_ct,
        K4_CRIBS,
        configs_b2,
        2,
        100_000,
        0xB257_0001,
        Arc::clone(&lm),
        Arc::clone(&eval_counter),
    );
    res_b2.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
    let evals_b2 = eval_counter.load(Ordering::Relaxed) - evals_before_b2;
    let dt_b2 = t_b2.elapsed().as_secs_f64();
    println!(
        "\n[Part B2] S_24 + 4-Ring Rot + Key-Per-Facet (sym=6,8,12,24, 288 configs): {} states in {:.2}s ({:.2}M/s)",
        evals_b2,
        dt_b2,
        (evals_b2 as f64) / dt_b2 / 1e6
    );
    let b2_sym_le12: Vec<BestRecord> = res_b2
        .iter()
        .filter(|r| r.config.key_model.num_slots() <= 12)
        .cloned()
        .collect();
    let b2_sym_24: Vec<BestRecord> = res_b2
        .iter()
        .filter(|r| r.config.key_model.num_slots() == 24)
        .cloned()
        .collect();
    print_top("Part B2 (sym <= 12) Top-3", &b2_sym_le12, 3);
    print_top("Part B2 (sym = 24, watch trigram/IoC for overfitting) Top-3", &b2_sym_24, 3);

    // Grand summary
    let total_evals = eval_counter.load(Ordering::Relaxed);
    let total_dt = total_t0.elapsed().as_secs_f64();

    let mut all_constrained: Vec<&BestRecord> = Vec::new();
    all_constrained.extend(res_a.iter());
    all_constrained.extend(b1_sym_le12.iter());
    all_constrained.extend(b2_sym_le12.iter());

    let best_crib_c = all_constrained.iter().map(|r| r.cribs).max().unwrap_or(0);
    let best_tri_c = all_constrained
        .iter()
        .map(|r| r.tri_ll)
        .fold(f32::NEG_INFINITY, f32::max);
    let best_ioc_c = all_constrained
        .iter()
        .map(|r| r.ioc)
        .fold(0.0f64, f64::max);

    let best_crib_all = res_a
        .iter()
        .chain(res_b1.iter())
        .chain(res_b2.iter())
        .map(|r| r.cribs)
        .max()
        .unwrap_or(0);
    let best_tri_all = res_a
        .iter()
        .chain(res_b1.iter())
        .chain(res_b2.iter())
        .map(|r| r.tri_ll)
        .fold(f32::NEG_INFINITY, f32::max);
    let best_ioc_all = res_a
        .iter()
        .chain(res_b1.iter())
        .chain(res_b2.iter())
        .map(|r| r.ioc)
        .fold(0.0f64, f64::max);

    println!("\n=========================================================================");
    println!(
        "H57 SUMMARY: total_states={} runtime={:.2}s ({:.2}M states/s)",
        total_evals,
        total_dt,
        (total_evals as f64) / total_dt / 1e6
    );
    println!(
        "  Constrained (p/sym <= 12): crib_best={}/24 | best_tri={:.2} (bench -759.9) | best_ioc={:.4}",
        best_crib_c, best_tri_c, best_ioc_c
    );
    println!(
        "  All incl. sym=24:          crib_best={}/24 | best_tri={:.2} (bench -759.9) | best_ioc={:.4}",
        best_crib_all, best_tri_all, best_ioc_all
    );
    println!("=========================================================================");
}
