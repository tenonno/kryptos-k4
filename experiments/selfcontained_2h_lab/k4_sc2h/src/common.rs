// Common constants, English & German bigram log-likelihood tables, RNG, and helpers.

pub const N: usize = 97;

pub const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
pub const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

pub const K3_BENCH_97: &str =
    "SLOWLYDESPARATLYSLOWLYTHEREMAINSOFPASSAGEDEBRISTHATENCUMBEREDTHELOWERPARTOFTHEDOORWAYWASREMOVEDWI";
pub const K2_BENCH_97: &str =
    "ITWASTOTALLYINVISIBLEHOWSTHATPOSSIBLETHEYUSEDTHEEARTHSMAGNETICFIELDXTHEINFORMATIONWASGATHEREDANDT";
pub const DE_BENCH_97: &str =
    "DIEWELTZEITUHRAMALEXANDERPLATZINBERLINZEIGTDIEUHRZEITENVONVIERUNDZWANZIGZEITZONENAUFDERGANZENWELT";

// 24 official K4 cribs: (0-indexed pos, plaintext char 0..25)
pub const CRIBS: [(usize, u8); 24] = [
    (21, b'E' - b'A'), (22, b'A' - b'A'), (23, b'S' - b'A'), (24, b'T' - b'A'),
    (25, b'N' - b'A'), (26, b'O' - b'A'), (27, b'R' - b'A'), (28, b'T' - b'A'),
    (29, b'H' - b'A'), (30, b'E' - b'A'), (31, b'A' - b'A'), (32, b'S' - b'A'),
    (33, b'T' - b'A'),
    (63, b'B' - b'A'), (64, b'E' - b'A'), (65, b'R' - b'A'), (66, b'L' - b'A'),
    (67, b'I' - b'A'), (68, b'N' - b'A'), (69, b'C' - b'A'), (70, b'L' - b'A'),
    (71, b'O' - b'A'), (72, b'C' - b'A'), (73, b'K' - b'A'),
];

// Literary soft-crib: "THE" immediately before BERLINCLOCK at 60..62
pub const SOFT_THE: [(usize, u8); 3] = [
    (60, b'T' - b'A'),
    (61, b'H' - b'A'),
    (62, b'E' - b'A'),
];

pub fn str_to_nums(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b - b'A').collect()
}

pub fn nums_to_str(v: &[u8]) -> String {
    v.iter().map(|&x| (x + b'A') as char).collect()
}

pub fn kryptos_alpha() -> [u8; 26] {
    let mut a = [0u8; 26];
    for (i, b) in KRYPTOS_ALPHA_STR.bytes().enumerate() {
        a[i] = b - b'A';
    }
    a
}

pub fn invert_alpha(a: &[u8; 26]) -> [u8; 26] {
    let mut inv = [0u8; 26];
    for i in 0..26 {
        inv[a[i] as usize] = i as u8;
    }
    inv
}

pub fn ioc(v: &[u8]) -> f64 {
    let n = v.len();
    if n < 2 {
        return 0.0;
    }
    let mut cnt = [0u32; 26];
    for &c in v {
        if (c as usize) < 26 {
            cnt[c as usize] += 1;
        }
    }
    let num: u64 = cnt.iter().map(|&c| (c as u64) * (c.saturating_sub(1) as u64)).sum();
    (num as f64) / ((n as f64) * ((n - 1) as f64))
}

#[derive(Clone)]
pub struct Rng64(u64);

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    pub fn gen_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    #[inline]
    pub fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Build calibrated 26x26 English bigram log-likelihood table (flattened 676).
pub fn build_en_bigram_table() -> [f64; 676] {
    // English monogram probabilities (%)
    let mono: [f64; 26] = [
        8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153,
        0.772, 4.025, 2.406, 6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056,
        2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
    ];
    let mut raw = [0.0f64; 676];
    // Initialize with smoothed product of monograms
    for a in 0..26 {
        for b in 0..26 {
            raw[a * 26 + b] = (mono[a] * mono[b]) * 0.004 + 0.005;
        }
    }
    // Top English bigrams (Norvig / Google Books % * 100)
    let top: &[(&str, f64)] = &[
        ("TH", 3.56), ("HE", 3.07), ("IN", 2.43), ("ER", 2.05), ("AN", 1.99),
        ("RE", 1.85), ("ON", 1.76), ("AT", 1.49), ("EN", 1.45), ("ND", 1.35),
        ("TI", 1.34), ("ES", 1.34), ("OR", 1.28), ("TE", 1.20), ("OF", 1.17),
        ("ED", 1.17), ("IS", 1.13), ("IT", 1.12), ("AL", 1.09), ("AR", 1.07),
        ("ST", 1.05), ("TO", 1.05), ("NT", 1.04), ("NG", 0.95), ("SE", 0.93),
        ("HA", 0.93), ("AS", 0.87), ("OU", 0.87), ("IO", 0.83), ("LE", 0.83),
        ("VE", 0.83), ("CO", 0.79), ("ME", 0.79), ("DE", 0.76), ("HI", 0.76),
        ("RI", 0.73), ("RO", 0.73), ("IC", 0.70), ("NE", 0.69), ("EA", 0.69),
        ("RA", 0.69), ("CE", 0.65), ("LI", 0.62), ("CH", 0.60), ("LL", 0.58),
        ("BE", 0.58), ("MA", 0.57), ("SI", 0.55), ("OM", 0.55), ("UR", 0.54),
        ("CA", 0.53), ("EL", 0.53), ("TA", 0.53), ("LA", 0.53), ("NS", 0.51),
        ("DI", 0.50), ("FO", 0.49), ("HO", 0.48), ("PE", 0.48), ("EC", 0.48),
        ("PR", 0.47), ("NO", 0.46), ("CT", 0.46), ("US", 0.45), ("AC", 0.45),
        ("OT", 0.44), ("IL", 0.43), ("TR", 0.43), ("LY", 0.43), ("NC", 0.42),
        ("ET", 0.41), ("UT", 0.41), ("SS", 0.41), ("SO", 0.40), ("RS", 0.40),
        ("UN", 0.39), ("LO", 0.39), ("WA", 0.38), ("GE", 0.38), ("IE", 0.38),
        ("WH", 0.38), ("EE", 0.38), ("WI", 0.37), ("EM", 0.37), ("AD", 0.37),
        ("OL", 0.36), ("RT", 0.36), ("PO", 0.36), ("WE", 0.36), ("NA", 0.35),
        ("UL", 0.35), ("NI", 0.34), ("TS", 0.34), ("MO", 0.34), ("OW", 0.33),
        ("PA", 0.33), ("IM", 0.32), ("MI", 0.32), ("AI", 0.32), ("SH", 0.32),
        ("IR", 0.31), ("SU", 0.31), ("ID", 0.31), ("OS", 0.30), ("IV", 0.29),
        ("IA", 0.29), ("AM", 0.28), ("FI", 0.28), ("CI", 0.28), ("VI", 0.27),
        ("PL", 0.26), ("IG", 0.25), ("TU", 0.25), ("EV", 0.25), ("LD", 0.25),
        ("RY", 0.25), ("MP", 0.24), ("FE", 0.24), ("BL", 0.23), ("AB", 0.23),
        ("GH", 0.23), ("TY", 0.23), ("OP", 0.22), ("WO", 0.22), ("SA", 0.22),
        ("AY", 0.22), ("EX", 0.21), ("KE", 0.21), ("FR", 0.21), ("OO", 0.21),
        ("AV", 0.20), ("AG", 0.20), ("IF", 0.20), ("AP", 0.20), ("GR", 0.20),
        ("OD", 0.20), ("BO", 0.20), ("SP", 0.19), ("RD", 0.19), ("DO", 0.19),
        ("UC", 0.19), ("BU", 0.19), ("EI", 0.18), ("OV", 0.18), ("BY", 0.18),
        ("RM", 0.18), ("EP", 0.17), ("TT", 0.17), ("OC", 0.17), ("FA", 0.17),
        ("EF", 0.17), ("CU", 0.16), ("RN", 0.16), ("SC", 0.16), ("GI", 0.15),
        ("DA", 0.15), ("YO", 0.15), ("CR", 0.15), ("CL", 0.15), ("DU", 0.15),
        ("GA", 0.15), ("QU", 0.15), ("CK", 0.15), ("BR", 0.14), ("GO", 0.14),
    ];
    for &(bg, val) in top {
        let b = bg.as_bytes();
        let idx = ((b[0] - b'A') as usize) * 26 + ((b[1] - b'A') as usize);
        raw[idx] = val;
    }
    let total: f64 = raw.iter().sum();
    let mut out = [0.0f64; 676];
    for i in 0..676 {
        out[i] = (raw[i] / total).ln();
    }
    out
}

/// Build calibrated 26x26 German bigram log-likelihood table (flattened 676).
pub fn build_de_bigram_table() -> [f64; 676] {
    let mono: [f64; 26] = [
        6.51, 1.89, 3.06, 5.08, 17.40, 1.66, 3.01, 4.76, 7.55, 0.27,
        1.21, 3.44, 2.53, 9.78, 2.51, 0.79, 0.02, 7.00, 7.27, 6.15,
        4.35, 0.67, 1.89, 0.03, 0.04, 1.13,
    ];
    let mut raw = [0.0f64; 676];
    for a in 0..26 {
        for b in 0..26 {
            raw[a * 26 + b] = (mono[a] * mono[b]) * 0.004 + 0.005;
        }
    }
    let top: &[(&str, f64)] = &[
        ("EN", 3.90), ("ER", 3.85), ("CH", 2.75), ("DE", 2.40), ("EI", 2.15),
        ("TE", 2.00), ("IN", 1.95), ("ND", 1.90), ("IE", 1.85), ("GE", 1.65),
        ("ST", 1.45), ("NE", 1.40), ("BE", 1.25), ("ES", 1.25), ("UN", 1.20),
        ("RE", 1.15), ("AN", 1.10), ("HE", 1.10), ("AU", 1.05), ("SE", 1.05),
        ("NG", 1.00), ("SC", 0.95), ("DI", 0.95), ("IC", 0.95), ("SI", 0.90),
        ("LE", 0.90), ("DA", 0.85), ("IT", 0.85), ("IS", 0.85), ("EL", 0.85),
        ("AL", 0.80), ("RI", 0.80), ("OR", 0.75), ("LI", 0.75), ("AR", 0.75),
        ("AT", 0.70), ("ME", 0.70), ("RA", 0.70), ("SS", 0.70), ("ET", 0.70),
        ("NI", 0.65), ("VE", 0.65), ("WE", 0.65), ("MI", 0.60), ("RO", 0.60),
        ("NA", 0.60), ("ZU", 0.55), ("ZE", 0.55), ("VO", 0.55), ("ON", 0.55),
        ("MA", 0.55), ("LA", 0.55), ("SO", 0.50), ("UR", 0.50), ("US", 0.50),
        ("TA", 0.50), ("TR", 0.50), ("NT", 0.50), ("NS", 0.50), ("LL", 0.50),
        ("EM", 0.50), ("EU", 0.45), ("CK", 0.45), ("TZ", 0.45), ("ZT", 0.40),
        ("BE", 1.25), ("RL", 0.45), ("UH", 0.35), ("HR", 0.45), ("PL", 0.35),
    ];
    for &(bg, val) in top {
        let b = bg.as_bytes();
        let idx = ((b[0] - b'A') as usize) * 26 + ((b[1] - b'A') as usize);
        raw[idx] = val;
    }
    let total: f64 = raw.iter().sum();
    let mut out = [0.0f64; 676];
    for i in 0..676 {
        out[i] = (raw[i] / total).ln();
    }
    out
}

#[inline]
pub fn bigram_avg(v: &[u8], table: &[f64; 676]) -> f64 {
    if v.len() < 2 {
        return -10.0;
    }
    let mut sum = 0.0;
    for i in 0..(v.len() - 1) {
        sum += table[(v[i] as usize) * 26 + (v[i + 1] as usize)];
    }
    sum / ((v.len() - 1) as f64)
}

#[inline]
pub fn columnar_perm(n: usize, col_order: &[usize], out: &mut [usize]) {
    let w = col_order.len();
    let rows = (n + w - 1) / w;
    let mut pos = 0;
    for &col in col_order {
        let mut r = 0;
        while r < rows {
            let idx = r * w + col;
            if idx < n {
                out[pos] = idx;
                pos += 1;
            }
            r += 1;
        }
    }
}
