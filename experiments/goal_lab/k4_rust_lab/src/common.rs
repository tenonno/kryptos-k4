//! Core K4 constants, fast RNG (xoshiro256++), periodic/CV scorers, and English bigram scoring.

pub const N: usize = 97;
pub const K4_STR: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
pub const STD_ALPHA: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub const KRY_ALPHA: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

pub const CRIB_POS: [usize; 24] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, // EASTNORTHEAST (13)
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,         // BERLINCLOCK (11)
];

pub const CRIB_PT_BYTES: &[u8; 24] = b"EASTNORTHEASTBERLINCLOCK";

/// Precomputed K4 arrays in STD (0..25) and KRYPTOS (0..25) encodings.
pub struct K4Data {
    pub ct_std: [u8; N],
    pub ct_kry: [u8; N],
    pub pt_std: [u8; 24],
    pub pt_kry: [u8; 24],
    pub kry_to_std: [u8; 26],
    pub std_to_kry: [u8; 26],
    pub bigram: [[f32; 26]; 26],
}

impl K4Data {
    pub fn new() -> Self {
        let mut kry_to_std = [0u8; 26];
        let mut std_to_kry = [0u8; 26];
        for i in 0..26 {
            let s = KRY_ALPHA[i] - b'A';
            kry_to_std[i] = s;
            std_to_kry[s as usize] = i as u8;
        }
        let mut ct_std = [0u8; N];
        let mut ct_kry = [0u8; N];
        let kb = K4_STR.as_bytes();
        for i in 0..N {
            let s = kb[i] - b'A';
            ct_std[i] = s;
            ct_kry[i] = std_to_kry[s as usize];
        }
        let mut pt_std = [0u8; 24];
        let mut pt_kry = [0u8; 24];
        for i in 0..24 {
            let s = CRIB_PT_BYTES[i] - b'A';
            pt_std[i] = s;
            pt_kry[i] = std_to_kry[s as usize];
        }
        let bigram = build_english_bigram_table();
        Self {
            ct_std,
            ct_kry,
            pt_std,
            pt_kry,
            kry_to_std,
            std_to_kry,
            bigram,
        }
    }
}

/// Fast, deterministic Xoshiro256++ PRNG.
#[derive(Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut s = [0u64; 4];
        for slot in &mut s {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let res = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    #[inline(always)]
    pub fn gen_range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }

    #[inline(always)]
    pub fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Evaluate periodic crib score (out of 24) and cross-validation score (ENE->BC out of 11).
/// `mode`: 0=Vig (c-p), 1=Beau (c+p), 2=Var (p-c)
/// `sub_on_ct`: false => Trans->Sub (key index = CRIB_POS[i] % p), true => Sub->Trans (key index = perm[CRIB_POS[i]] % p)
#[inline(always)]
pub fn score_perm_periodic(
    ct: &[u8; N],
    pt_crib: &[u8; 24],
    perm: &[usize; N],
    mode: u8,
    p: usize,
    sub_on_ct: bool,
) -> (u8, u8) {
    let mut k_req = [0u8; 24];
    let mut k_idx = [0usize; 24];
    for i in 0..24 {
        let pos = CRIB_POS[i];
        let src = perm[pos];
        let c = ct[src];
        let pt = pt_crib[i];
        k_req[i] = match mode {
            0 => (c + 26 - pt) % 26,
            1 => (c + pt) % 26,
            _ => (pt + 26 - c) % 26,
        };
        k_idx[i] = if sub_on_ct { src % p } else { pos % p };
    }

    let mut total_score = 0u8;
    let mut cv_hits = 0u8;
    for r in 0..p {
        let mut counts = [0u8; 26];
        let mut ene_counts = [0u8; 26];
        let mut has_ene = false;
        let mut max_c = 0u8;
        for i in 0..24 {
            if k_idx[i] == r {
                let v = k_req[i] as usize;
                counts[v] += 1;
                if counts[v] > max_c {
                    max_c = counts[v];
                }
                if i < 13 {
                    ene_counts[v] += 1;
                    has_ene = true;
                }
            }
        }
        total_score += max_c;
        if has_ene {
            let mut best_v = 0usize;
            let mut best_ec = 0u8;
            for v in 0..26 {
                if ene_counts[v] > best_ec {
                    best_ec = ene_counts[v];
                    best_v = v;
                }
            }
            for i in 13..24 {
                if k_idx[i] == r && k_req[i] as usize == best_v {
                    cv_hits += 1;
                }
            }
        }
    }
    (total_score, cv_hits)
}

/// Reconstruct plaintext string, IoC, and English bigram score for a (perm, alpha, mode, p, sub_on_ct).
pub fn reconstruct_periodic(
    data: &K4Data,
    perm: &[usize; N],
    use_kry: bool,
    mode: u8,
    p: usize,
    sub_on_ct: bool,
) -> (String, f64, f32) {
    let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
    let pt_crib = if use_kry { &data.pt_kry } else { &data.pt_std };

    let mut key = [0u8; 20];
    for r in 0..p {
        let mut counts = [0u8; 26];
        for i in 0..24 {
            let pos = CRIB_POS[i];
            let src = perm[pos];
            let ki = if sub_on_ct { src % p } else { pos % p };
            if ki == r {
                let c = ct[src];
                let pt = pt_crib[i];
                let kv = match mode {
                    0 => (c + 26 - pt) % 26,
                    1 => (c + pt) % 26,
                    _ => (pt + 26 - c) % 26,
                };
                counts[kv as usize] += 1;
            }
        }
        let mut best_v = 0u8;
        let mut best_c = 0u8;
        for v in 0..26 {
            if counts[v] > best_c {
                best_c = counts[v];
                best_v = v as u8;
            }
        }
        key[r] = best_v;
    }

    let mut pt_std = [0u8; N];
    let mut chars = String::with_capacity(N);
    for i in 0..N {
        let src = perm[i];
        let c = ct[src];
        let k = key[if sub_on_ct { src % p } else { i % p }];
        let pv = match mode {
            0 => (c + 26 - k) % 26,
            1 => (k + 26 - c) % 26,
            _ => (c + k) % 26,
        };
        let s = if use_kry { data.kry_to_std[pv as usize] } else { pv };
        pt_std[i] = s;
        chars.push((b'A' + s) as char);
    }
    let ioc = compute_ioc(&pt_std);
    let bg = compute_bigram_score(&pt_std, &data.bigram);
    (chars, ioc, bg)
}

#[inline(always)]
pub fn compute_ioc(arr: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    for &v in arr {
        cnt[v as usize] += 1;
    }
    let mut num = 0u32;
    for &c in &cnt {
        num += c * c.saturating_sub(1);
    }
    (num as f64) / ((N * (N - 1)) as f64)
}

#[inline(always)]
pub fn compute_bigram_score(arr: &[u8; N], table: &[[f32; 26]; 26]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..(N - 1) {
        s += table[arr[i] as usize][arr[i + 1] as usize];
    }
    s / ((N - 1) as f32)
}

fn build_english_bigram_table() -> [[f32; 26]; 26] {
    // Standard English monogram probabilities (A..Z) for smooth backoff
    let mono: [f32; 26] = [
        0.08167, 0.01492, 0.02782, 0.04253, 0.12702, 0.02228, 0.02015, 0.06094,
        0.06966, 0.00153, 0.00772, 0.04025, 0.02406, 0.06749, 0.07507, 0.01929,
        0.00095, 0.05987, 0.06327, 0.09056, 0.02758, 0.00978, 0.02360, 0.00150,
        0.01974, 0.00074,
    ];
    let mut probs = [[0.0f32; 26]; 26];
    for i in 0..26 {
        for j in 0..26 {
            probs[i][j] = (mono[i] * mono[j] * 0.25).max(1e-5);
        }
    }
    // Top English bigrams (approximate standard frequencies)
    let top: &[(&str, f32)] = &[
        ("TH", 0.0356), ("HE", 0.0307), ("IN", 0.0243), ("ER", 0.0205), ("AN", 0.0199),
        ("RE", 0.0185), ("ON", 0.0176), ("AT", 0.0149), ("EN", 0.0145), ("ND", 0.0135),
        ("TI", 0.0134), ("ES", 0.0134), ("OR", 0.0128), ("TE", 0.0120), ("OF", 0.0117),
        ("ED", 0.0117), ("IS", 0.0113), ("IT", 0.0112), ("AL", 0.0109), ("AR", 0.0107),
        ("ST", 0.0105), ("TO", 0.0104), ("NT", 0.0104), ("NG", 0.0095), ("SE", 0.0093),
        ("HA", 0.0093), ("AS", 0.0087), ("OU", 0.0087), ("IO", 0.0083), ("LE", 0.0083),
        ("VE", 0.0083), ("CO", 0.0079), ("ME", 0.0079), ("DE", 0.0076), ("HI", 0.0076),
        ("RI", 0.0073), ("RO", 0.0073), ("IC", 0.0070), ("NE", 0.0069), ("EA", 0.0069),
        ("RA", 0.0069), ("CE", 0.0065), ("LI", 0.0062), ("CH", 0.0060), ("LL", 0.0058),
        ("BE", 0.0058), ("MA", 0.0057), ("SI", 0.0055), ("OM", 0.0055), ("UR", 0.0054),
        ("CA", 0.0054), ("EL", 0.0053), ("TA", 0.0053), ("LA", 0.0053), ("NS", 0.0051),
        ("DI", 0.0050), ("FO", 0.0049), ("HO", 0.0048), ("PE", 0.0048), ("EC", 0.0048),
        ("PR", 0.0047), ("NO", 0.0047), ("CT", 0.0046), ("US", 0.0045), ("AC", 0.0045),
        ("OT", 0.0044), ("IL", 0.0043), ("TR", 0.0043), ("LY", 0.0042), ("NC", 0.0042),
        ("ET", 0.0041), ("UT", 0.0041), ("SS", 0.0041), ("SO", 0.0040), ("RS", 0.0040),
        ("UN", 0.0040), ("LO", 0.0039), ("WA", 0.0039), ("GE", 0.0039), ("IE", 0.0038),
        ("WH", 0.0038), ("EE", 0.0038), ("WI", 0.0037), ("EM", 0.0037), ("AD", 0.0037),
        ("OL", 0.0037), ("RT", 0.0036), ("PO", 0.0036), ("WE", 0.0036), ("NA", 0.0035),
        ("UL", 0.0035), ("NI", 0.0034), ("TS", 0.0034), ("MO", 0.0034), ("OW", 0.0033),
        ("PA", 0.0033), ("IM", 0.0032), ("MI", 0.0032), ("AI", 0.0032), ("SH", 0.0032),
        ("IR", 0.0032), ("SU", 0.0031), ("ID", 0.0030), ("OS", 0.0029), ("IV", 0.0029),
        ("IA", 0.0029), ("AM", 0.0029), ("FI", 0.0029), ("CI", 0.0028), ("VI", 0.0027),
        ("PL", 0.0026), ("IG", 0.0026), ("TU", 0.0026), ("EV", 0.0026), ("LD", 0.0025),
        ("RY", 0.0025), ("MP", 0.0024), ("FE", 0.0024), ("BL", 0.0023), ("AB", 0.0023),
        ("GH", 0.0023), ("TY", 0.0023), ("OP", 0.0022), ("WO", 0.0022), ("SA", 0.0022),
        ("AY", 0.0022), ("EX", 0.0021), ("KE", 0.0021), ("FR", 0.0021), ("OO", 0.0021),
        ("AV", 0.0021), ("AG", 0.0021), ("IF", 0.0020), ("AP", 0.0020), ("GR", 0.0020),
        ("OD", 0.0020), ("BO", 0.0020), ("SP", 0.0019), ("RD", 0.0019), ("DO", 0.0019),
        ("UC", 0.0019), ("BU", 0.0019), ("EI", 0.0018), ("OV", 0.0018), ("BY", 0.0018),
        ("RM", 0.0018), ("EP", 0.0018), ("TT", 0.0018), ("OC", 0.0018), ("FA", 0.0017),
        ("EF", 0.0017), ("CU", 0.0017), ("RN", 0.0017), ("SC", 0.0016), ("GI", 0.0016),
        ("DA", 0.0016), ("LP", 0.0016), ("DR", 0.0016), ("CL", 0.0015), ("CK", 0.0015),
    ];
    for &(pair, f) in top {
        let b = pair.as_bytes();
        let i = (b[0] - b'A') as usize;
        let j = (b[1] - b'A') as usize;
        probs[i][j] = probs[i][j].max(f);
    }
    let mut table = [[0.0f32; 26]; 26];
    for i in 0..26 {
        for j in 0..26 {
            table[i][j] = probs[i][j].ln();
        }
    }
    table
}
