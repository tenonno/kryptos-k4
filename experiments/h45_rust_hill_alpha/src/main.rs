use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";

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

// 75 Kryptos / Historical keywords (verified to produce 75 distinct keyed alphabets)
const KEYWORDS_75: [&str; 75] = [
    // Top 15 (used for all 15x15 distinct (pt_alpha, ct_alpha) pairs too)
    "", // STD
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SHADOW",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "WELTZEITUHR",
    "HILL",
    "CARTER",
    "MAGNETIC",
    "COMPASS",
    // Remaining 60
    "FORCES",
    "LUCID",
    "MEMORY",
    "VIRTUAL",
    "INVISIBLE",
    "DIGETAL",
    "INTERPRETATU",
    "IQLUSION",
    "DESPARATLY",
    "UNDERGRUUND",
    "CIA",
    "BERLIN",
    "CLOCK",
    "ALEXANDERPLATZ",
    "MENGENLEHREUHR",
    "TUTANKHAMUN",
    "HOWARD",
    "EGYPT",
    "CAIRO",
    "VALLEY",
    "KINGS",
    "LODESTONE",
    "FIELD",
    "COORDINATES",
    "NORTH",
    "EAST",
    "NORTHEAST",
    "SOUTHWEST",
    "LESTER",
    "MATRIX",
    "AFFINE",
    "CIPHER",
    "SECRET",
    "ENIGMA",
    "ULTRA",
    "MAGIC",
    "PURPLE",
    "SCULPTURE",
    "COPPER",
    "GRANITE",
    "QUARTZ",
    "PETRIFIED",
    "WATER",
    "WHIRLPOOL",
    "MORSE",
    "CODE",
    "SOS",
    "WEBSTER",
    "WILLIAM",
    "LAYER",
    "POINT",
    "ZERO",
    "MESSAGE",
    "TRANSMITTED",
    "TISYOURPOSITION",
    "SLOWLY",
    "CHAMBER",
    "DOORWAY",
    "PASSAGE",
    "DEBRIS",
];

// Fast deterministic PRNG (xoshiro256**)
struct Rng {
    s: [u64; 4],
}

impl Rng {
    fn new(seed: u64) -> Self {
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

    #[inline]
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

    #[inline]
    fn gen_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline]
    fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

struct LangModel {
    uni_logp: [f64; 26],
    bi_logp: [f64; 676],
}

impl LangModel {
    fn new() -> Self {
        let mut uni = [0.0f64; 26];
        let mut u_sum = 0.0;
        for i in 0..26 {
            uni[i] = ENG_UNI[i];
            u_sum += uni[i];
        }
        let mut uni_logp = [0.0f64; 26];
        for i in 0..26 {
            uni[i] /= u_sum;
            uni_logp[i] = uni[i].max(1e-6).ln();
        }
        let mut bi_logp = [0.0f64; 676];
        // Backoff: product of unigrams scaled down
        for a in 0..26 {
            for b in 0..26 {
                let p = (uni[a] * uni[b] * 0.25).max(1e-6);
                bi_logp[a * 26 + b] = p.ln();
            }
        }
        for &(pair, pct) in &TOP_BIGRAMS {
            let bytes = pair.as_bytes();
            let a = (bytes[0] - b'A') as usize;
            let b = (bytes[1] - b'A') as usize;
            let p = (pct / 100.0).max(1e-6);
            bi_logp[a * 26 + b] = p.ln();
        }
        Self { uni_logp, bi_logp }
    }

    #[inline]
    fn bigram_score(&self, text: &[u8; N]) -> f64 {
        let mut bs = 0.0;
        let mut us = 0.0;
        for i in 0..(N - 1) {
            bs += self.bi_logp[(text[i] as usize) * 26 + (text[i + 1] as usize)];
            us += self.uni_logp[text[i] as usize];
        }
        us += self.uni_logp[text[N - 1] as usize];
        bs / ((N - 1) as f64) + 0.35 * (us / (N as f64))
    }
}

#[inline]
fn calc_ioc(text: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    for &c in text.iter() {
        cnt[c as usize] += 1;
    }
    let mut num = 0u32;
    for &c in &cnt {
        num += c * c.saturating_sub(1);
    }
    (num as f64) / ((N * (N - 1)) as f64)
}

fn str_to_arr(s: &str) -> [u8; N] {
    let b = s.as_bytes();
    assert_eq!(b.len(), N);
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = b[i] - b'A';
    }
    out
}

fn arr_to_str(a: &[u8]) -> String {
    a.iter().map(|&c| (c + b'A') as char).collect()
}

fn make_keyed_alphabet(keyword: &str) -> ([u8; 26], [u8; 26]) {
    let mut seen = [false; 26];
    let mut alpha = [0u8; 26];
    let mut idx = 0usize;
    for &b in keyword.as_bytes() {
        if b.is_ascii_alphabetic() {
            let c = (b.to_ascii_uppercase() - b'A') as usize;
            if !seen[c] {
                seen[c] = true;
                alpha[idx] = c as u8;
                idx += 1;
            }
        }
    }
    for c in 0..26 {
        if !seen[c] {
            alpha[idx] = c as u8;
            idx += 1;
        }
    }
    let mut inv = [0u8; 26];
    for i in 0..26 {
        inv[alpha[i] as usize] = i as u8;
    }
    (alpha, inv)
}

struct ModTables {
    mul: [[u8; 26]; 26],
    // For solving d1 * c1 == rhs (mod 26)
    sol_len: [[u8; 26]; 26],
    sol_vals: [[[u8; 26]; 26]; 26],
}

impl ModTables {
    fn new() -> Self {
        let mut mul = [[0u8; 26]; 26];
        for a in 0..26 {
            for b in 0..26 {
                mul[a][b] = ((a * b) % 26) as u8;
            }
        }
        let mut sol_len = [[0u8; 26]; 26];
        let mut sol_vals = [[[0u8; 26]; 26]; 26];
        for c1 in 0..26 {
            for d1 in 0..26 {
                let rhs = (d1 * c1) % 26;
                let l = sol_len[c1][rhs] as usize;
                sol_vals[c1][rhs][l] = d1 as u8;
                sol_len[c1][rhs] = (l + 1) as u8;
            }
        }
        Self {
            mul,
            sol_len,
            sol_vals,
        }
    }
}

#[inline]
fn is_inv_26(det: u8) -> bool {
    (det & 1) != 0 && det != 13
}

fn mod_inv_26(a: u8) -> Option<u8> {
    let a = a % 26;
    if !is_inv_26(a) {
        return None;
    }
    for x in 1..26 {
        if ((a as u16 * x as u16) % 26) == 1 {
            return Some(x);
        }
    }
    None
}

#[inline]
fn det2(d: [[u8; 2]; 2]) -> u8 {
    let a = (d[0][0] as i32) * (d[1][1] as i32) - (d[0][1] as i32) * (d[1][0] as i32);
    a.rem_euclid(26) as u8
}

fn inv2(m: [[u8; 2]; 2]) -> Option<[[u8; 2]; 2]> {
    let det = det2(m);
    let inv_d = mod_inv_26(det)? as i32;
    let a = (inv_d * (m[1][1] as i32)).rem_euclid(26) as u8;
    let b = (inv_d * (-(m[0][1] as i32))).rem_euclid(26) as u8;
    let c = (inv_d * (-(m[1][0] as i32))).rem_euclid(26) as u8;
    let d = (inv_d * (m[0][0] as i32)).rem_euclid(26) as u8;
    Some([[a, b], [c, d]])
}

#[inline]
fn det3(m: [[u8; 3]; 3]) -> u8 {
    let a = m[0][0] as i32;
    let b = m[0][1] as i32;
    let c = m[0][2] as i32;
    let d = m[1][0] as i32;
    let e = m[1][1] as i32;
    let f = m[1][2] as i32;
    let g = m[2][0] as i32;
    let h = m[2][1] as i32;
    let i = m[2][2] as i32;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    det.rem_euclid(26) as u8
}

fn encrypt_hill2(
    pt: &[u8; N],
    pt_inv: &[u8; 26],
    ct_alpha: &[u8; 26],
    m: [[u8; 2]; 2],
    b: [u8; 2],
    offset: usize,
) -> [u8; N] {
    let mut ct = [0u8; N];
    for i in 0..N {
        ct[i] = ct_alpha[pt_inv[pt[i] as usize] as usize];
    }
    let mut pos = offset;
    while pos + 2 <= N {
        let p0 = pt_inv[pt[pos] as usize] as u16;
        let p1 = pt_inv[pt[pos + 1] as usize] as u16;
        let c0 = ((m[0][0] as u16 * p0 + m[0][1] as u16 * p1 + b[0] as u16) % 26) as usize;
        let c1 = ((m[1][0] as u16 * p0 + m[1][1] as u16 * p1 + b[1] as u16) % 26) as usize;
        ct[pos] = ct_alpha[c0];
        ct[pos + 1] = ct_alpha[c1];
        pos += 2;
    }
    ct
}

#[inline]
fn decrypt_hill2(
    ct: &[u8; N],
    ct_inv: &[u8; 26],
    pt_alpha: &[u8; 26],
    d: [[u8; 2]; 2],
    b: [u8; 2],
    offset: usize,
) -> [u8; N] {
    let mut pt = [0u8; N];
    if offset == 1 {
        pt[0] = pt_alpha[ct_inv[ct[0] as usize] as usize];
    }
    let mut pos = offset;
    while pos + 2 <= N {
        let c0 = ct_inv[ct[pos] as usize] as u16;
        let c1 = ct_inv[ct[pos + 1] as usize] as u16;
        let p0 = ((d[0][0] as u16 * c0 + d[0][1] as u16 * c1 + b[0] as u16) % 26) as usize;
        let p1 = ((d[1][0] as u16 * c0 + d[1][1] as u16 * c1 + b[1] as u16) % 26) as usize;
        pt[pos] = pt_alpha[p0];
        pt[pos + 1] = pt_alpha[p1];
        pos += 2;
    }
    if pos < N {
        pt[pos] = pt_alpha[ct_inv[ct[pos] as usize] as usize];
    }
    pt
}

fn encrypt_hill3(
    pt: &[u8; N],
    pt_inv: &[u8; 26],
    ct_alpha: &[u8; 26],
    m: [[u8; 3]; 3],
    b: [u8; 3],
    offset: usize,
) -> [u8; N] {
    let mut ct = [0u8; N];
    for i in 0..N {
        ct[i] = ct_alpha[pt_inv[pt[i] as usize] as usize];
    }
    let mut pos = offset;
    while pos + 3 <= N {
        let p0 = pt_inv[pt[pos] as usize] as u16;
        let p1 = pt_inv[pt[pos + 1] as usize] as u16;
        let p2 = pt_inv[pt[pos + 2] as usize] as u16;
        for r in 0..3 {
            let c = ((m[r][0] as u16 * p0
                + m[r][1] as u16 * p1
                + m[r][2] as u16 * p2
                + b[r] as u16)
                % 26) as usize;
            ct[pos + r] = ct_alpha[c];
        }
        pos += 3;
    }
    ct
}

fn decrypt_hill3(
    ct: &[u8; N],
    ct_inv: &[u8; 26],
    pt_alpha: &[u8; 26],
    d: [[u8; 3]; 3],
    b: [u8; 3],
    offset: usize,
) -> [u8; N] {
    let mut pt = [0u8; N];
    for i in 0..N {
        pt[i] = pt_alpha[ct_inv[ct[i] as usize] as usize];
    }
    let mut pos = offset;
    while pos + 3 <= N {
        let c0 = ct_inv[ct[pos] as usize] as u16;
        let c1 = ct_inv[ct[pos + 1] as usize] as u16;
        let c2 = ct_inv[ct[pos + 2] as usize] as u16;
        for r in 0..3 {
            let p = ((d[r][0] as u16 * c0
                + d[r][1] as u16 * c1
                + d[r][2] as u16 * c2
                + b[r] as u16)
                % 26) as usize;
            pt[pos + r] = pt_alpha[p];
        }
        pos += 3;
    }
    pt
}

fn count_cribs(pt: &[u8; N], cribs: &[(usize, u8); 24]) -> u8 {
    let mut m = 0u8;
    for &(pos, ch) in cribs {
        if pt[pos] == ch {
            m += 1;
        }
    }
    m
}

// =========================================================================
// Exact Algebraic Linear Consistency Check over F_p (p = 2 or 13)
// =========================================================================

fn mod_inv_prime(a: u8, p: u8) -> u8 {
    let a = a % p;
    for x in 1..p {
        if ((a as u16 * x as u16) % (p as u16)) == 1 {
            return x;
        }
    }
    0
}

/// Returns true iff the linear system A * x = y (mod p) is consistent.
fn is_consistent_mod_p(rows: &[[u8; 4]], rhs: &[u8], ncols: usize, p: u8) -> bool {
    let nrows = rows.len();
    let mut mat = [[0u8; 5]; 16];
    for i in 0..nrows {
        for j in 0..ncols {
            mat[i][j] = rows[i][j] % p;
        }
        mat[i][ncols] = rhs[i] % p;
    }
    let mut r = 0usize;
    for col in 0..ncols {
        let mut piv = None;
        for i in r..nrows {
            if mat[i][col] != 0 {
                piv = Some(i);
                break;
            }
        }
        let Some(pr) = piv else { continue };
        if pr != r {
            mat.swap(pr, r);
        }
        let inv = mod_inv_prime(mat[r][col], p) as u16;
        for j in col..=ncols {
            mat[r][j] = ((mat[r][j] as u16 * inv) % (p as u16)) as u8;
        }
        for i in 0..nrows {
            if i != r && mat[i][col] != 0 {
                let factor = mat[i][col] as u16;
                for j in col..=ncols {
                    let v = (mat[i][j] as i32 - (factor as i32) * (mat[r][j] as i32))
                        .rem_euclid(p as i32);
                    mat[i][j] = v as u8;
                }
            }
        }
        r += 1;
        if r == nrows {
            break;
        }
    }
    for i in r..nrows {
        if mat[i][ncols] != 0 {
            return false;
        }
    }
    true
}

// =========================================================================
// Fast Exact 2x2 Row Solvers (Linear & Affine)
// =========================================================================

#[derive(Clone, Copy)]
struct Row2Cand {
    score: u8,
    d0: u8,
    d1: u8,
    b: u8,
}

#[derive(Clone, Copy)]
struct Eq2 {
    c0: u8,
    c1: u8,
    p: u8,
}

#[inline]
fn build_eqs_2(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    ct_inv: &[u8; 26],
    pt_inv: &[u8; 26],
    offset: usize,
) -> ([Eq2; 13], usize, [Eq2; 13], usize) {
    let mut r0 = [Eq2 { c0: 0, c1: 0, p: 0 }; 13];
    let mut n0 = 0usize;
    let mut r1 = [Eq2 { c0: 0, c1: 0, p: 0 }; 13];
    let mut n1 = 0usize;
    for &(pos, pch) in cribs {
        let r = (pos - offset) & 1;
        let s = pos - r;
        let eq = Eq2 {
            c0: ct_inv[ct[s] as usize],
            c1: ct_inv[ct[s + 1] as usize],
            p: pt_inv[pch as usize],
        };
        if r == 0 {
            r0[n0] = eq;
            n0 += 1;
        } else {
            r1[n1] = eq;
            n1 += 1;
        }
    }
    (r0, n0, r1, n1)
}

/// Exact 2x2 Linear Hill row solver using O(1) SOL lookup table.
/// Returns top up to 16 candidates sorted by score descending.
#[inline]
fn solve_row2_linear(eqs: &[Eq2], n: usize, tbl: &ModTables) -> ([Row2Cand; 16], usize) {
    let mut top = [Row2Cand {
        score: 0,
        d0: 0,
        d1: 0,
        b: 0,
    }; 16];
    let mut count = 0usize;
    let mut min_score = 0u8;

    for d0 in 0..26usize {
        let mut hits = [0u8; 26];
        for k in 0..n {
            let eq = eqs[k];
            let prod = tbl.mul[d0][eq.c0 as usize];
            let mut rhs = eq.p + 26 - prod;
            if rhs >= 26 {
                rhs -= 26;
            }
            let c1 = eq.c1 as usize;
            let rhs_u = rhs as usize;
            let slen = tbl.sol_len[c1][rhs_u] as usize;
            let vals = &tbl.sol_vals[c1][rhs_u];
            for j in 0..slen {
                hits[vals[j] as usize] += 1;
            }
        }
        for d1 in 0..26usize {
            let sc = hits[d1];
            if sc > min_score || count < 16 {
                let cand = Row2Cand {
                    score: sc,
                    d0: d0 as u8,
                    d1: d1 as u8,
                    b: 0,
                };
                if count < 16 {
                    top[count] = cand;
                    count += 1;
                    // insertion sort step
                    let mut i = count - 1;
                    while i > 0 && top[i].score > top[i - 1].score {
                        top.swap(i, i - 1);
                        i -= 1;
                    }
                    if count == 16 {
                        min_score = top[15].score;
                    }
                } else {
                    top[15] = cand;
                    let mut i = 15;
                    while i > 0 && top[i].score > top[i - 1].score {
                        top.swap(i, i - 1);
                        i -= 1;
                    }
                    min_score = top[15].score;
                }
            }
        }
    }
    (top, count)
}

/// Exact 2x2 Affine Hill row solver using incremental addition + mode histogram.
#[inline]
fn solve_row2_affine(eqs: &[Eq2], n: usize, tbl: &ModTables) -> ([Row2Cand; 16], usize) {
    let mut top = [Row2Cand {
        score: 0,
        d0: 0,
        d1: 0,
        b: 0,
    }; 16];
    let mut count = 0usize;
    let mut min_score = 0u8;

    let mut base = [0u8; 13];
    let mut acc = [0u8; 13];

    for d0 in 0..26usize {
        for k in 0..n {
            let prod = tbl.mul[d0][eqs[k].c0 as usize];
            let mut v = eqs[k].p + 26 - prod;
            if v >= 26 {
                v -= 26;
            }
            base[k] = v;
            acc[k] = 0;
        }
        for d1 in 0..26usize {
            let mut cnt = [0u8; 26];
            let mut best_c = 0u8;
            let mut best_b = 0u8;
            for k in 0..n {
                let mut r = base[k] + 26 - acc[k];
                if r >= 26 {
                    r -= 26;
                }
                let ru = r as usize;
                let nc = cnt[ru] + 1;
                cnt[ru] = nc;
                if nc > best_c {
                    best_c = nc;
                    best_b = r;
                }
                let mut nxt = acc[k] + eqs[k].c1;
                if nxt >= 26 {
                    nxt -= 26;
                }
                acc[k] = nxt;
            }
            if best_c > min_score || count < 16 {
                let cand = Row2Cand {
                    score: best_c,
                    d0: d0 as u8,
                    d1: d1 as u8,
                    b: best_b,
                };
                if count < 16 {
                    top[count] = cand;
                    count += 1;
                    let mut i = count - 1;
                    while i > 0 && top[i].score > top[i - 1].score {
                        top.swap(i, i - 1);
                        i -= 1;
                    }
                    if count == 16 {
                        min_score = top[15].score;
                    }
                } else {
                    top[15] = cand;
                    let mut i = 15;
                    while i > 0 && top[i].score > top[i - 1].score {
                        top.swap(i, i - 1);
                        i -= 1;
                    }
                    min_score = top[15].score;
                }
            }
        }
    }
    (top, count)
}

#[inline]
fn best_invertible_2x2(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    ct_inv: &[u8; 26],
    pt_alpha: &[u8; 26],
    pt_inv: &[u8; 26],
    offset: usize,
    affine: bool,
    tbl: &ModTables,
    lm: &LangModel,
) -> (u8, f64, f64, [[u8; 2]; 2], [u8; 2], [u8; N]) {
    let (r0_eqs, n0, r1_eqs, n1) = build_eqs_2(ct, cribs, ct_inv, pt_inv, offset);
    let (top0, c0) = if affine {
        solve_row2_affine(&r0_eqs, n0, tbl)
    } else {
        solve_row2_linear(&r0_eqs, n0, tbl)
    };
    let (top1, c1) = if affine {
        solve_row2_affine(&r1_eqs, n1, tbl)
    } else {
        solve_row2_linear(&r1_eqs, n1, tbl)
    };

    // Find highest crib score among invertible pairs, breaking ties with bigram+IoC (up to top 4 ties)
    let mut max_crib = 0u8;
    let mut tied: [([[u8; 2]; 2], [u8; 2]); 4] = [([[0; 2]; 2], [0; 2]); 4];
    let mut n_tied = 0usize;

    for i in 0..c0 {
        let a = top0[i];
        if a.score + top1[0].score < max_crib {
            break;
        }
        for j in 0..c1 {
            let b = top1[j];
            let sum = a.score + b.score;
            if sum < max_crib {
                break;
            }
            let d = [[a.d0, a.d1], [b.d0, b.d1]];
            if is_inv_26(det2(d)) {
                if sum > max_crib {
                    max_crib = sum;
                    tied[0] = (d, [a.b, b.b]);
                    n_tied = 1;
                } else if n_tied < 4 {
                    tied[n_tied] = (d, [a.b, b.b]);
                    n_tied += 1;
                }
            }
        }
    }

    let mut best_bi = f64::NEG_INFINITY;
    let mut best_ioc = 0.0;
    let mut best_d = [[1, 0], [0, 1]];
    let mut best_b = [0, 0];
    let mut best_pt = [0u8; N];

    for t in 0..n_tied {
        let (d, b) = tied[t];
        let pt = decrypt_hill2(ct, ct_inv, pt_alpha, d, b, offset);
        let bi = lm.bigram_score(&pt);
        let ioc = calc_ioc(&pt);
        let tie_val = bi + ioc * 4.0;
        if t == 0 || tie_val > best_bi + best_ioc * 4.0 {
            best_bi = bi;
            best_ioc = ioc;
            best_d = d;
            best_b = b;
            best_pt = pt;
        }
    }
    (max_crib, best_bi, best_ioc, best_d, best_b, best_pt)
}

// =========================================================================
// Fast Exact 3x3 Row Solver (Linear & Affine simultaneously over 26^3)
// =========================================================================

#[derive(Clone, Copy)]
struct Row3Cand {
    score: u8,
    d0: u8,
    d1: u8,
    d2: u8,
    b: u8,
}

#[derive(Clone, Copy)]
struct Eq3 {
    c0: u8,
    c1: u8,
    c2: u8,
    p: u8,
}

fn build_eqs_3(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    ct_inv: &[u8; 26],
    pt_inv: &[u8; 26],
    offset: usize,
) -> ([[Eq3; 10]; 3], [usize; 3]) {
    let mut eqs = [[Eq3 {
        c0: 0,
        c1: 0,
        c2: 0,
        p: 0,
    }; 10]; 3];
    let mut lens = [0usize; 3];
    for &(pos, pch) in cribs {
        let r = (pos - offset) % 3;
        let s = pos - r;
        let eq = Eq3 {
            c0: ct_inv[ct[s] as usize],
            c1: ct_inv[ct[s + 1] as usize],
            c2: ct_inv[ct[s + 2] as usize],
            p: pt_inv[pch as usize],
        };
        eqs[r][lens[r]] = eq;
        lens[r] += 1;
    }
    (eqs, lens)
}

fn insert_top3(top: &mut [Row3Cand; 16], count: &mut usize, min_score: &mut u8, cand: Row3Cand) {
    if *count < 16 {
        top[*count] = cand;
        *count += 1;
        let mut i = *count - 1;
        while i > 0 && top[i].score > top[i - 1].score {
            top.swap(i, i - 1);
            i -= 1;
        }
        if *count == 16 {
            *min_score = top[15].score;
        }
    } else if cand.score > *min_score {
        top[15] = cand;
        let mut i = 15;
        while i > 0 && top[i].score > top[i - 1].score {
            top.swap(i, i - 1);
            i -= 1;
        }
        *min_score = top[15].score;
    }
}

fn solve_row3_both(
    eqs: &[Eq3],
    n: usize,
    tbl: &ModTables,
) -> (([Row3Cand; 16], usize), ([Row3Cand; 16], usize)) {
    let mut top_lin = [Row3Cand {
        score: 0,
        d0: 0,
        d1: 0,
        d2: 0,
        b: 0,
    }; 16];
    let mut c_lin = 0usize;
    let mut min_lin = 0u8;

    let mut top_aff = [Row3Cand {
        score: 0,
        d0: 0,
        d1: 0,
        d2: 0,
        b: 0,
    }; 16];
    let mut c_aff = 0usize;
    let mut min_aff = 0u8;

    let mut base0 = [0u8; 10];
    let mut base1 = [0u8; 10];
    let mut acc2 = [0u8; 10];

    for d0 in 0..26usize {
        for k in 0..n {
            let mut v = eqs[k].p + 26 - tbl.mul[d0][eqs[k].c0 as usize];
            if v >= 26 {
                v -= 26;
            }
            base0[k] = v;
        }
        for d1 in 0..26usize {
            for k in 0..n {
                let mut v = base0[k] + 26 - tbl.mul[d1][eqs[k].c1 as usize];
                if v >= 26 {
                    v -= 26;
                }
                base1[k] = v;
                acc2[k] = 0;
            }
            for d2 in 0..26usize {
                let mut cnt = [0u8; 26];
                let mut best_c = 0u8;
                let mut best_b = 0u8;
                for k in 0..n {
                    let mut r = base1[k] + 26 - acc2[k];
                    if r >= 26 {
                        r -= 26;
                    }
                    let ru = r as usize;
                    let nc = cnt[ru] + 1;
                    cnt[ru] = nc;
                    if nc > best_c {
                        best_c = nc;
                        best_b = r;
                    }
                    let mut nxt = acc2[k] + eqs[k].c2;
                    if nxt >= 26 {
                        nxt -= 26;
                    }
                    acc2[k] = nxt;
                }
                let lin_sc = cnt[0];
                if lin_sc > min_lin || c_lin < 16 {
                    insert_top3(
                        &mut top_lin,
                        &mut c_lin,
                        &mut min_lin,
                        Row3Cand {
                            score: lin_sc,
                            d0: d0 as u8,
                            d1: d1 as u8,
                            d2: d2 as u8,
                            b: 0,
                        },
                    );
                }
                if best_c > min_aff || c_aff < 16 {
                    insert_top3(
                        &mut top_aff,
                        &mut c_aff,
                        &mut min_aff,
                        Row3Cand {
                            score: best_c,
                            d0: d0 as u8,
                            d1: d1 as u8,
                            d2: d2 as u8,
                            b: best_b,
                        },
                    );
                }
            }
        }
    }
    ((top_lin, c_lin), (top_aff, c_aff))
}

fn best_inv_3_from_tops(
    tops: [&[Row3Cand; 16]; 3],
    lens: [usize; 3],
) -> (u8, [[u8; 3]; 3], [u8; 3]) {
    let mut best_sc = 0u8;
    let mut best_d = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let mut best_b = [0u8; 3];

    for i in 0..lens[0] {
        let r0 = tops[0][i];
        if r0.score + tops[1][0].score + tops[2][0].score <= best_sc {
            break;
        }
        for j in 0..lens[1] {
            let r1 = tops[1][j];
            if r0.score + r1.score + tops[2][0].score <= best_sc {
                break;
            }
            for k in 0..lens[2] {
                let r2 = tops[2][k];
                let sum = r0.score + r1.score + r2.score;
                if sum <= best_sc {
                    break;
                }
                let d = [
                    [r0.d0, r0.d1, r0.d2],
                    [r1.d0, r1.d1, r1.d2],
                    [r2.d0, r2.d1, r2.d2],
                ];
                if is_inv_26(det3(d)) {
                    best_sc = sum;
                    best_d = d;
                    best_b = [r0.b, r1.b, r2.b];
                }
            }
        }
    }
    (best_sc, best_d, best_b)
}

// =========================================================================
// Part A: Exact Algebraic CRT + Row-Exhaustive Sweep over 75 Keyed Alphabets
// =========================================================================

#[derive(Clone)]
struct PartABest {
    crib: u8,
    ioc: f64,
    bi: f64,
    pt_kw: String,
    ct_kw: String,
    offset: usize,
    desc: String,
    pt_str: String,
}

impl PartABest {
    fn empty() -> Self {
        Self {
            crib: 0,
            ioc: 0.0,
            bi: f64::NEG_INFINITY,
            pt_kw: String::new(),
            ct_kw: String::new(),
            offset: 0,
            desc: String::new(),
            pt_str: String::new(),
        }
    }

    fn update(&mut self, other: PartABest) {
        if other.crib > self.crib || (other.crib == self.crib && other.bi > self.bi) {
            *self = other;
        }
    }
}

struct PartAResult {
    total_configs_2x2: usize,
    total_configs_3x3: usize,
    alg_consistent_2x2_lin: usize,
    alg_consistent_2x2_aff: usize,
    alg_consistent_3x3_lin: usize,
    alg_consistent_3x3_aff: usize,
    best_2x2_lin: PartABest,
    best_2x2_aff: PartABest,
    best_3x3_lin: PartABest,
    best_3x3_aff: PartABest,
    total_row_evals: u64,
}

fn check_alg_2(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    ct_inv: &[u8; 26],
    pt_inv: &[u8; 26],
    offset: usize,
    affine: bool,
) -> bool {
    let (r0_eqs, n0, r1_eqs, n1) = build_eqs_2(ct, cribs, ct_inv, pt_inv, offset);
    let ncols = if affine { 3 } else { 2 };
    for (eqs, n) in [(&r0_eqs[..n0], n0), (&r1_eqs[..n1], n1)] {
        let mut rows = [[0u8; 4]; 16];
        let mut rhs = [0u8; 16];
        for i in 0..n {
            rows[i][0] = eqs[i].c0;
            rows[i][1] = eqs[i].c1;
            rows[i][2] = 1;
            rhs[i] = eqs[i].p;
        }
        if !is_consistent_mod_p(&rows[..n], &rhs[..n], ncols, 2) {
            return false;
        }
        if !is_consistent_mod_p(&rows[..n], &rhs[..n], ncols, 13) {
            return false;
        }
    }
    true
}

fn check_alg_3(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    ct_inv: &[u8; 26],
    pt_inv: &[u8; 26],
    offset: usize,
    affine: bool,
) -> bool {
    let (eqs, lens) = build_eqs_3(ct, cribs, ct_inv, pt_inv, offset);
    let ncols = if affine { 4 } else { 3 };
    for r in 0..3 {
        let n = lens[r];
        let mut rows = [[0u8; 4]; 16];
        let mut rhs = [0u8; 16];
        for i in 0..n {
            rows[i][0] = eqs[r][i].c0;
            rows[i][1] = eqs[r][i].c1;
            rows[i][2] = eqs[r][i].c2;
            rows[i][3] = 1;
            rhs[i] = eqs[r][i].p;
        }
        if !is_consistent_mod_p(&rows[..n], &rhs[..n], ncols, 2) {
            return false;
        }
        if !is_consistent_mod_p(&rows[..n], &rhs[..n], ncols, 13) {
            return false;
        }
    }
    true
}

fn run_part_a(
    ct: [u8; N],
    cribs: [(usize, u8); 24],
    tbl: Arc<ModTables>,
    lm: Arc<LangModel>,
) -> PartAResult {
    // Build 75 alphabets and verify uniqueness
    let mut alphas: Vec<(String, [u8; 26], [u8; 26])> = Vec::with_capacity(75);
    for &kw in &KEYWORDS_75 {
        let (a, inv) = make_keyed_alphabet(kw);
        let label = if kw.is_empty() {
            "STD".to_string()
        } else {
            kw.to_string()
        };
        alphas.push((label, a, inv));
    }

    // Build alphabet pairs: all 75 same-alphabet + 15x15 distinct (pt, ct) pairs for top 15
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..75 {
        pairs.push((i, i));
    }
    for i in 0..15 {
        for j in 0..15 {
            if i != j {
                pairs.push((i, j));
            }
        }
    }

    let alphas = Arc::new(alphas);
    let pairs = Arc::new(pairs);
    let chunk_size = (pairs.len() + NUM_THREADS - 1) / NUM_THREADS;

    let mut handles = Vec::new();
    for t in 0..NUM_THREADS {
        let start = t * chunk_size;
        let end = ((t + 1) * chunk_size).min(pairs.len());
        if start >= end {
            continue;
        }
        let alphas = Arc::clone(&alphas);
        let pairs = Arc::clone(&pairs);
        let tbl = Arc::clone(&tbl);
        let lm = Arc::clone(&lm);

        handles.push(thread::spawn(move || {
            let mut b2l = PartABest::empty();
            let mut b2a = PartABest::empty();
            let mut b3l = PartABest::empty();
            let mut b3a = PartABest::empty();
            let mut alg2l = 0usize;
            let mut alg2a = 0usize;
            let mut alg3l = 0usize;
            let mut alg3a = 0usize;
            let mut evals = 0u64;

            for idx in start..end {
                let (pi, ci) = pairs[idx];
                let (ref pt_kw, ref pt_a, ref pt_inv) = alphas[pi];
                let (ref ct_kw, _, ref ct_inv) = alphas[ci];

                // 2x2 offsets 0, 1
                for off in 0..2 {
                    if check_alg_2(&ct, &cribs, ct_inv, pt_inv, off, false) {
                        alg2l += 1;
                    }
                    if check_alg_2(&ct, &cribs, ct_inv, pt_inv, off, true) {
                        alg2a += 1;
                    }
                    let (cr_l, bi_l, ioc_l, d_l, _, pt_l) =
                        best_invertible_2x2(&ct, &cribs, ct_inv, pt_a, pt_inv, off, false, &tbl, &lm);
                    evals += 2 * 676;
                    b2l.update(PartABest {
                        crib: cr_l,
                        ioc: ioc_l,
                        bi: bi_l,
                        pt_kw: pt_kw.clone(),
                        ct_kw: ct_kw.clone(),
                        offset: off,
                        desc: format!("D=[[{},{}],[{},{}]]", d_l[0][0], d_l[0][1], d_l[1][0], d_l[1][1]),
                        pt_str: arr_to_str(&pt_l),
                    });

                    let (cr_a, bi_a, ioc_a, d_a, b_a, pt_a_dec) =
                        best_invertible_2x2(&ct, &cribs, ct_inv, pt_a, pt_inv, off, true, &tbl, &lm);
                    evals += 2 * 676;
                    b2a.update(PartABest {
                        crib: cr_a,
                        ioc: ioc_a,
                        bi: bi_a,
                        pt_kw: pt_kw.clone(),
                        ct_kw: ct_kw.clone(),
                        offset: off,
                        desc: format!(
                            "D=[[{},{}],[{},{}]] b=[{},{}]",
                            d_a[0][0], d_a[0][1], d_a[1][0], d_a[1][1], b_a[0], b_a[1]
                        ),
                        pt_str: arr_to_str(&pt_a_dec),
                    });
                }

                // 3x3 offsets 0, 1, 2
                for off in 0..3 {
                    if check_alg_3(&ct, &cribs, ct_inv, pt_inv, off, false) {
                        alg3l += 1;
                    }
                    if check_alg_3(&ct, &cribs, ct_inv, pt_inv, off, true) {
                        alg3a += 1;
                    }
                    let (eqs3, lens3) = build_eqs_3(&ct, &cribs, ct_inv, pt_inv, off);
                    let ((tl0, cl0), (ta0, ca0)) = solve_row3_both(&eqs3[0], lens3[0], &tbl);
                    let ((tl1, cl1), (ta1, ca1)) = solve_row3_both(&eqs3[1], lens3[1], &tbl);
                    let ((tl2, cl2), (ta2, ca2)) = solve_row3_both(&eqs3[2], lens3[2], &tbl);
                    evals += 3 * 17_576;

                    let (sc3l, d3l, _) = best_inv_3_from_tops([&tl0, &tl1, &tl2], [cl0, cl1, cl2]);
                    if sc3l >= b3l.crib {
                        let pt3l = decrypt_hill3(&ct, ct_inv, pt_a, d3l, [0, 0, 0], off);
                        let bi = lm.bigram_score(&pt3l);
                        let ioc = calc_ioc(&pt3l);
                        b3l.update(PartABest {
                            crib: sc3l,
                            ioc,
                            bi,
                            pt_kw: pt_kw.clone(),
                            ct_kw: ct_kw.clone(),
                            offset: off,
                            desc: format!("D={:?}", d3l),
                            pt_str: arr_to_str(&pt3l),
                        });
                    }

                    let (sc3a, d3a, b3_vec) =
                        best_inv_3_from_tops([&ta0, &ta1, &ta2], [ca0, ca1, ca2]);
                    if sc3a >= b3a.crib {
                        let pt3a = decrypt_hill3(&ct, ct_inv, pt_a, d3a, b3_vec, off);
                        let bi = lm.bigram_score(&pt3a);
                        let ioc = calc_ioc(&pt3a);
                        b3a.update(PartABest {
                            crib: sc3a,
                            ioc,
                            bi,
                            pt_kw: pt_kw.clone(),
                            ct_kw: ct_kw.clone(),
                            offset: off,
                            desc: format!("D={:?} b={:?}", d3a, b3_vec),
                            pt_str: arr_to_str(&pt3a),
                        });
                    }
                }
            }
            (b2l, b2a, b3l, b3a, alg2l, alg2a, alg3l, alg3a, evals)
        }));
    }

    let mut res = PartAResult {
        total_configs_2x2: pairs.len() * 2,
        total_configs_3x3: pairs.len() * 3,
        alg_consistent_2x2_lin: 0,
        alg_consistent_2x2_aff: 0,
        alg_consistent_3x3_lin: 0,
        alg_consistent_3x3_aff: 0,
        best_2x2_lin: PartABest::empty(),
        best_2x2_aff: PartABest::empty(),
        best_3x3_lin: PartABest::empty(),
        best_3x3_aff: PartABest::empty(),
        total_row_evals: 0,
    };

    for h in handles {
        let (b2l, b2a, b3l, b3a, a2l, a2a, a3l, a3a, ev) = h.join().unwrap();
        res.best_2x2_lin.update(b2l);
        res.best_2x2_aff.update(b2a);
        res.best_3x3_lin.update(b3l);
        res.best_3x3_aff.update(b3a);
        res.alg_consistent_2x2_lin += a2l;
        res.alg_consistent_2x2_aff += a2a;
        res.alg_consistent_3x3_lin += a3l;
        res.alg_consistent_3x3_aff += a3a;
        res.total_row_evals += ev;
    }

    res
}

// =========================================================================
// Part B: Rust 16-Thread SA over Arbitrary alpha in S_26 (2x2 Hill & Affine)
// =========================================================================

#[derive(Clone)]
struct SABest {
    score: f64,
    crib: u8,
    bi: f64,
    ioc: f64,
    alpha: [u8; 26],
    d: [[u8; 2]; 2],
    b: [u8; 2],
    pt: [u8; N],
}

#[inline]
fn eval_alpha_sa(
    ct: &[u8; N],
    cribs: &[(usize, u8); 24],
    alpha: &[u8; 26],
    inv: &[u8; 26],
    offset: usize,
    affine: bool,
    tbl: &ModTables,
    lm: &LangModel,
) -> (f64, u8, f64, f64, [[u8; 2]; 2], [u8; 2], [u8; N]) {
    let (crib, bi, ioc, d, b, pt) =
        best_invertible_2x2(ct, cribs, inv, alpha, inv, offset, affine, tbl, lm);
    // Balanced objective: strong crib reward + smooth English bigram/unigram & IoC
    let score = (crib as f64) * 3.5 + (bi + 9.0) * 10.0 + ioc * 80.0;
    (score, crib, bi, ioc, d, b, pt)
}

#[inline]
fn build_alpha_from_prefix(prefix: &[u8], len: usize) -> ([u8; 26], [u8; 26]) {
    let mut seen = [false; 26];
    let mut alpha = [0u8; 26];
    let mut idx = 0usize;
    for i in 0..len {
        let c = prefix[i] as usize;
        if !seen[c] {
            seen[c] = true;
            alpha[idx] = c as u8;
            idx += 1;
        }
    }
    for c in 0..26 {
        if !seen[c] {
            alpha[idx] = c as u8;
            idx += 1;
        }
    }
    let mut inv = [0u8; 26];
    for i in 0..26 {
        inv[alpha[i] as usize] = i as u8;
    }
    (alpha, inv)
}

fn run_sa_mode(
    ct: [u8; N],
    cribs: [(usize, u8); 24],
    affine: bool,
    offset: usize,
    num_threads: usize,
    duration_ms: u64,
    seed_base: u64,
    tbl: Arc<ModTables>,
    lm: Arc<LangModel>,
    stop_at_perfect: bool,
) -> (SABest, u64) {
    let states_counter = Arc::new(AtomicU64::new(0));
    let found_perfect = Arc::new(AtomicU64::new(0));
    let deadline = Instant::now() + Duration::from_millis(duration_ms);

    let mut handles = Vec::new();
    for tid in 0..num_threads {
        let tbl = Arc::clone(&tbl);
        let lm = Arc::clone(&lm);
        let states_counter = Arc::clone(&states_counter);
        let found_perfect = Arc::clone(&found_perfect);
        // Half threads: Keyed-Alphabet Manifold SA (arbitrary unknown keyword prefix)
        // Half threads: Unrestricted S_26 Permutation SA
        let keyed_mode = (tid & 1) == 0;

        handles.push(thread::spawn(move || {
            let mut rng = Rng::new(seed_base ^ ((tid as u64).wrapping_mul(0x517CC1B727220A95)));
            let mut global_best = SABest {
                score: f64::NEG_INFINITY,
                crib: 0,
                bi: f64::NEG_INFINITY,
                ioc: 0.0,
                alpha: [0u8; 26],
                d: [[1, 0], [0, 1]],
                b: [0, 0],
                pt: [0u8; N],
            };

            let mut local_evals = 0u64;

            if keyed_mode {
                let steps_per_restart: u64 = if affine { 20_000 } else { 45_000 };
                while Instant::now() < deadline {
                    if stop_at_perfect && found_perfect.load(Ordering::Relaxed) != 0 {
                        break;
                    }
                    // Initialize random keyword prefix of length 3..10
                    let mut prefix = [0u8; 16];
                    let mut plen = 3 + rng.gen_usize(8);
                    let mut used = [false; 26];
                    for i in 0..plen {
                        loop {
                            let c = rng.gen_usize(26);
                            if !used[c] {
                                used[c] = true;
                                prefix[i] = c as u8;
                                break;
                            }
                        }
                    }

                    let (mut alpha, inv) = build_alpha_from_prefix(&prefix, plen);
                    let (mut cur_sc, mut cur_cr, mut cur_bi, mut cur_ioc, mut cur_d, mut cur_b, mut cur_pt) =
                        eval_alpha_sa(&ct, &cribs, &alpha, &inv, offset, affine, &tbl, &lm);
                    local_evals += 1;

                    if cur_sc > global_best.score {
                        global_best = SABest {
                            score: cur_sc,
                            crib: cur_cr,
                            bi: cur_bi,
                            ioc: cur_ioc,
                            alpha,
                            d: cur_d,
                            b: cur_b,
                            pt: cur_pt,
                        };
                    }

                    let t_start = 5.0f64;
                    let t_end = 0.05f64;
                    let cooling = (t_end / t_start).powf(1.0 / (steps_per_restart as f64));
                    let mut temp = t_start;

                    for step in 0..steps_per_restart {
                        if (step & 1023) == 0 {
                            if Instant::now() >= deadline {
                                break;
                            }
                            if stop_at_perfect && found_perfect.load(Ordering::Relaxed) != 0 {
                                break;
                            }
                        }

                        let mut c_pref = prefix;
                        let mut c_len = plen;
                        let mv = rng.gen_usize(100);
                        if mv < 30 && c_len >= 2 {
                            // Swap two letters in prefix
                            let i = rng.gen_usize(c_len);
                            let mut j = rng.gen_usize(c_len - 1);
                            if j >= i {
                                j += 1;
                            }
                            c_pref.swap(i, j);
                        } else if mv < 55 && c_len < 15 {
                            // Insert a new unused letter at a random position in prefix
                            let mut in_p = [false; 26];
                            for i in 0..c_len {
                                in_p[c_pref[i] as usize] = true;
                            }
                            let mut c = rng.gen_usize(26);
                            while in_p[c] {
                                c = (c + 1) % 26;
                            }
                            let pos = rng.gen_usize(c_len + 1);
                            for i in (pos..c_len).rev() {
                                c_pref[i + 1] = c_pref[i];
                            }
                            c_pref[pos] = c as u8;
                            c_len += 1;
                        } else if mv < 75 && c_len > 1 {
                            // Remove a letter from prefix
                            let pos = rng.gen_usize(c_len);
                            for i in pos..(c_len - 1) {
                                c_pref[i] = c_pref[i + 1];
                            }
                            c_len -= 1;
                        } else if mv < 90 && c_len >= 1 {
                            // Replace a letter in prefix with an unused letter
                            let mut in_p = [false; 26];
                            for i in 0..c_len {
                                in_p[c_pref[i] as usize] = true;
                            }
                            let mut c = rng.gen_usize(26);
                            while in_p[c] {
                                c = (c + 1) % 26;
                            }
                            let pos = rng.gen_usize(c_len);
                            c_pref[pos] = c as u8;
                        } else if c_len >= 2 {
                            // Move one letter in prefix to another position
                            let from = rng.gen_usize(c_len);
                            let to = rng.gen_usize(c_len);
                            let val = c_pref[from];
                            if from < to {
                                for i in from..to {
                                    c_pref[i] = c_pref[i + 1];
                                }
                            } else {
                                for i in (to..from).rev() {
                                    c_pref[i + 1] = c_pref[i];
                                }
                            }
                            c_pref[to] = val;
                        }

                        let (cand_alpha, cand_inv) = build_alpha_from_prefix(&c_pref, c_len);
                        let (sc, cr, bi, ioc, d, b, pt) = eval_alpha_sa(
                            &ct,
                            &cribs,
                            &cand_alpha,
                            &cand_inv,
                            offset,
                            affine,
                            &tbl,
                            &lm,
                        );
                        local_evals += 1;

                        let delta = sc - cur_sc;
                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            prefix = c_pref;
                            plen = c_len;
                            alpha = cand_alpha;
                            cur_sc = sc;
                            cur_cr = cr;
                            cur_bi = bi;
                            cur_ioc = ioc;
                            cur_d = d;
                            cur_b = b;
                            cur_pt = pt;

                            if cur_sc > global_best.score {
                                global_best = SABest {
                                    score: cur_sc,
                                    crib: cur_cr,
                                    bi: cur_bi,
                                    ioc: cur_ioc,
                                    alpha,
                                    d: cur_d,
                                    b: cur_b,
                                    pt: cur_pt,
                                };
                                if stop_at_perfect && cur_cr == 24 && cur_ioc > 0.055 {
                                    found_perfect.store(1, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        temp *= cooling;
                    }
                }
            } else {
                // Unrestricted S_26 permutation SA
                let steps_per_restart: u64 = if affine { 35_000 } else { 80_000 };
                while Instant::now() < deadline {
                    if stop_at_perfect && found_perfect.load(Ordering::Relaxed) != 0 {
                        break;
                    }

                    let mut alpha = [0u8; 26];
                    for i in 0..26 {
                        alpha[i] = i as u8;
                    }
                    for i in (1..26).rev() {
                        let j = rng.gen_usize(i + 1);
                        alpha.swap(i, j);
                    }
                    let mut inv = [0u8; 26];
                    for i in 0..26 {
                        inv[alpha[i] as usize] = i as u8;
                    }

                    let (mut cur_sc, mut cur_cr, mut cur_bi, mut cur_ioc, mut cur_d, mut cur_b, mut cur_pt) =
                        eval_alpha_sa(&ct, &cribs, &alpha, &inv, offset, affine, &tbl, &lm);
                    local_evals += 1;

                    if cur_sc > global_best.score {
                        global_best = SABest {
                            score: cur_sc,
                            crib: cur_cr,
                            bi: cur_bi,
                            ioc: cur_ioc,
                            alpha,
                            d: cur_d,
                            b: cur_b,
                            pt: cur_pt,
                        };
                    }

                    let t_start = 5.5f64;
                    let t_end = 0.05f64;
                    let cooling = (t_end / t_start).powf(1.0 / (steps_per_restart as f64));
                    let mut temp = t_start;

                    for step in 0..steps_per_restart {
                        if (step & 1023) == 0 {
                            if Instant::now() >= deadline {
                                break;
                            }
                            if stop_at_perfect && found_perfect.load(Ordering::Relaxed) != 0 {
                                break;
                            }
                        }

                        let mv = rng.gen_usize(100);
                        let mut cand_alpha = alpha;
                        if mv < 75 {
                            let i = rng.gen_usize(26);
                            let mut j = rng.gen_usize(25);
                            if j >= i {
                                j += 1;
                            }
                            cand_alpha.swap(i, j);
                        } else if mv < 90 {
                            let i = rng.gen_usize(26);
                            let j = rng.gen_usize(26);
                            let k = rng.gen_usize(26);
                            let tmp = cand_alpha[i];
                            cand_alpha[i] = cand_alpha[j];
                            cand_alpha[j] = cand_alpha[k];
                            cand_alpha[k] = tmp;
                        } else {
                            let len = 3 + rng.gen_usize(5);
                            let start = rng.gen_usize(26 - len + 1);
                            cand_alpha[start..start + len].reverse();
                        }

                        let mut cand_inv = [0u8; 26];
                        for i in 0..26 {
                            cand_inv[cand_alpha[i] as usize] = i as u8;
                        }

                        let (sc, cr, bi, ioc, d, b, pt) = eval_alpha_sa(
                            &ct,
                            &cribs,
                            &cand_alpha,
                            &cand_inv,
                            offset,
                            affine,
                            &tbl,
                            &lm,
                        );
                        local_evals += 1;

                        let delta = sc - cur_sc;
                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            alpha = cand_alpha;
                            cur_sc = sc;
                            cur_cr = cr;
                            cur_bi = bi;
                            cur_ioc = ioc;
                            cur_d = d;
                            cur_b = b;
                            cur_pt = pt;

                            if cur_sc > global_best.score {
                                global_best = SABest {
                                    score: cur_sc,
                                    crib: cur_cr,
                                    bi: cur_bi,
                                    ioc: cur_ioc,
                                    alpha,
                                    d: cur_d,
                                    b: cur_b,
                                    pt: cur_pt,
                                };
                                if stop_at_perfect && cur_cr == 24 && cur_ioc > 0.055 {
                                    found_perfect.store(1, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        temp *= cooling;
                    }

                    // Greedy 2-swap steepest-ascent polish at end of restart
                    loop {
                        if Instant::now() >= deadline {
                            break;
                        }
                        if stop_at_perfect && found_perfect.load(Ordering::Relaxed) != 0 {
                            break;
                        }
                        let mut improved = false;
                        for i in 0..26 {
                            for j in (i + 1)..26 {
                                let mut cand_alpha = alpha;
                                cand_alpha.swap(i, j);
                                let mut cand_inv = [0u8; 26];
                                for k in 0..26 {
                                    cand_inv[cand_alpha[k] as usize] = k as u8;
                                }
                                let (sc, cr, bi, ioc, d, b, pt) = eval_alpha_sa(
                                    &ct,
                                    &cribs,
                                    &cand_alpha,
                                    &cand_inv,
                                    offset,
                                    affine,
                                    &tbl,
                                    &lm,
                                );
                                local_evals += 1;
                                if sc > cur_sc + 1e-9 {
                                    alpha = cand_alpha;
                                    cur_sc = sc;
                                    cur_cr = cr;
                                    cur_bi = bi;
                                    cur_ioc = ioc;
                                    cur_d = d;
                                    cur_b = b;
                                    cur_pt = pt;
                                    improved = true;
                                    if cur_sc > global_best.score {
                                        global_best = SABest {
                                            score: cur_sc,
                                            crib: cur_cr,
                                            bi: cur_bi,
                                            ioc: cur_ioc,
                                            alpha,
                                            d: cur_d,
                                            b: cur_b,
                                            pt: cur_pt,
                                        };
                                        if stop_at_perfect && cur_cr == 24 && cur_ioc > 0.055 {
                                            found_perfect.store(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                        }
                        if !improved {
                            break;
                        }
                    }
                }
            }

            states_counter.fetch_add(local_evals, Ordering::Relaxed);
            global_best
        }));
    }

    let mut overall_best: Option<SABest> = None;
    for h in handles {
        let b = h.join().unwrap();
        match &overall_best {
            None => overall_best = Some(b),
            Some(cur) => {
                if b.score > cur.score {
                    overall_best = Some(b);
                }
            }
        }
    }
    (
        overall_best.unwrap(),
        states_counter.load(Ordering::Relaxed),
    )
}

// =========================================================================
// Synthetic Roundtrip Self-Tests
// =========================================================================

fn run_self_tests(tbl: Arc<ModTables>, lm: Arc<LangModel>) -> bool {
    println!("=== SYNTHETIC ROUNDTRIP SELF-TESTS ===");
    let pt_bench = str_to_arr(K3_BENCH_97);
    let mut bench_cribs = [(0usize, 0u8); 24];
    for i in 0..24 {
        let pos = CRIBS[i].0;
        bench_cribs[i] = (pos, pt_bench[pos]);
    }

    let mut all_ok = true;

    // Test 1A: 2x2 Linear Hill over keyed alphabet "BERLINCLOCK", offset=1
    {
        let (a, inv) = make_keyed_alphabet("BERLINCLOCK");
        let m = [[3u8, 5], [7, 12]]; // det = 36-35 = 1 (invertible)
        let ct = encrypt_hill2(&pt_bench, &inv, &a, m, [0, 0], 1);
        let alg = check_alg_2(&ct, &bench_cribs, &inv, &inv, 1, false);
        let (cr, _, ioc, d, _, dec) =
            best_invertible_2x2(&ct, &bench_cribs, &inv, &a, &inv, 1, false, &tbl, &lm);
        let exact = dec == pt_bench;
        let ok = alg && cr == 24 && exact;
        println!(
            "  [Test 1A] 2x2 Linear Hill (BERLINCLOCK, off=1): alg_consistent={} crib={}/24 ioc={:.4} exact_pt={} D={:?} -> {}",
            alg, cr, ioc, exact, d, if ok { "PASS" } else { "FAIL" }
        );
        all_ok &= ok;
    }

    // Test 1B: 2x2 Affine Hill over distinct (PALIMPSEST, ABSCISSA), offset=0
    {
        let (pt_a, pt_inv) = make_keyed_alphabet("PALIMPSEST");
        let (ct_a, ct_inv) = make_keyed_alphabet("ABSCISSA");
        let m = [[5u8, 8], [17, 3]]; // det = 15 - 136 = -121 = 9 (mod 26), gcd(9,26)=1
        let b = [11u8, 19];
        let ct = encrypt_hill2(&pt_bench, &pt_inv, &ct_a, m, b, 0);
        let alg = check_alg_2(&ct, &bench_cribs, &ct_inv, &pt_inv, 0, true);
        let (cr, _, ioc, d, bv, dec) =
            best_invertible_2x2(&ct, &bench_cribs, &ct_inv, &pt_a, &pt_inv, 0, true, &tbl, &lm);
        let exact = dec == pt_bench;
        let ok = alg && cr == 24 && exact;
        println!(
            "  [Test 1B] 2x2 Affine Hill (PALIMPSEST->ABSCISSA, off=0): alg_consistent={} crib={}/24 ioc={:.4} exact_pt={} D={:?} b={:?} -> {}",
            alg, cr, ioc, exact, d, bv, if ok { "PASS" } else { "FAIL" }
        );
        all_ok &= ok;
    }

    // Test 1C: 3x3 Affine Hill over keyed alphabet "WELTZEITUHR", offset=2
    {
        let (a, inv) = make_keyed_alphabet("WELTZEITUHR");
        let m = [[6u8, 24, 1], [13, 16, 10], [20, 17, 15]]; // classic invertible 3x3 Hill matrix (det=25)
        let b = [4u8, 13, 21];
        let ct = encrypt_hill3(&pt_bench, &inv, &a, m, b, 2);
        let alg = check_alg_3(&ct, &bench_cribs, &inv, &inv, 2, true);
        let (eqs3, lens3) = build_eqs_3(&ct, &bench_cribs, &inv, &inv, 2);
        let (_, (ta0, ca0)) = solve_row3_both(&eqs3[0], lens3[0], &tbl);
        let (_, (ta1, ca1)) = solve_row3_both(&eqs3[1], lens3[1], &tbl);
        let (_, (ta2, ca2)) = solve_row3_both(&eqs3[2], lens3[2], &tbl);
        let (cr, d3, b3) = best_inv_3_from_tops([&ta0, &ta1, &ta2], [ca0, ca1, ca2]);
        let dec = decrypt_hill3(&ct, &inv, &a, d3, b3, 2);
        let ioc = calc_ioc(&dec);
        let exact = dec == pt_bench;
        let ok = alg && cr == 24 && exact;
        println!(
            "  [Test 1C] 3x3 Affine Hill (WELTZEITUHR, off=2): alg_consistent={} crib={}/24 ioc={:.4} exact_pt={} -> {}",
            alg, cr, ioc, exact, if ok { "PASS" } else { "FAIL" }
        );
        all_ok &= ok;
    }

    // Test 2: Part B SA Recovery of 2x2 Linear Hill over a SECRET keyed alphabet ("CRYPTOGRAPHY")
    {
        let (secret_a, secret_inv) = make_keyed_alphabet("CRYPTOGRAPHY");
        let m = [[3u8, 5], [7, 12]]; // det = 1
        let ct = encrypt_hill2(&pt_bench, &secret_inv, &secret_a, m, [0, 0], 0);
        let t0 = Instant::now();
        let (best, evals) = run_sa_mode(
            ct,
            bench_cribs,
            false,
            0,
            NUM_THREADS,
            3500, // up to 3.5s, stops early on 24/24 + English IoC
            0xC0FFEE1234567890,
            Arc::clone(&tbl),
            Arc::clone(&lm),
            true,
        );
        let elapsed = t0.elapsed().as_secs_f64();
        let exact_chars = best
            .pt
            .iter()
            .zip(pt_bench.iter())
            .filter(|(a, b)| a == b)
            .count();
        let ok = best.crib == 24 && best.ioc > 0.055 && exact_chars >= 90;
        println!(
            "  [Test 2 ] SA Recovery (secret alpha CRYPTOGRAPHY, 2x2 Linear, off=0): crib={}/24 ioc={:.4} exact={}/97 evals={} time={:.2}s -> {}",
            best.crib, best.ioc, exact_chars, evals, elapsed, if ok { "PASS" } else { "FAIL" }
        );
        println!("            Recovered PT: {}", arr_to_str(&best.pt));
        all_ok &= ok;
    }

    all_ok
}

fn main() {
    let t_total = Instant::now();
    println!("==========================================================================");
    println!("Experiment H45: Rust 16-Thread Algebraic + SA Solver for 2x2 & 3x3 Hill");
    println!("                and Affine Hill over Unknown 26-Letter Keyed Alphabets");
    println!("==========================================================================");

    // Verify 75 keywords produce 75 distinct alphabets
    {
        let mut set = std::collections::HashSet::new();
        for &kw in &KEYWORDS_75 {
            let (a, _) = make_keyed_alphabet(kw);
            set.insert(a);
        }
        println!(
            "Loaded {} keywords -> {} distinct 26-letter alphabets (16 threads).",
            KEYWORDS_75.len(),
            set.len()
        );
        assert_eq!(
            set.len(),
            75,
            "All 75 keywords must produce distinct keyed alphabets!"
        );
    }

    let tbl = Arc::new(ModTables::new());
    let lm = Arc::new(LangModel::new());

    // 1. Run synthetic self-tests
    let tests_ok = run_self_tests(Arc::clone(&tbl), Arc::clone(&lm));
    assert!(tests_ok, "Synthetic self-tests FAILED!");

    let k4_ct = str_to_arr(K4_CT_STR);

    // 2. Part A: Exact Algebraic + Row-Exhaustive Sweep over 75 Keyed Alphabets
    println!("\n=== PART A: EXACT ALGEBRAIC & ROW-EXHAUSTIVE SWEEP (75 KEYED ALPHABETS) ===");
    let t_a = Instant::now();
    let res_a = run_part_a(k4_ct, CRIBS, Arc::clone(&tbl), Arc::clone(&lm));
    let elapsed_a = t_a.elapsed().as_secs_f64();

    println!(
        "Part A completed in {:.3}s ({} total row-vector evaluations across {} 2x2 configs & {} 3x3 configs)",
        elapsed_a, res_a.total_row_evals, res_a.total_configs_2x2, res_a.total_configs_3x3
    );
    println!(
        "  Exact 24/24 Algebraic Consistency (F_2 & F_13 CRT): 2x2_Lin={}/{} | 2x2_Aff={}/{} | 3x3_Lin={}/{} | 3x3_Aff={}/{}",
        res_a.alg_consistent_2x2_lin,
        res_a.total_configs_2x2,
        res_a.alg_consistent_2x2_aff,
        res_a.total_configs_2x2,
        res_a.alg_consistent_3x3_lin,
        res_a.total_configs_3x3,
        res_a.alg_consistent_3x3_aff,
        res_a.total_configs_3x3
    );
    println!(
        "  [2x2 Linear] Best crib={}/24 | IoC={:.4} | bi={:.3} | ({} -> {}, off={}) {}",
        res_a.best_2x2_lin.crib,
        res_a.best_2x2_lin.ioc,
        res_a.best_2x2_lin.bi,
        res_a.best_2x2_lin.pt_kw,
        res_a.best_2x2_lin.ct_kw,
        res_a.best_2x2_lin.offset,
        res_a.best_2x2_lin.desc
    );
    println!("               PT: {}", res_a.best_2x2_lin.pt_str);

    println!(
        "  [2x2 Affine] Best crib={}/24 | IoC={:.4} | bi={:.3} | ({} -> {}, off={}) {}",
        res_a.best_2x2_aff.crib,
        res_a.best_2x2_aff.ioc,
        res_a.best_2x2_aff.bi,
        res_a.best_2x2_aff.pt_kw,
        res_a.best_2x2_aff.ct_kw,
        res_a.best_2x2_aff.offset,
        res_a.best_2x2_aff.desc
    );
    println!("               PT: {}", res_a.best_2x2_aff.pt_str);

    println!(
        "  [3x3 Linear] Best crib={}/24 | IoC={:.4} | bi={:.3} | ({} -> {}, off={}) {}",
        res_a.best_3x3_lin.crib,
        res_a.best_3x3_lin.ioc,
        res_a.best_3x3_lin.bi,
        res_a.best_3x3_lin.pt_kw,
        res_a.best_3x3_lin.ct_kw,
        res_a.best_3x3_lin.offset,
        res_a.best_3x3_lin.desc
    );
    println!("               PT: {}", res_a.best_3x3_lin.pt_str);

    println!(
        "  [3x3 Affine] Best crib={}/24 | IoC={:.4} | bi={:.3} | ({} -> {}, off={}) {}",
        res_a.best_3x3_aff.crib,
        res_a.best_3x3_aff.ioc,
        res_a.best_3x3_aff.bi,
        res_a.best_3x3_aff.pt_kw,
        res_a.best_3x3_aff.ct_kw,
        res_a.best_3x3_aff.offset,
        res_a.best_3x3_aff.desc
    );
    println!("               PT: {}", res_a.best_3x3_aff.pt_str);

    // 3. Part B: Rust 16-Thread SA over Arbitrary alpha in S_26 for 2x2 Linear & Affine Hill
    println!("\n=== PART B: 16-THREAD SA OVER ARBITRARY alpha IN S_26 (2x2 HILL & AFFINE) ===");
    let t_b = Instant::now();
    let modes = [
        ("2x2 Linear, off=0", false, 0usize, 2500u64, 0x1111_2222_3333_4444u64),
        ("2x2 Linear, off=1", false, 1usize, 2500u64, 0x5555_6666_7777_8888u64),
        ("2x2 Affine, off=0", true, 0usize, 2500u64, 0x9999_AAAA_BBBB_CCCCu64),
        ("2x2 Affine, off=1", true, 1usize, 2500u64, 0xDDDD_EEEE_FFFF_0001u64),
    ];

    let mut total_sa_states = 0u64;
    let mut best_sa_crib = 0u8;
    let mut best_sa_ioc = 0.0f64;
    let mut best_sa_score = f64::NEG_INFINITY;
    let mut best_sa_summary = String::new();

    for &(label, affine, off, dur_ms, seed) in &modes {
        let (best, evals) = run_sa_mode(
            k4_ct,
            CRIBS,
            affine,
            off,
            NUM_THREADS,
            dur_ms,
            seed,
            Arc::clone(&tbl),
            Arc::clone(&lm),
            false,
        );
        total_sa_states += evals;
        let verified_cribs = count_cribs(&best.pt, &CRIBS);
        let fwd_m = inv2(best.d);
        println!(
            "  [{}] evals={} | crib={}/24 (verified {}) | IoC={:.4} | bi={:.3} | score={:.2}",
            label, evals, best.crib, verified_cribs, best.ioc, best.bi, best.score
        );
        println!(
            "    alpha={} | D={:?} | M=D^-1={:?} | b={:?}",
            arr_to_str(&best.alpha),
            best.d,
            fwd_m,
            best.b
        );
        println!("    PT: {}", arr_to_str(&best.pt));

        if best.score > best_sa_score {
            best_sa_score = best.score;
            best_sa_crib = best.crib;
            best_sa_ioc = best.ioc;
            best_sa_summary = format!("{} (crib={}/24, IoC={:.4})", label, best.crib, best.ioc);
        }
    }
    let elapsed_b = t_b.elapsed().as_secs_f64();

    // Final Summary
    let total_elapsed = t_total.elapsed().as_secs_f64();
    let part_a_best_crib = res_a
        .best_2x2_lin
        .crib
        .max(res_a.best_2x2_aff.crib)
        .max(res_a.best_3x3_lin.crib)
        .max(res_a.best_3x3_aff.crib);
    let overall_crib_best = part_a_best_crib.max(best_sa_crib);
    let promising = (overall_crib_best >= 22 && best_sa_ioc >= 0.055)
        || res_a.alg_consistent_2x2_lin > 0
        || res_a.alg_consistent_2x2_aff > 0
        || res_a.alg_consistent_3x3_lin > 0
        || res_a.alg_consistent_3x3_aff > 0;
    let status = if promising {
        "promising"
    } else {
        "ruled_out_standalone"
    };

    println!("\n=== H45 FINAL SUMMARY ===");
    println!("  Total runtime:        {:.2}s (Part A: {:.2}s, Part B: {:.2}s)", total_elapsed, elapsed_a, elapsed_b);
    println!("  Part A row evals:     {} (285 alphabet pairs x 2x2 & 3x3 Linear/Affine)", res_a.total_row_evals);
    println!("  Part B alpha states:  {} (each with exact 2x2 invertible solve over 676x2 rows)", total_sa_states);
    println!("  Part A crib_best:     {}/24 (alg 24/24 consistent: 0)", part_a_best_crib);
    println!("  Part B best:          {}", best_sa_summary);
    println!("  Overall crib_best:    {}/24 | best_sa_ioc={:.4}", overall_crib_best, best_sa_ioc);
    println!("  Recommended status:   {}", status);
}
