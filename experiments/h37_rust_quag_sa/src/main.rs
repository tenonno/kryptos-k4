use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_CRIBS: usize = 24;

const K4_CT_STR: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

// 0-indexed crib positions: 21..=33 = EASTNORTHEAST, 63..=73 = BERLINCLOCK
const CRIB_POS: [usize; NUM_CRIBS] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
];
const CRIB_BYTES: &[u8; NUM_CRIBS] = b"EASTNORTHEASTBERLINCLOCK";

// Standard English letter frequencies (%)
const ENGLISH_FREQ: [f64; 26] = [
    8.167, 1.492, 2.782, 4.253, 12.702,
    2.228, 2.015, 6.094, 6.966, 0.153,
    0.772, 4.025, 2.406, 6.749, 7.507,
    1.929, 0.095, 5.987, 6.327, 9.056,
    2.758, 0.978, 2.360, 0.150, 1.974,
    0.074,
];

// Top English bigrams (letter pair, frequency per 10,000 bigrams)
const TOP_BIGRAMS: &[(&[u8; 2], f64)] = &[
    (b"TH", 356.0), (b"HE", 307.0), (b"IN", 243.0), (b"ER", 205.0), (b"AN", 199.0),
    (b"RE", 185.0), (b"ON", 176.0), (b"AT", 149.0), (b"EN", 145.0), (b"ND", 135.0),
    (b"TI", 134.0), (b"ES", 134.0), (b"OR", 128.0), (b"TE", 120.0), (b"OF", 117.0),
    (b"ED", 117.0), (b"IS", 113.0), (b"IT", 112.0), (b"AL", 109.0), (b"AR", 107.0),
    (b"ST", 105.0), (b"TO", 104.0), (b"NT", 104.0), (b"NG", 95.0),  (b"SE", 93.0),
    (b"HA", 93.0),  (b"AS", 87.0),  (b"OU", 87.0),  (b"IO", 83.0),  (b"LE", 83.0),
    (b"VE", 83.0),  (b"CO", 79.0),  (b"ME", 79.0),  (b"DE", 76.0),  (b"HI", 76.0),
    (b"RI", 73.0),  (b"RO", 73.0),  (b"IC", 70.0),  (b"NE", 69.0),  (b"EA", 69.0),
    (b"RA", 69.0),  (b"CE", 65.0),  (b"LI", 62.0),  (b"CH", 60.0),  (b"LL", 58.0),
    (b"BE", 58.0),  (b"MA", 57.0),  (b"SI", 55.0),  (b"OM", 55.0),  (b"UR", 54.0),
    (b"CA", 54.0),  (b"EL", 53.0),  (b"TA", 53.0),  (b"LA", 53.0),  (b"NS", 51.0),
    (b"DI", 50.0),  (b"FO", 49.0),  (b"HO", 48.0),  (b"PE", 48.0),  (b"EC", 48.0),
    (b"PR", 47.0),  (b"NO", 46.0),  (b"CT", 46.0),  (b"US", 45.0),  (b"AC", 45.0),
    (b"OT", 44.0),  (b"IL", 43.0),  (b"TR", 43.0),  (b"LY", 43.0),  (b"NC", 42.0),
    (b"ET", 41.0),  (b"UT", 40.0),  (b"SS", 40.0),  (b"SO", 40.0),  (b"RS", 40.0),
    (b"UN", 39.0),  (b"LO", 39.0),  (b"WA", 38.0),  (b"GE", 38.0),  (b"IE", 38.0),
    (b"WH", 38.0),  (b"EE", 38.0),  (b"WI", 37.0),  (b"EM", 37.0),  (b"AD", 37.0),
    (b"OL", 36.0),  (b"RT", 36.0),  (b"PO", 36.0),  (b"WE", 36.0),  (b"NA", 35.0),
    (b"UL", 35.0),  (b"NI", 34.0),  (b"TS", 34.0),  (b"MO", 34.0),  (b"OW", 33.0),
    (b"PA", 32.0),  (b"IM", 32.0),  (b"MI", 32.0),  (b"AI", 32.0),  (b"SH", 32.0),
    (b"IR", 31.0),  (b"SU", 31.0),  (b"ID", 30.0),  (b"OS", 29.0),  (b"IV", 29.0),
    (b"IA", 29.0),  (b"AM", 28.0),  (b"FI", 28.0),  (b"CI", 28.0),  (b"VI", 27.0),
    (b"PL", 26.0),  (b"IG", 26.0),  (b"TU", 26.0),  (b"EV", 25.0),  (b"LD", 25.0),
    (b"RY", 25.0),  (b"MP", 24.0),  (b"FE", 24.0),  (b"BL", 23.0),  (b"AB", 23.0),
    (b"GH", 23.0),  (b"TY", 23.0),  (b"OP", 22.0),  (b"WO", 22.0),  (b"SA", 22.0),
    (b"AY", 22.0),  (b"EX", 21.0),  (b"KE", 21.0),  (b"FR", 21.0),  (b"OO", 21.0),
    (b"AV", 21.0),  (b"AG", 20.0),  (b"IF", 20.0),  (b"AP", 20.0),  (b"GR", 20.0),
    (b"OD", 20.0),  (b"BO", 20.0),  (b"SP", 19.0),  (b"RD", 19.0),  (b"DO", 19.0),
    (b"UC", 19.0),  (b"BU", 18.0),  (b"EI", 18.0),  (b"OV", 18.0),  (b"BY", 18.0),
    (b"RM", 18.0),  (b"EP", 17.0),  (b"TT", 17.0),  (b"OC", 17.0),  (b"FA", 16.0),
    (b"EF", 16.0),  (b"CU", 16.0),  (b"RN", 16.0),  (b"SC", 16.0),  (b"GI", 15.0),
    (b"DA", 15.0),  (b"LP", 15.0),  (b"CR", 15.0),  (b"UG", 15.0),  (b"RR", 14.0),
    (b"EG", 14.0),  (b"AU", 14.0),  (b"CK", 14.0),  (b"QU", 14.0),  (b"CL", 14.0),
    (b"RL", 13.0),  (b"DR", 13.0),  (b"UP", 13.0),  (b"EY", 13.0),  (b"YE", 13.0),
    (b"AK", 12.0),  (b"MY", 12.0),  (b"GO", 12.0),  (b"BR", 12.0),  (b"GA", 12.0),
    (b"AW", 11.0),  (b"OB", 11.0),  (b"TW", 11.0),  (b"KN", 11.0),  (b"NU", 10.0),
];

struct Scorer {
    mono: [f32; 26],
    bigram: [[f32; 26]; 26],
}

impl Scorer {
    fn new() -> Self {
        let mut mono = [0.0f32; 26];
        let mut total_m = 0.0f64;
        for &f in &ENGLISH_FREQ {
            total_m += f;
        }
        let mut p_mono = [0.0f64; 26];
        for i in 0..26 {
            p_mono[i] = ENGLISH_FREQ[i] / total_m;
            mono[i] = (p_mono[i].ln()) as f32;
        }

        // Smooth bigram probability matrix
        let mut raw = [[0.0f64; 26]; 26];
        for a in 0..26 {
            for b in 0..26 {
                // Background scaled to ~20% of total mass
                raw[a][b] = 2000.0 * p_mono[a] * p_mono[b] + 0.08;
            }
        }
        for &(pair, weight) in TOP_BIGRAMS {
            let a = (pair[0] - b'A') as usize;
            let b = (pair[1] - b'A') as usize;
            raw[a][b] = weight.max(raw[a][b]);
        }
        // Penalize Q not followed by U
        let q = (b'Q' - b'A') as usize;
        let u = (b'U' - b'A') as usize;
        for b in 0..26 {
            if b != u {
                raw[q][b] = 0.02;
            }
        }

        let mut total_b = 0.0f64;
        for a in 0..26 {
            for b in 0..26 {
                total_b += raw[a][b];
            }
        }
        let mut bigram = [[0.0f32; 26]; 26];
        for a in 0..26 {
            for b in 0..26 {
                bigram[a][b] = ((raw[a][b] / total_b).ln()) as f32;
            }
        }
        Scorer { mono, bigram }
    }

    #[inline(always)]
    fn eval_text(&self, pt: &[u8], start: usize) -> (f32, f32, f32) {
        let len = pt.len() - start;
        let mut counts = [0u16; 26];
        let mut mono_sum = 0.0f32;
        let mut bi_sum = 0.0f32;
        let mut prev = pt[start] as usize;
        counts[prev] += 1;
        mono_sum += self.mono[prev];
        for i in (start + 1)..pt.len() {
            let cur = pt[i] as usize;
            counts[cur] += 1;
            mono_sum += self.mono[cur];
            bi_sum += self.bigram[prev][cur];
            prev = cur;
        }
        let mut ic_num = 0u32;
        for &c in &counts {
            let c32 = c as u32;
            ic_num += c32 * c32.saturating_sub(1);
        }
        let ioc = (ic_num as f32) / ((len * (len - 1)) as f32);
        let mono_avg = mono_sum / (len as f32);
        let bi_avg = bi_sum / ((len - 1) as f32);
        (mono_avg, bi_avg, ioc)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Vig = 0,
    Beau = 1,
    Var = 2,
}

impl Mode {
    const ALL: [Mode; 3] = [Mode::Vig, Mode::Beau, Mode::Var];
    fn name(self) -> &'static str {
        match self {
            Mode::Vig => "Vig",
            Mode::Beau => "Beau",
            Mode::Var => "Var",
        }
    }
}

#[derive(Clone, Copy)]
struct Alpha {
    chr: [u8; 26], // pos -> std letter (0..25)
    idx: [u8; 26], // std letter -> pos (0..25)
}

impl Alpha {
    fn from_bytes(b: &[u8; 26]) -> Self {
        let mut chr = [0u8; 26];
        let mut idx = [0u8; 26];
        for i in 0..26 {
            let c = b[i] - b'A';
            chr[i] = c;
            idx[c as usize] = i as u8;
        }
        Alpha { chr, idx }
    }

    fn random(rng: &mut Rng) -> Self {
        let mut chr = [0u8; 26];
        for i in 0..26 {
            chr[i] = i as u8;
        }
        for i in (1..26).rev() {
            let j = rng.gen_usize(i + 1);
            chr.swap(i, j);
        }
        let mut idx = [0u8; 26];
        for i in 0..26 {
            idx[chr[i] as usize] = i as u8;
        }
        Alpha { chr, idx }
    }

    #[inline(always)]
    fn swap_pos(&mut self, a: usize, b: usize) {
        let ca = self.chr[a];
        let cb = self.chr[b];
        self.chr[a] = cb;
        self.chr[b] = ca;
        self.idx[ca as usize] = b as u8;
        self.idx[cb as usize] = a as u8;
    }

    fn to_string(&self) -> String {
        let mut s = String::with_capacity(26);
        for &c in &self.chr {
            s.push((c + b'A') as char);
        }
        s
    }
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed })
    }
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline(always)]
    fn gen_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    #[inline(always)]
    fn gen_f32(&mut self) -> f32 {
        // 24-bit precision in [0, 1)
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
}

#[inline(always)]
fn add26(a: u8, b: u8) -> u8 {
    let s = a + b;
    if s >= 26 { s - 26 } else { s }
}

#[inline(always)]
fn sub26(a: u8, b: u8) -> u8 {
    if a >= b { a - b } else { a + 26 - b }
}

#[inline(always)]
fn enc_idx(mode: Mode, p: u8, k: u8) -> u8 {
    match mode {
        Mode::Vig => add26(p, k),
        Mode::Beau => sub26(k, p),
        Mode::Var => sub26(p, k),
    }
}

// Composite objective function weights
const W_CRIB: f32 = 5.0;
const W_MONO: f32 = 10.0;
const W_BIGRAM: f32 = 24.0;
const W_IOC: f32 = 200.0;

#[inline(always)]
fn composite_score(cribs: u8, mono: f32, bi: f32, ioc: f32) -> f32 {
    W_CRIB * (cribs as f32) + W_MONO * mono + W_BIGRAM * bi + W_IOC * ioc
}

#[derive(Clone, Copy)]
struct EvalResult {
    score: f32,
    cribs: u8,
    ioc: f32,
    mono: f32,
    bi: f32,
}

#[derive(Clone)]
struct Candidate {
    family: &'static str,
    desc: String,
    score: f32,
    cribs: u8,
    ioc: f32,
    mono: f32,
    bi: f32,
    alpha_pt: String,
    alpha_ct: String,
    plaintext: String,
}

fn pt_to_string(pt: &[u8; N], start: usize) -> String {
    let mut s = String::with_capacity(N);
    for i in 0..N {
        if i < start {
            s.push('.');
        } else {
            s.push((pt[i] + b'A') as char);
        }
    }
    s
}

#[derive(Clone, Copy)]
enum TaskSpec {
    PtAutokey { q4: bool, mode: Mode, lag: usize },
    CtAutokey { q4: bool, mode: Mode, lag: usize },
    Progressive { q4: bool, mode: Mode, p: usize, delta: u8 },
    Cbc { q4: bool, mode: Mode, p: usize, lag: usize, sign: i8 },
}

impl TaskSpec {
    fn family_name(&self) -> &'static str {
        match *self {
            TaskSpec::PtAutokey { q4: false, .. } => "A1-Q3 PT-Autokey",
            TaskSpec::CtAutokey { q4: false, .. } => "A2-Q3 CT-Autokey",
            TaskSpec::Progressive { q4: false, .. } => "B-Q3 Progressive",
            TaskSpec::Cbc { q4: false, .. } => "C-Q3 Periodic+CBC",
            TaskSpec::PtAutokey { q4: true, .. } => "A1-Q4 PT-Autokey",
            TaskSpec::CtAutokey { q4: true, .. } => "A2-Q4 CT-Autokey",
            TaskSpec::Progressive { q4: true, .. } => "B-Q4 Progressive",
            TaskSpec::Cbc { q4: true, .. } => "C-Q4 Periodic+CBC",
        }
    }

    fn is_q4(&self) -> bool {
        match *self {
            TaskSpec::PtAutokey { q4, .. }
            | TaskSpec::CtAutokey { q4, .. }
            | TaskSpec::Progressive { q4, .. }
            | TaskSpec::Cbc { q4, .. } => q4,
        }
    }

    fn desc(&self) -> String {
        match *self {
            TaskSpec::PtAutokey { q4, mode, lag } => {
                format!("{} {} L={}", if q4 { "Q4" } else { "Q3" }, mode.name(), lag)
            }
            TaskSpec::CtAutokey { q4, mode, lag } => {
                format!("{} {} L={}", if q4 { "Q4" } else { "Q3" }, mode.name(), lag)
            }
            TaskSpec::Progressive { q4, mode, p, delta } => {
                format!("{} {} p={} d={}", if q4 { "Q4" } else { "Q3" }, mode.name(), p, delta)
            }
            TaskSpec::Cbc { q4, mode, p, lag, sign } => {
                format!("{} {} p={} L={} s={:+}", if q4 { "Q4" } else { "Q3" }, mode.name(), p, lag, sign)
            }
        }
    }
}

struct CribData {
    ct: [u8; N],
    crib_pt: [u8; NUM_CRIBS],
    // Map pos -> crib pt (255 if not a crib)
    crib_at: [u8; N],
}

impl CribData {
    fn new(ct: [u8; N]) -> Self {
        let mut crib_pt = [0u8; NUM_CRIBS];
        let mut crib_at = [255u8; N];
        for i in 0..NUM_CRIBS {
            let c = CRIB_BYTES[i] - b'A';
            crib_pt[i] = c;
            crib_at[CRIB_POS[i]] = c;
        }
        CribData { ct, crib_pt, crib_at }
    }
}

// =========================================================================
// Fast O(N) Optimal Evaluators for Each Family
// =========================================================================

fn eval_pt_autokey(
    data: &CribData,
    scorer: &Scorer,
    alpha_pt: &Alpha,
    alpha_ct: &Alpha,
    mode: Mode,
    lag: usize,
    out_pt: &mut [u8; N],
) -> EvalResult {
    // Step 1: Majority vote for indicator offset `off` from internal crib pairs
    let mut off_votes = [0u8; 26];
    let mut best_off = 0u8;
    let mut best_off_cnt = 0u8;
    for &pos in &CRIB_POS {
        if pos >= lag {
            let prev_c = data.crib_at[pos - lag];
            if prev_c != 255 {
                let pi = alpha_pt.idx[data.crib_at[pos] as usize];
                let pprev = alpha_pt.idx[prev_c as usize];
                let ci = alpha_ct.idx[data.ct[pos] as usize];
                let off = match mode {
                    Mode::Vig => sub26(sub26(ci, pi), pprev),
                    Mode::Beau => sub26(add26(ci, pi), pprev),
                    Mode::Var => sub26(sub26(pi, ci), pprev),
                };
                let c = off_votes[off as usize] + 1;
                off_votes[off as usize] = c;
                if c > best_off_cnt {
                    best_off_cnt = c;
                    best_off = off;
                }
            }
        }
    }

    // Step 2: Baseline decryption with primer = 0
    let mut base = [0u8; N];
    for i in 0..lag {
        let ci = alpha_ct.idx[data.ct[i] as usize];
        base[i] = match mode {
            Mode::Vig => ci,
            Mode::Beau => sub26(0, ci),
            Mode::Var => ci,
        };
    }
    match mode {
        Mode::Vig => {
            for i in lag..N {
                let ci = alpha_ct.idx[data.ct[i] as usize];
                base[i] = sub26(sub26(ci, best_off), base[i - lag]);
            }
        }
        Mode::Beau => {
            for i in lag..N {
                let ci = alpha_ct.idx[data.ct[i] as usize];
                base[i] = sub26(add26(base[i - lag], best_off), ci);
            }
        }
        Mode::Var => {
            for i in lag..N {
                let ci = alpha_ct.idx[data.ct[i] as usize];
                base[i] = add26(add26(ci, best_off), base[i - lag]);
            }
        }
    }

    // Step 3: Vote for optimal primer[r] per residue r in 0..lag
    // Since lag <= 12 and EASTNORTHEAST covers 13 consecutive positions, every residue has >= 1 crib!
    let mut primer = [0u8; 16];
    let mut votes = [[0u8; 26]; 12];
    let mut best_cnt = [0u8; 12];
    for ci_idx in 0..NUM_CRIBS {
        let pos = CRIB_POS[ci_idx];
        let r = pos % lag;
        let k = pos / lag;
        let pi = alpha_pt.idx[data.crib_pt[ci_idx] as usize];
        let v = match mode {
            Mode::Vig => {
                if (k & 1) == 0 {
                    sub26(base[pos], pi)
                } else {
                    sub26(pi, base[pos])
                }
            }
            Mode::Beau | Mode::Var => sub26(pi, base[pos]),
        };
        let cnt = votes[r][v as usize] + 1;
        votes[r][v as usize] = cnt;
        if cnt > best_cnt[r] {
            best_cnt[r] = cnt;
            primer[r] = v;
        }
    }
    let mut cribs = 0u8;
    for r in 0..lag {
        cribs += best_cnt[r];
    }

    // Step 4: Reconstruct full plaintext
    match mode {
        Mode::Vig => {
            for i in 0..N {
                let r = i % lag;
                let k = i / lag;
                let p = if (k & 1) == 0 {
                    sub26(base[i], primer[r])
                } else {
                    add26(base[i], primer[r])
                };
                out_pt[i] = alpha_pt.chr[p as usize];
            }
        }
        Mode::Beau | Mode::Var => {
            for i in 0..N {
                let r = i % lag;
                let p = add26(base[i], primer[r]);
                out_pt[i] = alpha_pt.chr[p as usize];
            }
        }
    }

    let (mono, bi, ioc) = scorer.eval_text(out_pt, 0);
    EvalResult {
        score: composite_score(cribs, mono, bi, ioc),
        cribs,
        ioc,
        mono,
        bi,
    }
}

fn eval_ct_autokey(
    data: &CribData,
    scorer: &Scorer,
    alpha_pt: &Alpha,
    alpha_ct: &Alpha,
    mode: Mode,
    lag: usize,
    out_pt: &mut [u8; N],
) -> EvalResult {
    let mut c_idx = [0u8; N];
    for i in 0..N {
        c_idx[i] = alpha_ct.idx[data.ct[i] as usize];
    }

    // All 24 cribs have pos >= 21 > lag (since lag <= 15)
    let mut votes = [0u8; 26];
    let mut best_off = 0u8;
    let mut best_cnt = 0u8;
    for ci_idx in 0..NUM_CRIBS {
        let pos = CRIB_POS[ci_idx];
        let ci = c_idx[pos];
        let cprev = c_idx[pos - lag];
        let pi = alpha_pt.idx[data.crib_pt[ci_idx] as usize];
        let off = match mode {
            Mode::Vig => sub26(sub26(ci, pi), cprev),
            Mode::Beau => sub26(add26(ci, pi), cprev),
            Mode::Var => sub26(sub26(pi, ci), cprev),
        };
        let cnt = votes[off as usize] + 1;
        votes[off as usize] = cnt;
        if cnt > best_cnt {
            best_cnt = cnt;
            best_off = off;
        }
    }

    match mode {
        Mode::Vig => {
            for i in lag..N {
                let p = sub26(sub26(c_idx[i], c_idx[i - lag]), best_off);
                out_pt[i] = alpha_pt.chr[p as usize];
            }
        }
        Mode::Beau => {
            for i in lag..N {
                let p = sub26(add26(c_idx[i - lag], best_off), c_idx[i]);
                out_pt[i] = alpha_pt.chr[p as usize];
            }
        }
        Mode::Var => {
            for i in lag..N {
                let p = add26(add26(c_idx[i], c_idx[i - lag]), best_off);
                out_pt[i] = alpha_pt.chr[p as usize];
            }
        }
    }

    let (mono, bi, ioc) = scorer.eval_text(out_pt, lag);
    EvalResult {
        score: composite_score(best_cnt, mono, bi, ioc),
        cribs: best_cnt,
        ioc,
        mono,
        bi,
    }
}

fn eval_progressive(
    data: &CribData,
    scorer: &Scorer,
    alpha_pt: &Alpha,
    alpha_ct: &Alpha,
    mode: Mode,
    p: usize,
    shift: &[u8; N],
    out_pt: &mut [u8; N],
) -> EvalResult {
    let mut c_idx = [0u8; N];
    for i in 0..N {
        c_idx[i] = alpha_ct.idx[data.ct[i] as usize];
    }

    let mut votes = [[0u8; 26]; 14];
    let mut best_cnt = [0u8; 14];
    let mut base_key = [0u8; 14];
    for ci_idx in 0..NUM_CRIBS {
        let pos = CRIB_POS[ci_idx];
        let r = pos % p;
        let ci = c_idx[pos];
        let pi = alpha_pt.idx[data.crib_pt[ci_idx] as usize];
        let sh = shift[pos];
        let bk = match mode {
            Mode::Vig => sub26(sub26(ci, pi), sh),
            Mode::Beau => sub26(add26(ci, pi), sh),
            Mode::Var => sub26(sub26(pi, ci), sh),
        };
        let cnt = votes[r][bk as usize] + 1;
        votes[r][bk as usize] = cnt;
        if cnt > best_cnt[r] {
            best_cnt[r] = cnt;
            base_key[r] = bk;
        }
    }

    let mut cribs = 0u8;
    for r in 0..p {
        cribs += best_cnt[r];
        if best_cnt[r] == 0 {
            // Only happens for p=14, r=6 (uncovered by cribs): pick best monogram key
            let mut best_bk = 0u8;
            let mut best_m = f32::NEG_INFINITY;
            for bk in 0..26u8 {
                let mut m = 0.0f32;
                let mut i = r;
                while i < N {
                    let k = add26(bk, shift[i]);
                    let pi = match mode {
                        Mode::Vig => sub26(c_idx[i], k),
                        Mode::Beau => sub26(k, c_idx[i]),
                        Mode::Var => add26(c_idx[i], k),
                    };
                    m += scorer.mono[alpha_pt.chr[pi as usize] as usize];
                    i += p;
                }
                if m > best_m {
                    best_m = m;
                    best_bk = bk;
                }
            }
            base_key[r] = best_bk;
        }
    }

    match mode {
        Mode::Vig => {
            for i in 0..N {
                let k = add26(base_key[i % p], shift[i]);
                let pi = sub26(c_idx[i], k);
                out_pt[i] = alpha_pt.chr[pi as usize];
            }
        }
        Mode::Beau => {
            for i in 0..N {
                let k = add26(base_key[i % p], shift[i]);
                let pi = sub26(k, c_idx[i]);
                out_pt[i] = alpha_pt.chr[pi as usize];
            }
        }
        Mode::Var => {
            for i in 0..N {
                let k = add26(base_key[i % p], shift[i]);
                let pi = add26(c_idx[i], k);
                out_pt[i] = alpha_pt.chr[pi as usize];
            }
        }
    }

    let (mono, bi, ioc) = scorer.eval_text(out_pt, 0);
    EvalResult {
        score: composite_score(cribs, mono, bi, ioc),
        cribs,
        ioc,
        mono,
        bi,
    }
}

fn eval_cbc(
    data: &CribData,
    scorer: &Scorer,
    alpha_pt: &Alpha,
    alpha_ct: &Alpha,
    mode: Mode,
    p: usize,
    lag: usize,
    sign: i8,
    out_pt: &mut [u8; N],
) -> EvalResult {
    let mut c_idx = [0u8; N];
    for i in 0..N {
        c_idx[i] = alpha_ct.idx[data.ct[i] as usize];
    }
    let mut c_eff = [0u8; N];
    if sign > 0 {
        for i in lag..N {
            c_eff[i] = sub26(c_idx[i], c_idx[i - lag]);
        }
    } else {
        for i in lag..N {
            c_eff[i] = add26(c_idx[i], c_idx[i - lag]);
        }
    }

    let mut votes = [[0u8; 26]; 10];
    let mut best_cnt = [0u8; 10];
    let mut key = [0u8; 10];
    for ci_idx in 0..NUM_CRIBS {
        let pos = CRIB_POS[ci_idx];
        let r = pos % p;
        let ce = c_eff[pos];
        let pi = alpha_pt.idx[data.crib_pt[ci_idx] as usize];
        let k = match mode {
            Mode::Vig => sub26(ce, pi),
            Mode::Beau => add26(ce, pi),
            Mode::Var => sub26(pi, ce),
        };
        let cnt = votes[r][k as usize] + 1;
        votes[r][k as usize] = cnt;
        if cnt > best_cnt[r] {
            best_cnt[r] = cnt;
            key[r] = k;
        }
    }
    let mut cribs = 0u8;
    for r in 0..p {
        cribs += best_cnt[r];
    }

    match mode {
        Mode::Vig => {
            for i in lag..N {
                let pi = sub26(c_eff[i], key[i % p]);
                out_pt[i] = alpha_pt.chr[pi as usize];
            }
        }
        Mode::Beau => {
            for i in lag..N {
                let pi = sub26(key[i % p], c_eff[i]);
                out_pt[i] = alpha_pt.chr[pi as usize];
            }
        }
        Mode::Var => {
            for i in lag..N {
                let pi = add26(c_eff[i], key[i % p]);
                out_pt[i] = alpha_pt.chr[pi as usize];
            }
        }
    }

    let (mono, bi, ioc) = scorer.eval_text(out_pt, lag);
    EvalResult {
        score: composite_score(cribs, mono, bi, ioc),
        cribs,
        ioc,
        mono,
        bi,
    }
}

fn eval_task(
    spec: TaskSpec,
    data: &CribData,
    scorer: &Scorer,
    alpha_pt: &Alpha,
    alpha_ct: &Alpha,
    shift: &[u8; N],
    out_pt: &mut [u8; N],
) -> (EvalResult, usize) {
    match spec {
        TaskSpec::PtAutokey { mode, lag, .. } => {
            (eval_pt_autokey(data, scorer, alpha_pt, alpha_ct, mode, lag, out_pt), 0)
        }
        TaskSpec::CtAutokey { mode, lag, .. } => {
            (eval_ct_autokey(data, scorer, alpha_pt, alpha_ct, mode, lag, out_pt), lag)
        }
        TaskSpec::Progressive { mode, p, .. } => {
            (eval_progressive(data, scorer, alpha_pt, alpha_ct, mode, p, shift, out_pt), 0)
        }
        TaskSpec::Cbc { mode, p, lag, sign, .. } => {
            (eval_cbc(data, scorer, alpha_pt, alpha_ct, mode, p, lag, sign, out_pt), lag)
        }
    }
}

// =========================================================================
// Simulated Annealing Runner
// =========================================================================

fn run_sa_for_task(
    spec: TaskSpec,
    data: &CribData,
    scorer: &Scorer,
    restarts: usize,
    steps_per_restart: usize,
    seed: u64,
    hits_out: &mut Vec<Candidate>,
) -> (Candidate, u64) {
    let mut rng = Rng::new(seed);
    let q4 = spec.is_q4();

    let mut shift = [0u8; N];
    if let TaskSpec::Progressive { p, delta, .. } = spec {
        for i in 0..N {
            shift[i] = (((i / p) * (delta as usize)) % 26) as u8;
        }
    }

    let mut pt_buf = [0u8; N];
    let mut best_cand: Option<Candidate> = None;
    let mut evals: u64 = 0;

    let t_start: f32 = 5.5;
    let t_end: f32 = 0.08;
    let block = 64usize;
    let num_blocks = (steps_per_restart / block).max(1);
    let decay = (t_end / t_start).powf(1.0 / (num_blocks as f32));

    let mut best_score = f32::NEG_INFINITY;
    let mut best_hit_score = f32::NEG_INFINITY;

    for r in 0..restarts {
        let mut a_pt = match r {
            0 => Alpha::from_bytes(KRYPTOS_ALPHA),
            1 => Alpha::from_bytes(STD_ALPHA),
            _ => Alpha::random(&mut rng),
        };
        let mut a_ct = if q4 {
            match r {
                0 => Alpha::from_bytes(STD_ALPHA),
                1 => Alpha::from_bytes(KRYPTOS_ALPHA),
                _ => Alpha::random(&mut rng),
            }
        } else {
            a_pt
        };

        let (mut cur, start_idx) = eval_task(spec, data, scorer, &a_pt, &a_ct, &shift, &mut pt_buf);
        evals += 1;

        if cur.score > best_score {
            best_score = cur.score;
            best_cand = Some(Candidate {
                family: spec.family_name(),
                desc: spec.desc(),
                score: cur.score,
                cribs: cur.cribs,
                ioc: cur.ioc,
                mono: cur.mono,
                bi: cur.bi,
                alpha_pt: a_pt.to_string(),
                alpha_ct: a_ct.to_string(),
                plaintext: pt_to_string(&pt_buf, start_idx),
            });
        }
        if cur.cribs >= 22 && cur.ioc >= 0.055 && cur.score > best_hit_score + 0.5 {
            best_hit_score = cur.score;
            hits_out.push(Candidate {
                family: spec.family_name(),
                desc: spec.desc(),
                score: cur.score,
                cribs: cur.cribs,
                ioc: cur.ioc,
                mono: cur.mono,
                bi: cur.bi,
                alpha_pt: a_pt.to_string(),
                alpha_ct: a_ct.to_string(),
                plaintext: pt_to_string(&pt_buf, start_idx),
            });
        }

        let mut temp = t_start;
        for _ in 0..num_blocks {
            for _ in 0..block {
                let i = rng.gen_usize(26);
                let mut j = rng.gen_usize(25);
                if j >= i {
                    j += 1;
                }
                let edit_ct = q4 && ((rng.next_u64() & 1) == 1);
                if edit_ct {
                    a_ct.swap_pos(i, j);
                } else {
                    a_pt.swap_pos(i, j);
                    if !q4 {
                        a_ct = a_pt;
                    }
                }

                let (nxt, _) = eval_task(spec, data, scorer, &a_pt, &a_ct, &shift, &mut pt_buf);
                evals += 1;
                let diff = nxt.score - cur.score;
                let accept = if diff >= 0.0 {
                    true
                } else if diff < -9.0 * temp {
                    false
                } else {
                    rng.gen_f32() < (diff / temp).exp()
                };

                if accept {
                    cur = nxt;
                    if cur.score > best_score {
                        best_score = cur.score;
                        best_cand = Some(Candidate {
                            family: spec.family_name(),
                            desc: spec.desc(),
                            score: cur.score,
                            cribs: cur.cribs,
                            ioc: cur.ioc,
                            mono: cur.mono,
                            bi: cur.bi,
                            alpha_pt: a_pt.to_string(),
                            alpha_ct: a_ct.to_string(),
                            plaintext: pt_to_string(&pt_buf, start_idx),
                        });
                    }
                    if cur.cribs >= 22 && cur.ioc >= 0.055 && cur.score > best_hit_score + 0.5 {
                        best_hit_score = cur.score;
                        hits_out.push(Candidate {
                            family: spec.family_name(),
                            desc: spec.desc(),
                            score: cur.score,
                            cribs: cur.cribs,
                            ioc: cur.ioc,
                            mono: cur.mono,
                            bi: cur.bi,
                            alpha_pt: a_pt.to_string(),
                            alpha_ct: a_ct.to_string(),
                            plaintext: pt_to_string(&pt_buf, start_idx),
                        });
                    }
                } else {
                    // Revert swap
                    if edit_ct {
                        a_ct.swap_pos(i, j);
                    } else {
                        a_pt.swap_pos(i, j);
                        if !q4 {
                            a_ct = a_pt;
                        }
                    }
                }
            }
            temp *= decay;
        }
    }

    (best_cand.unwrap(), evals)
}

// =========================================================================
// Synthetic Roundtrip & SA Recovery Self-Tests
// =========================================================================

fn encrypt_pt_autokey(
    pt: &[u8; N],
    a_pt: &Alpha,
    a_ct: &Alpha,
    mode: Mode,
    lag: usize,
    primer: &[u8],
    off: u8,
) -> [u8; N] {
    let mut ct = [0u8; N];
    for i in 0..N {
        let p = a_pt.idx[pt[i] as usize];
        let k = if i < lag {
            primer[i]
        } else {
            add26(a_pt.idx[pt[i - lag] as usize], off)
        };
        ct[i] = a_ct.chr[enc_idx(mode, p, k) as usize];
    }
    ct
}

fn encrypt_ct_autokey(
    pt: &[u8; N],
    a_pt: &Alpha,
    a_ct: &Alpha,
    mode: Mode,
    lag: usize,
    primer: &[u8],
    off: u8,
) -> [u8; N] {
    let mut ct = [0u8; N];
    for i in 0..N {
        let p = a_pt.idx[pt[i] as usize];
        let k = if i < lag {
            primer[i]
        } else {
            add26(a_ct.idx[ct[i - lag] as usize], off)
        };
        ct[i] = a_ct.chr[enc_idx(mode, p, k) as usize];
    }
    ct
}

fn encrypt_progressive(
    pt: &[u8; N],
    a_pt: &Alpha,
    a_ct: &Alpha,
    mode: Mode,
    p: usize,
    delta: u8,
    base_key: &[u8],
) -> [u8; N] {
    let mut ct = [0u8; N];
    for i in 0..N {
        let pi = a_pt.idx[pt[i] as usize];
        let sh = (((i / p) * (delta as usize)) % 26) as u8;
        let k = add26(base_key[i % p], sh);
        ct[i] = a_ct.chr[enc_idx(mode, pi, k) as usize];
    }
    ct
}

fn encrypt_cbc(
    pt: &[u8; N],
    a_pt: &Alpha,
    a_ct: &Alpha,
    mode: Mode,
    p: usize,
    lag: usize,
    sign: i8,
    key: &[u8],
    iv: &[u8],
) -> [u8; N] {
    let mut ct = [0u8; N];
    for i in 0..N {
        if i < lag {
            ct[i] = iv[i];
        } else {
            let pi = a_pt.idx[pt[i] as usize];
            let cprev = a_ct.idx[ct[i - lag] as usize];
            let fb = if sign > 0 { cprev } else { sub26(0, cprev) };
            let c = add26(enc_idx(mode, pi, key[i % p]), fb);
            ct[i] = a_ct.chr[c as usize];
        }
    }
    ct
}

fn run_self_tests(scorer: &Scorer) {
    println!("=== Synthetic Roundtrip & SA Recovery Self-Tests ===");
    // 97-char synthetic English plaintext with exact K4 cribs at 21..=33 and 63..=73
    let pt_str = "INTHEDARKOFTHEMORNINGEASTNORTHEASTTHEWINDWASBLOWINGACROSSTHEOLDBERLINCLOCKANDTHESTREETSWERECALMED";
    assert_eq!(pt_str.len(), N);
    let mut pt = [0u8; N];
    for (i, &b) in pt_str.as_bytes().iter().enumerate() {
        pt[i] = b - b'A';
    }
    // Verify cribs in synthetic PT
    for i in 0..NUM_CRIBS {
        assert_eq!(pt[CRIB_POS[i]], CRIB_BYTES[i] - b'A');
    }

    let mut rng = Rng::new(0xCAFEBABE12345678);
    let secret_a1 = Alpha::random(&mut rng);
    let secret_a2 = Alpha::random(&mut rng);
    let primer = [3u8, 17, 5, 22, 9, 14, 1, 11];
    let base_key = [4u8, 19, 8, 25, 2, 13];
    let iv = [7u8, 12, 20];

    // 1. Exact roundtrip checks (Q3 & Q4 for all 4 families)
    let mut out_pt = [0u8; N];

    // PT Autokey Q3 & Q4
    for &mode in &Mode::ALL {
        let ct = encrypt_pt_autokey(&pt, &secret_a1, &secret_a2, mode, 5, &primer, 11);
        let data = CribData::new(ct);
        let res = eval_pt_autokey(&data, scorer, &secret_a1, &secret_a2, mode, 5, &mut out_pt);
        assert_eq!(res.cribs, 24, "PT-Autokey roundtrip failed for {:?}", mode);
        assert_eq!(out_pt, pt, "PT-Autokey exact PT mismatch for {:?}", mode);
    }

    // CT Autokey Q3 & Q4
    for &mode in &Mode::ALL {
        let ct = encrypt_ct_autokey(&pt, &secret_a1, &secret_a2, mode, 7, &primer, 9);
        let data = CribData::new(ct);
        let res = eval_ct_autokey(&data, scorer, &secret_a1, &secret_a2, mode, 7, &mut out_pt);
        assert_eq!(res.cribs, 24, "CT-Autokey roundtrip failed for {:?}", mode);
        assert_eq!(&out_pt[7..], &pt[7..], "CT-Autokey exact PT mismatch for {:?}", mode);
    }

    // Progressive Key Q3 & Q4
    for &mode in &Mode::ALL {
        let ct = encrypt_progressive(&pt, &secret_a1, &secret_a2, mode, 6, 5, &base_key);
        let data = CribData::new(ct);
        let mut sh = [0u8; N];
        for i in 0..N {
            sh[i] = (((i / 6) * 5) % 26) as u8;
        }
        let res = eval_progressive(&data, scorer, &secret_a1, &secret_a2, mode, 6, &sh, &mut out_pt);
        assert_eq!(res.cribs, 24, "Progressive roundtrip failed for {:?}", mode);
        assert_eq!(out_pt, pt, "Progressive exact PT mismatch for {:?}", mode);
    }

    // Periodic + CT-Feedback CBC Q3 & Q4
    for &mode in &Mode::ALL {
        for &sign in &[1i8, -1i8] {
            let ct = encrypt_cbc(&pt, &secret_a1, &secret_a2, mode, 5, 3, sign, &base_key, &iv);
            let data = CribData::new(ct);
            let res = eval_cbc(&data, scorer, &secret_a1, &secret_a2, mode, 5, 3, sign, &mut out_pt);
            assert_eq!(res.cribs, 24, "CBC roundtrip failed for {:?} s={}", mode, sign);
            assert_eq!(&out_pt[3..], &pt[3..], "CBC exact PT mismatch for {:?} s={}", mode, sign);
        }
    }
    println!("  [PASS] All 15 exact Q3/Q4 encrypt->decrypt roundtrip tests (24/24 cribs, 100% PT match).");

    let (ref_mono, ref_bi, ref_ioc) = scorer.eval_text(&pt, 0);
    let ref_score = composite_score(24, ref_mono, ref_bi, ref_ioc);
    println!(
        "  [REF-ENG] True 97-char English benchmark -> cribs=24/24 IoC={:.4} mono={:.3} bi={:.3} score={:.2}",
        ref_ioc, ref_mono, ref_bi, ref_score
    );

    // 2. SA recovery self-test on unknown random Q3 alphabet for each family
    let tests: [(&str, [u8; N], TaskSpec); 4] = [
        (
            "Q3 PT-Autokey (Vig L=5)",
            encrypt_pt_autokey(&pt, &secret_a1, &secret_a1, Mode::Vig, 5, &primer, 7),
            TaskSpec::PtAutokey { q4: false, mode: Mode::Vig, lag: 5 },
        ),
        (
            "Q3 CT-Autokey (Beau L=7)",
            encrypt_ct_autokey(&pt, &secret_a1, &secret_a1, Mode::Beau, 7, &primer, 13),
            TaskSpec::CtAutokey { q4: false, mode: Mode::Beau, lag: 7 },
        ),
        (
            "Q3 Progressive (Var p=6 d=5)",
            encrypt_progressive(&pt, &secret_a1, &secret_a1, Mode::Var, 6, 5, &base_key),
            TaskSpec::Progressive { q4: false, mode: Mode::Var, p: 6, delta: 5 },
        ),
        (
            "Q3 Periodic+CBC (Vig p=5 L=3 s=+1)",
            encrypt_cbc(&pt, &secret_a1, &secret_a1, Mode::Vig, 5, 3, 1, &base_key, &iv),
            TaskSpec::Cbc { q4: false, mode: Mode::Vig, p: 5, lag: 3, sign: 1 },
        ),
    ];

    for (idx, (label, ct, spec)) in tests.iter().enumerate() {
        let data = CribData::new(*ct);
        let mut hits = Vec::new();
        let (cand, _) = run_sa_for_task(
            *spec,
            &data,
            scorer,
            8,
            60_000,
            0x1111_2222_3333_4444u64.wrapping_add(idx as u64 * 99991),
            &mut hits,
        );
        println!(
            "  [SA-TEST] {:35} -> cribs={:2}/24 IoC={:.4} bi={:.3} score={:.2} PT={}",
            label,
            cand.cribs,
            cand.ioc,
            cand.bi,
            cand.score,
            &cand.plaintext[..40]
        );
    }
    println!();
}

fn main() {
    let t0 = Instant::now();
    let scorer = Scorer::new();

    run_self_tests(&scorer);

    // Parse K4 ciphertext
    assert_eq!(K4_CT_STR.len(), N);
    let mut k4_ct = [0u8; N];
    for (i, &b) in K4_CT_STR.as_bytes().iter().enumerate() {
        k4_ct[i] = b - b'A';
    }
    let data = CribData::new(k4_ct);

    // Build full task list: (TaskSpec, restarts, steps_per_restart)
    let mut tasks: Vec<(TaskSpec, usize, usize)> = Vec::new();

    // A1-Q3 & A1-Q4: Plaintext Autokey (L = 1..=12, Vig/Beau/Var)
    for &q4 in &[false, true] {
        let (restarts, steps) = if q4 { (8, 50_000) } else { (10, 60_000) };
        for &mode in &Mode::ALL {
            for lag in 1..=12 {
                tasks.push((TaskSpec::PtAutokey { q4, mode, lag }, restarts, steps));
            }
        }
    }

    // A2-Q3 & A2-Q4: Ciphertext Autokey (L = 1..=15, Vig/Beau/Var)
    for &q4 in &[false, true] {
        let (restarts, steps) = if q4 { (8, 50_000) } else { (10, 60_000) };
        for &mode in &Mode::ALL {
            for lag in 1..=15 {
                tasks.push((TaskSpec::CtAutokey { q4, mode, lag }, restarts, steps));
            }
        }
    }

    // B-Q3 & B-Q4: Progressive Key (p = 3..=14, delta = 1..=25, Vig/Beau/Var)
    for &q4 in &[false, true] {
        let (restarts, steps) = if q4 { (3, 25_000) } else { (5, 30_000) };
        for &mode in &Mode::ALL {
            for p in 3..=14 {
                for delta in 1..=25u8 {
                    tasks.push((TaskSpec::Progressive { q4, mode, p, delta }, restarts, steps));
                }
            }
        }
    }

    // C-Q3 & C-Q4: Periodic + CT-Feedback CBC (p = 2..=10, L = 1..=7, s = ±1, Vig/Beau/Var)
    for &q4 in &[false, true] {
        let (restarts, steps) = if q4 { (3, 30_000) } else { (5, 35_000) };
        for &mode in &Mode::ALL {
            for p in 2..=10 {
                for lag in 1..=7 {
                    for &sign in &[1i8, -1i8] {
                        tasks.push((TaskSpec::Cbc { q4, mode, p, lag, sign }, restarts, steps));
                    }
                }
            }
        }
    }

    let num_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    println!(
        "=== H37 K4 SA Search ({} configs across {} threads) ===",
        tasks.len(),
        num_threads
    );

    let next_idx = AtomicUsize::new(0);
    let total_evals = AtomicU64::new(0);
    let results_mutex: Mutex<Vec<(Candidate, u64)>> = Mutex::new(Vec::with_capacity(tasks.len()));
    let hits_mutex: Mutex<Vec<Candidate>> = Mutex::new(Vec::new());

    let t_search = Instant::now();
    thread::scope(|s| {
        for tid in 0..num_threads {
            let tasks_ref = &tasks;
            let data_ref = &data;
            let scorer_ref = &scorer;
            let next_ref = &next_idx;
            let evals_ref = &total_evals;
            let res_ref = &results_mutex;
            let hits_ref = &hits_mutex;

            s.spawn(move || {
                let mut local_res = Vec::new();
                let mut local_hits = Vec::new();
                let mut local_evals: u64 = 0;

                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= tasks_ref.len() {
                        break;
                    }
                    let (spec, restarts, steps) = tasks_ref[idx];
                    let seed = 0x517CC1B727220A95u64
                        .wrapping_add((idx as u64).wrapping_mul(0x9E3779B97F4A7C15))
                        .wrapping_add((tid as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                    let (cand, ev) = run_sa_for_task(
                        spec,
                        data_ref,
                        scorer_ref,
                        restarts,
                        steps,
                        seed,
                        &mut local_hits,
                    );
                    local_evals += ev;
                    local_res.push((cand, ev));
                }

                evals_ref.fetch_add(local_evals, Ordering::Relaxed);
                res_ref.lock().unwrap().extend(local_res);
                hits_ref.lock().unwrap().extend(local_hits);
            });
        }
    });

    let search_secs = t_search.elapsed().as_secs_f64();
    let total_secs = t0.elapsed().as_secs_f64();
    let total_states = total_evals.load(Ordering::Relaxed);

    let results = results_mutex.into_inner().unwrap();
    let mut hits = hits_mutex.into_inner().unwrap();

    // Aggregate per family
    let families = [
        "A1-Q3 PT-Autokey",
        "A2-Q3 CT-Autokey",
        "B-Q3 Progressive",
        "C-Q3 Periodic+CBC",
        "A1-Q4 PT-Autokey",
        "A2-Q4 CT-Autokey",
        "B-Q4 Progressive",
        "C-Q4 Periodic+CBC",
    ];

    println!("\n=== Per-Family Best Results ===");
    let mut global_best_cribs = 0u8;
    let mut global_best_ioc = 0.0f32;
    let mut global_best_score = f32::NEG_INFINITY;

    for &fam in &families {
        let mut fam_evals = 0u64;
        let mut best: Option<&Candidate> = None;
        let mut max_cribs = 0u8;
        let mut max_ioc_at_high_crib = 0.0f32;
        for (c, ev) in &results {
            if c.family == fam {
                fam_evals += *ev;
                if c.cribs > max_cribs {
                    max_cribs = c.cribs;
                }
                if c.cribs >= 22 && c.ioc > max_ioc_at_high_crib {
                    max_ioc_at_high_crib = c.ioc;
                }
                if best.map_or(true, |b| c.score > b.score) {
                    best = Some(c);
                }
            }
        }
        if let Some(b) = best {
            if max_cribs > global_best_cribs {
                global_best_cribs = max_cribs;
            }
            if b.score > global_best_score {
                global_best_score = b.score;
                global_best_ioc = b.ioc;
            }
            println!(
                "  {:18} | evals={:10} | max_cribs={:2}/24 | best: {:22} cribs={:2} IoC={:.4} mono={:.3} bi={:.3} score={:.2}",
                fam, fam_evals, max_cribs, b.desc, b.cribs, b.ioc, b.mono, b.bi, b.score
            );
            println!("    alpha_pt={} alpha_ct={}", b.alpha_pt, b.alpha_ct);
            println!("    PT={}", b.plaintext);
        }
    }

    // Sort hits (cribs >= 22 && ioc >= 0.055) by bigram score descending (most English-like first)
    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    println!(
        "\n=== Candidates with cribs >= 22 AND IoC >= 0.055 (total: {}) ===",
        hits.len()
    );
    for (i, h) in hits.iter().take(15).enumerate() {
        println!(
            "  #{:2} [{}] {} | cribs={:2}/24 IoC={:.4} mono={:.3} bi={:.3} score={:.2}",
            i + 1, h.family, h.desc, h.cribs, h.ioc, h.mono, h.bi, h.score
        );
        println!("      PT={}", h.plaintext);
    }

    println!("\n=== Summary ===");
    println!("  Total states evaluated : {}", total_states);
    println!("  Search runtime         : {:.2}s ({:.2} M states/sec)", search_secs, (total_states as f64) / search_secs / 1e6);
    println!("  Total wall runtime     : {:.2}s", total_secs);
    println!("  Global best cribs      : {}/24", global_best_cribs);
    println!("  Best-score candidate IoC: {:.4}", global_best_ioc);
}
