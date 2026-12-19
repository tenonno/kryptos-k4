use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_CRIBS: usize = 24;

const K4_CT_STR: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

// 0-indexed crib positions: 21..34 = EASTNORTHEAST, 63..74 = BERLINCLOCK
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

#[inline(always)]
fn add_mod26(a: u8, b: u8) -> u8 {
    let s = a + b;
    if s >= 26 { s - 26 } else { s }
}

#[inline(always)]
fn sub_mod26(a: u8, b: u8) -> u8 {
    if a >= b { a - b } else { a + 26 - b }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlphabetKind {
    Std = 0,
    Kryptos = 1,
}

impl AlphabetKind {
    fn name(self) -> &'static str {
        match self {
            AlphabetKind::Std => "STD",
            AlphabetKind::Kryptos => "KRYPTOS",
        }
    }
    fn bytes(self) -> &'static [u8; 26] {
        match self {
            AlphabetKind::Std => STD_ALPHA,
            AlphabetKind::Kryptos => KRYPTOS_ALPHA,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CipherMode {
    Vig = 0,
    Beau = 1,
    Var = 2,
}

impl CipherMode {
    fn name(self) -> &'static str {
        match self {
            CipherMode::Vig => "Vig",
            CipherMode::Beau => "Beau",
            CipherMode::Var => "Var",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrderKind {
    SubThenTrans = 0,
    TransThenSub = 1,
}

impl OrderKind {
    fn name(self) -> &'static str {
        match self {
            OrderKind::SubThenTrans => "Sub->Trans",
            OrderKind::TransThenSub => "Trans->Sub",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutokeyKind {
    Plaintext = 0,
    Ciphertext = 1,
}

impl AutokeyKind {
    fn name(self) -> &'static str {
        match self {
            AutokeyKind::Plaintext => "PT-AK",
            AutokeyKind::Ciphertext => "CT-AK",
        }
    }
}

#[inline(always)]
fn enc_char(mode: CipherMode, p: u8, k: u8) -> u8 {
    match mode {
        CipherMode::Vig => add_mod26(p, k),
        CipherMode::Beau => sub_mod26(k, p),
        CipherMode::Var => sub_mod26(p, k),
    }
}

#[inline(always)]
fn dec_char(mode: CipherMode, c: u8, k: u8) -> u8 {
    match mode {
        CipherMode::Vig => sub_mod26(c, k),
        CipherMode::Beau => sub_mod26(k, c),
        CipherMode::Var => add_mod26(c, k),
    }
}

// Fast deterministic PRNG (Xoshiro256**)
struct Rng {
    s: [u64; 4],
}

impl Rng {
    fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline(always)]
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

    #[inline(always)]
    fn gen_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    #[inline(always)]
    fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

struct Context {
    ct_idx: [[u8; N]; 2],
    crib_pt: [[u8; NUM_CRIBS]; 2],
    mono_ll: [[f64; 26]; 2],
}

impl Context {
    fn new(ct_bytes: &[u8; N]) -> Self {
        let mut ct_idx = [[0u8; N]; 2];
        let mut crib_pt = [[0u8; NUM_CRIBS]; 2];
        let mut mono_ll = [[0.0f64; 26]; 2];

        for (a_i, alpha) in [AlphabetKind::Std, AlphabetKind::Kryptos].iter().enumerate() {
            let ab = alpha.bytes();
            let mut char_to_idx = [0u8; 256];
            for (idx, &ch) in ab.iter().enumerate() {
                char_to_idx[ch as usize] = idx as u8;
                let std_i = (ch - b'A') as usize;
                mono_ll[a_i][idx] = (ENGLISH_FREQ[std_i] / 100.0).ln();
            }
            for i in 0..N {
                ct_idx[a_i][i] = char_to_idx[ct_bytes[i] as usize];
            }
            for i in 0..NUM_CRIBS {
                crib_pt[a_i][i] = char_to_idx[CRIB_BYTES[i] as usize];
            }
        }
        Self {
            ct_idx,
            crib_pt,
            mono_ll,
        }
    }

    fn decode_str(&self, alpha: AlphabetKind, pt_idx: &[u8; N]) -> String {
        let ab = alpha.bytes();
        let mut s = String::with_capacity(N);
        for &idx in pt_idx {
            s.push(ab[idx as usize] as char);
        }
        s
    }
}

// Columnar transposition helpers:
// Encryption T(x): write x row-by-row into w columns, read out columns in order perm[0..w].
// enc_src[out_j] = in_i, inv_map[in_i] = out_j.
// Decryption T^{-1}(y)[i] = y[inv_map[i]].
#[inline(always)]
fn build_col_inv_map(w: usize, perm: &[usize], inv_map: &mut [usize; N]) {
    let mut out_j = 0usize;
    for &c in &perm[..w] {
        let mut pos = c;
        while pos < N {
            inv_map[pos] = out_j;
            out_j += 1;
            pos += w;
        }
    }
}

#[inline(always)]
fn build_col_enc_src(w: usize, perm: &[usize], enc_src: &mut [usize; N]) {
    let mut out_j = 0usize;
    for &c in &perm[..w] {
        let mut pos = c;
        while pos < N {
            enc_src[out_j] = pos;
            out_j += 1;
            pos += w;
        }
    }
}

#[inline(always)]
fn build_double_col_inv_map(
    w1: usize,
    perm1: &[usize],
    w2: usize,
    perm2: &[usize],
    inv_map: &mut [usize; N],
) {
    let mut enc1 = [0usize; N];
    let mut enc2 = [0usize; N];
    build_col_enc_src(w1, perm1, &mut enc1);
    build_col_enc_src(w2, perm2, &mut enc2);
    for k in 0..N {
        inv_map[enc1[enc2[k]]] = k;
    }
}

#[inline(always)]
fn compute_ioc_from_hist(hist: &[u8; 26], len: usize) -> f64 {
    if len < 2 {
        return 0.0;
    }
    let mut num = 0u32;
    for &c in hist {
        let cu = c as u32;
        num += cu * cu.saturating_sub(1);
    }
    (num as f64) / ((len * (len - 1)) as f64)
}

#[inline(always)]
fn combine_score(cribs: usize, mono: f64, ioc: f64) -> f64 {
    (cribs as f64) * 12.0 + mono * 0.6 + ioc * 400.0
}

// Mutate a permutation in-place, returning undo info
#[derive(Clone, Copy)]
enum MoveUndo {
    Swap(usize, usize),
    Insert(usize, usize),
    Reverse(usize, usize),
}

#[inline(always)]
fn apply_move(perm: &mut [usize], w: usize, rng: &mut Rng) -> MoveUndo {
    let r = rng.gen_usize(20);
    if r < 12 {
        // Swap two distinct positions
        let a = rng.gen_usize(w);
        let mut b = rng.gen_usize(w - 1);
        if b >= a {
            b += 1;
        }
        perm.swap(a, b);
        MoveUndo::Swap(a, b)
    } else if r < 17 {
        // Insert: remove from a, insert at b
        let a = rng.gen_usize(w);
        let mut b = rng.gen_usize(w - 1);
        if b >= a {
            b += 1;
        }
        let val = perm[a];
        if a < b {
            for i in a..b {
                perm[i] = perm[i + 1];
            }
        } else {
            for i in (b + 1..=a).rev() {
                perm[i] = perm[i - 1];
            }
        }
        perm[b] = val;
        MoveUndo::Insert(a, b)
    } else {
        // Reverse subsegment [a..=b]
        let mut a = rng.gen_usize(w);
        let mut b = rng.gen_usize(w - 1);
        if b >= a {
            b += 1;
        }
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        perm[a..=b].reverse();
        MoveUndo::Reverse(a, b)
    }
}

#[inline(always)]
fn undo_move(perm: &mut [usize], undo: MoveUndo) {
    match undo {
        MoveUndo::Swap(a, b) => perm.swap(a, b),
        MoveUndo::Insert(a, b) => {
            let val = perm[b];
            if a < b {
                for i in (a + 1..=b).rev() {
                    perm[i] = perm[i - 1];
                }
            } else {
                for i in b..a {
                    perm[i] = perm[i + 1];
                }
            }
            perm[a] = val;
        }
        MoveUndo::Reverse(a, b) => perm[a..=b].reverse(),
    }
}

// ============================================================================
// EVALUATORS
// ============================================================================

#[derive(Clone, Copy)]
struct EvalResult {
    cribs: usize,
    ioc: f64,
    score: f64,
}

// 1A. PT-Autokey Sub->Trans
fn eval_pt_ak_sub_trans(
    ctx: &Context,
    alpha: AlphabetKind,
    mode: CipherMode,
    l: usize,
    inv_map: &[usize; N],
    out_pt: Option<&mut [u8; N]>,
) -> EvalResult {
    let a_i = alpha as usize;
    let ct = &ctx.ct_idx[a_i];
    let mono = &ctx.mono_ll[a_i];
    let crib_pt = &ctx.crib_pt[a_i];

    // v[i] = ct[inv_map[i]], u0[i] = decrypt with K = 0
    let mut u0 = [0u8; N];
    for i in 0..l {
        u0[i] = dec_char(mode, ct[inv_map[i]], 0);
    }
    for i in l..N {
        u0[i] = dec_char(mode, ct[inv_map[i]], u0[i - l]);
    }

    // Vote for K[r] from cribs
    let mut votes = [[0u8; 26]; 12];
    let mut has_crib = [false; 12];
    for ci in 0..NUM_CRIBS {
        let pos = CRIB_POS[ci];
        let r = pos % l;
        let m = pos / l;
        let target = crib_pt[ci];
        let k = match mode {
            CipherMode::Vig => {
                if (m & 1) == 0 {
                    sub_mod26(u0[pos], target)
                } else {
                    sub_mod26(target, u0[pos])
                }
            }
            CipherMode::Beau | CipherMode::Var => sub_mod26(target, u0[pos]),
        };
        votes[r][k as usize] += 1;
        has_crib[r] = true;
    }

    let mut key = [0u8; 12];
    let mut total_cribs = 0usize;
    for r in 0..l {
        if has_crib[r] {
            let mut max_v = 0u8;
            let mut count_max = 0u8;
            let mut best_k = 0u8;
            for k in 0..26 {
                let v = votes[r][k];
                if v > max_v {
                    max_v = v;
                    best_k = k as u8;
                    count_max = 1;
                } else if v == max_v && v > 0 {
                    count_max += 1;
                }
            }
            total_cribs += max_v as usize;
            if count_max == 1 {
                key[r] = best_k;
            } else {
                // Tie-break by monogram score on residue r
                let mut best_m = f64::NEG_INFINITY;
                for k in 0..26 {
                    if votes[r][k] == max_v {
                        let ku = k as u8;
                        let mut ms = 0.0;
                        let mut pos = r;
                        let mut m = 0usize;
                        while pos < N {
                            let ch = match mode {
                                CipherMode::Vig => {
                                    if (m & 1) == 0 {
                                        sub_mod26(u0[pos], ku)
                                    } else {
                                        add_mod26(u0[pos], ku)
                                    }
                                }
                                CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], ku),
                            };
                            ms += mono[ch as usize];
                            pos += l;
                            m += 1;
                        }
                        if ms > best_m {
                            best_m = ms;
                            best_k = ku;
                        }
                    }
                }
                key[r] = best_k;
            }
        } else {
            // No cribs in residue r: pick k maximizing monogram score
            let mut best_m = f64::NEG_INFINITY;
            let mut best_k = 0u8;
            for k in 0..26u8 {
                let mut ms = 0.0;
                let mut pos = r;
                let mut m = 0usize;
                while pos < N {
                    let ch = match mode {
                        CipherMode::Vig => {
                            if (m & 1) == 0 {
                                sub_mod26(u0[pos], k)
                            } else {
                                add_mod26(u0[pos], k)
                            }
                        }
                        CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], k),
                    };
                    ms += mono[ch as usize];
                    pos += l;
                    m += 1;
                }
                if ms > best_m {
                    best_m = ms;
                    best_k = k;
                }
            }
            key[r] = best_k;
        }
    }

    // Reconstruct plaintext, mono_ll, and IoC
    let mut hist = [0u8; 26];
    let mut mono_total = 0.0;
    if let Some(pt) = out_pt {
        for r in 0..l {
            let ku = key[r];
            let mut pos = r;
            let mut m = 0usize;
            while pos < N {
                let ch = match mode {
                    CipherMode::Vig => {
                        if (m & 1) == 0 {
                            sub_mod26(u0[pos], ku)
                        } else {
                            add_mod26(u0[pos], ku)
                        }
                    }
                    CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], ku),
                };
                pt[pos] = ch;
                hist[ch as usize] += 1;
                mono_total += mono[ch as usize];
                pos += l;
                m += 1;
            }
        }
    } else {
        for r in 0..l {
            let ku = key[r];
            let mut pos = r;
            let mut m = 0usize;
            while pos < N {
                let ch = match mode {
                    CipherMode::Vig => {
                        if (m & 1) == 0 {
                            sub_mod26(u0[pos], ku)
                        } else {
                            add_mod26(u0[pos], ku)
                        }
                    }
                    CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], ku),
                };
                hist[ch as usize] += 1;
                mono_total += mono[ch as usize];
                pos += l;
                m += 1;
            }
        }
    }

    let ioc = compute_ioc_from_hist(&hist, N);
    let score = combine_score(total_cribs, mono_total, ioc);
    EvalResult {
        cribs: total_cribs,
        ioc,
        score,
    }
}

// Precomputed table for Trans->Sub (both PT-Autokey and Progressive Key)
struct TransSubPrecomp {
    u0: [u8; N],
    mono_sum: [[f64; 26]; 12],
    hist: [[[u8; 26]; 26]; 12],
    best_mono_k: [u8; 12],
    period: usize,
    alt_sign: bool, // true for PT-Autokey Vig, false otherwise
    neg_sign: bool, // true for Progressive Vig (always -k), false for Beau/Var (always +k)
}

impl TransSubPrecomp {
    fn new_pt_ak(ctx: &Context, alpha: AlphabetKind, mode: CipherMode, l: usize) -> Self {
        let a_i = alpha as usize;
        let ct = &ctx.ct_idx[a_i];
        let mono = &ctx.mono_ll[a_i];
        let mut u0 = [0u8; N];
        for i in 0..l {
            u0[i] = dec_char(mode, ct[i], 0);
        }
        for i in l..N {
            u0[i] = dec_char(mode, ct[i], u0[i - l]);
        }
        let alt_sign = mode == CipherMode::Vig;
        Self::finish(u0, mono, l, alt_sign, false)
    }

    fn new_prog(ctx: &Context, alpha: AlphabetKind, mode: CipherMode, p: usize, delta: usize) -> Self {
        let a_i = alpha as usize;
        let ct = &ctx.ct_idx[a_i];
        let mono = &ctx.mono_ll[a_i];
        let mut u0 = [0u8; N];
        for i in 0..N {
            let sh = (((i / p) * delta) % 26) as u8;
            u0[i] = dec_char(mode, ct[i], sh);
        }
        let neg_sign = mode == CipherMode::Vig;
        Self::finish(u0, mono, p, false, neg_sign)
    }

    fn finish(u0: [u8; N], mono: &[f64; 26], period: usize, alt_sign: bool, neg_sign: bool) -> Self {
        let mut mono_sum = [[0.0f64; 26]; 12];
        let mut hist = [[[0u8; 26]; 26]; 12];
        let mut best_mono_k = [0u8; 12];

        for r in 0..period {
            let mut bm = f64::NEG_INFINITY;
            let mut bk = 0u8;
            for k in 0..26u8 {
                let mut ms = 0.0;
                let mut pos = r;
                let mut m = 0usize;
                while pos < N {
                    let ch = if alt_sign {
                        if (m & 1) == 0 {
                            sub_mod26(u0[pos], k)
                        } else {
                            add_mod26(u0[pos], k)
                        }
                    } else if neg_sign {
                        sub_mod26(u0[pos], k)
                    } else {
                        add_mod26(u0[pos], k)
                    };
                    ms += mono[ch as usize];
                    hist[r][k as usize][ch as usize] += 1;
                    pos += period;
                    m += 1;
                }
                mono_sum[r][k as usize] = ms;
                if ms > bm {
                    bm = ms;
                    bk = k;
                }
            }
            best_mono_k[r] = bk;
        }

        Self {
            u0,
            mono_sum,
            hist,
            best_mono_k,
            period,
            alt_sign,
            neg_sign,
        }
    }

    #[inline(always)]
    fn eval(
        &self,
        crib_pt: &[u8; NUM_CRIBS],
        inv_map: &[usize; N],
        out_pt: Option<&mut [u8; N]>,
    ) -> EvalResult {
        let p = self.period;
        let mut votes = [[0u8; 26]; 12];
        let mut has_crib = [false; 12];

        for ci in 0..NUM_CRIBS {
            let j = inv_map[CRIB_POS[ci]];
            let r = j % p;
            let m = j / p;
            let target = crib_pt[ci];
            let k = if self.alt_sign {
                if (m & 1) == 0 {
                    sub_mod26(self.u0[j], target)
                } else {
                    sub_mod26(target, self.u0[j])
                }
            } else if self.neg_sign {
                sub_mod26(self.u0[j], target)
            } else {
                sub_mod26(target, self.u0[j])
            };
            votes[r][k as usize] += 1;
            has_crib[r] = true;
        }

        let mut key = [0u8; 12];
        let mut total_cribs = 0usize;
        let mut mono_total = 0.0;
        let mut total_hist = [0u8; 26];

        for r in 0..p {
            let best_k = if has_crib[r] {
                let mut max_v = 0u8;
                let mut bk = 0usize;
                let mut bm = f64::NEG_INFINITY;
                for k in 0..26 {
                    let v = votes[r][k];
                    if v > max_v || (v == max_v && self.mono_sum[r][k] > bm) {
                        max_v = v;
                        bk = k;
                        bm = self.mono_sum[r][k];
                    }
                }
                total_cribs += max_v as usize;
                bk
            } else {
                self.best_mono_k[r] as usize
            };
            key[r] = best_k as u8;
            mono_total += self.mono_sum[r][best_k];
            let h = &self.hist[r][best_k];
            for c in 0..26 {
                total_hist[c] += h[c];
            }
        }

        if let Some(pt) = out_pt {
            for i in 0..N {
                let j = inv_map[i];
                let r = j % p;
                let m = j / p;
                let ku = key[r];
                pt[i] = if self.alt_sign {
                    if (m & 1) == 0 {
                        sub_mod26(self.u0[j], ku)
                    } else {
                        add_mod26(self.u0[j], ku)
                    }
                } else if self.neg_sign {
                    sub_mod26(self.u0[j], ku)
                } else {
                    add_mod26(self.u0[j], ku)
                };
            }
        }

        let ioc = compute_ioc_from_hist(&total_hist, N);
        let score = combine_score(total_cribs, mono_total, ioc);
        EvalResult {
            cribs: total_cribs,
            ioc,
            score,
        }
    }
}

// 1B. CT-Autokey Sub->Trans
fn eval_ct_ak_sub_trans(
    ctx: &Context,
    alpha: AlphabetKind,
    mode: CipherMode,
    l: usize,
    inv_map: &[usize; N],
    out_pt: Option<&mut [u8; N]>,
) -> EvalResult {
    let a_i = alpha as usize;
    let ct = &ctx.ct_idx[a_i];
    let mono = &ctx.mono_ll[a_i];
    let crib_pt = &ctx.crib_pt[a_i];

    let mut v = [0u8; N];
    for i in 0..N {
        v[i] = ct[inv_map[i]];
    }

    let mut u = [0u8; N];
    let mut hist = [0u8; 26];
    let mut mono_total = 0.0;
    for i in l..N {
        let ch = dec_char(mode, v[i], v[i - l]);
        u[i] = ch;
        hist[ch as usize] += 1;
        mono_total += mono[ch as usize];
    }

    let mut cribs = 0usize;
    for ci in 0..NUM_CRIBS {
        let pos = CRIB_POS[ci];
        if u[pos] == crib_pt[ci] {
            cribs += 1;
        }
    }

    if let Some(pt) = out_pt {
        // Fill 0..l with 'E' equivalent (just for display; does not affect IoC/cribs)
        for i in 0..l {
            u[i] = 0;
        }
        *pt = u;
    }

    let eff_len = N - l;
    let ioc = compute_ioc_from_hist(&hist, eff_len);
    let mono_scaled = mono_total * (N as f64) / (eff_len as f64);
    let score = combine_score(cribs, mono_scaled, ioc);
    EvalResult { cribs, ioc, score }
}

// 1C. CT-Autokey Trans->Sub
struct CtAkTransSubPrecomp {
    u_fixed: [u8; N],
    ioc_fixed: f64,
    mono_scaled: f64,
    l: usize,
}

impl CtAkTransSubPrecomp {
    fn new(ctx: &Context, alpha: AlphabetKind, mode: CipherMode, l: usize) -> Self {
        let a_i = alpha as usize;
        let ct = &ctx.ct_idx[a_i];
        let mono = &ctx.mono_ll[a_i];
        let mut u_fixed = [0u8; N];
        let mut hist = [0u8; 26];
        let mut mono_total = 0.0;
        for j in l..N {
            let ch = dec_char(mode, ct[j], ct[j - l]);
            u_fixed[j] = ch;
            hist[ch as usize] += 1;
            mono_total += mono[ch as usize];
        }
        let eff_len = N - l;
        let ioc_fixed = compute_ioc_from_hist(&hist, eff_len);
        let mono_scaled = mono_total * (N as f64) / (eff_len as f64);
        Self {
            u_fixed,
            ioc_fixed,
            mono_scaled,
            l,
        }
    }

    #[inline(always)]
    fn eval(
        &self,
        crib_pt: &[u8; NUM_CRIBS],
        inv_map: &[usize; N],
        out_pt: Option<&mut [u8; N]>,
    ) -> EvalResult {
        let mut fixed_cribs = 0usize;
        let mut free_cribs = 0usize;
        for ci in 0..NUM_CRIBS {
            let j = inv_map[CRIB_POS[ci]];
            if j < self.l {
                free_cribs += 1;
            } else if self.u_fixed[j] == crib_pt[ci] {
                fixed_cribs += 1;
            }
        }
        let cribs = fixed_cribs + free_cribs;
        if let Some(pt) = out_pt {
            for i in 0..N {
                let j = inv_map[i];
                pt[i] = if j < self.l { 0 } else { self.u_fixed[j] };
            }
            // Set crib letters for j < l so display reflects exact match
            for ci in 0..NUM_CRIBS {
                let pos = CRIB_POS[ci];
                if inv_map[pos] < self.l {
                    pt[pos] = crib_pt[ci];
                }
            }
        }
        // Slight preference for real fixed_cribs over free_cribs
        let score = (fixed_cribs as f64) * 12.0
            + (free_cribs as f64) * 11.5
            + self.mono_scaled * 0.6
            + self.ioc_fixed * 400.0;
        EvalResult {
            cribs,
            ioc: self.ioc_fixed,
            score,
        }
    }
}

// 2. Progressive Key Sub->Trans
fn eval_prog_sub_trans(
    ctx: &Context,
    alpha: AlphabetKind,
    mode: CipherMode,
    p: usize,
    shift: &[u8; N],
    inv_map: &[usize; N],
    out_pt: Option<&mut [u8; N]>,
) -> EvalResult {
    let a_i = alpha as usize;
    let ct = &ctx.ct_idx[a_i];
    let mono = &ctx.mono_ll[a_i];
    let crib_pt = &ctx.crib_pt[a_i];

    let mut u0 = [0u8; N];
    for i in 0..N {
        u0[i] = dec_char(mode, ct[inv_map[i]], shift[i]);
    }

    let mut votes = [[0u8; 26]; 12];
    let mut has_crib = [false; 12];
    for ci in 0..NUM_CRIBS {
        let pos = CRIB_POS[ci];
        let r = pos % p;
        let target = crib_pt[ci];
        let k = match mode {
            CipherMode::Vig => sub_mod26(u0[pos], target),
            CipherMode::Beau | CipherMode::Var => sub_mod26(target, u0[pos]),
        };
        votes[r][k as usize] += 1;
        has_crib[r] = true;
    }

    let mut key = [0u8; 12];
    let mut total_cribs = 0usize;
    for r in 0..p {
        if has_crib[r] {
            let mut max_v = 0u8;
            let mut count_max = 0u8;
            let mut best_k = 0u8;
            for k in 0..26 {
                let v = votes[r][k];
                if v > max_v {
                    max_v = v;
                    best_k = k as u8;
                    count_max = 1;
                } else if v == max_v && v > 0 {
                    count_max += 1;
                }
            }
            total_cribs += max_v as usize;
            if count_max == 1 {
                key[r] = best_k;
            } else {
                let mut best_m = f64::NEG_INFINITY;
                for k in 0..26 {
                    if votes[r][k] == max_v {
                        let ku = k as u8;
                        let mut ms = 0.0;
                        let mut pos = r;
                        while pos < N {
                            let ch = match mode {
                                CipherMode::Vig => sub_mod26(u0[pos], ku),
                                CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], ku),
                            };
                            ms += mono[ch as usize];
                            pos += p;
                        }
                        if ms > best_m {
                            best_m = ms;
                            best_k = ku;
                        }
                    }
                }
                key[r] = best_k;
            }
        } else {
            let mut best_m = f64::NEG_INFINITY;
            let mut best_k = 0u8;
            for k in 0..26u8 {
                let mut ms = 0.0;
                let mut pos = r;
                while pos < N {
                    let ch = match mode {
                        CipherMode::Vig => sub_mod26(u0[pos], k),
                        CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], k),
                    };
                    ms += mono[ch as usize];
                    pos += p;
                }
                if ms > best_m {
                    best_m = ms;
                    best_k = k;
                }
            }
            key[r] = best_k;
        }
    }

    let mut hist = [0u8; 26];
    let mut mono_total = 0.0;
    if let Some(pt) = out_pt {
        for r in 0..p {
            let ku = key[r];
            let mut pos = r;
            while pos < N {
                let ch = match mode {
                    CipherMode::Vig => sub_mod26(u0[pos], ku),
                    CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], ku),
                };
                pt[pos] = ch;
                hist[ch as usize] += 1;
                mono_total += mono[ch as usize];
                pos += p;
            }
        }
    } else {
        for r in 0..p {
            let ku = key[r];
            let mut pos = r;
            while pos < N {
                let ch = match mode {
                    CipherMode::Vig => sub_mod26(u0[pos], ku),
                    CipherMode::Beau | CipherMode::Var => add_mod26(u0[pos], ku),
                };
                hist[ch as usize] += 1;
                mono_total += mono[ch as usize];
                pos += p;
            }
        }
    }

    let ioc = compute_ioc_from_hist(&hist, N);
    let score = combine_score(total_cribs, mono_total, ioc);
    EvalResult {
        cribs: total_cribs,
        ioc,
        score,
    }
}

// ============================================================================
// SA RUNNERS
// ============================================================================

#[derive(Clone)]
struct BestCandidate {
    desc: String,
    cribs: usize,
    ioc: f64,
    score: f64,
    pt: String,
}

impl BestCandidate {
    fn empty() -> Self {
        Self {
            desc: String::new(),
            cribs: 0,
            ioc: 0.0,
            score: f64::NEG_INFINITY,
            pt: String::new(),
        }
    }
}

fn run_single_col_sa<F>(
    w: usize,
    restarts: usize,
    steps_per_restart: usize,
    rng: &mut Rng,
    mut eval_fn: F,
) -> ([usize; 16], EvalResult, u64)
where
    F: FnMut(&[usize; N]) -> EvalResult,
{
    let mut best_perm = [0usize; 16];
    let mut best_res = EvalResult {
        cribs: 0,
        ioc: 0.0,
        score: f64::NEG_INFINITY,
    };
    let mut inv_map = [0usize; N];
    let mut evals = 0u64;

    let t_start = 8.0f64;
    let t_end = 0.12f64;
    let t_mult = (t_end / t_start).powf(1.0 / (steps_per_restart.max(1) as f64));

    let mut perm = [0usize; 16];
    for _ in 0..restarts {
        for i in 0..w {
            perm[i] = i;
        }
        rng.shuffle(&mut perm[..w]);
        build_col_inv_map(w, &perm, &mut inv_map);
        let mut cur = eval_fn(&inv_map);
        evals += 1;

        if cur.score > best_res.score {
            best_res = cur;
            best_perm = perm;
        }

        let mut temp = t_start;
        for _ in 0..steps_per_restart {
            let undo = apply_move(&mut perm, w, rng);
            build_col_inv_map(w, &perm, &mut inv_map);
            let cand = eval_fn(&inv_map);
            evals += 1;

            let delta = cand.score - cur.score;
            if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                cur = cand;
                if cur.score > best_res.score {
                    best_res = cur;
                    best_perm = perm;
                }
            } else {
                undo_move(&mut perm, undo);
            }
            temp *= t_mult;
        }
    }

    // 2-opt steepest ascent polish on best_perm
    let mut improved = true;
    while improved {
        improved = false;
        for a in 0..w {
            for b in (a + 1)..w {
                best_perm.swap(a, b);
                build_col_inv_map(w, &best_perm, &mut inv_map);
                let cand = eval_fn(&inv_map);
                evals += 1;
                if cand.score > best_res.score + 1e-9 {
                    best_res = cand;
                    improved = true;
                } else {
                    best_perm.swap(a, b);
                }
            }
        }
    }

    (best_perm, best_res, evals)
}

fn run_double_col_sa<F>(
    w1: usize,
    w2: usize,
    restarts: usize,
    steps_per_restart: usize,
    rng: &mut Rng,
    mut eval_fn: F,
) -> ([usize; 16], [usize; 16], EvalResult, u64)
where
    F: FnMut(&[usize; N]) -> EvalResult,
{
    let mut best_p1 = [0usize; 16];
    let mut best_p2 = [0usize; 16];
    let mut best_res = EvalResult {
        cribs: 0,
        ioc: 0.0,
        score: f64::NEG_INFINITY,
    };
    let mut inv_map = [0usize; N];
    let mut evals = 0u64;

    let t_start = 15.0f64;
    let t_end = 0.20f64;
    let t_mult = (t_end / t_start).powf(1.0 / (steps_per_restart.max(1) as f64));

    let mut p1 = [0usize; 16];
    let mut p2 = [0usize; 16];

    for _ in 0..restarts {
        for i in 0..w1 {
            p1[i] = i;
        }
        for i in 0..w2 {
            p2[i] = i;
        }
        rng.shuffle(&mut p1[..w1]);
        rng.shuffle(&mut p2[..w2]);
        build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_map);
        let mut cur = eval_fn(&inv_map);
        evals += 1;

        if cur.score > best_res.score {
            best_res = cur;
            best_p1 = p1;
            best_p2 = p2;
        }

        let mut temp = t_start;
        for _ in 0..steps_per_restart {
            let which = rng.gen_usize(10);
            let undo1;
            let undo2;
            if which < 5 {
                undo1 = Some(apply_move(&mut p1, w1, rng));
                undo2 = None;
            } else if which < 9 {
                undo1 = None;
                undo2 = Some(apply_move(&mut p2, w2, rng));
            } else {
                undo1 = Some(apply_move(&mut p1, w1, rng));
                undo2 = Some(apply_move(&mut p2, w2, rng));
            }

            build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_map);
            let cand = eval_fn(&inv_map);
            evals += 1;

            let delta = cand.score - cur.score;
            if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                cur = cand;
                if cur.score > best_res.score {
                    best_res = cur;
                    best_p1 = p1;
                    best_p2 = p2;
                }
            } else {
                if let Some(u) = undo1 {
                    undo_move(&mut p1, u);
                }
                if let Some(u) = undo2 {
                    undo_move(&mut p2, u);
                }
            }
            temp *= t_mult;
        }
    }

    (best_p1, best_p2, best_res, evals)
}

// ============================================================================
// SYNTHETIC SELF-TESTS
// ============================================================================

fn make_synthetic_pt() -> [u8; N] {
    // 97-char natural English plaintext (IoC ~ 0.068) with EASTNORTHEAST at 21..34 and BERLINCLOCK at 63..74
    let s = b"INTHEEARLYMORNINGTHEAEASTNORTHEASTWINDWASBLOWINGACROSSTHESTREETBERLINCLOCKWASSTRIKINGATTHETIMEEND";
    assert_eq!(s.len(), N);
    assert_eq!(&s[21..34], b"EASTNORTHEAST");
    assert_eq!(&s[63..74], b"BERLINCLOCK");
    let mut arr = [0u8; N];
    arr.copy_from_slice(s);
    arr
}

fn encrypt_synthetic_pt_ak(
    pt_bytes: &[u8; N],
    alpha: AlphabetKind,
    mode: CipherMode,
    order: OrderKind,
    l: usize,
    primer: &[u8],
    enc_src: &[usize; N],
) -> [u8; N] {
    let ab = alpha.bytes();
    let mut c2i = [0u8; 256];
    for (i, &ch) in ab.iter().enumerate() {
        c2i[ch as usize] = i as u8;
    }
    let mut pt = [0u8; N];
    for i in 0..N {
        pt[i] = c2i[pt_bytes[i] as usize];
    }

    let apply_sub = |u: &[u8; N]| -> [u8; N] {
        let mut v = [0u8; N];
        for i in 0..N {
            let k = if i < l { primer[i] } else { u[i - l] };
            v[i] = enc_char(mode, u[i], k);
        }
        v
    };
    let apply_trans = |x: &[u8; N]| -> [u8; N] {
        let mut y = [0u8; N];
        for j in 0..N {
            y[j] = x[enc_src[j]];
        }
        y
    };

    let ct_idx = match order {
        OrderKind::SubThenTrans => apply_trans(&apply_sub(&pt)),
        OrderKind::TransThenSub => apply_sub(&apply_trans(&pt)),
    };
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = ab[ct_idx[i] as usize];
    }
    out
}

fn encrypt_synthetic_ct_ak(
    pt_bytes: &[u8; N],
    alpha: AlphabetKind,
    mode: CipherMode,
    order: OrderKind,
    l: usize,
    primer: &[u8],
    enc_src: &[usize; N],
) -> [u8; N] {
    let ab = alpha.bytes();
    let mut c2i = [0u8; 256];
    for (i, &ch) in ab.iter().enumerate() {
        c2i[ch as usize] = i as u8;
    }
    let mut pt = [0u8; N];
    for i in 0..N {
        pt[i] = c2i[pt_bytes[i] as usize];
    }

    let apply_sub = |u: &[u8; N]| -> [u8; N] {
        let mut v = [0u8; N];
        for i in 0..N {
            let k = if i < l { primer[i] } else { v[i - l] };
            v[i] = enc_char(mode, u[i], k);
        }
        v
    };
    let apply_trans = |x: &[u8; N]| -> [u8; N] {
        let mut y = [0u8; N];
        for j in 0..N {
            y[j] = x[enc_src[j]];
        }
        y
    };

    let ct_idx = match order {
        OrderKind::SubThenTrans => apply_trans(&apply_sub(&pt)),
        OrderKind::TransThenSub => apply_sub(&apply_trans(&pt)),
    };
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = ab[ct_idx[i] as usize];
    }
    out
}

fn encrypt_synthetic_prog(
    pt_bytes: &[u8; N],
    alpha: AlphabetKind,
    mode: CipherMode,
    order: OrderKind,
    p: usize,
    delta: usize,
    base_key: &[u8],
    enc_src: &[usize; N],
) -> [u8; N] {
    let ab = alpha.bytes();
    let mut c2i = [0u8; 256];
    for (i, &ch) in ab.iter().enumerate() {
        c2i[ch as usize] = i as u8;
    }
    let mut pt = [0u8; N];
    for i in 0..N {
        pt[i] = c2i[pt_bytes[i] as usize];
    }

    let apply_sub = |u: &[u8; N]| -> [u8; N] {
        let mut v = [0u8; N];
        for i in 0..N {
            let k = (((base_key[i % p] as usize) + (i / p) * delta) % 26) as u8;
            v[i] = enc_char(mode, u[i], k);
        }
        v
    };
    let apply_trans = |x: &[u8; N]| -> [u8; N] {
        let mut y = [0u8; N];
        for j in 0..N {
            y[j] = x[enc_src[j]];
        }
        y
    };

    let ct_idx = match order {
        OrderKind::SubThenTrans => apply_trans(&apply_sub(&pt)),
        OrderKind::TransThenSub => apply_sub(&apply_trans(&pt)),
    };
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = ab[ct_idx[i] as usize];
    }
    out
}

fn run_self_tests() -> bool {
    println!("=== Synthetic Self-Tests ===");
    let pt = make_synthetic_pt();
    let mut all_ok = true;

    // Test A1: w=10, PT-AK, L=5, KRYPTOS, Vig, Sub->Trans
    {
        let w = 10;
        let perm = [3, 8, 1, 6, 0, 9, 4, 2, 7, 5];
        let mut enc_src = [0usize; N];
        build_col_enc_src(w, &perm, &mut enc_src);
        let ct = encrypt_synthetic_pt_ak(&pt, AlphabetKind::Kryptos, CipherMode::Vig, OrderKind::SubThenTrans, 5, &[4, 17, 2, 21, 9], &enc_src);
        let ctx = Context::new(&ct);
        let mut rng = Rng::from_seed(1001);
        let (_, res, _) = run_single_col_sa(w, 8, 3000, &mut rng, |inv| {
            eval_pt_ak_sub_trans(&ctx, AlphabetKind::Kryptos, CipherMode::Vig, 5, inv, None)
        });
        let ok = res.cribs == 24 && res.ioc >= 0.055;
        println!("  [A1] w=10 PT-AK L=5 KRYPTOS Vig Sub->Trans: cribs={}/24 ioc={:.4} -> {}", res.cribs, res.ioc, if ok { "PASS" } else { "FAIL" });
        all_ok &= ok;
    }

    // Test A2: w=10, CT-AK, L=6, STD, Beau, Sub->Trans
    {
        let w = 10;
        let perm = [7, 2, 9, 0, 5, 3, 8, 1, 6, 4];
        let mut enc_src = [0usize; N];
        build_col_enc_src(w, &perm, &mut enc_src);
        let ct = encrypt_synthetic_ct_ak(&pt, AlphabetKind::Std, CipherMode::Beau, OrderKind::SubThenTrans, 6, &[1, 5, 12, 19, 3, 8], &enc_src);
        let ctx = Context::new(&ct);
        let mut rng = Rng::from_seed(1002);
        let (_, res, _) = run_single_col_sa(w, 10, 4000, &mut rng, |inv| {
            eval_ct_ak_sub_trans(&ctx, AlphabetKind::Std, CipherMode::Beau, 6, inv, None)
        });
        let ok = res.cribs == 24 && res.ioc >= 0.055;
        println!("  [A2] w=10 CT-AK L=6 STD Beau Sub->Trans:    cribs={}/24 ioc={:.4} -> {}", res.cribs, res.ioc, if ok { "PASS" } else { "FAIL" });
        all_ok &= ok;
    }

    // Test A3: w=10, PT-AK, L=4, KRYPTOS, Var, Trans->Sub
    {
        let w = 10;
        let perm = [5, 0, 8, 3, 7, 1, 9, 4, 2, 6];
        let mut enc_src = [0usize; N];
        build_col_enc_src(w, &perm, &mut enc_src);
        let ct = encrypt_synthetic_pt_ak(&pt, AlphabetKind::Kryptos, CipherMode::Var, OrderKind::TransThenSub, 4, &[11, 2, 18, 6], &enc_src);
        let ctx = Context::new(&ct);
        let pre = TransSubPrecomp::new_pt_ak(&ctx, AlphabetKind::Kryptos, CipherMode::Var, 4);
        let mut rng = Rng::from_seed(1003);
        let (_, res, _) = run_single_col_sa(w, 8, 3000, &mut rng, |inv| {
            pre.eval(&ctx.crib_pt[AlphabetKind::Kryptos as usize], inv, None)
        });
        let ok = res.cribs == 24 && res.ioc >= 0.055;
        println!("  [A3] w=10 PT-AK L=4 KRYPTOS Var Trans->Sub: cribs={}/24 ioc={:.4} -> {}", res.cribs, res.ioc, if ok { "PASS" } else { "FAIL" });
        all_ok &= ok;
    }

    // Test B1: w=10, Prog p=6 delta=7, STD, Vig, Sub->Trans
    {
        let w = 10;
        let perm = [2, 6, 9, 1, 4, 8, 0, 5, 3, 7];
        let mut enc_src = [0usize; N];
        build_col_enc_src(w, &perm, &mut enc_src);
        let ct = encrypt_synthetic_prog(&pt, AlphabetKind::Std, CipherMode::Vig, OrderKind::SubThenTrans, 6, 7, &[3, 14, 22, 8, 1, 19], &enc_src);
        let ctx = Context::new(&ct);
        let mut shift = [0u8; N];
        for i in 0..N {
            shift[i] = (((i / 6) * 7) % 26) as u8;
        }
        let mut rng = Rng::from_seed(1004);
        let (_, res, _) = run_single_col_sa(w, 8, 3000, &mut rng, |inv| {
            eval_prog_sub_trans(&ctx, AlphabetKind::Std, CipherMode::Vig, 6, &shift, inv, None)
        });
        let ok = res.cribs == 24 && res.ioc >= 0.055;
        println!("  [B1] w=10 Prog p=6 d=7 STD Vig Sub->Trans:  cribs={}/24 ioc={:.4} -> {}", res.cribs, res.ioc, if ok { "PASS" } else { "FAIL" });
        all_ok &= ok;
    }

    // Test B2: w=10, Prog p=5 delta=11, KRYPTOS, Beau, Trans->Sub
    {
        let w = 10;
        let perm = [9, 4, 1, 7, 3, 0, 6, 2, 8, 5];
        let mut enc_src = [0usize; N];
        build_col_enc_src(w, &perm, &mut enc_src);
        let ct = encrypt_synthetic_prog(&pt, AlphabetKind::Kryptos, CipherMode::Beau, OrderKind::TransThenSub, 5, 11, &[10, 4, 25, 13, 7], &enc_src);
        let ctx = Context::new(&ct);
        let pre = TransSubPrecomp::new_prog(&ctx, AlphabetKind::Kryptos, CipherMode::Beau, 5, 11);
        let mut rng = Rng::from_seed(1005);
        let (_, res, _) = run_single_col_sa(w, 8, 3000, &mut rng, |inv| {
            pre.eval(&ctx.crib_pt[AlphabetKind::Kryptos as usize], inv, None)
        });
        let ok = res.cribs == 24 && res.ioc >= 0.055;
        println!("  [B2] w=10 Prog p=5 d=11 KRYPTOS Beau T->S:  cribs={}/24 ioc={:.4} -> {}", res.cribs, res.ioc, if ok { "PASS" } else { "FAIL" });
        all_ok &= ok;
    }

    // Test C1: Double Columnar (7,8) x PT-AK L=5, STD, Vig, Sub->Trans (exact roundtrip + SA)
    {
        let w1 = 7;
        let w2 = 8;
        let p1 = [4, 1, 6, 0, 3, 5, 2];
        let p2 = [5, 2, 7, 0, 4, 1, 6, 3];
        let mut enc1 = [0usize; N];
        let mut enc2 = [0usize; N];
        let mut enc_src = [0usize; N];
        build_col_enc_src(w1, &p1, &mut enc1);
        build_col_enc_src(w2, &p2, &mut enc2);
        for k in 0..N {
            enc_src[k] = enc1[enc2[k]];
        }
        let ct = encrypt_synthetic_pt_ak(&pt, AlphabetKind::Std, CipherMode::Vig, OrderKind::SubThenTrans, 5, &[7, 15, 2, 19, 11], &enc_src);
        let ctx = Context::new(&ct);
        // Verify exact decryption at ground-truth (p1, p2)
        let mut inv_gt = [0usize; N];
        build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_gt);
        let gt_res = eval_pt_ak_sub_trans(&ctx, AlphabetKind::Std, CipherMode::Vig, 5, &inv_gt, None);
        let ok_gt = gt_res.cribs == 24 && gt_res.ioc >= 0.055;
        let mut rng = Rng::from_seed(1006);
        let (_, _, res, _) = run_double_col_sa(w1, w2, 20, 8000, &mut rng, |inv| {
            eval_pt_ak_sub_trans(&ctx, AlphabetKind::Std, CipherMode::Vig, 5, inv, None)
        });
        println!(
            "  [C1] Double(7,8) PT-AK L=5 STD Vig Sub->T:  gt=({}/24, {:.4}) sa=({}/24, {:.4}) -> {}",
            gt_res.cribs, gt_res.ioc, res.cribs, res.ioc, if ok_gt { "PASS (GT)" } else { "FAIL" }
        );
        all_ok &= ok_gt;
    }

    // Test C2: Double Columnar (7,7) x PT-AK L=4, KRYPTOS, Beau, Trans->Sub
    {
        let w1 = 7;
        let w2 = 7;
        let p1 = [3, 0, 5, 2, 6, 1, 4];
        let p2 = [6, 2, 4, 0, 5, 1, 3];
        let mut enc1 = [0usize; N];
        let mut enc2 = [0usize; N];
        let mut enc_src = [0usize; N];
        build_col_enc_src(w1, &p1, &mut enc1);
        build_col_enc_src(w2, &p2, &mut enc2);
        for k in 0..N {
            enc_src[k] = enc1[enc2[k]];
        }
        let ct = encrypt_synthetic_pt_ak(&pt, AlphabetKind::Kryptos, CipherMode::Beau, OrderKind::TransThenSub, 4, &[3, 18, 9, 22], &enc_src);
        let ctx = Context::new(&ct);
        let pre = TransSubPrecomp::new_pt_ak(&ctx, AlphabetKind::Kryptos, CipherMode::Beau, 4);
        let mut inv_gt = [0usize; N];
        build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_gt);
        let gt_res = pre.eval(&ctx.crib_pt[AlphabetKind::Kryptos as usize], &inv_gt, None);
        let mut rng = Rng::from_seed(1007);
        let (_, _, res, _) = run_double_col_sa(w1, w2, 20, 8000, &mut rng, |inv| {
            pre.eval(&ctx.crib_pt[AlphabetKind::Kryptos as usize], inv, None)
        });
        let ok = gt_res.cribs == 24 && gt_res.ioc >= 0.055 && res.cribs >= 22 && res.ioc >= 0.055;
        println!(
            "  [C2] Double(7,7) PT-AK L=4 KRYPTOS Beau T->S: gt=({}/24, {:.4}) sa=({}/24, {:.4}) -> {}",
            gt_res.cribs, gt_res.ioc, res.cribs, res.ioc, if ok { "PASS" } else { "FAIL" }
        );
        all_ok &= ok;
    }

    println!("Self-tests overall: {}\n", if all_ok { "ALL PASSED" } else { "SOME FAILED" });
    all_ok
}

// ============================================================================
// MAIN EXPERIMENT H38
// ============================================================================

fn main() {
    let t_total = Instant::now();
    let num_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    println!("Experiment H38: Wide Columnar & Double Columnar x Non-Periodic Sub (Autokey & Progressive Key)");
    println!("Threads: {}\n", num_threads);

    let tests_ok = run_self_tests();
    assert!(tests_ok, "Synthetic self-tests failed!");

    let mut k4_bytes = [0u8; N];
    k4_bytes.copy_from_slice(K4_CT_STR.as_bytes());
    let ctx = Context::new(&k4_bytes);

    let hits: Mutex<Vec<BestCandidate>> = Mutex::new(Vec::new());
    let total_evals = AtomicU64::new(0);

    // ------------------------------------------------------------------------
    // FAMILY A: Wide Columnar (w = 8..=16) x Autokey (PT/CT, L = 1..=12)
    // ------------------------------------------------------------------------
    let t_a = Instant::now();
    let mut tasks_a = Vec::new();
    for w in 8..=16usize {
        for ak in [AutokeyKind::Plaintext, AutokeyKind::Ciphertext] {
            for l in 1..=12usize {
                for alpha in [AlphabetKind::Std, AlphabetKind::Kryptos] {
                    for mode in [CipherMode::Vig, CipherMode::Beau, CipherMode::Var] {
                        for order in [OrderKind::SubThenTrans, OrderKind::TransThenSub] {
                            tasks_a.push((w, ak, l, alpha, mode, order));
                        }
                    }
                }
            }
        }
    }

    let idx_a = AtomicUsize::new(0);
    let evals_a = AtomicU64::new(0);
    let best_a_score = Mutex::new(BestCandidate::empty());
    let best_a_crib = Mutex::new(BestCandidate::empty());

    thread::scope(|s| {
        for tid in 0..num_threads {
            let tasks_ref = &tasks_a;
            let idx_ref = &idx_a;
            let evals_ref = &evals_a;
            let ctx_ref = &ctx;
            let best_s_ref = &best_a_score;
            let best_c_ref = &best_a_crib;
            let hits_ref = &hits;

            s.spawn(move || {
                let mut rng = Rng::from_seed(0xA000_0000 + tid as u64);
                let mut local_evals = 0u64;
                let mut local_best_s = BestCandidate::empty();
                let mut local_best_c = BestCandidate::empty();

                loop {
                    let ti = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if ti >= tasks_ref.len() {
                        break;
                    }
                    let (w, ak, l, alpha, mode, order) = tasks_ref[ti];
                    let (restarts, steps) = if w <= 10 {
                        (10, 3000)
                    } else if w <= 13 {
                        (12, 4000)
                    } else {
                        (16, 5000)
                    };

                    let mut pt_buf = [0u8; N];
                    let mut inv_map = [0usize; N];
                    let (best_perm, res, ev) = match (ak, order) {
                        (AutokeyKind::Plaintext, OrderKind::SubThenTrans) => {
                            let (p, r, e) = run_single_col_sa(w, restarts, steps, &mut rng, |inv| {
                                eval_pt_ak_sub_trans(ctx_ref, alpha, mode, l, inv, None)
                            });
                            build_col_inv_map(w, &p, &mut inv_map);
                            eval_pt_ak_sub_trans(ctx_ref, alpha, mode, l, &inv_map, Some(&mut pt_buf));
                            (p, r, e)
                        }
                        (AutokeyKind::Plaintext, OrderKind::TransThenSub) => {
                            let pre = TransSubPrecomp::new_pt_ak(ctx_ref, alpha, mode, l);
                            let c_pt = &ctx_ref.crib_pt[alpha as usize];
                            let (p, r, e) = run_single_col_sa(w, restarts, steps, &mut rng, |inv| {
                                pre.eval(c_pt, inv, None)
                            });
                            build_col_inv_map(w, &p, &mut inv_map);
                            pre.eval(c_pt, &inv_map, Some(&mut pt_buf));
                            (p, r, e)
                        }
                        (AutokeyKind::Ciphertext, OrderKind::SubThenTrans) => {
                            let (p, r, e) = run_single_col_sa(w, restarts, steps, &mut rng, |inv| {
                                eval_ct_ak_sub_trans(ctx_ref, alpha, mode, l, inv, None)
                            });
                            build_col_inv_map(w, &p, &mut inv_map);
                            eval_ct_ak_sub_trans(ctx_ref, alpha, mode, l, &inv_map, Some(&mut pt_buf));
                            (p, r, e)
                        }
                        (AutokeyKind::Ciphertext, OrderKind::TransThenSub) => {
                            let pre = CtAkTransSubPrecomp::new(ctx_ref, alpha, mode, l);
                            let c_pt = &ctx_ref.crib_pt[alpha as usize];
                            let (p, r, e) = run_single_col_sa(w, restarts, steps, &mut rng, |inv| {
                                pre.eval(c_pt, inv, None)
                            });
                            build_col_inv_map(w, &p, &mut inv_map);
                            pre.eval(c_pt, &inv_map, Some(&mut pt_buf));
                            (p, r, e)
                        }
                    };
                    local_evals += ev;

                    let is_hit = res.cribs >= 22 && res.ioc >= 0.055;
                    let better_s = res.score > local_best_s.score;
                    let better_c = res.cribs > local_best_c.cribs
                        || (res.cribs == local_best_c.cribs && res.ioc > local_best_c.ioc);

                    if is_hit || better_s || better_c {
                        let desc = format!(
                            "A: w={} {} L={} {} {} {} perm={:?}",
                            w,
                            ak.name(),
                            l,
                            alpha.name(),
                            mode.name(),
                            order.name(),
                            &best_perm[..w]
                        );
                        let cand = BestCandidate {
                            desc,
                            cribs: res.cribs,
                            ioc: res.ioc,
                            score: res.score,
                            pt: ctx_ref.decode_str(alpha, &pt_buf),
                        };
                        if is_hit {
                            hits_ref.lock().unwrap().push(cand.clone());
                        }
                        if better_s {
                            local_best_s = cand.clone();
                        }
                        if better_c {
                            local_best_c = cand;
                        }
                    }
                }

                evals_ref.fetch_add(local_evals, Ordering::Relaxed);
                {
                    let mut g = best_s_ref.lock().unwrap();
                    if local_best_s.score > g.score {
                        *g = local_best_s;
                    }
                }
                {
                    let mut g = best_c_ref.lock().unwrap();
                    if local_best_c.cribs > g.cribs
                        || (local_best_c.cribs == g.cribs && local_best_c.ioc > g.ioc)
                    {
                        *g = local_best_c;
                    }
                }
            });
        }
    });

    let ev_a = evals_a.load(Ordering::Relaxed);
    total_evals.fetch_add(ev_a, Ordering::Relaxed);
    let dur_a = t_a.elapsed().as_secs_f64();
    let ba_s = best_a_score.into_inner().unwrap();
    let ba_c = best_a_crib.into_inner().unwrap();
    println!("=== Family A: Wide Columnar (w=8..16) x Autokey (L=1..12) ===");
    println!("  Configs: {}, States: {}, Time: {:.2}s", tasks_a.len(), ev_a, dur_a);
    println!("  Best Score: cribs={}/24 ioc={:.4} score={:.2} | {}", ba_s.cribs, ba_s.ioc, ba_s.score, ba_s.desc);
    println!("    PT: {}", ba_s.pt);
    println!("  Best Crib:  cribs={}/24 ioc={:.4} score={:.2} | {}", ba_c.cribs, ba_c.ioc, ba_c.score, ba_c.desc);
    println!("    PT: {}\n", ba_c.pt);

    // ------------------------------------------------------------------------
    // FAMILY B: Wide Columnar (w = 8..=14) x Progressive Key (p=3..=12, delta=1..=25)
    // ------------------------------------------------------------------------
    let t_b = Instant::now();
    let mut tasks_b = Vec::new();
    for w in 8..=14usize {
        for p in 3..=12usize {
            for delta in 1..=25usize {
                for alpha in [AlphabetKind::Std, AlphabetKind::Kryptos] {
                    for mode in [CipherMode::Vig, CipherMode::Beau, CipherMode::Var] {
                        for order in [OrderKind::SubThenTrans, OrderKind::TransThenSub] {
                            tasks_b.push((w, p, delta, alpha, mode, order));
                        }
                    }
                }
            }
        }
    }

    let idx_b = AtomicUsize::new(0);
    let evals_b = AtomicU64::new(0);
    let best_b_score = Mutex::new(BestCandidate::empty());
    let best_b_crib = Mutex::new(BestCandidate::empty());

    thread::scope(|s| {
        for tid in 0..num_threads {
            let tasks_ref = &tasks_b;
            let idx_ref = &idx_b;
            let evals_ref = &evals_b;
            let ctx_ref = &ctx;
            let best_s_ref = &best_b_score;
            let best_c_ref = &best_b_crib;
            let hits_ref = &hits;

            s.spawn(move || {
                let mut rng = Rng::from_seed(0xB000_0000 + tid as u64);
                let mut local_evals = 0u64;
                let mut local_best_s = BestCandidate::empty();
                let mut local_best_c = BestCandidate::empty();

                loop {
                    let ti = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if ti >= tasks_ref.len() {
                        break;
                    }
                    let (w, p, delta, alpha, mode, order) = tasks_ref[ti];
                    let (restarts, steps) = if w <= 10 { (3, 1500) } else { (4, 2000) };

                    let mut pt_buf = [0u8; N];
                    let mut inv_map = [0usize; N];
                    let (best_perm, res, ev) = match order {
                        OrderKind::SubThenTrans => {
                            let mut shift = [0u8; N];
                            for i in 0..N {
                                shift[i] = (((i / p) * delta) % 26) as u8;
                            }
                            let (mut bp, mut br, mut e) = run_single_col_sa(w, restarts, steps, &mut rng, |inv| {
                                eval_prog_sub_trans(ctx_ref, alpha, mode, p, &shift, inv, None)
                            });
                            // Adaptive polish if promising
                            if br.cribs >= 18 && br.ioc >= 0.048 {
                                let (bp2, br2, e2) = run_single_col_sa(w, 4, 2000, &mut rng, |inv| {
                                    eval_prog_sub_trans(ctx_ref, alpha, mode, p, &shift, inv, None)
                                });
                                e += e2;
                                if br2.score > br.score {
                                    bp = bp2;
                                    br = br2;
                                }
                            }
                            build_col_inv_map(w, &bp, &mut inv_map);
                            eval_prog_sub_trans(ctx_ref, alpha, mode, p, &shift, &inv_map, Some(&mut pt_buf));
                            (bp, br, e)
                        }
                        OrderKind::TransThenSub => {
                            let pre = TransSubPrecomp::new_prog(ctx_ref, alpha, mode, p, delta);
                            let c_pt = &ctx_ref.crib_pt[alpha as usize];
                            let (mut bp, mut br, mut e) = run_single_col_sa(w, restarts, steps, &mut rng, |inv| {
                                pre.eval(c_pt, inv, None)
                            });
                            if br.cribs >= 18 && br.ioc >= 0.048 {
                                let (bp2, br2, e2) = run_single_col_sa(w, 4, 2000, &mut rng, |inv| {
                                    pre.eval(c_pt, inv, None)
                                });
                                e += e2;
                                if br2.score > br.score {
                                    bp = bp2;
                                    br = br2;
                                }
                            }
                            build_col_inv_map(w, &bp, &mut inv_map);
                            pre.eval(c_pt, &inv_map, Some(&mut pt_buf));
                            (bp, br, e)
                        }
                    };
                    local_evals += ev;

                    let is_hit = res.cribs >= 22 && res.ioc >= 0.055;
                    let better_s = res.score > local_best_s.score;
                    let better_c = res.cribs > local_best_c.cribs
                        || (res.cribs == local_best_c.cribs && res.ioc > local_best_c.ioc);

                    if is_hit || better_s || better_c {
                        let desc = format!(
                            "B: w={} Prog p={} d={} {} {} {} perm={:?}",
                            w,
                            p,
                            delta,
                            alpha.name(),
                            mode.name(),
                            order.name(),
                            &best_perm[..w]
                        );
                        let cand = BestCandidate {
                            desc,
                            cribs: res.cribs,
                            ioc: res.ioc,
                            score: res.score,
                            pt: ctx_ref.decode_str(alpha, &pt_buf),
                        };
                        if is_hit {
                            hits_ref.lock().unwrap().push(cand.clone());
                        }
                        if better_s {
                            local_best_s = cand.clone();
                        }
                        if better_c {
                            local_best_c = cand;
                        }
                    }
                }

                evals_ref.fetch_add(local_evals, Ordering::Relaxed);
                {
                    let mut g = best_s_ref.lock().unwrap();
                    if local_best_s.score > g.score {
                        *g = local_best_s;
                    }
                }
                {
                    let mut g = best_c_ref.lock().unwrap();
                    if local_best_c.cribs > g.cribs
                        || (local_best_c.cribs == g.cribs && local_best_c.ioc > g.ioc)
                    {
                        *g = local_best_c;
                    }
                }
            });
        }
    });

    let ev_b = evals_b.load(Ordering::Relaxed);
    total_evals.fetch_add(ev_b, Ordering::Relaxed);
    let dur_b = t_b.elapsed().as_secs_f64();
    let bb_s = best_b_score.into_inner().unwrap();
    let bb_c = best_b_crib.into_inner().unwrap();
    println!("=== Family B: Wide Columnar (w=8..14) x Progressive Key (p=3..12, d=1..25) ===");
    println!("  Configs: {}, States: {}, Time: {:.2}s", tasks_b.len(), ev_b, dur_b);
    println!("  Best Score: cribs={}/24 ioc={:.4} score={:.2} | {}", bb_s.cribs, bb_s.ioc, bb_s.score, bb_s.desc);
    println!("    PT: {}", bb_s.pt);
    println!("  Best Crib:  cribs={}/24 ioc={:.4} score={:.2} | {}", bb_c.cribs, bb_c.ioc, bb_c.score, bb_c.desc);
    println!("    PT: {}\n", bb_c.pt);

    // ------------------------------------------------------------------------
    // FAMILY C: Double Columnar ((7,7),(7,8),(8,7),(8,9),(7,14)) x Autokey (L=1..=10)
    // ------------------------------------------------------------------------
    let t_c = Instant::now();
    let pairs = [(7usize, 7usize), (7, 8), (8, 7), (8, 9), (7, 14)];
    let mut tasks_c = Vec::new();
    for &(w1, w2) in &pairs {
        for ak in [AutokeyKind::Plaintext, AutokeyKind::Ciphertext] {
            for l in 1..=10usize {
                for alpha in [AlphabetKind::Std, AlphabetKind::Kryptos] {
                    for mode in [CipherMode::Vig, CipherMode::Beau, CipherMode::Var] {
                        for order in [OrderKind::SubThenTrans, OrderKind::TransThenSub] {
                            tasks_c.push((w1, w2, ak, l, alpha, mode, order));
                        }
                    }
                }
            }
        }
    }

    let idx_c = AtomicUsize::new(0);
    let evals_c = AtomicU64::new(0);
    let best_c_score = Mutex::new(BestCandidate::empty());
    let best_c_crib = Mutex::new(BestCandidate::empty());

    thread::scope(|s| {
        for tid in 0..num_threads {
            let tasks_ref = &tasks_c;
            let idx_ref = &idx_c;
            let evals_ref = &evals_c;
            let ctx_ref = &ctx;
            let best_s_ref = &best_c_score;
            let best_c_ref = &best_c_crib;
            let hits_ref = &hits;

            s.spawn(move || {
                let mut rng = Rng::from_seed(0xC000_0000 + tid as u64);
                let mut local_evals = 0u64;
                let mut local_best_s = BestCandidate::empty();
                let mut local_best_c = BestCandidate::empty();

                loop {
                    let ti = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if ti >= tasks_ref.len() {
                        break;
                    }
                    let (w1, w2, ak, l, alpha, mode, order) = tasks_ref[ti];
                    let (restarts, steps) = if w2 >= 14 { (20, 7000) } else { (16, 6000) };

                    let mut pt_buf = [0u8; N];
                    let mut inv_map = [0usize; N];
                    let (bp1, bp2, res, ev) = match (ak, order) {
                        (AutokeyKind::Plaintext, OrderKind::SubThenTrans) => {
                            let (p1, p2, r, e) = run_double_col_sa(w1, w2, restarts, steps, &mut rng, |inv| {
                                eval_pt_ak_sub_trans(ctx_ref, alpha, mode, l, inv, None)
                            });
                            build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_map);
                            eval_pt_ak_sub_trans(ctx_ref, alpha, mode, l, &inv_map, Some(&mut pt_buf));
                            (p1, p2, r, e)
                        }
                        (AutokeyKind::Plaintext, OrderKind::TransThenSub) => {
                            let pre = TransSubPrecomp::new_pt_ak(ctx_ref, alpha, mode, l);
                            let c_pt = &ctx_ref.crib_pt[alpha as usize];
                            let (p1, p2, r, e) = run_double_col_sa(w1, w2, restarts, steps, &mut rng, |inv| {
                                pre.eval(c_pt, inv, None)
                            });
                            build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_map);
                            pre.eval(c_pt, &inv_map, Some(&mut pt_buf));
                            (p1, p2, r, e)
                        }
                        (AutokeyKind::Ciphertext, OrderKind::SubThenTrans) => {
                            let (p1, p2, r, e) = run_double_col_sa(w1, w2, restarts, steps, &mut rng, |inv| {
                                eval_ct_ak_sub_trans(ctx_ref, alpha, mode, l, inv, None)
                            });
                            build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_map);
                            eval_ct_ak_sub_trans(ctx_ref, alpha, mode, l, &inv_map, Some(&mut pt_buf));
                            (p1, p2, r, e)
                        }
                        (AutokeyKind::Ciphertext, OrderKind::TransThenSub) => {
                            let pre = CtAkTransSubPrecomp::new(ctx_ref, alpha, mode, l);
                            let c_pt = &ctx_ref.crib_pt[alpha as usize];
                            let (p1, p2, r, e) = run_double_col_sa(w1, w2, restarts, steps, &mut rng, |inv| {
                                pre.eval(c_pt, inv, None)
                            });
                            build_double_col_inv_map(w1, &p1, w2, &p2, &mut inv_map);
                            pre.eval(c_pt, &inv_map, Some(&mut pt_buf));
                            (p1, p2, r, e)
                        }
                    };
                    local_evals += ev;

                    let is_hit = res.cribs >= 22 && res.ioc >= 0.055;
                    let better_s = res.score > local_best_s.score;
                    let better_c = res.cribs > local_best_c.cribs
                        || (res.cribs == local_best_c.cribs && res.ioc > local_best_c.ioc);

                    if is_hit || better_s || better_c {
                        let desc = format!(
                            "C: Double({},{}) {} L={} {} {} {} p1={:?} p2={:?}",
                            w1,
                            w2,
                            ak.name(),
                            l,
                            alpha.name(),
                            mode.name(),
                            order.name(),
                            &bp1[..w1],
                            &bp2[..w2]
                        );
                        let cand = BestCandidate {
                            desc,
                            cribs: res.cribs,
                            ioc: res.ioc,
                            score: res.score,
                            pt: ctx_ref.decode_str(alpha, &pt_buf),
                        };
                        if is_hit {
                            hits_ref.lock().unwrap().push(cand.clone());
                        }
                        if better_s {
                            local_best_s = cand.clone();
                        }
                        if better_c {
                            local_best_c = cand;
                        }
                    }
                }

                evals_ref.fetch_add(local_evals, Ordering::Relaxed);
                {
                    let mut g = best_s_ref.lock().unwrap();
                    if local_best_s.score > g.score {
                        *g = local_best_s;
                    }
                }
                {
                    let mut g = best_c_ref.lock().unwrap();
                    if local_best_c.cribs > g.cribs
                        || (local_best_c.cribs == g.cribs && local_best_c.ioc > g.ioc)
                    {
                        *g = local_best_c;
                    }
                }
            });
        }
    });

    let ev_c = evals_c.load(Ordering::Relaxed);
    total_evals.fetch_add(ev_c, Ordering::Relaxed);
    let dur_c = t_c.elapsed().as_secs_f64();
    let bc_s = best_c_score.into_inner().unwrap();
    let bc_c = best_c_crib.into_inner().unwrap();
    println!("=== Family C: Double Columnar ((7,7),(7,8),(8,7),(8,9),(7,14)) x Autokey (L=1..10) ===");
    println!("  Configs: {}, States: {}, Time: {:.2}s", tasks_c.len(), ev_c, dur_c);
    println!("  Best Score: cribs={}/24 ioc={:.4} score={:.2} | {}", bc_s.cribs, bc_s.ioc, bc_s.score, bc_s.desc);
    println!("    PT: {}", bc_s.pt);
    println!("  Best Crib:  cribs={}/24 ioc={:.4} score={:.2} | {}", bc_c.cribs, bc_c.ioc, bc_c.score, bc_c.desc);
    println!("    PT: {}\n", bc_c.pt);

    let all_hits = hits.into_inner().unwrap();
    let grand_evals = total_evals.load(Ordering::Relaxed);
    let grand_dur = t_total.elapsed().as_secs_f64();

    println!("============================================================");
    println!("H38 SUMMARY");
    println!("  Total states evaluated: {} ({:.2}M states/sec)", grand_evals, (grand_evals as f64) / 1e6 / grand_dur);
    println!("  Total wall time:        {:.2}s", grand_dur);
    println!("  Hits (cribs>=22 && IoC>=0.055): {}", all_hits.len());
    for h in &all_hits {
        println!("    HIT: cribs={}/24 ioc={:.4} score={:.2} | {}", h.cribs, h.ioc, h.score, h.desc);
        println!("         PT: {}", h.pt);
    }
    println!("============================================================");
}
