use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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

struct Tables {
    ct_idx: [[u8; N]; 2],
    crib_pt_idx: [[u8; NUM_CRIBS]; 2],
    mono_ll: [[f64; 26]; 2],
    // For Trans->Sub: precomputed best monogram key for (alpha, mode, p, r)
    // and monogram score for each k in 0..26.
    // Indexed by [alpha][mode][p][r][k] where p in 0..=14, r in 0..14
    ts_coset_mono: Vec<f64>,
    ts_best_k: Vec<u8>,
}

const MAX_P: usize = 14;

impl Tables {
    fn new(ct_bytes: &[u8; N]) -> Self {
        let mut ct_idx = [[0u8; N]; 2];
        let mut crib_pt_idx = [[0u8; NUM_CRIBS]; 2];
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
                crib_pt_idx[a_i][i] = char_to_idx[CRIB_BYTES[i] as usize];
            }
        }

        // Precompute Trans->Sub coset monogram sums
        let stride_r = 26;
        let stride_p = MAX_P * stride_r;
        let stride_m = (MAX_P + 1) * stride_p;
        let stride_a = 3 * stride_m;
        let mut ts_coset_mono = vec![0.0f64; 2 * stride_a];
        let mut ts_best_k = vec![0u8; 2 * 3 * (MAX_P + 1) * MAX_P];

        for a_i in 0..2 {
            for m_i in 0..3 {
                for p in 3..=MAX_P {
                    for r in 0..p {
                        let mut best_k = 0u8;
                        let mut best_s = f64::NEG_INFINITY;
                        for k in 0..26u8 {
                            let mut s = 0.0f64;
                            let mut pos = r;
                            while pos < N {
                                let c = ct_idx[a_i][pos];
                                let pt = decrypt_val(c, k, m_i);
                                s += mono_ll[a_i][pt as usize];
                                pos += p;
                            }
                            let idx = a_i * stride_a + m_i * stride_m + p * stride_p + r * stride_r + k as usize;
                            ts_coset_mono[idx] = s;
                            if s > best_s {
                                best_s = s;
                                best_k = k;
                            }
                        }
                        let bk_idx = ((a_i * 3 + m_i) * (MAX_P + 1) + p) * MAX_P + r;
                        ts_best_k[bk_idx] = best_k;
                    }
                }
            }
        }

        Self {
            ct_idx,
            crib_pt_idx,
            mono_ll,
            ts_coset_mono,
            ts_best_k,
        }
    }

    #[inline(always)]
    fn get_ts_coset_mono(&self, a_i: usize, m_i: usize, p: usize, r: usize, k: usize) -> f64 {
        let stride_r = 26;
        let stride_p = MAX_P * stride_r;
        let stride_m = (MAX_P + 1) * stride_p;
        let stride_a = 3 * stride_m;
        self.ts_coset_mono[a_i * stride_a + m_i * stride_m + p * stride_p + r * stride_r + k]
    }

    #[inline(always)]
    fn get_ts_best_k(&self, a_i: usize, m_i: usize, p: usize, r: usize) -> u8 {
        self.ts_best_k[((a_i * 3 + m_i) * (MAX_P + 1) + p) * MAX_P + r]
    }
}

#[inline(always)]
fn recover_key_val(c: u8, p: u8, mode: usize) -> u8 {
    match mode {
        0 => (c + 26 - p) % 26, // Vig: c = p + k => k = c - p
        1 => (c + p) % 26,      // Beau: c = k - p => k = c + p
        _ => (p + 26 - c) % 26, // Var: c = p - k => k = p - c
    }
}

#[inline(always)]
fn decrypt_val(c: u8, k: u8, mode: usize) -> u8 {
    match mode {
        0 => (c + 26 - k) % 26, // Vig: p = c - k
        1 => (k + 26 - c) % 26, // Beau: p = k - c
        _ => (c + k) % 26,      // Var: p = c + k
    }
}

#[inline(always)]
fn encrypt_val(p: u8, k: u8, mode: usize) -> u8 {
    match mode {
        0 => (p + k) % 26,      // Vig: c = p + k
        1 => (k + 26 - p) % 26, // Beau: c = k - p
        _ => (p + 26 - k) % 26, // Var: c = p - k
    }
}

#[inline(always)]
fn build_inv_map(w: usize, perm: &[u8], inv: &mut [u8; N]) {
    let base_len = N / w;
    let rem = N % w;
    let mut offset = 0usize;
    for rank in 0..w {
        let col = perm[rank] as usize;
        let col_len = base_len + usize::from(col < rem);
        let mut pos = col;
        for r in 0..col_len {
            inv[pos] = (offset + r) as u8;
            pos += w;
        }
        offset += col_len;
    }
}

#[inline(always)]
fn compose_inv_maps(inv1: &[u8; N], inv2: &[u8; N], out: &mut [u8; N]) {
    for i in 0..N {
        out[i] = inv2[inv1[i] as usize];
    }
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline(always)]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn shuffle(&mut self, slice: &mut [u8]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[inline(always)]
fn mutate_perm(perm: &mut [u8], w: usize, rng: &mut Rng) {
    let op = rng.next_usize(20);
    let i = rng.next_usize(w);
    let mut j = rng.next_usize(w - 1);
    if j >= i {
        j += 1;
    }
    if op < 12 {
        // 60%: swap
        perm.swap(i, j);
    } else if op < 17 {
        // 25%: insert / shift
        if i < j {
            perm[i..=j].rotate_left(1);
        } else {
            perm[j..=i].rotate_right(1);
        }
    } else {
        // 15%: reverse segment
        let (a, b) = if i < j { (i, j) } else { (j, i) };
        perm[a..=b].reverse();
    }
}

/// Fast evaluation during SA inner loop.
/// Returns (score, crib_matches).
#[inline(always)]
fn eval_fast(
    tables: &Tables,
    inv: &[u8; N],
    p: usize,
    a_i: usize,
    m_i: usize,
    order: OrderKind,
) -> (f64, u8) {
    let ct = &tables.ct_idx[a_i];
    let crib_pt = &tables.crib_pt_idx[a_i];
    let mono = &tables.mono_ll[a_i];

    let mut votes = [[0u8; 26]; MAX_P];
    let mut best_cnt = [0u8; MAX_P];
    let mut best_k = [0u8; MAX_P];

    match order {
        OrderKind::SubThenTrans => {
            for ci in 0..NUM_CRIBS {
                let pos = CRIB_POS[ci];
                let r = pos % p;
                let m_ch = ct[inv[pos] as usize];
                let k = recover_key_val(m_ch, crib_pt[ci], m_i) as usize;
                let v = votes[r][k] + 1;
                votes[r][k] = v;
                if v > best_cnt[r] {
                    best_cnt[r] = v;
                    best_k[r] = k as u8;
                }
            }
            let mut crib_matches = 0u8;
            for r in 0..p {
                crib_matches += best_cnt[r];
            }

            // Compute periodic IoC of M = T^-1(C) at period p AND monogram + IoC of P
            let mut pt_counts = [0u8; 26];
            let mut pt_pairs = 0u32;
            let mut mono_sum = 0.0f64;

            let mut coset_counts = [[0u8; 26]; MAX_P];
            let mut coset_pairs = [0u32; MAX_P];
            let mut coset_lens = [0u32; MAX_P];

            for i in 0..N {
                let r = i % p;
                let m_ch = ct[inv[i] as usize];
                let cc = coset_counts[r][m_ch as usize];
                coset_pairs[r] += cc as u32;
                coset_counts[r][m_ch as usize] = cc + 1;
                coset_lens[r] += 1;

                let pt = decrypt_val(m_ch, best_k[r], m_i) as usize;
                let pc = pt_counts[pt];
                pt_pairs += pc as u32;
                pt_counts[pt] = pc + 1;
                mono_sum += mono[pt];
            }

            let mut pioc_sum = 0.0f64;
            for r in 0..p {
                let len = coset_lens[r];
                if len >= 2 {
                    pioc_sum += (2.0 * coset_pairs[r] as f64) / ((len * (len - 1)) as f64);
                }
            }
            let pioc = pioc_sum / (p as f64);
            let ioc = (2.0 * pt_pairs as f64) / ((N * (N - 1)) as f64);
            let mono_avg = mono_sum / (N as f64);

            // Score: cribs (0..24) + periodic IoC bonus + plaintext IoC bonus + monogram bonus
            let score = (crib_matches as f64) + 25.0 * pioc + 15.0 * ioc + 1.2 * (mono_avg + 3.8);
            (score, crib_matches)
        }
        OrderKind::TransThenSub => {
            for ci in 0..NUM_CRIBS {
                let pos = CRIB_POS[ci];
                let j = inv[pos] as usize;
                let r = j % p;
                let c_ch = ct[j];
                let k = recover_key_val(c_ch, crib_pt[ci], m_i) as usize;
                let v = votes[r][k] + 1;
                votes[r][k] = v;
                if v > best_cnt[r] {
                    best_cnt[r] = v;
                    best_k[r] = k as u8;
                }
            }
            let mut crib_matches = 0u8;
            let mut mono_sum = 0.0f64;
            for r in 0..p {
                crib_matches += best_cnt[r];
                if best_cnt[r] == 0 {
                    best_k[r] = tables.get_ts_best_k(a_i, m_i, p, r);
                }
                mono_sum += tables.get_ts_coset_mono(a_i, m_i, p, r, best_k[r] as usize);
            }

            // IoC of P equals IoC of M = Sub^-1(C)
            let mut pt_counts = [0u8; 26];
            let mut pt_pairs = 0u32;
            for j in 0..N {
                let r = j % p;
                let pt = decrypt_val(ct[j], best_k[r], m_i) as usize;
                let pc = pt_counts[pt];
                pt_pairs += pc as u32;
                pt_counts[pt] = pc + 1;
            }
            let ioc = (2.0 * pt_pairs as f64) / ((N * (N - 1)) as f64);
            let mono_avg = mono_sum / (N as f64);

            let score = (crib_matches as f64) + 35.0 * ioc + 1.2 * (mono_avg + 3.8);
            (score, crib_matches)
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
struct Candidate {
    label: String,
    p: usize,
    alpha: AlphabetKind,
    mode: CipherMode,
    order: OrderKind,
    cribs: u8,
    ioc: f64,
    mono_ll: f64,
    score: f64,
    key_str: String,
    perm_str: String,
    plaintext: String,
}

/// Exact key tie-breaking & full plaintext decryption + verification.
fn refine_candidate(
    tables: &Tables,
    inv: &[u8; N],
    p: usize,
    alpha: AlphabetKind,
    mode: CipherMode,
    order: OrderKind,
    label: &str,
    perm_str: String,
) -> Candidate {
    let a_i = alpha as usize;
    let m_i = mode as usize;
    let ct = &tables.ct_idx[a_i];
    let crib_pt = &tables.crib_pt_idx[a_i];
    let mono = &tables.mono_ll[a_i];
    let ab = alpha.bytes();

    let mut votes = [[0u8; 26]; MAX_P];
    let mut max_v = [0u8; MAX_P];

    match order {
        OrderKind::SubThenTrans => {
            for ci in 0..NUM_CRIBS {
                let pos = CRIB_POS[ci];
                let r = pos % p;
                let m_ch = ct[inv[pos] as usize];
                let k = recover_key_val(m_ch, crib_pt[ci], m_i) as usize;
                votes[r][k] += 1;
                if votes[r][k] > max_v[r] {
                    max_v[r] = votes[r][k];
                }
            }
        }
        OrderKind::TransThenSub => {
            for ci in 0..NUM_CRIBS {
                let pos = CRIB_POS[ci];
                let j = inv[pos] as usize;
                let r = j % p;
                let c_ch = ct[j];
                let k = recover_key_val(c_ch, crib_pt[ci], m_i) as usize;
                votes[r][k] += 1;
                if votes[r][k] > max_v[r] {
                    max_v[r] = votes[r][k];
                }
            }
        }
    }

    // Break ties by English monogram log-likelihood on each coset
    let mut best_k = [0u8; MAX_P];
    for r in 0..p {
        let mut bk = 0u8;
        let mut bs = f64::NEG_INFINITY;
        for k in 0..26u8 {
            if votes[r][k as usize] != max_v[r] {
                continue;
            }
            let s = match order {
                OrderKind::SubThenTrans => {
                    let mut acc = 0.0f64;
                    let mut pos = r;
                    while pos < N {
                        let pt = decrypt_val(ct[inv[pos] as usize], k, m_i) as usize;
                        acc += mono[pt];
                        pos += p;
                    }
                    acc
                }
                OrderKind::TransThenSub => tables.get_ts_coset_mono(a_i, m_i, p, r, k as usize),
            };
            if s > bs {
                bs = s;
                bk = k;
            }
        }
        best_k[r] = bk;
    }

    let mut pt_bytes = [0u8; N];
    let mut pt_counts = [0u32; 26];
    let mut mono_sum = 0.0f64;

    for i in 0..N {
        let pt_idx = match order {
            OrderKind::SubThenTrans => {
                let m_ch = ct[inv[i] as usize];
                decrypt_val(m_ch, best_k[i % p], m_i) as usize
            }
            OrderKind::TransThenSub => {
                let j = inv[i] as usize;
                decrypt_val(ct[j], best_k[j % p], m_i) as usize
            }
        };
        pt_counts[pt_idx] += 1;
        mono_sum += mono[pt_idx];
        pt_bytes[i] = ab[pt_idx];
    }

    let mut cribs = 0u8;
    for ci in 0..NUM_CRIBS {
        if pt_bytes[CRIB_POS[ci]] == CRIB_BYTES[ci] {
            cribs += 1;
        }
    }
    let pairs: u32 = pt_counts.iter().map(|&c| c * c.saturating_sub(1)).sum();
    let ioc = (pairs as f64) / ((N * (N - 1)) as f64);
    let mono_ll = mono_sum / (N as f64);
    let score = (cribs as f64) + 35.0 * ioc + 1.2 * (mono_ll + 3.8);

    let key_str: String = (0..p).map(|r| ab[best_k[r] as usize] as char).collect();
    let plaintext = String::from_utf8(pt_bytes.to_vec()).unwrap();

    Candidate {
        label: label.to_string(),
        p,
        alpha,
        mode,
        order,
        cribs,
        ioc,
        mono_ll,
        score,
        key_str,
        perm_str,
        plaintext,
    }
}

fn run_self_test() {
    // Construct a synthetic 97-char English-like plaintext with official cribs at 21..34 and 63..74
    let synth_pt_str = "THEQUICKBROWNFOXJUMPSEASTNORTHEASTINTHEGARDENWITHALITTLEBLUEBIRBERLINCLOCKANDTHEWEATHERISVERYGOOD";
    assert_eq!(synth_pt_str.len(), N);
    let synth_pt: [u8; N] = synth_pt_str.as_bytes().try_into().unwrap();
    for ci in 0..NUM_CRIBS {
        assert_eq!(synth_pt[CRIB_POS[ci]], CRIB_BYTES[ci]);
    }

    // Test 1: Wide Columnar w=10, p=7, KRYPTOS, Beau, Sub->Trans
    let w = 10usize;
    let p = 7usize;
    let perm: [u8; 10] = [4, 1, 9, 0, 7, 2, 8, 3, 6, 5];
    let key = b"PALIMPS";
    let alpha = AlphabetKind::Kryptos;
    let mode = CipherMode::Beau;
    let ab = alpha.bytes();
    let mut c2i = [0u8; 256];
    for (idx, &ch) in ab.iter().enumerate() {
        c2i[ch as usize] = idx as u8;
    }

    // Sub->Trans encrypt
    let mut mid = [0u8; N];
    for i in 0..N {
        let pv = c2i[synth_pt[i] as usize];
        let kv = c2i[key[i % p] as usize];
        mid[i] = ab[encrypt_val(pv, kv, mode as usize) as usize];
    }
    let mut inv = [0u8; N];
    build_inv_map(w, &perm, &mut inv);
    let mut ct = [0u8; N];
    for i in 0..N {
        ct[inv[i] as usize] = mid[i];
    }
    let tables = Tables::new(&ct);
    let cand = refine_candidate(&tables, &inv, p, alpha, mode, OrderKind::SubThenTrans, "test1", format!("{:?}", perm));
    assert_eq!(cand.cribs, 24, "Self-test 1 failed cribs");
    assert_eq!(cand.plaintext, synth_pt_str, "Self-test 1 failed plaintext");

    // Test 2: Double Columnar (7, 8), p=6, STD, Vig, Trans->Sub
    let w1 = 7usize;
    let w2 = 8usize;
    let perm1: [u8; 7] = [3, 0, 6, 2, 5, 1, 4];
    let perm2: [u8; 8] = [5, 2, 7, 0, 4, 1, 6, 3];
    let key2 = b"KRYPTO";
    let alpha2 = AlphabetKind::Std;
    let mode2 = CipherMode::Vig;
    let ab2 = alpha2.bytes();
    let mut c2i2 = [0u8; 256];
    for (idx, &ch) in ab2.iter().enumerate() {
        c2i2[ch as usize] = idx as u8;
    }
    let mut inv1 = [0u8; N];
    let mut inv2 = [0u8; N];
    let mut inv_both = [0u8; N];
    build_inv_map(w1, &perm1, &mut inv1);
    build_inv_map(w2, &perm2, &mut inv2);
    compose_inv_maps(&inv1, &inv2, &mut inv_both);

    // Trans->Sub encrypt: M[inv_both[i]] = P[i], C[j] = Enc(M[j], K[j%p])
    let mut m_trans = [0u8; N];
    for i in 0..N {
        m_trans[inv_both[i] as usize] = synth_pt[i];
    }
    let mut ct2 = [0u8; N];
    for j in 0..N {
        let pv = c2i2[m_trans[j] as usize];
        let kv = c2i2[key2[j % 6] as usize];
        ct2[j] = ab2[encrypt_val(pv, kv, mode2 as usize) as usize];
    }
    let tables2 = Tables::new(&ct2);
    let cand2 = refine_candidate(&tables2, &inv_both, 6, alpha2, mode2, OrderKind::TransThenSub, "test2", "d".to_string());
    assert_eq!(cand2.cribs, 24, "Self-test 2 failed cribs");
    assert_eq!(cand2.plaintext, synth_pt_str, "Self-test 2 failed plaintext");

    println!("[Self-Test] Passed (Single Sub->Trans 24/24 IoC={:.4}, Double Trans->Sub 24/24 IoC={:.4})", cand.ioc, cand2.ioc);
}

#[derive(Clone, Copy)]
enum Job {
    Single {
        w: usize,
        p: usize,
        alpha: AlphabetKind,
        mode: CipherMode,
        order: OrderKind,
        restarts: usize,
        steps: usize,
        seed: u64,
    },
    Double {
        w1: usize,
        w2: usize,
        p: usize,
        alpha: AlphabetKind,
        mode: CipherMode,
        order: OrderKind,
        restarts: usize,
        steps: usize,
        seed: u64,
    },
}

fn is_better(a: &Candidate, b: &Candidate) -> bool {
    if a.cribs != b.cribs {
        a.cribs > b.cribs
    } else {
        a.ioc > b.ioc
    }
}

fn run_single_sa(
    tables: &Tables,
    w: usize,
    p: usize,
    alpha: AlphabetKind,
    mode: CipherMode,
    order: OrderKind,
    restarts: usize,
    steps: usize,
    seed: u64,
    eval_counter: &AtomicU64,
    hits: &Mutex<Vec<Candidate>>,
) -> Candidate {
    let a_i = alpha as usize;
    let m_i = mode as usize;
    let mut rng = Rng::new(seed);
    let mut perm = [0u8; 16];
    let mut best_perm = [0u8; 16];
    let mut inv = [0u8; N];

    let mut best_score_global = f64::NEG_INFINITY;
    let mut best_cribs_global = 0u8;
    let mut best_cand: Option<Candidate> = None;

    let t_start = 1.6f64;
    let t_end = 0.08f64;
    let decay = (t_end / t_start).powf(1.0 / (steps as f64));
    let mut local_evals = 0u64;

    let label = format!("w={}", w);

    for _restart in 0..restarts {
        for i in 0..w {
            perm[i] = i as u8;
        }
        rng.shuffle(&mut perm[..w]);
        build_inv_map(w, &perm[..w], &mut inv);
        let (mut cur_score, mut cur_cribs) = eval_fast(tables, &inv, p, a_i, m_i, order);
        local_evals += 1;

        let mut restart_best_score = cur_score;
        let mut restart_best_perm = perm;

        let mut temp = t_start;
        for _step in 0..steps {
            let saved = perm;
            mutate_perm(&mut perm[..w], w, &mut rng);
            build_inv_map(w, &perm[..w], &mut inv);
            let (new_score, new_cribs) = eval_fast(tables, &inv, p, a_i, m_i, order);
            local_evals += 1;

            let delta = new_score - cur_score;
            if delta >= 0.0 || rng.next_f64() < (delta / temp).exp() {
                cur_score = new_score;
                cur_cribs = new_cribs;
                if cur_score > restart_best_score {
                    restart_best_score = cur_score;
                    restart_best_perm = perm;
                }
                if cur_cribs >= 22 {
                    let cand = refine_candidate(
                        tables,
                        &inv,
                        p,
                        alpha,
                        mode,
                        order,
                        &label,
                        format!("{:?}", &perm[..w]),
                    );
                    if cand.cribs >= 22 && cand.ioc >= 0.055 {
                        hits.lock().unwrap().push(cand.clone());
                    }
                    if best_cand.as_ref().map_or(true, |b| is_better(&cand, b)) {
                        best_cand = Some(cand);
                    }
                }
            } else {
                perm = saved;
            }
            temp *= decay;
        }

        if restart_best_score > best_score_global || cur_cribs > best_cribs_global {
            best_score_global = restart_best_score;
            best_cribs_global = best_cribs_global.max(cur_cribs);
            best_perm = restart_best_perm;
            build_inv_map(w, &best_perm[..w], &mut inv);
            let cand = refine_candidate(
                tables,
                &inv,
                p,
                alpha,
                mode,
                order,
                &label,
                format!("{:?}", &best_perm[..w]),
            );
            if cand.cribs >= 22 && cand.ioc >= 0.055 {
                hits.lock().unwrap().push(cand.clone());
            }
            if best_cand.as_ref().map_or(true, |b| is_better(&cand, b)) {
                best_cand = Some(cand);
            }
        }
    }

    eval_counter.fetch_add(local_evals, Ordering::Relaxed);
    best_cand.unwrap_or_else(|| {
        build_inv_map(w, &best_perm[..w], &mut inv);
        refine_candidate(
            tables,
            &inv,
            p,
            alpha,
            mode,
            order,
            &label,
            format!("{:?}", &best_perm[..w]),
        )
    })
}

fn run_double_sa(
    tables: &Tables,
    w1: usize,
    w2: usize,
    p: usize,
    alpha: AlphabetKind,
    mode: CipherMode,
    order: OrderKind,
    restarts: usize,
    steps: usize,
    seed: u64,
    eval_counter: &AtomicU64,
    hits: &Mutex<Vec<Candidate>>,
) -> Candidate {
    let a_i = alpha as usize;
    let m_i = mode as usize;
    let mut rng = Rng::new(seed);
    let mut perm1 = [0u8; 16];
    let mut perm2 = [0u8; 16];
    let mut best_perm1 = [0u8; 16];
    let mut best_perm2 = [0u8; 16];
    let mut inv1 = [0u8; N];
    let mut inv2 = [0u8; N];
    let mut inv_both = [0u8; N];

    let mut best_score_global = f64::NEG_INFINITY;
    let mut best_cand: Option<Candidate> = None;

    let t_start = 1.6f64;
    let t_end = 0.08f64;
    let decay = (t_end / t_start).powf(1.0 / (steps as f64));
    let mut local_evals = 0u64;

    let label = format!("({},{})", w1, w2);

    for _restart in 0..restarts {
        for i in 0..w1 {
            perm1[i] = i as u8;
        }
        for i in 0..w2 {
            perm2[i] = i as u8;
        }
        rng.shuffle(&mut perm1[..w1]);
        rng.shuffle(&mut perm2[..w2]);
        build_inv_map(w1, &perm1[..w1], &mut inv1);
        build_inv_map(w2, &perm2[..w2], &mut inv2);
        compose_inv_maps(&inv1, &inv2, &mut inv_both);

        let (mut cur_score, _cur_cribs) = eval_fast(tables, &inv_both, p, a_i, m_i, order);
        local_evals += 1;

        let mut restart_best_score = cur_score;
        let mut restart_best_p1 = perm1;
        let mut restart_best_p2 = perm2;

        let mut temp = t_start;
        for _step in 0..steps {
            let mut_first = (rng.next_u64() & 1) == 0;
            let saved_p1 = perm1;
            let saved_p2 = perm2;
            let saved_inv1 = inv1;
            let saved_inv2 = inv2;

            if mut_first {
                mutate_perm(&mut perm1[..w1], w1, &mut rng);
                build_inv_map(w1, &perm1[..w1], &mut inv1);
            } else {
                mutate_perm(&mut perm2[..w2], w2, &mut rng);
                build_inv_map(w2, &perm2[..w2], &mut inv2);
            }
            compose_inv_maps(&inv1, &inv2, &mut inv_both);

            let (new_score, new_cribs) = eval_fast(tables, &inv_both, p, a_i, m_i, order);
            local_evals += 1;

            let delta = new_score - cur_score;
            if delta >= 0.0 || rng.next_f64() < (delta / temp).exp() {
                cur_score = new_score;
                if cur_score > restart_best_score {
                    restart_best_score = cur_score;
                    restart_best_p1 = perm1;
                    restart_best_p2 = perm2;
                }
                if new_cribs >= 22 {
                    let cand = refine_candidate(
                        tables,
                        &inv_both,
                        p,
                        alpha,
                        mode,
                        order,
                        &label,
                        format!("{:?}|{:?}", &perm1[..w1], &perm2[..w2]),
                    );
                    if cand.cribs >= 22 && cand.ioc >= 0.055 {
                        hits.lock().unwrap().push(cand.clone());
                    }
                    if best_cand.as_ref().map_or(true, |b| is_better(&cand, b)) {
                        best_cand = Some(cand);
                    }
                }
            } else {
                if mut_first {
                    perm1 = saved_p1;
                    inv1 = saved_inv1;
                } else {
                    perm2 = saved_p2;
                    inv2 = saved_inv2;
                }
            }
            temp *= decay;
        }

        if restart_best_score > best_score_global {
            best_score_global = restart_best_score;
            best_perm1 = restart_best_p1;
            best_perm2 = restart_best_p2;
            build_inv_map(w1, &best_perm1[..w1], &mut inv1);
            build_inv_map(w2, &best_perm2[..w2], &mut inv2);
            compose_inv_maps(&inv1, &inv2, &mut inv_both);
            let cand = refine_candidate(
                tables,
                &inv_both,
                p,
                alpha,
                mode,
                order,
                &label,
                format!("{:?}|{:?}", &best_perm1[..w1], &best_perm2[..w2]),
            );
            if cand.cribs >= 22 && cand.ioc >= 0.055 {
                hits.lock().unwrap().push(cand.clone());
            }
            if best_cand.as_ref().map_or(true, |b| is_better(&cand, b)) {
                best_cand = Some(cand);
            }
        }
    }

    eval_counter.fetch_add(local_evals, Ordering::Relaxed);
    best_cand.unwrap_or_else(|| {
        build_inv_map(w1, &best_perm1[..w1], &mut inv1);
        build_inv_map(w2, &best_perm2[..w2], &mut inv2);
        compose_inv_maps(&inv1, &inv2, &mut inv_both);
        refine_candidate(
            tables,
            &inv_both,
            p,
            alpha,
            mode,
            order,
            &label,
            format!("{:?}|{:?}", &best_perm1[..w1], &best_perm2[..w2]),
        )
    })
}

fn main() {
    let ct_bytes: [u8; N] = K4_CT_STR.as_bytes().try_into().unwrap();
    assert_eq!(ct_bytes.len(), N);
    assert_eq!(&K4_CT_STR[21..34], "FLRVQQPRNGKSS");
    assert_eq!(&K4_CT_STR[63..74], "NYPVTTMZFPK");

    println!("=== Experiment H27: Rust High-Speed SA (Wide Columnar w=8..16 & Double Columnar) ===");
    run_self_test();

    let tables = Arc::new(Tables::new(&ct_bytes));
    let num_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    println!("Threads: {}", num_threads);

    let mut jobs: Vec<Job> = Vec::new();
    let mut seed_counter: u64 = 0x2026_0027_0000_0001;

    // Part A: Wide Columnar w=8..16, p=3..14, STD/KRYPTOS, Vig/Beau/Var, Sub->Trans & Trans->Sub
    // 9 * 12 * 2 * 3 * 2 = 1296 configs
    let single_restarts = 4usize;
    let single_steps = 25_000usize; // 100k evals per config -> ~129.6M evals total
    for w in 8..=16usize {
        for p in 3..=14usize {
            for alpha in [AlphabetKind::Std, AlphabetKind::Kryptos] {
                for mode in [CipherMode::Vig, CipherMode::Beau, CipherMode::Var] {
                    for order in [OrderKind::SubThenTrans, OrderKind::TransThenSub] {
                        seed_counter = seed_counter.wrapping_add(1);
                        jobs.push(Job::Single {
                            w,
                            p,
                            alpha,
                            mode,
                            order,
                            restarts: single_restarts,
                            steps: single_steps,
                            seed: seed_counter,
                        });
                    }
                }
            }
        }
    }

    // Part B: Double Columnar pairs, p=4..12, STD/KRYPTOS, Vig/Beau/Var, Sub->Trans & Trans->Sub
    // 6 * 9 * 2 * 3 * 2 = 648 configs
    let double_pairs = [(7usize, 7usize), (7, 8), (8, 7), (8, 9), (9, 10), (7, 14)];
    let double_restarts = 6usize;
    let double_steps = 30_000usize; // 180k evals per config -> ~116.6M evals total
    for &(w1, w2) in &double_pairs {
        for p in 4..=12usize {
            for alpha in [AlphabetKind::Std, AlphabetKind::Kryptos] {
                for mode in [CipherMode::Vig, CipherMode::Beau, CipherMode::Var] {
                    for order in [OrderKind::SubThenTrans, OrderKind::TransThenSub] {
                        seed_counter = seed_counter.wrapping_add(1);
                        jobs.push(Job::Double {
                            w1,
                            w2,
                            p,
                            alpha,
                            mode,
                            order,
                            restarts: double_restarts,
                            steps: double_steps,
                            seed: seed_counter,
                        });
                    }
                }
            }
        }
    }

    let total_jobs = jobs.len();
    let jobs = Arc::new(jobs);
    let next_job = Arc::new(AtomicU64::new(0));
    let eval_counter = Arc::new(AtomicU64::new(0));
    let hits: Arc<Mutex<Vec<Candidate>>> = Arc::new(Mutex::new(Vec::new()));
    let results: Arc<Mutex<Vec<Candidate>>> = Arc::new(Mutex::new(Vec::with_capacity(total_jobs)));

    let start = Instant::now();
    let mut handles = Vec::with_capacity(num_threads);

    for _ in 0..num_threads {
        let tables = Arc::clone(&tables);
        let jobs = Arc::clone(&jobs);
        let next_job = Arc::clone(&next_job);
        let eval_counter = Arc::clone(&eval_counter);
        let hits = Arc::clone(&hits);
        let results = Arc::clone(&results);

        handles.push(thread::spawn(move || {
            let mut local_results = Vec::new();
            loop {
                let idx = next_job.fetch_add(1, Ordering::Relaxed) as usize;
                if idx >= jobs.len() {
                    break;
                }
                let cand = match jobs[idx] {
                    Job::Single { w, p, alpha, mode, order, restarts, steps, seed } => {
                        run_single_sa(&tables, w, p, alpha, mode, order, restarts, steps, seed, &eval_counter, &hits)
                    }
                    Job::Double { w1, w2, p, alpha, mode, order, restarts, steps, seed } => {
                        run_double_sa(&tables, w1, w2, p, alpha, mode, order, restarts, steps, seed, &eval_counter, &hits)
                    }
                };
                local_results.push(cand);
            }
            results.lock().unwrap().extend(local_results);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let elapsed = start.elapsed().as_secs_f64();
    let total_evals = eval_counter.load(Ordering::Relaxed);
    let all_results = results.lock().unwrap();
    let all_hits = hits.lock().unwrap();

    println!(
        "\nCompleted {} configs ({} states evaluated) in {:.2}s ({:.2}M states/sec)\n",
        total_jobs,
        total_evals,
        elapsed,
        (total_evals as f64) / elapsed / 1e6
    );

    println!("--- Part A: Best per Wide Columnar Width (w=8..16) ---");
    for w in 8..=16usize {
        let lbl = format!("w={}", w);
        let best_crib = all_results
            .iter()
            .filter(|c| c.label == lbl)
            .max_by(|a, b| {
                a.cribs
                    .cmp(&b.cribs)
                    .then_with(|| a.ioc.partial_cmp(&b.ioc).unwrap())
            })
            .unwrap();
        let best_ioc = all_results
            .iter()
            .filter(|c| c.label == lbl)
            .max_by(|a, b| a.ioc.partial_cmp(&b.ioc).unwrap())
            .unwrap();
        println!(
            "  {:4} | best_crib={:2}/24 IoC={:.4} mono={:.3} [p={:2} {:7} {:4} {:10} key={}] PT={}...",
            lbl,
            best_crib.cribs,
            best_crib.ioc,
            best_crib.mono_ll,
            best_crib.p,
            best_crib.alpha.name(),
            best_crib.mode.name(),
            best_crib.order.name(),
            best_crib.key_str,
            &best_crib.plaintext[..40]
        );
        if best_ioc.ioc > best_crib.ioc + 0.005 {
            println!(
                "       | best_ioc ={:.4} crib={:2}/24 mono={:.3} [p={:2} {:7} {:4} {:10} key={}]",
                best_ioc.ioc,
                best_ioc.cribs,
                best_ioc.mono_ll,
                best_ioc.p,
                best_ioc.alpha.name(),
                best_ioc.mode.name(),
                best_ioc.order.name(),
                best_ioc.key_str
            );
        }
    }

    println!("\n--- Part B: Best per Double Columnar Pair ---");
    for &(w1, w2) in &double_pairs {
        let lbl = format!("({},{})", w1, w2);
        let best_crib = all_results
            .iter()
            .filter(|c| c.label == lbl)
            .max_by(|a, b| {
                a.cribs
                    .cmp(&b.cribs)
                    .then_with(|| a.ioc.partial_cmp(&b.ioc).unwrap())
            })
            .unwrap();
        let best_ioc = all_results
            .iter()
            .filter(|c| c.label == lbl)
            .max_by(|a, b| a.ioc.partial_cmp(&b.ioc).unwrap())
            .unwrap();
        println!(
            "  {:6} | best_crib={:2}/24 IoC={:.4} mono={:.3} [p={:2} {:7} {:4} {:10} key={}] PT={}...",
            lbl,
            best_crib.cribs,
            best_crib.ioc,
            best_crib.mono_ll,
            best_crib.p,
            best_crib.alpha.name(),
            best_crib.mode.name(),
            best_crib.order.name(),
            best_crib.key_str,
            &best_crib.plaintext[..40]
        );
        if best_ioc.ioc > best_crib.ioc + 0.005 {
            println!(
                "         | best_ioc ={:.4} crib={:2}/24 mono={:.3} [p={:2} {:7} {:4} {:10} key={}]",
                best_ioc.ioc,
                best_ioc.cribs,
                best_ioc.mono_ll,
                best_ioc.p,
                best_ioc.alpha.name(),
                best_ioc.mode.name(),
                best_ioc.order.name(),
                best_ioc.key_str
            );
        }
    }

    let global_best_crib = all_results
        .iter()
        .max_by(|a, b| {
            a.cribs
                .cmp(&b.cribs)
                .then_with(|| a.ioc.partial_cmp(&b.ioc).unwrap())
        })
        .unwrap();
    let global_best_ioc = all_results
        .iter()
        .max_by(|a, b| a.ioc.partial_cmp(&b.ioc).unwrap())
        .unwrap();

    println!("\n--- High-Confidence Hits (cribs >= 22 AND IoC >= 0.055) ---");
    if all_hits.is_empty() {
        println!("  NONE (0 hits)");
    } else {
        // Deduplicate by plaintext
        let mut sorted_hits = all_hits.clone();
        sorted_hits.sort_by(|a, b| {
            b.cribs
                .cmp(&a.cribs)
                .then_with(|| b.ioc.partial_cmp(&a.ioc).unwrap())
        });
        sorted_hits.dedup_by(|a, b| a.plaintext == b.plaintext);
        println!("  Total unique hits: {}", sorted_hits.len());
        for (i, h) in sorted_hits.iter().take(20).enumerate() {
            println!(
                "  #{:2}: {} p={:2} {:7} {:4} {:10} cribs={:2}/24 IoC={:.4} mono={:.3} key={}\n       PT={}",
                i + 1,
                h.label,
                h.p,
                h.alpha.name(),
                h.mode.name(),
                h.order.name(),
                h.cribs,
                h.ioc,
                h.mono_ll,
                h.key_str,
                h.plaintext
            );
        }
    }

    println!("\n--- Global Summary ---");
    println!(
        "  Overall best cribs: {}/24 (IoC={:.4}, mono={:.3}, {} p={} {} {} {} key={})",
        global_best_crib.cribs,
        global_best_crib.ioc,
        global_best_crib.mono_ll,
        global_best_crib.label,
        global_best_crib.p,
        global_best_crib.alpha.name(),
        global_best_crib.mode.name(),
        global_best_crib.order.name(),
        global_best_crib.key_str,
    );
    println!("  Best crib PT: {}", global_best_crib.plaintext);
    println!(
        "  Overall best IoC:   {:.4} (cribs={}/24, mono={:.3}, {} p={} {} {} {} key={})",
        global_best_ioc.ioc,
        global_best_ioc.cribs,
        global_best_ioc.mono_ll,
        global_best_ioc.label,
        global_best_ioc.p,
        global_best_ioc.alpha.name(),
        global_best_ioc.mode.name(),
        global_best_ioc.order.name(),
        global_best_ioc.key_str,
    );
    println!("  Best IoC PT:  {}", global_best_ioc.plaintext);
}
