use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const K4_CT_STR: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";

const NODE_BUDGET_PART_A: u64 = 50_000_000;

// Standard English letter frequencies (%) matching k4/stats.py
const ENGLISH_FREQ: [f64; 26] = [
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153, 0.772, 4.025, 2.406,
    6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056, 2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
];

// Top English bigrams (approximate percentages) for bigram log-likelihood table
const TOP_BIGRAMS: &[(&str, f64)] = &[
    ("TH", 3.56), ("HE", 3.07), ("IN", 2.43), ("ER", 2.05), ("AN", 1.99), ("RE", 1.85),
    ("ON", 1.76), ("AT", 1.49), ("EN", 1.45), ("ND", 1.35), ("TI", 1.34), ("ES", 1.34),
    ("OR", 1.28), ("TE", 1.20), ("OF", 1.17), ("ED", 1.17), ("IS", 1.13), ("IT", 1.12),
    ("AL", 1.09), ("AR", 1.07), ("ST", 1.05), ("TO", 1.04), ("NT", 1.04), ("NG", 0.95),
    ("SE", 0.93), ("HA", 0.93), ("AS", 0.87), ("OU", 0.87), ("IO", 0.83), ("LE", 0.83),
    ("VE", 0.83), ("CO", 0.79), ("ME", 0.79), ("DE", 0.76), ("HI", 0.76), ("RI", 0.73),
    ("RO", 0.73), ("IC", 0.70), ("NE", 0.69), ("EA", 0.69), ("RA", 0.69), ("CE", 0.65),
    ("LI", 0.62), ("CH", 0.60), ("LL", 0.58), ("BE", 0.58), ("MA", 0.57), ("SI", 0.55),
    ("OM", 0.55), ("UR", 0.54), ("CA", 0.53), ("EL", 0.53), ("TA", 0.53), ("LA", 0.53),
    ("NS", 0.51), ("DI", 0.50), ("FO", 0.49), ("HO", 0.48), ("PE", 0.48), ("EC", 0.48),
    ("PR", 0.47), ("NO", 0.46), ("CT", 0.46), ("US", 0.45), ("AC", 0.45), ("OT", 0.44),
    ("IL", 0.43), ("TR", 0.43), ("LY", 0.42), ("NC", 0.42), ("ET", 0.41), ("UT", 0.41),
    ("SS", 0.41), ("SO", 0.40), ("RS", 0.40), ("UN", 0.40), ("LO", 0.39), ("WA", 0.39),
    ("GE", 0.38), ("IE", 0.38), ("WH", 0.38), ("EE", 0.38), ("WI", 0.37), ("EM", 0.37),
    ("AD", 0.37), ("OL", 0.36), ("RT", 0.36), ("PO", 0.36), ("WE", 0.36), ("NA", 0.35),
    ("UL", 0.35), ("NI", 0.34), ("TS", 0.34), ("MO", 0.34), ("OW", 0.33), ("PA", 0.33),
    ("IM", 0.32), ("MI", 0.32), ("AI", 0.32), ("SH", 0.32), ("IR", 0.31), ("SU", 0.31),
    ("ID", 0.31), ("OS", 0.30), ("IV", 0.30), ("IA", 0.29), ("AM", 0.28), ("FI", 0.28),
    ("CI", 0.28), ("VI", 0.27), ("PL", 0.26), ("IG", 0.25), ("TU", 0.25), ("EV", 0.25),
    ("LD", 0.25), ("RY", 0.25), ("MP", 0.24), ("FE", 0.24), ("BL", 0.23), ("AB", 0.23),
    ("GH", 0.23), ("TY", 0.23), ("OP", 0.22), ("WO", 0.22), ("SA", 0.22), ("AY", 0.22),
    ("EX", 0.21), ("KE", 0.21), ("FR", 0.21), ("OO", 0.21), ("AV", 0.20), ("AG", 0.20),
    ("IF", 0.20), ("AP", 0.20), ("GR", 0.20), ("OD", 0.20), ("BO", 0.20), ("SP", 0.19),
    ("RD", 0.19), ("DO", 0.19), ("UC", 0.19), ("BU", 0.19), ("EI", 0.19), ("OV", 0.18),
    ("BY", 0.18), ("RM", 0.18), ("EP", 0.18), ("TT", 0.18), ("OC", 0.18), ("FA", 0.18),
    ("EF", 0.17), ("CU", 0.17), ("RN", 0.17), ("SC", 0.17), ("GI", 0.17), ("DA", 0.17),
    ("LP", 0.16), ("CK", 0.16), ("CR", 0.16), ("CL", 0.16), ("BR", 0.16), ("DR", 0.15),
    ("QU", 0.15), ("UP", 0.14), ("GO", 0.14), ("MY", 0.13), ("KN", 0.10),
];

struct Scorer {
    mono_ll: [f64; 26],
    bi_ll: [[f64; 26]; 26],
}

impl Scorer {
    fn new() -> Self {
        let mut mono_ll = [0.0; 26];
        for i in 0..26 {
            mono_ll[i] = (ENGLISH_FREQ[i] / 100.0).ln();
        }
        // Build smoothed 26x26 bigram probability table
        let mut bi_prob = [[0.0f64; 26]; 26];
        let mut known_sum = 0.0;
        let mut known_mask = [[false; 26]; 26];
        for &(bg, pct) in TOP_BIGRAMS {
            let b = bg.as_bytes();
            let i = (b[0] - b'A') as usize;
            let j = (b[1] - b'A') as usize;
            let p = pct / 100.0;
            bi_prob[i][j] = p;
            known_mask[i][j] = true;
            known_sum += p;
        }
        // Distribute remaining probability mass proportional to monogram product
        let rem_mass = (1.0 - known_sum).max(0.05);
        let mut unkn_prod_sum = 0.0;
        for i in 0..26 {
            for j in 0..26 {
                if !known_mask[i][j] {
                    unkn_prod_sum += (ENGLISH_FREQ[i] / 100.0) * (ENGLISH_FREQ[j] / 100.0);
                }
            }
        }
        let mut total = 0.0;
        for i in 0..26 {
            for j in 0..26 {
                if !known_mask[i][j] {
                    let prod = (ENGLISH_FREQ[i] / 100.0) * (ENGLISH_FREQ[j] / 100.0);
                    bi_prob[i][j] = rem_mass * (prod / unkn_prod_sum);
                }
                total += bi_prob[i][j];
            }
        }
        let mut bi_ll = [[0.0f64; 26]; 26];
        for i in 0..26 {
            for j in 0..26 {
                bi_ll[i][j] = (bi_prob[i][j] / total).max(1e-9).ln();
            }
        }
        Self { mono_ll, bi_ll }
    }

    fn score_text(&self, pt: &[u8; N]) -> (f64, f64, f64) {
        let mut mono = 0.0;
        let mut bi = 0.0;
        let mut counts = [0u32; 26];
        for i in 0..N {
            let c = pt[i] as usize;
            mono += self.mono_ll[c];
            counts[c] += 1;
            if i + 1 < N {
                bi += self.bi_ll[c][pt[i + 1] as usize];
            }
        }
        let mono_avg = mono / (N as f64);
        let bi_avg = bi / ((N - 1) as f64);
        let mut num = 0u32;
        for &cnt in &counts {
            if cnt > 1 {
                num += cnt * (cnt - 1);
            }
        }
        let ioc = (num as f64) / ((N * (N - 1)) as f64);
        (bi_avg, mono_avg, ioc)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CipherKind {
    Vig,
    Beau,
    Var,
}

impl CipherKind {
    fn name(self) -> &'static str {
        match self {
            CipherKind::Vig => "Vig",
            CipherKind::Beau => "Beau",
            CipherKind::Var => "Var",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrderKind {
    PolyThenCol, // Order 1: Encrypt = Poly -> Columnar
    ColThenPoly, // Order 2: Encrypt = Columnar -> Poly
}

impl OrderKind {
    fn name(self) -> &'static str {
        match self {
            OrderKind::PolyThenCol => "Order1(Poly->Col)",
            OrderKind::ColThenPoly => "Order2(Col->Poly)",
        }
    }
}

#[derive(Clone)]
struct Alphabet {
    kind: AlphaKind,
    // idx -> letter (0..25 for A..Z)
    to_letter: [u8; 26],
    // letter (0..25) -> idx (0..25)
    to_idx: [u8; 26],
}

impl Alphabet {
    fn new(kind: AlphaKind, s: &str) -> Self {
        let mut to_letter = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for (i, b) in s.bytes().enumerate() {
            let l = b - b'A';
            to_letter[i] = l;
            to_idx[l as usize] = i as u8;
        }
        Self {
            kind,
            to_letter,
            to_idx,
        }
    }
}

#[inline(always)]
fn derive_key(cipher: CipherKind, p_idx: u8, c_idx: u8) -> u8 {
    match cipher {
        CipherKind::Vig => (c_idx + 26 - p_idx) % 26,
        CipherKind::Beau => (c_idx + p_idx) % 26,
        CipherKind::Var => (p_idx + 26 - c_idx) % 26,
    }
}

#[inline(always)]
fn decrypt_char(cipher: CipherKind, c_idx: u8, k: u8) -> u8 {
    match cipher {
        CipherKind::Vig => (c_idx + 26 - k) % 26,
        CipherKind::Beau => (k + 26 - c_idx) % 26,
        CipherKind::Var => (c_idx + k) % 26,
    }
}

#[inline(always)]
fn encrypt_char(cipher: CipherKind, p_idx: u8, k: u8) -> u8 {
    match cipher {
        CipherKind::Vig => (p_idx + k) % 26,
        CipherKind::Beau => (k + 26 - p_idx) % 26,
        CipherKind::Var => (p_idx + 26 - k) % 26,
    }
}

fn build_cribs() -> Vec<(usize, u8)> {
    let mut v = Vec::with_capacity(24);
    for (off, b) in CRIB1_STR.bytes().enumerate() {
        v.push((CRIB1_START + off, b - b'A'));
    }
    for (off, b) in CRIB2_STR.bytes().enumerate() {
        v.push((CRIB2_START + off, b - b'A'));
    }
    v
}

fn col_lengths(w: usize) -> Vec<usize> {
    let q = N / w;
    let rem = N % w;
    (0..w).map(|c| if c < rem { q + 1 } else { q }).collect()
}

#[derive(Clone, Copy)]
struct ConstraintSet {
    valid: bool,
    len: u8,
    res: [u8; 4],
    val: [u8; 4],
}

impl Default for ConstraintSet {
    fn default() -> Self {
        Self {
            valid: false,
            len: 0,
            res: [0; 4],
            val: [0; 4],
        }
    }
}

#[derive(Clone)]
struct Candidate {
    w: usize,
    p: usize,
    alpha: AlphaKind,
    cipher: CipherKind,
    order: OrderKind,
    crib_matches: usize,
    bi_ll: f64,
    mono_ll: f64,
    ioc: f64,
    perm: Vec<u8>,
    key_str: String,
    plaintext: String,
    source_label: String,
}

fn decrypt_full(
    ct_idx: &[u8; N],
    w: usize,
    perm: &[u8],
    p: usize,
    key_in: &[u8],
    alpha: &Alphabet,
    cipher: CipherKind,
    order: OrderKind,
    scorer: &Scorer,
) -> ([u8; N], String) {
    let lens = col_lengths(w);
    // First determine ct_pos[i] = j (where plaintext index i maps in ciphertext)
    let mut ct_pos = [0usize; N];
    let mut start = 0usize;
    for &c_u8 in perm.iter().take(w) {
        let c = c_u8 as usize;
        let l = lens[c];
        for r in 0..l {
            let i = r * w + c;
            ct_pos[i] = start + r;
        }
        start += l;
    }

    // Fill any unconstrained key residues (255) with optimal monogram shift
    let mut key = vec![0u8; p];
    for r in 0..p {
        if key_in[r] != 255 {
            key[r] = key_in[r];
        } else {
            let mut best_k = 0u8;
            let mut best_ll = f64::NEG_INFINITY;
            for cand_k in 0..26u8 {
                let mut ll = 0.0;
                for i in 0..N {
                    let res = match order {
                        OrderKind::PolyThenCol => i % p,
                        OrderKind::ColThenPoly => ct_pos[i] % p,
                    };
                    if res == r {
                        let p_idx = decrypt_char(cipher, ct_idx[ct_pos[i]], cand_k);
                        let letter = alpha.to_letter[p_idx as usize];
                        ll += scorer.mono_ll[letter as usize];
                    }
                }
                if ll > best_ll {
                    best_ll = ll;
                    best_k = cand_k;
                }
            }
            key[r] = best_k;
        }
    }

    let mut pt = [0u8; N];
    for i in 0..N {
        let j = ct_pos[i];
        let res = match order {
            OrderKind::PolyThenCol => i % p,
            OrderKind::ColThenPoly => j % p,
        };
        let p_idx = decrypt_char(cipher, ct_idx[j], key[res]);
        pt[i] = alpha.to_letter[p_idx as usize];
    }

    let key_str: String = key
        .iter()
        .map(|&k| (alpha.to_letter[k as usize] + b'A') as char)
        .collect();
    (pt, key_str)
}

fn pt_to_string(pt: &[u8; N]) -> String {
    pt.iter().map(|&b| (b + b'A') as char).collect()
}

#[allow(dead_code)]
struct JobResult {
    w: usize,
    p: usize,
    alpha: AlphaKind,
    cipher: CipherKind,
    order: OrderKind,
    nodes: u64,
    solutions: u64,
    capped: bool,
    best_cand: Option<Candidate>,
}

fn solve_csp_job(
    ct_idx: &[u8; N],
    cribs: &[(usize, u8)],
    w: usize,
    p: usize,
    alpha: &Alphabet,
    cipher: CipherKind,
    order: OrderKind,
    node_budget: u64,
    scorer: &Scorer,
) -> JobResult {
    let lens = col_lengths(w);
    // Group cribs by column
    let mut col_cribs: Vec<Vec<(usize, u8)>> = vec![Vec::new(); w];
    for &(pos, letter) in cribs {
        let c = pos % w;
        let r = pos / w;
        let p_idx = alpha.to_idx[letter as usize];
        col_cribs[c].push((r, p_idx));
    }

    // Precompute ConstraintSet[c][start]
    let mut table: Vec<[ConstraintSet; N]> = vec![[ConstraintSet::default(); N]; w];
    for c in 0..w {
        let l = lens[c];
        let max_start = N - l;
        for start in 0..=max_start {
            let mut seen = [255u8; 16];
            let mut cs = ConstraintSet::default();
            cs.valid = true;
            for &(r, p_idx) in &col_cribs[c] {
                let i = r * w + c;
                let j = start + r;
                let c_idx = ct_idx[j];
                let res = match order {
                    OrderKind::PolyThenCol => i % p,
                    OrderKind::ColThenPoly => j % p,
                };
                let kv = derive_key(cipher, p_idx, c_idx);
                if seen[res] == 255 {
                    seen[res] = kv;
                    let idx = cs.len as usize;
                    cs.res[idx] = res as u8;
                    cs.val[idx] = kv;
                    cs.len += 1;
                } else if seen[res] != kv {
                    cs.valid = false;
                    break;
                }
            }
            table[c][start] = cs;
        }
    }

    // Order columns by descending crib count for branching order (helps when capped)
    let mut col_order: Vec<usize> = (0..w).collect();
    col_order.sort_by(|&a, &b| col_cribs[b].len().cmp(&col_cribs[a].len()).then(a.cmp(&b)));

    struct Ctx<'a> {
        w: usize,
        p: usize,
        lens: &'a [usize],
        col_order: &'a [usize],
        table: &'a [[ConstraintSet; N]],
        ct_idx: &'a [u8; N],
        alpha: &'a Alphabet,
        cipher: CipherKind,
        order: OrderKind,
        scorer: &'a Scorer,
        node_budget: u64,
        nodes: u64,
        solutions: u64,
        capped: bool,
        perm: [u8; 16],
        best_cand: Option<Candidate>,
    }

    fn dfs(ctx: &mut Ctx, rank: usize, start: usize, used_mask: u32, key: [u8; 16]) {
        if rank == ctx.w {
            ctx.solutions += 1;
            let (pt, key_str) = decrypt_full(
                ctx.ct_idx,
                ctx.w,
                &ctx.perm[..ctx.w],
                ctx.p,
                &key[..ctx.p],
                ctx.alpha,
                ctx.cipher,
                ctx.order,
                ctx.scorer,
            );
            let (bi_ll, mono_ll, ioc) = ctx.scorer.score_text(&pt);
            let better = match &ctx.best_cand {
                None => true,
                Some(prev) => bi_ll > prev.bi_ll,
            };
            if better {
                ctx.best_cand = Some(Candidate {
                    w: ctx.w,
                    p: ctx.p,
                    alpha: ctx.alpha.kind,
                    cipher: ctx.cipher,
                    order: ctx.order,
                    crib_matches: 24,
                    bi_ll,
                    mono_ll,
                    ioc,
                    perm: ctx.perm[..ctx.w].to_vec(),
                    key_str,
                    plaintext: pt_to_string(&pt),
                    source_label: "CSP-Exact".to_string(),
                });
            }
            return;
        }

        ctx.nodes += 1;
        if ctx.nodes >= ctx.node_budget {
            ctx.capped = true;
            return;
        }

        for idx_c in 0..ctx.w {
            let c = ctx.col_order[idx_c];
            if (used_mask & (1u32 << c)) != 0 {
                continue;
            }
            let cs = &ctx.table[c][start];
            if !cs.valid {
                continue;
            }
            let mut next_key = key;
            let mut ok = true;
            for k_i in 0..(cs.len as usize) {
                let r = cs.res[k_i] as usize;
                let v = cs.val[k_i];
                let cur = next_key[r];
                if cur == 255 {
                    next_key[r] = v;
                } else if cur != v {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            ctx.perm[rank] = c as u8;
            dfs(
                ctx,
                rank + 1,
                start + ctx.lens[c],
                used_mask | (1u32 << c),
                next_key,
            );
            if ctx.capped {
                return;
            }
        }
    }

    let mut ctx = Ctx {
        w,
        p,
        lens: &lens,
        col_order: &col_order,
        table: &table,
        ct_idx,
        alpha,
        cipher,
        order,
        scorer,
        node_budget,
        nodes: 0,
        solutions: 0,
        capped: false,
        perm: [0u8; 16],
        best_cand: None,
    };

    dfs(&mut ctx, 0, 0, 0, [255u8; 16]);

    JobResult {
        w,
        p,
        alpha: alpha.kind,
        cipher,
        order,
        nodes: ctx.nodes,
        solutions: ctx.solutions,
        capped: ctx.capped,
        best_cand: ctx.best_cand,
    }
}

fn synthetic_encrypt(
    pt_str: &str,
    w: usize,
    perm: &[u8],
    key_str: &str,
    alpha: &Alphabet,
    cipher: CipherKind,
    order: OrderKind,
) -> [u8; N] {
    assert_eq!(pt_str.len(), N);
    let pt_idx: Vec<u8> = pt_str
        .bytes()
        .map(|b| alpha.to_idx[(b - b'A') as usize])
        .collect();
    let key_idx: Vec<u8> = key_str
        .bytes()
        .map(|b| alpha.to_idx[(b - b'A') as usize])
        .collect();
    let p = key_idx.len();
    let lens = col_lengths(w);

    let mut ct_idx = [0u8; N];
    match order {
        OrderKind::PolyThenCol => {
            let mut inter = [0u8; N];
            for i in 0..N {
                inter[i] = encrypt_char(cipher, pt_idx[i], key_idx[i % p]);
            }
            let mut pos = 0;
            for &c_u8 in perm {
                let c = c_u8 as usize;
                for r in 0..lens[c] {
                    ct_idx[pos] = inter[r * w + c];
                    pos += 1;
                }
            }
        }
        OrderKind::ColThenPoly => {
            let mut inter = [0u8; N];
            let mut pos = 0;
            for &c_u8 in perm {
                let c = c_u8 as usize;
                for r in 0..lens[c] {
                    inter[pos] = pt_idx[r * w + c];
                    pos += 1;
                }
            }
            for j in 0..N {
                ct_idx[j] = encrypt_char(cipher, inter[j], key_idx[j % p]);
            }
        }
    }
    ct_idx
}

fn run_synthetic_selftest(
    scorer: &Scorer,
    std_alpha: &Alphabet,
    kry_alpha: &Alphabet,
    cribs: &[(usize, u8)],
) {
    // 97-char pure synthetic English text containing EASTNORTHEAST at 21..34 and BERLINCLOCK at 63..74
    let pt_str = "THEQUICKBROWNFOXJUMPSEASTNORTHEASTOVERLAZYDOGSANDWATCHESTHEOLDABERLINCLOCKINTHECENTEROFTHESQUAREX";
    assert_eq!(pt_str.len(), N);
    assert_eq!(&pt_str[21..34], CRIB1_STR);
    assert_eq!(&pt_str[63..74], CRIB2_STR);

    println!("=== Synthetic Self-Tests ===");
    // Test 1: w = 12, p = 7, Vigenere, STD (Order 1 & Order 2)
    let perm12: Vec<u8> = vec![7, 2, 11, 0, 5, 9, 3, 10, 1, 6, 4, 8];
    for &order in &[OrderKind::PolyThenCol, OrderKind::ColThenPoly] {
        let t0 = Instant::now();
        let ct_idx = synthetic_encrypt(pt_str, 12, &perm12, "KRYPTOS", std_alpha, CipherKind::Vig, order);
        let res = solve_csp_job(&ct_idx, cribs, 12, 7, std_alpha, CipherKind::Vig, order, 5_000_000, scorer);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        let cand = res.best_cand.expect("Self-test 1 failed!");
        assert_eq!(cand.plaintext, pt_str);
        assert_eq!(cand.perm, perm12);
        assert_eq!(cand.key_str, "KRYPTOS");
        println!(
            "  [PASS] w=12 p=7  STD     Vig  {:18} | nodes={:7} | sols={} | crib=24/24 | bi_ll={:.4} | ioc={:.4} | key={} | {:.2} ms",
            order.name(), res.nodes, res.solutions, cand.bi_ll, cand.ioc, cand.key_str, dt
        );
    }

    // Test 2: w = 12, p = 7, Variant Beaufort, KRYPTOS (Order 1 & Order 2)
    for &order in &[OrderKind::PolyThenCol, OrderKind::ColThenPoly] {
        let t0 = Instant::now();
        let ct_idx = synthetic_encrypt(pt_str, 12, &perm12, "SANBORN", kry_alpha, CipherKind::Var, order);
        let res = solve_csp_job(&ct_idx, cribs, 12, 7, kry_alpha, CipherKind::Var, order, 5_000_000, scorer);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        let cand = res.best_cand.expect("Self-test 2 failed!");
        assert_eq!(cand.plaintext, pt_str);
        assert_eq!(cand.perm, perm12);
        assert_eq!(cand.key_str, "SANBORN");
        println!(
            "  [PASS] w=12 p=7  KRYPTOS Var  {:18} | nodes={:7} | sols={} | crib=24/24 | bi_ll={:.4} | ioc={:.4} | key={} | {:.2} ms",
            order.name(), res.nodes, res.solutions, cand.bi_ll, cand.ioc, cand.key_str, dt
        );
    }

    // Test 3: w = 14 (has a 0-crib column!), p = 10, Beaufort, KRYPTOS (Order 1 & Order 2)
    let perm14: Vec<u8> = vec![9, 3, 13, 0, 6, 11, 2, 8, 12, 1, 5, 10, 4, 7];
    for &order in &[OrderKind::PolyThenCol, OrderKind::ColThenPoly] {
        let t0 = Instant::now();
        let ct_idx = synthetic_encrypt(pt_str, 14, &perm14, "PALIMPSEST", kry_alpha, CipherKind::Beau, order);
        let res = solve_csp_job(&ct_idx, cribs, 14, 10, kry_alpha, CipherKind::Beau, order, 5_000_000, scorer);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        let cand = res.best_cand.expect("Self-test 3 failed!");
        assert_eq!(cand.plaintext, pt_str);
        assert_eq!(cand.perm, perm14);
        assert_eq!(cand.key_str, "PALIMPSEST");
        println!(
            "  [PASS] w=14 p=10 KRYPTOS Beau {:18} | nodes={:7} | sols={} | crib=24/24 | bi_ll={:.4} | ioc={:.4} | key={} | {:.2} ms",
            order.name(), res.nodes, res.solutions, cand.bi_ll, cand.ioc, cand.key_str, dt
        );
    }
    println!();
}

fn keyword_to_perm(word: &str) -> Vec<u8> {
    let b = word.as_bytes();
    let w = b.len();
    let mut order: Vec<usize> = (0..w).collect();
    order.sort_by(|&i, &j| b[i].cmp(&b[j]).then(i.cmp(&j)));
    order.into_iter().map(|x| x as u8).collect()
}

fn invert_perm(perm: &[u8]) -> Vec<u8> {
    let w = perm.len();
    let mut inv = vec![0u8; w];
    for (rank, &col) in perm.iter().enumerate() {
        inv[col as usize] = rank as u8;
    }
    inv
}

fn build_kryptos_keywords() -> Vec<String> {
    let raw = [
        "PALIMPSEST", "EASTNORTHEAST", "BERLINCLOCK", "DESPERATELY", "UNDERGROUND",
        "ALEXANDERPLATZ", "WELTZEITUHR", "MENGENLEHREUHR", "CHECKPOINTCHARLIE",
        "BRANDENBURGGATE", "MAGNETICFIELD", "EARTHSMAGNETICFIELD", "UNDERGROUNDPASSAGE",
        "INVISIBLEFORCES", "COORDINATES", "TRANSMISSION", "TRANSPOSITION", "POLYALPHABETIC",
        "KRYPTOSALPHABET", "KRYPTOSSCULPTURE", "TUTANKHAMUN", "UNDERGRUUND", "INTERPRETATIU",
        "DESPARATLY", "SHADOWFORCES", "LUCIDMEMORY", "VIRTUALILLUSION", "SUBTLESHADING",
        "ABSENCEOFLIGHT", "WONDERFULTHINGS", "LANGLEYVIRGINIA", "WILLIAMWEBSTER",
        "HOWARDCARTER", "EDWARDSCHEIDT", "JIMSANBORN", "PETRIFIEDWOOD", "LODESTONE",
        "WHIRLPOOL", "NORTHEAST", "SOUTHEAST", "NORTHWEST", "SOUTHWEST", "ENIGMAMACHINE",
        "CRYPTOGRAPHY", "CRYPTANALYSIS", "SUBSTITUTION", "VIGENERE", "BEAUFORT",
        "KRYPTOSKRYPTOS", "ABSCISSAPALIMPSEST", "PALIMPSESTABSCISSA", "BERLINCLOCKKRYPTOS",
        "EASTNORTHEASTBERLIN", "KRYPTOSBERLINCLOCK", "SLOWLYDESPERATELY", "IMPOSSIBLE",
        "COMPLETELY", "INVISIBLE", "ILLUSION", "IQLUSION", "QUAGMIRE", "CONCEALED",
        "DISGUISED", "DISGUISEENGLISH", "MASKINGTECHNIQUE", "MATRIXCODE", "DOUBLETRANSPOSITION",
        "COLUMNARTRANSPOSITION", "CENTRALINTELLIGENCE", "INTELLIGENCEAGENCY",
    ];
    raw.iter()
        .map(|s| s.to_string())
        .filter(|s| s.len() >= 10 && s.len() <= 20)
        .collect()
}

struct PartBKey {
    label: String,
    w: usize,
    perm: Vec<u8>,
}

fn run_part_b(
    ct_std: &[u8; N],
    ct_kry: &[u8; N],
    std_alpha: &Alphabet,
    kry_alpha: &Alphabet,
    cribs: &[(usize, u8)],
    scorer: &Scorer,
    num_threads: usize,
) -> (usize, usize, u64, u64, usize, Option<Candidate>, Vec<Candidate>) {
    let dict_path = Path::new("data/enable1_4_16.txt");
    let mut keys: Vec<PartBKey> = Vec::new();
    let mut seen_perms: HashSet<Vec<u8>> = HashSet::new();
    let mut dict_words_loaded = 0usize;

    let mut add_word = |word: &str, tag: &str| {
        let w = word.len();
        if !(10..=20).contains(&w) {
            return;
        }
        let p_fwd = keyword_to_perm(word);
        if seen_perms.insert(p_fwd.clone()) {
            keys.push(PartBKey {
                label: format!("{}:{}[fwd]", tag, word),
                w,
                perm: p_fwd.clone(),
            });
        }
        let p_inv = invert_perm(&p_fwd);
        if seen_perms.insert(p_inv.clone()) {
            keys.push(PartBKey {
                label: format!("{}:{}[inv]", tag, word),
                w,
                perm: p_inv,
            });
        }
    };

    for kw in build_kryptos_keywords() {
        add_word(&kw, "KW");
    }

    if let Ok(content) = fs::read_to_string(dict_path) {
        for line in content.lines() {
            let w = line.trim().to_ascii_uppercase();
            if w.len() >= 10 && w.len() <= 16 && w.bytes().all(|b| b.is_ascii_uppercase()) {
                dict_words_loaded += 1;
                add_word(&w, "DICT");
            }
        }
    }

    let unique_perms = keys.len();
    let keys = Arc::new(keys);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let cribs_arc = Arc::new(cribs.to_vec());

    // Precompute crib indices in both alphabets
    let cribs_std: Vec<(usize, u8)> = cribs
        .iter()
        .map(|&(pos, l)| (pos, std_alpha.to_idx[l as usize]))
        .collect();
    let cribs_kry: Vec<(usize, u8)> = cribs
        .iter()
        .map(|&(pos, l)| (pos, kry_alpha.to_idx[l as usize]))
        .collect();
    let cribs_std = Arc::new(cribs_std);
    let cribs_kry = Arc::new(cribs_kry);

    let mut handles = Vec::new();
    for _ in 0..num_threads {
        let keys = Arc::clone(&keys);
        let next_idx = Arc::clone(&next_idx);
        let cribs_std = Arc::clone(&cribs_std);
        let cribs_kry = Arc::clone(&cribs_kry);
        let _cribs_arc = Arc::clone(&cribs_arc);
        let ct_std = *ct_std;
        let ct_kry = *ct_kry;
        let std_alpha = std_alpha.clone();
        let kry_alpha = kry_alpha.clone();

        handles.push(thread::spawn(move || {
            let scorer = Scorer::new();
            let mut local_configs: u64 = 0;
            let mut local_zero_conf: u64 = 0;
            let mut local_best_crib: usize = 0;
            let mut local_best_cand: Option<Candidate> = None;
            let mut local_zero_cands: Vec<Candidate> = Vec::new();

            let alphas = [(&std_alpha, &ct_std, &*cribs_std), (&kry_alpha, &ct_kry, &*cribs_kry)];
            let ciphers = [CipherKind::Vig, CipherKind::Beau, CipherKind::Var];
            let orders = [OrderKind::PolyThenCol, OrderKind::ColThenPoly];

            loop {
                let start_i = next_idx.fetch_add(256, Ordering::Relaxed);
                if start_i >= keys.len() {
                    break;
                }
                let end_i = (start_i + 256).min(keys.len());

                for ki in start_i..end_i {
                    let item = &keys[ki];
                    let w = item.w;
                    let lens = col_lengths(w);
                    // Compute start offset of each column c
                    let mut col_start = [0usize; 20];
                    let mut acc = 0usize;
                    for &c_u8 in &item.perm {
                        let c = c_u8 as usize;
                        col_start[c] = acc;
                        acc += lens[c];
                    }

                    // Map the 24 crib positions to ciphertext indices j
                    let mut crib_j = [0usize; 24];
                    for (ci, &(pos, _)) in cribs_std.iter().enumerate() {
                        let c = pos % w;
                        let r = pos / w;
                        crib_j[ci] = col_start[c] + r;
                    }

                    for &(alpha, ct_idx, crib_idx) in &alphas {
                        for &cipher in &ciphers {
                            // Precompute implied key value for each of the 24 cribs
                            let mut kv = [0u8; 24];
                            for ci in 0..24 {
                                kv[ci] = derive_key(cipher, crib_idx[ci].1, ct_idx[crib_j[ci]]);
                            }

                            for &order in &orders {
                                for p in 1..=15usize {
                                    local_configs += 1;
                                    // Compute exact max crib matches out of 24
                                    // For each residue r in 0..p, find max frequency of kv[ci]
                                    let mut counts = [[0u8; 26]; 15];
                                    let mut best_cnt = [0u8; 15];
                                    let mut best_k = [255u8; 15];
                                    for ci in 0..24 {
                                        let res = match order {
                                            OrderKind::PolyThenCol => crib_idx[ci].0 % p,
                                            OrderKind::ColThenPoly => crib_j[ci] % p,
                                        };
                                        let v = kv[ci] as usize;
                                        counts[res][v] += 1;
                                        let c_now = counts[res][v];
                                        if c_now > best_cnt[res] {
                                            best_cnt[res] = c_now;
                                            best_k[res] = v as u8;
                                        }
                                    }
                                    let mut total_matches = 0usize;
                                    for r in 0..p {
                                        total_matches += best_cnt[r] as usize;
                                    }
                                    if total_matches == 24 {
                                        local_zero_conf += 1;
                                    }
                                    if total_matches > local_best_crib || total_matches == 24 {
                                        if total_matches > local_best_crib {
                                            local_best_crib = total_matches;
                                        }
                                        let (pt, key_str) = decrypt_full(
                                            ct_idx,
                                            w,
                                            &item.perm,
                                            p,
                                            &best_k[..p],
                                            alpha,
                                            cipher,
                                            order,
                                            &scorer,
                                        );
                                        let (bi_ll, mono_ll, ioc) = scorer.score_text(&pt);
                                        let cand = Candidate {
                                            w,
                                            p,
                                            alpha: alpha.kind,
                                            cipher,
                                            order,
                                            crib_matches: total_matches,
                                            bi_ll,
                                            mono_ll,
                                            ioc,
                                            perm: item.perm.clone(),
                                            key_str,
                                            plaintext: pt_to_string(&pt),
                                            source_label: item.label.clone(),
                                        };
                                        if total_matches == 24 {
                                            local_zero_cands.push(cand.clone());
                                        }
                                        let replace = match &local_best_cand {
                                            None => true,
                                            Some(prev) => {
                                                cand.crib_matches > prev.crib_matches
                                                    || (cand.crib_matches == prev.crib_matches
                                                        && cand.bi_ll > prev.bi_ll)
                                            }
                                        };
                                        if replace {
                                            local_best_cand = Some(cand);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            (
                local_configs,
                local_zero_conf,
                local_best_crib,
                local_best_cand,
                local_zero_cands,
            )
        }));
    }

    let mut total_configs = 0u64;
    let mut total_zero_conf = 0u64;
    let mut best_crib = 0usize;
    let mut best_cand: Option<Candidate> = None;
    let mut all_zero_cands: Vec<Candidate> = Vec::new();

    for h in handles {
        let (cfg, zc, bc, cand, zlist) = h.join().unwrap();
        total_configs += cfg;
        total_zero_conf += zc;
        if bc > best_crib {
            best_crib = bc;
        }
        if let Some(c) = cand {
            let replace = match &best_cand {
                None => true,
                Some(prev) => {
                    c.crib_matches > prev.crib_matches
                        || (c.crib_matches == prev.crib_matches && c.bi_ll > prev.bi_ll)
                }
            };
            if replace {
                best_cand = Some(c);
            }
        }
        all_zero_cands.extend(zlist);
    }

    all_zero_cands.sort_by(|a, b| b.bi_ll.partial_cmp(&a.bi_ll).unwrap());
    let _ = scorer;
    (
        dict_words_loaded,
        unique_perms,
        total_configs,
        total_zero_conf,
        best_crib,
        best_cand,
        all_zero_cands,
    )
}

fn main() {
    let t_total = Instant::now();
    let num_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(16);
    println!("=========================================================================");
    println!("Experiment H88: Wide Columnar Transposition (w=10..16) x Periodic Poly");
    println!("Rust {}-Thread Constraint-Satisfaction Backtracking", num_threads);
    println!("=========================================================================\n");

    let scorer = Scorer::new();
    let std_alpha = Alphabet::new(AlphaKind::Std, STD_ALPHA_STR);
    let kry_alpha = Alphabet::new(AlphaKind::Kryptos, KRYPTOS_ALPHA_STR);
    let cribs = build_cribs();

    // 1. Synthetic Self-Test
    run_synthetic_selftest(&scorer, &std_alpha, &kry_alpha, &cribs);

    // Prepare K4 ciphertext indices
    let mut ct_std = [0u8; N];
    let mut ct_kry = [0u8; N];
    for (i, b) in K4_CT_STR.bytes().enumerate() {
        let l = b - b'A';
        ct_std[i] = std_alpha.to_idx[l as usize];
        ct_kry[i] = kry_alpha.to_idx[l as usize];
    }

    // 2. Part A: Exact Exhaustive CSP Backtracking (w = 10..16 x p = 1..12)
    println!(
        "=== Part A: CSP Pruned Backtracking (w = 10..16 x p = 1..12, budget = {} nodes/job) ===",
        NODE_BUDGET_PART_A
    );
    let t_a = Instant::now();

    let mut jobs = Vec::new();
    for w in 10..=16usize {
        for p in 1..=12usize {
            for &alpha_k in &[AlphaKind::Std, AlphaKind::Kryptos] {
                for &cipher in &[CipherKind::Vig, CipherKind::Beau, CipherKind::Var] {
                    for &order in &[OrderKind::PolyThenCol, OrderKind::ColThenPoly] {
                        jobs.push((w, p, alpha_k, cipher, order));
                    }
                }
            }
        }
    }
    let total_jobs = jobs.len();
    let jobs = Arc::new(jobs);
    let next_job = Arc::new(AtomicUsize::new(0));
    let cribs_arc = Arc::new(cribs.clone());

    let mut handles = Vec::new();
    for _ in 0..num_threads {
        let jobs = Arc::clone(&jobs);
        let next_job = Arc::clone(&next_job);
        let cribs_arc = Arc::clone(&cribs_arc);
        let std_alpha = std_alpha.clone();
        let kry_alpha = kry_alpha.clone();

        handles.push(thread::spawn(move || {
            let scorer = Scorer::new();
            let mut results = Vec::new();
            loop {
                let idx = next_job.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let (w, p, alpha_k, cipher, order) = jobs[idx];
                let (alpha, ct_idx) = match alpha_k {
                    AlphaKind::Std => (&std_alpha, &ct_std),
                    AlphaKind::Kryptos => (&kry_alpha, &ct_kry),
                };
                let r = solve_csp_job(
                    ct_idx,
                    &cribs_arc,
                    w,
                    p,
                    alpha,
                    cipher,
                    order,
                    NODE_BUDGET_PART_A,
                    &scorer,
                );
                results.push(r);
            }
            results
        }));
    }

    let mut all_res: Vec<JobResult> = Vec::with_capacity(total_jobs);
    for h in handles {
        all_res.extend(h.join().unwrap());
    }
    let dt_a = t_a.elapsed().as_secs_f64();

    // Summarize Part A by width w
    let mut part_a_total_nodes: u64 = 0;
    let mut part_a_total_sols: u64 = 0;
    let mut part_a_exact_jobs: usize = 0;
    let mut part_a_capped_jobs: usize = 0;
    let mut part_a_cands: Vec<Candidate> = Vec::new();

    let mut by_w: HashMap<usize, (u64, u64, usize, usize)> = HashMap::new();
    let mut by_w_p18: HashMap<usize, (u64, u64, usize, usize)> = HashMap::new();
    let mut by_w_p912: HashMap<usize, (u64, u64, usize, usize)> = HashMap::new();
    for r in &all_res {
        part_a_total_nodes += r.nodes;
        part_a_total_sols += r.solutions;
        if r.capped {
            part_a_capped_jobs += 1;
        } else {
            part_a_exact_jobs += 1;
        }
        let e = by_w.entry(r.w).or_insert((0, 0, 0, 0));
        e.0 += r.nodes;
        e.1 += r.solutions;
        if r.capped {
            e.3 += 1;
        } else {
            e.2 += 1;
        }
        let sub = if r.p <= 8 {
            by_w_p18.entry(r.w).or_insert((0, 0, 0, 0))
        } else {
            by_w_p912.entry(r.w).or_insert((0, 0, 0, 0))
        };
        sub.0 += r.nodes;
        sub.1 += r.solutions;
        if r.capped {
            sub.3 += 1;
        } else {
            sub.2 += 1;
        }
        if let Some(c) = &r.best_cand {
            part_a_cands.push(c.clone());
        }
    }

    println!("  Width |   p=1..8 Nodes | p=1..8 Ex/Cap |  p=9..12 Nodes | p=9..12 Ex/Cap | 0-Conf Sols");
    println!("  ------+----------------+---------------+----------------+----------------+------------");
    for w in 10..=16usize {
        let (n18, s18, ex18, cap18) = by_w_p18.get(&w).copied().unwrap_or((0, 0, 0, 0));
        let (n912, s912, ex912, cap912) = by_w_p912.get(&w).copied().unwrap_or((0, 0, 0, 0));
        println!(
            "  w={:2}  | {:14} |     {:3} / {:3} | {:14} |      {:3} / {:3} | {:11}",
            w, n18, ex18, cap18, n912, ex912, cap912, s18 + s912
        );
    }
    println!(
        "  Part A Done in {:.2}s | total_nodes={} | total_0conf_sols={} | exact={}/{} | capped={}\n",
        dt_a, part_a_total_nodes, part_a_total_sols, part_a_exact_jobs, total_jobs, part_a_capped_jobs
    );

    part_a_cands.sort_by(|a, b| b.bi_ll.partial_cmp(&a.bi_ll).unwrap());
    if !part_a_cands.is_empty() {
        println!("  Top Part A 0-conflict candidates:");
        for c in part_a_cands.iter().take(5) {
            println!(
                "    w={} p={} {} {} {} | bi_ll={:.4} mono_ll={:.4} ioc={:.4} | key={} | pt={}",
                c.w, c.p, c.alpha.name(), c.cipher.name(), c.order.name(),
                c.bi_ll, c.mono_ll, c.ioc, c.key_str, c.plaintext
            );
        }
        println!();
    }

    // 3. Part B: Keyword-Derived Wide Columnar (w = 10..20) x p = 1..15
    println!("=== Part B: Dictionary (len 10..16) + Kryptos Bank (len 10..20) x p = 1..15 ===");
    let t_b = Instant::now();
    let (
        dict_words_loaded,
        unique_perms,
        part_b_configs,
        part_b_zero_conf,
        part_b_best_crib,
        part_b_best_cand,
        part_b_zero_cands,
    ) = run_part_b(
        &ct_std,
        &ct_kry,
        &std_alpha,
        &kry_alpha,
        &cribs,
        &scorer,
        num_threads,
    );
    let dt_b = t_b.elapsed().as_secs_f64();

    println!(
        "  Part B Done in {:.2}s | dict_words_10_16={} | unique_perms(fwd+inv)={} | configs_tested={} | 0conf_sols={} | best_crib={}/24",
        dt_b, dict_words_loaded, unique_perms, part_b_configs, part_b_zero_conf, part_b_best_crib
    );
    if let Some(c) = &part_b_best_cand {
        println!(
            "  Part B Best: {} | w={} p={} {} {} {} | crib={}/24 | bi_ll={:.4} mono_ll={:.4} ioc={:.4} | key={}",
            c.source_label, c.w, c.p, c.alpha.name(), c.cipher.name(), c.order.name(),
            c.crib_matches, c.bi_ll, c.mono_ll, c.ioc, c.key_str
        );
        println!("    PT: {}", c.plaintext);
    }
    if !part_b_zero_cands.is_empty() {
        println!("  Part B 0-conflict candidates (top 5):");
        for c in part_b_zero_cands.iter().take(5) {
            println!(
                "    {} | w={} p={} {} {} {} | bi_ll={:.4} mono_ll={:.4} ioc={:.4} | key={} | pt={}",
                c.source_label, c.w, c.p, c.alpha.name(), c.cipher.name(), c.order.name(),
                c.bi_ll, c.mono_ll, c.ioc, c.key_str, c.plaintext
            );
        }
    }

    let total_dt = t_total.elapsed().as_secs_f64();
    println!("\nTotal elapsed: {:.2}s", total_dt);

    // Write concise JSON summary
    let best_overall_bi = part_a_cands
        .first()
        .map(|c| c.bi_ll)
        .into_iter()
        .chain(part_b_best_cand.iter().map(|c| c.bi_ll))
        .fold(f64::NEG_INFINITY, f64::max);
    let best_overall_ioc = part_a_cands
        .first()
        .map(|c| c.ioc)
        .into_iter()
        .chain(part_b_best_cand.iter().map(|c| c.ioc))
        .fold(0.0f64, f64::max);
    let best_crib_overall = if part_a_total_sols > 0 || part_b_zero_conf > 0 {
        24
    } else {
        part_b_best_crib
    };

    let json_out = format!(
        "{{\n  \"experiment\": \"H88\",\n  \"elapsed_sec\": {:.3},\n  \"threads\": {},\n  \"part_a_nodes\": {},\n  \"part_a_zero_conflict_solutions\": {},\n  \"part_a_exact_jobs\": {},\n  \"part_a_capped_jobs\": {},\n  \"part_a_total_jobs\": {},\n  \"part_b_dict_words_10_16\": {},\n  \"part_b_unique_perms\": {},\n  \"part_b_configs_tested\": {},\n  \"part_b_zero_conflict_solutions\": {},\n  \"part_b_best_crib\": {},\n  \"best_crib_overall\": {},\n  \"best_bi_ll\": {:.4},\n  \"best_ioc\": {:.4}\n}}\n",
        total_dt,
        num_threads,
        part_a_total_nodes,
        part_a_total_sols,
        part_a_exact_jobs,
        part_a_capped_jobs,
        total_jobs,
        dict_words_loaded,
        unique_perms,
        part_b_configs,
        part_b_zero_conf,
        part_b_best_crib,
        best_crib_overall,
        best_overall_bi,
        best_overall_ioc
    );
    let _ = fs::write(
        "experiments/h88_rust_wide_columnar_csp_results.json",
        json_out,
    );
}
