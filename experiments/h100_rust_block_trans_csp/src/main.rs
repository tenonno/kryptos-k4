use std::collections::HashSet;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;
const NODE_BUDGET: u64 = 5_000_000;

const K4_CT_STR: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";
const NUM_CRIBS: usize = 24;

// Standard English letter frequencies (%)
const ENGLISH_FREQ: [f64; 26] = [
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153, 0.772, 4.025, 2.406,
    6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056, 2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
];

// Top English bigrams (%)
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

const KRYPTOS_KEYWORDS: &[&str] = &[
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "BERLIN", "CLOCK",
    "EASTNORTHEAST", "NORTHEAST", "BERLINCLOCK", "SANBORN", "SCHEIDT",
    "WEBSTER", "LANGLEY", "VIRGINIA", "VIRTUALLY", "INVISIBLE", "LUCID",
    "MEMORY", "IQLUSION", "DESPARATLY", "UNDERGRUUND", "DIGETAL",
    "INTERPRETATU", "LAYERTWO", "COMPASS", "LODESTONE", "MAGNETIC",
    "EGYPT", "TUTANKHAMUN", "HOWARDCARTER", "WORLDCLOCK", "WELTZEITUHR",
    "ALEXANDERPLATZ", "ENIGMA", "SCULPTURE", "COPPER", "GRANITE",
    "MORSECODE", "QUAGMIRE", "VIGENERE", "BEAUFORT", "VERDIGRIS",
    "ANTIPODES", "MEDUSA", "CYRILLIC", "PROJECTOR", "SECRET",
    "INTELLIGENCE", "CENTRAL", "AGENCY", "COORDINATES", "NORTHWEST",
    "SOUTHEAST", "SOUTHWEST", "SUBTLE", "SHADING", "ABSENCE", "LIGHT",
    "NUANCE", "FORCES", "FIELD", "INFORMATION", "GATHERED", "TRANSMITTED",
    "LOCATION", "UNKNOWN", "BURIED", "OUTTHERE", "SOMEWHERE", "SLOWLY",
    "DESPERATELY", "REMAINS", "PASSAGE", "DEBRIS", "ENCUMBERED",
    "LOWERPART", "DOORWAY", "TREMBLING", "HANDS", "TINYBREACH",
    "UPPERLEFT", "CORNER", "WIDENING", "HOLE", "CANDLE", "FLAME",
    "FLICKERED", "WONDERFUL", "THINGS", "CANUSEE", "ANYTHING",
    "KRYPTOSABCDEFGHIJ", "PALIMPSESTABSCISSA", "BERLINCLOCKEAST",
    "EASTNORTHEASTBERLIN", "KRYPTOSPALIMPSEST", "KRYPTOSABSCISSA",
    "EDWARDSCHEIDT", "JIMSANBORN", "WILLIAMWEBSTER", "CIAHEADQUARTERS",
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

    fn score_text(&self, pt_letters: &[u8; N]) -> (f64, f64, f64) {
        let mut mono = 0.0;
        let mut bi = 0.0;
        let mut counts = [0u32; 26];
        for i in 0..N {
            let c = pt_letters[i] as usize;
            mono += self.mono_ll[c];
            counts[c] += 1;
            if i + 1 < N {
                bi += self.bi_ll[c][pt_letters[i + 1] as usize];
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
    PolyThenBlock, // Order1: Encrypt = Poly -> Block
    BlockThenPoly, // Order2: Encrypt = Block -> Poly
}

impl OrderKind {
    fn name(self) -> &'static str {
        match self {
            OrderKind::PolyThenBlock => "Poly->Block",
            OrderKind::BlockThenPoly => "Block->Poly",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailRule {
    Untouched,
    Reversed,
    RelativeRank,
}

impl TailRule {
    fn name(self) -> &'static str {
        match self {
            TailRule::Untouched => "Untouched",
            TailRule::Reversed => "Reversed",
            TailRule::RelativeRank => "RelativeRank",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProgMode {
    Fixed,
    RotOut(usize), // dest = (pi[s] + b * step) % B
    RotIn(usize),  // dest = pi[(s + b * step) % B]
    AltInv,        // even b: pi[s], odd b: pi_inv[s]
}

impl ProgMode {
    fn label(self) -> String {
        match self {
            ProgMode::Fixed => "Fixed".to_string(),
            ProgMode::RotOut(s) => format!("RotOut({})", s),
            ProgMode::RotIn(s) => format!("RotIn({})", s),
            ProgMode::AltInv => "AltInv".to_string(),
        }
    }
}

#[derive(Clone)]
struct Alphabet {
    kind: AlphaKind,
    to_letter: [u8; 26], // alpha_idx -> letter (0..25 for A..Z)
    to_idx: [u8; 26],    // letter (0..25) -> alpha_idx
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
        Self { kind, to_letter, to_idx }
    }
}

#[inline(always)]
fn poly_enc(x: u8, k: u8, cipher: CipherKind) -> u8 {
    match cipher {
        CipherKind::Vig => (x + k) % 26,
        CipherKind::Beau => (26 + k - x) % 26,
        CipherKind::Var => (26 + x - k) % 26,
    }
}

#[inline(always)]
fn poly_dec(y: u8, k: u8, cipher: CipherKind) -> u8 {
    match cipher {
        CipherKind::Vig => (26 + y - k) % 26,
        CipherKind::Beau => (26 + k - y) % 26,
        CipherKind::Var => (y + k) % 26,
    }
}

#[inline(always)]
fn recover_key(pt_idx: u8, ct_idx: u8, cipher: CipherKind) -> u8 {
    match cipher {
        CipherKind::Vig => (26 + ct_idx - pt_idx) % 26,
        CipherKind::Beau => (ct_idx + pt_idx) % 26,
        CipherKind::Var => (26 + pt_idx - ct_idx) % 26,
    }
}

fn str_to_letters(s: &str) -> [u8; N] {
    let mut arr = [0u8; N];
    for (i, b) in s.bytes().enumerate() {
        arr[i] = b - b'A';
    }
    arr
}

fn letters_to_string(arr: &[u8; N]) -> String {
    arr.iter().map(|&c| (c + b'A') as char).collect()
}

fn build_cribs() -> [(usize, u8); NUM_CRIBS] {
    let mut cribs = [(0usize, 0u8); NUM_CRIBS];
    let mut idx = 0;
    for (i, b) in CRIB1_STR.bytes().enumerate() {
        cribs[idx] = (CRIB1_START + i, b - b'A');
        idx += 1;
    }
    for (i, b) in CRIB2_STR.bytes().enumerate() {
        cribs[idx] = (CRIB2_START + i, b - b'A');
        idx += 1;
    }
    cribs
}

fn compute_tail_perm(pi: &[u8], rem: usize, rule: TailRule) -> [usize; 16] {
    let mut tp = [0usize; 16];
    match rule {
        TailRule::Untouched => {
            for s in 0..rem {
                tp[s] = s;
            }
        }
        TailRule::Reversed => {
            for s in 0..rem {
                tp[s] = rem - 1 - s;
            }
        }
        TailRule::RelativeRank => {
            for s in 0..rem {
                let mut rank = 0;
                for t in 0..rem {
                    if pi[t] < pi[s] {
                        rank += 1;
                    }
                }
                tp[s] = rank;
            }
        }
    }
    tp
}

fn build_dest_map(b_size: usize, pi: &[u8], mode: ProgMode, tail_rule: TailRule) -> [usize; N] {
    let mut dest = [0usize; N];
    let mut pi_inv = [0u8; 16];
    for s in 0..b_size {
        pi_inv[pi[s] as usize] = s as u8;
    }
    let full_blocks = N / b_size;
    let rem = N % b_size;
    for blk in 0..full_blocks {
        let base = blk * b_size;
        for s in 0..b_size {
            let d = match mode {
                ProgMode::Fixed => pi[s] as usize,
                ProgMode::RotOut(step) => (pi[s] as usize + blk * step) % b_size,
                ProgMode::RotIn(step) => pi[(s + blk * step) % b_size] as usize,
                ProgMode::AltInv => {
                    if blk % 2 == 0 {
                        pi[s] as usize
                    } else {
                        pi_inv[s] as usize
                    }
                }
            };
            dest[base + s] = base + d;
        }
    }
    if rem > 0 {
        let base = full_blocks * b_size;
        let tp = compute_tail_perm(pi, rem, tail_rule);
        for s in 0..rem {
            dest[base + s] = base + tp[s];
        }
    }
    dest
}

fn encrypt_full(
    pt_letters: &[u8; N],
    alpha: &Alphabet,
    cipher: CipherKind,
    order: OrderKind,
    key: &[u8],
    b_size: usize,
    pi: &[u8],
    mode: ProgMode,
    tail_rule: TailRule,
) -> [u8; N] {
    let p = key.len();
    let dest = build_dest_map(b_size, pi, mode, tail_rule);
    let mut pt_idx = [0u8; N];
    for i in 0..N {
        pt_idx[i] = alpha.to_idx[pt_letters[i] as usize];
    }
    let mut ct_idx = [0u8; N];
    match order {
        OrderKind::PolyThenBlock => {
            for i in 0..N {
                let m = poly_enc(pt_idx[i], key[i % p], cipher);
                ct_idx[dest[i]] = m;
            }
        }
        OrderKind::BlockThenPoly => {
            let mut mid = [0u8; N];
            for i in 0..N {
                mid[dest[i]] = pt_idx[i];
            }
            for j in 0..N {
                ct_idx[j] = poly_enc(mid[j], key[j % p], cipher);
            }
        }
    }
    let mut ct_letters = [0u8; N];
    for i in 0..N {
        ct_letters[i] = alpha.to_letter[ct_idx[i] as usize];
    }
    ct_letters
}

fn fill_and_decrypt(
    ct_idx: &[u8; N],
    alpha: &Alphabet,
    cipher: CipherKind,
    order: OrderKind,
    p: usize,
    key_partial: &[u8; 16],
    b_size: usize,
    pi: &[u8],
    mode: ProgMode,
    tail_rule: TailRule,
    scorer: &Scorer,
) -> ([u8; N], [u8; 16]) {
    let dest = build_dest_map(b_size, pi, mode, tail_rule);
    let mut key = *key_partial;

    // Fill any unassigned residue greedily by English monogram LL
    for r in 0..p {
        if key[r] == 255 {
            let mut best_k = 0u8;
            let mut best_ll = f64::NEG_INFINITY;
            for k in 0..26u8 {
                let mut ll = 0.0;
                match order {
                    OrderKind::PolyThenBlock => {
                        let mut i = r;
                        while i < N {
                            let pt_i = poly_dec(ct_idx[dest[i]], k, cipher);
                            let letter = alpha.to_letter[pt_i as usize] as usize;
                            ll += scorer.mono_ll[letter];
                            i += p;
                        }
                    }
                    OrderKind::BlockThenPoly => {
                        let mut j = r;
                        while j < N {
                            let pt_i = poly_dec(ct_idx[j], k, cipher);
                            let letter = alpha.to_letter[pt_i as usize] as usize;
                            ll += scorer.mono_ll[letter];
                            j += p;
                        }
                    }
                }
                if ll > best_ll {
                    best_ll = ll;
                    best_k = k;
                }
            }
            key[r] = best_k;
        }
    }

    let mut pt_letters = [0u8; N];
    match order {
        OrderKind::PolyThenBlock => {
            for i in 0..N {
                let pt_i = poly_dec(ct_idx[dest[i]], key[i % p], cipher);
                pt_letters[i] = alpha.to_letter[pt_i as usize];
            }
        }
        OrderKind::BlockThenPoly => {
            let mut mid = [0u8; N];
            for j in 0..N {
                mid[j] = poly_dec(ct_idx[j], key[j % p], cipher);
            }
            for i in 0..N {
                pt_letters[i] = alpha.to_letter[mid[dest[i]] as usize];
            }
        }
    }
    (pt_letters, key)
}

#[derive(Clone, Debug)]
struct Candidate {
    part: &'static str,
    b_size: usize,
    p: usize,
    alpha: AlphaKind,
    cipher: CipherKind,
    order: OrderKind,
    mode: String,
    tail_rule: TailRule,
    pi: Vec<u8>,
    key_str: String,
    bi_ll: f64,
    mono_ll: f64,
    ioc: f64,
    pt: String,
}

fn push_top_k(top: &mut Vec<Candidate>, cand: Candidate, k: usize) {
    if top.len() < k {
        top.push(cand);
        top.sort_by(|a, b| b.bi_ll.partial_cmp(&a.bi_ll).unwrap());
    } else if cand.bi_ll > top[k - 1].bi_ll {
        top[k - 1] = cand;
        top.sort_by(|a, b| b.bi_ll.partial_cmp(&a.bi_ll).unwrap());
    }
}

// ========================== PART A: EXACT CSP BACKTRACKING ==========================

#[derive(Clone, Copy)]
struct SlotCand {
    d: u8,
    len: u8,
    constraints: [(u8, u8); 12], // (residue, req_key)
}

#[derive(Clone, Copy)]
struct PartAJob {
    b_size: usize,
    p: usize,
    alpha: AlphaKind,
    cipher: CipherKind,
    order: OrderKind,
}

struct PartAJobResult {
    nodes: u64,
    capped: bool,
    zero_conflicts: u64,
    best_ioc: f64,
    top: Vec<Candidate>,
}

fn solve_part_a_job(
    job: PartAJob,
    ct_letters: &[u8; N],
    cribs: &[(usize, u8); NUM_CRIBS],
    std_alpha: &Alphabet,
    kry_alpha: &Alphabet,
    scorer: &Scorer,
    node_budget: u64,
) -> PartAJobResult {
    let alpha = match job.alpha {
        AlphaKind::Std => std_alpha,
        AlphaKind::Kryptos => kry_alpha,
    };
    let mut ct_idx = [0u8; N];
    for i in 0..N {
        ct_idx[i] = alpha.to_idx[ct_letters[i] as usize];
    }

    let b = job.b_size;
    let p = job.p;

    // Group cribs by offset s = pos % B
    let mut slot_cribs: [Vec<(usize, u8)>; 16] = Default::default();
    for &(pos, pt_l) in cribs {
        let s = pos % b;
        slot_cribs[s].push((pos, alpha.to_idx[pt_l as usize]));
    }

    // Precompute valid destination offsets d for each source offset s
    let mut slot_cands: [Vec<SlotCand>; 16] = Default::default();
    for s in 0..b {
        for d in 0..b {
            let mut local_key = [255u8; 16];
            let mut ok = true;
            for &(pos, pt_i) in &slot_cribs[s] {
                let blk = pos / b;
                let dest_pos = blk * b + d;
                let res = match job.order {
                    OrderKind::PolyThenBlock => pos % p,
                    OrderKind::BlockThenPoly => dest_pos % p,
                };
                let rk = recover_key(pt_i, ct_idx[dest_pos], job.cipher);
                if local_key[res] == 255 {
                    local_key[res] = rk;
                } else if local_key[res] != rk {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut constraints = [(0u8, 0u8); 12];
                let mut len = 0usize;
                for r in 0..p {
                    if local_key[r] != 255 {
                        constraints[len] = (r as u8, local_key[r]);
                        len += 1;
                    }
                }
                slot_cands[s].push(SlotCand {
                    d: d as u8,
                    len: len as u8,
                    constraints,
                });
            }
        }
        // If any slot has 0 valid candidates, 0 solutions immediately!
        if slot_cands[s].is_empty() {
            return PartAJobResult {
                nodes: 1,
                capped: false,
                zero_conflicts: 0,
                best_ioc: 0.0,
                top: Vec::new(),
            };
        }
    }

    // Order slots by descending crib count, then ascending domain size (MRV)
    let mut order_slots: Vec<usize> = (0..b).collect();
    order_slots.sort_by(|&a, &c| {
        slot_cribs[c]
            .len()
            .cmp(&slot_cribs[a].len())
            .then_with(|| slot_cands[a].len().cmp(&slot_cands[c].len()))
            .then_with(|| a.cmp(&c))
    });

    struct DfsState<'a> {
        job: PartAJob,
        b: usize,
        p: usize,
        ct_idx: &'a [u8; N],
        alpha: &'a Alphabet,
        scorer: &'a Scorer,
        order_slots: &'a [usize],
        slot_cands: &'a [Vec<SlotCand>; 16],
        node_budget: u64,
        nodes: u64,
        capped: bool,
        zero_conflicts: u64,
        best_ioc: f64,
        top: Vec<Candidate>,
        pi: [u8; 16],
        key_assign: [u8; 16],
    }

    fn dfs(st: &mut DfsState, depth: usize, used_mask: u16) {
        if st.capped {
            return;
        }
        st.nodes += 1;
        if st.nodes > st.node_budget {
            st.capped = true;
            return;
        }
        if depth == st.b {
            st.zero_conflicts += 1;
            let pi_slice = &st.pi[0..st.b];
            for &tail_rule in &[TailRule::Untouched, TailRule::Reversed, TailRule::RelativeRank] {
                let (pt_letters, full_key) = fill_and_decrypt(
                    st.ct_idx,
                    st.alpha,
                    st.job.cipher,
                    st.job.order,
                    st.p,
                    &st.key_assign,
                    st.b,
                    pi_slice,
                    ProgMode::Fixed,
                    tail_rule,
                    st.scorer,
                );
                let (bi_ll, mono_ll, ioc) = st.scorer.score_text(&pt_letters);
                if ioc > st.best_ioc {
                    st.best_ioc = ioc;
                }
                let key_str: String = (0..st.p)
                    .map(|r| (st.alpha.to_letter[full_key[r] as usize] + b'A') as char)
                    .collect();
                let cand = Candidate {
                    part: "PartA",
                    b_size: st.b,
                    p: st.p,
                    alpha: st.job.alpha,
                    cipher: st.job.cipher,
                    order: st.job.order,
                    mode: "Fixed".to_string(),
                    tail_rule,
                    pi: pi_slice.to_vec(),
                    key_str,
                    bi_ll,
                    mono_ll,
                    ioc,
                    pt: letters_to_string(&pt_letters),
                };
                push_top_k(&mut st.top, cand, 10);
            }
            return;
        }

        let s = st.order_slots[depth];
        let cands = &st.slot_cands[s];
        for cand in cands {
            let bit = 1u16 << cand.d;
            if (used_mask & bit) != 0 {
                continue;
            }
            // Check constraints
            let mut ok = true;
            let clen = cand.len as usize;
            for i in 0..clen {
                let (res, rk) = cand.constraints[i];
                let cur = st.key_assign[res as usize];
                if cur != 255 && cur != rk {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            // Apply newly assigned residues
            let mut undo = [0u8; 12];
            let mut undo_len = 0usize;
            for i in 0..clen {
                let (res, rk) = cand.constraints[i];
                if st.key_assign[res as usize] == 255 {
                    st.key_assign[res as usize] = rk;
                    undo[undo_len] = res;
                    undo_len += 1;
                }
            }
            st.pi[s] = cand.d;
            dfs(st, depth + 1, used_mask | bit);
            for i in 0..undo_len {
                st.key_assign[undo[i] as usize] = 255;
            }
            if st.capped {
                return;
            }
        }
    }

    let mut state = DfsState {
        job,
        b,
        p,
        ct_idx: &ct_idx,
        alpha,
        scorer,
        order_slots: &order_slots,
        slot_cands: &slot_cands,
        node_budget,
        nodes: 0,
        capped: false,
        zero_conflicts: 0,
        best_ioc: 0.0,
        top: Vec::new(),
        pi: [0u8; 16],
        key_assign: [255u8; 16],
    };

    dfs(&mut state, 0, 0);

    PartAJobResult {
        nodes: state.nodes,
        capped: state.capped,
        zero_conflicts: state.zero_conflicts,
        best_ioc: state.best_ioc,
        top: state.top,
    }
}

// ========================== PART B: PROGRESSIVE / ROTATING BLOCK ==========================

fn gen_all_perms(b: usize) -> Vec<Vec<u8>> {
    let mut fact = 1usize;
    for i in 2..=b {
        fact *= i;
    }
    let mut res = Vec::with_capacity(fact);
    let mut p: Vec<u8> = (0..b as u8).collect();
    // Heap's algorithm
    let mut c = vec![0usize; b];
    res.push(p.clone());
    let mut i = 0;
    while i < b {
        if c[i] < i {
            if i % 2 == 0 {
                p.swap(0, i);
            } else {
                p.swap(c[i], i);
            }
            res.push(p.clone());
            c[i] += 1;
            i = 0;
        } else {
            c[i] = 0;
            i += 1;
        }
    }
    res
}

fn keyword_to_perm(kw: &[u8], b: usize) -> Vec<u8> {
    let mut pairs: Vec<(u8, usize)> = (0..b).map(|i| (kw[i], i)).collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut pi = vec![0u8; b];
    for (rank, &(_, orig_idx)) in pairs.iter().enumerate() {
        pi[orig_idx] = rank as u8;
    }
    pi
}

fn invert_perm(pi: &[u8]) -> Vec<u8> {
    let mut inv = vec![0u8; pi.len()];
    for (i, &v) in pi.iter().enumerate() {
        inv[v as usize] = i as u8;
    }
    inv
}

fn gen_keyword_perms(b: usize) -> Vec<Vec<u8>> {
    let mut set: HashSet<Vec<u8>> = HashSet::new();
    let std_bytes = STD_ALPHA_STR.as_bytes();
    let kry_bytes = KRYPTOS_ALPHA_STR.as_bytes();

    // Add identity and reverse
    let ident: Vec<u8> = (0..b as u8).collect();
    let rev: Vec<u8> = (0..b as u8).rev().collect();
    set.insert(ident);
    set.insert(rev);

    for &kw_str in KRYPTOS_KEYWORDS {
        let kb = kw_str.as_bytes();
        // Variant 1: cyclic repeat
        let mut v1 = Vec::with_capacity(b);
        for i in 0..b {
            v1.push(kb[i % kb.len()]);
        }
        // Variant 2: pad with STD alphabet
        let mut v2 = Vec::with_capacity(b);
        for &ch in kb {
            if v2.len() < b {
                v2.push(ch);
            }
        }
        let mut idx = 0;
        while v2.len() < b {
            v2.push(std_bytes[idx % 26]);
            idx += 1;
        }
        // Variant 3: pad with KRYPTOS alphabet
        let mut v3 = Vec::with_capacity(b);
        for &ch in kb {
            if v3.len() < b {
                v3.push(ch);
            }
        }
        let mut idx = 0;
        while v3.len() < b {
            v3.push(kry_bytes[idx % 26]);
            idx += 1;
        }
        // Variant 4: unique letters from kw + KRYPTOS alphabet
        let mut v4 = Vec::with_capacity(b);
        for &ch in kb.iter().chain(kry_bytes.iter()) {
            if !v4.contains(&ch) {
                v4.push(ch);
                if v4.len() == b {
                    break;
                }
            }
        }

        for v in &[v1, v2, v3, v4] {
            let p1 = keyword_to_perm(v, b);
            let p1_inv = invert_perm(&p1);
            let mut p1_rev = p1.clone();
            p1_rev.reverse();
            let p1_rev_inv = invert_perm(&p1_rev);
            set.insert(p1);
            set.insert(p1_inv);
            set.insert(p1_rev);
            set.insert(p1_rev_inv);
        }
    }
    let mut res: Vec<Vec<u8>> = set.into_iter().collect();
    res.sort();
    res
}

struct PartBTask {
    b_size: usize,
    pi: Vec<u8>,
    mode: ProgMode,
}

struct PartBStats {
    configs_tested: u64,
    zero_conflicts: u64,
    crib_best: usize,
    best_ioc: f64,
    top: Vec<Candidate>,
}

fn exact_crib_matches_and_key(
    req_key: &[u8; NUM_CRIBS],
    key_pos: &[usize; NUM_CRIBS],
    p: usize,
) -> (usize, [u8; 16]) {
    let mut counts = [[0u8; 26]; 13];
    for i in 0..NUM_CRIBS {
        let r = key_pos[i] % p;
        counts[r][req_key[i] as usize] += 1;
    }
    let mut total = 0usize;
    let mut key = [255u8; 16];
    for r in 0..p {
        let mut mx = 0u8;
        let mut best_k = 255u8;
        for k in 0..26u8 {
            if counts[r][k as usize] > mx {
                mx = counts[r][k as usize];
                best_k = k;
            }
        }
        total += mx as usize;
        key[r] = best_k;
    }
    (total, key)
}

fn run_part_b(
    ct_letters: &[u8; N],
    cribs: &[(usize, u8); NUM_CRIBS],
    std_alpha: &Alphabet,
    kry_alpha: &Alphabet,
    scorer: &Scorer,
    b_exhaustive_range: std::ops::RangeInclusive<usize>,
    b_keyword_range: std::ops::RangeInclusive<usize>,
    p_max: usize,
) -> (PartBStats, usize, usize) {
    let mut tasks: Vec<PartBTask> = Vec::new();
    let mut total_perms_exh = 0usize;
    let mut total_perms_kw = 0usize;

    for b in b_exhaustive_range {
        let perms = gen_all_perms(b);
        total_perms_exh += perms.len();
        for pi in perms {
            for step in 1..b {
                tasks.push(PartBTask { b_size: b, pi: pi.clone(), mode: ProgMode::RotOut(step) });
                tasks.push(PartBTask { b_size: b, pi: pi.clone(), mode: ProgMode::RotIn(step) });
            }
            tasks.push(PartBTask { b_size: b, pi, mode: ProgMode::AltInv });
        }
    }

    for b in b_keyword_range {
        let perms = gen_keyword_perms(b);
        total_perms_kw += perms.len();
        for pi in perms {
            for step in 1..b {
                tasks.push(PartBTask { b_size: b, pi: pi.clone(), mode: ProgMode::RotOut(step) });
                tasks.push(PartBTask { b_size: b, pi: pi.clone(), mode: ProgMode::RotIn(step) });
            }
            tasks.push(PartBTask { b_size: b, pi, mode: ProgMode::AltInv });
        }
    }

    let tasks = Arc::new(tasks);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let mut ct_idx_std = [0u8; N];
    let mut ct_idx_kry = [0u8; N];
    for i in 0..N {
        ct_idx_std[i] = std_alpha.to_idx[ct_letters[i] as usize];
        ct_idx_kry[i] = kry_alpha.to_idx[ct_letters[i] as usize];
    }
    let mut crib_pt_std = [0u8; NUM_CRIBS];
    let mut crib_pt_kry = [0u8; NUM_CRIBS];
    let mut crib_pos = [0usize; NUM_CRIBS];
    for i in 0..NUM_CRIBS {
        crib_pos[i] = cribs[i].0;
        crib_pt_std[i] = std_alpha.to_idx[cribs[i].1 as usize];
        crib_pt_kry[i] = kry_alpha.to_idx[cribs[i].1 as usize];
    }

    let std_a = Arc::new(std_alpha.clone());
    let kry_a = Arc::new(kry_alpha.clone());
    let scorer_arc = Arc::new(Scorer::new());

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for _ in 0..NUM_THREADS {
        let tasks = Arc::clone(&tasks);
        let next_idx = Arc::clone(&next_idx);
        let std_a = Arc::clone(&std_a);
        let kry_a = Arc::clone(&kry_a);
        let scorer = Arc::clone(&scorer_arc);

        handles.push(thread::spawn(move || {
            let mut stats = PartBStats {
                configs_tested: 0,
                zero_conflicts: 0,
                crib_best: 0,
                best_ioc: 0.0,
                top: Vec::new(),
            };
            let chunk = 256;
            loop {
                let start = next_idx.fetch_add(chunk, Ordering::Relaxed);
                if start >= tasks.len() {
                    break;
                }
                let end = (start + chunk).min(tasks.len());
                for t_idx in start..end {
                    let task = &tasks[t_idx];
                    let b = task.b_size;
                    let pi = &task.pi;
                    let mut pi_inv = [0u8; 16];
                    for s in 0..b {
                        pi_inv[pi[s] as usize] = s as u8;
                    }

                    // Compute dest_crib for the 24 crib positions
                    let mut dest_crib = [0usize; NUM_CRIBS];
                    for k in 0..NUM_CRIBS {
                        let pos = crib_pos[k];
                        let blk = pos / b;
                        let s = pos % b;
                        let d = match task.mode {
                            ProgMode::Fixed => pi[s] as usize,
                            ProgMode::RotOut(step) => (pi[s] as usize + blk * step) % b,
                            ProgMode::RotIn(step) => pi[(s + blk * step) % b] as usize,
                            ProgMode::AltInv => {
                                if blk % 2 == 0 {
                                    pi[s] as usize
                                } else {
                                    pi_inv[s] as usize
                                }
                            }
                        };
                        dest_crib[k] = blk * b + d;
                    }

                    for alpha_idx in 0..2 {
                        let (alpha, ct_idx, crib_pt) = if alpha_idx == 0 {
                            (&*std_a, &ct_idx_std, &crib_pt_std)
                        } else {
                            (&*kry_a, &ct_idx_kry, &crib_pt_kry)
                        };
                        for &cipher in &[CipherKind::Vig, CipherKind::Beau, CipherKind::Var] {
                            let mut req_key = [0u8; NUM_CRIBS];
                            for k in 0..NUM_CRIBS {
                                req_key[k] = recover_key(crib_pt[k], ct_idx[dest_crib[k]], cipher);
                            }

                            for &order in &[OrderKind::PolyThenBlock, OrderKind::BlockThenPoly] {
                                let key_pos = match order {
                                    OrderKind::PolyThenBlock => &crib_pos,
                                    OrderKind::BlockThenPoly => &dest_crib,
                                };

                                for p in 1..=p_max {
                                    stats.configs_tested += 1;
                                    // Fast 0-conflict + near-miss check
                                    let mut assigned = [255u8; 16];
                                    let mut conflicts = 0usize;
                                    let max_allowed = if stats.crib_best >= 18 {
                                        (NUM_CRIBS - stats.crib_best).min(6)
                                    } else {
                                        6
                                    };
                                    for k in 0..NUM_CRIBS {
                                        let r = key_pos[k] % p;
                                        let rk = req_key[k];
                                        if assigned[r] == 255 {
                                            assigned[r] = rk;
                                        } else if assigned[r] != rk {
                                            conflicts += 1;
                                            if conflicts > max_allowed {
                                                break;
                                            }
                                        }
                                    }
                                    if conflicts == 0 {
                                        stats.zero_conflicts += 1;
                                        stats.crib_best = NUM_CRIBS;
                                        for &tail_rule in &[
                                            TailRule::Untouched,
                                            TailRule::Reversed,
                                            TailRule::RelativeRank,
                                        ] {
                                            let (pt_letters, full_key) = fill_and_decrypt(
                                                ct_idx,
                                                alpha,
                                                cipher,
                                                order,
                                                p,
                                                &assigned,
                                                b,
                                                pi,
                                                task.mode,
                                                tail_rule,
                                                &scorer,
                                            );
                                            let (bi_ll, mono_ll, ioc) = scorer.score_text(&pt_letters);
                                            if ioc > stats.best_ioc {
                                                stats.best_ioc = ioc;
                                            }
                                            let key_str: String = (0..p)
                                                .map(|r| (alpha.to_letter[full_key[r] as usize] + b'A') as char)
                                                .collect();
                                            let cand = Candidate {
                                                part: "PartB",
                                                b_size: b,
                                                p,
                                                alpha: alpha.kind,
                                                cipher,
                                                order,
                                                mode: task.mode.label(),
                                                tail_rule,
                                                pi: pi.clone(),
                                                key_str,
                                                bi_ll,
                                                mono_ll,
                                                ioc,
                                                pt: letters_to_string(&pt_letters),
                                            };
                                            push_top_k(&mut stats.top, cand, 10);
                                        }
                                    } else if conflicts <= max_allowed && stats.crib_best < NUM_CRIBS {
                                        let (m, maj_key) = exact_crib_matches_and_key(&req_key, key_pos, p);
                                        if m >= stats.crib_best && m >= 18 {
                                            if m > stats.crib_best {
                                                stats.crib_best = m;
                                            }
                                            let (pt_letters, _) = fill_and_decrypt(
                                                ct_idx,
                                                alpha,
                                                cipher,
                                                order,
                                                p,
                                                &maj_key,
                                                b,
                                                pi,
                                                task.mode,
                                                TailRule::Untouched,
                                                &scorer,
                                            );
                                            let (_, _, ioc) = scorer.score_text(&pt_letters);
                                            if ioc > stats.best_ioc {
                                                stats.best_ioc = ioc;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            stats
        }));
    }

    let mut total = PartBStats {
        configs_tested: 0,
        zero_conflicts: 0,
        crib_best: 0,
        best_ioc: 0.0,
        top: Vec::new(),
    };
    for h in handles {
        let s = h.join().unwrap();
        total.configs_tested += s.configs_tested;
        total.zero_conflicts += s.zero_conflicts;
        if s.crib_best > total.crib_best {
            total.crib_best = s.crib_best;
        }
        if s.best_ioc > total.best_ioc {
            total.best_ioc = s.best_ioc;
        }
        for c in s.top {
            push_top_k(&mut total.top, c, 20);
        }
    }
    let _ = scorer;
    (total, total_perms_exh, total_perms_kw)
}

// ========================== SYNTHETIC SELF-TEST ==========================

fn run_synthetic_tests(std_alpha: &Alphabet, kry_alpha: &Alphabet, cribs: &[(usize, u8); NUM_CRIBS], scorer: &Scorer) {
    println!("=== Running Synthetic Self-Tests ===");
    let synth_pt_str = "THEQUICKBROWNFOXJUMPSEASTNORTHEASTOVERTHELAZYDOGINTHEDARKFORESTBERLINCLOCKSTRIKESMIDNIGHTATTHEEND";
    assert_eq!(synth_pt_str.len(), N);
    assert_eq!(&synth_pt_str[CRIB1_START..CRIB1_START + CRIB1_STR.len()], CRIB1_STR);
    assert_eq!(&synth_pt_str[CRIB2_START..CRIB2_START + CRIB2_STR.len()], CRIB2_STR);
    let synth_pt = str_to_letters(synth_pt_str);

    // Test 1a: B = 11 Block Transposition + p = 7 Vigenere (Order1: Poly -> Block, KRYPTOS, RelativeRank tail)
    let pi_11: [u8; 11] = [3, 7, 0, 10, 4, 1, 9, 2, 6, 8, 5];
    let key_7_str = "PALIMPS";
    let key_7: Vec<u8> = key_7_str.bytes().map(|b| kry_alpha.to_idx[(b - b'A') as usize]).collect();

    let ct_1a = encrypt_full(
        &synth_pt,
        kry_alpha,
        CipherKind::Vig,
        OrderKind::PolyThenBlock,
        &key_7,
        11,
        &pi_11,
        ProgMode::Fixed,
        TailRule::RelativeRank,
    );
    let t0 = Instant::now();
    let res_1a = solve_part_a_job(
        PartAJob {
            b_size: 11,
            p: 7,
            alpha: AlphaKind::Kryptos,
            cipher: CipherKind::Vig,
            order: OrderKind::PolyThenBlock,
        },
        &ct_1a,
        cribs,
        std_alpha,
        kry_alpha,
        scorer,
        NODE_BUDGET,
    );
    let found_1a = res_1a.top.iter().any(|c| c.pt == synth_pt_str);
    println!(
        "  [Test 1a] B=11 Block + p=7 Vig (Order1 Poly->Block, KRYPTOS): nodes={}, zero_conf={}, exact_97_recovered={}, time={:.3}s",
        res_1a.nodes,
        res_1a.zero_conflicts,
        found_1a,
        t0.elapsed().as_secs_f64()
    );
    assert!(found_1a, "Synthetic Test 1a FAILED to recover exact 97-char plaintext!");

    // Test 1b: B = 11 Block Transposition + p = 7 Vigenere (Order2: Block -> Poly, STD, Untouched tail)
    let key_7_std: Vec<u8> = key_7_str.bytes().map(|b| std_alpha.to_idx[(b - b'A') as usize]).collect();
    let ct_1b = encrypt_full(
        &synth_pt,
        std_alpha,
        CipherKind::Vig,
        OrderKind::BlockThenPoly,
        &key_7_std,
        11,
        &pi_11,
        ProgMode::Fixed,
        TailRule::Untouched,
    );
    let t1 = Instant::now();
    let res_1b = solve_part_a_job(
        PartAJob {
            b_size: 11,
            p: 7,
            alpha: AlphaKind::Std,
            cipher: CipherKind::Vig,
            order: OrderKind::BlockThenPoly,
        },
        &ct_1b,
        cribs,
        std_alpha,
        kry_alpha,
        scorer,
        NODE_BUDGET,
    );
    let found_1b = res_1b.top.iter().any(|c| c.pt == synth_pt_str);
    println!(
        "  [Test 1b] B=11 Block + p=7 Vig (Order2 Block->Poly, STD):     nodes={}, zero_conf={}, exact_97_recovered={}, time={:.3}s",
        res_1b.nodes,
        res_1b.zero_conflicts,
        found_1b,
        t1.elapsed().as_secs_f64()
    );
    assert!(found_1b, "Synthetic Test 1b FAILED to recover exact 97-char plaintext!");

    // Test 2: Progressive Rotating Block B = 6 + Beaufort p = 5
    let pi_6: [u8; 6] = [2, 5, 0, 4, 1, 3];
    let key_5_str = "CLOCK";
    let key_5: Vec<u8> = key_5_str.bytes().map(|b| std_alpha.to_idx[(b - b'A') as usize]).collect();
    let ct_2 = encrypt_full(
        &synth_pt,
        std_alpha,
        CipherKind::Beau,
        OrderKind::BlockThenPoly,
        &key_5,
        6,
        &pi_6,
        ProgMode::RotOut(2),
        TailRule::Untouched,
    );
    let t2 = Instant::now();
    let (res_2, _, _) = run_part_b(&ct_2, cribs, std_alpha, kry_alpha, scorer, 6..=6, 1..=0, 5);
    let found_2 = res_2.top.iter().any(|c| c.pt == synth_pt_str);
    println!(
        "  [Test 2 ] ProgRot B=6 (step=2) + p=5 Beau (Order2, STD):       configs={}, zero_conf={}, exact_97_recovered={}, time={:.3}s",
        res_2.configs_tested,
        res_2.zero_conflicts,
        found_2,
        t2.elapsed().as_secs_f64()
    );
    assert!(found_2, "Synthetic Test 2 FAILED to recover exact 97-char plaintext!");
    println!("=== All Synthetic Self-Tests PASSED (24/24 cribs + exact 97-char PT)! ===\n");
}

fn main() {
    let total_start = Instant::now();
    let std_alpha = Alphabet::new(AlphaKind::Std, STD_ALPHA_STR);
    let kry_alpha = Alphabet::new(AlphaKind::Kryptos, KRYPTOS_ALPHA_STR);
    let cribs = build_cribs();
    let scorer = Scorer::new();
    let k4_ct = str_to_letters(K4_CT_STR);

    // 1. Synthetic Self-Tests
    run_synthetic_tests(&std_alpha, &kry_alpha, &cribs, &scorer);

    // 2. Part A: Exact Exhaustive CSP Backtracking for B = 2..14 x p = 1..12
    println!("=== Part A: Exact Exhaustive CSP Backtracking (B=2..14 x p=1..12) ===");
    let part_a_start = Instant::now();
    let mut jobs = Vec::new();
    for b in 2..=14 {
        for p in 1..=12 {
            for &alpha in &[AlphaKind::Std, AlphaKind::Kryptos] {
                for &cipher in &[CipherKind::Vig, CipherKind::Beau, CipherKind::Var] {
                    for &order in &[OrderKind::PolyThenBlock, OrderKind::BlockThenPoly] {
                        jobs.push(PartAJob { b_size: b, p, alpha, cipher, order });
                    }
                }
            }
        }
    }
    // Sort jobs descending by B then p so largest jobs start first (better load balancing across 16 threads)
    jobs.sort_by(|a, b| b.b_size.cmp(&a.b_size).then_with(|| b.p.cmp(&a.p)));
    let total_jobs_a = jobs.len();

    let jobs_arc = Arc::new(jobs);
    let next_job = Arc::new(AtomicUsize::new(0));
    let std_arc = Arc::new(std_alpha.clone());
    let kry_arc = Arc::new(kry_alpha.clone());
    let scorer_arc = Arc::new(Scorer::new());

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for _ in 0..NUM_THREADS {
        let jobs = Arc::clone(&jobs_arc);
        let next_job = Arc::clone(&next_job);
        let std_a = Arc::clone(&std_arc);
        let kry_a = Arc::clone(&kry_arc);
        let sc = Arc::clone(&scorer_arc);
        handles.push(thread::spawn(move || {
            let mut nodes = 0u64;
            let mut exact_jobs = 0usize;
            let mut capped_jobs = 0usize;
            let mut exact_p1_10 = 0usize;
            let mut capped_p1_10 = 0usize;
            let mut zero_conf = 0u64;
            let mut zero_conf_p1_10 = 0u64;
            let mut best_ioc = 0.0f64;
            let mut top: Vec<Candidate> = Vec::new();
            let mut capped_details: Vec<(usize, usize)> = Vec::new();

            loop {
                let idx = next_job.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let job = jobs[idx];
                let res = solve_part_a_job(job, &k4_ct, &cribs, &std_a, &kry_a, &sc, NODE_BUDGET);
                nodes += res.nodes;
                if res.capped {
                    capped_jobs += 1;
                    if job.p <= 10 {
                        capped_p1_10 += 1;
                    }
                    capped_details.push((job.b_size, job.p));
                } else {
                    exact_jobs += 1;
                    if job.p <= 10 {
                        exact_p1_10 += 1;
                    }
                }
                zero_conf += res.zero_conflicts;
                if job.p <= 10 {
                    zero_conf_p1_10 += res.zero_conflicts;
                }
                if res.best_ioc > best_ioc {
                    best_ioc = res.best_ioc;
                }
                for c in res.top {
                    push_top_k(&mut top, c, 20);
                }
            }
            (nodes, exact_jobs, capped_jobs, exact_p1_10, capped_p1_10, zero_conf, zero_conf_p1_10, best_ioc, top, capped_details)
        }));
    }

    let mut part_a_nodes = 0u64;
    let mut part_a_exact = 0usize;
    let mut part_a_capped = 0usize;
    let mut part_a_exact_p1_10 = 0usize;
    let mut part_a_capped_p1_10 = 0usize;
    let mut part_a_zero_conf = 0u64;
    let mut part_a_zero_conf_p1_10 = 0u64;
    let mut part_a_best_ioc = 0.0f64;
    let mut part_a_top: Vec<Candidate> = Vec::new();
    let mut capped_bp: Vec<(usize, usize)> = Vec::new();

    for h in handles {
        let (n, ex, cap, ex10, cap10, zc, zc10, ioc, top, cd) = h.join().unwrap();
        part_a_nodes += n;
        part_a_exact += ex;
        part_a_capped += cap;
        part_a_exact_p1_10 += ex10;
        part_a_capped_p1_10 += cap10;
        part_a_zero_conf += zc;
        part_a_zero_conf_p1_10 += zc10;
        if ioc > part_a_best_ioc {
            part_a_best_ioc = ioc;
        }
        for c in top {
            push_top_k(&mut part_a_top, c, 20);
        }
        capped_bp.extend(cd);
    }
    let part_a_secs = part_a_start.elapsed().as_secs_f64();
    println!(
        "Part A done in {:.2}s: jobs={} (exact={}, capped={}) [p=1..10: exact={}, capped={}, 0-conf={}], CSP_nodes={}, 0-conflict_solutions={}, best_ioc={:.5}",
        part_a_secs, total_jobs_a, part_a_exact, part_a_capped, part_a_exact_p1_10, part_a_capped_p1_10, part_a_zero_conf_p1_10, part_a_nodes, part_a_zero_conf, part_a_best_ioc
    );
    if !part_a_top.is_empty() {
        println!("Part A Top Candidates (by bigram LL):");
        for (i, c) in part_a_top.iter().take(5).enumerate() {
            println!(
                "  #{}: B={} p={} {} {} {} tail={} key={} bi_ll={:.4} mono_ll={:.4} ioc={:.5} pi={:?}",
                i + 1, c.b_size, c.p, c.alpha.name(), c.cipher.name(), c.order.name(),
                c.tail_rule.name(), c.key_str, c.bi_ll, c.mono_ll, c.ioc, c.pi
            );
            println!("      PT: {}", c.pt);
        }
    }

    // 3. Part B: Progressive / Rotating Block Permutation (B=3..9 exhaustive + B=10..16 keyword x p=1..12)
    println!("\n=== Part B: Progressive / Rotating Block Permutation (B=3..9 exh + B=10..16 kw x p=1..12) ===");
    let part_b_start = Instant::now();
    let (part_b_stats, perms_exh, perms_kw) =
        run_part_b(&k4_ct, &cribs, &std_alpha, &kry_alpha, &scorer, 3..=9, 10..=16, 12);
    let part_b_secs = part_b_start.elapsed().as_secs_f64();
    println!(
        "Part B done in {:.2}s: perms_exh(B=3..9)={}, perms_kw(B=10..16)={}, configs_tested={}, 0-conflict_solutions={}, crib_best={}/24, best_ioc={:.5}",
        part_b_secs, perms_exh, perms_kw, part_b_stats.configs_tested, part_b_stats.zero_conflicts, part_b_stats.crib_best, part_b_stats.best_ioc
    );
    if !part_b_stats.top.is_empty() {
        println!("Part B Top Candidates (by bigram LL):");
        for (i, c) in part_b_stats.top.iter().take(5).enumerate() {
            println!(
                "  #{}: B={} p={} {} {} {} mode={} tail={} key={} bi_ll={:.4} mono_ll={:.4} ioc={:.5}",
                i + 1, c.b_size, c.p, c.alpha.name(), c.cipher.name(), c.order.name(),
                c.mode, c.tail_rule.name(), c.key_str, c.bi_ll, c.mono_ll, c.ioc
            );
            println!("      PT: {}", c.pt);
        }
    }

    let overall_zero_conf = part_a_zero_conf + part_b_stats.zero_conflicts;
    let overall_crib_best = if overall_zero_conf > 0 { 24 } else { part_b_stats.crib_best };
    let overall_best_ioc = part_a_best_ioc.max(part_b_stats.best_ioc);
    let total_secs = total_start.elapsed().as_secs_f64();

    // Combine top candidates
    let mut all_top: Vec<Candidate> = Vec::new();
    for c in &part_a_top {
        push_top_k(&mut all_top, c.clone(), 20);
    }
    for c in &part_b_stats.top {
        push_top_k(&mut all_top, c.clone(), 20);
    }

    println!("\n=== H100 SUMMARY ===");
    println!("Total runtime: {:.2}s", total_secs);
    println!("Part A: jobs={} (exact={}, capped={}), CSP_nodes={}, 0-conflict={}", total_jobs_a, part_a_exact, part_a_capped, part_a_nodes, part_a_zero_conf);
    println!("Part B: perms_exh={}, perms_kw={}, configs={}, 0-conflict={}, crib_best={}/24", perms_exh, perms_kw, part_b_stats.configs_tested, part_b_stats.zero_conflicts, part_b_stats.crib_best);
    println!("Overall: 0-conflict={}, crib_best={}/24, best_ioc={:.5}", overall_zero_conf, overall_crib_best, overall_best_ioc);

    // Write JSON report
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"total_runtime_secs\": {:.3},\n", total_secs));
    json.push_str("  \"synthetic_tests_passed\": true,\n");
    json.push_str("  \"part_a\": {\n");
    json.push_str(&format!("    \"runtime_secs\": {:.3},\n", part_a_secs));
    json.push_str(&format!("    \"total_jobs\": {},\n", total_jobs_a));
    json.push_str(&format!("    \"exact_jobs\": {},\n", part_a_exact));
    json.push_str(&format!("    \"capped_jobs\": {},\n", part_a_capped));
    json.push_str(&format!("    \"exact_jobs_p1_10\": {},\n", part_a_exact_p1_10));
    json.push_str(&format!("    \"capped_jobs_p1_10\": {},\n", part_a_capped_p1_10));
    json.push_str(&format!("    \"node_budget\": {},\n", NODE_BUDGET));
    json.push_str(&format!("    \"csp_nodes\": {},\n", part_a_nodes));
    json.push_str(&format!("    \"zero_conflicts\": {},\n", part_a_zero_conf));
    json.push_str(&format!("    \"best_ioc\": {:.6}\n", part_a_best_ioc));
    json.push_str("  },\n");
    json.push_str("  \"part_b\": {\n");
    json.push_str(&format!("    \"runtime_secs\": {:.3},\n", part_b_secs));
    json.push_str(&format!("    \"perms_exhaustive_b3_9\": {},\n", perms_exh));
    json.push_str(&format!("    \"perms_keyword_b10_16\": {},\n", perms_kw));
    json.push_str(&format!("    \"configs_tested\": {},\n", part_b_stats.configs_tested));
    json.push_str(&format!("    \"zero_conflicts\": {},\n", part_b_stats.zero_conflicts));
    json.push_str(&format!("    \"crib_best\": {},\n", part_b_stats.crib_best));
    json.push_str(&format!("    \"best_ioc\": {:.6}\n", part_b_stats.best_ioc));
    json.push_str("  },\n");
    json.push_str("  \"overall\": {\n");
    json.push_str(&format!("    \"zero_conflicts\": {},\n", overall_zero_conf));
    json.push_str(&format!("    \"crib_best\": {},\n", overall_crib_best));
    json.push_str(&format!("    \"best_ioc\": {:.6},\n", overall_best_ioc));
    json.push_str("    \"top_candidates\": [\n");
    for (i, c) in all_top.iter().take(10).enumerate() {
        let comma = if i + 1 < all_top.len().min(10) { "," } else { "" };
        json.push_str(&format!(
            "      {{\"part\":\"{}\",\"B\":{},\"p\":{},\"alpha\":\"{}\",\"cipher\":\"{}\",\"order\":\"{}\",\"mode\":\"{}\",\"tail\":\"{}\",\"key\":\"{}\",\"bi_ll\":{:.4},\"mono_ll\":{:.4},\"ioc\":{:.5},\"pt\":\"{}\"}}{}\n",
            c.part, c.b_size, c.p, c.alpha.name(), c.cipher.name(), c.order.name(),
            c.mode, c.tail_rule.name(), c.key_str, c.bi_ll, c.mono_ll, c.ioc, c.pt, comma
        ));
    }
    json.push_str("    ]\n");
    json.push_str("  }\n");
    json.push_str("}\n");

    let out_path = "results.json";
    fs::write(out_path, json).expect("Failed to write results.json");
    println!("Saved results to {}", out_path);
}
