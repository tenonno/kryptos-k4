use std::collections::HashSet;
use std::fs;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";

const ENGLISH_FREQ: [f64; 26] = [
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153, 0.772, 4.025, 2.406,
    6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056, 2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlphaId {
    Std = 0,
    Kryptos = 1,
}

impl AlphaId {
    fn name(self) -> &'static str {
        match self {
            AlphaId::Std => "STD",
            AlphaId::Kryptos => "KRYPTOS",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PolyMode {
    Vig = 0,
    Beau = 1,
    Var = 2,
}

impl PolyMode {
    fn name(self) -> &'static str {
        match self {
            PolyMode::Vig => "Vig",
            PolyMode::Beau => "Beau",
            PolyMode::Var => "Var",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrderMode {
    PolyThenTrans = 0,
    TransThenPoly = 1,
    Sandwich = 2,
}

impl OrderMode {
    fn name(self) -> &'static str {
        match self {
            OrderMode::PolyThenTrans => "Poly->C1->C2",
            OrderMode::TransThenPoly => "C1->C2->Poly",
            OrderMode::Sandwich => "C1->Poly->C2",
        }
    }
}

struct AlphaTable {
    char_to_idx: [u8; 26], // input: ascii - b'A', output: 0..26 in alpha
    idx_to_char: [u8; 26], // input: 0..26 in alpha, output: ascii - b'A'
}

impl AlphaTable {
    fn new(alpha_str: &str) -> Self {
        let mut char_to_idx = [0u8; 26];
        let mut idx_to_char = [0u8; 26];
        for (i, &b) in alpha_str.as_bytes().iter().enumerate() {
            let c = (b - b'A') as usize;
            char_to_idx[c] = i as u8;
            idx_to_char[i] = c as u8;
        }
        Self {
            char_to_idx,
            idx_to_char,
        }
    }
}

struct ProblemData {
    ct_idx: [[u8; N]; 2],       // ct_idx[alpha][pos] in 0..26
    crib_pos: [usize; 24],      // plaintext positions of the 24 cribs
    crib_pt_idx: [[u8; 24]; 2], // crib_pt_idx[alpha][c] in 0..26
    plain_res: [[u8; 24]; 13],  // plain_res[p][c] = crib_pos[c] % p
    alphas: [AlphaTable; 2],
    mono_ll: [f64; 26],
}

impl ProblemData {
    fn new(ct_str: &str) -> Self {
        let alphas = [
            AlphaTable::new(STD_ALPHA_STR),
            AlphaTable::new(KRYPTOS_ALPHA_STR),
        ];
        let mut ct_idx = [[0u8; N]; 2];
        let ct_bytes = ct_str.as_bytes();
        assert_eq!(ct_bytes.len(), N);
        for a in 0..2 {
            for i in 0..N {
                ct_idx[a][i] = alphas[a].char_to_idx[(ct_bytes[i] - b'A') as usize];
            }
        }
        let mut crib_pos = [0usize; 24];
        let mut crib_chars = [0u8; 24];
        for (i, &b) in CRIB1_STR.as_bytes().iter().enumerate() {
            crib_pos[i] = CRIB1_START + i;
            crib_chars[i] = b - b'A';
        }
        for (i, &b) in CRIB2_STR.as_bytes().iter().enumerate() {
            crib_pos[13 + i] = CRIB2_START + i;
            crib_chars[13 + i] = b - b'A';
        }
        let mut crib_pt_idx = [[0u8; 24]; 2];
        for a in 0..2 {
            for c in 0..24 {
                crib_pt_idx[a][c] = alphas[a].char_to_idx[crib_chars[c] as usize];
            }
        }
        let mut plain_res = [[0u8; 24]; 13];
        for p in 1..=12 {
            for c in 0..24 {
                plain_res[p][c] = (crib_pos[c] % p) as u8;
            }
        }
        let mut mono_ll = [0.0f64; 26];
        for i in 0..26 {
            mono_ll[i] = (ENGLISH_FREQ[i] / 100.0).ln();
        }
        Self {
            ct_idx,
            crib_pos,
            crib_pt_idx,
            plain_res,
            alphas,
            mono_ll,
        }
    }
}

#[inline]
fn poly_enc(pt: u8, k: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => (pt + k) % 26,
        PolyMode::Beau => (k + 26 - pt) % 26,
        PolyMode::Var => (pt + 26 - k) % 26,
    }
}

#[inline]
fn poly_dec(ct: u8, k: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => (ct + 26 - k) % 26,
        PolyMode::Beau => (k + 26 - ct) % 26,
        PolyMode::Var => (ct + k) % 26,
    }
}

#[inline]
fn recover_key(pt: u8, ct: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => (ct + 26 - pt) % 26,
        PolyMode::Beau => (ct + pt) % 26,
        PolyMode::Var => (pt + 26 - ct) % 26,
    }
}

/// Columnar transposition forward map: enc_dest[src] = dst.
/// Write row-by-row into width w, read out columns in `col_order`.
fn columnar_perm(col_order: &[usize]) -> [u8; N] {
    let w = col_order.len();
    let mut enc_dest = [0u8; N];
    let mut out_idx = 0usize;
    for &c in col_order {
        let mut pos = c;
        while pos < N {
            enc_dest[pos] = out_idx as u8;
            out_idx += 1;
            pos += w;
        }
    }
    debug_assert_eq!(out_idx, N);
    enc_dest
}

/// Compose two forward permutations: apply c1 first, then c2.
/// Input position i -> c1[i] -> c2[c1[i]].
#[inline]
fn compose_perm(c1: &[u8; N], c2: &[u8; N]) -> [u8; N] {
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = c2[c1[i] as usize];
    }
    out
}

fn keyword_to_col_order(kw: &str) -> Vec<usize> {
    let bytes = kw.as_bytes();
    let mut order: Vec<usize> = (0..bytes.len()).collect();
    order.sort_by_key(|&i| (bytes[i], i));
    order
}

fn generate_all_perms(w: usize) -> Vec<Vec<usize>> {
    let mut a: Vec<usize> = (0..w).collect();
    let mut res = Vec::new();
    // Heap's algorithm
    fn heap(k: usize, a: &mut [usize], res: &mut Vec<Vec<usize>>) {
        if k == 1 {
            res.push(a.to_vec());
            return;
        }
        heap(k - 1, a, res);
        for i in 0..(k - 1) {
            if k % 2 == 0 {
                a.swap(i, k - 1);
            } else {
                a.swap(0, k - 1);
            }
            heap(k - 1, a, res);
        }
    }
    heap(w, &mut a, &mut res);
    res
}

#[inline]
fn compute_ioc(pt_chars: &[u8; N]) -> f64 {
    let mut counts = [0u32; 26];
    for &c in pt_chars.iter() {
        counts[c as usize] += 1;
    }
    let mut num = 0u32;
    for &cnt in counts.iter() {
        if cnt > 1 {
            num += cnt * (cnt - 1);
        }
    }
    (num as f64) / ((N * (N - 1)) as f64)
}

/// Fast exact crib match evaluator.
/// Returns exact matches (0..=24) whenever exact_matches >= min_interesting,
/// otherwise returns an upper bound (< min_interesting).
#[inline]
fn eval_crib_matches(keys: &[u8; 24], res: &[u8; 24], p: usize, min_interesting: u8) -> u8 {
    let mut first_k = [255u8; 12];
    let mut conflicted = [false; 12];
    let mut num_conflicted = 0u8;
    for c in 0..24 {
        let r = res[c] as usize;
        let k = keys[c];
        let fk = first_k[r];
        if fk == 255 {
            first_k[r] = k;
        } else if fk != k && !conflicted[r] {
            conflicted[r] = true;
            num_conflicted += 1;
        }
    }
    let upper = 24 - num_conflicted;
    if upper == 24 || upper < min_interesting {
        return upper;
    }
    // Exact mode count per residue
    let mut total = 0u8;
    for r in 0..p {
        let mut counts = [0u8; 26];
        let mut max_c = 0u8;
        for c in 0..24 {
            if res[c] as usize == r {
                let k = keys[c] as usize;
                counts[k] += 1;
                if counts[k] > max_c {
                    max_c = counts[k];
                }
            }
        }
        total += max_c;
    }
    total
}

fn decrypt_and_score(
    data: &ProblemData,
    perm_p: &[u8; N],
    perm_c1: Option<&[u8; N]>,
    order: OrderMode,
    alpha: AlphaId,
    mode: PolyMode,
    p: usize,
) -> (Vec<u8>, String, f64, u8) {
    let a = alpha as usize;
    let mut crib_keys = [0u8; 24];
    let mut crib_res = [0u8; 24];
    for c in 0..24 {
        let pi = data.crib_pos[c];
        let ci = perm_p[pi] as usize;
        crib_keys[c] = recover_key(data.crib_pt_idx[a][c], data.ct_idx[a][ci], mode);
        crib_res[c] = match order {
            OrderMode::PolyThenTrans => (pi % p) as u8,
            OrderMode::TransThenPoly => (ci % p) as u8,
            OrderMode::Sandwich => (perm_c1.unwrap()[pi] as usize % p) as u8,
        };
    }

    // Choose modal key per residue; if uncovered, pick key maximizing English monogram LL
    let mut key = vec![0u8; p];
    let mut exact_matches = 0u8;
    for r in 0..p {
        let mut counts = [0u8; 26];
        let mut max_c = 0u8;
        let mut best_k = 0u8;
        let mut any = false;
        for c in 0..24 {
            if crib_res[c] as usize == r {
                any = true;
                let k = crib_keys[c] as usize;
                counts[k] += 1;
                if counts[k] > max_c {
                    max_c = counts[k];
                    best_k = k as u8;
                }
            }
        }
        if any {
            key[r] = best_k;
            exact_matches += max_c;
        } else {
            let mut best_ll = f64::NEG_INFINITY;
            let mut best_k_ll = 0u8;
            for k in 0..26u8 {
                let mut ll = 0.0;
                for i in 0..N {
                    let ri = match order {
                        OrderMode::PolyThenTrans => i % p,
                        OrderMode::TransThenPoly => (perm_p[i] as usize) % p,
                        OrderMode::Sandwich => (perm_c1.unwrap()[i] as usize) % p,
                    };
                    if ri == r {
                        let c_idx = data.ct_idx[a][perm_p[i] as usize];
                        let p_idx = poly_dec(c_idx, k, mode);
                        let ch = data.alphas[a].idx_to_char[p_idx as usize] as usize;
                        ll += data.mono_ll[ch];
                    }
                }
                if ll > best_ll {
                    best_ll = ll;
                    best_k_ll = k;
                }
            }
            key[r] = best_k_ll;
        }
    }

    let mut pt_chars = [0u8; N];
    let mut pt_string = String::with_capacity(N);
    for i in 0..N {
        let ri = match order {
            OrderMode::PolyThenTrans => i % p,
            OrderMode::TransThenPoly => (perm_p[i] as usize) % p,
            OrderMode::Sandwich => (perm_c1.unwrap()[i] as usize) % p,
        };
        let c_idx = data.ct_idx[a][perm_p[i] as usize];
        let p_idx = poly_dec(c_idx, key[ri], mode);
        let ch = data.alphas[a].idx_to_char[p_idx as usize];
        pt_chars[i] = ch;
        pt_string.push((b'A' + ch) as char);
    }
    let ioc = compute_ioc(&pt_chars);
    (key, pt_string, ioc, exact_matches)
}

#[derive(Clone, Debug)]
struct Candidate {
    label: String,
    order: OrderMode,
    alpha: AlphaId,
    mode: PolyMode,
    period: usize,
    matches: u8,
    ioc: f64,
    key_str: String,
    plaintext: String,
}

#[derive(Clone, Debug)]
struct PartStats {
    name: &'static str,
    unique_perms: usize,
    tested: u64,
    exact_24_hits: u64,
    crib_best: u8,
    best_crib_cand: Option<Candidate>,
    best_ioc: f64,
    best_ioc_cand: Option<Candidate>,
    elapsed_sec: f64,
}

fn key_to_string(key: &[u8], alpha: &AlphaTable) -> String {
    key.iter()
        .map(|&k| (b'A' + alpha.idx_to_char[k as usize]) as char)
        .collect()
}

fn encrypt_synthetic(
    pt_str: &str,
    c1: &[u8; N],
    c2: &[u8; N],
    order: OrderMode,
    alpha_id: AlphaId,
    mode: PolyMode,
    key_str: &str,
) -> String {
    let alpha = match alpha_id {
        AlphaId::Std => AlphaTable::new(STD_ALPHA_STR),
        AlphaId::Kryptos => AlphaTable::new(KRYPTOS_ALPHA_STR),
    };
    let pt_bytes = pt_str.as_bytes();
    assert_eq!(pt_bytes.len(), N);
    let key: Vec<u8> = key_str
        .as_bytes()
        .iter()
        .map(|&b| alpha.char_to_idx[(b - b'A') as usize])
        .collect();
    let p = key.len();
    let perm_p = compose_perm(c1, c2);
    let mut ct_idx = [0u8; N];
    for i in 0..N {
        let p_idx = alpha.char_to_idx[(pt_bytes[i] - b'A') as usize];
        let dst = perm_p[i] as usize;
        let ri = match order {
            OrderMode::PolyThenTrans => i % p,
            OrderMode::TransThenPoly => dst % p,
            OrderMode::Sandwich => (c1[i] as usize) % p,
        };
        ct_idx[dst] = poly_enc(p_idx, key[ri], mode);
    }
    ct_idx
        .iter()
        .map(|&idx| (b'A' + alpha.idx_to_char[idx as usize]) as char)
        .collect()
}

fn run_synthetic_self_tests() {
    println!("=== Running Synthetic Self-Tests ===");
    // Build a 97-char synthetic plaintext with exact cribs at 21..34 and 63..74
    let synth_pt = "THEQUICKBROWNFOXJUMPSEASTNORTHEASTINTHECOLDWINTERNIGHTATLANGLEYBERLINCLOCKSTRIKESTWELVEONTHEWALLS";
    assert_eq!(synth_pt.len(), N);
    assert_eq!(&synth_pt[CRIB1_START..CRIB1_START + 13], CRIB1_STR);
    assert_eq!(&synth_pt[CRIB2_START..CRIB2_START + 11], CRIB2_STR);

    // Self-Test 1: C1 -> C2 -> Poly (w1=5, w2=6, p=7, KRYPTOS, Vig)
    {
        let c1 = columnar_perm(&[2, 0, 4, 1, 3]);
        let c2 = columnar_perm(&[3, 1, 5, 0, 4, 2]);
        let perm_p = compose_perm(&c1, &c2);
        let ct = encrypt_synthetic(
            synth_pt,
            &c1,
            &c2,
            OrderMode::TransThenPoly,
            AlphaId::Kryptos,
            PolyMode::Vig,
            "PALIMPS",
        );
        let data = ProblemData::new(&ct);
        let mut ct_res_all = [[0u8; 24]; 13];
        for p in 1..=10 {
            for c in 0..24 {
                ct_res_all[p][c] = (perm_p[data.crib_pos[c]] as usize % p) as u8;
            }
        }
        let mut keys = [0u8; 24];
        for c in 0..24 {
            let pi = data.crib_pos[c];
            let ci = perm_p[pi] as usize;
            keys[c] = recover_key(
                data.crib_pt_idx[AlphaId::Kryptos as usize][c],
                data.ct_idx[AlphaId::Kryptos as usize][ci],
                PolyMode::Vig,
            );
        }
        let m = eval_crib_matches(&keys, &ct_res_all[7], 7, 24);
        assert_eq!(m, 24, "Self-Test 1 failed to get 24/24");
        let (key, dec_pt, ioc, exact_m) = decrypt_and_score(
            &data,
            &perm_p,
            None,
            OrderMode::TransThenPoly,
            AlphaId::Kryptos,
            PolyMode::Vig,
            7,
        );
        assert_eq!(exact_m, 24);
        assert_eq!(dec_pt, synth_pt, "Self-Test 1 plaintext mismatch!");
        let k_str = key_to_string(&key, &data.alphas[AlphaId::Kryptos as usize]);
        println!(
            "  [PASS] Self-Test 1 (C1->C2->Poly, w1=5, w2=6, p=7, KRYPTOS/Vig): {}/24, key={}, IoC={:.4}",
            exact_m, k_str, ioc
        );
    }

    // Self-Test 2: SANDWICH C1 -> Poly -> C2 (KRYPTOS, p=7, BERLIN, KRYPTOS/Beau)
    {
        let c1 = columnar_perm(&keyword_to_col_order("KRYPTOS"));
        let c2 = columnar_perm(&keyword_to_col_order("BERLIN"));
        let perm_p = compose_perm(&c1, &c2);
        let ct = encrypt_synthetic(
            synth_pt,
            &c1,
            &c2,
            OrderMode::Sandwich,
            AlphaId::Kryptos,
            PolyMode::Beau,
            "ABSCISS",
        );
        let data = ProblemData::new(&ct);
        let mut mid_res = [0u8; 24];
        for c in 0..24 {
            mid_res[c] = (c1[data.crib_pos[c]] as usize % 7) as u8;
        }
        let mut keys = [0u8; 24];
        for c in 0..24 {
            let pi = data.crib_pos[c];
            let ci = perm_p[pi] as usize;
            keys[c] = recover_key(
                data.crib_pt_idx[AlphaId::Kryptos as usize][c],
                data.ct_idx[AlphaId::Kryptos as usize][ci],
                PolyMode::Beau,
            );
        }
        let m = eval_crib_matches(&keys, &mid_res, 7, 24);
        assert_eq!(m, 24, "Self-Test 2 failed to get 24/24");
        let (key, dec_pt, ioc, exact_m) = decrypt_and_score(
            &data,
            &perm_p,
            Some(&c1),
            OrderMode::Sandwich,
            AlphaId::Kryptos,
            PolyMode::Beau,
            7,
        );
        assert_eq!(exact_m, 24);
        assert_eq!(dec_pt, synth_pt, "Self-Test 2 plaintext mismatch!");
        let k_str = key_to_string(&key, &data.alphas[AlphaId::Kryptos as usize]);
        println!(
            "  [PASS] Self-Test 2 (SANDWICH C1->Poly->C2, KRYPTOS, p=7, BERLIN, KRYPTOS/Beau): {}/24, key={}, IoC={:.4}",
            exact_m, k_str, ioc
        );
    }
}

struct PermEntry {
    perm: [u8; N],
    label: String,
}

fn eval_two_order_batch(
    name: &'static str,
    data: Arc<ProblemData>,
    entries: Arc<Vec<PermEntry>>,
    max_p: usize,
    ioc_threshold: u8,
) -> PartStats {
    let t0 = Instant::now();
    let total_entries = entries.len();
    let chunk_size = (total_entries + NUM_THREADS - 1) / NUM_THREADS;

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start = tid * chunk_size;
        let end = (start + chunk_size).min(total_entries);
        if start >= end {
            continue;
        }
        let data_cl = Arc::clone(&data);
        let entries_cl = Arc::clone(&entries);
        handles.push(thread::spawn(move || {
            let mut local_tested = 0u64;
            let mut local_exact24 = 0u64;
            let mut local_crib_best = 0u8;
            let mut local_best_crib_cand: Option<Candidate> = None;
            let mut local_best_ioc = 0.0f64;
            let mut local_best_ioc_cand: Option<Candidate> = None;

            let alphas = [AlphaId::Std, AlphaId::Kryptos];
            let modes = [PolyMode::Vig, PolyMode::Beau, PolyMode::Var];

            for idx in start..end {
                let entry = &entries_cl[idx];
                let perm = &entry.perm;

                // Precompute ct_pos for the 24 cribs and their residues for TransThenPoly
                let mut ct_pos = [0usize; 24];
                for c in 0..24 {
                    ct_pos[c] = perm[data_cl.crib_pos[c]] as usize;
                }
                let mut ct_res = [[0u8; 24]; 13];
                for p in 1..=max_p {
                    for c in 0..24 {
                        ct_res[p][c] = (ct_pos[c] % p) as u8;
                    }
                }

                for &alpha in &alphas {
                    let a = alpha as usize;
                    for &mode in &modes {
                        let mut keys = [0u8; 24];
                        for c in 0..24 {
                            keys[c] = recover_key(
                                data_cl.crib_pt_idx[a][c],
                                data_cl.ct_idx[a][ct_pos[c]],
                                mode,
                            );
                        }

                        for p in 1..=max_p {
                            local_tested += 2; // PolyThenTrans + TransThenPoly

                            let min_int = local_crib_best.min(ioc_threshold);

                            // Order 0: Poly -> DoubleCol
                            let m0 = eval_crib_matches(&keys, &data_cl.plain_res[p], p, min_int);
                            if m0 == 24 {
                                local_exact24 += 1;
                            }
                            if m0 >= ioc_threshold || m0 > local_crib_best {
                                let (k_vec, pt, ioc, exact_m) = decrypt_and_score(
                                    &data_cl,
                                    perm,
                                    None,
                                    OrderMode::PolyThenTrans,
                                    alpha,
                                    mode,
                                    p,
                                );
                                let cand = Candidate {
                                    label: entry.label.clone(),
                                    order: OrderMode::PolyThenTrans,
                                    alpha,
                                    mode,
                                    period: p,
                                    matches: exact_m,
                                    ioc,
                                    key_str: key_to_string(&k_vec, &data_cl.alphas[a]),
                                    plaintext: pt,
                                };
                                if exact_m > local_crib_best
                                    || (exact_m == local_crib_best
                                        && local_best_crib_cand
                                            .as_ref()
                                            .map_or(true, |b| ioc > b.ioc))
                                {
                                    local_crib_best = exact_m;
                                    local_best_crib_cand = Some(cand.clone());
                                }
                                if ioc > local_best_ioc {
                                    local_best_ioc = ioc;
                                    local_best_ioc_cand = Some(cand);
                                }
                            }

                            // Order 1: DoubleCol -> Poly
                            let min_int1 = local_crib_best.min(ioc_threshold);
                            let m1 = eval_crib_matches(&keys, &ct_res[p], p, min_int1);
                            if m1 == 24 {
                                local_exact24 += 1;
                            }
                            if m1 >= ioc_threshold || m1 > local_crib_best {
                                let (k_vec, pt, ioc, exact_m) = decrypt_and_score(
                                    &data_cl,
                                    perm,
                                    None,
                                    OrderMode::TransThenPoly,
                                    alpha,
                                    mode,
                                    p,
                                );
                                let cand = Candidate {
                                    label: entry.label.clone(),
                                    order: OrderMode::TransThenPoly,
                                    alpha,
                                    mode,
                                    period: p,
                                    matches: exact_m,
                                    ioc,
                                    key_str: key_to_string(&k_vec, &data_cl.alphas[a]),
                                    plaintext: pt,
                                };
                                if exact_m > local_crib_best
                                    || (exact_m == local_crib_best
                                        && local_best_crib_cand
                                            .as_ref()
                                            .map_or(true, |b| ioc > b.ioc))
                                {
                                    local_crib_best = exact_m;
                                    local_best_crib_cand = Some(cand.clone());
                                }
                                if ioc > local_best_ioc {
                                    local_best_ioc = ioc;
                                    local_best_ioc_cand = Some(cand);
                                }
                            }
                        }
                    }
                }
            }

            (
                local_tested,
                local_exact24,
                local_crib_best,
                local_best_crib_cand,
                local_best_ioc,
                local_best_ioc_cand,
            )
        }));
    }

    let mut tested = 0u64;
    let mut exact_24_hits = 0u64;
    let mut crib_best = 0u8;
    let mut best_crib_cand: Option<Candidate> = None;
    let mut best_ioc = 0.0f64;
    let mut best_ioc_cand: Option<Candidate> = None;

    for h in handles {
        let (lt, le, lcb, lcbc, lbi, lbic) = h.join().unwrap();
        tested += lt;
        exact_24_hits += le;
        if lcb > crib_best
            || (lcb == crib_best
                && lcbc.as_ref().map_or(false, |c| {
                    best_crib_cand.as_ref().map_or(true, |b| c.ioc > b.ioc)
                }))
        {
            crib_best = lcb;
            best_crib_cand = lcbc;
        }
        if lbi > best_ioc {
            best_ioc = lbi;
            best_ioc_cand = lbic;
        }
    }

    PartStats {
        name,
        unique_perms: total_entries,
        tested,
        exact_24_hits,
        crib_best,
        best_crib_cand,
        best_ioc,
        best_ioc_cand,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn run_part_a(data: Arc<ProblemData>) -> PartStats {
    let t0 = Instant::now();
    // Generate columnar perms for w=2..5 (152 perms), w=2..4 (32 perms), w=6 (720 perms)
    let mut perms_2_5: Vec<([u8; N], String)> = Vec::new();
    let mut perms_2_4: Vec<([u8; N], String)> = Vec::new();
    let mut perms_6: Vec<([u8; N], String)> = Vec::new();

    for w in 2..=6 {
        let all_orders = generate_all_perms(w);
        for ord in all_orders {
            let p = columnar_perm(&ord);
            let lbl = format!("w{}:{:?}", w, ord);
            if w <= 4 {
                perms_2_4.push((p, lbl.clone()));
            }
            if w <= 5 {
                perms_2_5.push((p, lbl));
            } else {
                perms_6.push((p, lbl));
            }
        }
    }
    println!(
        "\n[Part A] Base perms: w2..5={}, w2..4={}, w6={}",
        perms_2_5.len(),
        perms_2_4.len(),
        perms_6.len()
    );

    let mut seen: HashSet<[u8; N]> = HashSet::with_capacity(70_000);
    let mut unique_entries: Vec<PermEntry> = Vec::with_capacity(70_000);
    let mut raw_pairs = 0usize;

    // 1. w1, w2 in 2..=5 (152 x 152 = 23,104)
    for (p1, l1) in &perms_2_5 {
        for (p2, l2) in &perms_2_5 {
            raw_pairs += 1;
            let comp = compose_perm(p1, p2);
            if seen.insert(comp) {
                unique_entries.push(PermEntry {
                    perm: comp,
                    label: format!("{} -> {}", l1, l2),
                });
            }
        }
    }
    // 2. w1=6, w2 in 2..=4 (720 x 32 = 23,040)
    for (p1, l1) in &perms_6 {
        for (p2, l2) in &perms_2_4 {
            raw_pairs += 1;
            let comp = compose_perm(p1, p2);
            if seen.insert(comp) {
                unique_entries.push(PermEntry {
                    perm: comp,
                    label: format!("{} -> {}", l1, l2),
                });
            }
        }
    }
    // 3. w1 in 2..=4, w2=6 (32 x 720 = 23,040)
    for (p1, l1) in &perms_2_4 {
        for (p2, l2) in &perms_6 {
            raw_pairs += 1;
            let comp = compose_perm(p1, p2);
            if seen.insert(comp) {
                unique_entries.push(PermEntry {
                    perm: comp,
                    label: format!("{} -> {}", l1, l2),
                });
            }
        }
    }

    println!(
        "[Part A] Raw pairs: {}, Unique composed perms: {} (built in {:.2}s)",
        raw_pairs,
        unique_entries.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut stats = eval_two_order_batch(
        "Part A (Small Double Columnar w1 x w2, p=1..10)",
        data,
        Arc::new(unique_entries),
        10,
        15,
    );
    stats.elapsed_sec = t0.elapsed().as_secs_f64();
    stats
}

fn run_part_b(data: Arc<ProblemData>) -> PartStats {
    let t0 = Instant::now();
    let dict_path = "data/enable1_4_16.txt";
    let content = fs::read_to_string(dict_path).expect("Failed to read enable1_4_16.txt");
    let words: Vec<&str> = content
        .lines()
        .map(|s| s.trim())
        .filter(|s| s.len() >= 4 && s.len() <= 16)
        .collect();
    println!("\n[Part B] Loaded {} dictionary words (len 4..16)", words.len());

    let mut seen: HashSet<[u8; N]> = HashSet::with_capacity(words.len() * 2);
    let mut unique_entries: Vec<PermEntry> = Vec::with_capacity(words.len() * 2);
    let mut rev_buf = String::with_capacity(16);

    for &w in &words {
        let ord_fwd = keyword_to_col_order(w);
        let c_fwd = columnar_perm(&ord_fwd);

        // C(k) o C(k)
        let p_same = compose_perm(&c_fwd, &c_fwd);
        if seen.insert(p_same) {
            unique_entries.push(PermEntry {
                perm: p_same,
                label: format!("C({}) o C({})", w, w),
            });
        }

        // C(k) o C(rev(k))
        rev_buf.clear();
        for ch in w.chars().rev() {
            rev_buf.push(ch);
        }
        let ord_rev = keyword_to_col_order(&rev_buf);
        let c_rev = columnar_perm(&ord_rev);
        let p_rev = compose_perm(&c_fwd, &c_rev);
        if seen.insert(p_rev) {
            unique_entries.push(PermEntry {
                perm: p_rev,
                label: format!("C({}) o C(rev={})", w, rev_buf),
            });
        }
    }

    println!(
        "[Part B] Unique C(k)oC(k) & C(k)oC(rev(k)) perms: {} (built in {:.2}s)",
        unique_entries.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut stats = eval_two_order_batch(
        "Part B (169k Dict C(k)oC(k) & C(k)oC(rev(k)), p=1..12)",
        data,
        Arc::new(unique_entries),
        12,
        17,
    );
    stats.elapsed_sec = t0.elapsed().as_secs_f64();
    stats
}

const KRYPTOS_KEYWORDS: &[&str] = &[
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "LUCID", "MEMORY", "TISSUE",
    "ILLUSION", "IQLUSION", "UNDERGRUUND", "UNDERGROUND", "DESPARATLY", "DESPERATELY", "SLOWLY",
    "REMAINS", "PASSAGE", "DEBRIS", "DOORWAY", "TREMBLING", "BREACH", "CANDLE", "FLAME",
    "CHAMBER", "MIST", "WONDERFUL", "THINGS", "INVISIBLE", "TOTALLY", "BURIED", "MAGNETIC",
    "FIELD", "INFORMATION", "GATHERED", "TRANSMITTED", "UNKNOWN", "LOCATION", "LANGLEY",
    "VIRGINIA", "SANBORN", "SCHEIDT", "WEBSTER", "CARTER", "HOWARD", "TUTANKHAMUN", "PHARAOH",
    "EGYPT", "CAIRO", "LUXOR", "VALLEY", "KINGS", "ANTIPODES", "HIRSHHORN", "COPPER", "GRANITE",
    "LODESTONE", "COMPASS", "MORSE", "CODE", "CIPHER", "SECRET", "MYSTERY", "ENIGMA", "TABLEAU",
    "VIGENERE", "MATRIX", "QUAGMIRE", "COLUMNAR", "TRANSPOSITION", "DOUBLE", "BERLIN", "CLOCK",
    "BERLINCLOCK", "WELTZEITUHR", "ALEXANDERPLATZ", "MENGENLEHREUHR", "EASTNORTHEAST",
    "NORTHEAST", "EAST", "NORTH", "WEST", "SOUTH", "CHECKPOINT", "CHARLIE", "WALL", "FALL",
    "NOVEMBER", "NINETEEN", "EIGHTYNINE", "NINETY", "COLDWAR", "SOVIET", "MOSCOW", "KREMLIN",
    "STASI", "AGENCY", "CENTRAL", "INTELLIGENCE", "DIRECTOR", "ESPIONAGE", "COVERT", "AGENT",
    "DOUBLEAGENT", "CIPHERTEXT", "PLAINTEXT", "KEYSTONE", "COORDINATES", "DEGREES", "MINUTES",
    "SECONDS", "LATITUDE", "LONGITUDE", "MERIDIAN", "AZIMUTH", "BEARING", "VECTOR", "ANGLE",
    "SHADOWS", "LIGHT", "DARKNESS", "TWILIGHT", "MIDNIGHT", "EQUINOX", "SOLSTICE", "OBELISK",
    "PYRAMID", "SPHINX", "ORACLE", "VERITAS", "SILENCE", "WHISPER", "SIGNAL", "STATION",
    "NUMBERS", "ONETIME", "PADLOCK", "VAULT", "ARCHIVE", "DOSSIER", "PROTOCOL", "OPERATION",
    "PROJECT", "KRYPTOSFOUR",
];

fn run_part_c(data: Arc<ProblemData>) -> (PartStats, u8, f64, Option<Candidate>) {
    let t0 = Instant::now();
    let mut seen_single: HashSet<[u8; N]> = HashSet::new();
    let mut bank: Vec<([u8; N], String)> = Vec::new();

    for &kw in KRYPTOS_KEYWORDS {
        if kw.len() >= 4 && kw.len() <= 16 {
            let p = columnar_perm(&keyword_to_col_order(kw));
            if seen_single.insert(p) {
                bank.push((p, kw.to_string()));
            }
        }
    }

    let k = bank.len();
    let total_pairs = k * k;
    println!(
        "\n[Part C] Keyword bank: {} unique columnar perms -> {} ordered pairs (C1, C2) x 3 orders (incl. SANDWICH)",
        k, total_pairs
    );

    let bank_arc = Arc::new(bank);
    let max_p = 12usize;
    let ioc_threshold = 16u8;
    let chunk_size = (k + NUM_THREADS - 1) / NUM_THREADS;

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for tid in 0..NUM_THREADS {
        let start_i = tid * chunk_size;
        let end_i = (start_i + chunk_size).min(k);
        if start_i >= end_i {
            continue;
        }
        let data_cl = Arc::clone(&data);
        let bank_cl = Arc::clone(&bank_arc);

        handles.push(thread::spawn(move || {
            let mut local_tested = 0u64;
            let mut local_exact24 = 0u64;
            let mut local_crib_best = 0u8;
            let mut local_best_crib_cand: Option<Candidate> = None;
            let mut local_best_ioc = 0.0f64;
            let mut local_best_ioc_cand: Option<Candidate> = None;

            let mut local_sand_best = 0u8;
            let mut local_sand_ioc = 0.0f64;
            let mut local_sand_cand: Option<Candidate> = None;

            let alphas = [AlphaId::Std, AlphaId::Kryptos];
            let modes = [PolyMode::Vig, PolyMode::Beau, PolyMode::Var];

            for i in start_i..end_i {
                let (c1, name1) = &bank_cl[i];
                // Precompute C1(crib_pos) % p for Sandwich order!
                let mut mid_res = [[0u8; 24]; 13];
                for p in 1..=max_p {
                    for c in 0..24 {
                        mid_res[p][c] = (c1[data_cl.crib_pos[c]] as usize % p) as u8;
                    }
                }

                for j in 0..bank_cl.len() {
                    let (c2, name2) = &bank_cl[j];
                    let perm_p = compose_perm(c1, c2);

                    let mut ct_pos = [0usize; 24];
                    for c in 0..24 {
                        ct_pos[c] = perm_p[data_cl.crib_pos[c]] as usize;
                    }
                    let mut ct_res = [[0u8; 24]; 13];
                    for p in 1..=max_p {
                        for c in 0..24 {
                            ct_res[p][c] = (ct_pos[c] % p) as u8;
                        }
                    }

                    for &alpha in &alphas {
                        let a = alpha as usize;
                        for &mode in &modes {
                            let mut keys = [0u8; 24];
                            for c in 0..24 {
                                keys[c] = recover_key(
                                    data_cl.crib_pt_idx[a][c],
                                    data_cl.ct_idx[a][ct_pos[c]],
                                    mode,
                                );
                            }

                            for p in 1..=max_p {
                                local_tested += 3; // Poly->C1->C2, C1->C2->Poly, C1->Poly->C2

                                let orders: [(OrderMode, &[u8; 24]); 3] = [
                                    (OrderMode::PolyThenTrans, &data_cl.plain_res[p]),
                                    (OrderMode::TransThenPoly, &ct_res[p]),
                                    (OrderMode::Sandwich, &mid_res[p]),
                                ];

                                for &(ord, res_arr) in &orders {
                                    let min_int = local_crib_best
                                        .min(ioc_threshold)
                                        .min(if ord == OrderMode::Sandwich {
                                            local_sand_best
                                        } else {
                                            24
                                        });
                                    let m = eval_crib_matches(&keys, res_arr, p, min_int);
                                    if m == 24 {
                                        local_exact24 += 1;
                                    }
                                    let need_eval = m >= ioc_threshold
                                        || m > local_crib_best
                                        || (ord == OrderMode::Sandwich && m > local_sand_best);
                                    if need_eval {
                                        let (k_vec, pt, ioc, exact_m) = decrypt_and_score(
                                            &data_cl,
                                            &perm_p,
                                            if ord == OrderMode::Sandwich {
                                                Some(c1)
                                            } else {
                                                None
                                            },
                                            ord,
                                            alpha,
                                            mode,
                                            p,
                                        );
                                        let cand = Candidate {
                                            label: format!("({}, {})", name1, name2),
                                            order: ord,
                                            alpha,
                                            mode,
                                            period: p,
                                            matches: exact_m,
                                            ioc,
                                            key_str: key_to_string(&k_vec, &data_cl.alphas[a]),
                                            plaintext: pt,
                                        };
                                        if exact_m > local_crib_best
                                            || (exact_m == local_crib_best
                                                && local_best_crib_cand
                                                    .as_ref()
                                                    .map_or(true, |b| ioc > b.ioc))
                                        {
                                            local_crib_best = exact_m;
                                            local_best_crib_cand = Some(cand.clone());
                                        }
                                        if ioc > local_best_ioc {
                                            local_best_ioc = ioc;
                                            local_best_ioc_cand = Some(cand.clone());
                                        }
                                        if ord == OrderMode::Sandwich {
                                            if exact_m > local_sand_best
                                                || (exact_m == local_sand_best
                                                    && local_sand_cand
                                                        .as_ref()
                                                        .map_or(true, |b| ioc > b.ioc))
                                            {
                                                local_sand_best = exact_m;
                                                local_sand_cand = Some(cand);
                                            }
                                            if ioc > local_sand_ioc {
                                                local_sand_ioc = ioc;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            (
                local_tested,
                local_exact24,
                local_crib_best,
                local_best_crib_cand,
                local_best_ioc,
                local_best_ioc_cand,
                local_sand_best,
                local_sand_ioc,
                local_sand_cand,
            )
        }));
    }

    let mut tested = 0u64;
    let mut exact_24_hits = 0u64;
    let mut crib_best = 0u8;
    let mut best_crib_cand: Option<Candidate> = None;
    let mut best_ioc = 0.0f64;
    let mut best_ioc_cand: Option<Candidate> = None;

    let mut sand_best = 0u8;
    let mut sand_ioc = 0.0f64;
    let mut sand_cand: Option<Candidate> = None;

    for h in handles {
        let (lt, le, lcb, lcbc, lbi, lbic, lsb, lsi, lsc) = h.join().unwrap();
        tested += lt;
        exact_24_hits += le;
        if lcb > crib_best
            || (lcb == crib_best
                && lcbc.as_ref().map_or(false, |c| {
                    best_crib_cand.as_ref().map_or(true, |b| c.ioc > b.ioc)
                }))
        {
            crib_best = lcb;
            best_crib_cand = lcbc;
        }
        if lbi > best_ioc {
            best_ioc = lbi;
            best_ioc_cand = lbic;
        }
        if lsb > sand_best
            || (lsb == sand_best
                && lsc
                    .as_ref()
                    .map_or(false, |c| sand_cand.as_ref().map_or(true, |b| c.ioc > b.ioc)))
        {
            sand_best = lsb;
            sand_cand = lsc;
        }
        if lsi > sand_ioc {
            sand_ioc = lsi;
        }
    }

    let stats = PartStats {
        name: "Part C (Kryptos/CIA/Berlin Pairs + SANDWICH, p=1..12)",
        unique_perms: total_pairs,
        tested,
        exact_24_hits,
        crib_best,
        best_crib_cand,
        best_ioc,
        best_ioc_cand,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    };
    (stats, sand_best, sand_ioc, sand_cand)
}

fn print_stats(s: &PartStats) {
    println!("------------------------------------------------------------");
    println!("{} | elapsed: {:.2}s", s.name, s.elapsed_sec);
    println!(
        "  unique_perms/pairs: {} | tested: {} | exact_24_hits: {}",
        s.unique_perms, s.tested, s.exact_24_hits
    );
    println!(
        "  crib_best: {}/24 | best_ioc (among high-crib): {:.5}",
        s.crib_best, s.best_ioc
    );
    if let Some(c) = &s.best_crib_cand {
        println!(
            "  Best Crib Cand: {} | {} | {}/{} p={} | {}/24 IoC={:.5} key={}",
            c.label,
            c.order.name(),
            c.alpha.name(),
            c.mode.name(),
            c.period,
            c.matches,
            c.ioc,
            c.key_str
        );
        println!("    PT: {}", c.plaintext);
    }
    if let Some(c) = &s.best_ioc_cand {
        println!(
            "  Best IoC  Cand: {} | {} | {}/{} p={} | {}/24 IoC={:.5} key={}",
            c.label,
            c.order.name(),
            c.alpha.name(),
            c.mode.name(),
            c.period,
            c.matches,
            c.ioc,
            c.key_str
        );
        println!("    PT: {}", c.plaintext);
    }
}

fn main() {
    let t_total = Instant::now();
    println!("=== Experiment H92: Double Columnar Transposition & Sandwich (16-Thread Rust) ===");

    run_synthetic_self_tests();

    let data = Arc::new(ProblemData::new(K4_CT_STR));

    let stats_a = run_part_a(Arc::clone(&data));
    print_stats(&stats_a);

    let stats_b = run_part_b(Arc::clone(&data));
    print_stats(&stats_b);

    let (stats_c, sand_best, sand_ioc, sand_cand) = run_part_c(Arc::clone(&data));
    print_stats(&stats_c);
    println!(
        "  [Part C SANDWICH-only] crib_best={}/24 | best_ioc={:.5}",
        sand_best, sand_ioc
    );
    if let Some(c) = &sand_cand {
        println!(
            "    Best Sandwich: {} | {}/{} p={} | {}/24 IoC={:.5} key={}",
            c.label,
            c.alpha.name(),
            c.mode.name(),
            c.period,
            c.matches,
            c.ioc,
            c.key_str
        );
        println!("    PT: {}", c.plaintext);
    }

    let total_tested = stats_a.tested + stats_b.tested + stats_c.tested;
    let total_exact24 = stats_a.exact_24_hits + stats_b.exact_24_hits + stats_c.exact_24_hits;
    let overall_crib_best = stats_a
        .crib_best
        .max(stats_b.crib_best)
        .max(stats_c.crib_best);
    let overall_best_ioc = stats_a
        .best_ioc
        .max(stats_b.best_ioc)
        .max(stats_c.best_ioc);
    let total_sec = t_total.elapsed().as_secs_f64();

    println!("\n==================== H92 OVERALL SUMMARY ====================");
    println!("Total elapsed : {:.2}s", total_sec);
    println!("Total tested  : {}", total_tested);
    println!("Exact 24/24   : {}", total_exact24);
    println!("Overall crib_best: {}/24", overall_crib_best);
    println!("Overall best_ioc : {:.5}", overall_best_ioc);
    let status = if total_exact24 > 0 || overall_crib_best >= 22 {
        "promising"
    } else {
        "ruled_out"
    };
    println!("Recommended status: {}", status);

    let json = format!(
        r#"{{
  "experiment": "H92",
  "total_elapsed_sec": {:.3},
  "total_tested": {},
  "exact_24_hits": {},
  "crib_best": {},
  "best_ioc": {:.6},
  "status": "{}",
  "part_a": {{
    "unique_perms": {},
    "tested": {},
    "exact_24_hits": {},
    "crib_best": {},
    "best_ioc": {:.6},
    "elapsed_sec": {:.3}
  }},
  "part_b": {{
    "unique_perms": {},
    "tested": {},
    "exact_24_hits": {},
    "crib_best": {},
    "best_ioc": {:.6},
    "elapsed_sec": {:.3}
  }},
  "part_c": {{
    "ordered_pairs": {},
    "tested": {},
    "exact_24_hits": {},
    "crib_best": {},
    "best_ioc": {:.6},
    "sandwich_crib_best": {},
    "sandwich_best_ioc": {:.6},
    "elapsed_sec": {:.3}
  }}
}}
"#,
        total_sec,
        total_tested,
        total_exact24,
        overall_crib_best,
        overall_best_ioc,
        status,
        stats_a.unique_perms,
        stats_a.tested,
        stats_a.exact_24_hits,
        stats_a.crib_best,
        stats_a.best_ioc,
        stats_a.elapsed_sec,
        stats_b.unique_perms,
        stats_b.tested,
        stats_b.exact_24_hits,
        stats_b.crib_best,
        stats_b.best_ioc,
        stats_b.elapsed_sec,
        stats_c.unique_perms,
        stats_c.tested,
        stats_c.exact_24_hits,
        stats_c.crib_best,
        stats_c.best_ioc,
        sand_best,
        sand_ioc,
        stats_c.elapsed_sec
    );
    let _ = fs::write(
        "experiments/h92_rust_double_columnar_poly/results.json",
        json,
    );
}
