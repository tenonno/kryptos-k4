//! Fast whole-volume running-key scanner & shuffle calibrator for Kryptos K4.
//!
//! Uses only the Rust standard library and at most 2 worker threads.
//! Implements fixed 97-character forward and reversed contiguous running keys
//! across STD and KRYPTOS alphabets and Vigenere / Beaufort / Variant Beaufort,
//! ranking strictly by BERLINCLOCK (0-based 63..73) and reporting all top ties'
//! EASTNORTHEAST (0-based 21..33) scores, plus full-optimization negative-control
//! calibration via ciphertext-multiplicity-preserving shuffles.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::thread;
use std::time::Instant;

const K4_CT: &[u8] =
    b"OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const ENE_START: usize = 21;
const ENE_PT: &[u8] = b"EASTNORTHEAST"; // len 13 (21..34)
const BC_START: usize = 63;
const BC_PT: &[u8] = b"BERLINCLOCK"; // len 11 (63..74)
const WIN_LEN: usize = 97;

const STD_ALPHA: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

#[derive(Clone, Copy)]
enum Mode {
    Vigenere,
    Beaufort,
    Variant,
}

#[derive(Clone, Copy)]
struct VariantSpec {
    name: &'static str,
    alpha: &'static [u8; 26],
    mode: Mode,
}

const VARIANTS: [VariantSpec; 6] = [
    VariantSpec { name: "STD/vigenere", alpha: STD_ALPHA, mode: Mode::Vigenere },
    VariantSpec { name: "STD/beaufort", alpha: STD_ALPHA, mode: Mode::Beaufort },
    VariantSpec { name: "STD/variant", alpha: STD_ALPHA, mode: Mode::Variant },
    VariantSpec { name: "KRYPTOS/vigenere", alpha: KRYPTOS_ALPHA, mode: Mode::Vigenere },
    VariantSpec { name: "KRYPTOS/beaufort", alpha: KRYPTOS_ALPHA, mode: Mode::Beaufort },
    VariantSpec { name: "KRYPTOS/variant", alpha: KRYPTOS_ALPHA, mode: Mode::Variant },
];

fn make_inv(alpha: &[u8; 26]) -> [u8; 26] {
    let mut inv = [0u8; 26];
    for (i, &ch) in alpha.iter().enumerate() {
        inv[(ch - b'A') as usize] = i as u8;
    }
    inv
}

fn required_key_byte(c: u8, p: u8, alpha: &[u8; 26], inv: &[u8; 26], mode: Mode) -> u8 {
    let ci = inv[(c - b'A') as usize] as i32;
    let pi = inv[(p - b'A') as usize] as i32;
    let ki = match mode {
        Mode::Vigenere => (ci - pi).rem_euclid(26),
        Mode::Beaufort => (ci + pi).rem_euclid(26),
        Mode::Variant => (pi - ci).rem_euclid(26),
    };
    alpha[ki as usize]
}

fn decrypt_window(ct: &[u8], key: &[u8], alpha: &[u8; 26], inv: &[u8; 26], mode: Mode) -> String {
    let mut out = Vec::with_capacity(ct.len());
    for i in 0..ct.len() {
        let ci = inv[(ct[i] - b'A') as usize] as i32;
        let ki = inv[(key[i] - b'A') as usize] as i32;
        let pi = match mode {
            Mode::Vigenere => (ci - ki).rem_euclid(26),
            Mode::Beaufort => (ki - ci).rem_euclid(26),
            Mode::Variant => (ci + ki).rem_euclid(26),
        };
        out.push(alpha[pi as usize]);
    }
    String::from_utf8(out).unwrap()
}

fn encrypt_window(pt: &[u8], key: &[u8], alpha: &[u8; 26], inv: &[u8; 26], mode: Mode) -> Vec<u8> {
    let mut out = Vec::with_capacity(pt.len());
    for i in 0..pt.len() {
        let pi = inv[(pt[i] - b'A') as usize] as i32;
        let ki = inv[(key[i] - b'A') as usize] as i32;
        let ci = match mode {
            Mode::Vigenere => (pi + ki).rem_euclid(26),
            Mode::Beaufort => (ki - pi).rem_euclid(26),
            Mode::Variant => (pi - ki).rem_euclid(26),
        };
        out.push(alpha[ci as usize]);
    }
    out
}

#[derive(Clone)]
struct Hit {
    start: usize,
    rev: bool,
    variant_idx: usize,
    bc_score: u8,
    ene_score: u8,
    key_97: String,
    pt_97: String,
}

struct SeriesStats {
    variant_idx: usize,
    rev: bool,
    max_bc: u8,
    bc_hist: [u64; 12],
    max_total_24: u8,
}

struct FullScanResult {
    text_len: usize,
    num_windows: usize,
    max_bc: u8,
    top_hits: Vec<Hit>,
    runner_up_hits: Vec<Hit>, // bc_score == max_bc - 1 (capped at 50 for compactness)
    series: Vec<SeriesStats>,
    unique_windows_at_bc: [u64; 12],
    max_total_24: u8,
    best_total_24_hits: Vec<Hit>,
}

fn precompute_reqs(ct: &[u8]) -> ([[u8; 11]; 6], [[u8; 13]; 6], [[u8; 11]; 6], [[u8; 13]; 6]) {
    let mut bc_fwd = [[0u8; 11]; 6];
    let mut ene_fwd = [[0u8; 13]; 6];
    let mut bc_rev = [[0u8; 11]; 6];
    let mut ene_rev = [[0u8; 13]; 6];
    for (v, spec) in VARIANTS.iter().enumerate() {
        let inv = make_inv(spec.alpha);
        for j in 0..11 {
            let k = required_key_byte(ct[BC_START + j], BC_PT[j], spec.alpha, &inv, spec.mode);
            bc_fwd[v][j] = k;
            // For reversed window K[i] = T[s + 96 - i], i = 63..73 => s + 33 down to s + 23.
            // So T[s + 23 + m] corresponds to i = 73 - m (j = 10 - m).
            bc_rev[v][10 - j] = k;
        }
        for j in 0..13 {
            let k = required_key_byte(ct[ENE_START + j], ENE_PT[j], spec.alpha, &inv, spec.mode);
            ene_fwd[v][j] = k;
            // For reversed window, i = 21..33 => s + 75 down to s + 63.
            // So T[s + 63 + m] corresponds to i = 33 - m (j = 12 - m).
            ene_rev[v][12 - j] = k;
        }
    }
    (bc_fwd, ene_fwd, bc_rev, ene_rev)
}

#[inline(always)]
fn score_11(slice: &[u8], req: &[u8; 11]) -> u8 {
    let mut s = 0u8;
    for j in 0..11 {
        s += (slice[j] == req[j]) as u8;
    }
    s
}

#[inline(always)]
fn score_13(slice: &[u8], req: &[u8; 13]) -> u8 {
    let mut s = 0u8;
    for j in 0..13 {
        s += (slice[j] == req[j]) as u8;
    }
    s
}

fn run_full_scan(text: &[u8], ct: &[u8]) -> FullScanResult {
    let n = text.len();
    assert!(n >= WIN_LEN);
    let num_windows = n - WIN_LEN + 1;
    let (bc_fwd, ene_fwd, bc_rev, ene_rev) = precompute_reqs(ct);

    let mut series = Vec::with_capacity(12);
    let mut global_max_bc = 0u8;
    let mut global_max_total = 0u8;
    let mut best_bc_per_window = vec![0u8; num_windows];

    // Pass 1: compute histograms, per-series maxes, and global max_bc / max_total_24
    for v in 0..6 {
        for &rev in &[false, true] {
            let req_bc = if rev { &bc_rev[v] } else { &bc_fwd[v] };
            let req_ene = if rev { &ene_rev[v] } else { &ene_fwd[v] };
            let bc_off = if rev { 23 } else { 63 };
            let ene_off = if rev { 63 } else { 21 };

            let mut hist = [0u64; 12];
            let mut smax_bc = 0u8;
            let mut smax_tot = 0u8;

            for s in 0..num_windows {
                let bc = score_11(&text[s + bc_off..s + bc_off + 11], req_bc);
                hist[bc as usize] += 1;
                if bc > smax_bc {
                    smax_bc = bc;
                }
                if bc > best_bc_per_window[s] {
                    best_bc_per_window[s] = bc;
                }
                let ene = score_13(&text[s + ene_off..s + ene_off + 13], req_ene);
                let tot = bc + ene;
                if tot > smax_tot {
                    smax_tot = tot;
                }
            }
            if smax_bc > global_max_bc {
                global_max_bc = smax_bc;
            }
            if smax_tot > global_max_total {
                global_max_total = smax_tot;
            }
            series.push(SeriesStats {
                variant_idx: v,
                rev,
                max_bc: smax_bc,
                bc_hist: hist,
                max_total_24: smax_tot,
            });
        }
    }

    let mut unique_windows_at_bc = [0u64; 12];
    for &b in &best_bc_per_window {
        unique_windows_at_bc[b as usize] += 1;
    }

    // Pass 2: collect all top ties (bc == global_max_bc), runner-up sample, and global max_total_24 hits
    let mut top_hits = Vec::new();
    let mut runner_up_hits = Vec::new();
    let mut best_total_24_hits = Vec::new();

    for v in 0..6 {
        let spec = VARIANTS[v];
        let inv = make_inv(spec.alpha);
        for &rev in &[false, true] {
            let req_bc = if rev { &bc_rev[v] } else { &bc_fwd[v] };
            let req_ene = if rev { &ene_rev[v] } else { &ene_fwd[v] };
            let bc_off = if rev { 23 } else { 63 };
            let ene_off = if rev { 63 } else { 21 };

            for s in 0..num_windows {
                let bc = score_11(&text[s + bc_off..s + bc_off + 11], req_bc);
                let ene = score_13(&text[s + ene_off..s + ene_off + 13], req_ene);
                let tot = bc + ene;

                let is_top = bc == global_max_bc;
                let is_runner = global_max_bc > 0 && bc == global_max_bc - 1 && runner_up_hits.len() < 50;
                let is_best_tot = tot == global_max_total;

                if is_top || is_runner || is_best_tot {
                    let mut key_bytes = Vec::with_capacity(WIN_LEN);
                    if rev {
                        for i in 0..WIN_LEN {
                            key_bytes.push(text[s + WIN_LEN - 1 - i]);
                        }
                    } else {
                        key_bytes.extend_from_slice(&text[s..s + WIN_LEN]);
                    }
                    let pt = decrypt_window(ct, &key_bytes, spec.alpha, &inv, spec.mode);
                    let hit = Hit {
                        start: s,
                        rev,
                        variant_idx: v,
                        bc_score: bc,
                        ene_score: ene,
                        key_97: String::from_utf8(key_bytes).unwrap(),
                        pt_97: pt,
                    };
                    if is_top {
                        top_hits.push(hit.clone());
                    } else if is_runner {
                        runner_up_hits.push(hit.clone());
                    }
                    if is_best_tot {
                        best_total_24_hits.push(hit);
                    }
                }
            }
        }
    }

    // Sort top_hits deterministically by (ene_score desc, start asc, rev asc, variant_idx asc)
    top_hits.sort_by(|a, b| {
        b.ene_score
            .cmp(&a.ene_score)
            .then(a.start.cmp(&b.start))
            .then(a.rev.cmp(&b.rev))
            .then(a.variant_idx.cmp(&b.variant_idx))
    });

    FullScanResult {
        text_len: n,
        num_windows,
        max_bc: global_max_bc,
        top_hits,
        runner_up_hits,
        series,
        unique_windows_at_bc,
        max_total_24: global_max_total,
        best_total_24_hits,
    }
}

/// Fast full-volume scan returning only (max_bc, n_ties_at_max_bc, max_ene_among_bc_ties, max_total_24)
/// for negative-control shuffle calibration.
fn run_shuffle_scan(text: &[u8], ct: &[u8]) -> (u8, u32, u8, u8) {
    let num_windows = text.len() - WIN_LEN + 1;
    let (bc_fwd, ene_fwd, bc_rev, ene_rev) = precompute_reqs(ct);

    let mut max_bc = 0u8;
    let mut n_ties = 0u32;
    let mut max_ene_at_max_bc = 0u8;
    let mut max_total_24 = 0u8;

    for v in 0..6 {
        for &rev in &[false, true] {
            let req_bc = if rev { &bc_rev[v] } else { &bc_fwd[v] };
            let req_ene = if rev { &ene_rev[v] } else { &ene_fwd[v] };
            let bc_off = if rev { 23 } else { 63 };
            let ene_off = if rev { 63 } else { 21 };

            for s in 0..num_windows {
                let bc = score_11(&text[s + bc_off..s + bc_off + 11], req_bc);
                if bc >= max_bc {
                    let ene = score_13(&text[s + ene_off..s + ene_off + 13], req_ene);
                    if bc > max_bc {
                        max_bc = bc;
                        n_ties = 1;
                        max_ene_at_max_bc = ene;
                    } else {
                        n_ties += 1;
                        if ene > max_ene_at_max_bc {
                            max_ene_at_max_bc = ene;
                        }
                    }
                    let tot = bc + ene;
                    if tot > max_total_24 {
                        max_total_24 = tot;
                    }
                } else if bc + 13 > max_total_24 {
                    let ene = score_13(&text[s + ene_off..s + ene_off + 13], req_ene);
                    let tot = bc + ene;
                    if tot > max_total_24 {
                        max_total_24 = tot;
                    }
                }
            }
        }
    }

    (max_bc, n_ties, max_ene_at_max_bc, max_total_24)
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn shuffle(&mut self, buf: &mut [u8]) {
        for i in (1..buf.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            buf.swap(i, j);
        }
    }
}

fn self_test(text: &[u8]) {
    // Construct synthetic 97-char plaintext with official K4 cribs
    let mut pt = vec![b'X'; WIN_LEN];
    pt[ENE_START..ENE_START + 13].copy_from_slice(ENE_PT);
    pt[BC_START..BC_START + 11].copy_from_slice(BC_PT);

    let test_offset = 12345usize.min(text.len() - WIN_LEN);
    for (v, spec) in VARIANTS.iter().enumerate() {
        let inv = make_inv(spec.alpha);
        for &rev in &[false, true] {
            let mut key = Vec::with_capacity(WIN_LEN);
            if rev {
                for i in 0..WIN_LEN {
                    key.push(text[test_offset + WIN_LEN - 1 - i]);
                }
            } else {
                key.extend_from_slice(&text[test_offset..test_offset + WIN_LEN]);
            }
            let ct = encrypt_window(&pt, &key, spec.alpha, &inv, spec.mode);
            let res = run_full_scan(&text[test_offset - 50..test_offset + WIN_LEN + 50], &ct);
            assert_eq!(res.max_bc, 11, "self-test failed for {} rev={}", spec.name, rev);
            let found = res.top_hits.iter().any(|h| {
                h.start == 50 && h.rev == rev && h.variant_idx == v && h.bc_score == 11 && h.ene_score == 13
            });
            assert!(found, "exact hit not recovered for {} rev={}", spec.name, rev);
        }
    }
    eprintln!("[self-test] PASS: all 12 (variant x orientation) roundtrip encrypt/decrypt checks verified.");
}

fn hit_to_json(h: &Hit) -> String {
    format!(
        "{{\"start\":{},\"orientation\":\"{}\",\"variant\":\"{}\",\"bc_score\":{},\"ene_score\":{},\"total_24\":{},\"key_97\":\"{}\",\"pt_97\":\"{}\"}}",
        h.start,
        if h.rev { "rev" } else { "fwd" },
        VARIANTS[h.variant_idx].name,
        h.bc_score,
        h.ene_score,
        h.bc_score + h.ene_score,
        h.key_97,
        h.pt_97
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: rk_scan <alpha_path> <n_shuffles> <out_json> [--threads 2] [--seed 0x...]");
        std::process::exit(1);
    }
    let alpha_path = &args[1];
    let n_shuffles: usize = args[2].parse().expect("invalid n_shuffles");
    let out_json = &args[3];
    let mut n_threads: usize = 2;
    let mut seed: u64 = 0x4B34_CA17_E123_1923;

    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                n_threads = args[i + 1].parse::<usize>().unwrap().clamp(1, 2);
                i += 2;
            }
            "--seed" => {
                let s = args[i + 1].trim_start_matches("0x");
                seed = u64::from_str_radix(s, 16).unwrap();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let raw = fs::read(alpha_path).expect("failed to read alpha_path");
    let text: Vec<u8> = raw.into_iter().filter(|&b| b >= b'A' && b <= b'Z').collect();
    eprintln!("[scan] Loaded {} chars from {}", text.len(), alpha_path);

    self_test(&text);

    let t0 = Instant::now();
    let res = run_full_scan(&text, K4_CT);
    let scan_ms = t0.elapsed().as_millis();

    let unique_top_windows: HashSet<usize> = res.top_hits.iter().map(|h| h.start).collect();
    let best_ene_among_ties = res.top_hits.iter().map(|h| h.ene_score).max().unwrap_or(0);
    eprintln!(
        "[scan] Done in {} ms: max_bc={}/11, n_top_ties={} ({} unique windows), best_ene_among_ties={}/13, max_total_24={}/24",
        scan_ms,
        res.max_bc,
        res.top_hits.len(),
        unique_top_windows.len(),
        best_ene_among_ties,
        res.max_total_24
    );

    // Negative control: ciphertext-multiplicity-preserving shuffles
    let t1 = Instant::now();
    let mut rng = XorShift64::new(seed);
    let mut shuffled_cts: Vec<[u8; WIN_LEN]> = Vec::with_capacity(n_shuffles);
    for _ in 0..n_shuffles {
        let mut ct = [0u8; WIN_LEN];
        ct.copy_from_slice(K4_CT);
        rng.shuffle(&mut ct);
        shuffled_cts.push(ct);
    }

    let mut shuf_results: Vec<(u8, u32, u8, u8)> = Vec::with_capacity(n_shuffles);
    if n_shuffles > 0 {
        let text_ref = &text;
        let chunk_size = (n_shuffles + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in shuffled_cts.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for ct in chunk {
                        local.push(run_shuffle_scan(text_ref, ct));
                    }
                    local
                }));
            }
            for h in handles {
                shuf_results.extend(h.join().unwrap());
            }
        });
    }
    let shuf_ms = t1.elapsed().as_millis();

    let mut shuf_bc_hist = [0u64; 12];
    let mut shuf_tot_hist = [0u64; 25];
    let mut ge_max_bc = 0u64;
    let mut ge_lex_bc_ene = 0u64;
    let mut ge_max_tot = 0u64;

    for &(mbc, _nties, mene, mtot) in &shuf_results {
        shuf_bc_hist[mbc as usize] += 1;
        shuf_tot_hist[mtot as usize] += 1;
        if mbc >= res.max_bc {
            ge_max_bc += 1;
        }
        if mbc > res.max_bc || (mbc == res.max_bc && mene >= best_ene_among_ties) {
            ge_lex_bc_ene += 1;
        }
        if mtot >= res.max_total_24 {
            ge_max_tot += 1;
        }
    }

    let p_max_bc = (ge_max_bc + 1) as f64 / (n_shuffles + 1) as f64;
    let p_lex = (ge_lex_bc_ene + 1) as f64 / (n_shuffles + 1) as f64;
    let p_tot = (ge_max_tot + 1) as f64 / (n_shuffles + 1) as f64;

    if n_shuffles > 0 {
        eprintln!(
            "[shuffles] {} shuffles on {} threads in {} ms: p(max_bc>={})={:.4}, p(lex bc={},ene>={})={:.4}, p(max_tot>={})={:.4}",
            n_shuffles, n_threads, shuf_ms, res.max_bc, p_max_bc, res.max_bc, best_ene_among_ties, p_lex, res.max_total_24, p_tot
        );
    }

    // Serialize JSON output cleanly without external crates
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"text_len\": {},\n", res.text_len));
    json.push_str(&format!("  \"num_unique_windows\": {},\n", res.num_windows));
    json.push_str(&format!("  \"num_oriented_windows\": {},\n", res.num_windows * 2));
    json.push_str(&format!("  \"num_total_evaluations\": {},\n", res.num_windows * 12));
    json.push_str(&format!("  \"scan_ms\": {},\n", scan_ms));
    json.push_str(&format!("  \"max_bc\": {},\n", res.max_bc));
    json.push_str(&format!("  \"num_top_ties\": {},\n", res.top_hits.len()));
    json.push_str(&format!("  \"num_unique_top_tie_windows\": {},\n", unique_top_windows.len()));
    json.push_str(&format!("  \"best_ene_among_top_ties\": {},\n", best_ene_among_ties));
    json.push_str(&format!("  \"max_total_24\": {},\n", res.max_total_24));
    json.push_str(&format!("  \"unique_windows_by_best_bc\": {:?},\n", res.unique_windows_at_bc));

    json.push_str("  \"series\": [\n");
    for (idx, s) in res.series.iter().enumerate() {
        let comma = if idx + 1 < res.series.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"variant\":\"{}\",\"orientation\":\"{}\",\"max_bc\":{},\"max_total_24\":{},\"bc_hist\":{:?}}}{}\n",
            VARIANTS[s.variant_idx].name,
            if s.rev { "rev" } else { "fwd" },
            s.max_bc,
            s.max_total_24,
            s.bc_hist,
            comma
        ));
    }
    json.push_str("  ],\n");

    json.push_str("  \"top_ties\": [\n");
    for (idx, h) in res.top_hits.iter().enumerate() {
        let comma = if idx + 1 < res.top_hits.len() { "," } else { "" };
        json.push_str(&format!("    {}{}\n", hit_to_json(h), comma));
    }
    json.push_str("  ],\n");

    json.push_str("  \"runner_up_sample\": [\n");
    for (idx, h) in res.runner_up_hits.iter().enumerate() {
        let comma = if idx + 1 < res.runner_up_hits.len() { "," } else { "" };
        json.push_str(&format!("    {}{}\n", hit_to_json(h), comma));
    }
    json.push_str("  ],\n");

    json.push_str("  \"best_total_24_hits\": [\n");
    for (idx, h) in res.best_total_24_hits.iter().enumerate() {
        let comma = if idx + 1 < res.best_total_24_hits.len() { "," } else { "" };
        json.push_str(&format!("    {}{}\n", hit_to_json(h), comma));
    }
    json.push_str("  ],\n");

    json.push_str("  \"negative_control_shuffles\": {\n");
    json.push_str(&format!("    \"n_shuffles\": {},\n", n_shuffles));
    json.push_str(&format!("    \"seed_hex\": \"0x{:016x}\",\n", seed));
    json.push_str(&format!("    \"threads\": {},\n", n_threads));
    json.push_str(&format!("    \"elapsed_ms\": {},\n", shuf_ms));
    json.push_str(&format!("    \"ge_obs_max_bc\": {},\n", ge_max_bc));
    json.push_str(&format!("    \"p_emp_max_bc\": {:.6},\n", p_max_bc));
    json.push_str(&format!("    \"ge_obs_lex_bc_ene\": {},\n", ge_lex_bc_ene));
    json.push_str(&format!("    \"p_emp_lex_bc_ene\": {:.6},\n", p_lex));
    json.push_str(&format!("    \"ge_obs_max_total_24\": {},\n", ge_max_tot));
    json.push_str(&format!("    \"p_emp_max_total_24\": {:.6},\n", p_tot));
    json.push_str(&format!("    \"shuf_max_bc_hist\": {:?},\n", shuf_bc_hist));
    json.push_str(&format!("    \"shuf_max_total_24_hist\": {:?}\n", shuf_tot_hist));
    json.push_str("  }\n");
    json.push_str("}\n");

    fs::write(out_json, json).expect("failed to write out_json");
}
