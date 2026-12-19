//! Posting-list exact rejection & calibrated near-match scanner for Carter Vol. I + fixed routes.
//!
//! Rust standard library only; uses <= 2 worker threads and < 25 MB peak RAM.
//! Supports arbitrary noncontiguous key-character constraints induced by (route, order, orient).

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

struct RouteMap {
    id: usize,
    family: String,
    label: String,
    c_pos: [usize; WIN_LEN],
    k_pos: [usize; WIN_LEN],
}

struct SyntheticCase {
    case_id: usize,
    expected_map_id: usize,
    expected_variant_idx: usize,
    expected_start: usize,
    ct: [u8; WIN_LEN],
}

#[derive(Clone)]
struct Hit {
    map_id: usize,
    variant_idx: usize,
    start: usize,
    bc_score: u8,
    ene_score: u8,
}

fn make_inv(alpha: &[u8; 26]) -> [u8; 26] {
    let mut inv = [0u8; 26];
    for (i, &ch) in alpha.iter().enumerate() {
        inv[(ch - b'A') as usize] = i as u8;
    }
    inv
}

#[inline(always)]
fn req_key_byte(c: u8, p: u8, alpha: &[u8; 26], inv: &[u8; 26], mode: Mode) -> u8 {
    let ci = inv[(c - b'A') as usize] as i32;
    let pi = inv[(p - b'A') as usize] as i32;
    let ki = match mode {
        Mode::Vigenere => (ci - pi).rem_euclid(26),
        Mode::Beaufort => (ci + pi).rem_euclid(26),
        Mode::Variant => (pi - ci).rem_euclid(26),
    };
    alpha[ki as usize]
}

fn parse_route_maps(path: &str) -> Vec<RouteMap> {
    let content = fs::read_to_string(path).expect("failed to read route_maps.tsv");
    let mut out = Vec::new();
    for line in content.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 5, "expected 5 TSV columns in route_maps.tsv");
        let id: usize = parts[0].parse().unwrap();
        let family = parts[1].to_string();
        let label = parts[2].to_string();
        let mut c_pos = [0usize; WIN_LEN];
        let mut k_pos = [0usize; WIN_LEN];
        for (i, tok) in parts[3].split(',').enumerate() {
            c_pos[i] = tok.parse().unwrap();
        }
        for (i, tok) in parts[4].split(',').enumerate() {
            k_pos[i] = tok.parse().unwrap();
        }
        out.push(RouteMap { id, family, label, c_pos, k_pos });
    }
    out
}

fn parse_synthetic_cases(path: &str) -> Vec<SyntheticCase> {
    let content = fs::read_to_string(path).expect("failed to read synthetic_cases.tsv");
    let mut out = Vec::new();
    for line in content.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 5, "expected 5 TSV columns in synthetic_cases.tsv");
        let case_id: usize = parts[0].parse().unwrap();
        let expected_map_id: usize = parts[1].parse().unwrap();
        let expected_variant_idx: usize = parts[2].parse().unwrap();
        let expected_start: usize = parts[3].parse().unwrap();
        let ct_bytes = parts[4].as_bytes();
        assert_eq!(ct_bytes.len(), WIN_LEN);
        let mut ct = [0u8; WIN_LEN];
        ct.copy_from_slice(ct_bytes);
        out.push(SyntheticCase { case_id, expected_map_id, expected_variant_idx, expected_start, ct });
    }
    out
}

fn build_postings(text: &[u8]) -> [Vec<u32>; 26] {
    let mut postings: [Vec<u32>; 26] = std::array::from_fn(|_| Vec::new());
    for (i, &b) in text.iter().enumerate() {
        postings[(b - b'A') as usize].push(i as u32);
    }
    postings
}

fn compute_constraints(
    ct: &[u8],
    rm: &RouteMap,
    v: usize,
    invs: &[[u8; 26]; 6],
) -> ([usize; 11], [u8; 11], [usize; 13], [u8; 13]) {
    let spec = VARIANTS[v];
    let inv = &invs[v];
    let mut bc_ko = [0usize; 11];
    let mut bc_rc = [0u8; 11];
    for j in 0..11 {
        let p = BC_START + j;
        bc_ko[j] = rm.k_pos[p];
        bc_rc[j] = req_key_byte(ct[rm.c_pos[p]], BC_PT[j], spec.alpha, inv, spec.mode);
    }
    let mut ene_ko = [0usize; 13];
    let mut ene_rc = [0u8; 13];
    for j in 0..13 {
        let p = ENE_START + j;
        ene_ko[j] = rm.k_pos[p];
        ene_rc[j] = req_key_byte(ct[rm.c_pos[p]], ENE_PT[j], spec.alpha, inv, spec.mode);
    }
    (bc_ko, bc_rc, ene_ko, ene_rc)
}

/// Exact 11/11 and 24/24 search using precomputed posting lists for noncontiguous key offsets.
fn exact_posting_search(
    text: &[u8],
    postings: &[Vec<u32>; 26],
    maps: &[RouteMap],
    ct: &[u8],
    invs: &[[u8; 26]; 6],
) -> (Vec<Hit>, Vec<Hit>, u64) {
    let num_windows = text.len() - WIN_LEN + 1;
    let mut exact_11 = Vec::new();
    let mut exact_24 = Vec::new();
    let mut posting_probes: u64 = 0;

    for rm in maps {
        for v in 0..6 {
            let (bc_ko, bc_rc, ene_ko, ene_rc) = compute_constraints(ct, rm, v, invs);
            // Anchor on the training constraint with the shortest posting list
            let mut anchor = 0usize;
            let mut best_len = postings[(bc_rc[0] - b'A') as usize].len();
            for j in 1..11 {
                let l = postings[(bc_rc[j] - b'A') as usize].len();
                if l < best_len {
                    best_len = l;
                    anchor = j;
                }
            }
            let anchor_ko = bc_ko[anchor];
            let plist = &postings[(bc_rc[anchor] - b'A') as usize];
            posting_probes += plist.len() as u64;

            for &pos_u32 in plist {
                let pos = pos_u32 as usize;
                if pos < anchor_ko {
                    continue;
                }
                let s = pos - anchor_ko;
                if s >= num_windows {
                    continue;
                }
                let mut ok = true;
                for j in 0..11 {
                    if j != anchor && text[s + bc_ko[j]] != bc_rc[j] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let mut ene = 0u8;
                    for j in 0..13 {
                        ene += (text[s + ene_ko[j]] == ene_rc[j]) as u8;
                    }
                    let hit = Hit { map_id: rm.id, variant_idx: v, start: s, bc_score: 11, ene_score: ene };
                    exact_11.push(hit.clone());
                    if ene == 13 {
                        exact_24.push(hit);
                    }
                }
            }
        }
    }
    (exact_11, exact_24, posting_probes)
}

/// Vectorization-friendly full-volume near-match scan for a single ciphertext across all maps x 6 variants.
/// Returns (max_bc, n_ties_at_max_bc, best_ene_among_ties, max_total_24).
fn scan_peak_fast(text: &[u8], maps: &[RouteMap], ct: &[u8], invs: &[[u8; 26]; 6]) -> (u8, u32, u8, u8) {
    let w = text.len() - WIN_LEN + 1;
    let mut max_bc = 0u8;
    let mut n_ties = 0u32;
    let mut best_ene = 0u8;
    let mut max_tot = 0u8;

    for rm in maps {
        for v in 0..6 {
            let (bc_ko, bc_rc, ene_ko, ene_rc) = compute_constraints(ct, rm, v, invs);
            let s0 = &text[bc_ko[0]..bc_ko[0] + w];
            let s1 = &text[bc_ko[1]..bc_ko[1] + w];
            let s2 = &text[bc_ko[2]..bc_ko[2] + w];
            let s3 = &text[bc_ko[3]..bc_ko[3] + w];
            let s4 = &text[bc_ko[4]..bc_ko[4] + w];
            let s5 = &text[bc_ko[5]..bc_ko[5] + w];
            let s6 = &text[bc_ko[6]..bc_ko[6] + w];
            let s7 = &text[bc_ko[7]..bc_ko[7] + w];
            let s8 = &text[bc_ko[8]..bc_ko[8] + w];
            let s9 = &text[bc_ko[9]..bc_ko[9] + w];
            let s10 = &text[bc_ko[10]..bc_ko[10] + w];
            let (r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10) = (
                bc_rc[0], bc_rc[1], bc_rc[2], bc_rc[3], bc_rc[4], bc_rc[5], bc_rc[6], bc_rc[7], bc_rc[8], bc_rc[9], bc_rc[10],
            );

            for s in 0..w {
                let bc = (s0[s] == r0) as u8
                    + (s1[s] == r1) as u8
                    + (s2[s] == r2) as u8
                    + (s3[s] == r3) as u8
                    + (s4[s] == r4) as u8
                    + (s5[s] == r5) as u8
                    + (s6[s] == r6) as u8
                    + (s7[s] == r7) as u8
                    + (s8[s] == r8) as u8
                    + (s9[s] == r9) as u8
                    + (s10[s] == r10) as u8;
                if bc >= max_bc {
                    let mut ene = 0u8;
                    for j in 0..13 {
                        ene += (text[s + ene_ko[j]] == ene_rc[j]) as u8;
                    }
                    if bc > max_bc {
                        max_bc = bc;
                        n_ties = 1;
                        best_ene = ene;
                    } else {
                        n_ties += 1;
                        if ene > best_ene {
                            best_ene = ene;
                        }
                    }
                    let tot = bc + ene;
                    if tot > max_tot {
                        max_tot = tot;
                    }
                } else if bc + 13 > max_tot {
                    let mut ene = 0u8;
                    for j in 0..13 {
                        ene += (text[s + ene_ko[j]] == ene_rc[j]) as u8;
                    }
                    let tot = bc + ene;
                    if tot > max_tot {
                        max_tot = tot;
                    }
                }
            }
        }
    }
    (max_bc, n_ties, best_ene, max_tot)
}

/// Collect all top ties (bc == target_bc) and per-family maxes + exact 11/11 check.
fn collect_full_details(
    text: &[u8],
    maps: &[RouteMap],
    ct: &[u8],
    invs: &[[u8; 26]; 6],
) -> (u8, Vec<Hit>, u8, [u64; 12], u8, u8) {
    let w = text.len() - WIN_LEN + 1;
    let (max_bc, _, _, max_tot) = scan_peak_fast(text, maps, ct, invs);
    let mut top_hits = Vec::new();
    let mut bc_hist = [0u64; 12];
    let mut max_bc_ragged = 0u8;
    let mut max_bc_k3 = 0u8;

    for rm in maps {
        let is_k3 = rm.family == "k3_restricted";
        for v in 0..6 {
            let (bc_ko, bc_rc, ene_ko, ene_rc) = compute_constraints(ct, rm, v, invs);
            let s0 = &text[bc_ko[0]..bc_ko[0] + w];
            let s1 = &text[bc_ko[1]..bc_ko[1] + w];
            let s2 = &text[bc_ko[2]..bc_ko[2] + w];
            let s3 = &text[bc_ko[3]..bc_ko[3] + w];
            let s4 = &text[bc_ko[4]..bc_ko[4] + w];
            let s5 = &text[bc_ko[5]..bc_ko[5] + w];
            let s6 = &text[bc_ko[6]..bc_ko[6] + w];
            let s7 = &text[bc_ko[7]..bc_ko[7] + w];
            let s8 = &text[bc_ko[8]..bc_ko[8] + w];
            let s9 = &text[bc_ko[9]..bc_ko[9] + w];
            let s10 = &text[bc_ko[10]..bc_ko[10] + w];
            let (r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10) = (
                bc_rc[0], bc_rc[1], bc_rc[2], bc_rc[3], bc_rc[4], bc_rc[5], bc_rc[6], bc_rc[7], bc_rc[8], bc_rc[9], bc_rc[10],
            );

            for s in 0..w {
                let bc = (s0[s] == r0) as u8
                    + (s1[s] == r1) as u8
                    + (s2[s] == r2) as u8
                    + (s3[s] == r3) as u8
                    + (s4[s] == r4) as u8
                    + (s5[s] == r5) as u8
                    + (s6[s] == r6) as u8
                    + (s7[s] == r7) as u8
                    + (s8[s] == r8) as u8
                    + (s9[s] == r9) as u8
                    + (s10[s] == r10) as u8;
                bc_hist[bc as usize] += 1;
                if is_k3 {
                    if bc > max_bc_k3 {
                        max_bc_k3 = bc;
                    }
                } else if bc > max_bc_ragged {
                    max_bc_ragged = bc;
                }
                if bc == max_bc {
                    let mut ene = 0u8;
                    for j in 0..13 {
                        ene += (text[s + ene_ko[j]] == ene_rc[j]) as u8;
                    }
                    top_hits.push(Hit { map_id: rm.id, variant_idx: v, start: s, bc_score: bc, ene_score: ene });
                }
            }
        }
    }
    top_hits.sort_by(|a, b| {
        b.ene_score
            .cmp(&a.ene_score)
            .then(a.start.cmp(&b.start))
            .then(a.map_id.cmp(&b.map_id))
            .then(a.variant_idx.cmp(&b.variant_idx))
    });
    (max_bc, top_hits, max_tot, bc_hist, max_bc_ragged, max_bc_k3)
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

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        eprintln!("Usage: route_rk_scan <alpha_path> <route_maps.tsv> <synthetic_cases.tsv> <n_shuffles> <out_json> [--threads 2] [--seed 0x...]");
        std::process::exit(1);
    }
    let alpha_path = &args[1];
    let maps_path = &args[2];
    let synth_path = &args[3];
    let n_shuffles: usize = args[4].parse().unwrap();
    let out_json = &args[5];
    let mut n_threads: usize = 2;
    let mut seed: u64 = 0x4B34_2026_1923_0002;

    let mut i = 6;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                n_threads = args[i + 1].parse::<usize>().unwrap().clamp(1, 2);
                i += 2;
            }
            "--seed" => {
                seed = u64::from_str_radix(args[i + 1].trim_start_matches("0x"), 16).unwrap();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let raw = fs::read(alpha_path).expect("failed to read alpha_path");
    let text: Vec<u8> = raw.into_iter().filter(|&b| b >= b'A' && b <= b'Z').collect();
    let maps = parse_route_maps(maps_path);
    let synth_cases = parse_synthetic_cases(synth_path);
    let invs: [[u8; 26]; 6] = std::array::from_fn(|v| make_inv(VARIANTS[v].alpha));

    // 1. Build precomputed posting lists
    let t_post = Instant::now();
    let postings = build_postings(&text);
    let post_build_ms = t_post.elapsed().as_millis();

    // 2. Verify all independent Python-generated synthetic positives via posting-list exact search
    let t_syn = Instant::now();
    let mut synth_verified = 0usize;
    for sc in &synth_cases {
        let (e11, e24, _) = exact_posting_search(&text, &postings, &maps, &sc.ct, &invs);
        let found_11 = e11.iter().any(|h| {
            h.map_id == sc.expected_map_id && h.variant_idx == sc.expected_variant_idx && h.start == sc.expected_start
        });
        let found_24 = e24.iter().any(|h| {
            h.map_id == sc.expected_map_id && h.variant_idx == sc.expected_variant_idx && h.start == sc.expected_start
        });
        assert!(
            found_11 && found_24,
            "Synthetic positive case {} NOT recovered! expected map={} var={} start={}",
            sc.case_id, sc.expected_map_id, sc.expected_variant_idx, sc.expected_start
        );
        synth_verified += 1;
    }
    let synth_ms = t_syn.elapsed().as_millis();
    eprintln!(
        "[synthetic] PASS: {}/{} independent synthetic positives recovered exactly (11/11 and 24/24) in {} ms.",
        synth_verified, synth_cases.len(), synth_ms
    );

    // 3. Exact 11/11 and 24/24 posting-list rejection on real K4
    let t_ex = Instant::now();
    let (exact_11, exact_24, posting_probes) = exact_posting_search(&text, &postings, &maps, K4_CT, &invs);
    let exact_ms = t_ex.elapsed().as_millis();
    eprintln!(
        "[exact] Posting-list search across {} models in {} ms ({} probes): exact_11={}, exact_24={}",
        maps.len() * 6, exact_ms, posting_probes, exact_11.len(), exact_24.len()
    );

    // 4. Full near-match peak scan on real K4 (+ complete agreement check with posting-list exact counts!)
    let t_full = Instant::now();
    let (max_bc, top_hits, max_tot, bc_hist, max_bc_ragged, max_bc_k3) =
        collect_full_details(&text, &maps, K4_CT, &invs);
    let full_ms = t_full.elapsed().as_millis();
    assert_eq!(
        bc_hist[11] as usize, exact_11.len(),
        "Disagreement between full scan and posting-list exact 11/11 count!"
    );
    let best_ene_among_ties = top_hits.iter().map(|h| h.ene_score).max().unwrap_or(0);
    eprintln!(
        "[full-scan] Done in {} ms: max_bc={}/11 (ragged={}, k3={}), n_top_ties={}, best_ene_among_ties={}/13, max_total_24={}/24",
        full_ms, max_bc, max_bc_ragged, max_bc_k3, top_hits.len(), best_ene_among_ties, max_tot
    );

    // 5. Matched ciphertext-multiplicity-preserving shuffle calibration (>= 199 shuffles)
    let t_shuf = Instant::now();
    let mut rng = XorShift64::new(seed);
    let mut shuf_cts: Vec<[u8; WIN_LEN]> = Vec::with_capacity(n_shuffles);
    for _ in 0..n_shuffles {
        let mut ct = [0u8; WIN_LEN];
        ct.copy_from_slice(K4_CT);
        rng.shuffle(&mut ct);
        shuf_cts.push(ct);
    }

    let mut shuf_res: Vec<(u8, u32, u8, u8)> = Vec::with_capacity(n_shuffles);
    if n_shuffles > 0 {
        let text_ref = &text;
        let maps_ref = &maps;
        let invs_ref = &invs;
        let chunk_size = (n_shuffles + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in shuf_cts.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for ct in chunk {
                        local.push(scan_peak_fast(text_ref, maps_ref, ct, invs_ref));
                    }
                    local
                }));
            }
            for h in handles {
                shuf_res.extend(h.join().unwrap());
            }
        });
    }
    let shuf_ms = t_shuf.elapsed().as_millis();

    let mut shuf_bc_hist = [0u64; 12];
    let mut shuf_tot_hist = [0u64; 25];
    let mut ge_max_bc = 0u64;
    let mut ge_lex = 0u64;
    let mut ge_tot = 0u64;
    for &(mbc, _, mene, mtot) in &shuf_res {
        shuf_bc_hist[mbc as usize] += 1;
        shuf_tot_hist[mtot as usize] += 1;
        if mbc >= max_bc {
            ge_max_bc += 1;
        }
        if mbc > max_bc || (mbc == max_bc && mene >= best_ene_among_ties) {
            ge_lex += 1;
        }
        if mtot >= max_tot {
            ge_tot += 1;
        }
    }
    let p_bc = (ge_max_bc + 1) as f64 / (n_shuffles + 1) as f64;
    let p_lex = (ge_lex + 1) as f64 / (n_shuffles + 1) as f64;
    let p_tot = (ge_tot + 1) as f64 / (n_shuffles + 1) as f64;
    eprintln!(
        "[shuffles] {} matched shuffles on {} threads in {} ms: p(max_bc>={})={:.4}, p(lex bc={},ene>={})={:.4}, p(max_tot>={})={:.4}",
        n_shuffles, n_threads, shuf_ms, max_bc, p_bc, max_bc, best_ene_among_ties, p_lex, max_tot, p_tot
    );

    // Emit JSON
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"text_len\": {},\n", text.len()));
    json.push_str(&format!("  \"num_unique_windows\": {},\n", text.len() - WIN_LEN + 1));
    json.push_str(&format!("  \"num_unique_maps\": {},\n", maps.len()));
    json.push_str(&format!("  \"num_unique_cipher_models\": {},\n", maps.len() * 6));
    json.push_str(&format!("  \"total_evaluations\": {},\n", (text.len() - WIN_LEN + 1) as u64 * (maps.len() as u64 * 6)));
    json.push_str(&format!("  \"postings_build_ms\": {},\n", post_build_ms));
    json.push_str(&format!("  \"synthetic_positives_verified\": {},\n", synth_verified));
    json.push_str(&format!("  \"synthetic_verify_ms\": {},\n", synth_ms));
    json.push_str(&format!("  \"exact_posting_search_ms\": {},\n", exact_ms));
    json.push_str(&format!("  \"exact_posting_probes\": {},\n", posting_probes));
    json.push_str(&format!("  \"exact_11_of_11_count\": {},\n", exact_11.len()));
    json.push_str(&format!("  \"exact_24_of_24_count\": {},\n", exact_24.len()));
    json.push_str(&format!("  \"full_scan_ms\": {},\n", full_ms));
    json.push_str(&format!("  \"max_bc\": {},\n", max_bc));
    json.push_str(&format!("  \"max_bc_ragged_4_31x3\": {},\n", max_bc_ragged));
    json.push_str(&format!("  \"max_bc_k3_restricted\": {},\n", max_bc_k3));
    json.push_str(&format!("  \"num_top_ties\": {},\n", top_hits.len()));
    json.push_str(&format!("  \"best_ene_among_top_ties\": {},\n", best_ene_among_ties));
    json.push_str(&format!("  \"max_total_24\": {},\n", max_tot));
    json.push_str(&format!("  \"bc_hist\": {:?},\n", bc_hist));

    json.push_str("  \"top_ties\": [\n");
    for (idx, h) in top_hits.iter().enumerate() {
        let comma = if idx + 1 < top_hits.len() { "," } else { "" };
        let rm = &maps[h.map_id];
        json.push_str(&format!(
            "    {{\"map_id\":{},\"family\":\"{}\",\"label\":\"{}\",\"variant\":\"{}\",\"start\":{},\"bc_score\":{},\"ene_score\":{},\"total_24\":{}}}{}\n",
            h.map_id, rm.family, rm.label, VARIANTS[h.variant_idx].name, h.start, h.bc_score, h.ene_score, h.bc_score + h.ene_score, comma
        ));
    }
    json.push_str("  ],\n");

    json.push_str("  \"negative_control_shuffles\": {\n");
    json.push_str(&format!("    \"n_shuffles\": {},\n", n_shuffles));
    json.push_str(&format!("    \"seed_hex\": \"0x{:016x}\",\n", seed));
    json.push_str(&format!("    \"threads\": {},\n", n_threads));
    json.push_str(&format!("    \"elapsed_ms\": {},\n", shuf_ms));
    json.push_str(&format!("    \"ge_obs_max_bc\": {},\n", ge_max_bc));
    json.push_str(&format!("    \"p_emp_max_bc\": {:.6},\n", p_bc));
    json.push_str(&format!("    \"ge_obs_lex_bc_ene\": {},\n", ge_lex));
    json.push_str(&format!("    \"p_emp_lex_bc_ene\": {:.6},\n", p_lex));
    json.push_str(&format!("    \"ge_obs_max_total_24\": {},\n", ge_tot));
    json.push_str(&format!("    \"p_emp_max_total_24\": {:.6},\n", p_tot));
    json.push_str(&format!("    \"shuf_max_bc_hist\": {:?},\n", shuf_bc_hist));
    json.push_str(&format!("    \"shuf_max_total_24_hist\": {:?}\n", shuf_tot_hist));
    json.push_str("  }\n");
    json.push_str("}\n");

    fs::write(out_json, json).expect("failed to write out_json");
}
