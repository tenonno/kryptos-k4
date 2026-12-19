//! Ultra-fast Rust posting-list + contiguous near-match + fuzzy + route K4 Running Key scanner.
//!
//! Standard library only, <= 4 worker threads.
//! Stages:
//!   1. Independent synthetic positive verification (direct, 552-model route, fuzzy indel).
//!   2. Exact posting-list search across ALL books x 12 direct modes (BC 11/11, ENE 13/13, 24/24).
//!   3. Full contiguous near-match + fuzzy (BC>=7 anchor, gap 42 +/- 3) scan across ALL books x 12 modes.
//!   4. Exact posting-list search across Tier-1 books x 552 route models (BC 11/11, 24/24).
//!   5. Matched multiplicity-preserving K4 shuffle negative control across ALL books x 12 modes.

use std::convert::TryInto;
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

struct Book {
    book_id: usize,
    pg_id: u32,
    category: String,
    tier1: bool,
    text: Vec<u8>,
}

struct RouteMap {
    id: usize,
    family: String,
    label: String,
    c_pos: [usize; WIN_LEN],
    k_pos: [usize; WIN_LEN],
}

struct SyntheticCase {
    case_id: usize,
    kind: String,
    book_id: usize,
    expected_map_id: usize,
    expected_variant_idx: usize,
    expected_start: usize,
    expected_delta: i32,
    ct: [u8; WIN_LEN],
}

#[derive(Clone)]
struct DirectHit {
    book_id: usize,
    map_id: usize, // 0=fwd, 1=rev
    variant_idx: usize,
    start: usize,
    bc_score: u8,
    ene_score: u8,
}

#[derive(Clone)]
struct FuzzyHit {
    book_id: usize,
    map_id: usize,
    variant_idx: usize,
    start: usize,
    delta: i32,
    bc_score: u8,
    ene_score: u8,
}

#[derive(Clone)]
struct RouteHit {
    book_id: usize,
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

fn parse_books(path: &str) -> Vec<Book> {
    let content = fs::read_to_string(path).expect("failed to read books.tsv");
    let mut out = Vec::new();
    for line in content.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        assert!(parts.len() >= 8, "expected >=8 columns in books.tsv");
        let book_id: usize = parts[0].parse().unwrap();
        let pg_id: u32 = parts[1].parse().unwrap();
        let category = parts[2].to_string();
        let tier1 = parts[3] == "1";
        let alpha_path = parts[6];
        let raw = fs::read(alpha_path).expect("failed to read book alpha file");
        let text: Vec<u8> = raw.into_iter().filter(|&b| b >= b'A' && b <= b'Z').collect();
        assert!(text.len() >= WIN_LEN, "book {} too short", pg_id);
        out.push(Book { book_id, pg_id, category, tier1, text });
    }
    out
}

fn parse_route_maps(path: &str) -> Vec<RouteMap> {
    let content = fs::read_to_string(path).expect("failed to read route_maps.tsv");
    let mut out = Vec::new();
    for line in content.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        assert_eq!(parts.len(), 5, "expected 5 columns in route_maps.tsv");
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
        assert_eq!(parts.len(), 8, "expected 8 columns in synthetic_cases.tsv");
        let case_id: usize = parts[0].parse().unwrap();
        let kind = parts[1].to_string();
        let book_id: usize = parts[2].parse().unwrap();
        let expected_map_id: usize = parts[3].parse().unwrap();
        let expected_variant_idx: usize = parts[4].parse().unwrap();
        let expected_start: usize = parts[5].parse().unwrap();
        let expected_delta: i32 = parts[6].parse().unwrap();
        let ct_bytes = parts[7].as_bytes();
        assert_eq!(ct_bytes.len(), WIN_LEN);
        let mut ct = [0u8; WIN_LEN];
        ct.copy_from_slice(ct_bytes);
        out.push(SyntheticCase {
            case_id,
            kind,
            book_id,
            expected_map_id,
            expected_variant_idx,
            expected_start,
            expected_delta,
            ct,
        });
    }
    out
}

fn build_postings(text: &[u8]) -> [Vec<u32>; 26] {
    let mut counts = [0usize; 26];
    for &b in text {
        counts[(b - b'A') as usize] += 1;
    }
    let mut postings: [Vec<u32>; 26] = std::array::from_fn(|i| Vec::with_capacity(counts[i]));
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

/// Precomputed contiguous direct mode constraints for a ciphertext (12 modes: map 0=fwd, map 1=rev x 6 variants).
struct DirectModeSpec {
    map_id: usize,      // 0 = fwd, 1 = rev
    variant_idx: usize, // 0..6
    bc_base: usize,     // 63 for fwd, 23 for rev
    ene_base: usize,    // 21 for fwd, 63 for rev
    bc_pat: [u8; 11],   // contiguous bytes expected at text[s + bc_base .. s + bc_base + 11]
    ene_pat: [u8; 13],  // contiguous bytes expected at text[s + ene_base .. s + ene_base + 13]
}

fn build_direct_modes(ct: &[u8], invs: &[[u8; 26]; 6]) -> [DirectModeSpec; 12] {
    let mut specs: Vec<DirectModeSpec> = Vec::with_capacity(12);
    for map_id in 0..2 {
        let is_rev = map_id == 1;
        for v in 0..6 {
            let spec = VARIANTS[v];
            let inv = &invs[v];
            let mut bc_pat = [0u8; 11];
            let mut ene_pat = [0u8; 13];
            if !is_rev {
                for j in 0..11 {
                    bc_pat[j] = req_key_byte(ct[BC_START + j], BC_PT[j], spec.alpha, inv, spec.mode);
                }
                for j in 0..13 {
                    ene_pat[j] = req_key_byte(ct[ENE_START + j], ENE_PT[j], spec.alpha, inv, spec.mode);
                }
                specs.push(DirectModeSpec {
                    map_id,
                    variant_idx: v,
                    bc_base: 63,
                    ene_base: 21,
                    bc_pat,
                    ene_pat,
                });
            } else {
                // rev: k_pos[p] = 96 - p.
                // BC: p=63..73 -> k_pos = 33..23, so contiguous index (s + 23 + k) corresponds to p = 73 - k (j = 10 - k)
                for k in 0..11 {
                    let j = 10 - k;
                    bc_pat[k] = req_key_byte(ct[BC_START + j], BC_PT[j], spec.alpha, inv, spec.mode);
                }
                // ENE: p=21..33 -> k_pos = 75..63, so contiguous index (s + 63 + k) corresponds to p = 33 - k (j = 12 - k)
                for k in 0..13 {
                    let j = 12 - k;
                    ene_pat[k] = req_key_byte(ct[ENE_START + j], ENE_PT[j], spec.alpha, inv, spec.mode);
                }
                specs.push(DirectModeSpec {
                    map_id,
                    variant_idx: v,
                    bc_base: 23,
                    ene_base: 63,
                    bc_pat,
                    ene_pat,
                });
            }
        }
    }
    specs.try_into().ok().unwrap()
}

/// Exact posting-list search for 12 direct modes on a single book:
/// finds ALL exact 11/11 BC hits, ALL exact 13/13 ENE hits, and exact 24/24 hits.
fn exact_posting_direct_book(
    book: &Book,
    postings: &[Vec<u32>; 26],
    dmodes: &[DirectModeSpec; 12],
) -> (Vec<DirectHit>, Vec<DirectHit>, Vec<DirectHit>, u64) {
    let text = &book.text;
    let num_windows = text.len() - WIN_LEN + 1;
    let mut exact_bc = Vec::new();
    let mut exact_ene = Vec::new();
    let mut exact_24 = Vec::new();
    let mut probes: u64 = 0;

    for dm in dmodes {
        // 1. Exact 11/11 BC search anchored on rarest byte in bc_pat
        let mut anchor = 0usize;
        let mut best_len = postings[(dm.bc_pat[0] - b'A') as usize].len();
        for j in 1..11 {
            let l = postings[(dm.bc_pat[j] - b'A') as usize].len();
            if l < best_len {
                best_len = l;
                anchor = j;
            }
        }
        let anchor_ko = dm.bc_base + anchor;
        let plist = &postings[(dm.bc_pat[anchor] - b'A') as usize];
        probes += plist.len() as u64;
        for &pos_u32 in plist {
            let pos = pos_u32 as usize;
            if pos < anchor_ko {
                continue;
            }
            let s = pos - anchor_ko;
            if s >= num_windows {
                continue;
            }
            if &text[s + dm.bc_base..s + dm.bc_base + 11] == &dm.bc_pat {
                let ene_slice = &text[s + dm.ene_base..s + dm.ene_base + 13];
                let mut ene = 0u8;
                for j in 0..13 {
                    ene += (ene_slice[j] == dm.ene_pat[j]) as u8;
                }
                let hit = DirectHit {
                    book_id: book.book_id,
                    map_id: dm.map_id,
                    variant_idx: dm.variant_idx,
                    start: s,
                    bc_score: 11,
                    ene_score: ene,
                };
                exact_bc.push(hit.clone());
                if ene == 13 {
                    exact_24.push(hit);
                }
            }
        }

        // 2. Exact 13/13 ENE search anchored on rarest byte in ene_pat
        let mut anchor_e = 0usize;
        let mut best_len_e = postings[(dm.ene_pat[0] - b'A') as usize].len();
        for j in 1..13 {
            let l = postings[(dm.ene_pat[j] - b'A') as usize].len();
            if l < best_len_e {
                best_len_e = l;
                anchor_e = j;
            }
        }
        let anchor_ko_e = dm.ene_base + anchor_e;
        let plist_e = &postings[(dm.ene_pat[anchor_e] - b'A') as usize];
        probes += plist_e.len() as u64;
        for &pos_u32 in plist_e {
            let pos = pos_u32 as usize;
            if pos < anchor_ko_e {
                continue;
            }
            let s = pos - anchor_ko_e;
            if s >= num_windows {
                continue;
            }
            if &text[s + dm.ene_base..s + dm.ene_base + 13] == &dm.ene_pat {
                let bc_slice = &text[s + dm.bc_base..s + dm.bc_base + 11];
                let mut bc = 0u8;
                for j in 0..11 {
                    bc += (bc_slice[j] == dm.bc_pat[j]) as u8;
                }
                exact_ene.push(DirectHit {
                    book_id: book.book_id,
                    map_id: dm.map_id,
                    variant_idx: dm.variant_idx,
                    start: s,
                    bc_score: bc,
                    ene_score: 13,
                });
            }
        }
    }

    (exact_bc, exact_ene, exact_24, probes)
}

/// Exact posting-list search for all 552 route models on a single book.
fn exact_posting_routes_book(
    book: &Book,
    postings: &[Vec<u32>; 26],
    maps: &[RouteMap],
    ct: &[u8],
    invs: &[[u8; 26]; 6],
) -> (Vec<RouteHit>, Vec<RouteHit>, u64) {
    let text = &book.text;
    let num_windows = text.len() - WIN_LEN + 1;
    let mut exact_11 = Vec::new();
    let mut exact_24 = Vec::new();
    let mut probes: u64 = 0;

    for rm in maps {
        for v in 0..6 {
            let (bc_ko, bc_rc, ene_ko, ene_rc) = compute_constraints(ct, rm, v, invs);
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
            probes += plist.len() as u64;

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
                    let hit = RouteHit {
                        book_id: book.book_id,
                        map_id: rm.id,
                        variant_idx: v,
                        start: s,
                        bc_score: 11,
                        ene_score: ene,
                    };
                    exact_11.push(hit.clone());
                    if ene == 13 {
                        exact_24.push(hit);
                    }
                }
            }
        }
    }

    (exact_11, exact_24, probes)
}

struct BookDirectScanResult {
    max_bc: u8,
    max_ene: u8,
    max_tot24: u8,
    max_fuzzy_tot24: u8,
    bc_hist: [u64; 12],
    ene_hist: [u64; 14],
    tot24_hist: [u64; 25],
    bc_ge_8_count: u64,
    tot_ge_12_count: u64,
    fuzzy_anchors_bc_ge_7: u64,
    direct_hits: Vec<DirectHit>,
    fuzzy_hits: Vec<FuzzyHit>,
}

/// Full contiguous near-match + fuzzy scan for a single book across 12 direct modes.
fn scan_direct_and_fuzzy_book(book: &Book, dmodes: &[DirectModeSpec; 12]) -> BookDirectScanResult {
    let text = &book.text;
    let tlen = text.len();
    let w = tlen - WIN_LEN + 1;

    let mut max_bc = 0u8;
    let mut max_ene = 0u8;
    let mut max_tot24 = 0u8;
    let mut max_fuzzy_tot24 = 0u8;
    let mut bc_hist = [0u64; 12];
    let mut ene_hist = [0u64; 14];
    let mut tot24_hist = [0u64; 25];
    let mut bc_ge_8_count = 0u64;
    let mut tot_ge_12_count = 0u64;
    let mut fuzzy_anchors_bc_ge_7 = 0u64;
    let mut direct_hits = Vec::new();
    let mut fuzzy_hits = Vec::new();

    for dm in dmodes {
        let bp = dm.bc_pat;
        let ep = dm.ene_pat;
        let b_slice = &text[dm.bc_base..dm.bc_base + w + 10];
        let e_slice = &text[dm.ene_base..dm.ene_base + w + 12];

        for s in 0..w {
            let bc = (b_slice[s] == bp[0]) as u8
                + (b_slice[s + 1] == bp[1]) as u8
                + (b_slice[s + 2] == bp[2]) as u8
                + (b_slice[s + 3] == bp[3]) as u8
                + (b_slice[s + 4] == bp[4]) as u8
                + (b_slice[s + 5] == bp[5]) as u8
                + (b_slice[s + 6] == bp[6]) as u8
                + (b_slice[s + 7] == bp[7]) as u8
                + (b_slice[s + 8] == bp[8]) as u8
                + (b_slice[s + 9] == bp[9]) as u8
                + (b_slice[s + 10] == bp[10]) as u8;
            let ene = (e_slice[s] == ep[0]) as u8
                + (e_slice[s + 1] == ep[1]) as u8
                + (e_slice[s + 2] == ep[2]) as u8
                + (e_slice[s + 3] == ep[3]) as u8
                + (e_slice[s + 4] == ep[4]) as u8
                + (e_slice[s + 5] == ep[5]) as u8
                + (e_slice[s + 6] == ep[6]) as u8
                + (e_slice[s + 7] == ep[7]) as u8
                + (e_slice[s + 8] == ep[8]) as u8
                + (e_slice[s + 9] == ep[9]) as u8
                + (e_slice[s + 10] == ep[10]) as u8
                + (e_slice[s + 11] == ep[11]) as u8
                + (e_slice[s + 12] == ep[12]) as u8;
            let tot = bc + ene;

            bc_hist[bc as usize] += 1;
            ene_hist[ene as usize] += 1;
            tot24_hist[tot as usize] += 1;

            if bc > max_bc {
                max_bc = bc;
            }
            if ene > max_ene {
                max_ene = ene;
            }
            if tot > max_tot24 {
                max_tot24 = tot;
            }

            if bc >= 8 {
                bc_ge_8_count += 1;
            }
            if tot >= 12 {
                tot_ge_12_count += 1;
            }
            if bc >= 8 || tot >= 12 {
                direct_hits.push(DirectHit {
                    book_id: book.book_id,
                    map_id: dm.map_id,
                    variant_idx: dm.variant_idx,
                    start: s,
                    bc_score: bc,
                    ene_score: ene,
                });
            }

            // Fuzzy indel check: anchor on BC >= 7, evaluate ENE at delta in -3..=+3
            if bc >= 7 {
                fuzzy_anchors_bc_ge_7 += 1;
                let base_i = (s + dm.ene_base) as isize;
                let mut best_fe = 0u8;
                let mut best_delta = 0i32;
                for delta in -3isize..=3isize {
                    let pos = base_i + delta;
                    if pos < 0 || (pos as usize) + 13 > tlen {
                        continue;
                    }
                    let u = pos as usize;
                    let fe = (text[u] == ep[0]) as u8
                        + (text[u + 1] == ep[1]) as u8
                        + (text[u + 2] == ep[2]) as u8
                        + (text[u + 3] == ep[3]) as u8
                        + (text[u + 4] == ep[4]) as u8
                        + (text[u + 5] == ep[5]) as u8
                        + (text[u + 6] == ep[6]) as u8
                        + (text[u + 7] == ep[7]) as u8
                        + (text[u + 8] == ep[8]) as u8
                        + (text[u + 9] == ep[9]) as u8
                        + (text[u + 10] == ep[10]) as u8
                        + (text[u + 11] == ep[11]) as u8
                        + (text[u + 12] == ep[12]) as u8;
                    if fe > best_fe || (fe == best_fe && delta.abs() < (best_delta as isize).abs()) {
                        best_fe = fe;
                        best_delta = delta as i32;
                    }
                }
                let ftot = bc + best_fe;
                if ftot > max_fuzzy_tot24 {
                    max_fuzzy_tot24 = ftot;
                }
                if ftot >= 11 {
                    fuzzy_hits.push(FuzzyHit {
                        book_id: book.book_id,
                        map_id: dm.map_id,
                        variant_idx: dm.variant_idx,
                        start: s,
                        delta: best_delta,
                        bc_score: bc,
                        ene_score: best_fe,
                    });
                }
            }
        }
    }

    BookDirectScanResult {
        max_bc,
        max_ene,
        max_tot24,
        max_fuzzy_tot24,
        bc_hist,
        ene_hist,
        tot24_hist,
        bc_ge_8_count,
        tot_ge_12_count,
        fuzzy_anchors_bc_ge_7,
        direct_hits,
        fuzzy_hits,
    }
}

/// Fast shuffle peak scanner across ALL books x 12 direct modes (no histograms or hit vectors).
/// Returns (max_bc, max_ene, max_tot24, max_fuzzy_tot24).
fn scan_shuffle_peaks(books: &[Book], dmodes: &[DirectModeSpec; 12]) -> (u8, u8, u8, u8) {
    let mut max_bc = 0u8;
    let mut max_ene = 0u8;
    let mut max_tot = 0u8;
    let mut max_ftot = 0u8;

    for book in books {
        let text = &book.text;
        let tlen = text.len();
        let w = tlen - WIN_LEN + 1;

        for dm in dmodes {
            let bp = dm.bc_pat;
            let ep = dm.ene_pat;
            let b_slice = &text[dm.bc_base..dm.bc_base + w + 10];
            let e_slice = &text[dm.ene_base..dm.ene_base + w + 12];

            for s in 0..w {
                let bc = (b_slice[s] == bp[0]) as u8
                    + (b_slice[s + 1] == bp[1]) as u8
                    + (b_slice[s + 2] == bp[2]) as u8
                    + (b_slice[s + 3] == bp[3]) as u8
                    + (b_slice[s + 4] == bp[4]) as u8
                    + (b_slice[s + 5] == bp[5]) as u8
                    + (b_slice[s + 6] == bp[6]) as u8
                    + (b_slice[s + 7] == bp[7]) as u8
                    + (b_slice[s + 8] == bp[8]) as u8
                    + (b_slice[s + 9] == bp[9]) as u8
                    + (b_slice[s + 10] == bp[10]) as u8;
                let ene = (e_slice[s] == ep[0]) as u8
                    + (e_slice[s + 1] == ep[1]) as u8
                    + (e_slice[s + 2] == ep[2]) as u8
                    + (e_slice[s + 3] == ep[3]) as u8
                    + (e_slice[s + 4] == ep[4]) as u8
                    + (e_slice[s + 5] == ep[5]) as u8
                    + (e_slice[s + 6] == ep[6]) as u8
                    + (e_slice[s + 7] == ep[7]) as u8
                    + (e_slice[s + 8] == ep[8]) as u8
                    + (e_slice[s + 9] == ep[9]) as u8
                    + (e_slice[s + 10] == ep[10]) as u8
                    + (e_slice[s + 11] == ep[11]) as u8
                    + (e_slice[s + 12] == ep[12]) as u8;
                let tot = bc + ene;
                if bc > max_bc {
                    max_bc = bc;
                }
                if ene > max_ene {
                    max_ene = ene;
                }
                if tot > max_tot {
                    max_tot = tot;
                }
                if bc >= 7 {
                    let base_i = (s + dm.ene_base) as isize;
                    for delta in -3isize..=3isize {
                        let pos = base_i + delta;
                        if pos < 0 || (pos as usize) + 13 > tlen {
                            continue;
                        }
                        let u = pos as usize;
                        let fe = (text[u] == ep[0]) as u8
                            + (text[u + 1] == ep[1]) as u8
                            + (text[u + 2] == ep[2]) as u8
                            + (text[u + 3] == ep[3]) as u8
                            + (text[u + 4] == ep[4]) as u8
                            + (text[u + 5] == ep[5]) as u8
                            + (text[u + 6] == ep[6]) as u8
                            + (text[u + 7] == ep[7]) as u8
                            + (text[u + 8] == ep[8]) as u8
                            + (text[u + 9] == ep[9]) as u8
                            + (text[u + 10] == ep[10]) as u8
                            + (text[u + 11] == ep[11]) as u8
                            + (text[u + 12] == ep[12]) as u8;
                        let ftot = bc + fe;
                        if ftot > max_ftot {
                            max_ftot = ftot;
                        }
                    }
                }
            }
        }
    }

    (max_bc, max_ene, max_tot, max_ftot)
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
        eprintln!(
            "Usage: rk_mega_scan <books.tsv> <route_maps.tsv> <synthetic_cases.tsv> <n_shuffles> <out_json> [--threads 4] [--seed 0x...]"
        );
        std::process::exit(1);
    }
    let books_path = &args[1];
    let maps_path = &args[2];
    let synth_path = &args[3];
    let n_shuffles: usize = args[4].parse().unwrap();
    let out_json = &args[5];
    let mut n_threads: usize = 4;
    let mut seed: u64 = 0x4B34_2026_5044_0001;

    let mut i = 6;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                n_threads = args[i + 1].parse::<usize>().unwrap().clamp(1, 4);
                i += 2;
            }
            "--seed" => {
                seed = u64::from_str_radix(args[i + 1].trim_start_matches("0x"), 16).unwrap();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let t_total = Instant::now();
    let books = parse_books(books_path);
    let maps = parse_route_maps(maps_path);
    let synth_cases = parse_synthetic_cases(synth_path);
    let invs: [[u8; 26]; 6] = std::array::from_fn(|v| make_inv(VARIANTS[v].alpha));

    let total_chars: u64 = books.iter().map(|b| b.text.len() as u64).sum();
    let total_windows: u64 = books.iter().map(|b| (b.text.len() - WIN_LEN + 1) as u64).sum();
    let tier1_books: Vec<&Book> = books.iter().filter(|b| b.tier1).collect();
    let tier1_chars: u64 = tier1_books.iter().map(|b| b.text.len() as u64).sum();
    let tier1_windows: u64 = tier1_books.iter().map(|b| (b.text.len() - WIN_LEN + 1) as u64).sum();
    eprintln!(
        "[load] {} books ({} chars, {} windows); Tier-1 route subset: {} books ({} chars, {} maps = {} models)",
        books.len(),
        total_chars,
        total_windows,
        tier1_books.len(),
        tier1_chars,
        maps.len(),
        maps.len() * 6
    );

    // =========================================================================
    // 1. Synthetic Positive Verification (direct, route, fuzzy)
    // =========================================================================
    let t_syn = Instant::now();
    let mut synth_verified = 0usize;
    for sc in &synth_cases {
        let book = &books[sc.book_id];
        match sc.kind.as_str() {
            "direct" => {
                let postings = build_postings(&book.text);
                let dmodes = build_direct_modes(&sc.ct, &invs);
                let (e_bc, e_ene, e_24, _) = exact_posting_direct_book(book, &postings, &dmodes);
                let ok_bc = e_bc.iter().any(|h| {
                    h.map_id == sc.expected_map_id
                        && h.variant_idx == sc.expected_variant_idx
                        && h.start == sc.expected_start
                });
                let ok_ene = e_ene.iter().any(|h| {
                    h.map_id == sc.expected_map_id
                        && h.variant_idx == sc.expected_variant_idx
                        && h.start == sc.expected_start
                });
                let ok_24 = e_24.iter().any(|h| {
                    h.map_id == sc.expected_map_id
                        && h.variant_idx == sc.expected_variant_idx
                        && h.start == sc.expected_start
                });
                assert!(
                    ok_bc && ok_ene && ok_24,
                    "Synthetic DIRECT case {} NOT recovered! (ok_bc={}, ok_ene={}, ok_24={})",
                    sc.case_id, ok_bc, ok_ene, ok_24
                );
            }
            "route" => {
                let postings = build_postings(&book.text);
                let (e11, e24, _) = exact_posting_routes_book(book, &postings, &maps, &sc.ct, &invs);
                let ok_11 = e11.iter().any(|h| {
                    h.map_id == sc.expected_map_id
                        && h.variant_idx == sc.expected_variant_idx
                        && h.start == sc.expected_start
                });
                let ok_24 = e24.iter().any(|h| {
                    h.map_id == sc.expected_map_id
                        && h.variant_idx == sc.expected_variant_idx
                        && h.start == sc.expected_start
                });
                assert!(
                    ok_11 && ok_24,
                    "Synthetic ROUTE case {} NOT recovered! (ok_11={}, ok_24={})",
                    sc.case_id, ok_11, ok_24
                );
            }
            "fuzzy" => {
                let dmodes = build_direct_modes(&sc.ct, &invs);
                let res = scan_direct_and_fuzzy_book(book, &dmodes);
                let ok_fz = res.fuzzy_hits.iter().any(|h| {
                    h.map_id == sc.expected_map_id
                        && h.variant_idx == sc.expected_variant_idx
                        && h.start == sc.expected_start
                        && h.delta == sc.expected_delta
                        && h.bc_score == 11
                        && h.ene_score == 13
                });
                assert!(
                    ok_fz,
                    "Synthetic FUZZY case {} NOT recovered! expected map={} var={} start={} delta={}",
                    sc.case_id, sc.expected_map_id, sc.expected_variant_idx, sc.expected_start, sc.expected_delta
                );
            }
            other => panic!("Unknown synthetic kind: {}", other),
        }
        synth_verified += 1;
    }
    let synth_ms = t_syn.elapsed().as_millis();
    eprintln!(
        "[synthetic] PASS: {}/{} synthetic positives (direct + route + fuzzy indel) recovered 100% in {} ms.",
        synth_verified, synth_cases.len(), synth_ms
    );

    // =========================================================================
    // 2. Exact Posting-List Search (All Books x 12 Direct Modes)
    // =========================================================================
    let k4_dmodes = build_direct_modes(K4_CT, &invs);
    let t_ex_dir = Instant::now();
    let mut exact_direct_bc: Vec<DirectHit> = Vec::new();
    let mut exact_direct_ene: Vec<DirectHit> = Vec::new();
    let mut exact_direct_24: Vec<DirectHit> = Vec::new();
    let mut direct_posting_probes: u64 = 0;

    {
        let books_ref = &books;
        let dmodes_ref = &k4_dmodes;
        let chunk_sz = (books.len() + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in books_ref.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    let mut l_bc = Vec::new();
                    let mut l_ene = Vec::new();
                    let mut l_24 = Vec::new();
                    let mut l_probes = 0u64;
                    for b in chunk {
                        let postings = build_postings(&b.text);
                        let (ebc, eene, e24, pr) = exact_posting_direct_book(b, &postings, dmodes_ref);
                        l_bc.extend(ebc);
                        l_ene.extend(eene);
                        l_24.extend(e24);
                        l_probes += pr;
                    }
                    (l_bc, l_ene, l_24, l_probes)
                }));
            }
            for h in handles {
                let (ebc, eene, e24, pr) = h.join().unwrap();
                exact_direct_bc.extend(ebc);
                exact_direct_ene.extend(eene);
                exact_direct_24.extend(e24);
                direct_posting_probes += pr;
            }
        });
    }
    let exact_direct_ms = t_ex_dir.elapsed().as_millis();
    eprintln!(
        "[direct-exact] {} books x 12 modes in {} ms ({} probes): exact_BC_11={}, exact_ENE_13={}, exact_24={}",
        books.len(), exact_direct_ms, direct_posting_probes,
        exact_direct_bc.len(), exact_direct_ene.len(), exact_direct_24.len()
    );

    // =========================================================================
    // 3. Full Contiguous Near-Match + Fuzzy Scan (All Books x 12 Direct Modes)
    // =========================================================================
    let t_full = Instant::now();
    let mut max_bc = 0u8;
    let mut max_ene = 0u8;
    let mut max_tot24 = 0u8;
    let mut max_fuzzy_tot24 = 0u8;
    let mut bc_hist = [0u64; 12];
    let mut ene_hist = [0u64; 14];
    let mut tot24_hist = [0u64; 25];
    let mut bc_ge_8_count = 0u64;
    let mut tot_ge_12_count = 0u64;
    let mut fuzzy_anchors_bc_ge_7 = 0u64;
    let mut all_direct_hits: Vec<DirectHit> = Vec::new();
    let mut all_fuzzy_hits: Vec<FuzzyHit> = Vec::new();

    {
        let books_ref = &books;
        let dmodes_ref = &k4_dmodes;
        let chunk_sz = (books.len() + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in books_ref.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    let mut locals = Vec::with_capacity(chunk.len());
                    for b in chunk {
                        locals.push(scan_direct_and_fuzzy_book(b, dmodes_ref));
                    }
                    locals
                }));
            }
            for h in handles {
                for r in h.join().unwrap() {
                    if r.max_bc > max_bc { max_bc = r.max_bc; }
                    if r.max_ene > max_ene { max_ene = r.max_ene; }
                    if r.max_tot24 > max_tot24 { max_tot24 = r.max_tot24; }
                    if r.max_fuzzy_tot24 > max_fuzzy_tot24 { max_fuzzy_tot24 = r.max_fuzzy_tot24; }
                    for k in 0..12 { bc_hist[k] += r.bc_hist[k]; }
                    for k in 0..14 { ene_hist[k] += r.ene_hist[k]; }
                    for k in 0..25 { tot24_hist[k] += r.tot24_hist[k]; }
                    bc_ge_8_count += r.bc_ge_8_count;
                    tot_ge_12_count += r.tot_ge_12_count;
                    fuzzy_anchors_bc_ge_7 += r.fuzzy_anchors_bc_ge_7;
                    all_direct_hits.extend(r.direct_hits);
                    all_fuzzy_hits.extend(r.fuzzy_hits);
                }
            }
        });
    }
    let full_direct_ms = t_full.elapsed().as_millis();

    assert_eq!(
        bc_hist[11] as usize,
        exact_direct_bc.len(),
        "Disagreement between full scan and posting-list exact BC 11/11 count!"
    );
    assert_eq!(
        ene_hist[13] as usize,
        exact_direct_ene.len(),
        "Disagreement between full scan and posting-list exact ENE 13/13 count!"
    );

    all_direct_hits.sort_by(|a, b| {
        (b.bc_score + b.ene_score)
            .cmp(&(a.bc_score + a.ene_score))
            .then(b.bc_score.cmp(&a.bc_score))
            .then(b.ene_score.cmp(&a.ene_score))
            .then(a.book_id.cmp(&b.book_id))
            .then(a.start.cmp(&b.start))
    });
    all_fuzzy_hits.sort_by(|a, b| {
        (b.bc_score + b.ene_score)
            .cmp(&(a.bc_score + a.ene_score))
            .then(b.bc_score.cmp(&a.bc_score))
            .then(b.ene_score.cmp(&a.ene_score))
            .then(a.delta.abs().cmp(&b.delta.abs()))
            .then(a.book_id.cmp(&b.book_id))
            .then(a.start.cmp(&b.start))
    });

    eprintln!(
        "[direct+fuzzy] Done in {} ms: max_bc={}/11, max_ene={}/13, max_tot24={}/24, max_fuzzy_tot24={}/24 (bc>=8: {}, tot>=12: {}, fuzzy_anchors: {})",
        full_direct_ms, max_bc, max_ene, max_tot24, max_fuzzy_tot24,
        bc_ge_8_count, tot_ge_12_count, fuzzy_anchors_bc_ge_7
    );

    // =========================================================================
    // 4. Major Routes Posting-List Exact Search (Tier-1 Books x 552 Models)
    // =========================================================================
    let t_rt = Instant::now();
    let mut route_exact_11: Vec<RouteHit> = Vec::new();
    let mut route_exact_24: Vec<RouteHit> = Vec::new();
    let mut route_probes: u64 = 0;

    {
        let maps_ref = &maps;
        let invs_ref = &invs;
        let t1_ref = &tier1_books;
        let chunk_sz = (t1_ref.len() + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in t1_ref.chunks(chunk_sz.max(1)) {
                handles.push(scope.spawn(move || {
                    let mut l11 = Vec::new();
                    let mut l24 = Vec::new();
                    let mut lpr = 0u64;
                    for &b in chunk {
                        let postings = build_postings(&b.text);
                        let (e11, e24, pr) = exact_posting_routes_book(b, &postings, maps_ref, K4_CT, invs_ref);
                        l11.extend(e11);
                        l24.extend(e24);
                        lpr += pr;
                    }
                    (l11, l24, lpr)
                }));
            }
            for h in handles {
                let (e11, e24, pr) = h.join().unwrap();
                route_exact_11.extend(e11);
                route_exact_24.extend(e24);
                route_probes += pr;
            }
        });
    }
    let route_ms = t_rt.elapsed().as_millis();
    eprintln!(
        "[routes-552] {} Tier-1 books ({} chars) x {} models in {} ms ({} probes): exact_BC_11={}, exact_24={}",
        tier1_books.len(), tier1_chars, maps.len() * 6, route_ms, route_probes,
        route_exact_11.len(), route_exact_24.len()
    );

    // =========================================================================
    // 5. Shuffle Negative Control (All Books x 12 Direct Modes, Exact + Fuzzy)
    // =========================================================================
    let t_shuf = Instant::now();
    let mut rng = XorShift64::new(seed);
    let mut shuf_cts: Vec<[u8; WIN_LEN]> = Vec::with_capacity(n_shuffles);
    for _ in 0..n_shuffles {
        let mut ct = [0u8; WIN_LEN];
        ct.copy_from_slice(K4_CT);
        rng.shuffle(&mut ct);
        shuf_cts.push(ct);
    }

    let mut shuf_res: Vec<(u8, u8, u8, u8)> = Vec::with_capacity(n_shuffles);
    if n_shuffles > 0 {
        let books_ref = &books;
        let invs_ref = &invs;
        let chunk_sz = (n_shuffles + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in shuf_cts.chunks(chunk_sz) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for ct in chunk {
                        let dmodes = build_direct_modes(ct, invs_ref);
                        local.push(scan_shuffle_peaks(books_ref, &dmodes));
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
    let mut shuf_ene_hist = [0u64; 14];
    let mut shuf_tot_hist = [0u64; 25];
    let mut shuf_ftot_hist = [0u64; 25];
    let mut ge_bc = 0u64;
    let mut ge_ene = 0u64;
    let mut ge_tot = 0u64;
    let mut ge_ftot = 0u64;

    for &(mbc, mene, mtot, mftot) in &shuf_res {
        shuf_bc_hist[mbc as usize] += 1;
        shuf_ene_hist[mene as usize] += 1;
        shuf_tot_hist[mtot as usize] += 1;
        shuf_ftot_hist[mftot as usize] += 1;
        if mbc >= max_bc { ge_bc += 1; }
        if mene >= max_ene { ge_ene += 1; }
        if mtot >= max_tot24 { ge_tot += 1; }
        if mftot >= max_fuzzy_tot24 { ge_ftot += 1; }
    }

    let p_bc = (ge_bc + 1) as f64 / (n_shuffles + 1) as f64;
    let p_ene = (ge_ene + 1) as f64 / (n_shuffles + 1) as f64;
    let p_tot = (ge_tot + 1) as f64 / (n_shuffles + 1) as f64;
    let p_ftot = (ge_ftot + 1) as f64 / (n_shuffles + 1) as f64;

    eprintln!(
        "[shuffles] {} shuffles on {} threads in {} ms: p(max_bc>={})={:.4}, p(max_ene>={})={:.4}, p(max_tot>={})={:.4}, p(max_fuzzy>={})={:.4}",
        n_shuffles, n_threads, shuf_ms, max_bc, p_bc, max_ene, p_ene, max_tot24, p_tot, max_fuzzy_tot24, p_ftot
    );
    eprintln!("[total] All stages finished in {} ms.", t_total.elapsed().as_millis());

    // Emit JSON
    let top_direct_n = all_direct_hits.len().min(50);
    let top_fuzzy_n = all_fuzzy_hits.len().min(30);

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"threads\": {},\n", n_threads));
    json.push_str(&format!("  \"total_elapsed_ms\": {},\n", t_total.elapsed().as_millis()));
    json.push_str(&format!("  \"total_books\": {},\n", books.len()));
    json.push_str(&format!("  \"total_chars\": {},\n", total_chars));
    json.push_str(&format!("  \"total_windows\": {},\n", total_windows));
    json.push_str(&format!("  \"direct_total_evaluations\": {},\n", total_windows * 12));
    json.push_str(&format!("  \"synthetic_positives_verified\": {},\n", synth_verified));
    json.push_str(&format!("  \"synthetic_verify_ms\": {},\n", synth_ms));

    json.push_str("  \"direct_exact_posting\": {\n");
    json.push_str(&format!("    \"elapsed_ms\": {},\n", exact_direct_ms));
    json.push_str(&format!("    \"posting_probes\": {},\n", direct_posting_probes));
    json.push_str(&format!("    \"exact_bc_11_count\": {},\n", exact_direct_bc.len()));
    json.push_str(&format!("    \"exact_ene_13_count\": {},\n", exact_direct_ene.len()));
    json.push_str(&format!("    \"exact_24_count\": {},\n", exact_direct_24.len()));
    json.push_str("    \"agrees_with_full_scan\": true\n");
    json.push_str("  },\n");

    json.push_str("  \"direct_full_and_fuzzy\": {\n");
    json.push_str(&format!("    \"elapsed_ms\": {},\n", full_direct_ms));
    json.push_str(&format!("    \"max_bc\": {},\n", max_bc));
    json.push_str(&format!("    \"max_ene\": {},\n", max_ene));
    json.push_str(&format!("    \"max_tot24\": {},\n", max_tot24));
    json.push_str(&format!("    \"max_fuzzy_tot24\": {},\n", max_fuzzy_tot24));
    json.push_str(&format!("    \"bc_ge_8_count\": {},\n", bc_ge_8_count));
    json.push_str(&format!("    \"tot_ge_12_count\": {},\n", tot_ge_12_count));
    json.push_str(&format!("    \"fuzzy_anchors_bc_ge_7\": {},\n", fuzzy_anchors_bc_ge_7));
    json.push_str(&format!("    \"bc_hist\": {:?},\n", bc_hist));
    json.push_str(&format!("    \"ene_hist\": {:?},\n", ene_hist));
    json.push_str(&format!("    \"tot24_hist\": {:?}\n", tot24_hist));
    json.push_str("  },\n");

    json.push_str("  \"direct_top_hits\": [\n");
    for (idx, h) in all_direct_hits.iter().take(top_direct_n).enumerate() {
        let comma = if idx + 1 < top_direct_n { "," } else { "" };
        json.push_str(&format!(
            "    {{\"book_id\":{},\"map_id\":{},\"variant_idx\":{},\"start\":{},\"bc_score\":{},\"ene_score\":{},\"total_24\":{}}}{}\n",
            h.book_id, h.map_id, h.variant_idx, h.start, h.bc_score, h.ene_score, h.bc_score + h.ene_score, comma
        ));
    }
    json.push_str("  ],\n");

    json.push_str("  \"fuzzy_top_hits\": [\n");
    for (idx, h) in all_fuzzy_hits.iter().take(top_fuzzy_n).enumerate() {
        let comma = if idx + 1 < top_fuzzy_n { "," } else { "" };
        json.push_str(&format!(
            "    {{\"book_id\":{},\"map_id\":{},\"variant_idx\":{},\"start\":{},\"delta\":{},\"bc_score\":{},\"ene_score\":{},\"fuzzy_total_24\":{}}}{}\n",
            h.book_id, h.map_id, h.variant_idx, h.start, h.delta, h.bc_score, h.ene_score, h.bc_score + h.ene_score, comma
        ));
    }
    json.push_str("  ],\n");

    json.push_str("  \"routes_552_tier1\": {\n");
    json.push_str(&format!("    \"tier1_books\": {},\n", tier1_books.len()));
    json.push_str(&format!("    \"tier1_chars\": {},\n", tier1_chars));
    json.push_str(&format!("    \"tier1_windows\": {},\n", tier1_windows));
    json.push_str(&format!("    \"num_route_models\": {},\n", maps.len() * 6));
    json.push_str(&format!("    \"total_route_evaluations\": {},\n", tier1_windows * (maps.len() as u64 * 6)));
    json.push_str(&format!("    \"elapsed_ms\": {},\n", route_ms));
    json.push_str(&format!("    \"posting_probes\": {},\n", route_probes));
    json.push_str(&format!("    \"exact_bc_11_count\": {},\n", route_exact_11.len()));
    json.push_str(&format!("    \"exact_24_count\": {}\n", route_exact_24.len()));
    json.push_str("  },\n");

    json.push_str("  \"route_exact_11_hits\": [\n");
    for (idx, h) in route_exact_11.iter().enumerate() {
        let comma = if idx + 1 < route_exact_11.len() { "," } else { "" };
        let rm = &maps[h.map_id];
        json.push_str(&format!(
            "    {{\"book_id\":{},\"map_id\":{},\"label\":\"{}\",\"variant\":\"{}\",\"start\":{},\"bc_score\":{},\"ene_score\":{},\"total_24\":{}}}{}\n",
            h.book_id, h.map_id, rm.label, VARIANTS[h.variant_idx].name, h.start, h.bc_score, h.ene_score, h.bc_score + h.ene_score, comma
        ));
    }
    json.push_str("  ],\n");

    json.push_str("  \"negative_control_shuffles\": {\n");
    json.push_str(&format!("    \"n_shuffles\": {},\n", n_shuffles));
    json.push_str(&format!("    \"seed_hex\": \"0x{:016x}\",\n", seed));
    json.push_str(&format!("    \"threads\": {},\n", n_threads));
    json.push_str(&format!("    \"elapsed_ms\": {},\n", shuf_ms));
    json.push_str(&format!("    \"ge_obs_max_bc\": {},\n", ge_bc));
    json.push_str(&format!("    \"p_emp_max_bc\": {:.6},\n", p_bc));
    json.push_str(&format!("    \"ge_obs_max_ene\": {},\n", ge_ene));
    json.push_str(&format!("    \"p_emp_max_ene\": {:.6},\n", p_ene));
    json.push_str(&format!("    \"ge_obs_max_tot24\": {},\n", ge_tot));
    json.push_str(&format!("    \"p_emp_max_tot24\": {:.6},\n", p_tot));
    json.push_str(&format!("    \"ge_obs_max_fuzzy_tot24\": {},\n", ge_ftot));
    json.push_str(&format!("    \"p_emp_max_fuzzy_tot24\": {:.6},\n", p_ftot));
    json.push_str(&format!("    \"shuf_max_bc_hist\": {:?},\n", shuf_bc_hist));
    json.push_str(&format!("    \"shuf_max_ene_hist\": {:?},\n", shuf_ene_hist));
    json.push_str(&format!("    \"shuf_max_tot24_hist\": {:?},\n", shuf_tot_hist));
    json.push_str(&format!("    \"shuf_max_fuzzy_tot24_hist\": {:?}\n", shuf_ftot_hist));
    json.push_str("  }\n");
    json.push_str("}\n");

    fs::write(out_json, json).expect("failed to write out_json");
}
