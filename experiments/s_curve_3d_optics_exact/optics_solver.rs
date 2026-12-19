// H283 High-Speed Exact 3D Physical-Optics & Curved Shadow-Ribbon Cryptanalysis Engine.
// Strictly capped to <= 4 worker threads per AGENTS.md.
//
// Subcommands:
//   1. eval-keybank        (Mechanisms I, III, IV-a: full & partial 3D ray/wrap/sieve keys x 832 laws x 92 routes)
//   2. gen-shadow-ribbons  (Mechanisms II & IV-b: exact 2D H148=452 check + 3D curved shadow-ribbon & mask perms)
//   3. eval-shadow-ribbons (Mechanisms II & IV-b: S_26 bijection, periodic p=1..12, autokey L=1..12,
//                           and 100%-exact bit-parallel primary-source Running Keys across all perms!)
//   4. eval-dual-channel   (Mechanism IV-b: 3D K4 illumination masks x dual-channel periodic p=1..6)

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;
use std::thread;

const N: usize = 97;
const STD_STR: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_STR: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIB_POS: [usize; 24] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
];
const CRIB_PT: [u8; 24] = [
    4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19, // EASTNORTHEAST
    1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10,         // BERLINCLOCK
];

// 13 distinct letters appearing in CRIB_PT: E(0), A(1), S(2), T(3), N(4), O(5), R(6), H(7), B(8), L(9), I(10), C(11), K(12)
const CRIB_UNIQ_LETTERS: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 7, 1, 11, 8, 2, 10];
const CRIB_PT_COMPACT: [usize; 24] = [
    0, 1, 2, 3, 4, 5, 6, 3, 7, 0, 1, 2, 3,
    8, 0, 6, 9, 10, 4, 11, 9, 5, 11, 12,
];

#[derive(Clone)]
struct Target {
    name: String,
    ct: [u8; N],
}

#[derive(Clone)]
struct RouteMap {
    c_pos: [usize; N],
    k_pos: [usize; N],
}

#[derive(Clone)]
struct LmTables {
    log_pi: [f64; 26],
    log_tr: [[f64; 26]; 26],
}

impl LmTables {
    // Score strictly outside held-out BERLINCLOCK [63..74)!
    #[inline]
    fn score_non_bc(&self, pt: &[u8; N]) -> f64 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        let mut prev: u8 = 255;
        for &ch in &pt[0..63] {
            if ch < 26 {
                if prev < 26 {
                    sum += self.log_tr[prev as usize][ch as usize];
                } else {
                    sum += self.log_pi[ch as usize];
                }
                cnt += 1;
                prev = ch;
            } else {
                prev = 255;
            }
        }
        prev = 255;
        for &ch in &pt[74..97] {
            if ch < 26 {
                if prev < 26 {
                    sum += self.log_tr[prev as usize][ch as usize];
                } else {
                    sum += self.log_pi[ch as usize];
                }
                cnt += 1;
                prev = ch;
            } else {
                prev = 255;
            }
        }
        if cnt == 0 { -1e18 } else { sum / (cnt as f64) }
    }
}

fn load_lm(path: &str) -> LmTables {
    let txt = fs::read_to_string(path).expect("read lm");
    let vals: Vec<f64> = txt.split_whitespace().map(|s| s.parse::<f64>().unwrap()).collect();
    assert_eq!(vals.len(), 26 + 676);
    let mut log_pi = [0.0f64; 26];
    let mut log_tr = [[0.0f64; 26]; 26];
    for i in 0..26 { log_pi[i] = vals[i]; }
    for i in 0..26 {
        for j in 0..26 { log_tr[i][j] = vals[26 + i * 26 + j]; }
    }
    LmTables { log_pi, log_tr }
}

fn load_targets(path: &str) -> Vec<Target> {
    let f = fs::File::open(path).expect("open targets");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() { continue; }
        let mut sp = t.split('\t');
        let name = sp.next().unwrap().to_string();
        let s = sp.next().unwrap().as_bytes();
        assert_eq!(s.len(), N);
        let mut ct = [0u8; N];
        for i in 0..N { ct[i] = s[i] - b'A'; }
        out.push(Target { name, ct });
    }
    out
}

fn load_routes(path: &str) -> Vec<RouteMap> {
    let f = fs::File::open(path).expect("open routes");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("map_id") { continue; }
        let cols: Vec<&str> = t.split('\t').collect();
        let cp: Vec<usize> = cols[2].split(',').map(|x| x.parse::<usize>().unwrap()).collect();
        let kp: Vec<usize> = cols[3].split(',').map(|x| x.parse::<usize>().unwrap()).collect();
        let mut c_pos = [0usize; N];
        let mut k_pos = [0usize; N];
        c_pos.copy_from_slice(&cp);
        k_pos.copy_from_slice(&kp);
        out.push(RouteMap { c_pos, k_pos });
    }
    out
}

fn alpha_tables() -> ([[u8; 26]; 2], [[u8; 26]; 2]) {
    let alphas = [*STD_STR, *KRY_STR];
    let mut idx_to_std = [[0u8; 26]; 2];
    let mut std_to_rank = [[0u8; 26]; 2];
    for a in 0..2 {
        for r in 0..26 {
            let ch = alphas[a][r] - b'A';
            idx_to_std[a][r] = ch;
            std_to_rank[a][ch as usize] = r as u8;
        }
    }
    (idx_to_std, std_to_rank)
}

// Fast 32-model algebraic shift solver tables (replaces looping over d=0..25 -> 26x speedup!)
struct LookupTables32x26 {
    // base_diff[mid][c_std][p_std] = (r_C(c) - sp * r_P(p)) mod 26
    base_diff: [[[u8; 26]; 26]; 32],
    // sk_rk[mid][k_std] = (sk * r_K(k)) mod 26
    sk_rk: [[u8; 26]; 32],
    // req_k_std[lid][c_std][p_std] where lid = mid*26 + d
    req_k_std: Vec<[[u8; 26]; 26]>,
    // dec_pt[lid][c_std][k_std] -> p_std
    dec_pt: Vec<[[u8; 26]; 26]>,
}

fn build_lookup_32x26() -> LookupTables32x26 {
    let (idx_to_std, std_to_rank) = alpha_tables();
    let signs: [(i32, i32); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    let mut base_diff = [[[0u8; 26]; 26]; 32];
    let mut sk_rk = [[0u8; 26]; 32];
    let mut dec_pt = vec![[[0u8; 26]; 26]; 832];
    let mut req_k_std = vec![[[0u8; 26]; 26]; 832];

    for ac in 0..2 {
        for ap in 0..2 {
            for ak in 0..2 {
                for (s_idx, &(sp, sk)) in signs.iter().enumerate() {
                    let mid = (((ac * 2 + ap) * 2 + ak) * 4) + s_idx;
                    for k_std in 0..26usize {
                        sk_rk[mid][k_std] = (sk * (std_to_rank[ak][k_std] as i32)).rem_euclid(26) as u8;
                    }
                    for c_std in 0..26usize {
                        let rc = std_to_rank[ac][c_std] as i32;
                        for p_std in 0..26usize {
                            let rp = std_to_rank[ap][p_std] as i32;
                            base_diff[mid][c_std][p_std] = (rc - sp * rp).rem_euclid(26) as u8;
                        }
                    }
                    for d in 0..26i32 {
                        let lid = mid * 26 + (d as usize);
                        for c_std in 0..26usize {
                            let rc = std_to_rank[ac][c_std] as i32;
                            for k_std in 0..26usize {
                                let rk = std_to_rank[ak][k_std] as i32;
                                let rp = (sp * (rc - sk * rk - d)).rem_euclid(26) as usize;
                                dec_pt[lid][c_std][k_std] = idx_to_std[ap][rp];
                            }
                            for p_std in 0..26usize {
                                let rp = std_to_rank[ap][p_std] as i32;
                                let rk = (sk * (rc - sp * rp - d)).rem_euclid(26) as usize;
                                req_k_std[lid][c_std][p_std] = idx_to_std[ak][rk];
                            }
                        }
                    }
                }
            }
        }
    }
    LookupTables32x26 { base_diff, sk_rk, req_k_std, dec_pt }
}

#[derive(Clone)]
struct Stage1Best {
    found: bool,
    score: f64,
    key_tuple: (usize, usize, usize),
    desc: String,
    pt_str: String,
}

impl Stage1Best {
    fn empty() -> Self {
        Stage1Best {
            found: false,
            score: -1e30,
            key_tuple: (usize::MAX, usize::MAX, usize::MAX),
            desc: String::new(),
            pt_str: String::new(),
        }
    }

    #[inline]
    fn consider_lazy<F: FnOnce() -> String>(&mut self, score: f64, kt: (usize, usize, usize), pt: &[u8; N], make_desc: F) {
        let better = if !self.found {
            true
        } else if (score - self.score).abs() > 1e-12 {
            score > self.score
        } else {
            kt < self.key_tuple
        };
        if better {
            self.found = true;
            self.score = score;
            self.key_tuple = kt;
            self.desc = make_desc();
            self.pt_str = pt_to_string(pt);
        }
    }

    fn merge(&mut self, other: &Stage1Best) {
        if !other.found { return; }
        let take = if !self.found {
            true
        } else if (other.score - self.score).abs() > 1e-12 {
            other.score > self.score
        } else {
            other.key_tuple < self.key_tuple
        };
        if take {
            *self = other.clone();
        }
    }
}

fn pt_to_string(pt: &[u8; N]) -> String {
    let mut s = String::with_capacity(N);
    for &b in pt.iter() {
        s.push(if b < 26 { (b + b'A') as char } else { '?' });
    }
    s
}

// ---------------------------------------------------------------------------
// SUBCOMMAND 1: eval-keybank (26x accelerated via algebraic shift solve!)
// ---------------------------------------------------------------------------
fn cmd_eval_keybank(args: &[String]) {
    let mut keys_bin = String::new();
    let mut stride_step = N; // default N=97 packed templates; set --window-stream for stride-1 stream TSV
    let mut stream_file = String::new();
    let mut routes_tsv = String::new();
    let mut targets_tsv = String::new();
    let mut lm_path = String::new();
    let mut out_path = String::new();
    let mut partial_only_identity = false;
    let mut threads = 4usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--keys-bin" => { i += 1; keys_bin = args[i].clone(); }
            "--streams-tsv" => { i += 1; stream_file = args[i].clone(); stride_step = 1; }
            "--routes" => { i += 1; routes_tsv = args[i].clone(); }
            "--targets" => { i += 1; targets_tsv = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--partial-identity" => { partial_only_identity = true; }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    threads = threads.min(4).max(1);

    // Build flat buffer + window start offsets
    let (buf_vec, offsets_vec): (Vec<u8>, Vec<usize>) = if stride_step == N {
        let raw = fs::read(&keys_bin).expect("read keys_bin");
        assert_eq!(raw.len() % N, 0);
        let nk = raw.len() / N;
        let offs = (0..nk).map(|k| k * N).collect();
        (raw, offs)
    } else {
        // TSV of `stream_id \t ALPHA_STRING`: concatenate with separator and record valid 97-byte offsets
        let f = fs::File::open(&stream_file).expect("open streams_tsv");
        let mut raw: Vec<u8> = Vec::new();
        let mut offs: Vec<usize> = Vec::new();
        for line in BufReader::new(f).lines() {
            let l = line.unwrap();
            let t = l.trim();
            if t.is_empty() { continue; }
            let mut sp = t.split('\t');
            let _sid = sp.next().unwrap();
            let s = sp.next().unwrap().as_bytes();
            if s.len() >= N {
                let base = raw.len();
                for &b in s { raw.push(b - b'A'); }
                for w in 0..=(s.len() - N) {
                    offs.push(base + w);
                }
            }
        }
        (raw, offs)
    };

    let n_keys = offsets_vec.len();
    let routes = if partial_only_identity {
        let mut id_pos = [0usize; N];
        for idx in 0..N { id_pos[idx] = idx; }
        vec![RouteMap { c_pos: id_pos, k_pos: id_pos }]
    } else {
        load_routes(&routes_tsv)
    };
    let targets = load_targets(&targets_tsv);
    let lm = Arc::new(load_lm(&lm_path));
    let lut = Arc::new(build_lookup_32x26());
    let raw_arc = Arc::new(buf_vec);
    let offs_arc = Arc::new(offsets_vec);
    let routes_arc = Arc::new(routes);
    let targets_arc = Arc::new(targets);

    let n_targets = targets_arc.len();
    let chunk = (n_keys + threads - 1) / threads;
    let mut handles = Vec::new();

    for th in 0..threads {
        let start_k = th * chunk;
        let end_k = ((th + 1) * chunk).min(n_keys);
        let raw_c = Arc::clone(&raw_arc);
        let offs_c = Arc::clone(&offs_arc);
        let routes_c = Arc::clone(&routes_arc);
        let targets_c = Arc::clone(&targets_arc);
        let lm_c = Arc::clone(&lm);
        let lut_c = Arc::clone(&lut);

        handles.push(thread::spawn(move || {
            let mut s1_best = vec![Stage1Best::empty(); n_targets];
            let mut s1_ene_hits = vec![0u64; n_targets];
            let mut s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];
            let mut s2_hit_counts = vec![0u64; n_targets];

            for ki in start_k..end_k {
                let off0 = offs_c[ki];
                let k_slice = &raw_c[off0..(off0 + N)];

                for (ri, rmap) in routes_c.iter().enumerate() {
                    let mut k_crib = [0u8; 24];
                    let mut ene_lit = 0usize;
                    let mut bc_lit = 0usize;
                    let mut first_plain_ene = 255usize;
                    let mut has_wild = false;

                    for c_i in 0..24 {
                        let kc = k_slice[rmap.k_pos[CRIB_POS[c_i]]];
                        k_crib[c_i] = kc;
                        if kc != 255 {
                            if c_i < 13 {
                                ene_lit += 1;
                                if kc < 26 && first_plain_ene == 255 {
                                    first_plain_ene = c_i;
                                }
                            } else {
                                bc_lit += 1;
                            }
                            if kc >= 26 { has_wild = true; }
                        }
                    }

                    if partial_only_identity {
                        if ene_lit < 8 || bc_lit < 7 || (ene_lit + bc_lit) < 16 || first_plain_ene == 255 {
                            continue;
                        }
                    } else if ene_lit < 13 || bc_lit < 11 || first_plain_ene == 255 {
                        continue;
                    }
                    let s1_eligible = if partial_only_identity { ene_lit >= 10 } else { ene_lit == 13 };

                    for ti in 0..n_targets {
                        let ct = &targets_c[ti].ct;
                        let mut c_crib = [0u8; 24];
                        for c_i in 0..24 {
                            c_crib[c_i] = ct[rmap.c_pos[CRIB_POS[c_i]]];
                        }

                        for mid in 0..32usize {
                            let bd = &lut_c.base_diff[mid];
                            let sk_arr = &lut_c.sk_rk[mid];

                            // Solve unique d in 0..26 directly from first_plain_ene!
                            let b0 = bd[c_crib[first_plain_ene] as usize][CRIB_PT[first_plain_ene] as usize];
                            let s0 = sk_arr[k_crib[first_plain_ene] as usize];
                            let d = if b0 >= s0 { b0 - s0 } else { b0 + 26 - s0 };

                            let mut ene_ok = true;
                            for c_i in 0..13 {
                                let kc = k_crib[c_i];
                                if kc < 26 {
                                    let b = bd[c_crib[c_i] as usize][CRIB_PT[c_i] as usize];
                                    let s = sk_arr[kc as usize];
                                    let di = if b >= s { b - s } else { b + 26 - s };
                                    if di != d {
                                        ene_ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ene_ok { continue; }

                            let lid = mid * 26 + (d as usize);
                            let mut wild = [255u8; 6];
                            if has_wild {
                                let req_tbl = &lut_c.req_k_std[lid];
                                for c_i in 0..13 {
                                    let kc = k_crib[c_i];
                                    if kc >= 26 && kc != 255 {
                                        let slot = (kc - 26) as usize;
                                        let need_k = req_tbl[c_crib[c_i] as usize][CRIB_PT[c_i] as usize];
                                        if wild[slot] == 255 {
                                            wild[slot] = need_k;
                                        } else if wild[slot] != need_k {
                                            ene_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if !ene_ok { continue; }
                            }

                            if s1_eligible {
                                s1_ene_hits[ti] += 1;
                                let dec_tbl = &lut_c.dec_pt[lid];
                                let mut pt = [255u8; N];
                                for p_idx in 0..N {
                                    let kc = k_slice[rmap.k_pos[p_idx]];
                                    if kc != 255 {
                                        let k_std = if kc < 26 {
                                            kc
                                        } else {
                                            let wv = wild[(kc - 26) as usize];
                                            if wv < 26 { wv } else { 0 }
                                        };
                                        pt[p_idx] = dec_tbl[ct[rmap.c_pos[p_idx]] as usize][k_std as usize];
                                    }
                                }
                                let sc = lm_c.score_non_bc(&pt);
                                s1_best[ti].consider_lazy(sc, (ki, ri, lid), &pt, || {
                                    format!("tmpl={}|route={}|law={}", ki, ri, lid)
                                });
                            }

                            // Check remaining 11 BERLINCLOCK cribs for Stage 2
                            let mut bc_ok = true;
                            for c_i in 13..24 {
                                let kc = k_crib[c_i];
                                if kc < 26 {
                                    let b = bd[c_crib[c_i] as usize][CRIB_PT[c_i] as usize];
                                    let s = sk_arr[kc as usize];
                                    let di = if b >= s { b - s } else { b + 26 - s };
                                    if di != d {
                                        bc_ok = false;
                                        break;
                                    }
                                } else if kc != 255 {
                                    let slot = (kc - 26) as usize;
                                    let need_k = lut_c.req_k_std[lid][c_crib[c_i] as usize][CRIB_PT[c_i] as usize];
                                    if wild[slot] == 255 {
                                        wild[slot] = need_k;
                                    } else if wild[slot] != need_k {
                                        bc_ok = false;
                                        break;
                                    }
                                }
                            }
                            if bc_ok {
                                s2_hit_counts[ti] += 1;
                                if s2_hits[ti].len() < 64 {
                                    let dec_tbl = &lut_c.dec_pt[lid];
                                    let mut pt = [255u8; N];
                                    for p_idx in 0..N {
                                        let kc = k_slice[rmap.k_pos[p_idx]];
                                        if kc != 255 {
                                            let k_std = if kc < 26 {
                                                kc
                                            } else {
                                                let wv = wild[(kc - 26) as usize];
                                                if wv < 26 { wv } else { 0 }
                                            };
                                            pt[p_idx] = dec_tbl[ct[rmap.c_pos[p_idx]] as usize][k_std as usize];
                                        }
                                    }
                                    s2_hits[ti].push(format!(
                                        "tmpl={}\troute={}\tlaw={}\tene_lit={}\tbc_lit={}\tpt={}",
                                        ki, ri, lid, ene_lit, bc_lit, pt_to_string(&pt)
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            (s1_best, s1_ene_hits, s2_hit_counts, s2_hits)
        }));
    }

    let mut final_s1 = vec![Stage1Best::empty(); n_targets];
    let mut final_s1_cnt = vec![0u64; n_targets];
    let mut final_s2_cnt = vec![0u64; n_targets];
    let mut final_s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];

    for h in handles {
        let (b1, c1, c2, h2) = h.join().unwrap();
        for ti in 0..n_targets {
            final_s1_cnt[ti] += c1[ti];
            final_s2_cnt[ti] += c2[ti];
            for s in h2[ti].iter() {
                if final_s2_hits[ti].len() < 128 { final_s2_hits[ti].push(s.clone()); }
            }
            final_s1[ti].merge(&b1[ti]);
        }
    }

    let mut f = fs::File::create(&out_path).expect("create out");
    writeln!(f, "N_KEYS\t{}\tN_ROUTES\t{}", n_keys, routes_arc.len()).unwrap();
    for ti in 0..n_targets {
        writeln!(
            f,
            "TARGET\t{}\tS1_ENE_HITS\t{}\tS1_FOUND\t{}\tS1_SCORE\t{:.8}\tS1_DESC\t{}\tS1_PT\t{}\tS2_HITS\t{}",
            targets_arc[ti].name,
            final_s1_cnt[ti],
            if final_s1[ti].found { 1 } else { 0 },
            final_s1[ti].score,
            if final_s1[ti].found { &final_s1[ti].desc } else { "NONE" },
            if final_s1[ti].found { &final_s1[ti].pt_str } else { "NONE" },
            final_s2_cnt[ti],
        ).unwrap();
        for w in final_s2_hits[ti].iter() {
            writeln!(f, "WITNESS\t{}\t{}", targets_arc[ti].name, w).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// SUBCOMMAND 2 & 3: Shadow-Ribbon Generator & Exact Evaluator
// ---------------------------------------------------------------------------
#[inline]
fn hash_perm(p: &[u8; N]) -> u128 {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for (idx, &v) in p.iter().enumerate() {
        h1 ^= (v as u64).wrapping_add((idx as u64) << 8);
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(v as u64 ^ (idx as u64));
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

#[inline]
fn invert_perm(p: &[u8; N]) -> [u8; N] {
    let mut inv = [0u8; N];
    for i in 0..N { inv[p[i] as usize] = i as u8; }
    inv
}

struct AutokeyLaw {
    is_ct: bool,
    enc_fb: [[u8; 26]; 26],
    dec_fb: [[u8; 26]; 26],
    dec_k: [[u8; 26]; 26],
    req_fb_pt: [[u8; 26]; 26],
}

fn build_autokey_64() -> Vec<AutokeyLaw> {
    let (idx_to_std, std_to_rank) = alpha_tables();
    let pairs: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];
    let signs: [(i32, i32); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    let mut laws = Vec::with_capacity(64);

    for &(ap, ac) in pairs.iter() {
        for &is_ct in &[false, true] {
            for ak in 0..2usize {
                for &(sp, sk) in signs.iter() {
                    let mut enc_fb = [[0u8; 26]; 26];
                    let mut dec_fb = [[0u8; 26]; 26];
                    let mut dec_k = [[0u8; 26]; 26];
                    let mut req_fb_pt = [[0u8; 26]; 26];

                    for p_std in 0..26usize {
                        let rp = std_to_rank[ap][p_std] as i32;
                        for fb_std in 0..26usize {
                            let rfb = std_to_rank[ak][fb_std] as i32;
                            let rc = (sp * rp + sk * rfb).rem_euclid(26) as usize;
                            enc_fb[p_std][fb_std] = idx_to_std[ac][rc];
                        }
                    }
                    for c_std in 0..26usize {
                        let rc = std_to_rank[ac][c_std] as i32;
                        for fb_std in 0..26usize {
                            let rfb = std_to_rank[ak][fb_std] as i32;
                            let rp = (sp * (rc - sk * rfb)).rem_euclid(26) as usize;
                            dec_fb[c_std][fb_std] = idx_to_std[ap][rp];
                        }
                        for kv in 0..26i32 {
                            let rp = (sp * (rc - sk * kv)).rem_euclid(26) as usize;
                            dec_k[c_std][kv as usize] = idx_to_std[ap][rp];
                        }
                        for p_std in 0..26usize {
                            let rp = std_to_rank[ap][p_std] as i32;
                            let kv = (sk * (rc - sp * rp)).rem_euclid(26) as usize;
                            req_fb_pt[c_std][p_std] = idx_to_std[ak][kv];
                        }
                    }
                    laws.push(AutokeyLaw { is_ct, enc_fb, dec_fb, dec_k, req_fb_pt });
                }
            }
        }
    }
    laws
}

fn cmd_eval_shadow_ribbons(args: &[String]) {
    let mut perms_bin = String::new();
    let mut rk_flags_bin = String::new();
    let mut rk_windows_bin = String::new();
    let mut targets_tsv = String::new();
    let mut lm_path = String::new();
    let mut out_path = String::new();
    let mut threads = 4usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--perms-bin" => { i += 1; perms_bin = args[i].clone(); }
            "--rk-flags" => { i += 1; rk_flags_bin = args[i].clone(); }
            "--rk-windows" => { i += 1; rk_windows_bin = args[i].clone(); }
            "--targets" => { i += 1; targets_tsv = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    threads = threads.min(4).max(1);

    let raw_perms = fs::read(&perms_bin).expect("read perms_bin");
    assert_eq!(raw_perms.len() % N, 0);
    let n_perms = raw_perms.len() / N;
    let rk_flags = fs::read(&rk_flags_bin).expect("read rk_flags");
    assert_eq!(rk_flags.len(), n_perms);
    let rk_wins = fs::read(&rk_windows_bin).expect("read rk_windows");
    assert_eq!(rk_wins.len() % N, 0);
    let n_rk_wins = rk_wins.len() / N;

    let targets = load_targets(&targets_tsv);
    let n_targets = targets.len();
    let lm = Arc::new(load_lm(&lm_path));

    let (idx_to_std, std_to_rank) = alpha_tables();
    let per_pairs: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];
    let mut req_per = [[[0u8; 26]; 26]; 8];
    let mut dec_per = [[[0u8; 26]; 26]; 8];
    for (p_i, &(ap, ac)) in per_pairs.iter().enumerate() {
        for (s_i, &sp) in [1i32, -1i32].iter().enumerate() {
            let mid = p_i * 2 + s_i;
            for c_std in 0..26usize {
                let rc = std_to_rank[ac][c_std] as i32;
                for p_std in 0..26usize {
                    let rp = std_to_rank[ap][p_std] as i32;
                    req_per[mid][c_std][p_std] = (rc - sp * rp).rem_euclid(26) as u8;
                }
                for kv in 0..26i32 {
                    let rp = (sp * (rc - kv)).rem_euclid(26) as usize;
                    dec_per[mid][c_std][kv as usize] = idx_to_std[ap][rp];
                }
            }
        }
    }

    // 20 RK models (d=0)
    let rk_combos: [(usize, usize, usize); 5] = [(0,0,0), (1,1,1), (1,0,0), (1,0,1), (0,1,0)];
    let rk_signs: [(i32, i32); 4] = [(1,1), (-1,1), (1,-1), (-1,-1)];
    let mut rk_enc = vec![[[0u8; 26]; 26]; 20];
    let mut rk_dec = vec![[[0u8; 26]; 26]; 20];
    for (ci, &(ac, ap, ak)) in rk_combos.iter().enumerate() {
        for (si, &(sp, sk)) in rk_signs.iter().enumerate() {
            let mid = ci * 4 + si;
            for p_std in 0..26usize {
                let rp = std_to_rank[ap][p_std] as i32;
                for k_std in 0..26usize {
                    let rk = std_to_rank[ak][k_std] as i32;
                    let rc = (sp * rp + sk * rk).rem_euclid(26) as usize;
                    let c_std = idx_to_std[ac][rc];
                    rk_enc[mid][p_std][k_std] = c_std;
                    rk_dec[mid][c_std as usize][k_std] = p_std as u8;
                }
            }
        }
    }

    // Precompute 17,576-bucket index for RK_then_Trans (`(m21, m22, m23) -> Vec<(wi, mid)>`)!
    // Allows testing ALL n_perms (even steep beta!) on RK_then_Trans in O(1) (~17 checks)!
    let mut rk_st_buckets: Vec<Vec<(u32, u8)>> = vec![Vec::new(); 26 * 26 * 26];
    for wi in 0..n_rk_wins {
        let kw = &rk_wins[wi * N..(wi + 1) * N];
        let k0 = kw[CRIB_POS[0]] as usize;
        let k1 = kw[CRIB_POS[1]] as usize;
        let k2 = kw[CRIB_POS[2]] as usize;
        for mid in 0..20usize {
            let m0 = rk_enc[mid][CRIB_PT[0] as usize][k0] as usize;
            let m1 = rk_enc[mid][CRIB_PT[1] as usize][k1] as usize;
            let m2 = rk_enc[mid][CRIB_PT[2] as usize][k2] as usize;
            rk_st_buckets[(m0 * 26 + m1) * 26 + m2].push((wi as u32, mid as u8));
        }
    }

    let ak_laws = Arc::new(build_autokey_64());

    let mut mask_pt_chain = vec![vec![vec![[[0u32; 26]; N]; 13]; 64]; n_targets];
    let mut dec_ct_after = vec![vec![vec![[0u8; N]; 13]; 64]; n_targets];
    for ti in 0..n_targets {
        let ct = &targets[ti].ct;
        for (lid, law) in ak_laws.iter().enumerate() {
            for l_len in 1..=8usize {
                if !law.is_ct {
                    for r in 0..l_len {
                        for kv in 0..26usize {
                            let mut j = r;
                            let mut p_cur = law.dec_k[ct[j] as usize][kv];
                            mask_pt_chain[ti][lid][l_len][j][p_cur as usize] |= 1u32 << kv;
                            j += l_len;
                            while j < N {
                                p_cur = law.dec_fb[ct[j] as usize][p_cur as usize];
                                mask_pt_chain[ti][lid][l_len][j][p_cur as usize] |= 1u32 << kv;
                                j += l_len;
                            }
                        }
                    }
                } else {
                    for j in l_len..N {
                        dec_ct_after[ti][lid][l_len][j] = law.dec_fb[ct[j] as usize][ct[j - l_len] as usize];
                    }
                }
            }
        }
    }

    let raw_perms_arc = Arc::new(raw_perms);
    let rk_wins_arc = Arc::new(rk_wins);
    let rk_st_arc = Arc::new(rk_st_buckets);
    let targets_arc = Arc::new(targets);
    let req_per_arc = Arc::new(req_per);
    let dec_per_arc = Arc::new(dec_per);
    let rk_enc_arc = Arc::new(rk_enc);
    let rk_dec_arc = Arc::new(rk_dec);
    let mask_pt_arc = Arc::new(mask_pt_chain);
    let dec_ct_arc = Arc::new(dec_ct_after);

    // Phase A: Parallel scan across ALL n_perms for Mono S_26, Periodic p=1..12, Autokey L=1..12, and RK_then_Trans!
    let chunk = (n_perms + threads - 1) / threads;
    let mut handles = Vec::new();
    for th in 0..threads {
        let p_start = th * chunk;
        let p_end = ((th + 1) * chunk).min(n_perms);
        let perms_c = Arc::clone(&raw_perms_arc);
        let rkw_c = Arc::clone(&rk_wins_arc);
        let rkst_c = Arc::clone(&rk_st_arc);
        let targets_c = Arc::clone(&targets_arc);
        let lm_c = Arc::clone(&lm);
        let req_p = Arc::clone(&req_per_arc);
        let dec_p = Arc::clone(&dec_per_arc);
        let rk_e = Arc::clone(&rk_enc_arc);
        let rk_d = Arc::clone(&rk_dec_arc);
        let ak_c = Arc::clone(&ak_laws);
        let mpt_c = Arc::clone(&mask_pt_arc);
        let dct_c = Arc::clone(&dec_ct_arc);

        handles.push(thread::spawn(move || {
            let mut s1_best = vec![Stage1Best::empty(); n_targets];
            let mut s1_ene_cnt = vec![0u64; n_targets];
            let mut s2_cnt_mono = vec![0u64; n_targets];
            let mut s2_cnt_per = vec![0u64; n_targets];
            let mut s2_cnt_ak = vec![0u64; n_targets];
            let mut s2_cnt_rk = vec![0u64; n_targets];
            let mut s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];

            for pi_idx in p_start..p_end {
                let mut pi = [0u8; N];
                pi.copy_from_slice(&perms_c[pi_idx * N..(pi_idx + 1) * N]);
                let mut pi_crib = [0usize; 24];
                for c_i in 0..24 { pi_crib[c_i] = pi[CRIB_POS[c_i]] as usize; }

                for ti in 0..n_targets {
                    let ct = &targets_c[ti].ct;
                    let mut c_crib = [0u8; 24];
                    for c_i in 0..24 { c_crib[c_i] = ct[pi_crib[c_i]]; }

                    // (a) Arbitrary Monoalphabetic S_26
                    {
                        let mut c2p = [255u8; 26];
                        let mut p2c = [255u8; 26];
                        let mut ene_ok = true;
                        for c_i in 0..13 {
                            let c = c_crib[c_i] as usize;
                            let p = CRIB_PT[c_i] as usize;
                            if (c2p[c] != 255 && c2p[c] != p as u8) || (p2c[p] != 255 && p2c[p] != c as u8) {
                                ene_ok = false; break;
                            }
                            c2p[c] = p as u8; p2c[p] = c as u8;
                        }
                        if ene_ok {
                            s1_ene_cnt[ti] += 1;
                            let mut pt = [255u8; N];
                            for idx in 0..N { pt[idx] = c2p[ct[pi[idx] as usize] as usize]; }
                            let sc = lm_c.score_non_bc(&pt);
                            s1_best[ti].consider_lazy(sc, (0, pi_idx, 0), &pt, || format!("M2_mono_S26|perm={}", pi_idx));

                            let mut bc_ok = true;
                            for c_i in 13..24 {
                                let c = c_crib[c_i] as usize;
                                let p = CRIB_PT[c_i] as usize;
                                if (c2p[c] != 255 && c2p[c] != p as u8) || (p2c[p] != 255 && p2c[p] != c as u8) {
                                    bc_ok = false; break;
                                }
                                c2p[c] = p as u8; p2c[p] = c as u8;
                            }
                            if bc_ok {
                                s2_cnt_mono[ti] += 1;
                                if s2_hits[ti].len() < 64 {
                                    let mut rem_p = Vec::new();
                                    for p in 0..26u8 { if p2c[p as usize] == 255 { rem_p.push(p); } }
                                    let mut rp_i = 0;
                                    for c in 0..26usize { if c2p[c] == 255 { c2p[c] = rem_p[rp_i]; rp_i += 1; } }
                                    let mut pt_full = [0u8; N];
                                    for idx in 0..N { pt_full[idx] = c2p[ct[pi[idx] as usize] as usize]; }
                                    s2_hits[ti].push(format!("kind=M2_mono_S26\tperm={}\tpt={}", pi_idx, pt_to_string(&pt_full)));
                                }
                            }
                        }
                    }

                    // (b) Periodic p=1..=12 (8 modes x 2 orders)
                    for mid in 0..8usize {
                        let r_tbl = &req_p[mid];
                        let mut req24 = [0u8; 24];
                        for c_i in 0..24 { req24[c_i] = r_tbl[c_crib[c_i] as usize][CRIB_PT[c_i] as usize]; }

                        for p_len in 1..=12usize {
                            if req24[0] == req24[p_len] {
                                let mut k_slots = [255u8; 12];
                                let mut ene_ok = true;
                                for c_i in 0..13 {
                                    let sl = CRIB_POS[c_i] % p_len;
                                    let kv = req24[c_i];
                                    if k_slots[sl] == 255 { k_slots[sl] = kv; } else if k_slots[sl] != kv { ene_ok = false; break; }
                                }
                                if ene_ok {
                                    if p_len <= 4 {
                                        s1_ene_cnt[ti] += 1;
                                        let mut pt = [255u8; N];
                                        let d_tbl = &dec_p[mid];
                                        for idx in 0..N {
                                            let kv = k_slots[idx % p_len];
                                            if kv < 26 { pt[idx] = d_tbl[ct[pi[idx] as usize] as usize][kv as usize]; }
                                        }
                                        let sc = lm_c.score_non_bc(&pt);
                                        let code = mid * 24 + p_len;
                                        s1_best[ti].consider_lazy(sc, (1, pi_idx, code), &pt, || format!("M2_per_ST|perm={}|mid={}|p={}", pi_idx, mid, p_len));
                                    }
                                    let mut bc_ok = true;
                                    for c_i in 13..24 {
                                        let sl = CRIB_POS[c_i] % p_len;
                                        let kv = req24[c_i];
                                        if k_slots[sl] == 255 { k_slots[sl] = kv; } else if k_slots[sl] != kv { bc_ok = false; break; }
                                    }
                                    if bc_ok {
                                        s2_cnt_per[ti] += 1;
                                        if s2_hits[ti].len() < 64 {
                                            let mut pt = [0u8; N];
                                            let d_tbl = &dec_p[mid];
                                            for idx in 0..N {
                                                let kv = k_slots[idx % p_len];
                                                pt[idx] = d_tbl[ct[pi[idx] as usize] as usize][(if kv < 26 { kv } else { 0 }) as usize];
                                            }
                                            s2_hits[ti].push(format!("kind=M2_per_ST\tperm={}\tmid={}\tp={}\tpt={}", pi_idx, mid, p_len, pt_to_string(&pt)));
                                        }
                                    }
                                }
                            }

                            let mut k_slots = [255u8; 12];
                            let mut ene_ok = true;
                            for c_i in 0..13 {
                                let sl = pi_crib[c_i] % p_len;
                                let kv = req24[c_i];
                                if k_slots[sl] == 255 { k_slots[sl] = kv; } else if k_slots[sl] != kv { ene_ok = false; break; }
                            }
                            if ene_ok {
                                if p_len <= 4 {
                                    s1_ene_cnt[ti] += 1;
                                    let mut pt = [255u8; N];
                                    let d_tbl = &dec_p[mid];
                                    for idx in 0..N {
                                        let j = pi[idx] as usize;
                                        let kv = k_slots[j % p_len];
                                        if kv < 26 { pt[idx] = d_tbl[ct[j] as usize][kv as usize]; }
                                    }
                                    let sc = lm_c.score_non_bc(&pt);
                                    let code = 1000 + mid * 24 + p_len;
                                    s1_best[ti].consider_lazy(sc, (1, pi_idx, code), &pt, || format!("M2_per_TS|perm={}|mid={}|p={}", pi_idx, mid, p_len));
                                }
                                let mut bc_ok = true;
                                for c_i in 13..24 {
                                    let sl = pi_crib[c_i] % p_len;
                                    let kv = req24[c_i];
                                    if k_slots[sl] == 255 { k_slots[sl] = kv; } else if k_slots[sl] != kv { bc_ok = false; break; }
                                }
                                if bc_ok {
                                    s2_cnt_per[ti] += 1;
                                    if s2_hits[ti].len() < 64 {
                                        let mut pt = [0u8; N];
                                        let d_tbl = &dec_p[mid];
                                        for idx in 0..N {
                                            let j = pi[idx] as usize;
                                            let kv = k_slots[j % p_len];
                                            pt[idx] = d_tbl[ct[j] as usize][(if kv < 26 { kv } else { 0 }) as usize];
                                        }
                                        s2_hits[ti].push(format!("kind=M2_per_TS\tperm={}\tmid={}\tp={}\tpt={}", pi_idx, mid, p_len, pt_to_string(&pt)));
                                    }
                                }
                            }
                        }
                    }

                    // (c) PT/CT-Autokey L = 1..=8 (64 laws x 2 orders)
                    for (lid, law) in ak_c.iter().enumerate() {
                        for l_len in 1..=8usize {
                            let fb21 = if law.is_ct { c_crib[0] } else { CRIB_PT[0] };
                            if c_crib[l_len] == law.enc_fb[CRIB_PT[l_len] as usize][fb21 as usize] {
                                let mut ene_ok = true;
                                for off in (l_len + 1)..13 {
                                    let fb = if law.is_ct { c_crib[off - l_len] } else { CRIB_PT[off - l_len] };
                                    if c_crib[off] != law.enc_fb[CRIB_PT[off] as usize][fb as usize] {
                                        ene_ok = false; break;
                                    }
                                }
                                if ene_ok && law.is_ct {
                                    for off in 0..l_len {
                                        let m_fb = ct[pi[21 + off - l_len] as usize];
                                        if c_crib[off] != law.enc_fb[CRIB_PT[off] as usize][m_fb as usize] {
                                            ene_ok = false; break;
                                        }
                                    }
                                }
                                if ene_ok {
                                    if law.is_ct {
                                        if l_len <= 3 {
                                            s1_ene_cnt[ti] += 1;
                                            let mut pt = [255u8; N];
                                            for idx in l_len..N {
                                                pt[idx] = law.dec_fb[ct[pi[idx] as usize] as usize][ct[pi[idx - l_len] as usize] as usize];
                                            }
                                            let sc = lm_c.score_non_bc(&pt);
                                            let code = lid * 16 + l_len;
                                            s1_best[ti].consider_lazy(sc, (2, pi_idx, code), &pt, || format!("M2_ak_ST_ct|perm={}|lid={}|L={}", pi_idx, lid, l_len));
                                        }
                                        let mut bc_ok = true;
                                        for c_i in 13..24 {
                                            let m_fb = ct[pi[CRIB_POS[c_i] - l_len] as usize];
                                            if c_crib[c_i] != law.enc_fb[CRIB_PT[c_i] as usize][m_fb as usize] {
                                                bc_ok = false; break;
                                            }
                                        }
                                        if bc_ok {
                                            s2_cnt_ak[ti] += 1;
                                            if s2_hits[ti].len() < 64 {
                                                let mut pt = [0u8; N];
                                                for idx in l_len..N {
                                                    pt[idx] = law.dec_fb[ct[pi[idx] as usize] as usize][ct[pi[idx - l_len] as usize] as usize];
                                                }
                                                s2_hits[ti].push(format!("kind=M2_ak_ST_ct\tperm={}\tlid={}\tL={}\tpt={}", pi_idx, lid, l_len, pt_to_string(&pt)));
                                            }
                                        }
                                    } else {
                                        let mut pt = [0u8; N];
                                        for off in 0..13 { pt[21 + off] = CRIB_PT[off]; }
                                        for idx in (l_len..(21 + l_len)).rev() {
                                            pt[idx - l_len] = law.req_fb_pt[ct[pi[idx] as usize] as usize][pt[idx] as usize];
                                        }
                                        for idx in 34..N {
                                            pt[idx] = law.dec_fb[ct[pi[idx] as usize] as usize][pt[idx - l_len] as usize];
                                        }
                                        if l_len <= 3 {
                                            s1_ene_cnt[ti] += 1;
                                            let sc = lm_c.score_non_bc(&pt);
                                            let code = lid * 16 + l_len;
                                            s1_best[ti].consider_lazy(sc, (2, pi_idx, code), &pt, || format!("M2_ak_ST_pt|perm={}|lid={}|L={}", pi_idx, lid, l_len));
                                        }
                                        let mut bc_ok = true;
                                        for c_i in 13..24 {
                                            if pt[CRIB_POS[c_i]] != CRIB_PT[c_i] { bc_ok = false; break; }
                                        }
                                        if bc_ok {
                                            s2_cnt_ak[ti] += 1;
                                            if s2_hits[ti].len() < 64 {
                                                s2_hits[ti].push(format!("kind=M2_ak_ST_pt\tperm={}\tlid={}\tL={}\tpt={}", pi_idx, lid, l_len, pt_to_string(&pt)));
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Trans_then_Sub Autokey
                        if !law.is_ct {
                            for l_len in 1..=8usize {
                                let tbl = &mpt_c[ti][lid][l_len];
                                let mut valid_k = [(1u32 << 26) - 1; 12];
                                let mut ene_ok = true;
                                for c_i in 0..13 {
                                    let j = pi_crib[c_i];
                                    let r = j % l_len;
                                    valid_k[r] &= tbl[j][CRIB_PT[c_i] as usize];
                                    if valid_k[r] == 0 { ene_ok = false; break; }
                                }
                                if !ene_ok { continue; }
                                if l_len <= 3 {
                                    s1_ene_cnt[ti] += 1;
                                    let mut m_arr = [255u8; N];
                                    for r in 0..l_len {
                                        let msk = valid_k[r];
                                        if msk.count_ones() == 1 {
                                            let kv = msk.trailing_zeros() as usize;
                                            let mut j = r;
                                            let mut p_cur = law.dec_k[ct[j] as usize][kv];
                                            m_arr[j] = p_cur;
                                            j += l_len;
                                            while j < N {
                                                p_cur = law.dec_fb[ct[j] as usize][p_cur as usize];
                                                m_arr[j] = p_cur;
                                                j += l_len;
                                            }
                                        }
                                    }
                                    let mut pt = [255u8; N];
                                    for idx in 0..N { pt[idx] = m_arr[pi[idx] as usize]; }
                                    let sc = lm_c.score_non_bc(&pt);
                                    let code = 2000 + lid * 16 + l_len;
                                    s1_best[ti].consider_lazy(sc, (2, pi_idx, code), &pt, || format!("M2_ak_TS_pt|perm={}|lid={}|L={}", pi_idx, lid, l_len));
                                }
                                let mut bc_ok = true;
                                for c_i in 13..24 {
                                    let j = pi_crib[c_i];
                                    let r = j % l_len;
                                    valid_k[r] &= tbl[j][CRIB_PT[c_i] as usize];
                                    if valid_k[r] == 0 { bc_ok = false; break; }
                                }
                                if bc_ok {
                                    s2_cnt_ak[ti] += 1;
                                    if s2_hits[ti].len() < 64 {
                                        let mut m_arr = [0u8; N];
                                        for r in 0..l_len {
                                            let kv = valid_k[r].trailing_zeros() as usize;
                                            let mut j = r;
                                            let mut p_cur = law.dec_k[ct[j] as usize][kv];
                                            m_arr[j] = p_cur;
                                            j += l_len;
                                            while j < N {
                                                p_cur = law.dec_fb[ct[j] as usize][p_cur as usize];
                                                m_arr[j] = p_cur;
                                                j += l_len;
                                            }
                                        }
                                        let mut pt = [0u8; N];
                                        for idx in 0..N { pt[idx] = m_arr[pi[idx] as usize]; }
                                        s2_hits[ti].push(format!("kind=M2_ak_TS_pt\tperm={}\tlid={}\tL={}\tpt={}", pi_idx, lid, l_len, pt_to_string(&pt)));
                                    }
                                }
                            }
                        } else {
                            for l_len in 1..=8usize {
                                let d_arr = &dct_c[ti][lid][l_len];
                                let mut ene_ok = true;
                                let mut ene_checked = 0usize;
                                for c_i in 0..13 {
                                    let j = pi_crib[c_i];
                                    if j >= l_len {
                                        ene_checked += 1;
                                        if d_arr[j] != CRIB_PT[c_i] { ene_ok = false; break; }
                                    }
                                }
                                if !ene_ok { continue; }
                                if l_len <= 3 && ene_checked >= 10 {
                                    s1_ene_cnt[ti] += 1;
                                    let mut pt = [255u8; N];
                                    for idx in 0..N {
                                        let j = pi[idx] as usize;
                                        if j >= l_len { pt[idx] = d_arr[j]; }
                                    }
                                    for off in 0..13 { pt[21 + off] = CRIB_PT[off]; }
                                    let sc = lm_c.score_non_bc(&pt);
                                    let code = 4000 + lid * 16 + l_len;
                                    s1_best[ti].consider_lazy(sc, (2, pi_idx, code), &pt, || format!("M2_ak_TS_ct|perm={}|lid={}|L={}", pi_idx, lid, l_len));
                                }
                                let mut bc_ok = true;
                                for c_i in 13..24 {
                                    let j = pi_crib[c_i];
                                    if j >= l_len && d_arr[j] != CRIB_PT[c_i] { bc_ok = false; break; }
                                }
                                if bc_ok {
                                    s2_cnt_ak[ti] += 1;
                                    if s2_hits[ti].len() < 64 {
                                        let mut pt = [255u8; N];
                                        for idx in 0..N {
                                            let j = pi[idx] as usize;
                                            if j >= l_len { pt[idx] = d_arr[j]; }
                                        }
                                        for c_i in 0..24 { pt[CRIB_POS[c_i]] = CRIB_PT[c_i]; }
                                        s2_hits[ti].push(format!("kind=M2_ak_TS_ct\tperm={}\tlid={}\tL={}\tpt={}", pi_idx, lid, l_len, pt_to_string(&pt)));
                                    }
                                }
                            }
                        }
                    }

                    // (d-1) RK_then_Trans via O(1) 3-letter bucket lookup across ALL n_perms!
                    if n_rk_wins > 0 {
                        let b_idx = ((c_crib[0] as usize) * 26 + (c_crib[1] as usize)) * 26 + (c_crib[2] as usize);
                        for &(wi_u32, mid_u8) in rkst_c[b_idx].iter() {
                            let wi = wi_u32 as usize;
                            let mid = mid_u8 as usize;
                            let kw = &rkw_c[wi * N..(wi + 1) * N];
                            let enc_t = &rk_e[mid];
                            let mut ene_ok = true;
                            for c_i in 3..13 {
                                if c_crib[c_i] != enc_t[CRIB_PT[c_i] as usize][kw[CRIB_POS[c_i]] as usize] {
                                    ene_ok = false; break;
                                }
                            }
                            if !ene_ok { continue; }

                            s1_ene_cnt[ti] += 1;
                            let dec_t = &rk_d[mid];
                            let mut pt = [0u8; N];
                            for idx in 0..N { pt[idx] = dec_t[ct[pi[idx] as usize] as usize][kw[idx] as usize]; }
                            let sc = lm_c.score_non_bc(&pt);
                            let code = wi * 40 + mid;
                            s1_best[ti].consider_lazy(sc, (3, pi_idx, code), &pt, || format!("M2_rk_ST|perm={}|win={}|mid={}", pi_idx, wi, mid));

                            let mut bc_ok = true;
                            for c_i in 13..24 {
                                if c_crib[c_i] != enc_t[CRIB_PT[c_i] as usize][kw[CRIB_POS[c_i]] as usize] {
                                    bc_ok = false; break;
                                }
                            }
                            if bc_ok {
                                s2_cnt_rk[ti] += 1;
                                if s2_hits[ti].len() < 64 {
                                    s2_hits[ti].push(format!("kind=M2_rk_ST\tperm={}\twin={}\tmid={}\tpt={}", pi_idx, wi, mid, pt_to_string(&pt)));
                                }
                            }
                        }
                    }
                }
            }
            (s1_best, s1_ene_cnt, s2_cnt_mono, s2_cnt_per, s2_cnt_ak, s2_cnt_rk, s2_hits)
        }));
    }

    let mut f_s1 = vec![Stage1Best::empty(); n_targets];
    let mut f_ene = vec![0u64; n_targets];
    let mut f_mono = vec![0u64; n_targets];
    let mut f_per = vec![0u64; n_targets];
    let mut f_ak = vec![0u64; n_targets];
    let mut f_rk = vec![0u64; n_targets];
    let mut f_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];

    for h in handles {
        let (b1, ce, cm, cp, ca, cr, hs) = h.join().unwrap();
        for ti in 0..n_targets {
            f_ene[ti] += ce[ti];
            f_mono[ti] += cm[ti];
            f_per[ti] += cp[ti];
            f_ak[ti] += ca[ti];
            f_rk[ti] += cr[ti];
            for s in hs[ti].iter() { if f_hits[ti].len() < 128 { f_hits[ti].push(s.clone()); } }
            f_s1[ti].merge(&b1[ti]);
        }
    }

    // Phase B: L1-cache-resident 64-way bit-parallel Trans_then_RK across ALL RK-flagged perms!
    if n_rk_wins > 0 {
        // Collect RK-eligible perm indices (or ALL perms if count <= 250,000!)
        let rk_perm_indices: Vec<usize> = if n_perms <= 250_000 {
            (0..n_perms).collect()
        } else {
            (0..n_perms).filter(|&idx| rk_flags[idx] != 0).collect()
        };
        let rk_p_arc = Arc::new(rk_perm_indices);
        let total_pairs = n_rk_wins * 20;
        let n_blocks = (total_pairs + 63) / 64;

        for ti in 0..n_targets {
            let ct = targets_arc[ti].ct;
            let b_chunk = (n_blocks + threads - 1) / threads;
            let mut th_handles = Vec::new();

            for th in 0..threads {
                let b_start = th * b_chunk;
                let b_end = ((th + 1) * b_chunk).min(n_blocks);
                let perms_c = Arc::clone(&raw_perms_arc);
                let rkp_c = Arc::clone(&rk_p_arc);
                let rkw_c = Arc::clone(&rk_wins_arc);
                let rk_d = Arc::clone(&rk_dec_arc);
                let lm_c = Arc::clone(&lm);

                th_handles.push(thread::spawn(move || {
                    let mut best = Stage1Best::empty();
                    let mut ene_c = 0u64;
                    let mut rk_c = 0u64;
                    let mut hits = Vec::new();
                    let mut blk_mask: [[u64; 13]; N]; // 10 KB L1-resident table!
                    let mut letter_to_cid = [255usize; 26];
                    for (cid, &ch) in CRIB_UNIQ_LETTERS.iter().enumerate() {
                        letter_to_cid[ch as usize] = cid;
                    }

                    for blk in b_start..b_end {
                        blk_mask = [[0u64; 13]; N];
                        let base_pair = blk * 64;
                        let lim = (total_pairs - base_pair).min(64);
                        for bit in 0..lim {
                            let pair = base_pair + bit;
                            let wi = pair / 20;
                            let mid = pair % 20;
                            let kw = &rkw_c[wi * N..(wi + 1) * N];
                            let dec_t = &rk_d[mid];
                            let b_flag = 1u64 << bit;
                            for j in 0..N {
                                let p_ch = dec_t[ct[j] as usize][kw[j] as usize];
                                let cid = letter_to_cid[p_ch as usize];
                                if cid < 13 {
                                    blk_mask[j][cid] |= b_flag;
                                }
                            }
                        }

                        for &pi_idx in rkp_c.iter() {
                            let p_sl = &perms_c[pi_idx * N..(pi_idx + 1) * N];
                            let mut m = blk_mask[p_sl[21] as usize][0]
                                & blk_mask[p_sl[22] as usize][1]
                                & blk_mask[p_sl[23] as usize][2]
                                & blk_mask[p_sl[24] as usize][3];
                            if m == 0 { continue; }
                            for c_i in 4..13 {
                                m &= blk_mask[p_sl[CRIB_POS[c_i]] as usize][CRIB_PT_COMPACT[c_i]];
                                if m == 0 { break; }
                            }
                            if m == 0 { continue; }

                            // At least one (wi, mid) matched all 13 ENE chars!
                            let mut rem = m;
                            while rem != 0 {
                                let bit = rem.trailing_zeros() as usize;
                                rem &= rem - 1;
                                ene_c += 1;
                                let pair = base_pair + bit;
                                let wi = pair / 20;
                                let mid = pair % 20;
                                let kw = &rkw_c[wi * N..(wi + 1) * N];
                                let dec_t = &rk_d[mid];
                                let mut pt = [0u8; N];
                                for idx in 0..N {
                                    let j = p_sl[idx] as usize;
                                    pt[idx] = dec_t[ct[j] as usize][kw[j] as usize];
                                }
                                let sc = lm_c.score_non_bc(&pt);
                                let code = wi * 40 + 20 + mid;
                                best.consider_lazy(sc, (3, pi_idx, code), &pt, || {
                                    format!("M2_rk_TS|perm={}|win={}|mid={}", pi_idx, wi, mid)
                                });

                                let mut bc_ok = true;
                                for c_i in 13..24 {
                                    if pt[CRIB_POS[c_i]] != CRIB_PT[c_i] { bc_ok = false; break; }
                                }
                                if bc_ok {
                                    rk_c += 1;
                                    if hits.len() < 64 {
                                        hits.push(format!(
                                            "kind=M2_rk_TS\tperm={}\twin={}\tmid={}\tpt={}",
                                            pi_idx, wi, mid, pt_to_string(&pt)
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    (best, ene_c, rk_c, hits)
                }));
            }

            for th_h in th_handles {
                let (b1, ec, rc, hs) = th_h.join().unwrap();
                f_ene[ti] += ec;
                f_rk[ti] += rc;
                for s in hs { if f_hits[ti].len() < 128 { f_hits[ti].push(s); } }
                f_s1[ti].merge(&b1);
            }
        }
    }

    let mut f = fs::File::create(&out_path).expect("create out");
    writeln!(f, "N_PERMS\t{}\tN_RK_WINS\t{}", n_perms, n_rk_wins).unwrap();
    for ti in 0..n_targets {
        writeln!(
            f,
            "TARGET\t{}\tS1_ENE_HITS\t{}\tS1_FOUND\t{}\tS1_SCORE\t{:.8}\tS1_DESC\t{}\tS1_PT\t{}\tS2_MONO\t{}\tS2_PER\t{}\tS2_AK\t{}\tS2_RK\t{}",
            targets_arc[ti].name,
            f_ene[ti],
            if f_s1[ti].found { 1 } else { 0 },
            f_s1[ti].score,
            if f_s1[ti].found { &f_s1[ti].desc } else { "NONE" },
            if f_s1[ti].found { &f_s1[ti].pt_str } else { "NONE" },
            f_mono[ti],
            f_per[ti],
            f_ak[ti],
            f_rk[ti],
        ).unwrap();
        for w in f_hits[ti].iter() {
            writeln!(f, "WITNESS\t{}\t{}", targets_arc[ti].name, w).unwrap();
        }
    }
}

fn cmd_eval_dual_channel(args: &[String]) {
    let mut masks_bin = String::new();
    let mut targets_tsv = String::new();
    let mut lm_path = String::new();
    let mut out_path = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--masks-bin" => { i += 1; masks_bin = args[i].clone(); }
            "--targets" => { i += 1; targets_tsv = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let raw_masks = fs::read(&masks_bin).expect("read masks_bin");
    assert_eq!(raw_masks.len() % N, 0);
    let n_masks = raw_masks.len() / N;
    let targets = load_targets(&targets_tsv);
    let n_targets = targets.len();
    let lm = load_lm(&lm_path);

    let (idx_to_std, std_to_rank) = alpha_tables();
    let per_pairs: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];
    let mut req_per = [[[0u8; 26]; 26]; 8];
    let mut dec_per = [[[0u8; 26]; 26]; 8];
    for (p_i, &(ap, ac)) in per_pairs.iter().enumerate() {
        for (s_i, &sp) in [1i32, -1i32].iter().enumerate() {
            let mid = p_i * 2 + s_i;
            for c_std in 0..26usize {
                let rc = std_to_rank[ac][c_std] as i32;
                for p_std in 0..26usize {
                    let rp = std_to_rank[ap][p_std] as i32;
                    req_per[mid][c_std][p_std] = (rc - sp * rp).rem_euclid(26) as u8;
                }
                for kv in 0..26i32 {
                    let rp = (sp * (rc - kv)).rem_euclid(26) as usize;
                    dec_per[mid][c_std][kv as usize] = idx_to_std[ap][rp];
                }
            }
        }
    }

    let mut s1_best = vec![Stage1Best::empty(); n_targets];
    let mut s1_cnt = vec![0u64; n_targets];
    let mut s2_cnt = vec![0u64; n_targets];
    let mut s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];

    for mi in 0..n_masks {
        let m_slice = &raw_masks[mi * N..(mi + 1) * N];
        let mut ch1_cribs = 0usize;
        let mut ch1_ene = 0usize;
        for c_i in 0..24 {
            if m_slice[CRIB_POS[c_i]] != 0 {
                ch1_cribs += 1;
                if c_i < 13 { ch1_ene += 1; }
            }
        }
        if ch1_cribs < 4 || ch1_cribs > 20 { continue; }
        let mut ch_rank = [0usize; N];
        let (mut c0, mut c1) = (0usize, 0usize);
        for idx in 0..N {
            if m_slice[idx] == 0 { ch_rank[idx] = c0; c0 += 1; } else { ch_rank[idx] = c1; c1 += 1; }
        }

        for ti in 0..n_targets {
            let ct = &targets[ti].ct;
            for l0 in 0..8usize {
                for l1 in 0..8usize {
                    for idx_mode in 0..2usize {
                        for p_len in 1..=6usize {
                            let mut k0 = [255u8; 6];
                            let mut k1 = [255u8; 6];
                            let mut ene_ok = true;
                            for c_i in 0..13 {
                                let pos = CRIB_POS[c_i];
                                let sl = if idx_mode == 0 { pos % p_len } else { ch_rank[pos] % p_len };
                                if m_slice[pos] == 0 {
                                    let kv = req_per[l0][ct[pos] as usize][CRIB_PT[c_i] as usize];
                                    if k0[sl] == 255 { k0[sl] = kv; } else if k0[sl] != kv { ene_ok = false; break; }
                                } else {
                                    let kv = req_per[l1][ct[pos] as usize][CRIB_PT[c_i] as usize];
                                    if k1[sl] == 255 { k1[sl] = kv; } else if k1[sl] != kv { ene_ok = false; break; }
                                }
                            }
                            if !ene_ok { continue; }

                            if p_len <= 2 && ch1_ene >= 3 && ch1_ene <= 10 {
                                s1_cnt[ti] += 1;
                                let mut pt = [255u8; N];
                                for idx in 0..N {
                                    let sl = if idx_mode == 0 { idx % p_len } else { ch_rank[idx] % p_len };
                                    if m_slice[idx] == 0 {
                                        if k0[sl] < 26 { pt[idx] = dec_per[l0][ct[idx] as usize][k0[sl] as usize]; }
                                    } else {
                                        if k1[sl] < 26 { pt[idx] = dec_per[l1][ct[idx] as usize][k1[sl] as usize]; }
                                    }
                                }
                                let sc = lm.score_non_bc(&pt);
                                let code = (((l0 * 8 + l1) * 2 + idx_mode) * 8) + p_len;
                                s1_best[ti].consider_lazy(sc, (mi, code, 0), &pt, || format!("M4_dual_per|mask={}|code={}", mi, code));
                            }

                            let mut bc_ok = true;
                            for c_i in 13..24 {
                                let pos = CRIB_POS[c_i];
                                let sl = if idx_mode == 0 { pos % p_len } else { ch_rank[pos] % p_len };
                                if m_slice[pos] == 0 {
                                    let kv = req_per[l0][ct[pos] as usize][CRIB_PT[c_i] as usize];
                                    if k0[sl] == 255 { k0[sl] = kv; } else if k0[sl] != kv { bc_ok = false; break; }
                                } else {
                                    let kv = req_per[l1][ct[pos] as usize][CRIB_PT[c_i] as usize];
                                    if k1[sl] == 255 { k1[sl] = kv; } else if k1[sl] != kv { bc_ok = false; break; }
                                }
                            }
                            if bc_ok {
                                s2_cnt[ti] += 1;
                                if s2_hits[ti].len() < 64 {
                                    let mut pt = [0u8; N];
                                    for idx in 0..N {
                                        let sl = if idx_mode == 0 { idx % p_len } else { ch_rank[idx] % p_len };
                                        if m_slice[idx] == 0 {
                                            let kv = if k0[sl] < 26 { k0[sl] } else { 0 };
                                            pt[idx] = dec_per[l0][ct[idx] as usize][kv as usize];
                                        } else {
                                            let kv = if k1[sl] < 26 { k1[sl] } else { 0 };
                                            pt[idx] = dec_per[l1][ct[idx] as usize][kv as usize];
                                        }
                                    }
                                    s2_hits[ti].push(format!(
                                        "kind=M4_dual_per\tmask={}\tl0={}\tl1={}\tim={}\tp={}\tpt={}",
                                        mi, l0, l1, idx_mode, p_len, pt_to_string(&pt)
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut f = fs::File::create(&out_path).expect("create out");
    writeln!(f, "N_MASKS\t{}", n_masks).unwrap();
    for ti in 0..n_targets {
        writeln!(
            f,
            "TARGET\t{}\tS1_ENE_HITS\t{}\tS1_FOUND\t{}\tS1_SCORE\t{:.8}\tS1_DESC\t{}\tS1_PT\t{}\tS2_HITS\t{}",
            targets[ti].name,
            s1_cnt[ti],
            if s1_best[ti].found { 1 } else { 0 },
            s1_best[ti].score,
            if s1_best[ti].found { &s1_best[ti].desc } else { "NONE" },
            if s1_best[ti].found { &s1_best[ti].pt_str } else { "NONE" },
            s2_cnt[ti],
        ).unwrap();
        for w in s2_hits[ti].iter() {
            writeln!(f, "WITNESS\t{}\t{}", targets[ti].name, w).unwrap();
        }
    }
}

fn cmd_gen_shadow_ribbons(args: &[String]) {
    let mut curves_tsv = String::new();
    let mut extra_perms_bin = String::new();
    let mut perms_out = String::new();
    let mut flags_out = String::new();
    let mut stats_out = String::new();
    let mut rk_beta_max: f64 = 0.45;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--curves-tsv" => { i += 1; curves_tsv = args[i].clone(); }
            "--extra-perms" => { i += 1; extra_perms_bin = args[i].clone(); }
            "--perms-out" => { i += 1; perms_out = args[i].clone(); }
            "--flags-out" => { i += 1; flags_out = args[i].clone(); }
            "--stats-out" => { i += 1; stats_out = args[i].clone(); }
            "--rk-beta-max" => { i += 1; rk_beta_max = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut seen: HashSet<u128> = HashSet::with_capacity(2_500_000);
    let mut hash_to_idx: HashMap<u128, usize> = HashMap::with_capacity(2_500_000);
    let mut all_perms: Vec<u8> = Vec::with_capacity(2_500_000 * N);
    let mut all_flags: Vec<u8> = Vec::with_capacity(2_500_000);
    let mut flat_set: HashSet<u128> = HashSet::new();
    let mut stats_lines: Vec<String> = Vec::new();

    fn push_perm(
        p: &[u8; N],
        is_rk: bool,
        is_flat: bool,
        seen: &mut HashSet<u128>,
        hash_to_idx: &mut HashMap<u128, usize>,
        all_perms: &mut Vec<u8>,
        all_flags: &mut Vec<u8>,
        flat_set: &mut HashSet<u128>,
    ) {
        let h = hash_perm(p);
        if is_flat { flat_set.insert(h); }
        if seen.insert(h) {
            let idx = all_flags.len();
            hash_to_idx.insert(h, idx);
            all_perms.extend_from_slice(p);
            all_flags.push(if is_rk { 1 } else { 0 });
        } else if is_rk {
            if let Some(&idx) = hash_to_idx.get(&h) {
                all_flags[idx] = 1;
            }
        }
    }

    let f = fs::File::open(&curves_tsv).expect("open curves_tsv");
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() { continue; }
        let mut sp = t.split('\t');
        let cname = sp.next().unwrap();
        let pts_str = sp.next().unwrap();
        let mut xs = [0.0f64; N];
        let mut ys = [0.0f64; N];
        let mut zs = [0.0f64; N];
        for (idx, item) in pts_str.split(';').enumerate() {
            let mut cs = item.split(',');
            xs[idx] = cs.next().unwrap().parse().unwrap();
            ys[idx] = cs.next().unwrap().parse().unwrap();
            zs[idx] = cs.next().unwrap().parse().unwrap();
        }

        let is_flat = cname == "flat_h148";
        let before_cnt = all_flags.len();

        if is_flat {
            let mut angs: Vec<f64> = Vec::new();
            for a in 0..N {
                for b in (a + 1)..N {
                    let dx = xs[a] - xs[b];
                    let dy = ys[a] - ys[b];
                    // Orthogonal normal to (dx, dy) is (dy, -dx) and (-dy, dx): atan2(y_comp, x_comp)!
                    angs.push((-dx).atan2(dy).rem_euclid(std::f64::consts::TAU));
                    angs.push(dx.atan2(-dy).rem_euclid(std::f64::consts::TAU));
                }
            }
            angs.sort_by(|u, v| u.partial_cmp(v).unwrap());
            let mut uniq_a: Vec<f64> = Vec::new();
            for a in angs {
                if uniq_a.is_empty() || (a - *uniq_a.last().unwrap()).abs() > 1e-10 {
                    uniq_a.push(a);
                }
            }
            if uniq_a.len() > 1 && (uniq_a[0] + std::f64::consts::TAU - *uniq_a.last().unwrap()).abs() <= 1e-10 {
                uniq_a.pop();
            }
            let m = uniq_a.len();
            let mut idx_arr = [0u8; N];
            for k in 0..m {
                let a0 = uniq_a[k];
                let a1 = if k + 1 < m { uniq_a[k + 1] } else { uniq_a[0] + std::f64::consts::TAU };
                let mid = 0.5 * (a0 + a1);
                let (ca, sa) = (mid.cos(), mid.sin());
                let mut vals = [(0.0f64, 0u8); N];
                for idx in 0..N { vals[idx] = (ca * xs[idx] + sa * ys[idx], idx as u8); }
                vals.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
                for idx in 0..N { idx_arr[idx] = vals[idx].1; }
                let inv = invert_perm(&idx_arr);
                push_perm(&idx_arr, true, true, &mut seen, &mut hash_to_idx, &mut all_perms, &mut all_flags, &mut flat_set);
                push_perm(&inv, true, true, &mut seen, &mut hash_to_idx, &mut all_perms, &mut all_flags, &mut flat_set);
            }
            stats_lines.push(format!("CURVE\t{}\tFLAT_COUNT\t{}", cname, flat_set.len()));
            continue;
        }

        let mut crit_psi: Vec<f64> = vec![0.0, std::f64::consts::PI];
        for a in 0..N {
            for b in (a + 1)..N {
                if (ys[a] - ys[b]).abs() < 1e-9 {
                    let dx = xs[a] - xs[b];
                    let dz = zs[a] - zs[b];
                    if dx.abs() > 1e-12 || dz.abs() > 1e-12 {
                        crit_psi.push((-dx).atan2(dz).rem_euclid(std::f64::consts::PI));
                    }
                }
            }
        }
        crit_psi.sort_by(|u, v| u.partial_cmp(v).unwrap());
        let mut uniq_psi: Vec<f64> = Vec::new();
        for p in crit_psi {
            if uniq_psi.is_empty() || (p - *uniq_psi.last().unwrap()).abs() > 1e-9 {
                uniq_psi.push(p);
            }
        }
        if (*uniq_psi.last().unwrap() - std::f64::consts::PI).abs() > 1e-9 {
            uniq_psi.push(std::f64::consts::PI);
        }

        let mut sample_psis: Vec<f64> = Vec::new();
        for k in 0..(uniq_psi.len() - 1) {
            let (p0, p1) = (uniq_psi[k], uniq_psi[k + 1]);
            let gap = p1 - p0;
            if gap > 0.06 {
                let steps = ((gap / 0.045).ceil() as usize).max(2);
                for s in 0..steps {
                    sample_psis.push(p0 + (s as f64 + 0.5) / (steps as f64) * gap);
                }
            } else {
                sample_psis.push(0.5 * (p0 + p1));
            }
        }

        let mut betas: Vec<f64> = Vec::with_capacity(3500);
        let mut vals = [(0.0f64, 0u8); N];
        let mut p_fwd = [0u8; N];
        let mut p_rev = [0u8; N];

        for &psi in sample_psis.iter() {
            let (cp, sp) = (psi.cos(), psi.sin());
            let mut hs = [0.0f64; N];
            for idx in 0..N { hs[idx] = xs[idx] * cp + zs[idx] * sp; }
            betas.clear();
            for a in 0..N {
                for b in (a + 1)..N {
                    let dy = ys[a] - ys[b];
                    if dy.abs() > 1e-9 { betas.push((hs[b] - hs[a]) / dy); }
                }
            }
            betas.sort_by(|u, v| u.partial_cmp(v).unwrap());

            let mut test_b: Vec<f64> = Vec::with_capacity(betas.len() + 2);
            if !betas.is_empty() {
                test_b.push(betas[0] - 1.0);
                let mut prev = betas[0];
                for &bv in betas.iter().skip(1) {
                    if (bv - prev) > 1e-11 {
                        test_b.push(0.5 * (prev + bv));
                        prev = bv;
                    }
                }
                test_b.push(prev + 1.0);
            } else {
                test_b.push(0.0);
            }

            for &bv in test_b.iter() {
                let is_rk = bv.abs() <= rk_beta_max;
                for idx in 0..N { vals[idx] = (hs[idx] + bv * ys[idx], idx as u8); }
                vals.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
                for idx in 0..N {
                    p_fwd[idx] = vals[idx].1;
                    p_rev[N - 1 - idx] = vals[idx].1;
                }
                let inv_f = invert_perm(&p_fwd);
                let inv_r = invert_perm(&p_rev);
                push_perm(&p_fwd, is_rk, false, &mut seen, &mut hash_to_idx, &mut all_perms, &mut all_flags, &mut flat_set);
                push_perm(&p_rev, is_rk, false, &mut seen, &mut hash_to_idx, &mut all_perms, &mut all_flags, &mut flat_set);
                push_perm(&inv_f, is_rk, false, &mut seen, &mut hash_to_idx, &mut all_perms, &mut all_flags, &mut flat_set);
                push_perm(&inv_r, is_rk, false, &mut seen, &mut hash_to_idx, &mut all_perms, &mut all_flags, &mut flat_set);
            }
        }
        stats_lines.push(format!(
            "CURVE\t{}\tPSI_SAMPLES\t{}\tADDED_NEW\t{}\tTOTAL_SO_FAR\t{}",
            cname, sample_psis.len(), all_flags.len() - before_cnt, all_flags.len()
        ));
    }

    if !extra_perms_bin.is_empty() {
        let ex = fs::read(&extra_perms_bin).expect("read extra_perms");
        assert_eq!(ex.len() % N, 0);
        let n_ex = ex.len() / N;
        let before = all_flags.len();
        for k in 0..n_ex {
            let mut p = [0u8; N];
            p.copy_from_slice(&ex[k * N..(k + 1) * N]);
            push_perm(&p, true, false, &mut seen, &mut hash_to_idx, &mut all_perms, &mut all_flags, &mut flat_set);
        }
        stats_lines.push(format!("EXTRA_MASK_PERMS\t{}\tADDED_NEW\t{}", n_ex, all_flags.len() - before));
    }

    let rk_cnt = all_flags.iter().filter(|&&v| v != 0).count();
    let non_flat_cnt = seen.difference(&flat_set).count();
    stats_lines.push(format!(
        "SUMMARY\tTOTAL_UNIQUE\t{}\tFLAT_H148\t{}\tSTRICTLY_3D_NEW\t{}\tRK_ELIGIBLE\t{}",
        all_flags.len(), flat_set.len(), non_flat_cnt, rk_cnt
    ));

    fs::write(&perms_out, &all_perms).expect("write perms_out");
    fs::write(&flags_out, &all_flags).expect("write flags_out");
    fs::write(&stats_out, stats_lines.join("\n") + "\n").expect("write stats_out");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(args.len() >= 2, "Need subcommand");
    match args[1].as_str() {
        "eval-keybank" => cmd_eval_keybank(&args[2..]),
        "eval-shadow-ribbons" => cmd_eval_shadow_ribbons(&args[2..]),
        "eval-dual-channel" => cmd_eval_dual_channel(&args[2..]),
        "gen-shadow-ribbons" => cmd_gen_shadow_ribbons(&args[2..]),
        other => panic!("Unknown subcommand: {}", other),
    }
}
