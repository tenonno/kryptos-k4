// H284 Mechanism C1 Exact Solver:
// Sanborn 3D Visual Layer `tau` (fixed 97-char 3D V-fold / Caustic / Shadow-Grille permutation)
// composed with Scheidt Matrix Layer `sigma` (ALL w! column permutations for w = 2..max_w, fwd & inv)
// across ALL 6 composition patterns (all 3 substitution layers: outer, middle sandwich, inner;
// both tau-first and sigma-first) and ALL 8 homogeneous & heterogeneous STD/KRYPTOS periodic modes
// (periods p = 2..max_p).
//
// Convention matching H281 `FixedPerm` and `build_col_stage_map`:
//   A stage map `m` satisfies `out[m[u]] = in[u]`.
//   For columnar `sigma` of width `w` with column reading order `pi[0..w]`:
//     At rank `rk`, column `col = pi[rk]` has length `clen` and stream start `off`.
//     For `row in 0..clen`, grid index is `g = row * w + col`, stream index is `s = off + row`.
//     - If `sigma_dir == fwd`: `sigma` maps `a = g -> b = s` (`out[s] = in[g]`).
//     - If `sigma_dir == inv`: `sigma` maps `a = s -> b = g` (`out[g] = in[s]`).
//
// Includes a startup brute-force oracle verifying all 6 patterns x 2 directions x w=2..4 on N=19!

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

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

const PATTERN_NAMES: [&str; 6] = [
    "S_tau_sigma",
    "tau_S_sigma",
    "tau_sigma_S",
    "S_sigma_tau",
    "sigma_S_tau",
    "sigma_tau_S",
];

#[derive(Clone)]
struct FixedTau {
    name: String,
    tau: [usize; N],     // out[tau[u]] = in[u]
    tau_inv: [usize; N], // tau_inv[tau[u]] = u
}

#[derive(Clone)]
struct Target {
    name: String,
    ct: [u8; N],
}

#[derive(Clone)]
struct LmTables {
    log_pi: [f64; 26],
    log_tr: [[f64; 26]; 26],
}

impl LmTables {
    #[inline]
    fn score_non_bc(&self, pt: &[u8; N]) -> f64 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        let mut prev: u8 = 255;
        for &ch in &pt[0..63] {
            if ch < 26 {
                sum += if prev < 26 { self.log_tr[prev as usize][ch as usize] } else { self.log_pi[ch as usize] };
                cnt += 1;
                prev = ch;
            } else {
                prev = 255;
            }
        }
        prev = 255;
        for &ch in &pt[74..97] {
            if ch < 26 {
                sum += if prev < 26 { self.log_tr[prev as usize][ch as usize] } else { self.log_pi[ch as usize] };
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

fn build_per_tables() -> ([[[u8; 26]; 26]; 8], [[[u8; 26]; 26]; 8]) {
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
    let pairs: [(usize, usize); 4] = [(0, 0), (1, 1), (0, 1), (1, 0)];
    let mut req_per = [[[0u8; 26]; 26]; 8];
    let mut dec_per = [[[0u8; 26]; 26]; 8];
    for (p_i, &(ap, ac)) in pairs.iter().enumerate() {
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
    (req_per, dec_per)
}

#[inline]
fn map_triplet(
    pattern: usize,
    a: usize,
    b: usize,
    tau: &[usize],
    tau_inv: &[usize],
    p_len: usize,
) -> (usize, usize, usize) {
    // Returns (p_idx, c_idx, key_slot) for sigma edge a -> b!
    match pattern {
        0 => { let p = tau_inv[a]; (p, b, p % p_len) }           // S_tau_sigma
        1 => { let p = tau_inv[a]; (p, b, a % p_len) }           // tau_S_sigma
        2 => { let p = tau_inv[a]; (p, b, b % p_len) }           // tau_sigma_S
        3 => { let c = tau[b];     (a, c, a % p_len) }           // S_sigma_tau
        4 => { let c = tau[b];     (a, c, b % p_len) }           // sigma_S_tau
        5 => { let c = tau[b];     (a, c, c % p_len) }           // sigma_tau_S
        _ => unreachable!(),
    }
}

// Startup exhaustive brute-force oracle on N_ORC = 19, w = 2..4, p = 2..4, all 6 patterns x 2 dirs!
fn run_startup_oracle() -> (usize, usize) {
    const NO: usize = 19;
    let tau: [usize; NO] = [5, 18, 2, 11, 0, 14, 7, 16, 3, 9, 17, 1, 12, 6, 15, 4, 10, 13, 8];
    let mut tau_inv = [0usize; NO];
    for u in 0..NO { tau_inv[tau[u]] = u; }
    let cribs: [(usize, u8); 9] = [(1, 4), (3, 0), (4, 18), (7, 19), (9, 13), (12, 1), (14, 17), (15, 11), (18, 10)];
    let mut crib_at = [255u8; NO];
    for &(pos, ch) in &cribs { crib_at[pos] = ch; }

    let (req_per, _) = build_per_tables();
    let mut total_cases = 0usize;
    let mut passed_cases = 0usize;

    // Test both planted SAT ciphertexts and random UNSAT ciphertexts
    let mut seed: u64 = 0x2026121984;
    let mut next_u8 = || -> u8 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 32) % 26) as u8
    };

    for w in 2..=4usize {
        // Generate all w! permutations
        let mut perms: Vec<Vec<usize>> = Vec::new();
        fn gen_p(w: usize, cur: &mut Vec<usize>, used: u32, out: &mut Vec<Vec<usize>>) {
            if cur.len() == w { out.push(cur.clone()); return; }
            for c in 0..w {
                if (used & (1 << c)) == 0 {
                    cur.push(c);
                    gen_p(w, cur, used | (1 << c), out);
                    cur.pop();
                }
            }
        }
        gen_p(w, &mut Vec::new(), 0, &mut perms);

        let q = NO / w;
        let rem = NO % w;

        for pattern in 0..6usize {
            for &is_inv in &[false, true] {
                for p_len in 2..=4usize {
                    let mid = (pattern + w + p_len) % 8;
                    for &plant in &[false, true] {
                        total_cases += 1;
                        let mut ct = [0u8; NO];
                        for i in 0..NO { ct[i] = next_u8(); }
                        if plant {
                            let pi = &perms[(pattern * 3 + p_len) % perms.len()];
                            let mut key = [0u8; 4];
                            for k in 0..p_len { key[k] = next_u8(); }
                            let mut pt = [0u8; NO];
                            for i in 0..NO { pt[i] = if crib_at[i] < 26 { crib_at[i] } else { next_u8() }; }
                            // Explicit stage-by-stage forward encryption!
                            let apply_sub = |inp: &[u8; NO], key: &[u8; 4]| -> [u8; NO] {
                                let mut out = [0u8; NO];
                                for idx in 0..NO {
                                    // Find c_std such that req_per[mid][c_std][inp[idx]] == key[idx % p_len]
                                    for c_cand in 0..26u8 {
                                        if req_per[mid][c_cand as usize][inp[idx] as usize] == key[idx % p_len] {
                                            out[idx] = c_cand;
                                            break;
                                        }
                                    }
                                }
                                out
                            };
                            let apply_tau = |inp: &[u8; NO]| -> [u8; NO] {
                                let mut out = [0u8; NO];
                                for u in 0..NO { out[tau[u]] = inp[u]; }
                                out
                            };
                            let apply_sigma = |inp: &[u8; NO]| -> [u8; NO] {
                                let mut out = [0u8; NO];
                                let mut off = 0usize;
                                for &col in pi.iter() {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let g = r * w + col;
                                        let s = off + r;
                                        if !is_inv { out[s] = inp[g]; } else { out[g] = inp[s]; }
                                    }
                                    off += clen;
                                }
                                out
                            };
                            ct = match pattern {
                                0 => apply_sigma(&apply_tau(&apply_sub(&pt, &key))),
                                1 => apply_sigma(&apply_sub(&apply_tau(&pt), &key)),
                                2 => apply_sub(&apply_sigma(&apply_tau(&pt)), &key),
                                3 => apply_tau(&apply_sigma(&apply_sub(&pt, &key))),
                                4 => apply_tau(&apply_sub(&apply_sigma(&pt), &key)),
                                5 => apply_sub(&apply_tau(&apply_sigma(&pt)), &key),
                                _ => unreachable!(),
                            };
                        }

                        // Naive brute-force count over perms
                        let mut bf_cnt = 0usize;
                        for pi in perms.iter() {
                            let mut k_slots = [255u8; 4];
                            let mut ok = true;
                            let mut off = 0usize;
                            'col_lp: for &col in pi.iter() {
                                let clen = if col < rem { q + 1 } else { q };
                                for r in 0..clen {
                                    let g = r * w + col;
                                    let s = off + r;
                                    let (a, b) = if !is_inv { (g, s) } else { (s, g) };
                                    let (p_idx, c_idx, sl) = map_triplet(pattern, a, b, &tau, &tau_inv, p_len);
                                    let pch = crib_at[p_idx];
                                    if pch < 26 {
                                        let req = req_per[mid][ct[c_idx] as usize][pch as usize];
                                        if k_slots[sl] == 255 { k_slots[sl] = req; } else if k_slots[sl] != req { ok = false; break 'col_lp; }
                                    }
                                }
                                off += clen;
                            }
                            if ok { bf_cnt += 1; }
                        }

                        // Recursive branch-and-bound count
                        fn dfs_orc(
                            rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                            is_inv: bool, pattern: usize, p_len: usize, mid: usize,
                            tau: &[usize], tau_inv: &[usize], crib_at: &[u8; 19], ct: &[u8; 19],
                            req_per: &[[[u8; 26]; 26]; 8], k_slots: [u8; 4],
                        ) -> usize {
                            if rk == w { return 1; }
                            let mut sum = 0;
                            for col in 0..w {
                                if (used & (1 << col)) != 0 { continue; }
                                let clen = if col < rem { q + 1 } else { q };
                                let mut ks = k_slots;
                                let mut ok = true;
                                for r in 0..clen {
                                    let g = r * w + col;
                                    let s = off + r;
                                    let (a, b) = if !is_inv { (g, s) } else { (s, g) };
                                    let (p_idx, c_idx, sl) = map_triplet(pattern, a, b, tau, tau_inv, p_len);
                                    let pch = crib_at[p_idx];
                                    if pch < 26 {
                                        let req = req_per[mid][ct[c_idx] as usize][pch as usize];
                                        if ks[sl] == 255 { ks[sl] = req; } else if ks[sl] != req { ok = false; break; }
                                    }
                                }
                                if ok {
                                    sum += dfs_orc(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, pattern, p_len, mid, tau, tau_inv, crib_at, ct, req_per, ks);
                                }
                            }
                            sum
                        }
                        let bnb_cnt = dfs_orc(0, w, q, rem, 0, 0, is_inv, pattern, p_len, mid, &tau, &tau_inv, &crib_at, &ct, &req_per, [255u8; 4]);
                        assert_eq!(bf_cnt, bnb_cnt, "Oracle mismatch!");
                        if plant { assert!(bnb_cnt >= 1, "Planted case missed!"); }
                        passed_cases += 1;
                    }
                }
            }
        }
    }
    (passed_cases, total_cases)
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
        Stage1Best { found: false, score: -1e30, key_tuple: (usize::MAX, usize::MAX, usize::MAX), desc: String::new(), pt_str: String::new() }
    }
    fn consider(&mut self, score: f64, kt: (usize, usize, usize), desc: String, pt: &[u8; N]) {
        let take = if !self.found { true } else if (score - self.score).abs() > 1e-12 { score > self.score } else { kt < self.key_tuple };
        if take {
            self.found = true;
            self.score = score;
            self.key_tuple = kt;
            self.desc = desc;
            let mut s = String::with_capacity(N);
            for &b in pt.iter() { s.push(if b < 26 { (b + b'A') as char } else { '?' }); }
            self.pt_str = s;
        }
    }
    fn merge(&mut self, o: &Stage1Best) {
        if !o.found { return; }
        let take = if !self.found { true } else if (o.score - self.score).abs() > 1e-12 { o.score > self.score } else { o.key_tuple < self.key_tuple };
        if take { *self = o.clone(); }
    }
}

fn decrypt_witness(
    ct: &[u8; N],
    tau: &[usize; N],
    tau_inv: &[usize; N],
    w: usize,
    pi: &[usize],
    is_inv: bool,
    pattern: usize,
    p_len: usize,
    mid: usize,
    k_slots: &[u8; 12],
    dec_per: &[[[u8; 26]; 26]; 8],
) -> [u8; N] {
    let q = N / w;
    let rem = N % w;
    let mut pt = [255u8; N];
    let mut off = 0usize;
    for &col in pi.iter() {
        let clen = if col < rem { q + 1 } else { q };
        for r in 0..clen {
            let g = r * w + col;
            let s = off + r;
            let (a, b) = if !is_inv { (g, s) } else { (s, g) };
            let (p_idx, c_idx, sl) = map_triplet(pattern, a, b, tau, tau_inv, p_len);
            let kv = k_slots[sl];
            if kv < 26 {
                pt[p_idx] = dec_per[mid][ct[c_idx] as usize][kv as usize];
            }
        }
        off += clen;
    }
    pt
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut taus_path = String::new();
    let mut targets_path = String::new();
    let mut lm_path = String::new();
    let mut out_path = String::new();
    let mut max_w = 9usize;
    let mut max_p = 12usize;
    let mut s1_max_w = 7usize;
    let mut s1_max_p = 3usize;
    let mut threads = 4usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--taus" => { i += 1; taus_path = args[i].clone(); }
            "--targets" => { i += 1; targets_path = args[i].clone(); }
            "--lm" => { i += 1; lm_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--max-w" => { i += 1; max_w = args[i].parse().unwrap(); }
            "--max-p" => { i += 1; max_p = args[i].parse().unwrap(); }
            "--s1-max-w" => { i += 1; s1_max_w = args[i].parse().unwrap(); }
            "--s1-max-p" => { i += 1; s1_max_p = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    threads = threads.min(4).max(1);

    let t0 = Instant::now();
    let (orc_pass, orc_tot) = run_startup_oracle();
    let orc_ms = t0.elapsed().as_millis();

    let mut taus: Vec<FixedTau> = Vec::new();
    for line in BufReader::new(File::open(&taus_path).unwrap()).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() { continue; }
        let mut sp = t.split('\t');
        let name = sp.next().unwrap().to_string();
        let nums: Vec<usize> = sp.next().unwrap().split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(nums.len(), N);
        let mut arr = [0usize; N];
        let mut inv = [0usize; N];
        arr.copy_from_slice(&nums);
        for u in 0..N { inv[arr[u]] = u; }
        taus.push(FixedTau { name, tau: arr, tau_inv: inv });
    }

    let mut targets: Vec<Target> = Vec::new();
    for line in BufReader::new(File::open(&targets_path).unwrap()).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() { continue; }
        let mut sp = t.split('\t');
        let name = sp.next().unwrap().to_string();
        let s = sp.next().unwrap().as_bytes();
        assert_eq!(s.len(), N);
        let mut ct = [0u8; N];
        for k in 0..N { ct[k] = s[k] - b'A'; }
        targets.push(Target { name, ct });
    }

    let lm = Arc::new(load_lm(&lm_path));
    let (req_per, dec_per) = build_per_tables();

    let mut crib24_at = [255u8; N];
    let mut ene13_at = [255u8; N];
    for c_i in 0..24 {
        crib24_at[CRIB_POS[c_i]] = CRIB_PT[c_i];
        if c_i < 13 { ene13_at[CRIB_POS[c_i]] = CRIB_PT[c_i]; }
    }

    let n_taus = taus.len();
    let n_targets = targets.len();
    let taus_arc = Arc::new(taus);
    let targets_arc = Arc::new(targets);
    let req_arc = Arc::new(req_per);
    let dec_arc = Arc::new(dec_per);

    let chunk = (n_taus + threads - 1) / threads;
    let mut handles = Vec::new();

    for th in 0..threads {
        let t_start = th * chunk;
        let t_end = ((th + 1) * chunk).min(n_taus);
        let taus_c = Arc::clone(&taus_arc);
        let targets_c = Arc::clone(&targets_arc);
        let lm_c = Arc::clone(&lm);
        let req_c = Arc::clone(&req_arc);
        let dec_c = Arc::clone(&dec_arc);

        handles.push(thread::spawn(move || {
            let mut s1_best = vec![Stage1Best::empty(); n_targets];
            let mut s1_ene_cnt = vec![0u64; n_targets];
            let mut s2_cnt = vec![0u64; n_targets];
            let mut s2_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];
            let mut nodes_visited = 0u64;

            for tau_i in t_start..t_end {
                let ft = &taus_c[tau_i];

                for w in 2..=max_w {
                    let q = N / w;
                    let rem = N % w;

                    for pattern in 0..6usize {
                        for (dir_i, &is_inv) in [false, true].iter().enumerate() {
                            // Precompute for each (col in 0..w, off in 0..N): wait — `off` only takes at most `w+1` values at rank `rk`!
                            // Even simpler & faster: precompute `grid_crib24[col]` / `stream_crib24`? Direct loop over `clen <= 49` (for w>=4, clen <= 25; for w=7..9, clen <= 14!) is tiny!
                            // Even faster: pre-filter rows `r` in column `col` for `!is_inv` where `p_idx` is a crib!
                            // Notice: when `!is_inv`, `a = r * w + col`, so `p_idx = tau_inv[a]` (patterns 0..2) or `a` (patterns 3..5) ONLY DEPENDS ON `(col, r)` — NOT ON `off`!!
                            // Only `c_idx` (and `b`) depends on `off + r`!
                            // So for `!is_inv`, a column `col` typically has ONLY 2–3 crib rows out of `clen`, which we pre-list ONCE per `(tau_i, w, pattern)`!!
                            let mut fwd_crib24_rows: Vec<Vec<(usize, usize, u8)>> = vec![Vec::new(); w]; // (r, p_idx, pch)
                            let mut fwd_ene13_rows: Vec<Vec<(usize, usize, u8)>> = vec![Vec::new(); w];
                            if !is_inv {
                                for col in 0..w {
                                    let clen = if col < rem { q + 1 } else { q };
                                    for r in 0..clen {
                                        let a = r * w + col;
                                        let p_idx = if pattern < 3 { ft.tau_inv[a] } else { a };
                                        let pch = crib24_at[p_idx];
                                        if pch < 26 {
                                            fwd_crib24_rows[col].push((r, p_idx, pch));
                                            if ene13_at[p_idx] < 26 {
                                                fwd_ene13_rows[col].push((r, p_idx, pch));
                                            }
                                        }
                                    }
                                }
                            }

                            for ti in 0..n_targets {
                                let ct = &targets_c[ti].ct;

                                // 1. Stage 2 exact 24-crib branch-and-bound across p = 2..=max_p x mid = 0..8
                                for p_len in 2..=max_p {
                                    for mid in 0..8usize {
                                        let r_tbl = &req_c[mid];
                                        let mut pi_stack = [0usize; 14];

                                        #[allow(clippy::too_many_arguments)]
                                        fn dfs_s2(
                                            rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                            is_inv: bool, pattern: usize, p_len: usize, mid: usize,
                                            ft: &FixedTau, crib24_at: &[u8; N], fwd_rows: &[Vec<(usize, usize, u8)>],
                                            ct: &[u8; N], r_tbl: &[[u8; 26]; 26], dec_all: &[[[u8; 26]; 26]; 8],
                                            k_slots: [u8; 12], pi_stack: &mut [usize; 14],
                                            nodes: &mut u64, hit_cnt: &mut u64, hits_out: &mut Vec<String>,
                                        ) {
                                            if rk == w {
                                                *hit_cnt += 1;
                                                if hits_out.len() < 32 {
                                                    let pt = decrypt_witness(ct, &ft.tau, &ft.tau_inv, w, &pi_stack[0..w], is_inv, pattern, p_len, mid, &k_slots, dec_all);
                                                    let mut pt_s = String::with_capacity(N);
                                                    for &b in pt.iter() { pt_s.push(if b < 26 { (b + b'A') as char } else { 'A' }); }
                                                    let pi_s: Vec<String> = pi_stack[0..w].iter().map(|x| x.to_string()).collect();
                                                    hits_out.push(format!(
                                                        "pattern={}\ttau={}\tw={}\tdir={}\tpi={}\tmid={}\tp={}\tpt={}",
                                                        PATTERN_NAMES[pattern], ft.name, w, if is_inv { "inv" } else { "fwd" },
                                                        pi_s.join(","), mid, p_len, pt_s
                                                    ));
                                                }
                                                return;
                                            }
                                            for col in 0..w {
                                                if (used & (1 << col)) != 0 { continue; }
                                                *nodes += 1;
                                                let clen = if col < rem { q + 1 } else { q };
                                                let mut ks = k_slots;
                                                let mut ok = true;
                                                if !is_inv {
                                                    for &(r, p_idx, pch) in fwd_rows[col].iter() {
                                                        let a = r * w + col;
                                                        let b = off + r;
                                                        let (c_idx, sl) = match pattern {
                                                            0 => (b, p_idx % p_len),
                                                            1 => (b, a % p_len),
                                                            2 => (b, b % p_len),
                                                            3 => (ft.tau[b], a % p_len),
                                                            4 => (ft.tau[b], b % p_len),
                                                            5 => { let c = ft.tau[b]; (c, c % p_len) }
                                                            _ => unreachable!(),
                                                        };
                                                        let req = r_tbl[ct[c_idx] as usize][pch as usize];
                                                        if ks[sl] == 255 { ks[sl] = req; } else if ks[sl] != req { ok = false; break; }
                                                    }
                                                } else {
                                                    for r in 0..clen {
                                                        let a = off + r;
                                                        let p_idx = if pattern < 3 { ft.tau_inv[a] } else { a };
                                                        let pch = crib24_at[p_idx];
                                                        if pch < 26 {
                                                            let b = r * w + col;
                                                            let (c_idx, sl) = match pattern {
                                                                0 => (b, p_idx % p_len),
                                                                1 => (b, a % p_len),
                                                                2 => (b, b % p_len),
                                                                3 => (ft.tau[b], a % p_len),
                                                                4 => (ft.tau[b], b % p_len),
                                                                5 => { let c = ft.tau[b]; (c, c % p_len) }
                                                                _ => unreachable!(),
                                                            };
                                                            let req = r_tbl[ct[c_idx] as usize][pch as usize];
                                                            if ks[sl] == 255 { ks[sl] = req; } else if ks[sl] != req { ok = false; break; }
                                                        }
                                                    }
                                                }
                                                if ok {
                                                    pi_stack[rk] = col;
                                                    dfs_s2(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, pattern, p_len, mid, ft, crib24_at, fwd_rows, ct, r_tbl, dec_all, ks, pi_stack, nodes, hit_cnt, hits_out);
                                                }
                                            }
                                        }

                                        dfs_s2(
                                            0, w, q, rem, 0, 0, is_inv, pattern, p_len, mid,
                                            ft, &crib24_at, &fwd_crib24_rows, ct, r_tbl, &dec_c,
                                            [255u8; 12], &mut pi_stack, &mut nodes_visited,
                                            &mut s2_cnt[ti], &mut s2_hits[ti],
                                        );
                                    }
                                }

                                // 2. Stage 1 holdout (`EASTNORTHEAST` 13 chars ONLY -> blind `BERLINCLOCK`) for w <= s1_max_w, p <= s1_max_p
                                if w <= s1_max_w {
                                    for p_len in 2..=s1_max_p {
                                        for mid in 0..8usize {
                                            let r_tbl = &req_c[mid];
                                            let mut pi_stack = [0usize; 14];
                                            let setting_code = ((((w * 6 + pattern) * 2 + dir_i) * 16 + p_len) * 8) + mid;

                                            #[allow(clippy::too_many_arguments)]
                                            fn dfs_s1(
                                                rk: usize, w: usize, q: usize, rem: usize, off: usize, used: u32,
                                                is_inv: bool, pattern: usize, p_len: usize, mid: usize,
                                                tau_i: usize, setting_code: usize,
                                                ft: &FixedTau, ene13_at: &[u8; N], fwd_rows: &[Vec<(usize, usize, u8)>],
                                                ct: &[u8; N], r_tbl: &[[u8; 26]; 26], dec_all: &[[[u8; 26]; 26]; 8],
                                                lm: &LmTables, k_slots: [u8; 12], pi_stack: &mut [usize; 14],
                                                ene_cnt: &mut u64, best: &mut Stage1Best,
                                            ) {
                                                if rk == w {
                                                    *ene_cnt += 1;
                                                    let pt = decrypt_witness(ct, &ft.tau, &ft.tau_inv, w, &pi_stack[0..w], is_inv, pattern, p_len, mid, &k_slots, dec_all);
                                                    let sc = lm.score_non_bc(&pt);
                                                    let mut lex_pi = 0usize;
                                                    for &c in &pi_stack[0..w] { lex_pi = lex_pi * 10 + c; }
                                                    let pi_s: Vec<String> = pi_stack[0..w].iter().map(|x| x.to_string()).collect();
                                                    let desc = format!(
                                                        "{}|{}|w={}|{}|pi={}|mid={}|p={}",
                                                        PATTERN_NAMES[pattern], ft.name, w, if is_inv { "inv" } else { "fwd" },
                                                        pi_s.join(","), mid, p_len
                                                    );
                                                    best.consider(sc, (tau_i, setting_code, lex_pi), desc, &pt);
                                                    return;
                                                }
                                                for col in 0..w {
                                                    if (used & (1 << col)) != 0 { continue; }
                                                    let clen = if col < rem { q + 1 } else { q };
                                                    let mut ks = k_slots;
                                                    let mut ok = true;
                                                    if !is_inv {
                                                        for &(r, p_idx, pch) in fwd_rows[col].iter() {
                                                            let a = r * w + col;
                                                            let b = off + r;
                                                            let (c_idx, sl) = match pattern {
                                                                0 => (b, p_idx % p_len),
                                                                1 => (b, a % p_len),
                                                                2 => (b, b % p_len),
                                                                3 => (ft.tau[b], a % p_len),
                                                                4 => (ft.tau[b], b % p_len),
                                                                5 => { let c = ft.tau[b]; (c, c % p_len) }
                                                                _ => unreachable!(),
                                                            };
                                                            let req = r_tbl[ct[c_idx] as usize][pch as usize];
                                                            if ks[sl] == 255 { ks[sl] = req; } else if ks[sl] != req { ok = false; break; }
                                                        }
                                                    } else {
                                                        for r in 0..clen {
                                                            let a = off + r;
                                                            let p_idx = if pattern < 3 { ft.tau_inv[a] } else { a };
                                                            let pch = ene13_at[p_idx];
                                                            if pch < 26 {
                                                                let b = r * w + col;
                                                                let (c_idx, sl) = match pattern {
                                                                    0 => (b, p_idx % p_len),
                                                                    1 => (b, a % p_len),
                                                                    2 => (b, b % p_len),
                                                                    3 => (ft.tau[b], a % p_len),
                                                                    4 => (ft.tau[b], b % p_len),
                                                                    5 => { let c = ft.tau[b]; (c, c % p_len) }
                                                                    _ => unreachable!(),
                                                                };
                                                                let req = r_tbl[ct[c_idx] as usize][pch as usize];
                                                                if ks[sl] == 255 { ks[sl] = req; } else if ks[sl] != req { ok = false; break; }
                                                            }
                                                        }
                                                    }
                                                    if ok {
                                                        pi_stack[rk] = col;
                                                        dfs_s1(rk + 1, w, q, rem, off + clen, used | (1 << col), is_inv, pattern, p_len, mid, tau_i, setting_code, ft, ene13_at, fwd_rows, ct, r_tbl, dec_all, lm, ks, pi_stack, ene_cnt, best);
                                                    }
                                                }
                                            }

                                            dfs_s1(
                                                0, w, q, rem, 0, 0, is_inv, pattern, p_len, mid,
                                                tau_i, setting_code, ft, &ene13_at, &fwd_ene13_rows,
                                                ct, r_tbl, &dec_c, &lm_c, [255u8; 12], &mut pi_stack,
                                                &mut s1_ene_cnt[ti], &mut s1_best[ti],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (s1_best, s1_ene_cnt, s2_cnt, s2_hits, nodes_visited)
        }));
    }

    let mut f_s1 = vec![Stage1Best::empty(); n_targets];
    let mut f_ene = vec![0u64; n_targets];
    let mut f_s2 = vec![0u64; n_targets];
    let mut f_hits: Vec<Vec<String>> = vec![Vec::new(); n_targets];
    let mut total_nodes = 0u64;

    for h in handles {
        let (b1, ce, c2, hs, nd) = h.join().unwrap();
        total_nodes += nd;
        for ti in 0..n_targets {
            f_ene[ti] += ce[ti];
            f_s2[ti] += c2[ti];
            for s in hs[ti].iter() { if f_hits[ti].len() < 64 { f_hits[ti].push(s.clone()); } }
            f_s1[ti].merge(&b1[ti]);
        }
    }

    let mut f = File::create(&out_path).unwrap();
    writeln!(
        f,
        "ORACLE_PASS\t{}\tORACLE_TOTAL\t{}\tORACLE_MS\t{}\tN_TAUS\t{}\tMAX_W\t{}\tMAX_P\t{}\tNODES\t{}",
        orc_pass, orc_tot, orc_ms, n_taus, max_w, max_p, total_nodes
    ).unwrap();
    for ti in 0..n_targets {
        writeln!(
            f,
            "TARGET\t{}\tS1_ENE_HITS\t{}\tS1_FOUND\t{}\tS1_SCORE\t{:.8}\tS1_DESC\t{}\tS1_PT\t{}\tS2_HITS\t{}",
            targets_arc[ti].name,
            f_ene[ti],
            if f_s1[ti].found { 1 } else { 0 },
            f_s1[ti].score,
            if f_s1[ti].found { &f_s1[ti].desc } else { "NONE" },
            if f_s1[ti].found { &f_s1[ti].pt_str } else { "NONE" },
            f_s2[ti],
        ).unwrap();
        for w in f_hits[ti].iter() {
            writeln!(f, "WITNESS\t{}\t{}", targets_arc[ti].name, w).unwrap();
        }
    }
}
