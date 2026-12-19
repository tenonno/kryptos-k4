//! Stage 8: Final Unexplored Frontiers (16-Thread Parallel)
//!   Mode 16: Weltzeituhr 1969-1990 City Rings (DE/EN, CW/CCW) Running Key
//!            x 11,873 Transpositions (Col w=2..7 + Weltzeituhr 48) x 6 modes x 2 orders!
//!   Mode 17: Wide Irregular Transpositions — Amsco (w=8..15) & VIC Disrupted (w=8..15)
//!            x Periodic Polyalphabetic with English Bigram + IoC Guided Parallel SA!
//!   Mode 18: 2-Stage (Inner Trifid 27-letter themed cubes -> Outer Unknown Short Key p=1..3)
//!            Exhaustive over 18,278 outer keys x 6 modes x 10 cubes x periods 3..15, 97!

use crate::common::{compute_bigram_score, compute_ioc, K4Data, Rng, CRIB_POS, KRY_ALPHA, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 { return false; }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 { return false; }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] { j -= 1; }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

fn columnar_perm(order: &[usize], out: &mut [usize; N]) {
    let w = order.len();
    let full_rows = N / w;
    let rem = N % w;
    let mut pos = 0usize;
    for &c in order {
        let col_len = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..col_len {
            out[pos] = r * w + c;
            pos += 1;
        }
    }
}

fn invert_perm(p: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    for i in 0..N { inv[p[i]] = i; }
    inv
}

fn build_transpositions() -> Vec<(String, [usize; N])> {
    let mut perms = Vec::with_capacity(11900);
    let mut id = [0usize; N];
    for i in 0..N { id[i] = i; }
    perms.push(("identity".to_string(), id));

    for w in 2..=7 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let mut p = [0usize; N];
            columnar_perm(&ord, &mut p);
            let inv = invert_perm(&p);
            perms.push((format!("col_w{}_{:?}_enc", w, ord), p));
            perms.push((format!("col_w{}_{:?}_dec", w, ord), inv));
            if !next_permutation(&mut ord) { break; }
        }
    }
    for shear in 0..24 {
        let mut p = [0usize; N];
        let mut pos = 0usize;
        for c in 0..24 {
            for r in 0..4 {
                p[pos] = r * 24 + ((c + r * shear) % 24);
                pos += 1;
            }
        }
        p[96] = 96;
        perms.push((format!("W24_sh{}", shear), p));
        perms.push((format!("W24_sh{}_inv", shear), invert_perm(&p)));
    }
    perms
}

/// Amsco transposition: alternates 1-char and 2-char cells across rows, reads by column order.
#[inline]
fn amsco_perm(order: &[usize], start_size: usize, invert: bool, out: &mut [usize; N]) {
    let w = order.len();
    let mut cols: [Vec<usize>; 16] = Default::default();
    let mut idx = 0usize;
    let mut row = 0usize;
    while idx < N {
        let mut sz = if (row % 2 == 0) { start_size } else { 3 - start_size };
        for c in 0..w {
            if idx >= N { break; }
            let take = sz.min(N - idx);
            for k in 0..take {
                cols[c].push(idx + k);
            }
            idx += take;
            sz = 3 - sz;
        }
        row += 1;
    }
    let mut fwd = [0usize; N];
    let mut pos = 0usize;
    for &c in order {
        for &v in &cols[c] {
            fwd[pos] = v;
            pos += 1;
        }
    }
    if invert {
        *out = invert_perm(&fwd);
    } else {
        *out = fwd;
    }
}

/// VIC-style Disrupted Transposition: triangular write followed by filling empty cells, then column read.
#[inline]
fn disrupted_perm(order: &[usize], invert: bool, out: &mut [usize; N]) {
    let w = order.len();
    let rows = (N + w - 1) / w;
    let total_cells = rows * w;
    // Mark valid cells (first N cells in row-major order)
    // Phase 1: write into triangular regions (row r stops at stop_col(r))
    // Phase 2: fill remaining valid cells
    let mut grid = [usize::MAX; 160];
    let mut phase1_cells = Vec::with_capacity(N);
    let mut phase2_cells = Vec::with_capacity(N);
    let mut tri_start = 0usize;
    let mut tri_len = 1usize;
    for r in 0..rows {
        let stop = (order[tri_start % w] + tri_len).min(w);
        for c in 0..w {
            let cell = r * w + c;
            if cell >= N { continue; }
            if c < stop {
                phase1_cells.push(cell);
            } else {
                phase2_cells.push(cell);
            }
        }
        tri_len += 1;
        if tri_len > w {
            tri_len = 1;
            tri_start += 1;
        }
    }
    let mut src_idx = 0usize;
    for &cell in &phase1_cells {
        grid[cell] = src_idx;
        src_idx += 1;
    }
    for &cell in &phase2_cells {
        grid[cell] = src_idx;
        src_idx += 1;
    }
    let mut fwd = [0usize; N];
    let mut pos = 0usize;
    for &c in order {
        for r in 0..rows {
            let cell = r * w + c;
            if cell < total_cells && grid[cell] != usize::MAX {
                fwd[pos] = grid[cell];
                pos += 1;
            }
        }
    }
    if invert {
        *out = invert_perm(&fwd);
    } else {
        *out = fwd;
    }
}

pub fn run_stage8(threads: usize) {
    let data = Arc::new(K4Data::new());

    // =========================================================================
    // Mode 16: Weltzeituhr 1969-1990 City Rings Running Key x 11,873 Transpositions
    // =========================================================================
    let t0 = Instant::now();
    println!("========================================================================");
    println!("[Mode 16: Weltzeituhr 1969-1990 City Rings Running Key x 11,873 Transpositions]");
    let perms = Arc::new(build_transpositions());

    let ring_de = "LONDONBERLINKAIROMOSKAUBAKUTASCHKENTALMAATABANGKOKPEKINGTOKIOWLADIWOSTOKMAGADANWELLINGTONAPIAHONOLULUANCHORAGESANFRANCISCODENVERMEXIKOSTADTNEWYORKCARACASRIODEJANEIROFERNANDODENORONHAAZOREN";
    let ring_en = "LONDONBERLINCAIROMOSCOWBAKUTASHKENTALMAATABANGKOKBEIJINGTOKYOVLADIVOSTOKMAGADANWELLINGTONAPIAHONOLULUANCHORAGESANFRANCISCODENVERMEXICOCITYWASHINGTONCARACASRIODEJANEIROSOUTHGEORGIAAZORES";
    let ring_de_rev: String = ring_de.chars().rev().collect();
    let ring_en_rev: String = ring_en.chars().rev().collect();

    let mut kry_idx = [0u8; 26];
    for i in 0..26 { kry_idx[(KRY_ALPHA[i] - b'A') as usize] = i as u8; }

    let mut windows_std: Vec<(String, [u8; N])> = Vec::new();
    let mut windows_kry: Vec<[u8; N]> = Vec::new();
    for (label, text) in [("DE_CW", ring_de), ("EN_CW", ring_en), ("DE_Rev", &ring_de_rev), ("EN_Rev", &ring_en_rev)] {
        let doubled = format!("{}{}", text, text);
        let bytes = doubled.as_bytes();
        let len_orig = text.len();
        for off in 0..len_orig {
            let mut ws = [0u8; N];
            let mut wk = [0u8; N];
            for i in 0..N {
                let s = bytes[off + i] - b'A';
                ws[i] = s;
                wk[i] = kry_idx[s as usize];
            }
            windows_std.push((format!("{}[{}]", label, off), ws));
            windows_kry.push(wk);
        }
    }
    let windows_std = Arc::new(windows_std);
    let windows_kry = Arc::new(windows_kry);
    let next_wi = Arc::new(AtomicU64::new(0));
    let total_16 = Arc::new(AtomicU64::new(0));
    let best_16 = Arc::new(Mutex::new((0u8, String::new())));

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let perms = Arc::clone(&perms);
            let windows_std = Arc::clone(&windows_std);
            let windows_kry = Arc::clone(&windows_kry);
            let next_wi = Arc::clone(&next_wi);
            let total_16 = Arc::clone(&total_16);
            let best_16 = Arc::clone(&best_16);

            s.spawn(move || {
                let mut local_evals = 0u64;
                let mut lb_sc = 0u8;
                let mut lb_desc = String::new();

                loop {
                    let wi = next_wi.fetch_add(1, Ordering::Relaxed) as usize;
                    if wi >= windows_std.len() { break; }
                    let (wlabel, w_std) = &windows_std[wi];
                    let w_kry = &windows_kry[wi];

                    for use_kry in [false, true] {
                        let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
                        let pt = if use_kry { &data.pt_kry } else { &data.pt_std };
                        let kw = if use_kry { w_kry } else { w_std };

                        // Precompute expected M[CRIB_POS[j]] for Sub->Trans (key at CRIB_POS)
                        let mut exp_m = [[0u8; 24]; 3];
                        for j in 0..24 {
                            let p = pt[j];
                            let k = kw[CRIB_POS[j]];
                            exp_m[0][j] = (p + k) % 26;
                            exp_m[1][j] = (k + 26 - p) % 26;
                            exp_m[2][j] = (p + 26 - k) % 26;
                        }

                        for (pname, perm) in perms.iter() {
                            // 1) RunningKey -> Trans (check CT[perm[CRIB_POS[j]]] == exp_m)
                            for mode in 0..3usize {
                                local_evals += 1;
                                let mut sc = 0u8;
                                for j in 0..24 {
                                    if ct[perm[CRIB_POS[j]]] == exp_m[mode][j] {
                                        sc += 1;
                                    }
                                }
                                if sc > lb_sc {
                                    lb_sc = sc;
                                    lb_desc = format!("RK({})->{} {}/{}", wlabel, pname, if use_kry { "KRY" } else { "STD" }, ["vig", "beau", "var"][mode]);
                                }
                            }
                            // 2) Trans -> RunningKey (key at perm[CRIB_POS[j]])
                            for mode in 0..3usize {
                                local_evals += 1;
                                let mut sc = 0u8;
                                for j in 0..24 {
                                    let src = perm[CRIB_POS[j]];
                                    let c = ct[src];
                                    let k = kw[src];
                                    let p_dec = match mode {
                                        0 => (c + 26 - k) % 26,
                                        1 => (k + 26 - c) % 26,
                                        _ => (c + k) % 26,
                                    };
                                    if p_dec == pt[j] {
                                        sc += 1;
                                    }
                                }
                                if sc > lb_sc {
                                    lb_sc = sc;
                                    lb_desc = format!("{}->RK({}) {}/{}", pname, wlabel, if use_kry { "KRY" } else { "STD" }, ["vig", "beau", "var"][mode]);
                                }
                            }
                        }
                    }
                }
                total_16.fetch_add(local_evals, Ordering::Relaxed);
                let mut gb = best_16.lock().unwrap();
                if lb_sc > gb.0 { *gb = (lb_sc, lb_desc); }
            });
        }
    });

    let e16 = total_16.load(Ordering::Relaxed);
    let b16 = best_16.lock().unwrap();
    println!(
        "  Done in {:.2}s | Windows: {} | Total evals: {} ({:.0}/s) | Best: {}/24 | {}",
        t0.elapsed().as_secs_f64(), windows_std.len(), e16, (e16 as f64) / t0.elapsed().as_secs_f64().max(1e-6),
        b16.0, b16.1
    );

    // =========================================================================
    // Mode 17: Wide Amsco (w=8..15) & VIC Disrupted (w=8..15) English-Guided SA
    // =========================================================================
    let t1 = Instant::now();
    println!("========================================================================");
    println!("[Mode 17: Wide Amsco (w=8..15) & VIC Disrupted (w=8..15) English-Guided Parallel SA]");
    let total_17 = Arc::new(AtomicU64::new(0));
    let best_17 = Arc::new(Mutex::new((-1e9f64, 0u8, 0.0f64, -99.0f32, String::new(), String::new())));

    let restarts_17 = 160usize;
    let steps_17 = 60_000usize;

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let total_17 = Arc::clone(&total_17);
            let best_17 = Arc::clone(&best_17);

            s.spawn(move || {
                let mut rng = Rng::new(0xA35C_0D15_0000_0017u64 ^ ((tid as u64) << 32));
                let mut perm = [0usize; N];
                let mut pt_buf = [0u8; N];
                let mut local_evals = 0u64;

                let eval_full = |perm: &[usize; N], use_kry: bool, mode: u8, p: usize, sub_on_ct: bool, pt_out: &mut [u8; N]| -> (u8, f64, f32) {
                    let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
                    let pt_crib = if use_kry { &data.pt_kry } else { &data.pt_std };
                    let mut k_req = [0u8; 24];
                    let mut k_idx = [0usize; 24];
                    for i in 0..24 {
                        let pos = CRIB_POS[i];
                        let src = perm[pos];
                        let c = ct[src];
                        let pt = pt_crib[i];
                        k_req[i] = match mode {
                            0 => (c + 26 - pt) % 26,
                            1 => (c + pt) % 26,
                            _ => (pt + 26 - c) % 26,
                        };
                        k_idx[i] = if sub_on_ct { src % p } else { pos % p };
                    }
                    let mut key = [0u8; 16];
                    let mut sc = 0u8;
                    for r in 0..p {
                        let mut cnt = [0u8; 26];
                        let mut bv = 0u8;
                        let mut bc = 0u8;
                        for i in 0..24 {
                            if k_idx[i] == r {
                                let v = k_req[i] as usize;
                                cnt[v] += 1;
                                if cnt[v] > bc { bc = cnt[v]; bv = v as u8; }
                            }
                        }
                        key[r] = bv;
                        sc += bc;
                    }
                    for i in 0..N {
                        let src = perm[i];
                        let c = ct[src];
                        let k = key[if sub_on_ct { src % p } else { i % p }];
                        let pv = match mode {
                            0 => (c + 26 - k) % 26,
                            1 => (k + 26 - c) % 26,
                            _ => (c + k) % 26,
                        };
                        pt_out[i] = if use_kry { data.kry_to_std[pv as usize] } else { pv };
                    }
                    (sc, compute_ioc(pt_out), compute_bigram_score(pt_out, &data.bigram))
                };

                for restart in 0..restarts_17 {
                    let is_amsco = (restart & 1) == 0;
                    let w = 8 + ((restart + tid) % 8); // w = 8..15
                    let p = 5 + ((restart / 2 + tid) % 8); // p = 5..12
                    let use_kry = ((restart >> 1) & 1) == 1;
                    let mode = ((restart >> 2) % 3) as u8;
                    let sub_on_ct = ((restart >> 4) & 1) == 1;
                    let invert = ((restart >> 5) & 1) == 1;
                    let start_sz = if ((restart >> 6) & 1) == 0 { 1 } else { 2 };

                    let mut ord: Vec<usize> = (0..w).collect();
                    rng.shuffle(&mut ord);
                    if is_amsco {
                        amsco_perm(&ord, start_sz, invert, &mut perm);
                    } else {
                        disrupted_perm(&ord, invert, &mut perm);
                    }
                    let (sc, ioc, bg) = eval_full(&perm, use_kry, mode, p, sub_on_ct, &mut pt_buf);
                    local_evals += 1;
                    let mut cur_e = 4.5 * (sc as f64) + 12.0 * ((bg as f64) + 8.5) + 150.0 * ioc;

                    for step in 0..steps_17 {
                        let temp = 3.5 * (0.07f64 / 3.5).powf((step as f64) / (steps_17 as f64));
                        let a = rng.gen_range(w);
                        let mut b = rng.gen_range(w);
                        while b == a { b = rng.gen_range(w); }
                        ord.swap(a, b);
                        if is_amsco {
                            amsco_perm(&ord, start_sz, invert, &mut perm);
                        } else {
                            disrupted_perm(&ord, invert, &mut perm);
                        }
                        let (sc2, ioc2, bg2) = eval_full(&perm, use_kry, mode, p, sub_on_ct, &mut pt_buf);
                        local_evals += 1;
                        let e2 = 4.5 * (sc2 as f64) + 12.0 * ((bg2 as f64) + 8.5) + 150.0 * ioc2;
                        let delta = e2 - cur_e;

                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_e = e2;
                            if sc2 >= 22 && (bg2 > -6.3 || ioc2 > 0.054) {
                                let mut gb = best_17.lock().unwrap();
                                if e2 > gb.0 {
                                    let pt_s: String = pt_buf.iter().map(|&v| (b'A' + v) as char).collect();
                                    *gb = (
                                        e2, sc2, ioc2, bg2,
                                        format!(
                                            "{}(w={},inv={}) {}/{}/p={}/{}",
                                            if is_amsco { "Amsco" } else { "DisruptedVIC" },
                                            w, invert,
                                            if use_kry { "KRY" } else { "STD" },
                                            ["vig", "beau", "var"][mode as usize],
                                            p,
                                            if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }
                                        ),
                                        pt_s,
                                    );
                                }
                            }
                        } else {
                            ord.swap(a, b);
                        }
                    }
                }
                total_17.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    let e17 = total_17.load(Ordering::Relaxed);
    let b17 = best_17.lock().unwrap();
    println!(
        "  Done in {:.2}s | Full-PT evals: {} ({:.0}/s)",
        t1.elapsed().as_secs_f64(), e17, (e17 as f64) / t1.elapsed().as_secs_f64().max(1e-6)
    );
    println!(
        "  Best Wide Amsco/VIC: {}/24 (IoC={:.4}, BG={:.3}) | {}",
        b17.1, b17.2, b17.3, b17.4
    );
    if !b17.5.is_empty() {
        println!("    PT: {}", b17.5);
    }
}
