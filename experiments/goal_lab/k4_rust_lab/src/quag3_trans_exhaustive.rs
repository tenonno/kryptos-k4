//! Mode 12: Exhaustive 16-Thread Search of:
//!   A. 60 Themed Keyed Alphabets (Quagmire III) x 11,873 Transpositions (Col w=2..7 + Weltzeituhr)
//!      x Periodic p=2..12 x Vig/Beau/Var x Both Orders = ~470 MILLION exact configs!
//!   B. All 73 Non-Crib 1-Null Removals (97 -> 96 exact rectangle: 4x24, 24x4, 8x12, 12x8, 6x16, 16x6)
//!      x K3-Style 1- & 2-Stage Matrix Rotations & Weltzeituhr 4x24 Cylinder Shears
//!      x Periodic p=2..12 x 6 modes x Both Orders!

use crate::common::{compute_bigram_score, compute_ioc, K4Data, CRIB_POS, KRY_ALPHA, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const QUAG3_KEYWORDS: &[&str] = &[
    "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK", "EASTNORTHEAST",
    "WELTZEITUHR", "URANIA", "ALEXANDERPLATZ", "ERICHJOHN", "MENGENLEHREUHR",
    "BINNINGER", "KURFURSTENDAMM", "BRANDENBURG", "SHADOW", "FORCES", "INVISIBLE",
    "LUCID", "MEMORY", "COMPASS", "LODESTONE", "MAGNETIC", "LANGLEY", "LAYERTWO",
    "IDBYROWS", "ILLUSION", "IQLUSION", "UNDERGROUND", "DESPARATLY", "CARTER",
    "TUTANKHAMUN", "SANBORN", "SCHEIDT", "WEBSTER", "HILL", "YAR", "RAY", "MATRIX",
    "SECRET", "POWER", "POINT", "BERLINWALL", "MAUERFALL", "DIEWENDE", "WORLDCLOCK",
    "WORLDTIME", "TIMEZONE", "GREENWICH", "MERIDIAN", "WASHINGTON", "NEWYORK",
    "LONDON", "PARIS", "MOSKAU", "LENINGRAD", "PRAG", "WARSCHAU", "PEKING", "TOKIO",
    "FERNSEHTURM",
];

fn make_keyed_alpha(kw: &str) -> ([u8; 26], [u8; 26]) {
    let mut alpha = [0u8; 26];
    let mut seen = [false; 26];
    let mut idx = 0usize;
    for &b in kw.as_bytes() {
        let v = (b - b'A') as usize;
        if !seen[v] {
            seen[v] = true;
            alpha[idx] = v as u8;
            idx += 1;
        }
    }
    for v in 0..26 {
        if !seen[v] {
            alpha[idx] = v as u8;
            idx += 1;
        }
    }
    let mut pos = [0u8; 26];
    for i in 0..26 {
        pos[alpha[i] as usize] = i as u8;
    }
    (alpha, pos)
}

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

fn columnar_perm(order: &[usize]) -> [usize; N] {
    let w = order.len();
    let full_rows = N / w;
    let rem = N % w;
    let mut out = [0usize; N];
    let mut pos = 0usize;
    for &c in order {
        let col_len = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..col_len {
            out[pos] = r * w + c;
            pos += 1;
        }
    }
    out
}

fn invert_perm(p: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    for i in 0..N { inv[p[i]] = i; }
    inv
}

fn build_transpositions() -> Vec<(String, [usize; N])> {
    let mut perms = Vec::with_capacity(11900);
    for w in 2..=7 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let p = columnar_perm(&ord);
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

#[inline(always)]
fn score_periodic_generic(
    ct: &[u8],
    pt_crib: &[u8; 24],
    crib_pos: &[usize; 24],
    perm: &[usize],
    mode: u8,
    p: usize,
    sub_on_ct: bool,
) -> (u8, u8) {
    let mut k_req = [0u8; 24];
    let mut k_idx = [0usize; 24];
    for i in 0..24 {
        let pos = crib_pos[i];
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
    let mut total_sc = 0u8;
    let mut cv_hits = 0u8;
    for r in 0..p {
        let mut cnt = [0u8; 26];
        let mut ecnt = [0u8; 26];
        let mut has_ene = false;
        let mut mc = 0u8;
        for i in 0..24 {
            if k_idx[i] == r {
                let v = k_req[i] as usize;
                cnt[v] += 1;
                if cnt[v] > mc { mc = cnt[v]; }
                if i < 13 { ecnt[v] += 1; has_ene = true; }
            }
        }
        total_sc += mc;
        if has_ene {
            let mut bv = 0usize;
            let mut bec = 0u8;
            for v in 0..26 {
                if ecnt[v] > bec { bec = ecnt[v]; bv = v; }
            }
            for i in 13..24 {
                if k_idx[i] == r && k_req[i] as usize == bv { cv_hits += 1; }
            }
        }
    }
    (total_sc, cv_hits)
}

pub fn run_quag3_and_null96(threads: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let perms = Arc::new(build_transpositions());

    // --- PART A: 60 Keyed Alphabets (Quagmire III) x 11,872 Transpositions ---
    println!("========================================================================");
    println!("[Mode 12A: 60 Keyed Quagmire III Alphabets x 11,872 Transpositions Exhaustive]");
    let next_kw = Arc::new(AtomicU64::new(0));
    let hits_a = Arc::new(Mutex::new(Vec::<String>::new()));
    let best_a = Arc::new(Mutex::new((0u8, 0u8, String::new())));

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let perms = Arc::clone(&perms);
            let next_kw = Arc::clone(&next_kw);
            let hits_a = Arc::clone(&hits_a);
            let best_a = Arc::clone(&best_a);

            s.spawn(move || {
                let mut lb_sc = 0u8;
                let mut lb_cv = 0u8;
                let mut lb_desc = String::new();
                loop {
                    let ki = next_kw.fetch_add(1, Ordering::Relaxed) as usize;
                    if ki >= QUAG3_KEYWORDS.len() { break; }
                    let kw = QUAG3_KEYWORDS[ki];
                    let (_alpha, pos_map) = make_keyed_alpha(kw);
                    let mut ct_q = [0u8; N];
                    for i in 0..N { ct_q[i] = pos_map[data.ct_std[i] as usize]; }
                    let mut pt_q = [0u8; 24];
                    for i in 0..24 { pt_q[i] = pos_map[data.pt_std[i] as usize]; }

                    for (pname, perm) in perms.iter() {
                        for mode in 0..3u8 {
                            for sub_on_ct in [false, true] {
                                for p in 2..=12 {
                                    let (sc, cv) = score_periodic_generic(&ct_q, &pt_q, &CRIB_POS, perm, mode, p, sub_on_ct);
                                    if sc == 24 {
                                        let msg = format!(
                                            "24/24 CV={}/11 | Q3({})/{}/p={}/{} + {}",
                                            cv, kw, ["vig", "beau", "var"][mode as usize], p,
                                            if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }, pname
                                        );
                                        let mut h = hits_a.lock().unwrap();
                                        if h.len() < 20 { h.push(msg); }
                                    }
                                    if sc > lb_sc || (sc == lb_sc && cv > lb_cv) {
                                        lb_sc = sc; lb_cv = cv;
                                        lb_desc = format!(
                                            "Q3({})/{}/p={}/{} + {}",
                                            kw, ["vig", "beau", "var"][mode as usize], p,
                                            if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }, pname
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                let mut gb = best_a.lock().unwrap();
                if lb_sc > gb.0 || (lb_sc == gb.0 && lb_cv > gb.1) {
                    *gb = (lb_sc, lb_cv, lb_desc);
                }
            });
        }
    });

    let secs_a = t0.elapsed().as_secs_f64();
    let ha = hits_a.lock().unwrap();
    let ba = best_a.lock().unwrap();
    println!(
        "  Done in {:.2}s | Configs: ~{} | 24/24 hits: {} | Best: {}/24 (CV={}/11) {}",
        secs_a,
        (QUAG3_KEYWORDS.len() as u64) * (perms.len() as u64) * 66,
        ha.len(), ba.0, ba.1, ba.2
    );
    for h in ha.iter().take(5) { println!("    {}", h); }

    // --- PART B: All 73 Non-Crib 1-Null Removals -> 96-Char Exact Rectangles ---
    let t1 = Instant::now();
    println!("========================================================================");
    println!("[Mode 12B: All 73 Non-Crib 1-Null Removals -> 96-Char Exact Rectangles (4x24, 8x12, 6x16)]");

    // Generate 96-char matrix rotations (1-stage and 2-stage) & Weltzeituhr 4x24 shears
    let shapes96: &[(usize, usize)] = &[(4, 24), (24, 4), (8, 12), (12, 8), (6, 16), (16, 6), (3, 32), (32, 3)];
    let rot90_96 = |v: &[usize; 96], r: usize, c: usize, cw: bool| -> [usize; 96] {
        let mut out = [0usize; 96];
        let mut idx = 0;
        if cw {
            for col in 0..c {
                for row in (0..r).rev() {
                    out[idx] = v[row * c + col];
                    idx += 1;
                }
            }
        } else {
            for col in (0..c).rev() {
                for row in 0..r {
                    out[idx] = v[row * c + col];
                    idx += 1;
                }
            }
        }
        out
    };

    let mut perms96: Vec<(String, [usize; 96])> = Vec::new();
    let mut base96 = [0usize; 96];
    for i in 0..96 { base96[i] = i; }
    for &(r1, c1) in shapes96 {
        for cw1 in [true, false] {
            let p1 = rot90_96(&base96, r1, c1, cw1);
            perms96.push((format!("{}x{}_{}", r1, c1, if cw1 { "cw" } else { "ccw" }), p1));
            for &(r2, c2) in shapes96 {
                for cw2 in [true, false] {
                    let p2 = rot90_96(&p1, r2, c2, cw2);
                    perms96.push((format!("{}x{}_{}->{}x{}_{}", r1, c1, if cw1 { "cw" } else { "ccw" }, r2, c2, if cw2 { "cw" } else { "ccw" }), p2));
                }
            }
        }
    }
    // Add Weltzeituhr 4x24 shears on 96 chars
    for sh in 0..24 {
        let mut p = [0usize; 96];
        let mut pos = 0;
        for c in 0..24 {
            for r in 0..4 {
                p[pos] = r * 24 + ((c + r * sh) % 24);
                pos += 1;
            }
        }
        perms96.push((format!("W96_sh{}", sh), p));
        let mut inv = [0usize; 96];
        for i in 0..96 { inv[p[i]] = i; }
        perms96.push((format!("W96_sh{}_inv", sh), inv));
    }

    let perms96 = Arc::new(perms96);
    let non_crib_pos: Vec<usize> = (0..N).filter(|p| !CRIB_POS.contains(p)).collect();
    let non_crib_pos = Arc::new(non_crib_pos);
    let next_ni = Arc::new(AtomicU64::new(0));
    let hits_b = Arc::new(Mutex::new(Vec::<String>::new()));
    let best_b = Arc::new(Mutex::new((0u8, 0u8, String::new())));

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let perms96 = Arc::clone(&perms96);
            let non_crib_pos = Arc::clone(&non_crib_pos);
            let next_ni = Arc::clone(&next_ni);
            let hits_b = Arc::clone(&hits_b);
            let best_b = Arc::clone(&best_b);

            s.spawn(move || {
                let mut lb_sc = 0u8;
                let mut lb_cv = 0u8;
                let mut lb_desc = String::new();
                let mut kry_idx = [0u8; 26];
                for i in 0..26 { kry_idx[(KRY_ALPHA[i] - b'A') as usize] = i as u8; }

                loop {
                    let ni = next_ni.fetch_add(1, Ordering::Relaxed) as usize;
                    if ni >= non_crib_pos.len() { break; }
                    let null_p = non_crib_pos[ni];

                    let mut ct96_std = [0u8; 96];
                    let mut ct96_kry = [0u8; 96];
                    let mut k = 0;
                    for i in 0..N {
                        if i == null_p { continue; }
                        ct96_std[k] = data.ct_std[i];
                        ct96_kry[k] = data.ct_kry[i];
                        k += 1;
                    }
                    let mut cpos96 = [0usize; 24];
                    for i in 0..24 {
                        cpos96[i] = if CRIB_POS[i] < null_p { CRIB_POS[i] } else { CRIB_POS[i] - 1 };
                    }

                    for (pname, perm) in perms96.iter() {
                        for use_kry in [false, true] {
                            let ct96 = if use_kry { &ct96_kry } else { &ct96_std };
                            let pt_c = if use_kry { &data.pt_kry } else { &data.pt_std };
                            for mode in 0..3u8 {
                                for sub_on_ct in [false, true] {
                                    for p in 2..=12 {
                                        let (sc, cv) = score_periodic_generic(ct96, pt_c, &cpos96, perm, mode, p, sub_on_ct);
                                        if sc == 24 {
                                            let msg = format!(
                                                "24/24 CV={}/11 | null@{} {} {}/{}/p={}/{}",
                                                cv, null_p, pname,
                                                if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode as usize], p,
                                                if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }
                                            );
                                            let mut h = hits_b.lock().unwrap();
                                            if h.len() < 20 { h.push(msg); }
                                        }
                                        if sc > lb_sc || (sc == lb_sc && cv > lb_cv) {
                                            lb_sc = sc; lb_cv = cv;
                                            lb_desc = format!(
                                                "null@{} {} {}/{}/p={}/{}",
                                                null_p, pname,
                                                if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode as usize], p,
                                                if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" }
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let mut gb = best_b.lock().unwrap();
                if lb_sc > gb.0 || (lb_sc == gb.0 && lb_cv > gb.1) {
                    *gb = (lb_sc, lb_cv, lb_desc);
                }
            });
        }
    });

    let secs_b = t1.elapsed().as_secs_f64();
    let hb = hits_b.lock().unwrap();
    let bb = best_b.lock().unwrap();
    let _ = (compute_bigram_score, compute_ioc); // keep imports clean
    println!(
        "  Done in {:.2}s | 73 nulls x {} perms = {} pairs (~{} configs) | 24/24 hits: {} | Best: {}/24 (CV={}/11) {}",
        secs_b,
        perms96.len(),
        73 * perms96.len(),
        (73 as u64) * (perms96.len() as u64) * 132,
        hb.len(), bb.0, bb.1, bb.2
    );
    for h in hb.iter().take(5) { println!("    {}", h); }
}
