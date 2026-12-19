//! Mode 6: Massive 3-Stage Non-Periodic Sandwich Exhaustive Search:
//!   Inner PT-Autokey / CT-Autokey (L = 1..9, STD/KRY x Vig/Beau/Var)
//!     --> Middle Transposition (Columnar w=2..7 all 11,820 enc/dec + Weltzeituhr 48)
//!       --> Outer PolySub2 (120 Kryptos/Weltzeituhr/Berlin/Carter keywords x 6 modes = 720 outer layers)
//!
//! Total search space: 720 outer layers x 11,868 transpositions x 9 lags x 6 modes x 2 (PT/CT)
//! = ~920 MILLION exact, primer-free 3-stage sandwich configurations!

use crate::common::{K4Data, CRIB_POS, KRY_ALPHA, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const OUTER_KEYWORDS: &[&str] = &[
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
    "EAST", "NORTHEAST", "EASTNORTHEAST", "WELTZEITUHR", "URANIA", "ALEXANDERPLATZ",
    "ERICHJOHN", "MENGENLEHREUHR", "BINNINGER", "KURFURSTENDAMM", "BRANDENBURG",
    "SHADOW", "FORCES", "INVISIBLE", "VIRTUALLY", "LUCID", "MEMORY", "POSITION",
    "COMPASS", "LODESTONE", "MAGNETIC", "FIELD", "LANGLEY", "VIRGINIA", "LAYERTWO",
    "IDBYROWS", "ILLUSION", "IQLUSION", "UNDERGROUND", "UNDERGRUUND", "DESPARATLY",
    "CARTER", "HOWARD", "TUTANKHAMUN", "EGYPT", "TOMB", "SANBORN", "SCHEIDT",
    "WEBSTER", "HILL", "YAR", "RAY", "DYAHR", "MATRIX", "MASK", "DISGUISE",
    "SECRET", "POWER", "POINT", "WALL", "BERLINWALL", "MAUERFALL", "DIEWENDE",
    "WORLDCLOCK", "WORLDTIME", "TIMEZONE", "GREENWICH", "MERIDIAN", "ROTUNDA",
    "WASHINGTON", "NEWYORK", "LONDON", "PARIS", "MOSKAU", "MOSCOW", "LENINGRAD",
    "PRAG", "WARSCHAU", "PEKING", "TOKIO", "HAVANNA", "KAIRO", "SYDNEY", "HONOLULU",
    "ANCHORAGE", "REYKJAVIK", "WELLINGTON", "FERNSEHTURM", "REICHSTAG", "CHECKPOINT",
    "CHARLIE", "POTSDAMER", "TIERGARTEN", "EUROPACENTER", "NORMALUHR", "SONNENSYSTEM",
    "PLANETEN", "TWENTYFOUR", "SIXHOURS", "NOVEMBER", "OCTOBER", "FREEDOM", "COLDWAR",
    "ENIGMA", "AGENCY", "CIA", "COPPER", "GRANITE", "PETRIFIED", "ANTIPODES",
    "CYRILLIC", "MORSE", "SOS", "LIGHT", "DARK", "SHADING", "NUANCE", "SUBTLE",
    "CANDLE", "FLAME", "MIST", "CHAMBER", "WONDERFUL", "THINGS",
];

fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 {
            return false;
        }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] {
        j -= 1;
    }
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
    for i in 0..N {
        inv[p[i]] = i;
    }
    inv
}

fn build_all_transpositions() -> Vec<(String, [usize; N])> {
    let mut perms = Vec::with_capacity(11900);
    // Identity (for sanity / 2-stage)
    let mut id = [0usize; N];
    for i in 0..N {
        id[i] = i;
    }
    perms.push(("identity".to_string(), id));

    for w in 2..=7 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let p = columnar_perm(&ord);
            let inv = invert_perm(&p);
            perms.push((format!("col_w{}_{:?}_enc", w, ord), p));
            perms.push((format!("col_w{}_{:?}_dec", w, ord), inv));
            if !next_permutation(&mut ord) {
                break;
            }
        }
    }
    // Add Weltzeituhr 4x24 shears
    for shear in 0..24 {
        let mut p = [0usize; N];
        let mut pos = 0usize;
        for c in 0..24 {
            for r in 0..4 {
                let src_c = (c + r * shear) % 24;
                p[pos] = r * 24 + src_c;
                pos += 1;
            }
        }
        p[96] = 96;
        perms.push((format!("Weltzeituhr_sh{}", shear), p));
        perms.push((format!("Weltzeituhr_sh{}_inv", shear), invert_perm(&p)));
    }
    perms
}

struct OuterLayer {
    desc: String,
    m_std: [u8; N],
    m_kry: [u8; N],
}

fn build_outer_layers(data: &K4Data) -> Vec<OuterLayer> {
    let mut layers = Vec::with_capacity(OUTER_KEYWORDS.len() * 6);
    let mut kry_idx = [0u8; 26];
    for i in 0..26 {
        kry_idx[(KRY_ALPHA[i] - b'A') as usize] = i as u8;
    }

    for &kw in OUTER_KEYWORDS {
        let kb = kw.as_bytes();
        let klen = kb.len();
        for use_kry in [false, true] {
            let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
            for mode in 0..3u8 {
                let mut m_std = [0u8; N];
                let mut m_kry = [0u8; N];
                for i in 0..N {
                    let k_std = kb[i % klen] - b'A';
                    let k = if use_kry { kry_idx[k_std as usize] } else { k_std };
                    let c = ct[i];
                    let mv = match mode {
                        0 => (c + 26 - k) % 26, // peel Vig
                        1 => (k + 26 - c) % 26, // peel Beau
                        _ => (c + k) % 26,      // peel Var
                    };
                    let s = if use_kry { data.kry_to_std[mv as usize] } else { mv };
                    m_std[i] = s;
                    m_kry[i] = kry_idx[s as usize];
                }
                layers.push(OuterLayer {
                    desc: format!(
                        "{}/{}/{}",
                        if use_kry { "KRY" } else { "STD" },
                        ["vig", "beau", "var"][mode as usize],
                        kw
                    ),
                    m_std,
                    m_kry,
                });
            }
        }
    }
    layers
}

pub fn run_sandwich_autokey(threads: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let perms = Arc::new(build_all_transpositions());
    let outers = Arc::new(build_outer_layers(&data));
    let next_outer = Arc::new(AtomicU64::new(0));
    let total_evals = Arc::new(AtomicU64::new(0));
    let perfect_hits = Arc::new(Mutex::new(Vec::<String>::new()));
    let best_ratio = Arc::new(Mutex::new((0.0f64, String::new())));

    println!("========================================================================");
    println!("[Mode 6: 3-Stage Non-Periodic Sandwich (Autokey -> Trans -> PolySub2)]");
    println!(
        "  Threads={} | Outer layers={} | Transpositions={} | Lags=1..8 x 6 modes x PT/CT",
        threads,
        outers.len(),
        perms.len()
    );

    // Precompute expected PT-Autokey target values for each (use_kry, mode, lag)
    // Valid crib indices for lag L: ENE [L..13] and BC [13+L..24]
    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let perms = Arc::clone(&perms);
            let outers = Arc::clone(&outers);
            let next_outer = Arc::clone(&next_outer);
            let total_evals = Arc::clone(&total_evals);
            let perfect_hits = Arc::clone(&perfect_hits);
            let best_ratio = Arc::clone(&best_ratio);

            s.spawn(move || {
                let mut local_evals = 0u64;
                let mut local_best_r = 0.0f64;
                let mut local_best_desc = String::new();

                loop {
                    let oi = next_outer.fetch_add(1, Ordering::Relaxed) as usize;
                    if oi >= outers.len() {
                        break;
                    }
                    let outer = &outers[oi];

                    for use_kry in [false, true] {
                        let m_arr = if use_kry { &outer.m_kry } else { &outer.m_std };
                        let pt_arr = if use_kry { &data.pt_kry } else { &data.pt_std };

                        // Precompute PT-Autokey expected M[CRIB_POS[j]] for all L=1..8, mode=0..3
                        let mut exp_pt = [[[0u8; 24]; 3]; 9];
                        for lag in 1..=8 {
                            for j in 0..24 {
                                let in_ene = j >= lag && j < 13;
                                let in_bc = j >= 13 + lag;
                                if in_ene || in_bc {
                                    let p_cur = pt_arr[j];
                                    let p_prev = pt_arr[j - lag];
                                    exp_pt[lag][0][j] = (p_cur + p_prev) % 26;
                                    exp_pt[lag][1][j] = (p_prev + 26 - p_cur) % 26;
                                    exp_pt[lag][2][j] = (p_cur + 26 - p_prev) % 26;
                                }
                            }
                        }

                        for (pname, perm) in perms.iter() {
                            // Extract M at the 24 crib positions
                            let mut mc = [0u8; 24];
                            for j in 0..24 {
                                mc[j] = m_arr[perm[CRIB_POS[j]]];
                            }

                            for lag in 1..=8 {
                                let n_eq = 24 - 2 * lag;
                                // 1) PT-Autokey -> Trans -> Outer
                                for mode in 0..3usize {
                                    local_evals += 1;
                                    let target = &exp_pt[lag][mode];
                                    let mut hits = 0usize;
                                    for j in lag..13 {
                                        if mc[j] == target[j] {
                                            hits += 1;
                                        }
                                    }
                                    for j in (13 + lag)..24 {
                                        if mc[j] == target[j] {
                                            hits += 1;
                                        }
                                    }
                                    if hits == n_eq {
                                        let msg = format!(
                                            "PERFECT PT-AK({}/{}/L={}) -> {} -> Outer({}) [{}/{}]",
                                            if use_kry { "KRY" } else { "STD" },
                                            ["vig", "beau", "var"][mode],
                                            lag,
                                            pname,
                                            outer.desc,
                                            hits,
                                            n_eq
                                        );
                                        perfect_hits.lock().unwrap().push(msg);
                                    } else {
                                        let r = (hits as f64) / (n_eq as f64);
                                        if r > local_best_r && n_eq >= 10 {
                                            local_best_r = r;
                                            local_best_desc = format!(
                                                "PT-AK({}/{}/L={}) -> {} -> Outer({}) [{}/{}]",
                                                if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode],
                                                lag,
                                                pname,
                                                outer.desc,
                                                hits,
                                                n_eq
                                            );
                                        }
                                    }
                                }

                                // 2) CT-Autokey -> Trans -> Outer
                                // Needs m_prev = m_arr[perm[CRIB_POS[j] - lag]]
                                let mut m_prev = [0u8; 24];
                                for j in lag..13 {
                                    m_prev[j] = m_arr[perm[CRIB_POS[j] - lag]];
                                }
                                for j in (13 + lag)..24 {
                                    m_prev[j] = m_arr[perm[CRIB_POS[j] - lag]];
                                }
                                for mode in 0..3usize {
                                    local_evals += 1;
                                    let mut hits = 0usize;
                                    for j in lag..13 {
                                        let p = pt_arr[j];
                                        let mp = m_prev[j];
                                        let pred = match mode {
                                            0 => (p + mp) % 26,
                                            1 => (mp + 26 - p) % 26,
                                            _ => (p + 26 - mp) % 26,
                                        };
                                        if mc[j] == pred {
                                            hits += 1;
                                        }
                                    }
                                    for j in (13 + lag)..24 {
                                        let p = pt_arr[j];
                                        let mp = m_prev[j];
                                        let pred = match mode {
                                            0 => (p + mp) % 26,
                                            1 => (mp + 26 - p) % 26,
                                            _ => (p + 26 - mp) % 26,
                                        };
                                        if mc[j] == pred {
                                            hits += 1;
                                        }
                                    }
                                    if hits == n_eq {
                                        let msg = format!(
                                            "PERFECT CT-AK({}/{}/L={}) -> {} -> Outer({}) [{}/{}]",
                                            if use_kry { "KRY" } else { "STD" },
                                            ["vig", "beau", "var"][mode],
                                            lag,
                                            pname,
                                            outer.desc,
                                            hits,
                                            n_eq
                                        );
                                        perfect_hits.lock().unwrap().push(msg);
                                    } else {
                                        let r = (hits as f64) / (n_eq as f64);
                                        if r > local_best_r && n_eq >= 10 {
                                            local_best_r = r;
                                            local_best_desc = format!(
                                                "CT-AK({}/{}/L={}) -> {} -> Outer({}) [{}/{}]",
                                                if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode],
                                                lag,
                                                pname,
                                                outer.desc,
                                                hits,
                                                n_eq
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                total_evals.fetch_add(local_evals, Ordering::Relaxed);
                let mut br = best_ratio.lock().unwrap();
                if local_best_r > br.0 {
                    *br = (local_best_r, local_best_desc);
                }
            });
        }
    });

    let evals = total_evals.load(Ordering::Relaxed);
    let secs = t0.elapsed().as_secs_f64();
    let ph = perfect_hits.lock().unwrap();
    let br = best_ratio.lock().unwrap();
    println!(
        "  Done in {:.2}s | Total 3-stage evals: {} ({:.0}/s)",
        secs,
        evals,
        (evals as f64) / secs.max(1e-6)
    );
    println!("  Perfect hits: {}", ph.len());
    for h in ph.iter().take(10) {
        println!("    {}", h);
    }
    println!("  Best partial (n_eq>=10): {:.4} | {}", br.0, br.1);
}
