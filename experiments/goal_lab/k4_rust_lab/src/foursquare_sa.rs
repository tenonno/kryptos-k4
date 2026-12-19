//! Mode 10: Arbitrary-Board 16-Thread Parallel SA for:
//!   A. 26-Letter 2x13 Four-Square Digraph Cipher (directly on K4, both even & odd pair alignments)
//!   B. Classic 5x5 Four-Square Cipher on ALL outer polyalphabetic layers (120 keywords x 6 modes)
//!      whose peeled intermediate text M collapses to <= 25 distinct letters!
//!
//! Both parts optimize crib matches (22/22 aligned crib chars) + full-text English bigram & IoC.

use crate::common::{compute_bigram_score, compute_ioc, K4Data, Rng, CRIB_POS, KRY_ALPHA, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const OUTER_KWS: &[&str] = &[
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

#[inline(always)]
fn eval_2x13_foursquare(
    ct_std: &[u8; N],
    pt_crib: &[u8; 24],
    pt_board: &[u8; 26],
    pos_ct1: &[u8; 26],
    pos_ct2: &[u8; 26],
    odd_align: bool,
    bigram: &[[f32; 26]; 26],
    pt_out: &mut [u8; N],
) -> (u8, f64, f32) {
    let start = if odd_align { 1usize } else { 0usize };
    if odd_align {
        pt_out[0] = ct_std[0];
    } else {
        pt_out[96] = ct_std[96];
    }
    let mut i = start;
    while i + 1 < N {
        let p1 = pos_ct1[ct_std[i] as usize] as usize;
        let p2 = pos_ct2[ct_std[i + 1] as usize] as usize;
        let r1 = p1 / 13;
        let c2 = p1 % 13;
        let r2 = p2 / 13;
        let c1 = p2 % 13;
        pt_out[i] = pt_board[r1 * 13 + c1];
        pt_out[i + 1] = pt_board[r2 * 13 + c2];
        i += 2;
    }
    let mut crib_sc = 0u8;
    for k in 0..24 {
        if pt_out[CRIB_POS[k]] == pt_crib[k] {
            crib_sc += 1;
        }
    }
    let ioc = compute_ioc(pt_out);
    let bg = compute_bigram_score(pt_out, bigram);
    (crib_sc, ioc, bg)
}

#[inline(always)]
fn eval_5x5_foursquare(
    m_25: &[u8; N],
    pt_crib_25: &[u8; 24],
    pt_board_std: &[u8; 25],
    pos_ct1: &[u8; 25],
    pos_ct2: &[u8; 25],
    odd_align: bool,
    bigram: &[[f32; 26]; 26],
    pt_out: &mut [u8; N],
) -> (u8, f64, f32) {
    let start = if odd_align { 1usize } else { 0usize };
    if odd_align {
        pt_out[0] = pt_board_std[m_25[0] as usize];
    } else {
        pt_out[96] = pt_board_std[m_25[96] as usize];
    }
    let mut i = start;
    while i + 1 < N {
        let p1 = pos_ct1[m_25[i] as usize] as usize;
        let p2 = pos_ct2[m_25[i + 1] as usize] as usize;
        let r1 = p1 / 5;
        let c2 = p1 % 5;
        let r2 = p2 / 5;
        let c1 = p2 % 5;
        pt_out[i] = pt_board_std[r1 * 5 + c1];
        pt_out[i + 1] = pt_board_std[r2 * 5 + c2];
        i += 2;
    }
    let mut crib_sc = 0u8;
    for k in 0..24 {
        if pt_out[CRIB_POS[k]] == pt_crib_25[k] {
            crib_sc += 1;
        }
    }
    let ioc = compute_ioc(pt_out);
    let bg = compute_bigram_score(pt_out, bigram);
    (crib_sc, ioc, bg)
}

struct Outer25 {
    desc: String,
    missing_ch: u8,
    m_25: [u8; N],
}

fn find_25_letter_outers(data: &K4Data) -> Vec<Outer25> {
    let mut kry_idx = [0u8; 26];
    for i in 0..26 {
        kry_idx[(KRY_ALPHA[i] - b'A') as usize] = i as u8;
    }
    let mut out = Vec::new();
    for &kw in OUTER_KWS {
        let kb = kw.as_bytes();
        let klen = kb.len();
        for use_kry in [false, true] {
            let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
            for mode in 0..3u8 {
                let mut m_std = [0u8; N];
                let mut seen = [false; 26];
                for i in 0..N {
                    let k_std = kb[i % klen] - b'A';
                    let k = if use_kry { kry_idx[k_std as usize] } else { k_std };
                    let c = ct[i];
                    let mv = match mode {
                        0 => (c + 26 - k) % 26,
                        1 => (k + 26 - c) % 26,
                        _ => (c + k) % 26,
                    };
                    let s = if use_kry { data.kry_to_std[mv as usize] } else { mv };
                    m_std[i] = s;
                    seen[s as usize] = true;
                }
                let n_uniq = seen.iter().filter(|&&x| x).count();
                if n_uniq <= 25 {
                    let missing = seen.iter().position(|&x| !x).unwrap() as u8;
                    let mut map25 = [0u8; 26];
                    let mut idx = 0u8;
                    for ch in 0..26u8 {
                        if ch == missing {
                            continue;
                        }
                        map25[ch as usize] = idx;
                        idx += 1;
                    }
                    let mut m_25 = [0u8; N];
                    for i in 0..N {
                        m_25[i] = map25[m_std[i] as usize];
                    }
                    out.push(Outer25 {
                        desc: format!(
                            "{}/{}/{} (miss={})",
                            if use_kry { "KRY" } else { "STD" },
                            ["vig", "beau", "var"][mode as usize],
                            kw,
                            (b'A' + missing) as char
                        ),
                        missing_ch: missing,
                        m_25,
                    });
                }
            }
        }
    }
    out
}

#[derive(Clone)]
struct BestFS {
    energy: f64,
    score: u8,
    ioc: f64,
    bg: f32,
    desc: String,
    pt: String,
}

fn pt_to_str(a: &[u8; N]) -> String {
    a.iter().map(|&v| (b'A' + v) as char).collect()
}

pub fn run_foursquare_sa(threads: usize, steps_2x13: usize, restarts_2x13: usize, steps_5x5: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let total_evals = Arc::new(AtomicU64::new(0));
    let best_2x13 = Arc::new(Mutex::new(BestFS {
        energy: -1e9, score: 0, ioc: 0.0, bg: -99.0, desc: String::new(), pt: String::new(),
    }));
    let best_5x5 = Arc::new(Mutex::new(BestFS {
        energy: -1e9, score: 0, ioc: 0.0, bg: -99.0, desc: String::new(), pt: String::new(),
    }));

    let outers25 = Arc::new(find_25_letter_outers(&data));
    println!("========================================================================");
    println!("[Mode 10: 26-Letter 2x13 Four-Square & Outer->5x5 Four-Square Parallel SA]");
    println!(
        "  Threads={} | 2x13 Restarts/thr={} x {} steps | 5x5 Outer25 layers={} x {} steps",
        threads, restarts_2x13, steps_2x13, outers25.len(), steps_5x5
    );

    // Precompute STD and KRYPTOS 25-letter PT boards (dropping J=9)
    let mut pt_std_25 = [0u8; 25];
    let mut pt_kry_25 = [0u8; 25];
    {
        let mut idx = 0;
        for ch in 0..26u8 {
            if ch != 9 { pt_std_25[idx] = ch; idx += 1; }
        }
        idx = 0;
        for &b in KRY_ALPHA {
            let ch = b - b'A';
            if ch != 9 { pt_kry_25[idx] = ch; idx += 1; }
        }
    }
    let mut pt_std_26 = [0u8; 26];
    for i in 0..26 { pt_std_26[i] = i as u8; }
    let pt_kry_26 = data.kry_to_std;

    // Part A: 26-letter 2x13 Four-Square directly on K4
    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let total_evals = Arc::clone(&total_evals);
            let best_2x13 = Arc::clone(&best_2x13);

            s.spawn(move || {
                let mut rng = Rng::new(0x4500_2130_0000_0010u64 ^ ((tid as u64) << 32));
                let mut pt_buf = [0u8; N];
                let mut local_evals = 0u64;

                for restart in 0..restarts_2x13 {
                    let odd_align = (restart & 1) == 1;
                    let use_kry_pt = ((restart >> 1) & 1) == 1;
                    let pt_board = if use_kry_pt { &pt_kry_26 } else { &pt_std_26 };

                    let mut b1 = [0u8; 26];
                    let mut b2 = [0u8; 26];
                    for i in 0..26 { b1[i] = i as u8; b2[i] = i as u8; }
                    rng.shuffle(&mut b1);
                    rng.shuffle(&mut b2);
                    let mut p1 = [0u8; 26];
                    let mut p2 = [0u8; 26];
                    for i in 0..26 { p1[b1[i] as usize] = i as u8; p2[b2[i] as usize] = i as u8; }

                    let (sc, ioc, bg) = eval_2x13_foursquare(&data.ct_std, &data.pt_std, pt_board, &p1, &p2, odd_align, &data.bigram, &mut pt_buf);
                    local_evals += 1;
                    let mut cur_e = 4.5 * (sc as f64) + 12.0 * ((bg as f64) + 8.5) + 140.0 * ioc;

                    for step in 0..steps_2x13 {
                        let temp = 3.5 * (0.06f64 / 3.5).powf((step as f64) / (steps_2x13 as f64));
                        let which = rng.gen_range(2);
                        let a = rng.gen_range(26);
                        let mut b = rng.gen_range(26);
                        while b == a { b = rng.gen_range(26); }

                        if which == 0 {
                            b1.swap(a, b);
                            p1[b1[a] as usize] = a as u8;
                            p1[b1[b] as usize] = b as u8;
                        } else {
                            b2.swap(a, b);
                            p2[b2[a] as usize] = a as u8;
                            p2[b2[b] as usize] = b as u8;
                        }

                        let (sc2, ioc2, bg2) = eval_2x13_foursquare(&data.ct_std, &data.pt_std, pt_board, &p1, &p2, odd_align, &data.bigram, &mut pt_buf);
                        local_evals += 1;
                        let e2 = 4.5 * (sc2 as f64) + 12.0 * ((bg2 as f64) + 8.5) + 140.0 * ioc2;
                        let delta = e2 - cur_e;

                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_e = e2;
                            if sc2 >= 20 {
                                let mut gb = best_2x13.lock().unwrap();
                                if e2 > gb.energy {
                                    *gb = BestFS {
                                        energy: e2, score: sc2, ioc: ioc2, bg: bg2,
                                        desc: format!("2x13-FS pt={} align={}", if use_kry_pt { "KRY" } else { "STD" }, if odd_align { "odd" } else { "even" }),
                                        pt: pt_to_str(&pt_buf),
                                    };
                                }
                            }
                        } else {
                            if which == 0 {
                                b1.swap(a, b);
                                p1[b1[a] as usize] = a as u8;
                                p1[b1[b] as usize] = b as u8;
                            } else {
                                b2.swap(a, b);
                                p2[b2[a] as usize] = a as u8;
                                p2[b2[b] as usize] = b as u8;
                            }
                        }
                    }
                }
                total_evals.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    // Part B: Classic 5x5 Four-Square on all <=25-letter outer layers
    let next_oi = Arc::new(AtomicU64::new(0));
    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let outers25 = Arc::clone(&outers25);
            let next_oi = Arc::clone(&next_oi);
            let total_evals = Arc::clone(&total_evals);
            let best_5x5 = Arc::clone(&best_5x5);

            s.spawn(move || {
                let mut rng = Rng::new(0x5555_4500_0000_0010u64 ^ ((tid as u64) << 32));
                let mut pt_buf = [0u8; N];
                let mut local_evals = 0u64;

                loop {
                    let oi = next_oi.fetch_add(1, Ordering::Relaxed) as usize;
                    if oi >= outers25.len() {
                        break;
                    }
                    let outer = &outers25[oi];
                    for odd_align in [false, true] {
                        for use_kry_pt in [false, true] {
                            let pt_board = if use_kry_pt { &pt_kry_25 } else { &pt_std_25 };
                            let mut b1 = [0u8; 25];
                            let mut b2 = [0u8; 25];
                            for i in 0..25 { b1[i] = i as u8; b2[i] = i as u8; }
                            rng.shuffle(&mut b1);
                            rng.shuffle(&mut b2);
                            let mut p1 = [0u8; 25];
                            let mut p2 = [0u8; 25];
                            for i in 0..25 { p1[b1[i] as usize] = i as u8; p2[b2[i] as usize] = i as u8; }

                            let (sc, ioc, bg) = eval_5x5_foursquare(&outer.m_25, &data.pt_std, pt_board, &p1, &p2, odd_align, &data.bigram, &mut pt_buf);
                            local_evals += 1;
                            let mut cur_e = 4.5 * (sc as f64) + 12.0 * ((bg as f64) + 8.5) + 140.0 * ioc;

                            for step in 0..steps_5x5 {
                                let temp = 3.2 * (0.06f64 / 3.2).powf((step as f64) / (steps_5x5 as f64));
                                let which = rng.gen_range(2);
                                let a = rng.gen_range(25);
                                let mut b = rng.gen_range(25);
                                while b == a { b = rng.gen_range(25); }

                                if which == 0 {
                                    b1.swap(a, b);
                                    p1[b1[a] as usize] = a as u8;
                                    p1[b1[b] as usize] = b as u8;
                                } else {
                                    b2.swap(a, b);
                                    p2[b2[a] as usize] = a as u8;
                                    p2[b2[b] as usize] = b as u8;
                                }

                                let (sc2, ioc2, bg2) = eval_5x5_foursquare(&outer.m_25, &data.pt_std, pt_board, &p1, &p2, odd_align, &data.bigram, &mut pt_buf);
                                local_evals += 1;
                                let e2 = 4.5 * (sc2 as f64) + 12.0 * ((bg2 as f64) + 8.5) + 140.0 * ioc2;
                                let delta = e2 - cur_e;

                                if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                                    cur_e = e2;
                                    if sc2 >= 20 {
                                        let mut gb = best_5x5.lock().unwrap();
                                        if e2 > gb.energy {
                                            *gb = BestFS {
                                                energy: e2, score: sc2, ioc: ioc2, bg: bg2,
                                                desc: format!("5x5-FS Outer({}) pt={} align={}", outer.desc, if use_kry_pt { "KRY" } else { "STD" }, if odd_align { "odd" } else { "even" }),
                                                pt: pt_to_str(&pt_buf),
                                            };
                                        }
                                    }
                                } else {
                                    if which == 0 {
                                        b1.swap(a, b);
                                        p1[b1[a] as usize] = a as u8;
                                        p1[b1[b] as usize] = b as u8;
                                    } else {
                                        b2.swap(a, b);
                                        p2[b2[a] as usize] = a as u8;
                                        p2[b2[b] as usize] = b as u8;
                                    }
                                }
                            }
                        }
                    }
                }
                total_evals.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    let evals = total_evals.load(Ordering::Relaxed);
    let secs = t0.elapsed().as_secs_f64();
    let g1 = best_2x13.lock().unwrap();
    let g2 = best_5x5.lock().unwrap();
    println!(
        "  Done in {:.2}s | Total Four-Square evals: {} ({:.0}/s)",
        secs,
        evals,
        (evals as f64) / secs.max(1e-6)
    );
    println!(
        "  Best 2x13 FS: {}/24 (IoC={:.4}, BG={:.3}) | {}",
        g1.score, g1.ioc, g1.bg, g1.desc
    );
    if !g1.pt.is_empty() {
        println!("    PT: {}", g1.pt);
    }
    println!(
        "  Best 5x5  FS: {}/24 (IoC={:.4}, BG={:.3}) | {}",
        g2.score, g2.ioc, g2.bg, g2.desc
    );
    if !g2.pt.is_empty() {
        println!("    PT: {}", g2.pt);
    }
}
