//! Mode 11: Exhaustive 16-Thread 3-Stage Sandwich Search:
//!   PolySub1 (p=2..12, STD/KRY x Vig/Beau/Var)
//!     --> Middle Transposition (11,873 perms: all columnar w=2..7 enc/dec + Weltzeituhr 48)
//!       --> Outer PolySub2 (120 Kryptos/Weltzeituhr/Berlin/Carter keywords x 6 modes = 720 outer layers)
//!
//! Total: 720 x 11,873 x 132 = ~1.13 BILLION exact 3-stage sandwich configurations!
//! Any 24/24 hit is immediately reconstructed and checked for CV, IoC, and English Bigram score.

use crate::common::{compute_bigram_score, compute_ioc, score_perm_periodic, K4Data, CRIB_POS, KRY_ALPHA, N};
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

fn build_all_transpositions() -> Vec<(String, [usize; N])> {
    let mut perms = Vec::with_capacity(11900);
    let mut id = [0usize; N];
    for i in 0..N { id[i] = i; }
    perms.push(("identity".to_string(), id));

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
    for i in 0..26 { kry_idx[(KRY_ALPHA[i] - b'A') as usize] = i as u8; }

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
                        0 => (c + 26 - k) % 26,
                        1 => (k + 26 - c) % 26,
                        _ => (c + k) % 26,
                    };
                    let s = if use_kry { data.kry_to_std[mv as usize] } else { mv };
                    m_std[i] = s;
                    m_kry[i] = kry_idx[s as usize];
                }
                layers.push(OuterLayer {
                    desc: format!("{}/{}/{}", if use_kry { "KRY" } else { "STD" }, ["vig", "beau", "var"][mode as usize], kw),
                    m_std,
                    m_kry,
                });
            }
        }
    }
    layers
}

fn reconstruct_from_m(
    data: &K4Data,
    m_arr: &[u8; N],
    perm: &[usize; N],
    use_kry: bool,
    mode: u8,
    p: usize,
    sub_on_ct: bool,
) -> (String, f64, f32) {
    let pt_crib = if use_kry { &data.pt_kry } else { &data.pt_std };
    let mut key = [0u8; 16];
    for r in 0..p {
        let mut cnt = [0u8; 26];
        let mut bv = 0u8;
        let mut bc = 0u8;
        for i in 0..24 {
            let pos = CRIB_POS[i];
            let src = perm[pos];
            let ki = if sub_on_ct { src % p } else { pos % p };
            if ki == r {
                let c = m_arr[src];
                let pt = pt_crib[i];
                let kv = match mode {
                    0 => (c + 26 - pt) % 26,
                    1 => (c + pt) % 26,
                    _ => (pt + 26 - c) % 26,
                };
                cnt[kv as usize] += 1;
                if cnt[kv as usize] > bc { bc = cnt[kv as usize]; bv = kv; }
            }
        }
        key[r] = bv;
    }
    let mut pt_std = [0u8; N];
    let mut s = String::with_capacity(N);
    for i in 0..N {
        let src = perm[i];
        let c = m_arr[src];
        let k = key[if sub_on_ct { src % p } else { i % p }];
        let pv = match mode {
            0 => (c + 26 - k) % 26,
            1 => (k + 26 - c) % 26,
            _ => (c + k) % 26,
        };
        let st = if use_kry { data.kry_to_std[pv as usize] } else { pv };
        pt_std[i] = st;
        s.push((b'A' + st) as char);
    }
    let ioc = compute_ioc(&pt_std);
    let bg = compute_bigram_score(&pt_std, &data.bigram);
    (s, ioc, bg)
}

pub fn run_sandwich_poly(threads: usize, max_p: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let perms = Arc::new(build_all_transpositions());
    let outers = Arc::new(build_outer_layers(&data));
    let next_outer = Arc::new(AtomicU64::new(0));
    let total_pairs = Arc::new(AtomicU64::new(0));
    let hits_24 = Arc::new(Mutex::new(Vec::<String>::new()));
    let best_sc = Arc::new(Mutex::new((0u8, 0u8, String::new())));

    println!("========================================================================");
    println!("[Mode 11: Exhaustive 3-Stage Sandwich (PolySub1 -> Trans -> PolySub2)]");
    println!(
        "  Threads={} | Outers={} | Perms={} | Inner p=2..{} x 6 modes x 2 orders",
        threads, outers.len(), perms.len(), max_p
    );

    thread::scope(|s| {
        for _tid in 0..threads {
            let data = Arc::clone(&data);
            let perms = Arc::clone(&perms);
            let outers = Arc::clone(&outers);
            let next_outer = Arc::clone(&next_outer);
            let total_pairs = Arc::clone(&total_pairs);
            let hits_24 = Arc::clone(&hits_24);
            let best_sc = Arc::clone(&best_sc);

            s.spawn(move || {
                let mut local_pairs = 0u64;
                let mut lb_sc = 0u8;
                let mut lb_cv = 0u8;
                let mut lb_desc = String::new();

                loop {
                    let oi = next_outer.fetch_add(1, Ordering::Relaxed) as usize;
                    if oi >= outers.len() { break; }
                    let outer = &outers[oi];

                    for (pname, perm) in perms.iter() {
                        local_pairs += 1;
                        for use_kry in [false, true] {
                            let m_arr = if use_kry { &outer.m_kry } else { &outer.m_std };
                            let pt_crib = if use_kry { &data.pt_kry } else { &data.pt_std };
                            for mode in 0..3u8 {
                                for sub_on_ct in [false, true] {
                                    for p in 2..=max_p {
                                        let (sc, cv) = score_perm_periodic(m_arr, pt_crib, perm, mode, p, sub_on_ct);
                                        if sc == 24 {
                                            let (pt_s, ioc, bg) = reconstruct_from_m(&data, m_arr, perm, use_kry, mode, p, sub_on_ct);
                                            let msg = format!(
                                                "24/24 CV={}/11 IoC={:.4} BG={:.3} | Inner({}/{}/p={}/{}) -> {} -> Outer({}) | {}",
                                                cv, ioc, bg,
                                                if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode as usize],
                                                p,
                                                if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" },
                                                pname, outer.desc, pt_s
                                            );
                                            let mut h = hits_24.lock().unwrap();
                                            if h.len() < 30 { h.push(msg); }
                                        }
                                        if sc > lb_sc || (sc == lb_sc && cv > lb_cv) {
                                            lb_sc = sc;
                                            lb_cv = cv;
                                            lb_desc = format!(
                                                "Inner({}/{}/p={}/{}) -> {} -> Outer({})",
                                                if use_kry { "KRY" } else { "STD" },
                                                ["vig", "beau", "var"][mode as usize],
                                                p,
                                                if sub_on_ct { "Sub->Tr" } else { "Tr->Sub" },
                                                pname, outer.desc
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                total_pairs.fetch_add(local_pairs, Ordering::Relaxed);
                let mut gb = best_sc.lock().unwrap();
                if lb_sc > gb.0 || (lb_sc == gb.0 && lb_cv > gb.1) {
                    *gb = (lb_sc, lb_cv, lb_desc);
                }
            });
        }
    });

    let pairs = total_pairs.load(Ordering::Relaxed);
    let secs = t0.elapsed().as_secs_f64();
    let h24 = hits_24.lock().unwrap();
    let gb = best_sc.lock().unwrap();
    println!(
        "  Done in {:.2}s | Pairs: {} ({:.0}/s) | Total 3-stage configs: ~{}",
        secs, pairs, (pairs as f64) / secs.max(1e-6),
        pairs * (12 * (max_p - 1)) as u64
    );
    println!("  Best: {}/24 (CV={}/11) | {}", gb.0, gb.1, gb.2);
    println!("  Total 24/24 hits: {}", h24.len());
    for h in h24.iter().take(10) {
        println!("    {}", h);
    }
}
