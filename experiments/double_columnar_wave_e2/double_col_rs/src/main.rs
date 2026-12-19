use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";
const UNSET: u8 = 255;

fn alpha_idx(alpha: &str, ch: u8) -> u8 {
    for (i, &b) in alpha.as_bytes().iter().enumerate() {
        if b == ch {
            return i as u8;
        }
    }
    panic!("bad char");
}

#[derive(Clone)]
struct SingleCol {
    word: String,
    perm: [u8; N], // out[j] = in[perm[j]]
}

#[derive(Clone)]
struct Hit {
    w1: String,
    w2: String,
    cipher: &'static str, // "Periodic", "CT-Autokey", "PT-Autokey"
    order: &'static str,
    dir: &'static str,
    alpha: &'static str,
    mode: &'static str,
    param: usize, // period or lag
}

fn load_single_cols(path: &str) -> Vec<SingleCol> {
    let f = File::open(path).expect("open single cols");
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines().map(|l| l.unwrap()) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let mut sp = t.split('\t');
        let word = sp.next().unwrap().to_string();
        let vals: Vec<u8> = sp
            .next()
            .unwrap()
            .split(',')
            .map(|x| x.parse::<u8>().unwrap())
            .collect();
        let mut perm = [0u8; N];
        for j in 0..N {
            perm[j] = vals[j];
        }
        out.push(SingleCol { word, perm });
    }
    out
}

#[inline(always)]
fn check_periodic(
    y: &[u8; N],
    crib_j: &[usize; 24],
    crib_x: &[u8; 24],
    p: usize,
    is_beau: bool,
) -> bool {
    let mut seen = [UNSET; 16];
    for ci in 0..24 {
        let j = crib_j[ci];
        let r = j % p;
        let x = crib_x[ci];
        let yv = y[j];
        let k = if !is_beau {
            let d = yv as i16 - x as i16;
            if d < 0 { (d + 26) as u8 } else { d as u8 }
        } else {
            let s = yv + x;
            if s >= 26 { s - 26 } else { s }
        };
        let cur = seen[r];
        if cur == UNSET {
            seen[r] = k;
        } else if cur != k {
            return false;
        }
    }
    true
}

#[inline(always)]
fn check_ct_autokey(
    y: &[u8; N],
    crib_j: &[usize; 24],
    crib_x: &[u8; 24],
    lag: usize,
    mode: u8,
) -> bool {
    for ci in 0..24 {
        let j = crib_j[ci];
        if j < lag {
            continue;
        }
        let x = crib_x[ci];
        let k = y[j - lag];
        let pred = match mode {
            0 => {
                let s = x + k;
                if s >= 26 { s - 26 } else { s }
            }
            1 => {
                let d = k as i16 - x as i16;
                if d < 0 { (d + 26) as u8 } else { d as u8 }
            }
            _ => {
                let d = x as i16 - k as i16;
                if d < 0 { (d + 26) as u8 } else { d as u8 }
            }
        };
        if pred != y[j] {
            return false;
        }
    }
    true
}

#[inline(always)]
fn check_pt_autokey(
    y: &[u8; N],
    crib_j: &[usize; 24],
    crib_x: &[u8; 24],
    lag: usize,
    mode: u8,
) -> bool {
    let mut f = [0u8; N];
    if mode == 0 {
        for j in 0..lag {
            f[j] = y[j];
        }
        for j in lag..N {
            let d = y[j] as i16 - f[j - lag] as i16;
            f[j] = if d < 0 { (d + 26) as u8 } else { d as u8 };
        }
    } else {
        for j in 0..lag {
            f[j] = y[j];
        }
        for j in lag..N {
            let s = y[j] + f[j - lag];
            f[j] = if s >= 26 { s - 26 } else { s };
        }
    }

    let mut seen = [UNSET; 16];
    for ci in 0..24 {
        let j = crib_j[ci];
        let r = j % lag;
        let x = crib_x[ci];
        let fj = f[j];
        let kr = match mode {
            0 => {
                if ((j / lag) & 1) == 0 {
                    let d = fj as i16 - x as i16;
                    if d < 0 { (d + 26) as u8 } else { d as u8 }
                } else {
                    let d = x as i16 - fj as i16;
                    if d < 0 { (d + 26) as u8 } else { d as u8 }
                }
            }
            1 => {
                let s = x + fj;
                if s >= 26 { s - 26 } else { s }
            }
            _ => {
                let d = x as i16 - fj as i16;
                if d < 0 { (d + 26) as u8 } else { d as u8 }
            }
        };
        let cur = seen[r];
        if cur == UNSET {
            seen[r] = kr;
        } else if cur != kr {
            return false;
        }
    }
    true
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut cols_file = String::new();
    let mut ct_str = K4_CT.to_string();
    let mut max_p: usize = 14;
    let mut max_lag: usize = 12;
    let mut threads: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cols-file" => {
                i += 1;
                cols_file = args[i].clone();
            }
            "--ct" => {
                i += 1;
                ct_str = args[i].clone();
            }
            "--max-p" => {
                i += 1;
                max_p = args[i].parse().unwrap();
            }
            "--max-lag" => {
                i += 1;
                max_lag = args[i].parse().unwrap();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let singles = Arc::new(load_single_cols(&cols_file));
    let n_s = singles.len();

    let mut ct_std = [0u8; N];
    let mut ct_kry = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() {
        ct_std[idx] = alpha_idx(STD_ALPHA, b);
        ct_kry[idx] = alpha_idx(KRY_ALPHA, b);
    }

    let mut crib_pos = [0usize; 24];
    let mut crib_std = [0u8; 24];
    let mut crib_kry = [0u8; 24];
    let mut ci = 0;
    for (off, b) in CRIB1_STR.bytes().enumerate() {
        crib_pos[ci] = CRIB1_START + off;
        crib_std[ci] = alpha_idx(STD_ALPHA, b);
        crib_kry[ci] = alpha_idx(KRY_ALPHA, b);
        ci += 1;
    }
    for (off, b) in CRIB2_STR.bytes().enumerate() {
        crib_pos[ci] = CRIB2_START + off;
        crib_std[ci] = alpha_idx(STD_ALPHA, b);
        crib_kry[ci] = alpha_idx(KRY_ALPHA, b);
        ci += 1;
    }

    let t0 = Instant::now();
    let next_i = Arc::new(Mutex::new(0usize));
    let hits_arc: Arc<Mutex<Vec<Hit>>> = Arc::new(Mutex::new(Vec::new()));

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let sc = Arc::clone(&singles);
        let ic = Arc::clone(&next_i);
        let ha = Arc::clone(&hits_arc);
        handles.push(thread::spawn(move || {
            let mut local_hits: Vec<Hit> = Vec::new();
            let mode_names = ["Vig", "Beau", "VarBeau"];

            loop {
                let i1 = {
                    let mut g = ic.lock().unwrap();
                    if *g >= n_s {
                        break;
                    }
                    let cur = *g;
                    *g += 1;
                    cur
                };
                let p1 = &sc[i1].perm;

                for i2 in 0..n_s {
                    let p2 = &sc[i2].perm;
                    // Double columnar: first apply p1, then apply p2: out[j] = in[p1[p2[j]]]
                    let mut perm = [0u8; N];
                    let mut inv = [0u8; N];
                    for j in 0..N {
                        let src = p1[p2[j] as usize];
                        perm[j] = src;
                        inv[src as usize] = j as u8;
                    }

                    for dir in 0..2 {
                        let t_inv = if dir == 0 { &inv } else { &perm };
                        let dir_name = if dir == 0 { "fwd" } else { "inv" };

                        let mut ts_crib_j = [0usize; 24];
                        for k in 0..24 {
                            ts_crib_j[k] = t_inv[crib_pos[k]] as usize;
                        }

                        for alpha_i in 0..2 {
                            let (ct_arr, crib_x, alpha_name) = if alpha_i == 0 {
                                (&ct_std, &crib_std, "STD")
                            } else {
                                (&ct_kry, &crib_kry, "KRYPTOS")
                            };

                            let mut y_st = [0u8; N];
                            for pos in 0..N {
                                y_st[pos] = ct_arr[t_inv[pos] as usize];
                            }

                            for order_i in 0..2 {
                                let (y_arr, cj, order_name) = if order_i == 0 {
                                    (&y_st, &crib_pos, "Sub->Trans")
                                } else {
                                    (ct_arr, &ts_crib_j, "Trans->Sub")
                                };

                                // 1. Periodic p = 2..=max_p
                                for p in 2..=max_p {
                                    for &is_beau in &[false, true] {
                                        if check_periodic(y_arr, cj, crib_x, p, is_beau) {
                                            if local_hits.len() < 200 {
                                                local_hits.push(Hit {
                                                    w1: sc[i1].word.clone(),
                                                    w2: sc[i2].word.clone(),
                                                    cipher: "Periodic",
                                                    order: order_name,
                                                    dir: dir_name,
                                                    alpha: alpha_name,
                                                    mode: if is_beau { "Beau" } else { "Vig/VarBeau" },
                                                    param: p,
                                                });
                                            }
                                        }
                                    }
                                }

                                // 2. CT-Autokey & PT-Autokey lag = 1..=max_lag
                                for lag in 1..=max_lag {
                                    for mode in 0u8..3u8 {
                                        if check_ct_autokey(y_arr, cj, crib_x, lag, mode) {
                                            if local_hits.len() < 200 {
                                                local_hits.push(Hit {
                                                    w1: sc[i1].word.clone(),
                                                    w2: sc[i2].word.clone(),
                                                    cipher: "CT-Autokey",
                                                    order: order_name,
                                                    dir: dir_name,
                                                    alpha: alpha_name,
                                                    mode: mode_names[mode as usize],
                                                    param: lag,
                                                });
                                            }
                                        }
                                        if check_pt_autokey(y_arr, cj, crib_x, lag, mode) {
                                            if local_hits.len() < 200 {
                                                local_hits.push(Hit {
                                                    w1: sc[i1].word.clone(),
                                                    w2: sc[i2].word.clone(),
                                                    cipher: "PT-Autokey",
                                                    order: order_name,
                                                    dir: dir_name,
                                                    alpha: alpha_name,
                                                    mode: mode_names[mode as usize],
                                                    param: lag,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ha.lock().unwrap().extend(local_hits);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let hits = hits_arc.lock().unwrap();
    let n_pairs = (n_s as u64) * (n_s as u64);
    let per_pair = 8 * (((max_p - 1) * 2 + max_lag * 6) as u64);
    let total_checks = n_pairs * per_pair;

    println!("{{");
    println!("  \"n_single_words\": {},", n_s);
    println!("  \"n_double_pairs\": {},", n_pairs);
    println!("  \"total_checks\": {},", total_checks);
    println!("  \"elapsed_s\": {:.3},", elapsed_s);
    println!("  \"hit_count\": {},", hits.len());
    println!("  \"hits\": [");
    for (hi, h) in hits.iter().take(100).enumerate() {
        let comma = if hi + 1 < hits.len().min(100) { "," } else { "" };
        println!(
            "    {{\"w1\": \"{}\", \"w2\": \"{}\", \"cipher\": \"{}\", \"order\": \"{}\", \"dir\": \"{}\", \"alpha\": \"{}\", \"mode\": \"{}\", \"param\": {}}}{}",
            h.w1, h.w2, h.cipher, h.order, h.dir, h.alpha, h.mode, h.param, comma
        );
    }
    println!("  ]");
    println!("}}");
}
