use std::env;
use std::fs::File;
use std::io::Read;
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
struct Survivor {
    route_idx: usize,
    ak_type: &'static str, // "PT" or "CT"
    order: &'static str,   // "Sub->Trans" or "Trans->Sub"
    dir: &'static str,     // "fwd" or "inv"
    alpha: &'static str,   // "STD" or "KRYPTOS"
    mode: &'static str,    // "Vig", "Beau", "VarBeau"
    lag: usize,
    primer: Vec<i16>,      // -1 for unset
}

#[inline(always)]
fn check_ct_autokey(
    y: &[u8; N],
    crib_j: &[usize; 24],
    crib_x: &[u8; 24],
    lag: usize,
    mode: u8, // 0=Vig, 1=Beau, 2=VarBeau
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
    mode: u8, // 0=Vig, 1=Beau, 2=VarBeau
    out_primer: &mut [u8; 20],
) -> bool {
    // Build cumulative chain F[0..N]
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

    for r in 0..lag {
        out_primer[r] = UNSET;
    }

    for ci in 0..24 {
        let j = crib_j[ci];
        let r = j % lag;
        let x = crib_x[ci];
        let fj = f[j];
        let kr = match mode {
            0 => {
                let t = j / lag;
                if (t & 1) == 0 {
                    // K[r] = F[j] - X[j]
                    let d = fj as i16 - x as i16;
                    if d < 0 { (d + 26) as u8 } else { d as u8 }
                } else {
                    // K[r] = X[j] - F[j]
                    let d = x as i16 - fj as i16;
                    if d < 0 { (d + 26) as u8 } else { d as u8 }
                }
            }
            1 => {
                // Beau: K[r] = X[j] + F[j]
                let s = x + fj;
                if s >= 26 { s - 26 } else { s }
            }
            _ => {
                // VarBeau: K[r] = X[j] - F[j]
                let d = x as i16 - fj as i16;
                if d < 0 { (d + 26) as u8 } else { d as u8 }
            }
        };
        let cur = out_primer[r];
        if cur == UNSET {
            out_primer[r] = kr;
        } else if cur != kr {
            return false;
        }
    }
    true
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_bin = String::new();
    let mut ct_str = K4_CT.to_string();
    let mut max_lag: usize = 16;
    let mut threads: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes-bin" => {
                i += 1;
                routes_bin = args[i].clone();
            }
            "--ct" => {
                i += 1;
                ct_str = args[i].clone();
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

    assert!(!routes_bin.is_empty());
    assert_eq!(ct_str.len(), N);

    let mut raw = Vec::new();
    File::open(&routes_bin)
        .expect("open routes bin")
        .read_to_end(&mut raw)
        .expect("read routes bin");
    assert_eq!(raw.len() % N, 0);
    let n_routes = raw.len() / N;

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
    let raw_arc = Arc::new(raw);
    let next_idx = Arc::new(Mutex::new(0usize));
    let survivors_arc: Arc<Mutex<Vec<Survivor>>> = Arc::new(Mutex::new(Vec::new()));

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let raw_c = Arc::clone(&raw_arc);
        let idx_c = Arc::clone(&next_idx);
        let surv_c = Arc::clone(&survivors_arc);
        handles.push(thread::spawn(move || {
            let mut local_surv: Vec<Survivor> = Vec::new();
            let mut primer_buf = [0u8; 20];
            let mode_names = ["Vig", "Beau", "VarBeau"];

            loop {
                let start = {
                    let mut g = idx_c.lock().unwrap();
                    if *g >= n_routes {
                        break;
                    }
                    let s = *g;
                    *g = (s + 512).min(n_routes);
                    s
                };
                let end = (start + 512).min(n_routes);

                for r_idx in start..end {
                    let perm = &raw_c[r_idx * N..(r_idx + 1) * N];
                    let mut inv = [0u8; N];
                    for j in 0..N {
                        inv[perm[j] as usize] = j as u8;
                    }

                    // dir = 0 (fwd: out[j] = in[perm[j]]), dir = 1 (inv: out[j] = in[inv[j]])
                    for dir in 0..2 {
                        let (t_fwd, t_inv): (&[u8], &[u8]) = if dir == 0 {
                            (perm, &inv)
                        } else {
                            (&inv, perm)
                        };
                        let dir_name = if dir == 0 { "fwd" } else { "inv" };

                        // Precompute crib positions for Trans->Sub: U[j] = P[t_fwd[j]] => j = t_inv[pos]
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

                            // Order 0: Sub->Trans => Y = T^{-1}(C) => Y[i] = C[t_inv[i]], crib_j = crib_pos
                            let mut y_st = [0u8; N];
                            for pos in 0..N {
                                y_st[pos] = ct_arr[t_inv[pos] as usize];
                            }

                            // Order 1: Trans->Sub => Y = C, crib_j = ts_crib_j
                            for order_i in 0..2 {
                                let (y_arr, cj, order_name) = if order_i == 0 {
                                    (&y_st, &crib_pos, "Sub->Trans")
                                } else {
                                    (ct_arr, &ts_crib_j, "Trans->Sub")
                                };

                                for lag in 1..=max_lag {
                                    for mode in 0u8..3u8 {
                                        if check_ct_autokey(y_arr, cj, crib_x, lag, mode) {
                                            local_surv.push(Survivor {
                                                route_idx: r_idx,
                                                ak_type: "CT",
                                                order: order_name,
                                                dir: dir_name,
                                                alpha: alpha_name,
                                                mode: mode_names[mode as usize],
                                                lag,
                                                primer: vec![-1; lag],
                                            });
                                        }
                                        if check_pt_autokey(y_arr, cj, crib_x, lag, mode, &mut primer_buf) {
                                            let pr: Vec<i16> = (0..lag)
                                                .map(|r| if primer_buf[r] == UNSET { -1 } else { primer_buf[r] as i16 })
                                                .collect();
                                            local_surv.push(Survivor {
                                                route_idx: r_idx,
                                                ak_type: "PT",
                                                order: order_name,
                                                dir: dir_name,
                                                alpha: alpha_name,
                                                mode: mode_names[mode as usize],
                                                lag,
                                                primer: pr,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            surv_c.lock().unwrap().extend(local_surv);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let surv = survivors_arc.lock().unwrap();
    let total_checks: u64 = (n_routes as u64) * 2 * 2 * 2 * (max_lag as u64) * 6;

    println!("{{");
    println!("  \"n_routes\": {},", n_routes);
    println!("  \"max_lag\": {},", max_lag);
    println!("  \"total_checks\": {},", total_checks);
    println!("  \"elapsed_s\": {:.3},", elapsed_s);
    println!("  \"survivor_count\": {},", surv.len());
    println!("  \"survivors\": [");
    for (si, s) in surv.iter().enumerate() {
        let comma = if si + 1 < surv.len() { "," } else { "" };
        let p_str: Vec<String> = s.primer.iter().map(|v| v.to_string()).collect();
        println!(
            "    {{\"route_idx\": {}, \"ak_type\": \"{}\", \"order\": \"{}\", \"dir\": \"{}\", \"alpha\": \"{}\", \"mode\": \"{}\", \"lag\": {}, \"primer\": [{}]}}{}",
            s.route_idx, s.ak_type, s.order, s.dir, s.alpha, s.mode, s.lag, p_str.join(","), comma
        );
    }
    println!("  ]");
    println!("}}");
}
