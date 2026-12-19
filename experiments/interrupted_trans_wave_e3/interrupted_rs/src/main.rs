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

const ENG_LOGP: [f64; 26] = [
    -2.50507, -4.20505, -3.58200, -3.15755, -2.06341, -3.80407, -3.90455, -2.79786,
    -2.66413, -6.48249, -4.86394, -3.21265, -3.72721, -2.69578, -2.58933, -3.94816,
    -6.95905, -2.81558, -2.76034, -2.40174, -3.59066, -4.62742, -3.74651, -6.50229,
    -3.92511, -7.20886,
];

fn alpha_idx(alpha: &str, ch: u8) -> u8 {
    for (i, &b) in alpha.as_bytes().iter().enumerate() {
        if b == ch {
            return i as u8;
        }
    }
    panic!("bad char");
}

#[derive(Clone)]
struct Trans {
    name: String,
    perm: [u8; N],
    inv_perm: [u8; N],
}

#[derive(Clone)]
struct Hit {
    trans: String,
    order: &'static str,
    trigger: String,
    rule: &'static str,
    alpha: &'static str,
    mode: &'static str,
    period: usize,
    score: f64,
    ioc: f64,
    pt: String,
}

fn score_unknown_pt(pt: &[u8; N], is_crib: &[bool; N]) -> (f64, f64) {
    let mut cnt = [0u32; 26];
    let mut n = 0usize;
    let mut ll = 0.0f64;
    for i in 0..N {
        if is_crib[i] { continue; }
        let v = pt[i];
        if v < 26 {
            cnt[v as usize] += 1;
            ll += ENG_LOGP[v as usize];
            n += 1;
        }
    }
    if n < 20 { return (-999.0, 0.0); }
    let avg_ll = ll / (n as f64);
    let mut num = 0u64;
    for &c in &cnt {
        if c > 1 { num += (c as u64) * ((c - 1) as u64); }
    }
    let ioc = (num as f64) / ((n * (n - 1)) as f64);
    (avg_ll + 15.0 * ioc.min(0.085), ioc)
}

fn load_transpositions(path: &str) -> Vec<Trans> {
    let f = File::open(path).expect("open transpositions");
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines().map(|l| l.unwrap()) {
        let t = line.trim();
        if t.is_empty() { continue; }
        let mut sp = t.split('\t');
        let name = sp.next().unwrap().to_string();
        let vals: Vec<u8> = sp.next().unwrap().split(',').map(|x| x.parse::<u8>().unwrap()).collect();
        let mut perm = [0u8; N];
        let mut inv_perm = [0u8; N];
        for j in 0..N {
            perm[j] = vals[j];
            inv_perm[vals[j] as usize] = j as u8;
        }
        out.push(Trans { name, perm, inv_perm });
    }
    out
}

fn build_triggers() -> Vec<(String, u32)> {
    let mut trigs = Vec::with_capacity(28);
    for c in 0..26u8 {
        trigs.push((((b'A' + c) as char).to_string(), 1u32 << c));
    }
    let mut vm = 0u32;
    for b in b"AEIOU" { vm |= 1u32 << (b - b'A'); }
    trigs.push((String::from("AEIOU"), vm));
    let mut km = 0u32;
    for b in b"KRYPTOS" { km |= 1u32 << (b - b'A'); }
    trigs.push((String::from("KRYPTOS"), km));
    trigs
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut trans_file = String::new();
    let mut ct_str = K4_CT.to_string();
    let mut max_p: usize = 14;
    let mut threads: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trans-file" => { i += 1; trans_file = args[i].clone(); }
            "--ct" => { i += 1; ct_str = args[i].clone(); }
            "--max-p" => { i += 1; max_p = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let trans_list = Arc::new(load_transpositions(&trans_file));
    let n_tr = trans_list.len();
    let triggers = Arc::new(build_triggers());
    let n_trig = triggers.len();

    let mut ct_std = [0u8; N];
    let mut ct_kry = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() {
        ct_std[idx] = alpha_idx(STD_ALPHA, b);
        ct_kry[idx] = alpha_idx(KRY_ALPHA, b);
    }

    let mut crib_pos = [0usize; 24];
    let mut crib_std = [0u8; 24];
    let mut crib_kry = [0u8; 24];
    let mut is_crib = [false; N];
    let mut ci = 0;
    for (off, b) in CRIB1_STR.bytes().enumerate() {
        let p = CRIB1_START + off;
        crib_pos[ci] = p;
        crib_std[ci] = alpha_idx(STD_ALPHA, b);
        crib_kry[ci] = alpha_idx(KRY_ALPHA, b);
        is_crib[p] = true;
        ci += 1;
    }
    for (off, b) in CRIB2_STR.bytes().enumerate() {
        let p = CRIB2_START + off;
        crib_pos[ci] = p;
        crib_std[ci] = alpha_idx(STD_ALPHA, b);
        crib_kry[ci] = alpha_idx(KRY_ALPHA, b);
        is_crib[p] = true;
        ci += 1;
    }

    let t0 = Instant::now();
    let next_idx = Arc::new(Mutex::new(0usize));
    let res_arc = Arc::new(Mutex::new((0u64, 0u64, Vec::<Hit>::new())));
    let rule_names = ["Reset", "Stutter", "DoubleStep"];

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let tl = Arc::clone(&trans_list);
        let trigs = Arc::clone(&triggers);
        let ic = Arc::clone(&next_idx);
        let ra = Arc::clone(&res_arc);
        handles.push(thread::spawn(move || {
            let mut l_checks = 0u64;
            let mut l_sat = 0u64;
            let mut l_hits: Vec<Hit> = Vec::new();
            let mut kidx = [0usize; N];

            loop {
                let start = {
                    let mut g = ic.lock().unwrap();
                    if *g >= n_tr { break; }
                    let s = *g; *g = (s + 128).min(n_tr); s
                };
                let end = (start + 128).min(n_tr);

                for ti in start..end {
                    let tr = &tl[ti];
                    let mut ts_crib_j = [0usize; 24];
                    for k in 0..24 {
                        ts_crib_j[k] = tr.inv_perm[crib_pos[k]] as usize;
                    }

                    // Build Y_std (for trigger letter matching, always A-Z letter!) for Sub->Trans and Trans->Sub
                    let mut y_st_std = [0u8; N];
                    let mut y_st_kry = [0u8; N];
                    for pos in 0..N {
                        let j = tr.inv_perm[pos] as usize;
                        y_st_std[pos] = ct_std[j];
                        y_st_kry[pos] = ct_kry[j];
                    }

                    for order_i in 0..2 {
                        let (y_trig, y_std, y_kry, cj, order_name) = if order_i == 0 {
                            (&y_st_std, &y_st_std, &y_st_kry, &crib_pos, "Sub->Trans")
                        } else {
                            (&ct_std, &ct_std, &ct_kry, &ts_crib_j, "Trans->Sub")
                        };

                        // Precompute crib diffs for STD Vig/Beau and KRY Vig/Beau
                        let mut diffs = [[0u8; 24]; 4]; // 0:STD_Vig, 1:STD_Beau, 2:KRY_Vig, 3:KRY_Beau
                        for k in 0..24 {
                            let j = cj[k];
                            let ys = y_std[j]; let ps = crib_std[k];
                            diffs[0][k] = (ys + 26 - ps) % 26;
                            diffs[1][k] = (ys + ps) % 26;
                            let yk = y_kry[j]; let pk = crib_kry[k];
                            diffs[2][k] = (yk + 26 - pk) % 26;
                            diffs[3][k] = (yk + pk) % 26;
                        }

                        for trig_i in 0..n_trig {
                            let tmask = trigs[trig_i].1;
                            // Precompute trigger boolean array (based on Y[pos-1])
                            let mut is_t = [false; N];
                            let mut any_t = false;
                            for pos in 1..N {
                                if ((tmask >> y_trig[pos - 1]) & 1) != 0 {
                                    is_t[pos] = true;
                                    any_t = true;
                                }
                            }
                            if !any_t { continue; }

                            for rule in 0..3usize {
                                for p in 2..=max_p {
                                    kidx[0] = 0;
                                    match rule {
                                        0 => {
                                            // Reset to 0
                                            for pos in 1..N {
                                                if is_t[pos] {
                                                    kidx[pos] = 0;
                                                } else {
                                                    let nx = kidx[pos - 1] + 1;
                                                    kidx[pos] = if nx >= p { 0 } else { nx };
                                                }
                                            }
                                        }
                                        1 => {
                                            // Stutter / hold
                                            for pos in 1..N {
                                                if is_t[pos] {
                                                    kidx[pos] = kidx[pos - 1];
                                                } else {
                                                    let nx = kidx[pos - 1] + 1;
                                                    kidx[pos] = if nx >= p { 0 } else { nx };
                                                }
                                            }
                                        }
                                        _ => {
                                            // Double-step (+2)
                                            for pos in 1..N {
                                                let step = if is_t[pos] { 2 } else { 1 };
                                                let nx = kidx[pos - 1] + step;
                                                kidx[pos] = if nx >= p { nx - p } else { nx };
                                            }
                                        }
                                    }

                                    // Check all 4 (alpha, mode) combos
                                    l_checks += 4;
                                    for am in 0..4usize {
                                        let d_arr = &diffs[am];
                                        let mut seen = [UNSET; 16];
                                        let mut ok = true;
                                        for k in 0..24 {
                                            let r = kidx[cj[k]];
                                            let d = d_arr[k];
                                            if seen[r] == UNSET {
                                                seen[r] = d;
                                            } else if seen[r] != d {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if ok {
                                            l_sat += 1;
                                            let is_kry = am >= 2;
                                            let is_beau = (am & 1) == 1;
                                            let y_use = if is_kry { y_kry } else { y_std };
                                            let a_str = if is_kry { KRY_ALPHA } else { STD_ALPHA };
                                            let mut pt = [255u8; N];
                                            if order_i == 0 {
                                                for pos in 0..N {
                                                    let kv = seen[kidx[pos]];
                                                    if kv < 26 {
                                                        let pv = if !is_beau {
                                                            (y_use[pos] + 26 - kv) % 26
                                                        } else {
                                                            (kv + 26 - y_use[pos]) % 26
                                                        };
                                                        pt[pos] = a_str.as_bytes()[pv as usize] - b'A';
                                                    }
                                                }
                                            } else {
                                                for j in 0..N {
                                                    let kv = seen[kidx[j]];
                                                    if kv < 26 {
                                                        let pv = if !is_beau {
                                                            (y_use[j] + 26 - kv) % 26
                                                        } else {
                                                            (kv + 26 - y_use[j]) % 26
                                                        };
                                                        pt[tr.perm[j] as usize] = a_str.as_bytes()[pv as usize] - b'A';
                                                    }
                                                }
                                            }
                                            let (sc, ioc) = score_unknown_pt(&pt, &is_crib);
                                            if l_hits.len() < 40 || sc > l_hits.last().unwrap().score {
                                                let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                                                l_hits.push(Hit {
                                                    trans: tr.name.clone(),
                                                    order: order_name,
                                                    trigger: trigs[trig_i].0.clone(),
                                                    rule: rule_names[rule],
                                                    alpha: if is_kry { "KRYPTOS" } else { "STD" },
                                                    mode: if is_beau { "Beau" } else { "Vig/VarBeau" },
                                                    period: p,
                                                    score: sc,
                                                    ioc,
                                                    pt: pt_s,
                                                });
                                                l_hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
                                                l_hits.truncate(40);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut g = ra.lock().unwrap();
            g.0 += l_checks;
            g.1 += l_sat;
            g.2.extend(l_hits);
            g.2.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
            g.2.truncate(40);
        }));
    }

    for h in handles { h.join().unwrap(); }
    let elapsed_s = t0.elapsed().as_secs_f64();
    let g = res_arc.lock().unwrap();

    println!("{{");
    println!("  \"n_transpositions\": {},", n_tr);
    println!("  \"total_checks\": {},", g.0);
    println!("  \"sat_count\": {},", g.1);
    println!("  \"elapsed_s\": {:.3},", elapsed_s);
    println!("  \"top_hits\": [");
    for (hi, h) in g.2.iter().enumerate() {
        let comma = if hi + 1 < g.2.len() { "," } else { "" };
        println!(
            "    {{\"trans\": \"{}\", \"order\": \"{}\", \"trigger\": \"{}\", \"rule\": \"{}\", \"alpha\": \"{}\", \"mode\": \"{}\", \"period\": {}, \"score\": {:.4}, \"ioc\": {:.4}, \"pt\": \"{}\"}}{}",
            h.trans, h.order, h.trigger, h.rule, h.alpha, h.mode, h.period, h.score, h.ioc, h.pt, comma
        );
    }
    println!("  ]");
    println!("}}");
}
