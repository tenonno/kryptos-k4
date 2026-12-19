//! Fixed-alphabet running-key scan over many books (see ../SPEC.md). No external crates.
//!
//! For every book, every 97-letter window, every one of the 92 position maps, alphabet STD/KRY and
//! sign mode Vig/Beau/Var, test whether the 24 crib equations hold with a per-residue constant
//! (residue = k_pos mod p). Only p in 7..=12 are scanned: every p <= 12 divides one of them, and a
//! setting that holds for p also holds for its multiples. For each hit the minimal p is reported.
//!
//! Usage: gutenberg_rk_scan key=value ...
//!   books=<file>   lines "<id>\t<A-Z text>"
//!   maps=<file>    maps_92_full.tsv
//!   ct=<97 letters> (default K4)   threads=<n>   out=<hits.jsonl>   stats=<stats.json>

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const K4: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const KRY: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const CRIB_STARTS: [(usize, &str); 2] = [(21, "EASTNORTHEAST"), (63, "BERLINCLOCK")];
const PS: [usize; 6] = [7, 8, 9, 10, 11, 12];

struct Map {
    id: u32,
    c24: [usize; 24],
    k24: [usize; 24],
}

/// Precomputed per (map, alphabet, mode): v_j = a[j] + sgn * kidx_j (mod 26) must be constant per class.
struct Config {
    map: usize,
    alph: usize, // 0 STD, 1 KRY
    mode: usize, // 0 Vig, 1 Beau, 2 Var
    sgn_plus: bool,
    a: [u8; 24],
    k24: [usize; 24],
    // for each p in PS: list of (j, rep) pairs to compare
    pairs: Vec<Vec<(u8, u8)>>,
}

fn parse_args() -> std::collections::HashMap<String, String> {
    std::env::args()
        .skip(1)
        .map(|a| {
            let (k, v) = a.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect()
}

fn load_maps(path: &str) -> Vec<Map> {
    let crib_pos: Vec<usize> = CRIB_STARTS.iter().flat_map(|(s, w)| (*s..*s + w.len())).collect();
    let mut out = Vec::new();
    for line in BufReader::new(File::open(path).unwrap()).lines() {
        let line = line.unwrap();
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        let c: Vec<usize> = f[2].split(',').map(|x| x.parse().unwrap()).collect();
        let k: Vec<usize> = f[3].split(',').map(|x| x.parse().unwrap()).collect();
        let mut c24 = [0usize; 24];
        let mut k24 = [0usize; 24];
        for (j, &p) in crib_pos.iter().enumerate() {
            c24[j] = c[p];
            k24[j] = k[p];
        }
        out.push(Map { id: f[0].parse().unwrap(), c24, k24 });
    }
    out
}

fn idx_tables() -> [[u8; 26]; 2] {
    let mut t = [[0u8; 26]; 2];
    for i in 0..26 {
        t[0][i] = i as u8;
    }
    for (i, b) in KRY.bytes().enumerate() {
        t[1][(b - b'A') as usize] = i as u8;
    }
    t
}

fn build_configs(maps: &[Map], ct: &[u8], tabs: &[[u8; 26]; 2]) -> Vec<Config> {
    let pt: Vec<u8> = CRIB_STARTS.iter().flat_map(|(_, w)| w.bytes().map(|b| b - b'A')).collect();
    let mut out = Vec::new();
    for (mi, m) in maps.iter().enumerate() {
        for alph in 0..2 {
            for mode in 0..3 {
                let mut a = [0u8; 24];
                for j in 0..24 {
                    let c = tabs[alph][ct[m.c24[j]] as usize] as i32;
                    let p = tabs[alph][pt[j] as usize] as i32;
                    // v = a + sgn*k : Vig v=c-p-k, Beau v=k-c-p, Var v=p-c-k
                    let v = match mode {
                        0 => c - p,
                        1 => -c - p,
                        _ => p - c,
                    };
                    a[j] = v.rem_euclid(26) as u8;
                }
                let mut pairs = Vec::new();
                for &p in PS.iter() {
                    let mut rep = vec![usize::MAX; p];
                    let mut pr = Vec::new();
                    for j in 0..24 {
                        let r = m.k24[j] % p;
                        if rep[r] == usize::MAX {
                            rep[r] = j;
                        } else {
                            pr.push((j as u8, rep[r] as u8));
                        }
                    }
                    pairs.push(pr);
                }
                out.push(Config { map: mi, alph, mode, sgn_plus: mode == 1, a, k24: m.k24, pairs });
            }
        }
    }
    out
}

#[inline(always)]
fn v(cfg: &Config, j: usize, kidx: &[u8], s: usize) -> u8 {
    let k = kidx[s + cfg.k24[j]];
    if cfg.sgn_plus {
        (cfg.a[j] + k) % 26
    } else {
        (cfg.a[j] + 26 - k) % 26
    }
}

fn minimal_p(cfg: &Config, kidx: &[u8], s: usize) -> usize {
    'p: for p in 1..=12usize {
        let mut val = [255u8; 12];
        for j in 0..24 {
            let r = cfg.k24[j] % p;
            let x = v(cfg, j, kidx, s);
            if val[r] == 255 {
                val[r] = x;
            } else if val[r] != x {
                continue 'p;
            }
        }
        return p;
    }
    0
}

fn main() {
    let a = parse_args();
    let ct_s = a.get("ct").cloned().unwrap_or_else(|| K4.to_string());
    let ct: Vec<u8> = ct_s.bytes().map(|b| b - b'A').collect();
    assert_eq!(ct.len(), 97);
    let threads: usize = a.get("threads").map(|x| x.parse().unwrap()).unwrap_or(12);
    let maps = Arc::new(load_maps(&a["maps"]));
    let tabs = idx_tables();
    let cfgs = Arc::new(build_configs(&maps, &ct, &tabs));
    let t0 = Instant::now();
    let books: Vec<(String, Vec<u8>)> = BufReader::new(File::open(&a["books"]).unwrap())
        .lines()
        .filter_map(|l| {
            let l = l.unwrap();
            let (id, text) = l.split_once('\t')?;
            Some((id.to_string(), text.bytes().filter(|b| b.is_ascii_uppercase()).map(|b| b - b'A').collect()))
        })
        .collect();
    let books = Arc::new(books);
    let next = Arc::new(AtomicUsize::new(0));
    let windows = Arc::new(AtomicU64::new(0));
    let hits: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let mut hs = Vec::new();
    for _ in 0..threads {
        let (books, cfgs, maps, next, windows, hits) =
            (books.clone(), cfgs.clone(), maps.clone(), next.clone(), windows.clone(), hits.clone());
        hs.push(std::thread::spawn(move || {
            let tabs = idx_tables();
            let mut local = Vec::new();
            let mut nwin = 0u64;
            loop {
                let bi = next.fetch_add(1, Ordering::Relaxed);
                if bi >= books.len() {
                    break;
                }
                let (id, text) = &books[bi];
                if text.len() < 97 {
                    continue;
                }
                let kidx: [Vec<u8>; 2] = [
                    text.iter().map(|&c| tabs[0][c as usize]).collect(),
                    text.iter().map(|&c| tabs[1][c as usize]).collect(),
                ];
                for s in 0..=(text.len() - 97) {
                    nwin += 1;
                    for cfg in cfgs.iter() {
                        let ki = &kidx[cfg.alph];
                        let mut any = false;
                        for pr in cfg.pairs.iter() {
                            let mut ok = true;
                            for &(j, r) in pr.iter() {
                                if v(cfg, j as usize, ki, s) != v(cfg, r as usize, ki, s) {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                any = true;
                                break;
                            }
                        }
                        if any {
                            let p = minimal_p(cfg, ki, s);
                            local.push(format!(
                                "{{\"book\":\"{}\",\"offset\":{},\"map_id\":{},\"alphabet\":\"{}\",\"mode\":\"{}\",\"p\":{}}}",
                                id,
                                s,
                                maps[cfg.map].id,
                                if cfg.alph == 0 { "STD" } else { "KRY" },
                                ["vig", "beau", "var"][cfg.mode],
                                p
                            ));
                        }
                    }
                }
            }
            windows.fetch_add(nwin, Ordering::Relaxed);
            hits.lock().unwrap().extend(local);
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let hits = hits.lock().unwrap();
    let mut f = File::create(&a["out"]).unwrap();
    for h in hits.iter() {
        writeln!(f, "{}", h).unwrap();
    }
    let stats = format!(
        "{{\"books\":{},\"windows\":{},\"configs_per_window\":{},\"hits\":{},\"elapsed_sec\":{:.2},\"threads\":{}}}",
        books.len(),
        windows.load(Ordering::Relaxed),
        cfgs.len(),
        hits.len(),
        t0.elapsed().as_secs_f64(),
        threads
    );
    if let Some(sp) = a.get("stats") {
        std::fs::write(sp, &stats).unwrap();
    }
    eprintln!("{}", stats);
}
