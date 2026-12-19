//! Exact search: single ragged columnar transposition x periodic substitution,
//! with one ciphertext error (missing letter, extra letter, or one crib relaxed).
//! See ../SPEC.md. No external crates.
//!
//! Usage: ct_error_solver key=value ...
//!   ct=<A-Z string>            carved ciphertext (default K4)
//!   cribs=21:EAST...,63:BER... 0-indexed crib starts in carved convention
//!   wmin= wmax= pmin= pmax=
//!   kinds=base,sub,del,ins
//!   threads=  cap=<nodes per job>  maxsol=<stored per job>  solcap=<count cap per job>
//!   out=<prefix>               writes <prefix>_summary.json and <prefix>_solutions.jsonl

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const K4: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const KRY: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const WILD: u8 = 255;
const NONE: u8 = 255;

#[derive(Clone)]
struct Variant {
    kind: &'static str,
    x: i32,
    shifts: Vec<i32>,
    drop: i32,
    drop2: i32,
    ct: Vec<u8>,      // letters 0..25 or WILD
    crib_at: Vec<u8>, // letters 0..25 or NONE, length = ct.len()
}

struct Args {
    ct: String,
    cribs: Vec<(i32, String)>,
    wmin: usize,
    wmax: usize,
    pmin: usize,
    pmax: usize,
    kinds: Vec<String>,
    threads: usize,
    cap: u64,
    maxsol: usize,
    solcap: u64,
    out: String,
    trans: String, // "col" or "amsco"
}

fn parse_args() -> Args {
    let mut a = Args {
        ct: K4.to_string(),
        cribs: vec![(21, "EASTNORTHEAST".into()), (63, "BERLINCLOCK".into())],
        wmin: 2,
        wmax: 14,
        pmin: 2,
        pmax: 12,
        kinds: vec!["base".into(), "sub".into(), "del".into(), "ins".into()],
        threads: 12,
        cap: 2_000_000_000,
        maxsol: 20,
        solcap: 100_000,
        out: "k4".into(),
        trans: "col".into(),
    };
    for arg in std::env::args().skip(1) {
        let (k, v) = arg.split_once('=').expect("key=value");
        match k {
            "ct" => a.ct = v.to_string(),
            "cribs" => {
                a.cribs = v
                    .split(',')
                    .map(|s| {
                        let (p, w) = s.split_once(':').unwrap();
                        (p.parse().unwrap(), w.to_string())
                    })
                    .collect()
            }
            "wmin" => a.wmin = v.parse().unwrap(),
            "wmax" => a.wmax = v.parse().unwrap(),
            "pmin" => a.pmin = v.parse().unwrap(),
            "pmax" => a.pmax = v.parse().unwrap(),
            "kinds" => a.kinds = v.split(',').map(|s| s.to_string()).collect(),
            "threads" => a.threads = v.parse().unwrap(),
            "cap" => a.cap = v.parse().unwrap(),
            "maxsol" => a.maxsol = v.parse().unwrap(),
            "solcap" => a.solcap = v.parse().unwrap(),
            "out" => a.out = v.to_string(),
            "trans" => a.trans = v.to_string(),
            _ => panic!("unknown arg {}", k),
        }
    }
    assert!(a.wmax <= 16 && a.pmax <= 16);
    a
}

fn letters(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b - b'A').collect()
}

fn build_cribs(len: usize, cribs: &[(i32, String)], shifts: &[i32], drop: i32, drop2: i32) -> Option<Vec<u8>> {
    let mut at = vec![NONE; len];
    let mut n = 0i32;
    for (wi, (start, word)) in cribs.iter().enumerate() {
        for (o, b) in word.bytes().enumerate() {
            let pos = start + shifts[wi] + o as i32;
            if pos < 0 || pos as usize >= len {
                return None;
            }
            if n != drop && n != drop2 {
                at[pos as usize] = b - b'A';
            }
            n += 1;
        }
    }
    Some(at)
}

fn build_variants(a: &Args) -> Vec<Variant> {
    let c = letters(&a.ct);
    let n = c.len();
    let ncrib: usize = a.cribs.iter().map(|(_, w)| w.len()).sum();
    let nw = a.cribs.len();
    let zero = vec![0i32; nw];
    // shift conventions: first k words unshifted, the rest shifted by d (k = nw..0)
    let convs = |d: i32| -> Vec<Vec<i32>> {
        (0..=nw).rev().map(|k| (0..nw).map(|i| if i < k { 0 } else { d }).collect()).collect()
    };
    let mut out = Vec::new();
    for kind in &a.kinds {
        match kind.as_str() {
            "base" => out.push(Variant {
                kind: "base",
                x: -1,
                shifts: zero.clone(),
                drop: -1,
                drop2: -1,
                ct: c.clone(),
                crib_at: build_cribs(n, &a.cribs, &zero, -1, -1).unwrap(),
            }),
            "sub" => {
                for d in 0..ncrib as i32 {
                    out.push(Variant {
                        kind: "sub",
                        x: -1,
                        shifts: zero.clone(),
                        drop: d,
                        drop2: -1,
                        ct: c.clone(),
                        crib_at: build_cribs(n, &a.cribs, &zero, d, -1).unwrap(),
                    });
                }
            }
            "sub2" => {
                for d in 0..ncrib as i32 {
                    for d2 in (d + 1)..ncrib as i32 {
                        out.push(Variant {
                            kind: "sub2",
                            x: -1,
                            shifts: zero.clone(),
                            drop: d,
                            drop2: d2,
                            ct: c.clone(),
                            crib_at: build_cribs(n, &a.cribs, &zero, d, d2).unwrap(),
                        });
                    }
                }
            }
            "del" => {
                for x in 0..=n {
                    let mut ct = c.clone();
                    ct.insert(x, WILD);
                    for sh in convs(1) {
                        if let Some(at) = build_cribs(n + 1, &a.cribs, &sh, -1, -1) {
                            out.push(Variant { kind: "del", x: x as i32, shifts: sh, drop: -1,
                drop2: -1, ct: ct.clone(), crib_at: at });
                        }
                    }
                }
            }
            "ins" => {
                for x in 0..n {
                    let mut ct = c.clone();
                    ct.remove(x);
                    for sh in convs(-1) {
                        if let Some(at) = build_cribs(n - 1, &a.cribs, &sh, -1, -1) {
                            out.push(Variant { kind: "ins", x: x as i32, shifts: sh, drop: -1,
                drop2: -1, ct: ct.clone(), crib_at: at });
                        }
                    }
                }
            }
            _ => panic!("unknown kind {}", kind),
        }
    }
    out
}

/// Columns of grid indices (row-major fill order). Single columnar: one index per cell.
/// AMSCO: cells hold 1 or 2 letters; `chk` alternates by (row+col) parity, `seq` alternates
/// in fill order; `start` is the size of cell (0,0); the last cell takes what remains.
fn build_columns(l: usize, w: usize, trans: &str, start: usize, seq: bool) -> Vec<Vec<usize>> {
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); w];
    if trans == "col" {
        for g in 0..l {
            cols[g % w].push(g);
        }
        return cols;
    }
    let mut pos = 0usize;
    let mut cell = 0usize;
    let mut row = 0usize;
    while pos < l {
        for c in 0..w {
            if pos >= l {
                break;
            }
            let parity = if seq { cell % 2 } else { (row + c) % 2 };
            let cap = if parity == 0 { start } else { 3 - start };
            let take = cap.min(l - pos);
            for _ in 0..take {
                cols[c].push(pos);
                pos += 1;
            }
            cell += 1;
        }
        row += 1;
    }
    cols
}

/// Grid variants for a transposition family: (label, start, seq).
fn grid_variants(trans: &str, w: usize) -> Vec<(&'static str, usize, bool)> {
    if trans == "col" {
        return vec![("col", 0, false)];
    }
    let mut v = vec![("chk1", 1, false), ("chk2", 2, false)];
    if w % 2 == 0 {
        v.push(("seq1", 1, true));
        v.push(("seq2", 2, true));
    }
    v
}

#[derive(Clone, Copy)]
struct Setting {
    w: usize,
    p: usize,
    kry: bool,
    beau: bool,
    trans_sub: bool, // false: Sub->Trans (residue = pt index), true: Trans->Sub (residue = ct index)
    inv: bool,       // false: fwd (row-write, column-read), true: inv
}

struct JobOut {
    nodes: u64,
    solutions: u64,
    capped: bool,
    solcapped: bool,
    stored: Vec<(Vec<u8>, Vec<u8>)>, // (read order, key)
}

fn solve(v: &Variant, s: Setting, cols: &[Vec<usize>], to_idx: &[u8; 26], cap: u64, maxsol: usize, solcap: u64) -> JobOut {
    let l = v.ct.len();
    let w = s.w;
    let lens: Vec<usize> = cols.iter().map(|c| c.len()).collect();
    // table[c][start] -> list of (residue, keyval); None = internally inconsistent
    let stride = l + 1;
    let mut ranges: Vec<(u32, u32, bool)> = vec![(0, 0, false); w * stride];
    let mut ent: Vec<(u8, u8)> = Vec::new();
    for c in 0..w {
        for start in 0..=(l - lens[c]) {
            let b = ent.len();
            let mut seen = [NONE; 16];
            let mut ok = true;
            for row in 0..lens[c] {
                let g = cols[c][row];
                let (ipt, ict) = if s.inv { (start + row, g) } else { (g, start + row) };
                let pl = v.crib_at[ipt];
                let cl = v.ct[ict];
                if pl == NONE || cl == WILD {
                    continue;
                }
                let pi = to_idx[pl as usize];
                let ci = to_idx[cl as usize];
                let kv = if s.beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                let res = (if s.trans_sub { ict } else { ipt }) % s.p;
                if seen[res] == NONE {
                    seen[res] = kv;
                    ent.push((res as u8, kv));
                } else if seen[res] != kv {
                    ok = false;
                    break;
                }
            }
            if !ok {
                ent.truncate(b);
            }
            ranges[c * stride + start] = (b as u32, ent.len() as u32, ok);
        }
    }
    struct Ctx<'a> {
        w: usize,
        stride: usize,
        lens: &'a [usize],
        ranges: &'a [(u32, u32, bool)],
        ent: &'a [(u8, u8)],
        perm: [u8; 16],
        nodes: u64,
        cap: u64,
        capped: bool,
        solutions: u64,
        solcap: u64,
        solcapped: bool,
        maxsol: usize,
        p: usize,
        stored: Vec<(Vec<u8>, Vec<u8>)>,
    }
    fn dfs(cx: &mut Ctx, rank: usize, start: usize, used: u32, key: [u8; 16]) {
        if rank == cx.w {
            cx.solutions += 1;
            if cx.stored.len() < cx.maxsol {
                cx.stored.push((cx.perm[..cx.w].to_vec(), key[..cx.p].to_vec()));
            }
            if cx.solutions >= cx.solcap {
                cx.solcapped = true;
            }
            return;
        }
        cx.nodes += 1;
        if cx.nodes >= cx.cap {
            cx.capped = true;
            return;
        }
        for c in 0..cx.w {
            if used & (1 << c) != 0 {
                continue;
            }
            let (b, e, ok) = cx.ranges[c * cx.stride + start];
            if !ok {
                continue;
            }
            let mut nk = key;
            let mut good = true;
            for &(res, kv) in &cx.ent[b as usize..e as usize] {
                let cur = nk[res as usize];
                if cur == NONE {
                    nk[res as usize] = kv;
                } else if cur != kv {
                    good = false;
                    break;
                }
            }
            if !good {
                continue;
            }
            cx.perm[rank] = c as u8;
            dfs(cx, rank + 1, start + cx.lens[c], used | (1 << c), nk);
            if cx.capped || cx.solcapped {
                return;
            }
        }
    }
    let mut cx = Ctx {
        w,
        stride,
        lens: &lens,
        ranges: &ranges,
        ent: &ent,
        perm: [0; 16],
        nodes: 0,
        cap,
        capped: false,
        solutions: 0,
        solcap,
        solcapped: false,
        maxsol,
        p: s.p,
        stored: Vec::new(),
    };
    dfs(&mut cx, 0, 0, 0, [NONE; 16]);
    JobOut { nodes: cx.nodes, solutions: cx.solutions, capped: cx.capped, solcapped: cx.solcapped, stored: cx.stored }
}

#[derive(Default, Clone)]
struct Agg {
    jobs: u64,
    jobs_with_sol: u64,
    solutions: u64,
    capped: u64,
    solcapped: u64,
    nodes: u64,
    variants_with_sol: std::collections::BTreeSet<usize>,
}

fn main() {
    let a = parse_args();
    let t0 = Instant::now();
    let variants = Arc::new(build_variants(&a));
    let mut std_idx = [0u8; 26];
    let mut kry_idx = [0u8; 26];
    for i in 0..26 {
        std_idx[i] = i as u8;
    }
    for (i, b) in KRY.bytes().enumerate() {
        kry_idx[(b - b'A') as usize] = i as u8;
    }
    // work units: (variant, w)
    let units: Vec<(usize, usize)> = (0..variants.len())
        .flat_map(|vi| (a.wmin..=a.wmax).map(move |w| (vi, w)))
        .collect();
    let units = Arc::new(units);
    let next = Arc::new(AtomicUsize::new(0));
    let agg: Arc<Mutex<BTreeMap<(String, usize, usize), Agg>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let sols: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let (pmin, pmax, cap, maxsol, solcap) = (a.pmin, a.pmax, a.cap, a.maxsol, a.solcap);
    let mut hs = Vec::new();
    for _ in 0..a.threads {
        let (variants, units, next, agg, sols) = (variants.clone(), units.clone(), next.clone(), agg.clone(), sols.clone());
        let trans = a.trans.clone();
        hs.push(std::thread::spawn(move || {
            let mut local: BTreeMap<(String, usize, usize), Agg> = BTreeMap::new();
            let mut lsols: Vec<String> = Vec::new();
            loop {
                let u = next.fetch_add(1, Ordering::Relaxed);
                if u >= units.len() {
                    break;
                }
                let (vi, w) = units[u];
                let v = &variants[vi];
                for (glabel, gstart, gseq) in grid_variants(&trans, w) {
                let cols = build_columns(v.ct.len(), w, &trans, gstart, gseq);
                for p in pmin..=pmax {
                    let e = local.entry((v.kind.to_string(), w, p)).or_default();
                    for bits in 0..16u32 {
                        let s = Setting {
                            w,
                            p,
                            kry: bits & 1 != 0,
                            beau: bits & 2 != 0,
                            trans_sub: bits & 4 != 0,
                            inv: bits & 8 != 0,
                        };
                        let idx = if s.kry { &kry_idx } else { &std_idx };
                        let o = solve(v, s, &cols, idx, cap, maxsol, solcap);
                        e.jobs += 1;
                        e.nodes += o.nodes;
                        if o.capped {
                            e.capped += 1;
                        }
                        if o.solcapped {
                            e.solcapped += 1;
                        }
                        if o.solutions > 0 {
                            e.jobs_with_sol += 1;
                            e.solutions += o.solutions;
                            e.variants_with_sol.insert(vi);
                            for (perm, key) in &o.stored {
                                let ks: Vec<String> = key.iter().map(|&k| if k == NONE { "-1".into() } else { k.to_string() }).collect();
                                lsols.push(format!(
                                    "{{\"trans\":\"{}\",\"grid\":\"{}\",\"kind\":\"{}\",\"x\":{},\"shifts\":{:?},\"drop\":{},\"drop2\":{},\"L\":{},\"w\":{},\"p\":{},\"alphabet\":\"{}\",\"mode\":\"{}\",\"order\":\"{}\",\"direction\":\"{}\",\"read_order\":{:?},\"key\":[{}],\"job_solutions\":{},\"job_solcapped\":{}}}",
                                    trans, glabel, v.kind, v.x, v.shifts, v.drop, v.drop2, v.ct.len(), w, p,
                                    if s.kry { "KRY" } else { "STD" },
                                    if s.beau { "Beau" } else { "Vig" },
                                    if s.trans_sub { "Trans->Sub" } else { "Sub->Trans" },
                                    if s.inv { "inv" } else { "fwd" },
                                    perm, ks.join(","), o.solutions, o.solcapped
                                ));
                            }
                        }
                    }
                }
                }
            }
            let mut g = agg.lock().unwrap();
            for (k, v) in local {
                let e = g.entry(k).or_default();
                e.jobs += v.jobs;
                e.jobs_with_sol += v.jobs_with_sol;
                e.solutions += v.solutions;
                e.capped += v.capped;
                e.solcapped += v.solcapped;
                e.nodes += v.nodes;
                e.variants_with_sol.extend(v.variants_with_sol);
            }
            sols.lock().unwrap().extend(lsols);
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let g = agg.lock().unwrap();
    let mut f = File::create(format!("{}_summary.json", a.out)).unwrap();
    let mut cells = Vec::new();
    let (mut tj, mut ts, mut tc, mut tn) = (0u64, 0u64, 0u64, 0u64);
    for ((kind, w, p), e) in g.iter() {
        tj += e.jobs;
        ts += e.solutions;
        tc += e.capped;
        tn += e.nodes;
        cells.push(format!(
            "{{\"kind\":\"{}\",\"w\":{},\"p\":{},\"jobs\":{},\"jobs_with_solution\":{},\"variants_with_solution\":{},\"solutions\":{},\"capped_jobs\":{},\"solcapped_jobs\":{},\"nodes\":{}}}",
            kind, w, p, e.jobs, e.jobs_with_sol, e.variants_with_sol.len(), e.solutions, e.capped, e.solcapped, e.nodes
        ));
    }
    writeln!(
        f,
        "{{\"trans\":\"{}\",\"ct\":\"{}\",\"variants\":{},\"wmin\":{},\"wmax\":{},\"pmin\":{},\"pmax\":{},\"kinds\":{:?},\"cap\":{},\"solcap\":{},\"threads\":{},\"elapsed_sec\":{:.2},\"total_jobs\":{},\"total_solutions\":{},\"total_capped\":{},\"total_nodes\":{},\"cells\":[\n{}\n]}}",
        a.trans, a.ct, variants.len(), a.wmin, a.wmax, a.pmin, a.pmax, a.kinds, a.cap, a.solcap, a.threads, elapsed, tj, ts, tc, tn,
        cells.join(",\n")
    )
    .unwrap();
    let mut fs = File::create(format!("{}_solutions.jsonl", a.out)).unwrap();
    for l in sols.lock().unwrap().iter() {
        writeln!(fs, "{}", l).unwrap();
    }
    eprintln!("done: variants={} jobs={} solutions={} capped={} nodes={} elapsed={:.1}s", variants.len(), tj, ts, tc, tn, elapsed);
}
