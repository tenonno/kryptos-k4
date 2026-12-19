use std::collections::VecDeque;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const ENE_START: usize = 21;
const ENE_PT: &str = "EASTNORTHEAST";
const BC_START: usize = 63;
const BC_PT: &str = "BERLINCLOCK";

struct Rng64(u64);
impl Rng64 {
    #[inline]
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

fn str_to_az(s: &str) -> Vec<u8> {
    s.bytes().filter(|b| b.is_ascii_alphabetic()).map(|b| b.to_ascii_uppercase() - b'A').collect()
}

fn expand_gromark(primer_str: &str, base: u8) -> [u8; N] {
    let digs: Vec<u8> = primer_str.bytes().map(|b| b - b'0').collect();
    assert_eq!(digs.len(), 5);
    let mut k = [0u8; N];
    for i in 0..5 { k[i] = digs[i]; }
    for i in 5..N { k[i] = (k[i - 5] + k[i - 4]) % base; }
    k
}

#[derive(Clone)]
struct Comp {
    p_mask: u32,
    c_mask: u32,
    p_members: Vec<(u8, u8)>, // (letter, rel_rank)
    c_members: Vec<(u8, u8)>, // (letter, rel_rank)
}

struct BipartiteLock {
    comps: Vec<Comp>,
    init_shifts: Vec<u8>,
    free_p: Vec<u8>,
    free_c: Vec<u8>,
}

fn rot26(mask: u32, t: u8) -> u32 {
    if t == 0 {
        mask
    } else {
        ((mask << t) | (mask >> (26 - t))) & ((1u32 << 26) - 1)
    }
}

fn build_bipartite_lock(ct: &[u8; N], cribs: &[(usize, u8)], k: &[u8; N]) -> Option<BipartiteLock> {
    let mut adj: [Vec<(usize, u8)>; 52] = std::array::from_fn(|_| Vec::new());
    let mut active = [false; 52];
    for &(pos, pv) in cribs {
        let u = pv as usize;
        let v = 26 + ct[pos] as usize;
        let w = k[pos] % 26;
        adj[u].push((v, w));
        adj[v].push((u, (26 - w) % 26));
        active[u] = true;
        active[v] = true;
    }

    let mut rel = [255u8; 52];
    let mut comps = Vec::new();
    for start in 0..52 {
        if !active[start] || rel[start] != 255 { continue; }
        rel[start] = 0;
        let mut q = VecDeque::new();
        q.push_back(start);
        let mut p_mask = 0u32;
        let mut c_mask = 0u32;
        let mut p_members = Vec::new();
        let mut c_members = Vec::new();
        if start < 26 { p_mask |= 1; p_members.push((start as u8, 0)); }
        else { c_mask |= 1; c_members.push(((start - 26) as u8, 0)); }

        while let Some(u) = q.pop_front() {
            let ru = rel[u];
            for &(v, w) in &adj[u] {
                let rv = (ru + w) % 26;
                if rel[v] == 255 {
                    if v < 26 {
                        if (p_mask & (1u32 << rv)) != 0 { return None; }
                        p_mask |= 1u32 << rv;
                        p_members.push((v as u8, rv));
                    } else {
                        if (c_mask & (1u32 << rv)) != 0 { return None; }
                        c_mask |= 1u32 << rv;
                        c_members.push(((v - 26) as u8, rv));
                    }
                    rel[v] = rv;
                    q.push_back(v);
                } else if rel[v] != rv {
                    return None;
                }
            }
        }
        comps.push(Comp { p_mask, c_mask, p_members, c_members });
    }
    comps.sort_by(|a, b| (b.p_members.len() + b.c_members.len()).cmp(&(a.p_members.len() + a.c_members.len())));

    let mut shifts = vec![0u8; comps.len()];
    fn pack(idx: usize, up: u32, uc: u32, comps: &[Comp], shifts: &mut [u8]) -> bool {
        if idx == comps.len() { return true; }
        let t_lim = if idx == 0 { 1 } else { 26 };
        for t in 0..t_lim {
            let pm = rot26(comps[idx].p_mask, t);
            let cm = rot26(comps[idx].c_mask, t);
            if (up & pm) == 0 && (uc & cm) == 0 {
                shifts[idx] = t;
                if pack(idx + 1, up | pm, uc | cm, comps, shifts) { return true; }
            }
        }
        false
    }
    if !pack(0, 0, 0, &comps, &mut shifts) {
        return None;
    }

    let mut free_p = Vec::new();
    let mut free_c = Vec::new();
    for ch in 0..26 {
        if !active[ch] { free_p.push(ch as u8); }
        if !active[26 + ch] { free_c.push(ch as u8); }
    }
    Some(BipartiteLock { comps, init_shifts: shifts, free_p, free_c })
}

#[inline]
fn materialize(
    lock: &BipartiteLock,
    shifts: &[u8],
    free_p_ord: &[u8],
    free_c_ord: &[u8],
    inv_p: &mut [u8; 26],   // rank -> plaintext letter
    c_rank: &mut [u8; 26],  // ciphertext letter -> rank
) {
    let mut p_used = 0u32;
    let mut c_used = 0u32;
    for (ci, comp) in lock.comps.iter().enumerate() {
        let sh = shifts[ci];
        for &(ch, rv) in &comp.p_members {
            let rk = (rv + sh) % 26;
            inv_p[rk as usize] = ch;
            p_used |= 1u32 << rk;
        }
        for &(ch, rv) in &comp.c_members {
            let rk = (rv + sh) % 26;
            c_rank[ch as usize] = rk;
            c_used |= 1u32 << rk;
        }
    }
    let mut fi = 0usize;
    for rk in 0..26 {
        if (p_used & (1u32 << rk)) == 0 {
            inv_p[rk] = free_p_ord[fi];
            fi += 1;
        }
    }
    let mut ci = 0usize;
    for rk in 0..26u8 {
        if (c_used & (1u32 << rk)) == 0 {
            c_rank[free_c_ord[ci] as usize] = rk;
            ci += 1;
        }
    }
}

#[inline]
fn decrypt_and_score(
    ct: &[u8; N],
    k: &[u8; N],
    inv_p: &[u8; 26],
    c_rank: &[u8; 26],
    quads: &[f32],
    pt: &mut [u8; N],
) -> f64 {
    for i in 0..N {
        let cr = c_rank[ct[i] as usize];
        let pr = if cr >= k[i] { cr - k[i] } else { cr + 26 - k[i] };
        pt[i] = inv_p[pr as usize];
    }
    let mut sc = 0.0f64;
    let mut idx = (pt[0] as usize) * 676 + (pt[1] as usize) * 26 + (pt[2] as usize);
    for i in 3..N {
        idx = (idx % 17576) * 26 + (pt[i] as usize);
        sc += quads[idx] as f64;
    }
    sc
}

fn verify_full_reencrypt(ct: &[u8; N], pt: &[u8; N], cribs: &[(usize, u8)], k: &[u8; N], inv_p: &[u8; 26], c_rank: &[u8; 26]) {
    let mut p_rank = [255u8; 26];
    let mut inv_c = [255u8; 26];
    for rk in 0..26u8 {
        p_rank[inv_p[rk as usize] as usize] = rk;
        inv_c[c_rank[rk as usize] as usize] = rk;
    }
    for i in 0..26 {
        assert_ne!(p_rank[i], 255);
        assert_ne!(inv_c[i], 255);
    }
    for &(pos, pv) in cribs {
        assert_eq!(pt[pos], pv, "Crib mismatch at pos {}", pos);
    }
    for i in 0..N {
        let cr = (p_rank[pt[i] as usize] + k[i]) % 26;
        assert_eq!(inv_c[cr as usize], ct[i], "Re-encryption mismatch at pos {}", i);
    }
}

struct SeedResult {
    score: f64,
    pt: [u8; N],
    alpha_p: String,
    alpha_c: String,
}

fn run_sa_seed(
    lock: &BipartiteLock,
    ct: &[u8; N],
    cribs: &[(usize, u8)],
    k: &[u8; N],
    quads: &[f32],
    steps: usize,
    seed: u64,
) -> SeedResult {
    let mut rng = Rng64(seed ^ 0xD1B54A32D192ED03);
    let m = lock.comps.len();
    let mut shifts = lock.init_shifts.clone();
    let mut free_p = lock.free_p.clone();
    let mut free_c = lock.free_c.clone();

    // Randomize initial free permutations
    for i in (1..free_p.len()).rev() {
        let j = (rng.next() as usize) % (i + 1);
        free_p.swap(i, j);
    }
    for i in (1..free_c.len()).rev() {
        let j = (rng.next() as usize) % (i + 1);
        free_c.swap(i, j);
    }

    let mut inv_p = [0u8; 26];
    let mut c_rank = [0u8; 26];
    let mut pt = [0u8; N];
    materialize(lock, &shifts, &free_p, &free_c, &mut inv_p, &mut c_rank);
    let mut cur_sc = decrypt_and_score(ct, k, &inv_p, &c_rank, quads, &mut pt);

    let mut best_sc = cur_sc;
    let mut best_inv_p = inv_p;
    let mut best_c_rank = c_rank;
    let mut best_pt = pt;

    let t_start = 4.0f64;
    let t_end = 0.08f64;
    let log_ratio = (t_end / t_start).ln();
    let inv_steps = 1.0 / (steps.max(1) as f64);

    let np = free_p.len();
    let nc = free_c.len();

    for step in 0..steps {
        let temp = if (step & 255) == 0 {
            t_start * (log_ratio * (step as f64 * inv_steps)).exp()
        } else {
            t_start * (log_ratio * ((step & !255) as f64 * inv_steps)).exp()
        };

        let r = rng.next() % 100;
        if r < 42 && np >= 2 {
            // Swap two free P letters
            let i = (rng.next() as usize) % np;
            let mut j = (rng.next() as usize) % (np - 1);
            if j >= i { j += 1; }
            free_p.swap(i, j);
            materialize(lock, &shifts, &free_p, &free_c, &mut inv_p, &mut c_rank);
            let new_sc = decrypt_and_score(ct, k, &inv_p, &c_rank, quads, &mut pt);
            let diff = new_sc - cur_sc;
            if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                cur_sc = new_sc;
                if new_sc > best_sc {
                    best_sc = new_sc; best_inv_p = inv_p; best_c_rank = c_rank; best_pt = pt;
                }
            } else {
                free_p.swap(i, j);
            }
        } else if r < 84 && nc >= 2 {
            // Swap two free C letters
            let i = (rng.next() as usize) % nc;
            let mut j = (rng.next() as usize) % (nc - 1);
            if j >= i { j += 1; }
            free_c.swap(i, j);
            materialize(lock, &shifts, &free_p, &free_c, &mut inv_p, &mut c_rank);
            let new_sc = decrypt_and_score(ct, k, &inv_p, &c_rank, quads, &mut pt);
            let diff = new_sc - cur_sc;
            if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                cur_sc = new_sc;
                if new_sc > best_sc {
                    best_sc = new_sc; best_inv_p = inv_p; best_c_rank = c_rank; best_pt = pt;
                }
            } else {
                free_c.swap(i, j);
            }
        } else if m > 1 {
            // Shift a non-anchor crib component c in 1..m
            let c_idx = 1 + (rng.next() as usize) % (m - 1);
            let mut other_p = 0u32;
            let mut other_c = 0u32;
            for ci in 0..m {
                if ci != c_idx {
                    other_p |= rot26(lock.comps[ci].p_mask, shifts[ci]);
                    other_c |= rot26(lock.comps[ci].c_mask, shifts[ci]);
                }
            }
            let old_sh = shifts[c_idx];
            let new_sh = (rng.next() % 26) as u8;
            if new_sh == old_sh { continue; }
            let pm = rot26(lock.comps[c_idx].p_mask, new_sh);
            let cm = rot26(lock.comps[c_idx].c_mask, new_sh);
            if (other_p & pm) != 0 || (other_c & cm) != 0 { continue; }

            shifts[c_idx] = new_sh;
            materialize(lock, &shifts, &free_p, &free_c, &mut inv_p, &mut c_rank);
            let new_sc = decrypt_and_score(ct, k, &inv_p, &c_rank, quads, &mut pt);
            let diff = new_sc - cur_sc;
            if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                cur_sc = new_sc;
                if new_sc > best_sc {
                    best_sc = new_sc; best_inv_p = inv_p; best_c_rank = c_rank; best_pt = pt;
                }
            } else {
                shifts[c_idx] = old_sh;
            }
        }
    }

    verify_full_reencrypt(ct, &best_pt, cribs, k, &best_inv_p, &best_c_rank);
    let alpha_p: String = best_inv_p.iter().map(|&b| (b'A' + b) as char).collect();
    let mut inv_c = [0u8; 26];
    for ch in 0..26u8 { inv_c[best_c_rank[ch as usize] as usize] = ch; }
    let alpha_c: String = inv_c.iter().map(|&b| (b'A' + b) as char).collect();

    SeedResult { score: best_sc, pt: best_pt, alpha_p, alpha_c }
}

fn load_quadgrams(path: &str) -> Vec<f32> {
    let mut bytes = Vec::new();
    File::open(path).expect("open quadgrams").read_to_end(&mut bytes).expect("read quadgrams");
    assert_eq!(bytes.len(), 456976 * 4);
    let mut out = Vec::with_capacity(456976);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut quad_path = String::new();
    let mut jobs_path = String::new();
    let mut steps: usize = 400_000;
    let mut seeds: usize = 8;
    let mut threads: usize = 2;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--quads" => { i += 1; quad_path = args[i].clone(); }
            "--jobs" => { i += 1; jobs_path = args[i].clone(); }
            "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
            "--seeds" => { i += 1; seeds = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().min(2).max(1); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let quads = Arc::new(load_quadgrams(&quad_path));
    // Jobs TSV: label \t base \t primer \t ct97
    let mut jobs: Vec<(usize, String, u8, String, [u8; N])> = Vec::new();
    for (idx, line) in BufReader::new(File::open(&jobs_path).expect("open jobs")).lines().enumerate() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') { continue; }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        let label = parts[0].to_string();
        let base: u8 = parts[1].parse().unwrap();
        let primer = parts[2].to_string();
        let ct_vec = str_to_az(if parts.len() > 3 { parts[3] } else { K4_CT });
        assert_eq!(ct_vec.len(), N);
        let mut ct_arr = [0u8; N];
        ct_arr.copy_from_slice(&ct_vec);
        jobs.push((idx, label, base, primer, ct_arr));
    }

    let mut cribs = Vec::new();
    for (j, p) in str_to_az(ENE_PT).into_iter().enumerate() { cribs.push((ENE_START + j, p)); }
    for (j, p) in str_to_az(BC_PT).into_iter().enumerate() { cribs.push((BC_START + j, p)); }
    let cribs = Arc::new(cribs);

    let mut is_crib = [false; N];
    for &(pos, _) in cribs.iter() { is_crib[pos] = true; }
    let is_crib = Arc::new(is_crib);

    let jobs = Arc::new(jobs);
    let next_job = Arc::new(AtomicUsize::new(0));
    let out_vec: Arc<Mutex<Vec<(usize, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let t0 = Instant::now();

    let mut handles = Vec::new();
    for _ in 0..threads {
        let quads = Arc::clone(&quads);
        let jobs = Arc::clone(&jobs);
        let cribs = Arc::clone(&cribs);
        let is_crib = Arc::clone(&is_crib);
        let next_job = Arc::clone(&next_job);
        let out_vec = Arc::clone(&out_vec);

        handles.push(thread::spawn(move || {
            loop {
                let ji = next_job.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs.len() { break; }
                let (orig_idx, ref label, base, ref primer, ref ct) = jobs[ji];
                let k = expand_gromark(primer, base);
                let lock = match build_bipartite_lock(ct, &cribs, &k) {
                    Some(l) => l,
                    None => {
                        let s = format!("{{\"label\":\"{}\",\"base\":{},\"primer\":\"{}\",\"feasible\":false}}", label, base, primer);
                        out_vec.lock().unwrap().push((orig_idx, s));
                        continue;
                    }
                };
                let mut sres = Vec::with_capacity(seeds);
                for sd in 0..seeds {
                    let seed_val = ((orig_idx as u64 + 1) * 1000003) ^ ((sd as u64 + 1) * 9176123) ^ 0xABCDEF01;
                    sres.push(run_sa_seed(&lock, ct, &cribs, &k, &quads, steps, seed_val));
                }
                sres.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
                // Pairwise agreement on 73 hidden chars between best seed and second-best seed
                let mut agree_top2 = 0usize;
                if sres.len() >= 2 {
                    for pos in 0..N {
                        if !is_crib[pos] && sres[0].pt[pos] == sres[1].pt[pos] {
                            agree_top2 += 1;
                        }
                    }
                }
                let best = &sres[0];
                let pt_str: String = best.pt.iter().map(|&b| (b'A' + b) as char).collect();
                let scores_str: Vec<String> = sres.iter().map(|x| format!("{:.2}", x.score)).collect();
                let rec = format!(
                    "{{\"label\":\"{}\",\"base\":{},\"primer\":\"{}\",\"feasible\":true,\"best_score\":{:.3},\"mean_quad\":{:.4},\"top2_agree_73\":{},\"seed_scores\":[{}],\"best_pt\":\"{}\",\"alpha_p\":\"{}\",\"alpha_c\":\"{}\"}}",
                    label, base, primer, best.score, best.score / 94.0, agree_top2, scores_str.join(","), pt_str, best.alpha_p, best.alpha_c
                );
                out_vec.lock().unwrap().push((orig_idx, rec));
            }
        }));
    }
    for h in handles { h.join().unwrap(); }
    let mut ov = out_vec.lock().unwrap();
    ov.sort_by_key(|x| x.0);
    println!("{{\"elapsed_sec\":{:.3},\"steps\":{},\"seeds\":{},\"threads\":{},\"results\":[", t0.elapsed().as_secs_f64(), steps, seeds, threads);
    for (idx, (_, s)) in ov.iter().enumerate() {
        if idx > 0 { println!(","); }
        print!("  {}", s);
    }
    println!("\n]}}");
}
