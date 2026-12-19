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
const HT_SIZE: usize = 1 << 20;
const HT_MASK: usize = HT_SIZE - 1;
const FULL26: u32 = (1u32 << 26) - 1;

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

fn expand_gromark(primer_csv: &str, base: u8) -> [u8; N] {
    let digs: Vec<u8> = if primer_csv.contains(',') {
        primer_csv.split(',').map(|s| s.parse::<u8>().unwrap()).collect()
    } else {
        primer_csv.bytes().map(|b| b - b'0').collect()
    };
    let l = digs.len();
    assert!(l >= 2 && l <= 16);
    let mut k = [0u8; N];
    for i in 0..l { k[i] = digs[i]; }
    for i in l..N { k[i] = (k[i - l] + k[i - l + 1]) % base; }
    k
}

#[inline]
fn rot26(mask: u32, t: u8) -> u32 {
    if t == 0 { mask } else { ((mask << t) | (mask >> (26 - t))) & FULL26 }
}

#[derive(Clone)]
struct Comp {
    p_mask: u32,
    c_mask: u32,
    p_members: Vec<(u8, u8)>,
    c_members: Vec<(u8, u8)>,
}

struct BipartiteProblem {
    comps: Vec<Comp>,
    packings: Vec<Vec<u8>>, // all feasible shift vectors [0, t1, ..., t_{m-1}]
    free_p_letters: Vec<u8>,
    free_c_letters: Vec<u8>,
    is_forced_noncrib: [bool; N],
    forced_noncrib_count: usize,
}

fn build_problem(ct: &[u8; N], cribs: &[(usize, u8)], k: &[u8; N]) -> Option<BipartiteProblem> {
    let mut adj: [Vec<(usize, u8)>; 52] = std::array::from_fn(|_| Vec::new());
    let mut active = [false; 52];
    let mut is_crib = [false; N];
    for &(pos, pv) in cribs {
        is_crib[pos] = true;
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
    let m = comps.len();

    // Compute logically forced non-crib positions
    let mut is_forced_noncrib = [false; N];
    let mut forced_noncrib_count = 0usize;
    for pos in 0..N {
        if is_crib[pos] { continue; }
        let c_ch = ct[pos];
        for comp in &comps {
            if let Some(&(_, rc)) = comp.c_members.iter().find(|&&(ch, _)| ch == c_ch) {
                let target_rp = (rc + 26 - k[pos]) % 26;
                if comp.p_members.iter().any(|&(_, rp)| rp == target_rp) {
                    is_forced_noncrib[pos] = true;
                    forced_noncrib_count += 1;
                }
                break;
            }
        }
    }

    // Enumerate ALL feasible packings (cap at 50,000 for safety; K4 primers have 490..3,422)
    let mut packings: Vec<Vec<u8>> = Vec::new();
    let mut cur = vec![0u8; m];
    fn enum_pack(idx: usize, up: u32, uc: u32, comps: &[Comp], cur: &mut [u8], out: &mut Vec<Vec<u8>>) {
        if out.len() >= 50_000 { return; }
        if idx == comps.len() {
            out.push(cur.to_vec());
            return;
        }
        let t_lim = if idx == 0 { 1 } else { 26 };
        for t in 0..t_lim {
            let pm = rot26(comps[idx].p_mask, t);
            let cm = rot26(comps[idx].c_mask, t);
            if (up & pm) == 0 && (uc & cm) == 0 {
                cur[idx] = t;
                enum_pack(idx + 1, up | pm, uc | cm, comps, cur, out);
            }
        }
    }
    enum_pack(0, 0, 0, &comps, &mut cur, &mut packings);
    if packings.is_empty() {
        return None;
    }

    let mut free_p_letters = Vec::new();
    let mut free_c_letters = Vec::new();
    for ch in 0..26 {
        if !active[ch] { free_p_letters.push(ch as u8); }
        if !active[26 + ch] { free_c_letters.push(ch as u8); }
    }

    Some(BipartiteProblem {
        comps,
        packings,
        free_p_letters,
        free_c_letters,
        is_forced_noncrib,
        forced_noncrib_count,
    })
}

struct LangModel {
    quads: Vec<f32>,
    p5_keys: Vec<u32>,
    p5_vals: Vec<f32>,
}

impl LangModel {
    #[inline]
    fn lookup_5(&self, key5: u32) -> Option<f32> {
        let mut h = (key5.wrapping_mul(2654435761) as usize) & HT_MASK;
        loop {
            let k = self.p5_keys[h];
            if k == key5 { return Some(self.p5_vals[h]); }
            if k == 0xFFFFFFFF { return None; }
            h = (h + 1) & HT_MASK;
        }
    }

    /// Interpolated 5-gram + 4-gram score over the 97-char plaintext.
    #[inline]
    fn score(&self, pt: &[u8; N]) -> f64 {
        let mut sc = 0.0f64;
        // First 4-gram (pos 0..3)
        let mut idx4 = (pt[0] as usize) * 17576 + (pt[1] as usize) * 676 + (pt[2] as usize) * 26 + (pt[3] as usize);
        sc += self.quads[idx4] as f64;
        for i in 4..N {
            let key5 = (idx4 as u32) * 26 + (pt[i] as u32);
            idx4 = (idx4 % 17576) * 26 + (pt[i] as usize);
            let q4 = self.quads[idx4] as f64;
            if let Some(q5) = self.lookup_5(key5) {
                sc += 0.65 * (q5 as f64) + 0.35 * q4;
            } else {
                sc += q4 - 1.25;
            }
        }
        sc
    }
}

#[derive(Clone)]
struct State {
    shifts: Vec<u8>,
    inv_p: [u8; 26],   // rank -> PT letter
    inv_c: [u8; 26],   // rank -> CT letter
    c_rank: [u8; 26],  // CT letter -> rank
    p_free_ranks: Vec<u8>, // ranks currently holding free P letters
    c_free_ranks: Vec<u8>, // ranks currently holding free C letters
    score: f64,
}

impl State {
    fn from_packing(prob: &BipartiteProblem, shifts: Vec<u8>, rng: &mut Rng64, ct: &[u8; N], k: &[u8; N], lm: &LangModel) -> Self {
        let mut inv_p = [255u8; 26];
        let mut inv_c = [255u8; 26];
        let mut c_rank = [255u8; 26];
        for (ci, comp) in prob.comps.iter().enumerate() {
            let sh = shifts[ci];
            for &(ch, rv) in &comp.p_members {
                inv_p[((rv + sh) % 26) as usize] = ch;
            }
            for &(ch, rv) in &comp.c_members {
                let rk = (rv + sh) % 26;
                inv_c[rk as usize] = ch;
                c_rank[ch as usize] = rk;
            }
        }
        let mut fp = prob.free_p_letters.clone();
        let mut fc = prob.free_c_letters.clone();
        for i in (1..fp.len()).rev() { let j = (rng.next() as usize) % (i + 1); fp.swap(i, j); }
        for i in (1..fc.len()).rev() { let j = (rng.next() as usize) % (i + 1); fc.swap(i, j); }
        let mut p_free_ranks = Vec::with_capacity(fp.len());
        let mut c_free_ranks = Vec::with_capacity(fc.len());
        let mut pi = 0;
        let mut ci = 0;
        for rk in 0..26u8 {
            if inv_p[rk as usize] == 255 {
                inv_p[rk as usize] = fp[pi];
                p_free_ranks.push(rk);
                pi += 1;
            }
            if inv_c[rk as usize] == 255 {
                inv_c[rk as usize] = fc[ci];
                c_rank[fc[ci] as usize] = rk;
                c_free_ranks.push(rk);
                ci += 1;
            }
        }
        let mut st = State { shifts, inv_p, inv_c, c_rank, p_free_ranks, c_free_ranks, score: 0.0 };
        st.score = st.eval(ct, k, lm);
        st
    }

    #[inline]
    fn eval(&self, ct: &[u8; N], k: &[u8; N], lm: &LangModel) -> f64 {
        let mut pt = [0u8; N];
        for i in 0..N {
            let cr = self.c_rank[ct[i] as usize];
            let pr = if cr >= k[i] { cr - k[i] } else { cr + 26 - k[i] };
            pt[i] = self.inv_p[pr as usize];
        }
        lm.score(&pt)
    }

    fn decrypt(&self, ct: &[u8; N], k: &[u8; N]) -> [u8; N] {
        let mut pt = [0u8; N];
        for i in 0..N {
            let cr = self.c_rank[ct[i] as usize];
            let pr = if cr >= k[i] { cr - k[i] } else { cr + 26 - k[i] };
            pt[i] = self.inv_p[pr as usize];
        }
        pt
    }

    /// Localized displacement transition to a new feasible packing `new_shifts`:
    /// Free letters sitting in ranks that remain free DO NOT MOVE!
    /// Only free letters displaced by newly occupied crib ranks move into the newly vacated ranks.
    fn apply_packing_localized(&self, prob: &BipartiteProblem, new_shifts: &[u8], ct: &[u8; N], k: &[u8; N], lm: &LangModel) -> State {
        let mut new_inv_p = [255u8; 26];
        let mut new_inv_c = [255u8; 26];
        let mut new_c_rank = [255u8; 26];

        // 1. Place all crib components at new_shifts
        for (ci, comp) in prob.comps.iter().enumerate() {
            let sh = new_shifts[ci];
            for &(ch, rv) in &comp.p_members {
                new_inv_p[((rv + sh) % 26) as usize] = ch;
            }
            for &(ch, rv) in &comp.c_members {
                let rk = (rv + sh) % 26;
                new_inv_c[rk as usize] = ch;
                new_c_rank[ch as usize] = rk;
            }
        }

        // 2. Keep free P letters that are still in free ranks; collect displaced ones
        let mut displaced_p = [0u8; 26];
        let mut dp_cnt = 0usize;
        for &rk in &self.p_free_ranks {
            let ch = self.inv_p[rk as usize];
            if new_inv_p[rk as usize] == 255 {
                new_inv_p[rk as usize] = ch;
            } else {
                displaced_p[dp_cnt] = ch;
                dp_cnt += 1;
            }
        }
        let mut new_p_free_ranks = Vec::with_capacity(self.p_free_ranks.len());
        let mut di = 0usize;
        for rk in 0..26u8 {
            if new_inv_p[rk as usize] == 255 {
                new_inv_p[rk as usize] = displaced_p[di];
                di += 1;
            }
        }
        // Build new_p_free_ranks from all ranks not occupied by crib P components
        let mut p_crib_mask = 0u32;
        for (ci, comp) in prob.comps.iter().enumerate() {
            p_crib_mask |= rot26(comp.p_mask, new_shifts[ci]);
        }
        for rk in 0..26u8 {
            if (p_crib_mask & (1u32 << rk)) == 0 {
                new_p_free_ranks.push(rk);
            }
        }

        // 3. Same localized displacement for free C letters
        let mut displaced_c = [0u8; 26];
        let mut dc_cnt = 0usize;
        for &rk in &self.c_free_ranks {
            let ch = self.inv_c[rk as usize];
            if new_inv_c[rk as usize] == 255 {
                new_inv_c[rk as usize] = ch;
                new_c_rank[ch as usize] = rk;
            } else {
                displaced_c[dc_cnt] = ch;
                dc_cnt += 1;
            }
        }
        let mut dci = 0usize;
        for rk in 0..26u8 {
            if new_inv_c[rk as usize] == 255 {
                let ch = displaced_c[dci];
                new_inv_c[rk as usize] = ch;
                new_c_rank[ch as usize] = rk;
                dci += 1;
            }
        }
        let mut c_crib_mask = 0u32;
        for (ci, comp) in prob.comps.iter().enumerate() {
            c_crib_mask |= rot26(comp.c_mask, new_shifts[ci]);
        }
        let mut new_c_free_ranks = Vec::with_capacity(self.c_free_ranks.len());
        for rk in 0..26u8 {
            if (c_crib_mask & (1u32 << rk)) == 0 {
                new_c_free_ranks.push(rk);
            }
        }

        let mut st = State {
            shifts: new_shifts.to_vec(),
            inv_p: new_inv_p,
            inv_c: new_inv_c,
            c_rank: new_c_rank,
            p_free_ranks: new_p_free_ranks,
            c_free_ranks: new_c_free_ranks,
            score: 0.0,
        };
        st.score = st.eval(ct, k, lm);
        st
    }
}

fn verify_full_reencrypt(ct: &[u8; N], pt: &[u8; N], cribs: &[(usize, u8)], k: &[u8; N], inv_p: &[u8; 26], inv_c: &[u8; 26]) {
    let mut p_rank = [255u8; 26];
    let mut c_seen = [false; 26];
    for rk in 0..26u8 {
        assert_eq!(p_rank[inv_p[rk as usize] as usize], 255);
        p_rank[inv_p[rk as usize] as usize] = rk;
        assert!(!c_seen[inv_c[rk as usize] as usize]);
        c_seen[inv_c[rk as usize] as usize] = true;
    }
    for &(pos, pv) in cribs { assert_eq!(pt[pos], pv); }
    for i in 0..N {
        let cr = (p_rank[pt[i] as usize] + k[i]) % 26;
        assert_eq!(inv_c[cr as usize], ct[i]);
    }
}

struct RestartResult {
    score: f64,
    pt: [u8; N],
    alpha_p: String,
    alpha_c: String,
}

/// Replica Exchange (Parallel Tempering) over 6 temperatures with localized moves + global packing jumps.
fn run_pt_restart(
    prob: &BipartiteProblem,
    ct: &[u8; N],
    cribs: &[(usize, u8)],
    k: &[u8; N],
    lm: &LangModel,
    steps_per_replica: usize,
    seed: u64,
) -> RestartResult {
    const TEMPS: [f64; 6] = [0.08, 0.18, 0.40, 0.90, 2.0, 4.5];
    let mut rng = Rng64(seed ^ 0x9E3779B97F4A7C15);
    let m = prob.comps.len();
    let n_pack = prob.packings.len();

    let mut replicas: Vec<State> = (0..6)
        .map(|_| {
            let pi = (rng.next() as usize) % n_pack;
            State::from_packing(prob, prob.packings[pi].clone(), &mut rng, ct, k, lm)
        })
        .collect();

    let mut best = replicas[0].clone();
    for r in &replicas {
        if r.score > best.score { best = r.clone(); }
    }

    let swap_interval = 200usize;
    let n_blocks = steps_per_replica / swap_interval;
    let mut parity = 0usize;

    for _block in 0..n_blocks {
        for (ri, rep) in replicas.iter_mut().enumerate() {
            let temp = TEMPS[ri];
            let np = rep.p_free_ranks.len();
            let nc = rep.c_free_ranks.len();

            for _ in 0..swap_interval {
                let mv = rng.next() % 100;
                if mv < 30 && np >= 2 {
                    // Move 1: Single free P-swap
                    let i = (rng.next() as usize) % np;
                    let mut j = (rng.next() as usize) % (np - 1);
                    if j >= i { j += 1; }
                    let r1 = rep.p_free_ranks[i] as usize;
                    let r2 = rep.p_free_ranks[j] as usize;
                    rep.inv_p.swap(r1, r2);
                    let new_sc = rep.eval(ct, k, lm);
                    let diff = new_sc - rep.score;
                    if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                        rep.score = new_sc;
                        if new_sc > best.score { best = rep.clone(); }
                    } else {
                        rep.inv_p.swap(r1, r2);
                    }
                } else if mv < 60 && nc >= 2 {
                    // Move 2: Single free C-swap
                    let i = (rng.next() as usize) % nc;
                    let mut j = (rng.next() as usize) % (nc - 1);
                    if j >= i { j += 1; }
                    let r1 = rep.c_free_ranks[i] as usize;
                    let r2 = rep.c_free_ranks[j] as usize;
                    let c1 = rep.inv_c[r1] as usize;
                    let c2 = rep.inv_c[r2] as usize;
                    rep.inv_c.swap(r1, r2);
                    rep.c_rank[c1] = r2 as u8;
                    rep.c_rank[c2] = r1 as u8;
                    let new_sc = rep.eval(ct, k, lm);
                    let diff = new_sc - rep.score;
                    if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                        rep.score = new_sc;
                        if new_sc > best.score { best = rep.clone(); }
                    } else {
                        rep.inv_c.swap(r1, r2);
                        rep.c_rank[c1] = r1 as u8;
                        rep.c_rank[c2] = r2 as u8;
                    }
                } else if mv < 75 && np >= 2 && nc >= 2 {
                    // Move 3: Joint constrained P+C swap
                    let i1 = (rng.next() as usize) % np;
                    let mut j1 = (rng.next() as usize) % (np - 1);
                    if j1 >= i1 { j1 += 1; }
                    let rp1 = rep.p_free_ranks[i1] as usize;
                    let rp2 = rep.p_free_ranks[j1] as usize;

                    let i2 = (rng.next() as usize) % nc;
                    let mut j2 = (rng.next() as usize) % (nc - 1);
                    if j2 >= i2 { j2 += 1; }
                    let rc1 = rep.c_free_ranks[i2] as usize;
                    let rc2 = rep.c_free_ranks[j2] as usize;
                    let c1 = rep.inv_c[rc1] as usize;
                    let c2 = rep.inv_c[rc2] as usize;

                    rep.inv_p.swap(rp1, rp2);
                    rep.inv_c.swap(rc1, rc2);
                    rep.c_rank[c1] = rc2 as u8;
                    rep.c_rank[c2] = rc1 as u8;
                    let new_sc = rep.eval(ct, k, lm);
                    let diff = new_sc - rep.score;
                    if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                        rep.score = new_sc;
                        if new_sc > best.score { best = rep.clone(); }
                    } else {
                        rep.inv_p.swap(rp1, rp2);
                        rep.inv_c.swap(rc1, rc2);
                        rep.c_rank[c1] = rc1 as u8;
                        rep.c_rank[c2] = rc2 as u8;
                    }
                } else if mv < 95 && m > 1 {
                    // Move 4: Localized single-component shift
                    let ci = 1 + (rng.next() as usize) % (m - 1);
                    let mut other_p = 0u32;
                    let mut other_c = 0u32;
                    for j in 0..m {
                        if j != ci {
                            other_p |= rot26(prob.comps[j].p_mask, rep.shifts[j]);
                            other_c |= rot26(prob.comps[j].c_mask, rep.shifts[j]);
                        }
                    }
                    let new_sh = (rng.next() % 26) as u8;
                    if new_sh == rep.shifts[ci] { continue; }
                    if (other_p & rot26(prob.comps[ci].p_mask, new_sh)) != 0
                        || (other_c & rot26(prob.comps[ci].c_mask, new_sh)) != 0
                    {
                        continue;
                    }
                    let mut nsh = rep.shifts.clone();
                    nsh[ci] = new_sh;
                    let cand = rep.apply_packing_localized(prob, &nsh, ct, k, lm);
                    let diff = cand.score - rep.score;
                    if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                        *rep = cand;
                        if rep.score > best.score { best = rep.clone(); }
                    }
                } else if n_pack > 1 {
                    // Move 5: Global packing jump (exact ergodicity across disconnected packing graphs!)
                    let pi = (rng.next() as usize) % n_pack;
                    let cand = rep.apply_packing_localized(prob, &prob.packings[pi], ct, k, lm);
                    let diff = cand.score - rep.score;
                    if diff >= 0.0 || rng.next_f64() < (diff / temp).exp() {
                        *rep = cand;
                        if rep.score > best.score { best = rep.clone(); }
                    }
                }
            }
        }

        // Metropolis replica exchange between adjacent temperatures
        let mut idx = parity;
        while idx + 1 < 6 {
            let d_beta = (1.0 / TEMPS[idx]) - (1.0 / TEMPS[idx + 1]);
            let d_e = replicas[idx + 1].score - replicas[idx].score;
            let log_acc = d_beta * d_e;
            if log_acc >= 0.0 || rng.next_f64() < log_acc.exp() {
                replicas.swap(idx, idx + 1);
            }
            idx += 2;
        }
        parity ^= 1;
    }

    let pt = best.decrypt(ct, k);
    verify_full_reencrypt(ct, &pt, cribs, k, &best.inv_p, &best.inv_c);
    let alpha_p: String = best.inv_p.iter().map(|&b| (b'A' + b) as char).collect();
    let alpha_c: String = best.inv_c.iter().map(|&b| (b'A' + b) as char).collect();
    RestartResult { score: best.score, pt, alpha_p, alpha_c }
}

fn load_f32_vec(path: &str, expected: usize) -> Vec<f32> {
    let mut bytes = Vec::new();
    File::open(path).expect("open f32").read_to_end(&mut bytes).expect("read f32");
    assert_eq!(bytes.len(), expected * 4);
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn load_u32_vec(path: &str, expected: usize) -> Vec<u32> {
    let mut bytes = Vec::new();
    File::open(path).expect("open u32").read_to_end(&mut bytes).expect("read u32");
    assert_eq!(bytes.len(), expected * 4);
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut lm_dir = String::new();
    let mut jobs_path = String::new();
    let mut steps: usize = 80_000; // per replica x 6 replicas = 480k steps per restart!
    let mut restarts: usize = 4;
    let mut threads: usize = 2;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--lm-dir" => { i += 1; lm_dir = args[i].clone(); }
            "--jobs" => { i += 1; jobs_path = args[i].clone(); }
            "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
            "--restarts" => { i += 1; restarts = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().min(2).max(1); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let lm = Arc::new(LangModel {
        quads: load_f32_vec(&format!("{}/quadgrams_train14.f32", lm_dir), 456976),
        p5_keys: load_u32_vec(&format!("{}/pentagrams_keys_train14.u32", lm_dir), HT_SIZE),
        p5_vals: load_f32_vec(&format!("{}/pentagrams_vals_train14.f32", lm_dir), HT_SIZE),
    });

    let mut jobs: Vec<(usize, String, u8, String, [u8; N])> = Vec::new();
    for (idx, line) in BufReader::new(File::open(&jobs_path).expect("open jobs")).lines().enumerate() {
        let line = line.unwrap();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') { continue; }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        let ct_vec = str_to_az(if parts.len() > 3 { parts[3] } else { K4_CT });
        let mut ct_arr = [0u8; N];
        ct_arr.copy_from_slice(&ct_vec);
        jobs.push((idx, parts[0].to_string(), parts[1].parse().unwrap(), parts[2].to_string(), ct_arr));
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
        let lm = Arc::clone(&lm);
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
                let prob = match build_problem(ct, &cribs, &k) {
                    Some(p) => p,
                    None => {
                        out_vec.lock().unwrap().push((orig_idx, format!("{{\"label\":\"{}\",\"feasible\":false}}", label)));
                        continue;
                    }
                };
                let mut rres = Vec::with_capacity(restarts);
                for rs in 0..restarts {
                    let sd = ((orig_idx as u64 + 1) * 1000003) ^ ((rs as u64 + 1) * 7654321) ^ 0xCAFEBABE;
                    rres.push(run_pt_restart(&prob, ct, &cribs, &k, &lm, steps, sd));
                }
                rres.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

                // Stability strictly beyond 24 cribs AND beyond logically forced non-crib positions!
                let free_hidden = 73 - prob.forced_noncrib_count;
                let mut free_agree_top2 = 0usize;
                if rres.len() >= 2 {
                    for pos in 0..N {
                        if !is_crib[pos] && !prob.is_forced_noncrib[pos] && rres[0].pt[pos] == rres[1].pt[pos] {
                            free_agree_top2 += 1;
                        }
                    }
                }
                let best = &rres[0];
                let pt_str: String = best.pt.iter().map(|&b| (b'A' + b) as char).collect();
                let sc_str: Vec<String> = rres.iter().map(|x| format!("{:.2}", x.score)).collect();
                let rec = format!(
                    "{{\"label\":\"{}\",\"base\":{},\"primer\":\"{}\",\"feasible\":true,\"num_packings\":{},\"forced_noncrib\":{},\"free_hidden\":{},\"best_score\":{:.3},\"free_top2_agree\":{},\"restart_scores\":[{}],\"best_pt\":\"{}\",\"alpha_p\":\"{}\",\"alpha_c\":\"{}\"}}",
                    label, base, primer, prob.packings.len(), prob.forced_noncrib_count, free_hidden,
                    best.score, free_agree_top2, sc_str.join(","), pt_str, best.alpha_p, best.alpha_c
                );
                out_vec.lock().unwrap().push((orig_idx, rec));
            }
        }));
    }
    for h in handles { h.join().unwrap(); }
    let mut ov = out_vec.lock().unwrap();
    ov.sort_by_key(|x| x.0);
    println!("{{\"elapsed_sec\":{:.3},\"steps_per_replica\":{},\"restarts\":{},\"threads\":{},\"results\":[", t0.elapsed().as_secs_f64(), steps, restarts, threads);
    for (idx, (_, s)) in ov.iter().enumerate() {
        if idx > 0 { println!(","); }
        print!("  {}", s);
    }
    println!("\n]}}");
}
