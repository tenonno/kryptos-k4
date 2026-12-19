use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";

// English monogram log-probabilities (ln(freq / 100.0)) for A..Z
const ENG_LOGP: [f64; 26] = [
    -2.50507, -4.20505, -3.58200, -3.15755, -2.06341, -3.80407, -3.90455, -2.79786,
    -2.66413, -6.48249, -4.86394, -3.21265, -3.72721, -2.69578, -2.58933, -3.94816,
    -6.95905, -2.81558, -2.76034, -2.40174, -3.59066, -4.62742, -3.74651, -6.50229,
    -3.92511, -7.20886,
];

const INV13: [u8; 13] = [0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12];

#[derive(Clone)]
struct Trans {
    name: String,
    perm: [u8; N],
    inv_perm: [u8; N],
}

#[derive(Clone)]
struct Candidate {
    score: f64,
    ioc: f64,
    unk_known: usize,
    trans_name: String,
    order: &'static str,
    dir: &'static str,
    lag: usize,
    mode: &'static str,
    num_eqs: usize,
    n_used: usize,
    pt_preview: String,
    alpha_partial: String,
}

#[derive(Default)]
struct Stats {
    total_settings: u64,
    gf2_unsat: u64,
    gf2_too_large: u64,
    gf13_unsat: u64,
    gf13_too_large: u64,
    crt_unsat: u64,
    sat_settings: u64,
    top: Vec<Candidate>,
}

impl Stats {
    fn merge(&mut self, other: Stats) {
        self.total_settings += other.total_settings;
        self.gf2_unsat += other.gf2_unsat;
        self.gf2_too_large += other.gf2_too_large;
        self.gf13_unsat += other.gf13_unsat;
        self.gf13_too_large += other.gf13_too_large;
        self.crt_unsat += other.crt_unsat;
        self.sat_settings += other.sat_settings;
        self.top.extend(other.top);
        self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        self.top.truncate(500);
    }

    fn push_cand(&mut self, c: Candidate) {
        if self.top.len() < 500 {
            self.top.push(c);
            self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        } else if c.score > self.top.last().unwrap().score {
            self.top.pop();
            self.top.push(c);
            self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        }
    }
}

/// Solve homogeneous GF(2) system over `k` used variables (bits 0..k-1).
/// Returns: 0 = UNSAT_BALANCE, 1 = SAT (fills `sols`), 2 = TOO_LARGE
fn solve_gf2_used(eq_rows: &[u32], k: usize, sols: &mut Vec<u32>) -> u8 {
    sols.clear();
    let mut rows = [0u32; 24];
    let m = eq_rows.len();
    for i in 0..m {
        rows[i] = eq_rows[i];
    }

    let mut piv_col = [255usize; 24];
    let mut is_piv = [false; 26];
    let mut r = 0usize;
    for c in 0..k {
        if r >= m {
            break;
        }
        let bit = 1u32 << c;
        let mut piv = m;
        for i in r..m {
            if (rows[i] & bit) != 0 {
                piv = i;
                break;
            }
        }
        if piv == m {
            continue;
        }
        rows.swap(r, piv);
        let prow = rows[r];
        for i in 0..m {
            if i != r && (rows[i] & bit) != 0 {
                rows[i] ^= prow;
            }
        }
        piv_col[r] = c;
        is_piv[c] = true;
        r += 1;
    }

    let mut basis = [0u32; 26];
    let mut d = 0usize;
    for fc in 0..k {
        if !is_piv[fc] {
            let mut v = 1u32 << fc;
            for row_i in 0..r {
                if ((rows[row_i] >> fc) & 1) != 0 {
                    v |= 1u32 << piv_col[row_i];
                }
            }
            basis[d] = v;
            d += 1;
        }
    }

    if d > 15 {
        return 2;
    }

    let lo_hw = k.saturating_sub(13) as u32;
    let hi_hw = k.min(13) as u32;
    let mut cur: u32 = 0;
    if lo_hw == 0 {
        sols.push(0);
    }
    let mut prev_g: usize = 0;
    let total = 1usize << d;
    for step in 1..total {
        let g = step ^ (step >> 1);
        let bit = (g ^ prev_g).trailing_zeros() as usize;
        cur ^= basis[bit];
        prev_g = g;
        let hw = cur.count_ones();
        if hw >= lo_hw && hw <= hi_hw {
            sols.push(cur);
        }
    }

    if sols.is_empty() {
        0
    } else {
        1
    }
}

/// Solve homogeneous GF(13) system on `k` used variables; find all projective vectors
/// where every residue 0..12 appears at most twice.
/// Returns: 0 = UNSAT_BALANCE, 1 = SAT (fills `sols`), 2 = TOO_LARGE
fn solve_gf13_used(
    eq_triples: &[(u8, u8, u8)], // compressed indices in 0..k: (y, x, kv)
    mode: u8,                    // 0=Vig (y-x-k), 1=Beau (y+x-k), 2=VarBeau (y-x+k)
    k: usize,
    sols: &mut Vec<[u8; 26]>,
) -> u8 {
    sols.clear();
    let m = eq_triples.len();
    let mut mat = [[0u8; 26]; 24];
    for (i, &(y, x, kv)) in eq_triples.iter().enumerate() {
        let row = &mut mat[i];
        row[y as usize] = (row[y as usize] + 1) % 13;
        match mode {
            0 => {
                // Vig: y - x - k = 0
                row[x as usize] = (row[x as usize] + 12) % 13;
                row[kv as usize] = (row[kv as usize] + 12) % 13;
            }
            1 => {
                // Beau: y + x - k = 0
                row[x as usize] = (row[x as usize] + 1) % 13;
                row[kv as usize] = (row[kv as usize] + 12) % 13;
            }
            _ => {
                // VarBeau: y - x + k = 0
                row[x as usize] = (row[x as usize] + 12) % 13;
                row[kv as usize] = (row[kv as usize] + 1) % 13;
            }
        }
    }

    let mut piv_col = [255usize; 24];
    let mut is_piv = [false; 26];
    let mut r = 0usize;
    for c in 0..k {
        if r >= m {
            break;
        }
        let mut piv = m;
        for i in r..m {
            if mat[i][c] != 0 {
                piv = i;
                break;
            }
        }
        if piv == m {
            continue;
        }
        mat.swap(r, piv);
        let inv = INV13[mat[r][c] as usize] as u16;
        for j in c..k {
            mat[r][j] = ((mat[r][j] as u16 * inv) % 13) as u8;
        }
        for i in 0..m {
            if i != r && mat[i][c] != 0 {
                let f = mat[i][c] as u16;
                for j in c..k {
                    let sub = (f * mat[r][j] as u16) % 13;
                    mat[i][j] = ((mat[i][j] as u16 + 13 - sub) % 13) as u8;
                }
            }
        }
        piv_col[r] = c;
        is_piv[c] = true;
        r += 1;
    }

    let mut basis = [[0u8; 26]; 26];
    let mut d = 0usize;
    for fc in 0..k {
        if !is_piv[fc] {
            basis[d][fc] = 1;
            for row_i in 0..r {
                let v = mat[row_i][fc];
                if v != 0 {
                    basis[d][piv_col[row_i]] = 13 - v;
                }
            }
            d += 1;
        }
    }

    if d == 0 {
        return 0;
    }
    if d > 5 {
        return 2; // d=5 has 30,941 projective points; d>=6 has >= 402,234
    }

    // Projective enumeration: first nonzero coeff = 1
    fn rec(
        idx: usize,
        d: usize,
        k: usize,
        has_lead: bool,
        cur: &[u8; 26],
        basis: &[[u8; 26]; 26],
        sols: &mut Vec<[u8; 26]>,
    ) {
        if idx == d {
            if !has_lead {
                return;
            }
            let mut cnt = [0u8; 13];
            for j in 0..k {
                let v = cur[j] as usize;
                cnt[v] += 1;
                if cnt[v] > 2 {
                    return;
                }
            }
            sols.push(*cur);
            return;
        }
        let bv = &basis[idx];
        if !has_lead {
            rec(idx + 1, d, k, false, cur, basis, sols);
            let mut nxt = *cur;
            for j in 0..k {
                let s = nxt[j] + bv[j];
                nxt[j] = if s >= 13 { s - 13 } else { s };
            }
            rec(idx + 1, d, k, true, &nxt, basis, sols);
        } else {
            let mut nxt = *cur;
            rec(idx + 1, d, k, true, &nxt, basis, sols);
            for _c in 1..13 {
                for j in 0..k {
                    let s = nxt[j] + bv[j];
                    nxt[j] = if s >= 13 { s - 13 } else { s };
                }
                rec(idx + 1, d, k, true, &nxt, basis, sols);
            }
        }
    }

    let zero = [0u8; 26];
    rec(0, d, k, false, &zero, &basis, sols);

    if sols.is_empty() {
        0
    } else {
        1
    }
}

fn score_decrypted_unknown(
    pt: &[u8; N], // 255 = unknown/?
    is_crib: &[bool; N],
) -> (f64, f64, usize) {
    let mut counts = [0u32; 26];
    let mut n_known = 0usize;
    let mut ll = 0.0f64;
    for i in 0..N {
        if is_crib[i] {
            continue;
        }
        let v = pt[i];
        if v < 26 {
            counts[v as usize] += 1;
            ll += ENG_LOGP[v as usize];
            n_known += 1;
        }
    }
    if n_known < 20 {
        return (-999.0, 0.0, n_known);
    }
    let avg_ll = ll / (n_known as f64);
    let mut num = 0u64;
    for &c in &counts {
        if c > 1 {
            num += (c as u64) * ((c - 1) as u64);
        }
    }
    let ioc = (num as f64) / ((n_known * (n_known - 1)) as f64);
    // Combined English score: avg monogram log-likelihood + capped IoC, penalizing sparse recovery
    let coverage_pen = if n_known < 35 { -5.0 } else { 0.0 };
    let score = avg_ll + 15.0 * ioc.min(0.085) + coverage_pen;
    (score, ioc, n_known)
}

fn evaluate_setting(
    ct: &[u8; N],
    crib_pos: &[usize],
    crib_val: &[u8],
    is_crib: &[bool; N],
    tr: &Trans,
    is_sub_trans: bool,
    is_rev: bool,
    lag: usize,
    stats: &mut Stats,
    gf2_sols: &mut Vec<u32>,
    gf13_sols: &mut Vec<[u8; 26]>,
) {
    // Build intermediate M if Sub->Trans: M[perm[j]] = ct[j] => M[i] = ct[inv_perm[i]]
    let mut m_arr = [0u8; N];
    if is_sub_trans {
        for i in 0..N {
            m_arr[i] = ct[tr.inv_perm[i] as usize];
        }
    }

    // Collect raw letter triples (y, x, k) in 0..26
    let mut raw_triples = [(0u8, 0u8, 0u8); 24];
    let mut num_eqs = 0usize;
    let mut used_mask: u32 = 0;

    for ci in 0..crib_pos.len() {
        let p_pos = crib_pos[ci];
        let p_val = crib_val[ci];
        let (y, kv) = if is_sub_trans {
            let k_pos = if is_rev {
                if p_pos + lag >= N { continue; }
                p_pos + lag
            } else {
                if p_pos < lag { continue; }
                p_pos - lag
            };
            (m_arr[p_pos], m_arr[k_pos])
        } else {
            let j = tr.inv_perm[p_pos] as usize;
            let k_j = if is_rev {
                if j + lag >= N { continue; }
                j + lag
            } else {
                if j < lag { continue; }
                j - lag
            };
            (ct[j], ct[k_j])
        };
        raw_triples[num_eqs] = (y, p_val, kv);
        used_mask |= (1u32 << y) | (1u32 << p_val) | (1u32 << kv);
        num_eqs += 1;
    }

    // Compress used letters 0..26 -> 0..k
    let mut used_letters = [0u8; 26];
    let mut letter_to_u = [255u8; 26];
    let mut k = 0usize;
    let mut um = used_mask;
    while um != 0 {
        let l = um.trailing_zeros() as usize;
        um &= um - 1;
        used_letters[k] = l as u8;
        letter_to_u[l] = k as u8;
        k += 1;
    }

    let mut eq_gf2 = [0u32; 24];
    let mut comp_triples = [(0u8, 0u8, 0u8); 24];
    for i in 0..num_eqs {
        let (y, x, kv) = raw_triples[i];
        let uy = letter_to_u[y as usize];
        let ux = letter_to_u[x as usize];
        let uk = letter_to_u[kv as usize];
        comp_triples[i] = (uy, ux, uk);
        eq_gf2[i] = (1u32 << uy) ^ (1u32 << ux) ^ (1u32 << uk);
    }

    // All 3 modes share the exact same GF(2) system!
    stats.total_settings += 3;
    let st2 = solve_gf2_used(&eq_gf2[..num_eqs], k, gf2_sols);
    if st2 == 0 {
        stats.gf2_unsat += 3;
        return;
    }
    if st2 == 2 {
        stats.gf2_too_large += 3;
        return;
    }

    let mode_names = ["Vig", "Beau", "VarBeau"];
    for mode in 0u8..3u8 {
        let st13 = solve_gf13_used(&comp_triples[..num_eqs], mode, k, gf13_sols);
        if st13 == 0 {
            stats.gf13_unsat += 1;
            continue;
        }
        if st13 == 2 {
            stats.gf13_too_large += 1;
            continue;
        }

        // Combine CRT
        let mut found_any_crt = false;
        let mut best_cand: Option<Candidate> = None;

        for v13 in gf13_sols.iter() {
            // Find pairs sharing the same r13
            let mut first_idx = [255u8; 13];
            let mut pairs = [(0u8, 0u8); 13];
            let mut npairs = 0usize;
            for i in 0..k {
                let r = v13[i] as usize;
                if first_idx[r] == 255 {
                    first_idx[r] = i as u8;
                } else {
                    pairs[npairs] = (first_idx[r], i as u8);
                    npairs += 1;
                }
            }

            for &m2 in gf2_sols.iter() {
                let mut ok = true;
                for pi in 0..npairs {
                    let (a, b) = pairs[pi];
                    if ((m2 >> a) & 1) == ((m2 >> b) & 1) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                found_any_crt = true;

                // Reconstruct partial x_map[0..26] and inv_x[0..26]
                let mut x_map = [255u8; 26];
                let mut inv_x = [255u8; 26];
                for i in 0..k {
                    let b2 = ((m2 >> i) & 1) as u8;
                    let r13 = v13[i];
                    let val = (13 * b2 + 14 * r13) % 26;
                    let letter = used_letters[i] as usize;
                    x_map[letter] = val;
                    inv_x[val as usize] = letter as u8;
                }

                // Decrypt 97 chars
                let mut pt = [255u8; N];
                if is_sub_trans {
                    for pos in 0..N {
                        let k_pos = if is_rev {
                            if pos + lag >= N { continue; }
                            pos + lag
                        } else {
                            if pos < lag { continue; }
                            pos - lag
                        };
                        let yv = x_map[m_arr[pos] as usize];
                        let kv = x_map[m_arr[k_pos] as usize];
                        if yv < 26 && kv < 26 {
                            let pv = match mode {
                                0 => (yv + 26 - kv) % 26,
                                1 => (kv + 26 - yv) % 26,
                                _ => (yv + kv) % 26,
                            };
                            pt[pos] = inv_x[pv as usize];
                        }
                    }
                } else {
                    // Trans -> Sub: U[j] = dec(ct[j], ct[k_j]), then P[perm[j]] = U[j]
                    for j in 0..N {
                        let k_j = if is_rev {
                            if j + lag >= N { continue; }
                            j + lag
                        } else {
                            if j < lag { continue; }
                            j - lag
                        };
                        let yv = x_map[ct[j] as usize];
                        let kv = x_map[ct[k_j] as usize];
                        if yv < 26 && kv < 26 {
                            let pv = match mode {
                                0 => (yv + 26 - kv) % 26,
                                1 => (kv + 26 - yv) % 26,
                                _ => (yv + kv) % 26,
                            };
                            pt[tr.perm[j] as usize] = inv_x[pv as usize];
                        }
                    }
                }

                let (score, ioc, unk_known) = score_decrypted_unknown(&pt, is_crib);
                let replace = match &best_cand {
                    None => true,
                    Some(prev) => score > prev.score,
                };
                if replace {
                    let pt_str: String = pt
                        .iter()
                        .map(|&v| if v < 26 { (b'A' + v) as char } else { '?' })
                        .collect();
                    let alpha_str: String = inv_x
                        .iter()
                        .map(|&v| if v < 26 { (b'A' + v) as char } else { '?' })
                        .collect();
                    best_cand = Some(Candidate {
                        score,
                        ioc,
                        unk_known,
                        trans_name: tr.name.clone(),
                        order: if is_sub_trans { "Sub->Trans" } else { "Trans->Sub" },
                        dir: if is_rev { "rev" } else { "fwd" },
                        lag,
                        mode: mode_names[mode as usize],
                        num_eqs,
                        n_used: k,
                        pt_preview: pt_str,
                        alpha_partial: alpha_str,
                    });
                }
            }
        }

        if found_any_crt {
            stats.sat_settings += 1;
            if let Some(c) = best_cand {
                stats.push_cand(c);
            }
        } else {
            stats.crt_unsat += 1;
        }
    }
}

fn load_transpositions(path: &str) -> Vec<Trans> {
    let f = File::open(path).expect("open transpositions TSV");
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines().map(|l| l.unwrap()) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let mut sp = t.split('\t');
        let name = sp.next().unwrap().to_string();
        let vals: Vec<u8> = sp
            .next()
            .unwrap()
            .split(',')
            .map(|x| x.parse::<u8>().unwrap())
            .collect();
        assert_eq!(vals.len(), N);
        let mut perm = [0u8; N];
        let mut inv_perm = [0u8; N];
        for j in 0..N {
            perm[j] = vals[j];
            inv_perm[vals[j] as usize] = j as u8;
        }
        out.push(Trans {
            name,
            perm,
            inv_perm,
        });
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut trans_file = String::new();
    let mut ct_str = K4_CT.to_string();
    let mut max_lag: usize = 12;
    let mut threads: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trans-file" => {
                i += 1;
                trans_file = args[i].clone();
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

    assert!(!trans_file.is_empty(), "--trans-file required");
    assert_eq!(ct_str.len(), N);
    let mut ct = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() {
        ct[idx] = b - b'A';
    }

    let mut crib_pos = Vec::new();
    let mut crib_val = Vec::new();
    let mut is_crib = [false; N];
    for (off, b) in CRIB1_STR.bytes().enumerate() {
        let p = CRIB1_START + off;
        crib_pos.push(p);
        crib_val.push(b - b'A');
        is_crib[p] = true;
    }
    for (off, b) in CRIB2_STR.bytes().enumerate() {
        let p = CRIB2_START + off;
        crib_pos.push(p);
        crib_val.push(b - b'A');
        is_crib[p] = true;
    }

    let t0 = Instant::now();
    let trans_list = Arc::new(load_transpositions(&trans_file));
    let n_trans = trans_list.len();
    let next_idx = Arc::new(Mutex::new(0usize));
    let global_stats = Arc::new(Mutex::new(Stats::default()));
    let crib_pos_arc = Arc::new(crib_pos);
    let crib_val_arc = Arc::new(crib_val);

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let tl = Arc::clone(&trans_list);
        let idx_c = Arc::clone(&next_idx);
        let gs = Arc::clone(&global_stats);
        let cp = Arc::clone(&crib_pos_arc);
        let cv = Arc::clone(&crib_val_arc);
        handles.push(thread::spawn(move || {
            let mut local = Stats::default();
            let mut gf2_sols = Vec::with_capacity(256);
            let mut gf13_sols = Vec::with_capacity(256);
            loop {
                let start = {
                    let mut g = idx_c.lock().unwrap();
                    if *g >= n_trans {
                        break;
                    }
                    let s = *g;
                    *g = (s + 64).min(n_trans);
                    s
                };
                let end = (start + 64).min(n_trans);
                for ti in start..end {
                    let tr = &tl[ti];
                    for &is_sub_trans in &[true, false] {
                        for &is_rev in &[false, true] {
                            for lag in 1..=max_lag {
                                evaluate_setting(
                                    &ct,
                                    &cp,
                                    &cv,
                                    &is_crib,
                                    tr,
                                    is_sub_trans,
                                    is_rev,
                                    lag,
                                    &mut local,
                                    &mut gf2_sols,
                                    &mut gf13_sols,
                                );
                            }
                        }
                    }
                }
            }
            gs.lock().unwrap().merge(local);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let st = global_stats.lock().unwrap();

    // Emit clean JSON
    println!("{{");
    println!("  \"n_transpositions\": {},", n_trans);
    println!("  \"max_lag\": {},", max_lag);
    println!("  \"total_settings\": {},", st.total_settings);
    println!("  \"gf2_unsat\": {},", st.gf2_unsat);
    println!("  \"gf2_too_large\": {},", st.gf2_too_large);
    println!("  \"gf13_unsat\": {},", st.gf13_unsat);
    println!("  \"gf13_too_large\": {},", st.gf13_too_large);
    println!("  \"crt_unsat\": {},", st.crt_unsat);
    println!("  \"sat_settings\": {},", st.sat_settings);
    println!("  \"elapsed_s\": {:.3},", elapsed_s);
    println!("  \"top_candidates\": [");
    for (ci, c) in st.top.iter().enumerate() {
        let comma = if ci + 1 < st.top.len() { "," } else { "" };
        println!(
            "    {{\"score\": {:.5}, \"ioc\": {:.5}, \"unk_known\": {}, \"trans\": \"{}\", \"order\": \"{}\", \"dir\": \"{}\", \"lag\": {}, \"mode\": \"{}\", \"num_eqs\": {}, \"n_used\": {}, \"pt\": \"{}\", \"alpha\": \"{}\"}}{}",
            c.score, c.ioc, c.unk_known, c.trans_name, c.order, c.dir, c.lag, c.mode, c.num_eqs, c.n_used, c.pt_preview, c.alpha_partial, comma
        );
    }
    println!("  ]");
    println!("}}");
}
