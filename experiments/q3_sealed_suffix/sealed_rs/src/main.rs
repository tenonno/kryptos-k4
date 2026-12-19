//! Unified Sealed-Suffix Exact Solver for Quagmire III CT-Autokey x 20,860 Transpositions.
//!
//! Strictly leak-free protocol:
//!   - Selects SAT settings using ONLY the 24 official cribs (22..34 EASTNORTHEAST, 64..74 BERLINCLOCK).
//!   - Scores candidate alphabets using ONLY internal bigrams in the 50-char training unknown
//!     segments: [0..21) (1-based 1..21) and [34..63) (1-based 35..63).
//!   - Positions [74..97) (1-based 75..97, the 23-char sealed suffix) are NEVER read during
//!     scoring, tie-breaking, or candidate selection.
//!   - Completes any unused alphabet letters deterministically in alphabetical order (A..Z -> ascending
//!     free ranks) and sets non-crib primer slots deterministically to rank 0 (indicator letter).
//!   - Outputs the frozen Top-1 complete key (setting, 26-char alphabet, L-char primer, 97-char pt)
//!     plus exact counts of SAT, UNSAT, and node-cap undetermined settings.

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";

const INV13: [u8; 13] = [0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12];

#[derive(Clone)]
struct Trans {
    name: String,
    perm: [u8; N],
    inv_perm: [u8; N],
}

fn load_transpositions(path: &str) -> Vec<Trans> {
    let f = File::open(path).expect("open transpositions TSV");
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

fn load_bigram_table(path: &str) -> [[f64; 26]; 26] {
    let f = File::open(path).expect("open bigram table");
    let reader = BufReader::new(f);
    let mut bg = [[0.0f64; 26]; 26];
    for (r, line) in reader.lines().map(|l| l.unwrap()).enumerate() {
        if r >= 26 { break; }
        for (c, v) in line.trim().split_whitespace().enumerate() {
            if c < 26 { bg[r][c] = v.parse::<f64>().unwrap(); }
        }
    }
    bg
}

fn solve_gf2_used(eq_rows: &[u32], k: usize, sols: &mut Vec<u32>) -> u8 {
    sols.clear();
    let mut rows = [0u32; 24];
    let m = eq_rows.len();
    for i in 0..m { rows[i] = eq_rows[i]; }
    let mut piv_col = [255usize; 24];
    let mut is_piv = [false; 26];
    let mut r = 0usize;
    for c in 0..k {
        if r >= m { break; }
        let bit = 1u32 << c;
        let mut piv = m;
        for i in r..m { if (rows[i] & bit) != 0 { piv = i; break; } }
        if piv == m { continue; }
        rows.swap(r, piv);
        let prow = rows[r];
        for i in 0..m { if i != r && (rows[i] & bit) != 0 { rows[i] ^= prow; } }
        piv_col[r] = c;
        is_piv[c] = true;
        r += 1;
    }
    let mut basis = [0u32; 26];
    let mut d = 0usize;
    for fc in 0..k {
        if !is_piv[fc] {
            let mut v = 1u32 << fc;
            for row_i in 0..r { if ((rows[row_i] >> fc) & 1) != 0 { v |= 1u32 << piv_col[row_i]; } }
            basis[d] = v;
            d += 1;
        }
    }
    if d > 15 { return 2; }
    let lo_hw = k.saturating_sub(13) as u32;
    let hi_hw = k.min(13) as u32;
    let mut cur: u32 = 0;
    if lo_hw == 0 { sols.push(0); }
    let mut prev_g: usize = 0;
    for step in 1..(1usize << d) {
        let g = step ^ (step >> 1);
        let bit = (g ^ prev_g).trailing_zeros() as usize;
        cur ^= basis[bit];
        prev_g = g;
        let hw = cur.count_ones();
        if hw >= lo_hw && hw <= hi_hw { sols.push(cur); }
    }
    if sols.is_empty() { 0 } else { 1 }
}

fn compute_all_same_mask(gf2_sols: &[u32], k: usize) -> [u32; 26] {
    let mut mask = [0u32; 26];
    if gf2_sols.is_empty() { return mask; }
    for a in 0..k {
        let mut m = 0u32;
        for b in 0..k {
            if a == b { continue; }
            let mut always_same = true;
            for &s in gf2_sols {
                if ((s >> a) & 1) != ((s >> b) & 1) { always_same = false; break; }
            }
            if always_same { m |= 1u32 << b; }
        }
        mask[a] = m;
    }
    mask
}

fn q3_f13_nullspace(eq_triples: &[(u8, u8, u8)], mode: u8, k: usize) -> Vec<[u8; 26]> {
    let m = eq_triples.len();
    let mut mat = [[0u8; 26]; 24];
    for (i, &(y, x, kv)) in eq_triples.iter().enumerate() {
        let row = &mut mat[i];
        row[y as usize] = (row[y as usize] + 1) % 13;
        match mode {
            0 => { row[x as usize] = (row[x as usize] + 12) % 13; row[kv as usize] = (row[kv as usize] + 12) % 13; }
            1 => { row[x as usize] = (row[x as usize] + 1) % 13; row[kv as usize] = (row[kv as usize] + 12) % 13; }
            _ => { row[x as usize] = (row[x as usize] + 12) % 13; row[kv as usize] = (row[kv as usize] + 1) % 13; }
        }
    }
    let mut piv_col = [255usize; 24];
    let mut is_piv = [false; 26];
    let mut r = 0usize;
    for c in 0..k {
        if r >= m { break; }
        let mut piv = m;
        for i in r..m { if mat[i][c] != 0 { piv = i; break; } }
        if piv == m { continue; }
        mat.swap(r, piv);
        let inv = INV13[mat[r][c] as usize] as u16;
        for j in c..k { mat[r][j] = ((mat[r][j] as u16 * inv) % 13) as u8; }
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
    let mut basis = Vec::new();
    for fc in 0..k {
        if !is_piv[fc] {
            let mut bv = [0u8; 26];
            bv[fc] = 1;
            for row_i in 0..r {
                let v = mat[row_i][fc];
                if v != 0 { bv[piv_col[row_i]] = 13 - v; }
            }
            basis.push(bv);
        }
    }
    basis
}

/// Exact projective GF(13) solver with early column-freeze + forced-same-parity pruning.
/// Returns: 0 = UNSAT, 1 = SAT (fills `out`), 2 = NODE_CAP_EXCEEDED
fn solve_f13_pruned(
    basis_in: &[[u8; 26]],
    d: usize,
    k: usize,
    all_same_mask: &[u32; 26],
    node_cap: u64,
    out: &mut Vec<[u8; 26]>,
) -> u8 {
    out.clear();
    if d == 0 { return 0; }

    let mut col_support = [0u32; 26];
    for j in 0..k {
        for bi in 0..d {
            if basis_in[bi][j] != 0 { col_support[j] |= 1u32 << bi; }
        }
    }
    let mut chosen_mask = 0u32;
    let mut order = Vec::with_capacity(d);
    for _ in 0..d {
        let mut best_bi = 0usize;
        let mut best_score = -100000i32;
        for bi in 0..d {
            if (chosen_mask >> bi) & 1 != 0 { continue; }
            let next_mask = chosen_mask | (1u32 << bi);
            let mut newly_frozen = 0i32;
            for j in 0..k {
                let s = col_support[j];
                if s != 0 && (s & !next_mask) == 0 && (s & !chosen_mask) != 0 { newly_frozen += 1; }
            }
            let score = newly_frozen * 100 - (basis_in[bi][..k].iter().filter(|&&v| v != 0).count() as i32);
            if score > best_score { best_score = score; best_bi = bi; }
        }
        order.push(best_bi);
        chosen_mask |= 1u32 << best_bi;
    }

    let mut basis = vec![[0u8; 26]; d];
    for (idx, &bi) in order.iter().enumerate() { basis[idx] = basis_in[bi]; }

    let mut freeze_at: Vec<Vec<usize>> = vec![Vec::new(); d + 1];
    for j in 0..k {
        let mut last = None;
        for idx in 0..d { if basis[idx][j] != 0 { last = Some(idx); } }
        match last {
            None => freeze_at[0].push(j),
            Some(l) => freeze_at[l + 1].push(j),
        }
    }

    let mut init_cnt = [0u8; 13];
    let mut init_first = [255u8; 13];
    for &j in &freeze_at[0] {
        if init_cnt[0] == 1 {
            let a = init_first[0] as usize;
            if (all_same_mask[a] >> j) & 1 != 0 { return 0; }
        } else if init_cnt[0] >= 2 { return 0; }
        else { init_first[0] = j as u8; }
        init_cnt[0] += 1;
    }

    struct Ctx<'a> {
        d: usize,
        k: usize,
        basis: &'a [[u8; 26]],
        freeze_at: &'a [Vec<usize>],
        all_same_mask: &'a [u32; 26],
        node_cap: u64,
        nodes: u64,
        aborted: bool,
        out: &'a mut Vec<[u8; 26]>,
    }

    fn apply_freeze(
        cols: &[usize], cur: &[u8; 26], cnt: &mut [u8; 13], first: &mut [u8; 13], all_same_mask: &[u32; 26],
    ) -> bool {
        for &j in cols {
            let v = cur[j] as usize;
            let c = cnt[v];
            if c >= 2 { return false; }
            if c == 1 {
                let a = first[v] as usize;
                if (all_same_mask[a] >> j) & 1 != 0 { return false; }
            } else { first[v] = j as u8; }
            cnt[v] = c + 1;
        }
        true
    }

    fn rec(idx: usize, has_lead: bool, cur: &[u8; 26], cnt: &[u8; 13], first: &[u8; 13], ctx: &mut Ctx) {
        if ctx.aborted { return; }
        ctx.nodes += 1;
        if ctx.nodes > ctx.node_cap { ctx.aborted = true; return; }
        if idx == ctx.d {
            if has_lead { ctx.out.push(*cur); }
            return;
        }
        let bv = &ctx.basis[idx];
        let cols = &ctx.freeze_at[idx + 1];
        if !has_lead {
            {
                let mut c2 = *cnt; let mut f2 = *first;
                if apply_freeze(cols, cur, &mut c2, &mut f2, ctx.all_same_mask) {
                    rec(idx + 1, false, cur, &c2, &f2, ctx);
                }
            }
            if ctx.aborted { return; }
            let mut nxt = *cur;
            for j in 0..ctx.k {
                let s = nxt[j] + bv[j];
                nxt[j] = if s >= 13 { s - 13 } else { s };
            }
            let mut c2 = *cnt; let mut f2 = *first;
            if apply_freeze(cols, &nxt, &mut c2, &mut f2, ctx.all_same_mask) {
                rec(idx + 1, true, &nxt, &c2, &f2, ctx);
            }
        } else {
            {
                let mut c2 = *cnt; let mut f2 = *first;
                if apply_freeze(cols, cur, &mut c2, &mut f2, ctx.all_same_mask) {
                    rec(idx + 1, true, cur, &c2, &f2, ctx);
                }
            }
            let mut nxt = *cur;
            for _ in 1..13 {
                if ctx.aborted { return; }
                for j in 0..ctx.k {
                    let s = nxt[j] + bv[j];
                    nxt[j] = if s >= 13 { s - 13 } else { s };
                }
                let mut c2 = *cnt; let mut f2 = *first;
                if apply_freeze(cols, &nxt, &mut c2, &mut f2, ctx.all_same_mask) {
                    rec(idx + 1, true, &nxt, &c2, &f2, ctx);
                }
            }
        }
    }

    let zero = [0u8; 26];
    let mut ctx = Ctx {
        d, k, basis: &basis, freeze_at: &freeze_at, all_same_mask,
        node_cap, nodes: 0, aborted: false, out,
    };
    rec(0, false, &zero, &init_cnt, &init_first, &mut ctx);
    if ctx.aborted { 2 } else if ctx.out.is_empty() { 0 } else { 1 }
}

/// STRICTLY SEALED training score: ONLY reads internal bigrams in [0..21) and [34..63).
/// Uses proper log-likelihood ratio (LLR) against uniform random bigrams (ln(1/676) = -6.51619308)
/// summed over all algebraically determined internal bigrams (undetermined bigrams contribute 0.0).
/// Positions [74..97) are NEVER passed or accessed!
fn score_train_only(pt_det: &[u8; 63], bg: &[[f64; 26]; 26]) -> (f64, usize, usize) {
    const LOG_UNIF_BG: f64 = -6.516193076042964; // ln(1/676)
    let mut llr = 0.0f64;
    let mut n_bg = 0usize;
    let mut n_det = 0usize;
    for i in 0..21 { if pt_det[i] < 26 { n_det += 1; } }
    for i in 34..63 { if pt_det[i] < 26 { n_det += 1; } }
    // Segment 1: 0..21 (internal bigrams (0,1)..(19,20))
    for i in 0..20 {
        let a = pt_det[i]; let b = pt_det[i + 1];
        if a < 26 && b < 26 { llr += bg[a as usize][b as usize] - LOG_UNIF_BG; n_bg += 1; }
    }
    // Segment 2: 34..63 (internal bigrams (34,35)..(61,62))
    for i in 34..62 {
        let a = pt_det[i]; let b = pt_det[i + 1];
        if a < 26 && b < 26 { llr += bg[a as usize][b as usize] - LOG_UNIF_BG; n_bg += 1; }
    }
    (llr, n_bg, n_det)
}

#[derive(Clone)]
struct BestCand {
    train_score: f64,
    train_bg: usize,
    train_det: usize,
    setting_id: String,
    trans: String,
    order: &'static str,
    dir: &'static str,
    lag: usize,
    mode: &'static str,
    num_eqs: usize,
    k: usize,
    d: usize,
    alphabet: String,
    primer: String,
    pt_full: String,
    suffix_free_mask: String, // 23 chars: 'D'=algebraically determined, 'P'=free primer, 'U'=unused alpha letter
}

impl BestCand {
    fn is_better_than(&self, other: &BestCand) -> bool {
        if (self.train_score - other.train_score).abs() > 1e-12 {
            return self.train_score > other.train_score;
        }
        // Deterministic tie-breaking strictly independent of suffix!
        if self.setting_id != other.setting_id {
            return self.setting_id < other.setting_id;
        }
        self.alphabet < other.alphabet
    }
}

#[derive(Default)]
struct GlobalStats {
    sat_settings: u64,
    undetermined_settings: u64,
    target_spec_sat: bool,
    target_spec_undetermined: bool,
    best: Option<BestCand>,
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
    let mut trans_file = String::from("experiments/quagmire_autokey_trans/transpositions_bank.tsv");
    let mut bg_file = String::from("experiments/q3_sealed_suffix/bigram_table.txt");
    let mut ct_str = String::new();
    let mut target_spec = String::new(); // optional: "trans|order|dir|L=lag|mode"
    let mut node_cap: u64 = 250_000;
    let mut threads: usize = 6;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trans-file" => { i += 1; trans_file = args[i].clone(); }
            "--bg-file" => { i += 1; bg_file = args[i].clone(); }
            "--ct" => { i += 1; ct_str = args[i].clone(); }
            "--target-spec" => { i += 1; target_spec = args[i].clone(); }
            "--node-cap" => { i += 1; node_cap = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    assert_eq!(ct_str.len(), N);
    let mut ct = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() { ct[idx] = b - b'A'; }
    let bg = Arc::new(load_bigram_table(&bg_file));
    let trans_list = Arc::new(load_transpositions(&trans_file));
    let n_trans = trans_list.len();

    let mut crib_pos = Vec::new();
    let mut crib_val = Vec::new();
    let mut crib_arr = [255u8; N];
    for (off, b) in CRIB1_STR.bytes().enumerate() {
        let p = CRIB1_START + off;
        crib_pos.push(p); crib_val.push(b - b'A'); crib_arr[p] = b - b'A';
    }
    for (off, b) in CRIB2_STR.bytes().enumerate() {
        let p = CRIB2_START + off;
        crib_pos.push(p); crib_val.push(b - b'A'); crib_arr[p] = b - b'A';
    }
    let cp_arc = Arc::new(crib_pos);
    let cv_arc = Arc::new(crib_val);
    let target_arc = Arc::new(target_spec);
    let next_idx = Arc::new(Mutex::new(0usize));
    let global = Arc::new(Mutex::new(GlobalStats::default()));
    let mode_names = ["Vig", "Beau", "VarBeau"];

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let tl = Arc::clone(&trans_list);
        let bg_c = Arc::clone(&bg);
        let cp = Arc::clone(&cp_arc);
        let cv = Arc::clone(&cv_arc);
        let tgt = Arc::clone(&target_arc);
        let ni = Arc::clone(&next_idx);
        let gs = Arc::clone(&global);
        handles.push(thread::spawn(move || {
            let mut local = GlobalStats::default();
            let mut gf2_sols = Vec::with_capacity(256);
            let mut gf13_sols = Vec::with_capacity(256);
            loop {
                let start = {
                    let mut g = ni.lock().unwrap();
                    if *g >= n_trans { break; }
                    let s = *g; *g = (s + 64).min(n_trans); s
                };
                let end = (start + 64).min(n_trans);
                for ti in start..end {
                    let tr = &tl[ti];
                    for &is_sub_trans in &[true, false] {
                        let mut m_arr = [0u8; N];
                        if is_sub_trans {
                            for p in 0..N { m_arr[p] = ct[tr.inv_perm[p] as usize]; }
                        }
                        for &is_rev in &[false, true] {
                            for lag in 1..=12usize {
                                let mut raw_triples = [(0u8, 0u8, 0u8); 24];
                                let mut num_eqs = 0usize;
                                let mut used_mask: u32 = 0;
                                for ci in 0..cp.len() {
                                    let p_pos = cp[ci];
                                    let p_val = cv[ci];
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
                                if solve_gf2_used(&eq_gf2[..num_eqs], k, &mut gf2_sols) != 1 { continue; }
                                let all_same = compute_all_same_mask(&gf2_sols, k);
                                let order_s = if is_sub_trans { "Sub->Trans" } else { "Trans->Sub" };
                                let dir_s = if is_rev { "rev" } else { "fwd" };

                                for mode in 0u8..3u8 {
                                    let basis = q3_f13_nullspace(&comp_triples[..num_eqs], mode, k);
                                    let d = basis.len();
                                    let st13 = solve_f13_pruned(&basis, d, k, &all_same, node_cap, &mut gf13_sols);
                                    let is_tgt = !tgt.is_empty() && format!("{}|{}|{}|L={}|{}", tr.name, order_s, dir_s, lag, mode_names[mode as usize]) == *tgt;
                                    if st13 == 0 { continue; }
                                    if st13 == 2 {
                                        local.undetermined_settings += 1;
                                        if is_tgt { local.target_spec_undetermined = true; }
                                        continue;
                                    }

                                    let mut any_crt = false;
                                    for v13 in &gf13_sols {
                                        let mut first_idx = [255u8; 13];
                                        let mut pairs = [(0u8, 0u8); 13];
                                        let mut npairs = 0usize;
                                        for i in 0..k {
                                            let r = v13[i] as usize;
                                            if first_idx[r] == 255 { first_idx[r] = i as u8; }
                                            else { pairs[npairs] = (first_idx[r], i as u8); npairs += 1; }
                                        }
                                        for &m2 in &gf2_sols {
                                            let mut ok = true;
                                            for pi in 0..npairs {
                                                let (a, b) = pairs[pi];
                                                if ((m2 >> a) & 1) == ((m2 >> b) & 1) { ok = false; break; }
                                            }
                                            if !ok { continue; }
                                            any_crt = true;

                                            // Partial x_map (only k used letters)
                                            let mut x_map = [255u8; 26];
                                            let mut inv_x = [255u8; 26];
                                            for i in 0..k {
                                                let b2 = ((m2 >> i) & 1) as u8;
                                                let val = (13 * b2 + 14 * v13[i]) % 26;
                                                let l = used_letters[i] as usize;
                                                x_map[l] = val;
                                                inv_x[val as usize] = l as u8;
                                            }

                                            // Decode ONLY training positions [0..63) (algebraically determined only!)
                                            let mut pt_train = [255u8; 63];
                                            if is_sub_trans {
                                                for pos in 0..63 {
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
                                                        pt_train[pos] = inv_x[pv as usize];
                                                    }
                                                }
                                            } else {
                                                for j in 0..N {
                                                    let p = tr.perm[j] as usize;
                                                    if p >= 63 { continue; }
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
                                                        pt_train[p] = inv_x[pv as usize];
                                                    }
                                                }
                                            }

                                            let (sc, n_bg, n_det) = score_train_only(&pt_train, &bg_c);
                                            let dominated = match &local.best {
                                                Some(b) => sc < b.train_score - 1e-12,
                                                None => false,
                                            };
                                            if dominated { continue; }

                                            // Deterministically complete unused alphabet letters (A..Z -> ascending free ranks)
                                            let mut full_x = x_map;
                                            let mut full_inv = inv_x;
                                            let mut next_rank = 0usize;
                                            for ch in 0..26 {
                                                if full_x[ch] == 255 {
                                                    while full_inv[next_rank] < 26 { next_rank += 1; }
                                                    full_x[ch] = next_rank as u8;
                                                    full_inv[next_rank] = ch as u8;
                                                    next_rank += 1;
                                                }
                                            }
                                            let alpha_str: String = full_inv.iter().map(|&c| (b'A' + c) as char).collect();

                                            // Deterministically complete primer (crib-forced slots exact, free slots = rank 0)
                                            let mut pr_ranks = vec![0u8; lag];
                                            for t_pr in 0..lag {
                                                let j_pr = if is_rev { N - lag + t_pr } else { t_pr };
                                                let p_pr = if is_sub_trans { j_pr } else { tr.perm[j_pr] as usize };
                                                if crib_arr[p_pr] < 26 {
                                                    let y_ch = if is_sub_trans { m_arr[j_pr] } else { ct[j_pr] };
                                                    let yv = full_x[y_ch as usize];
                                                    let pv = full_x[crib_arr[p_pr] as usize];
                                                    pr_ranks[t_pr] = match mode {
                                                        0 => (yv + 26 - pv) % 26,
                                                        1 => (yv + pv) % 26,
                                                        _ => (pv + 26 - yv) % 26,
                                                    };
                                                } else {
                                                    pr_ranks[t_pr] = 0; // deterministic tie-break: rank 0 (indicator)
                                                }
                                            }
                                            let primer_str: String = pr_ranks.iter().map(|&r| (b'A' + full_inv[r as usize]) as char).collect();

                                            // Decode full 97 chars using the completed key + track suffix dependency mask
                                            let mut pt_full = [0u8; N];
                                            let mut suf_mask = ['D'; 23];
                                            for j in 0..N {
                                                let p = if is_sub_trans { j } else { tr.perm[j] as usize };
                                                let y_ch = if is_sub_trans { m_arr[j] } else { ct[j] };
                                                let is_pr = if is_rev { j >= N - lag } else { j < lag };
                                                let (kv, det_ok) = if is_pr {
                                                    let t_pr = if is_rev { j - (N - lag) } else { j };
                                                    (pr_ranks[t_pr], false)
                                                } else {
                                                    let kj = if is_rev { j + lag } else { j - lag };
                                                    let k_ch = if is_sub_trans { m_arr[kj] } else { ct[kj] };
                                                    (full_x[k_ch as usize], x_map[y_ch as usize] < 26 && x_map[k_ch as usize] < 26)
                                                };
                                                let yv = full_x[y_ch as usize];
                                                let pv = match mode {
                                                    0 => (yv + 26 - kv) % 26,
                                                    1 => (kv + 26 - yv) % 26,
                                                    _ => (yv + kv) % 26,
                                                };
                                                pt_full[p] = full_inv[pv as usize];
                                                if p >= 74 {
                                                    suf_mask[p - 74] = if is_pr { 'P' } else if !det_ok || inv_x[pv as usize] == 255 { 'U' } else { 'D' };
                                                }
                                            }
                                            let sid = format!("{}|{}|{}|L={}|{}", tr.name, order_s, dir_s, lag, mode_names[mode as usize]);
                                            let cand = BestCand {
                                                train_score: sc,
                                                train_bg: n_bg,
                                                train_det: n_det,
                                                setting_id: sid,
                                                trans: tr.name.clone(),
                                                order: order_s,
                                                dir: dir_s,
                                                lag,
                                                mode: mode_names[mode as usize],
                                                num_eqs,
                                                k,
                                                d,
                                                alphabet: alpha_str,
                                                primer: primer_str,
                                                pt_full: pt_full.iter().map(|&c| (b'A' + c) as char).collect(),
                                                suffix_free_mask: suf_mask.iter().collect(),
                                            };
                                            let take = match &local.best {
                                                None => true,
                                                Some(b) => cand.is_better_than(b),
                                            };
                                            if take { local.best = Some(cand); }
                                        }
                                    }
                                    if any_crt {
                                        local.sat_settings += 1;
                                        if is_tgt { local.target_spec_sat = true; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut g = gs.lock().unwrap();
            g.sat_settings += local.sat_settings;
            g.undetermined_settings += local.undetermined_settings;
            g.target_spec_sat |= local.target_spec_sat;
            g.target_spec_undetermined |= local.target_spec_undetermined;
            if let Some(lb) = local.best {
                let take = match &g.best {
                    None => true,
                    Some(gb) => lb.is_better_than(gb),
                };
                if take { g.best = Some(lb); }
            }
        }));
    }
    for h in handles { h.join().unwrap(); }

    let g = Arc::try_unwrap(global).ok().unwrap().into_inner().unwrap();
    let elapsed = t0.elapsed().as_secs_f64();
    if let Some(b) = g.best {
        println!(
            "{{\"elapsed_s\":{:.3},\"sat_settings\":{},\"undetermined_settings\":{},\"target_spec_sat\":{},\"target_spec_undetermined\":{},\"top1\":{{\"setting_id\":\"{}\",\"trans\":\"{}\",\"order\":\"{}\",\"dir\":\"{}\",\"lag\":{},\"mode\":\"{}\",\"num_eqs\":{},\"k\":{},\"d\":{},\"train_score\":{:.6},\"train_bg\":{},\"train_det\":{},\"alphabet\":\"{}\",\"primer\":\"{}\",\"pt_full\":\"{}\",\"suffix_free_mask\":\"{}\"}}}}",
            elapsed, g.sat_settings, g.undetermined_settings, g.target_spec_sat, g.target_spec_undetermined,
            b.setting_id, b.trans, b.order, b.dir, b.lag, b.mode, b.num_eqs, b.k, b.d,
            b.train_score, b.train_bg, b.train_det, b.alphabet, b.primer, b.pt_full, b.suffix_free_mask
        );
    } else {
        println!(
            "{{\"elapsed_s\":{:.3},\"sat_settings\":{},\"undetermined_settings\":{},\"target_spec_sat\":{},\"target_spec_undetermined\":{},\"top1\":null}}",
            elapsed, g.sat_settings, g.undetermined_settings, g.target_spec_sat, g.target_spec_undetermined
        );
    }
}
