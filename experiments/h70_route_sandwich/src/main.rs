//! 2-thread Rust exact calibration for PolySub1(p1) -> Route(24) -> PolySub2(p2)
//! on primary grid p1, p2 in 2..12 (23,232 canonical = 52,272 H70-mode settings).
//!
//! Computes:
//!   1. Exact K4 cross-check against Python (must match 16/23,232 joint, 13,592/23,232 BC-only).
//!   2. Fixed BC-only deterministic ranking -> subsequent ENE-only evaluation (singleton + root domain).
//!   3. Explicitly labeled JOINT diagnostics (n_joint_can, n_joint_18, min_p_sum_joint).
//!   4. 499 matched fixed-composition shuffled controls (seed 20261207, <= 2 threads).

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_THREADS: usize = 2;
const N_SHUFFLES: usize = 499;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_CRIBS: [(usize, u8); 13] = [
    (21, b'E' - b'A'), (22, b'A' - b'A'), (23, b'S' - b'A'), (24, b'T' - b'A'),
    (25, b'N' - b'A'), (26, b'O' - b'A'), (27, b'R' - b'A'), (28, b'T' - b'A'),
    (29, b'H' - b'A'), (30, b'E' - b'A'), (31, b'A' - b'A'), (32, b'S' - b'A'),
    (33, b'T' - b'A'),
];
const BC_CRIBS: [(usize, u8); 11] = [
    (63, b'B' - b'A'), (64, b'E' - b'A'), (65, b'R' - b'A'), (66, b'L' - b'A'),
    (67, b'I' - b'A'), (68, b'N' - b'A'), (69, b'C' - b'A'), (70, b'L' - b'A'),
    (71, b'O' - b'A'), (72, b'C' - b'A'), (73, b'K' - b'A'),
];

struct Layer {
    enc: [[u8; 26]; 26],
    dec: [[u8; 26]; 26],
    kfp: [[u8; 26]; 26],
}

impl Layer {
    fn new(alpha: &str, mode: u8) -> Self {
        let b = alpha.as_bytes();
        let mut to_char = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for i in 0..26 {
            let v = b[i] - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        let mut enc = [[0u8; 26]; 26];
        let mut dec = [[0u8; 26]; 26];
        let mut kfp = [[0u8; 26]; 26];
        for p in 0..26 {
            let pi = to_idx[p] as usize;
            for k in 0..26 {
                let ci = if mode == 0 { (pi + k) % 26 } else { (k + 26 - pi) % 26 };
                enc[p][k] = to_char[ci];
            }
        }
        for c in 0..26 {
            let ci = to_idx[c] as usize;
            for k in 0..26 {
                let pi = if mode == 0 { (ci + 26 - k) % 26 } else { (k + 26 - ci) % 26 };
                dec[c][k] = to_char[pi];
            }
        }
        for p in 0..26 {
            let pi = to_idx[p] as usize;
            for c in 0..26 {
                let ci = to_idx[c] as usize;
                let k = if mode == 0 { (ci + 26 - pi) % 26 } else { (ci + pi) % 26 };
                kfp[p][c] = k as u8;
            }
        }
        Self { enc, dec, kfp }
    }
}

struct DoubleCfg {
    mult: u32,
    d1: [[u8; 26]; 26],
    d2: [[u8; 26]; 26],
    ef: [[[u8; 26]; 26]; 26], // ef[pt][ct][x] -> y
    ei: [[[u8; 26]; 26]; 26], // ei[pt][ct][y] -> x
}

impl DoubleCfg {
    fn new(a1: &str, m1: u8, a2: &str, m2: u8, mult: u32) -> Self {
        let l1 = Layer::new(a1, m1);
        let l2 = Layer::new(a2, m2);
        let mut ef = [[[0u8; 26]; 26]; 26];
        let mut ei = [[[0u8; 26]; 26]; 26];
        for pt in 0..26 {
            for ct in 0..26 {
                for x in 0..26 {
                    ef[pt][ct][x] = l2.kfp[l1.enc[pt][x] as usize][ct];
                }
                for y in 0..26 {
                    ei[pt][ct][y] = l1.kfp[pt][l2.dec[ct][y] as usize];
                }
            }
        }
        Self { mult, d1: l1.dec, d2: l2.dec, ef, ei }
    }
}

fn build_cfgs() -> Vec<DoubleCfg> {
    vec![
        DoubleCfg::new(STD_ALPHA, 0, KRY_ALPHA, 0, 4),
        DoubleCfg::new(STD_ALPHA, 0, KRY_ALPHA, 1, 2),
        DoubleCfg::new(STD_ALPHA, 1, KRY_ALPHA, 0, 2),
        DoubleCfg::new(STD_ALPHA, 1, KRY_ALPHA, 1, 1),
        DoubleCfg::new(KRY_ALPHA, 0, STD_ALPHA, 0, 4),
        DoubleCfg::new(KRY_ALPHA, 0, STD_ALPHA, 1, 2),
        DoubleCfg::new(KRY_ALPHA, 1, STD_ALPHA, 0, 2),
        DoubleCfg::new(KRY_ALPHA, 1, STD_ALPHA, 1, 1),
    ]
}

fn load_routes_24(path: &Path) -> Vec<[usize; N]> {
    let text = fs::read_to_string(path).expect("Missing routes_24.json");
    let mut routes = Vec::new();
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while let Some(pos) = text[i..].find("\"perm\":") {
        let start = i + pos + 7;
        let lb = text[start..].find('[').unwrap() + start + 1;
        let rb = text[lb..].find(']').unwrap() + lb;
        let nums: Vec<usize> = text[lb..rb]
            .split(',')
            .map(|s| s.trim().parse::<usize>().unwrap())
            .collect();
        assert_eq!(nums.len(), N);
        let mut arr = [0usize; N];
        arr.copy_from_slice(&nums);
        routes.push(arr);
        i = rb + 1;
        if i >= bytes.len() { break; }
    }
    assert_eq!(routes.len(), 24);
    routes
}

/// Fast exact feasibility check for full 24 cribs (returns true iff >= 1 exact key pair exists).
fn is_joint_feasible(cfg: &DoubleCfg, route: &[usize; N], p1: usize, p2: usize, ct: &[u8; N]) -> bool {
    let n_nodes = p1 + p2;
    let mut deg = [0usize; 24];
    let mut adj_to = [[0usize; 24]; 24];
    let mut adj_pt = [[0u8; 24]; 24];
    let mut adj_ct = [[0u8; 24]; 24];
    let mut adj_dir = [[0u8; 24]; 24]; // 0 = fwd (L->R), 1 = inv (R->L)

    let mut add_edge = |u_pos: usize, pt: u8| {
        let z_pos = route[u_pos];
        let c = ct[z_pos];
        let u = u_pos % p1;
        let v = p1 + (z_pos % p2);
        let du = deg[u];
        adj_to[u][du] = v;
        adj_pt[u][du] = pt;
        adj_ct[u][du] = c;
        adj_dir[u][du] = 0;
        deg[u] = du + 1;
        let dv = deg[v];
        adj_to[v][dv] = u;
        adj_pt[v][dv] = pt;
        adj_ct[v][dv] = c;
        adj_dir[v][dv] = 1;
        deg[v] = dv + 1;
    };
    for &(u_pos, pt) in &ENE_CRIBS { add_edge(u_pos, pt); }
    for &(u_pos, pt) in &BC_CRIBS { add_edge(u_pos, pt); }

    let mut visited = [false; 24];
    let mut q = [0usize; 24];
    let mut stack = [0usize; 24];

    for start in 0..n_nodes {
        if visited[start] || deg[start] == 0 {
            visited[start] = true;
            continue;
        }
        // Mark component visited
        let mut qh = 0usize;
        let mut qt = 0usize;
        visited[start] = true;
        q[qt] = start;
        qt += 1;
        while qh < qt {
            let cur = q[qh];
            qh += 1;
            for ei in 0..deg[cur] {
                let nxt = adj_to[cur][ei];
                if !visited[nxt] {
                    visited[nxt] = true;
                    q[qt] = nxt;
                    qt += 1;
                }
            }
        }
        // Test root values 0..25
        let mut any_ok = false;
        for r_val in 0..26u8 {
            let mut assign = [255u8; 24];
            assign[start] = r_val;
            let mut sp = 0usize;
            stack[sp] = start;
            sp += 1;
            let mut ok = true;
            while sp > 0 && ok {
                sp -= 1;
                let cur = stack[sp];
                let cv = assign[cur] as usize;
                for ei in 0..deg[cur] {
                    let nxt = adj_to[cur][ei];
                    let pt = adj_pt[cur][ei] as usize;
                    let ct_v = adj_ct[cur][ei] as usize;
                    let exp = if adj_dir[cur][ei] == 0 { cfg.ef[pt][ct_v][cv] } else { cfg.ei[pt][ct_v][cv] };
                    if assign[nxt] == 255 {
                        assign[nxt] = exp;
                        stack[sp] = nxt;
                        sp += 1;
                    } else if assign[nxt] != exp {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                any_ok = true;
                break;
            }
        }
        if !any_ok {
            return false;
        }
    }
    true
}

/// BC-only exact solver + subsequent ENE-only root-domain evaluation.
/// Returns Some((bc_log26_sols, sing_hits, sing_denom, dom_hits, dom_denom, info_gain)) if BC-feasible.
fn eval_bc_then_ene(
    cfg: &DoubleCfg,
    route: &[usize; N],
    p1: usize,
    p2: usize,
    ct: &[u8; N],
) -> Option<(f64, u32, u32, u32, u32, f64)> {
    let n_nodes = p1 + p2;
    let mut deg = [0usize; 24];
    let mut adj_to = [[0usize; 12]; 24];
    let mut adj_pt = [[0u8; 12]; 24];
    let mut adj_ct = [[0u8; 12]; 24];
    let mut adj_dir = [[0u8; 12]; 24];

    for &(u_pos, pt) in &BC_CRIBS {
        let z_pos = route[u_pos];
        let c = ct[z_pos];
        let u = u_pos % p1;
        let v = p1 + (z_pos % p2);
        let du = deg[u];
        adj_to[u][du] = v; adj_pt[u][du] = pt; adj_ct[u][du] = c; adj_dir[u][du] = 0;
        deg[u] = du + 1;
        let dv = deg[v];
        adj_to[v][dv] = u; adj_pt[v][dv] = pt; adj_ct[v][dv] = c; adj_dir[v][dv] = 1;
        deg[v] = dv + 1;
    }

    let mut comp_id = [255u8; 24];
    let mut comp_n_roots = [0usize; 24];
    // node_vals[node][root_idx] = assigned value in 0..25 for that component's permitted root_idx
    let mut node_vals = [[0u8; 26]; 24];
    let mut n_comps = 0usize;
    let mut free_vars = 0usize;
    let mut log26_sols = 0.0f64;
    let mut q = [0usize; 24];
    let mut stack = [0usize; 24];

    for start in 0..n_nodes {
        if comp_id[start] != 255 {
            continue;
        }
        if deg[start] == 0 {
            comp_id[start] = 254; // free
            free_vars += 1;
            continue;
        }
        let cid = n_comps as u8;
        n_comps += 1;
        let mut qh = 0usize;
        let mut qt = 0usize;
        comp_id[start] = cid;
        q[qt] = start;
        qt += 1;
        while qh < qt {
            let cur = q[qh];
            qh += 1;
            for ei in 0..deg[cur] {
                let nxt = adj_to[cur][ei];
                if comp_id[nxt] == 255 {
                    comp_id[nxt] = cid;
                    q[qt] = nxt;
                    qt += 1;
                }
            }
        }
        let mut n_perm = 0usize;
        for r_val in 0..26u8 {
            let mut assign = [255u8; 24];
            assign[start] = r_val;
            let mut sp = 0usize;
            stack[sp] = start;
            sp += 1;
            let mut ok = true;
            while sp > 0 && ok {
                sp -= 1;
                let cur = stack[sp];
                let cv = assign[cur] as usize;
                for ei in 0..deg[cur] {
                    let nxt = adj_to[cur][ei];
                    let pt = adj_pt[cur][ei] as usize;
                    let ct_v = adj_ct[cur][ei] as usize;
                    let exp = if adj_dir[cur][ei] == 0 { cfg.ef[pt][ct_v][cv] } else { cfg.ei[pt][ct_v][cv] };
                    if assign[nxt] == 255 {
                        assign[nxt] = exp;
                        stack[sp] = nxt;
                        sp += 1;
                    } else if assign[nxt] != exp {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                for idx_c in 0..qt {
                    let nd = q[idx_c];
                    node_vals[nd][n_perm] = assign[nd];
                }
                n_perm += 1;
            }
        }
        if n_perm == 0 {
            return None;
        }
        comp_n_roots[cid as usize] = n_perm;
        log26_sols += (n_perm as f64).log(26.0);
    }
    log26_sols += free_vars as f64;

    // Evaluate held-out ENE over full BC root domains
    let mut s_hits = 0u32;
    let mut s_denom = 0u32;
    let mut d_hits = 0u32;
    let mut d_denom = 0u32;
    let mut info_gain = 0.0f64;

    for &(u_pos, pt_true) in &ENE_CRIBS {
        let z_pos = route[u_pos];
        let u = u_pos % p1;
        let v = p1 + (z_pos % p2);
        let cu = comp_id[u];
        let cv = comp_id[v];
        if cu == 254 || cv == 254 {
            continue;
        }
        let c_val = ct[z_pos] as usize;
        let mut mask = 0u32;
        if cu == cv {
            let nr = comp_n_roots[cu as usize];
            for r in 0..nr {
                let x = node_vals[u][r] as usize;
                let y = node_vals[v][r] as usize;
                let mid = cfg.d2[c_val][y] as usize;
                let pv = cfg.d1[mid][x];
                mask |= 1u32 << pv;
            }
        } else {
            let nu = comp_n_roots[cu as usize];
            let nv = comp_n_roots[cv as usize];
            let mut x_mask = 0u32;
            let mut y_mask = 0u32;
            for r in 0..nu { x_mask |= 1u32 << node_vals[u][r]; }
            for r in 0..nv { y_mask |= 1u32 << node_vals[v][r]; }
            let mut ym = y_mask;
            while ym != 0 {
                let y = ym.trailing_zeros() as usize;
                ym &= ym - 1;
                let mid = cfg.d2[c_val][y] as usize;
                let mut xm = x_mask;
                while xm != 0 {
                    let x = xm.trailing_zeros() as usize;
                    xm &= xm - 1;
                    mask |= 1u32 << cfg.d1[mid][x];
                }
            }
        }
        let sz = mask.count_ones();
        if sz < 26 {
            d_denom += 1;
            let hit = ((mask >> pt_true) & 1) != 0;
            if hit {
                d_hits += 1;
                info_gain += (26.0 / (sz as f64)).ln();
            }
            if sz == 1 {
                s_denom += 1;
                if hit { s_hits += 1; }
            }
        }
    }

    Some((log26_sols, s_hits, s_denom, d_hits, d_denom, info_gain))
}

#[derive(Clone, Copy)]
struct PipelineMetrics {
    n_joint_can: u32,
    n_joint_18: u32,
    min_p_sum_joint: u32,
    n_bc_can: u32,
    bc_all_s_hits: u32,
    bc_all_s_denom: u32,
    bc_all_d_hits: u32,
    bc_all_d_denom: u32,
    bc_all_info_gain: f64,
    bc_top10_s_hits: u32,
    bc_top10_s_denom: u32,
    bc_top10_d_hits: u32,
    bc_top10_d_denom: u32,
    bc_top10_info_gain: f64,
}

fn eval_full_pipeline(ct: &[u8; N], routes: &[[usize; N]], cfgs: &[DoubleCfg]) -> PipelineMetrics {
    let mut n_joint_can = 0u32;
    let mut n_joint_18 = 0u32;
    let mut min_p_sum_joint = 999u32;
    let mut n_bc_can = 0u32;
    let mut bc_all_s_hits = 0u32;
    let mut bc_all_s_denom = 0u32;
    let mut bc_all_d_hits = 0u32;
    let mut bc_all_d_denom = 0u32;
    let mut bc_all_info_gain = 0.0f64;

    // Maintain deterministic top-10 BC-only ranked settings:
    // key = (bc_log26_sols_scaled_u64, p1+p2, r_idx, c_idx, p1, p2)
    let mut top10: Vec<((u64, usize, usize, usize, usize, usize), (u32, u32, u32, u32, f64))> = Vec::with_capacity(11);

    for (r_idx, route) in routes.iter().enumerate() {
        for (c_idx, cfg) in cfgs.iter().enumerate() {
            for p1 in 2..=12usize {
                for p2 in 2..=12usize {
                    if is_joint_feasible(cfg, route, p1, p2, ct) {
                        n_joint_can += 1;
                        n_joint_18 += cfg.mult;
                        let sm = (p1 + p2) as u32;
                        if sm < min_p_sum_joint {
                            min_p_sum_joint = sm;
                        }
                    }
                    if let Some((lg, sh, sd, dh, dd, ig)) = eval_bc_then_ene(cfg, route, p1, p2, ct) {
                        n_bc_can += 1;
                        bc_all_s_hits += sh;
                        bc_all_s_denom += sd;
                        bc_all_d_hits += dh;
                        bc_all_d_denom += dd;
                        bc_all_info_gain += ig;

                        let rank_key = ((lg * 1_000_000.0).round() as u64, p1 + p2, r_idx, c_idx, p1, p2);
                        if top10.len() < 10 || rank_key < top10.last().unwrap().0 {
                            top10.push((rank_key, (sh, sd, dh, dd, ig)));
                            top10.sort_by_key(|x| x.0);
                            if top10.len() > 10 {
                                top10.pop();
                            }
                        }
                    }
                }
            }
        }
    }

    let mut bc_top10_s_hits = 0u32;
    let mut bc_top10_s_denom = 0u32;
    let mut bc_top10_d_hits = 0u32;
    let mut bc_top10_d_denom = 0u32;
    let mut bc_top10_info_gain = 0.0f64;
    for &(_, (sh, sd, dh, dd, ig)) in &top10 {
        bc_top10_s_hits += sh;
        bc_top10_s_denom += sd;
        bc_top10_d_hits += dh;
        bc_top10_d_denom += dd;
        bc_top10_info_gain += ig;
    }

    PipelineMetrics {
        n_joint_can, n_joint_18, min_p_sum_joint, n_bc_can,
        bc_all_s_hits, bc_all_s_denom, bc_all_d_hits, bc_all_d_denom, bc_all_info_gain,
        bc_top10_s_hits, bc_top10_s_denom, bc_top10_d_hits, bc_top10_d_denom, bc_top10_info_gain,
    }
}

struct Rng64(u64);
impl Rng64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn shuffle(&mut self, a: &mut [u8]) {
        for i in (1..a.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            a.swap(i, j);
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let routes = Arc::new(load_routes_24(Path::new("routes_24.json")));
    let cfgs = Arc::new(build_cfgs());

    let mut k4 = [0u8; N];
    for (i, b) in K4_CT_STR.bytes().enumerate() {
        k4[i] = b - b'A';
    }

    let k4_m = eval_full_pipeline(&k4, &routes, &cfgs);
    println!(
        "K4 Rust cross-check (p=2..12, 23232 canonical): joint={} ({} H70-18), min_p_sum={}, BC-only={}",
        k4_m.n_joint_can, k4_m.n_joint_18, k4_m.min_p_sum_joint, k4_m.n_bc_can
    );
    println!(
        "  BC->ENE all BC-feasible: sing={}/{}, dom={}/{}, info_gain={:.2}",
        k4_m.bc_all_s_hits, k4_m.bc_all_s_denom, k4_m.bc_all_d_hits, k4_m.bc_all_d_denom, k4_m.bc_all_info_gain
    );
    println!(
        "  BC->ENE top-10 BC-ranked: sing={}/{}, dom={}/{}, info_gain={:.2}",
        k4_m.bc_top10_s_hits, k4_m.bc_top10_s_denom, k4_m.bc_top10_d_hits, k4_m.bc_top10_d_denom, k4_m.bc_top10_info_gain
    );
    // Exact cross-check against Python
    assert_eq!(k4_m.n_joint_can, 16);
    assert_eq!(k4_m.n_joint_18, 42);
    assert_eq!(k4_m.n_bc_can, 13592);

    // 499 matched fixed-composition shuffles (<= 2 threads)
    let mut rng = Rng64(20261207);
    let mut shufs = Vec::with_capacity(N_SHUFFLES);
    for _ in 0..N_SHUFFLES {
        let mut s = k4;
        rng.shuffle(&mut s);
        shufs.push(s);
    }
    let shufs_arc = Arc::new(shufs);
    let next_i = Arc::new(AtomicUsize::new(0));

    let t_sh = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..MAX_THREADS {
        let sa = Arc::clone(&shufs_arc);
        let ni = Arc::clone(&next_i);
        let ra = Arc::clone(&routes);
        let ca = Arc::clone(&cfgs);
        handles.push(thread::spawn(move || {
            let mut out = Vec::new();
            loop {
                let idx = ni.fetch_add(1, Ordering::Relaxed);
                if idx >= sa.len() { break; }
                out.push(eval_full_pipeline(&sa[idx], &ra, &ca));
            }
            out
        }));
    }
    let mut ctrl = Vec::with_capacity(N_SHUFFLES);
    for h in handles {
        ctrl.extend(h.join().unwrap());
    }
    let sh_sec = t_sh.elapsed().as_secs_f64();
    println!("\n499 fixed-composition shuffles completed in {:.2}s ({} threads)", sh_sec, MAX_THREADS);

    let p_ge_u32 = |k4v: u32, vals: &[u32]| -> (f64, u32, u32, u32, f64) {
        let mut s = vals.to_vec();
        s.sort();
        let mean = s.iter().map(|&x| x as f64).sum::<f64>() / (s.len() as f64);
        let ge = s.iter().filter(|&&x| x >= k4v).count();
        (mean, s[s.len()/2], s[(95*s.len())/100], s[s.len()-1], (1 + ge) as f64 / ((s.len() + 1) as f64))
    };
    let p_le_u32 = |k4v: u32, vals: &[u32]| -> (f64, u32, u32, u32, f64) {
        let mut s = vals.to_vec();
        s.sort();
        let mean = s.iter().map(|&x| x as f64).sum::<f64>() / (s.len() as f64);
        let le = s.iter().filter(|&&x| x <= k4v).count();
        (mean, s[s.len()/2], s[(5*s.len())/100], s[0], (1 + le) as f64 / ((s.len() + 1) as f64))
    };
    let p_ge_f64 = |k4v: f64, vals: &[f64]| -> (f64, f64, f64, f64) {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = s.iter().sum::<f64>() / (s.len() as f64);
        let ge = s.iter().filter(|&&x| x >= k4v).count();
        (mean, s[s.len()/2], s[(95*s.len())/100], (1 + ge) as f64 / ((s.len() + 1) as f64))
    };

    let jc: Vec<u32> = ctrl.iter().map(|m| m.n_joint_can).collect();
    let j18: Vec<u32> = ctrl.iter().map(|m| m.n_joint_18).collect();
    let mps: Vec<u32> = ctrl.iter().map(|m| m.min_p_sum_joint).collect();
    let ash: Vec<u32> = ctrl.iter().map(|m| m.bc_all_s_hits).collect();
    let adh: Vec<u32> = ctrl.iter().map(|m| m.bc_all_d_hits).collect();
    let aig: Vec<f64> = ctrl.iter().map(|m| m.bc_all_info_gain).collect();
    let tsh: Vec<u32> = ctrl.iter().map(|m| m.bc_top10_s_hits).collect();
    let tdh: Vec<u32> = ctrl.iter().map(|m| m.bc_top10_d_hits).collect();
    let tig: Vec<f64> = ctrl.iter().map(|m| m.bc_top10_info_gain).collect();

    let (jc_mu, jc_md, jc_p95, jc_mx, jc_p) = p_ge_u32(k4_m.n_joint_can, &jc);
    let (j18_mu, j18_md, j18_p95, j18_mx, j18_p) = p_ge_u32(k4_m.n_joint_18, &j18);
    let (mps_mu, mps_md, mps_p05, mps_mn, mps_p) = p_le_u32(k4_m.min_p_sum_joint, &mps);
    let (ash_mu, ash_md, ash_p95, ash_mx, ash_p) = p_ge_u32(k4_m.bc_all_s_hits, &ash);
    let (adh_mu, adh_md, adh_p95, adh_mx, adh_p) = p_ge_u32(k4_m.bc_all_d_hits, &adh);
    let (aig_mu, aig_md, aig_p95, aig_p) = p_ge_f64(k4_m.bc_all_info_gain, &aig);
    let (tsh_mu, tsh_md, tsh_p95, tsh_mx, tsh_p) = p_ge_u32(k4_m.bc_top10_s_hits, &tsh);
    let (tdh_mu, tdh_md, tdh_p95, tdh_mx, tdh_p) = p_ge_u32(k4_m.bc_top10_d_hits, &tdh);
    let (tig_mu, tig_md, tig_p95, tig_p) = p_ge_f64(k4_m.bc_top10_info_gain, &tig);

    println!("  [JOINT] n_joint_can      : K4={:5} | mean={:7.2} med={:5} p95={:5} max={:5} | p={:.4}", k4_m.n_joint_can, jc_mu, jc_md, jc_p95, jc_mx, jc_p);
    println!("  [JOINT] n_joint_18       : K4={:5} | mean={:7.2} med={:5} p95={:5} max={:5} | p={:.4}", k4_m.n_joint_18, j18_mu, j18_md, j18_p95, j18_mx, j18_p);
    println!("  [JOINT] min_p_sum_joint  : K4={:5} | mean={:7.2} med={:5} p05={:5} min={:5} | p={:.4}", k4_m.min_p_sum_joint, mps_mu, mps_md, mps_p05, mps_mn, mps_p);
    println!("  [BC->ENE all] sing_hits  : K4={:5} | mean={:7.2} med={:5} p95={:5} max={:5} | p={:.4}", k4_m.bc_all_s_hits, ash_mu, ash_md, ash_p95, ash_mx, ash_p);
    println!("  [BC->ENE all] dom_hits   : K4={:5} | mean={:7.2} med={:5} p95={:5} max={:5} | p={:.4}", k4_m.bc_all_d_hits, adh_mu, adh_md, adh_p95, adh_mx, adh_p);
    println!("  [BC->ENE all] info_gain  : K4={:8.1} | mean={:8.1} med={:8.1} p95={:8.1} | p={:.4}", k4_m.bc_all_info_gain, aig_mu, aig_md, aig_p95, aig_p);
    println!("  [BC->ENE top10] sing_hits: K4={:5} | mean={:7.2} med={:5} p95={:5} max={:5} | p={:.4}", k4_m.bc_top10_s_hits, tsh_mu, tsh_md, tsh_p95, tsh_mx, tsh_p);
    println!("  [BC->ENE top10] dom_hits : K4={:5} | mean={:7.2} med={:5} p95={:5} max={:5} | p={:.4}", k4_m.bc_top10_d_hits, tdh_mu, tdh_md, tdh_p95, tdh_mx, tdh_p);
    println!("  [BC->ENE top10] info_gain: K4={:8.2} | mean={:8.2} med={:8.2} p95={:8.2} | p={:.4}", k4_m.bc_top10_info_gain, tig_mu, tig_md, tig_p95, tig_p);

    let out_json = format!(
        "{{\n  \"n_shuffles\": {},\n  \"max_threads\": {},\n  \"shuffle_elapsed_sec\": {:.3},\n  \"total_elapsed_sec\": {:.3},\n  \"k4\": {{\n    \"n_joint_can\": {}, \"n_joint_18\": {}, \"min_p_sum_joint\": {}, \"n_bc_can\": {},\n    \"bc_all_s_hits\": {}, \"bc_all_s_denom\": {}, \"bc_all_d_hits\": {}, \"bc_all_d_denom\": {}, \"bc_all_info_gain\": {:.4},\n    \"bc_top10_s_hits\": {}, \"bc_top10_s_denom\": {}, \"bc_top10_d_hits\": {}, \"bc_top10_d_denom\": {}, \"bc_top10_info_gain\": {:.4}\n  }},\n  \"null_calibration\": {{\n    \"joint_n_can\": {{\"mean\": {:.3}, \"med\": {}, \"p95\": {}, \"max\": {}, \"p\": {:.5}}},\n    \"joint_n_18\": {{\"mean\": {:.3}, \"med\": {}, \"p95\": {}, \"max\": {}, \"p\": {:.5}}},\n    \"joint_min_p_sum\": {{\"mean\": {:.3}, \"med\": {}, \"p05\": {}, \"min\": {}, \"p\": {:.5}}},\n    \"bc_all_s_hits\": {{\"mean\": {:.3}, \"med\": {}, \"p95\": {}, \"max\": {}, \"p\": {:.5}}},\n    \"bc_all_d_hits\": {{\"mean\": {:.3}, \"med\": {}, \"p95\": {}, \"max\": {}, \"p\": {:.5}}},\n    \"bc_all_info_gain\": {{\"mean\": {:.3}, \"med\": {:.3}, \"p95\": {:.3}, \"p\": {:.5}}},\n    \"bc_top10_s_hits\": {{\"mean\": {:.3}, \"med\": {}, \"p95\": {}, \"max\": {}, \"p\": {:.5}}},\n    \"bc_top10_d_hits\": {{\"mean\": {:.3}, \"med\": {}, \"p95\": {}, \"max\": {}, \"p\": {:.5}}},\n    \"bc_top10_info_gain\": {{\"mean\": {:.3}, \"med\": {:.3}, \"p95\": {:.3}, \"p\": {:.5}}}\n  }}\n}}\n",
        N_SHUFFLES, MAX_THREADS, sh_sec, t0.elapsed().as_secs_f64(),
        k4_m.n_joint_can, k4_m.n_joint_18, k4_m.min_p_sum_joint, k4_m.n_bc_can,
        k4_m.bc_all_s_hits, k4_m.bc_all_s_denom, k4_m.bc_all_d_hits, k4_m.bc_all_d_denom, k4_m.bc_all_info_gain,
        k4_m.bc_top10_s_hits, k4_m.bc_top10_s_denom, k4_m.bc_top10_d_hits, k4_m.bc_top10_d_denom, k4_m.bc_top10_info_gain,
        jc_mu, jc_md, jc_p95, jc_mx, jc_p,
        j18_mu, j18_md, j18_p95, j18_mx, j18_p,
        mps_mu, mps_md, mps_p05, mps_mn, mps_p,
        ash_mu, ash_md, ash_p95, ash_mx, ash_p,
        adh_mu, adh_md, adh_p95, adh_mx, adh_p,
        aig_mu, aig_md, aig_p95, aig_p,
        tsh_mu, tsh_md, tsh_p95, tsh_mx, tsh_p,
        tdh_mu, tdh_md, tdh_p95, tdh_mx, tdh_p,
        tig_mu, tig_md, tig_p95, tig_p,
    );
    fs::write(Path::new("rust_calibration_499.json"), out_json).expect("write failed");
    println!("Saved experiments/h70_route_sandwich/rust_calibration_499.json");
}
