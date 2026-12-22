//! Exact 3-stage sandwich solver: PolySub1(p1) -> Trans(route) -> PolySub2(p2)
//! Covers all 12 canonical configurations (= all 36 {STD,KRY} x {Vig,Beau,Var}^2 schedules)
//! across large transposition banks and medium/long periods (p1+p2 <= 21 and boundary 22),
//! plus holdout tracks (ENE -> BC and BC -> ENE) with frozen bigram scoring on the 73 unknown cells.

use std::cmp::Ordering;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_NODES: usize = 30; // p1 + p2 <= 28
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

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct BigramLm {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl BigramLm {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("Failed to read LM file");
        let nums: Vec<f64> = txt
            .split_whitespace()
            .map(|s| s.parse::<f64>().expect("Bad float in LM"))
            .collect();
        assert_eq!(nums.len(), 26 + 26 * 26, "Expected 702 floats in LM");
        let mut log_pi = [0.0f64; 26];
        let mut log_t = [[0.0f64; 26]; 26];
        for i in 0..26 {
            log_pi[i] = nums[i];
        }
        for i in 0..26 {
            for j in 0..26 {
                log_t[i][j] = nums[26 + i * 26 + j];
            }
        }
        Self { log_pi, log_t }
    }

    #[inline]
    fn score_unknown_73(&self, pt: &[u8; N]) -> f64 {
        let mut s = 0.0f64;
        for &(st, en) in &UNK_SEGS {
            let mut prev = pt[st] as usize;
            s += self.log_pi[prev];
            for u in (st + 1)..en {
                let cur = pt[u] as usize;
                s += self.log_t[prev][cur];
                prev = cur;
            }
        }
        s
    }
}

fn unknown_ioc(pt: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    let mut n = 0u32;
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            cnt[pt[u] as usize] += 1;
            n += 1;
        }
    }
    let mut num = 0u32;
    for &c in &cnt {
        if c > 1 {
            num += c * (c - 1);
        }
    }
    (num as f64) / ((n * (n - 1)) as f64)
}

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
    name: &'static str,
    same_alpha: bool,
    mult: u64,
    dec_pair: [[[u8; 26]; 26]; 26], // dec_pair[ct][x][y] -> pt
    ef: [[[u8; 26]; 26]; 26],       // ef[pt][ct][x] -> y
    ei: [[[u8; 26]; 26]; 26],       // ei[pt][ct][y] -> x
}

impl DoubleCfg {
    fn new(name: &'static str, same_alpha: bool, a1: &str, m1: u8, a2: &str, m2: u8, mult: u64) -> Self {
        let l1 = Layer::new(a1, m1);
        let l2 = Layer::new(a2, m2);
        let mut ef = [[[0u8; 26]; 26]; 26];
        let mut ei = [[[0u8; 26]; 26]; 26];
        let mut dec_pair = [[[0u8; 26]; 26]; 26];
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
        for ct in 0..26 {
            for x in 0..26 {
                for y in 0..26 {
                    let mid = l2.dec[ct][y] as usize;
                    dec_pair[ct][x][y] = l1.dec[mid][x];
                }
            }
        }
        Self { name, same_alpha, mult, dec_pair, ef, ei }
    }
}

fn build_all_12_cfgs() -> Vec<DoubleCfg> {
    vec![
        // 4 same-alphabet canonicals (= 18 schedules)
        DoubleCfg::new("STD(Vig)->STD(Vig)", true, STD_ALPHA, 0, STD_ALPHA, 0, 5),
        DoubleCfg::new("STD(Beau)->STD(Vig)", true, STD_ALPHA, 1, STD_ALPHA, 0, 4),
        DoubleCfg::new("KRY(Vig)->KRY(Vig)", true, KRY_ALPHA, 0, KRY_ALPHA, 0, 5),
        DoubleCfg::new("KRY(Beau)->KRY(Vig)", true, KRY_ALPHA, 1, KRY_ALPHA, 0, 4),
        // 8 cross-alphabet non-commuting canonicals (= 18 schedules)
        DoubleCfg::new("STD(Vig)->KRY(Vig)", false, STD_ALPHA, 0, KRY_ALPHA, 0, 4),
        DoubleCfg::new("STD(Vig)->KRY(Beau)", false, STD_ALPHA, 0, KRY_ALPHA, 1, 2),
        DoubleCfg::new("STD(Beau)->KRY(Vig)", false, STD_ALPHA, 1, KRY_ALPHA, 0, 2),
        DoubleCfg::new("STD(Beau)->KRY(Beau)", false, STD_ALPHA, 1, KRY_ALPHA, 1, 1),
        DoubleCfg::new("KRY(Vig)->STD(Vig)", false, KRY_ALPHA, 0, STD_ALPHA, 0, 4),
        DoubleCfg::new("KRY(Vig)->STD(Beau)", false, KRY_ALPHA, 0, STD_ALPHA, 1, 2),
        DoubleCfg::new("KRY(Beau)->STD(Vig)", false, KRY_ALPHA, 1, STD_ALPHA, 0, 2),
        DoubleCfg::new("KRY(Beau)->STD(Beau)", false, KRY_ALPHA, 1, STD_ALPHA, 1, 1),
    ]
}

#[derive(Clone, Copy)]
struct TreeStep {
    parent: u8,
    child: u8,
    pt: u8,
    ct: u8,
    dir: u8, // 0: parent in L -> child in R (ef); 1: parent in R -> child in L (ei)
}

#[derive(Clone, Copy)]
struct CycleCheck {
    u_left: u8,
    v_right: u8,
    pt: u8,
    ct: u8,
}

struct GraphTopo {
    n_comps: usize,
    comp_root: [u8; MAX_NODES],
    tree_start: [u8; MAX_NODES + 1],
    cyc_start: [u8; MAX_NODES + 1],
    tree_steps: [TreeStep; MAX_NODES],
    cyc_checks: [CycleCheck; 24],
}

impl GraphTopo {
    #[inline]
    fn build(p1: usize, p2: usize, route: &[u8; N], ct: &[u8; N], cribs: &[(usize, u8)]) -> Self {
        let n_nodes = p1 + p2;
        let mut deg = [0u8; MAX_NODES];
        let mut adj_to = [[0u8; 24]; MAX_NODES];
        let mut adj_pt = [[0u8; 24]; MAX_NODES];
        let mut adj_ct = [[0u8; 24]; MAX_NODES];
        let mut adj_dir = [[0u8; 24]; MAX_NODES];
        let mut adj_eid = [[0u8; 24]; MAX_NODES];

        for (eid, &(u_pos, pt)) in cribs.iter().enumerate() {
            let z_pos = route[u_pos] as usize;
            let c = ct[z_pos];
            let u = u_pos % p1;
            let v = p1 + (z_pos % p2);
            let du = deg[u] as usize;
            adj_to[u][du] = v as u8;
            adj_pt[u][du] = pt;
            adj_ct[u][du] = c;
            adj_dir[u][du] = 0;
            adj_eid[u][du] = eid as u8;
            deg[u] += 1;

            let dv = deg[v] as usize;
            adj_to[v][dv] = u as u8;
            adj_pt[v][dv] = pt;
            adj_ct[v][dv] = c;
            adj_dir[v][dv] = 1;
            adj_eid[v][dv] = eid as u8;
            deg[v] += 1;
        }

        let mut visited = [false; MAX_NODES];
        let mut edge_used = [false; 24];
        let mut comp_root = [0u8; MAX_NODES];
        let mut tree_start = [0u8; MAX_NODES + 1];
        let mut cyc_start = [0u8; MAX_NODES + 1];
        let mut tree_steps = [TreeStep { parent: 0, child: 0, pt: 0, ct: 0, dir: 0 }; MAX_NODES];
        let mut cyc_checks = [CycleCheck { u_left: 0, v_right: 0, pt: 0, ct: 0 }; 24];

        let mut n_comps = 0usize;
        let mut t_len = 0usize;
        let mut c_len = 0usize;
        let mut q = [0u8; MAX_NODES];

        for start in 0..n_nodes {
            if visited[start] {
                continue;
            }
            comp_root[n_comps] = start as u8;
            tree_start[n_comps] = t_len as u8;
            cyc_start[n_comps] = c_len as u8;

            visited[start] = true;
            let mut qh = 0usize;
            let mut qt = 0usize;
            q[qt] = start as u8;
            qt += 1;

            while qh < qt {
                let cur = q[qh] as usize;
                qh += 1;
                for ei in 0..(deg[cur] as usize) {
                    let eid = adj_eid[cur][ei] as usize;
                    if edge_used[eid] {
                        continue;
                    }
                    edge_used[eid] = true;
                    let nxt = adj_to[cur][ei] as usize;
                    let pt = adj_pt[cur][ei];
                    let cv = adj_ct[cur][ei];
                    let dir = adj_dir[cur][ei];
                    if !visited[nxt] {
                        visited[nxt] = true;
                        q[qt] = nxt as u8;
                        qt += 1;
                        tree_steps[t_len] = TreeStep {
                            parent: cur as u8,
                            child: nxt as u8,
                            pt,
                            ct: cv,
                            dir,
                        };
                        t_len += 1;
                    } else {
                        let (ul, vr) = if dir == 0 { (cur as u8, nxt as u8) } else { (nxt as u8, cur as u8) };
                        cyc_checks[c_len] = CycleCheck { u_left: ul, v_right: vr, pt, ct: cv };
                        c_len += 1;
                    }
                }
            }
            n_comps += 1;
        }
        tree_start[n_comps] = t_len as u8;
        cyc_start[n_comps] = c_len as u8;

        Self {
            n_comps,
            comp_root,
            tree_start,
            cyc_start,
            tree_steps,
            cyc_checks,
        }
    }
}

#[derive(Clone)]
struct Candidate {
    r_idx: usize,
    cfg_idx: usize,
    p1: usize,
    p2: usize,
    n_sols_capped: u64,
    exact_enum: bool,
    n_forced_73: usize,
    unk_ll: f64,
    unk_ioc: f64,
    k1: Vec<u8>,
    k2: Vec<u8>,
    pt: [u8; N],
}

impl Candidate {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.r_idx.cmp(&self.r_idx))
            .then_with(|| other.cfg_idx.cmp(&self.cfg_idx))
            .then_with(|| other.p1.cmp(&self.p1))
            .then_with(|| other.p2.cmp(&self.p2))
    }
}

/// Solve component root domains; returns None if UNSAT, or Some((comp_vals, comp_table, total_ways_capped)).
/// `comp_table[c][idx][node]` gives the assigned key value for nodes in component `c`.
#[inline]
fn solve_domains(
    topo: &GraphTopo,
    cfg: &DoubleCfg,
    comp_cnt: &mut [usize; MAX_NODES],
    comp_assigns: &mut [[[u8; MAX_NODES]; 26]; MAX_NODES],
) -> Option<u64> {
    let mut assign = [0u8; MAX_NODES];
    let mut total_ways: u64 = 1;

    for c in 0..topo.n_comps {
        let root = topo.comp_root[c] as usize;
        let ts = topo.tree_start[c] as usize;
        let te = topo.tree_start[c + 1] as usize;
        let cs = topo.cyc_start[c] as usize;
        let ce = topo.cyc_start[c + 1] as usize;

        if cfg.same_alpha {
            // Test r_val = 0 once
            assign[root] = 0;
            for ti in ts..te {
                let st = topo.tree_steps[ti];
                let pv = assign[st.parent as usize] as usize;
                assign[st.child as usize] = if st.dir == 0 {
                    cfg.ef[st.pt as usize][st.ct as usize][pv]
                } else {
                    cfg.ei[st.pt as usize][st.ct as usize][pv]
                };
            }
            for ci in cs..ce {
                let ck = topo.cyc_checks[ci];
                let xv = assign[ck.u_left as usize] as usize;
                let exp_y = cfg.ef[ck.pt as usize][ck.ct as usize][xv];
                if assign[ck.v_right as usize] != exp_y {
                    return None;
                }
            }
            if c == 0 {
                // Gauge-fix component 0 (containing node 0) to root=0
                comp_cnt[0] = 1;
                comp_assigns[0][0][root] = 0;
                for ti in ts..te {
                    let ch = topo.tree_steps[ti].child as usize;
                    comp_assigns[0][0][ch] = assign[ch];
                }
            } else {
                // All 26 shifts (x+d, y-d) are valid
                comp_cnt[c] = 26;
                total_ways = total_ways.saturating_mul(26);
                for d in 0..26u8 {
                    let r_is_left = root < (MAX_NODES); // shift directly via propagation for clarity & zero sign bugs
                    let _ = r_is_left;
                    comp_assigns[c][d as usize][root] = d;
                    for ti in ts..te {
                        let st = topo.tree_steps[ti];
                        let pv = comp_assigns[c][d as usize][st.parent as usize] as usize;
                        comp_assigns[c][d as usize][st.child as usize] = if st.dir == 0 {
                            cfg.ef[st.pt as usize][st.ct as usize][pv]
                        } else {
                            cfg.ei[st.pt as usize][st.ct as usize][pv]
                        };
                    }
                }
            }
        } else {
            // Non-commuting cross-alphabet
            if cs == ce {
                // Acyclic tree component: all 26 root values succeed by bijectivity
                comp_cnt[c] = 26;
                total_ways = total_ways.saturating_mul(26);
                for r_val in 0..26u8 {
                    comp_assigns[c][r_val as usize][root] = r_val;
                    for ti in ts..te {
                        let st = topo.tree_steps[ti];
                        let pv = comp_assigns[c][r_val as usize][st.parent as usize] as usize;
                        comp_assigns[c][r_val as usize][st.child as usize] = if st.dir == 0 {
                            cfg.ef[st.pt as usize][st.ct as usize][pv]
                        } else {
                            cfg.ei[st.pt as usize][st.ct as usize][pv]
                        };
                    }
                }
            } else {
                let mut cnt = 0usize;
                for r_val in 0..26u8 {
                    assign[root] = r_val;
                    for ti in ts..te {
                        let st = topo.tree_steps[ti];
                        let pv = assign[st.parent as usize] as usize;
                        assign[st.child as usize] = if st.dir == 0 {
                            cfg.ef[st.pt as usize][st.ct as usize][pv]
                        } else {
                            cfg.ei[st.pt as usize][st.ct as usize][pv]
                        };
                    }
                    let mut ok = true;
                    for ci in cs..ce {
                        let ck = topo.cyc_checks[ci];
                        let xv = assign[ck.u_left as usize] as usize;
                        if assign[ck.v_right as usize] != cfg.ef[ck.pt as usize][ck.ct as usize][xv] {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        comp_assigns[c][cnt][root] = r_val;
                        for ti in ts..te {
                            let ch = topo.tree_steps[ti].child as usize;
                            comp_assigns[c][cnt][ch] = assign[ch];
                        }
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    return None;
                }
                comp_cnt[c] = cnt;
                total_ways = total_ways.saturating_mul(cnt as u64);
            }
        }
    }
    Some(total_ways)
}

/// Fast existence-only check (used before allocating/filling full assignment tables).
#[inline]
fn is_feasible_fast(topo: &GraphTopo, cfg: &DoubleCfg) -> bool {
    let mut assign = [0u8; MAX_NODES];
    for c in 0..topo.n_comps {
        let cs = topo.cyc_start[c] as usize;
        let ce = topo.cyc_start[c + 1] as usize;
        if cs == ce {
            continue;
        }
        let root = topo.comp_root[c] as usize;
        let ts = topo.tree_start[c] as usize;
        let te = topo.tree_start[c + 1] as usize;
        let max_r = if cfg.same_alpha { 1u8 } else { 26u8 };
        let mut any_ok = false;
        for r_val in 0..max_r {
            assign[root] = r_val;
            for ti in ts..te {
                let st = topo.tree_steps[ti];
                let pv = assign[st.parent as usize] as usize;
                assign[st.child as usize] = if st.dir == 0 {
                    cfg.ef[st.pt as usize][st.ct as usize][pv]
                } else {
                    cfg.ei[st.pt as usize][st.ct as usize][pv]
                };
            }
            let mut ok = true;
            for ci in cs..ce {
                let ck = topo.cyc_checks[ci];
                let xv = assign[ck.u_left as usize] as usize;
                if assign[ck.v_right as usize] != cfg.ef[ck.pt as usize][ck.ct as usize][xv] {
                    ok = false;
                    break;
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

fn evaluate_sat_setting(
    r_idx: usize,
    cfg_idx: usize,
    p1: usize,
    p2: usize,
    route: &[u8; N],
    ct: &[u8; N],
    topo: &GraphTopo,
    cfg: &DoubleCfg,
    lm: &BigramLm,
) -> Candidate {
    let mut comp_cnt = [0usize; MAX_NODES];
    let mut comp_assigns = Box::new([[[0u8; MAX_NODES]; 26]; MAX_NODES]);
    let total_ways = solve_domains(topo, cfg, &mut comp_cnt, &mut comp_assigns).expect("Already verified SAT");

    // Map each node 0..(p1+p2) to its component index
    let mut node_comp = [0usize; MAX_NODES];
    for c in 0..topo.n_comps {
        node_comp[topo.comp_root[c] as usize] = c;
        let ts = topo.tree_start[c] as usize;
        let te = topo.tree_start[c + 1] as usize;
        for ti in ts..te {
            node_comp[topo.tree_steps[ti].child as usize] = c;
        }
    }

    // Count forced unknown positions across all valid component assignments
    let mut n_forced_73 = 0usize;
    for &(st, en) in &UNK_SEGS {
        for u in st..en {
            let z = route[u] as usize;
            let cv = ct[z] as usize;
            let u_node = u % p1;
            let v_node = p1 + (z % p2);
            let cu = node_comp[u_node];
            let cv_comp = node_comp[v_node];
            let mut first_pt: u8 = 255;
            let mut forced = true;
            if cu == cv_comp {
                for idx in 0..comp_cnt[cu] {
                    let x = comp_assigns[cu][idx][u_node] as usize;
                    let y = comp_assigns[cu][idx][v_node] as usize;
                    let p = cfg.dec_pair[cv][x][y];
                    if first_pt == 255 {
                        first_pt = p;
                    } else if first_pt != p {
                        forced = false;
                        break;
                    }
                }
            } else {
                'outer_chk: for idx1 in 0..comp_cnt[cu] {
                    let x = comp_assigns[cu][idx1][u_node] as usize;
                    for idx2 in 0..comp_cnt[cv_comp] {
                        let y = comp_assigns[cv_comp][idx2][v_node] as usize;
                        let p = cfg.dec_pair[cv][x][y];
                        if first_pt == 255 {
                            first_pt = p;
                        } else if first_pt != p {
                            forced = false;
                            break 'outer_chk;
                        }
                    }
                }
            }
            if forced {
                n_forced_73 += 1;
            }
        }
    }

    let decode_with_sel = |sel: &[usize; MAX_NODES], pt_out: &mut [u8; N]| {
        let mut keys = [0u8; MAX_NODES];
        for c in 0..topo.n_comps {
            let idx = sel[c];
            let root = topo.comp_root[c] as usize;
            keys[root] = comp_assigns[c][idx][root];
            let ts = topo.tree_start[c] as usize;
            let te = topo.tree_start[c + 1] as usize;
            for ti in ts..te {
                let ch = topo.tree_steps[ti].child as usize;
                keys[ch] = comp_assigns[c][idx][ch];
            }
        }
        for u in 0..N {
            let z = route[u] as usize;
            let x = keys[u % p1] as usize;
            let y = keys[p1 + (z % p2)] as usize;
            pt_out[u] = cfg.dec_pair[ct[z] as usize][x][y];
        }
        keys
    };

    let mut best_sel = [0usize; MAX_NODES];
    let mut best_pt = [0u8; N];
    let mut tmp_pt = [0u8; N];
    let mut best_ll = f64::NEG_INFINITY;
    let exact_enum: bool;

    if total_ways <= 2048 {
        exact_enum = true;
        let mut cur_sel = [0usize; MAX_NODES];
        loop {
            decode_with_sel(&cur_sel, &mut tmp_pt);
            let ll = lm.score_unknown_73(&tmp_pt);
            if ll > best_ll {
                best_ll = ll;
                best_sel = cur_sel;
                best_pt = tmp_pt;
            }
            // Increment multi-index
            let mut carry = true;
            for c in (0..topo.n_comps).rev() {
                if comp_cnt[c] <= 1 {
                    continue;
                }
                cur_sel[c] += 1;
                if cur_sel[c] < comp_cnt[c] {
                    carry = false;
                    break;
                }
                cur_sel[c] = 0;
            }
            if carry {
                break;
            }
        }
    } else {
        exact_enum = false;
        // Multi-start Iterated Conditional Modes (coordinate ascent over components)
        for start_seed in 0..3usize {
            let mut cur_sel = [0usize; MAX_NODES];
            for c in 0..topo.n_comps {
                cur_sel[c] = if start_seed == 0 {
                    0
                } else {
                    (c * 7 + start_seed * 11) % comp_cnt[c]
                };
            }
            decode_with_sel(&cur_sel, &mut tmp_pt);
            let mut cur_ll = lm.score_unknown_73(&tmp_pt);
            for _pass in 0..5 {
                let mut improved = false;
                for c in 0..topo.n_comps {
                    if comp_cnt[c] <= 1 {
                        continue;
                    }
                    let orig = cur_sel[c];
                    let mut local_best = orig;
                    let mut local_ll = cur_ll;
                    for idx in 0..comp_cnt[c] {
                        if idx == orig {
                            continue;
                        }
                        cur_sel[c] = idx;
                        decode_with_sel(&cur_sel, &mut tmp_pt);
                        let ll = lm.score_unknown_73(&tmp_pt);
                        if ll > local_ll + 1e-12 {
                            local_ll = ll;
                            local_best = idx;
                        }
                    }
                    cur_sel[c] = local_best;
                    if local_best != orig {
                        cur_ll = local_ll;
                        improved = true;
                    }
                }
                if !improved {
                    break;
                }
            }
            if cur_ll > best_ll {
                best_ll = cur_ll;
                best_sel = cur_sel;
                decode_with_sel(&best_sel, &mut best_pt);
            }
        }
    }

    let best_keys = decode_with_sel(&best_sel, &mut best_pt);
    let unk_ioc = unknown_ioc(&best_pt);
    let k1 = best_keys[0..p1].to_vec();
    let k2 = best_keys[p1..(p1 + p2)].to_vec();

    Candidate {
        r_idx,
        cfg_idx,
        p1,
        p2,
        n_sols_capped: total_ways,
        exact_enum,
        n_forced_73,
        unk_ll: best_ll,
        unk_ioc,
        k1,
        k2,
        pt: best_pt,
    }
}

struct JobResult {
    id: String,
    sat_by_psum_same: [u64; 23],
    sat_by_psum_cross: [u64; 23],
    // Primary p1+p2 <= 21
    sat_can_21_same: u64,
    sat_can_21_cross: u64,
    sat_sched_21: u64,
    // Boundary p1+p2 == 22
    sat_can_22_same: u64,
    sat_can_22_cross: u64,
    sat_sched_22: u64,
    min_p_sum_same: usize,
    min_p_sum_cross: usize,
    top_20: Vec<Candidate>,
    top_21: Vec<Candidate>,
    top_22: Vec<Candidate>,
    // Holdouts
    hold_ene_sat_can: u64,
    hold_ene_best: Option<Candidate>,
    hold_bc_sat_can: u64,
    hold_bc_best: Option<Candidate>,
    elapsed_sec: f64,
}

fn push_top(vec: &mut Vec<Candidate>, cand: Candidate, limit: usize) {
    vec.push(cand);
    vec.sort_by(|a, b| b.cmp_quality(a));
    if vec.len() > limit {
        vec.truncate(limit);
    }
}

fn pt_to_string(pt: &[u8; N]) -> String {
    pt.iter().map(|&v| (b'A' + v) as char).collect()
}

fn cand_to_json(c: &Candidate, cfgs: &[DoubleCfg]) -> String {
    let mut ene_hits = 0usize;
    for &(pos, ch) in &ENE_CRIBS {
        if c.pt[pos] == ch {
            ene_hits += 1;
        }
    }
    let mut bc_hits = 0usize;
    for &(pos, ch) in &BC_CRIBS {
        if c.pt[pos] == ch {
            bc_hits += 1;
        }
    }
    let k1_str: Vec<String> = c.k1.iter().map(|v| v.to_string()).collect();
    let k2_str: Vec<String> = c.k2.iter().map(|v| v.to_string()).collect();
    format!(
        "{{\"r_idx\":{},\"cfg_idx\":{},\"cfg\":\"{}\",\"same_alpha\":{},\"p1\":{},\"p2\":{},\"p_sum\":{},\"n_sols_capped\":{},\"exact_enum\":{},\"n_forced_73\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"k1\":[{}],\"k2\":[{}],\"pt\":\"{}\"}}",
        c.r_idx,
        c.cfg_idx,
        cfgs[c.cfg_idx].name,
        cfgs[c.cfg_idx].same_alpha,
        c.p1,
        c.p2,
        c.p1 + c.p2,
        c.n_sols_capped,
        c.exact_enum,
        c.n_forced_73,
        c.unk_ll,
        c.unk_ioc,
        ene_hits,
        bc_hits,
        k1_str.join(","),
        k2_str.join(","),
        pt_to_string(&c.pt)
    )
}

fn run_single_job(
    id: &str,
    ct: &[u8; N],
    do_holdout: bool,
    routes: &[[u8; N]],
    cfgs: &[DoubleCfg],
    lm: &BigramLm,
    threads: usize,
) -> JobResult {
    let t0 = Instant::now();

    // Build period pairs:
    // Joint: p1, p2 in 2..=14 with p1+p2 <= 21 (141 pairs) + (10,12),(11,11),(12,10) (3 pairs) = 144 pairs
    let mut joint_pairs: Vec<(usize, usize)> = Vec::new();
    for p1 in 2..=14 {
        for p2 in 2..=14 {
            if p1 + p2 <= 21 {
                joint_pairs.push((p1, p2));
            }
        }
    }
    for &(p1, p2) in &[(10usize, 12usize), (11, 11), (12, 10)] {
        joint_pairs.push((p1, p2));
    }

    let mut hold_ene_pairs: Vec<(usize, usize)> = Vec::new();
    for p1 in 2..=9 {
        for p2 in 2..=9 {
            if p1 + p2 <= 11 {
                hold_ene_pairs.push((p1, p2));
            }
        }
    }
    let mut hold_bc_pairs: Vec<(usize, usize)> = Vec::new();
    for p1 in 2..=7 {
        for p2 in 2..=7 {
            if p1 + p2 <= 9 {
                hold_bc_pairs.push((p1, p2));
            }
        }
    }

    let mut all_24_cribs: Vec<(usize, u8)> = Vec::with_capacity(24);
    all_24_cribs.extend_from_slice(&ENE_CRIBS);
    all_24_cribs.extend_from_slice(&BC_CRIBS);

    let next_idx = AtomicUsize::new(0);
    let merged = Mutex::new(JobResult {
        id: id.to_string(),
        sat_by_psum_same: [0; 23],
        sat_by_psum_cross: [0; 23],
        sat_can_21_same: 0,
        sat_can_21_cross: 0,
        sat_sched_21: 0,
        sat_can_22_same: 0,
        sat_can_22_cross: 0,
        sat_sched_22: 0,
        min_p_sum_same: 999,
        min_p_sum_cross: 999,
        top_20: Vec::new(),
        top_21: Vec::new(),
        top_22: Vec::new(),
        hold_ene_sat_can: 0,
        hold_ene_best: None,
        hold_bc_sat_can: 0,
        hold_bc_best: None,
        elapsed_sec: 0.0,
    });

    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut loc_by_psum_same = [0u64; 23];
                let mut loc_by_psum_cross = [0u64; 23];
                let mut loc_21_same = 0u64;
                let mut loc_21_cross = 0u64;
                let mut loc_sched_21 = 0u64;
                let mut loc_22_same = 0u64;
                let mut loc_22_cross = 0u64;
                let mut loc_sched_22 = 0u64;
                let mut loc_min_same = 999usize;
                let mut loc_min_cross = 999usize;
                let mut loc_top_20: Vec<Candidate> = Vec::new();
                let mut loc_top_21: Vec<Candidate> = Vec::new();
                let mut loc_top_22: Vec<Candidate> = Vec::new();

                let mut loc_hene_sat = 0u64;
                let mut loc_hene_best: Option<Candidate> = None;
                let mut loc_hbc_sat = 0u64;
                let mut loc_hbc_best: Option<Candidate> = None;

                let chunk = 64usize;
                loop {
                    let start_r = next_idx.fetch_add(chunk, AtomicOrdering::Relaxed);
                    if start_r >= routes.len() {
                        break;
                    }
                    let end_r = (start_r + chunk).min(routes.len());
                    for r_idx in start_r..end_r {
                        let route = &routes[r_idx];

                        // 1. Joint 24-crib scan
                        for &(p1, p2) in &joint_pairs {
                            let p_sum = p1 + p2;
                            let topo = GraphTopo::build(p1, p2, route, ct, &all_24_cribs);
                            for (cfg_idx, cfg) in cfgs.iter().enumerate() {
                                if is_feasible_fast(&topo, cfg) {
                                    if cfg.same_alpha {
                                        loc_by_psum_same[p_sum] += 1;
                                    } else {
                                        loc_by_psum_cross[p_sum] += 1;
                                    }
                                    if p_sum <= 21 {
                                        if cfg.same_alpha {
                                            loc_21_same += 1;
                                        } else {
                                            loc_21_cross += 1;
                                        }
                                        loc_sched_21 += cfg.mult;
                                    } else {
                                        if cfg.same_alpha {
                                            loc_22_same += 1;
                                        } else {
                                            loc_22_cross += 1;
                                        }
                                        loc_sched_22 += cfg.mult;
                                    }
                                    if cfg.same_alpha {
                                        if p_sum < loc_min_same {
                                            loc_min_same = p_sum;
                                        }
                                    } else if p_sum < loc_min_cross {
                                        loc_min_cross = p_sum;
                                    }

                                    let cand = evaluate_sat_setting(
                                        r_idx, cfg_idx, p1, p2, route, ct, &topo, cfg, lm,
                                    );
                                    if p_sum <= 20 {
                                        push_top(&mut loc_top_20, cand.clone(), 15);
                                    }
                                    if p_sum <= 21 {
                                        push_top(&mut loc_top_21, cand, 15);
                                    } else {
                                        push_top(&mut loc_top_22, cand, 10);
                                    }
                                }
                            }
                        }

                        // 2. Holdout scans (strictly single-crib solving + unknown-73 ranking)
                        if do_holdout {
                            for &(p1, p2) in &hold_ene_pairs {
                                let topo = GraphTopo::build(p1, p2, route, ct, &ENE_CRIBS);
                                for (cfg_idx, cfg) in cfgs.iter().enumerate() {
                                    if is_feasible_fast(&topo, cfg) {
                                        loc_hene_sat += 1;
                                        let cand = evaluate_sat_setting(
                                            r_idx, cfg_idx, p1, p2, route, ct, &topo, cfg, lm,
                                        );
                                        let replace = match &loc_hene_best {
                                            None => true,
                                            Some(prev) => cand.cmp_quality(prev) == Ordering::Greater,
                                        };
                                        if replace {
                                            loc_hene_best = Some(cand);
                                        }
                                    }
                                }
                            }

                            for &(p1, p2) in &hold_bc_pairs {
                                let topo = GraphTopo::build(p1, p2, route, ct, &BC_CRIBS);
                                for (cfg_idx, cfg) in cfgs.iter().enumerate() {
                                    if is_feasible_fast(&topo, cfg) {
                                        loc_hbc_sat += 1;
                                        let cand = evaluate_sat_setting(
                                            r_idx, cfg_idx, p1, p2, route, ct, &topo, cfg, lm,
                                        );
                                        let replace = match &loc_hbc_best {
                                            None => true,
                                            Some(prev) => cand.cmp_quality(prev) == Ordering::Greater,
                                        };
                                        if replace {
                                            loc_hbc_best = Some(cand);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let mut g = merged.lock().unwrap();
                for ps in 0..23 {
                    g.sat_by_psum_same[ps] += loc_by_psum_same[ps];
                    g.sat_by_psum_cross[ps] += loc_by_psum_cross[ps];
                }
                g.sat_can_21_same += loc_21_same;
                g.sat_can_21_cross += loc_21_cross;
                g.sat_sched_21 += loc_sched_21;
                g.sat_can_22_same += loc_22_same;
                g.sat_can_22_cross += loc_22_cross;
                g.sat_sched_22 += loc_sched_22;
                if loc_min_same < g.min_p_sum_same {
                    g.min_p_sum_same = loc_min_same;
                }
                if loc_min_cross < g.min_p_sum_cross {
                    g.min_p_sum_cross = loc_min_cross;
                }
                for c in loc_top_20 {
                    push_top(&mut g.top_20, c, 15);
                }
                for c in loc_top_21 {
                    push_top(&mut g.top_21, c, 15);
                }
                for c in loc_top_22 {
                    push_top(&mut g.top_22, c, 10);
                }
                g.hold_ene_sat_can += loc_hene_sat;
                if let Some(c) = loc_hene_best {
                    let rep = match &g.hold_ene_best {
                        None => true,
                        Some(p) => c.cmp_quality(p) == Ordering::Greater,
                    };
                    if rep {
                        g.hold_ene_best = Some(c);
                    }
                }
                g.hold_bc_sat_can += loc_hbc_sat;
                if let Some(c) = loc_hbc_best {
                    let rep = match &g.hold_bc_best {
                        None => true,
                        Some(p) => c.cmp_quality(p) == Ordering::Greater,
                    };
                    if rep {
                        g.hold_bc_best = Some(c);
                    }
                }
            });
        }
    });

    let mut res = merged.into_inner().unwrap();
    res.elapsed_sec = t0.elapsed().as_secs_f64();
    res
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_bin = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes-bin" => {
                i += 1;
                routes_bin = args[i].clone();
            }
            "--lm" => {
                i += 1;
                lm_path = args[i].clone();
            }
            "--jobs" => {
                i += 1;
                jobs_path = args[i].clone();
            }
            "--out" => {
                i += 1;
                out_path = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut raw = Vec::new();
    File::open(&routes_bin)
        .expect("Failed to open routes_bin")
        .read_to_end(&mut raw)
        .unwrap();
    assert_eq!(raw.len() % N, 0);
    let n_routes = raw.len() / N;
    let mut routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw[(r * N)..((r + 1) * N)]);
        routes.push(arr);
    }
    let routes = Arc::new(routes);
    let lm = BigramLm::load(&lm_path);
    let cfgs = build_all_12_cfgs();

    let jf = File::open(&jobs_path).expect("Failed to open jobs file");
    let reader = BufReader::new(jf);
    let mut jobs: Vec<(String, [u8; N], bool)> = Vec::new();
    for line in reader.lines().map(|l| l.unwrap()) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        assert_eq!(parts.len(), 3);
        let id = parts[0].to_string();
        let ct_bytes = parts[1].as_bytes();
        assert_eq!(ct_bytes.len(), N);
        let mut ct = [0u8; N];
        for k in 0..N {
            ct[k] = ct_bytes[k] - b'A';
        }
        let do_holdout = parts[2] == "1";
        jobs.push((id, ct, do_holdout));
    }

    eprintln!(
        "[solver] Loaded {} routes, {} jobs, running on {} threads...",
        routes.len(),
        jobs.len(),
        threads
    );

    let mut json_items: Vec<String> = Vec::with_capacity(jobs.len());
    for (j_idx, (id, ct, do_holdout)) in jobs.iter().enumerate() {
        let res = run_single_job(id, ct, *do_holdout, &routes, &cfgs, &lm, threads);
        eprintln!(
            "  [{}/{}] {}: sat21(same={}, cross={}), sat22(same={}, cross={}), min_p(same={}, cross={}) in {:.2}s",
            j_idx + 1,
            jobs.len(),
            res.id,
            res.sat_can_21_same,
            res.sat_can_21_cross,
            res.sat_can_22_same,
            res.sat_can_22_cross,
            res.min_p_sum_same,
            res.min_p_sum_cross,
            res.elapsed_sec
        );
        let top20_j: Vec<String> = res.top_20.iter().map(|c| cand_to_json(c, &cfgs)).collect();
        let top21_j: Vec<String> = res.top_21.iter().map(|c| cand_to_json(c, &cfgs)).collect();
        let top22_j: Vec<String> = res.top_22.iter().map(|c| cand_to_json(c, &cfgs)).collect();
        let ps_same_j: Vec<String> = res.sat_by_psum_same.iter().map(|v| v.to_string()).collect();
        let ps_cross_j: Vec<String> = res.sat_by_psum_cross.iter().map(|v| v.to_string()).collect();
        let hene_j = match &res.hold_ene_best {
            Some(c) => cand_to_json(c, &cfgs),
            None => "null".to_string(),
        };
        let hbc_j = match &res.hold_bc_best {
            Some(c) => cand_to_json(c, &cfgs),
            None => "null".to_string(),
        };
        json_items.push(format!(
            "{{\"id\":\"{}\",\"sat_by_psum_same\":[{}],\"sat_by_psum_cross\":[{}],\"sat_can_21_same\":{},\"sat_can_21_cross\":{},\"sat_sched_21\":{},\"sat_can_22_same\":{},\"sat_can_22_cross\":{},\"sat_sched_22\":{},\"min_p_sum_same\":{},\"min_p_sum_cross\":{},\"hold_ene_sat_can\":{},\"hold_ene_best\":{},\"hold_bc_sat_can\":{},\"hold_bc_best\":{},\"elapsed_sec\":{:.4},\"top_20\":[{}],\"top_21\":[{}],\"top_22\":[{}]}}",
            res.id,
            ps_same_j.join(","),
            ps_cross_j.join(","),
            res.sat_can_21_same,
            res.sat_can_21_cross,
            res.sat_sched_21,
            res.sat_can_22_same,
            res.sat_can_22_cross,
            res.sat_sched_22,
            res.min_p_sum_same,
            res.min_p_sum_cross,
            res.hold_ene_sat_can,
            hene_j,
            res.hold_bc_sat_can,
            hbc_j,
            res.elapsed_sec,
            top20_j.join(","),
            top21_j.join(","),
            top22_j.join(",")
        ));
    }

    let mut out_f = File::create(&out_path).expect("Failed to create output JSON");
    write!(
        out_f,
        "{{\"n_routes\":{},\"jobs\":[{}]}}\n",
        routes.len(),
        json_items.join(",")
    )
    .unwrap();
}
