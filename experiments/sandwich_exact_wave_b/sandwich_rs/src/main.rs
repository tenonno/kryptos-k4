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
    perm: [u8; N],     // T(in)[j] = in[perm[j]]
    inv_perm: [u8; N], // pos -> j where perm[j] == pos
}

#[derive(Clone)]
struct Hit {
    part: &'static str,
    trans: String,
    alpha_pair: &'static str,
    mode_pair: &'static str,
    p1: usize,
    p2: usize,
    outer_key: String,
    score: f64,
    ioc: f64,
    pt: String,
}

fn score_unknown_pt(pt: &[u8; N], is_crib: &[bool; N]) -> (f64, f64) {
    let mut cnt = [0u32; 26];
    let mut n = 0usize;
    let mut ll = 0.0f64;
    for i in 0..N {
        if is_crib[i] {
            continue;
        }
        let v = pt[i];
        if v < 26 {
            cnt[v as usize] += 1;
            ll += ENG_LOGP[v as usize];
            n += 1;
        }
    }
    if n < 20 {
        return (-999.0, 0.0);
    }
    let avg_ll = ll / (n as f64);
    let mut num = 0u64;
    for &c in &cnt {
        if c > 1 {
            num += (c as u64) * ((c - 1) as u64);
        }
    }
    let ioc = (num as f64) / ((n * (n - 1)) as f64);
    (avg_ll + 15.0 * ioc.min(0.085), ioc)
}

/// Bipartite difference-constraint check for:
/// k1[r1] + k2[r2] == w_e (mod 26)
/// (note: k2 - k1 == w_e is isomorphic via k1' = -k1 mod 26!)
/// Nodes 0..p1 are k1[0..p1], nodes p1..p1+p2 are k2[0..p2].
/// Using union-find with potentials:
/// If we set potential u_r1 = k1[r1], v_r2 = -k2[r2], then u_r1 - v_r2 = w_e (mod 26)!
#[inline]
fn check_bipartite(
    p1: usize,
    p2: usize,
    r1s: &[usize; 24],
    r2s: &[usize; 24],
    ws: &[u8; 24],
    k1_out: &mut [u8; 16],
    k2_out: &mut [u8; 16],
) -> (bool, usize) {
    let n_nodes = p1 + p2;
    let mut parent = [0usize; 32];
    let mut diff = [0u8; 32]; // pot[x] - pot[parent[x]] (mod 26)
    for i in 0..n_nodes {
        parent[i] = i;
        diff[i] = 0;
    }

    fn find(x: usize, parent: &mut [usize; 32], diff: &mut [u8; 32]) -> (usize, u8) {
        if parent[x] == x {
            return (x, 0);
        }
        let (root, pd) = find(parent[x], parent, diff);
        let d = (diff[x] + pd) % 26;
        parent[x] = root;
        diff[x] = d;
        (root, d)
    }

    for i in 0..24 {
        let u = r1s[i];
        let v = p1 + r2s[i];
        let w = ws[i]; // want pot[u] - pot[v] == w (mod 26)
        let (ru, du) = find(u, &mut parent, &mut diff);
        let (rv, dv) = find(v, &mut parent, &mut diff);
        if ru == rv {
            let cur = (du + 26 - dv) % 26;
            if cur != w {
                return (false, 0);
            }
        } else {
            // pot[ru] - pot[rv] = w - du + dv (mod 26)
            parent[ru] = rv;
            diff[ru] = (w + 26 - du + dv) % 26;
        }
    }

    // Count connected components touching edges & extract one canonical solution
    let mut comp_seen = [false; 32];
    let mut n_comps = 0usize;
    for i in 0..n_nodes {
        let (r, d) = find(i, &mut parent, &mut diff);
        if i < p1 {
            k1_out[i] = d;
        } else {
            k2_out[i - p1] = (26 - d) % 26;
        }
        if !comp_seen[r] {
            comp_seen[r] = true;
            n_comps += 1;
        }
    }
    (true, n_comps)
}

fn load_transpositions(path: &str) -> Vec<Trans> {
    let f = File::open(path).expect("open transpositions");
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
    let mut mode_run = String::from("both"); // "b1", "b2", "both"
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
            "--part" => {
                i += 1;
                mode_run = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    assert!(!trans_file.is_empty());
    let trans_list = Arc::new(load_transpositions(&trans_file));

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

    // Conversion maps between STD index and KRY index
    let mut std_to_kry = [0u8; 26];
    let mut kry_to_std = [0u8; 26];
    for s in 0..26u8 {
        let ch = STD_ALPHA.as_bytes()[s as usize];
        let k = alpha_idx(KRY_ALPHA, ch);
        std_to_kry[s as usize] = k;
        kry_to_std[k as usize] = s;
    }

    let t0 = Instant::now();
    let mut b1_checks: u64 = 0;
    let mut b1_sat: u64 = 0;
    let mut b1_hits: Vec<Hit> = Vec::new();

    // =========================================================================
    // PART B1: Same-alphabet exact bipartite sandwich across ALL 20,860 trans
    // p1 in 2..=9, p2 in 2..=9 (restricted to p1+p2 <= 15 so >= 24 edges > nodes)
    // =========================================================================
    if mode_run == "b1" || mode_run == "both" {
        let n_tr = trans_list.len();
        let next_idx = Arc::new(Mutex::new(0usize));
        let res_arc = Arc::new(Mutex::new((0u64, 0u64, Vec::<Hit>::new())));

        let mut handles = Vec::new();
        for _ in 0..threads.max(1) {
            let tl = Arc::clone(&trans_list);
            let idx_c = Arc::clone(&next_idx);
            let ra = Arc::clone(&res_arc);
            handles.push(thread::spawn(move || {
                let mut l_checks = 0u64;
                let mut l_sat = 0u64;
                let mut l_hits: Vec<Hit> = Vec::new();
                let mut k1 = [0u8; 16];
                let mut k2 = [0u8; 16];

                loop {
                    let start = {
                        let mut g = idx_c.lock().unwrap();
                        if *g >= n_tr {
                            break;
                        }
                        let s = *g;
                        *g = (s + 128).min(n_tr);
                        s
                    };
                    let end = (start + 128).min(n_tr);

                    for ti in start..end {
                        let tr = &tl[ti];
                        let mut j_pos = [0usize; 24];
                        for k in 0..24 {
                            j_pos[k] = tr.inv_perm[crib_pos[k]] as usize;
                        }

                        for alpha_i in 0..2 {
                            let (ct_arr, cp_arr, alpha_lbl, alpha_str) = if alpha_i == 0 {
                                (&ct_std, &crib_std, "STD->STD", STD_ALPHA)
                            } else {
                                (&ct_kry, &crib_kry, "KRY->KRY", KRY_ALPHA)
                            };

                            // Two sign classes cover all 9 combinations of {Vig,Beau,Var} x {Vig,Beau,Var}:
                            // class 0 (same sign: C - P): Vig+Vig, Beau+Beau, Var+Var, Vig+Var, Var+Vig
                            // class 1 (opp sign: C + P): Vig+Beau, Beau+Vig, Beau+Var, Var+Beau
                            let mut w_same = [0u8; 24];
                            let mut w_opp = [0u8; 24];
                            for k in 0..24 {
                                let cv = ct_arr[j_pos[k]];
                                let pv = cp_arr[k];
                                w_same[k] = (cv + 26 - pv) % 26;
                                w_opp[k] = (cv + pv) % 26;
                            }

                            for p1 in 2..=9usize {
                                let mut r1s = [0usize; 24];
                                for k in 0..24 {
                                    r1s[k] = crib_pos[k] % p1;
                                }
                                for p2 in 2..=9usize {
                                    if p1 + p2 > 14 {
                                        continue; // Require at least 24 - (p1+p2-1) >= 11 cycle constraints
                                    }
                                    let mut r2s = [0usize; 24];
                                    for k in 0..24 {
                                        r2s[k] = j_pos[k] % p2;
                                    }

                                    for sign_c in 0..2 {
                                        l_checks += 1;
                                        let ws = if sign_c == 0 { &w_same } else { &w_opp };
                                        let (ok, n_comps) =
                                            check_bipartite(p1, p2, &r1s, &r2s, ws, &mut k1, &mut k2);
                                        if ok {
                                            l_sat += 1;
                                            // Only decrypt & score if connected (n_comps == 1 => unique up to global shift!)
                                            if n_comps == 1 {
                                                // Try all 26 global shifts (when Beau+Vig, wait: for Vig+Vig k1+k2 is invariant!)
                                                // In fact, in Vig+Vig: P[i] = C[j] - (k1[i%p1] + k2[j%p2]), which is 100% INVARIANT to the 1 global shift!
                                                let mut pt = [0u8; N];
                                                for pos in 0..N {
                                                    let j = tr.inv_perm[pos] as usize;
                                                    let ks = (k1[pos % p1] + k2[j % p2]) % 26;
                                                    let cv = ct_arr[j];
                                                    let pv = if sign_c == 0 {
                                                        (cv + 26 - ks) % 26
                                                    } else {
                                                        (ks + 26 - cv) % 26
                                                    };
                                                    // Convert to STD index for scoring
                                                    let ch = alpha_str.as_bytes()[pv as usize];
                                                    pt[pos] = ch - b'A';
                                                }
                                                let (sc, ioc) = score_unknown_pt(&pt, &is_crib);
                                                if l_hits.len() < 40 || sc > l_hits.last().unwrap().score {
                                                    let pt_s: String =
                                                        pt.iter().map(|&v| (b'A' + v) as char).collect();
                                                    l_hits.push(Hit {
                                                        part: "B1_bipartite",
                                                        trans: tr.name.clone(),
                                                        alpha_pair: alpha_lbl,
                                                        mode_pair: if sign_c == 0 {
                                                            "same_sign"
                                                        } else {
                                                            "opp_sign"
                                                        },
                                                        p1,
                                                        p2,
                                                        outer_key: String::from("exact_all"),
                                                        score: sc,
                                                        ioc,
                                                        pt: pt_s,
                                                    });
                                                    l_hits.sort_by(|a, b| {
                                                        b.score.partial_cmp(&a.score).unwrap()
                                                    });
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
        for h in handles {
            h.join().unwrap();
        }
        let g = res_arc.lock().unwrap();
        b1_checks = g.0;
        b1_sat = g.1;
        b1_hits = g.2.clone();
    }

    let b1_s = t0.elapsed().as_secs_f64();

    // =========================================================================
    // PART B2: Non-commuting STD <-> KRYPTOS 3-stage sandwich
    // Outer p2 in {2, 3} ALL arbitrary keys (676 + 17,576 = 18,252 keys)
    // x {Vig, Beau} x {STD->KRY, KRY->STD} x priority transpositions (w<=6 col, K3 dbl, rail, grid, kwcol)
    // x inner p1 = 2..=10 exact consistency check!
    // =========================================================================
    let t1 = Instant::now();
    let mut b2_checks: u64 = 0;
    let mut b2_sat: u64 = 0;
    let mut b2_hits: Vec<Hit> = Vec::new();

    if mode_run == "b2" || mode_run == "both" {
        // Filter priority transpositions (~2,500) to keep runtime ~15-25s
        let prio_trans: Arc<Vec<Trans>> = Arc::new(
            trans_list
                .iter()
                .filter(|t| {
                    t.name == "identity"
                        || t.name == "reverse"
                        || t.name.starts_with("col_w2_")
                        || t.name.starts_with("col_w3_")
                        || t.name.starts_with("col_w4_")
                        || t.name.starts_with("col_w5_")
                        || t.name.starts_with("col_w6_")
                        || t.name.starts_with("kwcol_")
                        || t.name.starts_with("dbl_")
                        || t.name.starts_with("spiral_")
                })
                .cloned()
                .collect(),
        );
        let n_pt = prio_trans.len();

        // Build list of all outer keys for p2=2 (676) and p2=3 (17,576)
        let mut outer_keys: Vec<[u8; 3]> = Vec::with_capacity(676 + 17576);
        let mut outer_lens: Vec<usize> = Vec::with_capacity(676 + 17576);
        for a in 0..26u8 {
            for b in 0..26u8 {
                outer_keys.push([a, b, 0]);
                outer_lens.push(2);
            }
        }
        for a in 0..26u8 {
            for b in 0..26u8 {
                for c in 0..26u8 {
                    outer_keys.push([a, b, c]);
                    outer_lens.push(3);
                }
            }
        }
        let outer_keys = Arc::new(outer_keys);
        let outer_lens = Arc::new(outer_lens);
        let n_ok = outer_keys.len();

        let next_ok = Arc::new(Mutex::new(0usize));
        let res_b2 = Arc::new(Mutex::new((0u64, 0u64, Vec::<Hit>::new())));

        // Precompute crib indices per priority transposition
        let mut handles = Vec::new();
        for _ in 0..threads.max(1) {
            let pt_c = Arc::clone(&prio_trans);
            let ok_c = Arc::clone(&outer_keys);
            let ol_c = Arc::clone(&outer_lens);
            let idx_c = Arc::clone(&next_ok);
            let rb = Arc::clone(&res_b2);

            handles.push(thread::spawn(move || {
                let mut l_checks = 0u64;
                let mut l_sat = 0u64;
                let mut l_hits: Vec<Hit> = Vec::new();

                // Precompute trans inv_perm at crib_pos
                let mut tr_j: Vec<[u8; 24]> = Vec::with_capacity(n_pt);
                for tr in pt_c.iter() {
                    let mut arr = [0u8; 24];
                    for k in 0..24 {
                        arr[k] = tr.inv_perm[crib_pos[k]];
                    }
                    tr_j.push(arr);
                }

                loop {
                    let start = {
                        let mut g = idx_c.lock().unwrap();
                        if *g >= n_ok {
                            break;
                        }
                        let s = *g;
                        *g = (s + 64).min(n_ok);
                        s
                    };
                    let end = (start + 64).min(n_ok);

                    for oi in start..end {
                        let okey = ok_c[oi];
                        let p2 = ol_c[oi];

                        // 2 non-commuting pairs:
                        // pair 0: inner=KRYPTOS, outer=STD
                        // pair 1: inner=STD, outer=KRYPTOS
                        for pair_i in 0..2 {
                            let (outer_ct, conv_to_inner, inner_crib, pair_lbl, inner_alpha_str, outer_alpha_str) =
                                if pair_i == 0 {
                                    (&ct_std, &std_to_kry, &crib_kry, "KRY->STD", KRY_ALPHA, STD_ALPHA)
                                } else {
                                    (&ct_kry, &kry_to_std, &crib_std, "STD->KRY", STD_ALPHA, KRY_ALPHA)
                                };

                            for outer_beau in 0..2 {
                                // Strip outer layer ONCE for all 97 positions, converted to inner alphabet index!
                                let mut mid_in_inner = [0u8; N];
                                for j in 0..N {
                                    let cv = outer_ct[j];
                                    let kv = okey[j % p2];
                                    let mv = if outer_beau == 0 {
                                        (cv + 26 - kv) % 26
                                    } else {
                                        (kv + 26 - cv) % 26
                                    };
                                    mid_in_inner[j] = conv_to_inner[mv as usize];
                                }

                                for ti in 0..n_pt {
                                    let j_arr = &tr_j[ti];
                                    // Compute inner diffs for Vig and Beau across 24 cribs
                                    let mut d_vig = [0u8; 24];
                                    let mut d_beau = [0u8; 24];
                                    for k in 0..24 {
                                        let mv = mid_in_inner[j_arr[k] as usize];
                                        let pv = inner_crib[k];
                                        d_vig[k] = (mv + 26 - pv) % 26;
                                        d_beau[k] = (mv + pv) % 26;
                                    }

                                    // Check p1 = 2..=10
                                    for p1 in 2..=10usize {
                                        l_checks += 2;
                                        for inner_beau in 0..2 {
                                            let diffs = if inner_beau == 0 { &d_vig } else { &d_beau };
                                            let mut seen = [255u8; 11];
                                            let mut ok = true;
                                            for k in 0..24 {
                                                let r = crib_pos[k] % p1;
                                                let d = diffs[k];
                                                if seen[r] == 255 {
                                                    seen[r] = d;
                                                } else if seen[r] != d {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if ok {
                                                l_sat += 1;
                                                let tr = &pt_c[ti];
                                                let mut pt = [0u8; N];
                                                for pos in 0..N {
                                                    let r = pos % p1;
                                                    if seen[r] == 255 {
                                                        pt[pos] = 255;
                                                        continue;
                                                    }
                                                    let mv = mid_in_inner[tr.inv_perm[pos] as usize];
                                                    let pv = if inner_beau == 0 {
                                                        (mv + 26 - seen[r]) % 26
                                                    } else {
                                                        (seen[r] + 26 - mv) % 26
                                                    };
                                                    pt[pos] = inner_alpha_str.as_bytes()[pv as usize] - b'A';
                                                }
                                                let (sc, ioc) = score_unknown_pt(&pt, &is_crib);
                                                if l_hits.len() < 40 || sc > l_hits.last().unwrap().score {
                                                    let pt_s: String = pt
                                                        .iter()
                                                        .map(|&v| if v < 26 { (b'A' + v) as char } else { '?' })
                                                        .collect();
                                                    let ok_s: String = (0..p2)
                                                        .map(|idx| outer_alpha_str.as_bytes()[okey[idx] as usize] as char)
                                                        .collect();
                                                    let mp = match (inner_beau, outer_beau) {
                                                        (0, 0) => "Vig->Vig",
                                                        (0, 1) => "Vig->Beau",
                                                        (1, 0) => "Beau->Vig",
                                                        _ => "Beau->Beau",
                                                    };
                                                    l_hits.push(Hit {
                                                        part: "B2_noncommuting",
                                                        trans: tr.name.clone(),
                                                        alpha_pair: pair_lbl,
                                                        mode_pair: mp,
                                                        p1,
                                                        p2,
                                                        outer_key: ok_s,
                                                        score: sc,
                                                        ioc,
                                                        pt: pt_s,
                                                    });
                                                    l_hits.sort_by(|a, b| {
                                                        b.score.partial_cmp(&a.score).unwrap()
                                                    });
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

                let mut g = rb.lock().unwrap();
                g.0 += l_checks;
                g.1 += l_sat;
                g.2.extend(l_hits);
                g.2.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
                g.2.truncate(40);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let g = res_b2.lock().unwrap();
        b2_checks = g.0;
        b2_sat = g.1;
        b2_hits = g.2.clone();
    }

    let b2_s = t1.elapsed().as_secs_f64();

    // Emit JSON
    println!("{{");
    println!("  \"b1_checks\": {},", b1_checks);
    println!("  \"b1_sat\": {},", b1_sat);
    println!("  \"b1_elapsed_s\": {:.3},", b1_s);
    println!("  \"b2_checks\": {},", b2_checks);
    println!("  \"b2_sat\": {},", b2_sat);
    println!("  \"b2_elapsed_s\": {:.3},", b2_s);
    let mut all_hits = b1_hits;
    all_hits.extend(b2_hits);
    all_hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    println!("  \"top_hits\": [");
    for (hi, h) in all_hits.iter().take(40).enumerate() {
        let comma = if hi + 1 < all_hits.len().min(40) { "," } else { "" };
        println!(
            "    {{\"part\": \"{}\", \"trans\": \"{}\", \"alpha_pair\": \"{}\", \"mode_pair\": \"{}\", \"p1\": {}, \"p2\": {}, \"outer_key\": \"{}\", \"score\": {:.4}, \"ioc\": {:.4}, \"pt\": \"{}\"}}{}",
            h.part, h.trans, h.alpha_pair, h.mode_pair, h.p1, h.p2, h.outer_key, h.score, h.ioc, h.pt, comma
        );
    }
    println!("  ]");
    println!("}}");
}
