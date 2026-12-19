use std::env;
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
struct Family {
    base: usize,
    order: usize,
    tap2: usize,     // d[i] = (d[i - order] + d[i - tap2] (+ d[i - tap3])) % base
    tap3: usize,     // 0 if 2-tap
    n_primers: u64,
}

#[derive(Clone)]
struct Hit {
    model: &'static str, // "M1_STD", "M1_KRY", "M2_SAME26"
    sign: &'static str,  // "add" or "sub"
    base: usize,
    order: usize,
    tap2: usize,
    tap3: usize,
    primer: String,
    score: f64,
    ioc: f64,
    unk_known: usize,
    pt: String,
}

#[derive(Default)]
struct Stats {
    total_primers_tested: u64,
    m1_std_sat: u64,
    m1_kry_sat: u64,
    m1b_std_sat: u64,
    m1b_kry_sat: u64,
    m2_same26_sat: u64,
    top: Vec<Hit>,
}

impl Stats {
    fn push(&mut self, h: Hit) {
        if self.top.len() < 80 {
            self.top.push(h);
            self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        } else if h.score > self.top.last().unwrap().score {
            self.top.pop();
            self.top.push(h);
            self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        }
    }
    fn merge(&mut self, other: Stats) {
        self.total_primers_tested += other.total_primers_tested;
        self.m1_std_sat += other.m1_std_sat;
        self.m1_kry_sat += other.m1_kry_sat;
        self.m1b_std_sat += other.m1b_std_sat;
        self.m1b_kry_sat += other.m1b_kry_sat;
        self.m2_same26_sat += other.m2_same26_sat;
        self.top.extend(other.top);
        self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        self.top.truncate(80);
    }
}

fn score_unknown_pt(pt: &[u8; N], is_crib: &[bool; N]) -> (f64, f64, usize) {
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
        return (-999.0, 0.0, n);
    }
    let avg_ll = ll / (n as f64);
    let mut num = 0u64;
    for &c in &cnt {
        if c > 1 {
            num += (c as u64) * ((c - 1) as u64);
        }
    }
    let ioc = (num as f64) / ((n * (n - 1)) as f64);
    let pen = if n < 35 { -4.0 } else { 0.0 };
    (avg_ll + 15.0 * ioc.min(0.085) + pen, ioc, n)
}

/// Model 1: Classical Gromark (PT in fixed alpha, CT in arbitrary 26! alpha pi):
/// C_i = pi[(pt_idx[i] +/- ks[i]) mod 26]
/// Returns Some((c_to_v, v_to_c)) partial bijection if consistent across all 24 cribs.
#[inline]
fn check_m1(
    ct_std: &[u8; N],
    crib_pos: &[usize; 24],
    crib_p: &[u8; 24],
    ks: &[u8; N],
    is_sub: bool,
    c_to_v: &mut [u8; 26],
) -> bool {
    *c_to_v = [255u8; 26];
    let mut v_to_c = [255u8; 26];
    for ci in 0..24 {
        let pos = crib_pos[ci];
        let c = ct_std[pos] as usize;
        let p = crib_p[ci];
        let k = ks[pos];
        let v = if !is_sub {
            let s = p + k;
            if s >= 26 { s - 26 } else { s }
        } else {
            let d = p as i16 - k as i16;
            if d < 0 { (d + 26) as u8 } else { d as u8 }
        } as usize;

        let cur_v = c_to_v[c];
        if cur_v == 255 {
            if v_to_c[v] != 255 {
                return false;
            }
            c_to_v[c] = v as u8;
            v_to_c[v] = c as u8;
        } else if cur_v as usize != v {
            return false;
        }
    }
    true
}

/// Model 1B: Classical ACA Gromark (PT in arbitrary 26! alpha pi, CT in fixed STD/KRY alpha):
/// C_i = alpha[(idx_pi(P_i) +/- ks[i]) mod 26]  =>  idx_pi(P_i) = (ct_alpha[i] -/+ ks[i]) mod 26
#[inline]
fn check_m1b(
    ct_alpha: &[u8; N],
    crib_pos: &[usize; 24],
    crib_p_std: &[u8; 24],
    ks: &[u8; N],
    is_sub: bool,
    v_to_p: &mut [u8; 26],
) -> bool {
    *v_to_p = [255u8; 26];
    let mut p_to_v = [255u8; 26];
    for ci in 0..24 {
        let pos = crib_pos[ci];
        let p = crib_p_std[ci] as usize;
        let c = ct_alpha[pos];
        let k = ks[pos];
        let v = if !is_sub {
            let d = c as i16 - k as i16;
            if d < 0 { (d + 26) as u8 } else { d as u8 }
        } else {
            let s = c + k;
            if s >= 26 { s - 26 } else { s }
        } as usize;

        let cur_v = p_to_v[p];
        if cur_v == 255 {
            if v_to_p[v] != 255 {
                return false;
            }
            p_to_v[p] = v as u8;
            v_to_p[v] = p as u8;
        } else if cur_v as usize != v {
            return false;
        }
    }
    true
}

/// Model 2: Same-alphabet 26! Quagmire-Gromark:
/// x[C_i] - x[P_i] == +/- ks[i] (mod 26)
/// Checks cycle consistency AND injectivity within each connected component via Union-Find.
/// Also checks if largest component can decrypt unknown positions!
#[inline]
fn check_m2(
    ct_std: &[u8; N],
    crib_pos: &[usize; 24],
    crib_p_std: &[u8; 24],
    ks: &[u8; N],
    is_sub: bool,
    parent: &mut [u8; 26],
    diff: &mut [u8; 26],
) -> bool {
    for i in 0..26u8 {
        parent[i as usize] = i;
        diff[i as usize] = 0;
    }

    fn find(x: u8, parent: &mut [u8; 26], diff: &mut [u8; 26]) -> (u8, u8) {
        if parent[x as usize] == x {
            return (x, 0);
        }
        let (r, pd) = find(parent[x as usize], parent, diff);
        let d = (diff[x as usize] + pd) % 26;
        parent[x as usize] = r;
        diff[x as usize] = d;
        (r, d)
    }

    for ci in 0..24 {
        let pos = crib_pos[ci];
        let c = ct_std[pos];
        let p = crib_p_std[ci];
        let k = ks[pos];
        // want x[c] - x[p] == w (mod 26)
        let w = if !is_sub { k } else { (26 - k) % 26 };
        let (rc, dc) = find(c, parent, diff);
        let (rp, dp) = find(p, parent, diff);
        if rc == rp {
            let cur = (dc + 26 - dp) % 26;
            if cur != w {
                return false;
            }
        } else {
            parent[rc as usize] = rp;
            diff[rc as usize] = (w + 26 - dc + dp) % 26;
        }
    }

    // Check injectivity within every connected component: no two distinct letters in same comp share same diff!
    let mut comp_used_mask = [0u32; 26];
    for i in 0..26u8 {
        let (r, d) = find(i, parent, diff);
        let bit = 1u32 << d;
        if (comp_used_mask[r as usize] & bit) != 0 {
            return false;
        }
        comp_used_mask[r as usize] |= bit;
    }
    true
}

fn decrypt_m2_best_comp(
    ct_std: &[u8; N],
    ks: &[u8; N],
    is_sub: bool,
    parent: &[u8; 26],
    diff: &[u8; 26],
) -> [u8; N] {
    // Find largest connected component; within that component, x[c] - x[p] = w =>
    // diff[p] = diff[c] - w (mod 26), uniquely determining p if diff[c] - w is in that component!
    let mut comp_sz = [0u8; 26];
    for i in 0..26 {
        comp_sz[parent[i] as usize] += 1;
    }
    // Map (root, diff_val) -> letter
    let mut pt = [255u8; N];
    let mut root_val_to_ch = [[255u8; 26]; 26];
    for ch in 0..26u8 {
        let r = parent[ch as usize] as usize;
        if comp_sz[r] >= 2 {
            root_val_to_ch[r][diff[ch as usize] as usize] = ch;
        }
    }
    for pos in 0..N {
        let c = ct_std[pos] as usize;
        let r = parent[c] as usize;
        if comp_sz[r] < 2 {
            continue;
        }
        let w = if !is_sub { ks[pos] } else { (26 - ks[pos]) % 26 };
        let pd = (diff[c] + 26 - w) % 26;
        pt[pos] = root_val_to_ch[r][pd as usize];
    }
    pt
}

fn build_families() -> Vec<Family> {
    let mut fams = Vec::new();
    let bases = [5usize, 6, 7, 8, 9, 10, 11, 12, 13, 16, 26];
    for &b in &bases {
        for ord in 3..=7usize {
            let mut n_p: u64 = 1;
            let mut ok = true;
            for _ in 0..ord {
                n_p = n_p.saturating_mul(b as u64);
                if n_p > 150_000 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            // All 2-tap recurrences: d[i] = (d[i - ord] + d[i - tap2]) % b, for tap2 in 1..ord
            for tap2 in 1..ord {
                fams.push(Family {
                    base: b,
                    order: ord,
                    tap2,
                    tap3: 0,
                    n_primers: n_p,
                });
            }
            // Also 3-tap adjacent recurrence: d[i] = (d[i - ord] + d[i - ord + 1] + d[i - ord + 2]) % b
            if ord >= 3 && n_p <= 100_000 {
                fams.push(Family {
                    base: b,
                    order: ord,
                    tap2: ord - 1,
                    tap3: ord - 2,
                    n_primers: n_p,
                });
            }
        }
    }
    fams
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut ct_str = K4_CT.to_string();
    let mut threads: usize = 8;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ct" => {
                i += 1;
                ct_str = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    assert_eq!(ct_str.len(), N);
    let mut ct_std = [0u8; N];
    let mut ct_kry = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() {
        ct_std[idx] = b - b'A';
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
    let fams = Arc::new(build_families());
    let n_fams = fams.len();
    let next_f = Arc::new(Mutex::new(0usize));
    let global_stats = Arc::new(Mutex::new(Stats::default()));

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let fc = Arc::clone(&fams);
        let idx_c = Arc::clone(&next_f);
        let gs = Arc::clone(&global_stats);
        handles.push(thread::spawn(move || {
            let mut local = Stats::default();
            let mut ks = [0u8; N];
            let mut c_to_v = [255u8; 26];
            let mut v_to_p = [255u8; 26];
            let mut parent = [0u8; 26];
            let mut diff = [0u8; 26];

            loop {
                let fi = {
                    let mut g = idx_c.lock().unwrap();
                    if *g >= n_fams {
                        break;
                    }
                    let cur = *g;
                    *g += 1;
                    cur
                };
                let fam = &fc[fi];
                let b = fam.base;
                let ord = fam.order;
                let t2 = fam.tap2;
                let t3 = fam.tap3;

                // Skip all-zero primer (idx = 0)
                for p_id in 1..fam.n_primers {
                    let mut tmp = p_id;
                    for j in (0..ord).rev() {
                        ks[j] = (tmp % (b as u64)) as u8;
                        tmp /= b as u64;
                    }
                    if t3 == 0 {
                        for j in ord..N {
                            let s = ks[j - ord] as usize + ks[j - t2] as usize;
                            ks[j] = if s >= b { (s - b) as u8 } else { s as u8 };
                        }
                    } else {
                        for j in ord..N {
                            let s = ks[j - ord] as usize + ks[j - t2] as usize + ks[j - t3] as usize;
                            ks[j] = (s % b) as u8;
                        }
                    }
                    local.total_primers_tested += 1;

                    let format_primer = |ks_arr: &[u8; N]| -> String {
                        (0..ord)
                            .map(|j| ks_arr[j].to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    };

                    for &is_sub in &[false, true] {
                        let sign_lbl = if !is_sub { "add" } else { "sub" };

                        // Model 1 STD
                        if check_m1(&ct_std, &crib_pos, &crib_std, &ks, is_sub, &mut c_to_v) {
                            local.m1_std_sat += 1;
                            let mut pt = [255u8; N];
                            for pos in 0..N {
                                let v = c_to_v[ct_std[pos] as usize];
                                if v < 26 {
                                    let pv = if !is_sub {
                                        (v + 26 - ks[pos]) % 26
                                    } else {
                                        (v + ks[pos]) % 26
                                    };
                                    pt[pos] = pv;
                                }
                            }
                            let (sc, ioc, unk) = score_unknown_pt(&pt, &is_crib);
                            let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                            local.push(Hit {
                                model: "M1_STD",
                                sign: sign_lbl,
                                base: b,
                                order: ord,
                                tap2: t2,
                                tap3: t3,
                                primer: format_primer(&ks),
                                score: sc,
                                ioc,
                                unk_known: unk,
                                pt: pt_s,
                            });
                        }

                        // Model 1 KRYPTOS
                        if check_m1(&ct_std, &crib_pos, &crib_kry, &ks, is_sub, &mut c_to_v) {
                            local.m1_kry_sat += 1;
                            let mut pt = [255u8; N];
                            for pos in 0..N {
                                let v = c_to_v[ct_std[pos] as usize];
                                if v < 26 {
                                    let pv = if !is_sub {
                                        (v + 26 - ks[pos]) % 26
                                    } else {
                                        (v + ks[pos]) % 26
                                    };
                                    pt[pos] = KRY_ALPHA.as_bytes()[pv as usize] - b'A';
                                }
                            }
                            let (sc, ioc, unk) = score_unknown_pt(&pt, &is_crib);
                            let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                            local.push(Hit {
                                model: "M1_KRY",
                                sign: sign_lbl,
                                base: b,
                                order: ord,
                                tap2: t2,
                                tap3: t3,
                                primer: format_primer(&ks),
                                score: sc,
                                ioc,
                                unk_known: unk,
                                pt: pt_s,
                            });
                        }

                        // Model 1B STD (Classical ACA Gromark: arbitrary 26! on PT, STD on CT)
                        if check_m1b(&ct_std, &crib_pos, &crib_std, &ks, is_sub, &mut v_to_p) {
                            local.m1b_std_sat += 1;
                            let mut pt = [255u8; N];
                            for pos in 0..N {
                                let c = ct_std[pos];
                                let v = if !is_sub {
                                    (c + 26 - ks[pos]) % 26
                                } else {
                                    (c + ks[pos]) % 26
                                } as usize;
                                pt[pos] = v_to_p[v];
                            }
                            let (sc, ioc, unk) = score_unknown_pt(&pt, &is_crib);
                            let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                            local.push(Hit {
                                model: "M1B_STD",
                                sign: sign_lbl,
                                base: b,
                                order: ord,
                                tap2: t2,
                                tap3: t3,
                                primer: format_primer(&ks),
                                score: sc,
                                ioc,
                                unk_known: unk,
                                pt: pt_s,
                            });
                        }

                        // Model 1B KRYPTOS (arbitrary 26! on PT, KRYPTOS on CT)
                        if check_m1b(&ct_kry, &crib_pos, &crib_std, &ks, is_sub, &mut v_to_p) {
                            local.m1b_kry_sat += 1;
                            let mut pt = [255u8; N];
                            for pos in 0..N {
                                let c = ct_kry[pos];
                                let v = if !is_sub {
                                    (c + 26 - ks[pos]) % 26
                                } else {
                                    (c + ks[pos]) % 26
                                } as usize;
                                pt[pos] = v_to_p[v];
                            }
                            let (sc, ioc, unk) = score_unknown_pt(&pt, &is_crib);
                            let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                            local.push(Hit {
                                model: "M1B_KRY",
                                sign: sign_lbl,
                                base: b,
                                order: ord,
                                tap2: t2,
                                tap3: t3,
                                primer: format_primer(&ks),
                                score: sc,
                                ioc,
                                unk_known: unk,
                                pt: pt_s,
                            });
                        }

                        // Model 2 Same-alphabet 26!
                        if check_m2(&ct_std, &crib_pos, &crib_std, &ks, is_sub, &mut parent, &mut diff) {
                            local.m2_same26_sat += 1;
                            let pt = decrypt_m2_best_comp(&ct_std, &ks, is_sub, &parent, &diff);
                            let (sc, ioc, unk) = score_unknown_pt(&pt, &is_crib);
                            let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                            local.push(Hit {
                                model: "M2_SAME26",
                                sign: sign_lbl,
                                base: b,
                                order: ord,
                                tap2: t2,
                                tap3: t3,
                                primer: format_primer(&ks),
                                score: sc,
                                ioc,
                                unk_known: unk,
                                pt: pt_s,
                            });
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
    println!("{{");
    println!("  \"n_families\": {},", n_fams);
    println!("  \"total_primers_tested\": {},", st.total_primers_tested);
    println!("  \"m1_std_sat\": {},", st.m1_std_sat);
    println!("  \"m1_kry_sat\": {},", st.m1_kry_sat);
    println!("  \"m1b_std_sat\": {},", st.m1b_std_sat);
    println!("  \"m1b_kry_sat\": {},", st.m1b_kry_sat);
    println!("  \"m2_same26_sat\": {},", st.m2_same26_sat);
    println!("  \"elapsed_s\": {:.3},", elapsed_s);
    println!("  \"top_hits\": [");
    for (hi, h) in st.top.iter().take(40).enumerate() {
        let comma = if hi + 1 < st.top.len().min(40) { "," } else { "" };
        println!(
            "    {{\"model\": \"{}\", \"sign\": \"{}\", \"base\": {}, \"order\": {}, \"tap2\": {}, \"tap3\": {}, \"primer\": \"{}\", \"score\": {:.4}, \"ioc\": {:.4}, \"unk_known\": {}, \"pt\": \"{}\"}}{}",
            h.model, h.sign, h.base, h.order, h.tap2, h.tap3, h.primer, h.score, h.ioc, h.unk_known, h.pt, comma
        );
    }
    println!("  ]");
    println!("}}");
}
