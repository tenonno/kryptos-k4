// H308: Exact Zero-Loss Verification of Composite Effective-Length Cores
//       (`98` `?`-incl `7x14/2x49`, `96` Head/Tail-1 `8x12/6x16/4x24/3x32`,
//        `93` `OBKR`/Tail-4 `3x31`, and `92` Five-`W`-Delimiters Stripped `4x23`)
//       x Dedicated Length-N' Transposition Banks (~110,000+ routes total across lengths 98,96,93,92)
//       x 4 Cipher/Fractionation Layers:
//         - Part A: Periodic & 64-Keyword Quagmire III / Hetero (`p = 1..11` Both Orders + Holdout `p = 1..5`)
//         - Part B: PT/CT-Autokey -> Trans (`L = 1..8`) & Trans -> CT-Autokey (`L = 1..10`) over ALL 26^L primers
//         - Part C: All 41 Primary-Source Running-Key Streams (`2,214,276` chars) x 832 models (`RK -> Trans`)
//         - Part D: 26-Letter Visual Digraphs (`Playfair`, `Two-Square`, `Four-Square` on `2x13` & `6x5`,
//                   exact 48-pair `96` & 46-pair `92`!) & All-26! `2x13` Coordinate Bifid (`B in {2..16, N'}`)!

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];
const QMARK: u8 = 255;

#[derive(Clone)]
struct AlphaStrip {
    name: String,
    chars: [u8; 26],
    pos_of: [u8; 26],
}

impl AlphaStrip {
    fn new(name: String, s: &str) -> Self {
        let b = s.as_bytes();
        assert_eq!(b.len(), 26);
        let mut chars = [0u8; 26];
        let mut pos_of = [0u8; 26];
        for i in 0..26 {
            let v = b[i] - b'A';
            chars[i] = v;
            pos_of[v as usize] = i as u8;
        }
        Self { name, chars, pos_of }
    }
}

#[derive(Clone)]
struct TableModel {
    desc: String,
    req_k: [[u8; 26]; 26],
    enc: [[u8; 26]; 26],
    dec_p: [[u8; 26]; 26],
}

fn build_models(strips: &[AlphaStrip]) -> (Vec<TableModel>, Vec<TableModel>, Vec<TableModel>) {
    let mut q3_128 = Vec::with_capacity(128);
    for st in strips {
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut req_k = [[0u8; 26]; 26];
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = st.chars[(sp * (st.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            q3_128.push(TableModel { desc: format!("Q3_{}_{}", st.name, s_nm), req_k, enc, dec_p });
        }
    }
    let mut hetero_4 = Vec::with_capacity(4);
    for &(ac_i, ap_i) in &[(0usize, 1usize), (1usize, 0usize)] {
        let ac = &strips[ac_i];
        let ap = &strips[ap_i];
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut req_k = [[0u8; 26]; 26];
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = ac.chars[(sp * (ap.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            hetero_4.push(TableModel { desc: format!("Het_{}_{}_{}", ac.name, ap.name, s_nm), req_k, enc, dec_p });
        }
    }
    let mut core_36 = Vec::with_capacity(36);
    core_36.extend_from_slice(&q3_128[0..32]);
    core_36.extend_from_slice(&hetero_4);

    let mut ak_16 = Vec::with_capacity(16);
    for &ac_i in &[0usize, 1usize] {
        for &ap_i in &[0usize, 1usize] {
            for &ak_i in &[0usize, 1usize] {
                let ac = &strips[ac_i];
                let ap = &strips[ap_i];
                let ak = &strips[ak_i];
                for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
                    let mut req_k = [[0u8; 26]; 26];
                    let mut enc = [[0u8; 26]; 26];
                    let mut dec_p = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for k_ch in 0..26usize {
                            let c = ac.chars[(sp * (ap.pos_of[p] as i32) + (ak.pos_of[k_ch] as i32)).rem_euclid(26) as usize];
                            enc[p][k_ch] = c;
                            dec_p[c as usize][k_ch] = p as u8;
                            req_k[p][c as usize] = k_ch as u8;
                        }
                    }
                    ak_16.push(TableModel { desc: format!("AK_{}_{}_{}_{}", ac.name, ap.name, ak.name, s_nm), req_k, enc, dec_p });
                }
            }
        }
    }
    (core_36, q3_128[32..128].to_vec(), ak_16)
}

#[derive(Clone)]
struct ShiftModel16 {
    ac_nm: &'static str,
    ap_nm: &'static str,
    sp: i32,
    sk: i32,
    req_ak: [[u8; 26]; 26],
}

fn build_16_shift_models() -> (Vec<ShiftModel16>, [u8; 26]) {
    let mut std_arr = [0u8; 26];
    for i in 0..26 { std_arr[i] = i as u8; }
    let mut kry_pos = [0u8; 26];
    for (i, b) in KRY_ALPHA.bytes().enumerate() { kry_pos[(b - b'A') as usize] = i as u8; }
    let mut out = Vec::with_capacity(16);
    for ac_k in [false, true] {
        let ac_pos = if ac_k { &kry_pos } else { &std_arr };
        let ac_nm = if ac_k { "KRY" } else { "STD" };
        for ap_k in [false, true] {
            let ap_pos = if ap_k { &kry_pos } else { &std_arr };
            let ap_nm = if ap_k { "KRY" } else { "STD" };
            for &sp in &[1i32, -1i32] {
                for &sk in &[1i32, -1i32] {
                    let mut req_ak = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for c in 0..26usize {
                            req_ak[p][c] = (sk * ((ac_pos[c] as i32) - sp * (ap_pos[p] as i32))).rem_euclid(26) as u8;
                        }
                    }
                    out.push(ShiftModel16 { ac_nm, ap_nm, sp, sk, req_ak });
                }
            }
        }
    }
    (out, kry_pos)
}

// ============================================================================
// Part D: 26-Letter Visual Digraph Tables (`2x13` & `6x5`) & All-26! `2x13` Bifid Solver
// ============================================================================

#[derive(Clone)]
struct Digraph26 {
    desc: String,
    enc: [u16; 676],
    dec: [u16; 676],
}

fn build_digraphs_256(strips: &[AlphaStrip]) -> Vec<Digraph26> {
    let mut out = Vec::new();
    for &(rows, cols, g_nm) in &[(2usize, 13usize, "2x13"), (6usize, 5usize, "6x5")] {
        let mut rl = [0usize; 8];
        let mut cl = [0usize; 16];
        for idx in 0..26 { rl[idx / cols] += 1; cl[idx % cols] += 1; }

        // 1. Playfair across first 32 strips (`32 x 2 = 64`)
        for st in &strips[0..32] {
            let mut grid = [255u8; 32];
            let mut pr = [0usize; 26];
            let mut pc = [0usize; 26];
            for idx in 0..26 {
                let ch = st.chars[idx];
                grid[idx] = ch;
                pr[ch as usize] = idx / cols;
                pc[ch as usize] = idx % cols;
            }
            let mut enc = [0u16; 676];
            let mut dec = [u16::MAX; 676];
            for p1 in 0..26usize {
                for p2 in 0..26usize {
                    let (c1_o, c2_o) = if p1 == p2 {
                        let nxt = st.chars[((st.pos_of[p1] as usize) + 1) % 26];
                        (nxt, nxt)
                    } else {
                        let (r1, c1) = (pr[p1], pc[p1]);
                        let (r2, c2) = (pr[p2], pc[p2]);
                        if r1 == r2 {
                            (grid[r1 * cols + ((c1 + 1) % rl[r1])], grid[r2 * cols + ((c2 + 1) % rl[r2])])
                        } else if c1 == c2 {
                            (grid[((r1 + 1) % cl[c1]) * cols + c1], grid[((r2 + 1) % cl[c2]) * cols + c2])
                        } else {
                            let x1 = grid[r1 * cols + c2];
                            let x2 = grid[r2 * cols + c1];
                            if x1 != 255 && x2 != 255 { (x1, x2) } else { (p2 as u8, p1 as u8) }
                        }
                    };
                    enc[p1 * 26 + p2] = ((c1_o as u16) << 8) | (c2_o as u16);
                    dec[(c1_o as usize) * 26 + (c2_o as usize)] = ((p1 as u16) << 8) | (p2 as u16);
                }
            }
            out.push(Digraph26 { desc: format!("PF_{}_{}", g_nm, st.name), enc, dec });
        }

        // 2. Horizontal Two-Square across `8 x 8 = 64` core pairs (`64 x 2 = 128`)
        for i1 in 0..8usize {
            for i2 in 0..8usize {
                let s1 = &strips[i1];
                let s2 = &strips[i2];
                let mut g1 = [255u8; 32];
                let mut g2 = [255u8; 32];
                let mut r1o = [0usize; 26];
                let mut c1o = [0usize; 26];
                let mut r2o = [0usize; 26];
                let mut c2o = [0usize; 26];
                for idx in 0..26 {
                    let a = s1.chars[idx];
                    let b = s2.chars[idx];
                    g1[idx] = a; g2[idx] = b;
                    r1o[a as usize] = idx / cols; c1o[a as usize] = idx % cols;
                    r2o[b as usize] = idx / cols; c2o[b as usize] = idx % cols;
                }
                let mut enc = [0u16; 676];
                let mut dec = [u16::MAX; 676];
                for p1 in 0..26usize {
                    for p2 in 0..26usize {
                        let (r1, c1) = (r1o[p1], c1o[p1]);
                        let (r2, c2) = (r2o[p2], c2o[p2]);
                        let x1 = g2[r1 * cols + c2];
                        let x2 = g1[r2 * cols + c1];
                        let (c1_o, c2_o) = if x1 != 255 && x2 != 255 { (x1, x2) } else { (g2[r2 * cols + c2], g1[r1 * cols + c1]) };
                        enc[p1 * 26 + p2] = ((c1_o as u16) << 8) | (c2_o as u16);
                        dec[(c1_o as usize) * 26 + (c2_o as usize)] = ((p1 as u16) << 8) | (p2 as u16);
                    }
                }
                out.push(Digraph26 { desc: format!("2SQ_{}_{}_{}", g_nm, s1.name, s2.name), enc, dec });
            }
        }

        // 3. Four-Square across `2` bases (`STD, KRY`) x `8 x 8 = 64` `(SUR, SLL)` (`128 x 2 = 256`)
        for &bi in &[0usize, 1usize] {
            let sb = &strips[bi];
            let mut rb = [0usize; 26];
            let mut cb = [0usize; 26];
            for idx in 0..26 {
                let ch = sb.chars[idx] as usize;
                rb[ch] = idx / cols;
                cb[ch] = idx % cols;
            }
            for i1 in 0..8usize {
                for i2 in 0..8usize {
                    let sur = &strips[i1];
                    let sll = &strips[i2];
                    let mut gur = [255u8; 32];
                    let mut gll = [255u8; 32];
                    for idx in 0..26 { gur[idx] = sur.chars[idx]; gll[idx] = sll.chars[idx]; }
                    let mut enc = [0u16; 676];
                    let mut dec = [u16::MAX; 676];
                    for p1 in 0..26usize {
                        for p2 in 0..26usize {
                            let (r1, c1) = (rb[p1], cb[p1]);
                            let (r2, c2) = (rb[p2], cb[p2]);
                            let x1 = gur[r1 * cols + c2];
                            let x2 = gll[r2 * cols + c1];
                            let (c1_o, c2_o) = if x1 != 255 && x2 != 255 { (x1, x2) } else { (gur[r2 * cols + c2], gll[r1 * cols + c1]) };
                            enc[p1 * 26 + p2] = ((c1_o as u16) << 8) | (c2_o as u16);
                            dec[(c1_o as usize) * 26 + (c2_o as usize)] = ((p1 as u16) << 8) | (p2 as u16);
                        }
                    }
                    let _ = rows;
                    out.push(Digraph26 { desc: format!("4SQ_{}_{}_{}_{}", g_nm, sb.name, sur.name, sll.name), enc, dec });
                }
            }
        }
    }
    out
}

#[inline(always)]
fn solve_2x13_all26fact_bool(col_eqs: &[(u8, u8); 24], row_eqs: &[(u8, u8); 24]) -> bool {
    let mut partner = [255u8; 26];
    for &(a, b) in col_eqs {
        if a == b { continue; }
        let ua = a as usize;
        let ub = b as usize;
        let pa = partner[ua];
        if pa == b { continue; }
        if pa != 255 || partner[ub] != 255 { return false; }
        partner[ua] = b;
        partner[ub] = a;
    }
    let mut parent = [0u8; 26];
    let mut parity = [0u8; 26];
    for x in 0..26 { parent[x] = x as u8; }

    fn find_s(x: usize, parent: &mut [u8; 26], parity: &mut [u8; 26]) -> (usize, u8) {
        let p = parent[x] as usize;
        if p == x { return (x, 0); }
        let (r, px) = find_s(p, parent, parity);
        parent[x] = r as u8;
        parity[x] ^= px;
        (r, parity[x])
    }

    for &(a, b) in row_eqs {
        let (ra, xa) = find_s(a as usize, &mut parent, &mut parity);
        let (rb, xb) = find_s(b as usize, &mut parent, &mut parity);
        if ra == rb { if xa != xb { return false; } }
        else { parent[ra] = rb as u8; parity[ra] = xa ^ xb; }
    }
    for a in 0..26 {
        let b = partner[a];
        if b != 255 && (a as u8) < b {
            let (ra, xa) = find_s(a, &mut parent, &mut parity);
            let (rb, xb) = find_s(b as usize, &mut parent, &mut parity);
            if ra == rb { if (xa ^ xb) != 1 { return false; } }
            else { parent[ra] = rb as u8; parity[ra] = xa ^ xb ^ 1; }
        }
    }
    let mut root_cid = [255u8; 26];
    let mut cnt0 = [0usize; 26];
    let mut cnt1 = [0usize; 26];
    let mut nc = 0usize;
    for x in 0..26 {
        let (r, cx) = find_s(x, &mut parent, &mut parity);
        if root_cid[r] == 255 { root_cid[r] = nc as u8; nc += 1; }
        let cid = root_cid[r] as usize;
        if cx == 0 { cnt0[cid] += 1; } else { cnt1[cid] += 1; }
    }
    let mut dp = 1u32;
    for q in 0..nc {
        dp = (dp << cnt0[q]) | (dp << cnt1[q]);
    }
    ((dp >> 13) & 1) != 0
}

// ============================================================================
// 60-bit Rolling Signature Join for Part C (`41-Stream Primary RK`)
//   Value stores `(core_id: 3 bits, bc_gap: 7 bits [39, 42, or 43], route_id: 18 bits, m16_id: 4 bits)` in `u32`!
// ============================================================================

const BLOOM_BITS_LOG2: usize = 24;
const BLOOM_WORDS: usize = 1usize << (BLOOM_BITS_LOG2 - 6);
const GOLDEN64: u64 = 0x9E37_79B9_7F4A_7C15;

struct MultiCoreSigJoin {
    bloom: Vec<u64>,
    // `(ene_sig, packed_info)` where `packed_info = (core_id << 28) | (bc_gap << 21) | (r_id << 4) | mi`
    entries: Vec<(u64, u64)>,
}

impl MultiCoreSigJoin {
    #[inline(always)]
    fn lookup_range(&self, sig: u64) -> &[(u64, u64)] {
        let h = (sig.wrapping_mul(GOLDEN64) >> (64 - BLOOM_BITS_LOG2)) as usize;
        if ((self.bloom[h >> 6] >> (h & 63)) & 1) == 0 {
            return &[];
        }
        let lo = self.entries.partition_point(|x| x.0 < sig);
        let mut hi = lo;
        while hi < self.entries.len() && self.entries[hi].0 == sig {
            hi += 1;
        }
        &self.entries[lo..hi]
    }
}

// ============================================================================
// Core Configuration & Precomputed Bifid / Digraph Schedules per Length `N'`
// ============================================================================

#[derive(Clone)]
struct BifidSchedN {
    desc: String,
    r_src: Vec<usize>,
    c_src: Vec<usize>,
}

fn build_bifid_scheds_for_len(n_len: usize) -> Vec<BifidSchedN> {
    let mut periods = vec![2usize, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16];
    periods.push(n_len);
    let mut out = Vec::new();
    for per in periods {
        for &(mode, m_nm) in &[(0u8, "shift_col1"), (1u8, "rev_col")] {
            let mut r_src = vec![0usize; n_len];
            let mut c_src = vec![0usize; n_len];
            let mut st = 0usize;
            while st < n_len {
                let m = per.min(n_len - st);
                for i in 0..m {
                    r_src[st + i] = st + i;
                    c_src[st + i] = if mode == 0 { st + ((i + m - 1) % m) } else { st + (m - 1 - i) };
                }
                st += m;
            }
            out.push(BifidSchedN { desc: format!("B{}_{}", per, m_nm), r_src, c_src });
        }
    }
    out
}

#[derive(Clone)]
struct RouteBankN {
    n_len: usize,
    routes: Vec<Vec<u8>>,
    inv_routes: Vec<Vec<u8>>,
    names: Vec<String>,
    bifid_scheds: Vec<BifidSchedN>,
}

impl RouteBankN {
    fn load(n_len: usize, bin_path: &str, names_path: &str) -> Self {
        let raw = fs::read(bin_path).expect("Failed to read route bin");
        let n_routes = raw.len() / n_len;
        assert_eq!(raw.len(), n_routes * n_len);
        let mut routes = Vec::with_capacity(n_routes);
        let mut inv_routes = Vec::with_capacity(n_routes);
        for r in 0..n_routes {
            let sl = &raw[(r * n_len)..((r + 1) * n_len)];
            let v = sl.to_vec();
            let mut inv = vec![255u8; n_len];
            for (u, &z) in v.iter().enumerate() {
                assert!((z as usize) < n_len && inv[z as usize] == 255, "Non-bijective route in len {}", n_len);
                inv[z as usize] = u as u8;
            }
            routes.push(v);
            inv_routes.push(inv);
        }
        let names: Vec<String> = BufReader::new(File::open(names_path).unwrap())
            .lines()
            .map(|l| l.unwrap())
            .collect();
        assert_eq!(names.len(), n_routes);
        let bifid_scheds = build_bifid_scheds_for_len(n_len);
        Self { n_len, routes, inv_routes, names, bifid_scheds }
    }
}

#[derive(Clone)]
struct HitRecord {
    core: &'static str,
    layer: &'static str,
    desc: String,
}

impl HitRecord {
    fn to_json(&self) -> String {
        format!("{{\"core\":\"{}\",\"layer\":\"{}\",\"desc\":\"{}\"}}", self.core, self.layer, self.desc)
    }
}

#[derive(Clone)]
struct JobSummary {
    id: String,
    a_periodic_q3_hits_per_core: [u64; 6],
    a_holdout_best_ene_per_core: [usize; 6],
    b_autokey_hits_per_core: [u64; 6],
    c_primary_rk_hits_per_core: [u64; 6],
    d_digraph_26_hits_per_core: [u64; 6],
    d_bifid_2x13_26fact_hits_per_core: [u64; 6],
    sample_hit: Option<HitRecord>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a_periodic_q3_hits_per_core: [0; 6],
            a_holdout_best_ene_per_core: [0; 6],
            b_autokey_hits_per_core: [0; 6],
            c_primary_rk_hits_per_core: [0; 6],
            d_digraph_26_hits_per_core: [0; 6],
            d_bifid_2x13_26fact_hits_per_core: [0; 6],
            sample_hit: None,
        }
    }

    fn to_json(&self) -> String {
        let arr_u = |a: &[u64; 6]| -> String {
            format!("[{}]", a.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
        };
        let arr_s = |a: &[usize; 6]| -> String {
            format!("[{}]", a.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
        };
        let sh = self.sample_hit.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a_periodic_q3_hits_per_core\":{},\"a_holdout_best_ene_per_core\":{},\"b_autokey_hits_per_core\":{},\"c_primary_rk_hits_per_core\":{},\"d_digraph_26_hits_per_core\":{},\"d_bifid_2x13_26fact_hits_per_core\":{},\"sample_hit\":{}}}",
            self.id,
            arr_u(&self.a_periodic_q3_hits_per_core),
            arr_s(&self.a_holdout_best_ene_per_core),
            arr_u(&self.b_autokey_hits_per_core),
            arr_u(&self.c_primary_rk_hits_per_core),
            arr_u(&self.d_digraph_26_hits_per_core),
            arr_u(&self.d_bifid_2x13_26fact_hits_per_core),
            sh,
        )
    }
}

const CORE_NAMES: [&str; 6] = [
    "Core0_98_Qmark",
    "Core1_96_DropHead1",
    "Core2_96_DropTail1",
    "Core3_93_DropOBKR",
    "Core4_93_DropTail4",
    "Core5_92_Drop5W",
];

fn extract_6_cores(ct97: &[u8; 97]) -> [Vec<u8>; 6] {
    let mut c0 = Vec::with_capacity(98);
    c0.push(QMARK);
    c0.extend_from_slice(ct97);

    let c1 = ct97[1..97].to_vec();
    let c2 = ct97[0..96].to_vec();
    let c3 = ct97[4..97].to_vec();
    let c4 = ct97[0..93].to_vec();

    let w_pos = [20usize, 36, 48, 58, 74];
    let mut c5 = Vec::with_capacity(92);
    for (idx, &v) in ct97.iter().enumerate() {
        if !w_pos.contains(&idx) {
            c5.push(v);
        }
    }
    assert_eq!(c5.len(), 92);
    [c0, c1, c2, c3, c4, c5]
}

#[inline(always)]
fn core_crib_starts(core_id: usize, u_q: usize) -> Option<(usize, usize)> {
    match core_id {
        0 => {
            if u_q < 21 {
                Some((22, 64))
            } else if (34..64).contains(&u_q) {
                Some((21, 64))
            } else if u_q >= 75 {
                Some((21, 63))
            } else {
                None
            }
        }
        1 => Some((20, 62)),
        2 => Some((21, 63)),
        3 => Some((17, 59)),
        4 => Some((21, 63)),
        _ => Some((20, 59)),
    }
}

fn solve_single_job(
    job_id: &str,
    ct97: &[u8; 97],
    banks: &[RouteBankN; 4], // `[0]=98, [1]=96, [2]=93, [3]=92`
    core_36: &[TableModel],
    extra_q3_96: &[TableModel],
    ak_16: &[TableModel],
    digraphs_448: &[Digraph26],
    prim_streams: &[(String, Vec<u8>)],
    sm16: &[ShiftModel16],
    kry_pos: &[u8; 26],
    n_threads: usize,
) -> JobSummary {
    let cores = extract_6_cores(ct97);
    let bank_idx_of_core = [0usize, 1, 1, 2, 2, 3];

    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    // Build flat `(core_id, r_id)` list across all 6 cores (~150k route tasks total!)
    let mut route_tasks: Vec<(usize, usize)> = Vec::with_capacity(160_000);
    for cid in 0..6usize {
        let nr = banks[bank_idx_of_core[cid]].routes.len();
        for r_id in 0..nr {
            route_tasks.push((cid, r_id));
        }
    }

    // Also collect `(ene_sig, packed_info)` in parallel for Part C (`41-Stream Primary RK`)!
    let rk_vecs: Vec<Mutex<Vec<(u64, u64)>>> = (0..n_threads)
        .map(|_| Mutex::new(Vec::with_capacity(500_000)))
        .collect();

    let next_rt = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_rt;
            let p_mtx = &partials[tid];
            let rk_mtx = &rk_vecs[tid];
            let tasks_ref = &route_tasks;
            let cores_ref = &cores;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut rk_loc = rk_mtx.lock().unwrap();
                let mut c_ene = [0u8; 13];
                let mut c_bc = [0u8; 11];
                let mut req_e = [0u8; 13];
                let mut req_b = [0u8; 11];
                let mut z_ene = [0usize; 13];
                let mut z_bc = [0usize; 11];

                loop {
                    let t_start = next_ref.fetch_add(128, Ordering::Relaxed);
                    if t_start >= tasks_ref.len() { break; }
                    let t_end = (t_start + 128).min(tasks_ref.len());

                    for &(cid, r_id) in &tasks_ref[t_start..t_end] {
                        let bank = &banks[bank_idx_of_core[cid]];
                        let ct_c = &cores_ref[cid];
                        let n_len = bank.n_len;
                        let rt = &bank.routes[r_id];
                        let inv_rt = &bank.inv_routes[r_id];
                        let u_q = if cid == 0 { inv_rt[0] as usize } else { usize::MAX };

                        let (ene_st, bc_st) = match core_crib_starts(cid, u_q) {
                            Some(x) => x,
                            None => continue,
                        };

                        let mut crib24: [(usize, u8); 24] = [(0, 0); 24];
                        for i in 0..13 {
                            let u = ene_st + i;
                            let z = rt[u] as usize;
                            z_ene[i] = z;
                            c_ene[i] = ct_c[z];
                            crib24[i] = (u, ENE_PT[i]);
                        }
                        for j in 0..11 {
                            let u = bc_st + j;
                            let z = rt[u] as usize;
                            z_bc[j] = z;
                            c_bc[j] = ct_c[z];
                            crib24[13 + j] = (u, BC_PT[j]);
                        }

                        // ---- Collect 60-bit ENE signature for Part C (`41-Stream Primary RK`) ----
                        let bc_gap1 = (bc_st - ene_st) as u64;
                        let bc_gap2 = if cid == 0 && (34..64).contains(&u_q) { 42u64 } else { bc_gap1 };
                        for (mi, sm) in sm16.iter().enumerate() {
                            let mut sig = 0u64;
                            let mut prev = sm.req_ak[ENE_PT[0] as usize][c_ene[0] as usize] as i32;
                            for i in 1..13 {
                                let cur = sm.req_ak[ENE_PT[i] as usize][c_ene[i] as usize] as i32;
                                sig = (sig << 5) | (((cur - prev).rem_euclid(26)) as u64);
                                prev = cur;
                            }
                            let p1 = ((cid as u64) << 30) | (bc_gap1 << 23) | ((r_id as u64) << 4) | (mi as u64);
                            rk_loc.push((sig, p1));
                            if bc_gap2 != bc_gap1 {
                                let p2 = ((cid as u64) << 30) | (bc_gap2 << 23) | ((r_id as u64) << 4) | (mi as u64);
                                rk_loc.push((sig, p2));
                            }
                        }

                        // ====================================================================
                        // PART A: Periodic & 64-Keyword Quagmire III / Hetero (`p = 1..=11`)
                        // ====================================================================
                        let q_modes: &[bool] = if cid == 0 && (34..64).contains(&u_q) { &[true, false] } else { &[true] };

                        for (mi, m) in core_36.iter().enumerate() {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                            // Order 0: `Sub -> Trans`
                            for &q_consumes in q_modes {
                                let bc_eff = if !q_consumes && cid == 0 && (34..64).contains(&u_q) { bc_st - 1 } else { bc_st };
                                'p_ord0: for p in 1..=11usize {
                                    let mut slot = [255u8; 12];
                                    for i in 0..13 {
                                        let r = (ene_st + i) % p;
                                        if slot[r] == 255 { slot[r] = req_e[i]; }
                                        else if slot[r] != req_e[i] { continue 'p_ord0; }
                                    }
                                    for j in 0..11 {
                                        let r = (bc_eff + j) % p;
                                        if slot[r] == 255 { slot[r] = req_b[j]; }
                                        else if slot[r] != req_b[j] { continue 'p_ord0; }
                                    }
                                    rep.a_periodic_q3_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartA_Periodic_SubTrans",
                                            desc: format!("{}/p={}/qstep={}/rt={}", m.desc, p, q_consumes, bank.names[r_id]),
                                        });
                                    }
                                }

                                // Holdout (`p = 1..=5`, `mi < 8`): select ONLY on `BC`, score `ENE`!
                                if mi < 8 {
                                    for p in 1..=5usize {
                                        let mut slot_b = [255u8; 8];
                                        let mut b_ok = true;
                                        for j in 0..11 {
                                            let r = (bc_eff + j) % p;
                                            if slot_b[r] == 255 { slot_b[r] = req_b[j]; }
                                            else if slot_b[r] != req_b[j] { b_ok = false; break; }
                                        }
                                        if b_ok {
                                            let mut em = 0usize;
                                            for i in 0..13 {
                                                if slot_b[(ene_st + i) % p] == req_e[i] { em += 1; }
                                            }
                                            if em > rep.a_holdout_best_ene_per_core[cid] {
                                                rep.a_holdout_best_ene_per_core[cid] = em;
                                            }
                                        }
                                    }
                                }
                            }

                            // Order 1: `Trans -> Sub` (`key_idx = z % p`)
                            'p_ord1: for p in 1..=11usize {
                                let mut slot = [255u8; 12];
                                for i in 0..13 {
                                    let r = z_ene[i] % p;
                                    if slot[r] == 255 { slot[r] = req_e[i]; }
                                    else if slot[r] != req_e[i] { continue 'p_ord1; }
                                }
                                for j in 0..11 {
                                    let r = z_bc[j] % p;
                                    if slot[r] == 255 { slot[r] = req_b[j]; }
                                    else if slot[r] != req_b[j] { continue 'p_ord1; }
                                }
                                rep.a_periodic_q3_hits_per_core[cid] += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord {
                                        core: CORE_NAMES[cid],
                                        layer: "PartA_Periodic_TransSub",
                                        desc: format!("{}/p={}/rt={}", m.desc, p, bank.names[r_id]),
                                    });
                                }
                            }
                        }

                        // Extra 96 Q3 strips (`p = 1..=10`, `Sub -> Trans`, both `?` step conventions on `cid == 0`)
                        for m in extra_q3_96 {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }
                            for &q_consumes in q_modes {
                                let bc_eff = if !q_consumes && cid == 0 && (34..64).contains(&u_q) { bc_st - 1 } else { bc_st };
                                'p_ex: for p in 1..=10usize {
                                    let mut slot = [255u8; 12];
                                    for i in 0..13 {
                                        let r = (ene_st + i) % p;
                                        if slot[r] == 255 { slot[r] = req_e[i]; }
                                        else if slot[r] != req_e[i] { continue 'p_ex; }
                                    }
                                    for j in 0..11 {
                                        let r = (bc_eff + j) % p;
                                        if slot[r] == 255 { slot[r] = req_b[j]; }
                                        else if slot[r] != req_b[j] { continue 'p_ex; }
                                    }
                                    rep.a_periodic_q3_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartA_ExtraQ3_SubTrans",
                                            desc: format!("{}/p={}/qstep={}/rt={}", m.desc, p, q_consumes, bank.names[r_id]),
                                        });
                                    }
                                }
                            }
                        }

                        // ====================================================================
                        // PART B: Autokey (`PT/CT -> Trans L=1..8` & `Trans -> CT-Autokey L=1..10`)
                        // ====================================================================
                        for m in ak_16 {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                            for l in 1..=8usize {
                                // PT-Autokey -> Trans
                                let pt_ok = (l..13).all(|i| req_e[i] == ENE_PT[i - l])
                                    && (l..11).all(|j| req_b[j] == BC_PT[j - l]);
                                if pt_ok {
                                    rep.b_autokey_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartB_PTAutokey_SubTrans",
                                            desc: format!("{}/L={}/rt={}", m.desc, l, bank.names[r_id]),
                                        });
                                    }
                                }
                                // CT-Autokey -> Trans
                                let ct_ok = (l..13).all(|i| req_e[i] == c_ene[i - l])
                                    && (l..11).all(|j| req_b[j] == c_bc[j - l]);
                                if ct_ok {
                                    rep.b_autokey_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartB_CTAutokey_SubTrans",
                                            desc: format!("{}/L={}/rt={}", m.desc, l, bank.names[r_id]),
                                        });
                                    }
                                }
                            }

                            // Trans -> CT-Autokey (`L = 1..=10`; on `cid == 0`, `'?'` at `z = 0` skipped so valid feedback for `z >= l + 1`!)
                            let min_z = if cid == 0 { 1usize } else { 0usize };
                            for l in 1..=10usize {
                                let mut ok = true;
                                for i in 0..13 {
                                    let z = z_ene[i];
                                    if z >= min_z + l && req_e[i] != ct_c[z - l] {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok { continue; }
                                for j in 0..11 {
                                    let z = z_bc[j];
                                    if z >= min_z + l && req_b[j] != ct_c[z - l] {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    rep.b_autokey_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartB_CTAutokey_TransSub",
                                            desc: format!("{}/L={}/rt={}", m.desc, l, bank.names[r_id]),
                                        });
                                    }
                                }
                            }
                        }

                        // ====================================================================
                        // PART D: 26-Letter Visual Digraphs & All-26! `2x13` Coordinate Bifid
                        //         (on clean alphabetic cores `cid in 1..6`, and `cid == 0` skipping `'?'`!)
                        // ====================================================================
                        if cid >= 1 {
                            // D1: 26-Letter Digraphs (`Digraph -> Trans` & `Trans -> Digraph`, both offsets `0` and `1`)
                            for off in 0..=1usize {
                                // Build pairs for length `n_len` with start `off`:
                                // For even `n_len` (`96, 92`) and `off == 0`: `48` / `46` exact pairs!
                                // For `off == 1` on even `n_len`: `(1,2)..(n-3,n-2)` + fixed `0` and `n-1` (or cyclic `(n-1, 0)` — let's use linear `off`, fixed `0` & remainder!).
                                'dg_sub: for dg in digraphs_448 {
                                    // Check all cribs in `Digraph -> Trans` (`mid[u] = ct_c[rt[u]]`)!
                                    for &(u, pv) in &crib24 {
                                        if u < off {
                                            if ct_c[rt[u] as usize] != pv { continue 'dg_sub; }
                                        } else {
                                            let rel = u - off;
                                            let base = off + (rel & !1usize);
                                            if base + 1 >= n_len {
                                                if ct_c[rt[u] as usize] != pv { continue 'dg_sub; }
                                            } else {
                                                let pk = dg.dec[(ct_c[rt[base] as usize] as usize) * 26 + (ct_c[rt[base + 1] as usize] as usize)];
                                                let dec_v = if (rel & 1) == 0 { (pk >> 8) as u8 } else { (pk & 0xFF) as u8 };
                                                if dec_v != pv { continue 'dg_sub; }
                                            }
                                        }
                                    }
                                    rep.d_digraph_26_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartD_Digraph26_SubTrans",
                                            desc: format!("{}/off={}/rt={}", dg.desc, off, bank.names[r_id]),
                                        });
                                    }
                                }

                                'dg_tr: for dg in digraphs_448 {
                                    // Check all cribs in `Trans -> Digraph` (`tr = Digraph^{-1}(ct_c)`, `PT[u] = tr[rt[u]]`)!
                                    for &(u, pv) in &crib24 {
                                        let z = rt[u] as usize;
                                        if z < off {
                                            if ct_c[z] != pv { continue 'dg_tr; }
                                        } else {
                                            let rel = z - off;
                                            let base = off + (rel & !1usize);
                                            if base + 1 >= n_len {
                                                if ct_c[z] != pv { continue 'dg_tr; }
                                            } else {
                                                let pk = dg.dec[(ct_c[base] as usize) * 26 + (ct_c[base + 1] as usize)];
                                                let dec_v = if (rel & 1) == 0 { (pk >> 8) as u8 } else { (pk & 0xFF) as u8 };
                                                if dec_v != pv { continue 'dg_tr; }
                                            }
                                        }
                                    }
                                    rep.d_digraph_26_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartD_Digraph26_TransSub",
                                            desc: format!("{}/off={}/rt={}", dg.desc, off, bank.names[r_id]),
                                        });
                                    }
                                }
                            }

                            // D2: All-26! Arbitrary `2x13` Coordinate Bifid (`Frac -> Trans` & `Trans -> Frac`)
                            let mut col_eqs = [(0u8, 0u8); 24];
                            let mut row_eqs = [(0u8, 0u8); 24];
                            for sch in &bank.bifid_scheds {
                                // Order 0 (`Frac -> Trans`: `mid[k] = ct_c[rt[k]]`)
                                for (ci, &(u, pv)) in crib24.iter().enumerate() {
                                    row_eqs[ci] = (pv, ct_c[rt[sch.r_src[u]] as usize]);
                                    col_eqs[ci] = (pv, ct_c[rt[sch.c_src[u]] as usize]);
                                }
                                if solve_2x13_all26fact_bool(&col_eqs, &row_eqs) {
                                    rep.d_bifid_2x13_26fact_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartD_Bifid2x13_26Fact_SubTrans",
                                            desc: format!("{}/rt={}", sch.desc, bank.names[r_id]),
                                        });
                                    }
                                }
                                // Order 1 (`Trans -> Frac`: `z = rt[u]`)
                                for (ci, &(u, pv)) in crib24.iter().enumerate() {
                                    let z = rt[u] as usize;
                                    row_eqs[ci] = (pv, ct_c[sch.r_src[z]]);
                                    col_eqs[ci] = (pv, ct_c[sch.c_src[z]]);
                                }
                                if solve_2x13_all26fact_bool(&col_eqs, &row_eqs) {
                                    rep.d_bifid_2x13_26fact_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartD_Bifid2x13_26Fact_TransSub",
                                            desc: format!("{}/rt={}", sch.desc, bank.names[r_id]),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // ========================================================================
    // PHASE 2: Part C (`41-Stream Primary Running Keys = 2.21M chars` across ALL 6 Cores!)
    // ========================================================================

    let mut all_rk_entries: Vec<(u64, u64)> = Vec::with_capacity(2_600_000);
    let mut bloom = vec![0u64; BLOOM_WORDS];
    for mtx in rk_vecs {
        let v = mtx.into_inner().unwrap();
        for &(sig, info) in &v {
            let h = (sig.wrapping_mul(GOLDEN64) >> (64 - BLOOM_BITS_LOG2)) as usize;
            bloom[h >> 6] |= 1u64 << (h & 63);
        }
        all_rk_entries.extend(v);
    }
    all_rk_entries.sort_unstable_by_key(|x| x.0);
    let multi_join = MultiCoreSigJoin { bloom, entries: all_rk_entries };

    let mut rk_chunks: Vec<(usize, usize, usize)> = Vec::new();
    for (si, (_, bytes)) in prim_streams.iter().enumerate() {
        if bytes.len() < 100 { continue; }
        let max_t = bytes.len() - 55;
        let mut st = 0usize;
        while st < max_t {
            let en = (st + 16384).min(max_t);
            rk_chunks.push((si, st, en));
            st = en;
        }
    }

    let next_rk = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_rk;
            let p_mtx = &partials[tid];
            let mj_ref = &multi_join;
            let chunks_ref = &rk_chunks;
            let cores_ref = &cores;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut vals = Vec::with_capacity(16500);

                loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= chunks_ref.len() { break; }
                    let (si, t_start, t_end) = chunks_ref[ci];
                    let (s_nm, raw) = &prim_streams[si];
                    let slen = raw.len();
                    let copy_end = (t_end + 55).min(slen);

                    for ak_k in [false, true] {
                        let ak_nm = if ak_k { "KRY" } else { "STD" };
                        vals.clear();
                        if ak_k {
                            for idx in t_start..copy_end { vals.push(kry_pos[raw[idx] as usize]); }
                        } else {
                            vals.extend_from_slice(&raw[t_start..copy_end]);
                        }
                        if vals.len() < 54 { continue; }

                        let mut sig = 0u64;
                        for k in 0..12 {
                            sig = (sig << 5) | (((vals[k + 1] as i32) - (vals[k] as i32)).rem_euclid(26) as u64);
                        }
                        let mask60 = (1u64 << 60) - 1;
                        let n_steps = t_end - t_start;

                        for off in 0..n_steps {
                            if off > 0 {
                                let diff = ((vals[off + 12] as i32) - (vals[off + 11] as i32)).rem_euclid(26) as u64;
                                sig = ((sig << 5) | diff) & mask60;
                            }
                            for &(_, info) in mj_ref.lookup_range(sig) {
                                let cid = ((info >> 30) & 0x7) as usize;
                                let bc_gap = ((info >> 23) & 0x7F) as usize;
                                let r_id = ((info >> 4) & 0x7_FFFF) as usize;
                                let mi = (info & 0xF) as usize;

                                if off + bc_gap + 10 >= vals.len() { continue; }
                                let bank = &banks[bank_idx_of_core[cid]];
                                let rt = &bank.routes[r_id];
                                let inv_rt = &bank.inv_routes[r_id];
                                let ct_c = &cores_ref[cid];
                                let u_q = if cid == 0 { inv_rt[0] as usize } else { usize::MAX };
                                let (ene_st, bc_st) = core_crib_starts(cid, u_q).unwrap();
                                let sm = &sm16[mi];

                                let req0 = sm.req_ak[ENE_PT[0] as usize][ct_c[rt[ene_st] as usize] as usize] as i32;
                                let sk_d = (req0 - (vals[off] as i32)).rem_euclid(26);
                                let mut bc_ok = true;
                                for j in 0..11 {
                                    let req_j = sm.req_ak[BC_PT[j] as usize][ct_c[rt[bc_st + j] as usize] as usize] as i32;
                                    if ((vals[off + bc_gap + j] as i32 + sk_d).rem_euclid(26)) != req_j {
                                        bc_ok = false;
                                        break;
                                    }
                                }
                                if bc_ok {
                                    rep.c_primary_rk_hits_per_core[cid] += 1;
                                    if rep.sample_hit.is_none() {
                                        let d_shift = (sm.sk * sk_d).rem_euclid(26);
                                        rep.sample_hit = Some(HitRecord {
                                            core: CORE_NAMES[cid],
                                            layer: "PartC_PrimaryRK_SubTrans",
                                            desc: format!(
                                                "{}/pos={}/gap={}/ac={}/ap={}/ak={}/sp={}/sk={}/d={}/rt={}",
                                                s_nm, t_start + off, bc_gap, sm.ac_nm, sm.ap_nm, ak_nm, sm.sp, sm.sk, d_shift, bank.names[r_id]
                                            ),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    let mut out = JobSummary::new(job_id.to_string());
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        for cid in 0..6 {
            out.a_periodic_q3_hits_per_core[cid] += loc.a_periodic_q3_hits_per_core[cid];
            if loc.a_holdout_best_ene_per_core[cid] > out.a_holdout_best_ene_per_core[cid] {
                out.a_holdout_best_ene_per_core[cid] = loc.a_holdout_best_ene_per_core[cid];
            }
            out.b_autokey_hits_per_core[cid] += loc.b_autokey_hits_per_core[cid];
            out.c_primary_rk_hits_per_core[cid] += loc.c_primary_rk_hits_per_core[cid];
            out.d_digraph_26_hits_per_core[cid] += loc.d_digraph_26_hits_per_core[cid];
            out.d_bifid_2x13_26fact_hits_per_core[cid] += loc.d_bifid_2x13_26fact_hits_per_core[cid];
        }
        if out.sample_hit.is_none() && loc.sample_hit.is_some() {
            out.sample_hit = loc.sample_hit;
        }
    }
    out
}

fn run_startup_oracles(banks: &[RouteBankN; 4], digraphs: &[Digraph26]) -> usize {
    let mut checks = 0usize;
    // 1. All route banks already verified bijective on load; count them!
    for b in banks {
        checks += b.routes.len();
    }
    // 2. Verify all 448 digraph tables are exact 676 -> 676 bijections!
    for dg in digraphs {
        for p in 0..676usize {
            let cp = dg.enc[p];
            let ci = ((cp >> 8) as usize) * 26 + ((cp & 0xFF) as usize);
            let pb = dg.dec[ci];
            assert_eq!((((pb >> 8) as usize) * 26 + ((pb & 0xFF) as usize)), p);
        }
        checks += 1;
    }
    // 3. Verify `solve_2x13_all26fact_bool` on synthetic valid & impossible `2x13` grids!
    {
        let mut col_ok = [(0u8, 0u8); 24];
        let mut row_ok = [(0u8, 0u8); 24];
        for i in 0..24 {
            // Grid = identity `0..26`: row0=`0..13`, row1=`13..26`; col `c` pairs `(c, c+13)`
            let c = (i % 13) as u8;
            col_ok[i] = (c, c + 13);
            row_ok[i] = (c, (c + 1) % 13);
        }
        assert!(solve_2x13_all26fact_bool(&col_ok, &row_ok));
        let mut row_bad = row_ok;
        row_bad[0] = (0, 13); // Contradicts `col_ok[0] = (0, 13)` (cannot share BOTH row and col when distinct!)
        assert!(!solve_2x13_all26fact_bool(&col_ok, &row_bad));
        checks += 2;
    }
    // 4. Verify `core_crib_starts` dynamic `?` preimage tracking across all 3 valid regions (`<21`, `34..64`, `>=75`) & overlap rejection!
    assert_eq!(core_crib_starts(0, 0), Some((22, 64)));
    assert_eq!(core_crib_starts(0, 45), Some((21, 64)));
    assert_eq!(core_crib_starts(0, 97), Some((21, 63)));
    assert_eq!(core_crib_starts(0, 25), None);
    assert_eq!(core_crib_starts(0, 70), None);
    checks += 5;
    checks
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut work_dir = String::new();
    let mut strips_path = String::new();
    let mut rk_list_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--work_dir" => { work_dir = args[i + 1].clone(); i += 2; }
            "--strips" => { strips_path = args[i + 1].clone(); i += 2; }
            "--rk_list" => { rk_list_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let mut strips: Vec<AlphaStrip> = Vec::new();
    for line in BufReader::new(File::open(&strips_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        strips.push(AlphaStrip::new(cols[0].to_string(), cols[1]));
    }
    assert_eq!(strips.len(), 64);

    let b98 = RouteBankN::load(98, &format!("{}/routes_98.bin", work_dir), &format!("{}/routes_98.txt", work_dir));
    let b96 = RouteBankN::load(96, &format!("{}/routes_96.bin", work_dir), &format!("{}/routes_96.txt", work_dir));
    let b93 = RouteBankN::load(93, &format!("{}/routes_93.bin", work_dir), &format!("{}/routes_93.txt", work_dir));
    let b92 = RouteBankN::load(92, &format!("{}/routes_92.bin", work_dir), &format!("{}/routes_92.txt", work_dir));
    let route_counts = [b98.routes.len(), b96.routes.len(), b93.routes.len(), b92.routes.len()];
    let banks = [b98, b96, b93, b92];

    let (core_36, extra_q3_96, ak_16) = build_models(&strips);
    let digraphs_448 = build_digraphs_256(&strips);
    let (sm16, kry_pos) = build_16_shift_models();

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&banks, &digraphs_448);
    println!(
        "  [Rust] Startup exactness oracles PASS ({} bijection checks across banks {:?} & {} digraphs in {:.3}s)",
        ora_cnt, route_counts, digraphs_448.len(), t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut prim_streams: Vec<(String, Vec<u8>)> = Vec::new();
    for line in BufReader::new(File::open(&rk_list_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let raw_txt = fs::read_to_string(cols[1]).unwrap();
        let bytes: Vec<u8> = raw_txt.trim().bytes().map(|b| b - b'A').collect();
        prim_streams.push((cols[0].to_string(), bytes));
    }

    let mut jobs: Vec<(String, [u8; 97])> = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        let mut ct = [0u8; 97];
        for (idx, b) in cols[1].bytes().enumerate() { ct[idx] = b - b'A'; }
        jobs.push((cols[0].to_string(), ct));
    }

    let t_run = Instant::now();
    let mut summaries: Vec<JobSummary> = Vec::with_capacity(jobs.len());
    for (ji, (jid, ct)) in jobs.iter().enumerate() {
        let js = solve_single_job(
            jid, ct, &banks, &core_36, &extra_q3_96, &ak_16, &digraphs_448,
            &prim_streams, &sm16, &kry_pos, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across 6 composite-length cores (98, 96x2, 93x2, 92) in {:.2}s", jobs.len(), t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"route_counts_98_96_93_92\": [{}, {}, {}, {}],", route_counts[0], route_counts[1], route_counts[2], route_counts[3]).unwrap();
    writeln!(out, "  \"n_digraph_tables\": {},", digraphs_448.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
