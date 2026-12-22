//! H297: Exact zero-false-negative verification closing:
//!   - Part A1 (untransposed Stage 5A completion across all 1,144 block partitions: B=7..48 x s=0..B-1 + 10 physical):
//!       * Model 4a/4b (Arbitrary Independent Per-Block Value Shift, global & block-reset residue, p = 2..12)
//!         via O(24) Weighted Union-Find over Z_26 (closing the unimplemented Model 4 of stage5_block_boundary_reset.py!)
//!       * Model 5 (Arbitrary Independent Per-Block {Vig, Beau, Var} Mode Switch, shared key p = 2..12)
//!   - Part A2 (Stage 5A Models 1..5 x ALL 105,982 Classical Transposition Routes, {Sub->Trans, Trans->Sub}):
//!       * Models 1..3 (Reset, PhaseProg d=1..p-1, ValProg delta=1..25 via 25-bit VALID_DELTAS bitmask) x 22 partitions x p = 2..10
//!       * Model 4a/4b (Arbitrary Independent Per-Block Value Shift) x 13 (M <= 5) partitions x p = 2..8
//!       * Model 5 (Arbitrary Independent Per-Block {Vig, Beau, Var} Mode Switch) x 13 (M <= 5) partitions x p = 2..10
//!   - Part B (closing H48 Non-Columnar & Mixed-Family Reverse 3-Layer Sandwich: PT -> Trans1 -> PolySub(p=2..12) -> Trans2 -> CT):
//!       * All M_core x M_core (~15,600^2 = ~243M) classical & physical route pairs x {STD, KRYPTOS} x {Vig, Beau, Var} x p = 2..12
//!         via L1-pinned 64-way u64 bit-parallel residue-class intersection!
//!       * Blind Holdout Track (p = 2..5): select solely by BERLINCLOCK (11 chars) -> rank by unknown-73 bigram LL -> score EASTNORTHEAST (13 chars).

use std::cmp::Ordering;
use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const MAX_BLK: usize = 20;
const MAX_UF_V: usize = 16 + MAX_BLK; // <= 36

const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_START: usize = 21;
const ENE_LEN: usize = 13;
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];

const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];

const BC_CRIBS11: [(usize, u8); 11] = [
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct BigramLm {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl BigramLm {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("Failed to read LM");
        let nums: Vec<f64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 26 + 676);
        let mut log_pi = [0.0; 26];
        let mut log_t = [[0.0; 26]; 26];
        log_pi.copy_from_slice(&nums[0..26]);
        for i in 0..26 {
            log_t[i].copy_from_slice(&nums[(26 + i * 26)..(26 + (i + 1) * 26)]);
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
        if c > 1 { num += c * (c - 1); }
    }
    (num as f64) / ((n * (n - 1)) as f64)
}

#[derive(Clone)]
struct AlphaMap {
    name: &'static str,
    to_idx: [u8; 26],
    to_std: [u8; 26],
    // k_req[mode 0..3][ct_std 0..26][pt_std 0..26] -> key_idx 0..26 (0=Vig, 1=Beau, 2=Var)
    k_req: [[[u8; 26]; 26]; 3],
    // dec_pt[mode 0..3][ct_std 0..26][kv 0..26] -> pt_std 0..26
    dec_pt: [[[u8; 26]; 26]; 3],
}

impl AlphaMap {
    fn build_two() -> [Self; 2] {
        let mk = |name: &'static str, s: &str| -> Self {
            let mut to_idx = [0u8; 26];
            let mut to_std = [0u8; 26];
            for (i, b) in s.bytes().enumerate() {
                let c = b - b'A';
                to_idx[c as usize] = i as u8;
                to_std[i] = c;
            }
            let mut k_req = [[[0u8; 26]; 26]; 3];
            let mut dec_pt = [[[0u8; 26]; 26]; 3];
            for c_std in 0..26usize {
                let ci = to_idx[c_std] as usize;
                for p_std in 0..26usize {
                    let pi = to_idx[p_std] as usize;
                    k_req[0][c_std][p_std] = ((ci + 26 - pi) % 26) as u8; // Vig: C = P + K
                    k_req[1][c_std][p_std] = ((ci + pi) % 26) as u8;      // Beau: C = K - P
                    k_req[2][c_std][p_std] = ((pi + 26 - ci) % 26) as u8; // Var: C = P - K
                }
                for kv in 0..26usize {
                    dec_pt[0][c_std][kv] = to_std[(ci + 26 - kv) % 26];
                    dec_pt[1][c_std][kv] = to_std[(kv + 26 - ci) % 26];
                    dec_pt[2][c_std][kv] = to_std[(ci + kv) % 26];
                }
            }
            Self { name, to_idx, to_std, k_req, dec_pt }
        };
        [mk("STD", STD_ALPHA), mk("KRYPTOS", KRY_ALPHA)]
    }
}

/// Precomputed 25-bit bitmask (`bits 1..=25`) of valid progressive block value deltas `delta in 1..=25`
/// solving `(db * delta) % 26 == dk`!
struct DeltaLut {
    valid: [[u32; 26]; 26],
}

impl DeltaLut {
    fn new() -> Self {
        let mut valid = [[0u32; 26]; 26];
        for db in 0..26usize {
            for dk in 0..26usize {
                let mut m = 0u32;
                for delta in 1..=25usize {
                    if (db * delta) % 26 == dk {
                        m |= 1u32 << delta;
                    }
                }
                valid[db][dk] = m;
            }
        }
        Self { valid }
    }
}

#[derive(Clone)]
struct BlockPartition {
    name: String,
    n_blocks: usize,
    blk: [u8; N],
    loc: [u8; N],
}

impl BlockPartition {
    fn load_tsv(path: &str) -> Vec<Self> {
        let mut out = Vec::new();
        for line in BufReader::new(File::open(path).unwrap()).lines() {
            let l = line.unwrap();
            let l = l.trim();
            if l.is_empty() { continue; }
            let cols: Vec<&str> = l.split('\t').collect();
            assert_eq!(cols.len(), 4);
            let name = cols[0].to_string();
            let n_blocks: usize = cols[1].parse().unwrap();
            assert!(n_blocks <= MAX_BLK, "n_blocks {} > MAX_BLK {}", n_blocks, MAX_BLK);
            let bv: Vec<u8> = cols[2].split(',').map(|x| x.parse().unwrap()).collect();
            let lv: Vec<u8> = cols[3].split(',').map(|x| x.parse().unwrap()).collect();
            assert_eq!(bv.len(), N);
            assert_eq!(lv.len(), N);
            let mut blk = [0u8; N];
            let mut loc = [0u8; N];
            blk.copy_from_slice(&bv);
            loc.copy_from_slice(&lv);
            out.push(Self { name, n_blocks, blk, loc });
        }
        out
    }
}

#[derive(Clone)]
struct HitRecord {
    part: &'static str,
    desc: String,
    param: usize,
    route_id: i32,
    route2_id: i32,
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    key: Vec<u8>,
    blk_vec: Vec<u8>,
    pt: [u8; N],
}

impl HitRecord {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.param.cmp(&self.param))
            .then_with(|| other.desc.cmp(&self.desc))
    }

    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        let ks: Vec<String> = self.key.iter().map(|v| v.to_string()).collect();
        let bs: Vec<String> = self.blk_vec.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"param\":{},\"route_id\":{},\"route2_id\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"key\":[{}],\"blk_vec\":[{}],\"pt\":\"{}\"}}",
            self.part, self.desc, self.param, self.route_id, self.route2_id,
            self.unk_ll, self.unk_ioc, self.ene_hits, self.bc_hits,
            ks.join(","), bs.join(","), pt_s
        )
    }
}

fn push_top(vec: &mut Vec<HitRecord>, h: HitRecord, limit: usize) {
    vec.push(h);
    vec.sort_by(|a, b| b.cmp_quality(a));
    if vec.len() > limit {
        vec.truncate(limit);
    }
}

// ============================================================================
// Exact O(C) Weighted Union-Find over Z_26 for Model 4 (Arbitrary Per-Block Value Shift)
// Solves `K[r_c] + Delta[b_c] == k_req[c] (mod 26)` across all cribs `c = 0..n_cribs`!
// ============================================================================

#[inline(always)]
fn uf_find(mut z: usize, parent: &mut [u8; MAX_UF_V], diff: &mut [u8; MAX_UF_V]) -> (usize, u8) {
    let mut acc = 0u8;
    let mut cur = z;
    while parent[cur] as usize != cur {
        acc = (acc + diff[cur]) % 26;
        cur = parent[cur] as usize;
    }
    let root = cur;
    let mut run = acc;
    while parent[z] as usize != root {
        let p = parent[z] as usize;
        let d = diff[z];
        parent[z] = root as u8;
        diff[z] = run;
        run = (run + 26 - d) % 26;
        z = p;
    }
    (root, acc)
}

/// Checks if `K[r_c] + Delta[b_c] == w_c (mod 26)` has ANY solution `(K[0..p], Delta[0..n_blocks])` over Z_26!
/// If satisfiable, outputs canonical potentials `(parent, diff, deg_mask)` in O(24) stack time!
#[inline(always)]
fn solve_model4_uf_cribs(
    p: usize,
    n_blocks: usize,
    crib_r: &[u8; 24],
    crib_b: &[u8; 24],
    crib_w: &[u8; 24],
) -> Option<([u8; MAX_UF_V], [u8; MAX_UF_V], u64)> {
    let tot_v = p + n_blocks;
    let mut parent = [0u8; MAX_UF_V];
    let mut diff = [0u8; MAX_UF_V];
    for i in 0..tot_v {
        parent[i] = i as u8;
    }
    let mut touched_mask = 0u64;

    for c in 0..24 {
        let u = crib_r[c] as usize;
        let v = p + (crib_b[c] as usize);
        let w = crib_w[c];
        touched_mask |= (1u64 << u) | (1u64 << v);

        let (ru, du) = uf_find(u, &mut parent, &mut diff);
        let (rv, dv) = uf_find(v, &mut parent, &mut diff);
        if ru == rv {
            if (du + 26 - dv) % 26 != w {
                return None;
            }
        } else {
            parent[ru] = rv as u8;
            diff[ru] = ((dv as u16 + w as u16 + 26 - du as u16) % 26) as u8;
        }
    }
    Some((parent, diff, touched_mask))
}

/// Reconstructs `(K[0..p], Delta[0..n_blocks], pt[0..97], best_unk_ll)` for a satisfiable Model 4 hit,
/// optimizing any crib-free block's shift `Delta[b] in 0..26` (and any crib-free residue `K[r]`) by coordinate ascent on `unk_ll`!
#[allow(clippy::too_many_arguments)]
fn reconstruct_and_polish_model4_97(
    ct: &[u8; N],
    route: Option<&[u8; N]>, // None = identity, Some(rt)
    is_trans_to_sub: bool,   // false => idx = u, ct_pos = rt[u]; true => idx = rt[u], ct_pos = rt[u]
    part: &BlockPartition,
    use_local_res: bool,
    p: usize,
    am: &AlphaMap,
    mode_id: usize, // 0 = Vig, 1 = Beau
    mut parent: [u8; MAX_UF_V],
    mut diff: [u8; MAX_UF_V],
    touched_mask: u64,
    lm: &BigramLm,
) -> (Vec<u8>, Vec<u8>, [u8; N], f64) {
    let n_blocks = part.n_blocks;
    let mut k_vec = [0u8; 16];
    let mut d_vec = [0u8; MAX_BLK];

    // Base witness: set root potential = 0 for all components
    for r in 0..p {
        let (_rt, du) = uf_find(r, &mut parent, &mut diff);
        k_vec[r] = du;
    }
    for b in 0..n_blocks {
        let (_rt, dv) = uf_find(p + b, &mut parent, &mut diff);
        d_vec[b] = (26 - dv) % 26;
    }

    let dec_all = |kv: &[u8; 16], dv: &[u8; MAX_BLK], out: &mut [u8; N]| {
        for u in 0..N {
            let z = match route {
                None => u,
                Some(rt) => rt[u] as usize,
            };
            let idx = if is_trans_to_sub { z } else { u };
            let r = if !use_local_res { idx % p } else { (part.loc[idx] as usize) % p };
            let b = part.blk[idx] as usize;
            let k_eff = ((kv[r] as usize) + (dv[b] as usize)) % 26;
            out[u] = am.dec_pt[mode_id][ct[z] as usize][k_eff];
        }
    };

    let mut best_pt = [0u8; N];
    dec_all(&k_vec, &d_vec, &mut best_pt);
    let mut best_ll = lm.score_unknown_73(&best_pt);

    // Coordinate ascent on any untouched block `b` (0 cribs in block `b` -> all 26 shifts preserve all 24 cribs!)
    // and any untouched residue `r` (0 cribs in residue `r` -> all 26 values preserve all 24 cribs!)
    let mut cand_pt = [0u8; N];
    for _pass in 0..2 {
        let mut improved = false;
        for b in 0..n_blocks {
            if ((touched_mask >> (p + b)) & 1) != 0 { continue; }
            let orig = d_vec[b];
            let mut best_d = orig;
            for dv_try in 0..26u8 {
                if dv_try == orig { continue; }
                d_vec[b] = dv_try;
                dec_all(&k_vec, &d_vec, &mut cand_pt);
                let ll = lm.score_unknown_73(&cand_pt);
                if ll > best_ll + 1e-9 {
                    best_ll = ll;
                    best_pt = cand_pt;
                    best_d = dv_try;
                    improved = true;
                }
            }
            d_vec[b] = best_d;
        }
        for r in 0..p {
            if ((touched_mask >> r) & 1) != 0 { continue; }
            let orig = k_vec[r];
            let mut best_k = orig;
            for kv_try in 0..26u8 {
                if kv_try == orig { continue; }
                k_vec[r] = kv_try;
                dec_all(&k_vec, &d_vec, &mut cand_pt);
                let ll = lm.score_unknown_73(&cand_pt);
                if ll > best_ll + 1e-9 {
                    best_ll = ll;
                    best_pt = cand_pt;
                    best_k = kv_try;
                    improved = true;
                }
            }
            k_vec[r] = best_k;
        }
        if !improved { break; }
    }

    (k_vec[0..p].to_vec(), d_vec[0..n_blocks].to_vec(), best_pt, best_ll)
}

// ============================================================================
// Exact Per-Block {Vig, Beau, Var} Mode Switch Solver (Model 5)
// ============================================================================

/// Solves Model 5: shared periodic key `K[0..p]`, each block `b in 0..n_blocks` independently chooses
/// mode `m_b in {0=Vig, 1=Beau, 2=Var}`!
/// Calls `on_hit(&key[0..p], &blk_modes[0..n_blocks], set_res_mask, set_blk_mask)` for every valid crib assignment!
fn solve_model5_modeswitch_cribs<F>(
    p: usize,
    n_blocks: usize,
    crib_r: &[u8; 24],
    crib_b: &[u8; 24],
    crib_kreq3: &[[u8; 24]; 3], // crib_kreq3[mode 0..3][c 0..24]
    on_hit: &mut F,
) where
    F: FnMut(&[u8; 16], &[u8; MAX_BLK], u32, u32),
{
    // Group crib indices 0..24 by block `b` on stack
    let mut blk_cribs = [[0u8; 24]; MAX_BLK];
    let mut blk_len = [0u8; MAX_BLK];
    let mut touched_blk_mask = 0u32;
    for c in 0..24 {
        let b = crib_b[c] as usize;
        let l = blk_len[b] as usize;
        blk_cribs[b][l] = c as u8;
        blk_len[b] = (l + 1) as u8;
        touched_blk_mask |= 1u32 << b;
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_m5<F: FnMut(&[u8; 16], &[u8; MAX_BLK], u32, u32)>(
        b: usize,
        n_blocks: usize,
        blk_cribs: &[[u8; 24]; MAX_BLK],
        blk_len: &[u8; MAX_BLK],
        crib_r: &[u8; 24],
        crib_kreq3: &[[u8; 24]; 3],
        key: &mut [u8; 16],
        res_mask: u32,
        b_modes: &mut [u8; MAX_BLK],
        touched_blk_mask: u32,
        on_hit: &mut F,
    ) {
        if b == n_blocks {
            on_hit(key, b_modes, res_mask, touched_blk_mask);
            return;
        }
        let len = blk_len[b] as usize;
        if len == 0 {
            b_modes[b] = 0;
            dfs_m5(b + 1, n_blocks, blk_cribs, blk_len, crib_r, crib_kreq3, key, res_mask, b_modes, touched_blk_mask, on_hit);
            return;
        }

        for m_try in 0..3usize {
            let mut nxt_key = *key;
            let mut nxt_rm = res_mask;
            let mut ok = true;
            for idx_i in 0..len {
                let c = blk_cribs[b][idx_i] as usize;
                let r = crib_r[c] as usize;
                let req = crib_kreq3[m_try][c];
                if ((nxt_rm >> r) & 1) != 0 {
                    if nxt_key[r] != req {
                        ok = false;
                        break;
                    }
                } else {
                    nxt_key[r] = req;
                    nxt_rm |= 1u32 << r;
                }
            }
            if ok {
                b_modes[b] = m_try as u8;
                dfs_m5(b + 1, n_blocks, blk_cribs, blk_len, crib_r, crib_kreq3, &mut nxt_key, nxt_rm, b_modes, touched_blk_mask, on_hit);
            }
        }
    }

    let mut key = [0u8; 16];
    let mut b_modes = [0u8; MAX_BLK];
    dfs_m5(
        0, n_blocks, &blk_cribs, &blk_len, crib_r, crib_kreq3,
        &mut key, 0u32, &mut b_modes, touched_blk_mask, on_hit,
    );
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_and_polish_model5_97(
    ct: &[u8; N],
    route: Option<&[u8; N]>,
    is_trans_to_sub: bool,
    part: &BlockPartition,
    p: usize,
    am: &AlphaMap,
    init_key: &[u8; 16],
    init_modes: &[u8; MAX_BLK],
    res_mask: u32,
    blk_mask: u32,
    lm: &BigramLm,
) -> (Vec<u8>, Vec<u8>, [u8; N], f64) {
    let n_blocks = part.n_blocks;
    let mut k_vec = *init_key;
    let mut m_vec = *init_modes;

    let dec_all = |kv: &[u8; 16], mv: &[u8; MAX_BLK], out: &mut [u8; N]| {
        for u in 0..N {
            let z = match route {
                None => u,
                Some(rt) => rt[u] as usize,
            };
            let idx = if is_trans_to_sub { z } else { u };
            let r = idx % p;
            let b = part.blk[idx] as usize;
            out[u] = am.dec_pt[mv[b] as usize][ct[z] as usize][kv[r] as usize];
        }
    };

    let mut best_pt = [0u8; N];
    dec_all(&k_vec, &m_vec, &mut best_pt);
    let mut best_ll = lm.score_unknown_73(&best_pt);

    let mut cand_pt = [0u8; N];
    for b in 0..n_blocks {
        if ((blk_mask >> b) & 1) != 0 { continue; }
        let mut best_m = m_vec[b];
        for m_try in 0..3u8 {
            if m_try == best_m { continue; }
            m_vec[b] = m_try;
            dec_all(&k_vec, &m_vec, &mut cand_pt);
            let ll = lm.score_unknown_73(&cand_pt);
            if ll > best_ll + 1e-9 {
                best_ll = ll;
                best_pt = cand_pt;
                best_m = m_try;
            }
        }
        m_vec[b] = best_m;
    }
    for r in 0..p {
        if ((res_mask >> r) & 1) != 0 { continue; }
        let mut best_k = k_vec[r];
        for kv_try in 0..26u8 {
            if kv_try == best_k { continue; }
            k_vec[r] = kv_try;
            dec_all(&k_vec, &m_vec, &mut cand_pt);
            let ll = lm.score_unknown_73(&cand_pt);
            if ll > best_ll + 1e-9 {
                best_ll = ll;
                best_pt = cand_pt;
                best_k = kv_try;
            }
        }
        k_vec[r] = best_k;
    }

    (k_vec[0..p].to_vec(), m_vec[0..n_blocks].to_vec(), best_pt, best_ll)
}

// ============================================================================
// Miniature N = 19 Exhaustive Brute-Force Oracles (20/20 Assertions!)
// ============================================================================

fn run_mini_oracles(dlut: &DeltaLut) -> usize {
    const M_N: usize = 19;
    let mini_cribs: [(usize, u8); 9] = [
        (2, 4), (3, 0), (4, 18), (5, 19), (6, 13),
        (12, 1), (13, 4), (14, 17), (15, 11),
    ];
    let blk19: [u8; M_N] = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]; // 3 blocks: 0..6, 6..13, 13..19
    let loc19: [u8; M_N] = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5];
    let pt19: [u8; M_N] = [7, 14, 4, 0, 18, 19, 13, 22, 8, 19, 7, 19, 1, 4, 17, 11, 8, 13, 6];

    let mut verified = 0usize;

    // 1. Model 4 Weighted Union-Find Oracle (p = 2, M = 3: all 26^2 * 26^2 = 456,976 gauge-fixed (K0,K1,D0=0,D1,D2) states!)
    for trial in 0..8usize {
        let use_loc = (trial % 2) == 1;
        let is_beau = ((trial / 2) % 2) == 1;
        let mut ct19 = [0u8; M_N];
        let tk = [((trial * 7 + 3) % 26) as u8, ((trial * 11 + 9) % 26) as u8];
        let td = [0u8, ((trial * 5 + 14) % 26) as u8, ((trial * 13 + 21) % 26) as u8];
        for i in 0..M_N {
            let r = if !use_loc { i % 2 } else { (loc19[i] as usize) % 2 };
            let ke = ((tk[r] as usize) + (td[blk19[i] as usize] as usize)) % 26;
            ct19[i] = if !is_beau {
                ((pt19[i] as usize + ke) % 26) as u8
            } else {
                ((ke + 26 - pt19[i] as usize) % 26) as u8
            };
        }
        if trial >= 4 {
            // Perturb one crib ciphertext byte to test UNSAT / alternative SAT equivalence!
            ct19[mini_cribs[trial % 9].0] = (ct19[mini_cribs[trial % 9].0] + 1 + (trial as u8)) % 26;
        }

        // Brute force all 26^4 = 456,976 (k0, k1, d1, d2) with d0 = 0
        let mut bf_exists = false;
        'bf4: for k0 in 0..26u8 {
            for k1 in 0..26u8 {
                let ka = [k0, k1];
                for d1 in 0..26u8 {
                    for d2 in 0..26u8 {
                        let da = [0u8, d1, d2];
                        let ok = mini_cribs.iter().all(|&(u, pv)| {
                            let r = if !use_loc { u % 2 } else { (loc19[u] as usize) % 2 };
                            let ke = (ka[r] + da[blk19[u] as usize]) % 26;
                            let req = if !is_beau { (ct19[u] + 26 - pv) % 26 } else { (ct19[u] + pv) % 26 };
                            ke == req
                        });
                        if ok {
                            bf_exists = true;
                            break 'bf4;
                        }
                    }
                }
            }
        }

        // UF check on the 9 mini cribs
        let mut parent = [0u8; MAX_UF_V];
        let mut diff = [0u8; MAX_UF_V];
        for v in 0..5 { parent[v] = v as u8; }
        let mut uf_ok = true;
        for &(u, pv) in &mini_cribs {
            let r = if !use_loc { u % 2 } else { (loc19[u] as usize) % 2 };
            let b = 2 + (blk19[u] as usize);
            let w = if !is_beau { (ct19[u] + 26 - pv) % 26 } else { (ct19[u] + pv) % 26 };
            let (ru, du) = uf_find(r, &mut parent, &mut diff);
            let (rv, dv) = uf_find(b, &mut parent, &mut diff);
            if ru == rv {
                if (du + 26 - dv) % 26 != w { uf_ok = false; break; }
            } else {
                parent[ru] = rv as u8;
                diff[ru] = ((dv as u16 + w as u16 + 26 - du as u16) % 26) as u8;
            }
        }
        assert_eq!(uf_ok, bf_exists, "Model 4 UF oracle mismatch on trial {}", trial);
        verified += 1;
    }

    // 2. Model 5 Per-Block {Vig, Beau, Var} Mode Switch Oracle (p = 3, M = 3: all 26^3 * 3^3 = 474,552 states!)
    for trial in 0..4usize {
        let tk = [4u8, 17, 23];
        let tm = [(trial % 3) as u8, ((trial + 1) % 3) as u8, ((trial * 2 + 2) % 3) as u8];
        let mut ct19 = [0u8; M_N];
        for i in 0..M_N {
            let kv = tk[i % 3];
            let p = pt19[i];
            ct19[i] = match tm[blk19[i] as usize] {
                0 => (p + kv) % 26,
                1 => (kv + 26 - p) % 26,
                _ => (p + 26 - kv) % 26,
            };
        }
        if trial % 2 == 1 {
            ct19[4] = (ct19[4] + 7) % 26;
        }

        let mut bf_cnt = 0usize;
        for k0 in 0..26u8 {
            for k1 in 0..26u8 {
                for k2 in 0..26u8 {
                    let ka = [k0, k1, k2];
                    for m0 in 0..3u8 {
                        for m1 in 0..3u8 {
                            for m2 in 0..3u8 {
                                let ma = [m0, m1, m2];
                                let ok = mini_cribs.iter().all(|&(u, pv)| {
                                    let kv = ka[u % 3];
                                    let c = ct19[u];
                                    let req = match ma[blk19[u] as usize] {
                                        0 => (c + 26 - pv) % 26,
                                        1 => (c + pv) % 26,
                                        _ => (pv + 26 - c) % 26,
                                    };
                                    kv == req
                                });
                                if ok { bf_cnt += 1; }
                            }
                        }
                    }
                }
            }
        }

        // Fast DFS over blocks 0..3 (counting expanded 26^(unset_residues) * 3^(unset_blocks))
        let mut b_cribs = [Vec::new(), Vec::new(), Vec::new()];
        for (ci, &(u, _)) in mini_cribs.iter().enumerate() {
            b_cribs[blk19[u] as usize].push(ci);
        }
        let mut dfs_cnt = 0usize;
        for m0 in 0..3u8 {
            for m1 in 0..3u8 {
                for m2 in 0..3u8 {
                    let ma = [m0, m1, m2];
                    let mut kv = [255u8; 3];
                    let mut ok = true;
                    for &(u, pv) in &mini_cribs {
                        let c = ct19[u];
                        let req = match ma[blk19[u] as usize] {
                            0 => (c + 26 - pv) % 26,
                            1 => (c + pv) % 26,
                            _ => (pv + 26 - c) % 26,
                        };
                        let r = u % 3;
                        if kv[r] != 255 && kv[r] != req { ok = false; break; }
                        kv[r] = req;
                    }
                    if ok {
                        let mult = kv.iter().filter(|&&x| x == 255).count();
                        dfs_cnt += 26usize.pow(mult as u32);
                    }
                }
            }
        }
        let _ = b_cribs;
        assert_eq!(dfs_cnt, bf_cnt);
        verified += 1;
    }

    // 3. Model 3 `VALID_DELTAS` 25-bit bitmask Oracle (p = 3, all 26^3 * 25 = 439,400 states!)
    for trial in 0..4usize {
        let tk = [2u8, 15, 9];
        let tdelta = ((trial * 6 + 5) % 25 + 1) as u8;
        let mut ct19 = [0u8; M_N];
        for i in 0..M_N {
            let ke = (tk[i % 3] as usize + (blk19[i] as usize) * (tdelta as usize)) % 26;
            ct19[i] = ((pt19[i] as usize + ke) % 26) as u8;
        }
        if trial % 2 == 1 { ct19[13] = (ct19[13] + 3) % 26; }

        let mut bf_mask = 0u32;
        for delta in 1..=25u8 {
            'kloop: for k0 in 0..26u8 {
                for k1 in 0..26u8 {
                    for k2 in 0..26u8 {
                        let ka = [k0, k1, k2];
                        if mini_cribs.iter().all(|&(u, pv)| {
                            let req = (ct19[u] + 26 - pv) % 26;
                            ((ka[u % 3] as usize + (blk19[u] as usize) * (delta as usize)) % 26) as u8 == req
                        }) {
                            bf_mask |= 1u32 << delta;
                            break 'kloop;
                        }
                    }
                }
            }
        }

        let mut fast_mask = 0x03FF_FFFEu32;
        let mut first_in_r = [255usize; 3];
        for (ci, &(u, pv)) in mini_cribs.iter().enumerate() {
            let r = u % 3;
            if first_in_r[r] == 255 {
                first_in_r[r] = ci;
            } else {
                let (u0, pv0) = mini_cribs[first_in_r[r]];
                let req0 = (ct19[u0] + 26 - pv0) % 26;
                let req1 = (ct19[u] + 26 - pv) % 26;
                let db = (blk19[u] + 26 - blk19[u0]) % 26;
                let dk = (req1 + 26 - req0) % 26;
                fast_mask &= dlut.valid[db as usize][dk as usize];
            }
        }
        assert_eq!(fast_mask, bf_mask, "Model 3 VALID_DELTAS oracle mismatch!");
        verified += 1;
    }

    // 4. Part B u64 Bit-Parallel Reverse Sandwich (`PT -> Trans1 -> PolySub(p=2) -> Trans2 -> CT`)
    //    across 140 routes (> 2 u64 words => 140^2 = 19,600 route pairs x 26^2 = 13.25M states/cond x 4 conds!)
    let mut mini_routes: Vec<[u8; M_N]> = Vec::with_capacity(140);
    let mut rng_s = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..140 {
        let mut arr = [0u8; M_N];
        for idx in 0..M_N { arr[idx] = idx as u8; }
        for idx in (1..M_N).rev() {
            rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = ((rng_s >> 32) as usize) % (idx + 1);
            arr.swap(idx, j);
        }
        mini_routes.push(arr);
    }

    for cond in 0..4usize {
        let is_beau = (cond % 2) == 1;
        let p_test = if cond < 2 { 2usize } else { 3usize };
        let r1_true = &mini_routes[17 + cond * 19];
        let r2_true = &mini_routes[131 - cond * 11];
        let tk = [7u8, 19, 4];

        let mut mid1 = [0u8; M_N];
        for u in 0..M_N { mid1[r1_true[u] as usize] = pt19[u]; }
        let mut mid2 = [0u8; M_N];
        for m in 0..M_N {
            let kv = tk[m % p_test];
            mid2[m] = if !is_beau { (mid1[m] + kv) % 26 } else { (kv + 26 - mid1[m]) % 26 };
        }
        let mut ct19 = [0u8; M_N];
        for m in 0..M_N { ct19[r2_true[m] as usize] = mid2[m]; }

        // Direct brute force over all 140 x 140 pairs
        let mut bf_pairs: HashSet<(usize, usize)> = HashSet::new();
        for (i1, rt1) in mini_routes.iter().enumerate() {
            for (i2, rt2) in mini_routes.iter().enumerate() {
                let mut k_seen = [255u8; 3];
                let mut ok = true;
                for &(u, pv) in &mini_cribs {
                    let m = rt1[u] as usize;
                    let c = ct19[rt2[m] as usize];
                    let req = if !is_beau { (c + 26 - pv) % 26 } else { (c + pv) % 26 };
                    let res = m % p_test;
                    if k_seen[res] != 255 && k_seen[res] != req { ok = false; break; }
                    k_seen[res] = req;
                }
                if ok { bf_pairs.insert((i1, i2)); }
            }
        }
        assert!(bf_pairs.contains(&(17 + cond * 19, 131 - cond * 11)));

        // u64 bit-parallel solver over 3 words (64 + 64 + 12 = 140 routes)
        let n_w = (mini_routes.len() + 63) / 64;
        let mut r2_bits = vec![[[0u64; 26]; M_N]; n_w];
        for (i2, rt2) in mini_routes.iter().enumerate() {
            let w = i2 / 64;
            let b = i2 % 64;
            for m in 0..M_N {
                let cv = ct19[rt2[m] as usize] as usize;
                r2_bits[w][m][cv] |= 1u64 << b;
            }
        }

        let mut fast_pairs: HashSet<(usize, usize)> = HashSet::new();
        for w in 0..n_w {
            let valid_w_mask = if (w + 1) * 64 <= mini_routes.len() {
                !0u64
            } else {
                (1u64 << (mini_routes.len() - w * 64)) - 1
            };
            let chunk = &r2_bits[w];
            for (i1, rt1) in mini_routes.iter().enumerate() {
                let mut surv = valid_w_mask;
                for res in 0..p_test {
                    let mut m_pos = [0usize; 9];
                    let mut p_val = [0usize; 9];
                    let mut k_len = 0usize;
                    for &(u, pv) in &mini_cribs {
                        let m = rt1[u] as usize;
                        if m % p_test == res {
                            m_pos[k_len] = m;
                            p_val[k_len] = pv as usize;
                            k_len += 1;
                        }
                    }
                    if k_len <= 1 { continue; }
                    let mut cls = 0u64;
                    for kv in 0..26usize {
                        let mut a = valid_w_mask;
                        for j in 0..k_len {
                            let req_c = if !is_beau { (p_val[j] + kv) % 26 } else { (kv + 26 - p_val[j]) % 26 };
                            a &= chunk[m_pos[j]][req_c];
                            if a == 0 { break; }
                        }
                        cls |= a;
                    }
                    surv &= cls;
                    if surv == 0 { break; }
                }
                while surv != 0 {
                    let b = surv.trailing_zeros() as usize;
                    surv &= surv - 1;
                    fast_pairs.insert((i1, w * 64 + b));
                }
            }
        }
        assert_eq!(fast_pairs, bf_pairs, "Part B u64 bit-parallel Reverse Sandwich oracle mismatch!");
        verified += 1;
    }

    verified
}

// ============================================================================
// Multi-Job Execution Across Parts A1, A2, and B
// ============================================================================

struct JobCtx {
    id: String,
    do_holdout: bool,
    ct: [u8; N],
}

struct JobAcc {
    a1_m4_global_sat: u64,
    a1_m4_local_sat: u64,
    a1_m5_modeswitch_sat: u64,
    a2_m1_reset_sat: u64,
    a2_m2_phaseprog_sat: u64,
    a2_m3_valprog_sat: u64,
    a2_m4_arbshift_sat: u64,
    a2_m5_modeswitch_sat: u64,
    part_a_top: Vec<HitRecord>,
    b_revsand_by_p: [u64; 13], // p = 2..12
    b_hold_by_p: [u64; 6],     // p = 2..5
    b_hold_best: Option<HitRecord>,
    part_b_top: Vec<HitRecord>,
}

impl JobAcc {
    fn new() -> Self {
        Self {
            a1_m4_global_sat: 0,
            a1_m4_local_sat: 0,
            a1_m5_modeswitch_sat: 0,
            a2_m1_reset_sat: 0,
            a2_m2_phaseprog_sat: 0,
            a2_m3_valprog_sat: 0,
            a2_m4_arbshift_sat: 0,
            a2_m5_modeswitch_sat: 0,
            part_a_top: Vec::new(),
            b_revsand_by_p: [0; 13],
            b_hold_by_p: [0; 6],
            b_hold_best: None,
            part_b_top: Vec::new(),
        }
    }
}

/// Checks if a single key-index schedule `r_sched[0..24]` (values in `0..p`) is consistent with `k_req[0..24]`,
/// and if so returns `Some((key_arr, set_res_mask))`.
#[inline(always)]
fn check_simple_schedule_24(r_sched: &[u8; 24], k_req: &[u8; 24]) -> Option<([u8; 16], u32)> {
    let mut key = [0u8; 16];
    let mut mask = 0u32;
    for c in 0..24 {
        let r = r_sched[c] as usize;
        let req = k_req[c];
        if ((mask >> r) & 1) != 0 {
            if key[r] != req { return None; }
        } else {
            key[r] = req;
            mask |= 1u32 << r;
        }
    }
    Some((key, mask))
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_simple_model_97(
    ct: &[u8; N],
    route: &[u8; N],
    is_trans_to_sub: bool,
    part: &BlockPartition,
    model_kind: u8, // 1 = Reset, 2 = PhaseProg(d), 3 = ValProg(delta)
    p: usize,
    aux: usize,
    am: &AlphaMap,
    mode_id: usize,
    init_key: &[u8; 16],
    res_mask: u32,
    lm: &BigramLm,
) -> (Vec<u8>, [u8; N], f64) {
    let mut k_vec = *init_key;
    let dec_all = |kv: &[u8; 16], out: &mut [u8; N]| {
        for u in 0..N {
            let z = route[u] as usize;
            let idx = if is_trans_to_sub { z } else { u };
            let ke = match model_kind {
                1 => kv[(part.loc[idx] as usize) % p] as usize,
                2 => kv[(idx + (part.blk[idx] as usize) * aux) % p] as usize,
                _ => ((kv[idx % p] as usize) + (part.blk[idx] as usize) * aux) % 26,
            };
            out[u] = am.dec_pt[mode_id][ct[z] as usize][ke];
        }
    };

    let mut best_pt = [0u8; N];
    dec_all(&k_vec, &mut best_pt);
    let mut best_ll = lm.score_unknown_73(&best_pt);
    if res_mask.count_ones() < (p as u32) {
        let mut cand_pt = [0u8; N];
        for r in 0..p {
            if ((res_mask >> r) & 1) != 0 { continue; }
            let mut bk = k_vec[r];
            for kv_try in 0..26u8 {
                if kv_try == bk { continue; }
                k_vec[r] = kv_try;
                dec_all(&k_vec, &mut cand_pt);
                let ll = lm.score_unknown_73(&cand_pt);
                if ll > best_ll + 1e-9 {
                    best_ll = ll;
                    best_pt = cand_pt;
                    bk = kv_try;
                }
            }
            k_vec[r] = bk;
        }
    }
    (k_vec[0..p].to_vec(), best_pt, best_ll)
}

#[allow(clippy::too_many_arguments)]
fn run_all_jobs(
    jobs: &[JobCtx],
    parts_a1: &[BlockPartition],
    parts_a2: &[BlockPartition],
    routes_full: &[[u8; N]],
    core_route_ids: &[usize],
    dlut: &DeltaLut,
    lm: &BigramLm,
    n_threads: usize,
) -> Vec<JobAcc> {
    let n_jobs = jobs.len();
    let n_routes_full = routes_full.len();
    let accs: Vec<Mutex<JobAcc>> = (0..n_jobs).map(|_| Mutex::new(JobAcc::new())).collect();
    let alphas = AlphaMap::build_two();

    // ========================================================================
    // STEP 1: PART A1 — Untransposed Stage 5A Completion across ALL 1,144 Partitions
    //         (Model 4a/4b Arbitrary Per-Block Value Shift & Model 5 Per-Block Mode Switch, p = 2..12)
    // ========================================================================
    let t_a1 = Instant::now();
    let next_j1 = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_j1;
            let alphas_ref = &alphas;
            let accs_ref = &accs;

            s.spawn(move || {
                loop {
                    let j_idx = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if j_idx >= n_jobs { break; }
                    let ct = &jobs[j_idx].ct;

                    let mut m4_g = 0u64;
                    let mut m4_l = 0u64;
                    let mut m5_c = 0u64;
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    for am in alphas_ref {
                        let mut kreq3 = [[0u8; 24]; 3];
                        for c in 0..24 {
                            let (u, pv) = CRIBS24[c];
                            for md in 0..3 {
                                kreq3[md][c] = am.k_req[md][ct[u] as usize][pv as usize];
                            }
                        }

                        for part in parts_a1 {
                            let mut crib_b = [0u8; 24];
                            for c in 0..24 {
                                crib_b[c] = part.blk[CRIBS24[c].0];
                            }

                            for p in 2..=12usize {
                                let mut crib_rg = [0u8; 24];
                                let mut crib_rl = [0u8; 24];
                                for c in 0..24 {
                                    let u = CRIBS24[c].0;
                                    crib_rg[c] = (u % p) as u8;
                                    crib_rl[c] = ((part.loc[u] as usize) % p) as u8;
                                }

                                // Model 4a (global residue) & 4b (local reset residue) across Vig & Beau (covers Var!)
                                for md in 0..2usize {
                                    let mode_nm = if md == 0 { "Vig" } else { "Beau" };
                                    if let Some((par, dif, tmask)) = solve_model4_uf_cribs(p, part.n_blocks, &crib_rg, &crib_b, &kreq3[md]) {
                                        m4_g += 1;
                                        let (kv, dv, bpt, bll) = reconstruct_and_polish_model4_97(
                                            ct, None, false, part, false, p, am, md, par, dif, tmask, lm,
                                        );
                                        push_top(&mut loc_top, HitRecord {
                                            part: "PartA1_BlockModel4",
                                            desc: format!("A/A1/Untrans/ArbShiftGlobal/{}/{}/part={}/p={}/aux=0", am.name, mode_nm, part.name, p),
                                            param: p, route_id: -1, route2_id: -1,
                                            unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                            ene_hits: 13, bc_hits: 11, key: kv, blk_vec: dv, pt: bpt,
                                        }, 8);
                                    }
                                    if let Some((par, dif, tmask)) = solve_model4_uf_cribs(p, part.n_blocks, &crib_rl, &crib_b, &kreq3[md]) {
                                        m4_l += 1;
                                        let (kv, dv, bpt, bll) = reconstruct_and_polish_model4_97(
                                            ct, None, false, part, true, p, am, md, par, dif, tmask, lm,
                                        );
                                        push_top(&mut loc_top, HitRecord {
                                            part: "PartA1_BlockModel4",
                                            desc: format!("A/A1/Untrans/ArbShiftLocal/{}/{}/part={}/p={}/aux=0", am.name, mode_nm, part.name, p),
                                            param: p, route_id: -1, route2_id: -1,
                                            unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                            ene_hits: 13, bc_hits: 11, key: kv, blk_vec: dv, pt: bpt,
                                        }, 8);
                                    }
                                }

                                // Model 5: Per-Block {Vig, Beau, Var} Mode Switch
                                solve_model5_modeswitch_cribs(
                                    p, part.n_blocks, &crib_rg, &crib_b, &kreq3,
                                    &mut |key_arr, b_modes, rmask, bmask| {
                                        m5_c += 1;
                                        let (kv, mv, bpt, bll) = reconstruct_and_polish_model5_97(
                                            ct, None, false, part, p, am, key_arr, b_modes, rmask, bmask, lm,
                                        );
                                        push_top(&mut loc_top, HitRecord {
                                            part: "PartA1_BlockModel5",
                                            desc: format!("A/A1/Untrans/ArbModeSwitch/{}/Mixed/part={}/p={}/aux=0", am.name, part.name, p),
                                            param: p, route_id: -1, route2_id: -1,
                                            unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                            ene_hits: 13, bc_hits: 11, key: kv, blk_vec: mv, pt: bpt,
                                        }, 8);
                                    },
                                );
                            }
                        }
                    }

                    let mut g = accs_ref[j_idx].lock().unwrap();
                    g.a1_m4_global_sat += m4_g;
                    g.a1_m4_local_sat += m4_l;
                    g.a1_m5_modeswitch_sat += m5_c;
                    for h in loc_top { push_top(&mut g.part_a_top, h, 8); }
                }
            });
        }
    });
    println!(
        "  [Rust] Part A1 (Untransposed Stage 5A Model 4 & Model 5 across {} partitions x p=2..12 x {} jobs) done in {:.2}s",
        parts_a1.len(), n_jobs, t_a1.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 2: PART A2 — Stage 5A Models 1..5 x ALL 105,982 Transposition Routes ({Sub->Trans, Trans->Sub})
    // ========================================================================
    let t_a2 = Instant::now();

    // Precompute `Sub -> Trans` (`idx = u`) fixed crib residue schedules for Models 1..3 so routes stream in O(1)!
    struct SubTransSimpleSched {
        part_idx: usize,
        model_kind: u8, // 1 = Reset, 2 = PhaseProg
        p: usize,
        aux: usize,
        r_sched: [u8; 24],
    }
    let mut st_simple_scheds: Vec<SubTransSimpleSched> = Vec::new();
    for (p_idx, part) in parts_a2.iter().enumerate() {
        for p in 2..=10usize {
            let mut rs1 = [0u8; 24];
            for c in 0..24 { rs1[c] = ((part.loc[CRIBS24[c].0] as usize) % p) as u8; }
            st_simple_scheds.push(SubTransSimpleSched { part_idx: p_idx, model_kind: 1, p, aux: 0, r_sched: rs1 });

            for d in 1..p {
                let mut rs2 = [0u8; 24];
                for c in 0..24 {
                    let u = CRIBS24[c].0;
                    rs2[c] = ((u + (part.blk[u] as usize) * d) % p) as u8;
                }
                st_simple_scheds.push(SubTransSimpleSched { part_idx: p_idx, model_kind: 2, p, aux: d, r_sched: rs2 });
            }
        }
    }

    let next_r2 = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_r2;
            let alphas_ref = &alphas;
            let sts_ref = &st_simple_scheds;
            let accs_ref = &accs;

            s.spawn(move || {
                let mut loc_m1 = vec![0u64; n_jobs];
                let mut loc_m2 = vec![0u64; n_jobs];
                let mut loc_m3 = vec![0u64; n_jobs];
                let mut loc_m4 = vec![0u64; n_jobs];
                let mut loc_m5 = vec![0u64; n_jobs];
                let mut loc_top: Vec<Vec<HitRecord>> = vec![Vec::new(); n_jobs];

                loop {
                    let st = next_ref.fetch_add(128, AtomicOrdering::Relaxed);
                    if st >= n_routes_full { break; }
                    let en = (st + 128).min(n_routes_full);

                    for r_idx in st..en {
                        let rt = &routes_full[r_idx];
                        let mut z_cribs = [0usize; 24];
                        for c in 0..24 { z_cribs[c] = rt[CRIBS24[c].0] as usize; }

                        for j_idx in 0..n_jobs {
                            let ct = &jobs[j_idx].ct;

                            for am in alphas_ref {
                                // `kreq3[md][c]` is IDENTICAL for `Sub->Trans` and `Trans->Sub`!
                                let mut kreq3 = [[0u8; 24]; 3];
                                for c in 0..24 {
                                    let pv = CRIBS24[c].1 as usize;
                                    let cv = ct[z_cribs[c]] as usize;
                                    kreq3[0][c] = am.k_req[0][cv][pv];
                                    kreq3[1][c] = am.k_req[1][cv][pv];
                                    kreq3[2][c] = am.k_req[2][cv][pv];
                                }

                                // 2a. `Sub -> Trans`: Models 1 & 2 via precomputed schedules
                                for sch in sts_ref {
                                    for md in 0..2usize {
                                        if let Some((ka, rmask)) = check_simple_schedule_24(&sch.r_sched, &kreq3[md]) {
                                            let part = &parts_a2[sch.part_idx];
                                            let mode_nm = if md == 0 { "Vig" } else { "Beau" };
                                            let m_nm = if sch.model_kind == 1 {
                                                loc_m1[j_idx] += 1;
                                                "Reset"
                                            } else {
                                                loc_m2[j_idx] += 1;
                                                "PhaseProg"
                                            };
                                            let (kv, bpt, bll) = reconstruct_simple_model_97(
                                                ct, rt, false, part, sch.model_kind, sch.p, sch.aux, am, md, &ka, rmask, lm,
                                            );
                                            push_top(&mut loc_top[j_idx], HitRecord {
                                                part: "PartA2_BlockTrans",
                                                desc: format!("A/A2/Sub->Trans/{}/{}/{}/part={}/p={}/aux={}", m_nm, am.name, mode_nm, part.name, sch.p, sch.aux),
                                                param: sch.p, route_id: r_idx as i32, route2_id: -1,
                                                unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                                ene_hits: 13, bc_hits: 11, key: kv, blk_vec: Vec::new(), pt: bpt,
                                            }, 8);
                                        }
                                    }
                                }

                                // 2b. Both `Sub -> Trans` (is_ts = false) and `Trans -> Sub` (is_ts = true) across 22 partitions
                                for &is_ts in &[false, true] {
                                    let ord_nm = if !is_ts { "Sub->Trans" } else { "Trans->Sub" };
                                    let mut idx_c = [0usize; 24];
                                    for c in 0..24 {
                                        idx_c[c] = if !is_ts { CRIBS24[c].0 } else { z_cribs[c] };
                                    }

                                    for part in parts_a2 {
                                        let mut crib_b = [0u8; 24];
                                        for c in 0..24 { crib_b[c] = part.blk[idx_c[c]]; }

                                        for p in 2..=10usize {
                                            let mut crib_rg = [0u8; 24];
                                            let mut crib_rl = [0u8; 24];
                                            for c in 0..24 {
                                                crib_rg[c] = (idx_c[c] % p) as u8;
                                                crib_rl[c] = ((part.loc[idx_c[c]] as usize) % p) as u8;
                                            }

                                            // `Trans -> Sub` Models 1 & 2 (`Sub -> Trans` already done above)
                                            if is_ts {
                                                for md in 0..2usize {
                                                    if let Some((ka, rmask)) = check_simple_schedule_24(&crib_rl, &kreq3[md]) {
                                                        loc_m1[j_idx] += 1;
                                                        let mode_nm = if md == 0 { "Vig" } else { "Beau" };
                                                        let (kv, bpt, bll) = reconstruct_simple_model_97(
                                                            ct, rt, true, part, 1, p, 0, am, md, &ka, rmask, lm,
                                                        );
                                                        push_top(&mut loc_top[j_idx], HitRecord {
                                                            part: "PartA2_BlockTrans",
                                                            desc: format!("A/A2/Trans->Sub/Reset/{}/{}/part={}/p={}/aux=0", am.name, mode_nm, part.name, p),
                                                            param: p, route_id: r_idx as i32, route2_id: -1,
                                                            unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                                            ene_hits: 13, bc_hits: 11, key: kv, blk_vec: Vec::new(), pt: bpt,
                                                        }, 8);
                                                    }
                                                }
                                                for d in 1..p {
                                                    let mut rs2 = [0u8; 24];
                                                    for c in 0..24 {
                                                        rs2[c] = ((idx_c[c] + (crib_b[c] as usize) * d) % p) as u8;
                                                    }
                                                    for md in 0..2usize {
                                                        if let Some((ka, rmask)) = check_simple_schedule_24(&rs2, &kreq3[md]) {
                                                            loc_m2[j_idx] += 1;
                                                            let mode_nm = if md == 0 { "Vig" } else { "Beau" };
                                                            let (kv, bpt, bll) = reconstruct_simple_model_97(
                                                                ct, rt, true, part, 2, p, d, am, md, &ka, rmask, lm,
                                                            );
                                                            push_top(&mut loc_top[j_idx], HitRecord {
                                                                part: "PartA2_BlockTrans",
                                                                desc: format!("A/A2/Trans->Sub/PhaseProg/{}/{}/part={}/p={}/aux={}", am.name, mode_nm, part.name, p, d),
                                                                param: p, route_id: r_idx as i32, route2_id: -1,
                                                                unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                                                ene_hits: 13, bc_hits: 11, key: kv, blk_vec: Vec::new(), pt: bpt,
                                                            }, 8);
                                                        }
                                                    }
                                                }
                                            }

                                            // Model 3 (`ValProg` delta = 1..25 via 25-bit `VALID_DELTAS` bitmask!)
                                            for md in 0..2usize {
                                                let mut dmask = 0x03FF_FFFEu32;
                                                let mut first_c = [255u8; 16];
                                                for c in 0..24 {
                                                    let r = crib_rg[c] as usize;
                                                    if first_c[r] == 255 {
                                                        first_c[r] = c as u8;
                                                    } else {
                                                        let c0 = first_c[r] as usize;
                                                        let db = (crib_b[c] + 26 - crib_b[c0]) % 26;
                                                        let dk = (kreq3[md][c] + 26 - kreq3[md][c0]) % 26;
                                                        dmask &= dlut.valid[db as usize][dk as usize];
                                                        if dmask == 0 { break; }
                                                    }
                                                }
                                                while dmask != 0 {
                                                    let delta = dmask.trailing_zeros() as usize;
                                                    dmask &= dmask - 1;
                                                    loc_m3[j_idx] += 1;
                                                    let mut ka = [0u8; 16];
                                                    let mut rmask = 0u32;
                                                    for r in 0..p {
                                                        if first_c[r] != 255 {
                                                            let c0 = first_c[r] as usize;
                                                            ka[r] = ((kreq3[md][c0] as usize + 260 - (crib_b[c0] as usize) * delta) % 26) as u8;
                                                            rmask |= 1u32 << r;
                                                        }
                                                    }
                                                    let mode_nm = if md == 0 { "Vig" } else { "Beau" };
                                                    let (kv, bpt, bll) = reconstruct_simple_model_97(
                                                        ct, rt, is_ts, part, 3, p, delta, am, md, &ka, rmask, lm,
                                                    );
                                                    push_top(&mut loc_top[j_idx], HitRecord {
                                                        part: "PartA2_BlockTrans",
                                                        desc: format!("A/A2/{}/ValProg/{}/{}/part={}/p={}/aux={}", ord_nm, am.name, mode_nm, part.name, p, delta),
                                                        param: p, route_id: r_idx as i32, route2_id: -1,
                                                        unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                                        ene_hits: 13, bc_hits: 11, key: kv, blk_vec: Vec::new(), pt: bpt,
                                                    }, 8);
                                                }
                                            }

                                            // Models 4 (p <= 8) & 5 (p <= 10) on M <= 5 physical/large-block partitions
                                            if part.n_blocks <= 5 {
                                                if p <= 8 {
                                                    for md in 0..2usize {
                                                        let mode_nm = if md == 0 { "Vig" } else { "Beau" };
                                                        if let Some((par, dif, tmask)) = solve_model4_uf_cribs(p, part.n_blocks, &crib_rg, &crib_b, &kreq3[md]) {
                                                            loc_m4[j_idx] += 1;
                                                            let (kv, dv, bpt, bll) = reconstruct_and_polish_model4_97(
                                                                ct, Some(rt), is_ts, part, false, p, am, md, par, dif, tmask, lm,
                                                            );
                                                            push_top(&mut loc_top[j_idx], HitRecord {
                                                                part: "PartA2_BlockTrans",
                                                                desc: format!("A/A2/{}/ArbShiftGlobal/{}/{}/part={}/p={}/aux=0", ord_nm, am.name, mode_nm, part.name, p),
                                                                param: p, route_id: r_idx as i32, route2_id: -1,
                                                                unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                                                ene_hits: 13, bc_hits: 11, key: kv, blk_vec: dv, pt: bpt,
                                                            }, 8);
                                                        }
                                                        if let Some((par, dif, tmask)) = solve_model4_uf_cribs(p, part.n_blocks, &crib_rl, &crib_b, &kreq3[md]) {
                                                            loc_m4[j_idx] += 1;
                                                            let (kv, dv, bpt, bll) = reconstruct_and_polish_model4_97(
                                                                ct, Some(rt), is_ts, part, true, p, am, md, par, dif, tmask, lm,
                                                            );
                                                            push_top(&mut loc_top[j_idx], HitRecord {
                                                                part: "PartA2_BlockTrans",
                                                                desc: format!("A/A2/{}/ArbShiftLocal/{}/{}/part={}/p={}/aux=0", ord_nm, am.name, mode_nm, part.name, p),
                                                                param: p, route_id: r_idx as i32, route2_id: -1,
                                                                unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                                                ene_hits: 13, bc_hits: 11, key: kv, blk_vec: dv, pt: bpt,
                                                            }, 8);
                                                        }
                                                    }
                                                }

                                                solve_model5_modeswitch_cribs(
                                                    p, part.n_blocks, &crib_rg, &crib_b, &kreq3,
                                                    &mut |key_arr, b_modes, rmask, bmask| {
                                                        loc_m5[j_idx] += 1;
                                                        let (kv, mv, bpt, bll) = reconstruct_and_polish_model5_97(
                                                            ct, Some(rt), is_ts, part, p, am, key_arr, b_modes, rmask, bmask, lm,
                                                        );
                                                        push_top(&mut loc_top[j_idx], HitRecord {
                                                            part: "PartA2_BlockTrans",
                                                            desc: format!("A/A2/{}/ArbModeSwitch/{}/Mixed/part={}/p={}/aux=0", ord_nm, am.name, part.name, p),
                                                            param: p, route_id: r_idx as i32, route2_id: -1,
                                                            unk_ll: bll, unk_ioc: unknown_ioc(&bpt),
                                                            ene_hits: 13, bc_hits: 11, key: kv, blk_vec: mv, pt: bpt,
                                                        }, 8);
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for j_idx in 0..n_jobs {
                    let mut g = accs_ref[j_idx].lock().unwrap();
                    g.a2_m1_reset_sat += loc_m1[j_idx];
                    g.a2_m2_phaseprog_sat += loc_m2[j_idx];
                    g.a2_m3_valprog_sat += loc_m3[j_idx];
                    g.a2_m4_arbshift_sat += loc_m4[j_idx];
                    g.a2_m5_modeswitch_sat += loc_m5[j_idx];
                    for h in loc_top[j_idx].drain(..) { push_top(&mut g.part_a_top, h, 8); }
                }
            });
        }
    });
    println!(
        "  [Rust] Part A2 (Stage 5A Models 1..5 x {} routes x both orders across {} jobs) done in {:.2}s",
        n_routes_full, n_jobs, t_a2.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 3: PART B — Reverse 3-Layer Sandwich `PT -> Trans1 -> PolySub(p=2..12) -> Trans2 -> CT`
    //         across ALL M_core x M_core classical & physical route pairs via L1-Pinned u64 Bit-Parallel Join!
    // ========================================================================
    let t_pb = Instant::now();
    let m_core = core_route_ids.len();
    let n_words = (m_core + 63) / 64;

    // Precompute `r1` crib groupings for `p = 2..=12` (Full 24 cribs) and `p = 2..=5` (Holdout BC 11 cribs),
    // sorted by descending class size `k >= 2` so the heaviest residue class (`k >= 3`) fires FIRST and kills 91%+ of u64 words!
    #[derive(Clone, Copy)]
    struct ResGroup {
        len: u8,
        m_pos: [u8; 24],
        pt_std: [u8; 24],
    }

    struct R1Precomp {
        global_id: usize,
        full_groups_by_p: [Vec<ResGroup>; 13], // p = 2..12 (only classes with len >= 2)
        hold_groups_by_p: [Vec<ResGroup>; 6],  // p = 2..5 (only BC classes with len >= 2)
    }

    let mut r1_pre: Vec<R1Precomp> = Vec::with_capacity(m_core);
    for &gid in core_route_ids {
        let rt1 = &routes_full[gid];
        let mut fg: [Vec<ResGroup>; 13] = Default::default();
        for p in 2..=12usize {
            let mut buckets: Vec<ResGroup> = (0..p).map(|_| ResGroup { len: 0, m_pos: [0; 24], pt_std: [0; 24] }).collect();
            for &(u, pv) in &CRIBS24 {
                let m = rt1[u];
                let res = (m as usize) % p;
                let l = buckets[res].len as usize;
                buckets[res].m_pos[l] = m;
                buckets[res].pt_std[l] = pv;
                buckets[res].len = (l + 1) as u8;
            }
            buckets.retain(|g| g.len >= 2);
            buckets.sort_by(|a, b| b.len.cmp(&a.len));
            fg[p] = buckets;
        }

        let mut hg: [Vec<ResGroup>; 6] = Default::default();
        for p in 2..=5usize {
            let mut buckets: Vec<ResGroup> = (0..p).map(|_| ResGroup { len: 0, m_pos: [0; 24], pt_std: [0; 24] }).collect();
            for &(u, pv) in &BC_CRIBS11 {
                let m = rt1[u];
                let res = (m as usize) % p;
                let l = buckets[res].len as usize;
                buckets[res].m_pos[l] = m;
                buckets[res].pt_std[l] = pv;
                buckets[res].len = (l + 1) as u8;
            }
            buckets.retain(|g| g.len >= 2);
            buckets.sort_by(|a, b| b.len.cmp(&a.len));
            hg[p] = buckets;
        }

        r1_pre.push(R1Precomp { global_id: gid, full_groups_by_p: fg, hold_groups_by_p: hg });
    }

    // Parallelize over `(j_idx, alpha_idx)` = 23 * 2 = 46 independent tasks; inside each task, build L1-pinned `r2_bits[w][m][v]`!
    let total_b_tasks = n_jobs * 2;
    let next_tb = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_tb;
            let alphas_ref = &alphas;
            let r1_ref = &r1_pre;
            let accs_ref = &accs;

            s.spawn(move || {
                let mut r2_bits = vec![[[0u64; 26]; N]; n_words];

                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= total_b_tasks { break; }
                    let j_idx = tid / 2;
                    let a_idx = tid % 2;
                    let jc = &jobs[j_idx];
                    let am = &alphas_ref[a_idx];

                    // Pre-map `ct` to `alpha_idx`
                    let mut ct_aidx = [0usize; N];
                    for z in 0..N { ct_aidx[z] = am.to_idx[jc.ct[z] as usize] as usize; }

                    // Populate `r2_bits[w][m][v]` (245 chunks x 19.7 KB each!)
                    for w in 0..n_words {
                        r2_bits[w] = [[0u64; 26]; N];
                    }
                    for (c2_idx, &gid2) in core_route_ids.iter().enumerate() {
                        let w = c2_idx / 64;
                        let b = c2_idx % 64;
                        let bit = 1u64 << b;
                        let rt2 = &routes_full[gid2];
                        let chunk = &mut r2_bits[w];
                        for m in 0..N {
                            chunk[m][ct_aidx[rt2[m] as usize]] |= bit;
                        }
                    }

                    // Precompute `req_c[md 0..2][pt_std 0..26][kv 0..26]` -> required `alpha_idx(CT)`
                    let mut req_c_lut = [[[0usize; 26]; 26]; 2];
                    for pv in 0..26usize {
                        let pi = am.to_idx[pv] as usize;
                        for kv in 0..26usize {
                            req_c_lut[0][pv][kv] = (pi + kv) % 26;          // Vig
                            req_c_lut[1][pv][kv] = (kv + 26 - pi) % 26;     // Beau
                        }
                    }

                    let mut loc_by_p = [0u64; 13];
                    let mut loc_hold_by_p = [0u64; 6];
                    let mut loc_hold_best: Option<HitRecord> = None;
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    // Reconstruct & polish helper for a surviving `(gid1, gid2, p, md, is_holdout)`
                    let eval_revsand_hit = |gid1: usize, gid2: usize, p: usize, md: usize, is_holdout: bool| -> HitRecord {
                        let rt1 = &routes_full[gid1];
                        let rt2 = &routes_full[gid2];
                        let mut key = [0u8; 16];
                        let mut rmask = 0u32;
                        let cribs_slice: &[(usize, u8)] = if !is_holdout { &CRIBS24 } else { &BC_CRIBS11 };
                        for &(u, pv) in cribs_slice {
                            let m = rt1[u] as usize;
                            let cv = jc.ct[rt2[m] as usize] as usize;
                            let r = m % p;
                            key[r] = am.k_req[md][cv][pv as usize];
                            rmask |= 1u32 << r;
                        }

                        let dec_pt_fn = |kv: &[u8; 16], out: &mut [u8; N]| {
                            for u in 0..N {
                                let m = rt1[u] as usize;
                                let cv = jc.ct[rt2[m] as usize] as usize;
                                out[u] = am.dec_pt[md][cv][kv[m % p] as usize];
                            }
                        };

                        let mut bpt = [0u8; N];
                        dec_pt_fn(&key, &mut bpt);
                        let mut bll = lm.score_unknown_73(&bpt);

                        if rmask.count_ones() < (p as u32) {
                            let mut cand = [0u8; N];
                            for r in 0..p {
                                if ((rmask >> r) & 1) != 0 { continue; }
                                let mut bk = key[r];
                                for kt in 0..26u8 {
                                    if kt == bk { continue; }
                                    key[r] = kt;
                                    dec_pt_fn(&key, &mut cand);
                                    let ll = lm.score_unknown_73(&cand);
                                    if ll > bll + 1e-9 {
                                        bll = ll;
                                        bpt = cand;
                                        bk = kt;
                                    }
                                }
                                key[r] = bk;
                            }
                        }

                        let mut eh = 13usize;
                        if is_holdout {
                            eh = 0;
                            for q in 0..ENE_LEN {
                                if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                            }
                        }
                        let mode_nm = if md == 0 { "Vig" } else { "Beau" };
                        let tag = if !is_holdout { "Full24" } else { "HoldBC" };
                        let p_str = if !is_holdout { "PartB_RevSandwich" } else { "PartB_Holdout_BC_to_ENE" };
                        HitRecord {
                            part: p_str,
                            desc: format!("B/{}/{}/{}/p={}", tag, am.name, mode_nm, p),
                            param: p,
                            route_id: gid1 as i32,
                            route2_id: gid2 as i32,
                            unk_ll: bll,
                            unk_ioc: unknown_ioc(&bpt),
                            ene_hits: eh,
                            bc_hits: 11,
                            key: key[0..p].to_vec(),
                            blk_vec: Vec::new(),
                            pt: bpt,
                        }
                    };

                    // L1-cache outer loop over 19.7 KB chunk `w` (`64` r2 routes pinned in L1!)
                    for w in 0..n_words {
                        let valid_w_mask = if (w + 1) * 64 <= m_core {
                            !0u64
                        } else {
                            (1u64 << (m_core - w * 64)) - 1
                        };
                        let chunk = &r2_bits[w];

                        for r1p in r1_ref {
                            // Full 24-crib scan across p = 2..=12
                            for p in 2..=12usize {
                                let groups = &r1p.full_groups_by_p[p];
                                for md in 0..2usize {
                                    let rlut = &req_c_lut[md];
                                    let mut surv = valid_w_mask;
                                    for g in groups {
                                        let glen = g.len as usize;
                                        let m0 = g.m_pos[0] as usize;
                                        let m1 = g.m_pos[1] as usize;
                                        let l0 = &rlut[g.pt_std[0] as usize];
                                        let l1 = &rlut[g.pt_std[1] as usize];
                                        let c_m0 = &chunk[m0];
                                        let c_m1 = &chunk[m1];
                                        let mut cls = 0u64;
                                        if glen == 2 {
                                            for kv in 0..26usize {
                                                cls |= c_m0[l0[kv]] & c_m1[l1[kv]];
                                            }
                                        } else {
                                            for kv in 0..26usize {
                                                let mut a = c_m0[l0[kv]] & c_m1[l1[kv]];
                                                if a != 0 {
                                                    for j in 2..glen {
                                                        a &= chunk[g.m_pos[j] as usize][rlut[g.pt_std[j] as usize][kv]];
                                                        if a == 0 { break; }
                                                    }
                                                    cls |= a;
                                                }
                                            }
                                        }
                                        surv &= cls;
                                        if surv == 0 { break; }
                                    }
                                    while surv != 0 {
                                        let b = surv.trailing_zeros() as usize;
                                        surv &= surv - 1;
                                        loc_by_p[p] += 1;
                                        let gid2 = core_route_ids[w * 64 + b];
                                        let h = eval_revsand_hit(r1p.global_id, gid2, p, md, false);
                                        push_top(&mut loc_top, h, 8);
                                    }
                                }
                            }

                            // Blind Holdout BC-only scan across p = 2..=5
                            if jc.do_holdout {
                                for p in 2..=5usize {
                                    let groups = &r1p.hold_groups_by_p[p];
                                    for md in 0..2usize {
                                        let rlut = &req_c_lut[md];
                                        let mut surv = valid_w_mask;
                                        for g in groups {
                                            let glen = g.len as usize;
                                            let m0 = g.m_pos[0] as usize;
                                            let m1 = g.m_pos[1] as usize;
                                            let l0 = &rlut[g.pt_std[0] as usize];
                                            let l1 = &rlut[g.pt_std[1] as usize];
                                            let c_m0 = &chunk[m0];
                                            let c_m1 = &chunk[m1];
                                            let mut cls = 0u64;
                                            if glen == 2 {
                                                for kv in 0..26usize {
                                                    cls |= c_m0[l0[kv]] & c_m1[l1[kv]];
                                                }
                                            } else {
                                                for kv in 0..26usize {
                                                    let mut a = c_m0[l0[kv]] & c_m1[l1[kv]];
                                                    if a != 0 {
                                                        for j in 2..glen {
                                                            a &= chunk[g.m_pos[j] as usize][rlut[g.pt_std[j] as usize][kv]];
                                                            if a == 0 { break; }
                                                        }
                                                        cls |= a;
                                                    }
                                                }
                                            }
                                            surv &= cls;
                                            if surv == 0 { break; }
                                        }
                                        while surv != 0 {
                                            let b = surv.trailing_zeros() as usize;
                                            surv &= surv - 1;
                                            loc_hold_by_p[p] += 1;
                                            let gid2 = core_route_ids[w * 64 + b];
                                            let cand = eval_revsand_hit(r1p.global_id, gid2, p, md, true);
                                            if loc_hold_best.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                loc_hold_best = Some(cand);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut g = accs_ref[j_idx].lock().unwrap();
                    for p in 2..=12 { g.b_revsand_by_p[p] += loc_by_p[p]; }
                    for p in 2..=5 { g.b_hold_by_p[p] += loc_hold_by_p[p]; }
                    if let Some(c) = loc_hold_best {
                        if g.b_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                            g.b_hold_best = Some(c);
                        }
                    }
                    for h in loc_top { push_top(&mut g.part_b_top, h, 8); }
                }
            });
        }
    });
    println!(
        "  [Rust] Part B (Reverse 3-Layer Sandwich {}x{} = {} pairs x p=2..12 + Holdout p=2..5 across {} jobs) done in {:.2}s",
        m_core, m_core, (m_core as u64) * (m_core as u64), n_jobs, t_pb.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    accs.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

fn fmt_u64_slice(s: &[u64]) -> String {
    let v: Vec<String> = s.iter().map(|x| x.to_string()).collect();
    format!("[{}]", v.join(","))
}

fn fmt_opt_hit(h: &Option<HitRecord>) -> String {
    match h {
        None => "null".to_string(),
        Some(r) => r.to_json(),
    }
}

fn fmt_hit_vec(v: &[HitRecord]) -> String {
    let items: Vec<String> = v.iter().map(|r| r.to_json()).collect();
    format!("[{}]", items.join(","))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_full_path = String::new();
    let mut routes_core_path = String::new();
    let mut parts_a1_path = String::new();
    let mut parts_a2_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes_full" => { routes_full_path = args[i + 1].clone(); i += 2; }
            "--routes_core" => { routes_core_path = args[i + 1].clone(); i += 2; }
            "--parts_a1" => { parts_a1_path = args[i + 1].clone(); i += 2; }
            "--parts_a2" => { parts_a2_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let dlut = DeltaLut::new();
    let t_ora = Instant::now();
    let ora_cnt = run_mini_oracles(&dlut);
    println!(
        "  [Rust] Miniature N=19 brute-force oracles (Model 4 UF, Model 5 ModeSwitch, Model 3 Bitmask, Part B u64 RevSandwich) PASS ({}/{} in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let raw_routes = fs::read(&routes_full_path).expect("Failed to read routes_full");
    assert_eq!(raw_routes.len() % N, 0);
    let n_routes = raw_routes.len() / N;
    let mut routes_full: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw_routes[(r * N)..((r + 1) * N)]);
        routes_full.push(arr);
    }

    let core_txt = fs::read_to_string(&routes_core_path).expect("Failed to read routes_core");
    let core_ids: Vec<usize> = core_txt
        .split_whitespace()
        .map(|s| s.parse::<usize>().unwrap())
        .collect();

    let parts_a1 = BlockPartition::load_tsv(&parts_a1_path);
    let parts_a2 = BlockPartition::load_tsv(&parts_a2_path);
    let lm = BigramLm::load(&lm_path);

    let mut jobs = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 3);
        let id = cols[0].to_string();
        let ct_s = cols[1];
        assert_eq!(ct_s.len(), N);
        let mut ct = [0u8; N];
        for (idx, b) in ct_s.bytes().enumerate() { ct[idx] = b - b'A'; }
        let do_hold = cols[2] == "1";
        jobs.push(JobCtx { id, do_holdout: do_hold, ct });
    }

    let t_all = Instant::now();
    let results = run_all_jobs(&jobs, &parts_a1, &parts_a2, &routes_full, &core_ids, &dlut, &lm, n_threads);
    for (j_idx, acc) in results.iter().enumerate() {
        let a1_tot = acc.a1_m4_global_sat + acc.a1_m4_local_sat + acc.a1_m5_modeswitch_sat;
        let a2_tot = acc.a2_m1_reset_sat + acc.a2_m2_phaseprog_sat + acc.a2_m3_valprog_sat + acc.a2_m4_arbshift_sat + acc.a2_m5_modeswitch_sat;
        let b_tot: u64 = acc.b_revsand_by_p[2..=12].iter().sum();
        let bh_tot: u64 = acc.b_hold_by_p[2..=5].iter().sum();
        println!(
            "  [Rust] [{:02}/{}] {:28} | A1_Untrans={} (m4g={},m4l={},m5={}) | A2_Trans={} (m1={},m2={},m3={},m4={},m5={}) | B_RevSand(p=2..12)={} (hold={})",
            j_idx + 1, jobs.len(), jobs[j_idx].id,
            a1_tot, acc.a1_m4_global_sat, acc.a1_m4_local_sat, acc.a1_m5_modeswitch_sat,
            a2_tot, acc.a2_m1_reset_sat, acc.a2_m2_phaseprog_sat, acc.a2_m3_valprog_sat, acc.a2_m4_arbshift_sat, acc.a2_m5_modeswitch_sat,
            b_tot, bh_tot
        );
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_parts_a1\": {},", parts_a1.len()).unwrap();
    writeln!(out, "  \"n_parts_a2\": {},", parts_a2.len()).unwrap();
    writeln!(out, "  \"n_routes_full\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_routes_core\": {},", core_ids.len()).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, acc) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"a1_m4_global_sat\":{},\"a1_m4_local_sat\":{},\"a1_m5_modeswitch_sat\":{},\"a2_m1_reset_sat\":{},\"a2_m2_phaseprog_sat\":{},\"a2_m3_valprog_sat\":{},\"a2_m4_arbshift_sat\":{},\"a2_m5_modeswitch_sat\":{},\"part_a_top\":{},\"b_revsand_p2_12\":{},\"b_hold_p2_5\":{},\"b_hold_best\":{},\"part_b_top\":{}}}{}",
            jobs[i].id,
            acc.a1_m4_global_sat,
            acc.a1_m4_local_sat,
            acc.a1_m5_modeswitch_sat,
            acc.a2_m1_reset_sat,
            acc.a2_m2_phaseprog_sat,
            acc.a2_m3_valprog_sat,
            acc.a2_m4_arbshift_sat,
            acc.a2_m5_modeswitch_sat,
            fmt_hit_vec(&acc.part_a_top),
            fmt_u64_slice(&acc.b_revsand_by_p[2..=12]),
            fmt_u64_slice(&acc.b_hold_by_p[2..=5]),
            fmt_opt_hit(&acc.b_hold_best),
            fmt_hit_vec(&acc.part_b_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
