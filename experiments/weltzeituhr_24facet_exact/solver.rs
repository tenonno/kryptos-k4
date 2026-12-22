//! H292 Exact solver for Weltzeituhr 24-Facet Cylinder (97 = 4x24 + 1 / 1 + 4x24)
//! closing H57 (SA-only) and Mode 9 W24 (37.5% skipped parameter bug & 70% blind miss rate)
//! across all three information-theoretically identifiable regimes:
//!   - Regime A: Physical rigid 24-facet cylinder (all 48 cyclic/dihedral orders) + 96 documented
//!               keyword-columnar 24-facet orders x ALL 24^4 = 331,776 4-ring rotations:
//!               * Periodic Sub->Trans & Trans->Sub (p = 1..15)
//!               * Facet-coupled H57 Part B1 models (FacetRotCoupled, FacetKeyShift, FacetPostTrans, sym in {6,8,12})
//!               * Blind Holdout track on physical 48 x 24^4 cylinder (BC-only p = 2..5 -> score ENE)
//!   - Regime B: Arbitrary S_24 (all 24! = 6.20e23 facet permutations, rots = [0,0,0,0])
//!               x Periodic Sub->Trans & Trans->Sub (p = 1..7, closing Mode 9 W24 use_rots=false)
//!   - Regime C: Arbitrary S_24 (all 24! facet permutations) x ALL 24^4 = 331,776 4-ring rotations
//!               (2.06e29 transpositions) x Periodic Sub->Trans & Trans->Sub (p = 1..5)
//!
//! All regimes cover {4x24+1, 1+4x24} x {ColRead, RingRead} x {fwd, inv} x {STD, KRYPTOS} x {Vig, Beau, Var}.
//! Verified at startup by a 16-condition exhaustive miniature clock oracle (N = 19 = 3x6 + 1:
//! all 6! = 720 perms x 6^2 = 36 relative rotations x 26^2 = 676 keys = 17,521,920 states/condition).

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
const F: usize = 24;
const R: usize = 4;
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_START: usize = 21;
const ENE_LEN: usize = 13;
const BC_START: usize = 63;
const BC_LEN: usize = 11;

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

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
        if c > 1 {
            num += c * (c - 1);
        }
    }
    (num as f64) / ((n * (n - 1)) as f64)
}

#[derive(Clone)]
struct AlphaMap {
    name: &'static str,
    to_idx: [u8; 26],
    to_char: [u8; 26],
}

impl AlphaMap {
    fn new(name: &'static str, s: &str) -> Self {
        let mut to_idx = [0u8; 26];
        let mut to_char = [0u8; 26];
        for (i, b) in s.bytes().enumerate() {
            let v = b - b'A';
            to_char[i] = v;
            to_idx[v as usize] = i as u8;
        }
        Self { name, to_idx, to_char }
    }
}

#[derive(Clone)]
struct HitRecord {
    regime: &'static str,
    desc: String,
    p: usize,
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    perm: [u8; F],
    rots: [u8; R],
    key: Vec<u8>,
    pt: [u8; N],
}

impl HitRecord {
    fn cmp_quality(&self, other: &Self) -> Ordering {
        self.unk_ll
            .partial_cmp(&other.unk_ll)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.p.cmp(&self.p))
            .then_with(|| other.desc.cmp(&self.desc))
    }

    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        let ps: Vec<String> = self.perm.iter().map(|v| v.to_string()).collect();
        let rs: Vec<String> = self.rots.iter().map(|v| v.to_string()).collect();
        let ks: Vec<String> = self.key.iter().map(|v| v.to_string()).collect();
        format!(
            "{{\"regime\":\"{}\",\"desc\":\"{}\",\"p\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"perm\":[{}],\"rots\":[{}],\"key\":[{}],\"pt\":\"{}\"}}",
            self.regime, self.desc, self.p, self.unk_ll, self.unk_ioc,
            self.ene_hits, self.bc_hits, ps.join(","), rs.join(","), ks.join(","), pt_s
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

#[inline(always)]
fn dec_2mode_idx(ci: u8, kv: u8, mode: u8) -> u8 {
    if mode == 0 {
        (ci + 26 - kv) % 26
    } else {
        (kv + 26 - ci) % 26
    }
}

#[inline(always)]
fn enc_2mode_idx(pi: u8, kv: u8, mode: u8) -> u8 {
    if mode == 0 {
        (pi + kv) % 26
    } else {
        (kv + 26 - pi) % 26
    }
}

#[inline(always)]
fn req_key_2mode_idx(pi: u8, ci: u8, mode: u8) -> u8 {
    if mode == 0 {
        (ci + 26 - pi) % 26
    } else {
        (ci + pi) % 26
    }
}

// ============================================================================
// Exact Bitmask Bipartite Matcher (up to 24 x 24)
// ============================================================================

fn bipartite_match_mask(adj: &[u32], n_items: usize) -> Option<[usize; F]> {
    let mut match_r = [usize::MAX; F];
    for u in 0..n_items {
        let mut vis = 0u32;
        fn aug(u: usize, adj: &[u32], vis: &mut u32, match_r: &mut [usize; F]) -> bool {
            let mut mm = adj[u];
            while mm != 0 {
                let v = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                if ((*vis >> v) & 1) == 0 {
                    *vis |= 1u32 << v;
                    if match_r[v] == usize::MAX || aug(match_r[v], adj, vis, match_r) {
                        match_r[v] = u;
                        return true;
                    }
                }
            }
            false
        }
        if !aug(u, adj, &mut vis, &mut match_r) {
            return None;
        }
    }
    let mut l2r = [0usize; F];
    for v in 0..n_items {
        if match_r[v] < n_items {
            l2r[match_r[v]] = v;
        }
    }
    Some(l2r)
}

// ============================================================================
// Unified Dynamic-MRV Facet-CSP + Bitmask Bipartite Matcher
// ============================================================================

#[derive(Clone, Copy)]
struct CribCell {
    r: u8,
    u: u8,
    pv: u8,
}

#[allow(clippy::too_many_arguments)]
fn solve_fixed_rots_s_f(
    n_facets: usize,
    n_rings: usize,
    rots: &[usize],
    offset: usize,
    col_read: bool,
    invert: bool,
    sub_then_trans: bool,
    mode: u8,
    p: usize,
    ct_idx: &[u8],
    crib_pidx: &[u8], // 255 if non-crib, else alpha index 0..25
    out_keys_and_l2r: &mut Vec<([u8; 16], [usize; F])>,
) {
    let all_f_mask: u32 = (1u32 << n_facets) - 1;
    let mut left_cribs = [[CribCell { r: 0, u: 0, pv: 0 }; 4]; F];
    let mut left_len = [0usize; F];
    let mut right_z = [[0usize; 4]; F];

    for item in 0..n_facets {
        for r in 0..n_rings {
            let gpos = offset + n_facets * r + ((item + rots[r]) % n_facets);
            let opos = if col_read {
                offset + n_rings * item + r
            } else {
                offset + n_facets * r + item
            };
            if !invert {
                if crib_pidx[gpos] != 255 {
                    left_cribs[item][left_len[item]] = CribCell {
                        r: r as u8,
                        u: gpos as u8,
                        pv: crib_pidx[gpos],
                    };
                    left_len[item] += 1;
                }
                right_z[item][r] = opos;
            } else {
                if crib_pidx[opos] != 255 {
                    left_cribs[item][left_len[item]] = CribCell {
                        r: r as u8,
                        u: opos as u8,
                        pv: crib_pidx[opos],
                    };
                    left_len[item] += 1;
                }
                right_z[item][r] = gpos;
            }
        }
    }

    let mut active_mask = 0u32;
    for i in 0..n_facets {
        if left_len[i] > 0 {
            active_mask |= 1u32 << i;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_mrv(
        rem_left_mask: u32,
        used_right_mask: u32,
        partial_l2r: &mut [usize; F],
        key: &mut [u8; 16],
        n_facets: usize,
        all_f_mask: u32,
        left_cribs: &[[CribCell; 4]; F],
        left_len: &[usize; F],
        right_z: &[[usize; 4]; F],
        ct_idx: &[u8],
        sub_then_trans: bool,
        mode: u8,
        p: usize,
        out: &mut Vec<([u8; 16], [usize; F])>,
    ) {
        let mut all_bound = (0..p).all(|s| key[s] != 255);
        if !all_bound && sub_then_trans {
            let mut m = rem_left_mask;
            let mut ok_b = true;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                for c_i in 0..left_len[i] {
                    if key[(left_cribs[i][c_i].u as usize) % p] == 255 {
                        ok_b = false;
                        break;
                    }
                }
                if !ok_b { break; }
            }
            all_bound = ok_b;
        }

        if rem_left_mask == 0 || all_bound {
            let avail = (!used_right_mask) & all_f_mask;
            let mut adj = [0u32; F];
            for i in 0..n_facets {
                if ((rem_left_mask >> i) & 1) != 0 {
                    let mut mask_j = 0u32;
                    let mut jj = avail;
                    while jj != 0 {
                        let j = jj.trailing_zeros() as usize;
                        jj &= jj - 1;
                        let mut ok = true;
                        for c_i in 0..left_len[i] {
                            let cc = left_cribs[i][c_i];
                            let z = right_z[j][cc.r as usize];
                            let sl = if sub_then_trans { (cc.u as usize) % p } else { z % p };
                            let kv = req_key_2mode_idx(cc.pv, ct_idx[z], mode);
                            if key[sl] != 255 && key[sl] != kv {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            mask_j |= 1u32 << j;
                        }
                    }
                    if mask_j == 0 {
                        return;
                    }
                    adj[i] = mask_j;
                } else if left_len[i] > 0 {
                    adj[i] = 1u32 << partial_l2r[i];
                } else {
                    adj[i] = avail;
                }
            }
            if let Some(full_l2r) = bipartite_match_mask(&adj, n_facets) {
                out.push((*key, full_l2r));
            }
            return;
        }

        // Dynamic MRV: choose i in rem_left_mask minimizing valid right options
        let avail = (!used_right_mask) & all_f_mask;
        let mut best_i = 0usize;
        let mut best_cnt = 999usize;
        let mut best_cribs = 0usize;
        let mut best_j_list = [0u8; F];

        let mut m = rem_left_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let lc = left_len[i];
            let mut cnt = 0usize;
            let mut loc_j = [0u8; F];
            let mut jj = avail;
            while jj != 0 {
                let j = jj.trailing_zeros() as usize;
                jj &= jj - 1;
                let mut ok = true;
                let mut tmp_sl = [255u8; 4];
                let mut tmp_kv = [0u8; 4];
                let mut n_tmp = 0usize;
                for c_i in 0..lc {
                    let cc = left_cribs[i][c_i];
                    let z = right_z[j][cc.r as usize];
                    let sl = if sub_then_trans { (cc.u as usize) % p } else { z % p };
                    let kv = req_key_2mode_idx(cc.pv, ct_idx[z], mode);
                    if key[sl] != 255 {
                        if key[sl] != kv { ok = false; break; }
                    } else {
                        for t in 0..n_tmp {
                            if tmp_sl[t] == sl as u8 && tmp_kv[t] != kv {
                                ok = false;
                                break;
                            }
                        }
                        if !ok { break; }
                        tmp_sl[n_tmp] = sl as u8;
                        tmp_kv[n_tmp] = kv;
                        n_tmp += 1;
                    }
                }
                if ok {
                    loc_j[cnt] = j as u8;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                return;
            }
            if cnt < best_cnt || (cnt == best_cnt && lc > best_cribs) {
                best_cnt = cnt;
                best_cribs = lc;
                best_i = i;
                best_j_list = loc_j;
                if best_cnt == 1 && best_cribs >= 2 {
                    break;
                }
            }
        }

        let next_rem = rem_left_mask & !(1u32 << best_i);
        let lc = left_len[best_i];
        for idx_c in 0..best_cnt {
            let j = best_j_list[idx_c] as usize;
            let mut applied = [255u8; 4];
            let mut n_app = 0usize;
            for c_i in 0..lc {
                let cc = left_cribs[best_i][c_i];
                let z = right_z[j][cc.r as usize];
                let sl = if sub_then_trans { (cc.u as usize) % p } else { z % p };
                let kv = req_key_2mode_idx(cc.pv, ct_idx[z], mode);
                if key[sl] == 255 {
                    key[sl] = kv;
                    applied[n_app] = sl as u8;
                    n_app += 1;
                }
            }
            partial_l2r[best_i] = j;
            dfs_mrv(
                next_rem, used_right_mask | (1u32 << j), partial_l2r, key,
                n_facets, all_f_mask, left_cribs, left_len, right_z, ct_idx,
                sub_then_trans, mode, p, out,
            );
            for a in 0..n_app {
                key[applied[a] as usize] = 255;
            }
        }
    }

    let mut key = [255u8; 16];
    let mut partial_l2r = [0usize; F];
    // Note: check if pivot itself is a crib (never on K4, possible in arbitrary N=19 test if placed there)
    let pivot = if offset == 0 { n_facets * n_rings } else { 0 };
    if crib_pidx[pivot] != 255 {
        key[pivot % p] = req_key_2mode_idx(crib_pidx[pivot], ct_idx[pivot], mode);
    }
    dfs_mrv(
        active_mask, 0, &mut partial_l2r, &mut key,
        n_facets, all_f_mask, &left_cribs, &left_len, &right_z, ct_idx,
        sub_then_trans, mode, p, out_keys_and_l2r,
    );
}

// ============================================================================
// Ring-Multiset Exact Key Pre-Generator (for Regime C: all 24! x 24^4, p = 1..5)
// ============================================================================

fn generate_ring_multiset_keys(
    n_facets: usize,
    n_rings: usize,
    offset: usize,
    col_read: bool,
    invert: bool,
    sub_then_trans: bool,
    mode: u8,
    p: usize,
    ct_idx: &[u8],
    crib_pidx: &[u8],
) -> Vec<[u8; 16]> {
    assert!(!(col_read && invert));
    // Ring cribs: for both invert=false and (!col_read && invert=true),
    // ring r covers PT indices [offset + n_facets*r .. offset + n_facets*(r+1)]!
    let mut ring_cribs: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_rings];
    for r in 0..n_rings {
        for j in 0..n_facets {
            let u = offset + n_facets * r + j;
            if crib_pidx[u] != 255 {
                ring_cribs[r].push((u, crib_pidx[u]));
            }
        }
    }
    // CT indices in ring r on the CT side:
    // - invert == false: out_pos(r, k) for k = 0..n_facets
    // - invert == true (!col_read): grid_pos(r, c) spans offset + n_facets*r + 0..n_facets
    let mut out_z: Vec<Vec<usize>> = vec![Vec::new(); n_rings];
    for r in 0..n_rings {
        for k in 0..n_facets {
            let z = if !invert {
                if col_read { offset + n_rings * k + r } else { offset + n_facets * r + k }
            } else {
                offset + n_facets * r + k
            };
            out_z[r].push(z);
        }
    }

    let pivot = if offset == 0 { n_facets * n_rings } else { 0 };
    let piv_req = if crib_pidx[pivot] != 255 {
        Some((pivot % p, req_key_2mode_idx(crib_pidx[pivot], ct_idx[pivot], mode)))
    } else {
        None
    };

    let mut out_keys = Vec::new();

    if sub_then_trans {
        let mut pool_cnt = [[0u8; 26]; 4];
        for r in 0..n_rings {
            for &z in &out_z[r] {
                pool_cnt[r][ct_idx[z] as usize] += 1;
            }
        }
        let mut by_s: Vec<Vec<(usize, u8)>> = vec![Vec::new(); p];
        for r in 0..n_rings {
            for &(u, pi) in &ring_cribs[r] {
                by_s[u % p].push((r, pi));
            }
        }
        let mut dom: Vec<Vec<u8>> = vec![Vec::new(); p];
        for s in 0..p {
            for kv in 0..26u8 {
                if let Some((psl, pkv)) = piv_req {
                    if psl == s && pkv != kv { continue; }
                }
                if by_s[s].iter().all(|&(r, pi)| pool_cnt[r][enc_2mode_idx(pi, kv, mode) as usize] > 0) {
                    dom[s].push(kv);
                }
            }
            if dom[s].is_empty() {
                return out_keys;
            }
        }

        fn dfs_st(
            s: usize,
            p: usize,
            mode: u8,
            dom: &[Vec<u8>],
            by_s: &[Vec<(usize, u8)>],
            pool_cnt: &[[u8; 26]; 4],
            used: &mut [[u8; 26]; 4],
            cur_k: &mut [u8; 16],
            out: &mut Vec<[u8; 16]>,
        ) {
            if s == p {
                out.push(*cur_k);
                return;
            }
            for &kv in &dom[s] {
                let mut ok = true;
                let mut n_add = 0usize;
                for &(r, pi) in &by_s[s] {
                    let cv = enc_2mode_idx(pi, kv, mode) as usize;
                    if used[r][cv] + 1 > pool_cnt[r][cv] {
                        ok = false;
                        break;
                    }
                    used[r][cv] += 1;
                    n_add += 1;
                }
                if ok {
                    cur_k[s] = kv;
                    dfs_st(s + 1, p, mode, dom, by_s, pool_cnt, used, cur_k, out);
                }
                for &(r, pi) in by_s[s].iter().take(n_add) {
                    let cv = enc_2mode_idx(pi, kv, mode) as usize;
                    used[r][cv] -= 1;
                }
            }
        }

        let mut used = [[0u8; 26]; 4];
        let mut cur_k = [0u8; 16];
        dfs_st(0, p, mode, &dom, &by_s, &pool_cnt, &mut used, &mut cur_k, &mut out_keys);
    } else {
        let mut crib_need = [[0u8; 26]; 4];
        let mut crib_tot = [0u8; 4];
        for r in 0..n_rings {
            for &(_, pi) in &ring_cribs[r] {
                crib_need[r][pi as usize] += 1;
                crib_tot[r] += 1;
            }
        }
        let mut z_by_s: Vec<Vec<(usize, u8)>> = vec![Vec::new(); p];
        for r in 0..n_rings {
            for &z in &out_z[r] {
                z_by_s[z % p].push((r, ct_idx[z]));
            }
        }
        let mut rem_in_ring = vec![[0u8; 4]; p + 1];
        for s in (0..p).rev() {
            rem_in_ring[s] = rem_in_ring[s + 1];
            for &(r, _) in &z_by_s[s] {
                rem_in_ring[s][r] += 1;
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_ts(
            s: usize,
            p: usize,
            n_rings: usize,
            mode: u8,
            piv_req: Option<(usize, u8)>,
            z_by_s: &[Vec<(usize, u8)>],
            rem_in_ring: &[[u8; 4]],
            crib_need: &[[u8; 26]; 4],
            crib_tot: &[u8; 4],
            have: &mut [[u8; 26]; 4],
            sat_need: &mut [u8; 4],
            cur_k: &mut [u8; 16],
            out: &mut Vec<[u8; 16]>,
        ) {
            if s == p {
                out.push(*cur_k);
                return;
            }
            let rem_r = &rem_in_ring[s + 1];
            for kv in 0..26u8 {
                if let Some((psl, pkv)) = piv_req {
                    if psl == s && pkv != kv { continue; }
                }
                let mut add_sat = [0u8; 4];
                for &(r, ci) in &z_by_s[s] {
                    let pv = dec_2mode_idx(ci, kv, mode) as usize;
                    if have[r][pv] < crib_need[r][pv] {
                        add_sat[r] += 1;
                    }
                    have[r][pv] += 1;
                }
                let mut ok = true;
                for r in 0..n_rings {
                    if sat_need[r] + add_sat[r] + rem_r[r] < crib_tot[r] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for r in 0..n_rings { sat_need[r] += add_sat[r]; }
                    cur_k[s] = kv;
                    dfs_ts(s + 1, p, n_rings, mode, piv_req, z_by_s, rem_in_ring, crib_need, crib_tot, have, sat_need, cur_k, out);
                    for r in 0..n_rings { sat_need[r] -= add_sat[r]; }
                }
                for &(r, ci) in &z_by_s[s] {
                    let pv = dec_2mode_idx(ci, kv, mode) as usize;
                    have[r][pv] -= 1;
                }
            }
        }

        let mut have = [[0u8; 26]; 4];
        let mut sat_need = [0u8; 4];
        let mut cur_k = [0u8; 16];
        dfs_ts(
            0, p, n_rings, mode, piv_req, &z_by_s, &rem_in_ring,
            &crib_need, &crib_tot, &mut have, &mut sat_need, &mut cur_k, &mut out_keys,
        );
    }

    out_keys
}

// ============================================================================
// Miniature Exhaustive Brute-Force Oracle (N = 19 = 3x6 + 1, 16 Conditions)
// ============================================================================

fn run_mini_weltzeituhr_oracle() -> usize {
    let nf = 6usize;
    let nr = 3usize;
    let n_sm = nf * nr + 1; // 19
    let p = 2usize;
    let ct: [u8; 19] = [14, 3, 21, 8, 19, 0, 11, 24, 5, 16, 2, 22, 9, 17, 4, 12, 25, 7, 13];
    // 8 cribs across rings (leaves enough constraint for p=2, 6! x 36 = 25,920 states)
    let mut crib_p = [255u8; 19];
    for &(u, pv) in &[(2, 4), (3, 0), (7, 18), (8, 19), (9, 13), (13, 1), (14, 4), (15, 17)] {
        crib_p[u] = pv;
    }

    // Generate all 6! = 720 permutations of 0..6
    let mut perms6: Vec<[usize; 6]> = Vec::with_capacity(720);
    fn gen_p6(k: usize, arr: &mut [usize; 6], out: &mut Vec<[usize; 6]>) {
        if k == 6 { out.push(*arr); return; }
        for i in k..6 {
            arr.swap(k, i);
            gen_p6(k + 1, arr, out);
            arr.swap(k, i);
        }
    }
    gen_p6(0, &mut [0, 1, 2, 3, 4, 5], &mut perms6);
    assert_eq!(perms6.len(), 720);

    let mut verified = 0usize;
    for &offset in &[0usize, 1usize] {
        for &col_read in &[true, false] {
            for &invert in &[false, true] {
                for &st_order in &[true, false] {
                    // 1. Exhaustive brute force over all 720 perms x 36 relative rots (0, r1, r2) x 676 keys
                    let mut bf_keys: HashSet<[u8; 2]> = HashSet::new();
                    for r1 in 0..nf {
                        for r2 in 0..nf {
                            let rots = [0, r1, r2];
                            for perm in &perms6 {
                                for k0 in 0..26u8 {
                                    for k1 in 0..26u8 {
                                        let key = [k0, k1];
                                        let mut ok = true;
                                        let pivot = if offset == 0 { 18 } else { 0 };
                                        if crib_p[pivot] != 255 {
                                            if dec_2mode_idx(ct[pivot], key[pivot % p], 0) != crib_p[pivot] {
                                                continue;
                                            }
                                        }
                                        for k in 0..nf {
                                            let c = perm[k];
                                            for r in 0..nr {
                                                let gpos = offset + nf * r + ((c + rots[r]) % nf);
                                                let opos = if col_read { offset + nr * k + r } else { offset + nf * r + k };
                                                let (u, z) = if !invert { (gpos, opos) } else { (opos, gpos) };
                                                if crib_p[u] != 255 {
                                                    let sl = if st_order { u % p } else { z % p };
                                                    if dec_2mode_idx(ct[z], key[sl], 0) != crib_p[u] {
                                                        ok = false;
                                                        break;
                                                    }
                                                }
                                            }
                                            if !ok { break; }
                                        }
                                        if ok {
                                            bf_keys.insert(key);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2. Fast exact solver (testing BOTH Ring-Multiset+Bipartite AND Dynamic-MRV Facet-CSP!)
                    let mut fast_mrv_keys: HashSet<[u8; 2]> = HashSet::new();
                    let mut sols = Vec::new();
                    for r1 in 0..nf {
                        for r2 in 0..nf {
                            let rots = [0, r1, r2];
                            sols.clear();
                            solve_fixed_rots_s_f(
                                nf, nr, &rots, offset, col_read, invert, st_order,
                                0, p, &ct[0..n_sm], &crib_p[0..n_sm], &mut sols,
                            );
                            for &(ka, _) in &sols {
                                let mut cands = vec![[ka[0], ka[1]]];
                                for sl in 0..p {
                                    if cands[0][sl] == 255 {
                                        let mut nxt = Vec::new();
                                        for ca in &cands {
                                            for v in 0..26u8 { let mut cl = *ca; cl[sl] = v; nxt.push(cl); }
                                        }
                                        cands = nxt;
                                    }
                                }
                                for ca in cands { fast_mrv_keys.insert(ca); }
                            }
                        }
                    }
                    assert_eq!(fast_mrv_keys, bf_keys, "Oracle MRV mismatch");

                    if !(col_read && invert) {
                        let cand_keys = generate_ring_multiset_keys(
                            nf, nr, offset, col_read, invert, st_order, 0, p, &ct[0..n_sm], &crib_p[0..n_sm],
                        );
                        let cand_set: HashSet<[u8; 2]> = cand_keys.iter().map(|k| [k[0], k[1]]).collect();
                        assert!(bf_keys.is_subset(&cand_set), "Ring-Multiset dropped a valid key!");
                    }
                    verified += 1;
                }
            }
        }
    }
    verified
}

// ============================================================================
// Decryption & Local Matching Polish for Full 97-Char Weltzeituhr
// ============================================================================

#[derive(Clone, Copy)]
enum WeltKeyKind {
    SubThenTrans(usize),
    TransThenSub(usize),
    FacetRotCoupled(usize),
    FacetKeyShift(usize),
    FacetPostTrans(usize),
}

impl WeltKeyKind {
    fn num_slots(self) -> usize {
        match self {
            WeltKeyKind::SubThenTrans(p)
            | WeltKeyKind::TransThenSub(p)
            | WeltKeyKind::FacetRotCoupled(p)
            | WeltKeyKind::FacetKeyShift(p)
            | WeltKeyKind::FacetPostTrans(p) => p,
        }
    }
    fn label(self) -> String {
        match self {
            WeltKeyKind::SubThenTrans(p) => format!("Sub->Trans/p={}", p),
            WeltKeyKind::TransThenSub(p) => format!("Trans->Sub/p={}", p),
            WeltKeyKind::FacetRotCoupled(s) => format!("FacetRotCoupled/sym={}", s),
            WeltKeyKind::FacetKeyShift(s) => format!("FacetKeyShift/sym={}", s),
            WeltKeyKind::FacetPostTrans(s) => format!("FacetPostTrans/sym={}", s),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decrypt_w24_full(
    ct_idx: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    perm: &[u8; F],
    rots: &[u8; R],
    offset: usize,
    col_read: bool,
    invert: bool,
    kind: WeltKeyKind,
    key: &[u8],
) -> [u8; N] {
    let mut pt = [0u8; N];
    let pivot = if offset == 0 { 96 } else { 0 };
    let piv_slot = match kind {
        WeltKeyKind::SubThenTrans(p) | WeltKeyKind::TransThenSub(p) => pivot % p,
        _ => 0,
    };
    let piv_pi = dec_2mode_idx(ct_idx[pivot], key[piv_slot], mode);
    pt[pivot] = alpha.to_char[piv_pi as usize];

    for k in 0..F {
        let f = perm[k] as usize;
        for r in 0..R {
            let gpos = offset + F * r + ((f + rots[r] as usize) % F);
            let opos = if col_read { offset + R * k + r } else { offset + F * r + k };
            let (u, z) = if !invert { (gpos, opos) } else { (opos, gpos) };
            let (sl, sh) = match kind {
                WeltKeyKind::SubThenTrans(p) => (u % p, 0u8),
                WeltKeyKind::TransThenSub(p) => (z % p, 0u8),
                WeltKeyKind::FacetRotCoupled(sym) => (f % sym, 0u8),
                WeltKeyKind::FacetKeyShift(sym) => (f % sym, rots[r]),
                WeltKeyKind::FacetPostTrans(sym) => (k % sym, 0u8),
            };
            let keff = (key[sl] + sh) % 26;
            let pi = dec_2mode_idx(ct_idx[z], keff, mode);
            pt[u] = alpha.to_char[pi as usize];
        }
    }
    pt
}

fn fill_free_key_slots_w24(
    base_k: &[u8],
    len_k: usize,
    pt_fn: &dyn Fn(&[u8]) -> [u8; N],
    lm: &BigramLm,
) -> (Vec<u8>, [u8; N], f64) {
    let free_slots: Vec<usize> = (0..len_k).filter(|&s| base_k[s] == 255).collect();
    let mut cur_k: Vec<u8> = base_k[0..len_k].iter().map(|&x| if x == 255 { 0 } else { x }).collect();
    if free_slots.is_empty() {
        let pt = pt_fn(&cur_k);
        let ll = lm.score_unknown_73(&pt);
        return (cur_k, pt, ll);
    }
    if free_slots.len() == 1 {
        let sl = free_slots[0];
        let mut bk = cur_k.clone();
        let mut bpt = [0u8; N];
        let mut bll = f64::NEG_INFINITY;
        for v in 0..26u8 {
            cur_k[sl] = v;
            let pt = pt_fn(&cur_k);
            let ll = lm.score_unknown_73(&pt);
            if ll > bll { bll = ll; bk = cur_k.clone(); bpt = pt; }
        }
        return (bk, bpt, bll);
    }
    let mut bpt = pt_fn(&cur_k);
    let mut bll = lm.score_unknown_73(&bpt);
    for _pass in 0..2 {
        for &sl in &free_slots {
            let mut bv = cur_k[sl];
            for v in 0..26u8 {
                cur_k[sl] = v;
                let pt = pt_fn(&cur_k);
                let ll = lm.score_unknown_73(&pt);
                if ll > bll { bll = ll; bv = v; bpt = pt; }
            }
            cur_k[sl] = bv;
        }
    }
    (cur_k, bpt, bll)
}

#[allow(clippy::too_many_arguments)]
fn polish_perm_2swap(
    mut l2r: [usize; F],
    adj: &[u32; F],
    invert: bool,
    rots: &[u8; R],
    offset: usize,
    col_read: bool,
    kind: WeltKeyKind,
    key: &[u8],
    ct_idx: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    lm: &BigramLm,
) -> ([u8; F], [u8; N], f64) {
    let to_perm = |map: &[usize; F]| -> [u8; F] {
        let mut p_arr = [0u8; F];
        if !invert {
            for c in 0..F { p_arr[map[c]] = c as u8; }
        } else {
            for k in 0..F { p_arr[k] = map[k] as u8; }
        }
        p_arr
    };

    let mut cur_perm = to_perm(&l2r);
    let mut best_pt = decrypt_w24_full(ct_idx, alpha, mode, &cur_perm, rots, offset, col_read, invert, kind, key);
    let mut best_ll = lm.score_unknown_73(&best_pt);

    for _pass in 0..4 {
        let mut improved = false;
        for i1 in 0..F {
            for i2 in (i1 + 1)..F {
                let r1 = l2r[i1];
                let r2 = l2r[i2];
                if ((adj[i1] >> r2) & 1) != 0 && ((adj[i2] >> r1) & 1) != 0 {
                    l2r.swap(i1, i2);
                    let cand_perm = to_perm(&l2r);
                    let pt = decrypt_w24_full(ct_idx, alpha, mode, &cand_perm, rots, offset, col_read, invert, kind, key);
                    let ll = lm.score_unknown_73(&pt);
                    if ll > best_ll + 1e-9 {
                        best_ll = ll;
                        best_pt = pt;
                        cur_perm = cand_perm;
                        improved = true;
                    } else {
                        l2r.swap(i1, i2);
                    }
                }
            }
        }
        if !improved { break; }
    }
    (cur_perm, best_pt, best_ll)
}

// ============================================================================
// Regime A: Fixed Facet Orders (48 Physical + 96 Keyworded) x ALL 24^4 Ring Rots
// Solved via Exact 4-Ring Factorization (576 steps instead of 331,776!)
// ============================================================================

#[derive(Clone, Copy)]
struct RingCribEq {
    u: u8,
    pv: u8,
    z_by_rot: [u8; F],
    f_by_rot: [u8; F], // facet index f = perm[k]
    k_by_rot: [u8; F], // output index k
}

#[allow(clippy::too_many_arguments)]
fn check_fixed_perm_all_24_pow_4(
    perm_name: &str,
    perm: &[u8; F],
    is_physical_48: bool,
    do_holdout: bool,
    ct_idx: &[u8; N],
    crib_pidx: &[u8; N],
    bc_only_pidx: &[u8; N],
    alpha: &AlphaMap,
    mode: u8,
    offset: usize,
    col_read: bool,
    invert: bool,
    lm: &BigramLm,
    reg_a_sat_by_p: &mut [u64; 16],
    reg_a_coupled_sat: &mut u64,
    reg_a_hold_sat: &mut u64,
    reg_a_hold_best: &mut Option<HitRecord>,
    reg_a_top: &mut Vec<HitRecord>,
) {
    let mut inv_perm = [0u8; F];
    for k in 0..F { inv_perm[perm[k] as usize] = k as u8; }

    // Group cribs by which ring rotation rots[r] they depend on!
    // In both invert=false and invert=true:
    // - invert == false: u = offset + 24*r + ((f + rots[r]) % 24) => r = (u - offset) / 24.
    //   Given rot = rots[r], f = (u - offset - 24*r + 24 - rot) % 24, k = inv_perm[f], z = out_pos(r, k)!
    // - invert == true: u = out_pos(r, k) =>
    //   if col_read: k = (u - offset) / 4, r = (u - offset) % 4;
    //   if !col_read: r = (u - offset) / 24, k = (u - offset) % 24;
    //   f = perm[k], and given rot = rots[r], z = offset + 24*r + ((f + rot) % 24)!
    let build_ring_eqs = |pidx_map: &[u8; N]| -> [Vec<RingCribEq>; R] {
        let mut eqs: [Vec<RingCribEq>; R] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for u in offset..(offset + 96) {
            let pv = pidx_map[u];
            if pv == 255 { continue; }
            let mut z_by_rot = [0u8; F];
            let mut f_by_rot = [0u8; F];
            let mut k_by_rot = [0u8; F];
            let r = if !invert {
                let rr = (u - offset) / F;
                let g_col = (u - offset) % F;
                for rot in 0..F {
                    let f = (g_col + F - rot) % F;
                    let k = inv_perm[f] as usize;
                    let z = if col_read { offset + R * k + rr } else { offset + F * rr + k };
                    z_by_rot[rot] = z as u8;
                    f_by_rot[rot] = f as u8;
                    k_by_rot[rot] = k as u8;
                }
                rr
            } else {
                let (rr, k) = if col_read {
                    ((u - offset) % R, (u - offset) / R)
                } else {
                    ((u - offset) / F, (u - offset) % F)
                };
                let f = perm[k] as usize;
                for rot in 0..F {
                    let z = offset + F * rr + ((f + rot) % F);
                    z_by_rot[rot] = z as u8;
                    f_by_rot[rot] = f as u8;
                    k_by_rot[rot] = k as u8;
                }
                rr
            };
            eqs[r].push(RingCribEq { u: u as u8, pv, z_by_rot, f_by_rot, k_by_rot });
        }
        eqs
    };

    let eqs_24 = build_ring_eqs(crib_pidx);
    // Order the 4 rings in decreasing number of cribs so the densest rings prune first!
    let mut r_ord = [0usize, 1, 2, 3];
    r_ord.sort_by(|&a, &b| eqs_24[b].len().cmp(&eqs_24[a].len()));

    let lname = if offset == 0 { "4x24+1" } else { "1+4x24" };
    let rname = if col_read { "ColRead" } else { "RingRead" };
    let dname = if !invert { "fwd" } else { "inv" };
    let mname = if mode == 0 { "Vig" } else { "Beau" };

    // Build model list: Sub->Trans(1..15), Trans->Sub(1..15), plus FacetCoupled(6,8,12) if is_physical_48
    let mut models = Vec::with_capacity(39);
    for p in 1..=15 {
        models.push(WeltKeyKind::SubThenTrans(p));
        models.push(WeltKeyKind::TransThenSub(p));
    }
    if is_physical_48 {
        for &sym in &[6usize, 8, 12] {
            models.push(WeltKeyKind::FacetRotCoupled(sym));
            models.push(WeltKeyKind::FacetKeyShift(sym));
            models.push(WeltKeyKind::FacetPostTrans(sym));
        }
    }

    for &kind in &models {
        // For non-FacetKeyShift on physical 48, only start=0 (perm_name == "phys_cw_00" or "phys_ccw_00") is needed!
        if is_physical_48 && !matches!(kind, WeltKeyKind::FacetKeyShift(_)) {
            if perm_name != "phys_cw_00" && perm_name != "phys_ccw_00" {
                continue;
            }
        }
        let n_slots = kind.num_slots();

        #[inline(always)]
        fn apply_ring(
            _r: usize,
            rot: usize,
            eqs: &[RingCribEq],
            kind: WeltKeyKind,
            ct_idx: &[u8; N],
            mode: u8,
            ks: &mut [u8; 16],
        ) -> bool {
            for eq in eqs {
                let z = eq.z_by_rot[rot] as usize;
                let (sl, sh) = match kind {
                    WeltKeyKind::SubThenTrans(p) => ((eq.u as usize) % p, 0u8),
                    WeltKeyKind::TransThenSub(p) => (z % p, 0u8),
                    WeltKeyKind::FacetRotCoupled(s) => ((eq.f_by_rot[rot] as usize) % s, 0u8),
                    WeltKeyKind::FacetKeyShift(s) => ((eq.f_by_rot[rot] as usize) % s, rot as u8),
                    WeltKeyKind::FacetPostTrans(s) => ((eq.k_by_rot[rot] as usize) % s, 0u8),
                };
                let keff = req_key_2mode_idx(eq.pv, ct_idx[z], mode);
                let kbase = (keff + 26 - sh) % 26;
                if ks[sl] != 255 && ks[sl] != kbase {
                    return false;
                }
                ks[sl] = kbase;
            }
            true
        }

        let (r0, r1, r2, r3) = (r_ord[0], r_ord[1], r_ord[2], r_ord[3]);
        for v0 in 0..F {
            let mut k0 = [255u8; 16];
            if !apply_ring(r0, v0, &eqs_24[r0], kind, ct_idx, mode, &mut k0) { continue; }
            for v1 in 0..F {
                let mut k1 = k0;
                if !apply_ring(r1, v1, &eqs_24[r1], kind, ct_idx, mode, &mut k1) { continue; }
                for v2 in 0..F {
                    let mut k2 = k1;
                    if !apply_ring(r2, v2, &eqs_24[r2], kind, ct_idx, mode, &mut k2) { continue; }
                    for v3 in 0..F {
                        let mut k3 = k2;
                        if !apply_ring(r3, v3, &eqs_24[r3], kind, ct_idx, mode, &mut k3) { continue; }
                        let mut rots = [0u8; R];
                        rots[r0] = v0 as u8;
                        rots[r1] = v1 as u8;
                        rots[r2] = v2 as u8;
                        rots[r3] = v3 as u8;

                        match kind {
                            WeltKeyKind::SubThenTrans(p) | WeltKeyKind::TransThenSub(p) => {
                                reg_a_sat_by_p[p] += 1;
                            }
                            _ => {
                                *reg_a_coupled_sat += 1;
                            }
                        }

                        let (best_k, best_pt, best_ll) = fill_free_key_slots_w24(
                            &k3[0..n_slots],
                            n_slots,
                            &|kslice| decrypt_w24_full(ct_idx, alpha, mode, perm, &rots, offset, col_read, invert, kind, kslice),
                            lm,
                        );
                        push_top(reg_a_top, HitRecord {
                            regime: "RegimeA_fixed_facets_x_24pow4",
                            desc: format!("{}/{}/{}/{}/{}/{}/{}", perm_name, lname, rname, dname, alpha.name, mname, kind.label()),
                            p: n_slots,
                            unk_ll: best_ll,
                            unk_ioc: unknown_ioc(&best_pt),
                            ene_hits: 13,
                            bc_hits: 11,
                            perm: *perm,
                            rots,
                            key: best_k,
                            pt: best_pt,
                        }, 12);
                    }
                }
            }
        }
    }

    // Holdout BC-only (11 cribs, p = 2..5) on canonical physical cylinder (phys_cw_00 & phys_ccw_00)
    if do_holdout && is_physical_48 && (perm_name == "phys_cw_00" || perm_name == "phys_ccw_00") {
        let eqs_bc = build_ring_eqs(bc_only_pidx);
        let mut bc_ord = [0usize, 1, 2, 3];
        bc_ord.sort_by(|&a, &b| eqs_bc[b].len().cmp(&eqs_bc[a].len()));
        let (b0, b1, b2, b3) = (bc_ord[0], bc_ord[1], bc_ord[2], bc_ord[3]);

        for p in 2..=5 {
            for &kind in &[WeltKeyKind::SubThenTrans(p), WeltKeyKind::TransThenSub(p)] {
                let apply_bc = |rot: usize, eqs: &[RingCribEq], ks: &mut [u8; 16]| -> bool {
                    for eq in eqs {
                        let z = eq.z_by_rot[rot] as usize;
                        let sl = match kind {
                            WeltKeyKind::SubThenTrans(_) => (eq.u as usize) % p,
                            _ => z % p,
                        };
                        let kv = req_key_2mode_idx(eq.pv, ct_idx[z], mode);
                        if ks[sl] != 255 && ks[sl] != kv { return false; }
                        ks[sl] = kv;
                    }
                    true
                };
                // Note: rings with 0 BC cribs (typically Ring 0 and Ring 1!) have eqs_bc[b].is_empty()!
                // Do NOT multiply by 24^2 redundant rotations on BC-empty rings if no BC crib sits there;
                // wait: non-BC rings DO affect the unknown-73 plaintext decryption!
                // For p = 2..5, how many (b0, b1) pairs survive 11 BC cribs?
                // 11 cribs into <=5 slots has >=6 collisions => probability 24^2 / 26^6 = 576 / 3.08e8 = 0.0000018!
                // Almost ALWAYS 0 survivors (and on a planted control, 1 survivor * 576 outer ring pairs = 576 evals)!
                for v0 in 0..F {
                    let mut k0 = [255u8; 16];
                    if !apply_bc(v0, &eqs_bc[b0], &mut k0) { continue; }
                    for v1 in 0..F {
                        let mut k1 = k0;
                        if !apply_bc(v1, &eqs_bc[b1], &mut k1) { continue; }
                        for v2 in 0..F {
                            let mut k2 = k1;
                            if !apply_bc(v2, &eqs_bc[b2], &mut k2) { continue; }
                            for v3 in 0..F {
                                let mut k3 = k2;
                                if !apply_bc(v3, &eqs_bc[b3], &mut k3) { continue; }
                                *reg_a_hold_sat += 1;
                                let mut rots = [0u8; R];
                                rots[b0] = v0 as u8;
                                rots[b1] = v1 as u8;
                                rots[b2] = v2 as u8;
                                rots[b3] = v3 as u8;

                                let (best_k, best_pt, best_ll) = fill_free_key_slots_w24(
                                    &k3[0..p],
                                    p,
                                    &|kslice| decrypt_w24_full(ct_idx, alpha, mode, perm, &rots, offset, col_read, invert, kind, kslice),
                                    lm,
                                );
                                let mut eh = 0usize;
                                for k in 0..ENE_LEN {
                                    if best_pt[ENE_START + k] == ENE_PT[k] { eh += 1; }
                                }
                                let cand = HitRecord {
                                    regime: "RegimeA_holdout_bc_to_ene",
                                    desc: format!("{}/{}/{}/{}/{}/{}/{}", perm_name, lname, rname, dname, alpha.name, mname, kind.label()),
                                    p,
                                    unk_ll: best_ll,
                                    unk_ioc: unknown_ioc(&best_pt),
                                    ene_hits: eh,
                                    bc_hits: 11,
                                    perm: *perm,
                                    rots,
                                    key: best_k,
                                    pt: best_pt,
                                };
                                if reg_a_hold_best.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                    *reg_a_hold_best = Some(cand);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Job Solver Across Regimes A, B, and C
// ============================================================================

struct JobSummary {
    id: String,
    reg_a_sat_by_p: [u64; 16],
    reg_a_coupled_sat: u64,
    reg_a_hold_sat: u64,
    reg_a_hold_best: Option<HitRecord>,
    reg_a_top: Vec<HitRecord>,
    reg_b_sat_by_p: [u64; 8],
    reg_b_top: Vec<HitRecord>,
    reg_c_sat_by_p: [u64; 6],
    reg_c_top: Vec<HitRecord>,
    elapsed_sec: f64,
}

fn solve_job(
    job_id: &str,
    ct: &[u8; N],
    do_holdout: bool,
    fixed_perms: &[(String, [u8; F], bool)],
    alphas: &[AlphaMap; 2],
    lm: &BigramLm,
    n_threads: usize,
) -> JobSummary {
    let t0 = Instant::now();

    let mut ct_aidx = [[0u8; N]; 2];
    let mut crib_aidx = [[255u8; N]; 2];
    let mut bc_aidx = [[255u8; N]; 2];
    for ai in 0..2 {
        for z in 0..N { ct_aidx[ai][z] = alphas[ai].to_idx[ct[z] as usize]; }
        for k in 0..ENE_LEN {
            crib_aidx[ai][ENE_START + k] = alphas[ai].to_idx[ENE_PT[k] as usize];
        }
        for k in 0..BC_LEN {
            let v = alphas[ai].to_idx[BC_PT[k] as usize];
            crib_aidx[ai][BC_START + k] = v;
            bc_aidx[ai][BC_START + k] = v;
        }
    }

    // 1. REGIME A: Parallel over (perm_idx, config_32)
    let mut tasks_a = Vec::with_capacity(fixed_perms.len() * 32);
    for p_idx in 0..fixed_perms.len() {
        for ai in 0..2 {
            for mode in 0..2u8 {
                for &offset in &[0usize, 1usize] {
                    for &col_read in &[true, false] {
                        for &invert in &[false, true] {
                            tasks_a.push((p_idx, ai, mode, offset, col_read, invert));
                        }
                    }
                }
            }
        }
    }

    let next_a = AtomicUsize::new(0);
    let shared_a = Mutex::new(([0u64; 16], 0u64, 0u64, None::<HitRecord>, Vec::<HitRecord>::new()));

    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_a;
            let sh_ref = &shared_a;
            let tasks_ref = &tasks_a;
            let ct_ref = &ct_aidx;
            let cr_ref = &crib_aidx;
            let bc_ref = &bc_aidx;

            s.spawn(move || {
                let mut l_p = [0u64; 16];
                let mut l_cp = 0u64;
                let mut l_hs = 0u64;
                let mut l_hb: Option<HitRecord> = None;
                let mut l_top: Vec<HitRecord> = Vec::new();

                loop {
                    let st = next_ref.fetch_add(16, AtomicOrdering::Relaxed);
                    if st >= tasks_ref.len() { break; }
                    let en = (st + 16).min(tasks_ref.len());
                    for &(p_idx, ai, mode, offset, col_read, invert) in &tasks_ref[st..en] {
                        let (ref pname, ref perm, is_phys) = fixed_perms[p_idx];
                        check_fixed_perm_all_24_pow_4(
                            pname, perm, is_phys, do_holdout,
                            &ct_ref[ai], &cr_ref[ai], &bc_ref[ai],
                            &alphas[ai], mode, offset, col_read, invert, lm,
                            &mut l_p, &mut l_cp, &mut l_hs, &mut l_hb, &mut l_top,
                        );
                    }
                }

                let mut g = sh_ref.lock().unwrap();
                for p in 1..=15 { g.0[p] += l_p[p]; }
                g.1 += l_cp;
                g.2 += l_hs;
                if let Some(c) = l_hb {
                    if g.3.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                        g.3 = Some(c);
                    }
                }
                for h in l_top { push_top(&mut g.4, h, 12); }
            });
        }
    });

    // 2. REGIME B (S_24, rots = [0,0,0,0], p = 1..7) & REGIME C (S_24 x 24^4, p = 1..5)
    let mut configs_bc = Vec::with_capacity(64);
    for ai in 0..2 {
        for mode in 0..2u8 {
            for &offset in &[0usize, 1usize] {
                for &col_read in &[true, false] {
                    for &invert in &[false, true] {
                        for &st_order in &[true, false] {
                            configs_bc.push((ai, mode, offset, col_read, invert, st_order));
                        }
                    }
                }
            }
        }
    }

    let next_bc = AtomicUsize::new(0);
    let shared_bc = Mutex::new((
        [0u64; 8], Vec::<HitRecord>::new(),
        [0u64; 6], Vec::<HitRecord>::new(),
    ));

    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_bc;
            let sh_ref = &shared_bc;
            let cfgs_ref = &configs_bc;
            let ct_ref = &ct_aidx;
            let cr_ref = &crib_aidx;

            s.spawn(move || {
                let mut lb_p = [0u64; 8];
                let mut lb_top: Vec<HitRecord> = Vec::new();
                let mut lc_p = [0u64; 6];
                let mut lc_top: Vec<HitRecord> = Vec::new();
                let mut sols = Vec::new();

                loop {
                    let idx = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if idx >= cfgs_ref.len() { break; }
                    let (ai, mode, offset, col_read, invert, st_order) = cfgs_ref[idx];
                    let alpha = &alphas[ai];
                    let ct_i = &ct_ref[ai];
                    let cr_i = &cr_ref[ai];

                    let lname = if offset == 0 { "4x24+1" } else { "1+4x24" };
                    let rname = if col_read { "ColRead" } else { "RingRead" };
                    let dname = if !invert { "fwd" } else { "inv" };
                    let mname = if mode == 0 { "Vig" } else { "Beau" };
                    let oname = if st_order { "Sub->Trans" } else { "Trans->Sub" };

                    // helper to build adj mask for a concrete key & rots, then polish perm!
                    let build_adj_and_polish = |rots_u8: &[u8; R], key_arr: &[u8; 16], p: usize, l2r_init: [usize; F]| -> ([u8; F], Vec<u8>, [u8; N], f64) {
                        let kind = if st_order { WeltKeyKind::SubThenTrans(p) } else { WeltKeyKind::TransThenSub(p) };
                        // First fill any free key slots
                        let init_perm = {
                            let mut pa = [0u8; F];
                            if !invert {
                                for c in 0..F { pa[l2r_init[c]] = c as u8; }
                            } else {
                                for k in 0..F { pa[k] = l2r_init[k] as u8; }
                            }
                            pa
                        };
                        let (filled_k, _, _) = fill_free_key_slots_w24(
                            &key_arr[0..p],
                            p,
                            &|kslice| decrypt_w24_full(ct_i, alpha, mode, &init_perm, rots_u8, offset, col_read, invert, kind, kslice),
                            lm,
                        );
                        // Build exact 24x24 compatibility mask adj[left_i] under filled_k
                        let mut adj = [0u32; F];
                        for li in 0..F {
                            let mut mj = 0u32;
                            for rj in 0..F {
                                let mut ok = true;
                                for r in 0..R {
                                    let (u, z) = if !invert {
                                        (offset + F * r + ((li + rots_u8[r] as usize) % F), if col_read { offset + R * rj + r } else { offset + F * r + rj })
                                    } else {
                                        (if col_read { offset + R * li + r } else { offset + F * r + li }, offset + F * r + ((rj + rots_u8[r] as usize) % F))
                                    };
                                    if cr_i[u] != 255 {
                                        let sl = if st_order { u % p } else { z % p };
                                        if req_key_2mode_idx(cr_i[u], ct_i[z], mode) != filled_k[sl] {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok { mj |= 1u32 << rj; }
                            }
                            adj[li] = mj;
                        }
                        let (pol_perm, pol_pt, pol_ll) = polish_perm_2swap(
                            l2r_init, &adj, invert, rots_u8, offset, col_read, kind, &filled_k, ct_i, alpha, mode, lm,
                        );
                        (pol_perm, filled_k, pol_pt, pol_ll)
                    };

                    // ── REGIME B: S_24 with rots = [0, 0, 0, 0], p = 1..7 ──
                    let zero_rots = [0usize; R];
                    let zero_rots_u8 = [0u8; R];
                    for p in 1..=7 {
                        sols.clear();
                        solve_fixed_rots_s_f(
                            F, R, &zero_rots, offset, col_read, invert, st_order,
                            mode, p, ct_i, cr_i, &mut sols,
                        );
                        for &(ka, l2r) in &sols {
                            lb_p[p] += 1;
                            let (pol_perm, filled_k, pol_pt, pol_ll) = build_adj_and_polish(&zero_rots_u8, &ka, p, l2r);
                            push_top(&mut lb_top, HitRecord {
                                regime: "RegimeB_S24_no_rot",
                                desc: format!("S24_noRot/{}/{}/{}/{}/{}/{}/p={}", lname, rname, dname, alpha.name, mname, oname, p),
                                p,
                                unk_ll: pol_ll,
                                unk_ioc: unknown_ioc(&pol_pt),
                                ene_hits: 13,
                                bc_hits: 11,
                                perm: pol_perm,
                                rots: zero_rots_u8,
                                key: filled_k,
                                pt: pol_pt,
                            }, 12);
                        }
                    }

                    // ── REGIME C: S_24 x ALL 24^4 Ring Rotations, p = 1..5 ──
                    if col_read && invert {
                        // 4 full-crib facets k in {6,7,16,17} for EVERY rots -> direct MRV across 13,824 canonical rots!
                        for r1 in 0..F {
                            for r2 in 0..F {
                                for r3 in 0..F {
                                    let rots = [0, r1, r2, r3];
                                    let rots_u8 = [0, r1 as u8, r2 as u8, r3 as u8];
                                    for p in 1..=5 {
                                        sols.clear();
                                        solve_fixed_rots_s_f(
                                            F, R, &rots, offset, col_read, invert, st_order,
                                            mode, p, ct_i, cr_i, &mut sols,
                                        );
                                        for &(ka, l2r) in &sols {
                                            lc_p[p] += 1;
                                            let (pol_perm, filled_k, pol_pt, pol_ll) = build_adj_and_polish(&rots_u8, &ka, p, l2r);
                                            push_top(&mut lc_top, HitRecord {
                                                regime: "RegimeC_S24_x_24pow4",
                                                desc: format!("S24_4Rot/{}/{}/{}/{}/{}/{}/p={}", lname, rname, dname, alpha.name, mname, oname, p),
                                                p,
                                                unk_ll: pol_ll,
                                                unk_ioc: unknown_ioc(&pol_pt),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                perm: pol_perm,
                                                rots: rots_u8,
                                                key: filled_k,
                                                pt: pol_pt,
                                            }, 12);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Precompute right_z (independent of rots for invert=false, depends on rots for !col_read && invert=true)
                        for p in 1..=5 {
                            let cand_keys = generate_ring_multiset_keys(
                                F, R, offset, col_read, invert, st_order, mode, p, ct_i, cr_i,
                            );
                            if cand_keys.is_empty() {
                                continue;
                            }
                            for ka in cand_keys {
                                // Precompute wanted/decrypted values!
                                for r1 in 0..F {
                                    for r2 in 0..F {
                                        for r3 in 0..F {
                                            let rots = [0usize, r1, r2, r3];
                                            let mut adj = [0u32; F];
                                            let mut possible = true;
                                            let mut union_all = 0u32;
                                            for li in 0..F {
                                                let mut mj = 0u32;
                                                // Check if li has any cribs first
                                                let mut has_any = false;
                                                let mut reqs = [(0usize, 0usize, 0u8); 4];
                                                let mut n_rq = 0usize;
                                                for r in 0..R {
                                                    let u = if !invert {
                                                        offset + F * r + ((li + rots[r]) % F)
                                                    } else {
                                                        offset + F * r + li
                                                    };
                                                    if cr_i[u] != 255 {
                                                        has_any = true;
                                                        reqs[n_rq] = (r, u, cr_i[u]);
                                                        n_rq += 1;
                                                    }
                                                }
                                                if !has_any {
                                                    mj = 0xFF_FFFF;
                                                } else {
                                                    for rj in 0..F {
                                                        let mut ok = true;
                                                        for q in 0..n_rq {
                                                            let (r, u, pv) = reqs[q];
                                                            let z = if !invert {
                                                                if col_read { offset + R * rj + r } else { offset + F * r + rj }
                                                            } else {
                                                                offset + F * r + ((rj + rots[r]) % F)
                                                            };
                                                            let sl = if st_order { u % p } else { z % p };
                                                            if req_key_2mode_idx(pv, ct_i[z], mode) != ka[sl] {
                                                                ok = false;
                                                                break;
                                                            }
                                                        }
                                                        if ok { mj |= 1u32 << rj; }
                                                    }
                                                }
                                                if mj == 0 {
                                                    possible = false;
                                                    break;
                                                }
                                                adj[li] = mj;
                                                union_all |= mj;
                                            }
                                            if !possible || union_all != 0xFF_FFFF {
                                                continue;
                                            }
                                            if let Some(l2r) = bipartite_match_mask(&adj, F) {
                                                lc_p[p] += 1;
                                                let rots_u8 = [0, r1 as u8, r2 as u8, r3 as u8];
                                                let (pol_perm, filled_k, pol_pt, pol_ll) = build_adj_and_polish(&rots_u8, &ka, p, l2r);
                                                push_top(&mut lc_top, HitRecord {
                                                    regime: "RegimeC_S24_x_24pow4",
                                                    desc: format!("S24_4Rot/{}/{}/{}/{}/{}/{}/p={}", lname, rname, dname, alpha.name, mname, oname, p),
                                                    p,
                                                    unk_ll: pol_ll,
                                                    unk_ioc: unknown_ioc(&pol_pt),
                                                    ene_hits: 13,
                                                    bc_hits: 11,
                                                    perm: pol_perm,
                                                    rots: rots_u8,
                                                    key: filled_k,
                                                    pt: pol_pt,
                                                }, 12);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let mut g = sh_ref.lock().unwrap();
                for p in 1..=7 { g.0[p] += lb_p[p]; }
                for h in lb_top { push_top(&mut g.1, h, 12); }
                for p in 1..=5 { g.2[p] += lc_p[p]; }
                for h in lc_top { push_top(&mut g.3, h, 12); }
            });
        }
    });

    let ga = shared_a.into_inner().unwrap();
    let gbc = shared_bc.into_inner().unwrap();

    JobSummary {
        id: job_id.to_string(),
        reg_a_sat_by_p: ga.0,
        reg_a_coupled_sat: ga.1,
        reg_a_hold_sat: ga.2,
        reg_a_hold_best: ga.3,
        reg_a_top: ga.4,
        reg_b_sat_by_p: gbc.0,
        reg_b_top: gbc.1,
        reg_c_sat_by_p: gbc.2,
        reg_c_top: gbc.3,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn load_fixed_perms_tsv(path: &str) -> Vec<(String, [u8; F], bool)> {
    let f = File::open(path).expect("Failed to open fixed_perms.tsv");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 3);
        let name = parts[0].to_string();
        let nums: Vec<u8> = parts[1].split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(nums.len(), F);
        let mut arr = [0u8; F];
        arr.copy_from_slice(&nums);
        let is_phys = parts[2] == "1";
        out.push((name, arr, is_phys));
    }
    out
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
    let mut perms_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--perms" => { perms_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t_ora = Instant::now();
    let oracle_checks = run_mini_weltzeituhr_oracle();
    println!(
        "  [Rust] Miniature Weltzeituhr (N=19 = 3x6+1, 17.5M states/cond) exhaustive oracles PASS ({}/{} in {:.3}s)",
        oracle_checks, oracle_checks, t_ora.elapsed().as_secs_f64()
    );

    let alphas = [
        AlphaMap::new("STD", STD_ALPHA),
        AlphaMap::new("KRYPTOS", KRY_ALPHA),
    ];
    let fixed_perms = load_fixed_perms_tsv(&perms_path);
    let lm = BigramLm::load(&lm_path);

    let jf = File::open(&jobs_path).expect("Failed to open jobs.tsv");
    let mut jobs = Vec::new();
    for line in BufReader::new(jf).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 3);
        let id = parts[0].to_string();
        let ct_s = parts[1];
        assert_eq!(ct_s.len(), N);
        let mut ct = [0u8; N];
        for (k, b) in ct_s.bytes().enumerate() { ct[k] = b - b'A'; }
        let do_hold = parts[2] == "1";
        jobs.push((id, ct, do_hold));
    }

    let t_all = Instant::now();
    let mut summaries = Vec::with_capacity(jobs.len());
    for (idx_j, (jid, ct, do_hold)) in jobs.iter().enumerate() {
        let sum = solve_job(jid, ct, *do_hold, &fixed_perms, &alphas, &lm, n_threads);
        let a_tot: u64 = sum.reg_a_sat_by_p[1..=15].iter().sum::<u64>() + sum.reg_a_coupled_sat;
        let b_tot: u64 = sum.reg_b_sat_by_p[1..=7].iter().sum();
        let c_tot: u64 = sum.reg_c_sat_by_p[1..=5].iter().sum();
        println!(
            "  [Rust] [{:02}/{}] {:26} | RegA={} (hold={}) RegB(S24,p<=7)={} RegC(S24x24^4,p<=5)={} | {:.2}s",
            idx_j + 1, jobs.len(), sum.id,
            a_tot, sum.reg_a_hold_sat, b_tot, c_tot, sum.elapsed_sec
        );
        summaries.push(sum);
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", oracle_checks).unwrap();
    writeln!(out, "  \"n_fixed_perms\": {},", fixed_perms.len()).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, s) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"elapsed_sec\":{:.4},\"reg_a_sat_by_p\":{},\"reg_a_coupled_sat\":{},\"reg_a_hold_sat\":{},\"reg_a_hold_best\":{},\"reg_a_top\":{},\"reg_b_sat_by_p\":{},\"reg_b_top\":{},\"reg_c_sat_by_p\":{},\"reg_c_top\":{}}}{}",
            s.id,
            s.elapsed_sec,
            fmt_u64_slice(&s.reg_a_sat_by_p[1..=15]),
            s.reg_a_coupled_sat,
            s.reg_a_hold_sat,
            fmt_opt_hit(&s.reg_a_hold_best),
            fmt_hit_vec(&s.reg_a_top),
            fmt_u64_slice(&s.reg_b_sat_by_p[1..=7]),
            fmt_hit_vec(&s.reg_b_top),
            fmt_u64_slice(&s.reg_c_sat_by_p[1..=5]),
            fmt_hit_vec(&s.reg_c_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
