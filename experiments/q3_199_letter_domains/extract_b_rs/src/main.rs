use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";

const INV13: [u8; 13] = [0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12];
const ENG_LOGP: [f64; 26] = [
    -2.50507, -4.20505, -3.58200, -3.15755, -2.06341, -3.80407, -3.90455, -2.79786,
    -2.66413, -6.48249, -4.86394, -3.21265, -3.72721, -2.69578, -2.58933, -3.94816,
    -6.95905, -2.81558, -2.76034, -2.40174, -3.59066, -4.62742, -3.74651, -6.50229,
    -3.92511, -7.20886,
];

type Mat3 = [[u8; 3]; 3];

// =========================================================================
// Shared exact pruned GF(13) projective solver
// =========================================================================

fn compute_all_same_mask(gf2_sols: &[u32], k: usize) -> [u32; 26] {
    let mut mask = [0u32; 26];
    if gf2_sols.is_empty() {
        return mask;
    }
    for a in 0..k {
        let mut m = 0u32;
        for b in 0..k {
            if a == b {
                continue;
            }
            let mut always_same = true;
            for &s in gf2_sols {
                if ((s >> a) & 1) != ((s >> b) & 1) {
                    always_same = false;
                    break;
                }
            }
            if always_same {
                m |= 1u32 << b;
            }
        }
        mask[a] = m;
    }
    mask
}

/// Exact projective GF(13) solver with early column-freeze + forced-same-parity pruning.
/// Returns: 0 = UNSAT, 1 = SAT (sols filled), 2 = NODE_CAP_EXCEEDED
fn solve_f13_pruned(
    basis_in: &[[u8; 26]],
    d: usize,
    k: usize,
    all_same_mask: &[u32; 26],
    node_cap: u64,
    out: &mut Vec<[u8; 26]>,
    nodes_used: &mut u64,
) -> u8 {
    out.clear();
    *nodes_used = 0;
    if d == 0 {
        return 0;
    }

    // Order basis vectors greedily so columns freeze as early as possible
    let mut col_support = [0u32; 26];
    for j in 0..k {
        for bi in 0..d {
            if basis_in[bi][j] != 0 {
                col_support[j] |= 1u32 << bi;
            }
        }
    }
    let mut chosen_mask = 0u32;
    let mut order = Vec::with_capacity(d);
    for _ in 0..d {
        let mut best_bi = 0usize;
        let mut best_score = -1i32;
        for bi in 0..d {
            if (chosen_mask >> bi) & 1 != 0 {
                continue;
            }
            let next_mask = chosen_mask | (1u32 << bi);
            let mut newly_frozen = 0i32;
            for j in 0..k {
                let s = col_support[j];
                if s != 0 && (s & !next_mask) == 0 && (s & !chosen_mask) != 0 {
                    newly_frozen += 1;
                }
            }
            // Tie-break: prefer smaller support (fewer active columns)
            let score = newly_frozen * 100 - (basis_in[bi][..k].iter().filter(|&&v| v != 0).count() as i32);
            if score > best_score {
                best_score = score;
                best_bi = bi;
            }
        }
        order.push(best_bi);
        chosen_mask |= 1u32 << best_bi;
    }

    let mut basis = vec![[0u8; 26]; d];
    for (idx, &bi) in order.iter().enumerate() {
        basis[idx] = basis_in[bi];
    }

    // Determine freeze step for each column j in 0..k
    let mut freeze_at: Vec<Vec<usize>> = vec![Vec::new(); d + 1];
    for j in 0..k {
        let mut last = None;
        for idx in 0..d {
            if basis[idx][j] != 0 {
                last = Some(idx);
            }
        }
        match last {
            None => freeze_at[0].push(j), // always 0!
            Some(l) => freeze_at[l + 1].push(j),
        }
    }

    // Check always-0 columns right away
    let mut init_cnt = [0u8; 13];
    let mut init_first = [255u8; 13];
    for &j in &freeze_at[0] {
        if init_cnt[0] == 1 {
            let a = init_first[0] as usize;
            if (all_same_mask[a] >> j) & 1 != 0 {
                return 0;
            }
        } else if init_cnt[0] >= 2 {
            return 0;
        } else {
            init_first[0] = j as u8;
        }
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
        cols: &[usize],
        cur: &[u8; 26],
        cnt: &mut [u8; 13],
        first: &mut [u8; 13],
        all_same_mask: &[u32; 26],
    ) -> bool {
        for &j in cols {
            let v = cur[j] as usize;
            let c = cnt[v];
            if c >= 2 {
                return false;
            }
            if c == 1 {
                let a = first[v] as usize;
                if (all_same_mask[a] >> j) & 1 != 0 {
                    return false;
                }
            } else {
                first[v] = j as u8;
            }
            cnt[v] = c + 1;
        }
        true
    }

    fn rec(
        idx: usize,
        has_lead: bool,
        cur: &[u8; 26],
        cnt: &[u8; 13],
        first: &[u8; 13],
        ctx: &mut Ctx,
    ) {
        if ctx.aborted {
            return;
        }
        ctx.nodes += 1;
        if ctx.nodes > ctx.node_cap {
            ctx.aborted = true;
            return;
        }
        if idx == ctx.d {
            if !has_lead {
                return;
            }
            ctx.out.push(*cur);
            return;
        }

        let bv = &ctx.basis[idx];
        let fcols = &ctx.freeze_at[idx + 1];

        if !has_lead {
            // coeff = 0
            {
                let mut c2 = *cnt;
                let mut f2 = *first;
                if apply_freeze(fcols, cur, &mut c2, &mut f2, ctx.all_same_mask) {
                    rec(idx + 1, false, cur, &c2, &f2, ctx);
                }
            }
            if ctx.aborted {
                return;
            }
            // coeff = 1 (leading)
            {
                let mut nxt = *cur;
                for j in 0..ctx.k {
                    let s = nxt[j] + bv[j];
                    nxt[j] = if s >= 13 { s - 13 } else { s };
                }
                let mut c2 = *cnt;
                let mut f2 = *first;
                if apply_freeze(fcols, &nxt, &mut c2, &mut f2, ctx.all_same_mask) {
                    rec(idx + 1, true, &nxt, &c2, &f2, ctx);
                }
            }
        } else {
            let mut nxt = *cur;
            {
                let mut c2 = *cnt;
                let mut f2 = *first;
                if apply_freeze(fcols, &nxt, &mut c2, &mut f2, ctx.all_same_mask) {
                    rec(idx + 1, true, &nxt, &c2, &f2, ctx);
                }
            }
            for _ in 1..13 {
                if ctx.aborted {
                    return;
                }
                for j in 0..ctx.k {
                    let s = nxt[j] + bv[j];
                    nxt[j] = if s >= 13 { s - 13 } else { s };
                }
                let mut c2 = *cnt;
                let mut f2 = *first;
                if apply_freeze(fcols, &nxt, &mut c2, &mut f2, ctx.all_same_mask) {
                    rec(idx + 1, true, &nxt, &c2, &f2, ctx);
                }
            }
        }
    }

    let zero = [0u8; 26];
    let mut ctx = Ctx {
        d,
        k,
        basis: &basis,
        freeze_at: &freeze_at,
        all_same_mask,
        node_cap,
        nodes: 0,
        aborted: false,
        out,
    };
    rec(0, false, &zero, &init_cnt, &init_first, &mut ctx);
    *nodes_used = ctx.nodes;
    if ctx.aborted {
        2
    } else if ctx.out.is_empty() {
        0
    } else {
        1
    }
}

// =========================================================================
// Part 1: Small-entry linear 3x3 Hill audit (GF13 > d4)
// =========================================================================

struct BlockData {
    align: usize,
    n_blocks: usize,
    p_comp: [[u8; 3]; 8],
    c_comp: [[u8; 3]; 8],
    used_letters: [u8; 26],
    k: usize,
}

fn det3_mod2(a: &Mat3) -> u8 {
    let d0 = a[0][0] & ((a[1][1] & a[2][2]) ^ (a[1][2] & a[2][1]));
    let d1 = a[0][1] & ((a[1][0] & a[2][2]) ^ (a[1][2] & a[2][0]));
    let d2 = a[0][2] & ((a[1][0] & a[2][1]) ^ (a[1][1] & a[2][0]));
    d0 ^ d1 ^ d2
}

fn det3_mod13(a: &Mat3) -> u8 {
    let m = |x: i32| ((x % 13) + 13) % 13;
    let d0 = a[0][0] as i32 * (a[1][1] as i32 * a[2][2] as i32 - a[1][2] as i32 * a[2][1] as i32);
    let d1 = a[0][1] as i32 * (a[1][0] as i32 * a[2][2] as i32 - a[1][2] as i32 * a[2][0] as i32);
    let d2 = a[0][2] as i32 * (a[1][0] as i32 * a[2][1] as i32 - a[1][1] as i32 * a[2][0] as i32);
    m(d0 - d1 + d2) as u8
}

fn mat2_to_id(a: &Mat3) -> usize {
    let mut id = 0usize;
    for r in 0..3 {
        for c in 0..3 {
            id = (id << 1) | ((a[r][c] & 1) as usize);
        }
    }
    id
}

fn inv3_mod26(a: &Mat3) -> Option<Mat3> {
    let m26 = |x: i32| ((x % 26) + 26) % 26;
    let c00 = a[1][1] as i32 * a[2][2] as i32 - a[1][2] as i32 * a[2][1] as i32;
    let c01 = -(a[1][0] as i32 * a[2][2] as i32 - a[1][2] as i32 * a[2][0] as i32);
    let c02 = a[1][0] as i32 * a[2][1] as i32 - a[1][1] as i32 * a[2][0] as i32;
    let c10 = -(a[0][1] as i32 * a[2][2] as i32 - a[0][2] as i32 * a[2][1] as i32);
    let c11 = a[0][0] as i32 * a[2][2] as i32 - a[0][2] as i32 * a[2][0] as i32;
    let c12 = -(a[0][0] as i32 * a[2][1] as i32 - a[0][1] as i32 * a[2][0] as i32);
    let c20 = a[0][1] as i32 * a[1][2] as i32 - a[0][2] as i32 * a[1][1] as i32;
    let c21 = -(a[0][0] as i32 * a[1][2] as i32 - a[0][2] as i32 * a[1][0] as i32);
    let c22 = a[0][0] as i32 * a[1][1] as i32 - a[0][1] as i32 * a[1][0] as i32;
    let det = m26(a[0][0] as i32 * c00 + a[0][1] as i32 * c01 + a[0][2] as i32 * c02);
    let mut inv_d = -1i32;
    for x in 1..26 {
        if (det * x) % 26 == 1 {
            inv_d = x;
            break;
        }
    }
    if inv_d < 0 {
        return None;
    }
    let adj = [[c00, c10, c20], [c01, c11, c21], [c02, c12, c22]];
    let mut out = [[0u8; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = m26(adj[r][c] * inv_d) as u8;
        }
    }
    Some(out)
}

fn build_block_data(ct: &[u8; N], crib: &[u8; N], align: usize) -> BlockData {
    let mut raw_p = [[0u8; 3]; 8];
    let mut raw_c = [[0u8; 3]; 8];
    let mut nb = 0usize;
    let mut used_mask = 0u32;
    let mut pos = align;
    while pos + 2 < N {
        if crib[pos] < 26 && crib[pos + 1] < 26 && crib[pos + 2] < 26 {
            for j in 0..3 {
                raw_p[nb][j] = crib[pos + j];
                raw_c[nb][j] = ct[pos + j];
                used_mask |= (1u32 << raw_p[nb][j]) | (1u32 << raw_c[nb][j]);
            }
            nb += 1;
        }
        pos += 3;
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
    let mut p_comp = [[0u8; 3]; 8];
    let mut c_comp = [[0u8; 3]; 8];
    for b in 0..nb {
        for j in 0..3 {
            p_comp[b][j] = letter_to_u[raw_p[b][j] as usize];
            c_comp[b][j] = letter_to_u[raw_c[b][j] as usize];
        }
    }
    BlockData { align, n_blocks: nb, p_comp, c_comp, used_letters, k }
}

fn solve_gf2_linear(a2: &Mat3, bd: &BlockData) -> Vec<u32> {
    let k = bd.k;
    let nb = bd.n_blocks;
    let m = 3 * nb;
    let mut rows = [0u32; 24];
    let mut ri = 0usize;
    for b in 0..nb {
        for r in 0..3 {
            let mut row = 1u32 << bd.c_comp[b][r];
            for j in 0..3 {
                if a2[r][j] != 0 {
                    row ^= 1u32 << bd.p_comp[b][j];
                }
            }
            rows[ri] = row;
            ri += 1;
        }
    }
    let mut piv_col = [255usize; 24];
    let mut is_piv = [false; 26];
    let mut r = 0usize;
    for c in 0..k {
        if r >= m { break; }
        let bit = 1u32 << c;
        let mut piv = m;
        for i in r..m {
            if (rows[i] & bit) != 0 { piv = i; break; }
        }
        if piv == m { continue; }
        rows.swap(r, piv);
        let prow = rows[r];
        for i in 0..m {
            if i != r && (rows[i] & bit) != 0 { rows[i] ^= prow; }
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
            for i in 0..r {
                if ((rows[i] >> fc) & 1) != 0 { v |= 1u32 << piv_col[i]; }
            }
            basis[d] = v;
            d += 1;
        }
    }
    let lo_hw = k.saturating_sub(13) as u32;
    let hi_hw = k.min(13) as u32;
    let mut out = Vec::new();
    let mut cur = 0u32;
    if lo_hw == 0 { out.push(0); }
    let mut prev_g = 0usize;
    for step in 1..(1usize << d) {
        let g = step ^ (step >> 1);
        let bit = (g ^ prev_g).trailing_zeros() as usize;
        cur ^= basis[bit];
        prev_g = g;
        let hw = cur.count_ones();
        if hw >= lo_hw && hw <= hi_hw { out.push(cur); }
    }
    out
}

fn hill_f13_nullspace(a13: &Mat3, bd: &BlockData) -> Vec<[u8; 26]> {
    let k = bd.k;
    let nb = bd.n_blocks;
    let m = 3 * nb;
    let mut mat = [[0u8; 26]; 24];
    let mut row_i = 0usize;
    for b in 0..nb {
        for r in 0..3 {
            let row = &mut mat[row_i];
            let cb = bd.c_comp[b][r] as usize;
            row[cb] = (row[cb] + 1) % 13;
            for j in 0..3 {
                let coeff = a13[r][j];
                if coeff != 0 {
                    let pb = bd.p_comp[b][j] as usize;
                    row[pb] = (row[pb] + 13 - coeff) % 13;
                }
            }
            row_i += 1;
        }
    }
    let mut piv_col = [255usize; 24];
    let mut is_piv = [false; 26];
    let mut r = 0usize;
    for c in 0..k {
        if r >= m { break; }
        let mut piv = m;
        for i in r..m {
            if mat[i][c] != 0 { piv = i; break; }
        }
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
            for ri in 0..r {
                let v = mat[ri][fc];
                if v != 0 { bv[piv_col[ri]] = 13 - v; }
            }
            basis.push(bv);
        }
    }
    basis
}

fn check_hill_crt(
    ct: &[u8; N],
    crib: &[u8; N],
    bd: &BlockData,
    a26: &Mat3,
    v13_list: &[[u8; 26]],
    m2_list: &[u32],
) -> (usize, usize, Option<(String, String)>) {
    let k = bd.k;
    let ainv = match inv3_mod26(a26) {
        Some(x) => x,
        None => return (0, 0, None),
    };
    let mut crt_bijection_ok = 0usize;
    let mut boundary_ok = 0usize;
    let mut sample: Option<(String, String)> = None;
    for v13 in v13_list {
        let mut first = [255u8; 13];
        let mut pairs = [(0u8, 0u8); 13];
        let mut np = 0usize;
        for i in 0..k {
            let r = v13[i] as usize;
            if first[r] == 255 {
                first[r] = i as u8;
            } else {
                pairs[np] = (first[r], i as u8);
                np += 1;
            }
        }
        for &m2 in m2_list {
            let mut ok = true;
            for pi in 0..np {
                let (a, b) = pairs[pi];
                if ((m2 >> a) & 1) == ((m2 >> b) & 1) {
                    ok = false;
                    break;
                }
            }
            if !ok { continue; }
            crt_bijection_ok += 1;

            let mut x_map = [255u8; 26];
            let mut inv_x = [255u8; 26];
            for i in 0..k {
                let b2 = ((m2 >> i) & 1) as u8;
                let r13 = v13[i];
                let val = (13 * b2 + 14 * r13) % 26;
                let l = bd.used_letters[i] as usize;
                x_map[l] = val;
                inv_x[val as usize] = l as u8;
            }
            let mut pt = [255u8; N];
            let mut b_ok = true;
            let mut pos = bd.align;
            while pos + 2 < N {
                let c0 = x_map[ct[pos] as usize];
                let c1 = x_map[ct[pos + 1] as usize];
                let c2 = x_map[ct[pos + 2] as usize];
                if c0 < 26 && c1 < 26 && c2 < 26 {
                    for r in 0..3 {
                        let pv = ((ainv[r][0] as u16 * c0 as u16
                            + ainv[r][1] as u16 * c1 as u16
                            + ainv[r][2] as u16 * c2 as u16) % 26) as usize;
                        let dec_ch = inv_x[pv];
                        if crib[pos + r] < 26 {
                            if dec_ch < 26 {
                                if dec_ch != crib[pos + r] { b_ok = false; break; }
                            } else if x_map[crib[pos + r] as usize] < 26 {
                                b_ok = false; break;
                            }
                        }
                        pt[pos + r] = dec_ch;
                    }
                    if !b_ok { break; }
                }
                pos += 3;
            }
            if b_ok {
                boundary_ok += 1;
                if sample.is_none() {
                    let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                    let al_s: String = inv_x.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                    sample = Some((pt_s, al_s));
                }
            }
        }
    }
    (crt_bijection_ok, boundary_ok, sample)
}

fn audit_hill(ct: &[u8; N], crib: &[u8; N]) {
    let t0 = Instant::now();
    let bds = vec![
        build_block_data(ct, crib, 0),
        build_block_data(ct, crib, 1),
        build_block_data(ct, crib, 2),
    ];
    let mut gf2_tbl: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); 512]; 3];
    for al in 0..3 {
        for id in 0..512usize {
            let mut a2 = [[0u8; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    a2[r][c] = ((id >> (8 - (r * 3 + c))) & 1) as u8;
                }
            }
            if det3_mod2(&a2) == 0 { continue; }
            gf2_tbl[al][id] = solve_gf2_linear(&a2, &bds[al]);
        }
    }

    let vals = [0u8, 1, 2, 25];
    let mut found = 0usize;
    println!("=== PART 1: Small-entry linear 3x3 Hill (GF13 > d4) ===");
    for mask in 0..(1u32 << 18) {
        let a26: Mat3 = [
            [vals[(mask & 3) as usize], vals[((mask >> 2) & 3) as usize], vals[((mask >> 4) & 3) as usize]],
            [vals[((mask >> 6) & 3) as usize], vals[((mask >> 8) & 3) as usize], vals[((mask >> 10) & 3) as usize]],
            [vals[((mask >> 12) & 3) as usize], vals[((mask >> 14) & 3) as usize], vals[((mask >> 16) & 3) as usize]],
        ];
        let a2: Mat3 = [
            [a26[0][0] & 1, a26[0][1] & 1, a26[0][2] & 1],
            [a26[1][0] & 1, a26[1][1] & 1, a26[1][2] & 1],
            [a26[2][0] & 1, a26[2][1] & 1, a26[2][2] & 1],
        ];
        if det3_mod2(&a2) == 0 { continue; }
        let a13: Mat3 = [
            [a26[0][0] % 13, a26[0][1] % 13, a26[0][2] % 13],
            [a26[1][0] % 13, a26[1][1] % 13, a26[1][2] % 13],
            [a26[2][0] % 13, a26[2][1] % 13, a26[2][2] % 13],
        ];
        if det3_mod13(&a13) == 0 { continue; }
        let id2 = mat2_to_id(&a26);
        for al in 0..3 {
            let m2_list = &gf2_tbl[al][id2];
            if m2_list.is_empty() { continue; }
            let basis = hill_f13_nullspace(&a13, &bds[al]);
            let d = basis.len();
            if d > 4 {
                found += 1;
                let all_same = compute_all_same_mask(m2_list, bds[al].k);
                let mut v13_out = Vec::new();
                let mut nodes = 0u64;
                let st = solve_f13_pruned(&basis, d, bds[al].k, &all_same, 50_000_000, &mut v13_out, &mut nodes);
                let (crt_ok, bnd_ok, sample) = if st == 1 {
                    check_hill_crt(ct, crib, &bds[al], &a26, &v13_out, m2_list)
                } else {
                    (0, 0, None)
                };
                println!(
                    "  Case #{}: align={}, k={}, n_blocks={}, d={}, n_gf2={}, st={}, nodes={}, n_v13={}, crt_ok={}, boundary_ok={}, mat26={:?}",
                    found, al, bds[al].k, bds[al].n_blocks, d, m2_list.len(), st, nodes, v13_out.len(), crt_ok, bnd_ok, a26
                );
                if let Some((pt_s, al_s)) = sample {
                    println!("    SAMPLE PT:    {}", pt_s);
                    println!("    SAMPLE ALPHA: {}", al_s);
                }
            }
        }
    }
    println!("  Total GF13 > d4 cases found: {} (elapsed {:.3}s)\n", found, t0.elapsed().as_secs_f64());
}

// =========================================================================
// Part 2: Quagmire III + transposition audit (GF13 > d5)
// =========================================================================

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

fn q3_f13_nullspace(eq_triples: &[(u8, u8, u8)], mode: u8, k: usize) -> Vec<[u8; 26]> {
    let m = eq_triples.len();
    let mut mat = [[0u8; 26]; 24];
    for (i, &(y, x, kv)) in eq_triples.iter().enumerate() {
        let row = &mut mat[i];
        row[y as usize] = (row[y as usize] + 1) % 13;
        match mode {
            0 => {
                row[x as usize] = (row[x as usize] + 12) % 13;
                row[kv as usize] = (row[kv as usize] + 12) % 13;
            }
            1 => {
                row[x as usize] = (row[x as usize] + 1) % 13;
                row[kv as usize] = (row[kv as usize] + 12) % 13;
            }
            _ => {
                row[x as usize] = (row[x as usize] + 12) % 13;
                row[kv as usize] = (row[kv as usize] + 1) % 13;
            }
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

fn score_decrypted_unknown(pt: &[u8; N], is_crib: &[bool; N]) -> (f64, f64, usize) {
    let mut counts = [0u32; 26];
    let mut n_known = 0usize;
    let mut ll = 0.0f64;
    for i in 0..N {
        if is_crib[i] { continue; }
        let v = pt[i];
        if v < 26 {
            counts[v as usize] += 1;
            ll += ENG_LOGP[v as usize];
            n_known += 1;
        }
    }
    if n_known < 20 { return (-999.0, 0.0, n_known); }
    let avg_ll = ll / (n_known as f64);
    let mut num = 0u64;
    for &c in &counts { if c > 1 { num += (c as u64) * ((c - 1) as u64); } }
    let ioc = (num as f64) / ((n_known * (n_known - 1)) as f64);
    let coverage_pen = if n_known < 35 { -5.0 } else { 0.0 };
    (avg_ll + 15.0 * ioc.min(0.085) + coverage_pen, ioc, n_known)
}

#[derive(Default)]
struct Q3AuditStats {
    total_gt_d5: u64,
    by_d: BTreeMap<usize, u64>,
    by_order: BTreeMap<&'static str, u64>,
    resolved_gf13_unsat: u64,
    resolved_crt_unsat: u64,
    resolved_sat: u64,
    still_undetermined: u64,
    undetermined_by_d: BTreeMap<usize, u64>,
    undetermined_ids: Vec<String>,
    sat_hits: Vec<(f64, f64, usize, String, String)>,
}

impl Q3AuditStats {
    fn merge(&mut self, o: Q3AuditStats) {
        self.total_gt_d5 += o.total_gt_d5;
        for (k, v) in o.by_d { *self.by_d.entry(k).or_insert(0) += v; }
        for (k, v) in o.by_order { *self.by_order.entry(k).or_insert(0) += v; }
        self.resolved_gf13_unsat += o.resolved_gf13_unsat;
        self.resolved_crt_unsat += o.resolved_crt_unsat;
        self.resolved_sat += o.resolved_sat;
        self.still_undetermined += o.still_undetermined;
        for (k, v) in o.undetermined_by_d { *self.undetermined_by_d.entry(k).or_insert(0) += v; }
        self.undetermined_ids.extend(o.undetermined_ids);
        self.sat_hits.extend(o.sat_hits);
    }
}

fn audit_q3(ct: &[u8; N], trans_file: &str, out_ids_file: &str, out_sat_file: &str, node_cap: u64, threads: usize) {
    let t0 = Instant::now();
    let trans_list = Arc::new(load_transpositions(trans_file));
    let n_trans = trans_list.len();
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
    let cp_arc = Arc::new(crib_pos);
    let cv_arc = Arc::new(crib_val);
    let next_idx = Arc::new(Mutex::new(0usize));
    let global = Arc::new(Mutex::new(Q3AuditStats::default()));
    let mode_names = ["Vig", "Beau", "VarBeau"];

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let tl = Arc::clone(&trans_list);
        let cp = Arc::clone(&cp_arc);
        let cv = Arc::clone(&cv_arc);
        let ni = Arc::clone(&next_idx);
        let gs = Arc::clone(&global);
        let ct_copy = *ct;
        handles.push(thread::spawn(move || {
            let mut local = Q3AuditStats::default();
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
                            for i in 0..N { m_arr[i] = ct_copy[tr.inv_perm[i] as usize]; }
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
                                        (ct_copy[j], ct_copy[k_j])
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
                                let st2 = solve_gf2_used(&eq_gf2[..num_eqs], k, &mut gf2_sols);
                                if st2 != 1 { continue; }

                                let all_same = compute_all_same_mask(&gf2_sols, k);
                                let order_s = if is_sub_trans { "Sub->Trans" } else { "Trans->Sub" };
                                let dir_s = if is_rev { "rev" } else { "fwd" };

                                for mode in 0u8..3u8 {
                                    let basis = q3_f13_nullspace(&comp_triples[..num_eqs], mode, k);
                                    let d = basis.len();
                                    if d <= 5 { continue; }

                                    local.total_gt_d5 += 1;
                                    *local.by_d.entry(d).or_insert(0) += 1;
                                    *local.by_order.entry(order_s).or_insert(0) += 1;

                                    let mut nodes = 0u64;
                                    let st13 = solve_f13_pruned(&basis, d, k, &all_same, node_cap, &mut gf13_sols, &mut nodes);
                                    if st13 == 0 {
                                        local.resolved_gf13_unsat += 1;
                                        continue;
                                    }
                                    if st13 == 2 {
                                        local.still_undetermined += 1;
                                        *local.undetermined_by_d.entry(d).or_insert(0) += 1;
                                        local.undetermined_ids.push(format!(
                                            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                                            tr.name, order_s, dir_s, lag, mode_names[mode as usize], num_eqs, k, d, gf2_sols.len()
                                        ));
                                        continue;
                                    }
                                    // Check CRT
                                    let mut any_crt = false;
                                    let mut best_sc = -9999.0f64;
                                    let mut best_ioc = 0.0f64;
                                    let mut best_unk = 0usize;
                                    let mut best_pt = String::new();
                                    for v13 in &gf13_sols {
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
                                        for &m2 in &gf2_sols {
                                            let mut ok = true;
                                            for pi in 0..npairs {
                                                let (a, b) = pairs[pi];
                                                if ((m2 >> a) & 1) == ((m2 >> b) & 1) {
                                                    ok = false; break;
                                                }
                                            }
                                            if !ok { continue; }
                                            any_crt = true;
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
                                                for j in 0..N {
                                                    let k_j = if is_rev {
                                                        if j + lag >= N { continue; }
                                                        j + lag
                                                    } else {
                                                        if j < lag { continue; }
                                                        j - lag
                                                    };
                                                    let yv = x_map[ct_copy[j] as usize];
                                                    let kv = x_map[ct_copy[k_j] as usize];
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
                                            let (sc, ioc, unk) = score_decrypted_unknown(&pt, &is_crib);
                                            if sc > best_sc {
                                                best_sc = sc;
                                                best_ioc = ioc;
                                                best_unk = unk;
                                                best_pt = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
                                            }
                                        }
                                    }
                                    if any_crt {
                                        local.resolved_sat += 1;
                                        let id_str = format!(
                                            "{}|{}|{}|L={}|{}|eq={}|k={}|d={}",
                                            tr.name, order_s, dir_s, lag, mode_names[mode as usize], num_eqs, k, d
                                        );
                                        local.sat_hits.push((best_sc, best_ioc, best_unk, id_str, best_pt));
                                    } else {
                                        local.resolved_crt_unsat += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            gs.lock().unwrap().merge(local);
        }));
    }
    for h in handles { h.join().unwrap(); }

    let mut st = Arc::try_unwrap(global).ok().unwrap().into_inner().unwrap();
    st.sat_hits.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

    println!("=== PART 2: Quagmire III + Transposition (GF13 > d5) ===");
    println!("  node_cap per setting: {}", node_cap);
    println!("  Total GF13 > d5:      {}", st.total_gt_d5);
    println!("  By order:             {:?}", st.by_order);
    println!("  By d:                 {:?}", st.by_d);
    println!("  Resolved GF13 UNSAT:  {}", st.resolved_gf13_unsat);
    println!("  Resolved CRT UNSAT:   {}", st.resolved_crt_unsat);
    println!("  Resolved CRT SAT:     {}", st.resolved_sat);
    println!("  Still undetermined:   {}", st.still_undetermined);
    println!("  Undetermined by d:    {:?}", st.undetermined_by_d);
    println!("  Elapsed:              {:.3}s", t0.elapsed().as_secs_f64());
    if !st.sat_hits.is_empty() {
        println!("  Top SAT hits (up to 10):");
        for (sc, ioc, unk, id_s, pt) in st.sat_hits.iter().take(10) {
            println!("    score={:.4} ioc={:.4} unk={} | {} | {}", sc, ioc, unk, id_s, pt);
        }
    }

    let mut f = File::create(out_ids_file).expect("create undetermined ids tsv");
    writeln!(f, "trans\torder\tdir\tlag\tmode\tnum_eqs\tk\td\tn_gf2").unwrap();
    st.undetermined_ids.sort();
    for line in &st.undetermined_ids {
        writeln!(f, "{}", line).unwrap();
    }
    println!("  Wrote {} undetermined setting IDs to {}", st.undetermined_ids.len(), out_ids_file);

    let mut fsat = File::create(out_sat_file).expect("create sat ids tsv");
    writeln!(fsat, "trans\torder\tdir\tlag\tmode\tnum_eqs\tk\td\tscore\tioc\tunk_known").unwrap();
    for (sc, ioc, unk, id_s, _pt) in &st.sat_hits {
        let parts: Vec<&str> = id_s.split('|').collect();
        let tr = parts[0];
        let ord = parts[1];
        let dir = parts[2];
        let lag = parts[3].trim_start_matches("L=");
        let mode = parts[4];
        let eq = parts[5].trim_start_matches("eq=");
        let k = parts[6].trim_start_matches("k=");
        let d = parts[7].trim_start_matches("d=");
        writeln!(fsat, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{:.5}\t{}", tr, ord, dir, lag, mode, eq, k, d, sc, ioc, unk).unwrap();
    }
    println!("  Wrote {} SAT setting IDs to {}", st.sat_hits.len(), out_sat_file);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut trans_file = String::from("experiments/quagmire_autokey_trans/transpositions_bank.tsv");
    let mut out_ids = String::from("experiments/q3_199_letter_domains/group_b_undetermined.tsv");
    let mut out_sat = String::from("experiments/q3_199_letter_domains/group_b_100_ids.tsv");
    let mut ct_str = String::from(K4_CT);
    let mut node_cap: u64 = 1_000_000;
    let mut threads: usize = 8;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trans-file" => { i += 1; trans_file = args[i].clone(); }
            "--out-ids" => { i += 1; out_ids = args[i].clone(); }
            "--out-sat" => { i += 1; out_sat = args[i].clone(); }
            "--ct" => { i += 1; ct_str = args[i].clone(); }
            "--node-cap" => { i += 1; node_cap = args[i].parse().unwrap(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }
    let mut ct = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() { ct[idx] = b - b'A'; }
    let mut crib = [255u8; N];
    for (off, b) in CRIB1_STR.bytes().enumerate() { crib[CRIB1_START + off] = b - b'A'; }
    for (off, b) in CRIB2_STR.bytes().enumerate() { crib[CRIB2_START + off] = b - b'A'; }

    audit_q3(&ct, &trans_file, &out_ids, &out_sat, node_cap, threads);
}
