use std::env;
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

#[derive(Clone)]
struct BlockData {
    align: usize,
    n_blocks: usize,
    p_comp: [[u8; 3]; 8],
    c_comp: [[u8; 3]; 8],
    used_letters: [u8; 26],
    k: usize,
}

#[derive(Clone)]
struct CrtHit {
    family: &'static str,
    align: usize,
    mat26: Mat3,
    score: f64,
    ioc: f64,
    unk_known: usize,
    pt: String,
}

#[derive(Default)]
struct Stats {
    tested: u64,
    gf2_pruned: u64,
    gf13_unsat: u64,
    gf13_too_large: u64,
    crt_unsat: u64,
    crt_sat: u64,
    top: Vec<CrtHit>,
}

impl Stats {
    fn push(&mut self, h: CrtHit) {
        if self.top.len() < 500 {
            self.top.push(h);
            self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        } else if h.score > self.top.last().unwrap().score {
            self.top.pop();
            self.top.push(h);
            self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        }
    }
    fn merge(&mut self, other: Stats) {
        self.tested += other.tested;
        self.gf2_pruned += other.gf2_pruned;
        self.gf13_unsat += other.gf13_unsat;
        self.gf13_too_large += other.gf13_too_large;
        self.crt_unsat += other.crt_unsat;
        self.crt_sat += other.crt_sat;
        self.top.extend(other.top);
        self.top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        self.top.truncate(500);
    }
}

fn det3_mod2(a: &Mat3) -> u8 {
    let d0 = a[0][0] & ((a[1][1] & a[2][2]) ^ (a[1][2] & a[2][1]));
    let d1 = a[0][1] & ((a[1][0] & a[2][2]) ^ (a[1][2] & a[2][0]));
    let d2 = a[0][2] & ((a[1][0] & a[2][1]) ^ (a[1][1] & a[2][0]));
    d0 ^ d1 ^ d2
}

fn is_involution_mod2(a: &Mat3) -> bool {
    for r in 0..3 {
        for c in 0..3 {
            let mut s = 0u8;
            for k in 0..3 {
                s ^= a[r][k] & a[k][c];
            }
            if s != if r == c { 1 } else { 0 } {
                return false;
            }
        }
    }
    true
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

/// Solve exact GF(2) affine 3x3 Hill for a single (A_2, b_2) on `bd`,
/// returning all balanced masks (lo_hw <= popcount <= hi_hw on `k` used vars).
fn solve_gf2_a2_b2(a2: &Mat3, b2: [u8; 3], bd: &BlockData) -> Vec<u32> {
    let k = bd.k;
    let nb = bd.n_blocks;
    let m = 3 * nb;
    let mut rows = [0u32; 24];
    let mut rhs = [0u8; 24];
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
            rhs[ri] = b2[r];
            ri += 1;
        }
    }

    // RREF mod 2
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
        rhs.swap(r, piv);
        let prow = rows[r];
        let prhs = rhs[r];
        for i in 0..m {
            if i != r && (rows[i] & bit) != 0 {
                rows[i] ^= prow;
                rhs[i] ^= prhs;
            }
        }
        piv_col[r] = c;
        is_piv[c] = true;
        r += 1;
    }
    for i in r..m {
        if rhs[i] != 0 {
            return Vec::new();
        }
    }

    let mut part = 0u32;
    for i in 0..r {
        if rhs[i] != 0 {
            part |= 1u32 << piv_col[i];
        }
    }
    let mut basis = [0u32; 26];
    let mut d = 0usize;
    for fc in 0..k {
        if !is_piv[fc] {
            let mut v = 1u32 << fc;
            for i in 0..r {
                if ((rows[i] >> fc) & 1) != 0 {
                    v |= 1u32 << piv_col[i];
                }
            }
            basis[d] = v;
            d += 1;
        }
    }

    let lo_hw = k.saturating_sub(13) as u32;
    let hi_hw = k.min(13) as u32;
    let mut out = Vec::new();
    let mut cur = part;
    let hw = cur.count_ones();
    if hw >= lo_hw && hw <= hi_hw {
        out.push(cur);
    }
    let mut prev_g = 0usize;
    for step in 1..(1usize << d) {
        let g = step ^ (step >> 1);
        let bit = (g ^ prev_g).trailing_zeros() as usize;
        cur ^= basis[bit];
        prev_g = g;
        let hw = cur.count_ones();
        if hw >= lo_hw && hw <= hi_hw {
            out.push(cur);
        }
    }
    out
}

/// Precompute surviving GF(2) masks for all 512 3x3 binary matrices (indexed by mat2_to_id).
fn precompute_gf2_table(bd: &BlockData, linear_only: bool) -> Vec<Vec<u32>> {
    let mut tbl: Vec<Vec<u32>> = vec![Vec::new(); 512];
    for id in 0..512usize {
        let mut a2 = [[0u8; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                a2[r][c] = ((id >> (8 - (r * 3 + c))) & 1) as u8;
            }
        }
        if det3_mod2(&a2) == 0 {
            continue;
        }
        let mut masks = Vec::new();
        let max_b = if linear_only { 1u8 } else { 8u8 };
        for bmask in 0..max_b {
            let b2 = [bmask & 1, (bmask >> 1) & 1, (bmask >> 2) & 1];
            let ms = solve_gf2_a2_b2(&a2, b2, bd);
            masks.extend(ms);
        }
        masks.sort_unstable();
        masks.dedup();
        tbl[id] = masks;
    }
    tbl
}

fn gen_all_involutions_f13() -> Vec<Mat3> {
    let mut out = Vec::with_capacity(61_856);
    out.push([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    out.push([[12, 0, 0], [0, 12, 0], [0, 0, 12]]);
    let mut lines: Vec<[u8; 3]> = Vec::with_capacity(183);
    for a in 0..13u8 {
        for b in 0..13u8 {
            lines.push([1, a, b]);
        }
    }
    for b in 0..13u8 {
        lines.push([0, 1, b]);
    }
    lines.push([0, 0, 1]);
    for u in lines {
        let nz = if u[0] != 0 { 0 } else if u[1] != 0 { 1 } else { 2 };
        let inv_u = INV13[u[nz] as usize] as u16;
        for x in 0..13u8 {
            for y in 0..13u8 {
                let mut v = [0u8; 3];
                let (i1, i2) = match nz { 0 => (1, 2), 1 => (0, 2), _ => (0, 1) };
                v[i1] = x;
                v[i2] = y;
                let partial = (v[i1] as u16 * u[i1] as u16 + v[i2] as u16 * u[i2] as u16) % 13;
                v[nz] = (((1 + 13 - partial) % 13 * inv_u) % 13) as u8;
                let mut ap = [[0u8; 3]; 3];
                let mut am = [[0u8; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        let p = (2 * u[r] as u16 * v[c] as u16) % 13;
                        let id = if r == c { 1u16 } else { 0u16 };
                        let val = ((id + 13 - p) % 13) as u8;
                        ap[r][c] = val;
                        am[r][c] = if val == 0 { 0 } else { 13 - val };
                    }
                }
                out.push(ap);
                out.push(am);
            }
        }
    }
    out
}

/// Generate ALL invertible 3x3 matrices over Z_26 with entries in {-1, 0, 1, 2} = {25, 0, 1, 2}.
fn gen_small_entry_z26() -> Vec<Mat3> {
    let vals = [0u8, 1, 2, 25];
    let mut out = Vec::with_capacity(100_000);
    for mask in 0..(1u32 << 18) {
        let a: Mat3 = [
            [vals[(mask & 3) as usize], vals[((mask >> 2) & 3) as usize], vals[((mask >> 4) & 3) as usize]],
            [vals[((mask >> 6) & 3) as usize], vals[((mask >> 8) & 3) as usize], vals[((mask >> 10) & 3) as usize]],
            [vals[((mask >> 12) & 3) as usize], vals[((mask >> 14) & 3) as usize], vals[((mask >> 16) & 3) as usize]],
        ];
        let a2: Mat3 = [
            [a[0][0] & 1, a[0][1] & 1, a[0][2] & 1],
            [a[1][0] & 1, a[1][1] & 1, a[1][2] & 1],
            [a[2][0] & 1, a[2][1] & 1, a[2][2] & 1],
        ];
        if det3_mod2(&a2) == 0 {
            continue;
        }
        let a13: Mat3 = [
            [a[0][0] % 13, a[0][1] % 13, a[0][2] % 13],
            [a[1][0] % 13, a[1][1] % 13, a[1][2] % 13],
            [a[2][0] % 13, a[2][1] % 13, a[2][2] % 13],
        ];
        if det3_mod13(&a13) != 0 {
            out.push(a);
        }
    }
    out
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

/// Find all projective balanced GF(13) vectors for A_13 on `bd`.
/// Returns: 0=unsat, 1=sat (fills `out`), 2=too_large
fn solve_f13_balanced(a13: &Mat3, bd: &BlockData, linear_only: bool, out: &mut Vec<[u8; 26]>) -> u8 {
    out.clear();
    let k = bd.k;
    let nb = bd.n_blocks;
    let m = if linear_only { 3 * nb } else { 3 * (nb - 1) + 1 };
    let mut mat = [[0u8; 26]; 24];
    let mut row_i = 0usize;
    if linear_only {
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
    } else {
        for b in 1..nb {
            for r in 0..3 {
                let row = &mut mat[row_i];
                let cb = bd.c_comp[b][r] as usize;
                let c0 = bd.c_comp[0][r] as usize;
                row[cb] = (row[cb] + 1) % 13;
                row[c0] = (row[c0] + 12) % 13;
                for j in 0..3 {
                    let coeff = a13[r][j];
                    if coeff != 0 {
                        let pb = bd.p_comp[b][j] as usize;
                        let p0 = bd.p_comp[0][j] as usize;
                        row[pb] = (row[pb] + 13 - coeff) % 13;
                        row[p0] = (row[p0] + coeff) % 13;
                    }
                }
                row_i += 1;
            }
        }
        mat[row_i][0] = 1;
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

    let d = k - r;
    if d == 0 { return 0; }
    if d > 4 { return 2; }

    let mut basis = [[0u8; 26]; 4];
    let mut bi = 0usize;
    for fc in 0..k {
        if !is_piv[fc] {
            basis[bi][fc] = 1;
            for ri in 0..r {
                let v = mat[ri][fc];
                if v != 0 { basis[bi][piv_col[ri]] = 13 - v; }
            }
            bi += 1;
        }
    }

    fn rec(idx: usize, d: usize, k: usize, has_lead: bool, cur: &[u8; 26], basis: &[[u8; 26]; 4], out: &mut Vec<[u8; 26]>) {
        if idx == d {
            if !has_lead { return; }
            let mut cnt = [0u8; 13];
            for j in 0..k {
                let v = cur[j] as usize;
                cnt[v] += 1;
                if cnt[v] > 2 { return; }
            }
            out.push(*cur);
            return;
        }
        let bv = &basis[idx];
        if !has_lead {
            rec(idx + 1, d, k, false, cur, basis, out);
            let mut nxt = *cur;
            for j in 0..k { let s = nxt[j] + bv[j]; nxt[j] = if s >= 13 { s - 13 } else { s }; }
            rec(idx + 1, d, k, true, &nxt, basis, out);
        } else {
            let mut nxt = *cur;
            rec(idx + 1, d, k, true, &nxt, basis, out);
            for _ in 1..13 {
                for j in 0..k { let s = nxt[j] + bv[j]; nxt[j] = if s >= 13 { s - 13 } else { s }; }
                rec(idx + 1, d, k, true, &nxt, basis, out);
            }
        }
    }

    let zero = [0u8; 26];
    rec(0, d, k, false, &zero, &basis, out);
    if out.is_empty() { 0 } else { 1 }
}

fn decrypt_and_score_hill3(
    ct: &[u8; N],
    crib: &[u8; N],
    is_crib: &[bool; N],
    bd: &BlockData,
    a26: &Mat3,
    x_map: &[u8; 26],
    inv_x: &[u8; 26],
) -> Option<(f64, f64, usize, String)> {
    // Recover b26 from block 0: b = c_0 - A p_0 (mod 26)
    let mut b26 = [0u8; 3];
    for r in 0..3 {
        let cv = x_map[bd.used_letters[bd.c_comp[0][r] as usize] as usize] as i32;
        let mut ap = 0i32;
        for j in 0..3 {
            ap += a26[r][j] as i32 * x_map[bd.used_letters[bd.p_comp[0][j] as usize] as usize] as i32;
        }
        b26[r] = (((cv - ap) % 26) + 26) as u8 % 26;
    }
    let ainv = inv3_mod26(a26)?;

    let mut pt = [255u8; N];
    let mut pos = bd.align;
    while pos + 2 < N {
        let c0 = x_map[ct[pos] as usize];
        let c1 = x_map[ct[pos + 1] as usize];
        let c2 = x_map[ct[pos + 2] as usize];
        if c0 < 26 && c1 < 26 && c2 < 26 {
            let y = [
                (c0 + 26 - b26[0]) % 26,
                (c1 + 26 - b26[1]) % 26,
                (c2 + 26 - b26[2]) % 26,
            ];
            for r in 0..3 {
                let pv = ((ainv[r][0] as u16 * y[0] as u16
                    + ainv[r][1] as u16 * y[1] as u16
                    + ainv[r][2] as u16 * y[2] as u16)
                    % 26) as usize;
                let dec_ch = inv_x[pv];
                // Exact boundary crib consistency check!
                if crib[pos + r] < 26 {
                    if dec_ch < 26 {
                        if dec_ch != crib[pos + r] {
                            return None;
                        }
                    } else {
                        // pv is not in inv_x (i.e. unused value), so it CANNOT equal crib[pos+r] if crib[pos+r] IS already mapped!
                        if x_map[crib[pos + r] as usize] < 26 {
                            return None;
                        }
                    }
                }
                pt[pos + r] = dec_ch;
            }
        }
        pos += 3;
    }

    let mut cnt = [0u32; 26];
    let mut n_known = 0usize;
    let mut ll = 0.0f64;
    for i in 0..N {
        if is_crib[i] { continue; }
        if pt[i] < 26 {
            cnt[pt[i] as usize] += 1;
            ll += ENG_LOGP[pt[i] as usize];
            n_known += 1;
        }
    }
    let pt_s: String = pt.iter().map(|&v| if v < 26 { (b'A' + v) as char } else { '?' }).collect();
    if n_known < 5 {
        return Some((-999.0, 0.0, n_known, pt_s));
    }
    let avg_ll = ll / (n_known as f64);
    let mut num = 0u64;
    for &c in &cnt {
        if c > 1 { num += (c as u64) * ((c - 1) as u64); }
    }
    let ioc = (num as f64) / ((n_known * (n_known - 1)) as f64);
    Some((avg_ll + 10.0 * ioc.min(0.085), ioc, n_known, pt_s))
}

fn check_crt_and_score(
    fam_name: &'static str,
    ct: &[u8; N],
    crib: &[u8; N],
    is_crib: &[bool; N],
    bd: &BlockData,
    a26: &Mat3,
    v13_list: &[[u8; 26]],
    m2_list: &[u32],
    stats: &mut Stats,
) -> bool {
    let k = bd.k;
    let mut any_crt = false;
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
            if !ok {
                continue;
            }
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
            if let Some((sc, ioc, unk, pt_s)) = decrypt_and_score_hill3(ct, crib, is_crib, bd, a26, &x_map, &inv_x) {
                any_crt = true;
                stats.push(CrtHit {
                    family: fam_name,
                    align: bd.align,
                    mat26: *a26,
                    score: sc,
                    ioc,
                    unk_known: unk,
                    pt: pt_s,
                });
            }
        }
    }
    any_crt
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut ct_str = K4_CT.to_string();
    let mut threads: usize = 8;
    let mut linear_only: bool = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ct" => { i += 1; ct_str = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap(); }
            "--linear-only" => { linear_only = true; }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let mut ct = [0u8; N];
    for (idx, b) in ct_str.bytes().enumerate() { ct[idx] = b - b'A'; }
    let mut crib = [255u8; N];
    let mut is_crib = [false; N];
    for (off, b) in CRIB1_STR.bytes().enumerate() {
        crib[CRIB1_START + off] = b - b'A';
        is_crib[CRIB1_START + off] = true;
    }
    for (off, b) in CRIB2_STR.bytes().enumerate() {
        crib[CRIB2_START + off] = b - b'A';
        is_crib[CRIB2_START + off] = true;
    }

    let bds: Arc<Vec<BlockData>> = Arc::new(vec![
        build_block_data(&ct, &crib, 0),
        build_block_data(&ct, &crib, 1),
        build_block_data(&ct, &crib, 2),
    ]);
    let gf2_tables: Arc<Vec<Vec<Vec<u32>>>> = Arc::new(
        bds.iter().map(|bd| precompute_gf2_table(bd, linear_only)).collect(),
    );

    // Precompute surviving INVOLUTORY A_2 per align
    let mut inv_a2_per_align: Vec<Vec<(Mat3, Vec<u32>)>> = vec![Vec::new(); 3];
    for al in 0..3 {
        for id in 0..512usize {
            if gf2_tables[al][id].is_empty() { continue; }
            let mut a2 = [[0u8; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    a2[r][c] = ((id >> (8 - (r * 3 + c))) & 1) as u8;
                }
            }
            if is_involution_mod2(&a2) {
                inv_a2_per_align[al].push((a2, gf2_tables[al][id].clone()));
            }
        }
    }
    let inv_a2_arc = Arc::new(inv_a2_per_align);

    // 1. ALL 61,856 Involutory GL_3(F_13) x ALL surviving Involutory GL_3(F_2) (100% of ALL involutions in GL_3(Z_26)!)
    let t0 = Instant::now();
    let inv13 = Arc::new(gen_all_involutions_f13());
    let n_inv13 = inv13.len();
    let next_i = Arc::new(Mutex::new(0usize));
    let gs_inv = Arc::new(Mutex::new(Stats::default()));
    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let m13 = Arc::clone(&inv13);
        let bdc = Arc::clone(&bds);
        let a2c = Arc::clone(&inv_a2_arc);
        let ic = Arc::clone(&next_i);
        let gsc = Arc::clone(&gs_inv);
        handles.push(thread::spawn(move || {
            let mut local = Stats::default();
            let mut v13_buf = Vec::with_capacity(64);
            loop {
                let start = {
                    let mut g = ic.lock().unwrap();
                    if *g >= n_inv13 { break; }
                    let s = *g; *g = (s + 512).min(n_inv13); s
                };
                let end = (start + 512).min(n_inv13);
                for mi in start..end {
                    let a13 = &m13[mi];
                    for al in 0..3 {
                        if a2c[al].is_empty() {
                            local.tested += 1;
                            local.gf2_pruned += 1;
                            continue;
                        }
                        local.tested += a2c[al].len() as u64;
                        let st13 = solve_f13_balanced(a13, &bdc[al], linear_only, &mut v13_buf);
                        if st13 == 0 {
                            local.gf13_unsat += a2c[al].len() as u64;
                            continue;
                        }
                        if st13 == 2 {
                            local.gf13_too_large += a2c[al].len() as u64;
                            continue;
                        }
                        for (a2, m2_list) in &a2c[al] {
                            let mut a26 = [[0u8; 3]; 3];
                            for r in 0..3 {
                                for c in 0..3 {
                                    a26[r][c] = (13 * a2[r][c] + 14 * a13[r][c]) % 26;
                                }
                            }
                            if check_crt_and_score("involutory_z26", &ct, &crib, &is_crib, &bdc[al], &a26, &v13_buf, m2_list, &mut local) {
                                local.crt_sat += 1;
                            } else {
                                local.crt_unsat += 1;
                            }
                        }
                    }
                }
            }
            gsc.lock().unwrap().merge(local);
        }));
    }
    for h in handles { h.join().unwrap(); }
    let t_inv = t0.elapsed().as_secs_f64();
    let st_inv = Arc::try_unwrap(gs_inv).ok().unwrap().into_inner().unwrap();

    // 2. ALL invertible small-entry {-1, 0, 1, 2} matrices in GL_3(Z_26)
    let t1 = Instant::now();
    let small26 = Arc::new(gen_small_entry_z26());
    let n_sm = small26.len();
    let next_s = Arc::new(Mutex::new(0usize));
    let gs_sm = Arc::new(Mutex::new(Stats::default()));
    let mut handles2 = Vec::new();
    for _ in 0..threads.max(1) {
        let m26 = Arc::clone(&small26);
        let bdc = Arc::clone(&bds);
        let gt = Arc::clone(&gf2_tables);
        let ic = Arc::clone(&next_s);
        let gsc = Arc::clone(&gs_sm);
        handles2.push(thread::spawn(move || {
            let mut local = Stats::default();
            let mut v13_buf = Vec::with_capacity(64);
            loop {
                let start = {
                    let mut g = ic.lock().unwrap();
                    if *g >= n_sm { break; }
                    let s = *g; *g = (s + 512).min(n_sm); s
                };
                let end = (start + 512).min(n_sm);
                for mi in start..end {
                    let a26 = &m26[mi];
                    let id2 = mat2_to_id(a26);
                    let a13: Mat3 = [
                        [a26[0][0] % 13, a26[0][1] % 13, a26[0][2] % 13],
                        [a26[1][0] % 13, a26[1][1] % 13, a26[1][2] % 13],
                        [a26[2][0] % 13, a26[2][1] % 13, a26[2][2] % 13],
                    ];
                    for al in 0..3 {
                        local.tested += 1;
                        let m2_list = &gt[al][id2];
                        if m2_list.is_empty() {
                            local.gf2_pruned += 1;
                            continue;
                        }
                        let st13 = solve_f13_balanced(&a13, &bdc[al], linear_only, &mut v13_buf);
                        if st13 == 0 {
                            local.gf13_unsat += 1;
                            continue;
                        }
                        if st13 == 2 {
                            local.gf13_too_large += 1;
                            continue;
                        }
                        if check_crt_and_score("small_entry_z26", &ct, &crib, &is_crib, &bdc[al], a26, &v13_buf, m2_list, &mut local) {
                            local.crt_sat += 1;
                        } else {
                            local.crt_unsat += 1;
                        }
                    }
                }
            }
            gsc.lock().unwrap().merge(local);
        }));
    }
    for h in handles2 { h.join().unwrap(); }
    let t_sm = t1.elapsed().as_secs_f64();
    let st_sm = Arc::try_unwrap(gs_sm).ok().unwrap().into_inner().unwrap();

    let mut all_top = st_inv.top;
    all_top.extend(st_sm.top);
    all_top.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    all_top.truncate(500);

    println!("{{");
    println!("  \"inv_a2_surviving_per_align\": [{}, {}, {}],", inv_a2_arc[0].len(), inv_a2_arc[1].len(), inv_a2_arc[2].len());
    println!("  \"involutory_z26\": {{\"n_f13\": {}, \"tested\": {}, \"gf2_pruned\": {}, \"gf13_unsat\": {}, \"gf13_too_large\": {}, \"crt_unsat\": {}, \"crt_sat\": {}, \"elapsed_s\": {:.3}}},",
        n_inv13, st_inv.tested, st_inv.gf2_pruned, st_inv.gf13_unsat, st_inv.gf13_too_large, st_inv.crt_unsat, st_inv.crt_sat, t_inv);
    println!("  \"small_entry_z26\": {{\"n_z26\": {}, \"tested\": {}, \"gf2_pruned\": {}, \"gf13_unsat\": {}, \"gf13_too_large\": {}, \"crt_unsat\": {}, \"crt_sat\": {}, \"elapsed_s\": {:.3}}},",
        n_sm, st_sm.tested, st_sm.gf2_pruned, st_sm.gf13_unsat, st_sm.gf13_too_large, st_sm.crt_unsat, st_sm.crt_sat, t_sm);
    println!("  \"top_hits\": [");
    for (hi, h) in all_top.iter().enumerate() {
        let comma = if hi + 1 < all_top.len() { "," } else { "" };
        println!(
            "    {{\"family\": \"{}\", \"align\": {}, \"score\": {:.4}, \"ioc\": {:.4}, \"unk_known\": {}, \"mat26\": [[{},{},{}],[{},{},{}],[{},{},{}]], \"pt\": \"{}\"}}{}",
            h.family, h.align, h.score, h.ioc, h.unk_known,
            h.mat26[0][0], h.mat26[0][1], h.mat26[0][2],
            h.mat26[1][0], h.mat26[1][1], h.mat26[1][2],
            h.mat26[2][0], h.mat26[2][1], h.mat26[2][2],
            h.pt, comma
        );
    }
    println!("  ]");
    println!("}}");
}
