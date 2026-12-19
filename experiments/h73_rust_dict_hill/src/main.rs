use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const HILL_ALPHA_STR: &str = "HILABCDEFGJKMNOPQRSTUVWXYZ";

const WORDLIST_PATH: &str = "data/enable1_4_16.txt";

// 24 official K4 cribs: (0-indexed pos, plaintext char 0..25 in STD A-Z)
const CRIBS: [(usize, u8); 24] = [
    (21, b'E' - b'A'),
    (22, b'A' - b'A'),
    (23, b'S' - b'A'),
    (24, b'T' - b'A'),
    (25, b'N' - b'A'),
    (26, b'O' - b'A'),
    (27, b'R' - b'A'),
    (28, b'T' - b'A'),
    (29, b'H' - b'A'),
    (30, b'E' - b'A'),
    (31, b'A' - b'A'),
    (32, b'S' - b'A'),
    (33, b'T' - b'A'),
    (63, b'B' - b'A'),
    (64, b'E' - b'A'),
    (65, b'R' - b'A'),
    (66, b'L' - b'A'),
    (67, b'I' - b'A'),
    (68, b'N' - b'A'),
    (69, b'C' - b'A'),
    (70, b'L' - b'A'),
    (71, b'O' - b'A'),
    (72, b'C' - b'A'),
    (73, b'K' - b'A'),
];

const INV13: [u8; 13] = [0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AlphaKind {
    Std = 0,
    Kry = 1,
    Hill = 2,
}

impl AlphaKind {
    fn name(&self) -> &'static str {
        match self {
            AlphaKind::Std => "STD",
            AlphaKind::Kry => "KRYPTOS",
            AlphaKind::Hill => "HILL",
        }
    }

    fn tables(&self) -> ([u8; 26], [u8; 26]) {
        let s = match self {
            AlphaKind::Std => STD_ALPHA_STR.as_bytes(),
            AlphaKind::Kry => KRYPTOS_ALPHA_STR.as_bytes(),
            AlphaKind::Hill => HILL_ALPHA_STR.as_bytes(),
        };
        let mut to_char = [0u8; 26];
        let mut to_idx = [0u8; 26];
        for i in 0..26 {
            let c = s[i] - b'A';
            to_char[i] = c;
            to_idx[c as usize] = i as u8;
        }
        (to_char, to_idx)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PolyMode {
    Vig = 0,
    Beau = 1,
    Var = 2,
}

impl PolyMode {
    fn name(&self) -> &'static str {
        match self {
            PolyMode::Vig => "Vig",
            PolyMode::Beau => "Beau",
            PolyMode::Var => "Var",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OrderKind {
    PolyToHill,
    HillToPoly,
}

impl OrderKind {
    fn name(&self) -> &'static str {
        match self {
            OrderKind::PolyToHill => "Poly->Hill",
            OrderKind::HillToPoly => "Hill->Poly",
        }
    }
}

#[derive(Clone)]
struct WordEntry {
    text: String,
    key_std: Vec<u8>,
    key_kry: Vec<u8>,
}

fn load_words(path: &str) -> Vec<WordEntry> {
    let (_, kry_to_idx) = AlphaKind::Kry.tables();
    let f = File::open(path).expect("Failed to open wordlist");
    let reader = BufReader::new(f);
    let mut words = Vec::with_capacity(170_000);
    for line in reader.lines() {
        let s = line.expect("Failed to read line");
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        let mut key_std = Vec::with_capacity(s.len());
        let mut key_kry = Vec::with_capacity(s.len());
        for &b in s.as_bytes() {
            let c = b - b'A';
            key_std.push(c);
            key_kry.push(kry_to_idx[c as usize]);
        }
        words.push(WordEntry {
            text: s.to_string(),
            key_std,
            key_kry,
        });
    }
    words
}

// =============================================================================
// Exact GF(2) & GF(13) Linear Algebra + CRT mod 26
// =============================================================================

/// Compute a basis of the left nullspace of X (k x d) over GF(2) as u16 bitmasks.
/// y (bitmask of length k) is in Col(X) iff (mask & y).count_ones() & 1 == 0 for all masks.
fn build_left_nullspace_gf2(x_rows: &[[u8; 4]], d: usize) -> Vec<u16> {
    let k = x_rows.len();
    assert!(k <= 16 && d <= 4);
    // Build X^T: d rows x k cols
    let mut mat = [0u16; 4];
    for r in 0..d {
        let mut row_bits = 0u16;
        for c in 0..k {
            if (x_rows[c][r] & 1) != 0 {
                row_bits |= 1u16 << c;
            }
        }
        mat[r] = row_bits;
    }

    // RREF of X^T
    let mut pivot_cols = Vec::new();
    let mut is_pivot = [false; 16];
    let mut row = 0usize;
    for col in 0..k {
        if row >= d {
            break;
        }
        let mut piv = None;
        for r in row..d {
            if ((mat[r] >> col) & 1) != 0 {
                piv = Some(r);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(row, p);
            let piv_row = mat[row];
            for r in 0..d {
                if r != row && ((mat[r] >> col) & 1) != 0 {
                    mat[r] ^= piv_row;
                }
            }
            pivot_cols.push((row, col));
            is_pivot[col] = true;
            row += 1;
        }
    }

    let mut checks = Vec::new();
    for f in 0..k {
        if is_pivot[f] {
            continue;
        }
        let mut h = 1u16 << f;
        for &(r, pcol) in &pivot_cols {
            if ((mat[r] >> f) & 1) != 0 {
                h |= 1u16 << pcol;
            }
        }
        // Self-verify h^T * X == 0 (mod 2)
        for col in 0..d {
            let mut dot = 0u8;
            for j in 0..k {
                if ((h >> j) & 1) != 0 {
                    dot ^= x_rows[j][col] & 1;
                }
            }
            assert_eq!(dot, 0, "GF(2) left-nullspace verification failed");
        }
        checks.push(h);
    }
    checks
}

/// Compute a basis of the left nullspace of X (k x d) over GF(13).
/// Returns list of (coeffs [u8; 16], len k).
fn build_left_nullspace_gf13(x_rows: &[[u8; 4]], d: usize) -> Vec<[u8; 16]> {
    let k = x_rows.len();
    assert!(k <= 16 && d <= 4);
    let mut mat = [[0u8; 16]; 4];
    for r in 0..d {
        for c in 0..k {
            mat[r][c] = x_rows[c][r] % 13;
        }
    }

    let mut pivot_cols = Vec::new();
    let mut is_pivot = [false; 16];
    let mut row = 0usize;
    for col in 0..k {
        if row >= d {
            break;
        }
        let mut piv = None;
        for r in row..d {
            if mat[r][col] != 0 {
                piv = Some(r);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(row, p);
            let inv = INV13[mat[row][col] as usize];
            for j in col..k {
                mat[row][j] = ((mat[row][j] as u16 * inv as u16) % 13) as u8;
            }
            for r in 0..d {
                if r != row && mat[r][col] != 0 {
                    let factor = mat[r][col] as u16;
                    for j in col..k {
                        let sub = (factor * mat[row][j] as u16) % 13;
                        mat[r][j] = ((mat[r][j] as u16 + 13 - sub) % 13) as u8;
                    }
                }
            }
            pivot_cols.push((row, col));
            is_pivot[col] = true;
            row += 1;
        }
    }

    let mut checks = Vec::new();
    for f in 0..k {
        if is_pivot[f] {
            continue;
        }
        let mut h = [0u8; 16];
        h[f] = 1;
        for &(r, pcol) in &pivot_cols {
            let v = mat[r][f];
            if v != 0 {
                h[pcol] = 13 - v;
            }
        }
        // Self-verify h^T * X == 0 (mod 13)
        for col in 0..d {
            let mut dot = 0u32;
            for j in 0..k {
                dot += h[j] as u32 * (x_rows[j][col] % 13) as u32;
            }
            assert_eq!(dot % 13, 0, "GF(13) left-nullspace verification failed");
        }
        checks.push(h);
    }
    checks
}

/// Exact Gaussian elimination over GF(2) for X * v = y.
/// Returns Some((particular, nullspace_basis)) if consistent.
fn solve_gf2_system(x_rows: &[[u8; 4]], y: &[u8], d: usize) -> Option<([u8; 4], Vec<[u8; 4]>)> {
    let mut pivots = [0u8; 4];
    for (vec, &rhs) in x_rows.iter().zip(y.iter()) {
        let mut mask = 0u8;
        for c in 0..d {
            if (vec[c] & 1) != 0 {
                mask |= 1u8 << c;
            }
        }
        if (rhs & 1) != 0 {
            mask |= 1u8 << d;
        }
        let mut placed = false;
        for c in 0..d {
            if ((mask >> c) & 1) != 0 {
                if pivots[c] != 0 {
                    mask ^= pivots[c];
                } else {
                    pivots[c] = mask;
                    placed = true;
                    break;
                }
            }
        }
        if !placed && ((mask >> d) & 1) != 0 {
            return None;
        }
    }

    // Back-substitute to RREF
    for c in (0..d).rev() {
        let p = pivots[c];
        if p == 0 {
            continue;
        }
        for higher in 0..c {
            if ((pivots[higher] >> c) & 1) != 0 {
                pivots[higher] ^= p;
            }
        }
    }

    let mut particular = [0u8; 4];
    let mut free_cols = Vec::new();
    for c in 0..d {
        if pivots[c] != 0 {
            particular[c] = (pivots[c] >> d) & 1;
        } else {
            free_cols.push(c);
        }
    }

    let mut basis = Vec::new();
    for fc in free_cols {
        let mut v = [0u8; 4];
        v[fc] = 1;
        for c in 0..d {
            if pivots[c] != 0 && ((pivots[c] >> fc) & 1) != 0 {
                v[c] = 1;
            }
        }
        basis.push(v);
    }
    Some((particular, basis))
}

/// Exact Gaussian elimination over GF(13) for X * v = y.
/// Returns Some((particular, nullspace_basis)) if consistent.
fn solve_gf13_system(x_rows: &[[u8; 4]], y: &[u8], d: usize) -> Option<([u8; 4], Vec<[u8; 4]>)> {
    let n_rows = x_rows.len();
    let mut mat = vec![[0u8; 5]; n_rows];
    for i in 0..n_rows {
        for c in 0..d {
            mat[i][c] = x_rows[i][c] % 13;
        }
        mat[i][d] = y[i] % 13;
    }

    let mut pivot_cols = Vec::new();
    let mut is_pivot = [false; 4];
    let mut r = 0usize;
    for c in 0..d {
        let mut piv = None;
        for i in r..n_rows {
            if mat[i][c] != 0 {
                piv = Some(i);
                break;
            }
        }
        if let Some(p) = piv {
            mat.swap(r, p);
            let inv = INV13[mat[r][c] as usize] as u16;
            for j in c..=d {
                mat[r][j] = ((mat[r][j] as u16 * inv) % 13) as u8;
            }
            for i in 0..n_rows {
                if i != r && mat[i][c] != 0 {
                    let factor = mat[i][c] as u16;
                    for j in c..=d {
                        let sub = (factor * mat[r][j] as u16) % 13;
                        mat[i][j] = ((mat[i][j] as u16 + 13 - sub) % 13) as u8;
                    }
                }
            }
            pivot_cols.push((r, c));
            is_pivot[c] = true;
            r += 1;
        }
    }

    // Check consistency
    for i in r..n_rows {
        if mat[i][d] != 0 {
            return None;
        }
    }

    let mut particular = [0u8; 4];
    for &(row_idx, col_idx) in &pivot_cols {
        particular[col_idx] = mat[row_idx][d];
    }

    let mut basis = Vec::new();
    for fc in 0..d {
        if is_pivot[fc] {
            continue;
        }
        let mut v = [0u8; 4];
        v[fc] = 1;
        for &(row_idx, col_idx) in &pivot_cols {
            let val = mat[row_idx][fc];
            if val != 0 {
                v[col_idx] = 13 - val;
            }
        }
        basis.push(v);
    }

    Some((particular, basis))
}

#[inline(always)]
fn det_mod(m: &[[u8; 3]; 3], dim: usize, p: u8) -> u8 {
    let p = p as i32;
    if dim == 2 {
        let d = (m[0][0] as i32 * m[1][1] as i32 - m[0][1] as i32 * m[1][0] as i32).rem_euclid(p);
        d as u8
    } else {
        let a = m[0][0] as i32;
        let b = m[0][1] as i32;
        let c = m[0][2] as i32;
        let d = m[1][0] as i32;
        let e = m[1][1] as i32;
        let f = m[1][2] as i32;
        let g = m[2][0] as i32;
        let h = m[2][1] as i32;
        let i = m[2][2] as i32;
        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        det.rem_euclid(p) as u8
    }
}

/// Enumerate all row solutions in GF(2) (up to 2^null_dim per row) and find one with det(M) == 1 (mod 2).
fn find_invertible_gf2(
    sols: &[([u8; 4], Vec<[u8; 4]>)],
    dim: usize,
) -> Option<([[u8; 3]; 3], [u8; 3])> {
    let mut row_cands: [Vec<[u8; 4]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for r in 0..dim {
        let (part, basis) = &sols[r];
        let nb = basis.len();
        for mask in 0..(1usize << nb) {
            let mut v = *part;
            for b in 0..nb {
                if ((mask >> b) & 1) != 0 {
                    for c in 0..4 {
                        v[c] ^= basis[b][c];
                    }
                }
            }
            row_cands[r].push(v);
        }
    }

    let mut mat = [[0u8; 3]; 3];
    let mut shift = [0u8; 3];
    if dim == 2 {
        for r0 in &row_cands[0] {
            mat[0][0] = r0[0];
            mat[0][1] = r0[1];
            shift[0] = r0[2];
            for r1 in &row_cands[1] {
                mat[1][0] = r1[0];
                mat[1][1] = r1[1];
                shift[1] = r1[2];
                if det_mod(&mat, 2, 2) == 1 {
                    return Some((mat, shift));
                }
            }
        }
    } else {
        for r0 in &row_cands[0] {
            mat[0][0] = r0[0];
            mat[0][1] = r0[1];
            mat[0][2] = r0[2];
            shift[0] = r0[3];
            for r1 in &row_cands[1] {
                mat[1][0] = r1[0];
                mat[1][1] = r1[1];
                mat[1][2] = r1[2];
                shift[1] = r1[3];
                for r2 in &row_cands[2] {
                    mat[2][0] = r2[0];
                    mat[2][1] = r2[1];
                    mat[2][2] = r2[2];
                    shift[2] = r2[3];
                    if det_mod(&mat, 3, 2) == 1 {
                        return Some((mat, shift));
                    }
                }
            }
        }
    }
    None
}

/// Find a row combination in GF(13) with det(M) != 0 (mod 13).
fn find_invertible_gf13(
    sols: &[([u8; 4], Vec<[u8; 4]>)],
    dim: usize,
) -> Option<([[u8; 3]; 3], [u8; 3])> {
    // Fast path: unique solution for all rows
    if sols.iter().all(|(_, b)| b.is_empty()) {
        let mut mat = [[0u8; 3]; 3];
        let mut shift = [0u8; 3];
        for r in 0..dim {
            for c in 0..dim {
                mat[r][c] = sols[r].0[c];
            }
            shift[r] = sols[r].0[dim];
        }
        if det_mod(&mat, dim, 13) != 0 {
            return Some((mat, shift));
        } else {
            return None;
        }
    }

    // General path with nullspace: enumerate candidates per row (cap coefficients at 0..13)
    fn gen_cands(part: &[u8; 4], basis: &[[u8; 4]]) -> Vec<[u8; 4]> {
        let mut out = vec![*part];
        for bvec in basis {
            let mut next = Vec::with_capacity(out.len() * 13);
            for base in &out {
                for coeff in 0..13u8 {
                    let mut v = *base;
                    for c in 0..4 {
                        v[c] = ((v[c] as u16 + coeff as u16 * bvec[c] as u16) % 13) as u8;
                    }
                    next.push(v);
                }
            }
            out = next;
        }
        out
    }

    let mut row_cands: [Vec<[u8; 4]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for r in 0..dim {
        row_cands[r] = gen_cands(&sols[r].0, &sols[r].1);
    }

    let mut mat = [[0u8; 3]; 3];
    let mut shift = [0u8; 3];
    if dim == 2 {
        for r0 in &row_cands[0] {
            mat[0][0] = r0[0];
            mat[0][1] = r0[1];
            shift[0] = r0[2];
            for r1 in &row_cands[1] {
                mat[1][0] = r1[0];
                mat[1][1] = r1[1];
                shift[1] = r1[2];
                if det_mod(&mat, 2, 13) != 0 {
                    return Some((mat, shift));
                }
            }
        }
    } else {
        for r0 in &row_cands[0] {
            mat[0][0] = r0[0];
            mat[0][1] = r0[1];
            mat[0][2] = r0[2];
            shift[0] = r0[3];
            for r1 in &row_cands[1] {
                mat[1][0] = r1[0];
                mat[1][1] = r1[1];
                mat[1][2] = r1[2];
                shift[1] = r1[3];
                for r2 in &row_cands[2] {
                    mat[2][0] = r2[0];
                    mat[2][1] = r2[1];
                    mat[2][2] = r2[2];
                    shift[2] = r2[3];
                    if det_mod(&mat, 3, 13) != 0 {
                        return Some((mat, shift));
                    }
                }
            }
        }
    }
    None
}

#[inline(always)]
fn crt26(x2: u8, x13: u8) -> u8 {
    if (x13 & 1) == (x2 & 1) {
        x13
    } else {
        x13 + 13
    }
}

/// Exact CRT mod 26 solver for dim rows, returning an invertible matrix B (and shift d) if one exists.
fn solve_invertible_crt(
    row_x: &[Vec<[u8; 4]>],
    row_y: &[Vec<u8>],
    dim: usize,
    affine: bool,
) -> Option<([[u8; 3]; 3], [u8; 3])> {
    let d = if affine { dim + 1 } else { dim };
    let mut sols2 = Vec::with_capacity(dim);
    for r in 0..dim {
        let s = solve_gf2_system(&row_x[r], &row_y[r], d)?;
        sols2.push(s);
    }
    let (m2, s2) = find_invertible_gf2(&sols2, dim)?;

    let mut sols13 = Vec::with_capacity(dim);
    for r in 0..dim {
        let s = solve_gf13_system(&row_x[r], &row_y[r], d)?;
        sols13.push(s);
    }
    let (m13, s13) = find_invertible_gf13(&sols13, dim)?;

    let mut m26 = [[0u8; 3]; 3];
    let mut s26 = [0u8; 3];
    for r in 0..dim {
        for c in 0..dim {
            m26[r][c] = crt26(m2[r][c], m13[r][c]);
        }
        if affine {
            s26[r] = crt26(s2[r], s13[r]);
        }
    }
    Some((m26, s26))
}

// =============================================================================
// Precomputed Parity-Check Contexts (Fixed X Matrices)
// =============================================================================

struct Order1RowCtx {
    crib_indices: Vec<usize>, // indices into CRIBS (0..24)
    x_rows_aff: Vec<[u8; 4]>, // [c0, c1, (c2), 1]
    gf2_aff: Vec<u16>,
    gf2_lin: Vec<u16>,
    gf13_aff: Vec<[u8; 16]>,
    gf13_lin: Vec<[u8; 16]>,
}

struct Order1Cfg {
    dim: usize,
    off: usize,
    rows: Vec<Order1RowCtx>,
}

struct Order2Cfg {
    dim: usize,
    off: usize,
    n_blks: usize,
    blk_crib_indices: [Vec<usize>; 3], // for each row r in 0..dim, indices into CRIBS (0..24)
    gf2_aff: Vec<u16>,
    gf2_lin: Vec<u16>,
    gf13_aff: Vec<[u8; 16]>,
    gf13_lin: Vec<[u8; 16]>,
}

struct PrecompCtx {
    ct_std: [u8; N],
    ct_poly_idx: [[u8; N]; 2], // 0=STD, 1=KRY
    hill_to_char: [[u8; 26]; 3],
    hill_to_idx: [[u8; 26]; 3],
    poly_to_char: [[u8; 26]; 2],
    poly_to_idx: [[u8; 26]; 2],
    crib_pt_poly_idx: [[u8; 24]; 2],
    // Indexed by [hill_alpha 0..3][cfg_idx 0..5] where cfg_idx: 0=(2,0), 1=(2,1), 2=(3,0), 3=(3,1), 4=(3,2)
    order1: [[Order1Cfg; 5]; 3],
    order2: [[Order2Cfg; 5]; 3],
}

const DIM_OFFS: [(usize, usize); 5] = [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)];

impl PrecompCtx {
    fn new(ct_std: [u8; N]) -> Self {
        let (std_tc, std_ti) = AlphaKind::Std.tables();
        let (kry_tc, kry_ti) = AlphaKind::Kry.tables();
        let (hill_tc, hill_ti) = AlphaKind::Hill.tables();

        let poly_to_char = [std_tc, kry_tc];
        let poly_to_idx = [std_ti, kry_ti];
        let hill_to_char = [std_tc, kry_tc, hill_tc];
        let hill_to_idx = [std_ti, kry_ti, hill_ti];

        let mut ct_poly_idx = [[0u8; N]; 2];
        for i in 0..N {
            ct_poly_idx[0][i] = poly_to_idx[0][ct_std[i] as usize];
            ct_poly_idx[1][i] = poly_to_idx[1][ct_std[i] as usize];
        }

        let mut crib_pt_poly_idx = [[0u8; 24]; 2];
        for k in 0..24 {
            let p = CRIBS[k].1;
            crib_pt_poly_idx[0][k] = poly_to_idx[0][p as usize];
            crib_pt_poly_idx[1][k] = poly_to_idx[1][p as usize];
        }

        let mut crib_map = [None; N];
        for (k, &(pos, _)) in CRIBS.iter().enumerate() {
            crib_map[pos] = Some(k);
        }

        let build_o1 = |h_idx: usize, dim: usize, off: usize| -> Order1Cfg {
            let h_ti = &hill_to_idx[h_idx];
            let mut rows = Vec::with_capacity(dim);
            for r in 0..dim {
                let mut crib_indices = Vec::new();
                let mut x_rows_aff = Vec::new();
                let mut x_rows_lin = Vec::new();
                for (k, &(pos, _)) in CRIBS.iter().enumerate() {
                    if (pos - off) % dim == r {
                        let blk_start = off + ((pos - off) / dim) * dim;
                        assert!(blk_start + dim <= N);
                        let mut v_aff = [0u8; 4];
                        let mut v_lin = [0u8; 4];
                        for c in 0..dim {
                            let val = h_ti[ct_std[blk_start + c] as usize];
                            v_aff[c] = val;
                            v_lin[c] = val;
                        }
                        v_aff[dim] = 1;
                        crib_indices.push(k);
                        x_rows_aff.push(v_aff);
                        x_rows_lin.push(v_lin);
                    }
                }
                let gf2_aff = build_left_nullspace_gf2(&x_rows_aff, dim + 1);
                let gf2_lin = build_left_nullspace_gf2(&x_rows_lin, dim);
                let gf13_aff = build_left_nullspace_gf13(&x_rows_aff, dim + 1);
                let gf13_lin = build_left_nullspace_gf13(&x_rows_lin, dim);
                rows.push(Order1RowCtx {
                    crib_indices,
                    x_rows_aff,
                    gf2_aff,
                    gf2_lin,
                    gf13_aff,
                    gf13_lin,
                });
            }
            Order1Cfg { dim, off, rows }
        };

        let build_o2 = |h_idx: usize, dim: usize, off: usize| -> Order2Cfg {
            let h_ti = &hill_to_idx[h_idx];
            let mut x_rows_aff = Vec::new();
            let mut x_rows_lin = Vec::new();
            let mut blk_crib_indices: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];

            let mut blk_start = off;
            while blk_start + dim <= N {
                let mut all_crib = true;
                for c in 0..dim {
                    if crib_map[blk_start + c].is_none() {
                        all_crib = false;
                        break;
                    }
                }
                if all_crib {
                    let mut v_aff = [0u8; 4];
                    let mut v_lin = [0u8; 4];
                    for c in 0..dim {
                        let k = crib_map[blk_start + c].unwrap();
                        let p_val = h_ti[CRIBS[k].1 as usize];
                        v_aff[c] = p_val;
                        v_lin[c] = p_val;
                        blk_crib_indices[c].push(k);
                    }
                    v_aff[dim] = 1;
                    x_rows_aff.push(v_aff);
                    x_rows_lin.push(v_lin);
                }
                blk_start += dim;
            }
            let n_blks = x_rows_aff.len();
            let gf2_aff = build_left_nullspace_gf2(&x_rows_aff, dim + 1);
            let gf2_lin = build_left_nullspace_gf2(&x_rows_lin, dim);
            let gf13_aff = build_left_nullspace_gf13(&x_rows_aff, dim + 1);
            let gf13_lin = build_left_nullspace_gf13(&x_rows_lin, dim);
            Order2Cfg {
                dim,
                off,
                n_blks,
                blk_crib_indices,
                gf2_aff,
                gf2_lin,
                gf13_aff,
                gf13_lin,
            }
        };

        let order1 = std::array::from_fn(|h| {
            std::array::from_fn(|ci| build_o1(h, DIM_OFFS[ci].0, DIM_OFFS[ci].1))
        });
        let order2 = std::array::from_fn(|h| {
            std::array::from_fn(|ci| build_o2(h, DIM_OFFS[ci].0, DIM_OFFS[ci].1))
        });

        Self {
            ct_std,
            ct_poly_idx,
            hill_to_char,
            hill_to_idx,
            poly_to_char,
            poly_to_idx,
            crib_pt_poly_idx,
            order1,
            order2,
        }
    }
}

#[inline(always)]
fn check_gf2_masks(y_bits: u16, masks: &[u16]) -> bool {
    for &m in masks {
        if ((y_bits & m).count_ones() & 1) != 0 {
            return false;
        }
    }
    true
}

#[inline(always)]
fn check_gf13_vecs(y: &[u8], len: usize, checks: &[[u8; 16]]) -> bool {
    for h in checks {
        let mut dot = 0u32;
        for j in 0..len {
            dot += h[j] as u32 * y[j] as u32;
        }
        if dot % 13 != 0 {
            return false;
        }
    }
    true
}

#[inline(always)]
fn poly_enc_idx(p: u8, k: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => (p + k) % 26,
        PolyMode::Beau => (k + 26 - p) % 26,
        PolyMode::Var => (p + 26 - k) % 26,
    }
}

#[inline(always)]
fn poly_dec_idx(c: u8, k: u8, mode: PolyMode) -> u8 {
    match mode {
        PolyMode::Vig => (c + 26 - k) % 26,
        PolyMode::Beau => (k + 26 - c) % 26,
        PolyMode::Var => (c + k) % 26,
    }
}

#[inline(always)]
fn calc_ioc(text: &[u8; N]) -> f64 {
    let mut counts = [0u32; 26];
    for &c in text {
        counts[c as usize] += 1;
    }
    let mut num = 0u32;
    for &cnt in &counts {
        num += cnt * cnt.saturating_sub(1);
    }
    num as f64 / (N * (N - 1)) as f64
}

fn decrypt_full(
    ctx: &PrecompCtx,
    word: &WordEntry,
    poly_alpha: usize,
    poly_mode: PolyMode,
    order: OrderKind,
    hill_alpha: usize,
    dim: usize,
    off: usize,
    b_mat: &[[u8; 3]; 3],
    d_vec: &[u8; 3],
) -> [u8; N] {
    let key = if poly_alpha == 0 {
        &word.key_std
    } else {
        &word.key_kry
    };
    let klen = key.len();
    let h_ti = &ctx.hill_to_idx[hill_alpha];
    let h_tc = &ctx.hill_to_char[hill_alpha];
    let p_ti = &ctx.poly_to_idx[poly_alpha];
    let p_tc = &ctx.poly_to_char[poly_alpha];

    match order {
        OrderKind::PolyToHill => {
            // C -> HillDec(B, d) -> M -> PolyDec -> P
            let mut m_std = ctx.ct_std;
            let mut blk = off;
            while blk + dim <= N {
                let mut c_blk = [0u8; 3];
                for c in 0..dim {
                    c_blk[c] = h_ti[ctx.ct_std[blk + c] as usize];
                }
                for r in 0..dim {
                    let mut sum = d_vec[r] as u32;
                    for c in 0..dim {
                        sum += b_mat[r][c] as u32 * c_blk[c] as u32;
                    }
                    m_std[blk + r] = h_tc[(sum % 26) as usize];
                }
                blk += dim;
            }
            let mut pt = [0u8; N];
            for i in 0..N {
                let m_i = p_ti[m_std[i] as usize];
                let p_i = poly_dec_idx(m_i, key[i % klen], poly_mode);
                pt[i] = p_tc[p_i as usize];
            }
            pt
        }
        OrderKind::HillToPoly => {
            // C -> PolyDec -> M -> HillDec(B, d) -> P
            let mut m_std = [0u8; N];
            for i in 0..N {
                let c_i = ctx.ct_poly_idx[poly_alpha][i];
                let m_i = poly_dec_idx(c_i, key[i % klen], poly_mode);
                m_std[i] = p_tc[m_i as usize];
            }
            let mut pt = m_std;
            let mut blk = off;
            while blk + dim <= N {
                let mut m_blk = [0u8; 3];
                for c in 0..dim {
                    m_blk[c] = h_ti[m_std[blk + c] as usize];
                }
                for r in 0..dim {
                    let mut sum = d_vec[r] as u32;
                    for c in 0..dim {
                        sum += b_mat[r][c] as u32 * m_blk[c] as u32;
                    }
                    pt[blk + r] = h_tc[(sum % 26) as usize];
                }
                blk += dim;
            }
            pt
        }
    }
}

fn count_crib_matches(pt: &[u8; N]) -> usize {
    CRIBS.iter().filter(|&&(pos, ch)| pt[pos] == ch).count()
}

fn bytes_to_str(b: &[u8; N]) -> String {
    b.iter().map(|&c| (c + b'A') as char).collect()
}

#[derive(Clone, Debug)]
struct Survivor {
    word: String,
    poly_alpha: AlphaKind,
    poly_mode: PolyMode,
    order: OrderKind,
    hill_alpha: AlphaKind,
    dim: usize,
    off: usize,
    affine: bool,
    b_mat: [[u8; 3]; 3],
    d_vec: [u8; 3],
    crib_matches: usize,
    ioc: f64,
    plaintext: String,
}

#[derive(Default, Clone)]
struct BucketStats {
    configs: u64,
    gf2_pass: u64,
    gf2_gf13_pass: u64,
    inv_mod26_pass: u64,
}

impl BucketStats {
    fn add_assign(&mut self, other: &BucketStats) {
        self.configs += other.configs;
        self.gf2_pass += other.gf2_pass;
        self.gf2_gf13_pass += other.gf2_gf13_pass;
        self.inv_mod26_pass += other.inv_mod26_pass;
    }
}

// Buckets indexed by: [dim_idx (0=2x2, 1=3x3)][affine_idx (0=Linear, 1=Affine)][order_idx (0=Poly->Hill, 1=Hill->Poly)]
#[derive(Default, Clone)]
struct SweepReport {
    stats: [[[BucketStats; 2]; 2]; 2],
    survivors: Vec<Survivor>,
}

impl SweepReport {
    fn merge(&mut self, other: SweepReport) {
        for d in 0..2 {
            for a in 0..2 {
                for o in 0..2 {
                    self.stats[d][a][o].add_assign(&other.stats[d][a][o]);
                }
            }
        }
        self.survivors.extend(other.survivors);
    }
}

fn run_sweep(ct_std: [u8; N], words: Arc<Vec<WordEntry>>) -> SweepReport {
    let ctx = Arc::new(PrecompCtx::new(ct_std));
    let total_words = words.len();
    let chunk_size = (total_words + NUM_THREADS - 1) / NUM_THREADS;

    let mut handles = Vec::with_capacity(NUM_THREADS);
    for t in 0..NUM_THREADS {
        let start = t * chunk_size;
        let end = (start + chunk_size).min(total_words);
        if start >= end {
            continue;
        }
        let words_ref = Arc::clone(&words);
        let ctx_ref = Arc::clone(&ctx);
        handles.push(thread::spawn(move || {
            let mut rep = SweepReport::default();
            let poly_alphas = [AlphaKind::Std, AlphaKind::Kry];
            let poly_modes = [PolyMode::Vig, PolyMode::Beau, PolyMode::Var];
            let hill_alphas = [AlphaKind::Std, AlphaKind::Kry, AlphaKind::Hill];

            let mut m_std = [0u8; 24];
            let mut m_h = [0u8; 24];
            let mut y_buf = [0u8; 16];

            for w_idx in start..end {
                let word = &words_ref[w_idx];
                for pa in 0..2 {
                    let key = if pa == 0 {
                        &word.key_std
                    } else {
                        &word.key_kry
                    };
                    let klen = key.len();
                    let p_tc = &ctx_ref.poly_to_char[pa];

                    // Precompute key[pos % klen] at the 24 crib positions
                    let mut crib_k = [0u8; 24];
                    for k in 0..24 {
                        crib_k[k] = key[CRIBS[k].0 % klen];
                    }

                    for &pm in &poly_modes {
                        // =====================================================
                        // ORDER 1: Poly -> Hill  (M[i] = PolyEnc(P[i]), M_blk = B*C_blk + d)
                        // =====================================================
                        for k in 0..24 {
                            let m_idx = poly_enc_idx(ctx_ref.crib_pt_poly_idx[pa][k], crib_k[k], pm);
                            m_std[k] = p_tc[m_idx as usize];
                        }

                        for ha in 0..3 {
                            let h_ti = &ctx_ref.hill_to_idx[ha];
                            for k in 0..24 {
                                m_h[k] = h_ti[m_std[k] as usize];
                            }

                            for ci in 0..5 {
                                let cfg = &ctx_ref.order1[ha][ci];
                                let dim = cfg.dim;
                                let dim_idx = if dim == 2 { 0 } else { 1 };
                                rep.stats[dim_idx][0][0].configs += 1;
                                rep.stats[dim_idx][1][0].configs += 1;

                                // Pack y_bits for each row and check Affine GF(2)
                                let mut y_bits = [0u16; 3];
                                let mut aff_gf2_ok = true;
                                for r in 0..dim {
                                    let rctx = &cfg.rows[r];
                                    let mut bits = 0u16;
                                    for (j, &k) in rctx.crib_indices.iter().enumerate() {
                                        if (m_h[k] & 1) != 0 {
                                            bits |= 1u16 << j;
                                        }
                                    }
                                    y_bits[r] = bits;
                                    if !check_gf2_masks(bits, &rctx.gf2_aff) {
                                        aff_gf2_ok = false;
                                        break;
                                    }
                                }

                                if !aff_gf2_ok {
                                    continue;
                                }
                                rep.stats[dim_idx][1][0].gf2_pass += 1;

                                // Check Linear GF(2)
                                let mut lin_gf2_ok = true;
                                for r in 0..dim {
                                    if !check_gf2_masks(y_bits[r], &cfg.rows[r].gf2_lin) {
                                        lin_gf2_ok = false;
                                        break;
                                    }
                                }
                                if lin_gf2_ok {
                                    rep.stats[dim_idx][0][0].gf2_pass += 1;
                                }

                                // Check Affine GF(13)
                                let mut aff_gf13_ok = true;
                                for r in 0..dim {
                                    let rctx = &cfg.rows[r];
                                    let len = rctx.crib_indices.len();
                                    for (j, &k) in rctx.crib_indices.iter().enumerate() {
                                        y_buf[j] = m_h[k] % 13;
                                    }
                                    if !check_gf13_vecs(&y_buf, len, &rctx.gf13_aff) {
                                        aff_gf13_ok = false;
                                        break;
                                    }
                                }

                                if !aff_gf13_ok {
                                    continue;
                                }
                                rep.stats[dim_idx][1][0].gf2_gf13_pass += 1;

                                // Build row_x and row_y for full CRT solve
                                let mut row_x = Vec::with_capacity(dim);
                                let mut row_y = Vec::with_capacity(dim);
                                for r in 0..dim {
                                    let rctx = &cfg.rows[r];
                                    row_x.push(rctx.x_rows_aff.clone());
                                    row_y.push(
                                        rctx.crib_indices.iter().map(|&k| m_h[k]).collect::<Vec<u8>>(),
                                    );
                                }

                                if let Some((b_mat, d_vec)) =
                                    solve_invertible_crt(&row_x, &row_y, dim, true)
                                {
                                    let pt = decrypt_full(
                                        &ctx_ref,
                                        word,
                                        pa,
                                        pm,
                                        OrderKind::PolyToHill,
                                        ha,
                                        dim,
                                        cfg.off,
                                        &b_mat,
                                        &d_vec,
                                    );
                                    let cm = count_crib_matches(&pt);
                                    if cm == 24 {
                                        rep.stats[dim_idx][1][0].inv_mod26_pass += 1;
                                        rep.survivors.push(Survivor {
                                            word: word.text.clone(),
                                            poly_alpha: poly_alphas[pa],
                                            poly_mode: pm,
                                            order: OrderKind::PolyToHill,
                                            hill_alpha: hill_alphas[ha],
                                            dim,
                                            off: cfg.off,
                                            affine: true,
                                            b_mat,
                                            d_vec,
                                            crib_matches: cm,
                                            ioc: calc_ioc(&pt),
                                            plaintext: bytes_to_str(&pt),
                                        });
                                    }
                                }

                                if lin_gf2_ok {
                                    let mut lin_gf13_ok = true;
                                    for r in 0..dim {
                                        let rctx = &cfg.rows[r];
                                        let len = rctx.crib_indices.len();
                                        for (j, &k) in rctx.crib_indices.iter().enumerate() {
                                            y_buf[j] = m_h[k] % 13;
                                        }
                                        if !check_gf13_vecs(&y_buf, len, &rctx.gf13_lin) {
                                            lin_gf13_ok = false;
                                            break;
                                        }
                                    }
                                    if lin_gf13_ok {
                                        rep.stats[dim_idx][0][0].gf2_gf13_pass += 1;
                                        if let Some((b_mat, d_vec)) =
                                            solve_invertible_crt(&row_x, &row_y, dim, false)
                                        {
                                            let pt = decrypt_full(
                                                &ctx_ref,
                                                word,
                                                pa,
                                                pm,
                                                OrderKind::PolyToHill,
                                                ha,
                                                dim,
                                                cfg.off,
                                                &b_mat,
                                                &d_vec,
                                            );
                                            let cm = count_crib_matches(&pt);
                                            if cm == 24 {
                                                rep.stats[dim_idx][0][0].inv_mod26_pass += 1;
                                                rep.survivors.push(Survivor {
                                                    word: word.text.clone(),
                                                    poly_alpha: poly_alphas[pa],
                                                    poly_mode: pm,
                                                    order: OrderKind::PolyToHill,
                                                    hill_alpha: hill_alphas[ha],
                                                    dim,
                                                    off: cfg.off,
                                                    affine: false,
                                                    b_mat,
                                                    d_vec,
                                                    crib_matches: cm,
                                                    ioc: calc_ioc(&pt),
                                                    plaintext: bytes_to_str(&pt),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // =====================================================
                        // ORDER 2: Hill -> Poly  (M[i] = PolyDec(C[i]), M_blk = A*P_blk + b)
                        // =====================================================
                        for k in 0..24 {
                            let pos = CRIBS[k].0;
                            let m_idx = poly_dec_idx(ctx_ref.ct_poly_idx[pa][pos], crib_k[k], pm);
                            m_std[k] = p_tc[m_idx as usize];
                        }

                        for ha in 0..3 {
                            let h_ti = &ctx_ref.hill_to_idx[ha];
                            for k in 0..24 {
                                m_h[k] = h_ti[m_std[k] as usize];
                            }

                            for ci in 0..5 {
                                let cfg = &ctx_ref.order2[ha][ci];
                                let dim = cfg.dim;
                                let dim_idx = if dim == 2 { 0 } else { 1 };
                                rep.stats[dim_idx][0][1].configs += 1;
                                rep.stats[dim_idx][1][1].configs += 1;

                                let mut y_bits = [0u16; 3];
                                let mut aff_gf2_ok = true;
                                for r in 0..dim {
                                    let mut bits = 0u16;
                                    for (j, &k) in cfg.blk_crib_indices[r].iter().enumerate() {
                                        if (m_h[k] & 1) != 0 {
                                            bits |= 1u16 << j;
                                        }
                                    }
                                    y_bits[r] = bits;
                                    if !check_gf2_masks(bits, &cfg.gf2_aff) {
                                        aff_gf2_ok = false;
                                        break;
                                    }
                                }

                                if !aff_gf2_ok {
                                    continue;
                                }
                                rep.stats[dim_idx][1][1].gf2_pass += 1;

                                let mut lin_gf2_ok = true;
                                for r in 0..dim {
                                    if !check_gf2_masks(y_bits[r], &cfg.gf2_lin) {
                                        lin_gf2_ok = false;
                                        break;
                                    }
                                }
                                if lin_gf2_ok {
                                    rep.stats[dim_idx][0][1].gf2_pass += 1;
                                }

                                // Check Affine GF(13) on complete crib blocks
                                let mut aff_gf13_ok = true;
                                for r in 0..dim {
                                    for (j, &k) in cfg.blk_crib_indices[r].iter().enumerate() {
                                        y_buf[j] = m_h[k] % 13;
                                    }
                                    if !check_gf13_vecs(&y_buf, cfg.n_blks, &cfg.gf13_aff) {
                                        aff_gf13_ok = false;
                                        break;
                                    }
                                }

                                if !aff_gf13_ok {
                                    continue;
                                }
                                rep.stats[dim_idx][1][1].gf2_gf13_pass += 1;

                                // Exact full 24-crib CRT check on P[i] = B[r] . M_full_blk + d[r]
                                let mut m_full_h = [0u8; N];
                                for i in 0..N {
                                    let c_i = ctx_ref.ct_poly_idx[pa][i];
                                    let m_i = poly_dec_idx(c_i, key[i % klen], pm);
                                    m_full_h[i] = h_ti[p_tc[m_i as usize] as usize];
                                }

                                let mut row_x = vec![Vec::new(); dim];
                                let mut row_y = vec![Vec::new(); dim];
                                for &(pos, pt_std) in &CRIBS {
                                    let r = (pos - cfg.off) % dim;
                                    let blk_start = cfg.off + ((pos - cfg.off) / dim) * dim;
                                    let mut v = [0u8; 4];
                                    for c in 0..dim {
                                        v[c] = m_full_h[blk_start + c];
                                    }
                                    v[dim] = 1;
                                    row_x[r].push(v);
                                    row_y[r].push(h_ti[pt_std as usize]);
                                }

                                if let Some((b_mat, d_vec)) =
                                    solve_invertible_crt(&row_x, &row_y, dim, true)
                                {
                                    let pt = decrypt_full(
                                        &ctx_ref,
                                        word,
                                        pa,
                                        pm,
                                        OrderKind::HillToPoly,
                                        ha,
                                        dim,
                                        cfg.off,
                                        &b_mat,
                                        &d_vec,
                                    );
                                    let cm = count_crib_matches(&pt);
                                    if cm == 24 {
                                        rep.stats[dim_idx][1][1].inv_mod26_pass += 1;
                                        rep.survivors.push(Survivor {
                                            word: word.text.clone(),
                                            poly_alpha: poly_alphas[pa],
                                            poly_mode: pm,
                                            order: OrderKind::HillToPoly,
                                            hill_alpha: hill_alphas[ha],
                                            dim,
                                            off: cfg.off,
                                            affine: true,
                                            b_mat,
                                            d_vec,
                                            crib_matches: cm,
                                            ioc: calc_ioc(&pt),
                                            plaintext: bytes_to_str(&pt),
                                        });
                                    }
                                }

                                if lin_gf2_ok {
                                    let mut lin_gf13_ok = true;
                                    for r in 0..dim {
                                        for (j, &k) in cfg.blk_crib_indices[r].iter().enumerate() {
                                            y_buf[j] = m_h[k] % 13;
                                        }
                                        if !check_gf13_vecs(&y_buf, cfg.n_blks, &cfg.gf13_lin) {
                                            lin_gf13_ok = false;
                                            break;
                                        }
                                    }
                                    if lin_gf13_ok {
                                        rep.stats[dim_idx][0][1].gf2_gf13_pass += 1;
                                        if let Some((b_mat, d_vec)) =
                                            solve_invertible_crt(&row_x, &row_y, dim, false)
                                        {
                                            let pt = decrypt_full(
                                                &ctx_ref,
                                                word,
                                                pa,
                                                pm,
                                                OrderKind::HillToPoly,
                                                ha,
                                                dim,
                                                cfg.off,
                                                &b_mat,
                                                &d_vec,
                                            );
                                            let cm = count_crib_matches(&pt);
                                            if cm == 24 {
                                                rep.stats[dim_idx][0][1].inv_mod26_pass += 1;
                                                rep.survivors.push(Survivor {
                                                    word: word.text.clone(),
                                                    poly_alpha: poly_alphas[pa],
                                                    poly_mode: pm,
                                                    order: OrderKind::HillToPoly,
                                                    hill_alpha: hill_alphas[ha],
                                                    dim,
                                                    off: cfg.off,
                                                    affine: false,
                                                    b_mat,
                                                    d_vec,
                                                    crib_matches: cm,
                                                    ioc: calc_ioc(&pt),
                                                    plaintext: bytes_to_str(&pt),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            rep
        }));
    }

    let mut total = SweepReport::default();
    for h in handles {
        total.merge(h.join().expect("Worker thread panicked"));
    }
    total
}

// =============================================================================
// Synthetic Encryption Helpers for Self-Tests
// =============================================================================

fn encrypt_hill(
    pt_std: &[u8; N],
    hill_alpha: AlphaKind,
    dim: usize,
    off: usize,
    a_mat: &[[u8; 3]; 3],
    b_vec: &[u8; 3],
) -> [u8; N] {
    let (h_tc, h_ti) = hill_alpha.tables();
    let mut out = *pt_std;
    let mut blk = off;
    while blk + dim <= N {
        let mut x = [0u8; 3];
        for c in 0..dim {
            x[c] = h_ti[pt_std[blk + c] as usize];
        }
        for r in 0..dim {
            let mut sum = b_vec[r] as u32;
            for c in 0..dim {
                sum += a_mat[r][c] as u32 * x[c] as u32;
            }
            out[blk + r] = h_tc[(sum % 26) as usize];
        }
        blk += dim;
    }
    out
}

fn encrypt_poly(
    pt_std: &[u8; N],
    poly_alpha: AlphaKind,
    mode: PolyMode,
    key_str: &str,
) -> [u8; N] {
    let (p_tc, p_ti) = poly_alpha.tables();
    let key: Vec<u8> = key_str
        .bytes()
        .map(|b| p_ti[(b - b'A') as usize])
        .collect();
    let klen = key.len();
    let mut out = [0u8; N];
    for i in 0..N {
        let p_i = p_ti[pt_std[i] as usize];
        let c_i = poly_enc_idx(p_i, key[i % klen], mode);
        out[i] = p_tc[c_i as usize];
    }
    out
}

fn build_synthetic_pt() -> [u8; N] {
    // 97-char English-like synthetic plaintext containing official K4 cribs at 21..34 and 63..74
    let filler = "THEQUICKBROWNFOXJUMPSOVERLAZYDOGSINBERLINATMIDNIGHTWHILETHECLOCKSTRIKESTWELVEANDTHEWINDBLOWSFASTX";
    assert_eq!(filler.len(), N);
    let mut pt = [0u8; N];
    for (i, &b) in filler.as_bytes().iter().enumerate() {
        pt[i] = b - b'A';
    }
    for &(pos, ch) in &CRIBS {
        pt[pos] = ch;
    }
    pt
}

fn run_self_tests(words: Arc<Vec<WordEntry>>) {
    println!("=== Running Synthetic Self-Tests (Full 169,426-Word Dictionary Sweep) ===");
    let synth_pt = build_synthetic_pt();
    let synth_pt_str = bytes_to_str(&synth_pt);

    // Self-Test 1: 2x2 Affine Hill(KRYPTOS, off=1) -> Vig(STD, "ABSCISSA")
    {
        let t0 = Instant::now();
        let a_mat = [[3, 5, 0], [7, 12, 0], [0, 0, 0]]; // det = 36 - 35 = 1 (mod 26)
        let b_vec = [4, 19, 0];
        let m = encrypt_hill(&synth_pt, AlphaKind::Kry, 2, 1, &a_mat, &b_vec);
        let ct = encrypt_poly(&m, AlphaKind::Std, PolyMode::Vig, "ABSCISSA");
        let rep = run_sweep(ct, Arc::clone(&words));
        let dt = t0.elapsed().as_secs_f64();

        // Filter to exact matching family (2x2 Affine, Hill->Poly) and also check total survivors
        let matched: Vec<&Survivor> = rep
            .survivors
            .iter()
            .filter(|s| {
                s.word == "ABSCISSA"
                    && s.poly_alpha == AlphaKind::Std
                    && s.poly_mode == PolyMode::Vig
                    && s.order == OrderKind::HillToPoly
                    && s.hill_alpha == AlphaKind::Kry
                    && s.dim == 2
                    && s.off == 1
                    && s.affine
                    && s.plaintext == synth_pt_str
            })
            .collect();
        println!(
            "[Self-Test 1] 2x2 Affine Hill(KRYPTOS, off=1) -> Vig(STD, ABSCISSA): total_survivors={}, exact_match={}, time={:.3}s",
            rep.survivors.len(),
            matched.len(),
            dt
        );
        assert_eq!(
            matched.len(),
            1,
            "Self-Test 1 failed: expected exact recovery of ABSCISSA!"
        );
        assert_eq!(
            rep.survivors.len(),
            1,
            "Self-Test 1 expected unique recovery across entire 60.99M search space!"
        );
    }

    // Self-Test 2: Vig(KRYPTOS, "PALIMPSEST") -> 3x3 Linear Hill(STD, off=2)
    {
        let t0 = Instant::now();
        let a_mat = [[6, 24, 1], [13, 16, 10], [20, 17, 15]]; // det = 441 == 25 == -1 (mod 26)
        let b_vec = [0, 0, 0];
        let m = encrypt_poly(&synth_pt, AlphaKind::Kry, PolyMode::Vig, "PALIMPSEST");
        let ct = encrypt_hill(&m, AlphaKind::Std, 3, 2, &a_mat, &b_vec);
        let rep = run_sweep(ct, Arc::clone(&words));
        let dt = t0.elapsed().as_secs_f64();

        // Note: a Linear Hill solution also satisfies Affine Hill (with d_vec = [0,0,0]),
        // so both affine=false and affine=true recover the exact same unique (PALIMPSEST, 3x3, STD, off=2).
        let matched_lin: Vec<&Survivor> = rep
            .survivors
            .iter()
            .filter(|s| {
                s.word == "PALIMPSEST"
                    && s.poly_alpha == AlphaKind::Kry
                    && s.poly_mode == PolyMode::Vig
                    && s.order == OrderKind::PolyToHill
                    && s.hill_alpha == AlphaKind::Std
                    && s.dim == 3
                    && s.off == 2
                    && !s.affine
                    && s.d_vec == [0, 0, 0]
                    && s.plaintext == synth_pt_str
            })
            .collect();
        let matched_aff: Vec<&Survivor> = rep
            .survivors
            .iter()
            .filter(|s| {
                s.word == "PALIMPSEST"
                    && s.poly_alpha == AlphaKind::Kry
                    && s.poly_mode == PolyMode::Vig
                    && s.order == OrderKind::PolyToHill
                    && s.hill_alpha == AlphaKind::Std
                    && s.dim == 3
                    && s.off == 2
                    && s.affine
                    && s.d_vec == [0, 0, 0]
                    && s.plaintext == synth_pt_str
            })
            .collect();
        println!(
            "[Self-Test 2] Vig(KRYPTOS, PALIMPSEST) -> 3x3 Linear Hill(STD, off=2): total_survivors={} (lin={}, aff_with_d0={}), time={:.3}s",
            rep.survivors.len(),
            matched_lin.len(),
            matched_aff.len(),
            dt
        );
        assert_eq!(
            matched_lin.len(),
            1,
            "Self-Test 2 failed: expected exact linear recovery of PALIMPSEST!"
        );
        assert_eq!(
            matched_aff.len(),
            1,
            "Self-Test 2 failed: expected exact affine(d=0) recovery of PALIMPSEST!"
        );
        assert_eq!(
            rep.survivors.len(),
            2,
            "Self-Test 2 expected unique recovery (1 linear + 1 affine with d=0) across entire 60.99M search space!"
        );
    }
    println!("=== Both Synthetic Self-Tests PASSED (Unique Exact Recovery Verified!) ===\n");
}

fn main() {
    let total_t0 = Instant::now();
    println!("Experiment H73: Rust 16-Thread Exact Algebraic CRT Solver");
    println!("Dictionary (169,426 words) x 6 Poly Modes x 2 Orders x 3 Hill Alphabets x (2x2 & 3x3 Linear/Affine Hill)\n");

    let t_load = Instant::now();
    let words = Arc::new(load_words(WORDLIST_PATH));
    println!(
        "Loaded {} words from {} in {:.3}s\n",
        words.len(),
        WORDLIST_PATH,
        t_load.elapsed().as_secs_f64()
    );

    // 1. Synthetic Self-Tests
    run_self_tests(Arc::clone(&words));

    // 2. Real K4 Sweep
    let mut k4_ct = [0u8; N];
    for (i, &b) in K4_CT_STR.as_bytes().iter().enumerate() {
        k4_ct[i] = b - b'A';
    }

    println!("=== Running Real K4 Exact Algebraic CRT Sweep ===");
    let t_k4 = Instant::now();
    let rep = run_sweep(k4_ct, Arc::clone(&words));
    let k4_dt = t_k4.elapsed().as_secs_f64();

    let dim_names = ["2x2 (Part A)", "3x3 (Part B)"];
    let aff_names = ["Linear", "Affine"];
    let ord_names = ["Poly->Hill", "Hill->Poly"];

    let mut grand = BucketStats::default();
    println!(
        "{:<14} | {:<6} | {:<10} | {:>12} | {:>10} | {:>10} | {:>10}",
        "Part", "Type", "Order", "Configs", "GF(2) Pass", "GF2+13", "InvMod26"
    );
    println!("{}", "-".repeat(86));
    for d in 0..2 {
        for a in 0..2 {
            for o in 0..2 {
                let s = &rep.stats[d][a][o];
                grand.add_assign(s);
                println!(
                    "{:<14} | {:<6} | {:<10} | {:>12} | {:>10} | {:>10} | {:>10}",
                    dim_names[d],
                    aff_names[a],
                    ord_names[o],
                    s.configs,
                    s.gf2_pass,
                    s.gf2_gf13_pass,
                    s.inv_mod26_pass
                );
            }
        }
    }
    println!("{}", "-".repeat(86));
    println!(
        "{:<14} | {:<6} | {:<10} | {:>12} | {:>10} | {:>10} | {:>10}",
        "TOTAL",
        "ALL",
        "ALL",
        grand.configs,
        grand.gf2_pass,
        grand.gf2_gf13_pass,
        grand.inv_mod26_pass
    );

    println!(
        "\nK4 Sweep Runtime: {:.3}s | Total Runtime (incl. load + 2 full self-tests): {:.3}s",
        k4_dt,
        total_t0.elapsed().as_secs_f64()
    );
    println!("Total Invertible mod 26 Survivors on K4: {}", rep.survivors.len());
    for (i, s) in rep.survivors.iter().enumerate() {
        println!(
            "  [Survivor #{}] word={} poly={}({}) order={} hill={} {}x{} off={} affine={} cribs={}/24 IoC={:.5}\n    B={:?} d={:?}\n    PT={}",
            i + 1,
            s.word,
            s.poly_mode.name(),
            s.poly_alpha.name(),
            s.order.name(),
            s.hill_alpha.name(),
            s.dim,
            s.dim,
            s.off,
            s.affine,
            s.crib_matches,
            s.ioc,
            s.b_mat,
            s.d_vec,
            s.plaintext
        );
    }
}
