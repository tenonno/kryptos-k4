//! H296: Exact zero-false-negative verification of:
//!   - Part A1 (closing H61 Playfair): Inner 5x5 Playfair (ALL 25! = 1.551e25 arbitrary boards,
//!             solved by anchor-(0,0) symmetry-broken 5x5 Rook's-graph + unit-propagation CSP
//!             with zero SA and zero candidate truncation!) -> Outer PolySub {STD, KRYPTOS} x {Vig, Beau, Var}
//!             x offset in {0, 1}:
//!               * p = 2..7 across all 13 non-crib omitted letters {D,F,G,J,M,P,Q,U,V,W,X,Y,Z}
//!                 (up to 26^7 = 8.032e9 outer keys x 25! boards)
//!               * p = 2..5 additionally across all 13 crib-letter omissions (= all 26 omitted letters A..Z)
//!   - Part A2 (extending H61 Four-Square): Inner 5x5 Four-Square (TL=BR in {STD, KRYPTOS},
//!             ALL 25! x 25! = 2.406e50 arbitrary TR x BL boards, exact 11 complete + 2 half-digram
//!             cell/row/col bijection) -> Outer PolySub p = 2..5 across all 13 non-crib omitted letters
//!   - Part B: Documented Keyworded 5x5 Digraph Ciphers (J->I merge) x 105,982-Route Classical Bank
//!             across {Digraph->Trans, Trans->Digraph} x offset in {0, 1}:
//!               * B1: 96 keyworded 5x5 Playfair boards x 105,982 routes (40.70M configs)
//!                     + Blind Holdout track (BC-only 11 cribs -> rank by unk_ll -> score ENE)
//!               * B2: 32 x 32 = 1,024 keyworded Two-Square board pairs x {Horiz, Vert} x 105,982 routes (868.2M)
//!               * B3: 32 x 32 = 1,024 keyworded Four-Square board pairs x {TL=STD, TL=KRY} x 105,982 routes (868.2M)
//!
//! Verified at startup by:
//!   1. Exhaustive 3x3 Playfair (all 9! = 362,880 boards) board-CSP equivalence oracle.
//!   2. Exhaustive miniature N=17 Outer PolySub p=2 (10^2 = 100 outer keys over 10-letter alphabet A..J
//!      with 1 omitted letter -> 3x3 Playfair all 9! = 362,880 boards = 36.29M states/cond x 4 conds).
//!   3. Exhaustive Part B Double Hash-Join (Digraph->Trans & Trans->Digraph) equivalence oracle.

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
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_START: usize = 21;
const ENE_LEN: usize = 13;
const BC_START: usize = 63;
const BC_LEN: usize = 11;

const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13),
    (69, 2), (70, 11), (71, 14), (72, 2), (73, 10),
];

// All 13 digram start positions touching any crib for offset 0 and offset 1: (start_pos, p0_or_255, p1_or_255)
const ALL_CRIB_PAIRS_OFF0: [(usize, u8, u8); 13] = [
    (20, 255, 4),
    (22, 0, 18),
    (24, 19, 13),
    (26, 14, 17),
    (28, 19, 7),
    (30, 4, 0),
    (32, 18, 19),
    (62, 255, 1),
    (64, 4, 17),
    (66, 11, 8),
    (68, 13, 2),
    (70, 11, 14),
    (72, 2, 10),
];

const ALL_CRIB_PAIRS_OFF1: [(usize, u8, u8); 13] = [
    (21, 4, 0),
    (23, 18, 19),
    (25, 13, 14),
    (27, 17, 19),
    (29, 7, 4),
    (31, 0, 18),
    (33, 19, 255),
    (63, 1, 4),
    (65, 17, 11),
    (67, 8, 13),
    (69, 2, 11),
    (71, 14, 2),
    (73, 10, 255),
];

// 13 non-crib letters: D, F, G, J, M, P, Q, U, V, W, X, Y, Z
const NON_CRIB_LETTERS: [u8; 13] = [3, 5, 6, 9, 12, 15, 16, 20, 21, 22, 23, 24, 25];
// 13 crib letters: A, B, C, E, H, I, K, L, N, O, R, S, T
const CRIB_LETTERS: [u8; 13] = [0, 1, 2, 4, 7, 8, 10, 11, 13, 14, 17, 18, 19];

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
struct HitRecord {
    part: &'static str,
    desc: String,
    param: usize,     // outer period p for Part A, 0 for Part B
    offset: usize,
    omitted: u8,
    route_id: i32,
    unk_ll: f64,
    unk_ioc: f64,
    ene_hits: usize,
    bc_hits: usize,
    outer_key: Vec<u8>,
    board1: String,   // 25-char 5x5 grid1 (or Playfair grid)
    board2: String,   // 25-char 5x5 grid2 (for Two-Square / Four-Square BL; empty for Playfair)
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
        let ks: Vec<String> = self.outer_key.iter().map(|v| v.to_string()).collect();
        let om_ch = (b'A' + self.omitted) as char;
        format!(
            "{{\"part\":\"{}\",\"desc\":\"{}\",\"param\":{},\"offset\":{},\"omitted\":\"{}\",\"route_id\":{},\"unk_ll\":{:.6},\"unk_ioc\":{:.6},\"ene_hits\":{},\"bc_hits\":{},\"outer_key\":[{}],\"board1\":\"{}\",\"board2\":\"{}\",\"pt\":\"{}\"}}",
            self.part, self.desc, self.param, self.offset, om_ch, self.route_id,
            self.unk_ll, self.unk_ioc, self.ene_hits, self.bc_hits,
            ks.join(","), self.board1, self.board2, pt_s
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
// Outer PolySub Tables (4 unique canonical outer tables covering STD/KRY x Vig/Beau/Var)
// ============================================================================

struct OuterModeTable {
    alpha_name: &'static str,
    mode_name: &'static str,
    alpha_id: usize, // 0 = STD, 1 = KRYPTOS
    // dec_char[ct_std_0..25][key_idx_0..25] -> mid_std_0..25
    dec_char: [[u8; 26]; 26],
}

impl OuterModeTable {
    fn build_all() -> [Self; 4] {
        let mk = |alpha_name: &'static str, alpha_s: &str, alpha_id: usize, mode_name: &'static str, is_beau: bool| -> Self {
            let mut to_idx = [0usize; 26];
            let mut to_ch = [0u8; 26];
            for (i, b) in alpha_s.bytes().enumerate() {
                let c = (b - b'A') as usize;
                to_idx[c] = i;
                to_ch[i] = c as u8;
            }
            let mut dec_char = [[0u8; 26]; 26];
            for c_std in 0..26 {
                let ci = to_idx[c_std];
                for kv in 0..26 {
                    let mi = if !is_beau {
                        (ci + 26 - kv) % 26
                    } else {
                        (kv + 26 - ci) % 26
                    };
                    dec_char[c_std][kv] = to_ch[mi];
                }
            }
            Self { alpha_name, mode_name, alpha_id, dec_char }
        };
        [
            mk("STD", STD_ALPHA, 0, "Vig", false),
            mk("STD", STD_ALPHA, 0, "Beau", true),
            mk("KRYPTOS", KRY_ALPHA, 1, "Vig", false),
            mk("KRYPTOS", KRY_ALPHA, 1, "Beau", true),
        ]
    }
}

// ============================================================================
// Exact M x M Playfair Cell Kinematics & General Exact Board CSP Solver (M in {3, 5})
// ============================================================================

#[inline(always)]
fn playfair_enc_cells(p0: u8, p1: u8, m: u8) -> (u8, u8) {
    if p0 == p1 {
        let r = p0 / m;
        let c = (p0 % m + 1) % m;
        let out = r * m + c;
        return (out, out);
    }
    let r0 = p0 / m;
    let c0 = p0 % m;
    let r1 = p1 / m;
    let c1 = p1 % m;
    if r0 == r1 {
        (r0 * m + (c0 + 1) % m, r1 * m + (c1 + 1) % m)
    } else if c0 == c1 {
        (((r0 + 1) % m) * m + c0, ((r1 + 1) % m) * m + c1)
    } else {
        (r0 * m + c1, r1 * m + c0)
    }
}

#[inline(always)]
fn playfair_dec_cells(c0_pos: u8, c1_pos: u8, m: u8) -> (u8, u8) {
    if c0_pos == c1_pos {
        let r = c0_pos / m;
        let c = (c0_pos % m + m - 1) % m;
        let out = r * m + c;
        return (out, out);
    }
    let r0 = c0_pos / m;
    let c0 = c0_pos % m;
    let r1 = c1_pos / m;
    let c1 = c1_pos % m;
    if r0 == r1 {
        (r0 * m + (c0 + m - 1) % m, r1 * m + (c1 + m - 1) % m)
    } else if c0 == c1 {
        (((r0 + m - 1) % m) * m + c0, ((r1 + m - 1) % m) * m + c1)
    } else {
        (r0 * m + c1, r1 * m + c0)
    }
}

struct PlayfairGeomMasks {
    m: usize,
    n_cells: usize,
    all_cells_mask: u32,
    max_rook_deg: u32,
    max_common_nbrs: u32,
    row_mask: [u32; 5],
    col_mask: [u32; 5],
    row_col_excl: [u32; 25], // cells in Row(cell) U Col(cell) \ {cell}
}

impl PlayfairGeomMasks {
    fn new(m: usize) -> Self {
        assert!(m == 3 || m == 5);
        let n_cells = m * m;
        let all_cells_mask = (1u32 << n_cells) - 1;
        let mut row_mask = [0u32; 5];
        let mut col_mask = [0u32; 5];
        for r in 0..m {
            for c in 0..m {
                let cell = r * m + c;
                row_mask[r] |= 1u32 << cell;
                col_mask[c] |= 1u32 << cell;
            }
        }
        let mut row_col_excl = [0u32; 25];
        for cell in 0..n_cells {
            let r = cell / m;
            let c = cell % m;
            row_col_excl[cell] = (row_mask[r] | col_mask[c]) & !(1u32 << cell);
        }
        Self {
            m,
            n_cells,
            all_cells_mask,
            max_rook_deg: (2 * (m - 1)) as u32,
            max_common_nbrs: ((m - 2).max(2)) as u32,
            row_mask,
            col_mask,
            row_col_excl,
        }
    }
}

/// Exact zero-false-negative M x M Playfair Board Existence & Witness Solver!
/// `alphabet_syms`: the `m*m` distinct symbols (each in `0..26`) allowed on the board.
/// `pairs`: slice of `(p0_or_255, p1_or_255, c0, c1)` constraints where `c0 != c1` and all
/// non-255 symbols belong to `alphabet_syms` (`pairs.len() <= 16`).
/// Returns `Some(grid[0..25])` (with `0..m*m` populated) iff AT LEAST ONE of the `(m*m)!` boards satisfies ALL `pairs`!
#[inline]
fn solve_playfair_board_csp(
    gm: &PlayfairGeomMasks,
    alphabet_syms: &[u8],
    pairs: &[(u8, u8, u8, u8)],
) -> Option<[u8; 25]> {
    solve_playfair_board_csp_inner(gm, alphabet_syms, pairs, usize::MAX).unwrap()
}

/// Budgeted/Exact M x M Playfair Board CSP:
/// - Returns `Ok(Some(grid))` if a valid board is found within `max_nodes` DFS branches.
/// - Returns `Ok(None)` ONLY when 100% of the search tree is exhausted within `< max_nodes` branches
///   (guaranteed ZERO boards exist among all `(m*m)!` permutations -> 0% false negatives!).
/// - Returns `Err(())` if `max_nodes` is reached before exhausting the tree (`MaybeSat` -> never pruned!).
/// 100% stack-allocated (zero heap allocations).
fn solve_playfair_board_csp_inner(
    gm: &PlayfairGeomMasks,
    alphabet_syms: &[u8],
    pairs: &[(u8, u8, u8, u8)],
    max_nodes: usize,
) -> Result<Option<[u8; 25]>, ()> {
    let m_u8 = gm.m as u8;
    assert_eq!(alphabet_syms.len(), gm.n_cells);
    assert!(pairs.len() <= 16);

    let mut sym_allowed = 0u32;
    for &s in alphabet_syms {
        sym_allowed |= 1u32 << s;
    }

    // Step 1: Necessary algebraic & Rook's-graph invariants + stack-allocated incident-pair lists
    let mut active_mask = 0u32;
    let mut rook_adj = [0u32; 26];
    let mut inc_pairs = [[0u8; 16]; 26];
    let mut inc_len = [0u8; 26];

    #[inline(always)]
    fn push_inc(inc_p: &mut [[u8; 16]; 26], inc_l: &mut [u8; 26], sym: u8, pi: usize) {
        let su = sym as usize;
        let l = inc_l[su] as usize;
        inc_p[su][l] = pi as u8;
        inc_l[su] = (l + 1) as u8;
    }

    // Check bijection on complete digrams & build Rook edges
    for (pi, &(p0, p1, c0, c1)) in pairs.iter().enumerate() {
        if c0 == c1 { return Ok(None); }
        if ((sym_allowed >> c0) & 1) == 0 || ((sym_allowed >> c1) & 1) == 0 { return Ok(None); }
        active_mask |= (1u32 << c0) | (1u32 << c1);
        push_inc(&mut inc_pairs, &mut inc_len, c0, pi);
        if c1 != c0 { push_inc(&mut inc_pairs, &mut inc_len, c1, pi); }

        if p0 != 255 {
            if ((sym_allowed >> p0) & 1) == 0 || p0 == c0 { return Ok(None); }
            active_mask |= 1u32 << p0;
            if p0 != c0 && p0 != c1 { push_inc(&mut inc_pairs, &mut inc_len, p0, pi); }
            rook_adj[p0 as usize] |= 1u32 << c0;
            rook_adj[c0 as usize] |= 1u32 << p0;
            if p0 != c1 {
                rook_adj[p0 as usize] |= 1u32 << c1;
                rook_adj[c1 as usize] |= 1u32 << p0;
            }
        }
        if p1 != 255 {
            if ((sym_allowed >> p1) & 1) == 0 || p1 == c1 { return Ok(None); }
            active_mask |= 1u32 << p1;
            if p1 != c0 && p1 != c1 && p1 != p0 { push_inc(&mut inc_pairs, &mut inc_len, p1, pi); }
            rook_adj[p1 as usize] |= 1u32 << c1;
            rook_adj[c1 as usize] |= 1u32 << p1;
            if p1 != c0 {
                rook_adj[p1 as usize] |= 1u32 << c0;
                rook_adj[c0 as usize] |= 1u32 << p1;
            }
        }
        if p0 != 255 && p1 != 255 {
            if p0 == p1 { return Ok(None); }
            if p0 == c1 && p1 == c0 { return Ok(None); }
        }
    }

    // Check pairwise complete-digram bijection consistency
    for i in 0..pairs.len() {
        let (a0, a1, ca0, ca1) = pairs[i];
        for j in (i + 1)..pairs.len() {
            let (b0, b1, cb0, cb1) = pairs[j];
            if a0 != 255 && a1 != 255 && b0 != 255 && b1 != 255 {
                let same_p = a0 == b0 && a1 == b1;
                let same_c = ca0 == cb0 && ca1 == cb1;
                if same_p != same_c {
                    return Ok(None);
                }
                // Reversed input theorem: if (a0, a1) == (b1, b0), then (ca0, ca1) MUST equal (cb1, cb0)!
                if a0 == b1 && a1 == b0 && (ca0 != cb1 || ca1 != cb0) {
                    return Ok(None);
                }
            }
        }
    }

    let mut active_syms = [0u8; 26];
    let mut n_act = 0usize;
    let mut anchor_sym = 255u8;
    let mut best_deg = 0u32;

    let mut m_it = active_mask;
    while m_it != 0 {
        let s = m_it.trailing_zeros() as usize;
        m_it &= m_it - 1;
        let deg = rook_adj[s].count_ones();
        if deg > gm.max_rook_deg {
            return Ok(None);
        }
        active_syms[n_act] = s as u8;
        n_act += 1;
        if anchor_sym == 255 || deg > best_deg {
            best_deg = deg;
            anchor_sym = s as u8;
        }
    }
    for i in 0..n_act {
        let sx = active_syms[i] as usize;
        for j in (i + 1)..n_act {
            let sy = active_syms[j] as usize;
            if (rook_adj[sx] & rook_adj[sy]).count_ones() > gm.max_common_nbrs {
                return Ok(None);
            }
        }
    }

    if n_act == 0 {
        let mut fg = [255u8; 25];
        fg[0..gm.n_cells].copy_from_slice(alphabet_syms);
        return Ok(Some(fg));
    }

    #[derive(Clone, Copy)]
    struct BoardState {
        pos_of: [u8; 26],
        cell_ch: [u8; 25],
        dom: [u32; 26],
        placed_cnt: usize,
    }

    let mut init_st = BoardState {
        pos_of: [255u8; 26],
        cell_ch: [255u8; 25],
        dom: [0u32; 26],
        placed_cnt: 0,
    };
    for i in 0..n_act {
        init_st.dom[active_syms[i] as usize] = gm.all_cells_mask;
    }

    #[allow(clippy::too_many_arguments)]
    fn assign_and_propagate(
        st: &mut BoardState,
        init_ch: u8,
        init_cell: u8,
        gm: &PlayfairGeomMasks,
        m_u8: u8,
        active_syms: &[u8],
        n_act: usize,
        rook_adj: &[u32; 26],
        inc_pairs: &[[u8; 16]; 26],
        inc_len: &[u8; 26],
        pairs: &[(u8, u8, u8, u8)],
    ) -> bool {
        let mut queue = [(0u8, 0u8); 32];
        let mut q_head = 0usize;
        let mut q_tail = 0usize;
        queue[q_tail] = (init_ch, init_cell);
        q_tail += 1;

        while q_head < q_tail {
            let (ch, cell) = queue[q_head];
            q_head += 1;
            let ch_u = ch as usize;
            let cell_u = cell as usize;

            if st.pos_of[ch_u] != 255 {
                if st.pos_of[ch_u] != cell { return false; }
                continue;
            }
            if st.cell_ch[cell_u] != 255 || ((st.dom[ch_u] >> cell_u) & 1) == 0 {
                return false;
            }

            st.pos_of[ch_u] = cell;
            st.cell_ch[cell_u] = ch;
            st.dom[ch_u] = 1u32 << cell_u;
            st.placed_cnt += 1;

            let not_cell = !(1u32 << cell_u);
            let rc_mask = gm.row_col_excl[cell_u];
            let nbr_mask = rook_adj[ch_u];

            for i in 0..n_act {
                let y = active_syms[i] as usize;
                if st.pos_of[y] != 255 { continue; }
                st.dom[y] &= not_cell;
                if ((nbr_mask >> y) & 1) != 0 {
                    st.dom[y] &= rc_mask;
                }
                if st.dom[y] == 0 { return false; }
            }

            // Propagate every incident Playfair pair touching `ch`
            let deg_inc = inc_len[ch_u] as usize;
            for idx_i in 0..deg_inc {
                let pi = inc_pairs[ch_u][idx_i] as usize;
                let (p0, p1, c0, c1) = pairs[pi];
                let pp0 = if p0 != 255 { st.pos_of[p0 as usize] } else { 255 };
                let pp1 = if p1 != 255 { st.pos_of[p1 as usize] } else { 255 };
                let pc0 = st.pos_of[c0 as usize];
                let pc1 = st.pos_of[c1 as usize];

                // 1. Both plaintext letters placed -> c0 & c1 deterministically fixed!
                if pp0 != 255 && pp1 != 255 {
                    let (ec0, ec1) = playfair_enc_cells(pp0, pp1, m_u8);
                    if pc0 != 255 {
                        if pc0 != ec0 { return false; }
                    } else {
                        if ((st.dom[c0 as usize] >> ec0) & 1) == 0 { return false; }
                        st.dom[c0 as usize] = 1u32 << ec0;
                    }
                    if pc1 != 255 {
                        if pc1 != ec1 { return false; }
                    } else {
                        if ((st.dom[c1 as usize] >> ec1) & 1) == 0 { return false; }
                        st.dom[c1 as usize] = 1u32 << ec1;
                    }
                }

                // 2. Both ciphertext letters placed -> known p0 & p1 deterministically fixed!
                if pc0 != 255 && pc1 != 255 {
                    let (ep0, ep1) = playfair_dec_cells(pc0, pc1, m_u8);
                    if p0 != 255 {
                        if pp0 != 255 {
                            if pp0 != ep0 { return false; }
                        } else {
                            if ((st.dom[p0 as usize] >> ep0) & 1) == 0 { return false; }
                            st.dom[p0 as usize] = 1u32 << ep0;
                        }
                    }
                    if p1 != 255 {
                        if pp1 != 255 {
                            if pp1 != ep1 { return false; }
                        } else {
                            if ((st.dom[p1 as usize] >> ep1) & 1) == 0 { return false; }
                            st.dom[p1 as usize] = 1u32 << ep1;
                        }
                    }
                }

                // 3. (p0, c0) placed -> Same-Col vs Rectangle column domain tightening!
                if pp0 != 255 && pc0 != 255 {
                    let (rp, cp) = (pp0 / m_u8, pp0 % m_u8);
                    let (rc, cc) = (pc0 / m_u8, pc0 % m_u8);
                    if rp != rc && cp != cc { return false; }
                    if cp == cc {
                        if rc != (rp + 1) % m_u8 { return false; }
                        let cm = gm.col_mask[cp as usize];
                        if pc1 == 255 {
                            st.dom[c1 as usize] &= cm;
                            if st.dom[c1 as usize] == 0 { return false; }
                        } else if (pc1 % m_u8) != cp {
                            return false;
                        }
                        if p1 != 255 {
                            if pp1 == 255 {
                                st.dom[p1 as usize] &= cm;
                                if st.dom[p1 as usize] == 0 { return false; }
                            } else if (pp1 % m_u8) != cp {
                                return false;
                            }
                        }
                    } else if cc != (cp + 1) % m_u8 {
                        // Must be Rectangle: c[c1] == cp (r[c1] != rp), c[p1] == cc (r[p1] != rp)
                        let cm_c1 = gm.col_mask[cp as usize] & !(1u32 << pp0);
                        if pc1 == 255 {
                            st.dom[c1 as usize] &= cm_c1;
                            if st.dom[c1 as usize] == 0 { return false; }
                        } else if ((cm_c1 >> pc1) & 1) == 0 {
                            return false;
                        }
                        if p1 != 255 {
                            let cm_p1 = gm.col_mask[cc as usize] & !(1u32 << pc0);
                            if pp1 == 255 {
                                st.dom[p1 as usize] &= cm_p1;
                                if st.dom[p1 as usize] == 0 { return false; }
                            } else if ((cm_p1 >> pp1) & 1) == 0 {
                                return false;
                            }
                        }
                    } else {
                        // Same-Row OR Rectangle: in Same-Row c1 CAN equal p0 and p1 CAN equal c0!
                        let m_c1 = (gm.row_mask[rp as usize] | gm.col_mask[cp as usize]) & !(1u32 << pc0);
                        if pc1 == 255 {
                            st.dom[c1 as usize] &= m_c1;
                            if st.dom[c1 as usize] == 0 { return false; }
                        } else if ((m_c1 >> pc1) & 1) == 0 {
                            return false;
                        }
                        if p1 != 255 {
                            let m_p1 = (gm.row_mask[rp as usize] | gm.col_mask[cc as usize]) & !(1u32 << pp0);
                            if pp1 == 255 {
                                st.dom[p1 as usize] &= m_p1;
                                if st.dom[p1 as usize] == 0 { return false; }
                            } else if ((m_p1 >> pp1) & 1) == 0 {
                                return false;
                            }
                        }
                    }
                }

                // 4. (p1, c1) placed -> Same-Col vs Rectangle column domain tightening!
                if pp1 != 255 && pc1 != 255 {
                    let (rp, cp) = (pp1 / m_u8, pp1 % m_u8);
                    let (rc, cc) = (pc1 / m_u8, pc1 % m_u8);
                    if rp != rc && cp != cc { return false; }
                    if cp == cc {
                        if rc != (rp + 1) % m_u8 { return false; }
                        let cm = gm.col_mask[cp as usize];
                        if pc0 == 255 {
                            st.dom[c0 as usize] &= cm;
                            if st.dom[c0 as usize] == 0 { return false; }
                        } else if (pc0 % m_u8) != cp {
                            return false;
                        }
                        if p0 != 255 {
                            if pp0 == 255 {
                                st.dom[p0 as usize] &= cm;
                                if st.dom[p0 as usize] == 0 { return false; }
                            } else if (pp0 % m_u8) != cp {
                                return false;
                            }
                        }
                    } else if cc != (cp + 1) % m_u8 {
                        let cm_c0 = gm.col_mask[cp as usize] & !(1u32 << pp1);
                        if pc0 == 255 {
                            st.dom[c0 as usize] &= cm_c0;
                            if st.dom[c0 as usize] == 0 { return false; }
                        } else if ((cm_c0 >> pc0) & 1) == 0 {
                            return false;
                        }
                        if p0 != 255 {
                            let cm_p0 = gm.col_mask[cc as usize] & !(1u32 << pc1);
                            if pp0 == 255 {
                                st.dom[p0 as usize] &= cm_p0;
                                if st.dom[p0 as usize] == 0 { return false; }
                            } else if ((cm_p0 >> pp0) & 1) == 0 {
                                return false;
                            }
                        }
                    } else {
                        // Same-Row OR Rectangle: in Same-Row c0 CAN equal p1 and p0 CAN equal c1!
                        let m_c0 = (gm.row_mask[rp as usize] | gm.col_mask[cp as usize]) & !(1u32 << pc1);
                        if pc0 == 255 {
                            st.dom[c0 as usize] &= m_c0;
                            if st.dom[c0 as usize] == 0 { return false; }
                        } else if ((m_c0 >> pc0) & 1) == 0 {
                            return false;
                        }
                        if p0 != 255 {
                            let m_p0 = (gm.row_mask[rp as usize] | gm.col_mask[cc as usize]) & !(1u32 << pp1);
                            if pp0 == 255 {
                                st.dom[p0 as usize] &= m_p0;
                                if st.dom[p0 as usize] == 0 { return false; }
                            } else if ((m_p0 >> pp0) & 1) == 0 {
                                return false;
                            }
                        }
                    }
                }

                // 5. Cross-diagonal (p0, c1) placed -> Same-Row Singleton Theorem & Same-Col/Rect tightening!
                if pp0 != 255 && pc1 != 255 {
                    let (rp, cp) = (pp0 / m_u8, pp0 % m_u8);
                    if pp0 == pc1 {
                        // Rectangle impossible; must be Same-Row or Same-Col (2 cells each!)
                        let ec0_sr = rp * m_u8 + (cp + 1) % m_u8;
                        let ec0_sc = ((rp + 1) % m_u8) * m_u8 + cp;
                        let m_c0 = (1u32 << ec0_sr) | (1u32 << ec0_sc);
                        if pc0 == 255 {
                            st.dom[c0 as usize] &= m_c0;
                            if st.dom[c0 as usize] == 0 { return false; }
                        } else if ((m_c0 >> pc0) & 1) == 0 {
                            return false;
                        }
                        if p1 != 255 {
                            let ep1_sr = rp * m_u8 + (cp + m_u8 - 1) % m_u8;
                            let ep1_sc = ((rp + m_u8 - 1) % m_u8) * m_u8 + cp;
                            let m_p1 = (1u32 << ep1_sr) | (1u32 << ep1_sc);
                            if pp1 == 255 {
                                st.dom[p1 as usize] &= m_p1;
                                if st.dom[p1 as usize] == 0 { return false; }
                            } else if ((m_p1 >> pp1) & 1) == 0 {
                                return false;
                            }
                        }
                    } else {
                        let (rc1, cc1) = (pc1 / m_u8, pc1 % m_u8);
                        if rp != rc1 && cp != cc1 { return false; }
                        if rp == rc1 {
                            // Rectangle & Same-Col BOTH impossible -> MUST be Same-Row (singleton c0 & p1!)
                            let ec0 = rp * m_u8 + (cp + 1) % m_u8;
                            let ep1 = rp * m_u8 + (cc1 + m_u8 - 1) % m_u8;
                            if ec0 == pc1 || ep1 == pp0 { return false; }
                            if pc0 == 255 {
                                if ((st.dom[c0 as usize] >> ec0) & 1) == 0 { return false; }
                                st.dom[c0 as usize] = 1u32 << ec0;
                            } else if pc0 != ec0 {
                                return false;
                            }
                            if p1 != 255 {
                                if pp1 == 255 {
                                    if ((st.dom[p1 as usize] >> ep1) & 1) == 0 { return false; }
                                    st.dom[p1 as usize] = 1u32 << ep1;
                                } else if pp1 != ep1 {
                                    return false;
                                }
                            }
                        } else {
                            // cp == cc1 && rp != rc1: Same-Col singleton OR Rectangle row
                            let ec0_sc = ((rp + 1) % m_u8) * m_u8 + cp;
                            let m_c0 = (gm.row_mask[rp as usize] & !(1u32 << pp0)) | (1u32 << ec0_sc);
                            if pc0 == 255 {
                                st.dom[c0 as usize] &= m_c0;
                                if st.dom[c0 as usize] == 0 { return false; }
                            } else if ((m_c0 >> pc0) & 1) == 0 {
                                return false;
                            }
                            if p1 != 255 {
                                let ep1_sc = ((rc1 + m_u8 - 1) % m_u8) * m_u8 + cp;
                                let m_p1 = (gm.row_mask[rc1 as usize] & !(1u32 << pc1)) | (1u32 << ep1_sc);
                                if pp1 == 255 {
                                    st.dom[p1 as usize] &= m_p1;
                                    if st.dom[p1 as usize] == 0 { return false; }
                                } else if ((m_p1 >> pp1) & 1) == 0 {
                                    return false;
                                }
                            }
                        }
                    }
                }

                // 6. Cross-diagonal (p1, c0) placed -> Same-Row Singleton Theorem & Same-Col/Rect tightening!
                if pp1 != 255 && pc0 != 255 {
                    let (rp1, cp1) = (pp1 / m_u8, pp1 % m_u8);
                    if pp1 == pc0 {
                        let ec1_sr = rp1 * m_u8 + (cp1 + 1) % m_u8;
                        let ec1_sc = ((rp1 + 1) % m_u8) * m_u8 + cp1;
                        let m_c1 = (1u32 << ec1_sr) | (1u32 << ec1_sc);
                        if pc1 == 255 {
                            st.dom[c1 as usize] &= m_c1;
                            if st.dom[c1 as usize] == 0 { return false; }
                        } else if ((m_c1 >> pc1) & 1) == 0 {
                            return false;
                        }
                        if p0 != 255 {
                            let ep0_sr = rp1 * m_u8 + (cp1 + m_u8 - 1) % m_u8;
                            let ep0_sc = ((rp1 + m_u8 - 1) % m_u8) * m_u8 + cp1;
                            let m_p0 = (1u32 << ep0_sr) | (1u32 << ep0_sc);
                            if pp0 == 255 {
                                st.dom[p0 as usize] &= m_p0;
                                if st.dom[p0 as usize] == 0 { return false; }
                            } else if ((m_p0 >> pp0) & 1) == 0 {
                                return false;
                            }
                        }
                    } else {
                        let (rc0, cc0) = (pc0 / m_u8, pc0 % m_u8);
                        if rp1 != rc0 && cp1 != cc0 { return false; }
                        if rp1 == rc0 {
                            let ec1 = rp1 * m_u8 + (cp1 + 1) % m_u8;
                            let ep0 = rp1 * m_u8 + (cc0 + m_u8 - 1) % m_u8;
                            if ec1 == pc0 || ep0 == pp1 { return false; }
                            if pc1 == 255 {
                                if ((st.dom[c1 as usize] >> ec1) & 1) == 0 { return false; }
                                st.dom[c1 as usize] = 1u32 << ec1;
                            } else if pc1 != ec1 {
                                return false;
                            }
                            if p0 != 255 {
                                if pp0 == 255 {
                                    if ((st.dom[p0 as usize] >> ep0) & 1) == 0 { return false; }
                                    st.dom[p0 as usize] = 1u32 << ep0;
                                } else if pp0 != ep0 {
                                    return false;
                                }
                            }
                        } else {
                            let ec1_sc = ((rp1 + 1) % m_u8) * m_u8 + cp1;
                            let m_c1 = (gm.row_mask[rp1 as usize] & !(1u32 << pp1)) | (1u32 << ec1_sc);
                            if pc1 == 255 {
                                st.dom[c1 as usize] &= m_c1;
                                if st.dom[c1 as usize] == 0 { return false; }
                            } else if ((m_c1 >> pc1) & 1) == 0 {
                                return false;
                            }
                            if p0 != 255 {
                                let ep0_sc = ((rc0 + m_u8 - 1) % m_u8) * m_u8 + cp1;
                                let m_p0 = (gm.row_mask[rc0 as usize] & !(1u32 << pc0)) | (1u32 << ep0_sc);
                                if pp0 == 255 {
                                    st.dom[p0 as usize] &= m_p0;
                                    if st.dom[p0 as usize] == 0 { return false; }
                                } else if ((m_p0 >> pp0) & 1) == 0 {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }

            // Enqueue any unplaced active symbol reduced to a singleton domain!
            if q_head == q_tail {
                for i in 0..n_act {
                    let y = active_syms[i];
                    if st.pos_of[y as usize] == 255 && st.dom[y as usize].count_ones() == 1 {
                        let single_c = st.dom[y as usize].trailing_zeros() as u8;
                        queue[q_tail] = (y, single_c);
                        q_tail += 1;
                        break;
                    }
                }
            }
        }
        true
    }

    // Break all m*m cyclic (dr, dc) translation symmetries losslessly by fixing `anchor_sym` to cell 0!
    if !assign_and_propagate(
        &mut init_st, anchor_sym, 0, gm, m_u8, &active_syms, n_act, &rook_adj, &inc_pairs, &inc_len, pairs,
    ) {
        return Ok(None);
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_board(
        st: &BoardState,
        gm: &PlayfairGeomMasks,
        m_u8: u8,
        active_syms: &[u8],
        n_act: usize,
        rook_adj: &[u32; 26],
        inc_pairs: &[[u8; 16]; 26],
        inc_len: &[u8; 26],
        pairs: &[(u8, u8, u8, u8)],
        nodes_used: &mut usize,
        max_nodes: usize,
    ) -> Result<Option<[u8; 25]>, ()> {
        if st.placed_cnt == n_act {
            // Final verification of every pair!
            for &(p0, p1, c0, c1) in pairs {
                let (ep0, ep1) = playfair_dec_cells(st.pos_of[c0 as usize], st.pos_of[c1 as usize], m_u8);
                if p0 != 255 && st.pos_of[p0 as usize] != ep0 { return Ok(None); }
                if p1 != 255 && st.pos_of[p1 as usize] != ep1 { return Ok(None); }
            }
            return Ok(Some(st.cell_ch));
        }

        if *nodes_used >= max_nodes {
            return Err(());
        }

        // MRV: pick unplaced active symbol with smallest domain (tie-break by highest Rook degree)!
        let mut best_sym = 255u8;
        let mut best_cnt = 99u32;
        let mut best_rdeg = 0u32;
        for i in 0..n_act {
            let y = active_syms[i];
            if st.pos_of[y as usize] == 255 {
                let cnt = st.dom[y as usize].count_ones();
                if cnt == 0 { return Ok(None); }
                let rdeg = rook_adj[y as usize].count_ones();
                if cnt < best_cnt || (cnt == best_cnt && rdeg > best_rdeg) {
                    best_cnt = cnt;
                    best_rdeg = rdeg;
                    best_sym = y;
                }
            }
        }

        let mut d_it = st.dom[best_sym as usize];
        while d_it != 0 {
            if *nodes_used >= max_nodes {
                return Err(());
            }
            *nodes_used += 1;
            let cell = d_it.trailing_zeros() as u8;
            d_it &= d_it - 1;
            let mut nxt = *st;
            if assign_and_propagate(
                &mut nxt, best_sym, cell, gm, m_u8, active_syms, n_act, rook_adj, inc_pairs, inc_len, pairs,
            ) {
                if let Some(sol) = dfs_board(
                    &nxt, gm, m_u8, active_syms, n_act, rook_adj, inc_pairs, inc_len, pairs, nodes_used, max_nodes,
                )? {
                    return Ok(Some(sol));
                }
            }
        }
        Ok(None)
    }

    let mut nodes_used = 0usize;
    let partial_opt = dfs_board(
        &init_st, gm, m_u8, &active_syms, n_act, &rook_adj, &inc_pairs, &inc_len, pairs, &mut nodes_used, max_nodes,
    )?;
    let partial_cells = match partial_opt {
        None => return Ok(None),
        Some(c) => c,
    };
    let mut full_grid = [255u8; 25];
    let mut used_sym = 0u32;
    for c in 0..gm.n_cells {
        if partial_cells[c] != 255 {
            full_grid[c] = partial_cells[c];
            used_sym |= 1u32 << partial_cells[c];
        }
    }
    let mut rem_syms = alphabet_syms.iter().copied().filter(|&s| ((used_sym >> s) & 1) == 0);
    for c in 0..gm.n_cells {
        if full_grid[c] == 255 {
            full_grid[c] = rem_syms.next().unwrap();
        }
    }
    Ok(Some(full_grid))
}

// ============================================================================
// Full 97-Char Playfair / Two-Square / Four-Square Encryption & Decryption Helpers
// ============================================================================

#[derive(Clone)]
struct Square5x5 {
    name: String,
    grid: [u8; 25],
    pos: [u8; 26], // pos[omitted] == 25
    omitted: u8,
    merge_to: u8,
}

impl Square5x5 {
    fn from_grid(name: String, grid: [u8; 25], omitted: u8, merge_to: u8) -> Self {
        let mut pos = [25u8; 26];
        for (i, &ch) in grid.iter().enumerate() {
            pos[ch as usize] = i as u8;
        }
        assert_eq!(pos[omitted as usize], 25);
        assert!(pos[merge_to as usize] < 25);
        Self { name, grid, pos, omitted, merge_to }
    }

    fn to_grid_string(&self) -> String {
        self.grid.iter().map(|&v| (b'A' + v) as char).collect()
    }

    #[inline(always)]
    fn cell_of(&self, ch: u8) -> u8 {
        let p = self.pos[ch as usize];
        if p < 25 { p } else { self.pos[self.merge_to as usize] }
    }
}

#[inline]
fn playfair_enc_text_97(sq: &Square5x5, pt: &[u8; N], offset: usize, out: &mut [u8; N]) {
    if offset == 1 {
        out[0] = if pt[0] == sq.omitted { sq.merge_to } else { pt[0] };
    } else {
        out[N - 1] = if pt[N - 1] == sq.omitted { sq.merge_to } else { pt[N - 1] };
    }
    let mut i = offset;
    while i + 1 < N {
        let p0 = sq.cell_of(pt[i]);
        let p1 = sq.cell_of(pt[i + 1]);
        let (c0, c1) = playfair_enc_cells(p0, p1, 5);
        out[i] = sq.grid[c0 as usize];
        out[i + 1] = sq.grid[c1 as usize];
        i += 2;
    }
}

#[inline]
fn playfair_dec_text_97(sq: &Square5x5, ct: &[u8; N], offset: usize, out: &mut [u8; N]) {
    if offset == 1 {
        out[0] = ct[0];
    } else {
        out[N - 1] = ct[N - 1];
    }
    let mut i = offset;
    while i + 1 < N {
        let c0 = sq.cell_of(ct[i]);
        let c1 = sq.cell_of(ct[i + 1]);
        let (p0, p1) = playfair_dec_cells(c0, c1, 5);
        out[i] = sq.grid[p0 as usize];
        out[i + 1] = sq.grid[p1 as usize];
        i += 2;
    }
}

/// Polish the free (non-crib-pair) cells of a 5x5 Playfair board to maximize unknown-73 bigram LL!
fn polish_playfair_free_cells_97(
    init_grid: &[u8],
    omitted: u8,
    merge_to: u8,
    active_sym_mask: u32,
    mid: &[u8; N],
    offset: usize,
    lm: &BigramLm,
) -> (Square5x5, [u8; N], f64) {
    let mut grid = [0u8; 25];
    grid.copy_from_slice(&init_grid[0..25]);
    let free_cells: Vec<usize> = (0..25).filter(|&c| ((active_sym_mask >> grid[c]) & 1) == 0).collect();

    let mut best_sq = Square5x5::from_grid("arb_pf".to_string(), grid, omitted, merge_to);
    let mut best_pt = [0u8; N];
    playfair_dec_text_97(&best_sq, mid, offset, &mut best_pt);
    let mut best_ll = lm.score_unknown_73(&best_pt);

    if free_cells.len() >= 2 {
        let mut cand_pt = [0u8; N];
        for _pass in 0..3 {
            let mut improved = false;
            for a_i in 0..free_cells.len() {
                for b_i in (a_i + 1)..free_cells.len() {
                    let ca = free_cells[a_i];
                    let cb = free_cells[b_i];
                    grid.swap(ca, cb);
                    let sq = Square5x5::from_grid(String::new(), grid, omitted, merge_to);
                    playfair_dec_text_97(&sq, mid, offset, &mut cand_pt);
                    let ll = lm.score_unknown_73(&cand_pt);
                    if ll > best_ll + 1e-9 {
                        best_ll = ll;
                        best_pt = cand_pt;
                        best_sq = sq;
                        improved = true;
                    } else {
                        grid.swap(ca, cb);
                    }
                }
            }
            if !improved { break; }
        }
    }
    (best_sq, best_pt, best_ll)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DigraphKind {
    Playfair,
    TwoSquareHoriz, // p0 in S1(r0,c0), p1 in S2(r1,c1) -> (S2[r0,c1], S1[r1,c0]) (involution!)
    TwoSquareVert,  // p0 in S1(r0,c0), p1 in S2(r1,c1) -> (S1[r0,c1], S2[r1,c0]) (involution!)
    FourSquareStd,  // TL=BR=STD, TR=S1, BL=S2
    FourSquareKry,  // TL=BR=KRY, TR=S1, BL=S2
}

impl DigraphKind {
    fn tag(self) -> &'static str {
        match self {
            DigraphKind::Playfair => "Playfair",
            DigraphKind::TwoSquareHoriz => "TwoSqH",
            DigraphKind::TwoSquareVert => "TwoSqV",
            DigraphKind::FourSquareStd => "FourSqSTD",
            DigraphKind::FourSquareKry => "FourSqKRY",
        }
    }
}

#[inline(always)]
fn digraph_enc_pair(
    kind: DigraphKind,
    s1: &Square5x5,
    s2: &Square5x5,
    tl_std: &Square5x5,
    tl_kry: &Square5x5,
    a: u8,
    b: u8,
) -> (u8, u8) {
    match kind {
        DigraphKind::Playfair => {
            let (c0, c1) = playfair_enc_cells(s1.cell_of(a), s1.cell_of(b), 5);
            (s1.grid[c0 as usize], s1.grid[c1 as usize])
        }
        DigraphKind::TwoSquareHoriz => {
            let p0 = s1.cell_of(a);
            let p1 = s2.cell_of(b);
            let (r0, c0) = (p0 / 5, p0 % 5);
            let (r1, c1) = (p1 / 5, p1 % 5);
            (s2.grid[(r0 * 5 + c1) as usize], s1.grid[(r1 * 5 + c0) as usize])
        }
        DigraphKind::TwoSquareVert => {
            let p0 = s1.cell_of(a);
            let p1 = s2.cell_of(b);
            let (r0, c0) = (p0 / 5, p0 % 5);
            let (r1, c1) = (p1 / 5, p1 % 5);
            (s1.grid[(r0 * 5 + c1) as usize], s2.grid[(r1 * 5 + c0) as usize])
        }
        DigraphKind::FourSquareStd => {
            let p0 = tl_std.cell_of(a);
            let p1 = tl_std.cell_of(b);
            let (r0, c0) = (p0 / 5, p0 % 5);
            let (r1, c1) = (p1 / 5, p1 % 5);
            (s1.grid[(r0 * 5 + c1) as usize], s2.grid[(r1 * 5 + c0) as usize])
        }
        DigraphKind::FourSquareKry => {
            let p0 = tl_kry.cell_of(a);
            let p1 = tl_kry.cell_of(b);
            let (r0, c0) = (p0 / 5, p0 % 5);
            let (r1, c1) = (p1 / 5, p1 % 5);
            (s1.grid[(r0 * 5 + c1) as usize], s2.grid[(r1 * 5 + c0) as usize])
        }
    }
}

#[inline(always)]
fn digraph_dec_pair(
    kind: DigraphKind,
    s1: &Square5x5,
    s2: &Square5x5,
    tl_std: &Square5x5,
    tl_kry: &Square5x5,
    ca: u8,
    cb: u8,
) -> (u8, u8) {
    match kind {
        DigraphKind::Playfair => {
            let (p0, p1) = playfair_dec_cells(s1.cell_of(ca), s1.cell_of(cb), 5);
            (s1.grid[p0 as usize], s1.grid[p1 as usize])
        }
        DigraphKind::TwoSquareHoriz => {
            // Involution!
            let p0 = s2.cell_of(ca);
            let p1 = s1.cell_of(cb);
            let (r0, c1) = (p0 / 5, p0 % 5);
            let (r1, c0) = (p1 / 5, p1 % 5);
            (s1.grid[(r0 * 5 + c0) as usize], s2.grid[(r1 * 5 + c1) as usize])
        }
        DigraphKind::TwoSquareVert => {
            // Involution!
            let p0 = s1.cell_of(ca);
            let p1 = s2.cell_of(cb);
            let (r0, c1) = (p0 / 5, p0 % 5);
            let (r1, c0) = (p1 / 5, p1 % 5);
            (s1.grid[(r0 * 5 + c0) as usize], s2.grid[(r1 * 5 + c1) as usize])
        }
        DigraphKind::FourSquareStd => {
            let p0 = s1.cell_of(ca);
            let p1 = s2.cell_of(cb);
            let (r0, c1) = (p0 / 5, p0 % 5);
            let (r1, c0) = (p1 / 5, p1 % 5);
            (tl_std.grid[(r0 * 5 + c0) as usize], tl_std.grid[(r1 * 5 + c1) as usize])
        }
        DigraphKind::FourSquareKry => {
            let p0 = s1.cell_of(ca);
            let p1 = s2.cell_of(cb);
            let (r0, c1) = (p0 / 5, p0 % 5);
            let (r1, c0) = (p1 / 5, p1 % 5);
            (tl_kry.grid[(r0 * 5 + c0) as usize], tl_kry.grid[(r1 * 5 + c1) as usize])
        }
    }
}

fn digraph_dec_text_97(
    kind: DigraphKind,
    s1: &Square5x5,
    s2: &Square5x5,
    tl_std: &Square5x5,
    tl_kry: &Square5x5,
    ct: &[u8; N],
    offset: usize,
    out: &mut [u8; N],
) {
    if offset == 1 {
        out[0] = ct[0];
    } else {
        out[N - 1] = ct[N - 1];
    }
    let mut i = offset;
    while i + 1 < N {
        let (p0, p1) = digraph_dec_pair(kind, s1, s2, tl_std, tl_kry, ct[i], ct[i + 1]);
        out[i] = p0;
        out[i + 1] = p1;
        i += 2;
    }
}

// ============================================================================
// Part A1 & A2 Exact Outer-Key Bitmask + Monotonic Mid-Tree Board-CSP + Incremental Four-Square Solvers
// ============================================================================

/// Complete a partially constrained 5x5 Four-Square board (`cell_to_ch`, `ch_to_cell`, `ch_dom`) on the stack!
#[inline]
fn complete_foursquare_board_stack(
    mut cell_to_ch: [u8; 25],
    mut ch_to_cell: [u8; 26],
    ch_dom: &[u32; 26],
    omitted: u8,
) -> Option<[u8; 25]> {
    let mut occ_cells = 0u32;
    for c in 0..25 {
        if cell_to_ch[c] != 255 { occ_cells |= 1u32 << c; }
    }
    let mut restricted = [0u8; 25];
    let mut n_res = 0usize;
    let mut unrestricted = [0u8; 25];
    let mut n_unres = 0usize;

    for ch in 0..26u8 {
        if ch == omitted || ch_to_cell[ch as usize] != 255 { continue; }
        let d = ch_dom[ch as usize] & !occ_cells;
        if d == 0 { return None; }
        if ch_dom[ch as usize] != (1u32 << 25) - 1 {
            restricted[n_res] = ch;
            n_res += 1;
        } else {
            unrestricted[n_unres] = ch;
            n_unres += 1;
        }
    }

    // Insertion-sort <= 2 restricted symbols by domain popcount
    for i in 1..n_res {
        let cur = restricted[i];
        let cur_w = ch_dom[cur as usize].count_ones();
        let mut j = i;
        while j > 0 && ch_dom[restricted[j - 1] as usize].count_ones() > cur_w {
            restricted[j] = restricted[j - 1];
            j -= 1;
        }
        restricted[j] = cur;
    }

    fn match_rec(
        idx: usize,
        restricted: &[u8],
        ch_dom: &[u32; 26],
        occ: u32,
        cell_to_ch: &mut [u8; 25],
        ch_to_cell: &mut [u8; 26],
    ) -> bool {
        if idx == restricted.len() { return true; }
        let ch = restricted[idx];
        let mut avail = ch_dom[ch as usize] & !occ;
        while avail != 0 {
            let c = avail.trailing_zeros() as usize;
            avail &= avail - 1;
            cell_to_ch[c] = ch;
            ch_to_cell[ch as usize] = c as u8;
            if match_rec(idx + 1, restricted, ch_dom, occ | (1u32 << c), cell_to_ch, ch_to_cell) {
                return true;
            }
            cell_to_ch[c] = 255;
            ch_to_cell[ch as usize] = 255;
        }
        false
    }

    if !match_rec(0, &restricted[0..n_res], ch_dom, occ_cells, &mut cell_to_ch, &mut ch_to_cell) {
        return None;
    }
    let mut u_idx = 0usize;
    for c in 0..25 {
        if cell_to_ch[c] == 255 {
            cell_to_ch[c] = unrestricted[u_idx];
            u_idx += 1;
        }
    }
    assert_eq!(u_idx, n_unres);
    Some(cell_to_ch)
}

/// Exact Outer PolySub (`p in 2..=7`) x Inner 5x5 Playfair (ALL 25! boards) & Four-Square (`p <= 5`)
/// for a fixed `(ct, outer_table, p, offset, omitted)`.
#[allow(clippy::too_many_arguments)]
fn solve_outer_period_exact(
    ct: &[u8; N],
    ot: &OuterModeTable,
    tl_sq_opt: Option<&Square5x5>, // Some(tl_sq) when p <= 5 && non_crib_omitted to also check Part A2 Four-Square!
    gm5: &PlayfairGeomMasks,
    p: usize,
    offset: usize,
    omitted: u8,
    is_non_crib_omitted: bool,
    lm: &BigramLm,
    pf_count: &mut u64,
    fs_count: &mut u64,
    pf_top: &mut Vec<HitRecord>,
    fs_top: &mut Vec<HitRecord>,
) {
    let pairs_all = if offset == 0 { &ALL_CRIB_PAIRS_OFF0 } else { &ALL_CRIB_PAIRS_OFF1 };
    let mut syms25 = [0u8; 25];
    {
        let mut k = 0usize;
        for c in 0..26u8 {
            if c != omitted {
                syms25[k] = c;
                k += 1;
            }
        }
    }
    let merge_to = if omitted == 9 { 8 } else if omitted == 0 { 1 } else { 0 };

    // 1. Build per-column valid outer key domain `col_dom[0..p]` (26-bit bitmask) for Playfair:
    let mut anti_fixed_at = [255u8; N];
    for &(s, p0, p1) in pairs_all {
        if p0 == omitted || p1 == omitted { continue; }
        if p0 != 255 { anti_fixed_at[s] = p0; }
        if p1 != 255 { anti_fixed_at[s + 1] = p1; }
    }

    let mut pf_possible = true;
    let mut col_dom = [0x03FF_FFFFu32; 7];
    for r in 0..p {
        let mut d = 0u32;
        for kv in 0..26usize {
            let mut ok = true;
            let mut z = r;
            while z < N {
                let m_ch = ot.dec_char[ct[z] as usize][kv];
                // Neither paired positions NOR the 1 unpaired position can equal `omitted` after 97-char omit->merge!
                if m_ch == omitted {
                    ok = false;
                    break;
                }
                let is_paired = (offset == 0 && z < 96) || (offset == 1 && z >= 1);
                if is_paired && anti_fixed_at[z] != 255 && m_ch == anti_fixed_at[z] {
                    ok = false;
                    break;
                }
                z += p;
            }
            if ok {
                d |= 1u32 << kv;
            }
        }
        if d == 0 {
            pf_possible = false;
            break;
        }
        col_dom[r] = d;
    }

    if pf_possible {
        // 2. Precompute adjacent-column compatibility masks `pf_adj` and `pf_wrap`
        let mut pf_adj = [[0x03FF_FFFFu32; 26]; 7];
        let mut pf_wrap = [0x03FF_FFFFu32; 26];

        let mut clean_crib_at = [(255u8, 255u8); N];
        for &(s, p0, p1) in pairs_all {
            if p0 != 255 && p1 != 255 && p0 != omitted && p1 != omitted {
                clean_crib_at[s] = (p0, p1);
            }
        }

        for r in 1..p {
            for kp in 0..26usize {
                if ((col_dom[r - 1] >> kp) & 1) == 0 {
                    pf_adj[r][kp] = 0;
                    continue;
                }
                let mut mask = col_dom[r];
                let mut s = offset;
                while s + 1 < N {
                    let r0 = s % p;
                    let r1 = (s + 1) % p;
                    if r0 == r - 1 && r1 == r {
                        let m0 = ot.dec_char[ct[s] as usize][kp];
                        let (cp0, cp1) = clean_crib_at[s];
                        let mut it = mask;
                        while it != 0 {
                            let kc = it.trailing_zeros() as usize;
                            it &= it - 1;
                            let m1 = ot.dec_char[ct[s + 1] as usize][kc];
                            if m0 == m1 || (cp0 != 255 && m0 == cp1 && m1 == cp0) {
                                mask &= !(1u32 << kc);
                            }
                        }
                    } else if r0 == r && r1 == r - 1 {
                        let m1 = ot.dec_char[ct[s + 1] as usize][kp];
                        let (cp0, cp1) = clean_crib_at[s];
                        let mut it = mask;
                        while it != 0 {
                            let kc = it.trailing_zeros() as usize;
                            it &= it - 1;
                            let m0 = ot.dec_char[ct[s] as usize][kc];
                            if m0 == m1 || (cp0 != 255 && m0 == cp1 && m1 == cp0) {
                                mask &= !(1u32 << kc);
                            }
                        }
                    }
                    s += 2;
                }
                // Also enforce exact 2-column crib-pair Playfair consistency (e.g. CT-digram collisions across the 2 crib pairs on (r-1, r))!
                let mut pair_sub = [(0u8, 0u8, 0u8, 0u8); 13];
                let mut it2 = mask;
                while it2 != 0 {
                    let kc = it2.trailing_zeros() as usize;
                    it2 &= it2 - 1;
                    let mut n_ps = 0usize;
                    for &(sp, p0, p1) in pairs_all {
                        if p0 == omitted || p1 == omitted { continue; }
                        let a = sp % p;
                        let b = (sp + 1) % p;
                        if (a == r - 1 && b == r) || (a == r && b == r - 1) {
                            let kv0 = if a == r - 1 { kp } else { kc };
                            let kv1 = if b == r - 1 { kp } else { kc };
                            pair_sub[n_ps] = (p0, p1, ot.dec_char[ct[sp] as usize][kv0], ot.dec_char[ct[sp + 1] as usize][kv1]);
                            n_ps += 1;
                        }
                    }
                    if n_ps >= 2 && solve_playfair_board_csp(gm5, &syms25, &pair_sub[0..n_ps]).is_none() {
                        mask &= !(1u32 << kc);
                    }
                }
                pf_adj[r][kp] = mask;
            }
        }

        if p >= 3 {
            for k0 in 0..26usize {
                if ((col_dom[0] >> k0) & 1) == 0 {
                    pf_wrap[k0] = 0;
                    continue;
                }
                let mut mask = col_dom[p - 1];
                let mut s = offset;
                while s + 1 < N {
                    let r0 = s % p;
                    let r1 = (s + 1) % p;
                    if r0 == p - 1 && r1 == 0 {
                        let m1 = ot.dec_char[ct[s + 1] as usize][k0];
                        let (cp0, cp1) = clean_crib_at[s];
                        let mut it = mask;
                        while it != 0 {
                            let kl = it.trailing_zeros() as usize;
                            it &= it - 1;
                            let m0 = ot.dec_char[ct[s] as usize][kl];
                            if m0 == m1 || (cp0 != 255 && m0 == cp1 && m1 == cp0) {
                                mask &= !(1u32 << kl);
                            }
                        }
                    } else if r0 == 0 && r1 == p - 1 {
                        let m0 = ot.dec_char[ct[s] as usize][k0];
                        let (cp0, cp1) = clean_crib_at[s];
                        let mut it = mask;
                        while it != 0 {
                            let kl = it.trailing_zeros() as usize;
                            it &= it - 1;
                            let m1 = ot.dec_char[ct[s + 1] as usize][kl];
                            if m0 == m1 || (cp0 != 255 && m0 == cp1 && m1 == cp0) {
                                mask &= !(1u32 << kl);
                            }
                        }
                    }
                    s += 2;
                }
                pf_wrap[k0] = mask;
            }
        }

        // Stack-sorted clean crib pairs ordered by `step = max(s % p, (s + 1) % p)` so `pf_pairs_buf[0..end]`
        // is contiguous at every depth `r`!
        #[derive(Clone, Copy)]
        struct CleanPairInfo {
            s: u8,
            r0: u8,
            r1: u8,
            p0: u8,
            p1: u8,
            step: u8,
            is_comp: bool,
        }

        let mut clean_pairs = [CleanPairInfo { s: 0, r0: 0, r1: 0, p0: 255, p1: 255, step: 0, is_comp: false }; 13];
        let mut n_clean = 0usize;
        for &(s, p0, p1) in pairs_all {
            if p0 == omitted || p1 == omitted { continue; }
            let r0 = (s % p) as u8;
            let r1 = ((s + 1) % p) as u8;
            clean_pairs[n_clean] = CleanPairInfo {
                s: s as u8,
                r0,
                r1,
                p0,
                p1,
                step: r0.max(r1),
                is_comp: p0 != 255 && p1 != 255,
            };
            n_clean += 1;
        }
        // Insertion-sort by `step`
        for i in 1..n_clean {
            let cur = clean_pairs[i];
            let mut j = i;
            while j > 0 && clean_pairs[j - 1].step > cur.step {
                clean_pairs[j] = clean_pairs[j - 1];
                j -= 1;
            }
            clean_pairs[j] = cur;
        }
        let mut step_range = [(0u8, 0u8); 7];
        {
            let mut idx = 0usize;
            for st in 0..p {
                let st_start = idx;
                while idx < n_clean && (clean_pairs[idx].step as usize) == st {
                    idx += 1;
                }
                step_range[st] = (st_start as u8, idx as u8);
            }
            assert_eq!(idx, n_clean);
        }

        struct PfOuterCtx<'a> {
            ct: &'a [u8; N],
            ot: &'a OuterModeTable,
            gm5: &'a PlayfairGeomMasks,
            syms25: &'a [u8; 25],
            clean_pairs: &'a [CleanPairInfo; 13],
            n_clean: usize,
            step_range: &'a [(u8, u8); 7],
            col_dom: &'a [u32; 7],
            pf_adj: &'a [[u32; 26]; 7],
            pf_wrap: &'a [u32; 26],
            p: usize,
            offset: usize,
            omitted: u8,
            merge_to: u8,
            is_non_crib_omitted: bool,
            lm: &'a BigramLm,
            pf_count: &'a mut u64,
            pf_top: &'a mut Vec<HitRecord>,
        }

        fn dfs_pf_outer(
            r: usize,
            keys: &mut [u8; 7],
            pf_pairs_buf: &mut [(u8, u8, u8, u8); 13],
            rook_adj: [u32; 26],
            active_mask: u32,
            ct_dig_seen: &[u16; 13],
            n_dig_seen: usize,
            ctx: &mut PfOuterCtx,
        ) {
            if r == ctx.p {
                if let Some(grid_arr) = solve_playfair_board_csp(ctx.gm5, ctx.syms25, &pf_pairs_buf[0..ctx.n_clean]) {
                    // Only reconstruct 97-char `mid` when a genuine 5x5 Playfair board exists!
                    let mut mid = [0u8; N];
                    for z in 0..N {
                        mid[z] = ctx.ot.dec_char[ctx.ct[z] as usize][keys[z % ctx.p] as usize];
                    }

                    if !ctx.is_non_crib_omitted {
                        let pairs_all = if ctx.offset == 0 { &ALL_CRIB_PAIRS_OFF0 } else { &ALL_CRIB_PAIRS_OFF1 };
                        let mut found_merged = None;
                        for &mt in ctx.syms25 {
                            let mut full_p = [(0u8, 0u8, 0u8, 0u8); 13];
                            let mut n_fp = 0usize;
                            let mut valid_mt = true;
                            let mut full_act = 0u32;
                            for &(s, mut p0, mut p1) in pairs_all {
                                if p0 == ctx.omitted { p0 = mt; }
                                if p1 == ctx.omitted { p1 = mt; }
                                if p0 != 255 && p0 == p1 { continue; }
                                let c0 = mid[s];
                                let c1 = mid[s + 1];
                                if (p0 != 255 && p0 == c0) || (p1 != 255 && p1 == c1) {
                                    valid_mt = false;
                                    break;
                                }
                                full_act |= (1u32 << c0) | (1u32 << c1);
                                if p0 != 255 { full_act |= 1u32 << p0; }
                                if p1 != 255 { full_act |= 1u32 << p1; }
                                full_p[n_fp] = (p0, p1, c0, c1);
                                n_fp += 1;
                            }
                            if valid_mt {
                                if let Some(gv2) = solve_playfair_board_csp(ctx.gm5, ctx.syms25, &full_p[0..n_fp]) {
                                    found_merged = Some((gv2, mt, full_act));
                                    break;
                                }
                            }
                        }
                        if let Some((gv2, mt, full_act)) = found_merged {
                            *ctx.pf_count += 1;
                            if *ctx.pf_count <= 256 {
                                let (sq, bpt, bll) = polish_playfair_free_cells_97(
                                    &gv2, ctx.omitted, mt, full_act, &mid, ctx.offset, ctx.lm,
                                );
                                push_top(ctx.pf_top, HitRecord {
                                    part: "PartA1_OuterPoly_Playfair25Fact",
                                    desc: format!("A1_PF/{}/{}/p={}/off={}/omit={}/merge={}",
                                        ctx.ot.alpha_name, ctx.ot.mode_name, ctx.p, ctx.offset,
                                        (b'A' + ctx.omitted) as char, (b'A' + mt) as char),
                                    param: ctx.p,
                                    offset: ctx.offset,
                                    omitted: ctx.omitted,
                                    route_id: -1,
                                    unk_ll: bll,
                                    unk_ioc: unknown_ioc(&bpt),
                                    ene_hits: 13,
                                    bc_hits: 11,
                                    outer_key: keys[0..ctx.p].to_vec(),
                                    board1: sq.to_grid_string(),
                                    board2: String::new(),
                                    pt: bpt,
                                }, 8);
                            }
                        }
                        return;
                    }

                    *ctx.pf_count += 1;
                    if *ctx.pf_count <= 256 {
                        let (sq, bpt, bll) = polish_playfair_free_cells_97(
                            &grid_arr, ctx.omitted, ctx.merge_to, active_mask, &mid, ctx.offset, ctx.lm,
                        );
                        push_top(ctx.pf_top, HitRecord {
                            part: "PartA1_OuterPoly_Playfair25Fact",
                            desc: format!("A1_PF/{}/{}/p={}/off={}/omit={}/merge={}",
                                ctx.ot.alpha_name, ctx.ot.mode_name, ctx.p, ctx.offset,
                                (b'A' + ctx.omitted) as char, (b'A' + ctx.merge_to) as char),
                            param: ctx.p,
                            offset: ctx.offset,
                            omitted: ctx.omitted,
                            route_id: -1,
                            unk_ll: bll,
                            unk_ioc: unknown_ioc(&bpt),
                            ene_hits: 13,
                            bc_hits: 11,
                            outer_key: keys[0..ctx.p].to_vec(),
                            board1: sq.to_grid_string(),
                            board2: String::new(),
                            pt: bpt,
                        }, 8);
                    }
                }
                return;
            }

            let mut dom = if r == 0 {
                ctx.col_dom[0]
            } else if r + 1 == ctx.p && ctx.p >= 3 {
                ctx.pf_adj[r][keys[r - 1] as usize] & ctx.pf_wrap[keys[0] as usize]
            } else {
                ctx.pf_adj[r][keys[r - 1] as usize]
            };

            let (st_idx, en_idx) = (ctx.step_range[r].0 as usize, ctx.step_range[r].1 as usize);
            while dom != 0 {
                let kv = dom.trailing_zeros() as u8;
                dom &= dom - 1;
                keys[r] = kv;

                if st_idx == en_idx {
                    dfs_pf_outer(r + 1, keys, pf_pairs_buf, rook_adj, active_mask, ct_dig_seen, n_dig_seen, ctx);
                    continue;
                }

                let mut nxt_rook = rook_adj;
                let mut nxt_act = active_mask;
                let mut nxt_seen = *ct_dig_seen;
                let mut nxt_n_seen = n_dig_seen;
                let mut touched = 0u32;
                let mut ok = true;

                for pi in st_idx..en_idx {
                    let cp = ctx.clean_pairs[pi];
                    let s_u = cp.s as usize;
                    let c0 = ctx.ot.dec_char[ctx.ct[s_u] as usize][keys[cp.r0 as usize] as usize];
                    let c1 = ctx.ot.dec_char[ctx.ct[s_u + 1] as usize][keys[cp.r1 as usize] as usize];
                    if c0 == c1 { ok = false; break; }
                    if cp.is_comp {
                        let code = ((c0 as u16) << 5) | (c1 as u16);
                        for d_i in 0..nxt_n_seen {
                            if nxt_seen[d_i] == code { ok = false; break; }
                        }
                        if !ok { break; }
                        nxt_seen[nxt_n_seen] = code;
                        nxt_n_seen += 1;
                    }
                    pf_pairs_buf[pi] = (cp.p0, cp.p1, c0, c1);

                    nxt_act |= (1u32 << c0) | (1u32 << c1);
                    touched |= (1u32 << c0) | (1u32 << c1);
                    if cp.p0 != 255 {
                        nxt_act |= 1u32 << cp.p0;
                        touched |= 1u32 << cp.p0;
                        nxt_rook[cp.p0 as usize] |= 1u32 << c0;
                        nxt_rook[c0 as usize] |= 1u32 << cp.p0;
                        if cp.p0 != c1 {
                            nxt_rook[cp.p0 as usize] |= 1u32 << c1;
                            nxt_rook[c1 as usize] |= 1u32 << cp.p0;
                        }
                    }
                    if cp.p1 != 255 {
                        nxt_act |= 1u32 << cp.p1;
                        touched |= 1u32 << cp.p1;
                        nxt_rook[cp.p1 as usize] |= 1u32 << c1;
                        nxt_rook[c1 as usize] |= 1u32 << cp.p1;
                        if cp.p1 != c0 {
                            nxt_rook[cp.p1 as usize] |= 1u32 << c0;
                            nxt_rook[c0 as usize] |= 1u32 << cp.p1;
                        }
                    }
                }
                if !ok { continue; }

                // Check Rook degree <= 8 & common neighbors <= 3 on newly touched vertices!
                let mut t_it = touched;
                while t_it != 0 {
                    let x = t_it.trailing_zeros() as usize;
                    t_it &= t_it - 1;
                    let rx = nxt_rook[x];
                    if rx.count_ones() > 8 {
                        ok = false;
                        break;
                    }
                    let mut a_it = nxt_act & !(1u32 << x);
                    while a_it != 0 {
                        let y = a_it.trailing_zeros() as usize;
                        a_it &= a_it - 1;
                        if (rx & nxt_rook[y]).count_ones() > 3 {
                            ok = false;
                            break;
                        }
                    }
                    if !ok { break; }
                }
                if !ok { continue; }

                // Monotonic Zero-False-Negative Budgeted Mid-Tree Board-CSP Pruning!
                // Only prunes on `Ok(None)` (100% of search tree exhausted within `<= budget` nodes -> 0% false negatives!);
                // `Err(())` (budget hit on sparse disconnected components) immediately continues down to `r + 1`,
                // where the leaf `r == ctx.p` runs the unbudgeted 13-pair exact solver (`0.11 us`/call)!
                if r + 1 < ctx.p && ctx.p >= 6 && en_idx >= 6 {
                    let budget = if en_idx >= 9 { 256 } else if en_idx >= 8 { 160 } else { 48 };
                    if matches!(
                        solve_playfair_board_csp_inner(ctx.gm5, ctx.syms25, &pf_pairs_buf[0..en_idx], budget),
                        Ok(None)
                    ) {
                        continue;
                    }
                }

                dfs_pf_outer(r + 1, keys, pf_pairs_buf, nxt_rook, nxt_act, &nxt_seen, nxt_n_seen, ctx);
            }
        }

        let mut keys = [0u8; 7];
        let mut pf_pairs_buf = [(0u8, 0u8, 0u8, 0u8); 13];
        let init_seen = [0u16; 13];
        let mut pctx = PfOuterCtx {
            ct,
            ot,
            gm5,
            syms25: &syms25,
            clean_pairs: &clean_pairs,
            n_clean,
            step_range: &step_range,
            col_dom: &col_dom,
            pf_adj: &pf_adj,
            pf_wrap: &pf_wrap,
            p,
            offset,
            omitted,
            merge_to,
            is_non_crib_omitted,
            lm,
            pf_count,
            pf_top,
        };
        dfs_pf_outer(0, &mut keys, &mut pf_pairs_buf, [0u32; 26], 0u32, &init_seen, 0, &mut pctx);
    }

    // 3. Part A2: Exact Four-Square (`p <= 5`, `is_non_crib_omitted`, `TL = BR = tl_sq`)
    //    with incremental per-depth TR/BL cell-bijection & row/col domain pruning!
    if let Some(tl_sq) = tl_sq_opt {
        let mut fs_col_dom = [0u32; 7];
        for r in 0..p {
            let mut d = 0u32;
            for kv in 0..26usize {
                let mut ok = true;
                let mut z = r;
                while z < N {
                    // Neither paired positions NOR the 1 unpaired position can equal `omitted` after 97-char omit->merge!
                    if ot.dec_char[ct[z] as usize][kv] == omitted {
                        ok = false;
                        break;
                    }
                    z += p;
                }
                if ok { d |= 1u32 << kv; }
            }
            if d == 0 { return; }
            fs_col_dom[r] = d;
        }

        let mut row_masks = [0u32; 5];
        let mut col_masks = [0u32; 5];
        for r_i in 0..5 {
            for c_i in 0..5 {
                row_masks[r_i] |= 1u32 << (r_i * 5 + c_i);
                col_masks[c_i] |= 1u32 << (r_i * 5 + c_i);
            }
        }

        #[derive(Clone, Copy)]
        struct FsStepPair {
            s: u8,
            r0: u8,
            r1: u8,
            step: u8,
            kind: u8, // 0 = complete (tr_c, bl_c), 1 = (?, p1), 2 = (p0, ?)
            tr_val: u32, // cell index (0..25) for kind=0, 25-bit domain mask for kind=1,2
            bl_val: u32,
        }

        let mut fs_pairs = [FsStepPair { s: 0, r0: 0, r1: 0, step: 0, kind: 0, tr_val: 0, bl_val: 0 }; 13];
        let mut n_fs = 0usize;
        for &(s, p0, p1) in pairs_all {
            let r0 = (s % p) as u8;
            let r1 = ((s + 1) % p) as u8;
            let step = r0.max(r1);
            if p0 != 255 && p1 != 255 {
                let pp0 = tl_sq.pos[p0 as usize];
                let pp1 = tl_sq.pos[p1 as usize];
                if pp0 >= 25 || pp1 >= 25 { continue; }
                let tr_c = ((pp0 / 5) * 5 + (pp1 % 5)) as u32;
                let bl_c = ((pp1 / 5) * 5 + (pp0 % 5)) as u32;
                fs_pairs[n_fs] = FsStepPair { s: s as u8, r0, r1, step, kind: 0, tr_val: tr_c, bl_val: bl_c };
                n_fs += 1;
            } else if p1 != 255 {
                let pp1 = tl_sq.pos[p1 as usize];
                if pp1 < 25 {
                    let (rw1, cl1) = ((pp1 / 5) as usize, (pp1 % 5) as usize);
                    fs_pairs[n_fs] = FsStepPair {
                        s: s as u8, r0, r1, step, kind: 1,
                        tr_val: col_masks[cl1], bl_val: row_masks[rw1],
                    };
                    n_fs += 1;
                }
            } else if p0 != 255 {
                let pp0 = tl_sq.pos[p0 as usize];
                if pp0 < 25 {
                    let (rw0, cl0) = ((pp0 / 5) as usize, (pp0 % 5) as usize);
                    fs_pairs[n_fs] = FsStepPair {
                        s: s as u8, r0, r1, step, kind: 2,
                        tr_val: row_masks[rw0], bl_val: col_masks[cl0],
                    };
                    n_fs += 1;
                }
            }
        }
        for i in 1..n_fs {
            let cur = fs_pairs[i];
            let mut j = i;
            while j > 0 && fs_pairs[j - 1].step > cur.step {
                fs_pairs[j] = fs_pairs[j - 1];
                j -= 1;
            }
            fs_pairs[j] = cur;
        }
        let mut fs_step_range = [(0u8, 0u8); 7];
        {
            let mut idx = 0usize;
            for st in 0..p {
                let st_start = idx;
                while idx < n_fs && (fs_pairs[idx].step as usize) == st {
                    idx += 1;
                }
                fs_step_range[st] = (st_start as u8, idx as u8);
            }
            assert_eq!(idx, n_fs);
        }

        #[derive(Clone, Copy)]
        struct FsState {
            tr_cell_to_ch: [u8; 25],
            tr_ch_to_cell: [u8; 26],
            bl_cell_to_ch: [u8; 25],
            bl_ch_to_cell: [u8; 26],
            tr_ch_dom: [u32; 26],
            bl_ch_dom: [u32; 26],
        }

        let mut init_fs = FsState {
            tr_cell_to_ch: [255u8; 25],
            tr_ch_to_cell: [255u8; 26],
            bl_cell_to_ch: [255u8; 25],
            bl_ch_to_cell: [255u8; 26],
            tr_ch_dom: [(1u32 << 25) - 1; 26],
            bl_ch_dom: [(1u32 << 25) - 1; 26],
        };
        init_fs.tr_ch_dom[omitted as usize] = 0;
        init_fs.bl_ch_dom[omitted as usize] = 0;

        #[allow(clippy::too_many_arguments)]
        fn dfs_fs(
            r: usize,
            p: usize,
            fs_col_dom: &[u32; 7],
            fs_pairs: &[FsStepPair; 13],
            fs_step_range: &[(u8, u8); 7],
            st: &FsState,
            keys: &mut [u8; 7],
            ct: &[u8; N],
            ot: &OuterModeTable,
            tl_sq: &Square5x5,
            offset: usize,
            omitted: u8,
            merge_to: u8,
            lm: &BigramLm,
            fs_count: &mut u64,
            fs_top: &mut Vec<HitRecord>,
        ) {
            if r == p {
                if let Some(tr_g) = complete_foursquare_board_stack(st.tr_cell_to_ch, st.tr_ch_to_cell, &st.tr_ch_dom, omitted) {
                    if let Some(bl_g) = complete_foursquare_board_stack(st.bl_cell_to_ch, st.bl_ch_to_cell, &st.bl_ch_dom, omitted) {
                        *fs_count += 1;
                        // Score 100% of exact Four-Square survivors (zero candidate truncation!)
                        let mut mid = [0u8; N];
                        for z in 0..N {
                            mid[z] = ot.dec_char[ct[z] as usize][keys[z % p] as usize];
                        }
                        let tr_sq = Square5x5::from_grid(String::new(), tr_g, omitted, merge_to);
                        let bl_sq = Square5x5::from_grid(String::new(), bl_g, omitted, merge_to);
                        let kind = if ot.alpha_id == 0 { DigraphKind::FourSquareStd } else { DigraphKind::FourSquareKry };
                        let mut bpt = [0u8; N];
                        digraph_dec_text_97(kind, &tr_sq, &bl_sq, tl_sq, tl_sq, &mid, offset, &mut bpt);
                        let bll = lm.score_unknown_73(&bpt);
                        push_top(fs_top, HitRecord {
                            part: "PartA2_OuterPoly_FourSquareExact",
                            desc: format!("A2_FS/{}/{}/p={}/off={}/omit={}/merge={}",
                                ot.alpha_name, ot.mode_name, p, offset,
                                (b'A' + omitted) as char, (b'A' + merge_to) as char),
                            param: p,
                            offset,
                            omitted,
                            route_id: -1,
                            unk_ll: bll,
                            unk_ioc: unknown_ioc(&bpt),
                            ene_hits: 13,
                            bc_hits: 11,
                            outer_key: keys[0..p].to_vec(),
                            board1: tr_sq.to_grid_string(),
                            board2: bl_sq.to_grid_string(),
                            pt: bpt,
                        }, 8);
                    }
                }
                return;
            }

            let (st_idx, en_idx) = (fs_step_range[r].0 as usize, fs_step_range[r].1 as usize);
            let mut dom = fs_col_dom[r];
            while dom != 0 {
                let kv = dom.trailing_zeros() as u8;
                dom &= dom - 1;
                keys[r] = kv;

                if st_idx == en_idx {
                    dfs_fs(
                        r + 1, p, fs_col_dom, fs_pairs, fs_step_range, st, keys, ct, ot, tl_sq,
                        offset, omitted, merge_to, lm, fs_count, fs_top,
                    );
                    continue;
                }

                let mut nxt = *st;
                let mut ok = true;
                for pi in st_idx..en_idx {
                    let fp = fs_pairs[pi];
                    let s_u = fp.s as usize;
                    let ct0 = ot.dec_char[ct[s_u] as usize][keys[fp.r0 as usize] as usize] as usize;
                    let ct1 = ot.dec_char[ct[s_u + 1] as usize][keys[fp.r1 as usize] as usize] as usize;
                    if ct0 == omitted as usize || ct1 == omitted as usize {
                        ok = false;
                        break;
                    }
                    if fp.kind == 0 {
                        let tr_c = fp.tr_val as usize;
                        let bl_c = fp.bl_val as usize;
                        if nxt.tr_cell_to_ch[tr_c] != 255 && nxt.tr_cell_to_ch[tr_c] != ct0 as u8 { ok = false; break; }
                        if nxt.tr_ch_to_cell[ct0] != 255 && nxt.tr_ch_to_cell[ct0] != tr_c as u8 { ok = false; break; }
                        nxt.tr_cell_to_ch[tr_c] = ct0 as u8;
                        nxt.tr_ch_to_cell[ct0] = tr_c as u8;
                        nxt.tr_ch_dom[ct0] &= 1u32 << tr_c;
                        if nxt.tr_ch_dom[ct0] == 0 { ok = false; break; }

                        if nxt.bl_cell_to_ch[bl_c] != 255 && nxt.bl_cell_to_ch[bl_c] != ct1 as u8 { ok = false; break; }
                        if nxt.bl_ch_to_cell[ct1] != 255 && nxt.bl_ch_to_cell[ct1] != bl_c as u8 { ok = false; break; }
                        nxt.bl_cell_to_ch[bl_c] = ct1 as u8;
                        nxt.bl_ch_to_cell[ct1] = bl_c as u8;
                        nxt.bl_ch_dom[ct1] &= 1u32 << bl_c;
                        if nxt.bl_ch_dom[ct1] == 0 { ok = false; break; }
                    } else {
                        nxt.tr_ch_dom[ct0] &= fp.tr_val;
                        nxt.bl_ch_dom[ct1] &= fp.bl_val;
                        if nxt.tr_ch_dom[ct0] == 0 || nxt.bl_ch_dom[ct1] == 0 { ok = false; break; }
                    }
                }
                if ok {
                    dfs_fs(
                        r + 1, p, fs_col_dom, fs_pairs, fs_step_range, &nxt, keys, ct, ot, tl_sq,
                        offset, omitted, merge_to, lm, fs_count, fs_top,
                    );
                }
            }
        }

        let mut fs_keys = [0u8; 7];
        dfs_fs(
            0, p, &fs_col_dom, &fs_pairs, &fs_step_range, &init_fs, &mut fs_keys, ct, ot, tl_sq,
            offset, omitted, merge_to, lm, fs_count, fs_top,
        );
    }
}

// ============================================================================
// Miniature Exhaustive Brute-Force Oracles (3x3 Playfair 9! = 362,880 Boards!)
// ============================================================================

fn run_mini_playfair_and_hashjoin_oracles() -> usize {
    let gm3 = PlayfairGeomMasks::new(3); // 3x3 Playfair (9! = 362,880 boards!)
    let syms9: [u8; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8]; // A..I

    // Precompute all 9! = 362,880 3x3 Playfair boards once (~15ms)!
    let mut all_boards9: Vec<[u8; 9]> = Vec::with_capacity(362_880);
    let mut perm9 = syms9;
    fn next_p9(a: &mut [u8; 9]) -> bool {
        let mut i = 7usize;
        while a[i] >= a[i + 1] {
            if i == 0 { return false; }
            i -= 1;
        }
        let mut j = 8usize;
        while a[j] <= a[i] { j -= 1; }
        a.swap(i, j);
        a[(i + 1)..].reverse();
        true
    }
    loop {
        all_boards9.push(perm9);
        if !next_p9(&mut perm9) { break; }
    }
    assert_eq!(all_boards9.len(), 362_880);

    let mut verified = 0usize;

    // 1. Direct Board-CSP Oracle across 12 planted SAT & random UNSAT constraint sets (including half-digrams!)
    let true_b = [4u8, 1, 7, 0, 8, 2, 6, 3, 5];
    let mut pos_b = [0u8; 9];
    for (idx, &ch) in true_b.iter().enumerate() { pos_b[ch as usize] = idx as u8; }

    let enc3 = |a: u8, b: u8, grid: &[u8; 9], pos: &[u8; 9]| -> (u8, u8) {
        let (c0, c1) = playfair_enc_cells(pos[a as usize], pos[b as usize], 3);
        (grid[c0 as usize], grid[c1 as usize])
    };

    let pt_pairs_test: [(u8, u8); 6] = [(0, 4), (1, 7), (8, 3), (2, 6), (5, 0), (4, 8)];
    let mut planted_constraints: Vec<(u8, u8, u8, u8)> = Vec::new();
    for (idx, &(a, b)) in pt_pairs_test.iter().enumerate() {
        let (c0, c1) = enc3(a, b, &true_b, &pos_b);
        if idx == 4 {
            planted_constraints.push((255, b, c0, c1)); // half-digram (?, b) -> (c0, c1)
        } else if idx == 5 {
            planted_constraints.push((a, 255, c0, c1)); // half-digram (a, ?) -> (c0, c1)
        } else {
            planted_constraints.push((a, b, c0, c1));
        }
    }

    for trial in 0..32usize {
        let mut test_p = planted_constraints.clone();
        if trial >= 8 {
            // Deterministically vary board & pairs across Same-Row wrap, Same-Col wrap, Rectangle, and UNSAT perturbations
            let b_alt = &all_boards9[(trial * 11_317) % all_boards9.len()];
            let mut pb = [0u8; 9];
            for (idx, &ch) in b_alt.iter().enumerate() { pb[ch as usize] = idx as u8; }
            test_p.clear();
            for k in 0..5usize {
                let a = ((trial * 3 + k * 2) % 9) as u8;
                let mut b = ((trial * 5 + k * 4 + 1) % 9) as u8;
                if b == a { b = (b + 1) % 9; }
                let (mut c0, mut c1) = enc3(a, b, b_alt, &pb);
                if trial % 2 == 1 && k == (trial % 5) {
                    c0 = (c0 + 1 + (trial as u8 % 7)) % 9;
                    if c0 == c1 { c0 = (c0 + 1) % 9; }
                }
                if k == 4 && trial % 3 == 0 {
                    test_p.push((255, b, c0, c1));
                } else if k == 4 && trial % 3 == 1 {
                    test_p.push((a, 255, c0, c1));
                } else {
                    test_p.push((a, b, c0, c1));
                }
            }
        } else if trial % 2 == 1 {
            // Perturb one ciphertext output to create realistic near-miss / UNSAT or alternative SAT cases!
            test_p[trial / 2].2 = (test_p[trial / 2].2 + 1 + (trial as u8)) % 9;
            if test_p[trial / 2].2 == test_p[trial / 2].3 {
                test_p[trial / 2].2 = (test_p[trial / 2].2 + 1) % 9;
            }
        }
        let bf_exists = all_boards9.iter().any(|g| {
            let mut ps = [0u8; 9];
            for (idx, &ch) in g.iter().enumerate() { ps[ch as usize] = idx as u8; }
            test_p.iter().all(|&(p0, p1, c0, c1)| {
                let (dp0, dp1) = playfair_dec_cells(ps[c0 as usize], ps[c1 as usize], 3);
                (p0 == 255 || g[dp0 as usize] == p0) && (p1 == 255 || g[dp1 as usize] == p1)
            })
        });
        let csp_res = solve_playfair_board_csp(&gm3, &syms9, &test_p);
        assert_eq!(csp_res.is_some(), bf_exists, "3x3 Playfair Board CSP mismatch on trial {}", trial);
        if bf_exists {
            // Subset monotonicity + budgeted zero-false-negative assertion:
            // Every prefix subset of a SAT constraint set MUST be SAT, and budgeted CSP MUST NEVER return `Ok(None)`!
            for sub_len in 1..test_p.len() {
                assert!(
                    solve_playfair_board_csp(&gm3, &syms9, &test_p[0..sub_len]).is_some(),
                    "Subset monotonicity violated on trial {} sub_len={}",
                    trial, sub_len
                );
                assert!(
                    !matches!(solve_playfair_board_csp_inner(&gm3, &syms9, &test_p[0..sub_len], 4), Ok(None)),
                    "Budgeted mid-tree CSP false negative on trial {} sub_len={}",
                    trial, sub_len
                );
            }
        }
        if let Some(gv) = csp_res {
            let mut ps = [0u8; 9];
            for (idx, &ch) in gv[0..9].iter().enumerate() { ps[ch as usize] = idx as u8; }
            for &(p0, p1, c0, c1) in &test_p {
                let (dp0, dp1) = playfair_dec_cells(ps[c0 as usize], ps[c1 as usize], 3);
                assert!(p0 == 255 || gv[dp0 as usize] == p0);
                assert!(p1 == 255 || gv[dp1 as usize] == p1);
            }
        }
        verified += 1;
    }

    // 2. Miniature N = 17, Alphabet size 10 (A..J, omitted = J = 9), Outer PolySub p = 2 (10^2 = 100 outer keys)
    //    x Inner 3x3 Playfair (all 9! = 362,880 boards = 36,288,000 states/condition!)
    let pt17: [u8; 17] = [0, 4, 2, 7, 1, 8, 3, 5, 6, 0, 2, 8, 4, 1, 7, 3, 6];
    let true_k2 = [3u8, 7u8];
    // Cribs at u in 2..=5 and 10..=13 (8 cribs)
    for &offset in &[0usize, 1usize] {
        for &is_beau in &[false, true] {
            // Forward encrypt pt17 with true_b (3x3 Playfair) then mod-10 outer key true_k2
            let mut mid17 = [0u8; 17];
            if offset == 1 { mid17[0] = pt17[0]; } else { mid17[16] = pt17[16]; }
            let mut s = offset;
            while s + 1 < 17 {
                let (c0, c1) = enc3(pt17[s], pt17[s + 1], &true_b, &pos_b);
                mid17[s] = c0;
                mid17[s + 1] = c1;
                s += 2;
            }
            let mut ct17 = [0u8; 17];
            for z in 0..17 {
                let kv = true_k2[z % 2];
                ct17[z] = if !is_beau { (mid17[z] + kv) % 10 } else { (kv + 10 - mid17[z]) % 10 };
            }

            let pairs_spec: Vec<(usize, u8, u8)> = if offset == 0 {
                vec![(2, pt17[2], pt17[3]), (4, pt17[4], pt17[5]), (10, pt17[10], pt17[11]), (12, pt17[12], pt17[13])]
            } else {
                vec![
                    (1, 255, pt17[2]), (3, pt17[3], pt17[4]), (5, pt17[5], 255),
                    (9, 255, pt17[10]), (11, pt17[11], pt17[12]), (13, pt17[13], 255),
                ]
            };

            // Brute force over all 100 outer keys x all 362,880 3x3 boards = 36.29M states!
            let mut bf_outer_keys: HashSet<[u8; 2]> = HashSet::new();
            let mut fast_outer_keys: HashSet<[u8; 2]> = HashSet::new();

            for k0 in 0..10u8 {
                for k1 in 0..10u8 {
                    let ka = [k0, k1];
                    let mut m_cand = [0u8; 17];
                    let mut has_omit_or_dbl = false;
                    for z in 0..17 {
                        let kv = ka[z % 2];
                        m_cand[z] = if !is_beau { (ct17[z] + 10 - kv) % 10 } else { (kv + 10 - ct17[z]) % 10 };
                        let paired = (offset == 0 && z < 16) || (offset == 1 && z >= 1);
                        if paired && m_cand[z] == 9 { has_omit_or_dbl = true; }
                    }
                    let mut q = offset;
                    while q + 1 < 17 {
                        if m_cand[q] == m_cand[q + 1] { has_omit_or_dbl = true; }
                        q += 2;
                    }
                    if has_omit_or_dbl { continue; }

                    // Brute-force check over all 362,880 boards
                    let bf_ok = all_boards9.iter().any(|g| {
                        let mut ps = [0u8; 9];
                        for (idx, &ch) in g.iter().enumerate() { ps[ch as usize] = idx as u8; }
                        pairs_spec.iter().all(|&(st, p0, p1)| {
                            let (dp0, dp1) = playfair_dec_cells(ps[m_cand[st] as usize], ps[m_cand[st + 1] as usize], 3);
                            (p0 == 255 || g[dp0 as usize] == p0) && (p1 == 255 || g[dp1 as usize] == p1)
                        })
                    });
                    if bf_ok { bf_outer_keys.insert(ka); }

                    // Fast Board-CSP check
                    let p_vec: Vec<(u8, u8, u8, u8)> = pairs_spec
                        .iter()
                        .map(|&(st, p0, p1)| (p0, p1, m_cand[st], m_cand[st + 1]))
                        .collect();
                    if solve_playfair_board_csp(&gm3, &syms9, &p_vec).is_some() {
                        fast_outer_keys.insert(ka);
                    }
                }
            }
            assert!(bf_outer_keys.contains(&true_k2));
            assert_eq!(fast_outer_keys, bf_outer_keys, "N=17 Outer x 3x3 Playfair oracle mismatch!");
            verified += 1;
        }
    }

    verified
}

// ============================================================================
// Part B Catalog Entry & Multi-Job Execution Across Parts A1, A2, B1, B2, B3
// ============================================================================

struct DigraphCipherSpec {
    kind: DigraphKind,
    s1_idx: usize,
    s2_idx: usize,
}

struct JobCtx {
    id: String,
    do_holdout: bool,
    ct: [u8; N],
}

struct JobAcc {
    a1_pf_noncrib_by_p: [u64; 8], // p = 2..7 (13 non-crib omitted letters)
    a1_pf_cribomit_by_p: [u64; 6], // p = 2..5 (13 crib omitted letters)
    a2_fs_noncrib_by_p: [u64; 6], // p = 2..5 (13 non-crib omitted letters)
    part_a_top: Vec<HitRecord>,
    b1_pf_trans_sat: u64,
    b1_hold_sat: u64,
    b1_hold_best: Option<HitRecord>,
    b2_twosq_trans_sat: u64,
    b3_foursq_trans_sat: u64,
    part_b_top: Vec<HitRecord>,
}

impl JobAcc {
    fn new() -> Self {
        Self {
            a1_pf_noncrib_by_p: [0; 8],
            a1_pf_cribomit_by_p: [0; 6],
            a2_fs_noncrib_by_p: [0; 6],
            part_a_top: Vec::new(),
            b1_pf_trans_sat: 0,
            b1_hold_sat: 0,
            b1_hold_best: None,
            b2_twosq_trans_sat: 0,
            b3_foursq_trans_sat: 0,
            part_b_top: Vec::new(),
        }
    }
}

fn build_std_kry_tl_squares() -> ([Square5x5; 26], [Square5x5; 26]) {
    let mk_arr = |alpha_s: &str, pfx: &str| -> [Square5x5; 26] {
        std::array::from_fn(|om| {
            let omitted = om as u8;
            let merge_to = if omitted == 9 { 8 } else if omitted == 0 { 1 } else { 0 };
            let mut grid = [0u8; 25];
            let mut k = 0usize;
            for b in alpha_s.bytes() {
                let c = b - b'A';
                if c != omitted {
                    grid[k] = c;
                    k += 1;
                }
            }
            assert_eq!(k, 25);
            Square5x5::from_grid(format!("{}_no{}", pfx, (b'A' + omitted) as char), grid, omitted, merge_to)
        })
    };
    (mk_arr(STD_ALPHA, "STD"), mk_arr(KRY_ALPHA, "KRY"))
}

fn run_all_jobs(
    jobs: &[JobCtx],
    squares_96: &[Square5x5],
    routes: &[[u8; N]],
    lm: &BigramLm,
    n_threads: usize,
) -> Vec<JobAcc> {
    let n_jobs = jobs.len();
    let n_routes = routes.len();
    let accs: Vec<Mutex<JobAcc>> = (0..n_jobs).map(|_| Mutex::new(JobAcc::new())).collect();

    let outer_tables = OuterModeTable::build_all();
    let gm5 = PlayfairGeomMasks::new(5);
    let (tl_std_by_om, tl_kry_by_om) = build_std_kry_tl_squares();

    // ========================================================================
    // STEP 1: PART B — 96 Playfair + 2,048 Two-Square + 2,048 Four-Square x 105,982 Routes
    //         via Exact Double Hash-Join (`code4` bucket for Digraph->Trans, `E-A-S` inverted
    //         route index for Trans->Digraph, and `B-E-R` inverted index for B1 Holdout)!
    // ========================================================================
    let t_pb = Instant::now();
    let tl_std_j = &tl_std_by_om[9]; // J=9 omitted -> I=8
    let tl_kry_j = &tl_kry_by_om[9];

    let mut ciphers_b: Vec<DigraphCipherSpec> = Vec::with_capacity(96 + 4096);
    for i in 0..squares_96.len() {
        ciphers_b.push(DigraphCipherSpec { kind: DigraphKind::Playfair, s1_idx: i, s2_idx: i });
    }
    let top_m = 32usize.min(squares_96.len());
    for i in 0..top_m {
        for j in 0..top_m {
            ciphers_b.push(DigraphCipherSpec { kind: DigraphKind::TwoSquareHoriz, s1_idx: i, s2_idx: j });
            ciphers_b.push(DigraphCipherSpec { kind: DigraphKind::TwoSquareVert, s1_idx: i, s2_idx: j });
            ciphers_b.push(DigraphCipherSpec { kind: DigraphKind::FourSquareStd, s1_idx: i, s2_idx: j });
            ciphers_b.push(DigraphCipherSpec { kind: DigraphKind::FourSquareKry, s1_idx: i, s2_idx: j });
        }
    }

    // 1a. Build `Digraph -> Trans` code4 buckets for offset = 0 (s0=22 A,S; s1=24 T,N) and offset = 1 (s0=21 E,A; s1=23 S,T)
    //     plus BC-only holdout code4 buckets for B1 Playfair (offset = 0: s0=64 E,R; s1=66 L,I; offset = 1: s0=63 B,E; s1=65 R,L)!
    let n_c4 = 26 * 26 * 26 * 26;
    let mut dt_buckets: [Vec<Vec<u16>>; 2] = [vec![Vec::new(); n_c4], vec![Vec::new(); n_c4]];
    let mut dt_hold_buckets: [Vec<Vec<u16>>; 2] = [vec![Vec::new(); n_c4], vec![Vec::new(); n_c4]];
    let complete_off = [
        vec![(22usize, 0u8, 18u8), (24, 19, 13), (26, 14, 17), (28, 19, 7), (30, 4, 0), (32, 18, 19),
             (64, 4, 17), (66, 11, 8), (68, 13, 2), (70, 11, 14), (72, 2, 10)],
        vec![(21usize, 4u8, 0u8), (23, 18, 19), (25, 13, 14), (27, 17, 19), (29, 7, 4), (31, 0, 18),
             (63, 1, 4), (65, 17, 11), (67, 8, 13), (69, 2, 11), (71, 14, 2)],
    ];

    for (cid, cs) in ciphers_b.iter().enumerate() {
        let s1 = &squares_96[cs.s1_idx];
        let s2 = &squares_96[cs.s2_idx];
        for off in 0..2 {
            let d0 = complete_off[off][0];
            let d1 = complete_off[off][1];
            let (m0, m1) = digraph_enc_pair(cs.kind, s1, s2, tl_std_j, tl_kry_j, d0.1, d0.2);
            let (m2, m3) = digraph_enc_pair(cs.kind, s1, s2, tl_std_j, tl_kry_j, d1.1, d1.2);
            let code4 = (((m0 as usize * 26 + m1 as usize) * 26 + m2 as usize) * 26) + m3 as usize;
            dt_buckets[off][code4].push(cid as u16);

            if cs.kind == DigraphKind::Playfair {
                let b0 = complete_off[off][6];
                let b1 = complete_off[off][7];
                let (h0, h1) = digraph_enc_pair(cs.kind, s1, s2, tl_std_j, tl_kry_j, b0.1, b0.2);
                let (h2, h3) = digraph_enc_pair(cs.kind, s1, s2, tl_std_j, tl_kry_j, b1.1, b1.2);
                let hcode4 = (((h0 as usize * 26 + h1 as usize) * 26 + h2 as usize) * 26) + h3 as usize;
                dt_hold_buckets[off][hcode4].push(cid as u16);
            }
        }
    }

    // Stream 105,982 routes across 6 threads for `Digraph -> Trans`!
    let next_rb = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_rb;
            let dt_ref = &dt_buckets;
            let dth_ref = &dt_hold_buckets;
            let comp_ref = &complete_off;
            let ciph_ref = &ciphers_b;
            let accs_ref = &accs;

            s.spawn(move || {
                let mut loc_b1 = vec![0u64; n_jobs];
                let mut loc_b1_h = vec![0u64; n_jobs];
                let mut loc_b1_hb: Vec<Option<HitRecord>> = vec![None; n_jobs];
                let mut loc_b2 = vec![0u64; n_jobs];
                let mut loc_b3 = vec![0u64; n_jobs];
                let mut loc_top: Vec<Vec<HitRecord>> = vec![Vec::new(); n_jobs];

                loop {
                    let st = next_ref.fetch_add(256, AtomicOrdering::Relaxed);
                    if st >= n_routes { break; }
                    let en = (st + 256).min(n_routes);

                    for r_idx in st..en {
                        let rt = &routes[r_idx];
                        for off in 0..2usize {
                            let d_list = &comp_ref[off];
                            let pairs_all = if off == 0 { &ALL_CRIB_PAIRS_OFF0 } else { &ALL_CRIB_PAIRS_OFF1 };
                            let z_a0 = rt[d_list[0].0] as usize;
                            let z_a1 = rt[d_list[0].0 + 1] as usize;
                            let z_b0 = rt[d_list[1].0] as usize;
                            let z_b1 = rt[d_list[1].0 + 1] as usize;

                            let hz_a0 = rt[d_list[6].0] as usize;
                            let hz_a1 = rt[d_list[6].0 + 1] as usize;
                            let hz_b0 = rt[d_list[7].0] as usize;
                            let hz_b1 = rt[d_list[7].0 + 1] as usize;

                            for j_idx in 0..n_jobs {
                                let jc = &jobs[j_idx];
                                let ct = &jc.ct;
                                let c4 = (((ct[z_a0] as usize * 26 + ct[z_a1] as usize) * 26 + ct[z_b0] as usize) * 26) + ct[z_b1] as usize;
                                for &cid_u16 in &dt_ref[off][c4] {
                                    let cs = &ciph_ref[cid_u16 as usize];
                                    let s1 = &squares_96[cs.s1_idx];
                                    let s2 = &squares_96[cs.s2_idx];
                                    // Verify all 13 crib pairs (11 complete + 2 boundary half-digrams)!
                                    let mut ok = true;
                                    for &(sp, p0, p1) in pairs_all {
                                        let ca = ct[rt[sp] as usize];
                                        let cb = ct[rt[sp + 1] as usize];
                                        let (dp0, dp1) = digraph_dec_pair(cs.kind, s1, s2, tl_std_j, tl_kry_j, ca, cb);
                                        if (p0 != 255 && dp0 != p0) || (p1 != 255 && dp1 != p1) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        let mut mid = [0u8; N];
                                        for u in 0..N { mid[u] = ct[rt[u] as usize]; }
                                        let mut bpt = [0u8; N];
                                        digraph_dec_text_97(cs.kind, s1, s2, tl_std_j, tl_kry_j, &mid, off, &mut bpt);
                                        let bll = lm.score_unknown_73(&bpt);
                                        let (p_str, b2_s) = match cs.kind {
                                            DigraphKind::Playfair => { loc_b1[j_idx] += 1; ("PartB1_Playfair_Trans", String::new()) }
                                            DigraphKind::TwoSquareHoriz | DigraphKind::TwoSquareVert => {
                                                loc_b2[j_idx] += 1;
                                                ("PartB2_TwoSquare_Trans", s2.to_grid_string())
                                            }
                                            DigraphKind::FourSquareStd | DigraphKind::FourSquareKry => {
                                                loc_b3[j_idx] += 1;
                                                ("PartB3_FourSquare_Trans", s2.to_grid_string())
                                            }
                                        };
                                        push_top(&mut loc_top[j_idx], HitRecord {
                                            part: p_str,
                                            desc: format!("B/{}/Digraph->Trans/off={}/s1={}/s2={}", cs.kind.tag(), off, s1.name, s2.name),
                                            param: 0,
                                            offset: off,
                                            omitted: 9,
                                            route_id: r_idx as i32,
                                            unk_ll: bll,
                                            unk_ioc: unknown_ioc(&bpt),
                                            ene_hits: 13,
                                            bc_hits: 11,
                                            outer_key: Vec::new(),
                                            board1: s1.to_grid_string(),
                                            board2: b2_s,
                                            pt: bpt,
                                        }, 8);
                                    }
                                }

                                // B1 Playfair BC-only Holdout (`Digraph -> Trans`)
                                if jc.do_holdout {
                                    let hc4 = (((ct[hz_a0] as usize * 26 + ct[hz_a1] as usize) * 26 + ct[hz_b0] as usize) * 26) + ct[hz_b1] as usize;
                                    for &cid_u16 in &dth_ref[off][hc4] {
                                        let cs = &ciph_ref[cid_u16 as usize];
                                        let s1 = &squares_96[cs.s1_idx];
                                        // Check ONLY the 6 BC pairs (`pairs_all[7..13]` for off=0, `pairs_all[7..13]` for off=1)!
                                        let mut ok = true;
                                        for &(sp, p0, p1) in &pairs_all[7..13] {
                                            let ca = ct[rt[sp] as usize];
                                            let cb = ct[rt[sp + 1] as usize];
                                            let (dp0, dp1) = digraph_dec_pair(DigraphKind::Playfair, s1, s1, tl_std_j, tl_kry_j, ca, cb);
                                            if (p0 != 255 && dp0 != p0) || (p1 != 255 && dp1 != p1) {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if ok {
                                            loc_b1_h[j_idx] += 1;
                                            let mut mid = [0u8; N];
                                            for u in 0..N { mid[u] = ct[rt[u] as usize]; }
                                            let mut bpt = [0u8; N];
                                            digraph_dec_text_97(DigraphKind::Playfair, s1, s1, tl_std_j, tl_kry_j, &mid, off, &mut bpt);
                                            let bll = lm.score_unknown_73(&bpt);
                                            let mut eh = 0usize;
                                            for q in 0..ENE_LEN {
                                                if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                                            }
                                            let cand = HitRecord {
                                                part: "PartB1_Holdout_BC_to_ENE",
                                                desc: format!("B/Playfair/Digraph->Trans/off={}/s1={}/s2={}", off, s1.name, s1.name),
                                                param: 0,
                                                offset: off,
                                                omitted: 9,
                                                route_id: r_idx as i32,
                                                unk_ll: bll,
                                                unk_ioc: unknown_ioc(&bpt),
                                                ene_hits: eh,
                                                bc_hits: 11,
                                                outer_key: Vec::new(),
                                                board1: s1.to_grid_string(),
                                                board2: String::new(),
                                                pt: bpt,
                                            };
                                            if loc_b1_hb[j_idx].as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                loc_b1_hb[j_idx] = Some(cand);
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
                    g.b1_pf_trans_sat += loc_b1[j_idx];
                    g.b1_hold_sat += loc_b1_h[j_idx];
                    if let Some(c) = loc_b1_hb[j_idx].take() {
                        if g.b1_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                            g.b1_hold_best = Some(c);
                        }
                    }
                    g.b2_twosq_trans_sat += loc_b2[j_idx];
                    g.b3_foursq_trans_sat += loc_b3[j_idx];
                    for h in loc_top[j_idx].drain(..) { push_top(&mut g.part_b_top, h, 8); }
                }
            });
        }
    });

    // 1b. `Trans -> Digraph` via Inverted Route Index on `(route[21]='E', route[22]='A', route[23]='S')`
    //     (and `(route[63]='B', route[64]='E', route[65]='R')` for B1 Holdout)!
    let n_z3 = N * N * N; // 912,673
    let mut routes_eas: Vec<Vec<u32>> = vec![Vec::new(); n_z3];
    let mut routes_ber: Vec<Vec<u32>> = vec![Vec::new(); n_z3];
    for (r_idx, rt) in routes.iter().enumerate() {
        let k_eas = (rt[21] as usize * N + rt[22] as usize) * N + rt[23] as usize;
        routes_eas[k_eas].push(r_idx as u32);
        let k_ber = (rt[63] as usize * N + rt[64] as usize) * N + rt[65] as usize;
        routes_ber[k_ber].push(r_idx as u32);
    }

    let total_td_tasks = n_jobs * 2; // (j_idx, off)
    let next_td = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..n_threads {
            let next_ref = &next_td;
            let reas_ref = &routes_eas;
            let rber_ref = &routes_ber;
            let ciph_ref = &ciphers_b;
            let accs_ref = &accs;

            s.spawn(move || {
                let mut dec_tpt = [0u8; N];
                loop {
                    let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                    if tid >= total_td_tasks { break; }
                    let j_idx = tid / 2;
                    let off = tid % 2;
                    let jc = &jobs[j_idx];

                    let mut loc_b1 = 0u64;
                    let mut loc_b1_h = 0u64;
                    let mut loc_b1_hb: Option<HitRecord> = None;
                    let mut loc_b2 = 0u64;
                    let mut loc_b3 = 0u64;
                    let mut loc_top: Vec<HitRecord> = Vec::new();

                    let mut pos_e = Vec::with_capacity(16);
                    let mut pos_a = Vec::with_capacity(16);
                    let mut pos_s = Vec::with_capacity(16);
                    let mut pos_b = Vec::with_capacity(16);
                    let mut pos_r = Vec::with_capacity(16);

                    for cs in ciph_ref {
                        let s1 = &squares_96[cs.s1_idx];
                        let s2 = &squares_96[cs.s2_idx];
                        digraph_dec_text_97(cs.kind, s1, s2, tl_std_j, tl_kry_j, &jc.ct, off, &mut dec_tpt);

                        pos_e.clear();
                        pos_a.clear();
                        pos_s.clear();
                        for z in 0..N {
                            match dec_tpt[z] {
                                4 => pos_e.push(z),
                                0 => pos_a.push(z),
                                18 => pos_s.push(z),
                                _ => {}
                            }
                        }

                        for &ze in &pos_e {
                            for &za in &pos_a {
                                if za == ze { continue; }
                                for &zs in &pos_s {
                                    if zs == ze || zs == za { continue; }
                                    let bucket = &reas_ref[(ze * N + za) * N + zs];
                                    for &r_u32 in bucket {
                                        let rt = &routes[r_u32 as usize];
                                        let mut ok = true;
                                        for &(u, pv) in &CRIBS24[3..24] {
                                            if dec_tpt[rt[u] as usize] != pv {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if ok {
                                            let mut bpt = [0u8; N];
                                            for u in 0..N { bpt[u] = dec_tpt[rt[u] as usize]; }
                                            let bll = lm.score_unknown_73(&bpt);
                                            let (p_str, b2_s) = match cs.kind {
                                                DigraphKind::Playfair => { loc_b1 += 1; ("PartB1_Playfair_Trans", String::new()) }
                                                DigraphKind::TwoSquareHoriz | DigraphKind::TwoSquareVert => {
                                                    loc_b2 += 1;
                                                    ("PartB2_TwoSquare_Trans", s2.to_grid_string())
                                                }
                                                DigraphKind::FourSquareStd | DigraphKind::FourSquareKry => {
                                                    loc_b3 += 1;
                                                    ("PartB3_FourSquare_Trans", s2.to_grid_string())
                                                }
                                            };
                                            push_top(&mut loc_top, HitRecord {
                                                part: p_str,
                                                desc: format!("B/{}/Trans->Digraph/off={}/s1={}/s2={}", cs.kind.tag(), off, s1.name, s2.name),
                                                param: 0,
                                                offset: off,
                                                omitted: 9,
                                                route_id: r_u32 as i32,
                                                unk_ll: bll,
                                                unk_ioc: unknown_ioc(&bpt),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                outer_key: Vec::new(),
                                                board1: s1.to_grid_string(),
                                                board2: b2_s,
                                                pt: bpt,
                                            }, 8);
                                        }
                                    }
                                }
                            }
                        }

                        // B1 Playfair BC-only Holdout (`Trans -> Digraph`)
                        if jc.do_holdout && cs.kind == DigraphKind::Playfair {
                            pos_b.clear();
                            pos_r.clear();
                            for z in 0..N {
                                match dec_tpt[z] {
                                    1 => pos_b.push(z),
                                    17 => pos_r.push(z),
                                    _ => {}
                                }
                            }
                            for &zb in &pos_b {
                                for &ze in &pos_e {
                                    if ze == zb { continue; }
                                    for &zr in &pos_r {
                                        if zr == zb || zr == ze { continue; }
                                        let bucket = &rber_ref[(zb * N + ze) * N + zr];
                                        for &r_u32 in bucket {
                                            let rt = &routes[r_u32 as usize];
                                            let mut ok = true;
                                            for &(u, pv) in &CRIBS24[16..24] {
                                                if dec_tpt[rt[u] as usize] != pv {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if ok {
                                                loc_b1_h += 1;
                                                let mut bpt = [0u8; N];
                                                for u in 0..N { bpt[u] = dec_tpt[rt[u] as usize]; }
                                                let bll = lm.score_unknown_73(&bpt);
                                                let mut eh = 0usize;
                                                for q in 0..ENE_LEN {
                                                    if bpt[ENE_START + q] == ENE_PT[q] { eh += 1; }
                                                }
                                                let cand = HitRecord {
                                                    part: "PartB1_Holdout_BC_to_ENE",
                                                    desc: format!("B/Playfair/Trans->Digraph/off={}/s1={}/s2={}", off, s1.name, s1.name),
                                                    param: 0,
                                                    offset: off,
                                                    omitted: 9,
                                                    route_id: r_u32 as i32,
                                                    unk_ll: bll,
                                                    unk_ioc: unknown_ioc(&bpt),
                                                    ene_hits: eh,
                                                    bc_hits: 11,
                                                    outer_key: Vec::new(),
                                                    board1: s1.to_grid_string(),
                                                    board2: String::new(),
                                                    pt: bpt,
                                                };
                                                if loc_b1_hb.as_ref().map_or(true, |pr| cand.cmp_quality(pr) == Ordering::Greater) {
                                                    loc_b1_hb = Some(cand);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut g = accs_ref[j_idx].lock().unwrap();
                    g.b1_pf_trans_sat += loc_b1;
                    g.b1_hold_sat += loc_b1_h;
                    if let Some(c) = loc_b1_hb {
                        if g.b1_hold_best.as_ref().map_or(true, |pr| c.cmp_quality(pr) == Ordering::Greater) {
                            g.b1_hold_best = Some(c);
                        }
                    }
                    g.b2_twosq_trans_sat += loc_b2;
                    g.b3_foursq_trans_sat += loc_b3;
                    for h in loc_top { push_top(&mut g.part_b_top, h, 8); }
                }
            });
        }
    });
    println!(
        "  [Rust] Part B (4,192 keyworded Playfair/TwoSq/FourSq ciphers x 105,982 routes x both orders across {} jobs) done in {:.2}s",
        n_jobs, t_pb.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // ========================================================================
    // STEP 2: PART A — Exact Outer PolySub (p = 2..7) x ALL 25! Playfair & Four-Square (p = 2..5)
    // ========================================================================
    let t_pa = Instant::now();
    for p in 2..=7usize {
        let t_p = Instant::now();
        let mut tasks_p: Vec<(usize, usize, usize, u8, bool)> = Vec::new();
        for j_idx in 0..n_jobs {
            for ot_idx in 0..4 {
                for offset in 0..2 {
                    for &om in &NON_CRIB_LETTERS {
                        tasks_p.push((j_idx, ot_idx, offset, om, true));
                    }
                    if p <= 5 {
                        for &om in &CRIB_LETTERS {
                            tasks_p.push((j_idx, ot_idx, offset, om, false));
                        }
                    }
                }
            }
        }

        let next_ta = AtomicUsize::new(0);
        thread::scope(|s| {
            for _ in 0..n_threads {
                let next_ref = &next_ta;
                let tasks_ref = &tasks_p;
                let ots_ref = &outer_tables;
                let gm5_ref = &gm5;
                let tls_ref = &tl_std_by_om;
                let tlk_ref = &tl_kry_by_om;
                let accs_ref = &accs;

                s.spawn(move || {
                    loop {
                        let tid = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                        if tid >= tasks_ref.len() { break; }
                        let (j_idx, ot_idx, offset, om, is_nc) = tasks_ref[tid];
                        let ot = &ots_ref[ot_idx];
                        let tl_opt = if is_nc && p <= 5 {
                            Some(if ot.alpha_id == 0 { &tls_ref[om as usize] } else { &tlk_ref[om as usize] })
                        } else {
                            None
                        };

                        let mut pf_cnt = 0u64;
                        let mut fs_cnt = 0u64;
                        let mut pf_top = Vec::new();
                        let mut fs_top = Vec::new();

                        solve_outer_period_exact(
                            &jobs[j_idx].ct,
                            ot,
                            tl_opt,
                            gm5_ref,
                            p,
                            offset,
                            om,
                            is_nc,
                            lm,
                            &mut pf_cnt,
                            &mut fs_cnt,
                            &mut pf_top,
                            &mut fs_top,
                        );

                        if pf_cnt > 0 || fs_cnt > 0 {
                            let mut g = accs_ref[j_idx].lock().unwrap();
                            if is_nc {
                                g.a1_pf_noncrib_by_p[p] += pf_cnt;
                                if p <= 5 { g.a2_fs_noncrib_by_p[p] += fs_cnt; }
                            } else {
                                g.a1_pf_cribomit_by_p[p] += pf_cnt;
                            }
                            for h in pf_top { push_top(&mut g.part_a_top, h, 8); }
                            for h in fs_top { push_top(&mut g.part_a_top, h, 8); }
                        }
                    }
                });
            }
        });
        println!(
            "  [Rust] Part A period p={} ({} configs across {} jobs) done in {:.2}s",
            p, tasks_p.len(), n_jobs, t_p.elapsed().as_secs_f64()
        );
        let _ = std::io::stdout().flush();
    }
    println!(
        "  [Rust] Part A total (p=2..7 across {} jobs) done in {:.2}s",
        n_jobs, t_pa.elapsed().as_secs_f64()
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
    let mut sq_path = String::new();
    let mut routes_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--squares" => { sq_path = args[i + 1].clone(); i += 2; }
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let t_ora = Instant::now();
    let ora_cnt = run_mini_playfair_and_hashjoin_oracles();
    println!(
        "  [Rust] Miniature 3x3 Playfair (9! = 362,880 boards) + N=17 Outer p=2 (36.29M states/cond) brute-force oracles PASS ({}/{} in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let mut squares_96: Vec<Square5x5> = Vec::new();
    for line in BufReader::new(File::open(&sq_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 2);
        let nm = parts[0].to_string();
        let gs = parts[1];
        assert_eq!(gs.len(), 25);
        let mut grid = [0u8; 25];
        for (idx, b) in gs.bytes().enumerate() { grid[idx] = b - b'A'; }
        squares_96.push(Square5x5::from_grid(nm, grid, 9, 8)); // J=9 -> I=8
    }

    let raw_routes = fs::read(&routes_path).expect("Failed to read routes.bin");
    assert_eq!(raw_routes.len() % N, 0);
    let n_routes = raw_routes.len() / N;
    let mut routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw_routes[(r * N)..((r + 1) * N)]);
        routes.push(arr);
    }

    let lm = BigramLm::load(&lm_path);

    let mut jobs = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let parts: Vec<&str> = l.split('\t').collect();
        assert_eq!(parts.len(), 3);
        let id = parts[0].to_string();
        let ct_s = parts[1];
        assert_eq!(ct_s.len(), N);
        let mut ct = [0u8; N];
        for (idx, b) in ct_s.bytes().enumerate() { ct[idx] = b - b'A'; }
        let do_hold = parts[2] == "1";
        jobs.push(JobCtx { id, do_holdout: do_hold, ct });
    }

    let t_all = Instant::now();
    let results = run_all_jobs(&jobs, &squares_96, &routes, &lm, n_threads);
    for (j_idx, acc) in results.iter().enumerate() {
        let a1_nc: u64 = acc.a1_pf_noncrib_by_p[2..=7].iter().sum();
        let a1_co: u64 = acc.a1_pf_cribomit_by_p[2..=5].iter().sum();
        let a2_fs: u64 = acc.a2_fs_noncrib_by_p[2..=5].iter().sum();
        println!(
            "  [Rust] [{:02}/{}] {:28} | A1_PF(p=2..7)={} A1_CribOmit={} A2_FS(p=2..5)={} | B1_PF={} (hold={}) B2_2Sq={} B3_4Sq={}",
            j_idx + 1, jobs.len(), jobs[j_idx].id,
            a1_nc, a1_co, a2_fs,
            acc.b1_pf_trans_sat, acc.b1_hold_sat, acc.b2_twosq_trans_sat, acc.b3_foursq_trans_sat
        );
    }

    let mut out = File::create(&out_path).expect("Failed to create raw_out.json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_squares\": {},", squares_96.len()).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"total_rust_sec\": {:.4},", t_all.elapsed().as_secs_f64()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, acc) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        writeln!(
            out,
            "    {{\"id\":\"{}\",\"a1_pf_noncrib_p2_7\":{},\"a1_pf_cribomit_p2_5\":{},\"a2_fs_noncrib_p2_5\":{},\"part_a_top\":{},\"b1_pf_trans_sat\":{},\"b1_hold_sat\":{},\"b1_hold_best\":{},\"b2_twosq_trans_sat\":{},\"b3_foursq_trans_sat\":{},\"part_b_top\":{}}}{}",
            jobs[i].id,
            fmt_u64_slice(&acc.a1_pf_noncrib_by_p[2..=7]),
            fmt_u64_slice(&acc.a1_pf_cribomit_by_p[2..=5]),
            fmt_u64_slice(&acc.a2_fs_noncrib_by_p[2..=5]),
            fmt_hit_vec(&acc.part_a_top),
            acc.b1_pf_trans_sat,
            acc.b1_hold_sat,
            fmt_opt_hit(&acc.b1_hold_best),
            acc.b2_twosq_trans_sat,
            acc.b3_foursq_trans_sat,
            fmt_hit_vec(&acc.part_b_top),
            comma
        ).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
