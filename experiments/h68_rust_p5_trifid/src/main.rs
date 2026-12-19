use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const NUM_THREADS: usize = 16;

const K4_CT_STR: &str =
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA_STR: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRYPTOS_ALPHA_STR: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

// 24 official K4 cribs: (0-indexed pos, plaintext char 0..25)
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

const MODE_NAMES: [&str; 4] = ["STD-Vig", "STD-Beau", "KRY-Vig", "KRY-Beau"];

const TRIFID_PERIODS: [usize; 7] = [5, 7, 8, 9, 10, 11, 97];
const BIFID_PERIODS: [usize; 6] = [5, 7, 8, 9, 10, 97];

const INIT_81: [u8; 81] = {
    let mut a = [0u8; 81];
    let mut i = 0;
    while i < 81 {
        a[i] = i as u8;
        i += 1;
    }
    a
};

const INIT_26: [u8; 26] = {
    let mut a = [0u8; 26];
    let mut i = 0;
    while i < 26 {
        a[i] = i as u8;
        i += 1;
    }
    a
};

fn str_to_ids(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b - b'A').collect()
}

struct OuterTables {
    // dec_lut[mode4][ct_char][key_idx] -> mid_char
    // 0: STD-Vig, 1: STD-Beau, 2: KRY-Vig, 3: KRY-Beau
    dec_lut: [[[u8; 26]; 26]; 4],
    alpha_chars: [[u8; 26]; 2],
}

impl OuterTables {
    fn new() -> Self {
        let std_a = str_to_ids(STD_ALPHA_STR);
        let kry_a = str_to_ids(KRYPTOS_ALPHA_STR);
        let alphas = [&std_a, &kry_a];
        let mut dec_lut = [[[0u8; 26]; 26]; 4];
        let mut alpha_chars = [[0u8; 26]; 2];

        for a_id in 0..2 {
            let alpha = alphas[a_id];
            let mut inv = [0usize; 26];
            for i in 0..26 {
                alpha_chars[a_id][i] = alpha[i];
                inv[alpha[i] as usize] = i;
            }
            for c in 0..26 {
                let ci = inv[c];
                for k in 0..26 {
                    // Vig decrypt: (ci - k) mod 26
                    dec_lut[a_id * 2 + 0][c][k] = alpha[(ci + 26 - k) % 26];
                    // Beau decrypt: (k - ci) mod 26
                    dec_lut[a_id * 2 + 1][c][k] = alpha[(k + 26 - ci) % 26];
                }
            }
        }
        Self {
            dec_lut,
            alpha_chars,
        }
    }

    fn key_to_string(&self, mode4: usize, key: &[u8; 5]) -> String {
        let a_id = mode4 / 2;
        key.iter()
            .map(|&k| (self.alpha_chars[a_id][k as usize] + b'A') as char)
            .collect()
    }
}

// Precomputed per-position lookup tables for a fixed ciphertext & mode4:
// pos_lut[k][pos] = dec_lut[mode4][ct[pos]][k]
// pos_lut3[k][pos] = pos_lut[k][pos] * 3
struct PrecompMode {
    // For each residue r in 0..5, we store the values for positions r, r+5, r+10, ...
    // Max 20 positions per residue (r=0: 20, r=1: 20, r=2: 19, r=3: 19, r=4: 19)
    res_val: [[[u8; 20]; 26]; 5],
    res_val3: [[[u8; 20]; 26]; 5],
}

impl PrecompMode {
    fn new(ct: &[u8; N], lut: &[[u8; 26]; 26]) -> Self {
        let mut res_val = [[[0u8; 20]; 26]; 5];
        let mut res_val3 = [[[0u8; 20]; 26]; 5];
        for r in 0..5 {
            for k in 0..26 {
                let mut idx = 0;
                let mut pos = r;
                while pos < N {
                    let v = lut[ct[pos] as usize][k];
                    res_val[r][k][idx] = v;
                    res_val3[r][k][idx] = v * 3;
                    pos += 5;
                    idx += 1;
                }
            }
        }
        Self { res_val, res_val3 }
    }
}

#[inline(always)]
fn apply_res_20(
    mid: &mut [u8; N],
    mid3: &mut [u8; N],
    vals: &[u8; 20],
    vals3: &[u8; 20],
    r: usize,
) {
    unsafe {
        for idx in 0..20 {
            let pos = r + idx * 5;
            *mid.get_unchecked_mut(pos) = *vals.get_unchecked(idx);
            *mid3.get_unchecked_mut(pos) = *vals3.get_unchecked(idx);
        }
    }
}

#[inline(always)]
fn apply_res_19(
    mid: &mut [u8; N],
    mid3: &mut [u8; N],
    vals: &[u8; 20],
    vals3: &[u8; 20],
    r: usize,
) {
    unsafe {
        for idx in 0..19 {
            let pos = r + idx * 5;
            *mid.get_unchecked_mut(pos) = *vals.get_unchecked(idx);
            *mid3.get_unchecked_mut(pos) = *vals3.get_unchecked(idx);
        }
    }
}

#[inline(always)]
fn peel_outer_p5(ct: &[u8; N], lut: &[[u8; 26]; 26], key: &[u8; 5], mid: &mut [u8; N]) {
    for i in 0..N {
        mid[i] = lut[ct[i] as usize][key[i % 5] as usize];
    }
}

// =============================================================================
// PART A: 27-Char Trifid Exact Union-Find Solver (over ALL 27! cubes)
// =============================================================================
#[derive(Clone, Copy)]
struct TrifidEntry {
    tb: u8, // target_ch * 3
    c0: u8,
    d0: u8,
    c1: u8,
    d1: u8,
    c2: u8,
    d2: u8,
}

struct TrifidSched {
    period: usize,
    entries: [TrifidEntry; 24],
}

fn build_trifid_sched(period: usize) -> TrifidSched {
    let mut entries = [TrifidEntry {
        tb: 0,
        c0: 0,
        d0: 0,
        c1: 0,
        d1: 0,
        c2: 0,
        d2: 0,
    }; 24];
    for (idx, &(pos, target_ch)) in CRIBS.iter().enumerate() {
        let start = (pos / period) * period;
        let m = period.min(N - start);
        let i = pos - start;
        let t0 = i;
        let t1 = m + i;
        let t2 = 2 * m + i;
        entries[idx] = TrifidEntry {
            tb: target_ch * 3,
            c0: (start + t0 / 3) as u8,
            d0: (t0 % 3) as u8,
            c1: (start + t1 / 3) as u8,
            d1: (t1 % 3) as u8,
            c2: (start + t2 / 3) as u8,
            d2: (t2 % 3) as u8,
        };
    }
    TrifidSched { period, entries }
}

// Return codes for Trifid check:
// 0 = OK (Stage 1 UF survivor)
// 1 = dim_cap > 9
// 2 = pair_cap > 3
// 3 = bijection_collision
#[inline(always)]
fn find81(parent: &mut [u8; 81], mut x: u8) -> u8 {
    unsafe {
        let mut p = *parent.get_unchecked(x as usize);
        while p != x {
            let gp = *parent.get_unchecked(p as usize);
            *parent.get_unchecked_mut(x as usize) = gp;
            x = gp;
            p = *parent.get_unchecked(x as usize);
        }
    }
    x
}

#[inline(always)]
fn check_trifid_exact(mid3: &[u8; N], sched: &TrifidSched) -> u8 {
    let mut parent = INIT_81;

    for e in &sched.entries {
        unsafe {
            let m0 = *mid3.get_unchecked(e.c0 as usize) + e.d0;
            let ra = find81(&mut parent, m0);
            let rb = find81(&mut parent, e.tb);
            if ra != rb {
                *parent.get_unchecked_mut(ra as usize) = rb;
            }

            let m1 = *mid3.get_unchecked(e.c1 as usize) + e.d1;
            let ra = find81(&mut parent, m1);
            let rb = find81(&mut parent, e.tb + 1);
            if ra != rb {
                *parent.get_unchecked_mut(ra as usize) = rb;
            }

            let m2 = *mid3.get_unchecked(e.c2 as usize) + e.d2;
            let ra = find81(&mut parent, m2);
            let rb = find81(&mut parent, e.tb + 2);
            if ra != rb {
                *parent.get_unchecked_mut(ra as usize) = rb;
            }
        }
    }

    // 1. Collect roots for 26 A-Z letters & check single-dimension capacity <= 9
    let mut rl = [0u8; 26];
    let mut rr = [0u8; 26];
    let mut rc = [0u8; 26];
    let mut l_cnt = [0u8; 81];
    let mut r_cnt = [0u8; 81];
    let mut c_cnt = [0u8; 81];

    for ch in 0..26 {
        let base = (ch * 3) as u8;
        let a = find81(&mut parent, base);
        let b = find81(&mut parent, base + 1);
        let c = find81(&mut parent, base + 2);
        rl[ch] = a;
        rr[ch] = b;
        rc[ch] = c;
        unsafe {
            let nl = l_cnt.get_unchecked_mut(a as usize);
            *nl += 1;
            if *nl > 9 {
                return 1;
            }
            let nr = r_cnt.get_unchecked_mut(b as usize);
            *nr += 1;
            if *nr > 9 {
                return 1;
            }
            let nc = c_cnt.get_unchecked_mut(c as usize);
            *nc += 1;
            if *nc > 9 {
                return 1;
            }
        }
    }

    // 2. Check bijection (unique (rl, rr, rc)) and 2D pair capacity <= 3
    for i in 0..26 {
        let a = rl[i];
        let b = rr[i];
        let c = rc[i];
        let la = unsafe { *l_cnt.get_unchecked(a as usize) };
        let rb = unsafe { *r_cnt.get_unchecked(b as usize) };
        let cc = unsafe { *c_cnt.get_unchecked(c as usize) };
        if la == 1 && rb == 1 && cc == 1 {
            continue;
        }
        let mut same_lr = 0u8;
        let mut same_lc = 0u8;
        let mut same_rc = 0u8;
        for j in (i + 1)..26 {
            let eq_l = rl[j] == a;
            let eq_r = rr[j] == b;
            let eq_c = rc[j] == c;
            if eq_l && eq_r {
                if eq_c {
                    return 3; // bijection collision
                }
                same_lr += 1;
                if same_lr >= 3 {
                    return 2; // pair_cap > 3
                }
            }
            if eq_l && eq_c {
                same_lc += 1;
                if same_lc >= 3 {
                    return 2;
                }
            }
            if eq_r && eq_c {
                same_rc += 1;
                if same_rc >= 3 {
                    return 2;
                }
            }
        }
    }

    0
}

// =============================================================================
// PART B: 2x13 / 13x2 Rectangular Bifid Exact Union-Find Solver (over ALL 26! grids)
// =============================================================================
#[derive(Clone, Copy)]
enum BifidMode {
    ShiftCol(usize),
    ShiftRow(usize),
    RevCol,
    RevRow,
}

impl BifidMode {
    fn label(&self) -> String {
        match *self {
            BifidMode::ShiftCol(s) => format!("shift_col({})", s),
            BifidMode::ShiftRow(s) => format!("shift_row({})", s),
            BifidMode::RevCol => "rev_col".to_string(),
            BifidMode::RevRow => "rev_row".to_string(),
        }
    }
}

#[derive(Clone, Copy)]
struct BifidEntry {
    p_id: u8,
    r_idx: u8,
    c_idx: u8,
}

struct BifidSched {
    period: usize,
    mode: BifidMode,
    entries: [BifidEntry; 24],
}

fn build_bifid_sched(period: usize, mode: BifidMode) -> BifidSched {
    let mut entries = [BifidEntry {
        p_id: 0,
        r_idx: 0,
        c_idx: 0,
    }; 24];
    for (idx, &(pos, p_id)) in CRIBS.iter().enumerate() {
        let start = (pos / period) * period;
        let m = period.min(N - start);
        let i = pos - start;
        let (r_idx, c_idx) = match mode {
            BifidMode::ShiftCol(shift) => {
                let s = shift % m;
                (start + i, start + ((i + m - s) % m))
            }
            BifidMode::ShiftRow(shift) => {
                let s = shift % m;
                (start + ((i + m - s) % m), start + i)
            }
            BifidMode::RevCol => (start + i, start + (m - 1 - i)),
            BifidMode::RevRow => (start + (m - 1 - i), start + i),
        };
        entries[idx] = BifidEntry {
            p_id,
            r_idx: r_idx as u8,
            c_idx: c_idx as u8,
        };
    }
    BifidSched {
        period,
        mode,
        entries,
    }
}

fn build_bifid_scheds_for_periods(periods: &[usize]) -> Vec<BifidSched> {
    let mut out = Vec::new();
    for &p in periods {
        out.push(build_bifid_sched(p, BifidMode::ShiftCol(1)));
        out.push(build_bifid_sched(p, BifidMode::ShiftRow(1)));
        out.push(build_bifid_sched(p, BifidMode::RevCol));
        out.push(build_bifid_sched(p, BifidMode::RevRow));
        if p > 2 {
            out.push(build_bifid_sched(p, BifidMode::ShiftCol(p - 1)));
            out.push(build_bifid_sched(p, BifidMode::ShiftRow(p - 1)));
        }
    }
    out
}

#[inline(always)]
fn find26(parent: &mut [u8; 26], mut x: u8) -> u8 {
    unsafe {
        let mut p = *parent.get_unchecked(x as usize);
        while p != x {
            let gp = *parent.get_unchecked(p as usize);
            *parent.get_unchecked_mut(x as usize) = gp;
            x = gp;
            p = *parent.get_unchecked(x as usize);
        }
    }
    x
}

// Return codes for 2x13 Bifid check:
// 0 = OK (Stage 1 UF survivor)
// 1 = col_size > 2
// 2 = row_size > 13
// 3 = row_no_13_partition
// 4 = bijection_collision
#[inline(always)]
fn check_bifid2x13_exact(mid: &[u8; N], sched: &BifidSched) -> u8 {
    // Step 1: Column capacity (max 2 per class) — fail-fast inside union loop!
    let mut pc = INIT_26;
    let mut csz = [1u8; 26];
    for e in &sched.entries {
        let a = find26(&mut pc, e.p_id);
        let b = find26(&mut pc, unsafe { *mid.get_unchecked(e.c_idx as usize) });
        if a != b {
            let ns = unsafe { *csz.get_unchecked(a as usize) + *csz.get_unchecked(b as usize) };
            if ns > 2 {
                return 1;
            }
            unsafe {
                *pc.get_unchecked_mut(a as usize) = b;
                *csz.get_unchecked_mut(b as usize) = ns;
            }
        }
    }

    // Step 2: Row capacity (max 13 per class) & 13+13 subset-sum partitionability
    let mut pr = INIT_26;
    let mut rsz = [1u8; 26];
    for e in &sched.entries {
        let a = find26(&mut pr, e.p_id);
        let b = find26(&mut pr, unsafe { *mid.get_unchecked(e.r_idx as usize) });
        if a != b {
            let ns = unsafe { *rsz.get_unchecked(a as usize) + *rsz.get_unchecked(b as usize) };
            if ns > 13 {
                return 2;
            }
            unsafe {
                *pr.get_unchecked_mut(a as usize) = b;
                *rsz.get_unchecked_mut(b as usize) = ns;
            }
        }
    }

    let mut mask: u32 = 1;
    let mut row_roots = [0u8; 26];
    for ch in 0..26 {
        let r = find26(&mut pr, ch as u8);
        row_roots[ch] = r;
        if r as usize == ch {
            mask |= mask << rsz[ch];
        }
    }
    if (mask & (1u32 << 13)) == 0 {
        return 3;
    }

    // Step 3: Bijection (no two distinct letters share both row_root and col_root)
    let mut first_in_col = [255u8; 26];
    for ch in 0..26 {
        let cr = find26(&mut pc, ch as u8) as usize;
        let prev = first_in_col[cr];
        if prev == 255 {
            first_in_col[cr] = ch as u8;
        } else if row_roots[prev as usize] == row_roots[ch] {
            return 4;
        }
    }

    0
}

// =============================================================================
// Stage 2: Exact 3-Trit {0,1,2} Cube Backtracking Solver (Trifid)
// =============================================================================
fn trifid_decrypt(mid: &[u8; N], cube: &[u8; 27], period: usize) -> [u8; N] {
    let mut inv = [0usize; 27];
    for (idx, &ch) in cube.iter().enumerate() {
        inv[ch as usize] = idx;
    }
    let mut out = [0u8; N];
    let mut start = 0;
    while start < N {
        let m = period.min(N - start);
        let mut seq = [0usize; N * 3];
        for k in 0..m {
            let v = inv[mid[start + k] as usize];
            seq[3 * k] = v / 9;
            seq[3 * k + 1] = (v / 3) % 3;
            seq[3 * k + 2] = v % 3;
        }
        for i in 0..m {
            out[start + i] = cube[seq[i] * 9 + seq[m + i] * 3 + seq[2 * m + i]];
        }
        start += period;
    }
    out
}

fn compute_ioc_27(pt: &[u8; N]) -> f64 {
    let mut cnt = [0u32; 26];
    let mut total = 0u32;
    for &c in pt {
        if c < 26 {
            cnt[c as usize] += 1;
            total += 1;
        }
    }
    if total < 2 {
        return 0.0;
    }
    let num: u32 = cnt.iter().map(|&v| v * v.saturating_sub(1)).sum();
    (num as f64) / ((total * (total - 1)) as f64)
}

#[derive(Debug)]
enum CubeSolveResult {
    Unsat {
        nodes: u64,
        n_roots: usize,
        n_multi_roots: usize,
    },
    Sat {
        cube: [u8; 27],
        nodes: u64,
        n_roots: usize,
        n_multi_roots: usize,
    },
    CapHit {
        nodes: u64,
        n_roots: usize,
        n_multi_roots: usize,
    },
}

fn solve_trifid_cube_exact(mid: &[u8; N], tp: usize, node_limit: u64) -> CubeSolveResult {
    let sched = build_trifid_sched(tp);
    let mut parent = INIT_81;
    for e in &sched.entries {
        let m0 = mid[e.c0 as usize] * 3 + e.d0;
        let ra = find81(&mut parent, m0);
        let rb = find81(&mut parent, e.tb);
        if ra != rb {
            parent[ra as usize] = rb;
        }
        let m1 = mid[e.c1 as usize] * 3 + e.d1;
        let ra = find81(&mut parent, m1);
        let rb = find81(&mut parent, e.tb + 1);
        if ra != rb {
            parent[ra as usize] = rb;
        }
        let m2 = mid[e.c2 as usize] * 3 + e.d2;
        let ra = find81(&mut parent, m2);
        let rb = find81(&mut parent, e.tb + 2);
        if ra != rb {
            parent[ra as usize] = rb;
        }
    }

    // Collect roots for the 26 letters (78 coords)
    let mut letter_roots = [[0usize; 3]; 26];
    let mut root_deg = [0usize; 81];
    for ch in 0..26 {
        for d in 0..3 {
            let r = find81(&mut parent, (ch * 3 + d) as u8) as usize;
            letter_roots[ch][d] = r;
            root_deg[r] += 1;
        }
    }

    // Collect distinct active roots sorted by descending degree
    let mut active_roots: Vec<usize> = (0..81).filter(|&r| root_deg[r] > 0).collect();
    active_roots.sort_by(|&a, &b| root_deg[b].cmp(&root_deg[a]));
    let n_roots = active_roots.len();
    let n_multi_roots = active_roots.iter().filter(|&&r| root_deg[r] >= 2).count();

    let mut root_to_idx = [255usize; 81];
    for (idx, &r) in active_roots.iter().enumerate() {
        root_to_idx[r] = idx;
    }

    // For each root idx, list of (ch, dim) it appears in
    let mut root_occ: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_roots];
    let mut l_ridx = [[0usize; 3]; 26];
    for ch in 0..26 {
        for d in 0..3 {
            let ri = root_to_idx[letter_roots[ch][d]];
            l_ridx[ch][d] = ri;
            root_occ[ri].push((ch, d));
        }
    }

    // Backtracking state
    let mut val = [255u8; 81]; // assigned trit 0..2 or 255
    let mut dim_cnt = [[0u8; 3]; 3]; // [dim][trit] <= 9
    let mut pair_cnt = [[0u8; 9]; 3]; // [0:(L,R), 1:(L,C), 2:(R,C)][a*3+b] <= 3
    let mut cell_used = [false; 27];
    let mut nodes: u64 = 0;
    let mut hit_cap = false;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        step: usize,
        n_roots: usize,
        root_occ: &[Vec<(usize, usize)>],
        l_ridx: &[[usize; 3]; 26],
        val: &mut [u8; 81],
        dim_cnt: &mut [[u8; 3]; 3],
        pair_cnt: &mut [[u8; 9]; 3],
        cell_used: &mut [bool; 27],
        nodes: &mut u64,
        node_limit: u64,
        hit_cap: &mut bool,
    ) -> bool {
        if step == n_roots {
            return true;
        }
        if *nodes >= node_limit {
            *hit_cap = true;
            return false;
        }
        *nodes += 1;

        // Global symmetry breaking on step 0 (permuting {0,1,2} globally across L,R,C is an automorphism)
        // and step 1 (swapping 1 <-> 2 fixes 0, also a global automorphism)
        let max_t = match step {
            0 => 1,
            1 => 2,
            _ => 3,
        };
        let occ = &root_occ[step];

        for t in 0..max_t {
            let tv = t as u8;
            val[step] = tv;

            let mut ok = true;
            let mut applied_dim = 0usize;
            for &(_ch, d) in occ {
                dim_cnt[d][t] += 1;
                applied_dim += 1;
                if dim_cnt[d][t] > 9 {
                    ok = false;
                    break;
                }
            }

            let mut pair_inc: [(usize, usize); 78] = [(0, 0); 78];
            let mut n_pair_inc = 0usize;
            let mut cell_inc: [usize; 26] = [0; 26];
            let mut n_cell_inc = 0usize;

            if ok {
                let mut prev_ch = 255usize;
                for &(ch, _) in occ {
                    if ch == prev_ch {
                        continue;
                    }
                    prev_ch = ch;
                    let r0 = l_ridx[ch][0];
                    let r1 = l_ridx[ch][1];
                    let r2 = l_ridx[ch][2];
                    let v0 = val[r0];
                    let v1 = val[r1];
                    let v2 = val[r2];

                    if v0 != 255
                        && v1 != 255
                        && (r0 == step || r1 == step)
                        && r0 <= step
                        && r1 <= step
                    {
                        let pi = (v0 as usize) * 3 + (v1 as usize);
                        pair_cnt[0][pi] += 1;
                        pair_inc[n_pair_inc] = (0, pi);
                        n_pair_inc += 1;
                        if pair_cnt[0][pi] > 3 {
                            ok = false;
                            break;
                        }
                    }
                    if v0 != 255
                        && v2 != 255
                        && (r0 == step || r2 == step)
                        && r0 <= step
                        && r2 <= step
                    {
                        let pi = (v0 as usize) * 3 + (v2 as usize);
                        pair_cnt[1][pi] += 1;
                        pair_inc[n_pair_inc] = (1, pi);
                        n_pair_inc += 1;
                        if pair_cnt[1][pi] > 3 {
                            ok = false;
                            break;
                        }
                    }
                    if v1 != 255
                        && v2 != 255
                        && (r1 == step || r2 == step)
                        && r1 <= step
                        && r2 <= step
                    {
                        let pi = (v1 as usize) * 3 + (v2 as usize);
                        pair_cnt[2][pi] += 1;
                        pair_inc[n_pair_inc] = (2, pi);
                        n_pair_inc += 1;
                        if pair_cnt[2][pi] > 3 {
                            ok = false;
                            break;
                        }
                    }
                    if v0 != 255
                        && v1 != 255
                        && v2 != 255
                        && (r0 == step || r1 == step || r2 == step)
                        && r0 <= step
                        && r1 <= step
                        && r2 <= step
                    {
                        let cell = (v0 as usize) * 9 + (v1 as usize) * 3 + (v2 as usize);
                        if cell_used[cell] {
                            ok = false;
                            break;
                        }
                        cell_used[cell] = true;
                        cell_inc[n_cell_inc] = cell;
                        n_cell_inc += 1;
                    }
                }
            }

            if ok
                && dfs(
                    step + 1,
                    n_roots,
                    root_occ,
                    l_ridx,
                    val,
                    dim_cnt,
                    pair_cnt,
                    cell_used,
                    nodes,
                    node_limit,
                    hit_cap,
                )
            {
                return true;
            }

            for i in 0..n_cell_inc {
                cell_used[cell_inc[i]] = false;
            }
            for i in 0..n_pair_inc {
                let (pk, pi) = pair_inc[i];
                pair_cnt[pk][pi] -= 1;
            }
            for &(_ch, d) in &occ[..applied_dim] {
                dim_cnt[d][t] -= 1;
            }
            val[step] = 255;

            if *hit_cap {
                return false;
            }
        }
        false
    }

    let found = dfs(
        0,
        n_roots,
        &root_occ,
        &l_ridx,
        &mut val,
        &mut dim_cnt,
        &mut pair_cnt,
        &mut cell_used,
        &mut nodes,
        node_limit,
        &mut hit_cap,
    );

    if found {
        let mut cube = [26u8; 27];
        for ch in 0..26 {
            let v0 = val[l_ridx[ch][0]] as usize;
            let v1 = val[l_ridx[ch][1]] as usize;
            let v2 = val[l_ridx[ch][2]] as usize;
            cube[v0 * 9 + v1 * 3 + v2] = ch as u8;
        }
        CubeSolveResult::Sat {
            cube,
            nodes,
            n_roots,
            n_multi_roots,
        }
    } else if hit_cap {
        CubeSolveResult::CapHit {
            nodes,
            n_roots,
            n_multi_roots,
        }
    } else {
        CubeSolveResult::Unsat {
            nodes,
            n_roots,
            n_multi_roots,
        }
    }
}

// =============================================================================
// Synthetic Roundtrip Self-Tests (p=5, Key="CLOCK")
// =============================================================================
fn trifid_encrypt(pt: &[u8; N], cube: &[u8; 27], period: usize) -> [u8; N] {
    let mut inv = [0usize; 27];
    for (idx, &ch) in cube.iter().enumerate() {
        inv[ch as usize] = idx;
    }
    let mut out = [0u8; N];
    let mut start = 0;
    while start < N {
        let m = period.min(N - start);
        let mut seq = [0usize; N * 3];
        for i in 0..m {
            let v = inv[pt[start + i] as usize];
            seq[i] = v / 9;
            seq[m + i] = (v / 3) % 3;
            seq[2 * m + i] = v % 3;
        }
        for k in 0..m {
            out[start + k] = cube[seq[3 * k] * 9 + seq[3 * k + 1] * 3 + seq[3 * k + 2]];
        }
        start += period;
    }
    out
}

fn rect_bifid_encrypt(pt: &[u8; N], grid: &[u8; 26], period: usize, mode: BifidMode) -> [u8; N] {
    let mut inv = [0usize; 26];
    for (idx, &ch) in grid.iter().enumerate() {
        inv[ch as usize] = idx;
    }
    let mut out = [0u8; N];
    let mut start = 0;
    while start < N {
        let m = period.min(N - start);
        let mut rows = [0usize; N];
        let mut cols = [0usize; N];
        for i in 0..m {
            let v = inv[pt[start + i] as usize];
            rows[i] = v / 13;
            cols[i] = v % 13;
        }
        for k in 0..m {
            let (r, c) = match mode {
                BifidMode::ShiftCol(shift) => (rows[k], cols[(k + shift) % m]),
                BifidMode::ShiftRow(shift) => (rows[(k + shift) % m], cols[k]),
                BifidMode::RevCol => (rows[k], cols[m - 1 - k]),
                BifidMode::RevRow => (rows[m - 1 - k], cols[k]),
            };
            out[start + k] = grid[r * 13 + c];
        }
        start += period;
    }
    out
}

fn vig_encrypt_std(pt: &[u8; N], key: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    let p = key.len();
    for i in 0..N {
        out[i] = (pt[i] + key[i % p]) % 26;
    }
    out
}

fn run_synthetic_selftests(tables: &Arc<OuterTables>) {
    println!("=== Synthetic Roundtrip Self-Tests (ALL 26^5 = 11,881,376 p=5 Keys) ===");
    let base_pt_str =
        "THEQUICKBROWNFOXJUMPSOVERLAZYDOGSINTHEDARKCHAMBERWASSTANDINGBYTHEWALLUNDERGROUNDSECRETCOORDINATES";
    assert_eq!(base_pt_str.len(), N);
    let mut synth_pt = [0u8; N];
    for (i, b) in base_pt_str.bytes().enumerate() {
        synth_pt[i] = b - b'A';
    }
    for &(pos, ch) in &CRIBS {
        synth_pt[pos] = ch;
    }

    let key_clock: [u8; 5] = [
        b'C' - b'A',
        b'L' - b'A',
        b'O' - b'A',
        b'C' - b'A',
        b'K' - b'A',
    ];

    // 1. Trifid(KRYPTOS+#, tp=7) -> Vig(STD, "CLOCK", p=5)
    let mut cube = [0u8; 27];
    let kry_ids = str_to_ids(KRYPTOS_ALPHA_STR);
    for i in 0..26 {
        cube[i] = kry_ids[i];
    }
    cube[26] = 26; // '#'
    let mut mid_trifid = trifid_encrypt(&synth_pt, &cube, 7);
    let mut rot = 0usize;
    while mid_trifid.iter().any(|&c| c == 26) {
        cube.rotate_left(1);
        rot += 1;
        assert!(rot < 27, "Could not find #-free Trifid cube rotation");
        mid_trifid = trifid_encrypt(&synth_pt, &cube, 7);
    }
    let ct_trifid = vig_encrypt_std(&mid_trifid, &key_clock);

    let t0 = Instant::now();
    let sched_tp7 = Arc::new(build_trifid_sched(7));
    let pre_trifid = Arc::new(PrecompMode::new(&ct_trifid, &tables.dec_lut[0]));
    let next_task = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::with_capacity(NUM_THREADS);
    for _ in 0..NUM_THREADS {
        let sched_c = Arc::clone(&sched_tp7);
        let pre_c = Arc::clone(&pre_trifid);
        let next_c = Arc::clone(&next_task);
        handles.push(thread::spawn(move || {
            let mut mid = [0u8; N];
            let mut mid3 = [0u8; N];
            let mut found: Vec<[u8; 5]> = Vec::new();
            loop {
                let job = next_c.fetch_add(1, Ordering::Relaxed);
                if job >= 676 {
                    break;
                }
                let k0 = job / 26;
                let k1 = job % 26;
                apply_res_20(&mut mid, &mut mid3, &pre_c.res_val[0][k0], &pre_c.res_val3[0][k0], 0);
                apply_res_20(&mut mid, &mut mid3, &pre_c.res_val[1][k1], &pre_c.res_val3[1][k1], 1);
                for k2 in 0..26 {
                    apply_res_19(&mut mid, &mut mid3, &pre_c.res_val[2][k2], &pre_c.res_val3[2][k2], 2);
                    for k3 in 0..26 {
                        apply_res_19(&mut mid, &mut mid3, &pre_c.res_val[3][k3], &pre_c.res_val3[3][k3], 3);
                        for k4 in 0..26 {
                            apply_res_19(&mut mid, &mut mid3, &pre_c.res_val[4][k4], &pre_c.res_val3[4][k4], 4);
                            if check_trifid_exact(&mid3, &sched_c) == 0 {
                                found.push([k0 as u8, k1 as u8, k2 as u8, k3 as u8, k4 as u8]);
                            }
                        }
                    }
                }
            }
            found
        }));
    }
    let mut trifid_hits = Vec::new();
    for h in handles {
        trifid_hits.extend(h.join().unwrap());
    }
    let trifid_hit_strs: Vec<String> = trifid_hits
        .iter()
        .map(|k| tables.key_to_string(0, k))
        .collect();
    assert!(
        trifid_hit_strs.iter().any(|k| k == "CLOCK"),
        "FAILED: Trifid self-test did not find K=CLOCK!"
    );

    // Stage 2 verification on all synthetic UF survivors
    let mut clock_sat = false;
    let mut synth_sat_keys = Vec::new();
    for k in &trifid_hits {
        let mut mid = [0u8; N];
        peel_outer_p5(&ct_trifid, &tables.dec_lut[0], k, &mut mid);
        if let CubeSolveResult::Sat { cube, .. } = solve_trifid_cube_exact(&mid, 7, 5_000_000) {
            let pt = trifid_decrypt(&mid, &cube, 7);
            let cribs = CRIBS.iter().filter(|&&(pos, ch)| pt[pos] == ch).count();
            assert_eq!(cribs, 24, "Stage 2 SAT cube must reproduce 24/24 cribs!");
            let kstr = tables.key_to_string(0, k);
            if kstr == "CLOCK" {
                clock_sat = true;
            }
            synth_sat_keys.push(kstr);
        }
    }
    assert!(
        clock_sat,
        "FAILED: Stage 2 exact cube solver did not confirm K=CLOCK as SAT!"
    );
    println!(
        "  [PASS] Trifid(KRYPTOS+#, tp=7) -> Vig(STD, CLOCK): scanned 11,881,376 keys in {:.3}s | Stage1 UF survivors={} -> Stage2 exact cube SAT={:?} (24/24 cribs verified)",
        t0.elapsed().as_secs_f64(),
        trifid_hits.len(),
        synth_sat_keys
    );

    // 2. 2x13 Bifid(KRYPTOS, bp=7, shift_col(1)) -> Vig(STD, "CLOCK", p=5)
    let mut grid26 = [0u8; 26];
    grid26.copy_from_slice(&kry_ids);
    let mid_bifid = rect_bifid_encrypt(&synth_pt, &grid26, 7, BifidMode::ShiftCol(1));
    let ct_bifid = vig_encrypt_std(&mid_bifid, &key_clock);

    let t1 = Instant::now();
    let sched_bp7 = Arc::new(build_bifid_sched(7, BifidMode::ShiftCol(1)));
    let pre_bifid = Arc::new(PrecompMode::new(&ct_bifid, &tables.dec_lut[0]));
    let next_task2 = Arc::new(AtomicUsize::new(0));
    let mut handles2 = Vec::with_capacity(NUM_THREADS);
    for _ in 0..NUM_THREADS {
        let sched_c = Arc::clone(&sched_bp7);
        let pre_c = Arc::clone(&pre_bifid);
        let next_c = Arc::clone(&next_task2);
        handles2.push(thread::spawn(move || {
            let mut mid = [0u8; N];
            let mut mid3 = [0u8; N];
            let mut found: Vec<[u8; 5]> = Vec::new();
            loop {
                let job = next_c.fetch_add(1, Ordering::Relaxed);
                if job >= 676 {
                    break;
                }
                let k0 = job / 26;
                let k1 = job % 26;
                apply_res_20(&mut mid, &mut mid3, &pre_c.res_val[0][k0], &pre_c.res_val3[0][k0], 0);
                apply_res_20(&mut mid, &mut mid3, &pre_c.res_val[1][k1], &pre_c.res_val3[1][k1], 1);
                for k2 in 0..26 {
                    apply_res_19(&mut mid, &mut mid3, &pre_c.res_val[2][k2], &pre_c.res_val3[2][k2], 2);
                    for k3 in 0..26 {
                        apply_res_19(&mut mid, &mut mid3, &pre_c.res_val[3][k3], &pre_c.res_val3[3][k3], 3);
                        for k4 in 0..26 {
                            apply_res_19(&mut mid, &mut mid3, &pre_c.res_val[4][k4], &pre_c.res_val3[4][k4], 4);
                            if check_bifid2x13_exact(&mid, &sched_c) == 0 {
                                found.push([k0 as u8, k1 as u8, k2 as u8, k3 as u8, k4 as u8]);
                            }
                        }
                    }
                }
            }
            found
        }));
    }
    let mut bifid_hits = Vec::new();
    for h in handles2 {
        bifid_hits.extend(h.join().unwrap());
    }
    let bifid_hit_strs: Vec<String> = bifid_hits
        .iter()
        .map(|k| tables.key_to_string(0, k))
        .collect();
    assert!(
        bifid_hit_strs.iter().any(|k| k == "CLOCK"),
        "FAILED: 2x13 Bifid self-test did not find K=CLOCK!"
    );
    println!(
        "  [PASS] 2x13 Bifid(KRYPTOS, bp=7, shift_col(1)) -> Vig(STD, CLOCK): scanned 11,881,376 keys in {:.3}s, found {} survivor(s): {:?}",
        t1.elapsed().as_secs_f64(),
        bifid_hit_strs.len(),
        &bifid_hit_strs[..bifid_hit_strs.len().min(10)]
    );
}

// =============================================================================
// Full K4 Exhaustive p=5 Scanner (47,525,504 Outer Layers)
// =============================================================================
#[derive(Default)]
struct ThreadStats {
    trifid_tested: u64,
    trifid_reasons: [u64; 4], // 0=ok, 1=dim_cap>9, 2=pair_cap>3, 3=bijection
    trifid_survivors: Vec<(u8, [u8; 5], u8)>, // (mode4, key_idx5, tp)

    bifid_tested: u64,
    bifid_reasons: [u64; 5], // 0=ok, 1=col>2, 2=row>13, 3=no_13_part, 4=bijection
    bifid_survivors: Vec<(u8, [u8; 5], u8, u8)>, // (mode4, key_idx5, bp, sched_idx)
}

impl ThreadStats {
    fn merge(&mut self, other: ThreadStats) {
        self.trifid_tested += other.trifid_tested;
        for i in 0..4 {
            self.trifid_reasons[i] += other.trifid_reasons[i];
        }
        self.trifid_survivors.extend(other.trifid_survivors);

        self.bifid_tested += other.bifid_tested;
        for i in 0..5 {
            self.bifid_reasons[i] += other.bifid_reasons[i];
        }
        self.bifid_survivors.extend(other.bifid_survivors);
    }
}

fn scan_k4_p5(
    k4_ct: &[u8; N],
    tables: &Arc<OuterTables>,
    trifid_scheds: &Arc<Vec<TrifidSched>>,
    bifid_scheds: &Arc<Vec<BifidSched>>,
) -> ThreadStats {
    let precomps: Arc<Vec<PrecompMode>> = Arc::new(
        (0..4)
            .map(|m| PrecompMode::new(k4_ct, &tables.dec_lut[m]))
            .collect(),
    );
    let total_jobs = 4 * 26 * 26; // 2,704 jobs, each 26^3 = 17,576 keys
    let next_job = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::with_capacity(NUM_THREADS);

    for _ in 0..NUM_THREADS {
        let pre_c = Arc::clone(&precomps);
        let t_scheds = Arc::clone(trifid_scheds);
        let b_scheds = Arc::clone(bifid_scheds);
        let next_c = Arc::clone(&next_job);

        handles.push(thread::spawn(move || {
            let mut stats = ThreadStats::default();
            let mut mid = [0u8; N];
            let mut mid3 = [0u8; N];

            loop {
                let job = next_c.fetch_add(1, Ordering::Relaxed);
                if job >= total_jobs {
                    break;
                }
                let mode4 = job / 676;
                let rem = job % 676;
                let k0 = rem / 26;
                let k1 = rem % 26;
                let pm = &pre_c[mode4];

                apply_res_20(&mut mid, &mut mid3, &pm.res_val[0][k0], &pm.res_val3[0][k0], 0);
                apply_res_20(&mut mid, &mut mid3, &pm.res_val[1][k1], &pm.res_val3[1][k1], 1);

                for k2 in 0..26 {
                    apply_res_19(&mut mid, &mut mid3, &pm.res_val[2][k2], &pm.res_val3[2][k2], 2);
                    for k3 in 0..26 {
                        apply_res_19(&mut mid, &mut mid3, &pm.res_val[3][k3], &pm.res_val3[3][k3], 3);
                        for k4 in 0..26 {
                            apply_res_19(&mut mid, &mut mid3, &pm.res_val[4][k4], &pm.res_val3[4][k4], 4);

                            // Part A: Trifid
                            for ts in t_scheds.iter() {
                                let rc = check_trifid_exact(&mid3, ts);
                                stats.trifid_tested += 1;
                                stats.trifid_reasons[rc as usize] += 1;
                                if rc == 0 {
                                    stats.trifid_survivors.push((
                                        mode4 as u8,
                                        [k0 as u8, k1 as u8, k2 as u8, k3 as u8, k4 as u8],
                                        ts.period as u8,
                                    ));
                                }
                            }

                            // Part B: 2x13 Bifid
                            for (b_idx, bs) in b_scheds.iter().enumerate() {
                                let rc = check_bifid2x13_exact(&mid, bs);
                                stats.bifid_tested += 1;
                                stats.bifid_reasons[rc as usize] += 1;
                                if rc == 0 {
                                    stats.bifid_survivors.push((
                                        mode4 as u8,
                                        [k0 as u8, k1 as u8, k2 as u8, k3 as u8, k4 as u8],
                                        bs.period as u8,
                                        b_idx as u8,
                                    ));
                                }
                            }
                        }
                    }
                }
            }

            stats
        }));
    }

    let mut agg = ThreadStats::default();
    for h in handles {
        agg.merge(h.join().unwrap());
    }
    agg
}

fn main() {
    let t_global = Instant::now();
    println!("=========================================================================");
    println!("H68: Rust 16-Thread Exhaustive Union-Find Proof");
    println!("     Unknown 5-Letter Outer Vig/Beau (ALL 26^5 = 11,881,376 Keys x 4 Modes");
    println!("     = 47,525,504 Outer Layers) x ALL 27! Trifid & ALL 26! 2x13 Bifid");
    println!("=========================================================================");

    let mut k4_ct = [0u8; N];
    let k4_ids = str_to_ids(K4_CT_STR);
    k4_ct.copy_from_slice(&k4_ids);

    let tables = Arc::new(OuterTables::new());

    // 1. Synthetic roundtrip self-tests
    run_synthetic_selftests(&tables);

    // 2. Build schedules
    let trifid_scheds = Arc::new(
        TRIFID_PERIODS
            .iter()
            .map(|&p| build_trifid_sched(p))
            .collect::<Vec<_>>(),
    );
    let bifid_scheds = Arc::new(build_bifid_scheds_for_periods(&BIFID_PERIODS));

    println!("\n=== Exhaustive K4 p=5 Scan (16 threads) ===");
    println!(
        "  Trifid periods ({}): {:?}",
        TRIFID_PERIODS.len(),
        TRIFID_PERIODS
    );
    println!(
        "  Bifid periods  ({}): {:?} ({} mode configs)",
        BIFID_PERIODS.len(),
        BIFID_PERIODS,
        bifid_scheds.len()
    );

    let t_scan = Instant::now();
    let stats = scan_k4_p5(&k4_ct, &tables, &trifid_scheds, &bifid_scheds);
    let dt_scan = t_scan.elapsed().as_secs_f64();

    let total_outer: u64 = 4 * 26 * 26 * 26 * 26 * 26;
    let bifid_period_pairs: u64 = total_outer * (BIFID_PERIODS.len() as u64);

    println!(
        "\n[p=5] {} outer layers scanned in {:.3}s ({:.2}M checks/sec):",
        total_outer,
        dt_scan,
        ((stats.trifid_tested + stats.bifid_tested) as f64) / (dt_scan * 1e6)
    );
    println!(
        "  Part A (Trifid): tested={} | Stage1 UF survivors={} | reasons: dim>9={}, pair>3={}, bij={}",
        stats.trifid_tested,
        stats.trifid_reasons[0],
        stats.trifid_reasons[1],
        stats.trifid_reasons[2],
        stats.trifid_reasons[3]
    );
    println!(
        "  Part B (2x13 Bifid): pairs={} (configs={}) | survivors={} | reasons: col>2={}, row>13={}, no13={}, bij={}",
        bifid_period_pairs,
        stats.bifid_tested,
        stats.bifid_reasons[0],
        stats.bifid_reasons[1],
        stats.bifid_reasons[2],
        stats.bifid_reasons[3],
        stats.bifid_reasons[4]
    );

    // 3. Stage 2 Exact 3-Trit Cube Verification in parallel on ALL Stage 1 Trifid UF survivors
    let mut trifid_sat_cnt = 0usize;
    let mut trifid_cap_cnt = 0usize;
    let mut trifid_unsat_cnt = 0usize;

    if !stats.trifid_survivors.is_empty() {
        let t_s2 = Instant::now();
        let n_surv = stats.trifid_survivors.len();
        println!(
            "\n=== Stage 2 Exact 3-Trit Cube Verification on ALL {} p=5 Trifid UF Survivors (16 threads) ===",
            n_surv
        );

        let surv_arc = Arc::new(stats.trifid_survivors);
        let next_idx = Arc::new(AtomicUsize::new(0));
        let mut s2_handles = Vec::with_capacity(NUM_THREADS);

        for _ in 0..NUM_THREADS {
            let surv_c = Arc::clone(&surv_arc);
            let next_c = Arc::clone(&next_idx);
            let tables_c = Arc::clone(&tables);
            s2_handles.push(thread::spawn(move || {
                let mut local_unsat = 0usize;
                let mut local_sat: Vec<String> = Vec::new();
                let mut local_cap: Vec<String> = Vec::new();
                let mut sample_unsat: Vec<String> = Vec::new();
                let mut mid = [0u8; N];

                loop {
                    let i = next_c.fetch_add(1, Ordering::Relaxed);
                    if i >= surv_c.len() {
                        break;
                    }
                    let (mode4, key, tp) = surv_c[i];
                    let m = mode4 as usize;
                    let tp_u = tp as usize;
                    peel_outer_p5(&k4_ct, &tables_c.dec_lut[m], &key, &mut mid);
                    let kstr = tables_c.key_to_string(m, &key);
                    match solve_trifid_cube_exact(&mid, tp_u, 5_000_000) {
                        CubeSolveResult::Unsat {
                            nodes,
                            n_roots,
                            n_multi_roots,
                        } => {
                            local_unsat += 1;
                            if sample_unsat.len() < 2 {
                                sample_unsat.push(format!(
                                    "  [UNSAT] {}({}, tp={}): 0 valid 27! cubes (roots={}, multi={}, nodes={})",
                                    MODE_NAMES[m], kstr, tp_u, n_roots, n_multi_roots, nodes
                                ));
                            }
                        }
                        CubeSolveResult::Sat {
                            cube,
                            nodes,
                            n_roots,
                            n_multi_roots,
                        } => {
                            let pt = trifid_decrypt(&mid, &cube, tp_u);
                            let cribs = CRIBS.iter().filter(|&&(pos, ch)| pt[pos] == ch).count();
                            let ioc = compute_ioc_27(&pt);
                            let pt_str: String = pt
                                .iter()
                                .map(|&c| if c < 26 { (c + b'A') as char } else { '#' })
                                .collect();
                            local_sat.push(format!(
                                "  [SAT] {}({}, tp={}): VALID CUBE FOUND! cribs={}/24, IoC={:.4} (roots={}, multi={}, nodes={})\n        PT={}",
                                MODE_NAMES[m], kstr, tp_u, cribs, ioc, n_roots, n_multi_roots, nodes, pt_str
                            ));
                        }
                        CubeSolveResult::CapHit {
                            nodes,
                            n_roots,
                            n_multi_roots,
                        } => {
                            local_cap.push(format!(
                                "  [CAP] {}({}, tp={}): node cap hit (roots={}, multi={}, nodes={})",
                                MODE_NAMES[m], kstr, tp_u, n_roots, n_multi_roots, nodes
                            ));
                        }
                    }
                }
                (local_unsat, local_sat, local_cap, sample_unsat)
            }));
        }

        let mut all_sat = Vec::new();
        let mut all_cap = Vec::new();
        let mut all_sample_unsat = Vec::new();
        for h in s2_handles {
            let (u, s, c, su) = h.join().unwrap();
            trifid_unsat_cnt += u;
            all_sat.extend(s);
            all_cap.extend(c);
            all_sample_unsat.extend(su);
        }
        trifid_sat_cnt = all_sat.len();
        trifid_cap_cnt = all_cap.len();

        for line in all_sample_unsat.iter().take(5) {
            println!("{}", line);
        }
        for line in &all_sat {
            println!("{}", line);
        }
        for line in &all_cap {
            println!("{}", line);
        }
        println!(
            "  Stage 2 summary ({:.3}s): UNSAT={} | SAT={} | CAP={}",
            t_s2.elapsed().as_secs_f64(),
            trifid_unsat_cnt,
            trifid_sat_cnt,
            trifid_cap_cnt
        );
    }

    if !stats.bifid_survivors.is_empty() {
        println!(
            "\n  [!] p=5 Bifid survivors (showing up to 20 of {}):",
            stats.bifid_survivors.len()
        );
        for &(m, ref k, bp, b_idx) in stats.bifid_survivors.iter().take(20) {
            let kstr = tables.key_to_string(m as usize, k);
            println!(
                "      {}({}, bp={}, {})",
                MODE_NAMES[m as usize],
                kstr,
                bp,
                bifid_scheds[b_idx as usize].mode.label()
            );
        }
    }

    let trifid_unresolved = (trifid_sat_cnt + trifid_cap_cnt) as u64;
    let trifid_proved = stats.trifid_tested - trifid_unresolved;
    let bifid_survivors_cnt = stats.bifid_reasons[0];
    let bifid_proved_configs = stats.bifid_tested - bifid_survivors_cnt;
    // Note: if any bifid config survives, conservatively subtract from bifid_period_pairs
    let bifid_proved_pairs = bifid_period_pairs.saturating_sub(bifid_survivors_cnt);

    let total_sec = t_global.elapsed().as_secs_f64();
    println!("\n=========================================================================");
    println!("GRAND SUMMARY (Total wall time: {:.3}s)", total_sec);
    println!(
        "  Outer layers scanned: {} (p=5, ALL 26^5 = 11,881,376 keys x 4 modes)",
        total_outer
    );
    println!(
        "  Part A (27! Trifid):      {} (outer, tp) pairs tested -> Stage1 UF survivors={} -> Stage2 exact 3-trit SAT={} / CAP={} ({} proved impossible)",
        stats.trifid_tested,
        stats.trifid_reasons[0],
        trifid_sat_cnt,
        trifid_cap_cnt,
        trifid_proved
    );
    println!(
        "  Part B (26! 2x13 Bifid):  {} (outer, bp) pairs ({} mode configs) tested -> {} configs proved impossible, {} survivors",
        bifid_period_pairs,
        stats.bifid_tested,
        bifid_proved_configs,
        bifid_survivors_cnt
    );
    println!(
        "  Combined (outer, frac_period) pairs proved impossible: {} / {} (total exact checks: {})",
        trifid_proved + bifid_proved_pairs,
        stats.trifid_tested + bifid_period_pairs,
        stats.trifid_tested + stats.bifid_tested
    );
    println!("=========================================================================");
}
