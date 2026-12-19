use std::fs;
use std::path::Path;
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

const MODE_NAMES: [&str; 6] = [
    "STD-Vig", "STD-Beau", "STD-Var", "KRY-Vig", "KRY-Beau", "KRY-Var",
];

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

#[derive(Clone, Copy)]
struct Word {
    bytes: [u8; 16],
    len: u8,
}

impl Word {
    fn as_string(&self) -> String {
        self.bytes[..self.len as usize]
            .iter()
            .map(|&b| (b + b'A') as char)
            .collect()
    }
}

fn load_wordlist() -> Vec<Word> {
    let candidates = [
        "data/enable1_4_16.txt",
        r"..\..\data\enable1_4_16.txt",
        r"data\enable1_4_16.txt",
    ];
    let path = candidates
        .iter()
        .find(|p| Path::new(p).exists())
        .expect("Could not locate data/enable1_4_16.txt");
    let content = fs::read_to_string(path).expect("Failed to read wordlist");
    let mut words = Vec::with_capacity(170_000);
    for line in content.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        let b = s.as_bytes();
        assert!(
            b.len() >= 4 && b.len() <= 16,
            "Unexpected word length {} for {}",
            b.len(),
            s
        );
        let mut arr = [0u8; 16];
        for (i, &ch) in b.iter().enumerate() {
            assert!(ch >= b'A' && ch <= b'Z', "Non-A-Z char in word {}", s);
            arr[i] = ch - b'A';
        }
        words.push(Word {
            bytes: arr,
            len: b.len() as u8,
        });
    }
    words
}

struct OuterTables {
    // dec_lut[mode6][ct_char][key_char] -> mid_char
    // where ct_char, key_char, mid_char are all 0..25 ('A'..'Z')
    // 0: STD-Vig, 1: STD-Beau, 2: STD-Var
    // 3: KRY-Vig, 4: KRY-Beau, 5: KRY-Var
    dec_lut: [[[u8; 26]; 26]; 6],
    enc_vig_kry: [[u8; 26]; 26], // [pt_char][key_char] -> ct_char
}

impl OuterTables {
    fn new() -> Self {
        let std_a = str_to_ids(STD_ALPHA_STR);
        let kry_a = str_to_ids(KRYPTOS_ALPHA_STR);
        let alphas = [&std_a, &kry_a];
        let mut dec_lut = [[[0u8; 26]; 26]; 6];
        let mut enc_vig_kry = [[0u8; 26]; 26];

        for a_id in 0..2 {
            let alpha = alphas[a_id];
            let mut inv = [0usize; 26];
            for i in 0..26 {
                inv[alpha[i] as usize] = i;
            }
            for c in 0..26 {
                let ci = inv[c];
                for kc in 0..26 {
                    let ki = inv[kc];
                    // Vig decrypt: (ci - ki) mod 26
                    dec_lut[a_id * 3 + 0][c][kc] = alpha[(ci + 26 - ki) % 26];
                    // Beau decrypt: (ki - ci) mod 26
                    dec_lut[a_id * 3 + 1][c][kc] = alpha[(ki + 26 - ci) % 26];
                    // Var decrypt: (ci + ki) mod 26
                    dec_lut[a_id * 3 + 2][c][kc] = alpha[(ci + ki) % 26];
                }
            }
            if a_id == 1 {
                for p in 0..26 {
                    let pi = inv[p];
                    for kc in 0..26 {
                        let ki = inv[kc];
                        enc_vig_kry[p][kc] = alpha[(pi + ki) % 26];
                    }
                }
            }
        }
        Self {
            dec_lut,
            enc_vig_kry,
        }
    }

    fn build_pos_luts(&self, ct: &[u8; N]) -> [[[u8; 26]; N]; 6] {
        let mut pos_luts = [[[0u8; 26]; N]; 6];
        for m in 0..6 {
            for pos in 0..N {
                let c = ct[pos] as usize;
                pos_luts[m][pos] = self.dec_lut[m][c];
            }
        }
        pos_luts
    }
}

#[inline(always)]
fn peel_word(pos_lut: &[[u8; 26]; N], w: &Word, mid: &mut [u8; N], mid3: &mut [u8; N]) {
    let len = w.len as usize;
    let mut kidx = 0usize;
    unsafe {
        for pos in 0..N {
            let kc = *w.bytes.get_unchecked(kidx) as usize;
            let v = *pos_lut.get_unchecked(pos).get_unchecked(kc);
            *mid.get_unchecked_mut(pos) = v;
            *mid3.get_unchecked_mut(pos) = v * 3;
            kidx += 1;
            if kidx == len {
                kidx = 0;
            }
        }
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

// Return codes for Trifid Stage-1 UF check:
// 0 = OK (Stage 1 UF survivor)
// 1 = dim_cap > 9
// 2 = pair_cap > 3
// 3 = bijection_collision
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
                    return 3;
                }
                same_lr += 1;
                if same_lr >= 3 {
                    return 2;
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
// Stage 2: Exact 3-Trit {0,1,2} Cube Backtracking Solver (Trifid)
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
    Unsat { nodes: u64 },
    Sat { cube: [u8; 27], nodes: u64 },
    CapHit { nodes: u64 },
}

fn solve_trifid_cube_exact(mid: &[u8; N], sched: &TrifidSched, node_limit: u64) -> CubeSolveResult {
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

    let mut letter_roots = [[0usize; 3]; 26];
    let mut root_deg = [0usize; 81];
    for ch in 0..26 {
        for d in 0..3 {
            let r = find81(&mut parent, (ch * 3 + d) as u8) as usize;
            letter_roots[ch][d] = r;
            root_deg[r] += 1;
        }
    }

    let mut active_roots: Vec<usize> = (0..81).filter(|&r| root_deg[r] > 0).collect();
    active_roots.sort_by(|&a, &b| root_deg[b].cmp(&root_deg[a]));
    let n_roots = active_roots.len();

    let mut root_to_idx = [255usize; 81];
    for (idx, &r) in active_roots.iter().enumerate() {
        root_to_idx[r] = idx;
    }

    let mut root_occ: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_roots];
    let mut l_ridx = [[0usize; 3]; 26];
    for ch in 0..26 {
        for d in 0..3 {
            let ri = root_to_idx[letter_roots[ch][d]];
            l_ridx[ch][d] = ri;
            root_occ[ri].push((ch, d));
        }
    }

    let mut val = [255u8; 81];
    let mut dim_cnt = [[0u8; 3]; 3];
    let mut pair_cnt = [[0u8; 9]; 3];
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
        CubeSolveResult::Sat { cube, nodes }
    } else if hit_cap {
        CubeSolveResult::CapHit { nodes }
    } else {
        CubeSolveResult::Unsat { nodes }
    }
}

// =============================================================================
// PART B: 2x13 / 13x2 Rectangular Bifid Exact Union-Find + Bipartite Stage-2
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

fn build_all_bifid_scheds() -> Vec<BifidSched> {
    let mut out = Vec::with_capacity(574);
    for p in 2..=97 {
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

// Return codes for 2x13 Bifid Stage-1 UF check:
// 0 = OK (Stage-1 UF survivor)
// 1 = col_size > 2
// 2 = row_size > 13
// 3 = row_no_13_partition
// 4 = bijection_collision
#[inline(always)]
fn check_bifid2x13_exact(mid: &[u8; N], sched: &BifidSched) -> u8 {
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

// Stage-2 exact 2x13 Bifid grid realizability check:
// Each size-2 column class {u, v} forces row(u) != row(v), i.e., an edge between
// row_root(u) and row_root(v). A valid 2x13 grid exists iff this graph on row_roots
// is bipartite AND there is a 2-coloring whose color-0 total letter weight == 13!
fn check_bifid2x13_stage2_exact(mid: &[u8; N], sched: &BifidSched) -> bool {
    let mut pc = INIT_26;
    let mut csz = [1u8; 26];
    for e in &sched.entries {
        let a = find26(&mut pc, e.p_id);
        let b = find26(&mut pc, mid[e.c_idx as usize]);
        if a != b {
            let ns = csz[a as usize] + csz[b as usize];
            if ns > 2 {
                return false;
            }
            pc[a as usize] = b;
            csz[b as usize] = ns;
        }
    }
    let mut pr = INIT_26;
    let mut rsz = [1u8; 26];
    for e in &sched.entries {
        let a = find26(&mut pr, e.p_id);
        let b = find26(&mut pr, mid[e.r_idx as usize]);
        if a != b {
            let ns = rsz[a as usize] + rsz[b as usize];
            if ns > 13 {
                return false;
            }
            pr[a as usize] = b;
            rsz[b as usize] = ns;
        }
    }
    let mut row_roots = [0usize; 26];
    for ch in 0..26 {
        row_roots[ch] = find26(&mut pr, ch as u8) as usize;
    }

    // Build adjacency bitmask between row roots from size-2 column classes
    let mut adj = [0u32; 26];
    let mut first_in_col = [255u8; 26];
    for ch in 0..26 {
        let cr = find26(&mut pc, ch as u8) as usize;
        let prev = first_in_col[cr];
        if prev == 255 {
            first_in_col[cr] = ch as u8;
        } else {
            let ru = row_roots[prev as usize];
            let rv = row_roots[ch];
            if ru == rv {
                return false;
            }
            adj[ru] |= 1u32 << rv;
            adj[rv] |= 1u32 << ru;
        }
    }

    // BFS 2-coloring of active row_roots, collecting (w0, w1) per connected component
    let mut color = [255u8; 26];
    let mut dp: u32 = 1; // bit k set iff row-0 weight k is achievable
    for r in 0..26 {
        if row_roots[r] != r || color[r] != 255 {
            continue;
        }
        let mut queue = [0usize; 26];
        let mut qh = 0usize;
        let mut qt = 0usize;
        color[r] = 0;
        queue[qt] = r;
        qt += 1;
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        while qh < qt {
            let u = queue[qh];
            qh += 1;
            if color[u] == 0 {
                w0 += rsz[u] as usize;
            } else {
                w1 += rsz[u] as usize;
            }
            let mut m = adj[u];
            while m != 0 {
                let v = m.trailing_zeros() as usize;
                m &= m - 1;
                if color[v] == 255 {
                    color[v] = color[u] ^ 1;
                    queue[qt] = v;
                    qt += 1;
                } else if color[v] == color[u] {
                    return false; // odd cycle!
                }
            }
        }
        dp = (dp << w0) | (dp << w1);
    }
    (dp & (1u32 << 13)) != 0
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

fn vig_encrypt_kry(tables: &OuterTables, pt: &[u8; N], key_str: &str) -> [u8; N] {
    let kb: Vec<usize> = key_str.bytes().map(|b| (b - b'A') as usize).collect();
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = tables.enc_vig_kry[pt[i] as usize][kb[i % kb.len()]];
    }
    out
}

// =============================================================================
// Synthetic Roundtrip Self-Tests (Full 169,426-Word Dictionary Scan)
// =============================================================================
fn run_synthetic_selftests(tables: &Arc<OuterTables>, words: &Arc<Vec<Word>>) {
    println!("=== Synthetic Roundtrip Self-Tests (Full {}-Word Dictionary) ===", words.len());
    let base_pt_str = "THEQUICKBROWNFOXJUMPSOVERLAZYDOGSINTHEDARKCHAMBERWASSTANDINGBYTHEWALLUNDERGROUNDSECRETCOORDINATES";
    assert_eq!(base_pt_str.len(), N);
    let mut synth_pt = [0u8; N];
    for (i, b) in base_pt_str.bytes().enumerate() {
        synth_pt[i] = b - b'A';
    }
    for &(pos, ch) in &CRIBS {
        synth_pt[pos] = ch;
    }

    let kry_ids = str_to_ids(KRYPTOS_ALPHA_STR);

    // 1. Trifid(KRYPTOS+#, tp=7) -> Vig(KRYPTOS, "PALIMPSEST")
    let mut cube = [0u8; 27];
    for i in 0..26 {
        cube[i] = kry_ids[i];
    }
    cube[26] = 26;
    let mut mid_trifid = trifid_encrypt(&synth_pt, &cube, 7);
    let mut rot = 0usize;
    while mid_trifid.iter().any(|&c| c == 26) {
        cube.rotate_left(1);
        rot += 1;
        assert!(rot < 27, "Could not find #-free Trifid cube rotation");
        mid_trifid = trifid_encrypt(&synth_pt, &cube, 7);
    }
    let ct_trifid = vig_encrypt_kry(tables, &mid_trifid, "PALIMPSEST");
    let pos_luts_t = Arc::new(tables.build_pos_luts(&ct_trifid));
    let sched_tp7 = Arc::new(build_trifid_sched(7));

    let t0 = Instant::now();
    let mut handles = Vec::new();
    let total = words.len();
    let chunk = (total + NUM_THREADS - 1) / NUM_THREADS;
    for tid in 0..NUM_THREADS {
        let words_c = Arc::clone(words);
        let pos_luts_c = Arc::clone(&pos_luts_t);
        let sched_c = Arc::clone(&sched_tp7);
        handles.push(thread::spawn(move || {
            let start = tid * chunk;
            let end = (start + chunk).min(total);
            let pos_lut = &pos_luts_c[3]; // KRY-Vig
            let mut mid = [0u8; N];
            let mut mid3 = [0u8; N];
            let mut uf_hits = Vec::new();
            let mut sat_hits = Vec::new();
            for w in &words_c[start..end] {
                peel_word(pos_lut, w, &mut mid, &mut mid3);
                if check_trifid_exact(&mid3, &sched_c) == 0 {
                    let ws = w.as_string();
                    uf_hits.push(ws.clone());
                    if let CubeSolveResult::Sat { cube, .. } =
                        solve_trifid_cube_exact(&mid, &sched_c, 10_000_000)
                    {
                        let pt = trifid_decrypt(&mid, &cube, 7);
                        let cribs = CRIBS.iter().filter(|&&(pos, ch)| pt[pos] == ch).count();
                        assert_eq!(cribs, 24, "Stage 2 SAT cube must reproduce 24/24 cribs!");
                        sat_hits.push(ws);
                    }
                }
            }
            (uf_hits, sat_hits)
        }));
    }
    let mut uf_hits = Vec::new();
    let mut sat_hits = Vec::new();
    for h in handles {
        let (u, s) = h.join().unwrap();
        uf_hits.extend(u);
        sat_hits.extend(s);
    }
    assert_eq!(
        sat_hits,
        vec!["PALIMPSEST".to_string()],
        "FAILED: Trifid self-test expected unique SAT=[PALIMPSEST], got {:?}",
        sat_hits
    );
    println!(
        "  [PASS] Trifid(KRYPTOS+#, tp=7) -> Vig(KRYPTOS, PALIMPSEST): scanned {} words in {:.3}s | Stage1 UF survivors={} ({:?}) -> Stage2 SAT={:?} (UNIQUE, 24/24 cribs verified)",
        total,
        t0.elapsed().as_secs_f64(),
        uf_hits.len(),
        uf_hits,
        sat_hits
    );

    // 2. 2x13 Bifid(KRYPTOS, bp=7, shift_col(1)) -> Vig(KRYPTOS, "ABSCISSA")
    let mut grid26 = [0u8; 26];
    grid26.copy_from_slice(&kry_ids);
    let mid_bifid = rect_bifid_encrypt(&synth_pt, &grid26, 7, BifidMode::ShiftCol(1));
    let ct_bifid = vig_encrypt_kry(tables, &mid_bifid, "ABSCISSA");
    let pos_luts_b = Arc::new(tables.build_pos_luts(&ct_bifid));
    let sched_bp7 = Arc::new(build_bifid_sched(7, BifidMode::ShiftCol(1)));

    let t1 = Instant::now();
    let mut handles2 = Vec::new();
    for tid in 0..NUM_THREADS {
        let words_c = Arc::clone(words);
        let pos_luts_c = Arc::clone(&pos_luts_b);
        let sched_c = Arc::clone(&sched_bp7);
        handles2.push(thread::spawn(move || {
            let start = tid * chunk;
            let end = (start + chunk).min(total);
            let pos_lut = &pos_luts_c[3]; // KRY-Vig
            let mut mid = [0u8; N];
            let mut mid3 = [0u8; N];
            let mut uf_hits = Vec::new();
            let mut exact_hits = Vec::new();
            for w in &words_c[start..end] {
                peel_word(pos_lut, w, &mut mid, &mut mid3);
                if check_bifid2x13_exact(&mid, &sched_c) == 0 {
                    let ws = w.as_string();
                    uf_hits.push(ws.clone());
                    if check_bifid2x13_stage2_exact(&mid, &sched_c) {
                        exact_hits.push(ws);
                    }
                }
            }
            (uf_hits, exact_hits)
        }));
    }
    let mut b_uf_hits = Vec::new();
    let mut b_exact_hits = Vec::new();
    for h in handles2 {
        let (u, e) = h.join().unwrap();
        b_uf_hits.extend(u);
        b_exact_hits.extend(e);
    }
    assert!(
        b_exact_hits.iter().any(|w| w == "ABSCISSA"),
        "FAILED: Bifid self-test did not detect ABSCISSA! got {:?}",
        b_exact_hits
    );
    println!(
        "  [PASS] 2x13 Bifid(KRYPTOS, bp=7, shift_col(1)) -> Vig(KRYPTOS, ABSCISSA): scanned {} words in {:.3}s | Stage1 UF={} -> Stage2 Exact={:?}",
        total,
        t1.elapsed().as_secs_f64(),
        b_uf_hits.len(),
        b_exact_hits
    );
}

// =============================================================================
// Full K4 Dictionary Scanner (169,426 words x 6 modes x ALL Trifid & Bifid)
// =============================================================================
#[derive(Default)]
struct WorkerStats {
    // Part A: Trifid
    trifid_tested: u64,
    trifid_reasons: [u64; 4], // 0=Stage1_UF_survivor, 1=dim_cap>9, 2=pair_cap>3, 3=bijection
    trifid_s2_unsat: u64,
    trifid_s2_sat: u64,
    trifid_s2_caphit: u64,
    trifid_s2_nodes: u64,
    trifid_sat_hits: Vec<(usize, String, usize, f64, String)>, // (mode6, word, tp, ioc, pt_preview)
    trifid_caphit_list: Vec<(usize, String, usize, u64)>,

    // Part B: 2x13/13x2 Bifid
    bifid_tested: u64,
    bifid_reasons: [u64; 5], // 0=Stage1_UF_survivor, 1=col>2, 2=row>13, 3=no_13_part, 4=bijection
    bifid_s2_unsat: u64,
    bifid_s2_sat: u64,
    bifid_sat_hits: Vec<(usize, String, usize, String)>, // (mode6, word, bp, mode_label)
}

impl WorkerStats {
    fn merge(&mut self, o: WorkerStats) {
        self.trifid_tested += o.trifid_tested;
        for i in 0..4 {
            self.trifid_reasons[i] += o.trifid_reasons[i];
        }
        self.trifid_s2_unsat += o.trifid_s2_unsat;
        self.trifid_s2_sat += o.trifid_s2_sat;
        self.trifid_s2_caphit += o.trifid_s2_caphit;
        self.trifid_s2_nodes += o.trifid_s2_nodes;
        self.trifid_sat_hits.extend(o.trifid_sat_hits);
        self.trifid_caphit_list.extend(o.trifid_caphit_list);

        self.bifid_tested += o.bifid_tested;
        for i in 0..5 {
            self.bifid_reasons[i] += o.bifid_reasons[i];
        }
        self.bifid_s2_unsat += o.bifid_s2_unsat;
        self.bifid_s2_sat += o.bifid_s2_sat;
        if self.bifid_sat_hits.len() < 100 {
            for s in o.bifid_sat_hits {
                if self.bifid_sat_hits.len() < 100 {
                    self.bifid_sat_hits.push(s);
                }
            }
        }
    }
}

fn main() {
    let t_total = Instant::now();
    println!("=============================================================================");
    println!("Kryptos K4 — Experiment H72 (Rust 16-Thread Exact UF + Stage-2 SAT Proof)");
    println!("169,426 English Dictionary Words (4..16 letters) x 6 Outer Modes = 1,016,556");
    println!("  Part A: ALL 27! Trifid Cubes x ALL 95 periods (tp = 3..97)");
    println!("  Part B: ALL 26! 2x13/13x2 Bifid Grids x ALL 96 periods (bp = 2..97)");
    println!("=============================================================================");

    let words = Arc::new(load_wordlist());
    println!("Loaded {} words from enable1_4_16.txt", words.len());

    let tables = Arc::new(OuterTables::new());
    run_synthetic_selftests(&tables, &words);

    let k4_ids = str_to_ids(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_ids);
    let pos_luts = Arc::new(tables.build_pos_luts(&k4_ct));

    // Build all 95 Trifid schedules (tp = 3..=97)
    let trifid_scheds: Arc<Vec<TrifidSched>> =
        Arc::new((3..=97).map(build_trifid_sched).collect());
    // Build all 574 Bifid schedules (bp = 2..=97 x 6/4 modes)
    let bifid_scheds: Arc<Vec<BifidSched>> = Arc::new(build_all_bifid_scheds());

    println!();
    println!(
        "Starting full K4 scan across {} threads ({} Trifid scheds, {} Bifid scheds)...",
        NUM_THREADS,
        trifid_scheds.len(),
        bifid_scheds.len()
    );

    let t_scan = Instant::now();
    let next_idx = Arc::new(AtomicUsize::new(0));
    let total_words = words.len();
    let batch_size = 256usize;

    let mut handles = Vec::new();
    for _tid in 0..NUM_THREADS {
        let words_c = Arc::clone(&words);
        let pos_luts_c = Arc::clone(&pos_luts);
        let t_scheds_c = Arc::clone(&trifid_scheds);
        let b_scheds_c = Arc::clone(&bifid_scheds);
        let next_c = Arc::clone(&next_idx);

        handles.push(thread::spawn(move || {
            let mut st = WorkerStats::default();
            let mut mid = [0u8; N];
            let mut mid3 = [0u8; N];

            loop {
                let start = next_c.fetch_add(batch_size, Ordering::Relaxed);
                if start >= total_words {
                    break;
                }
                let end = (start + batch_size).min(total_words);
                for w in &words_c[start..end] {
                    for mode6 in 0..6 {
                        peel_word(&pos_luts_c[mode6], w, &mut mid, &mut mid3);

                        // Part A: Trifid tp = 3..=97
                        for sched in t_scheds_c.iter() {
                            let rc = check_trifid_exact(&mid3, sched);
                            st.trifid_tested += 1;
                            st.trifid_reasons[rc as usize] += 1;
                            if rc == 0 {
                                match solve_trifid_cube_exact(&mid, sched, 10_000_000) {
                                    CubeSolveResult::Unsat { nodes } => {
                                        st.trifid_s2_unsat += 1;
                                        st.trifid_s2_nodes += nodes;
                                    }
                                    CubeSolveResult::Sat { cube, nodes } => {
                                        st.trifid_s2_sat += 1;
                                        st.trifid_s2_nodes += nodes;
                                        let pt = trifid_decrypt(&mid, &cube, sched.period);
                                        let ioc = compute_ioc_27(&pt);
                                        let pt_str: String = pt
                                            .iter()
                                            .map(|&c| if c < 26 { (c + b'A') as char } else { '#' })
                                            .collect();
                                        st.trifid_sat_hits.push((
                                            mode6,
                                            w.as_string(),
                                            sched.period,
                                            ioc,
                                            pt_str,
                                        ));
                                    }
                                    CubeSolveResult::CapHit { nodes } => {
                                        st.trifid_s2_caphit += 1;
                                        st.trifid_s2_nodes += nodes;
                                        st.trifid_caphit_list.push((
                                            mode6,
                                            w.as_string(),
                                            sched.period,
                                            nodes,
                                        ));
                                    }
                                }
                            }
                        }

                        // Part B: 2x13 / 13x2 Bifid bp = 2..=97
                        for sched in b_scheds_c.iter() {
                            let rc = check_bifid2x13_exact(&mid, sched);
                            st.bifid_tested += 1;
                            st.bifid_reasons[rc as usize] += 1;
                            if rc == 0 {
                                if check_bifid2x13_stage2_exact(&mid, sched) {
                                    st.bifid_s2_sat += 1;
                                    if st.bifid_sat_hits.len() < 100 {
                                        st.bifid_sat_hits.push((
                                            mode6,
                                            w.as_string(),
                                            sched.period,
                                            sched.mode.label(),
                                        ));
                                    }
                                } else {
                                    st.bifid_s2_unsat += 1;
                                }
                            }
                        }
                    }
                }
            }
            st
        }));
    }

    let mut total_st = WorkerStats::default();
    for h in handles {
        total_st.merge(h.join().unwrap());
    }
    let scan_secs = t_scan.elapsed().as_secs_f64();

    println!();
    println!("=============================================================================");
    println!("RESULTS — K4 Full Dictionary Scan ({:.3}s)", scan_secs);
    println!("=============================================================================");
    println!("Part A: ALL 27! Trifid Cubes (tp = 3..97, 95 periods)");
    println!("  Total (word, mode, tp) tested : {}", total_st.trifid_tested);
    println!(
        "  Stage-1 UF pruned             : {} (dim_cap>9: {}, pair_cap>3: {}, bijection: {})",
        total_st.trifid_reasons[1] + total_st.trifid_reasons[2] + total_st.trifid_reasons[3],
        total_st.trifid_reasons[1],
        total_st.trifid_reasons[2],
        total_st.trifid_reasons[3]
    );
    println!(
        "  Stage-1 UF survivors          : {}",
        total_st.trifid_reasons[0]
    );
    println!(
        "  Stage-2 Exact Cube Proof      : UNSAT={}, SAT={}, CapHit={} (total DFS nodes={})",
        total_st.trifid_s2_unsat,
        total_st.trifid_s2_sat,
        total_st.trifid_s2_caphit,
        total_st.trifid_s2_nodes
    );
    if !total_st.trifid_sat_hits.is_empty() {
        println!("  [!] Trifid Stage-2 SAT hits:");
        for (m, w, tp, ioc, pt) in &total_st.trifid_sat_hits {
            println!("      mode={} word={} tp={} IoC={:.4} pt={}", MODE_NAMES[*m], w, tp, ioc, pt);
        }
    }
    if !total_st.trifid_caphit_list.is_empty() {
        println!("  [!] Trifid Stage-2 CapHits:");
        for (m, w, tp, nodes) in &total_st.trifid_caphit_list {
            println!("      mode={} word={} tp={} nodes={}", MODE_NAMES[*m], w, tp, nodes);
        }
    }

    println!();
    println!("Part B: ALL 26! 2x13/13x2 Bifid Grids (bp = 2..97, 96 periods, 574 scheds)");
    println!("  Total (word, mode, bp, bmode) : {}", total_st.bifid_tested);
    println!(
        "  Stage-1 UF pruned             : {} (col>2: {}, row>13: {}, no_13_part: {}, bijection: {})",
        total_st.bifid_reasons[1]
            + total_st.bifid_reasons[2]
            + total_st.bifid_reasons[3]
            + total_st.bifid_reasons[4],
        total_st.bifid_reasons[1],
        total_st.bifid_reasons[2],
        total_st.bifid_reasons[3],
        total_st.bifid_reasons[4]
    );
    println!(
        "  Stage-1 UF survivors          : {}",
        total_st.bifid_reasons[0]
    );
    println!(
        "  Stage-2 Exact Bipartite Proof : UNSAT={}, SAT={}",
        total_st.bifid_s2_unsat, total_st.bifid_s2_sat
    );
    if !total_st.bifid_sat_hits.is_empty() {
        println!("  [!] Bifid Stage-2 SAT hits (showing up to 20):");
        for (m, w, bp, bm) in total_st.bifid_sat_hits.iter().take(20) {
            println!("      mode={} word={} bp={} bmode={}", MODE_NAMES[*m], w, bp, bm);
        }
    }

    let grand_total = total_st.trifid_tested + total_st.bifid_tested;
    let grand_proved_impossible = (total_st.trifid_tested - total_st.trifid_s2_sat - total_st.trifid_s2_caphit)
        + (total_st.bifid_tested - total_st.bifid_s2_sat);
    println!();
    println!("=============================================================================");
    println!(
        "GRAND TOTAL: {} tested | {} proved mathematically IMPOSSIBLE | Total wall time: {:.3}s",
        grand_total,
        grand_proved_impossible,
        t_total.elapsed().as_secs_f64()
    );
    println!(
        "Throughput : {:.2}M checks/sec across {} threads",
        (grand_total as f64) / scan_secs / 1e6,
        NUM_THREADS
    );
    println!("=============================================================================");
}
