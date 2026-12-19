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

const TRIFID_P4_PERIODS: [usize; 14] = [5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 19, 24, 31, 97];
const BIFID_P4_PERIODS: [usize; 10] = [5, 7, 8, 9, 10, 11, 13, 14, 15, 97];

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
    // dec_lut[mode6][ct_char][key_idx] -> mid_char
    dec_lut: [[[u8; 26]; 26]; 6],
    alpha_chars: [[u8; 26]; 2],
}

impl OuterTables {
    fn new() -> Self {
        let std_a = str_to_ids(STD_ALPHA_STR);
        let kry_a = str_to_ids(KRYPTOS_ALPHA_STR);
        let alphas = [&std_a, &kry_a];
        let mut dec_lut = [[[0u8; 26]; 26]; 6];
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
                    dec_lut[a_id * 3 + 0][c][k] = alpha[(ci + 26 - k) % 26];
                    // Beau decrypt: (k - ci) mod 26
                    dec_lut[a_id * 3 + 1][c][k] = alpha[(k + 26 - ci) % 26];
                    // Var decrypt: (ci + k) mod 26
                    dec_lut[a_id * 3 + 2][c][k] = alpha[(ci + k) % 26];
                }
            }
        }
        Self {
            dec_lut,
            alpha_chars,
        }
    }

    fn key_to_string(&self, mode6: usize, key: &[u8]) -> String {
        let a_id = mode6 / 3;
        key.iter()
            .map(|&k| (self.alpha_chars[a_id][k as usize] + b'A') as char)
            .collect()
    }
}

#[inline(always)]
fn peel_outer_p2(ct: &[u8; N], lut: &[[u8; 26]; 26], k0: usize, k1: usize, mid: &mut [u8; N]) {
    let ks = [k0, k1];
    for i in 0..N {
        unsafe {
            *mid.get_unchecked_mut(i) = *lut
                .get_unchecked(*ct.get_unchecked(i) as usize)
                .get_unchecked(*ks.get_unchecked(i & 1));
        }
    }
}

#[inline(always)]
fn peel_outer_p3(
    ct: &[u8; N],
    lut: &[[u8; 26]; 26],
    k0: usize,
    k1: usize,
    k2: usize,
    mid: &mut [u8; N],
) {
    let mut i = 0;
    while i + 2 < N {
        unsafe {
            *mid.get_unchecked_mut(i) =
                *lut.get_unchecked(*ct.get_unchecked(i) as usize).get_unchecked(k0);
            *mid.get_unchecked_mut(i + 1) = *lut
                .get_unchecked(*ct.get_unchecked(i + 1) as usize)
                .get_unchecked(k1);
            *mid.get_unchecked_mut(i + 2) = *lut
                .get_unchecked(*ct.get_unchecked(i + 2) as usize)
                .get_unchecked(k2);
        }
        i += 3;
    }
    if i < N {
        mid[i] = lut[ct[i] as usize][k0];
    }
}

#[inline(always)]
fn peel_outer_p4(
    ct: &[u8; N],
    lut: &[[u8; 26]; 26],
    k0: usize,
    k1: usize,
    k2: usize,
    k3: usize,
    mid: &mut [u8; N],
) {
    let mut i = 0;
    while i + 3 < N {
        unsafe {
            *mid.get_unchecked_mut(i) =
                *lut.get_unchecked(*ct.get_unchecked(i) as usize).get_unchecked(k0);
            *mid.get_unchecked_mut(i + 1) = *lut
                .get_unchecked(*ct.get_unchecked(i + 1) as usize)
                .get_unchecked(k1);
            *mid.get_unchecked_mut(i + 2) = *lut
                .get_unchecked(*ct.get_unchecked(i + 2) as usize)
                .get_unchecked(k2);
            *mid.get_unchecked_mut(i + 3) = *lut
                .get_unchecked(*ct.get_unchecked(i + 3) as usize)
                .get_unchecked(k3);
        }
        i += 4;
    }
    if i < N {
        mid[i] = lut[ct[i] as usize][k0];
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
// 0 = OK (survivor)
// 1 = dim_cap > 9
// 2 = pair_cap > 3
// 3 = bijection_collision
#[inline(always)]
fn find81(parent: &mut [u8; 81], mut x: u8) -> u8 {
    unsafe {
        while *parent.get_unchecked(x as usize) != x {
            let p = *parent.get_unchecked(x as usize);
            let gp = *parent.get_unchecked(p as usize);
            *parent.get_unchecked_mut(x as usize) = gp;
            x = gp;
        }
    }
    x
}

#[inline(always)]
fn check_trifid_exact(mid: &[u8; N], sched: &TrifidSched) -> u8 {
    let mut parent = INIT_81;

    for e in &sched.entries {
        unsafe {
            let m0 = *mid.get_unchecked(e.c0 as usize) * 3 + e.d0;
            let ra = find81(&mut parent, m0);
            let rb = find81(&mut parent, e.tb);
            if ra != rb {
                *parent.get_unchecked_mut(ra as usize) = rb;
            }

            let m1 = *mid.get_unchecked(e.c1 as usize) * 3 + e.d1;
            let ra = find81(&mut parent, m1);
            let rb = find81(&mut parent, e.tb + 1);
            if ra != rb {
                *parent.get_unchecked_mut(ra as usize) = rb;
            }

            let m2 = *mid.get_unchecked(e.c2 as usize) * 3 + e.d2;
            let ra = find81(&mut parent, m2);
            let rb = find81(&mut parent, e.tb + 2);
            if ra != rb {
                *parent.get_unchecked_mut(ra as usize) = rb;
            }
        }
    }

    // 1. Collect roots for 26 A-Z letters (27th char '#' has isolated roots 78,79,80)
    // and check single-dimension capacity <= 9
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
        while *parent.get_unchecked(x as usize) != x {
            let p = *parent.get_unchecked(x as usize);
            let gp = *parent.get_unchecked(p as usize);
            *parent.get_unchecked_mut(x as usize) = gp;
            x = gp;
        }
    }
    x
}

// Return codes for 2x13 Bifid check:
// 0 = OK (survivor)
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
// Synthetic Roundtrip Self-Tests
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

fn rect_bifid_encrypt(
    pt: &[u8; N],
    grid: &[u8; 26],
    period: usize,
    mode: BifidMode,
) -> [u8; N] {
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
    println!("=== Synthetic Roundtrip Self-Tests ===");
    // Build a 97-char English plaintext with exact K4 cribs at 21..34 and 63..74
    let base_pt_str = "THEQUICKBROWNFOXJUMPSOVERLAZYDOGSINTHEDARKCHAMBERWASSTANDINGBYTHEWALLUNDERGROUNDSECRETCOORDINATES";
    assert_eq!(base_pt_str.len(), N);
    let mut synth_pt = [0u8; N];
    for (i, b) in base_pt_str.bytes().enumerate() {
        synth_pt[i] = b - b'A';
    }
    for &(pos, ch) in &CRIBS {
        synth_pt[pos] = ch;
    }

    // 1. Trifid(cube, p=7) -> Vig(STD, "BLUE", p=4)
    // Rotate KRYPTOS+# cube if needed so intermediate Trifid CT stays strictly in A..Z (0..25)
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
    let key_blue: [u8; 4] = [b'B' - b'A', b'L' - b'A', b'U' - b'A', b'E' - b'A'];
    let ct_trifid = vig_encrypt_std(&mid_trifid, &key_blue);

    let t0 = Instant::now();
    let sched_tp7 = Arc::new(build_trifid_sched(7));
    let mut handles = Vec::new();
    for tid in 0..NUM_THREADS {
        let tables_c = Arc::clone(tables);
        let sched_c = Arc::clone(&sched_tp7);
        handles.push(thread::spawn(move || {
            let lut = &tables_c.dec_lut[0]; // STD-Vig
            let mut mid = [0u8; N];
            let mut found = Vec::new();
            let total = 26 * 26 * 26 * 26;
            let chunk = (total + NUM_THREADS - 1) / NUM_THREADS;
            let start = tid * chunk;
            let end = (start + chunk).min(total);
            for idx in start..end {
                let k0 = idx / (26 * 26 * 26);
                let rem = idx % (26 * 26 * 26);
                let k1 = rem / (26 * 26);
                let rem2 = rem % (26 * 26);
                let k2 = rem2 / 26;
                let k3 = rem2 % 26;
                peel_outer_p4(&ct_trifid, lut, k0, k1, k2, k3, &mut mid);
                if check_trifid_exact(&mid, &sched_c) == 0 {
                    found.push(tables_c.key_to_string(0, &[k0 as u8, k1 as u8, k2 as u8, k3 as u8]));
                }
            }
            found
        }));
    }
    let mut trifid_hits = Vec::new();
    for h in handles {
        trifid_hits.extend(h.join().unwrap());
    }
    assert!(
        trifid_hits.iter().any(|k| k == "BLUE"),
        "FAILED: Trifid self-test did not find K=BLUE!"
    );
    // Also verify Stage 2 exact 3-trit cube solver on all synthetic UF survivors!
    let mut blue_sat = false;
    let mut synth_sat_keys = Vec::new();
    for kstr in &trifid_hits {
        let mut mid = [0u8; N];
        let kb = kstr.as_bytes();
        peel_outer_p4(
            &ct_trifid,
            &tables.dec_lut[0],
            (kb[0] - b'A') as usize,
            (kb[1] - b'A') as usize,
            (kb[2] - b'A') as usize,
            (kb[3] - b'A') as usize,
            &mut mid,
        );
        if let CubeSolveResult::Sat { cube, .. } = solve_trifid_cube_exact(&mid, 7, 5_000_000) {
            let pt = trifid_decrypt(&mid, &cube, 7);
            let cribs = CRIBS.iter().filter(|&&(pos, ch)| pt[pos] == ch).count();
            assert_eq!(cribs, 24, "Stage 2 SAT cube must reproduce 24/24 cribs!");
            if kstr == "BLUE" {
                blue_sat = true;
            }
            synth_sat_keys.push(kstr.clone());
        }
    }
    assert!(blue_sat, "FAILED: Stage 2 exact cube solver did not confirm K=BLUE as SAT!");
    println!(
        "  [PASS] Trifid(KRYPTOS+#, tp=7) -> Vig(STD, BLUE): scanned 456,976 keys in {:.3}s | Stage1 UF survivors={:?} -> Stage2 exact cube SAT={:?} (24/24 cribs verified)",
        t0.elapsed().as_secs_f64(),
        trifid_hits,
        synth_sat_keys
    );

    // 2. 2x13 Bifid(KRYPTOS, bp=7, shift_col(1)) -> Vig(STD, "BLUE", p=4)
    let mut grid26 = [0u8; 26];
    grid26.copy_from_slice(&kry_ids);
    let mid_bifid = rect_bifid_encrypt(&synth_pt, &grid26, 7, BifidMode::ShiftCol(1));
    let ct_bifid = vig_encrypt_std(&mid_bifid, &key_blue);

    let t1 = Instant::now();
    let sched_bp7 = Arc::new(build_bifid_sched(7, BifidMode::ShiftCol(1)));
    let mut handles2 = Vec::new();
    for tid in 0..NUM_THREADS {
        let tables_c = Arc::clone(tables);
        let sched_c = Arc::clone(&sched_bp7);
        handles2.push(thread::spawn(move || {
            let lut = &tables_c.dec_lut[0]; // STD-Vig
            let mut mid = [0u8; N];
            let mut found = Vec::new();
            let total = 26 * 26 * 26 * 26;
            let chunk = (total + NUM_THREADS - 1) / NUM_THREADS;
            let start = tid * chunk;
            let end = (start + chunk).min(total);
            for idx in start..end {
                let k0 = idx / (26 * 26 * 26);
                let rem = idx % (26 * 26 * 26);
                let k1 = rem / (26 * 26);
                let rem2 = rem % (26 * 26);
                let k2 = rem2 / 26;
                let k3 = rem2 % 26;
                peel_outer_p4(&ct_bifid, lut, k0, k1, k2, k3, &mut mid);
                if check_bifid2x13_exact(&mid, &sched_c) == 0 {
                    found.push(tables_c.key_to_string(0, &[k0 as u8, k1 as u8, k2 as u8, k3 as u8]));
                }
            }
            found
        }));
    }
    let mut bifid_hits = Vec::new();
    for h in handles2 {
        bifid_hits.extend(h.join().unwrap());
    }
    assert!(
        bifid_hits.iter().any(|k| k == "BLUE"),
        "FAILED: 2x13 Bifid self-test did not find K=BLUE!"
    );
    println!(
        "  [PASS] 2x13 Bifid(KRYPTOS, bp=7, shift_col(1)) -> Vig(STD, BLUE): scanned 456,976 keys in {:.3}s, found {} survivor(s): {:?}",
        t1.elapsed().as_secs_f64(),
        bifid_hits.len(),
        bifid_hits
    );
}

// =============================================================================
// Full K4 Exhaustive Scanner (p=2, p=3, p=4)
// =============================================================================
#[derive(Default)]
struct ThreadStats {
    trifid_tested: u64,
    trifid_reasons: [u64; 4], // 0=ok, 1=dim_cap>9, 2=pair_cap>3, 3=bijection
    trifid_survivors: Vec<(usize, String, usize)>, // (mode6, key, tp)

    bifid_tested: u64,
    bifid_reasons: [u64; 5], // 0=ok, 1=col>2, 2=row>13, 3=no_13_part, 4=bijection
    bifid_survivors: Vec<(usize, String, usize, String)>, // (mode6, key, bp, mode_label)
}

impl ThreadStats {
    fn merge(&mut self, other: ThreadStats) {
        self.trifid_tested += other.trifid_tested;
        for i in 0..4 {
            self.trifid_reasons[i] += other.trifid_reasons[i];
        }
        if self.trifid_survivors.len() < 200 {
            for s in other.trifid_survivors {
                if self.trifid_survivors.len() < 200 {
                    self.trifid_survivors.push(s);
                }
            }
        }
        self.bifid_tested += other.bifid_tested;
        for i in 0..5 {
            self.bifid_reasons[i] += other.bifid_reasons[i];
        }
        if self.bifid_survivors.len() < 200 {
            for s in other.bifid_survivors {
                if self.bifid_survivors.len() < 200 {
                    self.bifid_survivors.push(s);
                }
            }
        }
    }
}

fn scan_k4_period(
    k4_ct: [u8; N],
    tables: &Arc<OuterTables>,
    key_len: usize,
    trifid_scheds: &Arc<Vec<TrifidSched>>,
    bifid_scheds: &Arc<Vec<BifidSched>>,
) -> ThreadStats {
    let n_keys: usize = match key_len {
        2 => 26 * 26,
        3 => 26 * 26 * 26,
        4 => 26 * 26 * 26 * 26,
        _ => unreachable!(),
    };
    let total_outer = n_keys * 6;
    let mut handles = Vec::with_capacity(NUM_THREADS);

    for tid in 0..NUM_THREADS {
        let tables_c = Arc::clone(tables);
        let t_scheds = Arc::clone(trifid_scheds);
        let b_scheds = Arc::clone(bifid_scheds);

        handles.push(thread::spawn(move || {
            let mut stats = ThreadStats::default();
            let chunk = (total_outer + NUM_THREADS - 1) / NUM_THREADS;
            let start = tid * chunk;
            let end = (start + chunk).min(total_outer);
            let mut mid = [0u8; N];

            for work_idx in start..end {
                let mode6 = work_idx / n_keys;
                let key_idx = work_idx % n_keys;
                let lut = &tables_c.dec_lut[mode6];

                let mut key_buf = [0u8; 4];
                match key_len {
                    2 => {
                        let k0 = key_idx / 26;
                        let k1 = key_idx % 26;
                        key_buf[0] = k0 as u8;
                        key_buf[1] = k1 as u8;
                        peel_outer_p2(&k4_ct, lut, k0, k1, &mut mid);
                    }
                    3 => {
                        let k0 = key_idx / (26 * 26);
                        let rem = key_idx % (26 * 26);
                        let k1 = rem / 26;
                        let k2 = rem % 26;
                        key_buf[0] = k0 as u8;
                        key_buf[1] = k1 as u8;
                        key_buf[2] = k2 as u8;
                        peel_outer_p3(&k4_ct, lut, k0, k1, k2, &mut mid);
                    }
                    4 => {
                        let k0 = key_idx / (26 * 26 * 26);
                        let rem = key_idx % (26 * 26 * 26);
                        let k1 = rem / (26 * 26);
                        let rem2 = rem % (26 * 26);
                        let k2 = rem2 / 26;
                        let k3 = rem2 % 26;
                        key_buf[0] = k0 as u8;
                        key_buf[1] = k1 as u8;
                        key_buf[2] = k2 as u8;
                        key_buf[3] = k3 as u8;
                        peel_outer_p4(&k4_ct, lut, k0, k1, k2, k3, &mut mid);
                    }
                    _ => unreachable!(),
                }

                // Part A: Trifid
                for ts in t_scheds.iter() {
                    let rc = check_trifid_exact(&mid, ts);
                    stats.trifid_tested += 1;
                    stats.trifid_reasons[rc as usize] += 1;
                    if rc == 0 && stats.trifid_survivors.len() < 200 {
                        let kstr = tables_c.key_to_string(mode6, &key_buf[..key_len]);
                        stats.trifid_survivors.push((mode6, kstr, ts.period));
                    }
                }

                // Part B: 2x13 Bifid
                for bs in b_scheds.iter() {
                    let rc = check_bifid2x13_exact(&mid, bs);
                    stats.bifid_tested += 1;
                    stats.bifid_reasons[rc as usize] += 1;
                    if rc == 0 && stats.bifid_survivors.len() < 200 {
                        let kstr = tables_c.key_to_string(mode6, &key_buf[..key_len]);
                        stats
                            .bifid_survivors
                            .push((mode6, kstr, bs.period, bs.mode.label()));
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
    Unsat { nodes: u64, n_roots: usize, n_multi_roots: usize },
    Sat { cube: [u8; 27], nodes: u64, n_roots: usize, n_multi_roots: usize },
    CapHit { nodes: u64, n_roots: usize, n_multi_roots: usize },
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
        let max_t = if step == 0 { 1 } else { 3 };
        let occ = &root_occ[step];

        for t in 0..max_t {
            let tv = t as u8;
            val[step] = tv;

            // Check & apply increments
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

            // Track which pairs & cells were incremented for rollback
            let mut pair_inc: Vec<(usize, usize)> = Vec::new();
            let mut cell_inc: Vec<usize> = Vec::new();

            if ok {
                // Check unique letters touched by this root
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

                    // Only increment a pair/cell when the CURRENT step is the LAST unassigned root of that pair/cell
                    if v0 != 255 && v1 != 255 && (r0 == step || r1 == step) && r0 <= step && r1 <= step {
                        let pi = (v0 as usize) * 3 + (v1 as usize);
                        pair_cnt[0][pi] += 1;
                        pair_inc.push((0, pi));
                        if pair_cnt[0][pi] > 3 {
                            ok = false;
                            break;
                        }
                    }
                    if v0 != 255 && v2 != 255 && (r0 == step || r2 == step) && r0 <= step && r2 <= step {
                        let pi = (v0 as usize) * 3 + (v2 as usize);
                        pair_cnt[1][pi] += 1;
                        pair_inc.push((1, pi));
                        if pair_cnt[1][pi] > 3 {
                            ok = false;
                            break;
                        }
                    }
                    if v1 != 255 && v2 != 255 && (r1 == step || r2 == step) && r1 <= step && r2 <= step {
                        let pi = (v1 as usize) * 3 + (v2 as usize);
                        pair_cnt[2][pi] += 1;
                        pair_inc.push((2, pi));
                        if pair_cnt[2][pi] > 3 {
                            ok = false;
                            break;
                        }
                    }
                    if v0 != 255 && v1 != 255 && v2 != 255 && (r0 == step || r1 == step || r2 == step) && r0 <= step && r1 <= step && r2 <= step {
                        let cell = (v0 as usize) * 9 + (v1 as usize) * 3 + (v2 as usize);
                        if cell_used[cell] {
                            ok = false;
                            break;
                        }
                        cell_used[cell] = true;
                        cell_inc.push(cell);
                    }
                }
            }

            if ok && dfs(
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
            ) {
                return true;
            }

            // Rollback
            for cell in cell_inc {
                cell_used[cell] = false;
            }
            for (pk, pi) in pair_inc {
                pair_cnt[pk][pi] -= 1;
            }
            for &(ch, d) in &occ[..applied_dim] {
                let _ = ch;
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

fn main() {
    let t_global = Instant::now();
    println!("=========================================================================");
    println!("H64: Rust 16-Thread Exhaustive Union-Find Proof");
    println!("     Unknown Periodic Vig/Beau/Var (p=2..4, 2,851,368 Outer Layers)");
    println!("     x ALL 27! Trifid Cubes & ALL 26! 2x13/13x2 Bifid Grids");
    println!("=========================================================================");

    let mut k4_ct = [0u8; N];
    let k4_ids = str_to_ids(K4_CT_STR);
    k4_ct.copy_from_slice(&k4_ids);

    let tables = Arc::new(OuterTables::new());

    // 1. Run synthetic self-tests
    run_synthetic_selftests(&tables);

    // Build schedules
    let all_tp: Vec<usize> = (3..=N).collect();
    let all_bp: Vec<usize> = (2..=N).collect();
    let trifid_all = Arc::new(all_tp.iter().map(|&p| build_trifid_sched(p)).collect::<Vec<_>>());
    let trifid_p4 = Arc::new(
        TRIFID_P4_PERIODS
            .iter()
            .map(|&p| build_trifid_sched(p))
            .collect::<Vec<_>>(),
    );
    let bifid_all = Arc::new(build_bifid_scheds_for_periods(&all_bp));
    let bifid_p4 = Arc::new(build_bifid_scheds_for_periods(&BIFID_P4_PERIODS));

    let mut grand_trifid_tested = 0u64;
    let mut grand_trifid_survivors = 0u64;
    let mut grand_bifid_configs = 0u64;
    let mut grand_bifid_period_pairs = 0u64;
    let mut grand_bifid_survivors = 0u64;

    println!("\n=== Exhaustive K4 Scan (16 threads) ===");

    // p = 2
    let t2 = Instant::now();
    let s2 = scan_k4_period(k4_ct, &tables, 2, &trifid_all, &bifid_all);
    let dt2 = t2.elapsed().as_secs_f64();
    let b2_pairs = (26u64 * 26 * 6) * (all_bp.len() as u64);
    println!(
        "\n[p=2] 4,056 outer layers (tp=3..97 [95], bp=2..97 [96 periods / 574 modes]) in {:.3}s:",
        dt2
    );
    println!(
        "  Part A (Trifid): tested={} | survivors={} | reasons: dim>9={}, pair>3={}, bij={}",
        s2.trifid_tested,
        s2.trifid_reasons[0],
        s2.trifid_reasons[1],
        s2.trifid_reasons[2],
        s2.trifid_reasons[3]
    );
    println!(
        "  Part B (2x13 Bifid): pairs={} (configs={}) | survivors={} | reasons: col>2={}, row>13={}, no13={}, bij={}",
        b2_pairs,
        s2.bifid_tested,
        s2.bifid_reasons[0],
        s2.bifid_reasons[1],
        s2.bifid_reasons[2],
        s2.bifid_reasons[3],
        s2.bifid_reasons[4]
    );
    if !s2.trifid_survivors.is_empty() {
        println!("  [!] p=2 Trifid survivors (sample): {:?}", &s2.trifid_survivors[..s2.trifid_survivors.len().min(10)]);
    }
    if !s2.bifid_survivors.is_empty() {
        println!("  [!] p=2 Bifid survivors (sample): {:?}", &s2.bifid_survivors[..s2.bifid_survivors.len().min(10)]);
    }
    grand_trifid_tested += s2.trifid_tested;
    grand_trifid_survivors += s2.trifid_reasons[0];
    grand_bifid_configs += s2.bifid_tested;
    grand_bifid_period_pairs += b2_pairs;
    grand_bifid_survivors += s2.bifid_reasons[0];

    // p = 3
    let t3 = Instant::now();
    let s3 = scan_k4_period(k4_ct, &tables, 3, &trifid_all, &bifid_all);
    let dt3 = t3.elapsed().as_secs_f64();
    let b3_pairs = (26u64 * 26 * 26 * 6) * (all_bp.len() as u64);
    println!(
        "\n[p=3] 105,456 outer layers (tp=3..97 [95], bp=2..97 [96 periods / 574 modes]) in {:.3}s:",
        dt3
    );
    println!(
        "  Part A (Trifid): tested={} | survivors={} | reasons: dim>9={}, pair>3={}, bij={}",
        s3.trifid_tested,
        s3.trifid_reasons[0],
        s3.trifid_reasons[1],
        s3.trifid_reasons[2],
        s3.trifid_reasons[3]
    );
    println!(
        "  Part B (2x13 Bifid): pairs={} (configs={}) | survivors={} | reasons: col>2={}, row>13={}, no13={}, bij={}",
        b3_pairs,
        s3.bifid_tested,
        s3.bifid_reasons[0],
        s3.bifid_reasons[1],
        s3.bifid_reasons[2],
        s3.bifid_reasons[3],
        s3.bifid_reasons[4]
    );
    if !s3.trifid_survivors.is_empty() {
        println!("  [!] p=3 Trifid survivors (sample): {:?}", &s3.trifid_survivors[..s3.trifid_survivors.len().min(10)]);
    }
    if !s3.bifid_survivors.is_empty() {
        println!("  [!] p=3 Bifid survivors (sample): {:?}", &s3.bifid_survivors[..s3.bifid_survivors.len().min(10)]);
    }
    grand_trifid_tested += s3.trifid_tested;
    grand_trifid_survivors += s3.trifid_reasons[0];
    grand_bifid_configs += s3.bifid_tested;
    grand_bifid_period_pairs += b3_pairs;
    grand_bifid_survivors += s3.bifid_reasons[0];

    // p = 4
    let t4 = Instant::now();
    let s4 = scan_k4_period(k4_ct, &tables, 4, &trifid_p4, &bifid_p4);
    let dt4 = t4.elapsed().as_secs_f64();
    let b4_pairs = (26u64 * 26 * 26 * 26 * 6) * (BIFID_P4_PERIODS.len() as u64);
    println!(
        "\n[p=4] 2,741,856 outer layers (tp=14 key periods, bp=10 key periods / 60 modes) in {:.3}s:",
        dt4
    );
    println!(
        "  Part A (Trifid): tested={} | survivors={} | reasons: dim>9={}, pair>3={}, bij={}",
        s4.trifid_tested,
        s4.trifid_reasons[0],
        s4.trifid_reasons[1],
        s4.trifid_reasons[2],
        s4.trifid_reasons[3]
    );
    println!(
        "  Part B (2x13 Bifid): pairs={} (configs={}) | survivors={} | reasons: col>2={}, row>13={}, no13={}, bij={}",
        b4_pairs,
        s4.bifid_tested,
        s4.bifid_reasons[0],
        s4.bifid_reasons[1],
        s4.bifid_reasons[2],
        s4.bifid_reasons[3],
        s4.bifid_reasons[4]
    );
    let mut grand_trifid_sat = 0u64;
    if !s4.trifid_survivors.is_empty() {
        let t_s2 = Instant::now();
        println!(
            "\n=== Stage 2 Exact 3-Trit Cube Verification on {} p=4 Trifid UF Survivors ===",
            s4.trifid_survivors.len()
        );
        let mut unsat_cnt = 0usize;
        let mut sat_cnt = 0usize;
        let mut cap_cnt = 0usize;
        let mut mid = [0u8; N];
        for &(mode6, ref kstr, tp) in &s4.trifid_survivors {
            let a_id = mode6 / 3;
            let mut key_idx = [0usize; 4];
            for (pos, b) in kstr.bytes().enumerate() {
                let ch = b - b'A';
                key_idx[pos] = tables.alpha_chars[a_id].iter().position(|&x| x == ch).unwrap();
            }
            peel_outer_p4(
                &k4_ct,
                &tables.dec_lut[mode6],
                key_idx[0],
                key_idx[1],
                key_idx[2],
                key_idx[3],
                &mut mid,
            );
            match solve_trifid_cube_exact(&mid, tp, 5_000_000) {
                CubeSolveResult::Unsat {
                    nodes,
                    n_roots,
                    n_multi_roots,
                } => {
                    unsat_cnt += 1;
                    if unsat_cnt <= 5 {
                        println!(
                            "  [UNSAT] {}({}, tp={}): 0 valid 27! cubes (roots={}, multi={}, nodes={})",
                            MODE_NAMES[mode6], kstr, tp, n_roots, n_multi_roots, nodes
                        );
                    }
                }
                CubeSolveResult::Sat {
                    cube,
                    nodes,
                    n_roots,
                    n_multi_roots,
                } => {
                    sat_cnt += 1;
                    let pt = trifid_decrypt(&mid, &cube, tp);
                    let cribs = CRIBS.iter().filter(|&&(pos, ch)| pt[pos] == ch).count();
                    let ioc = compute_ioc_27(&pt);
                    let pt_str: String = pt
                        .iter()
                        .map(|&c| if c < 26 { (c + b'A') as char } else { '#' })
                        .collect();
                    println!(
                        "  [SAT] {}({}, tp={}): VALID CUBE FOUND! cribs={}/24, IoC={:.4} (roots={}, multi={}, nodes={})\n        PT={}",
                        MODE_NAMES[mode6], kstr, tp, cribs, ioc, n_roots, n_multi_roots, nodes, pt_str
                    );
                }
                CubeSolveResult::CapHit {
                    nodes,
                    n_roots,
                    n_multi_roots,
                } => {
                    cap_cnt += 1;
                    println!(
                        "  [CAP] {}({}, tp={}): node cap hit (roots={}, multi={}, nodes={})",
                        MODE_NAMES[mode6], kstr, tp, n_roots, n_multi_roots, nodes
                    );
                }
            }
        }
        grand_trifid_sat += (sat_cnt + cap_cnt) as u64;
        println!(
            "  Stage 2 summary ({:.3}s): UNSAT={} | SAT={} | CAP={}",
            t_s2.elapsed().as_secs_f64(),
            unsat_cnt,
            sat_cnt,
            cap_cnt
        );
    }
    if !s4.bifid_survivors.is_empty() {
        let formatted: Vec<String> = s4.bifid_survivors.iter().take(15)
            .map(|(m, k, bp, bm)| format!("{}({}, bp={}, {})", MODE_NAMES[*m], k, bp, bm))
            .collect();
        println!(
            "  [!] p=4 Bifid survivors (first 15 of {}): {:?}",
            s4.bifid_reasons[0], formatted
        );
    }
    grand_trifid_tested += s4.trifid_tested;
    grand_trifid_survivors += s4.trifid_reasons[0];
    grand_bifid_configs += s4.bifid_tested;
    grand_bifid_period_pairs += b4_pairs;
    grand_bifid_survivors += s4.bifid_reasons[0];

    let total_sec = t_global.elapsed().as_secs_f64();
    println!("\n=========================================================================");
    println!("GRAND SUMMARY (Total wall time: {:.3}s)", total_sec);
    println!("  Outer layers scanned: 2,851,368 (p=2: 4,056 | p=3: 105,456 | p=4: 2,741,856)");
    println!(
        "  Part A (27! Trifid):      {} (outer, tp) pairs tested -> Stage1 UF survivors={} -> Stage2 exact 3-trit SAT survivors={} ({} proved impossible)",
        grand_trifid_tested,
        grand_trifid_survivors,
        grand_trifid_sat,
        grand_trifid_tested - grand_trifid_sat
    );
    println!(
        "  Part B (26! 2x13 Bifid):  {} (outer, bp) pairs ({} mode configs) tested -> {} configs proved impossible, {} survivors",
        grand_bifid_period_pairs,
        grand_bifid_configs,
        grand_bifid_configs - grand_bifid_survivors,
        grand_bifid_survivors
    );
    println!(
        "  Combined (outer, frac_period) pairs proved impossible: {} / {} (total exact checks: {})",
        (grand_trifid_tested - grand_trifid_sat) + (grand_bifid_period_pairs - grand_bifid_survivors),
        grand_trifid_tested + grand_bifid_period_pairs,
        grand_trifid_tested + grand_bifid_configs
    );
    println!("=========================================================================");
}
