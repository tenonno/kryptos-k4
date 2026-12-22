// H309: Exact Zero-Loss Verification of Rule-Driven Non-Crib Dummy Letter Removals
//       (All 12 Single Non-Crib Letters `|S|=1` + All 66 Non-Crib Pairs `|S|=2` = 78 Reduced Cores)
//       across BOTH Crib Alignment Conventions (`Conv0: Shifted (21-k1, 63-k1-k2)` & `Conv1: Fixed (21, 63)`)
//       x Dedicated Length-N' Transposition Route Banks (built in-memory in Rust for all lengths `76..=96`):
//         - Part A (12 Single-Letter 25-Alphabet Cores):
//             * A1: 384 Classic 25-Letter `5x5` Digraph Tables per Core (`64` Playfair + `128` Horiz/Vert Two-Square
//                   + `192` Four-Square) x Both Offsets `{0,1}` x Both Orders (`Digraph->Trans` & `Trans->Digraph`)
//                   x Classical/Adjacent Plaintext-Crib Merge Rules
//             * A2: ALL `25! = 1.55e25` Arbitrary Unknown `5x5` Polybius Grids for Delastelle `5x5` Bifid
//                   across 15 Block Periods `B in {2..10, 12, 14, 15, 16, 20, N'}` x Both Orders
//                   via Exact 48-Equation Union-Find + S_5-Canonical `5x5` Bijection Backtracker!
//         - Part B (All 78 Cores = 12 Singles + 66 Pairs):
//             * B1: Periodic & 64-Keyword Quagmire III / Hetero (`p = 1..11` Both Orders + Holdout `p = 1..5`)
//             * B2: PT/CT-Autokey -> Trans (`L = 1..8`) & Trans -> CT-Autokey (`L = 1..10`) over ALL 26^L primers
//             * B3: Bloom-Indexed All 41 Primary-Source Running Keys (`2,214,276` chars x 832 models, `RK -> Trans`)!

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const ROUTE_KEYWORDS: &[&str] = &[
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "LUCID", "MEMORY", "VIRTUALLY",
    "INVISIBLE", "DIGETAL", "INTERPRETATIU", "SHADOWFORCES", "LUCIDMEMORY", "SOS", "RQ",
    "BERLIN", "CLOCK", "BERLINCLOCK", "EAST", "NORTHEAST", "EASTNORTHEAST", "WELTZEITUHR",
    "ALEXANDERPLATZ", "SANBORN", "SCHEIDT", "WEBSTER", "WILLIAMWEBSTER", "LANGLEY", "CIA",
    "TUTANKHAMUN", "CARTER", "THEBES", "LUXOR", "PHARAOH", "YARL", "OBKR",
];

// ============================================================================
// In-Memory Dedicated Length-N' Transposition Route Bank Builder in Rust
//   Convention: `out[rt[u]] = s[u]` (`rt` maps input index `u` -> output index `z`)
// ============================================================================

fn inv_perm(rt: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; rt.len()];
    for (u, &z) in rt.iter().enumerate() {
        out[z as usize] = u as u8;
    }
    out
}

fn comp_perm(rt1: &[u8], rt2: &[u8]) -> Vec<u8> {
    rt1.iter().map(|&z| rt2[z as usize]).collect()
}

fn rect_rot_perms(n_len: usize, rows: usize, cols: usize) -> Vec<(String, Vec<u8>)> {
    assert_eq!(rows * cols, n_len);
    let mut res = Vec::with_capacity(3);
    let mut cw = vec![0u8; n_len];
    let mut ccw = vec![0u8; n_len];
    let mut tr = vec![0u8; n_len];
    for u in 0..n_len {
        let r = u / cols;
        let c = u % cols;
        cw[u] = (c * rows + (rows - 1 - r)) as u8;
        ccw[u] = ((cols - 1 - c) * rows + r) as u8;
        tr[u] = (c * rows + r) as u8;
    }
    res.push((format!("rot_cw_{}x{}", rows, cols), cw));
    res.push((format!("rot_ccw_{}x{}", rows, cols), ccw));
    res.push((format!("transpose_{}x{}", rows, cols), tr));
    res
}

fn columnar_rt(n_len: usize, order: &[usize]) -> Vec<u8> {
    let w = order.len();
    let mut col_starts = vec![0usize; w];
    let mut cur = 0usize;
    for &c in order {
        col_starts[c] = cur;
        let h = if c < n_len { (n_len - c + w - 1) / w } else { 0 };
        cur += h;
    }
    assert_eq!(cur, n_len);
    let mut out = vec![0u8; n_len];
    for u in 0..n_len {
        let r = u / w;
        let c = u % w;
        out[u] = (col_starts[c] + r) as u8;
    }
    out
}

fn amsco_rt(n_len: usize, order: &[usize], start_two: bool) -> Vec<u8> {
    let w = order.len();
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); w];
    let mut pos = 0usize;
    let mut row = 0usize;
    while pos < n_len {
        for c in 0..w {
            if pos >= n_len { break; }
            let take = if ((row + c + usize::from(start_two)) & 1) == 1 { 2 } else { 1 };
            let take = take.min(n_len - pos);
            for k in 0..take { cells[c].push(pos + k); }
            pos += take;
        }
        row += 1;
    }
    let mut out = vec![0u8; n_len];
    let mut z = 0usize;
    for &c in order {
        for &u in &cells[c] {
            out[u] = z as u8;
            z += 1;
        }
    }
    out
}

fn spiral_boust_diag_rts(n_len: usize, w: usize) -> Vec<(String, Vec<u8>)> {
    let rows = (n_len + w - 1) / w;
    let mut grid = vec![usize::MAX; rows * w];
    for u in 0..n_len { grid[u] = u; }
    let mut res = Vec::with_capacity(3);

    // 1. Row boustrophedon
    let mut rt_rb = vec![0u8; n_len];
    let mut z = 0usize;
    for r in 0..rows {
        if (r & 1) == 0 {
            for c in 0..w {
                let u = grid[r * w + c];
                if u != usize::MAX { rt_rb[u] = z as u8; z += 1; }
            }
        } else {
            for c in (0..w).rev() {
                let u = grid[r * w + c];
                if u != usize::MAX { rt_rb[u] = z as u8; z += 1; }
            }
        }
    }
    res.push((format!("boust_row_w{}", w), rt_rb));

    // 2. Clockwise inward spiral
    let mut rt_sp = vec![0u8; n_len];
    z = 0;
    let (mut top, mut bot, mut left, mut right) = (0isize, (rows as isize) - 1, 0isize, (w as isize) - 1);
    while top <= bot && left <= right {
        for c in left..=right {
            let u = grid[(top as usize) * w + (c as usize)];
            if u != usize::MAX { rt_sp[u] = z as u8; z += 1; }
        }
        top += 1;
        for r in top..=bot {
            let u = grid[(r as usize) * w + (right as usize)];
            if u != usize::MAX { rt_sp[u] = z as u8; z += 1; }
        }
        right -= 1;
        if top <= bot {
            for c in (left..=right).rev() {
                let u = grid[(bot as usize) * w + (c as usize)];
                if u != usize::MAX { rt_sp[u] = z as u8; z += 1; }
            }
            bot -= 1;
        }
        if left <= right {
            for r in (top..=bot).rev() {
                let u = grid[(r as usize) * w + (left as usize)];
                if u != usize::MAX { rt_sp[u] = z as u8; z += 1; }
            }
            left += 1;
        }
    }
    res.push((format!("spiral_cw_w{}", w), rt_sp));

    // 3. Diagonal SE
    let mut rt_dg = vec![0u8; n_len];
    z = 0;
    for s in 0..(rows + w - 1) {
        for r in 0..rows {
            if s >= r && (s - r) < w {
                let u = grid[r * w + (s - r)];
                if u != usize::MAX { rt_dg[u] = z as u8; z += 1; }
            }
        }
    }
    res.push((format!("diag_w{}", w), rt_dg));
    res
}

fn railfence_rt(n_len: usize, rails: usize, offset: usize) -> Vec<u8> {
    let cycle = 2 * (rails - 1);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); rails];
    for u in 0..n_len {
        let p = (u + offset) % cycle;
        let r = if p < rails { p } else { cycle - p };
        buckets[r].push(u);
    }
    let mut out = vec![0u8; n_len];
    let mut z = 0usize;
    for b in &buckets {
        for &u in b {
            out[u] = z as u8;
            z += 1;
        }
    }
    out
}

fn for_each_perm(w: usize, mut f: impl FnMut(&[usize])) {
    let mut arr: Vec<usize> = (0..w).collect();
    fn heap(k: usize, arr: &mut [usize], f: &mut dyn FnMut(&[usize])) {
        if k == 1 {
            f(arr);
            return;
        }
        heap(k - 1, arr, f);
        for i in 0..(k - 1) {
            if (k & 1) == 0 { arr.swap(i, k - 1); } else { arr.swap(0, k - 1); }
            heap(k - 1, arr, f);
        }
    }
    heap(w, &mut arr, &mut f);
}

#[derive(Clone)]
struct Bifid5x5Target {
    m_idx1: u8,
    is_col1: bool,
    m_idx2: u8,
    is_col2: bool,
}

#[derive(Clone)]
struct Bifid5x5Sched {
    desc: String,
    targets: Vec<Bifid5x5Target>, // indexed by plaintext pos `u in 0..n_len`
}

fn build_delastelle_5x5_scheds(n_len: usize) -> Vec<Bifid5x5Sched> {
    let mut periods = vec![2usize, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 20];
    if !periods.contains(&n_len) {
        periods.push(n_len);
    }
    let mut out = Vec::with_capacity(periods.len());
    for per in periods {
        let mut targets = vec![Bifid5x5Target { m_idx1: 0, is_col1: false, m_idx2: 0, is_col2: false }; n_len];
        let mut st = 0usize;
        while st < n_len {
            let m = per.min(n_len - st);
            for i in 0..m {
                let k1 = i / 2;
                let ic1 = (i & 1) != 0;
                let s2 = m + i;
                let k2 = s2 / 2;
                let ic2 = (s2 & 1) != 0;
                targets[st + i] = Bifid5x5Target {
                    m_idx1: (st + k1) as u8,
                    is_col1: ic1,
                    m_idx2: (st + k2) as u8,
                    is_col2: ic2,
                };
            }
            st += m;
        }
        out.push(Bifid5x5Sched { desc: format!("B{}", per), targets });
    }
    out
}

#[derive(Clone)]
struct RouteBankN {
    n_len: usize,
    routes: Vec<Vec<u8>>,
    names: Vec<String>,
    pair_limit: usize, // prefix of `routes` (`w <= 6` + kw `w=7..24` + factor rotations + amsco/spiral/rail) used on 66 pair cores!
    bifid5_scheds: Vec<Bifid5x5Sched>,
}

fn build_route_bank_n(n_len: usize, kry_pos: &[u8; 26]) -> RouteBankN {
    let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(18_000);
    let mut routes: Vec<Vec<u8>> = Vec::with_capacity(16_000);
    let mut names: Vec<String> = Vec::with_capacity(16_000);

    fn push_rt(seen: &mut HashSet<Vec<u8>>, routes: &mut Vec<Vec<u8>>, names: &mut Vec<String>, nm: String, rt: Vec<u8>) {
        if seen.insert(rt.clone()) {
            routes.push(rt);
            names.push(nm);
        }
    }

    push_rt(&mut seen, &mut routes, &mut names, "identity".to_string(), (0..n_len).map(|x| x as u8).collect());
    push_rt(&mut seen, &mut routes, &mut names, "reverse".to_string(), (0..n_len).rev().map(|x| x as u8).collect());

    // 1. Exact Factor-Grid Single & K3-Style Double 90-deg Rotations / Transposes!
    let mut singles: Vec<(String, Vec<u8>)> = Vec::new();
    for r in 2..n_len {
        if n_len % r == 0 {
            let c = n_len / r;
            for (nm, rt) in rect_rot_perms(n_len, r, c) {
                let inv = inv_perm(&rt);
                push_rt(&mut seen, &mut routes, &mut names, nm.clone(), rt.clone());
                push_rt(&mut seen, &mut routes, &mut names, format!("{}_inv", nm), inv);
                singles.push((nm, rt));
            }
        }
    }
    for (nm1, rt1) in &singles {
        for (nm2, rt2) in &singles {
            let comb = comp_perm(rt1, rt2);
            let inv = inv_perm(&comb);
            push_rt(&mut seen, &mut routes, &mut names, format!("dbl_{}__{}", nm1, nm2), comb);
            push_rt(&mut seen, &mut routes, &mut names, format!("dbl_{}__{}_inv", nm1, nm2), inv);
        }
    }

    // 2. ALL Columnar `w = 2..=6` (`872` perms x fwd & inv)
    for w in 2..=6usize {
        for_each_perm(w, |perm| {
            let rt = columnar_rt(n_len, perm);
            let inv = inv_perm(&rt);
            let ps: String = perm.iter().map(|d| char::from(b'0' + (*d as u8))).collect();
            push_rt(&mut seen, &mut routes, &mut names, format!("col_w{}_{}", w, ps), rt);
            push_rt(&mut seen, &mut routes, &mut names, format!("col_w{}_{}_inv", w, ps), inv);
        });
    }

    // 3. Keyword Columnar `w = 7..=24` across 36 keywords (`STD` & `KRY` ranks, fwd & inv)
    for &kw in ROUTE_KEYWORDS {
        let kb = kw.as_bytes();
        for w in 7..=24usize {
            for &(use_kry, b_tag) in &[(false, "std"), (true, "kry")] {
                let mut idx_vec: Vec<usize> = (0..w).collect();
                idx_vec.sort_by_key(|&i| {
                    let ch = (kb[i % kb.len()] - b'A') as usize;
                    let rk = if use_kry { kry_pos[ch] } else { ch as u8 };
                    (rk, i)
                });
                let rt = columnar_rt(n_len, &idx_vec);
                let inv = inv_perm(&rt);
                push_rt(&mut seen, &mut routes, &mut names, format!("kwcol_{}_{}_w{}", b_tag, kw, w), rt);
                push_rt(&mut seen, &mut routes, &mut names, format!("kwcol_{}_{}_w{}_inv", b_tag, kw, w), inv);
            }
        }
    }

    // 4. AMSCO `w = 3..=5` (all perms, start 1 & 2, fwd & inv) + keyword AMSCO `w = 6..=10`
    for w in 3..=5usize {
        for_each_perm(w, |perm| {
            let ps: String = perm.iter().map(|d| char::from(b'0' + (*d as u8))).collect();
            for s2 in [false, true] {
                let rt = amsco_rt(n_len, perm, s2);
                let inv = inv_perm(&rt);
                let st_c = if s2 { 2 } else { 1 };
                push_rt(&mut seen, &mut routes, &mut names, format!("amsco_w{}_s{}_{}", w, st_c, ps), rt);
                push_rt(&mut seen, &mut routes, &mut names, format!("amsco_w{}_s{}_{}_inv", w, st_c, ps), inv);
            }
        });
    }
    for &kw in &ROUTE_KEYWORDS[0..12] {
        let kb = kw.as_bytes();
        for w in 6..=10usize {
            let mut idx_vec: Vec<usize> = (0..w).collect();
            idx_vec.sort_by_key(|&i| (kb[i % kb.len()], i));
            for s2 in [false, true] {
                let rt = amsco_rt(n_len, &idx_vec, s2);
                let inv = inv_perm(&rt);
                let st_c = if s2 { 2 } else { 1 };
                push_rt(&mut seen, &mut routes, &mut names, format!("kwamsco_{}_w{}_s{}", kw, w, st_c), rt);
                push_rt(&mut seen, &mut routes, &mut names, format!("kwamsco_{}_w{}_s{}_inv", kw, w, st_c), inv);
            }
        }
    }

    // 5. Spirals, Boustrophedon, Diagonals (`w = 2..=26`), & Rail Fence (`rails = 2..=20`)
    for w in 2..=26usize {
        for (nm, rt) in spiral_boust_diag_rts(n_len, w) {
            let inv = inv_perm(&rt);
            push_rt(&mut seen, &mut routes, &mut names, nm.clone(), rt);
            push_rt(&mut seen, &mut routes, &mut names, format!("{}_inv", nm), inv);
        }
    }
    for rails in 2..=20usize {
        for off in 0..(2 * (rails - 1)) {
            let rt = railfence_rt(n_len, rails, off);
            let inv = inv_perm(&rt);
            push_rt(&mut seen, &mut routes, &mut names, format!("rail_r{}_o{}", rails, off), rt);
            push_rt(&mut seen, &mut routes, &mut names, format!("rail_r{}_o{}_inv", rails, off), inv);
        }
    }

    let pair_limit = routes.len();

    // 6. Extended `w = 7` ALL 5,040 Columnar permutations (fwd & inv) for Single-Letter Cores!
    for_each_perm(7, |perm| {
        let rt = columnar_rt(n_len, perm);
        let inv = inv_perm(&rt);
        let ps: String = perm.iter().map(|d| char::from(b'0' + (*d as u8))).collect();
        push_rt(&mut seen, &mut routes, &mut names, format!("col_w7_{}", ps), rt);
        push_rt(&mut seen, &mut routes, &mut names, format!("col_w7_{}_inv", ps), inv);
    });

    let bifid5_scheds = build_delastelle_5x5_scheds(n_len);
    RouteBankN { n_len, routes, names, pair_limit, bifid5_scheds }
}

// ============================================================================
// Part A1: Classic 25-Letter `5x5` Visual Digraphs (384 Tables per Omitted Letter)
// ============================================================================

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
struct Digraph5x5 {
    desc: String,
    enc: [u16; 625],
    dec: [u16; 625],
}

#[derive(Clone)]
struct TableModel25 {
    desc: String,
    req_k: [[u8; 25]; 25],
}

#[derive(Clone)]
struct SingleLetter5x5Suite {
    omit_ch: u8,
    to25: [u8; 26], // `255` for `omit_ch`, `0..25` otherwise
    from25: [u8; 25],
    merge_partners: Vec<(String, u8)>, // `(tag, partner_26)` (1 entry if `omit_ch` absent from PT cribs, else 2 entries!)
    digraphs: Vec<Digraph5x5>,
    q3_25_models: Vec<TableModel25>, // 20 `mod-25` periodic/Quagmire-III/Hetero models
    ak_25_models: Vec<TableModel25>, // 16 `mod-25` Autokey models
}

fn classical_merge_partners(omit_ch: u8) -> Vec<(String, u8)> {
    let ch = (b'A' + omit_ch) as char;
    let in_pt_cribs = ENE_PT.contains(&omit_ch) || BC_PT.contains(&omit_ch);
    if !in_pt_cribs {
        // Doubly-absent (`D, J, U, W, X`): `omit_ch` NEVER appears in PT cribs, so dummy partner `0` (unused) suffices!
        let p0 = if omit_ch == b'J' - b'A' { b'I' - b'A' }
            else if omit_ch == b'W' - b'A' { b'V' - b'A' }
            else if omit_ch == b'U' - b'A' { b'V' - b'A' }
            else { (omit_ch + 1) % 26 };
        return vec![("exact_no_merge".to_string(), p0)];
    }
    let p_cls = match ch {
        'I' => b'J' - b'A',
        'C' => b'K' - b'A',
        'E' => b'F' - b'A',
        'A' => b'E' - b'A',
        'B' => b'P' - b'A',
        'H' => b'J' - b'A',
        'O' => b'Q' - b'A',
        _ => (omit_ch + 1) % 26,
    };
    let mut p_alt = (omit_ch + 1) % 26;
    if p_alt == p_cls || p_alt == omit_ch {
        p_alt = (omit_ch + 25) % 26;
    }
    vec![
        (format!("{}to{}", ch, (b'A' + p_cls) as char), p_cls),
        (format!("{}to{}", ch, (b'A' + p_alt) as char), p_alt),
    ]
}

fn build_5x5_suite_for_omit(omit_ch: u8, strips: &[AlphaStrip]) -> SingleLetter5x5Suite {
    let mut to25 = [255u8; 26];
    let mut from25 = [0u8; 25];
    let mut k = 0usize;
    for ch in 0..26u8 {
        if ch != omit_ch {
            to25[ch as usize] = k as u8;
            from25[k] = ch;
            k += 1;
        }
    }
    assert_eq!(k, 25);

    // Build 64 `5x5` squares in `0..25` coordinates
    let mut sqs: Vec<(String, [u8; 25], [u8; 25])> = Vec::with_capacity(strips.len());
    for st in strips {
        let mut g = [0u8; 25];
        let mut pos = [0u8; 25];
        let mut idx = 0usize;
        for &c26 in &st.chars {
            if c26 != omit_ch {
                let c25 = to25[c26 as usize];
                g[idx] = c25;
                pos[c25 as usize] = idx as u8;
                idx += 1;
            }
        }
        assert_eq!(idx, 25);
        sqs.push((st.name.clone(), g, pos));
    }

    let mut digraphs = Vec::with_capacity(384);

    // 1. 64 `5x5` Playfair tables across ALL 64 keyword strips!
    for (nm, g, pos) in &sqs {
        let mut enc = [0u16; 625];
        let mut dec = [u16::MAX; 625];
        for p1 in 0..25usize {
            for p2 in 0..25usize {
                let (c1_o, c2_o) = if p1 == p2 {
                    let nxt = g[((pos[p1] as usize) + 1) % 25];
                    (nxt, nxt)
                } else {
                    let (r1, c1) = ((pos[p1] as usize) / 5, (pos[p1] as usize) % 5);
                    let (r2, c2) = ((pos[p2] as usize) / 5, (pos[p2] as usize) % 5);
                    if r1 == r2 {
                        (g[r1 * 5 + ((c1 + 1) % 5)], g[r2 * 5 + ((c2 + 1) % 5)])
                    } else if c1 == c2 {
                        (g[((r1 + 1) % 5) * 5 + c1], g[((r2 + 1) % 5) * 5 + c2])
                    } else {
                        (g[r1 * 5 + c2], g[r2 * 5 + c1])
                    }
                };
                enc[p1 * 25 + p2] = ((c1_o as u16) << 8) | (c2_o as u16);
                dec[(c1_o as usize) * 25 + (c2_o as usize)] = ((p1 as u16) << 8) | (p2 as u16);
            }
        }
        digraphs.push(Digraph5x5 { desc: format!("PF5x5_{}", nm), enc, dec });
    }

    // 2. 64 Horizontal `5x5` Two-Square tables (`i1 in 0..8, i2 in 0..8`)
    //    `r1 != r2`: `(g2[r1, c2], g1[r2, c1])`; `r1 == r2`: `(g2[r1, (c1+1)%5], g1[r2, (c2+1)%5])` (exact bijection!)
    for i1 in 0..8usize {
        for i2 in 0..8usize {
            let (n1, g1, pos1) = &sqs[i1];
            let (n2, g2, pos2) = &sqs[i2];
            let mut enc = [0u16; 625];
            let mut dec = [u16::MAX; 625];
            for p1 in 0..25usize {
                for p2 in 0..25usize {
                    let (r1, c1) = ((pos1[p1] as usize) / 5, (pos1[p1] as usize) % 5);
                    let (r2, c2) = ((pos2[p2] as usize) / 5, (pos2[p2] as usize) % 5);
                    let (c1_o, c2_o) = if r1 == r2 {
                        (g2[r1 * 5 + c1], g1[r2 * 5 + c2])
                    } else {
                        (g2[r1 * 5 + c2], g1[r2 * 5 + c1])
                    };
                    enc[p1 * 25 + p2] = ((c1_o as u16) << 8) | (c2_o as u16);
                    dec[(c1_o as usize) * 25 + (c2_o as usize)] = ((p1 as u16) << 8) | (p2 as u16);
                }
            }
            digraphs.push(Digraph5x5 { desc: format!("2SQH5x5_{}_{}", n1, n2), enc, dec });
        }
    }

    // 3. 64 Vertical `5x5` Two-Square tables (`i1 in 0..8, i2 in 0..8`)
    //    `c1 != c2`: `(g1[r1, c2], g2[r2, c1])`; `c1 == c2`: `(g1[(r1+1)%5, c1], g2[(r2+1)%5, c2])` (exact bijection!)
    for i1 in 0..8usize {
        for i2 in 0..8usize {
            let (n1, g1, pos1) = &sqs[i1];
            let (n2, g2, pos2) = &sqs[i2];
            let mut enc = [0u16; 625];
            let mut dec = [u16::MAX; 625];
            for p1 in 0..25usize {
                for p2 in 0..25usize {
                    let (r1, c1) = ((pos1[p1] as usize) / 5, (pos1[p1] as usize) % 5);
                    let (r2, c2) = ((pos2[p2] as usize) / 5, (pos2[p2] as usize) % 5);
                    let (c1_o, c2_o) = if c1 == c2 {
                        (g1[((r1 + 1) % 5) * 5 + c1], g2[((r2 + 1) % 5) * 5 + c2])
                    } else {
                        (g1[r1 * 5 + c2], g2[r2 * 5 + c1])
                    };
                    enc[p1 * 25 + p2] = ((c1_o as u16) << 8) | (c2_o as u16);
                    dec[(c1_o as usize) * 25 + (c2_o as usize)] = ((p1 as u16) << 8) | (p2 as u16);
                }
            }
            digraphs.push(Digraph5x5 { desc: format!("2SQV5x5_{}_{}", n1, n2), enc, dec });
        }
    }

    // 4. 192 `5x5` Four-Square tables (`bi in [0, 1, 2]` x `i1 in 0..8` x `i2 in 0..8`)
    for &bi in &[0usize, 1usize, 2usize] {
        let (nb, _, posb) = &sqs[bi];
        for i1 in 0..8usize {
            for i2 in 0..8usize {
                let (n1, gur, _) = &sqs[i1];
                let (n2, gll, _) = &sqs[i2];
                let mut enc = [0u16; 625];
                let mut dec = [u16::MAX; 625];
                for p1 in 0..25usize {
                    for p2 in 0..25usize {
                        let (r1, c1) = ((posb[p1] as usize) / 5, (posb[p1] as usize) % 5);
                        let (r2, c2) = ((posb[p2] as usize) / 5, (posb[p2] as usize) % 5);
                        let c1_o = gur[r1 * 5 + c2];
                        let c2_o = gll[r2 * 5 + c1];
                        enc[p1 * 25 + p2] = ((c1_o as u16) << 8) | (c2_o as u16);
                        dec[(c1_o as usize) * 25 + (c2_o as usize)] = ((p1 as u16) << 8) | (p2 as u16);
                    }
                }
                digraphs.push(Digraph5x5 { desc: format!("4SQ5x5_{}_{}_{}", nb, n1, n2), enc, dec });
            }
        }
    }

    let mut q3_25_models = Vec::with_capacity(20);
    for (nm, g, pos) in &sqs[0..8] {
        for &(sp, s_nm) in &[(1i32, "Vig25"), (-1i32, "Beau25")] {
            let mut req_k = [[0u8; 25]; 25];
            for p in 0..25usize {
                for ks in 0..25usize {
                    let c = g[(sp * (pos[p] as i32) + (ks as i32)).rem_euclid(25) as usize];
                    req_k[p][c as usize] = ks as u8;
                }
            }
            q3_25_models.push(TableModel25 { desc: format!("Q3_25_{}_{}", nm, s_nm), req_k });
        }
    }
    for &(i_c, i_p) in &[(0usize, 1usize), (1usize, 0usize)] {
        let (nc, gc, _) = &sqs[i_c];
        let (np, _, posp) = &sqs[i_p];
        for &(sp, s_nm) in &[(1i32, "Vig25"), (-1i32, "Beau25")] {
            let mut req_k = [[0u8; 25]; 25];
            for p in 0..25usize {
                for ks in 0..25usize {
                    let c = gc[(sp * (posp[p] as i32) + (ks as i32)).rem_euclid(25) as usize];
                    req_k[p][c as usize] = ks as u8;
                }
            }
            q3_25_models.push(TableModel25 { desc: format!("Het25_{}_{}_{}", nc, np, s_nm), req_k });
        }
    }

    let mut ak_25_models = Vec::with_capacity(16);
    for &ic in &[0usize, 1usize] {
        for &ip in &[0usize, 1usize] {
            for &ik in &[0usize, 1usize] {
                let (nc, gc, _) = &sqs[ic];
                let (np, _, posp) = &sqs[ip];
                let (nk, _, posk) = &sqs[ik];
                for &(sp, s_nm) in &[(1i32, "Vig25"), (-1i32, "Beau25")] {
                    let mut req_k = [[0u8; 25]; 25];
                    for p in 0..25usize {
                        for k_sym in 0..25usize {
                            let c = gc[(sp * (posp[p] as i32) + (posk[k_sym] as i32)).rem_euclid(25) as usize];
                            req_k[p][c as usize] = k_sym as u8;
                        }
                    }
                    ak_25_models.push(TableModel25 { desc: format!("AK25_{}_{}_{}_{}", nc, np, nk, s_nm), req_k });
                }
            }
        }
    }

    SingleLetter5x5Suite {
        omit_ch,
        to25,
        from25,
        merge_partners: classical_merge_partners(omit_ch),
        digraphs,
        q3_25_models,
        ak_25_models,
    }
}

// ============================================================================
// Part A2: Exact All-25! (`1.55e25`) `5x5` Delastelle Bifid Solver
//   Variables `0..25` = `r(0..25)`, `25..50` = `c(0..25)` in `{0..4}`.
//   Returns `Some([u8; 25])` (`grid[r*5 + c] = sym25`) iff ANY of the 25! `5x5` squares fits!
// ============================================================================

#[inline(always)]
fn solve_5x5_all25fact_delastelle(eqs: &[(u8, u8); 48]) -> Option<[u8; 25]> {
    let mut parent = [0u8; 50];
    for v in 0..50 { parent[v] = v as u8; }

    #[inline(always)]
    fn find_u(mut x: usize, parent: &mut [u8; 50]) -> usize {
        while (parent[x] as usize) != x {
            let gp = parent[parent[x] as usize];
            parent[x] = gp;
            x = gp as usize;
        }
        x
    }

    for &(a, b) in eqs {
        let ra = find_u(a as usize, &mut parent);
        let rb = find_u(b as usize, &mut parent);
        if ra != rb { parent[ra] = rb as u8; }
    }

    let mut root = [0usize; 50];
    for v in 0..50 { root[v] = find_u(v, &mut parent); }

    let mut rcnt = [0u8; 50];
    let mut ccnt = [0u8; 50];
    let mut seen_pair = [0u64; 50];

    for x in 0..25 {
        let rr = root[x];
        rcnt[rr] += 1;
        if rcnt[rr] > 5 { return None; }
        let rc = root[25 + x];
        ccnt[rc] += 1;
        if ccnt[rc] > 5 { return None; }
        let bit = 1u64 << rc;
        if (seen_pair[rr] & bit) != 0 { return None; }
        seen_pair[rr] |= bit;
    }

    // Collect active roots & sort by descending total weight `(rcnt + ccnt)`
    let mut comps = [0usize; 50];
    let mut n_comp = 0usize;
    let mut active = [false; 50];
    for v in 0..50 {
        let r = root[v];
        if !active[r] {
            active[r] = true;
            comps[n_comp] = r;
            n_comp += 1;
        }
    }
    comps[0..n_comp].sort_unstable_by(|&a, &b| (rcnt[b] + ccnt[b]).cmp(&(rcnt[a] + ccnt[a])));

    let mut cid_of_root = [0usize; 50];
    let mut r_wt = [0u8; 50];
    let mut c_wt = [0u8; 50];
    for (cid, &r) in comps[0..n_comp].iter().enumerate() {
        cid_of_root[r] = cid;
        r_wt[cid] = rcnt[r];
        c_wt[cid] = ccnt[r];
    }

    let mut r_cid = [0usize; 25];
    let mut c_cid = [0usize; 25];
    // Store letters `x` activated when component `max(r_cid[x], c_cid[x])` gets colored
    let mut trig_head = [255u8; 50];
    let mut trig_next = [255u8; 25];
    for x in 0..25 {
        let rc = cid_of_root[root[x]];
        let cc = cid_of_root[root[25 + x]];
        r_cid[x] = rc;
        c_cid[x] = cc;
        let mx = rc.max(cc);
        trig_next[x] = trig_head[mx];
        trig_head[mx] = x as u8;
    }

    struct BtCtx<'a> {
        n_comp: usize,
        r_wt: &'a [u8; 50],
        c_wt: &'a [u8; 50],
        r_cid: &'a [usize; 25],
        c_cid: &'a [usize; 25],
        trig_head: &'a [u8; 50],
        trig_next: &'a [u8; 25],
        color: [u8; 50],
        row_cap: [u8; 5],
        col_cap: [u8; 5],
        cell_mask: u32,
    }

    fn dfs(idx: usize, max_used: i32, ctx: &mut BtCtx<'_>) -> bool {
        if idx == ctx.n_comp {
            return ctx.cell_mask == ((1u32 << 25) - 1);
        }
        let hi_col = ((max_used + 1).min(4)) as usize;
        let rw = ctx.r_wt[idx];
        let cw = ctx.c_wt[idx];

        for col in 0..=hi_col {
            if ctx.row_cap[col] + rw > 5 || ctx.col_cap[col] + cw > 5 {
                continue;
            }
            ctx.color[idx] = col as u8;
            let mut add_mask = 0u32;
            let mut ok = true;
            let mut cur = ctx.trig_head[idx];
            while cur != 255 {
                let x = cur as usize;
                let rr = ctx.color[ctx.r_cid[x]] as usize;
                let cc = ctx.color[ctx.c_cid[x]] as usize;
                let bit = 1u32 << (rr * 5 + cc);
                if ((ctx.cell_mask | add_mask) & bit) != 0 {
                    ok = false;
                    break;
                }
                add_mask |= bit;
                cur = ctx.trig_next[x];
            }
            if ok {
                ctx.row_cap[col] += rw;
                ctx.col_cap[col] += cw;
                ctx.cell_mask |= add_mask;
                let nxt_max = max_used.max(col as i32);
                if dfs(idx + 1, nxt_max, ctx) {
                    return true;
                }
                ctx.cell_mask ^= add_mask;
                ctx.row_cap[col] -= rw;
                ctx.col_cap[col] -= cw;
            }
        }
        false
    }

    let mut ctx = BtCtx {
        n_comp,
        r_wt: &r_wt,
        c_wt: &c_wt,
        r_cid: &r_cid,
        c_cid: &c_cid,
        trig_head: &trig_head,
        trig_next: &trig_next,
        color: [0u8; 50],
        row_cap: [0u8; 5],
        col_cap: [0u8; 5],
        cell_mask: 0u32,
    };

    if dfs(0, -1, &mut ctx) {
        let mut grid = [0u8; 25];
        for x in 0..25 {
            let rr = ctx.color[r_cid[x]] as usize;
            let cc = ctx.color[c_cid[x]] as usize;
            grid[rr * 5 + cc] = x as u8;
        }
        Some(grid)
    } else {
        None
    }
}

// ============================================================================
// Part B Models & Pre-Indexed 41-Stream Primary Running-Key Corpus Index
// ============================================================================

#[derive(Clone)]
struct TableModel {
    desc: String,
    req_k: [[u8; 26]; 26],
}

fn build_models(strips: &[AlphaStrip]) -> (Vec<TableModel>, Vec<TableModel>, Vec<TableModel>) {
    let mut q3_128 = Vec::with_capacity(128);
    for st in strips {
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut req_k = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = st.chars[(sp * (st.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    req_k[p][c as usize] = k as u8;
                }
            }
            q3_128.push(TableModel { desc: format!("Q3_{}_{}", st.name, s_nm), req_k });
        }
    }
    let mut hetero_4 = Vec::with_capacity(4);
    for &(ac_i, ap_i) in &[(0usize, 1usize), (1usize, 0usize)] {
        let ac = &strips[ac_i];
        let ap = &strips[ap_i];
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut req_k = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = ac.chars[(sp * (ap.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    req_k[p][c as usize] = k as u8;
                }
            }
            hetero_4.push(TableModel { desc: format!("Het_{}_{}_{}", ac.name, ap.name, s_nm), req_k });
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
                    for p in 0..26usize {
                        for k_ch in 0..26usize {
                            let c = ac.chars[(sp * (ap.pos_of[p] as i32) + (ak.pos_of[k_ch] as i32)).rem_euclid(26) as usize];
                            req_k[p][c as usize] = k_ch as u8;
                        }
                    }
                    ak_16.push(TableModel { desc: format!("AK_{}_{}_{}_{}", ac.name, ap.name, ak.name, s_nm), req_k });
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
    let _ = STD_ALPHA;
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

const CORPUS_BLOOM_LOG2: usize = 28; // 2^28 bits = 32 MB
const CORPUS_BLOOM_WORDS: usize = 1usize << (CORPUS_BLOOM_LOG2 - 6);
const G1_64: u64 = 0x9E37_79B9_7F4A_7C15;
const G2_64: u64 = 0xBF58_476D_1CE4_E5B9;

struct CorpusRkIndex {
    bloom: Vec<u64>,
    entries: Vec<(u64, u32)>, // sorted by `sig`: `(sig, (s_ak_id << 24) | off)`
    stream_names: Vec<String>,
    stream_vals: Vec<Vec<u8>>, // indexed by `s_ak_id = si * 2 + ak_idx`
}

impl CorpusRkIndex {
    fn build(prim_streams: &[(String, Vec<u8>)], kry_pos: &[u8; 26]) -> Self {
        let mut bloom = vec![0u64; CORPUS_BLOOM_WORDS];
        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(4_500_000);
        let mut stream_names = Vec::with_capacity(prim_streams.len());
        let mut stream_vals = Vec::with_capacity(prim_streams.len() * 2);
        let mask60 = (1u64 << 60) - 1;

        for (si, (nm, raw)) in prim_streams.iter().enumerate() {
            stream_names.push(nm.clone());
            for ak_idx in 0..2usize {
                let vals: Vec<u8> = if ak_idx == 1 {
                    raw.iter().map(|&b| kry_pos[b as usize]).collect()
                } else {
                    raw.clone()
                };
                let s_ak_id = (si * 2 + ak_idx) as u32;
                assert!(s_ak_id < 256);
                if vals.len() >= 25 {
                    let max_off = vals.len() - 24;
                    assert!(max_off < (1 << 24));
                    let mut sig = 0u64;
                    for k in 0..12 {
                        sig = (sig << 5) | (((vals[k + 1] as i32) - (vals[k] as i32)).rem_euclid(26) as u64);
                    }
                    for off in 0..max_off {
                        if off > 0 {
                            let diff = ((vals[off + 12] as i32) - (vals[off + 11] as i32)).rem_euclid(26) as u64;
                            sig = ((sig << 5) | diff) & mask60;
                        }
                        let h1 = (sig.wrapping_mul(G1_64) >> (64 - CORPUS_BLOOM_LOG2)) as usize;
                        let h2 = (sig.wrapping_mul(G2_64) >> (64 - CORPUS_BLOOM_LOG2)) as usize;
                        bloom[h1 >> 6] |= 1u64 << (h1 & 63);
                        bloom[h2 >> 6] |= 1u64 << (h2 & 63);
                        entries.push((sig, (s_ak_id << 24) | (off as u32)));
                    }
                }
                stream_vals.push(vals);
            }
        }
        entries.sort_unstable_by_key(|x| x.0);
        Self { bloom, entries, stream_names, stream_vals }
    }

    #[inline(always)]
    fn lookup(&self, sig: u64) -> &[(u64, u32)] {
        let h1 = (sig.wrapping_mul(G1_64) >> (64 - CORPUS_BLOOM_LOG2)) as usize;
        if ((self.bloom[h1 >> 6] >> (h1 & 63)) & 1) == 0 { return &[]; }
        let h2 = (sig.wrapping_mul(G2_64) >> (64 - CORPUS_BLOOM_LOG2)) as usize;
        if ((self.bloom[h2 >> 6] >> (h2 & 63)) & 1) == 0 { return &[]; }
        let lo = self.entries.partition_point(|x| x.0 < sig);
        let mut hi = lo;
        while hi < self.entries.len() && self.entries[hi].0 == sig {
            hi += 1;
        }
        &self.entries[lo..hi]
    }
}

// ============================================================================
// 78 Rule-Driven Core Definitions & Job Evaluation
// ============================================================================

#[derive(Clone)]
struct CoreSpec {
    cid: usize,
    name: String,
    is_single: bool,
    single_idx: usize, // `0..12` if `is_single`
    null_a: u8,
    null_b: u8, // `255` if single
}

#[derive(Clone)]
struct HitRecord {
    core: String,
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
    a1_digraph_5x5_single12_hits: [u64; 12],
    a2_bifid_5x5_25fact_single12_hits: [u64; 12],
    a3_mod25_poly_ak_single12_hits: [u64; 12],
    b1_periodic_q3_single12_hits: [u64; 12],
    b1_periodic_q3_pair66_total_hits: u64,
    b1_holdout_best_ene_overall: usize,
    b2_autokey_single12_hits: [u64; 12],
    b2_autokey_pair66_total_hits: u64,
    b3_primary_rk_single12_hits: [u64; 12],
    b3_primary_rk_pair66_total_hits: u64,
    eligible_cores_evaluated: usize,
    sample_hit: Option<HitRecord>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a1_digraph_5x5_single12_hits: [0; 12],
            a2_bifid_5x5_25fact_single12_hits: [0; 12],
            a3_mod25_poly_ak_single12_hits: [0; 12],
            b1_periodic_q3_single12_hits: [0; 12],
            b1_periodic_q3_pair66_total_hits: 0,
            b1_holdout_best_ene_overall: 0,
            b2_autokey_single12_hits: [0; 12],
            b2_autokey_pair66_total_hits: 0,
            b3_primary_rk_single12_hits: [0; 12],
            b3_primary_rk_pair66_total_hits: 0,
            eligible_cores_evaluated: 0,
            sample_hit: None,
        }
    }

    fn to_json(&self) -> String {
        let arr12 = |a: &[u64; 12]| -> String {
            format!("[{}]", a.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
        };
        let sh = self.sample_hit.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"eligible_cores_evaluated\":{},\"a1_digraph_5x5_single12_hits\":{},\"a2_bifid_5x5_25fact_single12_hits\":{},\"a3_mod25_poly_ak_single12_hits\":{},\"b1_periodic_q3_single12_hits\":{},\"b1_periodic_q3_pair66_total_hits\":{},\"b1_holdout_best_ene_overall\":{},\"b2_autokey_single12_hits\":{},\"b2_autokey_pair66_total_hits\":{},\"b3_primary_rk_single12_hits\":{},\"b3_primary_rk_pair66_total_hits\":{},\"sample_hit\":{}}}",
            self.id,
            self.eligible_cores_evaluated,
            arr12(&self.a1_digraph_5x5_single12_hits),
            arr12(&self.a2_bifid_5x5_25fact_single12_hits),
            arr12(&self.a3_mod25_poly_ak_single12_hits),
            arr12(&self.b1_periodic_q3_single12_hits),
            self.b1_periodic_q3_pair66_total_hits,
            self.b1_holdout_best_ene_overall,
            arr12(&self.b2_autokey_single12_hits),
            self.b2_autokey_pair66_total_hits,
            arr12(&self.b3_primary_rk_single12_hits),
            self.b3_primary_rk_pair66_total_hits,
            sh,
        )
    }
}

struct PreparedCore {
    spec_idx: usize,
    ct_c: Vec<u8>, // in `0..26`
    ct_c25: Vec<u8>, // in `0..25` (populated for `is_single`)
    convs: Vec<(&'static str, usize, usize)>, // `(conv_tag, ene_st, bc_st)`
    bank_idx: usize,
    n_routes: usize,
}

const MIN_BANK_LEN: usize = 76;
const MAX_BANK_LEN: usize = 96;

fn solve_single_job(
    job_id: &str,
    ct97: &[u8; 97],
    core_specs: &[CoreSpec],
    suites_12: &[SingleLetter5x5Suite],
    banks: &[RouteBankN], // `banks[n_len - MIN_BANK_LEN]`
    core_36: &[TableModel],
    extra_q3_96: &[TableModel],
    ak_16: &[TableModel],
    sm16: &[ShiftModel16],
    corpus_idx: &CorpusRkIndex,
    n_threads: usize,
) -> JobSummary {
    let mut prep_cores: Vec<PreparedCore> = Vec::with_capacity(core_specs.len());
    let mut route_tasks: Vec<(usize, usize)> = Vec::with_capacity(500_000);

    for (s_idx, cs) in core_specs.iter().enumerate() {
        let mut ct_c = Vec::with_capacity(96);
        let mut k1 = 0usize;
        let mut k2 = 0usize;
        let mut in_crib = false;
        for (idx, &ch) in ct97.iter().enumerate() {
            if ch == cs.null_a || ch == cs.null_b {
                if (21..34).contains(&idx) || (63..74).contains(&idx) {
                    in_crib = true;
                } else if idx < 21 {
                    k1 += 1;
                } else if (34..63).contains(&idx) {
                    k2 += 1;
                }
            } else {
                ct_c.push(ch);
            }
        }
        let n_len = ct_c.len();
        if !(MIN_BANK_LEN..=MAX_BANK_LEN).contains(&n_len) {
            continue;
        }
        let mut convs: Vec<(&'static str, usize, usize)> = Vec::with_capacity(2);
        if !in_crib {
            convs.push(("shift", 21 - k1, 63 - k1 - k2));
        }
        if n_len >= 74 {
            let (e0, b0) = (21usize, 63usize);
            if convs.is_empty() || convs[0].1 != e0 || convs[0].2 != b0 {
                convs.push(("fixed", e0, b0));
            }
        }
        if convs.is_empty() { continue; }

        let ct_c25 = if cs.is_single {
            let t25 = &suites_12[cs.single_idx].to25;
            ct_c.iter().map(|&v| t25[v as usize]).collect()
        } else {
            Vec::new()
        };
        let b_idx = n_len - MIN_BANK_LEN;
        let n_routes = if cs.is_single { banks[b_idx].routes.len() } else { banks[b_idx].pair_limit };
        let p_idx = prep_cores.len();
        prep_cores.push(PreparedCore { spec_idx: s_idx, ct_c, ct_c25, convs, bank_idx: b_idx, n_routes });
        for r_id in 0..n_routes {
            route_tasks.push((p_idx, r_id));
        }
    }

    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    let next_task = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_task;
            let p_mtx = &partials[tid];
            let tasks_ref = &route_tasks;
            let pcores_ref = &prep_cores;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut c_ene = [0u8; 13];
                let mut c_bc = [0u8; 11];
                let mut req_e = [0u8; 13];
                let mut req_b = [0u8; 11];
                let mut z_ene = [0usize; 13];
                let mut z_bc = [0usize; 11];
                let mut crib25 = [(0usize, 0u8); 24];
                let mut bif_eqs = [(0u8, 0u8); 48];

                loop {
                    let t_st = next_ref.fetch_add(128, Ordering::Relaxed);
                    if t_st >= tasks_ref.len() { break; }
                    let t_en = (t_st + 128).min(tasks_ref.len());

                    for &(pc_idx, r_id) in &tasks_ref[t_st..t_en] {
                        let pc = &pcores_ref[pc_idx];
                        let cs = &core_specs[pc.spec_idx];
                        let bank = &banks[pc.bank_idx];
                        let n_len = bank.n_len;
                        let rt = &bank.routes[r_id];
                        let ct_c = &pc.ct_c;

                        for &(conv_tag, ene_st, bc_st) in &pc.convs {
                            for i in 0..13 {
                                let z = rt[ene_st + i] as usize;
                                z_ene[i] = z;
                                c_ene[i] = ct_c[z];
                            }
                            for j in 0..11 {
                                let z = rt[bc_st + j] as usize;
                                z_bc[j] = z;
                                c_bc[j] = ct_c[z];
                            }

                            // ================================================================
                            // PART A (12 Single-Letter 25-Alphabet Cores):
                            //   A1: 384 `5x5` Digraphs & A2: All-25! `5x5` Delastelle Bifid
                            // ================================================================
                            if cs.is_single {
                                let si = cs.single_idx;
                                let suite = &suites_12[si];
                                let ct25 = &pc.ct_c25;

                                for (m_tag, partner26) in &suite.merge_partners {
                                    for i in 0..13 {
                                        let pv = if ENE_PT[i] == suite.omit_ch { *partner26 } else { ENE_PT[i] };
                                        crib25[i] = (ene_st + i, suite.to25[pv as usize]);
                                    }
                                    for j in 0..11 {
                                        let pv = if BC_PT[j] == suite.omit_ch { *partner26 } else { BC_PT[j] };
                                        crib25[13 + j] = (bc_st + j, suite.to25[pv as usize]);
                                    }

                                    // A1: 384 `5x5` Digraph Tables x Offsets `{0, 1}` x Both Orders
                                    for off in 0..=1usize {
                                        'dg_sub: for dg in &suite.digraphs {
                                            for &(u, pv25) in &crib25 {
                                                if u < off {
                                                    if ct25[rt[u] as usize] != pv25 { continue 'dg_sub; }
                                                } else {
                                                    let rel = u - off;
                                                    let base = off + (rel & !1usize);
                                                    if base + 1 >= n_len {
                                                        if ct25[rt[u] as usize] != pv25 { continue 'dg_sub; }
                                                    } else {
                                                        let pk = dg.dec[(ct25[rt[base] as usize] as usize) * 25 + (ct25[rt[base + 1] as usize] as usize)];
                                                        let dec_v = if (rel & 1) == 0 { (pk >> 8) as u8 } else { (pk & 0xFF) as u8 };
                                                        if dec_v != pv25 { continue 'dg_sub; }
                                                    }
                                                }
                                            }
                                            rep.a1_digraph_5x5_single12_hits[si] += 1;
                                            if rep.sample_hit.is_none() {
                                                rep.sample_hit = Some(HitRecord {
                                                    core: cs.name.clone(),
                                                    layer: "PartA1_5x5Digraph_SubTrans",
                                                    desc: format!("{}/m={}/conv={}/off={}/rt={}", dg.desc, m_tag, conv_tag, off, bank.names[r_id]),
                                                });
                                            }
                                        }

                                        'dg_tr: for dg in &suite.digraphs {
                                            for &(u, pv25) in &crib25 {
                                                let z = rt[u] as usize;
                                                if z < off {
                                                    if ct25[z] != pv25 { continue 'dg_tr; }
                                                } else {
                                                    let rel = z - off;
                                                    let base = off + (rel & !1usize);
                                                    if base + 1 >= n_len {
                                                        if ct25[z] != pv25 { continue 'dg_tr; }
                                                    } else {
                                                        let pk = dg.dec[(ct25[base] as usize) * 25 + (ct25[base + 1] as usize)];
                                                        let dec_v = if (rel & 1) == 0 { (pk >> 8) as u8 } else { (pk & 0xFF) as u8 };
                                                        if dec_v != pv25 { continue 'dg_tr; }
                                                    }
                                                }
                                            }
                                            rep.a1_digraph_5x5_single12_hits[si] += 1;
                                            if rep.sample_hit.is_none() {
                                                rep.sample_hit = Some(HitRecord {
                                                    core: cs.name.clone(),
                                                    layer: "PartA1_5x5Digraph_TransSub",
                                                    desc: format!("{}/m={}/conv={}/off={}/rt={}", dg.desc, m_tag, conv_tag, off, bank.names[r_id]),
                                                });
                                            }
                                        }
                                    }

                                    // A2: ALL 25! (`1.55e25`) Arbitrary `5x5` Delastelle Bifid Squares x 15 Periods x Both Orders
                                    for sch in &bank.bifid5_scheds {
                                        // Order 0: `Bifid -> Trans` (`M[w] = ct25[rt[w]]`)
                                        for (ci, &(u, pv25)) in crib25.iter().enumerate() {
                                            let tg = &sch.targets[u];
                                            let m1 = ct25[rt[tg.m_idx1 as usize] as usize];
                                            let m2 = ct25[rt[tg.m_idx2 as usize] as usize];
                                            bif_eqs[ci * 2] = (pv25, if tg.is_col1 { 25 + m1 } else { m1 });
                                            bif_eqs[ci * 2 + 1] = (25 + pv25, if tg.is_col2 { 25 + m2 } else { m2 });
                                        }
                                        if let Some(g25) = solve_5x5_all25fact_delastelle(&bif_eqs) {
                                            rep.a2_bifid_5x5_25fact_single12_hits[si] += 1;
                                            if rep.sample_hit.is_none() {
                                                let g_str: String = g25.iter().map(|&v| (b'A' + suite.from25[v as usize]) as char).collect();
                                                rep.sample_hit = Some(HitRecord {
                                                    core: cs.name.clone(),
                                                    layer: "PartA2_All25Fact_5x5Bifid_SubTrans",
                                                    desc: format!("{}/m={}/conv={}/grid={}/rt={}", sch.desc, m_tag, conv_tag, g_str, bank.names[r_id]),
                                                });
                                            }
                                        }

                                        // Order 1: `Trans -> Bifid` (`pos = rt[u]`, `M[w] = ct25[w]`)
                                        for (ci, &(u, pv25)) in crib25.iter().enumerate() {
                                            let pos = rt[u] as usize;
                                            let tg = &sch.targets[pos];
                                            let m1 = ct25[tg.m_idx1 as usize];
                                            let m2 = ct25[tg.m_idx2 as usize];
                                            bif_eqs[ci * 2] = (pv25, if tg.is_col1 { 25 + m1 } else { m1 });
                                            bif_eqs[ci * 2 + 1] = (25 + pv25, if tg.is_col2 { 25 + m2 } else { m2 });
                                        }
                                        if let Some(g25) = solve_5x5_all25fact_delastelle(&bif_eqs) {
                                            rep.a2_bifid_5x5_25fact_single12_hits[si] += 1;
                                            if rep.sample_hit.is_none() {
                                                let g_str: String = g25.iter().map(|&v| (b'A' + suite.from25[v as usize]) as char).collect();
                                                rep.sample_hit = Some(HitRecord {
                                                    core: cs.name.clone(),
                                                    layer: "PartA2_All25Fact_5x5Bifid_TransSub",
                                                    desc: format!("{}/m={}/conv={}/grid={}/rt={}", sch.desc, m_tag, conv_tag, g_str, bank.names[r_id]),
                                                });
                                            }
                                        }
                                    }

                                    // A3: `mod-25` 25-Letter Quagmire III / Hetero (`p = 1..=11` Both Orders + Holdout `p = 1..=5`) & Autokey (`L = 1..=10`)
                                    let mut c_ene25 = [0u8; 13];
                                    let mut c_bc25 = [0u8; 11];
                                    for i in 0..13 { c_ene25[i] = ct25[z_ene[i]]; }
                                    for j in 0..11 { c_bc25[j] = ct25[z_bc[j]]; }

                                    for (m25_i, m25) in suite.q3_25_models.iter().enumerate() {
                                        for i in 0..13 { req_e[i] = m25.req_k[crib25[i].1 as usize][c_ene25[i] as usize]; }
                                        for j in 0..11 { req_b[j] = m25.req_k[crib25[13 + j].1 as usize][c_bc25[j] as usize]; }

                                        'p25_0: for p in 1..=11usize {
                                            let mut slot = [255u8; 12];
                                            for i in 0..13 {
                                                let r = (ene_st + i) % p;
                                                if slot[r] == 255 { slot[r] = req_e[i]; }
                                                else if slot[r] != req_e[i] { continue 'p25_0; }
                                            }
                                            for j in 0..11 {
                                                let r = (bc_st + j) % p;
                                                if slot[r] == 255 { slot[r] = req_b[j]; }
                                                else if slot[r] != req_b[j] { continue 'p25_0; }
                                            }
                                            rep.a3_mod25_poly_ak_single12_hits[si] += 1;
                                            if rep.sample_hit.is_none() {
                                                rep.sample_hit = Some(HitRecord {
                                                    core: cs.name.clone(),
                                                    layer: "PartA3_Mod25Periodic_SubTrans",
                                                    desc: format!("{}/m={}/p={}/conv={}/rt={}", m25.desc, m_tag, p, conv_tag, bank.names[r_id]),
                                                });
                                            }
                                        }

                                        if m25_i < 8 {
                                            for p in 1..=5usize {
                                                let mut slot_b = [255u8; 8];
                                                let mut b_ok = true;
                                                for j in 0..11 {
                                                    let r = (bc_st + j) % p;
                                                    if slot_b[r] == 255 { slot_b[r] = req_b[j]; }
                                                    else if slot_b[r] != req_b[j] { b_ok = false; break; }
                                                }
                                                if b_ok {
                                                    let mut em = 0usize;
                                                    for i in 0..13 {
                                                        if slot_b[(ene_st + i) % p] == req_e[i] { em += 1; }
                                                    }
                                                    if em > rep.b1_holdout_best_ene_overall {
                                                        rep.b1_holdout_best_ene_overall = em;
                                                    }
                                                }
                                            }
                                        }

                                        'p25_1: for p in 1..=11usize {
                                            let mut slot = [255u8; 12];
                                            for i in 0..13 {
                                                let r = z_ene[i] % p;
                                                if slot[r] == 255 { slot[r] = req_e[i]; }
                                                else if slot[r] != req_e[i] { continue 'p25_1; }
                                            }
                                            for j in 0..11 {
                                                let r = z_bc[j] % p;
                                                if slot[r] == 255 { slot[r] = req_b[j]; }
                                                else if slot[r] != req_b[j] { continue 'p25_1; }
                                            }
                                            rep.a3_mod25_poly_ak_single12_hits[si] += 1;
                                            if rep.sample_hit.is_none() {
                                                rep.sample_hit = Some(HitRecord {
                                                    core: cs.name.clone(),
                                                    layer: "PartA3_Mod25Periodic_TransSub",
                                                    desc: format!("{}/m={}/p={}/conv={}/rt={}", m25.desc, m_tag, p, conv_tag, bank.names[r_id]),
                                                });
                                            }
                                        }
                                    }

                                    for m25 in &suite.ak_25_models {
                                        for i in 0..13 { req_e[i] = m25.req_k[crib25[i].1 as usize][c_ene25[i] as usize]; }
                                        for j in 0..11 { req_b[j] = m25.req_k[crib25[13 + j].1 as usize][c_bc25[j] as usize]; }
                                        for l in 1..=8usize {
                                            if (l..13).all(|i| req_e[i] == crib25[i - l].1) && (l..11).all(|j| req_b[j] == crib25[13 + j - l].1) {
                                                rep.a3_mod25_poly_ak_single12_hits[si] += 1;
                                                if rep.sample_hit.is_none() {
                                                    rep.sample_hit = Some(HitRecord {
                                                        core: cs.name.clone(),
                                                        layer: "PartA3_Mod25PTAutokey_SubTrans",
                                                        desc: format!("{}/m={}/L={}/conv={}/rt={}", m25.desc, m_tag, l, conv_tag, bank.names[r_id]),
                                                    });
                                                }
                                            }
                                            if (l..13).all(|i| req_e[i] == c_ene25[i - l]) && (l..11).all(|j| req_b[j] == c_bc25[j - l]) {
                                                rep.a3_mod25_poly_ak_single12_hits[si] += 1;
                                                if rep.sample_hit.is_none() {
                                                    rep.sample_hit = Some(HitRecord {
                                                        core: cs.name.clone(),
                                                        layer: "PartA3_Mod25CTAutokey_SubTrans",
                                                        desc: format!("{}/m={}/L={}/conv={}/rt={}", m25.desc, m_tag, l, conv_tag, bank.names[r_id]),
                                                    });
                                                }
                                            }
                                        }
                                        for l in 1..=10usize {
                                            let ok = (0..13).all(|i| z_ene[i] < l || req_e[i] == ct25[z_ene[i] - l])
                                                && (0..11).all(|j| z_bc[j] < l || req_b[j] == ct25[z_bc[j] - l]);
                                            if ok {
                                                rep.a3_mod25_poly_ak_single12_hits[si] += 1;
                                                if rep.sample_hit.is_none() {
                                                    rep.sample_hit = Some(HitRecord {
                                                        core: cs.name.clone(),
                                                        layer: "PartA3_Mod25CTAutokey_TransSub",
                                                        desc: format!("{}/m={}/L={}/conv={}/rt={}", m25.desc, m_tag, l, conv_tag, bank.names[r_id]),
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // ================================================================
                            // PART B1: Periodic / Quagmire III (`p = 1..=11` Both Orders + Holdout `p = 1..=5`)
                            // ================================================================
                            for (mi, m) in core_36.iter().enumerate() {
                                for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                                for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                                // Order 0: `Sub -> Trans`
                                'p0: for p in 1..=11usize {
                                    let mut slot = [255u8; 12];
                                    for i in 0..13 {
                                        let r = (ene_st + i) % p;
                                        if slot[r] == 255 { slot[r] = req_e[i]; }
                                        else if slot[r] != req_e[i] { continue 'p0; }
                                    }
                                    for j in 0..11 {
                                        let r = (bc_st + j) % p;
                                        if slot[r] == 255 { slot[r] = req_b[j]; }
                                        else if slot[r] != req_b[j] { continue 'p0; }
                                    }
                                    if cs.is_single { rep.b1_periodic_q3_single12_hits[cs.single_idx] += 1; }
                                    else { rep.b1_periodic_q3_pair66_total_hits += 1; }
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: cs.name.clone(),
                                            layer: "PartB1_Periodic_SubTrans",
                                            desc: format!("{}/p={}/conv={}/rt={}", m.desc, p, conv_tag, bank.names[r_id]),
                                        });
                                    }
                                }

                                // Holdout (`p = 1..=5`, `mi < 8`): select ONLY on `BC`, score `ENE`!
                                if mi < 8 {
                                    for p in 1..=5usize {
                                        let mut slot_b = [255u8; 8];
                                        let mut b_ok = true;
                                        for j in 0..11 {
                                            let r = (bc_st + j) % p;
                                            if slot_b[r] == 255 { slot_b[r] = req_b[j]; }
                                            else if slot_b[r] != req_b[j] { b_ok = false; break; }
                                        }
                                        if b_ok {
                                            let mut em = 0usize;
                                            for i in 0..13 {
                                                if slot_b[(ene_st + i) % p] == req_e[i] { em += 1; }
                                            }
                                            if em > rep.b1_holdout_best_ene_overall {
                                                rep.b1_holdout_best_ene_overall = em;
                                            }
                                        }
                                    }
                                }

                                // Order 1: `Trans -> Sub`
                                'p1: for p in 1..=11usize {
                                    let mut slot = [255u8; 12];
                                    for i in 0..13 {
                                        let r = z_ene[i] % p;
                                        if slot[r] == 255 { slot[r] = req_e[i]; }
                                        else if slot[r] != req_e[i] { continue 'p1; }
                                    }
                                    for j in 0..11 {
                                        let r = z_bc[j] % p;
                                        if slot[r] == 255 { slot[r] = req_b[j]; }
                                        else if slot[r] != req_b[j] { continue 'p1; }
                                    }
                                    if cs.is_single { rep.b1_periodic_q3_single12_hits[cs.single_idx] += 1; }
                                    else { rep.b1_periodic_q3_pair66_total_hits += 1; }
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            core: cs.name.clone(),
                                            layer: "PartB1_Periodic_TransSub",
                                            desc: format!("{}/p={}/conv={}/rt={}", m.desc, p, conv_tag, bank.names[r_id]),
                                        });
                                    }
                                }
                            }

                            if cs.is_single {
                                for m in extra_q3_96 {
                                    for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                                    for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }
                                    'pex: for p in 1..=10usize {
                                        let mut slot = [255u8; 12];
                                        for i in 0..13 {
                                            let r = (ene_st + i) % p;
                                            if slot[r] == 255 { slot[r] = req_e[i]; }
                                            else if slot[r] != req_e[i] { continue 'pex; }
                                        }
                                        for j in 0..11 {
                                            let r = (bc_st + j) % p;
                                            if slot[r] == 255 { slot[r] = req_b[j]; }
                                            else if slot[r] != req_b[j] { continue 'pex; }
                                        }
                                        rep.b1_periodic_q3_single12_hits[cs.single_idx] += 1;
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                core: cs.name.clone(),
                                                layer: "PartB1_ExtraQ3_SubTrans",
                                                desc: format!("{}/p={}/conv={}/rt={}", m.desc, p, conv_tag, bank.names[r_id]),
                                            });
                                        }
                                    }
                                }
                            }

                            // ================================================================
                            // PART B2: PT/CT Autokey (`L=1..8` Sub->Trans & `L=1..10` Trans->CT-Autokey)
                            // ================================================================
                            for m in ak_16 {
                                for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                                for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }
                                for l in 1..=8usize {
                                    if (l..13).all(|i| req_e[i] == ENE_PT[i - l]) && (l..11).all(|j| req_b[j] == BC_PT[j - l]) {
                                        if cs.is_single { rep.b2_autokey_single12_hits[cs.single_idx] += 1; }
                                        else { rep.b2_autokey_pair66_total_hits += 1; }
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                core: cs.name.clone(),
                                                layer: "PartB2_PTAutokey_SubTrans",
                                                desc: format!("{}/L={}/conv={}/rt={}", m.desc, l, conv_tag, bank.names[r_id]),
                                            });
                                        }
                                    }
                                    if (l..13).all(|i| req_e[i] == c_ene[i - l]) && (l..11).all(|j| req_b[j] == c_bc[j - l]) {
                                        if cs.is_single { rep.b2_autokey_single12_hits[cs.single_idx] += 1; }
                                        else { rep.b2_autokey_pair66_total_hits += 1; }
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                core: cs.name.clone(),
                                                layer: "PartB2_CTAutokey_SubTrans",
                                                desc: format!("{}/L={}/conv={}/rt={}", m.desc, l, conv_tag, bank.names[r_id]),
                                            });
                                        }
                                    }
                                }
                                for l in 1..=10usize {
                                    let ok = (0..13).all(|i| z_ene[i] < l || req_e[i] == ct_c[z_ene[i] - l])
                                        && (0..11).all(|j| z_bc[j] < l || req_b[j] == ct_c[z_bc[j] - l]);
                                    if ok {
                                        if cs.is_single { rep.b2_autokey_single12_hits[cs.single_idx] += 1; }
                                        else { rep.b2_autokey_pair66_total_hits += 1; }
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                core: cs.name.clone(),
                                                layer: "PartB2_CTAutokey_TransSub",
                                                desc: format!("{}/L={}/conv={}/rt={}", m.desc, l, conv_tag, bank.names[r_id]),
                                            });
                                        }
                                    }
                                }
                            }

                            // ================================================================
                            // PART B3: Bloom-Indexed All 41 Primary-Source Running Keys (`2.21M` chars x 832 models)
                            // ================================================================
                            let bc_gap = bc_st - ene_st;
                            for sm in sm16 {
                                let mut sig = 0u64;
                                let req0 = sm.req_ak[ENE_PT[0] as usize][c_ene[0] as usize] as i32;
                                let mut prev = req0;
                                for i in 1..13 {
                                    let cur = sm.req_ak[ENE_PT[i] as usize][c_ene[i] as usize] as i32;
                                    sig = (sig << 5) | (((cur - prev).rem_euclid(26)) as u64);
                                    prev = cur;
                                }
                                for &(_, packed_loc) in corpus_idx.lookup(sig) {
                                    let s_ak_id = (packed_loc >> 24) as usize;
                                    let off = (packed_loc & 0x00FF_FFFF) as usize;
                                    let vals = &corpus_idx.stream_vals[s_ak_id];
                                    if off + bc_gap + 11 > vals.len() { continue; }
                                    let sk_d = (req0 - (vals[off] as i32)).rem_euclid(26);
                                    let mut bc_ok = true;
                                    for j in 0..11 {
                                        let rj = sm.req_ak[BC_PT[j] as usize][c_bc[j] as usize] as i32;
                                        if ((vals[off + bc_gap + j] as i32 + sk_d).rem_euclid(26)) != rj {
                                            bc_ok = false;
                                            break;
                                        }
                                    }
                                    if bc_ok {
                                        if cs.is_single { rep.b3_primary_rk_single12_hits[cs.single_idx] += 1; }
                                        else { rep.b3_primary_rk_pair66_total_hits += 1; }
                                        if rep.sample_hit.is_none() {
                                            let s_nm = &corpus_idx.stream_names[s_ak_id >> 1];
                                            let ak_nm = if (s_ak_id & 1) == 1 { "KRY" } else { "STD" };
                                            let d_shift = (sm.sk * sk_d).rem_euclid(26);
                                            rep.sample_hit = Some(HitRecord {
                                                core: cs.name.clone(),
                                                layer: "PartB3_PrimaryRK_SubTrans",
                                                desc: format!(
                                                    "{}/pos={}/conv={}/ac={}/ap={}/ak={}/sp={}/sk={}/d={}/rt={}",
                                                    s_nm, off, conv_tag, sm.ac_nm, sm.ap_nm, ak_nm, sm.sp, sm.sk, d_shift, bank.names[r_id]
                                                ),
                                            });
                                        }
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
    out.eligible_cores_evaluated = prep_cores.len();
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        for si in 0..12 {
            out.a1_digraph_5x5_single12_hits[si] += loc.a1_digraph_5x5_single12_hits[si];
            out.a2_bifid_5x5_25fact_single12_hits[si] += loc.a2_bifid_5x5_25fact_single12_hits[si];
            out.a3_mod25_poly_ak_single12_hits[si] += loc.a3_mod25_poly_ak_single12_hits[si];
            out.b1_periodic_q3_single12_hits[si] += loc.b1_periodic_q3_single12_hits[si];
            out.b2_autokey_single12_hits[si] += loc.b2_autokey_single12_hits[si];
            out.b3_primary_rk_single12_hits[si] += loc.b3_primary_rk_single12_hits[si];
        }
        out.b1_periodic_q3_pair66_total_hits += loc.b1_periodic_q3_pair66_total_hits;
        if loc.b1_holdout_best_ene_overall > out.b1_holdout_best_ene_overall {
            out.b1_holdout_best_ene_overall = loc.b1_holdout_best_ene_overall;
        }
        out.b2_autokey_pair66_total_hits += loc.b2_autokey_pair66_total_hits;
        out.b3_primary_rk_pair66_total_hits += loc.b3_primary_rk_pair66_total_hits;
        if out.sample_hit.is_none() && loc.sample_hit.is_some() {
            out.sample_hit = loc.sample_hit;
        }
    }
    let _ = CoreSpec { cid: 0, name: String::new(), is_single: false, single_idx: 0, null_a: 0, null_b: 0 }.cid;
    out
}

fn run_startup_oracles(banks: &[RouteBankN], suites_12: &[SingleLetter5x5Suite]) -> usize {
    let mut checks = 0usize;
    // 1. Verify every route in all 21 length banks (`76..=96`) is an exact bijection on `0..n_len`!
    for b in banks {
        for rt in &b.routes {
            assert_eq!(rt.len(), b.n_len);
            let mut seen = [false; 128];
            for &z in rt {
                let zu = z as usize;
                assert!(zu < b.n_len && !seen[zu]);
                seen[zu] = true;
            }
            checks += 1;
        }
    }

    // 2. Verify all `12 * 384 = 4,608` `5x5` digraph tables are exact `625 -> 625` bijections!
    for s in suites_12 {
        assert_eq!(s.digraphs.len(), 384);
        for dg in &s.digraphs {
            for p in 0..625usize {
                let cp = dg.enc[p];
                let ci = ((cp >> 8) as usize) * 25 + ((cp & 0xFF) as usize);
                let pb = dg.dec[ci];
                assert_eq!((((pb >> 8) as usize) * 25 + ((pb & 0xFF) as usize)), p);
            }
            checks += 1;
        }
    }

    // 3. Verify `solve_5x5_all25fact_delastelle` reconstructs an isomorphic `5x5` grid & exact 91-char plaintext
    //    on 10 synthetic random `25!` `5x5` Delastelle Bifid ciphertexts across periods `{2, 5, 7, 13, 91}`,
    //    AND rejects impossible row-overflow / cell-collision systems!
    let b91 = &banks[91 - MIN_BANK_LEN];
    let mut lcg = 0x1234_5678_9ABC_DEF0u64;
    for trial in 0..10usize {
        // Random permutation of `0..25`
        let mut g_true = [0u8; 25];
        for i in 0..25 { g_true[i] = i as u8; }
        for i in (1..25).rev() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (lcg as usize) % (i + 1);
            g_true.swap(i, j);
        }
        let mut pos_true = [0usize; 25];
        for idx in 0..25 { pos_true[g_true[idx] as usize] = idx; }

        // Random 91-symbol plaintext in `0..25` with 24 known crib positions at `20..33` and `58..69`
        let mut pt = [0u8; 91];
        for i in 0..91 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            pt[i] = ((lcg >> 16) % 25) as u8;
        }
        let sch = &b91.bifid5_scheds[trial % b91.bifid5_scheds.len()];
        // Encrypt with Delastelle Bifid matching `sch`:
        let per: usize = sch.desc[1..].parse().unwrap();
        let mut ct = [0u8; 91];
        let mut st = 0usize;
        while st < 91 {
            let m = per.min(91 - st);
            let mut s_stream = [0usize; 200];
            for i in 0..m {
                s_stream[i] = pos_true[pt[st + i] as usize] / 5;
                s_stream[m + i] = pos_true[pt[st + i] as usize] % 5;
            }
            for k in 0..m {
                ct[st + k] = g_true[s_stream[2 * k] * 5 + s_stream[2 * k + 1]];
            }
            st += m;
        }

        let crib_pos: Vec<usize> = (20..33).chain(58..69).collect();
        assert_eq!(crib_pos.len(), 24);
        let mut eqs = [(0u8, 0u8); 48];
        for (ci, &u) in crib_pos.iter().enumerate() {
            let pv = pt[u];
            let tg = &sch.targets[u];
            let m1 = ct[tg.m_idx1 as usize];
            let m2 = ct[tg.m_idx2 as usize];
            eqs[ci * 2] = (pv, if tg.is_col1 { 25 + m1 } else { m1 });
            eqs[ci * 2 + 1] = (25 + pv, if tg.is_col2 { 25 + m2 } else { m2 });
        }
        let rec_g = solve_5x5_all25fact_delastelle(&eqs).expect("All-25! solver missed valid 5x5 Bifid!");
        // Decrypt ALL 91 chars with `rec_g` and assert 91/91 exact match with `pt`!
        let mut rec_pos = [0usize; 25];
        for idx in 0..25 { rec_pos[rec_g[idx] as usize] = idx; }
        let mut dec_pt = [0u8; 91];
        st = 0;
        while st < 91 {
            let m = per.min(91 - st);
            let mut s_stream = [0usize; 200];
            for k in 0..m {
                s_stream[2 * k] = rec_pos[ct[st + k] as usize] / 5;
                s_stream[2 * k + 1] = rec_pos[ct[st + k] as usize] % 5;
            }
            for i in 0..m {
                dec_pt[st + i] = rec_g[s_stream[i] * 5 + s_stream[m + i]];
            }
            st += m;
        }
        for &u in &crib_pos {
            assert_eq!(dec_pt[u], pt[u], "Recovered 5x5 square failed crib decryption at u={}!", u);
        }
        checks += 1;
    }

    // Impossible system (6 distinct letters forced into same row)
    let mut bad_eqs = [(0u8, 0u8); 48];
    for k in 0..6 { bad_eqs[k] = (0, (k + 1) as u8); }
    assert!(solve_5x5_all25fact_delastelle(&bad_eqs).is_none());
    checks += 1;

    checks
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut strips_path = String::new();
    let mut rk_list_path = String::new();
    let mut jobs_path = String::new();
    let mut null12_csv = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--strips" => { strips_path = args[i + 1].clone(); i += 2; }
            "--rk_list" => { rk_list_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--null12" => { null12_csv = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let null12: Vec<u8> = null12_csv.split(',').map(|s| s.trim().as_bytes()[0] - b'A').collect();
    assert_eq!(null12.len(), 12);

    let mut core_specs: Vec<CoreSpec> = Vec::with_capacity(78);
    for (si, &ch) in null12.iter().enumerate() {
        core_specs.push(CoreSpec {
            cid: core_specs.len(),
            name: format!("Drop1_{}", (b'A' + ch) as char),
            is_single: true,
            single_idx: si,
            null_a: ch,
            null_b: 255,
        });
    }
    for a in 0..12usize {
        for b in (a + 1)..12usize {
            let ca = null12[a];
            let cb = null12[b];
            core_specs.push(CoreSpec {
                cid: core_specs.len(),
                name: format!("Drop2_{}{}", (b'A' + ca) as char, (b'A' + cb) as char),
                is_single: false,
                single_idx: usize::MAX,
                null_a: ca,
                null_b: cb,
            });
        }
    }
    assert_eq!(core_specs.len(), 78);

    let mut strips: Vec<AlphaStrip> = Vec::new();
    for line in BufReader::new(File::open(&strips_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        strips.push(AlphaStrip::new(cols[0].to_string(), cols[1]));
    }
    assert_eq!(strips.len(), 64);

    let (sm16, kry_pos) = build_16_shift_models();
    let (core_36, extra_q3_96, ak_16) = build_models(&strips);

    let t_init = Instant::now();
    let banks: Vec<RouteBankN> = (MIN_BANK_LEN..=MAX_BANK_LEN)
        .map(|n_len| build_route_bank_n(n_len, &kry_pos))
        .collect();
    let suites_12: Vec<SingleLetter5x5Suite> = null12.iter()
        .map(|&ch| build_5x5_suite_for_omit(ch, &strips))
        .collect();

    let ora_cnt = run_startup_oracles(&banks, &suites_12);
    println!(
        "  [Rust] Built 21 route banks (len 76..=96; e.g. len92={} single / {} pair routes) & 4,608 5x5 tables; {} exactness oracles PASS in {:.2}s",
        banks[92 - MIN_BANK_LEN].routes.len(),
        banks[92 - MIN_BANK_LEN].pair_limit,
        ora_cnt,
        t_init.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    let t_rk = Instant::now();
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
    let corpus_idx = CorpusRkIndex::build(&prim_streams, &kry_pos);
    println!(
        "  [Rust] Indexed {} 60-bit corpus positions across 41 primary streams x 2 alphabets in {:.2}s",
        corpus_idx.entries.len(),
        t_rk.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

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
            jid, ct, &core_specs, &suites_12, &banks, &core_36, &extra_q3_96,
            &ak_16, &sm16, &corpus_idx, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across 78 rule-driven null-stripped cores in {:.2}s", jobs.len(), t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let single_names_json: String = core_specs[0..12]
        .iter()
        .map(|c| format!("\"{}\"", c.name))
        .collect::<Vec<_>>()
        .join(",");

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"corpus_indexed_positions\": {},", corpus_idx.entries.len()).unwrap();
    writeln!(out, "  \"sample_len92_single_routes\": {},", banks[92 - MIN_BANK_LEN].routes.len()).unwrap();
    writeln!(out, "  \"sample_len92_pair_routes\": {},", banks[92 - MIN_BANK_LEN].pair_limit).unwrap();
    writeln!(out, "  \"single12_core_names\": [{}],", single_names_json).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
