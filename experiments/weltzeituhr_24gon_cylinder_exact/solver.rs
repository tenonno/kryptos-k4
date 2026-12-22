// H310: Exact Zero-Loss Verification of the Alexanderplatz Weltzeituhr 24-Gon Cylinder
//       (`97 = 4x24 + 1` & `96 + 1` Head/Tail Beacon Cylinders)
//       closing `H57` (previously Simulated Annealing only!) with 100% Exact Mathematics:
//         - Part A: Physical 24-Gon Circular Weltzeituhr Route Bank (~46,000 exact 97-char routes:
//                   CW/CCW x ALL 24^3 = 13,824 independent 4-ring rotations + all 48 dihedral start faces
//                   x Kunsch 3-tier `(upper, hour-ring, lower)` & compass-ENE twists x 3 geometries)
//                   across Periodic/128-Q3 (`p=1..12` Both Orders + Holdout `p=1..5`),
//                   PT/CT-Autokey (`L=1..9` & `Trans->CT L=1..11`), and Bloom-Indexed 41-Stream Primary RK!
//         - Part B: ALL `24! = 620,448,401,733,239,439,360,000` Arbitrary 24-Face Permutations (`S_24`)
//                   via Exact 48-Slice `u64` Bitmask Unification + MRV Face-Driven Key Pinning + `24x24` Kuhn Bipartite Matching:
//             * B1: 47 Structured Ring States (`pure w=24`, 23 progressive twists, 23 Kunsch hour-ring shifts)
//                   x All 3 Geometries x ALL `26^p` Periodic Keys (`p = 1..8`) across 12 Core Models + Holdout `p=1..4`!
//             * B2: ALL `24^3 = 13,824` Independent 4-Ring Rotations `(0, r1, r2, r3)` x All 3 Geometries x ALL `24!` Permutations
//                   across `p = 1..4` ALL `26^p` keys (`p = 5..8` for multi-crib-coupled rotations `num_comp <= 3`),
//                   48 Primary Weltzeituhr/1989-Photographed-City/Kryptos Keywords (all cyclic phases) x 16 Models,
//                   and `PT-Autokey` over ALL `26^L` Primers (`L = 1..3` all 13,824 rots; `L = 1..5` on 47 structured rots)!
//             * B3: Pure Width-24 & Compass-ENE Twists x All 3 Geometries x ALL `24!` Permutations
//                   x ALL 41 Primary-Source Running-Key Streams (`2,214,276` chars x 16 `{STD, KRY}^3` models)!

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];
const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct LmModels {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl LmModels {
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

    fn score_unk73_l1_l2(&self, pt: &[u8; 97]) -> (f64, f64) {
        let mut l1 = 0.0f64;
        let mut l2 = 0.0f64;
        for &(st, en) in &UNK_SEGS {
            for u in st..en { l1 += self.log_pi[pt[u] as usize]; }
            let mut prev = pt[st] as usize;
            l2 += self.log_pi[prev];
            for u in (st + 1)..en {
                let cur = pt[u] as usize;
                l2 += self.log_t[prev][cur];
                prev = cur;
            }
        }
        (l1, l2)
    }
}

/// Exact `24 x 24` Maximum-Weight Bipartite Matching (Hungarian Algorithm on scaled i64 weights!).
/// Returns `Some(block_of_face: [u8; 24])` maximizing `\sum_f w[f][block_of_face[f]]`, or `None` if infeasible!
fn exact_max_weight_matching_24(w_mat: &[[i64; 24]; 24], valid_adj: &[u32; 24]) -> Option<[u8; 24]> {
    // First check feasibility via fast bitmask Kuhn on all 24 faces!
    let _ = exact_bipartite_match_24(valid_adj, 24)?;
    const NEG_INF: i64 = -1_000_000_000_000;
    // Standard min-cost Hungarian on `cost[i][j] = -w_mat[i][j]` (`1`-indexed `1..=24`)
    let mut u = [0i64; 25];
    let mut v = [0i64; 25];
    let mut p = [0usize; 25];
    let mut way = [0usize; 25];

    for i in 1..=24usize {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = [i64::MAX / 4; 25];
        let mut used = [false; 25];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0usize;
            for j in 1..=24usize {
                if !used[j] {
                    let allowed = ((valid_adj[i0 - 1] >> (j - 1)) & 1) != 0;
                    let cost = if allowed { -w_mat[i0 - 1][j - 1] } else { -NEG_INF };
                    let cur = cost - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=24usize {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 { break; }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 { break; }
        }
    }

    let mut face_to_blk = [0u8; 24];
    for j in 1..=24usize {
        let f = p[j] - 1;
        let b = j - 1;
        if ((valid_adj[f] >> b) & 1) == 0 { return None; }
        face_to_blk[f] = b as u8;
    }
    Some(face_to_blk)
}

// 48 Primary Weltzeituhr (incl. 1989/1990 photographed pre-renovation city panels!), Berlin, & Kryptos Keywords!
const WELTZEITUHR_KEYWORDS_48: &[&str] = &[
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "WELTZEITUHR", "ALEXANDERPLATZ", "BERLINCLOCK",
    "EASTNORTHEAST", "WORLDCLOCK", "ERICHJOHN", "KUNSCH", "URANIA", "FERNSEHTURM",
    "CHABAROWSK", "MAGADAN", "SACHALIN", "BAKU", "DELHI", "KARACHI",
    "OMSK", "RANGUN", "DACCA", "LONDON", "LISSABON", "CASABLANCA",
    "CONAKRY", "DAKAR", "MOSKAU", "BERLIN", "CLOCK", "SHADOW",
    "FORCES", "LUCID", "MEMORY", "VIRTUALLY", "INVISIBLE", "DIGETAL",
    "INTERPRETATIU", "SANBORN", "SCHEIDT", "WEBSTER", "LANGLEY", "TUTANKHAMUN",
    "CARTER", "THEBES", "LUXOR", "YARL", "OBKR", "EQUAL",
];

// ============================================================================
// Part A: Physical 24-Gon Circular Weltzeituhr 97-Char Route Bank Builder
//   Convention: `out[rt[u]] = in[u]` (`rt` maps plaintext pos `u` -> ciphertext pos `z`)
// ============================================================================

fn inv_perm97(rt: &[u8; 97]) -> [u8; 97] {
    let mut out = [0u8; 97];
    for u in 0..97 {
        out[rt[u] as usize] = u as u8;
    }
    out
}

fn make_weltzeituhr_route_97(
    geom: u8, // `0`: `97 = 4x24+1` (u=96 in face `(0+r0)%24`), `1`: `Tail-1` (u=96 fixed at z=96), `2`: `Head-1` (u=0 fixed at z=0)
    rots: [usize; 4], // ring rotations `[r0, r1, r2, r3]` in `0..24`
    start_face: usize,
    step_face: usize, // coprime to 24 (e.g. `1` = CW, `23` = CCW, `5` = 75-deg star, `7` = 105-deg star)
    upward_tiers: bool,
) -> [u8; 97] {
    let mut face_cols: [Vec<usize>; 24] = std::array::from_fn(|_| Vec::with_capacity(5));
    match geom {
        0 => {
            for u in 0..96usize {
                let ring = u / 24;
                let f = ((u % 24) + rots[ring]) % 24;
                face_cols[f].push(u);
            }
            face_cols[rots[0] % 24].push(96);
        }
        1 => {
            for u in 0..96usize {
                let ring = u / 24;
                let f = ((u % 24) + rots[ring]) % 24;
                face_cols[f].push(u);
            }
        }
        _ => {
            for u_cyl in 0..96usize {
                let ring = u_cyl / 24;
                let f = ((u_cyl % 24) + rots[ring]) % 24;
                face_cols[f].push(u_cyl + 1);
            }
        }
    }

    if upward_tiers {
        for col in &mut face_cols {
            col.reverse();
        }
    }

    let mut rt = [0u8; 97];
    let mut z = if geom == 2 {
        rt[0] = 0;
        1usize
    } else {
        0usize
    };

    for step in 0..24usize {
        let f = (start_face + step * step_face) % 24;
        for &u in &face_cols[f] {
            rt[u] = z as u8;
            z += 1;
        }
    }
    if geom == 1 {
        rt[96] = 96;
        z += 1;
    }
    assert_eq!(z, 97);
    rt
}

struct PhysicalWeltBank {
    routes: Vec<[u8; 97]>,
    names: Vec<String>,
}

fn build_physical_weltzeituhr_bank() -> PhysicalWeltBank {
    let mut seen: HashSet<[u8; 97]> = HashSet::with_capacity(55_000);
    let mut routes: Vec<[u8; 97]> = Vec::with_capacity(50_000);
    let mut names: Vec<String> = Vec::with_capacity(50_000);

    let mut push = |nm: String, rt: [u8; 97]| {
        if seen.insert(rt) {
            routes.push(rt);
            names.push(nm);
        }
    };

    // 1. ALL `24^3 = 13,824` independent 4-ring rotations `(0, r1, r2, r3)` x CW (`step=1`) & CCW (`step=23`) on `4x24+1` (fwd)!
    for r1 in 0..24usize {
        for r2 in 0..24usize {
            for r3 in 0..24usize {
                for &(step, d_nm) in &[(1usize, "cw"), (23usize, "ccw")] {
                    let rt = make_weltzeituhr_route_97(0, [0, r1, r2, r3], 0, step, false);
                    push(format!("ring4_{}_{}_{}_{}", d_nm, r1, r2, r3), rt);
                }
            }
        }
    }

    // 2. All 48 dihedral start-face orders (`sf=0..24`, CW & CCW) x Kunsch physical 3-tier rotations:
    //    `(upper=0, hour_ring1=h, hour_ring2=h, lower=l)` and `(0, s, 2s, 3s)` progressive twists
    //    across all 3 geometries (`g=0: 4x24+1, g=1: Tail1, g=2: Head1`) and upward/downward reads + inverses!
    for geom in 0..=2u8 {
        let g_nm = match geom { 0 => "g97", 1 => "tail1", _ => "head1" };
        for sf in 0..24usize {
            for &(step, d_nm) in &[(1usize, "cw"), (23usize, "ccw"), (5usize, "st5"), (7usize, "st7")] {
                // Progressive compass twists `(0, s, 2s, 3s)`
                for s in 0..24usize {
                    for &up in &[false, true] {
                        let u_nm = if up { "up" } else { "dn" };
                        let rt = make_weltzeituhr_route_97(geom, [0, s, (2 * s) % 24, (3 * s) % 24], sf, step, up);
                        let inv = inv_perm97(&rt);
                        push(format!("prog_{}_{}_sf{}_s{}_{}", g_nm, d_nm, sf, s, u_nm), rt);
                        push(format!("prog_{}_{}_sf{}_s{}_{}_inv", g_nm, d_nm, sf, s, u_nm), inv);
                    }
                }
                // Kunsch alternating central hour-ring `(0, h, 0, h)` & `(0, h, h, 0)` (for `CW/CCW`)
                if step == 1 || step == 23 {
                    for h in 1..24usize {
                        let rt_a = make_weltzeituhr_route_97(geom, [0, h, 0, h], sf, step, false);
                        let rt_b = make_weltzeituhr_route_97(geom, [0, h, h, 0], sf, step, false);
                        push(format!("kunschA_{}_{}_sf{}_h{}", g_nm, d_nm, sf, h), rt_a);
                        push(format!("kunschB_{}_{}_sf{}_h{}", g_nm, d_nm, sf, h), rt_b);
                    }
                }
            }
        }
    }

    PhysicalWeltBank { routes, names }
}

// ============================================================================
// Part B: Exact `All-24!` (`6.20 x 10^23`) 24-Face Permutation Bipartite Matching Engine
// ============================================================================

#[derive(Clone, Copy)]
struct CribCell {
    row: u8,   // `0..4`
    pt_ch: u8, // `0..26`
    u_pos: u8, // `0..97` (key index in plaintext!)
}

#[derive(Clone)]
struct ConFace {
    orig_face: u8,
    n_cribs: u8,
    cribs: [CribCell; 4],
}

#[derive(Clone)]
struct CylinderLayout {
    rot_desc: String,
    rots: [u8; 4],
    geom_kind: u8, // `0`: `(ene=21, bc=63)` covering `4x24+1 (k=0..23)` & `Tail-1 (k=24)`; `1`: `Head-1 (ene=20, bc=62, key_u = u_cyl + 1)`
    con_faces: Vec<ConFace>, // sorted by `n_cribs` descending (`10..=24` constrained faces!)
    f0_con_idx: usize,       // index of `orig_face == rots[0] % 24 == 0` in `con_faces` (or `usize::MAX` if unconstrained!)
    res_comp_count: [u8; 13], // for `p in 1..=12`: number of connected components in residue co-occurrence graph!
}

fn build_cylinder_layout(rot_desc: String, rots: [u8; 4], head1: bool) -> CylinderLayout {
    let (ene_cyl, bc_cyl, u_off) = if head1 { (20usize, 62usize, 1usize) } else { (21usize, 63usize, 0usize) };
    let mut face_lists: [Vec<CribCell>; 24] = std::array::from_fn(|_| Vec::new());

    for i in 0..13usize {
        let uc = ene_cyl + i;
        let row = uc / 24;
        let f = ((uc % 24) + (rots[row] as usize)) % 24;
        face_lists[f].push(CribCell { row: row as u8, pt_ch: ENE_PT[i], u_pos: (uc + u_off) as u8 });
    }
    for j in 0..11usize {
        let uc = bc_cyl + j;
        let row = uc / 24;
        let f = ((uc % 24) + (rots[row] as usize)) % 24;
        face_lists[f].push(CribCell { row: row as u8, pt_ch: BC_PT[j], u_pos: (uc + u_off) as u8 });
    }

    let mut con_faces: Vec<ConFace> = Vec::with_capacity(24);
    let stub = CribCell { row: 0, pt_ch: 0, u_pos: 0 };
    for (f, lst) in face_lists.iter().enumerate() {
        if !lst.is_empty() {
            let mut arr = [stub; 4];
            for (idx, &cc) in lst.iter().enumerate() {
                arr[idx] = cc;
            }
            con_faces.push(ConFace { orig_face: f as u8, n_cribs: lst.len() as u8, cribs: arr });
        }
    }
    con_faces.sort_unstable_by(|a, b| b.n_cribs.cmp(&a.n_cribs));

    let mut res_comp_count = [0u8; 13];
    for p in 1..=12usize {
        let mut par: [usize; 12] = std::array::from_fn(|i| i);
        fn fnd(x: usize, par: &mut [usize; 12]) -> usize {
            if par[x] == x { x } else { let r = fnd(par[x], par); par[x] = r; r }
        }
        for cf in &con_faces {
            let nc = cf.n_cribs as usize;
            if nc >= 2 {
                let r0 = fnd((cf.cribs[0].u_pos as usize) % p, &mut par);
                for t in 1..nc {
                    let rt = fnd((cf.cribs[t].u_pos as usize) % p, &mut par);
                    if rt != r0 { par[rt] = r0; }
                }
            }
        }
        let mut comps = 0u8;
        for r in 0..p {
            if fnd(r, &mut par) == r { comps += 1; }
        }
        res_comp_count[p] = comps;
    }

    let f5_orig = rots[0] % 24;
    let f0_con_idx = con_faces.iter().position(|cf| cf.orig_face == f5_orig).unwrap_or(usize::MAX);

    CylinderLayout {
        rot_desc,
        rots,
        geom_kind: u8::from(head1),
        con_faces,
        f0_con_idx,
        res_comp_count,
    }
}

struct UniBlocks48 {
    slices: [[u8; 4]; 48],   // `0..24` = `S0[r] = ct[4r..4r+4]`, `24..48` = `S1[r] = ct[4r+1..4r+5]`
    has_ch: [[u64; 26]; 4],  // `has_ch[row][ch]` = 48-bit mask of slices having `ch` at `row`!
}

impl UniBlocks48 {
    fn new(ct97: &[u8; 97]) -> Self {
        let mut slices = [[0u8; 4]; 48];
        let mut has_ch = [[0u64; 26]; 4];
        for r in 0..24usize {
            for row in 0..4usize {
                let c0 = ct97[4 * r + row];
                let c1 = ct97[4 * r + 1 + row];
                slices[r][row] = c0;
                slices[24 + r][row] = c1;
                has_ch[row][c0 as usize] |= 1u64 << r;
                has_ch[row][c1 as usize] |= 1u64 << (24 + r);
            }
        }
        Self { slices, has_ch }
    }
}

/// Exact `n_con -> 24` bipartite matching on `adj24[0..n_con]` (each a 24-bit mask in `0..(1<<24)`).
/// Returns `Some(match_block_for_con_face)` iff an `n_con`-matching exists (which by Hall's Theorem
/// extends to a full `24 x 24` bijection in `S_24` since the remaining `24 - n_con` faces have mask `0x00FF_FFFF`!).
#[inline(always)]
fn exact_bipartite_match_24(adj24: &[u32], n_con: usize) -> Option<[u8; 24]> {
    let mut union_m = 0u32;
    let mut singletons = 0u32;
    for i in 0..n_con {
        let m = adj24[i];
        if m == 0 { return None; }
        if (m & (m - 1)) == 0 {
            if (singletons & m) != 0 { return None; }
            singletons |= m;
        }
        union_m |= m;
    }
    if (union_m.count_ones() as usize) < n_con {
        return None;
    }

    // Order `0..n_con` by ascending popcount so singleton/tight faces match first!
    let mut order = [0u8; 24];
    for i in 0..n_con { order[i] = i as u8; }
    order[0..n_con].sort_unstable_by_key(|&idx| adj24[idx as usize].count_ones());

    let mut r_to_l = [255u8; 24]; // block `0..24` -> `con_face_idx`

    fn dfs_kuhn(u: usize, adj24: &[u32], r_to_l: &mut [u8; 24], vis: &mut u32) -> bool {
        let mut mask = adj24[u] & !(*vis);
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            let bit = 1u32 << b;
            mask ^= bit;
            *vis |= bit;
            let prev = r_to_l[b];
            if prev == 255 || dfs_kuhn(prev as usize, adj24, r_to_l, vis) {
                r_to_l[b] = u as u8;
                return true;
            }
        }
        false
    }

    // Fast greedy pass first!
    let mut used_r = 0u32;
    let mut unmatched = [0u8; 24];
    let mut n_un = 0usize;
    for k in 0..n_con {
        let u = order[k] as usize;
        let avail = adj24[u] & !used_r;
        if avail != 0 {
            let b = avail.trailing_zeros() as usize;
            used_r |= 1u32 << b;
            r_to_l[b] = u as u8;
        } else {
            unmatched[n_un] = u as u8;
            n_un += 1;
        }
    }
    for k in 0..n_un {
        let u = unmatched[k] as usize;
        let mut vis = 0u32;
        if !dfs_kuhn(u, adj24, &mut r_to_l, &mut vis) {
            return None;
        }
    }

    let mut l_to_r = [255u8; 24];
    for b in 0..24usize {
        if r_to_l[b] != 255 {
            l_to_r[r_to_l[b] as usize] = b as u8;
        }
    }
    Some(l_to_r)
}

/// Given 48-bit slice masks `mask48[0..n_con]` for a FIXED key (or running-key window),
/// checks ALL applicable blockings:
///   - `geom_kind == 1` (`Head-1`): `k_mode = 25` (`S1[0..24]`)
///   - `geom_kind == 0`:
///       * `k_mode = 0..24` (`g97`: `4x24+1` rank `k`, where `orig_face 0` MUST match block `k`!)
///       * `k_mode = 24` (`Tail-1`: `S0[0..24]` with `orig_face 0` unrestricted!)
#[inline(always)]
fn check_fixed_key_masks48(mask48: &[u64; 24], n_con: usize, geom_kind: u8, f0_con_idx: usize) -> Option<(u8, [u8; 24])> {
    let mut adj24 = [0u32; 24];
    if geom_kind == 1 {
        for i in 0..n_con {
            let m = ((mask48[i] >> 24) as u32) & 0x00FF_FFFF;
            if m == 0 { return None; }
            adj24[i] = m;
        }
        if let Some(mt) = exact_bipartite_match_24(&adj24, n_con) {
            return Some((25, mt));
        }
        None
    } else {
        for i in 0..n_con {
            if mask48[i] == 0 { return None; }
        }
        // 1. `g97` (`k in 0..24`, forcing `orig_face 0 -> block k`!)
        'k_loop: for k in 0..24usize {
            let k_bit = 1u32 << k;
            if f0_con_idx != usize::MAX && ((mask48[f0_con_idx] as u32) & k_bit) == 0 {
                continue 'k_loop;
            }
            let lo_m = ((1u32 << (k + 1)) - 1) & 0x00FF_FFFF;
            let hi_m = 0x00FF_FFFF ^ lo_m;
            for i in 0..n_con {
                let m48 = mask48[i];
                let mut m24 = ((m48 as u32) & lo_m) | (((m48 >> 24) as u32) & hi_m);
                if i == f0_con_idx {
                    m24 &= k_bit;
                } else {
                    m24 &= !k_bit; // block `k` is reserved for `orig_face 0`!
                }
                if m24 == 0 { continue 'k_loop; }
                adj24[i] = m24;
            }
            if let Some(mt) = exact_bipartite_match_24(&adj24, n_con) {
                return Some((k as u8, mt));
            }
        }
        // 2. `Tail-1` (`k_mode = 24`: `S0[0..24]`, `orig_face 0` unrestricted!)
        let mut tail_ok = true;
        for i in 0..n_con {
            let m24 = (mask48[i] as u32) & 0x00FF_FFFF;
            if m24 == 0 { tail_ok = false; break; }
            adj24[i] = m24;
        }
        if tail_ok {
            if let Some(mt) = exact_bipartite_match_24(&adj24, n_con) {
                return Some((24, mt));
            }
        }
        None
    }
}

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
struct TableModel {
    desc: String,
    enc: [[u8; 26]; 26],
    dec_p: [[u8; 26]; 26],
    req_k: [[u8; 26]; 26],
}

fn build_models(strips: &[AlphaStrip]) -> (Vec<TableModel>, Vec<TableModel>, Vec<TableModel>) {
    let mut q3_128 = Vec::with_capacity(128);
    for st in strips {
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            let mut req_k = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = st.chars[(sp * (st.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            q3_128.push(TableModel { desc: format!("Q3_{}_{}", st.name, s_nm), enc, dec_p, req_k });
        }
    }
    let mut hetero_4 = Vec::with_capacity(4);
    for &(ac_i, ap_i) in &[(0usize, 1usize), (1usize, 0usize)] {
        let ac = &strips[ac_i];
        let ap = &strips[ap_i];
        for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
            let mut enc = [[0u8; 26]; 26];
            let mut dec_p = [[0u8; 26]; 26];
            let mut req_k = [[0u8; 26]; 26];
            for p in 0..26usize {
                for k in 0..26usize {
                    let c = ac.chars[(sp * (ap.pos_of[p] as i32) + (k as i32)).rem_euclid(26) as usize];
                    enc[p][k] = c;
                    dec_p[c as usize][k] = p as u8;
                    req_k[p][c as usize] = k as u8;
                }
            }
            hetero_4.push(TableModel { desc: format!("Het_{}_{}_{}", ac.name, ap.name, s_nm), enc, dec_p, req_k });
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
                    let mut enc = [[0u8; 26]; 26];
                    let mut dec_p = [[0u8; 26]; 26];
                    let mut req_k = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for k_ch in 0..26usize {
                            let c = ac.chars[(sp * (ap.pos_of[p] as i32) + (ak.pos_of[k_ch] as i32)).rem_euclid(26) as usize];
                            enc[p][k_ch] = c;
                            dec_p[c as usize][k_ch] = p as u8;
                            req_k[p][c as usize] = k_ch as u8;
                        }
                    }
                    ak_16.push(TableModel { desc: format!("AK_{}_{}_{}_{}", ac.name, ap.name, ak.name, s_nm), enc, dec_p, req_k });
                }
            }
        }
    }
    (core_36, q3_128[32..128].to_vec(), ak_16)
}

#[derive(Clone)]
struct BestWitness24 {
    part: &'static str,
    model: String,
    p: usize,
    key_idx: Vec<u8>,
    geom: &'static str,
    rots: [u8; 4],
    perm24: [u8; 24],
    pt: String,
    l1_unk73: f64,
    l2_unk73: f64,
}

impl BestWitness24 {
    fn to_json(&self) -> String {
        let k_arr = self.key_idx.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        let r_arr = self.rots.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        let p_arr = self.perm24.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        format!(
            "{{\"part\":\"{}\",\"model\":\"{}\",\"p\":{},\"key_idx\":[{}],\"geom\":\"{}\",\"rots\":[{}],\"perm24\":[{}],\"pt\":\"{}\",\"l1_unk73\":{:.4},\"l2_unk73\":{:.4}}}",
            self.part, self.model, self.p, k_arr, self.geom, r_arr, p_arr, self.pt, self.l1_unk73, self.l2_unk73
        )
    }
}

fn evaluate_and_reconstruct_24fact_witness(
    part_tag: &'static str,
    ct97: &[u8; 97],
    lay: &CylinderLayout,
    uni: &UniBlocks48,
    m: &TableModel,
    p: usize,
    key_slot: &[u8; 12],
    k_mode: u8, // `0..24` = `g97` rank `k`, `24` = `tail1`, `25` = `head1`
    cur_mask: &[u64; 24],
    lm: &LmModels,
    best_w: &mut Option<BestWitness24>,
) {
    // Build `blk_chars[0..24][0..4]` and `valid_adj_orig[0..24]`
    let mut blk_chars = [[0u8; 4]; 24];
    let mut valid_adj_orig = [0x00FF_FFFFu32; 24];

    if k_mode == 25 {
        for b in 0..24 { blk_chars[b] = uni.slices[24 + b]; }
        for (fi, cf) in lay.con_faces.iter().enumerate() {
            valid_adj_orig[cf.orig_face as usize] = ((cur_mask[fi] >> 24) as u32) & 0x00FF_FFFF;
        }
    } else if k_mode == 24 {
        for b in 0..24 { blk_chars[b] = uni.slices[b]; }
        for (fi, cf) in lay.con_faces.iter().enumerate() {
            valid_adj_orig[cf.orig_face as usize] = (cur_mask[fi] as u32) & 0x00FF_FFFF;
        }
    } else {
        let k = k_mode as usize;
        let k_bit = 1u32 << k;
        let lo_m = ((1u32 << (k + 1)) - 1) & 0x00FF_FFFF;
        let hi_m = 0x00FF_FFFF ^ lo_m;
        for b in 0..=k { blk_chars[b] = uni.slices[b]; }
        for b in (k + 1)..24 { blk_chars[b] = uni.slices[24 + b]; }
        for f in 0..24 {
            valid_adj_orig[f] = if f == (lay.rots[0] as usize % 24) { k_bit } else { 0x00FF_FFFF ^ k_bit };
        }
        for (fi, cf) in lay.con_faces.iter().enumerate() {
            let m48 = cur_mask[fi];
            let m24 = ((m48 as u32) & lo_m) | (((m48 >> 24) as u32) & hi_m);
            valid_adj_orig[cf.orig_face as usize] &= m24;
        }
    }

    let mut w_mat = [[0i64; 24]; 24];
    for orig_f in 0..24usize {
        let vm = valid_adj_orig[orig_f];
        let mut u_of_row = [0usize; 4];
        let mut is_crib = [false; 4];
        for row in 0..4usize {
            let base_col = (orig_f + 24 - (lay.rots[row] as usize)) % 24;
            let uc = row * 24 + base_col;
            let u = if k_mode == 25 { uc + 1 } else { uc };
            u_of_row[row] = u;
            is_crib[row] = (21..34).contains(&u) || (63..74).contains(&u);
        }
        let mut b_bits = vm;
        while b_bits != 0 {
            let b = b_bits.trailing_zeros() as usize;
            b_bits ^= 1u32 << b;
            let mut sc = 0i64;
            for row in 0..4usize {
                if !is_crib[row] {
                    let u = u_of_row[row];
                    let pt_ch = m.dec_p[blk_chars[b][row] as usize][key_slot[u % p] as usize];
                    sc += (lm.log_pi[pt_ch as usize] * 1_000_000.0).round() as i64;
                }
            }
            w_mat[orig_f][b] = sc;
        }
    }

    if let Some(face_to_blk) = exact_max_weight_matching_24(&w_mat, &valid_adj_orig) {
        let mut perm24 = [0u8; 24];
        for f in 0..24usize {
            perm24[face_to_blk[f] as usize] = f as u8;
        }
        let mut pt97 = [0u8; 97];
        for orig_f in 0..24usize {
            let b = face_to_blk[orig_f] as usize;
            for row in 0..4usize {
                let base_col = (orig_f + 24 - (lay.rots[row] as usize)) % 24;
                let uc = row * 24 + base_col;
                let u = if k_mode == 25 { uc + 1 } else { uc };
                pt97[u] = m.dec_p[blk_chars[b][row] as usize][key_slot[u % p] as usize];
            }
        }
        let geom_nm = if k_mode == 25 {
            pt97[0] = m.dec_p[ct97[0] as usize][key_slot[0] as usize];
            "head1"
        } else if k_mode == 24 {
            pt97[96] = m.dec_p[ct97[96] as usize][key_slot[96 % p] as usize];
            "tail1"
        } else {
            let k = k_mode as usize;
            pt97[96] = m.dec_p[ct97[4 * k + 4] as usize][key_slot[96 % p] as usize];
            "g97"
        };

        let (l1, l2) = lm.score_unk73_l1_l2(&pt97);
        let better = match best_w {
            None => true,
            Some(bw) => (l1 > bw.l1_unk73 + 1e-9) || ((l1 - bw.l1_unk73).abs() <= 1e-9 && l2 > bw.l2_unk73),
        };
        if better {
            let pt_s: String = pt97.iter().map(|&c| (b'A' + c) as char).collect();
            *best_w = Some(BestWitness24 {
                part: part_tag,
                model: m.desc.clone(),
                p,
                key_idx: key_slot[0..p].to_vec(),
                geom: geom_nm,
                rots: lay.rots,
                perm24,
                pt: pt_s,
                l1_unk73: l1,
                l2_unk73: l2,
            });
        }
    }
}

/// Exact MRV Face-Driven Solver for ALL `24!` Face Permutations x ALL `26^p` Unknown Periodic Keys!
/// Zero false negatives; evaluates exact global max-unigram `24x24` matching on every valid survivor!
fn solve_24fact_periodic_exact(
    part_tag: &'static str,
    ct97: &[u8; 97],
    lay: &CylinderLayout,
    uni: &UniBlocks48,
    m: &TableModel,
    p: usize,
    lm: Option<&LmModels>,
    best_w: &mut Option<BestWitness24>,
    first_hit_desc: &mut Option<String>,
) -> u64 {
    let n_con = lay.con_faces.len();
    let active48: u64 = if lay.geom_kind == 1 {
        ((1u64 << 24) - 1) << 24
    } else {
        (1u64 << 48) - 1
    };

    // Step 0: Key-independent intra-face same-residue filter!
    let mut init_mask = [0u64; 24];
    let mut res_faces: [u32; 12] = [0; 12];
    for (fi, cf) in lay.con_faces.iter().enumerate() {
        let nc = cf.n_cribs as usize;
        for t in 0..nc {
            res_faces[(cf.cribs[t].u_pos as usize) % p] |= 1u32 << fi;
        }
        let mut valid = active48;
        if nc >= 2 {
            for a in 0..nc {
                for b in (a + 1)..nc {
                    if (cf.cribs[a].u_pos as usize) % p == (cf.cribs[b].u_pos as usize) % p {
                        let ra = cf.cribs[a].row as usize;
                        let pa = cf.cribs[a].pt_ch as usize;
                        let rb = cf.cribs[b].row as usize;
                        let pb = cf.cribs[b].pt_ch as usize;
                        let mut eq_m = 0u64;
                        let mut tmp = valid;
                        while tmp != 0 {
                            let sl = tmp.trailing_zeros() as usize;
                            tmp ^= 1u64 << sl;
                            if m.req_k[pa][uni.slices[sl][ra] as usize] == m.req_k[pb][uni.slices[sl][rb] as usize] {
                                eq_m |= 1u64 << sl;
                            }
                        }
                        valid &= eq_m;
                        if valid == 0 { return 0; }
                    }
                }
            }
        }
        init_mask[fi] = valid;
    }

    struct MrvCtx<'a> {
        part_tag: &'static str,
        ct97: &'a [u8; 97],
        lay: &'a CylinderLayout,
        uni: &'a UniBlocks48,
        m: &'a TableModel,
        p: usize,
        n_con: usize,
        res_faces: [u32; 12],
        lm: Option<&'a LmModels>,
        best_w: &'a mut Option<BestWitness24>,
        hits: u64,
        first_desc: &'a mut Option<String>,
    }

    fn dfs_key(
        pinned_mask: u16,
        key_slot: [u8; 12],
        cur_mask: [u64; 24],
        ctx: &mut MrvCtx<'_>,
    ) {
        let target_pinned = (1u16 << ctx.p) - 1;
        if pinned_mask == target_pinned {
            if ctx.lay.geom_kind == 1 {
                if check_fixed_key_masks48(&cur_mask, ctx.n_con, 1, ctx.lay.f0_con_idx).is_some() {
                    ctx.hits += 1;
                    if let Some(lm_ref) = ctx.lm {
                        evaluate_and_reconstruct_24fact_witness(
                            ctx.part_tag, ctx.ct97, ctx.lay, ctx.uni, ctx.m, ctx.p, &key_slot, 25, &cur_mask, lm_ref, ctx.best_w,
                        );
                    }
                    if ctx.first_desc.is_none() {
                        let ks: String = (0..ctx.p).map(|i| (b'A' + key_slot[i]) as char).collect();
                        *ctx.first_desc = Some(format!("{}/p={}/key_idx={}/rot={}/head1", ctx.m.desc, ctx.p, ks, ctx.lay.rot_desc));
                    }
                }
            } else {
                let mut adj24 = [0u32; 24];
                let f0_ci = ctx.lay.f0_con_idx;
                // 1. `g97` (`k in 0..24`, forcing `orig_face 0 -> block k`!)
                'kl: for k in 0..24usize {
                    let k_bit = 1u32 << k;
                    if f0_ci != usize::MAX && ((cur_mask[f0_ci] as u32) & k_bit) == 0 {
                        continue 'kl;
                    }
                    let lo_m = ((1u32 << (k + 1)) - 1) & 0x00FF_FFFF;
                    let hi_m = 0x00FF_FFFF ^ lo_m;
                    for i in 0..ctx.n_con {
                        let m48 = cur_mask[i];
                        let mut m24 = ((m48 as u32) & lo_m) | (((m48 >> 24) as u32) & hi_m);
                        if i == f0_ci { m24 &= k_bit; } else { m24 &= !k_bit; }
                        if m24 == 0 { continue 'kl; }
                        adj24[i] = m24;
                    }
                    if exact_bipartite_match_24(&adj24, ctx.n_con).is_some() {
                        ctx.hits += 1;
                        if let Some(lm_ref) = ctx.lm {
                            evaluate_and_reconstruct_24fact_witness(
                                ctx.part_tag, ctx.ct97, ctx.lay, ctx.uni, ctx.m, ctx.p, &key_slot, k as u8, &cur_mask, lm_ref, ctx.best_w,
                            );
                        }
                        if ctx.first_desc.is_none() {
                            let ks: String = (0..ctx.p).map(|i| (b'A' + key_slot[i]) as char).collect();
                            *ctx.first_desc = Some(format!("{}/p={}/key_idx={}/rot={}/g97_k={}", ctx.m.desc, ctx.p, ks, ctx.lay.rot_desc, k));
                        }
                    }
                }
                // 2. `Tail-1` (`k_mode = 24`: `S0[0..24]`, `orig_face 0` unrestricted!)
                let mut t_ok = true;
                for i in 0..ctx.n_con {
                    let m24 = (cur_mask[i] as u32) & 0x00FF_FFFF;
                    if m24 == 0 { t_ok = false; break; }
                    adj24[i] = m24;
                }
                if t_ok && exact_bipartite_match_24(&adj24, ctx.n_con).is_some() {
                    ctx.hits += 1;
                    if let Some(lm_ref) = ctx.lm {
                        evaluate_and_reconstruct_24fact_witness(
                            ctx.part_tag, ctx.ct97, ctx.lay, ctx.uni, ctx.m, ctx.p, &key_slot, 24, &cur_mask, lm_ref, ctx.best_w,
                        );
                    }
                    if ctx.first_desc.is_none() {
                        let ks: String = (0..ctx.p).map(|i| (b'A' + key_slot[i]) as char).collect();
                        *ctx.first_desc = Some(format!("{}/p={}/key_idx={}/rot={}/tail1", ctx.m.desc, ctx.p, ks, ctx.lay.rot_desc));
                    }
                }
            }
            return;
        }

        // Choose face `best_f` having >= 1 unpinned residue that minimizes `(cur_mask[fi].count_ones(), -n_cribs)`!
        let mut best_f = usize::MAX;
        let mut best_pop = u32::MAX;
        for fi in 0..ctx.n_con {
            let cf = &ctx.lay.con_faces[fi];
            let nc = cf.n_cribs as usize;
            let mut has_unpinned = false;
            for t in 0..nc {
                let r = (cf.cribs[t].u_pos as usize) % ctx.p;
                if ((pinned_mask >> r) & 1) == 0 {
                    has_unpinned = true;
                    break;
                }
            }
            if has_unpinned {
                let pop = cur_mask[fi].count_ones();
                if pop == 0 { return; }
                if pop < best_pop {
                    best_pop = pop;
                    best_f = fi;
                    if pop == 1 { break; }
                }
            }
        }
        assert_ne!(best_f, usize::MAX);

        // Collect unique key proposals `(new_pinned_mask, proposed_slots)` from slices in `cur_mask[best_f]`!
        let cf = &ctx.lay.con_faces[best_f];
        let nc = cf.n_cribs as usize;
        let mut seen_props: [u64; 48] = [0; 48];
        let mut n_props = 0usize;

        let mut sl_bits = cur_mask[best_f];
        'sl_loop: while sl_bits != 0 {
            let sl = sl_bits.trailing_zeros() as usize;
            sl_bits ^= 1u64 << sl;

            let mut nxt_key = key_slot;
            let mut nxt_pin = pinned_mask;
            let mut newly_set_res = 0u16;
            let mut prop_sig = 0u64;

            for t in 0..nc {
                let r = (cf.cribs[t].u_pos as usize) % ctx.p;
                let kv = ctx.m.req_k[cf.cribs[t].pt_ch as usize][ctx.uni.slices[sl][cf.cribs[t].row as usize] as usize];
                if ((nxt_pin >> r) & 1) != 0 {
                    if nxt_key[r] != kv { continue 'sl_loop; }
                } else {
                    nxt_key[r] = kv;
                    nxt_pin |= 1u16 << r;
                    newly_set_res |= 1u16 << r;
                }
            }
            for t in 0..nc {
                let r = (cf.cribs[t].u_pos as usize) % ctx.p;
                prop_sig = (prop_sig << 6) | ((nxt_key[r] as u64) + 1);
            }
            for q in 0..n_props {
                if seen_props[q] == prop_sig { continue 'sl_loop; }
            }
            seen_props[n_props] = prop_sig;
            n_props += 1;

            // Propagate newly pinned residues to all affected faces!
            let mut nxt_mask = cur_mask;
            let mut affected_faces = 0u32;
            let mut r_iter = newly_set_res;
            while r_iter != 0 {
                let r = r_iter.trailing_zeros() as usize;
                r_iter ^= 1u16 << r;
                affected_faces |= ctx.res_faces[r];
            }

            let mut ok = true;
            while affected_faces != 0 {
                let af = affected_faces.trailing_zeros() as usize;
                affected_faces ^= 1u32 << af;
                let acf = &ctx.lay.con_faces[af];
                let anc = acf.n_cribs as usize;
                let mut m48 = nxt_mask[af];
                for t in 0..anc {
                    let r = (acf.cribs[t].u_pos as usize) % ctx.p;
                    if ((newly_set_res >> r) & 1) != 0 {
                        let exp_ct = ctx.m.enc[acf.cribs[t].pt_ch as usize][nxt_key[r] as usize];
                        m48 &= ctx.uni.has_ch[acf.cribs[t].row as usize][exp_ct as usize];
                    }
                }
                if m48 == 0 {
                    ok = false;
                    break;
                }
                nxt_mask[af] = m48;
            }
            if ok {
                dfs_key(nxt_pin, nxt_key, nxt_mask, ctx);
            }
        }
    }

    let mut ctx = MrvCtx {
        part_tag,
        ct97,
        lay,
        uni,
        m,
        p,
        n_con,
        res_faces,
        lm,
        best_w,
        hits: 0,
        first_desc: first_hit_desc,
    };
    dfs_key(0, [255u8; 12], init_mask, &mut ctx);
    ctx.hits
}

/// Blind Holdout on `All-24!` (`p = 1..=4`): select `(key[0..p])` ONLY using `BERLINCLOCK` faces (`u >= 62`),
/// then check max `EASTNORTHEAST` letters achievable across valid `S_24` matchings!
fn holdout_bc_to_ene_24fact(
    lay: &CylinderLayout,
    uni: &UniBlocks48,
    m: &TableModel,
    p: usize,
) -> usize {
    // Enumerate `26^p` (`p <= 3`: `17,576`; for `p == 4`, build BC-only layout!)
    // Build BC-only sub-faces (`u_pos >= 62`)
    let active48: u64 = if lay.geom_kind == 1 { ((1u64 << 24) - 1) << 24 } else { (1u64 << 48) - 1 };
    let mut bc_faces: Vec<ConFace> = Vec::new();
    let stub = CribCell { row: 0, pt_ch: 0, u_pos: 0 };
    for cf in &lay.con_faces {
        let mut arr = [stub; 4];
        let mut cnt = 0usize;
        for t in 0..(cf.n_cribs as usize) {
            if cf.cribs[t].u_pos >= 62 {
                arr[cnt] = cf.cribs[t];
                cnt += 1;
            }
        }
        if cnt > 0 {
            bc_faces.push(ConFace { orig_face: cf.orig_face, n_cribs: cnt as u8, cribs: arr });
        }
    }
    bc_faces.sort_unstable_by(|a, b| b.n_cribs.cmp(&a.n_cribs));
    let n_bc = bc_faces.len();

    // Pre-filter intra-face same-residue on BC
    let mut init_bc = [active48; 24];
    let mut res_bc = [0u32; 8];
    for (fi, cf) in bc_faces.iter().enumerate() {
        let nc = cf.n_cribs as usize;
        for t in 0..nc { res_bc[(cf.cribs[t].u_pos as usize) % p] |= 1u32 << fi; }
    }

    let mut best_ene = 0usize;

    fn dfs_bc(
        pinned: u8,
        key_s: [u8; 4],
        cur_m: [u64; 24],
        p: usize,
        n_bc: usize,
        bc_faces: &[ConFace],
        res_bc: &[u32; 8],
        lay: &CylinderLayout,
        uni: &UniBlocks48,
        m: &TableModel,
        best_ene: &mut usize,
    ) {
        if pinned == ((1u8 << p) - 1) {
            // Verify BC alone has a valid `24`-matching for some `k`!
            let bc_f0 = bc_faces.iter().position(|cf| cf.orig_face == (lay.rots[0] % 24)).unwrap_or(usize::MAX);
            if let Some((k_hit, _)) = check_fixed_key_masks48(&cur_m, n_bc, lay.geom_kind, bc_f0) {
                let lo_m = if k_hit == 25 { 0 } else if k_hit == 24 { 0x00FF_FFFF } else { ((1u32 << (k_hit as usize + 1)) - 1) & 0x00FF_FFFF };
                let hi_m = if k_hit == 25 { 0x00FF_FFFF } else if k_hit == 24 { 0 } else { 0x00FF_FFFF ^ lo_m };
                let mut ene_possible = 0usize;
                for cf in &lay.con_faces {
                    for t in 0..(cf.n_cribs as usize) {
                        if cf.cribs[t].u_pos < 62 {
                            let exp_ct = m.enc[cf.cribs[t].pt_ch as usize][key_s[(cf.cribs[t].u_pos as usize) % p] as usize];
                            let m48 = uni.has_ch[cf.cribs[t].row as usize][exp_ct as usize];
                            let m24 = if k_hit == 25 {
                                ((m48 >> 24) as u32) & hi_m
                            } else {
                                ((m48 as u32) & lo_m) | (((m48 >> 24) as u32) & hi_m)
                            };
                            if m24 != 0 {
                                ene_possible += 1;
                            }
                        }
                    }
                }
                if ene_possible == 13 {
                    let mut full_m = [0u64; 24];
                    let mut all_ok = true;
                    for (fi, cf) in lay.con_faces.iter().enumerate() {
                        let mut fm = active_for_geom(lay.geom_kind);
                        for t in 0..(cf.n_cribs as usize) {
                            let exp_ct = m.enc[cf.cribs[t].pt_ch as usize][key_s[(cf.cribs[t].u_pos as usize) % p] as usize];
                            fm &= uni.has_ch[cf.cribs[t].row as usize][exp_ct as usize];
                        }
                        if fm == 0 { all_ok = false; break; }
                        full_m[fi] = fm;
                    }
                    if all_ok && check_fixed_key_masks48(&full_m, lay.con_faces.len(), lay.geom_kind, lay.f0_con_idx).is_some() {
                        *best_ene = 13;
                    }
                }
            }
            return;
        }
        // Pick first face in `bc_faces` with unpinned residue
        let mut bf = usize::MAX;
        let mut bpop = u32::MAX;
        for fi in 0..n_bc {
            let cf = &bc_faces[fi];
            if (0..(cf.n_cribs as usize)).any(|t| ((pinned >> ((cf.cribs[t].u_pos as usize) % p)) & 1) == 0) {
                let pop = cur_m[fi].count_ones();
                if pop == 0 { return; }
                if pop < bpop { bpop = pop; bf = fi; }
            }
        }
        if bf == usize::MAX { return; }
        let cf = &bc_faces[bf];
        let nc = cf.n_cribs as usize;
        let mut seen_p = [0u32; 48];
        let mut np = 0usize;
        let mut sl_b = cur_m[bf];
        'sl: while sl_b != 0 {
            let sl = sl_b.trailing_zeros() as usize;
            sl_b ^= 1u64 << sl;
            let mut nk = key_s;
            let mut npin = pinned;
            let mut nset = 0u8;
            let mut sig = 0u32;
            for t in 0..nc {
                let r = (cf.cribs[t].u_pos as usize) % p;
                let kv = m.req_k[cf.cribs[t].pt_ch as usize][uni.slices[sl][cf.cribs[t].row as usize] as usize];
                if ((npin >> r) & 1) != 0 {
                    if nk[r] != kv { continue 'sl; }
                } else {
                    nk[r] = kv;
                    npin |= 1u8 << r;
                    nset |= 1u8 << r;
                }
                sig = (sig << 6) | ((nk[r] as u32) + 1);
            }
            for q in 0..np { if seen_p[q] == sig { continue 'sl; } }
            seen_p[np] = sig; np += 1;
            let mut nm = cur_m;
            let mut aff = 0u32;
            let mut ri = nset;
            while ri != 0 { let r = ri.trailing_zeros() as usize; ri ^= 1u8 << r; aff |= res_bc[r]; }
            let mut ok = true;
            while aff != 0 {
                let af = aff.trailing_zeros() as usize;
                aff ^= 1u32 << af;
                let acf = &bc_faces[af];
                let mut m48 = nm[af];
                for t in 0..(acf.n_cribs as usize) {
                    let r = (acf.cribs[t].u_pos as usize) % p;
                    if ((nset >> r) & 1) != 0 {
                        let ect = m.enc[acf.cribs[t].pt_ch as usize][nk[r] as usize];
                        m48 &= uni.has_ch[acf.cribs[t].row as usize][ect as usize];
                    }
                }
                if m48 == 0 { ok = false; break; }
                nm[af] = m48;
            }
            if ok {
                dfs_bc(npin, nk, nm, p, n_bc, bc_faces, res_bc, lay, uni, m, best_ene);
                if *best_ene == 13 { return; }
            }
        }
    }

    #[inline(always)]
    fn active_for_geom(g: u8) -> u64 {
        if g == 1 { ((1u64 << 24) - 1) << 24 } else { (1u64 << 48) - 1 }
    }

    dfs_bc(0, [255u8; 4], init_bc, p, n_bc, &bc_faces, &res_bc, lay, uni, m, &mut best_ene);
    best_ene
}

// ============================================================================
// Shift Models & Pre-Indexed 41-Stream Primary Running-Key Corpus Index
// ============================================================================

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

const CORPUS_BLOOM_LOG2: usize = 28;
const CORPUS_BLOOM_WORDS: usize = 1usize << (CORPUS_BLOOM_LOG2 - 6);
const G1_64: u64 = 0x9E37_79B9_7F4A_7C15;
const G2_64: u64 = 0xBF58_476D_1CE4_E5B9;

struct CorpusRkIndex {
    bloom: Vec<u64>,
    entries: Vec<(u64, u32)>,
    stream_names: Vec<String>,
    stream_vals: Vec<Vec<u8>>,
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
                if vals.len() >= 55 {
                    let max_off = vals.len() - 54;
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
        while hi < self.entries.len() && self.entries[hi].0 == sig { hi += 1; }
        &self.entries[lo..hi]
    }
}

// ============================================================================
// Startup Exactness Oracles (`6! x 26^3` Miniature Brute-Force + `24!` Synthetic Recovery)
// ============================================================================

fn run_startup_oracles(phys_bank: &PhysicalWeltBank, core_36: &[TableModel], ak_16: &[TableModel]) -> usize {
    let mut checks = 0usize;

    // 1. Verify every physical Weltzeituhr route is an exact bijection on `0..97`!
    for rt in &phys_bank.routes {
        let mut seen = [false; 97];
        for &z in rt {
            let zu = z as usize;
            assert!(zu < 97 && !seen[zu]);
            seen[zu] = true;
        }
        checks += 1;
    }

    // 2. Miniature Exact Brute-Force Equivalence (`25 = 4x6 + 1`, ALL `6! = 720` permutations x ALL `26^2 = 676` keys = `486,720` states x 10 trials!)
    //    Verify bipartite-matching reduction matches 100% naive `6! x 26^2` brute force on both SAT and UNSAT cases!
    let mut lcg = 0xCAFE_BABE_1234_5678u64;
    let m0 = &core_36[0]; // STD Vig
    for trial in 0..10usize {
        let plant = (trial % 2) == 0;
        let crib_u = [3usize, 4, 5, 6, 7, 15, 16, 17, 18]; // 9 cribs in `0..25`
        let crib_p = [4u8, 0, 18, 19, 13, 1, 4, 17, 11];
        let mut ct25 = [0u8; 25];
        for i in 0..25 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            ct25[i] = ((lcg >> 16) % 26) as u8;
        }
        if plant {
            let mut pt25 = [0u8; 25];
            for i in 0..25 {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
                pt25[i] = ((lcg >> 16) % 26) as u8;
            }
            for (ci, &u) in crib_u.iter().enumerate() { pt25[u] = crib_p[ci]; }
            let k2 = [7u8, 19u8];
            let mut mid = [0u8; 25];
            for u in 0..25 { mid[u] = m0.enc[pt25[u] as usize][k2[u % 2] as usize]; }
            let perm6 = [3usize, 1, 5, 0, 4, 2]; // face `0` (len 5) is at rank `k = 3`!
            let mut z = 0usize;
            for &f in &perm6 {
                let h = if f == 0 { 5 } else { 4 };
                for r in 0..h {
                    ct25[z] = mid[r * 6 + f];
                    z += 1;
                }
            }
            assert_eq!(z, 25);
        }

        // A: Naive brute force over all `6! = 720` face perms x `26^2 = 676` keys
        let mut bf_sat = false;
        let mut perm = [0usize, 1, 2, 3, 4, 5];
        fn next_perm(a: &mut [usize]) -> bool {
            if a.len() < 2 { return false; }
            let mut i = a.len() - 2;
            while a[i] >= a[i + 1] {
                if i == 0 { return false; }
                i -= 1;
            }
            let mut j = a.len() - 1;
            while a[j] <= a[i] { j -= 1; }
            a.swap(i, j);
            a[(i + 1)..].reverse();
            true
        }
        loop {
            let mut rt25 = [0usize; 25];
            let mut z = 0usize;
            for &f in &perm {
                let h = if f == 0 { 5 } else { 4 };
                for r in 0..h { rt25[r * 6 + f] = z; z += 1; }
            }
            for ka in 0..26u8 {
                for kb in 0..26u8 {
                    let ks = [ka, kb];
                    if crib_u.iter().enumerate().all(|(ci, &u)| ct25[rt25[u]] == m0.enc[crib_p[ci] as usize][ks[u % 2] as usize]) {
                        bf_sat = true;
                        break;
                    }
                }
                if bf_sat { break; }
            }
            if bf_sat || !next_perm(&mut perm) { break; }
        }

        // B: Exact 12-slice (`S0[0..6], S1[0..6]`) + bipartite matching solver (forcing `face 0 -> S0[k]`)!
        let mut mt_sat = false;
        for ka in 0..26u8 {
            for kb in 0..26u8 {
                let ks = [ka, kb];
                for k in 0..6usize {
                    // Active 6 blocks: `0..=k` from `S0`, `(k+1)..6` from `S1`; `face 0` must match block `k`!
                    let mut blks = [[0u8; 4]; 6];
                    for r in 0..=k { for row in 0..4 { blks[r][row] = ct25[4 * r + row]; } }
                    for r in (k + 1)..6 { for row in 0..4 { blks[r][row] = ct25[4 * r + 1 + row]; } }
                    let mut adj6 = [0u32; 6];
                    let mut ok = true;
                    for f in 0..6usize {
                        let mut m6 = if f == 0 { 1u32 << k } else { (1u32 << 6) - 1 };
                        for (ci, &u) in crib_u.iter().enumerate() {
                            if u % 6 == f {
                                let row = u / 6;
                                let exp_c = m0.enc[crib_p[ci] as usize][ks[u % 2] as usize];
                                for r in 0..6 {
                                    if blks[r][row] != exp_c { m6 &= !(1u32 << r); }
                                }
                            }
                        }
                        if m6 == 0 { ok = false; break; }
                        adj6[f] = m6;
                    }
                    if ok && exact_bipartite_match_24(&adj6, 6).is_some() {
                        mt_sat = true;
                        break;
                    }
                }
                if mt_sat { break; }
            }
            if mt_sat { break; }
        }
        assert_eq!(bf_sat, mt_sat, "Miniature 6! x 26^2 brute-force mismatch on trial {}!", trial);
        if plant { assert!(mt_sat); }
        checks += 1;
    }

    // 3. Full `24!` Synthetic Recovery Oracles across 20 random `(S_24 perm, 4-ring rot, p=1..8 key)` instances!
    for trial in 0..20usize {
        let head1 = (trial % 4) == 3;
        let rots = [
            0u8,
            ((trial * 7 + 3) % 24) as u8,
            ((trial * 11 + 5) % 24) as u8,
            ((trial * 17 + 9) % 24) as u8,
        ];
        let p = 1 + (trial % 8);
        let lay = build_cylinder_layout("ora".to_string(), rots, head1);
        // Only test `p >= 5` on `res_comp_count[p] <= 3` or any `p <= 8` (even `trial` rots here):
        let mut pt97 = [0u8; 97];
        for u in 0..97 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            pt97[u] = ((lcg >> 16) % 26) as u8;
        }
        for i in 0..13 { pt97[21 + i] = ENE_PT[i]; }
        for j in 0..11 { pt97[63 + j] = BC_PT[j]; }

        let mut key_p = [0u8; 8];
        for r in 0..p {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            key_p[r] = ((lcg >> 16) % 26) as u8;
        }
        let m_use = &core_36[trial % 12];
        let mut mid97 = [0u8; 97];
        for u in 0..97 { mid97[u] = m_use.enc[pt97[u] as usize][key_p[u % p] as usize]; }

        // Random permutation in `S_24`!
        let mut perm24: [usize; 24] = std::array::from_fn(|i| i);
        for i in (1..24).rev() {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            perm24.swap(i, (lcg as usize) % (i + 1));
        }
        let mut cols: [Vec<u8>; 24] = std::array::from_fn(|_| Vec::with_capacity(5));
        let mut ct97 = [0u8; 97];
        if head1 {
            ct97[0] = mid97[0];
            for uc in 0..96usize {
                let f = ((uc % 24) + (rots[uc / 24] as usize)) % 24;
                cols[f].push(mid97[uc + 1]);
            }
            let mut z = 1usize;
            for &f in &perm24 {
                for &v in &cols[f] { ct97[z] = v; z += 1; }
            }
        } else {
            for u in 0..96usize {
                let f = ((u % 24) + (rots[u / 24] as usize)) % 24;
                cols[f].push(mid97[u]);
            }
            cols[0].push(mid97[96]);
            let mut z = 0usize;
            for &f in &perm24 {
                for &v in &cols[f] { ct97[z] = v; z += 1; }
            }
        }

        let uni = UniBlocks48::new(&ct97);
        let mut desc_opt = None;
        let mut bw_opt = None;
        let hits = solve_24fact_periodic_exact("ora", &ct97, &lay, &uni, m_use, p, None, &mut bw_opt, &mut desc_opt);
        assert!(hits >= 1, "All-24! MRV solver missed planted random S_24 x p={} cipher on trial {}!", p, trial);
        checks += 1;
    }

    let _ = ak_16;
    checks
}

// ============================================================================
// Job Evaluation (Part A + Part B1 + Part B2 + Part B3)
// ============================================================================

#[derive(Clone)]
struct HitRecord {
    part: &'static str,
    desc: String,
}

impl HitRecord {
    fn to_json(&self) -> String {
        format!("{{\"part\":\"{}\",\"desc\":\"{}\"}}", self.part, self.desc)
    }
}

#[derive(Clone)]
struct JobSummary {
    id: String,
    a1_phys_periodic_q3_hits: u64,
    a1_phys_holdout_best_ene: usize,
    a2_phys_autokey_hits: u64,
    a3_phys_primary_rk_hits: u64,
    b1_24fact_struct47_p1to8_hits: u64,
    b1_hits_by_p: [u64; 8],
    b1_24fact_holdout_best_ene: usize,
    b2_24fact_all13824_periodic_hits: u64,
    b2_per_hits_by_p: [u64; 8],
    b2_24fact_all13824_kw48_hits: u64,
    b2_24fact_all13824_pt_autokey_hits: u64,
    b3_24fact_primary_rk_hits: u64,
    best_24fact_witness: Option<BestWitness24>,
    sample_hit: Option<HitRecord>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a1_phys_periodic_q3_hits: 0,
            a1_phys_holdout_best_ene: 0,
            a2_phys_autokey_hits: 0,
            a3_phys_primary_rk_hits: 0,
            b1_24fact_struct47_p1to8_hits: 0,
            b1_hits_by_p: [0; 8],
            b1_24fact_holdout_best_ene: 0,
            b2_24fact_all13824_periodic_hits: 0,
            b2_per_hits_by_p: [0; 8],
            b2_24fact_all13824_kw48_hits: 0,
            b2_24fact_all13824_pt_autokey_hits: 0,
            b3_24fact_primary_rk_hits: 0,
            best_24fact_witness: None,
            sample_hit: None,
        }
    }

    fn to_json(&self) -> String {
        let arr8 = |a: &[u64; 8]| -> String {
            format!("[{}]", a.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
        };
        let bw = self.best_24fact_witness.as_ref().map_or("null".to_string(), |x| x.to_json());
        let sh = self.sample_hit.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a1_phys_periodic_q3_hits\":{},\"a1_phys_holdout_best_ene\":{},\"a2_phys_autokey_hits\":{},\"a3_phys_primary_rk_hits\":{},\"b1_24fact_struct47_p1to8_hits\":{},\"b1_hits_by_p\":{},\"b1_24fact_holdout_best_ene\":{},\"b2_24fact_all13824_periodic_hits\":{},\"b2_per_hits_by_p\":{},\"b2_24fact_all13824_kw48_hits\":{},\"b2_24fact_all13824_pt_autokey_hits\":{},\"b3_24fact_primary_rk_hits\":{},\"best_24fact_witness\":{},\"sample_hit\":{}}}",
            self.id,
            self.a1_phys_periodic_q3_hits,
            self.a1_phys_holdout_best_ene,
            self.a2_phys_autokey_hits,
            self.a3_phys_primary_rk_hits,
            self.b1_24fact_struct47_p1to8_hits,
            arr8(&self.b1_hits_by_p),
            self.b1_24fact_holdout_best_ene,
            self.b2_24fact_all13824_periodic_hits,
            arr8(&self.b2_per_hits_by_p),
            self.b2_24fact_all13824_kw48_hits,
            self.b2_24fact_all13824_pt_autokey_hits,
            self.b3_24fact_primary_rk_hits,
            bw,
            sh,
        )
    }
}

struct PrebuiltKeywordKey {
    desc: String,
    model_idx: usize, // index into `q3_16` (`core_36[0..16]`)
    enc_at_u: [u8; 97], // for a given `u`, `enc[PT_crib_at_u][k_val]`? Better: `k_at_u: [u8; 97]`!
}

fn build_kw48_shifted_keys(strips: &[AlphaStrip]) -> Vec<PrebuiltKeywordKey> {
    // Across `16` models (`strips[0..8]` Vig & Beau, where `k_shift = strip.pos_of[kw_ch]`)
    // and `48` primary Weltzeituhr/1989-city/Kryptos keywords x ALL cyclic phases `ph in 0..kw.len()`!
    let mut out = Vec::new();
    for (st_i, st) in strips[0..8].iter().enumerate() {
        for (s_off, s_nm) in [(0usize, "Vig"), (1usize, "Beau")] {
            let m_idx = st_i * 2 + s_off;
            for &kw in WELTZEITUHR_KEYWORDS_48 {
                let kb = kw.as_bytes();
                let klen = kb.len();
                for ph in 0..klen {
                    let mut k_at_u = [0u8; 97];
                    for u in 0..97 {
                        let ch = kb[(u + ph) % klen] - b'A';
                        k_at_u[u] = st.pos_of[ch as usize];
                    }
                    out.push(PrebuiltKeywordKey {
                        desc: format!("Q3_{}_{}/{}+{}", st.name, s_nm, kw, ph),
                        model_idx: m_idx,
                        enc_at_u: k_at_u,
                    });
                }
            }
        }
    }
    out
}

fn solve_single_job(
    job_id: &str,
    ct97: &[u8; 97],
    phys_bank: &PhysicalWeltBank,
    struct_layouts: &[CylinderLayout],
    all_rot_layouts: &[CylinderLayout],
    b3_rk_layouts: &[CylinderLayout],
    kw48_keys: &[PrebuiltKeywordKey],
    core_36: &[TableModel],
    extra_q3_96: &[TableModel],
    ak_16: &[TableModel],
    sm16: &[ShiftModel16],
    corpus_idx: &CorpusRkIndex,
    prim_streams: &[(String, Vec<u8>)],
    lm: &LmModels,
    n_threads: usize,
) -> JobSummary {
    let uni = UniBlocks48::new(ct97);
    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    // ========================================================================
    // PHASE 1: Part A (Physical 24-Gon Circular Weltzeituhr Bank ~46,000 Routes)
    // ========================================================================
    let next_pa = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_pa;
            let p_mtx = &partials[tid];
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut c_ene = [0u8; 13];
                let mut c_bc = [0u8; 11];
                let mut z_ene = [0usize; 13];
                let mut z_bc = [0usize; 11];
                let mut req_e = [0u8; 13];
                let mut req_b = [0u8; 11];

                loop {
                    let st = next_ref.fetch_add(128, Ordering::Relaxed);
                    if st >= phys_bank.routes.len() { break; }
                    let en = (st + 128).min(phys_bank.routes.len());

                    for r_id in st..en {
                        let rt = &phys_bank.routes[r_id];
                        for i in 0..13 {
                            let z = rt[21 + i] as usize;
                            z_ene[i] = z;
                            c_ene[i] = ct97[z];
                        }
                        for j in 0..11 {
                            let z = rt[63 + j] as usize;
                            z_bc[j] = z;
                            c_bc[j] = ct97[z];
                        }

                        // A1: Periodic / 128-Q3 (`p = 1..=12` Both Orders + Holdout `p = 1..=5`)
                        for (mi, m) in core_36.iter().enumerate() {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                            'p0: for p in 1..=12usize {
                                let mut slot = [255u8; 12];
                                for i in 0..13 {
                                    let r = (21 + i) % p;
                                    if slot[r] == 255 { slot[r] = req_e[i]; }
                                    else if slot[r] != req_e[i] { continue 'p0; }
                                }
                                for j in 0..11 {
                                    let r = (63 + j) % p;
                                    if slot[r] == 255 { slot[r] = req_b[j]; }
                                    else if slot[r] != req_b[j] { continue 'p0; }
                                }
                                rep.a1_phys_periodic_q3_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord {
                                        part: "PartA1_PhysPeriodic_SubTrans",
                                        desc: format!("{}/p={}/rt={}", m.desc, p, phys_bank.names[r_id]),
                                    });
                                }
                            }

                            if mi < 8 {
                                for p in 1..=5usize {
                                    let mut slot_b = [255u8; 8];
                                    let mut b_ok = true;
                                    for j in 0..11 {
                                        let r = (63 + j) % p;
                                        if slot_b[r] == 255 { slot_b[r] = req_b[j]; }
                                        else if slot_b[r] != req_b[j] { b_ok = false; break; }
                                    }
                                    if b_ok {
                                        let mut em = 0usize;
                                        for i in 0..13 {
                                            if slot_b[(21 + i) % p] == req_e[i] { em += 1; }
                                        }
                                        if em > rep.a1_phys_holdout_best_ene {
                                            rep.a1_phys_holdout_best_ene = em;
                                        }
                                    }
                                }
                            }

                            'p1: for p in 1..=12usize {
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
                                rep.a1_phys_periodic_q3_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord {
                                        part: "PartA1_PhysPeriodic_TransSub",
                                        desc: format!("{}/p={}/rt={}", m.desc, p, phys_bank.names[r_id]),
                                    });
                                }
                            }
                        }

                        for m in extra_q3_96 {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }
                            'pex: for p in 1..=10usize {
                                let mut slot = [255u8; 12];
                                for i in 0..13 {
                                    let r = (21 + i) % p;
                                    if slot[r] == 255 { slot[r] = req_e[i]; }
                                    else if slot[r] != req_e[i] { continue 'pex; }
                                }
                                for j in 0..11 {
                                    let r = (63 + j) % p;
                                    if slot[r] == 255 { slot[r] = req_b[j]; }
                                    else if slot[r] != req_b[j] { continue 'pex; }
                                }
                                rep.a1_phys_periodic_q3_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord {
                                        part: "PartA1_PhysExtraQ3_SubTrans",
                                        desc: format!("{}/p={}/rt={}", m.desc, p, phys_bank.names[r_id]),
                                    });
                                }
                            }
                        }

                        // A2: PT/CT Autokey (`L=1..9` Sub->Trans & `L=1..11` Trans->CT)
                        for m in ak_16 {
                            for i in 0..13 { req_e[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { req_b[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }
                            for l in 1..=9usize {
                                if (l..13).all(|i| req_e[i] == ENE_PT[i - l]) && (l..11).all(|j| req_b[j] == BC_PT[j - l]) {
                                    rep.a2_phys_autokey_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartA2_PhysPTAutokey_SubTrans",
                                            desc: format!("{}/L={}/rt={}", m.desc, l, phys_bank.names[r_id]),
                                        });
                                    }
                                }
                                if (l..13).all(|i| req_e[i] == c_ene[i - l]) && (l..11).all(|j| req_b[j] == c_bc[j - l]) {
                                    rep.a2_phys_autokey_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartA2_PhysCTAutokey_SubTrans",
                                            desc: format!("{}/L={}/rt={}", m.desc, l, phys_bank.names[r_id]),
                                        });
                                    }
                                }
                            }
                            for l in 1..=11usize {
                                let ok = (0..13).all(|i| z_ene[i] < l || req_e[i] == ct97[z_ene[i] - l])
                                    && (0..11).all(|j| z_bc[j] < l || req_b[j] == ct97[z_bc[j] - l]);
                                if ok {
                                    rep.a2_phys_autokey_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartA2_PhysCTAutokey_TransSub",
                                            desc: format!("{}/L={}/rt={}", m.desc, l, phys_bank.names[r_id]),
                                        });
                                    }
                                }
                            }
                        }

                        // A3: Bloom-Indexed 41-Stream Primary Running Keys (`gap = 42`)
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
                                if off + 53 > vals.len() { continue; }
                                let sk_d = (req0 - (vals[off] as i32)).rem_euclid(26);
                                let mut bc_ok = true;
                                for j in 0..11 {
                                    let rj = sm.req_ak[BC_PT[j] as usize][c_bc[j] as usize] as i32;
                                    if ((vals[off + 42 + j] as i32 + sk_d).rem_euclid(26)) != rj {
                                        bc_ok = false;
                                        break;
                                    }
                                }
                                if bc_ok {
                                    rep.a3_phys_primary_rk_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        let s_nm = &corpus_idx.stream_names[s_ak_id >> 1];
                                        let ak_nm = if (s_ak_id & 1) == 1 { "KRY" } else { "STD" };
                                        let d_shift = (sm.sk * sk_d).rem_euclid(26);
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartA3_PhysPrimaryRK_SubTrans",
                                            desc: format!("{}/pos={}/ac={}/ap={}/ak={}/sp={}/sk={}/d={}/rt={}", s_nm, off, sm.ac_nm, sm.ap_nm, ak_nm, sm.sp, sm.sk, d_shift, phys_bank.names[r_id]),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // ========================================================================
    // PHASE 2: Part B1 (47 Structured Ring States x All 3 Geometries x ALL 24! Permutations
    //                   x ALL 26^p Keys `p = 1..8` across 12 Core Models + Holdout `p = 1..4`
    //                   + PT-Autokey `L = 1..5` across 8 Models)
    // ========================================================================
    let models_12: Vec<&TableModel> = (0..10).map(|i| &core_36[i]).chain([&core_36[32], &core_36[34]]).collect();
    let next_b1 = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_b1;
            let p_mtx = &partials[tid];
            let uni_ref = &uni;
            let m12_ref = &models_12;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut mask48 = [0u64; 24];

                loop {
                    let li = next_ref.fetch_add(1, Ordering::Relaxed);
                    if li >= struct_layouts.len() { break; }
                    let lay = &struct_layouts[li];

                    for (mi, &m) in m12_ref.iter().enumerate() {
                        for p in 1..=8usize {
                            let mut h_desc = None;
                            let h = solve_24fact_periodic_exact("B1", ct97, lay, uni_ref, m, p, Some(lm), &mut rep.best_24fact_witness, &mut h_desc);
                            if h > 0 {
                                rep.b1_24fact_struct47_p1to8_hits += h;
                                rep.b1_hits_by_p[p - 1] += h;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord { part: "PartB1_All24Fact_StructPeriodic", desc: h_desc.unwrap() });
                                }
                            }
                        }
                        if mi < 4 {
                            for p in 1..=4usize {
                                let he = holdout_bc_to_ene_24fact(lay, uni_ref, m, p);
                                if he > rep.b1_24fact_holdout_best_ene {
                                    rep.b1_24fact_holdout_best_ene = he;
                                }
                            }
                        }
                    }

                    // PT-Autokey `L = 1..=5` on Structured Ring States
                    let active48: u64 = if lay.geom_kind == 1 { ((1u64 << 24) - 1) << 24 } else { (1u64 << 48) - 1 };
                    let ene_u0 = 21u8;
                    let bc_u0 = 63u8;
                    for ak_m in &ak_16[0..8] {
                        for l in 1..=5usize {
                            let mut all_ok = true;
                            for (fi, cf) in lay.con_faces.iter().enumerate() {
                                let mut m48 = active48;
                                for t in 0..(cf.n_cribs as usize) {
                                    let u = cf.cribs[t].u_pos;
                                    if u >= ene_u0 + (l as u8) && u < ene_u0 + 13 {
                                        let k_pt = ENE_PT[(u - ene_u0) as usize - l];
                                        let ect = ak_m.enc[cf.cribs[t].pt_ch as usize][k_pt as usize];
                                        m48 &= uni_ref.has_ch[cf.cribs[t].row as usize][ect as usize];
                                    } else if u >= bc_u0 + (l as u8) && u < bc_u0 + 11 {
                                        let k_pt = BC_PT[(u - bc_u0) as usize - l];
                                        let ect = ak_m.enc[cf.cribs[t].pt_ch as usize][k_pt as usize];
                                        m48 &= uni_ref.has_ch[cf.cribs[t].row as usize][ect as usize];
                                    }
                                }
                                if m48 == 0 { all_ok = false; break; }
                                mask48[fi] = m48;
                            }
                            if all_ok {
                                if let Some((kh, _)) = check_fixed_key_masks48(&mask48, lay.con_faces.len(), lay.geom_kind, lay.f0_con_idx) {
                                    rep.b2_24fact_all13824_pt_autokey_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartB2_All24Fact_PTAutokey",
                                            desc: format!("{}/L={}/rot={}/k={}", ak_m.desc, l, lay.rot_desc, kh),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // ========================================================================
    // PHASE 3: Part B2 (ALL `24^3 = 13,824` Independent 4-Ring Rotations x All 3 Geometries
    //                   x ALL 24! Permutations:
    //                     * `p = 1..4` ALL `26^p` keys unconditionally & `p = 5..8` when `res_comp_count[p] <= 3`
    //                     * 48 Primary Weltzeituhr/1989-City/Kryptos Keywords (all cyclic phases) x 16 Models
    //                     * `PT-Autokey` `L = 1..3` over ALL `26^L` primers x 8 Models)
    // ========================================================================
    let next_b2 = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_b2;
            let p_mtx = &partials[tid];
            let uni_ref = &uni;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut mask48 = [0u64; 24];

                loop {
                    let st = next_ref.fetch_add(32, Ordering::Relaxed);
                    if st >= all_rot_layouts.len() { break; }
                    let en = (st + 32).min(all_rot_layouts.len());

                    for li in st..en {
                        let lay = &all_rot_layouts[li];
                        let n_con = lay.con_faces.len();
                        let active48: u64 = if lay.geom_kind == 1 { ((1u64 << 24) - 1) << 24 } else { (1u64 << 48) - 1 };

                        // 1. Arbitrary `26^p` periodic keys (`p=1..4` unconditional, `p=5..8` when `res_comp_count[p] <= 3`) across 4 core models
                        for m in &core_36[0..4] {
                            for p in 1..=8usize {
                                if p >= 5 && lay.res_comp_count[p] > 3 { continue; }
                                let mut h_desc = None;
                                let h = solve_24fact_periodic_exact("B2", ct97, lay, uni_ref, m, p, Some(lm), &mut rep.best_24fact_witness, &mut h_desc);
                                if h > 0 {
                                    rep.b2_24fact_all13824_periodic_hits += h;
                                    rep.b2_per_hits_by_p[p - 1] += h;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord { part: "PartB2_All24Fact_13824Rot_Periodic", desc: h_desc.unwrap() });
                                    }
                                }
                            }
                        }

                        // 2. 48 Primary Weltzeituhr/1989-Photographed-City/Kryptos Keywords (all phases) x 16 Models
                        'kw_lp: for kwk in kw48_keys {
                            let m = &core_36[kwk.model_idx];
                            for (fi, cf) in lay.con_faces.iter().enumerate() {
                                let mut m48 = active48;
                                for t in 0..(cf.n_cribs as usize) {
                                    let ect = m.enc[cf.cribs[t].pt_ch as usize][kwk.enc_at_u[cf.cribs[t].u_pos as usize] as usize];
                                    m48 &= uni_ref.has_ch[cf.cribs[t].row as usize][ect as usize];
                                    if m48 == 0 { continue 'kw_lp; }
                                }
                                mask48[fi] = m48;
                            }
                            if let Some((kh, _)) = check_fixed_key_masks48(&mask48, n_con, lay.geom_kind, lay.f0_con_idx) {
                                rep.b2_24fact_all13824_kw48_hits += 1;
                                if rep.sample_hit.is_none() {
                                    rep.sample_hit = Some(HitRecord {
                                        part: "PartB2_All24Fact_13824Rot_Keyword48",
                                        desc: format!("{}/rot={}/k={}", kwk.desc, lay.rot_desc, kh),
                                    });
                                }
                            }
                        }

                        // 3. `PT-Autokey` (`L = 1..=3` across ALL 13,824 rotations) x 8 Models
                        for ak_m in &ak_16[0..8] {
                            'ak_lp: for l in 1..=3usize {
                                for (fi, cf) in lay.con_faces.iter().enumerate() {
                                    let mut m48 = active48;
                                    for t in 0..(cf.n_cribs as usize) {
                                        let u = cf.cribs[t].u_pos;
                                        if u >= 21 + (l as u8) && u < 34 {
                                            let k_pt = ENE_PT[(u - 21) as usize - l];
                                            let ect = ak_m.enc[cf.cribs[t].pt_ch as usize][k_pt as usize];
                                            m48 &= uni_ref.has_ch[cf.cribs[t].row as usize][ect as usize];
                                        } else if u >= 63 + (l as u8) && u < 74 {
                                            let k_pt = BC_PT[(u - 63) as usize - l];
                                            let ect = ak_m.enc[cf.cribs[t].pt_ch as usize][k_pt as usize];
                                            m48 &= uni_ref.has_ch[cf.cribs[t].row as usize][ect as usize];
                                        }
                                    }
                                    if m48 == 0 { continue 'ak_lp; }
                                    mask48[fi] = m48;
                                }
                                if let Some((kh, _)) = check_fixed_key_masks48(&mask48, n_con, lay.geom_kind, lay.f0_con_idx) {
                                    rep.b2_24fact_all13824_pt_autokey_hits += 1;
                                    if rep.sample_hit.is_none() {
                                        rep.sample_hit = Some(HitRecord {
                                            part: "PartB2_All24Fact_13824Rot_PTAutokey",
                                            desc: format!("{}/L={}/rot={}/k={}", ak_m.desc, l, lay.rot_desc, kh),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // ========================================================================
    // PHASE 4: Part B3 (ALL `24!` Permutations on Pure `w=24` & Compass-ENE Ring Twists
    //                   x All 3 Geometries x ALL 41 Primary-Source Running-Key Streams = 2.21M chars x 16 Models!)
    // ========================================================================
    let mut rk_chunks: Vec<(usize, usize, usize)> = Vec::new();
    for (si, (_, bytes)) in prim_streams.iter().enumerate() {
        if bytes.len() < 76 { continue; }
        let max_t = bytes.len() - 75;
        let mut st = 0usize;
        while st < max_t {
            let en = (st + 8192).min(max_t);
            rk_chunks.push((si, st, en));
            st = en;
        }
    }

    let next_b3 = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_b3;
            let p_mtx = &partials[tid];
            let uni_ref = &uni;
            let chunks_ref = &rk_chunks;
            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut mask48 = [0u64; 24];

                loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= chunks_ref.len() { break; }
                    let (si, t_st, t_en) = chunks_ref[ci];
                    let (s_nm, raw) = &prim_streams[si];

                    for lay in b3_rk_layouts {
                        let n_con = lay.con_faces.len();
                        let active48: u64 = if lay.geom_kind == 1 { ((1u64 << 24) - 1) << 24 } else { (1u64 << 48) - 1 };

                        for ak_m in ak_16 {
                            for off in t_st..t_en {
                                let mut ok = true;
                                for (fi, cf) in lay.con_faces.iter().enumerate() {
                                    let mut m48 = active48;
                                    for t in 0..(cf.n_cribs as usize) {
                                        let u = cf.cribs[t].u_pos as usize;
                                        let k_ch = raw[off + u];
                                        let ect = ak_m.enc[cf.cribs[t].pt_ch as usize][k_ch as usize];
                                        m48 &= uni_ref.has_ch[cf.cribs[t].row as usize][ect as usize];
                                        if m48 == 0 { ok = false; break; }
                                    }
                                    if !ok { break; }
                                    mask48[fi] = m48;
                                }
                                if ok {
                                    if let Some((kh, _)) = check_fixed_key_masks48(&mask48, n_con, lay.geom_kind, lay.f0_con_idx) {
                                        rep.b3_24fact_primary_rk_hits += 1;
                                        if rep.sample_hit.is_none() {
                                            rep.sample_hit = Some(HitRecord {
                                                part: "PartB3_All24Fact_PrimaryRK",
                                                desc: format!("{}/pos={}/{}/rot={}/k={}", s_nm, off, ak_m.desc, lay.rot_desc, kh),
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
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        out.a1_phys_periodic_q3_hits += loc.a1_phys_periodic_q3_hits;
        if loc.a1_phys_holdout_best_ene > out.a1_phys_holdout_best_ene {
            out.a1_phys_holdout_best_ene = loc.a1_phys_holdout_best_ene;
        }
        out.a2_phys_autokey_hits += loc.a2_phys_autokey_hits;
        out.a3_phys_primary_rk_hits += loc.a3_phys_primary_rk_hits;
        out.b1_24fact_struct47_p1to8_hits += loc.b1_24fact_struct47_p1to8_hits;
        for idx in 0..8 {
            out.b1_hits_by_p[idx] += loc.b1_hits_by_p[idx];
            out.b2_per_hits_by_p[idx] += loc.b2_per_hits_by_p[idx];
        }
        if loc.b1_24fact_holdout_best_ene > out.b1_24fact_holdout_best_ene {
            out.b1_24fact_holdout_best_ene = loc.b1_24fact_holdout_best_ene;
        }
        out.b2_24fact_all13824_periodic_hits += loc.b2_24fact_all13824_periodic_hits;
        out.b2_24fact_all13824_kw48_hits += loc.b2_24fact_all13824_kw48_hits;
        out.b2_24fact_all13824_pt_autokey_hits += loc.b2_24fact_all13824_pt_autokey_hits;
        out.b3_24fact_primary_rk_hits += loc.b3_24fact_primary_rk_hits;
        if let Some(bw) = loc.best_24fact_witness {
            let take = match &out.best_24fact_witness {
                None => true,
                Some(cur) => (bw.l1_unk73 > cur.l1_unk73 + 1e-9) || ((bw.l1_unk73 - cur.l1_unk73).abs() <= 1e-9 && bw.l2_unk73 > cur.l2_unk73),
            };
            if take { out.best_24fact_witness = Some(bw); }
        }
        if out.sample_hit.is_none() && loc.sample_hit.is_some() {
            out.sample_hit = loc.sample_hit;
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut strips_path = String::new();
    let mut rk_list_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--strips" => { strips_path = args[i + 1].clone(); i += 2; }
            "--rk_list" => { rk_list_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }
    let lm = LmModels::load(&lm_path);

    let mut strips: Vec<AlphaStrip> = Vec::new();
    for line in BufReader::new(File::open(&strips_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        strips.push(AlphaStrip::new(cols[0].to_string(), cols[1]));
    }
    assert_eq!(strips.len(), 64);

    let t_init = Instant::now();
    let phys_bank = build_physical_weltzeituhr_bank();
    let (core_36, extra_q3_96, ak_16) = build_models(&strips);
    let (sm16, kry_pos) = build_16_shift_models();
    let kw48_keys = build_kw48_shifted_keys(&strips);

    // Build 47 structured ring states x 2 geom_kinds (`94` layouts), ALL 13,824 4-ring states x 2 geom_kinds (`27,648` layouts), and 6 B3 RK layouts!
    let mut struct_rots: Vec<(String, [u8; 4])> = Vec::with_capacity(47);
    struct_rots.push(("w24_0_0_0".to_string(), [0, 0, 0, 0]));
    for s in 1..24u8 {
        struct_rots.push((format!("prog_{}", s), [0, s, (2 * s) % 24, (3 * s) % 24]));
        struct_rots.push((format!("kunsch_{}", s), [0, s, 0, s]));
    }
    let mut struct_layouts = Vec::with_capacity(struct_rots.len() * 2);
    for (nm, r) in &struct_rots {
        struct_layouts.push(build_cylinder_layout(nm.clone(), *r, false));
        struct_layouts.push(build_cylinder_layout(format!("{}_head1", nm), *r, true));
    }

    let mut all_rot_layouts = Vec::with_capacity(13_824 * 2);
    for r1 in 0..24u8 {
        for r2 in 0..24u8 {
            for r3 in 0..24u8 {
                let nm = format!("r_{}_{}_{}", r1, r2, r3);
                all_rot_layouts.push(build_cylinder_layout(nm.clone(), [0, r1, r2, r3], false));
                all_rot_layouts.push(build_cylinder_layout(format!("{}_h1", nm), [0, r1, r2, r3], true));
            }
        }
    }

    let mut b3_rk_layouts = Vec::with_capacity(6);
    for (nm, r) in [("w24", [0u8, 0, 0, 0]), ("ene5", [0, 5, 10, 15]), ("ene9", [0, 9, 18, 3])] {
        b3_rk_layouts.push(build_cylinder_layout(nm.to_string(), r, false));
        b3_rk_layouts.push(build_cylinder_layout(format!("{}_h1", nm), r, true));
    }

    let ora_cnt = run_startup_oracles(&phys_bank, &core_36, &ak_16);
    println!(
        "  [Rust] Built {} physical Weltzeituhr routes, 27,648 All-24! cylinder layouts, & {} kw48 phases; {} exactness oracles PASS in {:.2}s",
        phys_bank.routes.len(),
        kw48_keys.len(),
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
        "  [Rust] Indexed {} 60-bit corpus positions across 41 primary streams in {:.2}s",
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
            jid, ct, &phys_bank, &struct_layouts, &all_rot_layouts, &b3_rk_layouts,
            &kw48_keys, &core_36, &extra_q3_96, &ak_16, &sm16, &corpus_idx, &prim_streams, &lm, n_threads,
        );
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across Physical 24-Gon & All-24! Cylinder spaces in {:.2}s", jobs.len(), t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"physical_weltzeituhr_routes\": {},", phys_bank.routes.len()).unwrap();
    writeln!(out, "  \"all_rot_cylinder_layouts\": {},", all_rot_layouts.len()).unwrap();
    writeln!(out, "  \"kw48_shifted_phases\": {},", kw48_keys.len()).unwrap();
    writeln!(out, "  \"corpus_indexed_positions\": {},", corpus_idx.entries.len()).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
