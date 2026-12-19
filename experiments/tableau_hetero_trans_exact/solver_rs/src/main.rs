//! Exact CSP solver for Heterogeneous Sculpture-Tableau Substitution (Outer STD x Inner KRYPTOS)
//! combined with:
//!   1. Single ragged columnar transposition (w = 2..15, p = 2..12, length-profile + MRV exact DFS)
//!      including BC-only holdout prediction (p = 2..4 -> ENE score).
//!   2. AMSCO transposition (w = 3..14, p = 2..12, chk1/chk2 + even-w seq1/seq2).
//!   3. General permutation bank (20,860 bank + W=7..32 linear shear shifts) x p = 2..12
//!      including BC-only holdout prediction (p = 2..4 -> ENE score).
//!   4. One-ciphertext-error tolerance (sub, del, ins = 609 error variants) x columnar (w = 2..12)
//!      & AMSCO (w = 3..11) x p = 2..12.
//!   5. Heterogeneous PT/CT-Autokey (w = 2..14, L = 1..12, 128 settings per (w, L):
//!      2 (A_P, A_C) x 2 A_K x 4 sign pairs x 2 PT/CT x 2 orders x 2 directions),
//!      verified at startup against a small-modulus M=5 brute-force oracle across all 128 modes.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const NONE: u8 = 255;
const WILD: u8 = 255;

#[derive(Clone)]
struct Variant {
    kind: &'static str,
    x: i32,
    shifts: Vec<i32>,
    drop: i32,
    ct: Vec<u8>,
    crib_at: Vec<u8>,
}

fn build_cribs(len: usize, cribs: &[(i32, Vec<u8>)], shifts: &[i32], drop: i32) -> Option<Vec<u8>> {
    let mut at = vec![NONE; len];
    let mut n = 0i32;
    for (wi, (start, word)) in cribs.iter().enumerate() {
        for (o, &ch) in word.iter().enumerate() {
            let pos = start + shifts[wi] + o as i32;
            if pos < 0 || pos as usize >= len {
                return None;
            }
            if n != drop {
                at[pos as usize] = ch;
            }
            n += 1;
        }
    }
    Some(at)
}

fn build_error_variants(ct: &[u8], cribs: &[(i32, Vec<u8>)], include_errors: bool) -> Vec<Variant> {
    let n = ct.len();
    let ncrib: usize = cribs.iter().map(|(_, w)| w.len()).sum();
    let nw = cribs.len();
    let zero = vec![0i32; nw];
    let convs = |d: i32| -> Vec<Vec<i32>> {
        (0..=nw)
            .rev()
            .map(|k| (0..nw).map(|i| if i < k { 0 } else { d }).collect())
            .collect()
    };
    let mut out = Vec::new();
    out.push(Variant {
        kind: "base",
        x: -1,
        shifts: zero.clone(),
        drop: -1,
        ct: ct.to_vec(),
        crib_at: build_cribs(n, cribs, &zero, -1).unwrap(),
    });
    if !include_errors {
        return out;
    }
    for d in 0..ncrib as i32 {
        out.push(Variant {
            kind: "sub",
            x: -1,
            shifts: zero.clone(),
            drop: d,
            ct: ct.to_vec(),
            crib_at: build_cribs(n, cribs, &zero, d).unwrap(),
        });
    }
    for x in 0..=n {
        let mut c2 = ct.to_vec();
        c2.insert(x, WILD);
        for sh in convs(1) {
            if let Some(at) = build_cribs(n + 1, cribs, &sh, -1) {
                out.push(Variant {
                    kind: "del",
                    x: x as i32,
                    shifts: sh,
                    drop: -1,
                    ct: c2.clone(),
                    crib_at: at,
                });
            }
        }
    }
    for x in 0..n {
        let mut c2 = ct.to_vec();
        c2.remove(x);
        for sh in convs(-1) {
            if let Some(at) = build_cribs(n - 1, cribs, &sh, -1) {
                out.push(Variant {
                    kind: "ins",
                    x: x as i32,
                    shifts: sh,
                    drop: -1,
                    ct: c2.clone(),
                    crib_at: at,
                });
            }
        }
    }
    out
}

fn build_columns(l: usize, w: usize, trans: &str, start: usize, seq: bool) -> Vec<Vec<usize>> {
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); w];
    if trans == "col" {
        for g in 0..l {
            cols[g % w].push(g);
        }
        return cols;
    }
    let mut pos = 0usize;
    let mut cell = 0usize;
    let mut row = 0usize;
    while pos < l {
        for c in 0..w {
            if pos >= l {
                break;
            }
            let parity = if seq { cell % 2 } else { (row + c) % 2 };
            let cap = if parity == 0 { start } else { 3 - start };
            let take = cap.min(l - pos);
            for _ in 0..take {
                cols[c].push(pos);
                pos += 1;
            }
            cell += 1;
        }
        row += 1;
    }
    cols
}

fn grid_variants(trans: &str, w: usize) -> Vec<(&'static str, usize, bool)> {
    if trans == "col" {
        return vec![("col", 0, false)];
    }
    let mut v = vec![("chk1", 1, false), ("chk2", 2, false)];
    if w % 2 == 0 {
        v.push(("seq1", 1, true));
        v.push(("seq2", 2, true));
    }
    v
}

#[derive(Clone, Copy)]
struct PerSetting {
    w: usize,
    p: usize,
    q2: bool,        // true: PT=STD, CT=KRY (Quagmire II); false: PT=KRY, CT=STD (Quagmire I)
    beau: bool,      // false: r_C(C) = r_P(P) + k; true: r_C(C) = k - r_P(P)
    trans_sub: bool, // false: Sub->Trans; true: Trans->Sub
    inv: bool,       // false: fwd; true: inv
}

struct PerJobOut {
    nodes: u64,
    solutions: u64,
    capped: bool,
    stored: Vec<(Vec<u8>, Vec<u8>)>, // (col_order, key)
}

/// Fast length-profile + MRV exact solver for single columnar transposition (handles w up to 15 rapidly).
fn solve_periodic_col_profile(
    v: &Variant,
    s: PerSetting,
    cols: &[Vec<usize>],
    pt_idx: &[u8; 26],
    ct_idx: &[u8; 26],
    cap: u64,
    maxsol: usize,
) -> PerJobOut {
    let l = v.ct.len();
    let w = s.w;
    let full = l / w;
    let rem = l % w;
    let lens: Vec<usize> = cols.iter().map(|c| c.len()).collect();

    // Precompute table[c][start] -> (begin, end, ok)
    let stride = l + 1;
    let mut ranges: Vec<(u32, u32, bool)> = vec![(0, 0, false); w * stride];
    let mut ent: Vec<(u8, u8)> = Vec::new();
    for c in 0..w {
        for start in 0..=(l - lens[c]) {
            let b = ent.len();
            let mut seen = [NONE; 16];
            let mut ok = true;
            for row in 0..lens[c] {
                let g = cols[c][row];
                let (ipt, ict) = if s.inv { (start + row, g) } else { (g, start + row) };
                let pl = v.crib_at[ipt];
                let cl = v.ct[ict];
                if pl == NONE || cl == WILD {
                    continue;
                }
                let pi = pt_idx[pl as usize];
                let ci = ct_idx[cl as usize];
                let kv = if s.beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                let res = (if s.trans_sub { ict } else { ipt }) % s.p;
                if seen[res] == NONE {
                    seen[res] = kv;
                    ent.push((res as u8, kv));
                } else if seen[res] != kv {
                    ok = false;
                    break;
                }
            }
            if !ok {
                ent.truncate(b);
            }
            ranges[c * stride + start] = (b as u32, ent.len() as u32, ok);
        }
    }

    // Enumerate all C(w, rem) length profiles: bitmask of ranks (0..w) that take length (full+1).
    let mut profiles: Vec<u16> = Vec::new();
    if rem == 0 {
        profiles.push(0);
    } else {
        for mask in 0u16..(1u16 << w) {
            if mask.count_ones() as usize == rem {
                profiles.push(mask);
            }
        }
    }

    let mut total_nodes = 0u64;
    let mut total_sols = 0u64;
    let mut capped = false;
    let mut stored: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

    for &prof in &profiles {
        let mut rank_start = [0usize; 16];
        let mut rank_len = [0usize; 16];
        let mut cur = 0usize;
        for r in 0..w {
            rank_start[r] = cur;
            let rl = if (prof & (1 << r)) != 0 { full + 1 } else { full };
            rank_len[r] = rl;
            cur += rl;
        }

        // For each rank r, collect candidate columns c (with lens[c] == rank_len[r]) that are locally valid
        let mut cand_cols: [u16; 16] = [0; 16];
        let mut cand_cnt: [u8; 16] = [0; 16];
        let mut possible = true;
        for r in 0..w {
            let st = rank_start[r];
            let rl = rank_len[r];
            let mut m = 0u16;
            let mut cnt = 0u8;
            for c in 0..w {
                if lens[c] == rl && ranges[c * stride + st].2 {
                    m |= 1 << c;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                possible = false;
                break;
            }
            cand_cols[r] = m;
            cand_cnt[r] = cnt;
        }
        if !possible {
            continue;
        }

        // Order ranks by MRV (fewest valid columns first; tie-break by most constraint entries)
        let mut rank_order: Vec<usize> = (0..w).collect();
        rank_order.sort_by_key(|&r| {
            let st = rank_start[r];
            let mut tot_ent = 0u32;
            for c in 0..w {
                if (cand_cols[r] & (1 << c)) != 0 {
                    let (b, e, _) = ranges[c * stride + st];
                    tot_ent += e - b;
                }
            }
            (cand_cnt[r], std::cmp::Reverse(tot_ent))
        });

        struct ProfCtx<'a> {
            w: usize,
            p: usize,
            stride: usize,
            rank_order: &'a [usize],
            rank_start: &'a [usize; 16],
            cand_cols: &'a [u16; 16],
            ranges: &'a [(u32, u32, bool)],
            ent: &'a [(u8, u8)],
            perm: [u8; 16],
            nodes: u64,
            cap: u64,
            capped: bool,
            sols: u64,
            maxsol: usize,
            stored: &'a mut Vec<(Vec<u8>, Vec<u8>)>,
        }

        fn dfs_prof(cx: &mut ProfCtx, step: usize, used: u16, key: [u8; 16]) {
            if step == cx.w {
                cx.sols += 1;
                if cx.stored.len() < cx.maxsol {
                    cx.stored.push((cx.perm[..cx.w].to_vec(), key[..cx.p].to_vec()));
                }
                return;
            }
            cx.nodes += 1;
            if cx.nodes >= cx.cap {
                cx.capped = true;
                return;
            }
            let r = cx.rank_order[step];
            let st = cx.rank_start[r];
            let mut avail = cx.cand_cols[r] & !used;
            while avail != 0 {
                let c = avail.trailing_zeros() as usize;
                avail &= avail - 1;
                let (b, e, _) = cx.ranges[c * cx.stride + st];
                let mut nk = key;
                let mut good = true;
                for &(res, kv) in &cx.ent[b as usize..e as usize] {
                    let cur = nk[res as usize];
                    if cur == NONE {
                        nk[res as usize] = kv;
                    } else if cur != kv {
                        good = false;
                        break;
                    }
                }
                if !good {
                    continue;
                }
                cx.perm[r] = c as u8;
                dfs_prof(cx, step + 1, used | (1 << c), nk);
                if cx.capped {
                    return;
                }
            }
        }

        let mut cx = ProfCtx {
            w,
            p: s.p,
            stride,
            rank_order: &rank_order,
            rank_start: &rank_start,
            cand_cols: &cand_cols,
            ranges: &ranges,
            ent: &ent,
            perm: [0; 16],
            nodes: 0,
            cap: cap.saturating_sub(total_nodes),
            capped: false,
            sols: 0,
            maxsol,
            stored: &mut stored,
        };
        dfs_prof(&mut cx, 0, 0, [NONE; 16]);
        total_nodes += cx.nodes;
        total_sols += cx.sols;
        if cx.capped || total_nodes >= cap {
            capped = true;
            break;
        }
    }

    PerJobOut {
        nodes: total_nodes,
        solutions: total_sols,
        capped,
        stored,
    }
}

/// Sequential rank DFS solver (used for AMSCO where column lengths have up to 3 distinct values).
fn solve_periodic_seq(
    v: &Variant,
    s: PerSetting,
    cols: &[Vec<usize>],
    pt_idx: &[u8; 26],
    ct_idx: &[u8; 26],
    cap: u64,
    maxsol: usize,
) -> PerJobOut {
    let l = v.ct.len();
    let w = s.w;
    let lens: Vec<usize> = cols.iter().map(|c| c.len()).collect();
    let stride = l + 1;
    let mut ranges: Vec<(u32, u32, bool)> = vec![(0, 0, false); w * stride];
    let mut ent: Vec<(u8, u8)> = Vec::new();
    for c in 0..w {
        for start in 0..=(l - lens[c]) {
            let b = ent.len();
            let mut seen = [NONE; 16];
            let mut ok = true;
            for row in 0..lens[c] {
                let g = cols[c][row];
                let (ipt, ict) = if s.inv { (start + row, g) } else { (g, start + row) };
                let pl = v.crib_at[ipt];
                let cl = v.ct[ict];
                if pl == NONE || cl == WILD {
                    continue;
                }
                let pi = pt_idx[pl as usize];
                let ci = ct_idx[cl as usize];
                let kv = if s.beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                let res = (if s.trans_sub { ict } else { ipt }) % s.p;
                if seen[res] == NONE {
                    seen[res] = kv;
                    ent.push((res as u8, kv));
                } else if seen[res] != kv {
                    ok = false;
                    break;
                }
            }
            if !ok {
                ent.truncate(b);
            }
            ranges[c * stride + start] = (b as u32, ent.len() as u32, ok);
        }
    }

    struct SeqCtx<'a> {
        w: usize,
        p: usize,
        stride: usize,
        lens: &'a [usize],
        ranges: &'a [(u32, u32, bool)],
        ent: &'a [(u8, u8)],
        perm: [u8; 16],
        nodes: u64,
        cap: u64,
        capped: bool,
        sols: u64,
        maxsol: usize,
        stored: Vec<(Vec<u8>, Vec<u8>)>,
    }

    fn dfs_seq(cx: &mut SeqCtx, rank: usize, start: usize, used: u16, key: [u8; 16]) {
        if rank == cx.w {
            cx.sols += 1;
            if cx.stored.len() < cx.maxsol {
                cx.stored.push((cx.perm[..cx.w].to_vec(), key[..cx.p].to_vec()));
            }
            return;
        }
        cx.nodes += 1;
        if cx.nodes >= cx.cap {
            cx.capped = true;
            return;
        }
        for c in 0..cx.w {
            if (used & (1 << c)) != 0 {
                continue;
            }
            let (b, e, ok) = cx.ranges[c * cx.stride + start];
            if !ok {
                continue;
            }
            let mut nk = key;
            let mut good = true;
            for &(res, kv) in &cx.ent[b as usize..e as usize] {
                let cur = nk[res as usize];
                if cur == NONE {
                    nk[res as usize] = kv;
                } else if cur != kv {
                    good = false;
                    break;
                }
            }
            if !good {
                continue;
            }
            cx.perm[rank] = c as u8;
            dfs_seq(cx, rank + 1, start + cx.lens[c], used | (1 << c), nk);
            if cx.capped {
                return;
            }
        }
    }

    let mut cx = SeqCtx {
        w,
        p: s.p,
        stride,
        lens: &lens,
        ranges: &ranges,
        ent: &ent,
        perm: [0; 16],
        nodes: 0,
        cap,
        capped: false,
        sols: 0,
        maxsol,
        stored: Vec::new(),
    };
    dfs_seq(&mut cx, 0, 0, 0, [NONE; 16]);
    PerJobOut {
        nodes: cx.nodes,
        solutions: cx.sols,
        capped: cx.capped,
        stored: cx.stored,
    }
}

// ============================================================================
// Part C: Heterogeneous PT/CT-Autokey x Single Columnar (w = 2..14, L = 1..12)
// ============================================================================

#[derive(Clone, Copy)]
struct AkModel {
    m: usize,        // modulus (26, or 5 in oracle test)
    enc: [[u8; 26]; 26], // enc[x][f] -> y
    dec: [[u8; 26]; 26], // dec[y][f] -> x
    ct_ak: bool,     // true: CT-Autokey, false: PT-Autokey
    sub_on_ct: bool, // false: Sub->Trans, true: Trans->Sub
    is_inv: bool,    // false: fwd (pt_to_ct[g] = s), true: inv (pt_to_ct[s] = g)
}

fn build_ak_model(
    m: usize,
    r_p: &[u8],
    a_p: &[u8],
    r_c: &[u8],
    a_c: &[u8],
    r_k: &[u8],
    sp: i32,
    sk: i32,
    ct_ak: bool,
    sub_on_ct: bool,
    is_inv: bool,
) -> AkModel {
    let mi = m as i32;
    let mut enc = [[0u8; 26]; 26];
    let mut dec = [[0u8; 26]; 26];
    for x in 0..m {
        for f in 0..m {
            let yc = (sp * (r_p[x] as i32) + sk * (r_k[f] as i32)).rem_euclid(mi) as usize;
            enc[x][f] = a_c[yc];
        }
    }
    for y in 0..m {
        for f in 0..m {
            let xp = (sp * ((r_c[y] as i32) - sk * (r_k[f] as i32))).rem_euclid(mi) as usize;
            dec[y][f] = a_p[xp];
        }
    }
    // Assert exact inverse for every (x, f)
    for x in 0..m {
        for f in 0..m {
            let y = enc[x][f] as usize;
            assert_eq!(dec[y][f] as usize, x);
        }
    }
    AkModel {
        m,
        enc,
        dec,
        ct_ak,
        sub_on_ct,
        is_inv,
    }
}

struct AkJobOut {
    nodes: u64,
    route_solutions: u64, // number of valid column orders pi (having >= 1 valid primer)
    capped: bool,
    stored: Vec<(Vec<u8>, Vec<u8>)>, // (col_order, witness_x0_or_y)
}

fn solve_autokey_col(
    ct: &[u8],
    crib_at: &[u8],
    w: usize,
    lag: usize,
    mdl: &AkModel,
    r_p: &[u8],
    r_c: &[u8],
    sp: i32,
    cap: u64,
    maxsol: usize,
) -> AkJobOut {
    let n = ct.len();
    let m = mdl.m;
    let full = n / w;
    let rem = n % w;
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); w];
    for g in 0..n {
        cols[g % w].push(g);
    }
    let lens: Vec<usize> = cols.iter().map(|c| c.len()).collect();

    // Case 1: Trans -> Sub, CT-Autokey
    if mdl.sub_on_ct && mdl.ct_ak {
        let mut fixed_pt = vec![NONE; n];
        for j in lag..n {
            fixed_pt[j] = mdl.dec[ct[j] as usize][ct[j - lag] as usize];
        }
        let stride = n + 1;
        let mut valid_cs = vec![false; w * stride];
        for c in 0..w {
            for start in 0..=(n - lens[c]) {
                let mut ok = true;
                for row in 0..lens[c] {
                    let g = cols[c][row];
                    let (ipt, ict) = if mdl.is_inv { (start + row, g) } else { (g, start + row) };
                    let pl = crib_at[ipt];
                    if pl != NONE && ict >= lag && fixed_pt[ict] != pl {
                        ok = false;
                        break;
                    }
                }
                valid_cs[c * stride + start] = ok;
            }
        }
        struct Ctx1<'a> {
            w: usize,
            stride: usize,
            lens: &'a [usize],
            valid_cs: &'a [bool],
            perm: [u8; 16],
            nodes: u64,
            cap: u64,
            capped: bool,
            sols: u64,
            maxsol: usize,
            stored: Vec<Vec<u8>>,
        }
        fn dfs1(cx: &mut Ctx1, rank: usize, start: usize, used: u16) {
            if rank == cx.w {
                cx.sols += 1;
                if cx.stored.len() < cx.maxsol {
                    cx.stored.push(cx.perm[..cx.w].to_vec());
                }
                return;
            }
            cx.nodes += 1;
            if cx.nodes >= cx.cap {
                cx.capped = true;
                return;
            }
            for c in 0..cx.w {
                if (used & (1 << c)) == 0 && cx.valid_cs[c * cx.stride + start] {
                    cx.perm[rank] = c as u8;
                    dfs1(cx, rank + 1, start + cx.lens[c], used | (1 << c));
                    if cx.capped {
                        return;
                    }
                }
            }
        }
        let mut cx = Ctx1 {
            w,
            stride,
            lens: &lens,
            valid_cs: &valid_cs,
            perm: [0; 16],
            nodes: 0,
            cap,
            capped: false,
            sols: 0,
            maxsol,
            stored: Vec::new(),
        };
        dfs1(&mut cx, 0, 0, 0);
        // Reconstruct a valid primer for each stored col_order
        let mut out_stored = Vec::new();
        for perm in cx.stored {
            let pt2ct = build_pt2ct(n, w, &perm, mdl.is_inv);
            let mut mid = vec![0u8; n];
            for i in 0..n {
                if crib_at[i] != NONE {
                    mid[pt2ct[i]] = crib_at[i];
                }
            }
            let mut primer = vec![0u8; lag];
            let mi = m as i32;
            for j in 0..lag {
                let k = ((r_c[ct[j] as usize] as i32) - sp * (r_p[mid[j] as usize] as i32)).rem_euclid(mi) as u8;
                primer[j] = k;
            }
            out_stored.push((perm, primer));
        }
        return AkJobOut {
            nodes: cx.nodes,
            route_solutions: cx.sols,
            capped: cx.capped,
            stored: out_stored,
        };
    }

    // Case 2: Trans -> Sub, PT-Autokey (reduces to periodic residue consistency on X[0..lag-1]!)
    if mdl.sub_on_ct && !mdl.ct_ak {
        // req_x0[j][target_ch] -> unique x0 in 0..m at position (j % lag) that yields target_ch at j
        let mut req_x0 = vec![[NONE; 26]; n];
        for r in 0..lag {
            for x0 in 0..m {
                let mut cur = x0 as u8;
                let mut j = r;
                while j < n {
                    if j > r {
                        cur = mdl.dec[ct[j] as usize][cur as usize];
                    }
                    req_x0[j][cur as usize] = x0 as u8;
                    j += lag;
                }
            }
        }
        let stride = n + 1;
        let mut ranges: Vec<(u32, u32, bool)> = vec![(0, 0, false); w * stride];
        let mut ent: Vec<(u8, u8)> = Vec::new();
        for c in 0..w {
            for start in 0..=(n - lens[c]) {
                let b = ent.len();
                let mut seen = [NONE; 16];
                let mut ok = true;
                for row in 0..lens[c] {
                    let g = cols[c][row];
                    let (ipt, ict) = if mdl.is_inv { (start + row, g) } else { (g, start + row) };
                    let pl = crib_at[ipt];
                    if pl == NONE {
                        continue;
                    }
                    let kv = req_x0[ict][pl as usize];
                    let res = ict % lag;
                    if seen[res] == NONE {
                        seen[res] = kv;
                        ent.push((res as u8, kv));
                    } else if seen[res] != kv {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    ent.truncate(b);
                }
                ranges[c * stride + start] = (b as u32, ent.len() as u32, ok);
            }
        }
        struct Ctx2<'a> {
            w: usize,
            lag: usize,
            stride: usize,
            lens: &'a [usize],
            ranges: &'a [(u32, u32, bool)],
            ent: &'a [(u8, u8)],
            perm: [u8; 16],
            nodes: u64,
            cap: u64,
            capped: bool,
            sols: u64,
            maxsol: usize,
            stored: Vec<(Vec<u8>, Vec<u8>)>,
        }
        fn dfs2(cx: &mut Ctx2, rank: usize, start: usize, used: u16, x0s: [u8; 16]) {
            if rank == cx.w {
                cx.sols += 1;
                if cx.stored.len() < cx.maxsol {
                    cx.stored.push((cx.perm[..cx.w].to_vec(), x0s[..cx.lag].to_vec()));
                }
                return;
            }
            cx.nodes += 1;
            if cx.nodes >= cx.cap {
                cx.capped = true;
                return;
            }
            for c in 0..cx.w {
                if (used & (1 << c)) != 0 {
                    continue;
                }
                let (b, e, ok) = cx.ranges[c * cx.stride + start];
                if !ok {
                    continue;
                }
                let mut nx = x0s;
                let mut good = true;
                for &(res, kv) in &cx.ent[b as usize..e as usize] {
                    let cur = nx[res as usize];
                    if cur == NONE {
                        nx[res as usize] = kv;
                    } else if cur != kv {
                        good = false;
                        break;
                    }
                }
                if !good {
                    continue;
                }
                cx.perm[rank] = c as u8;
                dfs2(cx, rank + 1, start + cx.lens[c], used | (1 << c), nx);
                if cx.capped {
                    return;
                }
            }
        }
        let mut cx = Ctx2 {
            w,
            lag,
            stride,
            lens: &lens,
            ranges: &ranges,
            ent: &ent,
            perm: [0; 16],
            nodes: 0,
            cap,
            capped: false,
            sols: 0,
            maxsol,
            stored: Vec::new(),
        };
        dfs2(&mut cx, 0, 0, 0, [NONE; 16]);
        let mi = m as i32;
        let mut out_stored = Vec::new();
        for (perm, x0s) in cx.stored {
            let mut primer = vec![0u8; lag];
            for j in 0..lag {
                let xj = if x0s[j] == NONE { 0 } else { x0s[j] };
                let k = ((r_c[ct[j] as usize] as i32) - sp * (r_p[xj as usize] as i32)).rem_euclid(mi) as u8;
                primer[j] = k;
            }
            out_stored.push((perm, primer));
        }
        return AkJobOut {
            nodes: cx.nodes,
            route_solutions: cx.sols,
            capped: cx.capped,
            stored: out_stored,
        };
    }

    // Cases 3 & 4: Sub -> Trans (CT-Autokey and PT-Autokey)
    // Build chains/constraints over pt indices i, then search using length-profile + unit-placement DFS!
    // In fwd (`!is_inv`): pt index i sits in column `i % w` at row `i / w`. Placing column `c` at `start`
    // fixes `pt_to_ct[i] = start + (i / w)` for all i in column `c`!
    // In inv (`is_inv`): rank `r` covers a contiguous block of pt indices `[rank_start[r] .. rank_start[r]+rl)`,
    // and assigning column `c` to rank `r` fixes `pt_to_ct[rank_start[r] + row] = cols[c][row]`!
    // Either way, under a fixed length profile `prof`, there are `w` units `u in 0..w`:
    //   - if `!is_inv`: unit `u` is column `u` (has `lens[u]` pt indices), assigned a rank `r` (giving `start = rank_start[r]`).
    //   - if `is_inv`:  unit `u` is rank `u` (has `rank_len[u]` pt indices `[st..st+rl)`), assigned a column `c`.

    #[derive(Clone)]
    struct Chain {
        indices: Vec<usize>, // for CT-AK: [i-lag, i]; for PT-AK: [i1+lag, i1+2*lag, ..., i2]
        p_start: u8,         // for CT-AK: crib_at[i]; for PT-AK: crib_at[i1]
        p_end: u8,           // for PT-AK: crib_at[i2]
    }

    let mut chains: Vec<Chain> = Vec::new();
    if mdl.ct_ak {
        for i in lag..n {
            if crib_at[i] != NONE {
                chains.push(Chain {
                    indices: vec![i - lag, i],
                    p_start: crib_at[i],
                    p_end: 0,
                });
            }
        }
    } else {
        for r in 0..lag {
            let mut prev: Option<usize> = None;
            let mut i = r;
            while i < n {
                if crib_at[i] != NONE {
                    if let Some(i1) = prev {
                        let mut idxs = Vec::new();
                        let mut q = i1 + lag;
                        while q <= i {
                            idxs.push(q);
                            q += lag;
                        }
                        chains.push(Chain {
                            indices: idxs,
                            p_start: crib_at[i1],
                            p_end: crib_at[i],
                        });
                    }
                    prev = Some(i);
                }
                i += lag;
            }
        }
    }

    let mut profiles: Vec<u16> = Vec::new();
    if rem == 0 {
        profiles.push(0);
    } else {
        for mask in 0u16..(1u16 << w) {
            if mask.count_ones() as usize == rem {
                profiles.push(mask);
            }
        }
    }

    let mut total_nodes = 0u64;
    let mut total_sols = 0u64;
    let mut capped = false;
    let mut stored_perms: Vec<Vec<u8>> = Vec::new();

    for &prof in &profiles {
        let mut rank_start = [0usize; 16];
        let mut rank_len = [0usize; 16];
        let mut cur = 0usize;
        for r in 0..w {
            rank_start[r] = cur;
            let rl = if (prof & (1 << r)) != 0 { full + 1 } else { full };
            rank_len[r] = rl;
            cur += rl;
        }

        // Map each pt index i -> unit u in 0..w
        let mut pt_unit = vec![0usize; n];
        if !mdl.is_inv {
            for i in 0..n {
                pt_unit[i] = i % w;
            }
        } else {
            for r in 0..w {
                for row in 0..rank_len[r] {
                    pt_unit[rank_start[r] + row] = r;
                }
            }
        }

        // Compute unit mask required for each chain, and pick unit order greedily to fire chains early
        let mut chain_umask: Vec<u16> = Vec::with_capacity(chains.len());
        for ch in &chains {
            let mut um = 0u16;
            for &idx in &ch.indices {
                um |= 1 << pt_unit[idx];
            }
            chain_umask.push(um);
        }

        let mut unit_order: Vec<usize> = Vec::with_capacity(w);
        let mut placed_mask = 0u16;
        for _ in 0..w {
            let mut best_u = 0usize;
            let mut best_key = (-1i32, -1i32);
            for u in 0..w {
                if (placed_mask & (1 << u)) != 0 {
                    continue;
                }
                let nm = placed_mask | (1 << u);
                let mut newly_fired = 0i32;
                let mut touched = 0i32;
                for &cm in &chain_umask {
                    if (cm & (1 << u)) != 0 {
                        touched += 1;
                        if (cm & nm) == cm {
                            newly_fired += 1;
                        }
                    }
                }
                let key = (newly_fired, touched);
                if key > best_key {
                    best_key = key;
                    best_u = u;
                }
            }
            unit_order.push(best_u);
            placed_mask |= 1 << best_u;
        }

        // Group chains by the step (0..w) at which their last unit becomes placed
        let mut step_chains: Vec<Vec<usize>> = vec![Vec::new(); w];
        let mut pref = 0u16;
        let mut fired_chain = vec![false; chains.len()];
        for step in 0..w {
            pref |= 1 << unit_order[step];
            for (ci, &cm) in chain_umask.iter().enumerate() {
                if !fired_chain[ci] && (cm & pref) == cm {
                    fired_chain[ci] = true;
                    step_chains[step].push(ci);
                }
            }
        }

        // Candidate targets for each unit u:
        // If !is_inv: unit u is column u, target is rank r with rank_len[r] == lens[u]
        // If is_inv:  unit u is rank u, target is column c with lens[c] == rank_len[u]
        let mut unit_targets: [u16; 16] = [0; 16];
        for u in 0..w {
            let mut msk = 0u16;
            if !mdl.is_inv {
                for r in 0..w {
                    if rank_len[r] == lens[u] {
                        msk |= 1 << r;
                    }
                }
            } else {
                for c in 0..w {
                    if lens[c] == rank_len[u] {
                        msk |= 1 << c;
                    }
                }
            }
            unit_targets[u] = msk;
        }

        struct SubTransCtx<'a> {
            w: usize,
            ct: &'a [u8],
            mdl: &'a AkModel,
            cols: &'a [Vec<usize>],
            rank_start: &'a [usize; 16],
            rank_len: &'a [usize; 16],
            unit_order: &'a [usize],
            unit_targets: &'a [u16; 16],
            chains: &'a [Chain],
            step_chains: &'a [Vec<usize>],
            pt2ct: Vec<usize>,
            assign: [u8; 16], // assign[u] = target
            nodes: u64,
            cap: u64,
            capped: bool,
            sols: u64,
            maxsol: usize,
            stored_perms: &'a mut Vec<Vec<u8>>,
        }

        fn dfs_st(cx: &mut SubTransCtx, step: usize, used_targets: u16) {
            if step == cx.w {
                cx.sols += 1;
                if cx.stored_perms.len() < cx.maxsol {
                    let mut perm = vec![0u8; cx.w];
                    if !cx.mdl.is_inv {
                        // assign[col] = rank => perm[rank] = col
                        for col in 0..cx.w {
                            perm[cx.assign[col] as usize] = col as u8;
                        }
                    } else {
                        // assign[rank] = col => perm[rank] = col
                        for rank in 0..cx.w {
                            perm[rank] = cx.assign[rank];
                        }
                    }
                    cx.stored_perms.push(perm);
                }
                return;
            }
            cx.nodes += 1;
            if cx.nodes >= cx.cap {
                cx.capped = true;
                return;
            }
            let u = cx.unit_order[step];
            let mut avail = cx.unit_targets[u] & !used_targets;
            while avail != 0 {
                let t = avail.trailing_zeros() as usize;
                avail &= avail - 1;

                // Apply unit u -> target t into pt2ct
                if !cx.mdl.is_inv {
                    let st = cx.rank_start[t];
                    for (row, &g) in cx.cols[u].iter().enumerate() {
                        cx.pt2ct[g] = st + row;
                    }
                } else {
                    let st = cx.rank_start[u];
                    let rl = cx.rank_len[u];
                    for row in 0..rl {
                        cx.pt2ct[st + row] = cx.cols[t][row];
                    }
                }

                // Check all chains firing at this step
                let mut ok = true;
                if cx.mdl.ct_ak {
                    for &ci in &cx.step_chains[step] {
                        let ch = &cx.chains[ci];
                        let y_prev = cx.ct[cx.pt2ct[ch.indices[0]]] as usize;
                        let y_cur = cx.ct[cx.pt2ct[ch.indices[1]]];
                        if cx.mdl.enc[ch.p_start as usize][y_prev] != y_cur {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    for &ci in &cx.step_chains[step] {
                        let ch = &cx.chains[ci];
                        let mut x = ch.p_start as usize;
                        for &q in &ch.indices {
                            let yq = cx.ct[cx.pt2ct[q]] as usize;
                            x = cx.mdl.dec[yq][x] as usize;
                        }
                        if x as u8 != ch.p_end {
                            ok = false;
                            break;
                        }
                    }
                }

                if ok {
                    cx.assign[u] = t as u8;
                    dfs_st(cx, step + 1, used_targets | (1 << t));
                    if cx.capped {
                        return;
                    }
                }
            }
        }

        let mut cx = SubTransCtx {
            w,
            ct,
            mdl,
            cols: &cols,
            rank_start: &rank_start,
            rank_len: &rank_len,
            unit_order: &unit_order,
            unit_targets: &unit_targets,
            chains: &chains,
            step_chains: &step_chains,
            pt2ct: vec![0; n],
            assign: [0; 16],
            nodes: 0,
            cap: cap.saturating_sub(total_nodes),
            capped: false,
            sols: 0,
            maxsol,
            stored_perms: &mut stored_perms,
        };
        dfs_st(&mut cx, 0, 0);
        total_nodes += cx.nodes;
        total_sols += cx.sols;
        if cx.capped || total_nodes >= cap {
            capped = true;
            break;
        }
    }

    // Reconstruct a valid witness primer for each stored perm
    let mi = m as i32;
    let mut out_stored = Vec::new();
    for perm in stored_perms {
        let pt2ct = build_pt2ct(n, w, &perm, mdl.is_inv);
        let mut pt = vec![0u8; n];
        if mdl.ct_ak {
            for i in 0..n {
                if crib_at[i] != NONE {
                    pt[i] = crib_at[i];
                } else if i >= lag {
                    let y_prev = ct[pt2ct[i - lag]] as usize;
                    let y_cur = ct[pt2ct[i]] as usize;
                    pt[i] = mdl.dec[y_cur][y_prev];
                }
            }
        } else {
            // Backward/forward fill each residue class from its first crib (or 0 if no crib)
            for r in 0..lag {
                let mut first_crib: Option<usize> = None;
                let mut i = r;
                while i < n {
                    if crib_at[i] != NONE {
                        first_crib = Some(i);
                        break;
                    }
                    i += lag;
                }
                let anchor = first_crib.unwrap_or(r);
                pt[anchor] = if crib_at[anchor] != NONE { crib_at[anchor] } else { 0 };
                // Forward from anchor
                let mut q = anchor + lag;
                while q < n {
                    let yq = ct[pt2ct[q]] as usize;
                    pt[q] = mdl.dec[yq][pt[q - lag] as usize];
                    q += lag;
                }
                // Backward from anchor (find unique f in 0..m such that dec[y_{t+lag}][f] == pt[t+lag], i.e. enc[pt[t+lag]][f] == y_{t+lag})
                let mut bq = anchor;
                while bq >= lag {
                    let y_next = ct[pt2ct[bq]];
                    let x_next = pt[bq] as usize;
                    let mut found_f = 0u8;
                    for f in 0..m {
                        if mdl.enc[x_next][f] == y_next {
                            found_f = f as u8;
                            break;
                        }
                    }
                    pt[bq - lag] = found_f;
                    bq -= lag;
                }
            }
        }
        let mut primer = vec![0u8; lag];
        for i in 0..lag {
            let yi = ct[pt2ct[i]] as usize;
            let xi = pt[i] as usize;
            primer[i] = ((r_c[yi] as i32) - sp * (r_p[xi] as i32)).rem_euclid(mi) as u8;
        }
        out_stored.push((perm, primer));
    }

    AkJobOut {
        nodes: total_nodes,
        route_solutions: total_sols,
        capped,
        stored: out_stored,
    }
}

fn build_pt2ct(n: usize, w: usize, perm: &[u8], is_inv: bool) -> Vec<usize> {
    let full = n / w;
    let rem = n % w;
    let mut pt2ct = vec![0usize; n];
    let mut off = 0usize;
    for &c_u8 in perm {
        let c = c_u8 as usize;
        let clen = if c < rem { full + 1 } else { full };
        for r in 0..clen {
            let g = r * w + c;
            let s = off + r;
            if !is_inv {
                pt2ct[g] = s;
            } else {
                pt2ct[s] = g;
            }
        }
        off += clen;
    }
    pt2ct
}

/// Mandatory runtime small-modulus M=5 brute-force oracle across all 128 heterogeneous autokey configs!
fn verify_small_modulus_oracle() {
    let m = 5usize;
    let a_std: [u8; 5] = [0, 1, 2, 3, 4];
    let r_std: [u8; 5] = [0, 1, 2, 3, 4];
    let a_kry: [u8; 5] = [2, 4, 0, 3, 1];
    let mut r_kry = [0u8; 5];
    for i in 0..m {
        r_kry[a_kry[i] as usize] = i as u8;
    }

    let n = 11usize;
    let w = 3usize;
    let ct: [u8; 11] = [3, 1, 4, 0, 2, 4, 1, 3, 0, 2, 1];
    let mut crib_at = [NONE; 11];
    crib_at[1] = 2;
    crib_at[4] = 0;
    crib_at[7] = 4;
    crib_at[9] = 1;
    crib_at[10] = 3;

    let all_perms: [[u8; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    for lag in 1..=3usize {
        let n_primers = m.pow(lag as u32);
        for cfg in 0..128u32 {
            let q2 = (cfg & 1) != 0;
            let ak_kry = (cfg & 2) != 0;
            let sp = if (cfg & 4) != 0 { -1 } else { 1 };
            let sk = if (cfg & 8) != 0 { -1 } else { 1 };
            let ct_ak = (cfg & 16) != 0;
            let sub_on_ct = (cfg & 32) != 0;
            let is_inv = (cfg & 64) != 0;

            let (r_p, a_p, r_c, a_c) = if q2 {
                (&r_std[..], &a_std[..], &r_kry[..], &a_kry[..])
            } else {
                (&r_kry[..], &a_kry[..], &r_std[..], &a_std[..])
            };
            let r_k = if ak_kry { &r_kry[..] } else { &r_std[..] };

            let mdl = build_ak_model(m, r_p, a_p, r_c, a_c, r_k, sp, sk, ct_ak, sub_on_ct, is_inv);
            let out = solve_autokey_col(&ct, &crib_at, w, lag, &mdl, r_p, r_c, sp, 10_000_000, 10);
            assert!(!out.capped);

            // Brute-force count of routes pi that admit at least one valid primer in 0..5^lag
            let mi = m as i32;
            let mut bf_routes = 0u64;
            for perm in &all_perms {
                let pt2ct = build_pt2ct(n, w, perm, is_inv);
                let mut route_ok = false;
                for p_idx in 0..n_primers {
                    let mut tmp = p_idx;
                    let mut primer = [0u8; 3];
                    for d in 0..lag {
                        primer[d] = (tmp % m) as u8;
                        tmp /= m;
                    }
                    // Decrypt ct directly under (perm, primer)
                    let mut pt = [0u8; 11];
                    if !sub_on_ct {
                        let mut mid = [0u8; 11];
                        for i in 0..n {
                            mid[i] = ct[pt2ct[i]];
                        }
                        for i in 0..n {
                            if i < lag {
                                let xp = (sp * ((r_c[mid[i] as usize] as i32) - (primer[i] as i32))).rem_euclid(mi) as usize;
                                pt[i] = a_p[xp];
                            } else {
                                let f = if ct_ak { mid[i - lag] } else { pt[i - lag] };
                                pt[i] = mdl.dec[mid[i] as usize][f as usize];
                            }
                        }
                    } else {
                        let mut mid = [0u8; 11];
                        for j in 0..n {
                            if j < lag {
                                let xp = (sp * ((r_c[ct[j] as usize] as i32) - (primer[j] as i32))).rem_euclid(mi) as usize;
                                mid[j] = a_p[xp];
                            } else {
                                let f = if ct_ak { ct[j - lag] } else { mid[j - lag] };
                                mid[j] = mdl.dec[ct[j] as usize][f as usize];
                            }
                        }
                        for i in 0..n {
                            pt[i] = mid[pt2ct[i]];
                        }
                    }
                    let mut match_all = true;
                    for i in 0..n {
                        if crib_at[i] != NONE && pt[i] != crib_at[i] {
                            match_all = false;
                            break;
                        }
                    }
                    if match_all {
                        route_ok = true;
                        break;
                    }
                }
                if route_ok {
                    bf_routes += 1;
                }
            }
            assert_eq!(
                out.route_solutions, bf_routes,
                "Oracle mismatch on lag={} cfg={}: solver={} vs bf={}",
                lag, cfg, out.route_solutions, bf_routes
            );
        }
    }
}

// ============================================================================
// General Permutation Bank Evaluation (Part A3)
// ============================================================================

fn eval_bank_periodic_json(
    label: &str,
    ct: &[u8],
    bc_cribs: &[(usize, u8)],
    ene_cribs: &[(usize, u8)],
    all_cribs: &[(usize, u8)],
    inv_perms: &[Vec<u8>],
    std_idx: &[u8; 26],
    kry_idx: &[u8; 26],
) -> String {
    let mut full24_by_p = [0u64; 13];
    let mut full24_total = 0u64;
    let mut holdout_bc_survivors = 0u64;
    let mut holdout_first_ene: i32 = -1;
    let mut holdout_max_ene = 0usize;
    let mut holdout_ene13 = 0u64;
    let mut witnesses: Vec<String> = Vec::new();

    for (ti, inv_p) in inv_perms.iter().enumerate() {
        for q2 in [true, false] {
            let (pt_idx, ct_idx) = if q2 { (std_idx, kry_idx) } else { (kry_idx, std_idx) };
            for beau in [false, true] {
                for trans_sub in [false, true] {
                    // 1) Holdout p = 2..4 (train on BC 11 chars -> score blindly on ENE 13 chars)
                    for p in 2..=4usize {
                        let mut key = [NONE; 16];
                        let mut ok = true;
                        for &(ipt, pl) in bc_cribs {
                            let ict = inv_p[ipt] as usize;
                            let pi = pt_idx[pl as usize];
                            let ci = ct_idx[ct[ict] as usize];
                            let kv = if beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                            let r = if trans_sub { ict % p } else { ipt % p };
                            if key[r] == NONE {
                                key[r] = kv;
                            } else if key[r] != kv {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            holdout_bc_survivors += 1;
                            let mut ene_hits = 0usize;
                            for &(ipt, pl) in ene_cribs {
                                let ict = inv_p[ipt] as usize;
                                let r = if trans_sub { ict % p } else { ipt % p };
                                let kv = key[r];
                                if kv != NONE {
                                    let pi = pt_idx[pl as usize];
                                    let ci = ct_idx[ct[ict] as usize];
                                    let req = if beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                                    if kv == req {
                                        ene_hits += 1;
                                    }
                                }
                            }
                            if holdout_first_ene < 0 {
                                holdout_first_ene = ene_hits as i32;
                            }
                            if ene_hits > holdout_max_ene {
                                holdout_max_ene = ene_hits;
                            }
                            if ene_hits == 13 {
                                holdout_ene13 += 1;
                            }
                        }
                    }

                    // 2) Full 24 cribs p = 2..12
                    for p in 2..=12usize {
                        let mut key = [NONE; 16];
                        let mut ok = true;
                        for &(ipt, pl) in all_cribs {
                            let ict = inv_p[ipt] as usize;
                            let pi = pt_idx[pl as usize];
                            let ci = ct_idx[ct[ict] as usize];
                            let kv = if beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                            let r = if trans_sub { ict % p } else { ipt % p };
                            if key[r] == NONE {
                                key[r] = kv;
                            } else if key[r] != kv {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            full24_by_p[p] += 1;
                            full24_total += 1;
                            if witnesses.len() < 20 {
                                let ks: Vec<String> = key[..p]
                                    .iter()
                                    .map(|&k| if k == NONE { "-1".to_string() } else { k.to_string() })
                                    .collect();
                                witnesses.push(format!(
                                    "{{\"trans_idx\":{},\"p\":{},\"q2\":{},\"beau\":{},\"trans_sub\":{},\"key\":[{}]}}",
                                    ti, p, q2, beau, trans_sub, ks.join(",")
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    let by_p_str: Vec<String> = (2..=12).map(|p| format!("\"{}\":{}", p, full24_by_p[p])).collect();
    format!(
        "{{\"label\":\"{}\",\"full24_total\":{},\"full24_by_p\":{{{}}},\"holdout_bc_survivors\":{},\"holdout_first_ene\":{},\"holdout_max_ene\":{},\"holdout_ene13\":{},\"witnesses\":[{}]}}",
        label,
        full24_total,
        by_p_str.join(","),
        holdout_bc_survivors,
        holdout_first_ene,
        holdout_max_ene,
        holdout_ene13,
        witnesses.join(",")
    )
}

fn main() {
    let t_global = Instant::now();
    verify_small_modulus_oracle();

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        panic!("Usage: tableau_hetero_solver <task_file> <out_json>");
    }
    let task_path = &args[0];
    let out_path = &args[1];

    let mut threads = 4usize;
    let mut cap = 200_000_000u64;
    let mut std_alpha = String::from("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    let mut kry_alpha = String::from("KRYPTOSABCDEFGHIJLMNQUVWXZ");
    let mut ene_cribs: Vec<(usize, u8)> = Vec::new();
    let mut bc_cribs: Vec<(usize, u8)> = Vec::new();
    let mut bank_file = String::new();

    // Task groups:
    // A1_CT <label> <ct> <wmax>
    // A2_CT <label> <ct> <wmax>
    // A3_CT <label> <ct>
    // B_COL_CT <label> <ct> <wmax>
    // B_AMS_CT <label> <ct> <wmax>
    // C_AK_CT <label> <ct> <wmax>
    let mut a1_cts: Vec<(String, Vec<u8>, usize)> = Vec::new();
    let mut a2_cts: Vec<(String, Vec<u8>, usize)> = Vec::new();
    let mut a3_cts: Vec<(String, Vec<u8>)> = Vec::new();
    let mut b_col_cts: Vec<(String, Vec<u8>, usize)> = Vec::new();
    let mut b_ams_cts: Vec<(String, Vec<u8>, usize)> = Vec::new();
    let mut c_ak_cts: Vec<(String, Vec<u8>, usize)> = Vec::new();

    let f = File::open(task_path).expect("open task file");
    for line_res in BufReader::new(f).lines() {
        let line = line_res.unwrap();
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "THREADS" => threads = parts[1].parse().unwrap(),
            "CAP" => cap = parts[1].parse().unwrap(),
            "STD_ALPHA" => std_alpha = parts[1].to_string(),
            "KRY_ALPHA" => kry_alpha = parts[1].to_string(),
            "BANK_FILE" => bank_file = parts[1].to_string(),
            "ENE_CRIBS" => {
                ene_cribs = parts[1]
                    .split(',')
                    .map(|s| {
                        let (p, c) = s.split_once(':').unwrap();
                        (p.parse().unwrap(), c.parse().unwrap())
                    })
                    .collect();
            }
            "BC_CRIBS" => {
                bc_cribs = parts[1]
                    .split(',')
                    .map(|s| {
                        let (p, c) = s.split_once(':').unwrap();
                        (p.parse().unwrap(), c.parse().unwrap())
                    })
                    .collect();
            }
            "A1_CT" => a1_cts.push((
                parts[1].to_string(),
                parts[2].bytes().map(|b| b - b'A').collect(),
                parts[3].parse().unwrap(),
            )),
            "A2_CT" => a2_cts.push((
                parts[1].to_string(),
                parts[2].bytes().map(|b| b - b'A').collect(),
                parts[3].parse().unwrap(),
            )),
            "A3_CT" => a3_cts.push((
                parts[1].to_string(),
                parts[2].bytes().map(|b| b - b'A').collect(),
            )),
            "B_COL_CT" => b_col_cts.push((
                parts[1].to_string(),
                parts[2].bytes().map(|b| b - b'A').collect(),
                parts[3].parse().unwrap(),
            )),
            "B_AMS_CT" => b_ams_cts.push((
                parts[1].to_string(),
                parts[2].bytes().map(|b| b - b'A').collect(),
                parts[3].parse().unwrap(),
            )),
            "C_AK_CT" => c_ak_cts.push((
                parts[1].to_string(),
                parts[2].bytes().map(|b| b - b'A').collect(),
                parts[3].parse().unwrap(),
            )),
            _ => panic!("Unknown directive {}", parts[0]),
        }
    }

    let mut std_idx = [0u8; 26];
    let mut a_std = [0u8; 26];
    for (i, b) in std_alpha.bytes().enumerate() {
        std_idx[(b - b'A') as usize] = i as u8;
        a_std[i] = b - b'A';
    }
    let mut kry_idx = [0u8; 26];
    let mut a_kry = [0u8; 26];
    for (i, b) in kry_alpha.bytes().enumerate() {
        kry_idx[(b - b'A') as usize] = i as u8;
        a_kry[i] = b - b'A';
    }

    let mut all_cribs = ene_cribs.clone();
    all_cribs.extend_from_slice(&bc_cribs);

    let crib_words: Vec<(i32, Vec<u8>)> = vec![
        (ene_cribs[0].0 as i32, ene_cribs.iter().map(|x| x.1).collect()),
        (bc_cribs[0].0 as i32, bc_cribs.iter().map(|x| x.1).collect()),
    ];
    let bc_only_words: Vec<(i32, Vec<u8>)> = vec![
        (bc_cribs[0].0 as i32, bc_cribs.iter().map(|x| x.1).collect()),
    ];

    // Load binary inv_perms bank (each row is 97 u8s)
    let raw_bank = fs::read(&bank_file).expect("read bank_file");
    assert_eq!(raw_bank.len() % 97, 0);
    let n_bank = raw_bank.len() / 97;
    let mut inv_perms: Vec<Vec<u8>> = Vec::with_capacity(n_bank);
    for i in 0..n_bank {
        inv_perms.push(raw_bank[i * 97..(i + 1) * 97].to_vec());
    }

    // ------------------------------------------------------------------------
    // Run Part A3 (Bank + Shear shifts) in parallel over CTs
    // ------------------------------------------------------------------------
    let t_a3 = Instant::now();
    let inv_perms_arc = Arc::new(inv_perms);
    let a3_cts_arc = Arc::new(a3_cts);
    let ene_arc = Arc::new(ene_cribs.clone());
    let bc_arc = Arc::new(bc_cribs.clone());
    let all_arc = Arc::new(all_cribs.clone());
    let a3_results: Arc<Mutex<Vec<(usize, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let next_a3 = Arc::new(AtomicUsize::new(0));
    let mut hs = Vec::new();
    for _ in 0..threads {
        let (inv_p, cts, ene, bc, all, out_v, nxt) = (
            inv_perms_arc.clone(),
            a3_cts_arc.clone(),
            ene_arc.clone(),
            bc_arc.clone(),
            all_arc.clone(),
            a3_results.clone(),
            next_a3.clone(),
        );
        hs.push(thread::spawn(move || {
            loop {
                let idx = nxt.fetch_add(1, Ordering::Relaxed);
                if idx >= cts.len() {
                    break;
                }
                let (lbl, ct) = &cts[idx];
                let js = eval_bank_periodic_json(lbl, ct, &bc, &ene, &all, &inv_p, &std_idx, &kry_idx);
                out_v.lock().unwrap().push((idx, js));
            }
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let mut a3_vec = a3_results.lock().unwrap().clone();
    a3_vec.sort_by_key(|x| x.0);
    let a3_json_list: Vec<String> = a3_vec.into_iter().map(|x| x.1).collect();
    let elapsed_a3 = t_a3.elapsed().as_secs_f64();

    // ------------------------------------------------------------------------
    // Helper to run periodic columnar / AMSCO batches (used for A1, A2, B_COL, B_AMS)
    // ------------------------------------------------------------------------
    let run_periodic_batch = |items: &[(String, Vec<u8>, usize)],
                              trans_kind: &str,
                              wmin: usize,
                              include_errors: bool,
                              do_holdout: bool|
     -> (f64, Vec<String>) {
        let t0 = Instant::now();
        let mut out_jsons = Vec::new();
        for (lbl, ct, wmax) in items {
            let t_item = Instant::now();
            let variants = Arc::new(build_error_variants(ct, &crib_words, include_errors));
            let units: Vec<(usize, usize)> = (0..variants.len())
                .flat_map(|vi| (wmin..=*wmax).map(move |w| (vi, w)))
                .collect();
            let units = Arc::new(units);
            let nxt = Arc::new(AtomicUsize::new(0));

            let agg: Arc<Mutex<(u64, u64, u64, u64, BTreeMap<String, u64>, Vec<String>)>> =
                Arc::new(Mutex::new((0, 0, 0, 0, BTreeMap::new(), Vec::new())));

            let mut ths = Vec::new();
            for _ in 0..threads {
                let (vars, uns, nx, ag) = (variants.clone(), units.clone(), nxt.clone(), agg.clone());
                let tkind = trans_kind.to_string();
                ths.push(thread::spawn(move || {
                    let mut l_jobs = 0u64;
                    let mut l_sols = 0u64;
                    let mut l_cap = 0u64;
                    let mut l_nodes = 0u64;
                    let mut l_kind_sols: BTreeMap<String, u64> = BTreeMap::new();
                    let mut l_wits: Vec<String> = Vec::new();

                    loop {
                        let u = nx.fetch_add(1, Ordering::Relaxed);
                        if u >= uns.len() {
                            break;
                        }
                        let (vi, w) = uns[u];
                        let v = &vars[vi];
                        for (glabel, gstart, gseq) in grid_variants(&tkind, w) {
                            let cols = build_columns(v.ct.len(), w, &tkind, gstart, gseq);
                            for p in 2..=12usize {
                                for bits in 0..16u32 {
                                    let s = PerSetting {
                                        w,
                                        p,
                                        q2: (bits & 1) != 0,
                                        beau: (bits & 2) != 0,
                                        trans_sub: (bits & 4) != 0,
                                        inv: (bits & 8) != 0,
                                    };
                                    let (p_idx, c_idx) = if s.q2 {
                                        (&std_idx, &kry_idx)
                                    } else {
                                        (&kry_idx, &std_idx)
                                    };
                                    let o = if tkind == "col" {
                                        solve_periodic_col_profile(v, s, &cols, p_idx, c_idx, cap, 5)
                                    } else {
                                        solve_periodic_seq(v, s, &cols, p_idx, c_idx, cap, 5)
                                    };
                                    l_jobs += 1;
                                    l_nodes += o.nodes;
                                    if o.capped {
                                        l_cap += 1;
                                    }
                                    if o.solutions > 0 {
                                        l_sols += o.solutions;
                                        *l_kind_sols.entry(v.kind.to_string()).or_insert(0) += o.solutions;
                                        if l_wits.len() < 20 {
                                            for (perm, key) in &o.stored {
                                                if l_wits.len() >= 20 {
                                                    break;
                                                }
                                                let ks: Vec<String> = key
                                                    .iter()
                                                    .map(|&k| if k == NONE { "-1".to_string() } else { k.to_string() })
                                                    .collect();
                                                l_wits.push(format!(
                                                    "{{\"trans\":\"{}\",\"grid\":\"{}\",\"kind\":\"{}\",\"x\":{},\"shifts\":{:?},\"drop\":{},\"w\":{},\"p\":{},\"q2\":{},\"beau\":{},\"trans_sub\":{},\"inv\":{},\"col_order\":{:?},\"key\":[{}]}}",
                                                    tkind, glabel, v.kind, v.x, v.shifts, v.drop, w, p, s.q2, s.beau, s.trans_sub, s.inv, perm, ks.join(",")
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let mut g = ag.lock().unwrap();
                    g.0 += l_jobs;
                    g.1 += l_sols;
                    g.2 += l_cap;
                    g.3 += l_nodes;
                    for (k, val) in l_kind_sols {
                        *g.4.entry(k).or_insert(0) += val;
                    }
                    for w_str in l_wits {
                        if g.5.len() < 30 {
                            g.5.push(w_str);
                        }
                    }
                }));
            }
            for h in ths {
                h.join().unwrap();
            }

            // Optional BC-only holdout prediction (p = 2..4) for base columnar w = 2..wmax (capped at w<=14 for speed)
            let mut ho_bc_surv = 0u64;
            let mut ho_first_ene: i32 = -1;
            let mut ho_max_ene = 0usize;
            let mut ho_ene13 = 0u64;
            let mut ho_nodes = 0u64;
            let mut ho_capped = 0u64;
            if do_holdout {
                let bc_var = build_error_variants(ct, &bc_only_words, false).into_iter().next().unwrap();
                let ho_wmax = (*wmax).min(9);
                let ho_units: Vec<(usize, usize, u32)> = (wmin..=ho_wmax)
                    .flat_map(|w| (2..=4usize).flat_map(move |p| (0..16u32).map(move |b| (w, p, b))))
                    .collect();
                let ho_units = Arc::new(ho_units);
                let bc_var = Arc::new(bc_var);
                let ene_c = Arc::new(ene_cribs.clone());
                let ho_nxt = Arc::new(AtomicUsize::new(0));
                let ho_agg: Arc<Mutex<(u64, i32, usize, u64, u64, u64)>> =
                    Arc::new(Mutex::new((0, -1, 0, 0, 0, 0)));
                let mut hths = Vec::new();
                for _ in 0..threads {
                    let (uns, bv, ec, nx, ag) = (
                        ho_units.clone(),
                        bc_var.clone(),
                        ene_c.clone(),
                        ho_nxt.clone(),
                        ho_agg.clone(),
                    );
                    let tkind = trans_kind.to_string();
                    hths.push(thread::spawn(move || {
                        loop {
                            let u = nx.fetch_add(1, Ordering::Relaxed);
                            if u >= uns.len() {
                                break;
                            }
                            let (w, p, bits) = uns[u];
                            let s = PerSetting {
                                w,
                                p,
                                q2: (bits & 1) != 0,
                                beau: (bits & 2) != 0,
                                trans_sub: (bits & 4) != 0,
                                inv: (bits & 8) != 0,
                            };
                            let (p_idx, c_idx) = if s.q2 { (&std_idx, &kry_idx) } else { (&kry_idx, &std_idx) };
                            for (_, gstart, gseq) in grid_variants(&tkind, w) {
                                let cols = build_columns(bv.ct.len(), w, &tkind, gstart, gseq);
                                let o = if tkind == "col" {
                                    solve_periodic_col_profile(&bv, s, &cols, p_idx, c_idx, cap, 50_000)
                                } else {
                                    solve_periodic_seq(&bv, s, &cols, p_idx, c_idx, cap, 50_000)
                                };
                                let mut local_max = 0usize;
                                let mut local_first: i32 = -1;
                                let mut local_13 = 0u64;
                                for (perm, key) in &o.stored {
                                    let pt2ct = build_pt2ct_general(&cols, bv.ct.len(), perm, s.inv);
                                    let mut eh = 0usize;
                                    for &(ipt, pl) in ec.iter() {
                                        let ict = pt2ct[ipt];
                                        let r = if s.trans_sub { ict % p } else { ipt % p };
                                        let kv = key[r];
                                        if kv != NONE {
                                            let pi = p_idx[pl as usize];
                                            let ci = c_idx[bv.ct[ict] as usize];
                                            let req = if s.beau { (ci + pi) % 26 } else { (ci + 26 - pi) % 26 };
                                            if kv == req {
                                                eh += 1;
                                            }
                                        }
                                    }
                                    if local_first < 0 {
                                        local_first = eh as i32;
                                    }
                                    if eh > local_max {
                                        local_max = eh;
                                    }
                                    if eh == 13 {
                                        local_13 += 1;
                                    }
                                }
                                let mut g = ag.lock().unwrap();
                                g.0 += o.solutions;
                                if g.1 < 0 && local_first >= 0 {
                                    g.1 = local_first;
                                }
                                if local_max > g.2 {
                                    g.2 = local_max;
                                }
                                g.3 += local_13;
                                g.4 += o.nodes;
                                if o.capped {
                                    g.5 += 1;
                                }
                            }
                        }
                    }));
                }
                for h in hths {
                    h.join().unwrap();
                }
                let g = ho_agg.lock().unwrap();
                ho_bc_surv = g.0;
                ho_first_ene = g.1;
                ho_max_ene = g.2;
                ho_ene13 = g.3;
                ho_nodes = g.4;
                ho_capped = g.5;
            }

            let g = agg.lock().unwrap();
            let ks_entries: Vec<String> = g.4.iter().map(|(k, v)| format!("\"{}\":{}", k, v)).collect();
            out_jsons.push(format!(
                "{{\"label\":\"{}\",\"wmax\":{},\"elapsed_sec\":{:.3},\"jobs\":{},\"solutions\":{},\"capped\":{},\"nodes\":{},\"by_kind\":{{{}}},\"holdout_bc_survivors\":{},\"holdout_first_ene\":{},\"holdout_max_ene\":{},\"holdout_ene13\":{},\"holdout_nodes\":{},\"holdout_capped\":{},\"witnesses\":[{}]}}",
                lbl,
                wmax,
                t_item.elapsed().as_secs_f64(),
                g.0,
                g.1,
                g.2,
                g.3,
                ks_entries.join(","),
                ho_bc_surv,
                ho_first_ene,
                ho_max_ene,
                ho_ene13,
                ho_nodes,
                ho_capped,
                g.5.join(",")
            ));
        }
        (t0.elapsed().as_secs_f64(), out_jsons)
    };

    let (el_a1, a1_jsons) = run_periodic_batch(&a1_cts, "col", 2, false, true);
    let (el_a2, a2_jsons) = run_periodic_batch(&a2_cts, "amsco", 3, false, false);
    let (el_bcol, bcol_jsons) = run_periodic_batch(&b_col_cts, "col", 2, true, false);
    let (el_bams, bams_jsons) = run_periodic_batch(&b_ams_cts, "amsco", 3, true, false);

    // ------------------------------------------------------------------------
    // Run Part C (Heterogeneous PT/CT-Autokey x Columnar w = 2..14, L = 1..12)
    // ------------------------------------------------------------------------
    let t_c = Instant::now();
    let mut c_jsons = Vec::new();
    for (lbl, ct, wmax) in &c_ak_cts {
        let t_item = Instant::now();
        let crib_at = build_cribs(ct.len(), &crib_words, &[0, 0], -1).unwrap();
        let units: Vec<(usize, usize, u32)> = (2..=*wmax)
            .flat_map(|w| (1..=12usize).flat_map(move |lag| (0..128u32).map(move |cfg| (w, lag, cfg))))
            .collect();
        let units = Arc::new(units);
        let ct_arc = Arc::new(ct.clone());
        let cr_arc = Arc::new(crib_at);
        let nxt = Arc::new(AtomicUsize::new(0));
        let agg: Arc<Mutex<(u64, u64, u64, u64, Vec<String>)>> =
            Arc::new(Mutex::new((0, 0, 0, 0, Vec::new())));

        let mut ths = Vec::new();
        for _ in 0..threads {
            let (uns, cta, cra, nx, ag) = (
                units.clone(),
                ct_arc.clone(),
                cr_arc.clone(),
                nxt.clone(),
                agg.clone(),
            );
            ths.push(thread::spawn(move || {
                let mut l_jobs = 0u64;
                let mut l_sols = 0u64;
                let mut l_cap = 0u64;
                let mut l_nodes = 0u64;
                let mut l_wits: Vec<String> = Vec::new();

                loop {
                    let u = nx.fetch_add(1, Ordering::Relaxed);
                    if u >= uns.len() {
                        break;
                    }
                    let (w, lag, cfg) = uns[u];
                    let q2 = (cfg & 1) != 0;
                    let ak_kry = (cfg & 2) != 0;
                    let sp = if (cfg & 4) != 0 { -1 } else { 1 };
                    let sk = if (cfg & 8) != 0 { -1 } else { 1 };
                    let ct_ak = (cfg & 16) != 0;
                    let sub_on_ct = (cfg & 32) != 0;
                    let is_inv = (cfg & 64) != 0;

                    let (r_p, a_p, r_c, a_c) = if q2 {
                        (&std_idx[..], &a_std[..], &kry_idx[..], &a_kry[..])
                    } else {
                        (&kry_idx[..], &a_kry[..], &std_idx[..], &a_std[..])
                    };
                    let r_k = if ak_kry { &kry_idx[..] } else { &std_idx[..] };
                    let mdl = build_ak_model(26, r_p, a_p, r_c, a_c, r_k, sp, sk, ct_ak, sub_on_ct, is_inv);
                    let o = solve_autokey_col(&cta, &cra, w, lag, &mdl, r_p, r_c, sp, cap, 5);
                    l_jobs += 1;
                    l_nodes += o.nodes;
                    if o.capped {
                        l_cap += 1;
                    }
                    if o.route_solutions > 0 {
                        l_sols += o.route_solutions;
                        if l_wits.len() < 20 {
                            for (perm, primer) in &o.stored {
                                if l_wits.len() >= 20 {
                                    break;
                                }
                                l_wits.push(format!(
                                    "{{\"w\":{},\"lag\":{},\"q2\":{},\"ak_kry\":{},\"sp\":{},\"sk\":{},\"ct_ak\":{},\"sub_on_ct\":{},\"is_inv\":{},\"col_order\":{:?},\"primer\":{:?}}}",
                                    w, lag, q2, ak_kry, sp, sk, ct_ak, sub_on_ct, is_inv, perm, primer
                                ));
                            }
                        }
                    }
                }
                let mut g = ag.lock().unwrap();
                g.0 += l_jobs;
                g.1 += l_sols;
                g.2 += l_cap;
                g.3 += l_nodes;
                for w_str in l_wits {
                    if g.4.len() < 30 {
                        g.4.push(w_str);
                    }
                }
            }));
        }
        for h in ths {
            h.join().unwrap();
        }
        let g = agg.lock().unwrap();
        c_jsons.push(format!(
            "{{\"label\":\"{}\",\"wmax\":{},\"elapsed_sec\":{:.3},\"jobs\":{},\"route_solutions\":{},\"capped\":{},\"nodes\":{},\"witnesses\":[{}]}}",
            lbl,
            wmax,
            t_item.elapsed().as_secs_f64(),
            g.0,
            g.1,
            g.2,
            g.3,
            g.4.join(",")
        ));
    }
    let el_c = t_c.elapsed().as_secs_f64();

    let mut out_f = File::create(out_path).expect("create out_json");
    writeln!(
        out_f,
        "{{\n  \"oracle_m5_128configs_passed\": true,\n  \"total_elapsed_sec\": {:.3},\n  \"a1_elapsed_sec\": {:.3},\n  \"a2_elapsed_sec\": {:.3},\n  \"a3_elapsed_sec\": {:.3},\n  \"b_col_elapsed_sec\": {:.3},\n  \"b_ams_elapsed_sec\": {:.3},\n  \"c_ak_elapsed_sec\": {:.3},\n  \"part_a1\": [\n    {}\n  ],\n  \"part_a2\": [\n    {}\n  ],\n  \"part_a3\": [\n    {}\n  ],\n  \"part_b_col\": [\n    {}\n  ],\n  \"part_b_ams\": [\n    {}\n  ],\n  \"part_c_ak\": [\n    {}\n  ]\n}}",
        t_global.elapsed().as_secs_f64(),
        el_a1,
        el_a2,
        elapsed_a3,
        el_bcol,
        el_bams,
        el_c,
        a1_jsons.join(",\n    "),
        a2_jsons.join(",\n    "),
        a3_json_list.join(",\n    "),
        bcol_jsons.join(",\n    "),
        bams_jsons.join(",\n    "),
        c_jsons.join(",\n    ")
    )
    .unwrap();
}

fn build_pt2ct_general(cols: &[Vec<usize>], n: usize, perm: &[u8], is_inv: bool) -> Vec<usize> {
    let mut pt2ct = vec![0usize; n];
    let mut off = 0usize;
    for &c_u8 in perm {
        let col = &cols[c_u8 as usize];
        for (r, &g) in col.iter().enumerate() {
            let s = off + r;
            if !is_inv {
                pt2ct[g] = s;
            } else {
                pt2ct[s] = g;
            }
        }
        off += col.len();
    }
    pt2ct
}
