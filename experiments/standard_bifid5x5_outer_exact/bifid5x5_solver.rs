use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const CRIB_INDICES: [usize; 24] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, // EASTNORTHEAST
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,         // BERLINCLOCK
];

#[derive(Clone, Copy)]
struct FastUF {
    parent: [u8; 50],
    row_mask: [u32; 50],
    col_mask: [u32; 50],
}

impl FastUF {
    #[inline(always)]
    fn new(n_sym: usize) -> Self {
        let mut parent = [0u8; 50];
        let mut row_mask = [0u32; 50];
        let mut col_mask = [0u32; 50];
        for u in 0..n_sym {
            parent[u] = u as u8;
            row_mask[u] = 1u32 << u;
            let cu = n_sym + u;
            parent[cu] = cu as u8;
            col_mask[cu] = 1u32 << u;
        }
        FastUF { parent, row_mask, col_mask }
    }

    #[inline(always)]
    fn find(&mut self, mut x: u8) -> u8 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    #[inline(always)]
    fn union_checked(&mut self, a: u8, b: u8, k_dim: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return true;
        }
        let rm = self.row_mask[ra as usize] | self.row_mask[rb as usize];
        if rm.count_ones() > k_dim {
            return false;
        }
        let cm = self.col_mask[ra as usize] | self.col_mask[rb as usize];
        if cm.count_ones() > k_dim {
            return false;
        }
        let (keep, drop_r) = if ra < rb { (ra as usize, rb as usize) } else { (rb as usize, ra as usize) };
        self.parent[drop_r] = keep as u8;
        self.row_mask[keep] = rm;
        self.col_mask[keep] = cm;
        true
    }
}

#[inline(always)]
fn add_crib_eq_block(
    uf: &mut FastUF,
    k_dim: usize,
    m_seq: &[u8],
    text_len: usize,
    bp: usize,
    p_pos: usize,
    u_p: u8,
) -> bool {
    let n_sym = k_dim * k_dim;
    let ku = k_dim as u32;
    let b_start = (p_pos / bp) * bp;
    let l = bp.min(text_len - b_start);
    let i = p_pos - b_start;

    let u_m1 = m_seq[b_start + (i >> 1)];
    let var_m1 = if (i & 1) == 0 { u_m1 } else { (n_sym as u8) + u_m1 };
    if !uf.union_checked(u_p, var_m1, ku) {
        return false;
    }

    let t2 = l + i;
    let u_m2 = m_seq[b_start + (t2 >> 1)];
    let var_m2 = if (t2 & 1) == 0 { u_m2 } else { (n_sym as u8) + u_m2 };
    uf.union_checked((n_sym as u8) + u_p, var_m2, ku)
}

/// Exact Stage-1 + Stage-2 solver from a converged `FastUF`.
fn finalize_uf_to_sat(mut uf: FastUF, k_dim: usize) -> (bool, Option<Vec<(u8, u8)>>) {
    let n_sym = k_dim * k_dim;
    let mut r_root = [0u8; 25];
    let mut c_root = [0u8; 25];
    let mut pair_keys = [0u16; 25];

    for u in 0..n_sym {
        let rr = uf.find(u as u8);
        let cr = uf.find((n_sym + u) as u8);
        let pk = ((rr as u16) << 8) | (cr as u16);
        for prev in 0..u {
            if pair_keys[prev] == pk {
                return (false, None);
            }
        }
        pair_keys[u] = pk;
        r_root[u] = rr;
        c_root[u] = cr;
    }

    let mut var_mult = [0u8; 50];
    for v in 0..(2 * n_sym) {
        let r = uf.find(v as u8) as usize;
        var_mult[r] += 1;
    }

    let mut root_to_active = [255u8; 50];
    let mut n_act = 0usize;
    let mut act_row_deg = [0u8; 50];
    let mut act_col_deg = [0u8; 50];
    for r in 0..(2 * n_sym) {
        if var_mult[r] >= 2 {
            let id = n_act;
            root_to_active[r] = id as u8;
            act_row_deg[id] = uf.row_mask[r].count_ones() as u8;
            act_col_deg[id] = uf.col_mask[r].count_ones() as u8;
            n_act += 1;
        }
    }

    let mut order: Vec<usize> = (0..n_act).collect();
    order.sort_by_key(|&g| std::cmp::Reverse((act_row_deg[g] + act_col_deg[g], act_row_deg[g])));
    let mut rank_of_act = [0usize; 50];
    for (step, &g) in order.iter().enumerate() {
        rank_of_act[g] = step;
    }

    let mut r_act = [255u8; 25];
    let mut c_act = [255u8; 25];
    let mut newly_fixed_letters: Vec<Vec<usize>> = vec![Vec::new(); n_act];
    let mut half_r_letters: Vec<usize> = Vec::new(); // r_act != 255, c_act == 255
    let mut half_c_letters: Vec<usize> = Vec::new(); // r_act == 255, c_act != 255
    let mut free_letters: Vec<usize> = Vec::new();   // both == 255

    for u in 0..n_sym {
        let ra = root_to_active[r_root[u] as usize];
        let ca = root_to_active[c_root[u] as usize];
        r_act[u] = ra;
        c_act[u] = ca;
        match (ra != 255, ca != 255) {
            (true, true) => {
                let step = rank_of_act[ra as usize].max(rank_of_act[ca as usize]);
                newly_fixed_letters[step].push(u);
            }
            (true, false) => half_r_letters.push(u),
            (false, true) => half_c_letters.push(u),
            (false, false) => free_letters.push(u),
        }
    }

    struct DfsCtx<'a> {
        k_dim: usize,
        n_act: usize,
        order: &'a [usize],
        act_row_deg: &'a [u8; 50],
        act_col_deg: &'a [u8; 50],
        r_act: [u8; 25],
        c_act: [u8; 25],
        newly_fixed: &'a [Vec<usize>],
        half_r: &'a [usize],
        half_c: &'a [usize],
        free_l: &'a [usize],
        val: [u8; 50],
        row_cnt: [u8; 5],
        col_cnt: [u8; 5],
        cell_used: u32,
        coords_out: [(u8, u8); 25],
    }

    fn place_half_and_free(ctx: &mut DfsCtx) -> bool {
        let k = ctx.k_dim;
        // Record coordinates of already both-fixed letters
        let mut used = ctx.cell_used;
        for step_vec in ctx.newly_fixed {
            for &u in step_vec {
                ctx.coords_out[u] = (ctx.val[ctx.r_act[u] as usize], ctx.val[ctx.c_act[u] as usize]);
            }
        }

        // Backtrack over half_r (need a free column `c` in fixed row `rv`, respecting col capacities for half_c!)
        // Even simpler exact recursive assignment over half_r then half_c (at most ~12 letters total, super fast!)
        fn assign_half_r(
            idx: usize,
            k: usize,
            half_r: &[usize],
            half_c: &[usize],
            r_act: &[u8; 25],
            c_act: &[u8; 25],
            val: &[u8; 50],
            used: u32,
            col_rem_for_half_c: &[u8; 5],
            coords: &mut [(u8, u8); 25],
        ) -> Option<u32> {
            if idx == half_r.len() {
                // Now place half_c: each letter u in half_c needs a free row `rv` in its fixed column `cv`!
                fn assign_half_c(
                    c_idx: usize,
                    k: usize,
                    half_c: &[usize],
                    c_act: &[u8; 25],
                    val: &[u8; 50],
                    used: u32,
                    coords: &mut [(u8, u8); 25],
                ) -> Option<u32> {
                    if c_idx == half_c.len() {
                        return Some(used);
                    }
                    let u = half_c[c_idx];
                    let cv = val[c_act[u] as usize] as usize;
                    for rv in 0..k {
                        let bit = 1u32 << (rv * k + cv);
                        if (used & bit) == 0 {
                            coords[u] = (rv as u8, cv as u8);
                            if let Some(final_used) = assign_half_c(c_idx + 1, k, half_c, c_act, val, used | bit, coords) {
                                return Some(final_used);
                            }
                        }
                    }
                    None
                }
                return assign_half_c(0, k, half_c, c_act, val, used, coords);
            }

            let u = half_r[idx];
            let rv = val[r_act[u] as usize] as usize;
            for cv in 0..k {
                let bit = 1u32 << (rv * k + cv);
                if (used & bit) == 0 {
                    // Ensure column `cv` still retains enough empty cells for `col_rem_for_half_c[cv]`!
                    let next_used = used | bit;
                    let mut free_in_col = 0u8;
                    for r2 in 0..k {
                        if (next_used & (1u32 << (r2 * k + cv))) == 0 {
                            free_in_col += 1;
                        }
                    }
                    if free_in_col >= col_rem_for_half_c[cv] {
                        coords[u] = (rv as u8, cv as u8);
                        if let Some(res_u) = assign_half_r(
                            idx + 1,
                            k,
                            half_r,
                            half_c,
                            r_act,
                            c_act,
                            val,
                            next_used,
                            col_rem_for_half_c,
                            coords,
                        ) {
                            return Some(res_u);
                        }
                    }
                }
            }
            None
        }

        let mut col_need_hc = [0u8; 5];
        for &u in ctx.half_c {
            col_need_hc[ctx.val[ctx.c_act[u] as usize] as usize] += 1;
        }
        // Quick capacity precheck per column before recursion
        for cv in 0..k {
            let mut free_in_col = 0u8;
            for rv in 0..k {
                if (used & (1u32 << (rv * k + cv))) == 0 {
                    free_in_col += 1;
                }
            }
            if free_in_col < col_need_hc[cv] {
                return false;
            }
        }

        if let Some(final_used) = assign_half_r(
            0,
            k,
            ctx.half_r,
            ctx.half_c,
            &ctx.r_act,
            &ctx.c_act,
            &ctx.val,
            used,
            &col_need_hc,
            &mut ctx.coords_out,
        ) {
            used = final_used;
            // Place completely free letters 1-to-1 into remaining empty cells!
            let mut cell_idx = 0usize;
            for &u in ctx.free_l {
                while (used & (1u32 << cell_idx)) != 0 {
                    cell_idx += 1;
                }
                ctx.coords_out[u] = ((cell_idx / k) as u8, (cell_idx % k) as u8);
                used |= 1u32 << cell_idx;
            }
            debug_assert_eq!(used.count_ones() as usize, k * k);
            true
        } else {
            false
        }
    }

    fn dfs(ctx: &mut DfsCtx, step: usize, max_used: Option<u8>) -> bool {
        if step == ctx.n_act {
            return place_half_and_free(ctx);
        }
        let g = ctx.order[step];
        let r_add = ctx.act_row_deg[g];
        let c_add = ctx.act_col_deg[g];
        let upper = match max_used {
            None => 0u8,
            Some(m) => (m + 1).min((ctx.k_dim - 1) as u8),
        };

        for v in 0..=upper {
            let vi = v as usize;
            if (ctx.row_cnt[vi] + r_add) as usize > ctx.k_dim {
                continue;
            }
            if (ctx.col_cnt[vi] + c_add) as usize > ctx.k_dim {
                continue;
            }
            ctx.val[g] = v;
            let mut mask_added: u32 = 0;
            let mut conflict = false;
            for &u in &ctx.newly_fixed[step] {
                let rv = ctx.val[ctx.r_act[u] as usize] as usize;
                let cv = ctx.val[ctx.c_act[u] as usize] as usize;
                let bit = 1u32 << (rv * ctx.k_dim + cv);
                if (ctx.cell_used & bit) != 0 || (mask_added & bit) != 0 {
                    conflict = true;
                    break;
                }
                mask_added |= bit;
            }
            if !conflict {
                ctx.row_cnt[vi] += r_add;
                ctx.col_cnt[vi] += c_add;
                ctx.cell_used |= mask_added;
                let next_max = match max_used {
                    None => Some(v),
                    Some(m) => Some(m.max(v)),
                };
                if dfs(ctx, step + 1, next_max) {
                    return true;
                }
                ctx.cell_used &= !mask_added;
                ctx.row_cnt[vi] -= r_add;
                ctx.col_cnt[vi] -= c_add;
            }
        }
        false
    }

    let mut ctx = DfsCtx {
        k_dim,
        n_act,
        order: &order,
        act_row_deg: &act_row_deg,
        act_col_deg: &act_col_deg,
        r_act,
        c_act,
        newly_fixed: &newly_fixed_letters,
        half_r: &half_r_letters,
        half_c: &half_c_letters,
        free_l: &free_letters,
        val: [0u8; 50],
        row_cnt: [0u8; 5],
        col_cnt: [0u8; 5],
        cell_used: 0,
        coords_out: [(0, 0); 25],
    };

    if dfs(&mut ctx, 0, None) {
        (true, Some(ctx.coords_out[..n_sym].to_vec()))
    } else {
        (true, None)
    }
}

fn solve_kxk_bifid_exact(
    k_dim: usize,
    m_seq: &[u8],
    cribs: &[(usize, u8)],
    bp: usize,
    passthrough_skip: bool,
) -> (bool, Option<Vec<(u8, u8)>>) {
    let n_sym = k_dim * k_dim;
    let ku = k_dim as u32;
    let text_len = m_seq.len();
    let mut uf = FastUF::new(n_sym);

    if !passthrough_skip {
        for &(p_pos, u_p) in cribs {
            if !add_crib_eq_block(&mut uf, k_dim, m_seq, text_len, bp, p_pos, u_p) {
                return (false, None);
            }
        }
    } else {
        let mut crib_at = [255u8; 97];
        for &(p_pos, u_p) in cribs {
            if m_seq[p_pos] == 255 {
                return (false, None);
            }
            crib_at[p_pos] = u_p;
        }
        let mut b_start = 0usize;
        let mut active_pos = [0usize; 97];
        while b_start < text_len {
            let b_end = (b_start + bp).min(text_len);
            let mut l = 0usize;
            for pos in b_start..b_end {
                if m_seq[pos] != 255 {
                    active_pos[l] = pos;
                    l += 1;
                }
            }
            for i in 0..l {
                let p_pos = active_pos[i];
                let u_p = crib_at[p_pos];
                if u_p != 255 {
                    let u_m1 = m_seq[active_pos[i >> 1]];
                    let var_m1 = if (i & 1) == 0 { u_m1 } else { (n_sym as u8) + u_m1 };
                    if !uf.union_checked(u_p, var_m1, ku) {
                        return (false, None);
                    }
                    let t2 = l + i;
                    let u_m2 = m_seq[active_pos[t2 >> 1]];
                    let var_m2 = if (t2 & 1) == 0 { u_m2 } else { (n_sym as u8) + u_m2 };
                    if !uf.union_checked((n_sym as u8) + u_p, var_m2, ku) {
                        return (false, None);
                    }
                }
            }
            b_start = b_end;
        }
    }

    finalize_uf_to_sat(uf, k_dim)
}

fn next_perm(a: &mut [u8]) -> bool {
    if a.len() < 2 {
        return false;
    }
    let mut i = a.len() - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = a.len() - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

fn bifid_encrypt_kxk(k_dim: usize, board: &[u8], pt: &[u8], bp: usize) -> Vec<u8> {
    let n_sym = k_dim * k_dim;
    let mut coords = vec![(0u8, 0u8); n_sym];
    let mut grid = vec![vec![0u8; k_dim]; k_dim];
    for idx in 0..n_sym {
        let r = (idx / k_dim) as u8;
        let c = (idx % k_dim) as u8;
        let ch = board[idx];
        coords[ch as usize] = (r, c);
        grid[r as usize][c as usize] = ch;
    }
    let mut out = vec![0u8; pt.len()];
    let mut b_start = 0usize;
    while b_start < pt.len() {
        let l = bp.min(pt.len() - b_start);
        let mut s = Vec::with_capacity(2 * l);
        for i in 0..l {
            s.push(coords[pt[b_start + i] as usize].0);
        }
        for i in 0..l {
            s.push(coords[pt[b_start + i] as usize].1);
        }
        for j in 0..l {
            out[b_start + j] = grid[s[2 * j] as usize][s[2 * j + 1] as usize];
        }
        b_start += l;
    }
    out
}

fn self_test_bruteforce_oracles() {
    let mut seed = 0x5b1f_1d25_2026_u64;
    let mut rnd = || -> usize {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };

    // 1. 2x2 oracle (4! = 24 boards, 300 trials including sparse cribs with half-fixed & free letters!)
    for trial in 0..300 {
        let len = 11usize;
        let bp = 2 + (rnd() % 8);
        let mut pt = vec![0u8; len];
        for x in pt.iter_mut() {
            *x = (rnd() % 4) as u8;
        }
        let mut board = [0u8, 1, 2, 3];
        for i in (1..4).rev() {
            board.swap(i, rnd() % (i + 1));
        }
        let mut m_seq = bifid_encrypt_kxk(2, &board, &pt, bp);
        if trial % 2 == 1 {
            for x in m_seq.iter_mut() {
                *x = (rnd() % 4) as u8;
            }
        }
        let cribs = if trial % 3 == 0 {
            vec![(1, pt[1]), (5, pt[5])]
        } else {
            vec![(1, pt[1]), (2, pt[2]), (5, pt[5]), (8, pt[8]), (9, pt[9])]
        };

        let (_, sat_w) = solve_kxk_bifid_exact(2, &m_seq, &cribs, bp, false);
        let mut perm = [0u8, 1, 2, 3];
        let mut bf_sat = false;
        loop {
            let mut grid = [[0u8; 2]; 2];
            let mut coords = [(0u8, 0u8); 4];
            for idx in 0..4 {
                grid[idx / 2][idx % 2] = perm[idx];
                coords[perm[idx] as usize] = ((idx / 2) as u8, (idx % 2) as u8);
            }
            let mut dec = vec![0u8; len];
            let mut b_s = 0usize;
            while b_s < len {
                let l = bp.min(len - b_s);
                let mut s = Vec::with_capacity(2 * l);
                for j in 0..l {
                    let (r, c) = coords[m_seq[b_s + j] as usize];
                    s.push(r);
                    s.push(c);
                }
                for i in 0..l {
                    dec[b_s + i] = grid[s[i] as usize][s[l + i] as usize];
                }
                b_s += l;
            }
            if cribs.iter().all(|&(pos, ch)| dec[pos] == ch) {
                bf_sat = true;
                break;
            }
            if !next_perm(&mut perm) {
                break;
            }
        }
        assert_eq!(sat_w.is_some(), bf_sat, "2x2 oracle mismatch at trial {}", trial);
    }

    // 2. 3x3 oracle (9! = 362,880 boards, 24 trials including sparse cribs with half-fixed & free letters!)
    for trial in 0..24 {
        let len = 17usize;
        let bp = 3 + (rnd() % 12);
        let mut pt = vec![0u8; len];
        for x in pt.iter_mut() {
            *x = (rnd() % 9) as u8;
        }
        let mut board = [0u8, 1, 2, 3, 4, 5, 6, 7, 8];
        for i in (1..9).rev() {
            board.swap(i, rnd() % (i + 1));
        }
        let mut m_seq = bifid_encrypt_kxk(3, &board, &pt, bp);
        if trial % 2 == 1 {
            for x in m_seq.iter_mut() {
                *x = (rnd() % 9) as u8;
            }
        }
        let cribs = if trial % 3 == 0 {
            vec![(1, pt[1]), (2, pt[2]), (10, pt[10]), (11, pt[11])]
        } else {
            vec![(1, pt[1]), (2, pt[2]), (3, pt[3]), (4, pt[4]), (10, pt[10]), (11, pt[11]), (12, pt[12]), (13, pt[13])]
        };
        let (_, sat_w) = solve_kxk_bifid_exact(3, &m_seq, &cribs, bp, false);

        let mut perm = [0u8, 1, 2, 3, 4, 5, 6, 7, 8];
        let mut bf_sat = false;
        loop {
            let mut grid = [[0u8; 3]; 3];
            let mut coords = [(0u8, 0u8); 9];
            for idx in 0..9 {
                grid[idx / 3][idx % 3] = perm[idx];
                coords[perm[idx] as usize] = ((idx / 3) as u8, (idx % 3) as u8);
            }
            let mut dec = vec![0u8; len];
            let mut b_s = 0usize;
            while b_s < len {
                let l = bp.min(len - b_s);
                let mut s = Vec::with_capacity(2 * l);
                for j in 0..l {
                    let (r, c) = coords[m_seq[b_s + j] as usize];
                    s.push(r);
                    s.push(c);
                }
                for i in 0..l {
                    dec[b_s + i] = grid[s[i] as usize][s[l + i] as usize];
                }
                b_s += l;
            }
            if cribs.iter().all(|&(pos, ch)| dec[pos] == ch) {
                bf_sat = true;
                break;
            }
            if !next_perm(&mut perm) {
                break;
            }
        }
        assert_eq!(sat_w.is_some(), bf_sat, "3x3 oracle mismatch at trial {}", trial);
    }
}

fn str_to_az(s: &str) -> Vec<u8> {
    s.bytes()
        .filter(|b| *b >= b'A' && *b <= b'Z')
        .map(|b| b - b'A')
        .collect()
}

fn rank_table(alpha_str: &str) -> [u8; 26] {
    let bytes = str_to_az(alpha_str);
    assert_eq!(bytes.len(), 26);
    let mut r = [255u8; 26];
    for (i, &b) in bytes.iter().enumerate() {
        r[b as usize] = i as u8;
    }
    r
}

#[derive(Clone)]
struct SatHit {
    source_kind: String,
    outer_key: String,
    outer_mode: String,
    rule: String,
    bp: usize,
    witness_coords: Vec<(u8, u8)>,
}

#[derive(Clone, Copy)]
struct FastUF26 {
    parent: [u8; 52],
    row_mask: [u32; 52],
    col_mask: [u32; 52],
    dirty_mask: u64,
}

impl FastUF26 {
    fn new() -> Self {
        let mut parent = [0u8; 52];
        let mut row_mask = [0u32; 52];
        let mut col_mask = [0u32; 52];
        for u in 0..26 {
            parent[u] = u as u8;
            row_mask[u] = 1u32 << u;
            parent[26 + u] = (26 + u) as u8;
            col_mask[26 + u] = 1u32 << u;
        }
        FastUF26 { parent, row_mask, col_mask, dirty_mask: 0 }
    }

    #[inline(always)]
    fn reset(&mut self) {
        let mut dm = self.dirty_mask;
        while dm != 0 {
            let v = dm.trailing_zeros() as usize;
            dm &= dm - 1;
            self.parent[v] = v as u8;
            if v < 26 {
                self.row_mask[v] = 1u32 << v;
                self.col_mask[v] = 0;
            } else {
                self.row_mask[v] = 0;
                self.col_mask[v] = 1u32 << (v - 26);
            }
        }
        self.dirty_mask = 0;
    }

    #[inline(always)]
    fn find(&mut self, mut x: u8) -> u8 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    #[inline(always)]
    fn union5(&mut self, a: u8, b: u8) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return true;
        }
        let rm = self.row_mask[ra as usize] | self.row_mask[rb as usize];
        if rm.count_ones() > 5 {
            return false;
        }
        let cm = self.col_mask[ra as usize] | self.col_mask[rb as usize];
        if cm.count_ones() > 5 {
            return false;
        }
        let (keep, drop_r) = if ra < rb { (ra as usize, rb as usize) } else { (rb as usize, ra as usize) };
        self.dirty_mask |= (1u64 << keep) | (1u64 << drop_r);
        self.parent[drop_r] = keep as u8;
        self.row_mask[keep] = rm;
        self.col_mask[keep] = cm;
        true
    }
}

#[derive(Clone, Copy)]
struct PreSingleEq {
    var_a: u8, // 0..26 for R(p_ch), 26..52 for C(p_ch)
    m_idx: u8, // 0..97 index into m_az
    m_off: u8, // 0 for R(m_az[m_idx]), 26 for C(m_az[m_idx])
}

#[derive(Clone, Copy)]
struct PrePairEq {
    m_idx1: u8,
    m_off1: u8,
    m_idx2: u8,
    m_off2: u8,
}

struct PrecomputedBifid97 {
    crib24: [u8; 24],
    crib_present_mask: u32,
    non_crib_mask: u32,
    full_eqs_2_73: Vec<Vec<PreSingleEq>>, // indexed by bp (2..=73)
    all_row_eqs_ge74: Vec<PreSingleEq>,   // 24 row equations shared across bp = 74..=97
    rem_eqs_74_97: Vec<Vec<PreSingleEq>>, // 24 col equations indexed by bp - 74 (0..24)
    non_z_base_eqs: Vec<Vec<Vec<PreSingleEq>>>, // [26][98]
    z_pair_eqs: Vec<Vec<Vec<PrePairEq>>>,       // [26][98]
}

impl PrecomputedBifid97 {
    fn new(crib24: &[u8; 24]) -> Self {
        let mut crib_present_mask = 0u32;
        let mut freq = [0u8; 26];
        for &ch in crib24 {
            crib_present_mask |= 1u32 << ch;
            freq[ch as usize] += 1;
        }
        let non_crib_mask = (!crib_present_mask) & ((1u32 << 26) - 1);

        let sort_single = |v: &mut Vec<PreSingleEq>| {
            v.sort_by_key(|eq| {
                let ch = (eq.var_a % 26) as usize;
                (std::cmp::Reverse(freq[ch]), eq.var_a)
            });
        };

        let make_pair = |bp: usize, p_pos: usize| -> PrePairEq {
            let b_start = (p_pos / bp) * bp;
            let l = bp.min(N - b_start);
            let i = p_pos - b_start;
            let t2 = l + i;
            PrePairEq {
                m_idx1: (b_start + (i >> 1)) as u8,
                m_off1: if (i & 1) == 0 { 0 } else { 26 },
                m_idx2: (b_start + (t2 >> 1)) as u8,
                m_off2: if (t2 & 1) == 0 { 0 } else { 26 },
            }
        };

        let mut full_eqs_2_73 = vec![Vec::new(); 74];
        for bp in 2..=73 {
            let mut eqs = Vec::with_capacity(48);
            for q in 0..24 {
                let p_ch = crib24[q];
                let pr = make_pair(bp, CRIB_INDICES[q]);
                eqs.push(PreSingleEq { var_a: p_ch, m_idx: pr.m_idx1, m_off: pr.m_off1 });
                eqs.push(PreSingleEq { var_a: p_ch + 26, m_idx: pr.m_idx2, m_off: pr.m_off2 });
            }
            sort_single(&mut eqs);
            full_eqs_2_73[bp] = eqs;
        }

        let mut all_row_eqs_ge74 = Vec::with_capacity(24);
        for q in 0..24 {
            let p_ch = crib24[q];
            let pr = make_pair(74, CRIB_INDICES[q]);
            all_row_eqs_ge74.push(PreSingleEq { var_a: p_ch, m_idx: pr.m_idx1, m_off: pr.m_off1 });
        }
        sort_single(&mut all_row_eqs_ge74);

        let mut rem_eqs_74_97 = vec![Vec::new(); 24];
        for bp in 74..=97 {
            let mut eqs = Vec::with_capacity(24);
            for q in 0..24 {
                let p_ch = crib24[q];
                let pr = make_pair(bp, CRIB_INDICES[q]);
                eqs.push(PreSingleEq { var_a: p_ch + 26, m_idx: pr.m_idx2, m_off: pr.m_off2 });
            }
            sort_single(&mut eqs);
            rem_eqs_74_97[bp - 74] = eqs;
        }

        let mut non_z_base_eqs = vec![vec![Vec::new(); 98]; 26];
        let mut z_pair_eqs = vec![vec![Vec::new(); 98]; 26];
        for z in 0..26u8 {
            if (crib_present_mask & (1u32 << z)) != 0 {
                for bp in 2..=97 {
                    let mut base_v = Vec::with_capacity(46);
                    let mut zp_v = Vec::with_capacity(3);
                    for q in 0..24 {
                        let p_ch = crib24[q];
                        let pr = make_pair(bp, CRIB_INDICES[q]);
                        if p_ch == z {
                            zp_v.push(pr);
                        } else {
                            base_v.push(PreSingleEq { var_a: p_ch, m_idx: pr.m_idx1, m_off: pr.m_off1 });
                            base_v.push(PreSingleEq { var_a: p_ch + 26, m_idx: pr.m_idx2, m_off: pr.m_off2 });
                        }
                    }
                    sort_single(&mut base_v);
                    non_z_base_eqs[z as usize][bp] = base_v;
                    z_pair_eqs[z as usize][bp] = zp_v;
                }
            }
        }

        PrecomputedBifid97 {
            crib24: *crib24,
            crib_present_mask,
            non_crib_mask,
            full_eqs_2_73,
            all_row_eqs_ge74,
            rem_eqs_74_97,
            non_z_base_eqs,
            z_pair_eqs,
        }
    }
}

#[inline(always)]
fn apply_single_eqs(uf: &mut FastUF26, eqs: &[PreSingleEq], m_az: &[u8; N]) -> bool {
    for eq in eqs {
        let vm = m_az[eq.m_idx as usize] + eq.m_off;
        if !uf.union5(eq.var_a, vm) {
            return false;
        }
    }
    true
}

/// Exact verification helper called only when `FastUF26` passes all 24 cribs (<0.001% of periods).
#[cold]
fn verify_survivor_exact(
    m_az: &[u8; N],
    crib24: &[u8; 24],
    z: u8,
    merge_target_az: Option<u8>,
    bp: usize,
    source_kind: &str,
    key_label: &str,
    mode_label: &str,
    s1_counter: &mut u64,
    hits: &mut Vec<SatHit>,
) {
    let mut to_local = [255u8; 26];
    let mut idx = 0u8;
    for ch in 0..26u8 {
        if ch != z {
            to_local[ch as usize] = idx;
            idx += 1;
        }
    }
    let mut m_local = [0u8; N];
    for pos in 0..N {
        m_local[pos] = to_local[m_az[pos] as usize];
    }
    let mut cribs_loc = [(0usize, 0u8); 24];
    for q in 0..24 {
        let ch = if crib24[q] == z {
            merge_target_az.unwrap()
        } else {
            crib24[q]
        };
        cribs_loc[q] = (CRIB_INDICES[q], to_local[ch as usize]);
    }
    let (s1, sat_w) = solve_kxk_bifid_exact(5, &m_local, &cribs_loc, bp, false);
    if s1 {
        *s1_counter += 1;
    }
    if let Some(coords) = sat_w {
        let rule = match merge_target_az {
            None => format!("merge_{}", (b'A' + z) as char),
            Some(tch) => format!("merge_{}->{}", (b'A' + z) as char, (b'A' + tch) as char),
        };
        hits.push(SatHit {
            source_kind: source_kind.to_string(),
            outer_key: key_label.to_string(),
            outer_mode: mode_label.to_string(),
            rule,
            bp,
            witness_coords: coords,
        });
    }
}

/// Fast exact evaluation using a reusable `FastUF26` with `dirty_mask: u64` reset (~8 slots
/// restored per failed bp, zero 468-byte struct copies in hot path!).
fn check_intermediate_97(
    uf: &mut FastUF26,
    m_az: &[u8; N],
    pre: &PrecomputedBifid97,
    used_mask: u32,
    check_passthrough_j: bool,
    source_kind: &str,
    key_label: &str,
    mode_label: &str,
    s1_counter: &mut u64,
    hits: &mut Vec<SatHit>,
) {
    if used_mask.count_ones() <= 25 {
        let missing_mask = (!used_mask) & ((1u32 << 26) - 1);

        // 1. All missing non-crib letters share the exact same 48 equations: test ONCE per bp!
        let miss_non_crib = missing_mask & pre.non_crib_mask;
        if miss_non_crib != 0 {
            for bp in 2..=73 {
                uf.reset();
                if apply_single_eqs(uf, &pre.full_eqs_2_73[bp], m_az) {
                    let mut mm = miss_non_crib;
                    while mm != 0 {
                        let z = mm.trailing_zeros() as u8;
                        mm &= mm - 1;
                        verify_survivor_exact(
                            m_az, &pre.crib24, z, None, bp, source_kind, key_label, mode_label, s1_counter, hits,
                        );
                    }
                }
            }

            uf.reset();
            if apply_single_eqs(uf, &pre.all_row_eqs_ge74, m_az) {
                let saved_ge74 = *uf;
                for bp in 74..=97 {
                    let mut uf_b = saved_ge74;
                    if apply_single_eqs(&mut uf_b, &pre.rem_eqs_74_97[bp - 74], m_az) {
                        let mut mm = miss_non_crib;
                        while mm != 0 {
                            let z = mm.trailing_zeros() as u8;
                            mm &= mm - 1;
                            verify_survivor_exact(
                                m_az, &pre.crib24, z, None, bp, source_kind, key_label, mode_label, s1_counter, hits,
                            );
                        }
                    }
                }
            }
        }

        // 2. Missing crib letters: reuse `uf.reset()`, only snapshot `uf` if base equations pass (<0.1%)!
        let mut miss_crib = missing_mask & pre.crib_present_mask;
        while miss_crib != 0 {
            let z = miss_crib.trailing_zeros() as u8;
            miss_crib &= miss_crib - 1;
            let base_by_bp = &pre.non_z_base_eqs[z as usize];
            let zpairs_by_bp = &pre.z_pair_eqs[z as usize];

            for bp in 2..=97 {
                uf.reset();
                if !apply_single_eqs(uf, &base_by_bp[bp], m_az) {
                    continue;
                }
                let saved_base = *uf;
                let zpairs = &zpairs_by_bp[bp];
                for tch in 0..26u8 {
                    if tch == z {
                        continue;
                    }
                    let mut uf_t = saved_base;
                    let mut ok = true;
                    for pr in zpairs {
                        let vm1 = m_az[pr.m_idx1 as usize] + pr.m_off1;
                        if !uf_t.union5(tch, vm1) {
                            ok = false;
                            break;
                        }
                        let vm2 = m_az[pr.m_idx2 as usize] + pr.m_off2;
                        if !uf_t.union5(tch + 26, vm2) {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        verify_survivor_exact(
                            m_az, &pre.crib24, z, Some(tch), bp, source_kind, key_label, mode_label, s1_counter, hits,
                        );
                    }
                }
            }
        }
    }

    if check_passthrough_j && (used_mask & (1u32 << 9)) != 0 {
        let mut j_on_crib = false;
        for &p_idx in &CRIB_INDICES {
            if m_az[p_idx] == 9 {
                j_on_crib = true;
                break;
            }
        }
        if !j_on_crib {
            let mut to_local = [255u8; 26];
            let mut idx = 0u8;
            for ch in 0..26u8 {
                if ch != 9 {
                    to_local[ch as usize] = idx;
                    idx += 1;
                }
            }
            let mut m_local = [0u8; N];
            for pos in 0..N {
                let ch = m_az[pos];
                m_local[pos] = if ch == 9 { 255 } else { to_local[ch as usize] };
            }
            let mut cribs_loc = [(0usize, 0u8); 24];
            for q in 0..24 {
                cribs_loc[q] = (CRIB_INDICES[q], to_local[pre.crib24[q] as usize]);
            }
            for bp in 2..=N {
                let (s1, sat_w) = solve_kxk_bifid_exact(5, &m_local, &cribs_loc, bp, true);
                if s1 {
                    *s1_counter += 1;
                }
                if let Some(coords) = sat_w {
                    hits.push(SatHit {
                        source_kind: source_kind.to_string(),
                        outer_key: key_label.to_string(),
                        outer_mode: mode_label.to_string(),
                        rule: "passthrough_J".to_string(),
                        bp,
                        witness_coords: coords,
                    });
                }
            }
        }
    }
}

fn self_test_precomputed_97_equivalence(pre: &PrecomputedBifid97) {
    let mut seed = 0x97_b1f1d_55_2026_u64;
    let mut rnd = || -> usize {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };

    for trial in 0..80 {
        // Choose 1 or 2 omitted letters (covering both non-crib and crib letters!)
        let omit1 = (trial % 26) as u8;
        let omit2 = if trial % 3 == 0 { ((trial * 7 + 3) % 26) as u8 } else { omit1 };
        let mut pool = Vec::new();
        for ch in 0..26u8 {
            if ch != omit1 && ch != omit2 {
                pool.push(ch);
            }
        }

        let mut m_az = [0u8; N];
        if trial % 4 == 0 && pool.len() == 25 {
            // Planted valid 5x5 Bifid ciphertext for omit1!
            let merge_to = pool[rnd() % 25];
            let mut board25 = pool.clone();
            for i in (1..25).rev() {
                board25.swap(i, rnd() % (i + 1));
            }
            let mut to_loc = [255u8; 26];
            for (idx, &ch) in pool.iter().enumerate() {
                to_loc[ch as usize] = idx as u8;
            }
            let mut board_loc = [0u8; 25];
            for idx in 0..25 {
                board_loc[idx] = to_loc[board25[idx] as usize];
            }
            let mut pt_loc = vec![0u8; N];
            for p in 0..N {
                let c_az = pool[rnd() % 25];
                pt_loc[p] = to_loc[c_az as usize];
            }
            for q in 0..24 {
                let c_az = if pre.crib24[q] == omit1 { merge_to } else { pre.crib24[q] };
                pt_loc[CRIB_INDICES[q]] = to_loc[c_az as usize];
            }
            let bp = 2 + (rnd() % 96);
            let enc_loc = bifid_encrypt_kxk(5, &board_loc, &pt_loc, bp);
            for p in 0..N {
                m_az[p] = pool[enc_loc[p] as usize];
            }
        } else {
            for p in 0..N {
                m_az[p] = pool[rnd() % pool.len()];
            }
        }

        let mut used_mask = 0u32;
        for &ch in &m_az {
            used_mask |= 1u32 << ch;
        }

        let mut fast_s1 = 0u64;
        let mut fast_hits = Vec::new();
        let mut uf26 = FastUF26::new();
        check_intermediate_97(
            &mut uf26,
            &m_az,
            pre,
            used_mask,
            true,
            "test",
            "K",
            "M",
            &mut fast_s1,
            &mut fast_hits,
        );

        // Naive reference across all missing letters, merge targets, and bp = 2..=97
        let mut naive_s1 = 0u64;
        let mut naive_sat = 0usize;
        if used_mask.count_ones() <= 25 {
            let mut mm = (!used_mask) & ((1u32 << 26) - 1);
            while mm != 0 {
                let z = mm.trailing_zeros() as u8;
                mm &= mm - 1;
                let mut to_loc = [255u8; 26];
                let mut idx = 0u8;
                for ch in 0..26u8 {
                    if ch != z {
                        to_loc[ch as usize] = idx;
                        idx += 1;
                    }
                }
                let mut m_loc = [0u8; N];
                for p in 0..N {
                    m_loc[p] = to_loc[m_az[p] as usize];
                }
                if (pre.crib_present_mask & (1u32 << z)) == 0 {
                    let mut cribs_loc = [(0usize, 0u8); 24];
                    for q in 0..24 {
                        cribs_loc[q] = (CRIB_INDICES[q], to_loc[pre.crib24[q] as usize]);
                    }
                    for bp in 2..=N {
                        let (s1, w) = solve_kxk_bifid_exact(5, &m_loc, &cribs_loc, bp, false);
                        if s1 { naive_s1 += 1; }
                        if w.is_some() { naive_sat += 1; }
                    }
                } else {
                    for tch in 0..26u8 {
                        if tch == z { continue; }
                        let mut cribs_loc = [(0usize, 0u8); 24];
                        for q in 0..24 {
                            let c = if pre.crib24[q] == z { tch } else { pre.crib24[q] };
                            cribs_loc[q] = (CRIB_INDICES[q], to_loc[c as usize]);
                        }
                        for bp in 2..=N {
                            let (s1, w) = solve_kxk_bifid_exact(5, &m_loc, &cribs_loc, bp, false);
                            if s1 { naive_s1 += 1; }
                            if w.is_some() { naive_sat += 1; }
                        }
                    }
                }
            }
        }
        if (used_mask & (1u32 << 9)) != 0 && CRIB_INDICES.iter().all(|&p| m_az[p] != 9) {
            let mut to_loc = [255u8; 26];
            let mut idx = 0u8;
            for ch in 0..26u8 {
                if ch != 9 {
                    to_loc[ch as usize] = idx;
                    idx += 1;
                }
            }
            let mut m_loc = [0u8; N];
            for p in 0..N {
                m_loc[p] = if m_az[p] == 9 { 255 } else { to_loc[m_az[p] as usize] };
            }
            let mut cribs_loc = [(0usize, 0u8); 24];
            for q in 0..24 {
                cribs_loc[q] = (CRIB_INDICES[q], to_loc[pre.crib24[q] as usize]);
            }
            for bp in 2..=N {
                let (s1, w) = solve_kxk_bifid_exact(5, &m_loc, &cribs_loc, bp, true);
                if s1 { naive_s1 += 1; }
                if w.is_some() { naive_sat += 1; }
            }
        }
        assert_eq!(fast_s1, naive_s1, "Precomputed97 s1 mismatch at trial {}", trial);
        assert_eq!(fast_hits.len(), naive_sat, "Precomputed97 sat mismatch at trial {}", trial);
    }
}

fn scan_part_a_dict(
    ct: &[u8; N],
    pre_arc: &Arc<PrecomputedBifid97>,
    ranks: &[[u8; 26]; 2],
    alphas: &[[u8; 26]; 2],
    words: &[Vec<u8>],
    threads: usize,
) -> (u64, u64, Vec<SatHit>) {
    let words_arc = Arc::new(words.to_vec());
    let next_idx = Arc::new(AtomicUsize::new(0));
    let le25_total = Arc::new(AtomicU64::new(0));
    let s1_total = Arc::new(AtomicU64::new(0));
    let hits_out: Arc<Mutex<Vec<SatHit>>> = Arc::new(Mutex::new(Vec::new()));

    let ct_arc = Arc::new(*ct);
    let ranks_arc = Arc::new(*ranks);
    let alphas_arc = Arc::new(*alphas);

    let mode_specs: [(usize, &'static str, i32, i32); 6] = [
        (0, "STD/vig", 1, -1),
        (0, "STD/beau", -1, 1),
        (0, "STD/var", 1, 1),
        (1, "KRY/vig", 1, -1),
        (1, "KRY/beau", -1, 1),
        (1, "KRY/var", 1, 1),
    ];

    let mut handles = Vec::new();
    for _ in 0..threads {
        let words = Arc::clone(&words_arc);
        let next_idx = Arc::clone(&next_idx);
        let le25_total = Arc::clone(&le25_total);
        let s1_total = Arc::clone(&s1_total);
        let hits_out = Arc::clone(&hits_out);
        let ct = Arc::clone(&ct_arc);
        let pre = Arc::clone(pre_arc);
        let ranks = Arc::clone(&ranks_arc);
        let alphas = Arc::clone(&alphas_arc);

        handles.push(thread::spawn(move || {
            let mut dec_tbl = [[[0u8; 26]; 26]; 6];
            for (mi, &(a_id, _, sc, sk)) in mode_specs.iter().enumerate() {
                let r = &ranks[a_id];
                let a = &alphas[a_id];
                for c_ch in 0..26 {
                    for k_ch in 0..26 {
                        let mut v = (sc * (r[c_ch] as i32) + sk * (r[k_ch] as i32)) % 26;
                        if v < 0 {
                            v += 26;
                        }
                        dec_tbl[mi][c_ch][k_ch] = a[v as usize];
                    }
                }
            }

            let mut local_le25 = 0u64;
            let mut local_s1 = 0u64;
            let mut local_hits = Vec::new();
            let mut m_az = [0u8; N];
            let mut uf26 = FastUF26::new();
            let chunk = 512usize;

            loop {
                let start = next_idx.fetch_add(chunk, Ordering::Relaxed);
                if start >= words.len() {
                    break;
                }
                let end = (start + chunk).min(words.len());
                for wi in start..end {
                    let kw = &words[wi];
                    let p = kw.len();
                    for (mi, &(_, m_lbl, _, _)) in mode_specs.iter().enumerate() {
                        let dt = &dec_tbl[mi];
                        let mut mask: u32 = 0;
                        for pos in 0..N {
                            let ch = dt[ct[pos] as usize][kw[pos % p] as usize];
                            m_az[pos] = ch;
                            mask |= 1u32 << ch;
                        }
                        if mask.count_ones() <= 25 {
                            local_le25 += 1;
                        }
                        let j_ok = (mask & (1u32 << 9)) != 0 && {
                            let mut ok = true;
                            for &cp in &CRIB_INDICES {
                                if m_az[cp] == 9 {
                                    ok = false;
                                    break;
                                }
                            }
                            ok
                        };
                        if mask.count_ones() <= 25 || j_ok {
                            let k_str: String = kw.iter().map(|&b| (b'A' + b) as char).collect();
                            check_intermediate_97(
                                &mut uf26,
                                &m_az,
                                &pre,
                                mask,
                                true,
                                "dict",
                                &k_str,
                                m_lbl,
                                &mut local_s1,
                                &mut local_hits,
                            );
                        }
                    }
                }
            }

            le25_total.fetch_add(local_le25, Ordering::Relaxed);
            s1_total.fetch_add(local_s1, Ordering::Relaxed);
            if !local_hits.is_empty() {
                hits_out.lock().unwrap().extend(local_hits);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    let hits = hits_out.lock().unwrap().clone();
    (
        le25_total.load(Ordering::Relaxed),
        s1_total.load(Ordering::Relaxed),
        hits,
    )
}

fn scan_part_b_short_periods(
    ct: &[u8; N],
    pre_arc: &Arc<PrecomputedBifid97>,
    ranks: &[[u8; 26]; 2],
    alphas: &[[u8; 26]; 2],
    p_filter: Option<usize>,
    threads: usize,
) -> (u64, u64, u64, Vec<SatHit>) {
    let mode_specs: [(usize, &'static str, i32, i32); 4] = [
        (0, "STD/vig_var", 1, -1),
        (0, "STD/beau", -1, 1),
        (1, "KRY/vig_var", 1, -1),
        (1, "KRY/beau", -1, 1),
    ];

    let mut total_keys_evaluated = 0u64;
    let le25_total = Arc::new(AtomicU64::new(0));
    let s1_total = Arc::new(AtomicU64::new(0));
    let hits_out: Arc<Mutex<Vec<SatHit>>> = Arc::new(Mutex::new(Vec::new()));

    for p in 2..=5usize {
        if let Some(pf) = p_filter {
            if p != pf {
                continue;
            }
        }
        let n_keys: usize = 26usize.pow(p as u32);
        total_keys_evaluated += (n_keys as u64) * 4;

        for &(a_id, m_lbl, sc, sk) in &mode_specs {
            let r = &ranks[a_id];
            let a = &alphas[a_id];
            let mut dec_t = [[0u8; 26]; 26];
            for c_ch in 0..26 {
                for k_ch in 0..26 {
                    let mut v = (sc * (r[c_ch] as i32) + sk * (r[k_ch] as i32)) % 26;
                    if v < 0 {
                        v += 26;
                    }
                    dec_t[c_ch][k_ch] = a[v as usize];
                }
            }

            let mut res_mask = vec![[0u32; 26]; p];
            for res in 0..p {
                for k_ch in 0..26 {
                    let mut bm = 0u32;
                    let mut pos = res;
                    while pos < N {
                        let out_ch = dec_t[ct[pos] as usize][k_ch];
                        bm |= 1u32 << out_ch;
                        pos += p;
                    }
                    res_mask[res][k_ch] = bm;
                }
            }

            let next_k0 = Arc::new(AtomicUsize::new(0));
            let res_mask_arc = Arc::new(res_mask);
            let ct_copy = *ct;
            let mut handles = Vec::new();

            for _ in 0..threads {
                let next_k0 = Arc::clone(&next_k0);
                let res_mask = Arc::clone(&res_mask_arc);
                let pre = Arc::clone(pre_arc);
                let le25_total = Arc::clone(&le25_total);
                let s1_total = Arc::clone(&s1_total);
                let hits_out = Arc::clone(&hits_out);

                handles.push(thread::spawn(move || {
                    let mut local_le25 = 0u64;
                    let mut local_s1 = 0u64;
                    let mut local_hits = Vec::new();
                    let mut m_az = [0u8; N];
                    let mut uf26 = FastUF26::new();

                    // Incremental recursive key walker: decodes residue `r_idx` ONCE per prefix!
                    #[allow(clippy::too_many_arguments)]
                    fn walk_res(
                        r_idx: usize,
                        p: usize,
                        bm_so_far: u32,
                        kw: &mut [u8; 5],
                        m_az: &mut [u8; N],
                        ct: &[u8; N],
                        dec_t: &[[u8; 26]; 26],
                        res_mask: &[[u32; 26]],
                        uf26: &mut FastUF26,
                        pre: &PrecomputedBifid97,
                        m_lbl: &str,
                        local_le25: &mut u64,
                        local_s1: &mut u64,
                        local_hits: &mut Vec<SatHit>,
                    ) {
                        let rm_slice = &res_mask[r_idx];
                        if r_idx + 1 < p {
                            for kr in 0..26usize {
                                kw[r_idx] = kr as u8;
                                let mut pos = r_idx;
                                while pos < N {
                                    m_az[pos] = dec_t[ct[pos] as usize][kr];
                                    pos += p;
                                }
                                walk_res(
                                    r_idx + 1,
                                    p,
                                    bm_so_far | rm_slice[kr],
                                    kw,
                                    m_az,
                                    ct,
                                    dec_t,
                                    res_mask,
                                    uf26,
                                    pre,
                                    m_lbl,
                                    local_le25,
                                    local_s1,
                                    local_hits,
                                );
                            }
                        } else {
                            for kr in 0..26usize {
                                let bm = bm_so_far | rm_slice[kr];
                                if bm.count_ones() <= 25 {
                                    *local_le25 += 1;
                                    kw[r_idx] = kr as u8;
                                    let mut pos = r_idx;
                                    while pos < N {
                                        m_az[pos] = dec_t[ct[pos] as usize][kr];
                                        pos += p;
                                    }
                                    let hits_before = local_hits.len();
                                    check_intermediate_97(
                                        uf26,
                                        m_az,
                                        pre,
                                        bm,
                                        false,
                                        "short_p",
                                        "",
                                        m_lbl,
                                        local_s1,
                                        local_hits,
                                    );
                                    if local_hits.len() > hits_before {
                                        let k_str: String = kw[..p].iter().map(|&b| (b'A' + b) as char).collect();
                                        for h in &mut local_hits[hits_before..] {
                                            h.outer_key = k_str.clone();
                                        }
                                    }
                                }
                            }
                        }
                    }

                    loop {
                        let k0 = next_k0.fetch_add(1, Ordering::Relaxed);
                        if k0 >= 26 {
                            break;
                        }
                        let mut kw = [0u8; 5];
                        kw[0] = k0 as u8;
                        let mut pos = 0usize;
                        while pos < N {
                            m_az[pos] = dec_t[ct_copy[pos] as usize][k0];
                            pos += p;
                        }
                        walk_res(
                            1,
                            p,
                            res_mask[0][k0],
                            &mut kw,
                            &mut m_az,
                            &ct_copy,
                            &dec_t,
                            &res_mask,
                            &mut uf26,
                            &pre,
                            m_lbl,
                            &mut local_le25,
                            &mut local_s1,
                            &mut local_hits,
                        );
                    }

                    le25_total.fetch_add(local_le25, Ordering::Relaxed);
                    s1_total.fetch_add(local_s1, Ordering::Relaxed);
                    if !local_hits.is_empty() {
                        hits_out.lock().unwrap().extend(local_hits);
                    }
                }));
            }

            for h in handles {
                h.join().unwrap();
            }
        }
    }

    let hits = hits_out.lock().unwrap().clone();
    (
        total_keys_evaluated,
        le25_total.load(Ordering::Relaxed),
        s1_total.load(Ordering::Relaxed),
        hits,
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut batch_cts_path = String::new();
    let mut dict_path = String::new();
    let mut std_str = String::new();
    let mut kry_str = String::new();
    let mut crib_str = String::new();
    let mut out_path = String::new();
    let mut threads: usize = 4;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--batch-cts" => { i += 1; batch_cts_path = args[i].clone(); }
            "--dict" => { i += 1; dict_path = args[i].clone(); }
            "--std-alpha" => { i += 1; std_str = args[i].clone(); }
            "--kry-alpha" => { i += 1; kry_str = args[i].clone(); }
            "--crib-pt" => { i += 1; crib_str = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().clamp(1, 4); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let crib_v = str_to_az(&crib_str);
    assert_eq!(crib_v.len(), 24);
    let mut crib24 = [0u8; 24];
    crib24.copy_from_slice(&crib_v);
    let pre = Arc::new(PrecomputedBifid97::new(&crib24));

    let t_ora = Instant::now();
    self_test_bruteforce_oracles();
    self_test_precomputed_97_equivalence(&pre);
    let ora_sec = t_ora.elapsed().as_secs_f64();

    let std_b = str_to_az(&std_str);
    let kry_b = str_to_az(&kry_str);
    let mut alphas = [[0u8; 26]; 2];
    alphas[0].copy_from_slice(&std_b);
    alphas[1].copy_from_slice(&kry_b);
    let ranks = [rank_table(&std_str), rank_table(&kry_str)];

    let dict_f = File::open(&dict_path).expect("open dict");
    let mut words: Vec<Vec<u8>> = Vec::new();
    for line in BufReader::new(dict_f).lines() {
        let w = str_to_az(&line.unwrap());
        if !w.is_empty() {
            words.push(w);
        }
    }

    // Batch file format: `tag \t part_b_mode(0=none, 1=all p=2..5, 2..5=only that p) \t ciphertext_97`
    let ct_f = File::open(&batch_cts_path).expect("open batch cts");
    let mut cts: Vec<(String, u8, [u8; N])> = Vec::new();
    for line in BufReader::new(ct_f).lines() {
        let line = line.unwrap();
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        let b_mode: u8 = parts[1].parse().unwrap();
        let v = str_to_az(parts[2]);
        assert_eq!(v.len(), N);
        let mut arr = [0u8; N];
        arr.copy_from_slice(&v);
        cts.push((parts[0].to_string(), b_mode, arr));
    }

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"oracle_2x2_3x3_sec\": {:.4},\n", ora_sec));
    json.push_str(&format!("  \"dict_word_count\": {},\n", words.len()));
    json.push_str("  \"results\": [\n");

    for (idx, (tag, b_mode, ct_arr)) in cts.iter().enumerate() {
        let ta = Instant::now();
        let (a_le25, a_s1, a_hits) = scan_part_a_dict(
            ct_arr,
            &pre,
            &ranks,
            &alphas,
            &words,
            threads,
        );
        let a_sec = ta.elapsed().as_secs_f64();

        let (b_evals, b_le25, b_s1, b_hits, b_sec) = if *b_mode > 0 {
            let p_filt = if *b_mode >= 2 { Some(*b_mode as usize) } else { None };
            let tb = Instant::now();
            let (ev, l25, s1, hs) = scan_part_b_short_periods(
                ct_arr,
                &pre,
                &ranks,
                &alphas,
                p_filt,
                threads,
            );
            (ev, l25, s1, hs, tb.elapsed().as_secs_f64())
        } else {
            (0, 0, 0, Vec::new(), 0.0)
        };

        let mut all_hits = a_hits;
        all_hits.extend(b_hits);
        eprintln!(
            "      [{}/{}] {} -> A_sec={:.2}s (le25={}, s1={}) B_sec={:.2}s (le25={}, s1={}) SAT={}",
            idx + 1,
            cts.len(),
            tag,
            a_sec,
            a_le25,
            a_s1,
            b_sec,
            b_le25,
            b_s1,
            all_hits.len()
        );

        if idx > 0 {
            json.push_str(",\n");
        }
        json.push_str("    {\n");
        json.push_str(&format!("      \"tag\": \"{}\",\n", tag));
        json.push_str(&format!("      \"part_a_outer_evals\": {},\n", (words.len() as u64) * 6));
        json.push_str(&format!("      \"part_a_le25_count\": {},\n", a_le25));
        json.push_str(&format!("      \"part_a_stage1_uf_passed\": {},\n", a_s1));
        json.push_str(&format!("      \"part_a_sec\": {:.4},\n", a_sec));
        json.push_str(&format!("      \"part_b_outer_evals\": {},\n", b_evals));
        json.push_str(&format!("      \"part_b_le25_count\": {},\n", b_le25));
        json.push_str(&format!("      \"part_b_stage1_uf_passed\": {},\n", b_s1));
        json.push_str(&format!("      \"part_b_sec\": {:.4},\n", b_sec));
        json.push_str(&format!("      \"sat_count\": {},\n", all_hits.len()));
        json.push_str("      \"hits\": [");
        for (hi, h) in all_hits.iter().take(50).enumerate() {
            if hi > 0 {
                json.push(',');
            }
            let c_str: Vec<String> = h.witness_coords.iter().map(|&(r, c)| format!("[{},{}]", r, c)).collect();
            json.push_str(&format!(
                "{{\"source\":\"{}\",\"outer_key\":\"{}\",\"outer_mode\":\"{}\",\"rule\":\"{}\",\"bp\":{},\"coords\":[{}]}}",
                h.source_kind,
                h.outer_key,
                h.outer_mode,
                h.rule,
                h.bp,
                c_str.join(",")
            ));
        }
        json.push_str("]\n    }");
    }
    json.push_str("\n  ]\n}\n");

    if !out_path.is_empty() {
        let mut f = File::create(&out_path).expect("create out");
        f.write_all(json.as_bytes()).expect("write out");
    } else {
        print!("{}", json);
    }
}
