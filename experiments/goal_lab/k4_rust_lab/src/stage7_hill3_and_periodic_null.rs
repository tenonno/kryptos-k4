//! Mode 14: Hill 3x3 Cipher (Sculpture Extra-'L' -> "HILL") x Transposition
//!   - Part A: Exhaustive over 11,872 transpositions (Columnar w=2..7 enc/dec + Weltzeituhr 48)
//!             x 3 trigram alignments (offset 0, 1, 2) x 2 alphabets (STD, KRYPTOS)
//!   - Part B: 16-Thread Parallel SA over Wide Single (w=8..16) & Double Columnar (w1 x w2)
//!
//! Inside the two cribs (21..33 and 63..73), every alignment (0, 1, 2 mod 3) yields
//! 6 or 7 complete 3-letter blocks (18 or 21 crib letters!). Solving A = C * P^{-1} (mod 26)
//! from 3 invertible plaintext blocks gives an exact O(1) Hill 3x3 check with 9..12
//! independent verification equations!
//!
//! Mode 15: Periodic Null Removal (1 null every m chars, m = 14..32, e.g. m=24 Weltzeituhr
//!          or m=31 sculpture row) x Transposition x Periodic Polyalphabetic.

use crate::common::{K4Data, Rng, CRIB_POS, N};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const INV26: [i32; 26] = [
    0, 1, 0, 9, 0, 21, 0, 15, 0, 3, 0, 19, 0, 0, 0, 7, 0, 23, 0, 11, 0, 5, 0, 17, 0, 25,
];

fn det3_mod26(m: &[[i32; 3]; 3]) -> i32 {
    let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    ((d % 26) + 26) % 26
}

fn inv3_mod26(m: &[[i32; 3]; 3]) -> Option<[[i32; 3]; 3]> {
    let d = det3_mod26(m);
    let inv_d = INV26[d as usize];
    if inv_d == 0 {
        return None;
    }
    let mut cof = [[0i32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let r1 = (r + 1) % 3;
            let r2 = (r + 2) % 3;
            let c1 = (c + 1) % 3;
            let c2 = (c + 2) % 3;
            let minor = m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
            // Transpose of cofactor matrix = adjugate: inv[c][r] = minor * inv_d mod 26
            cof[c][r] = (((minor * inv_d) % 26) + 26) % 26;
        }
    }
    Some(cof)
}

struct Hill3Basis {
    label: String,
    use_kry: bool,
    block_pos: Vec<usize>,
    pt_blocks: Vec<[i32; 3]>,
    basis_idx: [usize; 3],
    p_inv: [[i32; 3]; 3],
}

fn build_hill3_bases(data: &K4Data) -> Vec<Hill3Basis> {
    let mut bases = Vec::new();
    for use_kry in [false, true] {
        let pt_arr = if use_kry { &data.pt_kry } else { &data.pt_std };
        for align in 0..3usize {
            let mut block_pos = Vec::new();
            let mut pt_blocks = Vec::new();
            // Scan all 3-letter blocks starting at align + 3*k that lie fully inside ENE (21..34) or BC (63..74)
            let mut p = align;
            while p + 2 < N {
                let in_ene = p >= 21 && p + 2 <= 33;
                let in_bc = p >= 63 && p + 2 <= 73;
                if in_ene || in_bc {
                    let i0 = if in_ene { p - 21 } else { 13 + (p - 63) };
                    block_pos.push(p);
                    pt_blocks.push([pt_arr[i0] as i32, pt_arr[i0 + 1] as i32, pt_arr[i0 + 2] as i32]);
                }
                p += 3;
            }
            // Find first 3 blocks forming an invertible 3x3 matrix mod 26
            let nb = block_pos.len();
            'outer: for i0 in 0..nb {
                for i1 in (i0 + 1)..nb {
                    for i2 in (i1 + 1)..nb {
                        let mat = [
                            [pt_blocks[i0][0], pt_blocks[i1][0], pt_blocks[i2][0]],
                            [pt_blocks[i0][1], pt_blocks[i1][1], pt_blocks[i2][1]],
                            [pt_blocks[i0][2], pt_blocks[i1][2], pt_blocks[i2][2]],
                        ];
                        if let Some(p_inv) = inv3_mod26(&mat) {
                            bases.push(Hill3Basis {
                                label: format!("{}/align{}", if use_kry { "KRY" } else { "STD" }, align),
                                use_kry,
                                block_pos,
                                pt_blocks,
                                basis_idx: [i0, i1, i2],
                                p_inv,
                            });
                            break 'outer;
                        }
                    }
                }
            }
        }
    }
    bases
}

#[inline(always)]
fn score_hill3(ct: &[u8; N], perm: &[usize; N], basis: &Hill3Basis) -> u8 {
    let [i0, i1, i2] = basis.basis_idx;
    let p0 = basis.block_pos[i0];
    let p1 = basis.block_pos[i1];
    let p2 = basis.block_pos[i2];

    let c_mat = [
        [ct[perm[p0]] as i32, ct[perm[p1]] as i32, ct[perm[p2]] as i32],
        [ct[perm[p0 + 1]] as i32, ct[perm[p1 + 1]] as i32, ct[perm[p2 + 1]] as i32],
        [ct[perm[p0 + 2]] as i32, ct[perm[p1 + 2]] as i32, ct[perm[p2 + 2]] as i32],
    ];

    // A = C * P^{-1} (mod 26)
    let mut a = [[0i32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut s = 0;
            for k in 0..3 {
                s += c_mat[r][k] * basis.p_inv[k][c];
            }
            a[r][c] = s % 26;
        }
    }
    if INV26[det3_mod26(&a) as usize] == 0 {
        return 0;
    }

    let mut matched = 0u8;
    for b in 0..basis.block_pos.len() {
        let bp = basis.block_pos[b];
        let x = &basis.pt_blocks[b];
        for r in 0..3 {
            let pred = (a[r][0] * x[0] + a[r][1] * x[1] + a[r][2] * x[2]) % 26;
            if pred == ct[perm[bp + r]] as i32 {
                matched += 1;
            }
        }
    }
    matched
}

fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 { return false; }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 { return false; }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] { j -= 1; }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

fn columnar_perm(order: &[usize], out: &mut [usize; N]) {
    let w = order.len();
    let full_rows = N / w;
    let rem = N % w;
    let mut pos = 0usize;
    for &c in order {
        let col_len = if c < rem { full_rows + 1 } else { full_rows };
        for r in 0..col_len {
            out[pos] = r * w + c;
            pos += 1;
        }
    }
}

fn invert_perm(p: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    for i in 0..N { inv[p[i]] = i; }
    inv
}

fn build_transpositions() -> Vec<(String, [usize; N])> {
    let mut perms = Vec::with_capacity(11900);
    let mut id = [0usize; N];
    for i in 0..N { id[i] = i; }
    perms.push(("identity".to_string(), id));

    for w in 2..=7 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let mut p = [0usize; N];
            columnar_perm(&ord, &mut p);
            let inv = invert_perm(&p);
            perms.push((format!("col_w{}_{:?}_enc", w, ord), p));
            perms.push((format!("col_w{}_{:?}_dec", w, ord), inv));
            if !next_permutation(&mut ord) { break; }
        }
    }
    for shear in 0..24 {
        let mut p = [0usize; N];
        let mut pos = 0usize;
        for c in 0..24 {
            for r in 0..4 {
                p[pos] = r * 24 + ((c + r * shear) % 24);
                pos += 1;
            }
        }
        p[96] = 96;
        perms.push((format!("W24_sh{}", shear), p));
        perms.push((format!("W24_sh{}_inv", shear), invert_perm(&p)));
    }
    perms
}

pub fn run_stage7_hill3_and_nulls(threads: usize) {
    let t0 = Instant::now();
    let data = Arc::new(K4Data::new());
    let bases = Arc::new(build_hill3_bases(&data));
    let perms = Arc::new(build_transpositions());

    println!("========================================================================");
    println!("[Mode 14A: Hill 3x3 x 11,873 Transpositions Exhaustive (6 bases: STD/KRY x 3 alignments)]");
    let mut best_ex = (0u8, 0u8, String::new());
    for (pname, perm) in perms.iter() {
        for b in bases.iter() {
            let ct = if b.use_kry { &data.ct_kry } else { &data.ct_std };
            let sc = score_hill3(ct, perm, b);
            let tot = (b.block_pos.len() * 3) as u8;
            if sc > best_ex.0 {
                best_ex = (sc, tot, format!("Hill3x3({}) + {}", b.label, pname));
            }
        }
    }
    println!(
        "  Done in {:.2}s | Evals: {} | Best: {}/{} | {}",
        t0.elapsed().as_secs_f64(),
        perms.len() * bases.len(),
        best_ex.0, best_ex.1, best_ex.2
    );

    // Part B: Hill 3x3 x Wide & Double Columnar Parallel SA
    let t1 = Instant::now();
    println!("========================================================================");
    println!("[Mode 14B: Hill 3x3 x Wide (w=8..16) & Double Columnar Parallel SA]");
    let specs: Arc<Vec<(usize, usize)>> = Arc::new(vec![
        (8, 0), (9, 0), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (16, 0),
        (5, 6), (5, 7), (6, 7), (7, 7), (7, 8), (8, 8), (8, 9), (9, 10),
    ]);
    let total_evals = Arc::new(AtomicU64::new(0));
    let best_sa = Arc::new(Mutex::new((0u8, 0u8, String::new())));

    let restarts_per_thread = 160usize;
    let steps_per_restart = 50_000usize;

    thread::scope(|s| {
        for tid in 0..threads {
            let data = Arc::clone(&data);
            let bases = Arc::clone(&bases);
            let specs = Arc::clone(&specs);
            let total_evals = Arc::clone(&total_evals);
            let best_sa = Arc::clone(&best_sa);

            s.spawn(move || {
                let mut rng = Rng::new(0x3333_4111_0000_0014u64 ^ ((tid as u64) << 32));
                let mut p1 = [0usize; N];
                let mut p2 = [0usize; N];
                let mut pc = [0usize; N];
                let mut perm = [0usize; N];
                let mut local_evals = 0u64;

                let eval_h3 = |perm: &[usize; N]| -> (u8, u8, usize) {
                    let mut best = 0u8;
                    let mut best_tot = 18u8;
                    let mut best_bi = 0usize;
                    for (bi, b) in bases.iter().enumerate() {
                        let ct = if b.use_kry { &data.ct_kry } else { &data.ct_std };
                        let sc = score_hill3(ct, perm, b);
                        if sc > best {
                            best = sc;
                            best_tot = (b.block_pos.len() * 3) as u8;
                            best_bi = bi;
                        }
                    }
                    (best, best_tot, best_bi)
                };

                for restart in 0..restarts_per_thread {
                    let (w1, w2) = specs[(tid + restart) % specs.len()];
                    let invert = (restart & 1) == 1;
                    let mut ord1: Vec<usize> = (0..w1).collect();
                    rng.shuffle(&mut ord1);
                    let mut ord2: Vec<usize> = if w2 > 0 { (0..w2).collect() } else { Vec::new() };
                    if w2 > 0 { rng.shuffle(&mut ord2); }

                    let build = |o1: &[usize], o2: &[usize], p1: &mut [usize; N], p2: &mut [usize; N], pc: &mut [usize; N], out: &mut [usize; N]| {
                        columnar_perm(o1, p1);
                        if o2.is_empty() {
                            if invert { *out = invert_perm(p1); } else { *out = *p1; }
                        } else {
                            columnar_perm(o2, p2);
                            for i in 0..N { pc[i] = p1[p2[i]]; }
                            if invert { *out = invert_perm(pc); } else { *out = *pc; }
                        }
                    };

                    build(&ord1, &ord2, &mut p1, &mut p2, &mut pc, &mut perm);
                    let (mut cur_sc, _, _) = eval_h3(&perm);
                    local_evals += 1;

                    for step in 0..steps_per_restart {
                        let temp = 1.4 * (0.05f64 / 1.4).powf((step as f64) / (steps_per_restart as f64));
                        let mut2 = w2 > 0 && rng.gen_range(2) == 1;
                        let (a, b) = if mut2 {
                            let i = rng.gen_range(w2);
                            let mut j = rng.gen_range(w2);
                            while j == i { j = rng.gen_range(w2); }
                            ord2.swap(i, j);
                            (i, j)
                        } else {
                            let i = rng.gen_range(w1);
                            let mut j = rng.gen_range(w1);
                            while j == i { j = rng.gen_range(w1); }
                            ord1.swap(i, j);
                            (i, j)
                        };

                        build(&ord1, &ord2, &mut p1, &mut p2, &mut pc, &mut perm);
                        let (sc, tot, bi) = eval_h3(&perm);
                        local_evals += 1;

                        let delta = (sc as f64) - (cur_sc as f64);
                        if delta >= 0.0 || rng.gen_f64() < (delta / temp).exp() {
                            cur_sc = sc;
                            if sc >= 15 {
                                let mut gb = best_sa.lock().unwrap();
                                if sc > gb.0 {
                                    *gb = (
                                        sc, tot,
                                        format!("Hill3x3({}) Col({},{}) inv={}", bases[bi].label, w1, w2, invert),
                                    );
                                }
                            }
                        } else {
                            if mut2 { ord2.swap(a, b); } else { ord1.swap(a, b); }
                        }
                    }
                }
                total_evals.fetch_add(local_evals, Ordering::Relaxed);
            });
        }
    });

    let ev = total_evals.load(Ordering::Relaxed);
    let secs = t1.elapsed().as_secs_f64();
    let gb = best_sa.lock().unwrap();
    println!(
        "  Done in {:.2}s | Perm evals: {} ({:.0}/s) | Hill3x3 evals: {}",
        secs, ev, (ev as f64) / secs.max(1e-6), ev * 6
    );
    println!("  Best SA: {}/{} | {}", gb.0, gb.1, gb.2);

    // --- Mode 15: Periodic Null Removal (every m chars, m=14..32) x Periodic Polyalphabetic ---
    let t2 = Instant::now();
    println!("========================================================================");
    println!("[Mode 15: Periodic Null Removal (1 null every m chars, m=14..32, e.g. m=24,31) x Periodic Sub]");
    let mut best_pn = (0u8, String::new());
    let mut hits_pn = 0usize;
    let mut total_pn = 0usize;

    for m in 14..=32usize {
        for phase in 0..m {
            // Check if any crib position is hit by a null
            let mut hits_crib = false;
            for &cp in &CRIB_POS {
                if cp % m == phase {
                    hits_crib = true;
                    break;
                }
            }
            if hits_crib {
                continue;
            }
            // Remap crib positions after removing nulls at i % m == phase
            let mut cpos_new = [0usize; 24];
            for j in 0..24 {
                let cp = CRIB_POS[j];
                let nulls_before = if cp >= phase { 1 + (cp - phase) / m } else { 0 };
                cpos_new[j] = cp - nulls_before;
            }
            for use_kry in [false, true] {
                let ct = if use_kry { &data.ct_kry } else { &data.ct_std };
                let pt = if use_kry { &data.pt_kry } else { &data.pt_std };
                for mode in 0..3u8 {
                    let mut k_req = [0u8; 24];
                    for j in 0..24 {
                        let c = ct[CRIB_POS[j]];
                        let pv = pt[j];
                        k_req[j] = match mode {
                            0 => (c + 26 - pv) % 26,
                            1 => (c + pv) % 26,
                            _ => (pv + 26 - c) % 26,
                        };
                    }
                    for p in 2..=16usize {
                        total_pn += 1;
                        let mut sc = 0u8;
                        for r in 0..p {
                            let mut cnt = [0u8; 26];
                            let mut mc = 0u8;
                            for j in 0..24 {
                                if cpos_new[j] % p == r {
                                    let v = k_req[j] as usize;
                                    cnt[v] += 1;
                                    if cnt[v] > mc { mc = cnt[v]; }
                                }
                            }
                            sc += mc;
                        }
                        if sc == 24 {
                            hits_pn += 1;
                        }
                        if sc > best_pn.0 {
                            best_pn = (sc, format!("NullEvery(m={},ph={}) {}/{}/p={}", m, phase, if use_kry { "KRY" } else { "STD" }, ["vig", "beau", "var"][mode as usize], p));
                        }
                    }
                }
            }
        }
    }
    println!(
        "  Done in {:.2}s | Configs: {} | 24/24 hits: {} | Best: {}/24 {}",
        t2.elapsed().as_secs_f64(), total_pn, hits_pn, best_pn.0, best_pn.1
    );
}
