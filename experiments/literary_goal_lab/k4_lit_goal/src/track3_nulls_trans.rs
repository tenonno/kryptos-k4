// Track 3: Non-1-to-1 Masking — Simultaneous Sparse Null Insertion (1..4 nulls)
//          x Unknown Wide Columnar Transposition (w=6..12) x Periodic Sub (p=4..9)
//          via 16-thread Rust SA + Synthetic Positive Control.

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

#[inline]
fn eval_nulls_col_sub(
    ct_a: &[u8; N],
    null_mask: &[bool; N],
    col_order: &[usize],
    p: usize,
    mode: u8,
    alpha: &[u8; 26],
    pt_crib_a: &[u8; 24],
    en_bg: &[f64; 676],
    order_sub_first: bool,
    pt_buf: &mut [u8; N],
) -> (usize, usize, f64, f64, usize) {
    // Extract M = N - k_nulls kept ciphertext characters & shifted crib positions
    let mut kept = [0u8; N];
    let mut m_len = 0usize;
    let mut shifted_cribs = [0usize; 24];
    let mut crib_idx = 0usize;
    for i in 0..N {
        if !null_mask[i] {
            if crib_idx < 24 && CRIBS[crib_idx].0 == i {
                shifted_cribs[crib_idx] = m_len;
                crib_idx += 1;
            }
            kept[m_len] = ct_a[i];
            m_len += 1;
        } else if crib_idx < 24 && CRIBS[crib_idx].0 == i {
            // Null cannot overwrite an official crib position in this model
            return (0, 0, -9.0, 0.0, m_len);
        }
    }
    if crib_idx != 24 {
        return (0, 0, -9.0, 0.0, m_len);
    }

    let mut perm = [0usize; N];
    columnar_perm(m_len, col_order, &mut perm[..m_len]);

    let mut votes = [[0u8; 26]; 12];
    for k in 0..24 {
        let j = shifted_cribs[k];
        let cpos = perm[j];
        let c = kept[cpos] as i32;
        let pv = pt_crib_a[k] as i32;
        let kv = match mode {
            0 => (c - pv).rem_euclid(26),
            1 => (c + pv).rem_euclid(26),
            _ => (pv - c).rem_euclid(26),
        } as usize;
        let k_idx = if order_sub_first { j % p } else { cpos % p };
        votes[k_idx][kv] += 1;
    }

    let mut key = [0u8; 12];
    let mut crib_hits = 0usize;
    for r in 0..p {
        let mut bv = 0u8;
        let mut bk = 0u8;
        for kv in 0..26 {
            if votes[r][kv] > bv {
                bv = votes[r][kv];
                bk = kv as u8;
            }
        }
        key[r] = bk;
        crib_hits += bv as usize;
    }

    for j in 0..m_len {
        let cpos = perm[j];
        let c = kept[cpos] as i32;
        let kv = key[if order_sub_first { j % p } else { cpos % p }] as i32;
        let pv = match mode {
            0 => (c - kv).rem_euclid(26),
            1 => (kv - c).rem_euclid(26),
            _ => (c + kv).rem_euclid(26),
        } as usize;
        pt_buf[j] = alpha[pv];
    }

    // Literary soft-crib 'THE' right before shifted BERLINCLOCK (shifted_cribs[13] - 3..shifted_cribs[13])
    let mut soft_hits = 0usize;
    let b_start = shifted_cribs[13];
    if b_start >= 3 {
        if pt_buf[b_start - 3] == b'T' - b'A' { soft_hits += 1; }
        if pt_buf[b_start - 2] == b'H' - b'A' { soft_hits += 1; }
        if pt_buf[b_start - 1] == b'E' - b'A' { soft_hits += 1; }
    }

    let bg = bigram_avg(&pt_buf[..m_len], en_bg);
    let ic = ioc(&pt_buf[..m_len]);
    (crib_hits, soft_hits, bg, ic, m_len)
}

fn sa_nulls_col_sub(
    ct_a: [u8; N],
    alpha: [u8; 26],
    pt_crib_a: [u8; 24],
    k_nulls: usize,
    w: usize,
    p: usize,
    mode: u8,
    order_sub_first: bool,
    en_bg: &[f64; 676],
    restarts: usize,
    steps: usize,
    seed: u64,
    counter: &AtomicU64,
) -> (usize, f64, f64, String, Vec<usize>, Vec<usize>) {
    let mut rng = Rng64::new(seed);
    let mut non_cribs = Vec::with_capacity(73);
    let mut is_crib = [false; N];
    for &(pos, _) in &CRIBS { is_crib[pos] = true; }
    for i in 0..N {
        if !is_crib[i] { non_cribs.push(i); }
    }

    let mut best_c = 0usize;
    let mut best_bg = -999.0f64;
    let mut best_ic = 0.0f64;
    let mut best_pt = String::new();
    let mut best_nulls: Vec<usize> = Vec::new();
    let mut best_col: Vec<usize> = Vec::new();
    let mut pt_buf = [0u8; N];

    for _ in 0..restarts {
        let mut null_mask = [false; N];
        let mut null_pos = Vec::with_capacity(k_nulls);
        while null_pos.len() < k_nulls {
            let cand = non_cribs[rng.gen_usize(non_cribs.len())];
            if !null_mask[cand] {
                null_mask[cand] = true;
                null_pos.push(cand);
            }
        }
        let mut col_ord: Vec<usize> = (0..w).collect();
        for i in (1..w).rev() {
            let j = rng.gen_usize(i + 1);
            col_ord.swap(i, j);
        }

        let (mut cc, mut cs, mut cbg, mut cic, mut cm) = eval_nulls_col_sub(
            &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
        );
        let mut cobj = (cc as f64) * 3.0 + (cs as f64) * 0.4 + cbg * 4.0;
        let mut local_evals = 1u64;

        let t0 = 2.5f64;
        let t1 = 0.04f64;
        let ratio = (t1 / t0).powf(1.0 / (steps as f64));
        let mut temp = t0;

        for st in 0..steps {
            let move_null = (st % 3) == 0;
            if move_null {
                let ni = rng.gen_usize(k_nulls);
                let old_p = null_pos[ni];
                let mut new_p = non_cribs[rng.gen_usize(non_cribs.len())];
                while null_mask[new_p] {
                    new_p = non_cribs[rng.gen_usize(non_cribs.len())];
                }
                null_mask[old_p] = false;
                null_mask[new_p] = true;
                null_pos[ni] = new_p;
                let (nc, ns, nbg, nic, nm) = eval_nulls_col_sub(
                    &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
                );
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cs = ns; cbg = nbg; cic = nic; cm = nm; cobj = nobj;
                } else {
                    null_mask[new_p] = false;
                    null_mask[old_p] = true;
                    null_pos[ni] = old_p;
                }
            } else {
                let a = rng.gen_usize(w);
                let mut b = rng.gen_usize(w - 1);
                if b >= a { b += 1; }
                col_ord.swap(a, b);
                let (nc, ns, nbg, nic, nm) = eval_nulls_col_sub(
                    &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
                );
                local_evals += 1;
                let nobj = (nc as f64) * 3.0 + (ns as f64) * 0.4 + nbg * 4.0;
                if nobj >= cobj || rng.gen_f64() < ((nobj - cobj) / temp).exp() {
                    cc = nc; cs = ns; cbg = nbg; cic = nic; cm = nm; cobj = nobj;
                } else {
                    col_ord.swap(a, b);
                }
            }
            if cc > best_c || (cc == best_c && cbg > best_bg) {
                best_c = cc; best_bg = cbg; best_ic = cic;
                eval_nulls_col_sub(
                    &ct_a, &null_mask, &col_ord, p, mode, &alpha, &pt_crib_a, en_bg, order_sub_first, &mut pt_buf,
                );
                best_pt = nums_to_str(&pt_buf[..cm]);
                best_nulls = null_pos.clone();
                best_nulls.sort();
                best_col = col_ord.clone();
            }
            temp *= ratio;
        }
        counter.fetch_add(local_evals, Ordering::Relaxed);
        let _ = (cs, cic, cm);
    }
    (best_c, best_bg, best_ic, best_pt, best_nulls, best_col)
}

pub fn run_track3(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("TRACK 3: Non-1-to-1 Sparse Nulls (1..4) x Wide Columnar x Sub SA");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut k4_ct = [0u8; N];
    k4_ct.copy_from_slice(&k4_vec);

    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);
    let kry_a = kryptos_alpha();
    let inv_kry = invert_alpha(&kry_a);
    let mut ct_kry = [0u8; N];
    for i in 0..N { ct_kry[i] = inv_kry[k4_ct[i] as usize]; }
    let pt_crib_std: [u8; 24] = core::array::from_fn(|k| CRIBS[k].1);
    let pt_crib_kry: [u8; 24] = core::array::from_fn(|k| inv_kry[CRIBS[k].1 as usize]);

    // Synthetic Positive Control: 95-char English plaintext + 2 inserted nulls -> 97-char CT
    {
        let mut base_pt = str_to_nums(K3_BENCH_97);
        // Place cribs at shifted positions assuming nulls at 10 and 50 (in final 97-char CT)
        let null_set = [10usize, 50usize];
        let mut core_pt = base_pt[..95].to_vec();
        for &(pos, ch) in &CRIBS {
            let sh = null_set.iter().filter(|&&np| np < pos).count();
            core_pt[pos - sh] = ch;
        }
        let col_ord = vec![4, 1, 6, 0, 7, 2, 5, 3]; // w=8
        let mut perm = [0usize; 95];
        columnar_perm(95, &col_ord, &mut perm);
        let key6 = [2u8, 14, 7, 21, 9, 3];
        // Sub->Trans: kept[perm[j]] = (PT[j] + key[j % 6]) mod 26
        let mut kept = [0u8; 95];
        for j in 0..95 {
            let pv = inv_kry[core_pt[j] as usize] as usize;
            kept[perm[j]] = ((pv + key6[j % 6] as usize) % 26) as u8;
        }
        // Insert 2 dummy nulls at positions 10 and 50
        let mut syn_ct = [0u8; N];
        let mut ki = 0usize;
        for i in 0..N {
            if i == 10 || i == 50 {
                syn_ct[i] = 23; // dummy 'X'
            } else {
                syn_ct[i] = kept[ki];
                ki += 1;
            }
        }
        let dummy = AtomicU64::new(0);
        let (sc, sbg, sic, _spt, sn, scol) = sa_nulls_col_sub(
            syn_ct, kry_a, pt_crib_kry, 2, 8, 6, 0, true, &en_bg, 20, 40_000, 99999, &dummy,
        );
        println!(
            "  [Synthetic Control: 2 nulls + w=8 + p=6] recovered crib={}/24 bg={:.4} IoC={:.4} nulls={:?} col={:?}",
            sc, sbg, sic, sn, scol
        );
    }

    let total_evals = Arc::new(AtomicU64::new(0));
    let configs = [
        (1, 7, 6), (1, 8, 6), (1, 8, 7), (1, 9, 7),
        (2, 7, 6), (2, 8, 6), (2, 8, 7), (2, 9, 7), (2, 10, 8),
        (3, 8, 6), (3, 8, 7), (3, 9, 7),
        (4, 8, 6), (4, 9, 7),
    ];

    for &(k_nulls, w, p) in &configs {
        let mut best_all = (0usize, -999.0f64, 0.0f64, String::new(), Vec::new(), Vec::new());
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let bg = Arc::clone(&en_bg);
            let cnt = Arc::clone(&total_evals);
            let use_kry = (tid & 1) == 1;
            let sub_first = ((tid >> 1) & 1) == 0;
            let mode = ((tid >> 2) % 3) as u8;
            let ct_in = if use_kry { ct_kry } else { k4_ct };
            let a_in = if use_kry { kry_a } else { std_a };
            let pc_in = if use_kry { pt_crib_kry } else { pt_crib_std };
            ths.push(thread::spawn(move || {
                sa_nulls_col_sub(
                    ct_in, a_in, pc_in, k_nulls, w, p, mode, sub_first, &bg,
                    12, 35_000,
                    500_000 + tid as u64 * 211 + (k_nulls * 1000 + w * 10 + p) as u64,
                    &cnt,
                )
            }));
        }
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_all.0 || (r.0 == best_all.0 && r.1 > best_all.1) {
                best_all = r;
            }
        }
        let preview = if best_all.3.len() >= 48 { &best_all.3[..48] } else { &best_all.3 };
        println!(
            "  [Nulls={} w={:2} p={}] best_crib={:2}/24 bg={:.4} IoC={:.4} nulls={:?} | {}",
            k_nulls, w, p, best_all.0, best_all.1, best_all.2, best_all.4, preview
        );
    }

    let ev = total_evals.load(Ordering::Relaxed);
    println!(
        "Track 3 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        ev,
        t_start.elapsed().as_secs_f64(),
        (ev as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
