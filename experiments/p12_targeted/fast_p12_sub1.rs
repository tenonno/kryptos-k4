// Targeted exact 2-thread solver for (10, 11) invert=True, P = 12, outer periodic (sub_on_ct = true).
// Exploits:
//   - L1-resident slot_off_mask[rb][s]: u128 (offsets with (off + rb) % 12 == s)
//   - L2-resident shift_off_mask[t][rb][v]: u128 (offsets with shift_tbl[t][off + rb] == v)
//   - Exact forward checking: when key_val[s] = v is assigned, every unplaced non-empty column cb2
//     has forbidden offsets !(slot_off_mask[rb2][s] & !shift_off_mask[t2][rb2][v]) cleared + future_mask check.
//
// Modes:
//   fast_p12_sub1 validate <use_kry:0|1> <mode:0|1> <a0> <a1> <ct_csv> <crib_pt_csv>
//   fast_p12_sub1 run <threads:1|2> <time_limit_sec> <ckpt_jsonl_path> <ct_csv> <crib_pt_csv>

use std::collections::HashSet;
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const W1: usize = 10;
const W2: usize = 11;
const P: usize = 12;
const K_CRIB: usize = 24;
const CRIB_POS: [usize; K_CRIB] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
];
const L1: [usize; W1] = [10, 10, 10, 10, 10, 10, 10, 9, 9, 9];
const L2: [usize; W2] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8];

const REACHABLE_OFFS: [usize; 29] = [
    0,
    8, 9,
    16, 17, 18,
    25, 26, 27,
    34, 35, 36,
    43, 44, 45,
    52, 53, 54,
    61, 62, 63,
    70, 71, 72,
    79, 80, 81,
    88, 89,
];

const STD_ALPHA: &[u8; 26] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &[u8; 26] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

#[inline(always)]
fn req_shift(p: u8, c: u8, mode: u8) -> u8 {
    match mode {
        0 => (c + 26 - p) % 26,
        1 => (c + p) % 26,
        _ => unreachable!(),
    }
}

fn alpha_map(use_kry: bool) -> [u8; 26] {
    let alph = if use_kry { KRY_ALPHA } else { STD_ALPHA };
    let mut map = [0u8; 26];
    for (i, &ch) in alph.iter().enumerate() {
        map[(ch - b'A') as usize] = i as u8;
    }
    map
}

fn build_all_reachable_mask() -> u128 {
    let mut m = 0u128;
    for &o in &REACHABLE_OFFS {
        m |= 1u128 << o;
    }
    m
}

fn build_rank_off_masks() -> [u128; W2] {
    let mut masks = [0u128; W2];
    for k in 0..W2 {
        let min_short = k.saturating_sub(9);
        let max_short = k.min(2);
        for s in min_short..=max_short {
            let off = 9 * k - s;
            masks[k] |= 1u128 << off;
        }
    }
    masks
}

fn build_future_masks(all_reach: u128) -> [u128; N + 1] {
    let mut fm = [0u128; N + 1];
    for off in 0..=N {
        if off == 0 {
            fm[off] = all_reach;
        } else if off < 128 {
            fm[off] = all_reach & !((1u128 << off) - 1);
        } else {
            fm[off] = 0;
        }
    }
    fm
}

fn build_slot_off_masks() -> [[u128; P]; 9] {
    let mut m = [[0u128; P]; 9];
    for rb in 0..9 {
        for &off in &REACHABLE_OFFS {
            if off + rb < N {
                let s = (off + rb) % P;
                m[rb][s] |= 1u128 << off;
            }
        }
    }
    m
}

struct SettingSpec {
    shift_tbl: [[u8; N]; K_CRIB],
    shift_off_mask: Box<[[[u128; 26]; 9]; K_CRIB]>,
}

impl SettingSpec {
    fn new(use_kry: bool, mode: u8, ct_std: &[u8; N], pt_std: &[u8; K_CRIB]) -> Self {
        let amap = alpha_map(use_kry);
        let mut ct_a = [0u8; N];
        for i in 0..N {
            ct_a[i] = amap[ct_std[i] as usize];
        }
        let mut pt_a = [0u8; K_CRIB];
        for t in 0..K_CRIB {
            pt_a[t] = amap[pt_std[t] as usize];
        }
        let mut shift_tbl = [[0u8; N]; K_CRIB];
        for t in 0..K_CRIB {
            for j in 0..N {
                shift_tbl[t][j] = req_shift(pt_a[t], ct_a[j], mode);
            }
        }
        let mut shift_off_mask = Box::new([[[0u128; 26]; 9]; K_CRIB]);
        for t in 0..K_CRIB {
            for rb in 0..9 {
                for &off in &REACHABLE_OFFS {
                    if off + rb < N {
                        let v = shift_tbl[t][off + rb] as usize;
                        shift_off_mask[t][rb][v] |= 1u128 << off;
                    }
                }
            }
        }
        SettingSpec { shift_tbl, shift_off_mask }
    }
}

#[derive(Clone)]
struct Witness {
    order_a: [usize; W1],
    order_b: [usize; W2],
    key_nums: Vec<u8>,
}

struct ColBGroup {
    len: [u8; W2],
    t_idx: [[u8; 8]; W2],
    row_b: [[u8; 8]; W2],
    nonempty_mask: u16,
}

#[inline(always)]
fn build_col_b_group(col_a_start: &[usize; W1]) -> ColBGroup {
    let mut g = ColBGroup {
        len: [0u8; W2],
        t_idx: [[0u8; 8]; W2],
        row_b: [[0u8; 8]; W2],
        nonempty_mask: 0,
    };
    for t in 0..K_CRIB {
        let pos = CRIB_POS[t];
        let m = col_a_start[pos % W1] + (pos / W1);
        let cb = m % W2;
        let rb = (m / W2) as u8;
        let l = g.len[cb] as usize;
        g.t_idx[cb][l] = t as u8;
        g.row_b[cb][l] = rb;
        g.len[cb] = (l + 1) as u8;
        g.nonempty_mask |= 1u16 << cb;
    }
    g
}

#[inline(always)]
fn compute_valid_masks(
    spec: &SettingSpec,
    g: &ColBGroup,
    all_reach: u128,
    rank_masks: &[u128; W2],
    valid_off: &mut [u128; W2],
) -> bool {
    let mut union_mask = 0u128;
    for cb in 0..W2 {
        let cnt = g.len[cb] as usize;
        let mut mask = if cb < 9 { all_reach & !(1u128 << 89) } else { all_reach };
        if cnt >= 2 {
            for a in 0..cnt {
                let ta = g.t_idx[cb][a] as usize;
                let ra = g.row_b[cb][a] as usize;
                for b in (a + 1)..cnt {
                    let tb = g.t_idx[cb][b] as usize;
                    let rb = g.row_b[cb][b] as usize;
                    if (ra % P) == (rb % P) {
                        let mut pair_mask = 0u128;
                        let mut rem = mask;
                        while rem != 0 {
                            let off = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            if spec.shift_tbl[ta][off + ra] == spec.shift_tbl[tb][off + rb] {
                                pair_mask |= 1u128 << off;
                            }
                        }
                        mask = pair_mask;
                        if mask == 0 {
                            return false;
                        }
                    }
                }
            }
        }
        valid_off[cb] = mask;
        union_mask |= mask;
    }
    for k in 0..W2 {
        if (union_mask & rank_masks[k]) == 0 {
            return false;
        }
    }
    true
}

#[inline(always)]
fn backtrack_b_sub1_fc(
    spec: &SettingSpec,
    g: &ColBGroup,
    valid_off: &[u128; W2],
    future_masks: &[u128; N + 1],
    slot_off_masks: &[[u128; P]; 9],
    k_rank: usize,
    offset: usize,
    used_mask: u16,
    order_a: &[usize; W1],
    order_b: &mut [usize; W2],
    key_val: &mut [i8; P],
    nodes: &mut u64,
    witness: &mut Option<Witness>,
) -> bool {
    *nodes += 1;
    if k_rank == W2 {
        let mut key_nums = Vec::with_capacity(P);
        for s in 0..P {
            key_nums.push(if key_val[s] < 0 { 0 } else { key_val[s] as u8 });
        }
        *witness = Some(Witness {
            order_a: *order_a,
            order_b: *order_b,
            key_nums,
        });
        return true;
    }

    let off_bit = 1u128 << offset;

    for cb in 0..W2 {
        if (used_mask & (1u16 << cb)) != 0 {
            continue;
        }
        if (valid_off[cb] & off_bit) == 0 {
            continue;
        }
        let next_used = used_mask | (1u16 << cb);
        let next_off = offset + L2[cb];
        let fmask = future_masks[next_off];

        let mut next_valid = *valid_off;
        let mut changed_slots = 0u16;
        let mut new_pairs_len = 0usize;
        let mut new_s = [0usize; 8];
        let mut new_v = [0usize; 8];
        let mut ok = true;

        let cnt = g.len[cb] as usize;
        for idx in 0..cnt {
            let t = g.t_idx[cb][idx] as usize;
            let j = offset + (g.row_b[cb][idx] as usize);
            let s = j % P;
            let v = spec.shift_tbl[t][j];
            let cur = key_val[s];
            if cur == -1 {
                key_val[s] = v as i8;
                changed_slots |= 1u16 << s;
                new_s[new_pairs_len] = s;
                new_v[new_pairs_len] = v as usize;
                new_pairs_len += 1;
            } else if cur != v as i8 {
                ok = false;
                break;
            }
        }

        if ok && k_rank + 1 < W2 {
            let mut rem = g.nonempty_mask & !next_used;
            while rem != 0 {
                let cb2 = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let mut nv = next_valid[cb2] & fmask;
                if nv == 0 {
                    ok = false;
                    break;
                }
                if new_pairs_len > 0 {
                    let cnt2 = g.len[cb2] as usize;
                    for i2 in 0..cnt2 {
                        let t2 = g.t_idx[cb2][i2] as usize;
                        let rb2 = g.row_b[cb2][i2] as usize;
                        for ni in 0..new_pairs_len {
                            let s = new_s[ni];
                            let v = new_v[ni];
                            let forbid = slot_off_masks[rb2][s] & !spec.shift_off_mask[t2][rb2][v];
                            nv &= !forbid;
                        }
                    }
                    if nv == 0 {
                        ok = false;
                        break;
                    }
                }
                next_valid[cb2] = nv;
            }
        }

        if ok {
            order_b[k_rank] = cb;
            let found = backtrack_b_sub1_fc(
                spec,
                g,
                &next_valid,
                future_masks,
                slot_off_masks,
                k_rank + 1,
                next_off,
                next_used,
                order_a,
                order_b,
                key_val,
                nodes,
                witness,
            );
            let mut cm = changed_slots;
            while cm != 0 {
                let s = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                key_val[s] = -1;
            }
            if found {
                return true;
            }
        } else {
            let mut cm = changed_slots;
            while cm != 0 {
                let s = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                key_val[s] = -1;
            }
        }
    }
    false
}

struct ShardOutcome {
    nodes_per_setting: Vec<u64>,
    pruned_zero_node: Vec<u64>,
    witnesses: Vec<Option<Witness>>,
    elapsed_ms: u128,
}

fn run_shard(
    a0: usize,
    a1: usize,
    specs: &[SettingSpec],
    active_flags: &[AtomicBool],
    all_reach: u128,
    rank_masks: &[u128; W2],
    future_masks: &[u128; N + 1],
    slot_off_masks: &[[u128; P]; 9],
) -> ShardOutcome {
    let t0 = Instant::now();
    let ns = specs.len();
    let mut nodes_per_setting = vec![0u64; ns];
    let mut pruned_zero_node = vec![0u64; ns];
    let mut witnesses: Vec<Option<Witness>> = vec![None; ns];
    let mut local_active: Vec<bool> = active_flags.iter().map(|f| f.load(Ordering::Relaxed)).collect();

    let mut order_a = [0usize; W1];
    let mut col_a_start = [0usize; W1];
    order_a[0] = a0;
    col_a_start[a0] = 0;
    let off1 = L1[a0];
    order_a[1] = a1;
    col_a_start[a1] = off1;
    let off2 = off1 + L1[a1];
    let used2 = (1u16 << a0) | (1u16 << a1);

    fn rec_a(
        k: usize,
        offset: usize,
        used: u16,
        order_a: &mut [usize; W1],
        col_a_start: &mut [usize; W1],
        specs: &[SettingSpec],
        local_active: &mut [bool],
        active_flags: &[AtomicBool],
        all_reach: u128,
        rank_masks: &[u128; W2],
        future_masks: &[u128; N + 1],
        slot_off_masks: &[[u128; P]; 9],
        nodes_per_setting: &mut [u64],
        pruned_zero_node: &mut [u64],
        witnesses: &mut [Option<Witness>],
    ) {
        if k == W1 {
            let g = build_col_b_group(col_a_start);
            let mut valid_off = [0u128; W2];
            let mut order_b = [0usize; W2];
            let mut key_val = [-1i8; P];
            for s in 0..specs.len() {
                if !local_active[s] {
                    continue;
                }
                if !compute_valid_masks(&specs[s], &g, all_reach, rank_masks, &mut valid_off) {
                    pruned_zero_node[s] += 1;
                    continue;
                }
                let mut w_opt: Option<Witness> = None;
                let found = backtrack_b_sub1_fc(
                    &specs[s],
                    &g,
                    &valid_off,
                    future_masks,
                    slot_off_masks,
                    0,
                    0,
                    0,
                    order_a,
                    &mut order_b,
                    &mut key_val,
                    &mut nodes_per_setting[s],
                    &mut w_opt,
                );
                if found {
                    witnesses[s] = w_opt;
                    local_active[s] = false;
                    active_flags[s].store(false, Ordering::Relaxed);
                }
            }
            return;
        }
        for c in 0..W1 {
            if (used & (1u16 << c)) != 0 {
                continue;
            }
            order_a[k] = c;
            col_a_start[c] = offset;
            rec_a(
                k + 1,
                offset + L1[c],
                used | (1u16 << c),
                order_a,
                col_a_start,
                specs,
                local_active,
                active_flags,
                all_reach,
                rank_masks,
                future_masks,
                slot_off_masks,
                nodes_per_setting,
                pruned_zero_node,
                witnesses,
            );
        }
    }

    rec_a(
        2,
        off2,
        used2,
        &mut order_a,
        &mut col_a_start,
        specs,
        &mut local_active,
        active_flags,
        all_reach,
        rank_masks,
        future_masks,
        slot_off_masks,
        &mut nodes_per_setting,
        &mut pruned_zero_node,
        &mut witnesses,
    );

    ShardOutcome {
        nodes_per_setting,
        pruned_zero_node,
        witnesses,
        elapsed_ms: t0.elapsed().as_millis(),
    }
}

fn parse_csv_arr<const M: usize>(s: &str) -> [u8; M] {
    let v: Vec<u8> = s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<u8>().unwrap()).collect();
    assert_eq!(v.len(), M);
    let mut arr = [0u8; M];
    arr.copy_from_slice(&v);
    arr
}

fn build_shard_pairs() -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(90);
    for a0 in 0..W1 {
        for a1 in 0..W1 {
            if a0 != a1 {
                pairs.push((a0, a1));
            }
        }
    }
    pairs
}

fn witness_to_json(w: &Option<Witness>) -> String {
    match w {
        Some(x) => format!(
            "{{\"order_a\":{:?},\"order_b\":{:?},\"key_nums\":{:?}}}",
            x.order_a, x.order_b, x.key_nums
        ),
        None => "null".to_string(),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let all_reach = build_all_reachable_mask();
    let rank_masks = build_rank_off_masks();
    let future_masks = build_future_masks(all_reach);
    let slot_off_masks = build_slot_off_masks();

    if args[1] == "validate" {
        let use_kry = args[2] == "1";
        let mode: u8 = args[3].parse().unwrap();
        let a0: usize = args[4].parse().unwrap();
        let a1: usize = args[5].parse().unwrap();
        let ct_std = parse_csv_arr::<N>(&args[6]);
        let pt_std = parse_csv_arr::<K_CRIB>(&args[7]);

        let spec = SettingSpec::new(use_kry, mode, &ct_std, &pt_std);
        let active = vec![AtomicBool::new(true)];
        let out = run_shard(a0, a1, &[spec], &active, all_reach, &rank_masks, &future_masks, &slot_off_masks);
        let st = if out.witnesses[0].is_some() { "SAT" } else { "UNSAT" };
        println!(
            "{{\"status\":\"{}\",\"a0\":{},\"a1\":{},\"nodes\":{},\"pruned_zero_node\":{},\"elapsed_ms\":{},\"witness\":{}}}",
            st, a0, a1, out.nodes_per_setting[0], out.pruned_zero_node[0], out.elapsed_ms, witness_to_json(&out.witnesses[0])
        );
        return;
    }

    if args[1] == "run" {
        let threads: usize = args[2].parse::<usize>().unwrap().min(2).max(1);
        let time_limit_ms: u128 = (args[3].parse::<f64>().unwrap() * 1000.0) as u128;
        let ckpt_path = &args[4];
        let ct_std = parse_csv_arr::<N>(&args[5]);
        let pt_std = parse_csv_arr::<K_CRIB>(&args[6]);
        let skip_mask: u8 = if args.len() >= 8 { args[7].parse().unwrap() } else { 0 };

        // 4 canonical sub_on_ct = true settings: 0=STD-Vig, 1=STD-Beau, 2=KRY-Vig, 3=KRY-Beau
        let mut specs = Vec::with_capacity(4);
        let mut active_flags = Vec::with_capacity(4);
        for use_kry in [false, true] {
            for mode in [0u8, 1u8] {
                let idx = (usize::from(use_kry) * 2) + (mode as usize);
                specs.push(SettingSpec::new(use_kry, mode, &ct_std, &pt_std));
                active_flags.push(AtomicBool::new((skip_mask & (1u8 << idx)) == 0));
            }
        }

        let mut done_shards: HashSet<usize> = HashSet::new();
        if let Ok(f) = File::open(ckpt_path) {
            for line in BufReader::new(f).lines().flatten() {
                if let Some(pos) = line.find("\"shard\":") {
                    let rest = &line[pos + 8..];
                    let num_s: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                    if let Ok(sid) = num_s.parse::<usize>() {
                        done_shards.insert(sid);
                    }
                }
            }
        }

        let pairs = build_shard_pairs();
        let pending: Vec<usize> = (0..90).filter(|s| !done_shards.contains(s)).collect();
        let next_idx = AtomicUsize::new(0);
        let global_start = Instant::now();
        let stop_time = AtomicBool::new(false);

        let file_mutex = Mutex::new(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(ckpt_path)
                .expect("open checkpoint file"),
        );

        thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    loop {
                        if stop_time.load(Ordering::Relaxed)
                            || global_start.elapsed().as_millis() >= time_limit_ms
                        {
                            stop_time.store(true, Ordering::Relaxed);
                            break;
                        }
                        let pos = next_idx.fetch_add(1, Ordering::Relaxed);
                        if pos >= pending.len() {
                            break;
                        }
                        let sid = pending[pos];
                        let (a0, a1) = pairs[sid];
                        let out = run_shard(a0, a1, &specs, &active_flags, all_reach, &rank_masks, &future_masks, &slot_off_masks);

                        let wits_json: Vec<String> = out.witnesses.iter().map(witness_to_json).collect();
                        let line = format!(
                            "{{\"period\":12,\"sub_on_ct\":true,\"shard\":{},\"a0\":{},\"a1\":{},\"elapsed_ms\":{},\"nodes\":{:?},\"pruned0\":{:?},\"witnesses\":[{}]}}\n",
                            sid,
                            a0,
                            a1,
                            out.elapsed_ms,
                            out.nodes_per_setting,
                            out.pruned_zero_node,
                            wits_json.join(",")
                        );
                        let mut f = file_mutex.lock().unwrap();
                        f.write_all(line.as_bytes()).unwrap();
                        f.flush().unwrap();
                    }
                });
            }
        });

        let completed_now = next_idx.load(Ordering::Relaxed).min(pending.len());
        let final_done = done_shards.len() + completed_now;
        let elapsed_ms = global_start.elapsed().as_millis();
        println!(
            "{{\"period\":12,\"sub_on_ct\":true,\"threads\":{},\"shards_completed\":{},\"total_shards\":90,\"timed_out\":{},\"elapsed_ms\":{}}}",
            threads,
            final_done,
            stop_time.load(Ordering::Relaxed),
            elapsed_ms
        );
    }
}
