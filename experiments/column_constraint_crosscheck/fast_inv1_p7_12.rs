// Ultra-fast 2-thread sharded exact solver for (10, 11) invert=True, P in 7..=12.
// Exploits:
//   - Zero-allocation stack-only inner loops
//   - Shared order_a -> by_col_b[11] computation across all 8 canonical settings of a period P
//   - Exact precomputed L1-resident shift tables shift_tbl[24][97]
//   - Exact within-column self-consistency u128 bitmask pruning over the 29 reachable offsets
//   - Resumable 90-shard (prefix pair (a0, a1) of 10!) JSONL checkpointing
//   - Strictly <= 2 threads via std::thread::scope
//
// Modes:
//   1. Single-shard validation mode:
//      fast_inv1_p7_12 validate <period> <alpha:0|1> <mode:0|1> <sub_on_ct:0|1> <a0> <a1> <ct_csv> <crib_pt_csv>
//   2. Full 90-shard resumable period mode (all 8 canonical settings of period P simultaneously on K4):
//      fast_inv1_p7_12 run <period> <threads:1|2> <time_limit_sec> <ckpt_jsonl_path> <ct_csv> <crib_pt_csv> [skip_mask_8bit]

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
const K_CRIB: usize = 24;
const CRIB_POS: [usize; K_CRIB] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
];
const L1: [usize; W1] = [10, 10, 10, 10, 10, 10, 10, 9, 9, 9];
const L2: [usize; W2] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8];

// All 29 reachable offsets for w2=11 (9 long cols of len 9, 2 short cols of len 8)
// Rank k has offset in [9*k - min(k,2), 9*k - max(0, k-9)]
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
        0 => (c + 26 - p) % 26, // vig
        1 => (c + p) % 26,      // beau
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

#[derive(Clone)]
struct SettingSpec {
    idx: usize,
    use_kry: bool,
    mode: u8,
    sub_on_ct: bool,
    period: usize,
    shift_tbl: [[u8; N]; K_CRIB],
    slot_fixed: [u8; K_CRIB], // used when !sub_on_ct
}

impl SettingSpec {
    fn new(idx: usize, use_kry: bool, mode: u8, sub_on_ct: bool, period: usize, ct_std: &[u8; N], pt_std: &[u8; K_CRIB]) -> Self {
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
        let mut slot_fixed = [0u8; K_CRIB];
        for t in 0..K_CRIB {
            slot_fixed[t] = (CRIB_POS[t] % period) as u8;
        }
        SettingSpec { idx, use_kry, mode, sub_on_ct, period, shift_tbl, slot_fixed }
    }
}

#[derive(Clone)]
struct Witness {
    order_a: [usize; W1],
    order_b: [usize; W2],
    key_nums: Vec<u8>,
}

// Stack-only representation of cribs grouped by col_b (0..11)
struct ColBGroup {
    len: [u8; W2],
    t_idx: [[u8; 8]; W2],
    row_b: [[u8; 8]; W2],
}

#[inline(always)]
fn build_col_b_group(col_a_start: &[usize; W1]) -> ColBGroup {
    let mut g = ColBGroup {
        len: [0u8; W2],
        t_idx: [[0u8; 8]; W2],
        row_b: [[0u8; 8]; W2],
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
    }
    g
}

// Precompute exact valid_off_mask[col_b] over the 29 reachable offsets.
// Returns false immediately if ANY col_b has 0 valid offsets or ANY rank k has 0 valid columns.
#[inline(always)]
fn compute_valid_masks(
    spec: &SettingSpec,
    g: &ColBGroup,
    all_reach: u128,
    rank_masks: &[u128; W2],
    valid_off: &mut [u128; W2],
) -> bool {
    let p = spec.period;
    let mut union_mask = 0u128;
    for cb in 0..W2 {
        let cnt = g.len[cb] as usize;
        // Long columns (cb < 9, len 9) cannot start at offset 89 (89 + 9 > 97).
        let mut mask = if cb < 9 { all_reach & !(1u128 << 89) } else { all_reach };
        if cnt >= 2 {
            // Check every internal pair (a, b) with matching key slot
            for a in 0..cnt {
                let ta = g.t_idx[cb][a] as usize;
                let ra = g.row_b[cb][a] as usize;
                for b in (a + 1)..cnt {
                    let tb = g.t_idx[cb][b] as usize;
                    let rb = g.row_b[cb][b] as usize;
                    let same_slot = if spec.sub_on_ct {
                        (ra % p) == (rb % p)
                    } else {
                        spec.slot_fixed[ta] == spec.slot_fixed[tb]
                    };
                    if same_slot {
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
fn backtrack_b(
    spec: &SettingSpec,
    g: &ColBGroup,
    valid_off: &[u128; W2],
    k_rank: usize,
    offset: usize,
    used_mask: u16,
    order_a: &[usize; W1],
    order_b: &mut [usize; W2],
    key_val: &mut [i8; 12],
    nodes: &mut u64,
    witness: &mut Option<Witness>,
) -> bool {
    *nodes += 1;
    if k_rank == W2 {
        let mut key_nums = Vec::with_capacity(spec.period);
        for s in 0..spec.period {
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
    let p = spec.period;

    for cb in 0..W2 {
        if (used_mask & (1u16 << cb)) != 0 {
            continue;
        }
        if (valid_off[cb] & off_bit) == 0 {
            continue;
        }
        let cnt = g.len[cb] as usize;
        let mut changed_mask = 0u16;
        let mut ok = true;

        for idx in 0..cnt {
            let t = g.t_idx[cb][idx] as usize;
            let j = offset + (g.row_b[cb][idx] as usize);
            let slot = if spec.sub_on_ct { j % p } else { spec.slot_fixed[t] as usize };
            let s = spec.shift_tbl[t][j] as i8;
            let cur = key_val[slot];
            if cur == -1 {
                key_val[slot] = s;
                changed_mask |= 1u16 << slot;
            } else if cur != s {
                ok = false;
                break;
            }
        }

        if ok {
            order_b[k_rank] = cb;
            let found = backtrack_b(
                spec,
                g,
                valid_off,
                k_rank + 1,
                offset + L2[cb],
                used_mask | (1u16 << cb),
                order_a,
                order_b,
                key_val,
                nodes,
                witness,
            );
            let mut cm = changed_mask;
            while cm != 0 {
                let s = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                key_val[s] = -1;
            }
            if found {
                return true;
            }
        } else {
            let mut cm = changed_mask;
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
    shard_id: usize,
    a0: usize,
    a1: usize,
    nodes_per_setting: Vec<u64>,
    pruned_zero_node: Vec<u64>,
    witnesses: Vec<Option<Witness>>,
    elapsed_ms: u128,
}

fn run_shard(
    shard_id: usize,
    a0: usize,
    a1: usize,
    specs: &[SettingSpec],
    active_flags: &[AtomicBool],
    all_reach: u128,
    rank_masks: &[u128; W2],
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

    // Recursive enumeration of remaining 8! = 40,320 permutations of order_a[2..10]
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
        nodes_per_setting: &mut [u64],
        pruned_zero_node: &mut [u64],
        witnesses: &mut [Option<Witness>],
    ) {
        if k == W1 {
            let g = build_col_b_group(col_a_start);
            let mut valid_off = [0u128; W2];
            let mut order_b = [0usize; W2];
            let mut key_val = [-1i8; 12];
            for s in 0..specs.len() {
                if !local_active[s] {
                    continue;
                }
                if !compute_valid_masks(&specs[s], &g, all_reach, rank_masks, &mut valid_off) {
                    pruned_zero_node[s] += 1;
                    continue;
                }
                let mut w_opt: Option<Witness> = None;
                let found = backtrack_b(
                    &specs[s],
                    &g,
                    &valid_off,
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
        &mut nodes_per_setting,
        &mut pruned_zero_node,
        &mut witnesses,
    );

    ShardOutcome {
        shard_id,
        a0,
        a1,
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
    if args.len() < 2 {
        eprintln!("Usage: fast_inv1_p7_12 <validate|run> ...");
        std::process::exit(2);
    }
    let all_reach = build_all_reachable_mask();
    let rank_masks = build_rank_off_masks();

    if args[1] == "validate" {
        // fast_inv1_p7_12 validate <period> <use_kry:0|1> <mode:0|1> <sub_on_ct:0|1> <a0> <a1> <ct_std_csv> <pt_std_csv>
        let period: usize = args[2].parse().unwrap();
        let use_kry = args[3] == "1";
        let mode: u8 = args[4].parse().unwrap();
        let sub_on_ct = args[5] == "1";
        let a0: usize = args[6].parse().unwrap();
        let a1: usize = args[7].parse().unwrap();
        let ct_std = parse_csv_arr::<N>(&args[8]);
        let pt_std = parse_csv_arr::<K_CRIB>(&args[9]);

        let spec = SettingSpec::new(0, use_kry, mode, sub_on_ct, period, &ct_std, &pt_std);
        let active = vec![AtomicBool::new(true)];
        let out = run_shard(0, a0, a1, &[spec], &active, all_reach, &rank_masks);
        let st = if out.witnesses[0].is_some() { "SAT" } else { "UNSAT" };
        println!(
            "{{\"status\":\"{}\",\"a0\":{},\"a1\":{},\"nodes\":{},\"pruned_zero_node\":{},\"elapsed_ms\":{},\"witness\":{}}}",
            st, a0, a1, out.nodes_per_setting[0], out.pruned_zero_node[0], out.elapsed_ms, witness_to_json(&out.witnesses[0])
        );
        return;
    }

    if args[1] == "run" {
        // fast_inv1_p7_12 run <period> <threads:1|2> <time_limit_sec> <ckpt_jsonl_path> <ct_std_csv> <pt_std_csv> [skip_mask_8bit]
        let period: usize = args[2].parse().unwrap();
        let threads: usize = args[3].parse::<usize>().unwrap().min(2).max(1);
        let time_limit_ms: u128 = (args[4].parse::<f64>().unwrap() * 1000.0) as u128;
        let ckpt_path = &args[5];
        let ct_std = parse_csv_arr::<N>(&args[6]);
        let pt_std = parse_csv_arr::<K_CRIB>(&args[7]);
        let skip_mask: u8 = if args.len() >= 9 { args[8].parse().unwrap() } else { 0 };

        // 8 canonical settings for this period:
        // idx = (use_kry * 4) + (mode * 2) + sub_on_ct
        let mut specs = Vec::with_capacity(8);
        let mut active_flags = Vec::with_capacity(8);
        for use_kry in [false, true] {
            for mode in [0u8, 1u8] {
                for sub_on_ct in [false, true] {
                    let idx = (usize::from(use_kry) * 4) + (mode as usize * 2) + usize::from(sub_on_ct);
                    specs.push(SettingSpec::new(idx, use_kry, mode, sub_on_ct, period, &ct_std, &pt_std));
                    let enabled = (skip_mask & (1u8 << idx)) == 0;
                    active_flags.push(AtomicBool::new(enabled));
                }
            }
        }

        // Load already-completed shards from checkpoint JSONL (resumable!)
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
                        let out = run_shard(sid, a0, a1, &specs, &active_flags, all_reach, &rank_masks);

                        let wits_json: Vec<String> = out.witnesses.iter().map(witness_to_json).collect();
                        let line = format!(
                            "{{\"period\":{},\"shard\":{},\"a0\":{},\"a1\":{},\"elapsed_ms\":{},\"nodes\":{:?},\"pruned0\":{:?},\"witnesses\":[{}]}}\n",
                            period,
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

        let final_done = done_shards.len() + next_idx.load(Ordering::Relaxed).min(pending.len());
        let elapsed_ms = global_start.elapsed().as_millis();
        println!(
            "{{\"period\":{},\"threads\":{},\"shards_completed\":{},\"total_shards\":90,\"timed_out\":{},\"elapsed_ms\":{}}}",
            period,
            threads,
            final_done,
            stop_time.load(Ordering::Relaxed),
            elapsed_ms
        );
        return;
    }

    eprintln!("Unknown command: {}", args[1]);
    std::process::exit(2);
}
