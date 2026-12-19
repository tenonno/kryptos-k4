// Independent Exact Sentinel Solver for Double-Columnar + Arbitrary Periodic Shift
// Single-threaded (<= 1 core), zero external dependencies, strict SAT / UNSAT / UNKNOWN semantics.
//
// CLI interface:
//   sentinel_solver <w1> <w2> <period> <mode> <sub_on_ct:0|1> <invert:0|1>
//                   <time_limit_ms> <node_limit> <count_all:0|1>
//                   <ct_nums_csv> <crib_pos_csv> <crib_pt_nums_csv>
//
// Outputs a single JSON line to stdout.

use std::env;
use std::time::Instant;

struct Problem {
    n: usize,
    w1: usize,
    w2: usize,
    period: usize,
    mode: u8, // 0=vig, 1=beau, 2=var
    sub_on_ct: bool,
    invert: bool,
    ct: Vec<u8>,
    crib_pos: Vec<usize>,
    crib_pt: Vec<u8>,
    l1: Vec<usize>,
    l2: Vec<usize>,
    time_limit_ms: u128,
    node_limit: u64,
    count_all: bool,
}

struct State {
    start: Instant,
    nodes: u64,
    outer_states: u64,
    timed_out: bool,
    node_limited: bool,
    solutions: u64,
    witness: Option<(Vec<usize>, Vec<usize>, Vec<u8>)>,
}

#[inline(always)]
fn req_shift(p: u8, c: u8, mode: u8) -> u8 {
    match mode {
        0 => (c + 26 - p) % 26, // vig: c = (p + k) % 26 -> k = (c - p) % 26
        1 => (c + p) % 26,      // beau: c = (k - p) % 26 -> k = (c + p) % 26
        2 => (p + 26 - c) % 26, // var: c = (p - k) % 26 -> k = (p - c) % 26
        _ => unreachable!(),
    }
}

fn col_lengths(n: usize, w: usize) -> Vec<usize> {
    (0..w).map(|c| (n - 1 - c) / w + 1).collect()
}

// =========================================================================
// Case 1: invert == false (f[i] = a[b[i]])
// Lossless crib-contributing enumeration of order_b + CP backtracking on order_a
// =========================================================================

struct GapPlan {
    is_active: bool,
    rank: usize,
    gap_len: usize, // valid if !is_active
}

fn build_b_plan(prob: &Problem) -> Vec<GapPlan> {
    let w2 = prob.w2;
    let q = prob.n / w2;
    let r = prob.n % w2;
    // min_pref[k]: smallest possible sum of k column lengths
    // max_pref[k]: largest possible sum of k column lengths
    let mut min_pref = vec![0usize; w2 + 1];
    let mut max_pref = vec![0usize; w2 + 1];
    let short_cnt = w2 - r;
    for k in 1..=w2 {
        let min_long = k.saturating_sub(short_cnt);
        let max_long = k.min(r);
        min_pref[k] = k * q + min_long;
        max_pref[k] = k * q + max_long;
    }

    let mut active = vec![false; w2];
    for k in 0..w2 {
        for &pos in &prob.crib_pos {
            if pos >= min_pref[k] && pos < max_pref[k + 1] {
                active[k] = true;
                break;
            }
        }
    }

    let mut plan = Vec::new();
    let mut k = 0;
    while k < w2 {
        if active[k] {
            plan.push(GapPlan { is_active: true, rank: k, gap_len: 1 });
            k += 1;
        } else {
            let start_k = k;
            while k < w2 && !active[k] {
                k += 1;
            }
            plan.push(GapPlan { is_active: false, rank: start_k, gap_len: k - start_k });
        }
    }
    plan
}

fn reconstruct_order_b(
    prob: &Problem,
    plan: &[GapPlan],
    active_choices: &[usize],
    gap_dlong: &[usize],
) -> Vec<usize> {
    let w2 = prob.w2;
    let r = prob.n % w2;
    let mut used = vec![false; w2];
    for &c in active_choices {
        used[c] = true;
    }
    let mut unused_long: Vec<usize> = (0..r).filter(|&c| !used[c]).collect();
    let mut unused_short: Vec<usize> = (r..w2).filter(|&c| !used[c]).collect();

    let mut order_b = Vec::with_capacity(w2);
    let mut ai = 0;
    let mut gi = 0;
    for step in plan {
        if step.is_active {
            order_b.push(active_choices[ai]);
            ai += 1;
        } else {
            let dl = gap_dlong[gi];
            let ds = step.gap_len - dl;
            gi += 1;
            for _ in 0..dl {
                order_b.push(unused_long.pop().unwrap());
            }
            for _ in 0..ds {
                order_b.push(unused_short.pop().unwrap());
            }
        }
    }
    order_b
}

fn backtrack_order_a(
    prob: &Problem,
    st: &mut State,
    m_vals: &[usize],
    k_rank: usize,
    offset: usize,
    used_mask: u32,
    order_a: &mut Vec<usize>,
    key_val: &mut [i8],
    plan: &[GapPlan],
    active_choices: &[usize],
    gap_dlong: &[usize],
) -> bool {
    st.nodes += 1;
    if st.nodes >= prob.node_limit {
        st.node_limited = true;
        return true;
    }
    if (st.nodes & 65535) == 0 && st.start.elapsed().as_millis() >= prob.time_limit_ms {
        st.timed_out = true;
        return true;
    }

    if k_rank == prob.w1 {
        st.solutions += 1;
        if st.witness.is_none() {
            let ob = reconstruct_order_b(prob, plan, active_choices, gap_dlong);
            let key: Vec<u8> = key_val.iter().map(|&v| if v < 0 { 0 } else { v as u8 }).collect();
            st.witness = Some((order_a.clone(), ob, key));
        }
        return !prob.count_all;
    }

    let mut assigned_slots = [0usize; 32];
    for col_a in 0..prob.w1 {
        if (used_mask & (1u32 << col_a)) != 0 {
            continue;
        }
        let len = prob.l1[col_a];
        let end = offset + len;
        let mut n_assigned = 0usize;
        let mut ok = true;

        for t in 0..m_vals.len() {
            let m = m_vals[t];
            if m >= offset && m < end {
                let j = col_a + (m - offset) * prob.w1;
                let slot = if prob.sub_on_ct { j % prob.period } else { prob.crib_pos[t] % prob.period };
                let s = req_shift(prob.crib_pt[t], prob.ct[j], prob.mode) as i8;
                let cur = key_val[slot];
                if cur == -1 {
                    key_val[slot] = s;
                    assigned_slots[n_assigned] = slot;
                    n_assigned += 1;
                } else if cur != s {
                    ok = false;
                    break;
                }
            }
        }

        if ok {
            order_a.push(col_a);
            let stop = backtrack_order_a(
                prob,
                st,
                m_vals,
                k_rank + 1,
                end,
                used_mask | (1u32 << col_a),
                order_a,
                key_val,
                plan,
                active_choices,
                gap_dlong,
            );
            order_a.pop();
            for u in 0..n_assigned {
                key_val[assigned_slots[u]] = -1;
            }
            if stop {
                return true;
            }
        } else {
            for u in 0..n_assigned {
                key_val[assigned_slots[u]] = -1;
            }
        }
    }
    false
}

fn enum_order_b_plan(
    prob: &Problem,
    st: &mut State,
    plan: &[GapPlan],
    step_idx: usize,
    offset: usize,
    used_mask: u32,
    rem_long: usize,
    rem_short: usize,
    m_vals: &mut Vec<usize>,
    active_choices: &mut Vec<usize>,
    gap_dlong: &mut Vec<usize>,
) -> bool {
    if st.timed_out || st.node_limited {
        return true;
    }
    if step_idx == plan.len() {
        st.outer_states += 1;
        if (st.outer_states & 255) == 0 && st.start.elapsed().as_millis() >= prob.time_limit_ms {
            st.timed_out = true;
            return true;
        }
        let mut order_a = Vec::with_capacity(prob.w1);
        let mut key_val = vec![-1i8; prob.period];
        return backtrack_order_a(
            prob,
            st,
            m_vals,
            0,
            0,
            0,
            &mut order_a,
            &mut key_val,
            plan,
            active_choices,
            gap_dlong,
        );
    }

    let step = &plan[step_idx];
    let q = prob.n / prob.w2;
    let r = prob.n % prob.w2;

    if step.is_active {
        for col_b in 0..prob.w2 {
            if (used_mask & (1u32 << col_b)) != 0 {
                continue;
            }
            let is_long = col_b < r;
            if is_long && rem_long == 0 {
                continue;
            }
            if !is_long && rem_short == 0 {
                continue;
            }
            let len = prob.l2[col_b];
            let end = offset + len;
            for t in 0..prob.crib_pos.len() {
                let pos = prob.crib_pos[t];
                if pos >= offset && pos < end {
                    m_vals[t] = col_b + (pos - offset) * prob.w2;
                }
            }
            active_choices.push(col_b);
            let stop = enum_order_b_plan(
                prob,
                st,
                plan,
                step_idx + 1,
                end,
                used_mask | (1u32 << col_b),
                if is_long { rem_long - 1 } else { rem_long },
                if is_long { rem_short } else { rem_short - 1 },
                m_vals,
                active_choices,
                gap_dlong,
            );
            active_choices.pop();
            if stop {
                return true;
            }
        }
    } else {
        let g = step.gap_len;
        let min_dl = g.saturating_sub(rem_short);
        let max_dl = g.min(rem_long);
        for dl in min_dl..=max_dl {
            let ds = g - dl;
            let new_off = offset + g * q + dl;
            gap_dlong.push(dl);
            let stop = enum_order_b_plan(
                prob,
                st,
                plan,
                step_idx + 1,
                new_off,
                used_mask,
                rem_long - dl,
                rem_short - ds,
                m_vals,
                active_choices,
                gap_dlong,
            );
            gap_dlong.pop();
            if stop {
                return true;
            }
        }
    }
    false
}

// =========================================================================
// Case 2: invert == true (f[i] = b_inv[a_inv[i]])
// Enumerate order_a (w1!) + exact CP backtracking on order_b
// =========================================================================

fn backtrack_order_b_inv(
    prob: &Problem,
    st: &mut State,
    by_col_b: &[Vec<(usize, usize)>], // col_b -> list of (t, row_b = m[t]/w2)
    k_rank: usize,
    offset: usize,
    used_mask: u32,
    order_a: &[usize],
    order_b: &mut Vec<usize>,
    key_val: &mut [i8],
) -> bool {
    st.nodes += 1;
    if st.nodes >= prob.node_limit {
        st.node_limited = true;
        return true;
    }
    if (st.nodes & 65535) == 0 && st.start.elapsed().as_millis() >= prob.time_limit_ms {
        st.timed_out = true;
        return true;
    }

    if k_rank == prob.w2 {
        st.solutions += 1;
        if st.witness.is_none() {
            let key: Vec<u8> = key_val.iter().map(|&v| if v < 0 { 0 } else { v as u8 }).collect();
            st.witness = Some((order_a.to_vec(), order_b.clone(), key));
        }
        return !prob.count_all;
    }

    let mut assigned_slots = [0usize; 32];
    for col_b in 0..prob.w2 {
        if (used_mask & (1u32 << col_b)) != 0 {
            continue;
        }
        let mut n_assigned = 0usize;
        let mut ok = true;

        for &(t, row_b) in &by_col_b[col_b] {
            let j = offset + row_b;
            let slot = if prob.sub_on_ct { j % prob.period } else { prob.crib_pos[t] % prob.period };
            let s = req_shift(prob.crib_pt[t], prob.ct[j], prob.mode) as i8;
            let cur = key_val[slot];
            if cur == -1 {
                key_val[slot] = s;
                assigned_slots[n_assigned] = slot;
                n_assigned += 1;
            } else if cur != s {
                ok = false;
                break;
            }
        }

        if ok {
            order_b.push(col_b);
            let stop = backtrack_order_b_inv(
                prob,
                st,
                by_col_b,
                k_rank + 1,
                offset + prob.l2[col_b],
                used_mask | (1u32 << col_b),
                order_a,
                order_b,
                key_val,
            );
            order_b.pop();
            for u in 0..n_assigned {
                key_val[assigned_slots[u]] = -1;
            }
            if stop {
                return true;
            }
        } else {
            for u in 0..n_assigned {
                key_val[assigned_slots[u]] = -1;
            }
        }
    }
    false
}

fn enum_order_a_for_inv(
    prob: &Problem,
    st: &mut State,
    k_rank: usize,
    offset: usize,
    used_mask: u32,
    col_a_start: &mut [usize],
    order_a: &mut Vec<usize>,
) -> bool {
    if st.timed_out || st.node_limited {
        return true;
    }
    if k_rank == prob.w1 {
        st.outer_states += 1;
        if (st.outer_states & 255) == 0 && st.start.elapsed().as_millis() >= prob.time_limit_ms {
            st.timed_out = true;
            return true;
        }
        let mut by_col_b: Vec<Vec<(usize, usize)>> = vec![Vec::new(); prob.w2];
        for t in 0..prob.crib_pos.len() {
            let pos = prob.crib_pos[t];
            let m = col_a_start[pos % prob.w1] + (pos / prob.w1);
            by_col_b[m % prob.w2].push((t, m / prob.w2));
        }
        let mut order_b = Vec::with_capacity(prob.w2);
        let mut key_val = vec![-1i8; prob.period];
        return backtrack_order_b_inv(
            prob,
            st,
            &by_col_b,
            0,
            0,
            0,
            order_a,
            &mut order_b,
            &mut key_val,
        );
    }

    for col_a in 0..prob.w1 {
        if (used_mask & (1u32 << col_a)) != 0 {
            continue;
        }
        col_a_start[col_a] = offset;
        order_a.push(col_a);
        let stop = enum_order_a_for_inv(
            prob,
            st,
            k_rank + 1,
            offset + prob.l1[col_a],
            used_mask | (1u32 << col_a),
            col_a_start,
            order_a,
        );
        order_a.pop();
        if stop {
            return true;
        }
    }
    false
}

fn parse_csv_usize(s: &str) -> Vec<usize> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<usize>().unwrap()).collect()
}

fn parse_csv_u8(s: &str) -> Vec<u8> {
    s.split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<u8>().unwrap()).collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 13 {
        eprintln!("Usage: sentinel_solver w1 w2 period mode sub_on_ct invert time_limit_ms node_limit count_all ct_csv crib_pos_csv crib_pt_csv");
        std::process::exit(2);
    }
    let w1: usize = args[1].parse().unwrap();
    let w2: usize = args[2].parse().unwrap();
    let period: usize = args[3].parse().unwrap();
    let mode: u8 = args[4].parse().unwrap();
    let sub_on_ct: bool = args[5] == "1";
    let invert: bool = args[6] == "1";
    let time_limit_ms: u128 = args[7].parse().unwrap();
    let node_limit: u64 = args[8].parse().unwrap();
    let count_all: bool = args[9] == "1";
    let ct = parse_csv_u8(&args[10]);
    let crib_pos = parse_csv_usize(&args[11]);
    let crib_pt = parse_csv_u8(&args[12]);

    let n = ct.len();
    let prob = Problem {
        n,
        w1,
        w2,
        period,
        mode,
        sub_on_ct,
        invert,
        ct,
        crib_pos,
        crib_pt,
        l1: col_lengths(n, w1),
        l2: col_lengths(n, w2),
        time_limit_ms,
        node_limit,
        count_all,
    };

    let mut st = State {
        start: Instant::now(),
        nodes: 0,
        outer_states: 0,
        timed_out: false,
        node_limited: false,
        solutions: 0,
        witness: None,
    };

    if !prob.invert {
        let plan = build_b_plan(&prob);
        let r = prob.n % prob.w2;
        let mut m_vals = vec![0usize; prob.crib_pos.len()];
        let mut active_choices = Vec::new();
        let mut gap_dlong = Vec::new();
        enum_order_b_plan(
            &prob,
            &mut st,
            &plan,
            0,
            0,
            0,
            r,
            prob.w2 - r,
            &mut m_vals,
            &mut active_choices,
            &mut gap_dlong,
        );
    } else {
        let mut col_a_start = vec![0usize; prob.w1];
        let mut order_a = Vec::with_capacity(prob.w1);
        enum_order_a_for_inv(&prob, &mut st, 0, 0, 0, &mut col_a_start, &mut order_a);
    }

    let elapsed_ms = st.start.elapsed().as_millis();
    let status = if st.solutions > 0 {
        "SAT"
    } else if st.timed_out || st.node_limited {
        "UNKNOWN"
    } else {
        "UNSAT"
    };
    let stop_reason = if st.solutions > 0 && !prob.count_all {
        "witness_found"
    } else if st.timed_out {
        "time_limit"
    } else if st.node_limited {
        "node_limit"
    } else {
        "exhausted"
    };

    let witness_json = match &st.witness {
        Some((oa, ob, key)) => format!(
            "{{\"order_a\":{:?},\"order_b\":{:?},\"key_nums\":{:?}}}",
            oa, ob, key
        ),
        None => "null".to_string(),
    };

    println!(
        "{{\"status\":\"{}\",\"stop_reason\":\"{}\",\"solutions\":{},\"outer_states\":{},\"nodes\":{},\"elapsed_ms\":{},\"witness\":{}}}",
        status, stop_reason, st.solutions, st.outer_states, st.nodes, elapsed_ms, witness_json
    );
}
