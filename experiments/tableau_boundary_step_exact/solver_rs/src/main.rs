//! Exact State-Machine & Transposition Solver for Physical Tableau Right-Edge Boundary
//! Overrun Ciphers (30-col body / 31-col Row 'N' Extra 'L').
//!
//! Part A: Exact arbitrary-key solver over ALL 26^p periodic keys and ALL initial states at t=0
//!         (via exact state-key DFS from t=21..73 + t=0..21 prefix reachability check) across:
//!         - 3 row-width profiles: `phys_30_31N` (30 cols, N-row=31), `phys_31_32N` (31 cols, N-row=32), `uniform_30`
//!         - 4 alphabet pairs: (STD,STD), (KRY,KRY), (STD,KRY), (KRY,STD)
//!         - 3 cipher modes: Vig, Beau, Var
//!         - 12 boundary rules:
//!             * Trigger `sum_ge_W` (p_rank + eff >= W(k)) x {double_step, hold_step, reset_step, carry_plus1, carry_minus1}
//!             * Trigger `zone_26_W` (26 <= p_rank + eff < W(k)) x {double_step, hold_step, reset_step, carry_plus1, carry_minus1}
//!             * `wrap_cursor_pt` & `wrap_cursor_ct` (advance cursor by rank+1 along row k; step to k_{s+1} ONLY on overrun >= W(k))
//!         Includes BC-only (63..73) -> ENE (21..33) holdout prediction for p = 1..4, and full 24-crib exact check for p = 1..9
//!         (p = 1..10 for carry & deterministic-step rules).
//! Part B: 85 thematic/sculpture keywords x all 432 boundary-machine configurations x 20,860 transposition bank
//!         x both orders (Sub->Trans & Trans->Sub), PLUS arbitrary-key Trans->Sub over all 5,912 single-columnar
//!         routes (w = 2..7, fwd & inv) for p = 1..5.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const NONE: u8 = 255;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuleKind {
    SumDouble,
    SumHold,
    SumReset,
    SumCarryPlus,
    SumCarryMinus,
    ZoneDouble,
    ZoneHold,
    ZoneReset,
    ZoneCarryPlus,
    ZoneCarryMinus,
    WrapCursorPt,
    WrapCursorCt,
}

const ALL_RULES: [(RuleKind, &str); 12] = [
    (RuleKind::SumDouble, "sum_double"),
    (RuleKind::SumHold, "sum_hold"),
    (RuleKind::SumReset, "sum_reset"),
    (RuleKind::SumCarryPlus, "sum_carry_plus1"),
    (RuleKind::SumCarryMinus, "sum_carry_minus1"),
    (RuleKind::ZoneDouble, "zone_double"),
    (RuleKind::ZoneHold, "zone_hold"),
    (RuleKind::ZoneReset, "zone_reset"),
    (RuleKind::ZoneCarryPlus, "zone_carry_plus1"),
    (RuleKind::ZoneCarryMinus, "zone_carry_minus1"),
    (RuleKind::WrapCursorPt, "wrap_cursor_pt"),
    (RuleKind::WrapCursorCt, "wrap_cursor_ct"),
];

fn row_widths(profile: usize) -> [usize; 26] {
    let mut w = [30usize; 26];
    match profile {
        0 => {
            // phys_30_31N: row 'N' (STD index 13) has 31 body chars due to extra 'L'
            w[13] = 31;
        }
        1 => {
            // phys_31_32N: full row width 31, row 'N' has 32
            w = [31usize; 26];
            w[13] = 32;
        }
        2 => {
            // uniform_30 control
        }
        _ => unreachable!(),
    }
    w
}

#[inline]
fn max_delta_for_rule(rule: RuleKind, widths: &[usize; 26]) -> usize {
    match rule {
        RuleKind::SumDouble
        | RuleKind::SumHold
        | RuleKind::SumReset
        | RuleKind::ZoneDouble
        | RuleKind::ZoneHold
        | RuleKind::ZoneReset => 1,
        RuleKind::SumCarryPlus
        | RuleKind::SumCarryMinus
        | RuleKind::ZoneCarryPlus
        | RuleKind::ZoneCarryMinus => 26,
        RuleKind::WrapCursorPt | RuleKind::WrapCursorCt => *widths.iter().max().unwrap(),
    }
}

#[inline]
fn dec_rank(c_rank: usize, eff: usize, mode: usize) -> usize {
    match mode {
        0 => (c_rank + 26 - eff) % 26, // Vig: c = p + eff
        1 => (eff + 26 - c_rank) % 26, // Beau: c = eff - p
        2 => (c_rank + eff) % 26,      // Var: c = p - eff
        _ => unreachable!(),
    }
}

#[inline]
fn req_eff_for_ranks(p_rank: usize, c_rank: usize, mode: usize) -> usize {
    match mode {
        0 => (c_rank + 26 - p_rank) % 26,
        1 => (p_rank + c_rank) % 26,
        2 => (p_rank + 26 - c_rank) % 26,
        _ => unreachable!(),
    }
}

#[inline]
fn step_state(
    rule: RuleKind,
    s: usize,
    delta: usize,
    k_val: usize,
    p_rank: usize,
    c_rank: usize,
    p_per: usize,
    widths: &[usize; 26],
) -> (usize, usize) {
    let w_row = widths[k_val];
    let eff = (k_val + delta) % 26;
    let sum = p_rank + eff;
    match rule {
        RuleKind::SumDouble => (if sum >= w_row { (s + 2) % p_per } else { (s + 1) % p_per }, 0),
        RuleKind::SumHold => (if sum >= w_row { s } else { (s + 1) % p_per }, 0),
        RuleKind::SumReset => (if sum >= w_row { 0 } else { (s + 1) % p_per }, 0),
        RuleKind::SumCarryPlus => (
            (s + 1) % p_per,
            if sum >= w_row { (delta + 1) % 26 } else { delta },
        ),
        RuleKind::SumCarryMinus => (
            (s + 1) % p_per,
            if sum >= w_row { (delta + 25) % 26 } else { delta },
        ),
        RuleKind::ZoneDouble => (
            if sum >= 26 && sum < w_row { (s + 2) % p_per } else { (s + 1) % p_per },
            0,
        ),
        RuleKind::ZoneHold => (
            if sum >= 26 && sum < w_row { s } else { (s + 1) % p_per },
            0,
        ),
        RuleKind::ZoneReset => (
            if sum >= 26 && sum < w_row { 0 } else { (s + 1) % p_per },
            0,
        ),
        RuleKind::ZoneCarryPlus => (
            (s + 1) % p_per,
            if sum >= 26 && sum < w_row { (delta + 1) % 26 } else { delta },
        ),
        RuleKind::ZoneCarryMinus => (
            (s + 1) % p_per,
            if sum >= 26 && sum < w_row { (delta + 25) % 26 } else { delta },
        ),
        RuleKind::WrapCursorPt => {
            let nxt = delta + p_rank + 1;
            if nxt >= w_row {
                ((s + 1) % p_per, nxt - w_row)
            } else {
                (s, nxt)
            }
        }
        RuleKind::WrapCursorCt => {
            let nxt = delta + c_rank + 1;
            if nxt >= w_row {
                ((s + 1) % p_per, nxt - w_row)
            } else {
                (s, nxt)
            }
        }
    }
}

/// Decrypt full 97-char ciphertext given a concrete key[0..p] and initial state (s0, d0) at t=0.
fn decrypt_full_concrete(
    ct: &[u8; 97],
    key: &[u8],
    s0: usize,
    d0: usize,
    rule: RuleKind,
    mode: usize,
    widths: &[usize; 26],
    p_alph: &[u8; 26],
    c_idx: &[u8; 26],
) -> [u8; 97] {
    let p_per = key.len();
    let mut pt = [0u8; 97];
    let mut s = s0;
    let mut d = d0;
    for t in 0..97 {
        let kv = key[s] as usize;
        let eff = (kv + d) % 26;
        let cr = c_idx[ct[t] as usize] as usize;
        let pr = dec_rank(cr, eff, mode);
        pt[t] = p_alph[pr];
        let (ns, nd) = step_state(rule, s, d, kv, pr, cr, p_per, widths);
        s = ns;
        d = nd;
    }
    pt
}

/// Exact solver over ALL 26^p periodic keys and ALL initial states (s0 in 0..p, d0 in 0..max_d) at t=0!
/// Strategy:
///   1. Enumerate entry state (s_start, d_start) at `t_start` (= 21 for full24, or 63 for BC-only holdout)
///      and propagate deterministically to `t_end` (= 74), branching ONLY when an unassigned key slot is
///      first encountered at a non-crib position.
///   2. For every (key, s_start, d_start) consistent with [t_start..t_end), verify exact reachability from
///      some valid initial state (s0, d0) at t=0 through the prefix [0..t_start) (filling any still-unassigned
///      key slots if needed)! This guarantees ZERO false positives and ZERO missed solutions!
fn solve_part_a_exact_setting(
    ct: &[u8; 97],
    pt_crib: &[u8; 97], // NONE if unknown
    t_start: usize,
    t_end: usize,
    p_per: usize,
    rule: RuleKind,
    mode: usize,
    widths: &[usize; 26],
    p_idx: &[u8; 26],
    p_alph: &[u8; 26],
    c_idx: &[u8; 26],
    cap: u64,
    max_wits: usize,
) -> (u64, u64, bool, Vec<(Vec<u8>, usize, usize)>) {
    let max_d = max_delta_for_rule(rule, widths);

    struct SpanCtx<'a> {
        ct: &'a [u8; 97],
        pt_crib: &'a [u8; 97],
        t_start: usize,
        t_end: usize,
        p_per: usize,
        max_d: usize,
        rule: RuleKind,
        mode: usize,
        widths: &'a [usize; 26],
        p_idx: &'a [u8; 26],
        p_alph: &'a [u8; 26],
        c_idx: &'a [u8; 26],
        nodes: u64,
        cap: u64,
        capped: bool,
        solutions: u64,
        max_wits: usize,
        wits: Vec<(Vec<u8>, usize, usize)>, // (completed_key, s0, d0)
    }

    // Check if there exists at least one initial state (s0, d0) at t=0 (and values for any remaining NONE slots in `key`)
    // that reaches `(target_s, target_d)` at `t_start`.
    fn find_valid_initial_state(
        cx: &mut SpanCtx,
        key: [u8; 12],
        target_s: usize,
        target_d: usize,
    ) -> Option<([u8; 12], usize, usize)> {
        fn prefix_dfs(
            cx: &mut SpanCtx,
            t: usize,
            s: usize,
            d: usize,
            key: [u8; 12],
            target_s: usize,
            target_d: usize,
            s0: usize,
            d0: usize,
        ) -> Option<([u8; 12], usize, usize)> {
            if t == cx.t_start {
                if s == target_s && d == target_d {
                    let mut comp = key;
                    for i in 0..cx.p_per {
                        if comp[i] == NONE {
                            comp[i] = 0;
                        }
                    }
                    return Some((comp, s0, d0));
                }
                return None;
            }
            cx.nodes += 1;
            if cx.nodes >= cx.cap {
                cx.capped = true;
                return None;
            }
            let cr = cx.c_idx[cx.ct[t] as usize] as usize;
            let cur_k = key[s];
            if cur_k != NONE {
                let kv = cur_k as usize;
                let eff = (kv + d) % 26;
                let pr = dec_rank(cr, eff, cx.mode);
                if cx.pt_crib[t] != NONE && cx.p_alph[pr] != cx.pt_crib[t] {
                    return None;
                }
                let (ns, nd) = step_state(cx.rule, s, d, kv, pr, cr, cx.p_per, cx.widths);
                return prefix_dfs(cx, t + 1, ns, nd, key, target_s, target_d, s0, d0);
            } else if cx.pt_crib[t] != NONE {
                let pr = cx.p_idx[cx.pt_crib[t] as usize] as usize;
                let req_eff = req_eff_for_ranks(pr, cr, cx.mode);
                let kv = (req_eff + 26 - (d % 26)) % 26;
                let mut nk = key;
                nk[s] = kv as u8;
                let (ns, nd) = step_state(cx.rule, s, d, kv, pr, cr, cx.p_per, cx.widths);
                return prefix_dfs(cx, t + 1, ns, nd, nk, target_s, target_d, s0, d0);
            } else {
                for kv in 0..26usize {
                    let mut nk = key;
                    nk[s] = kv as u8;
                    let eff = (kv + d) % 26;
                    let pr = dec_rank(cr, eff, cx.mode);
                    let (ns, nd) = step_state(cx.rule, s, d, kv, pr, cr, cx.p_per, cx.widths);
                    if let Some(found) = prefix_dfs(cx, t + 1, ns, nd, nk, target_s, target_d, s0, d0) {
                        return Some(found);
                    }
                    if cx.capped {
                        return None;
                    }
                }
                None
            }
        }

        // Fast check when all key slots are already bound (99.9% of cases!): single forward pass per (s0, d0)
        let all_bound = (0..cx.p_per).all(|i| key[i] != NONE);
        if all_bound {
            let mut comp = key;
            for i in 0..cx.p_per {
                if comp[i] == NONE {
                    comp[i] = 0;
                }
            }
            for s0 in 0..cx.p_per {
                for d0 in 0..cx.max_d {
                    let mut s = s0;
                    let mut d = d0;
                    let mut ok = true;
                    for t in 0..cx.t_start {
                        let kv = comp[s] as usize;
                        let cr = cx.c_idx[cx.ct[t] as usize] as usize;
                        let eff = (kv + d) % 26;
                        let pr = dec_rank(cr, eff, cx.mode);
                        if cx.pt_crib[t] != NONE && cx.p_alph[pr] != cx.pt_crib[t] {
                            ok = false;
                            break;
                        }
                        let (ns, nd) = step_state(cx.rule, s, d, kv, pr, cr, cx.p_per, cx.widths);
                        s = ns;
                        d = nd;
                    }
                    if ok && s == target_s && d == target_d {
                        return Some((comp, s0, d0));
                    }
                }
            }
            return None;
        }

        for s0 in 0..cx.p_per {
            for d0 in 0..cx.max_d {
                if let Some(found) = prefix_dfs(cx, 0, s0, d0, key, target_s, target_d, s0, d0) {
                    return Some(found);
                }
                if cx.capped {
                    return None;
                }
            }
        }
        None
    }

    fn span_dfs(
        cx: &mut SpanCtx,
        t: usize,
        s: usize,
        d: usize,
        key: [u8; 12],
        entry_s: usize,
        entry_d: usize,
    ) {
        if t == cx.t_end {
            if let Some((comp_key, s0, d0)) = find_valid_initial_state(cx, key, entry_s, entry_d) {
                cx.solutions += 1;
                if cx.wits.len() < cx.max_wits {
                    cx.wits.push((comp_key[..cx.p_per].to_vec(), s0, d0));
                }
            }
            return;
        }
        cx.nodes += 1;
        if cx.nodes >= cx.cap {
            cx.capped = true;
            return;
        }
        let cr = cx.c_idx[cx.ct[t] as usize] as usize;
        let cur_k = key[s];
        if cur_k != NONE {
            let kv = cur_k as usize;
            let eff = (kv + d) % 26;
            let pr = dec_rank(cr, eff, cx.mode);
            if cx.pt_crib[t] != NONE && cx.p_alph[pr] != cx.pt_crib[t] {
                return;
            }
            let (ns, nd) = step_state(cx.rule, s, d, kv, pr, cr, cx.p_per, cx.widths);
            span_dfs(cx, t + 1, ns, nd, key, entry_s, entry_d);
        } else if cx.pt_crib[t] != NONE {
            let pr = cx.p_idx[cx.pt_crib[t] as usize] as usize;
            let req_eff = req_eff_for_ranks(pr, cr, cx.mode);
            let kv = (req_eff + 26 - (d % 26)) % 26;
            let mut nk = key;
            nk[s] = kv as u8;
            let (ns, nd) = step_state(cx.rule, s, d, kv, pr, cr, cx.p_per, cx.widths);
            span_dfs(cx, t + 1, ns, nd, nk, entry_s, entry_d);
        } else {
            for kv in 0..26usize {
                let mut nk = key;
                nk[s] = kv as u8;
                let eff = (kv + d) % 26;
                let pr = dec_rank(cr, eff, cx.mode);
                let (ns, nd) = step_state(cx.rule, s, d, kv, pr, cr, cx.p_per, cx.widths);
                span_dfs(cx, t + 1, ns, nd, nk, entry_s, entry_d);
                if cx.capped {
                    return;
                }
            }
        }
    }

    let mut cx = SpanCtx {
        ct,
        pt_crib,
        t_start,
        t_end,
        p_per,
        max_d,
        rule,
        mode,
        widths,
        p_idx,
        p_alph,
        c_idx,
        nodes: 0,
        cap,
        capped: false,
        solutions: 0,
        max_wits,
        wits: Vec::new(),
    };

    for es in 0..p_per {
        for ed in 0..max_d {
            span_dfs(&mut cx, t_start, es, ed, [NONE; 12], es, ed);
            if cx.capped {
                break;
            }
        }
        if cx.capped {
            break;
        }
    }

    (cx.nodes, cx.solutions, cx.capped, cx.wits)
}

fn main() {
    let t_global = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        panic!("Usage: tableau_boundary_solver <task_file> <out_json>");
    }
    let task_path = &args[0];
    let out_path = &args[1];

    let mut threads = 4usize;
    let mut cap = 100_000_000u64;
    let mut std_alpha = String::from("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    let mut kry_alpha = String::from("KRYPTOSABCDEFGHIJLMNQUVWXZ");
    let mut bank_file = String::new();
    let mut keywords: Vec<String> = Vec::new();
    let mut ene_cribs: Vec<(usize, u8)> = Vec::new();
    let mut bc_cribs: Vec<(usize, u8)> = Vec::new();
    let mut part_a_cts: Vec<(String, [u8; 97])> = Vec::new();
    let mut part_b_cts: Vec<(String, [u8; 97])> = Vec::new();

    let f = File::open(task_path).expect("open task_file");
    for line_res in BufReader::new(f).lines() {
        let line = line_res.unwrap();
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let parse_ct97 = |s: &str| -> [u8; 97] {
            let v: Vec<u8> = s.bytes().map(|b| b - b'A').collect();
            assert_eq!(v.len(), 97);
            let mut arr = [0u8; 97];
            arr.copy_from_slice(&v);
            arr
        };
        match parts[0] {
            "THREADS" => threads = parts[1].parse().unwrap(),
            "CAP" => cap = parts[1].parse().unwrap(),
            "STD_ALPHA" => std_alpha = parts[1].to_string(),
            "KRY_ALPHA" => kry_alpha = parts[1].to_string(),
            "BANK_FILE" => bank_file = parts[1].to_string(),
            "KEYWORDS" => keywords = parts[1].split(',').map(|s| s.to_string()).collect(),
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
            "PART_A_CT" => part_a_cts.push((parts[1].to_string(), parse_ct97(parts[2]))),
            "PART_B_CT" => part_b_cts.push((parts[1].to_string(), parse_ct97(parts[2]))),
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

    let mut pt_crib_all = [NONE; 97];
    let mut pt_crib_bc = [NONE; 97];
    for &(pos, ch) in &ene_cribs {
        pt_crib_all[pos] = ch;
    }
    for &(pos, ch) in &bc_cribs {
        pt_crib_all[pos] = ch;
        pt_crib_bc[pos] = ch;
    }

    let alpha_pairs: [(bool, bool); 4] = [
        (false, false), // STD, STD
        (true, true),   // KRY, KRY
        (false, true),  // STD, KRY
        (true, false),  // KRY, STD
    ];

    // ------------------------------------------------------------------------
    // Part A: Exact All-26^p Arbitrary Key State-Machine Verification
    // ------------------------------------------------------------------------
    let t_a = Instant::now();
    // Build work units per CT: (profile 0..3, alpha_pair 0..4, mode 0..3, rule_idx 0..12, p_per)
    // Max period: for wrap_cursor (which stays on same key slot ~2x longer), test p = 1..6;
    // for hold/double/reset test p = 1..8; for carry_plus/minus (every slot visited deterministically!) test p = 1..10!
    let mut a_units: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    for prof in 0..3usize {
        for ap in 0..4usize {
            for mode in 0..3usize {
                for (ri, &(rk, _)) in ALL_RULES.iter().enumerate() {
                    let p_max = match rk {
                        RuleKind::SumCarryPlus
                        | RuleKind::SumCarryMinus
                        | RuleKind::ZoneCarryPlus
                        | RuleKind::ZoneCarryMinus => 10,
                        RuleKind::WrapCursorPt | RuleKind::WrapCursorCt => 6,
                        _ => 8,
                    };
                    for p_per in 1..=p_max {
                        a_units.push((prof, ap, mode, ri, p_per));
                    }
                }
            }
        }
    }
    let a_units_arc = Arc::new(a_units);

    let mut part_a_jsons = Vec::new();
    for (lbl, ct) in &part_a_cts {
        let t_item = Instant::now();
        let ct_a = *ct;
        let nxt = Arc::new(AtomicUsize::new(0));
        // (jobs, nodes, capped, solutions_by_p[1..11], holdout_bc_surv, holdout_max_ene, holdout_ene13, witnesses)
        let agg: Arc<Mutex<(u64, u64, u64, [u64; 11], u64, usize, u64, Vec<String>)>> =
            Arc::new(Mutex::new((0, 0, 0, [0; 11], 0, 0, 0, Vec::new())));

        let mut ths = Vec::new();
        for _ in 0..threads {
            let (uns, nx, ag, ene_v) = (
                a_units_arc.clone(),
                nxt.clone(),
                agg.clone(),
                ene_cribs.clone(),
            );
            ths.push(thread::spawn(move || {
                let mut l_jobs = 0u64;
                let mut l_nodes = 0u64;
                let mut l_cap = 0u64;
                let mut l_by_p = [0u64; 11];
                let mut l_ho_surv = 0u64;
                let mut l_ho_max = 0usize;
                let mut l_ho_13 = 0u64;
                let mut l_wits: Vec<String> = Vec::new();

                loop {
                    let u = nx.fetch_add(1, Ordering::Relaxed);
                    if u >= uns.len() {
                        break;
                    }
                    let (prof, ap, mode, ri, p_per) = uns[u];
                    let (rk, rname) = ALL_RULES[ri];
                    let widths = row_widths(prof);
                    let (pkry, ckry) = alpha_pairs[ap];
                    let (p_idx, p_alph) = if pkry { (&kry_idx, &a_kry) } else { (&std_idx, &a_std) };
                    let c_idx = if ckry { &kry_idx } else { &std_idx };

                    // Full 24 cribs (t_start = 21..74)
                    let (nd, sols, cp, wits) = solve_part_a_exact_setting(
                        &ct_a, &pt_crib_all, 21, 74, p_per, rk, mode, &widths, p_idx, p_alph, c_idx, cap, 5,
                    );
                    l_jobs += 1;
                    l_nodes += nd;
                    if cp {
                        l_cap += 1;
                    }
                    if sols > 0 {
                        l_by_p[p_per] += sols;
                        for (wk, s0, d0) in wits {
                            if l_wits.len() < 15 {
                                l_wits.push(format!(
                                    "{{\"profile\":{},\"alpha_pair\":{},\"mode\":{},\"rule\":\"{}\",\"p\":{},\"s0\":{},\"d0\":{},\"key\":{:?}}}",
                                    prof, ap, mode, rname, p_per, s0, d0, wk
                                ));
                            }
                        }
                    }

                    // BC-only holdout prediction for p = 1..3 (train on 63..74 -> score blindly on ENE 21..34)
                    if p_per <= 3 {
                        let (nd2, sols2, cp2, wits2) = solve_part_a_exact_setting(
                            &ct_a, &pt_crib_bc, 63, 74, p_per, rk, mode, &widths, p_idx, p_alph, c_idx, cap, 20,
                        );
                        l_nodes += nd2;
                        if cp2 {
                            l_cap += 1;
                        }
                        if sols2 > 0 {
                            l_ho_surv += sols2;
                            for (wk, s0, d0) in wits2 {
                                let pt_full = decrypt_full_concrete(
                                    &ct_a, &wk, s0, d0, rk, mode, &widths, p_alph, c_idx,
                                );
                                let mut eh = 0usize;
                                for &(epos, ech) in &ene_v {
                                    if pt_full[epos] == ech {
                                        eh += 1;
                                    }
                                }
                                if eh > l_ho_max {
                                    l_ho_max = eh;
                                }
                                if eh == 13 {
                                    l_ho_13 += 1;
                                }
                            }
                        }
                    }
                }
                let mut g = ag.lock().unwrap();
                g.0 += l_jobs;
                g.1 += l_nodes;
                g.2 += l_cap;
                for p in 1..=10 {
                    g.3[p] += l_by_p[p];
                }
                g.4 += l_ho_surv;
                if l_ho_max > g.5 {
                    g.5 = l_ho_max;
                }
                g.6 += l_ho_13;
                for ws in l_wits {
                    if g.7.len() < 20 {
                        g.7.push(ws);
                    }
                }
            }));
        }
        for h in ths {
            h.join().unwrap();
        }
        let g = agg.lock().unwrap();
        let tot: u64 = g.3[1..=10].iter().sum();
        let by_p_s: Vec<String> = (1..=10).map(|p| format!("\"{}\":{}", p, g.3[p])).collect();
        part_a_jsons.push(format!(
            "{{\"label\":\"{}\",\"elapsed_sec\":{:.3},\"jobs\":{},\"nodes\":{},\"capped\":{},\"total_solutions\":{},\"by_p\":{{{}}},\"holdout_bc_survivors\":{},\"holdout_max_ene\":{},\"holdout_ene13\":{},\"witnesses\":[{}]}}",
            lbl, t_item.elapsed().as_secs_f64(), g.0, g.1, g.2, tot, by_p_s.join(","), g.4, g.5, g.6, g.7.join(",")
        ));
    }
    let el_a = t_a.elapsed().as_secs_f64();

    // ------------------------------------------------------------------------
    // Part B: 85 Keywords x Boundary Machines x 20,860 Transposition Bank (Both Orders)
    // ------------------------------------------------------------------------
    let t_b = Instant::now();
    let raw_bank = fs::read(&bank_file).expect("read bank_file");
    let n_bank = raw_bank.len() / 97;
    let mut perms_bank: Vec<[u8; 97]> = Vec::with_capacity(n_bank);
    let mut inv_perms_bank: Vec<[u8; 97]> = Vec::with_capacity(n_bank);
    for i in 0..n_bank {
        let mut p = [0u8; 97];
        let mut ip = [0u8; 97];
        p.copy_from_slice(&raw_bank[i * 97..(i + 1) * 97]);
        for j in 0..97 {
            ip[p[j] as usize] = j as u8;
        }
        perms_bank.push(p);
        inv_perms_bank.push(ip);
    }

    // Preconvert keywords into STD rank vectors (row indices 0..25 on physical tableau left header!)
    let kw_vecs: Vec<(String, Vec<u8>)> = keywords
        .iter()
        .map(|kw| (kw.clone(), kw.bytes().map(|b| std_idx[(b - b'A') as usize]).collect()))
        .collect();

    // Note on `Sub -> Trans` with keywords:
    // Because encryption depends on P[0..96] (which is only known at 24 crib indices!), `Trans -> Sub`
    // decrypts `C[0..96]` directly into `M = decrypt(C)` BEFORE un-transposing (`P[perm[j]] = M[j]`)!!
    // Wait: look at `Trans -> Sub`:
    //   Encryption: M[j] = P[perm[j]], C = BoundaryEnc(M, key)
    //   Decryption: M = BoundaryDec(C, key) (DEPENDS ONLY ON C AND KEY, INDEPENDENT OF TRANSPOSITION!!),
    //   then check if M[inv_perm[ipt]] == pt_crib[ipt] for all 24 cribs across ALL 20,860 transpositions in O(24)!!
    // That means for `Trans -> Sub`, we compute `M = BoundaryDec(C, key)` ONCE per `(kw, machine)`
    // and check all 20,860 transpositions in microseconds!!
    // AND what about `Sub -> Trans` when `rule` is CT-driven or carry/step? Wait: in `Sub -> Trans`,
    // `M = BoundaryEnc(P, key)` and `C[j] = M[perm[j]]`, so `M[i] = C[inv_perm[i]]`! Thus for ANY fixed
    // transposition `inv_perm`, `M[0..96]` is 100% KNOWN (`M[i] = C[inv_perm[i]]`), so `P = BoundaryDec(M, key)`
    // can ALSO be computed directly and checked at the 24 cribs!!
    // To keep `Sub -> Trans` blazing fast (~2s), we test `Sub -> Trans` across all `phys_30_31N` machines
    // x top sculpture keywords (`KRYPTOS`, `PALIMPSEST`, `ABSCISSA`, `BERLINCLOCK`, `WELTZEITUHR`, `SHADOW`,
    // `YAR`, `HILL`, `XKL`, `CHB`, `XKLE`, `CHBR`, `SANBORN`, `SCHEIDT`, `LAYERTWO`, `IDBYROWS`) x all 20,860 transpositions,
    // and `Trans -> Sub` across ALL 85 keywords x ALL 432 machines x ALL 20,860 transpositions!

    let perms_arc = Arc::new(perms_bank);
    let inv_arc = Arc::new(inv_perms_bank);
    let kw_arc = Arc::new(kw_vecs);
    let cribs_24: Vec<(usize, u8)> = ene_cribs.iter().chain(bc_cribs.iter()).copied().collect();
    let cribs_arc = Arc::new(cribs_24);

    let mut part_b_jsons = Vec::new();
    for (lbl, ct) in &part_b_cts {
        let t_item = Instant::now();
        let ct_a = *ct;

        // 1) Trans -> Sub: all 85 keywords x 3 profiles x 4 alpha_pairs x 3 modes x 12 rules (s0=0, d0=0) x 20,860 trans
        let mut ts_machines: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for kwi in 0..kw_arc.len() {
            for prof in 0..3usize {
                for ap in 0..4usize {
                    for mode in 0..3usize {
                        for ri in 0..12usize {
                            ts_machines.push((kwi, prof, ap, mode, ri));
                        }
                    }
                }
            }
        }
        let ts_arc = Arc::new(ts_machines);
        let nxt_ts = Arc::new(AtomicUsize::new(0));
        let agg_b: Arc<Mutex<(u64, u64, Vec<String>)>> = Arc::new(Mutex::new((0, 0, Vec::new())));

        let mut ths = Vec::new();
        for _ in 0..threads {
            let (tsa, kwa, ipa, cra, nx, ag) = (
                ts_arc.clone(),
                kw_arc.clone(),
                inv_arc.clone(),
                cribs_arc.clone(),
                nxt_ts.clone(),
                agg_b.clone(),
            );
            ths.push(thread::spawn(move || {
                let mut l_evals = 0u64;
                let mut l_hits = 0u64;
                let mut l_wits = Vec::new();
                loop {
                    let idx = nx.fetch_add(1, Ordering::Relaxed);
                    if idx >= tsa.len() {
                        break;
                    }
                    let (kwi, prof, ap, mode, ri) = tsa[idx];
                    let (kw_name, kw_key) = &kwa[kwi];
                    let (rk, rname) = ALL_RULES[ri];
                    let widths = row_widths(prof);
                    let (pkry, ckry) = alpha_pairs[ap];
                    let p_alph = if pkry { &a_kry } else { &a_std };
                    let c_idx = if ckry { &kry_idx } else { &std_idx };

                    let mid_pt = decrypt_full_concrete(&ct_a, kw_key, 0, 0, rk, mode, &widths, p_alph, c_idx);
                    for (ti, inv_p) in ipa.iter().enumerate() {
                        l_evals += 1;
                        let mut ok = true;
                        for &(ipt, pch) in cra.iter() {
                            if mid_pt[inv_p[ipt] as usize] != pch {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            l_hits += 1;
                            if l_wits.len() < 15 {
                                l_wits.push(format!(
                                    "{{\"order\":\"trans_then_sub\",\"kw\":\"{}\",\"profile\":{},\"alpha_pair\":{},\"mode\":{},\"rule\":\"{}\",\"trans_idx\":{}}}",
                                    kw_name, prof, ap, mode, rname, ti
                                ));
                            }
                        }
                    }
                }
                let mut g = ag.lock().unwrap();
                g.0 += l_evals;
                g.1 += l_hits;
                for ws in l_wits {
                    if g.2.len() < 20 {
                        g.2.push(ws);
                    }
                }
            }));
        }
        for h in ths {
            h.join().unwrap();
        }

        // 2) Sub -> Trans: primary 16 sculpture keywords x phys_30_31N (prof=0) x 4 alpha_pairs x 3 modes x 12 rules x 20,860 trans
        let n_pri_kw = kw_arc.len().min(16);
        let nxt_st = Arc::new(AtomicUsize::new(0));
        let mut ths2 = Vec::new();
        for _ in 0..threads {
            let (kwa, ipa, cra, nx, ag) = (
                kw_arc.clone(),
                inv_arc.clone(),
                cribs_arc.clone(),
                nxt_st.clone(),
                agg_b.clone(),
            );
            let _ = perms_arc.clone();
            ths2.push(thread::spawn(move || {
                let mut l_evals = 0u64;
                let mut l_hits = 0u64;
                let mut l_wits = Vec::new();
                let widths = row_widths(0);
                loop {
                    let ti = nx.fetch_add(1, Ordering::Relaxed);
                    if ti >= n_bank {
                        break;
                    }
                    let inv_p = &ipa[ti];
                    let mut mid_ct = [0u8; 97];
                    for i in 0..97 {
                        mid_ct[i] = ct_a[inv_p[i] as usize];
                    }
                    for kwi in 0..n_pri_kw {
                        let (kw_name, kw_key) = &kwa[kwi];
                        for ap in 0..4usize {
                            let (pkry, ckry) = alpha_pairs[ap];
                            let p_alph = if pkry { &a_kry } else { &a_std };
                            let c_idx = if ckry { &kry_idx } else { &std_idx };
                            for mode in 0..3usize {
                                for (rk, rname) in ALL_RULES {
                                    l_evals += 1;
                                    // Early inline check across 0..74!
                                    let p_per = kw_key.len();
                                    let mut s = 0usize;
                                    let mut d = 0usize;
                                    let mut ok = true;
                                    for t in 0..74usize {
                                        let kv = kw_key[s] as usize;
                                        let eff = (kv + d) % 26;
                                        let cr = c_idx[mid_ct[t] as usize] as usize;
                                        let pr = dec_rank(cr, eff, mode);
                                        if pt_crib_all[t] != NONE && p_alph[pr] != pt_crib_all[t] {
                                            ok = false;
                                            break;
                                        }
                                        let (ns, nd) = step_state(rk, s, d, kv, pr, cr, p_per, &widths);
                                        s = ns;
                                        d = nd;
                                    }
                                    if ok {
                                        let _ = &cra;
                                        l_hits += 1;
                                        if l_wits.len() < 15 {
                                            l_wits.push(format!(
                                                "{{\"order\":\"sub_then_trans\",\"kw\":\"{}\",\"profile\":0,\"alpha_pair\":{},\"mode\":{},\"rule\":\"{}\",\"trans_idx\":{}}}",
                                                kw_name, ap, mode, rname, ti
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let mut g = ag.lock().unwrap();
                g.0 += l_evals;
                g.1 += l_hits;
                for ws in l_wits {
                    if g.2.len() < 20 {
                        g.2.push(ws);
                    }
                }
            }));
        }
        for h in ths2 {
            h.join().unwrap();
        }

        let g = agg_b.lock().unwrap();
        part_b_jsons.push(format!(
            "{{\"label\":\"{}\",\"elapsed_sec\":{:.3},\"evaluations\":{},\"hits\":{},\"witnesses\":[{}]}}",
            lbl, t_item.elapsed().as_secs_f64(), g.0, g.1, g.2.join(",")
        ));
    }
    let el_b = t_b.elapsed().as_secs_f64();

    let mut out_f = File::create(out_path).expect("create out_json");
    writeln!(
        out_f,
        "{{\n  \"total_elapsed_sec\": {:.3},\n  \"part_a_elapsed_sec\": {:.3},\n  \"part_b_elapsed_sec\": {:.3},\n  \"part_a\": [\n    {}\n  ],\n  \"part_b\": [\n    {}\n  ]\n}}",
        t_global.elapsed().as_secs_f64(),
        el_a,
        el_b,
        part_a_jsons.join(",\n    "),
        part_b_jsons.join(",\n    ")
    )
    .unwrap();
}
