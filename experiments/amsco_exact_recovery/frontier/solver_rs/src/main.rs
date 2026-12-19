use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const CRIB1_START: usize = 21;
const CRIB1_STR: &str = "EASTNORTHEAST";
const CRIB2_START: usize = 63;
const CRIB2_STR: &str = "BERLINCLOCK";

const UNSET: u8 = 255;

#[derive(Clone, Copy)]
struct FwdCrib {
    local_idx: usize,
    pt_pos: usize,
    pt_val: u8,
}

#[derive(Clone, Copy)]
struct InvCrib {
    out_pos: usize,
    pt_pos: usize,
    pt_val: u8,
}

#[derive(Clone)]
struct Job {
    w: usize,
    start_size: usize,
    is_chk: bool,
    is_fwd: bool,
    is_sub_trans: bool,
    is_kry: bool,
    is_vig: bool,
    period: usize,
}

#[derive(Clone)]
struct Solution {
    perm: Vec<usize>,
    key_res: Vec<u8>,
}

struct JobResult {
    job: Job,
    status: &'static str, // "SAT", "SAT_FIRST", "UNSAT", "UNKNOWN"
    cap_reason: &'static str, // "none", "max_nodes", "max_ms"
    nodes: u64,
    elapsed_ms: f64,
    solution_count: u64,
    solutions: Vec<Solution>,
}

fn alpha_index(alpha: &str, ch: u8) -> u8 {
    for (i, &b) in alpha.as_bytes().iter().enumerate() {
        if b == ch {
            return i as u8;
        }
    }
    panic!("Character {} not in alphabet", ch as char);
}

fn build_amsco_cols(w: usize, start_size: usize, is_chk: bool, n: usize) -> Vec<Vec<usize>> {
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); w];
    let mut pos = 0usize;
    let mut r = 0usize;
    let mut seq_toggle = if start_size == 1 { 0usize } else { 1usize };
    while pos < n {
        for c in 0..w {
            if pos >= n {
                break;
            }
            let cap = if is_chk {
                if (r + c + if start_size == 1 { 0 } else { 1 }) % 2 == 0 {
                    1
                } else {
                    2
                }
            } else {
                let c_val = if seq_toggle == 0 { 1 } else { 2 };
                seq_toggle ^= 1;
                c_val
            };
            let take = cap.min(n - pos);
            for k in 0..take {
                cols[c].push(pos + k);
            }
            pos += take;
        }
        r += 1;
    }
    cols
}

struct SearchState<'a> {
    w: usize,
    period: usize,
    is_sub_trans: bool,
    is_vig: bool,
    ct_vals: &'a [u8],
    col_lens: &'a [usize],
    fwd_cribs: &'a [Vec<FwdCrib>],
    inv_cribs: &'a [Vec<Vec<InvCrib>>],
    key_res: [u8; 20],
    perm: [usize; 20],
    nodes: u64,
    max_nodes: u64,
    deadline: Option<Instant>,
    stop_on_first_sat: bool,
    aborted: bool,
    cap_reason: &'static str,
    stopped_on_sat: bool,
    solution_count: u64,
    max_store_sols: usize,
    solutions: Vec<Solution>,
}

impl<'a> SearchState<'a> {
    #[inline(always)]
    fn check_limits(&mut self) -> bool {
        if self.max_nodes > 0 && self.nodes >= self.max_nodes {
            self.aborted = true;
            self.cap_reason = "max_nodes";
            return true;
        }
        if (self.nodes & 4095) == 0 {
            if let Some(dl) = self.deadline {
                if Instant::now() >= dl {
                    self.aborted = true;
                    self.cap_reason = "max_ms";
                    return true;
                }
            }
        }
        false
    }

    fn dfs_fwd(&mut self, step: usize, offset: usize, unused_mask: u32) {
        if self.aborted || self.stopped_on_sat {
            return;
        }
        if step == self.w {
            self.solution_count += 1;
            if self.solutions.len() < self.max_store_sols {
                self.solutions.push(Solution {
                    perm: self.perm[..self.w].to_vec(),
                    key_res: self.key_res[..self.period].to_vec(),
                });
            }
            if self.stop_on_first_sat {
                self.stopped_on_sat = true;
            }
            return;
        }

        let p = self.period;
        let is_sub_trans = self.is_sub_trans;
        let is_vig = self.is_vig;

        let mut mask = unused_mask;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;

            self.nodes += 1;
            if self.check_limits() {
                return;
            }

            let mut undo_idx = [0usize; 20];
            let mut undo_len = 0usize;
            let mut ok = true;

            for cr in &self.fwd_cribs[c] {
                let j = offset + cr.local_idx;
                let res = if is_sub_trans { cr.pt_pos % p } else { j % p };
                let ct_val = self.ct_vals[j];
                let req_k = if is_vig {
                    let d = ct_val as i32 - cr.pt_val as i32;
                    if d < 0 { (d + 26) as u8 } else { d as u8 }
                } else {
                    let s = ct_val + cr.pt_val;
                    if s >= 26 { s - 26 } else { s }
                };
                let cur = self.key_res[res];
                if cur == UNSET {
                    self.key_res[res] = req_k;
                    undo_idx[undo_len] = res;
                    undo_len += 1;
                } else if cur != req_k {
                    ok = false;
                    break;
                }
            }

            if ok {
                self.perm[step] = c;
                self.dfs_fwd(step + 1, offset + self.col_lens[c], unused_mask ^ (1u32 << c));
            }

            for u in 0..undo_len {
                self.key_res[undo_idx[u]] = UNSET;
            }
            if self.aborted || self.stopped_on_sat {
                return;
            }
        }
    }

    fn dfs_inv(&mut self, step: usize, offset: usize, unused_mask: u32) {
        if self.aborted || self.stopped_on_sat {
            return;
        }
        if step == self.w {
            self.solution_count += 1;
            if self.solutions.len() < self.max_store_sols {
                self.solutions.push(Solution {
                    perm: self.perm[..self.w].to_vec(),
                    key_res: self.key_res[..self.period].to_vec(),
                });
            }
            if self.stop_on_first_sat {
                self.stopped_on_sat = true;
            }
            return;
        }

        let p = self.period;
        let is_sub_trans = self.is_sub_trans;
        let is_vig = self.is_vig;

        let mut mask = unused_mask;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;

            self.nodes += 1;
            if self.check_limits() {
                return;
            }

            let mut undo_idx = [0usize; 20];
            let mut undo_len = 0usize;
            let mut ok = true;

            for cr in &self.inv_cribs[offset][c] {
                let res = if is_sub_trans { cr.pt_pos % p } else { cr.out_pos % p };
                let ct_val = self.ct_vals[cr.out_pos];
                let req_k = if is_vig {
                    let d = ct_val as i32 - cr.pt_val as i32;
                    if d < 0 { (d + 26) as u8 } else { d as u8 }
                } else {
                    let s = ct_val + cr.pt_val;
                    if s >= 26 { s - 26 } else { s }
                };
                let cur = self.key_res[res];
                if cur == UNSET {
                    self.key_res[res] = req_k;
                    undo_idx[undo_len] = res;
                    undo_len += 1;
                } else if cur != req_k {
                    ok = false;
                    break;
                }
            }

            if ok {
                self.perm[step] = c;
                self.dfs_inv(step + 1, offset + self.col_lens[c], unused_mask ^ (1u32 << c));
            }

            for u in 0..undo_len {
                self.key_res[undo_idx[u]] = UNSET;
            }
            if self.aborted || self.stopped_on_sat {
                return;
            }
        }
    }
}

fn run_job(
    job: Job,
    ct_std: &[u8],
    ct_kry: &[u8],
    crib_std: &[u8],
    crib_kry: &[u8],
    max_nodes: u64,
    max_ms: u64,
    stop_on_first_sat: bool,
    max_store_sols: usize,
) -> JobResult {
    let t0 = Instant::now();
    let deadline = if max_ms > 0 {
        Some(t0 + Duration::from_millis(max_ms))
    } else {
        None
    };

    let n = ct_std.len();
    let cols = build_amsco_cols(job.w, job.start_size, job.is_chk, n);
    let col_lens: Vec<usize> = cols.iter().map(|v| v.len()).collect();
    let ct_vals = if job.is_kry { ct_kry } else { ct_std };
    let crib_vals = if job.is_kry { crib_kry } else { crib_std };

    let mut fwd_cribs: Vec<Vec<FwdCrib>> = Vec::new();
    let mut inv_cribs: Vec<Vec<Vec<InvCrib>>> = Vec::new();

    if job.is_fwd {
        fwd_cribs = vec![Vec::new(); job.w];
        for c in 0..job.w {
            for (local_idx, &pt_pos) in cols[c].iter().enumerate() {
                if crib_vals[pt_pos] != UNSET {
                    fwd_cribs[c].push(FwdCrib {
                        local_idx,
                        pt_pos,
                        pt_val: crib_vals[pt_pos],
                    });
                }
            }
        }
    } else {
        inv_cribs = vec![vec![Vec::new(); job.w]; n + 1];
        for offset in 0..=n {
            for c in 0..job.w {
                let len_c = col_lens[c];
                if offset + len_c > n {
                    continue;
                }
                for local_idx in 0..len_c {
                    let pt_pos = offset + local_idx;
                    if crib_vals[pt_pos] != UNSET {
                        inv_cribs[offset][c].push(InvCrib {
                            out_pos: cols[c][local_idx],
                            pt_pos,
                            pt_val: crib_vals[pt_pos],
                        });
                    }
                }
            }
        }
    }

    let mut state = SearchState {
        w: job.w,
        period: job.period,
        is_sub_trans: job.is_sub_trans,
        is_vig: job.is_vig,
        ct_vals,
        col_lens: &col_lens,
        fwd_cribs: &fwd_cribs,
        inv_cribs: &inv_cribs,
        key_res: [UNSET; 20],
        perm: [0usize; 20],
        nodes: 0,
        max_nodes,
        deadline,
        stop_on_first_sat,
        aborted: false,
        cap_reason: "none",
        stopped_on_sat: false,
        solution_count: 0,
        max_store_sols,
        solutions: Vec::new(),
    };

    let full_mask = (1u32 << job.w) - 1;
    if job.is_fwd {
        state.dfs_fwd(0, 0, full_mask);
    } else {
        state.dfs_inv(0, 0, full_mask);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let status = if state.solution_count > 0 {
        if state.stopped_on_sat {
            "SAT_FIRST"
        } else {
            "SAT"
        }
    } else if state.aborted {
        "UNKNOWN"
    } else {
        "UNSAT"
    };

    JobResult {
        job,
        status,
        cap_reason: state.cap_reason,
        nodes: state.nodes,
        elapsed_ms,
        solution_count: state.solution_count,
        solutions: state.solutions,
    }
}

fn parse_usize_list(s: &str) -> Vec<usize> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<usize>().expect("Invalid integer in list"))
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut ct_str = K4_CT.to_string();
    let mut widths: Vec<usize> = vec![12];
    let mut periods: Vec<usize> = (2..=16).collect();
    let mut threads: usize = 2;
    let mut max_nodes: u64 = 0;
    let mut max_ms: u64 = 0;
    let mut stop_on_first_sat: bool = false;
    let mut max_store_sols: usize = 10;
    let mut out_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ct" => {
                i += 1;
                ct_str = args[i].trim().to_uppercase();
            }
            "--widths" => {
                i += 1;
                widths = parse_usize_list(&args[i]);
            }
            "--periods" => {
                i += 1;
                periods = parse_usize_list(&args[i]);
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse::<usize>().expect("Invalid --threads").clamp(1, 2);
            }
            "--max-nodes" => {
                i += 1;
                max_nodes = args[i].parse::<u64>().expect("Invalid --max-nodes");
            }
            "--max-ms" => {
                i += 1;
                max_ms = args[i].parse::<u64>().expect("Invalid --max-ms");
            }
            "--stop-on-first-sat" => {
                stop_on_first_sat = true;
            }
            "--max-store-sols" => {
                i += 1;
                max_store_sols = args[i].parse::<usize>().expect("Invalid --max-store-sols");
            }
            "--out" => {
                i += 1;
                out_path = Some(args[i].clone());
            }
            other => {
                panic!("Unknown argument: {}", other);
            }
        }
        i += 1;
    }

    let n = ct_str.len();
    assert_eq!(n, 97, "Ciphertext must be 97 chars, got {}", n);
    for &w in &widths {
        assert!(w <= 16, "Width {} exceeds 16", w);
    }
    for &p in &periods {
        assert!(p <= 16, "Period {} exceeds 16", p);
    }

    let ct_std: Vec<u8> = ct_str.bytes().map(|b| alpha_index(STD_ALPHA, b)).collect();
    let ct_kry: Vec<u8> = ct_str.bytes().map(|b| alpha_index(KRY_ALPHA, b)).collect();

    let mut crib_std = vec![UNSET; n];
    let mut crib_kry = vec![UNSET; n];
    for (k, b) in CRIB1_STR.bytes().enumerate() {
        crib_std[CRIB1_START + k] = alpha_index(STD_ALPHA, b);
        crib_kry[CRIB1_START + k] = alpha_index(KRY_ALPHA, b);
    }
    for (k, b) in CRIB2_STR.bytes().enumerate() {
        crib_std[CRIB2_START + k] = alpha_index(STD_ALPHA, b);
        crib_kry[CRIB2_START + k] = alpha_index(KRY_ALPHA, b);
    }

    let mut jobs: Vec<Job> = Vec::new();
    for &w in &widths {
        let modes: &[bool] = if w % 2 == 0 { &[true, false] } else { &[true] };
        for &start_size in &[1usize, 2usize] {
            for &is_chk in modes {
                for &is_fwd in &[true, false] {
                    for &is_sub_trans in &[true, false] {
                        for &is_kry in &[false, true] {
                            for &is_vig in &[true, false] {
                                for &period in &periods {
                                    jobs.push(Job {
                                        w,
                                        start_size,
                                        is_chk,
                                        is_fwd,
                                        is_sub_trans,
                                        is_kry,
                                        is_vig,
                                        period,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let total_jobs = jobs.len();
    let t_start = Instant::now();

    let ct_std = Arc::new(ct_std);
    let ct_kry = Arc::new(ct_kry);
    let crib_std = Arc::new(crib_std);
    let crib_kry = Arc::new(crib_kry);
    let queue = Arc::new(Mutex::new((0usize, jobs)));
    let results: Arc<Mutex<Vec<(usize, JobResult)>>> = Arc::new(Mutex::new(Vec::with_capacity(total_jobs)));

    let mut handles = Vec::new();
    for _ in 0..threads {
        let q = Arc::clone(&queue);
        let res_vec = Arc::clone(&results);
        let ct_s = Arc::clone(&ct_std);
        let ct_k = Arc::clone(&ct_kry);
        let cr_s = Arc::clone(&crib_std);
        let cr_k = Arc::clone(&crib_kry);
        handles.push(thread::spawn(move || loop {
            let item = {
                let mut guard = q.lock().unwrap();
                if guard.0 >= guard.1.len() {
                    None
                } else {
                    let idx = guard.0;
                    guard.0 += 1;
                    Some((idx, guard.1[idx].clone()))
                }
            };
            let Some((idx, job)) = item else {
                break;
            };
            let jr = run_job(
                job,
                &ct_s,
                &ct_k,
                &cr_s,
                &cr_k,
                max_nodes,
                max_ms,
                stop_on_first_sat,
                max_store_sols,
            );
            res_vec.lock().unwrap().push((idx, jr));
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let mut res_list = Arc::try_unwrap(results).ok().unwrap().into_inner().unwrap();
    res_list.sort_by_key(|(idx, _)| *idx);

    let total_sec = t_start.elapsed().as_secs_f64();
    let mut n_sat = 0usize;
    let mut n_unsat = 0usize;
    let mut n_unk = 0usize;
    let mut total_sols = 0u64;
    let mut total_nodes = 0u64;

    for (_, r) in &res_list {
        total_nodes += r.nodes;
        total_sols += r.solution_count;
        match r.status {
            "SAT" | "SAT_FIRST" => n_sat += 1,
            "UNSAT" => n_unsat += 1,
            _ => n_unk += 1,
        }
    }

    eprintln!(
        "DONE: jobs={} SAT={} UNSAT={} UNKNOWN={} total_sols={} total_nodes={} elapsed={:.2}s threads={}",
        total_jobs, n_sat, n_unsat, n_unk, total_sols, total_nodes, total_sec, threads
    );

    if let Some(path) = out_path {
        let f = File::create(&path).expect("Cannot create output file");
        let mut bw = BufWriter::new(f);
        writeln!(bw, "{{").unwrap();
        writeln!(
            bw,
            "  \"summary\": {{\"total_jobs\": {}, \"sat\": {}, \"unsat\": {}, \"unknown\": {}, \"total_solutions\": {}, \"total_nodes\": {}, \"elapsed_sec\": {:.3}, \"threads\": {}, \"max_nodes\": {}, \"max_ms\": {}, \"stop_on_first_sat\": {}}},",
            total_jobs, n_sat, n_unsat, n_unk, total_sols, total_nodes, total_sec, threads, max_nodes, max_ms, stop_on_first_sat
        ).unwrap();
        writeln!(bw, "  \"results\": [").unwrap();
        for (idx_out, (_, r)) in res_list.iter().enumerate() {
            let j = &r.job;
            let grid_mode = if j.is_chk { "chk" } else { "seq" };
            let dir = if j.is_fwd { "fwd" } else { "inv" };
            let order = if j.is_sub_trans { "Sub->Trans" } else { "Trans->Sub" };
            let alpha = if j.is_kry { "KRYPTOS" } else { "STD" };
            let sub_mode = if j.is_vig { "Vig/VarBeau" } else { "Beau" };
            let comma = if idx_out + 1 < res_list.len() { "," } else { "" };

            write!(
                bw,
                "    {{\"w\": {}, \"start_size\": {}, \"grid_mode\": \"{}\", \"dir\": \"{}\", \"order\": \"{}\", \"alphabet\": \"{}\", \"sub_mode\": \"{}\", \"period\": {}, \"status\": \"{}\", \"cap_reason\": \"{}\", \"nodes\": {}, \"elapsed_ms\": {:.3}, \"solution_count\": {}, \"solutions\": [",
                j.w, j.start_size, grid_mode, dir, order, alpha, sub_mode, j.period, r.status, r.cap_reason, r.nodes, r.elapsed_ms, r.solution_count
            ).unwrap();
            for (s_idx, sol) in r.solutions.iter().enumerate() {
                let s_comma = if s_idx + 1 < r.solutions.len() { ", " } else { "" };
                let p_str: Vec<String> = sol.perm.iter().map(|x| x.to_string()).collect();
                let k_str: Vec<String> = sol
                    .key_res
                    .iter()
                    .map(|&x| if x == UNSET { "null".to_string() } else { x.to_string() })
                    .collect();
                write!(
                    bw,
                    "{{\"perm\": [{}], \"key_res\": [{}]}}{}",
                    p_str.join(","),
                    k_str.join(","),
                    s_comma
                ).unwrap();
            }
            writeln!(bw, "]}}{}", comma).unwrap();
        }
        writeln!(bw, "  ]").unwrap();
        writeln!(bw, "}}").unwrap();
        bw.flush().unwrap();
    }
}
