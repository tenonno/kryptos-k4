use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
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

#[derive(Clone)]
struct Job {
    w: usize,
    start_size: usize,
    is_chk: bool,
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
    status: &'static str, // "SAT_FIRST", "UNSAT", "UNKNOWN"
    cap_reason: &'static str, // "none", "max_nodes", "max_ms", "global_deadline"
    nodes: u64,
    fc_prunes: u64,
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
    n: usize,
    w: usize,
    period: usize,
    is_sub_trans: bool,
    is_vig: bool,
    ct_vals: &'a [u8],
    col_lens: &'a [usize],
    fwd_cribs: &'a [Vec<FwdCrib>],
    col_off_ok: &'a [Vec<bool>],
    key_res: [u8; 20],
    perm: [usize; 20],
    nodes: u64,
    fc_prunes: u64,
    max_nodes: u64,
    case_deadline: Option<Instant>,
    global_deadline: Option<Instant>,
    aborted: bool,
    cap_reason: &'static str,
    stopped_on_sat: bool,
    solution_count: u64,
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
        if (self.nodes & 2047) == 0 {
            let now = Instant::now();
            if let Some(gdl) = self.global_deadline {
                if now >= gdl {
                    self.aborted = true;
                    self.cap_reason = "global_deadline";
                    return true;
                }
            }
            if let Some(cdl) = self.case_deadline {
                if now >= cdl {
                    self.aborted = true;
                    self.cap_reason = "max_ms";
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn forward_check(&self, next_offset: usize, rem_mask: u32) -> bool {
        let p = self.period;
        let is_sub_trans = self.is_sub_trans;
        let is_vig = self.is_vig;

        let mut m = rem_mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            let cribs = &self.fwd_cribs[c];
            if cribs.is_empty() {
                continue;
            }
            if is_sub_trans {
                let mut any_set = false;
                for cr in cribs {
                    if self.key_res[cr.pt_pos % p] != UNSET {
                        any_set = true;
                        break;
                    }
                }
                if !any_set {
                    continue;
                }
            }

            let max_off = self.n - self.col_lens[c];
            let mut found_valid_off = false;
            for off in next_offset..=max_off {
                if !self.col_off_ok[c][off] {
                    continue;
                }
                let mut ok = true;
                for cr in cribs {
                    let j = off + cr.local_idx;
                    let res = if is_sub_trans { cr.pt_pos % p } else { j % p };
                    let cur = self.key_res[res];
                    if cur != UNSET {
                        let ct_val = self.ct_vals[j];
                        let req_k = if is_vig {
                            let d = ct_val as i32 - cr.pt_val as i32;
                            if d < 0 { (d + 26) as u8 } else { d as u8 }
                        } else {
                            let s = ct_val + cr.pt_val;
                            if s >= 26 { s - 26 } else { s }
                        };
                        if cur != req_k {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    found_valid_off = true;
                    break;
                }
            }
            if !found_valid_off {
                return false;
            }
        }
        true
    }

    fn dfs_fwd(&mut self, step: usize, offset: usize, unused_mask: u32, set_count: usize) {
        if self.aborted || self.stopped_on_sat {
            return;
        }
        if step == self.w {
            self.solution_count += 1;
            self.solutions.push(Solution {
                perm: self.perm[..self.w].to_vec(),
                key_res: self.key_res[..self.period].to_vec(),
            });
            self.stopped_on_sat = true;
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

            if !self.col_off_ok[c][offset] {
                continue;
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
                let next_mask = unused_mask ^ (1u32 << c);
                let next_offset = offset + self.col_lens[c];
                let next_set = set_count + undo_len;
                let fc_ok = if step + 1 < self.w && next_set >= 2 {
                    self.forward_check(next_offset, next_mask)
                } else {
                    true
                };
                if fc_ok {
                    self.perm[step] = c;
                    self.dfs_fwd(step + 1, next_offset, next_mask, next_set);
                } else {
                    self.fc_prunes += 1;
                }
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
    global_deadline: Option<Instant>,
) -> JobResult {
    let t0 = Instant::now();
    if let Some(gdl) = global_deadline {
        if t0 >= gdl {
            return JobResult {
                job,
                status: "UNKNOWN",
                cap_reason: "global_deadline_unstarted",
                nodes: 0,
                fc_prunes: 0,
                elapsed_ms: 0.0,
                solution_count: 0,
                solutions: Vec::new(),
            };
        }
    }

    let case_deadline = if max_ms > 0 {
        Some(t0 + Duration::from_millis(max_ms))
    } else {
        None
    };

    let n = ct_std.len();
    let cols = build_amsco_cols(job.w, job.start_size, job.is_chk, n);
    let col_lens: Vec<usize> = cols.iter().map(|v| v.len()).collect();
    let ct_vals = if job.is_kry { ct_kry } else { ct_std };
    let crib_vals = if job.is_kry { crib_kry } else { crib_std };

    let mut fwd_cribs: Vec<Vec<FwdCrib>> = vec![Vec::new(); job.w];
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

    let mut col_off_ok = vec![vec![true; n + 1]; job.w];
    for c in 0..job.w {
        let max_off = n - col_lens[c];
        for off in 0..=max_off {
            let mut local_k = [UNSET; 20];
            let mut ok = true;
            for cr in &fwd_cribs[c] {
                let j = off + cr.local_idx;
                let res = if job.is_sub_trans { cr.pt_pos % job.period } else { j % job.period };
                let ct_val = ct_vals[j];
                let req_k = if job.is_vig {
                    let d = ct_val as i32 - cr.pt_val as i32;
                    if d < 0 { (d + 26) as u8 } else { d as u8 }
                } else {
                    let s = ct_val + cr.pt_val;
                    if s >= 26 { s - 26 } else { s }
                };
                if local_k[res] == UNSET {
                    local_k[res] = req_k;
                } else if local_k[res] != req_k {
                    ok = false;
                    break;
                }
            }
            col_off_ok[c][off] = ok;
        }
    }

    let mut state = SearchState {
        n,
        w: job.w,
        period: job.period,
        is_sub_trans: job.is_sub_trans,
        is_vig: job.is_vig,
        ct_vals,
        col_lens: &col_lens,
        fwd_cribs: &fwd_cribs,
        col_off_ok: &col_off_ok,
        key_res: [UNSET; 20],
        perm: [0usize; 20],
        nodes: 0,
        fc_prunes: 0,
        max_nodes,
        case_deadline,
        global_deadline,
        aborted: false,
        cap_reason: "none",
        stopped_on_sat: false,
        solution_count: 0,
        solutions: Vec::new(),
    };

    let full_mask = (1u32 << job.w) - 1;
    state.dfs_fwd(0, 0, full_mask, 0);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let status = if state.solution_count > 0 {
        "SAT_FIRST"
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
        fc_prunes: state.fc_prunes,
        elapsed_ms,
        solution_count: state.solution_count,
        solutions: state.solutions,
    }
}

fn format_result_json(r: &JobResult) -> String {
    let j = &r.job;
    let grid_mode = if j.is_chk { "chk" } else { "seq" };
    let order = if j.is_sub_trans { "Sub->Trans" } else { "Trans->Sub" };
    let alpha = if j.is_kry { "KRYPTOS" } else { "STD" };
    let sub_mode = if j.is_vig { "Vig/VarBeau" } else { "Beau" };

    let mut sols_str = String::new();
    for (s_idx, sol) in r.solutions.iter().enumerate() {
        if s_idx > 0 {
            sols_str.push_str(", ");
        }
        let p_str: Vec<String> = sol.perm.iter().map(|x| x.to_string()).collect();
        let k_str: Vec<String> = sol
            .key_res
            .iter()
            .map(|&x| if x == UNSET { "null".to_string() } else { x.to_string() })
            .collect();
        sols_str.push_str(&format!(
            "{{\"perm\": [{}], \"key_res\": [{}]}}",
            p_str.join(","),
            k_str.join(",")
        ));
    }

    format!(
        "{{\"w\": {}, \"start_size\": {}, \"grid_mode\": \"{}\", \"dir\": \"fwd\", \"order\": \"{}\", \"alphabet\": \"{}\", \"sub_mode\": \"{}\", \"period\": {}, \"status\": \"{}\", \"cap_reason\": \"{}\", \"nodes\": {}, \"fc_prunes\": {}, \"elapsed_ms\": {:.3}, \"solution_count\": {}, \"solutions\": [{}]}}",
        j.w, j.start_size, grid_mode, order, alpha, sub_mode, j.period, r.status, r.cap_reason, r.nodes, r.fc_prunes, r.elapsed_ms, r.solution_count, sols_str
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut jobs_file = String::new();
    let mut ckpt_path = String::new();
    let mut threads: usize = 2;
    let mut max_nodes: u64 = 40_000_000;
    let mut max_ms: u64 = 1200;
    let mut global_deadline_sec: u64 = 165;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--jobs-file" => { i += 1; jobs_file = args[i].clone(); }
            "--checkpoint-jsonl" => { i += 1; ckpt_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().clamp(1, 2); }
            "--max-nodes" => { i += 1; max_nodes = args[i].parse::<u64>().unwrap(); }
            "--max-ms" => { i += 1; max_ms = args[i].parse::<u64>().unwrap(); }
            "--global-deadline-sec" => { i += 1; global_deadline_sec = args[i].parse::<u64>().unwrap(); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let f_in = File::open(&jobs_file).expect("Cannot open --jobs-file");
    let mut jobs: Vec<Job> = Vec::new();
    for line in BufReader::new(f_in).lines() {
        let l = line.unwrap();
        let trimmed = l.trim();
        if trimmed.is_empty() { continue; }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        assert_eq!(parts.len(), 7, "Bad job line: {}", trimmed);
        jobs.push(Job {
            w: parts[0].parse().unwrap(),
            start_size: parts[1].parse().unwrap(),
            is_chk: parts[2] == "chk",
            is_sub_trans: parts[3] == "Sub->Trans",
            is_kry: parts[4] == "KRYPTOS",
            is_vig: parts[5] == "Vig/VarBeau",
            period: parts[6].parse().unwrap(),
        });
    }

    let n = K4_CT.len();
    let ct_std: Vec<u8> = K4_CT.bytes().map(|b| alpha_index(STD_ALPHA, b)).collect();
    let ct_kry: Vec<u8> = K4_CT.bytes().map(|b| alpha_index(KRY_ALPHA, b)).collect();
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

    let t_start = Instant::now();
    let global_deadline = if global_deadline_sec > 0 {
        Some(t_start + Duration::from_secs(global_deadline_sec))
    } else {
        None
    };

    let total_jobs = jobs.len();
    let ct_std = Arc::new(ct_std);
    let ct_kry = Arc::new(ct_kry);
    let crib_std = Arc::new(crib_std);
    let crib_kry = Arc::new(crib_kry);
    let queue = Arc::new(Mutex::new((0usize, jobs)));
    let ckpt_writer = Arc::new(Mutex::new(BufWriter::new(
        File::create(&ckpt_path).expect("Cannot create checkpoint file"),
    )));
    let stats = Arc::new(Mutex::new((0usize, 0usize, 0usize, 0u64, 0u64))); // sat, unsat, unk, nodes, fc

    let mut handles = Vec::new();
    for _ in 0..threads {
        let q = Arc::clone(&queue);
        let cw = Arc::clone(&ckpt_writer);
        let st = Arc::clone(&stats);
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
                    Some(guard.1[idx].clone())
                }
            };
            let Some(job) = item else { break; };
            let jr = run_job(job, &ct_s, &ct_k, &cr_s, &cr_k, max_nodes, max_ms, global_deadline);
            let line = format_result_json(&jr);
            {
                let mut w = cw.lock().unwrap();
                writeln!(w, "{}", line).unwrap();
                w.flush().unwrap();
            }
            {
                let mut s = st.lock().unwrap();
                match jr.status {
                    "SAT_FIRST" => s.0 += 1,
                    "UNSAT" => s.1 += 1,
                    _ => s.2 += 1,
                }
                s.3 += jr.nodes;
                s.4 += jr.fc_prunes;
            }
        }));
    }
    for h in handles { h.join().unwrap(); }

    let (n_sat, n_unsat, n_unk, nodes, fc) = *stats.lock().unwrap();
    let elapsed = t_start.elapsed().as_secs_f64();
    eprintln!(
        "FINAL FC PASS DONE: jobs={} SAT={} UNSAT={} UNKNOWN={} nodes={} fc_prunes={} elapsed={:.2}s threads={}",
        total_jobs, n_sat, n_unsat, n_unk, nodes, fc, elapsed, threads
    );
}
