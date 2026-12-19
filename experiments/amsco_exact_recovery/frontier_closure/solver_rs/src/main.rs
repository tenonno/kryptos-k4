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
    status: &'static str,     // "SAT_FIRST", "UNSAT", "UNKNOWN"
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

#[inline(always)]
fn req_key_val(ct_val: u8, pt_val: u8, is_vig: bool) -> u8 {
    if is_vig {
        let d = ct_val as i32 - pt_val as i32;
        if d < 0 {
            (d + 26) as u8
        } else {
            d as u8
        }
    } else {
        let s = ct_val + pt_val;
        if s >= 26 {
            s - 26
        } else {
            s
        }
    }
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

#[inline(always)]
fn range_mask(lo: usize, hi: usize) -> u128 {
    // Inclusive [lo, hi], assumes lo <= hi < 127
    let width = hi - lo + 1;
    ((1u128 << width) - 1) << lo
}

struct SearchState<'a> {
    w: usize,
    period: usize,
    is_fwd: bool,
    col_lens: &'a [usize],
    zero_crib: &'a [bool],
    constraints: &'a [Vec<Vec<(u8, u8)>>],
    // compat_mask[(res * 26 + val) * w + c]
    compat_mask: &'a [u128],
    key_res: [u8; 20],
    perm: [usize; 20],
    nodes: u64,
    fc_prunes: u64,
    max_nodes: u64,
    case_deadline: Option<Instant>,
    global_deadline: Option<Instant>,
    aborted: bool,
    cap_reason: &'static str,
    stop_on_first_sat: bool,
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
        if (self.nodes & 4095) == 0 {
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

    fn dfs(
        &mut self,
        left_idx: usize,
        right_idx: usize,
        left_off: usize,
        right_off: usize,
        unused_mask: u32,
        dom: &[u128; 16],
    ) {
        if self.aborted || self.stopped_on_sat {
            return;
        }
        if unused_mask == 0 {
            self.solution_count += 1;
            if self.solutions.len() < 8 {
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

        // Compute candidate masks for left end and right end
        let mut left_cands: u32 = 0;
        let mut right_cands: u32 = 0;
        let mut m = unused_mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            let d = dom[c];
            if ((d >> left_off) & 1) != 0 {
                left_cands |= 1u32 << c;
            }
            let r_off = right_off - self.col_lens[c];
            if ((d >> r_off) & 1) != 0 {
                right_cands |= 1u32 << c;
            }
        }

        if left_cands == 0 || right_cands == 0 {
            self.fc_prunes += 1;
            return;
        }

        let use_left = left_cands.count_ones() <= right_cands.count_ones();
        let mut cands = if use_left { left_cands } else { right_cands };
        let w = self.w;
        // Deduplicate zero-crib columns of identical length only when stop_on_first_sat && is_fwd
        let dedup_zero = self.stop_on_first_sat && self.is_fwd;
        let mut tried_zero_len_mask: u32 = 0;

        while cands != 0 {
            let c = cands.trailing_zeros() as usize;
            cands &= cands - 1;

            if dedup_zero && self.zero_crib[c] {
                let lbit = 1u32 << self.col_lens[c];
                if (tried_zero_len_mask & lbit) != 0 {
                    continue;
                }
                tried_zero_len_mask |= lbit;
            }

            self.nodes += 1;
            if self.check_limits() {
                return;
            }

            let len_c = self.col_lens[c];
            let (off, new_left_off, new_right_off, slot_idx, next_left_idx, next_right_idx) =
                if use_left {
                    (
                        left_off,
                        left_off + len_c,
                        right_off,
                        left_idx,
                        left_idx + 1,
                        right_idx,
                    )
                } else {
                    (
                        right_off - len_c,
                        left_off,
                        right_off - len_c,
                        right_idx,
                        left_idx,
                        right_idx.wrapping_sub(1),
                    )
                };

            let mut undo_idx = [0usize; 20];
            let mut undo_val = [0u8; 20];
            let mut undo_len = 0usize;
            let mut ok = true;

            for &(res_u8, req_k) in &self.constraints[c][off] {
                let res = res_u8 as usize;
                let cur = self.key_res[res];
                if cur == UNSET {
                    self.key_res[res] = req_k;
                    undo_idx[undo_len] = res;
                    undo_val[undo_len] = req_k;
                    undo_len += 1;
                } else if cur != req_k {
                    ok = false;
                    break;
                }
            }

            if ok {
                let next_mask = unused_mask ^ (1u32 << c);
                if next_mask == 0 {
                    self.perm[slot_idx] = c;
                    self.dfs(
                        next_left_idx,
                        next_right_idx,
                        new_left_off,
                        new_right_off,
                        0,
                        dom,
                    );
                } else {
                    let mut new_dom = *dom;
                    let mut fc_ok = true;
                    let mut any_left = false;
                    let mut any_right = false;
                    let mut um = next_mask;
                    while um != 0 {
                        let u = um.trailing_zeros() as usize;
                        um &= um - 1;
                        let mut du = new_dom[u];
                        for k in 0..undo_len {
                            let idx = (undo_idx[k] * 26 + undo_val[k] as usize) * w + u;
                            du &= self.compat_mask[idx];
                        }
                        let len_u = self.col_lens[u];
                        if new_left_off + len_u > new_right_off {
                            fc_ok = false;
                            break;
                        }
                        let hi = new_right_off - len_u;
                        du &= range_mask(new_left_off, hi);
                        if du == 0 {
                            fc_ok = false;
                            break;
                        }
                        new_dom[u] = du;
                        if ((du >> new_left_off) & 1) != 0 {
                            any_left = true;
                        }
                        if ((du >> hi) & 1) != 0 {
                            any_right = true;
                        }
                    }

                    if fc_ok && any_left && any_right {
                        self.perm[slot_idx] = c;
                        self.dfs(
                            next_left_idx,
                            next_right_idx,
                            new_left_off,
                            new_right_off,
                            next_mask,
                            &new_dom,
                        );
                    } else {
                        self.fc_prunes += 1;
                    }
                }
            }

            for k in 0..undo_len {
                self.key_res[undo_idx[k]] = UNSET;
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
    assert!(n < 127, "u128 bitmask requires n < 127");
    assert!(job.w <= 16, "fixed arrays require w <= 16");
    let w = job.w;
    let p = job.period;
    let cols = build_amsco_cols(w, job.start_size, job.is_chk, n);
    let col_lens: Vec<usize> = cols.iter().map(|v| v.len()).collect();
    let ct_vals = if job.is_kry { ct_kry } else { ct_std };
    let crib_vals = if job.is_kry { crib_kry } else { crib_std };

    let mut constraints: Vec<Vec<Vec<(u8, u8)>>> = vec![vec![Vec::new(); n + 1]; w];
    let mut base_dom: [u128; 16] = [0u128; 16];
    let mut zero_crib: Vec<bool> = vec![false; w];

    for c in 0..w {
        let len_c = col_lens[c];
        let max_off = n - len_c;
        if job.is_fwd {
            let mut has_crib = false;
            for &pt_pos in &cols[c] {
                if crib_vals[pt_pos] != UNSET {
                    has_crib = true;
                    break;
                }
            }
            zero_crib[c] = !has_crib;
        }

        for off in 0..=max_off {
            let mut seen = [UNSET; 20];
            let mut ok = true;
            let mut list: Vec<(u8, u8)> = Vec::new();

            if job.is_fwd {
                for (local_idx, &pt_pos) in cols[c].iter().enumerate() {
                    let pt_val = crib_vals[pt_pos];
                    if pt_val != UNSET {
                        let j = off + local_idx;
                        let res = if job.is_sub_trans { pt_pos % p } else { j % p };
                        let rk = req_key_val(ct_vals[j], pt_val, job.is_vig);
                        if seen[res] == UNSET {
                            seen[res] = rk;
                            list.push((res as u8, rk));
                        } else if seen[res] != rk {
                            ok = false;
                            break;
                        }
                    }
                }
            } else {
                for local_idx in 0..len_c {
                    let pt_pos = off + local_idx;
                    let pt_val = crib_vals[pt_pos];
                    if pt_val != UNSET {
                        let out_pos = cols[c][local_idx];
                        let res = if job.is_sub_trans {
                            pt_pos % p
                        } else {
                            out_pos % p
                        };
                        let rk = req_key_val(ct_vals[out_pos], pt_val, job.is_vig);
                        if seen[res] == UNSET {
                            seen[res] = rk;
                            list.push((res as u8, rk));
                        } else if seen[res] != rk {
                            ok = false;
                            break;
                        }
                    }
                }
            }

            if ok {
                base_dom[c] |= 1u128 << off;
                constraints[c][off] = list;
            }
        }
    }

    // If any column has empty base_dom, immediate UNSAT
    for c in 0..w {
        if base_dom[c] == 0 {
            return JobResult {
                job,
                status: "UNSAT",
                cap_reason: "none",
                nodes: 0,
                fc_prunes: 1,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                solution_count: 0,
                solutions: Vec::new(),
            };
        }
    }

    // Build compat_mask[(res * 26 + val) * w + c]
    let mut compat_mask: Vec<u128> = vec![0u128; p * 26 * w];
    for res in 0..p {
        for val in 0..26 {
            let base_idx = (res * 26 + val) * w;
            for c in 0..w {
                compat_mask[base_idx + c] = base_dom[c];
            }
        }
    }

    for c in 0..w {
        let max_off = n - col_lens[c];
        for off in 0..=max_off {
            if ((base_dom[c] >> off) & 1) == 0 {
                continue;
            }
            let bit = 1u128 << off;
            for &(res_u8, rk) in &constraints[c][off] {
                let res = res_u8 as usize;
                for val in 0..26u8 {
                    if val != rk {
                        compat_mask[(res * 26 + val as usize) * w + c] &= !bit;
                    }
                }
            }
        }
    }

    let mut state = SearchState {
        w,
        period: p,
        is_fwd: job.is_fwd,
        col_lens: &col_lens,
        zero_crib: &zero_crib,
        constraints: &constraints,
        compat_mask: &compat_mask,
        key_res: [UNSET; 20],
        perm: [0usize; 20],
        nodes: 0,
        fc_prunes: 0,
        max_nodes,
        case_deadline,
        global_deadline,
        aborted: false,
        cap_reason: "none",
        stop_on_first_sat,
        stopped_on_sat: false,
        solution_count: 0,
        solutions: Vec::new(),
    };

    let full_mask = (1u32 << w) - 1;
    state.dfs(0, w - 1, 0, n, full_mask, &base_dom);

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
        fc_prunes: state.fc_prunes,
        elapsed_ms,
        solution_count: state.solution_count,
        solutions: state.solutions,
    }
}

fn format_job_json(res: &JobResult) -> String {
    let mut s = String::new();
    s.push_str("{");
    s.push_str(&format!("\"w\":{},", res.job.w));
    s.push_str(&format!("\"start_size\":{},", res.job.start_size));
    s.push_str(&format!(
        "\"grid_mode\":\"{}\",",
        if res.job.is_chk { "chk" } else { "seq" }
    ));
    s.push_str(&format!(
        "\"dir\":\"{}\",",
        if res.job.is_fwd { "fwd" } else { "inv" }
    ));
    s.push_str(&format!(
        "\"order\":\"{}\",",
        if res.job.is_sub_trans {
            "Sub->Trans"
        } else {
            "Trans->Sub"
        }
    ));
    s.push_str(&format!(
        "\"alphabet\":\"{}\",",
        if res.job.is_kry { "KRYPTOS" } else { "STD" }
    ));
    s.push_str(&format!(
        "\"sub_mode\":\"{}\",",
        if res.job.is_vig { "Vig/VarBeau" } else { "Beau" }
    ));
    s.push_str(&format!("\"period\":{},", res.job.period));
    s.push_str(&format!("\"status\":\"{}\",", res.status));
    s.push_str(&format!("\"cap_reason\":\"{}\",", res.cap_reason));
    s.push_str(&format!("\"nodes\":{},", res.nodes));
    s.push_str(&format!("\"fc_prunes\":{},", res.fc_prunes));
    s.push_str(&format!("\"elapsed_ms\":{:.3},", res.elapsed_ms));
    s.push_str(&format!("\"solution_count\":{},", res.solution_count));
    s.push_str("\"solutions\":[");
    for (si, sol) in res.solutions.iter().enumerate() {
        if si > 0 {
            s.push(',');
        }
        s.push_str("{\"perm\":[");
        for (pi, &pv) in sol.perm.iter().enumerate() {
            if pi > 0 {
                s.push(',');
            }
            s.push_str(&pv.to_string());
        }
        s.push_str("],\"key_res\":[");
        for (ki, &kv) in sol.key_res.iter().enumerate() {
            if ki > 0 {
                s.push(',');
            }
            if kv == UNSET {
                s.push_str("null");
            } else {
                s.push_str(&kv.to_string());
            }
        }
        s.push_str("]}");
    }
    s.push_str("]}");
    s
}

fn load_jobs_from_tsv(path: &str) -> Vec<Job> {
    let f = File::open(path).expect("Failed to open jobs TSV");
    let reader = BufReader::new(f);
    let mut jobs = Vec::new();
    for line_res in reader.lines() {
        let line = line_res.expect("Read line failed");
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("w\t") {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() < 8 {
            panic!("Malformed TSV line (expected 8 columns): {}", trimmed);
        }
        let is_chk = match parts[2] {
            "chk" => true,
            "seq" => false,
            other => panic!("Unknown grid_mode: {}", other),
        };
        let is_fwd = match parts[3] {
            "fwd" => true,
            "inv" => false,
            other => panic!("Unknown dir: {}", other),
        };
        let is_sub_trans = match parts[4] {
            "Sub->Trans" => true,
            "Trans->Sub" => false,
            other => panic!("Unknown order: {}", other),
        };
        let is_kry = match parts[5] {
            "KRYPTOS" => true,
            "STD" => false,
            other => panic!("Unknown alphabet: {}", other),
        };
        let is_vig = match parts[6] {
            "Vig" | "Vig/VarBeau" => true,
            "Beau" => false,
            other => panic!("Unknown sub_mode: {}", other),
        };
        jobs.push(Job {
            w: parts[0].parse().expect("w"),
            start_size: parts[1].parse().expect("start_size"),
            is_chk,
            is_fwd,
            is_sub_trans,
            is_kry,
            is_vig,
            period: parts[7].parse().expect("period"),
        });
    }
    jobs
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut jobs_file = String::new();
    let mut checkpoint_file = String::new();
    let mut ct_str = K4_CT.to_string();
    let mut crib_mask_arg = String::new();
    let mut threads: usize = 8;
    let mut max_nodes: u64 = 0;
    let mut max_ms: u64 = 0;
    let mut global_timeout_s: u64 = 0;
    let mut stop_on_first_sat: bool = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--jobs-file" => {
                i += 1;
                jobs_file = args[i].clone();
            }
            "--checkpoint" => {
                i += 1;
                checkpoint_file = args[i].clone();
            }
            "--ct" => {
                i += 1;
                ct_str = args[i].clone();
            }
            "--crib-mask" => {
                i += 1;
                crib_mask_arg = args[i].clone();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().expect("threads");
            }
            "--max-nodes" => {
                i += 1;
                max_nodes = args[i].parse().expect("max_nodes");
            }
            "--max-ms" => {
                i += 1;
                max_ms = args[i].parse().expect("max_ms");
            }
            "--global-timeout-s" => {
                i += 1;
                global_timeout_s = args[i].parse().expect("global_timeout_s");
            }
            "--count-all" => {
                stop_on_first_sat = false;
            }
            other => panic!("Unknown argument: {}", other),
        }
        i += 1;
    }

    assert!(!jobs_file.is_empty(), "--jobs-file is required");
    let jobs = load_jobs_from_tsv(&jobs_file);

    let n = ct_str.len();
    let ct_std: Vec<u8> = ct_str
        .bytes()
        .map(|b| alpha_index(STD_ALPHA, b))
        .collect();
    let ct_kry: Vec<u8> = ct_str
        .bytes()
        .map(|b| alpha_index(KRY_ALPHA, b))
        .collect();

    let mut crib_std = vec![UNSET; n];
    let mut crib_kry = vec![UNSET; n];
    if !crib_mask_arg.is_empty() {
        assert_eq!(crib_mask_arg.len(), n, "crib_mask length must match ct");
        for (pos, b) in crib_mask_arg.bytes().enumerate() {
            if b != b'?' {
                crib_std[pos] = alpha_index(STD_ALPHA, b);
                crib_kry[pos] = alpha_index(KRY_ALPHA, b);
            }
        }
    } else {
        for (off, b) in CRIB1_STR.bytes().enumerate() {
            crib_std[CRIB1_START + off] = alpha_index(STD_ALPHA, b);
            crib_kry[CRIB1_START + off] = alpha_index(KRY_ALPHA, b);
        }
        for (off, b) in CRIB2_STR.bytes().enumerate() {
            crib_std[CRIB2_START + off] = alpha_index(STD_ALPHA, b);
            crib_kry[CRIB2_START + off] = alpha_index(KRY_ALPHA, b);
        }
    }

    let t_start = Instant::now();
    let global_deadline = if global_timeout_s > 0 {
        Some(t_start + Duration::from_secs(global_timeout_s))
    } else {
        None
    };

    let jobs_arc = Arc::new(jobs);
    let next_idx = Arc::new(Mutex::new(0usize));
    let ckpt_writer: Option<Arc<Mutex<BufWriter<File>>>> = if !checkpoint_file.is_empty() {
        let f = File::create(&checkpoint_file).expect("create checkpoint file");
        Some(Arc::new(Mutex::new(BufWriter::new(f))))
    } else {
        None
    };
    let results_arc: Arc<Mutex<Vec<JobResult>>> = Arc::new(Mutex::new(Vec::new()));
    let ct_std_arc = Arc::new(ct_std);
    let ct_kry_arc = Arc::new(ct_kry);
    let crib_std_arc = Arc::new(crib_std);
    let crib_kry_arc = Arc::new(crib_kry);

    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let jobs_c = Arc::clone(&jobs_arc);
        let idx_c = Arc::clone(&next_idx);
        let ckpt_c = ckpt_writer.clone();
        let res_c = Arc::clone(&results_arc);
        let ct_std_c = Arc::clone(&ct_std_arc);
        let ct_kry_c = Arc::clone(&ct_kry_arc);
        let crib_std_c = Arc::clone(&crib_std_arc);
        let crib_kry_c = Arc::clone(&crib_kry_arc);

        handles.push(thread::spawn(move || loop {
            let my_idx = {
                let mut g = idx_c.lock().unwrap();
                if *g >= jobs_c.len() {
                    break;
                }
                let cur = *g;
                *g += 1;
                cur
            };
            let res = run_job(
                jobs_c[my_idx].clone(),
                &ct_std_c,
                &ct_kry_c,
                &crib_std_c,
                &crib_kry_c,
                max_nodes,
                max_ms,
                stop_on_first_sat,
                global_deadline,
            );
            let line = format_job_json(&res);
            if let Some(ref w) = ckpt_c {
                let mut wg = w.lock().unwrap();
                writeln!(wg, "{}", line).unwrap();
                wg.flush().unwrap();
            } else {
                println!("{}", line);
            }
            res_c.lock().unwrap().push(res);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let results = results_arc.lock().unwrap();
    let total = results.len();
    let sat = results.iter().filter(|r| r.status.starts_with("SAT")).count();
    let unsat = results.iter().filter(|r| r.status == "UNSAT").count();
    let unk = results.iter().filter(|r| r.status == "UNKNOWN").count();
    let total_nodes: u64 = results.iter().map(|r| r.nodes).sum();
    let total_prunes: u64 = results.iter().map(|r| r.fc_prunes).sum();
    let wall_s = t_start.elapsed().as_secs_f64();

    eprintln!(
        "DONE total={} SAT={} UNSAT={} UNKNOWN={} nodes={} fc_prunes={} wall_s={:.3}",
        total, sat, unsat, unk, total_nodes, total_prunes, wall_s
    );
}
