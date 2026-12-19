use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const K4_CT: &str = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const STD_ALPHA: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const UNSET: u8 = 255;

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
    status: &'static str,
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

/// Check if remaining columns (bitmask `rem_mask`) can be partitioned into
/// R_pre (sum == target_a), R_mid (sum == target_b), R_post (rest).
/// If so, returns Some((pre_cols, mid_cols, post_cols)).
fn find_partition(
    rem_mask: u32,
    col_lens: &[usize],
    target_a: usize,
    target_b: usize,
) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let mut rem_cols: Vec<usize> = Vec::with_capacity(16);
    let mut m = rem_mask;
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        m &= m - 1;
        rem_cols.push(c);
    }

    // Group by distinct lengths for ultra-fast bucket search
    let mut distinct_lens: [usize; 8] = [0; 8];
    let mut counts: [usize; 8] = [0; 8];
    let mut buckets: [Vec<usize>; 8] = Default::default();
    let mut num_b = 0usize;
    for &c in &rem_cols {
        let l = col_lens[c];
        let mut found = None;
        for bi in 0..num_b {
            if distinct_lens[bi] == l {
                found = Some(bi);
                break;
            }
        }
        if let Some(bi) = found {
            counts[bi] += 1;
            buckets[bi].push(c);
        } else {
            distinct_lens[num_b] = l;
            counts[num_b] = 1;
            buckets[num_b].push(c);
            num_b += 1;
        }
    }

    let mut take_a = [0usize; 8];
    let mut take_b = [0usize; 8];

    fn rec(
        bi: usize,
        num_b: usize,
        distinct_lens: &[usize; 8],
        counts: &[usize; 8],
        rem_a: usize,
        rem_b: usize,
        take_a: &mut [usize; 8],
        take_b: &mut [usize; 8],
    ) -> bool {
        if bi == num_b {
            return rem_a == 0 && rem_b == 0;
        }
        let l = distinct_lens[bi];
        let cnt = counts[bi];
        let max_a = cnt.min(rem_a / l);
        for a in 0..=max_a {
            let na = rem_a - a * l;
            let max_b = (cnt - a).min(rem_b / l);
            for b in 0..=max_b {
                let nb = rem_b - b * l;
                take_a[bi] = a;
                take_b[bi] = b;
                if rec(bi + 1, num_b, distinct_lens, counts, na, nb, take_a, take_b) {
                    return true;
                }
            }
        }
        false
    }

    if rec(
        0,
        num_b,
        &distinct_lens,
        &counts,
        target_a,
        target_b,
        &mut take_a,
        &mut take_b,
    ) {
        let mut pre = Vec::new();
        let mut mid = Vec::new();
        let mut post = Vec::new();
        for bi in 0..num_b {
            let a = take_a[bi];
            let b = take_b[bi];
            for (idx, &c) in buckets[bi].iter().enumerate() {
                if idx < a {
                    pre.push(c);
                } else if idx < a + b {
                    mid.push(c);
                } else {
                    post.push(c);
                }
            }
        }
        Some((pre, mid, post))
    } else {
        None
    }
}

/// Fast existence check for subset sum `target` from `rem_mask`.
#[inline]
fn can_make_sum(rem_mask: u32, col_lens: &[usize], target: usize) -> bool {
    let mut dp: u128 = 1u128;
    let mut m = rem_mask;
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        m &= m - 1;
        dp |= dp << col_lens[c];
    }
    ((dp >> target) & 1) != 0
}

struct WindowSolver<'a> {
    n: usize,
    w: usize,
    period: usize,
    c1_start: usize,
    c1_end: usize, // inclusive
    c2_start: usize,
    c2_end: usize, // inclusive
    col_lens: &'a [usize],
    valid_off: &'a [u128],
    constraints: &'a [Vec<Vec<(u8, u8)>>],
    key_res: [u8; 20],
    s1: [usize; 16],
    s1_len: usize,
    s2: [usize; 16],
    s2_len: usize,
    nodes: u64,
    stopped_on_sat: bool,
    solution_count: u64,
    solutions: Vec<Solution>,
}

impl<'a> WindowSolver<'a> {
    fn dfs_s2(
        &mut self,
        start1: usize,
        end1: usize,
        start2: usize,
        cur_off: usize,
        unused_mask: u32,
    ) {
        if self.stopped_on_sat {
            return;
        }
        if cur_off > self.c2_end {
            // S2 covers [c2_start..=c2_end]. Check partition of unused_mask into
            // pre (sum=start1), mid (sum=start2 - end1), post (sum=n - cur_off).
            if let Some((pre, mid, post)) =
                find_partition(unused_mask, self.col_lens, start1, start2 - end1)
            {
                let mut perm = Vec::with_capacity(self.w);
                perm.extend_from_slice(&pre);
                perm.extend_from_slice(&self.s1[..self.s1_len]);
                perm.extend_from_slice(&mid);
                perm.extend_from_slice(&self.s2[..self.s2_len]);
                perm.extend_from_slice(&post);
                debug_assert_eq!(perm.len(), self.w);
                self.solution_count += 1;
                self.solutions.push(Solution {
                    perm,
                    key_res: self.key_res[..self.period].to_vec(),
                });
                self.stopped_on_sat = true;
            }
            return;
        }

        let mut m = unused_mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            let next_off = cur_off + self.col_lens[c];
            if next_off > self.n {
                continue;
            }
            if ((self.valid_off[c] >> cur_off) & 1) == 0 {
                continue;
            }
            self.nodes += 1;

            let mut undo_idx = [0usize; 20];
            let mut undo_len = 0usize;
            let mut ok = true;
            for &(res_u8, rk) in &self.constraints[c][cur_off] {
                let res = res_u8 as usize;
                let cur = self.key_res[res];
                if cur == UNSET {
                    self.key_res[res] = rk;
                    undo_idx[undo_len] = res;
                    undo_len += 1;
                } else if cur != rk {
                    ok = false;
                    break;
                }
            }

            if ok {
                self.s2[self.s2_len] = c;
                self.s2_len += 1;
                self.dfs_s2(start1, end1, start2, next_off, unused_mask ^ (1u32 << c));
                self.s2_len -= 1;
            }

            for k in 0..undo_len {
                self.key_res[undo_idx[k]] = UNSET;
            }
            if self.stopped_on_sat {
                return;
            }
        }
    }

    fn start_s2(&mut self, start1: usize, end1: usize, unused_mask: u32) {
        // First, check if start1 is achievable from unused_mask at all
        if !can_make_sum(unused_mask, self.col_lens, start1) {
            return;
        }
        // Choose first column c of S2 and its offset start2 <= c2_start with start2 + len[c] > c2_start
        // and start2 >= end1
        let mut m = unused_mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            let len_c = self.col_lens[c];
            let lo = (self.c2_start + 1).saturating_sub(len_c).max(end1);
            let hi = self.c2_start.min(self.n - len_c);
            for start2 in lo..=hi {
                if ((self.valid_off[c] >> start2) & 1) == 0 {
                    continue;
                }
                // Quick check: gap (start2 - end1) must be achievable from unused_mask ^ (1<<c)
                let rem1 = unused_mask ^ (1u32 << c);
                if !can_make_sum(rem1, self.col_lens, start2 - end1) {
                    continue;
                }
                self.nodes += 1;

                let mut undo_idx = [0usize; 20];
                let mut undo_len = 0usize;
                let mut ok = true;
                for &(res_u8, rk) in &self.constraints[c][start2] {
                    let res = res_u8 as usize;
                    let cur = self.key_res[res];
                    if cur == UNSET {
                        self.key_res[res] = rk;
                        undo_idx[undo_len] = res;
                        undo_len += 1;
                    } else if cur != rk {
                        ok = false;
                        break;
                    }
                }

                if ok {
                    self.s2[0] = c;
                    self.s2_len = 1;
                    self.dfs_s2(start1, end1, start2, start2 + len_c, rem1);
                    self.s2_len = 0;
                }

                for k in 0..undo_len {
                    self.key_res[undo_idx[k]] = UNSET;
                }
                if self.stopped_on_sat {
                    return;
                }
            }
        }
    }

    fn dfs_s1(&mut self, start1: usize, cur_off: usize, unused_mask: u32) {
        if self.stopped_on_sat {
            return;
        }
        if cur_off > self.c1_end {
            // S1 covers [c1_start..=c1_end]. Must not overlap c2_start!
            if cur_off <= self.c2_start {
                self.start_s2(start1, cur_off, unused_mask);
            }
            return;
        }

        let mut m = unused_mask;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            m &= m - 1;
            let next_off = cur_off + self.col_lens[c];
            if next_off > self.c2_start {
                continue;
            }
            if ((self.valid_off[c] >> cur_off) & 1) == 0 {
                continue;
            }
            self.nodes += 1;

            let mut undo_idx = [0usize; 20];
            let mut undo_len = 0usize;
            let mut ok = true;
            for &(res_u8, rk) in &self.constraints[c][cur_off] {
                let res = res_u8 as usize;
                let cur = self.key_res[res];
                if cur == UNSET {
                    self.key_res[res] = rk;
                    undo_idx[undo_len] = res;
                    undo_len += 1;
                } else if cur != rk {
                    ok = false;
                    break;
                }
            }

            if ok {
                self.s1[self.s1_len] = c;
                self.s1_len += 1;
                self.dfs_s1(start1, next_off, unused_mask ^ (1u32 << c));
                self.s1_len -= 1;
            }

            for k in 0..undo_len {
                self.key_res[undo_idx[k]] = UNSET;
            }
            if self.stopped_on_sat {
                return;
            }
        }
    }

    fn run(&mut self) {
        let full_mask = (1u32 << self.w) - 1;
        for c in 0..self.w {
            let len_c = self.col_lens[c];
            let lo = (self.c1_start + 1).saturating_sub(len_c);
            let hi = self.c1_start.min(self.n - len_c);
            for start1 in lo..=hi {
                if ((self.valid_off[c] >> start1) & 1) == 0 {
                    continue;
                }
                let rem1 = full_mask ^ (1u32 << c);
                if !can_make_sum(rem1, self.col_lens, start1) {
                    continue;
                }
                self.nodes += 1;

                let mut undo_idx = [0usize; 20];
                let mut undo_len = 0usize;
                let mut ok = true;
                for &(res_u8, rk) in &self.constraints[c][start1] {
                    let res = res_u8 as usize;
                    let cur = self.key_res[res];
                    if cur == UNSET {
                        self.key_res[res] = rk;
                        undo_idx[undo_len] = res;
                        undo_len += 1;
                    } else if cur != rk {
                        ok = false;
                        break;
                    }
                }

                if ok {
                    self.s1[0] = c;
                    self.s1_len = 1;
                    self.dfs_s1(start1, start1 + len_c, rem1);
                    self.s1_len = 0;
                }

                for k in 0..undo_len {
                    self.key_res[undo_idx[k]] = UNSET;
                }
                if self.stopped_on_sat {
                    return;
                }
            }
        }
    }
}

fn run_inv_job(
    job: Job,
    ct_std: &[u8],
    ct_kry: &[u8],
    crib_std: &[u8],
    crib_kry: &[u8],
    c1_start: usize,
    c1_end: usize,
    c2_start: usize,
    c2_end: usize,
) -> JobResult {
    let t0 = Instant::now();
    let n = ct_std.len();
    let w = job.w;
    let p = job.period;
    let cols = build_amsco_cols(w, job.start_size, job.is_chk, n);
    let col_lens: Vec<usize> = cols.iter().map(|v| v.len()).collect();
    let max_len = *col_lens.iter().max().unwrap();
    assert!(
        c1_end + max_len < c2_start,
        "Crib intervals must be separated by > max_col_len"
    );

    let ct_vals = if job.is_kry { ct_kry } else { ct_std };
    let crib_vals = if job.is_kry { crib_kry } else { crib_std };

    let mut constraints: Vec<Vec<Vec<(u8, u8)>>> = vec![vec![Vec::new(); n + 1]; w];
    let mut valid_off: Vec<u128> = vec![0u128; w];

    for c in 0..w {
        let len_c = col_lens[c];
        let max_off = n - len_c;
        for off in 0..=max_off {
            let mut seen = [UNSET; 20];
            let mut ok = true;
            let mut list: Vec<(u8, u8)> = Vec::new();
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
            if ok {
                valid_off[c] |= 1u128 << off;
                constraints[c][off] = list;
            }
        }
    }

    let mut solver = WindowSolver {
        n,
        w,
        period: p,
        c1_start,
        c1_end,
        c2_start,
        c2_end,
        col_lens: &col_lens,
        valid_off: &valid_off,
        constraints: &constraints,
        key_res: [UNSET; 20],
        s1: [0; 16],
        s1_len: 0,
        s2: [0; 16],
        s2_len: 0,
        nodes: 0,
        stopped_on_sat: false,
        solution_count: 0,
        solutions: Vec::new(),
    };
    solver.run();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let status = if solver.solution_count > 0 {
        "SAT_FIRST"
    } else {
        "UNSAT"
    };
    JobResult {
        job,
        status,
        nodes: solver.nodes,
        elapsed_ms,
        solution_count: solver.solution_count,
        solutions: solver.solutions,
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
    s.push_str("\"dir\":\"inv\",");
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
    s.push_str("\"cap_reason\":\"none\",");
    s.push_str(&format!("\"nodes\":{},", res.nodes));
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

fn load_inv_jobs(path: &str) -> Vec<Job> {
    let f = File::open(path).expect("open jobs TSV");
    let reader = BufReader::new(f);
    let mut jobs = Vec::new();
    for line in reader.lines().map(|l| l.unwrap()) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("w\t") {
            continue;
        }
        let p: Vec<&str> = t.split('\t').collect();
        if p[3] != "inv" {
            continue;
        }
        let is_chk = match p[2] {
            "chk" => true,
            "seq" => false,
            other => panic!("Unknown grid_mode: {}", other),
        };
        let is_sub_trans = match p[4] {
            "Sub->Trans" => true,
            "Trans->Sub" => false,
            other => panic!("Unknown order: {}", other),
        };
        let is_kry = match p[5] {
            "KRYPTOS" => true,
            "STD" => false,
            other => panic!("Unknown alphabet: {}", other),
        };
        let is_vig = match p[6] {
            "Vig" | "Vig/VarBeau" => true,
            "Beau" => false,
            other => panic!("Unknown sub_mode: {}", other),
        };
        jobs.push(Job {
            w: p[0].parse().unwrap(),
            start_size: p[1].parse().unwrap(),
            is_chk,
            is_sub_trans,
            is_kry,
            is_vig,
            period: p[7].parse().unwrap(),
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
    let mut c1_start: usize = 21;
    let mut c1_end: usize = 33;
    let mut c2_start: usize = 63;
    let mut c2_end: usize = 73;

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
                threads = args[i].parse().unwrap();
            }
            "--c1" => {
                i += 1;
                let sp: Vec<&str> = args[i].split(':').collect();
                c1_start = sp[0].parse().unwrap();
                c1_end = sp[1].parse().unwrap();
            }
            "--c2" => {
                i += 1;
                let sp: Vec<&str> = args[i].split(':').collect();
                c2_start = sp[0].parse().unwrap();
                c2_end = sp[1].parse().unwrap();
            }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let jobs = load_inv_jobs(&jobs_file);
    let n = ct_str.len();
    let ct_std: Vec<u8> = ct_str.bytes().map(|b| alpha_index(STD_ALPHA, b)).collect();
    let ct_kry: Vec<u8> = ct_str.bytes().map(|b| alpha_index(KRY_ALPHA, b)).collect();

    let mut crib_std = vec![UNSET; n];
    let mut crib_kry = vec![UNSET; n];
    if !crib_mask_arg.is_empty() {
        for (pos, b) in crib_mask_arg.bytes().enumerate() {
            if b != b'?' {
                crib_std[pos] = alpha_index(STD_ALPHA, b);
                crib_kry[pos] = alpha_index(KRY_ALPHA, b);
            }
        }
    } else {
        for (off, b) in "EASTNORTHEAST".bytes().enumerate() {
            crib_std[21 + off] = alpha_index(STD_ALPHA, b);
            crib_kry[21 + off] = alpha_index(KRY_ALPHA, b);
        }
        for (off, b) in "BERLINCLOCK".bytes().enumerate() {
            crib_std[63 + off] = alpha_index(STD_ALPHA, b);
            crib_kry[63 + off] = alpha_index(KRY_ALPHA, b);
        }
    }

    let t_start = Instant::now();
    let jobs_arc = Arc::new(jobs);
    let next_idx = Arc::new(Mutex::new(0usize));
    let ckpt_writer: Option<Arc<Mutex<BufWriter<File>>>> = if !checkpoint_file.is_empty() {
        let f = File::create(&checkpoint_file).expect("create checkpoint");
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
            let res = run_inv_job(
                jobs_c[my_idx].clone(),
                &ct_std_c,
                &ct_kry_c,
                &crib_std_c,
                &crib_kry_c,
                c1_start,
                c1_end,
                c2_start,
                c2_end,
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
    let total_nodes: u64 = results.iter().map(|r| r.nodes).sum();
    let wall_s = t_start.elapsed().as_secs_f64();
    eprintln!(
        "INV_WINDOW DONE total={} SAT={} UNSAT={} nodes={} wall_s={:.3}",
        total, sat, unsat, total_nodes, wall_s
    );
}
