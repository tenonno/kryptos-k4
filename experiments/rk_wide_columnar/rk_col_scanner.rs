use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const N: usize = 97;
const CRIB_INDICES: [usize; 24] = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, // EASTNORTHEAST (0..13)
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,         // BERLINCLOCK   (13..24)
];

#[derive(Clone, Copy)]
struct SubModel {
    id: usize,
    ac: u8,
    ap: u8,
    ak: u8,
    sp: i32,
    sk: i32,
    d: u8,
}

impl SubModel {
    fn label(&self) -> String {
        let an = |x: u8| if x == 0 { "STD" } else { "KRY" };
        let sn = |s: i32| if s > 0 { "+" } else { "-" };
        format!(
            "C:{}_P:{}{}_K:{}{}_d{}",
            an(self.ac),
            sn(self.sp),
            an(self.ap),
            sn(self.sk),
            an(self.ak),
            self.d
        )
    }
}

#[derive(Clone)]
struct StreamItem {
    idx: usize,
    name: String,
    stride: usize,
    full_d26: bool,
    data: Vec<u8>,
}

#[derive(Clone)]
struct WidthMeta {
    w: usize,
    q: usize,
    r: usize,
    col_len: [usize; 14],
    // Valid starting offsets in B[0..97]: pos = a*(q+1) + b*q
    valid_offsets: Vec<usize>,
    // For each input column c in 0..w: list of (row_idx, crib_slot_0_to_23)
    col_cribs: Vec<Vec<(usize, usize)>>,
    // Columns sorted by descending number of cribs for fast Fail-First pruning in Phi1
    col_order_by_cribs: Vec<usize>,
    // Precomputed popcount/len lookup for bitmask 0..(1<<w): start offset in B
    mask_offset: Vec<u8>,
}

impl WidthMeta {
    fn new(w: usize) -> Self {
        let q = N / w;
        let r = N % w;
        let mut col_len = [0usize; 14];
        for c in 0..w {
            col_len[c] = if c < r { q + 1 } else { q };
        }
        let mut valid_offsets = Vec::new();
        for a in 0..=r {
            for b in 0..=(w - r) {
                if a + b < w {
                    valid_offsets.push(a * (q + 1) + b * q);
                }
            }
        }
        valid_offsets.sort_unstable();
        valid_offsets.dedup();

        let mut col_cribs = vec![Vec::new(); w];
        for (q_idx, &p_pos) in CRIB_INDICES.iter().enumerate() {
            let row = p_pos / w;
            let col = p_pos % w;
            col_cribs[col].push((row, q_idx));
        }
        let mut col_order_by_cribs: Vec<usize> = (0..w).collect();
        col_order_by_cribs.sort_by_key(|&c| std::cmp::Reverse(col_cribs[c].len()));

        let n_masks = 1usize << w;
        let mut mask_offset = vec![0u8; n_masks];
        for mask in 1..n_masks {
            let lsb = mask.trailing_zeros() as usize;
            mask_offset[mask] = mask_offset[mask & (mask - 1)] + (col_len[lsb] as u8);
        }

        WidthMeta {
            w,
            q,
            r,
            col_len,
            valid_offsets,
            col_cribs,
            col_order_by_cribs,
            mask_offset,
        }
    }
}

/// Forward columnar transposition: read input A row-by-row into width w, output columns in order `pi`
/// (`pi[s]` is the column index placed at output slot `s`).
fn apply_fwd_col(a: &[u8; N], w: usize, pi: &[usize]) -> [u8; N] {
    let q = N / w;
    let r = N % w;
    let mut out = [0u8; N];
    let mut pos = 0usize;
    for &c in pi.iter().take(w) {
        let clen = if c < r { q + 1 } else { q };
        for row in 0..clen {
            out[pos] = a[row * w + c];
            pos += 1;
        }
    }
    debug_assert_eq!(pos, N);
    out
}

/// Phi1(A_crib24, B_full97, wm):
/// Does there exist `pi` in S_w such that B == T_{w, pi}^fwd(A), where A is constrained at the 24 crib indices?
/// Returns Some(pi) if satisfiable, None otherwise.
fn solve_phi1(a_crib24: &[u8; 24], b_full: &[u8; N], wm: &WidthMeta) -> Option<Vec<usize>> {
    let w = wm.w;
    // Fast fail-first check: every column with >= 1 crib must match at least one valid starting offset in B!
    for &c in &wm.col_order_by_cribs {
        let cribs = &wm.col_cribs[c];
        if cribs.is_empty() {
            break;
        }
        let clen = wm.col_len[c];
        let mut any_ok = false;
        for &off in &wm.valid_offsets {
            if off + clen > N {
                continue;
            }
            let mut ok = true;
            for &(row, q_idx) in cribs {
                if b_full[off + row] != a_crib24[q_idx] {
                    ok = false;
                    break;
                }
            }
            if ok {
                any_ok = true;
                break;
            }
        }
        if !any_ok {
            return None;
        }
    }

    // Build exact compatibility bitmask: compat[c] has bit `off` set (via index into 0..97)
    let mut compat = [0u128; 14];
    for c in 0..w {
        let clen = wm.col_len[c];
        let cribs = &wm.col_cribs[c];
        let mut bits = 0u128;
        for &off in &wm.valid_offsets {
            if off + clen <= N {
                let mut ok = true;
                for &(row, q_idx) in cribs {
                    if b_full[off + row] != a_crib24[q_idx] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    bits |= 1u128 << off;
                }
            }
        }
        if bits == 0 {
            return None;
        }
        compat[c] = bits;
    }

    // Exact bitmask DP over subsets `mask` of placed columns
    let full_mask = (1usize << w) - 1;
    let mut parent = vec![255u8; full_mask + 1];
    let mut reachable = vec![false; full_mask + 1];
    reachable[0] = true;

    for mask in 0..full_mask {
        if !reachable[mask] {
            continue;
        }
        let off = wm.mask_offset[mask] as usize;
        let off_bit = 1u128 << off;
        let mut rem = (!mask) & full_mask;
        while rem != 0 {
            let c = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if (compat[c] & off_bit) != 0 {
                let nxt = mask | (1usize << c);
                if !reachable[nxt] {
                    reachable[nxt] = true;
                    parent[nxt] = c as u8;
                }
            }
        }
    }

    if !reachable[full_mask] {
        return None;
    }
    let mut pi = vec![0usize; w];
    let mut cur = full_mask;
    for slot in (0..w).rev() {
        let c = parent[cur] as usize;
        pi[slot] = c;
        cur ^= 1usize << c;
    }
    Some(pi)
}

/// Phi2(A_full97, B_crib24, wm):
/// Does there exist `pi` in S_w such that B == T_{w, pi}^fwd(A), where A is fully known (97 chars)
/// and B is constrained at the 24 crib indices (21..34 and 63..74)?
fn solve_phi2(
    a_full: &[u8; N],
    b_crib_arr: &[u8; N], // 255 where unconstrained, 0..25 at the 24 crib positions
    wm: &WidthMeta,
) -> Option<Vec<usize>> {
    let w = wm.w;
    // Fast anchor filter: some column c placed at valid offset `off` must cover index 27 (inside 21..34)
    // AND some column c2 placed at valid offset `off2` must cover index 68 (inside 63..74)!
    let mut cover_27 = false;
    'chk27: for c in 0..w {
        let clen = wm.col_len[c];
        for &off in &wm.valid_offsets {
            if off <= 27 && 27 < off + clen && off + clen <= N {
                let mut ok = true;
                for row in 0..clen {
                    let want = b_crib_arr[off + row];
                    if want != 255 && a_full[row * w + c] != want {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    cover_27 = true;
                    break 'chk27;
                }
            }
        }
    }
    if !cover_27 {
        return None;
    }

    let mut cover_68 = false;
    'chk68: for c in 0..w {
        let clen = wm.col_len[c];
        for &off in &wm.valid_offsets {
            if off <= 68 && 68 < off + clen && off + clen <= N {
                let mut ok = true;
                for row in 0..clen {
                    let want = b_crib_arr[off + row];
                    if want != 255 && a_full[row * w + c] != want {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    cover_68 = true;
                    break 'chk68;
                }
            }
        }
    }
    if !cover_68 {
        return None;
    }

    // Build exact compatibility bitmask for all (c, valid_offset)
    let mut compat = [0u128; 14];
    for c in 0..w {
        let clen = wm.col_len[c];
        let mut bits = 0u128;
        for &off in &wm.valid_offsets {
            if off + clen <= N {
                let mut ok = true;
                for row in 0..clen {
                    let want = b_crib_arr[off + row];
                    if want != 255 && a_full[row * w + c] != want {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    bits |= 1u128 << off;
                }
            }
        }
        if bits == 0 {
            return None;
        }
        compat[c] = bits;
    }

    let full_mask = (1usize << w) - 1;
    let mut parent = vec![255u8; full_mask + 1];
    let mut reachable = vec![false; full_mask + 1];
    reachable[0] = true;

    for mask in 0..full_mask {
        if !reachable[mask] {
            continue;
        }
        let off = wm.mask_offset[mask] as usize;
        let off_bit = 1u128 << off;
        let mut rem = (!mask) & full_mask;
        while rem != 0 {
            let c = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if (compat[c] & off_bit) != 0 {
                let nxt = mask | (1usize << c);
                if !reachable[nxt] {
                    reachable[nxt] = true;
                    parent[nxt] = c as u8;
                }
            }
        }
    }

    if !reachable[full_mask] {
        return None;
    }
    let mut pi = vec![0usize; w];
    let mut cur = full_mask;
    for slot in (0..w).rev() {
        let c = parent[cur] as usize;
        pi[slot] = c;
        cur ^= 1usize << c;
    }
    Some(pi)
}

fn next_perm(a: &mut [usize]) -> bool {
    if a.len() < 2 {
        return false;
    }
    let mut i = a.len() - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = a.len() - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

fn self_test_small_bruteforce_oracle(metas: &[WidthMeta]) {
    let mut rng_state = 0x4b34_2026_1208_u64;
    let mut rnd = || -> usize {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state as usize
    };

    for &w in &[2usize, 3, 4, 5] {
        let wm = &metas[w - 2];
        for trial in 0..60 {
            let mut a_full = [0u8; N];
            for x in a_full.iter_mut() {
                *x = (rnd() % 26) as u8;
            }
            let mut true_pi: Vec<usize> = (0..w).collect();
            for i in (1..w).rev() {
                true_pi.swap(i, rnd() % (i + 1));
            }
            let mut b_full = apply_fwd_col(&a_full, w, &true_pi);
            // Half the trials are planted SAT, half are corrupted/random UNSAT
            if trial % 2 == 1 {
                for x in b_full.iter_mut() {
                    *x = (rnd() % 26) as u8;
                }
            }

            let mut a_crib24 = [0u8; 24];
            let mut b_crib_arr = [255u8; N];
            for (qi, &p_idx) in CRIB_INDICES.iter().enumerate() {
                a_crib24[qi] = a_full[p_idx];
                b_crib_arr[p_idx] = b_full[p_idx];
            }

            // Brute-force all w! permutations for Phi1 and Phi2
            let mut perm: Vec<usize> = (0..w).collect();
            let mut bf_phi1 = false;
            let mut bf_phi2 = false;
            loop {
                // Phi1: does T_fwd(A_any_matching_crib24) == b_full?
                // Since T_fwd is a bijection, T_fwd(A) == b_full <=> A == T_fwd^{-1}(b_full)!
                // Wait: let's check directly via positions!
                let mut pos = 0usize;
                let mut ok1 = true;
                let mut ok2 = true;
                for &c in &perm {
                    let clen = wm.col_len[c];
                    for row in 0..clen {
                        let in_idx = row * w + c;
                        // Phi1 checks if in_idx is a crib pos: b_full[pos] == a_full[in_idx]
                        if let Ok(qi) = CRIB_INDICES.binary_search(&in_idx) {
                            if b_full[pos] != a_crib24[qi] {
                                ok1 = false;
                            }
                        }
                        // Phi2 checks if pos is a crib pos: a_full[in_idx] == b_crib_arr[pos]
                        if b_crib_arr[pos] != 255 && a_full[in_idx] != b_crib_arr[pos] {
                            ok2 = false;
                        }
                        pos += 1;
                    }
                }
                if ok1 {
                    bf_phi1 = true;
                }
                if ok2 {
                    bf_phi2 = true;
                }
                if !next_perm(&mut perm) {
                    break;
                }
            }

            let dp_phi1 = solve_phi1(&a_crib24, &b_full, wm);
            let dp_phi2 = solve_phi2(&a_full, &b_crib_arr, wm);
            assert_eq!(dp_phi1.is_some(), bf_phi1, "Phi1 oracle mismatch at w={}", w);
            assert_eq!(dp_phi2.is_some(), bf_phi2, "Phi2 oracle mismatch at w={}", w);
        }
    }
}

fn str_to_az(s: &str) -> Vec<u8> {
    s.bytes()
        .filter(|b| *b >= b'A' && *b <= b'Z')
        .map(|b| b - b'A')
        .collect()
}

fn rank_table(alpha_str: &str) -> [u8; 26] {
    let bytes = str_to_az(alpha_str);
    assert_eq!(bytes.len(), 26);
    let mut r = [255u8; 26];
    for (i, &b) in bytes.iter().enumerate() {
        r[b as usize] = i as u8;
    }
    r
}

#[inline]
fn mod26(x: i32) -> u8 {
    let r = x % 26;
    (if r < 0 { r + 26 } else { r }) as u8
}

fn build_sub_models(full_d26: bool) -> Vec<SubModel> {
    // Core triples:
    //  (0,0,0) = STD homogeneous
    //  (1,1,1) = KRYPTOS homogeneous
    //  (1,0,0) = Physical outer STD headers -> inner KRYPTOS body
    //  (0,1,0) = Physical Quagmire I style (C=STD, P=KRY, K=STD)
    //  (1,0,1) = Physical Quagmire II style (C=KRY, P=STD, K=KRY)
    //  (0,0,1), (0,1,1), (1,1,0) = remaining combinations
    let triples: &[(u8, u8, u8)] = if full_d26 {
        &[
            (0, 0, 0),
            (1, 1, 1),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
        ]
    } else {
        // For million-window book corpora at d=0: all homogeneous (STD, KRY) + physical header/body triples
        &[(0, 0, 0), (1, 1, 1), (1, 0, 0), (0, 1, 0), (1, 0, 1)]
    };
    let signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    let d_range = if full_d26 { 0..26u8 } else { 0..1u8 };
    let mut out = Vec::new();
    let mut id = 0usize;
    for &(ac, ap, ak) in triples {
        // For homogeneous (ac==ap==ak), (-1,-1) with d=0 is distinct from (+1,+1) because -r != r
        for &(sp, sk) in &signs {
            for d in d_range.clone() {
                out.push(SubModel { id, ac, ap, ak, sp, sk, d });
                id += 1;
            }
        }
    }
    out
}

fn load_streams(manifest_tsv: &str) -> Vec<StreamItem> {
    let f = File::open(manifest_tsv).expect("open manifest");
    let mut items = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let line = line.unwrap();
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        let name = parts[0].to_string();
        let stride: usize = parts[1].parse().unwrap();
        let full_d26: bool = parts[2].parse::<u8>().unwrap() != 0;
        let path = parts[3];
        let mut raw = String::new();
        File::open(path).expect("open stream").read_to_string(&mut raw).expect("read stream");
        let data = str_to_az(&raw);
        if data.len() >= N {
            items.push(StreamItem { idx, name, stride, full_d26, data });
        }
    }
    items
}

#[derive(Clone)]
struct ColHit {
    stream_name: String,
    offset: usize,
    key_orient: &'static str, // "fwd" or "rev"
    comp_order: &'static str, // "rk_then_trans" or "trans_then_rk"
    trans_dir: &'static str,  // "fwd" or "inv"
    w: usize,
    pi: Vec<usize>,
    model_label: String,
}

fn scan_single_ct(
    ct: &[u8; N],
    crib24: &[u8; 24],
    ranks: &[[u8; 26]; 2],
    alphas: &[[u8; 26]; 2],
    metas: &[WidthMeta],
    streams: &[StreamItem],
    models_d0: &[SubModel],
    models_d26: &[SubModel],
    threads: usize,
) -> (Vec<ColHit>, u64) {
    // Precompute crib histogram (in A-Z 0..25) and b_crib_arr (in A-Z 0..25)
    let mut crib_hist = [0u8; 26];
    let mut pt_crib_arr = [255u8; N];
    for (qi, &p_idx) in CRIB_INDICES.iter().enumerate() {
        crib_hist[crib24[qi] as usize] += 1;
        pt_crib_arr[p_idx] = crib24[qi];
    }

    // Build chunked work units across streams so 4 threads share load evenly
    struct WorkChunk {
        stream_idx: usize,
        start_off: usize,
        end_off: usize, // inclusive
    }
    let mut chunks = Vec::new();
    let chunk_win = 4096usize;
    for (si, s) in streams.iter().enumerate() {
        let max_off = s.data.len() - N;
        let step_bytes = chunk_win * s.stride;
        let mut cur = 0usize;
        while cur <= max_off {
            let end = (cur + step_bytes - s.stride).min(max_off);
            chunks.push(WorkChunk { stream_idx: si, start_off: cur, end_off: end });
            cur = end + s.stride;
        }
    }

    let chunks = Arc::new(chunks);
    let next_chunk = Arc::new(AtomicUsize::new(0));
    let hits_out: Arc<Mutex<Vec<ColHit>>> = Arc::new(Mutex::new(Vec::new()));
    let eval_counter = Arc::new(AtomicUsize::new(0));

    let ct_arc = Arc::new(*ct);
    let crib_arc = Arc::new(*crib24);
    let ranks_arc = Arc::new(*ranks);
    let alphas_arc = Arc::new(*alphas);
    let metas_arc = Arc::new(metas.to_vec());
    let streams_arc = Arc::new(streams.to_vec());
    let md0_arc = Arc::new(models_d0.to_vec());
    let md26_arc = Arc::new(models_d26.to_vec());

    // Ciphertext histogram for quick impossible-letter rejection in RK -> Trans!
    let mut ct_hist = [0u8; 26];
    for &ch in ct.iter() {
        ct_hist[ch as usize] += 1;
    }

    let mut handles = Vec::new();
    for _ in 0..threads {
        let chunks = Arc::clone(&chunks);
        let next_chunk = Arc::clone(&next_chunk);
        let hits_out = Arc::clone(&hits_out);
        let eval_counter = Arc::clone(&eval_counter);
        let ct = Arc::clone(&ct_arc);
        let crib = Arc::clone(&crib_arc);
        let ranks = Arc::clone(&ranks_arc);
        let alphas = Arc::clone(&alphas_arc);
        let metas = Arc::clone(&metas_arc);
        let streams = Arc::clone(&streams_arc);
        let md0 = Arc::clone(&md0_arc);
        let md26 = Arc::clone(&md26_arc);

        handles.push(thread::spawn(move || {
            let mut local_hits = Vec::new();
            let mut local_evals = 0usize;

            let mut m_full = [0u8; N];
            let mut m_hist = [0u8; 26];
            let mut m_crib24 = [0u8; 24];
            let mut m_crib_hist = [0u8; 26];
            let mut m_crib_arr = [255u8; N];

            // Precompute dec_table[mdl_id][c_ch][k_ch] -> p_ch and enc_table[mdl_id][p_ch][k_ch] -> c_ch
            // Actually even faster: build per-model 26x26 tables once per thread!
            let build_tables = |mdls: &[SubModel]| -> Vec<([[u8; 26]; 26], [[u8; 26]; 26])> {
                let mut vec_t = Vec::with_capacity(mdls.len());
                for mdl in mdls {
                    let rc = &ranks[mdl.ac as usize];
                    let rp = &ranks[mdl.ap as usize];
                    let rk = &ranks[mdl.ak as usize];
                    let ac_a = &alphas[mdl.ac as usize];
                    let ap_a = &alphas[mdl.ap as usize];
                    let mut enc_t = [[0u8; 26]; 26];
                    let mut dec_t = [[0u8; 26]; 26];
                    for ch1 in 0..26usize {
                        for k_ch in 0..26usize {
                            // enc(p_ch=ch1, k_ch) -> c_ch
                            let cv = mod26(mdl.sp * (rp[ch1] as i32) + mdl.sk * (rk[k_ch] as i32) + (mdl.d as i32));
                            enc_t[ch1][k_ch] = ac_a[cv as usize];
                            // dec(c_ch=ch1, k_ch) -> p_ch
                            let pv = mod26(mdl.sp * ((rc[ch1] as i32) - mdl.sk * (rk[k_ch] as i32) - (mdl.d as i32)));
                            dec_t[ch1][k_ch] = ap_a[pv as usize];
                        }
                    }
                    vec_t.push((enc_t, dec_t));
                }
                vec_t
            };
            let tables_d0 = build_tables(&md0);
            let tables_d26 = build_tables(&md26);

            loop {
                let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                if ci >= chunks.len() {
                    break;
                }
                let ch = &chunks[ci];
                let s = &streams[ch.stream_idx];
                let mdls = if s.full_d26 { &md26[..] } else { &md0[..] };
                let tbls = if s.full_d26 { &tables_d26[..] } else { &tables_d0[..] };
                let text = &s.data;

                let mut off = ch.start_off;
                while off <= ch.end_off {
                    let kw = &text[off..off + N];

                    for orient_idx in 0..2 {
                        let key_orient = if orient_idx == 0 { "fwd" } else { "rev" };

                        for (mi, mdl) in mdls.iter().enumerate() {
                            let (ref enc_t, ref dec_t) = tbls[mi];
                            local_evals += metas.len() * 2; // 13 widths x 2 orders (each order has fwd & inv)

                            // ── Order 1: Trans -> RK (decrypt C with K to get full 97-char M) ──
                            m_hist.fill(0);
                            if orient_idx == 0 {
                                for j in 0..N {
                                    let mj = dec_t[ct[j] as usize][kw[j] as usize];
                                    m_full[j] = mj;
                                    m_hist[mj as usize] += 1;
                                }
                            } else {
                                for j in 0..N {
                                    let mj = dec_t[ct[j] as usize][kw[N - 1 - j] as usize];
                                    m_full[j] = mj;
                                    m_hist[mj as usize] += 1;
                                }
                            }

                            // Necessary condition for ANY transposition of P into M:
                            // M must contain all 24 crib letters with at least their crib multiplicity!
                            let mut multiset_ok = true;
                            for ch_az in 0..26 {
                                if m_hist[ch_az] < crib_hist[ch_az] {
                                    multiset_ok = false;
                                    break;
                                }
                            }
                            if multiset_ok {
                                for wm in metas.iter() {
                                    // Trans(fwd) -> RK: M = T_fwd(P) => Phi1(P_crib24, M_full97)
                                    if let Some(pi) = solve_phi1(&crib, &m_full, wm) {
                                        local_hits.push(ColHit {
                                            stream_name: s.name.clone(),
                                            offset: off,
                                            key_orient,
                                            comp_order: "trans_then_rk",
                                            trans_dir: "fwd",
                                            w: wm.w,
                                            pi,
                                            model_label: mdl.label(),
                                        });
                                    }
                                    // Trans(inv) -> RK: M = T_inv(P) <=> P = T_fwd(M) => Phi2(M_full97, P_crib_arr)
                                    if let Some(pi) = solve_phi2(&m_full, &pt_crib_arr, wm) {
                                        local_hits.push(ColHit {
                                            stream_name: s.name.clone(),
                                            offset: off,
                                            key_orient,
                                            comp_order: "trans_then_rk",
                                            trans_dir: "inv",
                                            w: wm.w,
                                            pi,
                                            model_label: mdl.label(),
                                        });
                                    }
                                }
                            }

                            // ── Order 2: RK -> Trans (encrypt P_crib24 with K at crib indices to get M_crib24) ──
                            m_crib_hist.fill(0);
                            let mut rk_multiset_ok = true;
                            if orient_idx == 0 {
                                for (qi, &p_idx) in CRIB_INDICES.iter().enumerate() {
                                    let mp = enc_t[crib[qi] as usize][kw[p_idx] as usize];
                                    m_crib24[qi] = mp;
                                    m_crib_hist[mp as usize] += 1;
                                    if m_crib_hist[mp as usize] > ct_hist[mp as usize] {
                                        rk_multiset_ok = false;
                                        break;
                                    }
                                }
                            } else {
                                for (qi, &p_idx) in CRIB_INDICES.iter().enumerate() {
                                    let mp = enc_t[crib[qi] as usize][kw[N - 1 - p_idx] as usize];
                                    m_crib24[qi] = mp;
                                    m_crib_hist[mp as usize] += 1;
                                    if m_crib_hist[mp as usize] > ct_hist[mp as usize] {
                                        rk_multiset_ok = false;
                                        break;
                                    }
                                }
                            }

                            if rk_multiset_ok {
                                for (qi, &p_idx) in CRIB_INDICES.iter().enumerate() {
                                    m_crib_arr[p_idx] = m_crib24[qi];
                                }
                                for wm in metas.iter() {
                                    // RK -> Trans(fwd): C = T_fwd(M) => Phi1(M_crib24, C_full97)
                                    if let Some(pi) = solve_phi1(&m_crib24, &ct, wm) {
                                        local_hits.push(ColHit {
                                            stream_name: s.name.clone(),
                                            offset: off,
                                            key_orient,
                                            comp_order: "rk_then_trans",
                                            trans_dir: "fwd",
                                            w: wm.w,
                                            pi,
                                            model_label: mdl.label(),
                                        });
                                    }
                                    // RK -> Trans(inv): C = T_inv(M) <=> M = T_fwd(C) => Phi2(C_full97, M_crib_arr)
                                    if let Some(pi) = solve_phi2(&ct, &m_crib_arr, wm) {
                                        local_hits.push(ColHit {
                                            stream_name: s.name.clone(),
                                            offset: off,
                                            key_orient,
                                            comp_order: "rk_then_trans",
                                            trans_dir: "inv",
                                            w: wm.w,
                                            pi,
                                            model_label: mdl.label(),
                                        });
                                    }
                                }
                            }
                        }
                    }

                    off += s.stride;
                }
            }

            eval_counter.fetch_add(local_evals * 2, Ordering::Relaxed);
            if !local_hits.is_empty() {
                hits_out.lock().unwrap().extend(local_hits);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    let hits = hits_out.lock().unwrap().clone();
    (hits, eval_counter.load(Ordering::Relaxed) as u64)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut batch_cts_path = String::new();
    let mut std_str = String::new();
    let mut kry_str = String::new();
    let mut crib_str = String::new();
    let mut manifest_path = String::new();
    let mut out_path = String::new();
    let mut threads: usize = 4;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--batch-cts" => { i += 1; batch_cts_path = args[i].clone(); }
            "--std-alpha" => { i += 1; std_str = args[i].clone(); }
            "--kry-alpha" => { i += 1; kry_str = args[i].clone(); }
            "--crib-pt" => { i += 1; crib_str = args[i].clone(); }
            "--manifest" => { i += 1; manifest_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().clamp(1, 4); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let metas: Vec<WidthMeta> = (2..=14).map(WidthMeta::new).collect();
    self_test_small_bruteforce_oracle(&metas);

    let std_bytes = str_to_az(&std_str);
    let kry_bytes = str_to_az(&kry_str);
    let mut alphas = [[0u8; 26]; 2];
    alphas[0].copy_from_slice(&std_bytes);
    alphas[1].copy_from_slice(&kry_bytes);
    let ranks = [rank_table(&std_str), rank_table(&kry_str)];

    let crib_v = str_to_az(&crib_str);
    assert_eq!(crib_v.len(), 24);
    let mut crib24 = [0u8; 24];
    crib24.copy_from_slice(&crib_v);

    let streams = load_streams(&manifest_path);
    let models_d0 = build_sub_models(false);
    let models_d26 = build_sub_models(true);

    let f = File::open(&batch_cts_path).expect("open batch cts");
    let mut cts: Vec<(String, [u8; N])> = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        let v = str_to_az(parts[1]);
        assert_eq!(v.len(), N);
        let mut arr = [0u8; N];
        arr.copy_from_slice(&v);
        cts.push((parts[0].to_string(), arr));
    }

    let t0 = Instant::now();
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"num_streams\": {},\n", streams.len()));
    json.push_str(&format!("  \"models_d0_count\": {},\n", models_d0.len()));
    json.push_str(&format!("  \"models_d26_count\": {},\n", models_d26.len()));
    json.push_str("  \"results\": [\n");

    for (idx, (tag, ct_arr)) in cts.iter().enumerate() {
        let ct_t0 = Instant::now();
        let (hits, evals) = scan_single_ct(
            ct_arr,
            &crib24,
            &ranks,
            &alphas,
            &metas,
            &streams,
            &models_d0,
            &models_d26,
            threads,
        );
        let ct_sec = ct_t0.elapsed().as_secs_f64();
        if idx > 0 {
            json.push_str(",\n");
        }
        json.push_str("    {\n");
        json.push_str(&format!("      \"tag\": \"{}\",\n", tag));
        json.push_str(&format!("      \"width_order_evaluations\": {},\n", evals));
        json.push_str(&format!("      \"elapsed_sec\": {:.4},\n", ct_sec));
        json.push_str(&format!("      \"hit_count\": {},\n", hits.len()));
        json.push_str("      \"hits\": [");
        for (hi, h) in hits.iter().take(100).enumerate() {
            if hi > 0 {
                json.push(',');
            }
            let pi_str: Vec<String> = h.pi.iter().map(|x| x.to_string()).collect();
            json.push_str(&format!(
                "{{\"stream\":\"{}\",\"offset\":{},\"key_orient\":\"{}\",\"comp_order\":\"{}\",\"trans_dir\":\"{}\",\"w\":{},\"pi\":[{}],\"model\":\"{}\"}}",
                h.stream_name,
                h.offset,
                h.key_orient,
                h.comp_order,
                h.trans_dir,
                h.w,
                pi_str.join(","),
                h.model_label
            ));
        }
        json.push_str("]\n    }");
    }

    let total_sec = t0.elapsed().as_secs_f64();
    json.push_str("\n  ],\n");
    json.push_str(&format!("  \"total_elapsed_sec\": {:.4}\n}}\n", total_sec));

    if !out_path.is_empty() {
        let mut out_f = File::create(&out_path).expect("create out");
        out_f.write_all(json.as_bytes()).expect("write out");
    } else {
        print!("{}", json);
    }
}
