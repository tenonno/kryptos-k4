use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Clone)]
struct MapSpec {
    id: usize,
    c_pos: [usize; 24],
    k_pos: [usize; 24],
}

#[derive(Clone, Copy)]
struct MixedModel {
    id: usize,
    ac: u8, // 0 = STD, 1 = KRYPTOS
    ap: u8,
    ak: u8,
    sp: i32, // +1 or -1
    sk: i32, // +1 or -1
}

impl MixedModel {
    fn label(&self) -> String {
        let an = |x: u8| if x == 0 { "STD" } else { "KRY" };
        let sn = |s: i32| if s > 0 { "+" } else { "-" };
        format!(
            "C:{}_P:{}{}_K:{}{}",
            an(self.ac),
            sn(self.sp),
            an(self.ap),
            sn(self.sk),
            an(self.ak)
        )
    }
}

#[derive(Clone)]
struct StreamItem {
    idx: usize,
    name: String,
    stride: usize,
    data: Vec<u8>,
}

#[derive(Clone)]
struct HitRecord {
    stream_idx: usize,
    stream_name: String,
    offset: usize,
    map_id: usize,
    model_id: usize,
    d: u8,
    bc_score: u8,
    ene_score: u8,
}

#[derive(Clone)]
struct CtResult {
    tag: String,
    bc11_hits: Vec<HitRecord>,
    full24_hits: Vec<HitRecord>,
    ge9_hits: Vec<HitRecord>,
    max_bc_ge9: u8,
}

fn build_24_models() -> Vec<MixedModel> {
    let triples = [
        (1u8, 0u8, 0u8), // C=KRY, P=STD, K=STD
        (0u8, 1u8, 0u8), // C=STD, P=KRY, K=STD
        (0u8, 0u8, 1u8), // C=STD, P=STD, K=KRY
        (0u8, 1u8, 1u8), // C=STD, P=KRY, K=KRY
        (1u8, 0u8, 1u8), // C=KRY, P=STD, K=KRY
        (1u8, 1u8, 0u8), // C=KRY, P=KRY, K=STD
    ];
    let signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)];
    let mut out = Vec::with_capacity(24);
    let mut id = 0;
    for &(ac, ap, ak) in &triples {
        for &(sp, sk) in &signs {
            out.push(MixedModel { id, ac, ap, ak, sp, sk });
            id += 1;
        }
    }
    out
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
    for v in r.iter() {
        assert!(*v < 26);
    }
    r
}

fn load_maps(path: &str) -> Vec<MapSpec> {
    let f = File::open(path).expect("open maps");
    let mut maps = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        let id: usize = parts[0].parse().unwrap();
        let cs: Vec<usize> = parts[2].split(',').map(|x| x.parse().unwrap()).collect();
        let ks: Vec<usize> = parts[3].split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(cs.len(), 24);
        assert_eq!(ks.len(), 24);
        let mut c_pos = [0usize; 24];
        let mut k_pos = [0usize; 24];
        c_pos.copy_from_slice(&cs);
        k_pos.copy_from_slice(&ks);
        maps.push(MapSpec { id, c_pos, k_pos });
    }
    maps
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
        let path = parts[2];
        let mut raw = String::new();
        File::open(path).expect("open stream").read_to_string(&mut raw).expect("read stream");
        let data = str_to_az(&raw);
        assert!(data.len() >= 97, "stream too short: {}", name);
        items.push(StreamItem { idx, name, stride, data });
    }
    items
}

fn load_batch_cts(path: &str) -> Vec<(String, Vec<u8>)> {
    let f = File::open(path).expect("open cts");
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let parts: Vec<&str> = t.split('\t').collect();
        let tag = parts[0].to_string();
        let ct = str_to_az(parts[1]);
        assert_eq!(ct.len(), 97);
        out.push((tag, ct));
    }
    out
}

#[inline]
fn mod26(x: i32) -> u8 {
    let r = x % 26;
    (if r < 0 { r + 26 } else { r }) as u8
}

#[inline]
fn add26(a: u8, b: u8) -> u8 {
    let v = a + b;
    if v >= 26 { v - 26 } else { v }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut batch_cts_path = String::new();
    let mut std_str = String::new();
    let mut kry_str = String::new();
    let mut crib_str = String::new();
    let mut maps_path = String::new();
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
            "--maps" => { i += 1; maps_path = args[i].clone(); }
            "--manifest" => { i += 1; manifest_path = args[i].clone(); }
            "--out" => { i += 1; out_path = args[i].clone(); }
            "--threads" => { i += 1; threads = args[i].parse::<usize>().unwrap().clamp(1, 4); }
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let cts = Arc::new(load_batch_cts(&batch_cts_path));
    let n_cts = cts.len();
    let crib = Arc::new(str_to_az(&crib_str));
    assert_eq!(crib.len(), 24);
    let ranks = Arc::new([rank_table(&std_str), rank_table(&kry_str)]);
    let maps = load_maps(&maps_path);
    let models = build_24_models();
    let streams = Arc::new(load_streams(&manifest_path));

    let mut total_windows_per_job: u64 = 0;
    for s in streams.iter() {
        total_windows_per_job += ((s.data.len() - 97) / s.stride + 1) as u64;
    }

    let mut jobs = Vec::with_capacity(maps.len() * models.len());
    for m in &maps {
        for mdl in &models {
            jobs.push((m.clone(), *mdl));
        }
    }
    let jobs = Arc::new(jobs);
    let next_job = Arc::new(AtomicUsize::new(0));

    let shared_out: Arc<Mutex<Vec<Vec<CtResult>>>> = Arc::new(Mutex::new(Vec::new()));
    let t0 = Instant::now();
    let mut handles = Vec::new();

    for _ in 0..threads {
        let jobs = Arc::clone(&jobs);
        let next_job = Arc::clone(&next_job);
        let streams = Arc::clone(&streams);
        let cts = Arc::clone(&cts);
        let crib = Arc::clone(&crib);
        let ranks = Arc::clone(&ranks);
        let shared_out = Arc::clone(&shared_out);

        handles.push(thread::spawn(move || {
            let mut per_ct: Vec<CtResult> = cts
                .iter()
                .map(|(tag, _)| CtResult {
                    tag: tag.clone(),
                    bc11_hits: Vec::new(),
                    full24_hits: Vec::new(),
                    ge9_hits: Vec::new(),
                    max_bc_ge9: 0,
                })
                .collect();

            let mut all_base_cp = vec![[0u8; 24]; n_cts];
            let mut all_bc_base = vec![[0u8; 11]; n_cts];
            let mut k_shift = [0u8; 26];

            loop {
                let ji = next_job.fetch_add(1, Ordering::Relaxed);
                if ji >= jobs.len() {
                    break;
                }
                let (ref mspec, mdl) = jobs[ji];
                let rc = &ranks[mdl.ac as usize];
                let rp = &ranks[mdl.ap as usize];
                let rk = &ranks[mdl.ak as usize];

                for ch in 0..26 {
                    k_shift[ch] = mod26(-mdl.sk * (rk[ch] as i32));
                }

                for ci in 0..n_cts {
                    let ct = &cts[ci].1;
                    for q in 0..24 {
                        let c_val = rc[ct[mspec.c_pos[q]] as usize] as i32;
                        let p_val = rp[crib[q] as usize] as i32;
                        all_base_cp[ci][q] = mod26(c_val - mdl.sp * p_val);
                    }
                    for b in 0..11 {
                        all_bc_base[ci][b] = all_base_cp[ci][13 + b];
                    }
                }

                let mut bc_kpos = [0usize; 11];
                for b in 0..11 {
                    bc_kpos[b] = mspec.k_pos[13 + b];
                }

                for s in streams.iter() {
                    let text = &s.data;
                    let max_start = text.len() - 97;
                    let mut off = 0usize;
                    while off <= max_start {
                        // Load 11 key shifts ONCE for this window and reuse across all 33 ciphertexts!
                        let ks0 = k_shift[text[off + bc_kpos[0]] as usize];
                        let ks1 = k_shift[text[off + bc_kpos[1]] as usize];
                        let ks2 = k_shift[text[off + bc_kpos[2]] as usize];
                        let ks3 = k_shift[text[off + bc_kpos[3]] as usize];
                        let ks4 = k_shift[text[off + bc_kpos[4]] as usize];
                        let ks5 = k_shift[text[off + bc_kpos[5]] as usize];
                        let ks6 = k_shift[text[off + bc_kpos[6]] as usize];
                        let ks7 = k_shift[text[off + bc_kpos[7]] as usize];
                        let ks8 = k_shift[text[off + bc_kpos[8]] as usize];
                        let ks9 = k_shift[text[off + bc_kpos[9]] as usize];
                        let ks10 = k_shift[text[off + bc_kpos[10]] as usize];

                        for ci in 0..n_cts {
                            let bcb = &all_bc_base[ci];
                            // 3 disjoint groups for BC >= 9/11 (at most 2 mismatches):
                            // G0={0,1,2,3}, G1={4,5,6,7}, G2={8,9,10}.
                            let mut cand_mask: u32 = 0;

                            let d0 = add26(bcb[0], ks0);
                            if d0 == add26(bcb[1], ks1)
                                && d0 == add26(bcb[2], ks2)
                                && d0 == add26(bcb[3], ks3)
                            {
                                cand_mask |= 1u32 << d0;
                            }

                            let d4 = add26(bcb[4], ks4);
                            if d4 == add26(bcb[5], ks5)
                                && d4 == add26(bcb[6], ks6)
                                && d4 == add26(bcb[7], ks7)
                            {
                                cand_mask |= 1u32 << d4;
                            }

                            let d8 = add26(bcb[8], ks8);
                            if d8 == add26(bcb[9], ks9) && d8 == add26(bcb[10], ks10) {
                                cand_mask |= 1u32 << d8;
                            }

                            if cand_mask != 0 {
                                let ds = [
                                    d0,
                                    add26(bcb[1], ks1),
                                    add26(bcb[2], ks2),
                                    add26(bcb[3], ks3),
                                    d4,
                                    add26(bcb[5], ks5),
                                    add26(bcb[6], ks6),
                                    add26(bcb[7], ks7),
                                    d8,
                                    add26(bcb[9], ks9),
                                    add26(bcb[10], ks10),
                                ];
                                let mut m = cand_mask;
                                while m != 0 {
                                    let d = m.trailing_zeros() as u8;
                                    m &= m - 1;
                                    let mut bc_cnt = 0u8;
                                    for &dv in &ds {
                                        if dv == d {
                                            bc_cnt += 1;
                                        }
                                    }
                                    if bc_cnt >= 9 {
                                        let out_ci = &mut per_ct[ci];
                                        if bc_cnt > out_ci.max_bc_ge9 {
                                            out_ci.max_bc_ge9 = bc_cnt;
                                        }
                                        let mut ene_cnt = 0u8;
                                        for q in 0..13 {
                                            let dq = add26(
                                                all_base_cp[ci][q],
                                                k_shift[text[off + mspec.k_pos[q]] as usize],
                                            );
                                            if dq == d {
                                                ene_cnt += 1;
                                            }
                                        }
                                        let rec = HitRecord {
                                            stream_idx: s.idx,
                                            stream_name: s.name.clone(),
                                            offset: off,
                                            map_id: mspec.id,
                                            model_id: mdl.id,
                                            d,
                                            bc_score: bc_cnt,
                                            ene_score: ene_cnt,
                                        };
                                        if bc_cnt == 11 {
                                            if ene_cnt == 13 {
                                                out_ci.full24_hits.push(rec.clone());
                                            }
                                            out_ci.bc11_hits.push(rec.clone());
                                        }
                                        if out_ci.ge9_hits.len() < 500 || bc_cnt >= 10 {
                                            out_ci.ge9_hits.push(rec);
                                        }
                                    }
                                }
                            }
                        }

                        off += s.stride;
                    }
                }
            }

            shared_out.lock().unwrap().push(per_ct);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    let elapsed = t0.elapsed().as_secs_f64();

    let thread_vecs = shared_out.lock().unwrap();
    let mut merged: Vec<CtResult> = cts
        .iter()
        .map(|(tag, _)| CtResult {
            tag: tag.clone(),
            bc11_hits: Vec::new(),
            full24_hits: Vec::new(),
            ge9_hits: Vec::new(),
            max_bc_ge9: 0,
        })
        .collect();

    for tv in thread_vecs.iter() {
        for ci in 0..n_cts {
            merged[ci].bc11_hits.extend(tv[ci].bc11_hits.iter().cloned());
            merged[ci].full24_hits.extend(tv[ci].full24_hits.iter().cloned());
            merged[ci].ge9_hits.extend(tv[ci].ge9_hits.iter().cloned());
            if tv[ci].max_bc_ge9 > merged[ci].max_bc_ge9 {
                merged[ci].max_bc_ge9 = tv[ci].max_bc_ge9;
            }
        }
    }

    let key_fn = |h: &HitRecord| {
        (
            std::cmp::Reverse(h.bc_score),
            h.stream_idx,
            h.offset,
            h.map_id,
            h.model_id,
            h.d,
        )
    };

    let fmt_hit = |h: &HitRecord| -> String {
        format!(
            "{{\"stream_idx\":{},\"stream\":\"{}\",\"offset\":{},\"map_id\":{},\"model_id\":{},\"model\":\"{}\",\"d\":{},\"bc\":{},\"ene\":{}}}",
            h.stream_idx,
            h.stream_name,
            h.offset,
            h.map_id,
            h.model_id,
            models[h.model_id].label(),
            h.d,
            h.bc_score,
            h.ene_score
        )
    };

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"num_streams\": {},\n", streams.len()));
    json.push_str(&format!("  \"windows_per_job\": {},\n", total_windows_per_job));
    json.push_str(&format!("  \"num_jobs\": {},\n", jobs.len()));
    json.push_str(&format!("  \"evaluations_per_ct\": {},\n", total_windows_per_job * (jobs.len() as u64)));
    json.push_str(&format!("  \"num_cts\": {},\n", n_cts));
    json.push_str(&format!("  \"elapsed_sec\": {:.4},\n", elapsed));
    json.push_str("  \"results\": [\n");
    for (ci, res) in merged.iter_mut().enumerate() {
        res.bc11_hits.sort_by_key(key_fn);
        res.full24_hits.sort_by_key(key_fn);
        res.ge9_hits.sort_by_key(key_fn);
        if ci > 0 {
            json.push_str(",\n");
        }
        json.push_str("    {\n");
        json.push_str(&format!("      \"tag\": \"{}\",\n", res.tag));
        json.push_str(&format!("      \"full24_count\": {},\n", res.full24_hits.len()));
        json.push_str(&format!("      \"bc11_count\": {},\n", res.bc11_hits.len()));
        json.push_str(&format!("      \"max_bc_ge9\": {},\n", res.max_bc_ge9));
        json.push_str("      \"full24_hits\": [");
        for (idx, h) in res.full24_hits.iter().enumerate() {
            if idx > 0 { json.push(','); }
            json.push_str(&fmt_hit(h));
        }
        json.push_str("],\n      \"bc11_hits\": [");
        for (idx, h) in res.bc11_hits.iter().take(200).enumerate() {
            if idx > 0 { json.push(','); }
            json.push_str(&fmt_hit(h));
        }
        json.push_str("],\n      \"top_ge9_hits\": [");
        for (idx, h) in res.ge9_hits.iter().take(30).enumerate() {
            if idx > 0 { json.push(','); }
            json.push_str(&fmt_hit(h));
        }
        json.push_str("]\n    }");
    }
    json.push_str("\n  ]\n}\n");

    if !out_path.is_empty() {
        let mut f = File::create(&out_path).expect("create out");
        f.write_all(json.as_bytes()).expect("write out");
    } else {
        print!("{}", json);
    }
}
