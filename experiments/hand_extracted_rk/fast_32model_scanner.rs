use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::time::Instant;

#[derive(Clone)]
struct MapSpec {
    id: usize,
    c_pos: [usize; 24],
    k_pos: [usize; 24],
}

#[derive(Clone, Copy)]
struct FixedModel {
    id: usize,
    ac: u8, // 0 = STD, 1 = KRYPTOS
    ap: u8,
    ak: u8,
    sp: i32, // +1 or -1
    sk: i32, // +1 or -1
}

impl FixedModel {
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
}

struct PostingIndex {
    counts_prefix: Vec<usize>, // length 17577
    entries: Vec<(u16, u32)>,  // (stream_idx, offset)
}

fn build_32_models() -> Vec<FixedModel> {
    let mut out = Vec::with_capacity(32);
    let mut id = 0;
    for ac in 0..2u8 {
        for ap in 0..2u8 {
            for ak in 0..2u8 {
                for &sp in &[1, -1] {
                    for &sk in &[1, -1] {
                        out.push(FixedModel { id, ac, ap, ak, sp, sk });
                        id += 1;
                    }
                }
            }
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
        if data.len() >= 97 {
            items.push(StreamItem { idx, name, stride, data });
        }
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
fn sub26(a: u8, b: u8) -> usize {
    (if a >= b { a - b } else { a + 26 - b }) as usize
}

#[inline]
fn add26(a: u8, b: u8) -> u8 {
    let v = a + b;
    if v >= 26 { v - 26 } else { v }
}

fn build_posting_index(
    streams: &[StreamItem],
    rk: &[u8; 26],
    k0: usize,
    k1: usize,
    k2: usize,
    k3: usize,
) -> PostingIndex {
    const NB: usize = 26 * 26 * 26;
    let mut counts = vec![0usize; NB];
    for s in streams {
        let text = &s.data;
        let max_off = text.len() - 97;
        let mut off = 0usize;
        while off <= max_off {
            let v0 = rk[text[off + k0] as usize];
            let d1 = sub26(rk[text[off + k1] as usize], v0);
            let d2 = sub26(rk[text[off + k2] as usize], v0);
            let d3 = sub26(rk[text[off + k3] as usize], v0);
            counts[d1 * 676 + d2 * 26 + d3] += 1;
            off += s.stride;
        }
    }
    let mut prefix = vec![0usize; NB + 1];
    for b in 0..NB {
        prefix[b + 1] = prefix[b] + counts[b];
    }
    let mut cursor = prefix[..NB].to_vec();
    let mut entries = vec![(0u16, 0u32); prefix[NB]];
    for (si, s) in streams.iter().enumerate() {
        let text = &s.data;
        let max_off = text.len() - 97;
        let mut off = 0usize;
        while off <= max_off {
            let v0 = rk[text[off + k0] as usize];
            let d1 = sub26(rk[text[off + k1] as usize], v0);
            let d2 = sub26(rk[text[off + k2] as usize], v0);
            let d3 = sub26(rk[text[off + k3] as usize], v0);
            let bucket = d1 * 676 + d2 * 26 + d3;
            let pos = cursor[bucket];
            entries[pos] = (si as u16, off as u32);
            cursor[bucket] = pos + 1;
            off += s.stride;
        }
    }
    PostingIndex {
        counts_prefix: prefix,
        entries,
    }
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
            other => panic!("Unknown arg: {}", other),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let cts = load_batch_cts(&batch_cts_path);
    let crib = str_to_az(&crib_str);
    assert_eq!(crib.len(), 24);
    let ranks = [rank_table(&std_str), rank_table(&kry_str)];
    let maps = load_maps(&maps_path);
    let models = build_32_models();
    let streams = load_streams(&manifest_path);

    let mut total_windows_per_job: u64 = 0;
    for s in &streams {
        total_windows_per_job += ((s.data.len() - 97) / s.stride + 1) as u64;
    }

    // Build posting indices for unique (ak, k13, k14, k15, k16) tuples
    let mut index_map: HashMap<(u8, usize, usize, usize, usize), PostingIndex> = HashMap::new();
    for ak in 0..2u8 {
        for m in &maps {
            let key = (ak, m.k_pos[13], m.k_pos[14], m.k_pos[15], m.k_pos[16]);
            if !index_map.contains_key(&key) {
                let idx = build_posting_index(
                    &streams,
                    &ranks[ak as usize],
                    m.k_pos[13],
                    m.k_pos[14],
                    m.k_pos[15],
                    m.k_pos[16],
                );
                index_map.insert(key, idx);
            }
        }
    }

    let mut results: Vec<CtResult> = cts
        .iter()
        .map(|(tag, _)| CtResult {
            tag: tag.clone(),
            bc11_hits: Vec::new(),
            full24_hits: Vec::new(),
        })
        .collect();

    let mut base_cp = [0u8; 24];
    let mut k_shift = [0u8; 26];

    for mspec in &maps {
        for mdl in &models {
            let rc = &ranks[mdl.ac as usize];
            let rp = &ranks[mdl.ap as usize];
            let rk = &ranks[mdl.ak as usize];
            for ch in 0..26 {
                k_shift[ch] = mod26(-mdl.sk * (rk[ch] as i32));
            }
            let pidx = index_map
                .get(&(
                    mdl.ak,
                    mspec.k_pos[13],
                    mspec.k_pos[14],
                    mspec.k_pos[15],
                    mspec.k_pos[16],
                ))
                .unwrap();

            for (ci, (_, ct)) in cts.iter().enumerate() {
                for q in 0..24 {
                    let c_val = rc[ct[mspec.c_pos[q]] as usize] as i32;
                    let p_val = rp[crib[q] as usize] as i32;
                    base_cp[q] = mod26(c_val - mdl.sp * p_val);
                }
                // Required key-rank differences (r_K(K_{13+b}) - r_K(K_{13})) mod 26
                // From base_cp[13+b] - sk * r_K(K_{13+b}) == base_cp[13] - sk * r_K(K_{13})
                // => sk * (r_K(K_{13+b}) - r_K(K_{13})) == base_cp[13+b] - base_cp[13]
                let b0 = base_cp[13] as i32;
                let d1 = mod26(mdl.sk * ((base_cp[14] as i32) - b0)) as usize;
                let d2 = mod26(mdl.sk * ((base_cp[15] as i32) - b0)) as usize;
                let d3 = mod26(mdl.sk * ((base_cp[16] as i32) - b0)) as usize;
                let bucket = d1 * 676 + d2 * 26 + d3;

                let start = pidx.counts_prefix[bucket];
                let end = pidx.counts_prefix[bucket + 1];
                for &(si_u16, off_u32) in &pidx.entries[start..end] {
                    let si = si_u16 as usize;
                    let off = off_u32 as usize;
                    let text = &streams[si].data;
                    let d = add26(base_cp[13], k_shift[text[off + mspec.k_pos[13]] as usize]);

                    // Verify remaining 7 BC positions (17..24)
                    let mut ok = true;
                    for q in 17..24 {
                        if add26(base_cp[q], k_shift[text[off + mspec.k_pos[q]] as usize]) != d {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    // Extra sanity verify 14..17 as well
                    for q in 14..17 {
                        debug_assert_eq!(
                            add26(base_cp[q], k_shift[text[off + mspec.k_pos[q]] as usize]),
                            d
                        );
                    }

                    let mut ene_cnt = 0u8;
                    for q in 0..13 {
                        if add26(base_cp[q], k_shift[text[off + mspec.k_pos[q]] as usize]) == d {
                            ene_cnt += 1;
                        }
                    }
                    let rec = HitRecord {
                        stream_idx: streams[si].idx,
                        stream_name: streams[si].name.clone(),
                        offset: off,
                        map_id: mspec.id,
                        model_id: mdl.id,
                        d,
                        bc_score: 11,
                        ene_score: ene_cnt,
                    };
                    if ene_cnt == 13 {
                        results[ci].full24_hits.push(rec.clone());
                    }
                    results[ci].bc11_hits.push(rec);
                }
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let key_fn = |h: &HitRecord| (h.stream_idx, h.offset, h.map_id, h.model_id, h.d);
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
    json.push_str(&format!("  \"num_jobs\": {},\n", maps.len() * models.len()));
    json.push_str(&format!("  \"evaluations_per_ct\": {},\n", total_windows_per_job * ((maps.len() * models.len()) as u64)));
    json.push_str(&format!("  \"num_cts\": {},\n", cts.len()));
    json.push_str(&format!("  \"elapsed_sec\": {:.4},\n", elapsed));
    json.push_str("  \"results\": [\n");
    for (ci, res) in results.iter_mut().enumerate() {
        res.bc11_hits.sort_by_key(key_fn);
        res.full24_hits.sort_by_key(key_fn);
        if ci > 0 {
            json.push_str(",\n");
        }
        json.push_str("    {\n");
        json.push_str(&format!("      \"tag\": \"{}\",\n", res.tag));
        json.push_str(&format!("      \"full24_count\": {},\n", res.full24_hits.len()));
        json.push_str(&format!("      \"bc11_count\": {},\n", res.bc11_hits.len()));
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
