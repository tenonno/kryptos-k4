use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const K4_CT: &[u8] = b"OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR";
const CRIB_PT: &[u8] = b"EASTNORTHEASTBERLINCLOCK";
const STD_ALPHA: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const KRY_ALPHA: &[u8] = b"KRYPTOSABCDEFGHIJLMNQUVWXZ";

#[derive(Clone)]
struct Map92 {
    id: usize,
    label: String,
    c_pos: [usize; 24],
    k_pos: [usize; 24],
}

#[derive(Clone, Debug)]
struct Hit {
    kind: String, // "sub_22plus", "block_shift", "intra_indel"
    map_id: usize,
    alpha: &'static str,
    mode: &'static str,
    window: usize,
    score: usize,
    detail: String,
}

fn build_alpha_map(alpha: &[u8]) -> [u8; 256] {
    let mut m = [255u8; 256];
    for (i, &c) in alpha.iter().enumerate() {
        m[c as usize] = i as u8;
    }
    m
}

fn load_maps(path: &str) -> Vec<Map92> {
    let txt = fs::read_to_string(path).expect("failed to read maps_92.tsv");
    let mut out = Vec::new();
    for line in txt.lines() {
        if line.is_empty() || line.starts_with('#') || line.starts_with("map_id") {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let id: usize = parts[0].parse().unwrap();
        let label = parts[1].to_string();
        let mut c_pos = [0usize; 24];
        let mut k_pos = [0usize; 24];
        for (i, s) in parts[2].split(',').enumerate() {
            c_pos[i] = s.parse().unwrap();
        }
        for (i, s) in parts[3].split(',').enumerate() {
            k_pos[i] = s.parse().unwrap();
        }
        out.push(Map92 { id, label, c_pos, k_pos });
    }
    out
}

// Fast check for a single text buffer (bytes A-Z -> 0..25 in both STD & KRY)
fn scan_text(
    text_std: &[u8],
    text_kry: &[u8],
    ct_bytes: &[u8],
    maps: &[Map92],
    n_threads: usize,
) -> (usize, usize, usize, Vec<Hit>) {
    let n = text_std.len();
    if n < 99 {
        return (0, 0, 0, Vec::new());
    }
    let std_map = build_alpha_map(STD_ALPHA);
    let kry_map = build_alpha_map(KRY_ALPHA);

    let ct_std: Vec<u8> = ct_bytes.iter().map(|&b| std_map[b as usize]).collect();
    let ct_kry: Vec<u8> = ct_bytes.iter().map(|&b| kry_map[b as usize]).collect();
    let pt_std: Vec<u8> = CRIB_PT.iter().map(|&b| std_map[b as usize]).collect();
    let pt_kry: Vec<u8> = CRIB_PT.iter().map(|&b| kry_map[b as usize]).collect();

    // Precompute per-map target key values (before adding key[w + k_pos]) for STD/KRY x Vig/Beau/Var:
    // For Vig:  (c - p - k) mod 26 == const  =>  target = (c - p) mod 26, diff = (target - k) mod 26
    // For Beau: (k - c - p) mod 26 == const  =>  target = (c + p) mod 26, diff = (k - target) mod 26
    // For Var:  (p - c - k) mod 26 == const  =>  target = (p - c) mod 26, diff = (target - k) mod 26
    // Notice: if diff == const for >= 22 of 24 positions, then max(freq[0..26]) >= 22!
    // Even faster: check first 4 positions! For >=22/24 (at most 2 mismatches), at least 2 of the first 4
    // positions must share the SAME const! Even simpler: check first 3 positions: at least 1 of {d0, d1, d2}
    // MUST equal the majority const (by pigeonhole: max 2 errors among 3 means >= 1 is true!).
    // Wait: if we count mismatches against d0, d1, d2, we can exit immediately on the 3rd mismatch!
    // Let's use the exact pigeonhole filter:
    // Any const with >= 22/24 matches MUST appear in {d0, d1, d2}!
    // And for 24/24 exact (block_shift / intra_indel), const MUST equal d0!

    #[derive(Clone)]
    struct PreMap {
        id: usize,
        k_pos: [usize; 24],
        // [alpha 0..2][mode 0..3][24]
        target: [[[u8; 24]; 3]; 2],
    }

    let mut pre_maps = Vec::with_capacity(maps.len());
    for m in maps {
        let mut target = [[[0u8; 24]; 3]; 2];
        for i in 0..24 {
            let cp = m.c_pos[i];
            let ps = pt_std[i];
            let cs = ct_std[cp];
            target[0][0][i] = (cs + 26 - ps) % 26;
            target[0][1][i] = (cs + ps) % 26;
            target[0][2][i] = (ps + 26 - cs) % 26;

            let pk = pt_kry[i];
            let ck = ct_kry[cp];
            target[1][0][i] = (ck + 26 - pk) % 26;
            target[1][1][i] = (ck + pk) % 26;
            target[1][2][i] = (pk + 26 - ck) % 26;
        }
        pre_maps.push(PreMap { id: m.id, k_pos: m.k_pos, target });
    }

    let n_win = n - 96; // w in 0..n_win => w + 96 < n
    let chunk = (n_win + n_threads - 1) / n_threads;

    let text_std = Arc::new(text_std.to_vec());
    let text_kry = Arc::new(text_kry.to_vec());
    let pre_maps = Arc::new(pre_maps);
    let results = Arc::new(Mutex::new((0usize, 0usize, 0usize, Vec::<Hit>::new())));

    let mut handles = Vec::new();
    for t in 0..n_threads {
        let ws = t * chunk;
        let we = (ws + chunk).min(n_win);
        if ws >= we {
            continue;
        }
        let text_std = Arc::clone(&text_std);
        let text_kry = Arc::clone(&text_kry);
        let pre_maps = Arc::clone(&pre_maps);
        let results = Arc::clone(&results);

        handles.push(thread::spawn(move || {
            let mut local_hits = Vec::new();
            let mut max_sub_score = 0usize;
            let mut count_22plus = 0usize;
            let mut count_indel = 0usize;
            let alpha_names = ["STD", "KRYPTOS"];
            let mode_names = ["Vig", "Beau", "Var"];

            for pm in pre_maps.iter() {
                let kp = &pm.k_pos;
                for alpha_id in 0..2 {
                    let txt = if alpha_id == 0 { &text_std[..] } else { &text_kry[..] };
                    for mode_id in 0..3 {
                        let tgt = &pm.target[alpha_id][mode_id];
                        let is_beau = mode_id == 1;

                        for w in ws..we {
                            // Compute d0, d1, d2
                            let d0 = if is_beau {
                                (txt[w + kp[0]] + 26 - tgt[0]) % 26
                            } else {
                                (tgt[0] + 26 - txt[w + kp[0]]) % 26
                            };
                            let d1 = if is_beau {
                                (txt[w + kp[1]] + 26 - tgt[1]) % 26
                            } else {
                                (tgt[1] + 26 - txt[w + kp[1]]) % 26
                            };
                            let d2 = if is_beau {
                                (txt[w + kp[2]] + 26 - tgt[2]) % 26
                            } else {
                                (tgt[2] + 26 - txt[w + kp[2]]) % 26
                            };

                            // Fast check for >= 22/24 (at most 2 mismatches):
                            // Candidate constants are distinct values in {d0, d1, d2}
                            let cands = [d0, d1, d2];
                            let mut checked_len = 1usize;
                            let mut uniq = [d0, 255, 255];
                            if cands[1] != uniq[0] {
                                uniq[checked_len] = cands[1];
                                checked_len += 1;
                            }
                            if cands[2] != uniq[0] && (checked_len == 1 || cands[2] != uniq[1]) {
                                uniq[checked_len] = cands[2];
                                checked_len += 1;
                            }

                            for ci in 0..checked_len {
                                let cand = uniq[ci];
                                let mut miss = 0usize;
                                for i in 0..24 {
                                    let d = if is_beau {
                                        (txt[w + kp[i]] + 26 - tgt[i]) % 26
                                    } else {
                                        (tgt[i] + 26 - txt[w + kp[i]]) % 26
                                    };
                                    if d != cand {
                                        miss += 1;
                                        if miss > 2 {
                                            break;
                                        }
                                    }
                                }
                                if miss <= 2 {
                                    let sc = 24 - miss;
                                    if sc > max_sub_score {
                                        max_sub_score = sc;
                                    }
                                    count_22plus += 1;
                                    if local_hits.len() < 30 {
                                        local_hits.push(Hit {
                                            kind: "sub_22plus".to_string(),
                                            map_id: pm.id,
                                            alpha: alpha_names[alpha_id],
                                            mode: mode_names[mode_id],
                                            window: w,
                                            score: sc,
                                            detail: format!("const={}", cand),
                                        });
                                    }
                                    break;
                                }
                            }

                            // Part B1: Inter-block shift delta in {-2, -1, +1, +2} (24/24 exact, also 23/24)
                            // First check if first block (0..13) has <= 1 mismatch with d0 or d1
                            let mut b1_const = 255u8;
                            let mut b1_miss = 99usize;
                            for &cand in &[d0, d1] {
                                let mut m1 = 0usize;
                                for i in 0..13 {
                                    let d = if is_beau {
                                        (txt[w + kp[i]] + 26 - tgt[i]) % 26
                                    } else {
                                        (tgt[i] + 26 - txt[w + kp[i]]) % 26
                                    };
                                    if d != cand {
                                        m1 += 1;
                                        if m1 > 1 {
                                            break;
                                        }
                                    }
                                }
                                if m1 < b1_miss {
                                    b1_miss = m1;
                                    b1_const = cand;
                                }
                                if m1 == 0 {
                                    break;
                                }
                            }
                            if b1_miss <= 1 {
                                for delta in [-2isize, -1, 1, 2] {
                                    let w2_i = w as isize + delta;
                                    if w2_i < 0 || (w2_i as usize) + 96 >= n {
                                        continue;
                                    }
                                    let w2 = w2_i as usize;
                                    let mut m2 = b1_miss;
                                    for i in 13..24 {
                                        let d = if is_beau {
                                            (txt[w2 + kp[i]] + 26 - tgt[i]) % 26
                                        } else {
                                            (tgt[i] + 26 - txt[w2 + kp[i]]) % 26
                                        };
                                        if d != b1_const {
                                            m2 += 1;
                                            if m2 > 1 {
                                                break;
                                            }
                                        }
                                    }
                                    if m2 <= 1 {
                                        count_indel += 1;
                                        if local_hits.len() < 30 {
                                            local_hits.push(Hit {
                                                kind: "block_shift".to_string(),
                                                map_id: pm.id,
                                                alpha: alpha_names[alpha_id],
                                                mode: mode_names[mode_id],
                                                window: w,
                                                score: 24 - m2,
                                                detail: format!("delta={},const={}", delta, b1_const),
                                            });
                                        }
                                    }
                                }
                            }

                            // Part B2: Intra-block 1-char indel (map 0 = identity, map 1 = reversed)
                            // split s in 1..24, delta in {-1, +1}, exact 24/24
                            if pm.id <= 1 && w >= 1 && w + 97 < n {
                                // Only trigger if prefix up to s matches d0 or suffix matches d23!
                                // Fast check: compute d_prefix matches with d0
                                let mut pre_match = 1usize;
                                while pre_match < 24 {
                                    let d = if is_beau {
                                        (txt[w + kp[pre_match]] + 26 - tgt[pre_match]) % 26
                                    } else {
                                        (tgt[pre_match] + 26 - txt[w + kp[pre_match]]) % 26
                                    };
                                    if d == d0 {
                                        pre_match += 1;
                                    } else {
                                        break;
                                    }
                                }
                                if pre_match < 24 {
                                    for delta in [-1isize, 1] {
                                        let w2 = (w as isize + delta) as usize;
                                        // Check if all i in pre_match..24 match d0 at w2
                                        let mut ok = true;
                                        for i in pre_match..24 {
                                            let d = if is_beau {
                                                (txt[w2 + kp[i]] + 26 - tgt[i]) % 26
                                            } else {
                                                (tgt[i] + 26 - txt[w2 + kp[i]]) % 26
                                            };
                                            if d != d0 {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if ok {
                                            count_indel += 1;
                                            if local_hits.len() < 30 {
                                                local_hits.push(Hit {
                                                    kind: "intra_indel".to_string(),
                                                    map_id: pm.id,
                                                    alpha: alpha_names[alpha_id],
                                                    mode: mode_names[mode_id],
                                                    window: w,
                                                    score: 24,
                                                    detail: format!("split={},delta={},const={}", pre_match, delta, d0),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut guard = results.lock().unwrap();
            guard.0 = guard.0.max(max_sub_score);
            guard.1 += count_22plus;
            guard.2 += count_indel;
            for h in local_hits {
                if guard.3.len() < 50 {
                    guard.3.push(h);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    Arc::try_unwrap(results).unwrap().into_inner().unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn shuffle(&mut self, arr: &mut [u8]) {
        for i in (1..arr.len()).rev() {
            let j = (self.next() as usize) % (i + 1);
            arr.swap(i, j);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    // Usage:
    //   rk_error_tolerant_exact <maps_tsv> <text_alpha_path> <threads> <n_shuffles> [ct_override]
    let maps_path = &args[1];
    let text_path = &args[2];
    let n_threads: usize = args[3].parse().unwrap_or(12);
    let n_shuffles: usize = args[4].parse().unwrap_or(0);
    let ct_override = args.get(5).map(|s| s.as_bytes());

    let t0 = Instant::now();
    let maps = load_maps(maps_path);
    let raw = fs::read_to_string(text_path).expect("failed to read text");
    let std_map = build_alpha_map(STD_ALPHA);
    let kry_map = build_alpha_map(KRY_ALPHA);
    let mut text_std = Vec::with_capacity(raw.len());
    let mut text_kry = Vec::with_capacity(raw.len());
    for b in raw.bytes() {
        let s = std_map[b as usize];
        if s != 255 {
            text_std.push(s);
            text_kry.push(kry_map[b as usize]);
        }
    }

    let ct_use = ct_override.unwrap_or(K4_CT);
    let (max_sc, cnt_22, cnt_indel, hits) = scan_text(&text_std, &text_kry, ct_use, &maps, n_threads);

    let mut shuf_22_total = 0usize;
    let mut shuf_indel_total = 0usize;
    let mut shuf_with_any = 0usize;
    if n_shuffles > 0 {
        let mut rng = Rng(20261208_115u64 ^ (text_std.len() as u64));
        for _ in 0..n_shuffles {
            let mut buf = K4_CT.to_vec();
            rng.shuffle(&mut buf);
            let (_, s22, sind, _) = scan_text(&text_std, &text_kry, &buf, &maps, n_threads);
            shuf_22_total += s22;
            shuf_indel_total += sind;
            if s22 > 0 || sind > 0 {
                shuf_with_any += 1;
            }
        }
    }

    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"chars\": {},\n", text_std.len()));
    out.push_str(&format!("  \"windows\": {},\n", text_std.len().saturating_sub(96)));
    out.push_str(&format!("  \"elapsed_sec\": {:.3},\n", t0.elapsed().as_secs_f64()));
    out.push_str(&format!("  \"max_sub_score\": {},\n", max_sc));
    out.push_str(&format!("  \"hits_sub_22plus\": {},\n", cnt_22));
    out.push_str(&format!("  \"hits_indel\": {},\n", cnt_indel));
    out.push_str(&format!("  \"shuffles_tested\": {},\n", n_shuffles));
    out.push_str(&format!("  \"shuffles_with_any_hit\": {},\n", shuf_with_any));
    out.push_str(&format!("  \"shuffles_sub_22plus_total\": {},\n", shuf_22_total));
    out.push_str(&format!("  \"shuffles_indel_total\": {},\n", shuf_indel_total));
    out.push_str("  \"hits\": [\n");
    for (i, h) in hits.iter().enumerate() {
        let comma = if i + 1 < hits.len() { "," } else { "" };
        out.push_str(&format!(
            "    {{\"kind\":\"{}\",\"map_id\":{},\"alpha\":\"{}\",\"mode\":\"{}\",\"window\":{},\"score\":{},\"detail\":\"{}\"}}{}\n",
            h.kind, h.map_id, h.alpha, h.mode, h.window, h.score, h.detail, comma
        ));
    }
    out.push_str("  ]\n}\n");
    let mut stdout = std::io::stdout();
    stdout.write_all(out.as_bytes()).unwrap();
}
