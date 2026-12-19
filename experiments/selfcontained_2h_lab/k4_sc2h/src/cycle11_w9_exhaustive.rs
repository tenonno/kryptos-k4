// Cycle 11: EXHAUSTIVE Width-9 Columnar Transposition (ALL 9! = 362,880 perms x fwd/inv = 725,760 perms!)
//   11A) Exact Periodic Polyalphabetic (p=2..12 x 6 modes x both orders) = ~95.8M exact configs
//   11B) Exact Fwd/Rev CT-Autokey (L=1..12 x 4 keyed alphabets x 3 modes x 26 shifts) = ~5.43B exact configs
//   11C) Exact Sculpture-Internal Running Key (K0-K3 PT & CT 3,010 windows x 6 modes x 26 shifts)
//        = ~340.8 BILLION exact configurations!
//   Total: ~346.3 BILLION exact configurations with ZERO heuristic approximation!

use crate::common::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const K0_TXT: &str = "VIRTUALLYINVISIBLESHADOWFORCESLUCIDMEMORYTISYOURPOSITIONSOSRQDIGETALINTERPRETATU";
const K1_PT: &str = "BETWEENSUBTLESHADINGANDTHEABSENCEOFLIGHTLIESTHENUANCEOFIQLUSION";
const K2_PT: &str = "ITWASTOTALLYINVISIBLEHOWSTHATPOSSIBLETHEYUSEDTHEEARTHSMAGNETICFIELDXTHEINFORMATIONWASGATHEREDANDTRANSMITTEDUNDERGRUUNDTOANUNKNOWNLOCATIONXDOESLANGLEYKNOWABOUTTHISTHEYSHOULDITSBURIEDOUTTHERESOMEWHEREXWHOKNOWSTHEEXACTLOCATIONONLYWWTHISWASHISLASTMESSAGEXTHIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSNORTHSEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWESTXLAYERTWO";
const K3_PT: &str = "SLOWLYDESPARATLYSLOWLYTHEREMAINSOFPASSAGEDEBRISTHATENCUMBEREDTHELOWERPARTOFTHEDOORWAYWASREMOVEDWITHTREMBLINGHANDSIMADEATINYBREACHINTHEUPPERLEFTHANDCORNERANDTHENWIDENINGTHEHOLEALITTLEIINSERTEDTHECANDLEANDPEEREDINTHEHOTAIRESCAPINGFROMTHECHAMBERCAUSEDTHEFLAMETOFLICKERBUTPRESENTLYDETAILSOFTHEROOMWITHINEMERGEDFROMTHEMISTXCANYOUSEEANYTHINGQ";
const K1_CT: &str = "EMUFPHZLRFAXYUSDJKZLDKRNSHGNFIVJYQTQUXQBQVYUVLLTREVJYQTMKYRDMFD";
const K2_CT: &str = "VFPJUDEEHZWETZYVGWHKKQETGFQJNCEGGWHKKDQMCPFQZDQMMIAGPFXHQRLGTIMVMZJANQLVKQEDAGDVFRPJUNGEUNAQZGZLECGYUXUEENJTBJLBQCRTBJDFHRRYIZETKZEMVDUFKSJHKFWHKUWQLSZFTIHHDDDUVHDWKBFUFPWNTDFIYCUQZEREEVLDKFEZMOQQJLTTUGSYQPFEUNLAVIDXFLGGTEZFKZBSFDQVGOGIPUFXHHDRKFFHQNTGPUAECNUVPDJMQCLQUMUNEDFQELZZVRRGKFFVOEEXBDMVPNFQXEZLGREDNQFMPNZGLFLPMRJQYALMGNUVPDXVKPDQUMEBEDMHDAFMJGZNUPLGEWJLLAETG";
const K3_CT: &str = "ENDYAHROHNLSRHEOCPTEOIBIDYSHNAIACHTNREYULDSLLSLLNOHSNOSMRWXMNETPRNGATIHNRARPESLNNELEBLPIIACAEWMTWNDITEENRAHCTENEUDRETNHAEOETFOLSEDTIWENHAEIOYTEYQHEENCTAYCREIFTBRSPAMHHEWENATAMATEGYEERLBTEEFOASFIOTUETUAEOTOARMAEERTNRTIBSEDDNIAAHTTMSTEWPIEROAGRIEWFEBAECTDDHILCEIHSITEGOEAOSDDRYDLORITRKLMLEHAGTDHARDPNEOHMGFMFEUHEECDMRIPFEIMEHNLSSTTRTVDOHW";

fn next_permutation(a: &mut [usize]) -> bool {
    let n = a.len();
    if n < 2 { return false; }
    let mut i = n - 2;
    while a[i] >= a[i + 1] {
        if i == 0 { return false; }
        i -= 1;
    }
    let mut j = n - 1;
    while a[j] <= a[i] { j -= 1; }
    a.swap(i, j);
    a[i + 1..].reverse();
    true
}

fn invert_perm(p: &[usize; N]) -> [usize; N] {
    let mut inv = [0usize; N];
    for i in 0..N { inv[p[i]] = i; }
    inv
}

fn make_keyed_alpha(kw: &str) -> [u8; 26] {
    let mut seen = [false; 26];
    let mut out = [0u8; 26];
    let mut k = 0usize;
    for b in kw.bytes() {
        let v = (b - b'A') as usize;
        if !seen[v] { seen[v] = true; out[k] = v as u8; k += 1; }
    }
    for v in 0..26 {
        if !seen[v] { out[k] = v as u8; k += 1; }
    }
    out
}

pub fn run_cycle11(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 11: EXHAUSTIVE Width-9 Columnar (ALL 725,760 perms = ~346.3B!)");
    println!("================================================================");

    let en_bg = Arc::new(build_en_bigram_table());
    let k4_vec = str_to_nums(K4_CT_STR);
    let mut ct_std = [0u8; N];
    ct_std.copy_from_slice(&k4_vec);

    let std_a: [u8; 26] = core::array::from_fn(|i| i as u8);
    let kry_a = kryptos_alpha();
    let inv_kry = invert_alpha(&kry_a);
    let mut ct_kry = [0u8; N];
    for i in 0..N { ct_kry[i] = inv_kry[ct_std[i] as usize]; }
    let pt_crib_std: [u8; 24] = core::array::from_fn(|k| CRIBS[k].1);
    let pt_crib_kry: [u8; 24] = core::array::from_fn(|k| inv_kry[CRIBS[k].1 as usize]);

    // Precompute 3,010 sculpture windows
    let pt_full = format!("{}{}{}{}", K0_TXT, K1_PT, K2_PT, K3_PT);
    let pt_rev: String = pt_full.chars().rev().collect();
    let ct_full = format!("{}{}{}{}", K0_TXT, K1_CT, K2_CT, K3_CT);
    let ct_rev: String = ct_full.chars().rev().collect();
    let mut win_std: Vec<[u8; 24]> = Vec::new();
    let mut win_kry: Vec<[u8; 24]> = Vec::new();
    let mut win_labels: Vec<String> = Vec::new();
    for (sname, st) in [("PT_fwd", pt_full), ("PT_rev", pt_rev), ("CT_fwd", ct_full), ("CT_rev", ct_rev)] {
        let ns = str_to_nums(&st);
        let nk: Vec<u8> = ns.iter().map(|&x| inv_kry[x as usize]).collect();
        for off in 0..=(ns.len() - N) {
            let mut ws = [0u8; 24];
            let mut wk = [0u8; 24];
            for k in 0..24 {
                let p = CRIBS[k].0;
                ws[k] = ns[off + p];
                wk[k] = nk[off + p];
            }
            win_std.push(ws);
            win_kry.push(wk);
            win_labels.push(format!("{}@{}", sname, off));
        }
    }
    let ws_arc = Arc::new(win_std);
    let wk_arc = Arc::new(win_kry);
    let wl_arc = Arc::new(win_labels);

    let pal_a = make_keyed_alpha("PALIMPSEST");
    let abs_a = make_keyed_alpha("ABSCISSA");
    let inv_pal = invert_alpha(&pal_a);
    let inv_abs = invert_alpha(&abs_a);
    let mut ct_pal = [0u8; N];
    let mut ct_abs = [0u8; N];
    for i in 0..N {
        ct_pal[i] = inv_pal[ct_std[i] as usize];
        ct_abs[i] = inv_abs[ct_std[i] as usize];
    }
    let pt_crib_pal: [u8; 24] = core::array::from_fn(|k| inv_pal[CRIBS[k].1 as usize]);
    let pt_crib_abs: [u8; 24] = core::array::from_fn(|k| inv_abs[CRIBS[k].1 as usize]);

    // Partition all 9! permutations by first column (0..9) -> 9 * 40,320 = 362,880,
    // or partition by first 2 columns (9*8 = 72 blocks of 5,040 perms each!) for load-balanced 16-thread execution!
    let mut blocks: Vec<(usize, usize)> = Vec::with_capacity(72);
    for c0 in 0..9 {
        for c1 in 0..9 {
            if c0 != c1 { blocks.push((c0, c1)); }
        }
    }
    let blocks_arc = Arc::new(blocks);
    let ev_11a = Arc::new(AtomicU64::new(0));
    let ev_11b = Arc::new(AtomicU64::new(0));
    let ev_11c = Arc::new(AtomicU64::new(0));

    let mut ths = Vec::new();
    let ch = (blocks_arc.len() + num_threads - 1) / num_threads;
    for tid in 0..num_threads {
        let ba = Arc::clone(&blocks_arc);
        let wsa = Arc::clone(&ws_arc);
        let wka = Arc::clone(&wk_arc);
        let wla = Arc::clone(&wl_arc);
        let bg = Arc::clone(&en_bg);
        let e11a = Arc::clone(&ev_11a);
        let e11b = Arc::clone(&ev_11b);
        let e11c = Arc::clone(&ev_11c);
        let s = tid * ch;
        let e = (s + ch).min(ba.len());

        ths.push(thread::spawn(move || {
            let mut best_a = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
            let mut best_b = (0usize, String::new());
            let mut best_c = (0usize, String::new());
            let mut la = 0u64;
            let mut lb = 0u64;
            let mut lc = 0u64;
            let nw = wsa.len();

            for bi in s..e {
                let (c0, c1) = ba[bi];
                let mut rest: Vec<usize> = (0..9).filter(|&x| x != c0 && x != c1).collect();
                let mut ord = [0usize; 9];
                ord[0] = c0;
                ord[1] = c1;

                loop {
                    for i in 0..7 { ord[2 + i] = rest[i]; }
                    let mut pf = [0usize; N];
                    columnar_perm(N, &ord, &mut pf);
                    let pi = invert_perm(&pf);

                    for (dir_tag, perm) in [("fwd", &pf), ("inv", &pi)] {
                        // Precompute 6 difference arrays
                        let mut ds0 = [0u8; 24]; let mut ds1 = [0u8; 24]; let mut ds2 = [0u8; 24];
                        let mut dk0 = [0u8; 24]; let mut dk1 = [0u8; 24]; let mut dk2 = [0u8; 24];
                        for k in 0..24 {
                            let cpos = perm[CRIBS[k].0];
                            let cs = ct_std[cpos] as i32; let ps = pt_crib_std[k] as i32;
                            ds0[k] = (cs - ps).rem_euclid(26) as u8;
                            ds1[k] = (cs + ps).rem_euclid(26) as u8;
                            ds2[k] = (ps - cs).rem_euclid(26) as u8;
                            let ck = ct_kry[cpos] as i32; let pk = pt_crib_kry[k] as i32;
                            dk0[k] = (ck - pk).rem_euclid(26) as u8;
                            dk1[k] = (ck + pk).rem_euclid(26) as u8;
                            dk2[k] = (pk - ck).rem_euclid(26) as u8;
                        }

                        // 11A: Periodic p=2..12
                        let mode_arrs = [
                            (&ds0, false, 0u8), (&ds1, false, 1u8), (&ds2, false, 2u8),
                            (&dk0, true, 0u8),  (&dk1, true, 1u8),  (&dk2, true, 2u8),
                        ];
                        for &(req_k, use_kry, mode) in &mode_arrs {
                            for sub_first in [true, false] {
                                for p in 2..=12usize {
                                    la += 1;
                                    let mut votes = [[0u8; 26]; 12];
                                    for k in 0..24 {
                                        let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                        votes[kp % p][req_k[k] as usize] += 1;
                                    }
                                    let mut hits = 0usize;
                                    for r in 0..p {
                                        let mut bv = 0u8;
                                        for kv in 0..26 { if votes[r][kv] > bv { bv = votes[r][kv]; } }
                                        hits += bv as usize;
                                    }
                                    if hits >= 22 && hits >= best_a.0 {
                                        let mut votes_e = [[0u8; 26]; 12];
                                        for k in 0..13 {
                                            let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                            votes_e[kp % p][req_k[k] as usize] += 1;
                                        }
                                        let mut key = [0u8; 12]; let mut key_e = [255u8; 12];
                                        for r in 0..p {
                                            let mut bv = 0u8; let mut bk = 0u8;
                                            let mut bve = 0u8; let mut bke = 255u8;
                                            for kv in 0..26 {
                                                if votes[r][kv] > bv { bv = votes[r][kv]; bk = kv as u8; }
                                                if votes_e[r][kv] > bve { bve = votes_e[r][kv]; bke = kv as u8; }
                                            }
                                            key[r] = bk; key_e[r] = bke;
                                        }
                                        let mut cv = 0usize;
                                        for k in 13..24 {
                                            let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                            if key_e[kp % p] == req_k[k] { cv += 1; }
                                        }
                                        if hits > best_a.0 || (hits == best_a.0 && cv > best_a.1) {
                                            let ct_all = if use_kry { &ct_kry } else { &ct_std };
                                            let alpha = if use_kry { &kry_a } else { &std_a };
                                            let mut pt_buf = [0u8; N];
                                            for j in 0..N {
                                                let cpos = perm[j];
                                                let c = ct_all[cpos] as i32;
                                                let kv = key[(if sub_first { j } else { cpos }) % p] as i32;
                                                let pv = match mode {
                                                    0 => (c - kv).rem_euclid(26),
                                                    1 => (kv - c).rem_euclid(26),
                                                    _ => (c + kv).rem_euclid(26),
                                                } as usize;
                                                pt_buf[j] = alpha[pv];
                                            }
                                            best_a = (hits, cv, bigram_avg(&pt_buf, &bg), ioc(&pt_buf),
                                                format!("ord={:?} {} kry={} m={} sf={} p={} | {}", ord, dir_tag, use_kry, mode, sub_first, p, &nums_to_str(&pt_buf)[..36]));
                                        }
                                    }
                                }
                            }
                        }

                        // 11B: Fwd/Rev CT-Autokey L=1..12 on 4 Keyed Alphabets
                        for (aname, ct_a, pt_c) in [
                            ("STD", &ct_std, &pt_crib_std),
                            ("KRY", &ct_kry, &pt_crib_kry),
                            ("PAL", &ct_pal, &pt_crib_pal),
                            ("ABS", &ct_abs, &pt_crib_abs),
                        ] {
                            for rev in [false, true] {
                                for lag in 1..=12usize {
                                    for mode in 0u8..3 {
                                        let mut cnt = [0u8; 26];
                                        for k in 0..24 {
                                            let pos = CRIBS[k].0;
                                            let kp_opt = if !rev {
                                                if pos >= lag { Some(pos - lag) } else { None }
                                            } else {
                                                if pos + lag < N { Some(pos + lag) } else { None }
                                            };
                                            if let Some(kp) = kp_opt {
                                                let ci = ct_a[perm[pos]] as i32;
                                                let ki = ct_a[perm[kp]] as i32;
                                                let pi = pt_c[k] as i32;
                                                let d = match mode {
                                                    0 => (ci - pi - ki).rem_euclid(26),
                                                    1 => (ci + pi - ki).rem_euclid(26),
                                                    _ => (pi - ci - ki).rem_euclid(26),
                                                } as usize;
                                                cnt[d] += 1;
                                            }
                                        }
                                        let mut mx = 0u8;
                                        for &v in &cnt { if v > mx { mx = v; } }
                                        lb += 26;
                                        if (mx as usize) > best_b.0 {
                                            best_b = (mx as usize, format!("ord={:?} {} {} rev={} L={} m={}", ord, dir_tag, aname, rev, lag, mode));
                                        }
                                    }
                                }
                            }
                        }

                        // 11C: Sculpture-Internal RK (3,010 windows x 6 modes x 26 shifts)
                        for wi in 0..nw {
                            let ws = &wsa[wi];
                            let wk = &wka[wi];
                            let pairs: [(&[u8; 24], &[u8; 24], &str); 6] = [
                                (&ds0, ws, "STD/vig"), (&ds1, ws, "STD/beau"), (&ds2, ws, "STD/vbeau"),
                                (&dk0, wk, "KRY/vig"), (&dk1, wk, "KRY/beau"), (&dk2, wk, "KRY/vbeau"),
                            ];
                            for &(da, wa, tag) in &pairs {
                                let mut cnt = [0u8; 26];
                                for k in 0..24 {
                                    let d = if da[k] >= wa[k] { da[k] - wa[k] } else { da[k] + 26 - wa[k] };
                                    cnt[d as usize] += 1;
                                }
                                let mut mx = 0u8;
                                for &v in &cnt { if v > mx { mx = v; } }
                                if (mx as usize) > best_c.0 {
                                    best_c = (mx as usize, format!("ord={:?} {} {} {}", ord, dir_tag, tag, wla[wi]));
                                }
                            }
                            lc += 156;
                        }
                    }

                    if !next_permutation(&mut rest) { break; }
                }
            }
            e11a.fetch_add(la, Ordering::Relaxed);
            e11b.fetch_add(lb, Ordering::Relaxed);
            e11c.fetch_add(lc, Ordering::Relaxed);
            (best_a, best_b, best_c)
        }));
    }

    let mut ba_all = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
    let mut bb_all = (0usize, String::new());
    let mut bc_all = (0usize, String::new());
    for h in ths {
        let (a, b, c) = h.join().unwrap();
        if a.0 > ba_all.0 || (a.0 == ba_all.0 && a.1 > ba_all.1) { ba_all = a; }
        if b.0 > bb_all.0 { bb_all = b; }
        if c.0 > bc_all.0 { bc_all = c; }
    }
    let ta = ev_11a.load(Ordering::Relaxed);
    let tb = ev_11b.load(Ordering::Relaxed);
    let tc = ev_11c.load(Ordering::Relaxed);
    let tot = ta + tb + tc;
    println!("  [11A Exact w=9 Periodic     ({:>12} evals)] best={:2}/24 CV={:2}/11 bg={:.4} IoC={:.4} ({})", ta, ba_all.0, ba_all.1, ba_all.2, ba_all.3, ba_all.4);
    println!("  [11B Exact w=9 CT-Autokey   ({:>12} evals)] best={:2}/24 ({})", tb, bb_all.0, bb_all.1);
    println!("  [11C Exact w=9 Sculpture RK ({:>12} evals)] best={:2}/24 ({})", tc, bc_all.0, bc_all.1);
    println!(
        "Cycle 11 COMPLETE: {} evaluations in {:.2}s ({:.2}B/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e9 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
