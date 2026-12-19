// Cycle 10: EXHAUSTIVE Width-8 Columnar Transposition (ALL 8! = 40,320 perms x fwd/inv = 80,640 perms)
//   10A) Exact Periodic Polyalphabetic (p=2..12 x 6 modes x Sub->Trans & Trans->Sub) = ~10.6M exact configs
//   10B) Exact Fwd/Rev CT-Autokey (L=1..12 x 4 keyed alphabets x 3 modes x 26 shifts) = ~604M exact configs
//   10C) Exact Sculpture-Internal Running Key (K0-K3 PT & CT 3,010 windows x 6 modes x 26 shifts)
//        = ~37.8 BILLION exact configurations!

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

pub fn run_cycle10(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 10: EXHAUSTIVE Width-8 Columnar (ALL 80,640 perms)");
    println!("  10A: Periodic Sub | 10B: CT-Autokey | 10C: Sculpture RK (~37.8B)");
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

    // Generate ALL 8! x 2 = 80,640 permutations
    let mut perms_w8: Vec<[usize; N]> = Vec::with_capacity(80_640);
    let mut ord: Vec<usize> = (0..8).collect();
    loop {
        let mut p = [0usize; N];
        columnar_perm(N, &ord, &mut p);
        perms_w8.push(p);
        perms_w8.push(invert_perm(&p));
        if !next_permutation(&mut ord) { break; }
    }
    let perms_arc = Arc::new(perms_w8);
    println!("  Generated {} exact w=8 permutations (fwd & inv).", perms_arc.len());

    // --- 10A: Exact Periodic Polyalphabetic p=2..12 x 6 modes x both orders ---
    let ev_10a = Arc::new(AtomicU64::new(0));
    let mut ths = Vec::new();
    let ch = (perms_arc.len() + num_threads - 1) / num_threads;
    for tid in 0..num_threads {
        let pa = Arc::clone(&perms_arc);
        let bg = Arc::clone(&en_bg);
        let ev = Arc::clone(&ev_10a);
        let s = tid * ch;
        let e = (s + ch).min(pa.len());
        ths.push(thread::spawn(move || {
            let mut best = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
            let mut local_ev = 0u64;
            for idx in s..e {
                let perm = &pa[idx];
                for use_kry in [false, true] {
                    let ct_all = if use_kry { &ct_kry } else { &ct_std };
                    let pt_c = if use_kry { &pt_crib_kry } else { &pt_crib_std };
                    let alpha = if use_kry { &kry_a } else { &std_a };
                    for mode in 0u8..3 {
                        let mut req_k = [0u8; 24];
                        for k in 0..24 {
                            let c = ct_all[perm[CRIBS[k].0]] as i32;
                            let pv = pt_c[k] as i32;
                            req_k[k] = match mode {
                                0 => (c - pv).rem_euclid(26),
                                1 => (c + pv).rem_euclid(26),
                                _ => (pv - c).rem_euclid(26),
                            } as u8;
                        }
                        for sub_first in [true, false] {
                            for p in 2..=12usize {
                                local_ev += 1;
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
                                if hits >= 21 && hits >= best.0 {
                                    // Strict CV + full decrypt
                                    let mut votes_e = [[0u8; 26]; 12];
                                    for k in 0..13 {
                                        let kp = if sub_first { CRIBS[k].0 } else { perm[CRIBS[k].0] };
                                        votes_e[kp % p][req_k[k] as usize] += 1;
                                    }
                                    let mut key = [0u8; 12];
                                    let mut key_e = [255u8; 12];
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
                                    if hits > best.0 || (hits == best.0 && cv > best.1) {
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
                                        best = (hits, cv, bigram_avg(&pt_buf, &bg), ioc(&pt_buf),
                                            format!("perm#{} kry={} m={} sf={} p={} | {}", idx, use_kry, mode, sub_first, p, &nums_to_str(&pt_buf)[..40]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ev.fetch_add(local_ev, Ordering::Relaxed);
            best
        }));
    }
    let mut best_10a = (0usize, 0usize, -999.0f64, 0.0f64, String::new());
    for h in ths {
        let r = h.join().unwrap();
        if r.0 > best_10a.0 || (r.0 == best_10a.0 && r.1 > best_10a.1) { best_10a = r; }
    }
    println!("  [10A Exact w=8 Periodic ({} evals)] best={}/24 CV={}/11 bg={:.4} IoC={:.4} ({})",
        ev_10a.load(Ordering::Relaxed), best_10a.0, best_10a.1, best_10a.2, best_10a.3, best_10a.4);

    // --- 10B: Exact w=8 x Fwd/Rev CT-Autokey (L=1..12) on 4 Keyed Alphabets ---
    let ev_10b = Arc::new(AtomicU64::new(0));
    let pal_a = make_keyed_alpha("PALIMPSEST");
    let abs_a = make_keyed_alpha("ABSCISSA");
    for (aname, alpha) in [("STD", std_a), ("KRYPTOS", kry_a), ("PALIMPSEST", pal_a), ("ABSCISSA", abs_a)] {
        let inv_a = invert_alpha(&alpha);
        let mut ct_a = [0u8; N];
        for i in 0..N { ct_a[i] = inv_a[ct_std[i] as usize]; }
        let pt_c: [u8; 24] = core::array::from_fn(|k| inv_a[CRIBS[k].1 as usize]);
        let mut ths = Vec::new();
        for tid in 0..num_threads {
            let pa = Arc::clone(&perms_arc);
            let ev = Arc::clone(&ev_10b);
            let s = tid * ch;
            let e = (s + ch).min(pa.len());
            ths.push(thread::spawn(move || {
                let mut bh = 0usize;
                let mut bi = String::new();
                let mut lev = 0u64;
                for idx in s..e {
                    let p = &pa[idx];
                    for rev in [false, true] {
                        for lag in 1..=12usize {
                            for mode in 0u8..3 {
                                let mut cnt = [0u8; 26];
                                for k in 0..24 {
                                    let pos = CRIBS[k].0;
                                    let kpos_opt = if !rev {
                                        if pos >= lag { Some(pos - lag) } else { None }
                                    } else {
                                        if pos + lag < N { Some(pos + lag) } else { None }
                                    };
                                    if let Some(kp) = kpos_opt {
                                        let ci = ct_a[p[pos]] as i32;
                                        let ki = ct_a[p[kp]] as i32;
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
                                lev += 26;
                                if (mx as usize) > bh {
                                    bh = mx as usize;
                                    bi = format!("perm#{} rev={} L={} m={}", idx, rev, lag, mode);
                                }
                            }
                        }
                    }
                }
                ev.fetch_add(lev, Ordering::Relaxed);
                (bh, bi)
            }));
        }
        let mut best_b = (0usize, String::new());
        for h in ths {
            let r = h.join().unwrap();
            if r.0 > best_b.0 { best_b = r; }
        }
        println!("  [10B Exact w=8 CT-Autokey {:<10}] best={:2}/24 ({})", aname, best_b.0, best_b.1);
    }

    // --- 10C: Exact w=8 x Sculpture-Internal Running Key (3,010 windows x 6 modes x 26 shifts = ~37.8B!) ---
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
    let ev_10c = Arc::new(AtomicU64::new(0));
    let mut ths = Vec::new();
    for tid in 0..num_threads {
        let pa = Arc::clone(&perms_arc);
        let wsa = Arc::clone(&ws_arc);
        let wka = Arc::clone(&wk_arc);
        let wla = Arc::clone(&wl_arc);
        let ev = Arc::clone(&ev_10c);
        let s = tid * ch;
        let e = (s + ch).min(pa.len());
        ths.push(thread::spawn(move || {
            let mut bh = 0usize;
            let mut bi = String::new();
            let mut lev = 0u64;
            let nw = wsa.len();
            for idx in s..e {
                let perm = &pa[idx];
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
                        if (mx as usize) > bh {
                            bh = mx as usize;
                            bi = format!("perm#{} {} {}", idx, tag, wla[wi]);
                        }
                    }
                    lev += 156;
                }
            }
            ev.fetch_add(lev, Ordering::Relaxed);
            (bh, bi)
        }));
    }
    let mut best_10c = (0usize, String::new());
    for h in ths {
        let r = h.join().unwrap();
        if r.0 > best_10c.0 { best_10c = r; }
    }
    println!("  [10C Exact w=8 Sculpture RK ({} evals)] best={:2}/24 ({})",
        ev_10c.load(Ordering::Relaxed), best_10c.0, best_10c.1);

    let tot = ev_10a.load(Ordering::Relaxed) + ev_10b.load(Ordering::Relaxed) + ev_10c.load(Ordering::Relaxed);
    println!(
        "Cycle 10 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
