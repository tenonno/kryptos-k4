// Cycle 7: Exhaustive Self-Contained Sculpture-Internal Running Key
//          (K0 + K1 + K2 + K3 Plaintext & Ciphertext, fwd & rev, all ~3,000 windows)
//          x ALL 5,912 Columnar Transpositions (w=2..7, fwd & inv = 11,824 perms)
//          x STD/KRYPTOS x Vig/Beau/VBeau x 26 shifts (~5+ BILLION exact configs!)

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

pub fn run_cycle7(num_threads: usize) {
    let t_start = Instant::now();
    println!("================================================================");
    println!("CYCLE 7: Exhaustive Sculpture-Internal RK (K0-K3) x ALL w=2..7 Col");
    println!("================================================================");

    let k4_vec = str_to_nums(K4_CT_STR);
    let mut ct_std = [0u8; N];
    ct_std.copy_from_slice(&k4_vec);

    let kry_a = kryptos_alpha();
    let inv_kry = invert_alpha(&kry_a);
    let mut ct_kry = [0u8; N];
    for i in 0..N { ct_kry[i] = inv_kry[ct_std[i] as usize]; }
    let pt_crib_std: [u8; 24] = core::array::from_fn(|k| CRIBS[k].1);
    let pt_crib_kry: [u8; 24] = core::array::from_fn(|k| inv_kry[CRIBS[k].1 as usize]);

    // Build sculpture corpus (PT forward, PT rev, CT forward, CT rev)
    let pt_full = format!("{}{}{}{}", K0_TXT, K1_PT, K2_PT, K3_PT);
    let pt_rev: String = pt_full.chars().rev().collect();
    let ct_full = format!("{}{}{}{}", K0_TXT, K1_CT, K2_CT, K3_CT);
    let ct_rev: String = ct_full.chars().rev().collect();

    let streams_str = vec![
        ("PT_fwd", pt_full),
        ("PT_rev", pt_rev),
        ("CT_fwd", ct_full),
        ("CT_rev", ct_rev),
    ];

    // Pre-extract all 24-char crib-position key vectors for every window (fast cache-friendly scan!)
    let mut win_std: Vec<[u8; 24]> = Vec::new();
    let mut win_kry: Vec<[u8; 24]> = Vec::new();
    let mut win_labels: Vec<String> = Vec::new();

    for (sname, st) in &streams_str {
        let nums_s = str_to_nums(st);
        let nums_k: Vec<u8> = nums_s.iter().map(|&x| inv_kry[x as usize]).collect();
        for off in 0..=(nums_s.len() - N) {
            let mut ws = [0u8; 24];
            let mut wk = [0u8; 24];
            for k in 0..24 {
                let p = CRIBS[k].0;
                ws[k] = nums_s[off + p];
                wk[k] = nums_k[off + p];
            }
            win_std.push(ws);
            win_kry.push(wk);
            win_labels.push(format!("{}@{}", sname, off));
        }
    }
    println!("  Prepared {} sculpture windows x 11,824 perms (w=2..7 fwd/inv)", win_std.len());

    let mut all_perms: Vec<[usize; N]> = Vec::with_capacity(11_824);
    for w in 2..=7 {
        let mut ord: Vec<usize> = (0..w).collect();
        loop {
            let mut p = [0usize; N];
            columnar_perm(N, &ord, &mut p);
            all_perms.push(p);
            all_perms.push(invert_perm(&p));
            if !next_permutation(&mut ord) { break; }
        }
    }

    let perms_arc = Arc::new(all_perms);
    let ws_arc = Arc::new(win_std);
    let wk_arc = Arc::new(win_kry);
    let wl_arc = Arc::new(win_labels);
    let total_evals = Arc::new(AtomicU64::new(0));

    let mut ths = Vec::new();
    let ch = (perms_arc.len() + num_threads - 1) / num_threads;
    for tid in 0..num_threads {
        let pa = Arc::clone(&perms_arc);
        let wsa = Arc::clone(&ws_arc);
        let wka = Arc::clone(&wk_arc);
        let wla = Arc::clone(&wl_arc);
        let ev = Arc::clone(&total_evals);
        let s = tid * ch;
        let e = (s + ch).min(pa.len());
        ths.push(thread::spawn(move || {
            let mut best_hits = 0usize;
            let mut best_info = String::new();
            let mut local_ev = 0u64;
            let n_win = wsa.len();

            for idx in s..e {
                let perm = &pa[idx];
                // Precompute 6 base difference arrays (STD/KRY x Vig/Beau/VBeau) for this perm!
                let mut d_s0 = [0u8; 24];
                let mut d_s1 = [0u8; 24];
                let mut d_s2 = [0u8; 24];
                let mut d_k0 = [0u8; 24];
                let mut d_k1 = [0u8; 24];
                let mut d_k2 = [0u8; 24];
                for k in 0..24 {
                    let cpos = perm[CRIBS[k].0];
                    let cs = ct_std[cpos] as i32;
                    let ps = pt_crib_std[k] as i32;
                    d_s0[k] = (cs - ps).rem_euclid(26) as u8;
                    d_s1[k] = (cs + ps).rem_euclid(26) as u8;
                    d_s2[k] = (ps - cs).rem_euclid(26) as u8;

                    let ck = ct_kry[cpos] as i32;
                    let pk = pt_crib_kry[k] as i32;
                    d_k0[k] = (ck - pk).rem_euclid(26) as u8;
                    d_k1[k] = (ck + pk).rem_euclid(26) as u8;
                    d_k2[k] = (pk - ck).rem_euclid(26) as u8;
                }

                for wi in 0..n_win {
                    let ws = &wsa[wi];
                    let wk = &wka[wi];
                    // Check all 6 modes (26 shifts each via bincount!)
                    let pairs: [(&[u8; 24], &[u8; 24], &str); 6] = [
                        (&d_s0, ws, "STD/vig"),
                        (&d_s1, ws, "STD/beau"),
                        (&d_s2, ws, "STD/vbeau"),
                        (&d_k0, wk, "KRY/vig"),
                        (&d_k1, wk, "KRY/beau"),
                        (&d_k2, wk, "KRY/vbeau"),
                    ];
                    for &(d_arr, w_arr, tag) in &pairs {
                        let mut cnt = [0u8; 26];
                        for k in 0..24 {
                            let diff = if d_arr[k] >= w_arr[k] {
                                d_arr[k] - w_arr[k]
                            } else {
                                d_arr[k] + 26 - w_arr[k]
                            };
                            cnt[diff as usize] += 1;
                        }
                        let mut mx = 0u8;
                        for &v in &cnt {
                            if v > mx { mx = v; }
                        }
                        if (mx as usize) > best_hits {
                            best_hits = mx as usize;
                            best_info = format!("perm#{} {} {}", idx, tag, wla[wi]);
                        }
                    }
                    local_ev += 6 * 26;
                }
            }
            ev.fetch_add(local_ev, Ordering::Relaxed);
            (best_hits, best_info)
        }));
    }

    let mut best_all = (0usize, String::new());
    for h in ths {
        let r = h.join().unwrap();
        if r.0 > best_all.0 { best_all = r; }
    }
    let tot = total_evals.load(Ordering::Relaxed);
    println!(
        "  [Cycle 7 Exhaustive Result] best_crib={:2}/24 ({})",
        best_all.0, best_all.1
    );
    println!(
        "Cycle 7 COMPLETE: {} evaluations in {:.2}s ({:.2}M/sec)\n",
        tot,
        t_start.elapsed().as_secs_f64(),
        (tot as f64) / 1e6 / t_start.elapsed().as_secs_f64().max(1e-6)
    );
}
