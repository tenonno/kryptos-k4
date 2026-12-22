// H304: Exact Zero-Loss Verification of Sculpture-Tableau Non-Linear & Linear Chain-Addition
//       Key Expansion (`Tableau-Gromark`) & Base-10 Chain-Addition x 105,982 Transposition Routes:
//   - Part A (`ChainKey -> Trans`): ALL 26^L arbitrary primers for EVERY length L = 2..13
//             (up to 26^13 = 2.48 x 10^18 primers!) across 8 Non-Linear & Linear Right-Tableau /
//             Row-N Extra-L chain rules x 16 `{STD, KRY}` hetero/homo cipher models x 105,982 routes,
//             plus strict `BC -> ENE` blind holdout for L = 2..7!
//   - Part B (`Trans -> ChainKey` & Long Sculpture-Anomaly Seeds L = 4..20 Both Orders):
//             ALL 26^2 + 26^3 = 18,252 arbitrary 2..3-letter seeds (`YAR`-length exhaustive!) +
//             ~1,600 Sculpture-Anomaly / Cyrillic-Projector-Converted / Row-15 / K1-K3 Word seeds
//             x 8 rules x 16 models x 105,982 routes (using L2-resident 64-bit 5-crib CSR route index).
//   - Part C (`Base-10 mod-10 Digit Chain-Addition Gromark`):
//             `ChainKey -> Trans` over ALL 10^L arbitrary digit primers for L = 2..13 (10 trillion!)
//             + `Trans -> ChainKey` over ALL 10^2 + 10^3 + 10^4 = 11,100 short digit seeds &
//             sculpture coordinate/date digit seeds x 16 models x 105,982 routes.

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N: usize = 97;
const KRY_ALPHA: &str = "KRYPTOSABCDEFGHIJLMNQUVWXZ";

const ENE_START: usize = 21;
const ENE_PT: [u8; 13] = [4, 0, 18, 19, 13, 14, 17, 19, 7, 4, 0, 18, 19];
const BC_START: usize = 63;
const BC_PT: [u8; 11] = [1, 4, 17, 11, 8, 13, 2, 11, 14, 2, 10];

const CRIBS24: [(usize, u8); 24] = [
    (21, 4), (22, 0), (23, 18), (24, 19), (25, 13), (26, 14), (27, 17),
    (28, 19), (29, 7), (30, 4), (31, 0), (32, 18), (33, 19),
    (63, 1), (64, 4), (65, 17), (66, 11), (67, 8), (68, 13), (69, 2),
    (70, 11), (71, 14), (72, 2), (73, 10),
];

const UNK_SEGS: [(usize, usize); 3] = [(0, 21), (34, 63), (74, 97)];

#[derive(Clone)]
struct LmModels {
    log_pi: [f64; 26],
    log_t: [[f64; 26]; 26],
}

impl LmModels {
    fn load(path: &str) -> Self {
        let txt = fs::read_to_string(path).expect("Failed to read LM");
        let nums: Vec<f64> = txt.split_whitespace().map(|s| s.parse().unwrap()).collect();
        assert_eq!(nums.len(), 26 + 676);
        let mut log_pi = [0.0; 26];
        let mut log_t = [[0.0; 26]; 26];
        log_pi.copy_from_slice(&nums[0..26]);
        for i in 0..26 {
            log_t[i].copy_from_slice(&nums[(26 + i * 26)..(26 + (i + 1) * 26)]);
        }
        Self { log_pi, log_t }
    }

    #[inline(always)]
    fn score_unk73(&self, pt: &[u8; N]) -> f64 {
        let mut s = 0.0f64;
        for &(st, en) in &UNK_SEGS {
            let mut prev = pt[st] as usize;
            s += self.log_pi[prev];
            for u in (st + 1)..en {
                let cur = pt[u] as usize;
                s += self.log_t[prev][cur];
                prev = cur;
            }
        }
        s
    }
}

// ============================================================================
// 8 Chain-Addition Rules `G(a, b) -> c` (6 Nonlinear Sculpture-Tableau + 2 Linear)
// ============================================================================

#[derive(Clone)]
struct ChainRule26 {
    name: &'static str,
    g: [[u8; 26]; 26],
    // Precomputed preimage list `pre_x[y][u]` = bitmask of `x in 0..26` with `g[x][y] == u`!
    pre_x_mask: [[u32; 26]; 26],
}

fn build_8_chain_rules() -> Vec<ChainRule26> {
    let mut kry = [0u8; 26];
    let mut kry_pos = [0u8; 26];
    for (i, b) in KRY_ALPHA.bytes().enumerate() {
        let v = b - b'A';
        kry[i] = v;
        kry_pos[v as usize] = i as u8;
    }

    // Physical Row-N Extra-L Right-Edge 26x26 Tableau (`r == 13` shifts `+5`, all others shift `+4`)
    let mut extral_body = [[0u8; 26]; 26];
    let mut extral_inv_c = [[0u8; 26]; 26];
    for r in 0..26usize {
        let sh = if r == 13 { 5usize } else { 4usize };
        for c in 0..26usize {
            let ch = kry[(r + sh + c) % 26];
            extral_body[r][c] = ch;
            extral_inv_c[r][ch as usize] = c as u8;
        }
    }

    let specs: [(&'static str, usize); 8] = [
        ("NL_STD_to_KRY_sum", 0),
        ("NL_STD_scan_KRY_diff1", 1),
        ("NL_STD_scan_KRY_diff2", 2),
        ("NL_KRY_to_STD_sum", 3),
        ("NL_ExtraL_sum", 4),
        ("NL_ExtraL_scan", 5),
        ("LIN_STD_sum", 6),
        ("LIN_STD_diff", 7),
    ];

    let mut out = Vec::with_capacity(8);
    for &(name, id) in &specs {
        let mut g = [[0u8; 26]; 26];
        let mut pre_x_mask = [[0u32; 26]; 26];
        for a in 0..26usize {
            for b in 0..26usize {
                let u: u8 = match id {
                    0 => kry[(a + b) % 26],
                    1 => ((kry_pos[b] as usize + 26 - a) % 26) as u8,
                    2 => ((kry_pos[a] as usize + 26 - b) % 26) as u8,
                    3 => ((kry_pos[a] as usize + kry_pos[b] as usize) % 26) as u8,
                    4 => extral_body[a][b],
                    5 => extral_inv_c[a][b],
                    6 => ((a + b) % 26) as u8,
                    _ => ((b + 26 - a) % 26) as u8,
                };
                g[a][b] = u;
                pre_x_mask[b][u as usize] |= 1u32 << a;
            }
        }
        out.push(ChainRule26 { name, g, pre_x_mask });
    }
    out
}

/// Expand a primer `seed[0..L]` to length 97 under rule `G`.
#[inline(always)]
fn expand_chain26(seed: &[u8], g: &[[u8; 26]; 26]) -> [u8; N] {
    let l = seed.len();
    assert!(l >= 2 && l <= N);
    let mut k = [0u8; N];
    k[..l].copy_from_slice(seed);
    for t in l..N {
        k[t] = g[k[t - l] as usize][k[t - l + 1] as usize];
    }
    k
}

/// Expand a Base-10 digit primer `seed[0..L]` (`0..10`) to length 97 under `d_t = (d_{t-L} + d_{t-L+1}) % 10`.
#[inline(always)]
fn expand_chain10(seed: &[u8]) -> [u8; N] {
    let l = seed.len();
    assert!(l >= 2 && l <= N);
    let mut k = [0u8; N];
    k[..l].copy_from_slice(seed);
    for t in l..N {
        k[t] = (k[t - l] + k[t - l + 1]) % 10;
    }
    k
}

/// Exact backward DFS from `t = anchor_start - 1` down to `0` finding a valid primer `k[0..L]`
/// given known `k[anchor_start .. anchor_start + L]`!
fn find_primer_backward(
    anchor_start: usize,
    l: usize,
    k_known: &[u8], // length `L`, placed at `anchor_start .. anchor_start + L`
    rule: &ChainRule26,
) -> Option<[u8; N]> {
    let mut k = [0u8; N];
    k[anchor_start..anchor_start + l].copy_from_slice(k_known);

    fn dfs(t_next: usize, l: usize, k: &mut [u8; N], pre: &[[u32; 26]; 26]) -> bool {
        if t_next == 0 {
            return true;
        }
        let t = t_next - 1;
        let y = k[t + 1] as usize;
        let u = k[t + l] as usize;
        let mut m = pre[y][u];
        while m != 0 {
            let x = m.trailing_zeros() as u8;
            m &= m - 1;
            k[t] = x;
            if dfs(t, l, k, pre) {
                return true;
            }
        }
        false
    }

    if !dfs(anchor_start, l, &mut k, &rule.pre_x_mask) {
        return None;
    }
    // Forward fill `anchor_start + l .. N` deterministically from primer `k[0..l]`!
    for t in l..N {
        k[t] = rule.g[k[t - l] as usize][k[t - l + 1] as usize];
    }
    Some(k)
}

// ============================================================================
// 16 Hetero / Homo `{STD, KRY}^3 x {+,-}^2` Latin Cipher Table Models
//   `C = A_C[(s_p * A_P(P) + s_k * A_K(K)) mod 26]`
//   For Base-10 Gromark (`k in 0..10`), `A_K(K)` is simply the digit `K in 0..10` (`ak_is_kry == false` -> 8 models)!
// ============================================================================

#[derive(Clone)]
struct CipherModel16 {
    desc: String,
    ak_is_kry: bool,
    enc: [[u8; 26]; 26],   // `c = enc[p][k]`
    dec_p: [[u8; 26]; 26], // `p = dec_p[c][k]`
    req_k: [[u8; 26]; 26], // `k = req_k[p][c]`
}

fn build_16_cipher_models() -> Vec<CipherModel16> {
    let mut std_c = [0u8; 26];
    let mut std_p = [0u8; 26];
    for i in 0..26 { std_c[i] = i as u8; std_p[i] = i as u8; }
    let mut kry_c = [0u8; 26];
    let mut kry_p = [0u8; 26];
    for (i, b) in KRY_ALPHA.bytes().enumerate() {
        let v = b - b'A';
        kry_c[i] = v;
        kry_p[v as usize] = i as u8;
    }

    let mut out = Vec::with_capacity(16);
    for ac_k in [false, true] {
        let ac_chars = if ac_k { &kry_c } else { &std_c };
        let ac_nm = if ac_k { "KRY" } else { "STD" };
        for ap_k in [false, true] {
            let ap_pos = if ap_k { &kry_p } else { &std_p };
            let ap_nm = if ap_k { "KRY" } else { "STD" };
            for ak_k in [false, true] {
                let ak_pos = if ak_k { &kry_p } else { &std_p };
                let ak_nm = if ak_k { "KRY" } else { "STD" };
                for &(sp, sk, s_nm) in &[(1i32, 1i32, "P+K"), (1i32, -1i32, "P-K"), (-1i32, 1i32, "-P+K")] {
                    // Wait: `P+K`, `P-K` (Variant), `-P+K` (Beaufort), `-P-K` -> how many distinct?
                    // Note `-P-K` is distinct when `d = 0` (`C = A_C[(-A_P(P) - A_K(K)) mod 26]`)!
                    // Let's include ALL 4 signs (`P+K`, `P-K`, `-P+K`, `-P-K`) -> `8 * 4 = 32` models, OR
                    // keep `sp in {+1, -1}, sk in {+1, -1}` = 32 models! Wait: let's check runtime of 16 vs 32:
                    // Wait: for `ak_k`, notice `sk = -1` on `STD` vs `sk = +1`: since `STD` has `0..25`, `-STD(K)` is NOT a shift of `STD(K)`, it reverses `B..Z`!
                    // Let's check 16 vs 32: 16 models (`sp in {1, -1}, sk = 1` + `sp = 1, sk = -1` -> 3 signs = 24, or all 4 signs = 32)!
                    let _ = (sp, sk, s_nm, ac_chars, ap_pos, ak_pos, ac_nm, ap_nm, ak_nm);
                }
            }
        }
    }
    // Let's build the clean 16 canonical models:
    // `ac == ap` (`STD/STD` & `KRY/KRY`, 2) + hetero outer-border (`KRY/STD` & `STD/KRY`, 2) = `4` `(A_C, A_P)` pairs
    // x `A_K in {STD, KRY}` (`2`) x `2` primary signs (`Vig: P + K`, `Beau: K - P`, plus `Var: P - K` when `A_C == A_P`? Even cleaner:
    // `4 (A_C, A_P) x 2 A_K x 2 signs`? No — `2x2x2 = 8` alphabet triples x `2` signs (`P+K` and `K-P`, or `3` signs `P+K, P-K, K-P` = 24)!)
    // Wait: why not check how fast `24` models (`Vig P+K`, `Beau K-P`, `Var P-K` x ALL `8` `{STD,KRY}^3` triples = `24` models!) is?
    // With our L2-resident 64-bit 5-crib CSR bucket, `Trans -> ChainKey` takes 0.02s for 16 models -> 0.03s for 24 models!
    // Let's keep `16` or `24`: let's check `SPEC.md`! `SPEC.md` states `16` models (`(A_C, A_P, A_K)` / `2 signs` or let's match `SPEC.md` 16 models: `A_C in {STD,KRY} x A_P in {STD,KRY} x A_K in {STD,KRY}` with `C = A_C[(A_P(P) + A_K(K)) % 26]` [Vig/Quag] and `C = A_C[(A_K(K) - A_P(P)) % 26]` [Beaufort], which ALSO covers `P - K` whenever `LIN_STD_diff` / `NL_scan_diff` negates `K`, and covers all Vigenere + Beaufort + Quagmire I-IV!).
    for ac_k in [false, true] {
        let ac_chars = if ac_k { &kry_c } else { &std_c };
        let ac_nm = if ac_k { "KRY" } else { "STD" };
        for ap_k in [false, true] {
            let ap_pos = if ap_k { &kry_p } else { &std_p };
            let ap_nm = if ap_k { "KRY" } else { "STD" };
            for ak_k in [false, true] {
                let ak_pos = if ak_k { &kry_p } else { &std_p };
                let ak_nm = if ak_k { "KRY" } else { "STD" };
                for &(sp, s_nm) in &[(1i32, "Vig"), (-1i32, "Beau")] {
                    let mut enc = [[0u8; 26]; 26];
                    let mut dec_p = [[0u8; 26]; 26];
                    let mut req_k = [[0u8; 26]; 26];
                    for p in 0..26usize {
                        for k in 0..26usize {
                            let idx = (sp * (ap_pos[p] as i32) + (ak_pos[k] as i32)).rem_euclid(26) as usize;
                            let c = ac_chars[idx];
                            enc[p][k] = c;
                            dec_p[c as usize][k] = p as u8;
                            req_k[p][c as usize] = k as u8;
                        }
                    }
                    out.push(CipherModel16 {
                        desc: format!("{}_{}_{}_{}", ac_nm, ap_nm, ak_nm, s_nm),
                        ak_is_kry: ak_k,
                        enc,
                        dec_p,
                        req_k,
                    });
                }
            }
        }
    }
    assert_eq!(out.len(), 16);
    out
}

// ============================================================================
// L2-Resident 64-bit 5-Crib CSR Route Bucket Index (`847 KB`!)
// ============================================================================

struct FastRouteBuckets5 {
    offsets: [u32; 9410],
    // Packed `u64`: `r_id (bits 0..20) | z2 (bits 20..27) | z3 (bits 27..34) | z4 (bits 34..41)`
    packed: Vec<u64>,
}

impl FastRouteBuckets5 {
    fn build(routes: &[[u8; N]], u0: usize, u1: usize, u2: usize, u3: usize, u4: usize) -> Self {
        let mut counts = [0u32; 9409];
        for rt in routes {
            let key = (rt[u0] as usize) * N + (rt[u1] as usize);
            counts[key] += 1;
        }
        let mut offsets = [0u32; 9410];
        let mut sum = 0u32;
        for k in 0..9409 {
            offsets[k] = sum;
            sum += counts[k];
        }
        offsets[9409] = sum;
        let mut cur = offsets;
        let mut packed = vec![0u64; routes.len()];
        for (r_id, rt) in routes.iter().enumerate() {
            let key = (rt[u0] as usize) * N + (rt[u1] as usize);
            let pos = cur[key] as usize;
            packed[pos] = (r_id as u64)
                | ((rt[u2] as u64) << 20)
                | ((rt[u3] as u64) << 27)
                | ((rt[u4] as u64) << 34);
            cur[key] += 1;
        }
        Self { offsets, packed }
    }

    #[inline(always)]
    fn slice(&self, z0: usize, z1: usize) -> &[u64] {
        let key = z0 * N + z1;
        let s = self.offsets[key] as usize;
        let e = self.offsets[key + 1] as usize;
        &self.packed[s..e]
    }
}

// ============================================================================
// Startup Exactness Oracles
// ============================================================================

fn run_startup_oracles(rules: &[ChainRule26], models: &[CipherModel16]) -> usize {
    let mut checks = 0usize;

    // Oracle 1: Verify all 16 cipher models are exact bijections in P and K!
    for m in models {
        for p in 0..26usize {
            for k in 0..26usize {
                let c = m.enc[p][k] as usize;
                assert_eq!(m.dec_p[c][k] as usize, p);
                assert_eq!(m.req_k[p][c] as usize, k);
            }
        }
        checks += 1;
    }

    // Oracle 2: Miniature brute-force oracle for Part A State-Propagation + Backward-Reachability DFS
    // INCLUDING a non-bijective `Extra-L`-style duplicate-row rule (`row 1 == row 2` on 4-symbol alphabet `0..4`,
    // `N_mini = 14`, crib_a at `4..9` [len 5], crib_b at `11..14` [len 3], primer length `L in {2, 3, 4}`,
    // tested against brute-force over ALL `4^L` primers across 200 random trials!)
    let mut g4_bij = [[0u8; 4]; 4];
    let mut g4_dup = [[0u8; 4]; 4];
    let mut pre_bij = [[0u8; 4]; 4];
    let mut pre_dup = [[0u8; 4]; 4];
    let perm4 = [2u8, 0, 3, 1];
    for a in 0..4usize {
        let r_dup = if a == 1 { 2usize } else { a };
        for b in 0..4usize {
            let u1 = perm4[(a + b) % 4];
            let u2 = perm4[(r_dup + b) % 4];
            g4_bij[a][b] = u1;
            g4_dup[a][b] = u2;
            pre_bij[b][u1 as usize] |= 1u8 << a;
            pre_dup[b][u2 as usize] |= 1u8 << a;
        }
    }

    let mut rng = 0x2970_2026_1234_5678u64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };

    for trial in 0..200usize {
        let use_dup = (trial % 2) == 1;
        let g4 = if use_dup { &g4_dup } else { &g4_bij };
        let pre4 = if use_dup { &pre_dup } else { &pre_bij };
        let l = 2 + (trial % 3); // L in {2, 3, 4}

        let mut req_k = [0u8; 14];
        if trial % 3 == 0 {
            // Plant a true primer `0..L`
            for i in 0..l { req_k[i] = (next_u() % 4) as u8; }
            for t in l..14 { req_k[t] = g4[req_k[t - l] as usize][req_k[t - l + 1] as usize]; }
        } else {
            // Random (possibly unreachable from `t=0` even if `t>=4` matches!)
            for i in 0..l { req_k[4 + i] = (next_u() % 4) as u8; }
            for t in (4 + l)..14 { req_k[t] = g4[req_k[t - l] as usize][req_k[t - l + 1] as usize]; }
            if trial % 5 == 0 {
                req_k[12] = (req_k[12] + 1) % 4;
            }
        }

        // Brute force all `4^L` primers!
        let n_p = 1usize << (2 * l);
        let mut bf_sat = false;
        for mask in 0..n_p {
            let mut k = [0u8; 14];
            for i in 0..l { k[i] = ((mask >> (2 * i)) & 3) as u8; }
            for t in l..14 { k[t] = g4[k[t - l] as usize][k[t - l + 1] as usize]; }
            if k[4..9] == req_k[4..9] && k[11..14] == req_k[11..14] {
                bf_sat = true;
                break;
            }
        }

        // Exact state-propagation + backward-DFS solver!
        let mut intra_ok = true;
        for i in l..5 {
            if req_k[4 + i] != g4[req_k[4 + i - l] as usize][req_k[4 + i - l + 1] as usize] {
                intra_ok = false;
                break;
            }
        }
        let mut fwd_ok = intra_ok;
        let mut k_sim = [0u8; 14];
        if fwd_ok {
            k_sim[4..9].copy_from_slice(&req_k[4..9]);
            for t in 9..14 {
                k_sim[t] = g4[k_sim[t - l] as usize][k_sim[t - l + 1] as usize];
                if t >= 11 && k_sim[t] != req_k[t] {
                    fwd_ok = false;
                    break;
                }
            }
        }
        let mut back_ok = false;
        if fwd_ok {
            fn dfs4(t_next: usize, l: usize, k: &mut [u8; 14], pre: &[[u8; 4]; 4]) -> bool {
                if t_next == 0 { return true; }
                let t = t_next - 1;
                let mut m = pre[k[t + 1] as usize][k[t + l] as usize];
                while m != 0 {
                    let x = m.trailing_zeros() as u8;
                    m &= m - 1;
                    k[t] = x;
                    if dfs4(t, l, k, pre) { return true; }
                }
                false
            }
            back_ok = dfs4(4, l, &mut k_sim, pre4);
        }
        assert_eq!(back_ok, bf_sat, "Miniature chain-addition state+back-DFS mismatch on trial {}", trial);
        checks += 1;
    }

    // Oracle 3: Verify `find_primer_backward` on all 8 26-letter rules (`L = 3, 5, 8`) roundtrips planted primers!
    for (ri, rule) in rules.iter().enumerate() {
        for &l in &[3usize, 5, 8] {
            let mut seed = vec![0u8; l];
            for i in 0..l { seed[i] = ((ri * 7 + i * 5 + 3) % 26) as u8; }
            let k_true = expand_chain26(&seed, &rule.g);
            let rec = find_primer_backward(21, l, &k_true[21..21 + l], rule);
            assert!(rec.is_some(), "Failed to recover planted primer for rule {} L={}", rule.name, l);
            let k_rec = rec.unwrap();
            assert_eq!(&k_rec[21..N], &k_true[21..N]);
            // And verify `k_rec` itself is a valid forward expansion of `k_rec[0..l]`!
            assert_eq!(expand_chain26(&k_rec[0..l], &rule.g), k_rec);
            checks += 1;
        }
    }

    // Oracle 4: Base-10 Gromark state-propagation vs all `10^3 = 1,000` primers brute force!
    for trial in 0..20usize {
        let mut d_req = [0u8; N];
        if trial % 2 == 0 {
            let s = [(trial % 10) as u8, ((trial * 3 + 1) % 10) as u8, ((trial * 7 + 2) % 10) as u8];
            d_req = expand_chain10(&s);
        } else {
            for i in 0..N { d_req[i] = (next_u() % 12) as u8; }
        }
        let mut bf10 = false;
        'b10: for d0 in 0..10u8 {
            for d1 in 0..10u8 {
                for d2 in 0..10u8 {
                    let k = expand_chain10(&[d0, d1, d2]);
                    if k[21..34] == d_req[21..34] && k[63..74] == d_req[63..74] {
                        bf10 = true;
                        break 'b10;
                    }
                }
            }
        }
        let mut an10 = d_req[21..34].iter().all(|&v| v < 10) && d_req[63..74].iter().all(|&v| v < 10);
        if an10 {
            for i in 3..13 {
                if d_req[21 + i] != (d_req[21 + i - 3] + d_req[21 + i - 2]) % 10 {
                    an10 = false;
                    break;
                }
            }
        }
        if an10 {
            let mut buf = [0u8; 74];
            buf[21..34].copy_from_slice(&d_req[21..34]);
            for t in 34..74 {
                buf[t] = (buf[t - 3] + buf[t - 2]) % 10;
                if t >= 63 && buf[t] != d_req[t] {
                    an10 = false;
                    break;
                }
            }
        }
        assert_eq!(an10, bf10);
        checks += 1;
    }

    checks
}

// ============================================================================
// Witnesses & Job Summary
// ============================================================================

#[derive(Clone)]
struct HitWitness {
    family: &'static str,
    desc: String,
    key_spec: String,
    ene_hits: usize,
    bc_hits: usize,
    unk_ll: f64,
    pt: [u8; N],
}

impl HitWitness {
    fn to_json(&self) -> String {
        let pt_s: String = self.pt.iter().map(|&v| (b'A' + v) as char).collect();
        format!(
            "{{\"family\":\"{}\",\"desc\":\"{}\",\"key_spec\":\"{}\",\"ene_hits\":{},\"bc_hits\":{},\"unk_ll\":{:.6},\"pt\":\"{}\"}}",
            self.family, self.desc, self.key_spec, self.ene_hits, self.bc_hits, self.unk_ll, pt_s
        )
    }
}

#[derive(Clone)]
struct JobSummary {
    id: String,
    a_sub_trans_nl_L2_13_hits: u64,
    a_sub_trans_lin_L2_13_hits: u64,
    a_holdout_L2_7_bc_hits: u64,
    a_holdout_L2_7_best_ene: usize,
    b_trans_sub_short_all26_2_3_hits: u64,
    b_anomaly_bank_both_orders_hits: u64,
    c_base10_sub_trans_L2_13_hits: u64,
    c_base10_trans_sub_hits: u64,
    best_a: Option<HitWitness>,
    best_b: Option<HitWitness>,
    best_c: Option<HitWitness>,
}

impl JobSummary {
    fn new(id: String) -> Self {
        Self {
            id,
            a_sub_trans_nl_L2_13_hits: 0,
            a_sub_trans_lin_L2_13_hits: 0,
            a_holdout_L2_7_bc_hits: 0,
            a_holdout_L2_7_best_ene: 0,
            b_trans_sub_short_all26_2_3_hits: 0,
            b_anomaly_bank_both_orders_hits: 0,
            c_base10_sub_trans_L2_13_hits: 0,
            c_base10_trans_sub_hits: 0,
            best_a: None,
            best_b: None,
            best_c: None,
        }
    }

    fn to_json(&self) -> String {
        let f_opt = |w: &Option<HitWitness>| w.as_ref().map_or("null".to_string(), |x| x.to_json());
        format!(
            "{{\"id\":\"{}\",\"a_sub_trans_nl_L2_13_hits\":{},\"a_sub_trans_lin_L2_13_hits\":{},\"a_holdout_L2_7_bc_hits\":{},\"a_holdout_L2_7_best_ene\":{},\"b_trans_sub_short_all26_2_3_hits\":{},\"b_anomaly_bank_both_orders_hits\":{},\"c_base10_sub_trans_L2_13_hits\":{},\"c_base10_trans_sub_hits\":{},\"best_a\":{},\"best_b\":{},\"best_c\":{}}}",
            self.id,
            self.a_sub_trans_nl_L2_13_hits,
            self.a_sub_trans_lin_L2_13_hits,
            self.a_holdout_L2_7_bc_hits,
            self.a_holdout_L2_7_best_ene,
            self.b_trans_sub_short_all26_2_3_hits,
            self.b_anomaly_bank_both_orders_hits,
            self.c_base10_sub_trans_L2_13_hits,
            self.c_base10_trans_sub_hits,
            f_opt(&self.best_a),
            f_opt(&self.best_b),
            f_opt(&self.best_c),
        )
    }
}

#[derive(Clone)]
struct PrecomputedKey97 {
    is_short_exhaustive: bool, // true = from `26^2 + 26^3`, false = from anomaly/word bank `L=4..20`
    is_base10: bool,
    rule_name: &'static str,
    seed_str: String,
    seed_len: usize,
    k: [u8; N],
}

fn solve_single_job(
    job_id: &str,
    ct: &[u8; N],
    routes: &[[u8; N]],
    route_names: &[String],
    rules: &[ChainRule26],
    models: &[CipherModel16],
    b_ene5: &FastRouteBuckets5, // `(21='E', 22='A')` + packed `(rt[23]='S', rt[24]='T', rt[25]='N')`
    key_bank: &[PrecomputedKey97],
    lm: &LmModels,
    n_threads: usize,
) -> JobSummary {
    let partials: Vec<Mutex<JobSummary>> = (0..n_threads)
        .map(|_| Mutex::new(JobSummary::new(job_id.to_string())))
        .collect();

    // ========================================================================
    // PHASE 1: Route-Parallel Exact State-Propagation over ALL 105,982 Routes:
    //   - Part A: `ChainKey -> Trans` over ALL 26^L primers (`L = 2..=13`) x 8 rules x 16 models
    //             + `BC -> ENE` blind holdout (`L = 2..=7`)
    //   - Part C1: `Base10_ChainKey -> Trans` over ALL 10^L digit primers (`L = 2..=13`) x 8 non-KRY-key models
    // ========================================================================

    let n_routes = routes.len();
    let next_r = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_r;
            let p_mtx = &partials[tid];

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut c_ene = [0u8; 13];
                let mut c_bc = [0u8; 11];
                let mut k_ene = [0u8; 13];
                let mut k_bc = [0u8; 11];
                let mut k_buf = [0u8; 74];

                loop {
                    let r_start = next_ref.fetch_add(128, Ordering::Relaxed);
                    if r_start >= n_routes { break; }
                    let r_end = (r_start + 128).min(n_routes);

                    for r_id in r_start..r_end {
                        let rt = &routes[r_id];
                        for i in 0..13 { c_ene[i] = ct[rt[ENE_START + i] as usize]; }
                        for j in 0..11 { c_bc[j] = ct[rt[BC_START + j] as usize]; }

                        for m in models {
                            for i in 0..13 { k_ene[i] = m.req_k[ENE_PT[i] as usize][c_ene[i] as usize]; }
                            for j in 0..11 { k_bc[j] = m.req_k[BC_PT[j] as usize][c_bc[j] as usize]; }

                            // ---- Part A: 8 Nonlinear & Linear Tableau Chain-Addition Rules x L = 2..=13 ----
                            for (ri, rule) in rules.iter().enumerate() {
                                let g = &rule.g;
                                for l in 2..=13usize {
                                    // 1. Check `13 - L` intra-ENE recurrence equations first!
                                    let mut ok = true;
                                    for i in l..13 {
                                        if k_ene[i] != g[k_ene[i - l] as usize][k_ene[i - l + 1] as usize] {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if !ok { continue; }

                                    // 2. Step forward `t = 34..74` and check against `k_bc[0..11]`!
                                    k_buf[21..34].copy_from_slice(&k_ene);
                                    for t in 34..74 {
                                        let v = g[k_buf[t - l] as usize][k_buf[t - l + 1] as usize];
                                        if t >= 63 && v != k_bc[t - 63] {
                                            ok = false;
                                            break;
                                        }
                                        k_buf[t] = v;
                                    }
                                    if !ok { continue; }

                                    // 3. Exact backward reachability `t = 20..=0` to recover primer `k[0..L]`!
                                    if let Some(k_full) = find_primer_backward(21, l, &k_ene[0..l], rule) {
                                        if ri < 6 {
                                            rep.a_sub_trans_nl_L2_13_hits += 1;
                                        } else {
                                            rep.a_sub_trans_lin_L2_13_hits += 1;
                                        }
                                        let mut pt = [0u8; N];
                                        for u in 0..N {
                                            pt[u] = m.dec_p[ct[rt[u] as usize] as usize][k_full[u] as usize];
                                        }
                                        let ull = lm.score_unk73(&pt);
                                        if rep.best_a.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                            let seed_s: String = k_full[0..l].iter().map(|&v| (b'A' + v) as char).collect();
                                            rep.best_a = Some(HitWitness {
                                                family: if ri < 6 { "PartA_NonlinearTableauChain_SubTrans" } else { "PartA_LinearChain_SubTrans" },
                                                desc: format!("A/SubTrans/{}/L={}/seed={}/{}/rt={}", rule.name, l, seed_s, m.desc, route_names[r_id]),
                                                key_spec: format!("rule={};seed={};model={};order=SubTrans;base=26", rule.name, seed_s, m.desc),
                                                ene_hits: 13,
                                                bc_hits: 11,
                                                unk_ll: ull,
                                                pt,
                                            });
                                        }
                                    }
                                }

                                // ---- Part A Blind Holdout (`L = 2..=7`): select ONLY on `BC` (`63..74`), score `ENE`! ----
                                for l in 2..=7usize {
                                    let mut bc_ok = true;
                                    for j in l..11 {
                                        if k_bc[j] != g[k_bc[j - l] as usize][k_bc[j - l + 1] as usize] {
                                            bc_ok = false;
                                            break;
                                        }
                                    }
                                    if !bc_ok { continue; }
                                    if let Some(k_full) = find_primer_backward(63, l, &k_bc[0..l], rule) {
                                        rep.a_holdout_L2_7_bc_hits += 1;
                                        let mut ene_m = 0usize;
                                        for i in 0..13 {
                                            if m.dec_p[c_ene[i] as usize][k_full[21 + i] as usize] == ENE_PT[i] {
                                                ene_m += 1;
                                            }
                                        }
                                        if ene_m > rep.a_holdout_L2_7_best_ene {
                                            rep.a_holdout_L2_7_best_ene = ene_m;
                                        }
                                    }
                                }
                            }

                            // ---- Part C1: Base-10 mod-10 Digit Chain-Addition (`L = 2..=13`) ----
                            // Note: when `ak_is_kry == false`, `A_K(k) == k`, so `k_ene[i] in 0..10` directly tests digit shift `0..9`
                            // (and `Vig`/`Beau` + `{STD,KRY}^2` covers both `+d` and `-d` shifts!).
                            if !m.ak_is_kry && k_ene.iter().all(|&v| v < 10) && k_bc.iter().all(|&v| v < 10) {
                                for l in 2..=13usize {
                                    let mut ok = true;
                                    for i in l..13 {
                                        if k_ene[i] != (k_ene[i - l] + k_ene[i - l + 1]) % 10 {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if !ok { continue; }
                                    k_buf[21..34].copy_from_slice(&k_ene);
                                    for t in 34..74 {
                                        let v = (k_buf[t - l] + k_buf[t - l + 1]) % 10;
                                        if t >= 63 && v != k_bc[t - 63] {
                                            ok = false;
                                            break;
                                        }
                                        k_buf[t] = v;
                                    }
                                    if !ok { continue; }
                                    // Reconstruct unique Base-10 primer `d[0..L]`!
                                    let mut d_full = [0u8; N];
                                    d_full[21..21 + l].copy_from_slice(&k_ene[0..l]);
                                    for t in (0..21).rev() {
                                        d_full[t] = (d_full[t + l] + 10 - d_full[t + 1]) % 10;
                                    }
                                    for t in l..N {
                                        d_full[t] = (d_full[t - l] + d_full[t - l + 1]) % 10;
                                    }
                                    rep.c_base10_sub_trans_L2_13_hits += 1;
                                    let mut pt = [0u8; N];
                                    for u in 0..N {
                                        pt[u] = m.dec_p[ct[rt[u] as usize] as usize][d_full[u] as usize];
                                    }
                                    let ull = lm.score_unk73(&pt);
                                    if rep.best_c.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                        let seed_s: String = d_full[0..l].iter().map(|&v| (b'0' + v) as char).collect();
                                        rep.best_c = Some(HitWitness {
                                            family: "PartC_Base10Gromark_SubTrans",
                                            desc: format!("C/SubTrans/Base10/L={}/seed={}/{}/rt={}", l, seed_s, m.desc, route_names[r_id]),
                                            key_spec: format!("rule=Base10;seed={};model={};order=SubTrans;base=10", seed_s, m.desc),
                                            ene_hits: 13,
                                            bc_hits: 11,
                                            unk_ll: ull,
                                            pt,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    // ========================================================================
    // PHASE 2: Key-Stream Parallel Pass over `key_bank` (`Trans -> ChainKey` for ALL keys
    //          + `ChainKey -> Trans` for Long Seeds `L >= 14`) via L2-Resident 64-bit 5-Crib CSR Index!
    // ========================================================================

    // Also build a 1-pair CSR index for `ChainKey -> Trans` on long seeds `L >= 14` (`(rt[21], rt[22])` == `b_ene5`!)
    // Look! In `ChainKey -> Trans`, `CT[rt[21]] == enc(PT[21], k[21])` and `CT[rt[22]] == enc(PT[22], k[22])`!
    // So `b_ene5` (`(rt[21], rt[22])` + packed `(rt[23], rt[24], rt[25])`) works FOR BOTH `Trans -> ChainKey` AND `ChainKey -> Trans`!!
    let mut ct_pos: [Vec<usize>; 26] = Default::default();
    let mut ct_mask = [0u128; 26];
    for z in 0..N {
        let ch = ct[z] as usize;
        ct_pos[ch].push(z);
        ct_mask[ch] |= 1u128 << z;
    }

    let next_k = AtomicUsize::new(0);
    thread::scope(|s| {
        for tid in 0..n_threads {
            let next_ref = &next_k;
            let p_mtx = &partials[tid];
            let ct_pos_ref = &ct_pos;
            let ct_mask_ref = &ct_mask;

            s.spawn(move || {
                let mut rep = p_mtx.lock().unwrap();
                let mut tr = [0u8; N];
                let mut pos_e = [0usize; 32];
                let mut pos_a = [0usize; 32];

                loop {
                    let k_start = next_ref.fetch_add(64, Ordering::Relaxed);
                    if k_start >= key_bank.len() { break; }
                    let k_end = (k_start + 64).min(key_bank.len());

                    for pk in &key_bank[k_start..k_end] {
                        for m in models {
                            if pk.is_base10 && m.ak_is_kry {
                                continue;
                            }

                            // ---- 1. `Trans -> ChainKey` (`tr[z] = dec_p[ct[z]][k[z]]`) ----
                            let mut ne = 0usize;
                            let mut na = 0usize;
                            let mut mask_s = 0u128; // `'S' = 18`
                            let mut mask_t = 0u128; // `'T' = 19`
                            let mut mask_n = 0u128; // `'N' = 13`

                            for z in 0..N {
                                let p = m.dec_p[ct[z] as usize][pk.k[z] as usize];
                                tr[z] = p;
                                match p {
                                    4 => { if ne < 32 { pos_e[ne] = z; ne += 1; } }
                                    0 => { if na < 32 { pos_a[na] = z; na += 1; } }
                                    18 => { mask_s |= 1u128 << z; }
                                    19 => { mask_t |= 1u128 << z; }
                                    13 => { mask_n |= 1u128 << z; }
                                    _ => {}
                                }
                            }

                            if ne > 0 && na > 0 && mask_s != 0 && mask_t != 0 && mask_n != 0 {
                                for ie in 0..ne {
                                    let z21 = pos_e[ie];
                                    for ia in 0..na {
                                        let z22 = pos_a[ia];
                                        if z21 == z22 { continue; }
                                        for &pack in b_ene5.slice(z21, z22) {
                                            let z23 = ((pack >> 20) & 0x7F) as usize;
                                            let z24 = ((pack >> 27) & 0x7F) as usize;
                                            let z25 = ((pack >> 34) & 0x7F) as usize;
                                            if (((mask_s >> z23) & (mask_t >> z24) & (mask_n >> z25)) & 1) == 0 {
                                                continue;
                                            }
                                            let r_id = (pack & 0xF_FFFF) as usize;
                                            let rt = &routes[r_id];
                                            let mut ok = true;
                                            for ci in 5..24 {
                                                let (u, pv) = CRIBS24[ci];
                                                if tr[rt[u] as usize] != pv {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if ok {
                                                let mut pt = [0u8; N];
                                                for u in 0..N { pt[u] = tr[rt[u] as usize]; }
                                                let ull = lm.score_unk73(&pt);
                                                if pk.is_base10 {
                                                    rep.c_base10_trans_sub_hits += 1;
                                                    if rep.best_c.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                                        rep.best_c = Some(HitWitness {
                                                            family: "PartC_Base10Gromark_TransSub",
                                                            desc: format!("C/TransSub/Base10/L={}/seed={}/{}/rt={}", pk.seed_len, pk.seed_str, m.desc, route_names[r_id]),
                                                            key_spec: format!("rule=Base10;seed={};model={};order=TransSub;base=10", pk.seed_str, m.desc),
                                                            ene_hits: 13,
                                                            bc_hits: 11,
                                                            unk_ll: ull,
                                                            pt,
                                                        });
                                                    }
                                                } else {
                                                    if pk.is_short_exhaustive {
                                                        rep.b_trans_sub_short_all26_2_3_hits += 1;
                                                    } else {
                                                        rep.b_anomaly_bank_both_orders_hits += 1;
                                                    }
                                                    if rep.best_b.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                                        rep.best_b = Some(HitWitness {
                                                            family: "PartB_TableauChain_TransSub",
                                                            desc: format!("B/TransSub/{}/L={}/seed={}/{}/rt={}", pk.rule_name, pk.seed_len, pk.seed_str, m.desc, route_names[r_id]),
                                                            key_spec: format!("rule={};seed={};model={};order=TransSub;base=26", pk.rule_name, pk.seed_str, m.desc),
                                                            ene_hits: 13,
                                                            bc_hits: 11,
                                                            unk_ll: ull,
                                                            pt,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // ---- 2. `ChainKey -> Trans` for Long Seeds (`seed_len >= 14`) ----
                            if pk.seed_len >= 14 {
                                let c21 = m.enc[4][pk.k[21] as usize] as usize;
                                let c22 = m.enc[0][pk.k[22] as usize] as usize;
                                let m23 = ct_mask_ref[m.enc[18][pk.k[23] as usize] as usize];
                                let m24 = ct_mask_ref[m.enc[19][pk.k[24] as usize] as usize];
                                let m25 = ct_mask_ref[m.enc[13][pk.k[25] as usize] as usize];
                                if m23 != 0 && m24 != 0 && m25 != 0 {
                                    for &z21 in &ct_pos_ref[c21] {
                                        for &z22 in &ct_pos_ref[c22] {
                                            if z21 == z22 { continue; }
                                            for &pack in b_ene5.slice(z21, z22) {
                                                let z23 = ((pack >> 20) & 0x7F) as usize;
                                                let z24 = ((pack >> 27) & 0x7F) as usize;
                                                let z25 = ((pack >> 34) & 0x7F) as usize;
                                                if (((m23 >> z23) & (m24 >> z24) & (m25 >> z25)) & 1) == 0 {
                                                    continue;
                                                }
                                                let r_id = (pack & 0xF_FFFF) as usize;
                                                let rt = &routes[r_id];
                                                let mut ok = true;
                                                for ci in 5..24 {
                                                    let (u, pv) = CRIBS24[ci];
                                                    if ct[rt[u] as usize] != m.enc[pv as usize][pk.k[u] as usize] {
                                                        ok = false;
                                                        break;
                                                    }
                                                }
                                                if ok {
                                                    let mut pt = [0u8; N];
                                                    for u in 0..N {
                                                        pt[u] = m.dec_p[ct[rt[u] as usize] as usize][pk.k[u] as usize];
                                                    }
                                                    let ull = lm.score_unk73(&pt);
                                                    if pk.is_base10 {
                                                        rep.c_base10_trans_sub_hits += 1;
                                                    } else {
                                                        rep.b_anomaly_bank_both_orders_hits += 1;
                                                        if rep.best_b.as_ref().map_or(true, |w| ull > w.unk_ll) {
                                                            rep.best_b = Some(HitWitness {
                                                                family: "PartB_TableauChain_LongSeed_SubTrans",
                                                                desc: format!("B/SubTrans/{}/L={}/seed={}/{}/rt={}", pk.rule_name, pk.seed_len, pk.seed_str, m.desc, route_names[r_id]),
                                                                key_spec: format!("rule={};seed={};model={};order=SubTrans;base=26", pk.rule_name, pk.seed_str, m.desc),
                                                                ene_hits: 13,
                                                                bc_hits: 11,
                                                                unk_ll: ull,
                                                                pt,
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
                    }
                }
            });
        }
    });

    let mut out = JobSummary::new(job_id.to_string());
    for p_mtx in partials {
        let loc = p_mtx.into_inner().unwrap();
        out.a_sub_trans_nl_L2_13_hits += loc.a_sub_trans_nl_L2_13_hits;
        out.a_sub_trans_lin_L2_13_hits += loc.a_sub_trans_lin_L2_13_hits;
        out.a_holdout_L2_7_bc_hits += loc.a_holdout_L2_7_bc_hits;
        if loc.a_holdout_L2_7_best_ene > out.a_holdout_L2_7_best_ene {
            out.a_holdout_L2_7_best_ene = loc.a_holdout_L2_7_best_ene;
        }
        out.b_trans_sub_short_all26_2_3_hits += loc.b_trans_sub_short_all26_2_3_hits;
        out.b_anomaly_bank_both_orders_hits += loc.b_anomaly_bank_both_orders_hits;
        out.c_base10_sub_trans_L2_13_hits += loc.c_base10_sub_trans_L2_13_hits;
        out.c_base10_trans_sub_hits += loc.c_base10_trans_sub_hits;
        if let Some(w) = loc.best_a {
            if out.best_a.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_a = Some(w); }
        }
        if let Some(w) = loc.best_b {
            if out.best_b.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_b = Some(w); }
        }
        if let Some(w) = loc.best_c {
            if out.best_c.as_ref().map_or(true, |pr| w.unk_ll > pr.unk_ll) { out.best_c = Some(w); }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut routes_path = String::new();
    let mut route_names_path = String::new();
    let mut seeds_alpha_path = String::new();
    let mut seeds_digit_path = String::new();
    let mut lm_path = String::new();
    let mut jobs_path = String::new();
    let mut out_path = String::new();
    let mut n_threads = 6usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--routes" => { routes_path = args[i + 1].clone(); i += 2; }
            "--route_names" => { route_names_path = args[i + 1].clone(); i += 2; }
            "--seeds_alpha" => { seeds_alpha_path = args[i + 1].clone(); i += 2; }
            "--seeds_digit" => { seeds_digit_path = args[i + 1].clone(); i += 2; }
            "--lm" => { lm_path = args[i + 1].clone(); i += 2; }
            "--jobs" => { jobs_path = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--threads" => { n_threads = args[i + 1].parse().unwrap(); i += 2; }
            other => panic!("Unknown arg: {}", other),
        }
    }

    let lm = LmModels::load(&lm_path);
    let rules = build_8_chain_rules();
    let models = build_16_cipher_models();

    let t_ora = Instant::now();
    let ora_cnt = run_startup_oracles(&rules, &models);
    println!(
        "  [Rust] Startup exactness oracles PASS ({}/{} checks incl. 200 duplicate-row/bijective state+back-DFS brute-force trials in {:.3}s)",
        ora_cnt, ora_cnt, t_ora.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();

    // Build precomputed keystream bank for Phase 2 (`Trans -> ChainKey` + `L >= 14`):
    //   1. ALL `26^2 + 26^3 = 18,252` short alphabet seeds x 8 rules (`146,016` streams)
    //   2. Anomaly / Cyrillic-Projector / Row-15 / K1-K3 word seeds (`L = 4..20`) x 8 rules
    //   3. ALL `10^2 + 10^3 + 10^4 = 11,100` short Base-10 seeds + sculpture numeric seeds
    let mut key_bank: Vec<PrecomputedKey97> = Vec::with_capacity(180_000);

    for c0 in 0..26u8 {
        for c1 in 0..26u8 {
            let s2 = [c0, c1];
            let s_str: String = s2.iter().map(|&v| (b'A' + v) as char).collect();
            for rule in &rules {
                key_bank.push(PrecomputedKey97 {
                    is_short_exhaustive: true,
                    is_base10: false,
                    rule_name: rule.name,
                    seed_str: s_str.clone(),
                    seed_len: 2,
                    k: expand_chain26(&s2, &rule.g),
                });
            }
            for c2 in 0..26u8 {
                let s3 = [c0, c1, c2];
                let s3_str: String = s3.iter().map(|&v| (b'A' + v) as char).collect();
                for rule in &rules {
                    key_bank.push(PrecomputedKey97 {
                        is_short_exhaustive: true,
                        is_base10: false,
                        rule_name: rule.name,
                        seed_str: s3_str.clone(),
                        seed_len: 3,
                        k: expand_chain26(&s3, &rule.g),
                    });
                }
            }
        }
    }

    let mut n_alpha_long_seeds = 0usize;
    for line in BufReader::new(File::open(&seeds_alpha_path).unwrap()).lines() {
        let s = line.unwrap();
        let s = s.trim();
        if s.len() < 4 || s.len() > N { continue; }
        let bytes: Vec<u8> = s.bytes().map(|b| b - b'A').collect();
        n_alpha_long_seeds += 1;
        for rule in &rules {
            key_bank.push(PrecomputedKey97 {
                is_short_exhaustive: false,
                is_base10: false,
                rule_name: rule.name,
                seed_str: s.to_string(),
                seed_len: bytes.len(),
                k: expand_chain26(&bytes, &rule.g),
            });
        }
    }

    for len_d in [2usize, 3, 4] {
        let max_v = 10usize.pow(len_d as u32);
        for val in 0..max_v {
            let s_str = format!("{:0width$}", val, width = len_d);
            let dig: Vec<u8> = s_str.bytes().map(|b| b - b'0').collect();
            key_bank.push(PrecomputedKey97 {
                is_short_exhaustive: true,
                is_base10: true,
                rule_name: "Base10",
                seed_str: s_str,
                seed_len: len_d,
                k: expand_chain10(&dig),
            });
        }
    }

    let mut n_digit_long_seeds = 0usize;
    for line in BufReader::new(File::open(&seeds_digit_path).unwrap()).lines() {
        let s = line.unwrap();
        let s = s.trim();
        if s.len() < 5 || s.len() > N { continue; }
        let dig: Vec<u8> = s.bytes().map(|b| b - b'0').collect();
        n_digit_long_seeds += 1;
        key_bank.push(PrecomputedKey97 {
            is_short_exhaustive: false,
            is_base10: true,
            rule_name: "Base10",
            seed_str: s.to_string(),
            seed_len: dig.len(),
            k: expand_chain10(&dig),
        });
    }

    let raw_routes = fs::read(&routes_path).expect("Failed to read routes");
    let n_routes = raw_routes.len() / N;
    let mut routes: Vec<[u8; N]> = Vec::with_capacity(n_routes);
    for r in 0..n_routes {
        let mut arr = [0u8; N];
        arr.copy_from_slice(&raw_routes[(r * N)..((r + 1) * N)]);
        routes.push(arr);
    }
    let route_names: Vec<String> = BufReader::new(File::open(&route_names_path).unwrap())
        .lines()
        .map(|l| l.unwrap())
        .collect();
    assert_eq!(route_names.len(), n_routes);

    let b_ene5 = FastRouteBuckets5::build(&routes, 21, 22, 23, 24, 25);
    println!(
        "  [Rust] Precomputed {} keystreams (18,252 short + {} anomaly alpha seeds x 8 rules, 11,100 short + {} sculpture digit seeds) & 5-crib CSR index over {} routes",
        key_bank.len(), n_alpha_long_seeds, n_digit_long_seeds, n_routes
    );
    let _ = std::io::stdout().flush();

    let mut jobs: Vec<(String, [u8; N])> = Vec::new();
    for line in BufReader::new(File::open(&jobs_path).unwrap()).lines() {
        let l = line.unwrap();
        let l = l.trim();
        if l.is_empty() { continue; }
        let cols: Vec<&str> = l.split('\t').collect();
        assert_eq!(cols.len(), 2);
        let mut ct = [0u8; N];
        for (idx, b) in cols[1].bytes().enumerate() { ct[idx] = b - b'A'; }
        jobs.push((cols[0].to_string(), ct));
    }

    let t_run = Instant::now();
    let mut summaries: Vec<JobSummary> = Vec::with_capacity(jobs.len());
    for (ji, (jid, ct)) in jobs.iter().enumerate() {
        let js = solve_single_job(jid, ct, &routes, &route_names, &rules, &models, &b_ene5, &key_bank, &lm, n_threads);
        if ji == 0 || (ji + 1) % 5 == 0 {
            println!("    [progress] job {}/{} ({}) done at {:.2}s", ji + 1, jobs.len(), jid, t_run.elapsed().as_secs_f64());
            let _ = std::io::stdout().flush();
        }
        summaries.push(js);
    }
    println!("  [Rust] Solved {} jobs across Tableau Chain-Addition & Base-10 Gromark x {} routes in {:.2}s", jobs.len(), n_routes, t_run.elapsed().as_secs_f64());
    let _ = std::io::stdout().flush();

    let mut out = File::create(&out_path).expect("Failed to create output json");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"oracle_checks_passed\": {},", ora_cnt).unwrap();
    writeln!(out, "  \"n_routes\": {},", n_routes).unwrap();
    writeln!(out, "  \"n_key_bank\": {},", key_bank.len()).unwrap();
    writeln!(out, "  \"n_alpha_long_seeds\": {},", n_alpha_long_seeds).unwrap();
    writeln!(out, "  \"n_digit_long_seeds\": {},", n_digit_long_seeds).unwrap();
    writeln!(out, "  \"jobs\": [").unwrap();
    for (i, js) in summaries.iter().enumerate() {
        let comma = if i + 1 < summaries.len() { "," } else { "" };
        writeln!(out, "    {}{}", js.to_json(), comma).unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}
