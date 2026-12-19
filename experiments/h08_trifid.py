"""Experiment H08: Trifid 27-Character Fractionation Cipher Analysis for K4.

Implements standard Delastelle Trifid encryption/decryption over a 27-symbol
3x3x3 cube (26 A-Z letters + 1 extra symbol '#') for periods p = 3..97
(including the incomplete final group for 97-char K4).

Performs three complementary analyses:
1. Fixed-Cube Exhaustive Sweep (p = 3..97):
   - Standard alphabet + '#', KRYPTOS alphabet + '#', '#' + STD, '#' + KRYPTOS
   - Keyword cubes (PALIMPSEST, ABSCISSA, BERLINCLOCK, EASTNORTHEAST, SANBORN,
     SCHEIDT, LANGLEY, SHADOW, LIGHT, MENGENLEHREUHR) over both STD and KRYPTOS.
2. Exact Equivalence-Class / Coordinate-Constraint Analysis (p = 3..97):
   - Builds the 72 ternary coordinate equations imposed by the 24 K4 cribs for an
     arbitrary 27-char cube, computes Union-Find equivalence classes, and detects
     immediate cube-bijection contradictions (two distinct letters forced to the
     exact same 3D coordinate triple).
3. Simulated Annealing / Hill Climbing over Arbitrary 27-Char Cubes:
   - Tests promising periods p in {5, 7, 8, 9, 10, 11, 13, 14, 15, 17, 19, 24, 31, 97}
   - Optimizes crib match count (0..24) + partial ternary coordinate match (0..72)
     + English monogram log-likelihood + Index of Coincidence (with '#' penalty).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import time

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)

EXTRA_CHAR = "#"
ALPHA27 = STD_ALPHABET + EXTRA_CHAR  # 0..25 = A..Z, 26 = '#'
CHAR_TO_ID = {ch: i for i, ch in enumerate(ALPHA27)}
CT_IDS = [CHAR_TO_ID[ch] for ch in K4_CIPHERTEXT]
CRIB_ITEMS = sorted((pos, CHAR_TO_ID[ch]) for pos, ch in CRIB_CHARS.items())
TOTAL_CRIBS = len(CRIB_ITEMS)
N_LEN = len(K4_CIPHERTEXT)

KEYWORDS = [
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "SHADOW",
    "LIGHT",
    "MENGENLEHREUHR",
]

SA_PERIODS = [5, 7, 8, 9, 10, 11, 13, 14, 15, 17, 19, 24, 31, 97]

# Precomputed log-probabilities for fast monogram scoring (index 0..25 = A..Z, 26 = '#')
# Assign '#' a strong penalty (-5.5, lower than 'Z' ~ -7.2? Wait: log(0.00074) = -7.21,
# average English monogram LL is ~ -2.89; -5.5 penalizes '#' heavily without distorting scale)
LOG_PROBS = [math.log(ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET] + [-5.5]


def trifid_encrypt(plaintext: str, cube: str, period: int) -> str:
    """Encrypt plaintext with standard Delastelle Trifid over a 27-char cube."""
    if len(cube) != 27 or len(set(cube)) != 27:
        raise ValueError("cube must contain 27 unique symbols")
    if period < 1:
        raise ValueError("period must be >= 1")

    inv = {ch: idx for idx, ch in enumerate(cube)}
    out: list[str] = []
    n = len(plaintext)
    for start in range(0, n, period):
        block = plaintext[start : start + period]
        m = len(block)
        layers: list[int] = []
        rows: list[int] = []
        cols: list[int] = []
        for ch in block:
            idx = inv[ch]
            layers.append(idx // 9)
            rows.append((idx // 3) % 3)
            cols.append(idx % 3)
        seq = layers + rows + cols
        for k in range(m):
            c_idx = seq[3 * k] * 9 + seq[3 * k + 1] * 3 + seq[3 * k + 2]
            out.append(cube[c_idx])
    return "".join(out)


def trifid_decrypt(ciphertext: str, cube: str, period: int) -> str:
    """Decrypt ciphertext with standard Delastelle Trifid over a 27-char cube."""
    if len(cube) != 27 or len(set(cube)) != 27:
        raise ValueError("cube must contain 27 unique symbols")
    if period < 1:
        raise ValueError("period must be >= 1")

    inv = {ch: idx for idx, ch in enumerate(cube)}
    out: list[str] = []
    n = len(ciphertext)
    for start in range(0, n, period):
        block = ciphertext[start : start + period]
        m = len(block)
        seq: list[int] = []
        for ch in block:
            idx = inv[ch]
            seq.append(idx // 9)
            seq.append((idx // 3) % 3)
            seq.append(idx % 3)
        layers = seq[0:m]
        rows = seq[m : 2 * m]
        cols = seq[2 * m : 3 * m]
        for i in range(m):
            p_idx = layers[i] * 9 + rows[i] * 3 + cols[i]
            out.append(cube[p_idx])
    return "".join(out)


def build_decrypt_schedule(
    ct_ids: list[int], period: int
) -> tuple[list[int], list[int], list[int]]:
    """Precompute lookup indices u0, u1, u2 for O(N) Trifid decryption.

    For plaintext position i, its 3 coordinates (L, R, C) are:
      L = coord[u0[i]], R = coord[u1[i]], C = coord[u2[i]]
    where coord[ch * 3 + d] is coordinate d in {0,1,2} of symbol ch in the cube.
    """
    n = len(ct_ids)
    u0: list[int] = []
    u1: list[int] = []
    u2: list[int] = []
    for start in range(0, n, period):
        m = min(period, n - start)
        # seq[t] comes from ciphertext block position (t // 3), coordinate (t % 3)
        for i in range(m):
            t0 = i
            t1 = m + i
            t2 = 2 * m + i
            u0.append(ct_ids[start + (t0 // 3)] * 3 + (t0 % 3))
            u1.append(ct_ids[start + (t1 // 3)] * 3 + (t1 % 3))
            u2.append(ct_ids[start + (t2 // 3)] * 3 + (t2 % 3))
    return u0, u1, u2


def cube_str_to_ids(cube: str) -> list[int]:
    return [CHAR_TO_ID[ch] for ch in cube]


def cube_ids_to_str(cube_ids: list[int]) -> str:
    return "".join(ALPHA27[c] for c in cube_ids)


def build_coord_table(cube_ids: list[int]) -> list[int]:
    """Return 81-element list coord[ch*3 + d] for d in {0:layer, 1:row, 2:col}."""
    coord = [0] * 81
    for pos, ch in enumerate(cube_ids):
        base = ch * 3
        coord[base] = pos // 9
        coord[base + 1] = (pos // 3) % 3
        coord[base + 2] = pos % 3
    return coord


def fast_decrypt_ids(
    cube_ids: list[int],
    coord: list[int],
    u0: list[int],
    u1: list[int],
    u2: list[int],
) -> list[int]:
    return [
        cube_ids[coord[u0[i]] * 9 + coord[u1[i]] * 3 + coord[u2[i]]]
        for i in range(len(u0))
    ]


def verify_implementation() -> None:
    """Verify encrypt/decrypt round-trip and fast schedule equivalence."""
    test_cubes = [
        STD_ALPHABET + EXTRA_CHAR,
        KRYPTOS_ALPHABET + EXTRA_CHAR,
        make_keyed_alphabet("PALIMPSEST", STD_ALPHABET) + EXTRA_CHAR,
    ]
    for cube in test_cubes:
        cube_ids = cube_str_to_ids(cube)
        coord = build_coord_table(cube_ids)
        for p in (3, 4, 5, 7, 10, 17, 48, 96, 97):
            pt = trifid_decrypt(K4_CIPHERTEXT, cube, p)
            ct_back = trifid_encrypt(pt, cube, p)
            assert ct_back == K4_CIPHERTEXT, f"Round-trip failed for p={p}"
            u0, u1, u2 = build_decrypt_schedule(CT_IDS, p)
            fast_pt = "".join(
                ALPHA27[c] for c in fast_decrypt_ids(cube_ids, coord, u0, u1, u2)
            )
            assert fast_pt == pt, f"Fast decrypt mismatch for p={p}"

    # Verify exact constraint checker on a synthetic genuine Trifid ciphertext
    synth_pt = list("A" * N_LEN)
    rng = random.Random(123)
    for i in range(N_LEN):
        synth_pt[i] = STD_ALPHABET[rng.randrange(26)]
    for pos, ch in CRIB_CHARS.items():
        synth_pt[pos] = ch
    synth_pt_str = "".join(synth_pt)
    synth_cube = KRYPTOS_ALPHABET + EXTRA_CHAR
    for true_p in (5, 7, 11, 24, 97):
        synth_ct = trifid_encrypt(synth_pt_str, synth_cube, true_p)
        synth_ct_ids = [CHAR_TO_ID[c] for c in synth_ct]
        collision, _, _ = analyze_exact_constraints_for_ct(
            synth_ct_ids, CRIB_ITEMS, true_p
        )
        assert not collision, f"False positive contradiction on genuine Trifid p={true_p}"


def build_fixed_cubes() -> list[tuple[str, str]]:
    """Build fixed 27-char cubes for exhaustive p=3..97 sweep."""
    cubes: list[tuple[str, str]] = [
        ("STD+#", STD_ALPHABET + EXTRA_CHAR),
        ("KRYPTOS+#", KRYPTOS_ALPHABET + EXTRA_CHAR),
        ("#+STD", EXTRA_CHAR + STD_ALPHABET),
        ("#+KRYPTOS", EXTRA_CHAR + KRYPTOS_ALPHABET),
    ]
    seen = {c for _, c in cubes}
    for kw in KEYWORDS:
        c_std = make_keyed_alphabet(kw, STD_ALPHABET) + EXTRA_CHAR
        if c_std not in seen:
            cubes.append((f"{kw}(STD)+#", c_std))
            seen.add(c_std)
        c_kry = make_keyed_alphabet(kw, KRYPTOS_ALPHABET) + EXTRA_CHAR
        if c_kry not in seen:
            cubes.append((f"{kw}(KRYPTOS)+#", c_kry))
            seen.add(c_kry)
    return cubes


def run_fixed_cube_analysis() -> dict:
    """Sweep all fixed cubes across periods p = 3..97."""
    cubes = build_fixed_cubes()
    schedules = {p: build_decrypt_schedule(CT_IDS, p) for p in range(3, N_LEN + 1)}

    best_by_crib: list[dict] = []
    best_by_ioc: list[dict] = []
    overall_crib_best = -1
    overall_ioc_best = -1.0
    total_tested = 0

    for name, cube in cubes:
        cube_ids = cube_str_to_ids(cube)
        coord = build_coord_table(cube_ids)
        for p in range(3, N_LEN + 1):
            u0, u1, u2 = schedules[p]
            pt_ids = fast_decrypt_ids(cube_ids, coord, u0, u1, u2)
            cribs = sum(1 for pos, target in CRIB_ITEMS if pt_ids[pos] == target)
            pt_str = "".join(ALPHA27[c] for c in pt_ids)
            ioc = index_of_coincidence(pt_str)
            mll = monogram_log_likelihood(pt_str)
            n_hash = pt_ids.count(26)
            total_tested += 1

            rec = {
                "cube_name": name,
                "cube": cube,
                "period": p,
                "cribs": cribs,
                "ioc": ioc,
                "mll": mll,
                "n_hash": n_hash,
                "pt": pt_str,
            }
            if cribs > overall_crib_best:
                overall_crib_best = cribs
            if ioc > overall_ioc_best:
                overall_ioc_best = ioc

            best_by_crib.append(rec)
            best_by_ioc.append(rec)

    best_by_crib.sort(key=lambda r: (r["cribs"], r["ioc"], r["mll"]), reverse=True)
    best_by_ioc.sort(key=lambda r: (r["ioc"], r["cribs"], r["mll"]), reverse=True)

    return {
        "total_cubes": len(cubes),
        "total_tested": total_tested,
        "crib_best": overall_crib_best,
        "ioc_best": overall_ioc_best,
        "top_crib": best_by_crib[:10],
        "top_ioc": best_by_ioc[:5],
    }


def analyze_exact_constraints_for_ct(
    ct_ids: list[int], crib_items: list[tuple[int, int]], period: int
) -> tuple[bool, int, tuple[int, int] | None]:
    """Check if 24 cribs force two distinct letters into the same 3D cube cell.

    Returns (has_collision, num_equiv_classes, colliding_pair_or_None).
    """
    u0, u1, u2 = build_decrypt_schedule(ct_ids, period)
    parent = list(range(81))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for pos, target_ch in crib_items:
        union(u0[pos], target_ch * 3)
        union(u1[pos], target_ch * 3 + 1)
        union(u2[pos], target_ch * 3 + 2)

    sig_to_ch: dict[tuple[int, int, int], int] = {}
    colliding_pair: tuple[int, int] | None = None
    for ch in range(27):
        sig = (find(ch * 3), find(ch * 3 + 1), find(ch * 3 + 2))
        if sig in sig_to_ch:
            colliding_pair = (sig_to_ch[sig], ch)
            break
        sig_to_ch[sig] = ch

    num_classes = len({find(i) for i in range(81)})
    return (colliding_pair is not None, num_classes, colliding_pair)


def analyze_exact_constraints() -> dict:
    """Analyze exact 72-equation ternary equivalence classes for arbitrary cubes (p=3..97)."""
    contradicted_periods: list[tuple[int, int, tuple[int, int]]] = []
    consistent_periods: list[tuple[int, int]] = []

    for p in range(3, N_LEN + 1):
        collision, num_classes, pair = analyze_exact_constraints_for_ct(
            CT_IDS, CRIB_ITEMS, p
        )
        if collision and pair is not None:
            contradicted_periods.append((p, num_classes, pair))
        else:
            consistent_periods.append((p, num_classes))

    return {
        "contradicted_periods": contradicted_periods,
        "consistent_count": len(consistent_periods),
        "consistent_periods": consistent_periods,
    }


def score_state(
    cube_ids: list[int],
    coord: list[int],
    u0: list[int],
    u1: list[int],
    u2: list[int],
) -> tuple[float, int, int, float, float, int]:
    """Compute combined SA objective and component metrics.

    Returns (objective, crib_exact, crib_coord_matches, ioc, mll_penalized, n_hash).
    """
    # 1. Crib exact + ternary coordinate matches
    crib_exact = 0
    crib_coord = 0
    for pos, target_ch in CRIB_ITEMS:
        l_val = coord[u0[pos]]
        r_val = coord[u1[pos]]
        c_val = coord[u2[pos]]
        tb = target_ch * 3
        m = (l_val == coord[tb]) + (r_val == coord[tb + 1]) + (c_val == coord[tb + 2])
        crib_coord += m
        if m == 3:
            crib_exact += 1

    # 2. Full 97-char plaintext monogram log-likelihood and IoC
    counts = [0] * 27
    ll_sum = 0.0
    for i in range(N_LEN):
        ch = cube_ids[coord[u0[i]] * 9 + coord[u1[i]] * 3 + coord[u2[i]]]
        counts[ch] += 1
        ll_sum += LOG_PROBS[ch]

    n_hash = counts[26]
    n_alpha = N_LEN - n_hash
    if n_alpha >= 2:
        num = 0
        for c in counts[:26]:
            num += c * (c - 1)
        ioc = num / (n_alpha * (n_alpha - 1))
    else:
        ioc = 0.0

    mll = ll_sum / N_LEN

    # Combined objective:
    # - Strongly prioritize crib_exact (0..24) and smooth coordinate matches (0..72)
    # - Add English monogram log-likelihood (typical random ~ -3.55, English ~ -2.89)
    # - Add IoC bonus (random ~ 0.0385, English ~ 0.0667), scaled so it guides Englishness
    #   without overriding crib matches, and penalize excessive '#'
    obj = (
        crib_exact * 4.0
        + crib_coord * 1.2
        + mll * 8.0
        + min(ioc, 0.09) * 80.0
        - max(0, n_hash - 3) * 0.8
    )
    return obj, crib_exact, crib_coord, ioc, mll, n_hash


def run_sa_for_period(
    period: int,
    restarts: int = 4,
    steps_per_restart: int = 12000,
    seed: int = 42,
) -> dict:
    """Run Simulated Annealing over arbitrary 27-char cubes for a given period."""
    rng = random.Random(seed + period * 1009)
    u0, u1, u2 = build_decrypt_schedule(CT_IDS, period)

    starts = [
        cube_str_to_ids(STD_ALPHABET + EXTRA_CHAR),
        cube_str_to_ids(KRYPTOS_ALPHABET + EXTRA_CHAR),
    ]

    best_overall: dict | None = None

    t_start = 4.5
    t_end = 0.05
    cooling = (t_end / t_start) ** (1.0 / steps_per_restart)

    for r in range(restarts):
        if r < len(starts):
            cube_ids = list(starts[r])
        else:
            cube_ids = list(range(27))
            rng.shuffle(cube_ids)

        coord = build_coord_table(cube_ids)
        cur_obj, cur_crib, cur_coord, cur_ioc, cur_mll, cur_hash = score_state(
            cube_ids, coord, u0, u1, u2
        )

        best_local_obj = cur_obj
        best_local_cube = list(cube_ids)
        best_local_metrics = (cur_crib, cur_coord, cur_ioc, cur_mll, cur_hash)

        temp = t_start
        for _ in range(steps_per_restart):
            a = rng.randrange(27)
            b = rng.randrange(26)
            if b >= a:
                b += 1

            # Swap positions a and b in cube_ids and update coord for the 2 moved symbols
            ca = cube_ids[a]
            cb = cube_ids[b]
            cube_ids[a] = cb
            cube_ids[b] = ca

            ba = ca * 3
            bb = cb * 3
            old_a0, old_a1, old_a2 = coord[ba], coord[ba + 1], coord[ba + 2]
            coord[ba], coord[ba + 1], coord[ba + 2] = (
                coord[bb],
                coord[bb + 1],
                coord[bb + 2],
            )
            coord[bb], coord[bb + 1], coord[bb + 2] = old_a0, old_a1, old_a2

            new_obj, new_crib, new_coord, new_ioc, new_mll, new_hash = score_state(
                cube_ids, coord, u0, u1, u2
            )
            delta = new_obj - cur_obj

            if delta >= 0.0 or rng.random() < math.exp(delta / temp):
                cur_obj = new_obj
                cur_crib = new_crib
                cur_coord = new_coord
                cur_ioc = new_ioc
                cur_mll = new_mll
                cur_hash = new_hash
                if new_obj > best_local_obj:
                    best_local_obj = new_obj
                    best_local_cube = list(cube_ids)
                    best_local_metrics = (
                        new_crib,
                        new_coord,
                        new_ioc,
                        new_mll,
                        new_hash,
                    )
            else:
                # Revert swap
                cube_ids[a] = ca
                cube_ids[b] = cb
                coord[bb], coord[bb + 1], coord[bb + 2] = (
                    coord[ba],
                    coord[ba + 1],
                    coord[ba + 2],
                )
                coord[ba], coord[ba + 1], coord[ba + 2] = old_a0, old_a1, old_a2

            temp *= cooling

        cube_str = cube_ids_to_str(best_local_cube)
        pt = trifid_decrypt(K4_CIPHERTEXT, cube_str, period)
        exact_cribs, _ = check_cribs(pt)
        exact_ioc = index_of_coincidence(pt)
        exact_mll = monogram_log_likelihood(pt)
        n_hash = pt.count(EXTRA_CHAR)

        rec = {
            "period": period,
            "obj": best_local_obj,
            "cribs": exact_cribs,
            "coord_matches": best_local_metrics[1],
            "ioc": exact_ioc,
            "mll": exact_mll,
            "n_hash": n_hash,
            "cube": cube_str,
            "pt": pt,
        }
        if best_overall is None or (
            rec["cribs"],
            rec["obj"],
        ) > (
            best_overall["cribs"],
            best_overall["obj"],
        ):
            best_overall = rec

    assert best_overall is not None
    return best_overall


def main() -> None:
    t0 = time.perf_counter()
    verify_implementation()
    t_ver = time.perf_counter()

    print("=" * 78)
    print("Experiment H08: Trifid 27-Character Fractionation Cipher (K4)")
    print("=" * 78)
    print(f"[OK] Round-trip & fast-schedule verification passed ({t_ver - t0:.3f}s)\n")

    # 1. Exact Constraint Analysis (Arbitrary 27-char cube, p=3..97)
    t1 = time.perf_counter()
    constraint_res = analyze_exact_constraints()
    t2 = time.perf_counter()
    print(f"--- 1. Exact Ternary Coordinate Constraint Analysis (p=3..97, {t2 - t1:.3f}s) ---")
    print(
        f"Direct cube-bijection contradictions: {len(constraint_res['contradicted_periods'])} / 95 periods"
    )
    if constraint_res["contradicted_periods"]:
        sample = constraint_res["contradicted_periods"][:5]
        sample_str = ", ".join(
            f"p={p}({ALPHA27[a]}=={ALPHA27[b]}, cls={cls})"
            for p, cls, (a, b) in sample
        )
        print(f"  Sample contradictions: {sample_str}")
    if constraint_res["consistent_periods"]:
        min_cls = min(constraint_res["consistent_periods"], key=lambda x: x[1])
        max_cls = max(constraint_res["consistent_periods"], key=lambda x: x[1])
        print(
            f"Consistent periods: {constraint_res['consistent_count']} / 95 "
            f"(equiv classes: {min_cls[1]} [p={min_cls[0]}] .. {max_cls[1]} [p={max_cls[0]}])\n"
        )
    else:
        print(
            "Consistent periods: 0 / 95 -> MATHEMATICALLY PROVEN IMPOSSIBLE for ALL 27! "
            "cubes across ALL periods p=3..97 to achieve 24/24 cribs!\n"
        )

    # 2. Fixed-Cube Exhaustive Sweep (p=3..97)
    t3 = time.perf_counter()
    fixed_res = run_fixed_cube_analysis()
    t4 = time.perf_counter()
    print(
        f"--- 2. Fixed-Cube Sweep ({fixed_res['total_cubes']} cubes x 95 periods = "
        f"{fixed_res['total_tested']} configs, {t4 - t3:.3f}s) ---"
    )
    print(
        f"Fixed-cube best crib match: {fixed_res['crib_best']}/{TOTAL_CRIBS} | "
        f"best IoC: {fixed_res['ioc_best']:.4f}"
    )
    print("Top 5 fixed-cube results by crib match:")
    for r in fixed_res["top_crib"][:5]:
        print(
            f"  p={r['period']:2d} | {r['cube_name']:24s} | cribs={r['cribs']:2d}/24 | "
            f"IoC={r['ioc']:.4f} | mLL={r['mll']:.3f} | #={r['n_hash']:2d} | {r['pt'][:45]}..."
        )
    print("Top 3 fixed-cube results by IoC:")
    for r in fixed_res["top_ioc"][:3]:
        print(
            f"  p={r['period']:2d} | {r['cube_name']:24s} | cribs={r['cribs']:2d}/24 | "
            f"IoC={r['ioc']:.4f} | mLL={r['mll']:.3f} | #={r['n_hash']:2d}"
        )
    print()

    # 3. Simulated Annealing over Arbitrary 27-Char Cubes
    t5 = time.perf_counter()
    restarts = 4
    steps = 12000
    print(
        f"--- 3. Simulated Annealing over Arbitrary 27-Char Cubes "
        f"({len(SA_PERIODS)} periods, {restarts} restarts x {steps} steps each) ---"
    )
    sa_results: list[dict] = []
    for p in SA_PERIODS:
        tp0 = time.perf_counter()
        res = run_sa_for_period(p, restarts=restarts, steps_per_restart=steps, seed=2026)
        tp1 = time.perf_counter()
        sa_results.append(res)
        print(
            f"  p={p:2d} ({tp1 - tp0:4.2f}s) | cribs={res['cribs']:2d}/24 "
            f"(coords={res['coord_matches']:2d}/72) | IoC={res['ioc']:.4f} | "
            f"mLL={res['mll']:.3f} | #={res['n_hash']:2d} | cube={res['cube']}"
        )
        print(f"       PT: {res['pt']}")

    t6 = time.perf_counter()
    best_sa_crib = max(sa_results, key=lambda r: (r["cribs"], r["ioc"], r["mll"]))
    best_sa_ioc = max(sa_results, key=lambda r: (r["ioc"], r["cribs"]))

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(
        f"Fixed cubes (p=3..97): crib_best = {fixed_res['crib_best']}/24, "
        f"ioc_best = {fixed_res['ioc_best']:.4f}"
    )
    print(
        f"SA arbitrary cubes   : crib_best = {best_sa_crib['cribs']}/24 (p={best_sa_crib['period']}, "
        f"IoC={best_sa_crib['ioc']:.4f}, mLL={best_sa_crib['mll']:.3f}, #={best_sa_crib['n_hash']})"
    )
    print(
        f"SA highest IoC       : IoC = {best_sa_ioc['ioc']:.4f} (p={best_sa_ioc['period']}, "
        f"cribs={best_sa_ioc['cribs']}/24, mLL={best_sa_ioc['mll']:.3f}, #={best_sa_ioc['n_hash']})"
    )
    print(f"Total runtime        : {t6 - t0:.2f}s")


if __name__ == "__main__":
    main()
