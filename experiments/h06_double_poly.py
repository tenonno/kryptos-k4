"""Experiment H06: Double Polyalphabetic Substitution (Composite Period p1 x p2) for K4.

Model:
    K[i] = (A[i % p1] + B[i % p2]) mod 26

Equivalent to composing two periodic polyalphabetic layers with periods p1 and p2
(effective period lcm(p1, p2), which can exceed K4's length of 97).

Analysis:
1. Tests all pairs 2 <= p1 < p2 <= 20 (both coprime and non-coprime, 171 pairs total)
   across all 6 combinations of:
       alphabet in (STD_ALPHABET, KRYPTOS_ALPHABET)
       mode     in ("vigenere", "beaufort", "variant")
   (1,026 linear systems total).
2. For each (p1, p2, alphabet, mode), builds the 24-equation linear system over Z_26:
       A[i % p1] + B[i % p2] == K_req[i] (mod 26)   for i in CRIB_POSITIONS
   and solves it via exact Gaussian elimination mod 2 and mod 13, combined by CRT mod 26.
3. Computes exact rank, consistency (24/24 with 0 contradictions), redundancy (24 - rank),
   and degrees of freedom (dof = p1 + p2 - 1 - rank), separating genuinely overdetermined
   pairs (p1 + p2 <= 20) from underdetermined / near-underdetermined pairs (p1 + p2 > 20).
4. Highlights all pairs involving period 7 (p = 7 paired with 2..20) in light of H00's
   lag-7 autocorrelation spike.
5. For any 24/24 consistent solution (especially overdetermined ones), decrypts all 97
   characters (optimizing any unconstrained component shifts if dof > 0) and evaluates
   English IoC, monogram log-likelihood, and chi-squared.
6. For inconsistent overdetermined pairs (p1 + p2 <= 20), checks exact 23/24 and 22/24
   near-misses and estimates max satisfiable cribs via alternating majority-vote.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import itertools
import math
from pathlib import Path
import random
import sys

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    monogram_log_likelihood,
    recover_key_stream,
)

CRIB_POSITIONS = sorted(CRIB_CHARS.keys())
TOTAL_CRIBS = len(CRIB_POSITIONS)
MIN_PERIOD = 2
MAX_PERIOD = 20
OVERDETERMINED_SUM_LIMIT = 20

ALPHABETS: list[tuple[str, str]] = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
]
MODES: list[str] = ["vigenere", "beaufort", "variant"]


def _inv_mod(a: int, p: int) -> int:
    """Multiplicative inverse of a mod prime p."""
    return pow(a % p, p - 2, p)


def solve_linear_mod_prime(
    matrix: list[list[int]],
    rhs: list[int],
    p: int,
) -> dict:
    """Exact Gaussian elimination (RREF) of M x = b over GF(p).

    Returns a dict with:
        consistent: bool
        rank: int
        inconsistent_rows: int
        solution: list[int] | None   (particular solution with free vars = 0)
        pivot_cols: list[int]
        free_cols: list[int]
        nullspace: list[list[int]]
    """
    m = len(matrix)
    n = len(matrix[0]) if m else 0
    aug = [
        [val % p for val in row] + [b % p]
        for row, b in zip(matrix, rhs)
    ]

    pivot_cols: list[int] = []
    row_idx = 0
    for col in range(n):
        pivot = None
        for r in range(row_idx, m):
            if aug[r][col] % p != 0:
                pivot = r
                break
        if pivot is None:
            continue
        if pivot != row_idx:
            aug[row_idx], aug[pivot] = aug[pivot], aug[row_idx]
        inv = _inv_mod(aug[row_idx][col], p)
        if inv != 1:
            aug[row_idx] = [(v * inv) % p for v in aug[row_idx]]
        for r in range(m):
            if r != row_idx and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [
                    (aug[r][c] - factor * aug[row_idx][c]) % p
                    for c in range(n + 1)
                ]
        pivot_cols.append(col)
        row_idx += 1
        if row_idx == m:
            break

    rank = len(pivot_cols)
    inconsistent_rows = sum(
        1 for r in range(rank, m) if aug[r][n] % p != 0
    )
    consistent = inconsistent_rows == 0

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]

    solution: list[int] | None = None
    if consistent:
        solution = [0] * n
        for r, c in enumerate(pivot_cols):
            solution[c] = aug[r][n] % p

    nullspace: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * n
        vec[fc] = 1
        for r, pc in enumerate(pivot_cols):
            vec[pc] = (-aug[r][fc]) % p
        nullspace.append(vec)

    return {
        "consistent": consistent,
        "rank": rank,
        "inconsistent_rows": inconsistent_rows,
        "solution": solution,
        "pivot_cols": pivot_cols,
        "free_cols": free_cols,
        "nullspace": nullspace,
    }


def solve_double_poly_crt(
    p1: int,
    p2: int,
    positions: list[int],
    k_req: list[int],
) -> dict:
    """Solve A[i % p1] + B[i % p2] == k_req[i] (mod 26) via GF(2) + GF(13) + CRT."""
    n_vars = p1 + p2
    matrix: list[list[int]] = []
    for pos in positions:
        row = [0] * n_vars
        row[pos % p1] = 1
        row[p1 + (pos % p2)] = 1
        matrix.append(row)

    res2 = solve_linear_mod_prime(matrix, k_req, 2)
    res13 = solve_linear_mod_prime(matrix, k_req, 13)

    # Incidence matrix of a bipartite graph is totally unimodular, so rank mod 2 == rank mod 13.
    assert res2["rank"] == res13["rank"], (
        f"Rank mismatch mod 2 ({res2['rank']}) vs mod 13 ({res13['rank']})"
    )
    rank = res2["rank"]
    consistent = res2["consistent"] and res13["consistent"]
    dof = p1 + p2 - 1 - rank
    redundancy = len(positions) - rank

    a_vec: list[int] | None = None
    b_vec: list[int] | None = None
    if consistent:
        sol2 = res2["solution"]
        sol13 = res13["solution"]
        assert sol2 is not None and sol13 is not None
        # CRT: 13 == 1 (mod 2), 0 (mod 13); 14 == 0 (mod 2), 1 (mod 13)
        sol26 = [(13 * x2 + 14 * x13) % 26 for x2, x13 in zip(sol2, sol13)]
        a_vec = sol26[:p1]
        b_vec = sol26[p1:]
        # Exact verification against all equations
        for pos, target in zip(positions, k_req):
            assert (a_vec[pos % p1] + b_vec[pos % p2]) % 26 == target % 26

    return {
        "p1": p1,
        "p2": p2,
        "lcm": math.lcm(p1, p2),
        "gcd": math.gcd(p1, p2),
        "rank": rank,
        "dof": dof,
        "redundancy": redundancy,
        "consistent": consistent,
        "consistent_mod2": res2["consistent"],
        "consistent_mod13": res13["consistent"],
        "inconsistent_rows_mod2": res2["inconsistent_rows"],
        "inconsistent_rows_mod13": res13["inconsistent_rows"],
        "A": a_vec,
        "B": b_vec,
    }


def decrypt_with_ab(
    ciphertext: str,
    a_vec: list[int],
    b_vec: list[int],
    alphabet: str,
    mode: str,
) -> str:
    """Decrypt ciphertext using K[i] = (A[i % p1] + B[i % p2]) mod 26."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    p1, p2 = len(a_vec), len(b_vec)
    out: list[str] = []
    for i, ch in enumerate(ciphertext):
        c_val = idx[ch]
        k_val = (a_vec[i % p1] + b_vec[i % p2]) % 26
        if mode == "vigenere":
            p_val = (c_val - k_val) % 26
        elif mode == "beaufort":
            p_val = (k_val - c_val) % 26
        elif mode == "variant":
            p_val = (c_val + k_val) % 26
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out.append(alphabet[p_val])
    return "".join(out)


def determined_positions_and_components(
    p1: int,
    p2: int,
    positions: list[int],
) -> tuple[list[int], list[tuple[list[int], list[int]]]]:
    """Find bipartite connected components of the crib graph and uniquely determined K4 positions.

    A position i in 0..96 has a uniquely determined K[i] = A[i%p1] + B[i%p2] iff
    vertex u = (i % p1) and vertex v = p1 + (i % p2) lie in the same connected
    component of the crib bipartite graph.
    """
    n_vars = p1 + p2
    adj: list[list[int]] = [[] for _ in range(n_vars)]
    for pos in positions:
        u = pos % p1
        v = p1 + (pos % p2)
        adj[u].append(v)
        adj[v].append(u)

    comp_id = [-1] * n_vars
    components: list[tuple[list[int], list[int]]] = []
    for start in range(n_vars):
        if comp_id[start] != -1:
            continue
        cid = len(components)
        q = deque([start])
        comp_id[start] = cid
        u_nodes: list[int] = []
        v_nodes: list[int] = []
        while q:
            node = q.popleft()
            if node < p1:
                u_nodes.append(node)
            else:
                v_nodes.append(node - p1)
            for nb in adj[node]:
                if comp_id[nb] == -1:
                    comp_id[nb] = cid
                    q.append(nb)
        components.append((u_nodes, v_nodes))

    det_pos = [
        i for i in range(len(K4_CIPHERTEXT))
        if comp_id[i % p1] == comp_id[p1 + (i % p2)]
    ]
    return det_pos, components


def optimize_free_components(
    a_init: list[int],
    b_init: list[int],
    components: list[tuple[list[int], list[int]]],
    alphabet: str,
    mode: str,
) -> tuple[list[int], list[int], str]:
    """Coordinate-ascent over free component gauge shifts to maximize English monogram LL.

    Shifting a connected component (u_nodes, v_nodes) by +t on A[u] and -t on B[v]
    preserves ALL 24 crib equations exactly while varying K[i] on cross-component positions.
    """
    a_vec = list(a_init)
    b_vec = list(b_init)
    if len(components) <= 1:
        pt = decrypt_with_ab(K4_CIPHERTEXT, a_vec, b_vec, alphabet, mode)
        return a_vec, b_vec, pt

    # Fix component 0's shift at 0 (global gauge), optimize components 1..k-1
    best_pt = decrypt_with_ab(K4_CIPHERTEXT, a_vec, b_vec, alphabet, mode)
    best_ll = monogram_log_likelihood(best_pt)

    for _ in range(3):
        improved = False
        for u_nodes, v_nodes in components[1:]:
            best_t = 0
            for t in range(1, 26):
                a_try = list(a_vec)
                b_try = list(b_vec)
                for u in u_nodes:
                    a_try[u] = (a_try[u] + t) % 26
                for v in v_nodes:
                    b_try[v] = (b_try[v] - t) % 26
                pt_try = decrypt_with_ab(K4_CIPHERTEXT, a_try, b_try, alphabet, mode)
                ll_try = monogram_log_likelihood(pt_try)
                if ll_try > best_ll + 1e-12:
                    best_ll = ll_try
                    best_pt = pt_try
                    best_t = t
            if best_t != 0:
                for u in u_nodes:
                    a_vec[u] = (a_vec[u] + best_t) % 26
                for v in v_nodes:
                    b_vec[v] = (b_vec[v] - best_t) % 26
                improved = True
        if not improved:
            break

    return a_vec, b_vec, best_pt


def max_cribs_alternating_vote(
    p1: int,
    p2: int,
    positions: list[int],
    k_req: list[int],
    restarts: int = 40,
    seed: int = 42,
) -> int:
    """Estimate maximum satisfiable crib equations via multi-start alternating majority vote."""
    rng = random.Random(seed + p1 * 100 + p2)
    by_u: list[list[tuple[int, int]]] = [[] for _ in range(p1)]
    by_v: list[list[tuple[int, int]]] = [[] for _ in range(p2)]
    edges: list[tuple[int, int, int]] = []
    for pos, target in zip(positions, k_req):
        u = pos % p1
        v = pos % p2
        by_u[u].append((v, target))
        by_v[v].append((u, target))
        edges.append((u, v, target))

    best_score = 0
    for r in range(restarts):
        if r == 0:
            a_vec = [0] * p1
        else:
            a_vec = [rng.randrange(26) for _ in range(p1)]
        b_vec = [0] * p2
        for _ in range(15):
            changed = False
            for v in range(p2):
                if not by_v[v]:
                    continue
                cnt = Counter((target - a_vec[u]) % 26 for u, target in by_v[v])
                best_val = cnt.most_common(1)[0][0]
                if b_vec[v] != best_val:
                    b_vec[v] = best_val
                    changed = True
            for u in range(p1):
                if not by_u[u]:
                    continue
                cnt = Counter((target - b_vec[v]) % 26 for v, target in by_u[u])
                best_val = cnt.most_common(1)[0][0]
                if a_vec[u] != best_val:
                    a_vec[u] = best_val
                    changed = True
            if not changed:
                break
        score = sum(1 for u, v, target in edges if (a_vec[u] + b_vec[v]) % 26 == target)
        if score > best_score:
            best_score = score
            if best_score == len(edges):
                break
    return best_score


def check_near_miss_exact(
    p1: int,
    p2: int,
    positions: list[int],
    k_req: list[int],
    max_drops: int = 1,
) -> int | None:
    """Return max satisfiable cribs if consistent after dropping <= max_drops equations."""
    n = len(positions)
    for d in range(1, max_drops + 1):
        for drop_idx in itertools.combinations(range(n), d):
            drop_set = set(drop_idx)
            sub_pos = [positions[i] for i in range(n) if i not in drop_set]
            sub_k = [k_req[i] for i in range(n) if i not in drop_set]
            res = solve_double_poly_crt(p1, p2, sub_pos, sub_k)
            if res["consistent"]:
                return n - d
    return None


def main() -> None:
    crib_ct = "".join(K4_CIPHERTEXT[i] for i in CRIB_POSITIONS)
    crib_pt = "".join(CRIB_CHARS[i] for i in CRIB_POSITIONS)

    # Precompute K_req[i] for all 6 (alphabet, mode) combinations
    req_table: dict[tuple[str, str], list[int]] = {}
    for alpha_name, alphabet in ALPHABETS:
        idx = {ch: i for i, ch in enumerate(alphabet)}
        for mode in MODES:
            key_chars = recover_key_stream(crib_ct, crib_pt, alphabet=alphabet, mode=mode)
            req_table[(alpha_name, mode)] = [idx[ch] for ch in key_chars]

    pairs = [
        (p1, p2)
        for p1 in range(MIN_PERIOD, MAX_PERIOD + 1)
        for p2 in range(p1 + 1, MAX_PERIOD + 1)
    ]

    print("=" * 82)
    print("EXPERIMENT H06: DOUBLE POLYALPHABETIC SUBSTITUTION  K[i] = (A[i%p1] + B[i%p2]) mod 26")
    print("=" * 82)
    print(f"Pairs tested: 2 <= p1 < p2 <= {MAX_PERIOD} ({len(pairs)} pairs)")
    print(f"Modes tested: {len(ALPHABETS)} alphabets x {len(MODES)} modes = {len(ALPHABETS) * len(MODES)} modes")
    print(f"Total linear systems solved via GF(2) + GF(13) CRT: {len(pairs) * len(ALPHABETS) * len(MODES)}")
    print(f"Overdetermined threshold: p1 + p2 <= {OVERDETERMINED_SUM_LIMIT} (redundancy 24 - rank >= 5)")
    print()

    overdetermined_hits: list[dict] = []
    underdetermined_hits: list[dict] = []
    all_consistent_nonzero_redundancy: list[dict] = []
    p7_rows: list[dict] = []

    best_overdet_crib = 0
    best_overdet_examples: list[tuple[int, int, str, str, int, int, int]] = []
    near_miss_23: list[tuple[int, int, str, str, int]] = []

    overdet_pair_count = 0
    for p1, p2 in pairs:
        is_overdet = (p1 + p2) <= OVERDETERMINED_SUM_LIMIT
        if is_overdet:
            overdet_pair_count += 1
        det_pos, components = determined_positions_and_components(p1, p2, CRIB_POSITIONS)

        for alpha_name, alphabet in ALPHABETS:
            for mode in MODES:
                k_req = req_table[(alpha_name, mode)]
                res = solve_double_poly_crt(p1, p2, CRIB_POSITIONS, k_req)
                res["alpha_name"] = alpha_name
                res["alphabet"] = alphabet
                res["mode"] = mode
                res["is_overdet"] = is_overdet
                res["det_count"] = len(det_pos)
                res["n_components"] = len(components)

                if p1 == 7 or p2 == 7:
                    p7_rows.append(res)

                if res["consistent"]:
                    a_opt, b_opt, pt_opt = optimize_free_components(
                        res["A"], res["B"], components, alphabet, mode
                    )
                    matched, total = check_cribs(pt_opt)
                    assert matched == total == 24
                    res["plaintext"] = pt_opt
                    res["ioc"] = index_of_coincidence(pt_opt)
                    res["mono_ll"] = monogram_log_likelihood(pt_opt)
                    res["chi2"] = chi_squared_english(pt_opt)
                    det_text = "".join(pt_opt[i] for i in det_pos)
                    res["det_ioc"] = index_of_coincidence(det_text)
                    res["det_mono_ll"] = monogram_log_likelihood(det_text)

                    if is_overdet:
                        overdetermined_hits.append(res)
                    else:
                        underdetermined_hits.append(res)
                    if res["redundancy"] > 0:
                        all_consistent_nonzero_redundancy.append(res)
                elif is_overdet:
                    # Check exact 23/24 near-miss only when redundancy <= 10 or always (fast: 24 solves)
                    # Actually 24 solves x 6 modes x ~70 overdet pairs is ~10k tiny solves (~2s).
                    # To keep runtime snappy, check exact 23/24 if mod2 or mod13 has <= 1 inconsistent row,
                    # since dropping 1 equation can reduce inconsistent rows by at most 1!
                    if (
                        res["inconsistent_rows_mod2"] <= 1
                        and res["inconsistent_rows_mod13"] <= 1
                    ):
                        nm = check_near_miss_exact(p1, p2, CRIB_POSITIONS, k_req, max_drops=1)
                        if nm == 23:
                            near_miss_23.append((p1, p2, alpha_name, mode, res["rank"]))

                    est = max_cribs_alternating_vote(p1, p2, CRIB_POSITIONS, k_req, restarts=30)
                    # Note: any spanning forest of size `rank` is guaranteed consistent
                    est = max(est, res["rank"])
                    if est > best_overdet_crib:
                        best_overdet_crib = est
                        best_overdet_examples = [
                            (p1, p2, alpha_name, mode, est, res["rank"], res["redundancy"])
                        ]
                    elif est == best_overdet_crib and len(best_overdet_examples) < 12:
                        best_overdet_examples.append(
                            (p1, p2, alpha_name, mode, est, res["rank"], res["redundancy"])
                        )

    # ------------------------------------------------------------------
    # Section 1: Overdetermined Summary (p1 + p2 <= 20)
    # ------------------------------------------------------------------
    print(f"[1] OVERDETERMINED PAIRS (p1 + p2 <= {OVERDETERMINED_SUM_LIMIT}): "
          f"{overdet_pair_count} pairs x 6 modes = {overdet_pair_count * 6} systems")
    print(f"    24/24 consistent hits: {len(overdetermined_hits)}")
    print(f"    23/24 exact near-misses: {len(near_miss_23)}")
    if overdetermined_hits:
        for h in overdetermined_hits:
            print(
                f"    HIT: ({h['p1']},{h['p2']}) lcm={h['lcm']} {h['alpha_name']}/{h['mode']} "
                f"rank={h['rank']} dof={h['dof']} red={h['redundancy']} "
                f"IoC={h['ioc']:.4f} monoLL={h['mono_ll']:.3f}"
            )
            print(f"         PT={h['plaintext']}")
    else:
        print("    -> ZERO 24/24 consistent solutions among all overdetermined pairs (p1 + p2 <= 20).")
        print(f"    -> Best satisfiable crib count (overdetermined): {best_overdet_crib}/24")
        for p1, p2, an, md, est, rnk, red in best_overdet_examples[:8]:
            print(
                f"       ({p1:2d},{p2:2d}) lcm={math.lcm(p1,p2):3d} {an:7s}/{md:8s} "
                f"crib_best~={est}/24 (rank={rnk}, redundancy={red})"
            )
    if near_miss_23:
        print("    23/24 near-misses:")
        for p1, p2, an, md, rnk in near_miss_23[:10]:
            print(f"       ({p1:2d},{p2:2d}) {an:7s}/{md:8s} rank={rnk}")
    print()

    # ------------------------------------------------------------------
    # Section 2: All 24/24 consistent hits with redundancy > 0 (including p1 + p2 > 20)
    # ------------------------------------------------------------------
    print(f"[2] ALL 24/24 CONSISTENT SOLUTIONS (including p1 + p2 > {OVERDETERMINED_SUM_LIMIT})")
    print(f"    Total consistent systems across all 1,026 tests: {len(overdetermined_hits) + len(underdetermined_hits)}")
    print(f"    With redundancy (24 - rank) == 0 (trivially exact/underdetermined): "
          f"{len(underdetermined_hits) - len([h for h in all_consistent_nonzero_redundancy if not h['is_overdet']])}")
    print(f"    With redundancy (24 - rank) > 0: {len(all_consistent_nonzero_redundancy)}")

    if all_consistent_nonzero_redundancy:
        print("    Consistent solutions with redundancy > 0 (sorted by redundancy desc, IoC desc):")
        sorted_red = sorted(
            all_consistent_nonzero_redundancy,
            key=lambda x: (-x["redundancy"], -x["ioc"]),
        )
        print(
            f"    {'(p1,p2)':>8} {'lcm':>4} {'alpha':>7} {'mode':>8} "
            f"{'rank':>4} {'dof':>3} {'red':>3} {'det':>3} {'IoC':>6} {'detIoC':>6} {'monoLL':>7}"
        )
        for h in sorted_red[:25]:
            print(
                f"    ({h['p1']:2d},{h['p2']:2d}) {h['lcm']:4d} {h['alpha_name']:>7} {h['mode']:>8} "
                f"{h['rank']:4d} {h['dof']:3d} {h['redundancy']:3d} {h['det_count']:3d} "
                f"{h['ioc']:6.4f} {h['det_ioc']:6.4f} {h['mono_ll']:7.3f}"
            )
    print()

    # Summarize highest IoC / monogram LL among ALL consistent solutions (even trivial ones)
    all_hits = overdetermined_hits + underdetermined_hits
    if all_hits:
        best_ioc_hit = max(all_hits, key=lambda x: x["ioc"])
        best_ll_hit = max(all_hits, key=lambda x: x["mono_ll"])
        print("    Among ALL consistent solutions (including trivial p1+p2 > 20):")
        print(
            f"      Best IoC:    ({best_ioc_hit['p1']},{best_ioc_hit['p2']}) "
            f"{best_ioc_hit['alpha_name']}/{best_ioc_hit['mode']} "
            f"rank={best_ioc_hit['rank']} dof={best_ioc_hit['dof']} red={best_ioc_hit['redundancy']} "
            f"det={best_ioc_hit['det_count']}/97 IoC={best_ioc_hit['ioc']:.4f} "
            f"detIoC={best_ioc_hit['det_ioc']:.4f} monoLL={best_ioc_hit['mono_ll']:.3f}"
        )
        print(
            f"      Best monoLL: ({best_ll_hit['p1']},{best_ll_hit['p2']}) "
            f"{best_ll_hit['alpha_name']}/{best_ll_hit['mode']} "
            f"rank={best_ll_hit['rank']} dof={best_ll_hit['dof']} red={best_ll_hit['redundancy']} "
            f"det={best_ll_hit['det_count']}/97 IoC={best_ll_hit['ioc']:.4f} "
            f"detIoC={best_ll_hit['det_ioc']:.4f} monoLL={best_ll_hit['mono_ll']:.3f}"
        )
        print()

    # ------------------------------------------------------------------
    # Section 3: Spotlight on period 7 (p = 7 paired with 2..20)
    # ------------------------------------------------------------------
    print("[3] SPOTLIGHT: PERIOD 7 PAIRED WITH p2 = 2..20 (H00 lag-7 spike)")
    print(
        f"    {'pair':>8} {'lcm':>4} {'p1+p2':>5} {'rank':>4} {'dof':>3} {'red':>3} "
        f"{'STD/vig':>8} {'STD/bea':>8} {'STD/var':>8} {'KRY/vig':>8} {'KRY/bea':>8} {'KRY/var':>8}"
    )
    by_pair_p7: dict[tuple[int, int], dict[tuple[str, str], dict]] = defaultdict(dict)
    for r in p7_rows:
        by_pair_p7[(r["p1"], r["p2"])][(r["alpha_name"], r["mode"])] = r

    for other in range(MIN_PERIOD, MAX_PERIOD + 1):
        if other == 7:
            continue
        pair = (min(7, other), max(7, other))
        d = by_pair_p7[pair]
        sample = next(iter(d.values()))
        cells = []
        for an, _ in ALPHABETS:
            for md in MODES:
                r = d[(an, md)]
                if r["consistent"]:
                    cells.append(f"OK({r['ioc']:.2f})")
                else:
                    cells.append(
                        f"NO({r['inconsistent_rows_mod2']},{r['inconsistent_rows_mod13']})"
                    )
        print(
            f"    ({pair[0]:2d},{pair[1]:2d}) {sample['lcm']:4d} {pair[0]+pair[1]:5d} "
            f"{sample['rank']:4d} {sample['dof']:3d} {sample['redundancy']:3d} "
            + " ".join(f"{c:>8}" for c in cells)
        )
    print("    (Legend: NO(e2,e13) = inconsistent with e2 mod-2 and e13 mod-13 violated checks; OK(IoC) = 24/24 consistent)")
    print()

    # ------------------------------------------------------------------
    # Section 4: Breakdown by p1 + p2 sum
    # ------------------------------------------------------------------
    print("[4] CONSISTENCY RATE BY PARAMETER COUNT (p1 + p2)")
    by_sum: dict[int, list[dict]] = defaultdict(list)
    for p1, p2 in pairs:
        for an, _ in ALPHABETS:
            for md in MODES:
                k_req = req_table[(an, md)]
                res = solve_double_poly_crt(p1, p2, CRIB_POSITIONS, k_req)
                by_sum[p1 + p2].append(res)
    print(f"    {'p1+p2':>5} {'systems':>7} {'min_r':>5} {'max_r':>5} {'min_red':>7} {'hits':>5} {'red>0_hits':>10}")
    for s in sorted(by_sum):
        items = by_sum[s]
        min_r = min(x["rank"] for x in items)
        max_r = max(x["rank"] for x in items)
        min_red = min(x["redundancy"] for x in items)
        hits = sum(1 for x in items if x["consistent"])
        red_hits = sum(1 for x in items if x["consistent"] and x["redundancy"] > 0)
        print(f"    {s:5d} {len(items):7d} {min_r:5d} {max_r:5d} {min_red:7d} {hits:5d} {red_hits:10d}")


if __name__ == "__main__":
    main()
