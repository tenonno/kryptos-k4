#!/usr/bin/env python3
"""Exact enumeration of Base-10 (99,999) and Base-8 (32,767) 5-digit Gromark primers
for K4, testing BOTH:
1. Bean (2021) pairwise inequalities + equality (verifying exact 1,040 base-10 count)
2. Full bipartite difference-graph consistency & exact (A_P, A_C) in S_26 x S_26
   bijection feasibility (cycle consistency, intra-component injectivity, and
   inter-component disjoint shift packing).
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
CRIB_ITEMS = sorted(CRIB_CHARS.items())  # 24 (pos, p_ch)
CRIB_DATA = [(pos, ord(p_ch) - 65, ord(K4_CIPHERTEXT[pos]) - 65) for pos, p_ch in CRIB_ITEMS]


def expand_gromark(primer: tuple[int, int, int, int, int], base: int, length: int = 97) -> list[int]:
    k = list(primer)
    for i in range(5, length):
        k.append((k[i - 5] + k[i - 4]) % base)
    return k


def check_bean_pairwise(k: list[int]) -> bool:
    """Bean (2021) p. 6-7: 21 pairwise inequalities + 1 equality k27 == k65."""
    if k[27] != k[65]:
        return False
    # Same P -> different C => k_i != k_j
    if k[24] == k[28] or k[28] == k[33] or k[24] == k[33]: return False  # T
    if k[21] == k[30] or k[21] == k[64] or k[30] == k[64]: return False  # E
    if k[68] == k[25]: return False  # N
    if k[22] == k[31]: return False  # A
    if k[66] == k[70]: return False  # L
    if k[26] == k[71]: return False  # O
    if k[69] == k[72]: return False  # C
    if k[23] == k[32]: return False  # S
    # Same C -> different P => k_i != k_j
    if k[71] == k[21]: return False  # F
    if k[25] == k[26]: return False  # Q
    if k[24] == k[66]: return False  # V
    if k[31] == k[73]: return False  # K
    if k[29] == k[63]: return False  # N
    if k[32] == k[33]: return False  # S
    if k[67] == k[68]: return False  # T
    if k[27] == k[72]: return False  # P
    if k[23] == k[28]: return False  # R
    return True


def check_full_bipartite_bijection(k: list[int]) -> tuple[bool, str, dict]:
    """Exact test of whether there exist bijections p, c: A..Z -> Z/26Z
    such that c(C_i) - p(P_i) == k_i (mod 26) for all 24 K4 cribs.
    Vertices: 0..25 are P-letters, 26..51 are C-letters.
    Edge: P_i -> 26+C_i with weight +k_i (mod 26), and 26+C_i -> P_i with weight -k_i (mod 26).
    """
    adj: dict[int, list[tuple[int, int]]] = {}
    for pos, pv, cv in CRIB_DATA:
        u = pv
        v = 26 + cv
        w = k[pos] % 26
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, (-w) % 26))

    rel: dict[int, int] = {}
    comps: list[tuple[int, int, list[tuple[int, int]]]] = []  # (p_mask, c_mask, [(node, rel_val)])

    for start in sorted(adj.keys()):
        if start in rel:
            continue
        rel[start] = 0
        q = deque([start])
        p_mask = 0
        c_mask = 0
        members = [(start, 0)]
        if start < 26:
            p_mask |= 1 << 0
        else:
            c_mask |= 1 << 0

        while q:
            u = q.popleft()
            ru = rel[u]
            for v, w in adj[u]:
                rv = (ru + w) % 26
                if v not in rel:
                    if v < 26:
                        if p_mask & (1 << rv):
                            return False, "INTRA_COMP_P_COLLISION", {}
                        p_mask |= 1 << rv
                    else:
                        if c_mask & (1 << rv):
                            return False, "INTRA_COMP_C_COLLISION", {}
                        c_mask |= 1 << rv
                    rel[v] = rv
                    members.append((v, rv))
                    q.append(v)
                elif rel[v] != rv:
                    return False, "CYCLE_CONTRADICTION", {}
        comps.append((p_mask, c_mask, members))

    # Sort components largest-first for fast exact packing
    comps.sort(key=lambda x: len(x[2]), reverse=True)
    full26 = (1 << 26) - 1
    shifts = [0] * len(comps)

    def pack(idx: int, used_p: int, used_c: int) -> bool:
        if idx == len(comps):
            return True
        pm, cm, _ = comps[idx]
        t_lim = 1 if idx == 0 else 26
        for t in range(t_lim):
            rpm = pm if t == 0 else (((pm << t) | (pm >> (26 - t))) & full26)
            rcm = cm if t == 0 else (((cm << t) | (cm >> (26 - t))) & full26)
            if (used_p & rpm) == 0 and (used_c & rcm) == 0:
                shifts[idx] = t
                if pack(idx + 1, used_p | rpm, used_c | rcm):
                    return True
        return False

    if not pack(0, 0, 0):
        return False, "INTER_COMP_PACKING_UNSAT", {}

    # Reconstruct witness (p, c) and verify 24/24
    p_map = {}
    c_map = {}
    for ci, (_, _, members) in enumerate(comps):
        sh = shifts[ci]
        for node, rv in members:
            val = (rv + sh) % 26
            if node < 26:
                p_map[node] = val
            else:
                c_map[node - 26] = val
    assert len(set(p_map.values())) == len(p_map)
    assert len(set(c_map.values())) == len(c_map)
    for pos, pv, cv in CRIB_DATA:
        assert (c_map[cv] - p_map[pv]) % 26 == k[pos] % 26

    return True, "SAT", {
        "num_components": len(comps),
        "component_sizes": [len(c[2]) for c in comps],
    }


def scan_base(base: int) -> dict:
    t0 = time.time()
    total = base ** 5 - 1
    pass_pairwise = 0
    reason_counts: dict[str, int] = {}
    survivors = []

    for x in range(1, base ** 5):
        d4 = x % base
        d3 = (x // base) % base
        d2 = (x // (base ** 2)) % base
        d1 = (x // (base ** 3)) % base
        d0 = (x // (base ** 4)) % base
        primer = (d0, d1, d2, d3, d4)
        k = expand_gromark(primer, base)
        if not check_bean_pairwise(k):
            continue
        pass_pairwise += 1
        ok, reason, info = check_full_bipartite_bijection(k)
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if ok:
            # Compute Blackman average ciphertext IoC by key digit
            ioc_sum = 0.0
            n_groups = 0
            for dig in range(base):
                sub = [K4_CIPHERTEXT[i] for i in range(97) if k[i] == dig]
                L = len(sub)
                if L >= 2:
                    freqs = {}
                    for ch in sub:
                        freqs[ch] = freqs.get(ch, 0) + 1
                    ioc_sum += sum(f * (f - 1) for f in freqs.values()) / (L * (L - 1))
                    n_groups += 1
            avg_ioc = ioc_sum / max(1, n_groups)
            survivors.append({
                "primer": "".join(str(d) for d in primer),
                "base": base,
                "num_components": info["num_components"],
                "component_sizes": info["component_sizes"],
                "blackman_avg_ioc": round(avg_ioc, 5),
                "has_zero_digit": (0 in k),
            })

    survivors.sort(key=lambda s: s["blackman_avg_ioc"], reverse=True)
    return {
        "base": base,
        "total_nonzero_primers": total,
        "pass_bean_pairwise_21ineq_1eq": pass_pairwise,
        "bipartite_bijection_reasons": reason_counts,
        "exact_bijection_survivors_count": len(survivors),
        "survivors": survivors,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def main() -> None:
    res10 = scan_base(10)
    res8 = scan_base(8)
    print(f"[Base 10] total={res10['total_nonzero_primers']} pairwise={res10['pass_bean_pairwise_21ineq_1eq']} "
          f"exact_bijection_survivors={res10['exact_bijection_survivors_count']} reasons={res10['bipartite_bijection_reasons']}")
    print("  Base 10 primers:", [s["primer"] for s in res10["survivors"]])
    print("  Top 5 by Blackman IoC:", [(s["primer"], s["blackman_avg_ioc"], s["component_sizes"]) for s in res10["survivors"][:5]])

    print(f"[Base 8 ] total={res8['total_nonzero_primers']} pairwise={res8['pass_bean_pairwise_21ineq_1eq']} "
          f"exact_bijection_survivors={res8['exact_bijection_survivors_count']} reasons={res8['bipartite_bijection_reasons']}")
    print("  Base 8 primers:", [(s["primer"], s["blackman_avg_ioc"], s["component_sizes"]) for s in res8["survivors"]])

    out = {"base10": res10, "base8": res8}
    (OUT_DIR / "primers_exact_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved primers_exact_audit.json")


if __name__ == "__main__":
    main()
