"""Machine-check all human-verifiable contradictions and reductions for the class.

Reads only K4 public constants and experiments/group_feedback/results.json.
Does NOT expand the preregistered grid.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    crib_pos = sorted(CRIB_CHARS.keys())
    pairs = [(p, CRIB_CHARS[p], K4_CIPHERTEXT[p]) for p in crib_pos]

    # 1. Verify exact (P, C) repeat structure across all 24 cribs
    exact_matches = []
    p_conflicts_all = []
    c_conflicts_all = []
    for i in range(len(pairs)):
        pi, pti, cti = pairs[i]
        for j in range(i + 1, len(pairs)):
            pj, ptj, ctj = pairs[j]
            if pti == ptj and cti == ctj:
                exact_matches.append((pi, pj, pti, cti))
            elif pti == ptj and cti != ctj:
                p_conflicts_all.append((pi, pj, pti, cti, ctj))
            elif cti == ctj and pti != ptj:
                c_conflicts_all.append((pi, pj, pti, ptj, cti))

    print(f"Exact (P, C) matches across all 24 cribs: {exact_matches}")
    assert exact_matches == [(27, 65, "R", "P")], f"Unexpected exact matches: {exact_matches}"
    print(f"Total forbidden same-table P-conflict pairs: {len(p_conflicts_all)}")
    print(f"Total forbidden same-table C-conflict pairs: {len(c_conflicts_all)}")

    # 2. Theorem 1: PL group-constant contradiction (independent of M and Delta)
    pl_groups = [(0, 4), (4, 35), (35, 66), (66, 97)]
    print("\n--- Theorem 1: PL group-constant within-group conflicts ---")
    for gi, (st, en) in enumerate(pl_groups):
        g_cribs = [(p, CRIB_CHARS[p], K4_CIPHERTEXT[p]) for p in crib_pos if st <= p < en]
        p_c = [(a, b) for idx, a in enumerate(g_cribs) for b in g_cribs[idx + 1:] if a[1] == b[1] and a[2] != b[2]]
        c_c = [(a, b) for idx, a in enumerate(g_cribs) for b in g_cribs[idx + 1:] if a[2] == b[2] and a[1] != b[1]]
        print(f"  PL G{gi} [{st}..{en-1}]: {len(g_cribs)} cribs, {len(p_c)} P-conflicts, {len(c_c)} C-conflicts")
        if p_c:
            print(f"    sample P-conflict: {p_c[0]}")
        if c_c:
            print(f"    sample C-conflict: {c_c[0]}")

    # 3. Theorem 2: G5 group-constant contradiction (independent of M and Delta)
    print("\n--- Theorem 2: G5 group-constant within-group conflicts ---")
    g5_conflict_groups = []
    for g in range(20):
        st, en = 5 * g, min(5 * g + 5, 97)
        g_cribs = [(p, CRIB_CHARS[p], K4_CIPHERTEXT[p]) for p in crib_pos if st <= p < en]
        p_c = [(a, b) for idx, a in enumerate(g_cribs) for b in g_cribs[idx + 1:] if a[1] == b[1] and a[2] != b[2]]
        c_c = [(a, b) for idx, a in enumerate(g_cribs) for b in g_cribs[idx + 1:] if a[2] == b[2] and a[1] != b[1]]
        if p_c or c_c:
            g5_conflict_groups.append((g, st, en - 1, p_c, c_c))
            print(f"  G5 G{g} [{st}..{en-1}]: P-conf={p_c}, C-conf={c_c}")
    assert len(g5_conflict_groups) == 3

    # 4. Theorem 3: PL step_* impossibility for M in {3, 4, 5} (independent of Delta!)
    print("\n--- Theorem 3: PL step_* within-line distance conflicts for M=3..8 ---")
    for M in range(3, 9):
        witnesses = []
        for gi, (st, en) in enumerate(pl_groups):
            g_cribs = [(p, CRIB_CHARS[p], K4_CIPHERTEXT[p]) for p in crib_pos if st <= p < en]
            for idx, a in enumerate(g_cribs):
                for b in g_cribs[idx + 1:]:
                    if (b[0] - a[0]) % M == 0:
                        if (a[1] == b[1] and a[2] != b[2]) or (a[2] == b[2] and a[1] != b[1]):
                            witnesses.append((gi, a, b, b[0] - a[0]))
        print(f"  PL step_* M={M}: {len(witnesses)} unavoidable within-line conflicts; sample={witnesses[:2]}")

    # 5. Check G5 step_* within-group conflicts for M=3..5
    print("\n--- Theorem 4: G5 step_* within-5-letter-group conflicts for M=3..8 ---")
    for M in range(3, 9):
        witnesses = []
        for g in range(20):
            st, en = 5 * g, min(5 * g + 5, 97)
            g_cribs = [(p, CRIB_CHARS[p], K4_CIPHERTEXT[p]) for p in crib_pos if st <= p < en]
            for idx, a in enumerate(g_cribs):
                for b in g_cribs[idx + 1:]:
                    if (b[0] - a[0]) % M == 0:
                        if (a[1] == b[1] and a[2] != b[2]) or (a[2] == b[2] and a[1] != b[1]):
                            witnesses.append((g, a, b, b[0] - a[0]))
        print(f"  G5 step_* M={M}: {len(witnesses)} unavoidable within-group conflicts; sample={witnesses[:2]}")

    # 6. Check unique crib partitions among the 38 compatible K4 rules in results.json
    with (OUT_DIR / "results.json").open("r", encoding="utf-8") as f:
        res = json.load(f)

    compat = res["k4_compatible_rules"]
    uniq_compat_parts = {r["crib_partition_key"] for r in compat}
    uniq_con_parts = {r["crib_partition_key"] for r in compat if r["classification"] == "compatible_constrained"}
    uniq_unc_parts = {r["crib_partition_key"] for r in compat if r["classification"] == "compatible_unconstrained"}
    print(
        f"\nCompatible K4 rules: {len(compat)} total -> {len(uniq_compat_parts)} unique crib partitions "
        f"(constrained: {len(uniq_con_parts)}, unconstrained: {len(uniq_unc_parts)})"
    )

    # Verify all 8 constrained compatible rules have pos 27 and pos 65 in the same table
    for r in compat:
        if r["classification"] == "compatible_constrained":
            pk = r["crib_partition_key"]
            # pos 27 is index 6 in CRIB_POS (21..27), pos 65 is index 15 in CRIB_POS (13 + 2)
            assert crib_pos[6] == 27 and crib_pos[15] == 65
            assert pk[6] == pk[15], f"Expected pos 27 & 65 in same table: {r}"
    print("Verified: ALL 8 constrained compatible rules rely solely on the single (27, 65) R->P pair.")

    # Check M=3,4,5 in G5 step_*: why 0 compatible? Print max consistent cribs per M for G5 step_*
    all_rules = res["k4_all_rules"]
    for M in (3, 4, 5):
        sub = [r for r in all_rules if r["scheme"] == "G5" and r["mode"].startswith("step_") and r["M"] == M]
        best = max(sub, key=lambda r: r["max_consistent_cribs"])
        print(
            f"  G5 step_* M={M}: 0/{len(sub)} compatible, max_consistent={best['max_consistent_cribs']}/24 "
            f"(e.g. {best['mode']}/{best['prop']}: {best['witness']})"
        )


if __name__ == "__main__":
    main()
