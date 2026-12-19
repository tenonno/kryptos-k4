#!/usr/bin/env python3
"""Independent audit of experiments/sculpture_tableau_alignment vs. H15, tie rules, and H21/H38 overlap.

1. Exact full-97 vs. train-only (BC-11) deduplication of sculpture_tableau_alignment (318 configs)
   against H15 Part A (28x31 right-tableau coordinate overlay: 6 tableaux x 4 symmetries x 28 dr x 31 dc x 6 modes)
   and internal cross-family / blank-rule deduplication within sculpture_tableau_alignment.
2. Strict tie-rule audit & recalibration (B = 1,999 fixed-composition K4 shuffles, denom = 2,000,
   fixed seed 0x5441424C45415531):
     - Deterministic tie-broken ENE: select winning config strictly by (BC desc, fixed deterministic ID asc)
       with ZERO peeking at ENE, plus exact plus-one tail p-value.
     - Whole-pipeline retrospective max ENE among BC ties, plus exact plus-one tail p-value.
     - Exact number of BC ties and exact histogram of ENE counts (0, 1, 2, 3, ...) among BC ties.
     - Evaluated on:
         * Primary originally predeclared zero-offset geometry (Family A, dc = 0, plus body30)
         * Family A (all 120 configs), B, C, D
         * Overall (all 318 configs)
         * Distinct-from-H15 subset (excluding exact full-97 H15 Part A duplicates)
3. Writes experiments/sculpture_tableau_alignment/independent_audit.json.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.h15_sculpture_overlay import (
    K4_COLS as H15_K4_COLS,
    K4_ROWS as H15_K4_ROWS,
    build_right_side_tableaux,
    transform_grid,
)
from experiments.sculpture_tableau_alignment.tableau_alignment_audit import (
    ALPHA_IDX,
    ALPHABETS,
    BC_IDX,
    BC_TEXT,
    ENE_IDX,
    ENE_TEXT,
    K4_CT,
    build_all_configs,
    build_predeclared_schedules,
)

MODE_MAP_H15_TO_STA = {"vigenere": "vig", "beaufort": "beau", "variant": "var"}
ALPHA_MAP_H15_TO_STA = {"STD": "STD", "KRYPTOS": "KRY"}
SHUFFLE_SEED = 0x5441424C45415531
B_SHUFFLES = 1999


def canonical_effective_key97(k_int: list[int], alpha: str, mode: str) -> tuple[tuple[int, ...], str, str]:
    return (tuple(k_int), alpha, mode)


def canonical_train_key11(k_int: list[int], alpha: str, mode: str) -> tuple[tuple[int, ...], str, str]:
    return (tuple(k_int[p] for p in BC_IDX), alpha, mode)


def build_h15_part_a_index() -> tuple[dict, dict, dict]:
    """Index all H15 Part A effective full-97 and train-11 key vectors with (alpha, mode)."""
    tableaux = build_right_side_tableaux()
    symmetries = ("identity", "flip_h", "flip_v", "rot_180")

    full97_map: dict[tuple[tuple[int, ...], str, str], str] = {}
    train11_map: dict[tuple[tuple[int, ...], str, str], str] = {}
    raw_count = 0

    for tname, base_grid in tableaux.items():
        for sym in symmetries:
            grid = transform_grid(base_grid, sym)
            for dr in range(28):
                r_idx = [(int(r) + dr) % 28 for r in H15_K4_ROWS]
                for dc in range(31):
                    c_idx = [(int(c) + dc) % 31 for c in H15_K4_COLS]
                    ks = [grid[r][c] for r, c in zip(r_idx, c_idx)]
                    desc = f"{tname}/{sym}/dr={dr},dc={dc}"
                    for aname in ("STD", "KRY"):
                        idx = ALPHA_IDX[aname]
                        k_int = [idx[ch] for ch in ks]
                        k_bc = tuple(k_int[p] for p in BC_IDX)
                        k_full = tuple(k_int)
                        for mode in ("vig", "beau", "var"):
                            raw_count += 1
                            fkey = (k_full, aname, mode)
                            tkey = (k_bc, aname, mode)
                            if fkey not in full97_map:
                                full97_map[fkey] = f"{desc}|{aname}|{mode}"
                            if tkey not in train11_map:
                                train11_map[tkey] = f"{desc}|{aname}|{mode}"

    stats = {
        "h15_part_a_raw_configs": raw_count,
        "h15_part_a_unique_full97_vectors": len(full97_map),
        "h15_part_a_unique_train11_vectors": len(train11_map),
    }
    return full97_map, train11_map, stats


def audit_overlap(configs: list[dict], h15_full97: dict, h15_train11: dict) -> dict:
    """Compare all 318 sculpture_tableau_alignment configs against H15 Part A and internally."""
    # Internal deduplication across ALL 318 configs by effective full-97 key vector
    internal_seen: dict[tuple, str] = {}
    internal_dups: list[dict] = []
    for cfg in configs:
        fkey = canonical_effective_key97(cfg["k_int"], cfg["alpha"], cfg["mode"])
        if fkey in internal_seen:
            internal_dups.append({"duplicate": cfg["id"], "canonical": internal_seen[fkey]})
        else:
            internal_seen[fkey] = cfg["id"]

    # Overlap with H15 Part A
    exact_full97_matches: list[dict] = []
    train11_only_matches: list[dict] = []
    distinct_from_h15: list[str] = []
    by_family = {f: {"total": 0, "exact_full97_h15": 0, "train11_only_h15": 0, "distinct_from_h15": 0} for f in ("A", "B", "C", "D")}

    for cfg in configs:
        fam = cfg["family"]
        by_family[fam]["total"] += 1
        fkey = canonical_effective_key97(cfg["k_int"], cfg["alpha"], cfg["mode"])
        tkey = canonical_train_key11(cfg["k_int"], cfg["alpha"], cfg["mode"])
        if fkey in h15_full97:
            by_family[fam]["exact_full97_h15"] += 1
            exact_full97_matches.append({"sta_id": cfg["id"], "family": fam, "h15_match": h15_full97[fkey]})
        elif tkey in h15_train11:
            by_family[fam]["train11_only_h15"] += 1
            train11_only_matches.append({"sta_id": cfg["id"], "family": fam, "h15_train11_match": h15_train11[tkey]})
            distinct_from_h15.append(cfg["id"])
        else:
            by_family[fam]["distinct_from_h15"] += 1
            distinct_from_h15.append(cfg["id"])

    # Also check unique full-97 vectors in STA vs H15
    unique_sta_keys = set(internal_seen.keys())
    unique_in_h15 = sum(1 for k in unique_sta_keys if k in h15_full97)

    return {
        "sta_total_configs": len(configs),
        "sta_unique_effective_full97_configs": len(internal_seen),
        "sta_internal_full97_duplicates_count": len(internal_dups),
        "sta_internal_full97_duplicates_sample": internal_dups[:25],
        "h15_exact_full97_overlap_count": len(exact_full97_matches),
        "h15_exact_full97_overlap_unique_vectors": unique_in_h15,
        "h15_train11_only_overlap_count": len(train11_only_matches),
        "h15_distinct_full97_count": len(distinct_from_h15),
        "by_family": by_family,
        "exact_full97_matches": exact_full97_matches,
        "train11_only_matches": train11_only_matches,
        "distinct_from_h15_ids": distinct_from_h15,
    }


def score_subset(ct_ints_by_alpha: dict[str, list[int]],
                 ene_target_by_alpha: dict[str, list[int]],
                 bc_target_by_alpha: dict[str, list[int]],
                 subset: list[dict]) -> dict:
    """Evaluate a pre-ordered subset of configs using:
      1. Strict deterministic tie-broken ENE: winner = first config by (BC desc, fixed deterministic ID asc)
      2. Whole-pipeline retrospective max ENE among all BC ties
      3. Number of BC ties and exact ENE histogram among BC ties
    """
    best_bc = -1
    ties: list[tuple[str, int, int]] = []  # (id, bc, ene)

    for cfg in subset:
        a = cfg["alpha"]
        m = cfg["mode"]
        ct_i = ct_ints_by_alpha[a]
        k_i = cfg["k_int"]
        bc_t = bc_target_by_alpha[a]
        ene_t = ene_target_by_alpha[a]

        bc_hits = 0
        if m == "vig":
            for pos, targ in zip(BC_IDX, bc_t):
                if (ct_i[pos] - k_i[pos]) % 26 == targ:
                    bc_hits += 1
        elif m == "beau":
            for pos, targ in zip(BC_IDX, bc_t):
                if (k_i[pos] - ct_i[pos]) % 26 == targ:
                    bc_hits += 1
        else:
            for pos, targ in zip(BC_IDX, bc_t):
                if (ct_i[pos] + k_i[pos]) % 26 == targ:
                    bc_hits += 1

        if bc_hits < best_bc:
            continue

        ene_hits = 0
        if m == "vig":
            for pos, targ in zip(ENE_IDX, ene_t):
                if (ct_i[pos] - k_i[pos]) % 26 == targ:
                    ene_hits += 1
        elif m == "beau":
            for pos, targ in zip(ENE_IDX, ene_t):
                if (k_i[pos] - ct_i[pos]) % 26 == targ:
                    ene_hits += 1
        else:
            for pos, targ in zip(ENE_IDX, ene_t):
                if (ct_i[pos] + k_i[pos]) % 26 == targ:
                    ene_hits += 1

        if bc_hits > best_bc:
            best_bc = bc_hits
            ties = [(cfg["id"], bc_hits, ene_hits)]
        else:
            ties.append((cfg["id"], bc_hits, ene_hits))

    # Subset is pre-sorted by fixed deterministic config ID ascending!
    det_winner_id, _, det_ene = ties[0]
    retro_max_ene = max(x[2] for x in ties)
    ene_hist = Counter(x[2] for x in ties)
    return {
        "best_bc": best_bc,
        "num_bc_ties": len(ties),
        "det_winner_id": det_winner_id,
        "det_tiebroken_ene": det_ene,
        "retrospective_max_ene_among_bc_ties": retro_max_ene,
        "bc_ties_ene_counts": {str(k): ene_hist.get(k, 0) for k in range(0, max(3, retro_max_ene) + 1)},
        "ties_detail": [{"id": tid, "bc": b, "ene": e} for tid, b, e in ties],
    }


def run_tie_rule_calibration(configs: list[dict], distinct_ids: set[str]) -> dict:
    # Sort every subset deterministically by fixed config ID BEFORE scoring
    sorted_all = sorted(configs, key=lambda c: c["id"])

    # Primary originally predeclared zero-offset geometry:
    # Family A with dc=0 (fold_seam / slide_mirror x 3 blank rules + body30 = 8 schedules x 6 modes = 48 configs)
    primary_dc0 = [
        c for c in sorted_all
        if c["family"] == "A" and ("_dc+0_" in c["schedule"] or c["schedule"].endswith("_body30"))
    ]
    # Strict dc=0 without body30 (6 schedules x 6 modes = 36 configs)
    primary_dc0_31col = [
        c for c in sorted_all
        if c["family"] == "A" and "_dc+0_" in c["schedule"]
    ]
    distinct_all = [c for c in sorted_all if c["id"] in distinct_ids]

    subsets = {
        "primary_dc0_incl_body30": primary_dc0,
        "primary_dc0_31col_only": primary_dc0_31col,
        "family_A_all": [c for c in sorted_all if c["family"] == "A"],
        "family_B_all": [c for c in sorted_all if c["family"] == "B"],
        "family_C_all": [c for c in sorted_all if c["family"] == "C"],
        "family_D_all": [c for c in sorted_all if c["family"] == "D"],
        "overall_all_318": sorted_all,
        "overall_distinct_from_h15": distinct_all,
    }

    ene_target_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in ENE_TEXT] for a in ("STD", "KRY")}
    bc_target_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in BC_TEXT] for a in ("STD", "KRY")}
    real_ct_ints = {a: [ALPHA_IDX[a][ch] for ch in K4_CT] for a in ("STD", "KRY")}

    real_res = {
        sname: score_subset(real_ct_ints, ene_target_by_alpha, bc_target_by_alpha, sub)
        for sname, sub in subsets.items()
    }

    # Pre-generate B_SHUFFLES fixed-composition shuffles with fixed seed
    rng = random.Random(SHUFFLE_SEED)
    ge_bc = {s: 0 for s in subsets}
    ge_det_ene = {s: 0 for s in subsets}
    ge_retro_max_ene = {s: 0 for s in subsets}
    ge_lex_bc_det_ene = {s: 0 for s in subsets}
    ge_lex_bc_retro_ene = {s: 0 for s in subsets}

    for _ in range(B_SHUFFLES):
        chars = list(K4_CT)
        rng.shuffle(chars)
        shuf_ct = "".join(chars)
        shuf_ints = {a: [ALPHA_IDX[a][ch] for ch in shuf_ct] for a in ("STD", "KRY")}
        for sname, sub in subsets.items():
            sr = score_subset(shuf_ints, ene_target_by_alpha, bc_target_by_alpha, sub)
            rr = real_res[sname]
            if sr["best_bc"] >= rr["best_bc"]:
                ge_bc[sname] += 1
            if sr["det_tiebroken_ene"] >= rr["det_tiebroken_ene"]:
                ge_det_ene[sname] += 1
            if sr["retrospective_max_ene_among_bc_ties"] >= rr["retrospective_max_ene_among_bc_ties"]:
                ge_retro_max_ene[sname] += 1
            if (sr["best_bc"], sr["det_tiebroken_ene"]) >= (rr["best_bc"], rr["det_tiebroken_ene"]):
                ge_lex_bc_det_ene[sname] += 1
            if (sr["best_bc"], sr["retrospective_max_ene_among_bc_ties"]) >= (
                rr["best_bc"],
                rr["retrospective_max_ene_among_bc_ties"],
            ):
                ge_lex_bc_retro_ene[sname] += 1

    denom = B_SHUFFLES + 1
    out = {}
    for sname, sub in subsets.items():
        rr = real_res[sname]
        out[sname] = {
            "num_configs": len(sub),
            "best_bc": rr["best_bc"],
            "num_bc_ties": rr["num_bc_ties"],
            "bc_ties_ene_counts": rr["bc_ties_ene_counts"],
            "det_winner_id": rr["det_winner_id"],
            "det_tiebroken_ene": rr["det_tiebroken_ene"],
            "retrospective_max_ene_among_bc_ties": rr["retrospective_max_ene_among_bc_ties"],
            "p_plus_one_best_bc": round((ge_bc[sname] + 1) / denom, 6),
            "p_plus_one_det_tiebroken_ene": round((ge_det_ene[sname] + 1) / denom, 6),
            "p_plus_one_retrospective_max_ene": round((ge_retro_max_ene[sname] + 1) / denom, 6),
            "p_plus_one_lex_bc_det_ene": round((ge_lex_bc_det_ene[sname] + 1) / denom, 6),
            "p_plus_one_lex_bc_retro_max_ene": round((ge_lex_bc_retro_ene[sname] + 1) / denom, 6),
            "ties_detail": rr["ties_detail"],
        }
    return {
        "b_shuffles": B_SHUFFLES,
        "denominator": denom,
        "seed_hex": hex(SHUFFLE_SEED),
        "tie_break_rule": "strictly (BC desc, fixed deterministic config ID asc); retrospective_max_ene reported separately",
        "scopes": out,
    }


def main() -> None:
    t0 = time.time()
    schedules = build_predeclared_schedules()
    configs = build_all_configs(schedules)

    h15_full97, h15_train11, h15_stats = build_h15_part_a_index()
    overlap = audit_overlap(configs, h15_full97, h15_train11)
    distinct_ids = set(overlap["distinct_from_h15_ids"])
    tie_cal = run_tie_rule_calibration(configs, distinct_ids)

    payload = {
        "audit_wall_secs": round(time.time() - t0, 3),
        "h15_part_a_stats": h15_stats,
        "overlap_audit": overlap,
        "tie_rule_recalibration": tie_cal,
    }
    out_path = EXP_DIR / "independent_audit.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"[audit] Done in {payload['audit_wall_secs']:.2f}s -> {out_path}")
    print(f"H15 Part A: {h15_stats}")
    print(
        f"STA total={overlap['sta_total_configs']}, unique_full97={overlap['sta_unique_effective_full97_configs']}, "
        f"internal_dups={overlap['sta_internal_full97_duplicates_count']}"
    )
    print(
        f"Overlap vs H15 Part A: exact_full97={overlap['h15_exact_full97_overlap_count']} "
        f"(unique={overlap['h15_exact_full97_overlap_unique_vectors']}), "
        f"train11_only={overlap['h15_train11_only_overlap_count']}, "
        f"distinct_full97={overlap['h15_distinct_full97_count']}"
    )
    print("By family:", overlap["by_family"])
    print("\n=== TIE-RULE RECALIBRATION (B=1999, denom=2000) ===")
    for sname, r in tie_cal["scopes"].items():
        print(
            f"  {sname:28s} | n={r['num_configs']:3d} | BC={r['best_bc']}/11 | ties={r['num_bc_ties']:2d} | "
            f"ENE_counts={r['bc_ties_ene_counts']} | det_ENE={r['det_tiebroken_ene']} (p={r['p_plus_one_det_tiebroken_ene']:.4f}) | "
            f"retro_max_ENE={r['retrospective_max_ene_among_bc_ties']} (p={r['p_plus_one_retrospective_max_ene']:.4f})"
        )


if __name__ == "__main__":
    main()
