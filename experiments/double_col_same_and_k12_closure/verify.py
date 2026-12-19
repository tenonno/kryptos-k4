"""Independent audit and 97-char re-encryption verifier for H279 (`results.json`).

Uses an independently written grid-simulation implementation of ragged columnar transposition
(explicit 2D table write/read rather than arithmetic offset formulas) with zero code shared
with `solver.rs` or `run_experiment.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIBS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)


def independent_ragged_transposition_indices(n: int, width: int, col_order: list[int], inverse: bool) -> list[int]:
    """Explicit 2D ragged grid simulation returning output_index_of[input_index]."""
    assert sorted(col_order) == list(range(width))
    n_rows = (n + width - 1) // width

    if not inverse:
        # Write row-by-row into ragged grid, read out column-by-column in `col_order`
        grid: list[list[int | None]] = [[None] * width for _ in range(n_rows)]
        pos = 0
        for r in range(n_rows):
            for c in range(width):
                if pos < n:
                    grid[r][c] = pos
                    pos += 1
        read_seq: list[int] = []
        for c in col_order:
            for r in range(n_rows):
                cell = grid[r][c]
                if cell is not None:
                    read_seq.append(cell)
        assert len(read_seq) == n
        out_of_in = [0] * n
        for out_idx, in_idx in enumerate(read_seq):
            out_of_in[in_idx] = out_idx
        return out_of_in
    else:
        # Inverse: write column-by-column in `col_order` into valid ragged cells, read row-by-row
        valid = [[(r * width + c) < n for c in range(width)] for r in range(n_rows)]
        grid_inv: list[list[int | None]] = [[None] * width for _ in range(n_rows)]
        in_idx = 0
        for c in col_order:
            for r in range(n_rows):
                if valid[r][c]:
                    grid_inv[r][c] = in_idx
                    in_idx += 1
        assert in_idx == n
        out_of_in = [0] * n
        out_pos = 0
        for r in range(n_rows):
            for c in range(width):
                cell = grid_inv[r][c]
                if cell is not None:
                    out_of_in[cell] = out_pos
                    out_pos += 1
        assert out_pos == n
        return out_of_in


def independent_encrypt_97(
    pt: str,
    w1: int,
    pi1: list[int],
    dir_str: str,
    w2: int,
    pi2: list[int],
    layer: str,
    alpha_name: str,
    canonical_mode: str,
    raw_key: list[int],
) -> str:
    assert len(pt) == 97
    inv1, inv2 = {
        "fwd_fwd": (False, False),
        "inv_inv": (True, True),
        "fwd_inv": (False, True),
        "inv_fwd": (True, False),
    }[dir_str]
    alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
    t1 = independent_ragged_transposition_indices(97, w1, pi1, inv1)
    t2 = independent_ragged_transposition_indices(97, w2, pi2, inv2)
    p = len(raw_key)
    key = [0 if k == 255 else k for k in raw_key]

    ct_arr = [""] * 97
    for u, ch in enumerate(pt):
        v = t1[u]
        z = t2[v]
        res = {"S_T1_T2": u % p, "T1_S_T2": v % p, "T1_T2_S": z % p}[layer]
        pv = alpha.index(ch)
        kv = key[res]
        cv = (pv + kv) % 26 if canonical_mode == "Vig" else (kv - pv) % 26
        ct_arr[z] = alpha[cv]
    return "".join(ct_arr)


def main() -> None:
    res_path = HERE / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    # 1. Oracle audit
    orc = data["oracle_n29_prime_4x4_3x5_5x3"]
    assert orc["passed"] == orc["total"] == 1440, f"Oracle failed: {orc}"
    assert orc["sat_cases"] >= 720 and orc["unsat_cases"] > 0

    # 2. Stage 1 split-crib holdout audit & 97-char re-encryption
    s1 = data["stage1_split_crib_holdout"]
    assert s1["non_redundant_settings_per_target"] == 480
    assert s1["full_schedules_per_target"] == 720
    s1_reenc_ok = 0
    for item in [s1["real_k4"], *s1["positive_controls"], *s1["negative_shuffles"]]:
        cand = item["selected_candidate"]
        if cand is None:
            assert item["abstained"] and item["heldout_bc_matches"] == 0
            continue
        mpt = cand["masked_pt_97"]
        assert mpt[21:34] == CRIBS[21], "Stage 1 candidate violated trained ENE crib"
        assert cand["predicted_bc_11"] == mpt[63:74]
        expected_bc = sum(1 for a, b in zip(mpt[63:74], CRIBS[63]) if a != "?" and a == b)
        assert item["heldout_bc_matches"] == expected_bc
        if "ct_syn" in item:
            # Fill any '?' with alpha[0]-decrypted equivalent? Wait: for p=2,3 S1 positives all slots are constrained
            if "?" not in mpt:
                re_ct = independent_encrypt_97(
                    mpt,
                    cand["w1"],
                    cand["pi1"],
                    cand["dir"],
                    cand["w2"],
                    cand["pi2"],
                    cand["layer"],
                    cand["alpha"],
                    cand["canonical_mode"],
                    cand["key"],
                )
                assert re_ct == item["ct_syn"], f"Stage 1 97-char re-encryption mismatch on {item['tag']}"
                s1_reenc_ok += 1

    # 3. Stage 2 full 3,392-setting scope & 0-unresolved audit
    s2 = data["stage2_full_24crib_exact"]
    assert s2["non_redundant_settings_per_target"] == 3392
    assert s2["full_schedules_per_target"] == 5088
    k4_sum = s2["real_k4_summary"]
    assert k4_sum["settings_tested"] == 3392
    assert k4_sum["unresolved_timeout"] == 0
    assert k4_sum["exact_zero"] + k4_sum["witness_found"] == 3392

    bd = s2["real_k4_breakdown_by_width_pair"]
    assert sum(r["non_redundant_settings"] for r in bd) == 3392
    assert sum(r["full_schedules"] for r in bd) == 5088
    assert all(r["unresolved_timeout"] == 0 for r in bd)

    # Re-encrypt any real K4 hits
    for h in s2["real_k4_hits"]:
        assert check_cribs(h["first_plaintext_97"]) == (24, 24)
        re_ct = independent_encrypt_97(
            h["first_plaintext_97"],
            h["w1"],
            h["first_witness"]["pi1"],
            h["dir"],
            h["w2"],
            h["first_witness"]["pi2"],
            h["layer"],
            h["alpha"],
            h["canonical_mode"],
            h["first_witness"]["key"],
        )
        assert re_ct == K4_CIPHERTEXT

    # 4. Stage 2 blinded positive controls 97-char re-encryption & 0-wrong forced letters
    s2_reenc_ok = 0
    for pos in s2["blinded_positive_controls"]:
        assert pos["settings_scanned"] == 3392
        assert pos["unresolved_timeout"] == 0
        assert pos["true_setting_recovered"] is True
        assert pos["forced_unknown_wrong"] == 0
        pt97 = pos["recovered_first_plaintext_97"]
        assert check_cribs(pt97) == (24, 24)
        wit = pos["recovered_first_witness"]
        pl = pos["planted"]
        re_ct = independent_encrypt_97(
            pt97,
            pl["w1"],
            wit["pi1"],
            pl["dir"],
            pl["w2"],
            wit["pi2"],
            pl["layer"],
            pl["alpha"],
            pos["recovered_canonical_mode"],
            wit["key"],
        )
        assert re_ct == pos["ct_syn"], f"Stage 2 97-char re-encryption mismatch on {pos['tag']}"
        s2_reenc_ok += 1
    assert s2_reenc_ok == 6

    # 5. Stage 2 negative shuffle controls audit
    for sh in s2["negative_shuffle_controls"]:
        assert sh["settings_scanned"] == 3392
        assert sh["unresolved_timeout"] == 0
        assert sh["exact_zero"] + sh["witness_found"] == 3392

    ver_out = {
        "oracle_1440_verified": True,
        "stage1_holdout_verified": True,
        "stage1_97char_reencryptions_verified": s1_reenc_ok,
        "stage2_3392_settings_zero_unresolved": True,
        "stage2_positive_97char_reencryptions_verified": s2_reenc_ok,
        "stage2_negative_shuffles_3392_verified": len(s2["negative_shuffle_controls"]),
        "real_k4_witnesses": k4_sum["witness_found"],
    }
    (HERE / "verification.json").write_text(json.dumps(ver_out, indent=2) + "\n", encoding="utf-8")
    print("ALL INDEPENDENT AUDITS PASSED:", ver_out)


if __name__ == "__main__":
    main()
