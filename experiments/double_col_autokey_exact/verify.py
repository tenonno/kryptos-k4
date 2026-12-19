"""Independent audit and 97-char re-encryption verifier for H280 (`results.json`).

Uses an explicit 2D ragged-grid simulation of double columnar transposition and independent
scalar PT/CT-Autokey routines across Vig/Beau/Var and S_T1_T2 / T1_S_T2 / T1_T2_S, sharing
zero code with `solver.rs` or `run_experiment.py`.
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


def independent_2d_stage_map(n: int, width: int, col_order: list[int], inverse: bool) -> list[int]:
    assert sorted(col_order) == list(range(width))
    n_rows = (n + width - 1) // width

    if not inverse:
        grid: list[list[int | None]] = [[None] * width for _ in range(n_rows)]
        pos = 0
        for r in range(n_rows):
            for c in range(width):
                if pos < n:
                    grid[r][c] = pos
                    pos += 1
        seq: list[int] = []
        for c in col_order:
            for r in range(n_rows):
                if grid[r][c] is not None:
                    seq.append(grid[r][c])  # type: ignore[arg-type]
        assert len(seq) == n
        out_of_in = [0] * n
        for out_idx, in_idx in enumerate(seq):
            out_of_in[in_idx] = out_idx
        return out_of_in
    else:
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
                if grid_inv[r][c] is not None:
                    out_of_in[grid_inv[r][c]] = out_pos  # type: ignore[index]
                    out_pos += 1
        assert out_pos == n
        return out_of_in


def independent_autokey_stream(
    x_vals: list[int],
    raw_primer: list[int],
    autokey_kind: str,
    mode_name: str,
) -> list[int]:
    n = len(x_vals)
    l_len = len(raw_primer)
    primer = [0 if k == 255 else k for k in raw_primer]
    is_ct = autokey_kind == "CT"
    y_vals = [0] * n
    for i in range(n):
        s = primer[i] if i < l_len else (y_vals[i - l_len] if is_ct else x_vals[i - l_len])
        xv = x_vals[i]
        if mode_name == "Vig":
            yv = (xv + s) % 26
        elif mode_name == "Beau":
            yv = (s - xv) % 26
        elif mode_name == "Var":
            yv = (xv - s) % 26
        else:
            raise ValueError(f"bad mode: {mode_name}")
        y_vals[i] = yv
    return y_vals


def independent_encrypt_double_autokey_97(
    pt: str,
    w1: int,
    pi1: list[int],
    dir_str: str,
    w2: int,
    pi2: list[int],
    layer: str,
    autokey_kind: str,
    alpha_name: str,
    mode_name: str,
    raw_primer: list[int],
) -> str:
    assert len(pt) == 97
    inv1, inv2 = {
        "fwd_fwd": (False, False),
        "inv_inv": (True, True),
        "fwd_inv": (False, True),
        "inv_fwd": (True, False),
    }[dir_str]
    alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
    t1 = independent_2d_stage_map(97, w1, pi1, inv1)
    t2 = independent_2d_stage_map(97, w2, pi2, inv2)
    pt_vals = [alpha.index(ch) for ch in pt]

    if layer == "S_T1_T2":
        y_vals = independent_autokey_stream(pt_vals, raw_primer, autokey_kind, mode_name)
        ct_vals = [0] * 97
        for u in range(97):
            ct_vals[t2[t1[u]]] = y_vals[u]
    elif layer == "T1_S_T2":
        x_mid = [0] * 97
        for u in range(97):
            x_mid[t1[u]] = pt_vals[u]
        y_vals = independent_autokey_stream(x_mid, raw_primer, autokey_kind, mode_name)
        ct_vals = [0] * 97
        for v in range(97):
            ct_vals[t2[v]] = y_vals[v]
    elif layer == "T1_T2_S":
        x_out = [0] * 97
        for u in range(97):
            x_out[t2[t1[u]]] = pt_vals[u]
        ct_vals = independent_autokey_stream(x_out, raw_primer, autokey_kind, mode_name)
    else:
        raise ValueError(f"bad layer: {layer}")

    return "".join(alpha[c] for c in ct_vals)


def main() -> None:
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))

    # 1. M=5, N=19 full brute-force oracle check
    orc = data["oracle_m5_n19_3x3_3x4_4x3"]
    assert orc["passed"] == orc["total"] == 1728, f"Oracle failed: {orc}"
    assert orc["sat_cases"] >= 864 and orc["unsat_cases"] > 0

    # 2. Stage 1 split-crib holdout audit
    s1 = data["stage1_split_crib_holdout"]
    assert s1["settings_per_target"] == 1152
    s1_reenc_ok = 0
    for item in [s1["real_k4"], *s1["positive_controls"], *s1["negative_shuffles"]]:
        cand = item["selected_candidate"]
        if cand is None:
            assert item["abstained"] and item["heldout_bc_matches"] == 0
            continue
        mpt = cand["masked_pt_97"]
        fpt = cand["filled_pt_97"]
        assert mpt[21:34] == CRIBS[21] and fpt[21:34] == CRIBS[21]
        assert cand["predicted_bc_11"] == mpt[63:74]
        exp_bc = sum(1 for a, b in zip(mpt[63:74], CRIBS[63]) if a != "?" and a == b)
        assert item["heldout_bc_matches"] == exp_bc
        if "ct_syn" in item:
            re_ct = independent_encrypt_double_autokey_97(
                fpt,
                cand["w1"],
                cand["pi1"],
                cand["dir"],
                cand["w2"],
                cand["pi2"],
                cand["layer"],
                cand["autokey"],
                cand["alpha"],
                cand["mode"],
                cand["primer"],
            )
            assert re_ct == item["ct_syn"], f"Stage 1 97-char re-encryption failed on {item['tag']}"
            s1_reenc_ok += 1

    # 3. Stage 2 full-scope audit
    s2 = data["stage2_full_24crib_exact"]
    n_expected = s2["settings_per_target"]
    k4_sum = s2["real_k4_summary"]
    assert k4_sum["settings_tested"] == n_expected
    assert k4_sum["unresolved_timeout"] == 0
    assert k4_sum["exact_zero"] + k4_sum["witness_found"] == n_expected

    bd = s2["real_k4_breakdown_by_width_pair"]
    assert sum(r["settings"] for r in bd) == n_expected
    assert all(r["unresolved_timeout"] == 0 for r in bd)

    for h in s2["real_k4_hits"]:
        assert check_cribs(h["first_plaintext_97"]) == (24, 24)
        re_ct = independent_encrypt_double_autokey_97(
            h["first_plaintext_97"],
            h["w1"],
            h["first_witness"]["pi1"],
            h["dir"],
            h["w2"],
            h["first_witness"]["pi2"],
            h["layer"],
            h["autokey"],
            h["alpha"],
            h["mode"],
            h["first_witness"]["primer"],
        )
        assert re_ct == K4_CIPHERTEXT

    s2_reenc_ok = 0
    for pos in s2["blinded_positive_controls"]:
        assert pos["settings_scanned"] == n_expected
        assert pos["unresolved_timeout"] == 0
        assert pos["true_setting_recovered"] is True
        assert pos["forced_unknown_wrong"] == 0
        pt97 = pos["recovered_first_plaintext_97"]
        assert check_cribs(pt97) == (24, 24)
        wit = pos["recovered_first_witness"]
        pl = pos["planted"]
        re_ct = independent_encrypt_double_autokey_97(
            pt97,
            pl["w1"],
            wit["pi1"],
            pl["dir"],
            pl["w2"],
            wit["pi2"],
            pl["layer"],
            pl["autokey"],
            pl["alpha"],
            pl["mode"],
            wit["primer"],
        )
        assert re_ct == pos["ct_syn"], f"Stage 2 97-char re-encryption failed on {pos['tag']}"
        s2_reenc_ok += 1
    assert s2_reenc_ok == len(s2["blinded_positive_controls"])

    for sh in s2["negative_shuffle_controls"]:
        assert sh["settings_scanned"] == n_expected
        assert sh["unresolved_timeout"] == 0
        assert sh["exact_zero"] + sh["witness_found"] == n_expected

    ver_out = {
        "oracle_1728_verified": True,
        "stage1_holdout_verified": True,
        "stage1_97char_reencryptions_verified": s1_reenc_ok,
        "stage2_settings_per_target": n_expected,
        "stage2_zero_unresolved": True,
        "stage2_positive_97char_reencryptions_verified": s2_reenc_ok,
        "stage2_negative_shuffles_verified": len(s2["negative_shuffle_controls"]),
        "real_k4_witnesses": k4_sum["witness_found"],
    }
    (HERE / "verification.json").write_text(json.dumps(ver_out, indent=2) + "\n", encoding="utf-8")
    print("ALL H280 INDEPENDENT AUDITS PASSED:", ver_out)


if __name__ == "__main__":
    main()
