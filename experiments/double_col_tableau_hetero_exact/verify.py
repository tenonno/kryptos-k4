"""Independent audit and 97-char 2D-grid re-encryption verifier for H282 (`results.json`).

Simulates double ragged columnar transposition explicitly on 2D character/index grids and
independently implements both Part A heterogeneous periodic Quagmire I/II and Part B
heterogeneous cross-alphabet PT/CT-Autokey, sharing zero code with the Rust solvers or
`run_experiment.py`.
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


def parse_dir(dir_str: str) -> tuple[bool, bool]:
    return {
        "fwd_fwd": (False, False),
        "inv_inv": (True, True),
        "fwd_inv": (False, True),
        "inv_fwd": (True, False),
    }[dir_str]


def independent_encrypt_part_a_97(
    pt: str,
    w1: int,
    pi1: list[int],
    dir_str: str,
    w2: int,
    pi2: list[int],
    layer: str,
    pair_idx: int,
    mode: int,
    raw_key: list[int],
) -> str:
    assert len(pt) == 97
    inv1, inv2 = parse_dir(dir_str)
    t1 = independent_2d_stage_map(97, w1, pi1, inv1)
    t2 = independent_2d_stage_map(97, w2, pi2, inv2)
    ap = STD_ALPHABET if pair_idx == 0 else KRYPTOS_ALPHABET
    ac = KRYPTOS_ALPHABET if pair_idx == 0 else STD_ALPHABET
    key = [0 if k == 255 else k for k in raw_key]
    p = len(key)
    ct = [""] * 97
    for u, ch in enumerate(pt):
        v = t1[u]
        z = t2[v]
        res = u % p if layer == "S_T1_T2" else (v % p if layer == "T1_S_T2" else z % p)
        rp = ap.index(ch)
        rc = (rp + key[res]) % 26 if mode == 0 else (key[res] - rp) % 26
        ct[z] = ac[rc]
    return "".join(ct)


def independent_autokey_stream(x_str: str, raw_primer: list[int], law_id: int) -> str:
    pair_idx = (law_id >> 4) & 1
    is_ct = bool((law_id >> 3) & 1)
    ak_idx = (law_id >> 2) & 1
    sp = 1 if ((law_id >> 1) & 1) == 0 else -1
    sk = 1 if (law_id & 1) == 0 else -1
    ap = STD_ALPHABET if pair_idx == 0 else KRYPTOS_ALPHABET
    ac = KRYPTOS_ALPHABET if pair_idx == 0 else STD_ALPHABET
    ak = STD_ALPHABET if ak_idx == 0 else KRYPTOS_ALPHABET
    primer = [0 if k == 255 else k for k in raw_primer]
    l_len = len(primer)
    y_out: list[str] = []
    for i, x_ch in enumerate(x_str):
        rp = ap.index(x_ch)
        if i < l_len:
            rc = (sp * rp + primer[i]) % 26
        else:
            f_ch = y_out[i - l_len] if is_ct else x_str[i - l_len]
            rc = (sp * rp + sk * ak.index(f_ch)) % 26
        y_out.append(ac[rc])
    return "".join(y_out)


def independent_encrypt_part_b_97(
    pt: str,
    w1: int,
    pi1: list[int],
    dir_str: str,
    w2: int,
    pi2: list[int],
    layer: str,
    law_id: int,
    raw_primer: list[int],
) -> str:
    assert len(pt) == 97
    inv1, inv2 = parse_dir(dir_str)
    t1 = independent_2d_stage_map(97, w1, pi1, inv1)
    t2 = independent_2d_stage_map(97, w2, pi2, inv2)
    if layer == "S_T1_T2":
        y_str = independent_autokey_stream(pt, raw_primer, law_id)
        ct = [""] * 97
        for u in range(97):
            ct[t2[t1[u]]] = y_str[u]
        return "".join(ct)
    elif layer == "T1_S_T2":
        x_arr = [""] * 97
        for u in range(97):
            x_arr[t1[u]] = pt[u]
        y_str = independent_autokey_stream("".join(x_arr), raw_primer, law_id)
        ct = [""] * 97
        for v in range(97):
            ct[t2[v]] = y_str[v]
        return "".join(ct)
    elif layer == "T1_T2_S":
        x_arr = [""] * 97
        for u in range(97):
            x_arr[t2[t1[u]]] = pt[u]
        return independent_autokey_stream("".join(x_arr), raw_primer, law_id)
    else:
        raise ValueError(layer)


def main() -> None:
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))

    # 1. Oracles check (1,440 Part A + 4,608 Part B = 6,048 total)
    orcs = data["oracles"]
    assert orcs["part_a_n29_hetero_periodic"]["passed"] == orcs["part_a_n29_hetero_periodic"]["total"] == 1440
    assert orcs["part_b_m5_n19_hetero_autokey"]["passed"] == orcs["part_b_m5_n19_hetero_autokey"]["total"] == 4608
    assert orcs["combined_oracle_passed"] == orcs["combined_oracle_total"] == 6048

    # 2. Stage 1 holdout audit
    s1 = data["stage1_split_crib_holdout"]
    assert s1["settings_per_target"] == 3552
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
        assert item["heldout_bc_matches"] == sum(
            1 for a, b in zip(mpt[63:74], CRIBS[63]) if a != "?" and a == b
        )
        if "ct_syn" in item:
            if cand["part"] == "PartA_Periodic":
                re_ct = independent_encrypt_part_a_97(
                    fpt, cand["w1"], cand["pi1"], cand["dir"], cand["w2"], cand["pi2"],
                    cand["layer"], cand["pair_idx"], cand["mode"], cand["key"],
                )
            else:
                re_ct = independent_encrypt_part_b_97(
                    fpt, cand["w1"], cand["pi1"], cand["dir"], cand["w2"], cand["pi2"],
                    cand["layer"], cand["law_id"], cand["primer"],
                )
            assert re_ct == item["ct_syn"], f"Stage 1 97-char re-encryption mismatch on {item['tag']}"
            s1_reenc_ok += 1

    # 3. Stage 2 full 25,296-setting audit
    s2 = data["stage2_full_24crib_exact"]
    assert s2["settings_per_target"] == 25296
    k4_sum = s2["real_k4_summary"]
    assert k4_sum["settings_tested"] == 25296
    assert k4_sum["unresolved_timeout"] == 0
    assert k4_sum["total_exact_zero"] + k4_sum["witness_found"] == 25296
    assert sum(r["settings"] for r in s2["real_k4_part_a_breakdown"]) == 6864
    assert sum(r["settings"] for r in s2["real_k4_part_b_breakdown"]) == 18432

    for h in s2["real_k4_hits"]:
        assert check_cribs(h["first_plaintext_97"]) == (24, 24)
        wit = h["first_witness"]
        if h["part"] == "PartA_Periodic":
            re_ct = independent_encrypt_part_a_97(
                h["first_plaintext_97"], h["w1"], wit["pi1"], h["dir"], h["w2"], wit["pi2"],
                h["layer"], h["pair_idx"], h["mode"], wit["key"],
            )
        else:
            re_ct = independent_encrypt_part_b_97(
                h["first_plaintext_97"], h["w1"], wit["pi1"], h["dir"], h["w2"], wit["pi2"],
                h["layer"], h["law_id"], wit["primer"],
            )
        assert re_ct == K4_CIPHERTEXT

    s2_reenc_ok = 0
    for pos in s2["blinded_positive_controls"]:
        assert pos["settings_scanned"] == 25296
        assert pos["unresolved_timeout"] == 0
        assert pos["true_setting_recovered"] is True
        assert pos["forced_unknown_wrong"] == 0
        pt97 = pos["recovered_first_plaintext_97"]
        assert check_cribs(pt97) == (24, 24)
        wit = pos["recovered_first_witness"]
        pl = pos["planted"]
        if pl["part"] == "PartA_Periodic":
            re_ct = independent_encrypt_part_a_97(
                pt97, pl["w1"], wit["pi1"], pl["dir"], pl["w2"], wit["pi2"],
                pl["layer"], pl["pair_idx"], pl["mode"], wit["key"],
            )
        else:
            re_ct = independent_encrypt_part_b_97(
                pt97, pl["w1"], wit["pi1"], pl["dir"], pl["w2"], wit["pi2"],
                pl["layer"], pl["law_id"], wit["primer"],
            )
        assert re_ct == pos["ct_syn"], f"Stage 2 97-char re-encryption mismatch on {pos['tag']}"
        s2_reenc_ok += 1
    assert s2_reenc_ok == len(s2["blinded_positive_controls"])

    for sh in s2["negative_shuffle_controls"]:
        assert sh["settings_scanned"] == 25296
        assert sh["unresolved_timeout"] == 0
        assert sh["exact_zero"] + sh["witness_found"] == 25296

    ver_out = {
        "combined_oracles_6048_verified": True,
        "stage1_holdout_verified": True,
        "stage1_97char_reencryptions_verified": s1_reenc_ok,
        "stage2_settings_per_target": 25296,
        "stage2_zero_unresolved": True,
        "stage2_positive_97char_reencryptions_verified": s2_reenc_ok,
        "stage2_negative_shuffles_verified": len(s2["negative_shuffle_controls"]),
        "real_k4_witnesses": k4_sum["witness_found"],
    }
    (HERE / "verification.json").write_text(json.dumps(ver_out, indent=2) + "\n", encoding="utf-8")
    print("ALL H282 INDEPENDENT AUDITS PASSED:", ver_out)


if __name__ == "__main__":
    main()
