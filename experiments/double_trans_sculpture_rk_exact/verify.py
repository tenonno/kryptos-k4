"""Independent audit and 97-char 2D-grid re-encryption verifier for H281 (`results.json`)."""

from __future__ import annotations

import json
import re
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


def independent_2d_col_apply(text: str, width: int, col_order: list[int], inverse: bool) -> str:
    n = len(text)
    assert n == 97 and sorted(col_order) == list(range(width))
    n_rows = (n + width - 1) // width

    if not inverse:
        grid: list[list[str | None]] = [[None] * width for _ in range(n_rows)]
        pos = 0
        for r in range(n_rows):
            for c in range(width):
                if pos < n:
                    grid[r][c] = text[pos]
                    pos += 1
        out: list[str] = []
        for c in col_order:
            for r in range(n_rows):
                if grid[r][c] is not None:
                    out.append(grid[r][c])  # type: ignore[arg-type]
        return "".join(out)
    else:
        valid = [[(r * width + c) < n for c in range(width)] for r in range(n_rows)]
        grid_inv: list[list[str | None]] = [[None] * width for _ in range(n_rows)]
        idx = 0
        for c in col_order:
            for r in range(n_rows):
                if valid[r][c]:
                    grid_inv[r][c] = text[idx]
                    idx += 1
        assert idx == n
        out = []
        for r in range(n_rows):
            for c in range(width):
                if grid_inv[r][c] is not None:
                    out.append(grid_inv[r][c])  # type: ignore[arg-type]
        return "".join(out)


def apply_tau_str(text: str, tau_map: list[int]) -> str:
    assert len(tau_map) == 97 and sorted(tau_map) == list(range(97))
    out = [""] * 97
    for u, ch in enumerate(text):
        out[tau_map[u]] = ch
    return "".join(out)


def independent_rk_sub(text: str, key_raw: str, key_orient: str, model_label: str) -> str:
    key_s = key_raw if key_orient == "fwd" else key_raw[::-1]
    m = re.match(r"^C:(STD|KRY)_P:([+-])(STD|KRY)_K:([+-])(STD|KRY)_d(\d+)$", model_label)
    assert m
    ac_s, sp_s, ap_s, sk_s, ak_s, d_s = m.groups()
    amap = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
    ac_a, ap_a, ak_a = amap[ac_s], amap[ap_s], amap[ak_s]
    sp = 1 if sp_s == "+" else -1
    sk = 1 if sk_s == "+" else -1
    d = int(d_s)
    return "".join(
        ac_a[(sp * ap_a.index(p) + sk * ak_a.index(k) + d) % 26]
        for p, k in zip(text, key_s)
    )


def independent_encrypt_h281(pt: str, hit: dict, tau_maps: dict[str, list[int]]) -> str:
    pat = hit["pattern"]
    tau_m = tau_maps[hit["tau_name"]]
    w = hit["sigma_w"]
    pi = hit["sigma_pi"]
    inv = hit["sigma_dir"] == "inv"
    kw = hit["key_window_97"]
    ko = hit["key_orient"]
    ml = hit["model_label"]

    if pat == "RK_tau_sigma":
        s1 = independent_rk_sub(pt, kw, ko, ml)
        s2 = apply_tau_str(s1, tau_m)
        return independent_2d_col_apply(s2, w, pi, inv)
    elif pat == "RK_sigma_tau":
        s1 = independent_rk_sub(pt, kw, ko, ml)
        s2 = independent_2d_col_apply(s1, w, pi, inv)
        return apply_tau_str(s2, tau_m)
    elif pat == "tau_RK_sigma":
        s1 = apply_tau_str(pt, tau_m)
        s2 = independent_rk_sub(s1, kw, ko, ml)
        return independent_2d_col_apply(s2, w, pi, inv)
    elif pat == "sigma_RK_tau":
        s1 = independent_2d_col_apply(pt, w, pi, inv)
        s2 = independent_rk_sub(s1, kw, ko, ml)
        return apply_tau_str(s2, tau_m)
    elif pat == "tau_sigma_RK":
        s1 = apply_tau_str(pt, tau_m)
        s2 = independent_2d_col_apply(s1, w, pi, inv)
        return independent_rk_sub(s2, kw, ko, ml)
    elif pat == "sigma_tau_RK":
        s1 = independent_2d_col_apply(pt, w, pi, inv)
        s2 = apply_tau_str(s1, tau_m)
        return independent_rk_sub(s2, kw, ko, ml)
    else:
        raise ValueError(pat)


def main() -> None:
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    tau_maps = data["referenced_tau_maps"]

    orc = data["oracle_scattered_phi_w2_5"]
    assert orc["passed"] == orc["total"] == 960

    s1 = data["stage1_split_crib_holdout"]
    s1_reenc = 0
    for item in [s1["real_k4"], *s1["positive_controls"], *s1["negative_shuffles"]]:
        cand = item["selected_candidate"]
        if cand is None:
            assert item["abstained"] and item["heldout_bc_matches"] == 0
            continue
        pt97 = cand["pt_97"]
        assert pt97[21:34] == CRIBS[21]
        assert cand["predicted_bc_11"] == pt97[63:74]
        assert item["heldout_bc_matches"] == sum(
            1 for a, b in zip(pt97[63:74], CRIBS[63]) if a == b
        )
        if "ct_syn" in item:
            assert independent_encrypt_h281(pt97, cand, tau_maps) == item["ct_syn"]
            s1_reenc += 1

    s2 = data["stage2_full_24crib_exact"]
    for h in s2["real_k4_hits"]:
        assert check_cribs(h["pt_97"]) == (24, 24)
        assert independent_encrypt_h281(h["pt_97"], h, tau_maps) == K4_CIPHERTEXT

    s2_reenc = 0
    for pos in s2["blinded_positive_controls"]:
        rh = pos["recovered_hit"]
        assert check_cribs(rh["pt_97"]) == (24, 24)
        assert independent_encrypt_h281(rh["pt_97"], rh, tau_maps) == pos["ct_syn"]
        s2_reenc += 1
    assert s2_reenc == len(s2["blinded_positive_controls"])

    ver = {
        "oracle_960_verified": True,
        "stage1_holdout_verified": True,
        "stage1_97char_reencryptions_verified": s1_reenc,
        "stage2_positive_97char_reencryptions_verified": s2_reenc,
        "real_k4_hits": s2["real_k4_hit_count"],
    }
    (HERE / "verification.json").write_text(json.dumps(ver, indent=2) + "\n", encoding="utf-8")
    print("ALL H281 INDEPENDENT AUDITS PASSED:", ver)


if __name__ == "__main__":
    main()
