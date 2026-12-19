"""Driver, blind positive controls, and independent verification for anomaly_matrix_shifts."""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
from pathlib import Path

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

EXP_DIR = Path(__file__).resolve().parent
BIN_PATH = EXP_DIR / "solver_rs" / "target" / "release" / "anomaly_matrix_shifts.exe"
OUT_JSON = EXP_DIR / "results.json"


def build_row_shift_perm(row_lens: list[int], shifts: list[int], read_mode: int) -> list[int]:
    max_w = max(row_lens)
    rows: list[list[int]] = []
    cur = 0
    for r, rl in enumerate(row_lens):
        s = shifts[r] % rl
        rows.append([cur + (c + s) % rl for c in range(rl)])
        cur += rl
    pi: list[int] = []
    if read_mode == 0:
        for row in rows:
            pi.extend(row)
    elif read_mode == 1:
        for c in range(max_w):
            for row in rows:
                if c < len(row):
                    pi.append(row[c])
    elif read_mode == 2:
        for r, row in enumerate(rows):
            pi.extend(row if r % 2 == 0 else list(reversed(row)))
    elif read_mode == 3:
        for row in reversed(rows):
            pi.extend(row)
    return pi


def build_col_shift_perm(n: int, w: int, shifts: list[int], read_mode: int) -> list[int]:
    n_rows = (n + w - 1) // w
    cols: list[list[int]] = []
    for c in range(w):
        col = [r * w + c for r in range(n_rows) if r * w + c < n]
        h = len(col)
        s = shifts[c % len(shifts)] % h
        cols.append([col[(i + s) % h] for i in range(h)])
    pi: list[int] = []
    if read_mode == 0:
        for r in range(n_rows):
            for c in range(w):
                if r < len(cols[c]):
                    pi.append(cols[c][r])
    elif read_mode == 1:
        for col in cols:
            pi.extend(col)
    elif read_mode == 2:
        for r in range(n_rows):
            rng_c = range(w) if r % 2 == 0 else range(w - 1, -1, -1)
            for c in rng_c:
                if r < len(cols[c]):
                    pi.append(cols[c][r])
    elif read_mode == 3:
        for r in range(n_rows - 1, -1, -1):
            for c in range(w):
                if r < len(cols[c]):
                    pi.append(cols[c][r])
    return pi


def invert_perm(pi: list[int]) -> list[int]:
    inv = [0] * len(pi)
    for j, i in enumerate(pi):
        inv[i] = j
    return inv


def enc_char(p_ch: str, k_idx: int, alpha: str, mode: str) -> str:
    if p_ch == "?":
        return "?"
    p = alpha.index(p_ch)
    if mode == "Vig":
        c = (p + k_idx) % 26
    elif mode == "Beau":
        c = (k_idx - p) % 26
    elif mode == "Var":
        c = (p - k_idx) % 26
    else:
        raise ValueError(mode)
    return alpha[c]


def apply_sub(text: str, kind: str, alpha: str, mode: str, key: list[int]) -> str:
    out: list[str] = []
    L = len(key)
    for t, ch in enumerate(text):
        if ch == "?":
            out.append("?")
            continue
        if kind == "periodic":
            k = key[t % L]
        elif kind == "ct_autokey":
            if t < L:
                k = key[t]
            else:
                prev = out[t - L]
                k = 0 if prev == "?" else alpha.index(prev)
        elif kind == "pt_autokey":
            if t < L:
                k = key[t]
            else:
                prev = text[t - L]
                k = 0 if prev == "?" else alpha.index(prev)
        else:
            raise ValueError(kind)
        out.append(enc_char(ch, k, alpha, mode))
    return "".join(out)


def encrypt_synthetic(
    pt: str, pi: list[int], order: str, kind: str, alpha: str, mode: str, key: list[int]
) -> str:
    if order == "Sub->Trans":
        mid = apply_sub(pt, kind, alpha, mode, key)
        return "".join(mid[i] for i in pi)
    elif order == "Trans->Sub":
        mid = "".join(pt[i] for i in pi)
        return apply_sub(mid, kind, alpha, mode, key)
    raise ValueError(order)


def make_synthetic_pt(rng: random.Random, with_qmark: bool = False) -> str:
    chars = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for start, word in CRIBS.items():
        for k, ch in enumerate(word):
            chars[start + k] = ch
    s = "".join(chars)
    return ("?" + s) if with_qmark else s


def run_positive_controls() -> dict:
    rng = random.Random(20261208)
    cases = [
        # Part A (4 cases: physical 4-row + W=25/28/31, periodic + ct_autokey + pt_autokey)
        {
            "name": "pos_A1_phys_periodic_sub_trans",
            "part": "PartA",
            "pi": build_row_shift_perm([4, 31, 31, 31], [2, 11, 19, 7], 1),
            "order": "Sub->Trans",
            "kind": "periodic",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Vig",
            "key": [3, 14, 7, 21, 9, 2, 18],
            "qmark": False,
        },
        {
            "name": "pos_A2_w25_periodic_trans_sub",
            "part": "PartA",
            "pi": build_row_shift_perm([25, 25, 25, 22], [5, 13, 20, 4], 1),
            "order": "Trans->Sub",
            "kind": "periodic",
            "alpha": STD_ALPHABET,
            "mode": "Beau",
            "key": [1, 8, 15, 22, 6, 12, 19, 0, 24],
            "qmark": False,
        },
        {
            "name": "pos_A3_w28_ct_autokey",
            "part": "PartA",
            "pi": build_row_shift_perm([28, 28, 28, 13], [17, 3, 24, 9], 0),
            "order": "Trans->Sub",
            "kind": "ct_autokey",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Var",
            "key": [4, 11, 20, 7, 15],
            "qmark": False,
        },
        {
            "name": "pos_A4_w31_pt_autokey",
            "part": "PartA",
            "pi": build_row_shift_perm([31, 31, 31, 4], [8, 21, 14, 3], 1),
            "order": "Sub->Trans",
            "kind": "pt_autokey",
            "alpha": STD_ALPHABET,
            "mode": "Vig",
            "key": [6, 19, 2, 13, 25, 8],
            "qmark": False,
        },
        # Part B (6 cases: 97 row/col shear + 98 qmark w=14, w=15)
        {
            "name": "pos_B1_w15_row_shear_periodic",
            "part": "PartB",
            "pi": build_row_shift_perm([15, 15, 15, 15, 15, 15, 7], [(3 + r * 4) % 15 for r in range(7)], 1),
            "order": "Sub->Trans",
            "kind": "periodic",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Vig",
            "key": [2, 9, 14, 21, 5, 17],
            "qmark": False,
        },
        {
            "name": "pos_B2_w17_col_shear_periodic",
            "part": "PartB",
            "pi": build_col_shift_perm(97, 17, [1 + c * 2 for c in range(17)], 2),
            "order": "Trans->Sub",
            "kind": "periodic",
            "alpha": STD_ALPHABET,
            "mode": "Var",
            "key": [10, 3, 22, 8, 15, 1, 19, 6],
            "qmark": False,
        },
        {
            "name": "pos_B3_w25_row_shear_ct_autokey",
            "part": "PartB",
            "pi": build_row_shift_perm([25, 25, 25, 22], [4 + r * 7 for r in range(4)], 3),
            "order": "Sub->Trans",
            "kind": "ct_autokey",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Beau",
            "key": [12, 5, 19, 3],
            "qmark": False,
        },
        {
            "name": "pos_B4_w14_col_shear_pt_autokey",
            "part": "PartB",
            "pi": build_col_shift_perm(97, 14, [2 + c * 3 for c in range(14)], 0),
            "order": "Sub->Trans",
            "kind": "pt_autokey",
            "alpha": STD_ALPHABET,
            "mode": "Beau",
            "key": [7, 16, 4, 23, 11],
            "qmark": False,
        },
        {
            "name": "pos_B5_98qmark_w14_row_shear",
            "part": "PartB",
            "pi": build_row_shift_perm([14] * 7, [2 + r * 3 for r in range(7)], 1),
            "order": "Sub->Trans",
            "kind": "periodic",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Vig",
            "key": [5, 11, 20, 8, 14, 1, 23],
            "qmark": True,
        },
        {
            "name": "pos_B6_98qmark_w15_col_shear",
            "part": "PartB",
            "pi": build_col_shift_perm(98, 15, [1 + c * 2 for c in range(15)], 0),
            "order": "Trans->Sub",
            "kind": "periodic",
            "alpha": STD_ALPHABET,
            "mode": "Vig",
            "key": [13, 2, 18, 9, 25],
            "qmark": True,
        },
        # Part C (4 cases: Cyrillic Projector XKL / CHBR / YAR cols / MIS cols, also check holdout!)
        {
            "name": "pos_C1_XKL_std_w15",
            "part": "PartC",
            "pi": build_row_shift_perm(
                [15, 15, 15, 15, 15, 15, 7],
                [[STD_ALPHABET.index(c) for c in "XKL"][r % 3] for r in range(7)],
                1,
            ),
            "order": "Sub->Trans",
            "kind": "periodic",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Vig",
            "key": [4, 15, 9, 22, 1, 13],
            "qmark": False,
        },
        {
            "name": "pos_C2_CHBR_kry_w25_col",
            "part": "PartC",
            "pi": build_col_shift_perm(97, 25, [KRYPTOS_ALPHABET.index(c) for c in "CHBR"], 2),
            "order": "Trans->Sub",
            "kind": "periodic",
            "alpha": STD_ALPHABET,
            "mode": "Beau",
            "key": [11, 3, 19, 7, 24],
            "qmark": False,
        },
        {
            "name": "pos_C3_YAR_cols_phys",
            "part": "PartC",
            "pi": build_row_shift_perm([4, 31, 31, 31], [4, 5, 7, 4], 1),
            "order": "Sub->Trans",
            "kind": "periodic",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Var",
            "key": [8, 17, 2, 20, 12, 5, 14],
            "qmark": False,
        },
        {
            "name": "pos_C4_XKLE_std_w17_ct_autokey",
            "part": "PartC",
            "pi": build_row_shift_perm(
                [17, 17, 17, 17, 17, 12],
                [[STD_ALPHABET.index(c) for c in "XKLE"][r % 4] for r in range(6)],
                0,
            ),
            "order": "Trans->Sub",
            "kind": "ct_autokey",
            "alpha": KRYPTOS_ALPHABET,
            "mode": "Vig",
            "key": [9, 21, 6, 14],
            "qmark": False,
        },
    ]

    results = []
    passed = 0
    holdout_full_ene = 0
    holdout_total = 0

    with tempfile.TemporaryDirectory() as td:
        for idx, c in enumerate(cases):
            pt = make_synthetic_pt(rng, with_qmark=c["qmark"])
            ct = encrypt_synthetic(pt, c["pi"], c["order"], c["kind"], c["alpha"], c["mode"], c["key"])
            tmp_out = Path(td) / f"pos_{idx}.json"
            subprocess.run(
                [str(BIN_PATH), "single", "12", str(tmp_out), ct],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            res = json.loads(tmp_out.read_text(encoding="utf-8"))
            # Check that target part recovered >= 1 hit of the true kind
            hits = res["sample_hits"]
            matched = any(h["part"] == c["part"] and h["kind"] == c["kind"] and h["param"] == len(c["key"]) for h in hits)
            if matched:
                passed += 1
            hr = res.get("part_c_holdout")
            if c["part"] == "PartC" and c["kind"] == "periodic" and hr is not None:
                holdout_total += 1
                if hr["best_bc"] == 11 and hr["best_ene"] == 13:
                    holdout_full_ene += 1
            results.append({
                "name": c["name"],
                "part": c["part"],
                "kind": c["kind"],
                "matched": matched,
                "hits_a": res["hits_a_count"],
                "hits_b": res["hits_b_count"],
                "hits_c": res["hits_c_count"],
                "holdout": hr if c["part"] == "PartC" else None,
            })

    return {
        "total": len(cases),
        "passed": passed,
        "part_c_periodic_holdout_exact_13_of_13": f"{holdout_full_ene}/{holdout_total}",
        "cases": results,
    }


def main() -> None:
    if not BIN_PATH.exists():
        raise FileNotFoundError(f"Missing binary: {BIN_PATH}")

    print("[1/2] Running blind positive controls (14 synthetic cases)...")
    pos = run_positive_controls()
    print(f"Positive controls: {pos['passed']}/{pos['total']} passed (Part C holdout 13/13: {pos['part_c_periodic_holdout_exact_13_of_13']})")

    print("[2/2] Running full K4 + shuffle negative controls...")
    rust_out = EXP_DIR / "results_rust.json"
    subprocess.run([str(BIN_PATH), "full", "12", str(rust_out)], check=True)
    main_res = json.loads(rust_out.read_text(encoding="utf-8"))

    combined = {
        "experiment": "anomaly_matrix_shifts",
        "k4_length": len(K4_CIPHERTEXT),
        "positive_controls": pos,
        "main_and_negative_controls": main_res,
    }
    OUT_JSON.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    rust_out.unlink(missing_ok=True)
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
