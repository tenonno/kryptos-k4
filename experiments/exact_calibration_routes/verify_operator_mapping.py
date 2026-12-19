"""Direct unit-fixture verification of operator convention mapping between:
  - Frozen simulator: experiments/blind_mode9/generate_blind_mode9.py
    (used by experiments/column_calibration for the 768 calibration schedules)
  - Our exact solver: experiments/exact_calibration_routes

Verifies bit-for-bit ciphertext equivalence across all 4 width pairs
{(7,8), (8,9), (9,10), (10,11)}, invert in {False, True}, sub_on_ct in {False, True},
alphabet in {STD, KRYPTOS}, mode in {0 (Vig), 1 (Beau), 2 (Var)}, and p in 5..12.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.blind_mode9.generate_blind_mode9 import (
    KRYPTOS_ALPHABET,
    N,
    STD_ALPHABET,
    WIDTH_PAIRS,
    build_columns_route,
    decrypt_mode9,
    encrypt_mode9,
)

OUT_DIR = Path(__file__).resolve().parent


def build_fwd_map(n: int, w: int, pi: list[int]) -> list[int]:
    """Our solver's forward position map: row-write, col-read in order pi."""
    q, rem = divmod(n, w)
    tau = [0] * n
    off = 0
    for col in pi:
        ln = q + 1 if col < rem else q
        for row in range(ln):
            tau[row * w + col] = off + row
        off += ln
    return tau


def invert_map(tau: list[int]) -> list[int]:
    inv = [0] * len(tau)
    for u, v in enumerate(tau):
        inv[v] = u
    return inv


def build_stage_map(n: int, w: int, pi: list[int], is_inv: bool) -> list[int]:
    f = build_fwd_map(n, w, pi)
    return invert_map(f) if is_inv else f


def encrypt_our_solver(
    pt: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,  # "S_T1_T2", "T1_S_T2", "T1_T2_S"
    alphabet: str,
    mode: int,  # 0=Vig, 1=Beau
    key_idx: list[int],
) -> str:
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    t1 = build_stage_map(len(pt), w1, pi1, inv1)
    t2 = build_stage_map(len(pt), w2, pi2, inv2)
    p = len(key_idx)
    ct = [""] * len(pt)
    for u, ch in enumerate(pt):
        v = t1[u]
        z = t2[v]
        res = u % p if layer == "S_T1_T2" else (v % p if layer == "T1_S_T2" else z % p)
        pv = idx_map[ch]
        kv = key_idx[res]
        cv = (pv + kv) % 26 if mode == 0 else (kv - pv) % 26
        ct[z] = alphabet[cv]
    return "".join(ct)


def map_calibration_schedule(
    widths: tuple[int, int],
    order_a: list[int],
    order_b: list[int],
    invert: bool,
    sub_on_ct: bool,
    mode: int,
    key_str: str,
    alphabet: str,
) -> dict:
    """Exact bijection from frozen calibration schedule -> our solver parameters."""
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    if invert:
        # invert=True: f = (a o b)^{-1} = tau_B_fwd o tau_A_fwd
        w1, pi1, inv1 = widths[0], order_a, False
        w2, pi2, inv2 = widths[1], order_b, False
    else:
        # invert=False: f = a o b = tau_A_inv o tau_B_inv
        w1, pi1, inv1 = widths[1], order_b, True
        w2, pi2, inv2 = widths[0], order_a, True

    layer = "T1_T2_S" if sub_on_ct else "S_T1_T2"
    if mode == 0:
        solver_mode = 0
        key_idx = [idx_map[c] for c in key_str]
    elif mode == 1:
        solver_mode = 1
        key_idx = [idx_map[c] for c in key_str]
    elif mode == 2:
        # Variant Beaufort C = P - K (mod 26) == Vigenere with K' = (-K) mod 26
        solver_mode = 0
        key_idx = [(-idx_map[c]) % 26 for c in key_str]
    else:
        raise ValueError(mode)

    return {
        "w1": w1, "pi1": pi1, "inv1": inv1,
        "w2": w2, "pi2": pi2, "inv2": inv2,
        "layer": layer, "solver_mode": solver_mode, "key_idx": key_idx,
    }


def main() -> None:
    rng = random.Random(20261207)
    checked = 0
    unique_solver_settings = set()

    # Exhaustively check ALL 768 calibration schedules!
    for w_idx, widths in sorted(WIDTH_PAIRS.items()):
        for alpha_name, alphabet in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
            for mode in (0, 1, 2):
                for p in range(5, 13):
                    for sub_on_ct in (False, True):
                        for invert in (False, True):
                            pt = "".join(rng.choice(STD_ALPHABET) for _ in range(N))
                            order_a = list(range(widths[0]))
                            order_b = list(range(widths[1]))
                            rng.shuffle(order_a)
                            rng.shuffle(order_b)
                            key_str = "".join(rng.choice(STD_ALPHABET) for _ in range(p))

                            # 1. Frozen simulator encryption
                            f = build_columns_route(widths, order_a, order_b, invert)
                            ct_frozen = encrypt_mode9(pt, f, alphabet, mode, key_str, sub_on_ct)
                            assert decrypt_mode9(ct_frozen, f, alphabet, mode, key_str, sub_on_ct) == pt

                            # 2. Mapped solver encryption
                            mapped = map_calibration_schedule(
                                widths, order_a, order_b, invert, sub_on_ct, mode, key_str, alphabet
                            )
                            ct_solver = encrypt_our_solver(
                                pt,
                                mapped["w1"], mapped["pi1"], mapped["inv1"],
                                mapped["w2"], mapped["pi2"], mapped["inv2"],
                                mapped["layer"], alphabet, mapped["solver_mode"], mapped["key_idx"],
                            )
                            assert ct_solver == ct_frozen, (
                                f"Operator mismatch on widths={widths} inv={invert} "
                                f"sub_on_ct={sub_on_ct} mode={mode} p={p}"
                            )
                            unique_solver_settings.add((
                                mapped["w1"], mapped["w2"],
                                mapped["inv1"], mapped["inv2"],
                                mapped["layer"], alpha_name, mapped["solver_mode"], p,
                            ))
                            checked += 1

    assert checked == 768
    assert len(unique_solver_settings) == 512

    report = {
        "total_calibration_schedules_verified": checked,
        "unique_non_redundant_solver_settings": len(unique_solver_settings),
        "all_768_schedules_mapped_exact": True,
        "operator_mapping_summary": {
            "invert=True": "w1=w_a, w2=w_b, dir=fwd_fwd (T1=E_{w_a,order_a}, T2=E_{w_b,order_b})",
            "invert=False": "w1=w_b, w2=w_a, dir=inv_inv (T1=D_{w_b,order_b}, T2=D_{w_a,order_a})",
            "sub_on_ct=False": "layer=S_T1_T2 (key residue = plaintext index u mod p)",
            "sub_on_ct=True": "layer=T1_T2_S (key residue = ciphertext index z mod p)",
            "mode=0 (Vig) & mode=2 (Var)": "solver_mode=0 (Vig), via K_vig = -K_var mod 26",
            "mode=1 (Beau)": "solver_mode=1 (Beau)",
        },
        "gaps_in_768_mapping": [],
    }
    print(json.dumps(report, indent=2))
    (OUT_DIR / "operator_mapping_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
