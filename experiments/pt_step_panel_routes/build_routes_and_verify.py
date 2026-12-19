"""Build & save the 6 target panel routes (+ identity for verification only) and verify orientation.

Checks performed:
  1. Extract ragged_4_31x3/{col_tb_lr, col_bt_lr, col_snake_lr} (fwd & inv) and identity/fwd
     from experiments/carter_rk_routes/routes.py.
  2. Deduplicate permutations, save all 97-index arrays to panel_routes.json, and record counts.
  3. Independent Sub -> Trans forward encryption roundtrip verification on:
       - identity/fwd
       - all 6 non-involution target routes (explicitly confirming perm != inv(perm))
       - negative check confirming wrong orientation (inv instead of fwd) fails recovery
  4. Sanity-check identity/fwd against K4_CIPHERTEXT reproducing pt_triggered_key_step (0 candidates).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.carter_rk_routes.routes import build_route_catalog, invert_perm
from experiments.pt_triggered_key_step.solve_pt_step import (
    ALPHA_IDX,
    ALPHABETS,
    CRIB1_START,
    CRIB1_STR,
    CRIB2_START,
    CRIB2_STR,
    decrypt_full,
    run_mode_a_berlinclock_only,
    run_mode_b_joint_24,
    step_state,
)
from k4.data import K4_CIPHERTEXT, STD_ALPHABET

TARGET_BASES = (
    "ragged_4_31x3/col_tb_lr",
    "ragged_4_31x3/col_bt_lr",
    "ragged_4_31x3/col_snake_lr",
)


def encrypt_sub_then_trans(
    pt: str,
    alpha_name: str,
    mode: str,
    key: list[int],
    rule: str,
    trig_set: frozenset[str],
    s0: int,
    perm_r: list[int],
) -> tuple[str, str]:
    """Independent forward encryption: plaintext-order PT-triggered substitution, THEN transposition.

    Convention (matching carter_rk_routes/routes.py):
      perm_r is the decryption read-route: C[perm_r[i]] = Mid[i] (so Mid[i] = C[perm_r[i]]).
    Returns (mid_ciphertext, final_ciphertext).
    """
    alpha = ALPHABETS[alpha_name]
    amap = ALPHA_IDX[alpha_name]
    p = len(key)
    s = s0 % p
    mid_chars: list[str] = []
    for ch in pt:
        pv = amap[ch]
        kv = key[s]
        cv = (pv + kv) % 26 if mode == "vigenere" else (kv - pv) % 26
        mid_chars.append(alpha[cv])
        s = step_state(s, ch in trig_set, rule, p)
    mid = "".join(mid_chars)

    out = [""] * len(pt)
    for i, c_idx in enumerate(perm_r):
        out[c_idx] = mid[i]
    return mid, "".join(out)


def untranspose(ct: str, perm_r: list[int]) -> str:
    """Inverse of final transposition: Mid[i] = C[perm_r[i]]."""
    return "".join(ct[c_idx] for c_idx in perm_r)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    cat = build_route_catalog()

    raw_target_routes: list[dict] = []
    identity_route: dict | None = None

    for r in cat["unique_routes"]:
        base = r["name"].rsplit("/", 1)[0]
        if base == "ragged_4_31x3/identity":
            identity_route = {
                "name": r["name"],
                "base": base,
                "direction": r["name"].rsplit("/", 1)[1],
                "is_involution": r["perm"] == invert_perm(r["perm"]),
                "perm": r["perm"],
            }
        elif base in TARGET_BASES:
            raw_target_routes.append(
                {
                    "name": r["name"],
                    "base": base,
                    "direction": r["name"].rsplit("/", 1)[1],
                    "is_involution": r["perm"] == invert_perm(r["perm"]),
                    "perm": r["perm"],
                }
            )

    assert identity_route is not None
    assert len(raw_target_routes) == 6

    # Deduplicate target routes explicitly
    unique_targets: list[dict] = []
    seen: dict[tuple[int, ...], str] = {}
    duplicates: list[dict] = []
    for item in raw_target_routes:
        t = tuple(item["perm"])
        assert len(t) == 97 and sorted(t) == list(range(97))
        if t in seen:
            duplicates.append({"duplicate": item["name"], "canonical": seen[t]})
        else:
            seen[t] = item["name"]
            unique_targets.append(item)

    routes_doc = {
        "convention": (
            "Encryption: Mid[i] = Sub(PT[i], s_i) in plaintext order; C[perm[i]] = Mid[i]. "
            "Decryption: Mid[i] = C[perm[i]], then run plaintext-triggered decoder on Mid with "
            "cribs at original plaintext coordinates [21:34] (EASTNORTHEAST) and [63:74] (BERLINCLOCK)."
        ),
        "raw_target_count": len(raw_target_routes),
        "unique_target_count": len(unique_targets),
        "target_duplicates": duplicates,
        "target_routes": unique_targets,
        "verification_only_identity": identity_route,
    }
    routes_path = out_dir / "panel_routes.json"
    routes_path.write_text(json.dumps(routes_doc, indent=2), encoding="utf-8")
    print(f"Saved {len(unique_targets)} unique target routes (raw={len(raw_target_routes)}, dups={len(duplicates)}) to {routes_path}")

    # Orientation & 97-char roundtrip verification
    rng = random.Random(20261208)
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for j, ch in enumerate(CRIB1_STR):
        pt_chars[CRIB1_START + j] = ch
    for j, ch in enumerate(CRIB2_STR):
        pt_chars[CRIB2_START + j] = ch
    pt = "".join(pt_chars)

    test_cases = [
        ("STD", "vigenere", [3, 17, 25, 0, 11], "reset", frozenset("E"), 2),
        ("KRYPTOS", "beaufort", [7, 14, 2, 19, 23, 5, 11], "hold", frozenset("AEIOU"), 4),
        ("STD", "beaufort", [1, 8, 15, 22, 4, 13], "double", frozenset("R"), 1),
    ]

    all_check_routes = [identity_route] + unique_targets
    verified_roundtrips = 0
    non_involution_neg_checks = 0

    for r_item in all_check_routes:
        perm = r_item["perm"]
        inv_p = invert_perm(perm)
        for alpha_name, mode, key, rule, tset, s0 in test_cases:
            mid_true, ct = encrypt_sub_then_trans(pt, alpha_name, mode, key, rule, tset, s0, perm)
            mid_rec = untranspose(ct, perm)
            assert mid_rec == mid_true, f"Untranspose mismatch on {r_item['name']}"

            amap = ALPHA_IDX[alpha_name]
            alpha = ALPHABETS[alpha_name]
            trig_mask = 0
            for ch in tset:
                trig_mask |= 1 << amap[ch]
            mid_idx = [amap[ch] for ch in mid_rec]
            pt_idx, _ = decrypt_full(mid_idx, alpha_name, mode, key, rule, trig_mask, s0)
            pt_rec = "".join(alpha[v] for v in pt_idx)
            assert pt_rec == pt, f"97-char roundtrip failed on {r_item['name']}"
            assert pt_rec[CRIB1_START : CRIB1_START + 13] == CRIB1_STR
            assert pt_rec[CRIB2_START : CRIB2_START + 11] == CRIB2_STR
            verified_roundtrips += 1

            # Negative orientation check for non-involutions: using inv(perm) instead of perm must fail
            if not r_item["is_involution"]:
                wrong_mid = untranspose(ct, inv_p)
                assert wrong_mid != mid_true, f"Unexpected equality on wrong orientation for {r_item['name']}"
                wrong_idx = [amap[ch] for ch in wrong_mid]
                wrong_pt_idx, _ = decrypt_full(wrong_idx, alpha_name, mode, key, rule, trig_mask, s0)
                wrong_pt = "".join(alpha[v] for v in wrong_pt_idx)
                assert wrong_pt != pt, f"Wrong orientation unexpectedly recovered PT for {r_item['name']}"
                non_involution_neg_checks += 1

    print(
        f"[ORIENTATION PASS] Verified {verified_roundtrips} exact 97-char roundtrips "
        f"(identity + all 6 non-involution routes) and {non_involution_neg_checks} negative orientation checks."
    )

    # Sanity-check identity/fwd against K4_CIPHERTEXT reproducing pt_triggered_key_step
    mid_k4_id = untranspose(K4_CIPHERTEXT, identity_route["perm"])
    assert mid_k4_id == K4_CIPHERTEXT
    id_a = run_mode_a_berlinclock_only(mid_k4_id)
    id_b = run_mode_b_joint_24(mid_k4_id)
    assert id_a["stats"]["bc_slot_consistent"] == 0
    assert id_a["stats"]["fulltext_consistent_candidates"] == 0
    assert id_b["stats"]["joint24_slot_consistent"] == 0
    assert id_b["stats"]["fulltext_24_exact_survivors"] == 0
    print(
        f"[IDENTITY K4 SANITY PASS] Mode A bc_slot_consistent={id_a['stats']['bc_slot_consistent']}, "
        f"Mode B joint24_slot_consistent={id_b['stats']['joint24_slot_consistent']} (matches pt_triggered_key_step)."
    )


if __name__ == "__main__":
    main()
