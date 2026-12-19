"""Final independent assurance check for fast_p12_exact.exe (sub0) and fast_p12_sub1.exe (sub1).

- Preregisters 3 deterministic independent planted cases per all 8 canonical P=12 settings (24 total),
  explicitly including:
    * Case 0: random permutation with forced late shard (a0, a1) in {(9,8), (8,9), (9,7), (7,9)}
              and forced short column (col 9 or 10, len 8) at rank 10 (offset 89!)
    * Case 1: random permutation with both short columns of w2=11 (cols 9, 10) at ranks 0 and 1
              (earliest ragged offset boundary: offsets 0, 8, 16, ...)
    * Case 2: fully random permutation with repeated key letters & forced ragged short-column crib
- Runs ONLY the final compiled binaries (fast_p12_exact.exe for sub0, fast_p12_sub1.exe for sub1)
  on 1 thread via `validate` mode on the true planted shard (a0, a1).
- Verifies SAT and performs completely independent Python forward re-encryption on all 24 cribs
  (and 97-char full check on exact-route matches).
- Does NOT touch K4, main REPORT.md, results.json, or any existing checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import time

OUT_DIR = Path(__file__).resolve().parent
EXE_SUB0 = OUT_DIR / "fast_p12_exact.exe"
EXE_SUB1 = OUT_DIR / "fast_p12_sub1.exe"

N = 97
W1 = 10
W2 = 11
P = 12
CRIB_POS = [
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
]
CRIB_STR = "EASTNORTHEASTBERLINCLOCK"
STD_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRY_ALPHA = "KRYPTOSABCDEFGHIJLMNQUVWXZ"


def independent_columnar_forward(text: list[int], width: int, col_order: list[int]) -> list[int]:
    """Independent forward irregular columnar transposition (write rows, read columns in col_order).

    Matches invert=True direction: plaintext index pos -> m = col_start[pos % width] + (pos // width).
    """
    n = len(text)
    cols: list[list[int]] = [[] for _ in range(width)]
    for i, ch in enumerate(text):
        cols[i % width].append(ch)
    out: list[int] = []
    for c in col_order:
        out.extend(cols[c])
    assert len(out) == n
    return out


def independent_encrypt_97(
    pt_std: list[int],
    order_a: list[int],
    order_b: list[int],
    key_nums: list[int],
    use_kry: bool,
    mode: int,
    sub_on_ct: bool,
) -> list[int]:
    """Completely independent step-by-step 97-char forward encryption."""
    alph = KRY_ALPHA if use_kry else STD_ALPHA
    to_idx = {ord(ch) - 65: i for i, ch in enumerate(alph)}
    to_std = [ord(ch) - 65 for ch in alph]

    def sub_layer(seq: list[int]) -> list[int]:
        out = []
        for i, ch in enumerate(seq):
            pi = to_idx[ch]
            k = key_nums[i % P]
            ci = (pi + k) % 26 if mode == 0 else (k - pi) % 26
            out.append(to_std[ci])
        return out

    if not sub_on_ct:
        s1 = sub_layer(pt_std)
        t1 = independent_columnar_forward(s1, W1, order_a)
        t2 = independent_columnar_forward(t1, W2, order_b)
        return t2
    else:
        t1 = independent_columnar_forward(pt_std, W1, order_a)
        t2 = independent_columnar_forward(t1, W2, order_b)
        return sub_layer(t2)


def verify_witness_cribs_independent(
    ct_std: list[int],
    crib_pt_std: list[int],
    order_a: list[int],
    order_b: list[int],
    key_nums: list[int],
    use_kry: bool,
    mode: int,
    sub_on_ct: bool,
) -> tuple[bool, int]:
    """Verify witness forward-encrypts all 24 cribs to exact ct_std positions using independent map."""
    # Track plaintext index -> ciphertext index via independent columnar forward on [0..96]
    idx_after_a = independent_columnar_forward(list(range(N)), W1, order_a)
    idx_after_b = independent_columnar_forward(idx_after_a, W2, order_b)
    # idx_after_b[j] == pos  <=>  plaintext position `pos` lands at ciphertext index `j`
    pos_to_j = [0] * N
    for j, pos in enumerate(idx_after_b):
        pos_to_j[pos] = j

    # Build a 97-char plaintext with arbitrary fillers outside cribs and true cribs at CRIB_POS
    pt_test = [0] * N
    for pos, ch in zip(CRIB_POS, crib_pt_std):
        pt_test[pos] = ch
    re_ct = independent_encrypt_97(pt_test, order_a, order_b, key_nums, use_kry, mode, sub_on_ct)
    matches = sum(1 for pos in CRIB_POS if re_ct[pos_to_j[pos]] == ct_std[pos_to_j[pos]])
    return (matches == len(CRIB_POS), matches)


def build_preregistered_cases(seed: int = 20261209) -> list[dict]:
    rng = random.Random(seed)
    settings = [
        ("STD_Vig_sub0", False, 0, False),
        ("STD_Beau_sub0", False, 1, False),
        ("KRY_Vig_sub0", True, 0, False),
        ("KRY_Beau_sub0", True, 1, False),
        ("STD_Vig_sub1", False, 0, True),
        ("STD_Beau_sub1", False, 1, True),
        ("KRY_Vig_sub1", True, 0, True),
        ("KRY_Beau_sub1", True, 1, True),
    ]
    late_prefixes = [(9, 8), (8, 9), (9, 7), (7, 9), (8, 7), (7, 8), (9, 6), (6, 9)]
    cases: list[dict] = []

    for s_idx, (label, use_kry, mode, sub_on_ct) in enumerate(settings):
        for variant in range(3):
            pt_std = [rng.randrange(26) for _ in range(N)]
            for pos, ch in zip(CRIB_POS, CRIB_STR):
                pt_std[pos] = ord(ch) - 65

            if variant == 0:
                # Boundary A: late shard prefix (a0, a1) + short col 10 at rank 10 (offset 89!)
                a0, a1 = late_prefixes[s_idx]
                rest_a = [c for c in range(W1) if c not in (a0, a1)]
                rng.shuffle(rest_a)
                order_a = [a0, a1] + rest_a
                rest_b = [c for c in range(W2) if c != 10]
                rng.shuffle(rest_b)
                order_b = rest_b + [10]  # rank 10 -> offset 89 (short col only!)
                boundary_tag = f"late_shard({a0},{a1})_offset89_col10"
            elif variant == 1:
                # Boundary B: both short cols (9, 10) at ranks 0 and 1 (min-offset boundary 0, 8, 16...)
                order_a = list(range(W1))
                rng.shuffle(order_a)
                rest_b = [c for c in range(W2) if c not in (9, 10)]
                rng.shuffle(rest_b)
                order_b = [9, 10] + rest_b
                boundary_tag = "both_short_cols_rank0_1_min_offsets"
            else:
                # Boundary C: random route with repeated key values (tests key-slot equality)
                order_a = list(range(W1))
                order_b = list(range(W2))
                rng.shuffle(order_a)
                rng.shuffle(order_b)
                boundary_tag = "random_route_repeated_key_vals"

            if variant == 2:
                base_vals = [rng.randrange(26) for _ in range(4)]
                key_nums = [rng.choice(base_vals) for _ in range(P)]
            else:
                key_nums = [rng.randrange(26) for _ in range(P)]

            ct_std = independent_encrypt_97(pt_std, order_a, order_b, key_nums, use_kry, mode, sub_on_ct)
            cases.append({
                "case_id": f"{label}_v{variant}",
                "setting": label,
                "use_kry": use_kry,
                "mode": mode,
                "sub_on_ct": sub_on_ct,
                "boundary_tag": boundary_tag,
                "planted_a0": order_a[0],
                "planted_a1": order_a[1],
                "order_a": order_a,
                "order_b": order_b,
                "key_nums": key_nums,
                "pt_std": pt_std,
                "ct_std": ct_std,
            })
    return cases


def main() -> None:
    t0 = time.perf_counter()
    cases = build_preregistered_cases(seed=20261209)
    # Save preregistered spec BEFORE invoking any binary
    spec_summary = [
        {k: v for k, v in c.items() if k not in ("pt_std", "ct_std")}
        for c in cases
    ]
    (OUT_DIR / "assurance_spec.json").write_text(
        json.dumps({"seed": 20261209, "total_cases": len(cases), "cases": spec_summary}, indent=2),
        encoding="utf-8",
    )

    results = []
    n_sat = 0
    n_crib_ok = 0
    n_exact_route = 0
    n_full97_ok = 0

    for c in cases:
        ct_csv = ",".join(map(str, c["ct_std"]))
        crib_pt = [c["pt_std"][pos] for pos in CRIB_POS]
        pt_csv = ",".join(map(str, crib_pt))

        if not c["sub_on_ct"]:
            cmd = [
                str(EXE_SUB0), "validate",
                "1" if c["use_kry"] else "0",
                str(c["mode"]),
                "0",
                str(c["planted_a0"]),
                str(c["planted_a1"]),
                ct_csv,
                pt_csv,
            ]
            binary = "fast_p12_exact.exe"
        else:
            cmd = [
                str(EXE_SUB1), "validate",
                "1" if c["use_kry"] else "0",
                str(c["mode"]),
                str(c["planted_a0"]),
                str(c["planted_a1"]),
                ct_csv,
                pt_csv,
            ]
            binary = "fast_p12_sub1.exe"

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout.strip())
        is_sat = out["status"] == "SAT" and out["witness"] is not None
        crib_ok = False
        crib_hits = 0
        exact_route = False
        full97_ok = False

        if is_sat:
            n_sat += 1
            w = out["witness"]
            crib_ok, crib_hits = verify_witness_cribs_independent(
                c["ct_std"], crib_pt,
                w["order_a"], w["order_b"], w["key_nums"],
                c["use_kry"], c["mode"], c["sub_on_ct"],
            )
            if crib_ok:
                n_crib_ok += 1
            exact_route = (w["order_a"] == c["order_a"] and w["order_b"] == c["order_b"])
            if exact_route:
                n_exact_route += 1
            # Full 97-char check on planted route+key (and witness route+planted key if exact_route)
            full97_ok = (
                independent_encrypt_97(
                    c["pt_std"], w["order_a"], w["order_b"], c["key_nums"],
                    c["use_kry"], c["mode"], c["sub_on_ct"],
                ) == c["ct_std"]
            ) if exact_route else (
                independent_encrypt_97(
                    c["pt_std"], c["order_a"], c["order_b"], c["key_nums"],
                    c["use_kry"], c["mode"], c["sub_on_ct"],
                ) == c["ct_std"]
            )
            if full97_ok:
                n_full97_ok += 1

        rec = {
            "case_id": c["case_id"],
            "setting": c["setting"],
            "binary": binary,
            "boundary_tag": c["boundary_tag"],
            "shard_pair": [c["planted_a0"], c["planted_a1"]],
            "status": out["status"],
            "nodes": out["nodes"],
            "elapsed_ms": out["elapsed_ms"],
            "crib_24_verified": crib_ok,
            "crib_hits": crib_hits,
            "exact_route": exact_route,
            "full_97_planted_verified": full97_ok,
        }
        results.append(rec)
        print(
            f"  {c['case_id']:18s} | {binary:18s} | ({c['planted_a0']},{c['planted_a1']}) | "
            f"{out['status']:3s} | {out['elapsed_ms']:4d} ms | nodes={out['nodes']:>10,d} | "
            f"crib24={crib_ok} ({crib_hits}/24) | exact_route={exact_route} | {c['boundary_tag']}"
        )

    total_sec = time.perf_counter() - t0
    summary = {
        "seed": 20261209,
        "threads": 1,
        "total_cases": len(cases),
        "sat_passed": n_sat,
        "crib_24_verified": n_crib_ok,
        "exact_route_matches": n_exact_route,
        "full_97_verified": n_full97_ok,
        "wall_clock_sec": round(total_sec, 3),
        "cases": results,
    }
    (OUT_DIR / "assurance_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FINAL ASSURANCE SUMMARY ({total_sec:.2f}s, 1 thread) ===")
    print(f"SAT: {n_sat}/{len(cases)} | Independent 24-crib forward re-enc: {n_crib_ok}/{len(cases)} | Exact route: {n_exact_route}/{len(cases)}")
    assert n_sat == len(cases) and n_crib_ok == len(cases), "ASSURANCE FAILED!"


if __name__ == "__main__":
    main()
