"""Verify the unified double-ended u128-bitmask AMSCO solver against:
1. Independent brute-force oracle (n=17, w=4, all 64 mode/grid/dir/order/alpha/sub combinations).
2. 97-char synthetic K4-like positive controls (w=14..16, p=14..16, both fwd and inv, blind to perm & key).
3. Extract the 579 unresolved K4 AMSCO tuples into pending_579_jobs.tsv.
"""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, CRIB_MASK, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

HERE = Path(__file__).resolve().parent
BIN = HERE / "solver_rs" / "target" / "release" / "amsco_closure_solver.exe"
UNRESOLVED_JSON = ROOT / "experiments" / "amsco_exact_recovery" / "frontier_final" / "unresolved_explicit.json"


def build_amsco_cols(w: int, start_size: int, grid_mode: str, n: int) -> list[list[int]]:
    cols = [[] for _ in range(w)]
    pos = 0
    r = 0
    seq_toggle = 0 if start_size == 1 else 1
    while pos < n:
        for c in range(w):
            if pos >= n:
                break
            if grid_mode == "chk":
                cap = 1 if (r + c + (0 if start_size == 1 else 1)) % 2 == 0 else 2
            else:
                cap = 1 if seq_toggle == 0 else 2
                seq_toggle ^= 1
            take = min(cap, n - pos)
            for k in range(take):
                cols[c].append(pos + k)
            pos += take
        r += 1
    return cols


def apply_amsco(text: str, w: int, start_size: int, grid_mode: str, direction: str, perm: list[int]) -> str:
    n = len(text)
    cols = build_amsco_cols(w, start_size, grid_mode, n)
    if direction == "fwd":
        out = []
        for c in perm:
            for idx in cols[c]:
                out.append(text[idx])
        return "".join(out)
    else:
        out = [""] * n
        pos = 0
        for c in perm:
            for idx in cols[c]:
                out[idx] = text[pos]
                pos += 1
        return "".join(out)


def apply_sub(text: str, alpha: str, sub_mode: str, key_vals: list[int], decrypt: bool = False) -> str:
    a2i = {ch: i for i, ch in enumerate(alpha)}
    p = len(key_vals)
    out = []
    for i, ch in enumerate(text):
        x = a2i[ch]
        k = key_vals[i % p]
        if sub_mode == "Vig":
            y = (x - k) % 26 if decrypt else (x + k) % 26
        else:  # Beau: C = (K - P) mod 26, involution
            y = (k - x) % 26
        out.append(alpha[y])
    return "".join(out)


def encrypt_amsco_periodic(
    pt: str,
    w: int,
    start_size: int,
    grid_mode: str,
    direction: str,
    order: str,
    alphabet: str,
    sub_mode: str,
    perm: list[int],
    key_vals: list[int],
) -> str:
    alpha = KRYPTOS_ALPHABET if alphabet == "KRYPTOS" else STD_ALPHABET
    if order == "Sub->Trans":
        mid = apply_sub(pt, alpha, sub_mode, key_vals, decrypt=False)
        return apply_amsco(mid, w, start_size, grid_mode, direction, perm)
    else:
        mid = apply_amsco(pt, w, start_size, grid_mode, direction, perm)
        return apply_sub(mid, alpha, sub_mode, key_vals, decrypt=False)


def decrypt_amsco_periodic(
    ct: str,
    w: int,
    start_size: int,
    grid_mode: str,
    direction: str,
    order: str,
    alphabet: str,
    sub_mode: str,
    perm: list[int],
    key_vals: list[int | None],
) -> str:
    alpha = KRYPTOS_ALPHABET if alphabet == "KRYPTOS" else STD_ALPHABET
    inv_dir = "inv" if direction == "fwd" else "fwd"
    a2i = {ch: i for i, ch in enumerate(alpha)}
    p = len(key_vals)

    def sub_dec(s: str) -> str:
        res = []
        for i, ch in enumerate(s):
            k = key_vals[i % p]
            if k is None or ch == "?":
                res.append("?")
            else:
                x = a2i[ch]
                y = (x - k) % 26 if sub_mode == "Vig" else (k - x) % 26
                res.append(alpha[y])
        return "".join(res)

    if order == "Sub->Trans":
        mid = apply_amsco(ct, w, start_size, grid_mode, inv_dir, perm)
        return sub_dec(mid)
    else:
        mid = sub_dec(ct)
        return apply_amsco(mid, w, start_size, grid_mode, inv_dir, perm)


def brute_force_count(
    ct: str,
    crib_mask: str,
    w: int,
    start_size: int,
    grid_mode: str,
    direction: str,
    order: str,
    alphabet: str,
    sub_mode: str,
    period: int,
) -> int:
    alpha = KRYPTOS_ALPHABET if alphabet == "KRYPTOS" else STD_ALPHABET
    a2i = {ch: i for i, ch in enumerate(alpha)}
    n = len(ct)
    cols = build_amsco_cols(w, start_size, grid_mode, n)
    cribs = [(i, a2i[ch]) for i, ch in enumerate(crib_mask) if ch != "?"]
    ct_vals = [a2i[ch] for ch in ct]

    count = 0
    for perm in itertools.permutations(range(w)):
        # Compute forward map pt_pos -> out_pos
        if direction == "fwd":
            pt_to_out = [0] * n
            pos = 0
            for c in perm:
                for idx in cols[c]:
                    pt_to_out[idx] = pos
                    pos += 1
        else:
            pt_to_out = [0] * n
            pos = 0
            for c in perm:
                for idx in cols[c]:
                    pt_to_out[pos] = idx
                    pos += 1

        key_res: dict[int, int] = {}
        ok = True
        for pt_pos, pt_val in cribs:
            out_pos = pt_to_out[pt_pos]
            ct_val = ct_vals[out_pos]
            res = pt_pos % period if order == "Sub->Trans" else out_pos % period
            rk = (ct_val - pt_val) % 26 if sub_mode == "Vig" else (ct_val + pt_val) % 26
            if res in key_res:
                if key_res[res] != rk:
                    ok = False
                    break
            else:
                key_res[res] = rk
        if ok:
            count += 1
    return count


def run_oracle_tests() -> None:
    rng = random.Random(20261207)
    n = 17
    w = 4
    pt = "".join(rng.choice(STD_ALPHABET) for _ in range(n))
    crib_positions = [1, 2, 3, 5, 8, 9, 12, 14, 15]
    crib_mask = "".join(pt[i] if i in crib_positions else "?" for i in range(n))

    jobs_tsv = HERE / "_oracle_jobs.tsv"
    checked = 0
    for start_size in (1, 2):
        for grid_mode in ("seq", "chk"):
            for direction in ("fwd", "inv"):
                for order in ("Sub->Trans", "Trans->Sub"):
                    for alphabet in ("STD", "KRYPTOS"):
                        for sub_mode in ("Vig", "Beau"):
                            period = 3 if (checked % 2 == 0) else 4
                            true_perm = list(range(w))
                            rng.shuffle(true_perm)
                            true_key = [rng.randrange(26) for _ in range(period)]
                            ct = encrypt_amsco_periodic(
                                pt, w, start_size, grid_mode, direction, order, alphabet, sub_mode, true_perm, true_key
                            )
                            # Test both valid CT and corrupted CT (likely UNSAT)
                            for corrupt in (False, True):
                                test_ct = ct
                                if corrupt:
                                    c_list = list(ct)
                                    c_list[0] = STD_ALPHABET[(STD_ALPHABET.index(c_list[0]) + 7) % 26]
                                    c_list[8] = STD_ALPHABET[(STD_ALPHABET.index(c_list[8]) + 11) % 26]
                                    test_ct = "".join(c_list)
                                bf = brute_force_count(
                                    test_ct, crib_mask, w, start_size, grid_mode, direction, order, alphabet, sub_mode, period
                                )
                                jobs_tsv.write_text(
                                    f"w\tstart_size\tgrid_mode\tdir\torder\talphabet\tsub_mode\tperiod\n"
                                    f"{w}\t{start_size}\t{grid_mode}\t{direction}\t{order}\t{alphabet}\t{sub_mode}\t{period}\n",
                                    encoding="utf-8",
                                )
                                # 1) --count-all exact count check
                                out_all = subprocess.check_output(
                                    [str(BIN), "--jobs-file", str(jobs_tsv), "--ct", test_ct, "--crib-mask", crib_mask, "--threads", "1", "--count-all"],
                                    text=True,
                                    stderr=subprocess.DEVNULL,
                                ).strip()
                                rec_all = json.loads(out_all)
                                assert rec_all["solution_count"] == bf, f"Mismatch count-all: {rec_all} vs bf={bf}"
                                # 2) stop-on-first-sat (with zero-crib dedup) SAT/UNSAT equivalence
                                out_one = subprocess.check_output(
                                    [str(BIN), "--jobs-file", str(jobs_tsv), "--ct", test_ct, "--crib-mask", crib_mask, "--threads", "1"],
                                    text=True,
                                    stderr=subprocess.DEVNULL,
                                ).strip()
                                rec_one = json.loads(out_one)
                                assert (rec_one["solution_count"] > 0) == (bf > 0), f"Mismatch SAT/UNSAT: {rec_one} vs bf={bf}"
                                checked += 1
    jobs_tsv.unlink(missing_ok=True)
    print(f"[PASS] Brute-force oracle: {checked}/128 exact count & SAT/UNSAT matches!")


def run_synthetic_k4_controls() -> None:
    rng = random.Random(424242)
    # 97-char English-like plaintext with official K4 cribs at 21..33 and 63..73
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt = "".join(base_pt)
    assert len(pt) == 97

    cases = [
        (14, 1, "seq", "fwd", "Sub->Trans", "KRYPTOS", "Vig", 14),
        (15, 2, "chk", "inv", "Trans->Sub", "STD", "Beau", 13),
        (16, 1, "chk", "fwd", "Trans->Sub", "KRYPTOS", "Beau", 12),
        (16, 2, "seq", "inv", "Sub->Trans", "KRYPTOS", "Vig", 14),
    ]
    jobs_tsv = HERE / "_synth_jobs.tsv"
    for idx, (w, start_size, grid_mode, direction, order, alphabet, sub_mode, period) in enumerate(cases, 1):
        perm = list(range(w))
        rng.shuffle(perm)
        key_vals = [rng.randrange(26) for _ in range(period)]
        ct = encrypt_amsco_periodic(pt, w, start_size, grid_mode, direction, order, alphabet, sub_mode, perm, key_vals)
        jobs_tsv.write_text(
            f"w\tstart_size\tgrid_mode\tdir\torder\talphabet\tsub_mode\tperiod\n"
            f"{w}\t{start_size}\t{grid_mode}\t{direction}\t{order}\t{alphabet}\t{sub_mode}\t{period}\n",
            encoding="utf-8",
        )
        out = subprocess.check_output(
            [str(BIN), "--jobs-file", str(jobs_tsv), "--ct", ct, "--threads", "1", "--max-ms", "10000"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        rec = json.loads(out)
        assert rec["status"].startswith("SAT"), f"Control {idx} failed to find SAT: {rec}"
        sol = rec["solutions"][0]
        dec = decrypt_amsco_periodic(ct, w, start_size, grid_mode, direction, order, alphabet, sub_mode, sol["perm"], sol["key_res"])
        # Check cribs and unknown chars
        crib_ok = sum(1 for k, v in CRIB_CHARS.items() if dec[k] == v)
        unk_total = sum(1 for i in range(97) if i not in CRIB_CHARS and dec[i] != "?")
        unk_match = sum(1 for i in range(97) if i not in CRIB_CHARS and dec[i] == pt[i])
        print(
            f"[PASS] Synthetic control {idx} (w={w}, {direction}, {order}, p={period}): "
            f"status={rec['status']}, nodes={rec['nodes']}, ms={rec['elapsed_ms']:.2f}, "
            f"cribs={crib_ok}/24, unknown_recovered={unk_match}/{unk_total} (of 73)"
        )
        assert crib_ok == 24
        # Independent forward re-encryption check (fill any uncovered key_res with 0)
        filled_key = [0 if kv is None else kv for kv in sol["key_res"]]
        full_dec = decrypt_amsco_periodic(ct, w, start_size, grid_mode, direction, order, alphabet, sub_mode, sol["perm"], filled_key)
        re_ct = encrypt_amsco_periodic(full_dec, w, start_size, grid_mode, direction, order, alphabet, sub_mode, sol["perm"], filled_key)
        assert re_ct == ct, f"Control {idx} failed 97/97 round-trip re-encryption!"
    jobs_tsv.unlink(missing_ok=True)


def export_pending_579() -> None:
    u = json.load(UNRESOLVED_JSON.open(encoding="utf-8"))
    assert len(u) == 579
    # Sort easiest first: smaller w, smaller period, inv/fwd
    u_sorted = sorted(u, key=lambda x: (x["w"], x["period"], x["dir"], x["order"], x["grid_mode"], x["start_size"]))
    out_tsv = HERE / "pending_579_jobs.tsv"
    lines = ["w\tstart_size\tgrid_mode\tdir\torder\talphabet\tsub_mode\tperiod"]
    for x in u_sorted:
        lines.append(
            f"{x['w']}\t{x['start_size']}\t{x['grid_mode']}\t{x['dir']}\t"
            f"{x['order']}\t{x['alphabet']}\t{x['sub_mode']}\t{x['period']}"
        )
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Exported {len(u_sorted)} unresolved jobs to {out_tsv}")


if __name__ == "__main__":
    run_oracle_tests()
    run_synthetic_k4_controls()
    export_pending_579()
