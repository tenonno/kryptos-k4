"""Verify amsco_inv_window against brute-force oracle + 97-char synthetic controls,
then extract remaining 303 inv jobs and 16 fwd jobs from pass 1."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, STD_ALPHABET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_and_prepare import brute_force_count, decrypt_amsco_periodic, encrypt_amsco_periodic

INV_BIN = HERE / "inv_window_rs" / "target" / "release" / "amsco_inv_window.exe"


def run_inv_oracle() -> None:
    rng = random.Random(998877)
    n = 30
    w = 5
    pt = "".join(rng.choice(STD_ALPHABET) for _ in range(n))
    # Two separated crib intervals: [5..9] and [20..24] (gap = 11 > max_col_len ~7)
    crib_mask = "".join(pt[i] if (5 <= i <= 9 or 20 <= i <= 24) else "?" for i in range(n))
    jobs_tsv = HERE / "_inv_oracle.tsv"
    checked = 0
    for start_size in (1, 2):
        for grid_mode in ("seq", "chk"):
            for order in ("Sub->Trans", "Trans->Sub"):
                for alphabet in ("STD", "KRYPTOS"):
                    for sub_mode in ("Vig", "Beau"):
                        period = 4 if (checked % 2 == 0) else 5
                        true_perm = list(range(w))
                        rng.shuffle(true_perm)
                        true_key = [rng.randrange(26) for _ in range(period)]
                        ct = encrypt_amsco_periodic(
                            pt, w, start_size, grid_mode, "inv", order, alphabet, sub_mode, true_perm, true_key
                        )
                        for corrupt in (False, True):
                            test_ct = ct
                            if corrupt:
                                cl = list(ct)
                                cl[2] = STD_ALPHABET[(STD_ALPHABET.index(cl[2]) + 5) % 26]
                                cl[15] = STD_ALPHABET[(STD_ALPHABET.index(cl[15]) + 9) % 26]
                                test_ct = "".join(cl)
                            bf = brute_force_count(
                                test_ct, crib_mask, w, start_size, grid_mode, "inv", order, alphabet, sub_mode, period
                            )
                            jobs_tsv.write_text(
                                f"w\tstart_size\tgrid_mode\tdir\torder\talphabet\tsub_mode\tperiod\n"
                                f"{w}\t{start_size}\t{grid_mode}\tinv\t{order}\t{alphabet}\t{sub_mode}\t{period}\n",
                                encoding="utf-8",
                            )
                            out = subprocess.check_output(
                                [
                                    str(INV_BIN),
                                    "--jobs-file", str(jobs_tsv),
                                    "--ct", test_ct,
                                    "--crib-mask", crib_mask,
                                    "--c1", "5:9",
                                    "--c2", "20:24",
                                    "--threads", "1",
                                ],
                                text=True,
                                stderr=subprocess.DEVNULL,
                            ).strip()
                            rec = json.loads(out)
                            assert (rec["solution_count"] > 0) == (bf > 0), f"Mismatch: {rec} vs bf={bf}"
                            checked += 1
    jobs_tsv.unlink(missing_ok=True)
    print(f"[PASS] inv_window brute-force oracle: {checked}/64 exact SAT/UNSAT matches!")


def run_inv_synthetic() -> None:
    rng = random.Random(123456)
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt = "".join(base_pt)
    cases = [
        (13, 1, "seq", "Sub->Trans", "KRYPTOS", "Vig", 15),
        (14, 2, "chk", "Trans->Sub", "STD", "Beau", 16),
        (15, 1, "chk", "Sub->Trans", "STD", "Vig", 16),
        (16, 2, "seq", "Trans->Sub", "KRYPTOS", "Beau", 16),
    ]
    jobs_tsv = HERE / "_inv_synth.tsv"
    for idx, (w, start_size, grid_mode, order, alphabet, sub_mode, period) in enumerate(cases, 1):
        perm = list(range(w))
        rng.shuffle(perm)
        key_vals = [rng.randrange(26) for _ in range(period)]
        ct = encrypt_amsco_periodic(pt, w, start_size, grid_mode, "inv", order, alphabet, sub_mode, perm, key_vals)
        jobs_tsv.write_text(
            f"w\tstart_size\tgrid_mode\tdir\torder\talphabet\tsub_mode\tperiod\n"
            f"{w}\t{start_size}\t{grid_mode}\tinv\t{order}\t{alphabet}\t{sub_mode}\t{period}\n",
            encoding="utf-8",
        )
        out = subprocess.check_output(
            [str(INV_BIN), "--jobs-file", str(jobs_tsv), "--ct", ct, "--threads", "1"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        rec = json.loads(out)
        assert rec["status"] == "SAT_FIRST", f"Failed inv control {idx}: {rec}"
        sol = rec["solutions"][0]
        assert sorted(sol["perm"]) == list(range(w))
        filled_key = [0 if kv is None else kv for kv in sol["key_res"]]
        dec = decrypt_amsco_periodic(ct, w, start_size, grid_mode, "inv", order, alphabet, sub_mode, sol["perm"], filled_key)
        crib_ok = sum(1 for k, v in CRIB_CHARS.items() if dec[k] == v)
        re_ct = encrypt_amsco_periodic(dec, w, start_size, grid_mode, "inv", order, alphabet, sub_mode, sol["perm"], filled_key)
        assert crib_ok == 24 and re_ct == ct
        print(
            f"[PASS] inv_window synthetic {idx} (w={w}, p={period}, {order}): "
            f"nodes={rec['nodes']}, ms={rec['elapsed_ms']:.2f}, cribs=24/24, re_ct=97/97"
        )
    jobs_tsv.unlink(missing_ok=True)


def split_remaining_pass1() -> None:
    recs = [json.loads(line) for line in (HERE / "checkpoints_pass1.jsonl").open(encoding="utf-8")]
    inv_rem = [r for r in recs if r["status"] == "UNKNOWN" and r["dir"] == "inv"]
    fwd_rem = [r for r in recs if r["status"] == "UNKNOWN" and r["dir"] == "fwd"]
    header = "w\tstart_size\tgrid_mode\tdir\torder\talphabet\tsub_mode\tperiod"
    for name, items in [("remaining_303_inv.tsv", inv_rem), ("remaining_16_fwd.tsv", fwd_rem)]:
        lines = [header]
        for x in items:
            lines.append(
                f"{x['w']}\t{x['start_size']}\t{x['grid_mode']}\t{x['dir']}\t"
                f"{x['order']}\t{x['alphabet']}\t{x['sub_mode']}\t{x['period']}"
            )
        (HERE / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {len(items)} jobs to {HERE / name}")


if __name__ == "__main__":
    run_inv_oracle()
    run_inv_synthetic()
    split_remaining_pass1()
