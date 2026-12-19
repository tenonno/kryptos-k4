#!/usr/bin/env python3
"""
Independent verifier for the Column-Only Extended Calibration dataset.

Independently re-implements:
- Irregular columnar transposition and double-columnar composition + inversion
- Periodic substitution (STD/KRYPTOS x Vigenere/Beaufort/Variant x Tr->Sub / Sub->Tr)
- Forward re-encryption and backward decryption round-trips
- Crib alignment at exact positions [21..34) + [63..74)
- Uniqueness of plaintexts, routes, ciphertexts, and zero overlap with blind_mode9
- Paired shuffled null integrity (exact multiset match, non-identity, identical crib)
- Natural English score audit via the Rust engine's `--score-only` mode
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import subprocess
from collections import Counter
from pathlib import Path

N = 97
STD = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRY = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
WIDTH_PAIRS = [(7, 8), (8, 9), (9, 10), (10, 11)]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def is_az(s: str) -> bool:
    return all("A" <= ch <= "Z" for ch in s)


def indep_columnar(width: int, order: list[int]) -> list[int]:
    assert sorted(order) == list(range(width))
    full_rows, rem = divmod(N, width)
    out = []
    for col in order:
        col_len = full_rows + (1 if col < rem else 0)
        for row in range(col_len):
            out.append(row * width + col)
    assert len(out) == N
    return out


def indep_route(widths: list[int], oa: list[int], ob: list[int], invert: bool) -> list[int]:
    p1 = indep_columnar(widths[0], oa)
    p2 = indep_columnar(widths[1], ob)
    comp = [p1[p2[i]] for i in range(N)]
    if not invert:
        return comp
    inv = [0] * N
    for i, v in enumerate(comp):
        inv[v] = i
    return inv


def indep_encrypt(pt: str, route: list[int], alpha: str, mode: int, key: str, sub_on_ct: bool) -> str:
    p = len(key)
    ct = ["?"] * N
    for i in range(N):
        pv = alpha.index(pt[i])
        kv = alpha.index(key[(route[i] if sub_on_ct else i) % p])
        if mode == 0:
            cv = (pv + kv) % 26
        elif mode == 1:
            cv = (kv - pv) % 26
        elif mode == 2:
            cv = (pv - kv) % 26
        else:
            raise AssertionError(mode)
        ct[route[i]] = alpha[cv]
    return "".join(ct)


def indep_decrypt(ct: str, route: list[int], alpha: str, mode: int, key: str, sub_on_ct: bool) -> str:
    p = len(key)
    pt = ["?"] * N
    for i in range(N):
        cv = alpha.index(ct[route[i]])
        kv = alpha.index(key[(route[i] if sub_on_ct else i) % p])
        if mode == 0:
            pv = (cv - kv) % 26
        elif mode == 1:
            pv = (kv - cv) % 26
        elif mode == 2:
            pv = (cv + kv) % 26
        else:
            raise AssertionError(mode)
        pt[i] = alpha[pv]
    return "".join(pt)


def unseen_key_slots(route: list[int], period: int, sub_on_ct: bool) -> list[int]:
    crib_positions = list(range(21, 34)) + list(range(63, 74))
    seen = {(route[pos] if sub_on_ct else pos) % period for pos in crib_positions}
    return [r for r in range(period) if r not in seen]


def main() -> None:
    base = Path(__file__).resolve().parent
    data_dir = base / "dataset"
    public_path = data_dir / "public.tsv"
    truth_path = data_dir / "truth.json"
    order_path = data_dir / "trial_order.json"

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    order = json.loads(order_path.read_text(encoding="utf-8"))

    with public_path.open(encoding="utf-8", newline="") as f:
        pub_rows = list(csv.DictReader(f, delimiter="\t"))

    pairs = truth["pairs"]
    assert len(pairs) == 80, len(pairs)
    assert len(pub_rows) == 160, len(pub_rows)
    assert len(order["trial_order"]) == 80 and len(set(order["trial_order"])) == 80

    bm9_gen = base.parent / "blind_mode9" / "generate_blind_mode9.py"
    bm9_text = bm9_gen.read_text(encoding="utf-8") if bm9_gen.exists() else ""

    pub_by_id = {r["case_id"]: r for r in pub_rows}
    assert len(pub_by_id) == 160

    seen_pts = set()
    seen_routes = set()
    seen_cts = set()
    width_counts = Counter()
    unseen_slot_cases = 0

    for pr in pairs:
        pos = pr["positive"]
        nul = pr["null"]

        # Public TSV cross-check
        assert pub_by_id[pos["id"]]["ciphertext"] == pos["ciphertext"]
        assert pub_by_id[pos["id"]]["crib"] == pos["crib"]
        assert pub_by_id[pos["id"]]["pair_id"] == pr["pair_id"]
        assert pub_by_id[nul["id"]]["ciphertext"] == nul["ciphertext"]
        assert pub_by_id[nul["id"]]["crib"] == nul["crib"]
        assert pub_by_id[nul["id"]]["pair_id"] == pr["pair_id"]

        pt = pos["plaintext"]
        assert len(pt) == N and is_az(pt)
        assert pt not in seen_pts
        assert pt not in bm9_text
        seen_pts.add(pt)

        assert pos["crib"] == pt[21:34] + pt[63:74]
        assert tuple(pos["widths"]) == WIDTH_PAIRS[pos["width_idx"]]
        width_counts[tuple(pos["widths"])] += 1

        alpha = KRY if pos["use_kry"] else STD
        assert pos["alphabet"] == alpha
        assert 5 <= pos["period"] <= 12 and len(pos["key"]) == pos["period"] and is_az(pos["key"])

        route = indep_route(pos["widths"], pos["order_a"], pos["order_b"], pos["invert"])
        assert len(route) == N and sorted(route) == list(range(N))
        assert tuple(route) not in seen_routes
        seen_routes.add(tuple(route))

        ct_re = indep_encrypt(pt, route, alpha, pos["mode"], pos["key"], pos["sub_on_ct"])
        assert ct_re == pos["ciphertext"], f"Encrypt mismatch on {pos['id']}"
        pt_re = indep_decrypt(pos["ciphertext"], route, alpha, pos["mode"], pos["key"], pos["sub_on_ct"])
        assert pt_re == pt, f"Decrypt mismatch on {pos['id']}"

        assert pos["ciphertext"] not in seen_cts
        seen_cts.add(pos["ciphertext"])

        # Null control verification
        assert nul["plaintext"] is None
        assert nul["source_id"] == pos["id"]
        assert nul["crib"] == pos["crib"]
        assert nul["ciphertext"] != pos["ciphertext"]
        assert Counter(nul["ciphertext"]) == Counter(pos["ciphertext"])
        assert nul["ciphertext"] not in seen_cts
        seen_cts.add(nul["ciphertext"])

        slots = unseen_key_slots(route, pos["period"], pos["sub_on_ct"])
        if slots:
            unseen_slot_cases += 1

    assert dict(width_counts) == {(7, 8): 20, (8, 9): 20, (9, 10): 20, (10, 11): 20}, width_counts

    # Audit natural English scores on all 80 ground-truth plaintexts using Rust --score-only
    exe = Path(os.environ["TEMP"]) / "col_cal_build" / "col_only_sa.exe"
    score_summary = None
    if exe.exists():
        lines = [f"{pr['positive']['plaintext']} {pr['positive']['crib']}" for pr in pairs]
        out = subprocess.check_output([str(exe), "--score-only"], input="\n".join(lines) + "\n", text=True)
        bg97s, ioc97s, e97s, bg73s, ioc73s, eng73s = [], [], [], [], [], []
        for row in out.strip().splitlines():
            sc, bg97, ioc97, e97, bg73, ioc73, eng73 = map(float, row.split())
            assert int(sc) == 24
            bg97s.append(bg97)
            ioc97s.append(ioc97)
            e97s.append(e97)
            bg73s.append(bg73)
            ioc73s.append(ioc73)
            eng73s.append(eng73)
        score_summary = {
            "bg97_mean": statistics.mean(bg97s),
            "bg97_range": [min(bg97s), max(bg97s)],
            "ioc97_mean": statistics.mean(ioc97s),
            "ioc97_range": [min(ioc97s), max(ioc97s)],
            "bg73_mean": statistics.mean(bg73s),
            "bg73_range": [min(bg73s), max(bg73s)],
            "ioc73_mean": statistics.mean(ioc73s),
            "ioc73_range": [min(ioc73s), max(ioc73s)],
            "eng73_mean": statistics.mean(eng73s),
            "eng73_range": [min(eng73s), max(eng73s)],
            "true_pass_fixed_eng73": sum(
                (b > -6.15 and i > 0.050 and e >= 38.0) for b, i, e in zip(bg73s, ioc73s, eng73s)
            ),
        }

    report = {
        "status": "PASS",
        "num_pairs": len(pairs),
        "num_cases": len(pub_rows),
        "width_pair_counts": {f"{k[0]}x{k[1]}": v for k, v in sorted(width_counts.items())},
        "unique_plaintexts": len(seen_pts),
        "unique_routes": len(seen_routes),
        "unique_ciphertexts": len(seen_cts),
        "positives_with_unseen_key_slots": unseen_slot_cases,
        "hashes": {
            "public_tsv": sha256_file(public_path),
            "truth_json": sha256_file(truth_path),
            "trial_order_json": sha256_file(order_path),
        },
        "plaintext_english_audit": score_summary,
    }
    (data_dir / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
