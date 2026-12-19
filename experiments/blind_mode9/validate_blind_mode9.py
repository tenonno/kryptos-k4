#!/usr/bin/env python3
"""Independent re-encryption and integrity validator for the blind Mode 9 dataset."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

STD_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRYPTOS_ALPHABET = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
WIDTH_PAIRS = {
    7: (7, 8),
    8: (8, 9),
    9: (9, 10),
    10: (10, 11),
}
N = 97


def is_az(s: str) -> bool:
    return all("A" <= ch <= "Z" for ch in s)


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, v in enumerate(perm):
        inv[v] = i
    return inv


def reconstruct_clock(entry: dict) -> list[int]:
    extra_first = bool(entry["extra_first"])
    row_then_col = bool(entry["row_then_col"])
    col_order = entry["col_order"]
    rotations = entry["rotations"]
    invert = bool(entry["invert"])

    assert sorted(col_order) == list(range(24)), "Invalid clock col_order"
    assert len(rotations) == 4 and all(0 <= r < 24 for r in rotations), "Invalid clock rotations"
    if not entry["has_rotations"]:
        assert rotations == [0, 0, 0, 0], "Non-zero rotations when has_rotations is 0"

    offset = 1 if extra_first else 0
    grid: list[int] = []
    if not row_then_col:
        for col in col_order:
            for row in range(4):
                grid.append(row * 24 + ((col + rotations[row]) % 24) + offset)
    else:
        for row in range(4):
            for col in col_order:
                grid.append(row * 24 + ((col + rotations[row]) % 24) + offset)

    f = ([0] + grid) if extra_first else (grid + [96])
    return invert_perm(f) if invert else f


def columnar_seq(n: int, width: int, order: list[int]) -> list[int]:
    assert sorted(order) == list(range(width)), "Invalid columnar order"
    seq: list[int] = []
    for col in order:
        pos = col
        while pos < n:
            seq.append(pos)
            pos += width
    return seq


def reconstruct_columns(entry: dict) -> list[int]:
    w1, w2 = entry["widths"]
    a = columnar_seq(N, w1, entry["order_a"])
    b = columnar_seq(N, w2, entry["order_b"])
    f = [a[b[i]] for i in range(N)]
    return invert_perm(f) if bool(entry["invert"]) else f


def encrypt_independent(
    plaintext: str,
    f: list[int],
    alphabet: str,
    mode: int,
    key: str,
    sub_on_ct: bool,
) -> str:
    pos_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    out = [""] * N
    for i in range(N):
        p = pos_map[plaintext[i]]
        k_idx = (f[i] if sub_on_ct else i) % period
        k = pos_map[key[k_idx]]
        if mode == 0:
            c = (p + k) % 26
        elif mode == 1:
            c = (k - p) % 26
        elif mode == 2:
            c = (p - k) % 26
        else:
            raise AssertionError("Invalid mode")
        out[f[i]] = alphabet[c]
    return "".join(out)


def decrypt_independent(
    ciphertext: str,
    f: list[int],
    alphabet: str,
    mode: int,
    key: str,
    sub_on_ct: bool,
) -> str:
    pos_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    out = [""] * N
    for i in range(N):
        c = pos_map[ciphertext[f[i]]]
        k_idx = (f[i] if sub_on_ct else i) % period
        k = pos_map[key[k_idx]]
        if mode == 0:
            p = (c - k) % 26
        elif mode == 1:
            p = (k - c) % 26
        elif mode == 2:
            p = (c + k) % 26
        else:
            raise AssertionError("Invalid mode")
        out[i] = alphabet[p]
    return "".join(out)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(base_dir: Path) -> None:
    public_path = base_dir / "public.tsv"
    answers_path = base_dir / "answers.json"

    tsv_lines = public_path.read_text(encoding="utf-8").splitlines()
    assert tsv_lines[0] == "id\tciphertext\tcrib", "Invalid TSV header"
    tsv_rows = [line.split("\t") for line in tsv_lines[1:]]
    assert len(tsv_rows) == 30, f"Expected 30 TSV rows, got {len(tsv_rows)}"
    assert all(len(r) == 3 for r in tsv_rows), "Every TSV row must have 3 columns"

    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    assert isinstance(answers, list) and len(answers) == 30, "answers.json must be a list of 30 entries"

    # Cross-check public.tsv vs answers.json
    by_id: dict[str, dict] = {}
    for row, entry in zip(tsv_rows, answers):
        cid, ct, crib = row
        assert entry["id"] == cid, "ID mismatch between public.tsv and answers.json"
        assert entry["ciphertext"] == ct, "Ciphertext mismatch between public.tsv and answers.json"
        assert entry["crib"] == crib, "Crib mismatch between public.tsv and answers.json"
        assert len(ct) == N and is_az(ct), "Invalid ciphertext length/charset"
        assert len(crib) == 24 and is_az(crib), "Invalid crib length/charset"
        assert cid not in by_id, "Duplicate ID"
        by_id[cid] = entry

    assert len(by_id) == 30
    assert len({e["ciphertext"] for e in answers}) == 30, "Duplicate ciphertext found"

    family_counts = Counter(e["family"] for e in answers)
    assert family_counts == {"clock": 10, "columns": 10, "random": 10}, f"Bad counts: {dict(family_counts)}"

    routes_seen: set[tuple[int, ...]] = set()
    plaintexts_seen: set[str] = set()
    forward_ok = 0
    backward_ok = 0
    crib_ok = 0
    negative_ok = 0
    negative_sources: set[str] = set()

    for entry in answers:
        fam = entry["family"]
        if fam == "random":
            assert entry["plaintext"] is None, "Random case must have null plaintext"
            src_id = entry["source_id"]
            assert src_id not in negative_sources, "Negative cases must use distinct planted sources"
            negative_sources.add(src_id)
            src = by_id[src_id]
            assert src["family"] in ("clock", "columns"), "Negative source must be planted"
            assert Counter(entry["ciphertext"]) == Counter(src["ciphertext"]), "Negative not a shuffle of source"
            assert entry["ciphertext"] != src["ciphertext"], "Negative equals source ciphertext"
            assert entry["crib"] == src["crib"], "Negative crib does not match source crib"
            negative_ok += 1
            continue

        pt = entry["plaintext"]
        assert isinstance(pt, str) and len(pt) == N and is_az(pt), "Invalid planted plaintext"
        assert pt not in plaintexts_seen, "Duplicate plaintext"
        plaintexts_seen.add(pt)

        # Verify Mode 9 attainability
        restart = entry["restart"]
        tid = entry["tid"]
        assert 0 <= restart <= 239 and 0 <= tid <= 15, "restart/tid out of Mode 9 bounds"
        expected_alpha_id = (restart >> 1) & 1
        expected_alpha = KRYPTOS_ALPHABET if expected_alpha_id else STD_ALPHABET
        expected_mode = (restart >> 2) % 3
        expected_period = 5 + (restart + tid) % 8
        expected_sub_on_ct = (restart >> 4) & 1
        expected_invert = (restart >> 5) & 1

        assert entry["alphabet_id"] == expected_alpha_id
        assert entry["alphabet"] == expected_alpha
        assert entry["mode"] == expected_mode
        assert entry["period"] == expected_period
        assert len(entry["key"]) == expected_period and is_az(entry["key"])
        assert entry["sub_on_ct"] == expected_sub_on_ct
        assert entry["invert"] == expected_invert

        if fam == "clock":
            assert restart % 2 == 0, "Clock case must have even restart"
            assert entry["has_rotations"] == ((restart >> 3) & 1)
            assert entry["row_then_col"] == ((restart >> 6) & 1)
            assert entry["extra_first"] == ((restart >> 7) & 1)
            f = reconstruct_clock(entry)
        elif fam == "columns":
            assert restart % 2 == 1, "Columns case must have odd restart"
            w_idx = (restart + tid) % 11
            assert w_idx >= 7, "Columns case must have (restart+tid)%11 >= 7"
            assert entry["width_idx"] == w_idx
            assert tuple(entry["widths"]) == WIDTH_PAIRS[w_idx]
            f = reconstruct_columns(entry)
        else:
            raise AssertionError(f"Unknown family: {fam}")

        assert len(f) == N and sorted(f) == list(range(N)), "Route is not a valid bijection"
        routes_seen.add(tuple(f))

        # Independent forward and backward verification
        ct_re = encrypt_independent(
            pt, f, expected_alpha, expected_mode, entry["key"], bool(expected_sub_on_ct)
        )
        assert ct_re == entry["ciphertext"], "Forward re-encryption mismatch"
        forward_ok += 1

        pt_re = decrypt_independent(
            entry["ciphertext"], f, expected_alpha, expected_mode, entry["key"], bool(expected_sub_on_ct)
        )
        assert pt_re == pt, "Backward decryption mismatch"
        backward_ok += 1

        assert entry["crib"] == pt[21:34] + pt[63:74], "Crib mismatch"
        crib_ok += 1

    assert len(routes_seen) == 20, f"Expected 20 unique routes, got {len(routes_seen)}"
    assert len(plaintexts_seen) == 20
    assert forward_ok == 20 and backward_ok == 20 and crib_ok == 20 and negative_ok == 10

    print("VALIDATION_STATUS: PASS")
    print(f"TOTAL_CASES: {len(answers)}")
    print(f"FAMILY_COUNTS: clock={family_counts['clock']}, columns={family_counts['columns']}, random={family_counts['random']}")
    print(f"UNIQUE_ROUTES: {len(routes_seen)}/20")
    print(f"UNIQUE_PLAINTEXTS: {len(plaintexts_seen)}/20")
    print(f"FORWARD_REENCRYPT_OK: {forward_ok}/20")
    print(f"BACKWARD_DECRYPT_OK: {backward_ok}/20")
    print(f"CRIB_MATCH_OK: {crib_ok}/20")
    print(f"NEGATIVE_SHUFFLE_OK: {negative_ok}/10")
    print(f"PUBLIC_TSV_SHA256: {sha256_file(public_path)}")
    print(f"ANSWERS_JSON_SHA256: {sha256_file(answers_path)}")


if __name__ == "__main__":
    validate(Path(__file__).resolve().parent)
