#!/usr/bin/env python3
"""Standalone Independent Witness Verifier for experiments/q3_199_letter_domains/.

Pure Python standard library + k4.data only (zero CP-SAT imports, zero shared cipher code).
Independently loads:
  - witness_pool.jsonl
  - evidence_map.json
  - transpositions_bank.tsv
and verifies:
  1. Every witness in witness_pool.jsonl has a valid 26-letter bijective alphabet,
     satisfies all 24 official K4 cribs (EASTNORTHEAST at 22..34, BERLINCLOCK at 64..74),
     and independently forward re-encrypts all 97/97 characters to exact K4_CIPHERTEXT.
  2. Every (pos_1based, letter) entry in evidence_map.json points to a verified witness
     whose decrypted plaintext at pos_1based equals `letter`.
  3. Reports exact counts of verified positions (all 26 letters) and pairs (out of 73 x 26 = 1,898).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET

HERE = Path(__file__).resolve().parent
TRANS_BANK = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"


def independent_forward_encrypt(
    pt: str, alphabet: str, primer: str, perm: list[int], direction: str, lag: int, mode: str
) -> str:
    assert len(pt) == 97 and len(alphabet) == 26 and len(set(alphabet)) == 26
    assert len(primer) == lag and len(perm) == 97
    pos_of = {ch: i for i, ch in enumerate(alphabet)}
    mid = [pt[perm[j]] for j in range(97)]
    ct = [""] * 97
    if direction == "fwd":
        for j in range(97):
            k_ch = primer[j] if j < lag else ct[j - lag]
            a, b = pos_of[mid[j]], pos_of[k_ch]
            c = (a + b) % 26 if mode == "Vig" else ((b - a) % 26 if mode == "Beau" else (a - b) % 26)
            ct[j] = alphabet[c]
    elif direction == "rev":
        for j in range(96, -1, -1):
            k_ch = primer[j - (97 - lag)] if j >= 97 - lag else ct[j + lag]
            a, b = pos_of[mid[j]], pos_of[k_ch]
            c = (a + b) % 26 if mode == "Vig" else ((b - a) % 26 if mode == "Beau" else (a - b) % 26)
            ct[j] = alphabet[c]
    else:
        raise ValueError(direction)
    return "".join(ct)


def main() -> None:
    witnesses: dict[int, dict] = {}
    needed_trans: set[str] = set()
    for line in (HERE / "witness_pool.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        w = json.loads(line)
        witnesses[w["witness_id"]] = w
        needed_trans.add(w["trans"])

    trans_map: dict[str, list[int]] = {}
    with open(TRANS_BANK, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            name, vals = line.strip().split("\t")
            if name in needed_trans:
                trans_map[name] = [int(x) for x in vals.split(",")]

    # 1. Verify every witness independently (97/97 re-encryption + 24/24 cribs)
    for wid, w in sorted(witnesses.items()):
        pt = w["pt"]
        assert all(pt[p] == ch for p, ch in CRIB_CHARS.items()), f"Crib mismatch in witness {wid}!"
        ct_re = independent_forward_encrypt(
            pt, w["alphabet"], w["primer"], trans_map[w["trans"]], w["dir"], w["lag"], w["mode"]
        )
        assert ct_re == K4_CIPHERTEXT, f"97/97 re-encryption mismatch in witness {wid}!"

    # 2. Verify every (pos_1based, letter) in evidence_map.json
    ev = json.loads((HERE / "evidence_map.json").read_text(encoding="utf-8"))
    unk_pos_1 = [i + 1 for i in range(97) if i not in CRIB_CHARS]
    assert len(unk_pos_1) == 73
    verified_pairs = 0
    full_26_positions = 0
    for p1 in unk_pos_1:
        pmap = ev[str(p1)]
        cnt = 0
        for ch in STD_ALPHABET:
            if ch in pmap:
                wid = pmap[ch]
                assert witnesses[wid]["pt"][p1 - 1] == ch, f"Evidence mismatch at pos {p1} letter {ch}!"
                verified_pairs += 1
                cnt += 1
        if cnt == 26:
            full_26_positions += 1

    print(
        f"INDEPENDENT VERIFICATION PASSED: "
        f"{len(witnesses)}/{len(witnesses)} witnesses 97/97 re-encrypted & 24/24 cribs exact; "
        f"{verified_pairs}/1898 (pos, letter) pairs verified; "
        f"{full_26_positions}/73 unknown positions proven all-26-letters POSSIBLE."
    )


if __name__ == "__main__":
    main()
