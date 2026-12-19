"""暗号化を4通り試し、実物の最小距離は既知の矛盾から確認。"""

import json
from pathlib import Path

from experiments.position45_passages.verify import verify
from k4.data import CRIB_CHARS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def bound(small, impose):
    # 36字目は周期16なら68と同じ、9列なら27・72から送る。
    assert CT[35] == CT[67] and CRIB_CHARS[67] == "I"
    assert CRIB_CHARS[26] == CRIB_CHARS[71] == "O"
    possible = [d for d in range(26) if (AZ.index(CT[26]) + 5 * d) % 26 == AZ.index(CT[71])]
    assert possible == [3] and AZ[(AZ.index(CT[26]) + 3) % 26] == CT[35]
    if small:
        assert CT[50:52] == CT[80:82]
        assert CT[1] == CT[19] and 51 % 16 == 19 % 16 and 81 % 16 == 1
        assert not any((2 * d) % 26 == 0 for d in (1, 3, 23, 25))
    if impose:
        assert CRIB_CHARS[23] == CRIB_CHARS[32]
        d = (AZ.index(CT[32]) - AZ.index(CT[23])) % 26
        assert d == 1 and CRIB_CHARS[68] == "N"
        assert AZ[(AZ.index(CT[68]) + d) % 26] != CT[77]
        assert CT[45] == CT[77] and 45 % 16 == 77 % 16
    return 1 + int(small) + int(impose)


def compare(ct, proof, mode):
    verify(ct, mode, proof["nine"])
    verify(ct, "latin", proof["latin"])
    left, right = [proof[k]["plaintext"] for k in ("nine", "latin")]
    return [i for i, (x, y) in enumerate(zip(left, right), 1) if x != y]


def main():
    results = json.loads((HERE / "results.json").read_text("utf8"))
    proofs = json.loads((HERE / "examples.json").read_text("utf8"))
    assert len(results) == 20 and results[0]["cipher"] == CT
    for j, rec in enumerate(results):
        ct = rec["cipher"]
        if rec["truth"]:
            given = rec["truth"]
            assert given["step"] == 13 and given["offset"] == 0
            assert given["direction"] == "forward" and given["first_phase"] == 1
            assert sorted(given["input_order"]) == list(AZ) and given["output_order"] == AZ
            seq = given["plaintext"]
            assert all(seq[i] == x for i, x in CRIB_CHARS.items())
            table = dict(zip(given["input_order"], AZ))
            assert (
                "".join(
                    table[x] if i % 2 == 0 else AZ[(AZ.index(table[x]) + 13) % 26]
                    for i, x in enumerate(seq)
                )
                == ct
            )
            assert all(rec["items"][name]["upper"] == 0 for name in ("nine", "nine_IN"))
        if rec["origin"] in ("both_shuffle", "control", "actual_shuffle"):
            previous = CT if rec["origin"] == "actual_shuffle" else results[j - 1]["cipher"]
            assert sorted(previous) == sorted(ct)
            assert all(previous[i] == ct[i] for i in [*CRIB_CHARS, 44, 45, 92, 93])
        for label, entry in rec["items"].items():
            key = f"{j}_{label}"
            if entry["status"] == "contradiction":
                assert j and key not in proofs
                continue
            proof = proofs.pop(key)
            mode = label.split("_")[0]
            diff = compare(ct, proof, mode)
            assert diff == entry["diff"] and len(diff) == entry["lower"] == entry["upper"]
            if label.endswith("_IN"):
                for item in proof.values():
                    assert item["plaintext"][44:46] == item["plaintext"][92:94] == "IN"
            if not j:
                assert bound(mode == "small", label.endswith("_IN")) == len(diff)
                print(label, diff)
    assert not proofs


if __name__ == "__main__":
    main()
