"""H127の英文鍵候補から、K4の40字目に許される文字を求める。"""

import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ
from k4.k123 import decrypt_k3_steps
from experiments.running_key_followup.symbolic_routes.verify_and_freeze import (
    decrypt_whole_message, encrypt_whole_message,
)

ARCHIVE = HERE.parent / "gutenberg_rk"
POS = 39
LOG_T = np.load(HERE.parent / "running_key_followup/identification/lm_bigram.npz")["log_T"]
SCORE_PAIRS = [i for i in range(len(K4_CIPHERTEXT)-1)
               if all(j != POS and j not in CRIB_CHARS for j in (i, i+1))]


def read_maps():
    maps = {}
    for line in (ARCHIVE / "maps_92_full.tsv").read_text().splitlines():
        if not line.startswith("#"):
            idx, label, cp, kp = line.split("\t")
            maps[int(idx)] = (label, list(map(int, cp.split(","))), list(map(int, kp.split(","))))
    return maps


def cipher_args(h, maps, alphabet):
    label, cp, _ = maps[h["map_id"]]
    assert label == h["label"]
    _, order, direction = label.split("|")
    return h["window"], cp, order, direction, alphabet, 0, h["mode"]


def verify(ct, h, maps, alphabet):
    assert sorted(alphabet) == list(AZ)
    args = cipher_args(h, maps, alphabet)
    pt = decrypt_whole_message(ct, *args)
    assert all(pt[i] == ch for i, ch in CRIB_CHARS.items())
    assert encrypt_whole_message(pt, *args) == ct
    return pt


def analyze(binary, ct, hits, maps, real=False):
    lines = []
    for h in hits:
        _, cp, kp = maps[h["map_id"]]
        window = h["window"]
        equations = "".join(ct[cp[i]] + p + window[kp[i]] for i,p in sorted(CRIB_CHARS.items()))
        lines.append(f"{h['mode']} {equations} {ct[cp[POS]]}{window[kp[POS]]}")
    output = subprocess.run([binary], input="\n".join(lines)+"\n", capture_output=True,
                            text=True, check=True).stdout.splitlines()
    rows, examples, ranks = [], {}, []
    for idx, (h, line) in enumerate(zip(hits, output, strict=True)):
        if line == "-":
            assert not real
            continue
        base, *answers = line.split()
        letters, unknown = "", ""
        for ch, alpha in zip(AZ, answers, strict=True):
            if alpha == "?":
                unknown += ch
            elif alpha != "-":
                pt = verify(ct, h, maps, alpha)
                assert pt[POS] == ch
                letters += ch
                if ch not in examples:
                    examples[ch] = dict(book=h["book"], offset=h["offset"], map_id=h["map_id"],
                                        label=h["label"], mode=h["mode"], window=h["window"],
                                        alphabet=alpha, d=0, plaintext=pt)
        row = dict(index=idx, possible=letters, unknown=unknown)
        rows.append(row)
        if base != "?":
            pt = verify(ct, h, maps, base)
            assert pt[POS] in letters + unknown
            if real:
                assert base == h["alphabet"] and pt == h["plaintext"]
            score = sum(float(LOG_T[AZ.index(pt[i]), AZ.index(pt[i+1])]) for i in SCORE_PAIRS) / len(SCORE_PAIRS)
            key = (-score, int(h["book"]), h["offset"], h["map_id"], h["mode"])
            ranks.append((key, dict(index=idx, book=h["book"], offset=h["offset"],
                                    map_id=h["map_id"], mode=h["mode"], score=score,
                                    representative=pt[POS], domain=letters, unknown=unknown)))
    counts = dict(q_only=0, q_optional=0, q_impossible=0, unresolved=0)
    for row in rows:
        domain, unknown = row["possible"], row["unknown"]
        if domain == "Q" and not unknown:
            counts["q_only"] += 1
        elif "Q" in domain and len(domain) > 1:
            counts["q_optional"] += 1
        elif "Q" not in domain+unknown and domain:
            counts["q_impossible"] += 1
        else:
            counts["unresolved"] += 1
    return dict(candidate_count=len(hits), counts=counts, rows=rows, examples=examples,
                unknown_queries=sum(len(row["unknown"]) for row in rows),
                masked_top=min(ranks, key=lambda item:item[0])[1] if ranks else None)


def main():
    hits = json.loads((ARCHIVE / "stage2_k4_hits_scored.json").read_text())
    maps = read_maps()
    assert len(hits) == 911
    rng = random.Random(133)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / ("domains.exe" if os.name == "nt" else "domains")
        subprocess.run(["rustc", "--edition=2021", "-O", str(HERE/"domains.rs"),
                        "-o", str(binary)], check=True, cwd=tmp)
        real = analyze(binary, K4_CIPHERTEXT, hits, maps, real=True)
        controls = []
        for ch in "QT":
            idx = rng.randrange(len(hits))
            alphabet = "".join(rng.sample(AZ, 26))
            start = rng.randrange(240)
            pt = list(decrypt_k3_steps()["plaintext"][start:start+97])
            for i, p in CRIB_CHARS.items():
                pt[i] = p
            pt[POS] = ch
            ct = encrypt_whole_message("".join(pt), *cipher_args(hits[idx], maps, alphabet))
            for kind, cipher in [("synthetic", ct), ("shuffle", "".join(rng.sample(K4_CIPHERTEXT,97)))]:
                control = analyze(binary, cipher, hits, maps)
                if kind == "synthetic":
                    planted = next(row for row in control["rows"] if row["index"] == idx)
                    assert ch in planted["possible"]
                control.pop("examples")
                controls.append(dict(kind=kind, ciphertext=cipher,
                                     planted=[idx, ch] if kind == "synthetic" else None, **control))
    data = dict(K4=real, controls=controls, seed=133, scored_pairs=len(SCORE_PAIRS))
    (HERE/"results.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
