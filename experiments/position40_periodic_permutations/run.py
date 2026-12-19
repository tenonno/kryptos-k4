"""周期ごとの40字目の厳密な文字集合と独立検算。"""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, STD_ALPHABET as AZ

TARGET = 39
N = len(K4_CIPHERTEXT)


def partial_key(ct, known, period):
    """Map ciphertext to plaintext in each phase, rejecting non-injective assignments."""
    rows = [{} for _ in range(period)]
    for i, p in known.items():
        row = rows[i % period]
        c = ct[i]
        if c in row:
            if row[c] != p:
                return None
        elif p in row.values():
            return None
        else:
            row[c] = p
    return rows


def domain(ct, pos, rows):
    row = rows[pos % len(rows)]
    if ct[pos] in row:
        return row[ct[pos]]
    return "".join(ch for ch in AZ if ch not in row.values())


def forward_encrypt(pt, alphabets):
    return "".join(alphabets[i % len(alphabets)][AZ.index(ch)] for i, ch in enumerate(pt))


def make_witness(ct, period, letter):
    rows = partial_key(ct, {**CRIB_CHARS, TARGET: letter}, period)
    enc = []
    for row in rows:
        unused_ct = [ch for ch in AZ if ch not in row]
        unused_pt = [ch for ch in AZ if ch not in row.values()]
        row.update(zip(unused_ct, unused_pt, strict=True))
        inverse = {p: c for c, p in row.items()}
        enc.append("".join(inverse[p] for p in AZ))
    pt = "".join(rows[i % period][c] for i, c in enumerate(ct))
    assert pt[TARGET] == letter and all(pt[i] == p for i, p in CRIB_CHARS.items())
    assert forward_encrypt(pt, enc) == ct
    return dict(period=period, phase_at_position_1=0, order="forward",
                plain_alphabet=AZ, cipher_alphabets=enc, plaintext=pt)


def analyze(ct):
    domains = {}
    for p in range(1, N+1):
        rows = partial_key(ct, CRIB_CHARS, p)
        if rows is not None:
            domains[p] = domain(ct, TARGET, rows)
    start = min(CRIBS)
    training = {start+i: ch for i, ch in enumerate(CRIBS[start])}
    for p in range(1, N+1):
        rows = partial_key(ct, training, p)
        if rows is not None:
            break
    held = {i+1: domain(ct, i, rows) for i in CRIB_CHARS if i not in training}
    predictions = {i: letters for i, letters in held.items() if len(letters) == 1}
    counts = Counter("forced_B" if letters == "B" else "optional_B" if "B" in letters
                     else "impossible_B" for letters in domains.values())
    return dict(domains=domains, counts=counts, min_public=min(domains),
                min_B=min(p for p, letters in domains.items() if "B" in letters),
                holdout=dict(period=p, predictions=predictions,
                             correct=sum(ch == CRIB_CHARS[i-1] for i,ch in predictions.items()),
                             position40=domain(ct, TARGET, rows)))


def check_with_collisions(ct, domains):
    # A forbidden period divides the distance of two incompatible known pairs.
    for ch in AZ:
        known = {**CRIB_CHARS, TARGET: ch}
        distances = {abs(i-j) for i, j in combinations(known, 2)
                     if (ct[i] == ct[j]) != (known[i] == known[j])}
        for p in range(1, N+1):
            assert all(d % p for d in distances) == (ch in domains.get(p, ""))


def main():
    actual = analyze(K4_CIPHERTEXT)
    check_with_collisions(K4_CIPHERTEXT, actual["domains"])
    actual["witnesses"] = {
        ch: make_witness(K4_CIPHERTEXT, min(p for p, s in actual["domains"].items() if ch in s), ch)
        for ch in AZ
    }
    rng = random.Random(134)
    controls = []
    for target in AZ*2:
        true_period = rng.randint(2, 26)
        alphabets = ["".join(rng.sample(AZ, 26)) for _ in range(true_period)]
        pt = [rng.choice(AZ) for _ in range(N)]
        for i, ch in CRIB_CHARS.items():
            pt[i] = ch
        pt[TARGET] = target
        synthetic = forward_encrypt(pt, alphabets)
        for kind, ct in [("synthetic", synthetic), ("shuffle", "".join(rng.sample(K4_CIPHERTEXT,N)))]:
            result = analyze(ct)
            if kind == "synthetic":
                true_domain = result["domains"][true_period]
                assert target in true_domain
            del result["domains"]
            controls.append(dict(kind=kind, planted=[true_period, target, true_domain]
                                 if kind == "synthetic" else None, **result))
    (HERE/"results.json").write_text(json.dumps(dict(K4=actual, controls=controls, seed=134),
                                                indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
