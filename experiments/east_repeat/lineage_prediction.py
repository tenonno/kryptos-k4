"""Select on BERLINCLOCK, keeping the two EAST blocks out of selection.

Use the K1/K2 key, alphabet and addition convention, with a free starting
phase. Use identity or the pre-existing first/last K3 route restrictions.
Resolve ties by model order: identity first, then catalog order, K1 before
K2, plaintext indexing before ciphertext indexing, then ascending phase.
"""
from pathlib import Path
import json

import numpy as np

from experiments.carter_rk_routes.routes import build_route_catalog
from k4.ciphers import quagmire3_decrypt
from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET as ALPHA
from k4.k123 import K1_KEY, K2_KEY


BC = np.arange(63, 74)
EAST = np.r_[21:25, 30:34]


def models():
    paths = [("identity", list(range(97)))]
    paths.extend((r["name"], r["perm"]) for r in build_route_catalog()["unique_routes"]
                 if r["family"] == "k3_restricted")
    catalog = {}
    for route, path in paths:
        for name, word in [("K1", K1_KEY), ("K2", K2_KEY)]:
            for indexing, ranks in [("plain", range(97)), ("cipher", path)]:
                for phase in range(len(word)):
                    key = tuple(ALPHA.index(word[(i + phase) % len(word)]) for i in ranks)
                    catalog.setdefault((tuple(path), key), (route, name, indexing, phase))
    return catalog


def run():
    catalog = models()
    paths = np.array([p for p, k in catalog], dtype=np.int16)
    keys = np.array([k for p, k in catalog], dtype=np.int16)
    raw = np.array([ALPHA.index(c) for c in K4_CIPHERTEXT])
    bc = np.array([ALPHA.index(c) for c in CRIBS[63]])
    east = np.array([ALPHA.index(c) for c in "EASTEAST"])

    def predict(cipher):
        decoded = (cipher[paths[:, BC]] - keys[:, BC]) % 26
        train = (decoded == bc).sum(axis=1)
        winner = int(train.argmax())
        word = (cipher[paths[winner, EAST]] - keys[winner, EAST]) % 26
        return winner, int(train[winner]), int((train == train.max()).sum()), word

    winner, score, ties, pred = predict(raw)
    hits = int((pred == east).sum())
    label = list(catalog.values())[winner]
    # Reference cipher and route roundtrip. If two models share training
    # predictions they need not resolve to the planted model.
    checks = 0
    for mid, (route, name, indexing, phase) in enumerate(catalog.values()):
        word = K1_KEY if name == "K1" else K2_KEY
        rotated = word[phase:] + word[:phase]
        p = paths[mid]
        routed = "".join(K4_CIPHERTEXT[i] for i in p)
        if indexing == "plain":
            ref = quagmire3_decrypt(routed, rotated, ALPHA)
        else:
            text = quagmire3_decrypt(K4_CIPHERTEXT, rotated, ALPHA)
            ref = "".join(text[i] for i in p)
        assert ref == "".join(ALPHA[x] for x in (raw[p] - keys[mid]) % 26)
        checks += 1
    # Positive control tests selection as well as decryption.
    plain = np.random.default_rng(7324).integers(0, 26, 97)
    plain[BC], plain[EAST] = bc, east
    positive = 0
    for mid in range(len(catalog)):
        cipher = np.empty_like(plain)
        cipher[paths[mid]] = (plain + keys[mid]) % 26
        _, best, _, target = predict(cipher)
        assert best == 11
        positive += int(np.array_equal(target, east))
    rng = np.random.default_rng(2026120711)
    trials = 4999
    exceed = 0
    for _ in range(trials):
        _, _, _, word = predict(rng.permutation(raw))
        exceed += int((word == east).sum() >= hits)
    letters = "".join(ALPHA[x] for x in pred)
    return dict(settings=len(catalog), unique_routes=len(set(p for p, k in catalog)),
                reference_agreements=checks, planted_eight_exact=positive,
                best_BC=score, ties=ties, winner=label, predicted=[letters[:4], letters[4:]],
                EAST_hits=hits, null_trials=trials, null_at_least_observed=exceed,
                null_p=(1 + exceed) / (1 + trials))


if __name__ == "__main__":
    result = json.dumps(run(), indent=2) + "\n"
    Path(__file__).with_name("lineage_prediction.json").write_text(result, encoding="utf-8")
    print(result)
