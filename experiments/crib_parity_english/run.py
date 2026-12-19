"""公開語から固定した平文文字の偶奇分類を、未知区間の英語で検査。"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ


HERE = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "k4_crib_parity_english"
CORPUS = Path(tempfile.gettempdir()) / "running_key_followup_corpus" / "alpha"
SEGMENTS = [(0, 21), (34, 63), (74, 97)]
UNKNOWN = np.array([i for a, b in SEGMENTS for i in range(a, b)])
POSITIONS = (UNKNOWN + 1) % 2
SIZES = [b - a for a, b in SEGMENTS]


def encoded_bits(cipher):
    letters = np.frombuffer(cipher.encode(), dtype=np.uint8) - 65
    return (letters + np.arange(1, len(cipher) + 1)) % 2


def partitions(labels):
    ones = {ch for ch, bit in labels.items() if bit}
    free = sorted(set(AZ) - labels.keys())
    parts = []
    for choice in itertools.combinations(free, 13 - len(ones)):
        odd = ones.union(choice)
        parts.append([int(letter in odd) for letter in AZ])
    return np.asarray(parts, dtype=np.uint8)


def prepare(parts):
    manifest = json.loads((HERE.parent / "gromark_plaintext_recovery/quadgram_manifest.json").read_text())
    data = []
    for entry in manifest["train_books"]:
        text = (CORPUS / entry["name"]).read_bytes()
        assert len(text) == entry["chars"] and text.isalpha() and text.isupper()
        data.append(text)
    WORK.mkdir(exist_ok=True)
    corpus = b"\n".join(data)
    source = HERE / "train.rs"
    tag = hashlib.sha256(source.read_bytes() + parts.tobytes() + corpus).hexdigest()[:16]
    path = WORK / f"models_{tag}.f64"
    if not path.exists():
        exe = WORK / "train.exe"
        subprocess.run(["rustc", "--edition=2021", "-O", str(source), "-o", str(exe)], check=True)
        (WORK / "corpus").write_bytes(corpus)
        (WORK / "partitions").write_bytes(parts.tobytes())
        pending = path.with_suffix(".partial")
        subprocess.run([exe, WORK / "corpus", WORK / "partitions", pending], check=True)
        pending.replace(path)
    models = np.fromfile(path, dtype="<f8").reshape(len(parts), 254)
    assert np.allclose(np.exp(models[:, ::2]) + np.exp(models[:, 1::2]), 1)
    # Check one arbitrary partition independently by summing all binary n-grams.
    chosen = len(parts) // 2
    counts = np.zeros(254, dtype=np.int64)
    for text in data:
        bits = parts[chosen, np.frombuffer(text, dtype=np.uint8) - 65]
        codes = np.zeros(len(bits), dtype=np.int16)
        for n in range(1, 8):
            if n > 1:
                codes = codes[:-1] << 1
            codes = codes + bits[n - 1:]
            start = 2**n - 2
            counts[start:start + 2**n] += np.bincount(codes, minlength=2**n)
    expected = np.log((counts + .5) / (counts + counts[np.arange(254) ^ 1] + 1))
    assert np.allclose(expected, models[chosen], atol=1e-12, rtol=0)
    return models, hashlib.sha256(corpus).hexdigest()


def features(bits):
    counts = np.zeros((len(bits), 254), dtype=np.float64)
    begin = 0
    batch_indices = np.arange(len(bits))
    for size in SIZES:
        code = np.zeros(len(bits), dtype=np.int32)
        for j in range(size):
            n = min(j + 1, 7)
            code = (code * 2 + bits[:, begin + j]) % 2**n
            counts[batch_indices, 2**n - 2 + code] += 1
        begin += size
    return counts


def likelihood(bits, models):
    values = []
    for i in range(0, len(bits), 256):
        ll = features(bits[i:i + 256]) @ models.T
        largest = ll.max(axis=1, keepdims=True)
        values.extend(largest[:, 0] + np.log(np.exp(ll - largest).mean(axis=1)))
    return np.array(values)


def positives(parts, odd_count, rng):
    books = [np.frombuffer((CORPUS / f"pg{n}.alpha").read_bytes(), dtype=np.uint8) - 65
             for n in (120, 36)]
    examples, draws = [], 0
    while len(examples) < 500:
        book = books[len(examples) % 2]
        start = rng.randrange(len(book) - 96)
        section = book[start + UNKNOWN]
        part = parts[rng.randrange(len(parts))]
        bits = part[section]
        draws += 1
        if np.count_nonzero(bits ^ POSITIONS) == odd_count:
            examples.append(bits)
    return np.array(examples), draws


def summarize(values):
    return {str(q): float(np.quantile(values, q)) for q in (0, .01, .05, .5, .95, .99, 1)}


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--prepare-only", action="store_true")
    prepare_only = args.parse_args().prepare_only
    full_bits = encoded_bits(K4_CIPHERTEXT)
    labels = {}
    for pos, letter in CRIB_CHARS.items():
        assert labels.setdefault(letter, int(full_bits[pos])) == full_bits[pos]
    parts = partitions(labels)
    models, digest = prepare(parts)
    if prepare_only:
        raise SystemExit()
    cipher_odd = full_bits[UNKNOWN] ^ POSITIONS
    rng = np.random.default_rng(143)
    negative = np.array([rng.permutation(cipher_odd) ^ POSITIONS for _ in range(19999)])
    planted, draws = positives(parts, int(cipher_odd.sum()), random.Random(143))
    observed = float(likelihood(full_bits[None, UNKNOWN], models)[0])
    null = np.sort(likelihood(negative, models))
    positive = likelihood(planted, models)
    pvalues = (1 + len(null) - np.searchsorted(null, positive, side="left")) / (len(null) + 1)
    result = {"reference": "https://www.kryptosbot.com/crib-parity", "groups": labels,
              "partitions": len(parts), "train_sha256": digest, "bit_odd_cipher_count": int(cipher_odd.sum()),
              "same_letter_pairs": sum(n * (n - 1) // 2 for n in
                  (list(CRIB_CHARS.values()).count(c) for c in labels)),
              "independent_equalities": len(CRIB_CHARS) - len(labels),
              "score_real": observed, "null": summarize(null), "null_n": len(null),
              "p_upper": float((1 + np.count_nonzero(null >= observed)) / (len(null) + 1)),
              "positive": summarize(positive), "positive_n": len(positive), "positive_draws": draws,
              "power_at_1_percent": int(np.count_nonzero(pvalues <= .01)),
              "power_at_5_percent": int(np.count_nonzero(pvalues <= .05)),
              "conditional_allowed": {i: "".join(c for c in AZ if labels.get(c, full_bits[i-1]) == full_bits[i-1])
                                      for i in (14, 40, 62)}}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
