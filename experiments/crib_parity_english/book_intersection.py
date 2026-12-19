"""H142 の全表と、全位置共通の偶奇分割との積を厳密に数える。"""

import json
from pathlib import Path

import numpy as np

from experiments.book_key_all_alphabets.enumerate_tables import alphabet_batches
from experiments.book_key_all_alphabets.run import ARCHIVE, MAPS, equations, nums
from experiments.crib_parity_english.run import encoded_bits
from k4.data import K4_CIPHERTEXT


def check(h, bits):
    _, cp, kp = MAPS[h["map_id"]]
    c = nums(K4_CIPHERTEXT)[cp]
    key = nums(h["window"])[kp]
    total = fits = 0
    for rank in alphabet_batches(equations(c, key, h["mode"])):
        diff = {"vig": lambda: rank[:, c] - rank[:, key],
                "var": lambda: rank[:, c] + rank[:, key],
                "beau": lambda: rank[:, key] - rank[:, c]}[h["mode"]]() % 26
        inv = np.argsort(rank)
        p = np.take_along_axis(inv, diff, axis=1)
        # 全97字から帰納した各ラベルが一意で、かつ13+13に拡張可能か。
        for text in p:
            odds = set(text[bits == 1])
            evens = set(text[bits == 0])
            if len(odds) <= 13 and len(evens) <= 13 and not odds & evens:
                fits += 1
        total += len(rank)
    return total, fits


if __name__ == "__main__":
    archive = json.loads((ARCHIVE / "stage2_k4_hits_scored.json").read_text())
    bits = encoded_bits(K4_CIPHERTEXT)
    counts = [check(h, bits) for h in archive]
    result = {"models": len(archive), "normalized_tables": sum(x for x, _ in counts),
              "fitting_tables": sum(y for _, y in counts),
              "fitting_models": sum(y > 0 for _, y in counts)}
    Path(__file__).with_name("intersection.json").write_text(json.dumps(result, indent=2) + "\n")
