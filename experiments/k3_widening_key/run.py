"""K3 の左上を行ごとに広げて得た鍵を、K4 の別々の公開区間で照合。"""

import json
from pathlib import Path
import random

from k4.ciphers import quagmire3_decrypt
from k4.data import CRIBS, CRIB_MASK, K4_CIPHERTEXT, KRYPTOS_ALPHABET, check_cribs
from k4.k123 import decrypt_k3_steps


HERE = Path(__file__).resolve().parent
FIRST, SECOND = sorted(CRIBS)
ALPHABET = KRYPTOS_ALPHABET


def extract_key():
    steps = decrypt_k3_steps()
    rows = steps["steps"][0]["grid"]
    assert (len(rows), {len(row) for row in rows}) == (14, {24})
    assert "WIDENINGTHEHOLEALITTLE" in steps["plaintext"]
    pieces = ["".join(cell["ch"] for cell in row[:width])
              for width, row in enumerate(rows, 1)]
    return "".join(pieces)[:len(K4_CIPHERTEXT)]


def predict(cipher, key):
    # 1マスだけを採点して、表の基準を決定する。
    indicators = [letter for letter in ALPHABET
                  if quagmire3_decrypt(cipher[FIRST], key[FIRST], ALPHABET, letter)
                  == CRIBS[FIRST][0]]
    indicator, = indicators
    return indicator, quagmire3_decrypt(cipher, key, ALPHABET, indicator)


def encrypt(plain, key, indicator):
    # 復号側の関数は使わず、各行の平文の基準位置に鍵文字が来る表を作る。
    rows = {}
    for position, letter in enumerate(ALPHABET):
        row = ALPHABET[position:] + ALPHABET[:position]
        origin = ALPHABET.index(indicator)
        if origin:
            row = row[-origin:] + row[:-origin]
        assert row[origin] == letter
        rows[letter] = row
    return "".join(rows[k][ALPHABET.index(p)] for p, k in zip(plain, key, strict=True))


def evaluate(cipher, key):
    indicator, candidate = predict(cipher, key)
    assert encrypt(candidate, key, indicator) == cipher
    matches = []
    for start, target in [(FIRST + 1, CRIBS[FIRST][1:]), (SECOND, CRIBS[SECOND])]:
        out = candidate[start:start + len(target)]
        matches.append({"start": start + 1, "prediction": out, "expected": target,
                        "matched": sum(a == b for a, b in zip(out, target, strict=True))})
    survived = all(item["prediction"] == item["expected"] for item in matches)
    assert survived == (check_cribs(candidate)[0] == sum(map(len, CRIBS.values())))
    return {"indicator": indicator, "candidate": candidate, "holdouts": matches,
            "survived": survived}


if __name__ == "__main__":
    key = extract_key()
    result = evaluate(K4_CIPHERTEXT, key)
    rng = random.Random(141)
    controls = []
    for secret in ALPHABET:
        message = "".join(rng.choice(ALPHABET) if c == "?" else c for c in CRIB_MASK)
        planted = evaluate(encrypt(message, key, secret), key)
        assert planted["survived"] and planted["candidate"] == message
        assert planted["indicator"] == secret
        shuffled = evaluate("".join(rng.sample(K4_CIPHERTEXT, len(K4_CIPHERTEXT))), key)
        controls.append({"full_recovery": planted["candidate"] == message,
                         "shuffled_survived": shuffled["survived"]})
    output = {"k3_grid": [14, 24], "key": key, "alphabet": ALPHABET, "key_offset": 0,
              "direction": "rows top down, left to right; Quagmire III decrypt",
              "calibration_position": FIRST + 1, "result": result, "controls_each": len(controls),
              "positive_recovered": sum(c["full_recovery"] for c in controls),
              "negative_survived": sum(c["shuffled_survived"] for c in controls)}
    (HERE / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
