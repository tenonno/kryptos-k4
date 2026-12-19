"""Wilson が印刷した保存表を抽出し、行順の同じ位置を比較する。"""

import argparse
import base64
import hashlib
import json
import random
import re
from html import unescape
from pathlib import Path
from urllib.request import urlopen

from k4.data import CRIB_MASK, K4_CIPHERTEXT, STD_ALPHABET


HERE = Path(__file__).resolve().parent
TARGET = slice(25, 34)
CAPTURES = {
    "20031121165229": "WNKGTT2CWNMZASJOBMCD2A3FT6U2XUUJ",
    "20040813122728": "2LS2K4DNH262TEJMAU5NLFKECWPMXZWL",
    "20050204142453": "IR7A664YPIJLQIJNRV2MVEBB7IXKIPP6",
}


def inspect_capture(stamp, digest, cache):
    url = f"https://web.archive.org/web/{stamp}id_/http://members.aol.com:80/SciRealm/KryptosPart4.html"
    if cache:
        data = (cache / f"k4wil_{stamp}.html").read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            data = response.read()
    if base64.b32encode(hashlib.sha1(data).digest()).decode() != digest:
        raise ValueError(f"保存版のダイジェスト不一致: {stamp}")
    html = re.sub(r"<br\s*/?>", "\n", data.decode("latin1"), flags=re.I)
    visible = unescape(re.sub(r"<[^>]+>", "", html))
    lines = ["".join(line.split()) for line in visible.splitlines() if line.strip()]
    rows = [K4_CIPHERTEXT[i:i + 31] for i in (4, 35, 66)]
    tables = {}
    for i, line in enumerate(lines[:-3]):
        if not line.endswith(K4_CIPHERTEXT[:4]):
            continue
        printed = lines[i + 1:i + 4]
        if any(len(word) != 31 for word in printed):
            continue
        shifts = tuple((row * 2).find(word) for row, word in zip(rows, printed))
        if min(shifts) < 0:
            continue
        text = K4_CIPHERTEXT[:4] + "".join(printed)
        tables[shifts] = {"left_rotations": shifts, **score(text)}
    if (0, 0, 0) not in tables or len(tables) != 2:
        raise ValueError(f"元の並びと折り返し表を識別できない: {stamp}")
    return {
        "url": url, "cdx_digest": digest,
        "has_vane_ne_annotation": bool(re.search(r"VV\s+is\s+NE\b", visible, re.I)),
        "tables": [tables[key] for key in sorted(tables)],
    }


def score(text):
    actual = text[TARGET]
    expected = CRIB_MASK[TARGET]
    return {"window": actual, "matches": sum(a == b for a, b in zip(actual, expected)),
            "full_match": actual == expected}


def rotate_rows(text, shifts):
    parts = [text[:4]]
    for start, shift in zip((4, 35, 66), shifts):
        row = text[start:start + 31]
        shift %= len(row)
        parts.append(row[shift:] + row[:shift])
    return "".join(parts)


def controls(shifts):
    rng = random.Random(136)
    plain = list(rng.choices(STD_ALPHABET, k=len(K4_CIPHERTEXT)))
    plain[TARGET] = CRIB_MASK[TARGET]
    cipher = rotate_rows("".join(plain), [-n for n in shifts])
    shuffled = list(cipher)
    rng.shuffle(shuffled)
    return {"positive": score(rotate_rows(cipher, shifts)),
            "shuffled": score(rotate_rows("".join(shuffled), shifts))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    captures = {s: inspect_capture(s, d, args.cache) for s, d in CAPTURES.items()}
    shifts = captures[next(iter(captures))]["tables"][1]["left_rotations"]
    assert all(item["tables"][1]["left_rotations"] == shifts for item in captures.values())
    result = {"target_positions": [26, 34], "expected": CRIB_MASK[TARGET],
              "captures": captures, "controls": controls(shifts)}
    assert result["controls"]["positive"]["full_match"]
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
