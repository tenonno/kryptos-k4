"""掲載図の回転量と、MIST だけを条件とした回転の自由度を照合する。"""

import argparse
import itertools
import json
from pathlib import Path
import random

from experiments.wilson_ne_diagonal.run import get_boards
from k4.data import K4_CIPHERTEXT


HERE = Path(__file__).resolve().parent
TARGET = "MIST"


def left(row, shift):
    shift %= len(row)
    return row[shift:] + row[:shift]


def align(rows, col):
    options = [[i for i in range(len(row)) if left(row, i)[col] == char]
               for row, char in zip(rows, TARGET[-2::-1], strict=True)]
    return list(itertools.product(*options))


def inspect(boards):
    orig, final = boards["compass"], boards["wrapped"]
    col = orig[11].index("RVQQ") + 1
    assert orig[11][col] == orig[10][col + 1] == "V"
    assert orig[10][col] == final[10][col] == TARGET[-1]
    assert orig[10][col + 1:col + 7] == "VDOHW?"
    assert final[10][col + 1:col + 7] == "CANDLE"
    rows = orig[11:]
    assert K4_CIPHERTEXT == orig[10][-4:] + "".join(rows)
    assert "".join(row[col] for row in final[10:][::-1]) == TARGET
    choices = align(rows, col)
    printed = [choice for choice in choices
               if [left(row, i) for row, i in zip(rows, choice, strict=True)] == final[11:]]
    assert len(printed) == 1
    return {"column": col + 1, "before": "".join(row[col] for row in orig[10:][::-1]),
            "after": TARGET, "possible": choices, "printed": printed[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    stamps = ["20040813122728", "20050204142453"]
    captures = {s: inspect(get_boards(s, args.cache)) for s in stamps}
    result = captures[stamps[0]]
    assert result == captures[stamps[1]]
    col = result["column"] - 1
    rng = random.Random(140)
    # 掲載配置を回転して出発盤を合成。列合わせ側には戻し量を渡さない。
    planted = [rng.randrange(31) for _ in range(3)]
    rows = [K4_CIPHERTEXT[i:i + 31] for i in (4, 35, 66)]
    synthetic = [left(row, printed - shift)
                 for row, printed, shift in zip(rows, result["printed"], planted, strict=True)]
    recovered = align(synthetic, col)
    assert tuple(planted) in recovered
    shuffled = ["".join(rng.sample(row, len(row))) for row in synthetic]
    payload = {"captures": captures, "controls": {"planted_recovered": True,
               "synthetic_count": len(recovered), "row_shuffled_count": len(align(shuffled, col))}}
    (HERE / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
