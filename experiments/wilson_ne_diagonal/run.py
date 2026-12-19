"""保存HTMLから盤面を取り出し、北東方向に限定して照合する。"""

import argparse
import base64
import hashlib
import json
import random
import re
from html import unescape
from pathlib import Path
from urllib.request import urlopen

from experiments.wilson_archived_table.run import CAPTURES, TARGET
from k4.data import CRIB_MASK, K4_CIPHERTEXT


HERE = Path(__file__).resolve().parent
WORD = CRIB_MASK[TARGET]


def get_boards(stamp, cache):
    url = f"https://web.archive.org/web/{stamp}id_/http://members.aol.com:80/SciRealm/KryptosPart4.html"
    if cache:
        data = (cache / f"k4wil_{stamp}.html").read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            data = response.read()
    if base64.b32encode(hashlib.sha1(data).digest()).decode() != CAPTURES[stamp]:
        raise ValueError("保存本文のダイジェスト不一致")
    boards = {}
    for table in re.findall(r"<table\b.*?</table>", data.decode("latin1"), re.I | re.S):
        if "VV is NE" in table:
            name = "compass"
        elif "Correctly &quot;word-wrapping" in table:
            name = "wrapped"
        else:
            continue
        for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", table, re.I | re.S):
            lines = [unescape(re.sub("<[^>]+>", "", line)).split("<--")[0].strip()
                     for line in re.split(r"<br\s*/?>", cell, flags=re.I)]
            rows = [line for line in lines if re.fullmatch(r"[A-Z?]+", line)]
            if len(rows) == 14:
                assert name not in boards or boards[name] == rows
                boards[name] = rows
    assert set(boards) == {"compass", "wrapped"}
    return boards


def k4_cells(rows, shifts):
    # 返す順序は元のK4の文字番号順。改訂図では同じ文字を回転後の列まで追う。
    cells = [(10, col) for col in range(len(rows[10]) - 4, len(rows[10]))]
    for r, shift in enumerate(shifts, 11):
        cells.extend((r, (col - shift) % 31) for col in range(31))
    assert "".join(rows[r][c] for r, c in cells) == K4_CIPHERTEXT
    return cells


def ray(board, start, length):
    r, c = start
    path = []
    while len(path) < length and (r, c) in board:
        path.append((r, c))
        r, c = r - 1, c + 1
    return path


def read(board, path):
    return "".join(board[cell] for cell in path)


def score_paths(board, paths):
    return sum(read(board, path) == WORD for path in paths)


def evaluate(board, paths, rng):
    # 正解を入れた経路の番号は採点関数に渡さない。
    planted = board.copy()
    planted.update(zip(rng.choice(paths), WORD))
    scrambled = list(planted.values())
    rng.shuffle(scrambled)
    negative = dict(zip(planted, scrambled))
    positive = score_paths(planted, paths)
    assert positive >= 1
    return {"candidates": len(paths), "hits": score_paths(board, paths),
            "planted_hits": positive, "shuffled_hits": score_paths(negative, paths)}


def analyze(name, rows):
    board = {(r, c): ch for r, row in enumerate(rows) for c, ch in enumerate(row)}
    cells = k4_cells(rows, (0, 0, 0) if name == "compass" else (9, 4, 14))
    paths = [ray(board, point, len(WORD)) for point in board]
    complete = [path for path in paths if len(path) == len(WORD)]
    rng = random.Random(137)
    result = {"row_lengths": list(map(len, rows)),
              "straight": evaluate(board, complete, rng)}
    starts = {"k4_26": cells[TARGET.start]}
    if name == "compass":
        vane = ray(board, cells[TARGET.start - 1], 3)
        assert read(board, vane[:2]) == "VV"
        starts.update(lower_v=vane[0], beyond_vv=vane[2])
    result["anchored"] = {}
    for label, start in starts.items():
        path = ray(board, start, len(WORD))
        result["anchored"][label] = {"start_row_col": [x + 1 for x in start],
                                     "read": read(board, path)}
    result["transcription"] = {}
    k4_board = {coord: board[coord] for coord in cells}
    for sign, label in [(1, "from_top_left"), (-1, "from_bottom_right")]:
        route = sorted(cells, key=lambda p: (sign * sum(p), -p[0]))
        assert len(set(route)) == len(K4_CIPHERTEXT)
        path = route[TARGET]
        result["transcription"][label] = {"read": read(board, path),
                                          **evaluate(k4_board, [path], rng)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    stamps = ["20040813122728", "20050204142453"]
    first, second = [get_boards(stamp, args.cache) for stamp in stamps]
    assert first == second
    result = {"captures": stamps, "target": WORD,
              "boards": {name: analyze(name, rows) for name, rows in first.items()}}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
