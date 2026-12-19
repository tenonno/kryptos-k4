"""H247　全例を再暗号化し、別の上界と整数点で全体の最高値を確認する。"""

import gzip
import json
import subprocess
import tempfile
from collections import Counter
from math import factorial
from pathlib import Path
from random import Random

from experiments.anchors_near_english.verify import references, scores
from experiments.position36_global.run import prepare, query
from experiments.position36_global.verify import (
    UNUSED,
    key_bytes,
    language,
    rust_tables,
)
from experiments.width_linked_digraph.verify import check_digraph
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "width_double_add"
CHOICES = [AZ.index(x) for x in UNUSED]


def read_keys():
    cases = json.loads((SOURCE / "swaps.json").read_text("utf8"))["actual"]["all"]["STD"]
    saved = json.loads(gzip.decompress((SOURCE / "swap_keys.json.gz").read_bytes()))["actual"]
    assert cases["minimal"] == 2 and len(cases["orders"]) == 22
    keys = []
    seen = set()
    for y, row in cases["orders"].items():
        for ref in row["refs"]:
            record = saved[ref - 1]
            shifts = record["k"]
            assert record["y"] == y
            original = {j: a for j, a in enumerate(record["x"]) if a in PUBLIC.values()}
            spare = [j for j in range(26) if j not in original]
            seen.add((y, tuple((v - shifts[0]) % 26 for v in shifts)))
            keys.append((y, shifts, original, spare, ref))
    assert len(seen) == len(keys) == 302
    return keys


def restore(key, c, order):
    y, k, fixed, free, _ = key
    assert sorted(order) == list(UNUSED)
    alphabet = fixed | dict(zip(free, order, strict=True))
    x = "".join(alphabet[j] for j in range(26))
    assert sorted(x) == sorted(y) == list(AZ)
    plain = [""] * 97
    for j, offset in enumerate(k):
        row = y[offset:] + y[:offset]
        decryption = dict(zip(row, x, strict=True))
        plain[j::24] = [decryption[a] for a in c[j::24]]
    text = "".join(plain)
    assert check_cribs(text) == (24, 24)
    cipher = [""] * 97
    for j, offset in enumerate(k):
        line = str.maketrans(x, y[offset:] + y[:offset])
        cipher[j::24] = text[j::24].translate(line)
    assert "".join(cipher) == c
    if c == CT:
        tags = {}
        for i, a in enumerate(text):
            t = (i + 1 + AZ.index(c[i])) % 2
            assert tags.setdefault(a, t) == t
        assert max(Counter(tags.values()).values()) <= 13
        for start in (0, 1):
            enc = {}
            for j in range(start, 96, 2):
                block = c[j : j + 2]
                assert enc.setdefault(text[j : j + 2], block) == block
            assert len(enc) == len(set(enc.values()))
            rebuilt = "".join(enc[text[j : j + 2]] for j in range(start, 96, 2))
            assert rebuilt == c[start : start + 96]
    return x, text


def check_example(key, c, w, x, pt):
    assert w["first_phase"] == 1 and w["direction"] == "forward"
    assert (w["y"], w["k"]) == key[:2] and w["x"] == x and w["pt"] == pt
    if c == CT:
        odd = set(w["odd"])
        assert len(odd) == 13
        assert all((a in odd) == bool((i + AZ.index(z)) % 2) for i, (a, z) in enumerate(zip(pt, c), 1))
        assert all(check_digraph(w, pt, c, s) for s in (0, 1))


def focus(rows, keys):
    # 下記は全て公開語に含まれる文字なので、該当するかは未割当13文字の順と無関係。
    out = {}
    for i, text in [
        (36, "I"),
        (36, "O"),
        (41, "A"),
        (42, "N"),
        (41, "AN"),
        (45, "IN"),
        (45, "HA"),
        (45, "RA"),
    ]:
        subset = [r for r in rows if r[0][i - 1 : i - 1 + len(text)] == text]
        out[f"{i}{text}"] = {
            "count": len(subset),
            "score": max((r[1] for r in subset), default=None),
            "outputs": dict(Counter(keys[r[3] - 1][0] for r in subset)),
        }
    return out


def omit_checker(tmp):
    # H162の実装を一時ディレクトリ内だけで変更する。41〜45末尾の重みを
    # 経路の上限では0にし、独立な上限および変数の更新からも同じ項を抜く。
    body = (HERE.parent / "position36_global/decision.rs").read_text("utf8")
    substitutions = {
        "let w = &self.data[p..p+a*bc*d];": "static ZERO: [i32; K*K*K*K] = [0; K*K*K*K];\n"
        "let w = if (40..45).contains(&model.positions[i]) { &ZERO[..a*bc*d] } "
        "else { &self.data[p..p+a*bc*d] };",
        "for h in 0..m.orders[i] {": "if (40..45).contains(&m.positions[i]) {continue;}\n"
        "for h in 0..m.orders[i] {",
        "sum += m.values[index];": "if !(40..45).contains(&i) {sum += m.values[index];}",
    }
    for a, b in substitutions.items():
        assert body.count(a) == 1
        body = body.replace(a, b)
    source = tmp / "trimmed.rs"
    source.write_text(body, encoding="utf8")
    exe = tmp / "trimmed.exe"
    subprocess.run(
        ["rustc", "--edition=2021", "-O", "-C", "target-cpu=native", str(source), "-o", str(exe)],
        check=True,
    )
    return exe


def examine(tmp, exe, keys, c, data, view, w, rng):
    rawrows = bytearray()
    rows = []
    top = data["top"]
    for i, (key, row) in enumerate(zip(keys, data["rows"], strict=True), 1):
        assert i == row["index"]
        x, pt = restore(key, c, row["order"])
        parts = scores(pt, w)
        relevant = [int(w[3][tuple(map(AZ.index, pt[j : j + 4]))]) for j in range(37, 42)]
        remove = {"all": 0, "outside": parts[1], "omit": sum(relevant)}
        assert sum(parts) - remove[view] == row["value"]
        assert row["value"] <= row["upper"] and row["ties"] >= 1
        rows.append((pt, row["value"], row["ties"], i))
        if i == data["leader"]:
            check_example(key, c, data["example"], x, pt)
            assert data["segments"] == parts
            winning_terms = relevant
            if view == "omit":
                assert data["removed"] == relevant
        # 未指定番号を記号に戻してからH162の検査器用に異なる鍵で符号化する。
        raw = [AZ.index(a) if a not in UNUSED else 26 + row["order"].index(a) for a in pt]
        if view == "outside":
            raw[34:63] = [AZ.index(PUBLIC[21])] * 29
        rawrows.extend(key_bytes(raw, CHOICES, rng))
    winners = [r for r in rows if r[1] == max(q[1] for q in rows)]
    assert winners[0][1] == top
    assert data["leader"] == winners[0][3] and data["leaders"] == [r[3] for r in winners]
    assert data["ties"] == sum(r[2] for r in winners)
    (tmp / "keys.bin").write_bytes(rawrows)
    offset = scores(PUBLIC[21] * 97, w)[1] if view == "outside" else 0
    target = top + offset + 1
    (answer,) = query(tmp, exe, [list(map(AZ.index, CT))], target, 120)
    assert len(answer) == 6 and answer[-1] == 0 and answer[0] == len(keys)
    return {
        "top": top,
        "query": answer,
        "offset": offset,
        "threshold": target,
        "focus": focus(rows, keys),
        "local_terms": winning_terms,
    }


def main():
    inp = json.loads((HERE / "results.json").read_text("utf8"))
    keys = read_keys()
    w = language()
    levels, start, base = references(w)
    assert inp["assignments"] == len(keys) * factorial(13)
    assert levels == [36111500, 39270081]
    samples = inp["cases"]
    assert samples["actual"]["cipher"] == CT
    mixed = samples["mixed"]["cipher"]
    assert mixed != CT and Counter(mixed) == Counter(CT)
    assert all(d["cipher"][i] == CT[i] for d in samples.values() for i in PUBLIC)
    s = inp["secret"]
    assert s["source_start"] == start
    encoded = samples["planted"]["cipher"]
    key = keys[s["index"] - 1]
    x, pt = restore(key, encoded, s["order"])
    assert pt == base and sum(scores(pt, w)) == levels[0]
    check_example(key, encoded, s["example"], x, pt)
    result = {"levels": levels, "examples": 1 + len(keys) * 9, "tests": {}}
    rng = Random(24742)
    with tempfile.TemporaryDirectory(prefix="k4_check247_") as name:
        tmp = Path(name)
        exe = prepare(tmp, w)
        shortened = omit_checker(tmp)
        rust_tables(tmp, CHOICES, w)
        for label, case in samples.items():
            tests = result["tests"][label] = {}
            for view in ("all", "outside", "omit"):
                row = examine(
                    tmp,
                    shortened if view == "omit" else exe,
                    keys,
                    case["cipher"],
                    case[view],
                    view,
                    w,
                    rng,
                )
                tests[view] = row
                print(label, view, row["query"], row["top"], flush=True)
    (HERE / "verification.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
