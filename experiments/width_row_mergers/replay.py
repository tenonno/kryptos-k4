"""H257 分割ごとの台帳から任意の成立例を取り出す。"""

import argparse
import base64
import json

from experiments.width_row_mergers.input import (
    AZ,
    FRONT,
    STYLES,
    P,
    foundation,
    legal_rows,
)
from experiments.width_row_mergers.kernel import Checker, compiled, partitions, pins
from experiments.width_row_mergers.run import TESTS, TITLES, coded
from experiments.width_row_mergers.verify import audit_example, extend, pairs, read


def full_key(output, code, style):
    # 実験で使った観測の復元と同じく、未定部分を標準順に埋める。
    plain = output["plain"]
    odd = {x for i, x in enumerate(plain) if (i + 1 + AZ.index(code[i])) % 2}
    unused = sorted(set(AZ) - set(plain))
    odd.update(unused[: 13 - len(odd)])
    assert len(odd) == 13
    mapping = []
    for start in STYLES[style][1]:
        observed = dict(zip(pairs(plain, start), pairs(code, start), strict=True))
        other = 0 if start else 96
        mapping.append({"start": start + 1, "observed": observed, "single": plain[other] + code[other]})
    return {
        "direction": "forward",
        "initial": 1,
        "alphabet": AZ,
        "phase_key": output["key"],
        "odd": "".join(sorted(odd)),
        "table": extend(output["rows"]),
        "digraphs": mapping,
        "unseen": "lexical",
        "plain": plain,
        "cipher": code,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("style", choices=STYLES)
    parser.add_argument("rows", type=int)
    parser.add_argument("query", choices=TITLES, default="base", nargs="?")
    parser.add_argument("--key", help="位相の列をAから命名した文字列で指定")
    parser.add_argument("--case", type=int, default=1, help="各方式内の試料番号。1は実物、2はその陰性")
    parser.add_argument("--pure", action="store_true", help="同じ行の位相は奇偶を混ぜない")
    parser.add_argument("--front", action="store_true", help="前半だけを指定")
    args = parser.parse_args()
    if args.front and args.query != "base":
        parser.error("前半だけの台帳はbaseのみ")
    stage = "front" if args.front else "public"
    docs = read("details.json.gz")
    ids = [j for j, rec in enumerate(docs["cases"]) if rec[stage]["style"] == args.style]
    if args.case < 1 or args.case > len(ids):
        parser.error("試料番号が範囲外")
    index = ids[args.case - 1]
    data = docs["cases"][index][stage]
    saved = read("examples.json.gz")[index][stage]
    statuses = base64.b64decode(saved["status"])
    codes = data["code"]
    known = FRONT if args.front else P
    base = foundation(codes, args.style, known)
    pool = legal_rows(codes, base, known)
    width = 1 if args.front else len(TITLES)
    query = TITLES.index(args.query)
    for j, (n, pure, key) in enumerate(partitions(base, pool)):
        if n != args.rows or (args.pure and not pure) or (args.key and args.key != coded(key)):
            continue
        if statuses[width * j + query]:
            continue
        with compiled() as engine:
            check = Checker(engine, codes, args.style)
            status, _ = check.check(key, pins(known | TESTS.get(args.query, {})))
            assert status == 0
            example = check.evidence(key)
        audit_example(example, codes, args.style, known)
        print(json.dumps(full_key(example, codes, args.style), indent=2))
        return
    raise SystemExit("該当する成立例なし")


if __name__ == "__main__":
    main()
