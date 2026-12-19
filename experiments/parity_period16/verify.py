"""実K4の公開24字から平文字の番号差を求め、周期1〜16の鍵を独立検算する。"""

from itertools import permutations
import json
from pathlib import Path

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ, check_cribs

PERIOD = 16
MOD = len(AZ)
CIPHER = [AZ.index(c) for c in K4_CIPHERTEXT]
UNKNOWN = [i for i in range(len(CIPHER)) if i not in CRIB_CHARS]


def tables(period):
    """同位相で S(q)−S(p) = C[j]−C[i]。各連結成分で最初の一字だけを選ぶ。"""
    by_phase = [[i for i in CRIB_CHARS if i % period == r] for r in range(period)]
    edges = {p: [] for p in sorted(set(CRIB_CHARS.values()))}
    for group in by_phase:
        for i, j in permutations(group, 2):
            edges[CRIB_CHARS[i]].append((CRIB_CHARS[j], CIPHER[j] - CIPHER[i]))

    # 第1位相の鍵が0なのでその平文字は刻字と同じ番号になる。
    first = by_phase[0][0]
    anchor = CRIB_CHARS[first]
    components = []
    unseen = set(edges)
    while unseen:
        root = anchor if anchor in unseen else min(unseen)
        offsets = {root: 0}
        stack = [root]
        while stack:
            p = stack.pop()
            for q, diff in edges[p]:
                number = (offsets[p] + diff) % MOD
                if q not in offsets:
                    offsets[q] = number
                    stack.append(q)
                elif offsets[q] != number:
                    return
        if len(set(offsets.values())) != len(offsets):
            return
        components.append(offsets)
        unseen.difference_update(offsets)

    components.sort(key=lambda group: (anchor not in group, -len(group)))

    def extend(depth, table):
        if depth == len(components):
            assert all(by_phase)  # 解のある周期では全位相が公開位置に現れる。
            key = tuple((CIPHER[i] - table[CRIB_CHARS[i]]) % MOD
                        for i, *_ in by_phase)
            assert key[0] == 0
            assert all((table[p] + key[i % period]) % MOD == CIPHER[i]
                       for i, p in CRIB_CHARS.items())
            yield key, table
            return
        offsets = components[depth]
        for base in ([CIPHER[first]] if anchor in offsets else range(MOD)):
            part = {p: (base + d) % MOD for p, d in offsets.items()}
            if set(table.values()).isdisjoint(part.values()):
                yield from extend(depth + 1, table | part)

    yield from extend(0, {})


def verify(period=PERIOD):
    """正規化鍵数と未知位置ごとの可能文字集合を両条件で返す。位置は1始まり。"""
    modes = ("unrestricted", "alternating")
    counts = dict.fromkeys(modes, 0)
    domains = {mode: {i: set() for i in UNKNOWN} for mode in modes}
    unused = set(AZ).difference(CRIB_CHARS.values())
    for key, table in tables(period):
        inverse = {n: {p} for p, n in table.items()}
        active = modes if period % 2 == 0 and all((k - r) % 2 == 0 for r, k in enumerate(key)) else modes[:1]
        for mode in active:
            counts[mode] += 1
        for i in UNKNOWN:
            # 未使用番号には未登場文字のどれでも置ける。各位置の和集合を取る。
            choices = inverse.get((CIPHER[i] - key[i % period]) % MOD, unused)
            for mode in active:
                domains[mode][i].update(choices)

    result = {}
    for mode in modes:
        possible = {i + 1: "".join(sorted(d)) for i, d in domains[mode].items()}
        fixed = {i: d for i, d in possible.items() if len(d) == 1}
        result[mode] = {"key_count": counts[mode], "possible": possible, "fixed": fixed}
    return result


def compare(result, saved, period):
    assert result["key_count"] == saved["keys"]
    if not saved["keys"]:
        return
    assert result["possible"] == {int(i): v for i, v in saved["domains"].items()}
    assert result["fixed"] == {int(i): v for i, v in saved["forced"].items()}
    examples = saved["examples"] if "examples" in saved else [saved["example"]]
    for item in examples:
        pt, key, alphabet = item["plaintext"], item["key"], item["rank_order"]
        assert len(key) == period and key[0] == 0 and sorted(alphabet) == sorted(AZ)
        assert check_cribs(pt) == (len(CRIB_CHARS),)*2
        rows = [dict(zip(alphabet, AZ[k:] + AZ[:k])) for k in key]
        assert ''.join(rows[i % period][ch] for i, ch in enumerate(pt)) == K4_CIPHERTEXT


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    full = json.loads((folder/"results.json").read_text(encoding="utf-8"))["real"]
    shorter = json.loads((folder/"shorter.json").read_text(encoding="utf-8"))["real"]
    fits = {}
    for period in range(1, PERIOD+1):
        result = verify(period)
        record = full["free"] if period == PERIOD else shorter[str(period)]
        compare(result["unrestricted"], record, period)
        if record["keys"]:
            fits[period] = result["unrestricted"]["possible"]
        if period == PERIOD:
            compare(result["alternating"], full["alternate"], period)
    left, right = fits.values()
    print("適合周期", list(fits))
    print("可能文字が重ならない位置", [i for i in left if set(left[i]).isdisjoint(right[i])])
    print("両周期を合わせて2択以内", {i: sorted(set(left[i]+right[i])) for i in left
                                  if len(set(left[i]+right[i])) <= 2})
