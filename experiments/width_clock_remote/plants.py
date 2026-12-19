"""H276　学習に含めなかった英文を9列と両開始の二字組で同時に暗号化する。"""

from collections import Counter
from random import Random

from experiments.position36_language.run import load_data
from experiments.width_double_grid.audit import reencrypt
from experiments.width_double_grid.core import Engine, Rule, quality, repeats
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import STD_ALPHABET as AZ

SEED = 27663
W = 9
BEGIN = max(CRIBS)
RULE = Rule(True, 13, "joint")
TARGETS = ("AND A", "I FOUND A", "X")


def pins(tag):
    word = tag.replace(" ", "")
    return PUBLIC | dict(enumerate(word, BEGIN - len(word)))


CHECKS = [pins(tag) for tag in ("", "A", *TARGETS, "NDA", "MY", "A NEW")]


def parity(plain, rng):
    # 指定の異なる案で同じ文字になる位置は、刻字の偶奇条件もそろえる。
    links = set()
    for check in CHECKS:
        prev = {}
        for i, x in check.items():
            a, b = plain[i], prev.setdefault(x, plain[i])
            if a != b:
                links.add((a, b))
    for _ in range(512):
        odd = set(rng.sample(AZ, 13))
        if all((a in odd) == (b in odd) for a, b in links):
            return odd
    return None


def encrypt(plain, endpoints, forced, odd, rng):
    # 反復端点で同一の平文字に共通の数を割り振り、位置ごとに13ずらす。
    # これで同じ開始の二字組が再出する箇所には同じ刻字対が現れる。
    steps = []
    numbers = {}
    for bit in (0, 1):
        letters = [x for x in AZ if (x in odd) == bit]
        nums = list(range(1 - bit, 26, 2))
        rng.shuffle(nums)
        numbers.update(zip(letters, nums, strict=True))
    tables = []
    for j in range(W):
        moves = [13] if j in forced else list(range(1, 26, 2))
        rng.shuffle(moves)
        for d in moves:
            table = {}
            for i in endpoints:
                if i % W != j:
                    continue
                x = plain[i]
                rank = (numbers[x] + 13 * i - i // W * d) % 26
                assert table.setdefault(x, rank) == rank
            if len(set(table.values())) == len(table):
                steps.append(d)
                tables.append(table)
                break
        else:
            raise AssertionError(j)
        for bit in (0, 1):
            letters = [x for x in AZ if x not in table and (x in odd) == bit]
            nums = [k for k in range(26) if (k + j + 1) % 2 == bit and k not in table.values()]
            rng.shuffle(nums)
            table.update(zip(letters, nums, strict=True))
    code = "".join(AZ[(tables[i % W][x] + i // W * steps[i % W]) % 26] for i, x in enumerate(plain))
    if quality(plain, code) != (3, 3):
        return None
    engine = Engine(code, W)
    if any(isinstance(engine.prepare(RULE, check), str) for check in CHECKS):
        return None
    key = engine.encode(plain, steps)
    assert RULE.accepts(key)
    return code, key


def generate():
    """3区間を別々に抽出し、仮説間で共通に採点する各区間を一度だけ使う。"""
    rng = Random(SEED)
    records = list(load_data()[2])
    blocks = [records.copy() for _ in range(3)]
    for target in TARGETS * 6:
        for _ in range(500):
            rows = [rng.choice(pool) for pool in blocks]
            known = pins({"AND A": "MAP AND A", "X": "I FOUND X"}.get(target, target))
            text = "".join(
                r["plaintext_97"][a:b] for r, a, b in zip(rows, [0, 34, 74], [34, 74, 97], strict=True)
            )
            plain = "".join(known.get(i, x) for i, x in enumerate(text))
            ends = sorted({i for start in (1, 2) for pair in repeats(plain, start) for i in pair})
            # 同じ列・平文字の反復端点が複数あるときは、13送りで初期表の値をそろえる。
            counts = Counter((i % W, plain[i]) for i in ends)
            forced = {j for (j, _), n in counts.items() if n > 1}
            result = None
            for _ in range(12):
                odd = parity(plain, rng)
                if odd is None:
                    break
                result = encrypt(plain, ends, forced, odd, rng)
                if result is not None:
                    break
            if result is None:
                continue
            code, key = result
            reencrypt(code, key, W, known)
            source = ",".join(row["trial_id"] for row in rows)
            yield {"code": code, "key": key, "target": target, "source": source}
            for row, pool in zip(rows, blocks, strict=True):
                pool.remove(row)
            break
        else:
            raise RuntimeError(target)
