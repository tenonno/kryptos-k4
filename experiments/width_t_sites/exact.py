"""全ての度数保存陰性で、実物44以上の T をどこかで出せる割合を数える。"""

from math import comb

from .sites import (
    ALL,
    AZ,
    BLOCKS,
    COL,
    GROUPS,
    HERE,
    OFFSETS,
    RAW,
    SIZES,
    TARGET,
    TI,
    load,
    np,
    reduced,
    save,
    sites,
)

ODD = sum(AZ.index(RAW[i]) % 2 for i in ALL)
TOTAL = comb(len(ALL), ODD)


def hypergeometric(slots, passes):
    # 可視位置のパターンに残りの奇数刻字を割り当てる。
    pos = sum(((i + 1) & 1) << k for k, i in enumerate(slots))
    n = len(ALL) - len(slots)
    return sum(
        comb(n, ODD - (pos ^ code).bit_count())
        for code, hit in enumerate(passes)
        if hit and 0 <= ODD - (pos ^ code).bit_count() <= n
    )


def compatible(k, passes):
    width = 4 + 2 * k
    states = np.arange(1 << width)
    mask = (1 << k) - 1
    # 古い位置を低位とし、中央の4位置を消す。
    projected = (states & mask) | ((states >> 4) & (mask << k))
    return ~np.asarray(passes)[projected].reshape(2, 1 << (width - 1))


def block_counts(block, allowed, k, use):
    # 未知区間ごとに独立に数え、後で畳み込む。区間内には最大29字しかない。
    width = 2 * k + 4
    size = 1 << (width - 1)
    half = size // 2
    ways = np.zeros((1, size), dtype=np.int64)
    ways[0, 0] = 1
    for j, i in enumerate(block):
        nxt = np.zeros((j + 2, size), dtype=np.int64)
        test = j + 1 >= width and use(i - k)
        for bit in (0, 1):
            odds = bit ^ ((i + 1) % 2)
            v = ways * allowed[bit] if test else ways
            nxt[odds : odds + j + 1, bit * half : (bit + 1) * half] = (
                v[:, ::2] + v[:, 1::2]
            )
        ways = nxt
    return ways.sum(axis=1).tolist()


def combine(groups):
    res = [1]
    for group in groups:
        nxt = [0] * (len(res) + len(group) - 1)
        for i, x in enumerate(res):
            for j, y in enumerate(group):
                nxt[i + j] += x * y
        res = nxt
    return res[ODD]


def count(k, group, target):
    vals = reduced(group, OFFSETS[6 - k : 6 + k])
    a = target[TI]
    b = sum(target)
    passes = [int(x[TI]) * b >= a * int(x.sum()) for x in vals]
    allowed = compatible(k, passes)
    own = sites(k)[COL]
    fixed = hypergeometric(own.slots, passes)
    base = [[comb(len(x), i) for i in range(len(x) + 1)] for x in BLOCKS]
    focus = next(i for i, x in enumerate(BLOCKS) if TARGET in x)
    only = block_counts(BLOCKS[focus], allowed, k, lambda t: t == TARGET)
    assert combine(base) == TOTAL
    assert (
        combine([only if i == focus else c for i, c in enumerate(base)])
        == TOTAL - fixed
    )
    safe = [block_counts(x, allowed, k, lambda _: True) for x in BLOCKS]
    all_cases = TOTAL - combine(safe)
    safe[focus] = block_counts(BLOCKS[focus], allowed, k, lambda t: t != TARGET)
    elsewhere = TOTAL - combine(safe)
    assert 0 <= all_cases - elsewhere <= fixed <= all_cases <= TOTAL
    return {
        "fixed": fixed,
        "choice_all": all_cases,
        "choice_other": elsewhere,
        "no_other_by_block": safe,
    }


def main():
    rows = load(HERE / "locations.json")
    result = {"odd": ODD, "total": TOTAL}
    for scope, k in SIZES.items():
        result[scope] = {}
        for g in GROUPS:
            v = count(k, g, rows[scope][COL][g]["weights"])
            result[scope][g] = v
            print(scope, g, v["fixed"] / TOTAL, v["choice_other"] / TOTAL, flush=True)
    save("exact.json", result)


if __name__ == "__main__":
    main()
