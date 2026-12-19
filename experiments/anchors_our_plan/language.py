"""H215　公表した語の後の空白を隠し、飛び飛びの4文字を全て予測する。"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from experiments.anchors_breaks.run import NUM, Model, S, artificial, bit, np
from experiments.anchors_passages.run import MATCH
from experiments.position36_calibration.run import sources
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 21536
HOLES = (34, 36, 37, 38)
START, WORD = min(CRIBS.items())
GRID = np.indices((26,) * 4, dtype=np.int8).reshape(4, -1)
COUNT = GRID.shape[1]


def given():
    pins = PUBLIC | MATCH
    for i in range(0, len(CT) - 1, 2):
        if i in PUBLIC and i + 1 in PUBLIC:
            for j in range(0, len(CT) - 1, 2):
                if CT[i : i + 2] == CT[j : j + 2] and j in (42,):
                    pins[j], pins[j + 1] = PUBLIC[i], PUBLIC[i + 1]
    assert set(pins) - set(PUBLIC) == {35, 39, 40, 41, 42, 43}
    return pins


PINS = given()


def spell(code, n=4):
    return "".join(AZ[(code // 26**j) % 26] for j in reversed(range(n)))


def encode(string):
    value = 0
    for x in string:
        value = value * 26 + NUM[x]
    return value


def train(books, restricted):
    banned = defaultdict(set)
    for row in json.loads((HERE.parent / "anchors_contact_language/literal.json").read_text()):
        k = row["start"] - 1
        banned[row["book"]].update(range(k, k + len(CT)))
    vocab = set((HERE.parents[1] / "data/enable1_4_16.txt").read_text().split())
    parts = []
    removed = Counter()
    for num, words in list(books.items())[:6]:
        blocked = banned[num]
        pos = 0
        seq = []
        for word in words:
            end = pos + len(word)
            if any(i in blocked for i in range(pos, end)):
                removed["overlap"] += 1
            elif restricted and len(word) >= 4 and word not in vocab:
                removed["dictionary"] += 1
            else:
                seq.append(word)
                pos = end
                continue
            if seq:
                parts.append(seq)
            seq = []
            pos = end
        if seq:
            parts.append(seq)
    stats = {
        "removed": dict(removed),
        "chunks": len(parts),
        "tokens": sum(map(len, parts)),
    }
    stats["preceding"] = {}
    for stop in (43, 44):
        suffix = "".join(PINS[k] for k in range(39, stop))
        freq = Counter()
        for part in parts:
            stream = "".join(part)
            j = stream.find(suffix)
            while j != -1:
                freq[stream[j - 1] if j else "?"] += 1
                j = stream.find(suffix, j + 1)
        stats["preceding"][suffix] = dict(freq)
    return Model(parts), stats


def joint(model, pins, start=START, end=44):
    """左の既知文字から前進し、右の既知文字から逆向きに重みを伝える。"""
    p, nxt = model.p, model.next
    word = "".join(pins[i] for i in range(start, 34))
    prefix = defaultdict(lambda: np.zeros((2, 26)))
    x = NUM[pins[35]]
    for h, weight in model.visible(word).items():
        for gap in (0, 1):
            s = nxt[h, S] if gap else h
            left = weight * (p[h, S] if gap else 1)
            for y in range(26):
                q = left * p[s, y]
                u = nxt[s, y]
                v = nxt[u, S]
                prefix[nxt[u, x]][gap, y] += q * p[u, x]
                prefix[nxt[v, x]][gap, y] += q * p[u, S] * p[v, x]
    # 37・38の後の履歴だけを保持し、39以降は既知のため逆算する。
    layers = [np.array(list(prefix))]
    for _ in range(2):
        h = layers[-1]
        layers.append(np.unique([nxt[h, :26], nxt[nxt[h, S], :26]]))
    back = np.ones(model.n)
    for i in reversed(range(39, end)):
        x = NUM[pins[i]]
        direct = p[:, x] * back[nxt[:, x]]
        back = direct + p[:, S] * direct[nxt[:, S]]
    back = back[:, None]
    for level in (2, 1, 0):
        h = layers[level]

        def step(a, level=level, back=back):
            idx = nxt[a, :26]
            if level < 2:
                idx = np.searchsorted(layers[level + 1], idx)
            return p[a, :26, None] * back[idx]

        back = (step(h) + p[h, S, None, None] * step(nxt[h, S])).reshape(len(h), -1)
    out = (np.stack(list(prefix.values()), axis=-1) @ back).reshape(2, COUNT)
    return out / out.sum()


def parity(ct, pins):
    """開示文字の群を固定し、4文字が両立する残りの分割の割合を返す。"""
    known = np.full(26, -1, dtype=np.int8)
    for i, x in pins.items():
        q = bit(ct, i)
        assert known[NUM[x]] in (-1, q)
        known[NUM[x]] = q
    spare = int((known < 0).sum())
    slots = [13 - int((known == q).sum()) for q in (0, 1)]
    used = np.zeros((2, COUNT), dtype=np.int8)
    weight = np.ones(COUNT)
    for j, i in enumerate(HOLES):
        x = GRID[j]
        q = bit(ct, i)
        status = known[x]
        for k in range(j):
            status[GRID[k] == x] = bit(ct, HOLES[k])
        fresh = status < 0
        weight[(~fresh) & (status != q)] = 0
        nslots = slots[q] - used[q]
        denom = spare - used[0] - used[1]
        weight[fresh] *= np.maximum(0, nslots[fresh]).astype(float) / np.maximum(1, denom[fresh])
        used[q, fresh] += 1
    return weight


def tests(books):
    for num, words in list(books.items())[6:]:
        text = "".join(words)
        pool = range(0, len(text) - len(CT) + 1, len(CT))
        for i in sorted(Random(SEED + num).sample(pool, 32)):
            yield str(num), i, text[i : i + len(CT)]
    text = "".join(sources()["carved"])
    for i in range(0, len(text) - len(CT) + 1, len(CT)):
        yield "K123", i, text[i : i + len(CT)]


def evaluate(model, books):
    records = []
    for index, (num, off, text) in enumerate(tests(books)):
        pins = {i: text[i] for i in PINS}
        ct, shuffle = artificial(text, pins, [], SEED + index)
        assert Counter(ct) == Counter(shuffle) and all(ct[i] == shuffle[i] for i in pins)
        english = joint(model, pins).sum(axis=0)
        item = {"book": num, "start": off + 1, "scores": {}}
        truth = encode(text[36:39])
        for name, code in (("english", None), ("parity", ct), ("shuffle", shuffle)):
            raw = english if code is None else english * parity(code, pins)
            mass = raw.reshape(26, -1).sum(axis=0)
            mass /= mass.sum()
            v = float(mass[truth])
            rank = int((mass >= v).sum())
            marginal = mass.reshape(-1, 26).sum(axis=0)
            item["scores"][name] = [
                rank,
                float(mass.max()),
                v,
                int((marginal >= marginal[truth % 26]).sum()),
                float(marginal.max()),
            ]
        records.append(item)
    return records
