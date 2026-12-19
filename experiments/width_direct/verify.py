"""H252 反復グラフを再作成し、全ての位置対と保存した鍵を検算する。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations, pairwise, product
from pathlib import Path

from k4.data import CRIB_CHARS as P
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
S = {"first": [0], "second": [1], "both": [0, 1]}
F, H = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
U = sorted(set(range(97)) - set(P))
MID = list(range(40, 46))
NEAR = [(i, j) for i, j in combinations(U, 2) if j - i == 1]


def load(filename):
    return json.loads(gzip.decompress((HERE / filename).read_bytes()))


def encrypt(plain, keys, code, mode, known):
    assert len(plain) == len(code) == 97 and all(plain[i] == x for i, x in known.items())
    if known == P:
        assert check_cribs(plain) == (24, 24)
    for s, key in zip(S[mode], keys, strict=True):
        assert key["start"] == s + 1
        # 組の境界をはさまない2列の対応として読む。
        letters = plain[s : s + 96]
        digrams = [a + b for a, b in zip(letters[::2], letters[1::2], strict=True)]
        column = key["pairs"]
        image = [a + b for a, b in zip(column[::2], column[1::2], strict=True)]
        pairs = dict(zip(sorted(set(digrams)), image, strict=True))
        assert len(set(image)) == len(pairs)
        head, tail = key["single"]
        assert head == plain[0 if s else -1]
        body = "".join(map(pairs.__getitem__, digrams))
        assert (tail + body if s else body + tail) == code


def signatures(code, mode):
    # 同じ刻字対の端点を無向辺でつないで連結成分を返す。
    adjacency = defaultdict(set)
    pairs = []
    for s in S[mode]:
        slots = defaultdict(list)
        for i in range(s, 96, 2):
            slots[code[i : i + 2]].append(i)
        for group in slots.values():
            pairs.append(group[0])
            for i, j in combinations(group, 2):
                for d in (0, 1):
                    adjacency[i + d].add(j + d)
                    adjacency[j + d].add(i + d)
    labels = {}
    for v in range(97):
        if v not in labels:
            waiting = {v}
            while waiting:
                j = waiting.pop()
                labels[j] = 26 + v
                waiting.update(a for a in adjacency[j] if a not in labels)
    return [labels[i] for i in range(97)], pairs


class State:
    def __init__(self, graph, known):
        base, pairs = graph
        self.valid = False
        assign = {base[i]: AZ.index(t) for i, t in known.items()}
        self.labels = [assign.get(k, k) for k in base]
        if any(self.labels[i] != AZ.index(t) for i, t in known.items()):
            return
        self.edges = [((i % 2) << 15, self.labels[i], self.labels[i + 1]) for i in pairs]
        self.map = list(range(123))
        self.valid = self.unique()

    def unique(self):
        p = self.map
        return len({s + 128 * p[x] + p[y] for s, x, y in self.edges}) == len(self.edges)

    def core(self, positions):
        return tuple(sorted({self.labels[i] - 25 for i in positions if self.labels[i] >= 26}))

    def allowed(self, positions, values):
        assigned = {}
        for i, x in zip(positions, values, strict=True):
            token = self.labels[i]
            if token < 26:
                if token != x:
                    return False
            elif assigned.setdefault(token, x) != x:
                return False
        for k, x in assigned.items():
            self.map[k] = x
        ok = self.unique()
        for k in assigned:
            self.map[k] = k
        return ok

    def letters(self, i):
        return "".join(t for k, t in enumerate(AZ) if self.allowed([i], [k]))

    def rows(self, i, j):
        return ["".join(b for v, b in enumerate(AZ) if self.allowed((i, j), (u, v))) for u in range(26)]

    def proof(self, core, plain, known):
        # 同じ印を用いた仮記号対が、色付けによって区別を失わないこと。
        tags = {25 + i for i in core}
        active = {x for x in self.labels if x >= 26 and x not in tags}
        colors = {x: t for x, t in zip(self.labels, plain, strict=True) if x in active}
        reserved = set(known.values()) | {plain[i - 1] for i in core}
        assert len(reserved) == len(set(known.values())) + len(core)
        assert reserved.isdisjoint(colors.values())
        assert len(set(colors.values())) + len(reserved) <= 26
        pattern = {}
        for s, x, y in self.edges:
            old = (x if x in active else -1, y if y in active else -1)
            new = (s, colors.get(x), colors.get(y))
            assert pattern.setdefault(new, old) == old


def check_exact():
    data = json.loads((HERE / "domains.json").read_bytes())
    masks = load("pairs.json.gz")
    samples = load("examples.json.gz")
    historical = json.loads((HERE.parent / "width_domains/domains.json").read_bytes())
    assert samples["cipher"] == CT and samples["alphabet"] == AZ and samples["direction"] == "forward"
    for mode, old in zip(S, ("first16", "second16", "both24"), strict=True):
        strong = historical[old]["permitted"]
        info = data[mode]
        graph = signatures(CT, mode)
        for front, pins in [(True, F), (False, P)]:
            state = State(graph, pins)
            assert state.valid
            indices = list(H) if front else U
            pairs = (
                list(pairwise(indices))
                if front
                else (list(combinations(U, 2)) if mode == "both" else NEAR)
            )
            expected = {state.core((i,)) for i in indices}
            expected.update(state.core(pair) for pair in pairs)
            if not front:
                expected.add(state.core(MID))
            proofs = samples["proofs"][mode + ("_front" if front else "")]
            assert {tuple(case["core"]) for case in proofs} == expected
            if not front:
                assert info["certificates"] == len(proofs)
            for case in proofs:
                encrypt(case["plain"], case["keys"], CT, mode, pins)
                state.proof(case["core"], case["plain"], pins)
            singles = {str(i + 1): state.letters(i) for i in indices}
            assert singles == (info["holdout"]["single"] if front else info["letters"])
            if not front:
                assert sum(map(len, singles.values())) == info["total_single"]
            for i, j in pairs:
                rows = state.rows(i, j)
                if front:
                    assert rows == info["holdout"]["pairs"][str(i + 1)] and H[j] in rows[AZ.index(H[i])]
                    continue
                assert rows == masks[mode][f"{i + 1},{j + 1}"]
                if j == i + 1:
                    result = info["adjacent"][str(i + 1)]
                    assert sum(map(len, rows)) == result["joint"]
                    for domain, key in ((singles, "single"), (strong, "strong")):
                        rejected = [
                            x + y
                            for x in domain[str(i + 1)]
                            for y in domain[str(j + 1)]
                            if y not in rows[AZ.index(x)]
                        ]
                        assert rejected == result[f"removed_from_{key}_product"]
            if not front and mode == "both":
                left, right = Counter(), Counter()
                accepted = 0
                for i, j, k, l in product(range(26), repeat=4):
                    values = [i, j, state.labels[42], state.labels[43], k, l]
                    if state.allowed(MID, values):
                        word = "".join(AZ[v] for v in values)
                        left[word[:2]] += 1
                        right[word[-2:]] += 1
                        accepted += int(all(word[a] in strong[str(41 + a)] for a in range(6)))
                six = info["center"]
                assert six["left"] == left and six["right"] == right
                assert six["total"] == left.total() and accepted == six["strong_single_product_pass"]
                for word, allowed in six["checks"].items():
                    assert state.allowed(MID, list(map(AZ.index, word))) == allowed
                    if allowed:
                        example = six["examples"][word]
                        assert example["plain"][40:46] == word
                        encrypt(example["plain"], example["keys"], CT, mode, P)
        print(mode, info["total_single"], "verified", flush=True)


def combine(indices, links):
    """異なる記号の等号を、小さい方に併合する。"""
    link = {}

    def find(x):
        while x in link:
            x = link[x]
        return x

    for x, y in links:
        a, b = sorted((find(x), find(y)))
        if a != b:
            link[b] = a
    return [find(x) for x in indices]


def check_strong(code, graph, known):
    roots, starts = graph
    parity = {}
    for i, x in known.items():
        bit = (i + 1 + AZ.index(code[i])) % 2
        if parity.setdefault(x, bit) != bit:
            return False
    # 最初は同じ平文に同じラベルを与え、行と列の一致を交互に伝える。
    representative = {}
    relations = [(roots[i], representative.setdefault(x, roots[i])) for i, x in known.items()]
    labels = combine(roots, relations)
    phase = [i % 24 for i in range(97)]
    while True:
        forward = {}
        backward = {}
        new_labels = []
        new_phase = []
        for row, tag, y in zip(phase, labels, code, strict=True):
            old = forward.setdefault((row, y), tag)
            if tag != old:
                new_labels.append((tag, old))
            orig = backward.setdefault((tag, y), row)
            if row != orig:
                new_phase.append((row, orig))
        if not new_labels and not new_phase:
            break
        labels = combine(labels, new_labels)
        phase = combine(phase, new_phase)
    pins = {labels[i]: x for i, x in known.items()}
    if any(pins[labels[i]] != x for i, x in known.items()):
        return False
    rows = defaultdict(dict)
    sides = {}
    for i, (row, tag, y) in enumerate(zip(phase, labels, code, strict=True)):
        bit = (i + 1 + AZ.index(y)) % 2
        if rows[row].setdefault(tag, y) != y or sides.setdefault(tag, bit) != bit:
            return False
    if any(max(Counter(sides[tag] for tag in row).values()) > 13 for row in [pins, *rows.values()]):
        return False
    return len({(i % 2, labels[i], labels[i + 1]) for i in starts}) == len(starts)


def check_metrics(record, phrases, plain):
    code = record["cipher"]
    output = record["output"]
    totals = Counter(n=1)
    for mode in S:
        graph = signatures(code, mode)
        front = State(graph, F)
        state = State(graph, P)
        totals[mode + "_front"] = int(front.valid)
        totals[mode + "_full"] = int(state.valid)
        if front.valid:
            for i, name in H.items():
                letters = front.letters(i)
                totals[mode + "_fixed"] += int(len(letters) == 1)
                totals[mode + "_hit"] += int(letters == name)
                totals[mode + "_ban_true"] += int(name not in letters)
                totals[mode + "_ban_count"] += 26 - len(letters)
    assert mode == "both"
    totals["strong_front"] = int(check_strong(code, graph, F))
    totals["strong_full"] = int(check_strong(code, graph, P))
    truth = None if plain is None else plain[40:46]
    if plain is not None:
        totals["same_plain_both"] = int(State(graph, dict(enumerate(plain))).valid)
    if state.valid:
        encrypt(output["plain"], output["keys"], code, "both", P)
        totals["both_constructed"] = 1
        if plain is not None:
            totals["false_fit"] = 1 - totals["same_plain_both"]
        cache = {}

        def trial(text):
            if text not in cache:
                accepted = state.allowed(MID, list(map(AZ.index, text)))
                extended = P | dict(enumerate(text, 40))
                stronger = totals["strong_full"] and accepted and check_strong(code, graph, extended)
                cache[text] = int(accepted) + int(stronger)
            return cache[text]

        if truth is not None:
            totals["pass_truth"] = int(trial(truth) > 0)
            totals["pass_truth_strong"] = int(trial(truth) == 2)
        labels = state.labels[40:46]
        for kind in ["raw", "adjusted"]:
            mask = []
            for text in phrases:
                if kind == "adjusted":
                    text = "".join(AZ[t] if t < 26 else text[labels.index(t)] for t in labels)
                if text == truth:
                    mask.append("-")
                    continue
                mask.append(str(trial(text)))
            assert "".join(mask) == output["masks"][kind]
            totals[kind + "_n"] = 96 - mask.count("-")
            totals[kind + "_pass"] = mask.count("1") + mask.count("2")
            totals[kind + "_strong_pass"] = mask.count("2")
            totals[kind + "_direct_given_strong"] = totals[kind + "_pass"] * totals["strong_full"]
            totals[kind + "_strong_n"] = totals[kind + "_n"] * totals["strong_full"]
    assert totals == Counter(output["counts"])
    return totals


def check_controls():
    data = load("controls.json.gz")
    assert data["alphabet"] == AZ and data["direction"] == "forward"
    bank = load("../width_contacts/samples.json.gz")["bank"]
    by_book = defaultdict(list)
    for r in bank:
        if r["regime"] == "replacement" and r["style"] == "both24":
            by_book[r["pg_id"]].append(r)
    originals = [r for batch in by_book.values() for r in sorted(batch, key=lambda a: a["start"])[:2]]
    assert len(originals) == len(data["sources"]) == 96
    for old, saved in zip(originals, data["sources"], strict=True):
        assert all(old[k] == x for k, x in saved.items())
    phrases = [row["plain"][40:46] for row in originals]
    summary = json.loads((HERE / "results.json").read_bytes())["totals"]
    aggregate = defaultdict(Counter)
    records = data["data"]
    assert len(records) == 1768
    for i, record in enumerate(records):
        kind = record["kind"]
        text = record["cipher"]
        sample = originals[record["index"]] if "index" in record else None
        plain = sample["plain"] if sample else None
        if kind == "actual":
            assert text == CT
        elif "_shuffled" in kind:
            base = CT if not sample else records[i - 1]["cipher"]
            assert all(text[j] == base[j] for j in P)
            assert Counter(text) == Counter(base)
            assert all((AZ.index(text[j]) - AZ.index(base[j])) % 2 == 0 for j in U)
        else:
            if kind == "latin":
                orders = [AZ[x:] + AZ[:x] for x in sample["key"]]
                assert (
                    "".join(orders[j % 24][sample["alphabet"].index(x)] for j, x in enumerate(plain))
                    == text
                )
            encrypt(plain, record["keys"], text, "both" if kind == "latin" else kind, P)
        aggregate[kind].update(check_metrics(record, phrases, plain))
        if (i + 1) % 400 == 0:
            print(i + 1, "controls verified", flush=True)
    assert set(aggregate) == set(summary)
    for k, v in summary.items():
        assert aggregate[k] == Counter(v)
    print("all 1768 rows and comparison totals verified")


if __name__ == "__main__":
    check_exact()
    check_controls()
