"""H201　語頭からの列挙、H165の候補伝播による上限、保存鍵の全長照合。"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.anchors_progression_range.verify import PUBLIC as ONE_BASED
from experiments.anchors_progression_range.verify import unpack
from experiments.anchors_words.run import read_books
from experiments.position36_joint.run import pair_collision, propagate
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text("utf8"))


def windows():
    # 先頭語の末尾以降が4文字以下で、合わせて5文字以上となる全ての語列。
    counts = Counter()
    for book in list(read_books().values())[:6]:
        for i, w in enumerate(book):
            rest = 0
            for j in range(i, min(i + 5, len(book))):
                token = book[j]
                if len(token) > 12 or (len(token) == 1 and token not in "AIX"):
                    break
                rest += len(token) if j != i else 0
                if rest >= 5:
                    break
                if len(w) + rest >= 5:
                    counts[" ".join(book[i : j + 1])] += 1
    return counts


def upper(limit, endings, phrases):
    by_pair = defaultdict(set)
    for full, _ in endings:
        by_pair[full[10:12]].add(full)

    def possible(pins):
        state = propagate(CT, pins, limit)
        return state is not None and not pair_collision(CT, state)

    accepted = set()
    for phrase in phrases:
        text = phrase.replace(" ", "")
        seq = by_pair.get(text[-5:-3])
        if not seq:
            continue
        pins = PUBLIC | dict(enumerate(text, len(CT) - len(text)))
        if possible(pins) and any(possible(pins | dict(enumerate(s, 34))) for s in seq):
            accepted.add(phrase)
    return accepted


def main():
    obj = read(HERE / "results.json")
    saved = read(HERE / "examples.json")
    assert (
        saved["alphabet"],
        saved["width"],
        saved["column_start"],
        saved["pair_start"],
        saved["initial_shift"],
        saved["direction"],
    ) == (AZ, 9, 1, 1, 0, "forward")
    old = read(HERE.parent / "anchors_endings" / "results.json")["trials"]
    assert old[0]["cipher"] == CT
    counts = windows()
    assert len(counts) == sum(obj["language"].values())
    assert len({s.replace(" ", "") for s in counts}) == obj["n_spellings"]
    num = 0
    for idx, (trial, parent) in enumerate(zip(obj["trials"], old, strict=True)):
        ct = parent["cipher"]
        source = trial["source"]
        assert source == parent["source"] and ct[:46] == CT[:46] and ct[57:94] == CT[57:94]
        if source.endswith("shuffle"):
            ref = CT if source == "actual_shuffle" else old[idx - 1]["cipher"]
            assert Counter(ct) == Counter(ref)
        for mode, record in trial["conditions"].items():
            limit = 3 if mode == "small" else 13
            assert not record["pending"] and not record["capped"]
            assert record["tests"] <= obj["cap"]
            bank = saved["keys"][f"{idx}_{mode}"]
            prev = parent["conditions"][mode]
            if idx == 0:
                rows = record["accepted"]
                legal = {s for s, _ in prev["finish"]["accepted"]}
                high = upper(limit, prev["finish"]["accepted"], counts)
                print(mode, len(rows), len(high), sorted(high - rows.keys())[:5])
                assert high == set(rows)
                assert set(bank["proofs"]) == {s.replace(" ", "") for s in rows}
                for s, (n, full) in rows.items():
                    assert counts[s] == n and full in legal
                    assert bank["proofs"][s.replace(" ", "")][0] == full
                starts = Counter()
                for phrase in rows:
                    words = phrase.split()
                    loc = 98 - len("".join(words))
                    for word in words:
                        if loc >= 93:
                            starts[str(loc)] += 1
                        loc += len(word)
                assert dict(starts) == record["stats"]["any"]["starts"]
            else:
                assert sorted(bank["proofs"]) == record["stats"]["any"]["pairs"]
            if source == "positive":
                assert record["planted_tail"] and record["planted_full"]
                assert prev["both"]["recovered"]
            for name, (full, tail, ex) in bank["proofs"].items():
                assert name == (tail if idx == 0 else tail[-5:-3])
                assert full[10:12] == tail[-5:-3] and ex["pt"].endswith(tail)
                assert ex["pt"][34:].startswith(full)
                ds, odd, pairs, _ = unpack(ex, bank["blocks"], ct, 9, ONE_BASED, both=False)
                assert odd and pairs and all(min(d, 26 - d) <= limit for d in ds)
                num += 1
    print("verified", num, "saved examples")


if __name__ == "__main__":
    main()
