"""H196　空白の全配置の列挙、後ろ向きの計算と全合成文の再暗号化。"""

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random

import numpy as np

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "running_key_followup/clue_blind"
RESULT = json.loads((HERE / "results.json").read_text(encoding="utf8"))
CHARS = AZ + " "
SEED = 19635
ERRORS = []


def corpora():
    whole = {}
    for row in json.loads((SOURCE / "corpus_manifest.json").read_text("utf8"))["books"]:
        ident = row["pg_id"]
        raw = (SOURCE / f"corpus_cache/pg{ident}.txt").read_bytes()
        assert sha256(raw).hexdigest() == row["raw_sha256"]
        body = raw.decode("utf8", errors="replace").split("***", 2)[2].rsplit("***", 2)[0]
        body = re.sub(r"(?<=[a-zA-Z])['’](?=[a-zA-Z])", "", body)
        words = [w.upper() for w in re.findall("[a-zA-Z]+", body)]
        assert sum(map(len, words)) == row["clean_alpha_len"]
        whole[ident] = words
    return whole


class Language:
    def __init__(self, books):
        # 各長さの連続記号を一度ずつ集計して、後ろから既知の綴りを照合する。
        pieces = Counter()
        for words in books:
            joined = " ".join(words)
            for n in range(1, 7):
                pieces.update(m.group(1) for m in re.finditer("(?=(.{" + str(n) + "}))", joined))
        histories = sorted({key[:-1] for key in pieces}, key=lambda k: (len(k), k))
        assert len(histories) == RESULT["contexts"]
        self.inside = {}
        self.projections = {}
        loc = self.loc = {s: j for j, s in enumerate(histories)}
        n = len(histories)
        probs = self.p = np.empty((27, n))
        follow = self.jump = np.zeros((27, n), dtype=np.int32)
        for i, h in enumerate(histories):
            vec = np.array([pieces.get(h + c, 0) for c in CHARS], dtype=float)
            vec += 10 * probs[:, loc[h[1:]]] if h else 0.5
            if h.endswith(" "):
                vec[26] = 0
            probs[:, i] = vec / vec.sum()
            for j, c in enumerate(CHARS):
                state = (h + c)[-5:]
                while state not in loc:
                    state = state[1:]
                follow[j, i] = loc[state]
        del pieces
        self.future = {}

    def reverse(self, end, symbol=None):
        """各履歴から条件を満たして終点の値に至る重みを求める。"""
        f = np.zeros(len(self.loc))
        for j in range(26) if symbol is None else [AZ.index(symbol)]:
            f += self.p[j] * end[self.jump[j]]
        return f + self.p[26] * f[self.jump[26]]

    def projection(self, word):
        if word in self.projections:
            return self.projections[word]
        # 観測語内の2^(長さ-1)個の切れ目の配置をそのまま列挙する。
        counts = defaultdict(float)
        inner = np.zeros(len(word) - 1)
        for spaces in product(("", " "), repeat=len(word) - 1):
            row = word[0] + "".join(gap + c for gap, c in zip(spaces, word[1:]))
            state, weight = 0, 1.0
            for x in row:
                j = CHARS.index(x)
                weight *= self.p[j, state]
                state = self.jump[j, state]
            counts[state] += weight
            inner += weight * np.array(spaces, dtype=bool)
        self.inside[word] = inner / sum(counts.values())
        self.projections[word] = (
            np.array(list(counts)),
            np.array(list(counts.values())) / sum(counts.values()),
        )
        return self.projections[word]

    def joint(self, word, d):
        states, weights = self.projection(word)
        if d not in self.future:
            entries = []
            for letter in AZ:
                q = self.reverse(np.ones(len(self.loc)), letter)
                for _ in range(d - 2):
                    q = self.reverse(q)
                entries.append(q)
            self.future[d] = np.array(entries)
        out = np.zeros((2, 26, 26))
        for h, mass in zip(states, weights):
            t = self.jump[26, h]
            for i in range(26):
                out[0, i] += mass * self.p[i, h] * self.future[d][:, self.jump[i, h]]
                out[1, i] += mass * self.p[26, h] * self.p[i, t] * self.future[d][:, self.jump[i, t]]
        return out

    def phrase(self, word, gap, seq):
        ids, w = self.projection(word)
        z = np.ones(len(self.loc))
        for c in reversed(seq):
            z = self.reverse(z, c)
        for _ in range(gap):
            z = self.reverse(z)
        return w @ z[ids]

    def predict_break(self, word):
        # 異なる空白配置を同一履歴にまとめ、保留試料の語末確率を求める。
        dist = {0: 1.0}
        for k, c in enumerate(word):
            x = AZ.index(c)
            nxt = defaultdict(float)
            for h, w in dist.items():
                nxt[self.jump[x, h]] += w * self.p[x, h]
                if k:
                    t = self.jump[26, h]
                    nxt[self.jump[x, t]] += w * self.p[26, h] * self.p[x, t]
            dist = nxt
        return sum(q * self.p[26, i] for i, q in dist.items()) / sum(dist.values())


def compare(obs, ref):
    assert abs(obs.sum() - 1) < 1e-10
    ERRORS.append(abs(obs[1].sum() - ref["break"]))
    for k, raw in [("any", obs), ("start", obs[1]), ("inside", obs[0])]:
        q = raw.reshape((-1, 26)).sum(axis=0) / raw.sum()
        ERRORS.append(np.abs(q - np.array(ref[k]["A_to_Z"])).max())
        assert AZ[int(np.argmax(q))] == ref[k]["order"][0]
    assert max(ERRORS) < 1e-11


def real(language):
    observed = {x: (i + 1 + AZ.index(CT[i])) % 2 for i, x in PUBLIC.items()}
    free = [x for x in AZ if x not in observed]
    partitions = []
    for extra in combinations(free, 13 - sum(observed.values())):
        partitions.append([observed.get(x, int(x in extra)) for x in AZ])
    group = np.array(partitions, dtype=float)
    assert len(group) == 1716
    for stop, d in [(34, 2), (74, 4)]:
        word = next(w for i, w in CRIBS.items() if i + len(w) == stop)
        x = (stop + 1 + AZ.index(CT[stop])) % 2
        y = (stop + d + AZ.index(CT[stop + d - 1])) % 2
        out = language.joint(word, d)
        compare(out, RESULT["real"][str(stop)]["english"])
        follow = RESULT["real"][str(stop)]["following"]
        internal = RESULT["real"][str(stop)]["internal"]
        compare(out.swapaxes(1, 2), follow["english"])
        assert (
            max(
                abs(language.inside[word][j] - internal[str(stop - len(word) + 1 + j)])
                for j in range(len(word) - 1)
            )
            < 1e-11
        )
        after = out * ((group == x).astype(float).T @ (group == y).astype(float))
        compare(after / after.sum(), RESULT["real"][str(stop)]["parity"])
        compare(after.swapaxes(1, 2) / after.sum(), follow["parity"])
        for distance in [2, 4]:
            item = RESULT["held"][str(stop - 4 + distance)]
            assert item["answer"] == PUBLIC[stop - 5 + distance]
            compare(language.joint(word[:-4], distance), item["prediction"])
    for seq, row in RESULT["phrases"].items():
        gap = 10 - len(seq)
        word = CRIBS[min(CRIBS)]
        result = language.phrase(word, gap, seq)
        extra = language.phrase(word, gap, seq + "O")
        assert abs(result / row["weight"] - 1) < 1e-11 and abs(extra / result - row["next_O"]) < 1e-11
    print("実物・保留の分布の最大絶対差", max(ERRORS), flush=True)


def encode(pt, pinned, ordinal):
    rng = Random(SEED * 10000 + ordinal)
    secret = rng.sample(AZ, 26)
    values = []
    for i, x in enumerate(pt, 1):
        a = rng.randrange(13)
        # 刻字順から引き戻す全26文字の逆表を構成し、正方向にも照合する。
        table = [secret[13 * ((index + i) % 2) + (index // 2 - a) % 13] for index in range(26)]
        y = AZ[table.index(x)]
        assert table[AZ.index(y)] == x
        values.append(y)
    code = "".join(values)
    loose = [j for j in range(len(pt)) if j not in pinned]
    other = loose.copy()
    rng.shuffle(other)
    for target, source in zip(loose, other):
        values[target] = code[source]
    assert all(code[i] == values[i] for i in pinned) and sorted(code) == sorted(values)
    return code, "".join(values)


def check_bins(language, words, name, digest, offset):
    text = "".join(words)
    ends = set()
    j = 0
    for word in words:
        j += len(word)
        ends.add(j)
    sample = RESULT["samples"][str(name)]
    if isinstance(name, int):
        options = range(0, len(text) - 96, 97)
        starts = sorted(Random(SEED + name).sample(options, min(1024, len(options))))
        assert starts == sample["offsets"]
        for entry in starts:
            pt = text[entry : entry + 97]
            code, other = encode(pt, set(PUBLIC) | {35, 77}, offset)
            digest.update((pt + code + other).encode())
            offset += 1
    for cut, width, d in [(34, 13, 2), (74, 11, 4)]:
        record = sample["probes"][str(cut)]
        result = record["english"]
        stops = [j + cut for j in starts] if isinstance(name, int) else range(width, len(text) - d + 1)
        true = []
        scores = []
        for i in stops:
            if not isinstance(name, int):
                code, other = encode(text, set(range(i - width, i)) | {i + d - 1}, offset)
                digest.update((text + code + other).encode())
                offset += 1
            true.append(i in ends)
            scores.append(language.predict_break(text[i - width : i]))
        assert len(scores) == record["n"] and sum(true) == record["ends"]
        good = [round(s, 10) for yes, s in zip(true, scores) if yes]
        bad = np.sort([round(s, 10) for yes, s in zip(true, scores) if not yes])
        auc = (
            (np.searchsorted(bad, good) + np.searchsorted(bad, good, side="right")).mean() / len(bad) / 2
        )
        assert abs(auc - result["auc"]) < 1e-10
        assert sum((s > 0.5) == yes for s, yes in zip(scores, true)) == result["correct"]
        for k, b in enumerate(result["bins"]):
            block = [yes for yes, s in zip(true, scores) if int(s * 10) == k]
            assert sum(block) == b["true"] and len(block) == b["n"]
    return offset


def main():
    docs = corpora()
    model = Language(list(docs.values())[:6])
    real(model)
    test = dict(list(docs.items())[6:])
    all_sections = build_k123_payload()
    for k in ("k1", "k2", "k3"):
        test[k] = re.findall("[A-Z]+", all_sections[k]["readable_plaintext"])
    digest = sha256()
    n = 0
    for k, words in test.items():
        n = check_bins(model, words, k, digest, n)
    assert n == RESULT["synthetic_n"] and digest.hexdigest() == RESULT["synthetic_hash"]
    print("全合成の再暗号化・度数保存、英文だけの語末判定とAUCを照合", n)


if __name__ == "__main__":
    main()
