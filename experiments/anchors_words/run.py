"""全ての単語境界を周辺化して36番目と78番目の文字の順位を調べる。"""

import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from experiments.crib_parity_english.run import encoded_bits
from experiments.position36_language.run import np, positive, shuffle, split_tables
from k4.data import CRIB_CHARS, CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "running_key_followup/clue_blind"
SEED = 18836
(S, first), (T, last) = sorted(CRIBS.items())
U, V = S + len(first), T + len(last)
UNKNOWN = [i for i in range(len(CT)) if i not in CRIB_CHARS]
FREE = [i for i in UNKNOWN if i not in (35, 77)]
ROWS, TAGS = split_tables(CT, {i: AZ.index(x) for i, x in CRIB_CHARS.items()})
assert (S, T - U, len(CT) - V) == (21, 29, 23)
assert len(ROWS) == 1716 and TAGS["O"] == TAGS["I"] == encoded_bits(CT)[35] == 1
assert TAGS["N"] == encoded_bits(CT)[77] == 0


def read_books():
    metadata = json.loads((CACHE / "corpus_manifest.json").read_text("utf8"))["books"]
    authors = {}
    for rec in metadata:
        num = rec["pg_id"]
        raw = (CACHE / f"corpus_cache/pg{num}.txt").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == rec["raw_sha256"]
        text = raw.decode("utf8", errors="replace")
        begin = text.index("***", text.index("*** START OF") + 3) + 3
        body = text[begin : text.rindex("*** END OF")]
        words = [
            w.replace("’", "").replace("'", "").upper()
            for w in re.findall(r"[A-Za-z]+(?:[’'][A-Za-z]+)*", body)
        ]
        assert sum(map(len, words)) == rec["clean_alpha_len"]
        authors[num] = words
    assert len(authors) == 8
    return authors


def data():
    books = read_books()
    train, test = list(books)[:6], list(books)[6:]
    freq = Counter(w for num in train for w in books[num] if 2 <= len(w) <= 12 or w in ("A", "I", "X"))
    return freq, {num: books[num] for num in test}


def windows(words, n):
    output = []
    text = "".join(words)
    edges = [0]
    for w in words:
        edges.append(edges[-1] + len(w))
    known = set(edges)
    for k in edges:
        if k + n in known:
            output.append(text[k : k + n])
    return output


def examples(test, rng):
    sets = {n: [part for book in test.values() for part in windows(book, n)] for n in (21, 29, 23)}
    middle = {x: [w for w in sets[29] if w[1] == x] for x in "IO"}
    end = [[], []]
    for w in sets[23]:
        end[int(w[3] == "N")].append(w)

    def pick(arr):
        return arr[int(rng.integers(len(arr)))]

    for x in "IO":
        for label in range(2):
            for _ in range(128):
                row = pick(ROWS)
                while True:
                    tail = pick(end[label])
                    if row[AZ.index(tail[3])] == 0:
                        break
                pt = pick(sets[21]) + first + pick(middle[x]) + last + tail
                _, code = positive({"plaintext_97": pt}, row[None], rng)
                assert pt[35] == x and (pt[77] == "N") == label
                yield code, pt[35] + pt[77]


def samples(test):
    rng = np.random.default_rng(SEED)
    trials = [CT] + [shuffle(CT, FREE, rng) for _ in range(999)]
    labels = []
    for code, label in examples(test, rng):
        trials.extend([code, shuffle(code, FREE, rng)])
        labels.append(label)
    return trials, labels


def auc(a, b):
    return float(np.mean(a[:, None] > b) + np.mean(a[:, None] == b) / 2)


def rank(values):
    upper = int(np.sum(values >= values[0] - 1e-13))
    lower = int(np.sum(values <= values[0] + 1e-13))
    return {
        "above": upper - 1,
        "below": lower - 1,
        "two_sided": min(1.0, 2 * min(upper, lower) / len(values)),
        "quantiles": np.quantile(values[1:], [0.005, 0.5, 0.995]).tolist(),
    }


def lines(freq, trials):
    yield f"{len(freq)} {len(ROWS)} {len(trials)}"
    total = freq.total()
    for word, num in sorted(freq.items()):
        yield f"{word} {num / total:.17g}"
    for row in ROWS:
        yield "".join(map(str, row.tolist()))
    for text in trials:
        bits = encoded_bits(text)
        assert bits[35] == 1 and bits[77] == 0
        yield "".join(str(bits[i]) for i in UNKNOWN)


def summary(row):
    z, i, o, n, both = map(float, row)
    return {"log_mass": float(np.log(z)), "I": i, "O": o, "N": n, "I_vs_O": i / (i + o), "I_and_N": both}


def main():
    freq, test = data()
    trials, labels = samples(test)
    with tempfile.TemporaryDirectory(prefix="k4_h188_") as temp:
        exe, source = Path(temp) / "calc.exe", Path(temp) / "input"
        source.write_text("\n".join(lines(freq, trials)) + "\n", encoding="ascii")
        subprocess.run(["rustc", str(HERE / "model.rs"), "-O", "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe), str(source)]).decode("ascii")
    vals = np.array([list(map(float, s.split())) for s in out.splitlines()])
    assert vals.shape == (2025, 5) and np.isfinite(vals).all() and (vals > 0).all()
    result = {
        "seed": SEED,
        "rows": len(ROWS),
        "words": len(freq),
        "tokens": freq.total(),
        "test": list(test),
        "actual": summary(vals[0]),
        "hidden": summary(vals[-1]),
        "null_likelihood": rank(np.log(vals[:1000, 0])),
    }
    for field, estimate, hit in [
        ("I_vs_O", vals[:, 1] / (vals[:, 1] + vals[:, 2]), [w[0] == "I" for w in labels]),
        ("N", vals[:, 3], [w[1] == "N" for w in labels]),
    ]:
        yes = np.array(hit)
        pos, neg = estimate[1000:-1:2], estimate[1001:-1:2]
        result[field] = {
            "contrast": rank(estimate[:1000]),
            "auc": auc(pos[yes], pos[~yes]),
            "shuffled_auc": auc(neg[yes], neg[~yes]),
            "mean_yes": float(pos[yes].mean()),
            "mean_no": float(pos[~yes].mean()),
        }
    print(result, flush=True)
    result["ordered_rows"] = vals.tolist()
    result["labels"] = labels
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
