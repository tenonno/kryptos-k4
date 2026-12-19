"""H246 48冊の連続窓を一度ずつ走査する。"""

import gzip
import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import clean_to_alpha
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 24616
FRONT, BACK = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
STYLES = {"first16": (16, (0,)), "second16": (16, (1,)), "both24": (24, (0, 1))}
U = [i for i in range(len(CT)) if i not in PUBLIC]
CASES = [
    "raw",
    "front",
    "back",
    "pinned",
    "pins_shuffled",
    "unknown_shuffled",
    "slide",
    "slide_shuffled",
]
CASES += ["projected", "projected_shuffled", "projected_slide", "projected_slide_shuffled"]
FILTERS = ["all", "M", "MR", "MR_max", "MR_direct", "MR_sizes"]
FIELDS = [
    "n",
    "base",
    "L",
    "le",
    "R",
    "largest",
    "exposure",
    "repeats",
    "direct",
    "same_layout",
    "compatible",
    "plus",
    "plus_le",
    "plus_R",
    "R_ge",
    "exposure_le",
    "equal",
    "saturated",
    "comp_le",
    "same_plus_R",
    "same_plus_le",
    "comp_direct_sizes",
]


def save_gz(file, data):
    with gzip.GzipFile(filename=str(HERE / file), mode="wb", mtime=0) as f:
        f.write(json.dumps(data, separators=(",", ":")).encode())


def read_book(entry):
    text = clean_to_alpha(path(entry).read_bytes().decode("utf8", errors="replace"))
    assert len(text) == entry["alpha_len"]
    assert hashlib.sha256(text.encode()).hexdigest() == entry["alpha_sha256"]
    return text


def compile_scan(directory):
    exe = Path(directory) / "scan.exe"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-C",
            "codegen-units=1",
            "-O",
            str(HERE / "scan.rs"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def book_seed(entry):
    return (entry["pg_id"] << 32) | SEED


def scan(exe, text, seed):
    header = bytes(AZ.index(PUBLIC[i]) if i in PUBLIC else 255 for i in range(len(CT)))
    meta = bytes(map(AZ.index, CT)) + bytes([len(FRONT)]) + seed.to_bytes(8, "little")
    data = header + meta + text.encode().translate(bytes.maketrans(AZ.encode(), bytes(range(26))))
    result = subprocess.run([str(exe)], input=data, capture_output=True, check=True)
    lines = iter(result.stdout.splitlines())
    out = {}
    for case in CASES:
        out[case] = {}
        for style in STYLES:
            bank = {}
            for kind in FILTERS:
                values = dict(zip(FIELDS, map(int, next(lines).split()), strict=True))
                if case.startswith("slide") and kind == "all":
                    assert not any(values.values())
                    continue
                if case.startswith("projected"):
                    if kind == "all":
                        bank["exact"] = values
                    else:
                        assert not any(values.values())
                    continue
                if kind == "all":
                    assert values["n"] == len(text) // 97
                bank[kind] = values
            out[case][style] = bank
    assert next(lines, None) is None
    return out


def summarize(books):
    summary = {}
    for group in GROUPS:
        subset = [x for x in books if x["split"] == group]
        result = {
            "books": len(subset),
            "disjoint": sum(x["alpha_len"] // 97 for x in subset),
            "n_slide": sum(x["alpha_len"] - 96 for x in subset),
        }
        for case in CASES:
            result[case] = {}
            for style in STYLES:
                result[case][style] = {}
                for kind in subset[0]["data"][case][style]:
                    sums = Counter()
                    for book in subset:
                        sums.update(book["data"][case][style][kind])
                    result[case][style][kind] = dict(sums)
        summary[group] = result
    return summary


def main():
    books = []
    with tempfile.TemporaryDirectory(prefix="k4_h246_") as folder:
        exe = compile_scan(folder)
        for n, entry in enumerate(ITEMS):
            fields = ["split", "pg_id", "author", "alpha_len", "alpha_sha256"]
            book = {key: entry[key] for key in fields}
            book["seed"] = book_seed(entry)
            book["data"] = scan(exe, read_book(entry), book["seed"])
            books.append(book)
            print(f"{n + 1}/{len(ITEMS)} pg{entry['pg_id']}", flush=True)
    save_gz("books.json.gz", books)
    summed = summarize(books)
    out = {
        "seed": SEED,
        "disjoint": "1,98,... each full 97, 1-based",
        "slide": "1,2,... each full 97, 1-based, matched multiplicities only",
        "groups": summed,
    }
    (HERE / "corpus.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf8")
    for style in STYLES:
        for group in GROUPS:
            row = summed[group]["pinned"][style]["MR"]
            print(style, group, row["le"], row["n"])


if __name__ == "__main__":
    main()
