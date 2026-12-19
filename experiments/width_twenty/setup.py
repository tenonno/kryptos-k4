"""H259　方式の一時指定と採点用の人工暗号の準備。"""

import gzip
import json
from contextlib import contextmanager
from pathlib import Path
from random import Random

from experiments.width_contacts import run as h246
from experiments.width_markov import constraints as h243
from experiments.width_sampler.verify import table
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 25920
STYLE = "second20"
W = 20
STARTS = (1,)


@contextmanager
def selected():
    originals = []
    try:
        for d in (h243.STYLES, h246.STYLES):
            originals.append((d, d.copy()))
            d.clear()
            d[STYLE] = (W, STARTS)
        yield
    finally:
        for d, old in originals:
            d.clear()
            d.update(old)


def save(name, payload):
    path = HERE / name
    if name.endswith(".gz"):
        raw = json.dumps(payload, separators=(",", ":")).encode()
        path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    else:
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf8")


def load(name):
    raw = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def generate():
    src = load("../width_contacts/samples.json.gz")["bank"]
    occupied = set()
    originals = load("../width_markov/samples.json.gz")["bank"]
    rng = Random(SEED)
    used = []
    strict = []
    for x in originals:
        if x["style"] == "second16":
            out = h243.generate(x["plain"], STYLE, rng)
            assert out
            used.append({**out, **table(out["cipher"]), "index": x["index"]})
    for i, x in enumerate(src):
        if x["regime"] != "distinct" or x["style"] != "second16" or x["pg_id"] in occupied:
            continue
        occupied.add(x["pg_id"])
        out = h246.generate(x["plain"], STYLE, "distinct", rng)
        assert out
        strict.append({**out, **table(out["cipher"]), "style": STYLE, "source": i, "pg_id": x["pg_id"]})
        if len(strict) == 12:
            break
    assert len(used) == 48 and len(strict) == 12
    save(
        "controls.json.gz",
        {
            "permitted": used,
            "distinct": strict,
            "seed": SEED,
            "direction": "forward",
            "first_phase": 1,
            "alphabet": AZ,
        },
    )


if __name__ == "__main__":
    with selected():
        generate()
