"""H276　採点の範囲、鍵を渡さない入力、逐次重点抽出と検算用の記録。"""

import gzip
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from experiments.position36_language.run import load_data
from experiments.width_double_grid.core import Engine, Rule, repeats
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps

HERE = Path(__file__).resolve().parent
EXE = HERE.parents[1] / "target" / ("h276.exe" if os.name == "nt" else "h276")
RULE = Rule(True, 13, "joint")
SEED = 27663
N = len(CT)
BEGIN = max(CRIBS)
LIVE = "".join("1" if i not in PUBLIC and not BEGIN - 7 <= i < BEGIN else "0" for i in range(N))
assert LIVE.count("1") == 66
HYP = ("base", "A", "AND A", "I FOUND A", "NDA", "X", "A NEW", "MY")
MODES = ("uniform", "English", "K1", "K2", "K3")
KINDS = ("broad", "matched")
PARTICLES = 4096
REPS = 2
NEG = 99


def pins(name):
    s = "" if name == "base" else name.replace(" ", "")
    return PUBLIC | dict(enumerate(s, BEGIN - len(s)))


def compile_engine():
    EXE.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-C",
            "opt-level=3",
            "-C",
            "codegen-units=1",
            "-C",
            "debug-assertions=yes",
            str(HERE / "engine.rs"),
            "-o",
            str(EXE),
        ],
        check=True,
    )


@lru_cache(None)
def models():
    pi, T, _ = load_data()
    base = np.vstack([T, pi])
    out = [np.ones_like(base), 26 * base]
    for text in (decrypt_k1(), decrypt_k2(), decrypt_k3_steps()["plaintext"]):
        count = np.zeros_like(base)
        ix = [AZ.index(x) for x in text]
        for j, b in enumerate(ix):
            count[-1, b] += 1
            if j:
                count[ix[j - 1], b] += 1
        count[:-1] += 20 * T
        count[-1] += 100 * pi
        out.append(26 * count / count.sum(axis=1, keepdims=True))
    assert np.allclose(np.array(out).sum(axis=2), 26)
    return np.array(out)


def layout(code):
    return tuple(tuple(repeats(code, s)) for s in (1, 2))


def prepare(code):
    e = Engine(code, 9)
    out = {}
    for name in HYP:
        state = e.prepare(RULE, pins(name))
        if isinstance(state, str):
            return None
        out[name] = state
    return out


def randomize(code, kind, n, rng):
    frozen = {i for i, f in enumerate(LIVE) if f == "0"}
    signature = layout(code)
    if kind == "matched":
        frozen.update({13, 35, *range(39, 44)})
        for edges in signature:
            for a, b in edges:
                frozen.update((a, b))
    groups = {}
    for i, x in enumerate(code):
        if i not in frozen:
            groups.setdefault(0 if kind == "broad" else AZ.index(x) % 2, []).append(i)
    saved = set()
    attempts = 0
    while len(saved) < n:
        attempts += 1
        if attempts > 500000:
            raise RuntimeError("対照生成上限", kind, len(saved), n)
        chars = list(code)
        for ids in groups.values():
            for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
                chars[i] = code[j]
        trial = "".join(chars)
        if trial == code or trial in saved:
            continue
        if kind == "matched" and layout(trial) != signature:
            continue
        if prepare(trial) is None:
            continue
        saved.add(trial)
        yield {
            "code": trial,
            "kind": kind,
            "draw": attempts,
            "moveable": N - len(frozen),
            "moved": sum(a != b for a, b in zip(trial, code, strict=True)),
        }


def sample_group(label, code, n, seed):
    assert prepare(code) is not None
    rng = Random(seed)
    data = [{"code": code, "kind": "original"}]
    for kind in KINDS:
        data.extend(randomize(code, kind, n, rng))
    for index, item in enumerate(data):
        item["id"] = f"{label}_{index:03}"
        item["group"] = label
        item["seed"] = rng.getrandbits(60)
    return data


def render(code, state, seed):
    roots, fixed, _, masks = state
    known = "".join(fixed.get(i, "-") for i in roots)
    return " ".join(map(str, (seed, code, *roots, known, LIVE, *masks)))


def evaluate(rows, particles=PARTICLES, reps=REPS):
    head = f"{particles} {reps} {len(MODES)} " + " ".join(map(str, models().ravel()))
    lines = [head]
    for row in rows:
        states = prepare(row["code"])
        for i, name in enumerate(HYP):
            lines.append(render(row["code"], states[name], row["seed"] + 1000 * i))
    return execute(lines, reps)


def execute(lines, reps):
    res = subprocess.run(
        [str(EXE)], check=False, input="\n".join(lines).encode("ascii"), capture_output=True
    )
    if res.returncode:
        raise ValueError(res.stderr.decode("utf8", errors="replace"))
    replies = iter(res.stdout.decode("ascii").splitlines())
    out = []
    for _ in lines[1:]:
        record = []
        for mode in MODES:
            samples = []
            for _ in range(reps):
                logz, pt, d = next(replies).split()
                samples.append([float(logz) if pt != "-" else None, pt, d])
            record.append(samples)
        out.append(record)
    assert next(replies, None) is None
    return out


def write_gz(name, data):
    with gzip.GzipFile(filename=str(HERE / name), mode="wb", mtime=0, compresslevel=6) as f:
        f.write(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())


def read_gz(name):
    with gzip.open(HERE / name, "rt", encoding="utf8") as f:
        return json.load(f)


def write_json(name, data):
    (HERE / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
