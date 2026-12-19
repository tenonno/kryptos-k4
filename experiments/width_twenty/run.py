"""H259　周期20の同時制約と、全く同じ並び替えの下での二字組の再構成効果。"""

import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.width_domains.filters import draw
from experiments.width_linked_digraph.model import State
from experiments.width_matched import run as h255
from experiments.width_sampler import runner
from experiments.width_sampler.run import BURN, COUNT, STEPS
from experiments.width_sampler.runner import CT, FULL, Design, material
from experiments.width_sampler.verify import table
from experiments.width_twenty.setup import HERE, SEED, STYLE, load, save, selected


class Distinct(State):
    """必要な統合にない行の重複を初期値でも防ぐ。"""

    def pack(self, rng):
        return self.key, self.rows


class Method(Design):
    def __init__(self, c, model):
        super().__init__(c, STYLE, model)
        self.state = Distinct(**vars(self.state))


def remap(c, shuffled, groups):
    order = FULL.copy()
    for g in groups:
        index = {c[i]: i for i in g}
        # 未知間の共有マスは動かしていないので、移動元は一意。
        assert len(index) == len(g)
        for i in g:
            order[i] = index[shuffled[i]]
    assert sorted(order) == FULL and "".join(c[i] for i in order) == shuffled
    return order


def sample(d, kind, j, idx, seed, order=FULL, **stats):
    report = {
        "kind": kind,
        "rep": j,
        "index": idx,
        "seed": seed,
        "order": [i + 1 for i in order],
        "style": STYLE,
        "cipher": d.code,
        "fixed": len(d.allowed[40]) == 1,
        "rows": len(d.state.rows),
        **table(d.code),
        **stats,
    }
    try:
        outcome = d.sample(seed, STEPS, BURN, COUNT, order, kind == "relaxed")
    except ValueError as exc:
        if isinstance(exc.args[0], tuple) and exc.args[0][0] == "initial":
            return report | {"status": "unknown_start"}
        raise
    return report | outcome | {"status": "ok"}


def paired(d, idx, seed, j, groups):
    c = d.code
    moved, trial = h255.shuffle(c, STYLE, groups, seed)
    fixed = {"index": idx, "rep": j, "seed": seed, "trial": trial, "movable": sum(map(len, groups))}
    if moved is None:
        return [fixed | {"kind": kind, "status": "unknown_draw"} for kind in ("matched", "within")]
    order = remap(c, moved, groups)
    stats = {
        "distance": sum(x != y for x, y in zip(c, moved, strict=True)),
        "trial": trial,
        "movable": fixed["movable"],
    }
    st = h255.design(moved, STYLE)
    if isinstance(st, str):
        rebuilt = (
            fixed | stats | {"kind": "matched", "status": "impossible", "reason": st, "cipher": moved}
        )
    else:
        new = Method(moved, d.model)
        assert new.state.key == d.state.key
        rebuilt = sample(new, "matched", j, idx, seed, **stats)
    # 同じ乱数種・同じ刻字順で、制約だけを元の位置に残した対照。
    moved_order = sample(d, "within", j, idx, seed, order, **stats)
    return [rebuilt, moved_order]


def experiments():
    model, _ = material()
    entries = load("controls.json.gz")["distinct"]
    for i, c in enumerate([CT] + [e["cipher"] for e in entries]):
        idx = None if i == 0 else i - 1
        d = Method(c, model)
        base = SEED * 1000 + i * 100
        for j in range(4 if i == 0 else 1):
            yield [sample(d, "actual" if i == 0 else "synthetic", j, idx, base + j)]
        if i == 0:
            for j in range(2):
                yield [sample(d, "relaxed", j, idx, base + 4 + j)]
        for j in range(19 if i == 0 else 1):
            seed = base + 6 + j
            order = draw(c, d.bins, Random(seed))
            yield [sample(d, "shuffle", j, idx, seed, order)]
        groups = h255.bins(c, STYLE)
        for j in range(39 if i == 0 else 1):
            yield paired(d, idx, base + 25 + j, j, groups)


def main():
    start = perf_counter()
    path = HERE / "progress.tmp.gz"
    previous = load(path.name) if path.exists() else []
    results = []
    for batch in experiments():
        results.extend(batch)
        if len(results) <= len(previous):
            assert results[-len(batch) :] == previous[len(results) - len(batch) : len(results)]
        save(path.name, results)
        if len(results) < 9 or len(results) % 10 <= 1:
            last = results[-1]
            print(
                len(results),
                last["kind"],
                last["status"],
                round(last.get("logZ", 0), 3),
                round(last.get("A", 0), 3),
                round(perf_counter() - start, 1),
                flush=True,
            )
    assert len(results) == 151
    path.replace(HERE / "samples.json.gz")


@contextmanager
def engine():
    with selected(), tempfile.TemporaryDirectory(dir=HERE) as tmp:
        runner.BIN = Path(tmp) / ("h259" + runner.BIN.suffix)
        subprocess.run(
            [
                "rustc",
                "--edition",
                "2021",
                "-C",
                "opt-level=3",
                "-C",
                "target-cpu=native",
                "-C",
                "codegen-units=1",
                str(runner.HERE / "engine.rs"),
                "-o",
                str(runner.BIN),
            ],
            check=True,
        )
        yield


if __name__ == "__main__":
    with engine():
        main()
