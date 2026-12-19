"""H226　H224の同じ計算で、39と43の同時分布および10文字の最高点を保持する。"""

import gzip
import json
from pathlib import Path
from random import Random

from experiments.anchors_blind_pair.marginal import BASIC, PINS
from experiments.anchors_progression_range.columns import Grid, Mode
from experiments.anchors_six.run import (
    AZ,
    LETTER,
    NAMES,
    language,
    np,
    samples,
    scores,
    spell,
)

HERE = Path(__file__).resolve().parent
SEED = 22639
TOP = 10
D = AZ.index("D")


def order(y, n):
    return {spell(int(i), n): float(y[i]) for i in np.argsort(-y, kind="stable")[:TOP]}


def render(x, t, p):
    return (
        AZ[x] + AZ[BASIC[35]] + spell(t, 3) + "".join(AZ[BASIC[i]] for i in range(39, 42)) + spell(p, 2)
    )


class Totals:
    def __init__(self):
        self.mass = np.zeros((3, 26, 676))
        self.top = [[] for _ in range(3)]

    def visit(self, x, left, right, probs, rows, cols):
        for k in range(3):
            m = probs * rows[k, :, None] * cols[k]
            # 同じ39文字目の行をまとめて26×676の表に戻す。
            for l in range(26):
                self.mass[k, l, right] += m[left % 26 == l].sum(axis=0)
            flat = m.ravel()
            hot = np.argpartition(flat, -TOP)[-TOP:]
            if flat[hot].min() > 0:
                hot = np.flatnonzero(flat >= flat[hot].min())
            for idx in hot:
                if flat[idx] > 0:
                    r, c = divmod(int(idx), len(right))
                    self.top[k].append((-float(flat[idx]), render(x, int(left[r]), int(right[c]))))
            self.top[k] = sorted(self.top[k])[:TOP]

    def calculate(self, k):
        weight = self.mass[k].sum()
        if weight == 0:
            return None
        a = self.mass[k] / weight
        m = a.reshape(26, 26, 26)
        joint = m.sum(axis=2)
        given_p = a[LETTER].sum()
        given_d = joint[:, D].sum()
        pd = joint[LETTER, D]
        leaders = {s: float(-p / weight) for p, s in self.top[k]}
        return {
            "leaders": leaders,
            "mass": float(weight),
            "top_total": sum(leaders.values()),
            "joint": joint.tolist(),
            "pair_rank": int((joint > pd + 1e-14).sum()) + 1 if pd > 0 else None,
            "pd": float(pd),
            "p": float(given_p),
            "d": float(given_d),
            "ratio": float(pd / given_p / given_d) if given_p * given_d > 0 else None,
            "x39_43": order(joint.ravel(), 2),
            "x39_if_d": order(joint[:, D] / given_d, 1) if given_d else None,
            "x43_44_if_p": order(a[LETTER] / given_p, 2) if given_p else None,
        }


def independent(ct, pins):
    # 位置ごとに別の偶奇表。各群のアルファベット順とその回転数を記録する。
    q = [(AZ.index(c) + i + 1) % 2 for i, c in enumerate(ct)]
    assigned = {x: q[i] for i, x in pins.items()}
    assert all(assigned[x] == q[i] for i, x in pins.items())
    open_slots = 13 - sum(assigned.values())
    blank = sorted(set(AZ) - set(assigned))
    for j, x in enumerate(blank):
        assigned[x] = int(j < open_slots)
    groups = ["".join(x for x in AZ if assigned[x] == b) for b in (0, 1)]
    assert list(map(len, groups)) == [13, 13]
    pt = "".join(pins.get(i, groups[b][0]) for i, b in enumerate(q))
    rot = [(AZ.index(c) // 2 - groups[q[i]].index(pt[i])) % 13 for i, c in enumerate(ct)]
    return {"pt": pt, "odd": groups[1], "rotation": rot}


def main():
    rng = Random(SEED)
    original = json.loads((HERE.parent / "anchors_six/results.json").read_text())
    front, back = language()
    trials = []
    keys = []
    for (label, code, truth, i), row in zip(samples(), original["trials"], strict=True):
        ct = "".join(AZ[x] for x in code)
        assert row["cipher"] == ct and label == row["origin"] and i == row["index"]
        stats = Totals()
        check = scores(front, back, code, truth, stats.visit)
        assert check == row["scores"]
        data = {}
        grid = Grid(ct, 9)
        for k, name in enumerate(NAMES):
            report = stats.calculate(k)
            if report is not None:
                ref = check[name]
                assert abs(report["d"] - ref["43"]["prob"]) < 1e-12
                assert abs(report["p"] - ref["39"]["prob"]) < 1e-12
                refs = {}
                for s in report["leaders"]:
                    pins = PINS | dict(enumerate(s, 34))
                    example = (
                        independent(ct, pins)
                        if k == 0
                        else grid.solve(Mode(True, False, 3 if k == 1 else 13), pins, rng, [])
                    )
                    if example is None:
                        refs[s] = None
                    else:
                        assert example
                        refs[s] = len(keys)
                        keys.append(example)
                report["keys"] = refs
                if label == "actual":
                    print(
                        name,
                        report["ratio"],
                        report["pair_rank"],
                        list(report["leaders"].items())[:3],
                        report["pd"],
                        flush=True,
                    )
            data[name] = report
        trials.append({"origin": label, "cipher": ct, "scores": data})
        print(label, len(keys), flush=True)
    result = {
        "trials": trials,
        "seed": SEED,
        "alphabet": AZ,
        "width": 9,
        "initial_row": 0,
        "first_position": 1,
        "direction": "forward",
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    (HERE / "witnesses.json.gz").write_bytes(
        gzip.compress(json.dumps(keys, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
