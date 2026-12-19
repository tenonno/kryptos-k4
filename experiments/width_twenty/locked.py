"""H259　公開から移る全ての位置と41の刻字も固定した同一行の対照。"""

from experiments.width_markov.constraints import U
from experiments.width_twenty.run import CT, Method, engine, h255, material, sample
from experiments.width_twenty.setup import SEED, STYLE, load, save


def pinned(st):
    return {j: st.fixed[st.roots[j]] for j in U if st.roots[j] in st.fixed}


def run():
    model, _ = material()
    sources = load("controls.json.gz")["distinct"]
    samples = []
    for i, c in enumerate([CT] + [x["cipher"] for x in sources]):
        idx = None if i == 0 else i - 1
        anchors = pinned(h255.design(c, STYLE))
        keep = set(anchors) | {40}
        groups = [[j for j in g if j not in keep] for g in h255.bins(c, STYLE)]
        groups = [g for g in groups if len(g) > 1]
        for rep in range(39 if i == 0 else 1):
            seed = SEED * 1000 + 2000 + len(samples)
            moved, trial = h255.shuffle(c, STYLE, groups, seed)
            stats = {
                "pinned": [j + 1 for j in anchors],
                "trial": trial,
                "movable": sum(map(len, groups)),
            }
            meta = {"kind": "locked", "index": idx, "rep": rep, "seed": seed, "cipher": moved, **stats}
            if moved is None:
                rec = meta | {"status": "unknown_draw"}
            else:
                state = h255.design(moved, STYLE)
                stats["distance"] = sum(x != y for x, y in zip(c, moved, strict=True))
                if isinstance(state, str):
                    rec = meta | stats | {"status": "impossible", "reason": state}
                else:
                    assert pinned(state) == anchors
                    rec = sample(Method(moved, model), "locked", rep, idx, seed, **stats)
            samples.append(rec)
            if len(samples) % 10 == 0:
                print(len(samples), rec["status"], rec.get("logZ"), flush=True)
    save("locked.json.gz", samples)


if __name__ == "__main__":
    with engine():
        run()
