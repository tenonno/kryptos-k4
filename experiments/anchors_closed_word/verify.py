"""H231　公開語を1文字ずつ追う初期履歴、全長の鍵と語間の得点、首位の共通部分を検算する。"""

import gc
import json

from experiments.anchors_closed_word.run import HERE, NUM, SOURCES, WORD, Closed, source
from experiments.anchors_constrained_readings.verify import verify


def main():
    records = {}
    for name in SOURCES:
        folder = HERE / name
        model = Closed(source(name))
        # 公開13文字を連続で追う場合と、前の語に空白がある全ての場合に同じ履歴になる。
        histories = {0}
        for i, x in enumerate(WORD):
            if i and i <= len(WORD) - 4:
                histories |= {model.next[h, NUM[" "]] for h in histories}
            histories = {model.next[h, NUM[x]] for h in histories}
        assert {model.next[h, NUM[" "]] for h in histories} == {model.base}
        verify(folder, model)
        del model
        gc.collect()
        parent = HERE.parent
        old = (
            parent / "anchors_constrained_readings"
            if name == "original"
            else parent / "anchors_new_books" / name
        )
        a = json.loads((old / "results.json").read_text())
        b = json.loads((folder / "results.json").read_text())
        for trial, current in zip(a["trials"], b["trials"], strict=True):
            assert trial["cipher"] == current["cipher"]
            for k, r in current["scores"].items():
                assert trial["scores"][k]["old"] == r["old"]
        output = {}
        for key, score in b["trials"][0]["scores"].items():
            words = list(score["leaders"])
            assert score["decided"] and len(words) == 10
            output[key] = {
                "first": words[0],
                "previous": next(iter(a["trials"][0]["scores"][key]["leaders"])),
                "p": sum(w[4] == "P" for w in words),
                "t": sum(w[9] == "T" for w in words),
                "both": sum(w[4] == "P" and w[9] == "T" for w in words),
            }
        records[name] = output
        print(name, [s["first"] for s in output.values()], flush=True)
    (HERE / "summary.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
