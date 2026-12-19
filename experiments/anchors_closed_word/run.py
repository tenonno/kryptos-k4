"""H231　前半公開語の末尾4文字と1空白で初期履歴を固定する。"""

import gc
from collections import defaultdict
from pathlib import Path

from experiments.anchors_new_books.run import GROUPS, material, study
from experiments.anchors_our_plan.language import NUM, WORD, S, train
from experiments.anchors_words.run import read_books

HERE = Path(__file__).resolve().parent
SOURCES = ("original", *GROUPS)


class Closed:
    def __init__(self, m):
        self.p = m.p
        self.next = m.next
        self.future = m.future
        self.n = m.n
        self.advance = m.advance
        self.base = 0
        for ch in WORD[-4:] + " ":
            self.base = int(self.next[self.base, NUM[ch]])
        assert self.p[self.base, S] == 0

    def visible(self, text):
        assert text.startswith(WORD)
        weights = {self.base: 1.0}
        for ch in text[len(WORD) :]:
            j = NUM[ch]
            following = defaultdict(float)
            for h, mass in weights.items():
                following[self.next[h, j]] += mass * self.p[h, j]
                space = self.next[h, S]
                following[self.next[space, j]] += mass * self.p[h, S] * self.p[space, j]
            total = sum(following.values())
            weights = {k: v / total for k, v in following.items() if v}
        return weights


def source(name):
    if name == "original":
        return train(read_books(), False)[0]
    return material(name)[0]


def main():
    for name in SOURCES:
        folder = HERE / name
        folder.mkdir(exist_ok=True)
        model = Closed(source(name))
        print(name, model.n, flush=True)
        study(folder, model, capacity=16384)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
