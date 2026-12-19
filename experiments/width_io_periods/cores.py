"""H253　片方の公開区間を固定して、矛盾する最小の位置集合をすべて列挙する。"""

import json

from experiments.width_io_periods.run import HERE, MASKS, SEED, split, write
from experiments.width_linked_digraph.model import FRONT, HELD, STARTS, Problem, valid

CASES = [(16, "first"), (16, "second"), (20, "second"), (24, "both")]
TESTS = {"any": ({}, {}), **{pat: split(pat) for pat in MASKS}}
TESTS["I??N"] = ({35: "I", 41: "N"}, {})
TESTS["IION"] = split("IION")


def border(c, p, mode, front, test, proofs):
    base, other = (FRONT, HELD) if front else (HELD, FRONT)
    bits = {1 << k: j for k, j in enumerate(sorted(other))}
    assign, denied = TESTS[test]
    seed = f"{SEED}/{c}/{p}/{mode}/{front}/{test}/"
    minimal = []
    examples = {}
    done = set()

    def state(code):
        known = base | {j: other[j] for bit, j in bits.items() if code & bit} | assign
        st = Problem(c, p, True, True, mode, known).prepare()
        if isinstance(st, str):
            return None
        return None if any(st.fixed.get(st.roots[j]) in set(z) for j, z in denied.items()) else st

    def visit(code):
        if code in done or any(code & mask == code for mask in examples):
            return
        done.add(code)
        core = next((m for m in minimal if m & code == m), None)
        if core is None:
            st = state(code)
            if st is not None:
                proof = st.sample(
                    seed + str(code), lambda pt: all(pt[i] not in a for i, a in denied.items())
                )
                assert proof is not None, (seed, code)
                text = proof["pt"]
                proof["starts"] = [s for s in (0, 1) if valid(c, text, s)]
                assert set(STARTS[mode]) <= set(proof["starts"])
                support = sum(bit for bit, j in bits.items() if text[j] == other[j])
                assert support & code == code
                proofs.append(proof)
                examples[support] = len(proofs)
                return
            core = code
            for bit in bits:
                if core & bit and state(core ^ bit) is None:
                    core ^= bit
            minimal.append(core)
        # 成立し得る部分集合は矛盾の要素を少なくとも一つ外す。
        for bit in bits:
            if core & bit:
                visit(code ^ bit)

    visit((1 << len(other)) - 1)
    return {
        "minimal": sorted(
            ([i + 1 for bit, i in bits.items() if bit & m] for m in minimal), key=lambda x: (len(x), x)
        ),
        "examples": list(examples.values()),
    }


def main():
    settings = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    results = {}
    proofs = {}
    for label, sample in settings["cases"].items():
        bank = proofs[label] = []
        results[label] = {
            f"{p}_{mode}": {
                side: {
                    test: border(sample["cipher"], p, mode, side == "front", test, bank)
                    for test in TESTS
                }
                for side in ("front", "back")
            }
            for p, mode in CASES
        }
        print(label, len(bank), flush=True)
    write("certificates", proofs)
    (HERE / "cores.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
