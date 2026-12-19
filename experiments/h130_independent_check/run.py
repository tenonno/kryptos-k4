"""H130 の3位置の、独立な暗号方式による検算。"""

import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ
from experiments.gromark_forced_plaintext.gromark_forced_domains import (
    build_bipartite_components, expand_gromark, rot_mask,
)
from experiments.q3_clock_word_test.run_clock_word_test import (
    independent_forward_encrypt, load_199_settings, load_needed_transpositions,
    solve_simultaneous_cpsat, verify_k4_witness,
)

TARGET = {13: "S", 39: "T", 61: "E"}
PROBES = {**CRIB_CHARS, **TARGET}


def all_streams(base):
    numbers = np.arange(1, base**5)
    digits = np.empty((len(K4_CIPHERTEXT), len(numbers)), dtype=np.uint8)
    for i in range(5):
        digits[i] = numbers // base**(4-i) % base
    for i in range(5, len(digits)):
        digits[i] = (digits[i-5] + digits[i-4]) % base
    return digits


def fits(ct_idx, known, digits):
    pairs = [(i, AZ.index(p)) for i, p in known.items()]
    ok, groups = build_bipartite_components(ct_idx, pairs, digits)
    if not ok:
        return False
    choices = [[(rot_mask(g["p_mask"], s, 26), rot_mask(g["c_mask"], s, 26))
                for s in range(26 if j else 1)] for j, g in enumerate(groups)]

    def pack(j, used_p, used_c):
        if j == len(choices):
            return True
        return any(pack(j+1, used_p | p, used_c | c)
                   for p, c in choices[j] if not (used_p & p or used_c & c))

    return pack(0, 0, 0)


def gromark_scan(ct, bank):
    numeric = [AZ.index(c) for c in ct]
    result = {}
    for base, streams in bank.items():
        allowed = np.ones(streams.shape[1], dtype=bool)
        for i, j in itertools.combinations(CRIB_CHARS, 2):
            same_p, same_c = CRIB_CHARS[i] == CRIB_CHARS[j], ct[i] == ct[j]
            if same_p or same_c:
                allowed &= (streams[i] == streams[j]) == (same_p and same_c)
        rows = []
        for k in np.flatnonzero(allowed):
            digits = streams[:, k].tolist()
            if not fits(numeric, CRIB_CHARS, digits):
                continue
            possible, copied = [], []
            for i, p in TARGET.items():
                possible.append(fits(numeric, {**CRIB_CHARS, i: p}, digits))
                copied.append(any(ct[j] == ct[i] and digits[i] == digits[j] and q == p
                                  for j, q in CRIB_CHARS.items()))
            joint = all(possible) and fits(numeric, PROBES, digits)
            rows.append(dict(primer="".join(map(str, digits[:5])), possible=possible,
                             forced_by_public_repeat=copied, joint=joint))
        result[base] = dict(tested=streams.shape[1], public_survivors=len(rows),
                            possible=[sum(r["possible"][j] for r in rows) for j in range(3)],
                            forced_by_public_repeat=[sum(r["forced_by_public_repeat"][j]
                                                        for r in rows) for j in range(3)],
                            joint=sum(r["joint"] for r in rows), rows=rows)
    return result


def q3_existence(ct, settings, routes):
    numeric = [AZ.index(c) for c in ct]
    known = {i: AZ.index(c) for i, c in PROBES.items()}
    counts = dict(SAT=0, UNSAT=0, UNKNOWN=0)
    for s in settings:
        args = (routes[s["trans"]], s["dir"], s["lag"], s["mode"])
        result = solve_simultaneous_cpsat(numeric, known, *args, num_workers=1, time_limit_s=1)
        counts[result["status"]] += 1
        if result["status"] == "SAT":
            alphabet = "".join(AZ[j] for j in result["alphabet_idx"])
            primer = "".join(AZ[j] for j in result["primer_idx"])
            pt = verify_k4_witness(ct, CRIB_CHARS, tuple(TARGET), "".join(TARGET.values()),
                                   alphabet, primer, *args)
            return dict(counts=counts, witness=dict(setting=s, alphabet=alphabet,
                                                    primer=primer, pt=pt))
    return dict(counts=counts, witness=None)


def archived_q3(routes):
    pool = (HERE.parent / "q3_199_letter_domains/witness_pool.jsonl").read_text()
    letters = {i: set() for i in TARGET}
    counterexample = None
    for line in pool.splitlines():
        w = json.loads(line)
        pt = w["pt"]
        assert all(pt[i] == p for i, p in CRIB_CHARS.items())
        assert independent_forward_encrypt(pt, w["alphabet"], w["primer"], routes[w["trans"]],
                                           w["dir"], w["lag"], w["mode"]) == K4_CIPHERTEXT
        for i in TARGET:
            letters[i].add(pt[i])
        if counterexample is None and all(pt[i] != p for i, p in TARGET.items()):
            counterexample = w
    return dict(domains={i+1: "".join(sorted(d)) for i, d in letters.items()},
                witness_count=len(pool.splitlines()), counterexample=counterexample)


def main():
    rng = random.Random(131)
    bank = {b: all_streams(b) for b in (8, 10)}
    settings = load_199_settings()
    routes = load_needed_transpositions({s["trans"] for s in settings})
    pt = "".join(PROBES[i] if i in PROBES else rng.choice(AZ) for i in range(len(K4_CIPHERTEXT)))
    shuffled = "".join(rng.sample(K4_CIPHERTEXT, len(pt)))
    inputs = dict(K4=K4_CIPHERTEXT, shuffle=shuffled)
    base = rng.choice(list(bank))
    primer = [rng.randrange(base) for _ in range(5)]
    assert any(primer)
    digits = expand_gromark(primer, base, len(pt))
    a, b = ["".join(rng.sample(AZ, len(AZ))) for _ in range(2)]
    inputs["synthetic"] = "".join(b[(a.index(p)+k) % len(AZ)] for p, k in zip(pt, digits))
    results = {"seed": 131, "gromark": {}, "q3": {}, "q3_archive": archived_q3(routes)}
    for name, ct in inputs.items():
        results["gromark"][name] = gromark_scan(ct, bank)
    planted = "".join(map(str, primer))
    assert any(r["joint"] and r["primer"] == planted
               for r in results["gromark"]["synthetic"][base]["rows"])
    results["gromark_positive"] = dict(base=base, primer=planted, plain_alphabet=a,
                                       cipher_alphabet=b, plaintext=pt, ciphertext=inputs["synthetic"])
    for name in ("synthetic", "shuffle"):
        for summary in results["gromark"][name].values():
            del summary["rows"]
    audit = json.loads((HERE.parent / "gromark_forced_plaintext/results/gromark_forced_domains_summary.json").read_text())
    expected = {(entry["base"], entry["primer"]) for entry in audit["per_primer_all_43"]}
    obtained = {(b, r["primer"]) for b, d in results["gromark"]["K4"].items() for r in d["rows"]}
    assert obtained == expected
    s = rng.choice(settings)
    inputs["synthetic"] = independent_forward_encrypt(pt, a, "".join(rng.choices(AZ,k=s["lag"])),
                                                       routes[s["trans"]], s["dir"], s["lag"], s["mode"])
    for name, ct in inputs.items():
        results["q3"][name] = dict(ciphertext=ct, **q3_existence(ct, settings, routes))
    assert results["q3"]["synthetic"]["witness"]
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
