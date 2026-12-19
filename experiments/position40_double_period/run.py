"""二段周期換字における40字目の厳密な文字集合。"""

from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET as AZ
from experiments.h70_graph_exact.run_h70_graph_exact import (
    build_h70_canonical_configs, extract_representative_keys, solve_bipartite_exact,
)

POS = 39
ALPHABETS = {"STD": AZ, "KRY": KRYPTOS_ALPHABET}


def support(sol, cfg, periods, pos, ct):
    p1, p2 = periods
    u, v = pos % p1, p1 + pos % p2
    a, b = (sol["comp_id_of"][node] for node in (u, v))
    if a == -1 or b == -1:
        return set(AZ)
    x, y = sol["comp_val_maps"][a][u], sol["comp_val_maps"][b][v]
    shifts = zip(x, y) if a == b else product(x, y)
    return {AZ[cfg.l1.dec[cfg.l2.dec[ct[pos]][j]][i]] for i, j in shifts}


def encrypt(pt, cfg, k1, k2):
    # Forward check independent of the solver's lookup tables.
    for name, mode, key in [(cfg.a1_name, cfg.m1, k1), (cfg.a2_name, cfg.m2, k2)]:
        alphabet = ALPHABETS[name]
        sign = 1 if mode == "Vig" else -1
        pt = "".join(alphabet[(sign * alphabet.index(ch) + key[i % len(key)]) % 26]
                     for i, ch in enumerate(pt))
    return pt


def witness(cfg, periods, ct, known, letter):
    sol = solve_bipartite_exact(cfg, *periods, known + [(POS, AZ.index(letter), ct[POS])],
                                need_components=True)
    keys = extract_representative_keys(sol, *periods)
    pt = "".join(AZ[x] for x in cfg.decrypt(ct, *keys))
    assert pt[POS] == letter and all(pt[i] == AZ[p] for i, p, _ in known)
    assert encrypt(pt, cfg, *keys) == "".join(AZ[c] for c in ct)
    return dict(layers=cfg.label, periods=periods, shifts=keys, plaintext=pt)


def evaluate(ciphertext, settings, planted=None):
    ct = [AZ.index(ch) for ch in ciphertext]
    known = [(i, AZ.index(p), ct[i]) for i, p in CRIB_CHARS.items()]
    start = max(CRIBS)
    training = [entry for entry in known if entry[0] >= start]
    held = sorted(i for i in CRIB_CHARS if i < start)
    blind_domains = {i: set() for i in [*held, POS]}
    blind_sum, min_sum = None, None
    counts = Counter()
    minimal, examples = [], {}
    forcing_t = []
    for periods, cfg in settings:
        length = sum(periods)
        if blind_sum is None or length == blind_sum:
            trial = solve_bipartite_exact(cfg, *periods, training, need_components=True)
            if trial["feasible"]:
                blind_sum = length
                for i, domain in blind_domains.items():
                    domain.update(support(trial, cfg, periods, i, ct))
        sol = solve_bipartite_exact(cfg, *periods, known, need_components=True)
        if not sol["feasible"]:
            continue
        domain = support(sol, cfg, periods, POS, ct)
        if planted and (cfg.label, periods) == planted[:2]:
            assert planted[2] in domain
            counts["plant_checked"] += 1
        if domain == {"T"}:
            counts["T_forced"] += 1
            forcing_t.append(dict(layers=cfg.label, periods=periods, key_pairs=sol["total_solutions"]))
        elif "T" in domain:
            counts["T_optional"] += 1
        else:
            counts["T_impossible"] += 1
        if min_sum is None or min_sum == length:
            min_sum = length
            minimal.append(dict(layers=cfg.label, periods=periods, domain="".join(sorted(domain)),
                                key_pairs=sol["total_solutions"]))
        for ch in sorted(domain.difference(examples)):
            examples[ch] = witness(cfg, periods, ct, known, ch)
    if planted:
        assert counts["plant_checked"] == 1
    predictions = {i + 1: next(iter(blind_domains[i])) for i in held if len(blind_domains[i]) == 1}
    return dict(counts=dict(counts), minimum_sum=min_sum, minimal=minimal, examples=examples,
                forcing_T=forcing_t, holdout=dict(minimum_sum=blind_sum,
                predictions=predictions, exact_hits=sum(CRIB_CHARS[i-1] == p for i,p in predictions.items()),
                position40="".join(sorted(blind_domains[POS]))))


def main():
    cfgs = build_h70_canonical_configs()
    periods = sorted(product(range(2, 27), repeat=2), key=lambda p: (sum(p), p))
    settings = [(pair, cfg) for pair in periods for cfg in cfgs]
    result = evaluate(K4_CIPHERTEXT, settings)
    assert sum(result["counts"].values()) == 2190
    assert "plant_checked" not in result["counts"]
    rng = random.Random(132)
    controls = []
    for rep in range(4):
        cfg = rng.choice(cfgs)
        pair = tuple(rng.randint(2, 12) for _ in range(2))
        keys = [[rng.randrange(26) for _ in range(n)] for n in pair]
        truth = "T" if rep < 2 else rng.choice(AZ.replace("T", ""))
        pt = [rng.choice(AZ) for _ in K4_CIPHERTEXT]
        for i, ch in CRIB_CHARS.items():
            pt[i] = ch
        pt[POS] = truth
        synthetic = encrypt("".join(pt), cfg, *keys)
        shuffle = "".join(rng.sample(K4_CIPHERTEXT, len(pt)))
        for group, ct, plant in [("synthetic", synthetic, (cfg.label, pair, truth)),
                                 ("shuffle", shuffle, None)]:
            control = evaluate(ct, settings, plant)
            possible = "".join(sorted(control.pop("examples")))
            controls.append(dict(group=group, trial=rep+1, possible=possible,
                                 planted=plant, **control))
    (HERE/"results.json").write_text(json.dumps(dict(K4=result, controls=controls), indent=2)
                                     + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
