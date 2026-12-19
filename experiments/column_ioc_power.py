"""Power audit for Frontier 6A on 97-character ciphertexts.

For a uniformly shuffled multiset, two unordered pairs of positions can be the
same edge, overlap in one position, or be disjoint. The corresponding joined
match probabilities only depend on the counts of each letter. Use that exact
null mean and variance instead of separately Monte Carlo sampling each z score.
The overall detector scans the same three trims and periods 2..26 as Stage 1.
"""
from functools import lru_cache
import json
from math import comb
from pathlib import Path

import numpy as np

from k4 import K4_CIPHERTEXT
from k4.k123 import build_k123_payload


HERE = Path(__file__).resolve().parent
PERIODS = range(2, 27)
SEED = 2026120702


@lru_cache(maxsize=None)
def design(length):
    a, b = np.triu_indices(length, k=1)
    weights, same, shared = [], [], []
    for period in PERIODS:
        sizes = np.bincount(np.arange(length) % period)
        w = ((b-a) % period == 0) * (2.0 / (period*sizes[a%period]*(sizes[a%period]-1)))
        assert np.isclose(w.sum(), 1)
        weights.append(w)
        square = w @ w
        vertex_totals = np.bincount(a,w,minlength=length) + np.bincount(b,w,minlength=length)
        same.append(square)
        shared.append(vertex_totals @ vertex_totals - 2*square)
    return a,b,np.stack(weights).T,np.array(same),np.array(shared)


def z_scores(texts):
    batch, length = texts.shape
    a,b,w,same,shared = design(length)
    rows, cols = np.nonzero(texts[:,a] == texts[:,b])
    # Only equal-letter pairs contribute; most pairs have zero weight as well.
    means = np.zeros((batch, len(PERIODS)))
    np.add.at(means, rows, w[cols])
    counts = np.stack([np.sum(texts == i,axis=1) for i in range(26)],axis=1)
    two = counts*(counts-1)
    three = two*(counts-2)
    four = three*(counts-3)
    q2 = two.sum(axis=1)[:,None] / (2*comb(length,2))
    q3 = three.sum(axis=1)[:,None] / (6*comb(length,3))
    q22 = (four.sum(axis=1)+two.sum(axis=1)**2-(two**2).sum(axis=1))[:,None] / (24*comb(length,4))
    var = same*q2+shared*q3+(1-same-shared)*q22-q2*q2
    return (means-q2)/np.sqrt(np.maximum(var,1e-24))


def detect(texts):
    return np.maximum.reduce([z_scores(view) for view in (texts,texts[:,1:],texts[:,:-1])])


def encoded(text):
    return np.frombuffer(text.encode("ascii"),dtype=np.uint8).astype(int)-65


def main():
    rng = np.random.default_rng(SEED)
    ct = encoded(K4_CIPHERTEXT)
    real = detect(ct[None,:])[0]
    # Independent Monte Carlo check of the analytic null at all periods.
    null = rng.permuted(np.tile(ct,(4000,1)),axis=1)
    mono = np.vstack([z_scores(block) for block in np.array_split(null,40)])
    assert abs(mono.mean(axis=0)).max() < 0.065 and abs(mono.std(axis=0)-1).max() < 0.065
    shuffled = np.concatenate([detect(block).max(axis=1) for block in np.array_split(null,40)])
    family_cut = float(np.quantile(shuffled,0.95,method="higher"))
    original = build_k123_payload()
    sources = {name:encoded(original[name]["plaintext"]) for name in ("k2","k3")}
    cases = []
    for source, reference in sources.items():
        for period in (3,7,12,19,26):
            summary = dict(source=source, period=period, trials=1000, true_period_hits=0,
                           any_period_hits=0, above_global_cut=0)
            for _ in range(10):
                starts = rng.integers(0,len(reference)-96,size=100)
                plain = reference[starts[:,None]+np.arange(97)]
                key = rng.integers(0,26,size=(100,period))
                middle = rng.permuted(plain,axis=1)
                ciphertext = (middle+key[:,np.arange(97)%period])%26
                # Additive shifts within a residue preserve its coincidence count.
                a,b,_,_,_ = design(97)
                use = (b-a)%period==0
                assert np.array_equal((middle[:,a[use]]==middle[:,b[use]]).sum(axis=1),
                                      (ciphertext[:,a[use]]==ciphertext[:,b[use]]).sum(axis=1))
                scores = detect(ciphertext)
                maxima = scores.max(axis=1)
                summary["true_period_hits"] += int((scores[:,period-2]>=1.8).sum())
                summary["any_period_hits"] += int((maxima>=1.8).sum())
                summary["above_global_cut"] += int((maxima>=family_cut).sum())
            cases.append(summary)
    result = dict(seed=SEED, statistic="unweighted mean within-column IoC. Highest z over 25 periods and 3 trims",
                  signal_threshold=1.8, real_peak_z=float(real.max()), real_peak_period=int(np.argmax(real)+2),
                  null_trials=len(null), null_hits=int((shuffled>=1.8).sum()), null_95_cut=family_cut,
                  null_mean_z_max_abs=float(abs(mono.mean(axis=0)).max()),
                  null_sd_z_max_deviation=float(abs(mono.std(axis=0)-1).max()), planted=cases)
    HERE.joinpath("column_ioc_power_results.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
