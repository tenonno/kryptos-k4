"""H221　両区切りの条件付き尤度を、周辺化した整数値のまま比較する。"""

import gzip
import json
from fractions import Fraction
from hashlib import sha256
from math import prod

from .likelihood import AZ, CT, HERE, NAMES, data, models, np
from .trials import PLANTED, SEED, SHUFFLES, samples, sets


def summary(values, observed):
    positive = negative = tied = failed = ge = le = high = low = 0
    x, y = observed
    for a, b in values:
        if not a and not b:
            failed += 1
            continue
        positive += a > b
        negative += a < b
        tied += a == b
        high += a >= 10 * b
        low += b >= 10 * a
        ge += a * y >= b * x
        le += a * y <= b * x
    kept = len(values) - failed
    assert kept == positive + negative + tied
    return {
        "total": len(values),
        "compared": kept,
        "impossible": failed,
        "first": positive,
        "second": negative,
        "tie": tied,
        "ten_first": high,
        "ten_second": low,
        "at_least": ge,
        "at_most": le,
    }


def tally(records, weights, masked):
    batches = sets(records, masked)
    bank = models(weights)
    scores = {}
    details = {}
    for stage, pair in bank.items():
        scores[stage] = {}
        for name, m in zip(NAMES, pair):
            nums = {key: [m.numerator(s, masked) for s in arr] for key, arr in batches.items()}
            scores[stage][name] = nums
            print(stage, name, "除外" if masked else "全体", m.sum.cache_info().currsize, flush=True)
            m.sum.cache_clear()
        values = scores[stage]
        constant = pair[0].conditional, pair[1].conditional
        base = [values[k]["real"][0] for k in NAMES]
        factor = [(m.masked_factor if masked else m.full_factor) for m in pair]
        exact = [n * f for n, f in zip(base, factor)]
        ratio = exact[0] / exact[1]
        rows = {}
        for label in batches:
            fractions = [
                (a * constant[1], b * constant[0])
                for a, b in zip(values["first"][label], values["second"][label], strict=True)
            ]
            rows[label] = summary(fractions, (ratio.numerator, ratio.denominator))
            rows[label]["digest"] = sha256(
                "".join(f"{a}/{b}\n" for a, b in fractions).encode()
            ).hexdigest()
        null = rows["shuffled"]
        rank = {
            s: (1 + null[k]) / (1 + null["compared"])
            for s, k in (("first", "at_least"), ("second", "at_most"))
        }
        details[stage] = {
            "terms": list(map(str, base)),
            "relative": list(map(float, exact)),
            "ratio": float(ratio),
            "ratio_exact": str(ratio),
            "ranks": rank,
            "tests": rows,
        }
        print(stage, "比", float(ratio), rank, flush=True)
    # 公開した後半の平文字が刻字全体によってどれだけ予測しやすくなるか。
    # 固定した公開刻字で割る前の確率を使い、公開平文だけを条件にする。
    held = {}
    for j, name in enumerate(NAMES):
        early, late = bank["front"][j], bank["full"][j]
        short, long = scores["front"][name], scores["full"][name]
        prior = Fraction(late.base, early.base)
        prior *= prod(weights[x] for i, x in late.known.items() if i not in early.known)
        gains = {}
        for lab in batches:
            factors = [
                float(Fraction(a * early.base, b * late.base))
                for a, b in zip(long[lab], short[lab])
                if b
            ]
            gains[lab] = {
                "n": len(factors),
                "above": sum(v > 1 for v in factors),
                "median": float(np.median(factors)) if factors else None,
            }
        gain = Fraction(long["real"][0] * early.base, short["real"][0] * late.base)
        held[name] = {
            "prior": float(prior),
            "after": float(prior * gain),
            "gain": float(gain),
            "groups": gains,
        }
    details["held"] = held
    return details


def main():
    weights, trained, unseen = data()
    records = samples(weights, unseen)
    out = {
        "seed": SEED,
        "randomizations": SHUFFLES,
        "planted": PLANTED,
        "alphabet": AZ,
        "trained": trained,
        "heldout": list(unseen),
        "counts": weights,
    }
    out["masked"] = tally(records, weights, True)
    out["observed"] = tally(records, weights, False)
    design = {}
    for label, pair in models(weights).items():
        design[label] = []
        for j, m in enumerate(pair):
            full = int(out["observed"][label]["terms"][j])
            hidden = int(out["masked"][label]["terms"][j])
            design[label].append(
                {
                    "start": j + 1,
                    "partial_choices": m.choices,
                    "pinned": str(m.pinned),
                    "observed_probability": full / hidden,
                    "repeats": m.repeat_map(CT),
                }
            )
    out["design"] = design
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    data_bytes = json.dumps(records, separators=(",", ":")).encode()
    (HERE / "examples.json.gz").write_bytes(gzip.compress(data_bytes, compresslevel=6, mtime=0))


if __name__ == "__main__":
    main()
