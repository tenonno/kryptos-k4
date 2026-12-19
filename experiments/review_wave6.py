"""Reproduce independent checks of H00, H06, H26 and the H30 Trifid period range.

Run from the project root with python -m experiments.review_wave6.
"""

from collections import Counter, defaultdict, deque
from itertools import combinations

import numpy as np

from k4 import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments import h30_trans_frac_polypos as h30


def lag_permutation_test():
    """Reproduce H00's ranking by raw match count, conditional on letter counts."""
    text = np.frombuffer(K4_CIPHERTEXT.encode("ascii"), dtype=np.uint8)
    lags = range(1, 49)
    observed = [int(np.sum(text[:-lag] == text[lag:])) for lag in lags]
    threshold = max(observed)
    rng = np.random.default_rng(20261207)
    fixed_hits = scan_hits = 0
    for _ in range(100):
        rows = rng.permuted(np.broadcast_to(text, (1000, len(text))), axis=1)
        counts = np.stack([(rows[:, :-k] == rows[:, k:]).sum(axis=1) for k in lags])
        fixed_hits += int(np.sum(counts[6] >= observed[6]))
        scan_hits += int(np.sum(counts.max(axis=0) >= threshold))
    print("H00 lag 7 / maximum / shuffled lag-7 hits / shuffled scan hits (100000)",
          observed[6], threshold, fixed_hits, scan_hits)


def forced_shifts(p, q, observed):
    """Find forced values of A[i%p] - B[i%q] as differences of graph potentials.

    Negating the second component converts H06's sum to this difference.
    """
    edges = defaultdict(list)
    for i, value in observed.items():
        u, v = i % p, p + i % q
        edges[u].append((v, -value))
        edges[v].append((u, value))
    component, potential = {}, {}
    for root in range(p + q):
        if root in component:
            continue
        component[root], potential[root] = root, 0
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, difference in edges[u]:
                value = (potential[u] + difference) % 26
                if v in component:
                    if potential[v] != value:
                        return None
                else:
                    component[v], potential[v] = root, value
                    queue.append(v)
    return {i: (potential[i % p] - potential[p + i % q]) % 26
            for i in range(len(K4_CIPHERTEXT)) if component[i % p] == component[p + i % q]}


def double_key_holdout():
    consistent = informative = 0
    for p, q in combinations(range(2, 21), 2):
        for alphabet in (STD_ALPHABET, KRYPTOS_ALPHABET):
            for mode in ("vig", "beau", "var"):
                keys = {}
                for i, ch in CRIB_CHARS.items():
                    c, t = alphabet.index(K4_CIPHERTEXT[i]), alphabet.index(ch)
                    keys[i] = {"vig": c-t, "beau": c+t, "var": t-c}[mode] % 26
                if forced_shifts(p, q, keys) is None:
                    continue
                consistent += 1
                predicted = []
                for start, end in ((21, 34), (63, 74)):
                    fit = forced_shifts(p, q, {i: k for i, k in keys.items() if not start <= i < end})
                    held = [i for i in range(start, end) if i in fit]
                    assert all(fit[i] == keys[i] for i in held)
                    predicted.append(len(held))
                if any(predicted):
                    informative += 1
                    print("H06 period pair / mode / forced positions in held-out blocks",
                          p, q, alphabet[:3], mode, predicted)
    print("H06 compatible / predict any letter of opposite block", consistent, informative)


def transposition_witnesses():
    feasible = []
    for shift in range(26):
        available = defaultdict(deque)
        for j, ch in enumerate(K4_CIPHERTEXT):
            available[ch].append(j)
        order = {}
        for i, pt in CRIB_CHARS.items():
            encoded = STD_ALPHABET[(STD_ALPHABET.index(pt) + shift) % 26]
            if not available[encoded]:
                break
            order[i] = available[encoded].popleft()
        else:
            rest = iter(sorted(j for indices in available.values() for j in indices))
            gather = [order[i] if i in order else next(rest) for i in range(len(K4_CIPHERTEXT))]
            assert sorted(gather) == list(range(len(K4_CIPHERTEXT)))
            intermediate = "".join(K4_CIPHERTEXT[j] for j in gather)
            plaintext = "".join(STD_ALPHABET[(STD_ALPHABET.index(c)-shift) % 26] for c in intermediate)
            assert all(plaintext[i] == c for i, c in CRIB_CHARS.items())
            feasible.append(shift)
    print("H26 Caesar shifts admitting a 24/24 unrestricted transposition", feasible)


def remaining_trifid_periods():
    periods = sorted(set(range(2, 98)) - set(h30.TRIFID_PERIODS))
    schedules = h30.precompute_trifid_crib_schedules(periods)
    # Known-answer control for each new schedule, including short trailing blocks.
    alphabet = STD_ALPHABET + "#"
    pt = "".join(CRIB_CHARS.get(i, STD_ALPHABET[i % 26]) for i in range(97))
    for p in periods:
        ct = h30.trifid_encrypt(pt, alphabet, p)
        assert h30.check_trifid_exact([h30.ALPHA27.index(c) for c in ct], schedules[p])[0]
    reasons = Counter()
    transpositions, _ = h30.build_all_transpositions()
    for desc, inverse in transpositions:
        mid = [h30.K4_IDS[i] for i in inverse]
        for p, schedule in schedules.items():
            fits, reason = h30.check_trifid_exact(mid, schedule)
            reasons[reason] += 1
            if fits:
                print("H30 necessary conditions pass", desc, p)
    print("H30 additional period count / transpositions / results", len(periods), len(transpositions), reasons)


if __name__ == "__main__":
    lag_permutation_test()
    double_key_holdout()
    transposition_witnesses()
    remaining_trifid_periods()
