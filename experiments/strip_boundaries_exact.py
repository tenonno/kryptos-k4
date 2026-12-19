"""Exact pilot for three paper strips, unknown cuts, and periodic shifts."""
from itertools import combinations, permutations
from pathlib import Path
import json

import numpy as np

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET


def source_indices(order, bounds, positions):
    """Return the ciphertext index for each plaintext crib under forward rearrangement."""
    offsets = np.zeros((len(bounds), 3), dtype=int)
    lengths = np.diff(bounds, axis=1)
    used = np.zeros(len(bounds), dtype=int)
    for strip in order:
        offsets[:, strip] = used
        used = used + lengths[:, strip]
    segment = ((positions >= bounds[:, 1:2]).astype(int)
               + (positions >= bounds[:, 2:3]).astype(int))
    displacement = offsets - bounds[:, :3]
    return positions + np.take_along_axis(displacement, segment, axis=1)


def run(cipher, plain, periods):
    n = len(cipher)
    ix = np.array(sorted(plain))
    bounds = np.array([(0,a,b,n) for a,b in combinations(range(2,n-1),2)
                       if b-a >= 2 and n-b >= 2])
    settings = {}
    left, right = np.triu_indices(len(ix), 1)
    for order in permutations(range(3)):
        mapped = source_indices(order, bounds, ix)
        for alpha_name, alpha in (("STD",STD_ALPHABET),("KRYPTOS",KRYPTOS_ALPHABET)):
            pt = np.array([alpha.index(plain[i]) for i in ix])
            ct = np.array([alpha.index(c) for c in cipher])[mapped]
            for mode, sign in (("vig",1),("beau",-1)):
                key = (ct - sign*pt) % 26
                for p in periods:
                    # Period is indexed before rearrangement. Equal residues require equal shifts.
                    eq = ix[left] % p == ix[right] % p
                    ok = np.all(key[:,left[eq]] == key[:,right[eq]], axis=1)
                    label = f"{alpha_name}/{mode}/p{p}"
                    settings[label] = settings.get(label,0) + int(ok.sum())
    return len(bounds),settings


def main():
    # Check every source index against literal cut-and-concatenate on small grids.
    small_n = 18
    bounds = np.array([(0, a, b, small_n) for a, b in combinations(range(2, small_n - 1), 2)
                       if b - a >= 2 and small_n - b >= 2])
    oracle_checks = 0
    for order in permutations(range(3)):
        maps = source_indices(order, bounds, np.arange(small_n))
        for mapped, (start, cut1, cut2, end) in zip(maps, bounds):
            strips = [range(start, cut1), range(cut1, cut2), range(cut2, end)]
            read_order = [letter for strip in order for letter in strips[strip]]
            assert mapped.tolist() == [read_order.index(i) for i in range(small_n)]
            oracle_checks += 1
    # Literal forward encryption, independent of the crib-to-cipher mapping.
    rng = np.random.default_rng(771203)
    positions = sorted(CRIB_CHARS)
    n = len(K4_CIPHERTEXT)
    for alpha in (STD_ALPHABET,KRYPTOS_ALPHABET):
        for sign in (1,-1):
            text = "".join(rng.choice(list(alpha), n))
            key = rng.integers(0,26,7)
            sub = "".join(alpha[(sign*alpha.index(ch)+key[i%7])%26] for i,ch in enumerate(text))
            ct = sub[19:72] + sub[72:] + sub[:19]
            _, counts = run(ct,{i:text[i] for i in positions},[7])
            assert counts[f"{'STD' if alpha==STD_ALPHABET else 'KRYPTOS'}/{'vig' if sign==1 else 'beau'}/p7"] > 0
    cuts, counts = run(K4_CIPHERTEXT,CRIB_CHARS,range(2,13))
    result = {"length":n,"strips":3,"min_length":2,"cut_pairs":cuts,"orders":6,
              "orientation":"unchanged within each strip","substitution":"before transposition",
              "settings":len(counts),"total_cut_order_settings":cuts*6*len(counts),
              "compatible_cut_order_tuples_by_setting":counts,"synthetic_passes":4,
              "small_grid_route_checks":oracle_checks,
              "distinctness":"Counts include equivalent representations of the same permutation."}
    Path(__file__).with_name("strip_boundaries_exact_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(cuts, len(counts), sum(counts.values()))


if __name__ == "__main__":
    main()
