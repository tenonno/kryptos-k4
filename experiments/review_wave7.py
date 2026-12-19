"""Check ACA worked examples and construct H35 arbitrary-strip counterexamples.

Run with python -m experiments.review_wave7 from the repository root.
"""

from k4 import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET
from experiments import h34_slidefair_portax_revfrac as h34
from experiments import h35_porta_diana_trans as h35


def check_aca_examples():
    # American Cryptogram Association, Portax.pdf and Slidefair.pdf.
    alpha = STD_ALPHABET
    shifts = [alpha.index(ch) // 2 for ch in "EASY"]
    actual = h34.portax_transform("THEEARLYBIRDGETSTHEWORMX", shifts, alpha,
                                  h34.build_portax_tables(alpha), "vertical")
    assert actual == "NIJAMPBGQCWKHQJEUIKYMPAT"
    for mode, expected in (("vigenere", "ZDEF"), ("beaufort", "BZXY")):
        assert h34.slidefair_encrypt("CADE", [1], alpha, mode) == expected
    print("H34 ACA Portax and Slidefair known-answer checks passed")


def complete_strip(pairs):
    """Complete disjoint directed paths to one 26-cycle, or reject conflicting edges."""
    successor, predecessor = {}, {}
    for p, c in pairs:
        if successor.setdefault(p, c) != c or predecessor.setdefault(c, p) != p:
            return None
    strip = []
    for ch in STD_ALPHABET:
        if ch not in predecessor:
            while True:
                strip.append(ch)
                if ch not in successor:
                    break
                ch = successor[ch]
    # A closed proper subcycle is impossible in a 26-cycle. In this experiment
    # each strip has fewer than 26 observations, so a full given cycle cannot occur.
    return "".join(strip) if len(strip) == 26 else None


def arbitrary_strips():
    names, permutations, inverses = h35.build_transposition_bank_AB()
    hits = 0
    for name, forward, inverse in zip(names, permutations, inverses):
        mid = "".join(K4_CIPHERTEXT[j] for j in inverse)
        strips = []
        for r in range(10):
            strip = complete_strip((pt, mid[i]) for i, pt in CRIB_CHARS.items() if i % 10 == r)
            if strip is None:
                break
            strips.append(strip)
        else:
            pt = "".join(strips[i % 10][strips[i % 10].index(ch) - 1] for i, ch in enumerate(mid))
            assert all(pt[i] == ch for i, ch in CRIB_CHARS.items())
            enc = "".join(strips[i % 10][(strips[i % 10].index(ch) + 1) % 26]
                          for i, ch in enumerate(pt))
            assert "".join(enc[j] for j in forward) == K4_CIPHERTEXT
            if hits == 0:
                print("H35 first verified witness, N=10, common offset +1", name, *strips, sep="\n")
            hits += 1
    print("H35 transpositions with constructed and re-encrypted 24/24 witnesses", hits, "/", len(names))


if __name__ == "__main__":
    check_aca_examples()
    arbitrary_strips()
