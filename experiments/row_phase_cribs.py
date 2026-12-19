"""Check H32's physical-row key restart and row-dependent phase against the cribs.

Run from the project root with python -m experiments.row_phase_cribs.
"""

from collections import Counter
from itertools import combinations, product

from k4 import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.sculpture_layout import build_sculpture_layout_payload


def crib_rows():
    """Return (column, K4 position, plaintext, ciphertext), both indices 1-based."""
    rows = {}
    for row in build_sculpture_layout_payload()["rows"]:
        entries = []
        for cell in row["cells"]:
            pos = cell["k4_index"]
            if pos in CRIB_CHARS:
                assert cell["char"] == K4_CIPHERTEXT[pos]
                entries.append((cell["col"], pos + 1, CRIB_CHARS[pos], cell["char"]))
        if entries:
            rows[row["row"]] = entries
    return rows


def phase_fits(rows, alphabet, mode, period):
    """Count compatible relative row phases, whether zero phases fit, and free key slots."""
    requirements = []
    for entries in rows.values():
        slots = {}
        for col, _, pt, ct in entries:
            c, p = alphabet.index(ct), alphabet.index(pt)
            key = (c + p if mode == "Beaufort" else c - p) % 26
            slot = (col - 1) % period
            if slots.setdefault(slot, key) != key:
                return 0, False, {}
        requirements.append(slots)

    fits = Counter()
    zero_fits = False
    # Any common phase can be absorbed by rotating the unknown key.
    for relative in product(range(period), repeat=len(requirements) - 1):
        merged = requirements[0].copy()
        for phase, slots in zip(relative, requirements[1:]):
            shifted = {(slot + phase) % period: key for slot, key in slots.items()}
            if any(slot in merged and merged[slot] != key for slot, key in shifted.items()):
                break
            merged.update(shifted)
        else:
            fits[period - len(merged)] += 1
            zero_fits |= not any(relative)
    return sum(fits.values()), zero_fits, dict(sorted(fits.items()))


def main():
    rows = crib_rows()
    assert sum(map(len, rows.values())) == len(CRIB_CHARS)
    print("Same-column contradictions for a shared cyclic-shift alphabet:")
    for a, b in combinations(rows, 2):
        for col, pos, pt, ct in rows[a]:
            for col2, pos2, pt2, ct2 in rows[b]:
                if col == col2 and (pt == ct) != (pt2 == ct2):
                    print(f"column {col}, row {a} #{pos} {pt}->{ct}, row {b} #{pos2} {pt2}->{ct2}")

    for name, alphabet in (("A-Z", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        # Variant Beaufort negates every Vigenere key value, preserving all constraints.
        for mode in ("Vigenere", "Beaufort"):
            print(f"\n{name} {mode} | period, relative phase fits, zero phases fit, free slots:count")
            for period in range(1, 27):
                count, zero, free = phase_fits(rows, alphabet, mode, period)
                if count:
                    print(period, count, zero, free)


if __name__ == "__main__":
    main()
