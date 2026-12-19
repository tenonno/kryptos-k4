"""Core constants and crib utilities for Kryptos K4."""

from __future__ import annotations

K4_CIPHERTEXT: str = (
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWA"
    "TJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
)

STD_ALPHABET: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRYPTOS_ALPHABET: str = "KRYPTOSABCDEFGHIJLMNQUVWXZ"

# Official cribs as 0-indexed start positions.
# 1-indexed 22..34 -> 0-indexed 21..33 ("EASTNORTHEAST", len 13)
# 1-indexed 64..74 -> 0-indexed 63..73 ("BERLINCLOCK", len 11)
CRIBS: dict[int, str] = {
    21: "EASTNORTHEAST",
    63: "BERLINCLOCK",
}

CRIB_CHARS: dict[int, str] = {}
for _start, _word in CRIBS.items():
    for _offset, _ch in enumerate(_word):
        CRIB_CHARS[_start + _offset] = _ch

CRIB_MASK: str = "".join(
    CRIB_CHARS.get(i, "?") for i in range(len(K4_CIPHERTEXT))
)

assert len(K4_CIPHERTEXT) == 97
assert len(KRYPTOS_ALPHABET) == 26 and len(set(KRYPTOS_ALPHABET)) == 26
assert K4_CIPHERTEXT[21:34] == "FLRVQQPRNGKSS"
assert K4_CIPHERTEXT[63:74] == "NYPVTTMZFPK"
assert len(CRIB_CHARS) == 24


def check_cribs(candidate: str) -> tuple[int, int]:
    """Return (matched_count, total_crib_chars) for a 97-char candidate plaintext."""
    if len(candidate) != len(K4_CIPHERTEXT):
        return (0, len(CRIB_CHARS))
    upper = candidate.upper()
    matches = sum(1 for idx, ch in CRIB_CHARS.items() if upper[idx] == ch)
    return (matches, len(CRIB_CHARS))


def crib_mismatches(candidate: str) -> list[tuple[int, str, str]]:
    """Return list of (0-indexed pos, expected, actual) for mismatches."""
    upper = candidate.upper()
    return [
        (idx, expected, upper[idx] if idx < len(upper) else "")
        for idx, expected in sorted(CRIB_CHARS.items())
        if idx >= len(upper) or upper[idx] != expected
    ]
