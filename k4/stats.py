"""Statistical and English-fitness helpers for cryptanalysis."""

from __future__ import annotations

from collections import Counter
import math

from .data import STD_ALPHABET

# Standard English letter frequencies (%)
ENGLISH_FREQ: dict[str, float] = {
    "A": 8.167, "B": 1.492, "C": 2.782, "D": 4.253, "E": 12.702,
    "F": 2.228, "G": 2.015, "H": 6.094, "I": 6.966, "J": 0.153,
    "K": 0.772, "L": 4.025, "M": 2.406, "N": 6.749, "O": 7.507,
    "P": 1.929, "Q": 0.095, "R": 5.987, "S": 6.327, "T": 9.056,
    "U": 2.758, "V": 0.978, "W": 2.360, "X": 0.150, "Y": 1.974,
    "Z": 0.074,
}


def letter_counts(text: str) -> Counter[str]:
    """Count A-Z uppercase letters in `text`."""
    return Counter(ch for ch in text.upper() if ch in STD_ALPHABET)


def index_of_coincidence(text: str) -> float:
    """Compute Friedman's Index of Coincidence (English ~0.0667, random ~0.0385)."""
    counts = letter_counts(text)
    n = sum(counts.values())
    if n < 2:
        return 0.0
    num = sum(c * (c - 1) for c in counts.values())
    return num / (n * (n - 1))


def periodic_ioc(text: str, period: int) -> float:
    """Average Index of Coincidence across `period` cosets."""
    if period < 1:
        raise ValueError("period must be >= 1")
    clean = [ch for ch in text.upper() if ch in STD_ALPHABET]
    cosets = ["".join(clean[i::period]) for i in range(period)]
    valid = [c for c in cosets if len(c) >= 2]
    if not valid:
        return 0.0
    return sum(index_of_coincidence(c) for c in valid) / len(valid)


def chi_squared_english(text: str) -> float:
    """Chi-squared statistic against English monogram frequencies (lower is better)."""
    counts = letter_counts(text)
    n = sum(counts.values())
    if n == 0:
        return float("inf")
    chi2 = 0.0
    for ch, pct in ENGLISH_FREQ.items():
        expected = n * (pct / 100.0)
        observed = counts.get(ch, 0)
        chi2 += ((observed - expected) ** 2) / expected
    return chi2


def monogram_log_likelihood(text: str) -> float:
    """Average log-likelihood per character under English monogram distribution."""
    clean = [ch for ch in text.upper() if ch in STD_ALPHABET]
    if not clean:
        return float("-inf")
    total = sum(math.log(ENGLISH_FREQ[ch] / 100.0) for ch in clean)
    return total / len(clean)


def autocorrelation(text: str, max_lag: int = 48) -> list[tuple[int, int]]:
    """Return list of (lag, match_count) for lags 1..max_lag."""
    clean = "".join(ch for ch in text.upper() if ch in STD_ALPHABET)
    n = len(clean)
    results: list[tuple[int, int]] = []
    for lag in range(1, min(max_lag, n - 1) + 1):
        matches = sum(1 for i in range(n - lag) if clean[i] == clean[i + lag])
        results.append((lag, matches))
    return results
