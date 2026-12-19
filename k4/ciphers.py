"""Classical cipher primitives for Kryptos K4 analysis."""

from __future__ import annotations

from .data import KRYPTOS_ALPHABET, STD_ALPHABET


def make_keyed_alphabet(keyword: str, base: str = STD_ALPHABET) -> str:
    """Build a 26-letter keyed alphabet preserving first occurrences."""
    seen: set[str] = set()
    out: list[str] = []
    for ch in (keyword.upper() + base.upper()):
        if ch in base and ch not in seen:
            seen.add(ch)
            out.append(ch)
    return "".join(out)


def _index_map(alphabet: str) -> dict[str, int]:
    return {ch: i for i, ch in enumerate(alphabet)}


def vigenere_encrypt(
    plaintext: str,
    key: str,
    alphabet: str = STD_ALPHABET,
) -> str:
    """Encrypt using Vigenere (C = (P + K) mod 26) over `alphabet`."""
    idx = _index_map(alphabet)
    n = len(alphabet)
    k = [idx[c] for c in key.upper()]
    return "".join(
        alphabet[(idx[p] + k[i % len(k)]) % n]
        for i, p in enumerate(plaintext.upper())
    )


def vigenere_decrypt(
    ciphertext: str,
    key: str,
    alphabet: str = STD_ALPHABET,
) -> str:
    """Decrypt Vigenere (P = (C - K) mod 26) over `alphabet`."""
    idx = _index_map(alphabet)
    n = len(alphabet)
    k = [idx[c] for c in key.upper()]
    return "".join(
        alphabet[(idx[c] - k[i % len(k)]) % n]
        for i, c in enumerate(ciphertext.upper())
    )


def beaufort_decrypt(
    ciphertext: str,
    key: str,
    alphabet: str = STD_ALPHABET,
) -> str:
    """Decrypt/Encrypt Beaufort (P = (K - C) mod 26) over `alphabet`."""
    idx = _index_map(alphabet)
    n = len(alphabet)
    k = [idx[c] for c in key.upper()]
    return "".join(
        alphabet[(k[i % len(k)] - idx[c]) % n]
        for i, c in enumerate(ciphertext.upper())
    )


def variant_beaufort_decrypt(
    ciphertext: str,
    key: str,
    alphabet: str = STD_ALPHABET,
) -> str:
    """Decrypt Variant Beaufort (P = (C + K) mod 26) over `alphabet`."""
    idx = _index_map(alphabet)
    n = len(alphabet)
    k = [idx[c] for c in key.upper()]
    return "".join(
        alphabet[(idx[c] + k[i % len(k)]) % n]
        for i, c in enumerate(ciphertext.upper())
    )


def autokey_vigenere_decrypt(
    ciphertext: str,
    primer: str,
    alphabet: str = STD_ALPHABET,
    ciphertext_autokey: bool = False,
) -> str:
    """Decrypt plaintext-autokey or ciphertext-autokey Vigenere."""
    idx = _index_map(alphabet)
    n = len(alphabet)
    key_stream = [idx[c] for c in primer.upper()]
    out: list[str] = []
    for i, ch in enumerate(ciphertext.upper()):
        c_val = idx[ch]
        k_val = key_stream[i]
        p_val = (c_val - k_val) % n
        out.append(alphabet[p_val])
        key_stream.append(c_val if ciphertext_autokey else p_val)
    return "".join(out)


def recover_key_stream(
    ciphertext: str,
    plaintext: str,
    alphabet: str = STD_ALPHABET,
    mode: str = "vigenere",
) -> str:
    """Recover per-character key letters given aligned ciphertext and plaintext."""
    if len(ciphertext) != len(plaintext):
        raise ValueError("ciphertext and plaintext must have the same length")
    idx = _index_map(alphabet)
    n = len(alphabet)
    out: list[str] = []
    for c_ch, p_ch in zip(ciphertext.upper(), plaintext.upper()):
        c_val, p_val = idx[c_ch], idx[p_ch]
        if mode == "vigenere":
            k_val = (c_val - p_val) % n
        elif mode == "beaufort":
            k_val = (c_val + p_val) % n
        elif mode == "variant":
            k_val = (p_val - c_val) % n
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out.append(alphabet[k_val])
    return "".join(out)


def quagmire3_decrypt(
    ciphertext: str,
    key: str,
    alphabet: str = KRYPTOS_ALPHABET,
    indicator: str | None = None,
) -> str:
    """Decrypt Quagmire III (same keyed alphabet for PT and CT; K1/K2 style)."""
    idx = _index_map(alphabet)
    n = len(alphabet)
    ind = idx[indicator.upper()] if indicator else 0
    k = [(idx[c] - ind) % n for c in key.upper()]
    return "".join(
        alphabet[(idx[c] - k[i % len(k)]) % n]
        for i, c in enumerate(ciphertext.upper())
    )
