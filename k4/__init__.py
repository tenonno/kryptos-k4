"""Shared library for Kryptos K4 cryptanalysis."""

from .ciphers import (
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    make_keyed_alphabet,
    quagmire3_decrypt,
    recover_key_stream,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)
from .data import (
    CRIBS,
    CRIB_CHARS,
    CRIB_MASK,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    crib_mismatches,
)
from .registry import (
    REGISTRY_PATH,
    VALID_STATUSES,
    load_registry,
    save_registry,
    upsert_experiment,
)
from .stats import (
    ENGLISH_FREQ,
    autocorrelation,
    chi_squared_english,
    index_of_coincidence,
    letter_counts,
    monogram_log_likelihood,
    periodic_ioc,
)

__all__ = [
    "K4_CIPHERTEXT",
    "STD_ALPHABET",
    "KRYPTOS_ALPHABET",
    "CRIBS",
    "CRIB_CHARS",
    "CRIB_MASK",
    "check_cribs",
    "crib_mismatches",
    "make_keyed_alphabet",
    "vigenere_encrypt",
    "vigenere_decrypt",
    "beaufort_decrypt",
    "variant_beaufort_decrypt",
    "autokey_vigenere_decrypt",
    "recover_key_stream",
    "quagmire3_decrypt",
    "ENGLISH_FREQ",
    "letter_counts",
    "index_of_coincidence",
    "periodic_ioc",
    "chi_squared_english",
    "monogram_log_likelihood",
    "autocorrelation",
    "REGISTRY_PATH",
    "VALID_STATUSES",
    "load_registry",
    "save_registry",
    "upsert_experiment",
]
