#!/usr/bin/env python3
"""Independent verification tests for rk_core and route operators."""

from __future__ import annotations

import numpy as np

from rk_core import (
    ALPHABETS,
    CharNGramLM,
    MODES,
    decrypt_signed,
    encrypt_signed,
    recover_key_signed,
    std_to_text,
    text_to_std,
    verify_operators,
)
from experiments.carter_rk_routes.routes import build_route_catalog
from stage3_extensions_and_bounds import encrypt_route_batch


def test_all() -> None:
    # 1. Core cipher operators (STD/KRY x 4 signed modes x offsets + k4.ciphers agreement)
    verify_operators()

    # 2. LM normalization & contiguous vs indexed scoring equivalence
    sample_texts = [
        "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG" * 200,
        "INTHEBEGINNINGTHEREWASONLYTHEDARKNESSANDTHELIGHT" * 200,
    ]
    lm = CharNGramLM().fit_texts(sample_texts)
    seq = text_to_std("THEQUICKBROWN")
    s_contig = lm.score_contiguous(seq, order=4)
    s_idx_fwd = float(lm.score_batch_indexed(seq[None, :], list(range(10, 23)), order=4)[0])
    assert abs(s_contig - s_idx_fwd) < 1e-12, f"Contiguous vs indexed mismatch: {s_contig} vs {s_idx_fwd}"

    # Reversed key positions should restore forward reading order when sorted by k_pos
    seq_rev = seq[::-1]
    kp_rev = list(range(22, 9, -1))
    s_idx_rev = float(lm.score_batch_indexed(seq_rev[None, :], kp_rev, order=4)[0])
    assert abs(s_contig - s_idx_rev) < 1e-12, f"Reversed indexed mismatch: {s_contig} vs {s_idx_rev}"

    # Non-adjacent singletons should score strictly as unigram LLR (no bogus bigram context)
    s_frag = float(lm.score_batch_indexed(seq[None, :], [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36], order=4)[0])
    s_uni = lm.score_contiguous(seq, order=1)
    assert abs(s_frag - s_uni) < 1e-12, f"Fragmented singleton vs unigram mismatch: {s_frag} vs {s_uni}"

    # 3. Route encryption/recovery roundtrip across all 92 unique maps x 8 variants
    catalog = build_route_catalog()
    unique_maps = catalog["unique_maps"]
    assert len(unique_maps) == 92
    rng = np.random.default_rng(777)
    pt = rng.integers(0, 26, size=97, dtype=np.uint8)
    key = rng.integers(0, 26, size=(1, 97), dtype=np.uint8)
    for m_info in unique_maps:
        c_pos = np.asarray(m_info["c_pos"], dtype=np.int32)
        k_pos = np.asarray(m_info["k_pos"], dtype=np.int32)
        for alpha in ("STD", "KRY"):
            for mode in MODES:
                ct = encrypt_route_batch(pt, key, c_pos, k_pos, alpha, mode)[0]
                k_rec = recover_key_signed(ct[c_pos], pt, alpha, mode, 0)
                assert np.array_equal(k_rec, key[0, k_pos]), f"Key recover failed on {m_info['label']} {alpha}/{mode}"
                pt_rec = decrypt_signed(ct[c_pos], key[0, k_pos], alpha, mode, 0)
                assert np.array_equal(pt_rec, pt), f"PT decrypt failed on {m_info['label']} {alpha}/{mode}"

    print("ALL VERIFICATION TESTS PASSED (92 maps x 8 variants = 736 route roundtrips + LM invariants).")


if __name__ == "__main__":
    test_all()
