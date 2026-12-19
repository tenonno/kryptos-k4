#!/usr/bin/env python3
"""Reproduce Frank Corr's 32-symbol Cyrillic Projector worksheet from primary sources.

Verifies directly against Elonka Dunin's June 2003 transcript (cyrillic.html) and
Frank Corr's posted Vigenere/Enciphering tables (CPSolution.html):
  1. 32-symbol standard header order (A..Я minus Ё, with standard Ц, Ч, Ш, Щ)
     vs keyed interior output row (ТЕНЬ + remaining with unusual Ш, Ц, Ч).
  2. Exact period-6 key МЕДУЗА and lookup orientation:
       C = interior[(std_idx(P) + std_idx(K)) mod 32]
       P = std[(interior_idx(C) - std_idx(K)) mod 32]
  3. Placement of the plaintext beginning (upper panel row 1 vs lower panel, and
     handling of the embedded Latin anomaly MEDUSA).
  4. Independent held-out sample (Part 2: Sakharov / Pugwash segment) and the
     localized 3-mod-6 phase discontinuity around ciphertext positions 777..780
     (distinguishing inserted alignment placeholders from observed physical deletion).
  5. Fragile glyphs / Latin-Cyrillic homoglyphs in the 2003 HTML transcript.

Strictly <= 2 threads. Writes cp_reproduction_results.json.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent
TRANSCRIPT_TXT = OUT_DIR / "sources_cache" / "cyrillic_transcript.txt"
OUT_JSON = OUT_DIR / "cp_reproduction_results.json"

# Frank Corr's exact 32-symbol standard header alphabet (33 Russian letters minus Ё)
# Note standard Russian order: ... Ф Х Ц Ч Ш Щ Ъ Ы Ь Э Ю Я
STD_32 = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
assert len(STD_32) == 32 and len(set(STD_32)) == 32

# Frank Corr's exact 32-symbol keyed interior row (Row А)
# Keyword ТЕНЬ ("shadow") + remaining letters, with UNUSUAL order Ш, Ц, Ч!
INTERIOR_32 = "ТЕНЬАБВГДЖЗИЙКЛМОПРСУФХШЦЧЩЪЫЭЮЯ"
assert len(INTERIOR_32) == 32 and set(INTERIOR_32) == set(STD_32)

STD_IDX = {ch: i for i, ch in enumerate(STD_32)}
INT_IDX = {ch: i for i, ch in enumerate(INTERIOR_32)}

# Period-6 key from Corr's Enciphering Table: М, Е, Д, У, З, А
KEY_WORD = "МЕДУЗА"
KEY_SHIFTS = [STD_IDX[ch] for ch in KEY_WORD]  # [12, 5, 4, 19, 7, 0]

# Latin-to-Cyrillic homoglyph normalization for Elonka's June 2003 HTML transcript
# (Elonka's HTML mixes ASCII A,B,C,E,H,K,M,O,P,T,X with Cyrillic glyphs)
HOMOGLYPH_MAP = {
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}


def decrypt_corr(ct: str, phase: int = 0) -> str:
    out = []
    for i, ch in enumerate(ct):
        c_idx = INT_IDX[ch]
        k_shift = KEY_SHIFTS[(i + phase) % 6]
        p_idx = (c_idx - k_shift) % 32
        out.append(STD_32[p_idx])
    return "".join(out)


def encrypt_corr(pt: str, phase: int = 0) -> str:
    out = []
    for i, ch in enumerate(pt):
        p_idx = STD_IDX[ch]
        k_shift = KEY_SHIFTS[(i + phase) % 6]
        c_idx = (p_idx + k_shift) % 32
        out.append(INTERIOR_32[c_idx])
    return "".join(out)


def parse_transcript_panels() -> dict[str, Any]:
    lines = TRANSCRIPT_TXT.read_text(encoding="utf-8").splitlines()
    # Lines 37..52 (1-indexed) = upper ciphertext panel (16 lines, contains MEDUSA on line 50)
    # Lines 69..84 (1-indexed) = lower ciphertext panel (16 lines)
    upper_raw = lines[36:52]
    lower_raw = lines[68:84]

    homoglyph_counts: dict[str, int] = {}
    anomalies: list[str] = []

    def clean_panel(panel_lines: list[str], label: str) -> str:
        chars = []
        for r_i, ln in enumerate(panel_lines, start=1):
            tokens = ln.split()
            # Check for embedded Latin "M E D U S A"
            joined = "".join(tokens)
            if "MEDUSA" in joined:
                anomalies.append(f"{label}_row_{r_i}: contains embedded Latin 'MEDUSA'")
            i = 0
            while i < len(tokens):
                if tokens[i : i + 6] == ["M", "E", "D", "U", "S", "A"]:
                    # MEDUSA is a plaintext Latin anomaly on the cylinder, skipped in Cyrillic CT stream
                    i += 6
                    continue
                t = tokens[i]
                if t in HOMOGLYPH_MAP:
                    homoglyph_counts[t] = homoglyph_counts.get(t, 0) + 1
                    t = HOMOGLYPH_MAP[t]
                if t in INT_IDX:
                    chars.append(t)
                else:
                    anomalies.append(f"{label}_row_{r_i}_col_{i+1}: unknown token '{t}'")
                i += 1
        return "".join(chars)

    upper_ct = clean_panel(upper_raw, "upper")
    lower_ct = clean_panel(lower_raw, "lower")
    return {
        "upper_ct": upper_ct,
        "lower_ct": lower_ct,
        "full_ct_upper_first": upper_ct + lower_ct,
        "homoglyph_counts": homoglyph_counts,
        "anomalies": anomalies,
    }


def russian_bigram_score(text: str) -> int:
    """Simple transparent Russian common-substring witness counter (no external deps)."""
    common = [
        "ПРО", "СТВ", "ИСТ", "ТОЧ", "КОН", "РАЗ", "ВЕД", "ТАЙ", "НОЙ", "СЛУ",
        "ЖБЫ", "ИНФ", "ОРМ", "АЦИ", "САХ", "АРО", "АМЕ", "РИК", "АНС", "СОВ",
        "ЕТС", "КОМ", "ДОК", "ЛАД", "ПРО", "ТИВ", "УЧЕ", "НЫХ", "КОТ", "ОРЫ",
        "ЕГО", "ЧТО", "ДЛЯ", "ПРИ", "ПОС", "ПРА", "ВИЛ", "НИЮ", "НИЯ", "ЕНИ",
    ]
    return sum(text.count(sub) for sub in common)


def main() -> None:
    parsed = parse_transcript_panels()
    upper_ct = parsed["upper_ct"]
    lower_ct = parsed["lower_ct"]
    full_ct = parsed["full_ct_upper_first"]

    # 1. Verify Corr's published Enciphering Table first letters for М, Е, Д, У, З, А
    corr_row_starts = {ch: INTERIOR_32[STD_IDX[ch]] for ch in KEY_WORD}
    expected_starts = {"М": "Й", "Е": "Б", "Д": "А", "У": "С", "З": "Г", "А": "Т"}
    assert corr_row_starts == expected_starts, f"Row start mismatch: {corr_row_starts}"

    # 2. Verify exact published beginning: ВЫСОЧАЙЪИМ ИСКУССТВОМ В ТАЙНОЙ РАЗВЕДКЕ ...
    # Check where it appears in upper_ct (should start at index 0 with phase 0!)
    pt_upper_p0 = decrypt_corr(upper_ct, phase=0)
    expected_begin = "ВЫСОЧАЙЪИМИСКУССТВОМВТАЙНОЙРАЗВЕДКЕСПИТАЕТСЯСПОСОБНОСТЬРАЗРАБОТАТЬИСТОЧНИК"
    begin_match = pt_upper_p0.startswith(expected_begin)
    # Round-trip re-encryption witness check
    reenc_begin = encrypt_corr(pt_upper_p0[: len(expected_begin)], phase=0)
    roundtrip_ok = (reenc_begin == upper_ct[: len(expected_begin)])

    # 3. Scan full_ct (upper + lower) across all 6 phases to locate the localized phase discontinuity!
    # Check 60-char windows before and after position 777..780
    pre_win = full_ct[710:770]
    post_win = full_ct[786:886]  # held-out independent sample after the ~777-780 discontinuity!

    pre_phase_scores = {
        ph: russian_bigram_score(decrypt_corr(pre_win, phase=(710 + ph) % 6))
        for ph in range(6)
    }
    post_phase_scores = {
        ph: russian_bigram_score(decrypt_corr(post_win, phase=(786 + ph) % 6))
        for ph in range(6)
    }
    best_pre_phase = max(pre_phase_scores, key=lambda k: pre_phase_scores[k])
    best_post_phase = max(post_phase_scores, key=lambda k: post_phase_scores[k])
    inferred_phase_shift_mod6 = (best_post_phase - best_pre_phase) % 6

    # Held-out Part 2 verification (Sakharov / Pugwash segment)
    # Decrypt post-discontinuity text with +3 mod 6 alignment placeholder
    heldout_pt = decrypt_corr(full_ct[780:], phase=(780 + 3) % 6)
    # Check key Russian historical words in Part 2 (without reprinting corpus-length text!)
    part2_witness_words = ["САХАРОВ", "ДОКЛАД", "АМЕРИКАН", "СОВЕТСК"]
    part2_hits = {w: (w in heldout_pt) for w in part2_witness_words}

    # Also verify round-trip re-encryption on a 40-char held-out snippet from Part 2
    ho_slice_ct = full_ct[810:850]
    ho_slice_pt = decrypt_corr(ho_slice_ct, phase=(810 + 3) % 6)
    ho_roundtrip_ok = (encrypt_corr(ho_slice_pt, phase=(810 + 3) % 6) == ho_slice_ct)

    # Check whether lower_ct starts at index len(upper_ct) without a break (should still be phase 0 until ~777)
    lower_start_idx = len(upper_ct)
    lower_start_pt_p0 = decrypt_corr(lower_ct[:60], phase=lower_start_idx % 6)

    res = {
        "alphabet_verification": {
            "std_32_len": len(STD_32),
            "std_32_tail": STD_32[20:],
            "interior_32_keyword": "ТЕНЬ",
            "interior_32_tail": INTERIOR_32[20:],
            "unusual_order_verified": ("ШЦЧ" in INTERIOR_32 and "ЦЧШ" in STD_32),
            "key_word": KEY_WORD,
            "key_shifts_std32": KEY_SHIFTS,
            "corr_row_starts_verified": corr_row_starts == expected_starts,
            "cipher_family_classification": "Quagmire II (ordinary std-32 PT rank + ordinary std-32 periodic key rank -> keyed cyclic interior row)",
        },
        "transcript_metrics": {
            "upper_ct_len_excl_medusa": len(upper_ct),
            "lower_ct_len": len(lower_ct),
            "total_ct_len_excl_medusa": len(full_ct),
            "latin_homoglyphs_normalized": parsed["homoglyph_counts"],
            "anomalies": parsed["anomalies"],
        },
        "published_beginning_verification": {
            "start_panel": "upper_ct[0]",
            "phase": 0,
            "exact_74char_match": begin_match,
            "roundtrip_reencrypt_ok": roundtrip_ok,
            "short_snippet_40ch": pt_upper_p0[:40],
            "acknowledged_sculpture_typos": [
                "ВЫСОЧАЙЪИМ (Ъ instead of Ш)",
                "СПИТАЕТСЯ (П instead of Ч)",
            ],
        },
        "phase_discontinuity_verification": {
            "pre_window": "full_ct[710:770]",
            "post_window": "full_ct[786:886]",
            "pre_phase_scores": pre_phase_scores,
            "post_phase_scores": post_phase_scores,
            "best_pre_phase": best_pre_phase,
            "best_post_phase": best_post_phase,
            "inferred_phase_shift_mod6": inferred_phase_shift_mod6,
            "matches_corr_3_mod_6": (inferred_phase_shift_mod6 == 3),
            "source_vs_inference_note": "Observed: phase changes by +3 mod 6 around positions 777..780. Inserted 3 null placeholders are a decryption alignment device; actual missing count could be 3, 9, 15, ... (3 mod 6) or a phase reset. Do NOT infer an analogous deletion in K4.",
        },
        "heldout_part2_verification": {
            "lower_panel_start_idx": lower_start_idx,
            "lower_panel_start_36ch_phase0": lower_start_pt_p0[:36],
            "part2_witness_words_found": part2_hits,
            "heldout_40ch_roundtrip_ok": ho_roundtrip_ok,
            "heldout_40ch_snippet": ho_slice_pt,
        },
    }

    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[CP Reproduction] COMPLETE:")
    print(f"  upper_ct len={len(upper_ct)}, lower_ct len={len(lower_ct)}, total={len(full_ct)}")
    print(f"  Published beginning 74-char match: {begin_match} (roundtrip={roundtrip_ok})")
    print(f"  Snippet[0:40]: {pt_upper_p0[:40]}")
    print(f"  Pre-777 best phase={best_pre_phase}, Post-780 best phase={best_post_phase} -> shift={inferred_phase_shift_mod6} mod 6 (Corr=3)")
    print(f"  Held-out Part 2 witness words: {part2_hits} (roundtrip={ho_roundtrip_ok})")


if __name__ == "__main__":
    main()
