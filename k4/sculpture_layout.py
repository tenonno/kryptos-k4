"""Exact physical 28-row layout of the Kryptos copper ciphertext panel.

The left-hand ciphertext side of Jim Sanborn's Kryptos sculpture at CIA
headquarters is arranged in 28 rows (14 rows in the upper half covering K1 and
K2, and 14 rows in the lower half covering K3 and K4), totaling 869 characters
(865 letters A–Z plus 4 '?' separators).

Row lengths vary slightly between 29 and 33 characters, with rows 25–28 each
having 31 characters: K3 terminates with '?' at row 25 col 27, and K4 begins
immediately on the same row at cols 28–31 with "OBKR", followed by three full
31-character rows (4 + 31 + 31 + 31 = 97 characters).
"""

from __future__ import annotations

from typing import Any

from .data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT
from .k123 import K1_CIPHERTEXT, K2_CIPHERTEXT_RAW, K3_CIPHERTEXT_RAW

# Exact 28-row physical transcription of the Kryptos ciphertext panel.
# Rows 1-2:   K1 (63 chars)
# Rows 3-14:  K2 (372 chars: 369 letters + 3 '?')
# Rows 15-25: K3 (337 chars: 336 letters + 1 '?', ending at row 25 col 27)
# Rows 25-28: K4 (97 chars: row 25 cols 28-31 "OBKR" + 3 full 31-char rows)
CIPHER_PANEL_ROWS: list[str] = [
    # --- Upper half (Rows 1–14): K1 & K2 ---
    "EMUFPHZLRFAXYUSDJKZLDKRNSHGNFIVJ",   # Row 01 (len 32) — K1
    "YQTQUXQBQVYUVLLTREVJYQTMKYRDMFD",    # Row 02 (len 31) — K1
    "VFPJUDEEHZWETZYVGWHKKQETGFQJNCE",    # Row 03 (len 31) — K2
    "GGWHKK?DQMCPFQZDQMMIAGPFXHQRLG",     # Row 04 (len 30) — K2
    "TIMVMZJANQLVKQEDAGDVFRPJUNGEUNA",    # Row 05 (len 31) — K2
    "QZGZLECGYUXUEENJTBJLBQCRTBJDFHRR",   # Row 06 (len 32) — K2
    "YIZETKZEMVDUFKSJHKFWHKUWQLSZFTI",    # Row 07 (len 31) — K2
    "HHDDDUVH?DWKBFUFPWNTDFIYCUQZERE",    # Row 08 (len 31) — K2
    "EVLDKFEZMOQQJLTTUGSYQPFEUNLAVIDX",   # Row 09 (len 32) — K2
    "FLGGTEZ?FKZBSFDQVGOGIPUFXHHDRKF",    # Row 10 (len 31) — K2
    "FHQNTGPUAECNUVPDJMQCLQUMUNEDFQ",     # Row 11 (len 30) — K2
    "ELZZVRRGKFFVOEEXBDMVPNFQXEZLGRE",    # Row 12 (len 31) — K2
    "DNQFMPNZGLFLPMRJQYALMGNUVPDXVKP",    # Row 13 (len 31) — K2
    "DQUMEBEDMHDAFMJGZNUPLGEWJLLAETG",    # Row 14 (len 31) — K2
    # --- Lower half (Rows 15–28): K3 & K4 ---
    "ENDYAHROHNLSRHEOCPTEOIBIDYSHNAIA",   # Row 15 (len 32) — K3 (Y, A, R raised)
    "CHTNREYULDSLLSLLNOHSNOSMRWXMNE",     # Row 16 (len 30) — K3
    "TPRNGATIHNRARPESLNNELEBLPIIACAE",    # Row 17 (len 31) — K3
    "WMTWNDITEENRAHCTENEUDRETNHAEOE",     # Row 18 (len 30) — K3
    "TFOLSEDTIWENHAEIOYTEYQHEENCTAYCR",   # Row 19 (len 32) — K3
    "EIFTBRSPAMHHEWENATAMATEGYEERLB",     # Row 20 (len 30) — K3
    "TEEFOASFIOTUETUAEOTOARMAEERTNRTI",   # Row 21 (len 32) — K3
    "BSEDDNIAAHTTMSTEWPIEROAGRIEWFEB",    # Row 22 (len 31) — K3
    "AECTDDHILCEIHSITEGOEAOSDDRYDLORIT",  # Row 23 (len 33) — K3
    "RKLMLEHAGTDHARDPNEOHMGFMFEUHE",      # Row 24 (len 29) — K3
    "ECDMRIPFEIMEHNLSSTTRTVDOHW?OBKR",    # Row 25 (len 31) — K3 (1..27) + K4 (28..31)
    "UOXOGHULBSOLIFBBWFLRVQQPRNGKSSO",    # Row 26 (len 31) — K4
    "TWTQSJQSSEKZZWATJKLUDIAWINFBNYP",    # Row 27 (len 31) — K4
    "VTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR",    # Row 28 (len 31) — K4
]

# Notable physical anomalies on the ciphertext copper panel (1-based row, col).
# On row 15 ("ENDYAHR..."), the letters Y (col 4), A (col 5), and R (col 7)
# are physically raised (superscripted) above the baseline by ~1 cm.
RAISED_LETTER_COORDS: dict[tuple[int, int], str] = {
    (15, 4): "raised_yar",
    (15, 5): "raised_yar",
    (15, 7): "raised_yar",
}

PANEL_ANOMALIES: list[dict[str, Any]] = [
    {
        "id": "raised_yar",
        "row": 15,
        "cols": [4, 5, 7],
        "chars": "YAR",
        "context": "ENDYAHR",
        "title": "浮き上がった文字「Y・A・R」（15行目先頭 ENDYAHR）",
        "description": (
            "下半部（K3）の先頭行「ENDYAHR...」のうち、Y（4列目）・A（5列目）・R（7列目）が"
            "物理的に約1cm上方向へずれて（上付き状に）彫られている。サンボーン本人も意図的と認めている有名な物理的特徴。"
        ),
    },
    {
        "id": "k3_k4_shared_row",
        "row": 25,
        "cols": [27, 28, 29, 30, 31],
        "chars": "?OBKR",
        "context": "ECDMRIPFEIMEHNLSSTTRTVDOHW?OBKR",
        "title": "K3とK4が同一行に連続配置（25行目）",
        "description": (
            "K3の末尾「?」（25行目27列目）の直後から改行なしでK4の先頭4文字「OBKR」（28〜31列目）が始まり、"
            "続く26〜28行目が各31文字（4 + 31 + 31 + 31 = 97文字）で構成されている。"
        ),
    },
    {
        "id": "row_23_24_width_swing",
        "row": 23,
        "cols": list(range(1, 34)),
        "chars": "33 / 29",
        "context": "Row 23 (33 chars) / Row 24 (29 chars)",
        "title": "行幅の揺れ（23行目は最長33文字、24行目は最短29文字）",
        "description": (
            "彫刻パネルは概ね30〜32列で構成されるが、K3終盤の23行目のみ33文字、直後の24行目は29文字となっている。"
        ),
    },
]

# --- Module-level verification assertions ---
_PANEL_JOINED = "".join(CIPHER_PANEL_ROWS)
_K1_SLICE = "".join(CIPHER_PANEL_ROWS[0:2])
_K2_SLICE = "".join(CIPHER_PANEL_ROWS[2:14])
_K3_SLICE = "".join(CIPHER_PANEL_ROWS[14:24]) + CIPHER_PANEL_ROWS[24][:27]
_K4_SLICE = CIPHER_PANEL_ROWS[24][27:] + "".join(CIPHER_PANEL_ROWS[25:28])

assert len(CIPHER_PANEL_ROWS) == 28, f"Expected 28 rows, got {len(CIPHER_PANEL_ROWS)}"
assert len(_PANEL_JOINED) == 869, f"Expected 869 total chars, got {len(_PANEL_JOINED)}"
assert _PANEL_JOINED.count("?") == 4, f"Expected 4 '?' marks, got {_PANEL_JOINED.count('?')}"
assert len(_PANEL_JOINED.replace("?", "")) == 865, "Expected 865 A-Z letters"
assert _K1_SLICE == K1_CIPHERTEXT, "K1 slice does not match K1_CIPHERTEXT"
assert _K2_SLICE == K2_CIPHERTEXT_RAW, "K2 slice does not match K2_CIPHERTEXT_RAW"
assert _K3_SLICE == K3_CIPHERTEXT_RAW, "K3 slice does not match K3_CIPHERTEXT_RAW"
assert _K4_SLICE == K4_CIPHERTEXT, "K4 slice does not match K4_CIPHERTEXT"
assert _PANEL_JOINED == (
    K1_CIPHERTEXT + K2_CIPHERTEXT_RAW + K3_CIPHERTEXT_RAW + K4_CIPHERTEXT
), "Full panel concatenation mismatch"
assert CIPHER_PANEL_ROWS[24][26] == "?" and CIPHER_PANEL_ROWS[24][27:] == "OBKR"
assert [len(r) for r in CIPHER_PANEL_ROWS[24:28]] == [31, 31, 31, 31]


def _k4_crib_word_at(k4_index: int) -> str | None:
    """Return the official crib word covering 0-based K4 index, if any."""
    for start, word in CRIBS.items():
        if start <= k4_index < start + len(word):
            return word
    return None


def _section_for_position(row_1based: int, col_1based: int) -> str:
    """Return section label ('K1', 'K2', 'K3', or 'K4') for a 1-based (row, col)."""
    if row_1based <= 2:
        return "K1"
    if row_1based <= 14:
        return "K2"
    if row_1based < 25 or (row_1based == 25 and col_1based <= 27):
        return "K3"
    return "K4"


def build_sculpture_layout_payload() -> dict[str, Any]:
    """Build a JSON-serializable payload describing the physical 28-row sculpture.

    Each row includes 1-based row/column coordinates, section tags (K1–K4),
    physical anomaly flags (e.g. raised Y/A/R on row 15), and K4 crib markers
    for visualization in the web dashboard.
    """
    section_counters: dict[str, int] = {"K1": 0, "K2": 0, "K3": 0, "K4": 0}
    rows_payload: list[dict[str, Any]] = []
    global_idx = 0

    for row_idx, row_text in enumerate(CIPHER_PANEL_ROWS, start=1):
        cells: list[dict[str, Any]] = []
        row_sections: list[str] = []

        for col_idx, ch in enumerate(row_text, start=1):
            section = _section_for_position(row_idx, col_idx)
            if section not in row_sections:
                row_sections.append(section)

            sec_idx = section_counters[section]
            section_counters[section] += 1

            anomaly = RAISED_LETTER_COORDS.get((row_idx, col_idx))
            k4_idx = sec_idx if section == "K4" else None
            k4_crib_char = CRIB_CHARS.get(k4_idx) if k4_idx is not None else None
            k4_crib_word = _k4_crib_word_at(k4_idx) if k4_idx is not None else None

            cells.append(
                {
                    "row": row_idx,
                    "col": col_idx,
                    "global_index": global_idx,
                    "char": ch,
                    "section": section,
                    "section_index": sec_idx,
                    "is_question_mark": ch == "?",
                    "is_raised": anomaly == "raised_yar",
                    "anomaly": anomaly,
                    "k4_index": k4_idx,
                    "k4_crib_char": k4_crib_char,
                    "k4_crib_word": k4_crib_word,
                }
            )
            global_idx += 1

        rows_payload.append(
            {
                "row": row_idx,
                "half": "upper" if row_idx <= 14 else "lower",
                "text": row_text,
                "length": len(row_text),
                "sections": row_sections,
                "cells": cells,
            }
        )

    return {
        "total_rows": len(CIPHER_PANEL_ROWS),
        "total_chars": len(_PANEL_JOINED),
        "total_letters": len(_PANEL_JOINED.replace("?", "")),
        "total_question_marks": _PANEL_JOINED.count("?"),
        "min_cols": min(len(r) for r in CIPHER_PANEL_ROWS),
        "max_cols": max(len(r) for r in CIPHER_PANEL_ROWS),
        "half_split_after_row": 14,
        "k4_start": {
            "row": 25,
            "col": 28,
            "prefix": "OBKR",
        },
        "sections": [
            {
                "id": "K1",
                "half": "upper",
                "start": {"row": 1, "col": 1},
                "end": {"row": 2, "col": 31},
                "char_count": len(K1_CIPHERTEXT),
                "letter_count": len(K1_CIPHERTEXT),
                "question_marks": 0,
                "solved": True,
            },
            {
                "id": "K2",
                "half": "upper",
                "start": {"row": 3, "col": 1},
                "end": {"row": 14, "col": 31},
                "char_count": len(K2_CIPHERTEXT_RAW),
                "letter_count": len(K2_CIPHERTEXT_RAW.replace("?", "")),
                "question_marks": K2_CIPHERTEXT_RAW.count("?"),
                "solved": True,
            },
            {
                "id": "K3",
                "half": "lower",
                "start": {"row": 15, "col": 1},
                "end": {"row": 25, "col": 27},
                "char_count": len(K3_CIPHERTEXT_RAW),
                "letter_count": len(K3_CIPHERTEXT_RAW.replace("?", "")),
                "question_marks": K3_CIPHERTEXT_RAW.count("?"),
                "solved": True,
            },
            {
                "id": "K4",
                "half": "lower",
                "start": {"row": 25, "col": 28},
                "end": {"row": 28, "col": 31},
                "char_count": len(K4_CIPHERTEXT),
                "letter_count": len(K4_CIPHERTEXT),
                "question_marks": 0,
                "solved": False,
            },
        ],
        "anomalies": PANEL_ANOMALIES,
        "rows": rows_payload,
    }
