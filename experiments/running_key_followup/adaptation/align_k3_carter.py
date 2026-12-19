#!/usr/bin/env python3
"""Verified alignment and quantitative edit inventory: Carter & Mace (1923) Vol. I -> Kryptos K3.

Uses:
  - Verified K3 decoded sculpture plaintext from k4/k123.py (336 A-Z letters).
  - Two independent 1923 first-edition Internet Archive XML scans:
      1. Doran 1923 (NY, MIT Libraries): tomboftutankhame00cart_1, pp. 141-142 (leaves 163-164)
      2. Cassell 1923 (London/NY, Univ. of Toronto): tomboftutankhame01cart, pp. 95-96 (leaves 155-156)
  - Plus IGNCA Cassell 1923 raw djvu.txt (in.gov.ignca.17094) for OCR-vs-edition separation.

Outputs structured metrics to experiments/running_key_followup/adaptation/alignment_results.json.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.k123 import decrypt_k3_steps

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "alignment_results.json"
CACHE_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "k4_sources_rk_cache"

# Verified consensus 1923 printed text (confirmed identically on Doran pp. 141-142
# and Cassell pp. 95-96; the single Doran OCR artifact 'wTas' -> 'was' is documented
# separately and never attributed to Sanborn).
CARTER_1923_CONSENSUS_PROSE = (
    "Slowly, desperately slowly it seemed to us as we watched, the remains of "
    "passage debris that encumbered the lower part of the doorway were removed, "
    "until at last we had the whole door clear before us. The decisive moment "
    "had arrived. With trembling hands I made a tiny breach in the upper left hand "
    "corner. Darkness and blank space, as far as an iron testing-rod could reach, "
    "showed that whatever lay beyond was empty, and not filled like the passage we "
    "had just cleared. Candle tests were applied as a precaution against possible "
    "foul gases, and then, widening the hole a little, I inserted the candle and "
    "peered in, Lord Carnarvon, Lady Evelyn and Callender standing anxiously beside "
    "me to hear the verdict. At first I could see nothing, the hot air escaping from "
    "the chamber causing the candle flame to flicker, but presently, as my eyes grew "
    "accustomed to the light, details of the room within emerged slowly from the mist, "
    "strange animals, statues, and gold—everywhere the glint of gold. For the moment—"
    "an eternity it must have seemed to the others standing by—I was struck dumb with "
    "amazement, and when Lord Carnarvon, unable to stand the suspense any longer, "
    "inquired anxiously, \"Can you see anything?\""
)


def to_alpha(s: str) -> str:
    return re.sub(r"[^A-Za-z]+", "", s).upper()


def affine_global_align(
    src: str,
    tgt: str,
    match: float = 2.0,
    mismatch: float = -2.0,
    gap_open: float = -8.0,
    gap_ext: float = -0.25,
) -> tuple[float, str, str]:
    """Gotoh affine-gap global alignment (src = Carter, tgt = K3).

    High gap_open with small gap_ext captures editorial clause excisions as
    contiguous deleted blocks rather than scattering single-letter gaps.
    """
    m, n = len(src), len(tgt)
    NEG = -1e18
    M = [[NEG] * (n + 1) for _ in range(m + 1)]
    D = [[NEG] * (n + 1) for _ in range(m + 1)]  # gap in tgt (deletion from src)
    I = [[NEG] * (n + 1) for _ in range(m + 1)]  # gap in src (insertion into tgt)

    M[0][0] = 0.0
    for i in range(1, m + 1):
        D[i][0] = gap_open + gap_ext * i
    for j in range(1, n + 1):
        I[0][j] = gap_open + gap_ext * j

    for i in range(1, m + 1):
        si = src[i - 1]
        Mi, Mi1 = M[i], M[i - 1]
        Di, Di1 = D[i], D[i - 1]
        Ii = I[i]
        for j in range(1, n + 1):
            sc = match if si == tgt[j - 1] else mismatch
            best_prev = Mi1[j - 1]
            if Di1[j - 1] > best_prev:
                best_prev = Di1[j - 1]
            if I[i - 1][j - 1] > best_prev:
                best_prev = I[i - 1][j - 1]
            Mi[j] = best_prev + sc

            # Deletion from src (advance i, gap in tgt)
            d_open = Mi1[j] + gap_open + gap_ext
            d_ext = Di1[j] + gap_ext
            Di[j] = d_open if d_open >= d_ext else d_ext

            # Insertion into tgt (advance j, gap in src)
            i_open = Mi[j - 1] + gap_open + gap_ext
            i_ext = Ii[j - 1] + gap_ext
            Ii[j] = i_open if i_open >= i_ext else i_ext

    # Backtrack
    state = 0
    best_end = M[m][n]
    if D[m][n] > best_end:
        best_end = D[m][n]
        state = 1
    if I[m][n] > best_end:
        best_end = I[m][n]
        state = 2

    al_src: list[str] = []
    al_tgt: list[str] = []
    i, j = m, n
    eps = 1e-9
    while i > 0 or j > 0:
        if state == 0:
            sc = match if src[i - 1] == tgt[j - 1] else mismatch
            prev = M[i][j] - sc
            al_src.append(src[i - 1])
            al_tgt.append(tgt[j - 1])
            if abs(M[i - 1][j - 1] - prev) < eps:
                state = 0
            elif abs(D[i - 1][j - 1] - prev) < eps:
                state = 1
            else:
                state = 2
            i -= 1
            j -= 1
        elif state == 1:
            al_src.append(src[i - 1])
            al_tgt.append("-")
            if i > 1 and abs(D[i][j] - (D[i - 1][j] + gap_ext)) < eps:
                state = 1
            else:
                state = 0
            i -= 1
        else:
            al_src.append("-")
            al_tgt.append(tgt[j - 1])
            if j > 1 and abs(I[i][j] - (I[i][j - 1] + gap_ext)) < eps:
                state = 2
            else:
                state = 0
            j -= 1

    al_src.reverse()
    al_tgt.reverse()
    return best_end, "".join(al_src), "".join(al_tgt)


def levenshtein_distance_and_cooptimal_count(src: str, tgt: str) -> tuple[int, int]:
    """Compute exact unit-cost Levenshtein distance and (capped) count of co-optimal paths."""
    m, n = len(src), len(tgt)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    cnt = [[0] * (n + 1) for _ in range(m + 1)]
    CAP = 10**12
    for i in range(m + 1):
        dp[i][0] = i
        cnt[i][0] = 1
    for j in range(n + 1):
        dp[0][j] = j
        cnt[0][j] = 1
    for i in range(1, m + 1):
        si = src[i - 1]
        for j in range(1, n + 1):
            c_sub = dp[i - 1][j - 1] + (0 if si == tgt[j - 1] else 1)
            c_del = dp[i - 1][j] + 1
            c_ins = dp[i][j - 1] + 1
            best = min(c_sub, c_del, c_ins)
            dp[i][j] = best
            ways = 0
            if c_sub == best:
                ways += cnt[i - 1][j - 1]
            if c_del == best:
                ways += cnt[i - 1][j]
            if c_ins == best:
                ways += cnt[i][j - 1]
            cnt[i][j] = min(CAP, ways)
    return dp[m][n], cnt[m][n]


def summarize_alignment(al_src: str, al_tgt: str) -> dict[str, Any]:
    """Extract contiguous exact runs, deletion blocks, insertions, substitutions, and per-K3-char mapping."""
    exact_runs: list[dict[str, Any]] = []
    deletions: list[dict[str, Any]] = []
    insertions: list[dict[str, Any]] = []
    substitutions: list[dict[str, Any]] = []
    k3_to_src: list[int | None] = []  # for each K3 index 0..len(k3)-1, aligned Carter index or None

    si = 0
    ti = 0
    cur_run_start_s = cur_run_start_t = None
    cur_run_chars: list[str] = []
    cur_del_start_s = cur_del_at_t = None
    cur_del_chars: list[str] = []
    cur_ins_at_s = cur_ins_start_t = None
    cur_ins_chars: list[str] = []

    def flush_run() -> None:
        nonlocal cur_run_start_s, cur_run_start_t, cur_run_chars
        if cur_run_chars:
            exact_runs.append({
                "src_start": cur_run_start_s,
                "k3_start": cur_run_start_t,
                "length": len(cur_run_chars),
                "text": "".join(cur_run_chars),
            })
            cur_run_start_s = cur_run_start_t = None
            cur_run_chars = []

    def flush_del() -> None:
        nonlocal cur_del_start_s, cur_del_at_t, cur_del_chars
        if cur_del_chars:
            deletions.append({
                "src_start": cur_del_start_s,
                "k3_pos": cur_del_at_t,
                "length": len(cur_del_chars),
                "preview": "".join(cur_del_chars)[:40] + ("..." if len(cur_del_chars) > 40 else ""),
            })
            cur_del_start_s = cur_del_at_t = None
            cur_del_chars = []

    def flush_ins() -> None:
        nonlocal cur_ins_at_s, cur_ins_start_t, cur_ins_chars
        if cur_ins_chars:
            insertions.append({
                "src_pos": cur_ins_at_s,
                "k3_start": cur_ins_start_t,
                "length": len(cur_ins_chars),
                "text": "".join(cur_ins_chars),
            })
            cur_ins_at_s = cur_ins_start_t = None
            cur_ins_chars = []

    for cs, ct in zip(al_src, al_tgt):
        if cs == ct:
            flush_del()
            flush_ins()
            if cur_run_start_s is None:
                cur_run_start_s, cur_run_start_t = si, ti
            cur_run_chars.append(cs)
            k3_to_src.append(si)
            si += 1
            ti += 1
        elif cs != "-" and ct == "-":
            flush_run()
            flush_ins()
            if cur_del_start_s is None:
                cur_del_start_s, cur_del_at_t = si, ti
            cur_del_chars.append(cs)
            si += 1
        elif cs == "-" and ct != "-":
            flush_run()
            flush_del()
            if cur_ins_at_s is None:
                cur_ins_at_s, cur_ins_start_t = si, ti
            cur_ins_chars.append(ct)
            k3_to_src.append(None)
            ti += 1
        else:
            flush_run()
            flush_del()
            flush_ins()
            substitutions.append({
                "src_pos": si,
                "k3_pos": ti,
                "src_char": cs,
                "k3_char": ct,
            })
            k3_to_src.append(si)
            si += 1
            ti += 1

    flush_run()
    flush_del()
    flush_ins()

    exact_matches = sum(r["length"] for r in exact_runs)
    del_chars = sum(d["length"] for d in deletions)
    ins_chars = sum(x["length"] for x in insertions)
    return {
        "src_len": si,
        "k3_len": ti,
        "exact_matches": exact_matches,
        "substitutions_count": len(substitutions),
        "deletion_blocks_count": len(deletions),
        "deleted_chars_total": del_chars,
        "insertion_blocks_count": len(insertions),
        "inserted_chars_total": ins_chars,
        "exact_runs_ge10": [r for r in exact_runs if r["length"] >= 10],
        "all_exact_runs_count": len(exact_runs),
        "longest_exact_run": max(r["length"] for r in exact_runs),
        "deletions": deletions,
        "insertions": insertions,
        "substitutions": substitutions,
        "k3_to_src_map": k3_to_src,
    }


def analyze_k4_shaped_windows_in_k3(
    carter_alpha: str,
    k3_alpha: str,
    k3_to_src: list[int | None],
) -> dict[str, Any]:
    """For every 97-char window t in 0..len(k3)-97 (240 windows), compute:
      - Exact Levenshtein distance of the 11-char fit snippet K3[t+63:t+74] to its aligned Carter span
      - Exact Levenshtein distance of the 13-char holdout snippet K3[t+21:t+34] to its aligned Carter span
      - Signed source-space gap: src_pos(t+63) - src_pos(t+21) vs nominal 42!
    """
    n_win = len(k3_alpha) - 97 + 1  # 240
    win_rows: list[dict[str, Any]] = []
    exact_11_count = 0
    exact_both_and_gap42 = 0
    ocr1_both_and_gap42pm3 = 0
    gap_values: list[int] = []

    for t in range(n_win):
        # 13-char holdout snippet: K3[t+21 : t+34]
        h_s, h_e = t + 21, t + 34
        # 11-char fit snippet: K3[t+63 : t+74]
        f_s, f_e = t + 63, t + 74

        # Find aligned Carter span for each snippet
        def _span_stats(a: int, b: int) -> tuple[int | None, int | None, int, bool]:
            mapped = [k3_to_src[i] for i in range(a, b) if k3_to_src[i] is not None]
            if not mapped:
                return None, None, b - a, False
            lo, hi = min(mapped), max(mapped) + 1
            sub_src = carter_alpha[lo:hi]
            sub_k3 = k3_alpha[a:b]
            if sub_src == sub_k3:
                return lo, hi, 0, True
            dist, _ = levenshtein_distance_and_cooptimal_count(sub_src, sub_k3)
            return lo, hi, dist, False

        h_lo, h_hi, h_ed, h_exact = _span_stats(h_s, h_e)
        f_lo, f_hi, f_ed, f_exact = _span_stats(f_s, f_e)
        gap = (f_lo - h_lo) if (f_lo is not None and h_lo is not None) else None
        if gap is not None:
            gap_values.append(gap)
        if f_exact:
            exact_11_count += 1
        if f_exact and h_exact and gap == 42:
            exact_both_and_gap42 += 1
        if f_ed <= 1 and h_ed <= 1 and gap is not None and abs(gap - 42) <= 3:
            ocr1_both_and_gap42pm3 += 1

        win_rows.append({
            "t": t,
            "holdout_src_lo": h_lo,
            "holdout_src_len": (h_hi - h_lo) if (h_lo is not None and h_hi is not None) else None,
            "holdout_edit_dist": h_ed,
            "fit11_src_lo": f_lo,
            "fit11_src_len": (f_hi - f_lo) if (f_lo is not None and f_hi is not None) else None,
            "fit11_edit_dist": f_ed,
            "signed_src_gap": gap,
            "delta_from_42": (gap - 42) if gap is not None else None,
        })

    # Also highlight the 3 disjoint non-overlapping 97-char windows: t = 0, 97, 194
    disjoint_3 = [win_rows[0], win_rows[97], win_rows[194]]

    return {
        "n_overlapping_windows": n_win,
        "exact_fit11_windows": exact_11_count,
        "exact_both_and_gap42_windows": exact_both_and_gap42,
        "ocr1_both_and_gap42pm3_windows": ocr1_both_and_gap42pm3,
        "signed_gap_min": min(gap_values),
        "signed_gap_median": sorted(gap_values)[len(gap_values) // 2],
        "signed_gap_max": max(gap_values),
        "gap_eq_42_count": sum(1 for g in gap_values if g == 42),
        "gap_within_42pm3_count": sum(1 for g in gap_values if abs(g - 42) <= 3),
        "gap_gt_100_count": sum(1 for g in gap_values if g > 100),
        "disjoint_3_windows_t0_97_194": disjoint_3,
        "windows": win_rows,
    }


def main() -> None:
    k3_pt = decrypt_k3_steps()["plaintext"]
    assert len(k3_pt) == 336

    carter_alpha = to_alpha(CARTER_1923_CONSENSUS_PROSE)

    # Verify consensus against Doran 1923 XML and Cassell 1923 Toronto XML
    doran_alpha_full = (CACHE_DIR / "normalized" / "carter_doran_1923_alpha.txt").read_text(encoding="ascii")
    toronto_alpha_full = (CACHE_DIR / "normalized" / "carter_toronto_1923_alpha.txt").read_text(encoding="ascii")
    ignca_alpha_full = (CACHE_DIR / "normalized" / "carter_ignca_1923_raw_alpha.txt").read_text(encoding="ascii")

    pos_tor = toronto_alpha_full.find(carter_alpha)
    assert pos_tor >= 0, "Consensus 1923 prose should match Toronto Cassell 1923 XML 100% identically!"

    # Doran has the single documented OCR artifact 'wTas' -> 'WTAS' in the excised sentence
    pos_dor_start = doran_alpha_full.find(carter_alpha[:60])
    pos_dor_end = doran_alpha_full.find(carter_alpha[-40:], pos_dor_start) + 40
    doran_slice = doran_alpha_full[pos_dor_start:pos_dor_end]
    doran_ocr_dist, _ = levenshtein_distance_and_cooptimal_count(carter_alpha, doran_slice)

    # 1. Primary affine-gap alignment (editorial clause excision model)
    score_aff, al_s_aff, al_t_aff = affine_global_align(carter_alpha, k3_pt)
    summ_aff = summarize_alignment(al_s_aff, al_t_aff)

    # 2. Alternative alignment sensitivity: stricter gap_open (-12) vs looser (-4) vs unit Levenshtein
    score_strict, al_s_st, al_t_st = affine_global_align(carter_alpha, k3_pt, gap_open=-12.0, gap_ext=-0.2)
    summ_strict = summarize_alignment(al_s_st, al_t_st)
    score_loose, al_s_lo, al_t_lo = affine_global_align(carter_alpha, k3_pt, gap_open=-3.0, gap_ext=-1.0)
    summ_loose = summarize_alignment(al_s_lo, al_t_lo)
    lev_dist, lev_coopt = levenshtein_distance_and_cooptimal_count(carter_alpha, k3_pt)

    # 3. Normalization dependence: Carter with X-periods vs K3
    carter_x = re.sub(r"[.!?]+", " X ", CARTER_1923_CONSENSUS_PROSE)
    carter_x_alpha = to_alpha(carter_x)
    _, al_sx, al_tx = affine_global_align(carter_x_alpha, k3_pt)
    summ_x = summarize_alignment(al_sx, al_tx)

    # 4. K4-shaped 11+13 sliding window analysis inside K3
    win_analysis = analyze_k4_shaped_windows_in_k3(carter_alpha, k3_pt, summ_aff["k3_to_src_map"])

    out = {
        "sources_verified": {
            "k3_plaintext_len": len(k3_pt),
            "k3_plaintext": k3_pt,
            "carter_1923_consensus_alpha_len": len(carter_alpha),
            "carter_toronto_1923_exact_offset": pos_tor,
            "carter_toronto_1923_facsimile_pages": [
                "https://archive.org/details/tomboftutankhame01cart/page/n154/mode/1up",
                "https://archive.org/details/tomboftutankhame01cart/page/n155/mode/1up",
            ],
            "carter_doran_1923_offset": pos_dor_start,
            "carter_doran_1923_facsimile_pages": [
                "https://archive.org/details/tomboftutankhame00cart_1/page/n162/mode/1up",
                "https://archive.org/details/tomboftutankhame00cart_1/page/n163/mode/1up",
            ],
            "doran_vs_consensus_ocr_edit_dist": doran_ocr_dist,
            "doran_ocr_artifact_note": "Doran XML leaf 163 reads 'wTas' for 'was' inside an excised sentence; Cassell Toronto XML leaf 155 matches printed consensus 100% identically.",
        },
        "primary_affine_alignment": {
            "params": {"match": 2.0, "mismatch": -2.0, "gap_open": -8.0, "gap_ext": -0.25},
            "score": score_aff,
            **{k: v for k, v in summ_aff.items() if k != "k3_to_src_map"},
        },
        "alternative_alignments_sensitivity": {
            "strict_affine_go12": {
                "score": score_strict,
                "exact_matches": summ_strict["exact_matches"],
                "substitutions_count": summ_strict["substitutions_count"],
                "deletion_blocks_count": summ_strict["deletion_blocks_count"],
                "insertion_blocks_count": summ_strict["insertion_blocks_count"],
            },
            "loose_affine_go3": {
                "score": score_loose,
                "exact_matches": summ_loose["exact_matches"],
                "substitutions_count": summ_loose["substitutions_count"],
                "deletion_blocks_count": summ_loose["deletion_blocks_count"],
                "insertion_blocks_count": summ_loose["insertion_blocks_count"],
            },
            "unit_levenshtein": {
                "distance": lev_dist,
                "cooptimal_paths_capped_1e12": lev_coopt,
            },
            "carter_x_period_norm": {
                "carter_x_len": len(carter_x_alpha),
                "exact_matches": summ_x["exact_matches"],
                "substitutions_count": summ_x["substitutions_count"],
                "insertion_blocks_count": summ_x["insertion_blocks_count"],
                "inserted_chars_total": summ_x["inserted_chars_total"],
            },
        },
        "k4_shaped_window_geometry_in_k3": {
            k: v for k, v in win_analysis.items() if k != "windows"
        },
        "k4_shaped_windows_all_240": win_analysis["windows"],
    }

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Carter consensus len={len(carter_alpha)}, K3 len={len(k3_pt)}, compression={len(k3_pt)/len(carter_alpha):.3f}")
    print(f"Toronto exact match at offset {pos_tor}; Doran OCR edit dist={doran_ocr_dist} ('wTas')")
    print(f"Affine alignment: exact={summ_aff['exact_matches']}/336, subs={summ_aff['substitutions_count']}, "
          f"del_blocks={summ_aff['deletion_blocks_count']} ({summ_aff['deleted_chars_total']} chars), "
          f"ins_blocks={summ_aff['insertion_blocks_count']} ({summ_aff['inserted_chars_total']} chars), "
          f"longest_run={summ_aff['longest_exact_run']}")
    print("Deletions:", json.dumps(summ_aff["deletions"], indent=2))
    print("Insertions:", json.dumps(summ_aff["insertions"], indent=2))
    print("Substitutions:", json.dumps(summ_aff["substitutions"], indent=2))
    print(f"Unit Levenshtein dist={lev_dist}, co-optimal paths (capped)={lev_coopt:,}")
    print("K4-shaped 240 windows summary:", json.dumps(out["k4_shaped_window_geometry_in_k3"], indent=2))


if __name__ == "__main__":
    main()
