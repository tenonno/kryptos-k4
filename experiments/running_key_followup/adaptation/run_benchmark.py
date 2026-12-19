#!/usr/bin/env python3
"""Known-Source Recovery Benchmark for Carter-to-K3 Editorial Adaptation & Out-of-Sample Calibration.

Strictly follows experiments/running_key_followup/adaptation/PROTOCOL.md.
Enforces <= 2 compute threads. Writes benchmark_results.json under adaptation/.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIBS, K4_CIPHERTEXT, STD_ALPHABET
from k4.k123 import decrypt_k3_steps
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    MODES_12,
    N_K4,
    bc_1indel_scores_for_mode,
    encrypt_rk_97,
    eval_ene_and_east,
    eval_ene_gap_tolerance,
    mode_label,
    precompute_mode_reqs,
    text_to_az_u8,
)

OUT_DIR = Path(__file__).resolve().parent
ALIGN_JSON = OUT_DIR / "alignment_results.json"
OUT_JSON = OUT_DIR / "benchmark_results.json"
CACHE_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "k4_sources_rk_cache"

MAX_THREADS = 2
PG_SMITH_URL = "https://www.gutenberg.org/cache/epub/59783/pg59783.txt"


def ensure_smith_1923() -> tuple[str, str, str]:
    """Fetch G. Elliot Smith (1923, PG #59783) into %TEMP% cache; return (prose, alpha, sha256)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = CACHE_DIR / "pg59783.txt"
    if not raw_path.exists():
        # Check common local temp cache locations from prior runs
        candidate_paths = [
            Path(os.environ.get("TEMP", tempfile.gettempdir())) / "carter_volume_rk_cache" / "pg59783.txt",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "carter_volume_rk_cache" / "pg59783.txt",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "pd_corpus_rk_cache" / "pg59783.txt",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "german_and_books_rk_cache" / "pg59783.txt",
        ]
        found = next((p for p in candidate_paths if p.exists() and p.stat().st_size > 50000), None)
        if found is not None:
            raw_path.write_bytes(found.read_bytes())
        else:
            urls = [
                PG_SMITH_URL,
                "https://www.gutenberg.org/files/59783/59783-0.txt",
                "https://www.gutenberg.org/ebooks/59783.txt.utf-8",
            ]
            last_err: Exception | None = None
            for u in urls:
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(u, headers={"User-Agent": "K4AdaptationAudit/1.0"})
                        with urllib.request.urlopen(req, timeout=45) as r:
                            raw_path.write_bytes(r.read())
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                        time.sleep(2.0)
                if last_err is None:
                    break
            if last_err is not None:
                raise last_err
    raw = raw_path.read_text(encoding="utf-8", errors="replace")
    m_s = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
    if m_s:
        raw = raw[m_s.end() :]
    m_e = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
    if m_e:
        raw = raw[: m_e.start()]
    alpha = re.sub(r"[^A-Za-z]+", "", raw).upper()
    sha = hashlib.sha256(alpha.encode("ascii")).hexdigest()
    return raw, alpha, sha


def eval_ene_monotonic_excision(
    text_u8: np.ndarray,
    offset: int,
    ene_req: np.ndarray,
    ene_rel: int,
    orient: str,
    max_excision: int = 220,
) -> tuple[int, int]:
    """Evaluate best 13-letter holdout match over monotonic upstream excision gap [42, 42 + max_excision].

    For orient == 'fwd': BC is at offset+63, nominal ENE is at offset+21; upstream excision means
    true ENE starts earlier at offset+21 - d for d in [0, max_excision] (source gap = 42 + d).
    For orient == 'rev': BC is at offset+23, nominal ENE is at offset+63; upstream excision in
    reversed key means ENE starts later at offset+63 + d for d in [0, max_excision].
    """
    L = len(text_u8)
    if orient == "fwd":
        lo = max(0, offset + ene_rel - max_excision)
        hi = min(L - 13, offset + ene_rel)
        if hi < lo:
            return 0, 0
        w = hi - lo + 1
        sc = np.zeros(w, dtype=np.uint8)
        for j in range(13):
            sc += (text_u8[lo + j : lo + j + w] == ene_req[j])
        best_idx = int(np.argmax(sc))
        best_ene = int(sc[best_idx])
        best_pos = lo + best_idx
        best_d = (offset + ene_rel) - best_pos  # >= 0
        return best_ene, best_d
    else:
        lo = max(0, offset + ene_rel)
        hi = min(L - 13, offset + ene_rel + max_excision)
        if hi < lo:
            return 0, 0
        w = hi - lo + 1
        sc = np.zeros(w, dtype=np.uint8)
        for j in range(13):
            sc += (text_u8[lo + j : lo + j + w] == ene_req[j])
        best_idx = int(np.argmax(sc))
        best_ene = int(sc[best_idx])
        best_pos = lo + best_idx
        best_d = best_pos - (offset + ene_rel)  # >= 0
        return best_ene, best_d


def retrieve_and_eval_all_models(
    text_u8: np.ndarray,
    ciphertext: str,
    true_span: tuple[int, int] | None = None,
    max_excision: int = 220,
    max_anchors_per_model: int = 200,
) -> dict[str, Any]:
    """Run all 4 predeclared retrieval models (M1 Literal, M2 OCR-Only, M3a Bounded Editorial,
    M3b Relaxed Editorial) on `text_u8` across all 12 modes using ONLY the 11-letter fit snippet
    for retrieval, freeze retrieved anchors, then evaluate the 13-letter holdout.
    """
    n_win = len(text_u8) - N_K4 + 1
    reqs = precompute_mode_reqs(ciphertext)

    # Collect admissible anchors per model: list of (score, mode_idx, offset)
    m1_anchors: list[tuple[int, int, int]] = []   # exact == 11
    m2_anchors: list[tuple[int, int, int]] = []   # 1-indel >= 10 (also used for M3a)
    m3b_anchors: list[tuple[int, int, int]] = []  # exact >= 8

    for mode_idx, (bc_req, bc_rel, _er, _erel) in enumerate(reqs):
        # Exact 0-indel scores
        sc0 = np.zeros(n_win, dtype=np.uint8)
        for j in range(11):
            sc0 += (text_u8[bc_rel + j : bc_rel + j + n_win] == bc_req[j])

        idx11 = np.flatnonzero(sc0 == 11)
        for o in idx11:
            m1_anchors.append((11, mode_idx, int(o)))

        idx8 = np.flatnonzero(sc0 >= 8)
        for o in idx8:
            m3b_anchors.append((int(sc0[o]), mode_idx, int(o)))

        # 1-indel scores
        sc1 = bc_1indel_scores_for_mode(text_u8, bc_req, bc_rel, n_win)
        idx10 = np.flatnonzero(sc1 >= 10)
        for o in idx10:
            m2_anchors.append((int(sc1[o]), mode_idx, int(o)))

    # Deterministic sort: (-score, mode_idx asc, offset asc), frozen BEFORE revealing holdout!
    m1_anchors.sort(key=lambda x: (-x[0], x[1], x[2]))
    m2_anchors.sort(key=lambda x: (-x[0], x[1], x[2]))
    m3b_anchors.sort(key=lambda x: (-x[0], x[1], x[2]))

    def _is_true(off: int) -> bool:
        if true_span is None:
            return False
        lo, hi = true_span
        return lo - 80 <= off <= hi

    def _eval_model(
        anchors: list[tuple[int, int, int]],
        holdout_kind: str,
    ) -> dict[str, Any]:
        total_anchors = len(anchors)
        used = anchors[:max_anchors_per_model]
        true_anchors = 0
        wrong_anchors = 0
        best_true_ene = -1
        best_wrong_ene = -1
        best_overall_ene = -1
        best_overall_is_true = False
        best_delta = None

        for sc, m_idx, off in used:
            _, _, er, erel = reqs[m_idx]
            orient = MODES_12[m_idx][2]
            if holdout_kind == "exact":
                ene, _, _, _ = eval_ene_and_east(text_u8, off, er, erel, orient)
                d = 0
            elif holdout_kind == "gap_pm3":
                ene, d, _ = eval_ene_gap_tolerance(text_u8, off, er, erel, orient, max_delta=3)
            elif holdout_kind == "monotonic_excision":
                ene, d = eval_ene_monotonic_excision(text_u8, off, er, erel, orient, max_excision=max_excision)
            else:
                raise ValueError(holdout_kind)

            is_t = _is_true(off)
            if is_t:
                true_anchors += 1
                if ene > best_true_ene:
                    best_true_ene = ene
            else:
                wrong_anchors += 1
                if ene > best_wrong_ene:
                    best_wrong_ene = ene
            if ene > best_overall_ene:
                best_overall_ene = ene
                best_overall_is_true = is_t
                best_delta = d

        return {
            "total_admissible_anchors": total_anchors,
            "true_span_anchors": true_anchors,
            "wrong_span_anchors": wrong_anchors,
            "best_true_ene": best_true_ene,
            "best_wrong_ene": best_wrong_ene,
            "best_overall_ene": best_overall_ene,
            "best_overall_is_true": best_overall_is_true,
            "best_delta": best_delta,
        }

    return {
        "M1_literal": _eval_model(m1_anchors, "exact"),
        "M2_ocr_only": _eval_model(m2_anchors, "gap_pm3"),
        "M3a_bounded_editorial": _eval_model(m2_anchors, "monotonic_excision"),
        "M3b_relaxed_editorial": _eval_model(m3b_anchors, "monotonic_excision"),
    }


def make_synthetic_ct_from_key(key_97: str, mode_idx: int, rng: random.Random) -> str:
    alpha_name, mode, orient = MODES_12[mode_idx]
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
    pt_chars[ENE_START : ENE_START + len(ENE_WORD)] = list(ENE_WORD)
    pt_chars[BC_START : BC_START + len(BC_WORD)] = list(BC_WORD)
    return encrypt_rk_97("".join(pt_chars), key_97, alpha_name, mode, orient)


def generate_independent_adapted_passage(
    prose_block: str,
    rng: random.Random,
    p_cut: float = 0.45,
    p_char_edit: float = 0.015,
) -> str | None:
    """Independently defined stochastic monotonic editorial-adaptation process (zero K4 leakage):
      - Split prose into clauses/sentences on [.!?;,]
      - Independently keep/excise clauses (excision prob p_cut)
      - Apply rare local spelling edits (substitution or single-char deletion at rate p_char_edit)
    """
    clauses = [c.strip() for c in re.split(r"(?<=[.!?;,])\s+", prose_block) if len(re.sub(r"[^A-Za-z]+", "", c)) >= 12]
    if len(clauses) < 4:
        return None
    kept = []
    # Keep first clause to anchor start, then stochastically excise subsequent clauses
    kept.append(clauses[0])
    for c in clauses[1:]:
        if rng.random() >= p_cut:
            kept.append(c)
    alpha = re.sub(r"[^A-Za-z]+", "", " ".join(kept)).upper()
    if len(alpha) < 105:
        return None
    # Rare local spelling/word edits
    chars = list(alpha)
    out_chars: list[str] = []
    for ch in chars:
        r = rng.random()
        if r < p_char_edit * 0.5:
            # single-char deletion (like DESPERATELY -> DESPARATLY)
            continue
        elif r < p_char_edit:
            # single-char substitution
            out_chars.append(rng.choice(STD_ALPHABET))
        else:
            out_chars.append(ch)
    res = "".join(out_chars)
    return res[:97] if len(res) >= 97 else None


def main() -> None:
    t0 = time.perf_counter()
    align_data = json.loads(ALIGN_JSON.read_text(encoding="utf-8"))
    k3_pt = decrypt_k3_steps()["plaintext"]
    assert len(k3_pt) == 336

    # Load Carter Vol. I (Toronto 1923 clean XML) and Doran 1923 clean XML
    toronto_str = (CACHE_DIR / "normalized" / "carter_toronto_1923_alpha.txt").read_text(encoding="ascii")
    doran_str = (CACHE_DIR / "normalized" / "carter_doran_1923_alpha.txt").read_text(encoding="ascii")
    toronto_u8 = text_to_az_u8(toronto_str)
    doran_u8 = text_to_az_u8(doran_str)

    # True Chapter V breach span in Toronto 1923
    tor_breach_start = align_data["sources_verified"]["carter_toronto_1923_exact_offset"]
    tor_breach_end = tor_breach_start + align_data["sources_verified"]["carter_1923_consensus_alpha_len"]
    tor_span = (tor_breach_start, tor_breach_end)

    # Load Hard Negative 1 / Held-Out Calibration Book: G. Elliot Smith (1923)
    smith_prose, smith_alpha, smith_sha = ensure_smith_1923()
    smith_u8 = text_to_az_u8(smith_alpha)
    print(f"[load] Toronto Carter={len(toronto_str):,}, Doran Carter={len(doran_str):,}, Smith 1923={len(smith_alpha):,} (sha={smith_sha[:16]})")

    rng = random.Random(0x4144415054323032)

    # -------------------------------------------------------------------------
    # Part 1: Historical K3-as-Running-Key Recovery Benchmark
    # -------------------------------------------------------------------------
    # 1A: Primary independent historical case (t=0) + 3 disjoint windows (t=0, 97, 194)
    #     under both KRYPTOS/vigenere/fwd (mode 0) and STD/vigenere/fwd (mode 6)
    disjoint_details: list[dict[str, Any]] = []
    for mode_idx in (0, 6):
        for t in (0, 97, 194):
            ct = make_synthetic_ct_from_key(k3_pt[t : t + N_K4], mode_idx, rng)
            r_carter = retrieve_and_eval_all_models(toronto_u8, ct, true_span=tor_span)
            r_smith = retrieve_and_eval_all_models(smith_u8, ct, true_span=None)
            disjoint_details.append({
                "t": t,
                "true_mode": mode_label(mode_idx),
                "carter_toronto_1923": r_carter,
                "hard_negative_smith_1923": r_smith,
            })

    # 1B: Descriptive sweep across all 240 overlapping K3 windows (KRYPTOS/vigenere/fwd)
    #     Strictly labeled descriptive (not independent replicates)
    print("[Part 1B] Running descriptive 240-window sweep on Carter Toronto 1923 + Smith 1923...")
    ts_1b = time.perf_counter()
    cts_240 = [make_synthetic_ct_from_key(k3_pt[t : t + N_K4], 0, rng) for t in range(len(k3_pt) - N_K4 + 1)]

    def _eval_one_k3_win(ct: str) -> tuple[dict[str, Any], dict[str, Any]]:
        rc = retrieve_and_eval_all_models(toronto_u8, ct, true_span=tor_span)
        rs = retrieve_and_eval_all_models(smith_u8, ct, true_span=None)
        return rc, rs

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        sweep_outs = list(ex.map(_eval_one_k3_win, cts_240))

    model_names = ["M1_literal", "M2_ocr_only", "M3a_bounded_editorial", "M3b_relaxed_editorial"]
    sweep_summary: dict[str, Any] = {}
    for m in model_names:
        true_retrieved = 0
        strict_win_ge10 = 0
        strict_win_any = 0
        total_wrong_carter_anchors = 0
        total_smith_anchors = 0
        max_distractor_ene = 0
        true_enes: list[int] = []
        for rc, rs in sweep_outs:
            mc, ms = rc[m], rs[m]
            if mc["true_span_anchors"] > 0:
                true_retrieved += 1
            total_wrong_carter_anchors += mc["wrong_span_anchors"]
            total_smith_anchors += ms["total_admissible_anchors"]
            dist_ene = max(mc["best_wrong_ene"], ms["best_overall_ene"])
            if dist_ene > max_distractor_ene:
                max_distractor_ene = dist_ene
            if mc["best_true_ene"] >= 0:
                true_enes.append(mc["best_true_ene"])
            if mc["best_true_ene"] > dist_ene and mc["best_true_ene"] >= 10:
                strict_win_ge10 += 1
            if mc["best_true_ene"] > dist_ene and mc["best_true_ene"] >= 1:
                strict_win_any += 1
        sweep_summary[m] = {
            "windows_total_descriptive": len(sweep_outs),
            "true_breach_retrieved_stage1": true_retrieved,
            "rate_stage1_retrieved": round(true_retrieved / len(sweep_outs), 4),
            "strict_win_over_all_distractors_ene_ge10": strict_win_ge10,
            "rate_strict_win_ge10": round(strict_win_ge10 / len(sweep_outs), 4),
            "strict_win_over_all_distractors_any_ene": strict_win_any,
            "mean_wrong_carter_anchors_per_win": round(total_wrong_carter_anchors / len(sweep_outs), 3),
            "mean_smith_anchors_per_win": round(total_smith_anchors / len(sweep_outs), 3),
            "max_distractor_ene_observed": max_distractor_ene,
            "median_true_ene_when_retrieved": sorted(true_enes)[len(true_enes) // 2] if true_enes else None,
        }
    print(f"[Part 1B] Done in {time.perf_counter() - ts_1b:.2f}s")
    for m, s in sweep_summary.items():
        print(
            f"   {m:22s}: stage1={s['rate_stage1_retrieved']*100:5.1f}% | "
            f"strict_win(ENE>=10)={s['rate_strict_win_ge10']*100:5.1f}% | "
            f"wrong_carter_anc/win={s['mean_wrong_carter_anchors_per_win']:5.2f} | "
            f"smith_anc/win={s['mean_smith_anchors_per_win']:5.2f} | "
            f"max_dist_ene={s['max_distractor_ene_observed']}/13"
        )

    # -------------------------------------------------------------------------
    # Part 2: Out-of-Sample Calibration on Held-Out Disjoint Work (Smith 1923)
    # -------------------------------------------------------------------------
    print("[Part 2] Running 50-passage out-of-sample synthetic adaptation calibration on Smith 1923 + 50 nulls...")
    ts_2 = time.perf_counter()
    # Split Smith prose into ~50 disjoint chunks
    chunk_len = len(smith_prose) // 55
    planted_cases: list[tuple[str, tuple[int, int]]] = []
    for k in range(55):
        if len(planted_cases) >= 50:
            break
        block = smith_prose[k * chunk_len : (k + 1) * chunk_len]
        # Locate block in smith_alpha
        b_alpha = re.sub(r"[^A-Za-z]+", "", block).upper()
        if len(b_alpha) < 300:
            continue
        pos_b = smith_alpha.find(b_alpha[:60])
        if pos_b < 0:
            continue
        adapted = generate_independent_adapted_passage(block, rng, p_cut=0.45, p_char_edit=0.015)
        if adapted is None:
            continue
        ct = make_synthetic_ct_from_key(adapted, k % 12, rng)
        planted_cases.append((ct, (pos_b, pos_b + len(b_alpha))))
    assert len(planted_cases) == 50, f"Only generated {len(planted_cases)} planted cases"

    # Generate 50 matched K4-shuffled null ciphertexts
    rng_null = random.Random(0x4E554C4C32303236)
    k4_buf = list(K4_CIPHERTEXT)
    null_cts_50: list[str] = []
    for _ in range(50):
        b = k4_buf.copy()
        rng_null.shuffle(b)
        null_cts_50.append("".join(b))

    def _eval_oos_pos(item: tuple[str, tuple[int, int]]) -> dict[str, Any]:
        ct, sp = item
        return retrieve_and_eval_all_models(smith_u8, ct, true_span=sp)

    def _eval_oos_null(ct: str) -> dict[str, Any]:
        return retrieve_and_eval_all_models(smith_u8, ct, true_span=None)

    with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
        oos_pos_outs = list(ex.map(_eval_oos_pos, planted_cases))
        oos_null_outs = list(ex.map(_eval_oos_null, null_cts_50))

    oos_summary: dict[str, Any] = {}
    for m in model_names:
        tpr_stage1 = sum(1 for r in oos_pos_outs if r[m]["true_span_anchors"] > 0) / 50.0
        tpr_ge10 = sum(
            1
            for r in oos_pos_outs
            if r[m]["best_true_ene"] >= 10 and r[m]["best_true_ene"] > r[m]["best_wrong_ene"]
        ) / 50.0
        fpr_any_anchor = sum(1 for r in oos_null_outs if r[m]["total_admissible_anchors"] > 0) / 50.0
        fpr_ge10 = sum(1 for r in oos_null_outs if r[m]["best_overall_ene"] >= 10) / 50.0
        null_max_ene = max(r[m]["best_overall_ene"] for r in oos_null_outs)
        null_mean_anchors = sum(r[m]["total_admissible_anchors"] for r in oos_null_outs) / 50.0
        oos_summary[m] = {
            "n_planted": 50,
            "n_nulls": 50,
            "tpr_stage1_retrieved": round(tpr_stage1, 4),
            "tpr_strict_win_ene_ge10": round(tpr_ge10, 4),
            "fpr_null_any_admissible_anchor": round(fpr_any_anchor, 4),
            "fpr_null_ene_ge10": round(fpr_ge10, 4),
            "null_mean_admissible_anchors": round(null_mean_anchors, 3),
            "null_max_ene_observed": null_max_ene,
        }
    print(f"[Part 2] Done in {time.perf_counter() - ts_2:.2f}s")
    for m, s in oos_summary.items():
        print(
            f"   OOS {m:22s}: TPR(stage1)={s['tpr_stage1_retrieved']*100:5.1f}% | "
            f"TPR(ENE>=10)={s['tpr_strict_win_ene_ge10']*100:5.1f}% | "
            f"FPR(anchor)={s['fpr_null_any_admissible_anchor']*100:5.1f}% | "
            f"FPR(ENE>=10)={s['fpr_null_ene_ge10']*100:5.1f}% | "
            f"null_anc={s['null_mean_admissible_anchors']:6.2f} | null_max_ene={s['null_max_ene_observed']}/13"
        )

    # -------------------------------------------------------------------------
    # Part 3: Decision Gate & Identifiability Cliff Quantification on Real K4
    # -------------------------------------------------------------------------
    print("[Part 3] Evaluating Decision Gate & Identifiability Cliff on Real K4 (Carter Toronto & Doran 1923)...")
    ts_3 = time.perf_counter()

    def _k4_gate_check(text_u8: np.ndarray, label: str) -> dict[str, Any]:
        res_k4 = retrieve_and_eval_all_models(text_u8, K4_CIPHERTEXT, true_span=None)
        # Also quantify the identifiability cliff at BC threshold k in {11, 10, 9, 8, 7, 6}
        # by counting total (mode, offset) anchors and best monotonic-gap ENE on K4 vs 50 nulls!
        n_win = len(text_u8) - N_K4 + 1
        reqs_k4 = precompute_mode_reqs(K4_CIPHERTEXT)
        exact_counts = {k: 0 for k in range(6, 12)}
        indel1_counts = {k: 0 for k in range(6, 12)}
        k4_bc6_anchors: list[tuple[int, int]] = []
        for m_idx, (bc_req, bc_rel, _er, _erel) in enumerate(reqs_k4):
            sc0 = np.zeros(n_win, dtype=np.uint8)
            for j in range(11):
                sc0 += (text_u8[bc_rel + j : bc_rel + j + n_win] == bc_req[j])
            sc1 = bc_1indel_scores_for_mode(text_u8, bc_req, bc_rel, n_win)
            for k in range(6, 12):
                exact_counts[k] += int(np.count_nonzero(sc0 >= k))
                indel1_counts[k] += int(np.count_nonzero(sc1 >= k))
            for o in np.flatnonzero(sc0 >= 6):
                k4_bc6_anchors.append((m_idx, int(o)))

        # Evaluate monotonic-excision ENE on K4's exact BC>=6 anchors (exploratory cliff diagnostic)
        k4_bc6_max_ene = -1
        for m_idx, off in k4_bc6_anchors:
            _, _, er, erel = reqs_k4[m_idx]
            e, _ = eval_ene_monotonic_excision(text_u8, off, er, erel, MODES_12[m_idx][2], max_excision=220)
            if e > k4_bc6_max_ene:
                k4_bc6_max_ene = e

        # Matched 50-shuffle null for the cliff diagnostic (exact BC>=6 + monotonic gap 42..262)
        def _null_bc6_cliff(ct: str) -> tuple[int, int]:
            rq = precompute_mode_reqs(ct)
            n_anc = 0
            best_e = -1
            for m_idx, (bc_req, bc_rel, er, erel) in enumerate(rq):
                sc0 = np.zeros(n_win, dtype=np.uint8)
                for j in range(11):
                    sc0 += (text_u8[bc_rel + j : bc_rel + j + n_win] == bc_req[j])
                offs = np.flatnonzero(sc0 >= 6)
                n_anc += len(offs)
                for o in offs:
                    e, _ = eval_ene_monotonic_excision(text_u8, int(o), er, erel, MODES_12[m_idx][2], max_excision=220)
                    if e > best_e:
                        best_e = e
            return n_anc, best_e

        with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
            cliff_nulls = list(ex.map(_null_bc6_cliff, null_cts_50))
        null_cliff_enes = [x[1] for x in cliff_nulls]
        p_cliff = (sum(1 for e in null_cliff_enes if e >= k4_bc6_max_ene) + 1) / (len(null_cliff_enes) + 1)

        return {
            "label": label,
            "frozen_models_on_k4": res_k4,
            "k4_exact_bc_ge_k_counts": exact_counts,
            "k4_1indel_bc_ge_k_counts": indel1_counts,
            "cliff_diagnostic_bc_ge_6_gap_42_262": {
                "k4_anchors": len(k4_bc6_anchors),
                "k4_max_ene_gap220": k4_bc6_max_ene,
                "null50_mean_anchors": round(float(np.mean([x[0] for x in cliff_nulls])), 2),
                "null50_max_ene_mean": round(float(np.mean([x for x in null_cliff_enes if x >= 0])), 2),
                "null50_max_ene_max": max(null_cliff_enes),
                "p_emp_bc6_gap220": round(p_cliff, 5),
            },
        }

    gate_toronto = _k4_gate_check(toronto_u8, "Carter Vol. I 1923 (Cassell Toronto XML)")
    gate_doran = _k4_gate_check(doran_u8, "Carter Vol. I 1923 (Doran MIT XML)")
    print(f"[Part 3] Done in {time.perf_counter() - ts_3:.2f}s")
    for g in (gate_toronto, gate_doran):
        print(
            f"   {g['label']}: M3a_anchors={g['frozen_models_on_k4']['M3a_bounded_editorial']['total_admissible_anchors']}, "
            f"M3b_anchors={g['frozen_models_on_k4']['M3b_relaxed_editorial']['total_admissible_anchors']}, "
            f"exact_ge7={g['k4_exact_bc_ge_k_counts'][7]}, 1indel_ge7={g['k4_1indel_bc_ge_k_counts'][7]}, "
            f"cliff_bc6_gap220={g['cliff_diagnostic_bc_ge_6_gap_42_262']}"
        )

    out = {
        "protocol_ref": "experiments/running_key_followup/adaptation/PROTOCOL.md",
        "max_threads": MAX_THREADS,
        "smith_1923_control": {
            "url": PG_SMITH_URL,
            "alpha_chars": len(smith_alpha),
            "sha256": smith_sha,
        },
        "part1_k3_historical_disjoint_cases": disjoint_details,
        "part1_k3_descriptive_240_windows": sweep_summary,
        "part2_out_of_sample_smith_1923_calibration": oos_summary,
        "part3_k4_decision_gate_and_cliff": {
            "carter_toronto_1923": gate_toronto,
            "carter_doran_1923": gate_doran,
        },
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_JSON} in {out['total_wall_sec']}s")


if __name__ == "__main__":
    main()
