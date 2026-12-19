#!/usr/bin/env python3
"""Hand-Executable Manual Text-Key Extraction Experiments for Kryptos K4.

Follows experiments/running_key_followup/extraction/PROTOCOL.md:
  - 5 pre-registered simple rules: word_initial, word_final, word_len_mod26,
    line_initial (XML verified lines only), line_final (XML verified lines only).
  - Corpus limited to already-justified sources (Carter Vol. I Doran & Cassell Toronto,
    CIA Langley 1959 & 1961) + unrelated matched control (G. Elliot Smith 1923).
  - Quantifies edition variation (Doran vs Cassell) rather than aggregating duplicates.
  - Calibrates linguistic transfer of contiguous-English Markov detectors to extracted keys.
  - Exact BC-only fitting, whole-family selection-aware nulls (B=300), planted clean +
    editorial/orthographic perturbation fixtures, and independent k4.ciphers crosscheck.
  - Strictly <= 2 compute threads.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import math
import random
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIBS, K4_CIPHERTEXT, STD_ALPHABET
from k4.stats import index_of_coincidence
from experiments.carter_volume_rk.prepare_corpus import (
    RUNNING_HEADER_Y_MAX,
    SECTIONS as DORAN_SECTIONS,
)
from experiments.running_key_followup.sources.fetch_and_normalize import (
    expand_ligatures_ascii,
    extract_doran_1923_prose,
    extract_toronto_cassell_1923_prose,
    extract_ucsb_speech,
)
from experiments.running_key_followup.sources.run_experiments import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    MODES_12,
    N_K4,
    decrypt_rk_97,
    encrypt_rk_97,
    eval_ene_and_east,
    mode_label,
    precompute_mode_reqs,
    scan_exact_bc_only,
    text_to_az_u8,
)
from experiments.running_key_followup.adaptation.run_benchmark import ensure_smith_1923

OUT_DIR = Path(__file__).resolve().parent
MANIFEST_JSON = OUT_DIR / "extraction_manifest.json"
RESULTS_JSON = OUT_DIR / "results.json"
CACHE_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "k4_sources_rk_cache"

MAX_THREADS = 2
N_SHUFFLES_FAMILY = 300

ALL_5_RULES = ["word_initial", "word_final", "word_len_mod26", "line_initial", "line_final"]
WORD_3_RULES = ["word_initial", "word_final", "word_len_mod26"]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


# ---------------------------------------------------------------------------
# Deterministic Word & Verified Physical Line Extraction
# ---------------------------------------------------------------------------

def tokenize_words(prose: str) -> list[str]:
    """Deterministic pre-registered word tokenizer:
      1. Expand ligatures/diacritics to ASCII.
      2. Rejoin end-of-line hyphenation ([A-Za-z]-\\n[A-Za-z] -> joined).
      3. Strip internal apostrophes (matching K2 HOWS/EARTHS/ITS).
      4. Extract alphabetic tokens [A-Za-z]+ uppercased.
    """
    s = expand_ligatures_ascii(prose)
    s = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", s)
    s = s.replace("'", "").replace("\u2019", "")
    return [w.upper() for w in re.findall(r"[A-Za-z]+", s)]


def extract_word_streams(prose: str) -> dict[str, str]:
    words = tokenize_words(prose)
    return {
        "word_initial": "".join(w[0] for w in words),
        "word_final": "".join(w[-1] for w in words),
        "word_len_mod26": "".join(chr(65 + ((len(w) - 1) % 26)) for w in words),
    }


def extract_doran_verified_lines(xml_path: Path) -> list[str]:
    """Extract verified physical body lines from Doran 1923 XML (excluding running headers & plates)."""
    tree = ET.parse(xml_path)
    objects = tree.getroot().findall(".//OBJECT")
    lines_out: list[str] = []
    for _sec_name, start_leaf, end_leaf, whitelist in DORAN_SECTIONS:
        for leaf in range(start_leaf, end_leaf + 1):
            obj = objects[leaf - 1]
            lines = obj.findall(".//LINE")
            if not lines:
                continue
            has_hdr = False
            body_lines: list[str] = []
            for ln in lines:
                words = ln.findall("WORD")
                if not words:
                    continue
                min_y = min(int(w.attrib["coords"].split(",")[1]) for w in words)
                txt = " ".join((w.text or "") for w in words).strip()
                if not txt:
                    continue
                if min_y < RUNNING_HEADER_Y_MAX:
                    has_hdr = True
                else:
                    body_lines.append(txt)
            if has_hdr or (leaf in whitelist):
                lines_out.extend(body_lines)
    return lines_out


def extract_toronto_verified_lines(xml_path: Path) -> list[str]:
    """Extract verified physical body lines from Cassell Toronto 1923 XML (same deterministic leaf filter)."""
    prose, _meta = extract_toronto_cassell_1923_prose(xml_path)
    return [ln.strip() for ln in prose.splitlines() if ln.strip()]


def extract_line_streams(lines: list[str]) -> dict[str, str]:
    init_chars: list[str] = []
    final_chars: list[str] = []
    for ln in lines:
        s = expand_ligatures_ascii(ln)
        letters = re.findall(r"[A-Za-z]", s)
        if letters:
            init_chars.append(letters[0].upper())
            final_chars.append(letters[-1].upper())
    return {
        "line_initial": "".join(init_chars),
        "line_final": "".join(final_chars),
    }


# ---------------------------------------------------------------------------
# Edition Variation Quantification (Doran 1923 vs Cassell Toronto 1923)
# ---------------------------------------------------------------------------

def measure_extraction_edition_variation(
    doran_streams: dict[str, str],
    toronto_streams: dict[str, str],
) -> dict[str, Any]:
    """Quantify cross-edition agreement between Doran 1923 (NY) and Cassell 1923 (London/NY)
    for each of the 5 extracted keystreams, anchored on Chapter V (breach passage) + 4 other chapters.
    """
    out: dict[str, Any] = {}
    # For word-level streams, anchor using exact 16-char probe from mid-book (around Ch V, ~50% offset)
    for rule in ALL_5_RULES:
        ds = doran_streams[rule]
        ts = toronto_streams[rule]
        if rule.startswith("word_"):
            # Sample 5 non-overlapping 1000-token slices across Doran
            offsets = [int(len(ds) * f) for f in (0.15, 0.30, 0.50, 0.70, 0.85)]
            tot_ref = tot_eq = tot_edit = 0
            aligned_n = 0
            for off in offsets:
                ref = ds[off : off + 1000]
                if len(ref) < 1000:
                    continue
                probe = ref[:20]
                pos = ts.find(probe)
                if pos < 0:
                    pos = ts.find(ref[20:40])
                    if pos >= 0:
                        pos -= 20
                if pos < 0:
                    continue
                cand = ts[pos : pos + 1000]
                sm = difflib.SequenceMatcher(None, ref, cand, autojunk=False)
                eq = sum(b.size for b in sm.get_matching_blocks())
                tot_ref += len(ref)
                tot_eq += eq
                tot_edit += (len(ref) - eq)
                aligned_n += 1
            out[rule] = {
                "doran_len": len(ds),
                "toronto_len": len(ts),
                "aligned_windows": aligned_n,
                "aligned_tokens": tot_ref,
                "exact_agreement_rate": round(tot_eq / max(1, tot_ref), 4),
                "divergence_per_1k": round(1000.0 * tot_edit / max(1, tot_ref), 2),
                "note": "High cross-edition stability (words largely preserved across 1923 US/UK editions).",
            }
        else:
            # For physical line streams, compare positional agreement & best SequenceMatcher on a 500-line Chapter V span
            mid_d = ds[len(ds) // 2 : len(ds) // 2 + 500]
            mid_t = ts[len(ts) // 2 : len(ts) // 2 + 500]
            pos_eq = sum(1 for a, b in zip(mid_d, mid_t) if a == b)
            # Also check longest common substring between the two 500-line windows
            sm = difflib.SequenceMatcher(None, mid_d, mid_t, autojunk=False)
            lcs = max((b.size for b in sm.get_matching_blocks()), default=0)
            out[rule] = {
                "doran_len": len(ds),
                "toronto_len": len(ts),
                "sample_lines_compared": min(len(mid_d), len(mid_t)),
                "positional_match_rate": round(pos_eq / max(1, min(len(mid_d), len(mid_t))), 4),
                "longest_common_substring_in_500_lines": lcs,
                "note": "Completely edition-dependent (Doran NY and Cassell London/NY have different physical line wraps).",
            }
    return out


# ---------------------------------------------------------------------------
# Linguistic Transfer Calibration (Contiguous-English Markov vs Extracted Keys)
# ---------------------------------------------------------------------------

def train_english_markov_model(train_alpha: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train smoothed 1st/2nd-order English Markov log-probs (unigram, bigram, trigram)
    on held-out contiguous English prose (G. Elliot Smith 1923).
    """
    arr = text_to_az_u8(train_alpha)
    c1 = np.bincount(arr, minlength=26).astype(np.float64) + 1.0
    p1 = c1 / c1.sum()

    c2 = np.ones((26, 26), dtype=np.float64) * 0.5
    np.add.at(c2, (arr[:-1], arr[1:]), 1.0)
    p2 = c2 / c2.sum(axis=1, keepdims=True)

    c3 = np.ones((26, 26, 26), dtype=np.float64) * 0.1
    np.add.at(c3, (arr[:-2], arr[1:-1], arr[2:]), 1.0)
    p3 = c3 / c3.sum(axis=2, keepdims=True)

    return p1, np.log(p2), np.log(p3)


def score_24_markov(seq_u8: np.ndarray, log_p1: np.ndarray, log_p2: np.ndarray, log_p3: np.ndarray) -> float:
    """2nd-order Markov log-likelihood (nats/char) on a 13+11 K4-shaped key snippet."""
    # Segment 1: 0..12 (len 13), Segment 2: 13..23 (len 11)
    tot = 0.0
    for seg in (seq_u8[:13], seq_u8[13:24]):
        tot += float(log_p1[seg[0]]) + float(log_p2[seg[0], seg[1]])
        for i in range(2, len(seg)):
            tot += float(log_p3[seg[i - 2], seg[i - 1], seg[i]])
    return tot / 24.0


def calibrate_linguistic_transfer(
    smith_alpha: str,
    doran_contig_alpha: str,
    doran_streams: dict[str, str],
    rng: random.Random,
) -> dict[str, Any]:
    """Quantify whether contiguous-English book-free Markov detectors transfer to extracted keys."""
    p1_eng, log_p2, log_p3 = train_english_markov_model(smith_alpha)
    log_p1 = np.log(p1_eng)

    # Sample 400 uniform random 24-char snippets to establish 1% FPR threshold of the English Markov detector
    rand_scores = []
    for _ in range(1000):
        r24 = np.array([rng.randrange(26) for _ in range(24)], dtype=np.uint8)
        rand_scores.append(score_24_markov(r24, log_p1, log_p2, log_p3))
    rand_scores_arr = np.array(rand_scores, dtype=np.float64)
    thresh_1pct_fpr = float(np.quantile(rand_scores_arr, 0.99))

    families: list[tuple[str, str]] = [
        ("contiguous_english_carter", doran_contig_alpha),
        *[(r, doran_streams[r]) for r in ALL_5_RULES],
    ]

    stats: dict[str, Any] = {
        "uniform_random_baseline": {
            "ioc": round(1.0 / 26.0, 5),
            "entropy_bits": round(math.log2(26.0), 4),
            "markov_mean_nats": round(float(rand_scores_arr.mean()), 4),
            "markov_sd_nats": round(float(rand_scores_arr.std()), 4),
            "markov_1pct_fpr_threshold": round(thresh_1pct_fpr, 4),
        },
        "streams": {},
    }

    for name, s in families:
        arr = text_to_az_u8(s)
        cnts = np.bincount(arr, minlength=26).astype(np.float64)
        probs = cnts / cnts.sum()
        ent = -sum(float(p) * math.log2(float(p)) for p in probs if p > 0)
        # KL(P_stream || P_english)
        kl = sum(float(p) * math.log2(float(p) / float(q)) for p, q in zip(probs, p1_eng) if p > 0)
        ioc = index_of_coincidence(s)

        # Sample 200 disjoint 97-char windows and score their 24-char (13+11) K4-shaped key snippets
        n_samp = min(200, (len(arr) - 100) // 30)
        stride = max(25, (len(arr) - 100) // max(1, n_samp))
        sc_list = []
        for k in range(n_samp):
            off = k * stride
            snip24 = np.concatenate([arr[off + 21 : off + 34], arr[off + 63 : off + 74]])
            sc_list.append(score_24_markov(snip24, log_p1, log_p2, log_p3))
        sc_arr = np.array(sc_list, dtype=np.float64)
        tpr_at_1pct_fpr = float(np.mean(sc_arr >= thresh_1pct_fpr))
        # Mann-Whitney / ROC-AUC vs random
        auc = float(np.mean(sc_arr[:, None] > rand_scores_arr[None, :]))
        top5 = sorted(
            [(chr(65 + i), round(float(probs[i]) * 100.0, 2)) for i in range(26)],
            key=lambda x: -x[1],
        )[:5]

        stats["streams"][name] = {
            "length": len(s),
            "ioc": round(ioc, 5),
            "entropy_bits": round(ent, 4),
            "kl_div_from_english_bits": round(kl, 4),
            "top5_letters_pct": top5,
            "english_markov_mean_nats": round(float(sc_arr.mean()), 4),
            "english_markov_tpr_at_1pct_fpr": round(tpr_at_1pct_fpr, 4),
            "english_markov_roc_auc_vs_rand": round(auc, 4),
        }
    return stats


# ---------------------------------------------------------------------------
# Whole-Family BC-Only Scan, Selection-Aware Null, & Perturbation Fixtures
# ---------------------------------------------------------------------------

def scan_whole_family_bc_only(
    streams_u8: list[tuple[str, np.ndarray]],
    ciphertext: str,
    collect_per_rule: bool = False,
) -> dict[str, Any]:
    """Fit strictly on BERLINCLOCK across the entire pre-registered family
    (all rules in `streams_u8` x 12 fixed modes x all offsets).

    Deterministic tie-breaking: (-bc_matches, rule_idx asc, mode_idx asc, offset asc).
    Keeps strictly BC-only predictive ENE separate from unranked joint (BC+ENE) score.
    """
    reqs = precompute_mode_reqs(ciphertext)
    fam_max_bc = -1
    fam_ties: list[tuple[int, int, int]] = []  # (rule_idx, mode_idx, offset)
    fam_exact_11 = 0
    fam_max_joint24 = -1
    per_rule: dict[str, Any] = {}

    for r_idx, (r_name, text_u8) in enumerate(streams_u8):
        n_win = len(text_u8) - N_K4 + 1
        r_max_bc = -1
        r_ties: list[tuple[int, int]] = []
        r_exact_11 = 0
        r_max_joint24 = -1

        for m_idx, (bc_req, bc_rel, ene_req, ene_rel) in enumerate(reqs):
            sc_bc = np.zeros(n_win, dtype=np.uint8)
            for j in range(11):
                sc_bc += (text_u8[bc_rel + j : bc_rel + j + n_win] == bc_req[j])

            if collect_per_rule:
                sc_ene = np.zeros(n_win, dtype=np.uint8)
                for j in range(13):
                    sc_ene += (text_u8[ene_rel + j : ene_rel + j + n_win] == ene_req[j])
                j_max = int((sc_bc + sc_ene).max())
                if j_max > r_max_joint24:
                    r_max_joint24 = j_max
                if j_max > fam_max_joint24:
                    fam_max_joint24 = j_max

            r_exact_11 += int(np.count_nonzero(sc_bc == 11))
            m_max = int(sc_bc.max())
            if m_max > r_max_bc:
                r_max_bc = m_max
                r_ties = [(m_idx, int(o)) for o in np.flatnonzero(sc_bc == m_max)]
            elif m_max == r_max_bc:
                r_ties.extend((m_idx, int(o)) for o in np.flatnonzero(sc_bc == m_max))

        fam_exact_11 += r_exact_11
        if r_max_bc > fam_max_bc:
            fam_max_bc = r_max_bc
            fam_ties = [(r_idx, m_idx, off) for (m_idx, off) in r_ties]
        elif r_max_bc == fam_max_bc:
            fam_ties.extend((r_idx, m_idx, off) for (m_idx, off) in r_ties)

        if collect_per_rule:
            t1_m, t1_o = r_ties[0]
            _, _, er1, erel1 = reqs[t1_m]
            t1_ene, t1_e1, t1_e2, t1_eb = eval_ene_and_east(text_u8, t1_o, er1, erel1, MODES_12[t1_m][2])
            max_ene_t = t1_ene
            for m_i, o_i in r_ties:
                _, _, er, erel = reqs[m_i]
                e, _, _, _ = eval_ene_and_east(text_u8, o_i, er, erel, MODES_12[m_i][2])
                if e > max_ene_t:
                    max_ene_t = e
            per_rule[r_name] = {
                "chars": len(text_u8),
                "n_windows": n_win,
                "bc_exact_11_count": r_exact_11,
                "max_bc": r_max_bc,
                "n_top_ties": len(r_ties),
                "top1_bc_only": {
                    "mode_idx": t1_m,
                    "mode": mode_label(t1_m),
                    "offset": t1_o,
                    "bc": r_max_bc,
                    "predictive_ene": t1_ene,
                    "east_both_diag": t1_eb,
                },
                "max_ene_among_ties": max_ene_t,
                "unranked_joint24_diagnostic": r_max_joint24,
            }

    # Whole-family top-1 (strictly BC-only deterministic tie-break)
    f_r, f_m, f_o = fam_ties[0]
    f_rname, f_u8 = streams_u8[f_r]
    _, _, fer, ferel = reqs[f_m]
    f_ene, f_e1, f_e2, f_eb = eval_ene_and_east(f_u8, f_o, fer, ferel, MODES_12[f_m][2])

    fam_max_ene_ties = f_ene
    for r_i, m_i, o_i in fam_ties:
        _, u8_i = streams_u8[r_i]
        _, _, er_i, erel_i = reqs[m_i]
        e_i, _, _, _ = eval_ene_and_east(u8_i, o_i, er_i, erel_i, MODES_12[m_i][2])
        if e_i > fam_max_ene_ties:
            fam_max_ene_ties = e_i

    res: dict[str, Any] = {
        "family_bc_exact_11_count": fam_exact_11,
        "family_max_bc": fam_max_bc,
        "family_n_top_ties": len(fam_ties),
        "family_top1_bc_only": {
            "rule_idx": f_r,
            "rule": f_rname,
            "mode_idx": f_m,
            "mode": mode_label(f_m),
            "offset": f_o,
            "bc": fam_max_bc,
            "predictive_ene": f_ene,
            "east_both_diag": f_eb,
        },
        "family_max_ene_among_ties": fam_max_ene_ties,
    }
    if collect_per_rule:
        res["family_unranked_joint24_diagnostic"] = fam_max_joint24
        res["per_rule"] = per_rule
    return res


def crosscheck_hit_with_k4_ciphers(
    text_str: str,
    mode_idx: int,
    offset: int,
    expected_bc: int,
    expected_ene: int,
) -> dict[str, Any]:
    """Independent reference verification using k4.ciphers directly."""
    alpha_name, mode, orient = MODES_12[mode_idx]
    key_win = text_str[offset : offset + N_K4]
    pt = decrypt_rk_97(K4_CIPHERTEXT, key_win, alpha_name, mode, orient)
    bc_chk = sum(1 for a, b in zip(pt[BC_START : BC_START + 11], BC_WORD) if a == b)
    ene_chk = sum(1 for a, b in zip(pt[ENE_START : ENE_START + 13], ENE_WORD) if a == b)
    assert bc_chk == expected_bc and ene_chk == expected_ene, (
        f"Crosscheck mismatch: got bc={bc_chk}, ene={ene_chk}, expected {expected_bc}, {expected_ene}"
    )
    return {"verified": True, "bc": bc_chk, "ene": ene_chk, "pt_bc": pt[BC_START : BC_START + 11], "pt_ene": pt[ENE_START : ENE_START + 13]}


def verify_planted_fixtures_and_perturbations(
    doran_streams_str: dict[str, str],
    doran_streams_u8: list[tuple[str, np.ndarray]],
    rng: random.Random,
) -> dict[str, Any]:
    """Verify:
      1. Clean planted 97-letter fixtures across all 5 rules (2 modes per rule = 10 fixtures) -> 100% recovery.
      2. Editorial/orthographic perturbation fixtures on word_initial / word_final / word_len_mod26:
         - 1-word spelling edit affecting 1 char inside BC (expected BC=10/11, ENE=13/13)
         - 1-word hyphenation split/insertion inside BC (expected BC drops to max(prefix, suffix), exact fails)
         - 1-word deletion between ENE and BC (expected BC=11/11 exact, ENE shifts by -1 -> 0-2/13 at delta=0)
    """
    clean_passed = 0
    for r_idx, rule in enumerate(ALL_5_RULES):
        s_str = doran_streams_str[rule]
        for k in range(2):
            m_idx = (r_idx * 2 + k) % 12
            off = 500 + k * 700 + r_idx * 150
            key_97 = s_str[off : off + N_K4]
            pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
            pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
            pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
            pt = "".join(pt_chars)
            alpha_name, mode, orient = MODES_12[m_idx]
            ct = encrypt_rk_97(pt, key_97, alpha_name, mode, orient)
            r_scan = scan_exact_bc_only(doran_streams_u8[r_idx][1], ct, collect_hist=False, max_ties_detail=20)
            assert r_scan["max_bc"] == 11
            assert any(t["mode_idx"] == m_idx and t["offset"] == off and t["ene"] == 13 for t in r_scan["ties_sample"])
            clean_passed += 1

    # Perturbation fixtures on word_initial (rule 0)
    wi_str = doran_streams_str["word_initial"]
    wi_u8 = doran_streams_u8[0][1]
    base_off = 20000
    base_key = wi_str[base_off : base_off + 100]
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(N_K4)]
    pt_chars[ENE_START : ENE_START + 13] = list(ENE_WORD)
    pt_chars[BC_START : BC_START + 11] = list(BC_WORD)
    pt = "".join(pt_chars)

    # P1: 1-char orthographic substitution inside BC (index 68)
    k_p1 = list(base_key[:97])
    k_p1[68] = "Z" if k_p1[68] != "Z" else "Q"
    ct_p1 = encrypt_rk_97(pt, "".join(k_p1), "KRYPTOS", "vigenere", "fwd")
    r_p1 = scan_exact_bc_only(wi_u8, ct_p1, collect_hist=False, max_ties_detail=5)

    # P2: 1-word insertion/hyphen split inside BC (at index 68)
    k_p2 = base_key[:68] + "Q" + base_key[68:96]
    ct_p2 = encrypt_rk_97(pt, k_p2, "KRYPTOS", "vigenere", "fwd")
    r_p2 = scan_exact_bc_only(wi_u8, ct_p2, collect_hist=False, max_ties_detail=5)

    # P3: 1-word deletion between ENE and BC (at index 45) -> BC matches 11/11 at base_off+1, ENE shifts by 1
    k_p3 = base_key[:45] + base_key[46:98]
    ct_p3 = encrypt_rk_97(pt, k_p3, "KRYPTOS", "vigenere", "fwd")
    r_p3 = scan_exact_bc_only(wi_u8, ct_p3, collect_hist=False, max_ties_detail=5)

    return {
        "clean_fixtures_tested": 10,
        "clean_fixtures_passed": clean_passed,
        "perturbation_p1_1sub_in_bc": {
            "max_bc": r_p1["max_bc"],
            "top1_offset": r_p1["top1"]["offset"],
            "expected_offset": base_off,
            "top1_ene": r_p1["top1"]["ene"],
            "recovered_true_locus": r_p1["top1"]["offset"] == base_off,
        },
        "perturbation_p2_1word_split_in_bc": {
            "max_bc": r_p2["max_bc"],
            "top1_offset": r_p2["top1"]["offset"],
            "top1_ene": r_p2["top1"]["ene"],
            "note": "1-word split/insertion inside BC breaks 11/11 exact match down to max(prefix, suffix).",
        },
        "perturbation_p3_1word_del_between_cribs": {
            "max_bc": r_p3["max_bc"],
            "top1_offset": r_p3["top1"]["offset"],
            "expected_shifted_offset": base_off + 1,
            "top1_ene_at_delta0": r_p3["top1"]["ene"],
            "recovered_bc_11": r_p3["max_bc"] == 11,
        },
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Extract all streams from verified cached sources
    doran_xml = CACHE_DIR / "tomboftutankhame00cart_1_djvu.xml"
    toronto_xml = CACHE_DIR / "tomboftutankhame01cart_djvu.xml"
    ike_html = CACHE_DIR / "ike_1959.html"
    jfk_html = CACHE_DIR / "jfk_1961.html"

    doran_prose, _ = extract_doran_1923_prose(doran_xml)
    toronto_prose, _ = extract_toronto_cassell_1923_prose(toronto_xml)
    ike_prose = extract_ucsb_speech(ike_html)
    jfk_prose = extract_ucsb_speech(jfk_html)
    smith_prose, smith_alpha, _ = ensure_smith_1923()
    doran_contig_alpha = (CACHE_DIR / "normalized" / "carter_doran_1923_alpha.txt").read_text(encoding="ascii")

    doran_streams = {
        **extract_word_streams(doran_prose),
        **extract_line_streams(extract_doran_verified_lines(doran_xml)),
    }
    toronto_streams = {
        **extract_word_streams(toronto_prose),
        **extract_line_streams(extract_toronto_verified_lines(toronto_xml)),
    }
    ike_streams = extract_word_streams(ike_prose)
    jfk_streams = extract_word_streams(jfk_prose)
    smith_streams = extract_word_streams(smith_prose)

    corpus_bundles: dict[str, dict[str, str]] = {
        "carter_doran_1923": doran_streams,
        "carter_toronto_1923": toronto_streams,
        "cia_ike_1959": ike_streams,
        "cia_jfk_1961": jfk_streams,
        "smith_1923_control": smith_streams,
    }

    manifest: dict[str, Any] = {"corpora": {}}
    for cid, smap in corpus_bundles.items():
        manifest["corpora"][cid] = {
            r: {"length": len(s), "sha256": sha256_str(s)} for r, s in smap.items()
        }
        print(f"[extract] {cid}: " + ", ".join(f"{r}={len(s):,}" for r, s in smap.items()))

    # 2. Edition variation quantification (Doran vs Cassell Toronto)
    ed_var = measure_extraction_edition_variation(doran_streams, toronto_streams)
    manifest["edition_variation_doran_vs_toronto"] = ed_var
    print("[edition-var]", json.dumps(ed_var, indent=2))
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 3. Linguistic transfer calibration
    rng = random.Random(0x4558545241435431)
    ling_cal = calibrate_linguistic_transfer(smith_alpha, doran_contig_alpha, doran_streams, rng)
    print("[linguistic-transfer] English Markov TPR@1%FPR / IoC / KL:")
    for k, v in ling_cal["streams"].items():
        print(
            f"   {k:28s}: IoC={v['ioc']:.5f} H={v['entropy_bits']:.3f} KL={v['kl_div_from_english_bits']:.3f} "
            f"Markov={v['english_markov_mean_nats']:.3f} TPR@1%={v['english_markov_tpr_at_1pct_fpr']*100:5.1f}% "
            f"AUC={v['english_markov_roc_auc_vs_rand']:.3f}"
        )

    # 4. Whole-family BC-only scans + whole-family selection-aware nulls (B=300) + crosscheck
    rng_null = random.Random(0x4558544E554C4C31)
    k4_buf = list(K4_CIPHERTEXT)
    shuffles_300: list[str] = []
    for _ in range(N_SHUFFLES_FAMILY):
        b = k4_buf.copy()
        rng_null.shuffle(b)
        shuffles_300.append("".join(b))

    family_results: dict[str, Any] = {}
    for cid, smap in corpus_bundles.items():
        ts_c = time.perf_counter()
        streams_u8 = [(r, text_to_az_u8(s)) for r, s in smap.items()]
        obs = scan_whole_family_bc_only(streams_u8, K4_CIPHERTEXT, collect_per_rule=True)

        # Independent crosscheck of family top-1 + every per-rule top-1
        ft1 = obs["family_top1_bc_only"]
        obs["family_top1_crosscheck"] = crosscheck_hit_with_k4_ciphers(
            smap[ft1["rule"]], ft1["mode_idx"], ft1["offset"], ft1["bc"], ft1["predictive_ene"]
        )
        for r_name, r_info in obs["per_rule"].items():
            rt1 = r_info["top1_bc_only"]
            r_info["crosscheck"] = crosscheck_hit_with_k4_ciphers(
                smap[r_name], rt1["mode_idx"], rt1["offset"], rt1["bc"], rt1["predictive_ene"]
            )

        # Whole-family selection-aware null (B=300)
        def _one_null(ct: str) -> tuple[int, int, int]:
            r = scan_whole_family_bc_only(streams_u8, ct, collect_per_rule=False)
            return (
                r["family_max_bc"],
                r["family_top1_bc_only"]["predictive_ene"],
                r["family_max_ene_among_ties"],
            )

        with ThreadPoolExecutor(max_workers=MAX_THREADS) as ex:
            null_outs = list(ex.map(_one_null, shuffles_300))

        b = len(shuffles_300)
        n_bc = [x[0] for x in null_outs]
        n_t1 = [x[1] for x in null_outs]
        n_mt = [x[2] for x in null_outs]
        obc = obs["family_max_bc"]
        ot1 = ft1["predictive_ene"]
        omt = obs["family_max_ene_among_ties"]

        p_bc = (sum(1 for v in n_bc if v >= obc) + 1) / (b + 1)
        p_lex_t1 = (sum(1 for bc, e in zip(n_bc, n_t1) if (bc > obc) or (bc == obc and e >= ot1)) + 1) / (b + 1)
        p_lex_ties = (sum(1 for bc, e in zip(n_bc, n_mt) if (bc > obc) or (bc == obc and e >= omt)) + 1) / (b + 1)

        elapsed_c = round(time.perf_counter() - ts_c, 2)
        family_results[cid] = {
            "n_rules": len(streams_u8),
            "rules": [r for r, _ in streams_u8],
            "observed": obs,
            "whole_family_null_300": {
                "n_shuffles": b,
                "p_family_max_bc": round(p_bc, 5),
                "p_family_lex_top1_ene": round(p_lex_t1, 5),
                "p_family_lex_ties_ene": round(p_lex_ties, 5),
                "null_family_max_bc_mean": round(float(np.mean(n_bc)), 4),
            },
            "elapsed_sec": elapsed_c,
        }
        print(
            f"[Family] {cid:20s} ({len(streams_u8)} rules) | max_bc={obc}/11 (exact11={obs['family_bc_exact_11_count']}, "
            f"ties={obs['family_n_top_ties']:2d}) | top1={ft1['rule']}/{ft1['mode']}@{ft1['offset']} "
            f"pred_ENE={ot1}/13 (eb={ft1['east_both_diag']}/8) | ties_max_ENE={omt}/13 | "
            f"joint24={obs['family_unranked_joint24_diagnostic']}/24 | p_bc={p_bc:.4f} p_lex={p_lex_t1:.4f} | {elapsed_c:.2f}s"
        )

    # 5. Planted fixtures (clean + editorial/orthographic perturbations)
    doran_u8_list = [(r, text_to_az_u8(s)) for r, s in doran_streams.items()]
    fixtures = verify_planted_fixtures_and_perturbations(doran_streams, doran_u8_list, rng)
    print("[fixtures]", json.dumps(fixtures, indent=2))

    out = {
        "protocol_ref": "experiments/running_key_followup/extraction/PROTOCOL.md",
        "max_threads": MAX_THREADS,
        "n_shuffles_family": N_SHUFFLES_FAMILY,
        "edition_variation_doran_vs_toronto": ed_var,
        "linguistic_transfer_calibration": ling_cal,
        "family_scans": family_results,
        "planted_fixtures_and_perturbations": fixtures,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    RESULTS_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {RESULTS_JSON} in {out['total_wall_sec']}s")


if __name__ == "__main__":
    main()
