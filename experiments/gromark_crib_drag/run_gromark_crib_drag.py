#!/usr/bin/env python3
"""Free-Two-Alphabet Classic Gromark Crib-Dragging & Distant Algebraic Propagation.

Zero alphabet hill-climbing! Uses exact bipartite constraint-graph closure:
  c(C_i) - p(P_i) == k_i (mod 26)
to measure whether dragging an unseen word/phrase W at a non-crib-adjacent position
logically forces distant unknown characters outside (ENE U BC U W), scoring ONLY
newly forced distant characters/bigrams with a held-out English model.

Evaluates:
  1. Baseline 24-crib closure across all 39 surviving K4 B10L5 primers (how many distant
     characters are already forced by ENE+BC alone?).
  2. 12 independent planted synthetic passages (free random p, c in S_26) — measuring
     exact blind localization (Top-1 / Top-5) and distant-score AUROC vs null.
  3. 20 matched K4 composition shuffles WITH RE-FILTERED surviving B10L5 primers!
  4. Pair-anchor extension (chaining a 2nd reinforcing fragment strictly outside closures).
  5. Gated K4 evaluation (omitting real-K4 plaintext claims if blind predictive power fails).

Strictly <= 2 compute threads. Writes gromark_crib_drag_results.json.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import hashlib
import json
import math
import random
import re
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT as K4_CT, STD_ALPHABET
from experiments.gromark_structured_recovery.run_gromark_structured import (
    ALL_24_CRIBS,
    BC_START,
    BC_WORD,
    CORPUS_CACHE_DIR,
    ENE_START,
    ENE_WORD,
    enumerate_surviving_primers,
    expand_gromark,
    train_local_trigram,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "gromark_crib_drag_results.json"

CRIB_POS_SET = frozenset(pos for pos, _ in ALL_24_CRIBS)

# Frozen modest word/phrase list (24 Tier-1 prose/K1-K3 words + 16 Tier-2 high-freq 3..5-grams)
TIER1_WORDS = [
    "BETWEEN", "SHADOW", "LIGHT", "SLOWLY", "INVISIBLE", "BURIED", "UNDERGROUND",
    "PASSAGE", "CHAMBER", "DOORWAY", "THROUGH", "NOTHING", "SOMETHING", "ANYTHING",
    "BECAUSE", "HOWEVER", "WITHOUT", "ANOTHER", "BEFORE", "AROUND", "AGAINST",
    "PRESENT", "MESSAGE", "SECRET",
]
TIER2_NGRAMS = [
    "THE", "AND", "ING", "TION", "THAT", "WITH", "FROM", "THIS",
    "HAVE", "WERE", "THEY", "WHICH", "THERE", "THEIR", "ABOUT", "WOULD",
]
ALL_DRAG_WORDS = TIER1_WORDS + TIER2_NGRAMS


# ---------------------------------------------------------------------------
# 1. Exact Bipartite Closure & Distant Logical Forcing Engine
# ---------------------------------------------------------------------------

def bipartite_closure(
    ct_u8: list[int],
    k_vec: list[int],
    cribs: list[tuple[int, int]],
) -> tuple[bool, dict[int, int], int, int]:
    """Build exact bipartite constraint graph c(C_i) - p(P_i) == k_i (mod 26).

    Nodes: 0..25 = P_nodes (plaintext letters), 26..51 = C_nodes (ciphertext letters).
    Returns:
      (consistent, forced_pt_by_pos, n_components_active, giant_comp_p_size)
    Note: checks exact cycle consistency AND distinctness of P-ranks and C-ranks
    within every connected component (necessary; and for a single giant component,
    100% sufficient!).
    """
    adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    active_nodes: set[int] = set()
    for pos, pv in cribs:
        cv = ct_u8[pos]
        u = pv
        v = 26 + cv
        w = k_vec[pos] % 26
        adj[u].append((v, w))          # off[v] = off[u] + w
        adj[v].append((u, (-w) % 26))  # off[u] = off[v] - w
        active_nodes.add(u)
        active_nodes.add(v)

    comp_id: dict[int, int] = {}
    offset: dict[int, int] = {}
    comp_p_rank_to_char: list[dict[int, int]] = []
    comp_c_ranks: list[set[int]] = []
    n_comp = 0

    for start in sorted(active_nodes):
        if start in comp_id:
            continue
        cid = n_comp
        n_comp += 1
        comp_id[start] = cid
        offset[start] = 0
        p_map: dict[int, int] = {}
        c_set: set[int] = set()
        if start < 26:
            p_map[0] = start
        else:
            c_set.add(0)

        q = deque([start])
        while q:
            u = q.popleft()
            off_u = offset[u]
            for v, w in adj[u]:
                exp = (off_u + w) % 26
                if v not in comp_id:
                    comp_id[v] = cid
                    offset[v] = exp
                    if v < 26:
                        if exp in p_map:
                            return False, {}, 0, 0  # two distinct P letters at same rank!
                        p_map[exp] = v
                    else:
                        if exp in c_set:
                            return False, {}, 0, 0  # two distinct C letters at same rank!
                        c_set.add(exp)
                    q.append(v)
                elif offset[v] != exp:
                    return False, {}, 0, 0  # inconsistent cycle mod 26!
        comp_p_rank_to_char.append(p_map)
        comp_c_ranks.append(c_set)

    # Compute exact logically forced plaintext at EVERY position 0..96:
    # If C_pos is in component cid, and (offset[26+C_pos] - k_pos) mod 26 is in comp_p_rank_to_char[cid],
    # then P_pos is 100% logically forced across EVERY valid (p, c) completion!
    forced: dict[int, int] = {}
    for pos in range(97):
        cnode = 26 + ct_u8[pos]
        cid = comp_id.get(cnode)
        if cid is not None:
            p_rank = (offset[cnode] - k_vec[pos]) % 26
            p_ch = comp_p_rank_to_char[cid].get(p_rank)
            if p_ch is not None:
                forced[pos] = p_ch

    # Also verify that every crib is consistent with forced (sanity check)
    for pos, pv in cribs:
        if forced.get(pos) != pv:
            return False, {}, 0, 0

    giant_p = max((len(pm) for pm in comp_p_rank_to_char), default=0)
    return True, forced, n_comp, giant_p


def valid_non_adjacent_positions(word_len: int) -> list[int]:
    """Positions strictly disjoint from ENE (21..33) and BC (63..73) AND not crib-adjacent."""
    out = []
    for pos in range(0, 97 - word_len + 1):
        end = pos + word_len - 1
        # Must not overlap or touch ENE [21..33] (so end < 20 or pos > 34)
        touches_ene = not (end < ENE_START - 1 or pos > ENE_START + 13)
        # Must not overlap or touch BC [63..73] (so end < 62 or pos > 74)
        touches_bc = not (end < BC_START - 1 or pos > BC_START + 11)
        if not touches_ene and not touches_bc:
            out.append(pos)
    return out


def score_distant_forced(
    forced: dict[int, int],
    exclude_set: set[int],
    lp1: np.ndarray,
    lp2: np.ndarray,
) -> tuple[float, int, int]:
    """Score ONLY distant forced characters strictly outside exclude_set (= ENE U BC U dragged W).

    Uses held-out English unigram LLR + adjacent-bigram LLR (zero scoring of W or public cribs!).
    Returns (llr_score, n_distant_chars, n_distant_bigrams).
    """
    unif = math.log(1.0 / 26.0)
    dist_pos = sorted(p for p in forced if p not in exclude_set)
    if not dist_pos:
        return 0.0, 0, 0
    llr = 0.0
    n_bi = 0
    dist_set = set(dist_pos)
    for p in dist_pos:
        ch = forced[p]
        llr += float(lp1[ch]) - unif
        if (p + 1) in dist_set:
            ch2 = forced[p + 1]
            llr += float(lp2[ch, ch2]) - float(lp1[ch2])
            n_bi += 1
    return llr, len(dist_pos), n_bi


def drag_words_on_ct(
    ct_u8: list[int],
    primers: list[dict[str, Any]],
    words: list[str],
    lp1: np.ndarray,
    lp2: np.ndarray,
    max_primers: int = 39,
) -> dict[str, Any]:
    """Run exact bipartite crib dragging for all (primer, word, valid non-adjacent pos)."""
    use_primers = primers[:max_primers]
    base_forced_counts = []
    n_tested = 0
    n_feasible = 0
    best_score = -1e9
    top_candidates: list[dict[str, Any]] = []

    for pr in use_primers:
        k_vec = pr["key"]
        ok0, forced0, n_c0, gp0 = bipartite_closure(ct_u8, k_vec, ALL_24_CRIBS)
        if not ok0:
            continue
        base_dist0 = {p for p in forced0 if p not in CRIB_POS_SET}
        base_forced_counts.append(len(base_dist0))

        for w in words:
            w_u8 = [ord(c) - 65 for c in w]
            w_len = len(w)
            for pos in valid_non_adjacent_positions(w_len):
                n_tested += 1
                drag_cribs = ALL_24_CRIBS + [(pos + j, w_u8[j]) for j in range(w_len)]
                ok, forced, n_c, gp = bipartite_closure(ct_u8, k_vec, drag_cribs)
                if not ok:
                    continue
                n_feasible += 1
                drag_set = set(range(pos, pos + w_len))
                excl = set(CRIB_POS_SET) | drag_set
                new_dist_pos = {p for p in forced if p not in excl and p not in base_dist0}
                # Score newly forced distant positions (and total distant forced outside ENE U BC U W)
                llr_new, n_new, n_bi_new = score_distant_forced(
                    {p: forced[p] for p in new_dist_pos}, set(), lp1, lp2
                )
                llr_all, n_all, n_bi_all = score_distant_forced(forced, excl, lp1, lp2)
                if llr_new > best_score:
                    best_score = llr_new
                if n_new >= 3:
                    top_candidates.append({
                        "primer": pr["primer"],
                        "word": w,
                        "pos_1b": pos + 1,
                        "pos_0b": pos,
                        "n_new_dist": n_new,
                        "n_new_bigrams": n_bi_new,
                        "llr_new": round(llr_new, 4),
                        "n_all_dist": n_all,
                        "llr_all": round(llr_all, 4),
                        "giant_p": gp,
                    })

    top_candidates.sort(key=lambda x: -x["llr_new"])
    return {
        "n_primers_used": len(use_primers),
        "mean_base_distant_forced": round(float(np.mean(base_forced_counts)), 2) if base_forced_counts else 0.0,
        "n_drag_placements_tested": n_tested,
        "n_feasible": n_feasible,
        "feasible_rate": round(n_feasible / max(n_tested, 1), 6),
        "best_llr_new": round(best_score, 4) if best_score > -1e8 else 0.0,
        "top10": top_candidates[:10],
    }


def find_surviving_primers_for_ct(ct_u8: list[int], max_primers: int = 8, seed: int = 0) -> list[dict[str, Any]]:
    """Re-filter classic B10L5 Gromark primers directly on ct_u8 using exact bipartite_closure(ALL_24_CRIBS)."""
    rng = random.Random(seed)
    # Sample random non-zero B10L5 primers (since ~39/99999 survive, ~20k checks finds ~8 survivors fast!)
    # Even better: check a deterministic stride across 1..99999 so every null gets genuine re-filtered primers!
    found = []
    start = rng.randrange(1, 99999)
    for step in range(99999):
        val = ((start + step * 7919) % 99999) + 1
        digits = [(val // 10000) % 10, (val // 1000) % 10, (val // 100) % 10, (val // 10) % 10, val % 10]
        k = expand_gromark(digits, 10, 97)
        # Fast pre-check: k[27] == k[65] (if C[27]==C[65] on this CT) — actually just call bipartite_closure!
        ok, _, _, _ = bipartite_closure(ct_u8, k, ALL_24_CRIBS)
        if ok:
            found.append({"primer": f"{val:05d}", "key": k})
            if len(found) >= max_primers:
                break
    return found


def auroc(pos_vals: list[float], neg_vals: list[float]) -> float:
    wins = 0.0
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(len(pos_vals) * len(neg_vals), 1)


def main() -> None:
    t0 = time.perf_counter()
    lp1, lp2, lp3, eval_texts = train_local_trigram()

    # Load 4 additional held-out books for diverse planted passages (strictly outside training!)
    # Wait: carroll and conrad are already held-out; let's slice 12 disjoint passages from carroll + conrad
    # that naturally contain >=1 word from ALL_DRAG_WORDS at a valid non-crib-adjacent position!
    k4_primers_39 = enumerate_surviving_primers(10, 5)
    assert len(k4_primers_39) == 39
    k4_u8 = [ord(c) - 65 for c in K4_CT]

    # 1. Baseline 24-crib closure on real K4 across all 39 surviving primers
    k4_base_forced = []
    for pr in k4_primers_39:
        ok0, f0, nc0, gp0 = bipartite_closure(k4_u8, pr["key"], ALL_24_CRIBS)
        assert ok0
        k4_base_forced.append(len([p for p in f0 if p not in CRIB_POS_SET]))
    print(f"[K4 Baseline 24-Crib Closure (39 primers)] distant forced chars: min={min(k4_base_forced)}, mean={np.mean(k4_base_forced):.2f}, max={max(k4_base_forced)}")

    # 2. Build 12 independent planted synthetic passages (free random p, c in S_26)
    rng = random.Random(0x4352494244524147)
    planted_sources = [eval_texts["carroll"], eval_texts["conrad"]]
    planted_cases = []
    for src_i, txt in enumerate(planted_sources):
        # Scan disjoint windows for natural occurrences of Tier-1 words (len >= 5) at valid non-adjacent pos!
        off = 4000
        while len(planted_cases) < (src_i + 1) * 6 and off + 97 < len(txt):
            seg = list(txt[off : off + 97])
            seg[ENE_START : ENE_START + 13] = list(ENE_WORD)
            seg[BC_START : BC_START + 11] = list(BC_WORD)
            pt_s = "".join(seg)
            # Check if any Tier-1 word (len>=5) occurs naturally at a valid non-adjacent pos
            hit_wp = None
            for w in TIER1_WORDS:
                for pos in valid_non_adjacent_positions(len(w)):
                    if pt_s[pos : pos + len(w)] == w:
                        hit_wp = (w, pos)
                        break
                if hit_wp:
                    break
            if hit_wp is not None:
                # Encrypt with a real surviving primer & TWO COMPLETELY FREE RANDOM BIJECTIONS p, c in S_26!
                pr = k4_primers_39[len(planted_cases) % len(k4_primers_39)]
                p_alpha = list(range(26))
                c_alpha = list(range(26))
                rng.shuffle(p_alpha)
                rng.shuffle(c_alpha)
                p_rank = {ch: r for r, ch in enumerate(p_alpha)}
                pt_u8 = [ord(c) - 65 for c in pt_s]
                ct_u8 = [c_alpha[(p_rank[pt_u8[i]] + pr["key"][i]) % 26] for i in range(97)]
                planted_cases.append({
                    "id": f"planted_{len(planted_cases):02d}",
                    "source": "carroll" if src_i == 0 else "conrad",
                    "true_word": hit_wp[0],
                    "true_pos_0b": hit_wp[1],
                    "true_primer": pr["primer"],
                    "pt_str": pt_s,
                    "ct_u8": ct_u8,
                    "primer_obj": pr,
                })
                off += 400
            else:
                off += 120

    assert len(planted_cases) == 12, f"Found only {len(planted_cases)} planted cases"
    print(f"[Planted] Built 12 independent synthetic free-two-alphabet Gromark passages (carroll + conrad).")

    # Evaluate blind crib-dragging on the 12 planted cases (testing on 8 surviving primers per case including true!)
    planted_best_scores = []
    planted_true_top1 = 0
    planted_true_top5 = 0
    planted_true_forced_counts = []
    planted_details = []

    for pc in planted_cases:
        # Build realistic 8-primer pool: true primer + 7 re-filtered surviving primers on this CT!
        extra_pr = [p for p in find_surviving_primers_for_ct(pc["ct_u8"], max_primers=8, seed=100 + len(planted_details)) if p["primer"] != pc["true_primer"]][:7]
        pool_pr = [pc["primer_obj"]] + extra_pr
        res_p = drag_words_on_ct(pc["ct_u8"], pool_pr, ALL_DRAG_WORDS, lp1, lp2, max_primers=len(pool_pr))
        planted_best_scores.append(res_p["best_llr_new"])

        # Check where true (primer, word, pos) ranked!
        top10 = res_p["top10"]
        is_top1 = bool(top10 and top10[0]["primer"] == pc["true_primer"] and top10[0]["word"] == pc["true_word"] and top10[0]["pos_0b"] == pc["true_pos_0b"])
        is_top5 = any(x["primer"] == pc["true_primer"] and x["word"] == pc["true_word"] and x["pos_0b"] == pc["true_pos_0b"] for x in top10[:5])
        if is_top1:
            planted_true_top1 += 1
        if is_top5:
            planted_true_top5 += 1

        # Exact distant forced count & accuracy of true (word, pos) alone
        tw, tpos = pc["true_word"], pc["true_pos_0b"]
        drag_c = ALL_24_CRIBS + [(tpos + j, ord(tw[j]) - 65) for j in range(len(tw))]
        ok0, f0, _, _ = bipartite_closure(pc["ct_u8"], pc["primer_obj"]["key"], ALL_24_CRIBS)
        ok1, f1, _, _ = bipartite_closure(pc["ct_u8"], pc["primer_obj"]["key"], drag_c)
        assert ok0 and ok1
        excl = set(CRIB_POS_SET) | set(range(tpos, tpos + len(tw)))
        new_p = {p for p in f1 if p not in excl and p not in f0}
        # Verify 100% accuracy of logically forced distant letters!
        assert all(chr(f1[p] + 65) == pc["pt_str"][p] for p in new_p)
        planted_true_forced_counts.append(len(new_p))
        planted_details.append({
            "id": pc["id"], "true_word": tw, "true_pos_1b": tpos + 1,
            "n_pool_primers": len(pool_pr), "true_new_dist_forced": len(new_p),
            "best_llr_new": res_p["best_llr_new"], "top1_hit": is_top1, "top5_hit": is_top5,
        })

    print(f"[Planted Power] Top-1={planted_true_top1}/12, Top-5={planted_true_top5}/12, mean true new distant forced={np.mean(planted_true_forced_counts):.2f}, mean best_llr={np.mean(planted_best_scores):.2f}")

    # 3. 20 Matched Composition Null Shuffles WITH RE-FILTERED surviving B10L5 primers (8 primers/null!)
    N_NULL = 20
    null_best_scores = []
    null_feas_rates = []
    for n_i in range(N_NULL):
        sh = k4_u8[:]
        rng.shuffle(sh)
        null_prs = find_surviving_primers_for_ct(sh, max_primers=8, seed=500 + n_i)
        if not null_prs:
            continue
        res_n = drag_words_on_ct(sh, null_prs, ALL_DRAG_WORDS, lp1, lp2, max_primers=len(null_prs))
        null_best_scores.append(res_n["best_llr_new"])
        null_feas_rates.append(res_n["feasible_rate"])

    power_auroc = auroc(planted_best_scores, null_best_scores)
    null_95 = float(np.percentile(null_best_scores, 95))
    gate_passed = (power_auroc >= 0.80 and (planted_true_top5 / 12.0) >= 0.25)
    print(f"[Null 20 Shuffles (re-filtered primers)] mean best_llr={np.mean(null_best_scores):.2f}, 95th pct={null_95:.2f}, AUROC(planted vs null)={power_auroc:.4f} -> gate_passed={gate_passed}")

    # 4. Pair-Anchor Extension Diagnostic on Planted Case 0 (chaining 2 fragments outside closures!)
    pc0 = planted_cases[0]
    tw0, tpos0 = pc0["true_word"], pc0["true_pos_0b"]
    drag1 = ALL_24_CRIBS + [(tpos0 + j, ord(tw0[j]) - 65) for j in range(len(tw0))]
    _, f1_0, _, _ = bipartite_closure(pc0["ct_u8"], pc0["primer_obj"]["key"], drag1)
    # Find a second true 4-letter fragment strictly outside (ENE U BC U drag1 U f1_0)!
    closed1 = set(CRIB_POS_SET) | set(range(tpos0, tpos0 + len(tw0))) | set(f1_0.keys())
    pair_ext_info: dict[str, Any] = {"found_second_fragment": False}
    for pos2 in range(0, 93):
        if all((pos2 + j) not in closed1 for j in range(4)):
            w2 = pc0["pt_str"][pos2 : pos2 + 4]
            drag2 = drag1 + [(pos2 + j, ord(w2[j]) - 65) for j in range(4)]
            ok2, f2_0, _, gp2 = bipartite_closure(pc0["ct_u8"], pc0["primer_obj"]["key"], drag2)
            if ok2:
                new2 = [p for p in f2_0 if p not in closed1 and not (pos2 <= p < pos2 + 4)]
                assert all(chr(f2_0[p] + 65) == pc0["pt_str"][p] for p in new2)
                pair_ext_info = {
                    "found_second_fragment": True,
                    "frag1": f"{tw0}@{tpos0+1}",
                    "frag2": f"{w2}@{pos2+1}",
                    "forced_after_frag1": len(f1_0) - 24 - len(tw0),
                    "additional_forced_after_frag2": len(new2),
                    "total_exact_forced_of_97": len(f2_0),
                    "giant_comp_p_size": gp2,
                }
                break
    print(f"[Pair-Anchor Extension (Planted 0)] {pair_ext_info}")

    # 5. Real K4 Diagnostic (39 primers) — strictly gated: omit real-K4 plaintext claims if gate fails!
    k4_drag = drag_words_on_ct(k4_u8, k4_primers_39, ALL_DRAG_WORDS, lp1, lp2, max_primers=39)
    print(f"[K4 Drag Diagnostic (39 primers)] tested={k4_drag['n_drag_placements_tested']:,}, feasible={k4_drag['n_feasible']:,} ({k4_drag['feasible_rate']*100:.2f}%), best_llr_new={k4_drag['best_llr_new']:.2f} (null95={null_95:.2f}, gate_passed={gate_passed})")

    out = {
        "k4_baseline_24crib_closure_39_primers": {
            "min_distant_forced": int(min(k4_base_forced)),
            "mean_distant_forced": round(float(np.mean(k4_base_forced)), 2),
            "max_distant_forced": int(max(k4_base_forced)),
        },
        "planted_12_controls": {
            "top1_blind_hits": planted_true_top1,
            "top5_blind_hits": planted_true_top5,
            "mean_true_new_distant_forced": round(float(np.mean(planted_true_forced_counts)), 2),
            "mean_best_llr_new": round(float(np.mean(planted_best_scores)), 4),
            "details": planted_details,
        },
        "matched_null_20_refiltered": {
            "n_nulls": len(null_best_scores),
            "mean_best_llr_new": round(float(np.mean(null_best_scores)), 4),
            "p95_best_llr_new": round(null_95, 4),
            "mean_feasible_rate": round(float(np.mean(null_feas_rates)), 5),
        },
        "blind_power_gate": {
            "auroc_planted_vs_null": round(power_auroc, 4),
            "top5_rate": round(planted_true_top5 / 12.0, 4),
            "gate_passed": gate_passed,
            "policy": "Omit real-K4 plaintext claims when gate_passed=False.",
        },
        "pair_anchor_extension_planted0": pair_ext_info,
        "k4_diagnostic_summary": {
            "n_primers": k4_drag["n_primers_used"],
            "n_tested": k4_drag["n_drag_placements_tested"],
            "n_feasible": k4_drag["n_feasible"],
            "feasible_rate": k4_drag["feasible_rate"],
            "best_llr_new": k4_drag["best_llr_new"],
            "exceeds_null95": bool(k4_drag["best_llr_new"] > null_95),
            "k4_plaintext_claims": "OMITTED_BY_BLIND_POWER_GATE" if not gate_passed else k4_drag["top10"][:3],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    print(f"[gromark_crib_drag] COMPLETE in {out['elapsed_seconds']}s -> {OUT_JSON.name} (sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
