#!/usr/bin/env python3
"""Incremental Bipartite-Graph Plaintext Beam Search for Free-Two-Alphabet Classic Gromark.

Complementary to alphabet-space replica exchange: writes the 73 unknown plaintext characters
in sequence while maintaining an exact 52-node bipartite component forest with 26-bit rank
occupancy masks, deduplicating equivalent states, scoring hidden-73 text with a disjoint
smoothed character trigram + held-out word-segmentation model (zero narrative-specific words).

Evaluates:
  1. Planted held-out natural prose (6 passages from Carroll & Conrad, free random p, c in S_26):
       - Known-primer beam width (W=48 vs W=128) & seed stability (seed 0 vs 1)
       - Frozen-region predictive test (freeze beam on 0..62 -> logically forced accuracy in 74..96)
       - Complete primer uncertainty (8 surviving primers/case: true + 7 re-filtered)
  2. Equal-budget matched K4 composition shuffles (10 shuffles x 8 re-filtered primers, W=64)
     + 39-primer-matched null ceiling estimate.
  3. Real K4 (all 39 surviving B10L5 primers at W=64, top-5 at W=192):
       - Verifies 97/97 forward re-encryption & actually determined letters
       - Strictly gated: omits/does not promote K4 output if power is weak or below null ceiling.

Strictly <= 2 compute threads. Writes plaintext_beam_results.json and checkpoints.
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
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT as K4_CT
from experiments.gromark_structured_recovery.run_gromark_structured import (
    ALL_24_CRIBS,
    BC_START,
    BC_WORD,
    CORPUS_CACHE_DIR,
    ENE_START,
    ENE_WORD,
    enumerate_surviving_primers,
    train_local_trigram,
)
from experiments.gromark_crib_drag.run_gromark_crib_drag import (
    find_surviving_primers_for_ct,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "plaintext_beam_results.json"
CKPT_PATH = OUT_DIR / "beam_checkpoints.jsonl"

CRIB_DICT: dict[int, int] = {pos: pv for pos, pv in ALL_24_CRIBS}
CRIB_POS_SET = frozenset(CRIB_DICT.keys())
MASK26 = (1 << 26) - 1


def rot26(mask: int, shift: int) -> int:
    if shift == 0:
        return mask
    return ((mask << shift) | (mask >> (26 - shift))) & MASK26


# ---------------------------------------------------------------------------
# 1. Incremental 52-Node Bipartite Component-Forest State (O(1) Edge Check)
# ---------------------------------------------------------------------------

class GromarkState:
    __slots__ = ("comp", "off", "pmask", "cmask", "_hash")

    def __init__(
        self,
        comp: tuple[int, ...],
        off: tuple[int, ...],
        pmask: dict[int, int],
        cmask: dict[int, int],
    ) -> None:
        self.comp = comp
        self.off = off
        self.pmask = pmask
        self.cmask = cmask
        self._hash = hash((comp, off))

    @staticmethod
    def empty() -> "GromarkState":
        comp = tuple(range(52))
        off = (0,) * 52
        pmask = {i: (1 << 0) for i in range(26)}
        cmask = {i: 0 for i in range(26)}
        for i in range(26, 52):
            pmask[i] = 0
            cmask[i] = 1 << 0
        return GromarkState(comp, off, pmask, cmask)

    def try_add_edge(self, p_ch: int, c_ch: int, k_val: int) -> "GromarkState | None":
        """Enforce c(c_ch) - p(p_ch) == k_val (mod 26). Returns new state or None if infeasible."""
        u = p_ch
        v = 26 + c_ch
        ru = self.comp[u]
        rv = self.comp[v]
        if ru == rv:
            if (self.off[v] - self.off[u]) % 26 == k_val:
                return self
            return None

        # Merge rv into ru (always keep smaller root ID for canonical deduplication!)
        if ru > rv:
            # Swap roles: merge ru into rv
            # Need off_new[u] = off[v] - k_val => shift_u = (off[v] - k_val - off[u]) % 26
            shift = (self.off[v] - k_val - self.off[u]) % 26
            keep, drop = rv, ru
        else:
            # Merge rv into ru: off_new[v] = off[u] + k_val => shift_v = (off[u] + k_val - off[v]) % 26
            shift = (self.off[u] + k_val - self.off[v]) % 26
            keep, drop = ru, rv

        rot_p = rot26(self.pmask[drop], shift)
        if rot_p & self.pmask[keep]:
            return None
        rot_c = rot26(self.cmask[drop], shift)
        if rot_c & self.cmask[keep]:
            return None

        # Perform merge
        new_comp = list(self.comp)
        new_off = list(self.off)
        for node in range(52):
            if new_comp[node] == drop:
                new_comp[node] = keep
                new_off[node] = (new_off[node] + shift) % 26

        new_pm = dict(self.pmask)
        new_cm = dict(self.cmask)
        new_pm[keep] = self.pmask[keep] | rot_p
        new_cm[keep] = self.cmask[keep] | rot_c
        del new_pm[drop]
        del new_cm[drop]
        return GromarkState(tuple(new_comp), tuple(new_off), new_pm, new_cm)

    def forced_pt_at(self, c_ch: int, k_val: int) -> int | None:
        """If P at (c_ch, k_val) is already logically forced inside c_ch's component, return p_ch else None."""
        cnode = 26 + c_ch
        rc = self.comp[cnode]
        target_p_off = (self.off[cnode] - k_val) % 26
        if not (self.pmask[rc] & (1 << target_p_off)):
            return None
        for p_ch in range(26):
            if self.comp[p_ch] == rc and self.off[p_ch] == target_p_off:
                return p_ch
        return None


def build_initial_crib_state(ct_u8: list[int], k_vec: list[int]) -> GromarkState | None:
    st: GromarkState | None = GromarkState.empty()
    for pos, pv in ALL_24_CRIBS:
        assert st is not None
        st = st.try_add_edge(pv, ct_u8[pos], k_vec[pos])
        if st is None:
            return None
    return st


def complete_global_bijection(st: GromarkState) -> tuple[list[int], list[int]] | None:
    """Backtrack over disconnected component roots to build full (p_rank[0..25], c_alpha[0..25])."""
    # Collect active components (having >= 1 edge, i.e., pmask != 0 and cmask != 0, or any non-singleton)
    roots = sorted(st.pmask.keys(), key=lambda r: -(st.pmask[r].bit_count() + st.cmask[r].bit_count()))
    active = [r for r in roots if (st.pmask[r].bit_count() + st.cmask[r].bit_count()) >= 2]
    if not active:
        return list(range(26)), list(range(26))

    shifts: dict[int, int] = {active[0]: 0}
    used_p = st.pmask[active[0]]
    used_c = st.cmask[active[0]]

    def bt(idx: int, up: int, uc: int) -> bool:
        if idx == len(active):
            return True
        r = active[idx]
        pm = st.pmask[r]
        cm = st.cmask[r]
        for sh in range(26):
            rp = rot26(pm, sh)
            if rp & up:
                continue
            rc = rot26(cm, sh)
            if rc & uc:
                continue
            shifts[r] = sh
            if bt(idx + 1, up | rp, uc | rc):
                return True
        return False

    if not bt(1, used_p, used_c):
        return None

    # Assign all nodes in active components, then fill remaining singleton P/C nodes arbitrarily
    p_rank = [-1] * 26
    c_rank = [-1] * 26
    used_pr = set()
    used_cr = set()
    for p_ch in range(26):
        r = st.comp[p_ch]
        if r in shifts:
            rk = (st.off[p_ch] + shifts[r]) % 26
            p_rank[p_ch] = rk
            used_pr.add(rk)
    for c_ch in range(26):
        r = st.comp[26 + c_ch]
        if r in shifts:
            rk = (st.off[26 + c_ch] + shifts[r]) % 26
            c_rank[c_ch] = rk
            used_cr.add(rk)

    rem_pr = [rk for rk in range(26) if rk not in used_pr]
    rem_cr = [rk for rk in range(26) if rk not in used_cr]
    for p_ch in range(26):
        if p_rank[p_ch] == -1:
            p_rank[p_ch] = rem_pr.pop()
    for c_ch in range(26):
        if c_rank[c_ch] == -1:
            c_rank[c_ch] = rem_cr.pop()

    c_alpha = [0] * 26
    for c_ch, rk in enumerate(c_rank):
        c_alpha[rk] = c_ch
    return p_rank, c_alpha


# ---------------------------------------------------------------------------
# 2. Disjoint Word-Segmentation Scorer (Trained Strictly on Same 6 Train Books)
# ---------------------------------------------------------------------------

def train_local_word_model() -> tuple[dict[str, float], float]:
    train_ids = [345, 98, 76, 84, 174, 103]
    counts: Counter[str] = Counter()
    for pid in train_ids:
        raw = (CORPUS_CACHE_DIR / f"pg{pid}.txt").read_text(encoding="utf-8", errors="replace")
        sm = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
        em = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", raw, re.I)
        body = raw[sm.end() if sm else 0 : em.start() if em else len(raw)]
        for w in re.findall(r"[A-Za-z]+", body.upper()):
            if 1 <= len(w) <= 14:
                counts[w] += 1
    vocab = {w: c for w, c in counts.items() if c >= 2}
    denom = float(sum(vocab.values()) + len(vocab))
    word_lp = {w: math.log(float(c) / denom) for w, c in vocab.items()}
    oov_lp = math.log(1.0 / denom) - 1.5
    return word_lp, oov_lp


def word_seg_ll_spans(pt_str: str, word_lp: dict[str, float], oov_lp: float) -> float:
    """Word segmentation LL summed ONLY over the 3 hidden spans (0..20, 34..62, 74..96) -> nats/char."""
    def seg(s: str) -> float:
        n = len(s)
        dp = [-1e18] * (n + 1)
        dp[0] = 0.0
        for i in range(n):
            b = dp[i]
            if b + oov_lp > dp[i + 1]:
                dp[i + 1] = b + oov_lp
            for j in range(i + 1, min(n, i + 14) + 1):
                lp = word_lp.get(s[i:j])
                if lp is not None and b + lp > dp[j]:
                    dp[j] = b + lp
        return dp[n]

    tot = seg(pt_str[0:21]) + seg(pt_str[34:63]) + seg(pt_str[74:97])
    return tot / 73.0


# ---------------------------------------------------------------------------
# 3. Incremental Plaintext Beam Search (Sequential 0..96 or Frozen Prefix 0..62)
# ---------------------------------------------------------------------------

def run_plaintext_beam(
    ct_u8: list[int],
    k_vec: list[int],
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    *,
    beam_w: int = 64,
    end_pos: int = 97,
    seed: int = 0,
) -> dict[str, Any]:
    """Run incremental-graph plaintext beam from pos 0 to end_pos-1."""
    rng = random.Random(seed)
    init_st = build_initial_crib_state(ct_u8, k_vec)
    if init_st is None:
        return {"feasible": False}

    # Beam entry: (score_total, score_h73, prev2, prev1, state, path_bytes)
    beam: list[tuple[float, float, int, int, GromarkState, list[int]]] = [
        (0.0, 0.0, -1, -1, init_st, [])
    ]
    n_dedup_dropped = 0

    for t in range(end_pos):
        c_t = ct_u8[t]
        k_t = k_vec[t]
        locked_p = CRIB_DICT.get(t)
        is_hidden = (t not in CRIB_POS_SET)
        next_map: dict[tuple[int, int, tuple[int, ...], tuple[int, ...]], tuple[float, float, int, int, GromarkState, list[int]]] = {}

        for sc_tot, sc_h73, p2, p1, st, path in beam:
            if locked_p is not None:
                cands = (locked_p,)
            else:
                forced_p = st.forced_pt_at(c_t, k_t)
                cands = (forced_p,) if forced_p is not None else range(26)

            for p_ch in cands:
                if locked_p is not None:
                    nst = st  # already in init_st!
                else:
                    nst = st.try_add_edge(p_ch, c_t, k_t)
                    if nst is None:
                        continue

                if t == 0:
                    add_s = float(lp1[p_ch])
                elif t == 1:
                    add_s = float(lp2[p1, p_ch])
                else:
                    add_s = float(lp3[p2, p1, p_ch])

                n_tot = sc_tot + add_s
                n_h73 = sc_h73 + (add_s if is_hidden else 0.0)
                key = (p1, p_ch, nst.comp, nst.off)
                prev_best = next_map.get(key)
                if prev_best is None:
                    next_map[key] = (n_tot, n_h73, p1, p_ch, nst, path + [p_ch])
                else:
                    n_dedup_dropped += 1
                    if n_tot > prev_best[0]:
                        next_map[key] = (n_tot, n_h73, p1, p_ch, nst, path + [p_ch])

        if not next_map:
            return {"feasible": False, "dead_end_at": t}

        # Tiny deterministic tie-break jitter for seed stability check
        items = list(next_map.values())
        if seed > 0:
            items.sort(key=lambda x: -(x[0] + rng.uniform(-1e-6, 1e-6)))
        else:
            items.sort(key=lambda x: -x[0])
        new_beam = []
        g_counts: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        for it in items:
            gk = (it[4].comp, it[4].off)
            c = g_counts.get(gk, 0)
            if c < 3:
                g_counts[gk] = c + 1
                new_beam.append(it)
                if len(new_beam) >= beam_w:
                    break
        beam = new_beam

    # Pick highest-scoring globally completable hypothesis
    for sc_tot, sc_h73, _, _, st, path in beam:
        comp_bi = complete_global_bijection(st)
        if comp_bi is None:
            continue
        p_rank, c_alpha = comp_bi
        pt_str = "".join(chr(x + 65) for x in path)
        reenc_ok = True
        if end_pos == 97:
            reenc_ok = all(c_alpha[(p_rank[path[i]] + k_vec[i]) % 26] == ct_u8[i] for i in range(97))
            assert reenc_ok
        # Count actually determined (giant-component) letters among hidden positions
        giant_r = max(st.pmask.keys(), key=lambda r: st.pmask[r].bit_count() + st.cmask[r].bit_count())
        det_hidden = sum(
            1 for i in range(end_pos)
            if i not in CRIB_POS_SET and st.comp[path[i]] == giant_r and st.comp[26 + ct_u8[i]] == giant_r
        )
        # If end_pos < 97 (frozen region), check logically forced letters in held-out suffix [74..96]!
        suffix_forced = {}
        if end_pos <= 74:
            for pos in range(74, 97):
                fp = st.forced_pt_at(ct_u8[pos], k_vec[pos])
                if fp is not None:
                    suffix_forced[pos] = fp
        n_hid = sum(1 for i in range(end_pos) if i not in CRIB_POS_SET)
        return {
            "feasible": True,
            "pt_str": pt_str,
            "hidden_trigram_nats_per_char": round(sc_h73 / max(n_hid, 1), 5),
            "reencrypt_97_ok": reenc_ok,
            "n_determined_hidden_in_giant": det_hidden,
            "n_dedup_dropped": n_dedup_dropped,
            "suffix_forced": suffix_forced,
        }

    return {"feasible": False, "dead_end_at": "global_completion"}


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
    CKPT_PATH.write_text("", encoding="utf-8")
    lp1, lp2, lp3, eval_texts = train_local_trigram()
    word_lp, oov_lp = train_local_word_model()

    k4_primers_39 = enumerate_surviving_primers(10, 5)
    assert len(k4_primers_39) == 39
    k4_u8 = [ord(c) - 65 for c in K4_CT]

    # -----------------------------------------------------------------------
    # 1. Build 6 independent planted held-out prose cases (Carroll & Conrad)
    # -----------------------------------------------------------------------
    rng = random.Random(0x4245414D47524F4D)
    planted = []
    for idx in range(6):
        src_name = "carroll" if idx < 3 else "conrad"
        txt = eval_texts[src_name]
        off = 12000 + idx * 900
        seg = list(txt[off : off + 97])
        seg[ENE_START : ENE_START + 13] = list(ENE_WORD)
        seg[BC_START : BC_START + 11] = list(BC_WORD)
        pt_s = "".join(seg)
        pt_u8 = [ord(c) - 65 for c in pt_s]
        pr = k4_primers_39[idx * 5]
        p_alpha = list(range(26))
        c_alpha = list(range(26))
        rng.shuffle(p_alpha)
        rng.shuffle(c_alpha)
        p_rank = {ch: r for r, ch in enumerate(p_alpha)}
        ct_u8 = [c_alpha[(p_rank[pt_u8[i]] + pr["key"][i]) % 26] for i in range(97)]
        planted.append({
            "id": f"planted_{idx:02d}_{src_name}",
            "pt_str": pt_s, "ct_u8": ct_u8, "primer_obj": pr,
        })

    # Exp 1A: Known-primer beam width (W=48 vs W=128) & seed stability + frozen-region (0..62 -> 74..96)
    print("[Exp 1A] Planted known-primer beam recovery (W=48 vs W=128, seeds 0 & 1, frozen 0..62 -> 74..96)...")
    known_res = []
    for pc in planted:
        r_w48_s0 = run_plaintext_beam(pc["ct_u8"], pc["primer_obj"]["key"], lp1, lp2, lp3, beam_w=48, seed=0)
        r_w48_s1 = run_plaintext_beam(pc["ct_u8"], pc["primer_obj"]["key"], lp1, lp2, lp3, beam_w=48, seed=1)
        r_w128 = run_plaintext_beam(pc["ct_u8"], pc["primer_obj"]["key"], lp1, lp2, lp3, beam_w=128, seed=0)
        r_frozen = run_plaintext_beam(pc["ct_u8"], pc["primer_obj"]["key"], lp1, lp2, lp3, beam_w=64, end_pos=63, seed=0)

        def acc73(r: dict[str, Any]) -> float:
            if not r.get("feasible"):
                return 0.0
            return sum(r["pt_str"][i] == pc["pt_str"][i] for i in range(97) if i not in CRIB_POS_SET) / 73.0

        sf = r_frozen.get("suffix_forced", {}) if r_frozen.get("feasible") else {}
        sf_hits = sum(chr(ch + 65) == pc["pt_str"][pos] for pos, ch in sf.items())
        stab = sum(a == b for a, b in zip(r_w48_s0["pt_str"], r_w48_s1["pt_str"])) / 97.0 if (r_w48_s0["feasible"] and r_w48_s1["feasible"]) else 0.0

        known_res.append({
            "id": pc["id"],
            "w48_acc73": round(acc73(r_w48_s0), 4),
            "w48_h73_tri": r_w48_s0.get("hidden_trigram_nats_per_char"),
            "w48_h73_word": round(word_seg_ll_spans(r_w48_s0["pt_str"], word_lp, oov_lp), 4) if r_w48_s0["feasible"] else None,
            "w48_seed_stability": round(stab, 4),
            "w128_acc73": round(acc73(r_w128), 4),
            "w128_h73_tri": r_w128.get("hidden_trigram_nats_per_char"),
            "w128_h73_word": round(word_seg_ll_spans(r_w128["pt_str"], word_lp, oov_lp), 4) if r_w128["feasible"] else None,
            "frozen_0_62_forced_in_74_96": len(sf),
            "frozen_0_62_forced_hits_in_74_96": sf_hits,
        })
        print(f"  {pc['id']:18s} | W48 acc73={known_res[-1]['w48_acc73']*100:5.1f}% tri={known_res[-1]['w48_h73_tri']} | W128 acc73={known_res[-1]['w128_acc73']*100:5.1f}% tri={known_res[-1]['w128_h73_tri']} | frozen74..96={sf_hits}/{len(sf)}")

    # Exp 1B: Complete Primer Uncertainty (8 primers/case: true + 7 re-filtered, W=64)
    print("\n[Exp 1B] Planted complete primer uncertainty (8 primers/case, W=64)...")
    planted_unc_tri, planted_unc_word = [], []
    planted_primer_top1 = 0
    planted_unc_acc73 = []
    for idx, pc in enumerate(planted):
        extra = [p for p in find_surviving_primers_for_ct(pc["ct_u8"], max_primers=8, seed=200 + idx) if p["primer"] != pc["primer_obj"]["primer"]][:7]
        pool = [pc["primer_obj"]] + extra
        best_r = None
        best_pr = None
        for pr in pool:
            r = run_plaintext_beam(pc["ct_u8"], pr["key"], lp1, lp2, lp3, beam_w=64, seed=0)
            if r["feasible"]:
                wsc = word_seg_ll_spans(r["pt_str"], word_lp, oov_lp)
                r["word_sc"] = wsc
                if best_r is None or r["hidden_trigram_nats_per_char"] > best_r["hidden_trigram_nats_per_char"]:
                    best_r = r
                    best_pr = pr["primer"]
        if best_r is None:
            planted_unc_acc73.append(0.0)
            planted_unc_tri.append(-4.5)
            planted_unc_word.append(-9.0)
        else:
            if best_pr == pc["primer_obj"]["primer"]:
                planted_primer_top1 += 1
            a73 = sum(best_r["pt_str"][i] == pc["pt_str"][i] for i in range(97) if i not in CRIB_POS_SET) / 73.0
            planted_unc_acc73.append(a73)
            planted_unc_tri.append(best_r["hidden_trigram_nats_per_char"])
            planted_unc_word.append(best_r["word_sc"])
    print(f"  Planted 8-primer blind: primer Top-1={planted_primer_top1}/6, mean acc73={np.mean(planted_unc_acc73)*100:.1f}%, mean h73_tri={np.mean(planted_unc_tri):.4f}, mean h73_word={np.mean(planted_unc_word):.4f}")

    # Exp 2: Equal-Budget Matched Composition Shuffles (10 shuffles x 8 re-filtered primers, W=64)
    print("\n[Exp 2] Equal-budget matched K4 shuffles (10 shuffles x 8 re-filtered primers, W=64)...")
    null_tri, null_word = [], []
    all_null_primer_tris = []
    for n_i in range(10):
        sh = k4_u8[:]
        rng.shuffle(sh)
        n_prs = find_surviving_primers_for_ct(sh, max_primers=8, seed=600 + n_i)
        b_tri, b_word = -1e9, -1e9
        for pr in n_prs:
            r = run_plaintext_beam(sh, pr["key"], lp1, lp2, lp3, beam_w=64, seed=0)
            if r["feasible"]:
                t_sc = r["hidden_trigram_nats_per_char"]
                w_sc = word_seg_ll_spans(r["pt_str"], word_lp, oov_lp)
                all_null_primer_tris.append(t_sc)
                if t_sc > b_tri:
                    b_tri = t_sc
                if w_sc > b_word:
                    b_word = w_sc
        null_tri.append(b_tri if b_tri > -1e8 else -4.5)
        null_word.append(b_word if b_word > -1e8 else -9.0)

    auroc_tri = auroc(planted_unc_tri, null_tri)
    auroc_word = auroc(planted_unc_word, null_word)
    print(f"  Null 10 shuffles (8 primers, W=64): mean h73_tri={np.mean(null_tri):.4f} (max={max(null_tri):.4f}), mean h73_word={np.mean(null_word):.4f} (max={max(null_word):.4f})")
    print(f"  Blind AUROC (planted vs null): trigram={auroc_tri:.4f}, word_seg={auroc_word:.4f}")

    # Checkpoint before K4
    with CKPT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"stage": "pre_k4", "elapsed_s": round(time.perf_counter() - t0, 2), "auroc_tri": round(auroc_tri, 4), "auroc_word": round(auroc_word, 4)}) + "\n")

    # Exp 3: Real K4 across ALL 39 surviving B10L5 primers at W=64 (+ top-5 at W=192)
    print("\n[Exp 3] Real K4 diagnostic across all 39 surviving B10L5 primers (W=64, top-5 at W=192)...")
    k4_runs = []
    for pr in k4_primers_39:
        r = run_plaintext_beam(k4_u8, pr["key"], lp1, lp2, lp3, beam_w=64, seed=0)
        if r["feasible"]:
            w_sc = word_seg_ll_spans(r["pt_str"], word_lp, oov_lp)
            k4_runs.append({
                "primer": pr["primer"],
                "h73_tri": r["hidden_trigram_nats_per_char"],
                "h73_word": round(w_sc, 5),
                "reenc_97_ok": r["reencrypt_97_ok"],
                "det_hidden_in_giant": r["n_determined_hidden_in_giant"],
                "pt_str": r["pt_str"],
            })
    k4_runs.sort(key=lambda x: -x["h73_tri"])
    # Also test top-5 at W=192
    k4_w192 = []
    pr_map = {p["primer"]: p for p in k4_primers_39}
    for kr in k4_runs[:5]:
        r192 = run_plaintext_beam(k4_u8, pr_map[kr["primer"]]["key"], lp1, lp2, lp3, beam_w=192, seed=0)
        if r192["feasible"]:
            k4_w192.append({
                "primer": kr["primer"],
                "h73_tri_w192": r192["hidden_trigram_nats_per_char"],
                "h73_word_w192": round(word_seg_ll_spans(r192["pt_str"], word_lp, oov_lp), 5),
                "reenc_97_ok": r192["reencrypt_97_ok"],
                "det_hidden_in_giant": r192["n_determined_hidden_in_giant"],
            })
    k4_w192.sort(key=lambda x: -x["h73_tri_w192"])

    power_ok = (auroc_tri >= 0.80 and float(np.mean(planted_unc_acc73)) >= 0.35)
    k4_clears_null = (k4_runs[0]["h73_tri"] > max(null_tri) and k4_runs[0]["h73_word"] > max(null_word)) if k4_runs else False
    promote_k4 = bool(power_ok and k4_clears_null)

    if k4_runs:
        print(f"  K4 best (39 primers, W=64, {len(k4_runs)}/39 feasible): h73_tri={k4_runs[0]['h73_tri']} (null max={max(null_tri):.4f}), h73_word={k4_runs[0]['h73_word']} (null max={max(null_word):.4f}), det_hidden={k4_runs[0]['det_hidden_in_giant']}/73")
    else:
        print("  K4 best (39 primers, W=64): 0/39 feasible (all dead-ended)")
    if k4_w192:
        print(f"  K4 best (top-5, W=192):     h73_tri={k4_w192[0]['h73_tri_w192']}, h73_word={k4_w192[0]['h73_word_w192']}")
    print(f"  Gate: power_ok={power_ok}, k4_clears_null={k4_clears_null} -> promote_k4={promote_k4}")

    out = {
        "exp1a_planted_known_primer": known_res,
        "exp1a_summary": {
            "mean_w48_acc73": round(float(np.mean([x["w48_acc73"] for x in known_res])), 4),
            "mean_w128_acc73": round(float(np.mean([x["w128_acc73"] for x in known_res])), 4),
            "mean_seed_stability": round(float(np.mean([x["w48_seed_stability"] for x in known_res])), 4),
            "mean_frozen_forced_count": round(float(np.mean([x["frozen_0_62_forced_in_74_96"] for x in known_res])), 2),
            "total_frozen_forced_hits": int(sum(x["frozen_0_62_forced_hits_in_74_96"] for x in known_res)),
            "total_frozen_forced_chars": int(sum(x["frozen_0_62_forced_in_74_96"] for x in known_res)),
        },
        "exp1b_planted_8primer_uncertainty": {
            "primer_top1_hits": planted_primer_top1,
            "n_cases": len(planted),
            "mean_acc73": round(float(np.mean(planted_unc_acc73)), 4),
            "mean_h73_tri": round(float(np.mean(planted_unc_tri)), 5),
            "mean_h73_word": round(float(np.mean(planted_unc_word)), 5),
        },
        "exp2_matched_10_shuffles_8primers_w64": {
            "mean_h73_tri": round(float(np.mean(null_tri)), 5),
            "max_h73_tri": round(float(max(null_tri)), 5),
            "mean_h73_word": round(float(np.mean(null_word)), 5),
            "max_h73_word": round(float(max(null_word)), 5),
            "auroc_planted_vs_null_tri": round(auroc_tri, 4),
            "auroc_planted_vs_null_word": round(auroc_word, 4),
        },
        "exp3_k4_39primers_diagnostic": {
            "n_feasible_primers": len(k4_runs),
            "best_w64_h73_tri": k4_runs[0]["h73_tri"],
            "best_w64_h73_word": k4_runs[0]["h73_word"],
            "best_w64_det_hidden": k4_runs[0]["det_hidden_in_giant"],
            "best_w64_reenc_97_ok": k4_runs[0]["reenc_97_ok"],
            "top5_w192": k4_w192,
            "power_ok": power_ok,
            "k4_clears_null": k4_clears_null,
            "promote_k4_output": promote_k4,
            "k4_promoted_plaintext": k4_runs[0]["pt_str"] if promote_k4 else "OMITTED_WEAK_POWER_OR_BELOW_NULL",
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    print(f"\n[gromark_plaintext_beam] COMPLETE in {out['elapsed_seconds']}s -> {OUT_JSON.name} (sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
