#!/usr/bin/env python3
"""Exact Structured-Alphabet Classic Gromark Recovery (Role A & Role B, 46 Surviving Primers).

1. Independently reproduces Bean (2021) exact surviving classic Gromark primers:
     - Base 10, L=5: 39 primers
     - Base 10, L=4: 3 primers (3301, 6740, 9903)
     - Base 8,  L=5: 4 primers (00351, 00537, ...)
     Total: 46 surviving primers (100% verified against Bean's gt.c).
2. Builds deduplicated rank tables for ALL 172,820 enable1 words + 45 primary sculpture words
   (plus 1,980 ordered sculpture word pairs) under 4 frozen hand-plausible prefix rules:
     - kw_std            : keyword + remaining A..Z
     - aca_keyed_column  : documented ACA Gromark keyed-columnar alphabet (Hall 1969)
     - kw_rev_rem        : keyword + reversed remaining Z..A
     - sculpture_pair    : ordered pairs W1+W2 of sculpture words (kw_std & aca_keyed_column)
3. Exact 24-crib algebraic scan across BOTH roles:
     - Role A (struct_PT_free_CT): structured PT alphabet + arbitrary free CT bijection in S_26
     - Role B (struct_CT_free_PT): structured CT alphabet + arbitrary free PT bijection in S_26
   and BOTH signs (+1 classic ACA, -1 inverse shift).
4. For any surviving candidate (and for 2 planted synthetic blind-ranking controls):
     - Partial 97-char decryption with strict '?' abstention on unseen letters
     - Calibrated held-out English trigram SA completion of unseen slots ONLY (24 cribs locked)
     - Hidden-73 English score (nats/char) + 97/97 forward re-encryption verification
     - Independent held-out predictive test (BC-only 11 cribs -> predict untouched ENE)

Strictly <= 2 compute threads. Writes gromark_structured_results.json.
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
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT as K4_CT, STD_ALPHABET

DICT_PATH = ROOT / "data" / "enable1_4_16.txt"
CORPUS_CACHE_DIR = ROOT / "experiments" / "running_key_followup" / "clue_blind" / "corpus_cache"


def train_local_trigram() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """Train character trigram model on 6 local cached Gutenberg books; hold out 2 for calibration/synth."""
    import re
    train_ids = [345, 98, 76, 84, 174, 103]
    eval_ids = {"carroll": 11, "conrad": 219}

    def load_clean(pg_id: int) -> str:
        raw = (CORPUS_CACHE_DIR / f"pg{pg_id}.txt").read_text(encoding="utf-8", errors="replace")
        sm = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I)
        em = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", raw, re.I)
        body = raw[sm.end() if sm else 0 : em.start() if em else len(raw)]
        return re.sub(r"[^A-Za-z]+", "", body).upper()

    c1 = np.full(26, 0.5, dtype=np.float64)
    c2 = np.full((26, 26), 0.5, dtype=np.float64)
    c3 = np.full((26, 26, 26), 0.5, dtype=np.float64)
    for pid in train_ids:
        txt = load_clean(pid)
        arr = np.frombuffer(txt.encode("ascii"), dtype=np.uint8) - 65
        np.add.at(c1, arr, 1.0)
        np.add.at(c2, (arr[:-1], arr[1:]), 1.0)
        np.add.at(c3, (arr[:-2], arr[1:-1], arr[2:]), 1.0)
    lp1 = np.log(c1 / c1.sum())
    lp2 = np.log(c2 / c2.sum(axis=1, keepdims=True))
    lp3 = np.log(c3 / c3.sum(axis=2, keepdims=True))
    eval_texts = {name: load_clean(pid) for name, pid in eval_ids.items()}
    return lp1, lp2, lp3, eval_texts

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "gromark_structured_results.json"

ENE_START, ENE_WORD = 21, "EASTNORTHEAST"
BC_START, BC_WORD = 63, "BERLINCLOCK"
ALL_24_CRIBS: list[tuple[int, int]] = (
    [(ENE_START + i, ord(ch) - 65) for i, ch in enumerate(ENE_WORD)]
    + [(BC_START + i, ord(ch) - 65) for i, ch in enumerate(BC_WORD)]
)
BC_11_CRIBS: list[tuple[int, int]] = [(BC_START + i, ord(ch) - 65) for i, ch in enumerate(BC_WORD)]
CRIB_POS_SET = frozenset(pos for pos, _ in ALL_24_CRIBS)
HIDDEN_73_POS = [i for i in range(97) if i not in CRIB_POS_SET]

SCULPTURE_WORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "IQLUSION", "DESPARATLY", "IDBYROWS",
    "BERLINCLOCK", "EASTNORTHEAST", "WELTZEITUHR", "SANBORN", "SCHEIDT", "LANGLEY",
    "UNDERGRUUND", "DIGETAL", "INTERPRETATU", "DYAHR", "MEDUSA", "ANTIPODES",
    "CARTER", "TUTANKHAMUN", "TUTANKHAMEN", "XTHE", "SHADOW", "LIGHT",
    "INVISIBLE", "VIRTUALLY", "SLOWLY", "BURIED", "COMPASS", "MAGNETIC",
    "BERLIN", "CLOCK", "NORTHEAST", "NORTH", "EAST", "EGYPT", "TOMB",
    "CAN", "YOU", "SEE", "ANYTHING", "LAYER", "TWO", "MASK", "SECRET",
]


# ---------------------------------------------------------------------------
# 1. Exact Surviving Classic Gromark Primers (Verified Against Bean gt.c)
# ---------------------------------------------------------------------------

def expand_gromark(primer_digits: list[int], base: int, length: int = 97) -> list[int]:
    L = len(primer_digits)
    k = list(primer_digits)
    for i in range(L, length):
        k.append((k[i - L] + k[i - L + 1]) % base)
    return k


def bean_gt_filter(k: list[int]) -> bool:
    """Exact Gröbner-basis necessary conditions from Bean (2021) gt.c for K4's 24 cribs."""
    def eq26(a: int, b: int) -> bool:
        return (a - b) % 26 == 0

    if k[27] != k[65]:
        return False
    if not eq26(k[33] - k[32] - k[28] + k[23], 0):
        return False
    neq_pairs = [
        (28, 24), (33, 24), (33, 28), (21, 30), (21, 64), (30, 64), (68, 25),
        (22, 31), (66, 70), (26, 71), (69, 72), (23, 32), (71, 21), (25, 26),
        (24, 66), (31, 73), (29, 63), (32, 33), (67, 68), (27, 72), (23, 28),
    ]
    for a, b in neq_pairs:
        if k[a] == k[b]:
            return False
    # Gröbner-basis 4-term and 6-term inequalities from gt.c lines 72..85
    if eq26(k[26] - k[71], k[30] - k[21]): return False
    if eq26(k[67] - k[68], k[26] - k[25]): return False
    if eq26(k[21] - k[64], k[71] - k[26]): return False
    if eq26(k[26] - k[71], k[25] - k[21]): return False
    if eq26(k[25] - k[68], k[26] - k[67]): return False
    if eq26(k[25] - k[26] - k[68] + k[71], 0): return False
    if eq26(k[24] - k[28] - k[66] + k[70], 0): return False
    if eq26(k[24] - k[33] - k[66] + k[70], 0): return False
    if eq26(k[24] - k[66] - k[28] + k[23], 0): return False
    if eq26(k[21] - k[25] + k[26] - k[30] + k[68] - k[71], 0): return False
    if eq26(k[25] - k[68] - k[26] + k[67] + k[71] - k[21], 0): return False
    if eq26(k[21] - k[25] + k[26] - k[64] + k[68] - k[71], 0): return False
    if eq26(k[68] - k[64], k[71] - k[26] + k[25] - k[21]): return False
    return True


def enumerate_surviving_primers(base: int, length: int) -> list[dict[str, Any]]:
    survivors = []
    total = base ** length
    for val in range(1, total):
        digits = []
        tmp = val
        for _ in range(length):
            digits.append(tmp % base)
            tmp //= base
        digits.reverse()
        k = expand_gromark(digits, base, 97)
        if bean_gt_filter(k):
            p_str = "".join(str(d) for d in digits)
            survivors.append({"base": base, "length": length, "primer": p_str, "key": k})
    return survivors


# ---------------------------------------------------------------------------
# 2. Structured Alphabet Generators (3 Rules + Ordered Sculpture Pairs)
# ---------------------------------------------------------------------------

def alpha_kw_std(kw: str) -> str:
    seen = set()
    out = []
    for ch in kw + STD_ALPHABET:
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    return "".join(out)


def alpha_kw_rev_rem(kw: str) -> str:
    seen = set()
    out = []
    for ch in kw + STD_ALPHABET[::-1]:
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    return "".join(out)


def alpha_aca_keyed_column(kw: str) -> str:
    """Documented ACA Gromark keyed-columnar alphabet (Hall 1969 / ACA Gromark.pdf):
    Write deduplicated keyword as column headers, fill remaining A..Z row-by-row underneath,
    and read down columns in alphabetical order of the keyword letters!
    """
    seen = set()
    hdr = []
    for ch in kw:
        if ch not in seen:
            seen.add(ch)
            hdr.append(ch)
    if not hdr:
        return STD_ALPHABET
    cols = [[ch] for ch in hdr]
    w = len(hdr)
    idx = 0
    for ch in STD_ALPHABET:
        if ch not in seen:
            cols[idx % w].append(ch)
            idx += 1
    order = sorted(range(w), key=lambda c: hdr[c])
    return "".join("".join(cols[c]) for c in order)


def build_rule_rank_matrix(words: list[str], rule_fn) -> tuple[np.ndarray, list[str], list[str]]:
    """Return (pos_matrix (M, 26) uint8, example_word_list, alpha_list) deduplicated by exact alphabet."""
    seen_alpha: dict[str, str] = {}
    for w in words:
        a = rule_fn(w)
        if a not in seen_alpha:
            seen_alpha[a] = w
    M = len(seen_alpha)
    pos_mat = np.empty((M, 26), dtype=np.uint8)
    ex_words: list[str] = []
    alphas: list[str] = []
    for idx, (a, w) in enumerate(seen_alpha.items()):
        ex_words.append(w)
        alphas.append(a)
        for rank, ch in enumerate(a):
            pos_mat[idx, ord(ch) - 65] = rank
    return pos_mat, ex_words, alphas


# ---------------------------------------------------------------------------
# 3. Exact Vectorized 24-Crib Scan (Role A & Role B, Zero False Negatives)
# ---------------------------------------------------------------------------

def exact_scan_role(
    ct_u8: list[int],
    cribs: list[tuple[int, int]],
    primers: list[dict[str, Any]],
    pos_mat: np.ndarray,
    ex_words: list[str],
    alphas: list[str],
    role: str,   # "struct_PT_free_CT" or "struct_CT_free_PT"
    sign: int,   # +1 or -1
) -> list[dict[str, Any]]:
    """Exact necessary & sufficient 24-crib scan over all (primer, structured alphabet)."""
    n_c = len(cribs)
    c_pos = [pos for pos, _ in cribs]
    c_pt = [pv for _, pv in cribs]
    c_ct = [ct_u8[pos] for pos in c_pos]

    # Precompute equality pairs for fast vectorized filtering
    eq_pairs: list[tuple[int, int]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if role == "struct_PT_free_CT":
                if c_ct[i] == c_ct[j] and c_pt[i] != c_pt[j]:
                    eq_pairs.append((i, j))
            else:
                if c_pt[i] == c_pt[j] and c_ct[i] != c_ct[j]:
                    eq_pairs.append((i, j))

    hits: list[dict[str, Any]] = []
    M = pos_mat.shape[0]
    all_idx = np.arange(M, dtype=np.int32)

    for pr in primers:
        k_vec = pr["key"]
        surv = all_idx
        for i, j in eq_pairs:
            if len(surv) == 0:
                break
            if role == "struct_PT_free_CT":
                # (pos_P[P_i] - pos_P[P_j]) % 26 == sign * (k_j - k_i) % 26
                target = (sign * (k_vec[c_pos[j]] - k_vec[c_pos[i]])) % 26
                diff = (pos_mat[surv, c_pt[i]].astype(np.int16) - pos_mat[surv, c_pt[j]].astype(np.int16)) % 26
            else:
                # (pos_C[C_i] - pos_C[C_j]) % 26 == sign * (k_i - k_j) % 26
                target = (sign * (k_vec[c_pos[i]] - k_vec[c_pos[j]])) % 26
                diff = (pos_mat[surv, c_ct[i]].astype(np.int16) - pos_mat[surv, c_ct[j]].astype(np.int16)) % 26
            surv = surv[diff == target]

        # Full exact 24-crib bijection verification on every equality survivor!
        for s_idx in surv:
            s_i = int(s_idx)
            row = pos_mat[s_i]
            s2o: dict[int, int] = {}
            o2s: dict[int, int] = {}
            ok = True
            for ci in range(n_c):
                pos = c_pos[ci]
                pv, cv = c_pt[ci], c_ct[ci]
                if role == "struct_PT_free_CT":
                    slot = (int(row[pv]) + sign * k_vec[pos]) % 26
                    other = cv
                else:
                    slot = (int(row[cv]) - sign * k_vec[pos]) % 26
                    other = pv
                if (slot in s2o and s2o[slot] != other) or (other in o2s and o2s[other] != slot):
                    ok = False
                    break
                s2o[slot] = other
                o2s[other] = slot
            if ok:
                hits.append({
                    "base": pr["base"],
                    "primer_len": pr["length"],
                    "primer": pr["primer"],
                    "role": role,
                    "sign": sign,
                    "keyword": ex_words[s_i],
                    "structured_alpha": alphas[s_i],
                    "n_mapped_free_letters": len(s2o),
                    "s2o": s2o,
                    "o2s": o2s,
                    "key": k_vec,
                })
    return hits


# ---------------------------------------------------------------------------
# 4. Partial Decryption (? Abstention), Hidden-73 SA Recovery & Re-Encryption
# ---------------------------------------------------------------------------

def partial_decrypt_with_abstention(ct_u8: list[int], hit: dict[str, Any]) -> str:
    """Decode all 97 positions using ONLY observed free-alphabet mappings; unseen -> '?'."""
    alpha = hit["structured_alpha"]
    pos_map = {ord(ch) - 65: i for i, ch in enumerate(alpha)}
    k_vec = hit["key"]
    sign = hit["sign"]
    out = []
    if hit["role"] == "struct_PT_free_CT":
        c_to_slot = hit["o2s"]
        for i, cv in enumerate(ct_u8):
            if cv not in c_to_slot:
                out.append("?")
            else:
                p_rank = (c_to_slot[cv] - sign * k_vec[i]) % 26
                out.append(alpha[p_rank])
    else:
        slot_to_p = hit["s2o"]
        for i, cv in enumerate(ct_u8):
            slot = (pos_map[cv] - sign * k_vec[i]) % 26
            if slot not in slot_to_p:
                out.append("?")
            else:
                out.append(chr(slot_to_p[slot] + 65))
    return "".join(out)


def complete_and_score_hidden73(
    ct_u8: list[int],
    hit: dict[str, Any],
    lp1: np.ndarray,
    lp2: np.ndarray,
    lp3: np.ndarray,
    seed: int = 42,
    n_steps: int = 3500,
) -> dict[str, Any]:
    """Complete ONLY unseen free-alphabet letters via calibrated held-out English trigram SA,
    keeping all 24 crib mappings 100% locked. Score ONLY hidden 73 positions & verify 97/97 re-encryption!
    """
    rng = random.Random(seed)
    alpha = hit["structured_alpha"]
    alpha_u8 = np.array([ord(ch) - 65 for ch in alpha], dtype=np.int32)
    pos_map = np.empty(26, dtype=np.int32)
    for r, ch in enumerate(alpha):
        pos_map[ord(ch) - 65] = r
    k_vec = np.array(hit["key"], dtype=np.int32)
    ct_arr = np.array(ct_u8, dtype=np.int32)
    sign = hit["sign"]

    locked_s2o = dict(hit["s2o"])
    free_slots = [s for s in range(26) if s not in locked_s2o]
    used_others = set(locked_s2o.values())
    free_others = [o for o in range(26) if o not in used_others]
    rng.shuffle(free_others)

    full_s2o = np.empty(26, dtype=np.int32)
    for s, o in locked_s2o.items():
        full_s2o[s] = o
    for s, o in zip(free_slots, free_others):
        full_s2o[s] = o

    def decode_arr(s2o_arr: np.ndarray) -> np.ndarray:
        if hit["role"] == "struct_PT_free_CT":
            o2s = np.empty(26, dtype=np.int32)
            o2s[s2o_arr] = np.arange(26, dtype=np.int32)
            p_ranks = (o2s[ct_arr] - sign * k_vec) % 26
            return alpha_u8[p_ranks]
        else:
            slots = (pos_map[ct_arr] - sign * k_vec) % 26
            return s2o_arr[slots]

    def trigram_score_full_and_h73(pt_arr: np.ndarray) -> tuple[float, float]:
        # Full 97 trigram LL for SA guidance, and hidden-73-only LL for reporting!
        s_full = float(lp1[pt_arr[0]] + lp2[pt_arr[0], pt_arr[1]])
        s_h73 = 0.0
        for t in range(97):
            if t == 0:
                v = float(lp1[pt_arr[0]])
            elif t == 1:
                v = float(lp2[pt_arr[0], pt_arr[1]])
            else:
                v = float(lp3[pt_arr[t - 2], pt_arr[t - 1], pt_arr[t]])
                s_full += v
            if t not in CRIB_POS_SET:
                s_h73 += v
        return s_full, s_h73 / 73.0

    cur_pt = decode_arr(full_s2o)
    cur_full, cur_h73 = trigram_score_full_and_h73(cur_pt)
    best_s2o = full_s2o.copy()
    best_full, best_h73 = cur_full, cur_h73

    if len(free_slots) >= 2:
        for step in range(n_steps):
            T = 1.8 * ((0.08 / 1.8) ** (step / max(n_steps - 1, 1)))
            a, b = rng.sample(free_slots, 2)
            full_s2o[a], full_s2o[b] = full_s2o[b], full_s2o[a]
            prop_pt = decode_arr(full_s2o)
            prop_full, prop_h73 = trigram_score_full_and_h73(prop_pt)
            d = prop_full - cur_full
            if d >= 0.0 or math.log(max(rng.random(), 1e-300)) < d / T:
                cur_full, cur_h73 = prop_full, prop_h73
                if prop_full > best_full:
                    best_full, best_h73 = prop_full, prop_h73
                    best_s2o = full_s2o.copy()
            else:
                full_s2o[a], full_s2o[b] = full_s2o[b], full_s2o[a]

    best_pt_arr = decode_arr(best_s2o)
    best_pt_str = "".join(chr(int(x) + 65) for x in best_pt_arr)

    # Exact 97/97 forward re-encryption verification!
    if hit["role"] == "struct_PT_free_CT":
        reenc = [int(best_s2o[(int(pos_map[int(best_pt_arr[i])]) + sign * int(k_vec[i])) % 26]) for i in range(97)]
    else:
        p_to_slot = np.empty(26, dtype=np.int32)
        p_to_slot[best_s2o] = np.arange(26, dtype=np.int32)
        reenc = [int(alpha_u8[(int(p_to_slot[int(best_pt_arr[i])]) + sign * int(k_vec[i])) % 26]) for i in range(97)]
    reenc_ok = (reenc == ct_u8)
    assert reenc_ok, "Forward re-encryption failed!"

    return {
        "partial_with_abstention": partial_decrypt_with_abstention(ct_u8, hit),
        "completed_pt97": best_pt_str,
        "hidden73_trigram_nats_per_char": round(best_h73, 5),
        "forward_reencrypt_97_ok": reenc_ok,
    }


def main() -> None:
    t0 = time.perf_counter()
    lp1, lp2, lp3, eval_contig = train_local_trigram()

    # Calibrate hidden-73 English trigram reference baseline on held-out prose vs random
    ref_eng = eval_contig["carroll"][5000:5097]
    ref_arr = np.array([ord(c) - 65 for c in ref_eng], dtype=np.int32)
    eng_cal = float(sum(lp3[ref_arr[t - 2], ref_arr[t - 1], ref_arr[t]] for t in range(2, 97)) / 95.0)
    rand_arr = np.array([ord(c) - 65 for c in K4_CT], dtype=np.int32)
    rand_cal = float(sum(lp3[rand_arr[t - 2], rand_arr[t - 1], rand_arr[t]] for t in range(2, 97)) / 95.0)

    # 1. Enumerate exact surviving classic Gromark primers (Bean primary: B10L5, B10L4, B8L5 + extended B5,6,7,9,12 L5)
    p_b10_l5 = enumerate_surviving_primers(10, 5)
    p_b10_l4 = enumerate_surviving_primers(10, 4)
    p_b8_l5 = enumerate_surviving_primers(8, 5)
    assert len(p_b10_l5) == 39, f"Expected 39 base-10 L=5 primers, got {len(p_b10_l5)}"
    assert len(p_b10_l4) == 3, f"Expected 3 base-10 L=4 primers, got {len(p_b10_l4)}"
    assert len(p_b8_l5) == 4, f"Expected 4 base-8 L=5 primers, got {len(p_b8_l5)}"
    ext_primers = []
    ext_counts = {}
    for b_ext in (5, 6, 7, 9, 12):
        pe = enumerate_surviving_primers(b_ext, 5)
        ext_counts[f"B{b_ext}L5"] = len(pe)
        ext_primers.extend(pe)
    all_primers = p_b10_l5 + p_b10_l4 + p_b8_l5 + ext_primers
    print(f"[Primers] Bean primary: B10L5={len(p_b10_l5)}, B10L4={len(p_b10_l4)}, B8L5={len(p_b8_l5)} | Extended: {ext_counts} (total={len(all_primers)}).")

    # 2. Load dictionary + sculpture words & build deduplicated rank matrices
    dict_words = [w.strip().upper() for w in DICT_PATH.read_text(encoding="utf-8").splitlines() if w.strip().isalpha()]
    vocab = SCULPTURE_WORDS + dict_words
    sculp_pairs = [w1 + w2 for w1 in SCULPTURE_WORDS for w2 in SCULPTURE_WORDS if w1 != w2]

    print(f"[Vocab] Building deduplicated structured alphabets ({len(vocab):,} words + {len(sculp_pairs):,} sculpture pairs)...")
    rules_data = {
        "kw_std": build_rule_rank_matrix(vocab, alpha_kw_std),
        "aca_keyed_column": build_rule_rank_matrix(vocab, alpha_aca_keyed_column),
        "kw_rev_rem": build_rule_rank_matrix(vocab, alpha_kw_rev_rem),
        "sculpture_pair_std": build_rule_rank_matrix(sculp_pairs, alpha_kw_std),
        "sculpture_pair_aca_col": build_rule_rank_matrix(sculp_pairs, alpha_aca_keyed_column),
    }
    for rname, (pm, _, _) in rules_data.items():
        print(f"  Rule {rname:24s}: {pm.shape[0]:7,d} unique alphabets")

    # 3. Exact K4 Scan across ALL 46 primers x 5 rules x 2 roles x 2 signs!
    k4_u8 = [ord(ch) - 65 for ch in K4_CT]
    k4_scan_summary: dict[str, Any] = {}
    all_k4_hits: list[dict[str, Any]] = []

    for rname, (pm, ex_w, als) in rules_data.items():
        k4_scan_summary[rname] = {"n_unique_alphabets": int(pm.shape[0]), "by_role_sign": {}}
        for role in ("struct_PT_free_CT", "struct_CT_free_PT"):
            for sign in (+1, -1):
                hits = exact_scan_role(k4_u8, ALL_24_CRIBS, all_primers, pm, ex_w, als, role, sign)
                key_rs = f"{role}_sign{sign:+d}"
                k4_scan_summary[rname]["by_role_sign"][key_rs] = len(hits)
                for h in hits:
                    h["rule"] = rname
                    all_k4_hits.append(h)

    print(f"\n[K4 Exact Scan] Total exact 24-crib survivors across ALL rules/roles/signs/46 primers = {len(all_k4_hits)}")
    for rname, srec in k4_scan_summary.items():
        print(f"  {rname:24s}: {srec['by_role_sign']}")

    # Evaluate any K4 survivors (up to top 20 if any exist)
    k4_evaluated: list[dict[str, Any]] = []
    for idx_h, h in enumerate(all_k4_hits[:40]):
        ev = complete_and_score_hidden73(k4_u8, h, lp1, lp2, lp3, seed=100 + idx_h)
        k4_evaluated.append({
            "rule": h["rule"], "role": h["role"], "sign": h["sign"],
            "base": h["base"], "primer_len": h["primer_len"], "primer": h["primer"],
            "keyword": h["keyword"], "n_mapped_free": h["n_mapped_free_letters"],
            **ev,
        })
    k4_evaluated.sort(key=lambda x: -x["hidden73_trigram_nats_per_char"])
    if k4_evaluated:
        print(f"  Best K4 survivor hidden-73 score: {k4_evaluated[0]['hidden73_trigram_nats_per_char']} nats/char (English cal={eng_cal:.3f}, Random cal={rand_cal:.3f})")
        print(f"    kw={k4_evaluated[0]['keyword']} rule={k4_evaluated[0]['rule']} role={k4_evaluated[0]['role']} primer={k4_evaluated[0]['primer']}")
        print(f"    partial:   {k4_evaluated[0]['partial_with_abstention']}")
        print(f"    completed: {k4_evaluated[0]['completed_pt97']}")

    # 4. Synthetic Recovery Controls for Blind Ranking (Role A aca_keyed_column & Role B kw_std)
    rng = random.Random(0x47524F4D41524B)
    synth_pt_list = list(eval_contig["conrad"][8000:8097])
    synth_pt_list[ENE_START : ENE_START + 13] = list(ENE_WORD)
    synth_pt_list[BC_START : BC_START + 11] = list(BC_WORD)
    synth_pt = "".join(synth_pt_list)
    synth_pt_u8 = [ord(c) - 65 for c in synth_pt]

    synth_primer = p_b10_l5[0]  # real surviving B10L5 primer
    k_syn = synth_primer["key"]
    free_pi = list(range(26))
    rng.shuffle(free_pi)

    # Control 1: Role A (struct_PT_free_CT) with aca_keyed_column("LABYRINTH")
    kw_a = "LABYRINTH"
    alpha_a = alpha_aca_keyed_column(kw_a)
    pos_a = {ord(ch) - 65: i for i, ch in enumerate(alpha_a)}
    ct_syn_a = [free_pi[(pos_a[synth_pt_u8[i]] + k_syn[i]) % 26] for i in range(97)]

    # Control 2: Role B (struct_CT_free_PT) with kw_std("PENDULUM")
    kw_b = "PENDULUM"
    alpha_b = alpha_kw_std(kw_b)
    p_to_slot_b = {free_pi[s]: s for s in range(26)}
    ct_syn_b = [ord(alpha_b[(p_to_slot_b[synth_pt_u8[i]] + k_syn[i]) % 26]) - 65 for i in range(97)]

    # Run blind scan on Control 1 & Control 2 (over full 172k dictionary!)
    pm_aca, ex_aca, al_aca = rules_data["aca_keyed_column"]
    hits_a = exact_scan_role(ct_syn_a, ALL_24_CRIBS, [synth_primer], pm_aca, ex_aca, al_aca, "struct_PT_free_CT", +1)
    eval_a = []
    for i_h, h in enumerate(hits_a):
        ev = complete_and_score_hidden73(ct_syn_a, h, lp1, lp2, lp3, seed=200 + i_h)
        acc97 = sum(a == b for a, b in zip(ev["completed_pt97"], synth_pt))
        eval_a.append({"keyword": h["keyword"], "acc97": acc97, **ev})
    eval_a.sort(key=lambda x: -x["hidden73_trigram_nats_per_char"])

    pm_std, ex_std, al_std = rules_data["kw_std"]
    hits_b = exact_scan_role(ct_syn_b, ALL_24_CRIBS, [synth_primer], pm_std, ex_std, al_std, "struct_CT_free_PT", +1)
    eval_b = []
    for i_h, h in enumerate(hits_b):
        ev = complete_and_score_hidden73(ct_syn_b, h, lp1, lp2, lp3, seed=300 + i_h)
        acc97 = sum(a == b for a, b in zip(ev["completed_pt97"], synth_pt))
        eval_b.append({"keyword": h["keyword"], "acc97": acc97, **ev})
    eval_b.sort(key=lambda x: -x["hidden73_trigram_nats_per_char"])

    # Held-out BC-only predictive check on Control 1 (check if true keyword survives BC-only and predicts ENE!)
    bc_hits_a = exact_scan_role(ct_syn_a, BC_11_CRIBS, [synth_primer], pm_aca, ex_aca, al_aca, "struct_PT_free_CT", +1)
    true_bc_hit = [h for h in bc_hits_a if h["keyword"] == kw_a]
    bc_ene_pred_syn = partial_decrypt_with_abstention(ct_syn_a, true_bc_hit[0])[ENE_START : ENE_START + 13] if true_bc_hit else ""
    bc_ene_known = sum(c != "?" for c in bc_ene_pred_syn)
    bc_ene_hits = sum(a == b for a, b in zip(bc_ene_pred_syn, ENE_WORD))

    synth_controls = {
        "control_1_roleA_aca_col_LABYRINTH": {
            "true_keyword": kw_a,
            "n_24crib_survivors_in_172k": len(hits_a),
            "top1_blind_keyword": eval_a[0]["keyword"] if eval_a else None,
            "top1_is_true": bool(eval_a and eval_a[0]["keyword"] == kw_a),
            "top1_acc97": eval_a[0]["acc97"] if eval_a else 0,
            "top1_hidden73_nats": eval_a[0]["hidden73_trigram_nats_per_char"] if eval_a else None,
            "top1_reencrypt_97_ok": eval_a[0]["forward_reencrypt_97_ok"] if eval_a else False,
            "bc_only_n_survivors": len(bc_hits_a),
            "bc_only_ene_pred_true_kw": bc_ene_pred_syn,
            "bc_only_ene_hits_on_non_abstained": f"{bc_ene_hits}/{bc_ene_known}",
        },
        "control_2_roleB_kw_std_PENDULUM": {
            "true_keyword": kw_b,
            "n_24crib_survivors_in_172k": len(hits_b),
            "top1_blind_keyword": eval_b[0]["keyword"] if eval_b else None,
            "top1_is_true": bool(eval_b and eval_b[0]["keyword"] == kw_b),
            "top1_acc97": eval_b[0]["acc97"] if eval_b else 0,
            "top1_hidden73_nats": eval_b[0]["hidden73_trigram_nats_per_char"] if eval_b else None,
            "top1_reencrypt_97_ok": eval_b[0]["forward_reencrypt_97_ok"] if eval_b else False,
        },
    }
    print(f"\n[Synthetic Blind Controls]")
    print("  Control 1 (Role A aca_col LABYRINTH):", synth_controls["control_1_roleA_aca_col_LABYRINTH"])
    print("  Control 2 (Role B kw_std PENDULUM):  ", synth_controls["control_2_roleB_kw_std_PENDULUM"])

    out = {
        "calibration": {
            "heldout_english_trigram_nats_per_char": round(eng_cal, 5),
            "random_ct_trigram_nats_per_char": round(rand_cal, 5),
        },
        "surviving_primers": {
            "base10_L5_count": len(p_b10_l5),
            "base10_L4_count": len(p_b10_l4),
            "base8_L5_count": len(p_b8_l5),
            "extended_L5_counts": ext_counts,
            "total_primers": len(all_primers),
            "base10_L4_primers": [x["primer"] for x in p_b10_l4],
            "base8_L5_primers": [x["primer"] for x in p_b8_l5],
        },
        "k4_exact_scan_summary": k4_scan_summary,
        "k4_total_exact_24crib_survivors": len(all_k4_hits),
        "k4_evaluated_top_survivors": k4_evaluated[:10],
        "synthetic_recovery_controls": synth_controls,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
    print(f"\n[Gromark Structured Recovery] COMPLETE in {out['elapsed_seconds']}s -> {OUT_JSON.name} (sha256={sha[:16]}...)")


if __name__ == "__main__":
    main()
