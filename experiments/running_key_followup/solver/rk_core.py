#!/usr/bin/env python3
"""Core operators, language model, and scoring utilities for K4 running-key analysis.

Reuses proven repository constants and operators from `k4.data`, `k4.ciphers`,
`k4.k123`, and `experiments.carter_rk_routes.routes`.
Strictly caps BLAS/OpenMP threads to <= 2.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.ciphers import (
    beaufort_decrypt,
    recover_key_stream,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
ALPHA_IDX: dict[str, dict[str, int]] = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}
# Conversion tables between STD index (0..25, i.e., ord(ch)-65) and alphabet index
STD_TO_ALPHA: dict[str, np.ndarray] = {
    name: np.array([ALPHA_IDX[name][ch] for ch in STD_ALPHABET], dtype=np.int16)
    for name in ALPHABETS
}
ALPHA_TO_STD: dict[str, np.ndarray] = {
    name: np.array([ord(ch) - 65 for ch in alpha], dtype=np.int16)
    for name, alpha in ALPHABETS.items()
}

# All 4 signed linear conventions in Z_26:
#   vig:      C = (P + K + d) mod 26   <=> P = (C - K - d) mod 26,  K = (C - P - d) mod 26
#   beau:     C = (K - P + d) mod 26   <=> P = (K - C + d) mod 26,  K = (C + P - d) mod 26
#   var:      C = (P - K + d) mod 26   <=> P = (C + K - d) mod 26,  K = (P - C + d) mod 26
#   neg_beau: C = (-P - K + d) mod 26  <=> P = (-C - K + d) mod 26, K = (-C - P + d) mod 26
MODES: tuple[str, ...] = ("vig", "beau", "var", "neg_beau")

LOG2_26: float = math.log2(26.0)
LN_2: float = math.log(2.0)

# Crib definitions (0-based)
BC_START, BC_END = 63, 74
BC_PT = CRIBS[63]  # BERLINCLOCK (len 11)
BC_CT = K4_CIPHERTEXT[BC_START:BC_END]  # NYPVTTMZFPK

ENE_START, ENE_END = 21, 34
ENE_PT = CRIBS[21]  # EASTNORTHEAST (len 13)
ENE_CT = K4_CIPHERTEXT[ENE_START:ENE_END]  # FLRVQQPRNGKSS

EAST1_SLICE = slice(21, 25)  # EAST
EAST2_SLICE = slice(30, 34)  # EAST

assert BC_PT == "BERLINCLOCK" and len(BC_PT) == 11
assert ENE_PT == "EASTNORTHEAST" and len(ENE_PT) == 13
assert ENE_PT[0:4] == "EAST" and ENE_PT[9:13] == "EAST"


def text_to_std(text: str) -> np.ndarray:
    """Convert uppercase A-Z string to uint8 array in 0..25."""
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8) - 65


def std_to_text(arr: np.ndarray) -> str:
    """Convert 0..25 integer array to uppercase A-Z string."""
    return (np.asarray(arr, dtype=np.uint8) + 65).tobytes().decode("ascii")


def encrypt_signed(
    pt_std: np.ndarray,
    key_std: np.ndarray,
    alpha_name: str,
    mode: str,
    delta: int = 0,
) -> np.ndarray:
    """Encrypt STD-indexed plaintext with STD-indexed key, returning STD-indexed ciphertext."""
    s2a = STD_TO_ALPHA[alpha_name]
    a2s = ALPHA_TO_STD[alpha_name]
    p = s2a[pt_std].astype(np.int16)
    k = s2a[key_std].astype(np.int16)
    if mode == "vig":
        c = (p + k + delta) % 26
    elif mode == "beau":
        c = (k - p + delta) % 26
    elif mode == "var":
        c = (p - k + delta) % 26
    elif mode == "neg_beau":
        c = (-p - k + delta) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return a2s[c].astype(np.uint8)


def decrypt_signed(
    ct_std: np.ndarray,
    key_std: np.ndarray,
    alpha_name: str,
    mode: str,
    delta: int = 0,
) -> np.ndarray:
    """Decrypt STD-indexed ciphertext with STD-indexed key, returning STD-indexed plaintext."""
    s2a = STD_TO_ALPHA[alpha_name]
    a2s = ALPHA_TO_STD[alpha_name]
    c = s2a[ct_std].astype(np.int16)
    k = s2a[key_std].astype(np.int16)
    if mode == "vig":
        p = (c - k - delta) % 26
    elif mode == "beau":
        p = (k - c + delta) % 26
    elif mode == "var":
        p = (c + k - delta) % 26
    elif mode == "neg_beau":
        p = (-c - k + delta) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return a2s[p].astype(np.uint8)


def recover_key_signed(
    ct_std: np.ndarray,
    pt_std: np.ndarray,
    alpha_name: str,
    mode: str,
    delta: int = 0,
) -> np.ndarray:
    """Recover STD-indexed implied key letters from aligned CT and PT."""
    s2a = STD_TO_ALPHA[alpha_name]
    a2s = ALPHA_TO_STD[alpha_name]
    c = s2a[ct_std].astype(np.int16)
    p = s2a[pt_std].astype(np.int16)
    if mode == "vig":
        k = (c - p - delta) % 26
    elif mode == "beau":
        k = (c + p - delta) % 26
    elif mode == "var":
        k = (p - c + delta) % 26
    elif mode == "neg_beau":
        k = (-c - p + delta) % 26
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return a2s[k].astype(np.uint8)


def verify_operators() -> None:
    """Assert exact agreement with k4.ciphers and roundtrip consistency across all modes/deltas."""
    rng = np.random.default_rng(12345)
    pt = rng.integers(0, 26, size=97, dtype=np.uint8)
    key = rng.integers(0, 26, size=97, dtype=np.uint8)
    pt_str = std_to_text(pt)
    key_str = std_to_text(key)

    for alpha_name, alpha in ALPHABETS.items():
        for mode in MODES:
            for delta in (0, 1, 7, 13, 25):
                ct = encrypt_signed(pt, key, alpha_name, mode, delta)
                pt_rec = decrypt_signed(ct, key, alpha_name, mode, delta)
                key_rec = recover_key_signed(ct, pt, alpha_name, mode, delta)
                assert np.array_equal(pt_rec, pt), f"Decrypt mismatch {alpha_name}/{mode}/{delta}"
                assert np.array_equal(key_rec, key), f"Recover mismatch {alpha_name}/{mode}/{delta}"

        # Cross-check against k4.ciphers at delta=0
        ct_vig = vigenere_encrypt(pt_str, key_str, alpha)
        assert std_to_text(encrypt_signed(pt, key, alpha_name, "vig", 0)) == ct_vig
        assert vigenere_decrypt(ct_vig, key_str, alpha) == pt_str
        assert recover_key_stream(ct_vig, pt_str, alpha, "vigenere") == key_str

        ct_beau = std_to_text(encrypt_signed(pt, key, alpha_name, "beau", 0))
        assert beaufort_decrypt(ct_beau, key_str, alpha) == pt_str
        assert recover_key_stream(ct_beau, pt_str, alpha, "beaufort") == key_str

        ct_var = std_to_text(encrypt_signed(pt, key, alpha_name, "var", 0))
        assert variant_beaufort_decrypt(ct_var, key_str, alpha) == pt_str
        assert recover_key_stream(ct_var, pt_str, alpha, "variant") == key_str


class CharNGramLM:
    """Hierarchical Dirichlet-interpolated character n-gram language model (orders 1..4).

    Produces exact normalized probability distributions P(c | context) over A..Z (0..25),
    and scores strings by average log2 likelihood ratio vs uniform (bits/char):
        LLR_n(k) = (1/L) * sum_t [ log2(P_n(k_t | ctx_t)) + log2(26) ]
    so uniform random has expected LLR = 0.0 bits/char and positive values favor English.
    """

    def __init__(
        self,
        alpha1: float = 0.5,
        lam2: float = 1.0,
        lam3: float = 2.0,
        lam4: float = 4.0,
    ) -> None:
        self.alpha1 = alpha1
        self.lam2 = lam2
        self.lam3 = lam3
        self.lam4 = lam4
        self.p1: np.ndarray | None = None
        self.p2: np.ndarray | None = None
        self.p3: np.ndarray | None = None
        self.p4: np.ndarray | None = None
        self.llr1: np.ndarray | None = None
        self.llr2: np.ndarray | None = None
        self.llr3: np.ndarray | None = None
        self.llr4: np.ndarray | None = None
        self.total_chars: int = 0

    def fit_texts(self, texts: list[str]) -> "CharNGramLM":
        c1 = np.zeros(26, dtype=np.float64)
        c2 = np.zeros((26, 26), dtype=np.float64)
        c3 = np.zeros((26, 26, 26), dtype=np.float64)
        c4 = np.zeros((26, 26, 26, 26), dtype=np.float64)
        total = 0

        for txt in texts:
            arr = text_to_std(txt).astype(np.int32)
            n = len(arr)
            total += n
            if n >= 1:
                c1 += np.bincount(arr, minlength=26)
            if n >= 2:
                idx2 = arr[:-1] * 26 + arr[1:]
                c2 += np.bincount(idx2, minlength=26 * 26).reshape(26, 26)
            if n >= 3:
                idx3 = (arr[:-2] * 26 + arr[1:-1]) * 26 + arr[2:]
                c3 += np.bincount(idx3, minlength=26**3).reshape(26, 26, 26)
            if n >= 4:
                idx4 = ((arr[:-3] * 26 + arr[1:-2]) * 26 + arr[2:-1]) * 26 + arr[3:]
                c4 += np.bincount(idx4, minlength=26**4).reshape(26, 26, 26, 26)

        self.total_chars = total
        self.p1 = (c1 + self.alpha1) / (c1.sum() + 26.0 * self.alpha1)
        self.p2 = (c2 + self.lam2 * self.p1[None, :]) / (c2.sum(axis=-1, keepdims=True) + self.lam2)
        self.p3 = (c3 + self.lam3 * self.p2[None, :, :]) / (c3.sum(axis=-1, keepdims=True) + self.lam3)
        self.p4 = (c4 + self.lam4 * self.p3[None, :, :, :]) / (c4.sum(axis=-1, keepdims=True) + self.lam4)

        # Verify exact probability normalization
        assert np.allclose(self.p1.sum(), 1.0, atol=1e-12)
        assert np.allclose(self.p2.sum(axis=-1), 1.0, atol=1e-12)
        assert np.allclose(self.p3.sum(axis=-1), 1.0, atol=1e-12)
        assert np.allclose(self.p4.sum(axis=-1), 1.0, atol=1e-12)

        self.llr1 = np.log2(self.p1) + LOG2_26
        self.llr2 = np.log2(self.p2) + LOG2_26
        self.llr3 = np.log2(self.p3) + LOG2_26
        self.llr4 = np.log2(self.p4) + LOG2_26
        return self

    def score_batch_contiguous(self, seqs: np.ndarray, order: int = 4) -> np.ndarray:
        """Score a batch of contiguous sequences of shape (B, L) in bits/char LLR."""
        arr = np.asarray(seqs, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        B, L = arr.shape
        total = np.zeros(B, dtype=np.float64)
        if L == 0:
            return total
        total += self.llr1[arr[:, 0]]
        if L >= 2:
            if order >= 2:
                total += self.llr2[arr[:, 0], arr[:, 1]]
            else:
                total += self.llr1[arr[:, 1]]
        if L >= 3:
            if order >= 3:
                total += self.llr3[arr[:, 0], arr[:, 1], arr[:, 2]]
            elif order == 2:
                total += self.llr2[arr[:, 1], arr[:, 2]]
            else:
                total += self.llr1[arr[:, 2]]
        if L >= 4:
            if order >= 4:
                total += self.llr4[arr[:, :-3], arr[:, 1:-2], arr[:, 2:-1], arr[:, 3:]].sum(axis=1)
            elif order == 3:
                total += self.llr3[arr[:, 1:-2], arr[:, 2:-1], arr[:, 3:]].sum(axis=1)
            elif order == 2:
                total += self.llr2[arr[:, 2:-1], arr[:, 3:]].sum(axis=1)
            else:
                total += self.llr1[arr[:, 3:]].sum(axis=1)
        return total / float(L)

    def score_contiguous(self, seq: np.ndarray | str, order: int = 4) -> float:
        arr = text_to_std(seq) if isinstance(seq, str) else np.asarray(seq, dtype=np.int32)
        return float(self.score_batch_contiguous(arr[None, :], order=order)[0])

    def score_batch_indexed(
        self,
        seqs: np.ndarray,
        k_positions: np.ndarray | list[int],
        order: int = 4,
    ) -> np.ndarray:
        """Score batch (B, L) where column m sits at running-key index k_positions[m].

        Sorts by k_positions, partitions into maximal contiguous runs in the running key,
        and sums LLR across runs using only genuinely adjacent left context.
        """
        arr = np.asarray(seqs, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        B, L = arr.shape
        kp = np.asarray(k_positions, dtype=np.int32)
        assert len(kp) == L
        sort_idx = np.argsort(kp)
        kp_sorted = kp[sort_idx]
        arr_sorted = arr[:, sort_idx]

        # Identify maximal contiguous runs
        total = np.zeros(B, dtype=np.float64)
        run_start = 0
        for i in range(1, L + 1):
            if i == L or kp_sorted[i] != kp_sorted[i - 1] + 1:
                run = arr_sorted[:, run_start:i]
                run_len = i - run_start
                total += self.score_batch_contiguous(run, order=order) * float(run_len)
                run_start = i
        return total / float(L)

    def next_char_probs(self, prefix: np.ndarray, order: int = 4) -> np.ndarray:
        """Return probability vector P(next_char | prefix) of shape (26,)."""
        m = len(prefix)
        if m == 0 or order == 1:
            return self.p1.copy()
        if m == 1 or order == 2:
            return self.p2[int(prefix[-1])].copy()
        if m == 2 or order == 3:
            return self.p3[int(prefix[-2]), int(prefix[-1])].copy()
        return self.p4[int(prefix[-3]), int(prefix[-2]), int(prefix[-1])].copy()

    def causal_predict_plaintext(
        self,
        ct_seg: np.ndarray,
        pt_true: np.ndarray,
        alpha_name: str,
        mode: str,
        delta: int = 0,
        prefix_len: int = 4,
        order: int = 4,
        taus: tuple[float, ...] = (0.20, 0.35, 0.50),
    ) -> dict[str, Any]:
        """Causal intra-segment plaintext prediction given true prefix of length `prefix_len`.

        At each step t >= prefix_len, uses ONLY the true implied key prefix K[0..t-1]
        to predict K[t] via P_LM(K[t] | K[0..t-1]), maps that distribution bijectively
        through C[t] to P(P[t] | K[0..t-1], C[t]), and applies selective abstention
        at each confidence threshold tau.
        """
        k_true = recover_key_signed(ct_seg, pt_true, alpha_name, mode, delta)
        L = len(ct_seg)
        steps = list(range(prefix_len, L))
        all_keys = np.arange(26, dtype=np.uint8)

        per_step: list[dict[str, Any]] = []
        top1_hits = 0
        top5_hits = 0
        log_loss_bits = 0.0

        for t in steps:
            k_probs = self.next_char_probs(k_true[:t], order=order)
            # Map each candidate key k in 0..25 to candidate plaintext p
            c_rep = np.full(26, int(ct_seg[t]), dtype=np.uint8)
            p_for_k = decrypt_signed(c_rep, all_keys, alpha_name, mode, delta)
            p_probs = np.zeros(26, dtype=np.float64)
            p_probs[p_for_k] = k_probs

            true_p = int(pt_true[t])
            pred_p = int(np.argmax(p_probs))
            max_prob = float(p_probs[pred_p])
            true_prob = float(p_probs[true_p])
            rank = int(np.sum(p_probs > true_prob)) + 1

            top1_hits += int(pred_p == true_p)
            top5_hits += int(rank <= 5)
            log_loss_bits += -math.log2(max(true_prob, 1e-15))
            per_step.append({
                "offset": t,
                "true_pt": chr(true_p + 65),
                "pred_pt": chr(pred_p + 65),
                "max_prob": round(max_prob, 5),
                "true_prob": round(true_prob, 5),
                "rank": rank,
            })

        n_steps = len(steps)
        selective: dict[str, Any] = {}
        for tau in taus:
            called = [s for s in per_step if s["max_prob"] >= tau]
            n_called = len(called)
            n_correct = sum(1 for s in called if s["pred_pt"] == s["true_pt"])
            selective[f"tau_{tau:.2f}"] = {
                "tau": tau,
                "called": n_called,
                "abstained": n_steps - n_called,
                "abstention_rate": round((n_steps - n_called) / n_steps, 4) if n_steps else 1.0,
                "correct": n_correct,
                "selective_accuracy": round(n_correct / n_called, 4) if n_called else None,
            }

        return {
            "n_steps": n_steps,
            "top1_hits": top1_hits,
            "top1_rate": round(top1_hits / n_steps, 4) if n_steps else 0.0,
            "top5_hits": top5_hits,
            "top5_rate": round(top5_hits / n_steps, 4) if n_steps else 0.0,
            "mean_log_loss_bits": round(log_loss_bits / n_steps, 4) if n_steps else 0.0,
            "selective": selective,
            "steps": per_step,
        }


def load_split_texts(manifest_path: Path, split: str) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    texts: list[str] = []
    for book in manifest["splits"][split]["books"]:
        texts.append(Path(book["alpha_file"]).read_text(encoding="ascii"))
    return texts


def sample_disjoint_passages(
    texts: list[str],
    n_samples: int,
    length: int,
    seed: int,
    stride: int = 120,
) -> np.ndarray:
    """Sample `n_samples` non-overlapping passages of length `length` from `texts`."""
    rng = np.random.default_rng(seed)
    candidates: list[tuple[int, int]] = []
    for bi, txt in enumerate(texts):
        for start in range(0, len(txt) - length + 1, stride):
            candidates.append((bi, start))
    assert len(candidates) >= n_samples, f"Only {len(candidates)} disjoint slots < {n_samples}"
    chosen_idx = rng.choice(len(candidates), size=n_samples, replace=False)
    out = np.empty((n_samples, length), dtype=np.uint8)
    arrs = [text_to_std(t) for t in texts]
    for i, cidx in enumerate(chosen_idx):
        bi, start = candidates[int(cidx)]
        out[i] = arrs[bi][start : start + length]
    return out


if __name__ == "__main__":
    verify_operators()
    print("rk_core.verify_operators() PASSED.")
