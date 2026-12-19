"""Parity-as-a-Recovery-Constraint Suite under `experiments/east_parity_prior/`:
  1. Non-crib unknown-plaintext English discrimination test:
     Does K4's 73 non-crib parity sequence q_i = (C_i + i) mod 2 achieve higher
     constrained English bigram log-likelihood under the crib-induced parity
     partition ({B,E,H,I,O,R,S}->0, {A,C,K,L,N,T}->1) than 200 matched K4
     non-crib shuffles? Calibrated for statistical power on 24 synthetic
     alternating-parity English positives (unseen authors).
  2. Withheld-clue recovery diagnostic (BC -> ENE and ENE -> BC):
     Out-of-sample parity consistency and constrained bigram HMM Top-1/Top-5/NLL.
  3. Exact hand-executable alternating-parity key schedules over ARBITRARY 26!
     secret plaintext alphabets pi_P (Quagmire II / Keyed-PT Vigenere, Beaufort,
     Variant):
       - Progressive key K_i = k_0 + s * i (all 13 odd steps s in {1,3..25})
       - Periodic key K_i = K_{i%p} for ALL even periods p in {2,4,6,8,10,12,14,16}
         via exact residue-graph cycle consistency + injectivity check!
  4. Audit of existing repository plaintext candidates (`feedback_plaintext_audit_results.json`)
     against the crib-parity constraint.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP_ROOT = ROOT.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {ch: i for i, ch in enumerate(ALPHA)}
K4_CT = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
K4_CRIBS: list[tuple[int, str]] = (
    [(21 + i, ch) for i, ch in enumerate("EASTNORTHEAST")]
    + [(63 + i, ch) for i, ch in enumerate("BERLINCLOCK")]
)
CRIB_MAP = {pos: A2I[ch] for pos, ch in K4_CRIBS}
NON_CRIB_POS = [i for i in range(97) if i not in CRIB_MAP]

LM_PATH = EXP_ROOT / "running_key_followup" / "identification" / "lm_bigram.npz"
MANIFEST_PATH = EXP_ROOT / "running_key_followup" / "audit" / "corpus_manifest.json"


def logsumexp_1d(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not math.isfinite(m):
        return -math.inf
    return m + math.log(float(np.sum(np.exp(a - m))))


def hmm_logp_and_marginals_parity_mask(
    q_seq: np.ndarray,
    s0_set: set[int],
    s1_set: set[int],
    clamp_map: dict[int, int],
    log_pi: np.ndarray,
    log_T: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact 26-state English bigram HMM conditioned on:
      - clamp_map[i] = p (exact clamped crib letters)
      - for non-clamped i: if q_seq[i]==0 forbid s1_set; if q_seq[i]==1 forbid s0_set.
    Returns (log P(q_non_crib, cribs | English LM), posterior marginals (N, 26)).
    """
    N = len(q_seq)
    A = 26
    # Build emission log-mask (N, 26)
    emit = np.zeros((N, A), dtype=np.float64)
    for i in range(N):
        if i in clamp_map:
            emit[i, :] = -np.inf
            emit[i, clamp_map[i]] = 0.0
        else:
            forb = s1_set if q_seq[i] == 0 else s0_set
            for c in forb:
                emit[i, c] = -np.inf

    alpha = np.full((N, A), -np.inf, dtype=np.float64)
    alpha[0] = log_pi + emit[0]
    for i in range(1, N):
        # alpha[i, cur] = emit[i, cur] + logsumexp_prev(alpha[i-1, prev] + log_T[prev, cur])
        tmp = alpha[i - 1][:, None] + log_T
        m = np.max(tmp, axis=0)
        finite = np.isfinite(m)
        m_safe = np.where(finite, m, 0.0)
        with np.errstate(under="ignore"):
            s = np.sum(np.exp(tmp - m_safe[None, :]), axis=0)
        lse = np.where(finite & (s > 0.0), m_safe + np.log(np.where(s > 0.0, s, 1.0)), -np.inf)
        alpha[i] = emit[i] + lse

    log_joint = logsumexp_1d(alpha[N - 1])
    beta = np.zeros((N, A), dtype=np.float64)
    for i in range(N - 2, -1, -1):
        tmp = log_T + (emit[i + 1] + beta[i + 1])[None, :]
        m = np.max(tmp, axis=1)
        finite = np.isfinite(m)
        m_safe = np.where(finite, m, 0.0)
        with np.errstate(under="ignore"):
            s = np.sum(np.exp(tmp - m_safe[:, None]), axis=1)
        beta[i] = np.where(finite & (s > 0.0), m_safe + np.log(np.where(s > 0.0, s, 1.0)), -np.inf)

    lp = alpha + beta - log_joint
    with np.errstate(under="ignore"):
        post = np.where(np.isfinite(lp), np.exp(lp), 0.0)
    post /= post.sum(axis=1, keepdims=True)
    return log_joint, post


def test_exact_hand_executable_schedules() -> dict[str, Any]:
    """Exhaustively test hand-executable alternating-parity Quagmire II / Keyed-PT
    schedules over ALL 26! arbitrary secret plaintext alphabets pi_P:
      1. Progressive key K_i = k_0 + s * i (mod 26) for all 13 odd steps s.
      2. Even-period key K_i = K_{i % p} for p in {2, 4, 6, 8, 10, 12, 14, 16}.
    Modes:
      - Vigenere-like: C_i = (pi_P(P_i) + K_i) mod 26  (equiv to Variant via K -> -K)
      - Beaufort-like: C_i = (K_i - pi_P(P_i)) mod 26  (equiv to pi_P' = -pi_P!)
    Note: Because pi_P is an ARBITRARY bijection, Vigenere, Variant, and Beaufort
    are algebraically IDENTICAL up to replacing pi_P -> -pi_P and K -> -K!
    """
    ct_nums = [A2I[ch] for ch in K4_CT]
    cribs = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]

    # 1. Progressive key K_i = k_0 + s * i (mod 26), all 26 steps s (highlighting 13 odd steps)
    prog_results = []
    for s in range(26):
        # pi_P(P_i) - k_0 == (C_i - s * i) mod 26
        val_by_p: dict[int, set[int]] = defaultdict(set)
        for pos, p_ch in cribs:
            val_by_p[p_ch].add((ct_nums[pos] - s * pos) % 26)
        consistent = all(len(v) == 1 for v in val_by_p.values())
        injective = consistent and (len({next(iter(v)) for v in val_by_p.values()}) == len(val_by_p))
        n_conflicts = sum(len(v) - 1 for v in val_by_p.values())
        prog_results.append({
            "step_s": s,
            "is_odd_step": (s % 2 == 1),
            "consistent": consistent,
            "injective_bijection_possible": injective,
            "same_pt_conflicts": n_conflicts,
        })

    # 2. Periodic key K_i = K_{i % p} for p in {2, 4, 6, 8, 10, 12, 14, 16} (arbitrary 26! pi_P & 26^p key)
    # Same PT letter at (i, j) => K_{i%p} - K_{j%p} == C_i - C_j (mod 26)!
    by_pt: dict[int, list[int]] = defaultdict(list)
    for pos, p_ch in cribs:
        by_pt[p_ch].append(pos)

    periodic_results = []
    for p in (2, 4, 6, 8, 10, 12, 14, 16):
        # Build difference-constraint graph on nodes 0..p-1:
        # edge (u -> v) with weight w means K_v - K_u == w (mod 26)
        adj: list[list[tuple[int, int, str]]] = [[] for _ in range(p)]
        for p_ch, pos_list in by_pt.items():
            if len(pos_list) < 2:
                continue
            i0 = pos_list[0]
            for ij in pos_list[1:]:
                u, v = i0 % p, ij % p
                w = (ct_nums[ij] - ct_nums[i0]) % 26
                adj[u].append((v, w, f"{ALPHA[p_ch]}({i0},{ij})"))
                adj[v].append((u, (-w) % 26, f"{ALPHA[p_ch]}({ij},{i0})"))

        # BFS per component to check exact mod-26 cycle consistency
        k_val: list[int | None] = [None] * p
        comp_id: list[int] = [-1] * p
        consistent = True
        conflict_edge = None
        n_comps = 0
        for start in range(p):
            if k_val[start] is not None:
                continue
            k_val[start] = 0
            comp_id[start] = n_comps
            q = [start]
            while q and consistent:
                u = q.pop(0)
                for v, w, desc in adj[u]:
                    exp_v = (k_val[u] + w) % 26
                    if k_val[v] is None:
                        k_val[v] = exp_v
                        comp_id[v] = n_comps
                        q.append(v)
                    elif k_val[v] != exp_v:
                        consistent = False
                        conflict_edge = {
                            "edge": desc,
                            "expected_mod26": exp_v,
                            "existing_mod26": k_val[v],
                        }
                        break
            n_comps += 1

        # If consistent AND single component (n_comps == 1), check injectivity of pi_P on 13 crib letters!
        injective_checked = None
        parity_alternating = None
        if consistent and n_comps == 1:
            pi_vals = {}
            for pos, p_ch in cribs:
                pv = (ct_nums[pos] - k_val[pos % p]) % 26
                if p_ch in pi_vals:
                    assert pi_vals[p_ch] == pv
                pi_vals[p_ch] = pv
            injective_checked = (len(set(pi_vals.values())) == len(pi_vals))
            parity_alternating = all(((k_val[r] - k_val[0]) % 2) == (r % 2) for r in range(p))

        periodic_results.append({
            "period_p": p,
            "n_connected_components": n_comps,
            "cycle_consistent_over_all_26fact_piP": consistent,
            "injective_if_1comp": injective_checked,
            "alternating_parity_if_1comp": parity_alternating,
            "conflict_witness": conflict_edge,
        })

    return {
        "progressive_key_all_26_steps": {
            "n_consistent": sum(1 for r in prog_results if r["consistent"]),
            "n_injective": sum(1 for r in prog_results if r["injective_bijection_possible"]),
            "min_conflicts_odd_steps": min(r["same_pt_conflicts"] for r in prog_results if r["is_odd_step"]),
            "odd_steps_detail": [r for r in prog_results if r["is_odd_step"]],
        },
        "periodic_quagmire2_arbitrary_26fact_piP": periodic_results,
    }


def audit_repo_candidates(s0_set: set[int], s1_set: set[int], q_k4: np.ndarray) -> dict[str, Any]:
    """Filter any 97-char plaintext candidates in `experiments/feedback_plaintext_audit_results.json`
    against the exact crib-parity constraint."""
    p = EXP_ROOT / "feedback_plaintext_audit_results.json"
    if not p.exists():
        return {"found_file": False}
    data = json.loads(p.read_text(encoding="utf-8"))
    # Recursively collect any 97-char A-Z strings
    cands: list[tuple[str, str]] = []

    def walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                walk(v, f"{path}[{idx}]")
        elif isinstance(obj, str) and len(obj) == 97 and obj.isalpha() and obj.isupper() and obj != K4_CT:
            cands.append((path, obj))

    walk(data)
    surviving = 0
    details = []
    for path, pt_str in cands:
        # Check violations on the 13 known-parity letters (s0_set -> q=0, s1_set -> q=1)
        viol = 0
        checked = 0
        for i in NON_CRIB_POS:
            ch = A2I[pt_str[i]]
            if ch in s0_set:
                checked += 1
                if q_k4[i] != 0:
                    viol += 1
            elif ch in s1_set:
                checked += 1
                if q_k4[i] != 1:
                    viol += 1
        if viol == 0:
            surviving += 1
        details.append({"path": path, "non_crib_checked": checked, "parity_violations": viol})
    return {
        "found_file": True,
        "n_97char_candidates_found": len(cands),
        "n_surviving_zero_violations": surviving,
        "sample_details": details[:10],
    }


def main() -> None:
    t0 = time.perf_counter()
    lm = np.load(LM_PATH)
    log_pi, log_T = lm["log_pi"], lm["log_T"]

    ct_k4 = np.array([A2I[ch] for ch in K4_CT], dtype=np.int32)
    q_k4 = ((ct_k4 + np.arange(97)) & 1).astype(np.int32)

    # Exact crib-induced parity sets on K4
    s0_all = {A2I[ch] for pos, ch in K4_CRIBS if q_k4[pos] == 0}
    s1_all = {A2I[ch] for pos, ch in K4_CRIBS if q_k4[pos] == 1}
    assert len(s0_all & s1_all) == 0 and len(s0_all) == 7 and len(s1_all) == 6

    # 1. Non-crib English discrimination test (Real K4 vs 200 matched non-crib shuffles + 24 synthetic positives)
    k4_lp, _ = hmm_logp_and_marginals_parity_mask(q_k4, s0_all, s1_all, CRIB_MAP, log_pi, log_T)

    rng = np.random.default_rng(20261207 + 555)
    shuf_lps = []
    non_crib_ct = ct_k4[NON_CRIB_POS].copy()
    for _ in range(200):
        sh = ct_k4.copy()
        perm_nc = rng.permutation(non_crib_ct)
        for idx, pos in enumerate(NON_CRIB_POS):
            sh[pos] = perm_nc[idx]
        q_sh = ((sh + np.arange(97)) & 1).astype(np.int32)
        lp_sh, _ = hmm_logp_and_marginals_parity_mask(q_sh, s0_all, s1_all, CRIB_MAP, log_pi, log_T)
        shuf_lps.append(lp_sh)

    ge_shuf = sum(1 for x in shuf_lps if x >= k4_lp - 1e-12)
    p_noncrib = (ge_shuf + 1) / (len(shuf_lps) + 1)
    z_noncrib = (k4_lp - float(np.mean(shuf_lps))) / float(np.std(shuf_lps, ddof=1))

    # Power calibration on 24 unseen-author synthetic alternating-parity English positives!
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pos_z_scores = []
    pos_p_lt_005 = 0
    for c_idx in range(24):
        txt = Path(manifest["test_pt"][c_idx]["alpha_path"]).read_text(encoding="ascii").strip()
        start = int(len(txt) * 0.61) + c_idx * 13
        pt_s = txt[start : start + 97]
        pt_s = pt_s[:21] + "EASTNORTHEAST" + pt_s[34:63] + "BERLINCLOCK" + pt_s[74:]
        # Build a true balanced parity map consistent with s0_all/s1_all
        unseen_l = [c for c in range(26) if c not in s0_all and c not in s1_all]
        rng.shuffle(unseen_l)
        f_map = {}
        for c in s0_all:
            f_map[c] = 0
        for c in s1_all:
            f_map[c] = 1
        for c in unseen_l[:6]:
            f_map[c] = 0
        for c in unseen_l[6:]:
            f_map[c] = 1
        q_pos = np.array([f_map[A2I[ch]] for ch in pt_s], dtype=np.int32)
        lp_pos, _ = hmm_logp_and_marginals_parity_mask(q_pos, s0_all, s1_all, CRIB_MAP, log_pi, log_T)
        z_p = (lp_pos - float(np.mean(shuf_lps))) / float(np.std(shuf_lps, ddof=1))
        pos_z_scores.append(z_p)
        if lp_pos > float(np.quantile(shuf_lps, 0.95)):
            pos_p_lt_005 += 1

    # 2. Withheld-clue recovery diagnostic (BC -> ENE and ENE -> BC)
    bc_clamp = {63 + i: A2I[ch] for i, ch in enumerate("BERLINCLOCK")}
    ene_clamp = {21 + i: A2I[ch] for i, ch in enumerate("EASTNORTHEAST")}
    s0_bc = {ch for pos, ch in bc_clamp.items() if q_k4[pos] == 0}
    s1_bc = {ch for pos, ch in bc_clamp.items() if q_k4[pos] == 1}
    s0_ene = {ch for pos, ch in ene_clamp.items() if q_k4[pos] == 0}
    s1_ene = {ch for pos, ch in ene_clamp.items() if q_k4[pos] == 1}

    def eval_withheld(post: np.ndarray, target_map: dict[int, int]) -> dict[str, Any]:
        top1 = top5 = 0
        nlls = []
        for pos, t_ch in sorted(target_map.items()):
            pr = post[pos]
            if int(np.argmax(pr)) == t_ch:
                top1 += 1
            if t_ch in set(np.argsort(pr)[-5:].tolist()):
                top5 += 1
            nlls.append(-math.log(max(float(pr[t_ch]), 1e-15)))
        n = len(target_map)
        return {"n": n, "top1": round(top1 / n, 4), "top5": round(top5 / n, 4), "nll_nats": round(float(np.mean(nlls)), 4)}

    _, post_bc_to_ene_par = hmm_logp_and_marginals_parity_mask(q_k4, s0_bc, s1_bc, bc_clamp, log_pi, log_T)
    _, post_bc_to_ene_unc = hmm_logp_and_marginals_parity_mask(q_k4, set(), set(), bc_clamp, log_pi, log_T)
    _, post_ene_to_bc_par = hmm_logp_and_marginals_parity_mask(q_k4, s0_ene, s1_ene, ene_clamp, log_pi, log_T)
    _, post_ene_to_bc_unc = hmm_logp_and_marginals_parity_mask(q_k4, set(), set(), ene_clamp, log_pi, log_T)

    # 3. Hand-executable alternating-parity schedules
    sched_res = test_exact_hand_executable_schedules()

    # 4. Existing repo candidates filter
    repo_audit = audit_repo_candidates(s0_all, s1_all, q_k4)

    out = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": round(time.perf_counter() - t0, 2),
        "crib_induced_parity_partition": {
            "S0_q_eq_0": sorted(ALPHA[c] for c in s0_all),
            "S1_q_eq_1": sorted(ALPHA[c] for c in s1_all),
        },
        "non_crib_english_discrimination": {
            "k4_logp_nats": round(k4_lp, 3),
            "shuffles_200_mean_nats": round(float(np.mean(shuf_lps)), 3),
            "shuffles_200_sd_nats": round(float(np.std(shuf_lps, ddof=1)), 3),
            "k4_z_score": round(z_noncrib, 3),
            "k4_ge_count": f"{ge_shuf}/200",
            "k4_emp_p": round(p_noncrib, 4),
            "synthetic_24_positives_power_at_p005": f"{pos_p_lt_005}/24",
            "synthetic_24_positives_mean_z": round(float(np.mean(pos_z_scores)), 3),
            "synthetic_24_positives_min_z": round(float(np.min(pos_z_scores)), 3),
        },
        "withheld_clue_recovery": {
            "BC_to_ENE_with_parity": eval_withheld(post_bc_to_ene_par, ene_clamp),
            "BC_to_ENE_unconstrained_LM": eval_withheld(post_bc_to_ene_unc, ene_clamp),
            "ENE_to_BC_with_parity": eval_withheld(post_ene_to_bc_par, bc_clamp),
            "ENE_to_BC_unconstrained_LM": eval_withheld(post_ene_to_bc_unc, bc_clamp),
        },
        "hand_executable_schedules": sched_res,
        "repo_candidates_filter": repo_audit,
    }
    out_path = RESULTS_DIR / "parity_recovery_and_discrimination.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE recovery & discrimination suite in {out['total_compute_sec']}s!")
    print("\n=== NON-CRIB ENGLISH DISCRIMINATION (K4 vs 200 shuffles vs 24 synthetic positives) ===")
    print(json.dumps(out["non_crib_english_discrimination"], indent=2))
    print("\n=== WITHHELD CLUE RECOVERY ===")
    print(json.dumps(out["withheld_clue_recovery"], indent=2))
    print("\n=== HAND-EXECUTABLE SCHEDULES (Quagmire II / arbitrary 26! pi_P) ===")
    print("Progressive:", {k: v for k, v in sched_res["progressive_key_all_26_steps"].items() if k != "odd_steps_detail"})
    for r in sched_res["periodic_quagmire2_arbitrary_26fact_piP"]:
        print(" ", r)
    print("\n=== REPO CANDIDATES FILTER ===")
    print(json.dumps(repo_audit, indent=2))


if __name__ == "__main__":
    main()
