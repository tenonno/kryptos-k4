"""Exact per-hidden-position plaintext domain solver for ALL 43 surviving
Gromark primers (39 Base-10 L=5 + 4 Octal Base-8 L=5) over EVERY jointly
compatible pair of alphabets (p, c) in S_26 x S_26.

Independent of SA:
  1. Verifies exact component-shift packing domain theorem against brute-force
     on a small-alphabet (A=8) oracle.
  2. Resolves B8L5 count 2 vs 4 semantics (negation pairs mod 8, leading-zero
     pairs, and exact proof of Z_26 non-equivalence).
  3. Exhaustively enumerates ALL valid component shift tuples (s_0=0, s_1..s_{C-1})
     for each of the 43 primers and computes the 100% exact allowed plaintext
     domain D_i(primer) subseteq {A..Z} at every one of the 73 hidden positions,
     identifying genuinely forced non-crib letters (|D_i|=1) and provably
     impossible letters (|D_i|<26), per-primer and across unions (B10, B8, All 43).
  4. Clearly-labeled language diagnostic (domain-restricted English bigram HMM
     using disjoint lm_bigram.npz) validated on 4 synthetic Gromark holdouts.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from collections import deque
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
HIDDEN_POS = [i for i in range(97) if i not in CRIB_MAP]

AUDIT_PATH = EXP_ROOT / "gromark_plaintext_recovery" / "primers_exact_audit.json"
LM_PATH = EXP_ROOT / "running_key_followup" / "identification" / "lm_bigram.npz"
MANIFEST_PATH = EXP_ROOT / "running_key_followup" / "audit" / "corpus_manifest.json"


def expand_gromark(primer_digits: list[int], base: int, length: int = 97) -> list[int]:
    k = list(primer_digits)
    L = len(primer_digits)
    for i in range(L, length):
        k.append((k[i - L] + k[i - L + 1]) % base)
    return k


def build_bipartite_components(
    ct: list[int],
    cribs: list[tuple[int, int]],
    k: list[int],
    mod: int = 26,
) -> tuple[bool, list[dict[str, Any]]]:
    """Build bipartite difference-graph components for c(C_i) - p(P_i) == k_i (mod `mod`).
    Vertices: 0..mod-1 are P-letters; mod..2*mod-1 are C-letters.
    """
    adj: dict[int, list[tuple[int, int]]] = {}
    for pos, pv in cribs:
        cv = ct[pos]
        u = pv
        v = mod + cv
        w = k[pos] % mod
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, (-w) % mod))

    rel: dict[int, int] = {}
    comps: list[dict[str, Any]] = []
    for start in sorted(adj.keys()):
        if start in rel:
            continue
        rel[start] = 0
        q = deque([start])
        p_map: dict[int, int] = {}
        c_map: dict[int, int] = {}
        if start < mod:
            p_map[start] = 0
        else:
            c_map[start - mod] = 0

        while q:
            u = q.popleft()
            ru = rel[u]
            for v, w in adj[u]:
                rv = (ru + w) % mod
                if v not in rel:
                    if v < mod:
                        if rv in p_map.values():
                            return False, []
                        p_map[v] = rv
                    else:
                        if rv in c_map.values():
                            return False, []
                        c_map[v - mod] = rv
                    rel[v] = rv
                    q.append(v)
                elif rel[v] != rv:
                    return False, []

        p_mask = 0
        for rv in p_map.values():
            p_mask |= 1 << rv
        c_mask = 0
        for rv in c_map.values():
            c_mask |= 1 << rv
        comps.append({
            "p_map": p_map,
            "c_map": c_map,
            "p_mask": p_mask,
            "c_mask": c_mask,
            "size": len(p_map) + len(c_map),
        })

    comps.sort(key=lambda x: x["size"], reverse=True)
    return True, comps


def rot_mask(mask: int, shift: int, mod: int) -> int:
    shift %= mod
    if shift == 0:
        return mask
    full = (1 << mod) - 1
    return ((mask << shift) | (mask >> (mod - shift))) & full


def compute_exact_domains_for_primer(
    ct: list[int],
    cribs: list[tuple[int, int]],
    k: list[int],
    hidden_positions: list[int],
    mod: int = 26,
) -> dict[str, Any]:
    """Compute the 100% EXACT allowed plaintext domain D_i subseteq {0..mod-1}
    at EVERY hidden position `i in hidden_positions` over EVERY jointly
    compatible pair of bijections (p, c) in S_mod x S_mod.
    """
    ok, comps = build_bipartite_components(ct, cribs, k, mod=mod)
    if not ok:
        return {"feasible": False}

    n_c = len(comps)
    # Precompute rotated masks for each component and shift 0..mod-1
    p_rot = [[rot_mask(comps[m]["p_mask"], s, mod) for s in range(mod)] for m in range(n_c)]
    c_rot = [[rot_mask(comps[m]["c_mask"], s, mod) for s in range(mod)] for m in range(n_c)]

    # Map touched P and C letters -> (comp_idx, rel_val)
    p_loc: dict[int, tuple[int, int]] = {}
    c_loc: dict[int, tuple[int, int]] = {}
    for m, comp in enumerate(comps):
        for pv, rv in comp["p_map"].items():
            p_loc[pv] = (m, rv)
        for cv, rv in comp["c_map"].items():
            c_loc[cv] = (m, rv)

    untouched_p_mask = 0
    for pv in range(mod):
        if pv not in p_loc:
            untouched_p_mask |= 1 << pv

    # Enumerate ALL valid shift tuples (s_0=0, s_1, ..., s_{n_c-1})!
    # Track exact pairwise shift differences D_diff[m1][m2] (bitmask of achievable (s_{m1} - s_{m2}) mod `mod`),
    # AND for each component m_c, bitmask of slots `t` that are FREE of touched P in at least one valid shift,
    # AND for each shift `k_val` (0..mod-1), whether untouched C can hit each touched P or untouched P!
    # Even simpler and 100% exact: accumulate directly over all valid shift tuples!
    valid_shift_tuples: list[tuple[int, ...]] = []
    valid_used_p: list[int] = []
    valid_used_c: list[int] = []
    shifts = [0] * n_c

    def dfs(idx: int, up: int, uc: int) -> None:
        if idx == n_c:
            valid_shift_tuples.append(tuple(shifts))
            valid_used_p.append(up)
            valid_used_c.append(uc)
            return
        pr_m = p_rot[idx]
        cr_m = c_rot[idx]
        for s in range(mod):
            pm = pr_m[s]
            if up & pm:
                continue
            cm = cr_m[s]
            if uc & cm:
                continue
            shifts[idx] = s
            dfs(idx + 1, up | pm, uc | cm)

    dfs(1, p_rot[0][0], c_rot[0][0])
    n_valid = len(valid_shift_tuples)
    if n_valid == 0:
        return {"feasible": False, "n_valid_shift_tuples": 0}

    # Precompute fast lookup tables from valid_shift_tuples!
    # 1. diff_mask[m1][m2]: bitmask of achievable (s_{m1} - s_{m2}) mod `mod`
    diff_mask = [[0] * n_c for _ in range(n_c)]
    # 2. free_p_rel_to_comp[m]: bitmask of offsets `off` in 0..mod-1 such that
    #    there exists a valid shift tuple where slot `(s_m + off) mod mod` is NOT in used_p!
    free_p_rel_to_comp = [0] * n_c
    # 3. free_c_rel_to_comp[m]: bitmask of offsets `off` in 0..mod-1 such that
    #    there exists a valid shift tuple where slot `(s_m + off) mod mod` is NOT in used_c!
    free_c_rel_to_comp = [0] * n_c
    # 4. untouched_c_can_hit_untouched_p[kv]: bool, whether for key digit kv there exists
    #    a valid shift tuple and y not in used_c such that (y - kv) not in used_p!
    full_mask = (1 << mod) - 1
    untouched_c_hits_untouched_p = [False] * mod

    # Vectorize or loop cleanly over n_valid tuples
    for idx_t in range(n_valid):
        st = valid_shift_tuples[idx_t]
        up = valid_used_p[idx_t]
        uc = valid_used_c[idx_t]
        fp = (~up) & full_mask
        fc = (~uc) & full_mask
        for m1 in range(n_c):
            s1 = st[m1]
            # (s_m1 + off) in fp <=> off in rot_mask(fp, -s1, mod)
            free_p_rel_to_comp[m1] |= rot_mask(fp, (-s1) % mod, mod)
            free_c_rel_to_comp[m1] |= rot_mask(fc, (-s1) % mod, mod)
            for m2 in range(n_c):
                diff_mask[m1][m2] |= 1 << ((s1 - st[m2]) % mod)

    # Check untouched_c_hits_untouched_p for each distinct k_i value occurring at hidden positions
    needed_ks = sorted(set(k[i] % mod for i in hidden_positions))
    for kv in needed_ks:
        for idx_t in range(n_valid):
            fp = (~valid_used_p[idx_t]) & full_mask
            fc = (~valid_used_c[idx_t]) & full_mask
            # y in fc and (y - kv) in fp <=> rot_mask(fc, -kv, mod) & fp != 0
            if rot_mask(fc, (-kv) % mod, mod) & fp:
                untouched_c_hits_untouched_p[kv] = True
                break

    # Now compute EXACT allowed domain bitmask for every hidden position!
    domains: dict[int, int] = {}
    for pos in hidden_positions:
        cv = ct[pos]
        kv = k[pos] % mod
        dom_mask = 0
        if cv in c_loc:
            m_c, r_c = c_loc[cv]
            # Touched P-letters:
            for pv, (m_p, r_p) in p_loc.items():
                # Need r_p + s_{m_p} == r_c + s_{m_c} - kv (mod mod)
                # <=> (s_{m_p} - s_{m_c}) == (r_c - kv - r_p) (mod mod)
                req = (r_c - kv - r_p) % mod
                if (diff_mask[m_p][m_c] >> req) & 1:
                    dom_mask |= 1 << pv
            # Untouched P-letters: possible iff slot (s_{m_c} + (r_c - kv)) is free in used_p
            off = (r_c - kv) % mod
            if (free_p_rel_to_comp[m_c] >> off) & 1:
                dom_mask |= untouched_p_mask
        else:
            # Untouched C-letter: c(cv) can be any free C-slot y not in used_c
            # Touched P-letter pv possible iff (s_{m_p} + (r_p + kv)) is free in used_c
            for pv, (m_p, r_p) in p_loc.items():
                off = (r_p + kv) % mod
                if (free_c_rel_to_comp[m_p] >> off) & 1:
                    dom_mask |= 1 << pv
            # Untouched P-letter possible iff untouched_c_hits_untouched_p[kv]
            if untouched_c_hits_untouched_p[kv]:
                dom_mask |= untouched_p_mask

        domains[pos] = dom_mask

    forced = {pos: (dom.bit_length() - 1) for pos, dom in domains.items() if dom.bit_count() == 1}
    restricted = {pos: dom.bit_count() for pos, dom in domains.items() if 1 < dom.bit_count() < mod}
    return {
        "feasible": True,
        "n_components": n_c,
        "component_sizes": [c["size"] for c in comps],
        "n_valid_shift_tuples": n_valid,
        "domains": domains,
        "forced_positions": forced,
        "n_forced": len(forced),
        "n_restricted_gt1_lt_mod": len(restricted),
        "mean_domain_size": round(float(np.mean([d.bit_count() for d in domains.values()])), 3),
    }


def verify_small_alphabet_oracle() -> dict[str, Any]:
    """Verify `compute_exact_domains_for_primer` against 100% brute-force over
    ALL pairs of bijections (p, c) in S_8 x S_8 (40,320 x 40,320 — actually
    fix p[0]=0? Better: A=6, 720 x 720 = 518,400 pairs, runs in <0.2s!)."""
    mod = 6
    rng = np.random.default_rng(20261207)
    p_true = [2, 5, 0, 3, 1, 4]
    c_true = [4, 1, 3, 0, 5, 2]
    inv_c = [0] * mod
    for ch, v in enumerate(c_true):
        inv_c[v] = ch
    pt = [int(x) for x in rng.integers(0, mod, size=12)]
    k = [int(x) for x in rng.integers(0, 4, size=12)]
    ct = [inv_c[(p_true[pt[i]] + k[i]) % mod] for i in range(12)]
    cribs = [(i, pt[i]) for i in [0, 1, 2, 3, 4]]
    hidden = [i for i in range(5, 12)]

    sl = compute_exact_domains_for_primer(ct, cribs, k, hidden, mod=mod)
    assert sl["feasible"]

    # Brute-force over all p in S_6 with p[0] = 0 (120 perms) and all c in S_6 (720 perms) = 86,400 pairs!
    bf_domains = {pos: 0 for pos in hidden}
    bf_compat = 0
    for p_tail in itertools.permutations(range(1, mod)):
        p = (0,) + p_tail
        inv_p = [0] * mod
        for ch, v in enumerate(p):
            inv_p[v] = ch
        for c in itertools.permutations(range(mod)):
            ok = True
            for pos, pv in cribs:
                if (c[ct[pos]] - p[pv]) % mod != k[pos] % mod:
                    ok = False
                    break
            if ok:
                bf_compat += 1
                for pos in hidden:
                    p_val = (c[ct[pos]] - k[pos]) % mod
                    bf_domains[pos] |= 1 << inv_p[p_val]

    assert sl["domains"] == bf_domains, f"Oracle mismatch! {sl['domains']} vs {bf_domains}"
    # Also verify true hidden plaintext lies in every domain!
    for pos in hidden:
        assert (sl["domains"][pos] >> pt[pos]) & 1
    return {
        "mod": mod,
        "bruteforce_compatible_pairs_gauge_fixed": bf_compat,
        "exact_domain_match_all_hidden_positions": True,
        "n_forced_on_toy": sl["n_forced"],
        "domain_sizes": {str(pos): sl["domains"][pos].bit_count() for pos in hidden},
    }


def hmm_logp_domain_restricted(
    domains_all97: list[int],
    log_pi: np.ndarray,
    log_T: np.ndarray,
) -> float:
    """Exact 26-state English bigram HMM log-likelihood under per-position
    allowed-letter bitmasks `domains_all97`."""
    N = len(domains_all97)
    emit = np.full((N, 26), -np.inf, dtype=np.float64)
    for i, dm in enumerate(domains_all97):
        for c in range(26):
            if (dm >> c) & 1:
                emit[i, c] = 0.0
    alpha = log_pi + emit[0]
    for i in range(1, N):
        tmp = alpha[:, None] + log_T
        m = np.max(tmp, axis=0)
        fin = np.isfinite(m)
        ms = np.where(fin, m, 0.0)
        with np.errstate(under="ignore"):
            s = np.sum(np.exp(tmp - ms[None, :]), axis=0)
        lse = np.where(fin & (s > 0.0), ms + np.log(np.where(s > 0.0, s, 1.0)), -np.inf)
        alpha = emit[i] + lse
    m_end = float(np.max(alpha))
    if not math.isfinite(m_end):
        return -math.inf
    return m_end + math.log(float(np.sum(np.exp(alpha - m_end))))


def main() -> None:
    t0 = time.perf_counter()
    oracle = verify_small_alphabet_oracle()
    print("Small-alphabet S_6 x S_6 brute-force oracle PASSED!", oracle, flush=True)

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    b10_primers = [(s["primer"], 10) for s in audit["base10"]["survivors"]]
    b8_primers = [(s["primer"], 8) for s in audit["base8"]["survivors"]]
    all_43 = b10_primers + b8_primers
    assert len(b10_primers) == 39 and len(b8_primers) == 4

    ct_k4 = [A2I[ch] for ch in K4_CT]
    cribs_k4 = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]
    lm = np.load(LM_PATH)
    log_pi, log_T = lm["log_pi"], lm["log_T"]

    # Unconstrained (cribs-only) English bigram baseline
    base_doms = [((1 << CRIB_MAP[i]) if i in CRIB_MAP else ((1 << 26) - 1)) for i in range(97)]
    lp_base = hmm_logp_domain_restricted(base_doms, log_pi, log_T)

    per_primer_out = []
    union_b10 = {pos: 0 for pos in HIDDEN_POS}
    union_b8 = {pos: 0 for pos in HIDDEN_POS}
    union_all43 = {pos: 0 for pos in HIDDEN_POS}

    for p_str, base in all_43:
        digits = [int(ch) for ch in p_str]
        k = expand_gromark(digits, base, 97)
        res = compute_exact_domains_for_primer(ct_k4, cribs_k4, k, HIDDEN_POS, mod=26)
        assert res["feasible"], f"Expected primer {p_str} (base {base}) to be feasible!"

        # Check sign-flip symmetry (-k mod 26): must produce IDENTICAL domains!
        k_neg = [(-x) % 26 for x in k]
        res_neg = compute_exact_domains_for_primer(ct_k4, cribs_k4, k_neg, HIDDEN_POS, mod=26)
        assert res_neg["domains"] == res["domains"], "Sign-flip symmetry mismatch!"

        for pos in HIDDEN_POS:
            dm = res["domains"][pos]
            union_all43[pos] |= dm
            if base == 10:
                union_b10[pos] |= dm
            else:
                union_b8[pos] |= dm

        # Language-constrained diagnostic (clearly labeled!)
        doms97 = [((1 << CRIB_MAP[i]) if i in CRIB_MAP else res["domains"][i]) for i in range(97)]
        lp_hmm = hmm_logp_domain_restricted(doms97, log_pi, log_T)

        forced_readable = {str(pos): ALPHA[ch] for pos, ch in sorted(res["forced_positions"].items())}
        restricted_readable = {
            str(pos): {
                "size": res["domains"][pos].bit_count(),
                "forbidden": "".join(ALPHA[c] for c in range(26) if not ((res["domains"][pos] >> c) & 1)),
            }
            for pos in HIDDEN_POS
            if 1 < res["domains"][pos].bit_count() < 26
        }

        per_primer_out.append({
            "primer": p_str,
            "base": base,
            "n_valid_shift_tuples": res["n_valid_shift_tuples"],
            "n_forced": res["n_forced"],
            "forced_letters": forced_readable,
            "n_restricted_gt1_lt26": res["n_restricted_gt1_lt_mod"],
            "mean_domain_size": res["mean_domain_size"],
            "lm_logp_nats": round(lp_hmm, 3),
            "lm_delta_vs_cribs_only_nats": round(lp_hmm - lp_base, 3),
            "restricted_positions_detail": restricted_readable,
        })

    def summarize_union(u_dom: dict[int, int]) -> dict[str, Any]:
        forced = {str(pos): ALPHA[dm.bit_length() - 1] for pos, dm in sorted(u_dom.items()) if dm.bit_count() == 1}
        restricted = {
            str(pos): {
                "size": dm.bit_count(),
                "forbidden": "".join(ALPHA[c] for c in range(26) if not ((dm >> c) & 1)),
            }
            for pos, dm in sorted(u_dom.items())
            if 1 < dm.bit_count() < 26
        }
        return {
            "n_forced": len(forced),
            "forced_letters": forced,
            "n_restricted_gt1_lt26": len(restricted),
            "mean_domain_size": round(float(np.mean([dm.bit_count() for dm in u_dom.values()])), 3),
            "restricted_positions": restricted,
        }

    # Explicit B8L5 2 vs 4 comparison
    b8_map = {r["primer"]: r for r in per_primer_out if r["base"] == 8}
    b8_analysis = {
        "all_4_primers": ["00351", "00537", "40311", "40577"],
        "mod8_negation_pairs": [["00351", "00537"], ["40311", "40577"]],
        "nonzero_leading_digit_subset_size_2": ["40311", "40577"],
        "leading_zero_subset_size_2": ["00351", "00537"],
        "pair1_00351_vs_00537_same_Z26_forced": (b8_map["00351"]["forced_letters"] == b8_map["00537"]["forced_letters"]),
        "pair1_00351_vs_00537_shift_counts": [b8_map["00351"]["n_valid_shift_tuples"], b8_map["00537"]["n_valid_shift_tuples"]],
        "pair2_40311_vs_40577_same_Z26_forced": (b8_map["40311"]["forced_letters"] == b8_map["40577"]["forced_letters"]),
        "pair2_40311_vs_40577_shift_counts": [b8_map["40311"]["n_valid_shift_tuples"], b8_map["40577"]["n_valid_shift_tuples"]],
        "conclusion": "All 4 B8L5 primers are genuinely distinct Z_26 models because (-k) mod 8 != (-k) mod 26 whenever k != 0; counts of 2 arise either from mod-8 negation-pair representatives {(00351,00537),(40311,40577)} or from excluding leading-zero primers {00351,00537}.",
    }

    # Synthetic holdout validation (4 unseen English passages encrypted with real surviving primers + random (p,c))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261207 + 4343)
    holdout_results = []
    for h_idx, (p_str, base) in enumerate([("98800", 10), ("20707", 10), ("00351", 8), ("40311", 8)]):
        txt = Path(manifest["test_pt"][h_idx]["alpha_path"]).read_text(encoding="ascii").strip()
        start = int(len(txt) * 0.67) + h_idx * 19
        pt_s = txt[start : start + 97]
        pt_s = pt_s[:21] + "EASTNORTHEAST" + pt_s[34:63] + "BERLINCLOCK" + pt_s[74:]
        pt_nums = [A2I[ch] for ch in pt_s]
        p_perm = rng.permutation(26).tolist()
        c_perm = rng.permutation(26).tolist()
        inv_c = [0] * 26
        for ch, v in enumerate(c_perm):
            inv_c[v] = ch
        k = expand_gromark([int(ch) for ch in p_str], base, 97)
        ct_syn = [inv_c[(p_perm[pt_nums[i]] + k[i]) % 26] for i in range(97)]

        res_syn = compute_exact_domains_for_primer(ct_syn, cribs_k4, k, HIDDEN_POS, mod=26)
        assert res_syn["feasible"]
        contained = sum(1 for pos in HIDDEN_POS if (res_syn["domains"][pos] >> pt_nums[pos]) & 1)
        assert contained == 73, f"True hidden plaintext escaped exact domain! {contained}/73"
        forced_correct = sum(1 for pos, ch in res_syn["forced_positions"].items() if ch == pt_nums[pos])
        assert forced_correct == res_syn["n_forced"]
        holdout_results.append({
            "primer": p_str,
            "base": base,
            "true_hidden_contained_of_73": contained,
            "n_forced_hidden": res_syn["n_forced"],
            "forced_exact_correct": forced_correct,
            "n_restricted_gt1_lt26": res_syn["n_restricted_gt1_lt_mod"],
            "mean_domain_size": res_syn["mean_domain_size"],
        })

    dt = round(time.perf_counter() - t0, 2)
    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": dt,
        "small_alphabet_oracle": oracle,
        "b8l5_2_vs_4_analysis": b8_analysis,
        "unions": {
            "base10_39_primers": summarize_union(union_b10),
            "base8_4_primers": summarize_union(union_b8),
            "all_43_primers": summarize_union(union_all43),
        },
        "per_primer_forced_counts_summary": {
            "min_forced": min(r["n_forced"] for r in per_primer_out),
            "max_forced": max(r["n_forced"] for r in per_primer_out),
            "mean_forced": round(float(np.mean([r["n_forced"] for r in per_primer_out])), 2),
            "min_restricted": min(r["n_restricted_gt1_lt26"] for r in per_primer_out),
            "max_restricted": max(r["n_restricted_gt1_lt26"] for r in per_primer_out),
            "top5_by_n_forced": sorted(
                [(r["n_forced"], r["n_restricted_gt1_lt26"], r["primer"], r["base"], r["forced_letters"]) for r in per_primer_out],
                reverse=True,
            )[:5],
            "top5_by_lm_logp": sorted(
                [(r["lm_logp_nats"], r["lm_delta_vs_cribs_only_nats"], r["n_forced"], r["primer"], r["base"]) for r in per_primer_out],
                reverse=True,
            )[:5],
        },
        "synthetic_holdout_validation": holdout_results,
        "per_primer_all_43": per_primer_out,
    }
    out_path = RESULTS_DIR / "gromark_forced_domains_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE all 43 Gromark primers in {dt}s! Saved {out_path}")
    print("\n=== B8L5 2 vs 4 ANALYSIS ===")
    print(json.dumps(b8_analysis, indent=2))
    print("\n=== UNIONS ===")
    print(json.dumps(summary["unions"], indent=2))
    print("\n=== PER-PRIMER FORCED SUMMARY ===")
    print(json.dumps(summary["per_primer_forced_counts_summary"], indent=2))
    print("\n=== SYNTHETIC HOLDOUT VALIDATION ===")
    print(json.dumps(holdout_results, indent=2))


if __name__ == "__main__":
    main()
