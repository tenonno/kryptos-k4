"""Exact solver & blind holdout evaluator for plaintext-triggered periodic key stepping.

Implements:
  - Mode A (Blind Holdout): Select candidates using ONLY BERLINCLOCK [63:74],
    verify full-text 0..96 causal consistency, rank strictly on the 73 unknown
    positions (excluding EASTNORTHEAST [21:34]), save predictions, and score
    EASTNORTHEAST only afterward.
  - Mode B (Exact Joint 24-Crib + Full-Text Check): Exhaustively test all 2,268
    configurations x all (u1, u2) in {0..p-1}^2 for simultaneous 24-crib key
    consistency and full-text 0..96 reachability.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import ENGLISH_FREQ

N = 97
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ("vigenere", "beaufort")
RULES = ("reset", "hold", "double")
PERIODS = (2, 3, 4, 5, 6, 7, 8)
TRIGGERS: list[tuple[str, frozenset[str]]] = [(ch, frozenset([ch])) for ch in STD_ALPHABET] + [
    ("AEIOU", frozenset("AEIOU"))
]

CRIB1_START = 21
CRIB1_STR = "EASTNORTHEAST"
CRIB2_START = 63
CRIB2_STR = "BERLINCLOCK"

UNK_POSITIONS = [i for i in range(N) if i not in CRIB_CHARS]
assert len(UNK_POSITIONS) == 73

ENG_LOGP_BY_IDX = {
    alpha_name: [math.log(ENGLISH_FREQ[ch] / 100.0) for ch in alpha]
    for alpha_name, alpha in ALPHABETS.items()
}
ALPHA_IDX = {
    alpha_name: {ch: i for i, ch in enumerate(alpha)}
    for alpha_name, alpha in ALPHABETS.items()
}


def step_state(s: int, ch_in_trig: bool, rule: str, p: int) -> int:
    if ch_in_trig:
        if rule == "reset":
            return 0
        if rule == "hold":
            return s
        return (s + 2) % p
    return (s + 1) % p


def simulate_crib_slots(crib_str: str, u_start: int, trig_set: frozenset[str], rule: str, p: int) -> tuple[list[int], int]:
    """Return (slots[0..len-1], state_after_crib)."""
    slots: list[int] = []
    s = u_start
    for ch in crib_str:
        slots.append(s)
        s = step_state(s, ch in trig_set, rule, p)
    return slots, s


def decrypt_full(
    ct_idx: list[int],
    alpha_name: str,
    mode: str,
    key: list[int],
    rule: str,
    trig_idx_mask: int,
    s0: int,
) -> tuple[list[int], list[int]]:
    """Decrypt all 97 positions from s0, returning (pt_idx[0..96], states[0..96])."""
    p = len(key)
    s = s0
    pt_idx = [0] * N
    states = [0] * N
    if mode == "vigenere":
        for i in range(N):
            states[i] = s
            pv = (ct_idx[i] - key[s]) % 26
            pt_idx[i] = pv
            if (trig_idx_mask >> pv) & 1:
                if rule == "reset":
                    s = 0
                elif rule == "double":
                    s = (s + 2) % p
            else:
                s = (s + 1) % p
    else:
        for i in range(N):
            states[i] = s
            pv = (key[s] - ct_idx[i]) % 26
            pt_idx[i] = pv
            if (trig_idx_mask >> pv) & 1:
                if rule == "reset":
                    s = 0
                elif rule == "double":
                    s = (s + 2) % p
            else:
                s = (s + 1) % p
    return pt_idx, states


def reencrypt_verify(
    pt_str: str,
    alpha_name: str,
    mode: str,
    key: list[int],
    rule: str,
    trig_set: frozenset[str],
    s0: int,
) -> str:
    """Independent re-encryption check on all 97 chars."""
    alpha = ALPHABETS[alpha_name]
    amap = ALPHA_IDX[alpha_name]
    p = len(key)
    s = s0
    out = []
    for ch in pt_str:
        pv = amap[ch]
        kv = key[s]
        cv = (pv + kv) % 26 if mode == "vigenere" else (kv - pv) % 26
        out.append(alpha[cv])
        s = step_state(s, ch in trig_set, rule, p)
    return "".join(out)


def score_unknown_73(pt_idx: list[int], alpha_name: str) -> tuple[float, float]:
    """English score strictly on the 73 unknown positions (excluding both cribs)."""
    logp = ENG_LOGP_BY_IDX[alpha_name]
    counts = [0] * 26
    ll = 0.0
    for pos in UNK_POSITIONS:
        v = pt_idx[pos]
        counts[v] += 1
        ll += logp[v]
    avg_ll = ll / 73.0
    num = sum(c * (c - 1) for c in counts if c > 1)
    ioc = num / (73 * 72)
    return avg_ll + 15.0 * min(ioc, 0.085), ioc


@dataclass
class Candidate:
    score_unk73: float
    ioc_unk73: float
    alpha: str
    mode: str
    p: int
    rule: str
    trigger: str
    s0: int
    u2: int
    n_free_bc: int
    key: list[int]
    key_str: str
    plaintext: str
    pred_eastnortheast: str


def run_mode_a_berlinclock_only(ct: str, max_free_expand: int = 2) -> dict[str, Any]:
    """Select full-text BERLINCLOCK-consistent candidates WITHOUT inspecting EASTNORTHEAST."""
    ct_by_alpha = {
        an: [ALPHA_IDX[an][ch] for ch in ct] for an in ALPHABETS
    }
    bc_pt_by_alpha = {
        an: [ALPHA_IDX[an][ch] for ch in CRIB2_STR] for an in ALPHABETS
    }

    candidates: list[Candidate] = []
    stats = {
        "configs_total": 0,
        "bc_slot_consistent": 0,
        "bc_free_0": 0,
        "bc_free_1": 0,
        "bc_free_2": 0,
        "bc_free_ge3_unexpanded": 0,
        "fulltext_consistent_candidates": 0,
    }

    for alpha_name, alpha in ALPHABETS.items():
        ct_idx = ct_by_alpha[alpha_name]
        bc_pt = bc_pt_by_alpha[alpha_name]
        amap = ALPHA_IDX[alpha_name]

        for mode in MODES:
            # Required key values at BERLINCLOCK [63:74]
            if mode == "vigenere":
                k_req_bc = [(ct_idx[CRIB2_START + j] - bc_pt[j]) % 26 for j in range(11)]
            else:
                k_req_bc = [(ct_idx[CRIB2_START + j] + bc_pt[j]) % 26 for j in range(11)]

            for p in PERIODS:
                for rule in RULES:
                    for tname, tset in TRIGGERS:
                        stats["configs_total"] += 1
                        trig_mask = 0
                        for ch in tset:
                            trig_mask |= 1 << amap[ch]

                        for u2 in range(p):
                            slots_bc, _ = simulate_crib_slots(CRIB2_STR, u2, tset, rule, p)
                            key_fixed = [-1] * p
                            ok = True
                            for j in range(11):
                                sl = slots_bc[j]
                                kv = k_req_bc[j]
                                if key_fixed[sl] == -1:
                                    key_fixed[sl] = kv
                                elif key_fixed[sl] != kv:
                                    ok = False
                                    break
                            if not ok:
                                continue

                            stats["bc_slot_consistent"] += 1
                            free_slots = [sl for sl in range(p) if key_fixed[sl] == -1]
                            nf = len(free_slots)
                            if nf == 0:
                                stats["bc_free_0"] += 1
                            elif nf == 1:
                                stats["bc_free_1"] += 1
                            elif nf == 2:
                                stats["bc_free_2"] += 1
                            else:
                                stats["bc_free_ge3_unexpanded"] += 1
                                continue

                            if nf > max_free_expand:
                                continue

                            # Expand all completions of free_slots (1, 26, or 676)
                            for vals in itertools.product(range(26), repeat=nf):
                                key = key_fixed.copy()
                                for sl, v in zip(free_slots, vals):
                                    key[sl] = v

                                # Check causal full-text consistency from each s0 in 0..p-1
                                # For hold/double, rotating key is equivalent to changing s0,
                                # but key is already fixed at slot u2 -> so s0 in 0..p-1 IS needed!
                                for s0 in range(p):
                                    pt_idx, states = decrypt_full(
                                        ct_idx, alpha_name, mode, key, rule, trig_mask, s0
                                    )
                                    if states[CRIB2_START] != u2:
                                        continue
                                    # Exact match on BERLINCLOCK is guaranteed by construction; double-check
                                    sc, ioc = score_unknown_73(pt_idx, alpha_name)
                                    pt_str = "".join(alpha[v] for v in pt_idx)
                                    assert pt_str[CRIB2_START : CRIB2_START + 11] == CRIB2_STR
                                    assert reencrypt_verify(pt_str, alpha_name, mode, key, rule, tset, s0) == ct
                                    stats["fulltext_consistent_candidates"] += 1
                                    candidates.append(
                                        Candidate(
                                            score_unk73=sc,
                                            ioc_unk73=ioc,
                                            alpha=alpha_name,
                                            mode=mode,
                                            p=p,
                                            rule=rule,
                                            trigger=tname,
                                            s0=s0,
                                            u2=u2,
                                            n_free_bc=nf,
                                            key=key,
                                            key_str="".join(alpha[v] for v in key),
                                            plaintext=pt_str,
                                            pred_eastnortheast=pt_str[CRIB1_START : CRIB1_START + 13],
                                        )
                                    )

    # Fixed deterministic ranking strictly on score_unk73 (blind to EASTNORTHEAST)
    candidates.sort(
        key=lambda c: (
            -c.score_unk73,
            c.p,
            c.alpha,
            c.mode,
            c.rule,
            c.trigger,
            c.s0,
            c.u2,
            c.key_str,
        )
    )
    return {"stats": stats, "candidates": candidates}


def run_mode_b_joint_24(ct: str) -> dict[str, Any]:
    """Exact joint 24-crib consistency + full-text 0..96 causal verification across all 2,268 configs."""
    ct_by_alpha = {an: [ALPHA_IDX[an][ch] for ch in ct] for an in ALPHABETS}
    c1_pt_by_alpha = {an: [ALPHA_IDX[an][ch] for ch in CRIB1_STR] for an in ALPHABETS}
    c2_pt_by_alpha = {an: [ALPHA_IDX[an][ch] for ch in CRIB2_STR] for an in ALPHABETS}

    stats = {
        "configs_total": 0,
        "joint24_slot_consistent": 0,
        "joint24_free_0": 0,
        "joint24_free_1": 0,
        "joint24_free_2": 0,
        "joint24_free_3": 0,
        "joint24_free_ge4": 0,
        "fulltext_24_exact_survivors": 0,
    }
    survivors: list[dict[str, Any]] = []
    undetermined_ge4: list[dict[str, Any]] = []

    for alpha_name, alpha in ALPHABETS.items():
        ct_idx = ct_by_alpha[alpha_name]
        c1_pt = c1_pt_by_alpha[alpha_name]
        c2_pt = c2_pt_by_alpha[alpha_name]
        amap = ALPHA_IDX[alpha_name]

        for mode in MODES:
            if mode == "vigenere":
                k_req_1 = [(ct_idx[CRIB1_START + j] - c1_pt[j]) % 26 for j in range(13)]
                k_req_2 = [(ct_idx[CRIB2_START + j] - c2_pt[j]) % 26 for j in range(11)]
            else:
                k_req_1 = [(ct_idx[CRIB1_START + j] + c1_pt[j]) % 26 for j in range(13)]
                k_req_2 = [(ct_idx[CRIB2_START + j] + c2_pt[j]) % 26 for j in range(11)]

            for p in PERIODS:
                for rule in RULES:
                    for tname, tset in TRIGGERS:
                        stats["configs_total"] += 1
                        trig_mask = 0
                        for ch in tset:
                            trig_mask |= 1 << amap[ch]

                        for u1 in range(p):
                            slots_1, _ = simulate_crib_slots(CRIB1_STR, u1, tset, rule, p)
                            key1 = [-1] * p
                            ok1 = True
                            for j in range(13):
                                sl = slots_1[j]
                                kv = k_req_1[j]
                                if key1[sl] == -1:
                                    key1[sl] = kv
                                elif key1[sl] != kv:
                                    ok1 = False
                                    break
                            if not ok1:
                                continue

                            for u2 in range(p):
                                slots_2, _ = simulate_crib_slots(CRIB2_STR, u2, tset, rule, p)
                                key_fixed = key1.copy()
                                ok2 = True
                                for j in range(11):
                                    sl = slots_2[j]
                                    kv = k_req_2[j]
                                    if key_fixed[sl] == -1:
                                        key_fixed[sl] = kv
                                    elif key_fixed[sl] != kv:
                                        ok2 = False
                                        break
                                if not ok2:
                                    continue

                                stats["joint24_slot_consistent"] += 1
                                free_slots = [sl for sl in range(p) if key_fixed[sl] == -1]
                                nf = len(free_slots)
                                if nf == 0:
                                    stats["joint24_free_0"] += 1
                                elif nf == 1:
                                    stats["joint24_free_1"] += 1
                                elif nf == 2:
                                    stats["joint24_free_2"] += 1
                                elif nf == 3:
                                    stats["joint24_free_3"] += 1
                                else:
                                    stats["joint24_free_ge4"] += 1
                                    undetermined_ge4.append(
                                        {
                                            "alpha": alpha_name,
                                            "mode": mode,
                                            "p": p,
                                            "rule": rule,
                                            "trigger": tname,
                                            "u1": u1,
                                            "u2": u2,
                                            "n_free": nf,
                                        }
                                    )
                                    continue

                                for vals in itertools.product(range(26), repeat=nf):
                                    key = key_fixed.copy()
                                    for sl, v in zip(free_slots, vals):
                                        key[sl] = v
                                    for s0 in range(p):
                                        pt_idx, states = decrypt_full(
                                            ct_idx, alpha_name, mode, key, rule, trig_mask, s0
                                        )
                                        if states[CRIB1_START] != u1 or states[CRIB2_START] != u2:
                                            continue
                                        sc, ioc = score_unknown_73(pt_idx, alpha_name)
                                        pt_str = "".join(alpha[v] for v in pt_idx)
                                        assert pt_str[CRIB1_START : CRIB1_START + 13] == CRIB1_STR
                                        assert pt_str[CRIB2_START : CRIB2_START + 11] == CRIB2_STR
                                        assert reencrypt_verify(pt_str, alpha_name, mode, key, rule, tset, s0) == ct
                                        stats["fulltext_24_exact_survivors"] += 1
                                        survivors.append(
                                            {
                                                "score_unk73": sc,
                                                "ioc_unk73": ioc,
                                                "alpha": alpha_name,
                                                "mode": mode,
                                                "p": p,
                                                "rule": rule,
                                                "trigger": tname,
                                                "s0": s0,
                                                "u1": u1,
                                                "u2": u2,
                                                "n_free": nf,
                                                "key_str": "".join(alpha[v] for v in key),
                                                "plaintext": pt_str,
                                            }
                                        )

    survivors.sort(key=lambda x: -x["score_unk73"])
    return {
        "stats": stats,
        "survivors": survivors,
        "undetermined_ge4": undetermined_ge4,
    }


def score_eastnortheast(pred: str) -> int:
    return sum(1 for a, b in zip(pred, CRIB1_STR) if a == b)


def score_unknown_recovery(pred_pt: str, true_pt: str) -> int:
    return sum(1 for pos in UNK_POSITIONS if pred_pt[pos] == true_pt[pos])


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    t0 = time.perf_counter()

    # 1. Synthetic benchmarks (blind evaluation, then reveal secret ground truth)
    pub = json.loads((out_dir / "benchmarks_public.json").read_text(encoding="utf-8"))
    sec = {x["id"]: x for x in json.loads((out_dir / "benchmarks_secret.json").read_text(encoding="utf-8"))}

    print("=== 1. Synthetic Benchmarks (24 cases) ===")
    syn_results = []
    for item in pub:
        cid = item["id"]
        ct = item["ciphertext"]
        res_a = run_mode_a_berlinclock_only(ct)
        res_b = run_mode_b_joint_24(ct)
        truth = sec[cid]

        cands: list[Candidate] = res_a["candidates"]
        if cands:
            top1 = cands[0]
            en_match = score_eastnortheast(top1.pred_eastnortheast)
            unk_match = score_unknown_recovery(top1.plaintext, truth["plaintext"])
            top1_summary = {
                "score_unk73": round(top1.score_unk73, 4),
                "ioc_unk73": round(top1.ioc_unk73, 4),
                "config": f"{top1.alpha}/{top1.mode}/p={top1.p}/{top1.rule}/T={top1.trigger}/s0={top1.s0}",
                "key_str": top1.key_str,
                "en_match_13": en_match,
                "unk_match_73": unk_match,
            }
        else:
            top1_summary = None

        # Also check best Mode B survivor recovery
        b_survs = res_b["survivors"]
        if b_survs:
            b_top = b_survs[0]
            b_unk_match = score_unknown_recovery(b_top["plaintext"], truth["plaintext"])
        else:
            b_unk_match = -1

        row = {
            "id": cid,
            "truth_config": f"{truth['alpha']}/{truth['mode']}/p={truth['p']}/{truth['rule']}/T={truth['trigger']}/s0={truth['s0']}",
            "mode_a_stats": res_a["stats"],
            "mode_a_top1": top1_summary,
            "mode_b_stats": res_b["stats"],
            "mode_b_top1_unk_match_73": b_unk_match,
        }
        syn_results.append(row)
        en_s = f"{top1_summary['en_match_13']}/13" if top1_summary else "NONE"
        unk_s = f"{top1_summary['unk_match_73']}/73" if top1_summary else "NONE"
        print(
            f"  {cid} ({row['truth_config']:<38}): "
            f"A_cands={res_a['stats']['fulltext_consistent_candidates']:>4} "
            f"A_top1_EN={en_s:<5} A_top1_UNK={unk_s:<5} | "
            f"B_surv={res_b['stats']['fulltext_24_exact_survivors']:>3} "
            f"B_top1_UNK={b_unk_match}/73 (B_ge4={res_b['stats']['joint24_free_ge4']})"
        )

    # 2. Shuffled controls (20 fixed-composition shuffles of K4_CIPHERTEXT)
    print("\n=== 2. Matched Fixed-Composition Shuffle Controls (20 shuffles) ===")
    shufs = json.loads((out_dir / "shuffles_public.json").read_text(encoding="utf-8"))
    shuf_results = []
    for item in shufs:
        sid = item["id"]
        ct = item["ciphertext"]
        res_a = run_mode_a_berlinclock_only(ct)
        res_b = run_mode_b_joint_24(ct)
        cands = res_a["candidates"]
        top1_sc = round(cands[0].score_unk73, 4) if cands else None
        top1_en = score_eastnortheast(cands[0].pred_eastnortheast) if cands else None
        shuf_results.append(
            {
                "id": sid,
                "mode_a_cands": res_a["stats"]["fulltext_consistent_candidates"],
                "mode_a_ge3": res_a["stats"]["bc_free_ge3_unexpanded"],
                "mode_a_top1_score": top1_sc,
                "mode_a_top1_en_match": top1_en,
                "mode_b_joint24_slot": res_b["stats"]["joint24_slot_consistent"],
                "mode_b_fulltext_surv": res_b["stats"]["fulltext_24_exact_survivors"],
                "mode_b_ge4": res_b["stats"]["joint24_free_ge4"],
            }
        )
    print(
        f"  Mode A cands per shuffle: min={min(r['mode_a_cands'] for r in shuf_results)}, "
        f"med={sorted(r['mode_a_cands'] for r in shuf_results)[10]}, "
        f"max={max(r['mode_a_cands'] for r in shuf_results)}"
    )
    valid_sc = [r["mode_a_top1_score"] for r in shuf_results if r["mode_a_top1_score"] is not None]
    valid_en = [r["mode_a_top1_en_match"] for r in shuf_results if r["mode_a_top1_en_match"] is not None]
    if valid_sc:
        print(
            f"  Mode A top1 score_unk73:  min={min(valid_sc):.4f}, max={max(valid_sc):.4f} | "
            f"top1 EN match: max={max(valid_en)}/13"
        )
    print(
        f"  Mode B fulltext 24-crib survivors across 20 shuffles: "
        f"total={sum(r['mode_b_fulltext_surv'] for r in shuf_results)}, "
        f"joint24_slot_consistent={sum(r['mode_b_joint24_slot'] for r in shuf_results)}, "
        f"ge4={sum(r['mode_b_ge4'] for r in shuf_results)}"
    )

    # 3. Real K4 evaluation: save Mode A candidates & predictions BEFORE scoring EASTNORTHEAST
    print("\n=== 3. Real K4 Evaluation ===")
    k4_a = run_mode_a_berlinclock_only(K4_CIPHERTEXT)
    k4_a_cands: list[Candidate] = k4_a["candidates"]
    # Save BERLINCLOCK-selected candidates & predictions FIRST (before scoring EASTNORTHEAST)
    k4_predictions_pre_score = [asdict(c) for c in k4_a_cands[:100]]
    (out_dir / "k4_berlinclock_predictions.json").write_text(
        json.dumps(
            {"stats": k4_a["stats"], "top100_candidates": k4_predictions_pre_score},
            indent=2,
        ),
        encoding="utf-8",
    )

    # NOW score held-out EASTNORTHEAST on saved K4 candidates
    k4_a_scored = []
    for c in k4_a_cands:
        en_m = score_eastnortheast(c.pred_eastnortheast)
        k4_a_scored.append((en_m, c))
    print(f"  K4 Mode A stats: {k4_a['stats']}")
    if k4_a_cands:
        top1 = k4_a_cands[0]
        top1_en = score_eastnortheast(top1.pred_eastnortheast)
        best_en = max(en_m for en_m, _ in k4_a_scored)
        print(
            f"  K4 Mode A top-1 (ranked blind on unk73): score={top1.score_unk73:.4f}, "
            f"IoC={top1.ioc_unk73:.4f}, {top1.alpha}/{top1.mode}/p={top1.p}/{top1.rule}/T={top1.trigger}/s0={top1.s0}, "
            f"key={top1.key_str}"
        )
        print(f"    Held-out EASTNORTHEAST pred: {top1.pred_eastnortheast} ({top1_en}/13)")
        print(f"    Max held-out EASTNORTHEAST across all {len(k4_a_cands)} Mode A candidates: {best_en}/13")
        print("  Top 5 Mode A candidates:")
        for rank, c in enumerate(k4_a_cands[:5], start=1):
            en_m = score_eastnortheast(c.pred_eastnortheast)
            print(
                f"    #{rank}: sc={c.score_unk73:.4f} ioc={c.ioc_unk73:.4f} EN={en_m}/13 "
                f"{c.alpha}/{c.mode}/p={c.p}/{c.rule}/T={c.trigger}/s0={c.s0} key={c.key_str} "
                f"pred_EN={c.pred_eastnortheast}"
            )
    else:
        print("  K4 Mode A: 0 full-text BERLINCLOCK-consistent candidates.")

    # Mode B: Exact Joint 24-Crib + Full-Text Verification on K4
    k4_b = run_mode_b_joint_24(K4_CIPHERTEXT)
    print(f"  K4 Mode B stats: {k4_b['stats']}")
    if k4_b["survivors"]:
        print(f"  K4 Mode B survivors ({len(k4_b['survivors'])}):")
        for s in k4_b["survivors"][:10]:
            print(
                f"    sc={s['score_unk73']:.4f} ioc={s['ioc_unk73']:.4f} "
                f"{s['alpha']}/{s['mode']}/p={s['p']}/{s['rule']}/T={s['trigger']}/s0={s['s0']} "
                f"key={s['key_str']} PT={s['plaintext']}"
            )
    if k4_b["undetermined_ge4"]:
        print(f"  K4 Mode B undetermined (free>=4): {k4_b['undetermined_ge4']}")

    elapsed = time.perf_counter() - t0
    full_out = {
        "elapsed_s": round(elapsed, 3),
        "synthetic_24": syn_results,
        "shuffles_20": shuf_results,
        "k4_mode_a_stats": k4_a["stats"],
        "k4_mode_a_top20": [
            {**asdict(c), "en_match_13": score_eastnortheast(c.pred_eastnortheast)}
            for c in k4_a_cands[:20]
        ],
        "k4_mode_b": k4_b,
    }
    (out_dir / "pt_step_results.json").write_text(
        json.dumps(full_out, indent=2), encoding="utf-8"
    )
    print(f"\nDone in {elapsed:.2f}s. Saved results to {out_dir / 'pt_step_results.json'}")


if __name__ == "__main__":
    main()
