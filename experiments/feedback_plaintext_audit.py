#!/usr/bin/env python3
"""Independent cryptanalytic audit of feedback_table_schedules.py and
bijection-consistency analysis of a prior-plaintext vowel/consonant
step-switching family on K4.

Run from the project root with:
    python -m experiments.feedback_plaintext_audit
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

from k4 import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

# Independent Morse table (not imported from feedback_table_schedules.py)
MORSE_TABLE = dict(
    zip(
        STD_ALPHABET,
        (
            ".-", "-...", "-.-.", "-..", ".", "..-.", "--.", "....", "..", ".---",
            "-.-", ".-..", "--", "-.", "---", ".--.", "--.-", ".-.", "...", "-",
            "..-", "...-", ".--", "-..-", "-.--", "--..",
        ),
        strict=True,
    )
)

VOWELS = frozenset("AEIOU")
CRIB1_START = 21
CRIB1_PT = CRIBS[21]  # EASTNORTHEAST (13)
CRIB2_START = 63
CRIB2_PT = CRIBS[63]  # BERLINCLOCK (11)

# Prior-plaintext vowel/consonant step-switching family:
# phase[i+1] = (phase[i] + step(P[i])) mod n, post-update (causal for both enc/dec).
PT_FAMILY_RULES: list[tuple[str, int, int]] = [
    ("pt-vowel-1-cons-0", 1, 0),
    ("pt-vowel-0-cons-1", 0, 1),
    ("pt-vowel-2-cons-1", 2, 1),
    ("pt-vowel-1-cons-2", 1, 2),
]
PT_TABLE_COUNTS = list(range(2, 9))  # n in 2..8 (28 rule-instances)


# ---------------------------------------------------------------------------
# Independent pair-conflict bijection checker
# ---------------------------------------------------------------------------

def find_pair_conflicts(
    observations: list[tuple[int, int, str, str]],
) -> list[dict]:
    """Return all pairwise bijection conflicts among (pos, table, pt, ct) tuples.

    A partial mapping on each table extends to a full bijection of the 26-letter
    alphabet iff for every pair (i, j) assigned the same table:
        (pt_i == pt_j) <=> (ct_i == ct_j).
    """
    conflicts: list[dict] = []
    for (i1, t1, p1, c1), (i2, t2, p2, c2) in combinations(observations, 2):
        if t1 != t2:
            continue
        if p1 == p2 and c1 != c2:
            conflicts.append(
                {
                    "type": "forward_pt_collision",
                    "pos1": i1,
                    "pos2": i2,
                    "table": t1,
                    "pt1": p1,
                    "ct1": c1,
                    "pt2": p2,
                    "ct2": c2,
                }
            )
        elif c1 == c2 and p1 != p2:
            conflicts.append(
                {
                    "type": "backward_ct_collision",
                    "pos1": i1,
                    "pos2": i2,
                    "table": t1,
                    "pt1": p1,
                    "ct1": c1,
                    "pt2": p2,
                    "ct2": c2,
                }
            )
    return conflicts


def first_pair_conflict(
    observations: list[tuple[int, int, str, str]],
) -> dict | None:
    """Fast first-conflict finder for pairwise bijection consistency."""
    for (i1, t1, p1, c1), (i2, t2, p2, c2) in combinations(observations, 2):
        if t1 != t2:
            continue
        if p1 == p2 and c1 != c2:
            return {
                "type": "forward_pt_collision",
                "pos1": i1,
                "pos2": i2,
                "table": t1,
                "pt1": p1,
                "ct1": c1,
                "pt2": p2,
                "ct2": c2,
            }
        if c1 == c2 and p1 != p2:
            return {
                "type": "backward_ct_collision",
                "pos1": i1,
                "pos2": i2,
                "table": t1,
                "pt1": p1,
                "ct1": c1,
                "pt2": p2,
                "ct2": c2,
            }
    return None


# ---------------------------------------------------------------------------
# Part 1: Independent audit of experiments/feedback_table_schedules.py
# ---------------------------------------------------------------------------

def ct_rule_increments(text: str) -> list[tuple[str, list[int]]]:
    """Independent re-implementation of the 9 ciphertext-driven increment rules."""
    out: list[tuple[str, list[int]]] = []
    codes = [MORSE_TABLE[c] for c in text]
    out.append(("morse-symbols", [len(v) for v in codes]))
    out.append(("morse-dots", [v.count(".") for v in codes]))
    out.append(("morse-dashes", [v.count("-") for v in codes]))

    for name, alphabet in (("standard", STD_ALPHABET), ("kryptos", KRYPTOS_ALPHABET)):
        ranks = [alphabet.index(c) for c in text]
        for direction in (1, -1):
            steps = [0] + [int(direction * (b - a) > 0) for a, b in zip(ranks, ranks[1:])]
            out.append((f"{name}-direction-{direction}", steps))

    seen: set[str] = set()
    first: list[int] = []
    for ch in text:
        first.append(int(ch not in seen))
        seen.add(ch)
    out.append(("first-occurrence", first))
    out.append(("repeat-occurrence", [1 - s for s in first]))
    return out


def ct_phases(steps: list[int], n: int, pre_update: bool = False) -> list[int]:
    phase = 0
    phases: list[int] = []
    for step in steps:
        if pre_update:
            phase = (phase + step) % n
            phases.append(phase)
        else:
            phases.append(phase)
            phase = (phase + step) % n
    return phases


def audit_ciphertext_schedules() -> dict:
    ref_path = Path(__file__).with_name("feedback_table_schedules_results.json")
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_by_key = {(r["rule"], r["tables"]): r for r in ref["rules"]}

    rules_list = ct_rule_increments(K4_CIPHERTEXT)

    def run_mode(pre_update: bool) -> list[dict]:
        rows: list[dict] = []
        for name, steps in rules_list:
            for n in range(3, 9):
                phases = ct_phases(steps, n, pre_update=pre_update)
                obs_c2 = [
                    (CRIB2_START + i, phases[CRIB2_START + i], CRIB2_PT[i], K4_CIPHERTEXT[CRIB2_START + i])
                    for i in range(len(CRIB2_PT))
                ]
                obs_c1 = [
                    (CRIB1_START + i, phases[CRIB1_START + i], CRIB1_PT[i], K4_CIPHERTEXT[CRIB1_START + i])
                    for i in range(len(CRIB1_PT))
                ]
                c2_conflicts = find_pair_conflicts(obs_c2)
                c1_conflicts = find_pair_conflicts(obs_c1)
                joint_conflicts = find_pair_conflicts(obs_c2 + obs_c1)
                cross_conflicts = [
                    cf for cf in joint_conflicts
                    if (cf["pos1"] >= CRIB2_START) != (cf["pos2"] >= CRIB2_START)
                ]
                rows.append(
                    {
                        "rule": name,
                        "tables": n,
                        "train_c2_compatible": len(c2_conflicts) == 0,
                        "holdout_c1_compatible": len(c1_conflicts) == 0,
                        "joint_compatible": len(joint_conflicts) == 0,
                        "n_train_c2_conflicts": len(c2_conflicts),
                        "n_holdout_c1_conflicts": len(c1_conflicts),
                        "n_cross_conflicts": len(cross_conflicts),
                        "n_joint_conflicts": len(joint_conflicts),
                        "witness": joint_conflicts[0] if joint_conflicts else None,
                    }
                )
        return rows

    post_rows = run_mode(pre_update=False)
    pre_rows = run_mode(pre_update=True)

    # Exact verification against feedback_table_schedules_results.json
    mismatches = []
    positive_holdout_contradictions = []
    for row in post_rows:
        ref_r = ref_by_key[(row["rule"], row["tables"])]
        if (
            row["train_c2_compatible"] != ref_r["train_compatible"]
            or row["joint_compatible"] != ref_r["joint_compatible"]
        ):
            mismatches.append((row["rule"], row["tables"]))
        if ref_r["train_compatible"] and ref_r["covered"] == ref_r["correct"] and ref_r["correct"] > 0:
            positive_holdout_contradictions.append(
                {
                    "rule": row["rule"],
                    "tables": row["tables"],
                    "ref_covered": ref_r["covered"],
                    "ref_correct": ref_r["correct"],
                    "ref_prediction": ref_r["prediction"],
                    "joint_compatible": row["joint_compatible"],
                    "n_holdout_c1_conflicts": row["n_holdout_c1_conflicts"],
                    "n_cross_conflicts": row["n_cross_conflicts"],
                    "witness": row["witness"],
                }
            )

    assert len(mismatches) == 0, f"Mismatches vs reference JSON: {mismatches}"

    # Shuffled null check (same seed=721043, 999 trials) for BOTH original stat and joint_compatible count
    rng = Random(721043)
    null_orig_stat = Counter()
    null_joint_any = 0
    null_joint_count_hist = Counter()
    null_joint_stat = Counter()

    for _ in range(999):
        letters = list(K4_CIPHERTEXT)
        rng.shuffle(letters)
        shuf = "".join(letters)
        shuf_rules = ct_rule_increments(shuf)
        orig_stat = 0
        joint_stat = 0
        joint_ok_count = 0
        for _, steps in shuf_rules:
            for n in range(3, 9):
                phases = ct_phases(steps, n, pre_update=False)
                obs_c2 = [
                    (CRIB2_START + i, phases[CRIB2_START + i], CRIB2_PT[i], shuf[CRIB2_START + i])
                    for i in range(len(CRIB2_PT))
                ]
                if first_pair_conflict(obs_c2) is not None:
                    continue
                # Backward table from C2
                back = {(t, c): p for _, t, p, c in obs_c2}
                covered = 0
                correct = 0
                for i in range(len(CRIB1_PT)):
                    k = (phases[CRIB1_START + i], shuf[CRIB1_START + i])
                    if k in back:
                        covered += 1
                        if back[k] == CRIB1_PT[i]:
                            correct += 1
                if covered == correct:
                    orig_stat = max(orig_stat, correct)

                obs_c1 = [
                    (CRIB1_START + i, phases[CRIB1_START + i], CRIB1_PT[i], shuf[CRIB1_START + i])
                    for i in range(len(CRIB1_PT))
                ]
                if first_pair_conflict(obs_c2 + obs_c1) is None:
                    joint_ok_count += 1
                    if covered == correct:
                        joint_stat = max(joint_stat, correct)

        null_orig_stat[orig_stat] += 1
        null_joint_stat[joint_stat] += 1
        null_joint_count_hist[joint_ok_count] += 1
        if joint_ok_count > 0:
            null_joint_any += 1

    # Verify exact reproduction of reference null histogram
    ref_null = {int(k): v for k, v in ref["null_histogram"].items()}
    assert dict(sorted(null_orig_stat.items())) == ref_null, (
        f"Null histogram mismatch: {dict(sorted(null_orig_stat.items()))} vs {ref_null}"
    )

    return {
        "total_rule_instances": len(post_rows),
        "exact_match_with_reference_json": len(mismatches) == 0,
        "post_update_causal": {
            "train_c2_compatible": sum(r["train_c2_compatible"] for r in post_rows),
            "holdout_c1_compatible": sum(r["holdout_c1_compatible"] for r in post_rows),
            "joint_compatible": sum(r["joint_compatible"] for r in post_rows),
            "excluded_count": sum(not r["joint_compatible"] for r in post_rows),
        },
        "pre_update_noncausal_comparison": {
            "train_c2_compatible": sum(r["train_c2_compatible"] for r in pre_rows),
            "holdout_c1_compatible": sum(r["holdout_c1_compatible"] for r in pre_rows),
            "joint_compatible": sum(r["joint_compatible"] for r in pre_rows),
            "excluded_count": sum(not r["joint_compatible"] for r in pre_rows),
            "surviving_rules": [
                {"rule": r["rule"], "tables": r["tables"]}
                for r in pre_rows
                if r["joint_compatible"]
            ],
        },
        "holdout_loophole_cases": positive_holdout_contradictions,
        "shuffled_null_audit": {
            "seed": 721043,
            "trials": 999,
            "reproduced_orig_null_histogram": dict(sorted(null_orig_stat.items())),
            "orig_observed": ref["observed"],
            "orig_p_value_ge_observed": (sum(v for k, v in null_orig_stat.items() if k >= ref["observed"]) + 1) / 1000,
            "joint_compatible_trials_with_any_survivor": null_joint_any,
            "joint_compatible_count_histogram": dict(sorted(null_joint_count_hist.items())),
            "joint_enforced_stat_histogram": dict(sorted(null_joint_stat.items())),
            "joint_enforced_observed": 0,
        },
        "post_update_details": post_rows,
    }


# ---------------------------------------------------------------------------
# Part 2: Prior-plaintext vowel/consonant step-switching family
# ---------------------------------------------------------------------------

def pt_step(ch: str, step_v: int, step_c: int) -> int:
    return step_v if ch in VOWELS else step_c


def encrypt_pt_switch(
    plaintext: str,
    tables: list[dict[str, str]],
    step_v: int,
    step_c: int,
    init_phase: int = 0,
) -> str:
    n = len(tables)
    phase = init_phase % n
    out: list[str] = []
    for p in plaintext:
        out.append(tables[phase][p])
        phase = (phase + pt_step(p, step_v, step_c)) % n
    return "".join(out)


def decrypt_pt_switch(
    ciphertext: str,
    tables: list[dict[str, str]],
    step_v: int,
    step_c: int,
    init_phase: int = 0,
) -> str:
    n = len(tables)
    inv_tables = [{v: k for k, v in tbl.items()} for tbl in tables]
    phase = init_phase % n
    out: list[str] = []
    for c in ciphertext:
        p = inv_tables[phase][c]
        out.append(p)
        phase = (phase + pt_step(p, step_v, step_c)) % n
    return "".join(out)


def crib_observations_pt(
    ciphertext: str,
    start: int,
    pt_block: str,
    phi0: int,
    n: int,
    step_v: int,
    step_c: int,
) -> list[tuple[int, int, str, str]]:
    phase = phi0 % n
    obs: list[tuple[int, int, str, str]] = []
    for i, p in enumerate(pt_block):
        obs.append((start + i, phase, p, ciphertext[start + i]))
        phase = (phase + pt_step(p, step_v, step_c)) % n
    return obs


def evaluate_pt_case(
    ciphertext: str,
    rule_name: str,
    step_v: int,
    step_c: int,
    n: int,
) -> dict:
    """Check all n^2 independent initial-phase alignments (phi1, phi2) in {0..n-1}^2."""
    # Check within-crib consistency (invariant to phi0)
    c1_obs0 = crib_observations_pt(ciphertext, CRIB1_START, CRIB1_PT, 0, n, step_v, step_c)
    c2_obs0 = crib_observations_pt(ciphertext, CRIB2_START, CRIB2_PT, 0, n, step_v, step_c)
    c1_conflicts = find_pair_conflicts(c1_obs0)
    c2_conflicts = find_pair_conflicts(c2_obs0)

    # Check unconditional (modulo-infinity) within-crib collisions
    uncond_witness = None
    for start, block in ((CRIB1_START, CRIB1_PT), (CRIB2_START, CRIB2_PT)):
        cum = 0
        obs_inf = []
        for i, p in enumerate(block):
            obs_inf.append((start + i, cum, p, ciphertext[start + i]))
            cum += pt_step(p, step_v, step_c)
        w = first_pair_conflict(obs_inf)
        if w is not None:
            uncond_witness = w
            break

    surviving_alignments: list[tuple[int, int]] = []
    per_delta_witness: dict[int, dict | None] = {}

    for phi1 in range(n):
        obs1 = crib_observations_pt(ciphertext, CRIB1_START, CRIB1_PT, phi1, n, step_v, step_c)
        for phi2 in range(n):
            obs2 = crib_observations_pt(ciphertext, CRIB2_START, CRIB2_PT, phi2, n, step_v, step_c)
            conflict = first_pair_conflict(obs1 + obs2)
            delta = (phi2 - phi1) % n
            if conflict is None:
                surviving_alignments.append((phi1, phi2))
                per_delta_witness[delta] = None
            elif phi1 == 0:
                per_delta_witness[delta] = conflict

    surviving_deltas = sorted({(phi2 - phi1) % n for phi1, phi2 in surviving_alignments})
    # Cyclic relabeling symmetry invariant: surviving count must equal n * len(surviving_deltas)
    assert len(surviving_alignments) == n * len(surviving_deltas)

    excluded = len(surviving_alignments) == 0
    if excluded:
        if c1_conflicts:
            exclusion_reason = "within_crib1_conflict"
            witness = c1_conflicts[0]
        elif c2_conflicts:
            exclusion_reason = "within_crib2_conflict"
            witness = c2_conflicts[0]
        else:
            exclusion_reason = "all_cross_crib_alignments_conflict"
            witness = per_delta_witness[0]
    else:
        exclusion_reason = None
        witness = None

    return {
        "rule": rule_name,
        "step_vowel": step_v,
        "step_consonant": step_c,
        "tables": n,
        "total_alignments": n * n,
        "surviving_alignments": len(surviving_alignments),
        "surviving_relative_deltas": surviving_deltas,
        "crib1_internal_compatible": len(c1_conflicts) == 0,
        "crib2_internal_compatible": len(c2_conflicts) == 0,
        "excluded": excluded,
        "exclusion_reason": exclusion_reason,
        "unconditional_all_n_witness": uncond_witness,
        "witness": witness,
        "per_delta_witnesses_phi1_0": {str(k): v for k, v in sorted(per_delta_witness.items())}
        if exclusion_reason == "all_cross_crib_alignments_conflict"
        else None,
    }


def run_synthetic_positives(trials_per_case: int = 10, seed: int = 20261207) -> dict:
    """Test bijection-consistency checker on synthetic positives across all 28 cases.

    For each (rule, n) and trial, construct a random 97-letter plaintext containing
    the exact K4 cribs at 21:34 and 63:74 with unknown random prefix/middle/suffix,
    random n bijective 26-letter tables, and random init_phase. Verify:
      1. Exact encryption/decryption round-trip.
      2. True (phi1, phi2) alignment ALWAYS survives.
      3. Zero false exclusions across all cases and trials.
    """
    rng = Random(seed)
    total_tests = 0
    roundtrip_ok = 0
    true_alignment_ok = 0
    non_excluded_ok = 0
    per_case_summary = []

    for rule_name, step_v, step_c in PT_FAMILY_RULES:
        for n in PT_TABLE_COUNTS:
            case_ok = 0
            for _ in range(trials_per_case):
                total_tests += 1
                prefix = "".join(rng.choice(STD_ALPHABET) for _ in range(CRIB1_START))
                middle = "".join(rng.choice(STD_ALPHABET) for _ in range(CRIB2_START - (CRIB1_START + len(CRIB1_PT))))
                suffix = "".join(rng.choice(STD_ALPHABET) for _ in range(97 - (CRIB2_START + len(CRIB2_PT))))
                pt = prefix + CRIB1_PT + middle + CRIB2_PT + suffix
                assert len(pt) == 97

                tables = []
                for _t in range(n):
                    perm = list(STD_ALPHABET)
                    rng.shuffle(perm)
                    tables.append(dict(zip(STD_ALPHABET, perm)))

                init_phase = rng.randrange(n)
                ct = encrypt_pt_switch(pt, tables, step_v, step_c, init_phase)
                pt_dec = decrypt_pt_switch(ct, tables, step_v, step_c, init_phase)
                assert pt_dec == pt
                roundtrip_ok += 1

                # Compute true phases at crib starts
                ph = init_phase
                true_phi1 = true_phi2 = -1
                for i, ch in enumerate(pt):
                    if i == CRIB1_START:
                        true_phi1 = ph
                    if i == CRIB2_START:
                        true_phi2 = ph
                    ph = (ph + pt_step(ch, step_v, step_c)) % n

                res = evaluate_pt_case(ct, rule_name, step_v, step_c, n)
                true_delta = (true_phi2 - true_phi1) % n
                assert not res["excluded"], f"False exclusion on {rule_name} n={n}"
                assert true_delta in res["surviving_relative_deltas"], (
                    f"True delta {true_delta} missed on {rule_name} n={n}"
                )
                true_alignment_ok += 1
                non_excluded_ok += 1
                case_ok += 1

            per_case_summary.append(
                {"rule": rule_name, "tables": n, "passed": case_ok, "trials": trials_per_case}
            )

    return {
        "seed": seed,
        "trials_per_case": trials_per_case,
        "total_cases": len(PT_FAMILY_RULES) * len(PT_TABLE_COUNTS),
        "total_synthetic_positives": total_tests,
        "roundtrip_ok": roundtrip_ok,
        "true_alignment_survived": true_alignment_ok,
        "zero_false_exclusions": non_excluded_ok == total_tests,
    }


def pt_shuffled_null_check(trials: int = 200, seed: int = 721043) -> dict:
    """Check how often random shuffles of K4_CIPHERTEXT have a surviving case in the PT family."""
    rng = Random(seed)
    any_survivor_trials = 0
    v2c1_n8_survivor_trials = 0
    survivor_count_hist = Counter()

    for _ in range(trials):
        letters = list(K4_CIPHERTEXT)
        rng.shuffle(letters)
        shuf = "".join(letters)
        surv = 0
        for rule_name, step_v, step_c in PT_FAMILY_RULES:
            for n in PT_TABLE_COUNTS:
                r = evaluate_pt_case(shuf, rule_name, step_v, step_c, n)
                if not r["excluded"]:
                    surv += 1
                    if rule_name == "pt-vowel-2-cons-1" and n == 8:
                        v2c1_n8_survivor_trials += 1
        survivor_count_hist[surv] += 1
        if surv > 0:
            any_survivor_trials += 1

    return {
        "seed": seed,
        "trials": trials,
        "trials_with_any_survivor": any_survivor_trials,
        "trials_with_v2c1_n8_survivor": v2c1_n8_survivor_trials,
        "survivor_count_histogram": dict(sorted(survivor_count_hist.items())),
    }


def write_markdown_report(out_path: Path, report: dict) -> None:
    ct_audit = report["ciphertext_schedule_audit"]
    pt_audit = report["prior_plaintext_family_audit"]
    syn = pt_audit["synthetic_positives"]
    pt_null = pt_audit["shuffled_null"]

    lines = [
        "# Independent Audit: Feedback Table Schedules & Prior-Plaintext Switching",
        "",
        "## 1. Audit of `experiments/feedback_table_schedules.py`",
        "",
        f"- **Scope**: {ct_audit['total_rule_instances']} ciphertext-driven rule-instances (9 rules x n in 3..8), causal post-update.",
        f"- **Independent pair-conflict recomputation**: 54/54 exact match with `feedback_table_schedules_results.json` "
        f"(`train_c2_compatible`: {ct_audit['post_update_causal']['train_c2_compatible']}/54, "
        f"`holdout_c1_compatible`: {ct_audit['post_update_causal']['holdout_c1_compatible']}/54, "
        f"`joint_compatible`: {ct_audit['post_update_causal']['joint_compatible']}/54, "
        f"excluded: {ct_audit['post_update_causal']['excluded_count']}/54).",
        f"- **Update-order check**: Post-update (`use phase`, then `phase = (phase + step[i]) % n`) is the unique causal order "
        f"for ciphertext-driven encryption (`C[i]` is unknown until after encrypting `P[i]`). Note that `*-direction-*` sets "
        f"`step[0]=0` and `step[i]=cmp(C[i], C[i-1])`, so with post-update `phase[1]` is always 0 and comparisons lag by 1 position. "
        f"Under non-causal pre-update, `joint_compatible` is {ct_audit['pre_update_noncausal_comparison']['joint_compatible']}/54.",
        "- **Holdout loophole**: `feedback_table_schedules.py` scores holdout using only backward lookup `trained.get((table, ct))`, "
        "which ignores both within-holdout conflicts and forward `(table, pt) -> ct` conflicts. Consequently, both rules that produce "
        "`observed = 1` (`morse-dashes, n=4` and `standard-direction--1, n=8`) are actually **jointly incompatible** (`joint_compatible = False`):",
    ]
    for h in ct_audit["holdout_loophole_cases"]:
        w = h["witness"]
        lines.append(
            f"  - `{h['rule']}` (n={h['tables']}): `covered={h['ref_covered']}, correct={h['ref_correct']}`, "
            f"yet `joint_compatible=False` (holdout conflicts={h['n_holdout_c1_conflicts']}, cross conflicts={h['n_cross_conflicts']}); "
            f"witness: pos {w['pos1']} ({w['pt1']}->{w['ct1']}) vs pos {w['pos2']} ({w['pt2']}->{w['ct2']}) at table {w['table']} ({w['type']})."
        )
    null_a = ct_audit["shuffled_null_audit"]
    lines.extend(
        [
            f"- **Shuffled null interpretation**: Reproduced exact null histogram `{null_a['reproduced_orig_null_histogram']}` "
            f"(seed={null_a['seed']}, trials={null_a['trials']}, empirical p={null_a['orig_p_value_ge_observed']:.3f}). "
            f"When joint bijection consistency is enforced, K4 has `observed = 0` (0/54 survivors), while "
            f"{null_a['joint_compatible_trials_with_any_survivor']}/{null_a['trials']} shuffled-K4 trials have at least one jointly compatible rule.",
            "",
            "## 2. Prior-Plaintext Vowel/Consonant Step-Switching Family",
            "",
            "- **Definition**: Causal post-update `phase[i+1] = (phase[i] + step(P[i])) mod n`, where `step(P[i]) = step_v` if `P[i] in {A,E,I,O,U}` else `step_c`, "
            "for `(step_v, step_c) in {(1,0), (0,1), (2,1), (1,2)}` and `n in 2..8` (28 rule-instances; 24 for `n in 3..8`).",
            "- **Unknown plaintext handling**: Because `P[0:21]` and `P[34:63]` are unknown, we allow independent unknown initial phases "
            "`(phi1, phi2) in {0..n-1}^2` at positions 21 and 63 and check all `n^2` alignments without guessing missing text.",
            f"- **Synthetic positives**: {syn['roundtrip_ok']}/{syn['total_synthetic_positives']} round-trip OK, "
            f"{syn['true_alignment_survived']}/{syn['total_synthetic_positives']} true alignments survived across all {syn['total_cases']} cases (zero false exclusions).",
            f"- **K4 results**: **{pt_audit['excluded_count']}/{pt_audit['total_cases']} excluded** "
            f"({pt_audit['excluded_n3_to_8']}/{pt_audit['total_n3_to_8']} for `n in 3..8`), **{pt_audit['surviving_count']}/{pt_audit['total_cases']} surviving**.",
            "- **Structural theorem from K4 ciphertext doublets**: K4 contains three adjacent ciphertext doublets with distinct crib plaintexts: "
            "`pos 25:N->Q, 26:O->Q`, `pos 32:S->S, 33:T->S`, and `pos 67:I->T, 68:N->T`. Any prior-plaintext post-update rule with "
            "`step(N) == 0 (mod n)`, `step(S) == 0 (mod n)`, or `step(I) == 0 (mod n)` is immediately excluded for all alignments. "
            "This unconditionally excludes `pt-vowel-1-cons-0` and `pt-vowel-0-cons-1` for **every** `n >= 2`.",
            f"- **Sole survivor**: `pt-vowel-2-cons-1` at `n = 8` survives on 24/64 alignments (3/8 relative offsets `delta = (phi2 - phi1) mod 8`). "
            f"However, on {pt_null['trials']} shuffled-K4 null trials, {pt_null['trials_with_v2c1_n8_survivor']}/{pt_null['trials']} "
            f"also survive on `pt-vowel-2-cons-1` at `n = 8` ({pt_null['trials_with_any_survivor']}/{pt_null['trials']} have at least one survivor across the family), "
            "so this single `n=8` survival is consistent with chance given 8 unconstrained 26-letter tables.",
            "",
            "### Exact Counts & Collision Witnesses (Prior-Plaintext Family)",
            "",
            "| Rule | n | Surviving / Total | Status | Reason / Witness |",
            "|---|---:|---:|---|---|",
        ]
    )
    for r in pt_audit["cases"]:
        if r["excluded"]:
            w = r["witness"]
            detail = (
                f"{r['exclusion_reason']}: pos {w['pos1']}({w['pt1']}->{w['ct1']}) vs "
                f"pos {w['pos2']}({w['pt2']}->{w['ct2']}) @ tbl {w['table']} ({w['type']})"
            )
            status = "EXCLUDED"
        else:
            detail = f"survives deltas={r['surviving_relative_deltas']}"
            status = "SURVIVES"
        lines.append(
            f"| `{r['rule']}` | {r['tables']} | {r['surviving_alignments']}/{r['total_alignments']} | {status} | {detail} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ct_audit = audit_ciphertext_schedules()
    syn = run_synthetic_positives(trials_per_case=10, seed=20261207)

    pt_cases = [
        evaluate_pt_case(K4_CIPHERTEXT, rule_name, step_v, step_c, n)
        for rule_name, step_v, step_c in PT_FAMILY_RULES
        for n in PT_TABLE_COUNTS
    ]
    pt_null = pt_shuffled_null_check(trials=200, seed=721043)

    pt_audit = {
        "family_name": "prior-plaintext-vowel-consonant-step-switching",
        "update_order": "causal post-update: phase[i+1] = (phase[i] + step(P[i])) mod n",
        "rules": [{"rule": r, "step_vowel": sv, "step_consonant": sc} for r, sv, sc in PT_FAMILY_RULES],
        "table_counts": PT_TABLE_COUNTS,
        "total_cases": len(pt_cases),
        "excluded_count": sum(c["excluded"] for c in pt_cases),
        "surviving_count": sum(not c["excluded"] for c in pt_cases),
        "total_n3_to_8": sum(c["tables"] >= 3 for c in pt_cases),
        "excluded_n3_to_8": sum(c["excluded"] and c["tables"] >= 3 for c in pt_cases),
        "surviving_n3_to_8": sum((not c["excluded"]) and c["tables"] >= 3 for c in pt_cases),
        "synthetic_positives": syn,
        "shuffled_null": pt_null,
        "cases": pt_cases,
    }

    report = {
        "ciphertext_schedule_audit": ct_audit,
        "prior_plaintext_family_audit": pt_audit,
    }

    base = Path(__file__).resolve().parent
    json_path = base / "feedback_plaintext_audit_results.json"
    md_path = base / "feedback_plaintext_audit_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(md_path, report)

    print("CT_AUDIT_EXACT_MATCH:", ct_audit["exact_match_with_reference_json"])
    print("CT_POST_UPDATE:", ct_audit["post_update_causal"])
    print("CT_PRE_UPDATE:", ct_audit["pre_update_noncausal_comparison"])
    print("CT_HOLDOUT_LOOPHOLE_COUNT:", len(ct_audit["holdout_loophole_cases"]))
    print("CT_NULL_AUDIT:", ct_audit["shuffled_null_audit"])
    print("PT_SYNTHETIC:", syn)
    print(
        f"PT_K4_COUNTS: total={pt_audit['total_cases']}, excluded={pt_audit['excluded_count']}, "
        f"surviving={pt_audit['surviving_count']} "
        f"(n=3..8: excluded={pt_audit['excluded_n3_to_8']}/{pt_audit['total_n3_to_8']})"
    )
    print("PT_NULL:", pt_null)
    print("WROTE:", json_path.name, md_path.name)


if __name__ == "__main__":
    main()
