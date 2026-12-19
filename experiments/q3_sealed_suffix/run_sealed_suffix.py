#!/usr/bin/env python3
"""Sealed-Suffix Predictive Test for Quagmire III CT-Autokey x 20,860 Transpositions.

Protocol (strictly zero suffix leakage):
  1. Fixed English bigram LM trained ONLY on data/enable1_4_16.txt (separated from synthetic prose).
  2. Training region: 1-based 1..21 and 35..63 (50 chars, 48 internal bigrams, no crib-crossing n-grams).
  3. Sealed suffix:   1-based 75..97 (23 chars, 22 internal bigrams, NEVER accessed during key search).
  4. Calibration gate: 12 distinct 97-char held-out English synthetic ciphers.
     Must achieve >= 6/12 with >= 12/23 exact suffix letters recovered by Rank-1 key before
     evaluating Real K4 and 50 frequency-preserving K4 shuffles.
  5. Every frozen Top-1 key (synthetics, shuffles, Real K4) is SHA-256 hashed BEFORE suffix scoring
     and independently forward re-encrypted 97/97 with 24/24 crib check.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
SEALED_EXE = OUT_DIR / "sealed_rs" / "target" / "release" / "sealed_rs.exe"
TRANS_BANK = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"
ENABLE_WORDS = ROOT / "data" / "enable1_4_16.txt"
BG_FILE = OUT_DIR / "bigram_table.txt"

A2I = {c: i for i, c in enumerate(STD_ALPHABET)}


# ===========================================================================
# 1. Fixed Separated Bigram Language Model (data/enable1_4_16.txt ONLY)
# ===========================================================================

def build_and_save_bigram_lm() -> list[list[float]]:
    counts = [[1.0] * 26 for _ in range(26)]
    with open(ENABLE_WORDS, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip().upper()
            for a, b in zip(w, w[1:]):
                if a in A2I and b in A2I:
                    counts[A2I[a]][A2I[b]] += 1.0
    total = sum(sum(r) for r in counts)
    bg = [[math.log(c / total) for c in r] for r in counts]
    lines = [" ".join(f"{v:.8f}" for v in row) for row in bg]
    BG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return bg


def score_suffix_23(pt_97: str, bg: list[list[float]]) -> float:
    """Strictly sealed suffix score: ONLY internal bigrams within [74:97] (22 bigrams)."""
    suf = pt_97[74:97]
    assert len(suf) == 23
    return sum(bg[A2I[a]][A2I[b]] for a, b in zip(suf, suf[1:])) / 22.0


# ===========================================================================
# 2. Independent Forward Encryption Verifier (Supports Both Orders & Dirs)
# ===========================================================================

def indep_encrypt(
    pt: str, alphabet: str, primer: str, perm: list[int], order: str, direction: str, lag: int, mode: str
) -> str:
    assert len(pt) == 97 and len(alphabet) == 26 and len(set(alphabet)) == 26
    assert len(primer) == lag and len(perm) == 97
    pos_of = {ch: i for i, ch in enumerate(alphabet)}

    def q3_ct_enc(seq: list[str]) -> list[str]:
        ct = [""] * 97
        if direction == "fwd":
            for j in range(97):
                k_ch = primer[j] if j < lag else ct[j - lag]
                a, b = pos_of[seq[j]], pos_of[k_ch]
                c = (a + b) % 26 if mode == "Vig" else ((b - a) % 26 if mode == "Beau" else (a - b) % 26)
                ct[j] = alphabet[c]
        elif direction == "rev":
            for j in range(96, -1, -1):
                k_ch = primer[j - (97 - lag)] if j >= 97 - lag else ct[j + lag]
                a, b = pos_of[seq[j]], pos_of[k_ch]
                c = (a + b) % 26 if mode == "Vig" else ((b - a) % 26 if mode == "Beau" else (a - b) % 26)
                ct[j] = alphabet[c]
        else:
            raise ValueError(direction)
        return ct

    if order == "Sub->Trans":
        mid = q3_ct_enc(list(pt))
        out = [mid[perm[j]] for j in range(97)]
    elif order == "Trans->Sub":
        mid = [pt[perm[j]] for j in range(97)]
        out = q3_ct_enc(mid)
    else:
        raise ValueError(order)
    return "".join(out)


def load_trans_bank_subset(names: set[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    with open(TRANS_BANK, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            name, vals = line.strip().split("\t")
            if name in names:
                out[name] = [int(x) for x in vals.split(",")]
    return out


def run_sealed_rs(ct: str, target_spec: str = "", node_cap: int = 250000, threads: int = 6) -> dict[str, Any]:
    cmd = [
        str(SEALED_EXE),
        "--trans-file", str(TRANS_BANK),
        "--bg-file", str(BG_FILE),
        "--ct", ct,
        "--node-cap", str(node_cap),
        "--threads", str(threads),
    ]
    if target_spec:
        cmd += ["--target-spec", target_spec]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


# ===========================================================================
# 3. Twelve Distinct Held-Out English 97-Char Synthetic Passages
# ===========================================================================

def make_97(seg1: str, seg2: str, seg3: str) -> str:
    s1 = "".join(c for c in seg1.upper() if "A" <= c <= "Z")[:21]
    s2 = "".join(c for c in seg2.upper() if "A" <= c <= "Z")[:29]
    s3 = "".join(c for c in seg3.upper() if "A" <= c <= "Z")[:23]
    pt = s1 + "EASTNORTHEAST" + s2 + "BERLINCLOCK" + s3
    assert len(pt) == 97
    assert all(pt[p] == ch for p, ch in CRIB_CHARS.items())
    return pt


SYNTH_PASSAGES = [
    make_97("THELIGHTSOFTHEHARBORW", "ACROSSTHEDARKWATEROFTHECHANNE", "SLOWLYINTOTHEQUIETNIGHT"),
    make_97("UNDERTHESTONESTAIRSOF", "ASECRETPASSAGELEDTOWARDSTHEOL", "WHEREANCIENTMAPSKEPTWAT"),
    make_97("WHENAUTUMNWINDSBLOWOV", "SHADOWSCREEPALONGTHECOURTYARD", "STRIKESMIDNIGHTINTHEFOG"),
    make_97("BEHINDTHECOPPERSCREEN", "CARVEDLETTERSHOLDTHEMEMORYOFA", "ACROSSDESERTSANDSILENTS"),
    make_97("MORNINGMISTROSEABOVET", "DISTANTBELLSRANGTHROUGHTHEVAL", "UNTILTHESUNLIGHTREACHED"),
    make_97("DEEPBENEATHTHEGRANITE", "IRONDOORSGUARDEDTHELONGFORGOT", "SEALEDWITHWAXANDSILENCE"),
    make_97("TRAVELERSFOLLOWEDTHEO", "COMPASSPATTERNSGUIDEDTHEIRWAY", "THROUGHTHEWINTERFORESTS"),
    make_97("SILENTWATCHERSSTOODBY", "LANTERNSGLOWEDSOFTLYBEHINDTHE", "WAITINGFORTHEFIRSTSIGNA"),
    make_97("EVERYSTEPALONGTHENARR", "ECHOEDFAINTLYAGAINSTTHEARCHED", "BEFOREANOTHERDOOROPENED"),
    make_97("NORTHERNSTARSSHONEBRI", "OVERTHESLEEPINGROOFTOPSOFTHEC", "WHILETHECOLDWINDTURNEDE"),
    make_97("CAREFULHANDSTRACEDTHE", "HIDDENLINESINSIDETHEOLDLEATHE", "REVEALINGANUNEXPECTEDPA"),
    make_97("AFTERTHEHEAVYRAINCEAS", "CLEARWATERFLOWEDDOWNTHESTONEC", "INTOATRANQUILGARDENPOOL"),
]

SYNTH_SPECS = [
    ("col_w7_3051624", "Sub->Trans", "fwd", 5, "Vig"),
    ("amsco_w6_s2_chk_415032", "Trans->Sub", "fwd", 7, "Beau"),
    ("mysz_w6_000001", "Sub->Trans", "rev", 9, "VarBeau"),
    ("dbl_rotCW10_rotCCW11", "Trans->Sub", "rev", 4, "Vig"),
    ("col_w6_415023", "Sub->Trans", "rev", 6, "Beau"),
    ("rail_r5_o2", "Trans->Sub", "fwd", 8, "VarBeau"),
    ("amsco_w5_s1_seq_20413", "Sub->Trans", "fwd", 4, "VarBeau"),
    ("spiral_cw_w8", "Trans->Sub", "rev", 6, "Beau"),
    ("row_boust_w9_s0", "Sub->Trans", "rev", 7, "Vig"),
    ("col_w5_24031_inv", "Trans->Sub", "fwd", 5, "Vig"),
    ("rail_r7_o3_inv", "Sub->Trans", "fwd", 8, "Beau"),
    ("amsco_w4_s2_chk_3021", "Trans->Sub", "rev", 3, "VarBeau"),
]


def main() -> None:
    t0 = time.perf_counter()
    bg = build_and_save_bigram_lm()
    bg_sha = hashlib.sha256(BG_FILE.read_bytes()).hexdigest()[:16]
    print(f"Built separated bigram LM from enable1_4_16.txt (sha256={bg_sha})", flush=True)

    # Load all needed transpositions for synthetic encryption + verification
    all_trans_cache = load_trans_bank_subset({s[0] for s in SYNTH_SPECS})

    # ------------------------------------------------------------------
    # Phase 1: 12-Synthetic Calibration Gate
    # ------------------------------------------------------------------
    print("\n=== [Phase 1] 12-Synthetic Calibration Gate (need >=6/12 with >=12/23 suffix exact) ===", flush=True)
    rng = random.Random(20261207)
    synth_results = []
    n_pass_12_of_23 = 0

    for idx, (pt_true, (tname, order, direction, lag, mode)) in enumerate(zip(SYNTH_PASSAGES, SYNTH_SPECS), start=1):
        al_l = list(STD_ALPHABET)
        rng.shuffle(al_l)
        al_true = "".join(al_l)
        pr_true = "".join(rng.choice(STD_ALPHABET) for _ in range(lag))
        perm = all_trans_cache[tname]
        ct = indep_encrypt(pt_true, al_true, pr_true, perm, order, direction, lag, mode)
        tgt_spec = f"{tname}|{order}|{direction}|L={lag}|{mode}"

        res = run_sealed_rs(ct, target_spec=tgt_spec, node_cap=250000, threads=6)
        top1 = res["top1"]
        assert top1 is not None, f"Synthetic #{idx} returned no SAT top1!"

        # Freeze & hash BEFORE suffix scoring!
        freeze_hash = hashlib.sha256(json.dumps(top1, sort_keys=True).encode()).hexdigest()[:16]

        # Independent 97/97 re-encryption check
        if top1["trans"] not in all_trans_cache:
            all_trans_cache.update(load_trans_bank_subset({top1["trans"]}))
        reenc = indep_encrypt(
            top1["pt_full"], top1["alphabet"], top1["primer"],
            all_trans_cache[top1["trans"]], top1["order"], top1["dir"], top1["lag"], top1["mode"]
        )
        assert reenc == ct, f"Synthetic #{idx} top1 failed independent 97/97 re-encryption!"
        assert all(top1["pt_full"][p] == ch for p, ch in CRIB_CHARS.items())

        # Now unseal suffix [74:97]
        suf_exact = sum(a == b for a, b in zip(top1["pt_full"][74:97], pt_true[74:97]))
        suf_bg = round(score_suffix_23(top1["pt_full"], bg), 5)
        passed = suf_exact >= 12
        if passed:
            n_pass_12_of_23 += 1
        rec = {
            "idx": idx,
            "true_spec": tgt_spec,
            "target_spec_sat": res["target_spec_sat"],
            "target_spec_undetermined": res["target_spec_undetermined"],
            "sat_settings": res["sat_settings"],
            "undetermined_settings": res["undetermined_settings"],
            "rank1_spec": top1["setting_id"],
            "rank1_matches_true": (top1["setting_id"] == tgt_spec),
            "train_score": top1["train_score"],
            "freeze_sha256": freeze_hash,
            "suffix_exact_23": suf_exact,
            "suffix_det_D": top1["suffix_free_mask"].count("D"),
            "suffix_free_mask": top1["suffix_free_mask"],
            "suffix_bg_score": suf_bg,
            "passed_12_of_23": passed,
            "elapsed_s": res["elapsed_s"],
        }
        synth_results.append(rec)
        print(
            f"  Synth #{idx:02d} ({tgt_spec}): rank1_match={rec['rank1_matches_true']} "
            f"tgt_sat={rec['target_spec_sat']} suf_exact={suf_exact}/23 (D={rec['suffix_det_D']}) "
            f"suf_bg={suf_bg:.4f} ({res['elapsed_s']:.2f}s)",
            flush=True,
        )

    gate_passed = (n_pass_12_of_23 >= 6)
    print(f"\nCalibration Gate: {n_pass_12_of_23}/12 >= 12/23 suffix exact -> {'PASSED' if gate_passed else 'FAILED'}", flush=True)

    # Write synthetics_12.tsv
    syn_tsv = ["idx\ttrue_spec\trank1_spec\trank1_match\ttgt_sat\ttgt_undet\tsat_cnt\tundet_cnt\ttrain_score\tsuf_exact_23\tsuf_D\tsuf_bg\tfreeze_sha"]
    for r in synth_results:
        syn_tsv.append(
            f"{r['idx']}\t{r['true_spec']}\t{r['rank1_spec']}\t{r['rank1_matches_true']}\t"
            f"{r['target_spec_sat']}\t{r['target_spec_undetermined']}\t{r['sat_settings']}\t{r['undetermined_settings']}\t"
            f"{r['train_score']:.5f}\t{r['suffix_exact_23']}\t{r['suffix_det_D']}\t{r['suffix_bg_score']:.5f}\t{r['freeze_sha256']}"
        )
    (OUT_DIR / "synthetics_12.tsv").write_text("\n".join(syn_tsv) + "\n", encoding="utf-8")

    k4_out = None
    shuf_results = []
    n_shuf_ge_k4 = None

    if gate_passed:
        # ------------------------------------------------------------------
        # Phase 2: Real K4 (Freeze BEFORE Unsealing Suffix!)
        # ------------------------------------------------------------------
        print("\n=== [Phase 2] Real K4 Sealed-Suffix Evaluation ===", flush=True)
        k4_res = run_sealed_rs(K4_CIPHERTEXT, node_cap=250000, threads=6)
        k4_top1 = k4_res["top1"]
        assert k4_top1 is not None
        k4_freeze_hash = hashlib.sha256(json.dumps(k4_top1, sort_keys=True).encode()).hexdigest()
        (OUT_DIR / "k4_frozen_top1.json").write_text(
            json.dumps({"freeze_sha256": k4_freeze_hash, "top1": k4_top1}, indent=2), encoding="utf-8"
        )
        # Independent 97/97 re-encryption
        if k4_top1["trans"] not in all_trans_cache:
            all_trans_cache.update(load_trans_bank_subset({k4_top1["trans"]}))
        k4_reenc = indep_encrypt(
            k4_top1["pt_full"], k4_top1["alphabet"], k4_top1["primer"],
            all_trans_cache[k4_top1["trans"]], k4_top1["order"], k4_top1["dir"], k4_top1["lag"], k4_top1["mode"]
        )
        assert k4_reenc == K4_CIPHERTEXT, "Real K4 top1 failed independent 97/97 re-encryption!"
        assert all(k4_top1["pt_full"][p] == ch for p, ch in CRIB_CHARS.items())

        # Unseal K4 suffix [74:97]
        k4_suf_bg = round(score_suffix_23(k4_top1["pt_full"], bg), 5)
        k4_out = {
            "sat_settings": k4_res["sat_settings"],
            "undetermined_settings": k4_res["undetermined_settings"],
            "elapsed_s": k4_res["elapsed_s"],
            "freeze_sha256": k4_freeze_hash[:16],
            "reenc_97_verified": True,
            "top1": k4_top1,
            "sealed_suffix_23": k4_top1["pt_full"][74:97],
            "suffix_bg_score": k4_suf_bg,
            "suffix_det_D": k4_top1["suffix_free_mask"].count("D"),
            "suffix_primer_P": k4_top1["suffix_free_mask"].count("P"),
            "suffix_unused_U": k4_top1["suffix_free_mask"].count("U"),
        }
        print(
            f"  Real K4 top1: {k4_top1['setting_id']} | train_score={k4_top1['train_score']:.5f} | "
            f"suffix_23={k4_out['sealed_suffix_23']} (mask={k4_top1['suffix_free_mask']}) | "
            f"suffix_bg={k4_suf_bg:.5f} | sat={k4_res['sat_settings']} undet={k4_res['undetermined_settings']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Phase 3: 50 Frequency-Preserving K4 Shuffles
        # ------------------------------------------------------------------
        N_SHUF = 50
        print(f"\n=== [Phase 3] {N_SHUF} Frequency-Preserving K4 Shuffles ===", flush=True)
        shuf_rng = random.Random(2026120799)
        for s_idx in range(1, N_SHUF + 1):
            chars = list(K4_CIPHERTEXT)
            shuf_rng.shuffle(chars)
            s_ct = "".join(chars)
            s_res = run_sealed_rs(s_ct, node_cap=250000, threads=6)
            st1 = s_res["top1"]
            assert st1 is not None
            s_freeze = hashlib.sha256(json.dumps(st1, sort_keys=True).encode()).hexdigest()[:16]
            if st1["trans"] not in all_trans_cache:
                all_trans_cache.update(load_trans_bank_subset({st1["trans"]}))
            s_reenc = indep_encrypt(
                st1["pt_full"], st1["alphabet"], st1["primer"],
                all_trans_cache[st1["trans"]], st1["order"], st1["dir"], st1["lag"], st1["mode"]
            )
            assert s_reenc == s_ct
            s_bg = round(score_suffix_23(st1["pt_full"], bg), 5)
            shuf_results.append({
                "idx": s_idx,
                "sat_settings": s_res["sat_settings"],
                "undetermined_settings": s_res["undetermined_settings"],
                "rank1_spec": st1["setting_id"],
                "train_score": st1["train_score"],
                "suffix_bg_score": s_bg,
                "suffix_det_D": st1["suffix_free_mask"].count("D"),
                "freeze_sha256": s_freeze,
                "elapsed_s": s_res["elapsed_s"],
            })
            if s_idx % 10 == 0 or s_idx == N_SHUF:
                ge_so_far = sum(1 for r in shuf_results if r["suffix_bg_score"] >= k4_suf_bg)
                print(f"  Shuffle {s_idx:02d}/{N_SHUF}: suf_bg={s_bg:.5f} | shuffles >= K4 so far: {ge_so_far}/{s_idx}", flush=True)

        n_shuf_ge_k4 = sum(1 for r in shuf_results if r["suffix_bg_score"] >= k4_suf_bg)
        sh_tsv = ["idx\tsat_cnt\tundet_cnt\trank1_spec\ttrain_score\tsuf_bg\tsuf_D\tfreeze_sha"]
        for r in shuf_results:
            sh_tsv.append(
                f"{r['idx']}\t{r['sat_settings']}\t{r['undetermined_settings']}\t{r['rank1_spec']}\t"
                f"{r['train_score']:.5f}\t{r['suffix_bg_score']:.5f}\t{r['suffix_det_D']}\t{r['freeze_sha256']}"
            )
        (OUT_DIR / "shuffles_50.tsv").write_text("\n".join(sh_tsv) + "\n", encoding="utf-8")

    summary = {
        "lm_corpus": "data/enable1_4_16.txt",
        "lm_sha256": bg_sha,
        "node_cap": 250000,
        "calibration_gate": {
            "n_synthetics": 12,
            "n_passed_12_of_23": n_pass_12_of_23,
            "gate_passed": gate_passed,
            "synthetics": synth_results,
        },
        "real_k4": k4_out,
        "shuffles_50": {
            "n_shuffles": len(shuf_results),
            "n_shuffles_ge_k4": n_shuf_ge_k4,
            "empirical_p_ge": round((n_shuf_ge_k4 + 1) / (len(shuf_results) + 1), 4) if n_shuf_ge_k4 is not None else None,
            "shuffle_suf_bg_min": min(r["suffix_bg_score"] for r in shuf_results) if shuf_results else None,
            "shuffle_suf_bg_median": round(sorted(r["suffix_bg_score"] for r in shuf_results)[len(shuf_results) // 2], 5) if shuf_results else None,
            "shuffle_suf_bg_max": max(r["suffix_bg_score"] for r in shuf_results) if shuf_results else None,
            "rows": shuf_results,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json = OUT_DIR / "sealed_suffix_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()[:16]
    print(f"\n=== ALL DONE in {summary['total_elapsed_s']}s. Wrote {out_json.name} (sha256={sha}) ===", flush=True)
    if n_shuf_ge_k4 is not None:
        print(f"FINAL COMPARISON: shuffles with suffix_bg >= K4 ({k4_out['suffix_bg_score']:.5f}): {n_shuf_ge_k4}/50 (p={(n_shuf_ge_k4+1)/51:.4f})", flush=True)


if __name__ == "__main__":
    main()
