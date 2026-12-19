#!/usr/bin/env python3
"""Refined Gromark Plaintext Recovery Campaign:
- Stage 1: Blind synthetic validation on the exact 16 held-out pg120/pg36 natural English cases
  (measuring recovery strictly beyond logically forced non-crib letters + non-crib word segmentation)
- Stage 2: Identical whole 43-primer selection + top-5 deep refinement schedule run on BOTH
  real K4 AND 3 matched K4 non-crib ciphertext shuffles (paying the exact 43-primer multiplicity!)

Strict constraints: <=2 threads, independent Python 97-char re-encryption assert, checkpoints.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "gromark_pt_recovery.exe"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_gromark_tmp"
PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"
DICT_PATH = ROOT / "data" / "enable1_4_16.txt"
CHECKPOINT_PATH = OUT_DIR / "checkpoints.jsonl"

CRIB_SET = set(CRIB_CHARS.keys())
NON_CRIB_POS = [i for i in range(97) if i not in CRIB_SET]
STRETCHES = [(0, 21), (34, 63), (74, 97)]  # 3 non-crib stretches: len 21 + 29 + 23 = 73

COMMON_SHORT = {
    "A", "I", "OF", "TO", "IN", "IS", "IT", "ON", "BY", "AS", "AT", "OR", "AN", "BE",
    "WE", "HE", "NO", "SO", "DO", "GO", "UP", "MY", "IF", "ME", "US", "THE", "AND",
    "FOR", "ARE", "BUT", "NOT", "YOU", "ALL", "CAN", "HER", "WAS", "ONE", "OUR", "OUT",
    "DAY", "GET", "HAS", "HIM", "HIS", "HOW", "MAN", "NEW", "NOW", "OLD", "SEE", "TWO",
    "WAY", "WHO", "ITS", "LET", "PUT", "SAY", "SHE", "TOO", "USE", "HAD", "DID", "MAY",
}


def load_word_set() -> set[str]:
    words = set(COMMON_SHORT)
    if DICT_PATH.exists():
        for line in DICT_PATH.read_text(encoding="utf-8").splitlines():
            w = line.strip().upper()
            if 4 <= len(w) <= 16 and w.isalpha():
                words.add(w)
    return words


def word_seg_coverage(pt: str, words: set[str]) -> tuple[int, list[str]]:
    """DP maximum character coverage by dictionary words (len >= 3 weighted) strictly on the 3 non-crib stretches."""
    tot_cov = 0
    found_words = []
    for a, b in STRETCHES:
        s = pt[a:b]
        L = len(s)
        dp = [(0, -1, "") for _ in range(L + 1)]
        for i in range(1, L + 1):
            # Option 1: skip 1 char
            dp[i] = (dp[i - 1][0], i - 1, "")
            # Option 2: match word of len >= 3 (avoiding trivial 1-2 char noise)
            for l in range(3, min(16, i) + 1):
                w = s[i - l : i]
                if w in words:
                    cand = dp[i - l][0] + l
                    if cand > dp[i][0]:
                        dp[i] = (cand, i - l, w)
        tot_cov += dp[L][0]
        cur = L
        ws = []
        while cur > 0:
            _, prev, w = dp[cur]
            if w:
                ws.append(w)
            cur = prev
        found_words.extend(reversed(ws))
    return tot_cov, found_words


def expand_gromark(primer: str, base: int) -> list[int]:
    k = [int(c) for c in primer]
    for i in range(5, 97):
        k.append((k[i - 5] + k[i - 4]) % base)
    return k


def enc_gromark(pt: str, primer: str, base: int, alpha_p: str, alpha_c: str) -> str:
    p_rank = {ch: i for i, ch in enumerate(alpha_p)}
    k = expand_gromark(primer, base)
    return "".join(alpha_c[(p_rank[pt[i]] + k[i]) % 26] for i in range(97))


def append_checkpoint(stage: str, data: dict) -> None:
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "data": data}) + "\n")


def run_pt(jobs: list[tuple[str, int, str, str]], steps: int, restarts: int) -> dict:
    tsv_path = TMP_DIR / "pt_jobs.tsv"
    tsv_path.write_text("\n".join(f"{lbl}\t{b}\t{pr}\t{ct}" for lbl, b, pr, ct in jobs) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [
            str(SOLVER_BIN),
            "--lm-dir", str(TMP_DIR),
            "--jobs", str(tsv_path),
            "--steps", str(steps),
            "--restarts", str(restarts),
            "--threads", "2",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> None:
    t0 = time.time()
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    words = load_word_set()
    rng = random.Random(20261207)
    audit = json.loads((ROOT / "experiments" / "gromark_plaintext_recovery" / "primers_exact_audit.json").read_text(encoding="utf-8"))
    primers_all = [(10, s["primer"]) for s in audit["base10"]["survivors"]] + [
        (8, s["primer"]) for s in audit["base8"]["survivors"]
    ]
    assert len(primers_all) == 43

    pg120 = (PG_DIR / "pg120.alpha").read_text(encoding="ascii").strip()
    pg36 = (PG_DIR / "pg36.alpha").read_text(encoding="ascii").strip()

    # === STAGE 1: Blind Validation on the exact 16 held-out pg120/pg36 cases ===
    print("=== STAGE 1: Blind Synthetic Validation (16 held-out natural English cases, PT 4x6x120k) ===", flush=True)
    val_primers = [
        (10, "98800"), (10, "26717"), (10, "20707"), (10, "38888"),
        (10, "84393"), (10, "10319"), (10, "30987"), (10, "70460"),
        (8, "00351"), (8, "00537"), (8, "40311"), (8, "40577"),
        (8, "00351"), (8, "00537"), (8, "40311"), (8, "40577"),
    ]
    kw_pairs = [
        ("IMPOUNDED", "DEUBIQUITYLATE"), ("KRYPTOS", "PALIMPSEST"),
        ("ABSCISSA", "BERLINCLOCK"), ("SHADOW", "ILLUSION"),
        ("COMPASS", "LODESTONE"), ("CARTER", "TUTANKHAMEN"),
        ("LANGLEY", "VIRGINIA"), ("CIPHER", "ENIGMA"),
    ]
    specs = {}
    val_jobs = []
    for idx, (base, pr) in enumerate(val_primers):
        src = pg120 if idx % 2 == 0 else pg36
        off = 5000 + idx * 7000
        pt_list = list(src[off : off + 97])
        for pos, ch in CRIB_CHARS.items(): pt_list[pos] = ch
        true_pt = "".join(pt_list)
        if idx % 2 == 0:
            ap = list(STD_ALPHABET); rng.shuffle(ap); alpha_p = "".join(ap)
            ac = list(STD_ALPHABET); rng.shuffle(ac); alpha_c = "".join(ac)
            atype = "random_s26"
        else:
            kw1, kw2 = kw_pairs[(idx // 2) % len(kw_pairs)]
            alpha_p = make_keyed_alphabet(kw1); alpha_c = make_keyed_alphabet(kw2)
            atype = f"keyword({kw1}/{kw2})"
        ct = enc_gromark(true_pt, pr, base, alpha_p, alpha_c)
        lbl = f"planted_{idx:02d}_b{base}_{pr}"
        specs[lbl] = {"true_pt": true_pt, "ct": ct, "alpha_type": atype}
        val_jobs.append((lbl, base, pr, ct))

    val_res = run_pt(val_jobs, steps=120_000, restarts=4)
    pl_rows = []
    for r in val_res["results"]:
        sp = specs[r["label"]]
        assert enc_gromark(r["best_pt"], r["primer"], r["base"], r["alpha_p"], r["alpha_c"]) == sp["ct"]
        m73 = sum(1 for pos in NON_CRIB_POS if r["best_pt"][pos] == sp["true_pt"][pos])
        # Forced non-crib letters are ALWAYS exact; subtract them to get free-hidden recovery!
        forced = r["forced_noncrib"]
        free_h = r["free_hidden"]
        m_free = max(0, m73 - forced)
        wcov, _ = word_seg_coverage(r["best_pt"], words)
        true_wcov, _ = word_seg_coverage(sp["true_pt"], words)
        pl_rows.append({
            "label": r["label"], "alpha_type": sp["alpha_type"],
            "score": r["best_score"], "hidden_73": m73, "forced": forced,
            "free_hidden": free_h, "free_exact": m_free, "free_pct": round(100.0 * m_free / max(1, free_h), 1),
            "free_top2_agree": r["free_top2_agree"], "word_cov_73": wcov, "true_word_cov_73": true_wcov,
        })
        print(f"  {r['label']:22s} {sp['alpha_type']:26s} sc={r['best_score']:7.1f} 73={m73:2d}/73 free={m_free:2d}/{free_h:2d} ({100*m_free/max(1,free_h):5.1f}%) agree={r['free_top2_agree']:2d} wcov={wcov:2d}/{true_wcov:2d}", flush=True)

    n_high = sum(1 for x in pl_rows if x["hidden_73"] >= 61)
    n_perfect = sum(1 for x in pl_rows if x["hidden_73"] >= 70)
    mean_73 = float(np.mean([x["hidden_73"] for x in pl_rows]))
    mean_free_pct = float(np.mean([x["free_pct"] for x in pl_rows]))
    mean_wcov = float(np.mean([x["word_cov_73"] for x in pl_rows]))
    print(f"  [STAGE 1 SUMMARY] elapsed={val_res['elapsed_sec']:.1f}s | mean_73={mean_73:.1f}/73 | mean_free={mean_free_pct:.1f}% | >=61/73: {n_high}/16 | >=70/73: {n_perfect}/16 | mean_wcov={mean_wcov:.1f}/73", flush=True)
    append_checkpoint("stage1_blind_validation", {"mean_73": mean_73, "mean_free_pct": mean_free_pct, "ge61": n_high, "ge70": n_perfect, "cases": pl_rows})

    # === STAGE 2: Identical Whole 43-Primer Selection + Top-5 Deep Refinement on K4 AND 3 Matched Shuffles ===
    def run_43_pipeline(tag: str, ct_str: str) -> dict:
        t_p = time.time()
        jobs43 = [(f"{tag}_b{b}_{pr}", b, pr, ct_str) for b, pr in primers_all]
        r43 = run_pt(jobs43, steps=80_000, restarts=3)  # 1.44M PT steps/primer
        rows43 = r43["results"]
        for r in rows43:
            assert enc_gromark(r["best_pt"], r["primer"], r["base"], r["alpha_p"], r["alpha_c"]) == ct_str
        rows43.sort(key=lambda x: x["best_score"], reverse=True)

        # Top 5 deep refinement (restarts=6, steps=160,000 => 5.76M PT steps/primer)
        top5_keys = [(r["base"], r["primer"]) for r in rows43[:5]]
        jobs_top5 = [(f"{tag}_deep_b{b}_{pr}", b, pr, ct_str) for b, pr in top5_keys]
        r5 = run_pt(jobs_top5, steps=160_000, restarts=6)
        rows5 = r5["results"]
        for r in rows5:
            assert enc_gromark(r["best_pt"], r["primer"], r["base"], r["alpha_p"], r["alpha_c"]) == ct_str
            wcov, wlist = word_seg_coverage(r["best_pt"], words)
            r["word_cov_73"] = wcov
            r["word_seg_words"] = wlist
        rows5.sort(key=lambda x: x["best_score"], reverse=True)
        best = rows5[0]
        print(
            f"  [{tag:10s}] 43-max={rows43[0]['best_score']:7.2f} -> deep-max={best['best_score']:7.2f} "
            f"(b{best['base']} {best['primer']}, free_agree={best['free_top2_agree']}/{best['free_hidden']}, wcov={best['word_cov_73']}/73) "
            f"({time.time()-t_p:.1f}s) pt={best['best_pt']}",
            flush=True,
        )
        return {
            "tag": tag,
            "elapsed_sec": round(time.time() - t_p, 2),
            "stageA_43_max_score": rows43[0]["best_score"],
            "stageB_deep5_max_score": best["best_score"],
            "stageB_deep5_best": best,
            "stageB_deep5_all": rows5,
            "stageA_top10": [
                {"base": r["base"], "primer": r["primer"], "score": r["best_score"], "forced": r["forced_noncrib"], "free_agree": r["free_top2_agree"]}
                for r in rows43[:10]
            ],
        }

    print("\n=== STAGE 2: Identical Whole 43-Primer Selection + Top-5 Deep Refinement (K4 vs 3 Matched Shuffles) ===", flush=True)
    k4_pipe = run_43_pipeline("K4_REAL", K4_CIPHERTEXT)
    append_checkpoint("stage2_k4_real", k4_pipe)

    shuf_pipes = []
    for s_idx in range(1, 4):
        ct_list = list(K4_CIPHERTEXT)
        nc_chars = [ct_list[i] for i in NON_CRIB_POS]
        rng.shuffle(nc_chars)
        for pos, ch in zip(NON_CRIB_POS, nc_chars):
            ct_list[pos] = ch
        ct_shuf = "".join(ct_list)
        sp = run_43_pipeline(f"SHUF_{s_idx}", ct_shuf)
        shuf_pipes.append(sp)
        append_checkpoint(f"stage2_shuf_{s_idx}", sp)

    final = {
        "stage1_blind_16": {
            "mean_73": round(mean_73, 2),
            "mean_free_pct": round(mean_free_pct, 2),
            "ge61_count": n_high,
            "ge70_count": n_perfect,
            "mean_word_cov_73": round(mean_wcov, 2),
            "elapsed_sec": val_res["elapsed_sec"],
            "cases": pl_rows,
        },
        "stage2_k4_real_43plus5": k4_pipe,
        "stage2_matched_shuffles_3": shuf_pipes,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "refined_results.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {final['total_elapsed_sec']:.1f}s. Saved refined_results.json", flush=True)


if __name__ == "__main__":
    main()
