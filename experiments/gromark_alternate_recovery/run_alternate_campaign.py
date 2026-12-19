#!/usr/bin/env python3
"""Alternate Gromark Free-Alphabet Recovery Campaign:
- Stage 1: Full blind primer-selection validation on 2 fresh held-out synthetic ciphertexts
  (enumerating ALL feasible primers for each synthetic ciphertext WITHOUT supplying truth!)
- Stage 2: Tier 1 short decimal 4-digit keys (3301, 6740, 9903) deep PT on K4 vs 3 matched shuffles
- Stage 3: Full 79-primer alternate family (B10L4: 3, B7L5: 1, B9L5: 23, B12L5: 52) selection +
  top-5 deep refinement on K4 vs 2 matched full-79-primer K4 non-crib shuffles.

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

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.gromark_alternate_recovery.enumerate_alternate_primers import (
    canonical_affine_stream,
    enumerate_family,
    expand_gromark,
)
from experiments.gromark_refined_recovery.run_refined_campaign import (
    load_word_set,
    word_seg_coverage,
)
from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "gromark_pt_recovery.exe"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_gromark_tmp"
PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"
CHECKPOINT_PATH = OUT_DIR / "checkpoints.jsonl"

CRIB_SET = set(CRIB_CHARS.keys())
NON_CRIB_POS = [i for i in range(97) if i not in CRIB_SET]


def enc_gromark_gen(pt: str, primer: tuple[int, ...], base: int, alpha_p: str, alpha_c: str) -> str:
    p_rank = {ch: i for i, ch in enumerate(alpha_p)}
    k = expand_gromark(primer, base)
    return "".join(alpha_c[(p_rank[pt[i]] + k[i]) % 26] for i in range(97))


def append_checkpoint(stage: str, data: dict) -> None:
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "data": data}) + "\n")


def run_pt(jobs: list[tuple[str, int, str, str]], steps: int, restarts: int) -> dict:
    tsv_path = TMP_DIR / "alt_pt_jobs.tsv"
    tsv_path.write_text("\n".join(f"{lbl}\t{b}\t{pr_csv}\t{ct}" for lbl, b, pr_csv, ct in jobs) + "\n", encoding="utf-8")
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
    rng = random.Random(202612079)
    pg120 = (PG_DIR / "pg120.alpha").read_text(encoding="ascii").strip()
    pg36 = (PG_DIR / "pg36.alpha").read_text(encoding="ascii").strip()

    alt_frozen = json.loads((OUT_DIR / "alternate_primers_frozen.json").read_text(encoding="utf-8"))
    alt_79 = alt_frozen["unique_primers"]
    assert len(alt_79) == 79
    b10l4_3 = [p for p in alt_79 if p["base"] == 10 and p["length"] == 4]
    assert len(b10l4_3) == 3

    # === STAGE 1: Full Blind Primer-Selection Validation (NO TRUE PRIMER SUPPLIED!) ===
    print("=== STAGE 1: Full Blind Primer-Selection Validation (WITHOUT supplying true primer!) ===", flush=True)
    blind_specs = [
        ("blind_B10_L4", 10, 4, (3, 3, 0, 1), pg120[12000:12097], make_keyed_alphabet("TREASURE"), make_keyed_alphabet("ISLAND")),
        ("blind_B9_L5", 9, 5, (4, 1, 7, 2, 5), pg36[22000:22097], make_keyed_alphabet("MARTIAN"), make_keyed_alphabet("CYLINDER")),
    ]
    blind_results = []
    for tag, base, L, true_pr, raw_pt, ap, ac in blind_specs:
        pt_list = list(raw_pt)
        for pos, ch in CRIB_CHARS.items():
            pt_list[pos] = ch
        true_pt = "".join(pt_list)
        ct = enc_gromark_gen(true_pt, true_pr, base, ap, ac)
        true_canon = canonical_affine_stream(expand_gromark(true_pr, base))

        # Blindly enumerate ALL feasible primers of THIS synthetic ciphertext!
        survs = enumerate_family(base, L, ct_str=ct)
        # Deduplicate shift-isomorphic streams
        uniq_survs = []
        seen_c = set()
        for s in survs:
            cs = s["canon_stream"]
            if cs not in seen_c:
                seen_c.add(cs)
                uniq_survs.append(s)

        jobs = [(f"{tag}_{s['primer_str']}", base, s["primer_csv"], ct) for s in uniq_survs]
        res = run_pt(jobs, steps=100_000, restarts=4)
        rows = res["results"]
        for r in rows:
            pr_t = tuple(int(x) for x in r["primer"].split(","))
            assert enc_gromark_gen(r["best_pt"], pr_t, base, r["alpha_p"], r["alpha_c"]) == ct
        rows.sort(key=lambda x: x["best_score"], reverse=True)
        top = rows[0]
        top_pr = tuple(int(x) for x in top["primer"].split(","))
        top_canon = canonical_affine_stream(expand_gromark(top_pr, base))
        true_branch_recovered = (top_canon == true_canon)
        m73 = sum(1 for pos in NON_CRIB_POS if top["best_pt"][pos] == true_pt[pos])
        forced = top["forced_noncrib"]
        free_h = top["free_hidden"]
        m_free = max(0, m73 - forced)
        wcov, _ = word_seg_coverage(top["best_pt"], words)
        twcov, _ = word_seg_coverage(true_pt, words)

        rec = {
            "tag": tag, "base": base, "length": L,
            "true_primer": ",".join(str(x) for x in true_pr),
            "blind_raw_feasible_primers": len(survs),
            "blind_unique_primers_tested": len(uniq_survs),
            "top1_primer": top["primer"],
            "true_branch_ranked_1": true_branch_recovered,
            "top1_score": top["best_score"],
            "top2_score": rows[1]["best_score"] if len(rows) > 1 else None,
            "hidden_73_exact": m73,
            "forced_noncrib": forced,
            "free_hidden": free_h,
            "free_exact": m_free,
            "free_pct": round(100.0 * m_free / max(1, free_h), 1),
            "free_top2_agree": top["free_top2_agree"],
            "word_cov_73": wcov, "true_word_cov_73": twcov,
            "elapsed_sec": res["elapsed_sec"],
        }
        blind_results.append(rec)
        print(
            f"  [{tag}] blind_surv={len(uniq_survs):2d} | true_branch_#1={true_branch_recovered} "
            f"| top1={top['primer']} sc={top['best_score']:.1f} (2nd={rec['top2_score']}) "
            f"| 73={m73}/73 free={m_free}/{free_h} ({rec['free_pct']}%) wcov={wcov}/{twcov} ({res['elapsed_sec']:.1f}s)",
            flush=True,
        )
    append_checkpoint("stage1_full_blind_selection", {"cases": blind_results})

    # === STAGE 2: Tier 1 Short Decimal 4-Digit Keys (3301, 6740, 9903) Deep PT (K4 vs 3 Matched Shuffles) ===
    print("\n=== STAGE 2: Tier 1 Short Decimal B10 L=4 (3301, 6740, 9903) Deep PT (K4 vs 3 Shuffles) ===", flush=True)
    def run_b10l4(tag: str, ct_str: str) -> dict:
        jobs = [(f"{tag}_B10L4_{p['primer_str']}", 10, p["primer_csv"], ct_str) for p in b10l4_3]
        res = run_pt(jobs, steps=160_000, restarts=6)
        rows = res["results"]
        for r in rows:
            pr_t = tuple(int(x) for x in r["primer"].split(","))
            assert enc_gromark_gen(r["best_pt"], pr_t, 10, r["alpha_p"], r["alpha_c"]) == ct_str
            wcov, wlist = word_seg_coverage(r["best_pt"], words)
            r["word_cov_73"] = wcov
            r["word_seg_words"] = wlist
        rows.sort(key=lambda x: x["best_score"], reverse=True)
        b = rows[0]
        print(f"  [{tag:10s}] B10L4 max={b['best_score']:7.2f} ({b['primer']}, forced={b['forced_noncrib']}, free_agree={b['free_top2_agree']}/{b['free_hidden']}, wcov={b['word_cov_73']}/73) pt={b['best_pt']}", flush=True)
        return {"tag": tag, "max_score": b["best_score"], "results": rows, "elapsed_sec": res["elapsed_sec"]}

    shuf_cts = []
    for s_idx in range(1, 4):
        ct_list = list(K4_CIPHERTEXT)
        nc = [ct_list[i] for i in NON_CRIB_POS]
        rng.shuffle(nc)
        for pos, ch in zip(NON_CRIB_POS, nc): ct_list[pos] = ch
        shuf_cts.append("".join(ct_list))

    tier1_k4 = run_b10l4("K4_REAL", K4_CIPHERTEXT)
    tier1_shufs = [run_b10l4(f"SHUF_{i+1}", shuf_cts[i]) for i in range(3)]
    append_checkpoint("stage2_tier1_b10l4", {"k4": tier1_k4, "shuffles": tier1_shufs})

    # === STAGE 3: Full 79-Primer Alternate Family (K4 vs 2 Matched Full-79-Primer Shuffles) ===
    print("\n=== STAGE 3: Full 79-Primer Alternate Family (B10L4+B7L5+B9L5+B12L5, K4 vs 2 Matched Shuffles) ===", flush=True)
    def run_79_pipeline(tag: str, ct_str: str) -> dict:
        tp = time.time()
        jobs79 = [(f"{tag}_{p['tag']}", p["base"], p["primer_csv"], ct_str) for p in alt_79]
        r79 = run_pt(jobs79, steps=80_000, restarts=2)
        rows79 = r79["results"]
        for r in rows79:
            pr_t = tuple(int(x) for x in r["primer"].split(","))
            assert enc_gromark_gen(r["best_pt"], pr_t, r["base"], r["alpha_p"], r["alpha_c"]) == ct_str
        rows79.sort(key=lambda x: x["best_score"], reverse=True)

        # Top 5 deep refinement (restarts=6, steps=160,000)
        jobs5 = [(f"{tag}_deep_{r['label']}", r["base"], r["primer"], ct_str) for r in rows79[:5]]
        r5 = run_pt(jobs5, steps=160_000, restarts=6)
        rows5 = r5["results"]
        for r in rows5:
            pr_t = tuple(int(x) for x in r["primer"].split(","))
            assert enc_gromark_gen(r["best_pt"], pr_t, r["base"], r["alpha_p"], r["alpha_c"]) == ct_str
            wcov, wlist = word_seg_coverage(r["best_pt"], words)
            r["word_cov_73"] = wcov
            r["word_seg_words"] = wlist
        rows5.sort(key=lambda x: x["best_score"], reverse=True)
        b = rows5[0]
        print(
            f"  [{tag:10s}] 79-max={rows79[0]['best_score']:7.2f} -> deep5-max={b['best_score']:7.2f} "
            f"(b{b['base']} {b['primer']}, forced={b['forced_noncrib']}, free_agree={b['free_top2_agree']}/{b['free_hidden']}, wcov={b['word_cov_73']}/73) "
            f"({time.time()-tp:.1f}s) pt={b['best_pt']}",
            flush=True,
        )
        return {
            "tag": tag,
            "elapsed_sec": round(time.time() - tp, 2),
            "stageA_79_max_score": rows79[0]["best_score"],
            "stageB_deep5_max_score": b["best_score"],
            "stageB_deep5_best": b,
            "stageB_deep5_all": rows5,
            "stageA_top10": [
                {"base": r["base"], "primer": r["primer"], "score": r["best_score"], "forced": r["forced_noncrib"], "free_agree": r["free_top2_agree"]}
                for r in rows79[:10]
            ],
        }

    tier2_k4 = run_79_pipeline("K4_REAL", K4_CIPHERTEXT)
    append_checkpoint("stage3_k4_79", tier2_k4)
    tier2_shufs = [run_79_pipeline(f"SHUF_{i+1}", shuf_cts[i]) for i in range(2)]
    append_checkpoint("stage3_shufs_79", {"shuffles": tier2_shufs})

    final = {
        "stage1_full_blind_primer_selection": blind_results,
        "stage2_tier1_b10l4": {"k4": tier1_k4, "shuffles_3": tier1_shufs},
        "stage3_full_79_alternate": {"k4": tier2_k4, "shuffles_2": tier2_shufs},
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "alternate_results.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {final['total_elapsed_sec']:.1f}s. Saved alternate_results.json", flush=True)


if __name__ == "__main__":
    main()
