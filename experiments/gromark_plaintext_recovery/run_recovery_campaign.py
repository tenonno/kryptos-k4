#!/usr/bin/env python3
"""Run blind validation (16 held-out natural English planted positives + 12 matched K4 non-crib shuffles)
and full K4 plaintext recovery across ALL 39 decimal + 4 octal surviving Gromark primers,
followed by deep 16-seed refinement on top candidates.

Strict constraints:
- Max 2 threads (--threads 2)
- Independent Python 97-char ciphertext regeneration assert for EVERY recovered candidate
- Zero train/test leakage: quadgrams trained on 14 books; planted passages drawn strictly from held-out pg120 & pg36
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
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "gromark_recovery.exe"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_gromark_tmp"
QUAD_BIN = TMP_DIR / "quadgrams_train14.f32"
PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"

CRIB_SET = set(CRIB_CHARS.keys())
NON_CRIB_POS = [i for i in range(97) if i not in CRIB_SET]


def expand_gromark(primer: str, base: int) -> list[int]:
    k = [int(c) for c in primer]
    for i in range(5, 97):
        k.append((k[i - 5] + k[i - 4]) % base)
    return k


def enc_gromark(pt: str, primer: str, base: int, alpha_p: str, alpha_c: str) -> str:
    assert len(pt) == 97 and len(alpha_p) == 26 and len(alpha_c) == 26
    assert len(set(alpha_p)) == 26 and len(set(alpha_c)) == 26
    p_rank = {ch: i for i, ch in enumerate(alpha_p)}
    k = expand_gromark(primer, base)
    return "".join(alpha_c[(p_rank[pt[i]] + k[i]) % 26] for i in range(97))


def score_quads(text: str, quads: np.ndarray) -> float:
    arr = [ord(c) - 65 for c in text]
    s = 0.0
    for i in range(len(arr) - 3):
        idx = ((arr[i] * 26 + arr[i + 1]) * 26 + arr[i + 2]) * 26 + arr[i + 3]
        s += float(quads[idx])
    return s


def run_rust_jobs(jobs: list[tuple[str, int, str, str]], steps: int, seeds: int) -> dict:
    tsv_path = TMP_DIR / "jobs.tsv"
    lines = [f"{lbl}\t{base}\t{pr}\t{ct}" for lbl, base, pr, ct in jobs]
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [
            str(SOLVER_BIN),
            "--quads", str(QUAD_BIN),
            "--jobs", str(tsv_path),
            "--steps", str(steps),
            "--seeds", str(seeds),
            "--threads", "2",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261207)
    quads = np.frombuffer(QUAD_BIN.read_bytes(), dtype=np.float32)

    audit = json.loads((OUT_DIR / "primers_exact_audit.json").read_text(encoding="utf-8"))
    primers_10 = [s["primer"] for s in audit["base10"]["survivors"]]
    primers_8 = [s["primer"] for s in audit["base8"]["survivors"]]
    assert len(primers_10) == 39 and len(primers_8) == 4

    pg120 = (PG_DIR / "pg120.alpha").read_text(encoding="ascii").strip()
    pg36 = (PG_DIR / "pg36.alpha").read_text(encoding="ascii").strip()

    # === STAGE 1: Blind Validation (16 Planted Natural English + 12 K4 Non-Crib Shuffles) ===
    print("=== STAGE 1: Blind Validation (16 held-out natural English positives + 12 K4 shuffles) ===", flush=True)
    planted_specs = []
    val_jobs = []

    val_primers = [
        (10, "98800"), (10, "26717"), (10, "20707"), (10, "38888"),
        (10, "84393"), (10, "10319"), (10, "30987"), (10, "70460"),
        (8, "00351"), (8, "00537"), (8, "40311"), (8, "40577"),
        (8, "00351"), (8, "00537"), (8, "40311"), (8, "40577"),
    ]
    kw_pairs = [
        ("IMPOUNDED", "DEUBIQUITYLATE"),
        ("KRYPTOS", "PALIMPSEST"),
        ("ABSCISSA", "BERLINCLOCK"),
        ("SHADOW", "ILLUSION"),
        ("COMPASS", "LODESTONE"),
        ("CARTER", "TUTANKHAMEN"),
        ("LANGLEY", "VIRGINIA"),
        ("CIPHER", "ENIGMA"),
    ]

    for idx, (base, pr) in enumerate(val_primers):
        src = pg120 if idx % 2 == 0 else pg36
        off = 5000 + idx * 7000
        pt_list = list(src[off : off + 97])
        for pos, ch in CRIB_CHARS.items():
            pt_list[pos] = ch
        true_pt = "".join(pt_list)

        if idx % 2 == 0:
            # Arbitrary random S_26 x S_26
            a_p = list(STD_ALPHABET); rng.shuffle(a_p); alpha_p = "".join(a_p)
            a_c = list(STD_ALPHABET); rng.shuffle(a_c); alpha_c = "".join(a_c)
            alpha_type = "random_s26"
        else:
            kw1, kw2 = kw_pairs[(idx // 2) % len(kw_pairs)]
            alpha_p = make_keyed_alphabet(kw1)
            alpha_c = make_keyed_alphabet(kw2)
            alpha_type = f"keyword({kw1}/{kw2})"

        ct = enc_gromark(true_pt, pr, base, alpha_p, alpha_c)
        true_sc = score_quads(true_pt, quads)
        lbl = f"planted_{idx:02d}_b{base}_{pr}"
        planted_specs.append({
            "label": lbl, "base": base, "primer": pr, "alpha_type": alpha_type,
            "true_pt": true_pt, "true_score": round(true_sc, 3), "ct": ct,
        })
        val_jobs.append((lbl, base, pr, ct))

    # 12 matched K4 non-crib ciphertext shuffles (preserving exact 24-crib bipartite lock!)
    shuf_primers = [
        (10, "98800"), (10, "98800"), (10, "26717"), (10, "26717"),
        (10, "20707"), (10, "38888"), (8, "00351"), (8, "00351"),
        (8, "00537"), (8, "00537"), (8, "40311"), (8, "40577"),
    ]
    shuf_cts = {}
    for idx, (base, pr) in enumerate(shuf_primers):
        ct_list = list(K4_CIPHERTEXT)
        non_crib_chars = [ct_list[i] for i in NON_CRIB_POS]
        rng.shuffle(non_crib_chars)
        for pos, ch in zip(NON_CRIB_POS, non_crib_chars):
            ct_list[pos] = ch
        ct_shuf = "".join(ct_list)
        lbl = f"null_shuf_{idx:02d}_b{base}_{pr}"
        shuf_cts[lbl] = ct_shuf
        val_jobs.append((lbl, base, pr, ct_shuf))

    val_res = run_rust_jobs(val_jobs, steps=500_000, seeds=8)
    planted_out = []
    null_out = []
    spec_by_lbl = {s["label"]: s for s in planted_specs}

    for r in val_res["results"]:
        lbl = r["label"]
        assert r["feasible"], f"Unexpected infeasible on {lbl}"
        if lbl.startswith("planted_"):
            sp = spec_by_lbl[lbl]
            assert enc_gromark(r["best_pt"], r["primer"], r["base"], r["alpha_p"], r["alpha_c"]) == sp["ct"]
            hidden_matches = sum(1 for pos in NON_CRIB_POS if r["best_pt"][pos] == sp["true_pt"][pos])
            planted_out.append({
                "label": lbl, "base": r["base"], "primer": r["primer"], "alpha_type": sp["alpha_type"],
                "true_score": sp["true_score"], "recovered_score": r["best_score"],
                "hidden_73_exact_matches": hidden_matches,
                "hidden_73_pct": round(100.0 * hidden_matches / 73.0, 1),
                "top2_agree_73": r["top2_agree_73"],
            })
        else:
            assert enc_gromark(r["best_pt"], r["primer"], r["base"], r["alpha_p"], r["alpha_c"]) == shuf_cts[lbl]
            null_out.append({
                "label": lbl, "base": r["base"], "primer": r["primer"],
                "best_score": r["best_score"], "mean_quad": r["mean_quad"],
                "top2_agree_73": r["top2_agree_73"], "best_pt": r["best_pt"],
            })

    pl_scores = [x["recovered_score"] for x in planted_out]
    pl_acc = [x["hidden_73_exact_matches"] for x in planted_out]
    pl_ag = [x["top2_agree_73"] for x in planted_out]
    null_scores = [x["best_score"] for x in null_out]
    null_ag = [x["top2_agree_73"] for x in null_out]

    print(f"  Planted 16 positives: mean_score={np.mean(pl_scores):.2f} (range {min(pl_scores):.1f}..{max(pl_scores):.1f}), "
          f"mean_73_recovery={np.mean(pl_acc):.1f}/73 ({100*np.mean(pl_acc)/73:.1f}%, range {min(pl_acc)}..{max(pl_acc)}), "
          f"mean_top2_agree={np.mean(pl_ag):.1f}/73", flush=True)
    print(f"  Null 12 K4 shuffles : mean_score={np.mean(null_scores):.2f} (range {min(null_scores):.1f}..{max(null_scores):.1f}), "
          f"max_null={max(null_scores):.2f}, mean_top2_agree={np.mean(null_ag):.1f}/73 ({val_res['elapsed_sec']:.1f}s)", flush=True)

    # === STAGE 2: Full K4 Recovery across ALL 43 Surviving Primers (39 Decimal + 4 Octal) ===
    print("\n=== STAGE 2: Full K4 Recovery (39 Decimal + 4 Octal = 43 Primers, 8 seeds x 500k steps) ===", flush=True)
    k4_jobs = [(f"k4_b10_{pr}", 10, pr, K4_CIPHERTEXT) for pr in primers_10] + [
        (f"k4_b8_{pr}", 8, pr, K4_CIPHERTEXT) for pr in primers_8
    ]
    k4_res = run_rust_jobs(k4_jobs, steps=500_000, seeds=8)
    k4_list = []
    for r in k4_res["results"]:
        assert r["feasible"]
        assert enc_gromark(r["best_pt"], r["primer"], r["base"], r["alpha_p"], r["alpha_c"]) == K4_CIPHERTEXT
        k4_list.append(r)
    k4_list.sort(key=lambda x: x["best_score"], reverse=True)
    print(f"  Stage 2 done in {k4_res['elapsed_sec']:.1f}s. Top 8 K4 primers:", flush=True)
    for r in k4_list[:8]:
        print(f"    b{r['base']:2d} {r['primer']} score={r['best_score']:7.2f} (mean={r['mean_quad']:.3f}) agree73={r['top2_agree_73']:2d} pt={r['best_pt']}", flush=True)

    # === STAGE 3: Deep Refinement (16 seeds x 1,000,000 steps) on Top 6 + Bean Named Primers ===
    deep_keys = []
    seen_dk = set()
    for r in k4_list[:6]:
        key = (r["base"], r["primer"])
        if key not in seen_dk:
            seen_dk.add(key); deep_keys.append(key)
    for key in [(10, "98800"), (10, "26717"), (10, "84393"), (8, "00351"), (8, "00537")]:
        if key not in seen_dk:
            seen_dk.add(key); deep_keys.append(key)

    print(f"\n=== STAGE 3: Deep Refinement ({len(deep_keys)} primers, 16 seeds x 1,000,000 steps) ===", flush=True)
    deep_jobs = [(f"deep_b{b}_{pr}", b, pr, K4_CIPHERTEXT) for b, pr in deep_keys]
    deep_res = run_rust_jobs(deep_jobs, steps=1_000_000, seeds=16)
    deep_list = []
    for r in deep_res["results"]:
        assert r["feasible"]
        assert enc_gromark(r["best_pt"], r["primer"], r["base"], r["alpha_p"], r["alpha_c"]) == K4_CIPHERTEXT
        deep_list.append(r)
    deep_list.sort(key=lambda x: x["best_score"], reverse=True)
    print(f"  Stage 3 done in {deep_res['elapsed_sec']:.1f}s. Deep Top 5:", flush=True)
    for r in deep_list[:5]:
        print(f"    b{r['base']:2d} {r['primer']} score={r['best_score']:7.2f} (mean={r['mean_quad']:.3f}) agree73={r['top2_agree_73']:2d} pt={r['best_pt']}", flush=True)

    final = {
        "stage1_planted_16": {
            "summary": {
                "mean_true_score": round(float(np.mean([x["true_score"] for x in planted_out])), 3),
                "mean_recovered_score": round(float(np.mean(pl_scores)), 3),
                "min_recovered_score": round(float(min(pl_scores)), 3),
                "max_recovered_score": round(float(max(pl_scores)), 3),
                "mean_hidden_73_matches": round(float(np.mean(pl_acc)), 2),
                "min_hidden_73_matches": int(min(pl_acc)),
                "max_hidden_73_matches": int(max(pl_acc)),
                "mean_top2_agree_73": round(float(np.mean(pl_ag)), 2),
            },
            "cases": planted_out,
        },
        "stage1_null_shuffles_12": {
            "summary": {
                "mean_score": round(float(np.mean(null_scores)), 3),
                "min_score": round(float(min(null_scores)), 3),
                "max_score": round(float(max(null_scores)), 3),
                "mean_top2_agree_73": round(float(np.mean(null_ag)), 2),
            },
            "cases": null_out,
        },
        "stage2_k4_all43": {
            "elapsed_sec": k4_res["elapsed_sec"],
            "max_score": k4_list[0]["best_score"],
            "results": k4_list,
        },
        "stage3_k4_deep_16x1m": {
            "elapsed_sec": deep_res["elapsed_sec"],
            "max_score": deep_list[0]["best_score"],
            "results": deep_list,
        },
        "total_elapsed_sec": round(time.time() - t0, 3),
    }
    (OUT_DIR / "recovery_results.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {final['total_elapsed_sec']:.1f}s. Saved recovery_results.json", flush=True)


if __name__ == "__main__":
    main()
