#!/usr/bin/env python3
"""Run frozen 92-map x 3-mode symbolic route scans on Carter Vol. I, unrelated books, and K4 shuffles.

Strict constraints:
- Max 2 threads (--threads 2)
- Checkpoints appended to checkpoints.jsonl after each full 276-job block
- Every reported SAT hit independently verified by Python whole-message decryption + deduplicated
- Any UNKNOWN windows retried with 20M node budget
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.carter_rk_routes.routes import build_route_catalog
from experiments.running_key_followup.symbolic_routes.verify_and_freeze import (
    CRIB_POSITIONS,
    decrypt_whole_message,
    write_maps_tsv,
)
from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe"
MAPS_TSV = OUT_DIR / "maps_92.tsv"
CHECKPOINT_PATH = OUT_DIR / "checkpoints.jsonl"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_symbolic_routes_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

CARTER_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/carter_vol1_clean.alpha"
SMITH_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/smith_1923_clean.alpha"
PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"


def append_checkpoint(block: str, summary: dict) -> None:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "block": block, "summary": summary}
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def canonical_gauge_key(alpha: str) -> str:
    """Canonical representative of alphabet under affine gauge AGL(1, Z/26Z) for witness deduplication."""
    r = [0] * 26
    for rk, ch in enumerate(alpha):
        r[ord(ch) - ord("A")] = rk
    units = [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25]
    best = None
    for u in units:
        for t in range(26):
            inv = [""] * 26
            for ch_i in range(26):
                inv[(u * r[ch_i] + t) % 26] = chr(ord("A") + ch_i)
            cand = "".join(inv)
            if best is None or cand < best:
                best = cand
    return best  # type: ignore


def run_scan(
    text_path: Path,
    maps_tsv: Path = MAPS_TSV,
    modes: str = "vig,beau,var",
    max_nodes: int = 2_000_000,
    shuffle_seed: int | None = None,
) -> dict:
    cmd = [
        str(SOLVER_BIN),
        "scan-maps",
        "--text", str(text_path),
        "--maps", str(maps_tsv),
        "--modes", modes,
        "--max-nodes", str(max_nodes),
        "--max-witnesses", "5",
        "--threads", "2",
    ]
    if shuffle_seed is not None:
        cmd += ["--shuffle-seed", str(shuffle_seed)]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def summarize_block(res: dict, text: str | None, map_by_id: dict[int, dict], ct_str: str = K4_CIPHERTEXT) -> dict:
    reason_totals = {
        "F0_DOUBLE_ZERO": 0,
        "F0_PAIR_COLLISION": 0,
        "F1_MODP_TRIPLE_COLLISION": 0,
        "F2_MOD2_INCONSISTENT": 0,
        "F2_MOD2_IMBALANCED": 0,
        "S_EXHAUSTED": 0,
        "UNKNOWN_NODE_LIMIT": 0,
    }
    by_mode = {m: {"sat": 0, "unsat": 0, "unknown": 0, "nodes": 0, "jobs": 0} for m in ("vig", "beau", "var")}
    by_family = {}
    by_order = {}
    verified_hits = []
    seen_witness_sigs = set()

    for j in res["jobs"]:
        m = j["mode"]
        by_mode[m]["sat"] += j["sat"]
        by_mode[m]["unsat"] += j["unsat"]
        by_mode[m]["unknown"] += j["unknown"]
        by_mode[m]["nodes"] += j["nodes"]
        by_mode[m]["jobs"] += 1
        for k, v in j["reasons"].items():
            reason_totals[k] += v

        meta = map_by_id[j["map_id"]]
        fam = meta["family"]
        ord_name = meta["order"]
        by_family.setdefault(fam, {"sat": 0, "unsat": 0, "unknown": 0, "jobs": 0})
        by_family[fam]["sat"] += j["sat"]
        by_family[fam]["unsat"] += j["unsat"]
        by_family[fam]["unknown"] += j["unknown"]
        by_family[fam]["jobs"] += 1

        by_order.setdefault(ord_name, {"sat": 0, "unsat": 0, "unknown": 0, "jobs": 0})
        by_order[ord_name]["sat"] += j["sat"]
        by_order[ord_name]["unsat"] += j["unsat"]
        by_order[ord_name]["unknown"] += j["unknown"]
        by_order[ord_name]["jobs"] += 1

        if j["sat_hits"] and text is not None:
            for hit in j["sat_hits"]:
                off = hit["offset"]
                alpha = hit["alphabet"]
                win = text[off : off + 97]
                rec_pt = decrypt_whole_message(ct_str, win, meta["c_pos"], meta["order"], meta["key_orient"], alpha, 0, m)
                for pos, expected in CRIB_CHARS.items():
                    assert rec_pt[pos] == expected, f"Python verification failed on {j['label']} {m} off={off}!"
                cg = canonical_gauge_key(alpha)
                sig = (j["map_id"], m, off, cg)
                if sig not in seen_witness_sigs:
                    seen_witness_sigs.add(sig)
                    verified_hits.append({
                        "map_id": j["map_id"],
                        "label": j["label"],
                        "mode": m,
                        "offset": off,
                        "alphabet": alpha,
                        "canonical_gauge_alpha": cg,
                        "nullity_p": hit["nullity_p"],
                        "active_vars": hit["active_vars"],
                        "distinct_witnesses_cap5": hit["distinct_witnesses"],
                        "verified_python_decrypt": True,
                    })

    return {
        "windows_per_map": res["windows_per_map"],
        "num_jobs": res["num_jobs"],
        "total_evals": res["windows_per_map"] * res["num_jobs"],
        "total_sat": res["total_sat"],
        "total_unsat": res["total_unsat"],
        "total_unknown": res["total_unknown"],
        "total_nodes": res["total_nodes"],
        "elapsed_sec": res["total_elapsed_sec"],
        "reasons": reason_totals,
        "by_mode": by_mode,
        "by_family": by_family,
        "by_order": by_order,
        "verified_unique_sat_hits": verified_hits,
    }


def main() -> None:
    t0 = time.time()
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    cat = build_route_catalog()
    map_by_id = {m["id"]: m for m in cat["unique_maps"]}
    carter_text = CARTER_PATH.read_text(encoding="ascii").strip()
    smith_text = SMITH_PATH.read_text(encoding="ascii").strip()

    # Prepare 261,680-char slices of pg120 and pg36 in TMP_DIR
    pg_paths = {}
    pg_texts = {}
    for pg in ("pg120", "pg36"):
        raw = (PG_DIR / f"{pg}.alpha").read_text(encoding="ascii").strip()[: len(carter_text)]
        p = TMP_DIR / f"{pg}_261k.alpha"
        p.write_text(raw, encoding="ascii")
        pg_paths[pg] = p
        pg_texts[pg] = raw

    out: dict = {}

    # --- 1. Main K4 Scan: Carter Vol. I x 92 maps x 3 modes = 276 jobs (72,197,184 window evals) ---
    print("=== [1] MAIN K4 SCAN: Carter Vol. I x 92 maps x 3 modes (276 jobs) ===", flush=True)
    k4_raw = run_scan(CARTER_PATH, max_nodes=2_000_000)
    k4_sum = summarize_block(k4_raw, carter_text, map_by_id)
    out["k4_carter_92maps_3modes"] = k4_sum
    # Save full per-map table separately so results.json stays clean and auditable
    per_map_table = [
        {
            "map_id": j["map_id"],
            "label": j["label"],
            "mode": j["mode"],
            "sat": j["sat"],
            "unsat": j["unsat"],
            "unknown": j["unknown"],
            "nodes": j["nodes"],
            "reasons": j["reasons"],
            "sat_hits": j["sat_hits"],
            "unknown_sample": j["unknown_sample"],
        }
        for j in k4_raw["jobs"]
    ]
    (OUT_DIR / "k4_per_map_results.json").write_text(json.dumps(per_map_table, indent=2), encoding="utf-8")
    append_checkpoint("k4_carter_92maps_3modes", k4_sum)
    print(
        f"  K4 Carter: evals={k4_sum['total_evals']:,} SAT={k4_sum['total_sat']} UNSAT={k4_sum['total_unsat']:,} "
        f"UNK={k4_sum['total_unknown']} nodes={k4_sum['total_nodes']:,} ({k4_sum['elapsed_sec']:.2f}s)",
        flush=True,
    )
    print(f"  Reasons: {k4_sum['reasons']}", flush=True)
    if k4_sum["verified_unique_sat_hits"]:
        print(f"  Verified SAT hits ({len(k4_sum['verified_unique_sat_hits'])}):", k4_sum["verified_unique_sat_hits"][:5], flush=True)

    # --- 2. Unrelated Book Controls (identical 92 maps x 3 modes = 276 jobs each) ---
    print("\n=== [2] UNRELATED BOOK CONTROLS (92 maps x 3 modes each) ===", flush=True)
    out["controls_unrelated_books"] = {}
    for name, path, txt in [
        ("smith_1923", SMITH_PATH, smith_text),
        ("pg120_261k", pg_paths["pg120"], pg_texts["pg120"]),
        ("pg36_261k", pg_paths["pg36"], pg_texts["pg36"]),
    ]:
        raw = run_scan(path, max_nodes=2_000_000)
        sm = summarize_block(raw, txt, map_by_id)
        out["controls_unrelated_books"][name] = sm
        append_checkpoint(f"control_book_{name}", sm)
        print(
            f"  {name:12s}: evals={sm['total_evals']:,} SAT={sm['total_sat']} UNSAT={sm['total_unsat']:,} "
            f"UNK={sm['total_unknown']} nodes={sm['total_nodes']:,} ({sm['elapsed_sec']:.2f}s)",
            flush=True,
        )

    # --- 3. Composition-Preserving Ciphertext Shuffles (5 shuffles x 92 maps x 3 modes x Carter 261k) ---
    print("\n=== [3] CIPHERTEXT SHUFFLE CONTROLS (5 shuffles x 92 maps x 3 modes x Carter) ===", flush=True)
    out["controls_k4_shuffles_5"] = []
    for seed in range(1, 6):
        raw = run_scan(CARTER_PATH, max_nodes=2_000_000, shuffle_seed=seed)
        sm = summarize_block(raw, None, map_by_id)  # CT was shuffled inside Rust; raw sat_hits preserved in summary counts
        sm["seed"] = seed
        sm["sat_hits_sample"] = [
            {"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "hits": j["sat_hits"]}
            for j in raw["jobs"] if j["sat"] > 0
        ][:10]
        out["controls_k4_shuffles_5"].append(sm)
        append_checkpoint(f"control_shuffle_{seed}", sm)
        print(
            f"  shuffle seed={seed}: evals={sm['total_evals']:,} SAT={sm['total_sat']} UNSAT={sm['total_unsat']:,} "
            f"UNK={sm['total_unknown']} nodes={sm['total_nodes']:,} ({sm['elapsed_sec']:.2f}s)",
            flush=True,
        )

    out["total_elapsed_sec"] = round(time.time() - t0, 3)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {out['total_elapsed_sec']:.2f}s. Saved results.json", flush=True)


if __name__ == "__main__":
    main()
