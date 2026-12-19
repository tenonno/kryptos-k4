#!/usr/bin/env python3
"""Freeze corpus manifest (SHA-256) and run all symbolic_table experiments.

Strict constraints:
- Max 2 threads (--threads 2)
- All temporary sliced text files written outside git in %TEMP%/k4_symbolic_table_tmp
- All checkpoints, manifests, and results written under experiments/running_key_followup/symbolic_table/
- Every SAT witness independently verified by Python re-encryption of K4 cribs
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT
from k4.k123 import K2_CIPHERTEXT_RAW, K3_CIPHERTEXT_RAW, decrypt_k1, decrypt_k2, decrypt_k3_steps

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "symbolic_table_solver.exe"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_symbolic_table_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

CARTER_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/carter_vol1_clean.alpha"
SMITH_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/smith_1923_clean.alpha"
PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"

CHECKPOINT_PATH = OUT_DIR / "checkpoints.jsonl"


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def write_tmp_text(name: str, text: str) -> tuple[Path, dict]:
    p = TMP_DIR / f"{name}.alpha"
    p.write_text(text, encoding="ascii")
    return p, {
        "name": name,
        "length": len(text),
        "windows": max(0, len(text) - 96),
        "sha256": sha256_str(text),
        "head32": text[:32],
        "tail32": text[-32:],
    }


def append_checkpoint(stage: str, name: str, data: dict) -> None:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "name": name, "data": data}
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def verify_sat_hits_python(text: str, sat_hits: list[dict], mode: str = "vig", ct_str: str = K4_CIPHERTEXT) -> list[dict]:
    """Independently verify every reported SAT witness in Python, and classify constrained vs free letters."""
    verified = []
    for hit in sat_hits:
        off = hit["offset"]
        alpha = hit["alphabet"]
        assert len(alpha) == 26 and len(set(alpha)) == 26
        r = {ch: i for i, ch in enumerate(alpha)}
        win = text[off : off + 97]
        ds = set()
        used_letters = set()
        for pos, p_ch in CRIB_CHARS.items():
            c_ch = ct_str[pos]
            k_ch = win[pos]
            used_letters.update([c_ch, p_ch, k_ch])
            if mode == "vig":
                ds.add((r[c_ch] - r[p_ch] - r[k_ch]) % 26)
            elif mode == "beau":
                ds.add((r[k_ch] - r[c_ch] - r[p_ch]) % 26)
            elif mode == "var":
                ds.add((r[p_ch] - r[c_ch] - r[k_ch]) % 26)
        assert len(ds) == 1, f"Python re-encryption failed for offset {off}!"
        d_val = next(iter(ds))
        # Re-encrypt check
        for pos, p_ch in CRIB_CHARS.items():
            c_ch = ct_str[pos]
            k_ch = win[pos]
            if mode == "vig":
                rec_c = alpha[(r[p_ch] + r[k_ch] + d_val) % 26]
                assert rec_c == c_ch
            elif mode == "beau":
                rec_k = alpha[(r[c_ch] + r[p_ch] + d_val) % 26]
                assert rec_k == k_ch
            elif mode == "var":
                rec_p = alpha[(r[c_ch] + r[k_ch] + d_val) % 26]
                assert rec_p == p_ch
        free_letters = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - used_letters)
        v = dict(hit)
        v["verified_python_reencrypt"] = True
        v["d_val"] = d_val
        v["constrained_letter_count"] = len(used_letters)
        v["free_completion_letters"] = "".join(free_letters)
        v["key_ene_slice"] = win[21:34]
        v["key_bc_slice"] = win[63:74]
        verified.append(v)
    return verified


def run_scan_joint(
    text_path: Path,
    mode: str = "vig",
    start: int = 0,
    end: int | None = None,
    max_nodes: int = 2_000_000,
    max_witnesses: int = 5,
    shuffle_seed: int | None = None,
    bc_only: bool = False,
) -> dict:
    cmd = [
        str(SOLVER_BIN),
        "scan-joint",
        "--text", str(text_path),
        "--mode", mode,
        "--start", str(start),
        "--max-nodes", str(max_nodes),
        "--max-witnesses", str(max_witnesses),
        "--threads", "2",
    ]
    if end is not None:
        cmd += ["--end", str(end)]
    if shuffle_seed is not None:
        cmd += ["--shuffle-seed", str(shuffle_seed)]
    if bc_only:
        cmd += ["--bc-only"]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def run_bc_ene_domains(
    text_path: Path,
    mode: str = "vig",
    start: int = 0,
    end: int | None = None,
    max_nodes_bc: int = 100_000,
    max_nodes_dom: int = 50_000,
    samples: int = 64,
    shuffle_seed: int | None = None,
) -> dict:
    cmd = [
        str(SOLVER_BIN),
        "bc-ene-domains",
        "--text", str(text_path),
        "--mode", mode,
        "--start", str(start),
        "--max-nodes-bc", str(max_nodes_bc),
        "--max-nodes-dom", str(max_nodes_dom),
        "--samples", str(samples),
        "--threads", "2",
    ]
    if end is not None:
        cmd += ["--end", str(end)]
    if shuffle_seed is not None:
        cmd += ["--shuffle-seed", str(shuffle_seed)]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def main() -> None:
    t_all = time.time()
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    # --- 0. Prepare & Freeze Corpus Manifest ---
    carter_text = CARTER_PATH.read_text(encoding="ascii").strip()
    smith_text = SMITH_PATH.read_text(encoding="ascii").strip()
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k3_pt = decrypt_k3_steps()["plaintext"]
    k123_pt = k1_pt + k2_pt + k3_pt
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k3_ct = K3_CIPHERTEXT_RAW.replace("?", "")
    k3_breach = carter_text[130500:133500]
    assert "CANDLETEST" in k3_breach and "WONDERFULTHINGS" in k3_breach

    corpus_paths: dict[str, Path] = {}
    corpus_texts: dict[str, str] = {}
    manifest: dict[str, dict] = {}

    for name, txt in [
        ("k3_breach_passage", k3_breach),
        ("artwork_k123_pt", k123_pt),
        ("artwork_k2_pt", k2_pt),
        ("artwork_k3_pt", k3_pt),
        ("artwork_k2_ct", k2_ct),
        ("artwork_k3_ct", k3_ct),
        ("carter_vol1_full", carter_text),
        ("smith_1923_full", smith_text),
        ("smith_1923_3k", smith_text[:3000]),
    ]:
        p, meta = write_tmp_text(name, txt)
        corpus_paths[name] = p
        corpus_texts[name] = txt
        manifest[name] = meta

    pg_books = ["pg120", "pg36", "pg84", "pg1661"]
    for pg in pg_books:
        raw_pg = (PG_DIR / f"{pg}.alpha").read_text(encoding="ascii").strip()
        sliced = raw_pg[: len(carter_text)]
        p_full, m_full = write_tmp_text(f"{pg}_261k", sliced)
        corpus_paths[f"{pg}_261k"] = p_full
        corpus_texts[f"{pg}_261k"] = sliced
        manifest[f"{pg}_261k"] = m_full

        p_3k, m_3k = write_tmp_text(f"{pg}_3k", sliced[:3000])
        corpus_paths[f"{pg}_3k"] = p_3k
        corpus_texts[f"{pg}_3k"] = sliced[:3000]
        manifest[f"{pg}_3k"] = m_3k

    frozen = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "k4_ciphertext": K4_CIPHERTEXT,
        "k4_sha256": sha256_str(K4_CIPHERTEXT),
        "primary_mode": "vig",
        "secondary_modes": ["beau", "var"],
        "max_threads": 2,
        "max_nodes_joint": 2_000_000,
        "max_nodes_joint_retry": 20_000_000,
        "max_nodes_bc": 100_000,
        "max_nodes_dom": 50_000,
        "corpora": manifest,
    }
    (OUT_DIR / "protocol_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(f"[0] Frozen manifest written ({len(manifest)} corpora).", flush=True)

    results: dict = {"stage1_tier1_bc_ene": {}, "stage1_tier1_joint": {}, "stage2_carter_full": {}, "stage3_controls": {}}

    # --- 1. Stage 1: Tier 1 Exhaustive Small Scope (BC-only ENE domains FIRST, then Joint BC+ENE) ---
    tier1_names = ["k3_breach_passage", "artwork_k123_pt", "artwork_k2_pt", "artwork_k3_pt", "artwork_k2_ct", "artwork_k3_ct"]
    print("\n=== STAGE 1A: Tier 1 BC-only ENE Domain Diagnostic (vig primary) ===", flush=True)
    for name in tier1_names:
        res = run_bc_ene_domains(corpus_paths[name], mode="vig")
        results["stage1_tier1_bc_ene"][name] = res
        append_checkpoint("stage1_bc_ene", name, res)
        print(
            f"  {name:20s}: win={res['windows']:4d} bc_sat={res['bc_sat']:4d} bc_unsat={res['bc_unsat']:4d} "
            f"forced={res['forced_slots']:3d} (ok={res['forced_correct']}) "
            f"mean_feas={res['mean_feasible_domain']:.2f} mean_excl={res['mean_excluded_domain']:.2f} "
            f"mean_unk={res['mean_unknown_domain']:.2f} all13_true_feas={res['windows_all13_true_ene_feasible']} "
            f"({res['elapsed_sec']:.2f}s)",
            flush=True,
        )

    print("\n=== STAGE 1B: Tier 1 Joint BC+ENE Exact Scan (vig primary + beau/var secondary) ===", flush=True)
    for name in tier1_names:
        results["stage1_tier1_joint"][name] = {}
        for mode in ["vig", "beau", "var"]:
            res = run_scan_joint(corpus_paths[name], mode=mode, max_nodes=2_000_000, max_witnesses=5)
            if res["sat_hits"]:
                res["sat_hits"] = verify_sat_hits_python(corpus_texts[name], res["sat_hits"], mode=mode)
            results["stage1_tier1_joint"][name][mode] = res
            append_checkpoint(f"stage1_joint_{mode}", name, res)
            print(
                f"  {name:20s} [{mode:4s}]: win={res['windows']:4d} SAT={res['sat']:3d} UNSAT={res['unsat']:4d} UNK={res['unknown']:3d} ({res['elapsed_sec']:.3f}s)",
                flush=True,
            )

    # --- 2. Stage 2: Full Carter Vol. I (261,584 windows) ---
    print("\n=== STAGE 2A: Carter Vol. I Prespecified Subset BC-only ENE Domains (offsets 0..2000) ===", flush=True)
    carter_bc_2k = run_bc_ene_domains(corpus_paths["carter_vol1_full"], mode="vig", start=0, end=2000)
    results["stage2_carter_full"]["bc_ene_domains_0_2000"] = carter_bc_2k
    append_checkpoint("stage2_bc_ene", "carter_0_2000", carter_bc_2k)
    print(
        f"  carter_0_2000: win={carter_bc_2k['windows']} bc_sat={carter_bc_2k['bc_sat']} bc_unsat={carter_bc_2k['bc_unsat']} "
        f"forced={carter_bc_2k['forced_slots']} (ok={carter_bc_2k['forced_correct']}) "
        f"mean_feas={carter_bc_2k['mean_feasible_domain']:.2f} mean_excl={carter_bc_2k['mean_excluded_domain']:.2f} "
        f"mean_unk={carter_bc_2k['mean_unknown_domain']:.2f} ({carter_bc_2k['elapsed_sec']:.2f}s)",
        flush=True,
    )

    print("\n=== STAGE 2B: Full Carter Vol. I (261,584 windows) Joint BC+ENE Exact Scan ===", flush=True)
    results["stage2_carter_full"]["joint"] = {}
    for mode in ["vig", "beau", "var"]:
        res = run_scan_joint(corpus_paths["carter_vol1_full"], mode=mode, max_nodes=2_000_000, max_witnesses=5)
        if res["sat_hits"]:
            res["sat_hits"] = verify_sat_hits_python(carter_text, res["sat_hits"], mode=mode)
        # If any UNKNOWN at 2M nodes, retry each unknown window individually with 20M nodes
        retry_resolved = {"sat": 0, "unsat": 0, "still_unknown": 0, "details": []}
        if res["unknown"] > 0 and res["unknown"] <= 30:
            for item in res["unknown_sample"]:
                off = item["offset"]
                r_hi = run_scan_joint(
                    corpus_paths["carter_vol1_full"],
                    mode=mode,
                    start=off,
                    end=off + 1,
                    max_nodes=20_000_000,
                    max_witnesses=5,
                )
                if r_hi["sat"] > 0:
                    retry_resolved["sat"] += 1
                    r_hi["sat_hits"] = verify_sat_hits_python(carter_text, r_hi["sat_hits"], mode=mode)
                elif r_hi["unsat"] > 0:
                    retry_resolved["unsat"] += 1
                else:
                    retry_resolved["still_unknown"] += 1
                retry_resolved["details"].append({"offset": off, "status": "SAT" if r_hi["sat"] else ("UNSAT" if r_hi["unsat"] else "UNKNOWN"), "nodes": r_hi["total_nodes"]})
        res["unknown_retry_20m"] = retry_resolved
        results["stage2_carter_full"]["joint"][mode] = res
        append_checkpoint(f"stage2_carter_joint_{mode}", "carter_vol1_full", res)
        print(
            f"  carter_vol1_full [{mode:4s}]: win={res['windows']} SAT={res['sat']} UNSAT={res['unsat']} UNK={res['unknown']} "
            f"(retry20m: {retry_resolved['sat']}/{retry_resolved['unsat']}/{retry_resolved['still_unknown']}) ({res['elapsed_sec']:.2f}s)",
            flush=True,
        )

    # --- 3. Stage 3: Controls (Unrelated Same-Length Passages & Ciphertext Shuffles) ---
    print("\n=== STAGE 3A: Unrelated Same-Length Source Passages (Joint BC+ENE + 3k BC-only ENE domains) ===", flush=True)
    results["stage3_controls"]["unrelated_joint"] = {}
    results["stage3_controls"]["unrelated_bc_ene_3k"] = {}
    for name_full, name_3k in [
        ("smith_1923_full", "smith_1923_3k"),
        ("pg120_261k", "pg120_3k"),
        ("pg36_261k", "pg36_3k"),
        ("pg84_261k", "pg84_3k"),
        ("pg1661_261k", "pg1661_3k"),
    ]:
        rj = run_scan_joint(corpus_paths[name_full], mode="vig", max_nodes=2_000_000, max_witnesses=5)
        if rj["sat_hits"]:
            rj["sat_hits"] = verify_sat_hits_python(corpus_texts[name_full], rj["sat_hits"], mode="vig")
        results["stage3_controls"]["unrelated_joint"][name_full] = rj
        append_checkpoint("stage3_unrelated_joint", name_full, rj)
        print(
            f"  {name_full:16s} [vig ]: win={rj['windows']:6d} SAT={rj['sat']:3d} UNSAT={rj['unsat']:6d} UNK={rj['unknown']:3d} ({rj['elapsed_sec']:.2f}s)",
            flush=True,
        )

        rb = run_bc_ene_domains(corpus_paths[name_3k], mode="vig")
        results["stage3_controls"]["unrelated_bc_ene_3k"][name_3k] = rb
        append_checkpoint("stage3_unrelated_bc_ene", name_3k, rb)
        print(
            f"  {name_3k:16s} [BC->ENE]: bc_sat={rb['bc_sat']:4d} forced={rb['forced_slots']:3d} (ok={rb['forced_correct']}) "
            f"mean_feas={rb['mean_feasible_domain']:.2f} mean_excl={rb['mean_excluded_domain']:.2f} ({rb['elapsed_sec']:.2f}s)",
            flush=True,
        )

    print("\n=== STAGE 3B: Composition-Preserving Ciphertext Shuffles (20x on k3_breach, 5x on Carter full) ===", flush=True)
    shuf_k3_joint = []
    shuf_k3_bc = []
    for seed in range(1, 21):
        sj = run_scan_joint(corpus_paths["k3_breach_passage"], mode="vig", max_nodes=2_000_000, shuffle_seed=seed)
        shuf_k3_joint.append({"seed": seed, "sat": sj["sat"], "unsat": sj["unsat"], "unknown": sj["unknown"], "elapsed_sec": sj["elapsed_sec"]})
        if seed <= 10:
            sb = run_bc_ene_domains(corpus_paths["k3_breach_passage"], mode="vig", shuffle_seed=seed)
            shuf_k3_bc.append({
                "seed": seed,
                "bc_sat": sb["bc_sat"],
                "bc_unsat": sb["bc_unsat"],
                "forced_slots": sb["forced_slots"],
                "forced_correct": sb["forced_correct"],
                "mean_feasible_domain": sb["mean_feasible_domain"],
                "mean_excluded_domain": sb["mean_excluded_domain"],
                "windows_all13_true_ene_feasible": sb["windows_all13_true_ene_feasible"],
            })
    results["stage3_controls"]["shuffles_k3_breach_joint_20"] = shuf_k3_joint
    results["stage3_controls"]["shuffles_k3_breach_bc_ene_10"] = shuf_k3_bc
    append_checkpoint("stage3_shuffles_k3", "k3_breach_shuffles", {"joint_20": shuf_k3_joint, "bc_ene_10": shuf_k3_bc})
    print(f"  k3_breach 20 shuffles joint SAT counts: {[x['sat'] for x in shuf_k3_joint]}", flush=True)

    shuf_carter_joint = []
    for seed in range(1, 6):
        sc = run_scan_joint(corpus_paths["carter_vol1_full"], mode="vig", max_nodes=2_000_000, shuffle_seed=seed)
        shuf_carter_joint.append({
            "seed": seed,
            "sat": sc["sat"],
            "unsat": sc["unsat"],
            "unknown": sc["unknown"],
            "reasons": sc["reasons"],
            "elapsed_sec": sc["elapsed_sec"],
        })
        print(f"  carter_full shuffle seed={seed}: SAT={sc['sat']} UNSAT={sc['unsat']} UNK={sc['unknown']} ({sc['elapsed_sec']:.2f}s)", flush=True)
    results["stage3_controls"]["shuffles_carter_full_joint_5"] = shuf_carter_joint
    append_checkpoint("stage3_shuffles_carter", "carter_full_shuffles_5", shuf_carter_joint)

    results["total_elapsed_sec"] = round(time.time() - t_all, 3)
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {results['total_elapsed_sec']:.2f}s. Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
