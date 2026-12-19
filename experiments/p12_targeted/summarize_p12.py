"""Aggregate exact P=12 targeted results from p12_sub0.jsonl, p12_sub1_std.jsonl, and p12_sub1_kry.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    seen: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        seen[int(obj["shard"])] = obj
    return [seen[k] for k in sorted(seen)]


def main() -> None:
    sub0 = load_jsonl(OUT_DIR / "p12_sub0.jsonl")
    sub1_std = load_jsonl(OUT_DIR / "p12_sub1_std.jsonl")
    sub1_kry = load_jsonl(OUT_DIR / "p12_sub1_kry.jsonl")

    settings = []

    # sub_on_ct = False (indices 0, 2, 4, 6 in fast_p12_exact.exe)
    sub0_meta = [
        (0, "STD", "Vig", False, 2),   # covers Vig + Var (2 full schedules)
        (2, "STD", "Beau", False, 1),  # covers Beau (1 full schedule)
        (4, "KRY", "Vig", False, 2),
        (6, "KRY", "Beau", False, 1),
    ]
    for idx, alph, mode, sub_ct, full_mult in sub0_meta:
        shards = len(sub0)
        nodes = sum(r["nodes"][idx] for r in sub0)
        p0 = sum(r["pruned0"][idx] for r in sub0)
        wits = [r["witnesses"][idx] for r in sub0 if r["witnesses"][idx] is not None]
        status = "SAT" if wits else ("UNSAT" if shards == 90 else "UNKNOWN")
        settings.append({
            "label": f"{alph}_{mode}_sub0",
            "alphabet": alph,
            "mode": mode,
            "sub_on_ct": sub_ct,
            "full_grid_mult": full_mult,
            "shards_completed": shards,
            "total_shards": 90,
            "status": status,
            "nodes": nodes,
            "pruned0": p0,
            "witnesses": wits,
            "checkpoint": "p12_sub0.jsonl",
        })

    # sub_on_ct = True, STD (indices 0, 1 in fast_p12_sub1.exe)
    for idx, mode, full_mult in [(0, "Vig", 2), (1, "Beau", 1)]:
        shards = len(sub1_std)
        nodes = sum(r["nodes"][idx] for r in sub1_std)
        p0 = sum(r["pruned0"][idx] for r in sub1_std)
        wits = [r["witnesses"][idx] for r in sub1_std if r["witnesses"][idx] is not None]
        status = "SAT" if wits else ("UNSAT" if shards == 90 else "UNKNOWN")
        settings.append({
            "label": f"STD_{mode}_sub1",
            "alphabet": "STD",
            "mode": mode,
            "sub_on_ct": True,
            "full_grid_mult": full_mult,
            "shards_completed": shards,
            "total_shards": 90,
            "status": status,
            "nodes": nodes,
            "pruned0": p0,
            "witnesses": wits,
            "checkpoint": "p12_sub1_std.jsonl",
        })

    # sub_on_ct = True, KRY (indices 2, 3 in fast_p12_sub1.exe)
    for idx, mode, full_mult in [(2, "Vig", 2), (3, "Beau", 1)]:
        shards = len(sub1_kry)
        nodes = sum(r["nodes"][idx] for r in sub1_kry)
        p0 = sum(r["pruned0"][idx] for r in sub1_kry)
        wits = [r["witnesses"][idx] for r in sub1_kry if r["witnesses"][idx] is not None]
        status = "SAT" if wits else ("UNSAT" if shards == 90 else "UNKNOWN")
        settings.append({
            "label": f"KRY_{mode}_sub1",
            "alphabet": "KRY",
            "mode": mode,
            "sub_on_ct": True,
            "full_grid_mult": full_mult,
            "shards_completed": shards,
            "total_shards": 90,
            "status": status,
            "nodes": nodes,
            "pruned0": p0,
            "witnesses": wits,
            "checkpoint": "p12_sub1_kry.jsonl",
        })

    canon_unsat = sum(1 for s in settings if s["status"] == "UNSAT")
    canon_sat = sum(1 for s in settings if s["status"] == "SAT")
    canon_unk = sum(1 for s in settings if s["status"] == "UNKNOWN")
    full_unsat = sum(s["full_grid_mult"] for s in settings if s["status"] == "UNSAT")
    full_sat = sum(s["full_grid_mult"] for s in settings if s["status"] == "SAT")
    full_unk = sum(s["full_grid_mult"] for s in settings if s["status"] == "UNKNOWN")

    summary = {
        "family": "(10, 11) invert=True, P=12",
        "canonical_total": 8,
        "canonical_unsat": canon_unsat,
        "canonical_sat": canon_sat,
        "canonical_unknown": canon_unk,
        "full_grid_total": 12,
        "full_grid_unsat": full_unsat,
        "full_grid_sat": full_sat,
        "full_grid_unknown": full_unk,
        "settings": settings,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"=== (10, 11) invert=True, P=12 Summary ===")
    print(f"Canonical: {canon_unsat}/8 UNSAT, {canon_sat}/8 SAT, {canon_unk}/8 UNKNOWN")
    print(f"Full-grid: {full_unsat}/12 UNSAT, {full_sat}/12 SAT, {full_unk}/12 UNKNOWN")
    for s in settings:
        print(f"  {s['label']:14s} | shards={s['shards_completed']:2d}/90 | status={s['status']:7s} | nodes={s['nodes']:>14,d} | pruned0={s['pruned0']:>9,d} | wits={len(s['witnesses'])}")


if __name__ == "__main__":
    main()
