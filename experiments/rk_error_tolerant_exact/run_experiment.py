"""Experiment H115: Exact 1-2 error & indel tolerant Running Key scan over primary corpora."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

BIN_PATH = HERE / "solver_rs" / "target" / "release" / "rk_error_tolerant_exact.exe"
MAPS_PATH = ROOT / "experiments" / "running_key_followup" / "symbolic_routes" / "maps_92.tsv"
CRIB_PT = "EASTNORTHEASTBERLINCLOCK"


def load_maps() -> list[dict]:
    maps = []
    for line in MAPS_PATH.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line.startswith("map_id"):
            continue
        mid, label, c24, k24 = line.split("\t")
        maps.append({
            "id": int(mid),
            "label": label,
            "c": [int(x) for x in c24.split(",")],
            "k": [int(x) for x in k24.split(",")],
        })
    return maps


def collect_corpora() -> list[tuple[str, str, Path]]:
    """Return list of (group, name, path)."""
    temp = Path(tempfile.gettempdir())
    items: list[tuple[str, str, Path]] = []

    # 1. Sculpture strings (7)
    for p in sorted((ROOT / "experiments" / "sculpture_text_rk" / "streams").glob("*.alpha")):
        items.append(("sculpture", p.stem, p))
    # 2. K0 Morse (5)
    for p in sorted((ROOT / "experiments" / "k0_morse_exact" / "streams").glob("*.alpha")):
        items.append(("k0_morse", p.stem, p))
    # 3. Berlin docs (7)
    bdir = temp / "berlin_docs_cache"
    if bdir.exists():
        for p in sorted(bdir.glob("*.alpha")):
            items.append(("berlin_docs", p.stem, p))
    # 4. Carter & Mace journals (14 + combined)
    jdir = temp / "carter_journals_cache"
    if jdir.exists():
        for p in sorted(jdir.glob("*.alpha")):
            items.append(("carter_journals", p.stem, p))
    # 5. Carter Vol II & III (clean + raw scans)
    vdir = temp / "carter_vol23_cache"
    if vdir.exists():
        for p in sorted(vdir.glob("*.alpha")):
            items.append(("carter_vol23", p.stem, p))

    return items


def run_solver(text_path: Path, n_shuffles: int = 0, ct_override: str | None = None) -> dict:
    cmd = [str(BIN_PATH), str(MAPS_PATH), str(text_path), "12", str(n_shuffles)]
    if ct_override:
        cmd.append(ct_override)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def make_planted_ct(
    stream: str,
    m: dict,
    alpha: str,
    mode: str,
    rng: random.Random,
    err_kind: str,
) -> tuple[str, dict]:
    idx = {ch: i for i, ch in enumerate(alpha)}
    const = rng.randrange(26)
    w = rng.randrange(3, len(stream) - 102)
    ct = [rng.choice(STD_ALPHABET) for _ in range(97)]

    def enc(p_ch: str, k_ch: str) -> str:
        p, k = idx[p_ch], idx[k_ch]
        if mode == "Vig":
            c = (p + k + const) % 26
        elif mode == "Beau":
            c = (k - p - const) % 26
        else:
            c = (p - k - const) % 26
        return alpha[c]

    meta: dict = {"window": w, "map_id": m["id"], "mode": mode, "err_kind": err_kind}
    if err_kind == "sub_2err":
        err_positions = set(rng.sample(range(24), 2))
        for i, p_ch in enumerate(CRIB_PT):
            c_ch = enc(p_ch, stream[w + m["k"][i]])
            if i in err_positions:
                c_ch = alpha[(idx[c_ch] + rng.randrange(1, 26)) % 26]
            ct[m["c"][i]] = c_ch
        meta["err_positions"] = sorted(err_positions)
    elif err_kind == "block_shift":
        delta = rng.choice([-2, -1, 1, 2])
        for i, p_ch in enumerate(CRIB_PT):
            ww = w if i < 13 else (w + delta)
            ct[m["c"][i]] = enc(p_ch, stream[ww + m["k"][i]])
        meta["delta"] = delta
    elif err_kind == "intra_indel":
        split = rng.randrange(3, 21)
        delta = rng.choice([-1, 1])
        for i, p_ch in enumerate(CRIB_PT):
            ww = w if i < split else (w + delta)
            ct[m["c"][i]] = enc(p_ch, stream[ww + m["k"][i]])
        meta["split"] = split
        meta["delta"] = delta
    else:
        raise ValueError(err_kind)
    return "".join(ct), meta


def run_positive_controls(corpora: list[tuple[str, str, Path]], maps: list[dict]) -> dict:
    rng = random.Random(20261208115)
    # Pick 4 representative files across groups
    by_group: dict[str, Path] = {}
    for g, _, p in corpora:
        if g not in by_group and p.stat().st_size > 500:
            by_group[g] = p
    sample_paths = list(by_group.values())[:4]

    cases = []
    passed = 0
    for err_kind in ("sub_2err", "block_shift", "intra_indel"):
        for rep in range(4):
            p = sample_paths[rep % len(sample_paths)]
            stream = p.read_text(encoding="ascii").strip()
            m = maps[rep % 2] if err_kind == "intra_indel" else rng.choice(maps)
            alpha_name = "STD" if rep % 2 == 0 else "KRYPTOS"
            alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
            mode = ["Vig", "Beau", "Var"][rep % 3]
            ct, meta = make_planted_ct(stream, m, alpha, mode, rng, err_kind)
            res = run_solver(p, n_shuffles=0, ct_override=ct)
            expected_kind = "sub_22plus" if err_kind == "sub_2err" else err_kind
            ok = any(
                h["kind"] == expected_kind and h["map_id"] == m["id"] and h["mode"] == mode and h["window"] == meta["window"]
                for h in res["hits"]
            )
            if ok:
                passed += 1
            cases.append({"corpus": p.stem, "alpha": alpha_name, **meta, "recovered": ok})

    return {"passed": passed, "total": len(cases), "cases": cases}


def main() -> None:
    t0 = time.perf_counter()
    maps = load_maps()
    corpora = collect_corpora()
    print(f"[H115] Collected {len(corpora)} primary texts.", flush=True)

    print("[H115] Running 12 blind positive controls...", flush=True)
    pos = run_positive_controls(corpora, maps)
    print(f"  Positive controls: {pos['passed']}/{pos['total']}", flush=True)

    print("[H115] Scanning all primary texts on K4 + 20 shuffles each...", flush=True)
    per_text = []
    totals = {
        "texts": len(corpora),
        "total_chars": 0,
        "total_windows": 0,
        "k4_hits_sub_22plus": 0,
        "k4_hits_indel": 0,
        "shuffles_per_text": 20,
        "shuffles_sub_22plus_total": 0,
        "shuffles_indel_total": 0,
    }
    for g, name, p in corpora:
        res = run_solver(p, n_shuffles=20)
        totals["total_chars"] += res["chars"]
        totals["total_windows"] += res["windows"]
        totals["k4_hits_sub_22plus"] += res["hits_sub_22plus"]
        totals["k4_hits_indel"] += res["hits_indel"]
        totals["shuffles_sub_22plus_total"] += res["shuffles_sub_22plus_total"]
        totals["shuffles_indel_total"] += res["shuffles_indel_total"]
        per_text.append({"group": g, "name": name, **res})
        print(
            f"  [{g:15s}] {name:34s}: chars={res['chars']:7d} | k4_22+={res['hits_sub_22plus']} k4_indel={res['hits_indel']} | shuf_22+={res['shuffles_sub_22plus_total']} shuf_indel={res['shuffles_indel_total']}",
            flush=True,
        )

    out = {
        "experiment": "rk_error_tolerant_exact",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "positive_controls": pos,
        "totals": totals,
        "per_text": per_text,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[H115] Done in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
