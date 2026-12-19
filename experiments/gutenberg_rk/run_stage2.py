"""Stage 2 (SPEC.md): any shared alphabet, via the symbolic_routes solver, over the same Gutenberg batches.

Usage: python run_stage2.py <workdir> <parallel_solvers> [ct]
Waits for batch_<n>.done written by prepare_stream.py, joins the books of a batch into one letter string
(book offsets kept), runs the solver (2 threads each, up to <parallel_solvers> batches at once), keeps SAT
windows that lie inside one book, appends them to stage2_hits.jsonl and per-batch totals to stage2_stats.jsonl,
then deletes the batch. Resumable: batches listed in stage2_stats.jsonl are skipped.
"""

from __future__ import annotations

import bisect
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parent / "running_key_followup" / "symbolic_routes"
SOLVER = (SR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe").resolve()
MAPS = (SR / "maps_92.tsv").resolve()
LOCK = threading.Lock()


def scan_batch(work: Path, stem: str, ct: str | None, tag: str) -> None:
    ids, starts, parts, pos = [], [], [], 0
    for line in (work / f"{stem}.txt").read_text(encoding="ascii").splitlines():
        bid, text = line.split("\t")
        ids.append(bid)
        starts.append(pos)
        parts.append(text)
        pos += len(text)
    joined = work / f"{stem}.joined.alpha"
    joined.write_text("".join(parts), encoding="ascii")
    cmd = [str(SOLVER), "scan-maps", "--text", str(joined), "--maps", str(MAPS), "--modes", "vig,beau,var",
           "--max-nodes", "2000000", "--max-witnesses", "100000", "--threads", "2"]
    if ct:
        cmd += ["--ct-override", ct]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    hits = []
    for job in out["jobs"]:
        for h in job["sat_hits"]:
            off = h["offset"]
            b = bisect.bisect_right(starts, off) - 1
            end = starts[b + 1] if b + 1 < len(starts) else pos
            if off + 97 > end:  # window crosses a book boundary
                continue
            hits.append({"batch": stem, "book": ids[b], "offset": off - starts[b], "map_id": job["map_id"],
                         "label": job["label"], "mode": job["mode"], "alphabet": h["alphabet"],
                         "nullity_p": h["nullity_p"]})
    stats = {"batch": stem, "books": len(ids), "letters": pos, "total_sat": out["total_sat"],
             "in_book_hits": len(hits), "total_unknown": out["total_unknown"],
             "elapsed_sec": out["total_elapsed_sec"]}
    with LOCK:
        with open(work / f"stage2{tag}_hits.jsonl", "a") as f:
            for h in hits:
                f.write(json.dumps(h) + "\n")
        with open(work / f"stage2{tag}_stats.jsonl", "a") as f:
            f.write(json.dumps(stats) + "\n")
    joined.unlink()
    if not ct and stem != "batch_0000":
        (work / f"{stem}.txt").unlink()
    print(stats, flush=True)


def main() -> None:
    work, par = Path(sys.argv[1]), int(sys.argv[2])
    ct = sys.argv[3] if len(sys.argv) > 3 else None
    tag = "" if ct is None else "_control"
    stats_file = work / f"stage2{tag}_stats.jsonl"
    done = set()
    if stats_file.exists():
        done = {json.loads(l)["batch"] for l in stats_file.read_text().splitlines() if l.strip()}
    submitted: set[str] = set()
    with ThreadPoolExecutor(par) as pool:
        futures = []
        while True:
            ready = sorted(p.stem for p in work.glob("batch_*.done") if p.stem not in done | submitted)
            for stem in ready:
                submitted.add(stem)
                futures.append(pool.submit(scan_batch, work, stem, ct, tag))
            if (work / "ALL_BATCHES_WRITTEN").exists() and not ready:
                break
            time.sleep(30)
        for f in futures:
            f.result()


if __name__ == "__main__":
    main()
