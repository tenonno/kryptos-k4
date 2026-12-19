"""Scan finished batches as they appear, then delete them (SPEC.md, stage 1).

Usage: python run_scan.py <workdir> <threads> [ct]
Waits for batch_<n>.done, runs the scanner on batch_<n>.txt, appends hits to hits.jsonl and per-batch stats to
stats.jsonl, deletes the batch text (except batch_0000, kept for controls), and stops after ALL_BATCHES_WRITTEN once every batch is scanned.
With ct given (e.g. a shuffled K4), writes hits_<tag>.jsonl / stats_<tag>.jsonl and keeps the batches.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCANNER = (HERE / "scanner_rs" / "target" / "release" / "gutenberg_rk_scan.exe").resolve()
MAPS = (HERE / "maps_92_full.tsv").resolve()


def main() -> None:
    work, threads = Path(sys.argv[1]), sys.argv[2]
    ct = sys.argv[3] if len(sys.argv) > 3 else None
    tag = "" if ct is None else "_control"
    done_scans: set[str] = set()
    stats_file = work / f"stats{tag}.jsonl"
    if stats_file.exists():  # resume: skip batches already scanned
        done_scans = {json.loads(l)["batch"] for l in stats_file.read_text().splitlines() if l.strip()}
    while True:
        pending = sorted(p for p in work.glob("batch_*.done") if p.stem not in done_scans)
        if not pending:
            if (work / "ALL_BATCHES_WRITTEN").exists():
                break
            time.sleep(30)
            continue
        for marker in pending:
            txt = work / f"{marker.stem}.txt"
            out = work / f"{marker.stem}{tag}.hits.jsonl"
            st = work / f"{marker.stem}{tag}.stats.json"
            cmd = [str(SCANNER), f"books={txt}", f"maps={MAPS}", f"threads={threads}", f"out={out}", f"stats={st}"]
            if ct:
                cmd.append(f"ct={ct}")
            subprocess.run(cmd, check=True, capture_output=True)
            stats = json.loads(st.read_text())
            stats["batch"] = marker.stem
            with open(work / f"stats{tag}.jsonl", "a") as f:
                f.write(json.dumps(stats) + "\n")
            with open(work / f"hits{tag}.jsonl", "a") as f:
                f.write(out.read_text())
            if ct is None and marker.stem != "batch_0000":  # batch_0000 is kept for the controls
                txt.unlink()
            done_scans.add(marker.stem)
            print(marker.stem, stats, flush=True)


if __name__ == "__main__":
    main()
