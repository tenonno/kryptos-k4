"""Zero-dependency local web dashboard server for Kryptos K4 cryptanalysis."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    index_of_coincidence,
    load_registry,
)
from k4.k123 import build_k123_payload
from k4.sculpture_layout import build_sculpture_layout_payload

DASHBOARD_DIR = Path(__file__).resolve().parent
K123_PAYLOAD_BYTES = json.dumps(build_k123_payload(), ensure_ascii=False).encode("utf-8")
SCULPTURE_PAYLOAD_BYTES = json.dumps(build_sculpture_layout_payload(), ensure_ascii=False).encode("utf-8")


def build_clues_payload() -> dict:
    """Read the same source-annotated evidence served by the static dashboard."""
    return json.loads((DASHBOARD_DIR / "clues.json").read_text(encoding="utf-8"))


def build_anomaly_shifts_payload() -> dict:
    """Read H113 anomaly_matrix_shifts experiment results if available."""
    path = ROOT_DIR / "experiments" / "anomaly_matrix_shifts" / "results.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["available"] = True
    return data


def get_recent_git_commits(limit: int = 12) -> list[dict[str, str]]:
    """Return recent git commits as a list of dicts."""
    try:
        proc = subprocess.run(
            [
                "git",
                "log",
                f"-n{limit}",
                "--pretty=format:%h\t%ad\t%s",
                "--date=format:%Y-%m-%d %H:%M",
            ],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=3,
            check=False,
        )
        if proc.returncode != 0:
            return []
        commits: list[dict[str, str]] = []
        for line in proc.stdout.splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3:
                commits.append({"hash": parts[0], "date": parts[1], "subject": parts[2]})
        return commits
    except OSError:
        return []


def build_state_payload() -> dict:
    """Assemble live workspace state for /api/state."""
    experiments = load_registry()
    return {
        "k4": {
            "ciphertext": K4_CIPHERTEXT,
            "length": len(K4_CIPHERTEXT),
            "ioc": round(index_of_coincidence(K4_CIPHERTEXT), 5),
            "kryptos_alphabet": KRYPTOS_ALPHABET,
            "cribs": [
                {
                    "start_0": start,
                    "start_1": start + 1,
                    "end_1": start + len(word),
                    "plaintext": word,
                    "ciphertext": K4_CIPHERTEXT[start : start + len(word)],
                }
                for start, word in sorted(CRIBS.items())
            ],
            "crib_map": {str(k): v for k, v in CRIB_CHARS.items()},
            "crib_total": len(CRIB_CHARS),
        },
        "experiments": experiments,
        "git_commits": get_recent_git_commits(),
    }


class DashboardHandler(SimpleHTTPRequestHandler):
    """Serve static dashboard files and JSON API."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route == "/api/state":
            body = json.dumps(build_state_payload(), ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if route == "/api/k123":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(K123_PAYLOAD_BYTES)))
            self.end_headers()
            self.wfile.write(K123_PAYLOAD_BYTES)
            return
        if route == "/api/sculpture":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(SCULPTURE_PAYLOAD_BYTES)))
            self.end_headers()
            self.wfile.write(SCULPTURE_PAYLOAD_BYTES)
            return
        if route == "/api/clues":
            body = json.dumps(build_clues_payload(), ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if route == "/api/anomaly-shifts":
            body = json.dumps(build_anomaly_shifts_payload(), ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Keep console output concise
        sys.stderr.write(f"[dashboard] {self.address_string()} - {format % args}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kryptos K4 local dashboard server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8404, help="Bind port (default: 8404)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"K4 Dashboard running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
