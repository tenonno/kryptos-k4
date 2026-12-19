"""Read/write helpers for experiments/registry.json."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
REGISTRY_PATH = ROOT_DIR / "experiments" / "registry.json"

VALID_STATUSES = {
    "pending",
    "running",
    "ruled_out_standalone",
    "ruled_out",
    "promising",
    "solved",
    "reference",
}

# How strongly a result supports its status. "ruled_out" alone does not say
# whether the scope was enumerated exhaustively or only searched heuristically.
VALID_EVIDENCE = {
    "exact",             # every configuration in the stated scope contradicts the cribs
    "heuristic_search",  # SA or other incomplete search found nothing
    "statistical",       # a statistic or English score did not separate K4 from controls
    "mixed",             # parts differ; see evidence_note
    "analysis",          # descriptive analysis, not a method test
}


def load_registry(path: Path = REGISTRY_PATH) -> list[dict[str, Any]]:
    """Load experiment records from JSON."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "experiments" in data:
        return list(data["experiments"])
    if isinstance(data, list):
        return list(data)
    return []


def save_registry(experiments: list[dict[str, Any]], path: Path = REGISTRY_PATH) -> None:
    """Persist experiment records to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "experiments": experiments,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def upsert_experiment(
    exp_id: str,
    *,
    title: str,
    category: str,
    status: str,
    summary: str,
    details: str = "",
    crib_best: int | None = None,
    ioc: float | None = None,
    script: str | None = None,
    tags: list[str] | None = None,
    candidate_preview: str | None = None,
    evidence: str | None = None,
    evidence_note: str | None = None,
    path: Path = REGISTRY_PATH,
) -> dict[str, Any]:
    """Insert or update an experiment entry by ID.

    evidence / evidence_note are kept from the existing record when omitted.
    """
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status: {status}. Must be one of {sorted(VALID_STATUSES)}")
    if evidence is not None and evidence not in VALID_EVIDENCE:
        raise ValueError(f"Invalid evidence: {evidence}. Must be one of {sorted(VALID_EVIDENCE)}")

    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    experiments = load_registry(path)
    record: dict[str, Any] = {
        "id": exp_id,
        "title": title,
        "category": category,
        "status": status,
        "crib_best": crib_best,
        "ioc": round(ioc, 5) if isinstance(ioc, (int, float)) else None,
        "summary": summary,
        "details": details,
        "script": script,
        "tags": tags or [],
        "candidate_preview": candidate_preview,
        "evidence": evidence,
        "evidence_note": evidence_note,
        "updated_at": now,
    }

    for idx, existing in enumerate(experiments):
        if existing.get("id") == exp_id:
            record["evidence"] = evidence or existing.get("evidence")
            record["evidence_note"] = evidence_note or existing.get("evidence_note")
            experiments[idx] = record
            break
    else:
        experiments.append(record)

    experiments.sort(key=lambda item: item.get("id", ""))
    save_registry(experiments, path)
    return record
