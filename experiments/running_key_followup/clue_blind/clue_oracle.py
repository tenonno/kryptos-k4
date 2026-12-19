#!/usr/bin/env python3
"""Strictly restricted Clue Oracle for the blinded clue_blind pipeline.

Exposes ONLY reveal_letter(case_id, policy, budget, seed, step, pos), enforcing:
  - pos not in ENE (21..33)
  - pos not in BC (63..73)
  - 0 <= pos < 97
  - at most 12 unique revealed positions per (case_id, policy, budget, seed)
Every query is appended to clue_oracle_audit.jsonl.
NEVER exposes true alphabet, true keyword, true mode, true delta, family, or ENE.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

ENE_START = 21
ENE_END = 34  # exclusive
BC_START = 63
BC_END = 74   # exclusive
N_K4 = 97

ENE_SET = frozenset(range(ENE_START, ENE_END))
BC_SET = frozenset(range(BC_START, BC_END))
ALLOWED_QUERY_POS = tuple(i for i in range(N_K4) if i not in ENE_SET and i not in BC_SET)
assert len(ALLOWED_QUERY_POS) == 73


class ClueOracle:
    """Private wrapper around sealed_labels.json that only answers single-letter queries outside BC/ENE."""

    def __init__(self, sealed_path: Path, audit_log_path: Path, max_queries: int = 12) -> None:
        self._max_queries = max_queries
        self._audit_path = audit_log_path
        raw = json.loads(sealed_path.read_text(encoding="utf-8"))
        # Store ONLY case_id -> full_pt (uppercase A-Z string); drop all table/alphabet metadata!
        self._pt_by_case: dict[str, str] = {
            rec["case_id"]: str(rec["full_pt"]) for rec in raw["cases"]
        }
        self._queried: dict[tuple[str, str, str, int], set[int]] = {}
        # Initialize fresh audit log
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._audit_path.write_text("", encoding="utf-8")

    def reveal_letter(
        self,
        case_id: str,
        policy: str,
        budget: str,
        seed: int,
        step: int,
        pos: int,
    ) -> int:
        """Return integer 0..25 for plaintext at `pos`, enforcing strict BC/ENE exclusion."""
        if not (0 <= pos < N_K4):
            raise ValueError(f"Invalid position {pos}")
        if pos in ENE_SET:
            raise PermissionError(f"FORBIDDEN: Attempted to query ENE position {pos}!")
        if pos in BC_SET:
            raise PermissionError(f"FORBIDDEN: Attempted to query BC position {pos}!")
        if case_id not in self._pt_by_case:
            raise KeyError(f"Unknown case_id {case_id}")

        key = (case_id, policy, budget, seed)
        seen = self._queried.setdefault(key, set())
        if pos not in seen:
            if len(seen) >= self._max_queries:
                raise PermissionError(f"Exceeded max {self._max_queries} queries for {key}")
            seen.add(pos)

        ch = self._pt_by_case[case_id][pos]
        entry: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "case_id": case_id,
            "policy": policy,
            "budget": budget,
            "seed": seed,
            "step": step,
            "pos": int(pos),
            "ch": ch,
        }
        with self._audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return ord(ch) - 65
