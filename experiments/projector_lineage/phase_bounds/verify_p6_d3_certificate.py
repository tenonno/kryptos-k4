#!/usr/bin/env python3
"""Independent, human-checkable certificate proving K4 has 0 Quagmire II solutions
for p=6, delta=3 across ALL 96 break positions (1-based coordinates 1..97) and
ALL 26! arbitrary output bijections pi in S_26.

Every single interval is proved by an explicit pair (within-residue contradiction)
or an explicit 2-edge/3-edge equality cycle (mod 26) that a human can check by hand!
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT as K4_CT

OUT_DIR = Path(__file__).resolve().parent
CERT_JSON = OUT_DIR / "p6_d3_human_certificate.json"

# 1-based crib coordinates: ENE = 22..34, BC = 64..74
ENE_1B = [(22 + i, ch) for i, ch in enumerate("EASTNORTHEAST")]
BC_1B = [(64 + i, ch) for i, ch in enumerate("BERLINCLOCK")]
CRIBS_1B = ENE_1B + BC_1B  # 24 pairs (pos_1b, pt_char)


def ct_char_1b(pos_1b: int) -> str:
    return K4_CT[pos_1b - 1]


def val(ch: str) -> int:
    return ord(ch) - 65


def find_minimal_certificate(p: int, break_1b: int | None, delta: int) -> dict[str, Any]:
    """Find a minimal human-checkable contradiction (either 2-position within-residue
    contradiction or shortest inconsistent equality cycle mod 26) for Quagmire II
    C_i = pi((k_{r(i)} + p_i) mod 26) with arbitrary pi in S_26.
    Note: by sign isomorphism pi_rev(x) = pi(-x mod 26), this simultaneously proves
    the sub/Beaufort variant C_i = pi((k_{r(i)} - p_i) mod 26)!
    """
    def r_1b(pos_1b: int) -> int:
        # Convert to 0-based index pos0 = pos_1b - 1 for consistent mod-p arithmetic
        pos0 = pos_1b - 1
        if break_1b is not None and pos_1b >= break_1b:
            return (pos0 + delta) % p
        return pos0 % p

    # 1. Check for a 2-position within-residue contradiction (shortest possible!)
    for idx_a in range(len(CRIBS_1B)):
        pa, pcha = CRIBS_1B[idx_a]
        ca = ct_char_1b(pa)
        ra = r_1b(pa)
        for idx_b in range(idx_a + 1, len(CRIBS_1B)):
            pb, pchb = CRIBS_1B[idx_b]
            cb = ct_char_1b(pb)
            rb = r_1b(pb)
            if ra == rb:
                if (ca == cb) != (pcha == pchb):
                    kind = "same_PT_diff_CT" if pcha == pchb else "diff_PT_same_CT"
                    return {
                        "type": "within_residue_pair",
                        "kind": kind,
                        "residue_mod_p": ra,
                        "pos1_1b": pa, "pt1": pcha, "ct1": ca,
                        "pos2_1b": pb, "pt2": pchb, "ct2": cb,
                        "human_check": (
                            f"Positions {pa} ({pcha}->{ca}) and {pb} ({pchb}->{cb}) both have residue {ra} (mod {p}), "
                            f"yet ({pcha}=={pchb}) != ({ca}=={cb}), violating bijection pi."
                        ),
                    }

    # 2. Check for shortest inconsistent equality cycle mod 26
    edges_by_res: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for idx_a in range(len(CRIBS_1B)):
        pa, pcha = CRIBS_1B[idx_a]
        ca = ct_char_1b(pa)
        ra = r_1b(pa)
        for idx_b in range(idx_a + 1, len(CRIBS_1B)):
            pb, pchb = CRIBS_1B[idx_b]
            cb = ct_char_1b(pb)
            rb = r_1b(pb)
            if ra != rb and ca == cb:
                # k_ra + p_a == k_rb + p_b  =>  k_ra - k_rb == (p_b - p_a) mod 26
                d = (val(pchb) - val(pcha)) % 26
                desc_f = f"pos {pa}({pcha}->{ca}) & pos {pb}({pchb}->{cb}): k[{ra}]-k[{rb}]={d}"
                desc_b = f"pos {pb}({pchb}->{cb}) & pos {pa}({pcha}->{ca}): k[{rb}]-k[{ra}]={(-d)%26}"
                edges_by_res[ra].append((rb, d, desc_f))
                edges_by_res[rb].append((ra, (-d) % 26, desc_b))

    # BFS from each node to find shortest inconsistent cycle
    for start in range(p):
        q = deque([(start, 0, [])])
        visited_off: dict[int, tuple[int, list[str]]] = {start: (0, [])}
        while q:
            u, off_u, path_u = q.popleft()
            for v, d_uv, desc in edges_by_res[u]:
                # k_u - k_v == d_uv => k_v = k_u - d_uv => off_v = off_u - d_uv
                off_v = (off_u - d_uv) % 26
                if v not in visited_off:
                    visited_off[v] = (off_v, path_u + [desc])
                    q.append((v, off_v, path_u + [desc]))
                elif visited_off[v][0] != off_v:
                    return {
                        "type": "equality_cycle",
                        "start_res": start,
                        "conflict_res": v,
                        "offset1": visited_off[v][0],
                        "offset2": off_v,
                        "path1": visited_off[v][1],
                        "path2": path_u + [desc],
                    }

    raise RuntimeError(f"No simple contradiction found for p={p}, break_1b={break_1b}, delta={delta}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Check ALL 96 break positions b_1b in 2..97 (plus b_1b=1 / None = no-slip!)
    # Group contiguous break positions that share the EXACT SAME certificate!
    raw_by_b: list[tuple[int, dict[str, Any]]] = []
    for b_1b in range(1, 98):
        cert = find_minimal_certificate(6, None if b_1b == 1 else b_1b, 3)
        raw_by_b.append((b_1b, cert))

    # Group contiguous intervals with identical certificate
    grouped: list[dict[str, Any]] = []
    cur_start, cur_cert = raw_by_b[0]
    cur_end = cur_start
    for b_1b, cert in raw_by_b[1:]:
        if cert == cur_cert:
            cur_end = b_1b
        else:
            grouped.append({"break_1b_range": f"{cur_start}..{cur_end}", "n_positions": cur_end - cur_start + 1, "certificate": cur_cert})
            cur_start, cur_end, cur_cert = b_1b, b_1b, cert
    grouped.append({"break_1b_range": f"{cur_start}..{cur_end}", "n_positions": cur_end - cur_start + 1, "certificate": cur_cert})

    # Verify total coverage = all 97 values (b=1 no-slip + b=2..97 all 96 breaks)
    assert sum(g["n_positions"] for g in grouped) == 97

    out = {
        "p": 6,
        "delta": 3,
        "coordinates": "1-based (1..97), ENE=22..34, BC=64..74",
        "sign_note": "Proves both add (k_r + p_i) and sub (k_r - p_i) simultaneously by exact bijection pi_rev(x) = pi(-x mod 26).",
        "n_grouped_intervals": len(grouped),
        "intervals": grouped,
    }
    CERT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Certificate p=6, delta=3] Verified ALL 97 break positions in {len(grouped)} human-checkable intervals:")
    for g in grouped:
        print(f"  b in [{g['break_1b_range']:6s}] ({g['n_positions']:2d} pos): {g['certificate']['human_check']}")


if __name__ == "__main__":
    main()
