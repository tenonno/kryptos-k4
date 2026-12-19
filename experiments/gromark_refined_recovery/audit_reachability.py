#!/usr/bin/env python3
"""Audit for all 43 surviving Gromark primers (39 base-10 + 4 base-8):
1. Exact count of feasible component packings (t_1, t_2, t_3, t_4) mod global shift (t_0 = 0)
2. Connectedness / reachability of single-component shift moves on the packing graph
3. Exact count of logically forced non-crib plaintext positions (out of 73) across ALL valid packings.
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
AUDIT_IN = ROOT / "experiments" / "gromark_plaintext_recovery" / "primers_exact_audit.json"
CRIB_ITEMS = sorted(CRIB_CHARS.items())
CRIB_SET = set(CRIB_CHARS.keys())
FULL26 = (1 << 26) - 1


def expand_gromark(primer: str, base: int) -> list[int]:
    k = [int(c) for c in primer]
    for i in range(5, 97):
        k.append((k[i - 5] + k[i - 4]) % base)
    return k


def rot26(mask: int, t: int) -> int:
    return mask if t == 0 else (((mask << t) | (mask >> (26 - t))) & FULL26)


def analyze_primer(primer: str, base: int) -> dict:
    k = expand_gromark(primer, base)
    adj: dict[int, list[tuple[int, int]]] = {}
    for pos, p_ch in CRIB_ITEMS:
        u = ord(p_ch) - 65
        v = 26 + (ord(K4_CIPHERTEXT[pos]) - 65)
        w = k[pos] % 26
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, (-w) % 26))

    rel: dict[int, int] = {}
    comp_of: dict[int, int] = {}
    comps = []
    for start in sorted(adj.keys()):
        if start in rel:
            continue
        cid = len(comps)
        rel[start] = 0
        comp_of[start] = cid
        q = deque([start])
        pm = 1 if start < 26 else 0
        cm = 1 if start >= 26 else 0
        p_by_rel = {0: start} if start < 26 else {}
        c_by_letter = {start - 26: 0} if start >= 26 else {}
        while q:
            u = q.popleft()
            ru = rel[u]
            for v, w in adj[u]:
                rv = (ru + w) % 26
                if v not in rel:
                    rel[v] = rv
                    comp_of[v] = cid
                    if v < 26:
                        pm |= 1 << rv
                        p_by_rel[rv] = v
                    else:
                        cm |= 1 << rv
                        c_by_letter[v - 26] = rv
                    q.append(v)
        comps.append((pm, cm, p_by_rel, c_by_letter))

    # Sort largest first
    comps.sort(key=lambda x: len(x[2]) + len(x[3]), reverse=True)
    m = len(comps)
    assert m == 5

    # Logically forced non-crib positions: pos not in CRIB_SET where C[pos] is in some comp cid
    # and (rel_c - k[pos]) % 26 is in p_by_rel of the SAME comp cid!
    forced_positions = []
    for pos in range(97):
        if pos in CRIB_SET:
            continue
        c_ch = ord(K4_CIPHERTEXT[pos]) - 65
        for cid, (_, _, p_by_rel, c_by_letter) in enumerate(comps):
            if c_ch in c_by_letter:
                target_p_rel = (c_by_letter[c_ch] - k[pos]) % 26
                if target_p_rel in p_by_rel:
                    forced_positions.append((pos, chr(65 + p_by_rel[target_p_rel])))

    # Enumerate ALL feasible packings (t_1, t_2, t_3, t_4) with t_0 = 0
    pm0, cm0 = comps[0][0], comps[0][1]
    valid_t = [[] for _ in range(m)]
    for ci in range(1, m):
        pm, cm = comps[ci][0], comps[ci][1]
        for t in range(26):
            rpm = rot26(pm, t)
            rcm = rot26(cm, t)
            if (pm0 & rpm) == 0 and (cm0 & rcm) == 0:
                valid_t[ci].append((t, rpm, rcm))

    packings = []
    for t1, p1, c1 in valid_t[1]:
        up1, uc1 = pm0 | p1, cm0 | c1
        for t2, p2, c2 in valid_t[2]:
            if (up1 & p2) or (uc1 & c2): continue
            up2, uc2 = up1 | p2, uc1 | c2
            for t3, p3, c3 in valid_t[3]:
                if (up2 & p3) or (uc2 & c3): continue
                up3, uc3 = up2 | p3, uc2 | c3
                for t4, p4, c4 in valid_t[4]:
                    if (up3 & p4) or (uc3 & c4): continue
                    packings.append((t1, t2, t3, t4))

    # Check connectedness of single-component shift moves on `packings`!
    pset = set(packings)
    visited = set()
    cc_sizes = []
    for start_p in packings:
        if start_p in visited:
            continue
        q = deque([start_p])
        visited.add(start_p)
        sz = 0
        while q:
            cur = q.popleft()
            sz += 1
            for ci in range(4):
                for nt in range(26):
                    if nt == cur[ci]: continue
                    nxt = cur[:ci] + (nt,) + cur[ci + 1:]
                    if nxt in pset and nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
        cc_sizes.append(sz)
    cc_sizes.sort(reverse=True)

    return {
        "primer": primer,
        "base": base,
        "num_packings": len(packings),
        "packing_graph_components": len(cc_sizes),
        "largest_cc_size": cc_sizes[0] if cc_sizes else 0,
        "disconnected": len(cc_sizes) > 1,
        "forced_noncrib_count": len(forced_positions),
        "forced_noncrib_positions": forced_positions,
    }


def main() -> None:
    t0 = time.time()
    audit = json.loads(AUDIT_IN.read_text(encoding="utf-8"))
    primers = [(10, s["primer"]) for s in audit["base10"]["survivors"]] + [
        (8, s["primer"]) for s in audit["base8"]["survivors"]
    ]
    rows = []
    for base, pr in primers:
        r = analyze_primer(pr, base)
        rows.append(r)

    n_disc = sum(1 for r in rows if r["disconnected"])
    p_counts = [r["num_packings"] for r in rows]
    f_counts = [r["forced_noncrib_count"] for r in rows]
    print(f"Audited {len(rows)} primers in {time.time()-t0:.2f}s:")
    print(f"  Feasible packings range: {min(p_counts)} .. {max(p_counts)} (mean {sum(p_counts)/len(p_counts):.1f})")
    print(f"  DISCONNECTED under single-component moves: {n_disc} / {len(rows)}!")
    if n_disc > 0:
        disc_ex = [r for r in rows if r["disconnected"]][:5]
        for x in disc_ex:
            print(f"    b{x['base']} {x['primer']}: packings={x['num_packings']}, cc={x['packing_graph_components']}, largest={x['largest_cc_size']}")
    print(f"  Logically forced non-crib positions range: {min(f_counts)} .. {max(f_counts)} (mean {sum(f_counts)/len(f_counts):.2f})")
    for r in rows[:5]:
        print(f"    b{r['base']} {r['primer']}: packings={r['num_packings']}, cc={r['packing_graph_components']}, forced={r['forced_noncrib_count']} {r['forced_noncrib_positions']}")

    (OUT_DIR / "reachability_audit.json").write_text(json.dumps({
        "total_primers": len(rows),
        "disconnected_count": n_disc,
        "min_packings": min(p_counts),
        "max_packings": max(p_counts),
        "min_forced_noncrib": min(f_counts),
        "max_forced_noncrib": max(f_counts),
        "primers": rows,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
