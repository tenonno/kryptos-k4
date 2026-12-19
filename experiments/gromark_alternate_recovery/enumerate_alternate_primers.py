#!/usr/bin/env python3
"""Enumerate exact bipartite-bijection-feasible Gromark primers for untried alternate (base, length)
branches: (B=10, L=4), (B=7, L=5), (B=9, L=5), (B=12, L=5).
Deduplicates exact affine shift-isomorphic keystreams mod 26 (k2 == u*k1 + c mod 26)
and verifies zero overlap with the 43 previously tested (B=10, L=5) / (B=8, L=5) streams.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
PRIOR_43_PATH = ROOT / "experiments" / "gromark_plaintext_recovery" / "primers_exact_audit.json"
CRIB_ITEMS = sorted(CRIB_CHARS.items())
CRIB_DATA = [(pos, ord(p_ch) - 65, ord(K4_CIPHERTEXT[pos]) - 65) for pos, p_ch in CRIB_ITEMS]
CRIB_SET = set(CRIB_CHARS.keys())
FULL26 = (1 << 26) - 1
UNITS26 = [u for u in range(1, 26) if math.gcd(u, 26) == 1]


def expand_gromark(primer: tuple[int, ...], base: int, length: int = 97) -> list[int]:
    L = len(primer)
    k = list(primer)
    for i in range(L, length):
        k.append((k[i - L] + k[i - L + 1]) % base)
    return k


def canonical_affine_stream(k: list[int]) -> tuple[int, ...]:
    """Canonical representative of k[0..97] under affine gauge k' = (u*k + c) mod 26."""
    best = None
    for u in UNITS26:
        c = (-u * k[0]) % 26
        cand = tuple((u * x + c) % 26 for x in k)
        if best is None or cand < best:
            best = cand
    return best  # type: ignore


def check_pairwise_fast(k: list[int]) -> bool:
    if k[27] != k[65]: return False
    if k[24] == k[28] or k[28] == k[33] or k[24] == k[33]: return False
    if k[21] == k[30] or k[21] == k[64] or k[30] == k[64]: return False
    if k[68] == k[25] or k[22] == k[31] or k[66] == k[70]: return False
    if k[26] == k[71] or k[69] == k[72] or k[23] == k[32]: return False
    if k[71] == k[21] or k[25] == k[26] or k[24] == k[66]: return False
    if k[31] == k[73] or k[29] == k[63] or k[32] == k[33]: return False
    if k[67] == k[68] or k[27] == k[72] or k[23] == k[28]: return False
    return True


def rot26(mask: int, t: int) -> int:
    return mask if t == 0 else (((mask << t) | (mask >> (26 - t))) & FULL26)


def check_full_bipartite(k: list[int], ct_str: str = K4_CIPHERTEXT) -> tuple[bool, int]:
    """Return (feasible, forced_noncrib_count)."""
    adj: dict[int, list[tuple[int, int]]] = {}
    for pos, p_ch in CRIB_ITEMS:
        u = ord(p_ch) - 65
        v = 26 + (ord(ct_str[pos]) - 65)
        w = k[pos] % 26
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, (-w) % 26))

    rel: dict[int, int] = {}
    comps = []
    for start in sorted(adj.keys()):
        if start in rel: continue
        rel[start] = 0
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
                    if v < 26:
                        if pm & (1 << rv): return False, 0
                        pm |= 1 << rv
                        p_by_rel[rv] = v
                    else:
                        if cm & (1 << rv): return False, 0
                        cm |= 1 << rv
                        c_by_letter[v - 26] = rv
                    rel[v] = rv
                    q.append(v)
                elif rel[v] != rv:
                    return False, 0
        comps.append((pm, cm, p_by_rel, c_by_letter))

    comps.sort(key=lambda x: len(x[2]) + len(x[3]), reverse=True)
    def pack(idx: int, up: int, uc: int) -> bool:
        if idx == len(comps): return True
        pm, cm = comps[idx][0], comps[idx][1]
        for t in range(1 if idx == 0 else 26):
            rpm, rcm = rot26(pm, t), rot26(cm, t)
            if (up & rpm) == 0 and (uc & rcm) == 0:
                if pack(idx + 1, up | rpm, uc | rcm): return True
        return False

    if not pack(0, 0, 0):
        return False, 0

    forced = 0
    for pos in range(97):
        if pos in CRIB_SET: continue
        c_ch = ord(ct_str[pos]) - 65
        for _, _, p_by_rel, c_by_letter in comps:
            if c_ch in c_by_letter:
                if (c_by_letter[c_ch] - k[pos]) % 26 in p_by_rel:
                    forced += 1
                break
    return True, forced


def enumerate_family(base: int, L: int, ct_str: str = K4_CIPHERTEXT) -> list[dict]:
    survivors = []
    total = base ** L
    use_fast = (ct_str == K4_CIPHERTEXT)
    for x in range(1, total):
        digs = []
        v = x
        for _ in range(L):
            digs.append(v % base)
            v //= base
        primer = tuple(reversed(digs))
        k = expand_gromark(primer, base)
        if use_fast and not check_pairwise_fast(k):
            continue
        ok, forced = check_full_bipartite(k, ct_str)
        if ok:
            survivors.append({
                "base": base,
                "length": L,
                "primer_csv": ",".join(str(d) for d in primer),
                "primer_str": "".join(str(d) if d < 10 else chr(ord("A") + d - 10) for d in primer),
                "forced_noncrib": forced,
                "canon_stream": canonical_affine_stream(k),
            })
    return survivors


def main() -> None:
    t0 = time.time()
    # Load prior 43 streams to guarantee zero overlap
    prior = json.loads(PRIOR_43_PATH.read_text(encoding="utf-8"))
    prior_canons = set()
    for grp in ("base10", "base8"):
        b = prior[grp]["base"]
        for s in prior[grp]["survivors"]:
            pr = tuple(int(c) for c in s["primer"])
            prior_canons.add(canonical_affine_stream(expand_gromark(pr, b)))

    families = [(10, 4), (7, 5), (9, 5), (12, 5)]
    seen_canons: dict[tuple[int, ...], str] = {}
    all_unique = []
    duplicates = []
    family_summary = {}

    for base, L in families:
        tf = time.time()
        survs = enumerate_family(base, L)
        uniq_in_fam = 0
        dup_prior = 0
        dup_iso = 0
        for s in survs:
            cs = s.pop("canon_stream")
            tag = f"B{base}_L{L}_{s['primer_str']}"
            if cs in prior_canons:
                dup_prior += 1
                duplicates.append({"tag": tag, "reason": "affine_isomorphic_to_prior43"})
            elif cs in seen_canons:
                dup_iso += 1
                duplicates.append({"tag": tag, "reason": f"affine_isomorphic_to_{seen_canons[cs]}"})
            else:
                seen_canons[cs] = tag
                s["tag"] = tag
                all_unique.append(s)
                uniq_in_fam += 1
        family_summary[f"B{base}_L{L}"] = {
            "base": base, "length": L, "total_nonzero": base ** L - 1,
            "raw_feasible": len(survs), "unique_non_isomorphic": uniq_in_fam,
            "dup_prior43": dup_prior, "dup_internal_iso": dup_iso,
            "elapsed_sec": round(time.time() - tf, 2),
        }
        print(f"  [B={base:2d}, L={L}] raw={len(survs):2d} -> unique={uniq_in_fam:2d} (dup_prior={dup_prior}, dup_iso={dup_iso}) ({time.time()-tf:.2f}s)", flush=True)

    out = {
        "total_raw_feasible": sum(v["raw_feasible"] for v in family_summary.values()),
        "total_unique_non_isomorphic": len(all_unique),
        "families": family_summary,
        "duplicates": duplicates,
        "unique_primers": all_unique,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "alternate_primers_frozen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Total alternate primers: raw={out['total_raw_feasible']} -> unique={out['total_unique_non_isomorphic']} in {out['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
