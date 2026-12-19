"""Strictly isolated blind BC-only predictor for exact H70 two-periodic-substitution graph.

Reads ONLY public_inputs.json (ciphertext + 11-char BC mask at 63..73).
ZERO imports of any corpus, K4 ENE crib, or hidden_answers.json.
Strictly <= 1 core (single-process, single-threaded).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import time

OUT_DIR = Path(__file__).resolve().parent
STD_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRY_ALPHA = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
LOG2_26 = math.log2(26.0)
ENE_START = 21
ENE_LEN = 13


class LayerTables:
    def __init__(self, alphabet: str, mode: str) -> None:
        self.to_char = [ord(c) - 65 for c in alphabet]
        self.to_idx = [0] * 26
        for i, v in enumerate(self.to_char):
            self.to_idx[v] = i
        self.enc = [[0] * 26 for _ in range(26)]
        self.dec = [[0] * 26 for _ in range(26)]
        self.kfp = [[0] * 26 for _ in range(26)]
        for p in range(26):
            pi = self.to_idx[p]
            for k in range(26):
                ci = (pi + k) % 26 if mode == "Vig" else (k - pi) % 26
                self.enc[p][k] = self.to_char[ci]
        for c in range(26):
            ci = self.to_idx[c]
            for k in range(26):
                pi = (ci - k) % 26 if mode == "Vig" else (k - ci) % 26
                self.dec[c][k] = self.to_char[pi]
        for p in range(26):
            pi = self.to_idx[p]
            for c in range(26):
                ci = self.to_idx[c]
                self.kfp[p][c] = (ci - pi) % 26 if mode == "Vig" else (ci + pi) % 26


class CanonicalCfg:
    def __init__(self, idx: int, a1_n: str, a1_s: str, m1: str, a2_n: str, a2_s: str, m2: str) -> None:
        self.idx = idx
        self.label = f"{a1_n}({m1})->{a2_n}({m2})"
        self.l1 = LayerTables(a1_s, m1)
        self.l2 = LayerTables(a2_s, m2)
        self.ef = [[tuple(self.l2.kfp[self.l1.enc[pt][x]][ct] for x in range(26)) for ct in range(26)] for pt in range(26)]
        self.ei = [[tuple(self.l1.kfp[pt][self.l2.dec[ct][y]] for y in range(26)) for ct in range(26)] for pt in range(26)]


def build_canonical_cfgs() -> list[CanonicalCfg]:
    specs = [
        ("STD", STD_ALPHA, "Vig", "KRY", KRY_ALPHA, "Vig"),
        ("STD", STD_ALPHA, "Vig", "KRY", KRY_ALPHA, "Beau"),
        ("STD", STD_ALPHA, "Beau", "KRY", KRY_ALPHA, "Vig"),
        ("STD", STD_ALPHA, "Beau", "KRY", KRY_ALPHA, "Beau"),
        ("KRY", KRY_ALPHA, "Vig", "STD", STD_ALPHA, "Vig"),
        ("KRY", KRY_ALPHA, "Vig", "STD", STD_ALPHA, "Beau"),
        ("KRY", KRY_ALPHA, "Beau", "STD", STD_ALPHA, "Vig"),
        ("KRY", KRY_ALPHA, "Beau", "STD", STD_ALPHA, "Beau"),
    ]
    return [CanonicalCfg(i, *s) for i, s in enumerate(specs)]


def solve_bc_graph(
    cfg: CanonicalCfg,
    p1: int,
    p2: int,
    bc_entries: list[tuple[int, int, int]],
    need_maps: bool = False,
) -> dict | None:
    """Exact BC bipartite graph solver returning root-domain entropy & component maps."""
    n_nodes = p1 + p2
    adj: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n_nodes)]
    ef, ei = cfg.ef, cfg.ei
    for pos, pt, ct in bc_entries:
        u = pos % p1
        v = p1 + (pos % p2)
        adj[u].append((v, ef[pt][ct]))
        adj[v].append((u, ei[pt][ct]))

    visited = [False] * n_nodes
    free_vars = 0
    h_root = 0.0
    comp_id = [-1] * n_nodes
    comp_maps: list[dict[int, list[int]]] = []
    n_comps = 0

    for start in range(n_nodes):
        if visited[start]:
            continue
        if not adj[start]:
            visited[start] = True
            free_vars += 1
            continue
        cid = n_comps
        n_comps += 1
        nodes_c = [start]
        visited[start] = True
        comp_id[start] = cid
        q = deque([start])
        while q:
            cur = q.popleft()
            for nxt, _ in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    comp_id[nxt] = cid
                    nodes_c.append(nxt)
                    q.append(nxt)

        permitted = 0
        vmap: dict[int, list[int]] = {nd: [] for nd in nodes_c} if need_maps else {}
        for r_val in range(26):
            assign = [-1] * n_nodes
            assign[start] = r_val
            stack = [start]
            ok = True
            while stack and ok:
                cur = stack.pop()
                cv = assign[cur]
                for nxt, fmap in adj[cur]:
                    exp = fmap[cv]
                    prev = assign[nxt]
                    if prev == -1:
                        assign[nxt] = exp
                        stack.append(nxt)
                    elif prev != exp:
                        ok = False
                        break
            if ok:
                permitted += 1
                if need_maps:
                    for nd in nodes_c:
                        vmap[nd].append(assign[nd])
        if permitted == 0:
            return None
        h_root += math.log2(permitted)
        if need_maps:
            comp_maps.append(vmap)

    h_root += free_vars * LOG2_26
    out = {
        "h_root_bits": h_root,
        "free_vars": free_vars,
        "n_components": n_comps,
    }
    if need_maps:
        out["comp_id"] = comp_id
        out["comp_maps"] = comp_maps
    return out


def predict_case(case: dict, cfgs: list[CanonicalCfg]) -> dict:
    """Apply frozen BC-only ranking rule and compute exact consistent ENE marginals."""
    ct_vals = [ord(c) - 65 for c in case["ciphertext"]]
    bc_start = case["bc_start"]
    bc_entries = [
        (bc_start + j, ord(ch) - 65, ct_vals[bc_start + j])
        for j, ch in enumerate(case["bc_text"])
    ]

    best_rank = None
    best_meta = None
    n_bc_feasible = 0

    for cfg in cfgs:
        for p1 in range(2, 13):
            for p2 in range(2, 13):
                sol = solve_bc_graph(cfg, p1, p2, bc_entries, need_maps=False)
                if sol is None:
                    continue
                n_bc_feasible += 1
                # Pre-registered deterministic BC-only ranking key:
                # 1) lowest exact root-domain entropy H_root (bits)
                # 2) smallest p1 + p2
                # 3) deterministic tie-break (cfg.idx, p1, p2)
                rkey = (round(sol["h_root_bits"], 9), p1 + p2, cfg.idx, p1, p2)
                if best_rank is None or rkey < best_rank:
                    best_rank = rkey
                    best_meta = (cfg, p1, p2, sol["h_root_bits"], sol["free_vars"])

    assert best_meta is not None, f"No BC-feasible setting for {case['case_id']}!"
    cfg_s, p1_s, p2_s, h_root_s, free_s = best_meta
    sol_full = solve_bc_graph(cfg_s, p1_s, p2_s, bc_entries, need_maps=True)
    assert sol_full is not None

    comp_id = sol_full["comp_id"]
    comp_maps = sol_full["comp_maps"]
    d1, d2 = cfg_s.l1.dec, cfg_s.l2.dec

    ene_preds = []
    for pos in range(ENE_START, ENE_START + ENE_LEN):
        u = pos % p1_s
        v = p1_s + (pos % p2_s)
        cu = comp_id[u]
        cv = comp_id[v]
        if cu == -1 or cv == -1:
            # Free endpoint -> exact uniform marginal -> ABSTAIN
            ene_preds.append({
                "pos": pos,
                "abstain": True,
                "support_size": 26,
                "pred_char": None,
                "marginal_entropy_bits": round(LOG2_26, 6),
                "probs": None,
            })
            continue

        c_val = ct_vals[pos]
        counts = [0] * 26
        total_w = 0
        if cu == cv:
            xs = comp_maps[cu][u]
            ys = comp_maps[cu][v]
            for xv, yv in zip(xs, ys):
                counts[d1[d2[c_val][yv]][xv]] += 1
                total_w += 1
        else:
            xs = comp_maps[cu][u]
            ys = comp_maps[cv][v]
            for yv in ys:
                mid = d2[c_val][yv]
                d1_m = d1[mid]
                for xv in xs:
                    counts[d1_m[xv]] += 1
                    total_w += 1

        probs = [cnt / total_w for cnt in counts]
        supp = sum(1 for cnt in counts if cnt > 0)
        max_p = max(probs)
        is_uniform = supp == 26 and abs(max_p - (1.0 / 26.0)) < 1e-12
        if is_uniform:
            ene_preds.append({
                "pos": pos,
                "abstain": True,
                "support_size": 26,
                "pred_char": None,
                "marginal_entropy_bits": round(LOG2_26, 6),
                "probs": None,
            })
        else:
            ent = -sum(p * math.log2(p) for p in probs if p > 0.0)
            best_ch_idx = max(range(26), key=lambda c: (counts[c], -c))
            ene_preds.append({
                "pos": pos,
                "abstain": False,
                "support_size": supp,
                "pred_char": STD_ALPHA[best_ch_idx],
                "marginal_entropy_bits": round(ent, 6),
                "probs": [round(p, 8) for p in probs],
            })

    return {
        "case_id": case["case_id"],
        "n_bc_feasible": n_bc_feasible,
        "selected_cfg_idx": cfg_s.idx,
        "selected_cfg_label": cfg_s.label,
        "selected_p1": p1_s,
        "selected_p2": p2_s,
        "selected_h_root_bits": round(h_root_s, 6),
        "selected_free_vars": free_s,
        "ene_predictions": ene_preds,
    }


def main() -> None:
    t0 = time.perf_counter()
    pub_bytes = (OUT_DIR / "public_inputs.json").read_bytes()
    pub_sha = hashlib.sha256(pub_bytes).hexdigest()
    pub = json.loads(pub_bytes.decode("utf-8"))
    cfgs = build_canonical_cfgs()

    preds = [predict_case(c, cfgs) for c in pub["cases"]]
    elapsed = round(time.perf_counter() - t0, 3)

    payload = {
        "public_inputs_sha256": pub_sha,
        "elapsed_sec": elapsed,
        "total_cases": len(preds),
        "predictions": preds,
    }
    pred_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "predictions.json").write_bytes(pred_bytes)
    print(f"Blind prediction finished for {len(preds)} cases in {elapsed}s (1 core)")
    print("predictions.json SHA256:", hashlib.sha256(pred_bytes).hexdigest())


if __name__ == "__main__":
    main()
