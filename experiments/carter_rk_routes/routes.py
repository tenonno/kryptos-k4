#!/usr/bin/env python3
"""Fixed, independently justified transposition route set for K4 running-key tests.

Defined strictly BEFORE scoring:
  Family A — Physical Kryptos ragged last 4 rows (4 / 31 / 31 / 31, right-aligned leading 4):
    Verified directly from k4.sculpture_layout.CIPHER_PANEL_ROWS[24:28]
    (row 0 cols 27..30 = "OBKR", rows 1..3 cols 0..30 = 31 chars each).
    Includes 11 geometric reading orders (identity baseline, 4 pure columnar directions,
    2 columnar snakes, 3 row reversals, 1 row snake), each in fwd and inverse.

  Family B — Canonical K3 decryption route restricted to its first/last 97 source/target ranks:
    Verified directly against experiments.k3_window_order.routes() and k4.k123.decrypt_k3_steps():
      - k3_cipher_window (source ranks): filter K3 decryption order to [start, start+97),
        for start = 0 (first 97) and start = 336 - 97 = 239 (last 97), fwd (read) & inv (write).
      - k3_plain_window (target ranks): filter inverse K3 order to [start, start+97),
        for start = 0 (first 97) and start = 336 - 97 = 239 (last 97), fwd (read) & inv (write).

Convention for every permutation `r` (len 97):
  `r` is the decryption read-route: `r[p]` is the ciphertext index feeding plaintext index `p`.
  Equivalently, encryption writes `C[r[p]] = ...` (i.e. `C[j] = Mid[inv(r)[j]]`).
  Because both `perm` and `inv(perm)` are included for every route, fwd/inv symmetry is complete.

Both composition orders with a 97-char running key K (forward or reversed):
  1. RK -> Trans ("rk_then_trans", key indexed by plaintext position p):
       Encrypt: Mid[p] = Enc(PT[p], K[p]);  C[r[p]] = Mid[p]
       Decrypt: PT[p]  = Dec(C[r[p]], K[p])
  2. Trans -> RK ("trans_then_rk", key indexed by ciphertext position r[p]):
       Encrypt: Mid[r[p]] = PT[p];          C[j] = Enc(Mid[j], K[j])
       Decrypt: PT[p]     = Dec(C[r[p]], K[r[p]])
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)
from k4.k123 import decrypt_k3_steps
from k4.sculpture_layout import CIPHER_PANEL_ROWS

SIZE = 97
WIDTH = 31
PREFIX_LEN = len(CIPHER_PANEL_ROWS[-4].split("?")[-1])
assert PREFIX_LEN == 4 and [len(r) for r in CIPHER_PANEL_ROWS[-4:]] == [31, 31, 31, 31]
OFFSET = WIDTH - PREFIX_LEN  # 27 (right-align leading 4)
ROWS, COLS = zip(*(divmod(i + OFFSET, WIDTH) for i in range(SIZE)))

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ("vigenere", "beaufort", "variant")


def invert_perm(p: list[int] | tuple[int, ...]) -> list[int]:
    inv = [0] * len(p)
    for i, v in enumerate(p):
        inv[v] = i
    return inv


def build_route_catalog() -> dict:
    """Construct the fixed route set, verify K3 convention, and audit all duplicates."""
    raw_routes: list[tuple[str, str, tuple[int, ...]]] = []

    def add_pair(family: str, base_name: str, perm: list[int]) -> None:
        assert len(perm) == SIZE and sorted(perm) == list(range(SIZE))
        raw_routes.append((family, f"{base_name}/fwd", tuple(perm)))
        raw_routes.append((family, f"{base_name}/inv", tuple(invert_perm(perm))))

    # Family A: Physical Kryptos ragged last 4 rows (4/31/31/31, right-aligned leading 4)
    add_pair("ragged_4_31x3", "ragged_4_31x3/identity", list(range(SIZE)))
    add_pair("ragged_4_31x3", "ragged_4_31x3/col_tb_lr", sorted(range(SIZE), key=lambda i: (COLS[i], ROWS[i])))
    add_pair("ragged_4_31x3", "ragged_4_31x3/col_bt_lr", sorted(range(SIZE), key=lambda i: (COLS[i], -ROWS[i])))
    add_pair("ragged_4_31x3", "ragged_4_31x3/col_tb_rl", sorted(range(SIZE), key=lambda i: (-COLS[i], ROWS[i])))
    add_pair("ragged_4_31x3", "ragged_4_31x3/col_bt_rl", sorted(range(SIZE), key=lambda i: (-COLS[i], -ROWS[i])))
    add_pair(
        "ragged_4_31x3",
        "ragged_4_31x3/col_snake_lr",
        sorted(range(SIZE), key=lambda i: (COLS[i], ROWS[i] if COLS[i] % 2 == 0 else -ROWS[i])),
    )
    add_pair(
        "ragged_4_31x3",
        "ragged_4_31x3/col_snake_rl",
        sorted(range(SIZE), key=lambda i: (-COLS[i], ROWS[i] if (WIDTH - 1 - COLS[i]) % 2 == 0 else -ROWS[i])),
    )
    add_pair("ragged_4_31x3", "ragged_4_31x3/row_rl_tb", sorted(range(SIZE), key=lambda i: (ROWS[i], -COLS[i])))
    add_pair("ragged_4_31x3", "ragged_4_31x3/row_lr_bt", sorted(range(SIZE), key=lambda i: (-ROWS[i], COLS[i])))
    add_pair("ragged_4_31x3", "ragged_4_31x3/row_rl_bt", sorted(range(SIZE), key=lambda i: (-ROWS[i], -COLS[i])))
    add_pair(
        "ragged_4_31x3",
        "ragged_4_31x3/row_snake_tb",
        sorted(range(SIZE), key=lambda i: (ROWS[i], COLS[i] if ROWS[i] % 2 == 0 else -COLS[i])),
    )

    # Family B: Canonical K3 decryption route restricted to first/last 97 source/target ranks
    k3 = decrypt_k3_steps()
    k3_order = [v["orig"] for row in k3["steps"][-1]["grid"] for v in row]
    assert len(k3_order) == 336
    assert "".join(k3["ciphertext"][j] for j in k3_order) == k3["plaintext"]
    k3_inv_order = invert_perm(k3_order)

    # Cross-verify exact agreement with experiments.k3_window_order.routes()
    from experiments.k3_window_order import routes as k3_repo_routes

    repo_k3 = k3_repo_routes()
    for src_name, repo_src_name, grid in (
        ("k3_cipher_window", "cipher-window", k3_order),
        ("k3_plain_window", "plain-window", k3_inv_order),
    ):
        for pos_name, start in (("first97", 0), ("last97", len(grid) - SIZE)):
            path = [j - start for j in grid if start <= j < start + SIZE]
            assert tuple(path) in repo_k3, f"K3 route mismatch for {src_name}/{pos_name}"
            assert tuple(invert_perm(path)) in repo_k3, f"K3 inv route mismatch for {src_name}/{pos_name}"
            add_pair("k3_restricted", f"{src_name}/{pos_name}", path)

    # Deduplicate route-level permutations
    unique_routes: list[dict] = []
    seen_perms: dict[tuple[int, ...], str] = {}
    route_duplicates: list[dict] = []
    for family, name, perm in raw_routes:
        if perm in seen_perms:
            route_duplicates.append({"duplicate": name, "canonical": seen_perms[perm], "reason": "identical_permutation"})
        else:
            seen_perms[perm] = name
            unique_routes.append({"family": family, "name": name, "perm": list(perm)})

    # Expand to (route, composition_order, key_orientation) and deduplicate exact (c_pos, k_pos) maps
    unique_maps: list[dict] = []
    seen_maps: dict[tuple[tuple[int, ...], tuple[int, ...]], str] = {}
    model_duplicates: list[dict] = []

    for r_item in unique_routes:
        r = r_item["perm"]
        for order in ("rk_then_trans", "trans_then_rk"):
            for key_orient in ("fwd", "rev"):
                c_pos = tuple(r)
                if order == "rk_then_trans":
                    k_pos = tuple(range(SIZE)) if key_orient == "fwd" else tuple(SIZE - 1 - i for i in range(SIZE))
                else:
                    k_pos = tuple(r) if key_orient == "fwd" else tuple(SIZE - 1 - v for v in r)
                label = f"{r_item['name']}|{order}|{key_orient}"
                sig = (c_pos, k_pos)
                if sig in seen_maps:
                    model_duplicates.append({"duplicate": label, "canonical": seen_maps[sig], "reason": "identical_cpos_kpos_map"})
                else:
                    seen_maps[sig] = label
                    unique_maps.append(
                        {
                            "id": len(unique_maps),
                            "family": r_item["family"],
                            "route_name": r_item["name"],
                            "order": order,
                            "key_orient": key_orient,
                            "label": label,
                            "c_pos": list(c_pos),
                            "k_pos": list(k_pos),
                        }
                    )

    return {
        "total_named_routes": len(raw_routes),
        "unique_route_count": len(unique_routes),
        "route_duplicates": route_duplicates,
        "unique_routes": unique_routes,
        "total_route_order_orient_configs": len(unique_routes) * 4,
        "unique_map_count": len(unique_maps),
        "model_duplicates": model_duplicates,
        "unique_maps": unique_maps,
        "total_unique_cipher_models": len(unique_maps) * 6,
    }


def _enc_sub(pt: str, key: str, alpha: str, mode: str) -> str:
    if mode == "vigenere":
        return vigenere_encrypt(pt, key, alpha)
    idx = {ch: i for i, ch in enumerate(alpha)}
    if mode == "beaufort":
        return "".join(alpha[(idx[k] - idx[p]) % 26] for p, k in zip(pt, key))
    if mode == "variant":
        return "".join(alpha[(idx[p] - idx[k]) % 26] for p, k in zip(pt, key))
    raise ValueError(mode)


def _dec_sub(ct: str, key: str, alpha: str, mode: str) -> str:
    if mode == "vigenere":
        return vigenere_decrypt(ct, key, alpha)
    if mode == "beaufort":
        return beaufort_decrypt(ct, key, alpha)
    if mode == "variant":
        return variant_beaufort_decrypt(ct, key, alpha)
    raise ValueError(mode)


def encrypt_direct(pt: str, key_window: str, perm_r: list[int], order: str, key_orient: str, alpha: str, mode: str) -> str:
    """Independent forward encryption reference (no constraint inversion).

    `perm_r` is the decryption read route (C[perm_r[p]] receives plaintext p).
    """
    key = key_window if key_orient == "fwd" else key_window[::-1]
    if order == "rk_then_trans":
        mid = _enc_sub(pt, key, alpha, mode)
        out = [""] * len(pt)
        for p, c_idx in enumerate(perm_r):
            out[c_idx] = mid[p]
        return "".join(out)
    elif order == "trans_then_rk":
        mid = [""] * len(pt)
        for p, c_idx in enumerate(perm_r):
            mid[c_idx] = pt[p]
        return _enc_sub("".join(mid), key, alpha, mode)
    raise ValueError(order)


def decrypt_direct(ct: str, key_window: str, perm_r: list[int], order: str, key_orient: str, alpha: str, mode: str) -> str:
    """Independent decryption reference (no constraint inversion)."""
    key = key_window if key_orient == "fwd" else key_window[::-1]
    if order == "rk_then_trans":
        untrans = "".join(ct[c_idx] for c_idx in perm_r)
        return _dec_sub(untrans, key, alpha, mode)
    elif order == "trans_then_rk":
        mid = _dec_sub(ct, key, alpha, mode)
        return "".join(mid[c_idx] for c_idx in perm_r)
    raise ValueError(order)


def verify_all_reference_roundtrips(catalog: dict) -> None:
    """Verify encrypt_direct / decrypt_direct roundtrips and (c_pos, k_pos) identity on ALL 552 models."""
    import random

    rng = random.Random(20261207)
    pt = "".join(rng.choice(STD_ALPHABET) for _ in range(SIZE))
    key_win = "".join(rng.choice(STD_ALPHABET) for _ in range(SIZE))

    checked = 0
    for m in catalog["unique_maps"]:
        c_pos = m["c_pos"]
        k_pos = m["k_pos"]
        for aname, alpha in ALPHABETS.items():
            idx = {ch: i for i, ch in enumerate(alpha)}
            for mode in MODES:
                ct = encrypt_direct(pt, key_win, c_pos, m["order"], m["key_orient"], alpha, mode)
                pt_rec = decrypt_direct(ct, key_win, c_pos, m["order"], m["key_orient"], alpha, mode)
                assert pt_rec == pt, f"Roundtrip failed for {m['label']} {aname}/{mode}"

                # Also verify pointwise (c_pos, k_pos) formula matches decrypt_direct identically
                for p in range(SIZE):
                    ci = idx[ct[c_pos[p]]]
                    ki = idx[key_win[k_pos[p]]]
                    if mode == "vigenere":
                        pi = (ci - ki) % 26
                    elif mode == "beaufort":
                        pi = (ki - ci) % 26
                    else:
                        pi = (ci + ki) % 26
                    assert alpha[pi] == pt[p], f"Pointwise map mismatch at p={p} for {m['label']}"
                checked += 1
    print(f"[routes] PASS: verified {checked} unique (route, order, orient, alpha, mode) reference roundtrips.")


if __name__ == "__main__":
    cat = build_route_catalog()
    print(f"Named routes: {cat['total_named_routes']} -> Unique routes: {cat['unique_route_count']}")
    print(f"Route duplicates ({len(cat['route_duplicates'])}):")
    for d in cat["route_duplicates"]:
        print(f"  {d['duplicate']} == {d['canonical']}")
    print(f"Unique (c_pos, k_pos) maps: {cat['unique_map_count']} (model duplicates: {len(cat['model_duplicates'])})")
    for d in cat["model_duplicates"]:
        print(f"  {d['duplicate']} == {d['canonical']}")
    print(f"Total unique cipher models: {cat['total_unique_cipher_models']}")
    verify_all_reference_roundtrips(cat)
