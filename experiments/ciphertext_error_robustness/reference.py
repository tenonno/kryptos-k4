"""Independent Python reference for the columnar x periodic model in SPEC.md.

Used to build planted positive controls and to re-check every solver solution.
Does not share code with solver_rs.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

ALPHABETS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
CRIB_LIST = sorted(CRIBS.items())  # [(21, 'EASTNORTHEAST'), (63, 'BERLINCLOCK')]


def column_lengths(length: int, w: int) -> list[int]:
    q, r = divmod(length, w)
    return [q + 1 if c < r else q for c in range(w)]


def amsco_cells(length: int, w: int, grid: str) -> list[list[int]]:
    """AMSCO (experiments/amsco_exact_recovery/PROTOCOL.md): fill cells row by row; cell size 1 or 2.

    grid = chk1/chk2 (size by (row+col) parity, cell (0,0) has size 1/2) or seq1/seq2 (alternate in fill order).
    The last cell takes what remains. Returns, per column, the grid indices from top to bottom.
    """
    first = int(grid[-1])
    cols: list[list[int]] = [[] for _ in range(w)]
    pos, n_cell, row = 0, 0, 0
    while pos < length:
        for c in range(w):
            if pos >= length:
                break
            even = (n_cell % 2 == 0) if grid.startswith("seq") else ((row + c) % 2 == 0)
            size = first if even else 3 - first
            take = min(size, length - pos)
            cols[c].extend(range(pos, pos + take))
            pos += take
            n_cell += 1
        row += 1
    return cols


def route(length: int, w: int, read_order: list[int], direction: str, trans: str = "col",
          grid: str = "col") -> list[int]:
    """Return m with m[pt_index] = ct_index."""
    if trans == "col":
        cols = [[row * w + c for row in range(n)] for c, n in enumerate(column_lengths(length, w))]
    else:
        cols = amsco_cells(length, w, grid)
    m = [-1] * length
    off = 0
    for c in read_order:
        for k, g in enumerate(cols[c]):
            if direction == "fwd":
                m[g] = off + k
            else:
                m[off + k] = g
        off += len(cols[c])
    assert sorted(m) == list(range(length))
    return m


def sub_char(ch: str, k: int, alphabet: str, mode: str, decrypt: bool) -> str:
    i = alphabet.index(ch)
    if mode == "Vig":
        return alphabet[(i - k) % 26] if decrypt else alphabet[(i + k) % 26]
    return alphabet[(k - i) % 26]  # Beaufort is an involution


def encrypt(pt: str, w: int, read_order: list[int], key: list[int], alphabet: str, mode: str,
            order: str, direction: str, trans: str = "col", grid: str = "col") -> str:
    a = ALPHABETS[alphabet]
    p = len(key)
    m = route(len(pt), w, read_order, direction, trans, grid)
    ct = [""] * len(pt)
    if order == "Sub->Trans":
        for i, ch in enumerate(pt):
            ct[m[i]] = sub_char(ch, key[i % p], a, mode, False)
    else:
        for i, ch in enumerate(pt):
            ct[m[i]] = sub_char(ch, key[m[i] % p], a, mode, False)
    return "".join(ct)


def decrypt(ct: str, w: int, read_order: list[int], key: list[int], alphabet: str, mode: str,
            order: str, direction: str, trans: str = "col", grid: str = "col") -> str:
    """ct may contain '?' (unknown letter); key entries < 0 are unknown. Unknowns give '?'."""
    a = ALPHABETS[alphabet]
    p = len(key)
    m = route(len(ct), w, read_order, direction, trans, grid)
    out = []
    for i in range(len(ct)):
        j = m[i]
        k = key[i % p] if order == "Sub->Trans" else key[j % p]
        out.append("?" if ct[j] == "?" or k < 0 else sub_char(ct[j], k, a, mode, True))
    return "".join(out)


def true_ciphertext(carved: str, kind: str, x: int) -> str:
    if kind == "del":
        return carved[:x] + "?" + carved[x:]
    if kind == "ins":
        return carved[:x] + carved[x + 1:]
    return carved


def crib_map(length: int, shifts: list[int], drop: int, cribs=CRIB_LIST, drop2: int = -1) -> dict[int, str]:
    out: dict[int, str] = {}
    n = 0
    for (start, word), s in zip(cribs, shifts):
        for o, ch in enumerate(word):
            if n != drop and n != drop2:
                out[start + s + o] = ch
            n += 1
    assert all(0 <= i < length for i in out)
    return out


def check_solution(sol: dict, carved: str = K4_CIPHERTEXT, cribs=CRIB_LIST) -> dict:
    """Re-derive one solver record: decrypt, check cribs, report plaintext."""
    ct = true_ciphertext(carved, sol["kind"], sol["x"])
    assert len(ct) == sol["L"]
    pt = decrypt(ct, sol["w"], sol["read_order"], sol["key"], sol["alphabet"], sol["mode"],
                 sol["order"], sol["direction"], sol.get("trans", "col"), sol.get("grid", "col"))
    cm = crib_map(len(ct), sol["shifts"], sol["drop"], cribs, sol.get("drop2", -1))
    mism = [i for i, ch in cm.items() if pt[i] not in ("?", ch)]
    unknown = [i for i in cm if pt[i] == "?"]
    return {"plaintext": pt, "crib_mismatches": mism, "crib_unknown": unknown}
