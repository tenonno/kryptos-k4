"""Build a comprehensive, deduplicated bank of 97-char classical hand-executable transpositions
(plus their inverses) for exact 26! Quagmire III CT-Autokey x Transposition analysis.

Convention:
Each permutation `perm` of length 97 defines `T(text)[j] = text[perm[j]]`.
Both `perm` and `inv(perm)` are included in the deduplicated bank.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

N = 97
HERE = Path(__file__).resolve().parent


def invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for j, src in enumerate(p):
        inv[src] = j
    return tuple(inv)


def columnar_perm(w: int, col_order: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    cols = [[] for _ in range(w)]
    for i in range(n):
        cols[i % w].append(i)
    out = []
    for c in col_order:
        out.extend(cols[c])
    return tuple(out)


def amsco_perm(w: int, start_size: int, grid_mode: str, col_order: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    cols = [[] for _ in range(w)]
    pos = 0
    r = 0
    seq_toggle = 0 if start_size == 1 else 1
    while pos < n:
        for c in range(w):
            if pos >= n:
                break
            if grid_mode == "chk":
                cap = 1 if (r + c + (0 if start_size == 1 else 1)) % 2 == 0 else 2
            else:
                cap = 1 if seq_toggle == 0 else 2
                seq_toggle ^= 1
            take = min(cap, n - pos)
            for k in range(take):
                cols[c].append(pos + k)
            pos += take
        r += 1
    out = []
    for c in col_order:
        out.extend(cols[c])
    return tuple(out)


def myszkowski_perm(w: int, ranks: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    rows = [list(range(i, min(i + w, n))) for i in range(0, n, w)]
    out = []
    for rk in sorted(set(ranks)):
        tied_cols = [c for c, r in enumerate(ranks) if r == rk]
        if len(tied_cols) == 1:
            c = tied_cols[0]
            for row in rows:
                if c < len(row):
                    out.append(row[c])
        else:
            for row in rows:
                for c in tied_cols:
                    if c < len(row):
                        out.append(row[c])
    return tuple(out)


def gen_tied_weak_orders(w: int) -> list[tuple[int, ...]]:
    """Generate all weak orders of length w with at least one tie and at least 2 distinct ranks."""
    res: list[tuple[int, ...]] = []

    def rec(cur: list[int], max_used: int) -> None:
        if len(cur) == w:
            if max_used >= 1 and len(set(cur)) < w:
                # Must use all ranks 0..max_used
                if len(set(cur)) == max_used + 1:
                    res.append(tuple(cur))
            return
        for r in range(max_used + 2):
            cur.append(r)
            rec(cur, max(max_used, r))
            cur.pop()

    rec([], -1)
    return res


def rail_fence_perm(rails: int, offset: int, n: int = N) -> tuple[int, ...]:
    cycle = 2 * (rails - 1)
    buckets = [[] for _ in range(rails)]
    for i in range(n):
        pos = (i + offset) % cycle
        r = pos if pos < rails else cycle - pos
        buckets[r].append(i)
    out = []
    for b in buckets:
        out.extend(b)
    return tuple(out)


def grid_routes(w: int, n: int = N) -> list[tuple[str, tuple[int, ...]]]:
    """Generate incomplete grid routes for width w."""
    h = (n + w - 1) // w
    grid = [[-1] * w for _ in range(h)]
    for i in range(n):
        grid[i // w][i % w] = i

    routes: list[tuple[str, tuple[int, ...]]] = []

    # 1. Column read (4 corner/direction variants)
    for rev_c in (False, True):
        for rev_r in (False, True):
            cs = range(w - 1, -1, -1) if rev_c else range(w)
            rs = range(h - 1, -1, -1) if rev_r else range(h)
            p = [grid[r][c] for c in cs for r in rs if grid[r][c] != -1]
            routes.append((f"col_w{w}_rc{int(rev_c)}_rr{int(rev_r)}", tuple(p)))

    # 2. Row boustrophedon (2 variants)
    for start_rev in (False, True):
        p = []
        for r in range(h):
            row = [x for x in grid[r] if x != -1]
            if (r % 2 == 1) ^ start_rev:
                row.reverse()
            p.extend(row)
        routes.append((f"row_boust_w{w}_s{int(start_rev)}", tuple(p)))

    # 3. Column boustrophedon (2 variants)
    for start_rev in (False, True):
        p = []
        for c in range(w):
            col = [grid[r][c] for r in range(h) if grid[r][c] != -1]
            if (c % 2 == 1) ^ start_rev:
                col.reverse()
            p.extend(col)
        routes.append((f"col_boust_w{w}_s{int(start_rev)}", tuple(p)))

    # 4. Diagonal reads (2 main slopes x 2 directions)
    p1 = [grid[r][s - r] for s in range(h + w - 1) for r in range(h) if 0 <= s - r < w and grid[r][s - r] != -1]
    p2 = [grid[r][s - r] for s in range(h + w - 1) for r in range(h - 1, -1, -1) if 0 <= s - r < w and grid[r][s - r] != -1]
    p3 = [grid[r][r - d] for d in range(-(w - 1), h) for r in range(h) if 0 <= r - d < w and grid[r][r - d] != -1]
    routes.append((f"diag1_w{w}", tuple(p1)))
    routes.append((f"diag2_w{w}", tuple(p2)))
    routes.append((f"diag3_w{w}", tuple(p3)))

    # 5. Spiral CW from top-left
    top, bot, left, right = 0, h - 1, 0, w - 1
    sp = []
    while top <= bot and left <= right:
        for c in range(left, right + 1):
            if grid[top][c] != -1:
                sp.append(grid[top][c])
        top += 1
        for r in range(top, bot + 1):
            if grid[r][right] != -1:
                sp.append(grid[r][right])
        right -= 1
        if top <= bot:
            for c in range(right, left - 1, -1):
                if grid[bot][c] != -1:
                    sp.append(grid[bot][c])
            bot -= 1
        if left <= right:
            for r in range(bot, top - 1, -1):
                if grid[r][left] != -1:
                    sp.append(grid[r][left])
            left += 1
    routes.append((f"spiral_cw_w{w}", tuple(sp)))
    routes.append((f"spiral_ccw_rev_w{w}", tuple(reversed(sp))))

    return routes


def keyword_col_order(word: str) -> tuple[int, ...]:
    indexed = sorted(enumerate(word), key=lambda x: (x[1], x[0]))
    return tuple(i for i, _ in indexed)


KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "LUCID", "MEMORY",
    "BERLINCLOCK", "EASTNORTHEAST", "MENGENLEHREUHR", "WELTZEITUHR", "ALEXANDERPLATZ",
    "TUTANKHAMUN", "HOWARDCARTER", "CARTER", "EGYPT", "CAIRO", "NORTHEAST", "CLOCK",
    "BERLIN", "LANGLEY", "VIRGINIA", "SANBORN", "SCHEIDT", "WEBSTER", "SCULPTURE",
    "ANTIPODES", "CYRILLIC", "PROJECTOR", "LODESTONE", "COMPASS", "MAGNETIC", "NORTH",
    "UNDERGROUND", "ILLUSION", "IQLUSION", "DESPARATLY", "LAYER", "LAYERTWO", "SECRET",
    "CIPHER", "MATRIX", "QUAGMIRE", "VIGENERE", "BEAUFORT", "AUTOKEY", "GROMARK",
    "TRANSPOSE", "PERMUTATION", "COORDINATES", "LATITUDE", "LONGITUDE", "DEGREES",
    "MINUTES", "SECONDS", "OBSERVATORY", "MERIDIAN", "EQUINOX", "SOLSTICE", "SHADOWS",
    "ABSENCE", "NUANCE", "SUBTLE", "SHADING", "LIGHT", "INVISIBLE", "TOTALLY",
    "PASSAGE", "CHAMBER", "DOORWAY", "CANDLE", "FLAME", "FLICKER", "WONDERFUL",
    "THINGS", "SLOWLY", "DESPERATELY", "REMAINS", "DEBRIS", "TREMBLING", "BREACH",
    "DARKNESS", "WIDENED", "INSERTED", "ESCAPE", "AIR", "DETAILS", "EMERGED", "MIST",
    "STRANGE", "ANIMALS", "STATUES", "GOLD", "EVERYWHERE", "GLINT", "SILENCE",
    "CHECKPOINT", "CHARLIE", "WALL", "EASTBERLIN", "WESTBERLIN", "COLDWAR", "SOVIET",
    "MOSCOW", "WASHINGTON", "HEADQUARTERS", "CENTRAL", "INTELLIGENCE", "AGENCY",
    "KRYPTOGRAPHY", "CRYPTOGRAPHY", "CRYPTOLOGY", "ENIGMA", "POLYBIUS", "TRIFID",
    "BIFID", "PLAYFAIR", "HILL", "AFFINE", "SUBSTITUTION", "MASKING", "DISGUISE",
    "TECHNIQUE", "PUZZLE", "RIDDLE", "MYSTERY", "CLUE", "HIDDEN", "BURIED", "TREASURE",
]


def main() -> None:
    seen: dict[tuple[int, ...], str] = {}

    def add(name: str, perm: tuple[int, ...]) -> None:
        assert len(perm) == N and len(set(perm)) == N, f"Bad perm {name}"
        if perm not in seen:
            seen[perm] = name
        inv = invert_perm(perm)
        if inv not in seen:
            seen[inv] = f"{name}_inv"

    # 0. Identity & Reversal
    add("identity", tuple(range(N)))
    add("reverse", tuple(range(N - 1, -1, -1)))

    # 1. Incomplete Columnar w=2..7 all permutations
    for w in range(2, 8):
        for p in itertools.permutations(range(w)):
            add(f"col_w{w}_{''.join(map(str, p))}", columnar_perm(w, p))

    # 2. AMSCO w=2..6 all permutations
    for w in range(2, 7):
        for ss in (1, 2):
            for gm in ("seq", "chk"):
                for p in itertools.permutations(range(w)):
                    add(f"amsco_w{w}_s{ss}_{gm}_{''.join(map(str, p))}", amsco_perm(w, ss, gm, p))

    # 3. Myszkowski w=4..6 all tied weak orders
    for w in range(4, 7):
        for ranks in gen_tied_weak_orders(w):
            add(f"mysz_w{w}_{''.join(map(str, ranks))}", myszkowski_perm(w, ranks))

    # 4. Rail Fence rails=2..20
    for rails in range(2, 21):
        for off in range(2 * (rails - 1)):
            add(f"rail_r{rails}_o{off}", rail_fence_perm(rails, off))

    # 5. Grid routes w=2..31
    for w in range(2, 32):
        for name, perm in grid_routes(w):
            add(name, perm)

    # 6. Keyword columnar w=8..16
    for kw in KEYWORDS:
        if 8 <= len(kw) <= 16:
            order = keyword_col_order(kw)
            add(f"kwcol_{kw}", columnar_perm(len(kw), order))

    # 7. K3-style double incomplete-grid rotations (w1, w2 in 7..14)
    rot_perms: list[tuple[str, tuple[int, ...]]] = []
    for w in range(7, 15):
        h = (N + w - 1) // w
        grid = [[-1] * w for _ in range(h)]
        for i in range(N):
            grid[i // w][i % w] = i
        # 90 CW: col c=0..w-1, row r=h-1..0
        cw = tuple(grid[r][c] for c in range(w) for r in range(h - 1, -1, -1) if grid[r][c] != -1)
        ccw = tuple(grid[r][c] for c in range(w - 1, -1, -1) for r in range(h) if grid[r][c] != -1)
        rot_perms.append((f"rotCW{w}", cw))
        rot_perms.append((f"rotCCW{w}", ccw))
    for n1, p1 in rot_perms:
        for n2, p2 in rot_perms:
            comp = tuple(p1[p2[j]] for j in range(N))
            add(f"dbl_{n1}_{n2}", comp)

    print(f"Total unique 97-char transpositions (including inverses): {len(seen)}")

    # Write compact binary/text file for Rust: each line = "name\tp0,p1,...,p96"
    out_path = HERE / "transpositions_bank.tsv"
    with out_path.open("w", encoding="utf-8") as f:
        for perm, name in seen.items():
            f.write(f"{name}\t{','.join(map(str, perm))}\n")

    meta = {"count": len(seen), "file": str(out_path)}
    (HERE / "transpositions_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
