"""H286: Exact 3-stage sandwich verification (PolySub1 -> Trans -> PolySub2)
at Kryptos keyword length scales (p1, p2 in 2..14, p1+p2 <= 21 and boundary 22)
over a ~110k deduplicated 97-char transposition bank (including all w=2..8 permutations).

Follows AGENTS.md & SPEC.md:
1. Reads ciphertext, alphabets, and cribs strictly from k4.data.
2. Runs small-modulus (m=6, N=17) exhaustive oracle verifying 36 -> 12 canonical equivalence
   and gauge-fixed plaintext bijection.
3. Compiles solver.rs in OS temp dir (no build artifacts in repo) and runs on <= 6 threads.
4. Evaluates 12 blinded 97-char positive controls (4 holdout + 8 medium/long period p1+p2 in 17..21),
   real K4, and 20 fixed-composition K4 shuffles across Joint and Holdout (ENE->BC, BC->ENE) tracks.
5. Independently re-encrypts every returned 97-char candidate in pure Python and saves results.json.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122201
N_SHUFFLES = 20

ID_DIR = ROOT / "experiments" / "running_key_followup" / "identification"
ROUTES24_PATH = ROOT / "experiments" / "h70_route_sandwich" / "routes_24.json"
K123_WORDS_PATH = ROOT / "experiments" / "initials_rk" / "k123_words.json"


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h279_sandwich_medium_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


# ── Independent Pure-Python Cipher & Verification Primitives ──

def single_layer_enc_char(ch: str, k: int, alpha: str, mode: str) -> str:
    pi = alpha.index(ch)
    m = len(alpha)
    if mode == "Vig":
        ci = (pi + k) % m
    elif mode == "Beau":
        ci = (k - pi) % m
    elif mode == "Var":
        ci = (pi - k) % m
    else:
        raise ValueError(mode)
    return alpha[ci]


def encrypt_sandwich_py(
    pt: str,
    route: tuple[int, ...] | list[int],
    a1: str,
    m1: str,
    k1: list[int],
    a2: str,
    m2: str,
    k2: list[int],
) -> str:
    """Pointwise independent forward encryption:
    ct[route[u]] = E2(E1(pt[u], k1[u % p1]), k2[route[u] % p2]).
    """
    n = len(pt)
    p1, p2 = len(k1), len(k2)
    ct = [""] * n
    for u in range(n):
        z = route[u]
        mid = single_layer_enc_char(pt[u], k1[u % p1], a1, m1)
        ct[z] = single_layer_enc_char(mid, k2[z % p2], a2, m2)
    return "".join(ct)


CANONICAL_12_META: list[tuple[str, str, str, str, str, bool, int]] = [
    ("STD(Vig)->STD(Vig)", STD_ALPHABET, "Vig", STD_ALPHABET, "Vig", True, 5),
    ("STD(Beau)->STD(Vig)", STD_ALPHABET, "Beau", STD_ALPHABET, "Vig", True, 4),
    ("KRY(Vig)->KRY(Vig)", KRYPTOS_ALPHABET, "Vig", KRYPTOS_ALPHABET, "Vig", True, 5),
    ("KRY(Beau)->KRY(Vig)", KRYPTOS_ALPHABET, "Beau", KRYPTOS_ALPHABET, "Vig", True, 4),
    ("STD(Vig)->KRY(Vig)", STD_ALPHABET, "Vig", KRYPTOS_ALPHABET, "Vig", False, 4),
    ("STD(Vig)->KRY(Beau)", STD_ALPHABET, "Vig", KRYPTOS_ALPHABET, "Beau", False, 2),
    ("STD(Beau)->KRY(Vig)", STD_ALPHABET, "Beau", KRYPTOS_ALPHABET, "Vig", False, 2),
    ("STD(Beau)->KRY(Beau)", STD_ALPHABET, "Beau", KRYPTOS_ALPHABET, "Beau", False, 1),
    ("KRY(Vig)->STD(Vig)", KRYPTOS_ALPHABET, "Vig", STD_ALPHABET, "Vig", False, 4),
    ("KRY(Vig)->STD(Beau)", KRYPTOS_ALPHABET, "Vig", STD_ALPHABET, "Beau", False, 2),
    ("KRY(Beau)->STD(Vig)", KRYPTOS_ALPHABET, "Beau", STD_ALPHABET, "Vig", False, 2),
    ("KRY(Beau)->STD(Beau)", KRYPTOS_ALPHABET, "Beau", STD_ALPHABET, "Beau", False, 1),
]


# ── Step 1: Small-Modulus m=6 Exhaustive Oracle (36 schedules <-> 12 canonicals) ──

def run_small_modulus_oracle() -> dict:
    m = 6
    n_len = 17
    a_std = "ABCDEF"
    a_alt = "CAFDBE"  # non-commuting permutation of ABCDEF
    rng = random.Random(27906)
    route = list(range(n_len))
    rng.shuffle(route)
    crib_Idx = [1, 2, 3, 4, 9, 10, 11, 12]

    modes = ("Vig", "Beau", "Var")
    alphas = (("S", a_std), ("K", a_alt))

    checked_cases = 0
    for p1, p2 in [(2, 3), (3, 3), (3, 4)]:
        # Test both a planted satisfiable CT and a random CT
        for trial in range(2):
            if trial == 0:
                true_pt = "".join(rng.choice(a_std) for _ in range(n_len))
                ta1 = rng.choice([a_std, a_alt])
                ta2 = rng.choice([a_std, a_alt])
                tm1 = rng.choice(modes)
                tm2 = rng.choice(modes)
                tk1 = [rng.randrange(m) for _ in range(p1)]
                tk2 = [rng.randrange(m) for _ in range(p2)]
                ct = encrypt_sandwich_py(true_pt, route, ta1, tm1, tk1, ta2, tm2, tk2)
                cribs = {u: true_pt[u] for u in crib_Idx}
            else:
                ct = "".join(rng.choice(a_std) for _ in range(n_len))
                cribs = {u: rng.choice(a_std) for u in crib_Idx}

            # Brute-force all 36 schedules over m^(p1+p2) keys and collect distinct 17-char plaintexts
            sched_pts: dict[tuple[str, str, str, str], set[str]] = {}
            for (n1, al1) in alphas:
                for m1 in modes:
                    for (n2, al2) in alphas:
                        for m2 in modes:
                            pts: set[str] = set()
                            for k1 in itertools.product(range(m), repeat=p1):
                                for k2 in itertools.product(range(m), repeat=p2):
                                    # Check cribs first
                                    ok = True
                                    for u, pch in cribs.items():
                                        z = route[u]
                                        mid = single_layer_enc_char(pch, k1[u % p1], al1, m1)
                                        if single_layer_enc_char(mid, k2[z % p2], al2, m2) != ct[z]:
                                            ok = False
                                            break
                                    if not ok:
                                        continue
                                    # Decrypt full 17 chars
                                    pt_chars = []
                                    for u in range(n_len):
                                        z = route[u]
                                        # Invert E2 then E1
                                        c_idx = al2.index(ct[z])
                                        kv2 = k2[z % p2]
                                        if m2 == "Vig":
                                            mid_ch = al2[(c_idx - kv2) % m]
                                        elif m2 == "Beau":
                                            mid_ch = al2[(kv2 - c_idx) % m]
                                        else:
                                            mid_ch = al2[(c_idx + kv2) % m]
                                        mid_idx = al1.index(mid_ch)
                                        kv1 = k1[u % p1]
                                        if m1 == "Vig":
                                            p_ch = al1[(mid_idx - kv1) % m]
                                        elif m1 == "Beau":
                                            p_ch = al1[(kv1 - mid_idx) % m]
                                        else:
                                            p_ch = al1[(mid_idx + kv1) % m]
                                        pt_chars.append(p_ch)
                                    pts.add("".join(pt_chars))
                            sched_pts[(n1, m1, n2, m2)] = pts

            # Verify same-alphabet 9 -> 2 canonical collapse (5 +P, 4 -P)
            for an in ("S", "K"):
                plus_rep = sched_pts[(an, "Vig", an, "Vig")]
                minus_rep = sched_pts[(an, "Beau", an, "Vig")]
                for m1, m2 in [("Vig", "Vig"), ("Vig", "Var"), ("Var", "Vig"), ("Var", "Var"), ("Beau", "Beau")]:
                    assert sched_pts[(an, m1, an, m2)] == plus_rep
                    checked_cases += 1
                for m1, m2 in [("Vig", "Beau"), ("Var", "Beau"), ("Beau", "Vig"), ("Beau", "Var")]:
                    assert sched_pts[(an, m1, an, m2)] == minus_rep
                    checked_cases += 1

            # Verify cross-alphabet 18 -> 8 canonical collapse
            for an1, an2 in [("S", "K"), ("K", "S")]:
                for cm1, group1 in [("Vig", ("Vig", "Var")), ("Beau", ("Beau",))]:
                    for cm2, group2 in [("Vig", ("Vig", "Var")), ("Beau", ("Beau",))]:
                        rep = sched_pts[(an1, cm1, an2, cm2)]
                        for m1 in group1:
                            for m2 in group2:
                                assert sched_pts[(an1, m1, an2, m2)] == rep
                                checked_cases += 1

    return {"status": "PASS", "checked_schedule_equivalences": checked_cases}


# ── Step 2: Frozen Bigram Language Model & Disjoint Test Texts ──

def load_frozen_lm_and_texts(work_dir: Path) -> tuple[Path, list[str], tuple, tuple]:
    proto = json.loads((ID_DIR / "protocol_frozen.json").read_text(encoding="utf-8"))
    hashes = proto["frozen_hashes_sha256"]
    lm_npz = ID_DIR / "lm_bigram.npz"
    truth_path = ID_DIR / "dataset" / "truth.json"
    assert hashlib.sha256(lm_npz.read_bytes()).hexdigest() == hashes["lm_bigram_npz"]
    assert hashlib.sha256(truth_path.read_bytes()).hexdigest() == hashes["truth_json"]

    import numpy as np

    with np.load(lm_npz) as data:
        pi = data["pi"]
        trans = data["T"]
    log_pi = [float(math.log(float(x))) for x in pi]
    log_t = [[float(math.log(float(trans[i, j]))) for j in range(26)] for i in range(26)]

    lm_txt_path = work_dir / "lm_bigram.txt"
    vals = [f"{v:.15e}" for v in log_pi]
    for row in log_t:
        vals.extend(f"{v:.15e}" for v in row)
    lm_txt_path.write_text("\n".join(vals) + "\n", encoding="utf-8")

    truth_rows = json.loads(truth_path.read_text(encoding="utf-8"))
    texts = [r["plaintext"] for r in sorted(truth_rows, key=lambda r: r["pair_id"]) if "plaintext" in r]
    if not texts:
        # Fallback check on keys in truth.json
        for r in sorted(truth_rows, key=lambda r: r.get("pair_id", "")):
            for k, v in r.items():
                if isinstance(v, str) and len(v) >= 97 and v.isalpha() and v.isupper():
                    texts.append(v)
                    break
    return lm_txt_path, texts, tuple(log_pi), tuple(tuple(r) for r in log_t)


# ── Step 3: Build Comprehensive Deduplicated Transposition Bank (~110k routes) ──

def invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for j, src in enumerate(p):
        inv[src] = j
    return tuple(inv)


def columnar_perm(w: int, col_order: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    cols = [[] for _ in range(w)]
    for i in range(n):
        cols[i % w].append(i)
    out: list[int] = []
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
    out: list[int] = []
    for c in col_order:
        out.extend(cols[c])
    return tuple(out)


def myszkowski_perm(w: int, ranks: tuple[int, ...], n: int = N) -> tuple[int, ...]:
    rows = [list(range(i, min(i + w, n))) for i in range(0, n, w)]
    out: list[int] = []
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
    res: list[tuple[int, ...]] = []

    def rec(cur: list[int], max_used: int) -> None:
        if len(cur) == w:
            if max_used >= 1 and len(set(cur)) < w and len(set(cur)) == max_used + 1:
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
    out: list[int] = []
    for b in buckets:
        out.extend(b)
    return tuple(out)


def grid_routes(w: int, n: int = N) -> list[tuple[str, tuple[int, ...]]]:
    h = (n + w - 1) // w
    grid = [[-1] * w for _ in range(h)]
    for i in range(n):
        grid[i // w][i % w] = i
    routes: list[tuple[str, tuple[int, ...]]] = []
    for rev_c in (False, True):
        for rev_r in (False, True):
            cs = range(w - 1, -1, -1) if rev_c else range(w)
            rs = range(h - 1, -1, -1) if rev_r else range(h)
            p = [grid[r][c] for c in cs for r in rs if grid[r][c] != -1]
            routes.append((f"col_w{w}_rc{int(rev_c)}_rr{int(rev_r)}", tuple(p)))
    for start_rev in (False, True):
        p = []
        for r in range(h):
            row = [x for x in grid[r] if x != -1]
            if (r % 2 == 1) ^ start_rev:
                row.reverse()
            p.extend(row)
        routes.append((f"row_boust_w{w}_s{int(start_rev)}", tuple(p)))
    for start_rev in (False, True):
        p = []
        for c in range(w):
            col = [grid[r][c] for r in range(h) if grid[r][c] != -1]
            if (c % 2 == 1) ^ start_rev:
                col.reverse()
            p.extend(col)
        routes.append((f"col_boust_w{w}_s{int(start_rev)}", tuple(p)))
    p1 = [grid[r][s - r] for s in range(h + w - 1) for r in range(h) if 0 <= s - r < w and grid[r][s - r] != -1]
    p2 = [grid[r][s - r] for s in range(h + w - 1) for r in range(h - 1, -1, -1) if 0 <= s - r < w and grid[r][s - r] != -1]
    p3 = [grid[r][r - d] for d in range(-(w - 1), h) for r in range(h) if 0 <= r - d < w and grid[r][r - d] != -1]
    routes.append((f"diag1_w{w}", tuple(p1)))
    routes.append((f"diag2_w{w}", tuple(p2)))
    routes.append((f"diag3_w{w}", tuple(p3)))

    top, bot, left, right = 0, h - 1, 0, w - 1
    sp: list[int] = []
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


THEME_KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "LUCID", "MEMORY",
    "BERLINCLOCK", "EASTNORTHEAST", "MENGENLEHREUHR", "WELTZEITUHR", "ALEXANDERPLATZ",
    "TUTANKHAMUN", "HOWARDCARTER", "CARTER", "EGYPT", "CAIRO", "NORTHEAST", "CLOCK",
    "BERLIN", "LANGLEY", "VIRGINIA", "SANBORN", "SCHEIDT", "WEBSTER", "WILLIAMWEBSTER",
    "SCULPTURE", "ANTIPODES", "CYRILLIC", "PROJECTOR", "LODESTONE", "COMPASS", "MAGNETIC",
    "MAGNETICFIELD", "UNDERGROUND", "UNDERGRUUND", "ILLUSION", "IQLUSION", "DESPARATLY",
    "DESPERATELY", "LAYERTWO", "XLAYERTWO", "WONDERFULTHINGS", "YESWONDERFULTHINGS",
    "UPPERLEFTHANDCORNER", "SECRET", "CIPHER", "MATRIX", "QUAGMIRE", "VIGENERE",
    "BEAUFORT", "AUTOKEY", "GROMARK", "TRANSPOSE", "PERMUTATION", "COORDINATES",
    "LATITUDE", "LONGITUDE", "OBSERVATORY", "MERIDIAN", "EQUINOX", "SOLSTICE", "SHADOWS",
    "INVISIBLE", "PASSAGE", "CHAMBER", "DOORWAY", "CANDLE", "WONDERFUL", "TREMBLING",
    "DARKNESS", "CHECKPOINT", "CHARLIE", "EASTBERLIN", "WESTBERLIN", "WASHINGTON",
    "HEADQUARTERS", "INTELLIGENCE", "KRYPTOGRAPHY", "CRYPTOGRAPHY", "SUBSTITUTION",
    "TECHNIQUE", "DELIVERINGAMESSAGE", "WORLDCLOCK", "URANIAWELTZEITUHR",
]


def collect_corpus_words() -> list[str]:
    words: set[str] = set(THEME_KEYWORDS)
    if K123_WORDS_PATH.exists():
        raw = json.loads(K123_WORDS_PATH.read_text(encoding="utf-8"))
        for item in (raw if isinstance(raw, list) else raw.values()):
            if isinstance(item, str):
                for tok in re.findall(r"[A-Z]+", item.upper()):
                    if 7 <= len(tok) <= 20:
                        words.add(tok)
            elif isinstance(item, list):
                for sub in item:
                    if isinstance(sub, str):
                        for tok in re.findall(r"[A-Z]+", sub.upper()):
                            if 7 <= len(tok) <= 20:
                                words.add(tok)
    # Also harvest English words lengths 9..20 from existing corpus manifests/streams in repo
    for md_path in (ROOT / "notes").glob("*.md"):
        for tok in re.findall(r"[A-Za-z]{9,20}", md_path.read_text(encoding="utf-8")):
            words.add(tok.upper())
    return sorted(words)


def build_transposition_bank(work_dir: Path) -> tuple[Path, list[tuple[str, tuple[int, ...]]], dict]:
    seen: dict[tuple[int, ...], str] = {}
    family_counts: dict[str, int] = {}

    def add(family: str, name: str, route: tuple[int, ...]) -> None:
        assert len(route) == N and len(set(route)) == N
        if route not in seen:
            seen[route] = name
            family_counts[family] = family_counts.get(family, 0) + 1
        inv = invert_perm(route)
        if inv not in seen:
            seen[inv] = f"{name}_inv"
            family_counts[family] = family_counts.get(family, 0) + 1

    # 0. Identity & reversal
    add("identity_rev", "identity", tuple(range(N)))
    add("identity_rev", "reverse", tuple(range(N - 1, -1, -1)))

    # 1. Incomplete Columnar w=2..8 ALL permutations (46,232 x fwd/inv)
    for w in range(2, 9):
        for p in itertools.permutations(range(w)):
            add(f"col_w{w}_all", f"col_w{w}_{''.join(map(str, p))}", columnar_perm(w, p))

    # 2. AMSCO w=2..6 ALL permutations + w=7..14 keywords
    for w in range(2, 7):
        for ss in (1, 2):
            for gm in ("seq", "chk"):
                for p in itertools.permutations(range(w)):
                    add("amsco_w2_6", f"amsco_w{w}_s{ss}_{gm}_{''.join(map(str, p))}", amsco_perm(w, ss, gm, p))

    all_words = collect_corpus_words()
    seen_kw_orders: set[tuple[int, ...]] = set()
    for kw in THEME_KEYWORDS:
        if 7 <= len(kw) <= 14:
            ord_t = keyword_col_order(kw)
            for ss in (1, 2):
                for gm in ("seq", "chk"):
                    add("amsco_kw_w7_14", f"amsco_kw_{kw}_s{ss}_{gm}", amsco_perm(len(kw), ss, gm, ord_t))

    # 3. Myszkowski w=4..6 all tied weak orders
    for w in range(4, 7):
        for ranks in gen_tied_weak_orders(w):
            add("myszkowski_w4_6", f"mysz_w{w}_{''.join(map(str, ranks))}", myszkowski_perm(w, ranks))

    # 4. Rail Fence rails=2..24
    for rails in range(2, 25):
        for off in range(2 * (rails - 1)):
            add("rail_fence", f"rail_r{rails}_o{off}", rail_fence_perm(rails, off))

    # 5. Grid routes w=2..32
    for w in range(2, 33):
        for name, perm in grid_routes(w):
            add("grid_routes_w2_32", name, perm)

    # 6. Physical 4/31/31/31 & K3 24 routes from routes_24.json
    if ROUTES24_PATH.exists():
        r24 = json.loads(ROUTES24_PATH.read_text(encoding="utf-8"))
        items = r24 if isinstance(r24, list) else r24.get("routes", [])
        for idx, item in enumerate(items):
            perm = tuple(item["perm"])
            nm = item.get("name", f"route24_{idx}")
            add("physical_routes24", f"phys24_{nm}", perm)

    # 7. K3-style double incomplete-grid 90-degree rotations w1, w2 in 4..24 (includes (24,8) & (14,24))
    rot_perms: list[tuple[str, tuple[int, ...]]] = []
    for w in range(4, 25):
        h = (N + w - 1) // w
        grid = [[-1] * w for _ in range(h)]
        for i in range(N):
            grid[i // w][i % w] = i
        cw = tuple(grid[r][c] for c in range(w) for r in range(h - 1, -1, -1) if grid[r][c] != -1)
        ccw = tuple(grid[r][c] for c in range(w - 1, -1, -1) for r in range(h) if grid[r][c] != -1)
        rot_perms.append((f"rotCW{w}", cw))
        rot_perms.append((f"rotCCW{w}", ccw))
    for n1, p1 in rot_perms:
        for n2, p2 in rot_perms:
            comp = tuple(p1[p2[j]] for j in range(N))
            add("k3_double_rot_w4_24", f"dbl_{n1}_{n2}", comp)

    # 8. Wide keyword columnar w=9..20
    for kw in all_words:
        if 9 <= len(kw) <= 20:
            ord_t = keyword_col_order(kw)
            if ord_t not in seen_kw_orders:
                seen_kw_orders.add(ord_t)
                add("wide_kw_col_w9_20", f"kwcol_{kw[:16]}_{len(kw)}", columnar_perm(len(kw), ord_t))

    routes_list = [(name, perm) for perm, name in seen.items()]
    bin_path = work_dir / "routes.bin"
    buf = bytearray(len(routes_list) * N)
    for idx, (_, perm) in enumerate(routes_list):
        base = idx * N
        buf[base : base + N] = bytes(perm)
    bin_path.write_bytes(bytes(buf))
    return bin_path, routes_list, family_counts


# ── Step 4: Planted Blinded Positive Controls & Composition-Preserving Shuffles ──

def load_disjoint_english_windows() -> list[str]:
    ds_dir = ID_DIR / "dataset"
    streams: list[str] = []
    seen_pts: set[str] = set()
    if (ds_dir / "truth.json").exists():
        rows = json.loads((ds_dir / "truth.json").read_text(encoding="utf-8"))
        for r in sorted(rows, key=lambda x: (x.get("pair_id", ""), x.get("trial_id", ""))):
            for key in ("plaintext_97", "pt", "plaintext", "pt_raw"):
                if key in r and isinstance(r[key], str):
                    clean = re.sub(r"[^A-Z]", "", r[key].upper())
                    if len(clean) >= 97 and clean not in seen_pts:
                        seen_pts.add(clean)
                        streams.append(clean)
                    break
    assert len(streams) >= 24, f"Expected >=24 disjoint English plaintexts, got {len(streams)}"
    return streams


def make_cribbed_english_97(eng_streams: list[str], idx: int) -> str:
    src = eng_streams[idx % len(eng_streams)]
    assert len(src) >= 97
    pt = src[:21] + CRIBS[21] + src[34:63] + CRIBS[63] + src[74:97]
    assert len(pt) == 97
    assert check_cribs(pt) == (24, 24)
    return pt


def build_positive_controls(
    routes_list: list[tuple[str, tuple[int, ...]]],
    eng_streams: list[str],
) -> list[dict]:
    name_to_idx = {nm: i for i, (nm, _) in enumerate(routes_list)}
    rng = random.Random(SEED + 77)

    # Pick diverse non-trivial routes in the bank (including non-dict w=8 perm, K3 (24,8) rot, AMSCO, wide kw)
    w8_non_dict = columnar_perm(8, (5, 2, 7, 0, 6, 3, 1, 4))
    r_map = {perm: i for i, (_, perm) in enumerate(routes_list)}
    assert w8_non_dict in r_map, "w=8 arbitrary permutation must be in bank"

    k3_real_rot = [i for nm, i in name_to_idx.items() if nm == "dbl_rotCW24_rotCW8"][0]
    amsco_r = [i for nm, i in name_to_idx.items() if nm.startswith("amsco_w6_s1_chk_305142")][0]
    wide_kw_r = [i for nm, i in name_to_idx.items() if nm.startswith("kwcol_PALIMPSEST_")][0]
    phys_r = [i for nm, i in name_to_idx.items() if "phys24_" in nm][2]
    mysz_r = [i for nm, i in name_to_idx.items() if nm.startswith("mysz_w6_")][17]

    specs = [
        # 4 Holdout positive controls (2 for ENE->BC p1+p2<=11, 2 for BC->ENE p1+p2<=9)
        ("pos_hold_ene_1", "hold_ene", r_map[w8_non_dict], STD_ALPHABET, "Vig", 5, KRYPTOS_ALPHABET, "Var", 6),
        ("pos_hold_ene_2", "hold_ene", k3_real_rot, KRYPTOS_ALPHABET, "Beau", 6, KRYPTOS_ALPHABET, "Beau", 5),
        ("pos_hold_bc_1", "hold_bc", amsco_r, KRYPTOS_ALPHABET, "Var", 4, STD_ALPHABET, "Beau", 5),
        ("pos_hold_bc_2", "hold_bc", phys_r, STD_ALPHABET, "Beau", 5, STD_ALPHABET, "Vig", 4),
        # 8 Primary medium/long period positive controls (Kryptos keyword length scales p1+p2 in 17..21)
        ("pos_main_1_10x8_same", "main", r_map[w8_non_dict], KRYPTOS_ALPHABET, "Vig", 10, KRYPTOS_ALPHABET, "Var", 8),
        ("pos_main_2_10x8_cross", "main", k3_real_rot, STD_ALPHABET, "Vig", 10, KRYPTOS_ALPHABET, "Beau", 8),
        ("pos_main_3_7x10_cross", "main", amsco_r, KRYPTOS_ALPHABET, "Var", 7, STD_ALPHABET, "Vig", 10),
        ("pos_main_4_8x11_same", "main", wide_kw_r, STD_ALPHABET, "Beau", 8, STD_ALPHABET, "Beau", 11),
        ("pos_main_5_10x11_cross", "main", mysz_r, STD_ALPHABET, "Beau", 10, KRYPTOS_ALPHABET, "Var", 11),
        ("pos_main_6_8x13_cross", "main", phys_r, KRYPTOS_ALPHABET, "Vig", 8, STD_ALPHABET, "Beau", 13),
        ("pos_main_7_7x14_same", "main", k3_real_rot, KRYPTOS_ALPHABET, "Beau", 7, KRYPTOS_ALPHABET, "Vig", 14),
        ("pos_main_8_9x9_same", "main", r_map[w8_non_dict], KRYPTOS_ALPHABET, "Vig", 9, KRYPTOS_ALPHABET, "Vig", 9),
    ]

    positives: list[dict] = []
    for idx, (pid, kind, r_idx, a1, m1, p1, a2, m2, p2) in enumerate(specs):
        pt = make_cribbed_english_97(eng_streams, idx)
        k1 = [rng.randrange(26) for _ in range(p1)]
        k2 = [rng.randrange(26) for _ in range(p2)]
        route = routes_list[r_idx][1]
        ct = encrypt_sandwich_py(pt, route, a1, m1, k1, a2, m2, k2)
        positives.append(
            {
                "id": pid,
                "kind": kind,
                "true_r_idx": r_idx,
                "true_route_name": routes_list[r_idx][0],
                "true_a1": "STD" if a1 == STD_ALPHABET else "KRY",
                "true_m1": m1,
                "true_p1": p1,
                "true_k1": k1,
                "true_a2": "STD" if a2 == STD_ALPHABET else "KRY",
                "true_m2": m2,
                "true_p2": p2,
                "true_k2": k2,
                "true_pt": pt,
                "ct": ct,
            }
        )
    return positives


def verify_candidate_reencryption(
    cand: dict | None,
    expected_ct: str,
    routes_list: list[tuple[str, tuple[int, ...]]],
    require_24_cribs: bool,
) -> bool:
    if cand is None:
        return True
    r_idx = cand["r_idx"]
    cfg_idx = cand["cfg_idx"]
    _, a1, m1, a2, m2, _, _ = CANONICAL_12_META[cfg_idx]
    route = routes_list[r_idx][1]
    re_ct = encrypt_sandwich_py(cand["pt"], route, a1, m1, cand["k1"], a2, m2, cand["k2"])
    assert re_ct == expected_ct, f"Re-encryption mismatch for r_idx={r_idx}, cfg={cfg_idx}"
    if require_24_cribs:
        assert check_cribs(cand["pt"]) == (24, 24), "24-crib check failed on joint candidate"
    return True


def main() -> None:
    t_start = time.time()
    work_dir = find_temp_dir()
    print(f"[1/5] Running small-modulus m=6 exhaustive 36->12 canonical equivalence oracle...")
    oracle_res = run_small_modulus_oracle()
    print(f"      Oracle: {oracle_res}")

    print(f"[2/5] Loading frozen bigram LM & building deduplicated transposition bank...")
    lm_txt_path, _, log_pi, log_t = load_frozen_lm_and_texts(work_dir)
    eng_streams = load_disjoint_english_windows()
    routes_bin, routes_list, family_counts = build_transposition_bank(work_dir)
    print(f"      Total deduplicated 97-char routes (with inverses): {len(routes_list):,}")
    print(f"      Breakdown: {family_counts}")

    print(f"[3/5] Compiling Rust solver in temp dir ({work_dir})...")
    exe_path = work_dir / ("sandwich_medium_solver.exe" if os.name == "nt" else "sandwich_medium_solver")
    subprocess.run(
        [
            "rustc",
            "-C", "opt-level=3",
            "-C", "target-cpu=native",
            str(HERE / "solver.rs"),
            "-o", str(exe_path),
        ],
        check=True,
    )

    print(f"[4/5] Preparing jobs: real K4, 12 blinded positive controls, and {N_SHUFFLES} K4 shuffles...")
    positives = build_positive_controls(routes_list, eng_streams)
    rng_shuf = random.Random(SEED + 999)
    shuffles: list[tuple[str, str]] = []
    k4_chars = list(K4_CIPHERTEXT)
    for s_idx in range(N_SHUFFLES):
        arr = k4_chars[:]
        rng_shuf.shuffle(arr)
        shuffles.append((f"shuffle_{s_idx:02d}", "".join(arr)))

    jobs_tsv = work_dir / "jobs.tsv"
    ct_lookup: dict[str, str] = {"K4": K4_CIPHERTEXT}
    lines = [f"K4\t{K4_CIPHERTEXT}\t1"]
    for p in positives:
        do_h = "1" if p["kind"].startswith("hold_") else "0"
        lines.append(f"{p['id']}\t{p['ct']}\t{do_h}")
        ct_lookup[p["id"]] = p["ct"]
    for sid, sct in shuffles:
        lines.append(f"{sid}\t{sct}\t1")
        ct_lookup[sid] = sct
    jobs_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_out_json = work_dir / "raw_solver_out.json"
    subprocess.run(
        [
            str(exe_path),
            "--routes-bin", str(routes_bin),
            "--lm", str(lm_txt_path),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out_json),
            "--threads", str(THREADS),
        ],
        check=True,
    )

    print(f"[5/5] Performing independent Python 97-char forward re-encryption & statistical audit...")
    raw_res = json.loads(raw_out_json.read_text(encoding="utf-8"))
    job_map = {j["id"]: j for j in raw_res["jobs"]}

    reenc_verified = 0
    for jid, jdata in job_map.items():
        ect = ct_lookup[jid]
        for key_list in ("top_20", "top_21", "top_22"):
            for c in jdata[key_list]:
                verify_candidate_reencryption(c, ect, routes_list, require_24_cribs=True)
                c["route_name"] = routes_list[c["r_idx"]][0]
                c["full_ioc"] = round(index_of_coincidence(c["pt"]), 6)
                reenc_verified += 1
        for hkey in ("hold_ene_best", "hold_bc_best"):
            hc = jdata[hkey]
            if hc is not None:
                verify_candidate_reencryption(hc, ect, routes_list, require_24_cribs=False)
                hc["route_name"] = routes_list[hc["r_idx"]][0]
                hc["full_ioc"] = round(index_of_coincidence(hc["pt"]), 6)
                reenc_verified += 1

    # Audit positive controls
    pos_audit: list[dict] = []
    hold_pass = 0
    main_rank1_exact = 0
    for p in positives:
        jr = job_map[p["id"]]
        true_unk_ll = 0.0
        for st, en in ((0, 21), (34, 63), (74, 97)):
            prev = ord(p["true_pt"][st]) - 65
            true_unk_ll += log_pi[prev]
            for u in range(st + 1, en):
                cur = ord(p["true_pt"][u]) - 65
                true_unk_ll += log_t[prev][cur]
                prev = cur

        if p["kind"] == "hold_ene":
            best = jr["hold_ene_best"]
            held_hits = best["bc_hits"] if best else 0
            unk_match = sum(
                1 for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en)
                if best and best["pt"][u] == p["true_pt"][u]
            )
            ok = held_hits == 11 and unk_match == 73
            if ok:
                hold_pass += 1
            pos_audit.append({
                "id": p["id"],
                "kind": p["kind"],
                "true_periods": [p["true_p1"], p["true_p2"]],
                "true_route": p["true_route_name"],
                "held_bc_hits": held_hits,
                "unk_73_exact": unk_match,
                "best_unk_ll": best["unk_ll"] if best else None,
                "true_unk_ll": round(true_unk_ll, 6),
                "recovered_exact_97": ok,
            })
        elif p["kind"] == "hold_bc":
            best = jr["hold_bc_best"]
            held_hits = best["ene_hits"] if best else 0
            unk_match = sum(
                1 for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en)
                if best and best["pt"][u] == p["true_pt"][u]
            )
            ok = held_hits == 13 and unk_match == 73
            if ok:
                hold_pass += 1
            pos_audit.append({
                "id": p["id"],
                "kind": p["kind"],
                "true_periods": [p["true_p1"], p["true_p2"]],
                "true_route": p["true_route_name"],
                "held_ene_hits": held_hits,
                "unk_73_exact": unk_match,
                "best_unk_ll": best["unk_ll"] if best else None,
                "true_unk_ll": round(true_unk_ll, 6),
                "recovered_exact_97": ok,
            })
        else:
            top1 = jr["top_21"][0] if jr["top_21"] else None
            unk_match = sum(
                1 for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en)
                if top1 and top1["pt"][u] == p["true_pt"][u]
            )
            ok = top1 is not None and top1["pt"] == p["true_pt"]
            if ok:
                main_rank1_exact += 1
            pos_audit.append({
                "id": p["id"],
                "kind": p["kind"],
                "true_periods": [p["true_p1"], p["true_p2"]],
                "true_route": p["true_route_name"],
                "sat_can_21_total": jr["sat_can_21_same"] + jr["sat_can_21_cross"],
                "rank1_route": top1["route_name"] if top1 else None,
                "rank1_periods": [top1["p1"], top1["p2"]] if top1 else None,
                "unk_73_exact": unk_match,
                "rank1_unk_ll": top1["unk_ll"] if top1 else None,
                "true_unk_ll": round(true_unk_ll, 6),
                "recovered_exact_97": ok,
            })

    k4_res = job_map["K4"]
    shuf_rows = [job_map[f"shuffle_{i:02d}"] for i in range(N_SHUFFLES)]

    def best_ll_of(j: dict, key: str) -> float:
        return j[key][0]["unk_ll"] if j[key] else float("-inf")

    k4_best21_ll = best_ll_of(k4_res, "top_21")
    shuf_best21_lls = [best_ll_of(s, "top_21") for s in shuf_rows]
    k4_best22_ll = best_ll_of(k4_res, "top_22")
    shuf_best22_lls = [best_ll_of(s, "top_22") for s in shuf_rows]

    k4_hene_hits = k4_res["hold_ene_best"]["bc_hits"] if k4_res["hold_ene_best"] else 0
    shuf_hene_hits = [s["hold_ene_best"]["bc_hits"] if s["hold_ene_best"] else 0 for s in shuf_rows]
    k4_hbc_hits = k4_res["hold_bc_best"]["ene_hits"] if k4_res["hold_bc_best"] else 0
    shuf_hbc_hits = [s["hold_bc_best"]["ene_hits"] if s["hold_bc_best"] else 0 for s in shuf_rows]

    summary = {
        "experiment": "H279_sandwich_medium_exact",
        "threads_used": THREADS,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "oracle_m6": oracle_res,
        "transposition_bank": {
            "total_unique_routes": len(routes_list),
            "family_breakdown": family_counts,
        },
        "search_space": {
            "n_routes": len(routes_list),
            "canonical_configs": 12,
            "full_schedules_covered": 36,
            "primary_period_pairs_le_21": 141,
            "boundary_period_pairs_eq_22": 3,
            "primary_canonical_evaluations": len(routes_list) * 141 * 12,
            "primary_schedule_evaluations": len(routes_list) * 141 * 36,
            "independent_python_reencryptions_verified": reenc_verified,
        },
        "positive_controls_summary": {
            "holdout_exact_97_recovered": f"{hold_pass}/4",
            "main_rank1_exact_97_recovered": f"{main_rank1_exact}/8",
            "details": pos_audit,
        },
        "k4_results": k4_res,
        "shuffle_comparison_20": {
            "sat_can_21_same_k4": k4_res["sat_can_21_same"],
            "sat_can_21_same_shuf_mean": round(sum(s["sat_can_21_same"] for s in shuf_rows) / N_SHUFFLES, 2),
            "sat_can_21_same_shuf_minmax": [
                min(s["sat_can_21_same"] for s in shuf_rows),
                max(s["sat_can_21_same"] for s in shuf_rows),
            ],
            "sat_can_21_cross_k4": k4_res["sat_can_21_cross"],
            "sat_can_21_cross_shuf_mean": round(sum(s["sat_can_21_cross"] for s in shuf_rows) / N_SHUFFLES, 2),
            "sat_can_21_cross_shuf_minmax": [
                min(s["sat_can_21_cross"] for s in shuf_rows),
                max(s["sat_can_21_cross"] for s in shuf_rows),
            ],
            "best21_unk_ll_k4": k4_best21_ll if math.isfinite(k4_best21_ll) else None,
            "best21_unk_ll_shuffles_ge_k4": sum(1 for v in shuf_best21_lls if v >= k4_best21_ll),
            "best21_unk_ll_shuf_max": max(shuf_best21_lls) if any(math.isfinite(v) for v in shuf_best21_lls) else None,
            "best22_unk_ll_k4": k4_best22_ll if math.isfinite(k4_best22_ll) else None,
            "best22_unk_ll_shuffles_ge_k4": sum(1 for v in shuf_best22_lls if v >= k4_best22_ll),
            "hold_ene_to_bc_k4_hits": k4_hene_hits,
            "hold_ene_to_bc_shuffles_ge_k4": sum(1 for h in shuf_hene_hits if h >= k4_hene_hits),
            "hold_ene_to_bc_shuf_max": max(shuf_hene_hits),
            "hold_bc_to_ene_k4_hits": k4_hbc_hits,
            "hold_bc_to_ene_shuffles_ge_k4": sum(1 for h in shuf_hbc_hits if h >= k4_hbc_hits),
            "hold_bc_to_ene_shuf_max": max(shuf_hbc_hits),
            "shuffles_digest": [
                {
                    "id": s["id"],
                    "sat_can_21_same": s["sat_can_21_same"],
                    "sat_can_21_cross": s["sat_can_21_cross"],
                    "sat_can_22_same": s["sat_can_22_same"],
                    "sat_can_22_cross": s["sat_can_22_cross"],
                    "min_p_sum_same": s["min_p_sum_same"],
                    "min_p_sum_cross": s["min_p_sum_cross"],
                    "best21_unk_ll": best_ll_of(s, "top_21") if s["top_21"] else None,
                    "best22_unk_ll": best_ll_of(s, "top_22") if s["top_22"] else None,
                    "hold_ene_bc_hits": s["hold_ene_best"]["bc_hits"] if s["hold_ene_best"] else 0,
                    "hold_bc_ene_hits": s["hold_bc_best"]["ene_hits"] if s["hold_bc_best"] else 0,
                }
                for s in shuf_rows
            ],
        },
    }

    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Wrote {out_file}")
    print(
        f"Summary: pos_hold={hold_pass}/4, pos_main={main_rank1_exact}/8 | "
        f"K4 sat21(same={k4_res['sat_can_21_same']}, cross={k4_res['sat_can_21_cross']}), "
        f"best21_ll={k4_best21_ll:.3f} (shuffles >= K4: {summary['shuffle_comparison_20']['best21_unk_ll_shuffles_ge_k4']}/20) | "
        f"Holdout ENE->BC={k4_hene_hits}/11, BC->ENE={k4_hbc_hits}/13"
    )


if __name__ == "__main__":
    main()
