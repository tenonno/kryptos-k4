"""Experiment H101: Dual-Keyword Super-Encipherment (Exact Bipartite-Cycle Proof & Non-Commutative STD<->KRYPTOS Sweep).

Part A: Exact Bipartite-Graph Cycle Proof over Z_26 for commutative dual-keyword
        super-encipherment K[i] = (K1[i % p1] + K2[i % p2]) mod 26 (effective period
        lcm(p1, p2) up to 306, completely flattening IoC).
        - A1: ALL 2 <= p1 < p2 <= 18 (136 pairs) x {STD, KRYPTOS} x {Vig, Beau, Var}
        - A2: ALL coprime (p1, p2) with p1 + p2 <= 16 (25 pairs) combined with
              w = 2..6 columnar transpositions (872 perms + 872 inverses = 1,744 perms)
              in BOTH Order 1 (DualSub -> Trans) and Order 2 (Trans -> DualSub).

Part B: Non-Commutative STD <-> KRYPTOS Dual-Keyword Super-Encipherment.
        - B1: ALL 150 x 150 = 22,500 ordered pairs of Kryptos/Berlin/CIA keywords
              x 2 alphabet orders (STD->KRYPTOS, KRYPTOS->STD) x 9 mode pairs.
        - B2: Top 30 Kryptos keywords x ALL 169,426 English dictionary words
              (enable1_4_16.txt) in BOTH layer orders x 2 alphabet orders x 9 mode pairs
              (182,980,080 configs), using both O(1) exact hash lookup and full vectorized
              NumPy crib-match scoring.
"""

from __future__ import annotations

from collections import deque
from itertools import permutations
from math import gcd
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    recover_key_stream,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)

DICT_PATH = ROOT / "data" / "enable1_4_16.txt"
N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_PT_STR = "".join(CRIB_CHARS[int(i)] for i in CRIB_POS)

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

# Lookup tables between STD and KRYPTOS indices
STD_TO_KRY = np.array([KRY_IDX[ch] for ch in STD_ALPHABET], dtype=np.int16)
KRY_TO_STD = np.array([STD_IDX[ch] for ch in KRYPTOS_ALPHABET], dtype=np.int16)

MODES = ("vig", "beau", "var")

# ---------------------------------------------------------------------------
# 150 Curated Kryptos / Berlin / CIA / Sculpture Keywords (deduplicated)
# ---------------------------------------------------------------------------
RAW_KEYWORDS = [
    # Top 30 primary Kryptos / K1-K4 / Sanborn / Berlin keywords
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "BERLIN", "CLOCK", "WELTZEITUHR", "SHADOW", "FORCES",
    "LUCID", "MEMORY", "ILLUSION", "IQLUSION", "UNDERGRUUND",
    "UNDERGROUND", "DESPARATLY", "DESPERATELY", "INVISIBLE", "DIGETAL",
    "INTERPRETATU", "LANGLEY", "SANBORN", "SCHEIDT", "WEBSTER",
    "CARTER", "EGYPT", "TUTANKHAMUN", "ALEXANDERPLATZ", "COMPASS",
    # Additional 120 thematic keywords (CIA, Berlin, Cold War, Cryptography, Sculpture)
    "VIRGINIA", "CENTRAL", "INTELLIGENCE", "AGENCY", "SCULPTURE",
    "COPPER", "GRANITE", "LODESTONE", "MAGNETIC", "NORTH",
    "NORTHEAST", "EAST", "SOUTH", "WEST", "NORTHWEST",
    "SOUTHEAST", "SOUTHWEST", "AZIMUTH", "BEARING", "DEGREE",
    "DEGREES", "LATITUDE", "LONGITUDE", "COORDINATES", "LOCATION",
    "POSITION", "BURIED", "HIDDEN", "SECRET", "CIPHER",
    "CODE", "MATRIX", "TABLEAU", "VIGENERE", "BEAUFORT",
    "QUAGMIRE", "ENIGMA", "MORSE", "POLYBIUS", "TRANSPOSITION",
    "COLUMNAR", "GRILLE", "CARDAN", "MASK", "KEY",
    "KEYWORD", "ALPHABET", "PERIOD", "SHIFT", "ROTATE",
    "WALL", "CHECKPOINT", "CHARLIE", "BRANDENBURG", "POTSDAM",
    "SPREE", "TIERGARTEN", "MITTE", "EASTBERLIN", "WESTBERLIN",
    "REUNIFICATION", "NOVEMBER", "OCTOBER", "AUTUMN", "WINTER",
    "WORLDCLOCK", "URANIA", "TIMEZONE", "MERIDIAN", "GREENWICH",
    "HOUR", "MINUTE", "SECOND", "PENDULUM", "SUNDIAL",
    "TOMB", "PHARAOH", "VALLEY", "KINGS", "LUXOR",
    "CAIRO", "PYRAMID", "SPHINX", "HIEROGLYPH", "PAPYRUS",
    "CHAMBER", "DOORWAY", "CANDLE", "FLAME", "DARKNESS",
    "LIGHT", "WONDERFUL", "THINGS", "TREASURE", "GOLD",
    "PASSAGE", "TUNNEL", "VAULT", "ARCHIVES", "HEADQUARTERS",
    "COURTYARD", "FOUNTAIN", "POOL", "WATER", "PETRIFIED",
    "WOOD", "QUARTZ", "SLATE", "WHIRLPOOL", "VORTEX",
    "SPIRAL", "HELIX", "LABYRINTH", "MAZE", "RIDDLE",
    "PUZZLE", "MYSTERY", "ENIGMATIC", "OBSCURE", "CRYPTIC",
    "ANTIPODES", "CYRILLIC", "PROJECTOR", "MEDUSA", "PANDORA",
    "ORPHEUS", "ATLAS", "HERMES", "MERCURY", "APOLLO",
    "ECLIPSE", "EQUINOX", "SOLSTICE", "HORIZON", "ZENITH",
    "NADIR", "PARALLAX", "SPECTRUM", "PRISM", "MIRROR",
    "ECHO", "SIGNAL", "BEACON", "STATION", "OUTPOST",
]

# Deduplicate while preserving order, keep strictly 150 keywords
_seen_kw: set[str] = set()
KEYWORDS_150: list[str] = []
for _w in RAW_KEYWORDS:
    _u = _w.strip().upper()
    if _u and _u.isalpha() and _u not in _seen_kw:
        _seen_kw.add(_u)
        KEYWORDS_150.append(_u)
KEYWORDS_150 = KEYWORDS_150[:150]
assert len(KEYWORDS_150) == 150, f"Expected 150 keywords, got {len(KEYWORDS_150)}"
TOP30_KEYWORDS = KEYWORDS_150[:30]


# ---------------------------------------------------------------------------
# Cipher Helpers (exact match with k4.ciphers)
# ---------------------------------------------------------------------------
def enc_arr(p: np.ndarray, k: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (p + k) % 26
    if mode == "beau":
        return (k - p) % 26
    if mode == "var":
        return (p - k) % 26
    raise ValueError(mode)


def dec_arr(c: np.ndarray, k: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c - k) % 26
    if mode == "beau":
        return (k - c) % 26
    if mode == "var":
        return (c + k) % 26
    raise ValueError(mode)


def rec_key_arr(c: np.ndarray, p: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c - p) % 26
    if mode == "beau":
        return (c + p) % 26
    if mode == "var":
        return (p - c) % 26
    raise ValueError(mode)


def decrypt_single_layer(text: str, key: str, alphabet: str, mode: str) -> str:
    if mode == "vig":
        return vigenere_decrypt(text, key, alphabet)
    if mode == "beau":
        return beaufort_decrypt(text, key, alphabet)
    if mode == "var":
        return variant_beaufort_decrypt(text, key, alphabet)
    raise ValueError(mode)


def encrypt_single_layer(text: str, key: str, alphabet: str, mode: str) -> str:
    if mode == "vig":
        return vigenere_encrypt(text, key, alphabet)
    if mode == "beau":
        return beaufort_decrypt(text, key, alphabet)  # Beaufort is self-reciprocal
    if mode == "var":
        # Var encrypt: C = (P - K) % 26, which is vigenere_decrypt!
        return vigenere_decrypt(text, key, alphabet)
    raise ValueError(mode)


def encrypt_dual_layer(
    pt: str,
    k1: str,
    a1: str,
    m1: str,
    k2: str,
    a2: str,
    m2: str,
) -> str:
    mid = encrypt_single_layer(pt, k1, a1, m1)
    return encrypt_single_layer(mid, k2, a2, m2)


def decrypt_dual_layer(
    ct: str,
    k1: str,
    a1: str,
    m1: str,
    k2: str,
    a2: str,
    m2: str,
) -> str:
    mid = decrypt_single_layer(ct, k2, a2, m2)
    return decrypt_single_layer(mid, k1, a1, m1)


# ---------------------------------------------------------------------------
# Columnar Transposition Generator (w = 2..6 -> 872 perms + 872 inverses)
# ---------------------------------------------------------------------------
def build_columnar_perms(n: int = N, max_w: int = 6) -> list[tuple[str, np.ndarray]]:
    """Build all w=2..6 columnar transposition perms (872) and their inverses (872)."""
    perms: list[tuple[str, np.ndarray]] = []
    for w in range(2, max_w + 1):
        # Standard columnar: write row-by-row into width w, read columns in perm order
        cols = [list(range(c, n, w)) for c in range(w)]
        for order in permutations(range(w)):
            # enc_perm[out_idx] = in_idx (CT[out_idx] = PT[enc_perm[out_idx]])
            enc = np.array([idx for c in order for idx in cols[c]], dtype=np.int32)
            inv = np.empty(n, dtype=np.int32)
            inv[enc] = np.arange(n, dtype=np.int32)
            tag = f"w{w}:{''.join(str(x) for x in order)}"
            perms.append((f"{tag}:fwd", enc))
            perms.append((f"{tag}:inv", inv))
    return perms


# ---------------------------------------------------------------------------
# Part A: Exact Bipartite-Graph Spanning-Forest Consistency Check over Z_26
# ---------------------------------------------------------------------------
def bipartite_bfs_check(
    p1: int,
    p2: int,
    positions: np.ndarray,
    weights: np.ndarray,
) -> dict:
    """Exact BFS spanning-forest consistency check for K1[i%p1] + K2[i%p2] == w_i (mod 26).

    Returns dict with conflicts, rank, nullity, n_cycles, comp_id, pot_L, pot_R.
    """
    n_verts = p1 + p2
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_verts)]
    for e_idx in range(len(positions)):
        pos = int(positions[e_idx])
        u = pos % p1
        v = p1 + (pos % p2)
        w = int(weights[e_idx])
        adj[u].append((v, w, e_idx))
        adj[v].append((u, w, e_idx))

    pot = [-1] * n_verts
    comp = [-1] * n_verts
    edge_in_tree = [False] * len(positions)
    comp_count = 0
    tree_edges = 0

    for start in range(n_verts):
        if comp[start] != -1:
            continue
        pot[start] = 0
        comp[start] = comp_count
        q = deque([start])
        while q:
            curr = q.popleft()
            p_curr = pot[curr]
            for nxt, w, e_idx in adj[curr]:
                if comp[nxt] == -1:
                    comp[nxt] = comp_count
                    pot[nxt] = (w - p_curr) % 26
                    edge_in_tree[e_idx] = True
                    tree_edges += 1
                    q.append(nxt)
        comp_count += 1

    conflicts = 0
    for e_idx in range(len(positions)):
        if edge_in_tree[e_idx]:
            continue
        pos = int(positions[e_idx])
        u = pos % p1
        v = p1 + (pos % p2)
        w = int(weights[e_idx])
        if (pot[u] + pot[v]) % 26 != w:
            conflicts += 1

    return {
        "conflicts": conflicts,
        "rank": tree_edges,
        "nullity": comp_count,  # == (p1 + p2) - tree_edges
        "n_cycles": len(positions) - tree_edges,
        "comp": comp,
        "pot_L": pot[:p1],
        "pot_R": pot[p1:],
    }


def evaluate_forced_plaintext(
    ct_idx: np.ndarray,
    alphabet: str,
    mode: str,
    p1: int,
    p2: int,
    bfs_res: dict,
    crib_positions_set: set[int],
) -> tuple[int, float, float, str]:
    """For a 0-conflict bipartite solution, decrypt all uniquely forced positions.

    A position i in 0..N-1 is uniquely determined iff (i % p1) and (p1 + i % p2)
    belong to the same connected component of the crib bipartite graph!
    """
    comp = bfs_res["comp"]
    pot_L = bfs_res["pot_L"]
    pot_R = bfs_res["pot_R"]
    forced_chars: list[str] = []
    noncrib_chars: list[str] = []
    full_chars: list[str] = []
    for i in range(len(ct_idx)):
        u = i % p1
        v = p1 + (i % p2)
        if comp[u] == comp[v]:
            k_val = (pot_L[u] + pot_R[v - p1]) % 26
            c_val = int(ct_idx[i])
            if mode == "vig":
                p_val = (c_val - k_val) % 26
            elif mode == "beau":
                p_val = (k_val - c_val) % 26
            else:
                p_val = (c_val + k_val) % 26
            ch = alphabet[p_val]
            forced_chars.append(ch)
            full_chars.append(ch)
            if i not in crib_positions_set:
                noncrib_chars.append(ch)
        else:
            full_chars.append("?")
    forced_ioc = index_of_coincidence("".join(forced_chars)) if len(forced_chars) >= 2 else 0.0
    noncrib_ioc = index_of_coincidence("".join(noncrib_chars)) if len(noncrib_chars) >= 2 else 0.0
    return len(forced_chars), forced_ioc, noncrib_ioc, "".join(full_chars)


def build_cycle_matrix(p1: int, p2: int, positions: np.ndarray) -> np.ndarray:
    """Build fundamental-cycle parity matrix M of shape (n_cycles, len(positions)).

    For any weight vector w (mod 26), (M @ w) % 26 == 0 iff the bipartite system
    K1[i%p1] + K2[i%p2] == w_i (mod 26) is consistent (0 conflicts).
    Moreover, count_nonzero((M @ w) % 26) == exact BFS conflict count!
    """
    n_verts = p1 + p2
    n_edges = len(positions)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_verts)]
    for e_idx in range(n_edges):
        pos = int(positions[e_idx])
        u = pos % p1
        v = p1 + (pos % p2)
        adj[u].append((v, e_idx))
        adj[v].append((u, e_idx))

    visited = [False] * n_verts
    parent = [-1] * n_verts
    parent_edge = [-1] * n_verts
    depth = [0] * n_verts
    in_tree = [False] * n_edges

    for start in range(n_verts):
        if visited[start]:
            continue
        visited[start] = True
        q = deque([start])
        while q:
            curr = q.popleft()
            for nxt, e_idx in adj[curr]:
                if not visited[nxt]:
                    visited[nxt] = True
                    parent[nxt] = curr
                    parent_edge[nxt] = e_idx
                    depth[nxt] = depth[curr] + 1
                    in_tree[e_idx] = True
                    q.append(nxt)

    rows: list[np.ndarray] = []
    for e_idx in range(n_edges):
        if in_tree[e_idx]:
            continue
        pos = int(positions[e_idx])
        u = pos % p1
        v = p1 + (pos % p2)
        # Reconstruct tree path from u to v
        path_u: list[int] = []
        path_v: list[int] = []
        cu, cv = u, v
        while depth[cu] > depth[cv]:
            path_u.append(parent_edge[cu])
            cu = parent[cu]
        while depth[cv] > depth[cu]:
            path_v.append(parent_edge[cv])
            cv = parent[cv]
        while cu != cv:
            path_u.append(parent_edge[cu])
            cu = parent[cu]
            path_v.append(parent_edge[cv])
            cv = parent[cv]
        # Cycle edges in order: e_idx (u -> v), then reverse(path_v) (v -> lca), then path_u (lca -> u)
        # Wait: let's follow vertices: u --(e_idx)--> v --(path_v)--> lca --(reverse(path_u))--> u
        cycle_edges = [e_idx] + path_v + list(reversed(path_u))
        row = np.zeros(n_edges, dtype=np.int16)
        sign = 1
        for ce in cycle_edges:
            row[ce] += sign
            sign = -sign
        rows.append(row)

    if not rows:
        return np.zeros((0, n_edges), dtype=np.int16)
    return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# Synthetic Self-Test
# ---------------------------------------------------------------------------
def run_self_tests() -> None:
    print("=== Running Synthetic Self-Tests ===")
    # Construct a 97-char English-like plaintext with official cribs at 21..33 and 63..73
    base_eng = (
        "INTHEBEGINNINGTHEREWAS"  # 0..21 (22 chars, we'll slice 0..21 -> 21 chars)
    )[:21]
    mid_eng = (
        "ANDTHESECRETMESSAGEWASWRITTENINTHECOPPER"  # 40 chars -> slice 29 chars for 34..62
    )[:29]
    tail_eng = (
        "ATTHECENTRALINTELLIGENCE"  # 24 chars -> slice 23 chars for 74..96
    )[:23]
    synth_pt = base_eng + "EASTNORTHEAST" + mid_eng + "BERLINCLOCK" + tail_eng
    assert len(synth_pt) == 97
    assert check_cribs(synth_pt) == (24, 24)
    synth_ioc = index_of_coincidence(synth_pt)

    # Self-Test 1: Dual-Keyword p1=7, p2=11 (effective period 77!) over KRYPTOS
    ct_dual = encrypt_dual_layer(
        synth_pt, "KRYPTOS", KRYPTOS_ALPHABET, "vig", "BERLINCLOCK", KRYPTOS_ALPHABET, "vig"
    )
    ct_dual_idx = np.array([KRY_IDX[c] for c in ct_dual], dtype=np.int16)
    pt_crib_kry = np.array([KRY_IDX[c] for c in CRIB_PT_STR], dtype=np.int16)
    w_dual = rec_key_arr(ct_dual_idx[CRIB_POS], pt_crib_kry, "vig")

    bfs_res = bipartite_bfs_check(7, 11, CRIB_POS, w_dual)
    M_7_11 = build_cycle_matrix(7, 11, CRIB_POS)
    mat_conflicts = int(np.count_nonzero((M_7_11 @ w_dual) % 26))
    assert bfs_res["conflicts"] == 0, f"Expected 0 conflicts, got {bfs_res['conflicts']}"
    assert mat_conflicts == 0, f"Expected 0 matrix conflicts, got {mat_conflicts}"
    assert bfs_res["nullity"] == 1, f"Expected nullity=1 for (7,11), got {bfs_res['nullity']}"

    n_forced, f_ioc, nc_ioc, rec_pt = evaluate_forced_plaintext(
        ct_dual_idx, KRYPTOS_ALPHABET, "vig", 7, 11, bfs_res, set(CRIB_CHARS.keys())
    )
    assert n_forced == 97 and rec_pt == synth_pt, "Failed to recover 97/97 dual-keyword plaintext!"
    print(
        f"  [PASS] Test 1a (Dual-Key p1=7, p2=11, eff_period=77): "
        f"conflicts=0, nullity={bfs_res['nullity']}, forced=97/97, IoC={f_ioc:.4f} (orig {synth_ioc:.4f})"
    )

    # Self-Test 1b: Dual-Keyword (7, 11) + Columnar Transposition w=5
    cols_5 = [list(range(c, 97, 5)) for c in range(5)]
    order_5 = (2, 0, 4, 1, 3)
    enc_perm = np.array([idx for c in order_5 for idx in cols_5[c]], dtype=np.int32)
    inv_perm = np.empty(97, dtype=np.int32)
    inv_perm[enc_perm] = np.arange(97, dtype=np.int32)
    ct_dual_trans = "".join(ct_dual[i] for i in enc_perm)
    ct_dt_idx = np.array([KRY_IDX[c] for c in ct_dual_trans], dtype=np.int16)
    untrans_idx = ct_dt_idx[inv_perm]
    w_dt = rec_key_arr(untrans_idx[CRIB_POS], pt_crib_kry, "vig")
    assert int(np.count_nonzero((M_7_11 @ w_dt) % 26)) == 0
    print("  [PASS] Test 1b (Dual-Key p1=7, p2=11 + Columnar w=5): inverse perm detected with 0 conflicts")

    # Self-Test 2: Non-Commutative STD(KRYPTOS) -> KRYPTOS(BERLINCLOCK)
    ct_nc = encrypt_dual_layer(
        synth_pt, "KRYPTOS", STD_ALPHABET, "vig", "BERLINCLOCK", KRYPTOS_ALPHABET, "beau"
    )
    # Peel Layer 1 (STD, KRYPTOS, vig) forward from crib PT -> MID -> req_K2 in KRYPTOS (beau)
    pt_crib_std = np.array([STD_IDX[c] for c in CRIB_PT_STR], dtype=np.int16)
    k1_crib_std = np.array([STD_IDX["KRYPTOS"[int(i) % 7]] for i in CRIB_POS], dtype=np.int16)
    mid_std = enc_arr(pt_crib_std, k1_crib_std, "vig")
    mid_kry = STD_TO_KRY[mid_std]
    ct_nc_kry = np.array([KRY_IDX[ct_nc[int(i)]] for i in CRIB_POS], dtype=np.int16)
    req_k2_kry = rec_key_arr(ct_nc_kry, mid_kry, "beau")
    # Reconstruct L=11 keyword from req_k2_kry
    slots = [-1] * 11
    consistent = True
    for pos, kv in zip(CRIB_POS, req_k2_kry):
        r = int(pos) % 11
        if slots[r] == -1:
            slots[r] = int(kv)
        elif slots[r] != int(kv):
            consistent = False
    assert consistent
    recovered_k2 = "".join(KRYPTOS_ALPHABET[v] for v in slots)
    assert recovered_k2 == "BERLINCLOCK", f"Expected BERLINCLOCK, got {recovered_k2}"
    rec_pt_nc = decrypt_dual_layer(
        ct_nc, "KRYPTOS", STD_ALPHABET, "vig", recovered_k2, KRYPTOS_ALPHABET, "beau"
    )
    assert check_cribs(rec_pt_nc) == (24, 24) and rec_pt_nc == synth_pt
    print(
        f"  [PASS] Test 2 (Non-Commutative STD(KRYPTOS,vig) -> KRYPTOS(BERLINCLOCK,beau)): "
        f"recovered K2='{recovered_k2}', 24/24 cribs, 97/97 exact plaintext!"
    )


# ---------------------------------------------------------------------------
# Part A Runner
# ---------------------------------------------------------------------------
def run_part_a() -> dict:
    t0 = time.perf_counter()
    print("\n=== Part A: Exact Bipartite-Graph Cycle Proof over Z_26 ===")
    crib_set = set(CRIB_CHARS.keys())
    alphabets = [("STD", STD_ALPHABET, STD_IDX), ("KRYPTOS", KRYPTOS_ALPHABET, KRY_IDX)]

    ct_arrays = {
        name: np.array([idx_map[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        for name, _, idx_map in alphabets
    }
    pt_crib_arrays = {
        name: np.array([idx_map[c] for c in CRIB_PT_STR], dtype=np.int16)
        for name, _, idx_map in alphabets
    }

    # --- A1: No transposition, ALL 2 <= p1 < p2 <= 18 ---
    a1_configs = 0
    a1_analytic_keys_sum = 0
    a1_zero_conflicts: list[dict] = []
    a1_min_conflict_with_cycles = 999
    a1_best_forced_ioc = 0.0
    a1_best_noncrib_ioc = 0.0
    a1_best_noncrib_ioc_n20 = 0.0

    for p1 in range(2, 18):
        for p2 in range(p1 + 1, 19):
            eff_keys = 26 ** (p1 + p2 - gcd(p1, p2))
            for aname, alph, _ in alphabets:
                ct_idx = ct_arrays[aname]
                pt_crib = pt_crib_arrays[aname]
                for mode in MODES:
                    a1_configs += 1
                    a1_analytic_keys_sum += eff_keys
                    w = rec_key_arr(ct_idx[CRIB_POS], pt_crib, mode)
                    res = bipartite_bfs_check(p1, p2, CRIB_POS, w)
                    if res["n_cycles"] > 0 and res["conflicts"] < a1_min_conflict_with_cycles:
                        a1_min_conflict_with_cycles = res["conflicts"]
                    if res["conflicts"] == 0:
                        n_forced, f_ioc, nc_ioc, rec_pt = evaluate_forced_plaintext(
                            ct_idx, alph, mode, p1, p2, res, crib_set
                        )
                        if f_ioc > a1_best_forced_ioc:
                            a1_best_forced_ioc = f_ioc
                        if n_forced > 24 and nc_ioc > a1_best_noncrib_ioc:
                            a1_best_noncrib_ioc = nc_ioc
                        if (n_forced - 24) >= 20 and nc_ioc > a1_best_noncrib_ioc_n20:
                            a1_best_noncrib_ioc_n20 = nc_ioc
                        a1_zero_conflicts.append({
                            "p1": p1,
                            "p2": p2,
                            "lcm": (p1 * p2) // gcd(p1, p2),
                            "alphabet": aname,
                            "mode": mode,
                            "rank": res["rank"],
                            "nullity": res["nullity"],
                            "n_cycles": res["n_cycles"],
                            "n_forced": n_forced,
                            "forced_ioc": f_ioc,
                            "noncrib_ioc": nc_ioc,
                            "sample_pt": rec_pt,
                        })

    # Count unique (p1, p2) with cycles > 0 and conflicts == 0
    a1_nontrivial_zero = [x for x in a1_zero_conflicts if x["n_cycles"] > 0]
    a1_forest_zero = [x for x in a1_zero_conflicts if x["n_cycles"] == 0]
    print(
        f"  A1 (no trans, 2<=p1<p2<=18): {a1_configs} configs tested "
        f"(analytic keyspace sum = {a1_analytic_keys_sum:.3e})"
    )
    print(
        f"     0-conflict total = {len(a1_zero_conflicts)} "
        f"(trivially acyclic forests [n_cycles==0]: {len(a1_forest_zero)}, "
        f"nontrivial [n_cycles>0]: {len(a1_nontrivial_zero)})"
    )
    print(
        f"     min conflicts when n_cycles>0: {a1_min_conflict_with_cycles} | "
        f"best forced_ioc={a1_best_forced_ioc:.4f}, best noncrib_ioc(n>=20)={a1_best_noncrib_ioc_n20:.4f}"
    )
    for item in sorted(a1_zero_conflicts, key=lambda x: (-x["n_forced"], -x["noncrib_ioc"]))[:8]:
        print(
            f"     0-conf ({item['p1']},{item['p2']}) lcm={item['lcm']} {item['alphabet']}/{item['mode']}: "
            f"cycles={item['n_cycles']} nullity={item['nullity']} forced={item['n_forced']}/97 "
            f"f_ioc={item['forced_ioc']:.4f} nc_ioc={item['noncrib_ioc']:.4f}"
        )

    # --- A2: Coprime (p1, p2) with p1 + p2 <= 16 x 1,744 Columnar Transpositions ---
    coprime_pairs = [
        (p1, p2)
        for p1 in range(2, 15)
        for p2 in range(p1 + 1, 16)
        if p1 + p2 <= 16 and gcd(p1, p2) == 1
    ]
    perms = build_columnar_perms(N, max_w=6)
    n_perms = len(perms)
    perm_mat = np.stack([p for _, p in perms], axis=0)  # (1744, 97)

    # Order 1: PT -> DualSub -> ColTrans -> CT (apply perm to CT to invert trans, cribs at CRIB_POS)
    a2_order1_configs = 0
    a2_order1_zero: list[dict] = []
    a2_order1_min_conf = 999
    a2_analytic_keys_sum = 0

    for p1, p2 in coprime_pairs:
        M = build_cycle_matrix(p1, p2, CRIB_POS)  # (n_cycles, 24)
        n_cyc = M.shape[0]
        eff_keys = 26 ** (p1 + p2 - 1)
        for aname, alph, _ in alphabets:
            ct_idx = ct_arrays[aname]
            pt_crib = pt_crib_arrays[aname]
            # ct_perm_cribs: (1744, 24)
            ct_perm_cribs = ct_idx[perm_mat[:, CRIB_POS]]
            for mode in MODES:
                a2_order1_configs += n_perms
                a2_analytic_keys_sum += eff_keys * n_perms
                W = rec_key_arr(ct_perm_cribs, pt_crib[None, :], mode)  # (1744, 24)
                if n_cyc == 0:
                    conflicts_vec = np.zeros(n_perms, dtype=np.int16)
                else:
                    # (1744, n_cycles)
                    res_mat = (W @ M.T) % 26
                    conflicts_vec = np.count_nonzero(res_mat, axis=1)
                mn = int(conflicts_vec.min())
                if mn < a2_order1_min_conf:
                    a2_order1_min_conf = mn
                zero_idxs = np.flatnonzero(conflicts_vec == 0)
                for pidx in zero_idxs:
                    ptag, p_arr = perms[int(pidx)]
                    untrans_ct = ct_idx[p_arr]
                    bfs_res = bipartite_bfs_check(p1, p2, CRIB_POS, W[int(pidx)])
                    assert bfs_res["conflicts"] == 0
                    n_forced, f_ioc, nc_ioc, rec_pt = evaluate_forced_plaintext(
                        untrans_ct, alph, mode, p1, p2, bfs_res, crib_set
                    )
                    a2_order1_zero.append({
                        "order": "DualSub->Trans",
                        "p1": p1,
                        "p2": p2,
                        "perm": ptag,
                        "alphabet": aname,
                        "mode": mode,
                        "n_cycles": n_cyc,
                        "nullity": bfs_res["nullity"],
                        "n_forced": n_forced,
                        "forced_ioc": f_ioc,
                        "noncrib_ioc": nc_ioc,
                    })

    # Order 2: PT -> ColTrans -> DualSub -> CT (crib PT[i] moves to pos j = perm[i] in CT)
    # Fast NumPy/Python BFS per (p1, p2, perm): 25 * 1744 = 43,600 graphs, evaluated across 2 alph * 2 independent modes (Vig/Var identical, Beau separate)
    a2_order2_configs = 0
    a2_order2_zero: list[dict] = []
    a2_order2_min_conf = 999

    # Precompute target weights for all 1744 perms x 2 alph x 3 modes
    # When PT[i] is at CT position j = perm[i], edge is (j % p1, j % p2) with weight rec_key(CT[j], PT[i])
    perm_crib_pos = perm_mat[:, CRIB_POS]  # (1744, 24)
    w_order2: dict[tuple[str, str], np.ndarray] = {}
    for aname, _, _ in alphabets:
        ct_idx = ct_arrays[aname]
        pt_crib = pt_crib_arrays[aname]
        ct_at_moved = ct_idx[perm_crib_pos]  # (1744, 24)
        for mode in MODES:
            w_order2[(aname, mode)] = rec_key_arr(ct_at_moved, pt_crib[None, :], mode)

    # Note: for Order 2, we only need to test unique permutations to save time, then report exact count
    # Actually let's check all 1,744 perms for exactness, using fast spanning-tree consistency check per (p1, p2, perm)
    for p1, p2 in coprime_pairs:
        eff_keys = 26 ** (p1 + p2 - 1)
        a2_order2_configs += n_perms * 6
        a2_analytic_keys_sum += eff_keys * n_perms * 6
        u_all = perm_crib_pos % p1
        v_all = p1 + (perm_crib_pos % p2)
        n_verts = p1 + p2
        for pidx in range(n_perms):
            u_row = u_all[pidx]
            v_row = v_all[pidx]
            # Build spanning forest ONCE for this (p1, p2, perm) using Union-Find + adjacency
            parent = list(range(n_verts))
            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            tree_adj: list[list[tuple[int, int]]] = [[] for _ in range(n_verts)]
            non_tree: list[int] = []
            for e in range(24):
                u = int(u_row[e])
                v = int(v_row[e])
                ru, rv = _find(u), _find(v)
                if ru != rv:
                    parent[ru] = rv
                    tree_adj[u].append((v, e))
                    tree_adj[v].append((u, e))
                else:
                    non_tree.append(e)
            if not non_tree:
                # Trivially 0 conflicts (forest)
                continue
            # BFS order on tree_adj once
            order_edges: list[tuple[int, int, int]] = []
            vis = [False] * n_verts
            for s in range(n_verts):
                if vis[s] or not tree_adj[s]:
                    continue
                vis[s] = True
                stack = [s]
                while stack:
                    cur = stack.pop()
                    for nxt, e in tree_adj[cur]:
                        if not vis[nxt]:
                            vis[nxt] = True
                            order_edges.append((cur, nxt, e))
                            stack.append(nxt)
            # Now evaluate all 6 (alphabet, mode) weight vectors using the SAME BFS order!
            for aname, alph, _ in alphabets:
                for mode in MODES:
                    w_row = w_order2[(aname, mode)][pidx]
                    pot = [0] * n_verts
                    for cur, nxt, e in order_edges:
                        pot[nxt] = (int(w_row[e]) - pot[cur]) % 26
                    conf = 0
                    for e in non_tree:
                        if (pot[int(u_row[e])] + pot[int(v_row[e])]) % 26 != int(w_row[e]):
                            conf += 1
                    if conf < a2_order2_min_conf:
                        a2_order2_min_conf = conf
                    if conf == 0:
                        ptag, p_arr = perms[pidx]
                        bfs_res = bipartite_bfs_check(p1, p2, perm_crib_pos[pidx], w_row)
                        assert bfs_res["conflicts"] == 0
                        n_forced, f_ioc, nc_ioc, _ = evaluate_forced_plaintext(
                            ct_arrays[aname],
                            alph,
                            mode,
                            p1,
                            p2,
                            bfs_res,
                            set(int(x) for x in perm_crib_pos[pidx]),
                        )
                        a2_order2_zero.append({
                            "order": "Trans->DualSub",
                            "p1": p1,
                            "p2": p2,
                            "perm": ptag,
                            "alphabet": aname,
                            "mode": mode,
                            "n_cycles": len(non_tree),
                            "nullity": bfs_res["nullity"],
                            "n_forced": n_forced,
                            "forced_ioc": f_ioc,
                            "noncrib_ioc": nc_ioc,
                        })

    dt = time.perf_counter() - t0
    print(
        f"  A2 (25 coprime pairs p1+p2<=16 x {n_perms} columnar perms x 2 orders): "
        f"{a2_order1_configs + a2_order2_configs:,} configs in {dt:.2f}s"
    )
    print(
        f"     Order 1 (DualSub->Trans): {a2_order1_configs:,} configs, "
        f"min_conflicts={a2_order1_min_conf}, 0-conflict hits={len(a2_order1_zero)}"
    )
    print(
        f"     Order 2 (Trans->DualSub): {a2_order2_configs:,} configs, "
        f"min_conflicts={a2_order2_min_conf}, 0-conflict hits={len(a2_order2_zero)}"
    )
    all_a2_zero = a2_order1_zero + a2_order2_zero
    if all_a2_zero:
        for item in sorted(all_a2_zero, key=lambda x: (-x["n_forced"], -x["noncrib_ioc"]))[:5]:
            print(
                f"     A2 0-conf [{item['order']}] ({item['p1']},{item['p2']}) {item['perm']} "
                f"{item['alphabet']}/{item['mode']}: cycles={item['n_cycles']} "
                f"forced={item['n_forced']}/97 f_ioc={item['forced_ioc']:.4f} nc_ioc={item['noncrib_ioc']:.4f}"
            )

    return {
        "a1_configs": a1_configs,
        "a1_analytic_keys_sum": a1_analytic_keys_sum,
        "a1_zero_conflicts": a1_zero_conflicts,
        "a1_nontrivial_zero": a1_nontrivial_zero,
        "a1_best_forced_ioc": a1_best_forced_ioc,
        "a1_best_noncrib_ioc": a1_best_noncrib_ioc,
        "a1_best_noncrib_ioc_n20": a1_best_noncrib_ioc_n20,
        "a2_configs": a2_order1_configs + a2_order2_configs,
        "a2_analytic_keys_sum": a2_analytic_keys_sum,
        "a2_order1_zero": a2_order1_zero,
        "a2_order2_zero": a2_order2_zero,
        "a2_order1_min_conf": a2_order1_min_conf,
        "a2_order2_min_conf": a2_order2_min_conf,
        "elapsed": dt,
    }


# ---------------------------------------------------------------------------
# Part B Runner: Non-Commutative STD <-> KRYPTOS Dual-Keyword Sweep
# ---------------------------------------------------------------------------
def build_kw_crib_matrix(words: list[str], idx_map: dict[str, int]) -> np.ndarray:
    """Build (len(words), 24) uint8 matrix of keyword letters at CRIB_POS."""
    mat = np.empty((len(words), len(CRIB_POS)), dtype=np.uint8)
    for row_i, w in enumerate(words):
        L = len(w)
        vals = [idx_map[ch] for ch in w]
        for col_j, pos in enumerate(CRIB_POS):
            mat[row_i, col_j] = vals[int(pos) % L]
    return mat


def load_dictionary_structures() -> tuple[list[str], np.ndarray, np.ndarray, dict[int, dict[str, list[str]]]]:
    """Load 169,426 dictionary words and build fast NumPy crib matrices + O(1) lookup tables."""
    words = [line.strip().upper() for line in DICT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_words = len(words)

    # Vectorized construction of (n_words, 24) crib matrices for STD and KRYPTOS
    # Group by word length L in 4..16 for ultra-fast numpy construction!
    std_mat = np.empty((n_words, 24), dtype=np.uint8)
    kry_mat = np.empty((n_words, 24), dtype=np.uint8)
    by_len_indices: dict[int, list[int]] = {}
    for i, w in enumerate(words):
        by_len_indices.setdefault(len(w), []).append(i)

    # Lookup table from ASCII ord(ch)-65 to KRYPTOS index
    ascii_to_kry = np.array([KRY_IDX[chr(65 + i)] for i in range(26)], dtype=np.uint8)

    # Also build O(1) hash lookup by length:
    # For L != 14, key is the exact word; for L == 14 (residue 6 uncovered by cribs), key is w[:6] + w[7:]
    hash_by_len: dict[int, dict[str, list[str]]] = {}
    for L, idxs in by_len_indices.items():
        # Convert all words of length L to (count, L) uint8 array in one shot via bytes
        joined = "".join(words[i] for i in idxs).encode("ascii")
        arr = np.frombuffer(joined, dtype=np.uint8).reshape(len(idxs), L) - 65
        mod_pos = CRIB_POS % L
        idx_arr = np.array(idxs, dtype=np.int32)
        std_sub = arr[:, mod_pos]
        std_mat[idx_arr] = std_sub
        kry_mat[idx_arr] = ascii_to_kry[std_sub]

        tbl: dict[str, list[str]] = {}
        if L == 14:
            for i in idxs:
                w = words[i]
                k = w[:6] + w[7:]
                tbl.setdefault(k, []).append(w)
        else:
            for i in idxs:
                w = words[i]
                tbl[w] = [w]
        hash_by_len[L] = tbl

    return words, std_mat, kry_mat, hash_by_len


def o1_dict_lookup(req_k: np.ndarray, alphabet: str, hash_by_len: dict[int, dict[str, list[str]]]) -> list[str]:
    """Check in O(1) per length L=4..16 if req_k (24 ints in 0..25) matches any dictionary word."""
    hits: list[str] = []
    for L, tbl in hash_by_len.items():
        slots = [-1] * L
        ok = True
        for pos, kv in zip(CRIB_POS, req_k):
            r = int(pos) % L
            v = int(kv)
            if slots[r] == -1:
                slots[r] = v
            elif slots[r] != v:
                ok = False
                break
        if not ok:
            continue
        if L == 14:
            key_str = "".join(alphabet[slots[r]] for r in range(14) if r != 6)
        else:
            key_str = "".join(alphabet[slots[r]] for r in range(L))
        if key_str in tbl:
            hits.extend(tbl[key_str])
    return hits


def run_part_b() -> dict:
    t0 = time.perf_counter()
    print("\n=== Part B: Non-Commutative STD <-> KRYPTOS Dual-Keyword Sweep ===")

    pt_std = np.array([STD_IDX[c] for c in CRIB_PT_STR], dtype=np.int16)
    pt_kry = np.array([KRY_IDX[c] for c in CRIB_PT_STR], dtype=np.int16)
    ct_std = np.array([STD_IDX[K4_CIPHERTEXT[int(i)]] for i in CRIB_POS], dtype=np.int16)
    ct_kry = np.array([KRY_IDX[K4_CIPHERTEXT[int(i)]] for i in CRIB_POS], dtype=np.int16)

    kw150_std = build_kw_crib_matrix(KEYWORDS_150, STD_IDX)  # (150, 24)
    kw150_kry = build_kw_crib_matrix(KEYWORDS_150, KRY_IDX)  # (150, 24)

    # --- B1: 150 x 150 Kryptos/Berlin/CIA Keyword Pairs ---
    b1_configs = 0
    b1_crib_best = 0
    b1_best_ioc = 0.0
    b1_top: list[tuple[int, float, str, str, str, str, str]] = []

    directions = [
        ("STD->KRYPTOS", STD_ALPHABET, KRYPTOS_ALPHABET, pt_std, ct_kry, kw150_std, kw150_kry, STD_TO_KRY, KRY_TO_STD),
        ("KRYPTOS->STD", KRYPTOS_ALPHABET, STD_ALPHABET, pt_kry, ct_std, kw150_kry, kw150_std, KRY_TO_STD, STD_TO_KRY),
    ]

    for dname, a1, a2, pt1, ct2, kw1_mat, kw2_mat, lut12, _ in directions:
        for m1 in MODES:
            # Encrypt PT1 through Layer 1 for all 150 K1s -> (150, 24)
            mid1 = enc_arr(pt1[None, :], kw1_mat.astype(np.int16), m1)
            mid2 = lut12[mid1]
            for m2 in MODES:
                req_k2 = rec_key_arr(ct2[None, :], mid2, m2).astype(np.uint8)  # (150, 24)
                # Compare all 150 req_k2 against all 150 kw2_mat -> (150, 150)
                matches = np.count_nonzero(req_k2[:, None, :] == kw2_mat[None, :, :], axis=2)
                b1_configs += matches.size
                mx = int(matches.max())
                if mx > b1_crib_best:
                    b1_crib_best = mx
                # Collect top candidates with matches >= 7
                hi_i, hi_j = np.where(matches >= 7)
                for ii, jj in zip(hi_i, hi_j):
                    sc = int(matches[ii, jj])
                    k1 = KEYWORDS_150[int(ii)]
                    k2 = KEYWORDS_150[int(jj)]
                    pt_cand = decrypt_dual_layer(K4_CIPHERTEXT, k1, a1, m1, k2, a2, m2)
                    ioc_val = index_of_coincidence(pt_cand)
                    if ioc_val > b1_best_ioc:
                        b1_best_ioc = ioc_val
                    b1_top.append((sc, ioc_val, dname, m1, m2, k1, k2))

    b1_top.sort(key=lambda x: (-x[0], -x[1]))
    t_b1 = time.perf_counter() - t0
    print(
        f"  B1 (150x150 keyword pairs x 2 dirs x 9 modes): {b1_configs:,} configs in {t_b1:.3f}s | "
        f"crib_best={b1_crib_best}/24, best_ioc(hits>=7)={b1_best_ioc:.4f}"
    )
    for sc, ioc_val, dname, m1, m2, k1, k2 in b1_top[:5]:
        print(f"     B1 top: {sc}/24 IoC={ioc_val:.4f} {dname} ({m1}->{m2}) K1={k1} K2={k2}")

    # --- B2: Top 30 Kryptos Keywords x ALL 169,426 Dictionary Words (Both Layer Orders) ---
    t_b2_start = time.perf_counter()
    words, dict_std, dict_kry, hash_by_len = load_dictionary_structures()
    n_dict = len(words)
    t_load = time.perf_counter() - t_b2_start
    print(f"  Loaded {n_dict:,} dictionary words + crib matrices in {t_load:.2f}s")

    top30_std = kw150_std[:30].astype(np.int16)
    top30_kry = kw150_kry[:30].astype(np.int16)

    b2_configs = 0
    b2_exact_hits: list[tuple[str, str, str, str, str, str]] = []
    b2_crib_best = 0
    b2_best_ioc = 0.0
    b2_top: list[tuple[int, float, str, str, str, str, str]] = []

    b2_dirs = [
        ("STD->KRYPTOS", STD_ALPHABET, KRYPTOS_ALPHABET, pt_std, ct_kry, top30_std, top30_kry, dict_std, dict_kry, STD_TO_KRY, KRY_TO_STD),
        ("KRYPTOS->STD", KRYPTOS_ALPHABET, STD_ALPHABET, pt_kry, ct_std, top30_kry, top30_std, dict_kry, dict_std, KRY_TO_STD, STD_TO_KRY),
    ]

    for dname, a1, a2, pt1, ct2, t30_1, t30_2, dmat_1, dmat_2, lut12, lut21 in b2_dirs:
        # Order A: Layer 1 = Top30 Kryptos, Layer 2 = 169,426 Dictionary
        for m1 in MODES:
            mid1 = enc_arr(pt1[None, :], t30_1, m1)  # (30, 24)
            mid2 = lut12[mid1]
            for m2 in MODES:
                req_k2_batch = rec_key_arr(ct2[None, :], mid2, m2).astype(np.uint8)  # (30, 24)
                for k_idx in range(30):
                    req_k2 = req_k2_batch[k_idx]
                    # 1. Exact O(1) hash lookup for 24/24
                    exact = o1_dict_lookup(req_k2, a2, hash_by_len)
                    for w in exact:
                        b2_exact_hits.append(("Kryptos->Dict", dname, m1, m2, TOP30_KEYWORDS[k_idx], w))
                    # 2. Vectorized full exact crib score across all 169,426 words
                    scores = np.count_nonzero(dmat_2 == req_k2, axis=1)
                    b2_configs += n_dict
                    mx = int(scores.max())
                    if mx > b2_crib_best:
                        b2_crib_best = mx
                    if mx >= 10:
                        for wi in np.flatnonzero(scores >= max(10, mx)):
                            sc = int(scores[wi])
                            k1 = TOP30_KEYWORDS[k_idx]
                            k2 = words[int(wi)]
                            pt_cand = decrypt_dual_layer(K4_CIPHERTEXT, k1, a1, m1, k2, a2, m2)
                            ioc_val = index_of_coincidence(pt_cand)
                            if ioc_val > b2_best_ioc:
                                b2_best_ioc = ioc_val
                            b2_top.append((sc, ioc_val, f"{dname}[K->D]", m1, m2, k1, k2))

        # Order B: Layer 1 = 169,426 Dictionary, Layer 2 = Top30 Kryptos
        for m2 in MODES:
            # Peel Layer 2 backward from CT2 for all 30 K2s -> MID2 -> MID1
            mid2 = dec_arr(ct2[None, :], t30_2, m2)  # (30, 24)
            mid1 = lut21[mid2]
            for m1 in MODES:
                req_k1_batch = rec_key_arr(mid1, pt1[None, :], m1).astype(np.uint8)  # (30, 24)
                for k_idx in range(30):
                    req_k1 = req_k1_batch[k_idx]
                    # 1. Exact O(1) hash lookup for 24/24
                    exact = o1_dict_lookup(req_k1, a1, hash_by_len)
                    for w in exact:
                        b2_exact_hits.append(("Dict->Kryptos", dname, m1, m2, w, TOP30_KEYWORDS[k_idx]))
                    # 2. Vectorized full exact crib score across all 169,426 words
                    scores = np.count_nonzero(dmat_1 == req_k1, axis=1)
                    b2_configs += n_dict
                    mx = int(scores.max())
                    if mx > b2_crib_best:
                        b2_crib_best = mx
                    if mx >= 10:
                        for wi in np.flatnonzero(scores >= max(10, mx)):
                            sc = int(scores[wi])
                            k1 = words[int(wi)]
                            k2 = TOP30_KEYWORDS[k_idx]
                            pt_cand = decrypt_dual_layer(K4_CIPHERTEXT, k1, a1, m1, k2, a2, m2)
                            ioc_val = index_of_coincidence(pt_cand)
                            if ioc_val > b2_best_ioc:
                                b2_best_ioc = ioc_val
                            b2_top.append((sc, ioc_val, f"{dname}[D->K]", m1, m2, k1, k2))

    b2_top.sort(key=lambda x: (-x[0], -x[1]))
    t_b2 = time.perf_counter() - t_b2_start
    print(
        f"  B2 (Top30 x {n_dict:,} dict x 2 layer orders x 2 dirs x 9 modes): "
        f"{b2_configs:,} configs in {t_b2:.2f}s"
    )
    print(
        f"     exact 24/24 hits = {len(b2_exact_hits)} | "
        f"crib_best = {b2_crib_best}/24 | best_ioc(hits>=10) = {b2_best_ioc:.4f}"
    )
    for sc, ioc_val, tag, m1, m2, k1, k2 in b2_top[:8]:
        print(f"     B2 top: {sc}/24 IoC={ioc_val:.4f} {tag} ({m1}->{m2}) K1={k1} K2={k2}")

    return {
        "b1_configs": b1_configs,
        "b1_crib_best": b1_crib_best,
        "b1_best_ioc": b1_best_ioc,
        "b1_top": b1_top[:10],
        "b2_configs": b2_configs,
        "b2_exact_hits": b2_exact_hits,
        "b2_crib_best": b2_crib_best,
        "b2_best_ioc": b2_best_ioc,
        "b2_top": b2_top[:10],
        "elapsed": time.perf_counter() - t0,
    }


def main() -> None:
    t_total = time.perf_counter()
    run_self_tests()
    res_a = run_part_a()
    res_b = run_part_b()
    total_time = time.perf_counter() - t_total

    total_explicit = (
        res_a["a1_configs"]
        + res_a["a2_configs"]
        + res_b["b1_configs"]
        + res_b["b2_configs"]
    )
    total_analytic = res_a["a1_analytic_keys_sum"] + res_a["a2_analytic_keys_sum"]
    crib_best = max(res_b["b1_crib_best"], res_b["b2_crib_best"])
    best_ioc = max(
        res_a["a1_best_noncrib_ioc_n20"],
        res_b["b1_best_ioc"],
        res_b["b2_best_ioc"],
    )

    print("\n=== H101 Summary ===")
    print(f"Total runtime:           {total_time:.2f}s")
    print(f"Explicit configs tested: {total_explicit:,}")
    print(f"Analytic keyspace (A):   {total_analytic:.3e} keys")
    print(f"Part A1 0-conf (cyc>0):  {len(res_a['a1_nontrivial_zero'])}")
    print(f"Part A2 0-conf (O1+O2):  {len(res_a['a2_order1_zero']) + len(res_a['a2_order2_zero'])}")
    print(f"Part B exact 24/24 hits: {len(res_b['b2_exact_hits'])}")
    print(f"Part B crib_best:        {crib_best}/24")
    print(f"Best non-crib/cand IoC:  {best_ioc:.4f}")


if __name__ == "__main__":
    main()
