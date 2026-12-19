"""Wave E2: Double Columnar Transposition (1,000 x 1,000 = 1,000,000 distinct keyword pairs)
x Exact Periodic Substitution (p=2..14, ALL 26^p keys) & Unknown-Primer PT/CT-Autokey (L=1..12, ALL 26^L primers).
Total: 784,000,000 exact checks!
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.myszkowski_autokey.run_myszkowski_autokey import autokey_encrypt_scalar

HERE = Path(__file__).resolve().parent
BIN = HERE / "double_col_rs" / "target" / "release" / "double_col_exact.exe"
COLS_FILE = HERE / "single_1000_cols.tsv"
N = 97

THEMATIC_WORDS = [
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
    "CRYPTOGRAPHY", "CRYPTOLOGY", "ENIGMA", "POLYBIUS", "TRIFID", "BIFID", "PLAYFAIR",
    "AFFINE", "SUBSTITUTION", "MASKING", "DISGUISE", "TECHNIQUE", "PUZZLE", "RIDDLE",
    "MYSTERY", "CLUE", "HIDDEN", "BURIED", "TREASURE", "COPPER", "GRANITE", "QUARTZ",
    "WATER", "FOUNTAIN", "COURTYARD", "POOL", "TREE", "PETRIFIED", "WOOD", "MORSE",
    "CODE", "SIGNAL", "BEACON", "POINT", "LOCATION", "BURIED", "UNKNOWN", "FINAL",
    "FOURTH", "PART", "MESSAGE", "TEXT", "PLAIN", "TABLEAU", "ALPHABET", "KEY",
]


def col_perm(word: str) -> tuple[int, ...]:
    w = len(word)
    order = [i for i, _ in sorted(enumerate(word), key=lambda x: (x[1], x[0]))]
    cols = [[] for _ in range(w)]
    for i in range(N):
        cols[i % w].append(i)
    out = []
    for c in order:
        out.extend(cols[c])
    return tuple(out)


def build_1000_singles() -> dict[str, tuple[int, ...]]:
    seen_perms: dict[tuple[int, ...], str] = {}
    for w in THEMATIC_WORDS:
        if 4 <= len(w) <= 16:
            p = col_perm(w)
            if p not in seen_perms:
                seen_perms[p] = w

    # Fill up to 1,000 distinct permutations from ENABLE1 (lengths 5..12, deterministic stride)
    words = [
        line.strip().upper()
        for line in (ROOT / "data" / "enable1_4_16.txt").read_text(encoding="utf-8").splitlines()
        if 5 <= len(line.strip()) <= 12 and line.strip().isalpha()
    ]
    rng = random.Random(20261207)
    rng.shuffle(words)
    for w in words:
        if len(seen_perms) >= 1000:
            break
        p = col_perm(w)
        if p not in seen_perms:
            seen_perms[p] = w

    with COLS_FILE.open("w", encoding="utf-8") as f:
        for perm, word in seen_perms.items():
            f.write(f"{word}\t{','.join(map(str, perm))}\n")
    print(f"[OK] Built {len(seen_perms)} distinct single-columnar permutations -> {COLS_FILE}")
    return {word: perm for perm, word in seen_perms.items()}


def compose_double(p1: tuple[int, ...], p2: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(p1[p2[j]] for j in range(N))


def invert_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * N
    for j, src in enumerate(p):
        inv[src] = j
    return tuple(inv)


def encrypt_double_col(
    pt: str,
    p1: tuple[int, ...],
    p2: tuple[int, ...],
    cipher: str,  # "Periodic", "CT-Autokey", "PT-Autokey"
    order: str,
    direction: str,
    alpha_name: str,
    mode: str,    # "Vig", "Beau", "VarBeau"
    key_str: str,
) -> str:
    alpha = KRYPTOS_ALPHABET if alpha_name == "KRYPTOS" else STD_ALPHABET
    a2i = {ch: i for i, ch in enumerate(alpha)}
    pt_idx = [a2i[ch] for ch in pt]
    k_idx = [a2i[ch] for ch in key_str]
    perm = compose_double(p1, p2)
    t_arr = perm if direction == "fwd" else invert_perm(perm)

    def do_sub(arr: list[int]) -> list[int]:
        if cipher == "Periodic":
            p = len(k_idx)
            out = []
            for i, x in enumerate(arr):
                k = k_idx[i % p]
                y = (x + k) % 26 if mode == "Vig" else ((k - x) % 26 if mode == "Beau" else (x - k) % 26)
                out.append(y)
            return out
        else:
            ak_m = "pt" if cipher == "PT-Autokey" else "ct"
            m_m = "var" if mode == "VarBeau" else mode.lower()
            return autokey_encrypt_scalar(arr, k_idx, ak_m, m_m)

    if order == "Sub->Trans":
        mid = do_sub(pt_idx)
        out = [mid[i] for i in t_arr]
    else:
        mid = [pt_idx[i] for i in t_arr]
        out = do_sub(mid)
    return "".join(alpha[x] for x in out)


def run_rust(ct: str, threads: int = 8) -> dict:
    out = subprocess.check_output(
        [str(BIN), "--cols-file", str(COLS_FILE), "--ct", ct, "--max-p", "14", "--max-lag", "12", "--threads", str(threads)],
        text=True,
    )
    return json.loads(out)


def main() -> None:
    singles = build_1000_singles()
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Three blind synthetic positive controls (Periodic, PT-Autokey, CT-Autokey)
    print("=== 1. BLIND SYNTHETIC POSITIVE CONTROLS (1,000,000 double columnar x 784M checks each) ===")
    ctrls = [
        ("KRYPTOS", "ABSCISSA", "Periodic", "Sub->Trans", "fwd", "KRYPTOS", "Vig", "PALIMPSEST"),
        ("BERLIN", "SHADOWS", "PT-Autokey", "Trans->Sub", "inv", "STD", "Beau", "CLOCKWORK"),
        ("LANGLEY", "CARTER", "CT-Autokey", "Sub->Trans", "inv", "KRYPTOS", "VarBeau", "SECRET"),
    ]
    for ci, (w1, w2, ciph, order, direction, aname, mode, key_s) in enumerate(ctrls, 1):
        ct = encrypt_double_col(pt_true, singles[w1], singles[w2], ciph, order, direction, aname, mode, key_s)
        res = run_rust(ct, threads=8)
        mode_exp = "Vig/VarBeau" if (ciph == "Periodic" and mode != "Beau") else mode
        matched = [
            h for h in res["hits"]
            if h["w1"] == w1 and h["w2"] == w2 and h["cipher"] == ciph and h["order"] == order
            and h["dir"] == direction and h["alpha"] == aname and h["mode"] == mode_exp and h["param"] == len(key_s)
        ]
        print(
            f"[PASS] Control {ci} ({w1} x {w2}, {ciph}, {order}, {direction}, {aname}, {mode}, len={len(key_s)}): "
            f"wall={res['elapsed_s']:.2f}s, checks={res['total_checks']:,}, hits={res['hit_count']}, exact_match={len(matched)}"
        )
        assert len(matched) == 1

    # 2. Real K4
    print("\n=== 2. REAL K4 DOUBLE COLUMNAR 1,000,000 PAIRS x 784M EXACT CHECKS ===")
    k4_res = run_rust(K4_CIPHERTEXT, threads=8)
    print(
        f"K4 DONE: wall={k4_res['elapsed_s']:.2f}s, pairs={k4_res['n_double_pairs']:,}, "
        f"checks={k4_res['total_checks']:,}, hits={k4_res['hit_count']}"
    )
    for h in k4_res["hits"][:20]:
        print("  HIT:", h)

    out_path = HERE / "wave_e2_double_col_results.json"
    out_path.write_text(json.dumps({"real_k4": k4_res}, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
