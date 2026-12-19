"""Exact Verification of Physical Sculpture Tableau Right-Edge Boundary Overrun Ciphers
(30-column body / 31-column Row 'N' Extra 'L'):
  - Part A: Exact arbitrary-key solver over ALL 26^p periodic keys and ALL initial states (s0, d0)
            across 3 row-width profiles (phys_30_31N, phys_31_32N, uniform_30) x 4 alphabet pairs
            (STD/KRY homogeneous & heterogeneous) x 3 cipher modes x 12 boundary rules, including
            BC-only (63..73) -> ENE (21..33) blind holdout prediction (p = 1..3).
  - Part B: 85 sculpture/thematic keywords x all boundary machines x 20,860 transposition bank
            in both Trans->Sub (all 85 keywords x 432 machines) and Sub->Trans (16 primary sculpture
            keywords x 144 phys_30_31N machines).

Reads inputs from `k4/data.py`, builds Rust binary in OS temp directory (leaving zero binary artifacts),
verifies 10 blind planted positive controls with independent Python 97-char re-encryption and 10
composition-preserving K4 shuffles, and writes `results.json`.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOLVER_DIR = HERE / "solver_rs"
TRANS_BANK_TSV = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"

sys.path.insert(0, str(ROOT))
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs  # noqa: E402
from k4.stats import index_of_coincidence  # noqa: E402

THREADS = 4
NODE_CAP = 50_000_000
SEED_PLANTED = 2026120851
SEED_SHUFFLE = 2026120852

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

# First 16 are primary sculpture/marker keywords (tested in BOTH Sub->Trans and Trans->Sub across 20,860 bank)
KEYWORDS_85: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "WELTZEITUHR", "SHADOW", "YAR", "HILL", "XKL",
    "CHB", "XKLE", "CHBR", "SANBORN", "SCHEIDT", "LAYERTWO",
    # Remaining 69 thematic keywords
    "IDBYROWS", "ENDYAHR", "IQLUSION", "ILLUSION", "UNDERGRUUND",
    "UNDERGROUND", "DESPARATLY", "DIGETAL", "VIRTUALLY", "INVISIBLE",
    "LUCID", "MEMORY", "LANGLEY", "CIA", "WEBSTER",
    "ALEXANDERPLATZ", "BERLIN", "CLOCK", "COMPASS", "LODESTONE",
    "MAGNETIC", "NORTHEAST", "NORTHWEST", "SOUTHEAST", "SOUTHWEST",
    "CARTER", "TUTANKHAMUN", "PHARAOH", "TOMB", "EGYPT",
    "CAIRO", "LUXOR", "CARNARVON", "WONDERFUL", "THINGS",
    "CANDLE", "FLAME", "CHAMBER", "PASSAGE", "DOORWAY",
    "MIST", "SLOWLY", "TREMBLING", "HANDS", "BREACH",
    "DARKNESS", "TABLEAU", "COPPER", "SCULPTURE", "ANTIPODES",
    "MEDUSA", "ENIGMA", "VIGENERE", "QUAGMIRE", "BEAUFORT",
    "MATRIX", "COORDINATES", "LATITUDE", "LONGITUDE", "POTOMAC",
    "VIRGINIA", "MORSE", "EQUAL", "VERNIER", "NORTH",
    "EAST", "SOUTH", "WEST", "SECRET",
]
assert len(KEYWORDS_85) == 85


# ============================================================================
# Independent Pure-Python Reference Implementations
# ============================================================================

def py_row_widths(profile: int) -> list[int]:
    if profile == 0:
        w = [30] * 26
        w[13] = 31  # 'N' row extra 'L'
        return w
    if profile == 1:
        w = [31] * 26
        w[13] = 32
        return w
    return [30] * 26


def py_step_state(
    rule: str,
    s: int,
    d: int,
    kv: int,
    pr: int,
    cr: int,
    p_per: int,
    widths: list[int],
) -> tuple[int, int]:
    w_row = widths[kv]
    eff = (kv + d) % 26
    tot = pr + eff
    if rule == "sum_double":
        return ((s + 2) % p_per if tot >= w_row else (s + 1) % p_per, 0)
    if rule == "sum_hold":
        return (s if tot >= w_row else (s + 1) % p_per, 0)
    if rule == "sum_reset":
        return (0 if tot >= w_row else (s + 1) % p_per, 0)
    if rule == "sum_carry_plus1":
        return ((s + 1) % p_per, (d + 1) % 26 if tot >= w_row else d)
    if rule == "sum_carry_minus1":
        return ((s + 1) % p_per, (d - 1) % 26 if tot >= w_row else d)
    if rule == "zone_double":
        return ((s + 2) % p_per if 26 <= tot < w_row else (s + 1) % p_per, 0)
    if rule == "zone_hold":
        return (s if 26 <= tot < w_row else (s + 1) % p_per, 0)
    if rule == "zone_reset":
        return (0 if 26 <= tot < w_row else (s + 1) % p_per, 0)
    if rule == "zone_carry_plus1":
        return ((s + 1) % p_per, (d + 1) % 26 if 26 <= tot < w_row else d)
    if rule == "zone_carry_minus1":
        return ((s + 1) % p_per, (d - 1) % 26 if 26 <= tot < w_row else d)
    if rule == "wrap_cursor_pt":
        nxt = d + pr + 1
        return (((s + 1) % p_per, nxt - w_row) if nxt >= w_row else (s, nxt))
    if rule == "wrap_cursor_ct":
        nxt = d + cr + 1
        return (((s + 1) % p_per, nxt - w_row) if nxt >= w_row else (s, nxt))
    raise ValueError(rule)


def py_encrypt_boundary(
    pt: str,
    key: list[int],
    s0: int,
    d0: int,
    profile: int,
    alpha_pair: int,
    mode: int,
    rule: str,
) -> str:
    pairs = [
        (STD_ALPHABET, STD_ALPHABET),
        (KRYPTOS_ALPHABET, KRYPTOS_ALPHABET),
        (STD_ALPHABET, KRYPTOS_ALPHABET),
        (KRYPTOS_ALPHABET, STD_ALPHABET),
    ]
    p_alph, c_alph = pairs[alpha_pair]
    p_map = {ch: i for i, ch in enumerate(p_alph)}
    widths = py_row_widths(profile)
    p_per = len(key)
    s, d = s0, d0
    out = []
    for ch in pt:
        kv = key[s]
        eff = (kv + d) % 26
        pr = p_map[ch]
        if mode == 0:
            cr = (pr + eff) % 26
        elif mode == 1:
            cr = (eff - pr) % 26
        else:
            cr = (pr - eff) % 26
        out.append(c_alph[cr])
        s, d = py_step_state(rule, s, d, kv, pr, cr, p_per, widths)
    return "".join(out)


def py_decrypt_boundary(
    ct: str,
    key: list[int],
    s0: int,
    d0: int,
    profile: int,
    alpha_pair: int,
    mode: int,
    rule: str,
) -> str:
    pairs = [
        (STD_ALPHABET, STD_ALPHABET),
        (KRYPTOS_ALPHABET, KRYPTOS_ALPHABET),
        (STD_ALPHABET, KRYPTOS_ALPHABET),
        (KRYPTOS_ALPHABET, STD_ALPHABET),
    ]
    p_alph, c_alph = pairs[alpha_pair]
    c_map = {ch: i for i, ch in enumerate(c_alph)}
    widths = py_row_widths(profile)
    p_per = len(key)
    s, d = s0, d0
    out = []
    for ch in ct:
        kv = key[s]
        eff = (kv + d) % 26
        cr = c_map[ch]
        if mode == 0:
            pr = (cr - eff) % 26
        elif mode == 1:
            pr = (eff - cr) % 26
        else:
            pr = (cr + eff) % 26
        out.append(p_alph[pr])
        s, d = py_step_state(rule, s, d, kv, pr, cr, p_per, widths)
    return "".join(out)


def random_pt_with_cribs(rng: random.Random) -> str:
    arr = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for pos, ch in CRIB_CHARS.items():
        arr[pos] = ch
    return "".join(arr)


def main() -> None:
    t0 = time.perf_counter()
    bank_names: list[str] = []
    bank_perms: list[tuple[int, ...]] = []
    for line in TRANS_BANK_TSV.read_text(encoding="utf-8").splitlines():
        nm, p_str = line.split("\t")
        bank_names.append(nm)
        bank_perms.append(tuple(int(x) for x in p_str.split(",")))
    assert len(bank_perms) == 20860
    perms_arr = np.array(bank_perms, dtype=np.uint8)

    rng = random.Random(SEED_PLANTED)

    # ------------------------------------------------------------------------
    # Build 10 Blind Planted Positives (6 Part A arbitrary-key + 4 Part B trans)
    # Specifically force 'N' (13) inside planted keys so the Extra-L 31-width fires!
    # ------------------------------------------------------------------------
    planted_a = []
    for idx, (prof, ap, mode, rule, p_per, s0, d0) in enumerate([
        (0, 1, 0, "sum_double", 7, 2, 0),       # phys_30_31N KRY Vig sum_double p=7
        (0, 2, 1, "sum_carry_plus1", 9, 4, 11), # phys_30_31N STD->KRY Beau carry p=9
        (0, 0, 0, "wrap_cursor_pt", 5, 1, 8),   # phys_30_31N wrap_cursor_pt p=5
        (1, 3, 2, "zone_hold", 6, 0, 0),        # phys_31_32N KRY->STD Var zone_hold p=6
        (0, 1, 0, "sum_carry_minus1", 3, 1, 5), # p=3 -> tests BC->ENE holdout too!
        (0, 2, 1, "wrap_cursor_ct", 3, 0, 4),   # p=3 -> tests BC->ENE holdout too!
    ]):
        key = [rng.randrange(26) for _ in range(p_per)]
        key[0] = 13  # include Row 'N' (13) explicitly!
        pt = random_pt_with_cribs(rng)
        ct = py_encrypt_boundary(pt, key, s0, d0, prof, ap, mode, rule)
        assert py_decrypt_boundary(ct, key, s0, d0, prof, ap, mode, rule) == pt
        planted_a.append({
            "label": f"pos_a_{idx+1}", "profile": prof, "alpha_pair": ap, "mode": mode,
            "rule": rule, "p": p_per, "s0": s0, "d0": d0, "key": key, "pt": pt, "ct": ct,
        })

    planted_b = []
    for idx, (order, kw, prof, ap, mode, rule, ti) in enumerate([
        ("trans_then_sub", "SANBORN", 0, 1, 0, "sum_double", rng.randrange(20860)),
        ("trans_then_sub", "BERLINCLOCK", 0, 2, 1, "wrap_cursor_pt", rng.randrange(20860)),
        ("sub_then_trans", "PALIMPSEST", 0, 1, 0, "sum_carry_plus1", rng.randrange(20860)),
        ("sub_then_trans", "ABSCISSA", 0, 2, 2, "zone_hold", rng.randrange(20860)),
    ]):
        kw_key = [STD_MAP[ch] for ch in kw]
        perm = bank_perms[ti]
        pt = random_pt_with_cribs(rng)
        if order == "trans_then_sub":
            m_pt = "".join(pt[perm[j]] for j in range(97))
            ct = py_encrypt_boundary(m_pt, kw_key, 0, 0, prof, ap, mode, rule)
        else:
            m_ct = py_encrypt_boundary(pt, kw_key, 0, 0, prof, ap, mode, rule)
            ct = "".join(m_ct[perm[j]] for j in range(97))
        planted_b.append({
            "label": f"pos_b_{idx+1}", "order": order, "kw": kw, "profile": prof,
            "alpha_pair": ap, "mode": mode, "rule": rule, "trans_idx": ti, "pt": pt, "ct": ct,
        })

    rng_s = np.random.default_rng(SEED_SHUFFLE)
    k4_arr = np.array(list(K4_CIPHERTEXT))
    shuffles = ["".join(rng_s.permutation(k4_arr)) for _ in range(10)]

    with tempfile.TemporaryDirectory(prefix="k4_tab_bound_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        target_dir = tmpdir / "target"
        print("=== [1/3] Compiling Rust Boundary-Overrun Solver in OS Temp Directory ===", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "--target-dir", str(target_dir)],
            cwd=str(SOLVER_DIR),
            check=True,
        )
        exe = target_dir / "release" / ("tableau_boundary_solver.exe" if os.name == "nt" else "tableau_boundary_solver")
        bank_bin = tmpdir / "perms_bank.bin"
        task_txt = tmpdir / "tasks.txt"
        out_json = tmpdir / "raw_out.json"

        perms_arr.tofile(bank_bin)
        ene_str = ",".join(f"{21 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[21]))
        bc_str = ",".join(f"{63 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[63]))

        lines = [
            f"THREADS {THREADS}",
            f"CAP {NODE_CAP}",
            f"STD_ALPHA {STD_ALPHABET}",
            f"KRY_ALPHA {KRYPTOS_ALPHABET}",
            f"BANK_FILE {bank_bin}",
            f"KEYWORDS {','.join(KEYWORDS_85)}",
            f"ENE_CRIBS {ene_str}",
            f"BC_CRIBS {bc_str}",
            f"PART_A_CT K4 {K4_CIPHERTEXT}",
            f"PART_B_CT K4 {K4_CIPHERTEXT}",
        ]
        for pa in planted_a:
            lines.append(f"PART_A_CT {pa['label']} {pa['ct']}")
        for pb in planted_b:
            lines.append(f"PART_B_CT {pb['label']} {pb['ct']}")
        for si, sh in enumerate(shuffles):
            lines.append(f"PART_A_CT shuf_{si+1} {sh}")
            if si < 5:
                lines.append(f"PART_B_CT shuf_{si+1} {sh}")

        task_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print("=== [2/3] Running Exact Physical-Boundary State-Machine Solver ===", flush=True)
        subprocess.run([str(exe), str(task_txt), str(out_json)], check=True)
        raw = json.loads(out_json.read_text(encoding="utf-8"))

    print("=== [3/3] Independent Python Re-Encryption & Verification ===", flush=True)
    by_a = {r["label"]: r for r in raw["part_a"]}
    by_b = {r["label"]: r for r in raw["part_b"]}

    pos_verified = []
    for pa in planted_a:
        res = by_a[pa["label"]]
        assert res["capped"] == 0 and res["total_solutions"] >= 1, f"Missed {pa['label']}: {res}"
        for wit in res["witnesses"]:
            dec = py_decrypt_boundary(
                pa["ct"], wit["key"], wit["s0"], wit["d0"],
                wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"],
            )
            re_ct = py_encrypt_boundary(
                dec, wit["key"], wit["s0"], wit["d0"],
                wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"],
            )
            assert re_ct == pa["ct"] and check_cribs(dec) == (24, 24)
        if pa["p"] <= 3:
            assert res["holdout_ene13"] >= 1
        pos_verified.append({"label": pa["label"], "part": "A", "solutions": res["total_solutions"], "reencrypted_97": True})

    for pb in planted_b:
        res = by_b[pb["label"]]
        assert res["hits"] >= 1, f"Missed {pb['label']}: {res}"
        for wit in res["witnesses"]:
            kw_key = [STD_MAP[ch] for ch in wit["kw"]]
            perm = bank_perms[wit["trans_idx"]]
            inv_p = [0] * 97
            for j, src in enumerate(perm):
                inv_p[src] = j
            if wit["order"] == "trans_then_sub":
                m_pt = py_decrypt_boundary(pb["ct"], kw_key, 0, 0, wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"])
                dec = "".join(m_pt[inv_p[i]] for i in range(97))
                re_ct = py_encrypt_boundary("".join(dec[perm[j]] for j in range(97)), kw_key, 0, 0, wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"])
            else:
                m_ct = "".join(pb["ct"][inv_p[i]] for i in range(97))
                dec = py_decrypt_boundary(m_ct, kw_key, 0, 0, wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"])
                re_ct = "".join(py_encrypt_boundary(dec, kw_key, 0, 0, wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"])[perm[j]] for j in range(97))
            assert re_ct == pb["ct"] and check_cribs(dec) == (24, 24)
        pos_verified.append({"label": pb["label"], "part": "B", "hits": res["hits"], "reencrypted_97": True})

    # Audit any K4 witnesses if high-period underdetermined solutions exist
    k4_audits = []
    for wit in by_a["K4"]["witnesses"]:
        dec = py_decrypt_boundary(
            K4_CIPHERTEXT, wit["key"], wit["s0"], wit["d0"],
            wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"],
        )
        re_ct = py_encrypt_boundary(
            dec, wit["key"], wit["s0"], wit["d0"],
            wit["profile"], wit["alpha_pair"], wit["mode"], wit["rule"],
        )
        assert re_ct == K4_CIPHERTEXT and check_cribs(dec) == (24, 24)
        k4_audits.append({"witness": wit, "ioc": round(index_of_coincidence(dec), 5), "pt_preview": dec[:35]})

    summary = {
        "experiment": "tableau_boundary_step_exact",
        "elapsed_total_sec": round(time.perf_counter() - t0, 3),
        "rust_timings_sec": {
            "total": raw["total_elapsed_sec"],
            "part_a": raw["part_a_elapsed_sec"],
            "part_b": raw["part_b_elapsed_sec"],
        },
        "positive_controls_passed": f"{len(pos_verified)}/10",
        "positive_controls": pos_verified,
        "k4": {
            "part_a": by_a["K4"],
            "part_b": by_b["K4"],
            "witness_audits": k4_audits,
        },
        "shuffles": {
            "part_a": [by_a[f"shuf_{i+1}"] for i in range(10)],
            "part_b": [by_b[f"shuf_{i+1}"] for i in range(5)],
        },
    }

    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("  Positive controls: 10/10 PASS")
    print("  K4 Part A capped:", by_a["K4"]["capped"], "by_p:", by_a["K4"]["by_p"], "holdout max ENE:", by_a["K4"]["holdout_max_ene"])
    print("  K4 Part B hits:", by_b["K4"]["hits"])
    print(f"Saved {out_file} in {summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
