"""H312: Exact Verification of ACA Word-Boundary Interrupted Keys & Arbitrary Unknown `26!` (`4.03e26`)
       Mixed-Alphabet Quagmire III across the 105,982-Route Transposition Bank + Wide Columnar (`w = 7..16`)
       (Closing Both `Frontier A` and `Frontier B` of `H41` Simulated Annealing with 100% Zero-Loss Solvers).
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.gapped_running_key_primary_exact.run_experiment import (  # noqa: E402
    prepare_all_primary_streams,
)
from experiments.paper_strip_m138_alberti_trans_exact.run_experiment import (  # noqa: E402
    build_64_strips,
)
from experiments.phantom_space_key_stepping_exact.run_experiment import (  # noqa: E402
    make_spaced_english_from_97,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122305
N_SHUFFLES = 10

PRIMARY_KEYWORDS_48 = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "WELTZEITUHR", "ALEXANDERPLATZ", "BERLINCLOCK",
    "EASTNORTHEAST", "WORLDCLOCK", "ERICHJOHN", "KUNSCH", "URANIA", "FERNSEHTURM",
    "CHABAROWSK", "MAGADAN", "SACHALIN", "BAKU", "DELHI", "KARACHI",
    "OMSK", "RANGUN", "DACCA", "LONDON", "LISSABON", "CASABLANCA",
    "CONAKRY", "DAKAR", "MOSKAU", "BERLIN", "CLOCK", "SHADOW",
    "FORCES", "LUCID", "MEMORY", "VIRTUALLY", "INVISIBLE", "DIGETAL",
    "INTERPRETATIU", "SANBORN", "SCHEIDT", "WEBSTER", "LANGLEY", "TUTANKHAMUN",
    "CARTER", "THEBES", "LUXOR", "YARL", "OBKR", "EQUAL",
]


def find_temp_dirs() -> tuple[Path, Path]:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h305_interrupted_s26_work"
    work.mkdir(parents=True, exist_ok=True)
    cache_h293 = base / "k4_h293_gapped_rk_work" / "corpus_cache"
    cache_h293.mkdir(parents=True, exist_ok=True)
    return work, cache_h293


# ============================================================================
# Route Convention Helpers & Wide-Columnar (`w = 7..16`) Primary-Keyword Augmentation
# ============================================================================
# In `solver.rs`: `rt` satisfies `mid[u] == ct[rt[u]]` (i.e. `ct[z] == mid[inv_rt[z]]`) for `Sub -> Trans`,
# and `ct[z] == Enc(pt[rt[z]], key[z % p])` (so `pt[u]` sits at `z = inv_rt[u]`) for `Trans -> Sub`!

def make_pt97(window: str) -> str:
    arr = list(window[:97])
    arr[21:34] = list("EASTNORTHEAST")
    arr[63:74] = list("BERLINCLOCK")
    pt = "".join(arr)
    assert check_cribs(pt) == (24, 24)
    return pt


def apply_sub_then_trans_py(mid97: str, rt: tuple[int, ...]) -> str:
    """Place `mid97[u]` at `ct[rt[u]]` (`ct[rt[u]] == mid97[u]`)!"""
    ct = [""] * N
    for u, z in enumerate(rt):
        ct[z] = mid97[u]
    res = "".join(ct)
    assert len(res) == N
    return res


def apply_trans_then_sub_q3_py(pt97: str, rt: tuple[int, ...], alpha: str, key_shifts: list[int], beaufort: bool = False) -> str:
    """Transpose `mid[z] = pt97[rt[z]]` (so `pt97[u]` lands at `z = inv_rt[u]`), then encrypt with `alpha` & `key_shifts`!"""
    p = len(key_shifts)
    sp = -1 if beaufort else 1
    out = []
    for z in range(N):
        p_ch = pt97[rt[z]]
        rc = (sp * alpha.index(p_ch) + key_shifts[z % p]) % 26
        out.append(alpha[rc])
    return "".join(out)


def columnar_rt_from_kw(kw: str, w: int, rev_cols: bool = False) -> tuple[int, ...]:
    """Build `rt` (`u -> z`: plaintext row-major `u` lands at column-readout position `z`) for width `w`!"""
    rep = (kw * ((w // len(kw)) + 2))[:w]
    col_order = sorted(range(w), key=lambda c: (rep[c], c))
    if rev_cols:
        col_order = list(reversed(col_order))
    z_to_u: list[int] = []
    n_rows = (N + w - 1) // w
    for c in col_order:
        for r in range(n_rows):
            u = r * w + c
            if u < N:
                z_to_u.append(u)
    assert len(z_to_u) == N
    # `ct[z] = mid[z_to_u[z]]` => `rt[u] = z` is the inverse of `z_to_u`!
    rt = [0] * N
    for z, u in enumerate(z_to_u):
        rt[u] = z
    return tuple(rt)


def build_augmented_route_bank(work_dir: Path) -> tuple[list[tuple[str, bool, tuple[int, ...]]], dict[str, tuple[int, ...]], Path]:
    """Load the 105,982-route bank and ensure all 48 primary keywords' wide-columnar `w = 7..16` routes
       (plus their inverses!) are included and flagged as `is_core = True` (4,096 core routes total)!"""
    routes_bin, items, _ = build_transposition_bank(work_dir)
    seen: dict[tuple[int, ...], int] = {}
    routes_out: list[tuple[str, bool, tuple[int, ...]]] = []

    # 1. Identity direct route FIRST (`is_core = True`)
    ident = tuple(range(N))
    seen[ident] = 0
    routes_out.append(("identity_direct", True, ident))

    # 2. All 48 primary keywords x `w = 7..16` (`fwd` & `rev` + exact inverses -> closes `H41 Frontier A` `w=7..14` + `15,16`!)
    for w in range(7, 17):
        for kw in PRIMARY_KEYWORDS_48:
            for rev_c in (False, True):
                rt = columnar_rt_from_kw(kw, w, rev_c)
                inv = tuple( sorted(range(N), key=lambda z: rt[z]) )  # wait: `inv[rt[u]] = u` -> below!
                inv_l = [0] * N
                for u, z in enumerate(rt):
                    inv_l[z] = u
                inv = tuple(inv_l)
                tag = f"widecol_w{w}_{kw}_{'rev' if rev_c else 'fwd'}"
                for nm, perm in ((tag, rt), (tag + "_inv", inv)):
                    if perm not in seen:
                        seen[perm] = len(routes_out)
                        routes_out.append((nm, True, perm))

    # 3. Append the full 105,982-route bank (marking classical/short-width routes up to 4,096 total `is_core = True`)
    core_cnt = sum(1 for _, ic, _ in routes_out if ic)
    for nm, perm in items:
        ptup = tuple(perm)
        if ptup in seen:
            idx = seen[ptup]
            if not routes_out[idx][1] and core_cnt < 4096:
                routes_out[idx] = (routes_out[idx][0], True, routes_out[idx][2])
                core_cnt += 1
        else:
            ic = core_cnt < 4096 and ("w7" in nm or "w8" in nm or "w9" in nm or "w10" in nm or "w11" in nm or "w12" in nm or "k3" in nm.lower() or core_cnt < 2048)
            if ic:
                core_cnt += 1
            seen[ptup] = len(routes_out)
            routes_out.append((nm, ic, ptup))

    rmap = {nm: p for nm, _, p in routes_out}
    return routes_out, rmap, routes_bin


def extract_primary_phrase_keys(prim_streams: list[dict[str, Any]], max_phrases: int = 12000) -> list[tuple[str, str]]:
    """Extract deterministic opening slices & paragraph/sentence/stride-sampled 22-char phrase keys across all 41 primary streams!"""
    phrases: list[tuple[str, str]] = []
    seen_p: set[str] = set()
    for st in prim_streams:
        nm = st["name"]
        txt = st["text"]
        if len(txt) < 22 or nm.endswith("_clean"):
            continue
        # Always include exact opening of every primary document (`off = 0`) + first 64 offsets + stride across full text!
        offsets = list(range(0, min(64, len(txt) - 21)))
        stride = max(1, (len(txt) - 22) // 400)
        offsets.extend(range(64, len(txt) - 21, stride))
        for off in offsets:
            sl = txt[off : off + 22]
            if sl not in seen_p:
                seen_p.add(sl)
                phrases.append((f"{nm}@{off}", sl))
                if len(phrases) >= max_phrases:
                    return phrases
    return phrases


# ============================================================================
# Independent Pure-Python Forward Encryption & 97-Char Re-Encryption Verifiers
# ============================================================================

def encrypt_aca_word_interrupted_py(
    spaced_pt: str,
    alpha: str,
    key_shifts: list[int],
    beaufort: bool = False,
    periodic_wrap: bool = True,
) -> str:
    """Classical ACA Word-Boundary Interrupted Key:
       At the start of EVERY word (after `' '`), reset `ki = 0`; strip spaces!"""
    sp = -1 if beaufort else 1
    klen = len(key_shifts)
    out: list[str] = []
    ki = 0
    for ch in spaced_pt:
        if ch == " ":
            ki = 0
            continue
        ks = key_shifts[ki % klen] if periodic_wrap else key_shifts[ki]
        pv = alpha.index(ch)
        out.append(alpha[(sp * pv + ks) % 26])
        ki += 1
    res = "".join(out)
    assert len(res) == N
    return res


def verify_witness_97_py(ct97: str, w: dict[str, Any], rmap: dict[str, tuple[int, ...]]) -> bool:
    """Independently re-encrypt the 97-char plaintext witness `w['pt97']` in pure Python and verify 97/97 exact match with `ct97`!"""
    pt = w["pt97"]
    assert len(pt) == N and check_cribs(pt) == (24, 24)
    rt = rmap[w["route"]]
    ks = w["key_shifts"]
    part = w["part"]

    if part.startswith("PartA"):
        # Re-encrypt using `w['resets']` word boundaries + `w['alphabet']` + `w['key_shifts']`!
        al_field = w["alphabet"]
        is_beau = al_field.endswith("_Beau")
        #Note: in Part A1 `alphabet` is the 26-char string (and `desc` has `_Beau` / `_Vig`); in Part A2 `alphabet` is `Q3_<strip>_Vig/Beau`
        is_beau = "_Beau" in w["desc"] or "_Beau" in al_field
        alpha = al_field if len(al_field) == 26 else None
        assert alpha is not None
        resets_set = set(w["resets"])
        sp = -1 if is_beau else 1
        mid = []
        ki = 0
        for u in range(N):
            if u == 0 or u in resets_set:
                ki = 0
            else:
                ki = (ki + 1) % len(ks)
            pv = alpha.index(pt[u])
            mid.append(alpha[(sp * pv + ks[ki]) % 26])
        re_ct = apply_sub_then_trans_py("".join(mid), rt)
        return re_ct == ct97

    # Part B (`S_26` Quagmire III witness):
    alpha = w["alphabet"]
    assert len(alpha) == 26 and len(set(alpha)) == 26
    is_beau = "S26_Beau" in w["desc"]
    sp = -1 if is_beau else 1
    if w["order"] == "Sub->Trans":
        p = len(ks)
        if "WordInt_E_N_E+B_C" in w["desc"]:
            slot_u = [u % 6 for u in range(N)]
            for i, sl in enumerate([0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3]):
                slot_u[21 + i] = sl
            for j, sl in enumerate([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]):
                slot_u[63 + j] = sl
        elif "WordInt_E_NE+B_C" in w["desc"]:
            slot_u = [u % 9 for u in range(N)]
            for i, sl in enumerate([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8]):
                slot_u[21 + i] = sl
            for j, sl in enumerate([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]):
                slot_u[63 + j] = sl
        else:
            slot_u = [u % p for u in range(N)]
        mid = "".join(alpha[(sp * alpha.index(pt[u]) + ks[slot_u[u]]) % 26] for u in range(N))
        return apply_sub_then_trans_py(mid, rt) == ct97
    else:
        return apply_trans_then_sub_q3_py(pt, rt, alpha, ks, beaufort=is_beau) == ct97


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    phrases: list[tuple[str, str]],
    routes_out: list[tuple[str, bool, tuple[int, ...]]],
    rmap: dict[str, tuple[int, ...]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 305)
    st_map = dict(strips)
    core_routes = [p for _, ic, p in routes_out if ic]
    all_routes = [p for _, _, p in routes_out]
    positives: list[dict[str, Any]] = []

    # 1. Part A1 (Periodic Word-Boundary Interrupted Key + Width-8 Route): `EAST NORTHEAST` + `BERLIN CLOCK` + `"PALIMPSEST"`
    pt1 = make_pt97(windows[0])
    sp1 = make_spaced_english_from_97(pt1, two_ene_spaces=False, bc_space=True)
    ks1 = [KRYPTOS_ALPHABET.index(c) for c in "PALIMPSEST"]
    mid1 = encrypt_aca_word_interrupted_py(sp1, KRYPTOS_ALPHABET, ks1, beaufort=False, periodic_wrap=True)
    ct1 = apply_sub_then_trans_py(mid1, rng.choice(all_routes))
    positives.append({"id": "pos_1_word_int_periodic_PALIMPSEST_trans", "layer": "a1", "pt": pt1, "ct": ct1})

    # 2. Part A1 (Non-Periodic Unbounded 19-Letter Phrase Key `p = inf`! + Beaufort + Transposition): `EAST NORTH EAST` + `BERLIN CLOCK`
    pt2 = make_pt97(windows[1])
    sp2 = make_spaced_english_from_97(pt2, two_ene_spaces=True, bc_space=True)
    ks2 = [STD_ALPHABET.index(c) for c in "SHADOWFORCESVIRTUA"]
    mid2 = encrypt_aca_word_interrupted_py(sp2, STD_ALPHABET, ks2, beaufort=True, periodic_wrap=False)
    ct2 = apply_sub_then_trans_py(mid2, rng.choice(all_routes))
    positives.append({"id": "pos_2_word_int_nonperiodic_18char_phrase_Beau_trans", "layer": "a1", "pt": pt2, "ct": ct2})

    # 3. Part A1 Strict Rule-#3 Blind Holdout (`ENE -> BC`): `EAST NORTH EAST` + `BERLIN CLOCK` + `"SANBORN"` on core route!
    pt3 = make_pt97(windows[2])
    sp3 = make_spaced_english_from_97(pt3, two_ene_spaces=True, bc_space=True)
    ks3 = [KRYPTOS_ALPHABET.index(c) for c in "SANBORN"]
    mid3 = encrypt_aca_word_interrupted_py(sp3, KRYPTOS_ALPHABET, ks3, beaufort=False, periodic_wrap=True)
    ct3 = apply_sub_then_trans_py(mid3, core_routes[15])
    positives.append({"id": "pos_3_word_int_SANBORN_holdout_ENE_to_BC", "layer": "a1_hold", "pt": pt3, "ct": ct3})

    # 4. Part A2 (64-Strip Keyed Q3 `STD_WELTZEITUHR` + `"CHABAROWSK"` + Run-On Prefix `pre_e = 3` `"THEEAST NORTHEAST"`!):
    pt4 = make_pt97(windows[3])
    # Build spaced string where `pt4[18:21]` is glued right onto `EAST` (`pre_e = 3`!), then space before `NORTHEAST`!
    sp4 = (
        f"{pt4[0:5]} {pt4[5:11]} {pt4[11:18]} {pt4[18:25]} {pt4[25:34]} "
        f"{pt4[34:40]} {pt4[40:47]} {pt4[47:55]} {pt4[55:63]} "
        f"{pt4[63:69]} {pt4[69:74]} "
        f"{pt4[74:80]} {pt4[80:88]} {pt4[88:97]}"
    )
    assert sp4.replace(" ", "") == pt4
    al4 = st_map["STD_WELTZEITUHR"]
    ks4 = [al4.index(c) for c in "CHABAROWSK"]
    mid4 = encrypt_aca_word_interrupted_py(sp4, al4, ks4, beaufort=False, periodic_wrap=True)
    ct4 = apply_sub_then_trans_py(mid4, rng.choice(all_routes))
    positives.append({"id": "pos_4_word_int_runon_pre3_WELTZEITUHR_CHABAROWSK", "layer": "a2", "pt": pt4, "ct": ct4})

    # 5. Part A2 (Primary-Source Phrase Key from Carter/Berlin Corpus + Transposition):
    pt5 = make_pt97(windows[4])
    sp5 = make_spaced_english_from_97(pt5, two_ene_spaces=False, bc_space=True)
    _, ph_str5 = phrases[min(25, len(phrases) - 1)]
    ks5 = [KRYPTOS_ALPHABET.index(c) for c in ph_str5]
    mid5 = encrypt_aca_word_interrupted_py(sp5, KRYPTOS_ALPHABET, ks5, beaufort=False, periodic_wrap=False)
    ct5 = apply_sub_then_trans_py(mid5, rng.choice(all_routes))
    positives.append({"id": "pos_5_word_int_primary_corpus_phrase_trans", "layer": "a2", "pt": pt5, "ct": ct5})

    # 6. Part B1 (Random Arbitrary `26!` Alphabet Quagmire III `Vig`, `p = 4`, `Sub -> Trans` across 105,982 bank!):
    pt6 = make_pt97(windows[5])
    al6_l = list(STD_ALPHABET)
    rng.shuffle(al6_l)
    al6 = "".join(al6_l)
    ks6 = [rng.randint(1, 25) for _ in range(4)]
    mid6 = "".join(al6[(al6.index(pt6[u]) + ks6[u % 4]) % 26] for u in range(N))
    ct6 = apply_sub_then_trans_py(mid6, rng.choice(all_routes))
    positives.append({"id": "pos_6_rand26fact_Q3_Vig_p4_SubTrans", "layer": "b1_p24", "pt": pt6, "ct": ct6})

    # 7. Part B1 (Random Arbitrary `26!` Alphabet Quagmire III `Beau`, `p = 4`, Reverse `Trans -> Sub` Wide Columnar `w = 11`!):
    pt7 = make_pt97(windows[6])
    al7_l = list(STD_ALPHABET)
    rng.shuffle(al7_l)
    al7 = "".join(al7_l)
    ks7 = [rng.randint(1, 25) for _ in range(4)]
    rt7 = rmap["widecol_w11_WELTZEITUHR_fwd"]
    ct7 = apply_trans_then_sub_q3_py(pt7, rt7, al7, ks7, beaufort=True)
    positives.append({"id": "pos_7_rand26fact_Q3_Beau_p4_TransSub_widecol_w11", "layer": "b1_p24", "pt": pt7, "ct": ct7})

    # 8. Part B1 (Random Arbitrary `26!` Alphabet Quagmire III `Vig`, `p = 5`, Wide Columnar `w = 14` `ALEXANDERPLATZ` — `H41 Frontier A`!):
    pt8 = make_pt97(windows[7])
    al8_l = list(STD_ALPHABET)
    rng.shuffle(al8_l)
    al8 = "".join(al8_l)
    ks8 = [rng.randint(1, 25) for _ in range(5)]
    mid8 = "".join(al8[(al8.index(pt8[u]) + ks8[u % 5]) % 26] for u in range(N))
    ct8 = apply_sub_then_trans_py(mid8, rmap["widecol_w14_ALEXANDERPLATZ_fwd"])
    positives.append({"id": "pos_8_rand26fact_Q3_Vig_p5_widecol_w14", "layer": "b1_p56", "pt": pt8, "ct": ct8})

    # 9. Part B2 (Random Arbitrary `26!` Alphabet `Vig` + Non-Periodic Word-Boundary Interrupted Key `EAST|NORTH|EAST`+`BERLIN|CLOCK` + Trans!):
    pt9 = make_pt97(windows[8])
    sp9 = make_spaced_english_from_97(pt9, two_ene_spaces=True, bc_space=True)
    al9_l = list(STD_ALPHABET)
    rng.shuffle(al9_l)
    al9 = "".join(al9_l)
    ks9 = [rng.randint(1, 25) for _ in range(18)]
    mid9 = encrypt_aca_word_interrupted_py(sp9, al9, ks9, beaufort=False, periodic_wrap=False)
    ct9 = apply_sub_then_trans_py(mid9, rng.choice(all_routes))
    positives.append({"id": "pos_9_rand26fact_Vig_WordInterrupted_m6_trans", "layer": "b2", "pt": pt9, "ct": ct9})

    # 10. Part B2 (Random Arbitrary `26!` Alphabet `Beau` + Non-Periodic Word-Boundary Interrupted Key `EAST|NORTHEAST`+`BERLIN|CLOCK` + Core Route!):
    pt10 = make_pt97(windows[9])
    sp10 = make_spaced_english_from_97(pt10, two_ene_spaces=False, bc_space=True)
    al10_l = list(STD_ALPHABET)
    rng.shuffle(al10_l)
    al10 = "".join(al10_l)
    ks10 = [rng.randint(1, 25) for _ in range(18)]
    mid10 = encrypt_aca_word_interrupted_py(sp10, al10, ks10, beaufort=True, periodic_wrap=False)
    ct10 = apply_sub_then_trans_py(mid10, rng.choice(core_routes))
    positives.append({"id": "pos_10_rand26fact_Beau_WordInterrupted_m9_core_trans", "layer": "b2", "pt": pt10, "ct": ct10})

    return positives


def build_negative_shuffles() -> list[dict[str, str]]:
    rng = random.Random(SEED + 405)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        s_ct = "".join(buf)
        assert sorted(s_ct) == sorted(K4_CIPHERTEXT)
        out.append({"id": f"shuffle_{i:02d}", "ct": s_ct})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("h305_solver.exe" if os.name == "nt" else "h305_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H312: ACA Word-Boundary Interrupted Key & Arbitrary 26! Mixed-Alphabet Quagmire III Exact Verification ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}")

    work_dir, cache_h293 = find_temp_dirs()
    try:
        windows = load_disjoint_english_windows()
        strips = build_64_strips()
        strips_tsv = work_dir / "strips_64.tsv"
        strips_tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in strips) + "\n", encoding="utf-8")

        routes_out, rmap, routes_bin = build_augmented_route_bank(work_dir)
        routes_tsv = work_dir / "routes.tsv"
        routes_tsv.write_text(
            "\n".join(f"{nm}\t{1 if ic else 0}\t{','.join(map(str, p))}" for nm, ic, p in routes_out) + "\n",
            encoding="utf-8",
        )

        prim_streams = prepare_all_primary_streams(cache_h293)
        phrases = extract_primary_phrase_keys(prim_streams)
        phrases_tsv = work_dir / "phrases.tsv"
        phrases_tsv.write_text("\n".join(f"{nm}\t{ph}" for nm, ph in phrases) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, strips, phrases, routes_out, rmap)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(f"[1/2] Prepared {len(routes_out)} routes, {len(phrases)} primary phrases, {len(positives)} positive controls, and {len(shuffles)} shuffles")
        print("[2/2] Compiling & running Rust exact Word-Interrupted + Z_26 (All-26!) Cycle-RREF + Hungarian engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--strips", str(strips_tsv),
            "--routes", str(routes_tsv),
            "--phrases", str(phrases_tsv),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

        raw = json.loads(raw_out.read_text(encoding="utf-8"))
        jmap = {j["id"]: j for j in raw["jobs"]}

        # Verify pure-Python 97-char forward re-encryption on EVERY recorded witness across K4, positives, and shuffles!
        st_map = dict(strips)
        reenc_verified_cnt = 0
        for j in raw["jobs"]:
            target_ct = K4_CIPHERTEXT if j["id"] == "K4" else next(
                (p["ct"] for p in positives if p["id"] == j["id"]),
                next((s["ct"] for s in shuffles if s["id"] == j["id"]), ""),
            )
            for wk in ("best_a_witness", "best_b_witness"):
                w = j[wk]
                if w is not None:
                    if w["part"].startswith("PartA2"):
                        # Resolve strip name `Q3_<strip>_Vig/Beau` to 26-char alphabet for independent verifier!
                        sname = w["alphabet"][3:].rsplit("_", 1)[0]
                        w["alphabet_26"] = st_map[sname]
                        w_chk = dict(w)
                        w_chk["alphabet"] = st_map[sname]
                        assert verify_witness_97_py(target_ct, w_chk, rmap), f"97-char re-encryption FAILED on {j['id']} {wk}: {w}"
                    else:
                        assert verify_witness_97_py(target_ct, w, rmap), f"97-char re-encryption FAILED on {j['id']} {wk}: {w}"
                    reenc_verified_cnt += 1

        k4_res = jmap["K4"]
        sh_res = [jmap[s["id"]] for s in shuffles]

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            ly = pos["layer"]
            if ly == "a1":
                detected = jr["a1_word_interrupted_arb_hits"] > 0
            elif ly == "a1_hold":
                detected = jr["a1_word_interrupted_arb_hits"] > 0 and jr["a1_holdout_ene_to_bc_hits"] >= 10
            elif ly == "a2":
                detected = jr["a2_word_interrupted_kw_phrase_hits"] > 0
            elif ly == "b1_p24":
                detected = jr["b1_s26_periodic_p2to4_hits"] > 0
            elif ly == "b1_p56":
                detected = jr["b1_s26_periodic_p5to6_hits"] > 0
            else:
                detected = jr["b2_s26_word_interrupted_hits"] > 0

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            pos_reports.append({
                "id": pos["id"],
                "layer": ly,
                "detected": detected,
                "holdout_bc_hits": jr["a1_holdout_ene_to_bc_hits"] if ly == "a1_hold" else None,
                "best_a_bi_ll": jr["best_a_witness"]["unk73_bi_ll"] if jr["best_a_witness"] else None,
                "best_b_uni_ll": jr["best_b_witness"]["unk73_uni_ll"] if jr["best_b_witness"] else None,
                "best_b_bi_ll": jr["best_b_witness"]["unk73_bi_ll"] if jr["best_b_witness"] else None,
                "sample_witness": jr["best_a_witness"] or jr["best_b_witness"],
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H312",
            "title": "Exact Verification of ACA Word-Boundary Interrupted Keys & Arbitrary Unknown 26! Mixed-Alphabet Quagmire III x 105,982+ Wide-Columnar Routes (Closing H41 Frontier A & B)",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_core_routes": raw["n_core_routes"],
            "n_a1_dedup_partitions": raw["n_a1_dedup_partitions"],
            "n_a2_tuples_indexed": raw["n_a2_tuples_indexed"],
            "n_a2_unique_targets": raw["n_a2_unique_targets"],
            "reencrypted_97_witnesses_verified": reenc_verified_cnt,
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a1_word_interrupted_arb_hits": [s["a1_word_interrupted_arb_hits"] for s in sh_res],
                "a1_holdout_ene_to_bc_hits": [s["a1_holdout_ene_to_bc_hits"] for s in sh_res],
                "a2_word_interrupted_kw_phrase_hits": [s["a2_word_interrupted_kw_phrase_hits"] for s in sh_res],
                "b1_s26_periodic_p2to4_hits": [s["b1_s26_periodic_p2to4_hits"] for s in sh_res],
                "b1_s26_periodic_p5to6_hits": [s["b1_s26_periodic_p5to6_hits"] for s in sh_res],
                "b2_s26_word_interrupted_hits": [s["b2_s26_word_interrupted_hits"] for s in sh_res],
                "best_a_unk73_bi_ll": [s["best_a_witness"]["unk73_bi_ll"] if s["best_a_witness"] else None for s in sh_res],
                "best_b_unk73_uni_ll": [s["best_b_witness"]["unk73_uni_ll"] if s["best_b_witness"] else None for s in sh_res],
                "best_b_unk73_bi_ll": [s["best_b_witness"]["unk73_bi_ll"] if s["best_b_witness"] else None for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H312 K4 Summary (ACA Word-Interrupted & All-26! Quagmire III x 106k+ Routes) ===")
        print(f"  Part A1 (Word-Interrupted Arbitrary Key p=2..12 & inf): {k4_res['a1_word_interrupted_arb_hits']} | Holdout BC: {k4_res['a1_holdout_ene_to_bc_hits']}/11")
        print(f"  Part A2 (Word-Interrupted 64-Stripx48-KWx648 + Corpus): {k4_res['a2_word_interrupted_kw_phrase_hits']}")
        print(f"  Part B1a (All-26! Q3 x 106k Routes p=2..4 Both Orders): {k4_res['b1_s26_periodic_p2to4_hits']}")
        print(f"  Part B1b (All-26! Q3 x 106k/Core Routes p=5..6):        {k4_res['b1_s26_periodic_p5to6_hits']}")
        print(f"  Part B2  (All-26! Q3 x Word-Interrupted m=6 & m=9):     {k4_res['b2_s26_word_interrupted_hits']}")
        if k4_res["best_b_witness"]:
            print(f"  K4 Best B Witness Unk73 Uni/Bi LL: {k4_res['best_b_witness']['unk73_uni_ll']:.2f} / {k4_res['best_b_witness']['unk73_bi_ll']:.2f}")
        print(f"  Positive controls detected: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)} | 97-char witnesses re-encrypted: {reenc_verified_cnt}/{reenc_verified_cnt}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "h305_solver.exe", "h305_solver", "h305_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "routes.tsv", "phrases.tsv", "routes_105982.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
