"""H304: Exact Verification of Sculpture-Tableau Non-Linear & Linear Chain-Addition Key Expansion
       (`Tableau-Gromark`, incl. Row-N Extra-L & Base-10 Digit Chain-Addition)
       x 105,982-Route Transposition Bank.
"""

from __future__ import annotations

import json
import os
import random
import re
import string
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
from k4.k123 import build_k123_payload, decrypt_k1, decrypt_k2, decrypt_k3_steps  # noqa: E402
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS  # noqa: E402
from experiments.paper_strip_m138_alberti_trans_exact.run_experiment import (  # noqa: E402
    KEYWORDS_30,
    apply_route_py,
    make_cribbed_english_97,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122297
N_SHUFFLES = 10


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h297_tableau_chain_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def std_to_kry(s: str) -> str:
    return "".join(KRYPTOS_ALPHABET[ord(ch) - 65] for ch in s)


def kry_to_std(s: str) -> str:
    return "".join(STD_ALPHABET[KRYPTOS_ALPHABET.index(ch)] for ch in s)


def build_sculpture_anomaly_alpha_seeds() -> list[str]:
    """Build deterministic bank of sculpture-anomaly, Cyrillic-Projector-converted,
       Row-15 window, and K1-K3 word primers of length 4..20."""
    seen: set[str] = set()
    out: list[str] = []

    def add(s: str) -> None:
        w = "".join(ch for ch in s.upper() if "A" <= ch <= "Z")
        if 4 <= len(w) <= 20 and w not in seen:
            seen.add(w)
            out.append(w)

    # 1. Core anomaly markers & Cyrillic-Projector STD<->KRY conversions (fwd & rev)
    base_anomalies = [
        "YARL", "LYAR", "ENDYAHR", "YAHR", "OBKR", "EQUAL", "QUAE", "QUAEL",
        "KTAL", "LQUAE", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK",
        "BERLINCLOCK", "EAST", "NORTHEAST", "EASTNORTHEAST", "WELTZEITUHR",
        "MENGENLEHREUHR", "ALEXANDERPLATZ", "IQLUSION", "UNDERGRUUND", "DESPARATLY",
        "LAYERTWO", "XLAYERTWO", "IDBYROWS", "WEBSTER", "WILLIAMWEBSTER",
        "SANBORN", "SCHEIDT", "DIGETAL", "SHADOW", "FORCES", "LUCID", "MEMORY",
        "VIRTUALLY", "INVISIBLE", "INTERPRETATIU", "RQYR", "YRRQ", "MEDUSA",
        # Coordinate letters (`1-based`: Row 2 Col 25 = BY, Row 6 Col 25 = FY, Row 15 Cols 4,5,7,32 = ODEG...)
        "BYFY", "ADFG", "ODEG", "BFOQ", "YYDL",
    ]
    for b in base_anomalies + KEYWORDS_30:
        for cand in (b, b[::-1], std_to_kry(b), kry_to_std(b), std_to_kry(b)[::-1], kry_to_std(b)[::-1]):
            add(cand)

    # 2. All length 4..14 sliding windows of Row 15 Left (`ENDYAHR...`) and Row 15 Right (`NGHIJ...IJL`)
    row15_left = CIPHER_PANEL_ROWS[14]
    row15_right = "".join(ch for ch in TABLEAU_ROWS[14] if "A" <= ch <= "Z")
    for src in (row15_left, row15_right):
        for wlen in (4, 5, 6, 7, 8, 10, 12, 14):
            for st in range(len(src) - wlen + 1):
                seg = src[st : st + wlen]
                add(seg)
                add(std_to_kry(seg))
                add(kry_to_std(seg))

    # 3. All unique English words (length 4..16) from K1-K3 readable plaintexts (+ STD<->KRY conversions)
    payload = build_k123_payload()
    for sec in ("k1", "k2", "k3"):
        for word in re.findall(r"[A-Z]+", payload[sec]["readable_plaintext"].upper()):
            add(word)
            add(std_to_kry(word))
            add(kry_to_std(word))

    # 4. Prefix/suffix windows of K1, K2, K3 plaintexts & ciphertexts
    for stream in (decrypt_k1(), decrypt_k2(), decrypt_k3_steps()["plaintext"], CIPHER_PANEL_ROWS[0], CIPHER_PANEL_ROWS[24][:26]):
        clean = "".join(ch for ch in stream if "A" <= ch <= "Z")
        for wlen in (4, 5, 6, 7, 8, 10, 12):
            add(clean[:wlen])
            add(clean[-wlen:])

    return out


def build_sculpture_digit_seeds() -> list[str]:
    """Build deterministic Base-10 digit seeds (length 5..16) from sculpture coordinates, dates, & counts."""
    raw = [
        "19901103", "19891109", "19881989", "19861989", "19221126",
        "385765", "77844", "3857065", "770844", "38576577844",
        "15457", "1545732", "225625", "2256251728", "57116", "57115",
        "5711611", "5711511", "434434", "869867", "173597", "1424428",
        "2414842", "250417", "240118", "24011812", "1118251620",
        "040507", "02250625", "150415051507", "313131", "04313131",
    ]
    seen: set[str] = set()
    out: list[str] = []
    for s in raw:
        for cand in (s, s[::-1]):
            if 5 <= len(cand) <= 20 and cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


def chain_step_26_py(a_ch: str, b_ch: str, rule_nm: str) -> str:
    a = ord(a_ch) - 65
    b = ord(b_ch) - 65
    if rule_nm == "NL_STD_to_KRY_sum":
        return KRYPTOS_ALPHABET[(a + b) % 26]
    if rule_nm == "NL_STD_scan_KRY_diff1":
        return STD_ALPHABET[(KRYPTOS_ALPHABET.index(b_ch) - a) % 26]
    if rule_nm == "NL_STD_scan_KRY_diff2":
        return STD_ALPHABET[(KRYPTOS_ALPHABET.index(a_ch) - b) % 26]
    if rule_nm == "NL_KRY_to_STD_sum":
        return STD_ALPHABET[(KRYPTOS_ALPHABET.index(a_ch) + KRYPTOS_ALPHABET.index(b_ch)) % 26]
    if rule_nm == "NL_ExtraL_sum":
        sh = 5 if a == 13 else 4
        return KRYPTOS_ALPHABET[(a + sh + b) % 26]
    if rule_nm == "NL_ExtraL_scan":
        sh = 5 if a == 13 else 4
        row = [KRYPTOS_ALPHABET[(a + sh + c) % 26] for c in range(26)]
        return STD_ALPHABET[row.index(b_ch)]
    if rule_nm == "LIN_STD_sum":
        return STD_ALPHABET[(a + b) % 26]
    if rule_nm == "LIN_STD_diff":
        return STD_ALPHABET[(b - a) % 26]
    raise ValueError(rule_nm)


def expand_chain26_py(seed: str, rule_nm: str) -> str:
    l = len(seed)
    buf = list(seed)
    for t in range(l, N):
        buf.append(chain_step_26_py(buf[t - l], buf[t - l + 1], rule_nm))
    return "".join(buf[:N])


def expand_chain10_py(seed_digits: str) -> list[int]:
    l = len(seed_digits)
    buf = [int(ch) for ch in seed_digits]
    for t in range(l, N):
        buf.append((buf[t - l] + buf[t - l + 1]) % 10)
    return buf[:N]


def enc_with_keystream_py(text: str, key_vals: str | list[int], model_desc: str, base: int) -> str:
    ac_nm, ap_nm, ak_nm, s_nm = model_desc.split("_")
    ac = KRYPTOS_ALPHABET if ac_nm == "KRY" else STD_ALPHABET
    ap = KRYPTOS_ALPHABET if ap_nm == "KRY" else STD_ALPHABET
    ak = KRYPTOS_ALPHABET if ak_nm == "KRY" else STD_ALPHABET
    sp = 1 if s_nm == "Vig" else -1
    out: list[str] = []
    for i, ch in enumerate(text):
        p_idx = ap.index(ch)
        if base == 10:
            assert isinstance(key_vals, list)
            k_idx = key_vals[i]
        else:
            assert isinstance(key_vals, str)
            k_idx = ak.index(key_vals[i])
        out.append(ac[(sp * p_idx + k_idx) % 26])
    return "".join(out)


def verify_witness_97_py(
    w: dict[str, Any],
    ct_expected: str,
    routes_map: dict[str, tuple[int, ...]],
) -> None:
    """Independent pure-Python 97-char forward re-encryption verifier for H304 witnesses."""
    pt = w["pt"]
    assert check_cribs(pt) == (24, 24), f"Witness crib mismatch: {pt}"
    rt_nm = w["desc"].rsplit("/rt=", 1)[1]
    rt = routes_map[rt_nm]
    kv = dict(seg.split("=", 1) for seg in w["key_spec"].split(";"))
    base = int(kv["base"])
    rule = kv["rule"]
    seed = kv["seed"]
    model = kv["model"]
    order = kv["order"]

    key_stream: str | list[int] = expand_chain10_py(seed) if base == 10 else expand_chain26_py(seed, rule)
    if order == "SubTrans":
        re_ct = apply_route_py(enc_with_keystream_py(pt, key_stream, model, base), rt)
    else:
        re_ct = enc_with_keystream_py(apply_route_py(pt, rt), key_stream, model, base)
    assert re_ct == ct_expected, f"97-char re-encryption mismatch for {w['family']} ({w['desc']})"


def build_positive_controls(
    windows: list[str],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 97)
    positives: list[dict[str, Any]] = []

    def pick_route(prefix: str) -> tuple[str, tuple[int, ...]]:
        cands = [(nm, rt) for nm, rt in routes_list if nm.startswith(prefix)]
        return rng.choice(cands)

    # 1. `YARL`-converted `XKLE` (`L=4`) Nonlinear `NL_STD_to_KRY_sum` (`SubTrans`)
    pt1 = make_cribbed_english_97(windows, 0)
    r1_nm, r1 = pick_route("col_w7_")
    k1 = expand_chain26_py("XKLE", "NL_STD_to_KRY_sum")
    ct1 = apply_route_py(enc_with_keystream_py(pt1, k1, "KRY_KRY_STD_Vig", 26), r1)
    positives.append({"id": "pos_A1_nl_std2kry_XKLE_sub_trans", "kind": "A_nl", "pt": pt1, "ct": ct1, "route": r1_nm})

    # 2. Completely RANDOM Unknown `L=7` Seed Nonlinear `NL_STD_to_KRY_sum` (`SubTrans`, also tests BC->ENE holdout!)
    pt2 = make_cribbed_english_97(windows, 1)
    r2_nm, r2 = pick_route("amsco_w5_")
    seed2 = "".join(rng.choice(string.ascii_uppercase) for _ in range(7))
    k2 = expand_chain26_py(seed2, "NL_STD_to_KRY_sum")
    ct2 = apply_route_py(enc_with_keystream_py(pt2, k2, "KRY_STD_KRY_Beau", 26), r2)
    positives.append({"id": "pos_A2_nl_randL7_sub_trans_holdout", "kind": "A_hold", "pt": pt2, "ct": ct2, "route": r2_nm})

    # 3. Completely RANDOM Unknown `L=11` Seed Nonlinear `NL_STD_scan_KRY_diff1` (`SubTrans`)
    pt3 = make_cribbed_english_97(windows, 2)
    r3_nm, r3 = pick_route("kwcol_")
    seed3 = "".join(rng.choice(string.ascii_uppercase) for _ in range(11))
    k3 = expand_chain26_py(seed3, "NL_STD_scan_KRY_diff1")
    ct3 = apply_route_py(enc_with_keystream_py(pt3, k3, "STD_KRY_STD_Vig", 26), r3)
    positives.append({"id": "pos_A3_nl_scan_randL11_sub_trans", "kind": "A_nl", "pt": pt3, "ct": ct3, "route": r3_nm})

    # 4. Physical Row-N `Extra-L` Tableau Chain-Addition (`L=5`, random seed, `SubTrans`, also tests Extra-L back-DFS!)
    pt4 = make_cribbed_english_97(windows, 3)
    r4_nm, r4 = pick_route("spiral_")
    seed4 = "".join(rng.choice(string.ascii_uppercase) for _ in range(5))
    k4 = expand_chain26_py(seed4, "NL_ExtraL_sum")
    ct4 = apply_route_py(enc_with_keystream_py(pt4, k4, "KRY_KRY_KRY_Vig", 26), r4)
    positives.append({"id": "pos_A4_nl_extral_randL5_sub_trans", "kind": "A_nl", "pt": pt4, "ct": ct4, "route": r4_nm})

    # 5. Linear `L=9` Random Unknown Seed (`LIN_STD_sum`, `SubTrans`)
    pt5 = make_cribbed_english_97(windows, 4)
    r5_nm, r5 = pick_route("col_w8_")
    seed5 = "".join(rng.choice(string.ascii_uppercase) for _ in range(9))
    k5 = expand_chain26_py(seed5, "LIN_STD_sum")
    ct5 = apply_route_py(enc_with_keystream_py(pt5, k5, "KRY_KRY_KRY_Beau", 26), r5)
    positives.append({"id": "pos_A5_lin_randL9_sub_trans", "kind": "A_lin", "pt": pt5, "ct": ct5, "route": r5_nm})

    # 6. `YAR` (`L=3`) Nonlinear `NL_STD_to_KRY_sum` in `Trans -> ChainKey` (`TransSub`, exhaustive 26^3!)
    pt6 = make_cribbed_english_97(windows, 5)
    r6_nm, r6 = pick_route("rail_")
    k6 = expand_chain26_py("YAR", "NL_STD_to_KRY_sum")
    ct6 = enc_with_keystream_py(apply_route_py(pt6, r6), k6, "KRY_KRY_STD_Vig", 26)
    positives.append({"id": "pos_B1_trans_sub_YAR_nl", "kind": "B_short", "pt": pt6, "ct": ct6, "route": r6_nm})

    # 7. `CHBR` (`L=4`, Cyrillic-Projector KRY->STD of `YARL`) Nonlinear `NL_ExtraL_scan` in `Trans -> ChainKey`!
    pt7 = make_cribbed_english_97(windows, 6)
    r7_nm, r7 = pick_route("mysz_")
    k7 = expand_chain26_py("CHBR", "NL_ExtraL_scan")
    ct7 = enc_with_keystream_py(apply_route_py(pt7, r7), k7, "STD_STD_KRY_Beau", 26)
    positives.append({"id": "pos_B2_trans_sub_CHBR_extral_scan", "kind": "B_anom", "pt": pt7, "ct": ct7, "route": r7_nm})

    # 8. Long Seed `EASTNORTHEASTBERLIN`? Wait: `PALIMPSESTABSCISSA` (`L=18`? Let's use `WELTZEITUHR` `L=11` in `TransSub` and `ALEXANDERPLATZ` `L=14` in `SubTrans`!)
    pt8 = make_cribbed_english_97(windows, 7)
    r8_nm, r8 = pick_route("col_w6_")
    k8 = expand_chain26_py("ALEXANDERPLATZ", "NL_KRY_to_STD_sum")
    ct8 = apply_route_py(enc_with_keystream_py(pt8, k8, "KRY_STD_STD_Vig", 26), r8)
    positives.append({"id": "pos_B3_longL14_ALEXANDERPLATZ_sub_trans", "kind": "B_anom", "pt": pt8, "ct": ct8, "route": r8_nm})

    # 9. Base-10 mod-10 Digit Chain-Addition with RANDOM 8-Digit Seed (`SubTrans`)
    pt9 = make_cribbed_english_97(windows, 8)
    r9_nm, r9 = pick_route("col_w7_")
    seed9 = "".join(str(rng.randrange(10)) for _ in range(8))
    k9 = expand_chain10_py(seed9)
    ct9 = apply_route_py(enc_with_keystream_py(pt9, k9, "KRY_KRY_STD_Vig", 10), r9)
    positives.append({"id": "pos_C1_base10_randL8_sub_trans", "kind": "C_sub", "pt": pt9, "ct": ct9, "route": r9_nm})

    # 10. Base-10 mod-10 Digit Chain-Addition with Sculpture Coordinate `385765` (`L=6`, `TransSub`)
    pt10 = make_cribbed_english_97(windows, 9)
    r10_nm, r10 = pick_route("row_")
    k10 = expand_chain10_py("385765")
    ct10 = enc_with_keystream_py(apply_route_py(pt10, r10), k10, "KRY_KRY_STD_Beau", 10)
    positives.append({"id": "pos_C2_base10_385765_trans_sub", "kind": "C_trans", "pt": pt10, "ct": ct10, "route": r10_nm})

    return positives


def build_negative_shuffles() -> list[dict[str, str]]:
    rng = random.Random(SEED + 404)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("tableau_chain_solver.exe" if os.name == "nt" else "tableau_chain_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H304: Sculpture-Tableau Non-Linear & Linear Chain-Addition Key Expansion x 105,982 Routes ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _ = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        alpha_seeds = build_sculpture_anomaly_alpha_seeds()
        digit_seeds = build_sculpture_digit_seeds()
        sa_path = work_dir / "seeds_alpha.txt"
        sd_path = work_dir / "seeds_digit.txt"
        sa_path.write_text("\n".join(alpha_seeds) + "\n", encoding="utf-8")
        sd_path.write_text("\n".join(digit_seeds) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, routes_list)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(
            f"[1/2] Built {len(alpha_seeds)} sculpture/anomaly alpha seeds (L=4..20), "
            f"{len(digit_seeds)} sculpture digit seeds, {len(positives)} positive controls, and {len(routes_list):,} routes"
        )
        print("[2/2] Compiling & running Rust exact Tableau-Chain-Addition / Base-10 Gromark engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--seeds_alpha", str(sa_path),
            "--seeds_digit", str(sd_path),
            "--lm", str(lm_path),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

        raw = json.loads(raw_out.read_text(encoding="utf-8"))
        jmap = {j["id"]: j for j in raw["jobs"]}

        k4_res = jmap["K4"]
        sh_res = [jmap[s["id"]] for s in shuffles]

        routes_map = dict(routes_list)
        for wk in ("best_a", "best_b", "best_c"):
            if k4_res[wk] is not None:
                verify_witness_97_py(k4_res[wk], K4_CIPHERTEXT, routes_map)

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kd = pos["kind"]
            if kd == "A_nl":
                detected = jr["a_sub_trans_nl_L2_13_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "A_hold":
                detected = jr["a_sub_trans_nl_L2_13_hits"] > 0 and jr["a_holdout_L2_7_best_ene"] == 13
                best_w = jr["best_a"]
            elif kd == "A_lin":
                detected = jr["a_sub_trans_lin_L2_13_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "B_short":
                detected = jr["b_trans_sub_short_all26_2_3_hits"] > 0
                best_w = jr["best_b"]
            elif kd == "B_anom":
                detected = jr["b_anomaly_bank_both_orders_hits"] > 0
                best_w = jr["best_b"]
            elif kd == "C_sub":
                detected = jr["c_base10_sub_trans_L2_13_hits"] > 0
                best_w = jr["best_c"]
            else:
                detected = jr["c_base10_trans_sub_hits"] > 0
                best_w = jr["best_c"]

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert best_w is not None
            verify_witness_97_py(best_w, pos["ct"], routes_map)
            exact_97 = best_w["pt"] == pos["pt"]
            pos_reports.append({
                "id": pos["id"],
                "kind": kd,
                "detected": detected,
                "exact_97_recovered": exact_97,
                "holdout_ene_hits": jr["a_holdout_L2_7_best_ene"] if kd == "A_hold" else None,
                "best_witness": best_w,
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H304",
            "title": "Exact Verification of Sculpture-Tableau Non-Linear & Linear Chain-Addition Key Expansion (Tableau-Gromark) x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_key_bank": raw["n_key_bank"],
            "n_alpha_long_seeds": raw["n_alpha_long_seeds"],
            "n_digit_long_seeds": raw["n_digit_long_seeds"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a_sub_trans_nl_L2_13_hits": [s["a_sub_trans_nl_L2_13_hits"] for s in sh_res],
                "a_sub_trans_lin_L2_13_hits": [s["a_sub_trans_lin_L2_13_hits"] for s in sh_res],
                "a_holdout_L2_7_best_ene": [s["a_holdout_L2_7_best_ene"] for s in sh_res],
                "b_trans_sub_short_all26_2_3_hits": [s["b_trans_sub_short_all26_2_3_hits"] for s in sh_res],
                "b_anomaly_bank_both_orders_hits": [s["b_anomaly_bank_both_orders_hits"] for s in sh_res],
                "c_base10_sub_trans_L2_13_hits": [s["c_base10_sub_trans_L2_13_hits"] for s in sh_res],
                "c_base10_trans_sub_hits": [s["c_base10_trans_sub_hits"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H304 K4 Summary ===")
        print(
            f"  Part A (ChainKey -> Trans ALL 26^L Seeds L=2..13): Nonlinear(6 rules)={k4_res['a_sub_trans_nl_L2_13_hits']}, "
            f"Linear(2 rules)={k4_res['a_sub_trans_lin_L2_13_hits']} | Holdout(L=2..7) ENE={k4_res['a_holdout_L2_7_best_ene']}/13"
        )
        print(
            f"  Part B (Trans -> ChainKey ALL 26^2+26^3 + {raw['n_alpha_long_seeds']} Anomaly Seeds): "
            f"Short(2..3)={k4_res['b_trans_sub_short_all26_2_3_hits']}, AnomalyBank={k4_res['b_anomaly_bank_both_orders_hits']}"
        )
        print(
            f"  Part C (Base-10 mod-10 Gromark): SubTrans(ALL 10^L L=2..13)={k4_res['c_base10_sub_trans_L2_13_hits']}, "
            f"TransSub(11,100+Coords)={k4_res['c_base10_trans_sub_hits']}"
        )
        print(
            f"  Positive controls detected & 97-char re-encrypted: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}, "
            f"exact 97/97 PT recovered: {sum(1 for r in pos_reports if r['exact_97_recovered'])}/{len(pos_reports)}"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "tableau_chain_solver.exe", "tableau_chain_solver", "tableau_chain_solver.pdb",
            "raw_out.json", "jobs.tsv", "seeds_alpha.txt", "seeds_digit.txt", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
