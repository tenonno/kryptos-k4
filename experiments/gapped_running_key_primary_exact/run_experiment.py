"""H300: Exact Zero-False-Negative Verification of Gapped / Interrupted Primary-Source Running Keys:
  - Builds / caches 41 K4-linked primary-source streams (~2.7M chars total; ~81k high-priority core chars)
    strictly inside `%LOCALAPPDATA%\\Temp\\k4_h293_gapped_rk_work\\corpus_cache` (zero writes to other git folders):
      1. Sculpture 7 streams + K0 Morse 5 cyclic-2x variants (12 streams)
      2. Howard Carter, The Tomb of Tut.Ankh.Amen Vols. I, II, III (7 streams incl. Vol. I Ch. V Finding of the Tomb)
      3. Griffith Institute 14 Carter & Mace Excavation Journals & Diaries + concatenated stream (15 streams)
      4. Berlin 7 historical speeches & 1989 press-conference transcripts (7 streams)
  - Part A (`RK -> Trans` O(1) First-Difference Hash-Join):
      ALL 105,982 transposition routes x ALL 32 `{STD, KRYPTOS}^3 x 4 signs` x ALL 26 constant indicator shifts
      `d in Z_26` (= 832 shift-equations) x BOTH key directions (`fwd/rev`) x UNBOUNDED inter-crib gap
      `\\Delta in (-\\infty, +\\infty)` (catches any word/clause/line/paragraph skip or 2-document split key!).
  - Part B (`Trans -> RK` & Non-Contiguous Position Maps):
      * B1: 92 canonical maps + extended non-92 `Trans -> RK` classical maps x 832 models x unbounded `\\Delta`.
      * B2: 92 canonical maps x 832 models x simultaneous intra-crib typo tolerance (`ENE >= 12/13` AND `BC >= 10/11`)
            across wide word/line/paragraph gaps `\\Delta in [-256, +256]`.
  - Part C (Arbitrary Unknown `26!` Shared Alphabet `A in S_26` x 26 Shifts x `{Vig, Beau, Var}` x 92 Maps):
      40 non-zero word/phrase & panel-line jumps `\\Delta in ([-16..+16] \\ {0}) U {+-24, +-30, +-31, +-62}`
      across the 22 high-priority core primary streams (`UNKNOWN = 0`).
"""

from __future__ import annotations

import html
import json
import os
import random
import re
import string
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.ciphers import quagmire3_decrypt  # noqa: E402
from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.k123 import K2_CIPHERTEXT_RAW, K2_KEY, decrypt_k1, decrypt_k2, decrypt_k3_steps  # noqa: E402
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from k4.stats import index_of_coincidence  # noqa: E402

from experiments.berlin_docs_rk.prepare_corpus import (  # noqa: E402
    JFK_API,
    SOURCES as BERLIN_SOURCES,
    alpha as berlin_alpha,
    fetch as berlin_fetch,
    plain as berlin_plain,
)
from experiments.carter_journals_rk.prepare_corpus import (  # noqa: E402
    BASE as JOURNAL_BASE,
    PAGES as JOURNAL_PAGES,
    body as journal_body,
)
from experiments.carter_vol23_rk.prepare_corpus import (  # noqa: E402
    SCANS as VOL23_SCANS,
    clean_lines as vol23_clean_lines,
    to_alpha as vol23_to_alpha,
)
from experiments.carter_volume_rk.prepare_corpus import (  # noqa: E402
    build_whole_volume_clean,
    ensure_sources as ensure_vol1_sources,
    normalize_to_alpha,
)
from experiments.k0_morse_exact.run_experiment import K0_BASE_STRINGS  # noqa: E402
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)
from experiments.sculpture_text_rk.run_experiment import (  # noqa: E402
    TABLEAU_ROWS,
    by_columns,
    letters,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122293
N_SHUFFLES = 10


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h293_gapped_rk_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


# ── Build / Cache All 41 Primary-Source Streams Strictly Outside Git Repo ──

def prepare_all_primary_streams(cache_root: Path) -> list[dict[str, Any]]:
    """Return list of `{"name": str, "group": str, "part_c_core": bool, "path": Path, "text": str}`."""
    alpha_out = cache_root / "alpha_streams"
    alpha_out.mkdir(parents=True, exist_ok=True)
    streams: list[dict[str, Any]] = []

    def add_stream(name: str, group: str, part_c_core: bool, text: str) -> None:
        clean = "".join(ch for ch in text if "A" <= ch <= "Z")
        assert len(clean) >= N, f"Stream {name} shorter than 97 chars ({len(clean)})"
        p = alpha_out / f"{name}.alpha"
        if not p.exists() or p.read_text(encoding="ascii") != clean:
            p.write_text(clean, encoding="ascii")
        streams.append({
            "name": name,
            "group": group,
            "part_c_core": part_c_core,
            "path": p,
            "text": clean,
        })

    # 1. Sculpture 7 streams + K0 Morse 5 cyclic-2x streams (12 streams, all `part_c_core = True`)
    k1, k2, k3 = decrypt_k1(), decrypt_k2(), decrypt_k3_steps()["plaintext"]
    ct2 = K2_CIPHERTEXT_RAW.replace("?", "")
    k2_int = quagmire3_decrypt(ct2[:-8] + "S" + ct2[-8:], K2_KEY, KRYPTOS_ALPHABET)
    assert k2_int.endswith("XLAYERTWO")
    sculp_map = {
        "sculp_left_rows": letters("".join(CIPHER_PANEL_ROWS)),
        "sculp_left_cols": letters(by_columns(CIPHER_PANEL_ROWS)),
        "sculp_right_rows": letters("".join(TABLEAU_ROWS)),
        "sculp_right_cols": letters(by_columns(TABLEAU_ROWS)),
        "sculp_screen_rows": letters("".join(l + r for l, r in zip(CIPHER_PANEL_ROWS, TABLEAU_ROWS))),
        "sculp_k123_pt_carved": k1 + k2 + k3,
        "sculp_k123_pt_intended": k1 + k2_int + k3,
    }
    for nm, txt in sculp_map.items():
        add_stream(nm, "sculpture", True, txt)

    for nm, txt in K0_BASE_STRINGS.items():
        # 2x cyclic wrap (160..224 chars) matching H114 so 97-char + gapped windows fit
        add_stream(f"{nm}_2x", "k0_morse", True, txt + txt)

    # 2. Berlin 7 documents (all `part_c_core = True`)
    b_raw = cache_root / "berlin_raw"
    b_raw.mkdir(parents=True, exist_ok=True)
    bodies: dict[str, str] = {}
    for name, (url, start_m, end_m) in BERLIN_SOURCES.items():
        rp = b_raw / f"{name}.raw"
        if not rp.exists():
            rp.write_bytes(berlin_fetch(url))
        t = berlin_plain(rp.read_bytes().decode("utf-8", errors="replace"))
        i_s, j_e = t.index(start_m), t.index(end_m) + len(end_m)
        bodies[name] = t[i_s:j_e]

    jfk_p = b_raw / "kennedy_1963.json"
    if not jfk_p.exists():
        jfk_p.write_bytes(berlin_fetch(JFK_API))
    h_jfk = json.loads(jfk_p.read_bytes())["parse"]["text"]["*"]
    ps = [berlin_plain(p).strip() for p in re.findall(r"<p>(.*?)</p>", h_jfk, re.S)]
    ps = [
        p for p in ps
        if p and not p.startswith("Public domain") and "public domain" not in p.lower() and "U.S.C" not in p
    ]
    bodies["kennedy_1963"] = " ".join(ps)
    quotes = re.findall(r'"([^"]+)"', bodies["schabowski_de_1989"])
    bodies["schabowski_note_de_1989"] = " ".join(quotes)

    for name, btxt in bodies.items():
        variants = ["plain"] + (["digraph"] if "_de_1989" in name else [])
        for v in variants:
            key = f"berlin_{name}" if v == "plain" else f"berlin_{name}_umlaut_digraph"
            add_stream(key, "berlin_docs", True, berlin_alpha(btxt, v))

    # 3. Griffith Institute 14 Carter & Mace Excavation Journals + Concat (15 streams; Season 1 breach = core)
    j_raw = cache_root / "journals_raw"
    j_raw.mkdir(parents=True, exist_ok=True)
    j_alphas: list[str] = []
    for page in JOURNAL_PAGES:
        name = page.replace("/", "_").replace(".html", "")
        hp = j_raw / f"{name}.html"
        if not hp.exists():
            req = urllib.request.Request(JOURNAL_BASE + page, headers={"User-Agent": "Mozilla/5.0"})
            hp.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        txt = journal_body(hp.read_bytes().decode("utf-8", errors="replace"))
        al = re.sub(r"[^A-Z]", "", txt.upper())
        j_alphas.append(al)
        is_s1_core = name in ("season-1_journal", "season-1_diary")
        add_stream(f"journal_{name}", "carter_journals", is_s1_core, al)
    add_stream("journal_all_concat", "carter_journals", False, "".join(j_alphas))

    # 4. Carter Vol. I (1923 Doran XML clean + Ch. V Finding of the Tomb + Doran raw + Cassell 1923 UK clean)
    v1_cache = cache_root / "vol1_raw"
    v1_paths = ensure_vol1_sources(v1_cache, skip_download=False)
    v1_clean, _line_idx, v1_meta = build_whole_volume_clean(
        v1_paths["tomboftutankhame00cart_1_djvu.xml"],
        v1_paths["tomboftutankhame00cart_1_page_numbers.json"],
    )
    add_stream("carter_vol1_doran_clean", "carter_vol1", False, v1_clean)
    for sec in v1_meta["sections"]:
        if "Chapter V:" in sec["section"]:
            ch5_txt = v1_clean[sec["start"] : sec["end"]]
            add_stream("carter_vol1_ch5_finding_tomb", "carter_vol1", True, ch5_txt)
            break
    v1_raw_txt = normalize_to_alpha(
        v1_paths["tomboftutankhame00cart_1_djvu.txt"].read_text(encoding="utf-8", errors="replace")
    )
    add_stream("carter_vol1_doran_raw", "carter_vol1", False, v1_raw_txt)
    v1_uk_txt = vol23_to_alpha(
        vol23_clean_lines(v1_paths["17094_djvu.txt"].read_text(encoding="utf-8", errors="replace"))
    )
    add_stream("carter_vol1_cassell_clean", "carter_vol1", False, v1_uk_txt)

    # 5. Carter Vols. II (1927 Doran & Cassell) & III (1933 Cassell ignca)
    v23_cache = cache_root / "vol23_raw"
    v23_cache.mkdir(parents=True, exist_ok=True)
    for scan_nm in ("vol2_doran_1927", "vol2_cassell_1927", "vol3_cassell_1933_ignca"):
        ident, fname = VOL23_SCANS[scan_nm]
        rp = v23_cache / f"{scan_nm}.djvu.txt"
        if not rp.exists():
            url = f"https://archive.org/download/{ident}/{fname}"
            req = urllib.request.Request(url, headers={"User-Agent": "K4-Research-Audit/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                rp.write_bytes(r.read())
        txt = rp.read_bytes().decode("utf-8", errors="replace")
        add_stream(f"carter_{scan_nm}_clean", "carter_vol23", False, vol23_to_alpha(vol23_clean_lines(txt)))

    return streams


# ── Build Extended Non-Contiguous Position Maps (92 Canonical + Extended `Trans -> RK` Templates) ──

def build_extended_maps_tsv(
    out_tsv: Path,
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> tuple[int, int]:
    """Write `id \\t is_canon92 \\t label \\t c97 \\t k97` covering all 92 canonical maps +
       deduplicated classical non-92 `Trans -> RK` (`fwd` & `rev` key) templates."""
    maps_92_path = ROOT / "experiments" / "gutenberg_rk" / "maps_92_full.tsv"
    lines_out: list[str] = []
    seen_24: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    all_maps_meta: list[dict[str, Any]] = []

    for line in maps_92_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        mid_s, label, c97_s, k97_s = s.split("\t")
        c97 = [int(x) for x in c97_s.split(",")]
        k97 = [int(x) for x in k97_s.split(",")]
        sig24 = (tuple(c97[21:34] + c97[63:74]), tuple(k97[21:34] + k97[63:74]))
        seen_24.add(sig24)
        mid = int(mid_s)
        lines_out.append(f"{mid}\t1\t{label}\t{c97_s}\t{k97_s}")
        all_maps_meta.append({"id": mid, "canon92": True, "label": label, "c97": c97, "k97": k97})

    n_canon = len(all_maps_meta)
    assert n_canon == 92

    # Select classical non-92 routes for `Trans -> RK` (`c_pos[u] = rt[u]`, `k_pos[u] = rt[u]` or `96 - rt[u]`):
    # - small columnar `col_w2..col_w4` (`64`), keyworded wide columnar `kwcol_` (`910`),
    #   grid spiral/diag/boustro (`spiral_`, `diag_`, `boustro_`), keyworded AMSCO (`amsco_kw_`),
    #   and Rail Fence (`railfence_r` step 1).
    next_id = n_canon
    for nm, rt in routes_list:
        take = (
            nm.startswith(("col_w2_", "col_w3_", "col_w4_", "kwcol_", "spiral_", "boustro_", "diag_", "amsco_kw_"))
            or (nm.startswith("railfence_") and "_off0" in nm)
        )
        if not take:
            continue
        c97 = list(rt)
        for rev_tag, k97 in (("fwd", c97), ("rev", [N - 1 - z for z in c97])):
            sig24 = (tuple(c97[21:34] + c97[63:74]), tuple(k97[21:34] + k97[63:74]))
            if sig24 in seen_24:
                continue
            seen_24.add(sig24)
            c_s = ",".join(str(x) for x in c97)
            k_s = ",".join(str(x) for x in k97)
            lbl = f"ext_trans_rk/{nm}/{rev_tag}"
            lines_out.append(f"{next_id}\t0\t{lbl}\t{c_s}\t{k_s}")
            all_maps_meta.append({"id": next_id, "canon92": False, "label": lbl, "c97": c97, "k97": k97})
            next_id += 1
            if next_id >= 92 + 560:
                break
        if next_id >= 92 + 560:
            break

    out_tsv.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return n_canon, len(all_maps_meta)


# ── Pure-Python Independent 97-Char Gapped Running-Key Forward Encryption & Verification ──

ALPHAS_PY = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
SIGNS_PY = [(1, 1), (-1, 1), (1, -1), (-1, -1)]


def model32_meta_py(model_id: int) -> tuple[str, str, str, int, int]:
    rem = model_id
    sp, sk = SIGNS_PY[rem % 4]
    rem //= 4
    ak = "KRY" if (rem % 2) == 1 else "STD"
    rem //= 2
    ap = "KRY" if (rem % 2) == 1 else "STD"
    rem //= 2
    ac = "KRY" if (rem % 2) == 1 else "STD"
    return ac, ap, ak, sp, sk


def enc_char_model32_py(p_ch: str, k_ch: str, model_id: int, d_prime: int) -> str:
    """Exact forward encryption inverse to `Model32::dec_p` in `solver.rs`:
       `r_K(K) == sk * r_C(C) - (sk * sp) * r_P(P) + d_prime (mod 26)`
       => `sk * r_C(C) == r_K(K) + (sk * sp) * r_P(P) - d_prime (mod 26)`
       => `r_C(C) == sk * (r_K(K) + (sk * sp) * r_P(P) - d_prime) (mod 26)`!"""
    ac, ap, ak, sp, sk = model32_meta_py(model_id)
    rp = ALPHAS_PY[ap].index(p_ch)
    rk = ALPHAS_PY[ak].index(k_ch)
    rc = (sk * (rk + (sk * sp) * rp - d_prime)) % 26
    return ALPHAS_PY[ac][rc]


def dec_char_model32_py(c_ch: str, k_ch: str, model_id: int, d_prime: int) -> str:
    ac, ap, ak, sp, sk = model32_meta_py(model_id)
    rc = ALPHAS_PY[ac].index(c_ch)
    rk = ALPHAS_PY[ak].index(k_ch)
    rp = ((sk * sp) * (sk * rc - rk + d_prime)) % 26
    return ALPHAS_PY[ap][rp]


def make_cribbed_english_97(windows: list[str], idx: int) -> str:
    base = list(windows[idx % len(windows)][:N])
    base[21:34] = list("EASTNORTHEAST")
    base[63:74] = list("BERLINCLOCK")
    s = "".join(base)
    assert check_cribs(s) == (24, 24)
    return s


def build_positive_controls(
    windows: list[str],
    streams: list[dict[str, Any]],
    routes_list: list[tuple[str, tuple[int, ...]]],
    maps_tsv: Path,
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 93)
    st_by_name = {s["name"]: s["text"] for s in streams}

    # Parse maps
    maps_all: list[dict[str, Any]] = []
    for line in maps_tsv.read_text(encoding="utf-8").splitlines():
        cols = line.strip().split("\t")
        maps_all.append({
            "id": int(cols[0]),
            "canon92": cols[1] == "1",
            "label": cols[2],
            "c97": [int(x) for x in cols[3].split(",")],
            "k97": [int(x) for x in cols[4].split(",")],
        })

    positives: list[dict[str, Any]] = []

    # ---- 4 Part A (`RK -> Trans`) Positive Controls ----
    def make_part_a_pos(
        pid: str,
        win_i: int,
        route_prefix: str,
        model_id: int,
        d_prime: int,
        st1_nm: str,
        off_ene: int,
        rev1: bool,
        st2_nm: str,
        off_bc: int,
        rev2: bool,
        u_split: int = 48,
    ) -> dict[str, Any]:
        pt = make_cribbed_english_97(windows, win_i)
        cand_rts = [(i, nm, rt) for i, (nm, rt) in enumerate(routes_list) if nm.startswith(route_prefix)]
        r_id, r_nm, rt = rng.choice(cand_rts)
        t1, t2 = st_by_name[st1_nm], st_by_name[st2_nm]
        ct_arr = [""] * N
        for u in range(N):
            if u < u_split:
                k_idx = (off_ene + (u - 21)) if not rev1 else (off_ene + 12 - (u - 21))
                k_ch = t1[k_idx]
            else:
                k_idx = (off_bc + (u - 63)) if not rev2 else (off_bc + 10 - (u - 63))
                k_ch = t2[k_idx]
            c_ch = enc_char_model32_py(pt[u], k_ch, model_id, d_prime)
            assert dec_char_model32_py(c_ch, k_ch, model_id, d_prime) == pt[u]
            ct_arr[rt[u]] = c_ch
        ct = "".join(ct_arr)
        assert len(ct) == N
        return {
            "id": pid,
            "target_part": "A",
            "run_part_c": False,
            "pt": pt,
            "ct": ct,
            "meta": {"route": r_nm, "model_id": model_id, "d_prime": d_prime, "st1": st1_nm, "off_ene": off_ene, "st2": st2_nm, "off_bc": off_bc},
        }

    # A1: Carter Vol. I Ch. V + literal physical Kryptos border->body lookup (`C:KRY, P:STD, K:STD, Vig` = model 16) + d'=7 + 9-char word skip!
    positives.append(make_part_a_pos(
        "pos_A1_vol1_kwcol_d7_gap9", 0, "col_w7_", 16, 7,
        "carter_vol1_ch5_finding_tomb", 1200, False,
        "carter_vol1_ch5_finding_tomb", 1200 + 42 + 9, False,
    ))
    # A2: Reagan 1987 Berlin speech + AMSCO + d'=19 + `-18`-char repeated clause!
    positives.append(make_part_a_pos(
        "pos_A2_berlin_amsco_d19_gap_neg18", 1, "amsco_w5_", 13, 19,
        "berlin_reagan_1987", 1500, False,
        "berlin_reagan_1987", 1500 + 42 - 18, False,
    ))
    # A3: Carter Season 1 Journal (`rev` key!) + Spiral + d'=11 + `+47`-char line skip!
    s1j_mid = len(st_by_name["journal_season-1_journal"]) // 2
    positives.append(make_part_a_pos(
        "pos_A3_journal_spiral_d11_gap47", 2, "spiral_", 30, 11,
        "journal_season-1_journal", s1j_mid, True,
        "journal_season-1_journal", s1j_mid - 40 - 47, True,
    ))
    # A4: Two-document split running key (first half Carter Vol. I, second half Reagan 1987 Berlin speech!)
    positives.append(make_part_a_pos(
        "pos_A4_twodoc_vol1_plus_reagan", 3, "kwcol_", 4, 23,
        "carter_vol1_doran_clean", 55000, False,
        "berlin_reagan_1987", 2100, False,
    ))

    # ---- 4 Part B (`B1` Extended Non-Contiguous & `B2` Simultaneous 1-Err/Crib + Wide Gap) Controls ----
    def make_part_b_pos(
        pid: str,
        target_part: str,
        win_i: int,
        mp: dict[str, Any],
        model_id: int,
        d_prime: int,
        st_nm: str,
        s_ene: int,
        delta: int,
        inject_intra_crib_typos: bool,
    ) -> dict[str, Any]:
        pt = make_cribbed_english_97(windows, win_i)
        txt = st_by_name[st_nm]
        s_bc = s_ene + delta
        ct_arr = [""] * N
        for u in range(N):
            base_s = s_ene if u < 48 else s_bc
            k_ch = txt[base_s + mp["k97"][u]]
            # Inject 1 key-letter transcription error inside ENE (`u == 26`) and 1 inside BC (`u == 69`)!
            if inject_intra_crib_typos and u in (26, 69):
                k_ch = STD_ALPHABET[(STD_ALPHABET.index(k_ch) + 5) % 26]
            ct_arr[mp["c97"][u]] = enc_char_model32_py(pt[u], k_ch, model_id, d_prime)
        ct = "".join(ct_arr)
        assert len(ct) == N
        return {
            "id": pid,
            "target_part": target_part,
            "run_part_c": False,
            "pt": pt,
            "ct": ct,
            "meta": {"map_id": mp["id"], "model_id": model_id, "d_prime": d_prime, "stream": st_nm, "s_ene": s_ene, "delta": delta, "typos": inject_intra_crib_typos},
        }

    ext_maps = [m for m in maps_all if not m["canon92"]]
    c92_trans_rk = [m for m in maps_all if m["canon92"] and "trans_then_rk" in m["label"]]
    positives.append(make_part_b_pos(
        "pos_B1_extmap_vol2_gap14", "B1", 4, rng.choice(ext_maps), 17, 15,
        "carter_vol2_doran_1927_clean", 40000, 14, False,
    ))
    positives.append(make_part_b_pos(
        "pos_B2_map92_vol3_gap_neg31", "B1", 5, rng.choice(c92_trans_rk), 21, 4,
        "carter_vol3_cassell_1933_ignca_clean", 75000, -31, False,
    ))
    positives.append(make_part_b_pos(
        "pos_B3_1err_each_vol1_gap11", "B2", 6, rng.choice(c92_trans_rk), 16, 9,
        "carter_vol1_doran_clean", 88000, 11, True,
    ))
    positives.append(make_part_b_pos(
        "pos_B4_1err_each_journal_gap_neg42", "B2", 7, rng.choice(c92_trans_rk), 2, 18,
        "journal_season-2_journal", len(st_by_name["journal_season-2_journal"]) // 2, -42, True,
    ))

    # ---- 4 Part C (Arbitrary Unknown `26!` Shared Alphabet `S_26` Gapped Running Key) Controls ----
    def make_part_c_pos(
        pid: str,
        win_i: int,
        mp: dict[str, Any],
        mode: str,
        st_nm: str,
        s_ene: int,
        delta: int,
    ) -> dict[str, Any]:
        pt = make_cribbed_english_97(windows, win_i)
        txt = st_by_name[st_nm]
        alpha_l = list(string.ascii_uppercase)
        rng.shuffle(alpha_l)
        alpha_s = "".join(alpha_l)
        r = {ch: idx for idx, ch in enumerate(alpha_s)}
        d = rng.randrange(26)
        s_bc = s_ene + delta
        ct_arr = [""] * N
        for u in range(N):
            base_s = s_ene if u < 48 else s_bc
            k_ch = txt[base_s + mp["k97"][u]]
            p_ch = pt[u]
            if mode == "vig":
                cv = (r[p_ch] + r[k_ch] + d) % 26
            elif mode == "beau":
                cv = (r[k_ch] - r[p_ch] - d) % 26
            else:
                cv = (r[p_ch] - r[k_ch] - d) % 26
            ct_arr[mp["c97"][u]] = alpha_s[cv]
        ct = "".join(ct_arr)
        assert len(ct) == N
        return {
            "id": pid,
            "target_part": "C",
            "run_part_c": True,
            "pt": pt,
            "ct": ct,
            "meta": {"map_id": mp["id"], "mode": mode, "d": d, "alphabet": alpha_s, "stream": st_nm, "s_ene": s_ene, "delta": delta},
        }

    c92_all = [m for m in maps_all if m["canon92"]]
    positives.append(make_part_c_pos(
        "pos_C1_sculp_s26_gap5", 8, rng.choice(c92_all), "vig",
        "sculp_k123_pt_intended", 210, 5,
    ))
    positives.append(make_part_c_pos(
        "pos_C2_k0_morse_s26_gap_neg12", 9, rng.choice(c92_all), "beau",
        "k0_with_e_actual_2x", 35, -12,
    ))
    positives.append(make_part_c_pos(
        "pos_C3_berlin_s26_gap15", 10, rng.choice(c92_all), "var",
        "berlin_reagan_1987", 3400, 15,
    ))
    positives.append(make_part_c_pos(
        "pos_C4_carter_ch5_s26_gap31", 11, rng.choice(c92_all), "vig",
        "carter_vol1_ch5_finding_tomb", 6100, 31,
    ))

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
    exe = work_dir / ("gapped_rk_solver.exe" if os.name == "nt" else "gapped_rk_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H300: Exact Gapped / Interrupted Primary-Source Running-Key Verification ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _ = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        print("[1/3] Preparing & caching 41 primary-source streams outside git repo...")
        streams = prepare_all_primary_streams(work_dir / "corpus_cache")
        streams_tsv = work_dir / "streams.tsv"
        streams_tsv.write_text(
            "\n".join(f"{s['name']}\t{'1' if s['part_c_core'] else '0'}\t{s['path']}" for s in streams) + "\n",
            encoding="utf-8",
        )

        maps_tsv = work_dir / "maps_ext.tsv"
        n_canon, n_maps_total = build_extended_maps_tsv(maps_tsv, routes_list)

        positives = build_positive_controls(windows, streams, routes_list, maps_tsv)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t1\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{'1' if pos['run_part_c'] else '0'}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t1\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        tot_chars = sum(len(s["text"]) for s in streams)
        core_chars = sum(len(s["text"]) for s in streams if s["part_c_core"])
        print(
            f"  Streams ready: {len(streams)} primary streams ({tot_chars:,} chars total, {core_chars:,} Part-C core chars), "
            f"{len(routes_list):,} Part-A routes, {n_maps_total} Part-B1 maps ({n_canon} canonical + {n_maps_total - n_canon} extended)"
        )

        print("[2/3] Compiling & running Rust exact Gapped Running-Key engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--maps", str(maps_tsv),
            "--streams", str(streams_tsv),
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

        # Verify all 12 positive controls!
        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            tp = pos["target_part"]
            if tp == "A":
                detected = jr["a_gapped_24_pairs"] > 0 and jr["a_best"] is not None
                exact_pt = detected and jr["a_best"]["pt"] == pos["pt"]
                best_rec = jr["a_best"]
            elif tp == "B1":
                detected = jr["b1_gapped_24_pairs"] > 0 and jr["b1_best"] is not None
                exact_pt = detected and jr["b1_best"]["pt"] == pos["pt"]
                best_rec = jr["b1_best"]
            elif tp == "B2":
                detected = jr["b2_gapped_err_hits"] > 0 and jr["b2_best"] is not None
                # 2 injected key typos alter 2 crib positions (`22/24` cribs, `73/73` unknown chars exact!)
                unk_match = (
                    sum(1 for u in range(N) if u not in range(21, 34) and u not in range(63, 74) and jr["b2_best"]["pt"][u] == pos["pt"][u])
                    if detected else 0
                )
                exact_pt = unk_match == 73
                best_rec = jr["b2_best"]
            else:
                detected = jr["c_gapped_sat_hits"] > 0 and jr["c_best"] is not None
                exact_pt = detected and jr["c_best"]["pt"] == pos["pt"]
                best_rec = jr["c_best"]

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            pos_reports.append({
                "id": pos["id"],
                "target_part": tp,
                "detected": detected,
                "exact_unknown73_or_97_recovered": exact_pt,
                "a_gapped_24_pairs": jr["a_gapped_24_pairs"],
                "b1_gapped_24_pairs": jr["b1_gapped_24_pairs"],
                "b2_gapped_err_hits": jr["b2_gapped_err_hits"],
                "c_gapped_sat_hits": jr["c_gapped_sat_hits"],
                "best_candidate": best_rec,
            })

        elapsed = time.time() - t0
        group_breakdown: dict[str, dict[str, int]] = {}
        for s in streams:
            g = group_breakdown.setdefault(s["group"], {"streams": 0, "chars": 0, "part_c_core_streams": 0})
            g["streams"] += 1
            g["chars"] += len(s["text"])
            if s["part_c_core"]:
                g["part_c_core_streams"] += 1

        summary = {
            "experiment_id": "H300",
            "title": "Exact Verification of Gapped / Interrupted Primary-Source Running Keys & Non-Zero Shift x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "corpus_summary": {
                "total_streams": len(streams),
                "total_chars": tot_chars,
                "part_c_core_streams": sum(1 for s in streams if s["part_c_core"]),
                "part_c_core_chars": core_chars,
                "groups": group_breakdown,
            },
            "search_space": {
                "part_a_routes": raw["n_routes_part_a"],
                "tableau_shift_models_832": 832,
                "part_b1_maps": raw["n_maps_part_b1"],
                "part_b2_canonical_maps": 92,
                "part_b2_gap_range": [-256, 256],
                "part_c_nonzero_gaps_40": [
                    -62, -31, -30, -24, -16, -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 30, 31, 62,
                ],
            },
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a_ene_13_hits": [s["a_ene_13_hits"] for s in sh_res],
                "a_bc_11_hits": [s["a_bc_11_hits"] for s in sh_res],
                "a_gapped_24_pairs": [s["a_gapped_24_pairs"] for s in sh_res],
                "a_bc_holdout_best_ene_hits": [s["a_bc_holdout_best_ene_hits"] for s in sh_res],
                "b1_ene_13_hits": [s["b1_ene_13_hits"] for s in sh_res],
                "b1_bc_11_hits": [s["b1_bc_11_hits"] for s in sh_res],
                "b1_gapped_24_pairs": [s["b1_gapped_24_pairs"] for s in sh_res],
                "b2_gapped_err_hits": [s["b2_gapped_err_hits"] for s in sh_res],
                "c_gapped_sat_hits": [s["c_gapped_sat_hits"] for s in sh_res],
                "c_best_unk_lls": [s["c_best"]["unk_ll"] if s["c_best"] else None for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H300 K4 Summary ===")
        print(
            f"  Part A (105,982 routes x 832 models x unbounded gap): "
            f"ENE_13={k4_res['a_ene_13_hits']}, BC_11={k4_res['a_bc_11_hits']}, "
            f"Gapped_24_pairs={k4_res['a_gapped_24_pairs']}, Contig_24={k4_res['a_contiguous_24_hits']}, "
            f"BC_holdout_best_ENE={k4_res['a_bc_holdout_best_ene_hits']}/13"
        )
        print(
            f"  Part B1 ({n_maps_total} maps x 832 models x unbounded gap): "
            f"ENE_13={k4_res['b1_ene_13_hits']}, BC_11={k4_res['b1_bc_11_hits']}, "
            f"Gapped_24_pairs={k4_res['b1_gapped_24_pairs']}"
        )
        print(
            f"  Part B2 (92 maps x 832 models x ENE>=12/13 & BC>=10/11 x [-256,+256]): "
            f"hits={k4_res['b2_gapped_err_hits']}"
        )
        print(
            f"  Part C (S_26 x 92 maps x 3 modes x 40 non-zero gaps on {core_chars:,} core chars): "
            f"SAT={k4_res['c_gapped_sat_hits']}, UNKNOWN={k4_res['c_unknown_hits']}, "
            f"shuffles_SAT={[s['c_gapped_sat_hits'] for s in sh_res]}"
        )
        print(
            f"  Positive controls detected: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}, "
            f"exact unknown-73/97 recovered: {sum(1 for r in pos_reports if r['exact_unknown73_or_97_recovered'])}/{len(pos_reports)}"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "gapped_rk_solver.exe", "gapped_rk_solver", "gapped_rk_solver.pdb",
            "raw_out.json", "jobs.tsv", "maps_ext.tsv", "streams.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
