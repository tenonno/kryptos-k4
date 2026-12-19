"""Exact verification of Primary-Source Running Keys x Single Columnar Transposition
across ALL column permutations w! for widths w = 2..14 (up to 14! = 87,178,291,200 orders),
both transposition directions (fwd / inv), both composition orders (RK -> Trans / Trans -> RK),
and both key orientations (fwd / rev) — see SPEC.md.

All K4 constants are loaded directly from k4.data.
"""

from __future__ import annotations

import json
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
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS  # noqa: E402
from experiments.hand_extracted_rk.run_experiment import (  # noqa: E402
    build_k123_word_streams,
    tokenize_words,
    word_streams_3,
)
from experiments.running_key_followup.sources.fetch_and_normalize import (  # noqa: E402
    extract_doran_1923_prose,
)

THREADS = 4
SEED = 2026120871
N_SHUFFLES = 10


def find_temp_base() -> Path:
    candidates = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Temp")
    candidates.append(Path(tempfile.gettempdir()))
    for base in candidates:
        if (base / "carter_vol23_cache").is_dir():
            return base
    return candidates[0]


TEMP_BASE = find_temp_base()
WORK_DIR = TEMP_BASE / "k4_rk_wide_columnar_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)


def build_ordered_crib_pt() -> str:
    ene = "".join(CRIB_CHARS[21 + i] for i in range(13))
    bc = "".join(CRIB_CHARS[63 + i] for i in range(11))
    assert ene == CRIBS[21] and bc == CRIBS[63]
    return ene + bc


CRIB_PT_24 = build_ordered_crib_pt()


# ── Independent Python Reference Implementation of Single Columnar + Running Key ──

def col_trans_fwd(text: str, w: int, pi: list[int]) -> str:
    """Write `text` row-by-row into width `w`, read columns in order `pi` (`pi[s]` = col at slot `s`)."""
    n = len(text)
    q, r = divmod(n, w)
    out = []
    for c in pi:
        clen = q + 1 if c < r else q
        for row in range(clen):
            out.append(text[row * w + c])
    assert len(out) == n
    return "".join(out)


def col_trans_inv(text: str, w: int, pi: list[int]) -> str:
    """Inverse of `col_trans_fwd`: place slices into columns in order `pi`, read row-by-row."""
    n = len(text)
    q, r = divmod(n, w)
    grid = [[""] * w for _ in range(q + 1)]
    pos = 0
    for c in pi:
        clen = q + 1 if c < r else q
        for row in range(clen):
            grid[row][c] = text[pos]
            pos += 1
    assert pos == n
    out = []
    for row in range(q):
        out.extend(grid[row])
    for c in range(r):
        out.append(grid[q][c])
    assert len(out) == n
    return "".join(out)


def keyword_to_pi(word: str) -> list[int]:
    return [idx for idx, _ in sorted(enumerate(word), key=lambda x: (x[1], x[0]))]


def parse_model_label(label: str) -> dict:
    # Format: C:KRY_P:+STD_K:-STD_d0
    m = re.match(r"^C:(STD|KRY)_P:([+-])(STD|KRY)_K:([+-])(STD|KRY)_d(\d+)$", label)
    assert m, f"Bad model label: {label}"
    amap = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
    ac_s, sp_s, ap_s, sk_s, ak_s, d_s = m.groups()
    ac_a, ap_a, ak_a = amap[ac_s], amap[ap_s], amap[ak_s]
    return {
        "label": label,
        "alpha_c": ac_a,
        "alpha_p": ap_a,
        "alpha_k": ak_a,
        "rank_c": {ch: i for i, ch in enumerate(ac_a)},
        "rank_p": {ch: i for i, ch in enumerate(ap_a)},
        "rank_k": {ch: i for i, ch in enumerate(ak_a)},
        "sp": 1 if sp_s == "+" else -1,
        "sk": 1 if sk_s == "+" else -1,
        "d": int(d_s),
    }


def sub_enc(pt: str, key: str, mdl: dict) -> str:
    ac_a, rp, rk, sp, sk, d = mdl["alpha_c"], mdl["rank_p"], mdl["rank_k"], mdl["sp"], mdl["sk"], mdl["d"]
    return "".join(ac_a[(sp * rp[p] + sk * rk[k] + d) % 26] for p, k in zip(pt, key))


def sub_dec(ct: str, key: str, mdl: dict) -> str:
    rc, ap_a, rk, sp, sk, d = mdl["rank_c"], mdl["alpha_p"], mdl["rank_k"], mdl["sp"], mdl["sk"], mdl["d"]
    return "".join(ap_a[(sp * (rc[c] - sk * rk[k] - d)) % 26] for c, k in zip(ct, key))


def encrypt_rk_col_97(
    pt: str,
    key_win: str,
    key_orient: str,
    comp_order: str,
    trans_dir: str,
    w: int,
    pi: list[int],
    mdl: dict,
) -> str:
    key = key_win if key_orient == "fwd" else key_win[::-1]
    t_fn = col_trans_fwd if trans_dir == "fwd" else col_trans_inv
    if comp_order == "trans_then_rk":
        mid = t_fn(pt, w, pi)
        return sub_enc(mid, key, mdl)
    elif comp_order == "rk_then_trans":
        mid = sub_enc(pt, key, mdl)
        return t_fn(mid, w, pi)
    raise ValueError(comp_order)


def decrypt_rk_col_97(
    ct: str,
    key_win: str,
    key_orient: str,
    comp_order: str,
    trans_dir: str,
    w: int,
    pi: list[int],
    mdl: dict,
) -> str:
    key = key_win if key_orient == "fwd" else key_win[::-1]
    inv_t_fn = col_trans_inv if trans_dir == "fwd" else col_trans_fwd
    if comp_order == "trans_then_rk":
        mid = sub_dec(ct, key, mdl)
        return inv_t_fn(mid, w, pi)
    elif comp_order == "rk_then_trans":
        mid = inv_t_fn(ct, w, pi)
        return sub_dec(mid, key, mdl)
    raise ValueError(comp_order)


def verify_reference_roundtrips() -> None:
    rng = random.Random(20261208)
    pt = "".join(rng.choice(STD_ALPHABET) for _ in range(97))
    kw = "".join(rng.choice(STD_ALPHABET) for _ in range(97))
    sample_labels = [
        "C:STD_P:+STD_K:+STD_d0",
        "C:KRY_P:+KRY_K:-KRY_d5",
        "C:KRY_P:+STD_K:+STD_d0",
        "C:STD_P:-KRY_K:+STD_d17",
        "C:KRY_P:-STD_K:-KRY_d23",
    ]
    for w in range(2, 15):
        pi = list(range(w))
        rng.shuffle(pi)
        assert col_trans_inv(col_trans_fwd(pt, w, pi), w, pi) == pt
        for lbl in sample_labels:
            mdl = parse_model_label(lbl)
            for ko in ("fwd", "rev"):
                for co in ("trans_then_rk", "rk_then_trans"):
                    for td in ("fwd", "inv"):
                        ct = encrypt_rk_col_97(pt, kw, ko, co, td, w, pi, mdl)
                        rec = decrypt_rk_col_97(ct, kw, ko, co, td, w, pi, mdl)
                        assert rec == pt


def prepare_streams() -> list[tuple[str, int, int, Path]]:
    """Return list of (name, stride, full_d26_flag, path)."""
    streams: list[tuple[str, int, int, Path]] = []

    def add_temp(name: str, text: str, stride: int, full_d26: int) -> None:
        if len(text) < 97:
            return
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", name)
        p = WORK_DIR / f"{safe}.alpha"
        p.write_text(text, encoding="ascii")
        streams.append((name, stride, full_d26, p))

    # 1. Sculpture 7 streams (full d in 0..25 across all 32 alphabet/sign combos = 832 models)
    sc_dir = HERE.parent / "sculpture_text_rk" / "streams"
    for name in [
        "left_rows",
        "left_cols",
        "right_rows",
        "right_cols",
        "screen_rows",
        "k123_pt_carved",
        "k123_pt_intended",
    ]:
        streams.append((f"sculpture/{name}", 1, 1, sc_dir / f"{name}.alpha"))

    # 2. Tableau direct & mirror overlays (blank A..Z = 52 keys, full d26)
    cells = [(25, c) for c in range(28, 32)] + [(r, c) for r in (26, 27, 28) for c in range(1, 32)]
    ov_keys = []
    for flip_c in (False, True):
        base = "".join(TABLEAU_ROWS[r - 1][(32 - c if flip_c else c) - 1] for r, c in cells)
        for ch in STD_ALPHABET:
            ov_keys.append(base.replace(" ", ch))
    add_temp("tableau_overlay/same_and_mirror_52", "".join(ov_keys), 97, 1)

    # 3. K1-K3 word extractions (16 streams, full d26)
    for k, v in build_k123_word_streams().items():
        add_temp(k, v, 1, 1)

    # 4. Primary historical corpora (d = 0 across 20 models: STD, KRY, and physical mixed header/body)
    c1_dir = TEMP_BASE / "carter_volume_rk_cache"
    streams.append(("carter_v1/carter_vol1_clean", 1, 0, c1_dir / "carter_vol1_clean.alpha"))

    c23_dir = TEMP_BASE / "carter_vol23_cache"
    streams.append(("carter_v23/vol2_doran_1927", 1, 0, c23_dir / "vol2_doran_1927.clean.alpha"))
    streams.append(("carter_v23/vol3_cassell_1933_ignca", 1, 0, c23_dir / "vol3_cassell_1933_ignca.clean.alpha"))

    cj_dir = TEMP_BASE / "carter_journals_cache"
    streams.append(("carter_journals/all_pages", 1, 0, cj_dir / "all_pages.alpha"))

    bd_dir = TEMP_BASE / "berlin_docs_cache"
    bd_manifest = json.loads((HERE.parent / "berlin_docs_rk" / "corpus_manifest.json").read_text(encoding="utf-8"))
    for name in bd_manifest["texts"]:
        streams.append((f"berlin_docs/{name}", 1, 0, bd_dir / f"{name}.alpha"))

    # 5. Word-initial & word-final streams of Carter Vol. I-III & Journals (d = 0 across 20 models)
    doran_v1_words = tokenize_words(extract_doran_1923_prose(c1_dir / "tomboftutankhame00cart_1_djvu.xml")[0])
    for rname in ("word_initial", "word_final"):
        add_temp(f"extracted/carter_v1_{rname}", word_streams_3(doran_v1_words)[rname], 1, 0)

    for vname in ("vol2_doran_1927", "vol3_cassell_1933_ignca"):
        wds = tokenize_words((c23_dir / f"{vname}.djvu.txt").read_text(encoding="utf-8", errors="replace"))
        for rname in ("word_initial", "word_final"):
            add_temp(f"extracted/{vname}_{rname}", word_streams_3(wds)[rname], 1, 0)

    cj_manifest = json.loads((HERE.parent / "carter_journals_rk" / "corpus_manifest.json").read_text(encoding="utf-8"))
    j_words = []
    for name in cj_manifest["pages"]:
        j_words.extend(tokenize_words((cj_dir / f"{name}.txt").read_text(encoding="utf-8", errors="replace")))
    for rname in ("word_initial", "word_final"):
        add_temp(f"extracted/carter_journals_{rname}", word_streams_3(j_words)[rname], 1, 0)

    return streams


def make_synthetic_pt(rng: random.Random) -> str:
    arr = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for idx, ch in CRIB_CHARS.items():
        arr[idx] = ch
    pt = "".join(arr)
    assert check_cribs(pt) == (24, 24)
    return pt


def main() -> None:
    t0 = time.time()
    print("[1/4] Verifying Python columnar+RK roundtrips & compiling Rust bitmask-DP scanner...", flush=True)
    verify_reference_roundtrips()
    scanner_exe = WORK_DIR / "rk_col_scanner.exe"
    subprocess.run(
        ["rustc", "-O", str(HERE / "rk_col_scanner.rs"), "-o", str(scanner_exe)],
        check=True,
    )

    print("[2/4] Preparing primary-source streams & 12 blinded synthetic positive controls...", flush=True)
    streams = prepare_streams()
    manifest_path = WORK_DIR / "rk_col_manifest.tsv"
    manifest_path.write_text(
        "".join(f"{name}\t{st}\t{fd}\t{p}\n" for name, st, fd, p in streams),
        encoding="utf-8",
    )
    stream_map = {name: (st, fd, p.read_text(encoding="ascii")) for name, st, fd, p in streams}
    total_win = sum((len(txt) - 97) // st + 1 for _, (st, _, txt) in stream_map.items())
    d26_win = sum((len(txt) - 97) // st + 1 for _, (st, fd, txt) in stream_map.items() if fd == 1)
    print(f"      Streams: {len(streams)}, total windows: {total_win:,} (full-d26 sculpture windows: {d26_win:,})", flush=True)

    rng = random.Random(SEED)
    # 12 diverse positive controls covering KRYPTOS(w=7), ABSCISSA(w=8), PALIMPSEST(w=10), w=12, w=14,
    # fwd/inv, trans_then_rk/rk_then_trans, fwd/rev key, homogeneous & mixed header/body models!
    planted_specs = [
        ("sculpture/k123_pt_intended", "KRYPTOS", "trans_then_rk", "fwd", "fwd", "C:KRY_P:+KRY_K:+KRY_d5"),
        ("sculpture/left_rows", "ABSCISSA", "rk_then_trans", "inv", "rev", "C:KRY_P:+STD_K:+STD_d14"),
        ("sculpture/right_rows", "PALIMPSEST", "trans_then_rk", "inv", "fwd", "C:STD_P:-KRY_K:+STD_d9"),
        ("k123_words/k123_intended_no_xq_initial", "BERLINCLOCK", "rk_then_trans", "fwd", "fwd", "C:STD_P:+STD_K:-STD_d21"),
        ("carter_v1/carter_vol1_clean", "PALIMPSEST", "trans_then_rk", "fwd", "fwd", "C:KRY_P:+KRY_K:-KRY_d0"),
        ("carter_v1/carter_vol1_clean", "KRYPTOS", "rk_then_trans", "inv", "rev", "C:KRY_P:+STD_K:+STD_d0"),
        ("carter_v23/vol2_doran_1927", "ABSCISSA", "trans_then_rk", "inv", "rev", "C:STD_P:+STD_K:-STD_d0"),
        ("carter_v23/vol3_cassell_1933_ignca", "WELTZEITUHRW", "rk_then_trans", "fwd", "fwd", "C:STD_P:-KRY_K:+STD_d0"),
        ("carter_journals/all_pages", "EASTNORTHEASTX", "trans_then_rk", "fwd", "fwd", "C:KRY_P:-STD_K:+KRY_d0"),
        ("berlin_docs/reagan_1987", "EASTNORTHEASTX", "rk_then_trans", "inv", "fwd", "C:KRY_P:+KRY_K:-KRY_d0"),
        ("extracted/carter_v1_word_initial", "PALIMPSEST", "trans_then_rk", "fwd", "rev", "C:KRY_P:+STD_K:-STD_d0"),
        ("extracted/carter_journals_word_final", "SHADOWLAYERX", "rk_then_trans", "fwd", "fwd", "C:STD_P:+STD_K:+STD_d0"),
    ]

    batch_cts: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    pos_truths = []
    for idx, (s_name, kw_col, co, td, ko, m_lbl) in enumerate(planted_specs):
        st, _, s_txt = stream_map[s_name]
        n_w = (len(s_txt) - 97) // st + 1
        off = rng.randrange(n_w) * st
        key_win = s_txt[off : off + 97]
        pi = keyword_to_pi(kw_col)
        w = len(pi)
        assert 2 <= w <= 14
        mdl = parse_model_label(m_lbl)
        pt_true = make_synthetic_pt(rng)
        ct_syn = encrypt_rk_col_97(pt_true, key_win, ko, co, td, w, pi, mdl)
        batch_cts.append((f"pos_{idx}", ct_syn))
        pos_truths.append(
            {
                "case": idx,
                "stream": s_name,
                "offset": off,
                "w": w,
                "col_keyword": kw_col,
                "pi": pi,
                "comp_order": co,
                "trans_dir": td,
                "key_orient": ko,
                "model": m_lbl,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_SHUFFLES):
        shuf_list = list(K4_CIPHERTEXT)
        random.Random(SEED + 5000 + s).shuffle(shuf_list)
        batch_cts.append((f"shuf_{s}", "".join(shuf_list)))

    batch_file = WORK_DIR / "rk_col_batch_cts.tsv"
    batch_file.write_text("".join(f"{tag}\t{ct}\n" for tag, ct in batch_cts), encoding="utf-8")
    out_json = WORK_DIR / "rk_col_out.json"

    if "--reuse-raw" in sys.argv and out_json.is_file():
        print(f"[3/4] Reusing completed Rust scan output from {out_json}...", flush=True)
    else:
        print(f"[3/4] Running Rust exact bitmask-DP scan (K4 + 12 positives + {N_SHUFFLES} shuffles)...", flush=True)
        subprocess.run(
            [
                str(scanner_exe),
                "--batch-cts",
                str(batch_file),
                "--std-alpha",
                STD_ALPHABET,
                "--kry-alpha",
                KRYPTOS_ALPHABET,
                "--crib-pt",
                CRIB_PT_24,
                "--manifest",
                str(manifest_path),
                "--threads",
                str(THREADS),
                "--out",
                str(out_json),
            ],
            check=True,
        )
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    by_tag = {r["tag"]: r for r in raw["results"]}

    print("[4/4] Independently re-decrypting & re-encrypting all positive controls and K4 hits...", flush=True)
    pos_results = []
    for tr in pos_truths:
        pr = by_tag[f"pos_{tr['case']}"]
        assert pr["hit_count"] >= 1, f"Missed positive control {tr['case']}: {tr['stream']} w={tr['w']}!"
        setting_recovered = False
        exact_97_match = False
        unk73_best = 0
        witness_pi = None
        for h in pr["hits"]:
            _, _, s_txt = stream_map[h["stream"]]
            kw_h = s_txt[h["offset"] : h["offset"] + 97]
            mdl_h = parse_model_label(h["model"])
            pt_rec = decrypt_rk_col_97(
                tr["ct_syn"], kw_h, h["key_orient"], h["comp_order"], h["trans_dir"], h["w"], h["pi"], mdl_h
            )
            re_ct = encrypt_rk_col_97(
                pt_rec, kw_h, h["key_orient"], h["comp_order"], h["trans_dir"], h["w"], h["pi"], mdl_h
            )
            assert re_ct == tr["ct_syn"], "Independent re-encryption failed!"
            assert check_cribs(pt_rec) == (24, 24), "Recovered plaintext failed 24/24 cribs!"
            if (
                h["stream"] == tr["stream"]
                and h["offset"] == tr["offset"]
                and h["w"] == tr["w"]
                and h["comp_order"] == tr["comp_order"]
                and h["trans_dir"] == tr["trans_dir"]
                and h["key_orient"] == tr["key_orient"]
                and h["model"] == tr["model"]
            ):
                setting_recovered = True
                witness_pi = h["pi"]
            u73 = sum(1 for i in range(97) if i not in CRIB_CHARS and pt_rec[i] == tr["pt_true"][i])
            unk73_best = max(unk73_best, u73)
            if pt_rec == tr["pt_true"]:
                exact_97_match = True
        assert setting_recovered, f"Positive {tr['case']} did not recover true (stream, offset, w, order, dir, model)!"
        pos_results.append(
            {
                "case": tr["case"],
                "planted_stream": tr["stream"],
                "planted_offset": tr["offset"],
                "w": tr["w"],
                "col_keyword": tr["col_keyword"],
                "planted_pi": tr["pi"],
                "witness_pi": witness_pi,
                "comp_order": tr["comp_order"],
                "trans_dir": tr["trans_dir"],
                "key_orient": tr["key_orient"],
                "model": tr["model"],
                "hit_count": pr["hit_count"],
                "setting_uniquely_recovered": setting_recovered and pr["hit_count"] == 1,
                "unknown_73_recovered_by_canonical_witness": unk73_best,
                "exact_97_recovered": exact_97_match,
            }
        )

    k4_res = by_tag["k4"]
    k4_verified_hits = []
    for h in k4_res["hits"]:
        _, _, s_txt = stream_map[h["stream"]]
        kw_h = s_txt[h["offset"] : h["offset"] + 97]
        mdl_h = parse_model_label(h["model"])
        pt_rec = decrypt_rk_col_97(
            K4_CIPHERTEXT, kw_h, h["key_orient"], h["comp_order"], h["trans_dir"], h["w"], h["pi"], mdl_h
        )
        re_ct = encrypt_rk_col_97(
            pt_rec, kw_h, h["key_orient"], h["comp_order"], h["trans_dir"], h["w"], h["pi"], mdl_h
        )
        assert re_ct == K4_CIPHERTEXT
        assert check_cribs(pt_rec) == (24, 24)
        k4_verified_hits.append({**h, "plaintext_97": pt_rec})

    shuf_runs = [
        {
            "shuffle_idx": s,
            "hit_count": by_tag[f"shuf_{s}"]["hit_count"],
            "elapsed_sec": by_tag[f"shuf_{s}"]["elapsed_sec"],
        }
        for s in range(N_SHUFFLES)
    ]

    summary = {
        "seed": SEED,
        "threads": THREADS,
        "total_wall_sec": round(time.time() - t0, 3),
        "widths_tested": list(range(2, 15)),
        "max_column_orders_per_width": 87178291200,
        "sum_w_factorial_2_to_14": sum(
            [2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600, 6227020800, 87178291200]
        ),
        "streams_summary": [
            {
                "name": name,
                "stride": st,
                "full_d26": bool(fd),
                "windows": (len(stream_map[name][2]) - 97) // st + 1,
            }
            for name, st, fd, _ in streams
        ],
        "total_windows_per_ct": total_win,
        "models_d0_count": raw["models_d0_count"],
        "models_d26_count": raw["models_d26_count"],
        "total_rust_scan_sec": raw["total_elapsed_sec"],
        "positive_controls_setting_uniquely_recovered": f"{sum(p['setting_uniquely_recovered'] for p in pos_results)}/{len(pos_results)}",
        "positive_controls_exact_97_without_0crib_col_swap": f"{sum(p['exact_97_recovered'] for p in pos_results)}/{len(pos_results)}",
        "positive_controls": pos_results,
        "k4": {
            "width_order_evaluations": k4_res["width_order_evaluations"],
            "elapsed_sec": k4_res["elapsed_sec"],
            "hit_count": k4_res["hit_count"],
            "verified_hits": k4_verified_hits,
        },
        "shuffle_controls": {
            "n": N_SHUFFLES,
            "shuffles_with_hit": sum(x["hit_count"] > 0 for x in shuf_runs),
            "total_hits": sum(x["hit_count"] for x in shuf_runs),
            "runs": shuf_runs,
        },
    }
    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"DONE -> setting_recovered={summary['positive_controls_setting_uniquely_recovered']}, "
        f"exact97={summary['positive_controls_exact_97_without_0crib_col_swap']}, "
        f"K4 hits={k4_res['hit_count']} ({k4_res['elapsed_sec']:.2f}s), "
        f"shuf hits={summary['shuffle_controls']['total_hits']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
