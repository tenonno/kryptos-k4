"""Exact verification of hand-extracted running keys (SPEC.md):
  1. Sculpture K1+K2+K3 solved plaintexts (carved & intended, with/without X/Q markers):
     word_initial, word_final, word_second, word_len_mod26 (16 streams).
  2. Sculpture 7 text streams under non-contiguous stride decimation (strides 2..60, all cyclic starts).
  3. Primary historical corpora (Carter Vol. I Doran & Cassell, Carter Vol. II & III 5 scans,
     Carter/Mace 14 excavation journals + combined, Berlin documents: Reagan 1987, Kennedy 1963,
     Schabowski 1989 German/note/English): word_initial, word_final, word_len_mod26.

Evaluated exhaustively under:
  - Model Family 1: All 32 fixed-alphabet models ((r_C, r_P, r_K) in {STD, KRYPTOS}^3 x 4 signs,
    arbitrary offset d in Z_26) x 92 position maps, via 3-difference 17,576-bucket posting lists
    (strict BERLINCLOCK-only holdout selection -> EASTNORTHEAST prediction + 24/24 exact check).
  - Model Family 2: Arbitrary shared alphabet r in S_26 (26! bijections, arbitrary offset d) x 92 maps
    x 3 modes (Vig/Beau/Var), via the verified symbolic_routes exact solver core.
"""

from __future__ import annotations

import hashlib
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
import unicodedata
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.ciphers import quagmire3_decrypt  # noqa: E402
from k4.data import (  # noqa: E402
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.k123 import (  # noqa: E402
    K2_CIPHERTEXT_RAW,
    K2_KEY,
    build_k123_payload,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)
from experiments.carter_rk_routes.routes import build_route_catalog  # noqa: E402
from experiments.running_key_followup.sources.fetch_and_normalize import (  # noqa: E402
    expand_ligatures_ascii,
    extract_doran_1923_prose,
)

THREADS = 4
SEED = 2026120861
N_SHUFFLES_FIXED32 = 50
N_SHUFFLES_ANY_S26 = 5

SR_DIR = HERE.parent / "running_key_followup" / "symbolic_routes"
ORIG_SR_SRC = (SR_DIR / "solver_rs" / "src" / "main.rs").resolve()
MAPS_92_TSV = (SR_DIR / "maps_92.tsv").resolve()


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
WORK_DIR = TEMP_BASE / "k4_hand_extracted_rk_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)
BERLIN_PROSE_CACHE = TEMP_BASE / "berlin_docs_prose_cache"
BERLIN_PROSE_CACHE.mkdir(parents=True, exist_ok=True)


def build_ordered_crib_pt() -> str:
    ene = "".join(CRIB_CHARS[21 + i] for i in range(13))
    bc = "".join(CRIB_CHARS[63 + i] for i in range(11))
    assert ene == CRIBS[21] and bc == CRIBS[63]
    return ene + bc


CRIB_PT_24 = build_ordered_crib_pt()


def tokenize_words(prose: str, umlaut: str = "plain") -> list[str]:
    if umlaut == "digraph":
        for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
            prose = prose.replace(a, b)
    else:
        prose = prose.replace("ß", "ss")
    s = expand_ligatures_ascii(prose)
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", s)
    s = s.replace("'", "").replace("\u2019", "")
    return [w.upper() for w in re.findall(r"[A-Za-z]+", s)]


def word_streams_3(words: list[str]) -> dict[str, str]:
    return {
        "word_initial": "".join(w[0] for w in words),
        "word_final": "".join(w[-1] for w in words),
        "word_len_mod26": "".join(STD_ALPHABET[(len(w) - 1) % 26] for w in words),
    }


def build_k123_word_streams() -> dict[str, str]:
    payload = build_k123_payload()
    k1_raw = decrypt_k1()
    k2_raw = decrypt_k2()
    k3_raw = decrypt_k3_steps()["plaintext"]
    k2_fixed_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k2_fixed_ct = k2_fixed_ct[:-8] + "S" + k2_fixed_ct[-8:]
    k2_int_raw = quagmire3_decrypt(k2_fixed_ct, K2_KEY, KRYPTOS_ALPHABET)

    w_k1 = re.findall(r"[A-Z]+", payload["k1"]["readable_plaintext"].upper())
    w_k2_carved = re.findall(r"[A-Z]+", payload["k2"]["readable_plaintext"].upper())
    w_k3 = re.findall(r"[A-Z]+", payload["k3"]["readable_plaintext"].upper())
    assert "".join(w_k1) == k1_raw
    assert "".join(w_k2_carved) == k2_raw
    assert "".join(w_k3) == k3_raw
    assert w_k2_carved[-3:] == ["ID", "BY", "ROWS"]
    w_k2_intended = w_k2_carved[:-3] + ["X", "LAYER", "TWO"]
    assert "".join(w_k2_intended) == k2_int_raw

    variants = {
        "k123_carved_with_xq": w_k1 + w_k2_carved + w_k3,
        "k123_carved_no_xq": [w for w in (w_k1 + w_k2_carved) if w != "X"] + [w for w in w_k3[:-1] if w != "X"],
        "k123_intended_with_xq": w_k1 + w_k2_intended + w_k3,
        "k123_intended_no_xq": [w for w in (w_k1 + w_k2_intended) if w != "X"] + [w for w in w_k3[:-1] if w != "X"],
    }
    out = {}
    for vname, words in variants.items():
        assert len(words) >= 97, f"Too few words in {vname}: {len(words)}"
        out[f"k123_words/{vname}_initial"] = "".join(w[0] for w in words)
        out[f"k123_words/{vname}_final"] = "".join(w[-1] for w in words)
        out[f"k123_words/{vname}_second"] = "".join(w[1] if len(w) > 1 else w[0] for w in words)
        out[f"k123_words/{vname}_len_mod26"] = "".join(STD_ALPHABET[(len(w) - 1) % 26] for w in words)
    return out


def build_sculpture_decimation_keys() -> tuple[list[str], dict]:
    sc_dir = HERE.parent / "sculpture_text_rk" / "streams"
    names = [
        "left_rows",
        "left_cols",
        "right_rows",
        "right_cols",
        "screen_rows",
        "k123_pt_carved",
        "k123_pt_intended",
    ]
    unique_keys: set[str] = set()
    raw_windows = 0
    for name in names:
        s = (sc_dir / f"{name}.alpha").read_text(encoding="ascii").strip()
        L = len(s)
        for step in range(2, 61):
            for start in range(L):
                raw_windows += 1
                unique_keys.add("".join(s[(start + i * step) % L] for i in range(97)))
    sorted_keys = sorted(unique_keys)
    return sorted_keys, {"raw_cyclic_windows": raw_windows, "unique_97char_keys": len(sorted_keys)}


def ensure_berlin_prose() -> dict[str, tuple[str, str]]:
    """Load or fetch Berlin document prose with word boundaries."""
    cached_json = BERLIN_PROSE_CACHE / "berlin_prose.json"
    if cached_json.is_file():
        return json.loads(cached_json.read_text(encoding="utf-8"))

    ua = {"User-Agent": "Mozilla/5.0"}

    def fetch(url: str) -> bytes:
        return urllib.request.urlopen(urllib.request.Request(url, headers=ua), timeout=120).read()

    def plain(h: str) -> str:
        h = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", h)
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h)))

    sources = {
        "reagan_1987": (
            "https://www.reaganlibrary.gov/archives/speech/remarks-east-west-relations-brandenburg-gate-west-berlin",
            "Thank you very much. Chancellor Kohl",
            "Thank you and God bless you all.",
        ),
        "schabowski_de_1989": (
            "https://www.bundesregierung.de/breg-de/schwerpunkte/deutsche-einheit/ausschnitt-aus-der-pressekonferenz-von-sed-politbuero-mitglied-guenter-schabowski-am-9-november-1989-in-berlin-403860",
            "Allerdings ist heute, soviel ich",
            "zur BRD bzw. zu Berlin-West erfolgen.",
        ),
        "schabowski_en_excerpt": (
            "https://1989.rrchnm.org/items/show/449.html",
            "So, we want... through a number of changes",
            "from theGDR to the FRG and West Berlin, respectively.",
        ),
    }
    jfk_api = "https://en.wikisource.org/w/api.php?action=parse&page=Ich%20bin%20ein%20Berliner&prop=text&format=json"

    bodies: dict[str, str] = {}
    for name, (url, start, end) in sources.items():
        t = plain(fetch(url).decode("utf-8", errors="replace"))
        i, j = t.index(start), t.index(end) + len(end)
        bodies[name] = t[i:j]

    jfk_data = fetch(jfk_api)
    h = json.loads(jfk_data)["parse"]["text"]["*"]
    ps = [plain(p).strip() for p in re.findall(r"<p>(.*?)</p>", h, re.S)]
    ps = [p for p in ps if p and not p.startswith("Public domain") and "public domain" not in p.lower() and "U.S.C" not in p]
    bodies["kennedy_1963"] = " ".join(ps)

    quotes = re.findall(r'"([^"]+)"', bodies["schabowski_de_1989"])
    bodies["schabowski_note_de_1989"] = " ".join(quotes)

    # Verify letter streams match berlin_docs_cache/*.alpha bit-for-bit!
    bd_cache = TEMP_BASE / "berlin_docs_cache"
    out_map: dict[str, list[str]] = {}
    for name, body in bodies.items():
        variants = ["plain"] + (["digraph"] if "_de_1989" in name else [])
        for v in variants:
            key = name if v == "plain" else f"{name}_umlaut_digraph"
            words = tokenize_words(body, umlaut=v)
            joined = "".join(words)
            ref_alpha = (bd_cache / f"{key}.alpha").read_text(encoding="ascii")
            assert joined == ref_alpha, f"Berlin prose tokenization mismatch on {key}: {len(joined)} vs {len(ref_alpha)}"
            out_map[key] = [body, v]

    cached_json.write_text(json.dumps(out_map, ensure_ascii=False), encoding="utf-8")
    return out_map


def build_all_extracted_streams() -> tuple[list[tuple[str, int, Path]], dict]:
    streams: list[tuple[str, int, Path]] = []
    stats: dict = {}

    def write_stream(label: str, text: str, stride: int = 1) -> None:
        if len(text) < 97:
            return
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", label)
        p = WORK_DIR / f"{safe}.alpha"
        p.write_text(text, encoding="ascii")
        streams.append((label, stride, p))

    # 1. Sculpture K1-K3 word extractions (16 streams)
    k123_ws = build_k123_word_streams()
    for k, v in k123_ws.items():
        write_stream(k, v, 1)
    stats["k123_word_streams"] = {k: len(v) for k, v in k123_ws.items()}

    # 2. Sculpture 7 streams cyclic stride decimation (strides 2..60)
    dec_keys, dec_meta = build_sculpture_decimation_keys()
    write_stream("sculpture_decimation/strides_2_to_60", "".join(dec_keys), 97)
    stats["sculpture_decimation"] = dec_meta

    # 3. Carter Vol. I (Doran clean XML + Doran raw djvu + Cassell 1923 djvu)
    c1_dir = TEMP_BASE / "carter_volume_rk_cache"
    doran_clean_prose = extract_doran_1923_prose(c1_dir / "tomboftutankhame00cart_1_djvu.xml")[0]
    for tag, prose in [
        ("carter_v1_doran_clean", doran_clean_prose),
        ("carter_v1_doran_raw", (c1_dir / "tomboftutankhame00cart_1_djvu.txt").read_text(encoding="utf-8", errors="replace")),
        ("carter_v1_cassell_1923", (c1_dir / "17094_djvu.txt").read_text(encoding="utf-8", errors="replace")),
    ]:
        words = tokenize_words(prose)
        for rname, s in word_streams_3(words).items():
            write_stream(f"carter_v1/{tag}_{rname}", s, 1)

    # 4. Carter Vol. II & III (5 scans)
    c23_dir = TEMP_BASE / "carter_vol23_cache"
    for name in [
        "vol2_doran_1927",
        "vol2_cassell_1927",
        "vol3_cassell_1933_ignca",
        "vol3_cassell_1933_dli106169",
        "vol3_cassell_1933_dli77360",
    ]:
        prose = (c23_dir / f"{name}.djvu.txt").read_text(encoding="utf-8", errors="replace")
        words = tokenize_words(prose)
        for rname, s in word_streams_3(words).items():
            write_stream(f"carter_v23/{name}_{rname}", s, 1)

    # 5. Carter & Mace Journals (14 transcripts + combined)
    cj_dir = TEMP_BASE / "carter_journals_cache"
    cj_manifest = json.loads((HERE.parent / "carter_journals_rk" / "corpus_manifest.json").read_text(encoding="utf-8"))
    all_journal_words: list[str] = []
    for name in cj_manifest["pages"]:
        prose = (cj_dir / f"{name}.txt").read_text(encoding="utf-8", errors="replace")
        words = tokenize_words(prose)
        all_journal_words.extend(words)
        for rname, s in word_streams_3(words).items():
            write_stream(f"carter_journals/{name}_{rname}", s, 1)
    for rname, s in word_streams_3(all_journal_words).items():
        write_stream(f"carter_journals/all_pages_{rname}", s, 1)

    # 6. Berlin documents
    berlin_map = ensure_berlin_prose()
    for key, (body, v) in berlin_map.items():
        words = tokenize_words(body, umlaut=v)
        for rname, s in word_streams_3(words).items():
            write_stream(f"berlin_docs/{key}_{rname}", s, 1)

    return streams, stats


def build_32_models_py() -> list[dict]:
    alphas = [STD_ALPHABET, KRYPTOS_ALPHABET]
    anames = ["STD", "KRY"]
    models = []
    mid = 0
    for ac in range(2):
        for ap in range(2):
            for ak in range(2):
                for sp in (1, -1):
                    for sk in (1, -1):
                        s_p = "+" if sp > 0 else "-"
                        s_k = "+" if sk > 0 else "-"
                        models.append(
                            {
                                "id": mid,
                                "label": f"C:{anames[ac]}_P:{s_p}{anames[ap]}_K:{s_k}{anames[ak]}",
                                "alpha_c": alphas[ac],
                                "alpha_p": alphas[ap],
                                "alpha_k": alphas[ak],
                                "rank_c": {ch: i for i, ch in enumerate(alphas[ac])},
                                "rank_p": {ch: i for i, ch in enumerate(alphas[ap])},
                                "rank_k": {ch: i for i, ch in enumerate(alphas[ak])},
                                "sp": sp,
                                "sk": sk,
                            }
                        )
                        mid += 1
    assert len(models) == 32
    return models


def encrypt_fixed_97(pt: str, kw: str, mf: dict, mdl: dict, d: int) -> str:
    out = [""] * 97
    rc_a, rp, rk, sp, sk = mdl["alpha_c"], mdl["rank_p"], mdl["rank_k"], mdl["sp"], mdl["sk"]
    for p_idx in range(97):
        val = (sp * rp[pt[p_idx]] + sk * rk[kw[mf["k_pos"][p_idx]]] + d) % 26
        out[mf["c_pos"][p_idx]] = rc_a[val]
    return "".join(out)


def decrypt_fixed_97(ct: str, kw: str, mf: dict, mdl: dict, d: int) -> str:
    out = []
    rc, rp_a, rk, sp, sk = mdl["rank_c"], mdl["alpha_p"], mdl["rank_k"], mdl["sp"], mdl["sk"]
    for p_idx in range(97):
        c_val = rc[ct[mf["c_pos"][p_idx]]]
        k_val = rk[kw[mf["k_pos"][p_idx]]]
        out.append(rp_a[(sp * (c_val - sk * k_val - d)) % 26])
    return "".join(out)


def compile_binaries() -> tuple[Path, Path]:
    fixed_exe = WORK_DIR / "fast_32model_scanner.exe"
    subprocess.run(
        ["rustc", "-O", str(HERE / "fast_32model_scanner.rs"), "-o", str(fixed_exe)],
        check=True,
    )

    sr_src = ORIG_SR_SRC.read_text(encoding="utf-8")
    sr_patched = sr_src.replace(
        "let mut out_path = String::new();",
        "let mut out_path = String::new();\n    let mut stride: usize = 1;",
        1,
    )
    sr_patched = sr_patched.replace(
        '"--out" => { i += 1; out_path = args[i].clone(); }',
        '"--out" => { i += 1; out_path = args[i].clone(); }\n            "--stride" => { i += 1; stride = args[i].parse().unwrap(); }',
        1,
    )
    sr_patched = sr_patched.replace(".min(2).max(1)", ".min(4).max(1)", 1)
    sr_patched = sr_patched.replace(
        "let n_win = text.len() - 96;",
        "let max_off = text.len() - 97;\n    let offsets: Arc<Vec<usize>> = Arc::new((0..=max_off).step_by(stride).collect());\n    let n_win = offsets.len();",
        1,
    )
    sr_patched = sr_patched.replace(
        "let text = Arc::clone(&text);",
        "let text = Arc::clone(&text);\n        let offsets = Arc::clone(&offsets);",
        1,
    )
    sr_patched = sr_patched.replace("for off in 0..n_win {", "for &off in offsets.iter() {", 1)
    patched_rs = WORK_DIR / "symbolic_routes_stride.rs"
    patched_exe = WORK_DIR / "symbolic_routes_stride.exe"
    patched_rs.write_text(sr_patched, encoding="utf-8")
    subprocess.run(["rustc", "-O", str(patched_rs), "-o", str(patched_exe)], check=True)
    return fixed_exe, patched_exe


def make_synthetic_pt(rng: random.Random) -> str:
    arr = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for idx, ch in CRIB_CHARS.items():
        arr[idx] = ch
    pt = "".join(arr)
    assert check_cribs(pt) == (24, 24)
    return pt


def main() -> None:
    t_start = time.time()
    cat = build_route_catalog()
    full_maps = cat["unique_maps"]
    models = build_32_models_py()

    print("[1/5] Compiling Rust scanners & building all extracted streams...", flush=True)
    fixed_exe, sr_stride_exe = compile_binaries()
    streams, extract_stats = build_all_extracted_streams()
    manifest_path = WORK_DIR / "extracted_manifest.tsv"
    manifest_path.write_text(
        "".join(f"{name}\t{stride}\t{path}\n" for name, stride, path in streams),
        encoding="utf-8",
    )
    stream_texts = [(name, stride, path.read_text(encoding="ascii")) for name, stride, path in streams]
    total_windows = sum((len(t) - 97) // st + 1 for _, st, t in stream_texts)
    print(f"      Built {len(streams)} streams totaling {total_windows:,} 97-char windows.", flush=True)

    # ── Verify posting-list scanner against naive brute-force on a toy stream ──
    rng = random.Random(SEED)
    toy_txt = "".join(rng.choice(STD_ALPHABET) for _ in range(108))
    toy_p = WORK_DIR / "toy_oracle.alpha"
    toy_p.write_text(toy_txt, encoding="ascii")
    toy_m = WORK_DIR / "toy_manifest.tsv"
    toy_m.write_text(f"toy\t1\t{toy_p}\n", encoding="utf-8")
    pt_o = make_synthetic_pt(rng)
    ct_o = encrypt_fixed_97(pt_o, toy_txt[4:101], full_maps[17], models[29], 11)
    toy_b = WORK_DIR / "toy_batch.tsv"
    toy_b.write_text(f"k4\t{K4_CIPHERTEXT}\nplanted\t{ct_o}\n", encoding="utf-8")
    toy_out = WORK_DIR / "toy_out.json"
    subprocess.run(
        [
            str(fixed_exe),
            "--batch-cts",
            str(toy_b),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--crib-pt",
            CRIB_PT_24,
            "--maps",
            str(MAPS_92_TSV),
            "--manifest",
            str(toy_m),
            "--out",
            str(toy_out),
        ],
        check=True,
    )
    toy_res = json.loads(toy_out.read_text(encoding="utf-8"))
    for idx_t, ct_test in enumerate([K4_CIPHERTEXT, ct_o]):
        r_set = {
            (h["offset"], h["map_id"], h["model_id"], h["d"], h["ene"])
            for h in toy_res["results"][idx_t]["bc11_hits"]
        }
        p_set = set()
        for off in range(len(toy_txt) - 96):
            kw = toy_txt[off : off + 97]
            for mf in full_maps:
                for mdl in models:
                    for d in range(26):
                        pt_d = decrypt_fixed_97(ct_test, kw, mf, mdl, d)
                        if all(pt_d[63 + i] == CRIB_CHARS[63 + i] for i in range(11)):
                            ene = sum(1 for i in range(13) if pt_d[21 + i] == CRIB_CHARS[21 + i])
                            p_set.add((off, mf["id"], mdl["id"], d, ene))
        assert r_set == p_set, "Posting-list oracle mismatch!"
    print("      PASS: 3-difference 17,576-bucket posting-list oracle verified 100%.", flush=True)

    # ── Family 1: All 32 fixed models x 92 maps (Real K4 + 10 Positives + 50 Shuffles) ──
    print(f"[2/5] Scanning Family 1 (32 fixed models x 92 maps) on K4 + 10 positives + {N_SHUFFLES_FIXED32} shuffles...", flush=True)
    batch_cts: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    f1_truths = []
    for case_idx in range(10):
        mdl = models[(case_idx * 3 + rng.randrange(3)) % 32]
        mf = rng.choice(full_maps)
        s_idx = (case_idx * 11) % len(stream_texts)
        s_name, s_stride, s_txt = stream_texts[s_idx]
        n_w = (len(s_txt) - 97) // s_stride + 1
        off = rng.randrange(n_w) * s_stride
        d = rng.randrange(26)
        kw = s_txt[off : off + 97]
        pt_true = make_synthetic_pt(rng)
        ct_syn = encrypt_fixed_97(pt_true, kw, mf, mdl, d)
        batch_cts.append((f"pos_{case_idx}", ct_syn))
        f1_truths.append(
            {
                "case": case_idx,
                "stream": s_name,
                "offset": off,
                "map_id": mf["id"],
                "model": mdl["label"],
                "d": d,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_SHUFFLES_FIXED32):
        shuf_list = list(K4_CIPHERTEXT)
        random.Random(SEED + 1000 + s).shuffle(shuf_list)
        batch_cts.append((f"shuf_{s}", "".join(shuf_list)))

    f1_batch_file = WORK_DIR / "f1_batch_cts.tsv"
    f1_batch_file.write_text("".join(f"{tag}\t{ct}\n" for tag, ct in batch_cts), encoding="utf-8")
    f1_out_file = WORK_DIR / "f1_out.json"
    subprocess.run(
        [
            str(fixed_exe),
            "--batch-cts",
            str(f1_batch_file),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--crib-pt",
            CRIB_PT_24,
            "--maps",
            str(MAPS_92_TSV),
            "--manifest",
            str(manifest_path),
            "--out",
            str(f1_out_file),
        ],
        check=True,
    )
    f1_raw = json.loads(f1_out_file.read_text(encoding="utf-8"))
    f1_by_tag = {r["tag"]: r for r in f1_raw["results"]}

    f1_positives = []
    for tr in f1_truths:
        pr = f1_by_tag[f"pos_{tr['case']}"]
        assert pr["bc11_count"] >= 1
        top1 = pr["bc11_hits"][0]
        top1_kw = stream_texts[top1["stream_idx"]][2][top1["offset"] : top1["offset"] + 97]
        pt_pred = decrypt_fixed_97(tr["ct_syn"], top1_kw, full_maps[top1["map_id"]], models[top1["model_id"]], top1["d"])
        assert encrypt_fixed_97(pt_pred, top1_kw, full_maps[top1["map_id"]], models[top1["model_id"]], top1["d"]) == tr["ct_syn"]
        f1_positives.append(
            {
                "case": tr["case"],
                "planted_stream": tr["stream"],
                "planted_offset": tr["offset"],
                "planted_map_id": tr["map_id"],
                "planted_model": tr["model"],
                "bc11_candidates": pr["bc11_count"],
                "full24_candidates": pr["full24_count"],
                "holdout_ene_13": sum(1 for i in range(13) if pt_pred[21 + i] == tr["pt_true"][21 + i]),
                "unknown_73_recovered": sum(1 for i in range(97) if i not in CRIB_CHARS and pt_pred[i] == tr["pt_true"][i]),
                "exact_97_recovered": pt_pred == tr["pt_true"],
            }
        )

    f1_k4 = f1_by_tag["k4"]
    f1_shuffles = [f1_by_tag[f"shuf_{s}"] for s in range(N_SHUFFLES_FIXED32)]
    print(
        f"      Family 1 done in {f1_raw['elapsed_sec']:.2f}s! evals/ct={f1_raw['evaluations_per_ct']:,}, "
        f"pos={sum(p['exact_97_recovered'] for p in f1_positives)}/10, "
        f"K4 full24={f1_k4['full24_count']}, K4 bc11={f1_k4['bc11_count']}, "
        f"shuf bc11_sum={sum(x['bc11_count'] for x in f1_shuffles)}",
        flush=True,
    )

    # ── Family 2: Arbitrary Shared S_26 Alphabet (symbolic_routes) across ALL extracted windows ──
    # Pack every distinct 97-char window across all extracted streams into a single stride-97 block file
    # so zero cross-stream boundary windows are scanned and every extracted window is tested once!
    print("[3/5] Packing all extracted 97-char windows into exact stride-97 block file for S_26 scan...", flush=True)
    all_97_blocks: list[str] = []
    seen_blocks: set[str] = set()
    for name, st, txt in stream_texts:
        for off in range(0, len(txt) - 96, st):
            blk = txt[off : off + 97]
            if blk not in seen_blocks:
                seen_blocks.add(blk)
                all_97_blocks.append(blk)
    packed_file = WORK_DIR / "all_extracted_unique_blocks_stride97.alpha"
    packed_file.write_text("".join(all_97_blocks), encoding="ascii")
    print(f"      Total windows: {total_windows:,} -> Unique 97-char windows: {len(all_97_blocks):,}", flush=True)

    def run_sr_blocks(text_file: Path, ct_override: str | None = None, shuffle_seed: int | None = None) -> dict:
        cmd = [
            str(sr_stride_exe),
            "scan-maps",
            "--text",
            str(text_file),
            "--maps",
            str(MAPS_92_TSV),
            "--modes",
            "vig,beau,var",
            "--max-nodes",
            "2000000",
            "--max-witnesses",
            "5",
            "--threads",
            str(THREADS),
            "--stride",
            "97",
        ]
        if ct_override:
            cmd += ["--ct-override", ct_override]
        if shuffle_seed is not None:
            cmd += ["--shuffle-seed", str(shuffle_seed)]
        out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        hits = [
            {"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "sat": j["sat"], "hits": j["sat_hits"]}
            for j in out["jobs"]
            if j["sat"] > 0
        ]
        return {
            "windows_per_map": out["windows_per_map"],
            "num_jobs": out["num_jobs"],
            "total_elapsed_sec": out["total_elapsed_sec"],
            "total_sat": out["total_sat"],
            "total_unsat": out["total_unsat"],
            "total_unknown": out["total_unknown"],
            "total_nodes": out["total_nodes"],
            "sat_jobs": hits,
        }

    print("[4/5] Running Family 2 (arbitrary shared S_26 x 92 maps) positive controls & full K4 scan...", flush=True)
    # Positive controls on a 5,000-block subset + verify recovery at exact block offset
    pos_sub_count = min(5000, len(all_97_blocks))
    pos_sub_blocks = [all_97_blocks[(i * 131) % len(all_97_blocks)] for i in range(pos_sub_count)]
    pos_sub_file = WORK_DIR / "f2_pos_subset_stride97.alpha"
    pos_sub_file.write_text("".join(pos_sub_blocks), encoding="ascii")

    f2_positives = []
    for case_idx in range(10):
        b_idx = rng.randrange(pos_sub_count)
        kw = pos_sub_blocks[b_idx]
        mf = rng.choice(full_maps)
        mode = rng.choice(["vig", "beau", "var"])
        alpha_perm = list(string.ascii_uppercase)
        rng.shuffle(alpha_perm)
        r_map = {ch: i for i, ch in enumerate(alpha_perm)}
        d = rng.randrange(26)
        ct_arr = [rng.choice(string.ascii_uppercase) for _ in range(97)]
        for q, p_ch in enumerate(CRIB_PT_24):
            p_pos = 21 + q if q < 13 else 63 + (q - 13)
            k_ch = kw[mf["k_pos"][p_pos]]
            if mode == "vig":
                v = r_map[p_ch] + r_map[k_ch] + d
            elif mode == "beau":
                v = r_map[k_ch] - r_map[p_ch] - d
            else:
                v = r_map[p_ch] - r_map[k_ch] - d
            ct_arr[mf["c_pos"][p_pos]] = alpha_perm[v % 26]
        ct_syn = "".join(ct_arr)
        res_p = run_sr_blocks(pos_sub_file, ct_override=ct_syn)
        exp_off = b_idx * 97
        rec = any(
            j["map_id"] == mf["id"]
            and j["mode"] == mode
            and (j["sat"] > len(j["hits"]) or any(h["offset"] == exp_off for h in j["hits"]))
            for j in res_p["sat_jobs"]
        )
        assert rec, f"Family 2 positive {case_idx} failed!"
        f2_positives.append({"case": case_idx, "block_idx": b_idx, "map_id": mf["id"], "mode": mode, "recovered": rec})

    f2_k4 = run_sr_blocks(packed_file)
    assert f2_k4["total_unknown"] == 0, f"Unexpected UNKNOWN in Family 2: {f2_k4['total_unknown']}"

    # If any SAT hits exist in Family 2 (expected ~1-5 random coincidences across ~500k windows x 276 jobs),
    # reconstruct their witness plaintexts and record them alongside matched shuffles!
    print(
        f"      Family 2 K4 ({f2_k4['total_elapsed_sec']:.2f}s): unique_windows={f2_k4['windows_per_map']:,}, "
        f"evals={f2_k4['windows_per_map']*276:,}, sat={f2_k4['total_sat']}, unknown={f2_k4['total_unknown']}",
        flush=True,
    )

    print(f"[5/5] Running Family 2 {N_SHUFFLES_ANY_S26} full-scale shuffle controls...", flush=True)
    f2_shuffles = []
    for s in range(N_SHUFFLES_ANY_S26):
        sr_s = run_sr_blocks(packed_file, shuffle_seed=SEED + 3000 + s)
        f2_shuffles.append(
            {
                "shuffle_idx": s,
                "total_sat": sr_s["total_sat"],
                "total_unknown": sr_s["total_unknown"],
            }
        )
    print(
        f"      Family 2 shuffles: sat_counts={[x['total_sat'] for x in f2_shuffles]}",
        flush=True,
    )

    # Inspect any Family 2 K4 SAT witnesses (re-encrypt & measure unknown-73 IoC)
    f2_witness_audits = []
    for j in f2_k4["sat_jobs"]:
        mf = full_maps[j["map_id"]]
        mode = j["mode"]
        for h in j["hits"]:
            blk_idx = h["offset"] // 97
            kw = all_97_blocks[blk_idx]
            alpha = h["alphabet"]
            r_map = {ch: i for i, ch in enumerate(alpha)}
            # Note: solve_exact absorbs constant d into zero-point of r_map (so d = 0 in canonical witness!)
            pt_chars = []
            for p_pos in range(97):
                c_v = r_map[K4_CIPHERTEXT[mf["c_pos"][p_pos]]]
                k_v = r_map[kw[mf["k_pos"][p_pos]]]
                if mode == "vig":
                    p_v = (c_v - k_v) % 26
                elif mode == "beau":
                    p_v = (k_v - c_v) % 26
                else:
                    p_v = (c_v + k_v) % 26
                pt_chars.append(alpha[p_v])
            pt_cand = "".join(pt_chars)
            assert check_cribs(pt_cand) == (24, 24), f"Witness crib check failed: {check_cribs(pt_cand)}"
            # Re-encrypt all 97 chars independently
            re_ct = [""] * 97
            for p_pos in range(97):
                p_v = r_map[pt_cand[p_pos]]
                k_v = r_map[kw[mf["k_pos"][p_pos]]]
                if mode == "vig":
                    c_v = (p_v + k_v) % 26
                elif mode == "beau":
                    c_v = (k_v - p_v) % 26
                else:
                    c_v = (p_v - k_v) % 26
                re_ct[mf["c_pos"][p_pos]] = alpha[c_v]
            assert "".join(re_ct) == K4_CIPHERTEXT
            unk73 = "".join(pt_cand[i] for i in range(97) if i not in CRIB_CHARS)
            counts = [unk73.count(ch) for ch in STD_ALPHABET]
            ioc73 = sum(n * (n - 1) for n in counts) / (73 * 72)
            # Identify which stream(s) contain this block
            src_streams = []
            for s_name, st, s_txt in stream_texts:
                pos = s_txt.find(kw)
                if pos != -1 and (st == 1 or pos % st == 0):
                    src_streams.append(f"{s_name}@{pos}")
            f2_witness_audits.append(
                {
                    "map_id": j["map_id"],
                    "map_label": j["label"],
                    "mode": mode,
                    "alphabet": alpha,
                    "sources": src_streams[:5],
                    "key_97": kw,
                    "plaintext_97": pt_cand,
                    "unknown_73_ioc": round(ioc73, 5),
                    "nullity_p": h["nullity_p"],
                    "distinct_witnesses": h["distinct_witnesses"],
                }
            )

    summary = {
        "seed": SEED,
        "threads": THREADS,
        "total_wall_sec": round(time.time() - t_start, 3),
        "num_streams": len(streams),
        "total_raw_windows": total_windows,
        "unique_97char_windows": len(all_97_blocks),
        "extraction_stats": extract_stats,
        "family1_fixed_32models": {
            "num_models": 32,
            "num_maps": 92,
            "evaluations_per_ct": f1_raw["evaluations_per_ct"],
            "elapsed_sec": f1_raw["elapsed_sec"],
            "positive_controls_recovered": f"{sum(p['exact_97_recovered'] for p in f1_positives)}/{len(f1_positives)}",
            "positive_controls": f1_positives,
            "k4": f1_k4,
            "shuffle_controls": {
                "n": N_SHUFFLES_FIXED32,
                "shuffles_with_full24": sum(x["full24_count"] > 0 for x in f1_shuffles),
                "total_full24": sum(x["full24_count"] for x in f1_shuffles),
                "shuffles_with_bc11": sum(x["bc11_count"] > 0 for x in f1_shuffles),
                "total_bc11": sum(x["bc11_count"] for x in f1_shuffles),
            },
        },
        "family2_arbitrary_shared_s26": {
            "unique_windows_per_map": f2_k4["windows_per_map"],
            "num_jobs": f2_k4["num_jobs"],
            "evaluations_per_ct": f2_k4["windows_per_map"] * f2_k4["num_jobs"],
            "positive_controls_recovered": f"{sum(p['recovered'] for p in f2_positives)}/{len(f2_positives)}",
            "k4": f2_k4,
            "k4_witness_audits": f2_witness_audits,
            "shuffle_controls": {
                "n": N_SHUFFLES_ANY_S26,
                "shuffles_with_sat": sum(x["total_sat"] > 0 for x in f2_shuffles),
                "mean_sat": round(sum(x["total_sat"] for x in f2_shuffles) / N_SHUFFLES_ANY_S26, 2),
                "runs": f2_shuffles,
            },
        },
    }
    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONE in {summary['total_wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
