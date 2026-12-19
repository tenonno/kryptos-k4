#!/usr/bin/env python3
"""Part 1: Bookless German & Multilingual Running-Key Detection for Kryptos K4.

Builds n-gram (1-gram, 2-gram, 3-gram) Markov language models for German (both
AE/OE/UE/SS and A/O/U/S umlaut conventions), French, Latin, and English (reference)
from public-domain Project Gutenberg corpora cached in the system temp directory
(never stored inside the git repository).

Evaluates all 24-character key fragments induced by the official K4 cribs
(EASTNORTHEAST at 21..33, BERLINCLOCK at 63..73) across:
  - Identity (single-layer)
  - Physical 4x31 Kryptos ragged routes & K3 restricted routes (from carter_rk_routes)
  - All columnar transpositions w=2..7 (5,912 perms x fwd/inv, deduplicated)
  x 2 composition orders (rk_then_trans, trans_then_rk)
  x 6 cipher modes (STD/KRYPTOS x Vigenere/Beaufort/Variant Beaufort)

Includes:
  - Synthetic positive controls (real German Weltzeituhr running key on fake K4:
    single-layer AND columnar w=5) with strict assert verification.
  - 100-trial ciphertext-shuffle negative control across the exact same search space.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

# Limit BLAS/NumPy threads to <= 2 per task constraints
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.carter_rk_routes.routes import (
    build_route_catalog,
    encrypt_direct,
    invert_perm,
)

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(tempfile.gettempdir()) / "german_and_books_rk_cache" / "lm_corpora"
UA = {"User-Agent": "K4-Research-Audit/1.0 (academic cryptography study)"}

SIZE = 97
CRIB_POSITIONS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # len 24
CRIB_CHARS_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POSITIONS]

# Project Gutenberg public-domain corpora for language models
LM_CORPORA: dict[str, list[tuple[str, str]]] = {
    "DE": [
        ("pg2229_goethe_faust1.txt", "https://www.gutenberg.org/cache/epub/2229/pg2229.txt"),
        ("pg22367_kafka_verwandlung.txt", "https://www.gutenberg.org/cache/epub/22367/pg22367.txt"),
        ("pg7205_nietzsche_zarathustra.txt", "https://www.gutenberg.org/cache/epub/7205/pg7205.txt"),
    ],
    "FR": [
        ("pg17489_hugo_miserables1.txt", "https://www.gutenberg.org/cache/epub/17489/pg17489.txt"),
        ("pg5097_verne_20000lieues.txt", "https://www.gutenberg.org/cache/epub/5097/pg5097.txt"),
    ],
    "LA": [
        ("pg218_caesar_de_bello_gallico.txt", "https://www.gutenberg.org/cache/epub/218/pg218.txt"),
        ("pg227_virgil_aeneidos.txt", "https://www.gutenberg.org/cache/epub/227/pg227.txt"),
    ],
    "EN": [
        ("pg59783_smith_tutankhamen.txt", "https://www.gutenberg.org/cache/epub/59783/pg59783.txt"),
        ("pg1342_austen_pride.txt", "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"),
    ],
}

ALPHABETS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
MODES = ("vig", "beau", "var")
MODE_FULL = {"vig": "vigenere", "beau": "beaufort", "var": "variant"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strip_gutenberg_boilerplate(raw: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.IGNORECASE)
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.IGNORECASE)
    return raw[start_m.end() if start_m else 0 : end_m.start() if end_m else len(raw)]


def normalize_alpha(text: str, german_umlaut: str = "strip") -> str:
    """Normalize text to A-Z.

    german_umlaut:
      - 'expand': Ä->AE, Ö->OE, Ü->UE, ß->SS
      - 'strip':  Ä->A, Ö->O, Ü->U, ß->S
    """
    if german_umlaut == "expand":
        for src, dst in (
            ("Ä", "AE"), ("Ö", "OE"), ("Ü", "UE"),
            ("ä", "ae"), ("ö", "oe"), ("ü", "ue"),
            ("ß", "SS"), ("ẞ", "SS"),
        ):
            text = text.replace(src, dst)
    else:
        text = text.replace("ß", "S").replace("ẞ", "S")
    for src, dst in (
        ("\u00e6", "ae"), ("\u00c6", "AE"),
        ("\u0153", "oe"), ("\u0152", "OE"),
        ("\ufb01", "fi"), ("\ufb02", "fl"),
    ):
        text = text.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed.upper() if "A" <= ch <= "Z")


def fetch_cached(fname: str, url: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / fname
    if not p.exists():
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        p.write_bytes(data)
        print(f"[fetch] {fname}: {len(data):,} bytes")
    return p


class NgramModel:
    """Centered 2nd-order Markov (trigram + bigram + unigram) language model."""

    def __init__(self, name: str, text_az: str) -> None:
        self.name = name
        self.corpus_len = len(text_az)
        self.corpus_sha256 = sha256_bytes(text_az.encode("ascii"))

        arr = np.frombuffer(text_az.encode("ascii"), dtype=np.uint8) - 65
        c1 = np.bincount(arr, minlength=26).astype(np.float64)
        p1 = (c1 + 0.5) / (c1.sum() + 13.0)
        self.log_p1 = np.log(p1).astype(np.float32)

        idx2 = arr[:-1].astype(np.int32) * 26 + arr[1:].astype(np.int32)
        c2 = np.bincount(idx2, minlength=26 * 26).reshape(26, 26).astype(np.float64)
        p2_cond = (c2 + 0.5) / (c2.sum(axis=1, keepdims=True) + 13.0)
        self.log_p2_cond = np.log(p2_cond).astype(np.float32)

        p2_joint = (c2 + 0.5) / (c2.sum() + 0.5 * 676.0)
        self.log_p2_joint = np.log(p2_joint).astype(np.float32)

        idx3 = (
            arr[:-2].astype(np.int32) * 676
            + arr[1:-1].astype(np.int32) * 26
            + arr[2:].astype(np.int32)
        )
        c3 = np.bincount(idx3, minlength=26 ** 3).reshape(26, 26, 26).astype(np.float64)
        p3_cond = (c3 + 0.1) / (c3.sum(axis=2, keepdims=True) + 2.6)
        self.log_p3_cond = np.log(p3_cond).astype(np.float32)

        p3_joint = (c3 + 0.1) / (c3.sum() + 0.1 * 17576.0)
        self.log_p3_joint = np.log(p3_joint).astype(np.float32)

        # Uniform-random expectations for centering (so different run structures are comparable)
        self.mu1 = float(self.log_p1.mean())
        self.mu2 = float(self.log_p2_cond.mean())
        self.mu3 = float(self.log_p3_cond.mean())

        self.c_log_p1 = (self.log_p1 - self.mu1).astype(np.float32)
        self.c_log_p2 = (self.log_p2_cond - self.mu2).astype(np.float32)
        self.c_log_p3 = (self.log_p3_cond - self.mu3).astype(np.float32)

    def score_rk_then_trans_batch(self, keys: np.ndarray) -> np.ndarray:
        """Score (P, 24) uint8/int32 keys with fixed 13+11 contiguous runs (centered Markov-2 nats/char)."""
        # Segment 1: indices 0..12 (len 13)
        s = self.c_log_p1[keys[:, 0]] + self.c_log_p2[keys[:, 0], keys[:, 1]]
        for i in range(2, 13):
            s = s + self.c_log_p3[keys[:, i - 2], keys[:, i - 1], keys[:, i]]
        # Segment 2: indices 13..23 (len 11)
        s = s + self.c_log_p1[keys[:, 13]] + self.c_log_p2[keys[:, 13], keys[:, 14]]
        for i in range(15, 24):
            s = s + self.c_log_p3[keys[:, i - 2], keys[:, i - 1], keys[:, i]]
        return s / 24.0

    def score_rk_then_trans_details(self, key24: np.ndarray) -> dict:
        """Return detailed raw Markov-2, bigram, and trigram scores for a single 24-char key."""
        k = key24
        m2 = float(self.log_p1[k[0]] + self.log_p2_cond[k[0], k[1]])
        for i in range(2, 13):
            m2 += float(self.log_p3_cond[k[i - 2], k[i - 1], k[i]])
        m2 += float(self.log_p1[k[13]] + self.log_p2_cond[k[13], k[14]])
        for i in range(15, 24):
            m2 += float(self.log_p3_cond[k[i - 2], k[i - 1], k[i]])

        bi = sum(float(self.log_p2_joint[k[i], k[i + 1]]) for i in range(12))
        bi += sum(float(self.log_p2_joint[k[i], k[i + 1]]) for i in range(13, 23))

        tri = sum(float(self.log_p3_joint[k[i], k[i + 1], k[i + 2]]) for i in range(11))
        tri += sum(float(self.log_p3_joint[k[i], k[i + 1], k[i + 2]]) for i in range(13, 22))
        return {
            "markov2_raw_per_char": round(m2 / 24.0, 5),
            "bigram_joint_per_gram": round(bi / 22.0, 5),
            "trigram_joint_per_gram": round(tri / 20.0, 5),
        }

    def score_trans_then_rk_batch(
        self,
        keys_sorted: np.ndarray,
        adj1: np.ndarray,
        adj2: np.ndarray,
    ) -> np.ndarray:
        """Score (P, 24) keys sorted by key index j, using exact adjacency masks.

        adj1: bool (P, 23), True where j_sorted[:, m+1] == j_sorted[:, m] + 1
        adj2: bool (P, 22), True where adj1[:, m] & adj1[:, m+1]
        """
        s = self.c_log_p1[keys_sorted[:, 0]].copy()
        s += np.where(
            adj1[:, 0],
            self.c_log_p2[keys_sorted[:, 0], keys_sorted[:, 1]],
            self.c_log_p1[keys_sorted[:, 1]],
        )
        for m in range(2, 24):
            u = self.c_log_p1[keys_sorted[:, m]]
            b = self.c_log_p2[keys_sorted[:, m - 1], keys_sorted[:, m]]
            t = self.c_log_p3[keys_sorted[:, m - 2], keys_sorted[:, m - 1], keys_sorted[:, m]]
            s += np.where(adj2[:, m - 2], t, np.where(adj1[:, m - 1], b, u))
        return s / 24.0


def build_language_models() -> tuple[dict[str, NgramModel], dict]:
    models: dict[str, NgramModel] = {}
    meta: dict = {}
    for lang, files in LM_CORPORA.items():
        raw_parts: list[str] = []
        file_meta: list[dict] = []
        for fname, url in files:
            p = fetch_cached(fname, url)
            raw = p.read_text(encoding="utf-8", errors="replace")
            body = strip_gutenberg_boilerplate(raw)
            raw_parts.append(body)
            file_meta.append(
                {
                    "filename": fname,
                    "url": url,
                    "raw_bytes": p.stat().st_size,
                    "raw_sha256": sha256_bytes(p.read_bytes()),
                }
            )
        joined = "\n".join(raw_parts)
        if lang == "DE":
            az_ae = normalize_alpha(joined, german_umlaut="expand")
            az_sp = normalize_alpha(joined, german_umlaut="strip")
            models["DE_AE"] = NgramModel("DE_AE", az_ae)
            models["DE_SIMPLE"] = NgramModel("DE_SIMPLE", az_sp)
            meta["DE_AE"] = {
                "sources": file_meta,
                "umlaut_mode": "AE/OE/UE/SS",
                "corpus_chars": len(az_ae),
                "corpus_sha256": models["DE_AE"].corpus_sha256,
            }
            meta["DE_SIMPLE"] = {
                "sources": file_meta,
                "umlaut_mode": "A/O/U/S",
                "corpus_chars": len(az_sp),
                "corpus_sha256": models["DE_SIMPLE"].corpus_sha256,
            }
        else:
            az = normalize_alpha(joined, german_umlaut="strip")
            models[lang] = NgramModel(lang, az)
            meta[lang] = {
                "sources": file_meta,
                "corpus_chars": len(az),
                "corpus_sha256": models[lang].corpus_sha256,
            }
    return models, meta


def columnar_read_perm(n: int, width: int, col_order: tuple[int, ...]) -> list[int]:
    """Return perm `p` where reading row-major text by columns in `col_order` gives out[i] = text[p[i]]."""
    out: list[int] = []
    for c in col_order:
        idx = c
        while idx < n:
            out.append(idx)
            idx += width
    return out


def build_all_permutations() -> dict:
    """Construct deduplicated permutation families: identity, physical_4x31_k3, columnar_w2_7."""
    # Family 0: identity
    # Family 1: physical 4x31 + K3 routes from carter_rk_routes
    cat = build_route_catalog()
    phys_k3_names: list[str] = []
    phys_k3_perms: list[tuple[int, ...]] = []
    phys_k3_subfam: list[str] = []

    seen_global: dict[tuple[int, ...], str] = {}
    id_perm = tuple(range(SIZE))
    seen_global[id_perm] = "identity"

    for r in cat["unique_routes"]:
        p = tuple(r["perm"])
        if p == id_perm:
            continue
        if p not in seen_global:
            seen_global[p] = r["name"]
            phys_k3_names.append(r["name"])
            phys_k3_perms.append(p)
            phys_k3_subfam.append(r["family"])

    # Family 2: columnar transpositions w=2..7, all 5,912 perms x fwd/inv
    col_names: list[str] = []
    col_perms: list[tuple[int, ...]] = []
    raw_col_count = 0
    for w in range(2, 8):
        for col_order in itertools.permutations(range(w)):
            raw_col_count += 1
            p_fwd = tuple(columnar_read_perm(SIZE, w, col_order))
            p_inv = tuple(invert_perm(p_fwd))
            tag = "".join(str(x) for x in col_order)
            for direc, perm in (("fwd", p_fwd), ("inv", p_inv)):
                if perm not in seen_global:
                    name = f"col_w{w}_{tag}/{direc}"
                    seen_global[perm] = name
                    col_names.append(name)
                    col_perms.append(perm)

    return {
        "identity": {
            "names": ["identity"],
            "perms": np.array([id_perm], dtype=np.int32),
        },
        "phys_k3": {
            "names": phys_k3_names,
            "subfamilies": phys_k3_subfam,
            "perms": np.array(phys_k3_perms, dtype=np.int32),
        },
        "columnar_w2_7": {
            "names": col_names,
            "perms": np.array(col_perms, dtype=np.int32),
            "raw_column_perms": raw_col_count,
        },
    }


def build_cipher_tables() -> list[dict]:
    """Precompute lookup tables: table[c_az, p_az] -> k_az (all in 0..25 STD A-Z)."""
    tables: list[dict] = []
    for aname, alpha in ALPHABETS.items():
        idx = {ch: i for i, ch in enumerate(alpha)}
        a2i = np.array([idx[ch] for ch in STD_ALPHABET], dtype=np.int32)
        i2a = np.array([ord(ch) - 65 for ch in alpha], dtype=np.int32)
        for mode in MODES:
            tbl = np.zeros((26, 26), dtype=np.uint8)
            for c_az in range(26):
                ci = a2i[c_az]
                for p_az in range(26):
                    pi = a2i[p_az]
                    if mode == "vig":
                        ki = (ci - pi) % 26
                    elif mode == "beau":
                        ki = (ci + pi) % 26
                    else:  # var
                        ki = (pi - ci) % 26
                    tbl[c_az, p_az] = i2a[ki]
            tables.append(
                {
                    "label": f"{aname}/{mode}",
                    "alpha_name": aname,
                    "alpha": alpha,
                    "mode": mode,
                    "table": tbl,
                }
            )
    return tables


def precompute_family_geometry(perms: np.ndarray) -> dict:
    """Precompute crib-index arrays for both rk_then_trans and trans_then_rk."""
    # perm[p] = ciphertext index feeding plaintext position p
    c_pos_rk = perms[:, CRIB_POSITIONS]  # (P, 24)
    p_az_rk = np.array([ord(ch) - 65 for ch in CRIB_CHARS_LIST], dtype=np.uint8)  # (24,)

    # For trans_then_rk: key index is j = perm[p] for each crib p.
    # Sort j ascending per permutation so contiguous key runs are adjacent.
    sort_order = np.argsort(c_pos_rk, axis=1)  # (P, 24)
    j_sorted = np.take_along_axis(c_pos_rk, sort_order, axis=1)  # (P, 24)
    p_az_sorted = p_az_rk[sort_order]  # (P, 24)
    adj1 = (j_sorted[:, 1:] - j_sorted[:, :-1]) == 1  # (P, 23)
    adj2 = adj1[:, :-1] & adj1[:, 1:]  # (P, 22)

    return {
        "c_pos_rk": c_pos_rk,
        "p_az_rk": p_az_rk,
        "j_sorted": j_sorted,
        "p_az_sorted": p_az_sorted,
        "adj1": adj1,
        "adj2": adj2,
    }


def evaluate_ciphertext_family(
    ct_az: np.ndarray,
    geom: dict,
    cipher_tables: list[dict],
    models: dict[str, NgramModel],
    include_trans_then_rk: bool = True,
) -> dict[str, dict[str, tuple[float, int, int]]]:
    """Evaluate all perms x 6 modes for both orders; return best (score, mode_idx, perm_idx) per lang & order."""
    res: dict[str, dict[str, tuple[float, int, int]]] = {
        "rk_then_trans": {lang: (-1e9, -1, -1) for lang in models},
    }
    if include_trans_then_rk:
        res["trans_then_rk"] = {lang: (-1e9, -1, -1) for lang in models}

    # rk_then_trans
    c_rk = ct_az[geom["c_pos_rk"]]  # (P, 24)
    p_rk = geom["p_az_rk"]  # (24,)
    for m_idx, ct_info in enumerate(cipher_tables):
        keys = ct_info["table"][c_rk, p_rk]  # (P, 24)
        for lang, mdl in models.items():
            scores = mdl.score_rk_then_trans_batch(keys)
            best_i = int(np.argmax(scores))
            best_v = float(scores[best_i])
            if best_v > res["rk_then_trans"][lang][0]:
                res["rk_then_trans"][lang] = (best_v, m_idx, best_i)

    # trans_then_rk
    if include_trans_then_rk:
        c_tr = ct_az[geom["j_sorted"]]  # (P, 24)
        p_tr = geom["p_az_sorted"]  # (P, 24)
        adj1 = geom["adj1"]
        adj2 = geom["adj2"]
        for m_idx, ct_info in enumerate(cipher_tables):
            keys_s = ct_info["table"][c_tr, p_tr]  # (P, 24)
            for lang, mdl in models.items():
                scores = mdl.score_trans_then_rk_batch(keys_s, adj1, adj2)
                best_i = int(np.argmax(scores))
                best_v = float(scores[best_i])
                if best_v > res["trans_then_rk"][lang][0]:
                    res["trans_then_rk"][lang] = (best_v, m_idx, best_i)

    return res


def top_k_candidates(
    ct_az: np.ndarray,
    names: list[str],
    geom: dict,
    cipher_tables: list[dict],
    mdl: NgramModel,
    order: str,
    k: int = 10,
) -> list[dict]:
    """Extract top-k candidates with recovered key fragments and detailed scores."""
    cands: list[tuple[float, int, int, np.ndarray]] = []
    if order == "rk_then_trans":
        c_rk = ct_az[geom["c_pos_rk"]]
        p_rk = geom["p_az_rk"]
        for m_idx, ct_info in enumerate(cipher_tables):
            keys = ct_info["table"][c_rk, p_rk]
            scores = mdl.score_rk_then_trans_batch(keys)
            top_idx = np.argsort(scores)[-k:][::-1]
            for pi in top_idx:
                cands.append((float(scores[pi]), m_idx, int(pi), keys[pi]))
    else:
        c_tr = ct_az[geom["j_sorted"]]
        p_tr = geom["p_az_sorted"]
        adj1 = geom["adj1"]
        adj2 = geom["adj2"]
        for m_idx, ct_info in enumerate(cipher_tables):
            keys_s = ct_info["table"][c_tr, p_tr]
            scores = mdl.score_trans_then_rk_batch(keys_s, adj1, adj2)
            top_idx = np.argsort(scores)[-k:][::-1]
            for pi in top_idx:
                cands.append((float(scores[pi]), m_idx, int(pi), keys_s[pi]))

    cands.sort(key=lambda x: x[0], reverse=True)
    out: list[dict] = []
    for score, m_idx, pi, key_vec in cands[:k]:
        key_str = "".join(chr(int(v) + 65) for v in key_vec)
        entry: dict = {
            "score_centered_markov2": round(score, 5),
            "route": names[pi],
            "order": order,
            "cipher": cipher_tables[m_idx]["label"],
        }
        if order == "rk_then_trans":
            entry["key_ene_13"] = key_str[:13]
            entry["key_bc_11"] = key_str[13:]
            entry.update(mdl.score_rk_then_trans_details(key_vec))
        else:
            j_s = geom["j_sorted"][pi]
            runs: list[str] = []
            cur = [key_str[0]]
            for m in range(1, 24):
                if j_s[m] == j_s[m - 1] + 1:
                    cur.append(key_str[m])
                else:
                    runs.append("".join(cur))
                    cur = [key_str[m]]
            runs.append("".join(cur))
            entry["key_runs"] = runs
            entry["n_adj_bigrams"] = int(geom["adj1"][pi].sum())
            entry["n_adj_trigrams"] = int(geom["adj2"][pi].sum())
        out.append(entry)
    return out


def run_synthetic_positive_controls(
    fams: dict,
    geoms: dict,
    cipher_tables: list[dict],
    de_model: NgramModel,
) -> dict:
    """Verify 100% bookless top detection of real German Weltzeituhr running keys."""
    rng = random.Random(20261207)
    # Construct a 97-char fake English plaintext with exact official K4 cribs
    pt_chars = [rng.choice(STD_ALPHABET) for _ in range(SIZE)]
    for start, word in CRIBS.items():
        for i, ch in enumerate(word):
            pt_chars[start + i] = ch
    fake_pt = "".join(pt_chars)

    # Real German description of the Berlin Weltzeituhr (97 chars A-Z, AE/OE/UE/SS)
    german_key_raw = (
        "Die Weltzeituhr auf dem Alexanderplatz in Berlin zeigt die Uhrzeiten "
        "von vierundzwanzig Zeitzonen der ganzen Erde gleichzeitig an."
    )
    german_key = normalize_alpha(german_key_raw, german_umlaut="expand")[:SIZE]
    assert len(german_key) == SIZE

    results: dict = {
        "german_key_97": german_key,
        "key_at_ene_21_33": german_key[21:34],
        "key_at_bc_63_73": german_key[63:74],
        "tests": {},
    }

    # Test 1: Single-layer (Identity) KRY/vig
    id_perm = list(range(SIZE))
    ct1 = encrypt_direct(fake_pt, german_key, id_perm, "rk_then_trans", "fwd", KRYPTOS_ALPHABET, "vigenere")
    ct1_az = np.frombuffer(ct1.encode("ascii"), dtype=np.uint8) - 65

    best_all_1: list[tuple[float, str, str, str]] = []
    for fname in ("identity", "phys_k3", "columnar_w2_7"):
        for order in ("rk_then_trans", "trans_then_rk"):
            if fname == "identity" and order == "trans_then_rk":
                continue
            top = top_k_candidates(ct1_az, fams[fname]["names"], geoms[fname], cipher_tables, de_model, order, k=3)
            for t in top:
                best_all_1.append((t["score_centered_markov2"], fname, t["route"], f"{t['order']}|{t['cipher']}"))
    best_all_1.sort(reverse=True)
    top1 = best_all_1[0]
    assert top1[2] == "identity" and top1[3] == "rk_then_trans|KRY/vig", f"Single-layer German synth failed: {best_all_1[:5]}"
    results["tests"]["single_layer_identity_KRY_vig"] = {
        "detected_rank1": True,
        "top1_score": top1[0],
        "top2_score": best_all_1[1][0],
        "margin": round(top1[0] - best_all_1[1][0], 5),
        "top1_config": f"{top1[2]}|{top1[3]}",
        "top2_config": f"{best_all_1[1][2]}|{best_all_1[1][3]}",
    }

    # Test 2: Columnar w=5 (perm 2,0,4,1,3, inv) + rk_then_trans + STD/beau
    w5_col_order = (2, 0, 4, 1, 3)
    w5_perm = invert_perm(columnar_read_perm(SIZE, 5, w5_col_order))
    target_route_name = "col_w5_20413/inv"
    ct2 = encrypt_direct(fake_pt, german_key, w5_perm, "rk_then_trans", "fwd", STD_ALPHABET, "beaufort")
    ct2_az = np.frombuffer(ct2.encode("ascii"), dtype=np.uint8) - 65

    best_all_2: list[tuple[float, str, str, str]] = []
    for fname in ("identity", "phys_k3", "columnar_w2_7"):
        for order in ("rk_then_trans", "trans_then_rk"):
            if fname == "identity" and order == "trans_then_rk":
                continue
            top = top_k_candidates(ct2_az, fams[fname]["names"], geoms[fname], cipher_tables, de_model, order, k=3)
            for t in top:
                best_all_2.append((t["score_centered_markov2"], fname, t["route"], f"{t['order']}|{t['cipher']}"))
    best_all_2.sort(reverse=True)
    top2 = best_all_2[0]
    assert top2[2] == target_route_name and top2[3] == "rk_then_trans|STD/beau", f"Columnar w=5 German synth failed: {best_all_2[:5]}"
    results["tests"]["columnar_w5_rk_then_trans_STD_beau"] = {
        "detected_rank1": True,
        "top1_score": top2[0],
        "top2_score": best_all_2[1][0],
        "margin": round(top2[0] - best_all_2[1][0], 5),
        "top1_config": f"{top2[2]}|{top2[3]}",
        "top2_config": f"{best_all_2[1][2]}|{best_all_2[1][3]}",
    }

    # Test 3: Columnar w=5 + trans_then_rk + KRY/vig (using fwd perm so p and p+5 are adjacent in K!)
    w5_perm_fwd = columnar_read_perm(SIZE, 5, w5_col_order)
    target_route_3 = "col_w5_20413/fwd"
    ct3 = encrypt_direct(fake_pt, german_key, w5_perm_fwd, "trans_then_rk", "fwd", KRYPTOS_ALPHABET, "vigenere")
    ct3_az = np.frombuffer(ct3.encode("ascii"), dtype=np.uint8) - 65
    top3_list = top_k_candidates(ct3_az, fams["columnar_w2_7"]["names"], geoms["columnar_w2_7"], cipher_tables, de_model, "trans_then_rk", k=10)
    found_rank_3 = next(
        (i + 1 for i, t in enumerate(top3_list) if t["route"] == target_route_3 and t["cipher"] == "KRY/vig"),
        None,
    )
    results["tests"]["columnar_w5_trans_then_rk_KRY_vig"] = {
        "target_config": f"{target_route_3}|trans_then_rk|KRY/vig",
        "detected_in_top10_rank": found_rank_3,
        "top1": top3_list[0],
    }

    print(
        f"[synth] PASS: identity rank #1 (margin +{results['tests']['single_layer_identity_KRY_vig']['margin']}), "
        f"col_w5 rk_then_trans rank #1 (margin +{results['tests']['columnar_w5_rk_then_trans_STD_beau']['margin']}), "
        f"col_w5 trans_then_rk rank={found_rank_3}"
    )
    return results


def main() -> None:
    t0 = time.time()
    print("=== Part 1: Bookless German & Multilingual Running-Key Detection ===")

    models, lm_meta = build_language_models()
    for lname, m in models.items():
        print(f"[lm] {lname:10s}: {m.corpus_len:9,d} chars | mu1={m.mu1:.3f} mu2={m.mu2:.3f} mu3={m.mu3:.3f}")

    fams = build_all_permutations()
    geoms = {fname: precompute_family_geometry(f["perms"]) for fname, f in fams.items()}
    cipher_tables = build_cipher_tables()

    n_id = len(fams["identity"]["names"])
    n_pk = len(fams["phys_k3"]["names"])
    n_col = len(fams["columnar_w2_7"]["names"])
    total_unique_perms = n_id + n_pk + n_col
    total_configs = (n_id * 1 + (n_pk + n_col) * 2) * len(cipher_tables)
    print(
        f"[space] unique perms: identity={n_id}, phys_k3={n_pk}, columnar_w2_7={n_col} "
        f"(total={total_unique_perms:,}, total cipher configs={total_configs:,})"
    )

    # 1. Synthetic positive controls (with strict asserts)
    synth_res = run_synthetic_positive_controls(fams, geoms, cipher_tables, models["DE_AE"])

    # 2. Evaluate actual K4 ciphertext
    k4_az = np.frombuffer(K4_CIPHERTEXT.encode("ascii"), dtype=np.uint8) - 65
    k4_obs: dict = {}
    k4_top: dict = {}
    for fname in ("identity", "phys_k3", "columnar_w2_7"):
        inc_tr = fname != "identity"
        k4_obs[fname] = evaluate_ciphertext_family(k4_az, geoms[fname], cipher_tables, models, include_trans_then_rk=inc_tr)
        k4_top[fname] = {}
        for order in ("rk_then_trans", "trans_then_rk"):
            if fname == "identity" and order == "trans_then_rk":
                continue
            k4_top[fname][order] = {}
            for lang, mdl in models.items():
                k4_top[fname][order][lang] = top_k_candidates(
                    k4_az, fams[fname]["names"], geoms[fname], cipher_tables, mdl, order, k=5
                )

    # 3. 100-trial shuffle negative control across exact same search space
    n_shuffles = 100
    rng = random.Random(20261207)
    null_max: dict[str, dict[str, dict[str, list[float]]]] = {}
    for fname in ("identity", "phys_k3", "columnar_w2_7"):
        null_max[fname] = {"rk_then_trans": {lang: [] for lang in models}}
        if fname != "identity":
            null_max[fname]["trans_then_rk"] = {lang: [] for lang in models}

    t_shuf = time.time()
    base_list = list(k4_az)
    for s_idx in range(n_shuffles):
        shuffled = base_list[:]
        rng.shuffle(shuffled)
        sh_az = np.array(shuffled, dtype=np.uint8)
        for fname in ("identity", "phys_k3", "columnar_w2_7"):
            inc_tr = fname != "identity"
            r = evaluate_ciphertext_family(sh_az, geoms[fname], cipher_tables, models, include_trans_then_rk=inc_tr)
            for order, ldict in r.items():
                for lang, (val, _, _) in ldict.items():
                    null_max[fname][order][lang].append(val)
        if (s_idx + 1) % 25 == 0:
            print(f"[null] {s_idx + 1}/{n_shuffles} shuffles done ({time.time() - t_shuf:.1f}s)")

    # Summarize significance per family, order, language
    summary: dict = {}
    for fname in ("identity", "phys_k3", "columnar_w2_7"):
        summary[fname] = {}
        for order in null_max[fname]:
            summary[fname][order] = {}
            for lang in models:
                obs_val, m_idx, p_idx = k4_obs[fname][order][lang]
                nulls = np.array(null_max[fname][order][lang], dtype=np.float64)
                n_mean = float(nulls.mean())
                n_std = float(nulls.std(ddof=1)) if len(nulls) > 1 else 1e-9
                n_max = float(nulls.max())
                z = (obs_val - n_mean) / max(n_std, 1e-9)
                p_emp = float((1 + np.sum(nulls >= obs_val)) / (n_shuffles + 1))
                summary[fname][order][lang] = {
                    "k4_best_score": round(obs_val, 5),
                    "k4_best_route": fams[fname]["names"][p_idx],
                    "k4_best_cipher": cipher_tables[m_idx]["label"],
                    "null_mean": round(n_mean, 5),
                    "null_std": round(n_std, 5),
                    "null_max": round(n_max, 5),
                    "z_score": round(z, 3),
                    "p_empirical": round(p_emp, 4),
                    "top5": k4_top[fname][order][lang],
                }

    elapsed = round(time.time() - t0, 2)
    payload = {
        "elapsed_seconds": elapsed,
        "search_space": {
            "identity_perms": n_id,
            "phys_k3_perms": n_pk,
            "columnar_w2_7_unique_perms": n_col,
            "columnar_w2_7_raw_col_perms": fams["columnar_w2_7"]["raw_column_perms"],
            "total_unique_perms": total_unique_perms,
            "cipher_modes": [c["label"] for c in cipher_tables],
            "total_unique_cipher_configs": total_configs,
            "n_shuffles": n_shuffles,
        },
        "language_models": lm_meta,
        "synthetic_positive_controls": synth_res,
        "results": summary,
    }

    out_path = OUT_DIR / "part1_results.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Part 1 Summary (elapsed {elapsed:.2f}s) ===")
    for fname in ("identity", "phys_k3", "columnar_w2_7"):
        for order in summary[fname]:
            print(f"\n[{fname} | {order}]")
            for lang in ("DE_AE", "DE_SIMPLE", "FR", "LA", "EN"):
                s = summary[fname][order][lang]
                print(
                    f"  {lang:9s}: K4={s['k4_best_score']:+.4f} vs null={s['null_mean']:+.4f}±{s['null_std']:.4f} "
                    f"(max {s['null_max']:+.4f}) | z={s['z_score']:+.2f} p={s['p_empirical']:.4f} "
                    f"| {s['k4_best_route']} {s['k4_best_cipher']}"
                )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
