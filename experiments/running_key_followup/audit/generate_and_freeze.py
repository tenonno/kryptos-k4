"""Train strictly disjoint character LM, generate paired natural-passage
running-key benchmark (positives, matched shuffles, and 3 structured decoys),
and freeze protocol + public/truth artifacts with SHA-256 hashes.

Strictly self-contained under experiments/running_key_followup/audit/.
Max threads: 1 (deterministic).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import (
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    recover_key_stream,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)
from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET

AUDIT_DIR = Path(__file__).resolve().parent
DATASET_DIR = AUDIT_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

MASTER_SEED = 0x20261207A0D17001
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]  # 6 configs

# Real English keywords (lengths 8..13) for K1/K2-style periodic decoy
ENGLISH_KEYWORDS = [
    "PALIMPSEST", "ABSCISSA", "LABYRINTH", "CLOCKWORK", "MONUMENTAL",
    "MERIDIAN", "PENDULUM", "ARCHAEOLOGY", "SHADOWBOX", "COMPASSION",
    "NIGHTFALL", "LANTERNED", "OBELISKS", "SANDSTORM", "DISCOVERY",
    "CIPHERTEXT", "BERLINWALL", "NORTHWEST", "CHRONICLE", "SCULPTURE",
    "TAPESTRY", "MANUSCRIPT", "THRESHOLD", "BLUEPRINT",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encrypt_stream(pt: str, key: str, alphabet: str, mode: str) -> str:
    idx = {c: i for i, c in enumerate(alphabet)}
    out = []
    for i, p_ch in enumerate(pt):
        p = idx[p_ch]
        k = idx[key[i % len(key)]]
        if mode == "vigenere":
            c = (p + k) % 26
        elif mode == "beaufort":
            c = (k - p) % 26
        elif mode == "variant":
            c = (p - k) % 26
        else:
            raise ValueError(mode)
        out.append(alphabet[c])
    return "".join(out)


def decrypt_stream(ct: str, key: str, alphabet: str, mode: str) -> str:
    if mode == "vigenere":
        return vigenere_decrypt(ct, key, alphabet)
    elif mode == "beaufort":
        return beaufort_decrypt(ct, key, alphabet)
    elif mode == "variant":
        return variant_beaufort_decrypt(ct, key, alphabet)
    raise ValueError(mode)


def encrypt_autokey_pt(pt: str, primer: str, alphabet: str, mode: str) -> str:
    key_stream = primer + pt[:-len(primer)]
    assert len(key_stream) == len(pt)
    return encrypt_stream(pt, key_stream, alphabet, mode)


def train_disjoint_lm(train_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Train order-0..3 (1/2/3/4-gram) smoothed character LM strictly on train split,
    and measure empirical entropy rates h_0..h_3 (in-sample and leave-one-author-out).
    """
    c1 = np.zeros(26, dtype=np.int64)
    c2 = np.zeros((26, 26), dtype=np.int64)
    c3 = np.zeros((26, 26, 26), dtype=np.int64)
    c4 = np.zeros((26, 26, 26, 26), dtype=np.int64)

    per_author_arrs: list[tuple[str, np.ndarray]] = []
    for entry in train_entries:
        txt = Path(entry["alpha_path"]).read_text(encoding="ascii")
        arr = np.frombuffer(txt.encode("ascii"), dtype=np.uint8) - ord("A")
        per_author_arrs.append((entry["author"], arr))

        np.add.at(c1, arr, 1)
        np.add.at(c2, (arr[:-1], arr[1:]), 1)
        np.add.at(c3, (arr[:-2], arr[1:-1], arr[2:]), 1)
        np.add.at(c4, (arr[:-3], arr[1:-2], arr[2:-1], arr[3:]), 1)

    alpha123 = 0.05
    alpha4 = 0.01

    p1 = (c1 + alpha123) / (c1.sum() + 26 * alpha123)
    p2 = (c2 + alpha123) / (c2.sum(axis=-1, keepdims=True) + 26 * alpha123)
    p3 = (c3 + alpha123) / (c3.sum(axis=-1, keepdims=True) + 26 * alpha123)
    p4 = (c4 + alpha4) / (c4.sum(axis=-1, keepdims=True) + 26 * alpha4)

    log_unif = -math.log(26.0)
    # Centered log-likelihoods (nats relative to uniform)
    ll1 = np.log(p1) - log_unif
    ll2 = np.log(p2) - log_unif
    ll3 = np.log(p3) - log_unif
    ll4 = np.log(p4) - log_unif

    # Leave-one-author-out cross-entropy (bits/char) on train split
    loao_h = {0: [], 1: [], 2: [], 3: []}
    ln2 = math.log(2.0)
    for author, arr in per_author_arrs:
        # Subtract this author's counts from totals
        a1 = np.bincount(arr, minlength=26)
        a2 = np.zeros((26, 26), dtype=np.int64)
        np.add.at(a2, (arr[:-1], arr[1:]), 1)
        a3 = np.zeros((26, 26, 26), dtype=np.int64)
        np.add.at(a3, (arr[:-2], arr[1:-1], arr[2:]), 1)
        a4 = np.zeros((26, 26, 26, 26), dtype=np.int64)
        np.add.at(a4, (arr[:-3], arr[1:-2], arr[2:-1], arr[3:]), 1)

        t1 = c1 - a1
        t2 = c2 - a2
        t3 = c3 - a3
        t4 = c4 - a4

        q1 = (t1 + alpha123) / (t1.sum() + 26 * alpha123)
        q2 = (t2 + alpha123) / (t2.sum(axis=-1, keepdims=True) + 26 * alpha123)
        q3 = (t3 + alpha123) / (t3.sum(axis=-1, keepdims=True) + 26 * alpha123)
        q4 = (t4 + alpha4) / (t4.sum(axis=-1, keepdims=True) + 26 * alpha4)

        loao_h[0].append(float(-np.mean(np.log(q1[arr])) / ln2))
        loao_h[1].append(float(-np.mean(np.log(q2[arr[:-1], arr[1:]])) / ln2))
        loao_h[2].append(float(-np.mean(np.log(q3[arr[:-2], arr[1:-1], arr[2:]])) / ln2))
        loao_h[3].append(float(-np.mean(np.log(q4[arr[:-3], arr[1:-2], arr[2:-1], arr[3:]])) / ln2))

    lm_path = AUDIT_DIR / "train_lm.npz"
    np.savez_compressed(lm_path, ll1=ll1, ll2=ll2, ll3=ll3, ll4=ll4, p1=p1)

    return {
        "lm_path": str(lm_path),
        "lm_sha256": sha256_file(lm_path),
        "train_total_chars": int(c1.sum()),
        "alpha123": alpha123,
        "alpha4": alpha4,
        "loao_entropy_bits_per_char": {
            f"h{k}": {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4)}
            for k, v in loao_h.items()
        },
    }


def main() -> None:
    manifest_path = AUDIT_DIR / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_books = manifest["train"]
    pt_books = manifest["test_pt"]
    key_books = manifest["test_key"]

    n_clusters = min(len(pt_books), len(key_books))
    assert n_clusters >= 20, f"Need at least 20 independent work-pairs, got {n_clusters}"
    pt_books = pt_books[:n_clusters]
    key_books = key_books[:n_clusters]

    # Assert strict disjointness
    train_ids = {b["pg_id"] for b in train_books}
    pt_ids = {b["pg_id"] for b in pt_books}
    key_ids = {b["pg_id"] for b in key_books}
    assert not (train_ids & pt_ids) and not (train_ids & key_ids) and not (pt_ids & key_ids)

    print(f"Training disjoint LM on {len(train_books)} works ({manifest['counts']['train_total_chars']:,} chars)...")
    lm_info = train_disjoint_lm(train_books)
    print("LOAO empirical entropy rates (bits/char):", lm_info["loao_entropy_bits_per_char"])

    rng = random.Random(MASTER_SEED)
    passages_per_cluster = 2  # 2 non-overlapping contiguous 97-char passages per work-pair

    raw_trials: list[dict[str, Any]] = []
    for cluster_idx in range(n_clusters):
        pt_book = pt_books[cluster_idx]
        key_book = key_books[cluster_idx]
        pt_text = Path(pt_book["alpha_path"]).read_text(encoding="ascii")
        key_text = Path(key_book["alpha_path"]).read_text(encoding="ascii")

        # Balanced tableau/mode assignment across independent work-pairs
        alpha_name, mode = BASE_CONFIGS[cluster_idx % len(BASE_CONFIGS)]
        alphabet = ALPHABETS[alpha_name]
        period = [8, 10, 11, 13][cluster_idx % 4]
        kw = ENGLISH_KEYWORDS[cluster_idx % len(ENGLISH_KEYWORDS)]

        # 2 strictly non-overlapping contiguous regions (around 25% and 70% of each book)
        for p_idx, frac in enumerate((0.25, 0.70)):
            pt_base = int(len(pt_text) * frac)
            pt_off = pt_base + rng.randint(0, min(2000, max(0, len(pt_text) - pt_base - 200)))
            key_base = int(len(key_text) * frac)
            key_off = key_base + rng.randint(0, min(2000, max(0, len(key_text) - key_base - 200)))

            pt97 = pt_text[pt_off : pt_off + 97]
            key97 = key_text[key_off : key_off + 97]
            assert len(pt97) == 97 and len(key97) == 97

            crib13 = pt97[21:34]
            crib11 = pt97[63:74]
            pair_id = f"pair_{cluster_idx:02d}_p{p_idx}"

            # 1. Positive: True Running Key
            ct_pos = encrypt_stream(pt97, key97, alphabet, mode)
            assert decrypt_stream(ct_pos, key97, alphabet, mode) == pt97

            # 2. Matched Null: Fisher-Yates ciphertext-composition shuffle
            ct_shuf_list = list(ct_pos)
            rng.shuffle(ct_shuf_list)
            ct_null = "".join(ct_shuf_list)
            assert sorted(ct_null) == sorted(ct_pos)

            # 3. Decoy A: Periodic polyalphabetic with uniform random key (period in {8,10,11,13})
            rand_key = "".join(rng.choice(STD_ALPHABET) for _ in range(period))
            ct_per_rand = encrypt_stream(pt97, rand_key, alphabet, mode)
            assert decrypt_stream(ct_per_rand, rand_key, alphabet, mode) == pt97

            # 4. Decoy B: K1/K2-style Periodic polyalphabetic with real English keyword
            ct_per_word = encrypt_stream(pt97, kw, alphabet, mode)
            assert decrypt_stream(ct_per_word, kw, alphabet, mode) == pt97

            # 5. Decoy C: Plaintext-Autokey with random primer of length `period`
            primer = "".join(rng.choice(STD_ALPHABET) for _ in range(period))
            ct_autokey = encrypt_autokey_pt(pt97, primer, alphabet, mode)
            # Verify round-trip at crib positions via implied key
            expected_ak_key = primer + pt97[:-len(primer)]
            assert decrypt_stream(ct_autokey, expected_ak_key, alphabet, mode) == pt97

            common = {
                "work_cluster_id": cluster_idx,
                "passage_idx": p_idx,
                "pair_id": pair_id,
                "alphabet": alpha_name,
                "mode": mode,
                "pt_pg_id": pt_book["pg_id"],
                "pt_author": pt_book["author"],
                "pt_offset": pt_off,
                "key_pg_id": key_book["pg_id"],
                "key_author": key_book["author"],
                "key_offset": key_off,
                "crib_13": crib13,
                "crib_11": crib11,
                "plaintext_97": pt97,
            }

            raw_trials.append({**common, "condition": "positive_rk", "ciphertext_97": ct_pos, "key_97": key97})
            raw_trials.append({**common, "condition": "null_shuffle", "ciphertext_97": ct_null, "key_97": None})
            raw_trials.append({**common, "condition": "decoy_periodic_rand", "ciphertext_97": ct_per_rand, "period": period, "key_97": (rand_key * 15)[:97]})
            raw_trials.append({**common, "condition": "decoy_periodic_word", "ciphertext_97": ct_per_word, "period": len(kw), "keyword": kw, "key_97": (kw * 15)[:97]})
            raw_trials.append({**common, "condition": "decoy_autokey", "ciphertext_97": ct_autokey, "primer_len": period, "key_97": expected_ak_key})

    # Anonymize and shuffle trial order
    rng.shuffle(raw_trials)
    public_lines = ["trial_id\tciphertext_97\tcrib_13\tcrib_11"]
    truth_records: list[dict[str, Any]] = []
    for idx, tr in enumerate(raw_trials):
        tid = f"trial_{idx:03d}"
        public_lines.append(f"{tid}\t{tr['ciphertext_97']}\t{tr['crib_13']}\t{tr['crib_11']}")
        truth_records.append({"trial_id": tid, **tr})

    public_path = DATASET_DIR / "public.tsv"
    truth_path = DATASET_DIR / "truth.json"
    public_path.write_text("\n".join(public_lines) + "\n", encoding="utf-8")
    truth_path.write_text(json.dumps(truth_records, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_type": "independent_replayable_power_benchmark_frozen_before_inference",
        "scope_note": (
            "Independent bookless detectability & decoy-separation power benchmark using "
            "contiguous natural English passages from strictly disjoint authors/works. "
            "Not a search for K4 candidate books."
        ),
        "design": {
            "independent_work_clusters": n_clusters,
            "passages_per_cluster": passages_per_cluster,
            "total_passage_pairs": n_clusters * passages_per_cluster,
            "conditions_per_pair": 5,
            "condition_names": [
                "positive_rk",
                "null_shuffle",
                "decoy_periodic_rand",
                "decoy_periodic_word",
                "decoy_autokey",
            ],
            "total_anonymous_trials": len(truth_records),
            "crib_geometry": {"segment_1_0idx": [21, 34], "len_1": 13, "segment_2_0idx": [63, 74], "len_2": 11, "total_exposed": 24},
            "tableaux_balanced": [f"{a}/{m}" for a, m in BASE_CONFIGS],
            "master_seed_hex": hex(MASTER_SEED),
        },
        "disjoint_training_lm": lm_info,
        "predetermined_primary_metrics": [
            "Work-cluster-bootstrapped ROC-AUC and TPR at fixed FPR (alpha=0.05, 0.01) for positive_rk vs null_shuffle using 11-char, 13-char, and 24-char (13+11) exposed cribs under both M=1 (oracle tableau) and M=6 (unknown K1/K2-style tableau).",
            "Decoy false-positive / separation rates against decoy_periodic_rand, decoy_periodic_word, and decoy_autokey (before and after blind periodicity/autokey filters).",
            "Multiple-testing power degradation across effective hypothesis space sizes M in {1, 6, 12, 276, 142170} via extreme-value / Bonferroni null calibration.",
        ],
        "frozen_hashes_sha256": {
            "corpus_manifest_json": sha256_file(manifest_path),
            "generate_and_freeze_py": sha256_file(Path(__file__)),
            "train_lm_npz": lm_info["lm_sha256"],
            "public_tsv": sha256_file(public_path),
            "truth_json": sha256_file(truth_path),
        },
    }

    proto_path = AUDIT_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(truth_records)} anonymous trials across {n_clusters} independent work-clusters.")
    print(f"Protocol SHA-256: {sha256_file(proto_path)}")
    print(f"public.tsv SHA-256: {protocol['frozen_hashes_sha256']['public_tsv']}")
    print(f"truth.json SHA-256: {protocol['frozen_hashes_sha256']['truth_json']}")


if __name__ == "__main__":
    main()
