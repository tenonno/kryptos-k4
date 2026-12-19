"""Freeze strictly disjoint Markov-1 English generative model and paired
out-of-sample benchmark (External RK vs PT-Autokey across L in {8,11,13,16,19}
vs Matched Ciphertext-Composition Shuffle) under experiments/running_key_followup/identification/.

Public dataset (dataset/public_bc_only.tsv) exposes ONLY:
  trial_id, ciphertext_97, bc_11 (positions 63..73)
Blinded ENE (positions 21..33) is stored strictly in dataset/truth.json for evaluation only.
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

from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET
from exact_models import exact_stationary_dist

ID_DIR = Path(__file__).resolve().parent
AUDIT_DIR = ID_DIR.parent / "audit"
DATASET_DIR = ID_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

MASTER_SEED = 0x202612071DE071F1
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
PRIMER_LENGTHS_EVAL = [8, 11, 13, 16, 19]
PRIMER_RANGE_MODEL = list(range(5, 21))  # predeclared L in 5..20 (16 lengths)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encrypt_stream(pt: str, key: str, alphabet: str, mode: str) -> str:
    idx = {c: i for i, c in enumerate(alphabet)}
    out = []
    for p_ch, k_ch in zip(pt, key):
        p, k = idx[p_ch], idx[k_ch]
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


def train_bigram_lm(train_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Train exact stationary Markov-1 (bigram) generative model strictly on the 8
    disjoint training authors (5.78M chars), with Lidstone alpha = 0.05.
    """
    c2 = np.zeros((26, 26), dtype=np.int64)
    total = 0
    for entry in train_entries:
        txt = Path(entry["alpha_path"]).read_text(encoding="ascii")
        arr = np.frombuffer(txt.encode("ascii"), dtype=np.uint8) - ord("A")
        total += len(arr)
        np.add.at(c2, (arr[:-1], arr[1:]), 1)

    alpha = 0.05
    T = (c2 + alpha) / (c2.sum(axis=-1, keepdims=True) + 26.0 * alpha)
    pi = exact_stationary_dist(T)
    assert abs(float(pi.sum()) - 1.0) < 1e-12
    assert np.allclose(T.sum(axis=1), 1.0, atol=1e-12)

    # Also compute exact internal stationary entropy rate h1_int (bits/char)
    h1_int = float(-np.sum(pi[:, None] * T * np.log2(T)))

    lm_path = ID_DIR / "lm_bigram.npz"
    np.savez_compressed(lm_path, pi=pi, T=T, log_pi=np.log(pi), log_T=np.log(T))
    return {
        "lm_path": str(lm_path),
        "lm_sha256": sha256_file(lm_path),
        "train_authors": [e["author"] for e in train_entries],
        "train_total_chars": total,
        "lidstone_alpha": alpha,
        "internal_stationary_entropy_h1_bits": round(h1_int, 4),
    }


def main() -> None:
    manifest = json.loads((AUDIT_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    train_books = manifest["train"]
    pt_books = manifest["test_pt"]
    key_books = manifest["test_key"]
    n_clusters = min(len(pt_books), len(key_books))
    assert n_clusters == 24

    lm_info = train_bigram_lm(train_books)
    print(f"Trained disjoint Markov-1 LM on {len(train_books)} authors ({lm_info['train_total_chars']:,} chars), h1_int={lm_info['internal_stationary_entropy_h1_bits']} b/c")

    rng = random.Random(MASTER_SEED)
    raw_trials: list[dict[str, Any]] = []

    # 24 independent unseen-author work-pairs x 2 non-overlapping passages (at 35% and 80% — distinct from audit's 25%/70%!)
    for cluster_idx in range(n_clusters):
        pt_book = pt_books[cluster_idx]
        key_book = key_books[cluster_idx]
        pt_text = Path(pt_book["alpha_path"]).read_text(encoding="ascii")
        key_text = Path(key_book["alpha_path"]).read_text(encoding="ascii")

        alpha_name, mode = BASE_CONFIGS[cluster_idx % len(BASE_CONFIGS)]
        alphabet = ALPHABETS[alpha_name]

        for p_idx, frac in enumerate((0.35, 0.80)):
            pt_base = int(len(pt_text) * frac)
            pt_off = pt_base + rng.randint(0, min(2000, max(0, len(pt_text) - pt_base - 200)))
            key_base = int(len(key_text) * frac)
            key_off = key_base + rng.randint(0, min(2000, max(0, len(key_text) - key_base - 200)))

            pt97 = pt_text[pt_off : pt_off + 97]
            key97 = key_text[key_off : key_off + 97]
            assert len(pt97) == 97 and len(key97) == 97

            bc11 = pt97[63:74]
            ene13 = pt97[21:34]
            pair_id = f"pair_{cluster_idx:02d}_p{p_idx}"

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
                "bc_11": bc11,
                "ene_13": ene13,
                "plaintext_97": pt97,
            }

            # 1. External Running Key (same-genre, distinct unseen author)
            ct_rk = encrypt_stream(pt97, key97, alphabet, mode)
            raw_trials.append({**common, "condition": "external_rk", "primer_len": None, "ciphertext_97": ct_rk})

            # 2. Matched Ciphertext-Composition Shuffle Null
            ct_shuf = list(ct_rk)
            rng.shuffle(ct_shuf)
            raw_trials.append({**common, "condition": "null_shuffle", "primer_len": None, "ciphertext_97": "".join(ct_shuf)})

            # 3. PT-Autokey with real English prose primer of length L in {8, 11, 13, 16, 19}
            for L in PRIMER_LENGTHS_EVAL:
                primer_eng = key97[:L]
                ak_key = primer_eng + pt97[:-L]
                ct_ak = encrypt_stream(pt97, ak_key, alphabet, mode)
                raw_trials.append({
                    **common,
                    "condition": f"pt_autokey_L{L}",
                    "primer_len": L,
                    "primer_type": "english_prose",
                    "ciphertext_97": ct_ak,
                })

    rng.shuffle(raw_trials)
    public_lines = ["trial_id\tciphertext_97\tbc_11"]
    truth_records: list[dict[str, Any]] = []
    for idx, tr in enumerate(raw_trials):
        tid = f"id_{idx:03d}"
        public_lines.append(f"{tid}\t{tr['ciphertext_97']}\t{tr['bc_11']}")
        truth_records.append({"trial_id": tid, **tr})

    public_path = DATASET_DIR / "public_bc_only.tsv"
    truth_path = DATASET_DIR / "truth.json"
    public_path.write_text("\n".join(public_lines) + "\n", encoding="utf-8")
    truth_path.write_text(json.dumps(truth_records, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_question": (
            "Using ONLY the full 97-character ciphertext C and BERLINCLOCK (63..73) — with ZERO access to "
            "EASTNORTHEAST (21..33) — discriminate external English running keys (H_RK) from plaintext-autokey "
            "decoys with unknown primers (H_AK, L in 5..20), and evaluate blinded ENE letter predictions."
        ),
        "predeclared_model_list": {
            "tableaux_6": [f"{a}/{m}" for a, m in BASE_CONFIGS],
            "route_sweep": "NONE (fixed identity alignment only; no route sweep justified)",
            "autokey_primer_lengths_L": PRIMER_RANGE_MODEL,
            "autokey_primer_prior_primary": "english (Markov-1 bigram)",
            "autokey_primer_prior_secondary": "uniform (U^L)",
            "free_parameters": "ZERO tuned parameters; all latent plaintext letters (26^86 for H_RK) and unpinned chain seeds (26^max(0,L-11) for H_AK) are marginalized EXACTLY via DP/HMM.",
        },
        "design": {
            "independent_unseen_work_clusters": n_clusters,
            "passages_per_cluster": 2,
            "total_passage_pairs": 48,
            "conditions_per_pair": 7,
            "condition_names": ["external_rk", "null_shuffle"] + [f"pt_autokey_L{L}" for L in PRIMER_LENGTHS_EVAL],
            "total_anonymous_trials": len(truth_records),
            "master_seed_hex": hex(MASTER_SEED),
        },
        "disjoint_training_lm": lm_info,
        "frozen_hashes_sha256": {
            "exact_models_py": sha256_file(ID_DIR / "exact_models.py"),
            "generate_and_freeze_py": sha256_file(Path(__file__)),
            "lm_bigram_npz": lm_info["lm_sha256"],
            "public_bc_only_tsv": sha256_file(public_path),
            "truth_json": sha256_file(truth_path),
        },
    }

    proto_path = ID_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(truth_records)} anonymous trials (BC-only public input) across {n_clusters} unseen work-clusters.")
    print(f"Protocol SHA-256: {sha256_file(proto_path)}")
    print(f"public_bc_only.tsv SHA-256: {protocol['frozen_hashes_sha256']['public_bc_only_tsv']}")


if __name__ == "__main__":
    main()
