"""Freeze paired unseen-author planted-error benchmark under
experiments/running_key_followup/replication_error/ BEFORE any inference or K4 scoring.

Primary Family (`E1_ct_sub`, 24 independent unseen work-clusters x 6 conditions = 144 blind trials):
  - rk_clean, rk_1sub (planted 1 CT substitution anywhere),
  - ak_clean, ak_1sub_in_bc (1 CT sub inside BC 63..73), ak_1sub_outside_bc (1 CT sub outside BC),
  - null_shuffle (matched ciphertext-composition shuffle of rk_clean).
  Uses passages at 50% of each unseen work (disjoint from audit 25%/70% and identification 35%/80%).

Secondary Separately-Scoped Family (`E1_ct_del_98to97`, 24 unseen work-clusters x 3 conditions = 72 trials):
  - rk_1del_98to97 (98-char generated RK with 1 CT deletion at d in {0..63} U {74..97}),
  - ak_1del_98to97 (98-char generated PT-autokey L in {8,11,13} with 1 CT deletion),
  - null_shuffle_del (matched composition shuffle).

Public files expose ONLY (trial_id, ciphertext_97, bc_11). Truth labels & ENE held separate.
Max threads: 1 (deterministic).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET
from error_models import valid_deletion_positions

REPL_DIR = Path(__file__).resolve().parent
AUDIT_DIR = REPL_DIR.parent / "audit"
ID_DIR = REPL_DIR.parent / "identification"
DATASET_DIR = REPL_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

MASTER_SEED = 0x20261207E2202001
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
PRIMER_LENGTHS_SUB = [8, 11, 13, 16, 19]
PRIMER_LENGTHS_DEL = [8, 11, 13]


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


def mutate_1sub(ct: str, pos: int, rng: random.Random) -> tuple[str, str, str]:
    orig = ct[pos]
    alts = [ch for ch in STD_ALPHABET if ch != orig]
    new_ch = rng.choice(alts)
    return ct[:pos] + new_ch + ct[pos + 1 :], orig, new_ch


def main() -> None:
    manifest = json.loads((AUDIT_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    pt_books = manifest["test_pt"]
    key_books = manifest["test_key"]
    n_clusters = 24
    assert len(pt_books) >= n_clusters and len(key_books) >= n_clusters

    rng = random.Random(MASTER_SEED)
    sub_trials: list[dict[str, Any]] = []
    del_trials: list[dict[str, Any]] = []
    d_valid = valid_deletion_positions(97, 63, 11)
    outside_bc = list(range(0, 63)) + list(range(74, 97))

    for ci in range(n_clusters):
        pt_book = pt_books[ci]
        key_book = key_books[ci]
        pt_text = Path(pt_book["alpha_path"]).read_text(encoding="ascii")
        key_text = Path(key_book["alpha_path"]).read_text(encoding="ascii")

        alpha_name, mode = BASE_CONFIGS[ci % len(BASE_CONFIGS)]
        alphabet = ALPHABETS[alpha_name]
        L_sub = PRIMER_LENGTHS_SUB[ci % len(PRIMER_LENGTHS_SUB)]
        L_del = PRIMER_LENGTHS_DEL[ci % len(PRIMER_LENGTHS_DEL)]

        # Passage at 50% of each book (length 98 so both 97-char sub and 98->97 del come from clean text)
        pt_off = int(len(pt_text) * 0.50) + rng.randint(0, 1500)
        key_off = int(len(key_text) * 0.50) + rng.randint(0, 1500)
        pt98 = pt_text[pt_off : pt_off + 98]
        key98 = key_text[key_off : key_off + 98]
        pt97 = pt98[:97]
        key97 = key98[:97]
        bc11 = pt97[63:74]
        ene13 = pt97[21:34]

        common = {
            "work_cluster_id": ci,
            "alphabet": alpha_name,
            "mode": mode,
            "pt_pg_id": pt_book["pg_id"],
            "pt_author": pt_book["author"],
            "key_pg_id": key_book["pg_id"],
            "key_author": key_book["author"],
            "bc_11": bc11,
            "ene_13": ene13,
        }

        # --- Primary Family: E1_ct_sub (6 conditions) ---
        ct_rk = encrypt_stream(pt97, key97, alphabet, mode)
        sub_trials.append({**common, "condition": "rk_clean", "primer_len": None, "error_pos": None, "ciphertext_97": ct_rk})

        e_rk = rng.randrange(97)
        ct_rk_sub, orig_rk, new_rk = mutate_1sub(ct_rk, e_rk, rng)
        sub_trials.append({**common, "condition": "rk_1sub", "primer_len": None, "error_pos": e_rk, "orig_ch": orig_rk, "obs_ch": new_rk, "ciphertext_97": ct_rk_sub})

        ak_key = key97[:L_sub] + pt97[:-L_sub]
        ct_ak = encrypt_stream(pt97, ak_key, alphabet, mode)
        sub_trials.append({**common, "condition": "ak_clean", "primer_len": L_sub, "error_pos": None, "ciphertext_97": ct_ak})

        e_in_bc = rng.randint(63, 73)
        ct_ak_bc, o1, n1 = mutate_1sub(ct_ak, e_in_bc, rng)
        sub_trials.append({**common, "condition": "ak_1sub_in_bc", "primer_len": L_sub, "error_pos": e_in_bc, "orig_ch": o1, "obs_ch": n1, "ciphertext_97": ct_ak_bc})

        e_out_bc = rng.choice(outside_bc)
        ct_ak_out, o2, n2 = mutate_1sub(ct_ak, e_out_bc, rng)
        sub_trials.append({**common, "condition": "ak_1sub_outside_bc", "primer_len": L_sub, "error_pos": e_out_bc, "orig_ch": o2, "obs_ch": n2, "ciphertext_97": ct_ak_out})

        ct_shuf = list(ct_rk)
        rng.shuffle(ct_shuf)
        sub_trials.append({**common, "condition": "null_shuffle", "primer_len": None, "error_pos": None, "ciphertext_97": "".join(ct_shuf)})

        # --- Secondary Separately-Scoped Family: E1_ct_del_98to97 (3 conditions) ---
        d_rk = rng.choice(d_valid)
        bc_s_rk = 64 if d_rk <= 63 else 63
        bc11_del_rk = pt98[bc_s_rk : bc_s_rk + 11]
        ct_rk98 = encrypt_stream(pt98, key98, alphabet, mode)
        ct_rk_del = ct_rk98[:d_rk] + ct_rk98[d_rk + 1 :]
        assert len(ct_rk_del) == 97
        del_trials.append({
            **common, "bc_11": bc11_del_rk, "condition": "rk_1del_98to97",
            "primer_len": None, "del_pos": d_rk, "ciphertext_97": ct_rk_del,
        })

        d_ak = rng.choice(d_valid)
        bc_s_ak = 64 if d_ak <= 63 else 63
        bc11_del_ak = pt98[bc_s_ak : bc_s_ak + 11]
        ak_key98 = key98[:L_del] + pt98[:-L_del]
        ct_ak98 = encrypt_stream(pt98, ak_key98, alphabet, mode)
        ct_ak_del = ct_ak98[:d_ak] + ct_ak98[d_ak + 1 :]
        assert len(ct_ak_del) == 97
        del_trials.append({
            **common, "bc_11": bc11_del_ak, "condition": "ak_1del_98to97",
            "primer_len": L_del, "del_pos": d_ak, "ciphertext_97": ct_ak_del,
        })

        ct_shuf_d = list(ct_rk_del)
        rng.shuffle(ct_shuf_d)
        del_trials.append({
            **common, "bc_11": bc11_del_rk, "condition": "null_shuffle_del",
            "primer_len": None, "del_pos": None, "ciphertext_97": "".join(ct_shuf_d),
        })

    # Anonymize & write primary sub dataset
    rng.shuffle(sub_trials)
    sub_pub = ["trial_id\tciphertext_97\tbc_11"]
    sub_truth = []
    for i, tr in enumerate(sub_trials):
        tid = f"sub_{i:03d}"
        sub_pub.append(f"{tid}\t{tr['ciphertext_97']}\t{tr['bc_11']}")
        sub_truth.append({"trial_id": tid, **tr})

    # Anonymize & write secondary del dataset
    rng.shuffle(del_trials)
    del_pub = ["trial_id\tciphertext_97\tbc_11"]
    del_truth = []
    for i, tr in enumerate(del_trials):
        tid = f"del_{i:02d}"
        del_pub.append(f"{tid}\t{tr['ciphertext_97']}\t{tr['bc_11']}")
        del_truth.append({"trial_id": tid, **tr})

    p_sub_pub = DATASET_DIR / "public_sub_bc_only.tsv"
    p_sub_tr = DATASET_DIR / "truth_sub.json"
    p_del_pub = DATASET_DIR / "public_del_bc_only.tsv"
    p_del_tr = DATASET_DIR / "truth_del.json"

    p_sub_pub.write_text("\n".join(sub_pub) + "\n", encoding="utf-8")
    p_sub_tr.write_text(json.dumps(sub_truth, indent=2, ensure_ascii=False), encoding="utf-8")
    p_del_pub.write_text("\n".join(del_pub) + "\n", encoding="utf-8")
    p_del_tr.write_text(json.dumps(del_truth, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "motivation_note": (
            "Error-tolerance budget is independently motivated by documented K2 transcription "
            "omission ('ID BY ROWS' vs 'LAYER TWO'); this does NOT imply or assume K4 contains an error."
        ),
        "primary_family_E1_ct_sub": {
            "error_channel": "1 unknown CT substitution anywhere e in 0..96, c_gen[e] != c_obs[e], uniform prior 1/(97*25); BC fixed.",
            "tableaux_6": [f"{a}/{m}" for a, m in BASE_CONFIGS],
            "autokey_L_range": list(range(5, 21)),
            "trials": len(sub_truth),
            "work_clusters": n_clusters,
            "k4_matched_whole_pipeline_shuffles": 20,
        },
        "secondary_family_E1_ct_del_98to97": {
            "error_channel": "1 unknown CT deletion from generated 98-char CT at d in {0..63} U {74..97} (88 valid positions outside BC interior), marginalizing omitted c_del in 0..25; BC intact at observed 63..73.",
            "tableaux_6": [f"{a}/{m}" for a, m in BASE_CONFIGS],
            "autokey_L_subset": PRIMER_LENGTHS_DEL,
            "trials": len(del_truth),
            "work_clusters": n_clusters,
        },
        "frozen_hashes_sha256": {
            "error_models_py": sha256_file(REPL_DIR / "error_models.py"),
            "generate_and_freeze_py": sha256_file(Path(__file__)),
            "lm_bigram_npz": sha256_file(ID_DIR / "lm_bigram.npz"),
            "public_sub_bc_only_tsv": sha256_file(p_sub_pub),
            "truth_sub_json": sha256_file(p_sub_tr),
            "public_del_bc_only_tsv": sha256_file(p_del_pub),
            "truth_del_json": sha256_file(p_del_tr),
        },
    }
    proto_path = REPL_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(sub_truth)} primary 1-sub trials and {len(del_truth)} secondary 98->97 del trials.")
    print(f"Protocol SHA-256: {sha256_file(proto_path)}")


if __name__ == "__main__":
    main()
