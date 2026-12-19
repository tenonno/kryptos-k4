"""Train 3 strictly disjoint register-specific Markov-1 models (literary,
expedition_nav, technical_inst) and freeze the factorial (P-genre x K-genre)
held-out benchmark + labeled artificial coordinate/X-delimiter sensitivity suite.

Strictly under experiments/running_key_followup/register/.
Public input exposes ONLY (trial_id, ciphertext_97, bc_11). Truth & ENE held separate.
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
ID_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "identification"
REG_DIR = Path(__file__).resolve().parent
DATASET_DIR = REG_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(ID_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET
from exact_models import exact_stationary_dist

MASTER_SEED = 0x20261207AE615701
REGISTERS = ("literary", "expedition_nav", "technical_inst")
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]

ENGLISH_KEYWORDS = [
    "PALIMPSEST", "ABSCISSA", "LABYRINTH", "CLOCKWORK", "MONUMENTAL",
    "MERIDIAN", "PENDULUM", "ARCHAEOLOGY", "SHADOWBOX", "COMPASSION",
    "NIGHTFALL", "LANTERNED", "OBELISKS", "SANDSTORM", "DISCOVERY",
    "CIPHERTEXT", "BERLINWALL", "NORTHWEST", "CHRONICLE", "SCULPTURE",
    "TAPESTRY", "MANUSCRIPT", "THRESHOLD", "BLUEPRINT",
]

# Labeled artificial K2-style coordinate + X-delimiter + misspelling sensitivity generator
NUM_WORDS = [
    "TWELVE", "FOURTEEN", "EIGHTEEN", "TWENTYFIVE", "THIRTYEIGHT",
    "FORTYFOUR", "FIFTYSEVEN", "SIXTYTWO", "SEVENTYSEVEN", "EIGHTYNINE",
]
BEARINGS = ["NORTH", "SOUTH", "EAST", "WEST", "NORTHEAST", "NORTHWEST", "SOUTHEAST", "SOUTHWEST"]
COORD_PHRASES = [
    "DEGREES", "MINUTES", "SECONDS", "LATITUDE", "LONGITUDE", "BEARING",
    "MAGNETIC", "COMPASS", "LOCATION", "STATION", "UNKNOWN", "TRANSMITTED",
    "UNDERGRUUND", "IQLUSION", "DESPARATLY", "LAYER", "CHAMBER", "PASSAGE",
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


def make_artificial_coord_pt97(rng: random.Random) -> str:
    """Generate a LABELED ARTIFICIAL K2-style coordinate + X-delimiter + 2-typo 97-char sensitivity text."""
    parts = []
    while sum(len(p) for p in parts) < 110:
        parts.append(rng.choice(NUM_WORDS))
        parts.append("DEGREES")
        parts.append(rng.choice(NUM_WORDS))
        parts.append("MINUTES")
        parts.append(rng.choice(BEARINGS))
        parts.append("X")
        parts.append(rng.choice(COORD_PHRASES))
        parts.append(rng.choice(COORD_PHRASES))
        parts.append("X")
    s = list("".join(parts)[:97])
    # Inject 2 K1/K2-style single-letter misspellings outside BC (63..73)
    for _ in range(2):
        pos = rng.choice([i for i in range(97) if not (63 <= i < 74)])
        s[pos] = rng.choice([c for c in "QUXZK" if c != s[pos]])
    return "".join(s)


def train_register_lms(manifest: dict[str, Any]) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    alpha = 0.05

    for reg in REGISTERS:
        c2 = np.zeros((26, 26), dtype=np.int64)
        total = 0
        for w in manifest["registers"][reg]["train"]:
            txt = Path(w["alpha_path"]).read_text(encoding="ascii")
            arr = np.frombuffer(txt.encode("ascii"), dtype=np.uint8) - ord("A")
            total += len(arr)
            np.add.at(c2, (arr[:-1], arr[1:]), 1)
        T = (c2 + alpha) / (c2.sum(axis=-1, keepdims=True) + 26.0 * alpha)
        pi = exact_stationary_dist(T)
        h1_int = float(-np.sum(pi[:, None] * T * np.log2(T)))
        arrays[f"{reg}_pi"] = pi
        arrays[f"{reg}_T"] = T
        arrays[f"{reg}_log_pi"] = np.log(pi)
        arrays[f"{reg}_log_T"] = np.log(T)
        meta[reg] = {
            "train_works": len(manifest["registers"][reg]["train"]),
            "train_chars": total,
            "internal_stationary_entropy_h1_bits": round(h1_int, 4),
        }

    # Pairwise KL divergence rate D_KL(T_A || T_B) in bits/char (weighted by pi_A)
    kl_matrix: dict[str, dict[str, float]] = {}
    for ra in REGISTERS:
        kl_matrix[ra] = {}
        pi_a, T_a = arrays[f"{ra}_pi"], arrays[f"{ra}_T"]
        for rb in REGISTERS:
            T_b = arrays[f"{rb}_T"]
            kl = float(np.sum(pi_a[:, None] * T_a * np.log2(T_a / T_b)))
            kl_matrix[ra][rb] = round(kl, 5)

    lm_path = REG_DIR / "lm_registers.npz"
    np.savez_compressed(lm_path, **arrays)
    return {
        "lm_path": str(lm_path),
        "lm_sha256": sha256_file(lm_path),
        "per_register": meta,
        "pairwise_kl_bits_per_char": kl_matrix,
    }


def main() -> None:
    manifest_path = REG_DIR / "corpus_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for reg in REGISTERS:
        assert len(manifest["registers"][reg]["test"]) >= 8, f"Need 8 test works in {reg}"

    lm_info = train_register_lms(manifest)
    print("Trained 3 disjoint register LMs:")
    print(json.dumps(lm_info["per_register"], indent=2))
    print("Pairwise KL (bits/char):", json.dumps(lm_info["pairwise_kl_bits_per_char"], indent=2))

    rng = random.Random(MASTER_SEED)
    trials: list[dict[str, Any]] = []

    # 1. Natural Archival Factorial (3 P-genres x 3 K-genres = 9 cells x 8 unseen work-pairs = 72 pairs x 4 conditions = 288 trials)
    cell_idx = 0
    for p_reg in REGISTERS:
        p_works = manifest["registers"][p_reg]["test"][:8]
        for k_reg in REGISTERS:
            k_works = manifest["registers"][k_reg]["test"][:8]
            for wi in range(8):
                pw = p_works[wi]
                kw_book = k_works[(wi + 1) % 8]  # strictly distinct author even when p_reg == k_reg
                assert pw["author"] != kw_book["author"] and pw["pg_id"] != kw_book["pg_id"]

                pt_txt = Path(pw["alpha_path"]).read_text(encoding="ascii")
                k_txt = Path(kw_book["alpha_path"]).read_text(encoding="ascii")
                # Non-overlapping passage position per cell_idx
                frac_p = 0.15 + 0.08 * (cell_idx % 9)
                frac_k = 0.20 + 0.07 * (cell_idx % 9)
                pt_off = int(len(pt_txt) * frac_p) + rng.randint(0, 1200)
                k_off = int(len(k_txt) * frac_k) + rng.randint(0, 1200)
                pt97 = pt_txt[pt_off : pt_off + 97]
                key97 = k_txt[k_off : k_off + 97]
                assert len(pt97) == 97 and len(key97) == 97

                alpha_name, mode = BASE_CONFIGS[(cell_idx * 8 + wi) % len(BASE_CONFIGS)]
                alphabet = ALPHABETS[alpha_name]
                bc11 = pt97[63:74]
                ene13 = pt97[21:34]
                kw_str = ENGLISH_KEYWORDS[(cell_idx * 8 + wi) % len(ENGLISH_KEYWORDS)]

                common = {
                    "suite": "natural_factorial",
                    "p_register": p_reg,
                    "k_register": k_reg,
                    "work_pair_idx": wi,
                    "pt_pg_id": pw["pg_id"],
                    "pt_author": pw["author"],
                    "key_pg_id": kw_book["pg_id"],
                    "key_author": kw_book["author"],
                    "alphabet": alpha_name,
                    "mode": mode,
                }

                # (a) Natural unaltered PT + natural unaltered K
                ct_nat = encrypt_stream(pt97, key97, alphabet, mode)
                trials.append({**common, "condition": "natural", "bc_11": bc11, "ene_13": ene13, "ciphertext_97": ct_nat})

                # (b) Spliced actual K4 cribs (EASTNORTHEAST at 21..33, BERLINCLOCK at 63..73)
                pt_spl = pt97[:21] + "EASTNORTHEAST" + pt97[34:63] + "BERLINCLOCK" + pt97[74:]
                ct_spl = encrypt_stream(pt_spl, key97, alphabet, mode)
                trials.append({**common, "condition": "spliced_crib", "bc_11": "BERLINCLOCK", "ene_13": "EASTNORTHEAST", "ciphertext_97": ct_spl})

                # (c) Matched ciphertext-composition shuffle of natural
                sh = list(ct_nat)
                rng.shuffle(sh)
                trials.append({**common, "condition": "null_shuffle", "bc_11": bc11, "ene_13": ene13, "ciphertext_97": "".join(sh)})

                # (d) Realistic alternative cipher decoy: K1/K2-style English-keyword periodic
                ct_per = encrypt_stream(pt97, kw_str, alphabet, mode)
                trials.append({**common, "condition": "decoy_periodic_word", "keyword": kw_str, "bc_11": bc11, "ene_13": ene13, "ciphertext_97": ct_per})
            cell_idx += 1

    # 2. LABELED ARTIFICIAL SENSITIVITY SUITE: K2-style coordinate + X-delimiter + 2-typo PT (24 pos + 24 matched shuffles = 48 trials)
    for k_reg in REGISTERS:
        k_works = manifest["registers"][k_reg]["test"][:8]
        for wi in range(8):
            kw_book = k_works[wi]
            k_txt = Path(kw_book["alpha_path"]).read_text(encoding="ascii")
            k_off = int(len(k_txt) * 0.55) + rng.randint(0, 1200)
            key97 = k_txt[k_off : k_off + 97]
            pt_coord = make_artificial_coord_pt97(rng)
            alpha_name, mode = BASE_CONFIGS[wi % len(BASE_CONFIGS)]
            alphabet = ALPHABETS[alpha_name]
            ct_c = encrypt_stream(pt_coord, key97, alphabet, mode)
            sh_c = list(ct_c)
            rng.shuffle(sh_c)
            common_s = {
                "suite": "artificial_coord_sensitivity",
                "p_register": "artificial_coord_X_typo",
                "k_register": k_reg,
                "work_pair_idx": wi,
                "pt_pg_id": None,
                "pt_author": "ARTIFICIAL_TEMPLATE",
                "key_pg_id": kw_book["pg_id"],
                "key_author": kw_book["author"],
                "alphabet": alpha_name,
                "mode": mode,
                "bc_11": pt_coord[63:74],
                "ene_13": pt_coord[21:34],
            }
            trials.append({**common_s, "condition": "coord_sens_pos", "ciphertext_97": ct_c})
            trials.append({**common_s, "condition": "coord_sens_null", "ciphertext_97": "".join(sh_c)})

    rng.shuffle(trials)
    pub_lines = ["trial_id\tciphertext_97\tbc_11"]
    truth_recs = []
    for idx, tr in enumerate(trials):
        tid = f"reg_{idx:03d}"
        pub_lines.append(f"{tid}\t{tr['ciphertext_97']}\t{tr['bc_11']}")
        truth_recs.append({"trial_id": tid, **tr})

    pub_path = DATASET_DIR / "public_bc_only.tsv"
    tr_path = DATASET_DIR / "truth.json"
    pub_path.write_text("\n".join(pub_lines) + "\n", encoding="utf-8")
    tr_path.write_text(json.dumps(truth_recs, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "registers": list(REGISTERS),
        "natural_factorial_trials": 288,
        "artificial_coord_sensitivity_trials": 48,
        "total_anonymous_trials": len(truth_recs),
        "lm_info": lm_info,
        "k4_matched_shuffles": 30,
        "frozen_hashes_sha256": {
            "corpus_manifest_json": sha256_file(manifest_path),
            "generate_and_freeze_py": sha256_file(Path(__file__)),
            "lm_registers_npz": lm_info["lm_sha256"],
            "public_bc_only_tsv": sha256_file(pub_path),
            "truth_json": sha256_file(tr_path),
        },
    }
    proto_path = REG_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(truth_recs)} anonymous trials ({288} natural factorial + {48} labeled artificial coord sensitivity).")
    print(f"Protocol SHA-256: {sha256_file(proto_path)}")


if __name__ == "__main__":
    main()
