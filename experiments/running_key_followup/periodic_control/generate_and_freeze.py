"""Freeze 4-way unseen-author specificity benchmark (External RK vs Periodic
[English KW / OOV-typo / Random] vs PT-Autokey vs Null), plus repeat-count
decay curve (p = 6..97) and interrupted/phase-reset periodic extension
(breaks in {0, 1, 2, 4}).

Strictly under experiments/running_key_followup/periodic_control/.
Public files expose ONLY (trial_id, ciphertext_97, bc_11). Truth & ENE held separate.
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
AUDIT_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "audit"
ID_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "identification"
PER_DIR = Path(__file__).resolve().parent
DATASET_DIR = PER_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))
from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET

MASTER_SEED = 0x202612079E210D01
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]

PERIODS_MAIN = [6, 8, 10, 11, 13, 16, 19]
PRIMER_L_MAIN = [8, 11, 13, 16, 19]
DECAY_PERIODS = [6, 8, 10, 11, 13, 16, 20, 32, 49, 97]
RESET_PERIODS = [6, 8, 10, 11]
RESET_BREAK_COUNTS = [0, 1, 2, 4]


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


def encrypt_periodic_with_breaks(pt: str, key_p: str, breaks: list[int], alphabet: str, mode: str) -> str:
    """Encrypt with periodic key `key_p`, resetting key phase to 0 at each index in `breaks`."""
    idx = {c: i for i, c in enumerate(alphabet)}
    bset = set(breaks)
    out = []
    kpos = 0
    for i, p_ch in enumerate(pt):
        if i in bset:
            kpos = 0
        p = idx[p_ch]
        k = idx[key_p[kpos % len(key_p)]]
        if mode == "vigenere":
            c = (p + k) % 26
        elif mode == "beaufort":
            c = (k - p) % 26
        elif mode == "variant":
            c = (p - k) % 26
        out.append(alphabet[c])
        kpos += 1
    return "".join(out)


def perturb_oov(kw: str, rng: random.Random) -> str:
    """Perturb 2 letters of an English key fragment into rare/OOV letters (Q/X/Z/J/K)."""
    arr = list(kw)
    for pos in rng.sample(range(len(arr)), min(2, len(arr))):
        arr[pos] = rng.choice([c for c in "QXZJK" if c != arr[pos]])
    return "".join(arr)


def main() -> None:
    manifest = json.loads((AUDIT_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    pt_books = manifest["test_pt"][:24]
    key_books = manifest["test_key"][:24]
    rng = random.Random(MASTER_SEED)

    # 1. Main 4-way unseen-author benchmark: 24 clusters x 6 conditions = 144 blind trials
    main_trials: list[dict[str, Any]] = []
    # 2. Repeat-count / period-length decay curve: 24 clusters x 10 periods = 240 trials
    decay_trials: list[dict[str, Any]] = []
    # 3. Interrupted / phase-reset periodic extension: 24 clusters x 4 break counts = 96 trials
    reset_trials: list[dict[str, Any]] = []

    valid_break_pool = list(range(10, 63)) + list(range(74, 88))

    for ci in range(24):
        pw, kw_b = pt_books[ci], key_books[ci]
        pt_txt = Path(pw["alpha_path"]).read_text(encoding="ascii")
        k_txt = Path(kw_b["alpha_path"]).read_text(encoding="ascii")

        # Fresh 60% offset (disjoint from audit 25%/70%, identification 35%/80%, replication_error 50%)
        pt_off = int(len(pt_txt) * 0.60) + rng.randint(0, 1500)
        k_off = int(len(k_txt) * 0.60) + rng.randint(0, 1500)
        pt97 = pt_txt[pt_off : pt_off + 97]
        key97 = k_txt[k_off : k_off + 97]
        bc11, ene13 = pt97[63:74], pt97[21:34]

        alpha_name, mode = BASE_CONFIGS[ci % len(BASE_CONFIGS)]
        alphabet = ALPHABETS[alpha_name]
        p_main = PERIODS_MAIN[ci % len(PERIODS_MAIN)]
        L_main = PRIMER_L_MAIN[ci % len(PRIMER_L_MAIN)]
        p_res = RESET_PERIODS[ci % len(RESET_PERIODS)]

        common = {
            "work_cluster_id": ci,
            "pt_pg_id": pw["pg_id"],
            "pt_author": pw["author"],
            "key_pg_id": kw_b["pg_id"],
            "key_author": kw_b["author"],
            "alphabet": alpha_name,
            "mode": mode,
            "bc_11": bc11,
            "ene_13": ene13,
        }

        # (1) External RK
        ct_rk = encrypt_stream(pt97, key97, alphabet, mode)
        main_trials.append({**common, "condition": "external_rk", "true_family": "H_RK", "period_or_L": None, "ciphertext_97": ct_rk})

        # (2) Periodic English key fragment (disjoint unseen author prose slice of length p_main)
        kw_eng = key97[:p_main]
        ct_pe = encrypt_stream(pt97, kw_eng, alphabet, mode)
        main_trials.append({**common, "condition": "per_english_kw", "true_family": "H_PER", "period_or_L": p_main, "key_used": kw_eng, "ciphertext_97": ct_pe})

        # (3) Typographically perturbed / OOV periodic keyword
        kw_oov = perturb_oov(kw_eng, rng)
        ct_po = encrypt_stream(pt97, kw_oov, alphabet, mode)
        main_trials.append({**common, "condition": "per_oov_typo", "true_family": "H_PER", "period_or_L": p_main, "key_used": kw_oov, "ciphertext_97": ct_po})

        # (4) Uniform random periodic key
        kw_rnd = "".join(rng.choice(STD_ALPHABET) for _ in range(p_main))
        ct_pr = encrypt_stream(pt97, kw_rnd, alphabet, mode)
        main_trials.append({**common, "condition": "per_random_key", "true_family": "H_PER", "period_or_L": p_main, "key_used": kw_rnd, "ciphertext_97": ct_pr})

        # (5) PT-Autokey (English prose primer)
        ak_key = key97[:L_main] + pt97[:-L_main]
        ct_ak = encrypt_stream(pt97, ak_key, alphabet, mode)
        main_trials.append({**common, "condition": "pt_autokey", "true_family": "H_AK", "period_or_L": L_main, "ciphertext_97": ct_ak})

        # (6) Matched ciphertext-composition shuffle
        sh = list(ct_rk)
        rng.shuffle(sh)
        main_trials.append({**common, "condition": "null_shuffle", "true_family": "H_NULL", "period_or_L": None, "ciphertext_97": "".join(sh)})

        # --- Decay curve across p in {6,8,10,11,13,16,20,32,49,97} ---
        for p_d in DECAY_PERIODS:
            ct_d = encrypt_stream(pt97, key97[:p_d], alphabet, mode)
            decay_trials.append({**common, "period": p_d, "ciphertext_97": ct_d})

        # --- Interrupted / phase-reset periodic extension (breaks in {0,1,2,4}) ---
        for n_brk in RESET_BREAK_COUNTS:
            brks = sorted(rng.sample(valid_break_pool, n_brk)) if n_brk > 0 else []
            ct_r = encrypt_periodic_with_breaks(pt97, key97[:p_res], brks, alphabet, mode)
            reset_trials.append({**common, "period": p_res, "n_breaks": n_brk, "breaks": brks, "ciphertext_97": ct_r})

    rng.shuffle(main_trials)
    pub_main = ["trial_id\tciphertext_97\tbc_11"]
    tr_main = []
    for i, t in enumerate(main_trials):
        tid = f"pc_{i:03d}"
        pub_main.append(f"{tid}\t{t['ciphertext_97']}\t{t['bc_11']}")
        tr_main.append({"trial_id": tid, **t})

    pub_dec = ["trial_id\tciphertext_97\tbc_11"]
    tr_dec = []
    for i, t in enumerate(decay_trials):
        tid = f"dec_{i:03d}"
        pub_dec.append(f"{tid}\t{t['ciphertext_97']}\t{t['bc_11']}")
        tr_dec.append({"trial_id": tid, **t})

    pub_res = ["trial_id\tciphertext_97\tbc_11"]
    tr_res = []
    for i, t in enumerate(reset_trials):
        tid = f"res_{i:02d}"
        pub_res.append(f"{tid}\t{t['ciphertext_97']}\t{t['bc_11']}")
        tr_res.append({"trial_id": tid, **t})

    p_m_pub, p_m_tr = DATASET_DIR / "public_main.tsv", DATASET_DIR / "truth_main.json"
    p_d_pub, p_d_tr = DATASET_DIR / "public_decay.tsv", DATASET_DIR / "truth_decay.json"
    p_r_pub, p_r_tr = DATASET_DIR / "public_reset.tsv", DATASET_DIR / "truth_reset.json"

    p_m_pub.write_text("\n".join(pub_main) + "\n", encoding="utf-8")
    p_m_tr.write_text(json.dumps(tr_main, indent=2, ensure_ascii=False), encoding="utf-8")
    p_d_pub.write_text("\n".join(pub_dec) + "\n", encoding="utf-8")
    p_d_tr.write_text(json.dumps(tr_dec, indent=2, ensure_ascii=False), encoding="utf-8")
    p_r_pub.write_text("\n".join(pub_res) + "\n", encoding="utf-8")
    p_r_tr.write_text(json.dumps(tr_res, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "predeclared_model_menu": {
            "tableaux_6": [f"{a}/{m}" for a, m in BASE_CONFIGS],
            "H_RK": "External Markov-1 English running key (6 tableaux)",
            "H_PER_eng": "Periodic key p in 5..20 with disjoint Markov-1 English key prior (6 x 16 = 96 models)",
            "H_PER_uni": "Periodic key p in 5..20 with phase-invariant uniform key prior 26^-p (6 x 16 = 96 models)",
            "H_AK_eng": "Plaintext-autokey L in 5..20 with Markov-1 English primer prior (6 x 16 = 96 models)",
            "H_NULL": "Uniform random key (-97 ln 26 nats)",
            "extension_H_PER_RESET": "1-breakpoint phase-reset periodic key p in 5..11 marginalized over 87 valid breakpoints outside BC interior",
        },
        "counts": {"main_4way": len(tr_main), "decay_curve": len(tr_dec), "reset_extension": len(tr_res), "k4_shuffles": 30},
        "frozen_hashes_sha256": {
            "periodic_models_py": sha256_file(PER_DIR / "periodic_models.py"),
            "lm_bigram_npz": sha256_file(ID_DIR / "lm_bigram.npz"),
            "public_main_tsv": sha256_file(p_m_pub),
            "truth_main_json": sha256_file(p_m_tr),
            "public_decay_tsv": sha256_file(p_d_pub),
            "truth_decay_json": sha256_file(p_d_tr),
            "public_reset_tsv": sha256_file(p_r_pub),
            "truth_reset_json": sha256_file(p_r_tr),
        },
    }
    proto_path = PER_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(tr_main)} main + {len(tr_dec)} decay + {len(tr_res)} reset trials.")
    print(f"Protocol SHA-256: {sha256_file(proto_path)}")


if __name__ == "__main__":
    main()
