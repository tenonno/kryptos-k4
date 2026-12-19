"""Generate frozen predict-before-reveal dataset for exact H70 BC->ENE predictive power.

Writes:
  - public_inputs.json  (ONLY ciphertext + 11-char BC mask at 63..73; zero leakage)
  - hidden_answers.json (ground truth for independent post-prediction scoring)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET
from k4.k123 import decrypt_k2, decrypt_k3_steps
from experiments.blind_mode9.generate_blind_mode9 import PASSAGES as NEUTRAL_PASSAGES
from experiments.h70_graph_exact.run_h70_graph_exact import (
    STD_IDX,
    build_h70_canonical_configs,
)

OUT_DIR = Path(__file__).resolve().parent
SEED = 20261207
N_LEN = 97
CASES_PER_STRATUM = 40  # <= 80 per stratum (40 planted + 40 matched shuffled = 80 total/stratum)


def build_deduped_corpus() -> list[str]:
    """Build explicitly deduplicated 97-char English plaintext corpus (no K4 text)."""
    raw: list[str] = list(NEUTRAL_PASSAGES)
    for src in (decrypt_k2(), decrypt_k3_steps()["plaintext"]):
        clean = re.sub(r"[^A-Z]", "", src.upper())
        # Stride 5 windows so each window has distinct 21..33 and 63..73 slices
        for st in range(0, len(clean) - N_LEN + 1, 5):
            raw.append(clean[st : st + N_LEN])

    dedup: list[str] = []
    seen_full: set[str] = set()
    seen_ene: set[str] = set()
    seen_bc: set[str] = set()
    for p in raw:
        assert len(p) == N_LEN and all("A" <= c <= "Z" for c in p)
        ene = p[21:34]
        bc = p[63:74]
        if p in seen_full or ene in seen_ene or bc in seen_bc:
            continue
        seen_full.add(p)
        seen_ene.add(ene)
        seen_bc.add(bc)
        dedup.append(p)
    assert len(dedup) >= 3 * CASES_PER_STRATUM, f"Need >= {3*CASES_PER_STRATUM} unique passages, got {len(dedup)}"
    return dedup


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    rng = random.Random(SEED)
    corpus = build_deduped_corpus()
    rng.shuffle(corpus)
    cfgs = build_h70_canonical_configs()

    strata = [
        ("S1_short_2_4", (2, 3, 4)),
        ("S2_medium_5_7", (5, 6, 7)),
        ("S3_long_8_12", (8, 9, 10, 11, 12)),
    ]

    public_cases: list[dict] = []
    hidden_answers: list[dict] = []
    corpus_idx = 0

    for sname, periods in strata:
        for i in range(CASES_PER_STRATUM):
            pt_str = corpus[corpus_idx]
            corpus_idx += 1
            pt_vals = [STD_IDX[c] for c in pt_str]
            cfg_idx = rng.randrange(len(cfgs))
            cfg = cfgs[cfg_idx]
            p1 = rng.choice(periods)
            p2 = rng.choice(periods)
            k1 = [rng.randrange(26) for _ in range(p1)]
            k2 = [rng.randrange(26) for _ in range(p2)]
            ct_vals = cfg.encrypt(pt_vals, k1, k2)
            assert cfg.decrypt(ct_vals, k1, k2) == pt_vals
            ct_str = "".join(STD_ALPHABET[v] for v in ct_vals)

            cid_pos = f"{sname}_pos_{i:02d}"
            public_cases.append({
                "case_id": cid_pos,
                "ciphertext": ct_str,
                "bc_start": 63,
                "bc_text": pt_str[63:74],
            })
            hidden_answers.append({
                "case_id": cid_pos,
                "stratum": sname,
                "is_shuffled": False,
                "is_k4": False,
                "true_ene": pt_str[21:34],
                "true_cfg_idx": cfg_idx,
                "true_cfg_label": cfg.label,
                "true_p1": p1,
                "true_p2": p2,
            })

            # Matched fixed-composition shuffled CT control (same exact CT composition & BC text)
            shuf_chars = list(ct_str)
            while True:
                rng.shuffle(shuf_chars)
                shuf_str = "".join(shuf_chars)
                if shuf_str != ct_str:
                    break
            cid_neg = f"{sname}_shuf_{i:02d}"
            public_cases.append({
                "case_id": cid_neg,
                "ciphertext": shuf_str,
                "bc_start": 63,
                "bc_text": pt_str[63:74],
            })
            hidden_answers.append({
                "case_id": cid_neg,
                "stratum": sname,
                "is_shuffled": True,
                "is_k4": False,
                "true_ene": pt_str[21:34],
                "true_cfg_idx": None,
                "true_cfg_label": None,
                "true_p1": None,
                "true_p2": None,
            })

    # Add K4 public case (ONLY BERLINCLOCK exposed in public_inputs.json!)
    k4_bc = "".join(CRIB_CHARS[p] for p in range(63, 74))
    k4_ene = "".join(CRIB_CHARS[p] for p in range(21, 34))
    public_cases.append({
        "case_id": "K4_PUBLIC",
        "ciphertext": K4_CIPHERTEXT,
        "bc_start": 63,
        "bc_text": k4_bc,
    })
    hidden_answers.append({
        "case_id": "K4_PUBLIC",
        "stratum": "K4",
        "is_shuffled": False,
        "is_k4": True,
        "true_ene": k4_ene,
        "true_cfg_idx": None,
        "true_cfg_label": None,
        "true_p1": None,
        "true_p2": None,
    })

    # Shuffle order of public_cases so predictor does not even rely on ordering
    rng.shuffle(public_cases)

    pub_bytes = (json.dumps({"seed": SEED, "cases": public_cases}, indent=2) + "\n").encode("utf-8")
    hid_bytes = (json.dumps({
        "seed": SEED,
        "corpus_dedup_count": len(corpus),
        "cases_per_stratum": CASES_PER_STRATUM,
        "public_inputs_sha256": sha256_bytes(pub_bytes),
        "answers": hidden_answers,
    }, indent=2) + "\n").encode("utf-8")

    (OUT_DIR / "public_inputs.json").write_bytes(pub_bytes)
    (OUT_DIR / "hidden_answers.json").write_bytes(hid_bytes)
    print(f"Generated {len(public_cases)} cases (corpus dedup pool={len(corpus)})")
    print("public_inputs.json SHA256:", sha256_bytes(pub_bytes))
    print("hidden_answers.json SHA256:", sha256_bytes(hid_bytes))


if __name__ == "__main__":
    main()
