"""Freeze primary and secondary experimental settings BEFORE any Real-K4 run.
Computes SHA-256 hashes of `hill_secret_alphabet.py` and `oracle_verification.json`
and writes `protocol_frozen.json`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    code_path = ROOT / "hill_secret_alphabet.py"
    oracle_path = ROOT / "results" / "oracle_verification.json"
    assert oracle_path.exists(), "Run verify_small_composite_oracle.py before freezing!"
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    assert oracle["all_checks_passed"] is True

    proto = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_workers": 2,
        "omp_num_threads": 1,
        "target_ciphertext": "K4 (97 chars)",
        "cribs_bc_only": "BERLINCLOCK (63..73, 11 chars)",
        "cribs_full": "EASTNORTHEAST (21..33, 13 chars) + BERLINCLOCK (63..73, 11 chars) = 24 chars",
        "unpaired_char_convention": "identity (pos 96 for align=0; pos 0 for align=1; never supplied as crib truth)",
        "primary_family": {
            "name": "Direct 2x2 Linear & Affine Hill over Z_26 with arbitrary secret bijection pi: Sigma -> Z_26 (same pi for PT & CT)",
            "settings": [
                {"id": "direct_linear_align0", "cbc": False, "affine": False, "align": 0},
                {"id": "direct_linear_align1", "cbc": False, "affine": False, "align": 1},
                {"id": "direct_affine_align0", "cbc": False, "affine": True, "align": 0},
                {"id": "direct_affine_align1", "cbc": False, "affine": True, "align": 1},
            ],
            "gl2_mod2_size": 6,
            "gl2_mod13_size": 26208,
            "max_enum_dim_mod13": 4,
        },
        "secondary_family_teseleanu_chaining": {
            "name": "2x2 Linear & Affine Hill-CBC over Z_26 (Teseleanu ePrint 2020/339 matrix mode; OUR protocol test, not historical claim)",
            "update_rule": "C_t = M * (P_t + C_{t-1}) + v (mod 26), C_{-1} = IV; decryption P_t = A * C_t - C_{t-1} + b (mod 26) is IV-independent for t >= 1",
            "settings": [
                {"id": "cbc_linear_align0", "cbc": True, "affine": False, "align": 0},
                {"id": "cbc_linear_align1", "cbc": True, "affine": False, "align": 1},
                {"id": "cbc_affine_align0", "cbc": True, "affine": True, "align": 0},
                {"id": "cbc_affine_align1", "cbc": True, "affine": True, "align": 1},
            ],
            "known_alphabets_benchmark": ["STD", "KRYPTOS", "HILL"],
        },
        "matched_shuffle_calibration": {
            "n_shuffles": 10,
            "seed": 20261207,
            "settings": ["direct_affine_align0", "direct_affine_align1"],
        },
        "artifacts_sha256": {
            "hill_secret_alphabet.py": sha256_file(code_path),
            "oracle_verification.json": sha256_file(oracle_path),
        },
    }
    out_path = ROOT / "protocol_frozen.json"
    out_path.write_text(json.dumps(proto, indent=2), encoding="utf-8")
    print(f"FROZEN protocol -> {out_path}")


if __name__ == "__main__":
    main()
