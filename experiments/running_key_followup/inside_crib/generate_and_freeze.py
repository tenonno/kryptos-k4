"""Generate and freeze the unconditioned inside-crib multi-restart benchmark
dataset and Real-K4 replay protocol BEFORE any inference or K4 replay.

Uses the 24 unseen test_pt x 24 unseen test_key work-clusters from
`experiments/running_key_followup/audit/corpus_manifest.json` at a fresh
non-overlapping passage offset (0.53), completely disjoint from all prior
benchmarks and from the 8-author bigram LM (`lm_bigram.npz`).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP_ROOT = ROOT.parent
MANIFEST_PATH = EXP_ROOT / "audit" / "corpus_manifest.json"
DATASET_DIR = ROOT / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {ch: i for i, ch in enumerate(ALPHA)}
K4_CT = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
N_LEN = 97
BC_START, BC_END = 63, 74
BC_STR = "BERLINCLOCK"
ENE_START, ENE_END = 21, 34
PASSAGE_FRAC = 0.53
PERIODS = [5, 6, 7, 8]
HAZARD_LAM = 0.04
R_MAX = 4
R_IN_MAX = 2
U_MAX_EXACT = 2
SEED = 20261207


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_slice(alpha_path: str, frac: float, length: int, extra_shift: int = 0) -> str:
    txt = Path(alpha_path).read_text(encoding="ascii").strip()
    start = int(len(txt) * frac) + extra_shift
    start = max(0, min(start, len(txt) - length - 1))
    return txt[start : start + length]


def plant_bc(pt_str: str) -> str:
    return pt_str[:BC_START] + BC_STR + pt_str[BC_END:]


def enc_vig_schedule(pt_str: str, key_str: str, start_phase: int, resets: set[int]) -> tuple[str, list[int]]:
    p = len(key_str)
    ct_chars = []
    phases = []
    phi = start_phase % p
    for i in range(len(pt_str)):
        if i > 0:
            if i in resets:
                assert phi != p - 1, f"Degenerate reset at i={i}, phi={phi}, p={p}"
                phi = 0
            else:
                phi = (phi + 1) % p
        phases.append(phi)
        c_val = (A2I[pt_str[i]] + A2I[key_str[phi]]) % 26
        ct_chars.append(ALPHA[c_val])
    return "".join(ct_chars), phases


def sample_uncond_resets(rng: np.random.Generator, p: int, start_phase: int, lam: float, r_max: int) -> set[int]:
    """Sample observable restarts naturally across ALL positions 1..N_LEN-1
    (INCLUDING inside BC 64..73 — no favorable exclusion!)."""
    resets: set[int] = set()
    phi = start_phase % p
    r_cnt = 0
    for i in range(1, N_LEN):
        if phi != p - 1 and r_cnt < r_max and rng.random() < lam:
            resets.add(i)
            phi = 0
            r_cnt += 1
        else:
            phi = (phi + 1) % p
    return resets


def sample_guaranteed_inside_bc_resets(
    rng: np.random.Generator,
    p: int,
    start_phase: int,
    n_inside: int,
    lam: float,
    r_max: int,
) -> set[int]:
    """Sample exactly `n_inside` observable restarts inside BC (64..73), plus
    natural unconditioned restarts outside BC (1..63 and 74..96) within r_max."""
    # First sample outside pre-BC restarts (1..63) with budget <= r_max - n_inside
    resets: set[int] = set()
    phi = start_phase % p
    r_cnt = 0
    for i in range(1, BC_START + 1):
        if phi != p - 1 and r_cnt < (r_max - n_inside) and rng.random() < lam:
            resets.add(i)
            phi = 0
            r_cnt += 1
        else:
            phi = (phi + 1) % p

    # Enumerate valid inside-BC combinations of size n_inside starting from phi at BC_START
    bc_start_phi = phi
    valid_inside: list[tuple[tuple[int, ...], int]] = []

    def dfs(pos: int, cur_phi: int, chosen: list[int]) -> None:
        if pos == BC_END:
            if len(chosen) == n_inside:
                valid_inside.append((tuple(chosen), cur_phi))
            return
        # Continue
        dfs(pos + 1, (cur_phi + 1) % p, chosen)
        # Restart (if observable and budget allows)
        if cur_phi != p - 1 and len(chosen) < n_inside:
            dfs(pos + 1, 0, chosen + [pos])

    dfs(BC_START + 1, bc_start_phi, [])
    assert valid_inside, f"No valid {n_inside}-reset inside-BC trajectory for p={p}, start_phi={bc_start_phi}"
    chosen_in, phi_after_bc = valid_inside[int(rng.integers(0, len(valid_inside)))]
    for pos in chosen_in:
        resets.add(pos)
    r_cnt += n_inside

    # Sample natural post-BC restarts (74..96)
    phi = phi_after_bc
    for i in range(BC_END, N_LEN):
        if phi != p - 1 and r_cnt < r_max and rng.random() < lam:
            resets.add(i)
            phi = 0
            r_cnt += 1
        else:
            phi = (phi + 1) % p
    return resets


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    test_pt = manifest["test_pt"]
    test_key = manifest["test_key"]
    assert len(test_pt) == 24 and len(test_key) == 24

    rng = np.random.default_rng(SEED)
    groups = [
        "uncond_eng_key",
        "uncond_rand_key",
        "inside_bc_1reset_eng",
        "inside_bc_2reset_eng",
        "per_1ct_sub_in_bc",
        "external_rk",
        "null_shuffle",
    ]

    public_rows: list[str] = ["trial_id\tciphertext\tbc_start\tbc_text\tene_start\tene_len"]
    truth_records: list[dict] = []

    for c_idx in range(24):
        p = PERIODS[c_idx % len(PERIODS)]
        anchored_true = (c_idx % 2 == 0)
        start_phase = 0 if anchored_true else int(rng.integers(1, p))

        pt_meta = test_pt[c_idx]
        key_meta = test_key[c_idx]

        # Base unseen plaintext (with BC planted at 63..74)
        base_pt = plant_bc(load_slice(pt_meta["alpha_path"], PASSAGE_FRAC, N_LEN, extra_shift=c_idx * 17))
        eng_key_full = load_slice(key_meta["alpha_path"], PASSAGE_FRAC, N_LEN, extra_shift=c_idx * 23 + 500)
        eng_key_p = eng_key_full[:p]
        rand_key_p = "".join(ALPHA[int(x)] for x in rng.integers(0, 26, size=p))

        # 1. uncond_eng_key
        resets_1 = sample_uncond_resets(rng, p, start_phase, HAZARD_LAM, R_MAX)
        ct_1, ph_1 = enc_vig_schedule(base_pt, eng_key_p, start_phase, resets_1)

        # 2. uncond_rand_key
        resets_2 = sample_uncond_resets(rng, p, start_phase, HAZARD_LAM, R_MAX)
        ct_2, ph_2 = enc_vig_schedule(base_pt, rand_key_p, start_phase, resets_2)

        # 3. inside_bc_1reset_eng
        resets_3 = sample_guaranteed_inside_bc_resets(rng, p, start_phase, 1, HAZARD_LAM, R_MAX)
        ct_3, ph_3 = enc_vig_schedule(base_pt, eng_key_p, start_phase, resets_3)

        # 4. inside_bc_2reset_eng
        resets_4 = sample_guaranteed_inside_bc_resets(rng, p, start_phase, 2, HAZARD_LAM, R_MAX)
        ct_4, ph_4 = enc_vig_schedule(base_pt, eng_key_p, start_phase, resets_4)

        # 5. per_1ct_sub_in_bc (0 restarts, 1 CT substitution inside BC 63..73)
        ct_5_clean, ph_5 = enc_vig_schedule(base_pt, eng_key_p, start_phase, set())
        sub_pos = int(rng.integers(BC_START, BC_END))
        orig_ch = ct_5_clean[sub_pos]
        alt_idx = (A2I[orig_ch] + int(rng.integers(1, 26))) % 26
        ct_5 = ct_5_clean[:sub_pos] + ALPHA[alt_idx] + ct_5_clean[sub_pos + 1 :]

        # 6. external_rk (unseen English running key, Vigenere)
        ct_6 = "".join(ALPHA[(A2I[base_pt[i]] + A2I[eng_key_full[i]]) % 26] for i in range(N_LEN))

        # 7. null_shuffle (matched composition shuffle of external_rk ciphertext)
        ct_7_chars = list(ct_6)
        rng.shuffle(ct_7_chars)
        ct_7 = "".join(ct_7_chars)

        items = [
            ("uncond_eng_key", ct_1, base_pt, eng_key_p, p, start_phase, anchored_true, sorted(resets_1), ph_1, None),
            ("uncond_rand_key", ct_2, base_pt, rand_key_p, p, start_phase, anchored_true, sorted(resets_2), ph_2, None),
            ("inside_bc_1reset_eng", ct_3, base_pt, eng_key_p, p, start_phase, anchored_true, sorted(resets_3), ph_3, None),
            ("inside_bc_2reset_eng", ct_4, base_pt, eng_key_p, p, start_phase, anchored_true, sorted(resets_4), ph_4, None),
            ("per_1ct_sub_in_bc", ct_5, base_pt, eng_key_p, p, start_phase, anchored_true, [], ph_5, sub_pos),
            ("external_rk", ct_6, base_pt, eng_key_full, None, None, None, [], None, None),
            ("null_shuffle", ct_7, None, None, None, None, None, [], None, None),
        ]

        for grp, ct_s, pt_s, key_s, p_val, sp_val, anch_val, rst_list, ph_list, err_pos in items:
            tid = f"ic_{c_idx:02d}_{grp}"
            public_rows.append(f"{tid}\t{ct_s}\t{BC_START}\t{BC_STR}\t{ENE_START}\t{ENE_END - ENE_START}")
            in_bc_resets = [r for r in rst_list if BC_START < r < BC_END]
            out_bc_resets = [r for r in rst_list if not (BC_START < r < BC_END)]
            s_cov = len(set(ph_list[BC_START:BC_END])) if ph_list is not None else None
            u_unobs = (p_val - s_cov) if (p_val is not None and s_cov is not None) else None
            truth_records.append({
                "trial_id": tid,
                "cluster_idx": c_idx,
                "group": grp,
                "pt_author": pt_meta["author"],
                "pt_pg_id": pt_meta["pg_id"],
                "key_author": key_meta["author"],
                "key_pg_id": key_meta["pg_id"],
                "mode": "vigenere" if grp != "null_shuffle" else None,
                "period": p_val,
                "start_phase": sp_val,
                "anchored_true": anch_val,
                "key_str": key_s,
                "plaintext": pt_s,
                "ene_truth": pt_s[ENE_START:ENE_END] if pt_s is not None else None,
                "restarts_all": rst_list,
                "restarts_inside_bc": in_bc_resets,
                "restarts_outside_bc": out_bc_resets,
                "n_restarts_all": len(rst_list),
                "n_restarts_inside_bc": len(in_bc_resets),
                "s_cov_in_bc": s_cov,
                "u_unobs_in_bc": u_unobs,
                "ct_sub_pos": err_pos,
            })

    pub_path = DATASET_DIR / "public_bc_only.tsv"
    truth_path = DATASET_DIR / "truth.json"
    pub_path.write_text("\n".join(public_rows) + "\n", encoding="utf-8")
    truth_path.write_text(json.dumps(truth_records, indent=2), encoding="utf-8")

    # Summary stats of generated dataset
    by_grp: dict[str, dict] = {}
    for g in groups:
        sub = [r for r in truth_records if r["group"] == g]
        n_with_in = sum(1 for r in sub if r["n_restarts_inside_bc"] > 0)
        scov_vals = [r["s_cov_in_bc"] for r in sub if r["s_cov_in_bc"] is not None]
        by_grp[g] = {
            "n_trials": len(sub),
            "n_with_inside_bc_restart": n_with_in,
            "mean_total_restarts": round(float(np.mean([r["n_restarts_all"] for r in sub])), 3),
            "s_cov_counts": {str(k): scov_vals.count(k) for k in sorted(set(scov_vals))} if scov_vals else {},
        }

    protocol = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "passage_frac": PASSAGE_FRAC,
        "n_clusters": 24,
        "n_total_trials": len(truth_records),
        "groups": groups,
        "group_summary": by_grp,
        "model_family_frozen": {
            "periods": PERIODS,
            "modes_benchmark": ["vigenere"],
            "modes_k4_replay": ["vigenere", "variant", "beaufort"],
            "hazard_lam": HAZARD_LAM,
            "r_max": R_MAX,
            "r_in_max": R_IN_MAX,
            "u_max_exact": U_MAX_EXACT,
            "models_evaluated": [
                "H_UNCOND_anch_eng",
                "H_UNCOND_anch_uni",
                "H_UNCOND_free_eng",
                "H_CLEAN_BC_MRA",
                "H_RK",
                "H_NULL",
            ],
            "k4_matched_shuffles": 30,
            "k4_shuffle_seed": SEED + 999,
        },
        "artifacts_sha256": {
            "public_bc_only.tsv": sha256_file(pub_path),
            "truth.json": sha256_file(truth_path),
        },
    }
    proto_path = ROOT / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"FROZEN {len(truth_records)} trials -> {proto_path}")
    print(json.dumps(by_grp, indent=2))


if __name__ == "__main__":
    main()
