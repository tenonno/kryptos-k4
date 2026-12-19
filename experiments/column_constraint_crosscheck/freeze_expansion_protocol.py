"""
Freeze the predeclared 256-schedule canonical invert=False expansion grid,
per-width controls, W1011_T2 invert=True P=7 completion, and 4 optional
higher-period invert=True (10,11) probes BEFORE searching.
"""

import hashlib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WIDTH_PAIRS = [(7, 8), (8, 9), (9, 10), (10, 11)]


def col_cal_schedule_id(w_idx: int, use_kry: int, mode: int, period: int, sub_on_ct: int, invert: int) -> int:
    return ((((w_idx * 2 + use_kry) * 3 + mode) * 8 + (period - 5)) * 2 + sub_on_ct) * 2 + invert


def main():
    canonical_inv0 = []
    for w_idx, (w1, w2) in enumerate(WIDTH_PAIRS):
        for use_kry, alpha in ((0, "STD"), (1, "KRYPTOS")):
            for mode, mname in ((0, "vig"), (1, "beau")):
                for period in range(5, 13):
                    for sub_on_ct in (0, 1):
                        sid_primary = col_cal_schedule_id(w_idx, use_kry, mode, period, sub_on_ct, 0)
                        covered_sids = [sid_primary]
                        if mode == 0:
                            sid_var = col_cal_schedule_id(w_idx, use_kry, 2, period, sub_on_ct, 0)
                            covered_sids.append(sid_var)
                        canonical_inv0.append({
                            "canon_id": f"INV0_W{w1}x{w2}_{alpha}_{mname}_P{period}_sub{sub_on_ct}",
                            "w_idx": w_idx,
                            "w1": w1,
                            "w2": w2,
                            "alphabet": alpha,
                            "use_kry": bool(use_kry),
                            "mode": mode,
                            "mode_name": mname,
                            "period": period,
                            "sub_on_ct": bool(sub_on_ct),
                            "invert": False,
                            "primary_schedule_id": sid_primary,
                            "covered_schedule_ids": covered_sids,
                        })

    assert len(canonical_inv0) == 256
    all_covered = [sid for item in canonical_inv0 for sid in item["covered_schedule_ids"]]
    assert len(all_covered) == 384 and len(set(all_covered)) == 384

    # 8 fixed-seed per-width controls (2 per width pair: 1 mid-period, 1 high-period P=11/12)
    per_width_controls = [
        {"ctrl_id": "CTRL_W78_MID", "w1": 7, "w2": 8, "alphabet": "STD", "mode": 0, "period": 6, "sub_on_ct": False, "invert": False, "test_var_equiv": True},
        {"ctrl_id": "CTRL_W78_HI",  "w1": 7, "w2": 8, "alphabet": "KRYPTOS", "mode": 1, "period": 12, "sub_on_ct": True, "invert": False, "test_var_equiv": False},
        {"ctrl_id": "CTRL_W89_MID", "w1": 8, "w2": 9, "alphabet": "KRYPTOS", "mode": 0, "period": 7, "sub_on_ct": True, "invert": False, "test_var_equiv": True},
        {"ctrl_id": "CTRL_W89_HI",  "w1": 8, "w2": 9, "alphabet": "STD", "mode": 1, "period": 12, "sub_on_ct": False, "invert": False, "test_var_equiv": False},
        {"ctrl_id": "CTRL_W910_MID", "w1": 9, "w2": 10, "alphabet": "STD", "mode": 1, "period": 8, "sub_on_ct": False, "invert": False, "test_var_equiv": False},
        {"ctrl_id": "CTRL_W910_HI",  "w1": 9, "w2": 10, "alphabet": "KRYPTOS", "mode": 0, "period": 12, "sub_on_ct": True, "invert": False, "test_var_equiv": True},
        {"ctrl_id": "CTRL_W1011_MID", "w1": 10, "w2": 11, "alphabet": "KRYPTOS", "mode": 0, "period": 8, "sub_on_ct": True, "invert": False, "test_var_equiv": True},
        {"ctrl_id": "CTRL_W1011_HI",  "w1": 10, "w2": 11, "alphabet": "STD", "mode": 1, "period": 12, "sub_on_ct": False, "invert": False, "test_var_equiv": False},
    ]

    # W1011_T2 completion (from protocol_frozen.json) + 4 preselected higher-period invert=True (10,11)
    w1011_inv1_completion = {
        "tuple_id": "W1011_T2",
        "w1": 10, "w2": 11, "alphabet": "KRYPTOS", "mode": 0, "mode_name": "vig",
        "period": 7, "sub_on_ct": False, "invert": True,
        "primary_schedule_id": col_cal_schedule_id(3, 1, 0, 7, 0, 1),
        "covered_schedule_ids": [
            col_cal_schedule_id(3, 1, 0, 7, 0, 1),
            col_cal_schedule_id(3, 1, 2, 7, 0, 1),
        ],
        "time_limit_sec": 300.0,
        "node_limit": 2000000000,
    }

    w1011_inv1_higher_period = [
        {
            "tuple_id": "W1011_INV1_P8", "w1": 10, "w2": 11, "alphabet": "STD", "mode": 0, "mode_name": "vig",
            "period": 8, "sub_on_ct": False, "invert": True,
            "primary_schedule_id": col_cal_schedule_id(3, 0, 0, 8, 0, 1),
            "covered_schedule_ids": [col_cal_schedule_id(3, 0, 0, 8, 0, 1), col_cal_schedule_id(3, 0, 2, 8, 0, 1)],
        },
        {
            "tuple_id": "W1011_INV1_P9", "w1": 10, "w2": 11, "alphabet": "KRYPTOS", "mode": 1, "mode_name": "beau",
            "period": 9, "sub_on_ct": True, "invert": True,
            "primary_schedule_id": col_cal_schedule_id(3, 1, 1, 9, 1, 1),
            "covered_schedule_ids": [col_cal_schedule_id(3, 1, 1, 9, 1, 1)],
        },
        {
            "tuple_id": "W1011_INV1_P10", "w1": 10, "w2": 11, "alphabet": "STD", "mode": 0, "mode_name": "vig",
            "period": 10, "sub_on_ct": True, "invert": True,
            "primary_schedule_id": col_cal_schedule_id(3, 0, 0, 10, 1, 1),
            "covered_schedule_ids": [col_cal_schedule_id(3, 0, 0, 10, 1, 1), col_cal_schedule_id(3, 0, 2, 10, 1, 1)],
        },
        {
            "tuple_id": "W1011_INV1_P11", "w1": 10, "w2": 11, "alphabet": "KRYPTOS", "mode": 1, "mode_name": "beau",
            "period": 11, "sub_on_ct": False, "invert": True,
            "primary_schedule_id": col_cal_schedule_id(3, 1, 1, 11, 0, 1),
            "covered_schedule_ids": [col_cal_schedule_id(3, 1, 1, 11, 0, 1)],
        },
    ]

    payload = {
        "protocol_version": "2.0",
        "study_name": "column_constraint_crosscheck_expansion",
        "symmetry_deduplication": "Variant (mode=2, c=(p-k)%26) is bijectively identical to Vigenere (mode=0, c=(p+(-k))%26) over arbitrary Z_26^P keys; canonical grid contains 256 unique invert=False schedules (Vig + Beau) covering 384/768 full-grid schedules without duplicate counting.",
        "limits": {
            "max_cores": 1,
            "inv0_per_case_time_limit_sec": 60.0,
            "inv0_per_case_node_limit": 1000000000,
            "w1011_t2_time_limit_sec": 300.0,
            "w1011_t2_node_limit": 2000000000,
            "w1011_inv1_higher_period_time_limit_sec": 120.0,
            "w1011_inv1_higher_period_node_limit": 2000000000,
        },
        "control_seed": 2026120801,
        "w1011_t2_control_seed": 2026120788,
        "counts": {
            "canonical_inv0_schedules": len(canonical_inv0),
            "full_grid_inv0_schedules_covered": len(all_covered),
            "per_width_controls": len(per_width_controls),
            "w1011_inv1_higher_period": len(w1011_inv1_higher_period),
        },
        "canonical_inv0_grid": canonical_inv0,
        "per_width_controls": per_width_controls,
        "w1011_inv1_completion": w1011_inv1_completion,
        "w1011_inv1_higher_period": w1011_inv1_higher_period,
    }

    raw_grid = json.dumps(canonical_inv0, sort_keys=True).encode("utf-8")
    payload["canonical_grid_sha256"] = hashlib.sha256(raw_grid).hexdigest()

    out_path = BASE_DIR / "expansion_protocol_frozen.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Froze {out_path} | 256 canonical inv=0 schedules (covering 384 full-grid IDs) | sha256={payload['canonical_grid_sha256'][:16]}...")


if __name__ == "__main__":
    main()
