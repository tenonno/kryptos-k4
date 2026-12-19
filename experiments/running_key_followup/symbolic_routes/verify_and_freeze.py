#!/usr/bin/env python3
"""Pre-run verification and freezing for experiments/running_key_followup/symbolic_routes/.

Verifies:
1. N=6 non-identity route brute-force oracle (120/120 across both orders, both orientations, 3 modes)
2. Frozen 92-map catalog from experiments/carter_rk_routes/routes.py + crib-level deduplication audit
3. Identity equivalence against symbolic_table (forward & reversed Carter Vol. I x 3 modes)
4. Route index convention roundtrips with random S_26 alphabets and nonzero d across all 92 maps
5. 24 off-identity planted whole-message witnesses (encrypt full 97-char message with random S_26 & nonzero d,
   recover from 24 cribs across full 261,584 Carter windows, independently re-encrypt)
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.carter_rk_routes.routes import build_route_catalog
from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe"
CARTER_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/carter_vol1_clean.alpha"
SYM_TABLE_RESULTS = ROOT / "experiments" / "running_key_followup" / "symbolic_table" / "results.json"
SYM_TABLE_AUDIT = ROOT / "experiments" / "running_key_followup" / "symbolic_table" / "certificate_audit.json"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_symbolic_routes_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

CRIB_POSITIONS = list(range(21, 34)) + list(range(63, 74))  # 0-indexed 21..33, 63..73
assert len(CRIB_POSITIONS) == 24


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def enc_sub_with_d(pt: str, key: str, alpha: str, d: int, mode: str) -> str:
    r = {ch: i for i, ch in enumerate(alpha)}
    out = []
    for p, k in zip(pt, key):
        if mode == "vig":
            out.append(alpha[(r[p] + r[k] + d) % 26])
        elif mode == "beau":
            out.append(alpha[(r[k] - r[p] - d) % 26])
        elif mode == "var":
            out.append(alpha[(r[p] - r[k] - d) % 26])
        else:
            raise ValueError(mode)
    return "".join(out)


def dec_sub_with_d(ct: str, key: str, alpha: str, d: int, mode: str) -> str:
    r = {ch: i for i, ch in enumerate(alpha)}
    out = []
    for c, k in zip(ct, key):
        if mode == "vig":
            out.append(alpha[(r[c] - r[k] - d) % 26])
        elif mode == "beau":
            out.append(alpha[(r[k] - r[c] - d) % 26])
        elif mode == "var":
            out.append(alpha[(r[c] + r[k] + d) % 26])
        else:
            raise ValueError(mode)
    return "".join(out)


def encrypt_whole_message(pt: str, key_win: str, c_pos: list[int], order: str, key_orient: str, alpha: str, d: int, mode: str) -> str:
    """Independent whole-message encryption (97 chars) matching carter_rk_routes/routes.py conventions."""
    key = key_win if key_orient == "fwd" else key_win[::-1]
    if order == "rk_then_trans":
        mid = enc_sub_with_d(pt, key, alpha, d, mode)
        out = [""] * len(pt)
        for p, c_idx in enumerate(c_pos):
            out[c_idx] = mid[p]
        return "".join(out)
    elif order == "trans_then_rk":
        mid = [""] * len(pt)
        for p, c_idx in enumerate(c_pos):
            mid[c_idx] = pt[p]
        return enc_sub_with_d("".join(mid), key, alpha, d, mode)
    raise ValueError(order)


def decrypt_whole_message(ct: str, key_win: str, c_pos: list[int], order: str, key_orient: str, alpha: str, d: int, mode: str) -> str:
    """Independent whole-message decryption (97 chars)."""
    key = key_win if key_orient == "fwd" else key_win[::-1]
    if order == "rk_then_trans":
        untrans = "".join(ct[c_idx] for c_idx in c_pos)
        return dec_sub_with_d(untrans, key, alpha, d, mode)
    elif order == "trans_then_rk":
        mid = dec_sub_with_d(ct, key, alpha, d, mode)
        return "".join(mid[c_idx] for c_idx in c_pos)
    raise ValueError(order)


def write_maps_tsv(maps: list[dict], path: Path) -> None:
    lines = ["# map_id\tlabel\tc_pos_24\tk_pos_24"]
    for m in maps:
        c24 = ",".join(str(m["c_pos"][p]) for p in CRIB_POSITIONS)
        k24 = ",".join(str(m["k_pos"][p]) for p in CRIB_POSITIONS)
        lines.append(f"{m['id']}\t{m['label']}\t{c24}\t{k24}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    report: dict = {}

    # 1. N=6 route brute-force oracle
    proc = subprocess.run([str(SOLVER_BIN), "verify-route-small"], text=True, capture_output=True, check=True)
    report["n6_route_oracle"] = json.loads(proc.stdout.strip())
    assert report["n6_route_oracle"]["status"] == "PASS"
    print("[1] N=6 route oracle:", report["n6_route_oracle"], flush=True)

    # 2. Load frozen 92 maps from carter_rk_routes and audit deduplication
    cat = build_route_catalog()
    unique_maps = cat["unique_maps"]
    assert len(unique_maps) == 92

    # Audit 24-crib-level deduplication
    seen_pos24 = {}
    pos24_dups = []
    seen_ctk24 = {}
    ctk24_dups = []
    for m in unique_maps:
        sig_pos = (tuple(m["c_pos"][p] for p in CRIB_POSITIONS), tuple(m["k_pos"][p] for p in CRIB_POSITIONS))
        sig_ctk = (tuple(K4_CIPHERTEXT[m["c_pos"][p]] for p in CRIB_POSITIONS), tuple(m["k_pos"][p] for p in CRIB_POSITIONS))
        if sig_pos in seen_pos24:
            pos24_dups.append({"duplicate": m["label"], "canonical": seen_pos24[sig_pos]})
        else:
            seen_pos24[sig_pos] = m["label"]
        if sig_ctk in seen_ctk24:
            ctk24_dups.append({"duplicate": m["label"], "canonical": seen_ctk24[sig_ctk]})
        else:
            seen_ctk24[sig_ctk] = m["label"]

    report["map_dedup_audit"] = {
        "named_routes": cat["total_named_routes"],
        "unique_routes": cat["unique_route_count"],
        "unique_97_maps": len(unique_maps),
        "unique_24crib_pos_maps": len(seen_pos24),
        "pos24_duplicates": pos24_dups,
        "unique_24crib_k4ct_kpos_maps": len(seen_ctk24),
        "ctk24_duplicates": ctk24_dups,
    }
    print(f"[2] Map dedup audit: 92 maps -> {len(seen_pos24)} unique on 24 crib positions, {len(seen_ctk24)} unique on K4 CT+k_pos", flush=True)

    # 3. Route index convention roundtrips with random S_26 alphabets and nonzero d across ALL 92 maps x 3 modes
    rng = random.Random(20261207)
    pt97 = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(97))
    key97 = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(97))
    rt_checked = 0
    for m in unique_maps:
        alpha_list = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        rng.shuffle(alpha_list)
        alpha = "".join(alpha_list)
        d = rng.randrange(1, 26)
        r_idx = {ch: i for i, ch in enumerate(alpha)}
        for mode in ("vig", "beau", "var"):
            ct = encrypt_whole_message(pt97, key97, m["c_pos"], m["order"], m["key_orient"], alpha, d, mode)
            pt_rec = decrypt_whole_message(ct, key97, m["c_pos"], m["order"], m["key_orient"], alpha, d, mode)
            assert pt_rec == pt97, f"Roundtrip failed on {m['label']} {mode}"
            # Verify pointwise (c_pos[p], k_pos[p]) equation holds at every p in 0..97
            for p in range(97):
                c_ch = ct[m["c_pos"][p]]
                k_ch = key97[m["k_pos"][p]]
                p_ch = pt97[p]
                if mode == "vig":
                    assert (r_idx[c_ch] - r_idx[p_ch] - r_idx[k_ch] - d) % 26 == 0
                elif mode == "beau":
                    assert (r_idx[k_ch] - r_idx[c_ch] - r_idx[p_ch] - d) % 26 == 0
                else:
                    assert (r_idx[p_ch] - r_idx[c_ch] - r_idx[k_ch] - d) % 26 == 0
            rt_checked += 1
    report["route_convention_roundtrips"] = {"checked_models": rt_checked, "status": "PASS"}
    print(f"[3] Route index convention roundtrips (random S_26 + nonzero d): {rt_checked}/276 PASS", flush=True)

    # 4. Identity equivalence check against symbolic_table (fwd & rev Carter Vol. I x 3 modes)
    id_maps = [m for m in unique_maps if m["route_name"] == "ragged_4_31x3/identity/fwd"]
    assert len(id_maps) == 2  # fwd and rev
    id_tsv = TMP_DIR / "id_maps.tsv"
    write_maps_tsv(id_maps, id_tsv)
    proc_id = subprocess.run(
        [str(SOLVER_BIN), "scan-maps", "--text", str(CARTER_PATH), "--maps", str(id_tsv), "--modes", "vig,beau,var", "--threads", "2"],
        text=True,
        capture_output=True,
        check=True,
    )
    id_res = json.loads(proc_id.stdout)
    sym_fwd = json.loads(SYM_TABLE_RESULTS.read_text(encoding="utf-8"))["stage2_carter_full"]["joint"]
    sym_rev = json.loads(SYM_TABLE_AUDIT.read_text(encoding="utf-8"))["carter_vol1_reversed_joint"]
    for job in id_res["jobs"]:
        orient = "fwd" if job["label"].endswith("|fwd") else "rev"
        ref = sym_fwd[job["mode"]] if orient == "fwd" else sym_rev[job["mode"]]
        assert job["sat"] == ref["sat"] and job["unsat"] == ref["unsat"] and job["unknown"] == ref["unknown"]
        assert job["reasons"] == ref["reasons"], f"Identity mismatch on {job['label']} {job['mode']}: {job['reasons']} vs {ref['reasons']}"
    report["identity_equivalence_check"] = {"checked_jobs": len(id_res["jobs"]), "exact_reason_match": True, "status": "PASS"}
    print(f"[4] Identity equivalence vs symbolic_table (fwd+rev x 3 modes): {len(id_res['jobs'])}/6 exact match PASS", flush=True)

    # 5. 24 Off-identity planted whole-message witnesses (full 97-char encryption, recovered across full 261,584 Carter windows!)
    carter = CARTER_PATH.read_text(encoding="ascii").strip()
    off_id_maps = [m for m in unique_maps if m["route_name"] != "ragged_4_31x3/identity/fwd"]
    # Pick 12 diverse off-identity maps covering both families, both orders, both orientations
    chosen_labels = [
        "ragged_4_31x3/col_tb_lr/fwd|rk_then_trans|fwd",
        "ragged_4_31x3/col_tb_lr/inv|trans_then_rk|rev",
        "ragged_4_31x3/col_bt_rl/fwd|trans_then_rk|fwd",
        "ragged_4_31x3/col_snake_lr/inv|rk_then_trans|rev",
        "ragged_4_31x3/row_rl_tb/fwd|rk_then_trans|fwd",
        "ragged_4_31x3/row_lr_bt/inv|trans_then_rk|rev",
        "ragged_4_31x3/row_snake_tb/fwd|trans_then_rk|fwd",
        "k3_cipher_window/first97/fwd|rk_then_trans|fwd",
        "k3_cipher_window/first97/inv|trans_then_rk|rev",
        "k3_plain_window/first97/fwd|trans_then_rk|fwd",
        "k3_plain_window/last97/fwd|rk_then_trans|rev",
        "k3_plain_window/last97/inv|trans_then_rk|fwd",
    ]
    map_by_label = {m["label"]: m for m in unique_maps}
    non_unit_rA = [0, 2, 13, 14, 1, 4, 6, 13, 0, 2, 8, 24]

    planted_details = []
    for idx, lbl in enumerate(chosen_labels):
        m = map_by_label[lbl]
        for mode_idx, mode in enumerate(["vig", "beau" if idx % 2 == 0 else "var"]):
            # Random 97-char plaintext with official K4 cribs at 0-indexed 21..33 and 63..73
            pt_chars = [rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(97)]
            for pos, ch in CRIB_CHARS.items():
                pt_chars[pos] = ch
            pt_full = "".join(pt_chars)

            # Random S_26 alphabet with forced non-unit r(A)
            perm = list(range(26))
            rng.shuffle(perm)
            target_rA = non_unit_rA[idx]
            pos_t = perm.index(target_rA)
            perm[0], perm[pos_t] = perm[pos_t], perm[0]
            inv = [0] * 26
            for ch_i, rk in enumerate(perm):
                inv[rk] = ch_i
            true_alpha = "".join(chr(ord("A") + ch_i) for ch_i in inv)
            d = (idx * 5 + mode_idx * 7 + 3) % 26
            if d == 0:
                d = 11
            off = 10000 + idx * 17000 + mode_idx * 3000
            win = carter[off : off + 97]

            ct_full = encrypt_whole_message(pt_full, win, m["c_pos"], m["order"], m["key_orient"], true_alpha, d, mode)
            # Sanity check independent decryption
            assert decrypt_whole_message(ct_full, win, m["c_pos"], m["order"], m["key_orient"], true_alpha, d, mode) == pt_full

            # Run Rust solver on this single map across ALL 261,584 Carter windows!
            one_tsv = TMP_DIR / "one_map.tsv"
            write_maps_tsv([m], one_tsv)
            proc_p = subprocess.run(
                [
                    str(SOLVER_BIN), "scan-maps",
                    "--text", str(CARTER_PATH),
                    "--maps", str(one_tsv),
                    "--modes", mode,
                    "--ct-override", ct_full,
                    "--threads", "2",
                ],
                text=True,
                capture_output=True,
                check=True,
            )
            pres = json.loads(proc_p.stdout)["jobs"][0]
            hit_offsets = [h["offset"] for h in pres["sat_hits"]]
            assert off in hit_offsets, f"Planted offset {off} NOT recovered for {lbl} {mode}! got {hit_offsets}"
            hit = next(h for h in pres["sat_hits"] if h["offset"] == off)
            # Independent whole-message re-encryption check on the 24 crib positions using recovered witness (d=0 gauge)
            rec_alpha = hit["alphabet"]
            rec_pt = decrypt_whole_message(ct_full, win, m["c_pos"], m["order"], m["key_orient"], rec_alpha, 0, mode)
            for pos, expected_ch in CRIB_CHARS.items():
                assert rec_pt[pos] == expected_ch, f"Re-encryption mismatch at pos {pos}!"

            planted_details.append({
                "label": lbl,
                "mode": mode,
                "true_offset": off,
                "true_rA": target_rA,
                "true_d": d,
                "total_sat_in_261k": pres["sat"],
                "true_offset_recovered": True,
                "independent_decrypt_24cribs_ok": True,
                "nodes_at_true_offset": hit["nodes"],
                "elapsed_sec": pres["elapsed_sec"],
            })
    report["planted_off_identity_24"] = {
        "total": len(planted_details),
        "recovered": len(planted_details),
        "extra_spurious_sat_across_24x261k": sum(x["total_sat_in_261k"] - 1 for x in planted_details),
        "cases": planted_details,
        "status": "PASS",
    }
    print(f"[5] Off-identity planted whole-message 24/24 recovered across 261,584 Carter windows! Spurious SAT: {report['planted_off_identity_24']['extra_spurious_sat_across_24x261k']}", flush=True)

    # 6. Freeze maps_92.tsv and protocol_frozen.json
    maps_tsv = OUT_DIR / "maps_92.tsv"
    write_maps_tsv(unique_maps, maps_tsv)
    frozen = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "carter_path": str(CARTER_PATH),
        "carter_len": len(carter),
        "carter_windows": len(carter) - 96,
        "carter_sha256": sha256_str(carter),
        "k4_ciphertext": K4_CIPHERTEXT,
        "k4_sha256": sha256_str(K4_CIPHERTEXT),
        "crib_positions_0based": CRIB_POSITIONS,
        "maps_tsv_sha256": sha256_str(maps_tsv.read_text(encoding="utf-8")),
        "unique_map_count": len(unique_maps),
        "modes": ["vig", "beau", "var"],
        "total_map_mode_jobs": len(unique_maps) * 3,
        "total_window_evaluations": len(unique_maps) * 3 * (len(carter) - 96),
        "max_threads": 2,
        "max_nodes": 2_000_000,
    }
    (OUT_DIR / "protocol_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    report["elapsed_sec"] = round(time.time() - t0, 3)
    (OUT_DIR / "verification_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[6] Frozen protocol_frozen.json & maps_92.tsv. Verification finished in {report['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
