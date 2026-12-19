"""H279: Exact closure and split-crib holdout prediction for double ragged unpadded
columnar transposition x periodic substitution across:
  - Stage 1 (Split-crib holdout prediction: train ONLY on 13-char EASTNORTHEAST at 22..34,
    blindly predict & score 11-char BERLINCLOCK at 64..74 without touching 64..74 in selection
    or tie-breaking): 480 non-redundant settings (720 schedules) across (6,6), (7,7), (8,8),
    (7,8), (8,7) x p = 2, 3 on real K4, 8 blinded natural-English positives, and 8 shuffles.
  - Stage 2 (Full-scope 24-crib exact closure & forced unknown-letter recovery): 3,392
    non-redundant settings (5,088 schedules) across:
      * Part A: Same-width (6,6), (7,7), (8,8), (9,9), all 4 dirs x 3 layers x p = 2..12 (2,112)
      * Part B: K2xK1 (8,10), (10,8) unclosed T1_S_T2 (all 4 dirs) + outer mixed dirs (704)
      * Part C: Consecutive (7,8), (8,7), (8,9), (9,8) short periods p = 2..4 (576)
    Identical 3,392-setting budget applied to real K4, 6 blinded natural-English positives,
    and 5 letter-frequency-preserving shuffles (12 x 3,392 = 40,704 exact jobs).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from k4.data import (  # noqa: E402
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)

THREADS = 4
TIMEOUT_SECS = 600
SEED_STAGE1 = 2026121901
SEED_STAGE2 = 2026121902

N_STAGE1_POS = 8
N_STAGE1_SHUF = 8
N_STAGE2_POS = 6
N_STAGE2_SHUF = 5

UNKNOWN_BLOCKS: list[tuple[int, int]] = [(0, 21), (34, 63), (74, 97)]
UNKNOWN_INDICES: list[int] = [i for a, b in UNKNOWN_BLOCKS for i in range(a, b)]
assert len(UNKNOWN_INDICES) == 73
assert all(i not in CRIB_CHARS for i in UNKNOWN_INDICES)


def find_work_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "Temp" if local_app else Path(tempfile.gettempdir())
    wd = base / "k4_h279_double_col_closure"
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def load_disjoint_english_and_lm() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load hash-verified disjoint-author English bigram LM and 97-char test passages."""
    ident_dir = ROOT / "experiments" / "running_key_followup" / "identification"
    proto = json.loads((ident_dir / "protocol_frozen.json").read_text(encoding="utf-8"))
    hashes = proto["frozen_hashes_sha256"]
    lm_path = ident_dir / "lm_bigram.npz"
    truth_path = ident_dir / "dataset" / "truth.json"
    assert hashlib.sha256(lm_path.read_bytes()).hexdigest() == hashes["lm_bigram_npz"]
    assert hashlib.sha256(truth_path.read_bytes()).hexdigest() == hashes["truth_json"]

    with np.load(lm_path) as lm:
        pi = np.asarray(lm["pi"], dtype=np.float64)
        trans = np.asarray(lm["T"], dtype=np.float64)
    assert pi.shape == (26,) and trans.shape == (26, 26)

    rows = sorted(
        (
            r
            for r in json.loads(truth_path.read_text(encoding="utf-8"))
            if r["condition"] == "external_rk"
        ),
        key=lambda r: r["pair_id"],
    )
    passages: list[str] = []
    for r in rows:
        raw = r["plaintext_97"]
        assert len(raw) == 97 and all(ch in STD_ALPHABET for ch in raw)
        arr = list(raw)
        for idx, ch in CRIB_CHARS.items():
            arr[idx] = ch
        pt = "".join(arr)
        assert check_cribs(pt) == (24, 24)
        passages.append(pt)
    assert len(passages) >= 24
    return np.log(pi), np.log(trans), passages


# ── Independent Pure-Python Double Ragged Columnar + Periodic Substitution ──

def dir_label(inv1: bool, inv2: bool) -> str:
    return {
        (False, False): "fwd_fwd",
        (True, True): "inv_inv",
        (False, True): "fwd_inv",
        (True, False): "inv_fwd",
    }[(bool(inv1), bool(inv2))]


def build_stage_map_py(n: int, w: int, pi: list[int], is_inv: bool) -> list[int]:
    assert len(pi) == w and sorted(pi) == list(range(w))
    q, rem = divmod(n, w)
    out = [0] * n
    off = 0
    if not is_inv:
        for col in pi:
            clen = q + 1 if col < rem else q
            for row in range(clen):
                out[row * w + col] = off + row
            off += clen
    else:
        for col in pi:
            clen = q + 1 if col < rem else q
            for row in range(clen):
                out[off + row] = row * w + col
            off += clen
    assert off == n
    return out


def encrypt_double_py(
    pt: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    alpha_str: str,
    mode: str,
    key_indices: list[int],
) -> str:
    n = len(pt)
    p = len(key_indices)
    r_map = {ch: i for i, ch in enumerate(alpha_str)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    ct = [""] * n
    for u in range(n):
        v = t1[u]
        z = t2[v]
        if layer == "S_T1_T2":
            res = u % p
        elif layer == "T1_S_T2":
            res = v % p
        elif layer == "T1_T2_S":
            res = z % p
        else:
            raise ValueError(f"bad layer: {layer}")
        pv = r_map[pt[u]]
        kv = key_indices[res]
        assert 0 <= kv < 26
        if mode == "Vig":
            cv = (pv + kv) % 26
        elif mode == "Beau":
            cv = (kv - pv) % 26
        elif mode == "Var":
            cv = (pv - kv) % 26
        else:
            raise ValueError(f"bad mode: {mode}")
        ct[z] = alpha_str[cv]
    return "".join(ct)


def decrypt_double_with_mask_py(
    ct: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    alpha_str: str,
    solver_mode_int: int,
    raw_key: list[int],
) -> tuple[str, str]:
    """Return `(masked_pt, filled_zero_pt)` where `masked_pt` uses '?' on unconstrained key slots (255).

    Note: `solver_mode_int == 0` represents canonical Vig (`cv - kv`), which is algebraically
    identical to Variant Beaufort (`cv + k_var` with `kv = -k_var mod 26`) on every constrained slot.
    """
    n = len(ct)
    p = len(raw_key)
    r_map = {ch: i for i, ch in enumerate(alpha_str)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    masked: list[str] = []
    filled: list[str] = []
    for u in range(n):
        v = t1[u]
        z = t2[v]
        if layer == "S_T1_T2":
            res = u % p
        elif layer == "T1_S_T2":
            res = v % p
        elif layer == "T1_T2_S":
            res = z % p
        else:
            raise ValueError(f"bad layer: {layer}")
        cv = r_map[ct[z]]
        rk = raw_key[res]
        kv = 0 if rk == 255 else rk
        if solver_mode_int == 0:
            pv = (cv - kv) % 26
        elif solver_mode_int == 1:
            pv = (kv - cv) % 26
        else:
            raise ValueError(f"bad solver_mode_int: {solver_mode_int}")
        ch = alpha_str[pv]
        filled.append(ch)
        masked.append("?" if rk == 255 else ch)
    return "".join(masked), "".join(filled)


def score_unknown_73_bigram(
    masked_pt: str,
    log_pi: np.ndarray,
    log_trans: np.ndarray,
) -> float:
    """Compute English bigram log-likelihood strictly over the 3 unknown blocks
    `[0:21]`, `[34:63]`, `[74:97]`, NEVER reading held-out `[63:74]` or trained `[21:34]`."""
    assert len(masked_pt) == 97
    total = 0.0
    for start, end in UNKNOWN_BLOCKS:
        prev_idx: int | None = None
        for pos in range(start, end):
            ch = masked_pt[pos]
            if ch == "?":
                prev_idx = None
                continue
            cur_idx = ord(ch) - ord("A")
            if prev_idx is None:
                total += float(log_pi[cur_idx])
            else:
                total += float(log_trans[prev_idx, cur_idx])
            prev_idx = cur_idx
    return total


def build_stage1_settings() -> list[tuple[int, int, int, int, str, int, int, int]]:
    settings: list[tuple[int, int, int, int, str, int, int, int]] = []
    for w1, w2 in [(6, 6), (7, 7), (8, 8), (7, 8), (8, 7)]:
        for inv1, inv2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            for layer in ["S_T1_T2", "T1_S_T2", "T1_T2_S"]:
                for a_i in (0, 1):
                    for mode_i in (0, 1):
                        for p in (2, 3):
                            settings.append((w1, w2, inv1, inv2, layer, a_i, mode_i, p))
    assert len(settings) == 480
    return settings


def build_stage2_settings() -> list[tuple[str, int, int, int, int, str, int, int, int]]:
    settings: list[tuple[str, int, int, int, int, str, int, int, int]] = []
    all_4_dirs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    mixed_2_dirs = [(0, 1), (1, 0)]
    all_3_layers = ["S_T1_T2", "T1_S_T2", "T1_T2_S"]

    # Part A: Same-width (6,6), (7,7), (8,8), (9,9) x all 4 dirs x all 3 layers x p=2..12 -> 2,112
    for w in (6, 7, 8, 9):
        for inv1, inv2 in all_4_dirs:
            for layer in all_3_layers:
                for a_i in (0, 1):
                    for mode_i in (0, 1):
                        for p in range(2, 13):
                            settings.append(("PartA_same_width", w, w, inv1, inv2, layer, a_i, mode_i, p))

    # Part B: K2xK1 (8,10), (10,8) unclosed T1_S_T2 (all 4 dirs) + outer (mixed 2 dirs) x p=2..12 -> 704
    part_b_dir_layers: list[tuple[int, int, str]] = []
    for inv1, inv2 in all_4_dirs:
        part_b_dir_layers.append((inv1, inv2, "T1_S_T2"))
    for inv1, inv2 in mixed_2_dirs:
        for layer in ("S_T1_T2", "T1_T2_S"):
            part_b_dir_layers.append((inv1, inv2, layer))
    assert len(part_b_dir_layers) == 8

    for w1, w2 in [(8, 10), (10, 8)]:
        for inv1, inv2, layer in part_b_dir_layers:
            for a_i in (0, 1):
                for mode_i in (0, 1):
                    for p in range(2, 13):
                        settings.append(("PartB_8x10_closure", w1, w2, inv1, inv2, layer, a_i, mode_i, p))

    # Part C: Consecutive (7,8), (8,7), (8,9), (9,8) x all 4 dirs x all 3 layers x p=2..4 -> 576
    for w1, w2 in [(7, 8), (8, 7), (8, 9), (9, 8)]:
        for inv1, inv2 in all_4_dirs:
            for layer in all_3_layers:
                for a_i in (0, 1):
                    for mode_i in (0, 1):
                        for p in (2, 3, 4):
                            settings.append(("PartC_short_period", w1, w2, inv1, inv2, layer, a_i, mode_i, p))

    assert len(settings) == 3392
    assert len({s[1:] for s in settings}) == 3392
    return settings


def make_distinct_perm_pair(rng: random.Random, w1: int, w2: int) -> tuple[list[int], list[int]]:
    pi1 = list(range(w1))
    pi2 = list(range(w2))
    rng.shuffle(pi1)
    rng.shuffle(pi2)
    while w1 == w2 and pi1 == pi2:
        rng.shuffle(pi2)
    return pi1, pi2


def run_rust_jobs(
    solver_exe: Path,
    jobs_tsv: Path,
    out_json: Path,
    cribs_arg: str,
) -> dict[str, Any]:
    subprocess.run(
        [
            str(solver_exe),
            "--jobs",
            str(jobs_tsv),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--cribs",
            cribs_arg,
            "--threads",
            str(THREADS),
            "--timeout-secs",
            str(TIMEOUT_SECS),
            "--out",
            str(out_json),
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def evaluate_stage1_target(
    tag: str,
    ct_str: str,
    jobs_for_tag: list[dict[str, Any]],
    log_pi: np.ndarray,
    log_trans: np.ndarray,
) -> dict[str, Any]:
    """Select a SINGLE best prediction strictly from ENE-compatible witnesses and unknown-73 bigram
    score (never looking at `[63:74]`), then score predicted `[63:74]` against `BERLINCLOCK`."""
    held_truth = CRIBS[63]
    assert len(held_truth) == 11

    best_key: tuple[Any, ...] | None = None
    best_cand: dict[str, Any] | None = None
    matching_settings = 0
    total_witnesses = 0

    for j in jobs_for_tag:
        assert j["status"] != "unresolved_timeout", f"Stage 1 timeout on {tag}: {j}"
        wits = j["witnesses"]
        if not wits:
            continue
        matching_settings += 1
        total_witnesses += len(wits)
        alpha_str = STD_ALPHABET if j["alpha_idx"] == 0 else KRYPTOS_ALPHABET
        for wit in wits:
            masked_pt, filled_pt = decrypt_double_with_mask_py(
                ct_str,
                j["w1"],
                wit["pi1"],
                bool(j["inv1"]),
                j["w2"],
                wit["pi2"],
                bool(j["inv2"]),
                j["layer"],
                alpha_str,
                j["mode"],
                wit["key"],
            )
            # Sanity-check trained ENE crib (21..34)
            assert masked_pt[21:34] == CRIBS[21]
            # Re-encrypt 97 chars independently
            key_clean = [0 if x == 255 else x for x in wit["key"]]
            mode_str = "Vig" if j["mode"] == 0 else "Beau"
            assert (
                encrypt_double_py(
                    filled_pt,
                    j["w1"],
                    wit["pi1"],
                    bool(j["inv1"]),
                    j["w2"],
                    wit["pi2"],
                    bool(j["inv2"]),
                    j["layer"],
                    alpha_str,
                    mode_str,
                    key_clean,
                )
                == ct_str
            )
            sc73 = score_unknown_73_bigram(masked_pt, log_pi, log_trans)
            rank_tuple = (
                round(sc73, 9),
                -int(j["p"]),
                -int(j["job_id"]),
                tuple(-x for x in wit["pi1"]),
                tuple(-x for x in wit["pi2"]),
            )
            if best_key is None or rank_tuple > best_key:
                best_key = rank_tuple
                best_cand = {
                    "w1": j["w1"],
                    "w2": j["w2"],
                    "dir": dir_label(bool(j["inv1"]), bool(j["inv2"])),
                    "layer": j["layer"],
                    "alpha": "STD" if j["alpha_idx"] == 0 else "KRYPTOS",
                    "canonical_mode": mode_str,
                    "p": j["p"],
                    "pi1": wit["pi1"],
                    "pi2": wit["pi2"],
                    "key": wit["key"],
                    "unknown_73_bigram_ll": round(sc73, 6),
                    "predicted_bc_11": masked_pt[63:74],
                    "masked_pt_97": masked_pt,
                }

    if best_cand is None:
        return {
            "tag": tag,
            "abstained": True,
            "matching_settings": 0,
            "total_witnesses": 0,
            "heldout_bc_matches": 0,
            "heldout_bc_total": 11,
            "selected_candidate": None,
        }

    pred_bc = best_cand["predicted_bc_11"]
    bc_matches = sum(1 for a, b in zip(pred_bc, held_truth) if a != "?" and a == b)
    return {
        "tag": tag,
        "abstained": False,
        "matching_settings": matching_settings,
        "total_witnesses": total_witnesses,
        "heldout_bc_matches": bc_matches,
        "heldout_bc_total": 11,
        "selected_candidate": best_cand,
    }


def main() -> None:
    t_all = time.time()
    work_dir = find_work_dir()
    print(f"[1/5] Compiling Rust exact solver in {work_dir} ...", flush=True)
    solver_exe = work_dir / "h279_solver.exe"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-C",
            "target-cpu=native",
            str(HERE / "solver.rs"),
            "-o",
            str(solver_exe),
        ],
        check=True,
    )

    log_pi, log_trans, passages = load_disjoint_english_and_lm()

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 1: Split-Crib Holdout Prediction (Train: EASTNORTHEAST -> Test: BERLINCLOCK)
    # ─────────────────────────────────────────────────────────────────────────
    print("[2/5] Running Stage 1 split-crib holdout test (17 targets x 480 settings = 8,160 jobs)...", flush=True)
    s1_settings = build_stage1_settings()
    rng1 = random.Random(SEED_STAGE1)

    s1_pos_specs = [
        (6, 6, 0, 0, "S_T1_T2", 0, "Vig", 2),
        (6, 6, 1, 0, "T1_S_T2", 1, "Beau", 3),
        (7, 7, 0, 1, "T1_T2_S", 1, "Var", 2),
        (7, 7, 1, 1, "S_T1_T2", 0, "Beau", 3),
        (8, 8, 0, 0, "T1_S_T2", 1, "Vig", 2),
        (8, 8, 1, 0, "T1_T2_S", 0, "Var", 3),
        (7, 8, 0, 1, "S_T1_T2", 1, "Beau", 3),
        (8, 7, 1, 1, "T1_S_T2", 0, "Vig", 3),
    ]
    assert len(s1_pos_specs) == N_STAGE1_POS

    s1_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s1_pos_truths: list[dict[str, Any]] = []
    for idx, (w1, w2, inv1, inv2, layer, a_i, mode_name, p) in enumerate(s1_pos_specs):
        pi1, pi2 = make_distinct_perm_pair(rng1, w1, w2)
        key_v = [rng1.randrange(26) for _ in range(p)]
        alpha_str = STD_ALPHABET if a_i == 0 else KRYPTOS_ALPHABET
        pt_true = passages[idx]
        ct_syn = encrypt_double_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, alpha_str, mode_name, key_v
        )
        tag = f"s1_pos_{idx}"
        s1_targets.append((tag, ct_syn))
        s1_pos_truths.append(
            {
                "tag": tag,
                "w1": w1,
                "w2": w2,
                "dir": dir_label(bool(inv1), bool(inv2)),
                "layer": layer,
                "alpha": "STD" if a_i == 0 else "KRYPTOS",
                "planted_mode": mode_name,
                "p": p,
                "pi1": pi1,
                "pi2": pi2,
                "key": key_v,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_STAGE1_SHUF):
        shuf_chars = list(K4_CIPHERTEXT)
        random.Random(SEED_STAGE1 + 500 + s).shuffle(shuf_chars)
        s1_targets.append((f"s1_shuf_{s}", "".join(shuf_chars)))

    s1_job_lines: list[str] = []
    for tag, ct_s in s1_targets:
        for w1, w2, inv1, inv2, layer, a_i, mode_i, p in s1_settings:
            s1_job_lines.append(
                f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{a_i}\t{mode_i}\t{p}\t32\n"
            )
    s1_tsv = work_dir / "stage1_jobs.tsv"
    s1_out = work_dir / "stage1_out.json"
    s1_tsv.write_text("".join(s1_job_lines), encoding="utf-8")

    s1_raw = run_rust_jobs(solver_exe, s1_tsv, s1_out, f"21:{CRIBS[21]}")
    print(
        f"      Stage 1 done in {s1_raw['total_elapsed_sec']:.2f}s "
        f"(N=29 oracle {s1_raw['oracle_n29']['passed']}/{s1_raw['oracle_n29']['total']} PASS).",
        flush=True,
    )

    s1_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s1_targets}
    for j in s1_raw["jobs"]:
        s1_by_tag[j["tag"]].append(j)
    s1_ct_map = dict(s1_targets)

    s1_k4_eval = evaluate_stage1_target("k4", K4_CIPHERTEXT, s1_by_tag["k4"], log_pi, log_trans)
    s1_pos_evals: list[dict[str, Any]] = []
    for tr in s1_pos_truths:
        ev = evaluate_stage1_target(tr["tag"], tr["ct_syn"], s1_by_tag[tr["tag"]], log_pi, log_trans)
        unk_match = 0
        if ev["selected_candidate"] is not None:
            mpt = ev["selected_candidate"]["masked_pt_97"]
            unk_match = sum(1 for u in UNKNOWN_INDICES if mpt[u] != "?" and mpt[u] == tr["pt_true"][u])
        ev["unknown_73_exact_matches"] = unk_match
        ev["ct_syn"] = tr["ct_syn"]
        ev["planted_summary"] = {
            "w1": tr["w1"],
            "w2": tr["w2"],
            "dir": tr["dir"],
            "layer": tr["layer"],
            "alpha": tr["alpha"],
            "planted_mode": tr["planted_mode"],
            "p": tr["p"],
        }
        s1_pos_evals.append(ev)

    s1_shuf_evals = [
        evaluate_stage1_target(
            f"s1_shuf_{s}",
            s1_ct_map[f"s1_shuf_{s}"],
            s1_by_tag[f"s1_shuf_{s}"],
            log_pi,
            log_trans,
        )
        for s in range(N_STAGE1_SHUF)
    ]

    print(
        f"      Stage 1 summary -> K4 held-out BC: {s1_k4_eval['heldout_bc_matches']}/11 "
        f"(matching_settings={s1_k4_eval['matching_settings']}), "
        f"Positives >=8/11: {sum(1 for e in s1_pos_evals if e['heldout_bc_matches'] >= 8)}/{N_STAGE1_POS} "
        f"(11/11: {sum(1 for e in s1_pos_evals if e['heldout_bc_matches'] == 11)}/{N_STAGE1_POS}), "
        f"Shuffles max BC: {max(e['heldout_bc_matches'] for e in s1_shuf_evals)}/11",
        flush=True,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2: Full-Scope 3,392-Setting Exact Closure (K4 + 6 Blinded Positives + 5 Shuffles)
    # ─────────────────────────────────────────────────────────────────────────
    print(
        "[3/5] Running Stage 2 full 3,392-setting exact scan across 12 targets (= 40,704 jobs)...",
        flush=True,
    )
    s2_settings = build_stage2_settings()
    rng2 = random.Random(SEED_STAGE2)

    s2_pos_specs = [
        ("PartA_same_width", 7, 7, 0, 0, "S_T1_T2", 0, "Vig", 7),
        ("PartA_same_width", 8, 8, 1, 1, "T1_S_T2", 1, "Beau", 8),
        ("PartA_same_width", 9, 9, 0, 1, "T1_T2_S", 1, "Var", 9),
        ("PartB_8x10_closure", 8, 10, 0, 1, "T1_S_T2", 1, "Beau", 10),
        ("PartB_8x10_closure", 10, 8, 1, 0, "S_T1_T2", 0, "Var", 11),
        ("PartC_short_period", 8, 9, 1, 0, "T1_S_T2", 0, "Vig", 4),
    ]
    assert len(s2_pos_specs) == N_STAGE2_POS

    s2_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s2_pos_truths: list[dict[str, Any]] = []
    for idx, (part, w1, w2, inv1, inv2, layer, a_i, mode_name, p) in enumerate(s2_pos_specs):
        pi1, pi2 = make_distinct_perm_pair(rng2, w1, w2)
        key_v = [rng2.randrange(26) for _ in range(p)]
        alpha_str = STD_ALPHABET if a_i == 0 else KRYPTOS_ALPHABET
        pt_true = passages[10 + idx]
        ct_syn = encrypt_double_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, alpha_str, mode_name, key_v
        )
        tag = f"s2_pos_{idx}"
        s2_targets.append((tag, ct_syn))
        s2_pos_truths.append(
            {
                "tag": tag,
                "part": part,
                "w1": w1,
                "w2": w2,
                "inv1": bool(inv1),
                "inv2": bool(inv2),
                "dir": dir_label(bool(inv1), bool(inv2)),
                "layer": layer,
                "alpha_idx": a_i,
                "alpha": "STD" if a_i == 0 else "KRYPTOS",
                "planted_mode": mode_name,
                "canonical_mode_int": 1 if mode_name == "Beau" else 0,
                "p": p,
                "pi1": pi1,
                "pi2": pi2,
                "key": key_v,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    s2_shuf_cts: dict[str, str] = {}
    for s in range(N_STAGE2_SHUF):
        shuf_chars = list(K4_CIPHERTEXT)
        random.Random(SEED_STAGE2 + 900 + s).shuffle(shuf_chars)
        shuf_ct = "".join(shuf_chars)
        tag = f"s2_shuf_{s}"
        s2_shuf_cts[tag] = shuf_ct
        s2_targets.append((tag, shuf_ct))

    s2_job_lines: list[str] = []
    for tag, ct_s in s2_targets:
        for _part, w1, w2, inv1, inv2, layer, a_i, mode_i, p in s2_settings:
            s2_job_lines.append(
                f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{a_i}\t{mode_i}\t{p}\t1\n"
            )
    assert len(s2_job_lines) == 12 * 3392

    s2_tsv = work_dir / "stage2_jobs.tsv"
    s2_out = work_dir / "stage2_out.json"
    s2_tsv.write_text("".join(s2_job_lines), encoding="utf-8")

    cribs_24_arg = ",".join(f"{pos}:{word}" for pos, word in sorted(CRIBS.items()))
    s2_raw = run_rust_jobs(solver_exe, s2_tsv, s2_out, cribs_24_arg)
    print(
        f"      Stage 2 40,704 exact jobs completed in {s2_raw['total_elapsed_sec']:.2f}s!",
        flush=True,
    )

    # Collect any SAT settings across all 12 targets for multi-witness forced-letter enumeration
    print("[4/5] Enumerating full witness sets on all SAT settings & running independent 97-char audits...", flush=True)
    s2_ct_map = dict(s2_targets)
    sat_jobs = [j for j in s2_raw["jobs"] if j["status"] == "witness_found"]
    unresolved_jobs = [j for j in s2_raw["jobs"] if j["status"] == "unresolved_timeout"]
    assert len(unresolved_jobs) == 0, f"Unexpected unresolved jobs: {unresolved_jobs[:5]}"

    multi_wit_map: dict[tuple[str, int, int, bool, bool, str, int, int, int], list[dict[str, Any]]] = {}
    if sat_jobs:
        enum_lines = []
        for j in sat_jobs:
            ct_s = s2_ct_map[j["tag"]]
            enum_lines.append(
                f"{j['tag']}\t{ct_s}\t{j['w1']}\t{j['w2']}\t{int(j['inv1'])}\t{int(j['inv2'])}\t"
                f"{j['layer']}\t{j['alpha_idx']}\t{j['mode']}\t{j['p']}\t64\n"
            )
        enum_tsv = work_dir / "stage2_enum_jobs.tsv"
        enum_out = work_dir / "stage2_enum_out.json"
        enum_tsv.write_text("".join(enum_lines), encoding="utf-8")
        enum_raw = run_rust_jobs(solver_exe, enum_tsv, enum_out, cribs_24_arg)
        for ej in enum_raw["jobs"]:
            k_tuple = (
                ej["tag"],
                ej["w1"],
                ej["w2"],
                bool(ej["inv1"]),
                bool(ej["inv2"]),
                ej["layer"],
                ej["alpha_idx"],
                ej["mode"],
                ej["p"],
            )
            multi_wit_map[k_tuple] = ej["witnesses"]

    # Map setting tuple -> part name
    setting_part_map = {
        (w1, w2, bool(inv1), bool(inv2), layer, a_i, mode_i, p): part
        for part, w1, w2, inv1, inv2, layer, a_i, mode_i, p in s2_settings
    }

    s2_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s2_targets}
    for j in s2_raw["jobs"]:
        s2_by_tag[j["tag"]].append(j)
    for t in s2_by_tag:
        assert len(s2_by_tag[t]) == 3392

    def audit_hit_setting(tag: str, ct_s: str, j: dict[str, Any]) -> dict[str, Any]:
        k_tuple = (
            tag,
            j["w1"],
            j["w2"],
            bool(j["inv1"]),
            bool(j["inv2"]),
            j["layer"],
            j["alpha_idx"],
            j["mode"],
            j["p"],
        )
        wits = multi_wit_map.get(k_tuple, j["witnesses"])
        assert len(wits) >= 1
        alpha_str = STD_ALPHABET if j["alpha_idx"] == 0 else KRYPTOS_ALPHABET
        mode_str = "Vig" if j["mode"] == 0 else "Beau"

        masked_list: list[str] = []
        first_filled = ""
        for wi, wit in enumerate(wits):
            mpt, fpt = decrypt_double_with_mask_py(
                ct_s,
                j["w1"],
                wit["pi1"],
                bool(j["inv1"]),
                j["w2"],
                wit["pi2"],
                bool(j["inv2"]),
                j["layer"],
                alpha_str,
                j["mode"],
                wit["key"],
            )
            assert check_cribs(fpt) == (24, 24)
            key_clean = [0 if x == 255 else x for x in wit["key"]]
            re_ct = encrypt_double_py(
                fpt,
                j["w1"],
                wit["pi1"],
                bool(j["inv1"]),
                j["w2"],
                wit["pi2"],
                bool(j["inv2"]),
                j["layer"],
                alpha_str,
                mode_str,
                key_clean,
            )
            assert re_ct == ct_s, f"97-char independent re-encryption failed on {k_tuple}"
            masked_list.append(mpt)
            if wi == 0:
                first_filled = fpt

        # Forced unknown positions across ALL enumerated witnesses in this setting
        forced_unknown: dict[int, str] = {}
        for pos0 in UNKNOWN_INDICES:
            chars = {m[pos0] for m in masked_list}
            if len(chars) == 1 and "?" not in chars:
                forced_unknown[pos0 + 1] = next(iter(chars))  # 1-indexed for reporting

        return {
            "part": setting_part_map[k_tuple[1:]],
            "w1": j["w1"],
            "w2": j["w2"],
            "dir": dir_label(bool(j["inv1"]), bool(j["inv2"])),
            "layer": j["layer"],
            "alpha": "STD" if j["alpha_idx"] == 0 else "KRYPTOS",
            "canonical_mode": mode_str,
            "p": j["p"],
            "enumerated_witness_count": len(wits),
            "witness_cap_reached": len(wits) >= 64,
            "first_witness": wits[0],
            "first_plaintext_97": first_filled,
            "first_unknown_73_bigram_ll": round(
                score_unknown_73_bigram(masked_list[0], log_pi, log_trans), 6
            ),
            "forced_unknown_count": len(forced_unknown),
            "forced_unknown_1idx": forced_unknown,
            "independent_97char_reencryption_verified": True,
        }

    # Summarize Real K4 Stage 2
    k4_s2_jobs = s2_by_tag["k4"]
    k4_hits = [audit_hit_setting("k4", K4_CIPHERTEXT, j) for j in k4_s2_jobs if j["status"] == "witness_found"]

    part_width_breakdown: list[dict[str, Any]] = []
    grouped_keys = [
        ("PartA_same_width", 6, 6),
        ("PartA_same_width", 7, 7),
        ("PartA_same_width", 8, 8),
        ("PartA_same_width", 9, 9),
        ("PartB_8x10_closure", 8, 10),
        ("PartB_8x10_closure", 10, 8),
        ("PartC_short_period", 7, 8),
        ("PartC_short_period", 8, 7),
        ("PartC_short_period", 8, 9),
        ("PartC_short_period", 9, 8),
    ]
    for part_name, w1, w2 in grouped_keys:
        sub = [
            j
            for j in k4_s2_jobs
            if j["w1"] == w1
            and j["w2"] == w2
            and setting_part_map[
                (j["w1"], j["w2"], bool(j["inv1"]), bool(j["inv2"]), j["layer"], j["alpha_idx"], j["mode"], j["p"])
            ]
            == part_name
        ]
        part_width_breakdown.append(
            {
                "part": part_name,
                "w1": w1,
                "w2": w2,
                "perm_space": math.factorial(w1) * math.factorial(w2),
                "non_redundant_settings": len(sub),
                "full_schedules": (len(sub) * 3) // 2,
                "exact_zero": sum(1 for j in sub if j["status"] == "exact_zero"),
                "witness_found": sum(1 for j in sub if j["status"] == "witness_found"),
                "unresolved_timeout": sum(1 for j in sub if j["status"] == "unresolved_timeout"),
                "total_nodes": sum(j["nodes"] for j in sub),
                "sum_thread_ms": sum(j["elapsed_ms"] for j in sub),
            }
        )

    # Summarize Stage 2 Blinded Positive Controls (each scanned across all 3,392 settings!)
    s2_pos_audits: list[dict[str, Any]] = []
    for tr in s2_pos_truths:
        pjobs = s2_by_tag[tr["tag"]]
        hits = [audit_hit_setting(tr["tag"], tr["ct_syn"], j) for j in pjobs if j["status"] == "witness_found"]
        true_hit = None
        spurious_hits = []
        for h in hits:
            is_true_setting = (
                h["w1"] == tr["w1"]
                and h["w2"] == tr["w2"]
                and h["dir"] == tr["dir"]
                and h["layer"] == tr["layer"]
                and h["alpha"] == tr["alpha"]
                and h["canonical_mode"] == ("Beau" if tr["planted_mode"] == "Beau" else "Vig")
                and (h["p"] % tr["p"] == 0)
            )
            if is_true_setting and h["p"] == tr["p"]:
                true_hit = h
            elif not is_true_setting:
                spurious_hits.append(h)

        assert true_hit is not None, f"Failed to recover blinded positive {tr['tag']} across 3,392 settings!"
        forced_map = true_hit["forced_unknown_1idx"]
        forced_correct = sum(1 for pos1, ch in forced_map.items() if tr["pt_true"][pos1 - 1] == ch)
        forced_wrong = len(forced_map) - forced_correct
        assert forced_wrong == 0, f"Forced unknown letter disagreed with planted plaintext in {tr['tag']}!"
        first_pt_unk_match = sum(
            1 for u in UNKNOWN_INDICES if true_hit["first_plaintext_97"][u] == tr["pt_true"][u]
        )

        s2_pos_audits.append(
            {
                "tag": tr["tag"],
                "planted": {
                    "part": tr["part"],
                    "w1": tr["w1"],
                    "w2": tr["w2"],
                    "dir": tr["dir"],
                    "layer": tr["layer"],
                    "alpha": tr["alpha"],
                    "planted_mode": tr["planted_mode"],
                    "p": tr["p"],
                    "pi1": tr["pi1"],
                    "pi2": tr["pi2"],
                },
                "settings_scanned": len(pjobs),
                "unresolved_timeout": sum(1 for j in pjobs if j["status"] == "unresolved_timeout"),
                "total_hit_settings": len(hits),
                "non_harmonic_spurious_settings": len(spurious_hits),
                "true_setting_recovered": True,
                "true_setting_witness_count": true_hit["enumerated_witness_count"],
                "forced_unknown_letters_count": len(forced_map),
                "forced_unknown_correct": forced_correct,
                "forced_unknown_wrong": forced_wrong,
                "first_witness_unknown_73_matches": first_pt_unk_match,
                "ct_syn": tr["ct_syn"],
                "recovered_canonical_mode": true_hit["canonical_mode"],
                "recovered_first_witness": true_hit["first_witness"],
                "recovered_first_plaintext_97": true_hit["first_plaintext_97"],
                "independent_97char_reencryption_verified": True,
                "total_nodes": sum(j["nodes"] for j in pjobs),
            }
        )

    # Summarize Stage 2 Negative Controls (5 shuffles, each scanned across all 3,392 settings!)
    s2_shuf_audits: list[dict[str, Any]] = []
    for s in range(N_STAGE2_SHUF):
        tag = f"s2_shuf_{s}"
        sjobs = s2_by_tag[tag]
        hits = [audit_hit_setting(tag, s2_shuf_cts[tag], j) for j in sjobs if j["status"] == "witness_found"]
        s2_shuf_audits.append(
            {
                "tag": tag,
                "settings_scanned": len(sjobs),
                "exact_zero": sum(1 for j in sjobs if j["status"] == "exact_zero"),
                "witness_found": len(hits),
                "unresolved_timeout": sum(1 for j in sjobs if j["status"] == "unresolved_timeout"),
                "total_nodes": sum(j["nodes"] for j in sjobs),
                "hits": hits,
            }
        )

    print("[5/5] Writing compact results.json ...", flush=True)
    summary_payload = {
        "experiment_id": "H279",
        "title": (
            "同幅（6×6〜9×9）・K1/K2鍵長（8×10 中間層・混合方向）・短周期（7×8・8×9 p=2..4）"
            "二重不完全列転置 × 周期換字 厳密検証とホールドアウト予測"
        ),
        "newly_confirmed_k4_chars": 0 if not k4_hits else max(h["forced_unknown_count"] for h in k4_hits),
        "oracle_n29_prime_4x4_3x5_5x3": s2_raw["oracle_n29"],
        "compute": {
            "threads": THREADS,
            "stage1_jobs": len(s1_job_lines),
            "stage1_elapsed_sec": round(s1_raw["total_elapsed_sec"], 3),
            "stage2_jobs": len(s2_job_lines),
            "stage2_elapsed_sec": round(s2_raw["total_elapsed_sec"], 3),
            "total_wall_sec": round(time.time() - t_all, 3),
        },
        "stage1_split_crib_holdout": {
            "train_crib": "22..34 EASTNORTHEAST (13 chars)",
            "heldout_test_crib": "64..74 BERLINCLOCK (11 chars, strictly untouched during search, scoring & tie-break)",
            "non_redundant_settings_per_target": len(s1_settings),
            "full_schedules_per_target": (len(s1_settings) * 3) // 2,
            "pass_criterion": "heldout_bc_matches >= 8 and > max(shuffle_controls)",
            "real_k4": s1_k4_eval,
            "positive_controls_summary": {
                "count": N_STAGE1_POS,
                "passed_ge_8_of_11": sum(1 for e in s1_pos_evals if e["heldout_bc_matches"] >= 8),
                "exact_11_of_11": sum(1 for e in s1_pos_evals if e["heldout_bc_matches"] == 11),
                "mean_unknown_73_matches": round(
                    sum(e["unknown_73_exact_matches"] for e in s1_pos_evals) / N_STAGE1_POS, 2
                ),
            },
            "positive_controls": s1_pos_evals,
            "negative_shuffles_summary": {
                "count": N_STAGE1_SHUF,
                "abstained_count": sum(1 for e in s1_shuf_evals if e["abstained"]),
                "max_heldout_bc_matches": max(e["heldout_bc_matches"] for e in s1_shuf_evals),
            },
            "negative_shuffles": s1_shuf_evals,
        },
        "stage2_full_24crib_exact": {
            "non_redundant_settings_per_target": len(s2_settings),
            "full_schedules_per_target": (len(s2_settings) * 3) // 2,
            "real_k4_summary": {
                "settings_tested": len(k4_s2_jobs),
                "full_schedules_tested": (len(k4_s2_jobs) * 3) // 2,
                "exact_zero": sum(1 for j in k4_s2_jobs if j["status"] == "exact_zero"),
                "witness_found": len(k4_hits),
                "unresolved_timeout": sum(1 for j in k4_s2_jobs if j["status"] == "unresolved_timeout"),
                "total_nodes": sum(j["nodes"] for j in k4_s2_jobs),
            },
            "real_k4_breakdown_by_width_pair": part_width_breakdown,
            "real_k4_hits": k4_hits,
            "blinded_positive_controls_summary": {
                "count": N_STAGE2_POS,
                "settings_scanned_per_positive": len(s2_settings),
                "recovered": sum(1 for a in s2_pos_audits if a["true_setting_recovered"]),
                "total_forced_unknown_wrong": sum(a["forced_unknown_wrong"] for a in s2_pos_audits),
                "total_non_harmonic_spurious_settings": sum(
                    a["non_harmonic_spurious_settings"] for a in s2_pos_audits
                ),
            },
            "blinded_positive_controls": s2_pos_audits,
            "negative_shuffle_controls_summary": {
                "count": N_STAGE2_SHUF,
                "settings_scanned_per_shuffle": len(s2_settings),
                "total_jobs": N_STAGE2_SHUF * len(s2_settings),
                "shuffles_with_any_hit": sum(1 for a in s2_shuf_audits if a["witness_found"] > 0),
                "total_hit_settings": sum(a["witness_found"] for a in s2_shuf_audits),
                "unresolved_timeout": sum(a["unresolved_timeout"] for a in s2_shuf_audits),
            },
            "negative_shuffle_controls": s2_shuf_audits,
        },
    }

    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done! K4 Stage 2 exact_zero={summary_payload['stage2_full_24crib_exact']['real_k4_summary']['exact_zero']}/3392, "
        f"hits={len(k4_hits)}, unresolved=0, wall={summary_payload['compute']['total_wall_sec']}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
