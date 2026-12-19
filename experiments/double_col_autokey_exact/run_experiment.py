"""H280: Exact exhaustive verification and split-crib holdout prediction for double ragged
unpadded columnar transposition x PT/CT-Autokey (all 26^L unknown initial primers, L = 1..12)
across all 4 transposition directions, all 3 substitution layers (S_T1_T2, middle sandwich
T1_S_T2, T1_T2_S), STD/KRYPTOS alphabets, and all 3 modes (Vig, Beau, Var):

  - Stage 1 (Split-crib holdout: train ONLY on 13-char EASTNORTHEAST at 22..34, blindly score
    11-char BERLINCLOCK at 64..74): 1,152 settings across (6,6), (7,7), (7,8), (8,7) x L = 1, 2
    on real K4, 8 blinded natural-English positives, and 8 shuffles (= 19,584 exact jobs).
  - Stage 2 (Full 24-crib exact closure & forced unknown-letter recovery): 15,552 settings across
    9 core width pairs (6,6), (7,7), (8,8), (7,8), (8,7), (7,10), (10,7), (8,10), (10,8) x L = 1..12,
    applying the identical 15,552-setting scan to real K4, 6 blinded natural-English positives,
    and 5 letter-frequency-preserving shuffles (= 186,624 exact jobs).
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
SEED_STAGE1 = 2026121980
SEED_STAGE2 = 2026121981

N_STAGE1_POS = 8
N_STAGE1_SHUF = 8
N_STAGE2_POS = 6
N_STAGE2_SHUF = 5

MODE_NAMES = ("Vig", "Beau", "Var")
MODE_TO_INT = {"Vig": 0, "Beau": 1, "Var": 2}

UNKNOWN_BLOCKS: list[tuple[int, int]] = [(0, 21), (34, 63), (74, 97)]
UNKNOWN_INDICES: list[int] = [i for a, b in UNKNOWN_BLOCKS for i in range(a, b)]
assert len(UNKNOWN_INDICES) == 73
assert all(i not in CRIB_CHARS for i in UNKNOWN_INDICES)


def find_work_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "Temp" if local_app else Path(tempfile.gettempdir())
    wd = base / "k4_h280_double_col_autokey"
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def load_disjoint_english_and_lm() -> tuple[np.ndarray, np.ndarray, list[str]]:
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
        arr = list(r["plaintext_97"])
        for idx, ch in CRIB_CHARS.items():
            arr[idx] = ch
        pt = "".join(arr)
        assert check_cribs(pt) == (24, 24)
        passages.append(pt)
    assert len(passages) >= 24
    return np.log(pi), np.log(trans), passages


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


def autokey_enc_vec(x_vals: list[int], primer: list[int], is_ct: bool, mode_name: str) -> list[int]:
    n = len(x_vals)
    l_len = len(primer)
    y_vals = [0] * n
    for i in range(n):
        s = primer[i] if i < l_len else (y_vals[i - l_len] if is_ct else x_vals[i - l_len])
        xv = x_vals[i]
        if mode_name == "Vig":
            y_vals[i] = (xv + s) % 26
        elif mode_name == "Beau":
            y_vals[i] = (s - xv) % 26
        elif mode_name == "Var":
            y_vals[i] = (xv - s) % 26
        else:
            raise ValueError(mode_name)
    return y_vals


def encrypt_double_autokey_py(
    pt: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    is_ct: bool,
    alpha_str: str,
    mode_name: str,
    raw_primer: list[int],
) -> str:
    n = len(pt)
    r_map = {ch: i for i, ch in enumerate(alpha_str)}
    primer = [0 if k == 255 else k for k in raw_primer]
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    p_vals = [r_map[ch] for ch in pt]

    if layer == "S_T1_T2":
        y_vals = autokey_enc_vec(p_vals, primer, is_ct, mode_name)
        ct_vals = [0] * n
        for u in range(n):
            ct_vals[t2[t1[u]]] = y_vals[u]
    elif layer == "T1_S_T2":
        x_vals = [0] * n
        for u in range(n):
            x_vals[t1[u]] = p_vals[u]
        y_vals = autokey_enc_vec(x_vals, primer, is_ct, mode_name)
        ct_vals = [0] * n
        for v in range(n):
            ct_vals[t2[v]] = y_vals[v]
    elif layer == "T1_T2_S":
        x_vals = [0] * n
        for u in range(n):
            x_vals[t2[t1[u]]] = p_vals[u]
        ct_vals = autokey_enc_vec(x_vals, primer, is_ct, mode_name)
    else:
        raise ValueError(layer)
    return "".join(alpha_str[c] for c in ct_vals)


def decrypt_double_autokey_with_mask_py(
    ct: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    is_ct: bool,
    alpha_str: str,
    mode_name: str,
    raw_primer: list[int],
) -> tuple[str, str]:
    """Return `(masked_pt, filled_zero_pt)` where `masked_pt` puts '?' on any position whose
    autokey decryption depends on an unconstrained primer slot (`255`)."""
    n = len(ct)
    l_len = len(raw_primer)
    r_map = {ch: i for i, ch in enumerate(alpha_str)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)

    if layer == "S_T1_T2":
        y_vals = [r_map[ct[t2[t1[u]]]] for u in range(n)]
    elif layer == "T1_S_T2":
        y_vals = [r_map[ct[t2[v]]] for v in range(n)]
    elif layer == "T1_T2_S":
        y_vals = [r_map[ct[z]] for z in range(n)]
    else:
        raise ValueError(layer)

    x_vals = [0] * n
    x_unk = [False] * n
    for i in range(n):
        if i < l_len:
            rk = raw_primer[i]
            x_unk[i] = rk == 255
            s = 0 if rk == 255 else rk
        elif is_ct:
            x_unk[i] = False
            s = y_vals[i - l_len]
        else:
            x_unk[i] = x_unk[i - l_len]
            s = x_vals[i - l_len]

        yv = y_vals[i]
        if mode_name == "Vig":
            xv = (yv - s) % 26
        elif mode_name == "Beau":
            xv = (s - yv) % 26
        elif mode_name == "Var":
            xv = (yv + s) % 26
        else:
            raise ValueError(mode_name)
        x_vals[i] = xv

    filled: list[str] = []
    masked: list[str] = []
    for u in range(n):
        idx = u if layer == "S_T1_T2" else (t1[u] if layer == "T1_S_T2" else t2[t1[u]])
        ch = alpha_str[x_vals[idx]]
        filled.append(ch)
        masked.append("?" if x_unk[idx] else ch)
    return "".join(masked), "".join(filled)


def recover_primer_py(
    ct: str,
    crib_map: dict[int, str],
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    is_ct: bool,
    alpha_str: str,
    mode_name: str,
    l_len: int,
) -> list[int] | None:
    """Reconstruct primer `K[0..L-1]` (`255` for unconstrained slots) and verify all cribs."""
    n = len(ct)
    r_map = {ch: i for i, ch in enumerate(alpha_str)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)

    x_crib = [255] * n
    if layer == "S_T1_T2":
        for u, ch in crib_map.items():
            x_crib[u] = r_map[ch]
        y_vals = [r_map[ct[t2[t1[u]]]] for u in range(n)]
    elif layer == "T1_S_T2":
        for u, ch in crib_map.items():
            x_crib[t1[u]] = r_map[ch]
        y_vals = [r_map[ct[t2[v]]] for v in range(n)]
    elif layer == "T1_T2_S":
        for u, ch in crib_map.items():
            x_crib[t2[t1[u]]] = r_map[ch]
        y_vals = [r_map[ch] for ch in ct]
    else:
        raise ValueError(layer)

    def req_s(xv: int, yv: int) -> int:
        if mode_name == "Vig":
            return (yv - xv) % 26
        if mode_name == "Beau":
            return (yv + xv) % 26
        return (xv - yv) % 26

    def dec_x(yv: int, s: int) -> int:
        if mode_name == "Vig":
            return (yv - s) % 26
        if mode_name == "Beau":
            return (s - yv) % 26
        return (yv + s) % 26

    primer = [255] * l_len
    if is_ct:
        for r in range(l_len):
            if x_crib[r] != 255:
                primer[r] = req_s(x_crib[r], y_vals[r])
        for i in range(n):
            if x_crib[i] != 255:
                s = (0 if primer[i] == 255 else primer[i]) if i < l_len else y_vals[i - l_len]
                if dec_x(y_vals[i], s) != x_crib[i]:
                    return None
    else:
        for r in range(l_len):
            c0 = next((idx for idx in range(r, n, l_len) if x_crib[idx] != 255), None)
            if c0 is not None:
                cur_x = x_crib[c0]
                pos = c0
                while pos >= l_len:
                    cur_x = req_s(cur_x, y_vals[pos])
                    pos -= l_len
                k_r = req_s(cur_x, y_vals[r])
                primer[r] = k_r
                s = k_r
                for q in range(r, n, l_len):
                    x_dec = dec_x(y_vals[q], s)
                    if x_crib[q] != 255 and x_dec != x_crib[q]:
                        return None
                    s = x_dec
    return primer


def expand_witnesses_under_equal_length_swaps(
    ct: str,
    crib_map: dict[int, str],
    w1: int,
    inv1: bool,
    w2: int,
    inv2: bool,
    layer: str,
    is_ct: bool,
    alpha_str: str,
    mode_name: str,
    l_len: int,
    base_wits: list[dict[str, Any]],
    cap: int = 256,
) -> tuple[list[dict[str, Any]], bool]:
    """Close enumerated witnesses under valid equal-length column transpositions in T1 and T2
    so canonical fill of crib-free columns in `inv` stages cannot over-report forced letters."""
    n = len(ct)
    rem1 = n % w1
    rem2 = n % w2
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    expanded: list[dict[str, Any]] = []
    queue: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    capped = False

    for w in base_wits:
        p1 = tuple(int(x) for x in w["pi1"])
        p2 = tuple(int(x) for x in w["pi2"])
        rec = recover_primer_py(
            ct, crib_map, w1, list(p1), inv1, w2, list(p2), inv2, layer, is_ct, alpha_str, mode_name, l_len
        )
        assert rec == list(w["primer"]), f"Primer cross-check mismatch: {rec} != {w['primer']}"
        if (p1, p2) not in seen:
            seen.add((p1, p2))
            expanded.append({"pi1": list(p1), "pi2": list(p2), "primer": rec})
            queue.append((p1, p2))

    q_idx = 0
    while q_idx < len(queue):
        p1, p2 = queue[q_idx]
        q_idx += 1
        if len(expanded) >= cap:
            capped = True
            break

        for a in range(w1):
            for b in range(a + 1, w1):
                if (p1[a] < rem1) != (p1[b] < rem1):
                    continue
                p1_list = list(p1)
                p1_list[a], p1_list[b] = p1_list[b], p1_list[a]
                p1_new = tuple(p1_list)
                if (p1_new, p2) in seen:
                    continue
                rec = recover_primer_py(
                    ct, crib_map, w1, p1_list, inv1, w2, list(p2), inv2, layer, is_ct, alpha_str, mode_name, l_len
                )
                if rec is not None:
                    seen.add((p1_new, p2))
                    expanded.append({"pi1": p1_list, "pi2": list(p2), "primer": rec})
                    queue.append((p1_new, p2))
                    if len(expanded) >= cap:
                        capped = True
                        break
            if capped:
                break
        if capped:
            break

        for a in range(w2):
            for b in range(a + 1, w2):
                if (p2[a] < rem2) != (p2[b] < rem2):
                    continue
                p2_list = list(p2)
                p2_list[a], p2_list[b] = p2_list[b], p2_list[a]
                p2_new = tuple(p2_list)
                if (p1, p2_new) in seen:
                    continue
                rec = recover_primer_py(
                    ct, crib_map, w1, list(p1), inv1, w2, p2_list, inv2, layer, is_ct, alpha_str, mode_name, l_len
                )
                if rec is not None:
                    seen.add((p1, p2_new))
                    expanded.append({"pi1": list(p1), "pi2": p2_list, "primer": rec})
                    queue.append((p1, p2_new))
                    if len(expanded) >= cap:
                        capped = True
                        break
            if capped:
                break

    return expanded, capped


def score_unknown_73_bigram(
    masked_pt: str,
    log_pi: np.ndarray,
    log_trans: np.ndarray,
) -> float:
    """Bigram log-likelihood strictly over `[0:21], [34:63], [74:97]`; held-out `[63:74]` untouched."""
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


def build_stage1_settings() -> list[tuple[int, int, int, int, str, int, int, int, int]]:
    settings: list[tuple[int, int, int, int, str, int, int, int, int]] = []
    for w1, w2 in [(6, 6), (7, 7), (7, 8), (8, 7)]:
        for inv1, inv2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            for layer in ["S_T1_T2", "T1_S_T2", "T1_T2_S"]:
                for is_ct in (0, 1):
                    for a_i in (0, 1):
                        for mode_i in (0, 1, 2):
                            for l_len in (1, 2):
                                settings.append((w1, w2, inv1, inv2, layer, is_ct, a_i, mode_i, l_len))
    assert len(settings) == 1152
    return settings


def build_stage2_settings() -> list[tuple[str, int, int, int, int, str, int, int, int, int]]:
    settings: list[tuple[str, int, int, int, int, str, int, int, int, int]] = []
    width_groups = [
        ("SameWidth_6..8", [(6, 6), (7, 7), (8, 8)]),
        ("KryptosAbscissa_7x8", [(7, 8), (8, 7)]),
        ("KryptosPalimpsest_7x10", [(7, 10), (10, 7)]),
        ("AbscissaPalimpsest_8x10", [(8, 10), (10, 8)]),
    ]
    for grp_name, pairs in width_groups:
        for w1, w2 in pairs:
            for inv1, inv2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
                for layer in ["S_T1_T2", "T1_S_T2", "T1_T2_S"]:
                    for is_ct in (0, 1):
                        for a_i in (0, 1):
                            for mode_i in (0, 1, 2):
                                for l_len in range(1, 13):
                                    settings.append(
                                        (grp_name, w1, w2, inv1, inv2, layer, is_ct, a_i, mode_i, l_len)
                                    )
    assert len(settings) == 15552
    assert len({s[1:] for s in settings}) == 15552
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
    held_truth = CRIBS[63]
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
        mode_str = MODE_NAMES[j["mode"]]
        is_ct = bool(j["is_ct"])

        for wit in wits:
            masked_pt, filled_pt = decrypt_double_autokey_with_mask_py(
                ct_str,
                j["w1"],
                wit["pi1"],
                bool(j["inv1"]),
                j["w2"],
                wit["pi2"],
                bool(j["inv2"]),
                j["layer"],
                is_ct,
                alpha_str,
                mode_str,
                wit["primer"],
            )
            assert masked_pt[21:34] == CRIBS[21] and filled_pt[21:34] == CRIBS[21]
            assert (
                encrypt_double_autokey_py(
                    filled_pt,
                    j["w1"],
                    wit["pi1"],
                    bool(j["inv1"]),
                    j["w2"],
                    wit["pi2"],
                    bool(j["inv2"]),
                    j["layer"],
                    is_ct,
                    alpha_str,
                    mode_str,
                    wit["primer"],
                )
                == ct_str
            )
            sc73 = score_unknown_73_bigram(masked_pt, log_pi, log_trans)
            n_det73 = sum(1 for u in UNKNOWN_INDICES if masked_pt[u] != "?")
            # Normalize per determined unknown char so missing unconstrained cosets cannot boost LL (which is negative)
            mean_ll = sc73 / max(n_det73, 1) if n_det73 >= 20 else -999.0
            rank_tuple = (
                round(mean_ll, 9),
                n_det73,
                -int(j["l"]),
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
                    "autokey": "CT" if is_ct else "PT",
                    "alpha": "STD" if j["alpha_idx"] == 0 else "KRYPTOS",
                    "mode": mode_str,
                    "l": j["l"],
                    "pi1": wit["pi1"],
                    "pi2": wit["pi2"],
                    "primer": wit["primer"],
                    "determined_unknown_73": n_det73,
                    "unknown_73_mean_bigram_ll": round(mean_ll, 6),
                    "predicted_bc_11": masked_pt[63:74],
                    "masked_pt_97": masked_pt,
                    "filled_pt_97": filled_pt,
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
    print(f"[1/5] Compiling H280 Rust exact autokey solver in {work_dir} ...", flush=True)
    solver_exe = work_dir / "h280_solver.exe"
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
    print("[2/5] Running Stage 1 split-crib holdout test (17 targets x 1,152 settings = 19,584 jobs)...", flush=True)
    s1_settings = build_stage1_settings()
    rng1 = random.Random(SEED_STAGE1)

    s1_pos_specs = [
        (6, 6, 0, 0, "S_T1_T2", 0, 0, "Vig", 1),
        (6, 6, 1, 1, "T1_T2_S", 1, 1, "Beau", 2),
        (7, 7, 0, 1, "T1_S_T2", 0, 1, "Var", 1),
        (7, 7, 1, 0, "T1_T2_S", 1, 0, "Vig", 2),
        (7, 8, 0, 0, "T1_S_T2", 1, 1, "Beau", 1),
        (7, 8, 0, 1, "S_T1_T2", 0, 0, "Beau", 2),
        (8, 7, 1, 0, "T1_S_T2", 0, 1, "Vig", 2),
        (8, 7, 1, 1, "S_T1_T2", 1, 0, "Var", 1),
    ]
    assert len(s1_pos_specs) == N_STAGE1_POS

    s1_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s1_pos_truths: list[dict[str, Any]] = []
    for idx, (w1, w2, inv1, inv2, layer, is_ct, a_i, mode_name, l_len) in enumerate(s1_pos_specs):
        pi1, pi2 = make_distinct_perm_pair(rng1, w1, w2)
        primer = [rng1.randrange(26) for _ in range(l_len)]
        alpha_str = STD_ALPHABET if a_i == 0 else KRYPTOS_ALPHABET
        pt_true = passages[idx]
        ct_syn = encrypt_double_autokey_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, bool(is_ct), alpha_str, mode_name, primer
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
                "autokey": "CT" if is_ct else "PT",
                "alpha": "STD" if a_i == 0 else "KRYPTOS",
                "mode": mode_name,
                "l": l_len,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_STAGE1_SHUF):
        shuf_chars = list(K4_CIPHERTEXT)
        random.Random(SEED_STAGE1 + 500 + s).shuffle(shuf_chars)
        s1_targets.append((f"s1_shuf_{s}", "".join(shuf_chars)))

    s1_lines: list[str] = []
    for tag, ct_s in s1_targets:
        for w1, w2, inv1, inv2, layer, is_ct, a_i, mode_i, l_len in s1_settings:
            s1_lines.append(
                f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{is_ct}\t{a_i}\t{mode_i}\t{l_len}\t16\n"
            )
    s1_tsv = work_dir / "s1_jobs.tsv"
    s1_out = work_dir / "s1_out.json"
    s1_tsv_text = "".join(s1_lines)
    if s1_tsv.exists() and s1_out.exists() and s1_tsv.read_text(encoding="utf-8") == s1_tsv_text:
        s1_raw = json.loads(s1_out.read_text(encoding="utf-8"))
        assert len(s1_raw.get("jobs", [])) == len(s1_lines)
        print(
            f"      Loaded verified cached Stage 1 output ({len(s1_lines)} exact jobs, "
            f"{s1_raw['total_elapsed_sec']:.2f}s).",
            flush=True,
        )
    else:
        s1_tsv.write_text(s1_tsv_text, encoding="utf-8")
        s1_raw = run_rust_jobs(solver_exe, s1_tsv, s1_out, f"21:{CRIBS[21]}")
    print(
        f"      Stage 1 done in {s1_raw['total_elapsed_sec']:.2f}s "
        f"(M=5 N=19 oracle {s1_raw['oracle_m5_n19']['passed']}/{s1_raw['oracle_m5_n19']['total']} PASS).",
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
        ev["planted_summary"] = {k: tr[k] for k in ("w1", "w2", "dir", "layer", "autokey", "alpha", "mode", "l")}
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
        f"Positives >=8/11: {sum(1 for e in s1_pos_evals if e['heldout_bc_matches'] >= 8)}/{N_STAGE1_POS}, "
        f"Shuffles max BC: {max(e['heldout_bc_matches'] for e in s1_shuf_evals)}/11",
        flush=True,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2: Full-Scope 15,552-Setting Exact Closure (K4 + 6 Blinded Positives + 5 Shuffles)
    # ─────────────────────────────────────────────────────────────────────────
    print(
        "[3/5] Running Stage 2 full 15,552-setting exact scan across 12 targets (= 186,624 jobs)...",
        flush=True,
    )
    s2_settings = build_stage2_settings()
    rng2 = random.Random(SEED_STAGE2)

    s2_pos_specs = [
        ("SameWidth_6..8", 7, 7, 0, 0, "T1_S_T2", 0, 1, "Vig", 7),
        ("SameWidth_6..8", 8, 8, 1, 1, "T1_T2_S", 1, 0, "Beau", 8),
        ("KryptosAbscissa_7x8", 7, 8, 0, 1, "S_T1_T2", 0, 0, "Var", 6),
        ("KryptosPalimpsest_7x10", 7, 10, 1, 0, "T1_S_T2", 1, 1, "Var", 10),
        ("AbscissaPalimpsest_8x10", 8, 10, 0, 1, "T1_S_T2", 0, 1, "Beau", 9),
        ("AbscissaPalimpsest_8x10", 10, 8, 1, 0, "S_T1_T2", 1, 0, "Vig", 11),
    ]
    assert len(s2_pos_specs) == N_STAGE2_POS

    s2_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s2_pos_truths: list[dict[str, Any]] = []
    for idx, (grp, w1, w2, inv1, inv2, layer, is_ct, a_i, mode_name, l_len) in enumerate(s2_pos_specs):
        pi1, pi2 = make_distinct_perm_pair(rng2, w1, w2)
        primer = [rng2.randrange(26) for _ in range(l_len)]
        alpha_str = STD_ALPHABET if a_i == 0 else KRYPTOS_ALPHABET
        pt_true = passages[12 + idx]
        ct_syn = encrypt_double_autokey_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, bool(is_ct), alpha_str, mode_name, primer
        )
        tag = f"s2_pos_{idx}"
        s2_targets.append((tag, ct_syn))
        s2_pos_truths.append(
            {
                "tag": tag,
                "group": grp,
                "w1": w1,
                "w2": w2,
                "inv1": bool(inv1),
                "inv2": bool(inv2),
                "dir": dir_label(bool(inv1), bool(inv2)),
                "layer": layer,
                "is_ct": bool(is_ct),
                "autokey": "CT" if is_ct else "PT",
                "alpha_idx": a_i,
                "alpha": "STD" if a_i == 0 else "KRYPTOS",
                "mode_int": MODE_TO_INT[mode_name],
                "mode": mode_name,
                "l": l_len,
                "pi1": pi1,
                "pi2": pi2,
                "primer": primer,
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

    s2_lines: list[str] = []
    for tag, ct_s in s2_targets:
        for _grp, w1, w2, inv1, inv2, layer, is_ct, a_i, mode_i, l_len in s2_settings:
            s2_lines.append(
                f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{is_ct}\t{a_i}\t{mode_i}\t{l_len}\t1\n"
            )
    assert len(s2_lines) == 12 * 15552

    s2_tsv = work_dir / "s2_jobs.tsv"
    s2_out = work_dir / "s2_out.json"
    cribs_24_arg = ",".join(f"{pos}:{word}" for pos, word in sorted(CRIBS.items()))
    s2_tsv_text = "".join(s2_lines)
    if s2_tsv.exists() and s2_out.exists() and s2_tsv.read_text(encoding="utf-8") == s2_tsv_text:
        s2_raw = json.loads(s2_out.read_text(encoding="utf-8"))
        assert len(s2_raw.get("jobs", [])) == len(s2_lines)
        print(
            f"      Loaded verified cached Stage 2 output ({len(s2_lines)} exact jobs, "
            f"{s2_raw['total_elapsed_sec']:.2f}s).",
            flush=True,
        )
    else:
        s2_tsv.write_text(s2_tsv_text, encoding="utf-8")
        s2_raw = run_rust_jobs(solver_exe, s2_tsv, s2_out, cribs_24_arg)
    print(
        f"      Stage 2 186,624 exact jobs completed in {s2_raw['total_elapsed_sec']:.2f}s!",
        flush=True,
    )

    print("[4/5] Enumerating full witness sets on all SAT settings & running independent 97-char audits...", flush=True)
    s2_ct_map = dict(s2_targets)
    sat_jobs = [j for j in s2_raw["jobs"] if j["status"] == "witness_found"]
    unresolved_jobs = [j for j in s2_raw["jobs"] if j["status"] == "unresolved_timeout"]
    assert len(unresolved_jobs) == 0, f"Unexpected unresolved jobs: {unresolved_jobs[:5]}"

    multi_wit_map: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    if sat_jobs:
        enum_lines = []
        for j in sat_jobs:
            ct_s = s2_ct_map[j["tag"]]
            enum_lines.append(
                f"{j['tag']}\t{ct_s}\t{j['w1']}\t{j['w2']}\t{int(j['inv1'])}\t{int(j['inv2'])}\t"
                f"{j['layer']}\t{int(j['is_ct'])}\t{j['alpha_idx']}\t{j['mode']}\t{j['l']}\t64\n"
            )
        enum_tsv = work_dir / "s2_enum.tsv"
        enum_out = work_dir / "s2_enum.json"
        enum_tsv.write_text("".join(enum_lines), encoding="utf-8")
        enum_raw = run_rust_jobs(solver_exe, enum_tsv, enum_out, cribs_24_arg)
        for ej in enum_raw["jobs"]:
            kt = (
                ej["tag"],
                ej["w1"],
                ej["w2"],
                bool(ej["inv1"]),
                bool(ej["inv2"]),
                ej["layer"],
                bool(ej["is_ct"]),
                ej["alpha_idx"],
                ej["mode"],
                ej["l"],
            )
            multi_wit_map[kt] = ej["witnesses"]

    setting_grp_map = {
        (w1, w2, bool(inv1), bool(inv2), layer, bool(is_ct), a_i, mode_i, l_len): grp
        for grp, w1, w2, inv1, inv2, layer, is_ct, a_i, mode_i, l_len in s2_settings
    }

    s2_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s2_targets}
    for j in s2_raw["jobs"]:
        s2_by_tag[j["tag"]].append(j)
    for t in s2_by_tag:
        assert len(s2_by_tag[t]) == 15552

    def audit_hit_setting(tag: str, ct_s: str, j: dict[str, Any]) -> dict[str, Any]:
        kt = (
            tag,
            j["w1"],
            j["w2"],
            bool(j["inv1"]),
            bool(j["inv2"]),
            j["layer"],
            bool(j["is_ct"]),
            j["alpha_idx"],
            j["mode"],
            j["l"],
        )
        raw_wits = multi_wit_map.get(kt, j["witnesses"])
        assert len(raw_wits) >= 1
        alpha_str = STD_ALPHABET if j["alpha_idx"] == 0 else KRYPTOS_ALPHABET
        mode_str = MODE_NAMES[j["mode"]]
        is_ct = bool(j["is_ct"])

        wits, swap_capped = expand_witnesses_under_equal_length_swaps(
            ct_s,
            CRIB_CHARS,
            j["w1"],
            bool(j["inv1"]),
            j["w2"],
            bool(j["inv2"]),
            j["layer"],
            is_ct,
            alpha_str,
            mode_str,
            j["l"],
            raw_wits,
            cap=256,
        )

        masked_list: list[str] = []
        first_filled = ""
        for wi, wit in enumerate(wits):
            mpt, fpt = decrypt_double_autokey_with_mask_py(
                ct_s,
                j["w1"],
                wit["pi1"],
                bool(j["inv1"]),
                j["w2"],
                wit["pi2"],
                bool(j["inv2"]),
                j["layer"],
                is_ct,
                alpha_str,
                mode_str,
                wit["primer"],
            )
            assert check_cribs(fpt) == (24, 24)
            re_ct = encrypt_double_autokey_py(
                fpt,
                j["w1"],
                wit["pi1"],
                bool(j["inv1"]),
                j["w2"],
                wit["pi2"],
                bool(j["inv2"]),
                j["layer"],
                is_ct,
                alpha_str,
                mode_str,
                wit["primer"],
            )
            assert re_ct == ct_s, f"97-char re-encryption mismatch on {kt}"
            masked_list.append(mpt)
            if wi == 0:
                first_filled = fpt

        forced_unknown: dict[int, str] = {}
        for pos0 in UNKNOWN_INDICES:
            chars = {m[pos0] for m in masked_list}
            if len(chars) == 1 and "?" not in chars:
                forced_unknown[pos0 + 1] = next(iter(chars))

        return {
            "group": setting_grp_map[kt[1:]],
            "w1": j["w1"],
            "w2": j["w2"],
            "dir": dir_label(bool(j["inv1"]), bool(j["inv2"])),
            "layer": j["layer"],
            "autokey": "CT" if is_ct else "PT",
            "alpha": "STD" if j["alpha_idx"] == 0 else "KRYPTOS",
            "mode": mode_str,
            "l": j["l"],
            "enumerated_witness_count": len(wits),
            "witness_cap_reached": len(raw_wits) >= 64 or swap_capped,
            "first_witness": wits[0],
            "first_plaintext_97": first_filled,
            "forced_unknown_count": len(forced_unknown),
            "forced_unknown_1idx": forced_unknown,
            "independent_97char_reencryption_verified": True,
        }

    k4_s2_jobs = s2_by_tag["k4"]
    k4_hits = [audit_hit_setting("k4", K4_CIPHERTEXT, j) for j in k4_s2_jobs if j["status"] == "witness_found"]

    width_breakdown: list[dict[str, Any]] = []
    for w1, w2 in [(6, 6), (7, 7), (8, 8), (7, 8), (8, 7), (7, 10), (10, 7), (8, 10), (10, 8)]:
        sub = [j for j in k4_s2_jobs if j["w1"] == w1 and j["w2"] == w2]
        width_breakdown.append(
            {
                "w1": w1,
                "w2": w2,
                "perm_space": math.factorial(w1) * math.factorial(w2),
                "settings": len(sub),
                "exact_zero": sum(1 for j in sub if j["status"] == "exact_zero"),
                "witness_found": sum(1 for j in sub if j["status"] == "witness_found"),
                "unresolved_timeout": sum(1 for j in sub if j["status"] == "unresolved_timeout"),
                "total_nodes": sum(j["nodes"] for j in sub),
                "sum_thread_ms": sum(j["elapsed_ms"] for j in sub),
            }
        )

    s2_pos_audits: list[dict[str, Any]] = []
    for tr in s2_pos_truths:
        pjobs = s2_by_tag[tr["tag"]]
        hits = [audit_hit_setting(tr["tag"], tr["ct_syn"], j) for j in pjobs if j["status"] == "witness_found"]
        true_hit = None
        other_hits = []
        for h in hits:
            if (
                h["w1"] == tr["w1"]
                and h["w2"] == tr["w2"]
                and h["dir"] == tr["dir"]
                and h["layer"] == tr["layer"]
                and h["autokey"] == tr["autokey"]
                and h["alpha"] == tr["alpha"]
                and h["mode"] == tr["mode"]
                and h["l"] == tr["l"]
            ):
                true_hit = h
            else:
                other_hits.append(h)

        assert true_hit is not None, f"Failed to recover blinded positive {tr['tag']} across 15,552 settings!"
        forced_map = true_hit["forced_unknown_1idx"]
        forced_correct = sum(1 for pos1, ch in forced_map.items() if tr["pt_true"][pos1 - 1] == ch)
        forced_wrong = len(forced_map) - forced_correct
        assert forced_wrong == 0, f"Forced unknown letter disagreed with truth in {tr['tag']}"
        first_unk_match = sum(
            1 for u in UNKNOWN_INDICES if true_hit["first_plaintext_97"][u] == tr["pt_true"][u]
        )

        s2_pos_audits.append(
            {
                "tag": tr["tag"],
                "planted": {
                    k: tr[k]
                    for k in ("group", "w1", "w2", "dir", "layer", "autokey", "alpha", "mode", "l", "pi1", "pi2")
                },
                "settings_scanned": len(pjobs),
                "unresolved_timeout": sum(1 for j in pjobs if j["status"] == "unresolved_timeout"),
                "total_hit_settings": len(hits),
                "spurious_other_settings": len(other_hits),
                "true_setting_recovered": True,
                "true_setting_witness_count": true_hit["enumerated_witness_count"],
                "forced_unknown_letters_count": len(forced_map),
                "forced_unknown_correct": forced_correct,
                "forced_unknown_wrong": forced_wrong,
                "first_witness_unknown_73_matches": first_unk_match,
                "ct_syn": tr["ct_syn"],
                "recovered_first_witness": true_hit["first_witness"],
                "recovered_first_plaintext_97": true_hit["first_plaintext_97"],
                "independent_97char_reencryption_verified": True,
                "total_nodes": sum(j["nodes"] for j in pjobs),
            }
        )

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

    print("[5/5] Writing results.json ...", flush=True)
    payload = {
        "experiment_id": "H280",
        "title": (
            "二重不完全列転置（核心9幅ペア全順列対：同幅6..8・7×8・7×10・8×10）× 自己鍵（PT/CT-Autokey "
            "L=1..12 全未知初期鍵・全3換字層・全4方向）厳密検証とホールドアウト予測"
        ),
        "newly_confirmed_k4_chars": 0 if not k4_hits else max(h["forced_unknown_count"] for h in k4_hits),
        "oracle_m5_n19_3x3_3x4_4x3": s2_raw["oracle_m5_n19"],
        "compute": {
            "threads": THREADS,
            "stage1_jobs": len(s1_lines),
            "stage1_elapsed_sec": round(s1_raw["total_elapsed_sec"], 3),
            "stage2_jobs": len(s2_lines),
            "stage2_elapsed_sec": round(s2_raw["total_elapsed_sec"], 3),
            "total_wall_sec": round(
                max(time.time() - t_all, s1_raw["total_elapsed_sec"] + s2_raw["total_elapsed_sec"]),
                3,
            ),
        },
        "stage1_split_crib_holdout": {
            "train_crib": "22..34 EASTNORTHEAST (13 chars)",
            "heldout_test_crib": "64..74 BERLINCLOCK (11 chars, untouched in search, scoring & tie-break)",
            "settings_per_target": len(s1_settings),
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
            "settings_per_target": len(s2_settings),
            "real_k4_summary": {
                "settings_tested": len(k4_s2_jobs),
                "exact_zero": sum(1 for j in k4_s2_jobs if j["status"] == "exact_zero"),
                "witness_found": len(k4_hits),
                "unresolved_timeout": sum(1 for j in k4_s2_jobs if j["status"] == "unresolved_timeout"),
                "total_nodes": sum(j["nodes"] for j in k4_s2_jobs),
            },
            "real_k4_breakdown_by_width_pair": width_breakdown,
            "real_k4_hits": k4_hits,
            "blinded_positive_controls_summary": {
                "count": N_STAGE2_POS,
                "settings_scanned_per_positive": len(s2_settings),
                "recovered": sum(1 for a in s2_pos_audits if a["true_setting_recovered"]),
                "total_forced_unknown_wrong": sum(a["forced_unknown_wrong"] for a in s2_pos_audits),
                "total_spurious_other_settings": sum(a["spurious_other_settings"] for a in s2_pos_audits),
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

    (HERE / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"H280 Done! K4 Stage 2 exact_zero={payload['stage2_full_24crib_exact']['real_k4_summary']['exact_zero']}/15552, "
        f"hits={len(k4_hits)}, unresolved=0, wall={payload['compute']['total_wall_sec']}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
