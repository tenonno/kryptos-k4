"""H282: Exact exhaustive verification and split-crib holdout prediction for physical right-tableau
heterogeneous lookup (`outer STD x inner KRYPTOS`: Cyrillic Projector-style Quagmire II & reverse
Quagmire I) composed with Double Ragged Unpadded Columnar Transposition across all 4 directions
and all 3 substitution layers (`S_T1_T2`, middle sandwich `T1_S_T2`, `T1_T2_S`):

  - Part A: Heterogeneous Periodic Substitution (`(A_P, A_C) in {(STD, KRY), (KRY, STD)}` x
    `s_P in {+1, -1}` x `p = 2..12`, all `26^p` keys) across 13 sculpture/clue width pairs
    `(6,6),(7,7),(8,8),(6,8),(8,6),(7,8),(8,7),(7,9),(9,7),(7,10),(10,7),(8,10),(10,8)`
    = 6,864 non-redundant exact settings (27,456 full schedules).
  - Part B: Heterogeneous PT/CT-Autokey (all 32 laws `(A_P, A_C) x (PT, CT) x (A_K in {STD, KRY})
    x (s_P, s_K in {+1, -1}^2)`, including non-linear cross-alphabet feedback `STD <-> KRYPTOS`,
    `L = 1..12`, all `26^L` unknown initial primers) across `(6,6),(7,7),(7,8),(8,7)`
    = 18,432 exact settings.
  - Combined Stage 2 scan: 25,296 exact settings per target x 12 targets (Real K4 + 6 blinded
    positives + 5 letter-frequency-preserving shuffles) = 303,552 exact jobs (`unresolved = 0`).
  - Stage 1 split-crib holdout (`EASTNORTHEAST` 13 chars ONLY -> blind `BERLINCLOCK` 11 chars):
    3,552 settings (480 Part A + 3,072 Part B) across Real K4 + 8 blinded positives + 8 shuffles.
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
SEED_STAGE1 = 2026121982
SEED_STAGE2 = 2026121983

N_STAGE1_POS = 8
N_STAGE1_SHUF = 8
N_STAGE2_POS = 6
N_STAGE2_SHUF = 5

ALPHAS = (STD_ALPHABET, KRYPTOS_ALPHABET)
ALPHA_NAMES = ("STD", "KRYPTOS")

UNKNOWN_BLOCKS: list[tuple[int, int]] = [(0, 21), (34, 63), (74, 97)]
UNKNOWN_INDICES: list[int] = [i for a, b in UNKNOWN_BLOCKS for i in range(a, b)]
assert len(UNKNOWN_INDICES) == 73
assert all(i not in CRIB_CHARS for i in UNKNOWN_INDICES)


def find_work_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "Temp" if local_app else Path(tempfile.gettempdir())
    wd = base / "k4_h282_double_col_tableau_hetero"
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


def pair_indices(pair_idx: int) -> tuple[int, int]:
    return (0, 1) if pair_idx == 0 else (1, 0)


def pair_label(pair_idx: int) -> str:
    return "STD_to_KRY" if pair_idx == 0 else "KRY_to_STD"


def decode_law_id(law_id: int) -> dict[str, Any]:
    pair_idx = (law_id >> 4) & 1
    is_ct = bool((law_id >> 3) & 1)
    ak_idx = (law_id >> 2) & 1
    sp = 1 if ((law_id >> 1) & 1) == 0 else -1
    sk = 1 if (law_id & 1) == 0 else -1
    ap_idx, ac_idx = pair_indices(pair_idx)
    fb_src_idx = ac_idx if is_ct else ap_idx
    return {
        "law_id": law_id,
        "pair_idx": pair_idx,
        "pair": pair_label(pair_idx),
        "ap": ALPHA_NAMES[ap_idx],
        "ac": ALPHA_NAMES[ac_idx],
        "autokey": "CT" if is_ct else "PT",
        "is_ct": is_ct,
        "ak_idx": ak_idx,
        "ak": ALPHA_NAMES[ak_idx],
        "sp": sp,
        "sk": sk,
        "nonlinear_cross_axis": ak_idx != fb_src_idx,
    }


def encode_law_id(pair_idx: int, is_ct: bool, ak_idx: int, sp: int, sk: int) -> int:
    b4 = pair_idx & 1
    b3 = 1 if is_ct else 0
    b2 = ak_idx & 1
    b1 = 0 if sp > 0 else 1
    b0 = 0 if sk > 0 else 1
    return (b4 << 4) | (b3 << 3) | (b2 << 2) | (b1 << 1) | b0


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


# ── Part A: Heterogeneous Periodic Encryption / Decryption / Symmetry Closure ──

def encrypt_hetero_periodic_py(
    pt: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    pair_idx: int,
    mode: int,
    raw_key: list[int],
) -> str:
    n = len(pt)
    p = len(raw_key)
    key = [0 if k == 255 else k for k in raw_key]
    ap_i, ac_i = pair_indices(pair_idx)
    ap_s, ac_s = ALPHAS[ap_i], ALPHAS[ac_i]
    rp_map = {ch: i for i, ch in enumerate(ap_s)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    ct_chars = [""] * n
    for u, ch in enumerate(pt):
        v = t1[u]
        z = t2[v]
        res = u % p if layer == "S_T1_T2" else (v % p if layer == "T1_S_T2" else z % p)
        rp = rp_map[ch]
        rc = (rp + key[res]) % 26 if mode == 0 else (key[res] - rp) % 26
        ct_chars[z] = ac_s[rc]
    return "".join(ct_chars)


def decrypt_hetero_periodic_with_mask_py(
    ct: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    pair_idx: int,
    mode: int,
    raw_key: list[int],
) -> tuple[str, str]:
    n = len(ct)
    p = len(raw_key)
    ap_i, ac_i = pair_indices(pair_idx)
    ap_s, ac_s = ALPHAS[ap_i], ALPHAS[ac_i]
    rc_map = {ch: i for i, ch in enumerate(ac_s)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    masked: list[str] = []
    filled: list[str] = []
    for u in range(n):
        v = t1[u]
        z = t2[v]
        res = u % p if layer == "S_T1_T2" else (v % p if layer == "T1_S_T2" else z % p)
        rk = raw_key[res]
        kv = 0 if rk == 255 else rk
        rc = rc_map[ct[z]]
        rp = (rc - kv) % 26 if mode == 0 else (kv - rc) % 26
        ch = ap_s[rp]
        filled.append(ch)
        masked.append("?" if rk == 255 else ch)
    return "".join(masked), "".join(filled)


def recover_periodic_key_py(
    ct: str,
    crib_map: dict[int, str],
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    pair_idx: int,
    mode: int,
    p: int,
) -> list[int] | None:
    n = len(ct)
    ap_i, ac_i = pair_indices(pair_idx)
    ap_s, ac_s = ALPHAS[ap_i], ALPHAS[ac_i]
    rp_map = {ch: i for i, ch in enumerate(ap_s)}
    rc_map = {ch: i for i, ch in enumerate(ac_s)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    key = [255] * p
    for u, pt_ch in crib_map.items():
        v = t1[u]
        z = t2[v]
        res = u % p if layer == "S_T1_T2" else (v % p if layer == "T1_S_T2" else z % p)
        rp = rp_map[pt_ch]
        rc = rc_map[ct[z]]
        kv = (rc - rp) % 26 if mode == 0 else (rc + rp) % 26
        if key[res] == 255:
            key[res] = kv
        elif key[res] != kv:
            return None
    return key


# ── Part B: Heterogeneous Autokey Encryption / Decryption / Primer Recovery ──

def hetero_autokey_enc_stream(x_str: str, raw_primer: list[int], law_id: int) -> str:
    meta = decode_law_id(law_id)
    ap_i, ac_i = pair_indices(meta["pair_idx"])
    ap_s, ac_s, ak_s = ALPHAS[ap_i], ALPHAS[ac_i], ALPHAS[meta["ak_idx"]]
    rp_m = {c: i for i, c in enumerate(ap_s)}
    rk_m = {c: i for i, c in enumerate(ak_s)}
    sp, sk, is_ct = meta["sp"], meta["sk"], meta["is_ct"]
    primer = [0 if k == 255 else k for k in raw_primer]
    l_len = len(primer)
    y_chars: list[str] = []
    for i, x_ch in enumerate(x_str):
        rp = rp_m[x_ch]
        if i < l_len:
            rc = (sp * rp + primer[i]) % 26
        else:
            f_ch = y_chars[i - l_len] if is_ct else x_str[i - l_len]
            rc = (sp * rp + sk * rk_m[f_ch]) % 26
        y_chars.append(ac_s[rc])
    return "".join(y_chars)


def encrypt_hetero_autokey_py(
    pt: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    law_id: int,
    raw_primer: list[int],
) -> str:
    n = len(pt)
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    if layer == "S_T1_T2":
        y_str = hetero_autokey_enc_stream(pt, raw_primer, law_id)
        out = [""] * n
        for u in range(n):
            out[t2[t1[u]]] = y_str[u]
        return "".join(out)
    elif layer == "T1_S_T2":
        x_arr = [""] * n
        for u in range(n):
            x_arr[t1[u]] = pt[u]
        y_str = hetero_autokey_enc_stream("".join(x_arr), raw_primer, law_id)
        out = [""] * n
        for v in range(n):
            out[t2[v]] = y_str[v]
        return "".join(out)
    elif layer == "T1_T2_S":
        x_arr = [""] * n
        for u in range(n):
            x_arr[t2[t1[u]]] = pt[u]
        return hetero_autokey_enc_stream("".join(x_arr), raw_primer, law_id)
    else:
        raise ValueError(layer)


def decrypt_hetero_autokey_with_mask_py(
    ct: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    law_id: int,
    raw_primer: list[int],
) -> tuple[str, str]:
    n = len(ct)
    l_len = len(raw_primer)
    meta = decode_law_id(law_id)
    ap_i, ac_i = pair_indices(meta["pair_idx"])
    ap_s, ac_s, ak_s = ALPHAS[ap_i], ALPHAS[ac_i], ALPHAS[meta["ak_idx"]]
    rc_m = {c: i for i, c in enumerate(ac_s)}
    rk_m = {c: i for i, c in enumerate(ak_s)}
    sp, sk, is_ct = meta["sp"], meta["sk"], meta["is_ct"]
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)

    if layer == "S_T1_T2":
        y_chars = [ct[t2[t1[u]]] for u in range(n)]
    elif layer == "T1_S_T2":
        y_chars = [ct[t2[v]] for v in range(n)]
    elif layer == "T1_T2_S":
        y_chars = list(ct)
    else:
        raise ValueError(layer)

    x_chars = [""] * n
    x_unk = [False] * n
    for i in range(n):
        rc = rc_m[y_chars[i]]
        if i < l_len:
            rk_v = raw_primer[i]
            x_unk[i] = rk_v == 255
            kv = 0 if rk_v == 255 else rk_v
            rp = (sp * (rc - kv)) % 26
        elif is_ct:
            x_unk[i] = False
            rp = (sp * (rc - sk * rk_m[y_chars[i - l_len]])) % 26
        else:
            x_unk[i] = x_unk[i - l_len]
            rp = (sp * (rc - sk * rk_m[x_chars[i - l_len]])) % 26
        x_chars[i] = ap_s[rp]

    filled: list[str] = []
    masked: list[str] = []
    for u in range(n):
        idx = u if layer == "S_T1_T2" else (t1[u] if layer == "T1_S_T2" else t2[t1[u]])
        ch = x_chars[idx]
        filled.append(ch)
        masked.append("?" if x_unk[idx] else ch)
    return "".join(masked), "".join(filled)


def recover_hetero_primer_py(
    ct: str,
    crib_map: dict[int, str],
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    law_id: int,
    l_len: int,
) -> list[int] | None:
    n = len(ct)
    meta = decode_law_id(law_id)
    ap_i, ac_i = pair_indices(meta["pair_idx"])
    ap_s, ac_s, ak_s = ALPHAS[ap_i], ALPHAS[ac_i], ALPHAS[meta["ak_idx"]]
    rp_m = {c: i for i, c in enumerate(ap_s)}
    rc_m = {c: i for i, c in enumerate(ac_s)}
    rk_m = {c: i for i, c in enumerate(ak_s)}
    sp, sk, is_ct = meta["sp"], meta["sk"], meta["is_ct"]
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)

    x_crib: list[str | None] = [None] * n
    if layer == "S_T1_T2":
        for u, ch in crib_map.items():
            x_crib[u] = ch
        y_chars = [ct[t2[t1[u]]] for u in range(n)]
    elif layer == "T1_S_T2":
        for u, ch in crib_map.items():
            x_crib[t1[u]] = ch
        y_chars = [ct[t2[v]] for v in range(n)]
    elif layer == "T1_T2_S":
        for u, ch in crib_map.items():
            x_crib[t2[t1[u]]] = ch
        y_chars = list(ct)
    else:
        raise ValueError(layer)

    primer = [255] * l_len
    if is_ct:
        for r in range(l_len):
            if x_crib[r] is not None:
                primer[r] = (rc_m[y_chars[r]] - sp * rp_m[x_crib[r]]) % 26  # type: ignore[index]
        for i in range(n):
            if x_crib[i] is not None:
                rc = rc_m[y_chars[i]]
                if i < l_len:
                    kv = 0 if primer[i] == 255 else primer[i]
                    x_dec = ap_s[(sp * (rc - kv)) % 26]
                else:
                    x_dec = ap_s[(sp * (rc - sk * rk_m[y_chars[i - l_len]])) % 26]
                if x_dec != x_crib[i]:
                    return None
    else:
        for r in range(l_len):
            c0 = next((idx for idx in range(r, n, l_len) if x_crib[idx] is not None), None)
            if c0 is not None:
                cur_x = x_crib[c0]
                assert cur_x is not None
                pos = c0
                while pos >= l_len:
                    rk_req = (sk * (rc_m[y_chars[pos]] - sp * rp_m[cur_x])) % 26
                    cur_x = ak_s[rk_req]
                    pos -= l_len
                k_r = (rc_m[y_chars[r]] - sp * rp_m[cur_x]) % 26
                primer[r] = k_r

                x_dec = ap_s[(sp * (rc_m[y_chars[r]] - k_r)) % 26]
                if x_crib[r] is not None and x_dec != x_crib[r]:
                    return None
                for q in range(r + l_len, n, l_len):
                    x_dec = ap_s[(sp * (rc_m[y_chars[q]] - sk * rk_m[x_dec])) % 26]
                    if x_crib[q] is not None and x_dec != x_crib[q]:
                        return None
    return primer


def expand_under_equal_length_swaps(
    ct: str,
    w1: int,
    w2: int,
    base_wits: list[dict[str, Any]],
    key_field: str,
    recover_fn: Any,
    cap: int = 256,
) -> tuple[list[dict[str, Any]], bool]:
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
        rec = recover_fn(list(p1), list(p2))
        assert rec == list(w[key_field]), f"Key/primer cross-check mismatch: {rec} != {w[key_field]}"
        if (p1, p2) not in seen:
            seen.add((p1, p2))
            expanded.append({"pi1": list(p1), "pi2": list(p2), key_field: rec})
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
                p1_l = list(p1)
                p1_l[a], p1_l[b] = p1_l[b], p1_l[a]
                p1_n = tuple(p1_l)
                if (p1_n, p2) in seen:
                    continue
                rec = recover_fn(p1_l, list(p2))
                if rec is not None:
                    seen.add((p1_n, p2))
                    expanded.append({"pi1": p1_l, "pi2": list(p2), key_field: rec})
                    queue.append((p1_n, p2))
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
                p2_l = list(p2)
                p2_l[a], p2_l[b] = p2_l[b], p2_l[a]
                p2_n = tuple(p2_l)
                if (p1, p2_n) in seen:
                    continue
                rec = recover_fn(list(p1), p2_l)
                if rec is not None:
                    seen.add((p1, p2_n))
                    expanded.append({"pi1": list(p1), "pi2": p2_l, key_field: rec})
                    queue.append((p1, p2_n))
                    if len(expanded) >= cap:
                        capped = True
                        break
            if capped:
                break

    return expanded, capped


def score_unknown_73_bigram(masked_pt: str, log_pi: np.ndarray, log_trans: np.ndarray) -> float:
    total = 0.0
    for start, end in UNKNOWN_BLOCKS:
        prev_idx: int | None = None
        for pos in range(start, end):
            ch = masked_pt[pos]
            if ch == "?":
                prev_idx = None
                continue
            cur_idx = ord(ch) - ord("A")
            total += float(log_pi[cur_idx]) if prev_idx is None else float(log_trans[prev_idx, cur_idx])
            prev_idx = cur_idx
    return total


def make_distinct_perm_pair(rng: random.Random, w1: int, w2: int) -> tuple[list[int], list[int]]:
    pi1 = list(range(w1))
    pi2 = list(range(w2))
    rng.shuffle(pi1)
    rng.shuffle(pi2)
    while w1 == w2 and pi1 == pi2:
        rng.shuffle(pi2)
    return pi1, pi2


def run_rust_or_cached(
    exe: Path,
    tsv_path: Path,
    tsv_text: str,
    out_path: Path,
    cribs_arg: str,
    n_expected_jobs: int,
    label: str,
) -> dict[str, Any]:
    if tsv_path.exists() and out_path.exists() and tsv_path.read_text(encoding="utf-8") == tsv_text:
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if len(cached.get("jobs", [])) == n_expected_jobs:
            print(
                f"      Loaded verified cached {label} ({n_expected_jobs} jobs, "
                f"{cached['total_elapsed_sec']:.2f}s).",
                flush=True,
            )
            return cached

    tsv_path.write_text(tsv_text, encoding="utf-8")
    subprocess.run(
        [
            str(exe),
            "--jobs",
            str(tsv_path),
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
            str(out_path),
        ],
        check=True,
    )
    return json.loads(out_path.read_text(encoding="utf-8"))


def build_part_a_s1_settings() -> list[tuple[int, int, int, int, str, int, int, int]]:
    out = []
    for w1, w2 in [(6, 6), (7, 7), (8, 8), (7, 8), (8, 7)]:
        for inv1, inv2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            for layer in ["S_T1_T2", "T1_S_T2", "T1_T2_S"]:
                for pair_idx in (0, 1):
                    for mode in (0, 1):
                        for p in (2, 3):
                            out.append((w1, w2, inv1, inv2, layer, pair_idx, mode, p))
    assert len(out) == 480
    return out


def build_part_b_s1_settings() -> list[tuple[int, int, int, int, str, int, int]]:
    out = []
    for w1, w2 in [(6, 6), (7, 7), (7, 8), (8, 7)]:
        for inv1, inv2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            for layer in ["S_T1_T2", "T1_S_T2", "T1_T2_S"]:
                for law_id in range(32):
                    for l_len in (1, 2):
                        out.append((w1, w2, inv1, inv2, layer, law_id, l_len))
    assert len(out) == 3072
    return out


PART_A_S2_WIDTHS = [
    (6, 6),
    (7, 7),
    (8, 8),
    (6, 8),
    (8, 6),
    (7, 8),
    (8, 7),
    (7, 9),
    (9, 7),
    (7, 10),
    (10, 7),
    (8, 10),
    (10, 8),
]
PART_B_S2_WIDTHS = [(6, 6), (7, 7), (7, 8), (8, 7)]


def build_part_a_s2_settings() -> list[tuple[int, int, int, int, str, int, int, int]]:
    out = []
    for w1, w2 in PART_A_S2_WIDTHS:
        for inv1, inv2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            for layer in ["S_T1_T2", "T1_S_T2", "T1_T2_S"]:
                for pair_idx in (0, 1):
                    for mode in (0, 1):
                        for p in range(2, 13):
                            out.append((w1, w2, inv1, inv2, layer, pair_idx, mode, p))
    assert len(out) == 6864
    return out


def build_part_b_s2_settings() -> list[tuple[int, int, int, int, str, int, int]]:
    out = []
    for w1, w2 in PART_B_S2_WIDTHS:
        for inv1, inv2 in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            for layer in ["S_T1_T2", "T1_S_T2", "T1_T2_S"]:
                for law_id in range(32):
                    for l_len in range(1, 13):
                        out.append((w1, w2, inv1, inv2, layer, law_id, l_len))
    assert len(out) == 18432
    return out


def main() -> None:
    t_all = time.time()
    work_dir = find_work_dir()
    print(f"[1/5] Compiling H282 Part A (periodic) & Part B (autokey) Rust solvers in {work_dir} ...", flush=True)
    per_exe = work_dir / "h282_periodic_solver.exe"
    aut_exe = work_dir / "h282_autokey_solver.exe"
    for src_name, dst_exe in [("periodic_solver.rs", per_exe), ("autokey_solver.rs", aut_exe)]:
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "-O",
                "-C",
                "target-cpu=native",
                str(HERE / src_name),
                "-o",
                str(dst_exe),
            ],
            check=True,
        )

    log_pi, log_trans, passages = load_disjoint_english_and_lm()

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 1: Split-Crib Holdout (Train ONLY on 22..34 EASTNORTHEAST, 3,552 settings)
    # ─────────────────────────────────────────────────────────────────────────
    print("[2/5] Running Stage 1 split-crib holdout scan (17 targets x 3,552 settings = 60,384 jobs)...", flush=True)
    s1_a_settings = build_part_a_s1_settings()
    s1_b_settings = build_part_b_s1_settings()
    rng1 = random.Random(SEED_STAGE1)

    s1_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s1_pos_truths: list[dict[str, Any]] = []

    # 4 Part A periodic positives + 4 Part B hetero-autokey positives (including cross-alphabet nonlinear!)
    s1_a_specs = [
        (6, 6, 0, 0, "S_T1_T2", 0, 0, 2),
        (7, 7, 0, 1, "T1_S_T2", 1, 1, 2),
        (8, 8, 0, 0, "T1_T2_S", 0, 1, 3),
        (7, 8, 0, 1, "S_T1_T2", 1, 0, 3),
    ]
    for idx, (w1, w2, inv1, inv2, layer, pair_idx, mode, p) in enumerate(s1_a_specs):
        pi1, pi2 = make_distinct_perm_pair(rng1, w1, w2)
        key = [rng1.randrange(26) for _ in range(p)]
        pt_true = passages[idx]
        ct_syn = encrypt_hetero_periodic_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, pair_idx, mode, key
        )
        tag = f"s1_pos_{idx}"
        s1_targets.append((tag, ct_syn))
        s1_pos_truths.append(
            {
                "tag": tag,
                "part": "PartA_Periodic",
                "w1": w1,
                "w2": w2,
                "dir": dir_label(bool(inv1), bool(inv2)),
                "layer": layer,
                "pair": pair_label(pair_idx),
                "mode": "+rP+K" if mode == 0 else "-rP+K",
                "p_or_l": p,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    s1_b_specs = [
        # (w1, w2, inv1, inv2, layer, law_id, l_len)
        (6, 6, 0, 0, "T1_S_T2", encode_law_id(0, True, 0, 1, 1), 1),   # STD->KRY, CT, AK=STD (cross-axis!), L=1
        (7, 7, 0, 1, "S_T1_T2", encode_law_id(0, False, 1, -1, 1), 2), # STD->KRY, PT, AK=KRY (cross-axis!), L=2
        (7, 8, 0, 0, "T1_T2_S", encode_law_id(1, True, 1, 1, -1), 1),  # KRY->STD, CT, AK=KRY (cross-axis!), L=1
        (8, 7, 1, 0, "T1_S_T2", encode_law_id(1, False, 0, -1, -1), 2),# KRY->STD, PT, AK=STD (cross-axis!), L=2
    ]
    for off, (w1, w2, inv1, inv2, layer, law_id, l_len) in enumerate(s1_b_specs):
        idx = 4 + off
        pi1, pi2 = make_distinct_perm_pair(rng1, w1, w2)
        primer = [rng1.randrange(26) for _ in range(l_len)]
        pt_true = passages[idx]
        ct_syn = encrypt_hetero_autokey_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, law_id, primer
        )
        tag = f"s1_pos_{idx}"
        meta = decode_law_id(law_id)
        s1_targets.append((tag, ct_syn))
        s1_pos_truths.append(
            {
                "tag": tag,
                "part": "PartB_HeteroAutokey",
                "w1": w1,
                "w2": w2,
                "dir": dir_label(bool(inv1), bool(inv2)),
                "layer": layer,
                "pair": meta["pair"],
                "autokey": meta["autokey"],
                "ak": meta["ak"],
                "signs": f"sp={meta['sp']:+d},sk={meta['sk']:+d}",
                "nonlinear_cross_axis": meta["nonlinear_cross_axis"],
                "p_or_l": l_len,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_STAGE1_SHUF):
        sh = list(K4_CIPHERTEXT)
        random.Random(SEED_STAGE1 + 500 + s).shuffle(sh)
        s1_targets.append((f"s1_shuf_{s}", "".join(sh)))

    s1_a_lines = [
        f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{pair_i}\t{mode}\t{p}\t16\n"
        for tag, ct_s in s1_targets
        for w1, w2, inv1, inv2, layer, pair_i, mode, p in s1_a_settings
    ]
    s1_b_lines = [
        f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{law_id}\t{l_len}\t16\n"
        for tag, ct_s in s1_targets
        for w1, w2, inv1, inv2, layer, law_id, l_len in s1_b_settings
    ]

    s1_a_raw = run_rust_or_cached(
        per_exe,
        work_dir / "s1_part_a.tsv",
        "".join(s1_a_lines),
        work_dir / "s1_part_a.json",
        f"21:{CRIBS[21]}",
        len(s1_a_lines),
        "Stage 1 Part A",
    )
    s1_b_raw = run_rust_or_cached(
        aut_exe,
        work_dir / "s1_part_b.tsv",
        "".join(s1_b_lines),
        work_dir / "s1_part_b.json",
        f"21:{CRIBS[21]}",
        len(s1_b_lines),
        "Stage 1 Part B",
    )
    print(
        f"      Stage 1 done in {s1_a_raw['total_elapsed_sec'] + s1_b_raw['total_elapsed_sec']:.2f}s "
        f"(Part A oracle {s1_a_raw['oracle_n29_hetero_periodic']['passed']}/{s1_a_raw['oracle_n29_hetero_periodic']['total']}, "
        f"Part B oracle {s1_b_raw['oracle_m5_n19_hetero_autokey']['passed']}/{s1_b_raw['oracle_m5_n19_hetero_autokey']['total']}).",
        flush=True,
    )

    s1_a_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s1_targets}
    for j in s1_a_raw["jobs"]:
        s1_a_by_tag[j["tag"]].append(j)
    s1_b_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s1_targets}
    for j in s1_b_raw["jobs"]:
        s1_b_by_tag[j["tag"]].append(j)
    s1_ct_map = dict(s1_targets)

    def evaluate_s1_target(tag: str) -> dict[str, Any]:
        ct_str = s1_ct_map[tag]
        best_key: tuple[Any, ...] | None = None
        best_cand: dict[str, Any] | None = None
        matching_settings = 0
        total_wits = 0

        for j in s1_a_by_tag[tag]:
            assert j["status"] != "unresolved_timeout"
            wits = j["witnesses"]
            if not wits:
                continue
            matching_settings += 1
            total_wits += len(wits)
            for wit in wits:
                mpt, fpt = decrypt_hetero_periodic_with_mask_py(
                    ct_str, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                    j["layer"], j["pair_idx"], j["mode"], wit["key"]
                )
                assert mpt[21:34] == CRIBS[21] and fpt[21:34] == CRIBS[21]
                assert (
                    encrypt_hetero_periodic_py(
                        fpt, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                        j["layer"], j["pair_idx"], j["mode"], wit["key"]
                    )
                    == ct_str
                )
                sc73 = score_unknown_73_bigram(mpt, log_pi, log_trans)
                n_det = sum(1 for u in UNKNOWN_INDICES if mpt[u] != "?")
                mean_ll = sc73 / max(n_det, 1) if n_det >= 20 else -999.0
                rk = (round(mean_ll, 9), n_det, -int(j["p"]), 1, -int(j["job_id"]))
                if best_key is None or rk > best_key:
                    best_key = rk
                    best_cand = {
                        "part": "PartA_Periodic",
                        "w1": j["w1"],
                        "w2": j["w2"],
                        "dir": dir_label(bool(j["inv1"]), bool(j["inv2"])),
                        "layer": j["layer"],
                        "pair_idx": j["pair_idx"],
                        "pair": pair_label(j["pair_idx"]),
                        "mode": j["mode"],
                        "p": j["p"],
                        "pi1": wit["pi1"],
                        "pi2": wit["pi2"],
                        "key": wit["key"],
                        "determined_unknown_73": n_det,
                        "unknown_73_mean_bigram_ll": round(mean_ll, 6),
                        "predicted_bc_11": mpt[63:74],
                        "masked_pt_97": mpt,
                        "filled_pt_97": fpt,
                    }

        for j in s1_b_by_tag[tag]:
            assert j["status"] != "unresolved_timeout"
            wits = j["witnesses"]
            if not wits:
                continue
            matching_settings += 1
            total_wits += len(wits)
            for wit in wits:
                mpt, fpt = decrypt_hetero_autokey_with_mask_py(
                    ct_str, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                    j["layer"], j["law_id"], wit["primer"]
                )
                assert mpt[21:34] == CRIBS[21] and fpt[21:34] == CRIBS[21]
                assert (
                    encrypt_hetero_autokey_py(
                        fpt, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                        j["layer"], j["law_id"], wit["primer"]
                    )
                    == ct_str
                )
                sc73 = score_unknown_73_bigram(mpt, log_pi, log_trans)
                n_det = sum(1 for u in UNKNOWN_INDICES if mpt[u] != "?")
                mean_ll = sc73 / max(n_det, 1) if n_det >= 20 else -999.0
                rk = (round(mean_ll, 9), n_det, -int(j["l"]), 0, -int(j["job_id"]))
                if best_key is None or rk > best_key:
                    best_key = rk
                    meta = decode_law_id(j["law_id"])
                    best_cand = {
                        "part": "PartB_HeteroAutokey",
                        "w1": j["w1"],
                        "w2": j["w2"],
                        "dir": dir_label(bool(j["inv1"]), bool(j["inv2"])),
                        "layer": j["layer"],
                        "law_id": j["law_id"],
                        "law_meta": meta,
                        "l": j["l"],
                        "pi1": wit["pi1"],
                        "pi2": wit["pi2"],
                        "primer": wit["primer"],
                        "determined_unknown_73": n_det,
                        "unknown_73_mean_bigram_ll": round(mean_ll, 6),
                        "predicted_bc_11": mpt[63:74],
                        "masked_pt_97": mpt,
                        "filled_pt_97": fpt,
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
        bc_m = sum(1 for a, b in zip(best_cand["predicted_bc_11"], CRIBS[63]) if a != "?" and a == b)
        return {
            "tag": tag,
            "abstained": False,
            "matching_settings": matching_settings,
            "total_witnesses": total_wits,
            "heldout_bc_matches": bc_m,
            "heldout_bc_total": 11,
            "selected_candidate": best_cand,
        }

    s1_k4_eval = evaluate_s1_target("k4")
    s1_pos_evals = []
    for tr in s1_pos_truths:
        ev = evaluate_s1_target(tr["tag"])
        unk_m = 0
        if ev["selected_candidate"] is not None:
            mpt = ev["selected_candidate"]["masked_pt_97"]
            unk_m = sum(1 for u in UNKNOWN_INDICES if mpt[u] != "?" and mpt[u] == tr["pt_true"][u])
        ev["unknown_73_exact_matches"] = unk_m
        ev["ct_syn"] = tr["ct_syn"]
        ev["planted_summary"] = {k: v for k, v in tr.items() if k not in ("pt_true", "ct_syn", "tag")}
        s1_pos_evals.append(ev)
    s1_shuf_evals = [evaluate_s1_target(f"s1_shuf_{s}") for s in range(N_STAGE1_SHUF)]

    print(
        f"      Stage 1 summary -> K4 held-out BC: {s1_k4_eval['heldout_bc_matches']}/11 "
        f"(matching_settings={s1_k4_eval['matching_settings']}), "
        f"Positives >=8/11: {sum(1 for e in s1_pos_evals if e['heldout_bc_matches'] >= 8)}/{N_STAGE1_POS}, "
        f"Shuffles max BC: {max(e['heldout_bc_matches'] for e in s1_shuf_evals)}/11",
        flush=True,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2: Full 25,296-Setting Exact Closure (12 targets x 25,296 = 303,552 jobs)
    # ─────────────────────────────────────────────────────────────────────────
    print(
        "[3/5] Running Stage 2 full 25,296-setting exact scan across 12 targets (= 303,552 jobs)...",
        flush=True,
    )
    s2_a_settings = build_part_a_s2_settings()
    s2_b_settings = build_part_b_s2_settings()
    rng2 = random.Random(SEED_STAGE2)

    s2_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s2_pos_truths: list[dict[str, Any]] = []

    # 3 Part A positives (including 8x10 T1_S_T2!) + 3 Part B hetero-autokey positives (all nonlinear cross-axis!)
    s2_a_pos_specs = [
        (7, 7, 0, 0, "T1_S_T2", 0, 0, 7),
        (7, 9, 1, 0, "S_T1_T2", 1, 1, 9),
        (8, 10, 0, 1, "T1_S_T2", 0, 1, 10),
    ]
    for idx, (w1, w2, inv1, inv2, layer, pair_idx, mode, p) in enumerate(s2_a_pos_specs):
        pi1, pi2 = make_distinct_perm_pair(rng2, w1, w2)
        key = [rng2.randrange(26) for _ in range(p)]
        pt_true = passages[12 + idx]
        ct_syn = encrypt_hetero_periodic_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, pair_idx, mode, key
        )
        tag = f"s2_pos_{idx}"
        s2_targets.append((tag, ct_syn))
        s2_pos_truths.append(
            {
                "tag": tag,
                "part": "PartA_Periodic",
                "w1": w1,
                "w2": w2,
                "dir": dir_label(bool(inv1), bool(inv2)),
                "layer": layer,
                "pair_idx": pair_idx,
                "pair": pair_label(pair_idx),
                "mode": mode,
                "p": p,
                "pi1": pi1,
                "pi2": pi2,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    s2_b_pos_specs = [
        (6, 6, 0, 0, "T1_S_T2", encode_law_id(0, True, 0, 1, 1), 6),     # STD->KRY CT AK=STD (Cyrillic Projector!)
        (7, 8, 0, 1, "S_T1_T2", encode_law_id(0, False, 1, -1, 1), 8),   # STD->KRY PT AK=KRY (cross-axis!)
        (8, 7, 1, 0, "T1_T2_S", encode_law_id(1, True, 1, -1, -1), 10),  # KRY->STD CT AK=KRY (cross-axis, -1,-1!)
    ]
    for off, (w1, w2, inv1, inv2, layer, law_id, l_len) in enumerate(s2_b_pos_specs):
        idx = 3 + off
        pi1, pi2 = make_distinct_perm_pair(rng2, w1, w2)
        primer = [rng2.randrange(26) for _ in range(l_len)]
        pt_true = passages[12 + idx]
        ct_syn = encrypt_hetero_autokey_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, law_id, primer
        )
        tag = f"s2_pos_{idx}"
        meta = decode_law_id(law_id)
        s2_targets.append((tag, ct_syn))
        s2_pos_truths.append(
            {
                "tag": tag,
                "part": "PartB_HeteroAutokey",
                "w1": w1,
                "w2": w2,
                "dir": dir_label(bool(inv1), bool(inv2)),
                "layer": layer,
                "law_id": law_id,
                "law_meta": meta,
                "l": l_len,
                "pi1": pi1,
                "pi2": pi2,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_STAGE2_SHUF):
        sh = list(K4_CIPHERTEXT)
        random.Random(SEED_STAGE2 + 900 + s).shuffle(sh)
        s2_targets.append((f"s2_shuf_{s}", "".join(sh)))

    cribs_24_arg = ",".join(f"{pos}:{word}" for pos, word in sorted(CRIBS.items()))
    s2_a_lines = [
        f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{pair_i}\t{mode}\t{p}\t1\n"
        for tag, ct_s in s2_targets
        for w1, w2, inv1, inv2, layer, pair_i, mode, p in s2_a_settings
    ]
    s2_b_lines = [
        f"{tag}\t{ct_s}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{law_id}\t{l_len}\t1\n"
        for tag, ct_s in s2_targets
        for w1, w2, inv1, inv2, layer, law_id, l_len in s2_b_settings
    ]

    s2_a_raw = run_rust_or_cached(
        per_exe,
        work_dir / "s2_part_a.tsv",
        "".join(s2_a_lines),
        work_dir / "s2_part_a.json",
        cribs_24_arg,
        len(s2_a_lines),
        "Stage 2 Part A (82,368 jobs)",
    )
    s2_b_raw = run_rust_or_cached(
        aut_exe,
        work_dir / "s2_part_b.tsv",
        "".join(s2_b_lines),
        work_dir / "s2_part_b.json",
        cribs_24_arg,
        len(s2_b_lines),
        "Stage 2 Part B (221,184 jobs)",
    )
    print(
        f"      Stage 2 303,552 exact jobs completed in "
        f"{s2_a_raw['total_elapsed_sec'] + s2_b_raw['total_elapsed_sec']:.2f}s!",
        flush=True,
    )

    print("[4/5] Enumerating full witness sets on all SAT settings & running independent 97-char audits...", flush=True)
    assert sum(1 for j in s2_a_raw["jobs"] if j["status"] == "unresolved_timeout") == 0
    assert sum(1 for j in s2_b_raw["jobs"] if j["status"] == "unresolved_timeout") == 0

    s2_ct_map = dict(s2_targets)
    sat_a = [j for j in s2_a_raw["jobs"] if j["status"] == "witness_found"]
    sat_b = [j for j in s2_b_raw["jobs"] if j["status"] == "witness_found"]

    multi_a: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    if sat_a:
        ea_lines = [
            f"{j['tag']}\t{s2_ct_map[j['tag']]}\t{j['w1']}\t{j['w2']}\t{int(j['inv1'])}\t{int(j['inv2'])}\t"
            f"{j['layer']}\t{j['pair_idx']}\t{j['mode']}\t{j['p']}\t64\n"
            for j in sat_a
        ]
        ea_raw = run_rust_or_cached(
            per_exe,
            work_dir / "s2_enum_a.tsv",
            "".join(ea_lines),
            work_dir / "s2_enum_a.json",
            cribs_24_arg,
            len(ea_lines),
            "Stage 2 Part A witness enum",
        )
        for ej in ea_raw["jobs"]:
            kt = (
                ej["tag"], ej["w1"], ej["w2"], bool(ej["inv1"]), bool(ej["inv2"]),
                ej["layer"], ej["pair_idx"], ej["mode"], ej["p"],
            )
            multi_a[kt] = ej["witnesses"]

    multi_b: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    if sat_b:
        eb_lines = [
            f"{j['tag']}\t{s2_ct_map[j['tag']]}\t{j['w1']}\t{j['w2']}\t{int(j['inv1'])}\t{int(j['inv2'])}\t"
            f"{j['layer']}\t{j['law_id']}\t{j['l']}\t64\n"
            for j in sat_b
        ]
        eb_raw = run_rust_or_cached(
            aut_exe,
            work_dir / "s2_enum_b.tsv",
            "".join(eb_lines),
            work_dir / "s2_enum_b.json",
            cribs_24_arg,
            len(eb_lines),
            "Stage 2 Part B witness enum",
        )
        for ej in eb_raw["jobs"]:
            kt = (
                ej["tag"], ej["w1"], ej["w2"], bool(ej["inv1"]), bool(ej["inv2"]),
                ej["layer"], ej["law_id"], ej["l"],
            )
            multi_b[kt] = ej["witnesses"]

    def audit_part_a_hit(tag: str, ct_s: str, j: dict[str, Any]) -> dict[str, Any]:
        kt = (
            tag, j["w1"], j["w2"], bool(j["inv1"]), bool(j["inv2"]),
            j["layer"], j["pair_idx"], j["mode"], j["p"],
        )
        raw_wits = multi_a.get(kt, j["witnesses"])
        wits, capped = expand_under_equal_length_swaps(
            ct_s,
            j["w1"],
            j["w2"],
            raw_wits,
            "key",
            lambda p1, p2: recover_periodic_key_py(
                ct_s, CRIB_CHARS, j["w1"], p1, bool(j["inv1"]), j["w2"], p2, bool(j["inv2"]),
                j["layer"], j["pair_idx"], j["mode"], j["p"],
            ),
            cap=256,
        )
        masked_list: list[str] = []
        first_fpt = ""
        for wi, wit in enumerate(wits):
            mpt, fpt = decrypt_hetero_periodic_with_mask_py(
                ct_s, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                j["layer"], j["pair_idx"], j["mode"], wit["key"],
            )
            assert check_cribs(fpt) == (24, 24)
            assert (
                encrypt_hetero_periodic_py(
                    fpt, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                    j["layer"], j["pair_idx"], j["mode"], wit["key"],
                )
                == ct_s
            )
            masked_list.append(mpt)
            if wi == 0:
                first_fpt = fpt

        forced: dict[int, str] = {}
        for pos0 in UNKNOWN_INDICES:
            chars = {m[pos0] for m in masked_list}
            if len(chars) == 1 and "?" not in chars:
                forced[pos0 + 1] = next(iter(chars))
        return {
            "part": "PartA_Periodic",
            "w1": j["w1"],
            "w2": j["w2"],
            "dir": dir_label(bool(j["inv1"]), bool(j["inv2"])),
            "layer": j["layer"],
            "pair_idx": j["pair_idx"],
            "pair": pair_label(j["pair_idx"]),
            "mode": j["mode"],
            "p": j["p"],
            "enumerated_witness_count": len(wits),
            "witness_cap_reached": len(raw_wits) >= 64 or capped,
            "first_witness": wits[0],
            "first_plaintext_97": first_fpt,
            "forced_unknown_count": len(forced),
            "forced_unknown_1idx": forced,
        }

    def audit_part_b_hit(tag: str, ct_s: str, j: dict[str, Any]) -> dict[str, Any]:
        kt = (
            tag, j["w1"], j["w2"], bool(j["inv1"]), bool(j["inv2"]),
            j["layer"], j["law_id"], j["l"],
        )
        raw_wits = multi_b.get(kt, j["witnesses"])
        wits, capped = expand_under_equal_length_swaps(
            ct_s,
            j["w1"],
            j["w2"],
            raw_wits,
            "primer",
            lambda p1, p2: recover_hetero_primer_py(
                ct_s, CRIB_CHARS, j["w1"], p1, bool(j["inv1"]), j["w2"], p2, bool(j["inv2"]),
                j["layer"], j["law_id"], j["l"],
            ),
            cap=256,
        )
        masked_list: list[str] = []
        first_fpt = ""
        for wi, wit in enumerate(wits):
            mpt, fpt = decrypt_hetero_autokey_with_mask_py(
                ct_s, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                j["layer"], j["law_id"], wit["primer"],
            )
            assert check_cribs(fpt) == (24, 24)
            assert (
                encrypt_hetero_autokey_py(
                    fpt, j["w1"], wit["pi1"], bool(j["inv1"]), j["w2"], wit["pi2"], bool(j["inv2"]),
                    j["layer"], j["law_id"], wit["primer"],
                )
                == ct_s
            )
            masked_list.append(mpt)
            if wi == 0:
                first_fpt = fpt

        forced: dict[int, str] = {}
        for pos0 in UNKNOWN_INDICES:
            chars = {m[pos0] for m in masked_list}
            if len(chars) == 1 and "?" not in chars:
                forced[pos0 + 1] = next(iter(chars))
        return {
            "part": "PartB_HeteroAutokey",
            "w1": j["w1"],
            "w2": j["w2"],
            "dir": dir_label(bool(j["inv1"]), bool(j["inv2"])),
            "layer": j["layer"],
            "law_id": j["law_id"],
            "law_meta": decode_law_id(j["law_id"]),
            "l": j["l"],
            "enumerated_witness_count": len(wits),
            "witness_cap_reached": len(raw_wits) >= 64 or capped,
            "first_witness": wits[0],
            "first_plaintext_97": first_fpt,
            "forced_unknown_count": len(forced),
            "forced_unknown_1idx": forced,
        }

    s2_a_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s2_targets}
    for j in s2_a_raw["jobs"]:
        s2_a_by_tag[j["tag"]].append(j)
    s2_b_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s2_targets}
    for j in s2_b_raw["jobs"]:
        s2_b_by_tag[j["tag"]].append(j)

    k4_a_jobs = s2_a_by_tag["k4"]
    k4_b_jobs = s2_b_by_tag["k4"]
    k4_hits = [
        *(audit_part_a_hit("k4", K4_CIPHERTEXT, j) for j in k4_a_jobs if j["status"] == "witness_found"),
        *(audit_part_b_hit("k4", K4_CIPHERTEXT, j) for j in k4_b_jobs if j["status"] == "witness_found"),
    ]

    part_a_breakdown = []
    for w1, w2 in PART_A_S2_WIDTHS:
        sub = [j for j in k4_a_jobs if j["w1"] == w1 and j["w2"] == w2]
        part_a_breakdown.append(
            {
                "w1": w1,
                "w2": w2,
                "perm_space": math.factorial(w1) * math.factorial(w2),
                "settings": len(sub),
                "full_schedules": len(sub) * 4,
                "exact_zero": sum(1 for j in sub if j["status"] == "exact_zero"),
                "witness_found": sum(1 for j in sub if j["status"] == "witness_found"),
                "unresolved_timeout": sum(1 for j in sub if j["status"] == "unresolved_timeout"),
                "total_nodes": sum(j["nodes"] for j in sub),
                "sum_thread_ms": sum(j["elapsed_ms"] for j in sub),
            }
        )

    part_b_breakdown = []
    for w1, w2 in PART_B_S2_WIDTHS:
        sub = [j for j in k4_b_jobs if j["w1"] == w1 and j["w2"] == w2]
        part_b_breakdown.append(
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

    s2_pos_audits = []
    for tr in s2_pos_truths:
        ajobs = s2_a_by_tag[tr["tag"]]
        bjobs = s2_b_by_tag[tr["tag"]]
        hits = [
            *(audit_part_a_hit(tr["tag"], tr["ct_syn"], j) for j in ajobs if j["status"] == "witness_found"),
            *(audit_part_b_hit(tr["tag"], tr["ct_syn"], j) for j in bjobs if j["status"] == "witness_found"),
        ]
        true_hit = None
        other_hits = []
        for h in hits:
            if h["part"] == tr["part"] == "PartA_Periodic":
                if (
                    h["w1"] == tr["w1"]
                    and h["w2"] == tr["w2"]
                    and h["dir"] == tr["dir"]
                    and h["layer"] == tr["layer"]
                    and h["pair_idx"] == tr["pair_idx"]
                    and h["mode"] == tr["mode"]
                    and h["p"] == tr["p"]
                ):
                    true_hit = h
                else:
                    other_hits.append(h)
            elif h["part"] == tr["part"] == "PartB_HeteroAutokey":
                if (
                    h["w1"] == tr["w1"]
                    and h["w2"] == tr["w2"]
                    and h["dir"] == tr["dir"]
                    and h["layer"] == tr["layer"]
                    and h["law_id"] == tr["law_id"]
                    and h["l"] == tr["l"]
                ):
                    true_hit = h
                else:
                    other_hits.append(h)
            else:
                other_hits.append(h)

        assert true_hit is not None, f"Failed to recover blinded positive {tr['tag']} across 25,296 settings!"
        fmap = true_hit["forced_unknown_1idx"]
        f_ok = sum(1 for pos1, ch in fmap.items() if tr["pt_true"][pos1 - 1] == ch)
        f_bad = len(fmap) - f_ok
        assert f_bad == 0, f"Forced unknown letter disagreed with truth in {tr['tag']}"
        unk_first = sum(1 for u in UNKNOWN_INDICES if true_hit["first_plaintext_97"][u] == tr["pt_true"][u])

        s2_pos_audits.append(
            {
                "tag": tr["tag"],
                "planted": {k: v for k, v in tr.items() if k not in ("tag", "pt_true", "ct_syn")},
                "settings_scanned": len(ajobs) + len(bjobs),
                "unresolved_timeout": 0,
                "total_hit_settings": len(hits),
                "spurious_other_settings": len(other_hits),
                "true_setting_recovered": True,
                "true_setting_witness_count": true_hit["enumerated_witness_count"],
                "forced_unknown_letters_count": len(fmap),
                "forced_unknown_correct": f_ok,
                "forced_unknown_wrong": f_bad,
                "first_witness_unknown_73_matches": unk_first,
                "ct_syn": tr["ct_syn"],
                "recovered_first_witness": true_hit["first_witness"],
                "recovered_first_plaintext_97": true_hit["first_plaintext_97"],
                "total_nodes": sum(j["nodes"] for j in ajobs) + sum(j["nodes"] for j in bjobs),
            }
        )

    s2_shuf_audits = []
    for s in range(N_STAGE2_SHUF):
        tag = f"s2_shuf_{s}"
        ajobs = s2_a_by_tag[tag]
        bjobs = s2_b_by_tag[tag]
        hits = [
            *(audit_part_a_hit(tag, s2_ct_map[tag], j) for j in ajobs if j["status"] == "witness_found"),
            *(audit_part_b_hit(tag, s2_ct_map[tag], j) for j in bjobs if j["status"] == "witness_found"),
        ]
        s2_shuf_audits.append(
            {
                "tag": tag,
                "settings_scanned": len(ajobs) + len(bjobs),
                "exact_zero": sum(1 for j in ajobs if j["status"] == "exact_zero")
                + sum(1 for j in bjobs if j["status"] == "exact_zero"),
                "witness_found": len(hits),
                "unresolved_timeout": 0,
                "total_nodes": sum(j["nodes"] for j in ajobs) + sum(j["nodes"] for j in bjobs),
                "hits": hits,
            }
        )

    rust_tot = (
        s1_a_raw["total_elapsed_sec"]
        + s1_b_raw["total_elapsed_sec"]
        + s2_a_raw["total_elapsed_sec"]
        + s2_b_raw["total_elapsed_sec"]
    )
    print("[5/5] Writing results.json ...", flush=True)
    payload = {
        "experiment_id": "H282",
        "title": (
            "彫刻右タブロー異種表引き（外枠 STD × 本体 KRYPTOS：Quagmire I / II 周期換字 p=2..12 "
            "＆ 非線形クロス軸を含む異種 PT/CT-Autokey L=1..12）× 二重不完全列転置（中間層 T1_S_T2・全4方向・全順列対）厳密検証"
        ),
        "newly_confirmed_k4_chars": 0 if not k4_hits else max(h["forced_unknown_count"] for h in k4_hits),
        "oracles": {
            "part_a_n29_hetero_periodic": s2_a_raw["oracle_n29_hetero_periodic"],
            "part_b_m5_n19_hetero_autokey": s2_b_raw["oracle_m5_n19_hetero_autokey"],
            "combined_oracle_passed": s2_a_raw["oracle_n29_hetero_periodic"]["passed"]
            + s2_b_raw["oracle_m5_n19_hetero_autokey"]["passed"],
            "combined_oracle_total": s2_a_raw["oracle_n29_hetero_periodic"]["total"]
            + s2_b_raw["oracle_m5_n19_hetero_autokey"]["total"],
        },
        "compute": {
            "threads": THREADS,
            "stage1_jobs": len(s1_a_lines) + len(s1_b_lines),
            "stage1_elapsed_sec": round(s1_a_raw["total_elapsed_sec"] + s1_b_raw["total_elapsed_sec"], 3),
            "stage2_part_a_jobs": len(s2_a_lines),
            "stage2_part_a_elapsed_sec": round(s2_a_raw["total_elapsed_sec"], 3),
            "stage2_part_b_jobs": len(s2_b_lines),
            "stage2_part_b_elapsed_sec": round(s2_b_raw["total_elapsed_sec"], 3),
            "stage2_total_jobs": len(s2_a_lines) + len(s2_b_lines),
            "total_wall_sec": round(max(time.time() - t_all, rust_tot), 3),
        },
        "stage1_split_crib_holdout": {
            "train_crib": "22..34 EASTNORTHEAST (13 chars)",
            "heldout_test_crib": "64..74 BERLINCLOCK (11 chars, untouched in search, scoring & tie-break)",
            "settings_per_target": len(s1_a_settings) + len(s1_b_settings),
            "part_a_settings": len(s1_a_settings),
            "part_b_settings": len(s1_b_settings),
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
            "settings_per_target": len(s2_a_settings) + len(s2_b_settings),
            "part_a_non_redundant_settings": len(s2_a_settings),
            "part_a_full_schedules": len(s2_a_settings) * 4,
            "part_b_settings": len(s2_b_settings),
            "real_k4_summary": {
                "settings_tested": len(k4_a_jobs) + len(k4_b_jobs),
                "part_a_exact_zero": sum(1 for j in k4_a_jobs if j["status"] == "exact_zero"),
                "part_b_exact_zero": sum(1 for j in k4_b_jobs if j["status"] == "exact_zero"),
                "total_exact_zero": sum(1 for j in k4_a_jobs if j["status"] == "exact_zero")
                + sum(1 for j in k4_b_jobs if j["status"] == "exact_zero"),
                "witness_found": len(k4_hits),
                "unresolved_timeout": 0,
                "part_a_nodes": sum(j["nodes"] for j in k4_a_jobs),
                "part_b_nodes": sum(j["nodes"] for j in k4_b_jobs),
                "total_nodes": sum(j["nodes"] for j in k4_a_jobs) + sum(j["nodes"] for j in k4_b_jobs),
            },
            "real_k4_part_a_breakdown": part_a_breakdown,
            "real_k4_part_b_breakdown": part_b_breakdown,
            "real_k4_hits": k4_hits,
            "blinded_positive_controls_summary": {
                "count": N_STAGE2_POS,
                "settings_scanned_per_positive": len(s2_a_settings) + len(s2_b_settings),
                "recovered": sum(1 for a in s2_pos_audits if a["true_setting_recovered"]),
                "total_forced_unknown_wrong": sum(a["forced_unknown_wrong"] for a in s2_pos_audits),
                "total_spurious_other_settings": sum(a["spurious_other_settings"] for a in s2_pos_audits),
            },
            "blinded_positive_controls": s2_pos_audits,
            "negative_shuffle_controls_summary": {
                "count": N_STAGE2_SHUF,
                "settings_scanned_per_shuffle": len(s2_a_settings) + len(s2_b_settings),
                "total_jobs": N_STAGE2_SHUF * (len(s2_a_settings) + len(s2_b_settings)),
                "shuffles_with_any_hit": sum(1 for a in s2_shuf_audits if a["witness_found"] > 0),
                "total_hit_settings": sum(a["witness_found"] for a in s2_shuf_audits),
                "unresolved_timeout": 0,
            },
            "negative_shuffle_controls": s2_shuf_audits,
        },
    }

    (HERE / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"H282 Done! K4 Stage 2 exact_zero={payload['stage2_full_24crib_exact']['real_k4_summary']['total_exact_zero']}/25296, "
        f"hits={len(k4_hits)}, unresolved=0, wall={payload['compute']['total_wall_sec']}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
