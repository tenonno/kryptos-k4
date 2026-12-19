"""Exact Keyword-Mixed Quagmire III x Transposition Verification Driver & Independent Verifier.

Part A: All 132,989 dictionary keyword-mixed alphabets x 20,860 transposition bank x p=2..12
        (122,062,623,760 settings, each covering all 26^p periodic keys).
Part B: All 79 sculpture/documented keyword-mixed alphabets x wide single columnar w=8..14
        all w! column orders x p=2..12 (~6.53 x 10^14 configurations).

Reads all K4 inputs directly from `k4/data.py` and independently re-encrypts every witness.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
SOLVER_DIR = OUT_DIR / "solver_rs"
TRANS_BANK_TSV = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"
CORPUS_PATH = ROOT / "experiments" / "running_key_followup" / "clue_blind" / "corpus_cache" / "pg103.txt"
BIGRAM_MODEL_PATH = ROOT / "experiments" / "running_key_followup" / "identification" / "lm_bigram.npz"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "hill3_keyword_prediction"))

from k4.ciphers import make_keyed_alphabet  # noqa: E402
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs  # noqa: E402
import run_hill3_keyword_prediction as shared_h3  # noqa: E402

THREADS = 4
W_MIN = 8
W_MAX = 14
NODE_CAP = 500_000_000
B_SHUFFLES = 5
SHUFFLE_SEED = 2026120797
PLANTED_SEED = 2026120798
EXPECTED_CATALOG_SHA16 = "26e9577c5ebbe23f"
NONE_KEY = 255


def load_transposition_bank() -> tuple[list[str], list[tuple[int, ...]], np.ndarray]:
    """Load 20,860 deduplicated 97-char transpositions (T(text)[j] = text[perm[j]]) and compute inv_perms."""
    names: list[str] = []
    perms: list[tuple[int, ...]] = []
    raw_lines = TRANS_BANK_TSV.read_text(encoding="utf-8").splitlines()
    inv_arr = np.empty((len(raw_lines), 97), dtype=np.uint8)

    for idx, line in enumerate(raw_lines):
        name, p_str = line.split("\t")
        perm = tuple(int(x) for x in p_str.split(","))
        assert len(perm) == 97 and sorted(perm) == list(range(97)), f"Invalid perm at {idx}"
        names.append(name)
        perms.append(perm)
        for j, src in enumerate(perm):
            inv_arr[idx, src] = j

    assert len(names) == 20860
    return names, perms, inv_arr


def py_columnar_perm(n: int, w: int, col_order: list[int], inv: bool) -> tuple[int, ...]:
    """Independent Python implementation of single ragged columnar perm: T(text)[j] = text[perm[j]]."""
    full, rem = divmod(n, w)
    # fwd: write row-major, read columns in col_order -> out[j] comes from grid[g] => perm_fwd[j] = g
    perm_fwd: list[int] = []
    for c in col_order:
        clen = full + 1 if c < rem else full
        for r in range(clen):
            perm_fwd.append(r * w + c)
    assert len(perm_fwd) == n
    if not inv:
        return tuple(perm_fwd)
    # inv is inverse permutation of fwd: out[g] = in[j] => perm_inv[g] = j
    perm_inv = [0] * n
    for j, g in enumerate(perm_fwd):
        perm_inv[g] = j
    return tuple(perm_inv)


def py_encrypt_q3_trans(
    pt: str,
    alphabet: str,
    key_indices: list[int],
    perm: tuple[int, ...],
    beau: bool,
    trans_sub: bool,
) -> str:
    """Independent pure-Python forward encryption for Quagmire III x Transposition."""
    n = len(pt)
    p = len(key_indices)
    imap = {ch: i for i, ch in enumerate(alphabet)}

    def sub_char(ch: str, kv: int) -> str:
        pi = imap[ch]
        ci = (kv - pi) % 26 if beau else (pi + kv) % 26
        return alphabet[ci]

    if not trans_sub:
        # Sub -> Trans: M[i] = Sub(P[i], K[i % p]), then C[j] = M[perm[j]]
        mid = [sub_char(pt[i], key_indices[i % p]) for i in range(n)]
        return "".join(mid[perm[j]] for j in range(n))
    else:
        # Trans -> Sub: M[j] = P[perm[j]], then C[j] = Sub(M[j], K[j % p])
        mid = [pt[perm[j]] for j in range(n)]
        return "".join(sub_char(mid[j], key_indices[j % p]) for j in range(n))


def py_decrypt_q3_trans_with_mask(
    ct: str,
    alphabet: str,
    key_raw: list[int],
    perm: tuple[int, ...],
    beau: bool,
    trans_sub: bool,
) -> tuple[str, str, list[int]]:
    """Decrypt returning (masked_pt_with_question_for_uncovered, completed_pt_97, completed_key).

    Independently forward-re-encrypts `completed_pt_97` and asserts 97/97 exact match to `ct`.
    """
    n = len(ct)
    p = len(key_raw)
    imap = {ch: i for i, ch in enumerate(alphabet)}
    completed_key = [0 if kv == NONE_KEY else kv for kv in key_raw]

    inv_perm = [0] * n
    for j, src in enumerate(perm):
        inv_perm[src] = j

    masked_chars = []
    comp_chars = []
    for i in range(n):
        j = inv_perm[i]
        r = (j % p) if trans_sub else (i % p)
        ci = imap[ct[j]]
        kv_comp = completed_key[r]
        pi_comp = (kv_comp - ci) % 26 if beau else (ci - kv_comp) % 26
        ch_comp = alphabet[pi_comp]
        comp_chars.append(ch_comp)
        if key_raw[r] == NONE_KEY:
            masked_chars.append("?")
        else:
            masked_chars.append(ch_comp)

    masked_pt = "".join(masked_chars)
    comp_pt = "".join(comp_chars)

    # Independent 97/97 forward re-encryption check!
    re_ct = py_encrypt_q3_trans(comp_pt, alphabet, completed_key, perm, beau, trans_sub)
    assert re_ct == ct, "97/97 independent forward re-encryption mismatch!"
    return masked_pt, comp_pt, completed_key


def score_unknown_bigrams_masked(masked_pt: str, log_t: np.ndarray) -> tuple[int, float | None]:
    """Count forced unknown (non-crib) characters and compute mean bigram log-likelihood over contiguous forced unknown pairs."""
    unk_positions = [i for i in range(len(masked_pt)) if i not in CRIB_CHARS and masked_pt[i] != "?"]
    n_forced = len(unk_positions)
    unk_set = set(unk_positions)
    ll = 0.0
    n_bg = 0
    for i in unk_positions:
        if (i + 1) in unk_set:
            ia = ord(masked_pt[i]) - 65
            ib = ord(masked_pt[i + 1]) - 65
            ll += float(log_t[ia, ib])
            n_bg += 1
    return n_forced, (round(ll / n_bg, 6) if n_bg > 0 else None)


def main() -> None:
    t0 = time.perf_counter()
    assert len(K4_CIPHERTEXT) == 97 and len(CRIB_CHARS) == 24
    ene_word = CRIBS[21]
    bc_word = CRIBS[63]
    ene_items = [(21 + i, ch) for i, ch in enumerate(ene_word)]
    bc_items = [(63 + i, ch) for i, ch in enumerate(bc_word)]
    log_t = np.load(BIGRAM_MODEL_PATH)["log_T"]

    print("=== [1/5] Loading 132,989 Catalog, 79 Sculpture Alphabets & 20,860 Transposition Bank ===", flush=True)
    alphabets, rep_words, inv_maps = shared_h3.build_deduped_alphabets()
    m_cat = len(alphabets)
    alpha_sha = hashlib.sha256("\n".join(alphabets).encode("ascii")).hexdigest()[:16]
    assert m_cat == 132989 and alpha_sha == EXPECTED_CATALOG_SHA16

    a2i = {a: i for i, a in enumerate(alphabets)}
    std_idx = a2i[STD_ALPHABET]
    kry_idx = a2i[KRYPTOS_ALPHABET]
    sculpt_ids = sorted({a2i[make_keyed_alphabet(w)] for w in shared_h3.SCULPTURE_WORDS})
    assert len(sculpt_ids) == 79 and std_idx in sculpt_ids and kry_idx in sculpt_ids
    sculpt_excl_std_kry = [i for i in sculpt_ids if i not in (std_idx, kry_idx)]
    sculpt_set = set(sculpt_ids)
    non_sculpt_ids = [i for i in range(m_cat) if i not in sculpt_set]

    trans_names, trans_perms, inv_perms_arr = load_transposition_bank()
    print(
        f"  Catalog M={m_cat:,d} (sha256={alpha_sha}), Sculpture={len(sculpt_ids)} "
        f"(new wide-col={len(sculpt_excl_std_kry)}), TransBank={len(trans_names):,d}",
        flush=True,
    )

    print("\n=== [2/5] Building 8 Blind Planted English Positives (4 Part A + 4 Part B) & 5 Shuffles ===", flush=True)
    rng_p = random.Random(PLANTED_SEED)
    prose = re.sub(r"[^A-Z]", "", CORPUS_PATH.read_text(encoding="utf-8", errors="ignore").upper())

    def make_pt(idx: int) -> str:
        off = 70000 + idx * 850
        arr = list(prose[off : off + 97])
        for pos, ch in CRIB_CHARS.items():
            arr[pos] = ch
        return "".join(arr)

    # Part A planted: 2 short-period holdout (p=3, 4) + 2 medium-period (p=8, 10)
    planted_a_specs = [
        (3, False, False),  # p=3, Vig, Sub->Trans
        (4, True, True),    # p=4, Beau, Trans->Sub
        (8, True, False),   # p=8, Beau, Sub->Trans
        (10, False, True),  # p=10, Vig, Trans->Sub
    ]
    planted_a = []
    for idx, (p, beau, trans_sub) in enumerate(planted_a_specs):
        ai = rng_p.choice(non_sculpt_ids)
        ti = rng_p.randrange(len(trans_names))
        key = [rng_p.randrange(26) for _ in range(p)]
        pt_true = make_pt(idx)
        ct_syn = py_encrypt_q3_trans(pt_true, alphabets[ai], key, trans_perms[ti], beau, trans_sub)
        planted_a.append({
            "label": f"planted_a{idx + 1}",
            "mode": "A",
            "alpha_idx": ai,
            "rep_word": rep_words[ai],
            "trans_idx": ti,
            "trans_name": trans_names[ti],
            "p": p,
            "beau": beau,
            "trans_sub": trans_sub,
            "key": key,
            "pt_true": pt_true,
            "ct_syn": ct_syn,
        })

    # Part B planted: 2 short-period holdout (w=11 p=3, w=13 p=4) + 2 medium-period (w=10 p=8, w=12 p=10)
    planted_b_specs = [
        (11, 3, False, False, False),  # w=11, p=3, Vig, Sub->Trans, fwd
        (13, 4, True, True, True),     # w=13, p=4, Beau, Trans->Sub, inv
        (10, 8, True, False, True),    # w=10, p=8, Beau, Sub->Trans, inv
        (12, 10, False, True, False),  # w=12, p=10, Vig, Trans->Sub, fwd
    ]
    planted_b = []
    for idx, (w, p, beau, trans_sub, inv) in enumerate(planted_b_specs):
        ai = rng_p.choice(sculpt_excl_std_kry)
        col_ord = list(range(w))
        rng_p.shuffle(col_ord)
        key = [rng_p.randrange(26) for _ in range(p)]
        pt_true = make_pt(10 + idx)
        perm = py_columnar_perm(97, w, col_ord, inv)
        ct_syn = py_encrypt_q3_trans(pt_true, alphabets[ai], key, perm, beau, trans_sub)
        planted_b.append({
            "label": f"planted_b{idx + 1}",
            "mode": "B",
            "alpha_idx": ai,
            "rep_word": rep_words[ai],
            "w": w,
            "col_order": col_ord,
            "p": p,
            "beau": beau,
            "trans_sub": trans_sub,
            "inv": inv,
            "key": key,
            "pt_true": pt_true,
            "ct_syn": ct_syn,
        })

    rng_s = np.random.default_rng(SHUFFLE_SEED)
    k4_arr = np.array(list(K4_CIPHERTEXT))
    shuffles = ["".join(rng_s.permutation(k4_arr)) for _ in range(B_SHUFFLES)]

    print("\n=== [3/5] Compiling & Running 4-Thread Rust Exact Quagmire III x Transposition Solver ===", flush=True)
    subprocess.run(["cargo", "build", "--release"], cwd=str(SOLVER_DIR), check=True)
    exe_path = SOLVER_DIR / "target" / "release" / (
        "q3_keyed_trans_solver.exe" if os.name == "nt" else "q3_keyed_trans_solver"
    )

    cat_tmp = OUT_DIR / "q3_catalog.tmp"
    perms_tmp = OUT_DIR / "q3_inv_perms.tmp"
    tasks_tmp = OUT_DIR / "q3_tasks.tmp"
    out_tmp = OUT_DIR / "q3_out.tmp"

    try:
        alpha_chars_arr = np.empty((m_cat, 26), dtype=np.uint8)
        for i, a in enumerate(alphabets):
            alpha_chars_arr[i] = [ord(ch) - 65 for ch in a]
        cat_packed = np.hstack([inv_maps, alpha_chars_arr])
        assert cat_packed.shape == (m_cat, 52)
        cat_tmp.write_bytes(cat_packed.tobytes())
        perms_tmp.write_bytes(inv_perms_arr.tobytes())

        ene_str = ",".join(f"{pos}:{ord(ch) - 65}" for pos, ch in ene_items)
        bc_str = ",".join(f"{pos}:{ord(ch) - 65}" for pos, ch in bc_items)
        lines = [
            f"THREADS {THREADS}",
            f"WRANGE {W_MIN} {W_MAX}",
            f"CAP {NODE_CAP}",
            f"ENE_CRIBS {ene_str}",
            f"BC_CRIBS {bc_str}",
            f"SCULPT_IDS {','.join(map(str, sculpt_ids))}",
        ]
        for pa in planted_a:
            lines.append(f"TASK A {pa['label']} {pa['ct_syn']}")
        for pb in planted_b:
            lines.append(f"TASK B {pb['label']} {pb['ct_syn']}")
        lines.append(f"TASK AB real_k4 {K4_CIPHERTEXT}")
        for si, s_ct in enumerate(shuffles):
            lines.append(f"TASK AB shuffle_{si + 1} {s_ct}")
        tasks_tmp.write_text("\n".join(lines) + "\n", encoding="ascii")

        subprocess.run(
            [str(exe_path), str(cat_tmp), str(perms_tmp), str(tasks_tmp), str(out_tmp)],
            cwd=str(OUT_DIR),
            check=True,
        )
        rust_res = json.loads(out_tmp.read_text(encoding="utf-8"))
    finally:
        for p in (cat_tmp, perms_tmp, tasks_tmp, out_tmp):
            if p.exists():
                p.unlink()

    print("\n=== [4/5] Verifying Oracles, Planted Recovery & Independent 97/97 Re-Encryption ===", flush=True)
    assert rust_res["oracles"]["part_a_oracle"]["passed"]
    assert rust_res["oracles"]["part_b_oracle_w5"]["passed"]

    task_map = {t["label"]: t for t in rust_res["tasks"]}

    # Verify Part A planted positives
    planted_a_out = []
    for pa in planted_a:
        ra = task_map[pa["label"]]["part_a"]
        found_full24 = False
        hidden_exact = False
        for w in ra["full24_witnesses"]:
            masked_pt, comp_pt, _ = py_decrypt_q3_trans_with_mask(
                pa["ct_syn"],
                alphabets[w["alpha_idx"]],
                w["key"],
                trans_perms[w["trans_idx"]],
                w["beau"],
                w["trans_sub"],
            )
            assert check_cribs(comp_pt) == (24, 24)
            if (
                w["alpha_idx"] == pa["alpha_idx"]
                and w["trans_idx"] == pa["trans_idx"]
                and w["p"] == pa["p"]
                and w["beau"] == pa["beau"]
                and w["trans_sub"] == pa["trans_sub"]
            ):
                found_full24 = True
                forced_ok = all(
                    masked_pt[i] == pa["pt_true"][i]
                    for i in range(97)
                    if i not in CRIB_CHARS and masked_pt[i] != "?"
                )
                if forced_ok:
                    hidden_exact = True
        assert found_full24 and hidden_exact, f"Part A planted failed: {pa['label']}"
        if pa["p"] <= 4:
            inv_true = [0] * 97
            for j, src in enumerate(trans_perms[pa["trans_idx"]]):
                inv_true[src] = j
            cov_res = {
                (inv_true[pos] % pa["p"]) if pa["trans_sub"] else (pos % pa["p"])
                for pos, _ in ene_items
            }
            expected_forced_bc = sum(
                1
                for pos, _ in bc_items
                if ((inv_true[pos] % pa["p"]) if pa["trans_sub"] else (pos % pa["p"])) in cov_res
            )
            assert ra["holdout_ene_survivors"] >= 1 and ra["holdout_max_bc_matches"] >= expected_forced_bc, (
                f"Part A holdout failed on {pa['label']}: max_bc={ra['holdout_max_bc_matches']}, expected>={expected_forced_bc}"
            )
        planted_a_out.append({
            "label": pa["label"],
            "rep_word": pa["rep_word"],
            "trans_name": pa["trans_name"],
            "p": pa["p"],
            "beau": pa["beau"],
            "trans_sub": pa["trans_sub"],
            "elapsed_sec": ra["elapsed_sec"],
            "holdout_ene_survivors": ra["holdout_ene_survivors"],
            "holdout_bc11_exact": ra["holdout_bc11_exact"],
            "full24_total_survivors": ra["full24_total_survivors"],
            "recovered_exact": True,
        })

    # Verify Part B planted positives
    planted_b_out = []
    for pb in planted_b:
        rb = task_map[pb["label"]]["part_b"]
        assert rb["capped_jobs"] == 0, f"Capped jobs > 0 on {pb['label']}"
        found_full24 = False
        hidden_exact = False
        for w in rb["full24_witnesses"]:
            perm = py_columnar_perm(97, w["w"], w["col_order"], w["inv"])
            masked_pt, comp_pt, _ = py_decrypt_q3_trans_with_mask(
                pb["ct_syn"],
                alphabets[w["alpha_idx"]],
                w["key"],
                perm,
                w["beau"],
                w["trans_sub"],
            )
            assert check_cribs(comp_pt) == (24, 24)
            if (
                w["alpha_idx"] == pb["alpha_idx"]
                and w["w"] == pb["w"]
                and w["p"] == pb["p"]
                and w["beau"] == pb["beau"]
                and w["trans_sub"] == pb["trans_sub"]
                and w["inv"] == pb["inv"]
                and [ (0 if x == NONE_KEY else x) for x in w["key"] ] == [
                    (pb["key"][r] if any(((py_columnar_perm(97, pb["w"], pb["col_order"], pb["inv"]).index(pos) % pb["p"]) if pb["trans_sub"] else (pos % pb["p"])) == r for pos in CRIB_CHARS) else 0)
                    for r in range(pb["p"])
                ]
            ):
                found_full24 = True
                # In `fwd`, all columns are active so col_order is unique; in `inv`, active ranks
                # (any rank whose plaintext slice touches a crib) are fixed while crib-free ranks have `mult` permutations.
                if not pb["inv"]:
                    forced_ok = (w["col_order"] == pb["col_order"]) and all(
                        masked_pt[i] == pb["pt_true"][i]
                        for i in range(97)
                        if i not in CRIB_CHARS and masked_pt[i] != "?"
                    )
                else:
                    # Check all positions inside crib-bearing column slices are exact!
                    full_len, rem_len = divmod(97, pb["w"])
                    st = 0
                    active_ipts = set()
                    for c in w["col_order"]:
                        clen = full_len + 1 if c < rem_len else full_len
                        if any((st + r) in CRIB_CHARS for r in range(clen)):
                            active_ipts.update(range(st, st + clen))
                        st += clen
                    forced_ok = len(active_ipts) >= 24 and all(
                        masked_pt[i] == pb["pt_true"][i]
                        for i in active_ipts
                        if i not in CRIB_CHARS and masked_pt[i] != "?"
                    )
                if forced_ok:
                    hidden_exact = True
        assert found_full24 and hidden_exact, f"Part B planted failed: {pb['label']}"
        if pb["p"] <= 4:
            assert rb["holdout_bc11_exact"] >= 1 and rb["holdout_max_bc_matches"] == 11, (
                f"Part B holdout failed on {pb['label']}"
            )
        planted_b_out.append({
            "label": pb["label"],
            "rep_word": pb["rep_word"],
            "w": pb["w"],
            "p": pb["p"],
            "beau": pb["beau"],
            "trans_sub": pb["trans_sub"],
            "inv": pb["inv"],
            "elapsed_sec": rb["elapsed_sec"],
            "holdout_ene_survivors": rb["holdout_ene_survivors"],
            "holdout_bc11_exact": rb["holdout_bc11_exact"],
            "full24_total_survivors": rb["full24_total_survivors"],
            "capped_jobs": rb["capped_jobs"],
            "recovered_exact": True,
        })

    def verify_ab_task(ct_str: str, t_obj: dict[str, Any], check_k4_cribs: bool) -> dict[str, Any]:
        ra = t_obj["part_a"]
        rb = t_obj["part_b"]
        assert rb["capped_jobs"] == 0, f"Part B had capped jobs: {rb['capped_jobs']}"

        ver_a = []
        for w in ra["full24_witnesses"]:
            masked_pt, comp_pt, comp_key = py_decrypt_q3_trans_with_mask(
                ct_str,
                alphabets[w["alpha_idx"]],
                w["key"],
                trans_perms[w["trans_idx"]],
                w["beau"],
                w["trans_sub"],
            )
            if check_k4_cribs:
                assert check_cribs(comp_pt) == (24, 24)
            nf, bg = score_unknown_bigrams_masked(masked_pt, log_t)
            ver_a.append({
                "rep_word": rep_words[w["alpha_idx"]],
                "alphabet": alphabets[w["alpha_idx"]],
                "trans_name": trans_names[w["trans_idx"]],
                "p": w["p"],
                "mode": "Beau" if w["beau"] else "Vig",
                "order": "Trans->Sub" if w["trans_sub"] else "Sub->Trans",
                "key_raw": w["key"],
                "key_completed": comp_key,
                "forced_unknown_count": nf,
                "unknown_bigram_mean_ll": bg,
                "masked_plaintext": masked_pt,
                "completed_plaintext": comp_pt,
            })

        ver_b = []
        for w in rb["full24_witnesses"]:
            perm = py_columnar_perm(97, w["w"], w["col_order"], w["inv"])
            masked_pt, comp_pt, comp_key = py_decrypt_q3_trans_with_mask(
                ct_str,
                alphabets[w["alpha_idx"]],
                w["key"],
                perm,
                w["beau"],
                w["trans_sub"],
            )
            if check_k4_cribs:
                assert check_cribs(comp_pt) == (24, 24)
            nf, bg = score_unknown_bigrams_masked(masked_pt, log_t)
            ver_b.append({
                "rep_word": rep_words[w["alpha_idx"]],
                "alphabet": alphabets[w["alpha_idx"]],
                "w": w["w"],
                "col_order": w["col_order"],
                "dir": "inv" if w["inv"] else "fwd",
                "p": w["p"],
                "mode": "Beau" if w["beau"] else "Vig",
                "order": "Trans->Sub" if w["trans_sub"] else "Sub->Trans",
                "multiplicity": w["mult"],
                "key_raw": w["key"],
                "key_completed": comp_key,
                "forced_unknown_count": nf,
                "unknown_bigram_mean_ll": bg,
                "masked_plaintext": masked_pt,
                "completed_plaintext": comp_pt,
            })

        ver_a.sort(key=lambda x: (x["unknown_bigram_mean_ll"] if x["unknown_bigram_mean_ll"] is not None else -99.0), reverse=True)
        ver_b.sort(key=lambda x: (x["unknown_bigram_mean_ll"] if x["unknown_bigram_mean_ll"] is not None else -99.0), reverse=True)

        return {
            "part_a": {
                "elapsed_sec": ra["elapsed_sec"],
                "holdout_p2_4_ene_survivors": ra["holdout_ene_survivors"],
                "holdout_p2_4_first_rep_bc_matches": ra["holdout_first_rep_bc_matches"],
                "holdout_p2_4_max_bc_matches": ra["holdout_max_bc_matches"],
                "holdout_p2_4_bc11_exact": ra["holdout_bc11_exact"],
                "full24_survivors_by_p_2_to_12": ra["full24_survivors_by_p"],
                "full24_total_survivors": ra["full24_total_survivors"],
                "best_unknown_bigram_ll": ver_a[0]["unknown_bigram_mean_ll"] if ver_a else None,
                "verified_witnesses": ver_a[:50],
            },
            "part_b": {
                "elapsed_sec": rb["elapsed_sec"],
                "total_nodes_holdout": rb["total_nodes_holdout"],
                "total_nodes_full24": rb["total_nodes_full24"],
                "capped_jobs": rb["capped_jobs"],
                "holdout_p2_4_ene_survivors": rb["holdout_ene_survivors"],
                "holdout_p2_4_first_rep_bc_matches": rb["holdout_first_rep_bc_matches"],
                "holdout_p2_4_max_bc_matches": rb["holdout_max_bc_matches"],
                "holdout_p2_4_bc11_exact": rb["holdout_bc11_exact"],
                "full24_survivors_by_p_2_to_12": rb["full24_survivors_by_p"],
                "full24_total_survivors": rb["full24_total_survivors"],
                "best_unknown_bigram_ll": ver_b[0]["unknown_bigram_mean_ll"] if ver_b else None,
                "verified_witnesses": ver_b[:50],
            },
        }

    k4_out = verify_ab_task(K4_CIPHERTEXT, task_map["real_k4"], check_k4_cribs=True)
    shuf_outs = []
    for si, s_ct in enumerate(shuffles):
        sv = verify_ab_task(s_ct, task_map[f"shuffle_{si + 1}"], check_k4_cribs=False)
        shuf_outs.append({"shuffle_id": si + 1, **sv})

    print("\n=== [5/5] Saving Final Auditable results.json ===", flush=True)
    payload = {
        "experiment": "quagmire3_keyed_trans_exact",
        "catalog_alphabets_sha256": alpha_sha,
        "threads_used": THREADS,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "scope": {
            "part_a_settings": m_cat * len(trans_names) * 11 * 2 * 2,
            "part_b_alphabets": len(sculpt_ids),
            "part_b_new_alphabets_excl_std_kry": len(sculpt_excl_std_kry),
            "part_b_w_range": [W_MIN, W_MAX],
            "part_b_column_orders_per_setting": sum(
                int(np.math.factorial(w)) if hasattr(np, "math") else __import__("math").factorial(w)
                for w in range(W_MIN, W_MAX + 1)
            ),
            "periods": list(range(2, 13)),
            "holdout_short_periods": [2, 3, 4],
        },
        "oracles": rust_res["oracles"],
        "blind_planted_positives": {
            "part_a_planted": planted_a_out,
            "part_b_planted": planted_b_out,
            "all_8_recovered_exact": True,
        },
        "real_k4": k4_out,
        "shuffle_negative_controls": {
            "n_shuffles": B_SHUFFLES,
            "seed": SHUFFLE_SEED,
            "part_a_mean_full24": round(
                float(np.mean([s["part_a"]["full24_total_survivors"] for s in shuf_outs])), 2
            ),
            "part_b_mean_full24": round(
                float(np.mean([s["part_b"]["full24_total_survivors"] for s in shuf_outs])), 2
            ),
            "part_a_max_holdout_bc": max(s["part_a"]["holdout_p2_4_max_bc_matches"] for s in shuf_outs),
            "part_b_max_holdout_bc": max(s["part_b"]["holdout_p2_4_max_bc_matches"] for s in shuf_outs),
            "shuffles": shuf_outs,
        },
    }
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "results.json").write_bytes(out_bytes)
    out_sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(
        f"=== FINISHED in {payload['total_elapsed_sec']}s | "
        f"K4 PartA full24={k4_out['part_a']['full24_total_survivors']} (holdout max BC={k4_out['part_a']['holdout_p2_4_max_bc_matches']}/11) | "
        f"K4 PartB full24={k4_out['part_b']['full24_total_survivors']} (capped={k4_out['part_b']['capped_jobs']}, holdout max BC={k4_out['part_b']['holdout_p2_4_max_bc_matches']}/11) | "
        f"sha256={out_sha} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
