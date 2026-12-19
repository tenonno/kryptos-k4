"""Exact 3x3 Invertible Affine Hill over ALL 132,989 x 132,989 x 3 Dictionary Alphabet Pairs.

Reads K4 ciphertext, official cribs, and alphabet constants directly from `k4/data.py`.
Delegates the 53,058,222,363-setting signature-join + exact F_13/GL_3(Z_26) sweep to the
4-thread Rust solver (`solver_rs`), then independently re-solves and forward-re-encrypts
every returned witness in pure Python.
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
CORPUS_PATH = ROOT / "experiments" / "running_key_followup" / "clue_blind" / "corpus_cache" / "pg103.txt"
BIGRAM_MODEL_PATH = ROOT / "experiments" / "running_key_followup" / "identification" / "lm_bigram.npz"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "hill3_keyword_prediction"))
sys.path.insert(0, str(ROOT / "experiments" / "hill3_one_fixed_alphabet"))

from k4.ciphers import make_keyed_alphabet  # noqa: E402
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, check_cribs  # noqa: E402
import run_hill3_keyword_prediction as shared_h3  # noqa: E402
import run_hill3_one_fixed_alphabet as one_h3  # noqa: E402

THREADS = 4
B_SHUFFLES = 5
SHUFFLE_SEED = 2026120795
PLANTED_SEED = 2026120796
EXPECTED_CATALOG_SHA16 = "26e9577c5ebbe23f"
EXPECTED_PRIOR_SCULPT_X_DICT_GF2 = 10862


def score_unknown_bigrams(text_97: str, defined_pos: list[int]) -> float | None:
    """Score contiguous runs of unknown (non-crib) defined positions with the frozen bigram LM."""
    if not BIGRAM_MODEL_PATH.exists():
        return None
    lm = np.load(BIGRAM_MODEL_PATH)
    mat = lm["log_T"]
    unknown_set = set(defined_pos) - set(CRIB_CHARS.keys())
    unknown_sorted = sorted(unknown_set)
    total_ll = 0.0
    n_bg = 0
    for a, b in zip(unknown_sorted, unknown_sorted[1:]):
        if b == a + 1:
            ia = ord(text_97[a]) - 65
            ib = ord(text_97[b]) - 65
            if 0 <= ia < 26 and 0 <= ib < 26:
                total_ll += float(mat[ia, ib])
                n_bg += 1
    return round(total_ll / max(n_bg, 1), 6)


def independent_verify_and_decrypt_witness(
    ct_str: str,
    align: int,
    pt_alpha: str,
    ct_alpha: str,
    crib_items: list[tuple[int, str]],
) -> list[dict[str, Any]]:
    """Pure-Python independent decryption + forward re-encryption check (shares zero code with Rust)."""
    n_total = len(ct_str)
    pt_imap = {ch: i for i, ch in enumerate(pt_alpha)}
    ct_imap = {ch: i for i, ch in enumerate(ct_alpha)}

    by_row: list[list[tuple[int, int, int, str]]] = [[], [], []]
    for pos, pch in crib_items:
        r = (pos - align) % 3
        blk = pos - r
        by_row[r].append((blk, blk + 1, blk + 2, pch))

    sols2 = []
    sols13 = []
    for r in range(3):
        x2 = [[ct_imap[ct_str[c0]] & 1, ct_imap[ct_str[c1]] & 1, ct_imap[ct_str[c2]] & 1, 1] for c0, c1, c2, _ in by_row[r]]
        y2 = [pt_imap[pch] & 1 for _, _, _, pch in by_row[r]]
        ok2, p2, b2 = shared_h3.solve_linear_system_mod_p(x2, y2, 2)
        assert ok2, "Independent GF(2) check failed on Rust witness!"
        sols2.append((p2, b2))

        x13 = [[ct_imap[ct_str[c0]] % 13, ct_imap[ct_str[c1]] % 13, ct_imap[ct_str[c2]] % 13, 1] for c0, c1, c2, _ in by_row[r]]
        y13 = [pt_imap[pch] % 13 for _, _, _, pch in by_row[r]]
        ok13, p13, b13 = shared_h3.solve_linear_system_mod_p(x13, y13, 13)
        assert ok13, "Independent GF(13) check failed on Rust witness!"
        sols13.append((p13, b13))

    def enum_inv_cap(sols_p: list[tuple[list[int], list[list[int]]]], p: int, cap: int = 16) -> list[list[list[int]]]:
        dims = [len(bs) for _, bs in sols_p]
        if (p ** dims[0]) * (p ** dims[1]) * (p ** dims[2]) > 3000:
            ok, one = shared_h3.check_invertible_exists_mod_p(sols_p, p)
            assert ok and one is not None
            return [one]
        sp = [shared_h3.enumerate_row_space(pt, bs, p) for pt, bs in sols_p]
        out = []
        for r0 in sp[0]:
            for r1 in sp[1]:
                c0 = (r0[1] * r1[2] - r0[2] * r1[1]) % p
                c1 = (r0[2] * r1[0] - r0[0] * r1[2]) % p
                c2 = (r0[0] * r1[1] - r0[1] * r1[0]) % p
                if c0 == 0 and c1 == 0 and c2 == 0:
                    continue
                for r2 in sp[2]:
                    if (c0 * r2[0] + c1 * r2[1] + c2 * r2[2]) % p != 0:
                        out.append([r0, r1, r2])
                        if len(out) >= cap:
                            return out
        return out

    w2s = enum_inv_cap(sols2, 2, 16)
    w13s = enum_inv_cap(sols13, 13, 16)
    assert w2s and w13s, "Independent GL_3 invertibility check failed on Rust witness!"

    defined_pos = one_h3.block_defined_indices(align)
    verified_solutions = []
    for w2 in w2s:
        for w13 in w13s:
            ab26 = [
                [w13[r][j] if (w13[r][j] % 2 == w2[r][j]) else w13[r][j] + 13 for j in range(4)]
                for r in range(3)
            ]
            pt_chars = ["?"] * n_total
            for start in range(align, n_total - 2, 3):
                cvec = [ct_imap[ct_str[start + k]] for k in range(3)]
                for r in range(3):
                    val = (ab26[r][0] * cvec[0] + ab26[r][1] * cvec[1] + ab26[r][2] * cvec[2] + ab26[r][3]) % 26
                    pt_chars[start + r] = pt_alpha[val]
            dec_str = "".join(pt_chars)

            # Check all 24 cribs via k4.data.check_cribs (padding '?' outside blocks does not touch cribs)
            matched, total_cribs = check_cribs(dec_str)
            assert matched == total_cribs == 24, f"Crib check mismatch: {matched}/{total_cribs}"

            # Invert A mod 26 and independently forward-encrypt all block-defined positions
            a_mat = [[ab26[r][c] for c in range(3)] for r in range(3)]
            b_vec = [ab26[r][3] for r in range(3)]

            def inv3_mod(m_in: list[list[int]], p: int) -> list[list[int]]:
                mp = [[m_in[r][c] % p for c in range(3)] for r in range(3)]
                d = shared_h3.det3_mod(mp, p)
                assert d != 0
                di = 1 if p == 2 else shared_h3.INV13[d]
                a, b, c = mp[0]
                e, f, g = mp[1]
                h, i, j = mp[2]
                cof = [
                    [(f * j - g * i) % p, (-(b * j - c * i)) % p, (b * g - c * f) % p],
                    [(-(e * j - g * h)) % p, (a * j - c * h) % p, (-(a * g - c * e)) % p],
                    [(e * i - f * h) % p, (-(a * i - b * h)) % p, (a * f - b * e) % p],
                ]
                return [[(val * di) % p for val in row] for row in cof]

            m2 = inv3_mod(a_mat, 2)
            m13 = inv3_mod(a_mat, 13)
            m_enc = [[m13[r][c] if (m13[r][c] % 2 == m2[r][c]) else m13[r][c] + 13 for c in range(3)] for r in range(3)]
            v_enc = [(-sum(m_enc[r][c] * b_vec[c] for c in range(3))) % 26 for r in range(3)]

            # Independent block-by-block forward re-encryption
            for start in range(align, n_total - 2, 3):
                pvec = [pt_imap[dec_str[start + k]] for k in range(3)]
                for r in range(3):
                    cval = (m_enc[r][0] * pvec[0] + m_enc[r][1] * pvec[1] + m_enc[r][2] * pvec[2] + v_enc[r]) % 26
                    assert ct_alpha[cval] == ct_str[start + r], "Independent forward re-encryption failed!"

            verified_solutions.append({
                "plaintext_block_defined": dec_str,
                "A_dec_mod26": a_mat,
                "b_dec_mod26": b_vec,
                "M_enc_mod26": m_enc,
                "v_enc_mod26": v_enc,
                "unknown_bigram_mean_ll": score_unknown_bigrams(dec_str, defined_pos),
            })
    return verified_solutions


def main() -> None:
    t0 = time.perf_counter()
    n_total = len(K4_CIPHERTEXT)
    crib_items = sorted(CRIB_CHARS.items())
    assert n_total == 97 and len(crib_items) == 24

    print("=== [1/5] Loading 132,989 Keyword-Mixed Alphabet Catalog & Verifying Prior Accounting ===", flush=True)
    alphabets, rep_words, inv_maps = shared_h3.build_deduped_alphabets()
    m_cat = len(alphabets)
    alpha_sha = hashlib.sha256("\n".join(alphabets).encode("ascii")).hexdigest()[:16]
    assert m_cat == 132989 and alpha_sha == EXPECTED_CATALOG_SHA16, f"Catalog mismatch: {m_cat}, {alpha_sha}"

    a2i = {a: i for i, a in enumerate(alphabets)}
    kry_idx = a2i[KRYPTOS_ALPHABET]
    sculpt_alphas = {make_keyed_alphabet(w) for w in shared_h3.SCULPTURE_WORDS}
    sculpt_excl_kry_ids = sorted(a2i[a] for a in sculpt_alphas if a != KRYPTOS_ALPHABET)
    sculpt_all_set = {kry_idx} | set(sculpt_excl_kry_ids)
    non_sculpt_ids = [i for i in range(m_cat) if i not in sculpt_all_set]

    assert len(sculpt_excl_kry_ids) == 78 and len(non_sculpt_ids) == 132910

    n_total_settings = m_cat * m_cat * 3
    n_diag = m_cat * 3
    n_kry_one = 2 * (m_cat - 1) * 3
    n_sculpt_dict = (78 * (132988 - 1) + 78 * (132988 - 78)) * 3
    n_new_dict_dict = len(non_sculpt_ids) * (len(non_sculpt_ids) - 1) * 3
    assert n_diag == 398967
    assert n_kry_one == 797928
    assert n_sculpt_dict == 62219898
    assert n_new_dict_dict == 52994805570
    assert n_diag + n_kry_one + n_sculpt_dict + n_new_dict_dict == n_total_settings == 53058222363

    manifest = {
        "experiment": "hill3_all_dictionary_pairs",
        "catalog_source": "Identical 132,989 deduped ENABLE1 + documented sculpture keyword-mixed catalog",
        "catalog_alphabets_sha256": alpha_sha,
        "threads_limit": THREADS,
        "counts_accounting": {
            "full_cartesian_product_x3_aligns": n_total_settings,
            "bucket_0_diagonal_shared_prior": n_diag,
            "bucket_1_kryptos_one_side_prior": n_kry_one,
            "bucket_2_sculpture78_x_dict_prior": n_sculpt_dict,
            "bucket_3_new_non_sculpture_dict_x_dict": n_new_dict_dict,
            "sum_check_matches_full_cartesian": True,
        },
    }
    man_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "dataset_manifest.json").write_bytes(man_bytes)
    man_sha = hashlib.sha256(man_bytes).hexdigest()[:16]
    print(
        f"  Catalog verified (M={m_cat:,d}, sha256={alpha_sha}): "
        f"full={n_total_settings:,d} (newly tested non-sculpture dict x dict = {n_new_dict_dict:,d})",
        flush=True,
    )

    print("\n=== [2/5] Building 6 Blind Dissimilar Dictionary-Pair Planted Positives & 5 Shuffles ===", flush=True)
    rng_p = random.Random(PLANTED_SEED)
    prose_raw = CORPUS_PATH.read_text(encoding="utf-8", errors="ignore").upper()
    prose = re.sub(r"[^A-Z]", "", prose_raw)

    planted_meta = []
    for c_idx in range(6):
        align = c_idx % 3
        pt_id, ct_id = rng_p.sample(non_sculpt_ids, 2)
        off = 55000 + c_idx * 900
        pt_list = list(prose[off : off + n_total])
        for pos, ch in crib_items:
            pt_list[pos] = ch
        pt_true = "".join(pt_list)

        m_enc = shared_h3.random_gl3_z26(rng_p)
        v_enc = [rng_p.randrange(26) for _ in range(3)]
        ct_syn, _ = one_h3.encrypt_dissimilar_hill3(
            pt_true, alphabets[pt_id], alphabets[ct_id], m_enc, v_enc, align
        )
        planted_meta.append({
            "label": f"planted_{c_idx + 1}",
            "case_id": c_idx + 1,
            "align": align,
            "pt_id": pt_id,
            "ct_id": ct_id,
            "pt_rep_word": rep_words[pt_id],
            "ct_rep_word": rep_words[ct_id],
            "pt_true": pt_true,
            "ct_syn": ct_syn,
        })

    rng_s = np.random.default_rng(SHUFFLE_SEED)
    k4_arr = np.array(list(K4_CIPHERTEXT))
    shuffles = ["".join(rng_s.permutation(k4_arr)) for _ in range(B_SHUFFLES)]

    print("\n=== [3/5] Compiling & Running 4-Thread Rust Signature-Join Solver ===", flush=True)
    subprocess.run(
        ["cargo", "build", "--release"],
        cwd=str(SOLVER_DIR),
        check=True,
    )
    exe_path = SOLVER_DIR / "target" / "release" / ("hill3_all_dict_solver.exe" if os.name == "nt" else "hill3_all_dict_solver")

    cat_tmp = OUT_DIR / "catalog_inv_maps.tmp"
    tasks_tmp = OUT_DIR / "tasks.tmp"
    out_tmp = OUT_DIR / "rust_out.tmp"

    try:
        flags = np.zeros((m_cat, 1), dtype=np.uint8)
        flags[kry_idx, 0] = 1
        for sid in sculpt_excl_kry_ids:
            flags[sid, 0] = 2
        packed = np.hstack([inv_maps, flags])
        assert packed.shape == (m_cat, 27)
        cat_tmp.write_bytes(packed.tobytes())

        # Oracle subset (60 alphabets): 20 sculpture + 38 non-sculpture + planted_1's true pair
        oracle_set = [kry_idx] + sculpt_excl_kry_ids[:19]
        for nid in non_sculpt_ids:
            if nid not in (planted_meta[0]["pt_id"], planted_meta[0]["ct_id"]):
                oracle_set.append(nid)
            if len(oracle_set) == 58:
                break
        oracle_set.extend([planted_meta[0]["pt_id"], planted_meta[0]["ct_id"]])
        oracle_ids = sorted(set(oracle_set))
        assert len(oracle_ids) == 60

        cribs_str = ",".join(f"{pos}:{ord(ch) - 65}" for pos, ch in crib_items)
        lines = [
            f"THREADS {THREADS}",
            f"CRIBS {cribs_str}",
            f"ORACLE_IDS {','.join(map(str, oracle_ids))}",
        ]
        for pm in planted_meta:
            lines.append(f"TASK {pm['label']} {pm['ct_syn']}")
        lines.append(f"TASK real_k4 {K4_CIPHERTEXT}")
        for si, s_ct in enumerate(shuffles):
            lines.append(f"TASK shuffle_{si + 1} {s_ct}")
        tasks_tmp.write_text("\n".join(lines) + "\n", encoding="ascii")

        subprocess.run(
            [str(exe_path), str(cat_tmp), str(tasks_tmp), str(out_tmp)],
            cwd=str(OUT_DIR),
            check=True,
        )
        rust_res = json.loads(out_tmp.read_text(encoding="utf-8"))
    finally:
        for p in (cat_tmp, tasks_tmp, out_tmp):
            if p.exists():
                p.unlink()

    print("\n=== [4/5] Auditing Prior Cross-Checks & Independently Re-Encrypting All Witnesses ===", flush=True)
    task_map = {t["label"]: t for t in rust_res["tasks"]}

    # Verify oracles
    for orc in rust_res["oracles"]:
        assert orc["passed"] and orc["discrepancies"] == 0
    assert rust_res["oracles"][1]["bf_inv_z26"] >= 1, "Oracle planted_1 must find planted witness!"

    # Verify Real K4 prior buckets against published reports
    k4_sweep = task_map["real_k4"]
    assert k4_sweep["buckets"]["diagonal_shared"]["inv_z26"] == 0
    assert k4_sweep["buckets"]["kryptos_one_side"]["inv_z26"] == 0
    assert k4_sweep["buckets"]["sculpture_x_dict"]["inv_z26"] == 0
    assert k4_sweep["buckets"]["sculpture_x_dict"]["gf2"] == EXPECTED_PRIOR_SCULPT_X_DICT_GF2, (
        f"Cross-check mismatch vs hill3_sculpture_dictionary_pairs: "
        f"got {k4_sweep['buckets']['sculpture_x_dict']['gf2']}, expected {EXPECTED_PRIOR_SCULPT_X_DICT_GF2}"
    )
    print(
        f"  Exact prior cross-check PASSED: sculpture_x_dict GF(2) = {EXPECTED_PRIOR_SCULPT_X_DICT_GF2:,d} "
        f"(exact match to prior report!)",
        flush=True,
    )

    # Verify planted positives (blind 53.06B search + independent Python forward re-encryption)
    planted_cases = []
    for pm in planted_meta:
        sw = task_map[pm["label"]]
        defined_pos = one_h3.block_defined_indices(pm["align"])
        hidden_pos = [p for p in defined_pos if p not in CRIB_CHARS]
        true_pair_found = False
        hidden_recovered = False
        distinct_pts = set()
        for w in sw["witnesses"]:
            sols = independent_verify_and_decrypt_witness(
                pm["ct_syn"], w["align"], alphabets[w["pt_idx"]], alphabets[w["ct_idx"]], crib_items
            )
            for s in sols:
                dec = s["plaintext_block_defined"]
                distinct_pts.add(dec)
                if w["align"] == pm["align"] and w["pt_idx"] == pm["pt_id"] and w["ct_idx"] == pm["ct_id"]:
                    true_pair_found = True
                    if all(dec[p] == pm["pt_true"][p] for p in hidden_pos):
                        hidden_recovered = True
        assert true_pair_found and hidden_recovered, f"Planted recovery failed on {pm['label']}"
        planted_cases.append({
            "case_id": pm["case_id"],
            "align": pm["align"],
            "true_pt_rep_word": pm["pt_rep_word"],
            "true_ct_rep_word": pm["ct_rep_word"],
            "elapsed_sec": sw["elapsed_sec"],
            "gf2_survivors_in_53B": sw["total"]["gf2"],
            "gf13_r0_survivors_in_53B": sw["total"]["gf13_r0"],
            "witness_pairs_in_53B": sw["total"]["inv_z26"],
            "distinct_block_plaintexts": len(distinct_pts),
            "hidden_defined_chars": len(hidden_pos),
            "true_hidden_english_recovered": hidden_recovered,
        })

    # Verify any Real K4 witnesses (if > 0) independently
    k4_verified_witnesses = []
    for w in k4_sweep["witnesses"]:
        sols = independent_verify_and_decrypt_witness(
            K4_CIPHERTEXT, w["align"], alphabets[w["pt_idx"]], alphabets[w["ct_idx"]], crib_items
        )
        k4_verified_witnesses.append({
            "align": w["align"],
            "pt_idx": w["pt_idx"],
            "ct_idx": w["ct_idx"],
            "pt_rep_word": rep_words[w["pt_idx"]],
            "ct_rep_word": rep_words[w["ct_idx"]],
            "pt_alphabet": alphabets[w["pt_idx"]],
            "ct_alphabet": alphabets[w["ct_idx"]],
            "bucket": w["bucket"],
            "solutions": sols,
        })

    # Verify any shuffle witnesses independently
    shuf_summaries = []
    for si, s_ct in enumerate(shuffles):
        sw = task_map[f"shuffle_{si + 1}"]
        s_wits = []
        for w in sw["witnesses"]:
            sols = independent_verify_and_decrypt_witness(
                s_ct, w["align"], alphabets[w["pt_idx"]], alphabets[w["ct_idx"]], crib_items
            )
            s_wits.append({
                "align": w["align"],
                "pt_rep_word": rep_words[w["pt_idx"]],
                "ct_rep_word": rep_words[w["ct_idx"]],
                "best_unknown_bigram_ll": max(s["unknown_bigram_mean_ll"] or -99.0 for s in sols),
            })
        shuf_summaries.append({
            "shuffle_id": si + 1,
            "elapsed_sec": sw["elapsed_sec"],
            "total": sw["total"],
            "new_dict_x_dict": sw["buckets"]["new_dict_x_dict"],
            "verified_witnesses": s_wits,
        })

    print("\n=== [5/5] Writing Final Auditable results.json ===", flush=True)
    payload = {
        "experiment": "hill3_all_dictionary_pairs",
        "dataset_manifest_sha256": man_sha,
        "catalog_alphabets_sha256": alpha_sha,
        "threads_used": THREADS,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "counts_accounting": manifest["counts_accounting"],
        "oracles": rust_res["oracles"],
        "prior_bucket_exact_crosscheck": {
            "expected_sculpture_x_dict_gf2": EXPECTED_PRIOR_SCULPT_X_DICT_GF2,
            "observed_sculpture_x_dict_gf2": k4_sweep["buckets"]["sculpture_x_dict"]["gf2"],
            "matched_exact": True,
        },
        "blind_planted_positives": {
            "n_planted": len(planted_cases),
            "recovered_count": sum(1 for c in planted_cases if c["true_hidden_english_recovered"]),
            "mean_witness_pairs_in_53B": round(float(np.mean([c["witness_pairs_in_53B"] for c in planted_cases])), 2),
            "mean_distinct_plaintexts": round(float(np.mean([c["distinct_block_plaintexts"] for c in planted_cases])), 2),
            "cases": planted_cases,
        },
        "k4_full_53B_sweep": {
            "elapsed_sec": k4_sweep["elapsed_sec"],
            "unique_ct_sigs": k4_sweep["unique_ct_sigs"],
            "unique_pt_sigs": k4_sweep["unique_pt_sigs"],
            "total": k4_sweep["total"],
            "buckets": k4_sweep["buckets"],
            "verified_witnesses": k4_verified_witnesses,
        },
        "shuffle_negative_controls": {
            "n_shuffles": B_SHUFFLES,
            "seed": SHUFFLE_SEED,
            "mean_total_gf2": round(float(np.mean([s["total"]["gf2"] for s in shuf_summaries])), 1),
            "total_gf13_r0_across_5": sum(s["total"]["gf13_r0"] for s in shuf_summaries),
            "total_gf13_all3_across_5": sum(s["total"]["gf13_all3"] for s in shuf_summaries),
            "total_inv_z26_across_5": sum(s["total"]["inv_z26"] for s in shuf_summaries),
            "shuffles": shuf_summaries,
        },
        "newly_recovered_k4_letters": 0 if len(k4_verified_witnesses) == 0 else "INSPECT_WITNESSES",
        "evidence": "exact" if len(k4_verified_witnesses) == 0 else "inspect",
    }
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "results.json").write_bytes(out_bytes)
    out_sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(
        f"=== FINISHED in {payload['total_elapsed_sec']}s | K4 inv_Z26 = {k4_sweep['total']['inv_z26']} "
        f"| shuffles inv_Z26 = {payload['shuffle_negative_controls']['total_inv_z26_across_5']}/5 "
        f"| results.json sha256={out_sha} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
