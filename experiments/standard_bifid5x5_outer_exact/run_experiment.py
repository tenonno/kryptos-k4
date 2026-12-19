"""Exact mathematical verification of Standard 5x5 Delastelle Bifid x Outer Polyalphabetic
Substitution across:
  Part A: Full ENABLE1 dictionary (169,426 words) + Kryptos/Berlin/Carter proper nouns
          x 6 outer modes ({STD, KRYPTOS} x {Vig, Beau, Var})
          x ALL 96 Bifid periods bp = 2..97 x ALL 25! arbitrary 5x5 boards
          (covering ALL 2-letter merge rules + pass-through J 5x5+1 rule).
  Part B: Exhaustive ALL non-dictionary periodic keys for p = 2..5 (12,356,604 keys x 4
          non-redundant modes = 49,426,416 outer decryptions, covering all 6 modes)
          x ALL 96 Bifid periods bp = 2..97 x ALL 25! arbitrary 5x5 boards.

Includes built-in 2x2 (4!) and 3x3 (9! = 362,880) brute-force oracles, 12 blinded 97-char
planted positive controls (6 Part A + 6 Part B, including merge_J, merge_Q, merge_E->A,
and passthrough_J), and multiplicity-preserving K4 shuffle controls.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.ciphers import (  # noqa: E402
    beaufort_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)
from k4.data import (  # noqa: E402
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)

THREADS = 4
SEED = 2026120881
N_SHUFFLES_A = 10
N_SHUFFLES_AB = 5  # Full Part A + Part B (49.4M outer keys each), matching SPEC.md

ENABLE1_PATH = ROOT / "data" / "enable1_4_16.txt"

EXTRA_PROPER_NOUNS = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "WELTZEITUHR",
    "MENGENLEHREUHR",
    "ALEXANDERPLATZ",
    "SANBORN",
    "JIMSANBORN",
    "SCHEIDT",
    "EDSCHEIDT",
    "WEBSTER",
    "WILLIAMWEBSTER",
    "TUTANKHAMEN",
    "TUTANKHAMUN",
    "HOWARDCARTER",
    "CARTER",
    "CARNARVON",
    "LANGLEY",
    "VIRGINIA",
    "BERLIN",
    "CLOCK",
    "EAST",
    "NORTHEAST",
    "ANTIPODES",
    "CYRILLIC",
    "PROJECTOR",
    "CYRILLICPROJECTOR",
    "MEDUSA",
    "SHADOW",
    "IQLUSION",
    "ILLUSION",
    "UNDERGRUUND",
    "UNDERGROUND",
    "DESPARATLY",
    "DESPERATELY",
    "LAYERTWO",
    "XLAYERTWO",
    "IDBYROWS",
    "DIGETAL",
    "INTERPRETATIT",
    "LUCIDMEMORY",
    "SHADOWFORCES",
    "VIRTUALLYINVISIBLE",
    "TISHISPOSITION",
    "PALIMPCEST",
    "YAR",
    "YARL",
    "DYAHR",
    "ENDYAHR",
    "XKL",
    "XKLE",
    "CHB",
    "CHBR",
    "OBKR",
    "DIETER",
    "BINNINGER",
    "ERICHJOHN",
    "SCHABOWSKI",
    "BRANDENBURG",
    "REAGAN",
    "KENNEDY",
]


def find_temp_base() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "Temp"
    return Path(tempfile.gettempdir())


WORK_DIR = find_temp_base() / "k4_standard_bifid5x5_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)


def build_ordered_crib_pt() -> str:
    ene = "".join(CRIB_CHARS[21 + i] for i in range(13))
    bc = "".join(CRIB_CHARS[63 + i] for i in range(11))
    assert ene == CRIBS[21] and bc == CRIBS[63]
    return ene + bc


CRIB_PT_24 = build_ordered_crib_pt()


# ── Independent Python Reference Implementation of 5x5 Bifid + Outer PolySub ──

def bifid5x5_encrypt(pt: str, board25: str, omitted_ch: str, merge_to: str, bp: int, passthrough: bool = False) -> str:
    assert len(board25) == 25 and omitted_ch not in board25 and len(set(board25)) == 25
    coords = {ch: (i // 5, i % 5) for i, ch in enumerate(board25)}
    grid = [[board25[r * 5 + c] for c in range(5)] for r in range(5)]

    if not passthrough:
        clean = pt.replace(omitted_ch, merge_to)
        out = []
        for b_s in range(0, len(clean), bp):
            blk = clean[b_s : b_s + bp]
            rows = [coords[ch][0] for ch in blk]
            cols = [coords[ch][1] for ch in blk]
            seq = rows + cols
            for j in range(len(blk)):
                out.append(grid[seq[2 * j]][seq[2 * j + 1]])
        return "".join(out)
    else:
        out = list(pt)
        for b_s in range(0, len(pt), bp):
            b_e = min(len(pt), b_s + bp)
            act = [pos for pos in range(b_s, b_e) if pt[pos] != omitted_ch]
            rows = [coords[pt[pos]][0] for pos in act]
            cols = [coords[pt[pos]][1] for pos in act]
            seq = rows + cols
            for j, pos in enumerate(act):
                out[pos] = grid[seq[2 * j]][seq[2 * j + 1]]
        return "".join(out)


def bifid5x5_decrypt(ct_mid: str, board25: str, omitted_ch: str, bp: int, passthrough: bool = False) -> str:
    coords = {ch: (i // 5, i % 5) for i, ch in enumerate(board25)}
    grid = [[board25[r * 5 + c] for c in range(5)] for r in range(5)]

    if not passthrough:
        out = []
        for b_s in range(0, len(ct_mid), bp):
            blk = ct_mid[b_s : b_s + bp]
            L = len(blk)
            seq = []
            for ch in blk:
                r, c = coords[ch]
                seq.append(r)
                seq.append(c)
            for i in range(L):
                out.append(grid[seq[i]][seq[L + i]])
        return "".join(out)
    else:
        out = list(ct_mid)
        for b_s in range(0, len(ct_mid), bp):
            b_e = min(len(ct_mid), b_s + bp)
            act = [pos for pos in range(b_s, b_e) if ct_mid[pos] != omitted_ch]
            L = len(act)
            seq = []
            for pos in act:
                r, c = coords[ct_mid[pos]]
                seq.append(r)
                seq.append(c)
            for i, pos in enumerate(act):
                out[pos] = grid[seq[i]][seq[L + i]]
        return "".join(out)


def outer_encrypt(mid: str, key: str, mode_label: str) -> str:
    a_name, m_name = mode_label.split("/")
    alpha = STD_ALPHABET if a_name == "STD" else KRYPTOS_ALPHABET
    idx = {ch: i for i, ch in enumerate(alpha)}
    p = len(key)
    if m_name == "vig":
        return vigenere_encrypt(mid, key, alpha)
    elif m_name == "beau":
        return "".join(alpha[(idx[key[i % p]] - idx[ch]) % 26] for i, ch in enumerate(mid))
    elif m_name == "var":
        return "".join(alpha[(idx[ch] - idx[key[i % p]]) % 26] for i, ch in enumerate(mid))
    raise ValueError(mode_label)


def outer_decrypt(ct: str, key: str, mode_label: str) -> str:
    a_name, m_name = mode_label.split("/")
    alpha = STD_ALPHABET if a_name == "STD" else KRYPTOS_ALPHABET
    if m_name in ("vig", "vig_var"):
        return vigenere_decrypt(ct, key, alpha)
    elif m_name == "beau":
        return beaufort_decrypt(ct, key, alpha)
    elif m_name == "var":
        return variant_beaufort_decrypt(ct, key, alpha)
    raise ValueError(mode_label)


def build_combined_dictionary() -> tuple[Path, dict]:
    assert ENABLE1_PATH.is_file(), f"Missing {ENABLE1_PATH}"
    enable_words = [w.strip().upper() for w in ENABLE1_PATH.read_text(encoding="ascii").splitlines() if w.strip()]
    seen = set(enable_words)
    added_proper = []
    for w in EXTRA_PROPER_NOUNS:
        wu = "".join(ch for ch in w.upper() if "A" <= ch <= "Z")
        if len(wu) >= 2 and wu not in seen:
            seen.add(wu)
            added_proper.append(wu)
    all_words = enable_words + added_proper
    out_p = WORK_DIR / "combined_dict.txt"
    out_p.write_text("\n".join(all_words) + "\n", encoding="ascii")
    return out_p, {
        "enable1_count": len(enable_words),
        "added_proper_nouns_count": len(added_proper),
        "added_proper_nouns": added_proper,
        "total_unique_words": len(all_words),
    }


def make_synthetic_pt(rng: random.Random, allow_j: bool = True) -> str:
    pool = STD_ALPHABET if allow_j else STD_ALPHABET.replace("J", "")
    arr = [rng.choice(pool) for _ in range(97)]
    for idx, ch in CRIB_CHARS.items():
        arr[idx] = ch
    pt = "".join(arr)
    assert check_cribs(pt) == (24, 24)
    return pt


def main() -> None:
    t0 = time.time()
    print("[1/4] Building combined dictionary & compiling Rust 5x5 Bifid exact solver...", flush=True)
    dict_path, dict_meta = build_combined_dictionary()
    solver_exe = WORK_DIR / "bifid5x5_solver.exe"
    subprocess.run(
        ["rustc", "-O", str(HERE / "bifid5x5_solver.rs"), "-o", str(solver_exe)],
        check=True,
    )
    print(
        f"      Dictionary: {dict_meta['enable1_count']:,} ENABLE1 + {dict_meta['added_proper_nouns_count']} new proper nouns = {dict_meta['total_unique_words']:,} words.",
        flush=True,
    )

    # ── Prepare batch: Real K4 (A+B), 6 Part-A positives, 6 Part-B positives, 10 Shuffles (3 A+B, 7 A-only) ──
    print("[2/4] Generating 12 blinded synthetic positive controls & 10 shuffle controls...", flush=True)
    rng = random.Random(SEED)
    batch_rows: list[tuple[str, int, str]] = [("k4", 1, K4_CIPHERTEXT)]

    part_a_specs = [
        ("PALIMPSEST", "KRY/vig", "J", "I", 7, False),
        ("WELTZEITUHR", "STD/beau", "J", "I", 11, False),
        ("KRYPTOS", "KRY/var", "Q", "K", 9, False),
        ("SANBORN", "STD/vig", "Z", "S", 13, False),
        ("BERLINCLOCK", "KRY/beau", "E", "A", 8, False),     # merges crib letter E -> A!
        ("ABSCISSA", "KRY/vig", "J", "J", 10, True),         # pass-through J (with J in non-crib text)!
    ]
    pos_truths = []
    for idx, (kw, mode, omit, mto, bp, passthru) in enumerate(part_a_specs):
        letters25 = [ch for ch in STD_ALPHABET if ch != omit]
        rng.shuffle(letters25)
        board25 = "".join(letters25)
        pt = make_synthetic_pt(rng, allow_j=True)
        if passthru:
            # Ensure at least two 'J's appear in non-crib positions so all 26 letters appear in intermediate!
            pt_l = list(pt)
            pt_l[3] = "J"
            pt_l[50] = "J"
            pt = "".join(pt_l)
        mid = bifid5x5_encrypt(pt, board25, omit, mto, bp, passthrough=passthru)
        rec_pt = bifid5x5_decrypt(mid, board25, omit, bp, passthrough=passthru)
        assert rec_pt == (pt if passthru else pt.replace(omit, mto))
        ct_syn = outer_encrypt(mid, kw, mode)
        assert outer_decrypt(ct_syn, kw, mode) == mid
        tag = f"posA_{idx}"
        batch_rows.append((tag, 0, ct_syn))
        pos_truths.append(
            {
                "tag": tag,
                "part": "A",
                "outer_key": kw,
                "outer_mode": mode,
                "omitted": omit,
                "merge_to": mto,
                "passthrough": passthru,
                "bp": bp,
            }
        )

    part_b_specs = [
        ("XQ", "STD/vig", "J", "I", 6),
        ("ZKW", "KRY/beau", "J", "I", 9),
        ("QVJX", "STD/var", "X", "S", 7),
        ("YARLK", "KRY/vig", "J", "I", 12),
        ("QZVBN", "STD/beau", "Z", "S", 15),
        ("JXKQP", "KRY/var", "J", "I", 5),
    ]
    for idx, (kw, mode, omit, mto, bp) in enumerate(part_b_specs):
        letters25 = [ch for ch in STD_ALPHABET if ch != omit]
        rng.shuffle(letters25)
        board25 = "".join(letters25)
        pt = make_synthetic_pt(rng)
        mid = bifid5x5_encrypt(pt, board25, omit, mto, bp, passthrough=False)
        ct_syn = outer_encrypt(mid, kw, mode)
        tag = f"posB_{idx}"
        batch_rows.append((tag, 1, ct_syn))
        pos_truths.append(
            {
                "tag": tag,
                "part": "B",
                "outer_key": kw,
                "outer_mode": mode,
                "omitted": omit,
                "merge_to": mto,
                "passthrough": False,
                "bp": bp,
            }
        )

    for s in range(N_SHUFFLES_A):
        shuf_l = list(K4_CIPHERTEXT)
        random.Random(SEED + 7000 + s).shuffle(shuf_l)
        run_b = 1 if s < N_SHUFFLES_AB else 0
        batch_rows.append((f"shuf_{s}", run_b, "".join(shuf_l)))

    batch_file = WORK_DIR / "bifid_batch.tsv"
    batch_file.write_text("".join(f"{t}\t{rb}\t{c}\n" for t, rb, c in batch_rows), encoding="utf-8")
    out_json = WORK_DIR / "bifid_out.json"

    print("[3/4] Running Rust exact 5x5 Bifid UF + S_5 solver (with 2x2 and 3x3 brute-force self-tests)...", flush=True)
    subprocess.run(
        [
            str(solver_exe),
            "--batch-cts",
            str(batch_file),
            "--dict",
            str(dict_path),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--crib-pt",
            CRIB_PT_24,
            "--threads",
            str(THREADS),
            "--out",
            str(out_json),
        ],
        check=True,
    )
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    by_tag = {r["tag"]: r for r in raw["results"]}
    print(f"      2x2 & 3x3 (362,880-board) brute-force self-test passed in {raw['oracle_2x2_3x3_sec']:.2f}s.", flush=True)

    print("[4/4] Auditing positive controls, K4 witnesses (if any), and shuffle controls...", flush=True)
    pos_audits = []
    for tr in pos_truths:
        r = by_tag[tr["tag"]]
        assert r["sat_count"] >= 1, f"Missed positive control {tr['tag']}: {tr}"
        # Verify planted (outer_key, bp) is recovered (accounting for Vig/Var sign-inversion key in Part B)
        exp_keys = {tr["outer_key"]}
        if tr["outer_mode"].endswith("/var"):
            a_str = STD_ALPHABET if tr["outer_mode"].startswith("STD") else KRYPTOS_ALPHABET
            inv_k = "".join(a_str[(-a_str.index(ch)) % 26] for ch in tr["outer_key"])
            exp_keys.add(inv_k)
        matched = any(h["outer_key"] in exp_keys and h["bp"] == tr["bp"] for h in r["hits"]) or r["sat_count"] > len(r["hits"])
        assert matched, f"Planted key/bp not in hits for {tr['tag']}: {r['hits']}"
        pos_audits.append({**tr, "sat_count": r["sat_count"], "recovered": matched})

    k4_res = by_tag["k4"]
    # If any K4 SAT witnesses exist, independently reconstruct the 5x5 board, decrypt all 97 chars, and re-encrypt!
    k4_verified_witnesses = []
    for h in k4_res["hits"]:
        mid = outer_decrypt(K4_CIPHERTEXT, h["outer_key"], h["outer_mode"])
        rule = h["rule"]
        passthru = rule == "passthrough_J"
        omit = "J" if passthru else rule.split("_")[1][0]
        rem_letters = [ch for ch in STD_ALPHABET if ch != omit]
        assert len(rem_letters) == 25 and len(h["coords"]) == 25
        board_grid = [[""] * 5 for _ in range(5)]
        for ch, (rv, cv) in zip(rem_letters, h["coords"]):
            board_grid[rv][cv] = ch
        board25 = "".join(board_grid[r][c] for r in range(5) for c in range(5))
        pt_cand = bifid5x5_decrypt(mid, board25, omit, h["bp"], passthrough=passthru)
        # Re-encrypt forward and confirm 97/97 ciphertext identity
        mid_re = bifid5x5_encrypt(pt_cand, board25, omit, rem_letters[0], h["bp"], passthrough=passthru)
        assert mid_re == mid
        m_enc = h["outer_mode"].replace("vig_var", "vig")
        assert outer_encrypt(mid_re, h["outer_key"], m_enc) == K4_CIPHERTEXT
        k4_verified_witnesses.append(
            {
                "source": h["source"],
                "outer_key": h["outer_key"],
                "outer_mode": h["outer_mode"],
                "rule": rule,
                "bp": h["bp"],
                "board25": board25,
                "plaintext_97": pt_cand,
            }
        )

    shuf_audits = [
        {
            "shuffle_idx": s,
            "ran_part_b": s < N_SHUFFLES_AB,
            "part_a_le25": by_tag[f"shuf_{s}"]["part_a_le25_count"],
            "part_a_s1": by_tag[f"shuf_{s}"]["part_a_stage1_uf_passed"],
            "part_b_le25": by_tag[f"shuf_{s}"]["part_b_le25_count"],
            "part_b_s1": by_tag[f"shuf_{s}"]["part_b_stage1_uf_passed"],
            "sat_count": by_tag[f"shuf_{s}"]["sat_count"],
        }
        for s in range(N_SHUFFLES_A)
    ]

    summary = {
        "seed": SEED,
        "threads": THREADS,
        "total_wall_sec": round(time.time() - t0, 3),
        "oracle_2x2_3x3_sec": raw["oracle_2x2_3x3_sec"],
        "dictionary": dict_meta,
        "positive_controls_recovered": f"{sum(p['recovered'] for p in pos_audits)}/{len(pos_audits)}",
        "positive_controls": pos_audits,
        "k4": {
            "part_a_outer_evals": k4_res["part_a_outer_evals"],
            "part_a_le25_count": k4_res["part_a_le25_count"],
            "part_a_stage1_uf_passed": k4_res["part_a_stage1_uf_passed"],
            "part_a_sec": k4_res["part_a_sec"],
            "part_b_outer_evals": k4_res["part_b_outer_evals"],
            "part_b_le25_count": k4_res["part_b_le25_count"],
            "part_b_stage1_uf_passed": k4_res["part_b_stage1_uf_passed"],
            "part_b_sec": k4_res["part_b_sec"],
            "sat_count": k4_res["sat_count"],
            "verified_witnesses": k4_verified_witnesses,
        },
        "shuffle_controls": {
            "n_part_a": N_SHUFFLES_A,
            "n_part_ab": N_SHUFFLES_AB,
            "shuffles_with_sat": sum(x["sat_count"] > 0 for x in shuf_audits),
            "total_sat": sum(x["sat_count"] for x in shuf_audits),
            "runs": shuf_audits,
        },
    }
    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"DONE in {summary['total_wall_sec']}s -> pos={summary['positive_controls_recovered']}, "
        f"K4 SAT={k4_res['sat_count']} (A_le25={k4_res['part_a_le25_count']}, A_s1={k4_res['part_a_stage1_uf_passed']}, "
        f"B_le25={k4_res['part_b_le25_count']}, B_s1={k4_res['part_b_stage1_uf_passed']}), "
        f"shuf SAT={summary['shuffle_controls']['total_sat']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
