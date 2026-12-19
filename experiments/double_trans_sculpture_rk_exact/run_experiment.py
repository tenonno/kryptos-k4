"""H281: Exact verification and split-crib holdout prediction for Sculpture / Tableau / K0-Morse
Primary-Source Running Keys x Double Transposition across ALL 3 substitution layers (`RK_T1_T2`,
middle sandwich `T1_RK_T2`, `T1_T2_RK`):

  - Fixed stage `tau`: all unique thematic ragged columnar permutations (`fwd` & `inv`) from
    Kryptos/Berlin/Carter/marker/instruction keywords plus K3-style 90-deg incomplete rotations.
  - Arbitrary exhaustive stage `sigma`: ALL `w!` column permutations (`fwd` & `inv`) across
    `w = 2..8` in Stage 1 (holdout) and `w = 2..14` (up to `14! = 87,178,291,200` orders) in
    Stage 2, tested in both `tau`-first and `sigma`-first roles (all 6 composition patterns).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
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
from experiments.double_columnar_wave_e2.verify_and_run_wave_e2 import THEMATIC_WORDS  # noqa: E402
from experiments.hand_extracted_rk.run_experiment import build_k123_word_streams  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS  # noqa: E402

THREADS = 4
SEED_STAGE1 = 2026121991
SEED_STAGE2 = 2026121992

N_STAGE1_POS = 8
N_STAGE1_SHUF = 8
N_STAGE2_POS = 6
N_STAGE2_SHUF = 5

EXTRA_INSTRUCTION_WORDS = [
    "WEBSTER",
    "WILLIAMWEBSTER",
    "YESWONDERFULTHINGS",
    "WONDERFULTHINGS",
    "EQUAL",
    "LAYERTWO",
    "IQLUSION",
    "UNDERGRUUND",
    "DESPARATLY",
    "UPPERLEFTHANDCORNER",
    "MAGNETICFIELD",
    "PALIMPSEST",
    "ABSCISSA",
    "KRYPTOS",
    "EAST",
    "BERLIN",
    "CLOCK",
]

UNKNOWN_BLOCKS: list[tuple[int, int]] = [(0, 21), (34, 63), (74, 97)]
UNKNOWN_INDICES: list[int] = [i for a, b in UNKNOWN_BLOCKS for i in range(a, b)]
assert len(UNKNOWN_INDICES) == 73


def find_work_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    base = Path(local_app) / "Temp" if local_app else Path(tempfile.gettempdir())
    wd = base / "k4_h281_double_trans_sculpture_rk"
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
    return np.log(pi), np.log(trans), passages


# ── Permutations (`out[map[u]] = in[u]`) and RK Models ──

def build_col_stage_map(n: int, w: int, pi: list[int], is_inv: bool) -> list[int]:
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


def invert_map(m: list[int]) -> list[int]:
    inv = [0] * len(m)
    for u, v in enumerate(m):
        inv[v] = u
    return inv


def rot90_ragged_map(n: int, w: int, cw: bool) -> list[int]:
    rows = (n + w - 1) // w
    grid: list[list[int | None]] = [[None] * w for _ in range(rows)]
    for u in range(n):
        grid[u // w][u % w] = u
    read_seq: list[int] = []
    if cw:
        for c in range(w):
            for r in range(rows - 1, -1, -1):
                if grid[r][c] is not None:
                    read_seq.append(grid[r][c])  # type: ignore[arg-type]
    else:
        for c in range(w - 1, -1, -1):
            for r in range(rows):
                if grid[r][c] is not None:
                    read_seq.append(grid[r][c])  # type: ignore[arg-type]
    assert len(read_seq) == n
    out = [0] * n
    for out_pos, u in enumerate(read_seq):
        out[u] = out_pos
    return out


def build_thematic_taus() -> list[tuple[str, list[int]]]:
    """Build deduplicated non-identity 97-char permutations `map_u_to_v` (`out[v] = in[u]`)."""
    identity = tuple(range(97))
    seen: dict[tuple[int, ...], str] = {}

    words = list(dict.fromkeys([*EXTRA_INSTRUCTION_WORDS, *THEMATIC_WORDS]))
    for word in words:
        clean = "".join(ch for ch in word.upper() if "A" <= ch <= "Z")
        w = len(clean)
        if not (3 <= w <= 16):
            continue
        pi = [idx for idx, _ in sorted(enumerate(clean), key=lambda x: (x[1], x[0]))]
        for is_inv, d_lbl in ((False, "fwd"), (True, "inv")):
            mp = tuple(build_col_stage_map(97, w, pi, is_inv))
            if mp != identity and mp not in seen:
                seen[mp] = f"col_{clean}_{d_lbl}"

    for w in (7, 8, 9, 10, 12, 14, 16, 24, 31):
        for cw, r_lbl in ((True, "cw"), (False, "ccw")):
            m_fwd = rot90_ragged_map(97, w, cw)
            m_inv = invert_map(m_fwd)
            for mp_l, d_lbl in ((m_fwd, "fwd"), (m_inv, "inv")):
                mp = tuple(mp_l)
                if mp != identity and mp not in seen:
                    seen[mp] = f"k3rot_w{w}_{r_lbl}_{d_lbl}"

    return [(name, list(mp)) for mp, name in seen.items()]


def collect_primary_sculpture_streams() -> list[tuple[str, int, str]]:
    """Return list of `(stream_name, stride, uppercase_alpha_text)` with length >= 97."""
    streams: list[tuple[str, int, str]] = []

    # 1. Sculpture 7 streams
    sc_dir = ROOT / "experiments" / "sculpture_text_rk" / "streams"
    for name in [
        "left_rows",
        "left_cols",
        "right_rows",
        "right_cols",
        "screen_rows",
        "k123_pt_carved",
        "k123_pt_intended",
    ]:
        txt = (sc_dir / f"{name}.alpha").read_text(encoding="ascii").strip()
        streams.append((f"sculpture/{name}", 1, txt))

    # 2. K0 Morse 5 variants (already 2x concatenated in streams/*.alpha for circular windows)
    k0_dir = ROOT / "experiments" / "k0_morse_exact" / "streams"
    for name in [
        "k0_with_e_actual",
        "k0_with_e_wilson",
        "k0_core_no_e",
        "k0_corrected_en",
        "k0_yr_variant",
    ]:
        txt = (k0_dir / f"{name}.alpha").read_text(encoding="ascii").strip()
        streams.append((f"k0_morse/{name}", 1, txt))

    # 3. Right tableau direct & mirror overlays (blank A..Z = 52 keys, stride 97)
    cells = [(25, c) for c in range(28, 32)] + [(r, c) for r in (26, 27, 28) for c in range(1, 32)]
    ov_keys = []
    for flip_c in (False, True):
        base = "".join(TABLEAU_ROWS[r - 1][(32 - c if flip_c else c) - 1] for r, c in cells)
        for ch in STD_ALPHABET:
            ov_keys.append(base.replace(" ", ch))
    streams.append(("tableau_overlay/same_and_mirror_52", 97, "".join(ov_keys)))

    # 4. K1-K3 word extractions (streams with length >= 97)
    for k, v in sorted(build_k123_word_streams().items()):
        clean = "".join(ch for ch in v.upper() if "A" <= ch <= "Z")
        if len(clean) >= 97:
            streams.append((f"k123_words/{k}", 1, clean))

    return streams


def parse_model_label(label: str) -> dict[str, Any]:
    m = re.match(r"^C:(STD|KRY)_P:([+-])(STD|KRY)_K:([+-])(STD|KRY)_d(\d+)$", label)
    assert m, f"bad model label: {label}"
    ac_s, sp_s, ap_s, sk_s, ak_s, d_s = m.groups()
    amap = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
    ac_a, ap_a, ak_a = amap[ac_s], amap[ap_s], amap[ak_s]
    return {
        "label": label,
        "ac_a": ac_a,
        "ap_a": ap_a,
        "ak_a": ak_a,
        "rc": {ch: i for i, ch in enumerate(ac_a)},
        "rp": {ch: i for i, ch in enumerate(ap_a)},
        "rk": {ch: i for i, ch in enumerate(ak_a)},
        "sp": 1 if sp_s == "+" else -1,
        "sk": 1 if sk_s == "+" else -1,
        "d": int(d_s),
    }


def build_all_20_model_labels() -> list[str]:
    combos = [("STD", "STD", "STD"), ("KRY", "KRY", "KRY"), ("KRY", "STD", "STD"), ("KRY", "STD", "KRY"), ("STD", "KRY", "STD")]
    labels = []
    for ac, ap, ak in combos:
        for sp in ("+", "-"):
            for sk in ("+", "-"):
                labels.append(f"C:{ac}_P:{sp}{ap}_K:{sk}{ak}_d0")
    assert len(labels) == 20
    return labels


def apply_map_str(text: str, mp: list[int]) -> str:
    out = [""] * len(text)
    for u, ch in enumerate(text):
        out[mp[u]] = ch
    return "".join(out)


def rk_enc_str(x_str: str, key_str: str, mdl: dict[str, Any]) -> str:
    ac_a, rp, rk, sp, sk, d = mdl["ac_a"], mdl["rp"], mdl["rk"], mdl["sp"], mdl["sk"], mdl["d"]
    return "".join(ac_a[(sp * rp[p] + sk * rk[k] + d) % 26] for p, k in zip(x_str, key_str))


def rk_dec_str(y_str: str, key_str: str, mdl: dict[str, Any]) -> str:
    rc, ap_a, rk, sp, sk, d = mdl["rc"], mdl["ap_a"], mdl["rk"], mdl["sp"], mdl["sk"], mdl["d"]
    return "".join(ap_a[(sp * (rc[c] - sk * rk[k] - d)) % 26] for c, k in zip(y_str, key_str))


def encrypt_pattern_97(
    pt: str,
    pattern: str,
    tau_map: list[int],
    sigma_w: int,
    sigma_dir: str,
    sigma_pi: list[int],
    key_win_raw: str,
    key_orient: str,
    model_label: str,
) -> str:
    key_s = key_win_raw if key_orient == "fwd" else key_win_raw[::-1]
    mdl = parse_model_label(model_label)
    sig_map = build_col_stage_map(97, sigma_w, sigma_pi, sigma_dir == "inv")

    if pattern == "RK_tau_sigma":
        return apply_map_str(apply_map_str(rk_enc_str(pt, key_s, mdl), tau_map), sig_map)
    elif pattern == "RK_sigma_tau":
        return apply_map_str(apply_map_str(rk_enc_str(pt, key_s, mdl), sig_map), tau_map)
    elif pattern == "tau_RK_sigma":
        return apply_map_str(rk_enc_str(apply_map_str(pt, tau_map), key_s, mdl), sig_map)
    elif pattern == "sigma_RK_tau":
        return apply_map_str(rk_enc_str(apply_map_str(pt, sig_map), key_s, mdl), tau_map)
    elif pattern == "tau_sigma_RK":
        return rk_enc_str(apply_map_str(apply_map_str(pt, tau_map), sig_map), key_s, mdl)
    elif pattern == "sigma_tau_RK":
        return rk_enc_str(apply_map_str(apply_map_str(pt, sig_map), tau_map), key_s, mdl)
    else:
        raise ValueError(pattern)


def decrypt_pattern_97(
    ct: str,
    pattern: str,
    tau_map: list[int],
    sigma_w: int,
    sigma_dir: str,
    sigma_pi: list[int],
    key_win_raw: str,
    key_orient: str,
    model_label: str,
) -> str:
    key_s = key_win_raw if key_orient == "fwd" else key_win_raw[::-1]
    mdl = parse_model_label(model_label)
    sig_map = build_col_stage_map(97, sigma_w, sigma_pi, sigma_dir == "inv")
    tau_inv = invert_map(tau_map)
    sig_inv = invert_map(sig_map)

    if pattern == "RK_tau_sigma":
        return rk_dec_str(apply_map_str(apply_map_str(ct, sig_inv), tau_inv), key_s, mdl)
    elif pattern == "RK_sigma_tau":
        return rk_dec_str(apply_map_str(apply_map_str(ct, tau_inv), sig_inv), key_s, mdl)
    elif pattern == "tau_RK_sigma":
        return apply_map_str(rk_dec_str(apply_map_str(ct, sig_inv), key_s, mdl), tau_inv)
    elif pattern == "sigma_RK_tau":
        return apply_map_str(rk_dec_str(apply_map_str(ct, tau_inv), key_s, mdl), sig_inv)
    elif pattern == "tau_sigma_RK":
        return apply_map_str(apply_map_str(rk_dec_str(ct, key_s, mdl), sig_inv), tau_inv)
    elif pattern == "sigma_tau_RK":
        return apply_map_str(apply_map_str(rk_dec_str(ct, key_s, mdl), tau_inv), sig_inv)
    else:
        raise ValueError(pattern)


def score_unknown_73_bigram(pt_97: str, log_pi: np.ndarray, log_trans: np.ndarray) -> float:
    total = 0.0
    for start, end in UNKNOWN_BLOCKS:
        prev_idx: int | None = None
        for pos in range(start, end):
            cur_idx = ord(pt_97[pos]) - ord("A")
            total += float(log_pi[cur_idx]) if prev_idx is None else float(log_trans[prev_idx, cur_idx])
            prev_idx = cur_idx
    return total


def sample_valid_window(rng: random.Random, streams: list[tuple[str, int, str]]) -> tuple[str, int, str]:
    name, stride, txt = rng.choice(streams)
    valid_offs = list(range(0, len(txt) - 96, stride))
    off = rng.choice(valid_offs)
    return name, off, txt[off : off + 97]


def run_scanner(
    scanner_exe: Path,
    streams_file: Path,
    taus_file: Path,
    targets_file: Path,
    out_file: Path,
    cribs_arg: str,
    max_w: int,
) -> dict[str, Any]:
    subprocess.run(
        [
            str(scanner_exe),
            "--streams",
            str(streams_file),
            "--taus",
            str(taus_file),
            "--targets",
            str(targets_file),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--cribs",
            cribs_arg,
            "--max-w",
            str(max_w),
            "--threads",
            str(THREADS),
            "--max-hits",
            "4096",
            "--out",
            str(out_file),
        ],
        check=True,
    )
    return json.loads(out_file.read_text(encoding="utf-8"))


def main() -> None:
    t_all = time.time()
    work_dir = find_work_dir()
    print(f"[1/5] Compiling H281 Rust double-transposition x sculpture-RK scanner in {work_dir} ...", flush=True)
    scanner_exe = work_dir / "h281_scanner.exe"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-C",
            "target-cpu=native",
            str(HERE / "scanner.rs"),
            "-o",
            str(scanner_exe),
        ],
        check=True,
    )

    log_pi, log_trans, passages = load_disjoint_english_and_lm()
    streams = collect_primary_sculpture_streams()
    taus = build_thematic_taus()
    tau_dict = dict(taus)
    stream_dict = {name: txt for name, _st, txt in streams}
    model_labels = build_all_20_model_labels()

    streams_file = work_dir / "streams.tsv"
    streams_file.write_text(
        "".join(f"{name}\t{stride}\t{txt}\n" for name, stride, txt in streams),
        encoding="utf-8",
    )
    taus_file = work_dir / "taus.tsv"
    taus_file.write_text(
        "".join(f"{name}\t{','.join(map(str, mp))}\n" for name, mp in taus),
        encoding="utf-8",
    )
    print(f"      Prepared {len(streams)} primary sculpture streams and {len(taus)} unique fixed taus.", flush=True)

    all_patterns = [
        "RK_tau_sigma",
        "RK_sigma_tau",
        "tau_RK_sigma",
        "sigma_RK_tau",
        "tau_sigma_RK",
        "sigma_tau_RK",
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 1: Split-Crib Holdout (Train ONLY on 22..34 EASTNORTHEAST, w = 2..8)
    # ─────────────────────────────────────────────────────────────────────────
    print("[2/5] Running Stage 1 split-crib holdout scan (w = 2..8, 17 targets)...", flush=True)
    rng1 = random.Random(SEED_STAGE1)
    s1_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s1_pos_truths: list[dict[str, Any]] = []

    for idx in range(N_STAGE1_POS):
        pat = all_patterns[idx % len(all_patterns)]
        tau_name, tau_map = rng1.choice(taus)
        sig_w = rng1.choice([5, 6, 7, 8])
        sig_dir = rng1.choice(["fwd", "inv"])
        sig_pi = list(range(sig_w))
        rng1.shuffle(sig_pi)
        st_name, win_off, key_raw = sample_valid_window(rng1, streams)
        ko = rng1.choice(["fwd", "rev"])
        mlbl = rng1.choice(model_labels)
        pt_true = passages[idx]
        ct_syn = encrypt_pattern_97(
            pt_true, pat, tau_map, sig_w, sig_dir, sig_pi, key_raw, ko, mlbl
        )
        assert (
            decrypt_pattern_97(ct_syn, pat, tau_map, sig_w, sig_dir, sig_pi, key_raw, ko, mlbl)
            == pt_true
        )
        tag = f"s1_pos_{idx}"
        s1_targets.append((tag, ct_syn))
        s1_pos_truths.append(
            {
                "tag": tag,
                "pattern": pat,
                "tau_name": tau_name,
                "sigma_w": sig_w,
                "sigma_dir": sig_dir,
                "sigma_pi": sig_pi,
                "stream_name": st_name,
                "win_offset": win_off,
                "key_orient": ko,
                "model_label": mlbl,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_STAGE1_SHUF):
        sh = list(K4_CIPHERTEXT)
        random.Random(SEED_STAGE1 + 500 + s).shuffle(sh)
        s1_targets.append((f"s1_shuf_{s}", "".join(sh)))

    s1_targets_file = work_dir / "s1_targets.tsv"
    s1_targets_file.write_text(
        "".join(f"{t}\t{c}\n" for t, c in s1_targets), encoding="utf-8"
    )
    s1_out_file = work_dir / "s1_out.json"
    s1_raw = run_scanner(
        scanner_exe,
        streams_file,
        taus_file,
        s1_targets_file,
        s1_out_file,
        f"21:{CRIBS[21]}",
        8,
    )
    print(
        f"      Stage 1 done in {s1_raw['elapsed_sec']:.2f}s "
        f"(scattered Phi oracle {s1_raw['oracle_scattered_phi_w2_5']['passed']}/{s1_raw['oracle_scattered_phi_w2_5']['total']} PASS).",
        flush=True,
    )

    s1_hits_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s1_targets}
    for h in s1_raw["hits"]:
        s1_hits_by_tag[h["target_tag"]].append(h)
    s1_ct_map = dict(s1_targets)

    def eval_s1(tag: str) -> dict[str, Any]:
        ct_s = s1_ct_map[tag]
        hits = s1_hits_by_tag[tag]
        if not hits:
            return {
                "tag": tag,
                "abstained": True,
                "hit_count": 0,
                "heldout_bc_matches": 0,
                "heldout_bc_total": 11,
                "selected_candidate": None,
            }
        best_key = None
        best_cand = None
        for idx_h, h in enumerate(hits):
            key_raw = stream_dict[h["stream_name"]][h["win_offset"] : h["win_offset"] + 97]
            pt_rec = decrypt_pattern_97(
                ct_s,
                h["pattern"],
                tau_dict[h["tau_name"]],
                h["sigma_w"],
                h["sigma_dir"],
                h["sigma_pi"],
                key_raw,
                h["key_orient"],
                h["model_label"],
            )
            assert pt_rec[21:34] == CRIBS[21]
            assert (
                encrypt_pattern_97(
                    pt_rec,
                    h["pattern"],
                    tau_dict[h["tau_name"]],
                    h["sigma_w"],
                    h["sigma_dir"],
                    h["sigma_pi"],
                    key_raw,
                    h["key_orient"],
                    h["model_label"],
                )
                == ct_s
            )
            sc73 = score_unknown_73_bigram(pt_rec, log_pi, log_trans)
            rk = (round(sc73, 9), -h["sigma_w"], -idx_h)
            if best_key is None or rk > best_key:
                best_key = rk
                best_cand = {
                    **h,
                    "key_window_97": key_raw,
                    "unknown_73_bigram_ll": round(sc73, 6),
                    "predicted_bc_11": pt_rec[63:74],
                    "pt_97": pt_rec,
                }
        assert best_cand is not None
        bc_m = sum(1 for a, b in zip(best_cand["predicted_bc_11"], CRIBS[63]) if a == b)
        return {
            "tag": tag,
            "abstained": False,
            "hit_count": len(hits),
            "heldout_bc_matches": bc_m,
            "heldout_bc_total": 11,
            "selected_candidate": best_cand,
        }

    s1_k4 = eval_s1("k4")
    s1_pos_evals = []
    for tr in s1_pos_truths:
        ev = eval_s1(tr["tag"])
        unk_m = 0
        if ev["selected_candidate"] is not None:
            p97 = ev["selected_candidate"]["pt_97"]
            unk_m = sum(1 for u in UNKNOWN_INDICES if p97[u] == tr["pt_true"][u])
        ev["unknown_73_exact_matches"] = unk_m
        ev["ct_syn"] = tr["ct_syn"]
        ev["planted_summary"] = {
            k: tr[k]
            for k in ("pattern", "tau_name", "sigma_w", "sigma_dir", "stream_name", "win_offset", "key_orient", "model_label")
        }
        s1_pos_evals.append(ev)
    s1_shuf_evals = [eval_s1(f"s1_shuf_{s}") for s in range(N_STAGE1_SHUF)]

    print(
        f"      Stage 1 summary -> K4 held-out BC: {s1_k4['heldout_bc_matches']}/11 (hits={s1_k4['hit_count']}), "
        f"Positives >=8/11: {sum(1 for e in s1_pos_evals if e['heldout_bc_matches'] >= 8)}/{N_STAGE1_POS} "
        f"(11/11: {sum(1 for e in s1_pos_evals if e['heldout_bc_matches'] == 11)}/{N_STAGE1_POS}), "
        f"Shuffles max BC: {max(e['heldout_bc_matches'] for e in s1_shuf_evals)}/11",
        flush=True,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STAGE 2: Full 24-Crib Exact Scan (w = 2..14 up to 14! = 87.18B, all 6 patterns)
    # ─────────────────────────────────────────────────────────────────────────
    print("[3/5] Running Stage 2 full 24-crib exact scan (w = 2..14, 12 targets)...", flush=True)
    rng2 = random.Random(SEED_STAGE2)
    s2_targets: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    s2_pos_truths: list[dict[str, Any]] = []

    s2_widths = [7, 8, 10, 11, 13, 14]
    for idx in range(N_STAGE2_POS):
        pat = all_patterns[idx]
        tau_name, tau_map = rng2.choice(taus)
        sig_w = s2_widths[idx]
        sig_dir = "fwd" if idx % 2 == 0 else "inv"
        sig_pi = list(range(sig_w))
        rng2.shuffle(sig_pi)
        st_name, win_off, key_raw = sample_valid_window(rng2, streams)
        ko = "fwd" if idx % 2 == 1 else "rev"
        mlbl = rng2.choice(model_labels)
        pt_true = passages[14 + idx]
        ct_syn = encrypt_pattern_97(
            pt_true, pat, tau_map, sig_w, sig_dir, sig_pi, key_raw, ko, mlbl
        )
        tag = f"s2_pos_{idx}"
        s2_targets.append((tag, ct_syn))
        s2_pos_truths.append(
            {
                "tag": tag,
                "pattern": pat,
                "tau_name": tau_name,
                "sigma_w": sig_w,
                "sigma_dir": sig_dir,
                "sigma_pi": sig_pi,
                "stream_name": st_name,
                "win_offset": win_off,
                "key_orient": ko,
                "model_label": mlbl,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_STAGE2_SHUF):
        sh = list(K4_CIPHERTEXT)
        random.Random(SEED_STAGE2 + 900 + s).shuffle(sh)
        s2_targets.append((f"s2_shuf_{s}", "".join(sh)))

    s2_targets_file = work_dir / "s2_targets.tsv"
    s2_targets_file.write_text(
        "".join(f"{t}\t{c}\n" for t, c in s2_targets), encoding="utf-8"
    )
    s2_out_file = work_dir / "s2_out.json"
    cribs_24_arg = ",".join(f"{pos}:{word}" for pos, word in sorted(CRIBS.items()))
    s2_raw = run_scanner(
        scanner_exe,
        streams_file,
        taus_file,
        s2_targets_file,
        s2_out_file,
        cribs_24_arg,
        14,
    )
    print(f"      Stage 2 completed in {s2_raw['elapsed_sec']:.2f}s!", flush=True)

    print("[4/5] Auditing all Stage 2 hits with independent 97-char re-encryption...", flush=True)
    s2_hits_by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t, _ in s2_targets}
    for h in s2_raw["hits"]:
        s2_hits_by_tag[h["target_tag"]].append(h)
    s2_ct_map = dict(s2_targets)

    def enrich_hits(tag: str) -> list[dict[str, Any]]:
        ct_s = s2_ct_map[tag]
        out = []
        for h in s2_hits_by_tag[tag]:
            key_raw = stream_dict[h["stream_name"]][h["win_offset"] : h["win_offset"] + 97]
            pt_rec = decrypt_pattern_97(
                ct_s,
                h["pattern"],
                tau_dict[h["tau_name"]],
                h["sigma_w"],
                h["sigma_dir"],
                h["sigma_pi"],
                key_raw,
                h["key_orient"],
                h["model_label"],
            )
            assert check_cribs(pt_rec) == (24, 24)
            assert (
                encrypt_pattern_97(
                    pt_rec,
                    h["pattern"],
                    tau_dict[h["tau_name"]],
                    h["sigma_w"],
                    h["sigma_dir"],
                    h["sigma_pi"],
                    key_raw,
                    h["key_orient"],
                    h["model_label"],
                )
                == ct_s
            )
            out.append({**h, "key_window_97": key_raw, "pt_97": pt_rec})
        return out

    k4_s2_hits = enrich_hits("k4")
    s2_pos_audits = []
    for tr in s2_pos_truths:
        ehits = enrich_hits(tr["tag"])
        assert len(ehits) >= 1, f"Missed Stage 2 positive {tr['tag']}!"
        best_h = ehits[0]
        for h in ehits:
            if (
                h["pattern"] == tr["pattern"]
                and h["tau_name"] == tr["tau_name"]
                and h["sigma_w"] == tr["sigma_w"]
                and h["sigma_dir"] == tr["sigma_dir"]
                and h["stream_name"] == tr["stream_name"]
                and h["win_offset"] == tr["win_offset"]
            ):
                best_h = h
                break
        unk_matches = sum(1 for u in UNKNOWN_INDICES if best_h["pt_97"][u] == tr["pt_true"][u])
        s2_pos_audits.append(
            {
                "tag": tr["tag"],
                "planted": {
                    k: tr[k]
                    for k in ("pattern", "tau_name", "sigma_w", "sigma_dir", "stream_name", "win_offset", "key_orient", "model_label")
                },
                "hit_count": len(ehits),
                "recovered_hit": best_h,
                "unknown_73_exact_matches": unk_matches,
                "ct_syn": tr["ct_syn"],
                "independent_97char_reencryption_verified": True,
            }
        )

    s2_shuf_audits = []
    for s in range(N_STAGE2_SHUF):
        tag = f"s2_shuf_{s}"
        ehits = enrich_hits(tag)
        s2_shuf_audits.append({"tag": tag, "hit_count": len(ehits), "hits": ehits})

    print("[5/5] Writing results.json ...", flush=True)
    payload = {
        "experiment_id": "H281",
        "title": (
            "彫刻・タブロー・K0モールス全一次資料 Running Key × 二重転置"
            "（中間サンドイッチ層を含む全3層 × テーマ・K3転置 × 任意幅2〜14全列順）厳密検証"
        ),
        "newly_confirmed_k4_chars": 0 if not k4_s2_hits else 73,
        "oracle_scattered_phi_w2_5": s2_raw["oracle_scattered_phi_w2_5"],
        "scope_counts": {
            "primary_streams": len(streams),
            "directed_windows": s2_raw["directed_windows"],
            "substitution_models": s2_raw["models_tested"],
            "unique_fixed_taus": len(taus),
            "stage1_max_w": 8,
            "stage1_width_dir_evals_per_target": int(s1_raw["width_dir_evals_per_target"]),
            "stage2_max_w": 14,
            "stage2_width_dir_evals_per_target": int(s2_raw["width_dir_evals_per_target"]),
        },
        "compute": {
            "threads": THREADS,
            "stage1_elapsed_sec": round(s1_raw["elapsed_sec"], 3),
            "stage2_elapsed_sec": round(s2_raw["elapsed_sec"], 3),
            "total_wall_sec": round(time.time() - t_all, 3),
        },
        "stage1_split_crib_holdout": {
            "train_crib": "22..34 EASTNORTHEAST (13 chars)",
            "heldout_test_crib": "64..74 BERLINCLOCK (11 chars, untouched in search, scoring & tie-break)",
            "real_k4": s1_k4,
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
            "real_k4_hit_count": len(k4_s2_hits),
            "real_k4_hits": k4_s2_hits,
            "blinded_positive_controls_summary": {
                "count": N_STAGE2_POS,
                "recovered": len(s2_pos_audits),
                "full_73_of_73_recovered": sum(
                    1 for a in s2_pos_audits if a["unknown_73_exact_matches"] == 73
                ),
                "mean_unknown_73_matches": round(
                    sum(a["unknown_73_exact_matches"] for a in s2_pos_audits) / N_STAGE2_POS, 2
                ),
            },
            "blinded_positive_controls": s2_pos_audits,
            "negative_shuffle_controls_summary": {
                "count": N_STAGE2_SHUF,
                "shuffles_with_any_hit": sum(1 for a in s2_shuf_audits if a["hit_count"] > 0),
                "total_hits": sum(a["hit_count"] for a in s2_shuf_audits),
            },
            "negative_shuffle_controls": s2_shuf_audits,
        },
    }

    # Embed tau maps only for taus actually referenced by hits so `verify.py` is 100% self-contained
    referenced_taus = set()
    for item in [*s1_pos_evals, *s1_shuf_evals, s1_k4]:
        if item["selected_candidate"] is not None:
            referenced_taus.add(item["selected_candidate"]["tau_name"])
    for h in k4_s2_hits:
        referenced_taus.add(h["tau_name"])
    for a in s2_pos_audits:
        referenced_taus.add(a["recovered_hit"]["tau_name"])
    for sh in s2_shuf_audits:
        for h in sh["hits"]:
            referenced_taus.add(h["tau_name"])
    payload["referenced_tau_maps"] = {tn: tau_dict[tn] for tn in sorted(referenced_taus)}

    (HERE / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"H281 Done! Real K4 Stage 2 hits={len(k4_s2_hits)}, Positives={len(s2_pos_audits)}/{N_STAGE2_POS}, "
        f"Shuffles={sum(a['hit_count'] for a in s2_shuf_audits)}, wall={payload['compute']['total_wall_sec']}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
