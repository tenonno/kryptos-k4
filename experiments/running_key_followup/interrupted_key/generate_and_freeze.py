"""Freeze unseen-author multi-restart shared-key benchmark under
experiments/running_key_followup/interrupted_key/ BEFORE any inference or K4 replay.

24 independent unseen work-clusters x 7 matched blind conditions = 168 trials:
  1. per_0reset       : 0-restart periodic English key (p in {6,8,10,11})
  2. per_1reset       : 1 strictly observable restart (phi != p-1) of same shared key
  3. per_4reset       : 4 strictly observable restarts of same shared key
  4. per_1ct_sub      : 0-restart periodic key + 1 CT substitution outside BC (1 error vs 1 reset!)
  5. key_switch_1break: switching to a NEW unrelated periodic key at 1 breakpoint (not a phase reset!)
  6. external_rk      : external English running key (including expedition_nav & technical_inst hard negatives!)
  7. null_shuffle     : matched ciphertext-composition shuffle of external_rk

Public file exposes ONLY (trial_id, ciphertext_97, bc_11). Truth & ENE held separate.
Max threads: 1 (deterministic).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "audit"
REG_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "register"
ID_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "identification"
INT_DIR = Path(__file__).resolve().parent
DATASET_DIR = INT_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))
from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET

MASTER_SEED = 0x20261207107E2201
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
PERIODS = [6, 8, 10, 11]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encrypt_char(p_ch: str, k_ch: str, alphabet: str, mode: str) -> str:
    idx = {c: i for i, c in enumerate(alphabet)}
    p, k = idx[p_ch], idx[k_ch]
    if mode == "vigenere":
        c = (p + k) % 26
    elif mode == "beaufort":
        c = (k - p) % 26
    elif mode == "variant":
        c = (p - k) % 26
    else:
        raise ValueError(mode)
    return alphabet[c]


def encrypt_with_observable_restarts(pt: str, key_p: str, n_restarts: int, alphabet: str, mode: str, rng: random.Random) -> tuple[str, list[int]]:
    """Plant exactly `n_restarts` strictly OBSERVABLE restarts (phi != p-1 at restart point,
    outside BC interior 64..73) and return (ciphertext, exact_restart_positions).
    """
    p = len(key_p)
    N = len(pt)
    bc_int = set(range(64, 74))

    # Choose candidate restart positions well-spaced outside BC interior
    if n_restarts == 0:
        r_pos: list[int] = []
    else:
        # Greedily sample valid observable restart positions
        for _ in range(200):
            cand = sorted(rng.sample([i for i in range(4, N - 3) if i not in bc_int], n_restarts))
            # Check spacing >= 4 and every restart is strictly observable (phi_prev != p-1)
            if any(cand[j + 1] - cand[j] < 4 for j in range(len(cand) - 1)):
                continue
            phi = 0
            ok = True
            cset = set(cand)
            for i in range(1, N):
                if i in cset:
                    if phi == p - 1:
                        ok = False
                        break
                    phi = 0
                else:
                    phi = (phi + 1) % p
            if ok:
                r_pos = cand
                break
        else:
            raise RuntimeError("Could not sample observable restart positions")

    rset = set(r_pos)
    out = []
    phi = 0
    for i, p_ch in enumerate(pt):
        if i > 0:
            if i in rset:
                assert phi != p - 1
                phi = 0
            else:
                phi = (phi + 1) % p
        out.append(encrypt_char(p_ch, key_p[phi], alphabet, mode))
    return "".join(out), r_pos


def main() -> None:
    audit_man = json.loads((AUDIT_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    reg_man = json.loads((REG_DIR / "corpus_manifest.json").read_text(encoding="utf-8"))
    pt_books = audit_man["test_pt"][:24]
    key_books = audit_man["test_key"][:24]
    # Hard-negative non-literary register books for external_rk (1/3 exp, 1/3 tech, 1/3 lit)
    exp_books = reg_man["registers"]["expedition_nav"]["test"][:8]
    tech_books = reg_man["registers"]["technical_inst"]["test"][:8]

    rng = random.Random(MASTER_SEED)
    trials: list[dict[str, Any]] = []

    for ci in range(24):
        pw, kw_b = pt_books[ci], key_books[ci]
        pt_txt = Path(pw["alpha_path"]).read_text(encoding="ascii")
        k_txt = Path(kw_b["alpha_path"]).read_text(encoding="ascii")

        # Fresh 42% offset (disjoint from all prior benchmarks)
        pt_off = int(len(pt_txt) * 0.42) + rng.randint(0, 1200)
        k_off = int(len(k_txt) * 0.42) + rng.randint(0, 1200)
        pt97 = pt_txt[pt_off : pt_off + 97]
        key97 = k_txt[k_off : k_off + 97]
        bc11, ene13 = pt97[63:74], pt97[21:34]

        alpha_name, mode = BASE_CONFIGS[ci % len(BASE_CONFIGS)]
        alphabet = ALPHABETS[alpha_name]
        p = PERIODS[ci % len(PERIODS)]
        key_p = key97[:p]
        key_p2 = key97[30 : 30 + p]  # unrelated second key for key_switch_1break

        common = {
            "work_cluster_id": ci,
            "pt_pg_id": pw["pg_id"],
            "pt_author": pw["author"],
            "key_pg_id": kw_b["pg_id"],
            "key_author": kw_b["author"],
            "alphabet": alpha_name,
            "mode": mode,
            "period": p,
            "bc_11": bc11,
            "ene_13": ene13,
        }

        # 1. per_0reset
        ct_0, rp0 = encrypt_with_observable_restarts(pt97, key_p, 0, alphabet, mode, rng)
        trials.append({**common, "condition": "per_0reset", "n_obs_restarts": 0, "restart_positions": rp0, "ciphertext_97": ct_0})

        # 2. per_1reset
        ct_1, rp1 = encrypt_with_observable_restarts(pt97, key_p, 1, alphabet, mode, rng)
        trials.append({**common, "condition": "per_1reset", "n_obs_restarts": 1, "restart_positions": rp1, "ciphertext_97": ct_1})

        # 3. per_4reset
        ct_4, rp4 = encrypt_with_observable_restarts(pt97, key_p, 4, alphabet, mode, rng)
        trials.append({**common, "condition": "per_4reset", "n_obs_restarts": 4, "restart_positions": rp4, "ciphertext_97": ct_4})

        # 4. per_1ct_sub (0 restarts, 1 CT substitution outside BC)
        e_pos = rng.choice([i for i in range(97) if not (63 <= i < 74)])
        c_alt = rng.choice([c for c in STD_ALPHABET if c != ct_0[e_pos]])
        ct_sub = ct_0[:e_pos] + c_alt + ct_0[e_pos + 1 :]
        trials.append({**common, "condition": "per_1ct_sub", "n_obs_restarts": 0, "error_pos": e_pos, "ciphertext_97": ct_sub})

        # 5. key_switch_1break (switch from unrelated key_p2 to key_p at breakpoint b in 25..55)
        b_sw = rng.randint(25, 55)
        ct_sw = "".join(
            encrypt_char(pt97[i], key_p2[i % p] if i < b_sw else key_p[(i - b_sw) % p], alphabet, mode)
            for i in range(97)
        )
        trials.append({**common, "condition": "key_switch_1break", "switch_pos": b_sw, "ciphertext_97": ct_sw})

        # 6. external_rk (1/3 literary, 1/3 expedition_nav, 1/3 technical_inst hard negatives!)
        if ci < 8:
            rk_src, rk_reg = key97, "literary"
        elif ci < 16:
            eb = Path(exp_books[ci - 8]["alpha_path"]).read_text(encoding="ascii")
            off_e = int(len(eb) * 0.45) + rng.randint(0, 1000)
            rk_src, rk_reg = eb[off_e : off_e + 97], "expedition_nav"
        else:
            tb = Path(tech_books[ci - 16]["alpha_path"]).read_text(encoding="ascii")
            off_t = int(len(tb) * 0.45) + rng.randint(0, 1000)
            rk_src, rk_reg = tb[off_t : off_t + 97], "technical_inst"
        ct_rk = "".join(encrypt_char(pt97[i], rk_src[i], alphabet, mode) for i in range(97))
        trials.append({**common, "condition": "external_rk", "rk_register": rk_reg, "period": None, "ciphertext_97": ct_rk})

        # 7. null_shuffle
        sh = list(ct_rk)
        rng.shuffle(sh)
        trials.append({**common, "condition": "null_shuffle", "period": None, "ciphertext_97": "".join(sh)})

    rng.shuffle(trials)
    pub_lines = ["trial_id\tciphertext_97\tbc_11"]
    tr_recs = []
    for i, t in enumerate(trials):
        tid = f"ik_{i:03d}"
        pub_lines.append(f"{tid}\t{t['ciphertext_97']}\t{t['bc_11']}")
        tr_recs.append({"trial_id": tid, **t})

    p_pub = DATASET_DIR / "public_bc_only.tsv"
    p_tr = DATASET_DIR / "truth.json"
    p_pub.write_text("\n".join(pub_lines) + "\n", encoding="utf-8")
    p_tr.write_text(json.dumps(tr_recs, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "predeclared_models": {
            "tableaux_6": [f"{a}/{m}" for a, m in BASE_CONFIGS],
            "H_RK": "External Markov-1 English running key (6 tableaux)",
            "H_PER_clean": "0-restart periodic key p in 5..11 (6 x 7 = 42 models)",
            "H_MULTIRESET_anchored": "Exact sparse-hazard multi-restart HMM (r_max=4, lam=0.04, phi_0=0, p in 5..11)",
            "H_MULTIRESET_free": "Exact sparse-hazard multi-restart HMM (r_max=4, lam=0.04, free phi_0, p in 5..11)",
            "H_PHYS_ROW": "Fixed K4 physical 4x31 row boundaries {4, 35, 66} (2^3=8 subsets, p in 5..8)",
            "H_NULL": "Uniform random key (-97 ln 26 nats)",
        },
        "total_trials": len(tr_recs),
        "k4_shuffles": 30,
        "frozen_hashes_sha256": {
            "interrupted_models_py": sha256_file(INT_DIR / "interrupted_models.py"),
            "lm_bigram_npz": sha256_file(ID_DIR / "lm_bigram.npz"),
            "public_bc_only_tsv": sha256_file(p_pub),
            "truth_json": sha256_file(p_tr),
        },
    }
    proto_path = INT_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen {len(tr_recs)} anonymous trials across 24 unseen work-clusters.")
    print(f"Protocol SHA-256: {sha256_file(proto_path)}")


if __name__ == "__main__":
    main()
