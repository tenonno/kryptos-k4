"""Independent pure-Python audit of both a positive branch and a zero branch
from experiments/exact_double_columns/results.json (zero code shared with Rust).
"""

from __future__ import annotations

from itertools import permutations
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent


def col_trans_fwd(text: str, w: int, pi: list[int]) -> str:
    """Write row-by-row into w columns, read out columns in order pi."""
    n = len(text)
    cols = [[] for _ in range(w)]
    for i, ch in enumerate(text):
        cols[i % w].append(ch)
    return "".join("".join(cols[c]) for c in pi)


def col_trans_inv(text: str, w: int, pi: list[int]) -> str:
    """Exact inverse of col_trans_fwd: write col-by-col in order pi, read row-by-row."""
    n = len(text)
    q, rem = divmod(n, w)
    cols: list[list[str]] = [[] for _ in range(w)]
    pos = 0
    for c in pi:
        ln = q + 1 if c < rem else q
        cols[c] = list(text[pos : pos + ln])
        pos += ln
    assert pos == n
    out = []
    for i in range(n):
        out.append(cols[i % w][i // w])
    return "".join(out)


def periodic_sub(text: str, key: list[int], alpha: str, mode: int, encrypt: bool) -> str:
    idx = {ch: i for i, ch in enumerate(alpha)}
    p = len(key)
    out = []
    for i, ch in enumerate(text):
        v = idx[ch]
        k = key[i % p]
        if mode == 0:  # Vig
            nv = (v + k) % 26 if encrypt else (v - k) % 26
        else:  # Beau
            nv = (k - v) % 26
        out.append(alpha[nv])
    return "".join(out)


def audit_positive_branch(fix: dict) -> dict:
    alpha = STD_ALPHABET if fix["alpha"] == "STD" else KRYPTOS_ALPHABET
    t_fn = col_trans_inv if fix["is_inv"] else col_trans_fwd
    t_inv = col_trans_fwd if fix["is_inv"] else col_trans_inv

    # 1. Independently re-encrypt planted plaintext in Python and verify exact match with Rust CT
    assert fix["layer"] == "T1_S_T2"
    x = t_fn(fix["pt"], fix["w1"], fix["pi1"])
    y = periodic_sub(x, fix["key"], alpha, fix["mode"], encrypt=True)
    ct_py = t_fn(y, fix["w2"], fix["pi2"])
    assert ct_py == fix["ct"], "Independent Python encryption mismatch!"

    # 2. Independently decrypt using the solver's witness
    w_key = [0 if k == 255 else k for k in fix["witness_key"]]
    y_dec = t_inv(fix["ct"], fix["w2"], fix["witness_pi2"])
    x_dec = periodic_sub(y_dec, w_key, alpha, fix["mode"], encrypt=False)
    pt_dec = t_inv(x_dec, fix["w1"], fix["witness_pi1"])
    crib_matches = sum(1 for pos, ch in CRIB_CHARS.items() if pt_dec[pos] == ch)
    assert crib_matches == 24, f"Witness crib mismatch: {crib_matches}/24"

    # 3. Check BC-only trained forced ENE accuracy on this positive witness
    idx = {ch: i for i, ch in enumerate(alpha)}
    p = fix["p"]
    # Build position maps for witness
    n = len(fix["ct"])
    t1_map = {u: v for v, u in enumerate(
        [int(s) for s in col_trans_inv(" ".join(str(i) for i in range(n)).split(), fix["w1"], fix["witness_pi1"])]
        if False else []
    )}
    # Simpler: directly track index tags
    tags = list(range(n))
    def map_tags(seq, w, pi, is_inv):
        if not is_inv:
            cols = [[] for _ in range(w)]
            for i, val in enumerate(seq):
                cols[i % w].append(val)
            return [val for c in pi for val in cols[c]]
        else:
            q, rem = divmod(len(seq), w)
            cols = [[] for _ in range(w)]
            pos = 0
            for c in pi:
                ln = q + 1 if c < rem else q
                cols[c] = seq[pos : pos + ln]
                pos += ln
            return [cols[i % w][i // w] for i in range(len(seq))]

    after1 = map_tags(tags, fix["w1"], fix["witness_pi1"], fix["is_inv"])
    pos_after1 = {u: v for v, u in enumerate(after1)}
    after2 = map_tags(after1, fix["w2"], fix["witness_pi2"], fix["is_inv"])
    pos_after2 = {u: z for z, u in enumerate(after2)}

    bc_key: dict[int, int] = {}
    for u in range(63, 74):
        res = pos_after1[u] % p
        pv = idx[CRIB_CHARS[u]]
        cv = idx[fix["ct"][pos_after2[u]]]
        k = (cv - pv) % 26 if fix["mode"] == 0 else (cv + pv) % 26
        assert bc_key.setdefault(res, k) == k
    forced_total = 0
    forced_hits = 0
    for u in range(21, 34):
        res = pos_after1[u] % p
        if res in bc_key:
            forced_total += 1
            cv = idx[fix["ct"][pos_after2[u]]]
            k = bc_key[res]
            pv_pred = (cv - k) % 26 if fix["mode"] == 0 else (k - cv) % 26
            if pv_pred == idx[CRIB_CHARS[u]]:
                forced_hits += 1
    assert forced_hits == forced_total and forced_total > 0

    return {
        "positive_fixture_reencrypted_exact": True,
        "witness_crib_matches": crib_matches,
        "bc_trained_forced_ene_hits": forced_hits,
        "bc_trained_forced_ene_denom": forced_total,
    }


def audit_zero_branch_k4() -> dict:
    """Independently brute-force all 8! = 40,320 pi2 for fixed pi1=[0,1,2,3,4] on K4
    under (5, 8), fwd_fwd, T1_S_T2, STD, Vig, p=2 and p=7."""
    n = len(K4_CIPHERTEXT)
    ct_idx = [ord(c) - 65 for c in K4_CIPHERTEXT]
    w1, w2 = 5, 8
    pi1 = [0, 1, 2, 3, 4]
    # Forward map for stage 1: u -> v
    q1, r1 = divmod(n, w1)
    tau1 = [0] * n
    off = 0
    for c in pi1:
        ln = q1 + 1 if c < r1 else q1
        for row in range(ln):
            tau1[row * w1 + c] = off + row
        off += ln

    crib_list = [(tau1[u], ord(ch) - 65) for u, ch in sorted(CRIB_CHARS.items())]
    # Precompute col and row in stage 2 (w2=8) for each crib intermediate pos v
    q2, r2 = divmod(n, w2)
    col_lens2 = [q2 + 1 if c < r2 else q2 for c in range(w2)]
    crib_col_row = [(v % w2, v // w2, pt, v) for v, pt in crib_list]

    counts = {}
    for p in (2, 7):
        sols = 0
        for pi2 in permutations(range(w2)):
            # Compute offset of each column c in pi2
            col_off = [0] * w2
            cur = 0
            for c in pi2:
                col_off[c] = cur
                cur += col_lens2[c]
            key = [-1] * p
            ok = True
            for c2, row2, pt, v in crib_col_row:
                z = col_off[c2] + row2
                res = v % p
                k = (ct_idx[z] - pt) % 26
                if key[res] == -1:
                    key[res] = k
                elif key[res] != k:
                    ok = False
                    break
            if ok:
                sols += 1
        assert sols == 0
        counts[f"p={p}"] = sols

    return {
        "slice": "K4 (5,8) fwd_fwd T1_S_T2 STD Vig pi1=[0,1,2,3,4], all 8!=40320 pi2",
        "brute_python_solutions": counts,
    }


def main() -> None:
    res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    pos_audit = audit_positive_branch(res["synthetic_power"]["audit_fixture"])
    zero_audit = audit_zero_branch_k4()
    out = {"positive_branch_audit": pos_audit, "zero_branch_audit": zero_audit}
    print(json.dumps(out, indent=2))
    (OUT_DIR / "audit_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
