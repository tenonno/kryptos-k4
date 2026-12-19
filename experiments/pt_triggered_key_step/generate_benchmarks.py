"""Independent synthetic benchmark & matched shuffle generator for plaintext-triggered key stepping.

Produces:
  - benchmarks_public.json: ONLY {id, ciphertext} (blinds the solver to ground truth)
  - benchmarks_secret.json: ground-truth config, key, s0, and 97-char plaintext
  - shuffles_public.json:   20 fixed-composition shuffles of K4_CIPHERTEXT (seed 20261207)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

# 6 distinct natural English 97-char base passages (letters only, >= 97 chars)
BASE_PASSAGES = [
    (
        "BETWEENSUBTLESHADINGANDTHEABSENCEOFLIGHTLIESTHENUANCEOFIQLUSION"
        "ITWASTOTALLYINVISIBLEHOWSTHATPOSSIBLETHEYSENTTHEMESSAGEBYCOURIER"
    ),
    (
        "SLOWLYDESPERATELYSHEWATCHEDTHESHADOWSMOVEACROSSTHECOPPERWALLUNTIL"
        "THEMORNINGSUNREVEALEDTHEHIDDENPASSAGEBENEATHTHECOURTYARDSTONE"
    ),
    (
        "THECOMPASSNEEDLEPOINTEDTOWARDTHEOLDTOWERWHERETHEWATCHMANRECORDED"
        "EVERYHOURINTHELEDGERBEFORECLOSINGTHEIRONDOORFORTHEWINTERNIGHT"
    ),
    (
        "UNDERGROUNDCABLESCARRIEDTHESIGNALFROMTHEARCHIVETOTHESTATIONHOUSE"
        "WHERETWOOPERATORSCHECKEDTHECODESAGAINSTTHEPRINTEDTABLEOFLINES"
    ),
    (
        "AFTERTHEFIRSTWINTERRAINTHESTONEPATHBECAMESLIPPERYANDTHEGUARDS"
        "DECIDEDTOCARRYLANTERNSALONGTHENORTHWALLUNTILTHEDAWNBROKEOVERALL"
    ),
    (
        "INTHEQUIETREADINGROOMOFTHESMALLMUSEUMTHECURATORFOUNDANOTEBOOK"
        "FILLEDWITHGEOMETRICDIAGRAMSANDLISTSOFLETTERSFROMANOLDERPROJECT"
    ),
]


def make_english_pt(passage_idx: int) -> str:
    raw = list(BASE_PASSAGES[passage_idx % len(BASE_PASSAGES)][:97])
    assert len(raw) == 97
    for pos, ch in CRIB_CHARS.items():
        raw[pos] = ch
    pt = "".join(raw)
    assert check_cribs(pt) == (24, 24)
    return pt


def encrypt_pt_step(
    pt: str,
    alpha_name: str,
    mode: str,
    key: list[int],
    rule: str,
    trigger_chars: str,
    s0: int = 0,
) -> str:
    alpha = ALPHABETS[alpha_name]
    idx = {ch: i for i, ch in enumerate(alpha)}
    p = len(key)
    tset = set(trigger_chars)
    s = s0 % p
    out: list[str] = []
    for ch in pt:
        pv = idx[ch]
        kv = key[s]
        if mode == "vigenere":
            cv = (pv + kv) % 26
        elif mode == "beaufort":
            cv = (kv - pv) % 26
        else:
            raise ValueError(mode)
        out.append(alpha[cv])
        if ch in tset:
            if rule == "reset":
                s = 0
            elif rule == "hold":
                s = s
            elif rule == "double":
                s = (s + 2) % p
            else:
                raise ValueError(rule)
        else:
            s = (s + 1) % p
    return "".join(out)


def main() -> None:
    rng = random.Random(20261207)
    out_dir = Path(__file__).resolve().parent

    # 24 diverse benchmark specifications covering p=2..8, all 3 rules, single letters + AEIOU,
    # STD + KRYPTOS, Vigenere + Beaufort, and both s0=0 and non-zero s0.
    specs = [
        # (alpha, mode, p, rule, trigger_name, trigger_chars, s0)
        ("STD", "vigenere", 2, "reset", "E", "E", 0),
        ("KRYPTOS", "beaufort", 3, "hold", "T", "T", 0),
        ("STD", "vigenere", 3, "double", "AEIOU", "AEIOU", 0),
        ("KRYPTOS", "vigenere", 4, "reset", "AEIOU", "AEIOU", 0),
        ("STD", "beaufort", 4, "hold", "L", "L", 0),
        ("KRYPTOS", "beaufort", 4, "double", "R", "R", 0),
        ("STD", "vigenere", 5, "reset", "N", "N", 0),
        ("KRYPTOS", "vigenere", 5, "hold", "AEIOU", "AEIOU", 0),
        ("STD", "beaufort", 5, "double", "C", "C", 0),
        ("KRYPTOS", "beaufort", 6, "reset", "S", "S", 0),
        ("STD", "vigenere", 6, "hold", "E", "E", 0),
        ("KRYPTOS", "vigenere", 6, "double", "AEIOU", "AEIOU", 0),
        ("STD", "beaufort", 7, "reset", "O", "O", 0),
        ("KRYPTOS", "beaufort", 7, "hold", "A", "A", 0),
        ("STD", "vigenere", 7, "double", "I", "I", 0),
        ("KRYPTOS", "vigenere", 8, "reset", "T", "T", 0),
        ("STD", "beaufort", 8, "hold", "AEIOU", "AEIOU", 0),
        ("KRYPTOS", "beaufort", 8, "double", "E", "E", 0),
        # Edge / stress cases: rare trigger (not in BERLINCLOCK), AEIOU+reset at p=6 & p=8, non-zero s0
        ("STD", "vigenere", 5, "hold", "X", "X", 0),
        ("KRYPTOS", "beaufort", 6, "reset", "Q", "Q", 2),
        ("STD", "vigenere", 6, "reset", "AEIOU", "AEIOU", 0),
        ("KRYPTOS", "beaufort", 8, "reset", "AEIOU", "AEIOU", 0),
        ("STD", "beaufort", 7, "double", "Z", "Z", 3),
        ("KRYPTOS", "vigenere", 8, "hold", "H", "H", 5),
    ]

    public_list = []
    secret_list = []
    for idx_case, (alpha, mode, p, rule, tname, tchars, s0) in enumerate(specs, start=1):
        pt = make_english_pt(idx_case - 1)
        # Random non-degenerate key (avoid all-equal key)
        while True:
            key = [rng.randrange(26) for _ in range(p)]
            if len(set(key)) >= min(p, 2):
                break
        ct = encrypt_pt_step(pt, alpha, mode, key, rule, tchars, s0=s0)
        cid = f"SYN_{idx_case:02d}"
        public_list.append({"id": cid, "ciphertext": ct})
        secret_list.append(
            {
                "id": cid,
                "alpha": alpha,
                "mode": mode,
                "p": p,
                "rule": rule,
                "trigger": tname,
                "s0": s0,
                "key": key,
                "key_str": "".join(ALPHABETS[alpha][k] for k in key),
                "plaintext": pt,
                "ciphertext": ct,
            }
        )

    # 20 fixed-composition shuffles of K4_CIPHERTEXT
    shuffles = []
    ct_chars = list(K4_CIPHERTEXT)
    for si in range(1, 21):
        arr = ct_chars.copy()
        rng.shuffle(arr)
        shuffles.append({"id": f"SHUF_{si:02d}", "ciphertext": "".join(arr)})

    (out_dir / "benchmarks_public.json").write_text(
        json.dumps(public_list, indent=2), encoding="utf-8"
    )
    (out_dir / "benchmarks_secret.json").write_text(
        json.dumps(secret_list, indent=2), encoding="utf-8"
    )
    (out_dir / "shuffles_public.json").write_text(
        json.dumps(shuffles, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(public_list)} synthetic benchmarks and {len(shuffles)} shuffles in {out_dir}")


if __name__ == "__main__":
    main()
