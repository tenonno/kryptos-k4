"""Independent synthetic benchmark (24 new cases) & matched shuffle (100 cases) generator
for plaintext-triggered periodic key stepping + final panel column-route transposition.

Produces:
  - benchmarks_public.json: ONLY {id, ciphertext} (blinds the solver to route, config, key, s0, PT)
  - benchmarks_secret.json: ground-truth route, config, key, s0, and 97-char plaintext
  - shuffles_public.json:   100 fixed-composition shuffles of K4_CIPHERTEXT (seed 20261208)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.pt_step_panel_routes.build_routes_and_verify import encrypt_sub_then_trans
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

# 8 brand-new natural English passages (>= 97 uppercase letters each),
# distinct from experiments/pt_triggered_key_step/generate_benchmarks.py
NEW_BASE_PASSAGES = [
    (
        "ATMIDNIGHTTHECOURIERCROSSEDBRIDGESABOVETHEFROZENRIVERCARRYINGSEALED"
        "LETTERSFROMTHEEMBASSYTOWARDTHESOUTHERNGATEBEFOREDAWNBROKETHESKY"
    ),
    (
        "DEEPBENEATHTHEMARBLEFLOORANARROWCORRIDORLEDPASTTHREEBRONZEDOORSINTO"
        "AVAULTWHEREOLDMAPSANDSURVEYINSTRUMENTSLAYCOVEREDINTHICKGRAYDUST"
    ),
    (
        "THESURVEYORMEASUREDEACHANGLEWITHABRASSTHEODOLITEANDWROTEEVERYNUMBER"
        "INTHEMARGINOFTHEFIELDNOTEBOOKWHILETHEWINDHOWLEDACROSSTHEPLATEAU"
    ),
    (
        "EVERYMORNINGTHEHARBORMASTERSIGNALEDTHESHIPSFROMTHESTONELIGHTHOUSEBY"
        "FLASHINGTHEMIRRORTHREECONSECUTIVETIMESTOWARDTHEEASTERNCHANNELBUOY"
    ),
    (
        "INSIDEATINBOXHIDDENDOWNTHESTAIRCASETHEYDISCOVEREDALISTOFCOORDINATES"
        "DRAWNINREDINKBESIDEASMALLSKETCHOFTHEGARDENWALLANDTHEFOUNTAINBASIN"
    ),
    (
        "WHENAUTUMNARRIVEDTHELEAVESDRIFTEDOVERTHESUNDIALINTHECENTERCOURTYARD"
        "ANDTHECARETAKERLOCKEDTHEIRONRAILINGSUNTILTHESPRINGTHAWRETURNED"
    ),
    (
        "ACROSSTHEVALLEYTHETELEGRAPHWIREHUMMEDINTHECOLDRAINASDISPATCHESWERE"
        "RELAYEDFROMSTATIONTOSTATIONTHROUGHMOUNTAINPASSESANDTIMBERBRIDGES"
    ),
    (
        "THEARCHIVISTEXAMINEDTHEWATERMARKAGAINSTTHELAMPANDNOTEDADATEENGRAVED"
        "NEARTHETOPCORNEROFTHEVellumPAGEBEFOREPLACINGITBACKINTHECABINET".upper()
    ),
]


def make_english_pt(case_idx: int) -> str:
    raw = list(NEW_BASE_PASSAGES[case_idx % len(NEW_BASE_PASSAGES)][:97])
    assert len(raw) == 97
    for pos, ch in CRIB_CHARS.items():
        raw[pos] = ch
    pt = "".join(raw)
    assert check_cribs(pt) == (24, 24)
    return pt


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    routes_doc = json.loads((out_dir / "panel_routes.json").read_text(encoding="utf-8"))
    target_routes = routes_doc["target_routes"]
    assert len(target_routes) == 6
    route_by_name = {r["name"]: r["perm"] for r in target_routes}
    rnames = [r["name"] for r in target_routes]

    rng = random.Random(20261208)

    # 24 cases: 4 per route (6 routes), 8 per rule (reset/hold/double),
    # 12 STD / 12 KRYPTOS, 12 vigenere / 12 beaufort, p=2..8, single letters + AEIOU, s0=0 and s0>0
    specs = [
        # (route_idx, alpha, mode, p, rule, trigger_name, trigger_chars, s0)
        (0, "STD",     "vigenere", 2, "reset",  "E",     "E",     0),
        (1, "KRYPTOS", "beaufort", 3, "hold",   "T",     "T",     0),
        (2, "STD",     "vigenere", 3, "double", "AEIOU", "AEIOU", 0),
        (3, "KRYPTOS", "vigenere", 4, "reset",  "AEIOU", "AEIOU", 0),
        (4, "STD",     "beaufort", 4, "hold",   "L",     "L",     0),
        (5, "KRYPTOS", "beaufort", 4, "double", "R",     "R",     0),
        (0, "STD",     "vigenere", 5, "hold",   "N",     "N",     0),
        (1, "KRYPTOS", "vigenere", 5, "double", "AEIOU", "AEIOU", 0),
        (2, "STD",     "beaufort", 5, "reset",  "C",     "C",     0),
        (3, "KRYPTOS", "beaufort", 6, "hold",   "S",     "S",     0),
        (4, "STD",     "vigenere", 6, "double", "E",     "E",     0),
        (5, "KRYPTOS", "vigenere", 6, "reset",  "O",     "O",     0),
        (0, "STD",     "beaufort", 7, "double", "A",     "A",     0),
        (1, "KRYPTOS", "beaufort", 7, "reset",  "I",     "I",     0),
        (2, "STD",     "vigenere", 7, "hold",   "T",     "T",     0),
        (3, "KRYPTOS", "vigenere", 8, "double", "AEIOU", "AEIOU", 0),
        (4, "STD",     "beaufort", 8, "reset",  "H",     "H",     0),
        (5, "KRYPTOS", "beaufort", 8, "hold",   "E",     "E",     0),
        # Diverse edge & non-zero s0 cases across all 6 routes and 3 rules
        (0, "KRYPTOS", "beaufort", 5, "reset",  "X",     "X",     2),
        (1, "STD",     "vigenere", 6, "hold",   "Q",     "Q",     3),
        (2, "KRYPTOS", "beaufort", 6, "double", "N",     "N",     4),
        (3, "STD",     "vigenere", 7, "reset",  "AEIOU", "AEIOU", 1),
        (4, "KRYPTOS", "vigenere", 7, "hold",   "Z",     "Z",     5),
        (5, "STD",     "beaufort", 8, "double", "L",     "L",     3),
    ]
    assert len(specs) == 24
    assert [specs[i][0] for i in range(24)].count(0) == 4
    assert sum(1 for s in specs if s[4] == "reset") == 8
    assert sum(1 for s in specs if s[4] == "hold") == 8
    assert sum(1 for s in specs if s[4] == "double") == 8
    assert sum(1 for s in specs if s[1] == "STD") == 12
    assert sum(1 for s in specs if s[2] == "vigenere") == 12

    public_list = []
    secret_list = []
    for idx_case, (ridx, alpha, mode, p, rule, tname, tchars, s0) in enumerate(specs, start=1):
        pt = make_english_pt(idx_case - 1)
        rname = rnames[ridx]
        perm = route_by_name[rname]
        while True:
            key = [rng.randrange(26) for _ in range(p)]
            if len(set(key)) >= min(p, 2):
                break
        _, ct = encrypt_sub_then_trans(pt, alpha, mode, key, rule, frozenset(tchars), s0, perm)
        cid = f"SYN_{idx_case:02d}"
        public_list.append({"id": cid, "ciphertext": ct})
        secret_list.append(
            {
                "id": cid,
                "route": rname,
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

    # 100 fixed-composition shuffles of K4_CIPHERTEXT
    shuffles = []
    ct_chars = list(K4_CIPHERTEXT)
    for si in range(1, 101):
        arr = ct_chars.copy()
        rng.shuffle(arr)
        shuffles.append({"id": f"SHUF_{si:03d}", "ciphertext": "".join(arr)})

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
