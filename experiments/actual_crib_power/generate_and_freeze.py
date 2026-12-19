#!/usr/bin/env python3
"""Pre-registered simulation generator (NOT examiner-blind) for actual K4 cribs.

Generates 32 distinct synthetic 97-letter English plaintexts carrying the exact official
K4 crib words EASTNORTHEAST (0-idx 21..33) and BERLINCLOCK (0-idx 63..73), balanced
across 4 width pairs x 2 invert x 2 sub_orders x 2 alphabets = 32 cells (with balanced
periods 5..12 and modes vig/beau/var), plus 1 matched composition shuffle per positive
(64 total anonymous cases).

Warning: Engineered synthetic English sentences carrying the two crib words do NOT
identify K4 or represent every natural English distribution.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO = EXP_DIR.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.column_calibration.analyze_results import unseen_key_slots
from experiments.column_calibration.generate_dataset import (
    KRYPTOS_ALPHABET,
    N,
    STD_ALPHABET,
    WIDTH_PAIRS,
    build_double_col_route,
    decrypt_periodic_double_col,
    encrypt_periodic_double_col,
    schedule_id_from_params,
)
from experiments.column_calibration_k4.run_k4_frozen import locate_frozen_exe

MASTER_SEED = 0xAC70A1C420260032
ENE_WORD = "EASTNORTHEAST"
BC_WORD = "BERLINCLOCK"
OFFICIAL_CRIB_24 = ENE_WORD + BC_WORD

# 32 distinct natural English (prefix[21], middle[29], suffix[23]) triples around the two official cribs.
# Total length of each = 21 + 13 + 29 + 11 + 23 = 97 A-Z characters.
RAW_TRIPLES: list[tuple[str, str, str]] = [
    ("COLDWINDSBLEWSTEADILY", "ACROSSWIDEFLATFIELDSNEAROLDEN", "TOWERSSILENTLYATMIDNITE"),
    ("THEMORNINGTRAINHEADED", "FROMTHECENTRALSTATIONPASTTHEE", "SQUAREWITHBRIGHTWINDOWS"),
    ("SURVEYORSPOINTEDTHEIR", "COMPASSNEEDLESAWAYFROMTHEHIGH", "PLAZABEFORTHEHEAVYRAINY"),
    ("WINTERSTORMSTURNEDDUE", "OVERFROZENRIVERBANKSBESIDETHE", "MONUMENTUNDERGREYCLOUDS"),
    ("EARLYPILOTSSTEEREDTHE", "COURSETHROUGHTHICKFOGABOVETHE", "LIGHTSTHATGLOWEDATDAWNS"),
    ("HISTORIANSWALKEDSLOWL", "ALONGBRICKAVENUESTOWARDTHEOLD", "PAVILIONINQUIETEVENINGA"),
    ("THEAUTUMNFLOCKFLEWDUE", "OVERWOODEDHILLSANDPASTTHEFAMO", "STRIKINGEVERYHOURCLEARL"),
    ("OURSMALLCONVOYTURNEDX", "ATTHESTONEBRIDGELEADINGTOTHEE", "CORNERNEARTHERAILWAYHUB"),
    ("ARCHITECTSMEASUREDTHE", "SHADOWSCASTATNOONBYTHEFAMOUSX", "STANDINGINTHEOPENPLAZAA"),
    ("THESOUTHERNBREEZEVEER", "ACROSSOPENMEADOWSTOWARDTHEOLD", "DISPLAYINGTIMEFORTWENTY"),
    ("TRAVELERSFOLLOWEDSIGN", "POSTSTHROUGHTHEBUSYDISTRICTTO", "WHEREPEOPLEMETEVERYNOON"),
    ("RADIOOPERATORSTRACKED", "SIGNALSDRIFTINGSLOWLYPASTTHEE", "DISTRICTUNTILTHELATEHOU"),
    ("THEOLDMAPSHOWEDAROADD", "FROMTHEHARBORFRONTSTRAIGHTTOO", "PASSINGSEVERALBRIDGESON"),
    ("CARTOGRAPHERSMARKEDAN", "ANGLEOFSIXTYDEGREESFROMTHEOLD", "TOWARDTHEOUTERNORTHGATE"),
    ("DURINGLATEOCTOBERRAIN", "DRIFTEDGENTLYACROSSTHEWIDEOLD", "COURTYARDEMPTYOFTRAFFIC"),
    ("THEWEATHERVANEPOINTED", "ASDARKCLOUDSGATHEREDABOVETHEE", "BEFOREASUDDENCOLDSQUALL"),
    ("NIGHTWATCHMENPATROLLE", "THEQUIETSTREETSLEADINGPASTTHE", "LISTENINGFORDISTANTSTEP"),
    ("JOURNALISTSGATHEREDBY", "THEMAINAVENUEPOINTINGDIRECTLY", "ATTHEFAMOUSROTATINGDIAL"),
    ("THEEXPRESSBUSESMOVEDD", "DOWNBROADBOULEVARDSAROUNDTHEE", "DROPPINGPASSENGERSOFFAT"),
    ("ENGINEERSINSPECTEDTHE", "COPPERWIRINGRUNNINGUNDERNEATH", "TOKEEPTHEDIALTURNINGWEL"),
    ("ASTRONOMERSOBSERVEDAN", "ECLIPSEHORIZONLINEFROMNEARBYE", "RECORDINGEVERYMINUTEBYH"),
    ("THECOASTALSHIPSHIFTED", "ITSBEARINGINTHEMORNINGMISTFAR", "FROMTHECITYOFTOWERSANDS"),
    ("PEDESTRIANSSTROLLEDUP", "THEWIDEGRANITESTEPSFACINGTHEE", "ADMIRINGITSBRIGHTCOLORS"),
    ("PHOTOGRAPHERSWAITEDON", "THEOPPOSITESIDEWALKFRAMINGTHE", "AGAINSTTHECLEARBLUESKYY"),
    ("THEPOSTALCOURIERRODED", "PASTTHESOUTHGATEANDARRIVEDATY", "JUSTBEFORETHEBELLSRANGS"),
    ("GEOLOGISTSNOTEDSLOPES", "RISINGGENTLYFROMTHEVALLEYTOWA", "WHEREGRANITEPILLARSSTOO"),
    ("THELOCALGUIDEPOINTEDD", "TOWARDFARMOUNTAINPEAKSFROMTHE", "EXPLAININGITSLONGHISTOR"),
    ("MUSICIANSPLAYEDSOFTLY", "INTHEOPENAIRPAVILIONBESIDETHE", "WHILEDUSKSETTLEDONALLOF"),
    ("THESTUDENTGROUPWALKED", "FROMTHEMUSEUMENTRANCETOTHEOLD", "TAKINGNOTESONTHEIRMAPS"),
    ("DELIVERYTRUCKSTURNEDD", "ATTHEMAININTERSECTIONNEARTHEE", "BEFOREENTERINGTHETUNNEL"),
    ("THESNOWDRIFTEDLIGHTLY", "OVERCOBBLEDSTREETSAROUNDTHEOL", "GLOWINGUNDERWARMLANTERN"),
    ("VISITORSREADTHETABLET", "FACINGTHECOURTYARDJUSTPASTTHE", "WONDERINGATITSSTRANGEEN"),
]

# Fix exact lengths cleanly (assert 21, 29, 23 with natural English endings)
FIXED_TRIPLES: list[tuple[str, str, str]] = [
    ("COLDWINDSBLEWSTEADILY", "ACROSSWIDEFLATFIELDSNEAROLDEN", "TOWERSSILENTLYATMIDNITE"),
    ("THEMORNINGTRAINHEADED", "FROMTHECENTRALSTATIONPASTTHAT", "SQUAREWITHBRIGHTWINDOWS"),
    ("SURVEYORSPOINTEDTHEIR", "COMPASSNEEDLESAWAYFROMTHEHIGH", "PLAZABEFOREHEAVYRAINFAL"),
    ("WINTERSTORMSTURNEDDUE", "OVERFROZENRIVERBANKSBESIDETHE", "MONUMENTUNDERGREYCLOUDS"),
    ("EARLYPILOTSSTEEREDTHE", "COURSETHROUGHTHICKFOGABOVETHE", "LIGHTSTHATGLOWEDATDAWNS"),
    ("HISTORIANSWALKEDSLOWL", "ALONGBRICKAVENUESTOWARDTHEOLD", "PAVILIONINQUIETEVENINGS"),
    ("THEAUTUMNFLOCKFLEWDUE", "OVERWOODEDHILLSANDPASTTHEWIDE", "STRIKINGEVERYHOURCLEARL"),
    ("OURSMALLCONVOYTURNEDD", "ATTHESTONEBRIDGELEADINGTOTHEE", "CORNERNEARTHERAILWAYHUB"),
    ("ARCHITECTSMEASUREDTHE", "SHADOWSCASTATNOONBYTHEFAMOUSL", "STANDINGINTHEOPENPLAZAS"),
    ("THESOUTHERNBREEZEVEER", "ACROSSOPENMEADOWSTOWARDTHEOLD", "DISPLAYINGTIMEFORTWENTY"),
    ("TRAVELERSFOLLOWEDSIGN", "POSTSTHROUGHTHEBUSYDISTRICTTO", "WHEREPEOPLEMETEVERYNOON"),
    ("RADIOOPERATORSTRACKED", "SIGNALSDRIFTINGSLOWLYPASTTHAT", "DISTRICTUNTILTHELATEHOU"),
    ("THEOLDMAPSHOWEDAROADD", "FROMTHEHARBORFRONTSTRAIGHTTOO", "PASSINGSEVERALBRIDGESON"),
    ("CARTOGRAPHERSMARKEDAN", "ANGLEOFSIXTYDEGREESFROMTHEOLD", "TOWARDTHEOUTERNORTHGATE"),
    ("DURINGLATEOCTOBERRAIN", "DRIFTEDGENTLYACROSSTHEWIDEOLD", "COURTYARDEMPTYOFTRAFFIC"),
    ("THEWEATHERVANEPOINTED", "ASDARKCLOUDSGATHEREDABOVETHAT", "BEFOREASUDDENCOLDSQUALL"),
    ("NIGHTWATCHMENPATROLLE", "THEQUIETSTREETSLEADINGPASTTHE", "LISTENINGFORDISTANTSTEP"),
    ("JOURNALISTSGATHEREDBY", "THEMAINAVENUEPOINTINGDIRECTLY", "ATTHEFAMOUSROTATINGDIAL"),
    ("THEEXPRESSBUSESMOVEDD", "DOWNBROADBOULEVARDSAROUNDTHAT", "DROPPINGPASSENGERSOFFAT"),
    ("ENGINEERSINSPECTEDTHE", "COPPERWIRINGRUNNINGUNDERNEATH", "TOKEEPTHEDIALTURNINGWEL"),
    ("ASTRONOMERSOBSERVEDAN", "ECLIPSEHORIZONLINEFROMNEARBYE", "RECORDINGEVERYMINUTEBYH"),
    ("THECOASTALSHIPSHIFTED", "ITSBEARINGINTHEMORNINGMISTFAR", "FROMTHECITYOFTOWERSANDS"),
    ("PEDESTRIANSSTROLLEDUP", "THEWIDEGRANITESTEPSFACINGTHAT", "ADMIRINGITSBRIGHTCOLORS"),
    ("PHOTOGRAPHERSWAITEDON", "THEOPPOSITESIDEWALKFRAMINGTHE", "AGAINSTTHECLEARBLUESKYS"),
    ("THEPOSTALCOURIERRODED", "PASTTHESOUTHGATEANDARRIVEDATY", "JUSTBEFORETHEBELLSRANGS"),
    ("GEOLOGISTSNOTEDSLOPES", "RISINGGENTLYFROMTHEVALLEYTOWA", "WHEREGRANITEPILLARSSTOO"),
    ("THELOCALGUIDEPOINTEDD", "TOWARDFARMOUNTAINPEAKSFROMTHE", "EXPLAININGITSLONGHISTOR"),
    ("MUSICIANSPLAYEDSOFTLY", "INTHEOPENAIRPAVILIONBESIDETHE", "WHILEDUSKSETTLEDONALLOF"),
    ("THESTUDENTGROUPWALKED", "FROMTHEMUSEUMENTRANCETOTHEOLD", "TAKINGNOTESONTHEIRMAPSS"),
    ("DELIVERYTRUCKSTURNEDD", "ATTHEMAININTERSECTIONNEARTHAT", "BEFOREENTERINGTHETUNNEL"),
    ("THESNOWDRIFTEDLIGHTLY", "OVERCOBBLEDSTREETSAROUNDTHEOL", "GLOWINGUNDERWARMLANTERN"),
    ("VISITORSREADTHETABLET", "FACINGTHECOURTYARDJUSTPASTTHE", "WONDERINGATITSSTRANGEEN"),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_passages() -> list[str]:
    out = []
    for idx, (pre, mid, suf) in enumerate(FIXED_TRIPLES):
        assert len(pre) == 21, f"idx {idx} pre len {len(pre)}"
        assert len(mid) == 29, f"idx {idx} mid len {len(mid)}"
        assert len(suf) == 23, f"idx {idx} suf len {len(suf)}"
        pt = pre + ENE_WORD + mid + BC_WORD + suf
        assert len(pt) == N
        assert all("A" <= c <= "Z" for c in pt)
        assert pt[21:34] == ENE_WORD and pt[63:74] == BC_WORD
        out.append(pt)
    assert len(set(out)) == 32
    return out


def main() -> None:
    data_dir = EXP_DIR / "dataset"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen protocol from column_calibration (read-only, NO results read!)
    cal_proto_path = REPO / "experiments/column_calibration/protocol_frozen.json"
    cal_proto = json.loads(cal_proto_path.read_text(encoding="utf-8"))
    archived = cal_proto["archived_hashes_sha256"]
    exe = locate_frozen_exe(archived["compiled_col_only_sa_exe"])
    rep1_cfg = cal_proto["batches"]["rep1"]

    passages = build_passages()
    rng = random.Random(MASTER_SEED)

    # Full 4 x 2 x 2 x 2 = 32 balanced factorial design
    cells = [
        (w_idx, invert, sub_on_ct, use_kry)
        for w_idx in range(4)
        for invert in (False, True)
        for sub_on_ct in (False, True)
        for use_kry in (False, True)
    ]
    assert len(cells) == 32
    rng.shuffle(cells)

    # Balanced periods 5..12 (4 each) and modes 0,1,2 (11, 11, 10)
    periods = [p for p in range(5, 13) for _ in range(4)]
    modes = [0] * 11 + [1] * 11 + [2] * 10
    rng.shuffle(periods)
    rng.shuffle(modes)

    pairs_truth = []
    raw_cases = []
    for pair_idx in range(32):
        pt = passages[pair_idx]
        w_idx, invert, sub_on_ct, use_kry = cells[pair_idx]
        widths = WIDTH_PAIRS[w_idx]
        period = periods[pair_idx]
        mode = modes[pair_idx]
        alphabet = KRYPTOS_ALPHABET if use_kry else STD_ALPHABET

        order_a = list(range(widths[0]))
        order_b = list(range(widths[1]))
        rng.shuffle(order_a)
        rng.shuffle(order_b)
        key = "".join(rng.choice(alphabet) for _ in range(period))

        f = build_double_col_route(widths, order_a, order_b, invert)
        ct_pos = encrypt_periodic_double_col(pt, f, alphabet, mode, key, sub_on_ct)
        # Independent round-trip confirmation
        pt_check = decrypt_periodic_double_col(ct_pos, f, alphabet, mode, key, sub_on_ct)
        assert pt_check == pt, f"Round-trip failed on pair {pair_idx}"

        # Matched per-positive composition shuffle (explicit Fisher-Yates, guaranteed != ct_pos)
        chars = list(ct_pos)
        while True:
            for i in range(len(chars) - 1, 0, -1):
                j = rng.randrange(i + 1)
                chars[i], chars[j] = chars[j], chars[i]
            ct_null = "".join(chars)
            if ct_null != ct_pos:
                break
        assert Counter(ct_null) == Counter(ct_pos)

        sched_id = schedule_id_from_params(w_idx, use_kry, mode, period, sub_on_ct, invert)
        unreachable = unseen_key_slots(list(widths), order_a, order_b, invert, period, sub_on_ct)
        pair_id = f"pair_{pair_idx:02d}"

        raw_cases.append({"pair_id": pair_id, "label": "positive", "ciphertext": ct_pos, "crib": OFFICIAL_CRIB_24})
        raw_cases.append({"pair_id": pair_id, "label": "null_shuffle", "ciphertext": ct_null, "crib": OFFICIAL_CRIB_24})

        pairs_truth.append(
            {
                "pair_id": pair_id,
                "plaintext": pt,
                "ciphertext_pos": ct_pos,
                "ciphertext_null": ct_null,
                "widths": list(widths),
                "order_a": order_a,
                "order_b": order_b,
                "invert": invert,
                "sub_on_ct": sub_on_ct,
                "use_kry": use_kry,
                "mode": mode,
                "period": period,
                "key": key,
                "schedule_id": sched_id,
                "unreachable_key_slots": unreachable,
                "num_unreachable_key_slots": len(unreachable),
            }
        )

    # Assign randomized anonymous trial IDs (0..63) before writing public.tsv
    rng.shuffle(raw_cases)
    public_rows = []
    truth_by_trial_id = {}
    pair_to_trials: dict[str, dict[str, str]] = {}
    for t_idx, rc in enumerate(raw_cases):
        tid = f"trial_{t_idx:02d}"
        public_rows.append({"trial_id": tid, "ciphertext": rc["ciphertext"], "crib": rc["crib"]})
        truth_by_trial_id[tid] = {"pair_id": rc["pair_id"], "label": rc["label"]}
        pair_to_trials.setdefault(rc["pair_id"], {})[rc["label"]] = tid

    for pr in pairs_truth:
        pr["pos_trial_id"] = pair_to_trials[pr["pair_id"]]["positive"]
        pr["null_trial_id"] = pair_to_trials[pr["pair_id"]]["null_shuffle"]

    public_path = data_dir / "public.tsv"
    with public_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["trial_id", "ciphertext", "crib"], delimiter="\t")
        w.writeheader()
        w.writerows(public_rows)

    truth_path = data_dir / "truth.json"
    truth_path.write_text(
        json.dumps({"pairs": pairs_truth, "by_trial_id": truth_by_trial_id}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Freeze protocol BEFORE running any solver invocation
    protocol = {
        "protocol_version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_type": "pre_registered_simulation_not_examiner_blind",
        "blindness_warning": (
            "This is a pre-registered simulation, NOT an examiner-blind study. "
            "Engineered synthetic English sentences carrying EASTNORTHEAST and BERLINCLOCK "
            "do NOT identify K4 or represent every natural English distribution."
        ),
        "design": {
            "num_pairs": 32,
            "total_anonymous_cases": 64,
            "balanced_factors": "4 width_pairs x 2 invert x 2 sub_on_ct x 2 alphabets = 32 cells; balanced periods 5..12 (4 each) and modes vig/beau/var (11/11/10)",
            "crib_24": OFFICIAL_CRIB_24,
            "null_type": "1 matched Fisher-Yates ciphertext-composition shuffle per positive retaining exact 24-letter crib",
            "master_seed_hex": hex(MASTER_SEED),
        },
        "frozen_solver": {
            "exe_path": str(exe),
            "compiled_col_only_sa_exe_sha256": archived["compiled_col_only_sa_exe"],
            "col_only_sa_rs_sha256": archived["col_only_sa_rs"],
            "budget_name": "rep1",
            "threads_per_process": 1,
            "max_concurrent_processes": 2,
            "steps_per_restart": int(rep1_cfg["steps_per_restart"]),
            "restarts_per_schedule": int(rep1_cfg["restarts_per_schedule"]),
            "evals_per_case": int(rep1_cfg["evals_per_case"]),
            "base_seed": int(rep1_cfg["base_seed"]),
            "runs_per_sample": 1,
        },
        "predetermined_primary_metric": (
            "Raw energy-selected top plaintext 97/97 exact recovery rate among 32 positives "
            "vs. 32 matched composition shuffles (plus all 3 original fixed gates: "
            "orig_col_gate, fixed_eng73, eng73_only_38; Wilson 95% CIs and paired distinction)."
        ),
        "pre_frozen_acceptance_rules": cal_proto["pre_frozen_acceptance_rules"],
        "archived_hashes_sha256": {
            "generate_and_freeze_py": sha256_file(Path(__file__)),
            "public_tsv": sha256_file(public_path),
            "truth_json": sha256_file(truth_path),
            "compiled_col_only_sa_exe": archived["compiled_col_only_sa_exe"],
        },
    }
    proto_path = EXP_DIR / "protocol_frozen.json"
    proto_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"[freeze] Generated 32 balanced pairs (64 anonymous trials), verified 32/32 round-trips.")
    print(f"[freeze] Wrote {proto_path} (SHA256={sha256_file(proto_path)})")
    print(f"[freeze] public.tsv SHA256={protocol['archived_hashes_sha256']['public_tsv']}")
    print(f"[freeze] truth.json SHA256={protocol['archived_hashes_sha256']['truth_json']}")


if __name__ == "__main__":
    main()
