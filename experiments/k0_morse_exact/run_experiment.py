"""Experiment H114: Exact verification of K0 Morse (arbitrary-alphabet RK + structural masking)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

SR = HERE.parent / "running_key_followup" / "symbolic_routes"
SOLVER = SR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe"
MAPS = SR / "maps_92.tsv"
CRIB_PT = "EASTNORTHEASTBERLINCLOCK"

MORSE_TABLE: dict[str, str] = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
}

K0_BASE_STRINGS: dict[str, str] = {
    "k0_with_e_actual": "EEVIRTUALLYEEEEEINVISIBLEEEDIGETALEEEINTERPRETATUEESHADOWEEFORCESEEEEELUCIDEEEMEMORYEETISYOUREEPOSITIONEESOSRQ",
    "k0_with_e_wilson": "EVIRTUALLYEEEINVISIBLEEDIGETALEEEINTERPRETATUEESHADOWEEFORCESEEEEEELUCIDEEEMEMORYETISYOURPOSITIONESOSRQ",
    "k0_core_no_e": "VIRTUALLYINVISIBLEDIGETALINTERPRETATUSHADOWFORCESLUCIDMEMORYTISYOURPOSITIONSOSRQ",
    "k0_corrected_en": "VIRTUALLYINVISIBLEDIGITALINTERPRETATIONSHADOWFORCESLUCIDMEMORYTHISISYOURPOSITIONSOSRQ",
    "k0_yr_variant": "EEVIRTUALLYEEEEEINVISIBLEEEDIGETALEEEINTERPRETATUEESHADOWEEFORCESEEEEELUCIDEEEMEMORYEETISYOUREEPOSITIONEESOSYR",
}


def load_maps() -> list[dict]:
    maps = []
    for line in MAPS.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line.startswith("map_id"):
            continue
        parts = line.split("\t")
        maps.append({
            "map_id": int(parts[0]),
            "label": parts[1],
            "c_pos": [int(x) for x in parts[2].split(",")],
            "k_pos": [int(x) for x in parts[3].split(",")],
        })
    return maps


def scan_symbolic(text: Path, ct: str | None = None, shuffle_seed: int | None = None, witnesses: int = 5) -> dict:
    cmd = [
        str(SOLVER), "scan-maps",
        "--text", str(text),
        "--maps", str(MAPS),
        "--modes", "vig,beau,var",
        "--max-nodes", "2000000",
        "--max-witnesses", str(witnesses),
        "--threads", "4",
    ]
    if ct:
        cmd += ["--ct-override", ct]
    if shuffle_seed is not None:
        cmd += ["--shuffle-seed", str(shuffle_seed)]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    hits = [
        {"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "hits": j["sat_hits"]}
        for j in out["jobs"]
        if j["sat"]
    ]
    return {
        "windows_per_map": out["windows_per_map"],
        "total_sat": out["total_sat"],
        "total_unsat": out["total_unsat"],
        "total_unknown": out["total_unknown"],
        "sat_jobs": hits,
    }


def make_planted_rk(stream: str, m: dict, mode: str, rng: random.Random) -> tuple[str, int]:
    w = rng.randrange(len(stream) - 96)
    alpha = list(STD_ALPHABET)
    rng.shuffle(alpha)
    idx = {ch: i for i, ch in enumerate(alpha)}
    const = rng.randrange(26)
    ct = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for pt_ch, kp, cp in zip(CRIB_PT, m["k_pos"], m["c_pos"]):
        p = idx[pt_ch]
        k = idx[stream[w + kp]]
        if mode == "vig":
            c = (p + k + const) % 26
        elif mode == "beau":
            c = (k - p + const) % 26
        else:
            c = (p - k + const) % 26
        ct[cp] = alpha[c]
    return "".join(ct), w


def run_part_a() -> dict:
    streams_dir = HERE / "streams"
    streams_dir.mkdir(exist_ok=True)
    maps = load_maps()
    rng = random.Random(2026120814)

    part_a_results = {}
    pos_passed = 0
    pos_total = 0
    shuf_any_total = 0
    shuf_total = 0

    for name, base in K0_BASE_STRINGS.items():
        # Repeat twice so all circular starting offsets of length 97 are tested
        stream = base + base
        p = streams_dir / f"{name}.alpha"
        p.write_text(stream, encoding="ascii")

        # 2 planted positive controls per stream
        pos_cases = []
        for _ in range(2):
            pos_total += 1
            m = rng.choice(maps)
            mode = rng.choice(["vig", "beau", "var"])
            ct_syn, true_w = make_planted_rk(stream, m, mode, rng)
            res = scan_symbolic(p, ct=ct_syn, witnesses=10)
            ok = any(
                j["map_id"] == m["map_id"] and j["mode"] == mode and any(h["offset"] == true_w for h in j["hits"])
                for j in res["sat_jobs"]
            )
            if ok:
                pos_passed += 1
            pos_cases.append({"map_id": m["map_id"], "mode": mode, "window": true_w, "recovered": ok})

        # Real K4
        k4_res = scan_symbolic(p)

        # 200 shuffles
        shuf_hits = 0
        for s in range(200):
            shuf_total += 1
            sr = scan_symbolic(p, shuffle_seed=10000 + pos_total * 1000 + s, witnesses=1)
            if sr["total_sat"] > 0:
                shuf_hits += 1
                shuf_any_total += 1

        part_a_results[name] = {
            "base_len": len(base),
            "stream_len": len(stream),
            "windows_per_map": k4_res["windows_per_map"],
            "k4_sat": k4_res["total_sat"],
            "k4_unknown": k4_res["total_unknown"],
            "positive_controls": pos_cases,
            "shuffles_tested": 200,
            "shuffles_with_sat": shuf_hits,
        }
        print(f"  [Part A] {name}: k4_sat={k4_res['total_sat']}, unknown={k4_res['total_unknown']}, shuf_sat={shuf_hits}/200", flush=True)

    return {
        "positive_passed": pos_passed,
        "positive_total": pos_total,
        "shuffles_with_sat_total": shuf_any_total,
        "shuffles_total": shuf_total,
        "streams": part_a_results,
    }


# ── Part B: Structural Morse / E-runlength masking controls ──────────────────

def to_morse_bits(s: str) -> list[int]:
    bits: list[int] = []
    for ch in s:
        for sym in MORSE_TABLE[ch]:
            bits.append(0 if sym == "." else 1)
    return bits


def build_control_seqs() -> dict[str, list[int]]:
    return {
        "morse_bits_actual": to_morse_bits(K0_BASE_STRINGS["k0_with_e_actual"]),
        "morse_bits_core": to_morse_bits(K0_BASE_STRINGS["k0_core_no_e"]),
        "e_runs_actual": [2, 5, 2, 3, 2, 2, 5, 3, 2, 2, 2],
        "e_runs_wilson": [1, 3, 1, 3, 2, 2, 6, 3, 1, 1],
    }


def eval_part_b_for_ct(ct: str, controls: dict[str, list[int]]) -> dict:
    std_map = {c: i for i, c in enumerate(STD_ALPHABET)}
    kry_map = {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}
    crib_items = sorted(CRIB_CHARS.items())
    crib_std = [(pos, std_map[pt], std_map[ct[pos]]) for pos, pt in crib_items]
    crib_kry = [(pos, kry_map[pt], kry_map[ct[pos]]) for pos, pt in crib_items]

    hits = []
    tested = 0

    def k_val(p: int, c: int, mode: str) -> int:
        if mode == "Vig":
            return (c - p) % 26
        if mode == "Beau":
            return (c + p) % 26
        return (p - c) % 26

    # Rule 1: 2-alphabet switching (STD <-> KRYPTOS) by binary control bit (v % 2) x periodic p=1..12
    for cname, seq in controls.items():
        L = len(seq)
        for phase in range(L):
            for mode in ("Vig", "Beau", "Var"):
                kvals = []
                for idx_i, (pos, ps, cs) in enumerate(crib_std):
                    bit = seq[(phase + pos) % L] & 1
                    if bit == 0:
                        kvals.append((pos, k_val(ps, cs, mode)))
                    else:
                        _, pk, ck = crib_kry[idx_i]
                        kvals.append((pos, k_val(pk, ck, mode)))
                for period in range(1, 13):
                    tested += 1
                    seen = [-1] * period
                    ok = True
                    for pos, kv in kvals:
                        r = pos % period
                        if seen[r] == -1:
                            seen[r] = kv
                        elif seen[r] != kv:
                            ok = False
                            break
                    if ok:
                        hits.append({"rule": "alpha_switch", "ctrl": cname, "phase": phase, "mode": mode, "period": period})

    # Rule 2: Mode switching (Vig <-> Beau, Vig <-> Var) by control bit x periodic p=1..12
    for cname, seq in controls.items():
        L = len(seq)
        for phase in range(L):
            for alpha_name, cdata in (("STD", crib_std), ("KRYPTOS", crib_kry)):
                for m0, m1 in (("Vig", "Beau"), ("Vig", "Var")):
                    kvals = [
                        (pos, k_val(p, c, m0 if (seq[(phase + pos) % L] & 1) == 0 else m1))
                        for pos, p, c in cdata
                    ]
                    for period in range(1, 13):
                        tested += 1
                        seen = [-1] * period
                        ok = True
                        for pos, kv in kvals:
                            r = pos % period
                            if seen[r] == -1:
                                seen[r] = kv
                            elif seen[r] != kv:
                                ok = False
                                break
                        if ok:
                            hits.append({"rule": "mode_switch", "ctrl": cname, "phase": phase, "alpha": alpha_name, "pair": f"{m0}/{m1}", "period": period})

    # Rule 3: K1/K2 key switching (PALIMPSEST <-> ABSCISSA) by control bit
    k1_word, k2_word = "PALIMPSEST", "ABSCISSA"
    for cname, seq in controls.items():
        L = len(seq)
        for alpha_name, amap, cdata in (("STD", std_map, crib_std), ("KRYPTOS", kry_map, crib_kry)):
            k1_idx = [amap[ch] for ch in k1_word]
            k2_idx = [amap[ch] for ch in k2_word]
            for phase in range(L):
                for mode in ("Vig", "Beau", "Var"):
                    # Position-synced switching
                    tested += 1
                    diffs = set()
                    for pos, p, c in cdata:
                        bit = seq[(phase + pos) % L] & 1
                        kv = k1_idx[pos % len(k1_idx)] if bit == 0 else k2_idx[pos % len(k2_idx)]
                        diffs.add((k_val(p, c, mode) - kv) % 26)
                        if len(diffs) > 1:
                            break
                    if len(diffs) == 1:
                        hits.append({"rule": "k12_key_switch", "ctrl": cname, "phase": phase, "alpha": alpha_name, "mode": mode})

    # Rule 4: Irregular key stepping controlled by Morse bits (step 0/1 or 1/2) or E-runlength value x periodic p=2..12
    for cname, seq in controls.items():
        L = len(seq)
        step_modes = ["bin_0_1", "bin_1_2"] if "bits" in cname else ["run_val", "bin_1_2"]
        for sm in step_modes:
            for phase in range(L):
                # Compute cumulative key index idx[pos] for pos=0..96
                kpos = [0] * 97
                cur = 0
                for pos in range(97):
                    kpos[pos] = cur
                    v = seq[(phase + pos) % L]
                    if sm == "bin_0_1":
                        cur += 1 if (v & 1) == 0 else 0
                    elif sm == "bin_1_2":
                        cur += 1 if (v & 1) == 0 else 2
                    else:
                        cur += v
                for alpha_name, cdata in (("STD", crib_std), ("KRYPTOS", crib_kry)):
                    for mode in ("Vig", "Beau", "Var"):
                        kvals = [(kpos[pos], k_val(p, c, mode)) for pos, p, c in cdata]
                        for period in range(2, 13):
                            tested += 1
                            seen = [-1] * period
                            ok = True
                            for kp, kv in kvals:
                                r = kp % period
                                if seen[r] == -1:
                                    seen[r] = kv
                                elif seen[r] != kv:
                                    ok = False
                                    break
                            if ok:
                                hits.append({"rule": f"irreg_step_{sm}", "ctrl": cname, "phase": phase, "alpha": alpha_name, "mode": mode, "period": period})

    return {"tested": tested, "hits": hits}


def enc_char_val(p: int, k: int, mode: str) -> int:
    if mode == "Vig":
        return (p + k) % 26
    if mode == "Beau":
        return (k - p) % 26
    return (p - k) % 26


def run_part_b() -> dict:
    controls = build_control_seqs()
    rng = random.Random(2026120815)
    std_map = {c: i for i, c in enumerate(STD_ALPHABET)}
    kry_map = {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}

    # 8 blind positive controls (2 per rule)
    pos_cases = []
    pos_passed = 0
    for rule_idx, rule in enumerate(["alpha_switch", "mode_switch", "k12_key_switch", "irreg_step_bin_1_2"]):
        for rep in range(2):
            pt = [rng.choice(STD_ALPHABET) for _ in range(97)]
            for pos, ch in CRIB_CHARS.items():
                pt[pos] = ch
            cname = "morse_bits_actual" if rep == 0 else "e_runs_actual"
            seq = controls[cname]
            L = len(seq)
            phase = rng.randrange(L)
            period = 6 + rep
            key = [rng.randrange(26) for _ in range(period)]
            ct_chars = []
            if rule == "alpha_switch":
                mode = "Vig"
                for pos, ch in enumerate(pt):
                    bit = seq[(phase + pos) % L] & 1
                    a = STD_ALPHABET if bit == 0 else KRYPTOS_ALPHABET
                    c = enc_char_val(a.index(ch), key[pos % period], mode)
                    ct_chars.append(a[c])
            elif rule == "mode_switch":
                a = KRYPTOS_ALPHABET
                for pos, ch in enumerate(pt):
                    m = "Vig" if (seq[(phase + pos) % L] & 1) == 0 else "Beau"
                    c = enc_char_val(a.index(ch), key[pos % period], m)
                    ct_chars.append(a[c])
            elif rule == "k12_key_switch":
                a = KRYPTOS_ALPHABET
                k1_i = [a.index(c) for c in "PALIMPSEST"]
                k2_i = [a.index(c) for c in "ABSCISSA"]
                const = rng.randrange(26)
                for pos, ch in enumerate(pt):
                    kv = (k1_i[pos % len(k1_i)] if (seq[(phase + pos) % L] & 1) == 0 else k2_i[pos % len(k2_i)]) + const
                    c = enc_char_val(a.index(ch), kv % 26, "Vig")
                    ct_chars.append(a[c])
            else:
                a = STD_ALPHABET
                cur = 0
                for pos, ch in enumerate(pt):
                    c = enc_char_val(a.index(ch), key[cur % period], "Var")
                    ct_chars.append(a[c])
                    cur += 1 if (seq[(phase + pos) % L] & 1) == 0 else 2

            res = eval_part_b_for_ct("".join(ct_chars), controls)
            ok = any(h["rule"] == rule and h["ctrl"] == cname and h["phase"] == phase for h in res["hits"])
            if ok:
                pos_passed += 1
            pos_cases.append({"rule": rule, "ctrl": cname, "phase": phase, "recovered": ok})

    # Real K4
    k4_res = eval_part_b_for_ct(K4_CIPHERTEXT, controls)

    # 50 shuffles
    shuf_with_hits = 0
    shuf_total_hits = 0
    for _ in range(50):
        arr = list(K4_CIPHERTEXT)
        rng.shuffle(arr)
        sr = eval_part_b_for_ct("".join(arr), controls)
        if sr["hits"]:
            shuf_with_hits += 1
            shuf_total_hits += len(sr["hits"])

    print(f"  [Part B] tested={k4_res['tested']}, k4_hits={len(k4_res['hits'])}, pos={pos_passed}/8, shuf_with_hits={shuf_with_hits}/50", flush=True)
    return {
        "configs_tested_per_ct": k4_res["tested"],
        "k4_hits_count": len(k4_res["hits"]),
        "k4_hits": k4_res["hits"][:20],
        "positive_passed": pos_passed,
        "positive_total": len(pos_cases),
        "positive_cases": pos_cases,
        "shuffles_tested": 50,
        "shuffles_with_hits": shuf_with_hits,
        "shuffles_total_hits": shuf_total_hits,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[H114] Part A: K0 Morse arbitrary-alphabet RK x 92 maps...", flush=True)
    part_a = run_part_a()
    print("[H114] Part B: K0 Morse structural masking controls...", flush=True)
    part_b = run_part_b()
    out = {
        "experiment": "k0_morse_exact",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "part_a_arbitrary_rk": part_a,
        "part_b_structural_masking": part_b,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[H114] Done in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
