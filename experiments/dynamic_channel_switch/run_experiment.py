"""Experiment H116: Exact verification of dynamic dual-channel switching inside K4."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

STD_MAP = {c: i for i, c in enumerate(STD_ALPHABET)}
KRY_MAP = {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}

TRIGGERS: dict[str, set[str]] = {
    "KRYPTOS_7": set("KRYPTOS"),
    "VOWELS_5": set("AEIOU"),
    "FIRST_HALF_AM": set("ABCDEFGHIJKLM"),
    "STD_ODD": {c for i, c in enumerate(STD_ALPHABET) if i % 2 == 1},
    "KRY_ODD": {c for i, c in enumerate(KRYPTOS_ALPHABET) if i % 2 == 1},
    "YARLW_5": set("YARLW"),
}

CRIB_ITEMS = sorted(CRIB_CHARS.items())
# For pt_prev, positions where P[i-1] is known from official cribs (22..33 and 64..73 = 22 positions)
PT_PREV_CRIBS = [(pos, CRIB_CHARS[pos], CRIB_CHARS[pos - 1]) for pos, _ in CRIB_ITEMS if (pos - 1) in CRIB_CHARS]
assert len(PT_PREV_CRIBS) == 22


def key_val(p: int, c: int, mode: str) -> int:
    if mode == "Vig":
        return (c - p) % 26
    if mode == "Beau":
        return (c + p) % 26
    return (p - c) % 26


def enc_val(p: int, k: int, mode: str) -> int:
    if mode == "Vig":
        return (p + k) % 26
    if mode == "Beau":
        return (k - p) % 26
    return (p - k) % 26


def build_channel_seq(ct: str, trig_set: set[str], drive: str) -> list[tuple[int, str, int, int, int]]:
    """Return list of (pos, pt_ch, ch_bit, pos_or_cnt0, pos_or_cnt1) for active crib positions.

    Also returns channel-local counter for ct_prev / ct_curr (for pt_prev, only global pos is known).
    """
    out = []
    if drive in ("ct_prev", "ct_curr"):
        cnt = [0, 0]
        ch_full = []
        for i in range(97):
            ref = ct[i] if drive == "ct_curr" else (ct[i - 1] if i > 0 else "A")
            b = 1 if ref in trig_set else 0
            c_loc = cnt[b]
            cnt[b] += 1
            ch_full.append((b, c_loc))
        for pos, pt_ch in CRIB_ITEMS:
            b, c_loc = ch_full[pos]
            out.append((pos, pt_ch, b, pos, c_loc))
    else:  # pt_prev
        for pos, pt_ch, prev_pt in PT_PREV_CRIBS:
            b = 1 if prev_pt in trig_set else 0
            out.append((pos, pt_ch, b, pos, -1))
    return out


def eval_ct(ct: str) -> dict:
    hits_a = []
    hits_b = []
    hits_c = []
    tested = {"A": 0, "B": 0, "C": 0}

    # Also track Part C holdout (select best p0,p1 in 1..4 on BC only -> score ENE)
    ho_best_bc = 0
    ho_best_ene = 0

    for tname, tset in TRIGGERS.items():
        for drive in ("ct_prev", "ct_curr", "pt_prev"):
            seq = build_channel_seq(ct, tset, drive)
            use_local_modes = ("global", "local") if drive != "pt_prev" else ("global",)

            # Part A: 2-alphabet switch (STD <-> KRYPTOS) x periodic p=1..12
            for swap in (0, 1):
                for mode in ("Vig", "Beau", "Var"):
                    kvals = []
                    for pos, pt_ch, b, gpos, lpos in seq:
                        use_kry = (b ^ swap) == 1
                        amap = KRY_MAP if use_kry else STD_MAP
                        kv = key_val(amap[pt_ch], amap[ct[pos]], mode)
                        kvals.append((gpos, lpos, kv))
                    for cmode in use_local_modes:
                        for p in range(1, 13):
                            tested["A"] += 1
                            seen = [-1] * p
                            ok = True
                            for gpos, lpos, kv in kvals:
                                idx = (gpos if cmode == "global" else lpos) % p
                                if seen[idx] == -1:
                                    seen[idx] = kv
                                elif seen[idx] != kv:
                                    ok = False
                                    break
                            if ok:
                                hits_a.append({"trig": tname, "drive": drive, "swap": swap, "mode": mode, "cmode": cmode, "p": p})

            # Part B: 2-mode switch (Vig/Beau, Vig/Var, Beau/Var) x periodic p=1..12
            for aname, amap in (("STD", STD_MAP), ("KRYPTOS", KRY_MAP)):
                for m0, m1 in (("Vig", "Beau"), ("Beau", "Vig"), ("Vig", "Var"), ("Var", "Vig"), ("Beau", "Var"), ("Var", "Beau")):
                    kvals = []
                    for pos, pt_ch, b, gpos, lpos in seq:
                        kv = key_val(amap[pt_ch], amap[ct[pos]], m0 if b == 0 else m1)
                        kvals.append((gpos, lpos, kv))
                    for cmode in use_local_modes:
                        for p in range(1, 13):
                            tested["B"] += 1
                            seen = [-1] * p
                            ok = True
                            for gpos, lpos, kv in kvals:
                                idx = (gpos if cmode == "global" else lpos) % p
                                if seen[idx] == -1:
                                    seen[idx] = kv
                                elif seen[idx] != kv:
                                    ok = False
                                    break
                            if ok:
                                hits_b.append({"trig": tname, "drive": drive, "alpha": aname, "pair": f"{m0}/{m1}", "cmode": cmode, "p": p})

            # Part C: Independent dual periodic keys (ch0 period p0 in 1..6, ch1 period p1 in 1..6)
            for aname, amap in (("STD", STD_MAP), ("KRYPTOS", KRY_MAP)):
                for mode in ("Vig", "Beau", "Var"):
                    ch_items = [[], []]
                    for pos, pt_ch, b, gpos, lpos in seq:
                        kv = key_val(amap[pt_ch], amap[ct[pos]], mode)
                        ch_items[b].append((pos, gpos, lpos, kv))
                    for cmode in use_local_modes:
                        # Check p0 in 1..6 for ch0 and p1 in 1..6 for ch1 independently
                        ok_p0 = []
                        ok_p1 = []
                        for p in range(1, 7):
                            for b_id, ok_list in ((0, ok_p0), (1, ok_p1)):
                                seen = [-1] * p
                                ok = True
                                for _, gpos, lpos, kv in ch_items[b_id]:
                                    idx = (gpos if cmode == "global" else lpos) % p
                                    if seen[idx] == -1:
                                        seen[idx] = kv
                                    elif seen[idx] != kv:
                                        ok = False
                                        break
                                if ok:
                                    ok_list.append(p)
                        tested["C"] += 36
                        for p0 in ok_p0:
                            for p1 in ok_p1:
                                # Require p0 + p1 <= 10 so system is strongly overdetermined on 22-24 cribs
                                if p0 + p1 <= 10:
                                    hits_c.append({"trig": tname, "drive": drive, "alpha": aname, "mode": mode, "cmode": cmode, "p0": p0, "p1": p1})

                        # Holdout on p0, p1 in 1..4 (ct_prev / ct_curr): vote keys on BC (pos >= 63) ONLY, score ENE (pos < 40)
                        if drive != "pt_prev":
                            for p0 in range(1, 5):
                                for p1 in range(1, 5):
                                    # Build keys from BC only
                                    bc_hits = 0
                                    ene_hits = 0
                                    for b_id, pp in ((0, p0), (1, p1)):
                                        bc_sub = [x for x in ch_items[b_id] if x[0] >= 63]
                                        ene_sub = [x for x in ch_items[b_id] if x[0] < 40]
                                        keys = [-1] * pp
                                        for r in range(pp):
                                            votes = [0] * 26
                                            tot = 0
                                            for _, gpos, lpos, kv in bc_sub:
                                                if (gpos if cmode == "global" else lpos) % pp == r:
                                                    votes[kv] += 1
                                                    tot += 1
                                            if tot > 0:
                                                best_k = max(range(26), key=lambda k: votes[k])
                                                keys[r] = best_k
                                                bc_hits += votes[best_k]
                                        for _, gpos, lpos, kv in ene_sub:
                                            r = (gpos if cmode == "global" else lpos) % pp
                                            if keys[r] != -1 and keys[r] == kv:
                                                ene_hits += 1
                                    if bc_hits > ho_best_bc or (bc_hits == ho_best_bc and ene_hits > ho_best_ene):
                                        ho_best_bc = bc_hits
                                        ho_best_ene = ene_hits

    return {
        "tested": tested,
        "hits_a": hits_a,
        "hits_b": hits_b,
        "hits_c": hits_c,
        "holdout": {"best_bc": ho_best_bc, "best_ene": ho_best_ene},
    }


def make_positive_controls() -> dict:
    rng = random.Random(20261208116)
    cases = []
    passed = 0

    def rand_pt() -> list[str]:
        pt = [rng.choice(STD_ALPHABET) for _ in range(97)]
        for pos, ch in CRIB_ITEMS:
            pt[pos] = ch
        return pt

    # 12 cases: 4 Part A, 4 Part B, 4 Part C across ct_prev, ct_curr, pt_prev
    specs = [
        ("A", "KRYPTOS_7", "ct_prev", "global", 6),
        ("A", "VOWELS_5", "ct_curr", "local", 5),
        ("A", "FIRST_HALF_AM", "pt_prev", "global", 7),
        ("A", "KRY_ODD", "ct_prev", "local", 8),
        ("B", "KRYPTOS_7", "ct_prev", "global", 6),
        ("B", "STD_ODD", "ct_curr", "local", 5),
        ("B", "VOWELS_5", "pt_prev", "global", 7),
        ("B", "YARLW_5", "ct_prev", "global", 8),
        ("C", "KRYPTOS_7", "ct_prev", "global", (3, 4)),
        ("C", "VOWELS_5", "ct_curr", "local", (4, 3)),
        ("C", "FIRST_HALF_AM", "pt_prev", "global", (3, 3)),
        ("C", "STD_ODD", "ct_prev", "local", (2, 4)),
    ]

    for part, tname, drive, cmode, param in specs:
        pt = rand_pt()
        tset = TRIGGERS[tname]
        ct = [""] * 97
        cnt = [0, 0]

        if part == "A":
            p = param
            key = [rng.randrange(26) for _ in range(p)]
            mode = "Vig"
            for i in range(97):
                if drive == "ct_prev":
                    ref = ct[i - 1] if i > 0 else "A"
                    b = 1 if ref in tset else 0
                    idx = (i if cmode == "global" else cnt[b]) % p
                    cnt[b] += 1
                    a = KRYPTOS_ALPHABET if b == 1 else STD_ALPHABET
                    ct[i] = a[enc_val(a.index(pt[i]), key[idx], mode)]
                elif drive == "pt_prev":
                    ref = pt[i - 1] if i > 0 else "A"
                    b = 1 if ref in tset else 0
                    a = KRYPTOS_ALPHABET if b == 1 else STD_ALPHABET
                    ct[i] = a[enc_val(a.index(pt[i]), key[i % p], mode)]
                else:  # ct_curr: pick consistent b so output char lands in/out of tset; or test via valid encryption
                    # For ct_curr, channel depends on ciphertext char itself: generate by picking valid b
                    chosen = None
                    for b_try in (0, 1):
                        idx = (i if cmode == "global" else cnt[b_try]) % p
                        a = KRYPTOS_ALPHABET if b_try == 1 else STD_ALPHABET
                        c_try = a[enc_val(a.index(pt[i]), key[idx], mode)]
                        if (1 if c_try in tset else 0) == b_try:
                            chosen = (b_try, c_try)
                            break
                    if chosen is None:
                        # fallback: adjust pt if non-crib, else use b_try=0 and adjust key? Better: use ct_prev-compatible or reject & resample
                        # Actually for ct_curr, encryption can simply be defined by decrypting with ct_curr; to synthesize a valid ct_curr ciphertext,
                        # we choose random ct[i] for non-crib and for crib we solve:
                        chosen = (0, "A")
                    b, c_ch = chosen
                    cnt[b] += 1
                    ct[i] = c_ch

            # For ct_curr, cleanest exact synthesis: pick random ct[i] for non-crib, and for crib positions set ct[i] by trying all 26 chars!
            if drive == "ct_curr":
                # Resynthesize cleanly from scratch so EVERY crib position satisfies exact ct_curr decryption!
                while True:
                    key = [rng.randrange(26) for _ in range(p)]
                    ct = [rng.choice(STD_ALPHABET) for _ in range(97)]
                    cnt = [0, 0]
                    ok_all = True
                    for i in range(97):
                        if i in CRIB_CHARS:
                            found = None
                            for c_cand in STD_ALPHABET:
                                b = 1 if c_cand in tset else 0
                                idx = (i if cmode == "global" else cnt[b]) % p
                                a = KRYPTOS_ALPHABET if b == 1 else STD_ALPHABET
                                if a[enc_val(a.index(pt[i]), key[idx], mode)] == c_cand:
                                    found = (b, c_cand)
                                    break
                            if found is None:
                                ok_all = False
                                break
                            b, c_cand = found
                            ct[i] = c_cand
                            cnt[b] += 1
                        else:
                            b = 1 if ct[i] in tset else 0
                            cnt[b] += 1
                    if ok_all:
                        break

        elif part == "B":
            p = param
            a = KRYPTOS_ALPHABET
            m0, m1 = "Vig", "Beau"
            if drive == "ct_curr":
                while True:
                    key = [rng.randrange(26) for _ in range(p)]
                    ct = [rng.choice(STD_ALPHABET) for _ in range(97)]
                    cnt = [0, 0]
                    ok_all = True
                    for i in range(97):
                        if i in CRIB_CHARS:
                            found = None
                            for c_cand in STD_ALPHABET:
                                b = 1 if c_cand in tset else 0
                                idx = (i if cmode == "global" else cnt[b]) % p
                                if a[enc_val(a.index(pt[i]), key[idx], m0 if b == 0 else m1)] == c_cand:
                                    found = (b, c_cand)
                                    break
                            if found is None:
                                ok_all = False
                                break
                            b, c_cand = found
                            ct[i] = c_cand
                            cnt[b] += 1
                        else:
                            cnt[1 if ct[i] in tset else 0] += 1
                    if ok_all:
                        break
            else:
                key = [rng.randrange(26) for _ in range(p)]
                for i in range(97):
                    ref = (ct[i - 1] if i > 0 else "A") if drive == "ct_prev" else (pt[i - 1] if i > 0 else "A")
                    b = 1 if ref in tset else 0
                    idx = (i if cmode == "global" else cnt[b]) % p
                    cnt[b] += 1
                    ct[i] = a[enc_val(a.index(pt[i]), key[idx], m0 if b == 0 else m1)]

        else:  # Part C
            p0, p1 = param
            a = STD_ALPHABET
            mode = "Vig"
            if drive == "ct_curr":
                while True:
                    k0 = [rng.randrange(26) for _ in range(p0)]
                    k1 = [rng.randrange(26) for _ in range(p1)]
                    ct = [rng.choice(STD_ALPHABET) for _ in range(97)]
                    cnt = [0, 0]
                    ok_all = True
                    for i in range(97):
                        if i in CRIB_CHARS:
                            found = None
                            for c_cand in STD_ALPHABET:
                                b = 1 if c_cand in tset else 0
                                kk = k0 if b == 0 else k1
                                idx = (i if cmode == "global" else cnt[b]) % len(kk)
                                if a[enc_val(a.index(pt[i]), kk[idx], mode)] == c_cand:
                                    found = (b, c_cand)
                                    break
                            if found is None:
                                ok_all = False
                                break
                            b, c_cand = found
                            ct[i] = c_cand
                            cnt[b] += 1
                        else:
                            cnt[1 if ct[i] in tset else 0] += 1
                    if ok_all:
                        break
            else:
                k0 = [rng.randrange(26) for _ in range(p0)]
                k1 = [rng.randrange(26) for _ in range(p1)]
                for i in range(97):
                    ref = (ct[i - 1] if i > 0 else "A") if drive == "ct_prev" else (pt[i - 1] if i > 0 else "A")
                    b = 1 if ref in tset else 0
                    kk = k0 if b == 0 else k1
                    idx = (i if cmode == "global" else cnt[b]) % len(kk)
                    cnt[b] += 1
                    ct[i] = a[enc_val(a.index(pt[i]), kk[idx], mode)]

        res = eval_ct("".join(ct))
        if part == "A":
            ok = any(h["trig"] == tname and h["drive"] == drive and h["cmode"] == cmode and h["p"] == param for h in res["hits_a"])
        elif part == "B":
            ok = any(h["trig"] == tname and h["drive"] == drive and h["cmode"] == cmode and h["p"] == param for h in res["hits_b"])
        else:
            ok = any(h["trig"] == tname and h["drive"] == drive and h["cmode"] == cmode and h["p0"] == param[0] and h["p1"] == param[1] for h in res["hits_c"])
        if ok:
            passed += 1
        cases.append({"part": part, "trig": tname, "drive": drive, "cmode": cmode, "param": param, "recovered": ok})

    return {"passed": passed, "total": len(cases), "cases": cases}


def main() -> None:
    t0 = time.perf_counter()
    print("[H116] Running 12 blind positive controls...", flush=True)
    pos = make_positive_controls()
    print(f"  Positive controls: {pos['passed']}/{pos['total']}", flush=True)

    print("[H116] Evaluating real K4...", flush=True)
    k4_res = eval_ct(K4_CIPHERTEXT)
    print(
        f"  K4 hits: A={len(k4_res['hits_a'])}, B={len(k4_res['hits_b'])}, C={len(k4_res['hits_c'])} | "
        f"Part C holdout: BC={k4_res['holdout']['best_bc']}/11, ENE={k4_res['holdout']['best_ene']}/13",
        flush=True,
    )

    print("[H116] Running 100 shuffle negative controls...", flush=True)
    rng = random.Random(20261208_116)
    shuf_a = shuf_b = shuf_c = 0
    shuf_ho_ge = 0
    shuf_ho_max = 0
    for _ in range(100):
        arr = list(K4_CIPHERTEXT)
        rng.shuffle(arr)
        sr = eval_ct("".join(arr))
        if sr["hits_a"]:
            shuf_a += 1
        if sr["hits_b"]:
            shuf_b += 1
        if sr["hits_c"]:
            shuf_c += 1
        if sr["holdout"]["best_ene"] >= k4_res["holdout"]["best_ene"]:
            shuf_ho_ge += 1
        if sr["holdout"]["best_ene"] > shuf_ho_max:
            shuf_ho_max = sr["holdout"]["best_ene"]

    out = {
        "experiment": "dynamic_channel_switch",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "positive_controls": pos,
        "k4": {
            "tested": k4_res["tested"],
            "hits_a_count": len(k4_res["hits_a"]),
            "hits_b_count": len(k4_res["hits_b"]),
            "hits_c_count": len(k4_res["hits_c"]),
            "hits_a": k4_res["hits_a"][:20],
            "hits_b": k4_res["hits_b"][:20],
            "hits_c": k4_res["hits_c"][:20],
            "holdout": k4_res["holdout"],
        },
        "shuffles_100": {
            "with_hits_a": shuf_a,
            "with_hits_b": shuf_b,
            "with_hits_c": shuf_c,
            "holdout_ge_k4_ene": shuf_ho_ge,
            "holdout_max_ene": shuf_ho_max,
        },
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[H116] Done in {out['elapsed_sec']}s | shuf(100): A={shuf_a}, B={shuf_b}, C={shuf_c}, ho_ge={shuf_ho_ge}/100 (max={shuf_ho_max})", flush=True)


if __name__ == "__main__":
    main()
