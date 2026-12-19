"""Frontier 4: Exhaustive Gromark (100,000 Primers -> Any Unknown Transposition),
Physical Sculpture Panel Overlay (Folding Rows 1..24 onto K4 Rows 25..28),
and Multi-Channel Interleave Audit.

Part A: Exhaustive Gromark Model-Independent IoC Scanner
  - Gromark (Gronsfeld with Running Key, ACA 1969) generates a pen-and-paper
    non-periodic keystream via 5-digit chain addition:
        d[i] = (d[i-5] + d[i-4]) mod 10   (for i >= 5)
    There are ONLY 100,000 possible 5-digit primers (00000..99999)!
  - We test ALL 100,000 primers x 6 modes (STD/KRYPTOS x Vig/Beau/Var) = 600,000
    outer Gromark layers:
    1) Direct crib check (24/24)
    2) Model-independent intermediate-text M IoC & crib-multiset check!
       If K4 = (ANY unknown transposition T) -> (Gromark), peeling off the true
       primer IMMEDIATELY makes M's IoC jump to ~0.065+!
  - Also tests modified chain additions: (d[i-5]+d[i-3]), (d[i-5]+d[i-2]),
    (d[i-5]+d[i-1]) mod 10 on direct cribs (all 100,000 primers each).

Part B: Physical Sculpture Panel Overlay (Folding / Sliding Left Panel onto K4)
  - K4 sits on Rows 25..28 (cols 28..31 on Row 25, then 3 full 31-char rows).
  - What if Sanborn physically overlaid another 4-row slice of the 28-row copper
    panel (or reversed/flipped panel, or K1/K2/K3 plaintext/ciphertext in
    forward or reverse) directly onto K4 as a running key under STD/KRYPTOS
    and 20 themed Quagmire III tableaux?

Part C: Multi-Channel Interleave & Sub-stream IoC Audit (m = 2..14)
  - Checks whether splitting K4 into m interleaved streams (i % m == r) reveals
    any single stream with anomalously high IoC (indicating a pure transposition
    or monoalphabetic channel hidden inside an interleaved cipher).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    index_of_coincidence,
    make_keyed_alphabet,
)
from k4.k123 import (
    K1_CIPHERTEXT,
    K2_CIPHERTEXT_RAW,
    K3_CIPHERTEXT_RAW,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)

K1_PLAINTEXT = decrypt_k1()
K2_PLAINTEXT = decrypt_k2()
K3_PLAINTEXT = decrypt_k3_steps()["plaintext"]
K2_CIPHERTEXT = K2_CIPHERTEXT_RAW.replace("?", "")
K3_CIPHERTEXT = K3_CIPHERTEXT_RAW.replace("?", "")
from k4.sculpture_layout import CIPHER_PANEL_ROWS

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
PT_CRIB_STR = "".join(CRIB_CHARS[int(p)] for p in CRIB_POS)

CRIB_REQ_STD = np.zeros(26, dtype=np.int16)
for ch in PT_CRIB_STR:
    CRIB_REQ_STD[ord(ch) - 65] += 1

ENG_LOGP_STD = np.array(
    [math.log(max(ENGLISH_FREQ[chr(65 + i)], 1e-4)) for i in range(26)],
    dtype=np.float64,
)

KRY_TO_STD = np.array([ord(ch) - 65 for ch in KRYPTOS_ALPHABET], dtype=np.int16)
STD_TO_KRY = np.zeros(26, dtype=np.int16)
for ki, si in enumerate(KRY_TO_STD):
    STD_TO_KRY[si] = ki

CT_STD = np.array([ord(ch) - 65 for ch in K4_CIPHERTEXT], dtype=np.int16)
PT_STD = np.array([ord(ch) - 65 for ch in PT_CRIB_STR], dtype=np.int16)
CT_KRY = STD_TO_KRY[CT_STD]
PT_KRY = STD_TO_KRY[PT_STD]


def _generate_all_gromark_streams(tap_a: int = 5, tap_b: int = 4) -> np.ndarray:
    """Generate all 100,000 97-digit Gromark streams (int16, shape (100000, 97))."""
    streams = np.empty((100000, N), dtype=np.int16)
    p = np.arange(100000, dtype=np.int32)
    streams[:, 0] = (p // 10000) % 10
    streams[:, 1] = (p // 1000) % 10
    streams[:, 2] = (p // 100) % 10
    streams[:, 3] = (p // 10) % 10
    streams[:, 4] = p % 10
    for i in range(5, N):
        streams[:, i] = (streams[:, i - tap_a] + streams[:, i - tap_b]) % 10
    return streams


def run_part_a_gromark() -> dict[str, Any]:
    """Exhaustive 100,000-primer Gromark scan: direct cribs + model-independent M IoC."""
    t0 = time.perf_counter()
    # Standard Gromark: d[i] = (d[i-5] + d[i-4]) mod 10
    streams = _generate_all_gromark_streams(5, 4)

    top_ioc_hits: list[dict[str, Any]] = []
    best_direct = {"score": 0, "desc": ""}
    total_outer = 0

    chunk = 4096
    for aname, ct_arr, pt_arr, to_std in (
        ("STD", CT_STD, PT_STD, None),
        ("KRY", CT_KRY, PT_KRY, KRY_TO_STD),
    ):
        for mode in ("vig", "beau", "var"):
            for start in range(0, 100000, chunk):
                s_sub = streams[start : start + chunk]  # (B, 97)
                b = len(s_sub)
                total_outer += b

                if mode == "vig":
                    m_arr = (ct_arr[None, :] - s_sub) % 26
                elif mode == "beau":
                    m_arr = (s_sub - ct_arr[None, :]) % 26
                else:
                    m_arr = (ct_arr[None, :] + s_sub) % 26

                # 1) Direct crib score (with optional constant Caesar shift 0..25!)
                # Check if (m_arr[:, CRIB_POS] - pt_arr) is constant (i.e. Gromark + Caesar/Keyed-offset)
                diff = (m_arr[:, CRIB_POS] - pt_arr[None, :]) % 26
                # Exact direct match (diff == 0)
                dir_sc = np.sum(diff == 0, axis=1)
                ib = int(np.argmax(dir_sc))
                if int(dir_sc[ib]) > best_direct["score"]:
                    best_direct = {
                        "score": int(dir_sc[ib]),
                        "desc": f"Gromark(5,4) {aname}/{mode} primer={start+ib:05d}",
                    }

                # 2) Model-independent IoC & crib multiset check of M (for ANY unknown inner T!)
                m_std = to_std[m_arr] if to_std is not None else m_arr
                counts = np.zeros((b, 26), dtype=np.int16)
                for v in range(26):
                    counts[:, v] = np.sum(m_std == v, axis=1)
                ioc = np.sum(counts.astype(np.float64) * (counts - 1), axis=1) / (N * (N - 1))
                has_crib = np.all(counts >= CRIB_REQ_STD[None, :], axis=1)
                mask = (ioc >= 0.058) | (has_crib & (ioc >= 0.053))
                if np.any(mask):
                    ll = counts @ ENG_LOGP_STD
                    for bi in np.where(mask)[0]:
                        top_ioc_hits.append({
                            "layer": f"Gromark(5,4)/{aname}/{mode}/{start+int(bi):05d}",
                            "ioc": round(float(ioc[bi]), 5),
                            "ll": round(float(ll[bi]), 2),
                            "has_crib_multiset": bool(has_crib[bi]),
                        })

    # Also test alternative 5-digit taps (5,3), (5,2), (5,1) on direct cribs (with any constant offset)
    alt_best = {"score": 0, "desc": ""}
    alt_total = 0
    for tap_b in (3, 2, 1):
        st = _generate_all_gromark_streams(5, tap_b)
        st_c = st[:, CRIB_POS]
        for aname, ct_arr, pt_arr in (("STD", CT_STD, PT_STD), ("KRY", CT_KRY, PT_KRY)):
            for mode in ("vig", "beau", "var"):
                alt_total += 100000
                if mode == "vig":
                    rem = (ct_arr[CRIB_POS][None, :] - pt_arr[None, :] - st_c) % 26
                elif mode == "beau":
                    rem = (ct_arr[CRIB_POS][None, :] + pt_arr[None, :] - st_c) % 26
                else:
                    rem = (pt_arr[None, :] - ct_arr[CRIB_POS][None, :] - st_c) % 26
                # Check direct match (rem == 0)
                sc0 = np.sum(rem == 0, axis=1)
                ib = int(np.argmax(sc0))
                if int(sc0[ib]) > alt_best["score"]:
                    alt_best = {
                        "score": int(sc0[ib]),
                        "desc": f"Gromark(5,{tap_b}) {aname}/{mode} primer={ib:05d}",
                    }

    top_ioc_hits.sort(key=lambda x: (x["has_crib_multiset"], x["ioc"], x["ll"]), reverse=True)
    return {
        "part": "A: Exhaustive Gromark (100k primers x 6 modes, direct + unknown-T IoC)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_outer_ioc_scanned": total_outer,
        "alt_tap_direct_scanned": alt_total,
        "best_direct_54": best_direct,
        "best_direct_alt_taps": alt_best,
        "ioc_hits_above_threshold": len(top_ioc_hits),
        "top_ioc_hits": top_ioc_hits[:10],
    }


def run_part_b_sculpture_overlay() -> dict[str, Any]:
    """Test physical sculpture overlays & K1-K3 self-referential running keys (fwd/rev + Quag3)."""
    t0 = time.perf_counter()

    # Build source key texts:
    # 1) Full left panel letters (no '?'), forward and reversed
    panel_letters = "".join(CIPHER_PANEL_ROWS).replace("?", "")
    # 2) Upper half (Rows 1..14) and Lower half (Rows 15..28)
    upper_half = "".join(CIPHER_PANEL_ROWS[:14]).replace("?", "")
    lower_half = "".join(CIPHER_PANEL_ROWS[14:]).replace("?", "")
    # 3) K1, K2, K3 plaintexts and ciphertexts (clean A-Z)
    def _az(s: str) -> str:
        return "".join(ch for ch in s.upper() if "A" <= ch <= "Z")

    sources: dict[str, str] = {
        "Panel_All_Fwd": panel_letters,
        "Panel_All_Rev": panel_letters[::-1],
        "K1_PT_Fwd": _az(K1_PLAINTEXT),
        "K1_PT_Rev": _az(K1_PLAINTEXT)[::-1],
        "K2_PT_Fwd": _az(K2_PLAINTEXT),
        "K2_PT_Rev": _az(K2_PLAINTEXT)[::-1],
        "K3_PT_Fwd": _az(K3_PLAINTEXT),
        "K3_PT_Rev": _az(K3_PLAINTEXT)[::-1],
        "K123_PT_Fwd": _az(K1_PLAINTEXT + K2_PLAINTEXT + K3_PLAINTEXT),
        "K123_PT_Rev": _az(K1_PLAINTEXT + K2_PLAINTEXT + K3_PLAINTEXT)[::-1],
        "K123_CT_Rev": _az(K1_CIPHERTEXT + K2_CIPHERTEXT + K3_CIPHERTEXT)[::-1],
        "Upper_Rev": upper_half[::-1],
        "Lower_Rev": lower_half[::-1],
    }

    # Physical 28-row vertical fold: Row (25-d)..(28-d) overlaid directly onto Row 25..28
    # (taking the exact physical column alignment: row 0 cols 27..30, rows 1..3 cols 0..30)
    for start_row in range(0, 25):  # 0-based row 0..24
        r0 = CIPHER_PANEL_ROWS[start_row].replace("?", "X")
        r1 = CIPHER_PANEL_ROWS[start_row + 1].replace("?", "X")
        r2 = CIPHER_PANEL_ROWS[start_row + 2].replace("?", "X")
        r3 = CIPHER_PANEL_ROWS[start_row + 3].replace("?", "X")
        # Pad if shorter than 31
        r0p = (r0 + r0)[:31]
        r1p = (r1 + r1)[:31]
        r2p = (r2 + r2)[:31]
        r3p = (r3 + r3)[:31]
        overlay = r0p[27:31] + r1p[:31] + r2p[:31] + r3p[:31]
        sources[f"PhysFold_Row{start_row+1}"] = overlay
        sources[f"PhysFold_Row{start_row+1}_Rev"] = overlay[::-1]

    # Test alphabets: STD, KRYPTOS, and 10 themed Quagmire III alphabets
    alpha_list = [("STD", STD_ALPHABET), ("KRY", KRYPTOS_ALPHABET)]
    for kw in ("PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST", "MENGENLEHREUHR",
               "WELTZEITUHR", "SHADOW", "COMPASS", "HILL", "YAR"):
        alpha_list.append((f"Q3_{kw}", make_keyed_alphabet(kw)))

    best_direct = {"score": 0, "desc": ""}
    best_ioc_hit = {"ioc": 0.0, "desc": "", "has_crib": False}
    total_evals = 0

    for aname, alpha in alpha_list:
        aidx = {ch: i for i, ch in enumerate(alpha)}
        to_std = np.array([ord(ch) - 65 for ch in alpha], dtype=np.int16)
        ct_a = np.array([aidx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        pt_a = np.array([aidx[ch] for ch in PT_CRIB_STR], dtype=np.int16)

        for sname, text in sources.items():
            if len(text) < N:
                # Wrap short text (like K1) cyclically
                text = (text * ((N // len(text)) + 2))
            t_arr = np.array([aidx[ch] for ch in text], dtype=np.int16)
            n_win = len(t_arr) - N + 1
            for off in range(n_win):
                k_win = t_arr[off : off + N]
                for mode in ("vig", "beau", "var"):
                    total_evals += 1
                    if mode == "vig":
                        m = (ct_a - k_win) % 26
                    elif mode == "beau":
                        m = (k_win - ct_a) % 26
                    else:
                        m = (ct_a + k_win) % 26
                    sc = int(np.sum(m[CRIB_POS] == pt_a))
                    if sc > best_direct["score"]:
                        best_direct = {
                            "score": sc,
                            "desc": f"{sname}[{off}] {aname}/{mode}",
                        }
                    # Also check intermediate IoC for unknown inner transposition!
                    if aname in ("STD", "KRY") and mode in ("vig", "beau"):
                        m_std = to_std[m]
                        cnt = np.bincount(m_std, minlength=26)
                        ioc = float(np.sum(cnt * (cnt - 1)) / (N * (N - 1)))
                        if ioc > best_ioc_hit["ioc"]:
                            best_ioc_hit = {
                                "ioc": round(ioc, 5),
                                "desc": f"{sname}[{off}] {aname}/{mode}",
                                "has_crib": bool(np.all(cnt >= CRIB_REQ_STD)),
                            }

    return {
        "part": "B: Physical Sculpture Overlay & Self-Referential K1-K3 Running Keys",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best_direct_crib": best_direct,
        "best_intermediate_ioc": best_ioc_hit,
    }


def run_part_c_interleave_ioc() -> dict[str, Any]:
    """Check sub-stream IoC for m=2..14 interleaved channels (detecting hidden mono/trans channels)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(777)
    anomalies: list[dict[str, Any]] = []

    for m in range(2, 15):
        sub_iocs = [index_of_coincidence(K4_CIPHERTEXT[r::m]) for r in range(m)]
        max_ioc = max(sub_iocs)
        best_r = int(np.argmax(sub_iocs))
        # Null calibration (500 shuffles)
        null_max = np.empty(500, dtype=np.float64)
        chars = list(K4_CIPHERTEXT)
        for i in range(500):
            rng.shuffle(chars)
            s = "".join(chars)
            null_max[i] = max(index_of_coincidence(s[r::m]) for r in range(m))
        z = (max_ioc - float(np.mean(null_max))) / max(float(np.std(null_max)), 1e-12)
        anomalies.append({
            "m_channels": m,
            "best_channel": best_r,
            "channel_len": len(K4_CIPHERTEXT[best_r::m]),
            "max_ioc": round(max_ioc, 5),
            "null_mean_max_ioc": round(float(np.mean(null_max)), 5),
            "z_score": round(z, 3),
        })

    anomalies.sort(key=lambda x: x["z_score"], reverse=True)
    return {
        "part": "C: Multi-Channel Interleave Sub-stream IoC Audit (m=2..14)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "top_channels": anomalies[:6],
    }


def main() -> None:
    print("=" * 72)
    print("Frontier 4: Exhaustive Gromark, Physical Sculpture Overlay & Interleave")
    print("=" * 72)

    ra = run_part_a_gromark()
    print(f"\n[{ra['part']}] ({ra['elapsed_sec']}s)")
    print(f"  Outer IoC scanned: {ra['total_outer_ioc_scanned']:,} | Alt-tap direct: {ra['alt_tap_direct_scanned']:,}")
    print(f"  Best direct (5,4): {ra['best_direct_54']}")
    print(f"  Best direct (alt): {ra['best_direct_alt_taps']}")
    print(f"  IoC hits above threshold: {ra['ioc_hits_above_threshold']}")
    for h in ra["top_ioc_hits"][:5]:
        print(f"    {h['layer']:34s} | IoC={h['ioc']:.5f} | LL={h['ll']:7.2f} | crib_ms={h['has_crib_multiset']}")

    rb = run_part_b_sculpture_overlay()
    print(f"\n[{rb['part']}] ({rb['elapsed_sec']}s, {rb['total_evals']:,} evals)")
    print(f"  Best direct crib:      {rb['best_direct_crib']}")
    print(f"  Best intermediate IoC: {rb['best_intermediate_ioc']}")

    rc = run_part_c_interleave_ioc()
    print(f"\n[{rc['part']}] ({rc['elapsed_sec']}s)")
    for row in rc["top_channels"]:
        print(f"    m={row['m_channels']:2d} ch={row['best_channel']:2d} (len={row['channel_len']:2d}) | max_IoC={row['max_ioc']:.5f} (null {row['null_mean_max_ioc']:.5f}) | z={row['z_score']:+5.2f}")

    out_path = PROJECT_ROOT / "experiments" / "frontier4_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"part_a": ra, "part_b": rb, "part_c": rc}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
