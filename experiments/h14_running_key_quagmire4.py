"""Experiment H14: Running Key Book/Historical Texts & Arbitrary Quagmire IV Keystream Scanner.

Two distinct investigations into Running Key hypotheses for Kryptos K4:

Part A — Quagmire IV / Arbitrary Keyed-Alphabet Running Key Detector:
  If K4 is a Running Key cipher whose 97-char keystream is English prose encrypted
  under ANY keyed plaintext alphabet A_P, keyed ciphertext alphabet A_C, indicator
  shift delta in 0..25, and mode in {vigenere, beaufort, variant}, then the 24
  keystream letters recovered at the known cribs (EASTNORTHEAST at 21..33,
  BERLINCLOCK at 63..73) MUST look like two English text fragments (len 13 + len 11)
  — without needing to know the source book!

  We test 45+ unique Kryptos-related keyed alphabets for both A_P and A_C across
  all 3 cipher modes and all 26 indicator shifts (covering key alphabets A_C and STD),
  scoring every 24-char recovered keystream for English-likeness (monogram log-
  likelihood + common English bigram/trigram hits) and comparing against calibrated
  English and random baselines.

Part B — Direct Running Key Slide Scan against Embedded Pre-1990 Texts:
  Slide-tests K0 Morse phrases, K1-K3 plaintexts & ciphertexts, Howard Carter's
  *The Tomb of Tut-Ankh-Amen* (Nov 26, 1922 breach passage), JFK's "Ich bin ein
  Berliner" (1963), Reagan's "Tear down this wall" (1987), the US Declaration of
  Independence (1776), the US Constitution Preamble (1787), Poe's *The Gold-Bug*
  (1843), and CIA lobby inscription (John 8:32) — both forward and reversed —
  across all 6 standard modes (STD/KRYPTOS x Vigenere/Beaufort/Variant Beaufort).
"""

from __future__ import annotations

import math
import random
import re
import sys
import time
from pathlib import Path

# Allow running directly as `python experiments/h14_running_key_quagmire4.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)
from k4.k123 import (
    K1_CIPHERTEXT,
    K2_CIPHERTEXT_RAW,
    K3_CIPHERTEXT_RAW,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)

# ---------------------------------------------------------------------------
# Constants & Scoring Tables
# ---------------------------------------------------------------------------

CRIB_SEG1_START = 21
CRIB_SEG1_PT = CRIBS[21]  # EASTNORTHEAST (len 13)
CRIB_SEG1_CT = K4_CIPHERTEXT[21:34]  # FLRVQQPRNGKSS

CRIB_SEG2_START = 63
CRIB_SEG2_PT = CRIBS[63]  # BERLINCLOCK (len 11)
CRIB_SEG2_CT = K4_CIPHERTEXT[63:74]  # NYPVTTMZFPK

CRIB_PT_24 = CRIB_SEG1_PT + CRIB_SEG2_PT
CRIB_CT_24 = CRIB_SEG1_CT + CRIB_SEG2_CT
CRIB_POSITIONS = sorted(CRIB_CHARS.keys())

LOG_P_CHAR: dict[str, float] = {
    ch: math.log(ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET
}

COMMON_BIGRAMS: frozenset[str] = frozenset(
    {
        "TH", "HE", "IN", "ER", "AN", "RE", "ON", "AT", "EN", "ND",
        "TI", "ES", "OR", "TE", "OF", "ED", "IS", "IT", "AL", "AR",
        "ST", "TO", "NT", "NG", "SE", "HA", "AS", "OU", "IO", "LE",
        "VE", "CO", "ME", "DE", "HI", "RI", "RO", "IC", "NE", "EA",
        "RA", "CE",
    }
)

COMMON_TRIGRAMS: frozenset[str] = frozenset(
    {
        "THE", "AND", "ING", "ION", "ENT", "TIO", "FOR", "NDE", "HAS", "NCE",
        "EDT", "TIS", "OFT", "STH", "MEN", "HER", "ERE", "VER", "ALL", "WIT",
        "THI", "CON", "TER", "EST", "ERS", "ATI", "HAT", "ATE", "HIS", "RES",
        "ILL", "ARE", "ONE", "OUR", "OUT", "YOU", "NOT", "BUT", "WAS",
    }
)

# Pre-1990 Kryptos-relevant keywords for Part A keyed alphabets
ALPHABET_KEYWORDS: list[tuple[str, str]] = [
    ("STD", ""),
    ("KRYPTOS", "KRYPTOS"),
    ("PALIMPSEST", "PALIMPSEST"),
    ("ABSCISSA", "ABSCISSA"),
    ("BERLINCLOCK", "BERLINCLOCK"),
    ("BERLIN", "BERLIN"),
    ("CLOCK", "CLOCK"),
    ("EASTNORTHEAST", "EASTNORTHEAST"),
    ("NORTHEAST", "NORTHEAST"),
    ("EAST", "EAST"),
    ("SANBORN", "SANBORN"),
    ("SCHEIDT", "SCHEIDT"),
    ("LANGLEY", "LANGLEY"),
    ("CIA", "CIA"),
    ("VIRGINIA", "VIRGINIA"),
    ("SHADOW", "SHADOW"),
    ("LIGHT", "LIGHT"),
    ("INVISIBLE", "INVISIBLE"),
    ("ILLUSION", "ILLUSION"),
    ("IQLUSION", "IQLUSION"),
    ("UNDERGROUND", "UNDERGROUND"),
    ("UNDERGRUUND", "UNDERGRUUND"),
    ("MAGNETIC", "MAGNETIC"),
    ("LODESTONE", "LODESTONE"),
    ("COMPASS", "COMPASS"),
    ("POINT", "POINT"),
    ("CARTER", "CARTER"),
    ("TUTANKHAMEN", "TUTANKHAMEN"),
    ("EGYPT", "EGYPT"),
    ("CHAMBER", "CHAMBER"),
    ("CANDLE", "CANDLE"),
    ("MIRAGE", "MIRAGE"),
    ("LUCID", "LUCID"),
    ("MEMORY", "MEMORY"),
    ("VIRTUALLY", "VIRTUALLY"),
    ("DIGETAL", "DIGETAL"),
    ("INTERPRETATU", "INTERPRETATU"),
    ("DESPARATLY", "DESPARATLY"),
    ("SLOWLY", "SLOWLY"),
    ("LAYER", "LAYER"),
    ("LAYERTWO", "LAYERTWO"),
    ("WELTZEITUHR", "WELTZEITUHR"),
    ("ALEXANDERPLATZ", "ALEXANDERPLATZ"),
    ("WALL", "WALL"),
    ("ENIGMA", "ENIGMA"),
    ("CIPHER", "CIPHER"),
    ("SECRET", "SECRET"),
    ("WEBSTER", "WEBSTER"),
    ("SCULPTURE", "SCULPTURE"),
    ("VIGENERE", "VIGENERE"),
]


def clean_alpha(text: str) -> str:
    return re.sub(r"[^A-Z]", "", text.upper())


def score_keystream_24(seg1: str, seg2: str) -> tuple[float, float, int, int]:
    """Return (combined_score, mono_ll, bigram_hits, trigram_hits) for 13+11 segments."""
    mono_ll = (
        sum(LOG_P_CHAR[ch] for ch in seg1) + sum(LOG_P_CHAR[ch] for ch in seg2)
    ) / 24.0
    bg_hits = 0
    for seg in (seg1, seg2):
        for i in range(len(seg) - 1):
            if seg[i : i + 2] in COMMON_BIGRAMS:
                bg_hits += 1
    tg_hits = 0
    for seg in (seg1, seg2):
        for i in range(len(seg) - 2):
            if seg[i : i + 3] in COMMON_TRIGRAMS:
                tg_hits += 1
    # Weighted English-likeness score: monogram LL (~ -2.9 English, -3.76 random)
    # plus bigram (~ 8-12 English, ~1.4 random) and trigram (~ 1-4 English, ~0.04 random)
    combined = mono_ll + 0.12 * bg_hits + 0.35 * tg_hits
    return combined, mono_ll, bg_hits, tg_hits


def build_unique_alphabets() -> list[tuple[str, str]]:
    """Build deduplicated list of (label, 26-char alphabet)."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for label, kw in ALPHABET_KEYWORDS:
        alpha = STD_ALPHABET if not kw else make_keyed_alphabet(kw)
        if alpha not in seen:
            seen.add(alpha)
            out.append((label, alpha))
    return out


# ---------------------------------------------------------------------------
# Part A: Quagmire IV / Arbitrary Keyed-Alphabet Running Key Detector
# ---------------------------------------------------------------------------

def run_part_a() -> dict:
    """Scan (pt_alpha, ct_alpha, mode, key_alpha_type, indicator_shift) for English keystreams."""
    t0 = time.perf_counter()
    alphabets = build_unique_alphabets()
    n_alpha = len(alphabets)

    # Precompute integer index tables and per-alphabet log-prob arrays
    alpha_idx: list[dict[str, int]] = [
        {ch: i for i, ch in enumerate(alpha)} for _, alpha in alphabets
    ]
    alpha_logp: list[tuple[float, ...]] = [
        tuple(LOG_P_CHAR[ch] for ch in alpha) for _, alpha in alphabets
    ]
    std_logp: tuple[float, ...] = tuple(LOG_P_CHAR[ch] for ch in STD_ALPHABET)

    # Precompute PT and CT index sequences for all alphabets
    pt_seqs: list[tuple[int, ...]] = [
        tuple(idx[ch] for ch in CRIB_PT_24) for idx in alpha_idx
    ]
    ct_seqs: list[tuple[int, ...]] = [
        tuple(idx[ch] for ch in CRIB_CT_24) for idx in alpha_idx
    ]

    # Calibrate English vs Random baselines for 13+11 segments
    carter_sample = clean_alpha(
        "SLOWLY DESPARATLY SLOWLY THE REMAINS OF PASSAGE DEBRIS THAT ENCUMBERED "
        "THE LOWER PART OF THE DOORWAY WAS REMOVED WITH TREMBLING HANDS I MADE "
        "A TINY BREACH IN THE UPPER LEFTHAND CORNER AND THEN WIDENING THE HOLE "
        "A LITTLE I INSERTED THE CANDLE AND PEERED IN THE HOT AIR ESCAPING FROM "
        "THE CHAMBER CAUSED THE FLAME TO FLICKER BUT PRESENTLY DETAILS OF THE ROOM"
    )
    eng_scores = []
    for off in range(0, len(carter_sample) - 60, 3):
        s1 = carter_sample[off : off + 13]
        s2 = carter_sample[off + 42 : off + 53]
        eng_scores.append(score_keystream_24(s1, s2)[0])
    eng_mean = sum(eng_scores) / len(eng_scores)
    eng_min = min(eng_scores)

    rng = random.Random(42)
    rand_scores = []
    for _ in range(5000):
        s1 = "".join(rng.choice(STD_ALPHABET) for _ in range(13))
        s2 = "".join(rng.choice(STD_ALPHABET) for _ in range(11))
        rand_scores.append(score_keystream_24(s1, s2)[0])
    rand_mean = sum(rand_scores) / len(rand_scores)
    rand_max = max(rand_scores)

    # Fast scan:
    # For each (pt_alpha, ct_alpha, mode):
    #   compute 24 shifts s[0..23]
    #   evaluate:
    #     1) key_alpha = ct_alpha (standard Quagmire IV), all 26 indicator shifts delta
    #     2) key_alpha = STD (standard key letter), all 26 indicator shifts delta
    #   Filter by monogram LL > -3.28 before full bigram/trigram scoring to keep runtime fast,
    #   while ALWAYS fully scoring delta == 0 (unshifted) for every (pt_alpha, ct_alpha, mode).
    tested_total = 0
    tested_unshifted = 0
    mono_pre_threshold = -3.28

    top_all: list[tuple[float, float, int, int, str, str, str, str, int, str, str]] = []
    top_unshifted: list[tuple[float, float, int, int, str, str, str, str, int, str, str]] = []
    seen_ks: set[tuple[str, str]] = set()
    top_unique_ks: list[tuple[float, float, int, int, str, str, str, str, int, str, str]] = []

    modes = ("vigenere", "beaufort", "variant")

    for i_pt, (pt_name, pt_alpha) in enumerate(alphabets):
        p_seq = pt_seqs[i_pt]
        pt_lp = alpha_logp[i_pt]
        for i_ct, (ct_name, ct_alpha) in enumerate(alphabets):
            c_seq = ct_seqs[i_ct]
            ct_lp = alpha_logp[i_ct]

            # Precompute the 3 mode shift arrays
            s_vig = [(c_seq[k] - p_seq[k]) % 26 for k in range(24)]
            s_bea = [(c_seq[k] + p_seq[k]) % 26 for k in range(24)]
            s_var = [(p_seq[k] - c_seq[k]) % 26 for k in range(24)]

            for mode_name, shifts in zip(modes, (s_vig, s_bea, s_var)):
                # Key alphabets: ct_alpha (Quagmire IV), pt_alpha (Quagmire I/II), STD
                key_targets = [("CT_ALPHA", ct_alpha, ct_lp)]
                if pt_alpha != ct_alpha:
                    key_targets.append(("PT_ALPHA", pt_alpha, pt_lp))
                if ct_alpha != STD_ALPHABET and pt_alpha != STD_ALPHABET:
                    key_targets.append(("STD_KEY", STD_ALPHABET, std_logp))

                for ka_type, ka_str, ka_lp in key_targets:
                    for delta in range(26):
                        tested_total += 1
                        if delta == 0:
                            tested_unshifted += 1

                        # Fast monogram LL sum
                        lp_sum = 0.0
                        for sv in shifts:
                            lp_sum += ka_lp[(sv + delta) % 26]
                        mono_ll = lp_sum / 24.0

                        if delta == 0 or mono_ll >= mono_pre_threshold:
                            chars = [ka_str[(sv + delta) % 26] for sv in shifts]
                            seg1 = "".join(chars[:13])
                            seg2 = "".join(chars[13:])
                            comb, m_ll, bg, tg = score_keystream_24(seg1, seg2)
                            entry = (
                                comb, m_ll, bg, tg,
                                pt_name, ct_name, mode_name, ka_type, delta,
                                seg1, seg2,
                            )
                            if delta == 0:
                                if len(top_unshifted) < 15 or comb > top_unshifted[-1][0]:
                                    top_unshifted.append(entry)
                                    top_unshifted.sort(key=lambda x: x[0], reverse=True)
                                    if len(top_unshifted) > 15:
                                        top_unshifted.pop()

                            if len(top_all) < 25 or comb > top_all[-1][0]:
                                top_all.append(entry)
                                top_all.sort(key=lambda x: x[0], reverse=True)
                                if len(top_all) > 25:
                                    top_all.pop()

                            ks_pair = (seg1, seg2)
                            if ks_pair not in seen_ks and (
                                len(top_unique_ks) < 15 or comb > top_unique_ks[-1][0]
                            ):
                                seen_ks.add(ks_pair)
                                top_unique_ks.append(entry)
                                top_unique_ks.sort(key=lambda x: x[0], reverse=True)
                                if len(top_unique_ks) > 15:
                                    top_unique_ks.pop()

    elapsed = time.perf_counter() - t0
    return {
        "n_alphabets": n_alpha,
        "tested_total": tested_total,
        "tested_unshifted": tested_unshifted,
        "elapsed": elapsed,
        "eng_mean": eng_mean,
        "eng_min": eng_min,
        "rand_mean": rand_mean,
        "rand_max_5k": rand_max,
        "top_unshifted": top_unshifted[:10],
        "top_unique_ks": top_unique_ks[:10],
        "top_all": top_all[:10],
    }


# ---------------------------------------------------------------------------
# Part B: Direct Running Key Slide Scan against Embedded Pre-1990 Texts
# ---------------------------------------------------------------------------

def build_corpus() -> list[tuple[str, str]]:
    """Return list of (name, raw_text) for pre-1990 historical/Kryptos texts."""
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k3_pt = decrypt_k3_steps()["plaintext"]
    k1_ct = K1_CIPHERTEXT
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k3_ct = K3_CIPHERTEXT_RAW.replace("?", "")

    k0_morse = (
        "VIRTUALLY INVISIBLE DIGETAL INTERPRETATU SHADOW FORCES LUCID MEMORY "
        "T IS YOUR POSITION SOS RQ "
        "EE VIRTUALLY EEEEE INVISIBLE DIGETAL INTERPRETATU SHADOW FORCES "
        "LUCID MEMORY T IS YOUR POSITION SOS RQ"
    )

    carter_tut = (
        "SLOWLY DESPERATELY SLOWLY IT SEEMED TO US AS WE WATCHED THE REMAINS OF "
        "PASSAGE DEBRIS THAT ENCUMBERED THE LOWER PART OF THE DOORWAY WERE REMOVED "
        "UNTIL AT LAST WE HAD THE WHOLE DOOR CLEAR BEFORE US THE DECISIVE MOMENT "
        "HAD ARRIVED WITH TREMBLING HANDS I MADE A TINY BREACH IN THE UPPER LEFT "
        "HAND CORNER DARKNESS AND BLANK SPACE AS FAR AS AN IRON TESTING ROD COULD "
        "REACH SHOWED THAT WHATEVER LAY BEYOND WAS EMPTY AND NOT FILLED LIKE THE "
        "PASSAGE WE HAD JUST CLEARED CANDLE TESTS WERE APPLIED AS A PRECAUTION "
        "AGAINST POSSIBLE FOUL GASES AND THEN WIDENING THE HOLE A LITTLE I INSERTED "
        "THE CANDLE AND PEERED IN LORD CARNARVON LADY EVELYN AND CALLENDER STANDING "
        "ANXIOUSLY BESIDE ME TO HEAR THE VERDICT AT FIRST I COULD SEE NOTHING THE "
        "HOT AIR ESCAPING FROM THE CHAMBER CAUSING THE CANDLE FLAME TO FLICKER BUT "
        "PRESENTLY AS MY EYES GREW ACCUSTOMED TO THE LIGHT DETAILS OF THE ROOM WITHIN "
        "EMERGED SLOWLY FROM THE MIST STRANGE ANIMALS STATUES AND GOLD EVERYWHERE "
        "THE GLINT OF GOLD FOR THE MOMENT AN ETERNITY IT MUST HAVE SEEMED TO THE "
        "OTHERS STANDING BY I WAS STRUCK DUMB WITH AMAZEMENT AND WHEN LORD CARNARVON "
        "UNABLE TO STAND THE SUSPENSE ANY LONGER INQUIRED ANXIOUSLY CAN YOU SEE "
        "ANYTHING IT WAS ALL I COULD DO TO GET OUT THE WORDS YES WONDERFUL THINGS "
        "THEN WIDENING THE HOLE A LITTLE FURTHER SO THAT WE BOTH COULD SEE WE "
        "INSERTED AN ELECTRIC TORCH"
    )

    jfk_berlin = (
        "TWO THOUSAND YEARS AGO THE PROUDEST BOAST WAS CIVIS ROMANUS SUM TODAY IN "
        "THE WORLD OF FREEDOM THE PROUDEST BOAST IS ICH BIN EIN BERLINER THERE ARE "
        "MANY PEOPLE IN THE WORLD WHO REALLY DO NOT UNDERSTAND OR SAY THEY DO NOT "
        "WHAT IS THE GREAT ISSUE BETWEEN THE FREE WORLD AND THE COMMUNIST WORLD LET "
        "THEM COME TO BERLIN THERE ARE SOME WHO SAY THAT COMMUNISM IS THE WAVE OF "
        "THE FUTURE LET THEM COME TO BERLIN AND THERE ARE SOME WHO SAY IN EUROPE "
        "AND ELSEWHERE WE CAN WORK WITH THE COMMUNISTS LET THEM COME TO BERLIN AND "
        "THERE ARE EVEN A FEW WHO SAY THAT IT IS TRUE THAT COMMUNISM IS AN EVIL "
        "SYSTEM BUT IT PERMITS US TO MAKE ECONOMIC PROGRESS LASS SIE NACH BERLIN "
        "KOMMEN LET THEM COME TO BERLIN FREEDOM HAS MANY DIFFICULTIES AND DEMOCRACY "
        "IS NOT PERFECT BUT WE HAVE NEVER HAD TO PUT A WALL UP TO KEEP OUR PEOPLE IN "
        "TO PREVENT THEM FROM LEAVING US ALL FREE MEN WHEREVER THEY MAY LIVE ARE "
        "CITIZENS OF BERLIN AND THEREFORE AS A FREE MAN I TAKE PRIDE IN THE WORDS "
        "ICH BIN EIN BERLINER"
    )

    reagan_berlin = (
        "BEHIND ME STANDS A WALL THAT ENCIRCLES THE FREE SECTORS OF THIS CITY PART "
        "OF A VAST SYSTEM OF BARRIERS THAT DIVIDES THE ENTIRE CONTINENT OF EUROPE "
        "FROM THE BALTIC SOUTH THOSE BARRIERS CUT ACROSS GERMANY IN A GASH OF BARBED "
        "WIRE CONCRETE DOG RUNS AND GUARD TOWERS FARTHER SOUTH THERE MAY BE NO "
        "VISIBLE NO OBVIOUS WALL BUT THERE REMAIN ARMED GUARDS AND CHECKPOINTS ALL "
        "THE SAME STILL A RESTRICTION ON THE RIGHT TO TRAVEL STILL AN INSTRUMENT TO "
        "IMPOSE UPON ORDINARY MEN AND WOMEN THE WILL OF A TOTALITARIAN STATE YET IT "
        "IS HERE IN BERLIN WHERE THE WALL EMERGES MOST CLEARLY HERE CUTTING ACROSS "
        "YOUR CITY WHERE THE NEWS PHOTO AND THE TELEVISION SCREEN HAVE IMPRINTED "
        "THIS BRUTAL DIVISION OF A CONTINENT UPON THE MIND OF THE WORLD STANDING "
        "BEFORE THE BRANDENBURG GATE EVERY MAN IS A GERMAN SEPARATED FROM HIS FELLOW "
        "MEN EVERY MAN IS A BERLINER FORCED TO LOOK UPON A SCAR GENERAL SECRETARY "
        "GORBACHEV IF YOU SEEK PEACE IF YOU SEEK PROSPERITY FOR THE SOVIET UNION "
        "AND EASTERN EUROPE IF YOU SEEK LIBERALIZATION COME HERE TO THIS GATE MR "
        "GORBACHEV OPEN THIS GATE MR GORBACHEV TEAR DOWN THIS WALL"
    )

    us_declaration = (
        "WHEN IN THE COURSE OF HUMAN EVENTS IT BECOMES NECESSARY FOR ONE PEOPLE TO "
        "DISSOLVE THE POLITICAL BANDS WHICH HAVE CONNECTED THEM WITH ANOTHER AND TO "
        "ASSUME AMONG THE POWERS OF THE EARTH THE SEPARATE AND EQUAL STATION TO "
        "WHICH THE LAWS OF NATURE AND OF NATURES GOD ENTITLE THEM A DECENT RESPECT "
        "TO THE OPINIONS OF MANKIND REQUIRES THAT THEY SHOULD DECLARE THE CAUSES "
        "WHICH IMPEL THEM TO THE SEPARATION WE HOLD THESE TRUTHS TO BE SELF EVIDENT "
        "THAT ALL MEN ARE CREATED EQUAL THAT THEY ARE ENDOWED BY THEIR CREATOR WITH "
        "CERTAIN UNALIENABLE RIGHTS THAT AMONG THESE ARE LIFE LIBERTY AND THE "
        "PURSUIT OF HAPPINESS THAT TO SECURE THESE RIGHTS GOVERNMENTS ARE INSTITUTED "
        "AMONG MEN DERIVING THEIR JUST POWERS FROM THE CONSENT OF THE GOVERNED"
    )

    us_constitution = (
        "WE THE PEOPLE OF THE UNITED STATES IN ORDER TO FORM A MORE PERFECT UNION "
        "ESTABLISH JUSTICE INSURE DOMESTIC TRANQUILITY PROVIDE FOR THE COMMON "
        "DEFENCE PROMOTE THE GENERAL WELFARE AND SECURE THE BLESSINGS OF LIBERTY "
        "TO OURSELVES AND OUR POSTERITY DO ORDAIN AND ESTABLISH THIS CONSTITUTION "
        "FOR THE UNITED STATES OF AMERICA ARTICLE ONE SECTION ONE ALL LEGISLATIVE "
        "POWERS HEREIN GRANTED SHALL BE VESTED IN A CONGRESS OF THE UNITED STATES "
        "WHICH SHALL CONSIST OF A SENATE AND HOUSE OF REPRESENTATIVES"
    )

    poe_gold_bug = (
        "MANY YEARS AGO I CONTRACTED AN INTIMACY WITH A MR WILLIAM LEGRAND HE WAS "
        "OF AN ANCIENT HUGUENOT FAMILY AND HAD ONCE BEEN WEALTHY BUT A SERIES OF "
        "MISFORTUNES HAD REDUCED HIM TO WANT TO AVOID THE MORTIFICATION CONSEQUENT "
        "UPON HIS DISASTERS HE LEFT NEW ORLEANS THE CITY OF HIS FOREFATHERS AND "
        "TOOK UP HIS RESIDENCE AT SULLIVANS ISLAND NEAR CHARLESTON SOUTH CAROLINA "
        "THIS ISLAND IS A VERY SINGULAR ONE IT CONSISTS OF LITTLE ELSE THAN THE "
        "SEA SAND AND IS ABOUT THREE MILES LONG ITS BREADTH AT NO POINT EXCEEDS A "
        "QUARTER OF A MILE IT IS SEPARATED FROM THE MAIN LAND BY A SCARCELY "
        "PERCEPTIBLE CREEK OOZING ITS WAY THROUGH A WILDERNESS OF REEDS AND SLIME "
        "A FAVORITE RESORT OF THE MARSH HEN A GOOD GLASS IN THE BISHOPS HOSTEL IN "
        "THE DEVILS SEAT FORTY ONE DEGREES AND THIRTEEN MINUTES NORTHEAST AND BY "
        "NORTH MAIN BRANCH SEVENTH LIMB EAST SIDE SHOOT FROM THE LEFT EYE OF THE "
        "DEATHS HEAD A BEE LINE FROM THE TREE THROUGH THE SHOT FIFTY FEET OUT"
    )

    cia_john832 = (
        "AND YE SHALL KNOW THE TRUTH AND THE TRUTH SHALL MAKE YOU FREE "
        "BETWEEN SUBTLE SHADING AND THE ABSENCE OF LIGHT LIES THE NUANCE OF ILLUSION "
        "CENTRAL INTELLIGENCE AGENCY LANGLEY VIRGINIA"
    )

    return [
        ("K0_MORSE", k0_morse),
        ("K1_PT", k1_pt),
        ("K2_PT", k2_pt),
        ("K3_PT", k3_pt),
        ("K123_PT_CONCAT", k1_pt + k2_pt + k3_pt),
        ("K123_CT_CONCAT", k1_ct + k2_ct + k3_ct),
        ("CARTER_TUT_1923", carter_tut),
        ("JFK_BERLIN_1963", jfk_berlin),
        ("REAGAN_WALL_1987", reagan_berlin),
        ("US_DECLARATION_1776", us_declaration),
        ("US_CONSTITUTION_1787", us_constitution),
        ("POE_GOLD_BUG_1843", poe_gold_bug),
        ("CIA_JOHN832", cia_john832),
    ]


def run_part_b() -> dict:
    """Slide-scan all embedded pre-1990 texts (forward & reversed) across 6 modes."""
    t0 = time.perf_counter()
    corpus = build_corpus()

    variants = [
        ("STD/vigenere", STD_ALPHABET, "vigenere"),
        ("STD/beaufort", STD_ALPHABET, "beaufort"),
        ("STD/variant", STD_ALPHABET, "variant"),
        ("KRYPTOS/vigenere", KRYPTOS_ALPHABET, "vigenere"),
        ("KRYPTOS/beaufort", KRYPTOS_ALPHABET, "beaufort"),
        ("KRYPTOS/variant", KRYPTOS_ALPHABET, "variant"),
    ]

    # Precompute required keystream char at each of the 24 crib positions for each variant
    variant_req: list[tuple[str, str, str, list[tuple[int, str]]]] = []
    for v_name, alpha, mode in variants:
        idx = {ch: i for i, ch in enumerate(alpha)}
        req_pairs: list[tuple[int, str]] = []
        for pos in CRIB_POSITIONS:
            c_val = idx[K4_CIPHERTEXT[pos]]
            p_val = idx[CRIB_CHARS[pos]]
            if mode == "vigenere":
                k_val = (c_val - p_val) % 26
            elif mode == "beaufort":
                k_val = (c_val + p_val) % 26
            else:
                k_val = (p_val - c_val) % 26
            req_pairs.append((pos, alpha[k_val]))
        variant_req.append((v_name, alpha, mode, req_pairs))

    decrypt_fn = {
        "vigenere": vigenere_decrypt,
        "beaufort": beaufort_decrypt,
        "variant": variant_beaufort_decrypt,
    }

    tested = 0
    best_crib = 0
    top_hits: list[tuple[int, float, float, str, str, int, str, str]] = []
    corpus_stats: list[tuple[str, int, int]] = []

    for name, raw_text in corpus:
        clean = clean_alpha(raw_text)
        # If shorter than 97 (e.g. K1_PT is 63 chars), wrap it so we can slide all starting offsets
        if len(clean) < 97:
            padded = (clean * ((97 // len(clean)) + 2))[: len(clean) + 96]
            n_windows = len(clean)
        else:
            padded = clean
            n_windows = len(clean) - 97 + 1

        corpus_stats.append((name, len(clean), n_windows))

        for direction, seq in (("FWD", padded), ("REV", padded[::-1])):
            for offset in range(n_windows):
                window = seq[offset : offset + 97]
                for v_name, alpha, mode, req_pairs in variant_req:
                    tested += 1
                    matches = 0
                    for pos, kch in req_pairs:
                        if window[pos] == kch:
                            matches += 1
                    if matches > best_crib:
                        best_crib = matches
                    if matches >= 4 or len(top_hits) < 10:
                        if len(top_hits) < 15 or matches >= top_hits[-1][0]:
                            pt = decrypt_fn[mode](K4_CIPHERTEXT, window, alphabet=alpha)
                            ioc = index_of_coincidence(pt)
                            m_ll = monogram_log_likelihood(pt)
                            # Sanity verify with check_cribs
                            m_chk, _ = check_cribs(pt)
                            assert m_chk == matches
                            entry = (
                                matches, ioc, m_ll,
                                f"{name}({direction})", v_name, offset,
                                window[:28], pt[:40],
                            )
                            top_hits.append(entry)
                            top_hits.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
                            if len(top_hits) > 15:
                                top_hits.pop()

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "best_crib": best_crib,
        "elapsed": elapsed,
        "corpus_stats": corpus_stats,
        "top_hits": top_hits[:10],
    }


def main() -> None:
    print("=" * 78)
    print("Experiment H14: Running Key Book/Texts & Quagmire IV English-Likeness Scanner")
    print("=" * 78)

    res_a = run_part_a()
    print("\n[Part A] Quagmire IV / Arbitrary Keyed-Alphabet Running Key Detector")
    print(f"  Unique keyed alphabets : {res_a['n_alphabets']}")
    print(f"  Total configs tested   : {res_a['tested_total']:,} "
          f"(unshifted delta=0: {res_a['tested_unshifted']:,})")
    print(f"  Elapsed                : {res_a['elapsed']:.2f}s")
    print(f"  Calibration (24 chars) : English mean={res_a['eng_mean']:.3f} "
          f"(min={res_a['eng_min']:.3f}) | "
          f"Random mean={res_a['rand_mean']:.3f} (max/5k={res_a['rand_max_5k']:.3f})")

    print("\n  Top 10 Most English-Looking Unique 24-Char Recovered Keystreams (all 26 shifts):")
    print(f"  {'#':>2} {'Score':>6} {'MonoLL':>7} {'BG':>2} {'TG':>2}  "
          f"{'PT_Alpha':<13} {'CT_Alpha':<13} {'Mode':<8} {'KA':<8} {'d':>2}  "
          f"{'Key[21..33]':<13} | {'Key[63..73]'}")
    print("  " + "-" * 108)
    for rank, row in enumerate(res_a["top_unique_ks"], 1):
        comb, m_ll, bg, tg, pt_n, ct_n, mode_n, ka_t, delta, s1, s2 = row
        print(
            f"  {rank:>2} {comb:>6.3f} {m_ll:>7.3f} {bg:>2} {tg:>2}  "
            f"{pt_n:<13} {ct_n:<13} {mode_n:<8} {ka_t:<8} {delta:>2}  "
            f"{s1:<13} | {s2}"
        )

    print("\n  Top 5 Unshifted (delta=0) Recovered Keystreams:")
    for rank, row in enumerate(res_a["top_unshifted"][:5], 1):
        comb, m_ll, bg, tg, pt_n, ct_n, mode_n, ka_t, delta, s1, s2 = row
        print(
            f"  {rank:>2} {comb:>6.3f} {m_ll:>7.3f} BG={bg:>2} TG={tg:>2}  "
            f"{pt_n}/{ct_n}/{mode_n}/{ka_t}  -> {s1} | {s2}"
        )

    res_b = run_part_b()
    print("\n" + "=" * 78)
    print("[Part B] Direct Running Key Slide Scan against Embedded Pre-1990 Texts")
    print(f"  Total alignments tested: {res_b['tested']:,} (FWD + REV x 6 modes)")
    print(f"  Best crib match        : {res_b['best_crib']}/24")
    print(f"  Elapsed                : {res_b['elapsed']:.2f}s")
    print("  Corpus lengths (A-Z)   :", ", ".join(f"{n}({l})" for n, l, _ in res_b["corpus_stats"]))

    print("\n  Top 10 Slide-Scan Hits:")
    print(f"  {'#':>2} {'Crib':>5} {'IoC':>7} {'MonoLL':>7}  "
          f"{'Source':<25} {'Variant':<16} {'Off':>4}  {'Plaintext[0..39]'}")
    print("  " + "-" * 108)
    for rank, row in enumerate(res_b["top_hits"], 1):
        m, ioc, m_ll, src, var, off, _kw, pt_snip = row
        print(
            f"  {rank:>2} {m:>2}/24 {ioc:>7.4f} {m_ll:>7.3f}  "
            f"{src:<25} {var:<16} {off:>4}  {pt_snip}"
        )

    total_tested = res_a["tested_total"] + res_b["tested"]
    best_pt_ioc = res_b["top_hits"][0][1] if res_b["top_hits"] else 0.0
    print("\n" + "=" * 78)
    print(f"SUMMARY: total_tested={total_tested:,} | Part B crib_best={res_b['best_crib']}/24 "
          f"| top_hit_ioc={best_pt_ioc:.4f} | total_time={res_a['elapsed'] + res_b['elapsed']:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
