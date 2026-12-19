#!/usr/bin/env python3
"""Independent generator for the blind Mode 9 benchmark dataset."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

STD_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRYPTOS_ALPHABET = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
WIDTH_PAIRS = {
    7: (7, 8),
    8: (8, 9),
    9: (9, 10),
    10: (10, 11),
}
N = 97

# 20 distinct, coherent 97-letter English passages (A-Z only), zero K4 references.
PASSAGES = [
    "ANCIENTASTRONOMERSTRACKEDFAINTCOMETSACROSSWINTERSKIESUSINGSIMPLEBRASSRINGSANDCHARTSOFDISTANTSTARS",
    "DEEPOCEANCURRENTSCARRYWARMWATERFROMTROPICALBASINSTOWARDPOLARCOASTSSHAPINGLOCALWEATHERFORCENTURIES",
    "ALPINEWILDFLOWERSOPENQUICKLYAFTERTHESPRINGTHAWDRAWINGMOUNTAINBEESBEFORETHEFIRSTAUTUMNFROSTRETURNS",
    "LIMESTONEARCHESSUPPORTTHEWIDETIMBERROOFABOVETHEQUIETCOURTYARDWHEREVISITORSGATHERINCOOLSUMMERSHADE",
    "RIVERSEDIMENTSETTLESSLOWLYINTHINHORIZONTALLAYERSPRESERVINGDELICATELEAFIMPRINTSBENEATHTHEVALLEYBED",
    "SUDDENDROPSINBAROMETRICPRESSUREOFTENSIGNALCOASTALSTORMSFORMINGOVERWARMWATERSFARFROMTHEHARBORLIGHT",
    "MERCHANTSAILORSMEASUREDNOONALTITUDEWITHWOODENSEXTANTSTOESTIMATELATITUDEDURINGLONGOCEANVOYAGESHOME",
    "EARLYMAPMAKERSENGRAVEDCOPPERPLATESBYHANDSHOWINGMOUNTAINPASSESHARBORSOUNDINGSANDWINDINGTRADEROUTES",
    "CONCERTHALLDESIGNERSSHAPEWOODENPANELSSOTHATCLEARNOTESREACHEVERYBALCONYWITHOUTHARSHLINGERINGECHOES",
    "SKILLEDWATCHMAKERSBALANCEDTINYBRASSWHEELSANDCOILEDSPRINGSSOEACHPOCKETTIMEPIECEKEPTSTEADYTIMEDAILY",
    "BLACKSMITHSHEATEDCARBONSTEELINCHARCOALFORGESTHENQUENCHEDTHEGLOWINGBLADESINCOOLINGOILTOHARDENMETAL",
    "TERRACEDHILLSIDEFARMERSGUIDEDMOUNTAINSTREAMSTHROUGHSTONECHANNELSTOWATERGRAINFIELDSTHROUGHDROUGHTS",
    "MIGRATINGWARBLERSFOLLOWRIVERVALLEYSBYSTARLIGHTRESTINGINWILLOWGROVESATDAWNTOFEEDBEFOREFLYINGONWARD",
    "SEISMICSTATIONSAROUNDDORMANTVOLCANICCONESRECORDFAINTTREMORSCAUSEDBYRISINGMAGMAANDHEATEDVAPORBELOW",
    "FIELDWORKERSBRUSHEDFINEDESERTSANDFROMPAINTEDCLAYJARSUNCOVERINGTRADESEALSFROMANANCIENTHARBORMARKET",
    "COMPARINGOLDDICTIONARIESREVEALSHOWSPOKENWORDSDRIFTOVERCENTURIESASNEIGHBORINGTOWNSEXCHANGENEWTERMS",
    "TOWERINGCEDARSSHELTERMOSSYFORESTFLOORSTHATHOLDWINTERRAINANDSLOWLYFEEDCLEARCREEKSTHROUGHSUMMERHEAT",
    "UNDERGROUNDLIMESTONECAVERNSFILTERRAINWATEROVERMANYYEARSBEFOREITREAPPEARSASBRIGHTCOOLVALLEYSPRINGS",
    "COMPACTEDSNOWGRADUALLYTURNSINTODENSEBLUEICETHATCARVESBROADUSHAPEDVALLEYSACROSSSTEEPMOUNTAINRANGES",
    "POTTERSMIXEDRIVERCLAYWITHCRUSHEDQUARTZSHAPINGTHINBOWLSTHATWITHSTOODFIERCEKILNHEATWITHOUTANYCRACKS",
]


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, v in enumerate(perm):
        inv[v] = i
    return inv


def columnar_perm(n: int, width: int, col_order: list[int]) -> list[int]:
    out: list[int] = []
    for col in col_order:
        idx = col
        while idx < n:
            out.append(idx)
            idx += width
    return out


def build_clock_route(
    extra_first: bool,
    row_then_col: bool,
    col_order: list[int],
    rotations: list[int],
    invert: bool,
) -> list[int]:
    offset = 1 if extra_first else 0
    grid: list[int] = []
    if not row_then_col:
        for col in col_order:
            for row in range(4):
                grid.append(row * 24 + ((col + rotations[row]) % 24) + offset)
    else:
        for row in range(4):
            for col in col_order:
                grid.append(row * 24 + ((col + rotations[row]) % 24) + offset)
    f = ([0] + grid) if extra_first else (grid + [96])
    return invert_perm(f) if invert else f


def build_columns_route(
    widths: tuple[int, int],
    order_a: list[int],
    order_b: list[int],
    invert: bool,
) -> list[int]:
    a = columnar_perm(N, widths[0], order_a)
    b = columnar_perm(N, widths[1], order_b)
    f = [a[b[i]] for i in range(N)]
    return invert_perm(f) if invert else f


def encrypt_mode9(
    plaintext: str,
    f: list[int],
    alphabet: str,
    mode: int,
    key: str,
    sub_on_ct: bool,
) -> str:
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    ct = [""] * N
    for i in range(N):
        p = idx_map[plaintext[i]]
        pos = f[i] if sub_on_ct else i
        k = idx_map[key[pos % period]]
        if mode == 0:
            c = (p + k) % 26
        elif mode == 1:
            c = (k - p) % 26
        elif mode == 2:
            c = (p - k) % 26
        else:
            raise ValueError(f"Invalid mode: {mode}")
        ct[f[i]] = alphabet[c]
    return "".join(ct)


def decrypt_mode9(
    ciphertext: str,
    f: list[int],
    alphabet: str,
    mode: int,
    key: str,
    sub_on_ct: bool,
) -> str:
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    pt = [""] * N
    for i in range(N):
        c = idx_map[ciphertext[f[i]]]
        pos = f[i] if sub_on_ct else i
        k = idx_map[key[pos % period]]
        if mode == 0:
            p = (c - k) % 26
        elif mode == 1:
            p = (k - c) % 26
        elif mode == 2:
            p = (c + k) % 26
        else:
            raise ValueError(f"Invalid mode: {mode}")
        pt[i] = alphabet[p]
    return "".join(pt)


def extract_crib(plaintext: str) -> str:
    return plaintext[21:34] + plaintext[63:74]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_dataset(out_dir: Path) -> None:
    rng = secrets.SystemRandom()

    assert len(PASSAGES) == 20
    assert len(set(PASSAGES)) == 20
    for idx, p in enumerate(PASSAGES):
        assert len(p) == N, f"Passage {idx} length is {len(p)}, expected {N}"
        assert all("A" <= ch <= "Z" for ch in p), f"Passage {idx} has non A-Z chars"

    passages = list(PASSAGES)
    rng.shuffle(passages)

    planted_records: list[dict] = []
    seen_routes: set[tuple[int, ...]] = set()
    seen_pairs: set[tuple[int, int]] = set()

    # 10 clock cases (even restart in 0..239, tid in 0..15)
    for i in range(10):
        pt = passages[i]
        while True:
            restart = rng.randrange(0, 240, 2)
            tid = rng.randrange(0, 16)
            if (restart, tid) in seen_pairs:
                continue
            alphabet_id = (restart >> 1) & 1
            alphabet = KRYPTOS_ALPHABET if alphabet_id else STD_ALPHABET
            mode = (restart >> 2) % 3
            period = 5 + (restart + tid) % 8
            has_rotations = bool((restart >> 3) & 1)
            sub_on_ct = bool((restart >> 4) & 1)
            invert = bool((restart >> 5) & 1)
            row_then_col = bool((restart >> 6) & 1)
            extra_first = bool((restart >> 7) & 1)

            col_order = list(range(24))
            rng.shuffle(col_order)
            rotations = [rng.randrange(24) for _ in range(4)] if has_rotations else [0, 0, 0, 0]
            f = build_clock_route(extra_first, row_then_col, col_order, rotations, invert)
            f_tuple = tuple(f)
            if f_tuple in seen_routes:
                continue
            seen_routes.add(f_tuple)
            seen_pairs.add((restart, tid))
            break

        key = "".join(rng.choice(STD_ALPHABET) for _ in range(period))
        ct = encrypt_mode9(pt, f, alphabet, mode, key, sub_on_ct)
        pt_back = decrypt_mode9(ct, f, alphabet, mode, key, sub_on_ct)
        assert pt_back == pt

        planted_records.append(
            {
                "family": "clock",
                "plaintext": pt,
                "ciphertext": ct,
                "crib": extract_crib(pt),
                "restart": restart,
                "tid": tid,
                "alphabet_id": alphabet_id,
                "alphabet": alphabet,
                "mode": mode,
                "period": period,
                "key": key,
                "sub_on_ct": int(sub_on_ct),
                "invert": int(invert),
                "extra_first": int(extra_first),
                "has_rotations": int(has_rotations),
                "row_then_col": int(row_then_col),
                "col_order": col_order,
                "rotations": rotations,
            }
        )

    # 10 double-columnar cases (odd restart in 1..239, tid in 0..15, (restart+tid)%11 >= 7)
    for i in range(10, 20):
        pt = passages[i]
        while True:
            restart = rng.randrange(1, 240, 2)
            tid = rng.randrange(0, 16)
            width_idx = (restart + tid) % 11
            if width_idx < 7 or (restart, tid) in seen_pairs:
                continue
            alphabet_id = (restart >> 1) & 1
            alphabet = KRYPTOS_ALPHABET if alphabet_id else STD_ALPHABET
            mode = (restart >> 2) % 3
            period = 5 + (restart + tid) % 8
            sub_on_ct = bool((restart >> 4) & 1)
            invert = bool((restart >> 5) & 1)
            widths = WIDTH_PAIRS[width_idx]

            order_a = list(range(widths[0]))
            order_b = list(range(widths[1]))
            rng.shuffle(order_a)
            rng.shuffle(order_b)
            f = build_columns_route(widths, order_a, order_b, invert)
            f_tuple = tuple(f)
            if f_tuple in seen_routes:
                continue
            seen_routes.add(f_tuple)
            seen_pairs.add((restart, tid))
            break

        key = "".join(rng.choice(STD_ALPHABET) for _ in range(period))
        ct = encrypt_mode9(pt, f, alphabet, mode, key, sub_on_ct)
        pt_back = decrypt_mode9(ct, f, alphabet, mode, key, sub_on_ct)
        assert pt_back == pt

        planted_records.append(
            {
                "family": "columns",
                "plaintext": pt,
                "ciphertext": ct,
                "crib": extract_crib(pt),
                "restart": restart,
                "tid": tid,
                "alphabet_id": alphabet_id,
                "alphabet": alphabet,
                "mode": mode,
                "period": period,
                "key": key,
                "sub_on_ct": int(sub_on_ct),
                "invert": int(invert),
                "width_idx": width_idx,
                "widths": list(widths),
                "order_a": order_a,
                "order_b": order_b,
            }
        )

    # 10 negative cases: independently shuffle 10 distinct planted ciphertexts (5 clock, 5 columns)
    clock_indices = list(range(0, 10))
    columns_indices = list(range(10, 20))
    rng.shuffle(clock_indices)
    rng.shuffle(columns_indices)
    chosen_source_indices = clock_indices[:5] + columns_indices[:5]

    negative_records: list[dict] = []
    for src_idx in chosen_source_indices:
        src = planted_records[src_idx]
        chars = list(src["ciphertext"])
        while True:
            rng.shuffle(chars)
            shuffled_ct = "".join(chars)
            if shuffled_ct != src["ciphertext"]:
                break
        negative_records.append(
            {
                "family": "random",
                "plaintext": None,
                "ciphertext": shuffled_ct,
                "crib": src["crib"],
                "_source_ref": src,
            }
        )

    all_records = planted_records + negative_records
    rng.shuffle(all_records)

    # Assign unique opaque IDs after shuffling
    used_ids: set[str] = set()
    for rec in all_records:
        while True:
            cid = f"bm9_{secrets.token_hex(4)}"
            if cid not in used_ids:
                used_ids.add(cid)
                rec["id"] = cid
                break

    # Resolve source_id for negative cases after IDs are assigned
    answers: list[dict] = []
    for rec in all_records:
        entry = {"id": rec["id"], "family": rec["family"], "plaintext": rec["plaintext"]}
        for k, v in rec.items():
            if k in ("id", "family", "plaintext", "_source_ref"):
                continue
            entry[k] = v
        if "_source_ref" in rec:
            entry["source_id"] = rec["_source_ref"]["id"]
        answers.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    public_path = out_dir / "public.tsv"
    answers_path = out_dir / "answers.json"

    tsv_lines = ["id\tciphertext\tcrib"]
    for entry in answers:
        tsv_lines.append(f"{entry['id']}\t{entry['ciphertext']}\t{entry['crib']}")
    public_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    answers_path.write_text(
        json.dumps(answers, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    print(f"Generated {len(answers)} cases.")
    print(f"public.tsv SHA256:   {sha256_file(public_path)}")
    print(f"answers.json SHA256: {sha256_file(answers_path)}")


if __name__ == "__main__":
    generate_dataset(Path(__file__).resolve().parent)
