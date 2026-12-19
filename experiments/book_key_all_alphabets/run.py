"""H127で書籍・位置・演算が決まった後、表を残さず列挙して英文を評価する。"""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np

from experiments.book_key_all_alphabets.enumerate_tables import alphabet_batches, canonical_table
from experiments.position40_book_keys.run import ARCHIVE, cipher_args, read_maps
from experiments.running_key_followup.symbolic_routes.verify_and_freeze import (
    decrypt_whole_message, encrypt_whole_message,
)
from k4.data import CRIB_CHARS, CRIB_MASK, K4_CIPHERTEXT, STD_ALPHABET as AZ


HERE = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "k4_book_key_all_alphabets"
CORPUS = Path(tempfile.gettempdir()) / "running_key_followup_corpus" / "alpha"
MAPS = read_maps()
CAL = sorted(CRIB_CHARS)
TRAIN = list(range(18)) + list(range(34, 60))
VALID = list(range(74, 94))
TABLE = None


def nums(word):
    return np.frombuffer(word.encode("ascii"), dtype=np.uint8).astype(np.int16) - 65


def word(row):
    return (np.asarray(row).astype(np.uint8) + 65).tobytes().decode("ascii")


def training_table():
    from experiments.gromark_plaintext_recovery import build_quadgrams as build
    WORK.mkdir(exist_ok=True)
    model = WORK / "quadgrams_train14.f32"
    manifest = json.loads((Path(build.__file__).with_name("quadgram_manifest.json")).read_text())
    if not model.exists():
        build.TMP_DIR = build.OUT_DIR = WORK
        build.PG_DIR = CORPUS
        build.main()
    assert hashlib.sha256(model.read_bytes()).hexdigest() == manifest["sha256"]
    return np.fromfile(model, dtype=np.float32)


def scores(plain):
    global TABLE
    if TABLE is None:
        TABLE = training_table()
    p = plain.astype(np.int32)
    q = ((p[:, :-3] * 26 + p[:, 1:-2]) * 26 + p[:, 2:-1]) * 26 + p[:, 3:]
    logs = TABLE[q]
    train = logs[:, TRAIN].sum(axis=1, dtype=np.float64)
    valid = logs[:, VALID].sum(axis=1, dtype=np.float64)
    return train / len(TRAIN), valid / len(VALID), (train + valid) / (len(TRAIN) + len(VALID))


def equations(c, k, mode):
    # 暗号文、平文、鍵の係数。定数は文字表の原点に吸収済み。
    signs = {"vig": (1, -1, -1), "beau": (-1, -1, 1), "var": (-1, 1, -1)}[mode]
    a = np.zeros((len(CAL), 26), dtype=np.int16)
    for row, pos in enumerate(CAL):
        for coefficient, letter in zip(signs, (c[pos], AZ.index(CRIB_CHARS[pos]), k[pos])):
            a[row, letter] += coefficient
    return a


def record_best(state, metric, train, valid, full, plaintexts, alphabets):
    column = train if metric == "training" else full
    maximum = float(column.max())
    old = state.get(metric)
    if old and old["score"] > maximum:
        return
    ties = np.flatnonzero(column == maximum)
    winner = min(ties, key=lambda i: alphabets[i].tobytes())
    chosen_alpha = word(alphabets[winner])
    total_ties = len(ties)
    if old and old["score"] == maximum:
        total_ties += old["ties"]
        if old["alphabet"] <= chosen_alpha:
            old["ties"] = total_ties
            return
    state[metric] = {"score": maximum, "ties": total_ties,
                     "train": float(train[winner]), "valid": float(valid[winner]),
                     "all": float(full[winner]), "alphabet": chosen_alpha,
                     "plaintext": word(plaintexts[winner])}


def analyze(job):
    group, idx, h, ct, replicas = job
    _, cp, kp = MAPS[h["map_id"]]
    original = nums(ct)[cp]
    key = nums(h["window"])[kp]
    matrix = equations(original, key, h["mode"])
    rank = np.argsort(nums(h["alphabet"]))
    canonical = canonical_table(matrix, rank)
    assert np.all(matrix @ canonical % 26 == 0)
    ciphertexts = [original]
    unknown = [i for i in range(97) if i not in CRIB_CHARS]
    for seed in range(replicas):
        copy = original.copy()
        shuffled = random.Random(1420000 + 10000 * seed + idx).sample(unknown, len(unknown))
        copy[unknown] = copy[shuffled]
        ciphertexts.append(copy)
    states = [{} for _ in ciphertexts]
    count = found = 0
    at_forty = set()
    crib = nums("".join(CRIB_CHARS[i] for i in CAL))
    for tables in alphabet_batches(matrix):
        count += len(tables)
        found += int(np.all(tables == canonical, axis=1).sum())
        inverse = np.argsort(tables, axis=1).astype(np.uint8)
        key_ranks = tables[:, key]
        for cipher, state in zip(ciphertexts, states, strict=True):
            c = tables[:, cipher]
            if h["mode"] == "vig":
                diff = c - key_ranks
            elif h["mode"] == "beau":
                diff = key_ranks - c
            else:
                diff = c + key_ranks
            p = np.take_along_axis(inverse, diff % 26, axis=1)
            assert np.all(p[:, CAL] == crib)
            if state is states[0]:
                at_forty.update(int(ch) for ch in np.unique(p[:, 39]))
            train, valid, full = scores(p)
            record_best(state, "training", train, valid, full, p, inverse)
            record_best(state, "diagnostic", train, valid, full, p, inverse)
    assert found == 1, (group, idx, h, count, found)
    for cipher, state in zip(ciphertexts, states, strict=True):
        actual_ct = word(cipher[np.argsort(cp)])
        for best in state.values():
            args = cipher_args(h, MAPS, best["alphabet"])
            assert decrypt_whole_message(actual_ct, *args) == best["plaintext"]
            assert encrypt_whole_message(best["plaintext"], *args) == actual_ct
    return {"group": group, "id": idx, "count": count, "states": states,
            "at_forty": "".join(AZ[i] for i in sorted(at_forty)),
            "ref_calibration": bool(h.get("planted") in (None, states[0]["training"]["plaintext"])),
            "meta": {k: h[k] for k in ("book", "offset", "map_id", "mode")}}


def positive_jobs(hits, rng):
    books = [(CORPUS / f"pg{i}.alpha").read_text().strip() for i in (120, 36)]
    jobs = []
    for i in range(12):
        h = dict(hits[rng.randrange(len(hits))])
        text = books[i % 2]
        start = rng.randrange(len(text) - 96)
        plain = [c if mask == "?" else mask for c, mask in zip(text[start:start + 97], CRIB_MASK)]
        h["planted"] = "".join(plain)
        h["alphabet"] = "".join(rng.sample(AZ, 26))
        cipher = encrypt_whole_message(h["planted"], *cipher_args(h, MAPS, h["alphabet"]))
        jobs.append(("positive", i, h, cipher, 0))
    return jobs


def load_jobs():
    hits = json.loads((ARCHIVE / "stage2_k4_hits_scored.json").read_text())
    jobs = [("real", idx, h, K4_CIPHERTEXT, 3) for idx, h in enumerate(hits)]
    for i in range(3):
        base = ARCHIVE / "stage2_controls" / f"shuffle_{i}"
        ct = base.with_suffix(".ct.txt").read_text().strip()
        hits_control = json.loads(base.with_suffix(".scored.json").read_text())
        jobs += [(f"archive{i}", j, h, ct, 0) for j, h in enumerate(hits_control)]
    return jobs + positive_jobs(hits, random.Random(142))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    training_table()
    jobs = load_jobs()
    checkpoint = WORK / "enumerated_with_domains.jsonl"
    done = set()
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            row = json.loads(line)
            done.add((row["group"], row["id"]))
    pending = [j for j in jobs if j[:2] not in done]
    if args.limit is not None:
        pending = pending[:args.limit]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool, checkpoint.open("a") as out:
        futures = {pool.submit(analyze, j): j[:2] for j in pending}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            obj = future.result()
            out.write(json.dumps(obj, separators=(",", ":")) + "\n")
            out.flush()
            if index % 50 == 0 or index == len(pending):
                print(f"{index}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
