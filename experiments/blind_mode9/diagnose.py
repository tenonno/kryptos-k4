"""Post-grading diagnostic. Compare the engine's objective on truth and its top output."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from run import HERE, SRC, digest
from validate_blind_mode9 import decrypt_independent, reconstruct_clock, reconstruct_columns


def given_route(entry):
    route = (reconstruct_clock if entry["family"] == "clock" else reconstruct_columns)(entry)
    alphabet = entry["alphabet"]
    mode, period = entry["mode"], entry["period"]
    key = [None] * period
    for i, plain in zip((*range(21, 34), *range(63, 74)), entry["crib"]):
        c, p = alphabet.index(entry["ciphertext"][route[i]]), alphabet.index(plain)
        k = (c - p, c + p, p - c)[mode] % 26
        slot = (route[i] if entry["sub_on_ct"] else i) % period
        assert key[slot] in (None, k)
        key[slot] = k
    missing = [i for i, k in enumerate(key) if k is None]
    fitted = "".join(alphabet[k if k is not None else 0] for k in key)
    text = decrypt_independent(entry["ciphertext"], route, alphabet, mode, fitted, entry["sub_on_ct"])
    return dict(unseen_key_slots=missing, given_route_exact=text == entry["plaintext"])


def main():
    scores = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    for file, key in (("answers.json", "answers_hash"), ("predictions.json", "predictions_hash"),
                      ("public.tsv", "public_hash")):
        assert digest(HERE / file) == scores[key]
    answers = json.loads((HERE / "answers.json").read_text(encoding="utf-8-sig"))
    predictions = json.loads((HERE / "predictions.json").read_text(encoding="utf8"))
    replay = json.loads((HERE / "predictions_replay.json").read_text(encoding="utf8"))
    guesses = {item["id"]: item["raw"] for item in replay["cases"]}
    frozen = {item["id"]: item for item in predictions["cases"]}
    assert len(guesses) == len(frozen) == 30 and guesses.keys() == frozen.keys()
    assert replay["public_hash"] == scores["public_hash"]
    same = sum((c["accepted"], c["family"]) == (frozen[c["id"]]["accepted"], frozen[c["id"]]["family"]) for c in replay["cases"])
    with (HERE / "public.tsv").open(encoding="utf-8-sig", newline="") as stream:
        cribs = {item["id"]: item["crib"] for item in csv.DictReader(stream, delimiter="\t")}
    # Call the original scorers on the two plaintexts directly. A planted
    # plaintext's ideal score need not be assigned by the engine when some key
    # residues are unconstrained: the engine fills unused slots with zero.
    driver = """
mod common;
use std::io::{self, BufRead};

fn main() {
    let d = common::K4Data::new();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (p,h) = line.split_once(' ').unwrap();
        let mut v=[0u8;common::N];
        for (i,c) in p.bytes().enumerate() {v[i]=c-b'A';}
        let sc=common::CRIB_POS.iter().enumerate().filter(|(j,i)| p.as_bytes()[**i] == h.as_bytes()[*j]).count();
        let bg = common::compute_bigram_score(&v, &d.bigram);
        let ioc = common::compute_ioc(&v);
        let energy = 4.0*sc as f64 + 12.0*(bg as f64+8.5) + 160.0*ioc;
        let hidden: Vec<_> = (0..common::N-1).filter(|i| !common::CRIB_POS.contains(i)
            && !common::CRIB_POS.contains(&(i+1))).collect();
        assert_eq!(hidden.len(), 70);
        let held_bg = hidden.iter().map(|&i| d.bigram[v[i] as usize][v[i+1] as usize] as f64).sum::<f64>() / 70.0;
        println!("{} {} {} {} {}",sc,bg,ioc,energy,held_bg);
    }
}
"""
    rows = []
    positives = [a for a in answers if a["family"] != "random"]
    for a in positives:
        i = a["id"]
        rows.extend(f"{text} {cribs[i]}" for text in (a["plaintext"], guesses[i], frozen[i]["accepted"]))
    negatives = [a for a in answers if a["family"] == "random"]
    for a in negatives:
        i = a["id"]
        rows.append(f"{frozen[i]['accepted']} {cribs[i]}")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "common.rs").write_bytes((SRC / "common.rs").read_bytes())
        (tmp / "main.rs").write_text(driver, encoding="utf8")
        exe = tmp / "compare.exe"
        subprocess.run(["rustc","--edition=2021","-Awarnings",str(tmp/"main.rs"),"-o",str(exe)],check=True)
        out = subprocess.check_output([exe],input="\n".join(rows)+"\n",text=True).splitlines()
    result = []
    for j,a in enumerate(positives):
        true,guess,gated = [list(map(float,line.split())) for line in out[3*j:3*j+3]]
        assert true[0] == 24
        result.append(dict(id=a["id"], family=a["family"], true_energy=true[3], raw_energy=guess[3],
                           true_bg=true[1], true_ioc=true[2], raw_crib=int(guess[0]),
                           gated_energy=gated[3], gated_crib=int(gated[0]), gated_hidden_bg=gated[4],
                           gated_exact=frozen[a["id"]]["accepted"] == a["plaintext"],
                           raw_bg=guess[1], raw_ioc=guess[2], raw_exact=guesses[a["id"]] == a["plaintext"],
                           **given_route(a)))
    negative_crib_hits = []
    for a, line in zip(negatives, out[3*len(positives):], strict=True):
        sc, bg, ioc, energy, held_bg = map(float, line.split())
        negative_crib_hits.append(dict(id=a["id"], accepted_crib_matches=int(sc),
                                       gated_energy=energy, gated_hidden_bg=held_bg))
    report = dict(replay_hash=digest(HERE/"predictions_replay.json"), matching_gated_predictions=same,
                  planted=result, negative_controls=negative_crib_hits)
    (HERE/"objective_check.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Matching frozen and replay gated predictions", same, "of 30")
    for family in ("clock","columns"):
        subset=[r for r in result if r["family"]==family]
        print(family, "true scores higher", sum(r["true_energy"]>r["raw_energy"] for r in subset), "of", len(subset))


if __name__ == "__main__":
    main()
