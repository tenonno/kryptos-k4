"""After collecting examiner hashes and freezing predictions: grade.py PUBLIC_SHA ANSWERS_SHA PREDICTIONS_SHA."""
import csv
import json
from statistics import mean
import sys

from run import HERE, digest


def grade(public_hash, answers_hash, predictions_hash):
    public, answers, predictions = [HERE/p for p in ("public.tsv","answers.json","predictions.json")]
    for path, wanted in zip((public,answers,predictions),(public_hash,answers_hash,predictions_hash)):
        assert digest(path)==wanted.lower(), path
    frozen = json.loads(predictions.read_text(encoding="utf8"))
    assert frozen["public_hash"]==digest(public)
    with public.open(encoding="utf-8-sig",newline="") as f:
        questions = {c["id"]:c for c in csv.DictReader(f,delimiter="\t")}
    truth = json.loads(answers.read_text(encoding="utf-8-sig"))
    guesses = {c["id"]:c for c in frozen["cases"]}
    assert len(truth)==len(guesses)==30 and set(questions)==set(guesses)=={c["id"] for c in truth}
    groups = {k:[] for k in ("clock","columns","random")}
    for answer in truth:
        label = answer["family"]
        g = guesses[answer["id"]]
        row = dict(id=answer["id"],family=label,accepted=bool(g["accepted"]),called_family=g["family"])
        if label != "random":
            p = answer["plaintext"]
            assert len(p)==97 and p[21:34]+p[63:74]==questions[answer["id"]]["crib"]
            indices = [i for i in range(97) if i not in range(21,34) and i not in range(63,74)]
            row.update(accepted_hidden=sum(g["accepted"][i]==p[i] for i in indices) if g["accepted"] else None,
                       accepted_exact=g["accepted"]==p)
        groups[label].append(row)
    totals = {}
    for k, rows in groups.items():
        assert len(rows)==10
        totals[k] = dict(count=len(rows), accepted=sum(r["accepted"] for r in rows))
        if k!="random":
            counts = [r["accepted_hidden"] for r in rows if r["accepted"]]
            totals[k].update(accepted_exact=sum(r["accepted_exact"] for r in rows),
                             accepted_hidden_mean=mean(counts) if counts else None,
                             accepted_hidden_range=[min(counts),max(counts)] if counts else None)
    result=dict(public_hash=public_hash,answers_hash=answers_hash,predictions_hash=predictions_hash,
                raw_status="Invalid observation in the frozen run: thread-local mutex shadowed the shared maximum.",
                totals=totals,cases=groups)
    (HERE/"results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    grade(*sys.argv[1:])
