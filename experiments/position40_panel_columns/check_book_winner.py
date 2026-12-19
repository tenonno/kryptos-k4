"""H133の首位窓の文字表を変えても銅板27行目のBが残るかを検算。"""

from collections import Counter
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.position40_book_keys.run import ARCHIVE, cipher_args, read_maps, verify
from experiments.running_key_followup.symbolic_routes.verify_and_freeze import encrypt_whole_message
from experiments.position40_panel_columns.run import SHORT, WIDTH, TARGET
from k4.data import K4_CIPHERTEXT, CRIB_CHARS, STD_ALPHABET as AZ

ROW = range(SHORT + WIDTH, SHORT + 2*WIDTH)


def domains(binary, ct, hit, maps):
    _, cp, kp = maps[hit["map_id"]]
    window = hit["window"]
    entries = "".join(ct[cp[i]]+ch+window[kp[i]] for i,ch in sorted(CRIB_CHARS.items()))
    queries = [f"{hit['mode']} {entries} {ct[cp[i]]}{window[kp[i]]}" for i in ROW]
    lines = subprocess.run([binary], text=True, input="\n".join(queries)+"\n",
                           capture_output=True, check=True).stdout.splitlines()
    out = {}
    for i,line in zip(ROW,lines,strict=True):
        out[i+1] = ""
        if line != "-":
            base,*answers = line.split()
            assert base != "?"
            for ch,alpha in zip(AZ,answers,strict=True):
                assert alpha != "?"
                if alpha != "-":
                    assert verify(ct,hit,maps,alpha)[i] == ch
                    out[i+1] += ch
    return out


def main():
    prior = HERE.parent/"position40_book_keys"
    top = json.loads((prior/"results.json").read_text())["K4"]["masked_top"]
    hit = json.loads((ARCHIVE/"stage2_k4_hits_scored.json").read_text())[top["index"]]
    assert all(top[k] == hit[k] for k in ("book","offset","map_id","mode"))
    maps = read_maps()
    pt = verify(K4_CIPHERTEXT,hit,maps,hit["alphabet"])
    assert pt == hit["plaintext"] and pt[TARGET] == "B"
    rng = random.Random(135)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/("domains.exe" if os.name=="nt" else "domains")
        subprocess.run(["rustc","--edition=2021","-O",str(prior/"domains.rs"),"-o",str(binary)],
                       cwd=tmp,check=True)
        real = domains(binary,K4_CIPHERTEXT,hit,maps)
        controls=[]
        for target in "BT":
            planted = list(pt)
            planted[TARGET] = target
            alpha = "".join(rng.sample(AZ,26))
            ct = encrypt_whole_message("".join(planted),*cipher_args(hit,maps,alpha))
            syn = domains(binary,ct,hit,maps)
            assert all(planted[i] in syn[i+1] for i in ROW)
            shuffled = "".join(rng.sample(K4_CIPHERTEXT,len(pt)))
            controls.append(dict(planted=target,synthetic=syn,shuffle=domains(binary,shuffled,hit,maps)))
    output = dict(winner=top, row_domains=real, forced_B=[i for i,v in real.items() if v=="B"],
                  representative_B=[i+1 for i in ROW if pt[i]=="B"],
                  ciphertext_row_counts=dict(sorted(Counter(K4_CIPHERTEXT[i] for i in ROW).items())),
                  controls=controls)
    (HERE/"book_comparison.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
