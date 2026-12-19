"""Run H72 unchanged except for a source-defined keyword list and two threads.

The keys are the individual printed words and adjacent pairs in K1..K3 from
k4.k123, plus the literal title KRYPTOS. Restrict to lengths 4..16 matching
the Rust solver. Score only distinct cyclic keys not already present in ENABLE1;
PALIMPSEST and ABSCISSA are retained as separately counted positive controls.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from k4.k123 import build_k123_payload


HERE = Path(__file__).resolve().parent
SRC = HERE / "h72_rust_dict_trifid/src/main.rs"
DICT = HERE.parent / "data/enable1_4_16.txt"
CONTROLS = {"PALIMPSEST", "ABSCISSA"}


def cycle(word):
    return next(word[:p] for p in range(1,len(word)+1)
                if len(word)%p==0 and word[:p]*(len(word)//p)==word)


def main():
    words = {"KRYPTOS"}
    for section in build_k123_payload().values():
        if isinstance(section,dict) and "readable_plaintext" in section:
            tokens = re.findall("[A-Z]+",section["readable_plaintext"])
            words.update(tokens)
            words.update(a+b for a,b in zip(tokens,tokens[1:]))
    words = {w for w in words if 4<=len(w)<=16}
    covered = {cycle(w) for w in DICT.read_text().splitlines()}
    unique = {}
    for w in sorted(words):
        if cycle(w) not in covered:
            unique.setdefault(cycle(w), w)
    new = sorted(unique.values())
    source = SRC.read_text(encoding="utf8")
    start = source.index("    let candidates = [",source.index("fn load_wordlist"))
    end = source.index("    let content =", start)
    adapted = source[:start] + '    let path=std::env::args().nth(1).unwrap();\n' + source[end:]
    assert adapted.count("const NUM_THREADS: usize = 16;")==1
    adapted = adapted.replace("const NUM_THREADS: usize = 16;", "const NUM_THREADS: usize = 2;")
    with tempfile.TemporaryDirectory() as temp:
        directory=Path(temp)
        rs=directory/"main.rs"
        rs.write_text(adapted,encoding="utf8")
        exe=directory/"scan.exe"
        subprocess.run(["rustc","--edition=2021","-C","opt-level=3","-Awarnings",str(rs),"-o",str(exe)],check=True)
        keyfile=directory/"keys.txt"
        actual=sorted(set(new)|CONTROLS)
        keyfile.write_text("\n".join(actual)+"\n",encoding="ascii")
        log=subprocess.check_output([exe,keyfile],encoding="utf8")
    line=next(x for x in log.splitlines() if x.startswith("GRAND TOTAL:"))
    tested, excluded=map(int,re.search(r"(\d+) tested \| (\d+) proved",line).groups())
    assert tested==len(actual)*6*(95+len_bifid_schedules(log))
    assert log.count("[PASS]")==2
    result=dict(source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),filtered_candidates=len(words),
                new_keys=new, controls=sorted(CONTROLS), total_including_controls=tested,
                new_configs=len(new)*tested//len(actual), impossible_including_controls=excluded,
                solver_counts=[x.strip() for x in log.splitlines() if "UNSAT=" in x or "mode=" in x])
    HERE.joinpath("h72_source_keys_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(len(new), "new keys", line)


def len_bifid_schedules(log):
    return int(re.search(r"Trifid scheds, (\d+) Bifid scheds",log).group(1))


if __name__=="__main__":
    main()
