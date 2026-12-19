"""Run the existing Rust Mode 9 search on public.tsv, freezing predictions before scoring."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "goal_lab/k4_rust_lab/src"
THREADS, STEPS, RESTARTS = 16, 100_000, 240


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(tmp):
    # Inject dataset inputs and observation-only instrumentation into a temporary
    # copy. Keep acceptance, parameters, route builder and production gates intact.
    common = (SRC / "common.rs").read_text(encoding="utf8")
    common = common.replace("let kb = K4_STR.as_bytes();",
                            'let ct = std::env::var("BLIND_CT").unwrap(); let kb = ct.as_bytes();')
    common = common.replace("let s = CRIB_PT_BYTES[i] - b'A';",
                            "let s = blind_crib[i] - b'A';")
    common = common.replace("let mut pt_std =",
                            'let blind_crib = std::env::var("BLIND_CRIB").unwrap().into_bytes(); let mut pt_std =')
    mode = (SRC / "english_guided_sa.rs").read_text(encoding="utf8")
    root_counter = "let total_evals = Arc::new(AtomicU64::new(0));"
    assert mode.count(root_counter) == 1
    mode = mode.replace(root_counter, "let raw_best = Mutex::new((f64::NEG_INFINITY, [0u8; N]));\n    " + root_counter)
    mode = mode.replace("let data = Arc::clone(&data);", "let raw_best = &raw_best; let data = Arc::clone(&data);")
    mode = mode.replace("let mut local_evals =", "let mut raw = (f64::NEG_INFINITY, [0u8; N]); let mut local_evals =")
    observe = "if cur_e > raw.0 || (cur_e == raw.0 && pt_buf < raw.1) {raw=(cur_e,pt_buf);}"
    assert mode.count("for step in 0..steps_per_restart") == mode.count("let delta = e2 - cur_e;") == 2
    mode = mode.replace("for step in 0..steps_per_restart", observe+"\n                        for step in 0..steps_per_restart")
    mode = mode.replace("let delta = e2 - cur_e;", observe.replace("cur_e","e2")+"\n                            let delta = e2 - cur_e;")
    mode = mode.replace("total_evals.fetch_add", "{ let mut top=raw_best.lock().unwrap(); if raw.0>top.0 || (raw.0==top.0 && raw.1<top.1) {*top=raw;} }\n                total_evals.fetch_add")
    mode = mode.replace("let gc = best_col.lock().unwrap();", '''let gc = best_col.lock().unwrap();
    let top = raw_best.lock().unwrap();
    assert!(top.0.is_finite());
    let gated = if gw.energy >= gc.energy { &*gw } else { &*gc };
    println!("BLIND|{}|{}|{}|{}", evals, pt_to_string(&top.1), gated.pt, if gated.pt.is_empty() { "none" } else if gw.energy >= gc.energy {"clock"} else {"columns"});''')
    (tmp/"common.rs").write_text(common,encoding="utf8")
    (tmp/"english_guided_sa.rs").write_text(mode,encoding="utf8")
    (tmp/"main.rs").write_text(f"mod common;mod english_guided_sa;fn main(){{english_guided_sa::run_english_guided_sa({THREADS},{STEPS},{RESTARTS});}}",encoding="utf8")
    exe = tmp/"benchmark.exe"
    subprocess.run(["rustc","--edition=2021","-Awarnings","-C","opt-level=3",str(tmp/"main.rs"),"-o",str(exe)],check=True)
    return exe


def solve():
    import os
    public = HERE/"public.tsv"
    with public.open(encoding="utf-8-sig",newline="") as f:
        cases = list(csv.DictReader(f,delimiter="\t"))
    assert len(cases)==len({c["id"] for c in cases})==30
    for c in cases:
        assert re.fullmatch("[A-Z]{97}",c["ciphertext"]) and re.fullmatch("[A-Z]{24}",c["crib"])
    out = HERE/"predictions_replay.json"
    if out.exists():
        raise FileExistsError(out)
    results = []
    with tempfile.TemporaryDirectory() as d:
        exe = build(Path(d))
        for n,c in enumerate(cases,1):
            log = subprocess.check_output([exe],text=True,env={**os.environ,"BLIND_CT":c["ciphertext"],"BLIND_CRIB":c["crib"]})
            line, = [s for s in log.splitlines() if s.startswith("BLIND|")]
            _, count, raw, passed, family = line.split("|")
            assert int(count)==THREADS*(STEPS+1)*RESTARTS and re.fullmatch("[A-Z]{97}",raw)
            assert (family=="none" and not passed) or re.fullmatch("[A-Z]{97}",passed)
            results.append(dict(id=c["id"],raw=raw,accepted=passed,family=family))
            print(f"{n}/30",flush=True)
    out.write_text(json.dumps(dict(public_hash=digest(public), evaluations_per_case=int(count),
                                  cases=results),indent=2),encoding="utf8")
    print("Predictions frozen",digest(out),flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        with tempfile.TemporaryDirectory() as d:
            build(Path(d))
    else:
        solve()
