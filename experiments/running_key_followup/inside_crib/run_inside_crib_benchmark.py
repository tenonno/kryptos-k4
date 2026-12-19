"""Strictly blinded runner for the unconditioned inside-crib multi-restart
benchmark (168 trials) AND the single frozen Real-K4 replay + 30 matched
whole-pipeline K4 shuffles.

Blinding guarantees:
  - Reads ONLY `dataset/public_bc_only.tsv`, `protocol_frozen.json`, and
    `identification/lm_bigram.npz`.
  - NEVER reads `dataset/truth.json` or any ENE truth.
  - Verifies `public_bc_only.tsv` SHA-256 against `protocol_frozen.json` before running.
  - Strictly enforces <= 2 worker processes with OMP_NUM_THREADS=1 per worker.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP_ROOT = ROOT.parent
ID_DIR = EXP_ROOT / "identification"
INT_DIR = EXP_ROOT / "interrupted_key"
for _d in (str(ROOT), str(ID_DIR), str(INT_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from exact_models import exact_rk_inference, logsumexp_1d
from inside_crib_models import exact_uncond_multireset
from interrupted_models import exact_multireset_hmm

ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {ch: i for i, ch in enumerate(ALPHA)}
K4_CT = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
LM_PATH = ID_DIR / "lm_bigram.npz"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _mix_uncond(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    periods: list[int],
    log_pi: np.ndarray,
    log_T: np.ndarray,
    hazard_lam: float,
    r_max: int,
    r_in_max: int,
    u_max_exact: int,
    anchored_start: bool,
    key_prior: str,
    ene_start: int,
    ene_end: int,
    need_posteriors: bool = True,
) -> dict[str, Any]:
    """Uniform mixture over periods `p in periods` for `exact_uncond_multireset`."""
    log_prior_p = -math.log(len(periods))
    comp_lps: list[float] = []
    comp_p: list[int] = []
    comp_rcs: list[np.ndarray] = []
    comp_rins: list[np.ndarray] = []
    comp_rps: list[np.ndarray] = []
    comp_ene_margs: list[np.ndarray] = []
    tot_feas = 0
    tot_skip = 0
    per_p_logp: dict[str, float] = {}

    for p in periods:
        res = exact_uncond_multireset(
            ct, bc_start, bc_vals, mode, p, log_pi, log_T,
            hazard_lam=hazard_lam, r_max=r_max, r_in_max=r_in_max,
            u_max_exact=u_max_exact, anchored_start=anchored_start,
            key_prior=key_prior, need_posteriors=need_posteriors,
        )
        tot_feas += int(res["feasible_trajectories"])
        tot_skip += int(res["skipped_high_u_trajectories"])
        lp = float(res["log_p_c_given_bc"])
        per_p_logp[str(p)] = lp if math.isfinite(lp) else None
        if res["feasible"] and math.isfinite(lp):
            comp_lps.append(log_prior_p + lp)
            comp_p.append(p)
            if need_posteriors and res["restart_count_post"] is not None:
                comp_rcs.append(res["restart_count_post"])
                comp_rins.append(res["inside_bc_restart_post"])
                comp_rps.append(res["restart_pos_post"])
                comp_ene_margs.append(res["posterior_marginals"][ene_start:ene_end])

    if not comp_lps:
        return {
            "feasible": False,
            "log_p": -math.inf,
            "feasible_trajectories": tot_feas,
            "skipped_high_u_trajectories": tot_skip,
            "per_p_logp": per_p_logp,
            "p_post": None,
            "rc_post": None,
            "rin_post": None,
            "rpos_post": None,
            "ene_marg": None,
        }

    arr = np.array(comp_lps, dtype=np.float64)
    lse = logsumexp_1d(arr)
    w = np.exp(arr - lse)
    p_post = {str(p): round(float(wi), 6) for p, wi in zip(comp_p, w)}

    rc_post = rin_post = rpos_post = ene_marg = None
    if need_posteriors and comp_rcs:
        rc_post = [round(float(x), 6) for x in np.sum(w[:, None] * np.stack(comp_rcs, axis=0), axis=0)]
        rin_post = [round(float(x), 6) for x in np.sum(w[:, None] * np.stack(comp_rins, axis=0), axis=0)]
        rpos_post = [round(float(x), 5) for x in np.sum(w[:, None] * np.stack(comp_rps, axis=0), axis=0)]
        em = np.sum(w[:, None, None] * np.stack(comp_ene_margs, axis=0), axis=0)
        em /= em.sum(axis=1, keepdims=True)
        ene_marg = np.round(em, 6).tolist()

    return {
        "feasible": True,
        "log_p": float(lse),
        "feasible_trajectories": tot_feas,
        "skipped_high_u_trajectories": tot_skip,
        "per_p_logp": per_p_logp,
        "p_post": p_post,
        "rc_post": rc_post,
        "rin_post": rin_post,
        "rpos_post": rpos_post,
        "ene_marg": ene_marg,
    }


def _mix_clean_bc_mra(
    ct: np.ndarray,
    bc_start: int,
    bc_vals: np.ndarray,
    mode: str,
    periods: list[int],
    log_pi: np.ndarray,
    log_T: np.ndarray,
    hazard_lam: float,
    r_max: int,
    anchored_start: bool,
    key_prior: str,
    ene_start: int,
    ene_end: int,
    need_posteriors: bool = True,
) -> dict[str, Any]:
    """Uniform mixture over `p in periods` for the previous clean-BC `interrupted_key` model."""
    log_prior_p = -math.log(len(periods))
    comp_lps: list[float] = []
    comp_ene_margs: list[np.ndarray] = []
    comp_rps: list[np.ndarray] = []
    for p in periods:
        res = exact_multireset_hmm(
            ct, bc_start, bc_vals, mode, p, log_pi, log_T,
            hazard_lam=hazard_lam, r_max=r_max, anchored_start=anchored_start,
            key_prior=key_prior, need_posteriors=need_posteriors,
        )
        lp = float(res["log_p_c_given_bc"])
        if res["feasible"] and math.isfinite(lp):
            comp_lps.append(log_prior_p + lp)
            if need_posteriors and res["posterior_marginals"] is not None:
                comp_ene_margs.append(res["posterior_marginals"][ene_start:ene_end])
                comp_rps.append(res["restart_pos_post"])

    if not comp_lps:
        return {"feasible": False, "log_p": -math.inf, "rpos_post": None, "ene_marg": None}

    arr = np.array(comp_lps, dtype=np.float64)
    lse = logsumexp_1d(arr)
    w = np.exp(arr - lse)
    ene_marg = rpos_post = None
    if need_posteriors and comp_ene_margs:
        em = np.sum(w[:, None, None] * np.stack(comp_ene_margs, axis=0), axis=0)
        em /= em.sum(axis=1, keepdims=True)
        ene_marg = np.round(em, 6).tolist()
        rpos_post = [round(float(x), 5) for x in np.sum(w[:, None] * np.stack(comp_rps, axis=0), axis=0)]
    return {"feasible": True, "log_p": float(lse), "rpos_post": rpos_post, "ene_marg": ene_marg}


_WORKER_LM: dict[str, np.ndarray] | None = None


def _get_lm() -> tuple[np.ndarray, np.ndarray]:
    global _WORKER_LM
    if _WORKER_LM is None:
        d = np.load(LM_PATH)
        _WORKER_LM = {"log_pi": d["log_pi"], "log_T": d["log_T"]}
    return _WORKER_LM["log_pi"], _WORKER_LM["log_T"]


def _eval_one_trial(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    log_pi, log_T = _get_lm()
    ct = np.array([A2I[ch] for ch in task["ciphertext"]], dtype=np.int64)
    bc_vals = np.array([A2I[ch] for ch in task["bc_text"]], dtype=np.int64)
    bc_start = int(task["bc_start"])
    ene_start = int(task["ene_start"])
    ene_end = ene_start + int(task["ene_len"])
    periods = task["periods"]
    lam = float(task["hazard_lam"])
    r_max = int(task["r_max"])
    r_in_max = int(task["r_in_max"])
    u_max = int(task["u_max_exact"])
    mode = "vigenere"

    lp_null = -(len(ct) - len(bc_vals)) * math.log(26.0)
    rk = exact_rk_inference(ct, bc_start, bc_vals, mode, log_pi, log_T)
    lp_rk = float(rk["log_p_c_given_bc"])
    rk_ene = np.round(rk["posterior_marginals"][ene_start:ene_end], 6).tolist()

    clean_mra = _mix_clean_bc_mra(
        ct, bc_start, bc_vals, mode, periods, log_pi, log_T,
        lam, r_max, True, "english", ene_start, ene_end, True,
    )
    uncond_anch_eng = _mix_uncond(
        ct, bc_start, bc_vals, mode, periods, log_pi, log_T,
        lam, r_max, r_in_max, u_max, True, "english", ene_start, ene_end, True,
    )
    uncond_anch_uni = _mix_uncond(
        ct, bc_start, bc_vals, mode, periods, log_pi, log_T,
        lam, r_max, r_in_max, u_max, True, "uniform", ene_start, ene_end, False,
    )
    uncond_free_eng = _mix_uncond(
        ct, bc_start, bc_vals, mode, periods, log_pi, log_T,
        lam, r_max, r_in_max, u_max, False, "english", ene_start, ene_end, True,
    )

    dt = time.perf_counter() - t0
    return {
        "trial_id": task["trial_id"],
        "elapsed_sec": round(dt, 4),
        "log_p_null": lp_null,
        "log_p_rk": lp_rk,
        "rk_ene_marg": rk_ene,
        "clean_bc_mra": {
            "feasible": clean_mra["feasible"],
            "log_p": clean_mra["log_p"] if math.isfinite(clean_mra["log_p"]) else None,
            "rpos_post": clean_mra["rpos_post"],
            "ene_marg": clean_mra["ene_marg"],
        },
        "uncond_anch_eng": {
            "feasible": uncond_anch_eng["feasible"],
            "log_p": uncond_anch_eng["log_p"] if math.isfinite(uncond_anch_eng["log_p"]) else None,
            "feasible_trajectories": uncond_anch_eng["feasible_trajectories"],
            "skipped_high_u_trajectories": uncond_anch_eng["skipped_high_u_trajectories"],
            "per_p_logp": uncond_anch_eng["per_p_logp"],
            "p_post": uncond_anch_eng["p_post"],
            "rc_post": uncond_anch_eng["rc_post"],
            "rin_post": uncond_anch_eng["rin_post"],
            "rpos_post": uncond_anch_eng["rpos_post"],
            "ene_marg": uncond_anch_eng["ene_marg"],
        },
        "uncond_anch_uni": {
            "feasible": uncond_anch_uni["feasible"],
            "log_p": uncond_anch_uni["log_p"] if math.isfinite(uncond_anch_uni["log_p"]) else None,
            "feasible_trajectories": uncond_anch_uni["feasible_trajectories"],
            "skipped_high_u_trajectories": uncond_anch_uni["skipped_high_u_trajectories"],
        },
        "uncond_free_eng": {
            "feasible": uncond_free_eng["feasible"],
            "log_p": uncond_free_eng["log_p"] if math.isfinite(uncond_free_eng["log_p"]) else None,
            "feasible_trajectories": uncond_free_eng["feasible_trajectories"],
            "skipped_high_u_trajectories": uncond_free_eng["skipped_high_u_trajectories"],
            "p_post": uncond_free_eng["p_post"],
            "rc_post": uncond_free_eng["rc_post"],
            "rin_post": uncond_free_eng["rin_post"],
            "rpos_post": uncond_free_eng["rpos_post"],
            "ene_marg": uncond_free_eng["ene_marg"],
        },
    }


def _eval_k4_ct(ct_str: str, proto: dict[str, Any], need_post: bool) -> dict[str, Any]:
    log_pi, log_T = _get_lm()
    ct = np.array([A2I[ch] for ch in ct_str], dtype=np.int64)
    bc_vals = np.array([A2I[ch] for ch in "BERLINCLOCK"], dtype=np.int64)
    bc_start, ene_start, ene_end = 63, 21, 34
    mf = proto["model_family_frozen"]
    periods = mf["periods"]
    lam = float(mf["hazard_lam"])
    r_max = int(mf["r_max"])
    r_in_max = int(mf["r_in_max"])
    u_max = int(mf["u_max_exact"])
    modes = mf["modes_k4_replay"]

    lp_null = -(len(ct) - len(bc_vals)) * math.log(26.0)
    out: dict[str, Any] = {"log_p_null": lp_null, "by_mode": {}}
    for mode in modes:
        rk = exact_rk_inference(ct, bc_start, bc_vals, mode, log_pi, log_T)
        clean_mra = _mix_clean_bc_mra(ct, bc_start, bc_vals, mode, periods, log_pi, log_T, lam, r_max, True, "english", ene_start, ene_end, False)
        u_ae = _mix_uncond(ct, bc_start, bc_vals, mode, periods, log_pi, log_T, lam, r_max, r_in_max, u_max, True, "english", ene_start, ene_end, need_post)
        u_au = _mix_uncond(ct, bc_start, bc_vals, mode, periods, log_pi, log_T, lam, r_max, r_in_max, u_max, True, "uniform", ene_start, ene_end, False)
        u_fe = _mix_uncond(ct, bc_start, bc_vals, mode, periods, log_pi, log_T, lam, r_max, r_in_max, u_max, False, "english", ene_start, ene_end, need_post)
        out["by_mode"][mode] = {
            "log_p_rk": float(rk["log_p_c_given_bc"]),
            "bf_rk_vs_null": float(rk["log_p_c_given_bc"]) - lp_null,
            "clean_bc_mra_feasible": clean_mra["feasible"],
            "clean_bc_mra_log_p": clean_mra["log_p"] if math.isfinite(clean_mra["log_p"]) else None,
            "uncond_anch_eng": {
                "feasible": u_ae["feasible"],
                "log_p": u_ae["log_p"] if math.isfinite(u_ae["log_p"]) else None,
                "bf_vs_null": (u_ae["log_p"] - lp_null) if math.isfinite(u_ae["log_p"]) else None,
                "feasible_trajectories": u_ae["feasible_trajectories"],
                "skipped_high_u_trajectories": u_ae["skipped_high_u_trajectories"],
                "per_p_logp": u_ae["per_p_logp"],
                "p_post": u_ae["p_post"],
                "rc_post": u_ae["rc_post"],
                "rin_post": u_ae["rin_post"],
                "rpos_post": u_ae["rpos_post"],
            },
            "uncond_anch_uni": {
                "feasible": u_au["feasible"],
                "log_p": u_au["log_p"] if math.isfinite(u_au["log_p"]) else None,
                "bf_vs_null": (u_au["log_p"] - lp_null) if math.isfinite(u_au["log_p"]) else None,
                "feasible_trajectories": u_au["feasible_trajectories"],
                "skipped_high_u_trajectories": u_au["skipped_high_u_trajectories"],
            },
            "uncond_free_eng": {
                "feasible": u_fe["feasible"],
                "log_p": u_fe["log_p"] if math.isfinite(u_fe["log_p"]) else None,
                "bf_vs_null": (u_fe["log_p"] - lp_null) if math.isfinite(u_fe["log_p"]) else None,
                "feasible_trajectories": u_fe["feasible_trajectories"],
                "skipped_high_u_trajectories": u_fe["skipped_high_u_trajectories"],
                "p_post": u_fe["p_post"],
                "rc_post": u_fe["rc_post"],
                "rin_post": u_fe["rin_post"],
            },
        }
    return out


def main() -> None:
    t_wall0 = time.perf_counter()
    proto = json.loads((ROOT / "protocol_frozen.json").read_text(encoding="utf-8"))
    pub_path = ROOT / "dataset" / "public_bc_only.tsv"
    assert sha256_file(pub_path) == proto["artifacts_sha256"]["public_bc_only.tsv"], "Frozen TSV SHA-256 mismatch!"

    mf = proto["model_family_frozen"]
    lines = pub_path.read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split("\t")
    tasks = []
    for line in lines[1:]:
        row = dict(zip(header, line.split("\t")))
        row["periods"] = mf["periods"]
        row["hazard_lam"] = mf["hazard_lam"]
        row["r_max"] = mf["r_max"]
        row["r_in_max"] = mf["r_in_max"]
        row["u_max_exact"] = mf["u_max_exact"]
        tasks.append(row)

    out_jsonl = RESULTS_DIR / "blinded_predictions.jsonl"
    done_ids: set[str] = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["trial_id"])

    todo = [t for t in tasks if t["trial_id"] not in done_ids]
    print(f"Running {len(todo)}/{len(tasks)} blinded trials on max_workers=2 ...", flush=True)

    with out_jsonl.open("a", encoding="utf-8") as fout:
        with ProcessPoolExecutor(max_workers=2) as ex:
            futs = {ex.submit(_eval_one_trial, t): t["trial_id"] for t in todo}
            completed = len(done_ids)
            for fut in as_completed(futs):
                rec = fut.result()
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                completed += 1
                if completed % 24 == 0 or completed == len(tasks):
                    print(f"  [{completed}/{len(tasks)}] elapsed={time.perf_counter()-t_wall0:.1f}s last={rec['trial_id']} ({rec['elapsed_sec']}s)", flush=True)

    bench_sec = time.perf_counter() - t_wall0

    # Single frozen Real-K4 replay + 30 matched whole-pipeline K4 shuffles
    t_k4_0 = time.perf_counter()
    print("Running single frozen Real-K4 replay + 30 matched K4 shuffles ...", flush=True)
    real_k4 = _eval_k4_ct(K4_CT, proto, need_post=True)

    rng = np.random.default_rng(int(mf["k4_shuffle_seed"]))
    n_shuf = int(mf["k4_matched_shuffles"])
    shuf_cts = []
    for _ in range(n_shuf):
        chars = list(K4_CT)
        rng.shuffle(chars)
        shuf_cts.append("".join(chars))

    shuf_results = [_eval_k4_ct(s_ct, proto, need_post=False) for s_ct in shuf_cts]
    k4_sec = time.perf_counter() - t_k4_0

    k4_out = {
        "replayed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_frozen_at_utc": proto["frozen_at_utc"],
        "public_tsv_sha256": proto["artifacts_sha256"]["public_bc_only.tsv"],
        "benchmark_compute_sec": round(bench_sec, 2),
        "k4_replay_and_shuffles_sec": round(k4_sec, 2),
        "real_k4": real_k4,
        "matched_k4_shuffles_n": n_shuf,
        "matched_k4_shuffles": shuf_results,
    }
    (RESULTS_DIR / "k4_frozen_replay.json").write_text(json.dumps(k4_out, indent=2), encoding="utf-8")
    print(f"DONE! benchmark={bench_sec:.1f}s, k4_replay+30shuf={k4_sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
