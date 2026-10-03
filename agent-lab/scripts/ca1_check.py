"""CA1 comparison layer check without training (hpcpfc_lab.ca1_check): familiar vs new positions,
drift under velocity noise, and arrival at a goal in retrieval mode.

Run from agent-lab/:
    .venv/bin/python -m scripts.ca1_check --config configs/ca1/ring1d.json
    .venv/bin/python -m scripts.ca1_check --config configs/ca1/torus2d.json --seeds 0

Prints tables (mean +- sd over seeds) and the construction checks K1-K6 per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_ca1_check_<config stem>/ with run_meta.json, report.txt, summary.json
and outputs_seed<s>.npz (per-position values of check 1, per-step values of checks 2 and 3).
Figures: scripts/plot_ca1.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.ca1_check import evaluate, load_ca1_config, run_ca1_check
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table


def _q(d: dict | None, key: str):
    return None if d is None else d[key]


def _rows(S: list[dict], section: str) -> list[list[dict]]:
    """Rows of a list-valued section across seeds: [[seed0 row, seed1 row, ...], ...]."""
    return [[s[section][i] for s in S] for i in range(len(S[0][section]))]


def format_report(per_seed: dict, checks: dict, cfg, prm, report_step: int) -> str:
    seeds = list(per_seed)
    S = [per_seed[s] for s in seeds]
    s0 = S[0]
    out = [f"seeds: {seeds}  (integers are listed per seed; floats are mean+-sd over seeds)",
           f"grid: periods {cfg.periods}, dim {cfg.dim}; Np {cfg.n_place}, Ns {cfg.n_sensory}, c {cfg.conn_prob}, "
           f"theta {cfg.theta}; main environment size {prm.env_size} (L = {s0['n_env']}, L/Np = {s0['env_over_Np']:.2f})",
           "CA1: s_hat = W_sp ReLU(W_pg g - theta) (linear), e = x - s_hat; e_mse = ||e||^2 / Ns; "
           f"'e != 0' means e_mse > {prm.e_zero_tol:g}",
           "control without comparison (s_hat alone): shat_off = ||s_hat - sign(s_hat)||^2 / Ns, "
           "shat_sq = ||s_hat||^2 / Ns", ""]

    out.append("== check 1: familiar (bound) vs new (never bound) positions, encode mode, exact path integration")
    rows = []
    for rs in _rows(S, "familiar_vs_new"):
        r0 = rs[0]
        rows.append([str(r0["n_env"]), f"{r0['env_over_Np']:.2f}",
                     stats([_q(r["fam_e_mse"], "max") for r in rs]), stats([_q(r["new_e_mse"], "min") for r in rs]),
                     stats([_q(r["new_e_mse"], "median") for r in rs]), stats([r["margin_e"] for r in rs]),
                     stats([r["auc_e"] for r in rs]),
                     stats([_q(r["fam_bit_err"], "median") for r in rs]), stats([_q(r["new_bit_err"], "median") for r in rs]),
                     stats([r["auc_shat_off"] for r in rs]), stats([r["auc_shat_sq"] for r in rs]),
                     stats([_q(r["fam_shat_sq"], "median") for r in rs]), stats([_q(r["new_shat_sq"], "median") for r in rs])])
    out.append(table(["L", "L/Np", "fam e max", "new e min", "new e med", "margin", "AUC e",
                      "fam bit med", "new bit med", "AUC shat_off", "AUC shat_sq", "fam shat_sq med", "new shat_sq med"], rows))
    out.append("margin = (new e min) - (familiar e max); AUC = P(new > familiar) (1 = fully separated, 0.5 = none). "
               "AUC shat_off / shat_sq: the same test using s_hat alone.\n")

    out.append("== check 2: P(e != 0) by step t, velocity noise q (encode mode, walks inside the environment)")
    drows = _rows(S, "drift")
    at = lambda rs, t, k: [next(a for a in r["at"] if a["t"] == t)[k] for r in rs]
    rows = [[f"q = {rs[0]['q']:g}"] + [stats(at(rs, t, "frac_e_nonzero")) for t in prm.checkpoints] for rs in drows]
    out.append(table(["condition"] + [f"t={t}" for t in prm.checkpoints], rows))
    t = report_step
    rows = [[f"q = {rs[0]['q']:g}", stats(at(rs, t, "frac_e_nonzero")), stats(at(rs, t, "frac_wrong")),
             stats(at(rs, t, "frac_nonzero_est_in_env")), stats(at(rs, t, "frac_nonzero_est_out_env")),
             stats(at(rs, t, "frac_nonzero_shat_clean"))] for rs in drows]
    out.append(f"\nat t = {t}:")
    out.append(table(["condition", "e != 0", "position wrong", "e != 0, estimate in env", "e != 0, estimate out of env",
                      "e != 0, s_hat clean"], rows))
    out.append("s_hat clean: shat_off <= tol, i.e. s_hat is a stored +-1 item and s_hat alone cannot show the error.")
    rows = []
    for rs in drows:
        if rs[0]["q"] == 0:
            continue
        p = lambda k, q: [_q(r["pooled"][k], q) for r in rs]
        rows.append([f"q = {rs[0]['q']:g}", stats(p("e_mse_wrong_in_env", "min")), stats(p("e_mse_wrong_in_env", "median")),
                     stats(p("e_mse_wrong_in_env", "max")), stats(p("e_mse_wrong_out_env", "min")),
                     stats(p("e_mse_wrong_out_env", "median")), stats(p("shat_off_wrong_out_env", "min")),
                     stats(p("shat_sq_wrong_out_env", "median"))])
    main = next(r for r in s0["familiar_vs_new"] if r["n_env"] == s0["n_env"])
    out.append("\ne_mse when e != 0, pooled over steps and trials:")
    out.append(table(["condition", "in env: min", "in env: med", "in env: max", "out of env: min", "out of env: med",
                      "out: shat_off min", "out: shat_sq med"], rows))
    out.append(f"for comparison, check 1 new positions at this L (seed {seeds[0]}): e_mse min "
               f"{main['new_e_mse']['min']:.3g}, median {main['new_e_mse']['median']:.3g}; "
               f"shat_off min {main['new_shat_off']['min']:.3g}\n")

    R = [s["retrieval"] for s in S]
    out.append(f"== check 3: retrieval mode, x = goal item with a fraction f of bits flipped; "
               f"{R[0]['n_trials']} imagined walks per seed (median length {stats([r['path_len_median'] for r in R])} "
               f"steps incl. {prm.n_overshoot} past the goal; {stats([r['frac_steps_out_env'] for r in R])} of steps outside "
               f"the environment)")
    rows = []
    for i in range(len(R[0]["rows"])):
        rs = [r["rows"][i] for r in R]
        rows.append([f"f = {rs[0]['f']:g}", stats([_q(r["goal_e"], "median") for r in rs]),
                     stats([_q(r["goal_e"], "max") for r in rs]), stats([_q(r["other_in_env_e"], "min") for r in rs]),
                     stats([_q(r["other_in_env_e"], "median") for r in rs]), stats([_q(r["other_out_env_e"], "min") for r in rs]),
                     stats([_q(r["other_out_env_e"], "median") for r in rs]), stats([r["margin"] for r in rs]),
                     stats([r["auc"] for r in rs]), stats([r["frac_goal_is_path_min"] for r in rs])])
    out.append(table(["target", "goal e med", "goal e max", "other in env: min", "med", "other out of env: min", "med",
                      "margin", "AUC", "goal = path min"], rows))
    out.append("margin = (min e away from the goal) - (max e at the goal), pooled over trials; AUC = P(e away > e at goal); "
               "goal = path min: per trial, e at the goal is strictly below every other step of that imagined walk.\n")

    out.append("== construction checks")
    first = checks[seeds[0]]
    rows = []
    for i, r in enumerate(first):
        marks = ["n.a." if checks[s][i]["passed"] is None else ("PASS" if checks[s][i]["passed"] else "FAIL")
                 for s in seeds]
        rows.append([r["id"], r["desc"], " ".join(marks)])
    out.append(table(["id", "check", "per seed"], rows))
    for s in seeds:
        out.append(f"seed {s}: " + "; ".join(f"{r['id']} {r['detail']}" for r in checks[s] if r["detail"]))
        for r in checks[s]:
            if r["passed"] is False:
                out.append(f"seed {s} {r['id']} FAILED: {r['desc']} ({r['detail']})")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--report-step", type=int, default=100, help="step of the drift breakdown table")
    ap.add_argument("--tag", default=None, help="run directory tag (default: ca1_check_<config stem>)")
    args = ap.parse_args()

    cfg, prm, seeds, raw = load_ca1_config(args.config)
    if args.report_step not in prm.checkpoints:
        raise SystemExit(f"--report-step must be one of the checkpoints {prm.checkpoints}")
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"ca1_check_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**raw, "config_path": args.config, "report_step": args.report_step}, seed=seeds)
    print(f"run directory: {run_dir}", flush=True)

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        summary, arrays = run_ca1_check(cfg, prm, np.random.default_rng(s))
        per_seed[s] = summary
        checks[s] = evaluate(summary)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        print(f"seed {s}: {time.time() - t0:.1f} s, {sum(r['passed'] is False for r in checks[s])} failed checks",
              flush=True)

    report = format_report(per_seed, checks, cfg, prm, args.report_step)
    print("\n" + report)
    (run_dir / "report.txt").write_text(report + "\n")
    all_pass = all(r["passed"] is not False for s in seeds for r in checks[s])
    result = {"config": raw, "seeds": seeds, "per_seed": {str(s): per_seed[s] for s in seeds},
              "checks": {str(s): checks[s] for s in seeds}, "all_checks_pass": all_pass}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=1, default=jsonable))
    print(f"\nall construction checks pass: {all_pass}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
