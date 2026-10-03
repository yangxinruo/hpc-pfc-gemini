"""Path-integration noise check without training: how the position estimate goes wrong under
each noise model, and whether the scaffold corrects it (hpcpfc_lab.hpc.pi_noise_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.pi_noise_check --config configs/pi_noise/ring1d.json
    .venv/bin/python -m scripts.pi_noise_check --config configs/pi_noise/torus2d.json --seeds 0

Prints tables (mean +- sd over seeds) and the construction checks N1-N6 per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_pi_noise_<config stem>/ with run_meta.json, report.txt,
summary.json and outputs_seed<s>.npz (per-step curves, per-trial values at the checkpoints).
Figures: scripts/plot_pi_noise.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc.pi_noise_check import evaluate, load_pi_noise_config, run_pi_noise
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table


def _cond_rows(S: list[dict]) -> list[list[dict]]:
    """Condition rows across seeds: [[seed0 row, seed1 row, ...], ...]."""
    return [[s["conditions"][i] for s in S] for i in range(len(S[0]["conditions"]))]


def _at(rows: list[dict], t: int, key: str, k: int | None = None) -> list:
    out = []
    for r in rows:
        x = next(a for a in r["at"] if a["t"] == t)[key]
        out.append(x if k is None else x[k])
    return out


def format_report(per_seed: dict, checks: dict, cfg, prm, report_step: int) -> str:
    seeds = list(per_seed)
    S = [per_seed[s] for s in seeds]
    s0 = S[0]
    out = [f"seeds: {seeds}  (integers are listed per seed; floats are mean+-sd over seeds)",
           f"grid: periods {cfg.periods}, dim {cfg.dim}; Np {cfg.n_place}, c {cfg.conn_prob}, theta {cfg.theta}; "
           f"environment size {prm.env_size} (L = {s0['n_env']}, L/Np = {s0['env_over_Np']:.2f})",
           f"{prm.n_trials} random walks of {prm.n_steps} unit steps per seed, shared by all conditions; "
           f"walks visiting a non-fixed point: {stats([s['trials_visiting_nonfixed'] for s in S])}",
           f"non-fixed points of the scaffold: {stats([s['n_nonfixed_range'] for s in S])} in the range, "
           f"{stats([s['n_nonfixed_env'] for s in S])} in the environment; "
           f"chance of a uniform position being in the environment: {s0['in_env_chance']:.3f}", ""]
    crows = _cond_rows(S)
    name = lambda r: f"{r['kind']} {r['level']:g}"
    n_mod = len(cfg.periods)
    sizes = [p**cfg.dim for p in cfg.periods]

    out.append("== noise per step: fraction of (step, trial) in which the noise changed a module's phase")
    rows = []
    for rs in crows:
        r0 = rs[0]
        rows.append([name(r0)] + [stats([r["noise_rate_per_module"][m] for r in rs]) for m in range(n_mod)] +
                    [("/".join(f"{x:.3g}" for x in r0["argmax_rate_analytic"]) if r0["argmax_rate_analytic"] else "-")])
    out.append(table(["condition"] + [f"module {s} cells" for s in sizes] + ["argmax analytic"], rows))
    out.append("argmax analytic: the per-module rate of a module-wise argmax at that sigma "
               "(pi_noise.argmax_error_rate), for comparison with the scaffold cleanup.\n")

    out.append("== P(decoded position == true position) by step t")
    rows = [[name(rs[0])] + [stats(_at(rs, t, "frac_correct")) for t in prm.checkpoints] for rs in crows]
    out.append(table(["condition"] + [f"t={t}" for t in prm.checkpoints], rows) + "\n")

    out.append("== ideal decoder (reference, not the model): P(nearest environment position in phase "
               "distance == true), ties at random")
    rows = [[name(rs[0])] + [stats(_at(rs, t, "ideal_correct")) for t in prm.checkpoints] for rs in crows]
    out.append(table(["condition"] + [f"t={t}" for t in prm.checkpoints], rows) + "\n")

    t = report_step
    out.append(f"== where the estimate is at t = {t}")
    rows = []
    for rs in crows:
        rows.append([name(rs[0]), stats(_at(rs, t, "frac_correct"))] +
                    [stats(_at(rs, t, "frac_wrong_modules", k)) for k in range(1, n_mod + 1)] +
                    [stats(_at(rs, t, k)) for k in ("frac_in_env_given_wrong", "frac_local_given_wrong",
                                                     "dist_median_given_wrong", "scaffold_changed",
                                                     "scaffold_to_true")])
    out.append(table(["condition", "correct"] + [f"{k} mod wrong" for k in range(1, n_mod + 1)] +
                     ["in_env|wrong", f"local|wrong", "dist_med|wrong", "scaffold_changed", "scaffold_to_true"],
                     rows))
    out.append(f"k mod wrong: fraction of trials with k modules off; in_env|wrong, local|wrong (L1 distance <= "
               f"{prm.local_radius}), dist_med|wrong: among wrong estimates;")
    out.append("scaffold_changed / _to_true: one scaffold pass on the noisy state changed it / made it the true state.\n")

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
    ap.add_argument("--report-step", type=int, default=100, help="step of the 'where is the estimate' table")
    ap.add_argument("--tag", default=None, help="run directory tag (default: pi_noise_<config stem>)")
    args = ap.parse_args()

    cfg, prm, seeds, raw = load_pi_noise_config(args.config)
    if args.report_step not in prm.checkpoints:
        raise SystemExit(f"--report-step must be one of the checkpoints {prm.checkpoints}")
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"pi_noise_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**raw, "config_path": args.config, "report_step": args.report_step}, seed=seeds)
    print(f"run directory: {run_dir}")

    per_seed, checks = {}, {}
    for s in seeds:
        t0 = time.time()
        summary, arrays = run_pi_noise(cfg, prm, np.random.default_rng(s))
        per_seed[s] = summary
        checks[s] = evaluate(summary, prm)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        print(f"seed {s}: {time.time() - t0:.1f} s, {sum(r['passed'] is False for r in checks[s])} failed checks")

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
