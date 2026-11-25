"""What PFC alone says when it is wrong: the final checkpoints of runs of scripts/v3_alone_train.py on the episodes
of their final evaluation (one split), every answer placed on the episode's route
(hpcpfc_lab.tasks.route_alone_errors). No training.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_alone_errors --runs <run dir> [<run dir> ...]
    .venv/bin/python -m scripts.v3_alone_errors --runs <run dir> --n 20          # other episodes (no check, below)

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_alone_errors/ with run_meta.json, errors.json (per run: the rows of
run_alone_errors) and errors_report.txt (everything printed).
The script runs the final evaluation's conditions up to the last chunk that holds one of --split (default "train",
the first split drawn), so the episodes, their packing and the noise are those of the run's final evaluation. With
the default --n (the config's eval.final_n) the number of right episodes of every row must repeat final_eval.json:
the script stops if it does not.
Tables: per rule and L the answers by kind (seeds pooled per series); the fraction right apart for the answers that
are an object of the route and for those that are BEGIN / END; for A3 what was said for each k.
    .venv/bin/python -m scripts.v3_alone_errors --report <a run of this script>   # the tables again from errors.json
Figure: scripts/v3_plot_alone.py --errors <this run>.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_alone import load_alone_config
from hpcpfc_lab.tasks.route_alone_errors import (KIND_NAME, KINDS, a3_said, answers_by_due, pooled_kinds,
                                                 run_alone_errors)
from hpcpfc_lab.tasks.route_train import (FINAL_KEY, _noise_seed, eval_conditions, make_route_pfc, n_delays,
                                          setup_exit1)
from hpcpfc_lab.tasks.seq import make_rng


def series_of(c) -> str:
    longer = max(c.base.train.lengths) > 8
    return f"GRU {c.base.model.n_z}" + (f", trained up to L = {max(c.base.train.lengths)}" if longer else "")


def errors_of_run(run_dir: Path, split: str, n: int | None, check: bool, log) -> dict:
    meta = json.loads((run_dir / "run_meta.json").read_text())
    c, seed = load_alone_config(meta["config"]), int(meta["seed"])
    b = c.base
    model = build_model(b.model, seed)
    setup_exit1(model, b.exit1, seed, load=False)
    pfc = make_route_pfc(model, seed)
    ck = load_params(run_dir / "checkpoints" / "final.pt", model, pfc)
    # the final evaluation's conditions up to the end of the last chunk that holds one of `split`: the episodes of a
    # chunk are packed and get their noise together, so a chunk has to be run whole to repeat it
    conds = eval_conditions(b.eval, b.route, b.train.rules, b.train.k_max)
    last = max(i for i, cond in enumerate(conds) if cond["split"] == split)
    chunk = c.alone.final_chunk
    conds = conds if chunk is None else conds[:(last // chunk + 1) * chunk]
    n_ep = b.eval.final_n if n is None else int(n)
    rows = run_alone_errors(model, pfc, b.route, conds, [n_ep] * n_delays(b.route), make_rng(seed, FINAL_KEY, 0),
                            _noise_seed(seed, FINAL_KEY, 1), b.eval.batch_max, chunk=chunk)
    rows = [r for r in rows if r["split"] == split]
    out = {"run": run_dir.name, "seed": seed, "n_z": b.model.n_z, "series": series_of(c), "step": ck["step"],
           "trained_lengths": list(b.train.lengths), "split": split, "n": n_ep, "rows": rows, "checked": False}
    if check:
        final = {(r["split"], r["L"], r["rule"], r["delay_index"]): r["correct"]
                 for r in json.loads((run_dir / "final_eval.json").read_text())["rows"]}
        bad = [(r["L"], r["rule"], r["delay_index"], r["correct"], final.get((split, r["L"], r["rule"],
                                                                              r["delay_index"])))
               for r in rows if final.get((split, r["L"], r["rule"], r["delay_index"])) != r["correct"]]
        if bad:
            raise RuntimeError(f"{run_dir.name}: right episodes differ from final_eval.json in {len(bad)} of "
                               f"{len(rows)} rows, first (L, rule, delay index, here, there): {bad[0]}")
        out["checked"] = True
        log(f"{run_dir.name}: {len(rows)} rows repeat final_eval.json's right episodes")
    return out


def report(runs: list[dict]) -> list[str]:
    lines = []
    kinds = pooled_kinds(runs)
    series = list(dict.fromkeys(run["series"] for run in runs))
    rules = list(dict.fromkeys(r["rule"] for run in runs for r in run["rows"]))
    for s in series:
        seeds = sorted(run["seed"] for run in runs if run["series"] == s)
        lines += ["", f"=== PFC alone, {s}; seeds {seeds}; split {runs[0]['split']}; fraction of the answers "
                      f"(replay rules: the object positions only)"]
        for rule in rules:
            Ls = sorted(L for (ss, rr, L) in kinds if ss == s and rr == rule)
            body = []
            for k in KINDS:
                body.append([KIND_NAME[k]] + [f"{kinds[(s, rule, L)][k] / max(sum(kinds[(s, rule, L)].values()), 1):.3f}"
                                              for L in Ls])
            body.append(["answers"] + [str(sum(kinds[(s, rule, L)].values())) for L in Ls])
            lines += ["", rule, table(["said"] + [f"L{L}" for L in Ls], body)]
    for due, what in (("object", "an object of the route"), ("marker", "BEGIN or END (the same embedding in every "
                                                                        "episode: no object has to be held)")):
        tab = answers_by_due(runs, due)
        lines += ["", f"=== fraction right among the answers whose right answer is {what}; mean over seeds "
                      f"(lowest - highest); '-': no such answer"]
        for s in series:
            Ls = sorted({L for (ss, _, L) in tab if ss == s})
            cell = lambda v: f"{sum(v) / len(v):.3f} ({min(v):.2f}-{max(v):.2f})" if v else "-"
            body = [[rule] + [cell(tab.get((s, rule, L), [])) for L in Ls] for rule in rules
                    if any(tab.get((s, rule, L)) for L in Ls)]
            lines += ["", f"PFC alone, {s}", table(["rule"] + [f"L{L}" for L in Ls], body)]
    for (s, L), m in sorted(a3_said(runs).items(), key=lambda kv: (series.index(kv[0][0]), kv[0][1])):
        asked = m.sum(axis=1)
        rows_k = [k for k in range(L) if asked[k] > 0]
        head = ["asked k"] + [f"said {j}" for j in range(1, L + 1)] + ["BEGIN/END", "not on route", "nothing", "n"]
        body = [[str(k + 1)] + [f"{m[k, j] / asked[k]:.2f}" for j in range(L + 3)] + [str(int(asked[k]))]
                for k in rows_k]
        lines += ["", f"A3, PFC alone, {s}, L = {L}: what is said (columns) for each k (rows); fractions of the row",
                  table(head, body)]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[], help="run directories of scripts/v3_alone_train.py")
    ap.add_argument("--report", default=None, help="a run directory of this script: rewrite its errors_report.txt "
                                                   "from its errors.json, run nothing")
    ap.add_argument("--split", default="train", help="evaluation split (default: train, the first one drawn; a later "
                                                     "one runs every split before it too)")
    ap.add_argument("--n", type=int, default=None, help="episodes per (rule, L, delay); default: eval.final_n")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.report:
        out_dir = Path(args.report).expanduser()
        lines = report(json.loads((out_dir / "errors.json").read_text())["runs"])
        print("\n".join(lines))
        (out_dir / "errors_report.txt").write_text("\n".join(lines) + "\n")
        return
    if not args.runs:
        ap.error("--runs or --report is required")
    run_dirs = [Path(p).expanduser() for p in args.runs]
    out_dir = new_run_dir("v3_alone_errors")
    write_run_meta(out_dir, {"runs": [str(p) for p in run_dirs], "split": args.split, "n": args.n}, 0,
                   extra={"threads": args.threads})
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    check = args.n is None
    runs = []
    for p in run_dirs:
        runs.append(errors_of_run(p, args.split, args.n, check, log))
        (out_dir / "errors.json").write_text(json.dumps({"runs": runs}, default=jsonable))
    for line in report(runs):
        log(line)
    log(f"\nrun directory: {out_dir}")
    (out_dir / "errors_report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
