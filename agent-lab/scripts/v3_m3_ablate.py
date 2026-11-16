"""v3-M3 follow-up: a trained PFC evaluated with some of what it reads from HPC removed (no training;
hpcpfc_lab.tasks.route_ablate). One run directory per seed, every condition of the config on the same episodes.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m3_ablate --run <finished run of v3_m3_train> --config configs/v3/m3_ablate.json
    .venv/bin/python -m scripts.v3_m3_ablate --resume <run dir of this script>          # the conditions still missing
    .venv/bin/python -m scripts.v3_m3_ablate --run <run> --config configs/v3/m3_ablate.json --conditions none \
        --all-splits --baseline <run of v3_m3_reeval of the same checkpoint>            # the pipeline check

The evaluation is route_train.final_eval of the run's checkpoint with the config's changes (test objects drawn afresh,
a subset of the splits), once per condition with PFC wrapped in route_ablate.RemovedReadouts. The episodes depend on
the seed only, so every condition is scored on the same episodes and is paired with "none" (the intact PFC).

--baseline (with "none" among the conditions): prints how many rows of "none" have the same per-episode outcomes as
that run's final_eval.json. With --all-splits and the same resample_sets it has to be all of them: the wrapper with
nothing removed is the PFC itself.

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json (the source run's config with the evaluation's
changes, and a block "ablate"), ablate.log, conditions/<name>.json (the rows of the final evaluation, per episode),
ablation.json (every condition against "none" per (split, L, rule)) and report.txt.
Figures: scripts/v3_plot_m3_ablate.py.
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
from hpcpfc_lab.tasks.route_ablate import Condition, RemovedReadouts, evaluation_config, paired
from hpcpfc_lab.tasks.route_train import (final_eval, format_eval, load_route_train_config, make_route_pfc,
                                          setup_exit1)
from scripts.v3_m3_reeval import same_rows


def summary_lines(results: dict, lengths, rules) -> list[str]:
    """Per condition and rule: strict accuracy pooled over the trained L and the splits, and the episodes that were
    right with the intact PFC and are wrong now."""
    head = ["condition"] + [f"{r}" for r in rules] + ["all"]
    rows = []
    for name, res in results.items():
        cells = [p for p in res["paired"] if p["L"] in lengths]
        line = [name]
        for rule in list(rules) + [None]:
            use = [p for p in cells if rule is None or p["rule"] == rule]
            n = sum(p["n"] for p in use)
            line.append(f"{sum(p['correct'] for p in use) / n:.3f}" if n else "-")
        rows.append(line)
    return table(head, rows).splitlines()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="finished run directory of scripts/v3_m3_train.py (new runs)")
    ap.add_argument("--config", default=None, help="ablation config (new runs)")
    ap.add_argument("--resume", default=None, help="run directory of this script: evaluate the missing conditions")
    ap.add_argument("--checkpoint", default="final.pt", help="file in the source run's checkpoints/ (new runs)")
    ap.add_argument("--conditions", nargs="*", default=None, help="names of the config's conditions (default: all)")
    ap.add_argument("--all-splits", action="store_true", help="every split of the source run (new runs)")
    ap.add_argument("--baseline", default=None, help="run of scripts/v3_m3_reeval.py to compare 'none' with")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v3_m3_ablate")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.resume:
        run_dir = Path(args.resume).expanduser().resolve()
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed = meta["config"], int(meta["seed"])
    else:
        if not (args.run and args.config):
            ap.error("--run and --config are required for a new run")
        src = Path(args.run).expanduser().resolve()
        meta = json.loads((src / "run_meta.json").read_text())
        seed = int(meta["seed"])
        ab = json.loads(Path(args.config).read_text())
        raw = evaluation_config(meta["config"], ab, args.all_splits)
        raw["ablate"] = {"_doc": "PFC's readouts of HPC removed at test time: the checkpoint 'checkpoint' of the "
                                 "finished run 'from' (under $HPC_PFC_RUNS/lab), evaluated once per condition on "
                                 "the same episodes. No training.",
                         "from": src.name, "checkpoint": args.checkpoint, "config_path": args.config,
                         "all_splits": bool(args.all_splits),
                         "conditions": [{k: v for k, v in c.items()} for c in ab["conditions"]]}
        run_dir = new_run_dir(f"{args.tag}_s{seed}")
    ab_block = raw["ablate"]
    conds = [Condition.from_dict(d) for d in ab_block["conditions"]]
    names = [c.name for c in conds]
    if len(set(names)) != len(names) or names[0] != "none" or conds[0].remove:
        ap.error("the conditions need distinct names and 'none' (nothing removed) first")
    wanted = names if args.conditions is None else list(args.conditions)
    unknown = [n for n in wanted if n not in names]
    if unknown:
        ap.error(f"--conditions: {unknown} not in the config ({names})")
    c = load_route_train_config(raw)

    model = build_model(c.model, seed)
    exit1 = setup_exit1(model, c.exit1, seed)
    pfc = make_route_pfc(model, seed)
    src = Path(meta["ablate_from"]) if args.resume else src
    ck = load_params(src / "checkpoints" / ab_block["checkpoint"], model, pfc)
    if not args.resume:
        ab_block["step"] = int(ck["step"])
        write_run_meta(run_dir, raw, seed, extra={"threads": args.threads, "exit1": exit1, "ablate_from": str(src)})
    (run_dir / "conditions").mkdir(exist_ok=True)
    log_file = open(run_dir / "ablate.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    try:
        log(f"run directory: {run_dir}")
        log(f"seed {seed}; checkpoint {src.name}/checkpoints/{ab_block['checkpoint']} (step {int(ck['step'])}); "
            f"splits {list(c.eval.splits)}; object sets with fresh embeddings per episode: "
            f"{list(c.route.resample_sets)}; {c.eval.final_n} episodes per (rule, L, delay, split)")
        for cond in conds:
            path = run_dir / "conditions" / f"{cond.name}.json"
            if cond.name not in wanted or path.exists():
                continue
            fe = final_eval(model, RemovedReadouts(pfc, cond, seed), c, seed)
            path.write_text(json.dumps({"seed": seed, "step": int(ck["step"]), "condition": cond.name,
                                        "remove": list(cond.remove), "mode": cond.mode, **fe}, default=jsonable))
            log(f"condition {cond.name} (remove {list(cond.remove)}, {cond.mode}): {fe['seconds']:.0f} s")
            for line in format_eval(fe, c.eval, c.train.rules):
                log("  " + line)

        done = {n: json.loads((run_dir / "conditions" / f"{n}.json").read_text()) for n in names
                if (run_dir / "conditions" / f"{n}.json").exists()}
        if "none" not in done:
            log("'none' has not been evaluated: no paired summary")
            return
        results = {n: {"remove": d["remove"], "mode": d["mode"], "paired": paired(d["rows"], done["none"]["rows"])}
                   for n, d in done.items()}
        (run_dir / "ablation.json").write_text(json.dumps({"seed": seed, "step": int(ck["step"]),
                                                           "lengths": list(c.train.lengths), "results": results},
                                                          default=jsonable))
        lines = [f"v3-M3, PFC's readouts of HPC removed at test time: seed {seed}, step {int(ck['step'])} of "
                 f"{src.name}; strict episode accuracy pooled over the trained L {list(c.train.lengths)} and the "
                 f"splits {list(c.eval.splits)}; every condition on the same episodes", ""]
        lines += summary_lines(results, list(c.train.lengths), c.train.rules)
        for n, d in done.items():
            lines += ["", f"== {n} (remove {d['remove']}, {d['mode']}): strict episode accuracy per (split, rule) and L"]
            lines += format_eval(d, c.eval, c.train.rules)
        (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
        for line in lines[:len(names) + 5]:
            log(line)
        if args.baseline and "none" in done:
            own = json.loads((Path(args.baseline).expanduser() / "final_eval.json").read_text())
            same = same_rows(done["none"]["rows"], own["rows"])
            log(f"rows of 'none' with the same per-episode outcomes as {Path(args.baseline).name}, per split: "
                + ", ".join(f"{s} {a} of {n}" for s, (a, n) in same.items()))
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
