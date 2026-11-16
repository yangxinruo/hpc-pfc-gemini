"""v3-M3: the final evaluation of a finished run's checkpoint again, optionally with the test objects drawn afresh in
every episode (hpcpfc_lab.tasks.route_train). No training.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m3_reeval --run <run dir of v3_m3_train>                       # as the run's own
    .venv/bin/python -m scripts.v3_m3_reeval --run <run dir of v3_m3_train> --resample-sets train test

--resample-sets: RouteParams.resample_sets of this evaluation, the item sets whose episodes get fresh object
embeddings. The training runs use ("train",): the test objects are the model's 20 fixed vectors (rows 80 .. 99 of E).
With "test" in the list the test objects are drawn per episode like the training objects (user 2026-11-15: with 20
fixed vectors one colliding pair accounts for most of a seed's failed cells). Nothing else changes: the checkpoint,
the model, the tasks, the number of episodes, the criterion.

The episodes come from the same random stream as the run's own final evaluation (FINAL_KEY), so without
--resample-sets the result is the run's final_eval.json again, and with it the splits before the first changed item
set (train, test_region) keep their episodes; the script prints how many of the run's own rows it reproduces.

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json (the source run's config with the change, and a
block "reeval" {from, checkpoint, step, resample_sets_before}), reeval.log, final_eval.json and final_report.txt (the
formats of scripts/v3_m3_train.py). Figure: scripts/v3_plot_m3.py --runs <source runs> --reeval <these runs>.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_train import (final_eval, final_report, load_route_train_config, make_route_pfc,
                                          setup_exit1)

ROW_KEY = ("split", "L", "rule", "delay_index")


def same_rows(rows: list[dict], ref: list[dict]) -> dict:
    """Per split: how many of `rows` have the same per-episode outcomes ("ok") as the row of `ref` with the same
    (split, L, rule, delay index), out of how many."""
    by_key = {tuple(r[k] for k in ROW_KEY): r for r in ref}
    out = {}
    for r in rows:
        same, n = out.setdefault(r["split"], [0, 0])
        other = by_key.get(tuple(r[k] for k in ROW_KEY))
        out[r["split"]] = [same + int(other is not None and other.get("ok") == r.get("ok")), n + 1]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="finished run directory of scripts/v3_m3_train.py")
    ap.add_argument("--checkpoint", default="final.pt", help="file in the run's checkpoints/")
    ap.add_argument("--resample-sets", nargs="*", default=None, help="item sets with fresh object embeddings per "
                                                                     "episode (default: the run's)")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v3_m3_reeval")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    src = Path(args.run).expanduser().resolve()
    meta = json.loads((src / "run_meta.json").read_text())
    raw, seed = copy.deepcopy(meta["config"]), int(meta["seed"])
    before = list(load_route_train_config(meta["config"]).route.resample_sets)
    if args.resample_sets is not None:
        raw.setdefault("route", {})["resample_sets"] = list(args.resample_sets)
    if args.final_n is not None:
        raw.setdefault("eval", {})["final_n"] = int(args.final_n)
    c = load_route_train_config(raw)
    unknown = [s for s in c.route.resample_sets if s not in c.route.item_sets]
    if unknown:
        ap.error(f"--resample-sets: {unknown} not among the item sets {list(c.route.item_sets)}")

    model = build_model(c.model, seed)
    exit1 = setup_exit1(model, c.exit1, seed)
    pfc = make_route_pfc(model, seed)
    ck = load_params(src / "checkpoints" / args.checkpoint, model, pfc)
    res = {"step": int(ck["step"]), "stop": ck.get("stop")}
    raw["reeval"] = {"_doc": "a final evaluation of the checkpoint 'checkpoint' of the finished run 'from' (under "
                             "$HPC_PFC_RUNS/lab) again; route.resample_sets is this evaluation's, "
                             "'resample_sets_before' the source run's. No training.",
                     "from": src.name, "checkpoint": args.checkpoint, "step": res["step"],
                     "resample_sets_before": before}

    run_dir = new_run_dir(f"{args.tag}_s{seed}")
    write_run_meta(run_dir, raw, seed, extra={"threads": args.threads, "exit1": exit1, "reeval_from": str(src)})
    log_file = open(run_dir / "reeval.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    try:
        log(f"run directory: {run_dir}")
        log(f"seed {seed}; checkpoint {src.name}/checkpoints/{args.checkpoint} (step {res['step']}, stop "
            f"{res['stop']}); object sets with fresh embeddings per episode: {list(c.route.resample_sets)} (the run's "
            f"own: {before})")
        fe = final_eval(model, pfc, c, seed)
        verdict, lines = final_report(fe, c, raw, seed, res)
        (run_dir / "final_eval.json").write_text(json.dumps({"seed": seed, **res, **fe, "learned": verdict},
                                                            default=jsonable))
        (run_dir / "final_report.txt").write_text("\n".join(lines) + "\n")
        log(f"final evaluation: {fe['seconds']:.0f} s")
        for line in lines:
            log("  " + line)
        own_path = src / "final_eval.json"
        if args.checkpoint == "final.pt" and own_path.exists():
            own = json.loads(own_path.read_text())
            same = same_rows(fe["rows"], own["rows"])
            log("rows with the same per-episode outcomes as the run's own final evaluation, per split: "
                + ", ".join(f"{s} {a} of {n}" for s, (a, n) in same.items()))
            log(f"cells below the criterion: the run's own {len(own['learned']['failed'])}, here "
                f"{len(verdict['failed'])} of {verdict['n_cells']}")
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
