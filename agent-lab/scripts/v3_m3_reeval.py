"""v3-M3: the final evaluation of a finished run's checkpoint again, optionally with the test objects drawn afresh in
every episode (hpcpfc_lab.tasks.route_train). No training.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m3_reeval --run <run dir of v3_m3_train>                       # as the run's own
    .venv/bin/python -m scripts.v3_m3_reeval --run <run dir of v3_m3_train> --resample-sets train test
    .venv/bin/python -m scripts.v3_m3_reeval --run <run dir of v3_m3_train> --resample-sets train test \
        --lengths 2 3 4 6 8 12 16 20 24 --n-a 32 --tag v3_m3_reeval_long       # longer routes than it was trained on

--lengths, --n-a (the comparison with "PFC alone" on longer routes, user 2026-11-15; scripts/v3_alone_train.py with
configs/v3/alone_long.json): the evaluated L and the number of CA1 cells of this evaluation. An episode uses L + 2
CA1 cells; the checkpoint holds PFC's parameters and exit 1's only, so it loads into a model with more cells, and
more cells change no episode's outcome (scripts/v3_alone_check.py, check "main"). With the same lengths, splits and
item sets as configs/v3/alone_long.json the episodes are those of that config's final evaluation.
--chunk N: the episodes of N conditions (split, L, rule) are drawn and run at a time instead of all being drawn first
(every episode with fresh objects holds its own embedding, about 0.1 MB: 9 GB for the 87600 episodes of the usual
final evaluation, 13 GB with the longer routes). The episodes are the same; which of PFC's noise draws an episode
gets is not, so a chunked evaluation does not reproduce an unchunked one's outcomes episode by episode.

--cue-steps N (stage C, the working-memory variant; tasks.route_cue): the rule, k and d in the token only on the first
N query steps of this evaluation (RouteParams.cue_steps). It draws no random number, so the episodes, and PFC's noise
on them, are those of the same evaluation without it: the per-episode outcomes pair up with an evaluation of the same
checkpoint and options without --cue-steps (scripts/v3_wm_plot.py does that).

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
    ap.add_argument("--lengths", type=int, nargs="*", default=None, help="override eval.lengths: the evaluated L "
                    "(longer routes than the run trained on need --n-a >= L + 2)")
    ap.add_argument("--n-a", type=int, default=None, help="override model.n_a, the number of CA1 cells")
    ap.add_argument("--chunk", type=int, default=None, help="draw and run the episodes of this many conditions "
                    "(split, L, rule) at a time (default: all at once; the same episodes, less memory)")
    ap.add_argument("--cue-steps", type=int, default=None, help="stage C's working-memory variant: the rule, k and d "
                    "only on the first N query steps (default: the run's own, i.e. every query step)")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v3_m3_reeval")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    src = Path(args.run).expanduser().resolve()
    meta = json.loads((src / "run_meta.json").read_text())
    raw, seed = copy.deepcopy(meta["config"]), int(meta["seed"])
    source = load_route_train_config(meta["config"])
    before = list(source.route.resample_sets)
    if args.resample_sets is not None:
        raw.setdefault("route", {})["resample_sets"] = list(args.resample_sets)
    if args.final_n is not None:
        raw.setdefault("eval", {})["final_n"] = int(args.final_n)
    if args.lengths is not None:
        raw.setdefault("eval", {})["lengths"] = [int(L) for L in args.lengths]
    if args.n_a is not None:
        raw.setdefault("model", {})["n_a"] = int(args.n_a)
    if args.cue_steps is not None:
        raw.setdefault("route", {})["cue_steps"] = int(args.cue_steps)
    c = load_route_train_config(raw)
    if max(c.eval.lengths) + 2 > c.model.n_a:
        ap.error(f"L = {max(c.eval.lengths)} needs {max(c.eval.lengths) + 2} CA1 cells, the model has {c.model.n_a} "
                 "(--n-a)")
    unknown = [s for s in c.route.resample_sets if s not in c.route.item_sets]
    if unknown:
        ap.error(f"--resample-sets: {unknown} not among the item sets {list(c.route.item_sets)}")

    model = build_model(c.model, seed)
    exit1 = setup_exit1(model, c.exit1, seed)
    pfc = make_route_pfc(model, seed)
    ck = load_params(src / "checkpoints" / args.checkpoint, model, pfc)
    res = {"step": int(ck["step"]), "stop": ck.get("stop")}
    raw["reeval"] = {"_doc": "a final evaluation of the checkpoint 'checkpoint' of the finished run 'from' (under "
                             "$HPC_PFC_RUNS/lab) again; route.resample_sets, eval.lengths and model.n_a are this "
                             "evaluation's, the '..._before' ones the source run's. No training.",
                     "from": src.name, "checkpoint": args.checkpoint, "step": res["step"],
                     "resample_sets_before": before, "lengths_before": list(source.eval.lengths),
                     "n_a_before": source.model.n_a, "chunk": args.chunk,
                     "cue_steps": c.route.cue_steps, "cue_steps_before": source.route.cue_steps}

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
            f"own: {before}); evaluated L {list(c.eval.lengths)} (the run's own: {list(source.eval.lengths)}); N_a "
            f"{c.model.n_a} (the run's own: {source.model.n_a}); cue_steps {c.route.cue_steps} (the run's own: "
            f"{source.route.cue_steps})")
        fe = final_eval(model, pfc, c, seed, chunk=args.chunk)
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
