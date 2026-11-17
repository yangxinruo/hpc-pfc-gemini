"""v3-M4: where the trained PFC of a training run (scripts/v3_m4_train.py) goes wrong on B1, B3, B4
(hpcpfc_lab.tasks.v3_m4_diag). No training; about half a minute per run.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m4_train_diag --runs <training run dirs ...> [--checkpoint final.pt] [--n 200]

Per run: PFC's own run on n fresh episodes of every (region, rule, trained L, delay); each episode by how its run
went against the scripted controller's (as scripted / the answer too early / no answer / other) and by the
question's geometry. Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m4_train_diag/ with run_meta.json, results.json (per run
its summary) and report.txt. Figure: scripts/v3_plot_m4_train.py --diag <this run>.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.tasks import route_space_train as st
from hpcpfc_lab.tasks import v3_m4_diag as dg
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_train import setup_exit1

EXPECT = ["the readers of r were at 0.999 - 1.000 on all three rules with the repeating r, so what is missing is PFC's",
          "B1: almost every run as scripted; the wrong ones on the rare large displacements",
          "B3, B4: a part of the wrong episodes in runs that are not the scripted one (commands agree 0.98 - 0.99 per "
          "step), the rest on the closest questions (B3: distances 1 site apart; B4: |dx|, |dy| 1 site apart)"]


def fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def format_report(results: list[dict]) -> str:
    out = ["Where the trained PFC goes wrong on B1, B3, B4 (PFC's own run on fresh episodes).", "",
           "== per run, rule and region: episodes right; per kind of run its share of the episodes / its accuracy / "
           "its share of the wrong episodes"]
    body = []
    for res in results:
        for rule, per in res["summary"].items():
            for region, e in per.items():
                cells = [res["name"], rule, region, str(e["n"]), fmt(e["right"])]
                for k in dg.KINDS:
                    kk = e["kinds"][k]
                    cells.append(f"{fmt(kk['share'])} / {fmt(kk['right'])} / {fmt(kk['of_wrong'])}")
                body.append(cells)
    out.append(table(["run", "rule", "region", "n", "right"] + list(dg.KINDS), body))
    out += ["", "== shortcut questions (B3: the nearer one is the later on the route; B4: X, Y are route neighbours): "
                "their share of all episodes and of the episodes of each kind of run"]
    body = []
    for res in results:
        for rule, per in res["summary"].items():
            for region, e in per.items():
                if e["shortcut"]:
                    body.append([res["name"], rule, region, fmt(e["shortcut"])] +
                                [fmt(e["kinds"][k]["shortcut"]) for k in dg.KINDS])
    out.append(table(["run", "rule", "region", "all"] + list(dg.KINDS), body))
    out += ["", "== the scripted runs: accuracy against the question's geometry (n); the last value holds every larger "
                "one. B1: the head of that axis; B3 gap: the difference of the two distances, reach: the larger |dy| "
                "of X and Y from me, near: the smaller of the two distances; B4 margin: the difference of |dx| and "
                "|dy|, apart: the distance of X and Y (all in sites)"]
    body = []
    for res in results:
        for rule, per in res["summary"].items():
            for region, e in per.items():
                for feat, rows in e["by"].items():
                    body.append([res["name"], rule, region, feat] +
                                ["  ".join(f"{r['value']}: {fmt(r['right'])} ({r['n']})" for r in rows)])
    out.append(table(["run", "rule", "region", "feature", "value: right (n)"], body))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directories of scripts/v3_m4_train.py")
    ap.add_argument("--checkpoint", default="final.pt", help="file under <run>/checkpoints (latest.pt: a run that "
                    "is still going)")
    ap.add_argument("--n", type=int, default=200, help="episodes per (region, rule, L, delay)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="v3_m4_train_diag")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"runs": args.runs, "checkpoint": args.checkpoint, "n": args.n, "expect": EXPECT}, 0)
    print(f"run directory: {run_dir}\nexpected before the run:")
    for line in EXPECT:
        print(f"  - {line}")
    results = []
    for path in args.runs:
        src = Path(path).expanduser()
        meta = json.loads((src / "run_meta.json").read_text())
        c, seed = st.load_space_train_config(meta["config"]), int(meta["seed"])
        model = build_model(c.model, seed)
        pfc = st.make_space_pfc(model, c.route, seed)
        setup_exit1(model, c.exit1, seed, load=False)        # the checkpoint holds the weight
        ck = load_params(src / "checkpoints" / args.checkpoint, model, pfc)
        rules = [r for r in dg.SPACE_RULES if r in c.train.rules]
        t0 = time.time()
        tab = dg.collect(model, pfc, c, seed, args.n, rules)
        results.append({"name": src.name, "run": str(src), "seed": seed, "step": int(ck["step"]), "rules": rules,
                        "summary": dg.summarize(tab)})
        print(f"{src.name}: step {ck['step']}, {sum(len(t['ok']) for t in tab.values())} episodes, "
              f"{time.time() - t0:.0f} s", flush=True)
        (run_dir / "results.json").write_text(json.dumps({"n": args.n, "checkpoint": args.checkpoint,
                                                          "runs": results}, indent=1, default=jsonable))
    report = format_report(results)
    (run_dir / "report.txt").write_text(report + "\n")
    print(report)
    print(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
