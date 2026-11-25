"""v3-M4 preparation, part 1: a trained PFC of v3-M3 evaluated with exit 1's P_r replaced by a fitted fixed format
(no training). One run directory per seed, every condition on the same episodes.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m4_swap_r --run <finished run of v3_m3_train> --config configs/v3/m4_swap_r.json \
        --baseline <run of v3_m3_ablate of the same checkpoint>
    .venv/bin/python -m scripts.v3_m4_swap_r --resume <run dir of this script>          # the conditions still missing

The evaluation is the one of scripts/v3_m3_ablate.py (route_train.final_eval of the run's checkpoint; the config's
resample_sets and splits), once per condition:

    none          the run's own P_r (pretrained on displacements, RMS of r = 1)
    r_<format>    P_r = exit1_<format>.pt of the config's formats_run (a run of scripts/v3_m4_exit1.py), multiplied by
                  one constant so that the RMS of r over all lattice points and all d_r components is the config's rms
                  (tasks.route_train.setup_exit1, as the run's own P_r was scaled). Nothing else changes: PFC's
                  weights on r are those it was trained with on the other r

The episodes depend on the seed only, so every condition is paired with "none". --baseline: a run of
scripts/v3_m3_ablate.py of the same checkpoint with the same evaluation; the script prints how many rows of "none"
have the same per-episode outcomes as its "none" (it has to be all: the same checkpoint on the same episodes) and
copies its conditions zero_r and shuffle_r into the summary for comparison.

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ with run_meta.json (the source run's config with the evaluation's
changes, and a block "swap"), swap.log, conditions/<name>.json (the rows of the final evaluation, per episode),
swap.json (every condition against "none" per (split, L, rule), and the totals) and report.txt.
Figure: scripts/v3_plot_m4.py --swap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_ablate import evaluation_config, paired
from hpcpfc_lab.tasks.route_train import (final_eval, format_eval, load_route_train_config, make_route_pfc,
                                          setup_exit1)
from scripts.v3_m3_reeval import same_rows

BASELINE_CONDITIONS = ("zero_r", "shuffle_r")     # of scripts/v3_m3_ablate.py, quoted in the summary


def totals(pairs: list[dict], lengths) -> dict:
    """Per split, over the cells of the trained L: episodes, wrong with the run's own P_r, wrong now, and the
    episodes that changed (right -> wrong: lost; wrong -> right: gained)."""
    out = {}
    for p in pairs:
        if p["L"] not in lengths:
            continue
        t = out.setdefault(p["split"], {"n": 0, "wrong_base": 0, "wrong": 0, "lost": 0, "gained": 0})
        t["n"] += p["n"]
        t["wrong_base"] += p["n"] - p["base"]
        t["wrong"] += p["n"] - p["correct"]
        t["lost"] += p["lost"]
        t["gained"] += p["gained"]
    return out


def by_rule(pairs: list[dict], lengths, rules) -> dict:
    """Strict accuracy per rule pooled over the trained L and the splits."""
    out = {}
    for rule in rules:
        use = [p for p in pairs if p["L"] in lengths and p["rule"] == rule]
        n = sum(p["n"] for p in use)
        out[rule] = sum(p["correct"] for p in use) / n if n else None
    return out


def summary_lines(results: dict, splits, rules) -> list[str]:
    head = (["condition"] + [f"{s}: wrong" for s in splits] + [f"{s}: lost/gained" for s in splits]
            + [f"{r}" for r in rules])
    rows = []
    for name, res in results.items():
        t = res["totals"]
        rows.append([name] + [f"{t[s]['wrong']} of {t[s]['n']}" if s in t else "-" for s in splits]
                    + [f"{t[s]['lost']}/{t[s]['gained']}" if s in t else "-" for s in splits]
                    + ["-" if res["by_rule"].get(r) is None else f"{res['by_rule'][r]:.3f}" for r in rules])
    return table(head, rows).splitlines()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="finished run directory of scripts/v3_m3_train.py (new runs)")
    ap.add_argument("--config", default=None, help="swap config (new runs)")
    ap.add_argument("--resume", default=None, help="run directory of this script: evaluate the missing conditions")
    ap.add_argument("--checkpoint", default="final.pt", help="file in the source run's checkpoints/ (new runs)")
    ap.add_argument("--baseline", default=None, help="run of scripts/v3_m3_ablate.py of the same checkpoint")
    ap.add_argument("--final-n", type=int, default=None, help="override the evaluation's final_n (smoke runs)")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--tag", default="v3_m4_swap_r")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.resume:
        run_dir = Path(args.resume).expanduser().resolve()
        meta = json.loads((run_dir / "run_meta.json").read_text())
        raw, seed = meta["config"], int(meta["seed"])
        src = Path(meta["swap_from"])
    else:
        if not (args.run and args.config):
            ap.error("--run and --config are required for a new run")
        src = Path(args.run).expanduser().resolve()
        meta = json.loads((src / "run_meta.json").read_text())
        seed = int(meta["seed"])
        sw = {k: v for k, v in json.loads(Path(args.config).read_text()).items() if not k.startswith("_")}
        if args.final_n is not None:
            sw["final_n"] = args.final_n
        raw = evaluation_config(meta["config"], sw, all_splits=False)
        raw["swap"] = {"_doc": "exit 1's P_r of a trained PFC replaced at test time: the checkpoint 'checkpoint' of "
                               "the finished run 'from' (under $HPC_PFC_RUNS/lab), evaluated with its own P_r "
                               "('none') and with each fitted format of 'formats_run' on the same episodes. No "
                               "training.",
                       "from": src.name, "checkpoint": args.checkpoint, "config_path": args.config,
                       "formats_run": sw["formats_run"], "formats": list(sw["formats"]), "rms": sw.get("rms", 1.0),
                       "expect": list(sw.get("expect", []))}
        run_dir = new_run_dir(f"{args.tag}_s{seed}")
    block = raw["swap"]
    names = ["none"] + [f"r_{f}" for f in block["formats"]]
    c = load_route_train_config(raw)
    missing = [f for f in block["formats"]
               if not (runs_root() / "lab" / block["formats_run"] / f"exit1_{f}.pt").exists()]
    if missing:
        ap.error(f"no exit1_<format>.pt in {block['formats_run']} for {missing}")

    model = build_model(c.model, seed)
    own = setup_exit1(model, c.exit1, seed)
    pfc = make_route_pfc(model, seed)
    ck = load_params(src / "checkpoints" / block["checkpoint"], model, pfc)
    if not args.resume:
        block["step"] = int(ck["step"])
        write_run_meta(run_dir, raw, seed, extra={"threads": args.threads, "exit1": own, "swap_from": str(src)})
    (run_dir / "conditions").mkdir(exist_ok=True)
    log_file = open(run_dir / "swap.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    try:
        log(f"run directory: {run_dir}")
        log(f"seed {seed}; checkpoint {src.name}/checkpoints/{block['checkpoint']} (step {int(ck['step'])}); splits "
            f"{list(c.eval.splits)}; object sets with fresh embeddings per episode: {list(c.route.resample_sets)}; "
            f"{c.eval.final_n} episodes per (rule, L, delay, split)")
        log(f"the run's own P_r: RMS of r {own['rms_r']:.4f}")
        if not args.resume and block["expect"]:
            log("expected before the run:")
            for line in block["expect"]:
                log(f"  - {line}")
        for name in names:
            path = run_dir / "conditions" / f"{name}.json"
            if path.exists():
                continue
            info = own
            if name != "none":
                spec = {"pretrained": f"lab/{block['formats_run']}/exit1_{name[2:]}.pt", "rms": block["rms"],
                        "freeze": True}
                info = setup_exit1(model, spec, seed)
                log(f"{name}: P_r from {spec['pretrained']}, RMS of r as saved {info['rms_saved']:.4f}, times "
                    f"{info['scale']:.4f} -> {info['rms_r']:.4f}")
            fe = final_eval(model, pfc, c, seed)
            path.write_text(json.dumps({"seed": seed, "step": int(ck["step"]), "condition": name, "exit1": info,
                                        **fe}, default=jsonable))
            log(f"condition {name}: {fe['seconds']:.0f} s")
            for line in format_eval(fe, c.eval, c.train.rules):
                log("  " + line)

        done = {n: json.loads((run_dir / "conditions" / f"{n}.json").read_text()) for n in names}
        lengths, rules, splits = list(c.train.lengths), list(c.train.rules), list(c.eval.splits)
        results = {}
        for n, d in done.items():
            pairs = paired(d["rows"], done["none"]["rows"])
            results[n] = {"paired": pairs, "totals": totals(pairs, lengths), "by_rule": by_rule(pairs, lengths, rules),
                          "exit1": d["exit1"]}
        if args.baseline:
            base = Path(args.baseline).expanduser().resolve()
            theirs = json.loads((base / "conditions" / "none.json").read_text())
            same = same_rows(done["none"]["rows"], theirs["rows"])
            log(f"rows of 'none' with the same per-episode outcomes as 'none' of {base.name}, per split: "
                + ", ".join(f"{s} {a} of {n}" for s, (a, n) in same.items()))
            if all(a == n for a, n in same.values()):
                ab = json.loads((base / "ablation.json").read_text())["results"]
                for n in BASELINE_CONDITIONS:
                    if n in ab:
                        pairs = ab[n]["paired"]
                        results[f"{n} (ablate)"] = {"paired": pairs, "totals": totals(pairs, lengths),
                                                    "by_rule": by_rule(pairs, lengths, rules), "exit1": None}
            else:
                log("  not the same episodes: the baseline's conditions are not quoted")
        (run_dir / "swap.json").write_text(json.dumps({"seed": seed, "step": int(ck["step"]), "lengths": lengths,
                                                       "splits": splits, "rules": rules, "results": results},
                                                      default=jsonable))
        lines = [f"v3-M4 preparation, exit 1's P_r replaced at test time: seed {seed}, step {int(ck['step'])} of "
                 f"{src.name}; episodes of the trained L {lengths}; wrong = strict episode errors; lost / gained = "
                 f"right -> wrong / wrong -> right against 'none' on the same episodes; then strict accuracy per "
                 f"rule over both splits", ""]
        lines += summary_lines(results, splits, rules)
        for n, d in done.items():
            lines += ["", f"== {n}: strict episode accuracy per (split, rule) and L"]
            lines += format_eval(d, c.eval, c.train.rules)
        (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
        for line in lines[:len(results) + 5]:
            log(line)
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
