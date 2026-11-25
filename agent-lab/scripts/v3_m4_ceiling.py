"""v3-M4 preparation, part 2: B1, B3, B4 on the route environment without training PFC
(hpcpfc_lab.tasks.v3_m4_ceiling). Readers (MLPs) are trained; PFC is not.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m4_ceiling --config configs/v3/m4_space.json                  # about 15 minutes
    .venv/bin/python -m scripts.v3_m4_ceiling --config configs/v3/m4_space.json --collect-only   # 2 - 3 minutes
    .venv/bin/python -m scripts.v3_m4_ceiling --config configs/v3/m4_space.json --steps 300 --n-train 256 \
        --n-eval 64 --tag v3_m4_ceiling_smoke
    .venv/bin/python -m scripts.v3_m4_ceiling --config configs/v3/m4_space.json --shortcut-share B3=0.5 B4=0 \
        --rules B3 B4 --tag v3_m4_ceiling_filtered      # the variant SpaceParams.shortcut_share (off by default)

Step 1 (collect): the scripted controller through the complete step() on every (rule, L, delay, region); prints,
per rule and region, whether every episode is right, in how many steps, and whether the pointer is exactly on "me",
X (, Y) when PFC reads r there. The run stops here if that fails (the readers would mean nothing).
Step 2 (readers): per source of P_r, rule and read style, readers trained on the training region's episodes; their
accuracy on held-out episodes of the training region and on the test region, with the baselines that need no r.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m4_ceiling/ with run_meta.json, log.txt, report.txt and results.json (the
checks, the reader rows, the baselines, the summary). Figure: scripts/v3_plot_m4.py --ceiling.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import PRESETS, load_json, model_config_from_dict
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.tasks import v3_m4_ceiling as ce
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_space import SPACE_RULES, SpaceParams
from hpcpfc_lab.tasks.route_train import lattice_h


def load_config(path):
    raw = load_json(path)
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r} in {path}")
    changes = {k: v for k, v in raw.get("model", {}).items() if not k.startswith("_")}
    cfg = model_config_from_dict({**PRESETS[preset], **changes}, str(path))
    return (cfg, RouteParams.from_dict(raw.get("route", {})), SpaceParams.from_dict(raw.get("space", {})),
            ControllerParams.from_dict(raw.get("controller", {})), ce.CeilingParams.from_dict(raw.get("ceiling", {})),
            raw)


def fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def format_report(checks: dict, rows: list[dict], base: dict, summary: dict, prm: ce.CeilingParams) -> str:
    out = ["B1, B3, B4 on the route environment, no PFC trained.", "",
           "== step 1, the scripted controller through the model: episodes right / pointer on 'me', X (, Y) at the "
           "reads / of; largest |h - h of the lattice point| at a read; steps to the answer"]
    out.append(table(["rule", "set", "region", "right", "cells right", "of", "h dev", "steps"],
                     [[rule, which, region, str(c["correct"]), str(c["cells_right"]), str(c["n"]),
                       f"{c['h_dev']:.1e}", f"{c['steps'][0]}..{c['steps'][1]}"]
                      for (rule, which, region), c in checks.items()]))
    if not rows:
        return "\n".join(out)
    out += ["", f"== step 2, readers of r trained on the training region (L {list(prm.train_lengths)}): accuracy on "
                f"the test episodes of the trained L, lowest - highest of {prm.readers_per} readers; carries = every "
                f"reader >= {prm.pass_acc:g} in the test region"]
    body = []
    for key, e in summary.items():
        source, rule, style = key.split("|")
        body.append([rule, style, source, f"{min(e['train']):.3f} - {max(e['train']):.3f}",
                     f"{min(e['test']):.3f} - {max(e['test']):.3f}", "yes" if e["carries"] else "NO"])
    out.append(table(["rule", "style", "source", "training region", "test region", "carries"], sorted(body)))
    out += ["", "== the same readers on subsets of the test episodes (mean over readers): the untrained L; questions "
                "with / without the shortcut that needs no r; 'me' on an empty site / on a landmark"]
    names = ("other_L", "shortcut", "no_shortcut", "me_empty", "me_landmark", "heads")
    body = []
    for key in summary:
        source, rule, style = key.split("|")
        mine = [r for r in rows if (r["source"], r["rule"], r["style"]) == (source, rule, style)]
        for region in ("train", "test"):
            vals = []
            for n in names:
                got = [r.get(f"{region}|{n}") for r in mine]
                vals.append(fmt(float(np.mean(got))) if all(g is not None for g in got) else "-")
            body.append([rule, style, source, region] + vals)
    out.append(table(["rule", "style", "source", "region", "L not trained", "shortcut", "no shortcut", "me empty",
                      "me landmark", "all heads"], sorted(body)))
    out += ["", "== baselines that need no r, on the test episodes of the trained L"]
    body = []
    for rule, per in base.items():
        for region, b in per.items():
            body.append([rule, region, str(b["n"]), fmt(b["majority"]), fmt(b.get("route_order")),
                         fmt(b.get("heading")), fmt(b.get("shortcut_share")), fmt(b.get("me_empty_share"))])
    out.append(table(["rule", "region", "n", "most frequent", "B3 route order", "B4 heading", "shortcut share",
                      "me empty share"], body))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0, help="model seed and seed of the episodes")
    ap.add_argument("--collect-only", action="store_true", help="step 1 only")
    ap.add_argument("--steps", type=int, default=None, help="override ceiling.steps (smoke runs)")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-eval", type=int, default=None)
    ap.add_argument("--sources", nargs="*", default=None, help="a subset of ceiling.sources")
    ap.add_argument("--rules", nargs="*", default=list(SPACE_RULES), choices=list(SPACE_RULES))
    ap.add_argument("--shortcut-share", nargs="*", default=None, metavar="RULE=P",
                    help="override space.shortcut_share, e.g. B3=0.5 B4=0 (the readers' training and test episodes)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m4_ceiling")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg, rp, sp, cp, prm, raw = load_config(args.config)
    changes = {k: v for k, v in (("steps", args.steps), ("n_train", args.n_train), ("n_eval", args.n_eval))
               if v is not None}
    if args.sources is not None:
        unknown = [s for s in args.sources if s not in prm.sources]
        if unknown:
            ap.error(f"--sources: {unknown} not in the config ({list(prm.sources)})")
        changes["sources"] = {s: prm.sources[s] for s in args.sources}
    prm = dataclasses.replace(prm, **changes)
    if args.shortcut_share is not None:
        sp = dataclasses.replace(sp, shortcut_share={k: float(v) for k, v in
                                                     (item.split("=") for item in args.shortcut_share)})
    missing = [p for p in prm.sources.values() if not (runs_root() / p).exists()]
    if missing and not args.collect_only:
        raise SystemExit(f"ceiling.sources not found under {runs_root()}: {missing}")

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, args.seed, extra={"config_path": args.config, "ceiling": dataclasses.asdict(prm),
                                                   "model_config": dataclasses.asdict(cfg), "rules": args.rules,
                                                   "space": dataclasses.asdict(sp)})
    log_file = (run_dir / "log.txt").open("a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    log(f"shortcut questions: {sp.shortcut_share or 'not filtered (as drawn)'}")
    log("expected before the run:")
    for line in raw.get("ceiling", {}).get("expect", []):
        log(f"  - {line}")

    model = build_model(cfg, args.seed)
    H = lattice_h(model)
    checks, pools, evals = {}, {}, {}
    t0 = time.time()
    for rule in args.rules:
        got = ce.collect(model, H, rp, sp, cp, rule, prm.train_lengths, "train", prm.n_train, args.seed, "pool", prm)
        pools[rule], checks[(rule, "pool", "train")] = got["data"], got["check"]
        evals[rule] = {}
        for region in rp.regions:
            got = ce.collect(model, H, rp, sp, cp, rule, prm.eval_lengths, region, prm.n_eval, args.seed, "eval", prm)
            evals[rule][region], checks[(rule, "eval", region)] = got["data"], got["check"]
        for (r, which, region), c in checks.items():
            if r == rule:
                log(f"collect {rule} {which} {region}: right {c['correct']} / pointer on the visits {c['cells_right']} "
                    f"of {c['n']}; h dev {c['h_dev']:.1e}; steps {c['steps'][0]}..{c['steps'][1]}; "
                    f"{'ok' if ce.check_passes(c, rule, prm) else 'FAILED'}")
    log(f"collect: {time.time() - t0:.0f}s")
    ok = all(ce.check_passes(c, rule, prm) for (rule, _, _), c in checks.items())

    rows, base, summary = [], {}, {}

    def save():
        (run_dir / "results.json").write_text(json.dumps(
            {"ceiling": dataclasses.asdict(prm), "space": dataclasses.asdict(sp), "seed": args.seed,
             "collect_ok": ok,
             "checks": {"|".join(k): v for k, v in checks.items()}, "rows": rows, "baselines": base,
             "summary": summary}, indent=1, default=jsonable))

    save()
    if not ok:
        log("the scripted controller's check FAILED: no readers are trained")
    elif not args.collect_only:
        base.update({rule: ce.baselines(pools[rule], evals[rule], prm) for rule in args.rules})
        for rule, per in base.items():
            log(f"baselines {rule}: " + "; ".join(f"{region} " + ", ".join(
                f"{k} {v:.3f}" for k, v in b.items() if k != "n") for region, b in per.items()))
        tables = ce.load_r_tables(H, prm)
        for name, tab in tables.items():
            log(f"source {name}: {tab['path']}, scaled by {tab['scale']:.4f} to RMS {prm.rms:g}")
        t0 = time.time()
        for name, tab in tables.items():
            rows.extend(ce.run_readers({name: tab}, pools, evals, rp, cfg.n_items, prm, log, None))
            summary.update(ce.summarize(rows, prm))
            save()
        log(f"readers: {time.time() - t0:.0f}s")
    report = format_report(checks, rows, base, summary, prm)
    log(report)
    (run_dir / "report.txt").write_text(report + "\n")
    log(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
