"""v3.4-M0 check E: the checkpoints trained on the slot layer, on the CA1 fields layer without training, on the same
episodes (hpcpfc_lab.tasks.v34_carry; model spec v3.4 section 10). No training.

Run from agent-lab/:
    .venv/bin/python -m scripts.v34_m0_carry --config configs/v34/m0_carry.json
    .venv/bin/python -m scripts.v34_m0_carry --config configs/v34/m0_carry.json --groups m3 --arms slots "fields stored" fields
    .venv/bin/python -m scripts.v34_m0_carry --config configs/v34/m0_carry.json --groups m3 --runs 0 --final-n 20   # smoke

--groups / --arms / --runs pick a subset of the config's groups, arms and of each group's runs (by position); the
base arm ("slots") is always run. --into <run dir> adds to an earlier run of this script (arms already there are not
run again; the base arm's stored outcomes are used for the comparison), so the main arms can be run first and the
controls later.

Writes $HPC_PFC_RUNS/lab/<stamp>_v34_m0_carry/ with run_meta.json, log.txt, results.json (per group, run and arm:
the summary against the base arm and the evaluation's rows), outcomes.npz (every episode's outcome per group, run and
arm, in the order of the rows) and report.txt. Figure: scripts/v34_plot_m0.py --carry <run dir>.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.config import load_json
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable, table
from hpcpfc_lab.tasks import v34_carry as vc


def _below(learned: dict) -> str:
    """Cells below the run's own "learned" line, as "failed/all" ("-" if the verdict has no such list)."""
    if not isinstance(learned, dict) or "failed" not in learned:
        return "-"
    return f"{len(learned['failed'])}/{learned.get('n_cells', '?')}"


def report(results: dict, arms: list[str], base: str) -> str:
    out = []
    for gname, group in results.items():
        runs = list(group)
        seeds = [next(iter(group[r].values()))["seed"] for r in runs]
        have = [a for a in arms if all(a in group[r] for r in runs)]
        if not have:
            continue
        n_ep = next(iter(group[runs[0]].values()))["summary"]["all"]["n"]
        out += [f"group {gname}: {len(runs)} checkpoints (seeds {seeds}), {n_ep} episodes each, the same for every arm"]
        body = []
        for a in have:
            accs = [group[r][a]["summary"]["all"]["acc"] for r in runs]
            row = [a] + [f"{v:.4f}" for v in accs] + [f"{np.mean(accs):.4f}"]
            if a == base:
                row += ["-", "-"]
            else:
                row += ["  ".join(str(group[r][a]["summary"]["all"]["lost"]) for r in runs),
                        "  ".join(str(group[r][a]["summary"]["all"]["gained"]) for r in runs)]
            row.append("  ".join(_below(group[r][a]["learned"]) for r in runs))
            body.append(row)
        out += [table(["arm"] + [f"acc s{s}" for s in seeds] + ["mean", f"episodes lost vs {base}", "gained",
                                                                   "cells below the 'learned' line"], body), ""]
        rules = [r["rule"] for r in group[runs[0]][have[0]]["summary"]["rule"]]
        body = []
        for rule in rules:
            row = [rule]
            for a in have:
                accs = [next(x["acc"] for x in group[r][a]["summary"]["rule"] if x["rule"] == rule) for r in runs]
                row.append(f"{np.mean(accs):.3f} ({min(accs):.3f})")
            body.append(row)
        out += [f"  accuracy per rule, mean over the checkpoints (lowest checkpoint)", table(["rule"] + have, body), ""]
        splits = [r["split"] for r in group[runs[0]][have[0]]["summary"]["split"]]
        body = []
        for split in splits:
            row = [split]
            for a in have:
                accs = [next(x["acc"] for x in group[r][a]["summary"]["split"] if x["split"] == split) for r in runs]
                row.append(f"{np.mean(accs):.3f}")
            body.append(row)
        out += ["  accuracy per split, mean over the checkpoints", table(["split"] + have, body), ""]
        if "held_out" in group[runs[0]][have[0]]["summary"]:
            body = []
            for flag, label in ((False, "trained cells"), (True, "held-out cells")):
                row = [label]
                for a in have:
                    accs = [next(x["acc"] for x in group[r][a]["summary"]["held_out"] if x["held_out"] == flag)
                            for r in runs]
                    row.append(f"{np.mean(accs):.3f}")
                body.append(row)
            out += ["  the grid's trained and held-out cells, mean over the checkpoints", table([""] + have, body), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--runs", type=int, nargs="*", default=None, help="positions in each group's list of runs")
    ap.add_argument("--final-n", type=int, default=None, help="override eval.final_n (smoke runs; then the stored "
                    "evaluation is not reproduced)")
    ap.add_argument("--into", default=None, help="an earlier run directory of this script to add to")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v34_m0_carry")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    raw = load_json(args.config)
    base = raw["base"]
    arm_changes = {a["name"]: {k: v for k, v in a.get("model", {}).items() if not k.startswith("_")}
                   for a in raw["arms"]}
    arms = list(arm_changes) if args.arms is None else [a for a in arm_changes if a in args.arms or a == base]
    unknown = [a for a in (args.arms or []) if a not in arm_changes]
    groups = {g: spec for g, spec in raw["groups"].items() if args.groups is None or g in args.groups}
    if unknown or (args.groups and set(args.groups) - set(raw["groups"])):
        ap.error(f"unknown arms {unknown} or groups {sorted(set(args.groups or []) - set(raw['groups']))}")

    if args.into:
        run_dir = Path(args.into).expanduser().resolve()
        results = json.loads((run_dir / "results.json").read_text())
        saved = dict(np.load(run_dir / "outcomes.npz"))
    else:
        run_dir = new_run_dir(args.tag)
        write_run_meta(run_dir, raw, None, extra={"config_path": args.config, "threads": args.threads,
                                                  "final_n": args.final_n})
        results, saved = {}, {}
    log_file = (run_dir / "log.txt").open("a")

    def log(msg=""):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    log(f"arms: {arms}; groups: {list(groups)}; runs: {args.runs if args.runs is not None else 'all'}; final_n: "
        f"{args.final_n or 'the runs own'}")
    log("expected before the run:")
    for line in raw.get("expect", []):
        log(f"  - {line}")
    t0 = time.time()
    for gname, spec in groups.items():
        runs = spec["runs"] if args.runs is None else [spec["runs"][i] for i in args.runs]
        stored = spec.get("stored_eval", [None] * len(spec["runs"]))
        for rel in runs:
            src = runs_root() / rel
            per_run = results.setdefault(gname, {}).setdefault(rel, {})
            base_rows = None
            key = f"{gname}|{rel}|{base}"
            if base in per_run and key in saved:   # --into: the base arm's outcomes of the earlier run, row by row
                ok, i, base_rows = saved[key], 0, []
                for r in per_run[base]["rows"]:
                    base_rows.append({**r, "ok": ok[i:i + r["n"]].tolist()})
                    i += r["n"]
            for a in [base] + [x for x in arms if x != base]:
                if a in per_run and (a != base or base_rows is not None):
                    continue
                got = vc.evaluate_checkpoint(src, spec["kind"], arm_changes[a], spec.get("resample_sets"), args.final_n)
                if a == base:
                    base_rows = got["rows"]
                    ref = stored[spec["runs"].index(rel)]
                    same = vc.same_as_stored(got["rows"], runs_root() / ref / "final_eval.json") if ref else None
                else:
                    same = None
                summary = vc.summarize(got["rows"], None if a == base else base_rows)
                per_run[a] = {"seed": got["seed"], "step": got["step"], "seconds": got["seconds"], "summary": summary,
                              "learned": got["learned"], "rows": vc.light(got["rows"]), "model": got["model"],
                              "same_rows_as_stored": same}
                saved[f"{gname}|{rel}|{a}"] = vc.outcomes(got["rows"])
                s = summary["all"]
                extra = "" if a == base else f"; lost {s['lost']}, gained {s['gained']} of {s['n']} against {base}"
                if same is not None:
                    extra += f"; rows with the stored evaluation's outcomes: {same[0]} of {same[1]}"
                log(f"  {gname} {Path(rel).name} [{a}]: acc {s['acc']:.4f}; cells below the 'learned' line "
                    f"{_below(got['learned'])}{extra} ({got['seconds']:.0f} s)")
                (run_dir / "results.json").write_text(json.dumps(results, default=jsonable))
                np.savez_compressed(run_dir / "outcomes.npz", **saved)
    text = report(results, list(arm_changes), base)
    log("")
    log(text)
    (run_dir / "report.txt").write_text("expected before the run:\n" + "\n".join(
        f"  - {line}" for line in raw.get("expect", [])) + "\n\n" + text + "\n")
    log(f"done in {time.time() - t0:.0f} s; run directory: {run_dir}")
    log_file.close()


if __name__ == "__main__":
    main()
