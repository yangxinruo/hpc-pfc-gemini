"""v3-M2, part 2: exit 1 on at least 5 P_r seeds (hpcpfc_lab.model.v3_m2_exit1). Readers are trained; PFC is not.

Run from agent-lab/ (about 15 s per training run of 12000 steps; about 25 minutes in all):
    .venv/bin/python -m scripts.v3_m2_exit1 --config configs/v3/m2_exit1.json
    .venv/bin/python -m scripts.v3_m2_exit1 --config configs/v3/m2_exit1.json --steps 300 --p-seeds 0 5 --tag v3_m2_exit1_smoke
    .venv/bin/python -m scripts.v3_m2_exit1 --config configs/v3/m2_exit1.json --targets shifts --no-formats --tag v3_m2_exit1_shifts

For every learned P_r (v3-M0's saved ones where they exist, the others pretrained by the same procedure) and for the
two fixed formats: the readers of each target trained in the training region only and one ceiling reader trained on
the whole square, with their accuracy in both regions; and what r looks like as a function of position.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m2_exit1/ with run_meta.json, log.txt, report.txt, results.json (rows, format
statistics, summary), r_maps.npz (r at every lattice point per source, [x, y, component]) and exit1_<source>.pt for
every P_r made here ({"weight": (d_r, N_h) acting on h itself, ...}). Figures: scripts/v3_plot_m2.py --exit1.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model import v3_m0_exit1 as m0
from hpcpfc_lab.model import v3_m2_exit1 as ex
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import PRESETS, load_json, model_config_from_dict
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable, table

REF_M0 = {0: 0.988, 1: 0.995, 2: 1.000, 3: 0.333, 4: 0.412}    # v3-M0 check 15, v3.3, mean of two readers


def load_config(path):
    raw = load_json(path)
    preset = raw.get("preset", "v3.3")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r} in {path}")
    changes = {k: v for k, v in raw.get("model", {}).items() if not k.startswith("_")}
    cfg = model_config_from_dict({**PRESETS[preset], **changes}, str(path))
    return cfg, ex.Exit1M2Params.from_dict(raw.get("exit1", {})), raw


def format_report(rows: list[dict], stats: dict, summary: dict, prm: ex.Exit1M2Params, info: dict) -> str:
    per = summary["per"]
    out = [f"exit 1, r = P_r h (d_r {info['d_r']}, N_h {info['n_h']}); readers trained in the training region only; "
           f"a P_r carries over when every reader's test accuracy >= {prm.pass_acc:g}",
           f"targets: cells = (dx, dy) in -{prm.disp_max} .. {prm.disp_max} between two cells, x regions "
           f"{prm.cells_regions}, chance {1 / (2 * prm.disp_max + 1) ** 2:.4f}; sites = displacement in sites between "
           f"two landmark sites, site columns {prm.site_regions}, chance {1 / (2 * prm.n_sites - 1) ** 2:.4f}; shifts "
           f"(a control) = the displacements of 'sites' between any two cells of the x region",
           f"learned P_r: loaded {info['loaded']} from {prm.reuse_run}, pretrained here {info['pretrained']}", ""]
    sources = [("learned", s) for s in summary["learned_seeds"]] + [(f, 0) for f in prm.formats]
    for target in prm.targets:
        body = []
        for source, s in sources:
            e = per.get(f"{source}|{s}|{target}")
            if e is None:
                continue
            st = stats.get(f"{source}|{s}", {})
            ref = f"{REF_M0[s]:.3f}" if (source == "learned" and target == "cells" and s in REF_M0) else "-"
            body.append([source, str(s), " ".join(f"{a:.3f}" for a in e["test"]), f"{e['test_min']:.3f}",
                         f"{min(e['train']):.3f}", "-" if e["ceiling_test"] is None else f"{e['ceiling_test']:.3f}",
                         "yes" if e["carries"] else "NO", ref, f"{st.get('lin_r2', float('nan')):.3f}",
                         f"{st.get('slow_x', float('nan')):.3f}", f"{st.get('new_codes', float('nan')):.2f}",
                         "-" if st.get("fit_r2") is None else f"{st['fit_r2']:.3f}"])
        out.append(f"== target {target}: test-region accuracy of each reader; lowest; lowest training-region accuracy; "
                   "the ceiling reader (trained on the whole square) in the test region; v3-M0's number; the format "
                   "of r (lin_r2, slow_x, new_codes); the fixed formats' fit R^2")
        out.append(table(["source", "seed", "readers (test)", "min", "train min", "ceiling", "carries", "v3-M0",
                          "lin_r2", "slow_x", "new_codes", "fit R2"], body))
        out.append("")
    n = len(summary["learned_seeds"])
    out.append("== learned P_r that carry over: " + ", ".join(f"{t}: {c}/{n}" for t, c in summary["n_carry"].items()))
    if "selection" in summary:
        sel = summary["selection"]
        out.append(f"selecting by one reader on 'cells' (reader 0 >= {prm.pass_acc:g}): seeds "
                   f"{sel['picked_by_reader0_cells']}; of those, carrying over on every reader and target: "
                   f"{sel['carry_on_everything']}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override exit1.steps (smoke runs)")
    ap.add_argument("--p-seeds", type=int, nargs="*", help="override exit1.p_seeds")
    ap.add_argument("--targets", nargs="*", choices=list(ex.TARGETS), help="override exit1.targets")
    ap.add_argument("--no-formats", action="store_true", help="skip the fixed formats")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m2_exit1")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg, prm, raw = load_config(args.config)
    changes = {k: v for k, v in (("steps", args.steps), ("p_seeds", tuple(args.p_seeds) if args.p_seeds else None),
                                 ("targets", tuple(args.targets) if args.targets else None),
                                 ("formats", () if args.no_formats else None)) if v is not None}
    prm = dataclasses.replace(prm, **changes)
    reuse = None if prm.reuse_run is None else runs_root() / "lab" / prm.reuse_run
    if reuse is not None and not reuse.is_dir():
        raise SystemExit(f"exit1.reuse_run {reuse} does not exist")
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, list(prm.p_seeds), extra={"config_path": args.config,
                                                           "exit1": dataclasses.asdict(prm),
                                                           "model_config": dataclasses.asdict(cfg)})
    log_file = (run_dir / "log.txt").open("a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    rows, stats, maps = [], {}, {}
    info = {"d_r": cfg.d_r, "n_h": cfg.ca3_cells, "loaded": [], "pretrained": []}
    x_split = prm.cells_regions["train"][1]

    def save():
        summary = ex.summarize(rows, prm)
        (run_dir / "results.json").write_text(json.dumps(
            {"exit1": dataclasses.asdict(prm), "rows": rows, "format_stats": stats, "summary": summary, "info": info},
            indent=1, default=jsonable))
        return summary

    def do_source(model, feat, rms, proj, source, seed, extra=None):
        t0 = time.time()
        R = ex.r_map(feat, proj)
        stats[f"{source}|{seed}"] = {**ex.format_stats(R, x_split), **(extra or {})}
        maps[f"{source}_{seed}"] = R.astype(np.float32)
        log(f"{source} seed {seed}: " + ", ".join(f"{k} {v:.3f}" for k, v in stats[f"{source}|{seed}"].items()
                                                  if v is not None))
        rows.extend(ex.run_source(feat, proj, source, seed, prm, model.mec.lattice.side, log))
        save()
        log(f"  {time.time() - t0:.0f}s")

    for s in prm.p_seeds:
        model = build_model(cfg, s)
        feat, rms = m0.h_features(model)
        path = None if reuse is None else reuse / f"exit1_{prm.code}_seed{s}.pt"
        extra = {}
        if path is not None and path.exists():
            proj = ex.load_learned(path, rms)
            info["loaded"].append(s)
        else:
            t0 = time.time()
            proj, probe = ex.pretrain(model, feat, prm, s)
            side, mp = model.mec.lattice.side, prm.m0_params()
            extra = {"whole_train": m0.accuracy(probe, feat, prm.cells_regions["train"], side, mp),
                     "whole_test": m0.accuracy(probe, feat, prm.cells_regions["test"], side, mp)}
            info["pretrained"].append(s)
            torch.save({"weight": proj.weight.detach().to(torch.float64) / rms, "code": prm.code, "p_seed": s,
                        "d_r": cfg.d_r, "steps": prm.steps, "regions": prm.cells_regions,
                        "note": "pretrained on the whole square as v3-M0's stage 'whole'; acts on h"},
                       run_dir / f"exit1_learned_seed{s}.pt")
            log(f"learned seed {s}: pretrained in {time.time() - t0:.0f}s, whole-square probe train "
                f"{extra['whole_train']:.3f}, test {extra['whole_test']:.3f}")
        do_source(model, feat, rms, proj, "learned", s, extra)

    model = build_model(cfg, 0)
    feat, rms = m0.h_features(model)
    for kind in prm.formats:
        proj, r2 = ex.fit_format(feat, kind, prm, model.mec.lattice.side, cfg.d_r)
        torch.save({"weight": proj.weight.detach().to(torch.float64) / rms, "code": prm.code, "format": kind,
                    "d_r": cfg.d_r, "fit_r2": r2, "note": "ridge fit of a fixed format (measured only); acts on h"},
                   run_dir / f"exit1_{kind}.pt")
        do_source(model, feat, rms, proj, kind, 0, {"fit_r2": r2})

    np.savez_compressed(run_dir / "r_maps.npz", **maps)
    summary = save()
    report = format_report(rows, stats, summary, prm, info)
    log(report)
    (run_dir / "report.txt").write_text(report + "\n")
    log(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
