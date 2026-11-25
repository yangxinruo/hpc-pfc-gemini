"""M1 / M3 exit-1 decoding check: relative position from two (or three) readouts, training region -> test region
(hpcpfc_lab.model.exit1_decode). No PFC is trained; each run trains a small probe.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_exit1_decode --config configs/v11/m1_exit1_decode.json
    .venv/bin/python -m scripts.v11_exit1_decode --config configs/v11/m1_exit1_decode.json --seeds 0 --inputs mec_phase
    .venv/bin/python -m scripts.v11_exit1_decode --config configs/v11/m3_exit1_decode.json --workers 3 --threads 1

--workers runs the seeds in parallel processes (each with --threads torch threads).

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_<config stem>/ with run_meta.json, report.txt and results.json.
Figures: scripts/v11_plot_exit1.py.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import load_json, model_config_from_dict
from hpcpfc_lab.model.exit1_decode import (BOTTLENECKED, INPUTS, STAGE_B, DecodeParams, base_features,
                                           train_and_test)
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table


def label(r: dict) -> str:
    return f"{r['input']} (d_r {r['d_r']})" if r["d_r"] else r["input"]


def format_report(rows: list[dict], prm: DecodeParams, seeds: list[int]) -> str:
    out = [f"seeds: {seeds}; probe MLP {list(prm.hidden)}, {prm.steps} steps of {prm.batch} pairs, Adam {prm.lr:g}; "
           f"regions {prm.regions}; {prm.n_eval} test pairs per region",
           "order: same row, |dx| 1 .. %d, chance 0.5; displacement: dx, dy in +-%d, chance %.4f"
           % (prm.order_max_dx, prm.disp_max, 1 / (2 * prm.disp_max + 1) ** 2)]
    if any(t in STAGE_B for t in prm.targets):
        out.append(f"stage B (points in a {prm.disp_max + 1} x {prm.disp_max + 1} box): near (B3, me / X / Y, chance 0.5), "
                   "direction (B4, chance 0.25); *_disp name the displacements, 'derived' = the answer read from them")
    out.append("")
    for target in prm.targets:
        out.append(f"== {target}")
        keys = list(dict.fromkeys(label(r) for r in rows if r["target"] == target))
        trows = []
        for k in keys:
            rs = [r for r in rows if r["target"] == target and label(r) == k]
            extra = ([stats([r["acc_sign_train"] for r in rs]), stats([r["acc_sign_test"] for r in rs])]
                     if target == "order_dx" else [])
            if target in ("near_disp", "direction_disp"):
                extra = [stats([r["acc_derived_train"] for r in rs]), stats([r["acc_derived_test"] for r in rs])]
            trows.append([k, stats([r["acc_train"] for r in rs]), stats([r["acc_test"] for r in rs])] + extra
                         + [stats([r["loss_curve"][-1][1] for r in rs])])
        head = ["input", "train region", "test region"]
        if target == "order_dx":
            head = ["input", "dx exact, train", "dx exact, test", "order from dx, train", "order from dx, test"]
        if target in ("near_disp", "direction_disp"):
            head = ["input", "all exact, train", "all exact, test", "derived, train", "derived, test"]
        out.append(table(head + ["final loss"], trows))
        if target in ("order", "order_dx"):
            mags = [m for m in (1, 2, 3, 5, 8, 10, 25) if m <= prm.order_max_dx]
            out.append(f"test-region accuracy by |dx| ({', '.join(map(str, mags))}):")
            trows = []
            for k in keys:
                rs = [r for r in rows if r["target"] == target and label(r) == k]
                trows.append([k] + [stats([r["acc_test_by_absdx"][m] for r in rs]) for m in mags])
            out.append(table(["input"] + [str(m) for m in mags], trows))
        out.append("")
    return "\n".join(out)


def _run_seed(cfg, prm: DecodeParams, s: int, inputs: list[str], threads: int | None) -> list[dict]:
    if threads:
        torch.set_num_threads(threads)
    model = build_model(cfg, s)
    base = base_features(model, prm)
    side = model.mec.grid.side
    rows = []
    for kind in inputs:
        feats = base["h" if kind in BOTTLENECKED else kind]
        for d_r in (prm.d_r if kind in BOTTLENECKED else (None,)):
            for target in prm.targets:
                t0 = time.time()
                r = train_and_test(feats, kind, d_r, target, prm, side, s)
                r["seed"] = s
                rows.append(r)
                print(f"seed {s} {label(r):22s} {target:14s} train {r['acc_train']:.3f} test {r['acc_test']:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--inputs", nargs="*", choices=list(INPUTS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=1, help="seeds run in parallel processes")
    ap.add_argument("--threads", type=int, default=None, help="torch threads per process")
    args = ap.parse_args()

    raw = load_json(args.config)
    cfg = model_config_from_dict(raw["model"], args.config)
    prm = DecodeParams.from_dict(raw.get("decode", {}))
    seeds = args.seeds if args.seeds else [int(s) for s in raw["seeds"]]
    inputs = args.inputs or list(prm.inputs)
    run_dir = new_run_dir(args.tag or f"v11_{Path(args.config).stem}")
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "inputs": inputs, "workers": args.workers,
                                               "threads": args.threads})
    print(f"run directory: {run_dir}", flush=True)

    rows = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for part in ex.map(_run_seed, *zip(*[(cfg, prm, s, inputs, args.threads) for s in seeds])):
                rows += part
    else:
        for s in seeds:
            rows += _run_seed(cfg, prm, s, inputs, args.threads)
            (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "rows": rows}, indent=1,
                                                             default=jsonable))
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "rows": rows}, indent=1, default=jsonable))
    report = format_report(rows, prm, seeds)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    print(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
