"""v3-M4 preparation, part 1: what an r that repeats with the shift between the regions costs. Can the region be told
from r at one place (hpcpfc_lab.model.v3_m4_exit1.which_half)? A small MLP is trained; PFC is not. Seconds.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m4_which_half --exit1 <run of v3_m4_exit1>

Reads r at every lattice point (r_maps.npz) of that run's formats and of its reference runs (v3-M2's learned P_r,
"linear", "periodic"). Expected, written before the first run (2026-11-15): the formats whose x periods divide the
shift (x32, x32_16) at chance, 0.5, on held-out places (their two regions have the same r by construction; the fit
differs by 0.4% of the RMS of r, which a reader could only use by remembering places); every other source near 1.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m4_which_half/ with run_meta.json, which_half.json and report.txt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model import v3_m2_exit1 as ex
from hpcpfc_lab.model import v3_m4_exit1 as m4
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exit1", required=True, help="run directory of scripts/v3_m4_exit1.py")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2], help="seeds of the split and the reader")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="v3_m4_which_half")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    src = Path(args.exit1).expanduser().resolve()
    res = json.loads((src / "results.json").read_text())
    prm = ex.Exit1M2Params.from_dict(res["exit1"])
    shift = int(res["m4"]["shift"])
    maps = {}
    for name in res["m4"].get("reference_runs", []):
        path = runs_root() / "lab" / name / "r_maps.npz"
        if path.exists():
            for key, R in np.load(path).items():
                maps.setdefault(key, np.asarray(R, dtype=np.float64))
    for key, R in np.load(src / "r_maps.npz").items():
        maps[key] = np.asarray(R, dtype=np.float64)

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"exit1_run": src.name, "shift": shift, "seeds": args.seeds, "steps": args.steps},
                   args.seeds)
    out, body = {}, []
    for key, R in maps.items():
        rows = [m4.which_half(R, shift, prm, seed=s, steps=args.steps) for s in args.seeds]
        out[key] = rows
        body.append([key, " ".join(f"{r['half_acc_test']:.3f}" for r in rows),
                     f"{min(r['half_acc_train'] for r in rows):.3f}", f"{m4.half_match(R, shift, prm)['half_rms']:.4f}"])
        print(f"{key}: held-out {body[-1][1]}, training (lowest) {body[-1][2]}", flush=True)
    (run_dir / "which_half.json").write_text(json.dumps({"exit1_run": src.name, "shift": shift, "results": out},
                                                        indent=1, default=jsonable))
    report = "\n".join([
        f"which region from r at one place (shift {shift}; {out[next(iter(out))][0]['half_pairs']} twin pairs of "
        f"places, half held out; an MLP per seed {args.seeds}; chance 0.5)",
        table(["source", "held-out pairs", "training pairs (lowest)", "half rms"], body)])
    (run_dir / "report.txt").write_text(report + "\n")
    print(report)
    print(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
