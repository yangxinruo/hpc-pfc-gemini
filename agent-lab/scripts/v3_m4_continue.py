"""v3-M4: continue a finished training run (scripts/v3_m4_train.py) for more steps, optionally with another learning
rate, as a new run. Named variants of the training method; the finished run is not touched.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m4_continue --from <finished run dir> --steps 10000 [--lr-scale 0.1] [--tag <tag>]
    .venv/bin/python -m scripts.v3_m4_train --resume <the run directory this prints>

This script only prepares the new run directory $HPC_PFC_RUNS/lab/<stamp>_<tag>_s<seed>/ (default tag: the finished
run's with "_more" or, with --lr-scale 0.1, "_lr0p1"): a copy of the finished run's checkpoints/latest.pt (parameters,
optimizer state, random streams, history, evaluations, step) and a run_meta.json whose config is the finished run's
with curriculum.max_steps raised by --steps, train.lr multiplied by --lr-scale, and a block "continue" {from,
from_step, from_stop, steps, lr_before, lr_scale}. scripts/v3_m4_train.py --resume then trains on from that step (the
stop rule is the config's: the criterion or the new max_steps) and runs the same final evaluation on the same
episodes. On Hoffman2 the prepared directory goes into the gateway run's outputs/lab/ and scripts/hoffman2/m4_job.sh
resumes it (README.md there).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta


def continued_config(raw: dict, src_name: str, ck: dict, steps: int, lr_scale: float) -> dict:
    """The finished run's config for `steps` more steps with the learning rate times lr_scale (module docstring)."""
    if steps <= 0 or lr_scale <= 0:
        raise ValueError("steps and lr_scale have to be positive")
    out = json.loads(json.dumps(raw))
    lr_before = float(out["train"]["lr"])
    out["train"]["lr"] = lr_before * float(lr_scale)
    out["curriculum"]["max_steps"] = int(ck["step"]) + int(steps)
    out["continue"] = {"_doc": "this run continues the finished run 'from' (under $HPC_PFC_RUNS/lab) from its last "
                               "step: its checkpoints/latest.pt was copied here (scripts/v3_m4_continue.py)",
                       "from": src_name, "from_step": int(ck["step"]), "from_stop": ck.get("stop"),
                       "steps": int(steps), "lr_before": lr_before, "lr_scale": float(lr_scale)}
    return out


def prepare(src: Path, run_dir: Path, steps: int, lr_scale: float) -> dict:
    """Copy src's latest.pt into run_dir and return the continued config (run_meta.json is the caller's)."""
    src = Path(src)
    if not (src / "checkpoints" / "final.pt").exists():
        raise FileNotFoundError(f"{src} has not finished (no checkpoints/final.pt)")
    meta = json.loads((src / "run_meta.json").read_text())
    ck = torch.load(src / "checkpoints" / "latest.pt", weights_only=False)
    raw = continued_config(meta["config"], src.name, ck, steps, lr_scale)
    (Path(run_dir) / "checkpoints").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "checkpoints" / "latest.pt", Path(run_dir) / "checkpoints" / "latest.pt")
    return {"config": raw, "seed": int(meta["seed"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="finished run directory of scripts/v3_m4_train.py")
    ap.add_argument("--steps", type=int, required=True, help="further training steps (at most)")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="the learning rate is multiplied by this")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    src = Path(args.src).expanduser().resolve()
    meta = json.loads((src / "run_meta.json").read_text())
    base = src.name.split("_", 1)[1].rsplit("_s", 1)[0]
    tag = args.tag or base + ("_more" if args.lr_scale == 1.0 else f"_lr{args.lr_scale:g}".replace(".", "p"))
    run_dir = new_run_dir(f"{tag}_s{int(meta['seed'])}")
    got = prepare(src, run_dir, args.steps, args.lr_scale)
    write_run_meta(run_dir, got["config"], got["seed"], extra={"continued_from": str(src)})
    print(f"continues {src.name} from step {got['config']['continue']['from_step']} for up to {args.steps} steps, "
          f"learning rate {got['config']['continue']['lr_before']:g} -> {got['config']['train']['lr']:g}")
    print(run_dir)


if __name__ == "__main__":
    main()
