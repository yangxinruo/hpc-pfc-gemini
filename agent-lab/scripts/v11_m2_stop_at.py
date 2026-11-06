"""Stop an M2 training run at its latest checkpoint from outside (the process already killed), as the run itself would
have stopped there: a stop rule decided while the run was going (M2e: the user's long-L fail check, added at step
3000 of the first runs, which had started with the earlier config).

Loads checkpoints/latest.pt; if the periodic evaluation at that step is not in it yet (latest.pt is written before
that step's evaluation), repeats it with the run's own random streams (tasks.m2_train.periodic_eval: the same
episodes and noise, so the same numbers as in train.log) and appends it; writes history.json, evals.json, final.pt
(parameters, with "stop" = the reason) and stop_note.json. Then

    .venv/bin/python -m scripts.v11_m2_train --resume <run dir>

finds final.pt and runs only the final evaluation.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2_stop_at --run <run dir> --reason "<why>" [--threads 4]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import git_state
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params, load_train_config, periodic_eval, save_checkpoint
from hpcpfc_lab.tasks.train import make_optimizer, make_pfc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run_dir = Path(args.run)
    ck_dir = run_dir / "checkpoints"
    if (ck_dir / "final.pt").exists():
        raise SystemExit(f"{run_dir} already has final.pt")
    meta = json.loads((run_dir / "run_meta.json").read_text())
    cfg, sp, tp, cp, ep, rp, *_ = load_train_config(meta["config"])
    seed = int(meta["seed"])
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    opt = make_optimizer(model, pfc, tp)
    ck = load_params(ck_dir / "latest.pt", model, pfc, opt)
    step, evals, history = int(ck["step"]), ck["evals"], ck["history"]
    added = False
    if not evals or evals[-1]["step"] != step:
        ev = periodic_eval(model, pfc, sp, tp, ep, seed, step)
        ev.update(level=ck["curriculum"]["level"], note="repeated by scripts.v11_m2_stop_at after the run was stopped")
        evals.append(ev)
        added = True
    (run_dir / "history.json").write_text(json.dumps(history, default=jsonable))
    (run_dir / "evals.json").write_text(json.dumps(evals, default=jsonable))
    save_checkpoint(ck_dir / "final.pt", step, model, pfc, opt, None, None, extra={"stop": args.reason})
    note = {"time": dt.datetime.now().isoformat(timespec="seconds"), "step": step, "reason": args.reason,
            "evaluation_repeated": added, **{k: v for k, v in git_state().items() if k in ("commit", "branch", "dirty")}}
    (run_dir / "stop_note.json").write_text(json.dumps(note, indent=1))
    print(f"{run_dir}: stopped at step {step} ({args.reason}); evaluation at {step} "
          f"{'repeated and appended' if added else 'already recorded'}")


if __name__ == "__main__":
    main()
