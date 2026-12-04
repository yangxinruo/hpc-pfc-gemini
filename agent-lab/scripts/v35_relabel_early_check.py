"""No-training check of relabel_early_jump on the continuation start (Gemini P2 seed 0 final.pt).

On the same training batches (the continuation configs' own stream) and the same PFC noise:
  1. the ctl config through the new code gives exactly the losses of the code before the option (--old-commit),
  2. the early config differs from ctl only by labels on accepted early-jump steps (counted), and
  3. exit 1 as the training script sets it up (setup_exit1 from $HPC_PFC_RUNS) equals the frozen exit 1 in final.pt.
One optimizer step of lr 0 per batch, so the weights never change.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import hpcpfc_lab
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, repo_root, write_run_meta
from hpcpfc_lab.tasks import route_dual_train as dual
from hpcpfc_lab.tasks import route_rollout as rr
from hpcpfc_lab.tasks.route_train import setup_exit1
from hpcpfc_lab.tasks.seq import make_rng

DEFAULT_INIT = Path.home() / ("Dev/projects/hpc_pfc_gemini/scratch/hoffman2_staging/20261202-132206_v35-dual-9t-probe/"
                              "outputs/lab/20261202-132951_v35_dual_p2_wgt_pend_s0")


def old_module(commit):
    src = subprocess.run(["git", "show", f"{commit}:agent-lab/hpcpfc_lab/tasks/route_dual_train.py"],
                         cwd=repo_root(), check=True, capture_output=True, text=True).stdout
    path = Path(tempfile.mkdtemp()) / "route_dual_train_old.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("route_dual_train_old", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build(cfg_path, init):
    raw = json.loads(Path(cfg_path).read_text())
    c = dual.load_dual_train_config(raw)
    model = build_model(c.model, 0)
    pfc = dual.make_dual_pfc(model, c.route, 0)
    info = dual.init_from_checkpoint(init / "checkpoints/final.pt", model, pfc)
    exit1 = setup_exit1(model, c.exit1, 0, load=True)
    return raw, c, model, pfc, info, exit1


def one_step(mod, model, pfc, c, mb, seed):
    torch.manual_seed(seed)
    opt = torch.optim.SGD(dual.trained_params(model, pfc), lr=0.0)
    return mod.dual_train_step(model, pfc, opt, mb, c.train, c.controller)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init-run", type=Path, default=DEFAULT_INIT)
    ap.add_argument("--ctl", default="configs/v35/claude_replay_cont_ctl.json")
    ap.add_argument("--early", default="configs/v35/claude_replay_cont_early.json")
    ap.add_argument("--old-commit", default="2c2f561")
    ap.add_argument("--batches", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(2)
    out = new_run_dir("v35_relabel_early_check")
    write_run_meta(out, {k: str(v) for k, v in vars(args).items()}, 0,
                   extra={"sys_executable": sys.executable, "hpcpfc_lab_file": hpcpfc_lab.__file__})
    raw, c, model, pfc, info, exit1 = build(args.ctl, args.init_run)
    _, ce, _, _, _, _ = build(args.early, args.init_run)
    ck = torch.load(args.init_run / "checkpoints/final.pt", weights_only=False)["params"]
    w_ck = ck.get("hpc.exit1.weight")
    exit1_same = None if w_ck is None else float((model.exit1.weight.detach() - w_ck).abs().max())
    print(f"init {info['path']} step {info['step']}, copied {len(info['copied'])}, widened {info['widened']}; "
          f"exit1 {exit1}; max |exit1 - final.pt exit1| = {exit1_same}", flush=True)
    old = old_module(args.old_commit)
    rng = make_rng(0, 7, 7, 1)
    rows = []
    for b in range(args.batches):
        mb = dual.draw_batch(model, c, rng)
        r_old = one_step(old, model, pfc, c, mb, 100 + b)
        r_ctl = one_step(dual, model, pfc, c, mb, 100 + b)
        r_fix = one_step(dual, model, pfc, ce, mb, 100 + b)
        torch.manual_seed(100 + b)
        with torch.no_grad():
            ro = rr.rollout(model, pfc, mb, labels=True, cp=c.controller)
        lab0 = (ro.lab_cmd.copy(), ro.lab_cue.copy(), ro.lab_cue_used.copy())
        done = dual.relabel_early_jumps(ro)
        changed = (ro.lab_cmd != lab0[0]) | (ro.lab_cue != lab0[1]) | (ro.lab_cue_used != lab0[2])
        keys = ("total", "answer", "cmd", "cue", "episode_acc", "cmd_agree")
        same_old = all(r_old[k] == r_ctl[k] for k in keys)
        row = dict(batch=b, same_as_old_code=same_old, relabelled_steps=int(done.sum()),
                   changed_only_on_early=bool((changed <= done).all()),
                   early_were_walk_labels=int((lab0[0][done] < 4).sum()),
                   **{f"ctl_{k}": r_ctl[k] for k in keys}, **{f"early_{k}": r_fix[k] for k in keys})
        rows.append(row)
        print(json.dumps(row), flush=True)
        if not same_old:
            raise RuntimeError("ctl differs from the code before the option")
    (out / "check.json").write_text(json.dumps({"exit1": exit1, "exit1_max_abs_diff": exit1_same,
                                                "init": {k: info[k] for k in ("path", "step", "widened")},
                                                "rows": rows}, indent=1))
    print(out)


if __name__ == "__main__":
    main()
