"""Pretrain exit 1's P_r on displacement, then check it without PFC (user 2026-11-07, after the M3 diagnosis).

P_r (d_r x N_h) is trained with an MLP to name the displacement between two torus positions from r = P_r h at both
(model.exit1_decode's learned_P probe on pairs in the training region, as the M3 exit-1 check). M3 training then
loads it and keeps it frozen (configs/v11/m3_train_pr.json, tasks.m3_train: config block "exit1").

Checks, no PFC:
    probe         the probe's own accuracy in the training and the test region
    fixed         a fresh MLP on the frozen r (tasks.m3_diag.exit1_check: B1's displacement, B3 / B4 asked directly and
                  via displacements), as PFC will face it
    learnability  linear and MLP probes from the code at me / X / Y to the answer, from as many room episodes as the
                  M3 diagnosis used (tasks.m3_diag.learnability): the source checkpoint's r, the pretrained r, MEC phases

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_exit1_pretrain --config configs/v11/exit1_pretrain.json
    .venv/bin/python -m scripts.v11_exit1_pretrain --config configs/v11/exit1_pretrain.json --steps 200 \
        --fixed-steps 100 --probe-steps 100 --per-condition 8 --tag v11_exit1_pretrain_smoke   # smoke run

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>/ with exit1.pt ({"weight": (d_r, N_h), acting on h itself, ...}), run_meta.json,
log.txt, report.txt and results.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import model_config_from_dict
from hpcpfc_lab.model.exit1_decode import DecodeParams, h_features, mec_phase_features, train_and_test
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m3_diag import DiagParams, exit1_check, learnability
from hpcpfc_lab.tasks.room import RoomParams
from hpcpfc_lab.tasks.seq import make_rng

LEARN_KEY = 46


def rms(x: np.ndarray) -> float:
    return float(np.sqrt((x ** 2).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override decode.steps (the pretraining)")
    ap.add_argument("--fixed-steps", type=int, default=None, help="override diag.decode.steps (the fixed check)")
    ap.add_argument("--probe-steps", type=int, default=None, help="override diag.probe_steps (learnability)")
    ap.add_argument("--per-condition", type=int, default=None, help="override diag.per_condition (learnability)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v11_exit1_pretrain")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    for block, key, v in (("decode", "steps", args.steps), ("diag", "probe_steps", args.probe_steps),
                          ("diag", "per_condition", args.per_condition)):
        if v is not None:
            raw[block][key] = v
    if args.fixed_steps is not None:
        raw["diag"]["decode"]["steps"] = args.fixed_steps
    seed = int(raw["seed"])
    cfg = model_config_from_dict(raw["model"], "exit1_pretrain")
    prm = DecodeParams.from_dict(raw["decode"])
    dp = DiagParams.from_dict(raw["diag"])
    rp = RoomParams.from_dict(raw["rooms"])
    if prm.d_r != (cfg.d_r,):
        raise ValueError(f"decode.d_r {prm.d_r} must be the model's d_r ({cfg.d_r},)")

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, seed, extra={"config_path": args.config, "threads": args.threads})
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
        (run_dir / "log.txt").write_text("\n".join(lines) + "\n")

    log(f"run directory: {run_dir}")
    model = build_model(cfg, int(raw["model_seed"]))
    side = model.mec.grid.side
    h = h_features(model)
    rms_h = rms(h)

    t0 = time.perf_counter()
    res, probe = train_and_test(h / rms_h, "learned_P", cfg.d_r, "displacement", prm, side, seed, return_probe=True)
    W = probe.P.detach().to(torch.float64) / rms_h                      # acts on h itself
    with torch.no_grad():
        r_new = (torch.as_tensor(h) @ W.T).numpy()
        gap = float(np.abs(r_new - probe.readout(torch.arange(len(h))).double().numpy()).max())
    src = torch.load(runs_root() / raw["source_checkpoint"], weights_only=False)
    W_src = src["params"]["hpc.exit1.weight"].detach().to(torch.float64)
    r_src = (torch.as_tensor(h) @ W_src.T).numpy()
    log(f"probe ({time.perf_counter() - t0:.0f} s): displacement train {res['acc_train']:.3f} test {res['acc_test']:.3f}; "
        f"RMS of r over positions: pretrained {rms(r_new):.4f}, source {rms(r_src):.4f}; readout check {gap:.1e}")
    torch.save({"weight": W, "d_r": cfg.d_r, "n_h": cfg.n_h, "model_seed": int(raw["model_seed"]), "rms_h": rms_h,
                "rms_r": rms(r_new), "source_rms_r": rms(r_src), "probe": {k: v for k, v in res.items()
                                                                           if k != "loss_curve"},
                "config": raw}, run_dir / "exit1.pt")
    results = {"probe": res, "rms_r": rms(r_new), "source_rms_r": rms(r_src), "readout_gap": gap}

    t0 = time.perf_counter()
    with torch.no_grad():
        model.exit1.weight.copy_(W)
    log("fixed: a fresh MLP on the frozen pretrained r")
    results["fixed"] = exit1_check(model, dp, seed, log)
    log(f"  ({time.perf_counter() - t0:.0f} s)")

    t0 = time.perf_counter()
    phase = mec_phase_features(model.mec.grid)
    tables = {"source_r": r_src / rms(r_src), "pretrained_r": r_new / rms(r_new), "mec_phase": phase / rms(phase)}
    learn = learnability(tables, ("B1", "B3", "B4"), dp, rp, cfg.n_items, side, make_rng(seed, LEARN_KEY), seed)
    results["learnability"] = learn
    log(f"learnability ({time.perf_counter() - t0:.0f} s): held-out accuracy of probes from the code at me / X / Y")
    for rule, r in learn.items():
        log(f"  {rule} ({r['n_episodes']} episodes, chance {r['chance']:.3f}): " + "  ".join(
            f"{name} lin {r[f'{name}_linear']['acc_test']:.3f} mlp {r[f'{name}_mlp']['acc_test']:.3f}"
            for name in tables))
    (run_dir / "results.json").write_text(json.dumps(results, default=jsonable))
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    log("done")


if __name__ == "__main__":
    main()
