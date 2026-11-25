"""v3.x direction 1, step 1: record trained PFCs on the fixed episode sets of configs/v3/analysis.json
(hpcpfc_lab.analysis.record). No training.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_record --config configs/v3/analysis.json
    .venv/bin/python -m scripts.v3_an_record --config configs/v3/analysis.json --only main_s0 alone128_s0
    .venv/bin/python -m scripts.v3_an_record --resume <record run dir>        # the networks / sets not recorded yet

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_record/ with run_meta.json, record.log, records/<label>__<set>.npz (+ .json
meta), summary.json and report.txt. Checks printed per network (expected values in brackets):
    accuracy     strict accuracy per (rule, L) on the record's episodes [main ~0.98-1.00; alone as its handoff]
    residual     std of z_t - GRU(x_t, z_{t-1}) with the network's own weights [the model's noise, 0.05]
    read         main, correct episodes of the six route rules: on the scored steps the pointer reads the target
                 [1.000]
    init         the untrained PFC equals the run's step-0 checkpoint [max |difference| 0] (not for v3-M4 runs, which
                 start from v3-M3's trained weights)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.analysis.record import (Record, gru_residual, load_analysis_config, load_network, record_path,
                                        record_set, run_path)
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.analysis.record import ALL_RULES as RULES


def initial_checkpoint(run: str) -> Path | None:
    """The step-0 checkpoint of a run (an annealing run: of the run it was annealed from)."""
    path = run_path(run)
    own = path / "checkpoints" / "step000000.pt"
    if own.exists():
        return own
    meta = json.loads((path / "run_meta.json").read_text())
    if meta.get("anneal_from"):
        parent = Path(meta["anneal_from"]).parent / "step000000.pt"
        if parent.exists():
            return parent
    return None


def init_check(net) -> float | None:
    """max |untrained PFC - step-0 checkpoint| over PFC's parameters (None without a step-0 checkpoint)."""
    path = initial_checkpoint(net.run)
    if path is None or net.space is not None:    # a v3-M4 run starts from v3-M3's trained weights, not from init
        return None
    ck = torch.load(path, weights_only=False)["params"]
    init = {n: p.detach() for n, p in net.untrained_pfc().named_parameters()}
    return max(float((init[n[len("pfc."):]] - v).abs().max()) for n, v in ck.items() if n.startswith("pfc."))


def accuracy_table(rec: Record) -> dict:
    """Strict accuracy per (rule, L)."""
    out = {}
    for r in np.unique(rec.ep["rule"]):
        for L in np.unique(rec.ep["L"]):
            m = (rec.ep["rule"] == r) & (rec.ep["L"] == L)
            if m.any():
                out[f"{RULES[r]} L{L}"] = float(rec.ep["correct"][m].mean())
    return out


def read_check(rec: Record) -> float | None:
    """Main: on the scored steps of correct episodes, the fraction where the pointer reads the target slot."""
    if rec.meta["kind"] != "main":
        return None
    m = rec.st["scored"] & rec.per_step("correct") & (rec.per_step("rule") < 6)     # the six route rules
    if not m.any():
        return None
    return float((rec.st["read_slot"][m] == rec.st["target_slot"][m]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v3/analysis.json")
    ap.add_argument("--resume", default=None, help="a record run directory: record what is missing there")
    ap.add_argument("--only", nargs="*", default=None, help="network labels (default: all)")
    ap.add_argument("--sets", nargs="*", default=None, help="set names (default: all)")
    ap.add_argument("--tag", default="v3_an_record")
    args = ap.parse_args()

    if args.resume:
        run_dir = Path(args.resume).expanduser().resolve()
        cfg_path = run_dir / "analysis_config.json"
    else:
        cfg_path = Path(args.config)
    cfg = load_analysis_config(cfg_path)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    labels = list(cfg["networks"]) if args.only is None else args.only
    sets = list(cfg["set_objs"]) if args.sets is None else args.sets
    if not args.resume:
        run_dir = new_run_dir(args.tag)
        raw = {k: v for k, v in cfg.items() if k != "set_objs"}
        (run_dir / "analysis_config.json").write_text(json.dumps(raw, indent=1))
        write_run_meta(run_dir, raw, seed=int(cfg["noise_seed"]), extra={"labels": labels, "sets": sets})
    rec_dir = run_dir / "records"
    rec_dir.mkdir(exist_ok=True)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    log_file = open(run_dir / "record.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    try:
        log(f"run directory: {run_dir}")
        for label in labels:
            todo = [s for s in sets if not record_path(rec_dir, label, s).exists()]
            if not todo:
                log(f"{label}: done already")
                continue
            net = load_network(cfg["networks"][label], label)
            init_diff = init_check(net)
            log(f"{label}: {net.run} (kind {net.kind}, seed {net.seed}, n_z {net.n_z}, step {net.step}); untrained "
                f"PFC vs step-0 checkpoint: max |diff| {init_diff}")
            for s in todo:
                t0 = time.perf_counter()
                rec = record_set(net, cfg["set_objs"][s], int(cfg["noise_seed"]), int(cfg["batch_max"]))
                path = rec.save(record_path(rec_dir, label, s))
                res = gru_residual(net.pfc, rec)
                acc = accuracy_table(rec)
                info = {"run": net.run, "kind": net.kind, "n_z": net.n_z, "seed": net.seed, "step": net.step,
                        "n_ep": rec.n_ep, "N": rec.N, "mb": path.stat().st_size / 2 ** 20,
                        "seconds": time.perf_counter() - t0, "residual_std": float(res.std()),
                        "read_check": read_check(rec), "init_diff": init_diff,
                        "acc_mean": float(rec.ep["correct"].mean()), "acc": acc}
                summary[f"{label}__{s}"] = info
                summary_path.write_text(json.dumps(summary, indent=1))
                log(f"  {s}: {rec.n_ep} episodes, {rec.N} steps, {info['mb']:.0f} MB, {info['seconds']:.0f} s; "
                    f"residual std {info['residual_std']:.4f} (noise sigma {rec.meta['noise_sigma']}); read check "
                    f"{info['read_check']}; strict accuracy {info['acc_mean']:.3f}")
                log("    " + ", ".join(f"{k} {v:.2f}" for k, v in acc.items()))
        lines = ["label__set: episodes, steps, MB, accuracy, residual std, read check, init diff"]
        for k, v in summary.items():
            lines.append(f"{k}: {v['n_ep']}, {v['N']}, {v['mb']:.0f}, {v['acc_mean']:.3f}, {v['residual_std']:.4f}, "
                         f"{v['read_check']}, {v['init_diff']}")
        total = sum(v["mb"] for v in summary.values())
        lines.append(f"total size {total:.0f} MB")
        (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
        log(lines[-1])
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
