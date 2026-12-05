"""Ceiling, supervised training and closed-loop verification of the Check K palindrome program."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route_write import NoWritePFC
from hpcpfc_lab.tasks.v35_counter import teacher_examples
from hpcpfc_lab.tasks.v35_palindrome import evaluate_batch, plan, teacher_data, word
from scripts.v35_counter_train import init_model, train


def evaluate(model, pfc, cfg, folder):
    all_rows, summary = [], []
    arms = [("teacher", None)] if pfc is None else [("native", pfc), ("no_write", NoWritePFC(pfc))]
    for width in cfg["pal_eval_widths"]:
        begin = model.cfg.n_items
        cap = max(len(plan(word(n, width), begin, cfg["gap"]).actions) for n in range(2 ** width)) + 32
        queries = [(o, n) for n in range(2 ** width) for o in cfg["eval_origins"] * cfg["trials_per_origin"]]
        for arm, policy in arms:
            rows, traces = [], {}
            for lo in range(0, len(queries), cfg["eval_batch"]):
                origins, numbers = zip(*queries[lo:lo+cfg["eval_batch"]])
                torch.manual_seed(cfg["eval_seed"] + 10000 * width + lo)
                batch, trace = evaluate_batch(model, policy, origins, numbers, width, cfg["gap"], cap)
                traces[f"batch_{lo}"] = trace
                rows.extend(dict(arm=arm, trial=lo+i, **r) for i,r in enumerate(batch))
            np.savez_compressed(folder / f"trace_{arm}_L{width}.npz", **traces)
            all_rows.extend(rows)
            groups = []
            for target in (False, True):
                group = [r for r in rows if r["palindrome"] == target]
                groups.append(dict(palindrome=target, n=len(group), answer=sum(r["answer_ok"] for r in group),
                                   strict=sum(r["strict"] for r in group), stopped=sum(r["halt"] is not None for r in group),
                                   writes=sum(r["writes"] for r in group)))
            summary.append(dict(width=width, arm=arm, groups=groups))
            print(width, arm, [(g["strict"], g["n"], g["answer"]) for g in groups], flush=True)
            (folder / "trials.json").write_text(json.dumps(all_rows))
            (folder / "summary.json").write_text(json.dumps(summary, indent=2))
            if arm == "teacher" and not all(r["strict"] for r in rows):
                raise AssertionError("palindrome ceiling failed")
            if arm == "no_write" and any(r["writes"] for r in rows):
                raise AssertionError("write blockade failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ceiling", "train", "joint_train", "evaluate"))
    parser.add_argument("--config", type=Path, default=Path("configs/v35/palindrome_study.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--run", type=Path, help="Resume a run directory")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--eval-sigma", type=float, help="Override GRU noise during evaluation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.checkpoint.resolve() if args.checkpoint else None
    if source is None and args.mode != "ceiling":
        parser.error("training and evaluation require a checkpoint")
    digest = None
    if source is not None:
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    if args.run is None:
        cfg = json.loads(args.config.read_text())
        if "origins" in cfg:
            cfg["eval_origins"] = cfg["origins"]
        if args.mode == "evaluate":
            source_meta = source.parent / "run_meta.json"
            if source_meta.exists():
                source_cfg = json.loads(source_meta.read_text())["config"]
                cfg["blank_strict"] = source_cfg.get("blank_strict", False)
        if args.eval_sigma is not None:
            cfg["eval_sigma"] = args.eval_sigma
        folder = new_run_dir(f"v35_palindrome_{args.mode}")
        write_run_meta(folder, cfg, cfg["model_seed"], extra=dict(mode=args.mode, checkpoint=str(source),
                       checkpoint_sha256=digest, torch_version=torch.__version__))
    else:
        folder = args.run
        meta = json.loads((folder / "run_meta.json").read_text())
        if meta["mode"] != args.mode or meta["checkpoint_sha256"] != digest:
            raise ValueError("incompatible source checkpoint or run mode")
        cfg = meta["config"]
    print(folder, flush=True)
    if args.detach:
        command = [sys.executable, "-m", "scripts.v35_palindrome_study", args.mode, "--run", str(folder)]
        if source is not None:
            command.extend(("--checkpoint", str(source)))
        with (folder / "run.log").open("a") as log:
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        return
    if args.mode == "ceiling":
        model = build_model(preset_config("v3.5", pfc_write=True, blank_strict=cfg["blank_strict"]), cfg["model_seed"])
        pfc = None
    else:
        model, pfc = init_model(cfg, source)
        if args.mode in ("train", "joint_train"):
            examples = teacher_data(model, cfg)
            if args.mode == "joint_train":
                examples.extend(teacher_examples(model, cfg))
            train(folder, model, pfc, cfg, args.run is not None, examples=examples)
        pfc.eval()
        pfc.cfg = replace(pfc.cfg, noise_sigma=cfg.get("eval_sigma", cfg["train_sigma"]))
    evaluate(model, pfc, cfg, folder)
    (folder / "complete.json").write_text(json.dumps({"mode": args.mode, "complete": True}))


if __name__ == "__main__":
    main()
