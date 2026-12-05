"""Paired confirmation on independent episodes, added cells, and a longer training budget."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_capacity import RecallPolicy, bank, make_model
from scripts.v35_paper_capacity import digest, episodes, train, write_json


def confirm(folder, source, cfg):
    seed = cfg["model_seeds"][0]
    for arm in ("hpc", "pure"):
        dest = folder / f"{arm}_{seed}.pt"
        if not dest.exists():
            shutil.copyfile(source / dest.name, dest)
    train(cfg, folder, [seed])
    for origin, subdir in (("original", source), ("extended", folder)):
        eval_seeds = cfg["model_seeds"] if origin == "original" else [seed]
        policies = []
        base = make_model(cfg, cfg["train_copies"])
        for s in eval_seeds:
            for arm in ("hpc", "pure"):
                path = subdir / f"{arm}_{s}.pt"
                ck = torch.load(path, weights_only=False)
                wanted = cfg["original_updates"] if origin == "original" else cfg["updates"]
                if wanted != ck["update"]:
                    raise ValueError("Unexpected checkpoint budget")
                policy = RecallPolicy(base, cfg, pure=arm == "pure")
                policy.load_state_dict(ck["weights"])
                policy.requires_grad_(False).eval()
                policies.append((arm, s, policy))
        for copies in (cfg["train_copies"], cfg["primary_copies"]):
            for offset in (cfg["confirm_gain_offsets"] if copies != cfg["train_copies"] else [0]):
                model = make_model(dict(cfg, extra_gain_offset=offset), copies)
                for length in cfg["test_lengths"]:
                    ep = episodes(cfg, folder, length)
                    events = bank(model, ep, cfg)
                    preds = {}
                    for arm, s, policy in policies:
                        if arm == "pure" and copies != cfg["train_copies"]:
                            continue
                        torch.manual_seed(cfg["test_seed"] + length * 1000 + s)
                        with torch.no_grad():
                            logits = policy(events.public, events.hpc if arm == "hpc" else None, cfg["train_noise"])
                        preds[f"{arm}_{s}"] = logits.argmax(2).T.numpy()
                    np.savez_compressed(folder / f"{origin}_G{offset}_R{copies}_L{length}.npz", **preds)
                print(origin, copies, offset, flush=True)
    final = {p.name: digest(p) for p in folder.glob("*.pt")}
    write_json(folder / "complete.json", dict(extended=final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.source.resolve()
    if args.run is None:
        old = json.loads((source / "run_meta.json").read_text())["config"]
        cfg = dict(old, original_updates=old["updates"], updates=4*old["updates"],
                   test_seed=old["test_seed"]+3921, test_per_length=256,
                   test_lengths=[2, 4, 8, 16, 24, 32], confirm_gain_offsets=[96, 192])
        folder = new_run_dir("v35_capacity_confirmation")
        write_run_meta(folder, cfg, cfg["model_seeds"][0], extra=dict(source=str(source),
                       original=json.loads((source / "frozen_hashes.json").read_text())))
    else:
        folder = args.run.resolve()
        meta = json.loads((folder / "run_meta.json").read_text())
        if source != Path(meta["source"]):
            raise ValueError("Source checkpoint folder changed")
        cfg = meta["config"]
    print(folder, flush=True)
    if args.detach:
        with (folder / "confirm.log").open("a") as log:
            subprocess.Popen([sys.executable, "-m", "scripts.v35_capacity_confirm", "--source", str(source),
                              "--run", str(folder)], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    else:
        meta = json.loads((folder / "run_meta.json").read_text())
        if any(digest(source / name) != recorded for name, recorded in meta["original"].items()):
            raise ValueError("Source checkpoint content changed")
        confirm(folder, source, cfg)


if __name__ == "__main__":
    main()
