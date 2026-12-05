"""A held-out graph walk driven by a frozen recall policy's own branch choices.

Each of D layers has four nodes. Study presents 4D shuffled (context, branch)
pairs. The random public layout assigns contexts to nodes independently of labels.
After the start cue a predicted branch selects a node in the next layer. Only
the selected context/readout ever enters the GRU. Graph dimensions and the
mapping from four ports to the next layer are supplied by the environment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_capacity import RecallPolicy, bank, make_model
from scripts.v35_paper_capacity import digest, episodes, write_json


@torch.no_grad()
def walk(policy, events, branches, sigma):
    n_study = len(events.public) // 2
    if n_study % branches:
        raise ValueError("Each layer must have one node per branch")
    # Query cache is static because all visits share a fixed site, cue and
    # immutable study memory. Indexing it uses only the policy's own output.
    x = policy.inputs(events.public, None if policy.pure else events.hpc)
    batch = x.size(1)
    z = x.new_zeros(batch, policy.cell.hidden_size)
    for study in x[:n_study]:
        z = policy.advance(study, z, sigma)
    node = torch.zeros(batch, dtype=torch.long)
    selected, reported = [], []
    for layer in range(n_study // branches):
        selected.append(node.clone())
        z = policy.advance(x[n_study + node, torch.arange(batch)], z, sigma)
        branch = policy.report(z).argmax(1)
        reported.append(branch)
        node = (layer + 1) * branches + branch
    return torch.stack(selected, 1).numpy(), torch.stack(reported, 1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.source.resolve()
    base = json.loads((source / "run_meta.json").read_text())["config"]
    cfg = dict(base, test_lengths=[4, 8, 16, 24, 32], test_seed=base["test_seed"] + 7591,
               test_per_length=256)
    folder = new_run_dir("v35_capacity_walk")
    hashes = json.loads((source / "frozen_hashes.json").read_text())
    write_run_meta(folder, cfg, cfg["test_seed"], extra=dict(source=str(source), frozen=hashes))
    model = make_model(cfg, cfg["train_copies"])
    policies = []
    for seed in cfg["model_seeds"]:
        for arm in ("hpc", "pure"):
            path = source / f"{arm}_{seed}.pt"
            if digest(path) != hashes[path.name]:
                raise ValueError("Source weights changed")
            policy = RecallPolicy(model, cfg, pure=arm == "pure")
            policy.load_state_dict(torch.load(path, weights_only=False)["weights"])
            policies.append((arm, seed, policy.eval().requires_grad_(False)))
    print(folder, flush=True)
    rows = []
    for copies in (cfg["train_copies"], cfg["primary_copies"]):
        model = make_model(cfg, copies)
        for length in cfg["test_lengths"]:
            ep = episodes(cfg, folder, length)
            events = bank(model, ep, cfg)
            # Independent reference follows the graph's true labels from node 0.
            target = []
            for contexts, values, order in zip(ep.contexts, ep.values, ep.order):
                lookup = dict(zip(contexts, values))
                choice = 0
                answers = []
                for layer in order.reshape(-1, cfg["n_symbols"]):
                    choice = lookup[contexts[layer[choice]]]
                    answers.append(choice)
                target.append(answers)
            raw = {}
            for arm, seed, policy in policies:
                if arm == "pure" and copies != cfg["train_copies"]:
                    continue
                torch.manual_seed(cfg["test_seed"] + length * 1000 + seed)
                selected, pred = walk(policy, events, cfg["n_symbols"], cfg["train_noise"])
                raw[f"{arm}_{seed}_nodes"] = selected
                raw[f"{arm}_{seed}_reports"] = pred
                rows.append(dict(arm=arm, seed=seed, copies=copies, length=length,
                                 hops=pred.shape[1], n=len(pred), strict=int((pred == target).all(1).sum())))
            np.savez_compressed(folder / f"walk_R{copies}_L{length}.npz", **raw)
        print("completed walk", copies, flush=True)
    write_json(folder / "summary.json", rows)


if __name__ == "__main__":
    main()
