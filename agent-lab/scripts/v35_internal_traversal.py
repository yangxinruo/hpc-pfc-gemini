"""Ceiling, supervised learning and matched frozen-weight evaluation of internal traversal."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_capacity import make_model
from hpcpfc_lab.tasks.v35_internal_traversal import (
    GraphMemory, TraversalPFC, ceiling, draw_graphs, objective, questions, targets,
)
from scripts.v35_paper_capacity import digest, write_json


def test_questions(cfg, graphs, load, hops):
    rng = np.random.default_rng([cfg["test_seed"], load, hops, 1])
    return questions(graphs, hops, cfg["edge_types"], rng)


def chunks(cfg, graphs):
    for i in range(0, len(graphs.sites), cfg["chunk"]):
        yield slice(i, i+cfg["chunk"])


def run_ceiling(cfg, folder):
    rows = []
    for load in cfg["test_loads"]:
        graphs = draw_graphs(cfg, load, "test")
        data = dict(triples=graphs.triples.numpy(), sites=graphs.sites)
        for hops in cfg["test_hops"]:
            start, edges = test_questions(cfg, graphs, load, hops)
            data[f"start_{hops}"], data[f"edges_{hops}"] = start.numpy(), edges.numpy()
        np.savez_compressed(folder / f"graphs_{load}.npz", **data)
        for copies in cfg["copies"]:
            model = make_model(cfg, copies)
            memories = [(sl, GraphMemory(model, graphs.select(sl), cfg)) for sl in chunks(cfg, graphs)]
            raw = {}
            for hops in cfg["test_hops"]:
                start, edges = test_questions(cfg, graphs, load, hops)
                ref = targets(graphs, start, edges)
                pred = torch.cat([ceiling(model, mem, start[sl], edges[sl]) for sl, mem in memories])
                rows.append(dict(load=load, copies=copies, hops=hops, n=len(ref),
                                 path=int((pred == ref).all(2).all(1).sum())))
                raw[f"path_{hops}"] = pred.numpy()
            np.savez_compressed(folder / f"ceiling_R{copies}_L{load}.npz", **raw)
        print("ceiling load", load, flush=True)
    write_json(folder / "ceiling.json", rows)


def train_seed(cfg, folder, seed):
    model = make_model(cfg, cfg["train_copies"])
    banks = {}
    for load in cfg["train_loads"]:
        graphs = draw_graphs(cfg, load, "train")
        table = torch.cat([GraphMemory(model, graphs.select(sl), cfg).table() for sl in chunks(cfg, graphs)])
        banks[load] = graphs, table
    for arm in ("hpc", "pure"):
        torch.manual_seed(seed)
        rng = np.random.default_rng([cfg["train_seed"], seed, 42])
        policy = TraversalPFC(cfg, model.cfg, pure=arm=="pure")
        optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["lr"])
        path = folder / f"{arm}_{seed}.pt"
        start_step = 0
        history = []
        if path.exists():
            ck = torch.load(path, weights_only=False)
            policy.load_state_dict(ck["weights"])
            optimizer.load_state_dict(ck["optimizer"])
            start_step, history = ck["step"], ck["history"]
            rng.bit_generator.state = ck["sampling"]
            torch.set_rng_state(ck["noise"])
        for update in range(start_step+1, cfg["updates"]+1):
            load = int(rng.choice(cfg["train_loads"]))
            hops = int(rng.choice(cfg["train_hops"][:min(len(cfg["train_hops"]), 1+update//300)]))
            idx = rng.integers(cfg["graphs_per_train_load"], size=cfg["batch"])
            graph_bank, table = banks[load]
            g = graph_bank.select(idx)
            start, edges = questions(g, hops, cfg["edge_types"], rng)
            ref = targets(g, start, edges)
            z = policy.query_state(g.triples, start, edges, cfg["train_sigma"])
            def reader(node, edge):
                return table[idx, node*cfg["edge_types"]+edge]
            output = policy.answer(z, reader if arm=="hpc" else None, hops+1, cfg["train_sigma"])
            loss = objective(output, ref)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            if update % cfg["save_every"] == 0 or update == cfg["updates"]:
                history.append([update, hops, float(loss.detach())])
                tmp = path.with_suffix(".tmp")
                torch.save(dict(step=update, weights=policy.state_dict(), optimizer=optimizer.state_dict(),
                                sampling=rng.bit_generator.state, noise=torch.get_rng_state(), history=history,
                                parameters=sum(p.numel() for p in policy.parameters()),
                                width=policy.cell.hidden_size), tmp)
                tmp.replace(path)
                print(arm, seed, history[-1], flush=True)


@torch.no_grad()
def evaluate(cfg, folder):
    base = make_model(cfg, cfg["train_copies"])
    policies, hashes = {}, {}
    for arm in ("hpc","pure"):
        for seed in cfg["seeds"]:
            path = folder / f"{arm}_{seed}.pt"
            hashes[path.name] = digest(path)
            ck = torch.load(path, weights_only=False)
            if ck["step"] != cfg["updates"]:
                raise ValueError("Training has not reached the specified budget")
            policy = TraversalPFC(cfg, base.cfg, pure=arm=="pure")
            policy.load_state_dict(ck["weights"])
            policies[arm, seed] = policy.eval().requires_grad_(False)
    budget = max(cfg["test_hops"]) + 1 + cfg["extra_ticks"]
    for load in cfg["test_loads"]:
        graphs = draw_graphs(cfg, load, "test")
        for copies in cfg["copies"]:
            model = make_model(cfg, copies)
            memories = [(sl, GraphMemory(model, graphs.select(sl), cfg)) for sl in chunks(cfg, graphs)]
            for hops in cfg["test_hops"]:
                start, edges = test_questions(cfg, graphs, load, hops)
                raw = {}
                arms = ["hpc", "pure", "no_read"] if copies == cfg["train_copies"] else ["hpc"]
                for arm in arms:
                    for seed in cfg["seeds"]:
                        policy = policies["pure" if arm=="pure" else "hpc", seed]
                        parts = []
                        for sl, mem in memories:
                            torch.manual_seed(cfg["test_seed"]+10000*load+1000*hops+seed+sl.start)
                            z = policy.query_state(graphs.triples[sl], start[sl], edges[sl], cfg["test_sigma"])
                            out = policy.answer(z, mem.read if arm=="hpc" else None, budget, cfg["test_sigma"])
                            parts.append(torch.stack([logit.argmax(2) for logit in out], dim=-1))
                        raw[f"{arm}_{seed}"] = torch.cat(parts).numpy().astype(np.int16)
                np.savez_compressed(folder / f"answers_R{copies}_L{load}_H{hops}.npz", **raw)
            print("evaluated load, copies", load, copies, flush=True)
    if any(digest(folder / name) != val for name, val in hashes.items()):
        raise RuntimeError("A checkpoint changed during evaluation")
    write_json(folder / "frozen_hashes.json", hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ceiling", "train", "evaluate"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/v35/internal_traversal.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.run is None:
        if args.mode != "ceiling":
            parser.error("Start with the ceiling")
        cfg = json.loads(args.config.read_text())
        folder = new_run_dir("v35_internal_traversal")
        write_run_meta(folder, cfg, cfg["train_seed"], extra=dict(torch_version=torch.__version__))
    else:
        folder = args.run.resolve()
        cfg = json.loads((folder / "run_meta.json").read_text())["config"]
    if args.mode == "train" and (args.seed not in cfg["seeds"] or not (folder/"ceiling.json").is_file()):
        parser.error("Training requires a configured seed and a completed ceiling")
    print(folder, flush=True)
    if args.detach:
        command = [sys.executable, "-m", "scripts.v35_internal_traversal", args.mode, "--run", str(folder)]
        if args.seed is not None:
            command += ["--seed", str(args.seed)]
        with (folder / f"{args.mode}_{args.seed or 'all'}.log").open("a") as log:
            subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    elif args.mode == "train":
        train_seed(cfg, folder, args.seed)
    elif args.mode == "ceiling":
        run_ceiling(cfg, folder)
    else:
        evaluate(cfg, folder)


if __name__ == "__main__":
    main()
