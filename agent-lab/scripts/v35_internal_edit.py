"""Intervene on one graph binding after the query, holding the complete PFC state fixed."""

import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_capacity import make_model
from hpcpfc_lab.tasks.v35_internal_traversal import GraphMemory, TraversalPFC, draw_graphs
from scripts.v35_internal_report import reconstruct, score
from scripts.v35_internal_traversal import chunks, test_questions
from scripts.v35_paper_capacity import digest, write_json


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.run.resolve()
    cfg = json.loads((source/"run_meta.json").read_text())["config"]
    cfg = dict(cfg,test_seed=cfg["test_seed"]+30241)
    hashes = json.loads((source/"frozen_hashes.json").read_text())
    folder = new_run_dir("v35_internal_edge_edit")
    write_run_meta(folder,cfg,cfg["test_seed"],extra=dict(source=str(source),frozen=hashes))
    load,hops = cfg["primary_load"],cfg["primary_hops"]
    model = make_model(cfg,max(cfg["copies"]))
    graphs = draw_graphs(cfg,load,"test")
    start,edges = test_questions(cfg,graphs,load,hops)
    altered = graphs.triples.clone()
    old_dst,new_dst = [],[]
    rng = np.random.default_rng(cfg["test_seed"])
    for i, graph in enumerate(altered):
        outgoing = graph[:,0] == start[i]
        changed = outgoing & (graph[:,1] == edges[i,0])
        choices = np.setdiff1d(graph[:,0].numpy(), [int(start[i]), *graph[outgoing,2].tolist()])
        old_dst.append(int(graph[changed,2].item()))
        new_dst.append(int(rng.choice(choices)))
        graph[changed,2] = new_dst[-1]
    old_dst,new_dst = torch.tensor(old_dst),torch.tensor(new_dst)
    raw = dict(triples=graphs.triples.numpy(),edited=altered.numpy(),start=start.numpy(),edges=edges.numpy(),
               sites=graphs.sites)
    summary = []
    for seed in cfg["seeds"]:
        path = source/f"hpc_{seed}.pt"
        assert digest(path) == hashes[path.name]
        policy = TraversalPFC(cfg,model.cfg)
        policy.load_state_dict(torch.load(path,weights_only=False)["weights"])
        policy.eval().requires_grad_(False)
        trials = {arm:[] for arm in ("intact","sham","edit")}
        for sl in chunks(cfg,graphs):
            g = graphs.select(sl)
            memory = GraphMemory(model,g,cfg)
            key = memory.keys[memory.rows,start[sl]*cfg["edge_types"]+edges[sl,0]]
            torch.manual_seed(cfg["test_seed"]+seed+sl.start)
            z = policy.query_state(g.triples,start[sl],edges[sl],cfg["test_sigma"])
            noise = torch.get_rng_state()
            for arm in trials:
                modified = copy(memory)
                if arm != "intact":
                    value = (new_dst if arm=="edit" else old_dst)[sl]
                    modified.mem,_,_ = memory.mem.write(key,model.cortex.E[value])
                torch.set_rng_state(noise)
                logits = policy.answer(z,modified.read,max(cfg["test_hops"])+1+cfg["extra_ticks"],cfg["test_sigma"])
                trials[arm].append(torch.stack([part.argmax(2) for part in logits],dim=-1))
        ok = {}
        for arm,parts in trials.items():
            arr = torch.cat(parts).numpy()
            raw[f"{arm}_{seed}"] = arr
            reference = reconstruct(raw["edited" if arm=="edit" else "triples"],raw["start"],raw["edges"])
            ok[arm],_ = score(arr,reference)
        assert np.array_equal(raw[f"intact_{seed}"],raw[f"sham_{seed}"])
        def propagated(arm, expected):
            arr = raw[f"{arm}_{seed}"]
            return ((arr[:,:2,3] == 0).all(1) & (arr[:,0,2] == expected.numpy())
                    & (arr[:,1,0] == expected.numpy()))
        summary.append(dict(seed=seed,n=len(start),sham=int(ok["sham"].sum()),edited=int(ok["edit"].sum()),
                            both_strict=int((ok["sham"] & ok["edit"]).sum()),
                            both_propagated=int((propagated("sham",old_dst)&propagated("edit",new_dst)).sum())))
    np.savez_compressed(folder/"branches.npz",**raw)
    write_json(folder/"summary.json",summary)
    print(folder,summary)


if __name__ == "__main__":
    main()
