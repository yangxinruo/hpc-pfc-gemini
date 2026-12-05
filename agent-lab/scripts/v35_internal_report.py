"""Reconstruct all reference paths from archived triples and audit blank-phase predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from scripts.v35_paper_capacity import digest, write_json


def reconstruct(triples, starts, labels):
    out = []
    for graph, node, edges in zip(triples, starts, labels, strict=True):
        lookup = {(s, e): d for s, e, d in graph}
        assert len(lookup) == len(graph)
        trace = []
        for edge in edges:
            dest = lookup[node, edge]
            trace.append((node, edge, dest))
            node = dest
        out.append(trace)
    return np.asarray(out)


def score(raw, target):
    n, hops = target.shape[:2]
    eos = raw[:, :, 3] == 1
    first_stop = np.where(eos.any(1), eos.argmax(1), raw.shape[1])
    equals = raw[:, :hops, :3] == target
    route = equals.all((1, 2)) & (first_stop >= hops)
    strict = route & (first_stop == hops)
    fields = {}
    for i, name in enumerate(("source", "edge", "destination")):
        fields[name] = int((equals[:, :, i].all(1) & (first_stop >= hops)).sum())
    first_error = Counter()
    for i in range(n):
        for t in range(hops):
            if t >= first_stop[i]:
                first_error["early_stop"] += 1
                break
            if not equals[i, t].all():
                key = "+".join(k for k, v in zip(fields, equals[i,t]) if not v)
                first_error[key] += 1
                break
        else:
            if first_stop[i] != hops:
                first_error["late_stop"] += 1
    assert sum(first_error.values()) + int(strict.sum()) == n
    return strict, dict(n=n, strict=int(strict.sum()), path=int(route.sum()),
                        stop_on_time=int((first_stop == hops).sum()), early=int((first_stop<hops).sum()),
                        late=int((first_stop>hops).sum()), fields=fields, first_error=dict(first_error),
                        first_step=int((equals[:,0].all(1) & (first_stop>0)).sum()))


def audit(source, cfg):
    rows, pairs, intervals = [], [], []
    ceiling_rows = json.loads((source/"ceiling.json").read_text())
    seeds = cfg["seeds"]
    for load in cfg["test_loads"]:
        with np.load(source/f"graphs_{load}.npz") as g:
            sites, triples = g["sites"], g["triples"]
            for hops in cfg["test_hops"]:
                target = reconstruct(triples, g[f"start_{hops}"], g[f"edges_{hops}"])
                votes = {}
                for copies in cfg["copies"]:
                    with np.load(source/f"ceiling_R{copies}_L{load}.npz") as f:
                        pred = f[f"path_{hops}"]
                        nr = int((pred==target).all((1,2)).sum())
                        assert nr == next(r["path"] for r in ceiling_rows if
                                          (r["load"],r["hops"],r["copies"])==(load,hops,copies))
                    with np.load(source/f"answers_R{copies}_L{load}_H{hops}.npz") as f:
                        expected = ["hpc","pure","no_read"] if copies == cfg["train_copies"] else ["hpc"]
                        assert set(f.files) == {f"{arm}_{s}" for arm in expected for s in seeds}
                        for key in f.files:
                            arm, seed = key.rsplit("_", 1)
                            strict, result = score(f[key], target)
                            rows.append(dict(arm=arm, seed=int(seed), copies=copies, load=load, hops=hops, **result))
                            votes[copies,key] = strict
                differences = []
                for seed in seeds:
                    lo, hi = [votes[c, f"hpc_{seed}"] for c in (cfg["train_copies"],max(cfg["copies"]))]
                    pairs.append(dict(load=load,hops=hops,seed=seed,both=int((lo&hi).sum()),
                                      rescued=int((~lo&hi).sum()),lost=int((lo&~hi).sum()),
                                      neither=int((~lo&~hi).sum())))
                    differences.append(hi.astype(float)-lo)
                change = np.mean(differences, axis=0)
                groups = [np.where((sites==site).all(1))[0] for site in np.unique(sites,axis=0)]
                rng = np.random.default_rng([cfg["test_seed"],load,hops])
                draws = np.hstack([rng.choice(idx,(10000,len(idx))) for idx in groups])
                ci = np.quantile(change[draws].mean(1),[.025,.975])
                intervals.append(dict(load=load,hops=hops,change=change.mean(),interval=ci.tolist()))
    return dict(scores=rows,paired=pairs,intervals=intervals,ceiling=ceiling_rows)


def figure(folder, cfg, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["scores"]
    conditions = [("hpc", cfg["train_copies"], "PFC + training CA1"),
                  ("hpc", max(cfg["copies"]), "Same PFC + expanded CA1"),
                  ("pure", cfg["train_copies"], "Pure GRU")]
    fig, axes = plt.subplots(1,3,figsize=(12,3.5),layout="constrained", sharey=True)
    for ax, (arm, copies, title) in zip(axes, conditions):
        mat = []
        for load in cfg["test_loads"]:
            line = []
            for hops in cfg["test_hops"]:
                group = [r for r in rows if (r["load"],r["hops"],r["copies"],r["arm"])
                         == (load,hops,copies,arm)]
                line.append(100*sum(r["strict"] for r in group)/sum(r["n"] for r in group))
            mat.append(line)
        ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=100)
        for i, line in enumerate(mat):
            for j, x in enumerate(line):
                ax.text(j,i,f"{x:.0f}",ha="center",va="center",color="black" if x>65 else "white")
        ax.set(xticks=range(len(cfg["test_hops"])),xticklabels=cfg["test_hops"],
               yticks=range(len(cfg["test_loads"])),yticklabels=cfg["test_loads"],xlabel="Path length",title=title)
    axes[0].set_ylabel("Graph triples")
    fig.suptitle("Complete path and correct termination (%)")
    fig.savefig(folder/"internal_traversal.pdf")
    fig.savefig(folder/"internal_traversal.png",dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    source = args.run.resolve()
    cfg = json.loads((source/"run_meta.json").read_text())["config"]
    hashes = json.loads((source/"frozen_hashes.json").read_text())
    assert all(digest(source/k)==v for k,v in hashes.items())
    report = audit(source,cfg)
    folder = new_run_dir("v35_internal_traversal_report")
    write_run_meta(folder,cfg,cfg["test_seed"],extra=dict(source=str(source),hashes=hashes))
    write_json(folder/"scores.json",report)
    figure(folder,cfg,report)
    print(folder)


if __name__ == "__main__":
    main()
