"""Score matched short/long traversal continuations and estimate paired CA1 gains."""

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from scripts.v35_internal_report import reconstruct, score
from scripts.v35_paper_capacity import digest, write_json


def matched_runs(folders):
    manifests = {}
    for run in folders:
        meta = json.loads((run / "run_meta.json").read_text())
        seed, = meta["config"]["seeds"]
        key = meta["condition"], seed
        if key in manifests:
            raise ValueError(f"Duplicate continuation for {key}")
        manifests[key] = (run, meta)

    first = next(iter(manifests.values()))[1]
    source = Path(first["source"])
    parent = json.loads((source / "run_meta.json").read_text())["config"]
    seeds = parent["seeds"]
    expected = {(condition, seed) for condition in ("short", "long") for seed in seeds}
    if manifests.keys() != expected:
        raise ValueError(f"Expected one short and one long continuation for each of {seeds}")

    shared_cfg = {k: v for k, v in first["config"].items() if k not in ("seeds", "train_hops")}
    schedules = {}
    hashes = {}
    for (condition, seed), (run, meta) in manifests.items():
        cfg = meta["config"]
        hops = schedules.setdefault(condition, cfg["train_hops"])
        if cfg != dict(shared_cfg, train_hops=hops, seeds=[seed]) or Path(meta["source"]) != source:
            raise ValueError(f"Configuration or source mismatch in {run}")
        names = [f"{arm}_{seed}.pt" for arm in ("hpc", "pure")]
        parents = {name: digest(source / name) for name in names}
        frozen = {name: digest(run / name) for name in names}
        if parents != meta["parents"] or frozen != json.loads((run / "frozen_hashes.json").read_text()):
            raise ValueError(f"Checkpoint checksum mismatch in {run}")
        hashes[str(run)] = dict(parent=parents, frozen=frozen)
    if schedules["short"] != parent["train_hops"] or max(schedules["long"]) <= max(schedules["short"]):
        raise ValueError("Expected the original short schedule and an extended long schedule")
    return manifests, dict(shared_cfg, seeds=seeds, schedules=schedules), hashes


def score_runs(manifests, cfg):
    rows, intervals = [], []
    low, high = cfg["copies"]
    first_run = next(iter(manifests.values()))[0]
    for load in cfg["test_loads"]:
        graph_file = f"graphs_{load}.npz"
        with np.load(first_run / graph_file) as data:
            graphs = dict(data)
        for run, _ in manifests.values():
            with np.load(run / graph_file) as data:
                if graphs.keys() != set(data.files) or any(
                    not np.array_equal(graphs[k], data[k]) for k in graphs
                ):
                    raise ValueError(f"Graphs, sites or queries differ in {run / graph_file}")
        sites = graphs["sites"]
        groups = [np.flatnonzero((sites == site).all(1)) for site in np.unique(sites, axis=0)]
        for hops in cfg["test_hops"]:
            target = reconstruct(graphs["triples"], graphs[f"start_{hops}"], graphs[f"edges_{hops}"])
            differences = {"short": [], "long": []}
            for (condition, seed), (run, _) in sorted(manifests.items()):
                row = dict(condition=condition, seed=seed, load=load, hops=hops, n=len(target))
                exact = {}
                for copies in (low, high):
                    with np.load(run / f"answers_R{copies}_L{load}_H{hops}.npz") as raw:
                        exact[copies], row[f"R{copies}"] = score(raw[f"hpc_{seed}"], target)
                        if copies == low:
                            for arm in ("pure", "no_read"):
                                _, row[arm] = score(raw[f"{arm}_{seed}"], target)
                change = exact[high].astype(int) - exact[low]
                row.update(rescued=int((change > 0).sum()), lost=int((change < 0).sum()),
                           gain=float(change.mean()))
                rows.append(row)
                differences[condition].append(change)
            rng = np.random.default_rng([cfg["test_seed"], load, hops])
            draws = np.hstack([rng.choice(group, (10000, len(group))) for group in groups])
            for condition, gains in differences.items():
                by_graph = np.mean(gains, axis=0)
                lo, hi = np.quantile(by_graph[draws].mean(1), [0.025, 0.975])
                intervals.append(dict(condition=condition, load=load, hops=hops,
                                      gain=float(by_graph.mean()), interval=[float(lo), float(hi)]))
    return dict(scores=rows, intervals=intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    manifests, cfg, hashes = matched_runs([run.resolve() for run in args.runs])
    report = score_runs(manifests, cfg)
    out = new_run_dir("v35_internal_curriculum_report")
    write_run_meta(out, cfg, cfg["test_seed"], extra={"checkpoints": hashes})
    write_json(out / "scores.json", report)
    print(out)


if __name__ == "__main__":
    main()
