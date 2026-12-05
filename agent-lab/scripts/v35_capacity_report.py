"""Audit saved predictions against public study pairs and make the capacity figure."""

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from scripts.v35_paper_capacity import digest, write_json


def reference(folder, length):
    with np.load(folder / f"episodes_L{length}.npz") as ep:
        targets = []
        for ids, values, order in zip(ep["contexts"], ep["values"], ep["order"]):
            assert len(set(ids)) == length and sorted(order) == list(range(length))
            known = dict(zip(ids, values, strict=True))
            targets.append([known[k] for k in ids[order]])
        return np.asarray(targets), ep["sites"]


def score(pred, target):
    if pred.shape != target.shape:
        raise ValueError("Predictions and independent reference have different shapes")
    ok = pred == target
    full = ok.all(axis=1)
    failures = (~ok[~full]).argmax(1) + 1 if (~full).any() else []
    return dict(n=len(pred), strict=int(full.sum()), symbols=int(ok.sum()), total=ok.size,
                first_wrong=np.bincount(failures, minlength=pred.shape[1]+1).tolist()[1:])


def paired(low, high):
    a, b = low.all(1), high.all(1)
    return {"rescued": int((~a & b).sum()), "lost": int((a & ~b).sum()),
            "both": int((a & b).sum()), "neither": int((~a & ~b).sum())}


def primary(folder, cfg):
    rows, comparisons, intervals = [], [], []
    for length in cfg["test_lengths"]:
        target, sites = reference(folder, length)
        predictions = {}
        for copies in cfg["copies"]:
            with np.load(folder / f"answers_R{copies}_L{length}.npz") as f:
                for key in f.files:
                    arm, seed, noise = key.split("_")
                    rows.append(dict(arm=arm, seed=int(seed), sigma=float(noise), copies=copies,
                                     length=length, **score(f[key], target)))
                    if arm == "hpc":
                        predictions[copies, int(seed), float(noise)] = f[key] == target
            with np.load(folder / f"ceiling_R{copies}_L{length}.npz") as f:
                rows.append(dict(arm="decoder", copies=copies, length=length,
                                 mean_keys=float(f["keys"].mean()), **score(f["pred"], target)))
        for sigma in cfg["test_noise"]:
            differences = []
            for seed in cfg["model_seeds"]:
                low, high = [predictions[r, seed, sigma] for r in (cfg["train_copies"], cfg["primary_copies"])]
                comparisons.append(dict(length=length, seed=seed, sigma=sigma, **paired(low, high)))
                differences.append(high.all(1).astype(float) - low.all(1))
            # Resample episodes within sites; keep all capacities and training seeds together.
            change = np.mean(differences, axis=0)
            rng = np.random.default_rng([cfg["test_seed"], length])
            groups = [np.where((sites == site).all(1))[0] for site in np.unique(sites, axis=0)]
            samples = np.hstack([rng.choice(idx, (10000, len(idx))) for idx in groups])
            bounds = np.quantile(change[samples].mean(1), [0.025, 0.975])
            intervals.append(dict(length=length, sigma=sigma, difference=change.mean(), interval=bounds.tolist()))
    return rows, comparisons, intervals


def confirmation(folder):
    rows = []
    for path in sorted(folder.glob("*_G*_R*_L*.npz")):
        budget, gain, copies, length = path.stem.split("_")
        length = int(length[1:])
        target, _ = reference(folder, length)
        with np.load(path) as f:
            for key in f.files:
                arm, seed = key.split("_")
                rows.append(dict(arm=arm, seed=int(seed), gain_offset=int(gain[1:]), copies=int(copies[1:]),
                                 length=length, budget=budget, **score(f[key], target)))
    return rows


def audit_walk(folder, cfg):
    archived = json.loads((folder / "summary.json").read_text())
    pairs = []
    for length in sorted({r["length"] for r in archived}):
        table, _ = reference(folder, length)
        ref = np.zeros((len(table), length // cfg["n_symbols"]), dtype=int)
        node = np.zeros(len(table), dtype=int)
        for t in range(ref.shape[1]):
            ref[:, t] = table[np.arange(len(table)), node]
            node = (t+1)*cfg["n_symbols"] + ref[:, t]
        votes = {}
        for row in (r for r in archived if r["length"] == length):
            key = f"{row['arm']}_{row['seed']}"
            with np.load(folder / f"walk_R{row['copies']}_L{length}.npz") as f:
                selected, pred = f[key+"_nodes"], f[key+"_reports"]
                assert (selected[:, 0] == 0).all()
                np.testing.assert_array_equal(selected[:, 1:], pred[:, :-1] +
                                              np.arange(1, ref.shape[1])*cfg["n_symbols"])
                assert score(pred, ref)["strict"] == row["strict"]
                votes[row["copies"], key] = pred == ref
        for seed in cfg["model_seeds"]:
            lo, hi = [votes[r, f"hpc_{seed}"] for r in (cfg["train_copies"], cfg["primary_copies"])]
            pairs.append(dict(length=length, seed=seed, **paired(lo, hi)))
    return archived, pairs


def plot(folder, rows, walk_rows, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lengths, copies = cfg["test_lengths"], cfg["copies"]
    sigma = cfg["train_noise"]
    def rate(data, **where):
        group = [r for r in data if all(r.get(k) == v for k,v in where.items())]
        return 100 * sum(r["strict"] for r in group) / sum(r["n"] for r in group)
    matrix = np.array([[rate(rows, arm="hpc", length=l, copies=c, sigma=sigma) for l in lengths] for c in copies])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.3, 4.4), gridspec_kw={"width_ratios":[1.25, 1]},
                               layout="constrained")
    a.imshow(matrix, aspect="auto", vmin=0, vmax=100, cmap="viridis")
    a.set(xticks=range(len(lengths)), xticklabels=lengths, yticks=range(len(copies)),
          yticklabels=[f"{n} (train)" if n == cfg["train_copies"] else str(n) for n in copies],
          xlabel="Number of context–symbol pairs", ylabel="CA1 copies per CA3 cell",
          title="A   All cued recalls correct (%)")
    for i, line in enumerate(matrix):
        for j, x in enumerate(line):
            a.text(j, i, f"{x:.0f}", ha="center", va="center", color="black" if x>=65 else "white", fontsize=9)
    a.axvline(lengths.index(max(cfg["train_lengths"]))+.5, color="white", lw=1.4, linestyle="--")
    loads = sorted({r["length"] for r in walk_rows})
    for arm, cap, label, color in [("hpc", cfg["primary_copies"], "Frozen PFC + expanded CA1", "#14665f"),
                                   ("hpc", cfg["train_copies"], "Same PFC + training CA1", "#986222"),
                                   ("pure", cfg["train_copies"], "Pure GRU", "#586481")]:
        b.plot(loads, [rate(walk_rows, arm=arm, length=l, copies=cap) for l in loads], marker="o",
               label=label, color=color, lw=2)
    b.set(ylim=(-4,104), xticks=loads, xlabel="Number of nodes stored", ylabel="Entire walk correct (%)",
          title="B   Model selects each next branch")
    b.grid(axis="y", alpha=.2)
    b.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=8,
             loc="upper right", bbox_to_anchor=(1, .89))
    fig.savefig(folder / "capacity.pdf")
    fig.savefig(folder / "capacity.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "confirmation", "walk"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    src, confirm, walk = (p.resolve() for p in (args.source, args.confirmation, args.walk))
    cfg = json.loads((src / "run_meta.json").read_text())["config"]
    hashes = json.loads((src / "frozen_hashes.json").read_text())
    assert all(digest(src / k) == v for k, v in hashes.items())
    for other in (confirm, walk):
        meta = json.loads((other / "run_meta.json").read_text())
        assert Path(meta["source"]) == src and hashes == meta.get("frozen", meta.get("original"))
    assert (confirm / "complete.json").is_file()
    folder = new_run_dir("v35_capacity_report")
    write_run_meta(folder, cfg, cfg["test_seed"], extra=dict(source=str(src), confirmation=str(confirm),
                                                            walk=str(walk), hashes=hashes))
    rows, pairs, intervals = primary(src, cfg)
    replicated = confirmation(confirm)
    walks, walk_pairs = audit_walk(walk, cfg)
    write_json(folder / "scores.json", dict(primary=rows, paired=pairs, intervals=intervals,
                                            confirmation=replicated, walk=walks, walk_paired=walk_pairs))
    plot(folder, rows, walks, cfg)
    print(folder)


if __name__ == "__main__":
    main()
