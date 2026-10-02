"""Turn the variable dumps of Vector-HaSH notebook runs into baseline tables.

Reads run directories written by run_external_notebook.py (configs in
configs/vhash_baseline/), groups them by tag, averages over seeds and writes
summary.md / summary.json / run_meta.json to
$HPC_PFC_RUNS/lab/<YYYYMMDD-HHMMSS>_vhash_baseline_summary/.

Only needs numpy. Example, from agent-lab/:

    ~/Dev/external/vector_hash/.venv/bin/python scripts/external/summarize_vhash_baseline.py \
        ~/Dev/runs/hpc_pfc/lab/*_vhash_fig*
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Rows shown in the tables (all values are kept in summary.json).
FIG2_NPATTS_ROWS = [1, 101, 501, 1001, 2001, 3501]
FIG2_NOISE_ROWS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
FIG3_FLIP_ROWS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
HOPFIELD_NPATTS_ROWS = [1, 51, 91, 101, 151, 201, 401, 791]
OVERLAP_OK = 0.99  # overlap counted as "recalled" in the Hopfield capacity estimate
P_ERR_TOL = 1e-6  # place-state error above floating-point noise


def load_runs(run_dirs):
    """Return {tag: [run, ...]} with run = {"dir", "seed", "meta", "dumps"}."""
    by_tag = defaultdict(list)
    for run_dir in run_dirs:
        meta = json.loads((run_dir / "run_meta.json").read_text())
        if meta["status"] != "ok":
            print(f"skipping {run_dir.name}: status={meta['status']}", file=sys.stderr)
            continue
        dumps = {p.stem: dict(np.load(p)) for p in sorted((run_dir / "dumps").glob("*.npz"))}
        by_tag[meta["config"]["tag"]].append({"dir": str(run_dir), "seed": meta["seed"], "meta": meta, "dumps": dumps})
    return {tag: sorted(runs, key=lambda r: r["seed"]) for tag, runs in by_tag.items()}


def rows_at(values, wanted):
    """Indices of `wanted` in `values` (nearest match)."""
    values = np.asarray(values, dtype=float)
    return [int(np.argmin(np.abs(values - w))) for w in wanted]


def mean_std(stack):
    """Mean and std over the first axis (seeds); std is NaN for a single seed."""
    stack = np.asarray(stack, dtype=float)
    std = stack.std(axis=0) if stack.shape[0] > 1 else np.full(stack.shape[1:], np.nan)
    return stack.mean(axis=0), std


def fmt(m, s=None, digits=3):
    if s is None or np.isnan(s):
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def first_crossing_below(x, y, level):
    """First x at which y drops below level (None if never)."""
    below = np.nonzero(np.asarray(y) < level)[0]
    return float(x[below[0]]) if len(below) else None


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def seeds_note(runs):
    return f"seeds {[r['seed'] for r in runs]} (mean ± std over seeds)" if len(runs) > 1 else f"seed {runs[0]['seed']}"


def summarize_fig2(runs, generalization):
    out, data = [], {}
    d0 = runs[0]["dumps"]["cell03"]
    Np_lst, Npatts_lst = d0["Np_lst"], d0["Npatts_lst"]
    num_correct = np.stack([r["dumps"]["cell03"]["num_correct"][:, :, 0] for r in runs])  # (seeds, Np, Npatts)
    err = np.stack([r["dumps"]["cell03"]["err_gcpc"][:, :, 0] for r in runs])
    data.update(Np_lst=Np_lst.tolist(), Npatts_lst=Npatts_lst.tolist(), num_correct=num_correct.tolist(), err_gcpc=err.tolist())
    idx = rows_at(Npatts_lst, FIG2_NPATTS_ROWS)

    if not generalization:
        cap = np.stack([r["dumps"]["cell04"]["capacity"][:, 0] for r in runs])  # (seeds, Np)
        data["capacity"] = cap.tolist()
        out += [f"Scaffold capacity (notebook definition): the Npatts just before the first Npatts whose error, "
                f"averaged over all trained patterns, exceeds {float(runs[0]['dumps']['cell04']['errthresh'])}; "
                f"step 100, Npos = {int(d0['Npos'])} if never exceeded. A few wrong patterns can stay below this average.", ""]
        out += md_table(["Np", "capacity per seed"], [[int(n), cap[:, i].astype(int).tolist()] for i, n in enumerate(Np_lst)])
        out += ["", "Fraction of trained patterns that are exact fixed points (num_correct / Npatts):", ""]
        frac = num_correct / Npatts_lst[None, None, :]
        m, s = mean_std(frac)
        out += md_table(["Npatts"] + [f"Np={int(n)}" for n in Np_lst],
                        [[int(Npatts_lst[j])] + [fmt(m[i, j], s[i, j]) for i in range(len(Np_lst))] for j in idx])
    else:
        out += [f"Generalization: train on the first k positions, count fixed points among all {int(d0['Npos'])} positions.", ""]
        m, s = mean_std(num_correct)
        out += md_table(["k trained"] + [f"Np={int(n)}" for n in Np_lst],
                        [[int(Npatts_lst[j])] + [fmt(m[i, j], s[i, j], 0) for i in range(len(Np_lst))] for j in idx])
        full = {}
        for i, n in enumerate(Np_lst):
            ks = []
            for sd in range(num_correct.shape[0]):
                hit = np.nonzero(num_correct[sd, i] >= int(d0["Npos"]))[0]
                ks.append(int(Npatts_lst[hit[0]]) if len(hit) else None)
            full[int(n)] = ks
        data["k_all_fixed_points"] = full
        out += ["", f"Smallest k (step 100) at which all positions are fixed points, per seed: {full}"]

    # Basin of the scaffold (cell 6): noise added to the hippocampal state, one scaffold iteration.
    b0 = runs[0]["dumps"]["cell06"]
    noise_vals = b0["noise_vals"]
    p_correct = np.stack([r["dumps"]["cell06"]["correct_per_pat"].mean(axis=1) for r in runs])  # (seeds, noise)
    data.update(noise_vals=noise_vals.tolist(), basin_p_correct=p_correct.tolist())
    half = [first_crossing_below(noise_vals, pc, 0.5) for pc in p_correct]
    data["basin_noise_at_p_below_0.5"] = half
    m, s = mean_std(p_correct)
    out += ["", f"Scaffold basin (Np={int(b0['Np'])}, all {int(d0['Npos'])} positions, "
                f"{int(b0['basin_runs'])} noise draws): p(exact recovery) vs |noise|/|hpc|.", ""]
    out += md_table(["|noise|/|hpc|", "p(correct)"],
                    [[float(noise_vals[j]), fmt(m[j], s[j])] for j in rows_at(noise_vals, FIG2_NOISE_ROWS)])
    out += ["", f"First |noise|/|hpc| with p(correct) < 0.5, per seed: {half}"]
    return out, data


def summarize_fig3(runs):
    out, data = [], {}
    r0 = runs[0]["dumps"]
    c3 = r0["cell03"]
    Npatts_lst = c3["Npatts_lst"]
    l1 = np.stack([r["dumps"]["cell03"]["err_sensl1"][0, :, 0] for r in runs])
    mi = np.stack([r["dumps"]["cell03"]["MI"][0, :, 0] for r in runs])
    errp = np.stack([r["dumps"]["cell03"]["err_pc"][0, :, 0] for r in runs])
    data.update(Npatts_lst=Npatts_lst.tolist(), err_sensl1=l1.tolist(), MI_per_bit=mi.tolist(), err_pc=errp.tolist())
    Np, Ns = int(c3["Np_lst"][0]), int(c3["Ns"])
    out += [f"Cue recall with the clean stored pattern as cue (pflip={float(c3['pflip'])}): s -> p -> g (CAN) -> p -> s, "
            f"Np={Np}, Ns={Ns}, Niter={int(c3['Niter'])}. MI per input bit = 1 - H((1 + m) / 2), m = 1 - 2 * bit error.", ""]
    rows = []
    for j, n in enumerate(Npatts_lst):
        rows.append([int(n), fmt(l1[:, j].mean(), digits=4), fmt(mi[:, j].mean(), digits=4),
                     fmt(mi[:, j].mean() * n, digits=1), fmt(errp[:, j].mean(), digits=4)])
    out += md_table(["Npatts", "bit error fraction", "MI per input bit", "MI per bit × Npatts", "p error (L2/Np)"], rows)
    data["Npatts_MI_below_0.99"] = [first_crossing_below(Npatts_lst, m_, 0.99) for m_ in mi]
    p_bad = {r["seed"]: Npatts_lst[errp[i] > P_ERR_TOL].tolist() for i, r in enumerate(runs)}
    data["Npatts_with_p_error"] = p_bad
    out += ["", f"Columns are means over seeds. Npatts with p error > {P_ERR_TOL}, per seed: {p_bad}"]

    c4 = r0["cell04"]
    flips = c4["noise_vals"]
    pc = np.stack([r["dumps"]["cell04"]["correct_per_pat"].mean(axis=1) for r in runs])
    data.update(cue_flip_vals=flips.tolist(), cue_basin_p_correct=pc.tolist())
    out += ["", f"Cue basin (Npatts={int(c4['Npatts'])}): p(output equals the clean-cue output) vs fraction of cue bits flipped. "
                "Note: compared with the clean-cue output, not with the stored pattern.", ""]
    m, s = mean_std(pc)
    out += md_table(["frac. flipped", "p(correct)"], [[round(float(flips[j]), 2), fmt(m[j], s[j])] for j in rows_at(flips, FIG3_FLIP_ROWS)])
    data["cue_flip_at_p_below_0.5"] = [first_crossing_below(flips, p_, 0.5) for p_ in pc]

    c5 = r0["cell05"]
    out += ["", f"Novelty detection from mean place activity (threshold mu ± {float(c5['stdf'])} std, "
                f"mu={float(c5['mu']):.3f}, std={float(c5['std']):.3f}; stored vs new random patterns):", ""]
    tp = np.stack([r["dumps"]["cell05"]["TP"] for r in runs])
    tn = np.stack([r["dumps"]["cell05"]["TN"] for r in runs])
    data.update(novelty_Npatts=c5["Npatts_lst"].tolist(), TP=tp.tolist(), TN=tn.tolist())
    out += md_table(["Npatts", "TP (stored called familiar)", "TN (new called novel)"],
                    [[int(n), fmt(tp[:, j].mean()), fmt(tn[:, j].mean())] for j, n in enumerate(c5["Npatts_lst"])])

    for key, label in (("cell10", "Hopfield, dense Hebbian"), ("cell11", "Hopfield, sparse connectivity")):
        h = r0[key]
        npl = h["Npatts_list"]
        fo = np.concatenate([r["dumps"][key]["final_overlap"] for r in runs])  # (seeds * nruns, Npatts)
        mih = np.concatenate([r["dumps"][key]["MI_hc"] for r in runs])
        extra = f", gamma={float(h['gamma'])}" if "gamma" in h else f", learning={h['learning']}"
        out += ["", f"Baseline {label}: N={int(h['N'])}{extra}, {fo.shape[0]} runs "
                    f"({len(runs)} seeds x nruns={int(h['nruns'])}), clean cue, "
                    f"up to {int(h['iterations'])} iterations.", ""]
        wanted = HOPFIELD_NPATTS_ROWS if key == "cell10" else npl.tolist()
        out += md_table(["Npatts", "final overlap", "MI per bit"],
                        [[int(npl[j]), fmt(fo[:, j].mean(), fo[:, j].std()), fmt(mih[:, j].mean(), mih[:, j].std())]
                         for j in sorted(set(rows_at(npl, wanted)))])
        cap = first_crossing_below(npl, fo.mean(axis=0), OVERLAP_OK)
        out += ["", f"First Npatts with mean final overlap < {OVERLAP_OK}: {cap}"]
        data[label] = {"N": int(h["N"]), "Npatts_list": npl.tolist(), "final_overlap": fo.tolist(), "MI": mih.tolist(),
                       "first_Npatts_overlap_below": cap}
    return out, data


def summarize_grid_place(runs):
    """Fig. 6 statistic: fraction of (grid, place) cell pairs co-active at both locations, vs shuffled place fields."""
    out, data = [], {}
    c2 = runs[0]["dumps"]["cell02"]
    # true_both is the normalized 2x2 table (grid inactive/active in room 1 x room 2); [1, 1] = active in both.
    true = np.array([float(r["dumps"]["cell22"]["true_both"][1, 1]) for r in runs])
    shuf = np.stack([r["dumps"]["cell23"]["shuf_both"] for r in runs])  # (seeds, shuffles)
    rank = [float((s_ >= t).mean()) for t, s_ in zip(true, shuf)]
    data.update(true_both=true.tolist(), shuf_both=shuf.tolist(), frac_shuffles_ge_true=rank)
    out += [f"2D grid code: lambdas={c2['lambdas'].tolist()}, Ng={int(c2['Ng'])}, Np={int(c2['Np'])}, "
            f"{int(c2['Npos'])}x{int(c2['Npos'])} positions, grid->place connection prob c={float(c2['c'])}, "
            f"place threshold={float(runs[0]['dumps']['cell03']['thresh'])}.", "",
            "Grid-place co-activation (notebook cell 21-23): among (grid cell, place cell) pairs whose place cell has a "
            "peak >= 0.2 in both 10x10 rooms, the fraction where the grid cell is active at the place peak in both rooms; "
            f"null = place fields shuffled ({shuf.shape[1]} shuffles).", ""]
    out += md_table(["seed", "true fraction", "shuffle mean ± std", "fraction of shuffles >= true"],
                    [[r["seed"], f"{t:.4f}", fmt(s_.mean(), s_.std(), 4), f"{q:.2f}"]
                     for r, t, s_, q in zip(runs, true, shuf, rank)])
    return out, data


def summarize_11rooms_pi(runs):
    """11Rooms path-integration section: learned action sequence drives exact grid shifts."""
    out, data = [], {}
    c3 = runs[0]["dumps"]["cell03"]
    c19 = runs[0]["dumps"]["cell19"]
    out += [f"2D scaffold: lambdas={c3['lambdas'].tolist()}, Ng={int(c3['Ng'])}, Np={int(c3['Np'])}, "
            f"{int(c3['Npos'])}x{int(c3['Npos'])} positions, c={float(c3['c'])}, thresh={float(c3['thresh'])}; "
            f"route of {int(c19['Npatts'])} steps in a 10x10 room (room 0), Ns={int(c19['Ns'])} random +-1 sensory patterns.",
            "MLP (place state -> next action) is scored on its own training route; the rollout uses its predicted actions "
            "and g <- W_gg g (per-module permutation). g error = L1 to the true grid code; p, s errors as in the notebook.", ""]
    rows = []
    for r in runs:
        d19, d20 = r["dumps"]["cell19"], r["dumps"]["cell20"]
        decoded = np.asarray(d20["decoded_path_locations"])
        true = np.asarray(d20["path_locations"])
        on_path = float((decoded == true).all(axis=1).mean())
        rec = {"seed": r["seed"], "train_score": float(d19["train_score"]), "n_iter": int(d19["n_iter"]),
               "max_err_g": float(d20["err_g"].max()), "max_err_p": float(d20["err_p"].max()),
               "max_err_s": float(d20["err_s"].max()), "frac_steps_decoded_on_route": on_path}
        data[str(r["seed"])] = rec
        rows.append([rec["seed"], f"{rec['train_score']:.3f}", rec["n_iter"], f"{rec['max_err_g']:.3g}",
                     f"{rec['max_err_p']:.3g}", f"{rec['max_err_s']:.3g}", f"{on_path:.2f}"])
    out += md_table(["seed", "MLP train score", "MLP iterations", "max g error", "max p error", "max s error",
                     "steps decoded on the true route"], rows)
    return out, data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--print-only", action="store_true", help="print the tables, write nothing")
    args = parser.parse_args()

    by_tag = load_runs(args.run_dirs)
    lines, data = ["# Vector-HaSH baseline (notebooks run as-is)", ""], {}
    sections = (("vhash_fig2", "Fig. 2: scaffold", lambda r: summarize_fig2(r, False)),
                ("vhash_fig2_generalization", "Fig. 2: scaffold generalization", lambda r: summarize_fig2(r, True)),
                ("vhash_fig3", "Fig. 3: full model cue recall", summarize_fig3),
                ("vhash_grid_place_tuning", "Figs. 1, 4, 6: 2D grid / place tuning", summarize_grid_place),
                ("vhash_11rooms_path_integration", "Fig. 4 notebook: path integration with a learned action sequence",
                 summarize_11rooms_pi))
    for tag, title, fn in sections:
        if tag not in by_tag:
            continue
        runs = by_tag[tag]
        body, data[tag] = fn(runs)
        data[tag]["runs"] = [r["dir"] for r in runs]
        lines += [f"## {title} (`{tag}`, {seeds_note(runs)})", "", *body, "",
                  "Runs: " + ", ".join(Path(r["dir"]).name for r in runs), ""]
    print("\n".join(lines))
    if args.print_only:
        return

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    runs_root = Path(os.environ.get("HPC_PFC_RUNS", "~/Dev/runs/hpc_pfc")).expanduser()
    out_dir = runs_root / "lab" / f"{stamp}_vhash_baseline_summary"
    out_dir.mkdir(parents=True)
    (out_dir / "summary.md").write_text("\n".join(lines))
    (out_dir / "summary.json").write_text(json.dumps(data, indent=1))
    git = lambda *a: subprocess.run(["git", *a], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
    status = git("status", "--porcelain")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "command": [sys.executable, *sys.argv], "inputs": [str(p) for p in args.run_dirs],
        "commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status), "seed": None, "shared_task_version": None,
        "config": {"FIG2_NPATTS_ROWS": FIG2_NPATTS_ROWS, "FIG2_NOISE_ROWS": FIG2_NOISE_ROWS,
                   "FIG3_FLIP_ROWS": FIG3_FLIP_ROWS, "HOPFIELD_NPATTS_ROWS": HOPFIELD_NPATTS_ROWS, "OVERLAP_OK": OVERLAP_OK, "P_ERR_TOL": P_ERR_TOL},
    }, indent=2))
    if status:
        (out_dir / "uncommitted.patch").write_text(git("diff", "HEAD"))
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
