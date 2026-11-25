"""M2b / M2c diagnostic: when does a trained PFC stop walking? No training; reads checkpoints.

A1 and A3 both start the query phase with cue BEGIN + jump and then walk +x; they differ only in when to stop
(A1 when x_rec reads END, A3 after k moves). A5 (M2c) walks -x from END until x_rec reads BEGIN. Per episode, with
PFC's own choices: the walking moves until PFC first stops and in all, the stop margin logit(stay) - logit(walking
move) at each query step (PFC walks while it is < 0), and for A3 whether the answer is the item of the slot PFC
stopped on (hpcpfc_lab/tasks/stop_diag.py).

Two parts:
    --walk-runs  every checkpoint of each run (widen_*.pt and the kept step*.pt in step order, then final.pt;
                 --keep-every subsamples step*.pt): the replay rules --walk-rules (default A1) at --walk-lengths
                 (--a1-runs / --a1-lengths are the M2b names)
    --a3-runs    final.pt of each run: A3 at L = --a3-L for every k = 1 .. L

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2b_stop_diag --a1-runs <run dirs> --a3-runs <run dirs>                  # M2b
    .venv/bin/python -m scripts.v11_m2b_stop_diag --walk-runs <run dirs> --walk-rules A1 A5 --a3-runs <run dirs>

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2b_stop_diag/ with run_meta.json, results.json ("walk": replay rows, "a1": the
A1 rows among them, "a3") and report.txt; figures: scripts/v11_plot_m2b_stop.py, scripts/v11_plot_m2c.py.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params, load_train_config
from hpcpfc_lab.tasks.mixed import episode_embeddings, merge
from hpcpfc_lab.tasks.seq import RULES, make_batch, make_rng
from hpcpfc_lab.tasks.stop_diag import run_family, trained_length, walk_stats
from hpcpfc_lab.tasks.train import make_pfc

STOP_KEY = 91       # SeedSequence spawn keys of the episodes and of their embeddings (resample_items runs)
EMBED_KEY = 92


def episodes(model, sp, tp, rule: str, L: int, n: int, seed: int, k: int | None = None):
    """n episodes (D = 0, training region, the run's training objects; A3 with k fixed if given) and their batch."""
    key = (RULES.index(rule), L, 0 if k is None else k)
    b = make_batch(rule, L, 0, n, make_rng(seed, STOP_KEY, *key), model.cfg.n_items, model.mec.grid.side,
                   sp.regions["train"], sp.item_sets[tp.items], sp.query_slack,
                   k_range=None if k is None else (k, k))
    mb = merge([b], None, sp.k_scale)
    if tp.resample_items:
        mb.E = episode_embeddings(model.cortex.E.detach().cpu().numpy(), model.cfg.n_items, mb.B,
                                  make_rng(seed, EMBED_KEY, *key))
    return b, mb


def load_run(d: Path):
    meta = json.loads((d / "run_meta.json").read_text())
    seed = int(meta["seed"])
    cfg, sp, tp, cp, *_ = load_train_config(meta["config"])
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    history = json.loads((d / "history.json").read_text())
    return meta, seed, cfg, sp, tp, cp, model, pfc, history


def summary(rule: str, L: int, k, s: dict) -> dict:
    moves, first = s["moves"], s["first_stop"]
    out = {"rule": rule, "L": L, "k": k, "n": int(len(moves)), "acc": float(s["correct"].mean()),
           "starts_right": float(s["starts_right"].mean()),
           "first_stop": first.tolist(), "first_stop_median": float(np.median(first)),
           "moves": moves.tolist(), "moves_median": float(np.median(moves)),
           "margin_median": np.median(s["margin"], axis=1).tolist()}
    if rule == "A3":
        out["answer_is_end_slot"] = float(np.mean(s["answer_slot"] == s["end_slot"]))
    return out


def checkpoints(d: Path, keep_every: int | None = None) -> list[Path]:
    """widen_*.pt and step*.pt (every keep_every steps, if given) in step order, then final.pt."""
    ck_dir = d / "checkpoints"
    found = []
    for p in list(ck_dir.glob("widen_*.pt")) + list(ck_dir.glob("step*.pt")):
        step = int(re.search(r"step(\d+)", p.name).group(1))
        if p.name.startswith("step") and keep_every and step % keep_every:
            continue
        found.append((step, p.name.startswith("step"), p))
    return [p for *_, p in sorted(found)] + [ck_dir / "final.pt"]


def walk_part(d: Path, rules, lengths, n: int, keep_every: int | None = None) -> list[dict]:
    meta, seed, cfg, sp, tp, cp, model, pfc, history = load_run(d)
    rows = []
    for ck_path in checkpoints(d, keep_every):
        ck = load_params(ck_path, model, pfc)
        step = int(ck["step"])
        base = {"run": d.name, "seed": seed, "family": run_family(meta["config"], seed), "rules": list(tp.rules),
                "resample_items": bool(tp.resample_items), "checkpoint": ck_path.name, "step": step,
                "trained_L": trained_length(history, cp.levels, step)}
        for rule in rules:
            for L in lengths:
                b, mb = episodes(model, sp, tp, rule, L, n, seed)
                rows.append({**base, **summary(rule, L, None, walk_stats(model, pfc, b, mb, seed))})
            print(f"  {d.name} {ck_path.name}: step {step}, trained L <= {base['trained_L']}; {rule} first stop "
                  "median " + ", ".join(f"L{r['L']} {r['first_stop_median']:.0f} (acc {r['acc']:.2f})"
                                        for r in rows[-len(lengths):]),
                  flush=True)
    return rows


def a3_part(d: Path, L: int, n: int) -> list[dict]:
    meta, seed, cfg, sp, tp, cp, model, pfc, history = load_run(d)
    ck = load_params(d / "checkpoints" / "final.pt", model, pfc)
    base = {"run": d.name, "seed": seed, "family": run_family(meta["config"], seed), "rules": list(tp.rules),
            "resample_items": bool(tp.resample_items), "checkpoint": "final.pt", "step": int(ck["step"])}
    rows = []
    for k in range(1, L + 1):
        b, mb = episodes(model, sp, tp, "A3", L, n, seed, k=k)
        rows.append({**base, **summary("A3", L, k, walk_stats(model, pfc, b, mb, seed))})
    print(f"  {d.name}: A3 L {L} first stop median by k: "
          + " ".join(f"{r['k']}:{r['first_stop_median']:.0f}" for r in rows),
          flush=True)
    return rows


def report(walk: list[dict], a3: list[dict]) -> list[str]:
    out = ["A1 (+x), A5 (-x): walking moves until the first stop (median, range), walking moves in all (median), "
           "episode accuracy; needed = L + 1"]
    for r in walk:
        out.append(f"  {r['run']:>44} {r['checkpoint']:>26} step {r['step']:>5} trained L <= {r['trained_L']:>2}"
                   f"  {r['rule']} L {r['L']:>2}: first stop {r['first_stop_median']:>4.0f} ({min(r['first_stop'])}-"
                   f"{max(r['first_stop'])}), in all {r['moves_median']:>4.0f},"
                   f" acc {r['acc']:.2f}")
    out.append("A3 (final.pt): +x moves until the first stop (median) by k; correct = k")
    for run in dict.fromkeys(r["run"] for r in a3):
        rs = [r for r in a3 if r["run"] == run]
        out.append(f"  {run:>44} L {rs[0]['L']}: " + " ".join(f"{r['k']}:{r['first_stop_median']:.0f}" for r in rs))
        out.append(f"  {'':>44} in all: " + " ".join(f"{r['k']}:{r['moves_median']:.0f}" for r in rs))
        out.append(f"  {'':>44} acc: " + " ".join(f"{r['k']}:{r['acc']:.2f}" for r in rs))
        out.append(f"  {'':>44} answer = slot PFC stopped on: "
                   + " ".join(f"{r['k']}:{r['answer_is_end_slot']:.2f}" for r in rs))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walk-runs", "--a1-runs", dest="walk_runs", nargs="*", default=[])
    ap.add_argument("--walk-rules", nargs="+", default=["A1"], choices=["A1", "A5"])
    ap.add_argument("--walk-lengths", "--a1-lengths", dest="walk_lengths", type=int, nargs="+", default=[16, 24, 28])
    ap.add_argument("--keep-every", type=int, default=None, help="use the kept step*.pt every this many steps")
    ap.add_argument("--a3-runs", nargs="*", default=[])
    ap.add_argument("--a3-L", type=int, default=24)
    ap.add_argument("--n", type=int, default=32, help="episodes per condition")
    args = ap.parse_args()
    run_dir = new_run_dir("v11_m2b_stop_diag")
    write_run_meta(run_dir, vars(args), None, extra={"walk_runs": args.walk_runs, "a3_runs": args.a3_runs})
    walk = [r for d in args.walk_runs
            for r in walk_part(Path(d), args.walk_rules, args.walk_lengths, args.n, args.keep_every)]
    a3 = [r for d in args.a3_runs for r in a3_part(Path(d), args.a3_L, args.n)]
    (run_dir / "results.json").write_text(json.dumps({"walk": walk, "a1": [r for r in walk if r["rule"] == "A1"],
                                                      "a3": a3}, default=jsonable))
    lines = report(walk, a3)
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
