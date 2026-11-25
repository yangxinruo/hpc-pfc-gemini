"""v3-M4 seam check, step 0 (plan agreed with the user 2026-11-18, "Yes, as drafted"): does B1's dy head answer
large vertical displacements with the sign flipped, as a y code that wraps over the 8 site rows predicts? No training,
no records saved.

x32's y part is cos, sin of 2 pi y / lambda for lambda = 64, 32, 16 cells; the site rows are 8 cells apart, so a
displacement of dy rows and one of dy - 8 sign(dy) rows give the same difference of r. A reader of r can then only
tell |dy| <= 3 apart; prediction for a network that reads dy from r alone: |dy| >= 5 answered as dy - 8 sign(dy)
(the wrong sign, 8 - |dy| rows), |dy| = 4 answered +4 or -4 at about even odds. A code without the wrap (the learned
P_r of seeds 0 and 1, the planned x32_y128) predicts no such flips.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_b1_dy --runs <v3-M4 run dir or name> ... [--n 1024]

Per network: fresh B1 episodes (training half, L = 6 and 8, every delay of B1, n per (L, delay); fixed random
streams), PFC's own run as in the evaluations; at the answer step the dx and dy given and the true ones. Reported per
|dy|: n, the dy head's accuracy, and how the wrong ones are wrong (given - true); for |dy| >= 4 the share answered with
the flipped value dy - 8 sign(dy).

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_b1_dy/: run_meta.json, b1_dy.log, results.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from hpcpfc_lab.analysis.record import load_network
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route_mixed import merge_routes, rule_delays
from hpcpfc_lab.tasks.route_rollout import rollout
from hpcpfc_lab.tasks.route_space import TOKEN_DIM_SPACE, answer_offsets, disp_max, make_space_batch
from hpcpfc_lab.tasks.route_space import score as space_score
from hpcpfc_lab.tasks.seq import make_rng

KEY = 61            # random stream of these episodes
NOISE_KEY = 62
LENGTHS = (6, 8)
N_ROWS = 8


@torch.no_grad()
def collect(net, n: int, batch: int = 128) -> dict:
    """True and given (dx, dy) per episode (given: -99 where the episode never answered)."""
    model, rp, sp = net.model, net.route, net.space
    E = model.cortex.E.detach().numpy()
    off = answer_offsets(model.cfg.n_items, rp)
    mx, my = disp_max(rp)
    rng = make_rng(0, KEY)
    true, given, ok = [], [], []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(NOISE_KEY)
        for L in LENGTHS:
            for delay in rule_delays("B1", rp, sp):
                left = n
                while left > 0:
                    b = make_space_batch("B1", L, delay, min(batch, left), rng, model.cfg.n_items, rp, sp, "train",
                                         "train", E)
                    left -= b.B
                    mb = merge_routes([b], E, TOKEN_DIM_SPACE)
                    ro = rollout(model, net.pfc, mb, labels=True, cp=net.controller)
                    pred = np.stack([ro.pred[:b.T], ro.pred2[:b.T]], axis=-1)
                    sc = space_score(b, ro.cmd[:b.T], pred)
                    at = sc["answer_step"]
                    g = np.full((b.B, 2), -99)
                    has = at >= 0
                    g[has, 0] = pred[at[has], np.flatnonzero(has), 0] - off["dx"] - mx
                    g[has, 1] = pred[at[has], np.flatnonzero(has), 1] - off["dy"] - my
                    true.append(b.disp)
                    given.append(g)
                    ok.append(sc["episode_correct"])
    return {"true": np.concatenate(true), "given": np.concatenate(given), "ok": np.concatenate(ok)}


def summarize(d: dict) -> dict:
    t, g = d["true"][:, 1], d["given"][:, 1]
    out = {}
    for a in range(N_ROWS):
        m = np.abs(t) == a
        if not m.any():
            continue
        wrong = m & (g != t) & (g > -99)
        diff, cnt = np.unique(g[wrong] - t[wrong], return_counts=True)
        row = {"n": int(m.sum()), "dy_acc": float((g[m] == t[m]).mean()),
               "wrong_by": {int(k): int(v) for k, v in zip(diff, cnt)}}
        if a >= 4:
            row["flipped"] = float((g[m] == t[m] - N_ROWS * np.sign(t[m])).mean())
        out[a] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="v3-M4 run directories (or names under $HPC_PFC_RUNS/lab)")
    ap.add_argument("--n", type=int, default=1024, help="episodes per (L, delay)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_an_b1_dy")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"runs": args.runs, "n": args.n, "lengths": LENGTHS, "key": KEY}, seed=0)
    log_file = open(run_dir / "b1_dy.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    out = {}
    try:
        for run in args.runs:
            net = load_network(run)
            d = collect(net, args.n)
            s = summarize(d)
            out[net.run] = {"step": net.step, "n": int(len(d["ok"])), "acc": float(d["ok"].mean()), "by_ady": s}
            log(f"{net.run} (step {net.step}): {len(d['ok'])} B1 episodes, accuracy {d['ok'].mean():.3f}")
            for a, r in s.items():
                extra = f", flipped (dy - 8 sign dy) {r['flipped']:.2f}" if "flipped" in r else ""
                log(f"  |dy| = {a}: n {r['n']}, dy head {r['dy_acc']:.2f}{extra}; wrong by {r['wrong_by']}")
            (run_dir / "results.json").write_text(json.dumps(out, indent=1))
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
