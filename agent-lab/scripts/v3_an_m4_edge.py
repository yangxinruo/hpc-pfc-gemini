"""v3.x direction 1, v3-M4: why X on the top or bottom row of the region makes B4 answer without going to Y
(follow-up of scripts/v3_an_m4_b4.py; user 2026-11-18 "Yes, check it"). Records of scripts/v3_an_record.py
(configs/v3/analysis_m4.json, set "b4"). No training. Figure: scripts/v3_an_plot_m4.py --edge.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_m4_edge --records <record run dir>

Per network:
    r_rows     exit 1's r at the 8 site rows (each column of the training region): the distance between every two rows,
               averaged over the columns. x32's y part is cos, sin of 2 pi y / lambda for lambda = 64, 32, 16 cells and
               the site rows are 8 cells apart, so the 8 rows sit evenly on a circle: rows 7 and 0 are as close as any
               two neighbouring rows (the code wraps over the task's sites)
    by_row     per row of X: the share of early episodes, the accuracy of the scripted ones, the stay - jump logit
               margin at the decision step (t_act + 1; recomputed without noise from the recorded z_{t_act} and input)
    gradient   the training's own pull on that decision (no update is made): the rollout of a training step
               (tasks.route_rollout.rollout with SplitGradPFC "open", the v3-M3 / M4 path "answer_open") on the same
               episodes with the same noise draws, and the gradient of each episode's answer loss and of its command
               imitation loss with respect to the command logits of the decision step. push = d/d(jump logit) -
               d/d(stay logit): > 0 means a step of gradient descent lowers "jump" against "stay". Per row of X, on
               the scripted episodes; and by whether X and Y are 4 or more rows apart (across the wrap of x32's code)

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_m4_edge/: run_meta.json, edge.log, results.json, arrays.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.analysis.record import EpisodeSet, Record, draw_set, load_network, record_path
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC, episode_losses, rollout
from hpcpfc_lab.tasks.route_space import TOKEN_DIM_SPACE
from hpcpfc_lab.tasks.route_train import pack_groups
from scripts.v3_an_m4_b4 import N_COLS, N_ROWS, classify


class KeepCmd:
    """A PFC that keeps the command logits of every step (the tensors the executed command was chosen from)."""

    def __init__(self, pfc):
        self.pfc, self.n_neurons, self.cmd = pfc, pfc.n_neurons, []

    def __call__(self, st, inp):
        out = self.pfc(st, inp)
        self.cmd.append(out.cmd_logits)
        return out


def r_rows(net) -> np.ndarray:
    """(N_ROWS, N_ROWS) mean distance between the r of two site rows over the columns of the training region."""
    lo = net.route.regions["train"][0]
    D = np.zeros((N_ROWS, N_ROWS))
    with torch.no_grad():
        for c in range(N_COLS):
            cells = net.route.cells(np.stack([np.full(N_ROWS, lo + c), np.arange(N_ROWS)], axis=1))
            r = net.model.exit1(net.model.ca3.address(net.model.mec.encode(cells))).numpy()
            D += np.linalg.norm(r[:, None] - r[None], axis=-1)
    return D / N_COLS


def decision_margin(rec: Record, net, cl: dict) -> np.ndarray:
    """(n_ep,) stay - jump logit at the decision step, without noise (NaN where the episode has no such step)."""
    out = np.full(rec.n_ep, np.nan)
    ok = (cl["ta"] >= 0) & (cl["ta1"] >= 0)
    with torch.no_grad():
        z = net.pfc.gru(torch.as_tensor(rec.st["x"][cl["ta1"][ok]].astype(np.float64)),
                        torch.as_tensor(rec.st["z"][cl["ta"][ok]].astype(np.float64)))
        c = net.pfc.W_cmd(z)
    out[ok] = (c[:, STAY] - c[:, JUMP]).numpy()
    return out


def training_pull(rec: Record, net, es: EpisodeSet, noise_seed: int, batch_max: int) -> tuple[np.ndarray, ...]:
    """Per episode, the gradients of its answer loss and of its command imitation loss with respect to the command
    logits of the decision step (t_act + 1), in the training's rollout ("answer_open"); and whether that rollout
    executed the record's commands (it should: same episodes, same noise draws)."""
    model = net.model
    E = model.cortex.E.detach().numpy()
    groups = draw_set(model, net.route, es, batch_max, net.space)
    g_ans = np.full((rec.n_ep, 6), np.nan)
    g_imi = np.full((rec.n_ep, 6), np.nan)
    same = np.zeros(rec.n_ep, dtype=bool)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(noise_seed))
        for pack in pack_groups(groups, batch_max):
            mb = merge_routes([g[2] for g in pack], E, TOKEN_DIM_SPACE)
            keep = KeepCmd(SplitGradPFC(net.pfc, "open"))
            ro = rollout(model, keep, mb, labels=True, cp=net.controller)
            el = episode_losses(ro, mb)
            la, has_a = el["answer"]
            lc, _ = el["cmd"]
            for (_, _, g, first), sl in zip(pack, mb.slices):
                t1 = g.t_act + 1
                rows = torch.as_tensor(has_a[sl])
                ga = torch.autograd.grad(la[sl][rows].sum(), keep.cmd[t1], retain_graph=True, allow_unused=True)[0]
                gi = torch.autograd.grad(lc[sl].sum(), keep.cmd[t1], retain_graph=True, allow_unused=True)[0]
                e = np.arange(first, first + g.B)
                g_ans[e] = 0.0 if ga is None else ga[sl].detach().numpy()
                g_imi[e] = 0.0 if gi is None else gi[sl].detach().numpy()
                for i in range(g.B):
                    s = rec.steps_of(first + i)
                    same[first + i] = np.array_equal(rec.st["cmd"][s], ro.cmd[:g.T, sl.start + i])
    return g_ans, g_imi, same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_an_m4_edge")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rec_run = Path(args.records).expanduser().resolve()
    cfg = json.loads((rec_run / "analysis_config.json").read_text())
    es = EpisodeSet.from_dict("b4", cfg["sets"]["b4"])
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": str(rec_run), "set": "b4"}, seed=0)
    log_file = open(run_dir / "edge.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    out, arrays = {}, {}
    try:
        for label in cfg["networks"]:
            rec = Record.load(record_path(rec_run / "records", label, "b4"))
            net = load_network(rec.meta["run"], label)
            cl = classify(rec)
            D = r_rows(net)
            arrays[f"{label}__r_rows"] = D
            adjacent = np.mean([D[i, i + 1] for i in range(N_ROWS - 1)])
            margin = decision_margin(rec, net, cl)
            g_ans, g_imi, same = training_pull(rec, net, es, int(cfg["noise_seed"]), int(cfg["batch_max"]))
            push_a = g_ans[:, JUMP] - g_ans[:, STAY]
            push_i = g_imi[:, JUMP] - g_imi[:, STAY]
            e = np.arange(rec.n_ep)
            xr = rec.ep["route"][e, rec.ep["x_slot"], 1].astype(int)
            yr = rec.ep["route"][e, rec.ep["y_slot"], 1].astype(int)
            scr = cl["kind"] == 0
            rows = []
            for r in range(N_ROWS):
                m, ms = xr == r, scr & (xr == r)
                rows.append({"row": r, "n": int(m.sum()), "n_scripted": int(ms.sum()),
                             "early_share": float((cl["kind"][m] == 1).mean()) if m.any() else None,
                             "scripted_acc": float(rec.ep["correct"][ms].mean()) if ms.any() else None,
                             "margin": float(np.nanmean(margin[ms])) if ms.any() else None,
                             "push_answer": float(np.nanmean(push_a[ms])) if ms.any() else None,
                             "push_answer_pos": float(np.nanmean(push_a[ms] > 0)) if ms.any() else None,
                             "push_imitation": float(np.nanmean(push_i[ms])) if ms.any() else None})
            far = np.abs(xr - yr) >= 4
            wrap = {name: {"n": int(m.sum()), "push_answer": float(np.nanmean(push_a[m])),
                           "scripted_acc": float(rec.ep["correct"][m].mean())}
                    for name, m in (("apart_ge4", scr & far), ("apart_lt4", scr & ~far))}
            out[label] = {"r_adjacent": float(adjacent), "r_row0_row7": float(D[0, N_ROWS - 1]),
                          "r_max": float(D.max()), "rollout_same": float(same.mean()), "by_row": rows, "wrap": wrap}
            log(f"{label}: r distance adjacent rows {adjacent:.2f}, rows 0-7 {D[0, -1]:.2f}, largest {D.max():.2f}; "
                f"training rollout reproduces the record {same.mean():.3f}")
            for r in rows:
                fmt = lambda v, f: "-" if v is None else format(v, f)
                log(f"  X row {r['row']}: early {fmt(r['early_share'], '.2f')}, scripted acc {fmt(r['scripted_acc'], '.2f')}"
                    f" (n {r['n_scripted']}), margin {fmt(r['margin'], '+.1f')}, answer push {fmt(r['push_answer'], '+.3f')}"
                    f" (> 0 in {fmt(r['push_answer_pos'], '.2f')}), imitation push {fmt(r['push_imitation'], '+.3f')}")
            log(f"  X, Y >= 4 rows apart: {wrap['apart_ge4']}; < 4: {wrap['apart_lt4']}")
            (run_dir / "results.json").write_text(json.dumps(out))
            np.savez(run_dir / "arrays.npz", **arrays)
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
