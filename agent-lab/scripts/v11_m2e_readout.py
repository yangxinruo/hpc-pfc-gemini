"""M2e readout diagnostic (no training): why does A4's answer go wrong after a walk that covered the stretch of the
list that decides it? (user 2026-11-05, after the step-10000 long-L check.)

At step 10000, seeds 0 and 1 jump to X and walk the list one slot per step (seed 0 back to BEGIN, seed 1 forward to
END). When the walk covers the whole stretch from X to that end, whether Y lay on it decides the answer (back: Y on it
<=> Y first; forward: Y on it <=> X first), yet such episodes were right only ~80% of the time. Greedy A4 episodes
from the step checkpoints (episodes and embeddings from their own random stream), per seed and L:

  recall   on walk steps (on the list, after the jump to X), does HPC send back the item stored there
           (x_rec decodes to it)? At Y's slot? What does PFC cue on walk steps (Y, X, other)? With no observation CA1
           compares the recall with the cue, so cueing Y makes the mismatch n low exactly at Y's slot: how well does n
           separate Y's slot from the others (AUC)?
  answer   for episodes whose walk is complete (t_c: the query step it reaches the end of the stretch; PFC reads that
           slot's recall at t_c + 1), the answer head's accuracy if the answer were read at each query step, from
           t_c - 6 to the last step (it is trained and scored at the last query step only)
  probe    logistic regression on PFC's state z (5-fold cross-validated) for the right answer, at t_c + 1 and at the
           last query step: is the result in z, and is it still there at the end?
  stay     the same episodes again (same torch noise), PFC's command replaced by "stay" after t_c: does stopping the
           wandering after the walk change the answer?
  cue Y    the same episodes again, PFC's cue replaced by Y on its non-jump steps after the jump onto X (the trained
           weights unchanged): does the mismatch n then mark Y's slot, and does z then carry the answer (probe)?

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2e_readout --runs <run dirs> --step 10000 [--n 500] [--lengths 8 12 16]

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2e_readout/ with run_meta.json, results.json and report.txt; figures:
scripts.v11_plot_m2e_readout.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import onehot_logits
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params, load_train_config
from hpcpfc_lab.tasks.mixed import episode_embeddings, mark_rl, merge
from hpcpfc_lab.tasks.rollout import rollout, score
from hpcpfc_lab.tasks.seq import make_batch, make_rng
from hpcpfc_lab.tasks.train import make_pfc

READOUT_KEY = 96     # random streams of this diagnostic (training 40-42, stop diagnostics 91-92, M2d 93, M2e check 95)
OFFSETS = tuple(range(-6, 1))   # query steps relative to t_c + 1 kept before it; after it, up to the last step


class Tap:
    """A PFC wrapper that keeps the recall PFC reads at each step (x_rec of the step before); where force[t] is set it
    replaces PFC's command by "stay", and where cue_force[t] >= 0 and PFC does not jump, its cue by that item (its
    answer and state are its own)."""

    def __init__(self, pfc, force: np.ndarray | None = None, cue_force: np.ndarray | None = None):
        self.pfc, self.force, self.cue_force, self.x_rec = pfc, force, cue_force, []

    def __call__(self, st, inp):
        out = self.pfc(st, inp)
        self.x_rec.append(st.x_rec.detach())
        dt, dev = out.cmd_logits.dtype, out.cmd_logits.device
        if self.force is not None and self.force[inp.t].any():
            f = torch.as_tensor(self.force[inp.t], device=dev)
            stay = onehot_logits(torch.full((len(f),), STAY), N_COMMANDS, scale=1e3, dtype=dt)
            out = dataclasses.replace(out, cmd_logits=torch.where(f.unsqueeze(-1), stay, out.cmd_logits))
        if self.cue_force is not None and (self.cue_force[inp.t] >= 0).any():
            c = torch.as_tensor(self.cue_force[inp.t], device=dev)
            f = (c >= 0) & (out.cmd_logits.argmax(dim=-1) != JUMP)
            forced = onehot_logits(c.clamp(min=0), out.cue_logits.shape[-1], scale=1e3, dtype=dt)
            out = dataclasses.replace(out, cue_logits=torch.where(f.unsqueeze(-1), forced, out.cue_logits))
        return out


def walk_completion(slot: np.ndarray, cmd: np.ndarray, x: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Per episode: the query step t_c at which the walk from X has covered the stretch to BEGIN (direction -1) or to
    END (+1), counting slots visited from the first jump that lands on X on, and the direction; t_c = -1 if neither
    stretch is covered (then direction 0). If both are, the one covered first."""
    T, B = slot.shape
    t_c, direction = np.full(B, -1), np.zeros(B, dtype=np.int64)
    for i in range(B):
        lands = np.flatnonzero((cmd[:, i] == JUMP) & (slot[:, i] == x[i]))
        if not len(lands):
            continue
        need = {-1: set(range(0, x[i] + 1)), +1: set(range(x[i], L + 2))}
        seen = set()
        for t in range(lands[0], T):
            seen.add(int(slot[t, i]))
            done = [d for d in (-1, +1) if need[d] <= seen]
            if done:
                t_c[i], direction[i] = t, done[0]
                break
    return t_c, direction


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a random positive scores higher than a random negative), ties count half; nan without both."""
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(allv, kind="mergesort"), kind="mergesort").astype(float)
    for v in np.unique(allv):                       # average ranks of ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


def probe_accuracy(Z: np.ndarray, y: np.ndarray, folds: int = 5, l2: float = 1e-2, seed: int = 0) -> float:
    """Cross-validated accuracy of an L2-regularized logistic regression (LBFGS) of y (n,) from Z (n, d)."""
    n = len(y)
    if n < 2 * folds or y.min() == y.max():
        return float("nan")
    order = np.random.default_rng(seed).permutation(n)
    right = 0
    for k in range(folds):
        test = order[k::folds]
        train = np.setdiff1d(order, test)
        mu, sd = Z[train].mean(0), Z[train].std(0) + 1e-8
        Xtr = torch.as_tensor((Z[train] - mu) / sd)
        Xte = torch.as_tensor((Z[test] - mu) / sd)
        ytr = torch.as_tensor(y[train], dtype=Xtr.dtype)
        w = torch.zeros(Z.shape[1], dtype=Xtr.dtype, requires_grad=True)
        b = torch.zeros(1, dtype=Xtr.dtype, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr) + l2 * (w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            right += int((((Xte @ w + b) > 0).numpy().astype(int) == y[test]).sum())
    return right / n


def analyze(ro, tap: Tap, mb, model, E_ep: torch.Tensor, seed: int) -> dict:
    """Walks, recall, cues, mismatch, the answer head over time and the probes on z for one rollout of an A4 group."""
    b = mb.groups[0]
    n, L = b.B, b.L
    tq = slice(b.t_query, b.t_query + b.T_q)
    ok = score(ro, mb)["episode_correct"]
    pos, cmd, cue, n_mis = ro.pos[tq], ro.cmd[tq], ro.cue[tq], ro.n[tq]
    on_row = pos[..., 1] == b.start[None, :, 1]
    off = np.mod(pos[..., 0] - b.start[None, :, 0], b.side)
    slot = np.where(on_row & (off <= L + 1), off, -1)                     # (T_q, B), -1 off the list
    x, y = b.x_slot, b.y_slot
    x_item, y_item = b.tokens[np.arange(n), x], b.tokens[np.arange(n), y]
    x_first = x < y
    t_c, direction = walk_completion(slot, cmd, x, L)
    complete = t_c >= 0
    y_on = np.where(direction == -1, ~x_first, x_first)                   # Y on the walked stretch

    # recall: x_rec read at step t + 1 is the recall at pos[t]
    xr = torch.stack(tap.x_rec[b.t_query + 1:b.t_query + b.T_q] + [tap.x_rec[-1]])   # (T_q, B, N_s); last: placeholder
    dec = torch.stack([model.cortex.nearest(xr[t], E_ep) for t in range(b.T_q)]).numpy()
    on_x = (cmd == JUMP) & (slot == x[None, :])
    t_x = np.where(on_x.any(axis=0), on_x.argmax(axis=0), b.T_q)          # first jump onto X (T_q: none)
    steps = np.arange(b.T_q)[:, None]
    walk = (slot >= 1) & (slot <= L) & (steps >= t_x[None, :]) & (steps < b.T_q - 1)
    stored = np.take_along_axis(b.tokens, np.clip(slot, 0, L + 1).T, axis=1).T   # (T_q, B) item at the slot
    at_y = walk & (slot == y[None, :])
    nan = float("nan")
    recall = {"walk_steps": int(walk.sum()), "recall_right": float((dec == stored)[walk].mean()) if walk.any() else nan,
              "recall_right_at_y": float((dec == stored)[at_y].mean()) if at_y.any() else nan,
              "recall_is_y_elsewhere": float((dec == y_item[None, :])[walk & ~at_y].mean()) if walk.any() else nan,
              "cue_y": float((cue == y_item[None, :])[walk].mean()) if walk.any() else nan,
              "cue_x": float((cue == x_item[None, :])[walk].mean()) if walk.any() else nan,
              "n_at_y_mean": float(n_mis[at_y].mean()) if at_y.any() else nan,
              "n_elsewhere_mean": float(n_mis[walk & ~at_y].mean()) if walk.any() else nan,
              "n_auc_y_low": auc(-n_mis[at_y], -n_mis[walk & ~at_y])}

    # answer head at every query step, aligned to t_c + 1 (the step PFC reads the last slot of the stretch)
    target = mb.target[b.t_query + b.T_q - 1]
    right_t = ro.pred[tq] == target[None, :]                              # (T_q, B)
    rel = {}
    for i in np.flatnonzero(complete):
        for t in range(b.T_q):
            k = t - (t_c[i] + 1)
            if k >= OFFSETS[0]:
                rel.setdefault(k, []).append(right_t[t, i])
    idx = np.flatnonzero(complete & (t_c + 1 < b.T_q))
    z = ro.z[tq].numpy()                                                  # (T_q, B, n_z)
    lab = x_first[idx].astype(int)
    probe = {"n": len(idx), "after_walk": probe_accuracy(z[t_c[idx] + 1, idx], lab, seed=seed),
             "last_step": probe_accuracy(z[b.T_q - 1, idx], lab, seed=seed),
             "head_after_walk": float(right_t[t_c[idx] + 1, idx].mean()) if len(idx) else nan,
             "head_last_step": float(right_t[b.T_q - 1, idx].mean()) if len(idx) else nan}
    summary = {"acc": float(ok.mean()), "complete": float(complete.mean()),
               "direction_back": float((direction == -1).mean()), "direction_forward": float((direction == 1).mean()),
               "acc_complete": float(ok[complete].mean()) if complete.any() else nan,
               "acc_complete_y_on": float(ok[complete & y_on].mean()) if (complete & y_on).any() else nan,
               "acc_complete_y_off": float(ok[complete & ~y_on].mean()) if (complete & ~y_on).any() else nan,
               "acc_incomplete": float(ok[~complete].mean()) if (~complete).any() else nan,
               "t_c_mean": float((t_c[complete] + 1).mean()) if complete.any() else nan,
               "recall": recall, "answer_by_offset": {int(k): (float(np.mean(v)), len(v)) for k, v in sorted(rel.items())},
               "probe": probe}
    return {"summary": summary, "ok": ok, "t_c": t_c, "t_x": t_x, "idx": idx, "y_item": y_item}


@torch.no_grad()
def run_condition(model, pfc, sp, tp, seed: int, L: int, n: int) -> dict:
    """n greedy A4 episodes of length L (training region and item set, the first delay, fresh embeddings): PFC as it
    is, then with "stay" forced after the walk, then with the cue forced to Y on its non-jump steps after the jump
    onto X (the same episodes and torch noise each time)."""
    rng = make_rng(seed, READOUT_KEY, L)
    g = make_batch("A4", L, tp.delays[0], n, rng, model.cfg.n_items, model.mec.grid.side, sp.regions[tp.region],
                   sp.item_sets[tp.items], sp.query_slack)
    mb = mark_rl(merge([g], ["compare"], sp.k_scale), ("A4",))
    mb.E = episode_embeddings(model.cortex.E.detach().cpu().numpy(), model.cfg.n_items, mb.B, rng)
    E_ep = torch.as_tensor(mb.E, dtype=model.cfg.torch_dtype)
    b = mb.groups[0]
    noise_seed = int(make_rng(seed, READOUT_KEY, 100 + L).integers(2 ** 62))

    def run(tap):
        torch.manual_seed(noise_seed)
        ro = rollout(model, tap, mb, labels=False)
        return ro, analyze(ro, tap, mb, model, E_ep, seed)

    ro, base = run(Tap(pfc))
    t_c, idx, ok = base["t_c"], base["idx"], base["ok"]

    # stay after the walk, from t_c + 1 on
    force = np.zeros((mb.T, n), dtype=bool)
    for i in idx:
        force[b.t_query + t_c[i] + 1:, i] = True
    ro2, _ = run(Tap(pfc, force=force))
    ok2 = score(ro2, mb)["episode_correct"]
    same = all((ro2.pos[b.t_query:b.t_query + t_c[i] + 1, i] == ro.pos[b.t_query:b.t_query + t_c[i] + 1, i]).all()
               for i in idx)
    nan = float("nan")
    stay = {"acc_complete": float(ok[idx].mean()) if len(idx) else nan,
            "acc_complete_stay": float(ok2[idx].mean()) if len(idx) else nan,
            "flipped_to_right": int((~ok[idx] & ok2[idx]).sum()), "flipped_to_wrong": int((ok[idx] & ~ok2[idx]).sum()),
            "same_path_until_t_c": bool(same)}

    # cue Y on the walk: from the step after the jump onto X on, wherever PFC does not jump
    cue_y = np.full((mb.T, n), -1)
    for i in np.flatnonzero(base["t_x"] < b.T_q):
        cue_y[b.t_query + base["t_x"][i] + 1:, i] = base["y_item"][i]
    _, cy = run(Tap(pfc, cue_force=cue_y))
    return {"L": L, "T_q": b.T_q, "n": n, **base["summary"], "stay": stay, "cue_y": cy["summary"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="M2e training run directories")
    ap.add_argument("--step", type=int, required=True, help="checkpoint step (checkpoints/stepNNNNNN.pt)")
    ap.add_argument("--n", type=int, default=500, help="episodes per (seed, L)")
    ap.add_argument("--lengths", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    run_dir = new_run_dir("v11_m2e_readout")
    metas = [json.loads((Path(d) / "run_meta.json").read_text()) for d in args.runs]
    write_run_meta(run_dir, metas[0]["config"], None,
                   extra={"runs": [str(d) for d in args.runs], "args": vars(args)})
    results, lines = {"step": args.step, "runs": [str(d) for d in args.runs], "seeds": {}}, []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    for d, meta in zip(args.runs, metas):
        cfg, sp, tp, *_ = load_train_config(meta["config"])
        seed = int(meta["seed"])
        model = build_model(cfg, seed)
        pfc = make_pfc(model, seed)
        ck = Path(d) / "checkpoints" / f"step{args.step:06d}.pt"
        load_params(ck, model, pfc)
        model.eval()
        pfc.eval()
        res = results["seeds"][seed] = {"run": str(d), "checkpoint": str(ck), "by_L": {}}
        for L in args.lengths:
            r = res["by_L"][L] = run_condition(model, pfc, sp, tp, seed, L, args.n)
            rc, pr, sy = r["recall"], r["probe"], r["stay"]
            say(f"seed {seed} L={L:2d}: acc {r['acc']:.3f}; walk complete {r['complete']:.2f} (back "
                f"{r['direction_back']:.2f}, forward {r['direction_forward']:.2f}), acc there {r['acc_complete']:.3f} "
                f"(Y on the stretch {r['acc_complete_y_on']:.3f}, not {r['acc_complete_y_off']:.3f}), elsewhere "
                f"{r['acc_incomplete']:.3f}")
            say(f"    recall on {rc['walk_steps']} walk steps: right {rc['recall_right']:.3f}, at Y's slot "
                f"{rc['recall_right_at_y']:.3f}, decodes to Y elsewhere {rc['recall_is_y_elsewhere']:.3f}; cue on walk "
                f"steps: Y {rc['cue_y']:.2f}, X {rc['cue_x']:.2f}; mismatch n at Y {rc['n_at_y_mean']:.3f} vs "
                f"elsewhere {rc['n_elsewhere_mean']:.3f}, AUC (low at Y) {rc['n_auc_y_low']:.2f}")
            say(f"    complete walks (n {pr['n']}, PFC reads the last slot at step {r['t_c_mean']:.1f} of "
                f"{r['T_q']}): answer head right after the walk {pr['head_after_walk']:.3f}, at the last step "
                f"{pr['head_last_step']:.3f}; probe on z after the walk {pr['after_walk']:.3f}, at the last step "
                f"{pr['last_step']:.3f}")
            say(f"    stay after the walk: acc {sy['acc_complete']:.3f} -> {sy['acc_complete_stay']:.3f} "
                f"(+{sy['flipped_to_right']} / -{sy['flipped_to_wrong']}), same path until t_c "
                f"{sy['same_path_until_t_c']}")
            cy, cyr, cyp = r["cue_y"], r["cue_y"]["recall"], r["cue_y"]["probe"]
            say(f"    cue Y on the walk: acc {cy['acc']:.3f}, walk complete {cy['complete']:.2f}, acc there "
                f"{cy['acc_complete']:.3f}; mismatch n at Y {cyr['n_at_y_mean']:.3f} vs elsewhere "
                f"{cyr['n_elsewhere_mean']:.3f}, AUC {cyr['n_auc_y_low']:.2f}; probe on z after the walk "
                f"{cyp['after_walk']:.3f}, at the last step {cyp['last_step']:.3f} (n {cyp['n']})")
    (run_dir / "results.json").write_text(json.dumps(results, indent=1, default=jsonable))
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"results in {run_dir}")


if __name__ == "__main__":
    main()
