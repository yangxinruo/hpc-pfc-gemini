"""M2b diagnostic: why trained PFCs do not name test objects (80-99). No training; reads checkpoints/final.pt.

1. A1, L = 2, D = 0, 128 episodes on training and on test objects: per-answer accuracy, rank of the target among the
   103 classes, mean logits of the target and of the two object sets, and where the wrong object answers go
   (a training object, a test object, or another class).
2. Linear copy ceiling: answer logits E M E[o] for x_rec = E[o] (clean output on a correct recall), top-1 over all
   103 classes, with M = identity, a random rank-d_read projection, and the projection onto the row space of the
   learned R_r; plus the fraction of |E[o]|^2 inside that row space for training and test objects.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2b_items_diag --runs <run dir> [<run dir> ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.tasks.m2_train import load_params, load_train_config
from hpcpfc_lab.tasks.mixed import merge
from hpcpfc_lab.tasks.rollout import rollout
from hpcpfc_lab.tasks.seq import make_batch, make_rng
from hpcpfc_lab.tasks.train import make_pfc

DIAG_KEY = 77   # SeedSequence spawn key of the episodes (disjoint from training 40, evaluation 41, final 42)


def answer_stats(model, pfc, sp, items: str, seed: int, n: int = 128) -> dict:
    cfg = model.cfg
    b = make_batch("A1", 2, 0, n, make_rng(seed, DIAG_KEY), cfg.n_items, model.mec.grid.side, sp.regions["train"],
                   sp.item_sets[items], sp.query_slack)
    mb = merge([b], None, sp.k_scale)
    with torch.no_grad():
        ro = rollout(model, pfc, mb, labels=True)
    t, bb = np.nonzero((mb.target >= 0) & mb.valid)
    tgt, pred = mb.target[t, bb], ro.pred[t, bb]
    y = ro.y[t, bb].numpy()
    n_cls = model.cortex.E.shape[0]
    logit_tgt = y[np.arange(len(t)), tgt]
    rank = (y[:, :n_cls] > logit_tgt[:, None]).sum(1)
    obj = tgt < cfg.n_items
    lo_tr, hi_tr = sp.item_sets["train"]
    lo_te, hi_te = sp.item_sets["test"]
    wrong = obj & (pred != tgt)
    p_wrong = pred[wrong]
    return {"answer_acc": float(np.mean(pred == tgt)), "object_acc": float(np.mean(pred[obj] == tgt[obj])),
            "wrong_to_train": float(np.mean((p_wrong >= lo_tr) & (p_wrong < hi_tr))) if wrong.any() else 0.0,
            "wrong_to_test": float(np.mean((p_wrong >= lo_te) & (p_wrong < hi_te))) if wrong.any() else 0.0,
            "object_target_rank_median": float(np.median(rank[obj])),
            "logit_target": float(logit_tgt[obj].mean()),
            "logit_train_objects": float(y[:, lo_tr:hi_tr].mean()), "logit_test_objects": float(y[:, lo_te:hi_te].mean())}


def copy_ceiling(model, pfc, sp, seed: int) -> dict:
    E = model.cortex.E.detach().double().numpy()
    n_s = E.shape[1]
    tr = np.arange(*sp.item_sets["train"])
    te = np.arange(*sp.item_sets["test"])

    def top1(M, rows):
        return float(np.mean((E[rows] @ M @ E.T).argmax(1) == rows))

    def norm_frac(P, rows):
        return float(np.mean(np.sum((E[rows] @ P) * E[rows], 1) / np.sum(E[rows] ** 2, 1)))

    Rr = pfc.R_r.weight.detach().double().numpy()
    d = Rr.shape[0]
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n_s, d)))
    _, _, Vt = np.linalg.svd(Rr, full_matrices=False)
    mats = {"identity": np.eye(n_s), f"random rank-{d} projection": Q @ Q.T, "learned R_r row space": Vt.T @ Vt}
    out = {name: {"train": top1(M, tr), "test": top1(M, te)} for name, M in mats.items()}
    out["norm_fraction_in_R_r_rows"] = {"train": norm_frac(Vt.T @ Vt, tr), "test": norm_frac(Vt.T @ Vt, te),
                                        "chance": d / n_s}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    for d in map(Path, args.runs):
        meta = json.loads((d / "run_meta.json").read_text())
        seed = int(meta["seed"])
        cfg, sp, *_ = load_train_config(meta["config"])
        model = build_model(cfg, seed)
        pfc = make_pfc(model, seed)
        load_params(d / "checkpoints" / "final.pt", model, pfc)
        print(f"== {d.name} (seed {seed})")
        for items in ("train", "test"):
            s = answer_stats(model, pfc, sp, items, seed)
            print(f"  A1 L=2 {items} objects: answer acc {s['answer_acc']:.3f}, object answers {s['object_acc']:.3f}, "
                  f"median target rank {s['object_target_rank_median']:.0f}; mean logit: target "
                  f"{s['logit_target']:.2f}, train objects {s['logit_train_objects']:.2f}, "
                  f"test objects {s['logit_test_objects']:.2f}; wrong object answers -> training object "
                  f"{s['wrong_to_train']:.2f}, test object {s['wrong_to_test']:.2f}")
        c = copy_ceiling(model, pfc, sp, seed)
        for name in list(c)[:-1]:
            print(f"  linear copy, {name}: top-1 train {c[name]['train']:.2f}, test {c[name]['test']:.2f}")
        f = c["norm_fraction_in_R_r_rows"]
        print(f"  |E[o]|^2 fraction in the R_r row space: train {f['train']:.2f}, test {f['test']:.2f} "
              f"(chance {f['chance']:.2f})")


if __name__ == "__main__":
    main()
