"""Diagnostics for the multi-step controller (level 2A, PLAN.md step 5).

Reads a trained run's checkpoint.pt and, evaluating on held-out data rebuilt from
the run's own eval seed, produces the level-2 diagnostic surface:

  1. accuracy(k, phi): free-rollout accuracy for k = 1..K_MAX_EVAL under each
     feedback map F0/F1/F2. Because teacher forcing bypasses phi during training,
     one trained model can be read out under all three -- this is the *trained*
     analogue of the sanity-check ceiling table. k is never an input, so k > the
     trained horizon is genuine extrapolation (just unroll more steps).
  2. [K x T] trajectory grids: I_t (does step t decode z_{t+1}?) and A_t (does
     attention peak on pos(z_t)?). A clean diagonal band = the model walks the map.
  3. Controls C1 (shuffle memory), C2 (zero hidden), C3 (cut feedback), per k.
     C2 is the key one: every_step should survive (recurrence idle), step0_only
     should break (rule lost) -- the empirical "does recurrence carry weight" test.
  4. Off-manifold check: cos(node_emb_t, nearest E) per step under each phi. F0
     free feedback can drift off the item manifold; F1/F2 stay pinned to it.

Results are written back into the same run directory (diagnostics.json + .txt),
so a run stays self-contained, exactly like scripts/diagnose.py.

Run: .venv/bin/python -m scripts.diagnose_k results/<run>/ [--k-max-eval 6]
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from src.memory import make_memory
from src.model_k import (
    PHIS,
    ControllerKConfig,
    MultiStepController,
    gather_final_logits,
)
from src.task import RULE_SUCC, make_rng
from src.task_k import make_batch_k

EVAL_SIZE = 2000


def load_model(run_dir: Path, phi: str | None = None, k_max: int | None = None) -> MultiStepController:
    """Rebuild the trained model, optionally overriding phi and k_max for eval.

    The state_dict depends on neither phi nor k_max (both are config ints, not
    parameters), so the same weights can be read out under any feedback map and
    unrolled for any number of steps -- that is what makes k-extrapolation and the
    F0/F1/F2 comparison a matter of re-reading one trained model.
    """
    loaded = torch.load(run_dir / "checkpoint.pt", weights_only=True)
    cfg = ControllerKConfig(**loaded["config"])
    cfg = replace(cfg, phi=phi or cfg.phi, k_max=k_max or cfg.k_max)
    model = MultiStepController(cfg, torch.zeros(cfg.n, cfg.d))
    model.load_state_dict(loaded["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _fixed_k_batch(model, k, eval_seed):
    """A held-out fixed-k batch plus its memory, built from the RESTORED table."""
    cfg = model.cfg
    batch = make_batch_k(cfg.n, cfg.l, EVAL_SIZE, make_rng(eval_seed), k=k)
    keys, values = make_memory(batch.sequences, model.item_emb)
    return batch, keys, values


@torch.no_grad()
def _accuracy(model, batch, keys, values, **fwd) -> float:
    out = model(batch.items, batch.rules, keys, values, **fwd)
    pred = gather_final_logits(out.logits, batch.ks).argmax(-1)
    return (pred == batch.answers).float().mean().item()


@torch.no_grad()
def accuracy_k_phi(run_dir, eval_seed, ks) -> dict:
    """Free-rollout accuracy for every (phi, k). k > trained horizon = extrapolation."""
    table = {}
    for phi in PHIS:
        model = load_model(run_dir, phi=phi, k_max=max(ks))
        table[phi] = {}
        for k in ks:
            batch, keys, values = _fixed_k_batch(model, k, eval_seed)
            table[phi][k] = _accuracy(model, batch, keys, values)
    return table


@torch.no_grad()
def trajectory_grids(run_dir, eval_seed, ks, phi) -> dict:
    """[k][t] grids of I_t (decode z_{t+1}) and A_t (attention peak on z_t)."""
    model = load_model(run_dir, phi=phi, k_max=max(ks))
    grid_I, grid_A = {}, {}
    for k in ks:
        batch, keys, values = _fixed_k_batch(model, k, eval_seed)
        out = model(batch.items, batch.rules, keys, values)
        sign = torch.where(batch.rules == RULE_SUCC, 1, -1)
        I_row, A_row = [], []
        for t in range(k):
            I_row.append((out.logits[:, t].argmax(-1) == batch.hop_items[:, t + 1]).float().mean().item())
            A_row.append((out.attn[:, t].argmax(-1) == batch.item_pos + sign * t).float().mean().item())
        grid_I[k], grid_A[k] = I_row, A_row
    return {"phi": phi, "I_t": grid_I, "A_t": grid_A}


@torch.no_grad()
def controls(run_dir, eval_seed, ks) -> dict:
    """C1 shuffle memory, C2 zero hidden, C3 cut feedback -- per k.

    Run under F2 (hard, on-manifold feedback) on purpose: it makes `normal` ~100%
    at every k, so C2's drop isolates the recurrence's contribution rather than
    being confounded by F0's off-manifold drift. That is the clean "is recurrence
    load-bearing" test -- every_step should barely move, step0_only should break.
    """
    model = load_model(run_dir, phi="F2", k_max=max(ks))
    res = {}
    for k in ks:
        batch, keys, values = _fixed_k_batch(model, k, eval_seed)
        # C1: give each trial a different trial's memory. Content matching should fail.
        shuf_keys, shuf_values = keys.roll(1, dims=0), values.roll(1, dims=0)
        res[k] = {
            "normal": _accuracy(model, batch, keys, values),
            "C1_shuffle_memory": _accuracy(model, batch, shuf_keys, shuf_values),
            "C2_zero_hidden": _accuracy(model, batch, keys, values, zero_hidden=True),
            "C3_cut_feedback": _accuracy(model, batch, keys, values, cut_feedback=True),
        }
    return res


@torch.no_grad()
def off_manifold(run_dir, eval_seed, k_probe) -> dict:
    """Per-step cos(node_emb_t, nearest E) under each phi. F0 may drift off; F1/F2 pinned."""
    res = {}
    for phi in PHIS:
        model = load_model(run_dir, phi=phi, k_max=k_probe)
        batch, keys, values = _fixed_k_batch(model, k_probe, eval_seed)
        out = model(batch.items, batch.rules, keys, values)
        E = model.item_emb
        En = E / E.norm(dim=-1, keepdim=True)
        cos_t = []
        for t in range(out.node_emb.shape[1]):
            v = out.node_emb[:, t]
            vn = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            cos_t.append((vn @ En.T).max(-1).values.mean().item())
        res[phi] = cos_t
    return res


def run_diagnostics(run_dir: Path, eval_seed: int, ks: tuple) -> dict:
    trained_phi = ControllerKConfig(
        **torch.load(run_dir / "checkpoint.pt", weights_only=True)["config"]
    ).phi
    return {
        "ks_evaluated": list(ks),
        "trained_phi": trained_phi,
        "chance": 1.0 / load_model(run_dir).cfg.n,
        "accuracy_k_phi": accuracy_k_phi(run_dir, eval_seed, ks),
        "trajectory_F0": trajectory_grids(run_dir, eval_seed, ks, "F0"),
        "trajectory_F2": trajectory_grids(run_dir, eval_seed, ks, "F2"),
        "controls": controls(run_dir, eval_seed, ks),
        "off_manifold": off_manifold(run_dir, eval_seed, k_probe=max(ks)),
    }


def _fmt_row(label, cells, width=9):
    return f"  {label:<16s}" + "".join(f"{c:{width}.3%}" for c in cells)


def save_diagnostics(run_dir: Path, res: dict) -> None:
    (run_dir / "diagnostics.json").write_text(json.dumps(res, indent=2))

    ks = res["ks_evaluated"]
    lines = [f"diagnostics for {run_dir.name}",
             f"trained_phi={res['trained_phi']}  chance={res['chance']:.3f}  "
             f"eval k={ks}  (k beyond trained horizon = extrapolation)", ""]

    lines.append("[1] free-rollout accuracy(k, phi):")
    lines.append("  " + " " * 16 + "".join(f"{'k=' + str(k):>9s}" for k in ks))
    for phi in PHIS:
        lines.append(_fmt_row(phi, [res["accuracy_k_phi"][phi][k] for k in ks]))

    for key in ("trajectory_F0", "trajectory_F2"):
        tr = res[key]
        lines.append(f"\n[2] {key}: I_t (decode z_t+1) then A_t (attn peak on z_t), rows=k:")
        for grid_name in ("I_t", "A_t"):
            lines.append(f"  {grid_name}:")
            for k in ks:
                row = tr[grid_name][str(k)] if str(k) in tr[grid_name] else tr[grid_name][k]
                lines.append("    k=%d  " % k + " ".join(f"{x:6.2%}" for x in row))

    lines.append("\n[3] controls (accuracy per k; C1->chance, C2 tests recurrence, C3 breaks k>=2):")
    ctrl = res["controls"]
    for name in ("normal", "C1_shuffle_memory", "C2_zero_hidden", "C3_cut_feedback"):
        cells = [ctrl[str(k)][name] if str(k) in ctrl else ctrl[k][name] for k in ks]
        lines.append(_fmt_row(name, cells))

    lines.append("\n[4] off-manifold cos(node_emb_t, nearest E) per step (t=0 is E[z_0]=1.0):")
    for phi in PHIS:
        lines.append(_fmt_row(phi, res["off_manifold"][phi]))

    (run_dir / "diagnostics.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Diagnose a trained level-2 run.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--k-max-eval", type=int, default=6)
    args = ap.parse_args()
    if not (args.run_dir / "checkpoint.pt").exists():
        sys.exit(f"no checkpoint.pt in {args.run_dir}")

    config = json.loads((args.run_dir / "config.json").read_text())
    eval_seed = config["seeds"]["eval"]
    ks = tuple(range(1, args.k_max_eval + 1))
    res = run_diagnostics(args.run_dir, eval_seed, ks)
    save_diagnostics(args.run_dir, res)


if __name__ == "__main__":
    main()
