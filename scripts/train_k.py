"""End-to-end training for the multi-step controller (level 2A, PLAN.md step 4).

The controller unrolls k_max steps, queries the frozen ground-truth memory each
step through the same `attend` level 1 used, and is supervised ONLY on the final
step (a batch mixes k by running k_max steps and gathering each row's step k-1).
The sequence never enters the controller -- only the query (item, rule) does.

Hyperparameters live at the top as defaults; the sweep axes (feedback map phi,
embedding dim d, rule schedule, horizon set) are overridable on the CLI so the
d=32-primary / d=16-stress and F0/F1/F2 comparisons are one command each. Every
run archives a self-contained, reproducible record to results/<stamp>_<tag>/,
identical in format to scripts/train.py.

Run:
  .venv/bin/python -m scripts.train_k                        # primary: d=32 F0 mixed k{1,2,3}
  .venv/bin/python -m scripts.train_k --k 2                  # 2A-1 milestone: fixed k=2
  .venv/bin/python -m scripts.train_k --phi F1 --d 16        # stress regime, F1
  .venv/bin/python -m scripts.train_k --rule-schedule step0_only
"""

import argparse
import csv
import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from src.memory import make_memory  # noqa: E402
from src.model_k import ControllerKConfig, MultiStepController, gather_final_logits  # noqa: E402
from src.task import make_rng  # noqa: E402
from src.task_k import make_batch_k  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

# --- Hyperparameters: defaults live here; sweep axes are overridable on the CLI. ---
N = 20
L = 10
LR = 1e-3
N_STEPS = 2000
BATCH_SIZE = 128
LOG_EVERY = 100
EVAL_SIZE = 4000
SEED = 0          # model init + the frozen table E (global RNG)
DATA_SEED = 0     # training data stream (isolated generator)
EVAL_SEED = 9999  # held-out eval stream (isolated generator)


def parse_args():
    p = argparse.ArgumentParser(description="Train the level-2 multi-step controller.")
    p.add_argument("--d", type=int, default=32, help="item embedding dim (32 primary, 16 stress)")
    p.add_argument("--phi", choices=("F0", "F1", "F2"), default="F0", help="feedback map")
    p.add_argument("--tau", type=float, default=1.0, help="temperature for F1 / F2")
    p.add_argument("--rule-schedule", choices=("every_step", "step0_only"),
                   default="every_step")
    p.add_argument("--k", type=int, default=None, help="fixed horizon; omit to use --k-choices")
    p.add_argument("--k-choices", type=str, default="1,2,3",
                   help="comma-separated horizons to mix (ignored if --k is set)")
    p.add_argument("--steps", type=int, default=N_STEPS)
    p.add_argument("--lr", type=float, default=LR)
    # Diagnostic-ladder arms (PLAN.md step 4c): localize a final-only failure.
    p.add_argument("--aux-weight", type=float, default=0.0,
                   help="intermediate supervision weight lambda (0 = final-only)")
    p.add_argument("--teacher-forcing", action="store_true",
                   help="feed true z_t during training; eval stays free-rollout")
    return p.parse_args()


def resolve_horizons(args) -> tuple[int | None, tuple[int, ...] | None, tuple[int, ...], int]:
    """Return (k_fixed, k_choices, ks_sorted, k_max) from the CLI horizon spec."""
    if args.k is not None:
        return args.k, None, (args.k,), args.k
    choices = tuple(int(x) for x in args.k_choices.split(","))
    return None, choices, tuple(sorted(set(choices))), max(choices)


def git_provenance() -> dict:
    """Best-effort git commit + dirty flag; None if git is unavailable."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        ).strip() != ""
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def aux_loss(logits: torch.Tensor, hop_items: torch.Tensor, ks: torch.Tensor) -> torch.Tensor:
    """Intermediate supervision: mean CE(logits_t, z_{t+1}) over valid steps t < k.

    A diagnostic control, not the default: it forces each step to decode the true
    intermediate node, so a clean trajectory afterwards is trained-in, not emergent.
    """
    B, T, Nn = logits.shape
    targets = hop_items[:, 1:1 + T]                              # [B, T] = z_1..z_T
    valid = (torch.arange(T) < ks.unsqueeze(1))                  # [B, T], True where t < k
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(B * T, Nn), targets.clamp(min=0).reshape(B * T), reduction="none"
    ).reshape(B, T)
    return (ce * valid).sum() / valid.sum().clamp(min=1)


def build(cfg: ControllerKConfig) -> tuple[MultiStepController, torch.Tensor]:
    """The frozen shared table E and the controller that holds it."""
    torch.manual_seed(SEED)
    embeddings = torch.randn(cfg.n, cfg.d)  # frozen; becomes a buffer inside the model
    model = MultiStepController(cfg, embeddings)
    return model, embeddings


def held_out_accuracy(model, batch, keys, values, ks_sorted) -> tuple[float, dict]:
    """Overall and per-k held-out accuracy. Toggles eval()/train() around no_grad."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model(batch.items, batch.rules, keys, values)
        pred = gather_final_logits(out.logits, batch.ks).argmax(-1)
        correct = pred == batch.answers
        overall = correct.float().mean().item()
        per_k = {}
        for k in ks_sorted:
            m = batch.ks == k
            per_k[k] = correct[m].float().mean().item() if m.any() else float("nan")
    if was_training:
        model.train()
    return overall, per_k


def train(cfg, k_fixed, k_choices, ks_sorted, n_steps, lr, aux_weight, teacher_forcing):
    model, embeddings = build(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    data_gen = make_rng(DATA_SEED)
    eval_batch = make_batch_k(cfg.n, cfg.l, EVAL_SIZE, make_rng(EVAL_SEED),
                              k=k_fixed, k_choices=k_choices)
    eval_keys, eval_values = make_memory(eval_batch.sequences, embeddings)

    metrics = []
    for step in range(n_steps):
        batch = make_batch_k(cfg.n, cfg.l, BATCH_SIZE, data_gen, k=k_fixed, k_choices=k_choices)
        keys, values = make_memory(batch.sequences, embeddings)
        # Teacher forcing feeds the true z_t during training only; eval below is
        # always free-rollout, so the two arms isolate credit assignment from feedback.
        teacher_next = batch.hop_items[:, 1:] if teacher_forcing else None
        out = model(batch.items, batch.rules, keys, values, teacher_next=teacher_next)
        final_logits = gather_final_logits(out.logits, batch.ks)
        loss = loss_fn(final_logits, batch.answers)
        if aux_weight > 0:
            loss = loss + aux_weight * aux_loss(out.logits, batch.hop_items, batch.ks)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % LOG_EVERY == 0 or step == n_steps - 1:
            train_acc = (final_logits.argmax(-1) == batch.answers).float().mean().item()
            eval_acc, per_k = held_out_accuracy(model, eval_batch, eval_keys, eval_values, ks_sorted)
            row = {"step": step, "loss": loss.item(), "train_acc": train_acc, "eval_acc": eval_acc}
            row.update({f"eval_acc_k{k}": per_k[k] for k in ks_sorted})
            metrics.append(row)
            per_k_str = "  ".join(f"k{k}={per_k[k]:.3f}" for k in ks_sorted)
            print(f"step {step:5d}  loss {loss.item():.4f}  "
                  f"eval {eval_acc:.4f}  ({per_k_str})")

    return model, metrics, ks_sorted


def save_run(model, metrics, cfg, args, k_fixed, k_choices, ks_sorted) -> Path:
    """Write a self-contained, reproducible record. Returns the run directory."""
    kdesc = str(k_fixed) if k_fixed is not None else "".join(str(k) for k in ks_sorted)
    ladder = ""  # mark the diagnostic-ladder arm in the run name, if any
    if args.aux_weight > 0:
        ladder += f"_aux{args.aux_weight:g}"
    if args.teacher_forcing:
        ladder += "_tf"
    tag = f"n{cfg.n}l{cfg.l}d{cfg.d}k{kdesc}_{cfg.phi}_{cfg.rule_schedule}{ladder}"
    run_dir = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}"
    suffix = 1
    while run_dir.exists():  # never clobber an existing run
        suffix += 1
        run_dir = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}_{suffix}"
    run_dir.mkdir(parents=True)

    # checkpoint: plain-dict config (torch.load(weights_only=True) safe) + state_dict;
    # the frozen table E rides along as a registered buffer.
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(cfg)},
        run_dir / "checkpoint.pt",
    )

    config = {
        "controller": asdict(cfg),
        "lr": args.lr, "n_steps": args.steps, "batch_size": BATCH_SIZE, "eval_size": EVAL_SIZE,
        # data-side horizon spec is not in ControllerKConfig; diagnose_k needs it
        # to rebuild the same eval batch.
        "data": {"k": k_fixed, "k_choices": list(k_choices) if k_choices else None,
                 "ks_sorted": list(ks_sorted)},
        "supervision": {"aux_weight": args.aux_weight, "teacher_forcing": args.teacher_forcing},
        "seeds": {"model": SEED, "data": DATA_SEED, "eval": EVAL_SEED},
        "torch": torch.__version__,
        "git": git_provenance(),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    fieldnames = ["step", "loss", "train_acc", "eval_acc"] + [f"eval_acc_k{k}" for k in ks_sorted]
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)

    steps = [m["step"] for m in metrics]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(steps, [m["loss"] for m in metrics])
    ax_loss.set(xlabel="step", ylabel="loss", title=f"loss  ({tag})")
    ax_acc.plot(steps, [m["eval_acc"] for m in metrics], label="held-out", linewidth=2)
    for k in ks_sorted:
        ax_acc.plot(steps, [m[f"eval_acc_k{k}"] for m in metrics], alpha=0.6, label=f"k={k}")
    ax_acc.set(xlabel="step", ylabel="accuracy", ylim=(0, 1.05), title="held-out accuracy")
    ax_acc.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=150)
    plt.close(fig)

    final = metrics[-1]
    git = config["git"]
    dirty = "  (DIRTY TREE -- commit does not fully capture this run)" if git["dirty"] else ""
    per_k_str = "  ".join(f"k{k}={final[f'eval_acc_k{k}']:.4f}" for k in ks_sorted)
    (run_dir / "summary.txt").write_text(
        f"final  eval_acc={final['eval_acc']:.4f}  ({per_k_str})  "
        f"loss={final['loss']:.4f}  at step {final['step']}\n"
        f"config  {tag}  lr={args.lr}  steps={args.steps}  batch={BATCH_SIZE}  tau={cfg.tau}\n"
        f"git     {git['commit']}{dirty}\n"
    )
    return run_dir


def main():
    args = parse_args()
    k_fixed, k_choices, ks_sorted, k_max = resolve_horizons(args)
    cfg = ControllerKConfig(
        n=N, l=L, d=args.d, d_rule=args.d, h=64, k_max=k_max,
        rule_schedule=args.rule_schedule, phi=args.phi, tau=args.tau,
    )
    print(f"training  d={cfg.d}  phi={cfg.phi}  rule_schedule={cfg.rule_schedule}  "
          f"k_max={k_max}  horizons={ks_sorted}  steps={args.steps}  "
          f"aux_weight={args.aux_weight}  teacher_forcing={args.teacher_forcing}\n")
    model, metrics, ks_sorted = train(cfg, k_fixed, k_choices, ks_sorted, args.steps, args.lr,
                                      args.aux_weight, args.teacher_forcing)
    run_dir = save_run(model, metrics, cfg, args, k_fixed, k_choices, ks_sorted)

    print(f"\nsaved -> {run_dir.relative_to(REPO_ROOT)}")
    print((run_dir / "summary.txt").read_text())


if __name__ == "__main__":
    main()
