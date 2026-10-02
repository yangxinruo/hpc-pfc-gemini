"""End-to-end training of the controller (step 4 of PLAN.md).

Trains Controller on the predecessor/successor task. The embedding table E is
frozen and shared with make_memory, so the untrained sanity check (step 3) is the
ceiling: training must return the held-out accuracy to ~100%.

Every run writes a self-contained, reproducible record to results/<stamp>_<tag>/:
    config.json   all hyperparameters, the three seeds, torch version, and the
                  git commit plus a `dirty` flag (a dirty tree means the commit
                  does not fully capture the code that ran)
    metrics.csv   step, loss, train_acc, eval_acc
    curves.png    loss and accuracy curves
    summary.txt   one-glance final numbers and provenance

The diagnostics (cos(q, E[item]), hidden additive decomposition, r-half ablation)
and the negative controls are steps 5-6 and are not wired here yet.

    .venv/bin/python -m scripts.train
"""

import csv
import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # a batch script produces files, not windows
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.memory import make_memory
from src.model import Controller, ControllerConfig
from src.task import make_batch, make_rng

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"

# --- Hyperparameters: everything that defines a run lives here, nowhere else. ---
CFG = ControllerConfig(n=20, l=10, d=32, d_rule=32, h=64, readout="tied")
LR = 1e-3
N_STEPS = 500
BATCH_SIZE = 64
LOG_EVERY = 50
EVAL_SIZE = 4000
SEED = 0          # model init + the frozen table E (global RNG)
DATA_SEED = 0     # training data stream (isolated generator)
EVAL_SEED = 9999  # held-out eval stream (isolated generator)


def git_provenance() -> dict:
    """The commit that produced this run, and whether the tree was dirty."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip() != ""
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def build() -> tuple[Controller, torch.Tensor]:
    """The frozen shared table E and the controller that holds it."""
    torch.manual_seed(SEED)
    embeddings = torch.randn(CFG.n, CFG.d)  # frozen; becomes a buffer inside the model
    model = Controller(CFG, embeddings)
    return model, embeddings


def train(model: Controller, embeddings: torch.Tensor) -> list[dict]:
    """Train, logging loss and both train / held-out accuracy every LOG_EVERY steps."""
    data_gen = make_rng(DATA_SEED)
    eval_batch = make_batch(CFG.n, CFG.l, EVAL_SIZE, make_rng(EVAL_SEED))
    eval_keys, eval_values = make_memory(eval_batch.sequences, embeddings)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    def held_out_accuracy() -> float:
        model.eval()
        with torch.no_grad():
            out = model(eval_batch.items, eval_batch.rules, eval_keys, eval_values)
            acc = (out.logits.argmax(-1) == eval_batch.answers).float().mean().item()
        model.train()
        return acc

    metrics = []
    for step in range(N_STEPS):
        batch = make_batch(CFG.n, CFG.l, BATCH_SIZE, data_gen)
        keys, values = make_memory(batch.sequences, embeddings)
        out = model(batch.items, batch.rules, keys, values)
        loss = loss_fn(out.logits, batch.answers)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % LOG_EVERY == 0 or step == N_STEPS - 1:
            train_acc = (out.logits.argmax(-1) == batch.answers).float().mean().item()
            eval_acc = held_out_accuracy()
            metrics.append({"step": step, "loss": loss.item(),
                            "train_acc": train_acc, "eval_acc": eval_acc})
            print(f"step {step:4d}/{N_STEPS}  loss={loss.item():.4f}  "
                  f"train_acc(B={BATCH_SIZE})={train_acc:.3f}  eval_acc={eval_acc:.4f}")
    
    return metrics


def save_run(model: Controller, metrics: list[dict]) -> Path:
    """Write a self-contained, reproducible record. Returns the run directory."""
    tag = f"n{CFG.n}l{CFG.l}d{CFG.d}_{CFG.readout}"
    run_dir = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}"
    suffix = 1
    while run_dir.exists():  # never clobber an existing run
        suffix += 1
        run_dir = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}_{suffix}"
    run_dir.mkdir(parents=True)

    # The trained model itself, so scripts.diagnose can reload it later. The
    # config is a plain dict (asdict), so torch.load(weights_only=True) works and
    # no custom class is pickled. The frozen table E rides along as a buffer.
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(CFG)},
        run_dir / "checkpoint.pt",
    )

    config = {
        "controller": asdict(CFG),
        "lr": LR, "n_steps": N_STEPS, "batch_size": BATCH_SIZE,
        "eval_size": EVAL_SIZE,
        "seeds": {"model": SEED, "data": DATA_SEED, "eval": EVAL_SEED},
        "torch": torch.__version__,
        "git": git_provenance(),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "loss", "train_acc", "eval_acc"])
        writer.writeheader()
        writer.writerows(metrics)

    steps = [m["step"] for m in metrics]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
    ax_loss.plot(steps, [m["loss"] for m in metrics])
    ax_loss.set(xlabel="step", ylabel="loss", title="Training loss")
    ax_acc.plot(steps, [m["eval_acc"] for m in metrics], label="held-out")
    ax_acc.plot(steps, [m["train_acc"] for m in metrics], label="train", alpha=0.5)
    ax_acc.set(xlabel="step", ylabel="accuracy", title="Accuracy", ylim=(0, 1.05))
    ax_acc.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=150)
    plt.close(fig)

    final = metrics[-1]
    git = config["git"]
    dirty = "  (DIRTY TREE -- commit does not fully capture this run)" if git["dirty"] else ""
    (run_dir / "summary.txt").write_text(
        f"final  eval_acc={final['eval_acc']:.4f}  loss={final['loss']:.4f}  "
        f"at step {final['step']}\n"
        f"config  {tag}  lr={LR}  steps={N_STEPS}  batch={BATCH_SIZE}\n"
        f"git     {git['commit']}{dirty}\n"
    )
    return run_dir


def main() -> None:
    model, embeddings = build()
    metrics = train(model, embeddings)
    run_dir = save_run(model, metrics)
    print(f"\nsaved to {run_dir.relative_to(REPO_ROOT)}")
    print((run_dir / "summary.txt").read_text())


if __name__ == "__main__":
    main()
