"""Diagnostics for a trained controller (step 5 of PLAN.md).

Loads the checkpoint scripts.train wrote into a run directory, runs the three
level-1 diagnostics on the same held-out data the run was evaluated on, and
writes the numbers back into that same run directory:

    diagnostics.json   machine-readable results of all three checks
    diagnostics.txt    one-glance human-readable summary

The three checks:
  1. Attention alignment -- did the controller learn content-based addressing?
     cos(query, E[item]) and whether attention peaks on the queried item.
  2. Additive separability of the hidden state -- is the rule's effect an
     item-independent displacement? Both the direction consistency AND the
     relative residual norm, because direction alone is ~0.95 even untrained;
     the residual (untrained ~0.33) is the honest measure of what training added.
  3. Value-half ablation -- a causal test that succ queries read only the succ
     half of the retrieved value and pred queries only the pred half.

    .venv/bin/python -m scripts.diagnose results/<run_dir>/
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from src.memory import make_memory
from src.model import Controller, ControllerConfig
from src.task import RULE_PRED, RULE_SUCC, make_batch, make_rng


def load_model(run_dir: Path) -> Controller:
    """Rebuild the trained model from run_dir/checkpoint.pt."""
    loaded = torch.load(run_dir / "checkpoint.pt", weights_only=True)
    cfg = ControllerConfig(**loaded["config"])
    # Construct with a placeholder table; load_state_dict overwrites it with the
    # real (saved) E, so afterwards model.item_emb IS the training table.
    model = Controller(cfg, torch.zeros(cfg.n, cfg.d))
    model.load_state_dict(loaded["state_dict"])
    model.eval()
    return model


def run_diagnostics(model: Controller, eval_seed: int, eval_size: int) -> dict:
    """Run all three diagnostics on a held-out batch. Returns plain floats."""
    cfg = model.cfg
    batch = make_batch(cfg.n, cfg.l, eval_size, make_rng(eval_seed))
    # Memory is built from the RESTORED table, or content matching is meaningless.
    keys, values = make_memory(batch.sequences, model.item_emb)

    with torch.no_grad():
        out = model(batch.items, batch.rules, keys, values)

        # 1. Attention alignment.
        cos = F.cosine_similarity(out.query, model.item_emb[batch.items], dim=-1)
        attention = {
            "cos_mean": cos.mean().item(),
            "cos_min": cos.min().item(),
            "peak_hit": (out.attn.argmax(-1) == batch.item_pos).float().mean().item(),
            "peak_val": out.attn.max(-1).values.mean().item(),
        }

        # 2. Additive separability: is h(item, succ) - h(item, pred) item-independent?
        items = torch.arange(cfg.n)
        succ = torch.full((cfg.n,), RULE_SUCC, dtype=torch.long)
        pred = torch.full((cfg.n,), RULE_PRED, dtype=torch.long)
        h_succ = model.gru_cell(torch.cat([model.item_emb[items], model.rule_emb(succ)], dim=-1))
        h_pred = model.gru_cell(torch.cat([model.item_emb[items], model.rule_emb(pred)], dim=-1))
        delta = h_succ - h_pred                       # [N, h]
        delta_mean = delta.mean(0, keepdim=True)      # [1, h]
        dir_consistency = F.cosine_similarity(delta, delta_mean, dim=-1)  # direction only
        rel_residual = (delta - delta_mean).norm(dim=-1) / delta_mean.norm()  # magnitude-aware
        additive = {
            "dir_consistency_mean": dir_consistency.mean().item(),
            "dir_consistency_min": dir_consistency.min().item(),
            "rel_residual_mean": rel_residual.mean().item(),
            "rel_residual_max": rel_residual.max().item(),
        }

        # 3. Value-half ablation, accuracy split by rule.
        is_succ = batch.rules == RULE_SUCC
        ablation = {}
        for ablate in (None, "pred", "succ"):
            logits = model(batch.items, batch.rules, keys, values, ablate=ablate).logits
            correct = logits.argmax(-1) == batch.answers
            ablation[str(ablate)] = {
                "succ_acc": correct[is_succ].float().mean().item(),
                "pred_acc": correct[~is_succ].float().mean().item(),
            }

    return {
        "attention": attention,
        "additive": additive,
        "ablation": ablation,
        "chance": 1.0 / cfg.n,
    }


def save_diagnostics(run_dir: Path, results: dict) -> None:
    """Write the machine- and human-readable records into run_dir."""
    (run_dir / "diagnostics.json").write_text(json.dumps(results, indent=2))

    a, ad, ab = results["attention"], results["additive"], results["ablation"]
    lines = [
        "1. attention alignment (content-based addressing)",
        f"   cos(q, E[item])   mean {a['cos_mean']:+.3f}  min {a['cos_min']:+.3f}",
        f"   peak on item      {a['peak_hit']:.3f}   peak value {a['peak_val']:.3f}",
        "2. hidden additive separability",
        f"   rule-dir consistency   mean {ad['dir_consistency_mean']:.3f}  "
        f"min {ad['dir_consistency_min']:.3f}   (~0.95 even untrained)",
        f"   relative residual norm mean {ad['rel_residual_mean']:.3f}  "
        f"max {ad['rel_residual_max']:.3f}   (~0.33 untrained; lower = more additive)",
        f"3. value-half ablation   (chance = {results['chance']:.3f})",
        f"   {'ablate':7s} succ_acc  pred_acc",
    ]
    for name, acc in ab.items():
        lines.append(f"   {name:7s} {acc['succ_acc']:.3f}     {acc['pred_acc']:.3f}")
    (run_dir / "diagnostics.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m scripts.diagnose results/<run_dir>/")
    run_dir = Path(sys.argv[1])

    config = json.loads((run_dir / "config.json").read_text())
    model = load_model(run_dir)
    results = run_diagnostics(model, config["seeds"]["eval"], config["eval_size"])
    save_diagnostics(run_dir, results)

    print((run_dir / "diagnostics.txt").read_text())
    print(f"saved to {run_dir / 'diagnostics.json'}")


if __name__ == "__main__":
    main()
