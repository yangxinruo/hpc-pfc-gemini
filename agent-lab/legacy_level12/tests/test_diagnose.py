"""Tests for scripts/diagnose.py.

The load-bearing test is the checkpoint round-trip: a model saved to disk and
loaded back must be bit-identical, or every diagnostic runs on the wrong weights.
The integration test then confirms the ablation actually reveals the separation
it is supposed to -- and would have caught the empty-slice `d:0` bug.
"""

import dataclasses
import json

import pytest
import torch

from scripts.diagnose import load_model, run_diagnostics, save_diagnostics
from src.memory import make_memory
from src.model import Controller, ControllerConfig
from src.task import make_batch, make_rng


def _tiny_cfg() -> ControllerConfig:
    return ControllerConfig(n=6, l=3, d=16, d_rule=16, h=32, readout="tied")


def _save_checkpoint(run_dir, model, cfg) -> None:
    """Mirror what scripts.train.save_run writes, minus the rest of the record."""
    torch.save(
        {"state_dict": model.state_dict(), "config": dataclasses.asdict(cfg)},
        run_dir / "checkpoint.pt",
    )


def test_load_model_restores_the_saved_model(tmp_path):
    cfg = _tiny_cfg()
    emb = torch.randn(cfg.n, cfg.d, generator=make_rng(0))
    model = Controller(cfg, emb)
    _save_checkpoint(tmp_path, model, cfg)

    restored = load_model(tmp_path)
    assert torch.equal(restored.item_emb, emb), "the frozen table E must come back exactly"

    batch = make_batch(cfg.n, cfg.l, 8, make_rng(1))
    keys, values = make_memory(batch.sequences, emb)
    with torch.no_grad():
        original = model(batch.items, batch.rules, keys, values).logits
        loaded = restored(batch.items, batch.rules, keys, values).logits
    assert torch.equal(original, loaded), "restored model must compute identical logits"


def test_run_diagnostics_structure_and_ranges(tmp_path):
    cfg = _tiny_cfg()
    emb = torch.randn(cfg.n, cfg.d, generator=make_rng(0))
    model = Controller(cfg, emb)
    model.eval()

    res = run_diagnostics(model, eval_seed=123, eval_size=256)

    assert set(res) == {"attention", "additive", "ablation", "chance"}
    assert res["chance"] == pytest.approx(1 / cfg.n)
    assert -1.0 <= res["attention"]["cos_mean"] <= 1.0
    assert 0.0 <= res["attention"]["peak_hit"] <= 1.0
    assert 0.0 <= res["attention"]["peak_val"] <= 1.0
    assert set(res["ablation"]) == {"None", "pred", "succ"}
    for acc in res["ablation"].values():
        assert 0.0 <= acc["succ_acc"] <= 1.0
        assert 0.0 <= acc["pred_acc"] <= 1.0


def test_save_diagnostics_writes_both_files(tmp_path):
    cfg = _tiny_cfg()
    model = Controller(cfg, torch.randn(cfg.n, cfg.d, generator=make_rng(0)))
    model.eval()
    res = run_diagnostics(model, eval_seed=123, eval_size=256)

    save_diagnostics(tmp_path, res)

    assert (tmp_path / "diagnostics.json").exists()
    assert (tmp_path / "diagnostics.txt").exists()
    reloaded = json.loads((tmp_path / "diagnostics.json").read_text())
    assert reloaded["ablation"]["None"] == res["ablation"]["None"]


def test_ablation_reveals_clean_separation_after_training(tmp_path):
    """Integration: train a tiny model, then the ablation must show the diagonal
    collapse. Zeroing the succ half kills succ accuracy while pred survives, and
    vice versa. This is what makes the ablation a meaningful causal test.
    """
    cfg = _tiny_cfg()
    emb = torch.randn(cfg.n, cfg.d, generator=make_rng(0))
    model = Controller(cfg, emb)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    gen = make_rng(0)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(400):
        batch = make_batch(cfg.n, cfg.l, 64, gen)
        keys, values = make_memory(batch.sequences, emb)
        loss = loss_fn(model(batch.items, batch.rules, keys, values).logits, batch.answers)
        opt.zero_grad()
        loss.backward()
        opt.step()

    ab = run_diagnostics(model, eval_seed=999, eval_size=1000)["ablation"]
    assert ab["None"]["succ_acc"] > 0.9 and ab["None"]["pred_acc"] > 0.9, "must learn first"
    # Zero the succ half -> succ collapses, pred untouched.
    assert ab["succ"]["succ_acc"] < 0.3
    assert ab["succ"]["pred_acc"] > 0.9
    # Zero the pred half -> pred collapses, succ untouched.
    assert ab["pred"]["pred_acc"] < 0.3
    assert ab["pred"]["succ_acc"] > 0.9
