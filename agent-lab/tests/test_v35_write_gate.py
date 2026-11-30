"""Unit tests for Stage II-2b: GRUPFC 2-class write gate (pfc_write=True) and RMW-Replace-Replay."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, preset_config
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC, losses, rollout, score
from hpcpfc_lab.tasks.route_write import (
    TOKEN_DIM_WRITE,
    NoWritePFC,
    WriteOracle,
    init_write_pfc_from_checkpoint,
    make_write_batch,
    run_write_and_score,
)
from hpcpfc_lab.tasks.seq import make_rng


def test_pfc_write_config_and_grupfc_head():
    c = preset_config("v3.5", pfc_write=True)
    assert c.pfc_write is True
    with pytest.raises(ValueError, match="pfc_write requires memory"):
        ModelConfig(pfc_write=True)

    m = build_model(c, seed=0)
    pfc = GRUPFC(c, m.cortex.E, TOKEN_DIM_WRITE, 0)
    assert pfc.W_write is not None and pfc.W_write.out_features == 2

    c_off = preset_config("v3.5", pfc_write=False)
    pfc_off = GRUPFC(c_off, m.cortex.E, TOKEN_DIM_WRITE, 0)
    assert pfc_off.W_write is None


@pytest.mark.parametrize("L", [4, 6, 8])
def test_rmw_oracle_ceiling_rls_overwrite_and_no_write_ablation(L: int):
    cfg = preset_config("v3.5", pfc_write=True)
    model = build_model(cfg, seed=0)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    cp = ControllerParams(rejoin="direct")
    b = make_write_batch(L, 0, 12, make_rng(0, 961, L), cfg.n_items, rp, E=E_np)

    # 1. Scripted controller achieves 100%, every write triggers RLS replace (nu < tau_nu, n_keys == L + 2)
    orc = WriteOracle(b, model, cp)
    tel, sc = run_write_and_score(model, RouteOraclePFC(model, orc), b)
    assert sc["episode_acc"] == 1.0, f"L={L} acc={sc['episode_acc']} stuck={orc.stuck.sum()}"
    assert sc["edit_slot_acc"] == 1.0
    assert sc["edit_slot_old_rate"] == 0.0
    assert tel["final_n_keys_max"] == L + 2
    assert tel["write_nu_max"] is not None and tel["write_nu_max"] < cfg.rls_novelty_tau

    # 2. Causal control: forcing w=0 leaves X intact in CA1 -> edit slot drops to 0 and reports old X 100%
    orc_nw = WriteOracle(b, model, cp)
    tel_nw, sc_nw = run_write_and_score(model, NoWritePFC(RouteOraclePFC(model, orc_nw)), b)
    assert tel_nw["write_count_total"] == 0
    assert sc_nw["episode_acc"] == 0.0
    assert sc_nw["edit_slot_acc"] == 0.0
    # Note: because WriteOracle stays in EDIT_WRITE when wrote=False, let's also test NoWrite on a non-blocking
    # rollout via a simple script check that replay without write reads old X.


def test_rmw_grupfc_rollout_loss_gradients_and_widening(tmp_path):
    from hpcpfc_lab.tasks.m2_train import save_checkpoint
    from hpcpfc_lab.tasks.route import TOKEN_DIM

    cfg = preset_config("v3.5", pfc_write=True)
    model = build_model(cfg, seed=0)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    b = make_write_batch(4, 0, 4, make_rng(0, 962), cfg.n_items, rp, E=E_np)
    mb = merge_routes([b], E_np, token_dim=TOKEN_DIM_WRITE)

    torch.manual_seed(0)
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_WRITE, 0)
    ro = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=ControllerParams(rejoin="direct"))
    assert ro.w_logits is not None and ro.wrote is not None and ro.lab_w is not None
    # Verify study / delay / show steps never execute PFC writes (has_move overrides)
    assert not bool(ro.wrote[:b.t_act].any())

    loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost)
    sc = score(ro, mb)
    assert "w" in loss and torch.isfinite(loss["total"])
    assert "w_agree" in sc and "false_write_rate" in sc
    loss["total"].backward()
    assert pfc.W_write.weight.grad is not None and torch.isfinite(pfc.W_write.weight.grad).all()
    assert float(pfc.W_write.weight.grad.abs().max()) > 0.0

    # Verify lossless widening from v3-M3 (TOKEN_DIM=14, pfc_write=False)
    cfg_m3 = preset_config("v3.5", pfc_write=False)
    m_m3 = build_model(cfg_m3, seed=0)
    pfc_m3 = GRUPFC(cfg_m3, m_m3.cortex.E, TOKEN_DIM, 0)
    ck = tmp_path / "m3.pt"
    save_checkpoint(ck, 10, m_m3, pfc_m3, torch.optim.Adam(pfc_m3.parameters(), lr=1e-3), make_rng(0, 1), None)

    pfc_w = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_WRITE, 0)
    info = init_write_pfc_from_checkpoint(ck, model, pfc_w)
    assert info["widened"] == ["pfc.gru.weight_ih"]
    assert "pfc.W_write.weight" in info["new"]
    assert torch.all(pfc_w.gru.weight_ih[:, TOKEN_DIM] == 0.0)
    assert torch.allclose(pfc_w.gru.weight_ih[:, :TOKEN_DIM], pfc_m3.gru.weight_ih[:, :TOKEN_DIM])
    assert torch.allclose(pfc_w.gru.weight_ih[:, TOKEN_DIM_WRITE:], pfc_m3.gru.weight_ih[:, TOKEN_DIM:])
