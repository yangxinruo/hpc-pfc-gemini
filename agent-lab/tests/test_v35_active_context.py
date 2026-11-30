"""Unit tests for Stage II-2a extension: active PFC -> CA1 context selection."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_active_context import (
    CTX_E1_INDEX,
    CTX_E2_INDEX,
    TOKEN_DIM_ACTIVE_CTX,
    ActiveContextOracle,
    OverrideCtxPFC,
    make_active_context_batch,
)
from hpcpfc_lab.tasks.route_context import CONTEXT_RULES, SCOPES, ContextParams
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC, losses, rollout, score
from hpcpfc_lab.tasks.seq import make_rng


def test_context_source_config_validation():
    c = preset_config("v3.5", context_source="pfc")
    assert c.context_source == "pfc"
    with pytest.raises(ValueError, match="context_source 'pfc'"):
        preset_config("v3.4", context_source="pfc")
    with pytest.raises(ValueError, match="context_source 'pfc'"):
        preset_config("v3.3", context_source="pfc")


def test_active_context_zero_env_leakage_and_token_layout():
    rp = RouteParams()
    cp = ContextParams()
    E = np.ones((103, 128)) / np.sqrt(128)
    rng = make_rng(0, 951)
    for rule in CONTEXT_RULES:
        delay = 2 if rule == "B0" else 0
        b = make_active_context_batch(rule, 4, delay, 8, rng, 100, rp, cp, scope="this", E=E)
        assert b.token.shape[-1] == TOKEN_DIM_ACTIVE_CTX
        assert b.t_act == b.t_query + 1
        assert b.env_bank is not None and np.array_equal(b.env_bank, b.env_pair)
        # Task env stays at E2 after study 1 finishes (never switches to e_q)
        assert np.all(b.env[:b.n_study1] == b.env_pair[:, 0][None, :])
        assert np.all(b.env[b.n_study1:] == b.env_pair[:, 1][None, :])
        # Query token encodes [req_E1, req_E2] and is 0 before t_query
        assert np.all(b.token[:b.t_query, :, CTX_E1_INDEX:] == 0.0)
        assert np.all(b.token[b.t_query:, ~b.query_is_e2, CTX_E1_INDEX] == 1.0)
        assert np.all(b.token[b.t_query:, ~b.query_is_e2, CTX_E2_INDEX] == 0.0)
        assert np.all(b.token[b.t_query:, b.query_is_e2, CTX_E2_INDEX] == 1.0)
        assert np.all(b.token[b.t_query:, b.query_is_e2, CTX_E1_INDEX] == 0.0)


@pytest.mark.parametrize("env_set", ["train", "test"])
def test_active_context_oracle_ceiling_and_causal_flip(env_set: str):
    cfg = preset_config("v3.5", context_source="pfc", blank_strict=True)
    model = build_model(cfg, seed=0)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    rng = make_rng(0, 952, 0 if env_set == "train" else 1)

    for rule in CONTEXT_RULES:
        scopes = ("any",) if rule == "A2" else SCOPES
        delay = 2 if rule == "B0" else 0
        for sc in scopes:
            b = make_active_context_batch(rule, 4, delay, 8, rng, cfg.n_items, rp, ctx_prm,
                                          env_set=env_set, scope=sc, E=E_np)
            orc = ActiveContextOracle(b, model, cp)
            _, res = run_and_score(model, RouteOraclePFC(model, orc), b)
            assert res["episode_acc"] == 1.0, f"{env_set} {rule}({sc}) acc={res['episode_acc']}"

    # Causal check: on reverse-overlap B0(any) all visited sites are shared, so flipping E1 <-> E2 must fail completely
    b_rev = make_active_context_batch("B0", 4, 1, 12, make_rng(1, 953), cfg.n_items, rp,
                                      ContextParams(overlap="reverse"), env_set=env_set, scope="any", E=E_np)
    orc_ok = ActiveContextOracle(b_rev, model, cp)
    _, res_ok = run_and_score(model, RouteOraclePFC(model, orc_ok), b_rev)
    assert res_ok["episode_acc"] == 1.0
    orc_flip = ActiveContextOracle(b_rev, model, cp)
    _, res_flip = run_and_score(model, OverrideCtxPFC(RouteOraclePFC(model, orc_flip), mode="flip"), b_rev)
    shared = b_rev.site_class == 0
    assert shared.any()
    assert res_flip["episode_correct"][shared].mean() == 0.0


def test_active_context_grupfc_rollout_and_answer_grad_to_ctx():
    cfg = preset_config("v3.5", context_source="pfc", blank_strict=True)
    model = build_model(cfg, seed=0)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    ctx_prm = ContextParams(overlap="random")
    rng = make_rng(0, 954)
    groups = [
        make_active_context_batch("A2", 3, 0, 2, rng, cfg.n_items, rp, ctx_prm, scope="any", E=E_np),
        make_active_context_batch("B0", 3, 1, 2, rng, cfg.n_items, rp, ctx_prm, scope="this", E=E_np),
        make_active_context_batch("B2", 3, 0, 2, rng, cfg.n_items, rp, ctx_prm, scope="this", E=E_np),
    ]
    mb = merge_routes(groups, E_np, token_dim=TOKEN_DIM_ACTIVE_CTX)
    assert mb.env_bank is not None and mb.env_bank.shape == (mb.B, 2)

    torch.manual_seed(0)
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_ACTIVE_CTX, 0)
    assert pfc.W_ctx is not None

    # 1. Standard imitation + answer loss (SplitGradPFC open)
    ro = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=ControllerParams(rejoin="direct"))
    assert ro.ctx_logits is not None and ro.ctx is not None and ro.lab_ctx is not None
    loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost)
    sc = score(ro, mb)
    assert "ctx" in loss and torch.isfinite(loss["total"])
    assert "ctx_agree" in sc and 0.0 <= sc["ctx_agree"] <= 1.0
    loss["total"].backward()
    assert pfc.W_ctx.weight.grad is not None and torch.isfinite(pfc.W_ctx.weight.grad).all()
    assert float(pfc.W_ctx.weight.grad.abs().max()) > 0.0

    # 2. Pure answer loss (lambda_aux=0, lambda_ctx=0): gradient flows through gamma_eff = c0*g1 + c1*g2 into W_ctx!
    pfc.zero_grad(set_to_none=True)
    ro2 = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=ControllerParams(rejoin="direct"))
    loss_ans = losses(ro2, mb, lambda_aux=0.0, lambda_z=0.0, lambda_ctx=0.0)
    loss_ans["total"].backward()
    assert pfc.W_ctx.weight.grad is not None and torch.isfinite(pfc.W_ctx.weight.grad).all()
    assert float(pfc.W_ctx.weight.grad.abs().max()) > 0.0


def test_active_context_widening_from_m3_checkpoint(tmp_path):
    from hpcpfc_lab.tasks.m2_train import save_checkpoint
    from hpcpfc_lab.tasks.route import TOKEN_DIM
    from hpcpfc_lab.tasks.route_active_context import init_active_ctx_from_checkpoint

    cfg_old = preset_config("v3.5", blank_strict=False)
    m_old = build_model(cfg_old, seed=0)
    torch.manual_seed(0)
    pfc_old = GRUPFC(cfg_old, m_old.cortex.E, TOKEN_DIM, 0)
    ck = tmp_path / "m3.pt"
    save_checkpoint(ck, 5, m_old, pfc_old, torch.optim.Adam(pfc_old.parameters(), lr=1e-3), make_rng(0, 1), None)

    cfg_new = preset_config("v3.5", context_source="pfc", blank_strict=True)
    m_new = build_model(cfg_new, seed=0)
    pfc_new = GRUPFC(cfg_new, m_new.cortex.E, TOKEN_DIM_ACTIVE_CTX, 0)
    info = init_active_ctx_from_checkpoint(ck, m_new, pfc_new)
    assert info["widened"] == ["pfc.gru.weight_ih"]
    assert "pfc.W_ctx.weight" in info["new"]
    assert torch.all(pfc_new.gru.weight_ih[:, TOKEN_DIM:TOKEN_DIM_ACTIVE_CTX] == 0.0)
    assert torch.all(pfc_new.gru.weight_ih[:, -1] == 0.0)
    assert torch.allclose(pfc_new.gru.weight_ih[:, :TOKEN_DIM], pfc_old.gru.weight_ih[:, :TOKEN_DIM])
    assert torch.allclose(pfc_new.gru.weight_ih[:, TOKEN_DIM_ACTIVE_CTX:-1], pfc_old.gru.weight_ih[:, TOKEN_DIM:])
