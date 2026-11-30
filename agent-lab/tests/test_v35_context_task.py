"""Unit tests for Stage II-2a: blank_strict, context='paths', two-env task generator, Plan-A oracle, and rollout."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.pfc import GRUPFC, IdlePFC
from hpcpfc_lab.model.step import StepInput, step, without_hpc
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_context import (
    CONTEXT_RULES,
    OVERLAPS,
    SCOPES,
    TOKEN_DIM_CONTEXT,
    ContextParams,
    context_b2_questions,
    make_context_batch,
)
from hpcpfc_lab.tasks.route_context_oracle import ContextOracle
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC, losses, rollout, score
from hpcpfc_lab.tasks.seq import make_rng


def test_blank_strict_config_and_pfc():
    c_off = preset_config("v3.5", blank_strict=False)
    c_on = preset_config("v3.5", blank_strict=True)
    assert c_off.n_hpc_scalars == 6
    assert c_on.n_hpc_scalars == 7

    m_on = build_model(c_on, seed=0)
    pfc = GRUPFC(c_on, m_on.cortex.E, TOKEN_DIM_CONTEXT, 0)
    st = m_on.init_state(np.array([[2, 2], [10, 10]]))
    assert st.blank_strict is not None and st.blank_strict.shape == (2,)
    assert torch.all(st.blank_strict > 0.99)

    inp = StepInput.make(0, 2, obs=0, move=STAY, write=True,
                         token=torch.zeros(2, TOKEN_DIM_CONTEXT, dtype=c_on.torch_dtype))
    st2, out = step(m_on, pfc, st, inp)
    assert out.y is not None and st2.blank_strict is not None
    # Lesion masks blank_strict
    masked = without_hpc(st2, torch.tensor([True, False]))
    assert masked.blank_strict[0].item() == 0.0 and masked.blank_strict[1].item() == st2.blank_strict[1].item()


def test_context_paths_isolation_arbitrary_env_ids():
    cfg = preset_config("v3.4", context="paths")
    model = build_model(cfg, seed=0)
    pfc = IdlePFC(2, cfg.n_vocab, cfg.torch_dtype)
    pos = np.array([[2, 2], [10, 10]])
    env_a = torch.tensor([17, 29], dtype=torch.long)
    env_b = torch.tensor([23, 5], dtype=torch.long)

    st = model.init_state(pos, env=env_a)
    # Write item 10/11 in env_a
    st, _ = step(model, pfc, st, StepInput.make(0, 2, obs=[10, 11], move=STAY, write=True, env=env_a))
    # In env_b, same sites should read blank (no carryover)
    st_b, out_b = step(model, pfc, st, StepInput.make(1, 2, obs=-1, move=STAY, write=False, env=env_b))
    assert torch.all(st_b.blank > 0.99)
    # Write item 20/21 in env_b
    st_b, _ = step(model, pfc, st_b, StepInput.make(2, 2, obs=[20, 21], move=STAY, write=True, env=env_b))
    # Read back env_a: should still read 10/11 with s ~= 1
    st_a, out_a = step(model, pfc, st_b, StepInput.make(3, 2, obs=-1, move=STAY, write=False, env=env_a))
    assert torch.all(out_a.s > 0.99)
    assert model.cortex.nearest(st_a.x_rec).tolist() == [10, 11]
    # Read back env_b: should read 20/21
    st_b2, out_b2 = step(model, pfc, st_a, StepInput.make(4, 2, obs=-1, move=STAY, write=False, env=env_b))
    assert torch.all(out_b2.s > 0.99)
    assert model.cortex.nearest(st_b2.x_rec).tolist() == [20, 21]


def test_context_generator_overlaps_and_L12():
    rp = RouteParams()
    E = np.ones((103, 128)) / np.sqrt(128)
    for overlap in OVERLAPS:
        cp = ContextParams(overlap=overlap)
        rng = make_rng(0, 901, OVERLAPS.index(overlap))
        for L in (2, 8, 12):
            for rule in CONTEXT_RULES:
                delay = 2 if rule == "B0" else 0
                b = make_context_batch(rule, L, delay, 4, rng, 100, rp, cp, scope="this", E=E)
                assert b.token.shape[-1] == TOKEN_DIM_CONTEXT
                assert np.all(b.route2[:, 0] == b.route1[:, -1])
                assert np.all(b.env_pair[:, 0] != b.env_pair[:, 1])
                # 2L distinct objects
                for i in range(b.B):
                    objs = np.concatenate([b.tokens1[i, 1:-1], b.tokens2[i, 1:-1]])
                    assert len(set(objs.tolist())) == 2 * L
                if overlap == "reverse":
                    assert np.array_equal(b.route2, b.route1[:, ::-1])
                elif overlap == "disjoint":
                    for i in range(b.B):
                        s1 = {(int(p[0]), int(p[1])) for p in b.route1[i, :-1]}
                        s2 = {(int(p[0]), int(p[1])) for p in b.route2[i, 1:]}
                        assert len(s1 & s2) == 0


def test_b2_plan_a_skips_begin_and_end_markers():
    # Construct a route where BEGIN or END sits directly between X and the first object along east (+x)
    n_items = 100
    sp = special_tokens(n_items)
    # R1: (0,0) BEGIN -> (0,1) o1 -> (1,1) o2 -> (1,0) END
    # R2: (1,0) BEGIN -> (2,0) p1 -> (2,1) p2 -> (2,2) END
    # From o1 at (0,1) going east (+x) hits o2 at (1,1); from p1 at (2,0) going west (-x) passes (1,0) [BEGIN/END]
    # and (0,0) [BEGIN in E1] -> no normal object.
    # Let's place X at (0,0) object in E2, (1,0) END in E1 & BEGIN in E2, (2,0) object in E2:
    route_q = np.array([[0, 1], [0, 0], [0, 2], [1, 2]])
    map_own = {(0, 1): sp["BEGIN"], (0, 0): 5, (1, 0): sp["END"], (2, 0): 7}
    map_other = {(1, 0): sp["BEGIN"], (3, 0): 9}
    qs_any = context_b2_questions(route_q, map_own, map_other, (0, 4), 8, n_items, "any")
    east_from_5 = [q for q in qs_any if q["x_slot"] == 1 and q["d"] == 0]
    assert len(east_from_5) == 1
    assert east_from_5[0]["answer"] == 7  # skipped END/BEGIN at (1, 0)


def test_context_oracle_all_rules_and_scopes_v35():
    cfg = preset_config("v3.5")
    model = build_model(cfg, seed=0)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    ctx_prm = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    rng = make_rng(0, 902)
    for rule in CONTEXT_RULES:
        scopes = ("any",) if rule == "A2" else SCOPES
        delay = 2 if rule == "B0" else 0
        for sc in scopes:
            b = make_context_batch(rule, 4, delay, 8, rng, cfg.n_items, rp, ctx_prm,
                                   env_set="test", scope=sc, E=E_np)
            orc = ContextOracle(b, model, cp)
            _, res = run_and_score(model, RouteOraclePFC(model, orc), b)
            assert res["episode_acc"] == 1.0, f"{rule} {sc} acc={res['episode_acc']}, stuck={orc.stuck.sum()}"


@pytest.mark.parametrize("blank_strict", [False, True])
def test_mixed_rollout_and_backward_with_context_batches(blank_strict: bool):
    cfg = preset_config("v3.5", blank_strict=blank_strict)
    model = build_model(cfg, seed=0)
    E_np = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    ctx_prm = ContextParams(overlap="random")
    rng = make_rng(0, 903, int(blank_strict))
    groups = [
        make_context_batch("A2", 3, 0, 2, rng, cfg.n_items, rp, ctx_prm, scope="any", E=E_np),
        make_context_batch("B0", 3, 1, 2, rng, cfg.n_items, rp, ctx_prm, scope="this", E=E_np),
        make_context_batch("B2", 3, 0, 2, rng, cfg.n_items, rp, ctx_prm, scope="this", E=E_np),
    ]
    mb = merge_routes(groups, E_np, token_dim=TOKEN_DIM_CONTEXT)
    assert mb.env is not None and mb.env.shape == (mb.T, mb.B)

    torch.manual_seed(0)
    pfc = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_CONTEXT, 0)
    ro = rollout(model, SplitGradPFC(pfc, "open"), mb, labels=True, cp=ControllerParams(rejoin="direct"))
    loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost)
    sc = score(ro, mb)
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in pfc.parameters())
    assert 0.0 <= sc["episode_acc"] <= 1.0


def test_context_train_widening_and_smoke(tmp_path):
    from hpcpfc_lab.tasks.m2_train import save_checkpoint
    from hpcpfc_lab.tasks.route import TOKEN_DIM
    from hpcpfc_lab.tasks.route_context_train import (
        draw_batch,
        init_from_checkpoint,
        load_context_train_config,
        make_context_pfc,
        train,
    )
    from hpcpfc_lab.tasks.route_train import make_optimizer

    # 1. Verify lossless widening: M3 (14, blank_strict=False) -> Step 1 (15, False) -> Step 2 (15, True)
    cfg_m3 = preset_config("v3.5", blank_strict=False)
    m_m3 = build_model(cfg_m3, seed=0)
    torch.manual_seed(0)
    pfc_m3 = GRUPFC(cfg_m3, m_m3.cortex.E, TOKEN_DIM, 0)
    ck_m3 = tmp_path / "m3.pt"
    save_checkpoint(ck_m3, 10, m_m3, pfc_m3, torch.optim.Adam(pfc_m3.parameters(), lr=1e-3), make_rng(0, 1), None)

    m_s1 = build_model(cfg_m3, seed=0)
    pfc_s1 = make_context_pfc(m_s1, 0)
    info1 = init_from_checkpoint(ck_m3, m_s1, pfc_s1)
    assert info1["widened"] == ["pfc.gru.weight_ih"]
    assert torch.all(pfc_s1.gru.weight_ih[:, TOKEN_DIM] == 0.0)
    assert torch.allclose(pfc_s1.gru.weight_ih[:, :TOKEN_DIM], pfc_m3.gru.weight_ih[:, :TOKEN_DIM])
    assert torch.allclose(pfc_s1.gru.weight_ih[:, TOKEN_DIM_CONTEXT:], pfc_m3.gru.weight_ih[:, TOKEN_DIM:])

    ck_s1 = tmp_path / "s1.pt"
    save_checkpoint(ck_s1, 20, m_s1, pfc_s1, torch.optim.Adam(pfc_s1.parameters(), lr=1e-3), make_rng(0, 2), None)
    cfg_s2 = preset_config("v3.5", blank_strict=True)
    m_s2 = build_model(cfg_s2, seed=0)
    pfc_s2 = make_context_pfc(m_s2, 0)
    info2 = init_from_checkpoint(ck_s1, m_s2, pfc_s2)
    assert info2["widened"] == ["pfc.gru.weight_ih"]
    assert torch.all(pfc_s2.gru.weight_ih[:, -1] == 0.0)
    assert torch.allclose(pfc_s2.gru.weight_ih[:, :-1], pfc_s1.gru.weight_ih)

    # 2. Smoke-test 2 training steps + 2 anneal steps + checkpoint + eval
    raw = {
        "preset": "v3.5",
        "model": {"blank_strict": False},
        "train": {"rules": ["A2", "B0", "B2"], "scopes": ["any"], "lengths": [2], "batch": 4, "lr": 1e-3,
                  "lr_warmup": 2, "hpc_grad": "answer_open"},
        "curriculum": {"levels": [[2]], "criterion": 0.99, "patience": 2, "consolidate_steps": 1, "max_steps": 2},
        "anneal": {"steps": 2, "lr_scale": 0.1},
        "eval": {"lengths": [2], "periodic_splits": ["train"], "every": 2, "n": 3, "final_n": 3, "batch_max": 8},
        "run": {"checkpoint_every": 1, "log_every": 2, "keep_every": 2},
        "seeds": [0],
    }
    c = load_context_train_config(raw)
    mb = draw_batch(m_s1, c, make_rng(0, 3))
    assert mb.B == 4 and mb.env is not None

    # Verify lossless Step 1 -> Step 2 widening: identical logits on the same input with noise_sigma=0
    cfg_s1_det = preset_config("v3.5", blank_strict=False, noise_sigma=0.0)
    cfg_s2_det = preset_config("v3.5", blank_strict=True, noise_sigma=0.0)
    m_s1_det, m_s2_det = build_model(cfg_s1_det, seed=0), build_model(cfg_s2_det, seed=0)
    pfc_s1_det, pfc_s2_det = make_context_pfc(m_s1_det, 0), make_context_pfc(m_s2_det, 0)
    init_from_checkpoint(ck_s1, m_s1_det, pfc_s1_det)
    init_from_checkpoint(ck_s1, m_s2_det, pfc_s2_det)
    with torch.no_grad():
        ro1 = rollout(m_s1_det, pfc_s1_det, mb, labels=False)
        ro2 = rollout(m_s2_det, pfc_s2_det, mb, labels=False)
    assert torch.allclose(ro1.cmd_logits, ro2.cmd_logits, atol=1e-12)
    assert torch.allclose(ro1.cue_logits, ro2.cue_logits, atol=1e-12)
    assert torch.allclose(ro1.y, ro2.y, atol=1e-12)

    res = train(m_s1, pfc_s1, c, seed=0, run_dir=tmp_path / "run", log=lambda *a: None)
    assert res["step"] == 4
    assert res["anneal_from"] == 2
    assert res["stop"] == "max_steps+anneal"
    assert (tmp_path / "run" / "checkpoints" / "final.pt").exists()


