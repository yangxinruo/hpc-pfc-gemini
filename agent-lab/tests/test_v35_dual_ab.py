"""Unit tests for v3.5 gain-modulated content_query, dual-env Stage A (A1/A3/A5 + duplicates),
and dual-env Stage B (B1/B3/B4, same_env + cross_env, TOKEN_DIM_DUAL = 18)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, preset_config
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.model.v2_m0_check import refine_position
from hpcpfc_lab.model.v3_m0_step_check import ScriptPFC, decode_pos
from hpcpfc_lab.model.v35_m0_check import _visit_env
from hpcpfc_lab.tasks.m2_train import save_checkpoint
from hpcpfc_lab.tasks.route import TOKEN_DIM, RouteParams
from hpcpfc_lab.tasks.route import n_answers as item_answers
from hpcpfc_lab.tasks.route_context import (
    ALL_CONTEXT_RULES,
    TOKEN_DIM_CONTEXT,
    ContextParams,
    make_context_batch,
)
from hpcpfc_lab.tasks.route_context_oracle import ContextOracle
from hpcpfc_lab.tasks.route_context_space import (
    DUAL_SCOPE_INDEX,
    TOKEN_DIM_DUAL,
    load_dual_widened,
    make_context_space_batch,
    to_dual_token,
)
from hpcpfc_lab.tasks.route_episode import run_and_score as run_route
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOraclePFC
from hpcpfc_lab.tasks.route_rollout import SplitGradPFC, losses, rollout, score
from hpcpfc_lab.tasks.route_space import ORACLE_STEPS, SPACE_RULES, TOKEN_DIM_SPACE, SpaceParams, n_answers
from hpcpfc_lab.tasks.route_space_oracle import (
    SpaceOracle,
    SpaceOraclePFC,
    run_and_score as run_space,
    visits_read,
)
from hpcpfc_lab.tasks.seq import make_rng


def test_content_query_gain_config_validation():
    assert ModelConfig().content_query_gain == "off"
    c_default = preset_config("v3.5")
    assert c_default.content_query_gain == "prior"
    assert c_default.content_query_gain_beta == 30.0
    for mode in ("off", "prior", "ca3_gate", "ca3_pool", "mult"):
        c = preset_config("v3.5", content_query_gain=mode)
        assert c.content_query_gain == mode
    with pytest.raises(ValueError, match="requires content_query 'reverse_rls'"):
        preset_config("v3.5", content_query="w_columns", content_query_gain="prior")
    with pytest.raises(ValueError, match="content_query_gain_beta > 0"):
        preset_config("v3.5", content_query_gain="prior", content_query_gain_beta=0.0)


def test_content_query_gain_prior_separates_duplicates_preserves_carryover_and_unbound():
    cfg = preset_config("v3.5", content_query_gain="prior", content_query_gain_beta=30.0)
    model = build_model(cfg, seed=0)
    # Adjacent 8-cell sites for BEGIN/END + distant duplicate + unique E1/E2 items
    p1 = np.array([[2, 2], [18, 18], [2, 18], [18, 2], [10, 26]])
    p2 = np.array([[10, 2], [18, 26], [26, 2], [34, 34], [42, 10]])
    it1 = np.array([100, 101, 10, 12, 13])
    it2 = np.array([100, 101, 10, 22, 23])

    st = model.init_state(p1[0:1], env=torch.tensor([0]))
    for i in range(len(p1)):
        st, _ = _visit_env(model, st, p1[i:i + 1], int(it1[i]), write=True, env=0)
    for i in range(len(p2)):
        st, _ = _visit_env(model, st, p2[i:i + 1], int(it2[i]), write=True, env=1)

    pfc = ScriptPFC(model)
    # 1. BEGIN, END, dup item 10 land on the right env's site (within 0.4 cells) and read back cleanly
    for env_i, target_p in ((0, p1[:3]), (1, p2[:3])):
        sj, _ = step(model, pfc.set(np.full(3, JUMP), it1[:3]), st.expand(3), StepInput.make(0, 3, env=env_i))
        pl, _ = refine_position(model, sj.g, decode_pos(model, sj.g).astype(float))
        assert float(np.linalg.norm(pl - target_p, axis=1).max()) < 0.4
        assert model.cortex.nearest(sj.x_rec).tolist() == it1[:3].tolist()
        assert torch.all(sj.blank < 0.5)

    # 2. Unique carryover items (E2 items queried while in env 0) still jump cleanly
    sj_co, _ = step(model, pfc.set(np.full(2, JUMP), it2[3:]), st.expand(2), StepInput.make(0, 2, env=0))
    pl_co, _ = refine_position(model, sj_co.g, decode_pos(model, sj_co.g).astype(float))
    assert float(np.linalg.norm(pl_co - p2[3:], axis=1).max()) < 0.4
    assert model.cortex.nearest(sj_co.x_rec).tolist() == it2[3:].tolist()

    # 3. Unbound cues do not move pointer
    unb = np.array([50, 51, 52, 53])
    su, ou = step(model, pfc.set(np.full(4, JUMP), unb), st.expand(4), StepInput.make(0, 4, env=0))
    assert torch.all(ou.a_jump[:, 0] > 0.99)
    assert np.array_equal(decode_pos(model, su.g), decode_pos(model, st.expand(4).g))


@pytest.mark.parametrize("shared_items", [0, 2])
def test_dual_env_stage_a_a1_a3_a5_oracle(shared_items: int):
    cfg = preset_config("v3.5", content_query_gain="prior")
    model = build_model(cfg, seed=0)
    E = model.cortex.E.detach().cpu().numpy()
    rp = RouteParams()
    ctx_p = ContextParams(overlap="random", shared_items=shared_items)
    cp = ControllerParams(rejoin="direct")
    rng = make_rng(0, 950, shared_items)
    for rule in ("A1", "A3", "A5", "A2"):
        b = make_context_batch(rule, 4, 0, 8, rng, cfg.n_items, rp, ctx_p, env_set="test", scope="any", E=E)
        if shared_items > 0:
            # Verify exactly shared_items object ids appear in both E1 and E2
            for i in range(b.B):
                o1 = set(b.tokens1[i, 1:-1].tolist())
                o2 = set(b.tokens2[i, 1:-1].tolist())
                assert len(o1) == 4 and len(o2) == 4 and len(o1 & o2) == shared_items
        orc = ContextOracle(b, model, cp)
        _, sc = run_route(model, RouteOraclePFC(model, orc), b)
        assert sc["episode_acc"] == 1.0, f"{rule} sh={shared_items} acc={sc['episode_acc']}"


@pytest.mark.parametrize("pairing", ["same_env", "cross_env", "mixed"])
def test_dual_env_stage_b_b1_b3_b4_oracle(pairing: str):
    cfg = preset_config("v3.5", content_query_gain="prior")
    model = build_model(cfg, seed=0)
    E = model.cortex.E.detach().cpu().numpy()
    rp, sp = RouteParams(), SpaceParams()
    ctx_p = ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")
    rng = make_rng(0, 960, ["same_env", "cross_env", "mixed"].index(pairing))
    for rule in SPACE_RULES:
        delay = 2 if rule in ("B1", "B3") else 0
        b = make_context_space_batch(rule, 4, delay, 8, rng, cfg.n_items, rp, sp, ctx_p,
                                     region="test", env_set="test", pairing=pairing, E=E)
        assert b.token.shape[-1] == TOKEN_DIM_DUAL
        assert np.all(b.token[:, :, DUAL_SCOPE_INDEX] == 0.0)
        if pairing == "cross_env":
            assert bool(b.cross_env.all())
            assert not bool(b.shortcut.any())
        rec, sc = run_space(model, SpaceOraclePFC(model, SpaceOracle(b, model, cp)), b)
        assert sc["episode_acc"] == 1.0
        assert bool((visits_read(b, rec) == b.visit_cells()).all())
        assert bool(((sc["answer_step"] - b.t_act + 1) == ORACLE_STEPS[rule]).all())


def test_mixed_dual_ab_rollout_and_lossless_widening(tmp_path):
    cfg = preset_config("v3.5", content_query_gain="prior", noise_sigma=0.0)
    model = build_model(cfg, seed=0)
    E = model.cortex.E.detach().cpu().numpy()
    rp, sp, ctx_p = RouteParams(), SpaceParams(), ContextParams(overlap="random")
    n_extra = n_answers(cfg.n_items, rp) - item_answers(cfg.n_items)

    # 1. Verify lossless widening from v3-M4 (TOKEN_DIM_SPACE=17) -> TOKEN_DIM_DUAL=18
    torch.manual_seed(0)
    pfc17 = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_SPACE, n_extra)
    ck17 = tmp_path / "m4.pt"
    save_checkpoint(ck17, 5, model, pfc17, torch.optim.Adam(pfc17.parameters(), lr=1e-3), make_rng(0, 1), None)

    pfc18 = GRUPFC(cfg, model.cortex.E, TOKEN_DIM_DUAL, n_extra)
    info = load_dual_widened(ck17, model, pfc18)
    assert info["widened"] == ["pfc.gru.weight_ih"]
    assert torch.all(pfc18.gru.weight_ih[:, DUAL_SCOPE_INDEX] == 0.0)

    rng = make_rng(0, 970)
    b17 = make_context_space_batch("B3", 3, 1, 2, rng, cfg.n_items, rp, sp, ctx_p, pairing="cross_env",
                                   E=E, token_dim=TOKEN_DIM_SPACE)
    b18 = make_context_space_batch("B3", 3, 1, 2, make_rng(0, 970), cfg.n_items, rp, sp, ctx_p, pairing="cross_env",
                                   E=E, token_dim=TOKEN_DIM_DUAL)
    with torch.no_grad():
        r17 = rollout(model, pfc17, merge_routes([b17], E, token_dim=TOKEN_DIM_SPACE), labels=False)
        r18 = rollout(model, pfc18, merge_routes([b18], E, token_dim=TOKEN_DIM_DUAL), labels=False)
    assert torch.allclose(r17.cmd_logits, r18.cmd_logits, atol=1e-12)
    assert torch.allclose(r17.cue_logits, r18.cue_logits, atol=1e-12)
    assert torch.allclose(r17.y, r18.y, atol=1e-12)

    # 2. Mixed batch of dual-env Stage A (A1, A3) + Stage B (B1, B4) runs backward cleanly
    g_a1 = make_context_batch("A1", 3, 0, 2, rng, cfg.n_items, rp, ctx_p, E=E)
    g_a1.token = to_dual_token(g_a1.token)
    g_b1 = make_context_space_batch("B1", 3, 1, 2, rng, cfg.n_items, rp, sp, ctx_p, pairing="mixed", E=E)
    g_b4 = make_context_space_batch("B4", 3, 0, 2, rng, cfg.n_items, rp, sp, ctx_p, pairing="cross_env", E=E)
    mb = merge_routes([g_a1, g_b1, g_b4], E, token_dim=TOKEN_DIM_DUAL)
    ro = rollout(model, SplitGradPFC(pfc18, "open"), mb, labels=True, cp=ControllerParams(rejoin="direct"))
    loss = losses(ro, mb, lambda_aux=1.0, lambda_z=cfg.activity_cost)
    sc = score(ro, mb)
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in pfc18.parameters())
    assert 0.0 <= sc["episode_acc"] <= 1.0


def test_dual_9task_train_anneal_and_eval(tmp_path):
    """Smoke test for route_dual_train: 2 steps + 1 anneal step + resume + final_eval with shared_items probe."""
    from hpcpfc_lab.tasks.route_dual_train import (
        final_eval,
        final_report,
        load_dual_train_config,
        make_dual_pfc,
        train,
    )

    raw = {
        "preset": "v3.5",
        "controller": {"blank_threshold": 0.5, "walk_blank_threshold": 0.15, "rejoin": "direct"},
        "train": {
            "rules": ["A1", "A2", "B0", "B1", "B4"],
            "scopes": ["any"],
            "space_pairing": "mixed",
            "lengths": [2],
            "batch": 5,
            "lr": 3e-4,
            "lr_warmup": 2,
            "force_start": 0.0,
            "force_steps": 0,
            "max_off_jump_run": 0,
            "mask_early_jump": True,
            "min_jump_blank": 0.05,
        },
        "curriculum": {"levels": [[2]], "criterion": 0.99, "patience": 2, "consolidate_steps": 1, "max_steps": 2},
        "anneal": {"steps": 1, "lr_scale": 0.1},
        "eval": {
            "lengths": [2],
            "periodic_lengths": [2],
            "splits": {
                "train": {"region": "train", "items": "train", "env_set": "train"},
                "test_env": {"region": "train", "items": "train", "env_set": "test"},
            },
            "periodic_splits": ["train"],
            "space_pairings": ["same_env", "cross_env"],
            "probe_shared_items": 2,
            "probe_splits": ["test_env"],
            "probe_lengths": [2],
            "every": 2,
            "n": 2,
            "final_n": 1,
            "batch_max": 8,
        },
        "run": {"checkpoint_every": 1, "log_every": 1, "keep_every": None},
        "learned": {"criterion": 0.9, "lengths": [2], "splits": ["train", "test_env"]},
        "seeds": [0],
    }
    c = load_dual_train_config(raw)
    model = build_model(c.model, seed=0)
    pfc = make_dual_pfc(model, c.route, init_seed=0)
    run_dir = tmp_path / "dual_run"
    run_dir.mkdir()
    res = train(model, pfc, c, seed=0, run_dir=run_dir, log=lambda _: None)
    assert res["step"] == 3 and res["stop"] == "max_steps+anneal" and not res["paused"]
    assert (run_dir / "checkpoints" / "final.pt").exists()
    fe = final_eval(model, pfc, c, seed=0)
    assert fe["rows"] and fe["probe_shared_rows"]
    verdict, lines = final_report(fe, c, raw, seed=0, res=res)
    assert "n_cells" in verdict and any("zero-shot duplicate-item probe" in ln for ln in lines)
    # Verify SpaceOracle (B3/B4) is never masked by ContextOracle off_trace tracking
    b3 = make_context_space_batch("B3", 2, 0, 2, make_rng(0, 991), c.model.n_items, c.route, c.space, c.context,
                                  E=model.cortex.E.detach().cpu().numpy())
    mb3 = merge_routes([b3], model.cortex.E.detach().cpu().numpy(), token_dim=TOKEN_DIM_DUAL)
    ro3 = rollout(model, pfc, mb3, labels=True, cp=c.controller)
    assert all(not hasattr(orc, "off_trace") for orc in ro3.oracles.oracles)
    assert any("A1 lenient" in ln for ln in lines)


def test_context_oracle_pending_trace_and_probe_configs():
    """Verify pending_trace distinguishes missed-jump retries from normal low-blank arrivals, rule_weights shifts
    sampling proportions, and all 3 Hoffman2 probe configs parse cleanly."""
    from pathlib import Path

    from hpcpfc_lab.model.mec import JUMP, STAY
    from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
    from hpcpfc_lab.tasks.route_dual_train import DualTrainParams, draw_batch, load_dual_train_config

    cfg = preset_config("v3.5")
    model = build_model(cfg, seed=0)
    E = model.cortex.E.detach().cpu().numpy()
    rp, ctx_p = RouteParams(), ContextParams(overlap="random")
    cp = ControllerParams(rejoin="direct")

    b = make_context_batch("A1", 4, 0, 8, make_rng(0, 992), cfg.n_items, rp, ctx_p, E=E)
    b.token = to_dual_token(b.token)
    mb = merge_routes([b], E, token_dim=TOKEN_DIM_DUAL)

    # 1. Pure on-track ContextOracle never enters pending_trace
    orc_clean = ContextOracle(b, model, cp)
    with torch.no_grad():
        ro_clean = rollout(model, RouteOraclePFC(model, orc_clean), mb, labels=True, cp=cp)
    assert not ro_clean.oracles.oracles[0].pending_trace.any()

    # 2. Skipping the first post-start arrival JUMP triggers pending_trace on the retry step
    class SkipOnceArrivalPFC:
        n_neurons = 0

        def __init__(self, inner):
            self.inner = inner
            self.skipped = np.zeros(b.B, dtype=bool)

        def __call__(self, st, inp):
            out = self.inner(st, inp)
            if inp.t <= b.t_act:
                return out
            cmd = out.cmd_logits.argmax(dim=-1).cpu().numpy()
            hit = (~self.skipped) & (cmd == JUMP)
            if hit.any():
                self.skipped |= hit
                cmd_new = np.where(hit, STAY, cmd)
                return PFCOut(
                    onehot_logits(torch.as_tensor(cmd_new, device=st.g.device), out.cmd_logits.shape[-1],
                                  dtype=st.g.dtype),
                    out.cue_logits, out.y, out.z,
                )
            return out

        def observe(self, t, out):
            self.inner.observe(t, out)

    orc_skip = ContextOracle(b, model, cp)
    with torch.no_grad():
        ro_skip = rollout(model, SkipOnceArrivalPFC(RouteOraclePFC(model, orc_skip)), mb, labels=True, cp=cp)
    pt = ro_skip.oracles.oracles[0].pending_trace
    assert pt.any(axis=0).all()

    # 3. rule_weights validation and weighted sampling in draw_batch()
    with pytest.raises(ValueError, match="unknown rule"):
        DualTrainParams(rule_weights={"NO_SUCH_RULE": 1.0})
    with pytest.raises(ValueError, match="finite and > 0"):
        DualTrainParams(rule_weights={"A1": 0.0})

    raw_w = {
        "preset": "v3.5",
        "train": {
            "rules": ["A1", "B0"],
            "rule_weights": {"A1": 19.0, "B0": 1.0},
            "lengths": [2],
            "batch": 40,
        },
    }
    cw = load_dual_train_config(raw_w)
    mb_w = draw_batch(model, cw, make_rng(0, 993))
    n_a1 = sum(g.B for g in mb_w.groups if g.rule == "A1")
    assert n_a1 >= 32

    # 4. All three Hoffman2 3-way probe configs load cleanly with expected differentiating knobs
    cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "v35"
    p1 = load_dual_train_config(cfg_dir / "dual_9task_m4_probe_p1_unif_pend.json")
    p2 = load_dual_train_config(cfg_dir / "dual_9task_m4_probe_p2_wgt_pend.json")
    p3 = load_dual_train_config(cfg_dir / "dual_9task_m4_probe_p3_unif_nomask.json")
    for p in (p1, p2, p3):
        assert p.train.batch == 48 and p.train.lr == 5e-4 and p.curriculum.max_steps == 8000 and p.anneal.steps == 1500
    assert p1.train.rule_weights is None and p1.train.min_jump_blank == 0.05 and p1.train.min_jump_blank_pending_only
    assert p2.train.rule_weights is not None and p2.train.rule_weights["A1"] == 2.0 and p2.train.min_jump_blank == 0.05
    assert p3.train.rule_weights is None and p3.train.min_jump_blank is None
