"""M2b variant resample_items: every episode draws its own object embeddings (the markers stay). The model's S layer,
the tied PFC heads and the oracles all use the episode's embedding; giving every episode the fixed E changes nothing."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.cortex import Cortex
from hpcpfc_lab.tasks.m2_train import EvalParams, eval_conditions, run_eval
from hpcpfc_lab.tasks.mixed import episode_embeddings, merge
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, rollout, score
from hpcpfc_lab.tasks.seq import SeqParams, make_batch, make_rng
from hpcpfc_lab.tasks.train import TrainParams, draw_batch, make_pfc

SP = SeqParams(item_sets={"train": (0, 80), "test": (80, 100), "all": (0, 100)})


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


def _E(model):
    return model.cortex.E.detach().numpy()


def _mixed(model, rules=("A1", "A2", "A3", "A5"), L=3, B=4, seed=0):
    groups = [make_batch(r, L, 0, B, make_rng(seed, i), model.cfg.n_items, model.mec.grid.side, (0, 30), (0, 100),
                         SP.query_slack) for i, r in enumerate(rules)]
    return merge(groups, None, SP.k_scale)


def test_episode_embeddings(model):
    E, n = _E(model), model.cfg.n_items
    Ep = episode_embeddings(E, n, 5, make_rng(0, 1))
    assert Ep.shape == (5, n + 3, E.shape[1])
    np.testing.assert_array_equal(Ep[:, n:], np.broadcast_to(E[n:], (5, 3, E.shape[1])))
    assert np.allclose(np.abs(Ep[:, :n]), 1 / np.sqrt(E.shape[1]))
    assert not np.allclose(Ep[0, :n], Ep[1, :n]) and not np.allclose(Ep[0, :n], E[:n])


def test_cortex_uses_the_episode_embedding(model):
    cx, E = model.cortex, model.cortex.E
    B, V = 4, E.shape[0]
    Ep = torch.as_tensor(episode_embeddings(E.numpy(), model.cfg.n_items, B, make_rng(0, 2)))
    obs = torch.tensor([3, -1, 101, 0])
    c = torch.nn.functional.one_hot(torch.tensor([5, 100, 7, 1]), V).double()
    x = torch.randn(B, E.shape[1], generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    same = E.expand(B, *E.shape)
    for f, arg in ((cx.perc, obs), (cx.cue, c), (cx.clean, x), (cx.overlaps, x)):
        torch.testing.assert_close(f(arg, same), f(arg), rtol=0, atol=1e-12)
    assert torch.equal(cx.nearest(x, same), cx.nearest(x))
    for b in range(B):
        ref = Cortex(Ep[b].numpy(), cx.beta_clean, E.dtype)
        sl = slice(b, b + 1)
        torch.testing.assert_close(cx.perc(obs, Ep)[sl], ref.perc(obs[sl]))
        torch.testing.assert_close(cx.cue(c, Ep)[sl], ref.cue(c[sl]))
        torch.testing.assert_close(cx.clean(x, Ep)[sl], ref.clean(x[sl]))
        assert torch.equal(cx.nearest(x, Ep)[sl], ref.nearest(x[sl]))


def test_pfc_heads_use_the_episode_embedding(model):
    pfc = make_pfc(model, 0)
    B = 3
    Ep = torch.as_tensor(episode_embeddings(_E(model), model.cfg.n_items, B, make_rng(0, 3)))
    z = torch.randn(B, model.cfg.n_z, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    got = pfc.item_logits(pfc.U_y, z, Ep)
    for b in range(B):
        torch.testing.assert_close(got[b], model.cfg.head_beta * pfc.U_y(z[b]) @ Ep[b].T)


def test_fixed_embedding_per_episode_changes_nothing(model):
    pfc = make_pfc(model, 0)
    a_mb, b_mb = _mixed(model), _mixed(model)
    b_mb.E = np.broadcast_to(_E(model), (b_mb.B,) + _E(model).shape).copy()
    torch.manual_seed(1)
    a = rollout(model, pfc, a_mb, labels=True)
    torch.manual_seed(1)
    b = rollout(model, pfc, b_mb, labels=True)
    for k in ("cmd", "cue", "pred", "lab_cmd", "lab_cue", "lab_cue_used"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k), err_msg=k)
    torch.testing.assert_close(a.y, b.y, rtol=0, atol=1e-9)


def test_oracles_read_with_the_episode_embedding(model):
    """The oracles in PFC's place stay at ceiling with fresh embeddings, but not if they decode with the fixed E."""
    mb = _mixed(model, B=8)
    fixed = score(rollout(model, MixedOraclePFC(model, mb), mb, labels=False), mb)["episode_correct"]
    mb.E = episode_embeddings(_E(model), model.cfg.n_items, mb.B, make_rng(0, 4))
    fresh = score(rollout(model, MixedOraclePFC(model, mb), mb, labels=False), mb)["episode_correct"]
    assert fixed.mean() >= 0.95 and fresh.mean() >= fixed.mean() - 1 / mb.B
    wrong = MixedOraclePFC(model, mb)
    wrong.go.E = None                                    # the oracles decode x_rec with the fixed E
    bad = score(rollout(model, wrong, mb, labels=False), mb)["episode_correct"]
    assert bad.mean() < 0.2


def test_training_batches_resample(model):
    tp = TrainParams(rules=("A1", "A3"), lengths=(3,), delays=(0,), batch=8, items="all", k_max=8)
    plain = draw_batch(model, SP, tp, make_rng(0, 5))
    fresh = draw_batch(model, SP, dataclasses.replace(tp, resample_items=True), make_rng(0, 5))
    assert plain.E is None and fresh.E.shape == (8, model.cfg.n_items + 3, model.cfg.n_s)
    np.testing.assert_array_equal(fresh.obs, plain.obs)          # same episodes; E drawn after them


def test_eval_embeddings_setting(model):
    pfc = make_pfc(model, 0)
    splits = {"train": {"region": "train", "items": "all", "k": "train", "embeddings": "episode"},
              "test_items": {"region": "train", "items": "test", "k": "train"}}
    conds = eval_conditions(EvalParams(lengths=(2,), splits=splits), SP, ("A1",), 8)
    assert [(c["split"], c["embeddings"]) for c in conds] == [("train", "episode"), ("test_items", "fixed")]
    rows = run_eval(model, pfc, SP, conds, {0: 3}, make_rng(0, 6), 11, batch_max=4)
    again = run_eval(model, pfc, SP, conds, {0: 3}, make_rng(0, 6), 11, batch_max=4)
    assert rows == again and [r["n"] for r in rows] == [3, 3]
    with pytest.raises(ValueError):
        eval_conditions(EvalParams(lengths=(2,), splits={"x": {**splits["train"], "embeddings": "other"}}), SP,
                        ("A1",), 8)
