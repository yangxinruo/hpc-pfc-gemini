"""M3 diagnosis: labels, the per-episode readouts (with the oracle in PFC's place) and the probes."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.exit1_decode import h_features
from hpcpfc_lab.tasks.m3_diag import DiagParams, RecordingPFC, classify, episode_record, labels_of, ridge_r2
from hpcpfc_lab.tasks.m3_train import n_answers_ab
from hpcpfc_lab.tasks.mixed import TOKEN_DIM_AB, merge
from hpcpfc_lab.tasks.room import RoomParams, answer_offsets, make_room_batch
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, rollout, score
from hpcpfc_lab.tasks.seq import make_rng

N_ITEMS = 100


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(blank_tau=0.05), seed=2)      # seed 2's scaffold has no non-fixed point


def room(rule, n=5, K=4, D=5, B=8, seed=0):
    return make_room_batch(rule, n, K, D, B, make_rng(seed, 1), N_ITEMS, 60, (0, 30), (0, 80))


@pytest.mark.parametrize("rule", ["B1", "B2", "B3", "B4"])
def test_labels_match_targets(rule):
    b = room(rule, n=7, K=8)
    ans, disp = labels_of(b)
    off, last = answer_offsets(N_ITEMS, 8), b.target[b.T - 1]
    first = {"B1": off["dx"], "B2": 0, "B3": off["near"], "B4": off["dirs"]}[rule]
    assert (ans[:, 0] == last[:, 0] - first).all()
    if rule == "B1":
        assert (ans[:, 1] == last[:, 1] - off["dy"]).all() and (disp == ans).all()
    assert (disp is None) == (rule == "B2")


@pytest.mark.parametrize("rule", ["B1", "B2", "B3", "B4"])
def test_oracle_episode_readouts(model, rule):
    b = room(rule, n=5, D=5)
    mb = merge([b], None, 24, TOKEN_DIM_AB, n_answers_ab(model.cfg, RoomParams()))
    rec = RecordingPFC(MixedOraclePFC(model, mb, scale=30.0))
    with torch.no_grad():
        ro = rollout(model, rec, mb, labels=False)
    ok = score(ro, mb)["episode_correct"]
    ro.z = torch.zeros(b.T, b.B, 4)                              # the oracle has no z
    E = model.cortex.E.detach().numpy()
    ep = episode_record(b, ro, np.stack(rec.r), ok, np.broadcast_to(E, (b.B,) + E.shape), 17)
    assert ok.all() and ep["me_read"].all()
    if rule == "B2":
        assert np.allclose(ep["e_ans"], E[ep["ans"][:, 0]])
        assert (ep["cand"] == ep["ans"]).any(axis=1).all() and ep["cand_e"].shape == (b.B, 17, E.shape[1])
        return
    with torch.no_grad():
        r_at = model.exit1(torch.as_tensor(h_features(model), dtype=model.exit1.weight.dtype)).numpy()
    side = model.mec.grid.side
    flat = lambda p: p[:, 0] * side + p[:, 1]
    assert np.allclose(ep["r_me"], r_at[flat(b.to_torus(b.me))]) and (ep["p_me"] == flat(b.to_torus(b.me))).all()
    for name, cell in (("X", b.x_cell), ("Y", b.y_cell)):
        if (cell < 0).any():
            continue
        assert (ep[f"t_{name}"] > 0).all()
        assert np.allclose(ep[f"r_{name}"], r_at[ep[f"p_{name}"]])


def test_probes_on_synthetic_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 6))
    y = np.stack([(X[:, 0] > 0), (X[:, 1] + X[:, 2] > 0)], axis=1).astype(np.int64)
    dp = DiagParams(probe_steps=300)
    res = classify(X[:450], y[:450], X[450:], y[450:], [2, 2], (), dp, 0)
    assert res["acc_train"] > 0.95 and res["acc_test"] > 0.85
    noise = classify(X[:450], rng.integers(0, 2, size=(450, 1)), X[450:], y[450:, :1], [2], (), dp, 0)
    assert noise["acc_test"] < 0.7
    W = rng.normal(size=(6, 3))
    assert ridge_r2(X[:450], X[:450] @ W, X[450:], X[450:] @ W, 1e-3) > 0.999
