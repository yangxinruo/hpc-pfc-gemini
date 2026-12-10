"""DualTrainParams.a3_k_sampling: the default keeps draw_batch's random stream; 'k_first' draws k ~ U(1, max L) first,
then L among the training lengths >= k (A3 diagnosis, 2026-12-06). DualTrainParams.batch_stream: 0 keeps the
training stream of the seed, another value gives a disjoint one (2026-12-10)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.tasks.route_dual_train import (STREAM, TRAIN_KEY, DualTrainParams, draw_batch,
                                               load_dual_train_config, train_rng)
from hpcpfc_lab.tasks.seq import make_rng

LENGTHS = [2, 3, 4, 6, 8]


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.5"), seed=0)


def config(rules, batch, **train):
    return load_dual_train_config({"preset": "v3.5", "context": {"overlap": "random"},
                                   "train": {"rules": rules, "lengths": LENGTHS, "batch": batch, **train}})


def batch_arrays(mb):
    out = [mb.obs, mb.move, mb.write, mb.token, mb.query, mb.act, mb.valid, mb.E, mb.env, mb.env_bank]
    out += [g.k for g in mb.groups if getattr(g, "k", None) is not None]
    return [a for a in out if a is not None]


def same_batches(c1, c2, model, seed):
    r1, r2 = make_rng(0, seed), make_rng(0, seed)
    for _ in range(2):
        a, b = draw_batch(model, c1, r1), draw_batch(model, c2, r2)
        if [g.rule for g in a.groups] != [g.rule for g in b.groups]:
            return False
        if not all(np.array_equal(x, y) for x, y in zip(batch_arrays(a), batch_arrays(b))):
            return False
    return np.array_equal(r1.integers(0, 2**62, size=4), r2.integers(0, 2**62, size=4))


def test_validation_and_default():
    assert DualTrainParams().a3_k_sampling == "per_L"
    with pytest.raises(ValueError, match="unknown a3_k_sampling"):
        DualTrainParams(a3_k_sampling="uniform")
    assert config(["A3"], 4).train.a3_k_sampling == "per_L"


def test_default_is_explicit_per_L(model):
    rules = ["A1", "A3", "B0", "B2"]
    assert same_batches(config(rules, 24), config(rules, 24, a3_k_sampling="per_L"), model, 11)


def test_k_first_leaves_other_rules_alone(model):
    rules = ["A1", "A5", "B2"]
    assert same_batches(config(rules, 24), config(rules, 24, a3_k_sampling="k_first"), model, 12)


def test_k_first_draws_k_uniform_then_L_at_least_k(model):
    c = config(["A3"], 640, a3_k_sampling="k_first")
    mb = draw_batch(model, c, make_rng(0, 13))
    kc, lc = Counter(), Counter()
    for g in mb.groups:
        L = g.route1.shape[1] - 2
        assert L in LENGTHS and (g.k >= 1).all() and (g.k <= L).all()
        assert len(set(g.k.tolist())) == 1                  # one (L, k) cell per group
        kc.update(g.k.tolist())
        lc.update([L] * g.B)
    assert sorted(kc) == list(range(1, 9))
    for k in range(1, 9):                                    # 80 expected per k; 6 s.d. ~ 50
        assert 30 <= kc[k] <= 130, kc
    # P(L = 8) = sum_k P(k) / #{L >= k} = (1/8)(1/5 + 1/5 + 1/4 + 1/3 + 1/3 + 1/2 + 1 + 1) ~ 0.477
    assert 0.40 <= lc[8] / 640 <= 0.56, lc
    # per_L on the same rng: k = 7, 8 are rare (5 % together)
    base = draw_batch(model, config(["A3"], 640), make_rng(0, 13))
    k_base = np.concatenate([g.k for g in base.groups])
    assert (k_base >= 7).mean() < 0.1


def test_batch_stream():
    assert DualTrainParams().batch_stream == 0
    with pytest.raises(ValueError, match="batch_stream"):
        DualTrainParams(batch_stream=-1)
    base = make_rng(0, TRAIN_KEY, STREAM).integers(0, 2**62, size=8)
    assert np.array_equal(train_rng(0, DualTrainParams()).integers(0, 2**62, size=8), base)
    s1 = train_rng(0, DualTrainParams(batch_stream=1)).integers(0, 2**62, size=8)
    s2 = train_rng(0, DualTrainParams(batch_stream=2)).integers(0, 2**62, size=8)
    assert not np.array_equal(s1, base) and not np.array_equal(s1, s2)
    assert np.array_equal(s1, train_rng(0, DualTrainParams(batch_stream=1)).integers(0, 2**62, size=8))
    assert config(["A3"], 4, batch_stream=1).train.batch_stream == 1
