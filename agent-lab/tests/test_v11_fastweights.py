"""Batched fast weights: online RLS equals the one-shot ridge solution, Hebbian is the sum of outer
products, writes are masked and out of place, and a gradient can pass through a write."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model import fastweights as fwm

DT = torch.float64


def _data(rng, B, n_in, n_out, L):
    X = torch.as_tensor(rng.standard_normal((B, L, n_in)), dtype=DT)
    Y = torch.as_tensor(rng.standard_normal((B, L, n_out)), dtype=DT)
    return X, Y


def _write_all(fw, X, Y, mask=None):
    B = X.shape[0]
    mask = torch.ones(B, dtype=torch.bool) if mask is None else mask
    for t in range(X.shape[1]):
        fw = fwm.write(fw, X[:, t], Y[:, t], mask)
    return fw


@pytest.mark.parametrize("delta", [1e-2, 1e-4])
@pytest.mark.parametrize("L", [5, 20, 30])        # 30 > n_in: rank-deficient inputs
def test_rls_equals_ridge(delta, L):
    rng = np.random.default_rng(L)
    B, n_in, n_out = 3, 20, 7
    X, Y = _data(rng, B, n_in, n_out, L)
    fw = _write_all(fwm.empty(B, n_out, n_in, "rls", delta, DT), X, Y)
    for b in range(B):
        ref = fwm.ridge(X[b].T, Y[b].T, delta)
        assert torch.allclose(fw.W[b], ref, atol=1e-9 * ref.abs().max())
        P_ref = torch.linalg.inv(X[b].T @ X[b] + delta * torch.eye(n_in, dtype=DT))
        assert torch.allclose(fw.P[b], P_ref, atol=1e-9 * P_ref.abs().max())


def test_hebbian_is_sum_of_normalized_outer_products():
    rng = np.random.default_rng(0)
    X, Y = _data(rng, 2, 6, 4, 9)
    fw = _write_all(fwm.empty(2, 4, 6, "hebb", 0.01, DT), X, Y)
    assert fw.P is None
    for b in range(2):
        Xn = X[b] / (X[b] ** 2).sum(dim=1, keepdim=True)
        assert torch.allclose(fw.W[b], Y[b].T @ Xn)


def test_hebbian_single_write_reads_back_its_target():
    rng = np.random.default_rng(4)
    X, Y = _data(rng, 3, 50, 4, 1)
    fw = _write_all(fwm.empty(3, 4, 50, "hebb", 0.01, DT), 7.0 * X, Y)    # independent of the input's scale
    assert torch.allclose(fw.read(7.0 * X[:, 0]), Y[:, 0])


@pytest.mark.parametrize("rule", ["rls", "hebb"])
def test_masked_and_out_of_place(rule):
    rng = np.random.default_rng(1)
    X, Y = _data(rng, 3, 5, 4, 4)
    fw0 = _write_all(fwm.empty(3, 4, 5, rule, 0.01, DT), X, Y)
    W_before = fw0.W.clone()
    P_before = None if fw0.P is None else fw0.P.clone()
    x, y = X[:, 0] + 1.0, Y[:, 0] - 1.0
    fw1 = fwm.write(fw0, x, y, torch.tensor([True, False, True]))
    assert torch.equal(fw0.W, W_before)                      # nothing written in place
    if P_before is not None:
        assert torch.equal(fw0.P, P_before)
    assert torch.equal(fw1.W[1], fw0.W[1])                   # masked element unchanged
    assert not torch.equal(fw1.W[0], fw0.W[0])


def test_read_broadcasts_a_batch_one_weight():
    rng = np.random.default_rng(2)
    X, Y = _data(rng, 1, 5, 4, 3)
    fw = _write_all(fwm.empty(1, 4, 5, "rls", 0.01, DT), X, Y)
    xs = torch.as_tensor(rng.standard_normal((6, 5)), dtype=DT)
    assert torch.allclose(fw.read(xs), xs @ fw.W[0].T)
    assert torch.allclose(fw.expand(6).read(xs), xs @ fw.W[0].T)
    with pytest.raises(ValueError):
        fw.expand(6).expand(2)


@pytest.mark.parametrize("rule", ["rls", "hebb"])
def test_gradient_through_writes(rule):
    rng = np.random.default_rng(3)
    X = torch.tensor(rng.standard_normal((2, 3, 4)), dtype=DT, requires_grad=True)
    Y = torch.tensor(rng.standard_normal((2, 3, 2)), dtype=DT, requires_grad=True)
    q = torch.as_tensor(rng.standard_normal((2, 4)), dtype=DT)

    def f(X, Y):
        fw = _write_all(fwm.empty(2, 2, 4, rule, 0.1, DT), X, Y)
        return fw.read(q)

    assert torch.autograd.gradcheck(f, (X, Y))
