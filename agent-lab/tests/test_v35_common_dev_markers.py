"""Tests for optional checkpoint marker binding in scripts.v35_common_dev."""

from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, preset_config
from scripts import v35_common_dev as dev


@dataclass
class _DummyGroup:
    E: np.ndarray | None
    n_items: int
    _E_tensor: torch.Tensor | None = None


def _tiny_v35_cfg() -> ModelConfig:
    return preset_config("v3.5")


def test_bind_model_markers_noop_for_same_seed():
    cfg = _tiny_v35_cfg()
    m0 = build_model(cfg, seed=0)
    n_items = cfg.n_items
    rng = np.random.default_rng(123)
    E = np.broadcast_to(m0.cortex.E.detach().cpu().numpy(), (2, m0.cortex.E.shape[0], m0.cortex.E.shape[1])).copy()
    E[:, :n_items] = rng.standard_normal((2, n_items, cfg.n_s)).astype(E.dtype)
    cached = torch.from_numpy(E)
    g = _DummyGroup(E=E.copy(), n_items=n_items, _E_tensor=cached)

    bound = dev._bind_model_markers(g, m0)
    assert np.array_equal(bound.E, g.E)
    assert bound._E_tensor is None


def test_bind_model_markers_replaces_only_markers_for_other_seed():
    cfg = _tiny_v35_cfg()
    m0 = build_model(cfg, seed=0)
    m1 = build_model(cfg, seed=1)
    n_items = cfg.n_items
    E0 = np.broadcast_to(m0.cortex.E.detach().cpu().numpy(), (3, m0.cortex.E.shape[0], m0.cortex.E.shape[1])).copy()
    g = _DummyGroup(E=E0.copy(), n_items=n_items, _E_tensor=torch.from_numpy(E0))

    bound = dev._bind_model_markers(g, m1)
    # Scene object embeddings [:n_items] remain bit-identical; input group is not mutated.
    assert np.array_equal(bound.E[:, :n_items], E0[:, :n_items])
    assert np.array_equal(g.E, E0)
    # Marker rows [n_items:] match seed-1's cortex.E and differ from seed-0's pack markers.
    m1_markers = m1.cortex.E[n_items:].detach().cpu().numpy()
    assert np.array_equal(bound.E[0, n_items:], m1_markers)
    assert np.array_equal(bound.E[2, n_items:], m1_markers)
    assert not np.array_equal(bound.E[0, n_items:], E0[0, n_items:])
    assert bound._E_tensor is None


def test_bind_model_markers_handles_none_and_mismatch():
    g_none = _DummyGroup(E=None, n_items=10)
    assert dev._bind_model_markers(g_none, SimpleNamespace(cortex=SimpleNamespace(E=torch.zeros(13, 4)))) is g_none

    bad_model = SimpleNamespace(cortex=SimpleNamespace(E=torch.zeros(12, 4)))
    g_bad = _DummyGroup(E=np.zeros((1, 13, 4), dtype=np.float32), n_items=10)
    with pytest.raises(ValueError, match="Marker count mismatch"):
        dev._bind_model_markers(g_bad, bad_model)


def test_run_pack_rejects_invalid_marker_source():
    with pytest.raises(ValueError, match="Unsupported marker_source"):
        dev.run_pack(None, [], "nine", None, None, None, marker_source="invalid")


def test_run_pack_marker_source_pack_vs_checkpoint(monkeypatch):
    cfg = _tiny_v35_cfg()
    m0 = build_model(cfg, seed=0)
    m1 = build_model(cfg, seed=1)
    n_items = cfg.n_items
    E0 = np.broadcast_to(m0.cortex.E.detach().cpu().numpy(), (1, m0.cortex.E.shape[0], m0.cortex.E.shape[1])).copy()
    group = _DummyGroup(E=E0.copy(), n_items=n_items, _E_tensor=torch.from_numpy(E0))
    captured = {}

    class _StopAfterMerge(Exception):
        pass

    monkeypatch.setattr(dev.bank, "load_question", lambda z, q: group)

    def _capture_merge(groups, token_dim):
        captured["E"] = groups[0].E.copy()
        raise _StopAfterMerge

    monkeypatch.setattr(dev, "merge_routes", _capture_merge)
    fake_pfc = SimpleNamespace(token_dim=17)
    fake_q = {"suite": "paired", "rule": "B0"}

    with pytest.raises(_StopAfterMerge):
        dev.run_pack(None, [fake_q], "scope", m1, fake_pfc, None, marker_source="pack")
    assert np.array_equal(captured["E"][:, n_items:], E0[:, n_items:])

    with pytest.raises(_StopAfterMerge):
        dev.run_pack(None, [fake_q], "scope", m1, fake_pfc, None, marker_source="checkpoint")
    assert np.array_equal(captured["E"][:, :n_items], E0[:, :n_items])
    assert np.array_equal(captured["E"][0, n_items:], m1.cortex.E[n_items:].detach().cpu().numpy())

