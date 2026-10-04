"""T1 first form with a trained PFC: placements (t1_task), the HPC bridge (pfc.bridge), the PFC model
(pfc.rnn), the rollout / training / evaluation (t1_rnn) and the bridge check (t1_rnn_check), on small
settings."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.interface import Command, HPCLoop
from hpcpfc_lab.pfc.bridge import HPCBatch, action_moves, ca1_tensor, move_index, stay_action
from hpcpfc_lab.pfc.rnn import PFCParams, PFCRNN, SplitCell
from hpcpfc_lab.t1_rnn import (ScriptedT1, TrainParams, apply_overrides, build_world, config_from_raw, eval_batch,
                               evaluate, load_t1_rnn_config, make_batch, make_model, readback_lr, rollout, train,
                               trial_metrics)
from hpcpfc_lab.t1_rnn_check import bridge_check, evaluate_checks
from hpcpfc_lab.t1_task import sample_placements

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "t1_rnn"
HPC = {1: {"periods": [9, 16, 25], "dim": 1, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300},
       2: {"periods": [3, 4, 5], "dim": 2, "n_place": 150, "conn_prob": 0.6, "theta": 0.5, "n_sensory": 300}}
T1 = {1: {"env_size": 40, "k_values": [1, 2, 3, 5], "n_per_k": 12},
      2: {"env_size": 6, "env_lower": [2, 3], "k_values": [1, 2, 4], "n_per_k": 12}}


def _raw(dim: int, **sections) -> dict:
    raw = {"hpc": HPC[dim], "t1": T1[dim], "task": {"n_items": 48},
           "pfc": {"cell": "gru", "hidden": 16, "readback_rank": None, "readback_v": "learned"},
           "split": {"n_val_envs": 4, "n_test_envs": 6},
           "train": {"n_steps": 4, "n_per_k": 4, "eval_every": 2, "checkpoint_every": 2, "n_val_per_k": 4,
                     "torch_threads": 1},
           "eval": {"velocity_q": [0.1]}, "check": {"n_envs": 4}, "seeds": [0]}
    for sec, d in sections.items():
        raw[sec] = {**raw.get(sec, {}), **d}
    return raw


@pytest.fixture(scope="module", params=[1, 2])
def world(request):
    return build_world(config_from_raw(_raw(request.param)), 0)


# --- placements and actions ----------------------------------------------------------------------

def test_sample_placements_distinct_and_deterministic():
    p = sample_placements(50, 30, 40, np.random.default_rng(3))
    assert p.shape == (50, 30) and p.min() >= 0 and p.max() < 40
    assert all(len(np.unique(row)) == 30 for row in p)
    assert np.array_equal(p, sample_placements(50, 30, 40, np.random.default_rng(3)))
    with pytest.raises(ValueError):
        sample_placements(1, 41, 40, np.random.default_rng(0))


@pytest.mark.parametrize("dim", [1, 2])
def test_actions(dim):
    m = action_moves(dim)
    assert m.shape == (2 * dim + 1, dim) and np.all(m[stay_action(dim)] == 0)
    assert np.array_equal(move_index(m[:-1], dim), np.arange(2 * dim))
    with pytest.raises(ValueError):
        move_index(np.zeros((1, dim), dtype=int), dim)


# --- the bridge ----------------------------------------------------------------------------------

def test_bridge_matches_hpcloop_everywhere(world):
    """s_hat = S_env P^+ p(g) equals HPCLoop on the placement's EpisodeMemory, inside and outside the room."""
    room, grid = world.room, world.room.grid
    env = sample_placements(1, room.n_positions, world.conf.task.n_items, np.random.default_rng(1))[0]
    mem = room.memory(world.vocab[:, env])
    pos = grid.unflatten(np.random.default_rng(2).integers(0, grid.n_pos, size=64)).reshape(64, grid.dim)
    pos = np.concatenate([pos, room.route[:16]])
    ref = HPCLoop(mem).reset(pos)
    hb = HPCBatch(room, world.vocab, np.repeat(env[None], len(pos), axis=0))
    out = hb.reset(pos)
    assert np.max(np.abs(out["s_hat"] - ref["s_hat"])) < 1e-10
    assert np.max(np.abs(out["s_hat"][:, -16:] - world.vocab[:, env[:16]])) < 1e-10
    assert np.array_equal(hb.route_index()[-16:], np.arange(16))


def test_bridge_aliasing_sums_repeated_items(world):
    """A repeated vocabulary id (aliasing) is bound at both positions: s_hat = that item at both."""
    room = world.room
    env = sample_placements(1, room.n_positions, world.conf.task.n_items, np.random.default_rng(1))[0].copy()
    env[5] = env[0]
    mem = room.memory(world.vocab[:, env])
    pos = room.route[[0, 5, 7]]
    hb = HPCBatch(room, world.vocab, np.repeat(env[None], 3, axis=0))
    assert np.max(np.abs(hb.reset(pos)["s_hat"] - HPCLoop(mem).reset(pos)["s_hat"])) < 1e-10


def test_bridge_noise_only_on_moving_steps(world):
    room = world.room
    env = sample_placements(40, room.n_positions, world.conf.task.n_items, np.random.default_rng(1))
    hb = HPCBatch(room, world.vocab, env, NoiseModel("velocity", 0.5), np.random.default_rng(0))
    hb.reset(np.repeat(room.route[:1], 40, axis=0))
    stay = np.full(40, stay_action(world.dim))
    before = hb.address()
    for _ in range(3):
        hb.step(stay)
    assert np.array_equal(hb.address(), before)
    hb.step(np.zeros(40, dtype=int))
    assert not np.array_equal(hb.address(), before)                     # q = 0.5: some trial drifted
    hb2 = HPCBatch(room, world.vocab, env, NoiseModel("velocity", 0.5), np.random.default_rng(0), noise_on_stay=True)
    hb2.reset(np.repeat(room.route[:1], 40, axis=0))
    hb2.step(stay)
    assert not np.array_equal(hb2.address(), before)


def test_ca1_tensor():
    out = np.arange(12, dtype=float).reshape(4, 3)
    z = ca1_tensor(out)
    assert z.dtype == torch.float32 and z.shape == (3, 4) and torch.equal(z, torch.tensor(out.T, dtype=torch.float32))


def test_bridge_check_passes(world):
    summary, _ = bridge_check(world)
    failed = [r for r in evaluate_checks(summary) if not r["passed"]]
    assert not failed, failed


# --- batches, model, rollout ---------------------------------------------------------------------

def test_make_batch(world):
    conf = world.conf
    b = make_batch(world, conf.train_k, 5, np.random.default_rng(0))
    n, T = len(b), conf.horizon
    q = b.queries
    assert b.targets.shape == (T, n) and b.cue.shape == (n, world.n_cue)
    rows = np.arange(n)
    assert np.array_equal(b.answer_item, b.env_items[rows, q.answer])
    assert np.array_equal(b.start_item, b.env_items[rows, q.start_idx])
    for j in range(n):
        assert np.all(b.targets[:q.k[j], j] == b.dir_idx[j]) and np.all(b.targets[q.k[j]:, j] == stay_action(world.dim))
    assert torch.allclose(b.cue[:, -1], torch.tensor(q.k / conf.k_scale, dtype=torch.float32))
    assert torch.equal(b.cue[rows, b.dir_idx], torch.ones(n))
    tb = eval_batch(world, "test", conf.split.n_test_envs, conf.test_k, 3)
    assert np.array_equal(tb.env_items, eval_batch(world, "test", conf.split.n_test_envs, conf.test_k, 3).env_items)
    assert not np.array_equal(tb.env_items[:4], eval_batch(world, "val", conf.split.n_test_envs, conf.test_k, 3).env_items[:4])


@pytest.mark.parametrize("rank,vkind,cell", [(None, "learned", "gru"), (3, "learned", "gru"), (3, "random", "gru"),
                                              (2, "learned", "vanilla")])
def test_pfc_shapes_and_frozen_random_v(rank, vkind, cell):
    torch.manual_seed(0)
    m = PFCRNN(PFCParams(cell, 8, rank, vkind), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    h = m.step(m.init_state(5), torch.zeros(5, 3), torch.randn(5, 20))
    assert h.shape == (5, 8) and m.velocity_logits(h).shape == (5, 3) and m.answer_logits(h).shape == (5, 7)
    assert m.n_params()["readback_V"] == (20 * rank if (rank and vkind == "learned") else 0)
    if rank and vkind == "random":
        V0 = m.V.clone()
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
        m.answer_logits(m.step(m.init_state(5), torch.zeros(5, 3), torch.randn(5, 20))).sum().backward()
        opt.step()
        assert torch.equal(m.V, V0)


def test_readback_init_gain_scales_only_readback_columns():
    torch.manual_seed(0)
    a = PFCRNN(PFCParams("gru", 8, None, "learned", 1.0), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    torch.manual_seed(0)
    b = PFCRNN(PFCParams("gru", 8, None, "learned", 0.1), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    assert torch.equal(a.cell.w_cue, b.cell.w_cue)
    assert torch.allclose(0.1 * a.cell.w_rb, b.cell.w_rb)


@pytest.mark.parametrize("kind", ["gru", "vanilla"])
def test_split_cell_equals_torch_cell(kind):
    torch.manual_seed(1)
    ref = torch.nn.GRUCell(9, 6) if kind == "gru" else torch.nn.RNNCell(9, 6, nonlinearity="tanh")
    cell = SplitCell(kind, 3, 6, 6)
    cell.load_torch_cell(ref.weight_ih, ref.weight_hh, ref.bias_ih, ref.bias_hh)
    cue, rb, h = torch.randn(5, 3), torch.randn(5, 6), torch.randn(5, 6)
    assert torch.allclose(cell(cue, rb, h), ref(torch.cat([cue, rb], dim=1), h), atol=1e-6)


@pytest.mark.parametrize("rank,vkind,n_rb_params", [(None, "learned", 1), (3, "learned", 1), (3, "random", 0)])
def test_readback_params_and_lr_group(rank, vkind, n_rb_params):
    torch.manual_seed(0)
    m = PFCRNN(PFCParams("gru", 8, rank, vkind), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    rb = m.readback_params()
    assert len(rb) == n_rb_params
    if rank is None:
        assert rb[0] is m.cell.w_rb and rb[0].shape == (24, 20)
    elif vkind == "learned":
        assert rb[0] is m.V


def test_old_checkpoint_layout_loads():
    """A state dict of the earlier layout (torch cell: cell.weight_ih, ...) loads into the split cell."""
    torch.manual_seed(0)
    m = PFCRNN(PFCParams("gru", 8, 3, "learned"), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    sd = m.state_dict()
    old = {k: v for k, v in sd.items() if not k.startswith("cell.")}
    old["cell.weight_ih"] = torch.cat([sd["cell.w_cue"], sd["cell.w_rb"]], dim=1)
    old.update({"cell.weight_hh": sd["cell.w_hh"], "cell.bias_ih": sd["cell.b_ih"], "cell.bias_hh": sd["cell.b_hh"]})
    m2 = PFCRNN(PFCParams("gru", 8, 3, "learned"), n_cue=3, n_ca1=20, n_actions=3, n_answers=7)
    m2.load_state_dict(old)
    for k, v in sd.items():
        assert torch.equal(m2.state_dict()[k], v), k


def test_rollout_modes(world):
    conf = world.conf
    b = make_batch(world, conf.train_k, 3, np.random.default_rng(0))
    model = make_model(world, conf.pfc)
    rt = rollout(model, world, b, "teacher")
    assert np.array_equal(rt["sent"], b.targets)
    assert rt["velocity_logits"].shape == (conf.horizon, len(b), world.n_actions)
    rc = rollout(model, world, b, "closed")
    assert np.array_equal(rc["sent"], rc["actions"])
    rv = rollout(model, world, b, "closed", cut_velocity=True)
    assert np.all(rv["sent"] == stay_action(world.dim))
    assert np.array_equal(rv["final_flat"], world.room.grid.flatten(b.queries.start))
    pol = ScriptedT1(world.vocab, world.n_moves, conf.k_scale)
    m = trial_metrics(world, b, rollout(pol, world, b, "closed", record=True))
    assert m["correct"].all() and m["addr_ok"].all() and np.all(m["count_err"] == 0)


# --- training ------------------------------------------------------------------------------------

def test_training_resume_is_exact(tmp_path):
    """Training 4 steps straight = 2 steps, stop, resume to 4 (checkpoint carries model, optimizer and rngs)."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = train(build_world(config_from_raw(_raw(1)), 0), tmp_path / "a", log=lambda s: None)
    w2 = build_world(config_from_raw(_raw(1, train={"n_steps": 2})), 0)
    train(w2, tmp_path / "b", log=lambda s: None)
    w4 = build_world(config_from_raw(_raw(1)), 0)
    b = train(w4, tmp_path / "b", log=lambda s: None)
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), na
    log = [json.loads(l) for l in (tmp_path / "b" / "train_log.jsonl").read_text().splitlines()]
    assert [e["step"] for e in log] == [2, 4]


def test_training_reduces_loss_and_evaluates(tmp_path):
    w = build_world(config_from_raw(_raw(2, train={"n_steps": 30, "eval_every": 10, "checkpoint_every": 30,
                                                     "lr": 0.01})), 0)
    model = train(w, tmp_path, log=lambda s: None)
    log = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["train"]["velocity"] < log[0]["train"]["velocity"]
    summary, arrays = evaluate(model, w)
    names = [c["name"] for c in summary["conditions"]]
    assert names == ["teacher", "closed", "cut_readback", "cut_velocity", "q=0.1"]
    assert arrays["closed/path_flat"].shape == (w.conf.horizon + 1, summary["n_test"])


# --- configuration -------------------------------------------------------------------------------

def test_shipped_configs_load():
    for path in sorted(CONFIGS.glob("*.json")):
        conf, _ = load_t1_rnn_config(path)
        assert conf.horizon == max(conf.test_k)
        assert conf.task.n_items >= conf.t1.box(conf.hpc.dim).n_positions
        assert conf.lr_readback == pytest.approx(1e-4)          # the tested value, from the fan-in rule


def test_readback_lr_rule():
    assert readback_lr(TrainParams(lr=1e-3), 7200) == 1e-3
    assert readback_lr(TrainParams(lr=1e-3, lr_readback_fan_in=720), 7200) == pytest.approx(1e-4)
    assert readback_lr(TrainParams(lr=1e-3, lr_readback_fan_in=720), 3600) == pytest.approx(2e-4)
    assert readback_lr(TrainParams(lr=1e-3, lr_readback=5e-5, lr_readback_fan_in=720), 7200) == 5e-5


def test_optimizer_uses_readback_lr(tmp_path):
    w = build_world(config_from_raw(_raw(1, pfc={"readback_rank": 3}, train={"n_steps": 1, "lr_readback_fan_in": 60})), 0)
    train(w, tmp_path, log=lambda s: None)
    opt = torch.load(tmp_path / "checkpoint.pt", weights_only=False)["opt"]
    lrs = sorted(g["lr"] for g in opt["param_groups"])
    assert lrs == pytest.approx([1e-3 * 60 / 600, 1e-3])          # fan-in 2 Ns = 600


def test_overrides_and_validation():
    raw = apply_overrides(_raw(1), ["pfc.readback_rank=4", "pfc.readback_v=random", "split.train_k=[1, 2]"])
    conf = config_from_raw(raw)
    assert conf.pfc.readback_rank == 4 and conf.pfc.readback_name == "r4_random"
    assert conf.train_k == (1, 2) and conf.horizon == 5 and conf.k_scale == 2.0
    with pytest.raises(ValueError):
        apply_overrides(_raw(1), ["nosection.x=1"])
    with pytest.raises(ValueError):
        config_from_raw(_raw(1, pfc={"bogus": 1}))
    with pytest.raises(ValueError):
        config_from_raw(_raw(1, task={"n_items": 10}))
    with pytest.raises(ValueError):
        config_from_raw(_raw(1, task={"horizon": 3}))
