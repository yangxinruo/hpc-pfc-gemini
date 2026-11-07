"""Stage B oracle, HPC alone and recovery (hpcpfc_lab.tasks.room_oracle, room_episode, m3_check)."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.m0_check import scaffold_fixed_points
from hpcpfc_lab.model.mec import JUMP, STAY, move_index
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.tasks.m3_check import on_nonfixed
from hpcpfc_lab.tasks.mixed import episode_embeddings
from hpcpfc_lab.tasks.room import ROOM_RULES, make_room_batch, oracle_steps
from hpcpfc_lab.tasks.room_episode import address_novelty, run_room, score_room
from hpcpfc_lab.tasks.room_oracle import LOST, RoomHPCAlonePFC, RoomOracle, RoomOraclePFC
from hpcpfc_lab.tasks.seq import make_rng


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), 0)


def batch(model, rule, n=5, K=8, D=5, B=32, seed=0, region=(0, 30), slack=4, items=(0, 80)):
    return make_room_batch(rule, n, K, D, B, make_rng(seed, 77, n, K, D), model.cfg.n_items, model.mec.grid.side,
                           region, items, slack)


def explained(model, b, sc):
    wrong = ~sc["episode_correct"]
    return not (wrong & ~on_nonfixed(model, b, scaffold_fixed_points(model))).any()


@pytest.mark.parametrize("rule", ROOM_RULES)
@pytest.mark.parametrize("n,K,D", [(5, 2, 0), (7, 24, 5), (9, 8, 20)])
def test_oracle_ceiling(model, rule, n, K, D):
    b = batch(model, rule, n, K, D)
    orc = RoomOracle(b, model)
    rec = run_room(model, RoomOraclePFC(model, orc), b)
    sc = score_room(b, rec)
    assert explained(model, b, sc)
    ok = sc["episode_correct"]
    assert (orc.done_q[ok] + 1 <= oracle_steps(rule, n)).all()
    assert rec.in_room[b.t_query:, ok].all()


def test_oracle_with_resampled_embeddings(model):
    b = batch(model, "B2", n=7, K=16, items=(0, 100))
    E = episode_embeddings(model.cortex.E.numpy(), model.cfg.n_items, b.B, np.random.default_rng(5))
    sc = score_room(b, run_room(model, RoomOraclePFC(model, RoomOracle(b, model)), b, E))
    assert explained(model, b, sc)
    # with the fixed E the same episodes read other vectors, so the run differs, but it is right too
    sc0 = score_room(b, run_room(model, RoomOraclePFC(model, RoomOracle(b, model)), b))
    assert explained(model, b, sc0)


def test_b2_walks_k_steps_from_x(model):
    b = batch(model, "B2", n=9, K=8)
    orc = RoomOracle(b, model)
    rec = run_room(model, RoomOraclePFC(model, orc), b)
    q = rec.cmd[b.t_query:]
    ok = ~on_nonfixed(model, b, scaffold_fixed_points(model))
    assert (q[0] == STAY).all() and (q[1] == JUMP).all()
    for e in np.flatnonzero(ok):
        walk = q[2:2 + b.k[e], e]
        assert (walk == b.d[e]).all()
    assert (orc.done_q[ok] == b.k[ok] + 2).all()


def test_b0_reads_percept_at_zero_walk(model):
    # D_walk = 0: the last study step reads s_hat before writing the cell, so x_rec is not about it yet
    b = batch(model, "B0", n=5, K=24, D=0, B=64)
    orc = RoomOracle(b, model)
    assert score_room(b, run_room(model, RoomOraclePFC(model, orc), b))["episode_acc"] == 1.0
    assert (orc.read == b.item_at(b.me)).all()


def test_hpc_alone(model):
    for D in (0, 5):
        b = batch(model, "B0", D=D, K=24)
        assert score_room(b, run_room(model, RoomHPCAlonePFC(model, b), b))["episode_acc"] == 1.0
    b = batch(model, "B1")
    rec = run_room(model, RoomHPCAlonePFC(model, b), b)
    assert score_room(b, rec)["episode_acc"] == 0.0         # no address answers
    assert (rec.cmd[b.t_query:] == STAY).all()


class Forced:
    """The oracle, except at query step q where the command (and cue) are forced."""

    def __init__(self, model, orc, q, cmd, cue=None):
        self.inner, self.orc, self.q, self.cmd, self.cue = RoomOraclePFC(model, orc), orc, q, cmd, cue

    def __call__(self, st, inp) -> PFCOut:
        out = self.inner(st, inp)
        if inp.t - self.orc.batch.t_query != self.q:
            return out
        B, dt = st.g.shape[0], st.g.dtype
        cmd = onehot_logits(torch.full((B,), self.cmd), out.cmd_logits.shape[-1], dtype=dt)
        cue = out.cue_logits if self.cue is None else onehot_logits(torch.as_tensor(self.cue),
                                                                    out.cue_logits.shape[-1], dtype=dt)
        return PFCOut(cmd, cue, out.y, out.z)

    def observe(self, t, out):
        self.inner.observe(t, out)


@pytest.mark.parametrize("rule", ["B1", "B2", "B3", "B4"])
def test_recovery_from_a_wrong_jump(model, rule):
    b = batch(model, rule, n=7, K=8, slack=20)
    floor = model.cfg.n_items + 2
    orc = RoomOracle(b, model)
    rec = run_room(model, Forced(model, orc, 1, JUMP, np.full(b.B, floor)), b)
    sc = score_room(b, rec)
    assert explained(model, b, sc)
    assert (orc.frame != LOST).all()        # the oracle jumped back to an object


def test_recovery_from_a_wrong_move_in_b2(model):
    b = batch(model, "B2", n=9, K=8, slack=10)
    orc = RoomOracle(b, model)
    wrong = move_index((0, 1))
    rec = run_room(model, Forced(model, orc, 2, wrong), b)
    assert explained(model, b, score_room(b, rec))


def test_address_novelty_separates_written_cells(model):
    b = batch(model, "B0", n=7, K=8, D=0, B=8)
    rec = run_room(model, RoomHPCAlonePFC(model, b), b)
    # study steps read before writing: every new cell is novel; the query (staying on a written cell) is not
    assert (rec.nu[1:b.n * b.n] > 0.05).all()
    assert (rec.nu[b.t_query:] < 1e-3).all()


def test_address_novelty_is_rls_only():
    m = build_model(ModelConfig(write_rule="hebb"), 0)
    st = m.init_state(np.zeros((1, 2), dtype=np.int64))
    assert address_novelty(m, st, st.h) is None
