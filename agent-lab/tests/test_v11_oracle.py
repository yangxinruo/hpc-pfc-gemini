"""Stage A oracle, HPC alone, recovery and the PFC-alone lesion (hpcpfc_lab.tasks, model.step)."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.m0_check import scaffold_fixed_points
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.model.step import HPCModel
from hpcpfc_lab.tasks.episode import answer_sequence, run, score
from hpcpfc_lab.tasks.m1_check import DRIVERS, on_nonfixed
from hpcpfc_lab.tasks.oracle import HPCAlonePFC, OraclePFC, SeqOracle
from hpcpfc_lab.tasks.seq import make_batch, make_rng, oracle_steps


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), 0)


def batch(model, rule, L, D=2, B=32, seed=0, region=(0, 30), slack=4):
    return make_batch(rule, L, D, B, make_rng(seed, 99, L), model.cfg.n_items, model.mec.grid.side, region, (0, 80),
                      slack)


@pytest.mark.parametrize("rule,strategy", DRIVERS)
@pytest.mark.parametrize("L", [2, 7, 24])
def test_oracle_ceiling(model, rule, strategy, L):
    b = batch(model, rule, L)
    orc = SeqOracle(b, model, strategy or "compare")
    sc = score(b, run(model, OraclePFC(model, orc), b))
    wrong = ~sc["episode_correct"]
    assert not (wrong & ~on_nonfixed(model, b, scaffold_fixed_points(model))).any()
    assert (orc.done_q[~wrong] + 1 <= oracle_steps(rule, L)).all()


def test_replay_reads_at_the_scored_steps(model):
    b = batch(model, "A1", 5)
    orc = SeqOracle(b, model)
    run(model, OraclePFC(model, orc), b)
    scored_q = np.flatnonzero(b.target[:, 0] >= 0) - b.t_query
    assert (orc.visit_q == scored_q[None, :]).all()


def test_hpc_alone(model):
    b = batch(model, "A1", 8)
    assert score(b, run(model, HPCAlonePFC(model, b), b))["episode_acc"] == 1.0
    b = batch(model, "A5", 8)
    assert score(b, run(model, HPCAlonePFC(model, b), b))["episode_acc"] == 0.0


class Scripted:
    """The oracle, except at query step q where cmd / cue are forced (for one recovery case)."""

    def __init__(self, model, orc, q, cmd, cue):
        self.inner, self.orc, self.q, self.cmd, self.cue = OraclePFC(model, orc), orc, q, cmd, cue

    def __call__(self, st, inp):
        out = self.inner(st, inp)
        if inp.t - self.orc.batch.t_query != self.q:
            return out
        B, dt = st.g.shape[0], st.g.dtype
        return PFCOut(onehot_logits(torch.full((B,), self.cmd), N_COMMANDS, dtype=dt),
                      onehot_logits(torch.as_tensor(self.cue), out.cue_logits.shape[-1], dtype=dt), out.y)

    def observe(self, t, out):
        self.orc.observe(t, out)


@pytest.mark.parametrize("rule,q,cmd,slot", [
    ("A1", 3, 1, None),        # replay: a step back (-x) in the middle
    ("A1", 3, JUMP, -1),       # replay: jump to END, PFC loses BEGIN's frame and re-jumps
    ("A3", 0, 0, None),        # +x instead of the jump to BEGIN
    ("A2", 1, JUMP, 0),        # jump to BEGIN instead of X
    ("A5", 2, 2, None),        # +y off the sequence
])
def test_recovery_cases(model, rule, q, cmd, slot):
    b = batch(model, rule, 6, slack=30)
    cue = np.zeros(b.B, dtype=np.int64) if slot is None else b.tokens[:, slot]
    orc = SeqOracle(b, model)
    run(model, Scripted(model, orc, q, cmd, cue), b)
    ok = ~on_nonfixed(model, b, scaffold_fixed_points(model))
    truth = answer_sequence(b)
    got = orc.read if rule in ("A1", "A5") else orc.held[:, None]
    assert (got[ok, :truth.shape[1]] == truth[ok]).all()


def test_pfc_alone_lesion(model):
    cfg = dataclasses.replace(model.cfg, lesion="pfc_alone")
    lesioned = HPCModel(cfg, *_fixed_and_E(model))
    lesioned.load_state_dict(model.state_dict())
    b = batch(model, "A1", 5)
    seen = []

    class Recorder(OraclePFC):
        def __call__(self, st, inp):
            seen.append((inp.t, st.x_rec.abs().sum().item(), st.r.abs().sum().item(), st.n.abs().sum().item()))
            return super().__call__(st, inp)

    rec = run(lesioned, Recorder(lesioned, SeqOracle(b, lesioned)), b)
    for t, xr, r, n in seen:
        if t >= b.t_query:
            assert xr == r == n == 0
        elif t > 0:
            assert r > 0
    assert (rec.pos[b.t_query:] == rec.pos[b.t_query - 1]).all()      # commands have no effect
    assert score(b, rec)["episode_acc"] == 0.0
    # the unlesioned model on the same episodes
    assert score(b, run(model, OraclePFC(model, SeqOracle(b, model)), b))["episode_acc"] > 0.9


def _fixed_and_E(model):
    from hpcpfc_lab.model.build import draw_seed
    return draw_seed(model.cfg, 0)
