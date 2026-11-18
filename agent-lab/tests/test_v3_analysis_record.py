"""The record of hpcpfc_lab.analysis.record (PFC's state, input and latents per step) on a small setting with an
untrained PFC: it equals the rollouts the evaluations use, its latents follow the task's schedule, and the GRU
replay helpers reproduce z."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.analysis.record import (EpisodeSet, Record, build_network, draw_set, gru_residual, record_set,
                                        replay_gru, x_blocks)
from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_alone import alone_batch, alone_rollout
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_rollout import rollout
from hpcpfc_lab.tasks.route_rollout import score as rollout_score
from hpcpfc_lab.tasks.route_train import pack_groups

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "v3"
SET = EpisodeSet(name="tiny", rules=RULES, lengths=(2, 3), delay_indices=(0, 2), regions=("train", "test"), n=2,
                 seed=5)
BATCH = 32


def small_raw(lesion: str | None = None, noise: float | None = None) -> dict:
    raw = json.loads((CONFIGS / "m3_train.json").read_text())
    raw["exit1"] = {"freeze": True}
    if lesion is not None:
        raw["model"]["lesion"] = lesion
    if noise is not None:
        raw["model"]["noise_sigma"] = noise
    return raw


@pytest.fixture(scope="module")
def main_net():
    return build_network(small_raw(), 0, "main_test")


@pytest.fixture(scope="module")
def main_rec(main_net):
    return record_set(main_net, SET, noise_seed=3, batch_max=BATCH)


@pytest.fixture(scope="module")
def alone_net():
    return build_network(small_raw(lesion="pfc_alone"), 0, "alone_test")


@pytest.fixture(scope="module")
def alone_rec(alone_net):
    return record_set(alone_net, SET, noise_seed=3, batch_max=BATCH)


def reference_runs(net, noise_seed: int):
    """The evaluations' own rollouts on the set's packs: [(pack, mb, rollout, extra)]."""
    groups = draw_set(net.model, net.route, SET, BATCH)
    E = net.model.cortex.E.numpy()
    out = []
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(noise_seed)
        for pack in pack_groups(groups, BATCH):
            mb = merge_routes([g[2] for g in pack], E)
            if net.kind == "alone":
                ab = alone_batch(mb)
                out.append((pack, ab.mb, alone_rollout(net.model, net.pfc, ab), ab))
            else:
                out.append((pack, mb, rollout(net.model, net.pfc, mb, labels=True, cp=net.controller), None))
    return out


@pytest.mark.parametrize("which", ["main", "alone"])
def test_record_equals_the_evaluation_rollouts(which, main_net, main_rec, alone_net, alone_rec):
    net, rec = (main_net, main_rec) if which == "main" else (alone_net, alone_rec)
    assert rec.meta["kind"] == which and rec.n_ep == 6 * 2 * 2 * 2 * 2
    n_checked = 0
    for pack, mb, ro, ab in reference_runs(net, 3):
        correct = rollout_score(ro, mb)["episode_correct"] if ab is None else None
        for (ci, di, g, first), sl in zip(pack, mb.slices):
            for i in range(g.B):
                b, e = sl.start + i, first + i
                s = rec.steps_of(e)
                T = int(rec.ep["T"][e])
                assert np.array_equal(rec.st["cmd"][s], ro.cmd[:T, b])
                assert np.array_equal(rec.st["pred"][s], ro.pred[:T, b])
                np.testing.assert_allclose(rec.st["z"][s].astype(np.float32), ro.z[:T, b].numpy(), atol=2e-3)
                if ab is None:
                    assert T == g.T and rec.ep["correct"][e] == correct[b]
                else:
                    assert T == ab.last[b] + 1
                n_checked += 1
    assert n_checked == rec.n_ep


def test_episodes_are_the_same_for_every_seed(main_net):
    other = build_network(small_raw(), 1, "seed1")
    a = draw_set(main_net.model, main_net.route, SET, BATCH)
    b = draw_set(other.model, other.route, SET, BATCH)
    assert len(a) == len(b)
    n_items = main_net.model.cfg.n_items
    for (_, _, ga, fa), (_, _, gb, fb) in zip(a, b):
        assert fa == fb and ga.rule == gb.rule and ga.L == gb.L and ga.D == gb.D
        for f in ("route", "tokens", "k", "d", "x_slot", "answer_slot", "walk"):
            assert np.array_equal(getattr(ga, f), getattr(gb, f))
        assert np.array_equal(ga.E[:, :n_items], gb.E[:, :n_items])           # the objects' vectors
        assert not np.array_equal(ga.E[:, n_items:], gb.E[:, n_items:])       # the markers are the seed's own


def test_latents_follow_the_schedule(main_net, main_rec, alone_rec):
    gap = main_net.route.site_gap
    blocks = x_blocks(main_net.model.cfg, main_rec.meta["d_in"])
    assert blocks["token"] == [0, 14] and blocks["v_out"][1] == main_rec.meta["d_in"]
    for rec in (main_rec, alone_rec):
        for e in range(rec.n_ep):
            s = rec.steps_of(e)
            L, n_study, t_query, t_act = (int(rec.ep[k][e]) for k in ("L", "n_study", "t_query", "t_act"))
            t, phase = rec.st["t"][s], rec.st["phase"][s]
            assert np.array_equal(t, np.arange(len(t)))
            assert (phase[:n_study] == 0).all() and (phase[n_study:t_query] == 1).all() and (phase[t_query:] == 2).all()
            perc = rec.st["perc_slot"][s]
            assert perc[1] == 0 and all(perc[1 + gap * l] == l for l in range(1, L + 2))     # read one step later
            assert rec.st["n_seen"][s][t_query] == L + 2
            x = rec.st["x"][s].astype(np.float32)
            assert np.array_equal(x[:n_study, 0], np.ones(n_study))                  # the token's phase bit
            if RULES[rec.ep["rule"][e]] in ("A2", "B2"):
                assert perc[t_act] == rec.ep["x_slot"][e]                            # X is read on t_act
            if rec.meta["kind"] == "alone":   # the lesion: no HPC readout in the query (not even blank or n)
                lo = blocks["x_rec"][0]
                assert np.abs(x[t_query:, lo:]).max() == 0.0
                scored = rec.st["scored"][s]
                rule = RULES[rec.ep["rule"][e]]
                assert scored.sum() == (L + 2 if rule in ("A1", "A5") else 1) and scored[-1]
                if rule == "A1":
                    assert np.array_equal(rec.st["target_slot"][s][scored], np.arange(L + 2))
                if rule == "A5":
                    assert np.array_equal(rec.st["target_slot"][s][scored], np.arange(L + 2)[::-1])
                assert (rec.st["stage"][s] == -1).all()
            else:
                stage = rec.st["stage"][s]
                assert (stage[:t_act] == -1).all()
                if RULES[rec.ep["rule"][e]] != "B0":
                    assert stage[t_act] == 0                                         # the controller's start
    # an untrained PFC fails nearly everything, but its executed commands still drive the record
    assert main_rec.st["scored"].sum() > 0


def test_gru_replay(main_net, main_rec):
    res = gru_residual(main_net.pfc, main_rec)
    assert abs(res.std() - main_rec.meta["noise_sigma"]) < 0.005             # the noise the model adds, sigma 0.05
    quiet = build_network(small_raw(noise=0.0), 0, "quiet")
    rec = record_set(quiet, SET, noise_seed=3, batch_max=BATCH)
    z = replay_gru(quiet.pfc, rec, 0.0, noise_seed=0)
    np.testing.assert_allclose(z, rec.st["z"].astype(np.float32), atol=5e-3)
    assert np.abs(gru_residual(quiet.pfc, rec)).max() < 5e-3
    part = replay_gru(quiet.pfc, rec, 0.0, noise_seed=0, episodes=[1, 4])
    assert np.isnan(part[rec.steps_of(0)]).all() and np.allclose(part[rec.steps_of(4)], z[rec.steps_of(4)])


def test_untrained_pfc_and_rng(main_net):
    torch.manual_seed(11)
    before = torch.random.get_rng_state()
    init = main_net.untrained_pfc()
    assert torch.equal(torch.random.get_rng_state(), before)
    fresh = build_network(small_raw(), 0, "again")
    for (n, p), (_, q) in zip(init.named_parameters(), fresh.pfc.named_parameters()):
        assert torch.equal(p, q), n


def test_save_and_load(tmp_path, alone_rec):
    path = alone_rec.save(tmp_path / "rec.npz")
    back = Record.load(path)
    assert back.meta == json.loads(json.dumps(alone_rec.meta))
    for part in ("ep", "st"):
        a, b = getattr(alone_rec, part), getattr(back, part)
        assert set(a) == set(b)
        for k in a:
            assert np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype, k


def test_variables_on_a_record(main_rec, alone_rec):
    from hpcpfc_lab.analysis.variables import variables
    for rec in (main_rec, alone_rec):
        vs = variables(rec)
        assert {"study_n_seen", "study_hop", "region", "rule"} <= set(vs)
        for v in vs.values():
            assert v.mask.shape == (rec.N,) and len(v.y) == v.mask.sum() and v.kind in ("class", "reg")
        rule = vs["rule"]
        assert np.array_equal(rule.y, rec.per_step("rule")[rule.mask])
        assert (rec.st["phase"][vs["study_n_seen"].mask] == 0).all()
    assert "answer_index" in variables(alone_rec) and "stage" not in variables(alone_rec)
    assert not variables(alone_rec)["region"].mask[alone_rec.st["phase"] == 2].any()   # no r in the lesioned query


M4_SET = EpisodeSet(name="m4", rules=("A1", "B0", "B1", "B3", "B4"), lengths=(2, 3), delay_indices=None,
                    regions=("train",), n=2, seed=6)


def test_m4_network_record_equals_its_rollouts():
    """A v3-M4 network (block "space"): B1 / B3 / B4 episodes beside old ones, per-head answers, the score of
    route_rollout.score, the controller's visited count."""
    from hpcpfc_lab.analysis.record import ALL_RULES
    from hpcpfc_lab.tasks.route_space import TOKEN_DIM_SPACE
    raw = json.loads((CONFIGS / "m4_train_x32_all.json").read_text())
    net = build_network(raw, 0, "m4_test")
    assert net.space is not None and net.token_dim == TOKEN_DIM_SPACE and net.kind == "main"
    rec = record_set(net, M4_SET, noise_seed=4, batch_max=BATCH)
    rules = np.asarray(ALL_RULES)[rec.ep["rule"]]
    assert (rules == "B1").sum() == 16 and (rules == "B3").sum() == 16 and (rules == "B4").sum() == 12
    groups = draw_set(net.model, net.route, M4_SET, BATCH, net.space)
    E = net.model.cortex.E.numpy()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(4)
        for pack in pack_groups(groups, BATCH):
            mb = merge_routes([g[2] for g in pack], E, TOKEN_DIM_SPACE)
            ro = rollout(net.model, net.pfc, mb, labels=True, cp=net.controller)
            correct = rollout_score(ro, mb)["episode_correct"]
            pred2 = ro.pred2 if ro.pred2 is not None else np.full_like(ro.pred, -1)
            for (_, _, g, first), sl in zip(pack, mb.slices):
                for i in range(g.B):
                    b, e = sl.start + i, first + i
                    s, T = rec.steps_of(e), int(rec.ep["T"][e])
                    assert T == g.T and rec.ep["correct"][e] == correct[b]
                    assert np.array_equal(rec.st["cmd"][s], ro.cmd[:T, b])
                    assert np.array_equal(rec.st["pred"][s], ro.pred[:T, b])
                    assert np.array_equal(rec.st["pred2"][s], pred2[:T, b])
    for e in range(rec.n_ep):
        s = rec.steps_of(e)
        v, t_act = rec.st["visited"][s], int(rec.ep["t_act"][e])
        if rules[e] in ("B1", "B3", "B4"):
            assert (v[:t_act] == -1).all() and v[t_act] == 0 and v.max() <= (1 if rules[e] == "B1" else 2)
            assert rec.ep["y_slot"][e] >= (1 if rules[e] != "B1" else -1)
        else:
            assert (v == -1).all() and rec.ep["y_slot"][e] == -1


def test_route_sets_draw_what_eval_groups_draws(main_net):
    """The records of v3-M3 networks stay reproducible: for the six route rules draw_set is eval_groups."""
    from hpcpfc_lab.tasks.route_train import eval_groups, n_delays
    from hpcpfc_lab.analysis.record import SET_KEY
    from hpcpfc_lab.tasks.seq import make_rng
    ours = draw_set(main_net.model, main_net.route, SET, BATCH)
    counts = [SET.n if di in SET.delay_indices else 0 for di in range(n_delays(main_net.route))]
    ref = eval_groups(main_net.model, main_net.route, SET.conditions(), counts, make_rng(SET.seed, SET_KEY), BATCH)
    assert len(ours) == len(ref)
    for (ci, di, a, _), (cj, dj, b) in zip(ours, ref):
        assert (ci, di) == (cj, dj) and np.array_equal(a.route, b.route) and np.array_equal(a.E, b.E)
