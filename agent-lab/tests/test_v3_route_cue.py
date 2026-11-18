"""Stage C's working-memory variant (hpcpfc_lab.tasks.route_cue, RouteParams.cue_steps): the rule, k and d only on the
first query steps. Checks that only the token changes, that the random streams are untouched, and that the scripted
controllers' ceiling is the same (they read the batch's fields, not the token)."""

import dataclasses

import numpy as np
import pytest

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.tasks.route import PHASES, RULES, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route_cue import N_KEEP, check_cue_steps, cue_window, mask_cue
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_mixed import route_combos, sample_route_mixed
from hpcpfc_lab.tasks.route_oracle import RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.route_space import ME_RULES, SPACE_RULES, SpaceParams, make_space_batch
from hpcpfc_lab.tasks.route_space_oracle import SpaceOracle, SpaceOraclePFC
from hpcpfc_lab.tasks.route_space_oracle import run_and_score as space_run_and_score
from hpcpfc_lab.tasks.route_train import lattice_h
from hpcpfc_lab.tasks.seq import make_rng

RP = RouteParams()
WM = dataclasses.replace(RP, cue_steps=1)
SPP = SpaceParams()
V = 100
E_FAKE = np.random.default_rng(0).choice([-1.0, 1.0], size=(V + 3, 16)) / 4.0
SKIP = {"token", "prm", "E", "_E_tensor"}


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3", n_a=16), 0)


def route_pair(rule, L, delay, rp, B=16, seed=0, items="train", E=E_FAKE, n_items=V):
    """The same episodes drawn with RP and with rp; returns both batches and both generators after the draw."""
    out = []
    for p in (RP, rp):
        rng = make_rng(seed, 90, RULES.index(rule), L)
        out.append((make_route_batch(rule, L, delay, B, rng, n_items, p, "train", items, E), rng))
    return out


def same_except_token(a, b):
    for f in dataclasses.fields(a):
        if f.name in SKIP:
            continue
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(va, np.ndarray):
            assert np.array_equal(va, vb), f.name
        else:
            assert va == vb, f.name
    assert (a.E is None) == (b.E is None)
    if a.E is not None:
        assert np.array_equal(a.E, b.E)


def check_masked(base, var, n):
    """var.token is base.token with every number but the phase one-hot zero from t_query + n on."""
    tq = base.t_query
    assert np.array_equal(var.token[:tq + n], base.token[:tq + n])
    assert np.array_equal(var.token[:, :, :N_KEEP], base.token[:, :, :N_KEEP])
    assert not var.token[tq + n:, :, N_KEEP:].any()
    assert base.token[tq + n:, :, N_KEEP:].any()       # the default does give the cue there: the mask did something


# ---- the function ---------------------------------------------------------------------------------------------------

def test_mask_cue_function():
    tok = np.ones((10, 3, 6))
    assert mask_cue(tok.copy(), 4, None).sum() == tok.sum()
    m = mask_cue(tok.copy(), 4, 2)
    assert (m[:6] == 1).all() and (m[6:, :, :N_KEEP] == 1).all() and not m[6:, :, N_KEEP:].any()
    m = mask_cue(tok.copy(), np.array([1, 4, 9]), 1)                     # per-episode t_query
    assert not m[2:, 0, N_KEEP:].any() and (m[:2, 0] == 1).all()
    assert not m[5:, 1, N_KEEP:].any() and (m[:5, 1] == 1).all()
    assert (m[:, 2] == 1).all()                                          # window reaches the end
    assert mask_cue(tok.copy(), 4, 2, keep=0)[6:].sum() == 0
    for bad in (0, -1, 1.0, True, "1"):
        with pytest.raises(ValueError):
            check_cue_steps(bad)
    with pytest.raises(ValueError):
        mask_cue(tok.copy(), np.array([1, 2]), 1)
    assert cue_window(3, 2, 8).tolist() == [False] * 3 + [True] * 2 + [False] * 3
    assert cue_window(3, None, 6).tolist() == [False] * 3 + [True] * 3


def test_route_params():
    assert N_KEEP == len(PHASES) and RP.cue_steps is None
    assert RouteParams.from_dict({"cue_steps": 1}).cue_steps == 1
    assert RouteParams.from_dict({"cue_steps": None}).cue_steps is None
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError):
            RouteParams(cue_steps=bad)


# ---- batches --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("n", [1, 3])
def test_route_batch_changes_only_the_token(rule, n):
    delay = 2 if rule == "B0" else 5
    (base, rng0), (var, rng1) = route_pair(rule, 6, delay, dataclasses.replace(RP, cue_steps=n))
    same_except_token(base, var)
    check_masked(base, var, n)
    assert rng0.bit_generator.state == rng1.bit_generator.state         # the random stream after the draw


@pytest.mark.parametrize("rule", RULES)
def test_long_window_is_the_default(rule):
    delay = 2 if rule == "B0" else 0
    (base, _), (var, _) = route_pair(rule, 3, delay, dataclasses.replace(RP, cue_steps=10_000), B=4)
    assert np.array_equal(base.token, var.token)


@pytest.mark.parametrize("rule", SPACE_RULES)
def test_space_batch_changes_only_the_token(rule):
    delay = 2 if rule in ME_RULES else 5
    out = []
    for p in (RP, WM):
        rng = make_rng(0, 91, SPACE_RULES.index(rule))
        out.append((make_space_batch(rule, 5, delay, 16, rng, V, p, SPP, "train", "test", E_FAKE), rng))
    (base, rng0), (var, rng1) = out
    same_except_token(base, var)
    check_masked(base, var, 1)
    assert rng0.bit_generator.state == rng1.bit_generator.state


def test_mixed_batch(model):
    E = model.cortex.E.numpy()
    combos = route_combos(RULES, (2, 4), RP)
    mbs = [sample_route_mixed(make_rng(3, 92), combos, 24, V, p, "train", "train", E) for p in (RP, WM)]
    base, var = mbs
    for k in ("obs", "move", "write", "query", "act", "valid", "start"):
        assert np.array_equal(getattr(base, k), getattr(var, k)), k
    assert np.array_equal(base.E, var.E)
    for g, sl in zip(var.groups, var.slices):
        tok = var.token[:, sl]
        assert not tok[g.t_query + 1:, :, N_KEEP:].any()
        assert np.array_equal(tok[:, :, :N_KEEP], base.token[:, sl, :N_KEEP])
        assert tok[g.t_query, :, N_KEEP:].any(axis=-1).all()        # every episode gets its cue once


# ---- the ceiling: the scripted controllers do not read the token ----------------------------------------------------

@pytest.mark.parametrize("rule", RULES)
def test_route_ceiling_unchanged(model, rule):
    delay = 2 if rule == "B0" else 5
    E = model.cortex.E.numpy()
    recs = []
    for b, _ in route_pair(rule, 6, delay, WM, B=12, items="test", E=E, n_items=model.cfg.n_items):
        rec, sc = run_and_score(model, RouteOraclePFC(model, RouteOracle(b, model)), b)
        assert sc["episode_correct"].all()
        recs.append(rec)
    for k in ("cmd", "cue", "pred", "pos"):                          # the same run, step by step
        assert np.array_equal(getattr(recs[0], k), getattr(recs[1], k)), k


@pytest.mark.parametrize("rule", SPACE_RULES)
def test_space_ceiling_unchanged(model, rule):
    H = lattice_h(model)
    delay = 3 if rule in ME_RULES else 5
    E = model.cortex.E.numpy()
    b = make_space_batch(rule, 6, delay, 16, make_rng(1, 93, SPACE_RULES.index(rule)), model.cfg.n_items, WM, SPP,
                         "train", "train", E)
    assert not b.token[b.t_query + 1:, :, N_KEEP:].any()
    _, sc = space_run_and_score(model, SpaceOraclePFC(model, SpaceOracle(b, model)), b, H)
    assert sc["episode_correct"].all()


# ---- the first-deviation bookkeeping (tasks.route_cue_diag) ---------------------------------------------------------

def test_first_deviations():
    from hpcpfc_lab.model.mec import JUMP, STAY
    from hpcpfc_lab.tasks.route_cue_diag import deviation_kind, first_deviations, survival

    assert deviation_kind(JUMP, STAY) == "stopped_early" and deviation_kind(STAY, 0) == "went_on"
    assert deviation_kind(0, 1) == "wrong_move" and deviation_kind(JUMP, JUMP) == "wrong_jump"
    assert deviation_kind(0, JUMP) == "jump_for_move" and deviation_kind(JUMP, 2) == "move_for_jump"
    T, B = 8, 4
    lab_cmd = np.array([[STAY] * B, [JUMP] * B, [0] * B, [0] * B, [JUMP] * B, [STAY] * B, [STAY] * B, [STAY] * B])
    lab_cue = np.full((T, B), 5)
    used = lab_cmd == JUMP
    act = np.ones((T, B), dtype=bool)
    act[0] = False                                          # the step before t_act
    cmd, cue = lab_cmd.copy(), lab_cue.copy()
    cmd[3, 1] = 1                                           # episode 1: a wrong move after the first jump
    cue[4, 2] = 7                                           # episode 2: the second jump with a wrong cue
    cmd[6, 3] = 0                                           # episode 3: moves on after its stop (step 6) ...
    dev = first_deviations(cmd, cue, lab_cmd, lab_cue, used, act, np.zeros(B, dtype=int))
    assert dev["since_cue"].tolist() == [-1, 3, 4, 6]
    assert list(dev["kind"]) == ["none", "wrong_move", "wrong_jump", "went_on"]
    assert dev["progress"].tolist() == [2, 1, 1, 2]
    until = np.array([-1, -1, -1, 5])                       # ... which does not count after its scored answer
    assert first_deviations(cmd, cue, lab_cmd, lab_cue, used, act, np.zeros(B, dtype=int), until)["since_cue"][3] == -1
    assert survival(np.array([-1, 0, 2, 2]), 3).tolist() == [0.75, 0.75, 0.25, 0.25]
