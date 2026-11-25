"""The field grid of the composition task set (hpcpfc_lab.tasks.route_grid): cells, splits, tokens, episodes, the
scripted controller through the complete step(), and the hooks it needs in tasks.route, route_oracle, route_rollout."""

import dataclasses

import numpy as np
import pytest

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.tasks.route import PHASES, REPLAY_RULES, RULES, RouteBatch, RouteParams, make_route_batch
from hpcpfc_lab.tasks.route_episode import run_and_score
from hpcpfc_lab.tasks.route_grid import (CELL_NAMES, CELLS, CODE_NORM, EXISTING, SPLITS, GridBatch, GridOracle,
                                         GridParams, cell_answers, cell_code, check_split, grid_oracle_steps,
                                         make_grid_batch, neighbours, random_codes, token_dim, trained_cells)
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOracle, RouteOraclePFC, RoutePerturbPFC
from hpcpfc_lab.tasks.route_rollout import RouteGroupOracles, RouteMixedOraclePFC, rollout, score
from hpcpfc_lab.tasks.seq import make_rng

RP = RouteParams()


@pytest.fixture(scope="module")
def model():
    return build_model(preset_config("v3.3"), 0)


def grid(model, cell, L, delay=5, B=12, seed=0, region="train", items="train", gp=GridParams(), **kw):
    return make_grid_batch(cell, L, delay, B, make_rng(seed, 88, CELL_NAMES.index(cell), L), model.cfg.n_items, RP,
                           gp, region, items, model.cortex.E.numpy(), **kw)


# ---- cells and splits -----------------------------------------------------------------------------------------------

def test_cells():
    assert len(CELLS) == 12 and len(set(CELL_NAMES)) == 12
    assert {c.row for c in CELLS} == {0, 1, 2, 3} and {c.col for c in CELLS} == {0, 1, 2}
    assert set(EXISTING.values()) <= set(CELL_NAMES)
    assert neighbours("X-1") == {"row": ("X-k", "X-all"), "col": ("BEGIN+1", "END-1", "X+1")}


def test_splits_satisfy_the_row_and_column_condition():
    assert SPLITS["main"] == ("END-k", "X+all", "X-1")          # the user's (decisions 2026-11-18)
    held = [c for s in ("main", "split2", "split3") for c in SPLITS[s]]
    assert len(held) == len(set(held)) == 9                     # the three splits hold out different cells
    for split in SPLITS:
        check_split(SPLITS[split])
        tr = trained_cells(split)
        assert len(tr) == 12 - len(SPLITS[split]) and not set(tr) & set(SPLITS[split])
        for c in SPLITS[split]:                                 # the condition, counted directly
            nb = neighbours(c)
            assert sum(n in tr for n in nb["row"]) >= 2 and sum(n in tr for n in nb["col"]) >= 2
    assert trained_cells("full") == CELL_NAMES


@pytest.mark.parametrize("held", [("X-1", "X-k"), ("BEGIN+1", "END-1", "X+1"), ("X+all", "X+all")])
def test_bad_splits_raise(held):
    with pytest.raises(ValueError):
        check_split(held)


# ---- tokens ---------------------------------------------------------------------------------------------------------

def test_token_dims_and_codes():
    assert token_dim("fields") == token_dim("random") == len(PHASES) + 8 + 1 == 12
    assert token_dim("onehot") == len(PHASES) + 12 + 1 == 16
    f = np.stack([cell_code(c, GridParams("fields")) for c in CELLS])
    assert (f.sum(axis=1) == 3).all() and (f[:, :3].sum(axis=1) == 1).all() and (f[:, 3:5].sum(axis=1) == 1).all()
    assert len({tuple(r) for r in f}) == 12
    assert (np.stack([cell_code(c, GridParams("onehot")) for c in CELLS]) == np.eye(12)).all()
    r = np.stack([cell_code(c, GridParams("random", 3)) for c in CELLS])
    assert np.allclose(np.linalg.norm(r, axis=1), CODE_NORM) and np.allclose(r, random_codes(3))
    assert not np.allclose(r, random_codes(4))
    with pytest.raises(ValueError):
        GridParams("names")


@pytest.mark.parametrize("mode", ["fields", "onehot", "random"])
@pytest.mark.parametrize("cell", ["BEGIN+k", "X-1", "END-all"])
def test_token_layout(model, mode, cell):
    gp = GridParams(mode)
    b = grid(model, cell, 4, gp=gp)
    assert b.token.shape == (b.T, b.B, token_dim(mode))
    ph = b.token[:, :, :3]
    assert (ph.sum(axis=-1) == 1).all()
    assert (ph[:b.n_study, :, 0] == 1).all() and (ph[b.n_study:b.t_query, :, 1] == 1).all()
    assert (ph[b.t_query:, :, 2] == 1).all()
    assert (b.token[:b.t_query, :, 3:] == 0).all()                       # the rule only from the query on
    assert np.allclose(b.token[b.t_query:, :, 3:-1], cell_code(cell, gp))
    assert np.allclose(b.token[b.t_query:, :, -1], b.k / RP.k_scale)
    assert (b.k > 0).all() if cell == "BEGIN+k" else (b.k == 0).all()


# ---- episodes -------------------------------------------------------------------------------------------------------

def test_cell_answers_by_hand():
    B_, E_ = 100, 101
    tokens = np.array([[B_, 10, 11, 12, E_]])                   # L = 3
    one = lambda cell, x=1, k=0: cell_answers(cell, tokens, np.array([x]), np.array([k]))
    assert one("BEGIN+1")[0][0, 0] == 10 and one("END-1")[0][0, 0] == 12
    assert one("BEGIN+k", k=3)[0][0, 0] == 12 and one("END-k", k=2)[0][0, 0] == 11 and one("END-k", k=3)[0][0, 0] == 10
    assert one("X+1", x=3)[0][0, 0] == E_ and one("X-1", x=1)[0][0, 0] == B_
    assert one("X+k", x=1, k=3)[0][0, 0] == E_ and one("X-k", x=3, k=3)[0][0, 0] == B_ and one("X-k", 3, 2)[0][0, 0] == 10
    ans, n, tgt = one("X+all", x=2)
    assert n[0] == 3 and list(ans[0, :3]) == [11, 12, E_] and (ans[0, 3:] == -1).all() and tgt[0] == -1
    ans, n, _ = one("X-all", x=2)
    assert n[0] == 3 and list(ans[0, :3]) == [11, 10, B_]
    assert list(one("BEGIN+all")[0][0]) == [B_, 10, 11, 12, E_] and list(one("END-all")[0][0]) == [E_, 12, 11, 10, B_]
    with pytest.raises(ValueError):
        one("X+k", x=3, k=2)
    a, _, t = cell_answers("X+k", tokens, np.array([3]), np.array([2]), strict=False)
    assert a[0, 0] == -1 and t[0] == -1


@pytest.mark.parametrize("cell", ["X+k", "X-k"])
@pytest.mark.parametrize("k_range", [None, (1, 6), (7, 12)])
def test_x_and_k_draw(model, cell, k_range):
    L = 9
    b = grid(model, cell, L, B=200, k_range=k_range)
    lo, hi = (1, L) if k_range is None else (max(1, k_range[0]), min(L, k_range[1]))
    assert (b.k >= lo).all() and (b.k <= hi).all() and len(set(b.k)) == hi - lo + 1
    assert (b.x_slot >= 1).all() and (b.x_slot <= L).all()
    if cell == "X+k":
        assert (b.x_slot + b.k <= L + 1).all() and (b.target_slot == b.x_slot + b.k).all()
    else:
        assert (b.x_slot - b.k >= 0).all() and (b.target_slot == b.x_slot - b.k).all()
    rows = np.arange(b.B)
    assert (b.obs[b.t_query] == b.tokens[rows, b.x_slot]).all()             # X is what is shown
    assert (b.answers[:, 0] == b.tokens[rows, b.target_slot]).all()


@pytest.mark.parametrize("rule", ["A1", "A2", "A3", "A5"])
@pytest.mark.parametrize("L,delay,region,items", [(2, 0, "train", "train"), (6, 20, "test", "test")])
def test_existing_cells_draw_the_rules_episodes(model, rule, L, delay, region, items):
    """Same seed: the four existing cells draw exactly their rule's episodes (everything but the token)."""
    E = model.cortex.E.numpy()
    kw = dict(k_range=(1, 6)) if rule == "A3" else {}
    a = make_route_batch(rule, L, delay, 10, make_rng(5, L), model.cfg.n_items, RP, region, items, E, **kw)
    g = make_grid_batch(EXISTING[rule], L, delay, 10, make_rng(5, L), model.cfg.n_items, RP, GridParams(), region,
                        items, E, **kw)
    assert isinstance(g, GridBatch) and g.rule == EXISTING[rule]
    for f in dataclasses.fields(RouteBatch):
        if f.name in ("rule", "token", "prm", "_E_tensor"):
            continue
        va, vg = getattr(a, f.name), getattr(g, f.name)
        assert (va is None and vg is None) or np.array_equal(va, vg), f.name
    for p in ("n_show", "t_act", "T", "T_q", "replay"):
        assert getattr(a, p) == getattr(g, p), p


@pytest.mark.parametrize("rule", ["A1", "A2", "A3", "A5"])
@pytest.mark.parametrize("rejoin", ["strict", "direct"])
def test_existing_cells_get_the_rules_labels(model, rule, rejoin):
    """Same episodes: GridOracle labels exactly as RouteOracle, on track and after one random wrong command."""
    E, L = model.cortex.E.numpy(), 5
    cp = ControllerParams(rejoin=rejoin)
    a = make_route_batch(rule, L, 5, 16, make_rng(7, L), model.cfg.n_items, RP, "train", "train", E, extra_slack=12)
    g = make_grid_batch(EXISTING[rule], L, 5, 16, make_rng(7, L), model.cfg.n_items, RP, GridParams(), "train", "train",
                        E, extra_slack=12)
    oa, og = RouteOracle(a, model, cp), GridOracle(g, model, cp)
    ra, sa = run_and_score(model, RouteOraclePFC(model, oa), a)
    rg, sg = run_and_score(model, RouteOraclePFC(model, og), g)
    for k in ("cmd", "cue", "pred"):
        assert np.array_equal(getattr(ra, k), getattr(rg, k)), k
    assert sa["episode_correct"].all() and np.array_equal(sa["episode_correct"], sg["episode_correct"])
    q_star = np.random.default_rng(1).integers(0, np.maximum(oa.done_q, 1))
    pa = RoutePerturbPFC(RouteOraclePFC(model, RouteOracle(a, model, cp)), a, q_star, np.random.default_rng(2))
    pg = RoutePerturbPFC(RouteOraclePFC(model, GridOracle(g, model, cp)), g, q_star, np.random.default_rng(2))
    ra, sa = run_and_score(model, pa, a)
    rg, sg = run_and_score(model, pg, g)
    for k in ("cmd", "cue", "pred"):
        assert np.array_equal(getattr(ra, k), getattr(rg, k)), k
    for k in ("episode_correct", "lenient_correct", "answer_step"):
        assert np.array_equal(sa[k], sg[k]), k


# ---- the scripted controller ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("cell", CELL_NAMES)
@pytest.mark.parametrize("L,region", [(2, "train"), (7, "test")])
def test_ceiling(model, cell, L, region):
    b = grid(model, cell, L, region=region)
    orc = GridOracle(b, model)
    _, sc = run_and_score(model, RouteOraclePFC(model, orc), b)
    assert sc["episode_correct"].all()
    assert (orc.done_q >= 0).all() and (orc.done_q + 1 <= grid_oracle_steps(cell, L, RP)).all()
    assert orc.n_off.sum() == 0 and orc.n_lost.sum() == 0 and not orc.stuck.any()
    if b.replay:
        assert [len(r) for r in orc.reports] == list(b.n_ans)


@pytest.mark.parametrize("cell", CELL_NAMES)
def test_recovery_from_one_wrong_command(model, cell):
    L = 5
    b = grid(model, cell, L, delay=0, B=24, extra_slack=24)
    ref = GridOracle(b, model)
    run_and_score(model, RouteOraclePFC(model, ref), b)
    rng = np.random.default_rng(CELL_NAMES.index(cell))
    q_star = rng.integers(0, np.maximum(ref.done_q, 1))
    pert = RoutePerturbPFC(RouteOraclePFC(model, GridOracle(b, model)), b, q_star, rng)
    _, sc = run_and_score(model, pert, b)
    assert sc["lenient_correct"].all()


def test_rollout_builds_the_grid_controller(model):
    """tasks.route_rollout picks GridOracle for grid groups (GridBatch.oracle_cls) and RouteOracle for the rules."""
    gs = [grid(model, c, 3, B=3) for c in ("X-1", "END-k", "X+all")]
    a = make_route_batch("A1", 3, 0, 2, make_rng(0, 1), model.cfg.n_items, RP, "train", "train", model.cortex.E.numpy())
    go = RouteGroupOracles(merge_routes(gs), model)
    assert all(type(o) is GridOracle for o in go.oracles)
    assert type(RouteGroupOracles(merge_routes([a]), model).oracles[0]) is RouteOracle
    mb = merge_routes(gs)
    ro = rollout(model, RouteMixedOraclePFC(model, mb, scale=1.0), mb, labels=True)
    assert score(ro, mb)["episode_correct"].all()


def test_replay_hook_default():
    for rule in RULES:
        b = RouteBatch.__new__(RouteBatch)
        b.rule = rule
        assert b.replay == (rule in REPLAY_RULES)


# ---- the error breakdown --------------------------------------------------------------------------------------------

def test_visit_slots_by_hand():
    from hpcpfc_lab.tasks.route_grid import visit_slots
    L = 4
    assert visit_slots("BEGIN+all", L, -1, 0) == (0, 1, 2, 3, 4, 5)
    assert visit_slots("END-k", L, -1, 2) == (5, 4, 3)
    assert visit_slots("X-1", L, 2, 0) == (2, 1) and visit_slots("X+1", L, 2, 0) == (2, 3)
    assert visit_slots("X-all", L, 3, 0) == (3, 2, 1, 0) and visit_slots("X+all", L, 3, 0) == (3, 4, 5)
    assert visit_slots("X+1", L, -1, 0) is None              # no X on this episode
    assert visit_slots("BEGIN+k", L, -1, 0) is None          # no k
    assert visit_slots("X+k", L, 4, 2) is None               # off the route


def test_same_script_by_hand():
    from hpcpfc_lab.tasks.route_grid import same_script, trained_cells
    L = 4
    main = trained_cells("main")
    assert same_script("X+all", L, 4, 0, main) == ("X+1",)          # X the last object: X -> END
    assert same_script("X+all", L, 2, 0, main) == ()
    assert same_script("X-1", L, 1, 0, main) == ("X-all",)          # X the first object: X -> BEGIN
    assert same_script("X-1", L, 3, 0, main) == ()
    assert same_script("END-k", L, 0, 1, main) == ("END-1",)
    assert same_script("END-k", L, 0, 3, main) == ()
    assert same_script("END-k", L, 0, L, main) == ()                # k <= L: END-all walks on to BEGIN
    assert same_script("X+k", L, 2, 1, CELL_NAMES) == ("X+1",)      # every cell but itself
    assert same_script("X+k", L, 2, 1, ("X+k",)) == ()
    assert same_script("BEGIN+all", L, 0, 0, CELL_NAMES) == ()
    with pytest.raises(ValueError):
        same_script("X+1", L, 0, 0, main)                            # no X on the episode


@pytest.mark.parametrize("cell", CELL_NAMES)
def test_controller_follows_its_own_cell(model, cell):
    """On track, the executed trajectory of a cell's controller is its own visit_slots, and the fields read off it
    are the cell's."""
    from hpcpfc_lab.tasks.route_grid import cell_of, field_use, follows, trajectory
    b = grid(model, cell, 4, B=16)
    rec, sc = run_and_score(model, RouteOraclePFC(model, GridOracle(b, model)), b)
    tr = trajectory(b, rec.cmd, rec.cue)
    fol = follows(b, tr)
    assert fol[cell].all()
    fu = field_use(b, tr)
    c = cell_of(cell)
    assert set(fu["start"]) == {c.start} and set(fu["direction"]) == {c.direction}
    if c.dist == "1":
        assert set(fu["hops"]) == {"1"}
    for other in CELL_NAMES:                                   # another cell matches only where it does the same
        if other != cell and fol[other].any():
            assert cell_of(other).start == c.start and cell_of(other).direction == c.direction
