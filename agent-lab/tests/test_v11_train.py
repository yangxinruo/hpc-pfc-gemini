"""M2b: A3's training range of k, the curriculum over L, the evaluation conditions, and checkpoint / resume
(a resumed run repeats the uninterrupted one exactly). M2c: a single level, the stop waiting for a passing
evaluation, starting from another run's parameters, kept checkpoints, and the per-episode records of A2 and the
replay rules in the final evaluation."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.tasks import m2_train
from hpcpfc_lab.tasks.curriculum import CurriculumParams, CurriculumState, check, done
from hpcpfc_lab.tasks.m2_train import (EvalParams, RunParams, by_condition, eval_conditions, run_eval, spread,
                                       train)
from hpcpfc_lab.tasks.rollout import losses, rollout
from hpcpfc_lab.tasks.seq import SeqParams, make_batch, make_rng
from hpcpfc_lab.tasks.train import TrainParams, draw_batch, make_pfc, trainable

SP = SeqParams()


@pytest.fixture(scope="module")
def model():
    return build_model(ModelConfig(), seed=0)


# --- A3's k ----------------------------------------------------------------------------------------------------

def _a3(k_range, seed=0, L=16, B=200):
    return make_batch("A3", L, 0, B, make_rng(seed, 1), 100, 60, (0, 30), (0, 80), 4, k_range)


def test_k_range_limits_k_and_keeps_the_episode_layout():
    full, low, high = _a3(None), _a3((1, 8)), _a3((9, 16))
    assert full.k.min() == 1 and full.k.max() == 16
    assert low.k.min() == 1 and low.k.max() == 8
    assert high.k.min() == 9 and high.k.max() == 16
    # same random numbers otherwise: same sequences and starts, same T
    for b in (low, high):
        assert np.array_equal(b.tokens, full.tokens) and np.array_equal(b.start, full.start) and b.T == full.T
    assert np.array_equal(_a3((1, 16)).k, full.k)
    assert np.array_equal(_a3((1, 99)).k, full.k)        # clipped to L
    with pytest.raises(ValueError):
        _a3((9, 16), L=8)


def test_training_batches_use_k_max(model):
    tp = TrainParams(rules=("A3",), lengths=(16,), delays=(0,), batch=128, k_max=8)
    mb = draw_batch(model, SP, tp, make_rng(0, 2))
    ks = np.concatenate([g.k for g in mb.groups])
    assert ks.max() <= 8 and ks.min() >= 1


# --- curriculum ------------------------------------------------------------------------------------------------

def test_curriculum_lengths():
    cp = CurriculumParams()
    assert [cp.lengths(i) for i in range(5)] == [(2, 3, 4), (2, 3, 4, 6), (2, 3, 4, 6, 8), (2, 3, 4, 6, 8, 12),
                                                 (2, 3, 4, 6, 8, 12, 16)]
    assert cp.last == 4


def _acc(cp, level, value, low=None):
    acc = {(r, L): value for r in ("A1", "A3") for L in cp.lengths(level)}
    if low is not None:
        acc[("A3", cp.lengths(level)[-1])] = low
    return acc


def test_curriculum_widens_after_patience_and_resets_on_failure():
    cp = CurriculumParams(patience=3)
    st = CurriculumState()
    rules = ("A1", "A3")
    assert check(cp, st, 0, _acc(cp, 0, 0.95), rules)["event"] is None and st.streak == 1
    assert check(cp, st, 250, _acc(cp, 0, 0.95), rules)["event"] is None and st.streak == 2
    r = check(cp, st, 500, _acc(cp, 0, 0.95, low=0.89), rules)          # the weakest condition decides
    assert not r["pass"] and r["min_acc"] == pytest.approx(0.89) and st.streak == 0
    for step in (750, 1000):
        assert check(cp, st, step, _acc(cp, 0, 0.9), rules)["event"] is None
    r = check(cp, st, 1250, _acc(cp, 0, 0.9), rules)
    assert r["event"] == "widen" and st.level == 1 and st.streak == 0
    assert st.events == [{"step": 1250, "event": "widen", "level": 1, "lengths": [2, 3, 4, 6]}]
    with pytest.raises(KeyError):                                         # level 1 needs L = 6
        check(cp, st, 1500, _acc(cp, 0, 1.0), rules)


def test_curriculum_stops_after_consolidation_or_max_steps():
    cp = CurriculumParams(levels=((2,), (3,)), patience=1, consolidate_steps=3000, max_steps=40000)
    st = CurriculumState()
    rules = ("A1",)
    assert check(cp, st, 0, {("A1", 2): 1.0}, rules)["event"] == "widen"
    assert done(cp, st, 250) is None
    assert check(cp, st, 250, {("A1", 2): 1.0, ("A1", 3): 1.0}, rules)["event"] == "last_passed"
    assert st.passed_last_at == 250
    assert check(cp, st, 500, {("A1", 2): 0.0, ("A1", 3): 0.0}, rules)["event"] is None
    assert st.passed_last_at == 250                       # a later dip does not move the stop step
    assert done(cp, st, 3249) is None and done(cp, st, 3250) == "consolidated"
    assert done(cp, CurriculumState(), 40000) == "max_steps"
    st2 = CurriculumState.from_dict(st.to_dict())
    assert st2 == st


def test_single_level_and_stop_waits_for_a_pass():
    cp = CurriculumParams(levels=((2, 3),), patience=2, consolidate_steps=500, max_steps=2000,
                          require_pass_at_stop=True)
    st = CurriculumState()
    rules = ("A1", "A5")
    ok = {(r, L): 1.0 for r in rules for L in (2, 3)}
    bad = {**ok, ("A5", 3): 0.5}
    assert check(cp, st, 0, ok, rules)["event"] is None
    assert check(cp, st, 250, ok, rules)["event"] == "last_passed" and st.level == 0 and st.passed_last_at == 250
    assert check(cp, st, 500, ok, rules)["event"] is None
    assert done(cp, st, 749) is None
    check(cp, st, 750, bad, rules)
    assert st.last_pass is False and done(cp, st, 750) is None and done(cp, st, 999) is None   # waits for a pass
    check(cp, st, 1000, ok, rules)
    assert done(cp, st, 1000) == "consolidated"
    check(cp, st, 1250, bad, rules)
    assert done(cp, st, 2000) == "max_steps"                                   # the cap still holds
    # without the switch (M2b) the dip does not matter
    assert done(dataclasses.replace(cp, require_pass_at_stop=False), st, 1250) == "consolidated"
    # checkpoints written before the field existed
    old = {k: v for k, v in st.to_dict().items() if k != "last_pass"}
    assert CurriculumState.from_dict(old).last_pass is None


# --- evaluation conditions -------------------------------------------------------------------------------------

def test_eval_conditions():
    ep = EvalParams()
    conds = eval_conditions(ep, SP, ("A1", "A3"), 8)
    keys = {(c["split"], c["rule"], c["L"]) for c in conds}
    # 20 test objects cannot fill L = 24
    assert ("test_items", "A1", 24) not in keys and ("test_both", "A3", 24) not in keys
    assert ("test_items", "A1", 16) in keys and ("test_region", "A1", 24) in keys
    extrap = sorted((c["rule"], c["L"], c["k_range"]) for c in conds if c["split"] == "k_extrap")
    assert extrap == [("A3", 12, (9, 12)), ("A3", 16, (9, 16)), ("A3", 24, (9, 24))]
    assert all(c["k_range"] == (1, 8) for c in conds if c["split"] != "k_extrap")
    assert len(conds) == (2 * 8 + 2 * 7) * 2 + 3
    assert spread(64, (0, 5, 20)) == [22, 21, 21] and spread(200, (0, 5, 20)) == [67, 67, 66]


def test_run_eval_rows_and_isolated_noise(model):
    pfc = make_pfc(model, 0)
    ep = EvalParams(lengths=(2, 3), splits={"train": {"region": "train", "items": "train", "k": "train"},
                                            "k_extrap": {"region": "train", "items": "train", "k": "extrap"}})
    conds = eval_conditions(ep, SP, ("A1", "A3"), 2)
    assert [(c["split"], c["rule"], c["L"]) for c in conds] == [("train", "A1", 2), ("train", "A3", 2),
                                                               ("train", "A1", 3), ("train", "A3", 3),
                                                               ("k_extrap", "A3", 3)]
    torch.manual_seed(5)
    before = torch.get_rng_state()
    rows = run_eval(model, pfc, SP, conds, {0: 3, 5: 2}, make_rng(0, 3), 11, batch_max=4, keep_episodes=True)
    assert torch.equal(torch.get_rng_state(), before)      # evaluation does not touch the training noise
    assert len(rows) == len(conds) * 2
    assert all(r["n"] == (3 if r["D"] == 0 else 2) for r in rows)
    ex = [r for r in rows if r["split"] == "k_extrap"]
    assert all(set(r["k"]) == {3} and len(r["ok"]) == r["n"] for r in ex)
    again = run_eval(model, pfc, SP, conds, {0: 3, 5: 2}, make_rng(0, 3), 11, batch_max=4, keep_episodes=True)
    assert again == rows
    acc = by_condition(rows)
    assert set(acc) == {(c["split"], c["rule"], c["L"]) for c in conds}


def test_final_eval_records_a2_x_slot_and_replay_positions(model):
    pfc = make_pfc(model, 0)
    ep = EvalParams(lengths=(3, 4), splits={"train": {"region": "train", "items": "train", "k": "train"}})
    conds = eval_conditions(ep, SP, ("A1", "A2", "A5"), 8)
    rows = run_eval(model, pfc, SP, conds, {0: 5, 5: 4}, make_rng(0, 3), 11, batch_max=6, keep_episodes=True)
    for r in rows:
        if r["rule"] == "A2":
            assert len(r["x_slot"]) == len(r["ok"]) == r["n"] and sum(r["ok"]) == r["correct"]
            assert set(r["x_slot"]) <= set(range(1, r["L"] + 1))
            assert "pos_correct" not in r
        else:
            pc = r["pos_correct"]
            assert len(pc) == r["L"] + 1 and all(r["correct"] <= c <= r["n"] for c in pc)
            assert "x_slot" not in r and "k" not in r
    plain = run_eval(model, pfc, SP, conds, {0: 5, 5: 4}, make_rng(0, 3), 11, batch_max=6)
    assert all(set(p) <= set(r) and {k: r[k] for k in p} == p for p, r in zip(plain, rows))
    assert not any("x_slot" in p or "pos_correct" in p for p in plain)


# --- checkpoint and resume -------------------------------------------------------------------------------------

TINY_TP = TrainParams(rules=("A1", "A3"), delays=(0, 5), batch=4, k_max=2)
TINY_CP = CurriculumParams(levels=((2,), (3,)), criterion=0.0, patience=1, consolidate_steps=4, max_steps=50)
TINY_EP = EvalParams(lengths=(2, 3), splits={"train": {"region": "train", "items": "train", "k": "train"},
                                             "k_extrap": {"region": "train", "items": "train", "k": "extrap"}},
                     every=2, n=2, final_n=1, batch_max=8)
TINY_RP = RunParams(checkpoint_every=2, log_every=2)
# variant resample_items: fresh object embeddings in training and in the "train" evaluation split
TINY_RESAMPLE = (dataclasses.replace(TINY_TP, resample_items=True),
                 dataclasses.replace(TINY_EP, splits={**TINY_EP.splits, "train": {**TINY_EP.splits["train"],
                                                                                  "embeddings": "episode"}}))


def _run(run_dir, resume=False, tp=TINY_TP, ep=TINY_EP, rp=TINY_RP, init=None):
    """A fresh model each time: exit 1's P_r is trained in place."""
    model = build_model(ModelConfig(), seed=0)
    pfc = make_pfc(model, 0)
    res = train(model, pfc, SP, tp, TINY_CP, ep, rp, 0, run_dir, resume=resume, log=lambda s: None, init=init)
    ck = torch.load(run_dir / "checkpoints" / "latest.pt", weights_only=False)
    return res, trainable(model, pfc), ck


@pytest.mark.parametrize("tp, ep", [(TINY_TP, TINY_EP), TINY_RESAMPLE], ids=["fixed_E", "resample_items"])
def test_resume_repeats_the_uninterrupted_run(tmp_path, monkeypatch, tp, ep):
    # uninterrupted: widen at step 0, last level passed at step 2, stop at 2 + 4 = 6
    res_a, params_a, ck_a = _run(tmp_path / "a", tp=tp, ep=ep)
    assert res_a["step"] == 6 and res_a["stop"] == "consolidated"
    assert [e["event"] for e in res_a["curriculum"]["events"]] == ["widen", "last_passed"]
    assert [e["step"] for e in ck_a["evals"]] == [0, 2, 4, 6]
    assert ck_a["history"]["level"] == [1] * 6
    assert (tmp_path / "a" / "checkpoints" / "final.pt").exists()
    assert len(list((tmp_path / "a" / "checkpoints").glob("widen_*.pt"))) == 1

    # crash during the 5th training step: latest.pt holds step 4 (saved before the evaluation at step 4)
    real = m2_train.train_step
    calls = {"n": 0}

    def crashing(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    monkeypatch.setattr(m2_train, "train_step", crashing)
    with pytest.raises(RuntimeError):
        _run(tmp_path / "b", tp=tp, ep=ep)
    monkeypatch.setattr(m2_train, "train_step", real)
    mid = torch.load(tmp_path / "b" / "checkpoints" / "latest.pt", weights_only=False)
    assert mid["step"] == 4 and [e["step"] for e in mid["evals"]] == [0, 2]

    res_b, params_b, ck_b = _run(tmp_path / "b", resume=True, tp=tp, ep=ep)
    assert res_b == res_a
    assert [n for n, _ in params_a] == [n for n, _ in params_b]
    for (n, pa), (_, pb) in zip(params_a, params_b):
        assert torch.equal(pa, pb), n
    assert not torch.equal(dict(params_a)["hpc.exit1.weight"], build_model(ModelConfig(), 0).exit1.weight)
    strip = lambda h: {k: v for k, v in h.items() if k != "sec"}
    np.testing.assert_equal(strip(ck_b["history"]), strip(ck_a["history"]))
    drop = lambda evs: [{k: v for k, v in e.items() if k != "seconds"} for e in evs]
    assert drop(ck_b["evals"]) == drop(ck_a["evals"])


def test_init_from_a_checkpoint_keeps_checkpoints_and_resumes_exactly(tmp_path, monkeypatch):
    _run(tmp_path / "src")
    src = torch.load(tmp_path / "src" / "checkpoints" / "final.pt", weights_only=False)
    tp = dataclasses.replace(TINY_TP, rules=("A1", "A2", "A3", "A5"))
    rp = dataclasses.replace(TINY_RP, keep_every=2)
    init = tmp_path / "src" / "checkpoints" / "final.pt"
    res_a, params_a, ck_a = _run(tmp_path / "a", tp=tp, rp=rp, init=init)
    ck_dir = tmp_path / "a" / "checkpoints"
    assert sorted(p.name for p in ck_dir.glob("step*.pt")) == [f"step{s:06d}.pt" for s in (0, 2, 4, 6)]
    start = torch.load(ck_dir / "step000000.pt", weights_only=False)
    assert start["step"] == 0 and set(start["params"]) == set(src["params"])
    for n, v in src["params"].items():                     # the run starts from the source's parameters
        assert torch.equal(start["params"][n], v), n
    assert start["optimizer"]["state"] == {}               # and a fresh optimizer
    step2 = torch.load(ck_dir / "step000002.pt", weights_only=False)
    assert not torch.equal(step2["params"]["pfc.gru.weight_ih"], src["params"]["pfc.gru.weight_ih"])

    real = m2_train.train_step
    calls = {"n": 0}

    def crashing(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("simulated crash")
        return real(*a, **kw)

    monkeypatch.setattr(m2_train, "train_step", crashing)
    with pytest.raises(RuntimeError):
        _run(tmp_path / "b", tp=tp, rp=rp, init=init)
    monkeypatch.setattr(m2_train, "train_step", real)
    res_b, params_b, ck_b = _run(tmp_path / "b", resume=True, tp=tp, rp=rp, init=init)   # init ignored on resume
    assert res_b == res_a
    for (n, pa), (_, pb) in zip(params_a, params_b):
        assert torch.equal(pa, pb), n
    drop = lambda evs: [{k: v for k, v in e.items() if k != "seconds"} for e in evs]
    assert drop(ck_b["evals"]) == drop(ck_a["evals"])
    for name in ("step000004.pt", "step000006.pt"):
        a = torch.load(ck_dir / name, weights_only=False)["params"]
        b = torch.load(tmp_path / "b" / "checkpoints" / name, weights_only=False)["params"]
        assert all(torch.equal(a[n], b[n]) for n in a), name


# --- variant mask_unseen_items ---------------------------------------------------------------------------------

def test_mask_unseen_items(model):
    tp = TrainParams(rules=("A1", "A3"), lengths=(2,), delays=(0,), batch=8, k_max=8)
    plain = draw_batch(model, SP, tp, make_rng(0, 4))
    masked = draw_batch(model, SP, dataclasses.replace(tp, mask_unseen_items=True), make_rng(0, 4))
    assert plain.cue_legal is None and plain.legal[:, :100].all()
    n = model.cfg.n_items
    assert not masked.legal[:, 80:100].any() and masked.legal[:, :80].all() and masked.legal[:, n:n + 3].all()
    assert masked.cue_legal.shape == (8, n + 3)
    assert not masked.cue_legal[:, 80:100].any() and masked.cue_legal[:, :80].all() and masked.cue_legal[:, n:].all()
    np.testing.assert_array_equal(masked.obs, plain.obs)         # same episodes

    # masked classes get no gradient from the answer and cue terms
    pfc = make_pfc(model, 0)
    ro = rollout(model, pfc, masked, labels=True)
    ro.y.retain_grad()
    ro.cue_logits.retain_grad()
    loss = losses(ro, masked, 1.0, 0.0)
    (loss["answer"] + loss["cue"]).backward()
    assert ro.cue_logits.grad[:, :, :80].abs().sum() > 0
    assert ro.y.grad[:, :, 80:100].abs().sum() == 0 and ro.cue_logits.grad[:, :, 80:100].abs().sum() == 0
