"""Training the GRU PFC on the route tasks (hpcpfc_lab.tasks.route_train) and the v3-M3 checks without training
(hpcpfc_lab.tasks.v3_m3_check), on small settings."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.tasks.route import RULES, make_route_batch
from hpcpfc_lab.tasks.route_train import (draw_batch, eval_conditions, final_eval, final_report, learned_verdict,
                                          load_route_train_config, make_optimizer, make_route_pfc, periodic_eval,
                                          pooled, setup_exit1, train, train_step, trained_params)
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable
from hpcpfc_lab.tasks.v3_m3_check import (V3M3CheckParams, check_gradients, check_imitation, check_pipeline, criteria,
                                          gradient_paths, overfit)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "v3" / "m3_train.json"


def small_raw(**train) -> dict:
    """The training config cut down: no pretrained exit 1 (a random frozen one), few rules and lengths, tiny
    evaluations, a few steps."""
    raw = json.loads(CONFIG.read_text())
    raw["exit1"] = {"freeze": True}
    raw["train"].update({"rules": ["A2", "B0", "A1"], "lengths": [2, 3], "batch": 6, **train})
    raw["curriculum"] = {"levels": [[2, 3]], "criterion": 0.9, "patience": 3, "consolidate_steps": 100,
                         "max_steps": 6, "require_pass_at_stop": True}
    raw["eval"].update({"lengths": [2, 3], "every": 3, "n": 3, "final_n": 1, "batch_max": 16,
                        "periodic_splits": ["train"]})
    raw["run"] = {"checkpoint_every": 2, "log_every": 2, "keep_every": 4}
    return raw


@pytest.fixture(scope="module")
def cfg():
    return load_route_train_config(small_raw())


def setup(c, seed=0):
    model = build_model(c.model, seed)
    setup_exit1(model, c.exit1, seed)
    return model, make_route_pfc(model, seed)


def test_training_config_loads():
    c = load_route_train_config(CONFIG)
    assert c.model.memory == "slots" and c.model.ca3_code == "lattice" and c.model.n_a == 16
    assert c.model.replace(n_a=512) == load_route_train_config({**c.raw, "model": {}}).model      # v3.3 otherwise
    assert c.train.rules == RULES and c.train.lengths == (2, 3, 4, 6, 8) and c.train.k_range == (1, 6)
    assert c.curriculum.lengths(c.curriculum.last) == c.train.lengths
    assert c.eval.lengths[-1] == 12 and c.exit1["freeze"] and c.exit1["rms"] == 1.0
    assert len(c.curriculum.fail_check) == len(RULES)
    # the two changes the overfit check asked for: the labels after a deviation, the imitation terms' gradient path
    assert c.controller.rejoin == "direct" and c.controller.align == "jump" and c.train.hpc_grad == "answer_open"
    with pytest.raises(ValueError, match="hpc_grad"):
        load_route_train_config({**c.raw, "train": {**c.raw["train"], "hpc_grad": "everything"}})


def test_setup_exit1_loads_rescales_and_freezes(cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("HPC_PFC_RUNS", str(tmp_path))
    model = build_model(cfg.model, 0)
    W = torch.randn(model.cfg.d_r, model.n_h, dtype=torch.float64) * 7.0
    torch.save({"weight": W, "code": "v3.3", "p_seed": 0}, tmp_path / "p_seed0.pt")
    info = setup_exit1(model, {"pretrained": "p_seed{seed}.pt", "rms": 1.0, "freeze": True}, 0)
    assert info["rms_r"] == pytest.approx(1.0) and info["scale"] == pytest.approx(1.0 / info["rms_saved"])
    assert torch.allclose(model.exit1.weight, W * info["scale"]) and not model.exit1.weight.requires_grad
    pfc = make_route_pfc(model, 0)
    assert all(p is not model.exit1.weight for p in trained_params(model, pfc))
    assert "hpc.exit1.weight" in dict(trainable(model, pfc))            # still saved in checkpoints
    as_saved = setup_exit1(build_model(cfg.model, 0), {"pretrained": "p_seed{seed}.pt", "rms": None}, 0)
    assert as_saved["scale"] == 1.0 and as_saved["rms_r"] == pytest.approx(info["rms_saved"])
    torch.save({"weight": W, "p_seed": 3}, tmp_path / "p_seed1.pt")
    with pytest.raises(ValueError, match="pretrained with seed 3"):
        setup_exit1(build_model(cfg.model, 1), {"pretrained": "p_seed{seed}.pt"}, 1)
    # a resume only freezes: the checkpoint holds the weight
    m = build_model(cfg.model, 0)
    before = m.exit1.weight.clone()
    setup_exit1(m, {"pretrained": "p_seed{seed}.pt", "rms": 1.0, "freeze": True}, 0, load=False)
    assert torch.equal(m.exit1.weight, before) and not m.exit1.weight.requires_grad


def test_eval_conditions():
    c = load_route_train_config(CONFIG)
    conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max)
    by_split = {}
    for x in conds:
        by_split.setdefault(x["split"], []).append(x)
    assert set(by_split) == {"train", "test_region", "test_items", "test_both", "k_extrap"}
    assert len(by_split["train"]) == len(RULES) * len(c.eval.lengths)
    assert all(x["k_range"] == (1, 6) for x in by_split["train"])
    assert [(x["rule"], x["L"], x["k_range"]) for x in by_split["k_extrap"]] == [("A3", 8, (7, 8)), ("A3", 12, (7, 12))]
    assert {x["region"] for x in by_split["test_both"]} == {"test"}
    assert {x["items"] for x in by_split["test_both"]} == {"test"}
    only = eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max, ("train",))
    assert {x["split"] for x in only} == {"train"}


def test_train_step_updates_the_trained_parameters_only(cfg):
    model, pfc = setup(cfg)
    opt = make_optimizer(model, pfc, cfg.train)
    before = {n: p.detach().clone() for n, p in trainable(model, pfc)}
    mb = draw_batch(model, cfg.route, cfg.train, make_rng(0, 1))
    assert mb.B == cfg.train.batch and {g.rule for g in mb.groups} <= set(cfg.train.rules)
    r = train_step(model, pfc, opt, mb, cfg.train, cfg.controller)
    assert np.isfinite(r["total"]) and r["grad_norm"] > 0 and 0 <= r["episode_acc"] <= r["lenient_acc"] <= 1
    after = dict(trainable(model, pfc))
    assert torch.equal(after["hpc.exit1.weight"], before["hpc.exit1.weight"])
    assert all(not torch.equal(after[n], before[n]) for n in before if n.startswith("pfc."))


def test_evaluation_rows(cfg):
    model, pfc = setup(cfg)
    ev = periodic_eval(model, pfc, cfg, 0, 0)
    rows = ev["rows"]
    n_delay = 3
    assert len(rows) == len(cfg.train.rules) * len(cfg.eval.lengths) * n_delay            # the train split only
    for r in rows:
        assert r["n"] == 1 and 0 <= r["correct"] <= r["lenient"] <= r["n"] and r["split"] == "train"
        if r["rule"] == "B0":
            assert r["n_item"] + r["n_none"] == r["n"] and r["delay"] in cfg.route.b0_segments
        else:
            assert r["delay"] in cfg.route.delays
        assert ("n_right_count" in r) == (r["rule"] == "A1")
    acc = pooled(rows)
    assert set(acc) == {("train", rule, L) for rule in cfg.train.rules for L in cfg.eval.lengths}
    # evaluating does not move the training's random streams, and repeats itself
    state = torch.get_rng_state()
    again = periodic_eval(model, pfc, cfg, 0, 0)
    assert torch.equal(torch.get_rng_state(), state)
    assert [r["correct"] for r in again["rows"]] == [r["correct"] for r in rows]
    fe = final_eval(model, pfc, cfg, 0)
    assert {r["split"] for r in fe["rows"]} == {"train", "test_region", "test_items", "test_both"}   # no A3: no k_extrap
    assert all(len(r["ok"]) == r["n"] for r in fe["rows"])


def test_final_evaluation_with_test_objects_drawn_afresh(cfg):
    """scripts/v3_m3_reeval.py: "test" added to RouteParams.resample_sets. The test objects' episodes get their own
    embeddings; the splits before the first changed item set keep their episodes; nothing else changes."""
    raw = copy.deepcopy(cfg.raw)
    raw["route"]["resample_sets"] = ["train", "test"]
    fresh = load_route_train_config(raw)
    assert fresh.route.resample_sets == ("train", "test") and cfg.route.resample_sets == ("train",)
    assert fresh.model == cfg.model and fresh.train == cfg.train and fresh.eval == cfg.eval

    model, pfc = setup(cfg)
    E = model.cortex.E.detach().cpu().numpy()
    n_items = model.cfg.n_items
    fixed = make_route_batch("A1", 3, 0, 4, make_rng(0, 7), n_items, cfg.route, "train", "test", E)
    drawn = make_route_batch("A1", 3, 0, 4, make_rng(0, 7), n_items, fresh.route, "train", "test", E)
    lo, hi = cfg.route.item_sets["test"]
    assert fixed.E is None and drawn.E.shape == (4, n_items + 3, E.shape[1])
    assert np.array_equal(fixed.tokens, drawn.tokens) and (lo <= drawn.tokens[:, 1:-1]).all() \
        and (drawn.tokens[:, 1:-1] < hi).all()                                     # the same objects' indices
    assert np.allclose(np.abs(drawn.E[:, :n_items]), 1.0 / np.sqrt(E.shape[1]))    # fresh rows of E's distribution
    assert not np.allclose(drawn.E[0, :n_items], drawn.E[1, :n_items])             # of their own per episode
    assert np.array_equal(drawn.E[:, n_items:], np.broadcast_to(E[n_items:], drawn.E[:, n_items:].shape))   # markers

    own, again = final_eval(model, pfc, cfg, 0), final_eval(model, pfc, fresh, 0)
    key = lambda r: (r["split"], r["L"], r["rule"], r["delay_index"])
    assert [key(r) for r in own["rows"]] == [key(r) for r in again["rows"]]
    for a, b in zip(own["rows"], again["rows"]):
        assert a["n"] == b["n"]
        if a["split"] in ("train", "test_region"):
            assert a["ok"] == b["ok"]
    verdict, lines = final_report(again, fresh, raw, 0, {"step": 0, "stop": None})
    assert verdict == learned_verdict(again["rows"], list(cfg.train.lengths), 0.98)
    assert lines[0].startswith("final evaluation of seed 0 at step 0") and any("learned" in ln for ln in lines)


def test_learned_verdict():
    def row(split, rule, L, n, correct, **kw):
        return {"split": split, "rule": rule, "L": L, "n": n, "correct": correct, **kw}
    rows = [row("train", "A1", 2, 100, 99), row("train", "A1", 12, 100, 10), row("k_extrap", "A3", 8, 100, 0),
            row("train", "B0", 2, 100, 99, n_item=40, correct_item=40, n_none=60, correct_none=59),
            row("test_region", "A1", 2, 100, 98)]
    v = learned_verdict(rows, [2, 3, 4, 6, 8], 0.98)
    assert v["pass"] and v["n_cells"] == 4 and v["min"] == pytest.approx(0.98)      # L = 12 and k_extrap do not count
    rows[3].update(correct=97, correct_item=38)                                    # B0 with an item at 0.95
    v = learned_verdict(rows, [2, 3, 4, 6, 8], 0.98)
    assert not v["pass"] and v["failed"] == [("train", "B0", 2, "item", pytest.approx(0.95))]
    assert learned_verdict(rows, [2], 0.98, splits=["test_region"])["pass"]
    assert not learned_verdict([], [2], 0.98)["pass"]


def test_force_probability():
    tp = load_route_train_config(small_raw(force_start=0.8, force_steps=4)).train
    assert [tp.force_prob(s) for s in (0, 1, 2, 4, 9)] == pytest.approx([0.8, 0.6, 0.4, 0.0, 0.0])
    assert load_route_train_config(small_raw()).train.force_prob(0) == 0.0          # off unless asked for
    with pytest.raises(ValueError, match="force_start"):
        load_route_train_config(small_raw(force_start=1.5))


@pytest.mark.parametrize("forcing", [{}, {"force_start": 1.0, "force_steps": 5}], ids=["own_runs", "teacher_forcing"])
def test_resumed_run_repeats_the_uninterrupted_one(tmp_path, forcing):
    """6 steps in one go against 4 steps, then a resume from latest.pt to 6: the same parameters, history and
    evaluations; kept checkpoints and the final one are written. Also with teacher forcing on (its draws come from
    the training stream, which the checkpoint keeps)."""
    raw = small_raw(**forcing)
    c6 = load_route_train_config(raw)
    raw4 = copy.deepcopy(raw)
    raw4["curriculum"]["max_steps"] = 4
    c4 = load_route_train_config(raw4)
    quiet = lambda s: None

    def run(c, run_dir, resume=False):
        model, pfc = setup(c)
        res = train(model, pfc, c, 0, run_dir, resume=resume, log=quiet)
        return res, {n: p.detach().clone() for n, p in trainable(model, pfc)}

    res_a, params_a = run(c6, tmp_path / "a")
    run(c4, tmp_path / "b")
    res_b, params_b = run(c6, tmp_path / "b", resume=True)
    assert res_a["step"] == res_b["step"] == 6 and res_a["stop"] == res_b["stop"] == "max_steps"
    for n in params_a:
        assert torch.equal(params_a[n], params_b[n]), n
    hist = lambda d: json.loads((d / "history.json").read_text())
    ha, hb = hist(tmp_path / "a"), hist(tmp_path / "b")
    for k in ("total", "answer", "cmd", "cue", "episode_acc", "grad_norm", "force_frac"):
        assert ha[k] == hb[k], k
    assert (max(ha["force_frac"]) > 0) == bool(forcing) and ha["force_frac"][-1] == 0.0
    evals = lambda d: [(e["step"], [r["correct"] for r in e["rows"]]) for e in
                       json.loads((d / "evals.json").read_text())]
    assert evals(tmp_path / "a") == evals(tmp_path / "b") and [s for s, _ in evals(tmp_path / "a")] == [0, 3, 6]
    names = sorted(p.name for p in (tmp_path / "a" / "checkpoints").iterdir())
    assert names == ["final.pt", "latest.pt", "step000000.pt", "step000004.pt"]
    kept = torch.load(tmp_path / "a" / "checkpoints" / "step000004.pt", weights_only=False)
    assert kept["step"] == 4 and {"params", "optimizer", "numpy_rng", "torch_rng", "curriculum"} <= set(kept)


def test_paused_run_resumes_exactly(tmp_path):
    """train(hours=0) (stage C's cluster jobs): it pauses at the first step boundary after the step-0 evaluation,
    writes latest.pt and no final.pt; a resume then repeats the uninterrupted run."""
    c = load_route_train_config(small_raw())
    quiet = lambda s: None
    model, pfc = setup(c)
    res = train(model, pfc, c, 0, tmp_path / "p", log=quiet, hours=0.0)
    assert res["paused"] and res["step"] == 0 and res["stop"] is None
    assert not (tmp_path / "p" / "checkpoints" / "final.pt").exists()
    model, pfc = setup(c)
    res_p = train(model, pfc, c, 0, tmp_path / "p", resume=True, log=quiet)
    params_p = {n: p.detach().clone() for n, p in trainable(model, pfc)}
    model, pfc = setup(c)
    res_a = train(model, pfc, c, 0, tmp_path / "a", log=quiet)
    assert not res_p["paused"] and res_p["step"] == res_a["step"] == 6
    for n, p in trainable(model, pfc):
        assert torch.equal(p, params_p[n]), n


def test_second_phase_continues_a_finished_run(tmp_path):
    """train(start=, end_step=), the annealing phase: a new run that continues a finished one from its latest.pt.
    With the source's learning rate it repeats the uninterrupted longer run exactly; with a lower one it takes that
    rate, keeps the source's history and differs from then on. It stops at end_step whatever the stop rule says."""
    raw = small_raw()
    c6 = load_route_train_config(raw)
    raw4 = copy.deepcopy(raw)
    raw4["curriculum"]["max_steps"] = 4
    c4 = load_route_train_config(raw4)
    raw_low = copy.deepcopy(raw4)
    raw_low["train"]["lr"] = raw4["train"]["lr"] * 0.1
    c_low = load_route_train_config(raw_low)
    quiet = lambda s: None

    def run(c, run_dir, **kw):
        model, pfc = setup(c)
        res = train(model, pfc, c, 0, run_dir, log=quiet, **kw)
        return res, {n: p.detach().clone() for n, p in trainable(model, pfc)}

    res_a, params_a = run(c6, tmp_path / "a")
    res_b, _ = run(c4, tmp_path / "b")
    assert res_b["step"] == 4 and res_b["stop"] == "max_steps"
    start = tmp_path / "b" / "checkpoints" / "latest.pt"
    res_c, params_c = run(c4, tmp_path / "c", start=start, end_step=6)       # c4's own stop rule says stop at 4
    res_d, params_d = run(c_low, tmp_path / "d", start=start, end_step=6)
    assert res_c["step"] == res_d["step"] == 6 and res_c["stop"] == res_d["stop"] == "end_step"
    for n in params_a:
        assert torch.equal(params_a[n], params_c[n]), n
    assert any(not torch.equal(params_a[n], params_d[n]) for n in params_a)
    hist = lambda d: json.loads((tmp_path / d / "history.json").read_text())
    ha, hb, hc, hd = hist("a"), hist("b"), hist("c"), hist("d")
    assert hc["total"] == ha["total"] and hc["step"] == hd["step"] == list(range(6))
    assert hd["total"][:5] == ha["total"][:5] and hd["total"][5] != ha["total"][5]     # step 4 is the first changed
    assert hb["total"] == ha["total"][:4]
    lr = lambda d: torch.load(tmp_path / d / "checkpoints" / "final.pt", weights_only=False)["optimizer"]["param_groups"][0]["lr"]
    assert lr("c") == c4.train.lr and lr("d") == pytest.approx(0.1 * c4.train.lr)
    evals = lambda d: [e["step"] for e in json.loads((tmp_path / d / "evals.json").read_text())]
    assert evals("c") == evals("d") == [0, 3, 6]


def test_train_rejects_lengths_that_differ_from_the_stop_rule(tmp_path):
    raw = small_raw()
    raw["curriculum"]["levels"] = [[2, 3, 4]]
    c = load_route_train_config(raw)
    model, pfc = setup(c)
    with pytest.raises(ValueError, match="training lengths"):
        train(model, pfc, c, 0, tmp_path, log=lambda s: None)


def test_checks_without_training_pass_on_a_small_setting(cfg):
    prm = V3M3CheckParams(n_per_condition=2, groups_per_batch=3, reference_n_a=64, imitation_batches=1)
    model, _ = setup(cfg)
    res = {"pipeline": check_pipeline(model, cfg, prm, 0, rules=("B0", "A2")),
           "imitation": check_imitation(model, cfg, prm, 0), "gradients": check_gradients(model, cfg, prm, 0)}
    assert res["pipeline"]["n_conditions"] == 2 * 6 * 3 * 2 * 2          # rules x L x delays x regions x item sets
    verdicts = criteria(res, prm)
    verdicts.pop("imitation: every rule and training length drawn")      # this setting trains three rules
    assert all(verdicts.values()), [k for k, v in verdicts.items() if not v]
    assert res["gradients"]["frozen"] == ["hpc.exit1.weight"]


def test_overfit_runs(cfg):
    prm = V3M3CheckParams(overfit_per_rule=1, overfit_L=2, overfit_steps=3, overfit_tail=2)
    model, _ = setup(cfg)
    res = overfit(model, cfg, prm, 0, log=lambda s: None)
    assert res["n"] == len(cfg.train.rules) and len(res["history"]["total"]) == 3
    assert res["history"]["total"][-1] < res["history"]["total"][0]
    import dataclasses
    for mode in ("none", "all", "answer_closed"):       # the variants: the same forward values at the first step
        other = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, hpc_grad=mode))
        control = overfit(model, other, prm, 0, log=lambda s: None)
        assert control["history"]["total"][0] == res["history"]["total"][0], mode


def test_gradient_paths_measures_both_parts(cfg):
    prm = V3M3CheckParams(overfit_per_rule=1, overfit_L=2)
    model, _ = setup(cfg)
    res = gradient_paths(model, cfg, prm, 0, steps=2, every=2, log=lambda s: None)
    assert [r["step"] for r in res["rows"]] == [0, 2]
    for r in res["rows"]:
        assert set(r) == {"step", "answer_open", "answer_direct", "answer_hpc", "cmd_direct", "cmd_hpc", "cue_direct",
                          "cue_hpc"}
        assert all(np.isfinite(r[k]) and r[k] >= 0 for k in r if k != "step")
        assert r["cmd_direct"] > 0 and r["answer_direct"] > 0
