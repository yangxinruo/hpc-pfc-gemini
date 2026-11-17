"""The control "PFC alone" of v3-M3 (hpcpfc_lab.tasks.route_alone) and its checks without training
(hpcpfc_lab.tasks.v3_alone_check), on small settings."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES, make_route_batch, none_index, special_tokens
from hpcpfc_lab.tasks.route_alone import (AloneParams, alone_batch, alone_final_eval, alone_losses,
                                          alone_periodic_eval, alone_rollout, alone_score, alone_train_step,
                                          format_alone_eval, load_alone_config, n_scored, run_alone_eval, train_alone)
from hpcpfc_lab.tasks.route_alone_errors import KINDS, answers_by_due, kind_counts, run_alone_errors, said_slot
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_train import (FINAL_KEY, draw_batch, eval_conditions, eval_groups, final_eval,
                                          load_route_train_config, make_optimizer, make_route_pfc, pooled,
                                          setup_exit1, train)
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable
from hpcpfc_lab.tasks.v3_alone_check import (AloneCheckParams, check_gradients, check_lesion, check_main,
                                             check_reads, criteria, overfit_alone)

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "v3"
TRAINED = ("pfc.gru.", "pfc.R_p.", "pfc.R_r.", "pfc.U_y.")


def small_raw(**alone) -> dict:
    """The PFC-alone config cut down: a random frozen exit 1, few rules and lengths, tiny evaluations, 4 + 2 steps."""
    raw = json.loads((CONFIGS / "alone_train.json").read_text())
    raw["exit1"] = {"freeze": True}
    raw["train"].update({"rules": ["A2", "B0", "A1"], "lengths": [2, 3], "batch": 6})
    raw["alone"] = {"steps": 4, "anneal_steps": 2, "anneal_lr_scale": 0.1, **alone}
    raw["eval"].update({"lengths": [2, 3], "every": 3, "n": 3, "final_n": 1, "batch_max": 16,
                        "periodic_splits": ["train"]})
    raw["run"] = {"checkpoint_every": 2, "log_every": 2, "keep_every": 4}
    return raw


@pytest.fixture(scope="module")
def cfg():
    return load_alone_config(small_raw())


def setup(c, seed=0):
    model = build_model(c.base.model, seed)
    setup_exit1(model, c.base.exit1, seed)
    return model, make_route_pfc(model, seed)


def test_configs_differ_from_the_main_networks_only_where_they_say():
    main = load_route_train_config(CONFIGS / "m3_train.json")
    c = load_alone_config(CONFIGS / "alone_train.json")
    b = c.base
    assert b.model == main.model.replace(lesion="pfc_alone") and b.model.n_z == 128
    assert b.route.resample_sets == ("train", "test")
    assert b.route == load_route_train_config({**main.raw, "route": {**main.raw["route"],
                                                                    "resample_sets": ["train", "test"]}}).route
    assert b.exit1 == main.exit1 and b.run == main.run and b.seeds == main.seeds == [0, 1, 2]
    for k in ("rules", "lengths", "region", "items", "batch", "lr", "grad_clip", "k_max"):
        assert getattr(b.train, k) == getattr(main.train, k), k
    assert b.eval.every == 500 and b.eval.lengths == main.eval.lengths and b.eval.splits == main.eval.splits
    assert b.eval.final_n == main.eval.final_n and b.eval.batch_max == main.eval.batch_max
    assert (c.alone.steps, c.alone.anneal_steps, c.alone.total) == (25000, 3000, 28000)

    long = load_alone_config(CONFIGS / "alone_long.json")
    assert long.base.model == b.model.replace(n_a=32)
    assert long.base.train.lengths == (2, 3, 4, 6, 8, 12, 16, 20) and long.base.eval.lengths[-1] == 24
    assert max(long.base.eval.lengths) + 2 <= long.base.model.n_a          # an episode uses L + 2 CA1 cells
    assert long.alone == c.alone and long.base.route.delays == b.route.delays

    with pytest.raises(ValueError, match="lesion"):
        load_alone_config(main.raw)


def test_learning_rate_schedule():
    ap = AloneParams(steps=4, anneal_steps=2, anneal_lr_scale=0.1)
    assert [ap.lr(s, 1e-3) for s in range(6)] == pytest.approx([1e-3] * 4 + [1e-4] * 2) and ap.total == 6
    with pytest.raises(ValueError):
        AloneParams(anneal_lr_scale=0.0)


@pytest.mark.parametrize("rule", RULES)
def test_scored_steps_and_targets(cfg, rule):
    model, _ = setup(cfg)
    E = model.cortex.E.detach().cpu().numpy()
    L = 3
    g = make_route_batch(rule, L, 1 if rule == "B0" else 5, 4, make_rng(0, 3), model.cfg.n_items, cfg.base.route,
                         "train", "train", E)
    short = make_route_batch("A3", 2, 0, 2, make_rng(0, 4), model.cfg.n_items, cfg.base.route, "train", "train", E)
    ab = alone_batch(merge_routes([g, short], E))
    n = n_scored(rule, L)
    assert n == (L + 2 if rule in REPLAY_RULES else 1)
    first = g.t_query + (1 if rule in ("A2", "B2") else 0)                 # the step after the one that shows X
    assert first == g.t_act and (ab.first[:4] == first).all() and (ab.last[:4] == first + n - 1).all()
    tgt = ab.target[:, :4]
    assert (tgt[first:first + n].T == g.answers[:, :n]).all()
    assert (tgt[:first] == -1).all() and (tgt[first + n:] == -1).all()
    assert ab.mb.T == max(first + n, short.t_act + 1) < max(g.T, short.T)   # cut after the last answer
    assert ab.live[:, 0].sum() == first + n and ab.live[:, -1].sum() == short.t_act + 1
    assert ab.scored.sum(axis=0).tolist() == [n] * 4 + [1] * 2
    if rule == "A1":
        assert (g.answers == g.tokens).all()
    if rule == "A5":
        assert (g.answers == g.tokens[:, ::-1]).all()


def test_score_and_loss_follow_the_targets(cfg):
    model, pfc = setup(cfg)
    ab = alone_batch(draw_batch(model, cfg.base.route, cfg.base.train, make_rng(0, 1)))
    pred = np.where(ab.scored, ab.target, 7)
    sc = alone_score(pred, ab)
    assert sc["episode_correct"].all() and sc["answer_acc"] == 1.0 and (sc["n_right"] == sc["n_scored"]).all()
    b = int(np.argmax(sc["n_scored"]))                 # one wrong answer in a replay: that episode alone is wrong
    pred[ab.last[b], b] = (pred[ab.last[b], b] + 1) % 5
    sc = alone_score(pred, ab)
    assert sc["episode_correct"].sum() == ab.mb.B - 1 and not sc["episode_correct"][b]
    assert sc["n_right"][b] == sc["n_scored"][b] - 1
    with torch.no_grad():
        ro = alone_rollout(model, pfc, ab)
        ls = alone_losses(ro, ab, model.cfg.activity_cost)
    assert ro.y.shape[:2] == ab.target.shape and ro.z.shape[0] == ab.mb.T
    assert float(ls["total"]) == pytest.approx(float(ls["answer"]) + model.cfg.activity_cost * float(ls["activity"]))
    assert abs(float(ls["answer"]) - np.log(ro.y.shape[-1])) < 0.5          # a fresh PFC is near chance


def test_train_step_updates_the_gru_the_readers_and_the_answer_head_only(cfg):
    model, pfc = setup(cfg)
    opt = make_optimizer(model, pfc, cfg.base.train)
    before = {n: p.detach().clone() for n, p in trainable(model, pfc)}
    mb = draw_batch(model, cfg.base.route, cfg.base.train, make_rng(0, 1))
    r = alone_train_step(model, pfc, opt, mb, cfg.base.train.grad_clip)
    assert np.isfinite(r["total"]) and r["grad_norm"] > 0 and 0 <= r["episode_acc"] <= r["answer_acc"] <= 1
    assert r["T"] < mb.T
    for n, p in trainable(model, pfc):
        assert torch.equal(p, before[n]) != n.startswith(TRAINED), n


def test_final_evaluation_draws_the_main_networks_episodes(cfg):
    """With the same blocks "route" and "eval" the final evaluation's episodes are those of the main network's (the
    lesion and the scoring differ, the draws do not)."""
    raw_main = copy.deepcopy(cfg.raw)
    raw_main["model"]["lesion"] = "none"
    main = load_route_train_config(raw_main)
    b = cfg.base
    model, pfc = setup(cfg)
    main_model = build_model(main.model, 0)
    draw = lambda m, c: eval_groups(m, c.route, eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max),
                                    [c.eval.final_n] * 3, make_rng(0, FINAL_KEY, 0), c.eval.batch_max)
    mine, theirs = draw(model, b), draw(main_model, main)
    assert len(mine) == len(theirs) > 0
    for (ci, di, g), (cj, dj, h) in zip(mine, theirs):
        assert (ci, di, g.rule, g.L, g.D) == (cj, dj, h.rule, h.L, h.D)
        assert np.array_equal(g.tokens, h.tokens) and np.array_equal(g.route, h.route)
        assert np.array_equal(g.answers, h.answers) and np.array_equal(g.E, h.E)
    fe = alone_final_eval(model, pfc, b, 0)
    assert {r["split"] for r in fe["rows"]} == {"train", "test_region", "test_items", "test_both"}
    assert len(fe["rows"]) == len(mine) and all(len(r["ok"]) == r["n"] == 1 for r in fe["rows"])
    for r in fe["rows"]:
        assert 0 <= r["correct"] <= r["n"] and 0 <= r["answers_right"] <= r["answers"]
        assert r["answers"] == r["n"] * n_scored(r["rule"], r["L"])
        assert ("pos_right" in r) == (r["rule"] in REPLAY_RULES) and ("has_item" in r) == (r["rule"] == "B0")
        if r["rule"] in REPLAY_RULES:
            assert len(r["pos_right"]) == r["L"] + 2 and sum(r["pos_right"]) == r["answers_right"]
    assert set(pooled(fe["rows"])) == {(s, rule, L) for s in ("train", "test_region", "test_items", "test_both")
                                       for rule in b.train.rules for L in b.eval.lengths}
    lines = format_alone_eval(fe, b.eval, b.train.rules)
    assert any("A1 per answer" in ln for ln in lines) and any("B0 empty" in ln for ln in lines)
    # evaluating does not move the training's random streams, and repeats itself
    state = torch.get_rng_state()
    a, again = alone_periodic_eval(model, pfc, b, 0, 0), alone_periodic_eval(model, pfc, b, 0, 0)
    assert torch.equal(torch.get_rng_state(), state)
    assert [r["correct"] for r in a["rows"]] == [r["correct"] for r in again["rows"]]


def test_evaluation_in_chunks_runs_the_same_episodes(cfg):
    """Drawing and running a few conditions at a time changes no episode; without PFC's noise it changes no outcome
    either (with noise, which draw an episode gets depends on the packing). The same for the main network's
    evaluation (tasks.route_train.run_eval)."""
    raw = copy.deepcopy(cfg.raw)
    raw["model"]["noise_sigma"] = 0.0
    raw["eval"]["final_n"] = 2
    quiet = load_alone_config(raw)
    model, pfc = setup(quiet)
    whole = alone_final_eval(model, pfc, quiet.base, 0)["rows"]
    parts = alone_final_eval(model, pfc, quiet.base, 0, chunk=5)["rows"]
    strip = lambda rows: [{k: v for k, v in r.items()} for r in rows]
    assert strip(whole) == strip(parts) and len(whole) == 4 * 3 * 2 * 3
    noisy_model, noisy_pfc = setup(cfg)
    a = alone_final_eval(noisy_model, noisy_pfc, cfg.base, 0)["rows"]
    b = alone_final_eval(noisy_model, noisy_pfc, cfg.base, 0, chunk=1)["rows"]
    assert [(r["split"], r["L"], r["rule"], r["delay_index"], r.get("has_item")) for r in a] \
        == [(r["split"], r["L"], r["rule"], r["delay_index"], r.get("has_item")) for r in b]
    main_raw = copy.deepcopy(raw)
    main_raw["model"]["lesion"] = "none"
    main = load_route_train_config(main_raw)
    main_model = build_model(main.model, 0)
    setup_exit1(main_model, main.exit1, 0)
    main_pfc = make_route_pfc(main_model, 0)
    assert final_eval(main_model, main_pfc, main, 0)["rows"] == final_eval(main_model, main_pfc, main, 0, chunk=4)["rows"]
    with pytest.raises(ValueError, match="chunk"):
        alone_final_eval(model, pfc, quiet.base, 0, chunk=0)
    assert load_alone_config(CONFIGS / "alone_train.json").alone.final_chunk == 12
    assert load_alone_config(CONFIGS / "alone_long.json").alone.final_chunk == 12


def test_resumed_and_paused_runs_repeat_the_uninterrupted_one(tmp_path):
    """4 + 2 steps in one go; against 4 steps then a resume into the annealing; against a run paused by its deadline
    at step 0 and resumed: the same parameters, history and evaluations; the learning rate drops after step 4."""
    c6 = load_alone_config(small_raw())
    c4 = load_alone_config(small_raw(anneal_steps=0))
    quiet = lambda s: None

    def run(c, run_dir, **kw):
        model, pfc = setup(c)
        res = train_alone(model, pfc, c, 0, run_dir, log=quiet, **kw)
        return res, {n: p.detach().clone() for n, p in trainable(model, pfc)}

    res_a, params_a = run(c6, tmp_path / "a")
    res_4, _ = run(c4, tmp_path / "b")
    res_b, params_b = run(c6, tmp_path / "b", resume=True)
    res_p, _ = run(c6, tmp_path / "c", deadline=0.0)
    assert res_p == {"step": 0, "stop": None, "paused": True}
    assert not (tmp_path / "c" / "checkpoints" / "final.pt").exists()
    res_c, params_c = run(c6, tmp_path / "c", resume=True)
    assert res_4 == {"step": 4, "stop": "steps"} and res_a == res_b == res_c == {"step": 6, "stop": "steps"}
    for n in params_a:
        assert torch.equal(params_a[n], params_b[n]) and torch.equal(params_a[n], params_c[n]), n
    hist = lambda d: json.loads((tmp_path / d / "history.json").read_text())
    ha = hist("a")
    for k in ("total", "answer", "episode_acc", "grad_norm", "lr"):
        assert ha[k] == hist("b")[k] == hist("c")[k], k
    assert ha["lr"] == pytest.approx([c6.base.train.lr] * 4 + [0.1 * c6.base.train.lr] * 2)
    evals = lambda d: [(e["step"], [r["correct"] for r in e["rows"]]) for e in
                       json.loads((tmp_path / d / "evals.json").read_text())]
    assert evals("a") == evals("b") == evals("c") and [s for s, _ in evals("a")] == [0, 3, 6]
    names = sorted(p.name for p in (tmp_path / "a" / "checkpoints").iterdir())
    assert names == ["final.pt", "latest.pt", "step000000.pt", "step000004.pt"]
    # the command head, the cue head and exit 1 are where they started
    model, pfc = setup(c6)
    for n, p in trainable(model, pfc):
        assert torch.equal(p, params_a[n]) != n.startswith(TRAINED), n


def test_checks_without_training_pass_on_a_small_setting(cfg):
    prm = AloneCheckParams(read_batches=1, read_batch=24, lesion_batch=24)
    model, _ = setup(cfg)
    res = {"reads": check_reads(model, cfg, prm, 0), "lesion": check_lesion(model, cfg, prm, 0),
           "gradients": check_gradients(model, cfg, prm, 0)}
    verdicts = criteria(res, prm)
    assert all(verdicts.values()), [k for k, v in verdicts.items() if not v]
    assert res["reads"]["acc"] == 1.0 and res["reads"]["late_right"] == 0
    assert res["lesion"]["lesioned"]["moved_frac"] == 0.0 < res["lesion"]["intact"]["moved_frac"]
    assert res["gradients"]["frozen"] == ["hpc.exit1.weight"]


def test_main_networks_checkpoint_with_more_ca1_cells_and_under_the_lesion(cfg, tmp_path, monkeypatch):
    """check_main on a (hardly trained) main-network run: the checkpoint loads into models with other N_a and with
    the lesion, and more CA1 cells change no episode's outcome."""
    monkeypatch.setenv("HPC_PFC_RUNS", str(tmp_path))
    raw = json.loads((CONFIGS / "m3_train.json").read_text())
    raw["exit1"] = {"freeze": True}
    raw["train"].update({"rules": ["A2", "B0", "A1"], "lengths": [2, 3], "batch": 6})
    raw["curriculum"] = {"levels": [[2, 3]], "max_steps": 2}
    raw["eval"].update({"lengths": [2, 3], "every": 2, "n": 3, "final_n": 1, "batch_max": 16,
                        "periodic_splits": ["train"]})
    raw["run"] = {"checkpoint_every": 2, "log_every": 2, "keep_every": None}
    main = load_route_train_config(raw)
    run = tmp_path / "main_s0"
    model = build_model(main.model, 0)
    setup_exit1(model, main.exit1, 0)
    train(model, make_route_pfc(model, 0), main, 0, run, log=lambda s: None)
    (run / "run_meta.json").write_text(json.dumps({"config": raw, "seed": 0}))
    prm = AloneCheckParams(main_final_n=2, main_splits=("train",), main_n_a=32)
    res = check_main(cfg, prm, 0, run)
    assert res["step"] == 2 and res["n"] == 3 * 2 * 3 * 2 and (res["n_a"], res["wide_n_a"]) == (16, 32)
    assert res["episodes_differ"] == 0 and res["rows_same"] == res["n_rows"]
    assert set(res["lesioned_alone"]) == set(RULES)
    with pytest.raises(ValueError, match="seed"):
        check_main(cfg, prm, 1, run)


def test_overfit_runs(cfg):
    prm = AloneCheckParams(overfit_per_rule=1, overfit_L=2, overfit_steps=3, overfit_tail=2)
    model, _ = setup(cfg)
    res = overfit_alone(model, cfg, prm, 0, log=lambda s: None)
    assert res["n"] == len(cfg.base.train.rules) and len(res["history"]["total"]) == 3
    assert res["history"]["total"][-1] < res["history"]["total"][0]


def test_wrong_answers_are_placed_on_the_route(cfg):
    """tasks.route_alone_errors: the slot of a said item, the kinds of a count matrix, and the rows of an evaluation,
    whose diagonal repeats run_alone_eval's right answers on the same episodes."""
    sp, none = special_tokens(100), none_index(100)
    tokens = np.array([[sp["BEGIN"], 7, 3, sp["END"]], [sp["BEGIN"], 5, 9, sp["END"]]])
    assert said_slot(np.array([3, 42]), tokens, none).tolist() == [2, 4]            # slot 2; an object not on the route
    assert said_slot(np.array([none, sp["BEGIN"]]), tokens, none).tolist() == [5, 0]
    assert said_slot(np.array([sp["END"], 7]), tokens, none).tolist() == [3, 4]     # 7 is on the other route only

    m = np.zeros((5, 6), dtype=int)                 # L = 2: rows BEGIN, o_1, o_2, END, "nothing is due"
    m[0, 0], m[1, 1], m[4, 5] = 2, 3, 6             # right
    m[1, 2], m[4, 1] = 2, 1                         # another object of the route
    m[2, 0], m[2, 3] = 1, 1                         # a marker
    m[1, 4], m[2, 5] = 4, 5                         # an object that is not on the route; "nothing"
    assert kind_counts(m) == {"right": 11, "route_object": 3, "marker": 2, "off_route": 4, "nothing": 5}
    assert sum(kind_counts(m).values()) == m.sum() and set(kind_counts(m)) == set(KINDS)
    run = {"run": "a", "series": "s", "rows": [{"rule": "A2", "L": 2, "due_said": m.tolist()}]}
    assert answers_by_due([run], "object") == {("s", "A2", 2): [3 / 16]}         # rows o_1, o_2: 3 right of 9 + 7
    assert answers_by_due([run], "marker") == {("s", "A2", 2): [1.0]}            # rows BEGIN, END: 2 right of 2
    with pytest.raises(ValueError, match="due"):
        answers_by_due([run], "nothing")

    raw = copy.deepcopy(cfg.raw)
    raw["train"]["rules"] = ["A1", "A3", "A5", "B0", "B2"]
    c = load_alone_config(raw).base
    model, pfc = setup(load_alone_config(raw))
    conds = eval_conditions(c.eval, c.route, c.train.rules, c.train.k_max, ["train"])
    args = lambda: (model, pfc, c.route, conds, [3, 2, 2], make_rng(0, FINAL_KEY, 0), 5, c.eval.batch_max)
    ev = run_alone_eval(*args(), chunk=3)
    er = run_alone_errors(*args(), chunk=3)
    assert len(er) == len(ev) == 2 * 5 * 3
    for a, b in zip(ev, er):
        L, m = a["L"], np.asarray(b["due_said"])
        assert (a["split"], L, a["rule"], a["delay_index"], a["n"], a["correct"]) \
            == (b["split"], b["L"], b["rule"], b["delay_index"], b["n"], b["correct"])
        assert m.shape == (L + 3, L + 4) and m.sum() == a["answers"]
        assert kind_counts(m)["right"] == a["answers_right"]
        if a["rule"] in REPLAY_RULES:
            assert (m[:L + 2].sum(axis=1) == a["n"]).all() and m[L + 2].sum() == 0      # every slot is due once
            assert b["replay"]
        elif a["rule"] == "A3":
            assert m[1:L + 1].sum() == a["n"]                                           # the k-th object is due
        elif a["rule"] == "B0":
            assert m[L + 2].sum() == a["n_none"] and m[:L + 2].sum() == a["n_item"]
        else:
            assert np.asarray(b["x_said"]).sum() == a["n"] and "x_said" not in er[0]
