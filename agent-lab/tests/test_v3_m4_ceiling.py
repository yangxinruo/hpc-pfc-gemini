"""v3-M4 preparation, part 2 (tasks/v3_m4_ceiling.py): the scripted controller's check, the readers' targets and
derived answers, the baselines, a short reader run. The full run: scripts/v3_m4_ceiling.py."""

import dataclasses

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import load_json, preset_config
from hpcpfc_lab.tasks import v3_m4_ceiling as ce
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_space import ORACLE_STEPS, SPACE_RULES, SpaceParams, answer_offsets
from hpcpfc_lab.tasks.route_train import lattice_h

RP, SPP, CP = RouteParams(), SpaceParams(), ControllerParams()
PRM = ce.CeilingParams(train_lengths=(2, 4), eval_lengths=(2, 4, 6), n_train=48, n_eval=24, batch_max=32,
                       readers_per=1, steps=40, batch=64)
V = 100
OFF = answer_offsets(V, RP)


@pytest.fixture(scope="module")
def setup():
    model = build_model(preset_config("v3.3", n_a=16), 0)
    H = lattice_h(model)
    pools, evals, checks = {}, {}, {}
    for rule in SPACE_RULES:
        got = ce.collect(model, H, RP, SPP, CP, rule, PRM.train_lengths, "train", PRM.n_train, 0, "pool", PRM)
        pools[rule], checks[(rule, "pool")] = got["data"], got["check"]
        evals[rule] = {}
        for region in RP.regions:
            got = ce.collect(model, H, RP, SPP, CP, rule, PRM.eval_lengths, region, PRM.n_eval, 0, "eval", PRM)
            evals[rule][region], checks[(rule, region)] = got["data"], got["check"]
    return model, H, pools, evals, checks


def test_config_file():
    from scripts.v3_m4_ceiling import load_config

    cfg, rp, sp, cp, prm, raw = load_config("configs/v3/m4_space.json")
    m3 = load_json("configs/v3/m3_train.json")
    assert rp == RouteParams.from_dict(m3["route"]) and cfg.n_a == 16                  # v3-M3's environment
    assert sp == SpaceParams() and cp.blank_threshold == 0.5
    assert prm == dataclasses.replace(ce.CeilingParams(), sources=prm.sources)         # the file spells the defaults
    assert list(prm.sources) == ["learned_s0", "learned_s1", "learned_s2", "x32", "x32_16", "x64_32_16"]
    assert raw["ceiling"]["expect"]


def test_collect_checks_every_episode(setup):
    model, H, pools, evals, checks = setup
    for (rule, _), c in checks.items():
        assert ce.check_passes(c, rule, PRM) and c["steps"] == [ORACLE_STEPS[rule]] * 2
    n_delays = {"B1": 4, "B3": 4, "B4": 3}
    for rule in SPACE_RULES:
        assert len(pools[rule]["L"]) == 2 * n_delays[rule] * PRM.n_train
        assert len(evals[rule]["test"]["L"]) == 3 * n_delays[rule] * PRM.n_eval
        cells = pools[rule]["cells"]
        assert (cells[:, 2] == -1).all() if rule == "B1" else (cells >= 0).all()
        x = cells[:, 0] // 60                                                          # "me" is in the region
        assert x.max() <= 26 and (evals[rule]["test"]["cells"][:, 0] // 60).min() >= 34
    bad = dict(checks[("B1", "train")], cells_right=0)
    assert not ce.check_passes(bad, "B1", PRM)
    # another set of episodes for the test than for the readers' training
    assert not np.array_equal(pools["B1"]["cells"][:24], evals["B1"]["train"]["cells"][:24])


def test_targets_and_derived_answers(setup):
    _, _, pools, _, _ = setup
    for rule in SPACE_RULES:
        d = pools[rule]
        for style in ce.STYLES[rule]:
            labels, heads = ce.reader_targets(rule, style, d, RP, V)
            assert labels.shape == (len(d["L"]), len(heads)) and labels.min() >= 0
            assert all(labels[:, i].max() < n for i, n in enumerate(heads))
            assert ce.derived_correct(rule, style, labels, d, RP, V).all()             # the true labels are right
    assert ce.reader_targets("B3", "direct", pools["B3"], RP, V)[1] == (2,)
    assert ce.reader_targets("B3", "via_disp", pools["B3"], RP, V)[1] == (7, 15, 7, 15)
    assert ce.reader_targets("B4", "via_disp", pools["B4"], RP, V)[1] == (7, 15)
    with pytest.raises(ValueError):
        ce.reader_targets("B1", "via_disp", pools["B1"], RP, V)
    # B3: a wrong displacement that keeps the order of the two distances still gives the right answer; a tie does not
    d = {"rule": "B3", "disp": np.array([[1, 0]]), "disp_y": np.array([[0, 3]]), "answers": np.array([[OFF["near"], -1]])}
    shift = np.array([3, 7])
    said = lambda a, b: ce.derived_correct("B3", "via_disp", np.concatenate([np.array(a) + shift, np.array(b) + shift])[None], d, RP, V)[0]
    assert said([1, 0], [0, 3]) and said([0, -2], [3, 3]) and not said([2, 1], [0, 3]) and not said([0, 4], [0, 3])
    # B4: the direction of the named displacement; equal axes give no answer
    d = {"rule": "B4", "disp": np.array([[-2, 1]]), "answers": np.array([[OFF["dirs"] + 1, -1]])}       # west
    said = lambda a: ce.derived_correct("B4", "via_disp", (np.array(a) + shift)[None], d, RP, V)[0]
    assert said([-2, 1]) and said([-3, 0]) and not said([-2, 2]) and not said([1, 2])


def test_features_take_the_visits_a_rule_needs(setup):
    _, H, pools, _, _ = setup
    R = torch.arange(3600 * 2, dtype=torch.float32).reshape(3600, 2)
    assert ce.VISITS == {"B1": (0, 1), "B3": (0, 1, 2), "B4": (1, 2)}
    for rule, n in (("B1", 2), ("B3", 3), ("B4", 2)):
        X = ce.features(R, pools[rule])
        assert X.shape == (len(pools[rule]["L"]), 2 * n)
        first = pools[rule]["cells"][:, ce.VISITS[rule][0]]
        assert torch.equal(X[:, 0], R[torch.as_tensor(first), 0])


def test_baselines(setup):
    _, _, pools, evals, _ = setup
    b1 = ce.baselines(pools["B1"], evals["B1"], PRM)
    assert set(b1) == {"train", "test"} and b1["test"]["n"] == 2 * 4 * PRM.n_eval      # the trained L only
    assert 0 <= b1["test"]["majority"] < 0.3 and 0.2 < b1["test"]["me_empty_share"] < 0.7
    b3 = ce.baselines(pools["B3"], evals["B3"], PRM)["test"]
    d = evals["B3"]["test"]
    use = np.isin(d["L"], PRM.train_lengths)
    assert b3["route_order"] == pytest.approx(d["shortcut"][use].mean()) and b3["route_order"] > 0.6
    b4 = ce.baselines(pools["B4"], evals["B4"], PRM)["test"]
    assert b4["heading"] >= b4["shortcut_share"] > 0.5 and "route_order" not in b4
    sub = ce.subsets(evals["B3"]["test"], PRM)
    assert set(sub) == {"trained_L", "other_L", "shortcut", "no_shortcut", "me_empty", "me_landmark"}
    assert sub["trained_L"].sum() == sub["shortcut"].sum() + sub["no_shortcut"].sum() == use.sum()
    assert (evals["B3"]["test"]["L"][sub["other_L"]] == 6).all()
    assert set(ce.subsets(evals["B4"]["test"], PRM)) == {"trained_L", "other_L", "shortcut", "no_shortcut"}


def test_readers_and_summary(setup, tmp_path, monkeypatch):
    model, H, pools, evals, _ = setup
    (tmp_path / "lab").mkdir()
    gen = torch.Generator().manual_seed(0)
    torch.save({"weight": torch.randn(16, H.shape[1], generator=gen, dtype=torch.float64)}, tmp_path / "lab" / "p.pt")
    monkeypatch.setenv("HPC_PFC_RUNS", str(tmp_path))
    prm = dataclasses.replace(PRM, sources={"rand": "lab/p.pt"})
    tables = ce.load_r_tables(H, prm)
    R = tables["rand"]["R"]
    assert R.shape == (3600, 16) and R.dtype == torch.float32
    assert float(R.pow(2).mean().sqrt()) == pytest.approx(1.0, rel=1e-5)
    rows = ce.run_readers(tables, pools, evals, RP, V, prm, log=lambda m: None)
    assert len(rows) == 1 + 2 + 2 and {(r["rule"], r["style"]) for r in rows} == {
        ("B1", "direct"), ("B3", "direct"), ("B3", "via_disp"), ("B4", "direct"), ("B4", "via_disp")}
    for r in rows:
        assert 0 <= r["train|trained_L"] <= 1 and 0 <= r["test|other_L"] <= 1 and "test|heads" in r
        assert ("test|me_empty" in r) == (r["rule"] != "B4") and ("test|shortcut" in r) == (r["rule"] != "B1")
    summ = ce.summarize(rows, prm)
    assert set(summ) == {"rand|B1|direct", "rand|B3|direct", "rand|B3|via_disp", "rand|B4|direct", "rand|B4|via_disp"}
    e = summ["rand|B3|direct"]
    assert e["test_min"] == e["test"][0] and e["carries"] == (e["test_min"] >= prm.pass_acc)
    fake = [{"source": "s", "rule": "B1", "style": "direct", "reader": k, "train|trained_L": 1.0, "test|trained_L": a}
            for k, a in enumerate((0.99, 0.96))]
    assert ce.summarize(fake, prm)["s|B1|direct"]["carries"]
    fake[1]["test|trained_L"] = 0.5
    assert not ce.summarize(fake, prm)["s|B1|direct"]["carries"]
