"""v3-M4 preparation, part 1 (model/v3_m4_exit1.py and the xy formats of model/v3_m2_exit1.py): the formats that
repeat along x with the shift between the regions, their fit, the comparison of the two halves, the "seen" test
pairs, and the swap into a model's exit 1. The full runs: scripts/v3_m4_exit1.py, scripts/v3_m4_swap_r.py."""

import json

import numpy as np
import pytest
import torch

from hpcpfc_lab.model import v3_m0_exit1 as m0
from hpcpfc_lab.model import v3_m2_exit1 as ex
from hpcpfc_lab.model import v3_m4_exit1 as m4
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import load_json, preset_config
from hpcpfc_lab.tasks.route_train import lattice_h, setup_exit1

RAW = load_json("configs/v3/m4_exit1.json")
PRM = ex.Exit1M2Params.from_dict({**RAW["exit1"], "readers_per": 1, "steps": 30, "batch": 64, "n_eval": 500})
SHIFT = RAW["m4"]["shift"]
SIDE, D_R = 60, 16


@pytest.fixture(scope="module")
def setup():
    model = build_model(preset_config("v3.3"), 0)
    feat, rms = m0.h_features(model)
    return model, feat, rms


def targets(kind):
    return ex.format_targets(kind, PRM, SIDE, D_R).reshape(SIDE, SIDE, D_R)


def test_config():
    assert RAW["preset"] == "v3.3" and not {k for k in RAW["model"] if not k.startswith("_")}
    assert PRM.formats == ("x32", "x32_16", "x64_32_16") and PRM.targets == ("cells", "sites", "shifts")
    assert PRM.xy_formats["x32_16"] == {"x": (32.0, 16.0), "y": (64.0, 32.0, 16.0)}
    assert len({tuple(s["y"]) for s in PRM.xy_formats.values()}) == 1          # y is the same in every format
    m2 = ex.Exit1M2Params()                                                     # everything else is v3-M2's
    for k in ("cells_regions", "site_regions", "site_gap", "site_origin", "n_sites", "disp_max", "hidden", "lr",
              "ridge", "pass_acc"):
        assert getattr(PRM, k) == getattr(m2, k)
    xs_tr, _ = m4.site_coords(PRM, PRM.site_regions["train"])
    xs_te, ys = m4.site_coords(PRM, PRM.site_regions["test"])
    assert np.all(xs_te - xs_tr == SHIFT) and list(ys) == [2, 10, 18, 26, 34, 42, 50, 58]


def test_xy_formats_are_validated():
    with pytest.raises(ValueError):
        ex.Exit1M2Params(formats=("x32",))                                      # not defined
    with pytest.raises(ValueError):
        ex.Exit1M2Params(xy_formats={"periodic": {"x": (32.0,), "y": (64.0,)}})   # a built-in name
    with pytest.raises(ValueError):
        ex.Exit1M2Params(xy_formats={"a": {"x": (32.0,)}})                      # no y
    wide = ex.Exit1M2Params(xy_formats={"a": {"x": (32.0, 16.0, 8.0), "y": (64.0, 32.0, 16.0)}})
    assert ex.format_targets("a", wide, SIDE, 12).shape == (SIDE * SIDE, 12)
    with pytest.raises(ValueError):
        ex.format_targets("a", wide, SIDE, 10)                                  # 12 components do not fit in 10


def test_format_layout():
    T = targets("x32")
    x, y = np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij")
    assert np.allclose(T[..., 0], np.cos(2 * np.pi * x / 32)) and np.allclose(T[..., 1], np.sin(2 * np.pi * x / 32))
    assert np.allclose(T[..., 2], np.cos(2 * np.pi * y / 64)) and np.allclose(T[..., 7], np.sin(2 * np.pi * y / 16))
    assert not T[..., 8:].any()                                                 # the components left over are 0
    assert not targets("x32_16")[..., 10:].any() and not targets("x64_32_16")[..., 12:].any()
    # the example of the plan: the sites (10, 18) and (42, 18)
    assert np.allclose(T[10, 18, :2], [-0.3827, 0.9239], atol=1e-4) and np.allclose(T[10, 18], T[42, 18])


def test_x_repeats_with_the_shift_and_y_does_not_alias():
    for kind in ("x32", "x32_16"):
        T = targets(kind)
        assert np.allclose(T[:SIDE - SHIFT], T[SHIFT:])                         # r(x + 32, y) = r(x, y)
        assert m4.half_match(T, SHIFT, PRM)["half_rms"] < 1e-12
        # within the training x range no two x have the same code, and no two y anywhere
        nx = len(PRM.xy_formats[kind]["x"]) * 2
        cx = T[:30, 0, :nx]
        cy = T[0, :, nx:]
        for c in (cx, cy):
            d = np.linalg.norm(c[:, None] - c[None], axis=-1) + np.eye(len(c))
            assert d.min() > 0.05
    C = targets("x64_32_16")
    h = m4.half_match(C, SHIFT, PRM)
    assert h["half_rms"] > 0.5 and h["half_sites"] > 0.5                        # the control does not repeat
    assert np.allclose(C[..., 2:6], targets("x32_16")[..., :4])                 # it adds the period 64 to x only


def test_fit_and_halves(setup):
    model, feat, _ = setup
    for kind, repeats in (("x32", True), ("x32_16", True), ("x64_32_16", False)):
        proj, r2 = ex.fit_format(feat, kind, PRM, SIDE, D_R)
        assert r2 > 0.999
        used = 2 * sum(len(v) for v in PRM.xy_formats[kind].values())
        assert not proj.weight[used:].any() and proj.weight[:used].abs().sum() > 0   # zero targets give zero rows
        R = ex.r_map(feat, proj)
        res = m4.fit_residual(R, targets(kind), PRM)
        assert res["resid_all"] < 0.03
        assert abs(res["resid_train"] - res["resid_test"]) < 0.002              # the two halves are fitted alike
        assert set(res) == {"resid_all", "resid_train", "resid_test", "resid_sites_train", "resid_sites_test"}
        h = m4.half_match(R, SHIFT, PRM)
        assert (h["half_rms"] < 0.01 and h["half_sites"] < 0.01) if repeats else h["half_rms"] > 0.5


def test_seen_pairs(setup):
    model, feat, _ = setup
    ia, ib, _ = ex.eval_pairs("sites", PRM.region("sites", "test"), PRM, SIDE)
    assert m4.seen_mask(ia, ib, SHIFT, PRM, SIDE).all()                         # every test site is a shifted one
    ia, ib, _ = ex.eval_pairs("cells", PRM.region("cells", "test"), PRM, SIDE)
    seen = m4.seen_mask(ia, ib, SHIFT, PRM, SIDE)
    assert np.array_equal(seen, (ia // SIDE >= 32) & (ib // SIDE >= 32)) and 0.8 < seen.mean() < 1
    proj, _ = ex.fit_format(feat, "x32_16", PRM, SIDE, D_R)
    rows = ex.run_source(feat, proj, "x32_16", 0, PRM, SIDE, log=lambda m: None, extra=lambda reader, target:
                         m4.seen_accuracy(reader, feat, target, SHIFT, PRM, SIDE))
    assert len(rows) == 3 * 2 and all({"acc_test_seen", "acc_test_unseen", "seen_share"} <= set(r) for r in rows)
    site = [r for r in rows if r["target"] == "sites"][0]
    assert site["seen_share"] == 1.0 and site["acc_test_unseen"] is None
    assert site["acc_test_seen"] == pytest.approx(site["acc_test"])
    cell = [r for r in rows if r["target"] == "cells"][0]
    assert cell["acc_test"] == pytest.approx(cell["seen_share"] * cell["acc_test_seen"]
                                             + (1 - cell["seen_share"]) * cell["acc_test_unseen"], abs=1e-6)


def test_reference_rows(tmp_path):
    def run(name, rows, stats, maps):
        d = tmp_path / name
        d.mkdir()
        (d / "results.json").write_text(json.dumps({"rows": rows, "format_stats": stats}))
        np.savez_compressed(d / "r_maps.npz", **maps)
        return d

    row = lambda source, target, acc: {"source": source, "p_seed": 0, "target": target, "stage": "reader",
                                       "reader": 0, "acc_train": 1.0, "acc_test": acc}
    a = run("a", [row("learned", "cells", 0.9), row("learned", "sites", 0.5)], {"learned|0": {"new_codes": 2.0}},
            {"learned_0": targets("x64_32_16")})
    b = run("b", [row("learned", "sites", 0.1), row("learned", "shifts", 0.7)], {"learned|0": {"new_codes": 9.0}}, {})
    rows, stats = m4.reference([a, b], SHIFT, PRM)
    assert [(r["target"], r["acc_test"]) for r in rows] == [("cells", 0.9), ("sites", 0.5), ("shifts", 0.7)]
    assert stats["learned|0"]["new_codes"] == 2.0 and stats["learned|0"]["half_rms"] > 0.5


def test_swap_into_exit1_keeps_the_rms(setup, tmp_path, monkeypatch):
    model, feat, rms = setup
    model = build_model(preset_config("v3.3", n_a=16), 1)                       # another seed: h does not depend on it
    proj, r2 = ex.fit_format(feat, "x32", PRM, SIDE, D_R)
    (tmp_path / "lab" / "fmt").mkdir(parents=True)
    torch.save({"weight": proj.weight.detach().to(torch.float64) / rms, "format": "x32"},
               tmp_path / "lab" / "fmt" / "exit1_x32.pt")
    monkeypatch.setenv("HPC_PFC_RUNS", str(tmp_path))
    info = setup_exit1(model, {"pretrained": "lab/fmt/exit1_x32.pt", "rms": 1.0, "freeze": True}, 1)
    assert info["rms_r"] == pytest.approx(1.0) and info["rms_saved"] == pytest.approx(0.5, abs=0.01)
    assert not model.exit1.weight.requires_grad
    R = model.exit1(lattice_h(model)).detach().numpy().reshape(SIDE, SIDE, D_R)
    assert m4.half_match(R, SHIFT, PRM)["half_rms"] < 0.01                      # the scaled r still repeats
    assert np.allclose(R / info["scale"], targets("x32"), atol=0.1)             # and is the format, on this seed too


def test_which_half():
    # a format that repeats with the shift cannot tell the regions apart on held-out places; the control can
    rep = m4.which_half(targets("x32_16"), SHIFT, PRM, seed=0, steps=300)
    ctl = m4.which_half(targets("x64_32_16"), SHIFT, PRM, seed=0, steps=300)
    assert rep["half_pairs"] == (SIDE - SHIFT) * SIDE
    assert abs(rep["half_acc_test"] - 0.5) < 0.05 and ctl["half_acc_test"] > 0.99


def test_swap_summary():
    from scripts.v3_m4_swap_r import by_rule, summary_lines, totals

    pairs = [{"split": "train", "L": 2, "rule": "A1", "n": 10, "correct": 9, "base": 10, "lost": 1, "gained": 0},
             {"split": "train", "L": 12, "rule": "A1", "n": 10, "correct": 0, "base": 0, "lost": 0, "gained": 0},
             {"split": "test_region", "L": 4, "rule": "B0", "n": 10, "correct": 8, "base": 7, "lost": 1, "gained": 2}]
    t = totals(pairs, [2, 4])                                                   # the untrained L = 12 is left out
    assert t["train"] == {"n": 10, "wrong_base": 0, "wrong": 1, "lost": 1, "gained": 0}
    assert t["test_region"] == {"n": 10, "wrong_base": 3, "wrong": 2, "lost": 1, "gained": 2}
    r = by_rule(pairs, [2, 4], ["A1", "B0", "B2"])
    assert r == {"A1": 0.9, "B0": 0.8, "B2": None}
    lines = summary_lines({"none": {"totals": t, "by_rule": r}}, ["train", "test_region"], ["A1", "B0", "B2"])
    assert "1 of 10" in lines[-1] and "1/2" in lines[-1] and lines[-1].split()[-1] == "-"
