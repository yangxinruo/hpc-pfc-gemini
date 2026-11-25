"""v3-M2's exit-1 measurements (model/v3_m2_exit1.py): the two questions, the fixed formats, the statistics of r's
format, readers on a frozen P_r (a few steps only), the summary. The full run: scripts/v3_m2_exit1.py."""

import numpy as np
import pytest
import torch

from hpcpfc_lab.model import v3_m0_exit1 as m0
from hpcpfc_lab.model import v3_m2_exit1 as ex
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import load_json, preset_config

PRM = ex.Exit1M2Params(p_seeds=(0,), readers_per=2, steps=30, batch=64, n_eval=500)


@pytest.fixture(scope="module")
def setup():
    model = build_model(preset_config("v3.3"), 0)
    feat, rms = m0.h_features(model)
    return model, feat, rms


def test_config_file_spells_out_the_defaults():
    raw = load_json("configs/v3/m2_exit1.json")
    assert ex.Exit1M2Params.from_dict(raw["exit1"]) == ex.Exit1M2Params()
    assert raw["preset"] == "v3.3" and not {k for k in raw["model"] if not k.startswith("_")}
    with pytest.raises(ValueError):
        ex.Exit1M2Params(targets=("rooms",))
    with pytest.raises(ValueError):
        ex.Exit1M2Params(formats=("fourier",))


def test_regions_and_classes():
    assert PRM.whole("cells") == (0, 60) and PRM.whole("sites") == (0, 8)
    assert PRM.region("sites", "test") == (4, 8)
    assert PRM.n_classes("cells") == (17, 17) and PRM.n_classes("sites") == (15, 15)
    mp = PRM.m0_params()
    assert (mp.disp_max, mp.steps, mp.regions["train"]) == (8, 30, (0, 30))


def test_site_pairs():
    side = 60
    ia, ib, lab = ex.site_pairs((0, 4), PRM, side)
    assert len(ia) == (4 * 8) ** 2
    xa, ya, xb, yb = ia // side, ia % side, ib // side, ib % side
    assert set(np.unique(xa)) == {2, 10, 18, 26} and set(np.unique(ya)) == {2, 10, 18, 26, 34, 42, 50, 58}
    assert np.array_equal(lab[:, 0] - 7, (xb - xa) // 8) and np.array_equal(lab[:, 1] - 7, (yb - ya) // 8)
    assert lab.min() >= 0 and lab[:, 0].max() == 7 + 3 and lab[:, 1].max() == 14
    ta, _, _ = ex.site_pairs((4, 8), PRM, side)
    assert set(np.unique(ta // side)) == {34, 42, 50, 58}
    rng = np.random.default_rng(0)
    sa, sb, sl = ex.sample(rng, 200, "sites", (0, 4), PRM, side)
    assert sa.shape == (200,) and set(np.unique(sa // side)) <= {2, 10, 18, 26}
    ca, cb, cl = ex.sample(np.random.default_rng(1), 200, "cells", (30, 60), PRM, side)
    assert (ca // side >= 30).all() and (cb // side >= 30).all() and cl.max() <= 16
    ea, eb, el = ex.eval_pairs("sites", (0, 4), PRM, side)
    assert np.array_equal(ea, ia) and len(ex.eval_pairs("cells", (0, 30), PRM, side)[0]) == PRM.n_eval


def test_shift_pairs():
    side = 60
    assert PRM.shift_max == (3, 7) and PRM.n_classes("shifts") == (15, 15) and PRM.whole("shifts") == (0, 60)
    ia, ib, lab = ex.sample(np.random.default_rng(0), 4000, "shifts", (0, 30), PRM, side)
    xa, ya, xb, yb = ia // side, ia % side, ib // side, ib % side
    assert (xa < 30).all() and (xb < 30).all() and (xb >= 0).all() and (yb >= 0).all() and (yb < side).all()
    assert np.array_equal((xb - xa), 8 * (lab[:, 0] - 7)) and np.array_equal((yb - ya), 8 * (lab[:, 1] - 7))
    assert set(np.unique(lab[:, 0] - 7)) == {-3, -2, -1, 0, 1, 2, 3} and np.abs(lab[:, 1] - 7).max() == 7
    assert len(np.unique(xa)) == 30                               # any cell of the region, not only the sites
    ea, eb, el = ex.eval_pairs("shifts", (30, 60), PRM, side)
    assert len(ea) == PRM.n_eval and (ea // side >= 30).all() and (eb // side >= 30).all()
    assert ex.reader_seed(0, 0, "shifts") not in (ex.reader_seed(0, 0, "cells"), ex.reader_seed(0, 0, "sites"))


def test_format_targets():
    T = ex.format_targets("linear", PRM, 60, 16)
    assert T.shape == (3600, 16) and np.allclose(T[:, :2].std(axis=0), 1.0) and not T[:, 2:].any()
    assert np.isclose(T[60, 0] - T[0, 0], T[61, 0] - T[1, 0]) and T[1, 0] == T[0, 0] and T[1, 1] > T[0, 1]
    P = ex.format_targets("periodic", PRM, 60, 16)
    assert np.allclose(P[:, 0] ** 2 + P[:, 1] ** 2, 1.0)
    x = np.arange(3600) // 60
    keep = [0, 1, 2, 3, 6, 7]                                   # 48 = lcm(12, 16, 24): three of the four periods
    assert np.allclose(P[x == 0][:, keep], P[x == 48][:, keep]) and not np.allclose(P[x == 0, 4], P[x == 48, 4])
    assert np.allclose(P[:, 0], np.cos(2 * np.pi * x / 12.0))
    with pytest.raises(ValueError):
        ex.format_targets("periodic", PRM, 60, 8)


def test_format_stats_on_known_maps():
    side = 60
    x, y = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    ramp = np.stack([x, y], axis=-1).astype(float)
    s = ex.format_stats(ramp, 30)
    assert s["lin_r2"] == pytest.approx(1.0) and s["slow_x"] > 0.5
    assert s["new_codes"] == pytest.approx(15.5)                 # the median test place is 15.5 cells past x = 29
    per = np.stack([np.cos(2 * np.pi * x / 15), np.sin(2 * np.pi * x / 15), np.cos(2 * np.pi * y / 20),
                    np.sin(2 * np.pi * y / 20)], axis=-1)
    s = ex.format_stats(per, 30)
    assert s["new_codes"] < 1e-6 and s["slow_x"] < 1e-6 and s["lin_r2"] < 0.2


def test_fit_format(setup):
    model, feat, _ = setup
    lin, r2 = ex.fit_format(feat, "linear", PRM, 60, model.cfg.d_r)
    assert r2 > 0.99 and not any(p.requires_grad for p in lin.parameters())
    R = ex.r_map(feat, lin)
    assert R.shape == (60, 60, 16)
    assert ex.format_stats(R, 30)["lin_r2"] > 0.99
    per, r2p = ex.fit_format(feat, "periodic", PRM, 60, model.cfg.d_r)
    assert 0.5 < r2p <= 1.0
    assert ex.format_stats(ex.r_map(feat, per), 30)["new_codes"] < ex.format_stats(R, 30)["new_codes"]


def test_load_learned_roundtrip(setup, tmp_path):
    model, feat, rms = setup
    proj = m0.new_projection(model, 3)
    path = tmp_path / "exit1_v3.3_seed3.pt"
    torch.save({"weight": proj.weight.detach().to(torch.float64) / rms}, path)
    back = ex.load_learned(path, rms)
    assert torch.equal(back.weight, proj.weight) and not back.weight.requires_grad


def test_reader_starts_like_v3_m0_probe(setup):
    model, feat, _ = setup
    proj = ex.projection(m0.new_projection(model, 0).weight.detach())
    torch.manual_seed(5)
    mine = ex.Reader(proj, PRM.n_classes("cells"), PRM.hidden)
    torch.manual_seed(5)
    theirs = m0.Probe(proj, PRM.m0_params())
    assert torch.equal(mine.heads[1].weight, theirs.head_y.weight)
    assert torch.equal(mine.body[0].weight, theirs.body[0].weight)
    assert ex.reader_seed(4, 1, "cells") == 2004 and ex.reader_seed(4, 1, "sites") != 2004


def test_run_source_and_summary(setup):
    model, feat, _ = setup
    proj, _ = ex.fit_format(feat, "periodic", PRM, 60, model.cfg.d_r)
    w0 = proj.weight.clone()
    rows = ex.run_source(feat, proj, "learned", 0, PRM, 60, log=lambda m: None)
    assert torch.equal(proj.weight, w0)                                  # P_r stays frozen
    assert len(rows) == 2 * (PRM.readers_per + 1)
    assert {r["stage"] for r in rows} == {"reader", "ceiling"} and all(0 <= r["acc_test"] <= 1 for r in rows)
    fake = [{"source": "learned", "p_seed": s, "target": t, "stage": "reader", "reader": k, "acc_train": 1.0,
             "acc_test": a} for s, accs in ((0, {"cells": (0.99, 0.97), "sites": (1.0, 0.96)}),
                                             (1, {"cells": (0.99, 0.40), "sites": (0.5, 0.5)}),
                                             (2, {"cells": (0.30, 0.31), "sites": (0.2, 0.2)}))
            for t, pair in accs.items() for k, a in enumerate(pair)]
    fake.append({"source": "learned", "p_seed": 0, "target": "cells", "stage": "ceiling", "reader": 0,
                 "acc_train": 1.0, "acc_test": 1.0})
    summ = ex.summarize(fake, PRM)
    assert summ["n_carry"] == {"cells": 1, "sites": 1}
    assert summ["selection"] == {"picked_by_reader0_cells": [0, 1], "carry_on_everything": [0]}
    e = summ["per"]["learned|1|cells"]
    assert e["test_min"] == 0.40 and not e["carries"] and summ["per"]["learned|0|cells"]["ceiling_test"] == 1.0
