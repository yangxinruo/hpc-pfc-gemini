"""v3-M4 preparation, part 1: exit 1 with an r that repeats along x with the shift between the two regions
(handoff 2026-11-15_v3-m4-prep.md; no PFC, nothing of the model changes).

The landmark sites of the training region and of the test region are 32 cells apart along x (task spec v2.0: site
columns 0 .. 3 and 4 .. 7, 8 cells per site). A fixed format of r whose x part has periods dividing 32 gives the two
regions the same r at corresponding places, so a reader that has seen the training region only has seen every r of
the test region. The formats themselves are v3_m2_exit1's (Exit1M2Params.xy_formats, fitted by ridge regression of
P_r on CA3's h, as v3-M2's "linear" and "periodic"); this module holds what v3-M2 did not measure:

    fit_residual   how far the fitted r is from the format, in each half of the square and at the sites of each region
    half_match     how far r at (x + shift, y) is from r at (x, y): 0 when r repeats with the shift
    seen_accuracy  a reader's accuracy on the test pairs whose two places, moved back by the shift, lie in the
                   training region. The regions of v3-M2's targets "cells" and "shifts" are x in [0, 30) and
                   [30, 60), 30 apart, not 32: the columns x = 30, 31 of the test region have phases the reader has
                   not seen (on "sites" every test pair is "seen")

and the reference rows of v3-M2's runs (the learned P_r), for one table.

What is by construction: a format that repeats with the shift has the same targets in both regions; whether the
fitted r does (the ridge fit is over the whole square, and the two regions sit at different edges of it) is measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model import v3_m2_exit1 as ex


def _rel(diff: np.ndarray, ref: np.ndarray) -> float:
    """RMS of diff over RMS of ref (both over all their entries; components that are 0 everywhere add nothing to
    either when the two arrays have the same components)."""
    return float(np.sqrt((diff ** 2).mean() / (ref ** 2).mean()))


def site_coords(prm: ex.Exit1M2Params, cols: tuple) -> tuple[np.ndarray, np.ndarray]:
    """x of the site columns [cols[0], cols[1]) and y of every site row, in cells."""
    xs = prm.site_origin + prm.site_gap * np.arange(cols[0], cols[1])
    ys = prm.site_origin + prm.site_gap * np.arange(prm.n_sites)
    return xs, ys


def fit_residual(R: np.ndarray, T: np.ndarray, prm: ex.Exit1M2Params) -> dict:
    """RMS of (fitted r - format) over the RMS of the format: over the whole square, over each x range of
    cells_regions, and at the sites of each region. R, T: (side, side, d_r) indexed [x, y]."""
    out = {"resid_all": _rel(R - T, T)}
    for name, (lo, hi) in prm.cells_regions.items():
        out[f"resid_{name}"] = _rel(R[lo:hi] - T[lo:hi], T)
    for name, cols in prm.site_regions.items():
        xs, ys = site_coords(prm, cols)
        out[f"resid_sites_{name}"] = _rel((R - T)[np.ix_(xs, ys)], T)
    return out


def half_match(R: np.ndarray, shift: int, prm: ex.Exit1M2Params) -> dict:
    """How far r at (x + shift, y) is from r at (x, y), over the RMS of r over the whole square:
    half_rms, half_max   RMS and largest absolute difference over every x of the training x range with x + shift
                         inside the square, and every y
    half_sites           RMS over the training region's sites against the test region's (these have to be `shift`
                         apart, else None)."""
    side = R.shape[0]
    lo, hi = prm.cells_regions["train"]
    xs = np.arange(lo, min(hi, side - shift))
    diff = R[xs + shift] - R[xs]
    rms = float(np.sqrt((R ** 2).mean()))
    out = {"half_rms": _rel(diff, R), "half_max": float(np.abs(diff).max() / rms), "half_sites": None}
    tx, ys = site_coords(prm, prm.site_regions["train"])
    ex_, _ = site_coords(prm, prm.site_regions["test"])
    if len(tx) == len(ex_) and np.all(ex_ - tx == shift):
        out["half_sites"] = _rel(R[np.ix_(ex_, ys)] - R[np.ix_(tx, ys)], R)
    return out


def seen_mask(ia: np.ndarray, ib: np.ndarray, shift: int, prm: ex.Exit1M2Params, side: int) -> np.ndarray:
    """Pairs (flat cell indices) whose two places, moved back by `shift` along x, lie in the training x range."""
    lo, hi = prm.cells_regions["train"]
    xa, xb = ia // side - shift, ib // side - shift
    return (xa >= lo) & (xa < hi) & (xb >= lo) & (xb < hi)


@torch.no_grad()
def seen_accuracy(reader: ex.Reader, feat: torch.Tensor, target: str, shift: int, prm: ex.Exit1M2Params,
                  side: int) -> dict:
    """The reader on the test pairs of `target` split by seen_mask: accuracy on the seen ones (acc_test_seen), on
    the others (acc_test_unseen; None without any) and the share of seen pairs."""
    ia, ib, lab = ex.eval_pairs(target, prm.region(target, "test"), prm, side)
    lx, ly = reader(feat[ia], feat[ib])
    lab = torch.as_tensor(lab)
    ok = ((lx.argmax(1) == lab[:, 0]) & (ly.argmax(1) == lab[:, 1])).numpy()
    seen = seen_mask(ia, ib, shift, prm, side)
    return {"acc_test_seen": float(ok[seen].mean()) if seen.any() else None,
            "acc_test_unseen": float(ok[~seen].mean()) if (~seen).any() else None,
            "seen_share": float(seen.mean())}


def reference(run_dirs: list[Path], shift: int, prm: ex.Exit1M2Params) -> tuple[list[dict], dict]:
    """The reader rows of earlier runs of scripts/v3_m2_exit1.py (results.json), first run first, without repeating
    a (source, P_r seed, target) that an earlier run has; and per "source|seed" the run's format statistics with
    half_match of its saved r map (r_maps.npz) added."""
    rows, stats, have = [], {}, set()
    for run in run_dirs:
        res = json.loads((Path(run) / "results.json").read_text())
        new = {(r["source"], r["p_seed"], r["target"]) for r in res["rows"]} - have
        rows += [r for r in res["rows"] if (r["source"], r["p_seed"], r["target"]) in new]
        have |= new
        maps = np.load(Path(run) / "r_maps.npz") if (Path(run) / "r_maps.npz").exists() else {}
        for key, st in res.get("format_stats", {}).items():
            if key in stats:
                continue
            stats[key] = dict(st)
            name = key.replace("|", "_")
            if name in maps:
                stats[key].update(half_match(np.asarray(maps[name], dtype=np.float64), shift, prm))
    return rows, stats


def which_half(R: np.ndarray, shift: int, prm: ex.Exit1M2Params, seed: int = 0, steps: int = 2000,
               hidden: tuple = (64, 64), lr: float = 1e-3, test_frac: float = 0.5) -> dict:
    """What a format that repeats with the shift costs: can the region be told from r at one place?

    Places: every (x, y) with x in the training x range and x + shift inside the square, and its twin (x + shift, y);
    label: the twin or not. An MLP reads r (divided by its RMS) at one place. A random test_frac of the twin pairs is
    held out (both places of a pair on the same side of the split), so a reader cannot pass by remembering places.
    Returns the accuracy on the training pairs and on the held-out pairs (chance 0.5)."""
    side, _, d = R.shape
    lo, hi = prm.cells_regions["train"]
    xs = np.arange(lo, min(hi, side - shift))
    X = np.stack([R[xs], R[xs + shift]], axis=0).reshape(2, -1, d) / np.sqrt((R ** 2).mean())     # (2, pairs, d)
    n = X.shape[1]
    rng = np.random.default_rng(seed)
    held = np.zeros(n, dtype=bool)
    held[rng.permutation(n)[:int(round(test_frac * n))]] = True

    def data(mask):
        x = torch.as_tensor(np.concatenate([X[0, mask], X[1, mask]]), dtype=torch.float32)
        y = torch.cat([torch.zeros(int(mask.sum()), dtype=torch.long), torch.ones(int(mask.sum()), dtype=torch.long)])
        return x, y

    torch.manual_seed(seed)
    layers, width = [], d
    for hdim in hidden:
        layers += [torch.nn.Linear(width, hdim), torch.nn.ReLU()]
        width = hdim
    net = torch.nn.Sequential(*layers, torch.nn.Linear(width, 2))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    xtr, ytr = data(~held)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(net(xtr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = lambda x, y: float((net(x).argmax(1) == y).float().mean())
        xte, yte = data(held)
        return {"half_acc_train": acc(xtr, ytr), "half_acc_test": acc(xte, yte), "half_pairs": int(n)}
