"""v3-M2, part 2: exit 1 (r = P_r h). Does a reader that has seen only the training region carry over to the test
region, and what separates the P_r that carry over from those that do not? (docs/PLAN.md "v3.x 探索线", milestone
v3-M2; model spec v3.3 section 7; v3-M0's check 15 is model.v3_m0_exit1, whose pieces are reused here.)

No PFC. A reader is an MLP that names the displacement between two places from r at both (PFC's situation: its rules
are learned in the training region). Sources of P_r (d_r x N_h, acting on h; frozen before any reader is trained):

    learned    pretrained on two-point displacements over the whole square (the user's decision 2026-11-13), one per
               P_r seed: v3-M0's saved weights where they exist, the same procedure for the other seeds
    linear     a fixed format, measured only (not adopted): the ridge fit of P_r so that r = (x, y) centred and scaled,
               the other components 0
    periodic   a fixed format, measured only: the ridge fit of P_r so that r = cos, sin of 2 pi x / lambda and of
               2 pi y / lambda for d_r / 4 periods lambda, all shorter than the training region is wide
    <name>     a named format of Exit1M2Params.xy_formats (v3-M4): as "periodic" with the periods of x and of y
               listed separately; the components left over of d_r are 0

Questions put to a reader (targets):
    cells      v3-M0's: two cells at most disp_max apart on each axis, both with x inside the region; name (dx, dy)
    sites      the route tasks' geometry (task spec v2.0): two landmark sites of the region; name the displacement in
               sites (what B1, B3, B4 and "walk k sites" would need)
    shifts     a control between the two (added after the first results): the displacements of "sites" (whole numbers
               of sites, up to 3 along x and 7 along y) between any two cells of the region, so the reader is trained
               on every place of the training region and not only on its 32 sites

Per source and target: readers_per readers trained in the training region only (accuracy in both regions), and one
"ceiling" reader trained on the whole square (what the code allows when the reader has seen the test region too).
A source carries over on a target when every reader's test accuracy is at least pass_acc.

What r looks like as a function of position (format_stats), to compare with the carry-over:
    lin_r2     R^2 of the affine least-squares read of (x, y) from r over the whole square
    slow_x     of r's variation along x, the share at the lowest spatial frequency (one cycle per square: slower than
               the training region is wide)
    new_codes  for the places of the test half, the distance in r to the nearest code of the training half (median),
               in units of the median distance in r between two neighbouring cells of the training half: how many
               cells' worth of change the test half's codes are away from anything a reader has seen (0: none)
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model import v3_m0_exit1 as m0
from hpcpfc_lab.model.step import HPCModel

TARGETS = ("cells", "sites", "shifts")
FORMATS = ("linear", "periodic")


@dataclass(frozen=True)
class Exit1M2Params:
    """p_seeds: the learned P_r. reuse_run: a run directory under $HPC_PFC_RUNS/lab holding v3-M0's
    exit1_<code>_seed<k>.pt; seeds found there are loaded, the others are pretrained here (None: pretrain all).
    readers_per: readers per (source, target) trained in the training region. targets, formats: see the module.
    cells_regions: x ranges of the "cells" target; site_regions: site columns of the "sites" target (rows: all);
    sites at site_origin + site_gap * i, i < n_sites. disp_max: largest |dx|, |dy| of the "cells" target (and of the
    pretraining). hidden, steps, batch, lr, n_eval: the readers and the pretraining (v3-M0's values).
    periodic_periods: the periods of the "periodic" format (4 * their number must be d_r). xy_formats: further
    periodic formats by name, {name: {"x": periods along x, "y": periods along y}}: r = cos, sin of 2 pi x / lambda
    for the x periods, then of 2 pi y / lambda for the y periods, then zeros up to d_r; `formats` may name them.
    ridge: regularizer of the fixed formats' fit, times the mean squared feature. pass_acc: a reader carries over at
    this test accuracy."""

    code: str = "v3.3"
    p_seeds: tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    reuse_run: str | None = "20261113-232951_v3_m0_exit1"
    readers_per: int = 3
    targets: tuple = ("cells", "sites")
    formats: tuple = FORMATS
    cells_regions: dict = field(default_factory=lambda: {"train": (0, 30), "test": (30, 60)})
    site_regions: dict = field(default_factory=lambda: {"train": (0, 4), "test": (4, 8)})
    site_gap: int = 8
    site_origin: int = 2
    n_sites: int = 8
    disp_max: int = 8
    hidden: tuple = (256, 256)
    steps: int = 12000
    batch: int = 512
    lr: float = 1e-3
    n_eval: int = 20000
    periodic_periods: tuple = (12.0, 16.0, 20.0, 24.0)
    xy_formats: dict = field(default_factory=dict)
    ridge: float = 1e-6
    pass_acc: float = 0.95

    def __post_init__(self):
        for t in self.targets:
            if t not in TARGETS:
                raise ValueError(f"unknown target {t!r}; expected one of {TARGETS}")
        for name, spec in self.xy_formats.items():
            if name in FORMATS or set(spec) != {"x", "y"} or not (len(spec["x"]) and len(spec["y"])):
                raise ValueError(f"xy format {name!r}: needs a name other than {FORMATS} and periods for 'x' and 'y'")
        for f in self.formats:
            if f not in FORMATS and f not in self.xy_formats:
                raise ValueError(f"unknown format {f!r}; expected one of {FORMATS + tuple(self.xy_formats)}")

    @classmethod
    def from_dict(cls, d: dict) -> Exit1M2Params:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("p_seeds", "targets", "formats", "hidden"):
            if k in kw:
                kw[k] = tuple(kw[k])
        if "periodic_periods" in kw:
            kw["periodic_periods"] = tuple(float(p) for p in kw["periodic_periods"])
        if "xy_formats" in kw:
            kw["xy_formats"] = {name: {axis: tuple(float(p) for p in periods) for axis, periods in spec.items()
                                       if not axis.startswith("_")}
                                for name, spec in kw["xy_formats"].items() if not name.startswith("_")}
        for k in ("cells_regions", "site_regions"):
            if k in kw:
                kw[k] = {name: tuple(int(c) for c in v) for name, v in kw[k].items()}
        return cls(**kw)

    def m0_params(self) -> m0.Exit1Params:
        """v3-M0's parameter object with this run's sizes (its pretraining and pair sampling are reused as they are)."""
        return m0.Exit1Params(codes=(self.code,), p_seeds=tuple(self.p_seeds), reader_seeds=self.readers_per,
                              regions=dict(self.cells_regions), disp_max=self.disp_max, hidden=tuple(self.hidden),
                              steps=self.steps, batch=self.batch, lr=self.lr, n_eval=self.n_eval)

    def regions(self, target: str) -> dict:
        """The regions of a target: site columns for "sites", x ranges in cells for "cells" and "shifts"."""
        return self.site_regions if target == "sites" else self.cells_regions

    def whole(self, target: str) -> tuple:
        """The region that covers the training and the test region of a target."""
        reg = self.regions(target)
        return (min(v[0] for v in reg.values()), max(v[1] for v in reg.values()))

    def region(self, target: str, name: str) -> tuple:
        return self.regions(target)[name]

    def n_classes(self, target: str) -> tuple:
        if target == "cells":
            return (2 * self.disp_max + 1, 2 * self.disp_max + 1)
        return (2 * self.n_sites - 1, 2 * self.n_sites - 1)

    @property
    def shift_max(self) -> tuple:
        """Largest displacement in sites of "sites" (and "shifts") inside one region: along x, along y."""
        width = max(hi - lo for lo, hi in self.site_regions.values())
        return (width - 1, self.n_sites - 1)


# ---- the two questions ----------------------------------------------------------------------------------------------

def site_pairs(cols: tuple, prm: Exit1M2Params, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every ordered pair of landmark sites with columns in [cols[0], cols[1]) and any row: flat cell indices of A
    and B, and labels (n, 2) = the displacement in sites + (n_sites - 1) on each axis."""
    lo, hi = cols
    ii, jj = np.meshgrid(np.arange(lo, hi), np.arange(prm.n_sites), indexing="ij")
    sites = np.stack([ii.reshape(-1), jj.reshape(-1)], axis=1)                 # (n, 2)
    cells = prm.site_origin + prm.site_gap * sites
    if cells.max() >= side:
        raise ValueError("the sites do not fit in the square")
    flat = cells[:, 0] * side + cells[:, 1]
    a, b = np.meshgrid(np.arange(len(sites)), np.arange(len(sites)), indexing="ij")
    a, b = a.reshape(-1), b.reshape(-1)
    return flat[a], flat[b], (sites[b] - sites[a]) + (prm.n_sites - 1)


def shift_pairs(rng: np.random.Generator, n: int, region: tuple, prm: Exit1M2Params, side: int):
    """n pairs of cells a whole number of sites apart: A any cell with x in `region`, B = A + site_gap * (i, j) with
    |i|, |j| up to shift_max and B inside the region and the square (rejection sampling, uniform over the admissible
    pairs). Labels (n, 2) = (i, j) + (n_sites - 1), the classes of "sites"."""
    lo, hi = region
    mx, my = prm.shift_max
    a_list, b_list, l_list = [], [], []
    got = 0
    while got < n:
        m = 4 * (n - got) + 16
        ax, ay = rng.integers(lo, hi, m), rng.integers(0, side, m)
        i, j = rng.integers(-mx, mx + 1, m), rng.integers(-my, my + 1, m)
        bx, by = ax + prm.site_gap * i, ay + prm.site_gap * j
        ok = (bx >= lo) & (bx < hi) & (by >= 0) & (by < side)
        a_list.append(ax[ok] * side + ay[ok])
        b_list.append(bx[ok] * side + by[ok])
        l_list.append(np.stack([i[ok], j[ok]], axis=1) + (prm.n_sites - 1))
        got += int(ok.sum())
    return np.concatenate(a_list)[:n], np.concatenate(b_list)[:n], np.concatenate(l_list)[:n]


def sample(rng: np.random.Generator, n: int, target: str, region: tuple, prm: Exit1M2Params, side: int):
    """n pairs of a target inside a region: flat indices of A and B and labels (n, 2)."""
    if target == "cells":
        return m0.sample_pairs(rng, n, region, side, prm.disp_max)
    if target == "shifts":
        return shift_pairs(rng, n, region, prm, side)
    ia, ib, lab = site_pairs(region, prm, side)
    pick = rng.integers(0, len(ia), n)
    return ia[pick], ib[pick], lab[pick]


def eval_pairs(target: str, region: tuple, prm: Exit1M2Params, side: int, seed: int = 123):
    """The pairs a reader is tested on: n_eval drawn pairs of cells (v3-M0's seed), or every pair of sites."""
    if target == "cells":
        return m0.sample_pairs(np.random.default_rng(seed), prm.n_eval, region, side, prm.disp_max)
    if target == "shifts":
        return shift_pairs(np.random.default_rng(seed), prm.n_eval, region, prm, side)
    return site_pairs(region, prm, side)


# ---- readers --------------------------------------------------------------------------------------------------------

class Reader(nn.Module):
    """r at two places (a shared, frozen P_r) -> MLP -> one head per axis. Built in the order of v3-M0's Probe, so a
    reader of the "cells" target with v3-M0's seed starts from the same weights."""

    def __init__(self, proj: nn.Linear, n_classes: tuple, hidden: tuple):
        super().__init__()
        self.proj = proj
        layers, width = [], 2 * proj.out_features
        for hdim in hidden:
            layers += [nn.Linear(width, hdim), nn.ReLU()]
            width = hdim
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(width, n) for n in n_classes])

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> list[torch.Tensor]:
        z = self.body(torch.cat([self.proj(fa), self.proj(fb)], dim=1))
        return [head(z) for head in self.heads]


def train_reader(feat: torch.Tensor, proj: nn.Linear, target: str, region: tuple, prm: Exit1M2Params, side: int,
                 seed: int, steps: int | None = None) -> Reader:
    """A new reader on the frozen proj, trained on pairs of `target` inside `region`."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    reader = Reader(proj, prm.n_classes(target), prm.hidden)
    for p in reader.proj.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in reader.parameters() if p.requires_grad], lr=prm.lr)
    ce = nn.CrossEntropyLoss()
    for _ in range(prm.steps if steps is None else steps):
        ia, ib, lab = sample(rng, prm.batch, target, region, prm, side)
        lx, ly = reader(feat[ia], feat[ib])
        lab = torch.as_tensor(lab)
        loss = ce(lx, lab[:, 0]) + ce(ly, lab[:, 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return reader


@torch.no_grad()
def reader_accuracy(reader: Reader, feat: torch.Tensor, target: str, region: tuple, prm: Exit1M2Params,
                    side: int) -> float:
    """Pairs of the region whose displacement the reader names right on both axes."""
    ia, ib, lab = eval_pairs(target, region, prm, side)
    lx, ly = reader(feat[ia], feat[ib])
    lab = torch.as_tensor(lab)
    return float(((lx.argmax(1) == lab[:, 0]) & (ly.argmax(1) == lab[:, 1])).float().mean())


# ---- sources of P_r -------------------------------------------------------------------------------------------------

def projection(weight: torch.Tensor) -> nn.Linear:
    """A frozen P_r for the features h / rms from its weight (d_r, N_h) on those features."""
    proj = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    with torch.no_grad():
        proj.weight.copy_(weight.to(torch.float32))
    for p in proj.parameters():
        p.requires_grad_(False)
    return proj


def load_learned(path: Path, rms: float) -> nn.Linear:
    """v3-M0's saved P_r ({"weight": (d_r, N_h) acting on h itself}) as a projection of the features h / rms."""
    saved = torch.load(path, weights_only=False)
    return projection(saved["weight"] * rms)


def pretrain(model: HPCModel, feat: torch.Tensor, prm: Exit1M2Params, seed: int) -> tuple[nn.Linear, m0.Probe]:
    """v3-M0's stage "whole": P_r and an MLP trained together on displacements over the whole square. Returns the
    frozen P_r and the probe it was trained with."""
    side = model.mec.lattice.side
    probe = m0.train_probe(feat, m0.new_projection(model, seed), prm.whole("cells"), side, prm.m0_params(), seed=seed)
    return projection(probe.proj.weight.detach()), probe


def format_targets(kind: str, prm: Exit1M2Params, side: int, d_r: int) -> np.ndarray:
    """What r is at every lattice point under a fixed format, (n_pos, d_r); flat index x * side + y."""
    idx = np.arange(side * side)
    x, y = (idx // side).astype(float), (idx % side).astype(float)
    T = np.zeros((side * side, d_r))
    if kind == "linear":
        for c, u in enumerate((x, y)):
            T[:, c] = (u - u.mean()) / u.std()
    elif kind == "periodic":
        if 4 * len(prm.periodic_periods) != d_r:
            raise ValueError(f"the periodic format needs d_r = 4 * periods, got d_r {d_r} and {prm.periodic_periods}")
        c = 0
        for u in (x, y):
            for lam in prm.periodic_periods:
                T[:, c], T[:, c + 1] = np.cos(2 * np.pi * u / lam), np.sin(2 * np.pi * u / lam)
                c += 2
    elif kind in prm.xy_formats:
        spec = prm.xy_formats[kind]
        if 2 * (len(spec["x"]) + len(spec["y"])) > d_r:
            raise ValueError(f"the format {kind!r} needs {2 * (len(spec['x']) + len(spec['y']))} components, "
                             f"d_r is {d_r}")
        c = 0
        for u, periods in ((x, spec["x"]), (y, spec["y"])):
            for lam in periods:
                T[:, c], T[:, c + 1] = np.cos(2 * np.pi * u / lam), np.sin(2 * np.pi * u / lam)
                c += 2
    else:
        raise ValueError(f"unknown format {kind!r}; expected one of {FORMATS + tuple(prm.xy_formats)}")
    return T


def fit_format(feat: torch.Tensor, kind: str, prm: Exit1M2Params, side: int, d_r: int) -> tuple[nn.Linear, float]:
    """The ridge fit of P_r to a fixed format over all lattice points, and the R^2 of the fit (how well a linear
    read of h can take that format)."""
    F = feat.to(torch.float64).numpy()
    T = format_targets(kind, prm, side, d_r)
    lam = prm.ridge * float((F ** 2).mean()) * F.shape[0]
    W = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ T).T                 # (d_r, N_h)
    live = T.var(axis=0) > 0
    resid = ((F @ W.T - T) ** 2).sum(axis=0)[live]
    total = ((T - T.mean(axis=0)) ** 2).sum(axis=0)[live]
    return projection(torch.as_tensor(W)), float(1 - resid.sum() / total.sum())


# ---- what r looks like ----------------------------------------------------------------------------------------------

def r_map(feat: torch.Tensor, proj: nn.Linear) -> np.ndarray:
    """r at every lattice point, (side, side, d_r) indexed [x, y]."""
    with torch.no_grad():
        r = proj(feat).to(torch.float64).numpy()
    side = int(round(np.sqrt(r.shape[0])))
    return r.reshape(side, side, -1)


def format_stats(R: np.ndarray, x_split: int) -> dict:
    """lin_r2, slow_x and new_codes of the module docstring for r maps R (side, side, d_r) indexed [x, y]; the
    training half is x < x_split."""
    side, _, d = R.shape
    flat = R.reshape(-1, d)
    xs, ys = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    P = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1).astype(float)
    A = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(A, P, rcond=None)
    resid = ((A @ coef - P) ** 2).sum(axis=0)
    total = ((P - P.mean(axis=0)) ** 2).sum(axis=0)
    lin_r2 = float(np.mean(1 - resid / total))

    spec = np.abs(np.fft.rfft(R - R.mean(axis=0, keepdims=True), axis=0)) ** 2         # along x
    power = spec.sum(axis=(1, 2))[1:]
    slow_x = float(power[0] / power.sum()) if power.sum() > 0 else 0.0

    train, test = R[:x_split].reshape(-1, d), R[x_split:].reshape(-1, d)
    d2 = (test ** 2).sum(1)[:, None] + (train ** 2).sum(1)[None, :] - 2 * test @ train.T
    nearest = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    cell = np.median(np.linalg.norm(np.diff(R[:x_split], axis=0), axis=-1))        # one cell along x
    new_codes = float(np.median(nearest) / cell) if cell > 0 else float("inf")
    return {"lin_r2": lin_r2, "slow_x": slow_x, "new_codes": new_codes}


# ---- one source -----------------------------------------------------------------------------------------------------

def reader_seed(p_seed: int, k: int, target: str) -> int:
    """Seed of reader k of a source on a target; on "cells" it is v3-M0's (1000 (k + 1) + P_r seed)."""
    return 1000 * (k + 1) + p_seed + 100000 * TARGETS.index(target)


def run_source(feat: torch.Tensor, proj: nn.Linear, source: str, p_seed: int, prm: Exit1M2Params, side: int,
               log=print, steps: int | None = None, extra=None) -> list[dict]:
    """The readers of one frozen P_r: per target, readers_per readers trained in the training region and one
    ceiling reader trained on the whole square; accuracy in the training and the test region. extra: a function
    (reader, target) -> dict of further measurements of a trained reader, added to its row."""
    rows = []
    for target in prm.targets:
        tr, te = prm.region(target, "train"), prm.region(target, "test")
        jobs = [("reader", k, tr) for k in range(prm.readers_per)] + [("ceiling", 0, prm.whole(target))]
        for stage, k, region in jobs:
            seed = reader_seed(p_seed, k, target) + (50000 if stage == "ceiling" else 0)
            reader = train_reader(feat, proj, target, region, prm, side, seed, steps)
            row = {"source": source, "p_seed": p_seed, "target": target, "stage": stage, "reader": k,
                   "acc_train": reader_accuracy(reader, feat, target, tr, prm, side),
                   "acc_test": reader_accuracy(reader, feat, target, te, prm, side)}
            if extra is not None:
                row.update(extra(reader, target))
            rows.append(row)
            log(f"  {source} seed {p_seed}, {target}, {stage} {k}: train {row['acc_train']:.3f}, "
                f"test {row['acc_test']:.3f}")
    return rows


# ---- summary --------------------------------------------------------------------------------------------------------

def summarize(rows: list[dict], prm: Exit1M2Params) -> dict:
    """Per (source, P_r seed, target): the readers' test accuracies, their minimum, the ceiling, and whether the
    source carries over (every reader at least pass_acc). Then the count of learned P_r that carry over per target,
    and how selecting by one reader on "cells" holds up: of the seeds whose reader 0 passes on "cells", how many
    carry over on every reader and target."""
    per = {}
    for r in rows:
        key = (r["source"], r["p_seed"], r["target"])
        e = per.setdefault(key, {"test": [], "train": [], "ceiling_test": None})
        if r["stage"] == "reader":
            e["test"].append(r["acc_test"])
            e["train"].append(r["acc_train"])
        else:
            e["ceiling_test"] = r["acc_test"]
    for e in per.values():
        e["test_min"] = min(e["test"]) if e["test"] else None
        e["test_mean"] = float(np.mean(e["test"])) if e["test"] else None
        e["carries"] = bool(e["test"] and e["test_min"] >= prm.pass_acc)
    seeds = sorted({k[1] for k in per if k[0] == "learned"})
    targets = [t for t in prm.targets if any(k[2] == t for k in per)]
    out = {"per": {"|".join(str(x) for x in k): v for k, v in per.items()}, "learned_seeds": seeds,
           "n_carry": {t: sum(per[("learned", s, t)]["carries"] for s in seeds if ("learned", s, t) in per)
                       for t in targets}}
    if "cells" in targets:
        picked = [s for s in seeds if per[("learned", s, "cells")]["test"][0] >= prm.pass_acc]
        hold = [s for s in picked if all(per[("learned", s, t)]["carries"] for t in targets)]
        out["selection"] = {"picked_by_reader0_cells": picked, "carry_on_everything": hold}
    return out
