"""Can relative position be read from two exit-1 readouts? (docs/PLAN.md, open choice 1; model spec 3.6, 10.1)

A4's comparison strategy, and B1, B3, B4, need the displacement between two places from two readouts. CA3's h has no
metric structure (h(p) and h(p + x^) are independent random projections of the one-hot grid code), so the
translation-invariant information is in the grid phases. This module trains a probe (no PFC): features f(A), f(B) of
two positions -> MLP -> target, on pairs inside the training region of the torus, and tests it on pairs inside the
test region, whose x-phase combinations the probe never saw. The probe is an upper bound for PFC, which would also
have to hold the first readout in z.

Inputs (one feature vector per torus position):
    learned_P   r = P h, P (d_r x N_h) trained with the MLP (the model's exit 1, "learned")
    random_P    r = P h, P fixed random N(0, 1 / N_h) (exit 1 "random")
    h           h itself, no bottleneck (the d_r -> N_h limit)
    mec_phase   cos and sin of each module's phase on each axis (exit 1 "from-MEC"; 2 x 2 x 3 = 12 values)
    place       control: idealized place cells, Gaussian bumps (one field each) on a lattice over the torus
Each input is divided by its RMS over all positions before the probe.

Targets:
    order         A and B on the same row, dx = x_B - x_A in +-1 .. +-order_max_dx; label: B after A (A4)
    displacement  dx, dy in -disp_max .. disp_max; two (2 disp_max + 1)-way heads, right when both are (B1; B3, B4
                  follow from it)
    order_dx      the pairs of "order", but the probe names dx itself (2 order_max_dx + 1 classes); acc_sign is the
                  order read from that answer. A diagnostic: does asking for dx instead of its sign change what the
                  probe learns?

Stage B targets (M3; points uniform in a box of side disp_max + 1, i.e. one room of the largest side, inside the
region in x and anywhere in y), each asked in two ways, as the M1 diagnostic did for A4:
    near            three points (me, X, Y), no Manhattan ties; label: X nearer to me (class 0) or Y (B3)
    near_disp       the same triples; the probe names X - me and Y - me (four heads of 2 disp_max + 1 classes);
                    acc_derived is B3's answer read from them (a tie counts as wrong)
    direction       two points (X, Y), |dx| != |dy|; label: X east / west / north / south of Y by the larger axis (B4)
    direction_disp  the same pairs; the probe names X - Y (two heads); acc_derived is B4's answer read from them
B1 is "displacement" itself. Accuracy by "gap" (|d_X - d_Y| for near, ||dx| - |dy|| for direction) instead of |dx|.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

INPUTS = ("learned_P", "random_P", "h", "mec_phase", "place")
TARGETS = ("order", "displacement", "order_dx", "near", "near_disp", "direction", "direction_disp")
STAGE_B = ("near", "near_disp", "direction", "direction_disp")    # appended: M1's random streams are unchanged
BOTTLENECKED = ("learned_P", "random_P")


@dataclass(frozen=True)
class DecodeParams:
    inputs: tuple = INPUTS
    d_r: tuple = (4, 8, 16, 32)
    targets: tuple = TARGETS
    regions: dict = field(default_factory=lambda: {"train": (0, 30), "test": (30, 60)})
    order_max_dx: int = 25
    disp_max: int = 8
    hidden: tuple = (256, 256)
    steps: int = 4000
    batch: int = 512
    lr: float = 1e-3
    n_eval: int = 20000
    place_spacing: int = 3
    place_sigma: float = 1.5

    @classmethod
    def from_dict(cls, d: dict) -> DecodeParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("inputs", "d_r", "targets", "hidden"):
            if k in kw:
                kw[k] = tuple(kw[k])
        if "regions" in kw:
            kw["regions"] = {name: tuple(int(c) for c in v) for name, v in kw["regions"].items()}
        return cls(**kw)


# ---- features -----------------------------------------------------------------------------------------------------

def mec_phase_features(grid) -> np.ndarray:
    """(n_pos, 4 * n_modules): cos, sin of x mod l and y mod l for each module, positions in flat-index order."""
    pos = grid.all_positions()
    cols = []
    for p in grid.periods:
        for ax in range(2):
            ang = 2 * np.pi * np.mod(pos[:, ax], p) / p
            cols += [np.cos(ang), np.sin(ang)]
    return np.stack(cols, axis=1)


def place_features(grid, spacing: int, sigma: float) -> np.ndarray:
    """(n_pos, n_cells): Gaussian bumps centred on a square lattice of the torus (periodic distance)."""
    side = grid.side
    pos = grid.all_positions().astype(float)
    c = np.arange(0, side, spacing, dtype=float)
    centres = np.stack(np.meshgrid(c, c, indexing="ij"), axis=-1).reshape(-1, 2)
    d = np.abs(pos[:, None, :] - centres[None, :, :])
    d = np.minimum(d, side - d)
    return np.exp(-(d ** 2).sum(axis=-1) / (2 * sigma ** 2))


def h_features(model) -> np.ndarray:
    """CA3's h at every position, (n_pos, N_h)."""
    g = model.mec.encode(model.mec.grid.all_positions())
    return model.ca3.address(g).detach().cpu().numpy()


def base_features(model, prm: DecodeParams) -> dict[str, np.ndarray]:
    """Input name -> features at every position, RMS-normalized (learned_P and random_P start from h)."""
    grid = model.mec.grid
    h = h_features(model)
    raw = {"h": h, "mec_phase": mec_phase_features(grid), "place": place_features(grid, prm.place_spacing, prm.place_sigma)}
    return {k: v / np.sqrt((v ** 2).mean()) for k, v in raw.items()}


# ---- pairs --------------------------------------------------------------------------------------------------------

def sample_pairs(rng: np.random.Generator, n: int, target: str, region: tuple, side: int, prm: DecodeParams):
    """Flat indices of A and B (n,) inside the x-range `region` (y anywhere), and labels.
    order: labels (n,) 1 if B is after A; also returns dx. displacement: labels (n, 2) = dx, dy + disp_max."""
    lo, hi = region
    if target in ("order", "order_dx"):
        m = prm.order_max_dx
        if hi - lo <= m:
            raise ValueError(f"region {region} too short for |dx| <= {m}")
        mag = rng.integers(1, m + 1, size=n)
        dx = np.where(rng.random(n) < 0.5, mag, -mag)
        dy = np.zeros(n, dtype=np.int64)
    else:
        m = prm.disp_max
        dx = rng.integers(-m, m + 1, size=n)
        dy = rng.integers(-m, m + 1, size=n)
    xa = lo + np.maximum(0, -dx) + (rng.random(n) * (hi - lo - np.abs(dx))).astype(np.int64)
    ya = rng.integers(0, side, size=n)
    xb, yb = xa + dx, np.mod(ya + dy, side)
    a = xa * side + ya
    b = xb * side + yb
    if target == "order":
        return a, b, (dx > 0).astype(np.int64), dx
    if target == "order_dx":
        return a, b, dx + m, dx
    return a, b, np.stack([dx + m, dy + m], axis=1), dx


def _direction(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """East, west, north, south (0 .. 3, as model.mec.MOVES) by the larger axis; -1 where |dx| == |dy|."""
    d = np.where(np.abs(dx) > np.abs(dy), np.where(dx > 0, 0, 1), np.where(dy > 0, 2, 3))
    return np.where(np.abs(dx) == np.abs(dy), -1, d)


def _box_points(rng: np.random.Generator, n: int, k: int, region: tuple, side: int, box: int) -> np.ndarray:
    """(n, k, 2) points: k per sample, uniform in a box x box square inside the x-range `region`, y anywhere."""
    lo, hi = region
    if hi - lo < box:
        raise ValueError(f"region {region} narrower than the box {box}")
    corner = np.stack([rng.integers(lo, hi - box + 1, size=n), rng.integers(0, side, size=n)], axis=1)
    return corner[:, None, :] + rng.integers(0, box, size=(n, k, 2))


def sample_points(rng: np.random.Generator, n: int, target: str, region: tuple, side: int, prm: DecodeParams):
    """Flat indices of the points of n samples (a list of (n,) arrays: two, or three for near*), labels, and the
    value accuracy is broken down by (|dx| for M1's targets, the gap for stage B's)."""
    if target not in STAGE_B:
        a, b, y, dx = sample_pairs(rng, n, target, region, side, prm)
        return [a, b], y, np.abs(dx)
    m, k = prm.disp_max, 3 if target.startswith("near") else 2
    pts, need = [], n
    while need > 0:
        p = _box_points(rng, 2 * need + 16, k, region, side, m + 1)
        if k == 3:
            dist = np.abs(p[:, 1:] - p[:, :1]).sum(axis=-1)
            ok = dist[:, 0] != dist[:, 1]
        else:
            d = p[:, 0] - p[:, 1]
            ok = np.abs(d[:, 0]) != np.abs(d[:, 1])
        pts.append(p[ok][:need])
        need -= len(pts[-1])
    p = np.concatenate(pts)
    idx = [np.mod(p[:, i, 0], side) * side + np.mod(p[:, i, 1], side) for i in range(k)]
    if k == 3:
        dX, dY = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        distX, distY = np.abs(dX).sum(axis=1), np.abs(dY).sum(axis=1)
        gap = np.abs(distX - distY)
        if target == "near":
            return idx, (distX > distY).astype(np.int64), gap
        return idx, np.concatenate([dX, dY], axis=1) + m, gap
    d = p[:, 0] - p[:, 1]
    gap = np.abs(np.abs(d[:, 0]) - np.abs(d[:, 1]))
    if target == "direction":
        return idx, _direction(d[:, 0], d[:, 1]), gap
    return idx, d + m, gap


def derived_answer(target: str, pred: np.ndarray, m: int) -> np.ndarray:
    """The stage-B answer from named displacements pred (n, heads) of class indices; -1 where undecided."""
    d = pred - m
    if target == "near_disp":
        distX, distY = np.abs(d[:, :2]).sum(axis=1), np.abs(d[:, 2:]).sum(axis=1)
        return np.where(distX == distY, -1, (distX > distY).astype(np.int64))
    if target == "direction_disp":
        return _direction(d[:, 0], d[:, 1])
    raise ValueError(f"no derived answer for {target!r}")


def n_points(target: str) -> int:
    return 3 if target.startswith("near") else 2


# ---- probe --------------------------------------------------------------------------------------------------------

class Probe(nn.Module):
    """features of the points (shared readout P for exit 1) -> MLP -> heads."""

    def __init__(self, feats: torch.Tensor, kind: str, d_r: int | None, target: str, prm: DecodeParams,
                 gen: torch.Generator):
        super().__init__()
        self.register_buffer("feats", feats)
        self.kind = kind
        n_in = feats.shape[1]
        if kind in BOTTLENECKED:
            P = torch.randn(d_r, n_in, generator=gen) / np.sqrt(n_in)
            if kind == "learned_P":
                self.P = nn.Parameter(P)
            else:
                self.register_buffer("P", P)
            n_in = d_r
        layers, width = [], n_points(target) * n_in
        for h in prm.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.body = nn.Sequential(*layers)
        n_cls = 2 * prm.disp_max + 1
        if target in ("order", "near"):
            heads = [nn.Linear(width, 2)]
        elif target == "order_dx":
            heads = [nn.Linear(width, 2 * prm.order_max_dx + 1)]
        elif target == "direction":
            heads = [nn.Linear(width, 4)]
        else:
            heads = [nn.Linear(width, n_cls) for _ in range(4 if target == "near_disp" else 2)]
        self.heads = nn.ModuleList(heads)

    def readout(self, idx: torch.Tensor) -> torch.Tensor:
        f = self.feats[idx]
        return f @ self.P.T if self.kind in BOTTLENECKED else f

    def forward(self, *points: torch.Tensor) -> list[torch.Tensor]:
        z = self.body(torch.cat([self.readout(p) for p in points], dim=1))
        return [head(z) for head in self.heads]


def _correct(logits: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    """Right when every head is."""
    if len(logits) == 1:
        return logits[0].argmax(dim=1) == y
    return torch.stack([lg.argmax(dim=1) == y[:, i] for i, lg in enumerate(logits)]).all(dim=0)


def _loss(logits: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    if len(logits) == 1:
        return nn.functional.cross_entropy(logits[0], y)
    return sum(nn.functional.cross_entropy(lg, y[:, i]) for i, lg in enumerate(logits))


def train_and_test(feats: np.ndarray, kind: str, d_r: int | None, target: str, prm: DecodeParams, side: int,
                   seed: int, return_probe: bool = False) -> dict | tuple[dict, Probe]:
    """Train on pairs in the training region, then evaluate fresh pairs in both regions. return_probe: also return
    the trained probe (its P is a pretrained exit 1 for learned_P; the random streams are the same either way)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(INPUTS.index(kind), d_r or 0,
                                                                          TARGETS.index(target))))
    probe = Probe(torch.as_tensor(feats, dtype=torch.float32), kind, d_r, target, prm, gen)
    opt = torch.optim.Adam([p for p in probe.parameters() if p.requires_grad], lr=prm.lr)
    train_region = prm.regions["train"]
    curve = []
    for it in range(prm.steps):
        pts, y, _ = sample_points(rng, prm.batch, target, train_region, side, prm)
        logits = probe(*[torch.as_tensor(p) for p in pts])
        loss = _loss(logits, torch.as_tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 200 == 0 or it == prm.steps - 1:
            curve.append((it, float(loss.detach())))
    out = {"input": kind, "d_r": d_r, "target": target, "loss_curve": curve}
    with torch.no_grad():
        for name, region in prm.regions.items():
            pts, y, mags = sample_points(rng, prm.n_eval, target, region, side, prm)
            logits = probe(*[torch.as_tensor(p) for p in pts])
            ok = _correct(logits, torch.as_tensor(y)).numpy()
            out[f"acc_{name}"] = float(ok.mean())
            if target == "order_dx":
                pred_dx = logits[0].argmax(dim=1).numpy() - prm.order_max_dx
                dx = y - prm.order_max_dx
                out[f"acc_sign_{name}"] = float((np.sign(pred_dx) == np.sign(dx)).mean())
            if target in ("near_disp", "direction_disp"):
                pred = np.stack([lg.argmax(dim=1).numpy() for lg in logits], axis=1)
                truth = derived_answer(target, y, prm.disp_max)
                ok_d = derived_answer(target, pred, prm.disp_max) == truth
                out[f"acc_derived_{name}"] = float(ok_d.mean())
                out[f"acc_derived_{name}_by_gap"] = {int(m): float(ok_d[mags == m].mean()) for m in np.unique(mags)}
            by = "gap" if target in STAGE_B else "absdx"
            out[f"acc_{name}_by_{by}"] = {int(m): float(ok[mags == m].mean()) for m in np.unique(mags)}
    return (out, probe) if return_probe else out
