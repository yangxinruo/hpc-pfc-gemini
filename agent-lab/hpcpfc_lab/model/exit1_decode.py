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
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

INPUTS = ("learned_P", "random_P", "h", "mec_phase", "place")
TARGETS = ("order", "displacement", "order_dx")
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


# ---- probe --------------------------------------------------------------------------------------------------------

class Probe(nn.Module):
    """features of A and B (shared readout P for exit 1) -> MLP -> heads."""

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
        layers, width = [], 2 * n_in
        for h in prm.hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.body = nn.Sequential(*layers)
        n_cls = 2 * prm.disp_max + 1
        if target == "order":
            heads = [nn.Linear(width, 2)]
        elif target == "order_dx":
            heads = [nn.Linear(width, 2 * prm.order_max_dx + 1)]
        else:
            heads = [nn.Linear(width, n_cls), nn.Linear(width, n_cls)]
        self.heads = nn.ModuleList(heads)

    def readout(self, idx: torch.Tensor) -> torch.Tensor:
        f = self.feats[idx]
        return f @ self.P.T if self.kind in BOTTLENECKED else f

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> list[torch.Tensor]:
        z = self.body(torch.cat([self.readout(a), self.readout(b)], dim=1))
        return [head(z) for head in self.heads]


def _correct(logits: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    if len(logits) == 1:
        return logits[0].argmax(dim=1) == y
    return (logits[0].argmax(dim=1) == y[:, 0]) & (logits[1].argmax(dim=1) == y[:, 1])


def _loss(logits: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    if len(logits) == 1:
        return nn.functional.cross_entropy(logits[0], y)
    return nn.functional.cross_entropy(logits[0], y[:, 0]) + nn.functional.cross_entropy(logits[1], y[:, 1])


def train_and_test(feats: np.ndarray, kind: str, d_r: int | None, target: str, prm: DecodeParams, side: int,
                   seed: int) -> dict:
    """Train on pairs in the training region, then evaluate fresh pairs in both regions."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(INPUTS.index(kind), d_r or 0,
                                                                          TARGETS.index(target))))
    probe = Probe(torch.as_tensor(feats, dtype=torch.float32), kind, d_r, target, prm, gen)
    opt = torch.optim.Adam([p for p in probe.parameters() if p.requires_grad], lr=prm.lr)
    train_region = prm.regions["train"]
    curve = []
    for it in range(prm.steps):
        a, b, y, _ = sample_pairs(rng, prm.batch, target, train_region, side, prm)
        logits = probe(torch.as_tensor(a), torch.as_tensor(b))
        loss = _loss(logits, torch.as_tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 200 == 0 or it == prm.steps - 1:
            curve.append((it, float(loss.detach())))
    out = {"input": kind, "d_r": d_r, "target": target, "loss_curve": curve}
    with torch.no_grad():
        for name, region in prm.regions.items():
            a, b, y, dx = sample_pairs(rng, prm.n_eval, target, region, side, prm)
            logits = probe(torch.as_tensor(a), torch.as_tensor(b))
            ok = _correct(logits, torch.as_tensor(y)).numpy()
            out[f"acc_{name}"] = float(ok.mean())
            if target == "order_dx":
                pred_dx = logits[0].argmax(dim=1).numpy() - prm.order_max_dx
                out[f"acc_sign_{name}"] = float((np.sign(pred_dx) == np.sign(dx)).mean())
            mags = np.abs(dx)
            out[f"acc_{name}_by_absdx"] = {int(m): float(ok[mags == m].mean()) for m in np.unique(mags)}
    return out
