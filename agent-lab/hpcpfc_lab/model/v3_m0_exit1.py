"""v3-M0 check 15: exit 1 (r = P_r h) on the plane, report only (model spec v3.3 section 7 and section 10).

No PFC. A probe names the displacement between two positions from r at both: features h(A), h(B) (h divided by its
RMS over all lattice points) -> shared P_r (d_r x N_h, no bias) -> MLP -> two (2 disp_max + 1)-way heads (dx, dy),
right when both are (the "displacement" target of model.exit1_decode, with both points inside the square: the plane
does not wrap). Regions are ranges of x; y is anywhere in the square.

Per code and P_r seed, three stages:
    whole        P_r and an MLP trained on pairs over the whole square (the pretraining decided 2026-11-13), then P_r
                 is frozen; accuracy in the training and in the test region
    reader       the frozen P_r with a NEW MLP trained on pairs of the training region only (PFC's situation: its
                 rules are learned in the training region); accuracy in both regions. This is the open question of
                 v3.3 spec section 7: it depended on the P_r seed in the scratch check (0.99 or 0.16)
    region_only  P_r and an MLP both trained in the training region only (why P_r is pretrained on the whole square)

The pretrained P_r of stage "whole" is returned acting on h itself (P / rms), as model.exit1 expects it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.step import HPCModel

STAGES = ("whole", "reader", "region_only")


@dataclass(frozen=True)
class Exit1Params:
    codes: tuple[str, ...] = ("v3.3",)
    p_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    reader_seeds: int = 2
    regions: dict = field(default_factory=lambda: {"train": (0, 30), "test": (30, 60)})
    disp_max: int = 8
    hidden: tuple[int, ...] = (256, 256)
    steps: int = 12000
    batch: int = 512
    lr: float = 1e-3
    n_eval: int = 20000

    @classmethod
    def from_dict(cls, d: dict) -> Exit1Params:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("codes", "p_seeds", "hidden"):
            if k in kw:
                kw[k] = tuple(kw[k])
        if "regions" in kw:
            kw["regions"] = {name: tuple(int(c) for c in v) for name, v in kw["regions"].items()}
        return cls(**kw)


def h_features(model: HPCModel) -> tuple[torch.Tensor, float]:
    """h at every lattice point, (n_pos, N_h) float32 divided by its RMS, and that RMS."""
    with torch.no_grad():
        h = model.ca3.address(model.mec.encode(model.mec.lattice.all_positions()))
    rms = float(torch.sqrt((h ** 2).mean()))
    return (h / rms).to(torch.float32), rms


def sample_pairs(rng: np.random.Generator, n: int, region: tuple[int, int], side: int, disp_max: int):
    """Flat indices of A and B (n,), both with x inside `region` and y inside the square, and labels (n, 2) =
    (dx, dy) + disp_max with |dx|, |dy| <= disp_max (rejection sampling, uniform over the admissible pairs)."""
    lo, hi = region
    a_list, b_list = [], []
    got = 0
    while got < n:
        m = 4 * (n - got) + 16
        ax, ay = rng.integers(lo, hi, m), rng.integers(0, side, m)
        dx, dy = rng.integers(-disp_max, disp_max + 1, m), rng.integers(-disp_max, disp_max + 1, m)
        bx, by = ax + dx, ay + dy
        ok = (bx >= lo) & (bx < hi) & (by >= 0) & (by < side)
        a_list.append(np.stack([ax[ok], ay[ok]], axis=1))
        b_list.append(np.stack([bx[ok], by[ok]], axis=1))
        got += int(ok.sum())
    a, b = np.concatenate(a_list)[:n], np.concatenate(b_list)[:n]
    return a[:, 0] * side + a[:, 1], b[:, 0] * side + b[:, 1], (b - a) + disp_max


class Probe(nn.Module):
    """h features of two points -> shared P_r -> MLP -> the two displacement heads."""

    def __init__(self, proj: nn.Linear, prm: Exit1Params):
        super().__init__()
        self.proj = proj
        layers, width = [], 2 * proj.out_features
        for hdim in prm.hidden:
            layers += [nn.Linear(width, hdim), nn.ReLU()]
            width = hdim
        self.body = nn.Sequential(*layers)
        n_cls = 2 * prm.disp_max + 1
        self.head_x, self.head_y = nn.Linear(width, n_cls), nn.Linear(width, n_cls)

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.body(torch.cat([self.proj(fa), self.proj(fb)], dim=1))
        return self.head_x(z), self.head_y(z)


def new_projection(model: HPCModel, seed: int) -> nn.Linear:
    """A fresh P_r for features h / rms: the model's own exit-1 initialisation (N(0, 1 / N_h)) from `seed`."""
    proj = nn.Linear(model.n_h, model.cfg.d_r, bias=False)
    gen = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        proj.weight.copy_(torch.randn(model.cfg.d_r, model.n_h, generator=gen) / np.sqrt(model.n_h))
    return proj


def train_probe(feat: torch.Tensor, proj: nn.Linear, region: tuple[int, int], side: int, prm: Exit1Params,
                seed: int, freeze_proj: bool = False) -> Probe:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    probe = Probe(proj, prm)
    for p in probe.proj.parameters():
        p.requires_grad_(not freeze_proj)
    opt = torch.optim.Adam([p for p in probe.parameters() if p.requires_grad], lr=prm.lr)
    ce = nn.CrossEntropyLoss()
    for _ in range(prm.steps):
        ia, ib, lab = sample_pairs(rng, prm.batch, region, side, prm.disp_max)
        lx, ly = probe(feat[ia], feat[ib])
        lab = torch.as_tensor(lab)
        loss = ce(lx, lab[:, 0]) + ce(ly, lab[:, 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return probe


@torch.no_grad()
def accuracy(probe: Probe, feat: torch.Tensor, region: tuple[int, int], side: int, prm: Exit1Params,
             seed: int = 123) -> float:
    ia, ib, lab = sample_pairs(np.random.default_rng(seed), prm.n_eval, region, side, prm.disp_max)
    lx, ly = probe(feat[ia], feat[ib])
    lab = torch.as_tensor(lab)
    return float(((lx.argmax(1) == lab[:, 0]) & (ly.argmax(1) == lab[:, 1])).float().mean())


def run_exit1(model: HPCModel, prm: Exit1Params, p_seed: int, log=print) -> tuple[list[dict], torch.Tensor]:
    """The three stages for one model and P_r seed. Returns the rows and the pretrained P_r of stage "whole" as a
    (d_r, N_h) float64 weight acting on h itself."""
    side = model.mec.lattice.side
    feat, rms = h_features(model)
    tr, te = prm.regions["train"], prm.regions["test"]
    whole = (min(tr[0], te[0]), max(tr[1], te[1]))
    rows = []

    def row(stage, probe, **extra):
        r = {"stage": stage, "p_seed": p_seed, "acc_train": accuracy(probe, feat, tr, side, prm),
             "acc_test": accuracy(probe, feat, te, side, prm), **extra}
        rows.append(r)
        log(f"  P_r seed {p_seed}, {stage}{'' if not extra else ' ' + str(extra)}: train {r['acc_train']:.3f}, "
            f"test {r['acc_test']:.3f}")

    pre = train_probe(feat, new_projection(model, p_seed), whole, side, prm, seed=p_seed)
    row("whole", pre)
    for k in range(prm.reader_seeds):
        reader = train_probe(feat, pre.proj, tr, side, prm, seed=1000 * (k + 1) + p_seed, freeze_proj=True)
        row("reader", reader, reader_seed=k)
    only = train_probe(feat, new_projection(model, p_seed), tr, side, prm, seed=p_seed)
    row("region_only", only)
    return rows, (pre.proj.weight.detach().to(torch.float64) / rms)


def summarize(rows: list[dict]) -> dict:
    """Per stage: the test (and training) accuracies over P_r seeds (readers of one P_r averaged)."""
    out = {}
    for stage in STAGES:
        seeds = sorted({r["p_seed"] for r in rows if r["stage"] == stage})
        test = [float(np.mean([r["acc_test"] for r in rows if r["stage"] == stage and r["p_seed"] == s])) for s in seeds]
        train = [float(np.mean([r["acc_train"] for r in rows if r["stage"] == stage and r["p_seed"] == s])) for s in seeds]
        out[stage] = {"p_seeds": seeds, "test": test, "train": train}
    return out
