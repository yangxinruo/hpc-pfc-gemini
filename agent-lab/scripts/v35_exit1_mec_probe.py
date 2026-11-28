"""Supplementary Control 2: lightweight exit-1 probe reading MEC 30-D phasor code `g` instead of local CA3 `h`.

Tests whether reading translation-equivariant MEC phase `g` naturally generalizes two-point relative displacement
(dx, dy) from the training half (x in [0, 30) / site cols 0..3) to the test half (x in [30, 60) / site cols 4..7)
WITHOUT hand-crafting the x-period-32 format `x32`, reusing model.v3_m2_exit1 and model.v3_m4_exit1.

Sources compared (3 seeds, 3 readers per seed on targets "cells" and "sites"):
    ca3_x32          baseline: CA3 h projected by ridge-fitted x32 (carries over by construction; blinds which_half)
    mec_30d          raw 30-D MEC phasor g fed directly into the standard MLP Reader([g_A, g_B])
    mec_16d_rand     fixed random 16 x 30 linear projection of MEC g (matching d_r = 16)
    mec_fast3        only the 3 shorter-period MEC modules (16, 22.6, 32 -> 18-D) into MLP Reader
    mec_rel_phase    exact pairwise phase-difference features [cos(dphi), sin(dphi)] computed from (g_A, g_B) (30-D)
                     into an MLP/linear reader (tests full translation equivariance without hand-crafted x32)

Run from agent-lab/:
    HPC_PFC_RUNS=... .venv/bin/python -m scripts.v35_exit1_mec_probe
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model import v3_m2_exit1 as ex
from hpcpfc_lab.model import v3_m4_exit1 as m4
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, table


def _identity_proj(dim: int) -> nn.Linear:
    return ex.projection(torch.eye(dim, dtype=torch.float32))


def _random_proj(in_dim: int, out_dim: int, seed: int) -> nn.Linear:
    rng = np.random.default_rng([seed, 35, 99])
    W = rng.standard_normal((out_dim, in_dim)) / np.sqrt(in_dim)
    return ex.projection(torch.as_tensor(W, dtype=torch.float32))


def _rel_phase(ga: torch.Tensor, gb: torch.Tensor) -> torch.Tensor:
    """Pairwise phase difference [cos(phi_b - phi_a), sin(phi_b - phi_a)] from 15 (cos, sin) pairs (N, 30)."""
    ca, sa = ga[:, 0::2], ga[:, 1::2]
    cb, sb = gb[:, 0::2], gb[:, 1::2]
    cos_d = ca * cb + sa * sb
    sin_d = sb * ca - cb * sa
    return torch.stack([cos_d, sin_d], dim=-1).flatten(1)


class RelPhaseReader(nn.Module):
    """MLP taking pairwise phase differences (cos dphi, sin dphi) of MEC g (30-D) -> dx, dy heads."""

    def __init__(self, in_dim: int, n_classes: tuple, hidden: tuple):
        super().__init__()
        layers, width = [], in_dim
        for hdim in hidden:
            layers += [nn.Linear(width, hdim), nn.ReLU()]
            width = hdim
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(width, n) for n in n_classes])

    def forward(self, ga: torch.Tensor, gb: torch.Tensor) -> list[torch.Tensor]:
        z = self.body(_rel_phase(ga, gb))
        return [head(z) for head in self.heads]


def train_rel_reader(G: torch.Tensor, target: str, region: tuple, prm: ex.Exit1M2Params, side: int,
                     seed: int, steps: int) -> RelPhaseReader:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    reader = RelPhaseReader(G.shape[1], prm.n_classes(target), prm.hidden)
    opt = torch.optim.Adam(reader.parameters(), lr=prm.lr)
    ce = nn.CrossEntropyLoss()
    for _ in range(steps):
        ia, ib, lab = ex.sample(rng, prm.batch, target, region, prm, side)
        lx, ly = reader(G[ia], G[ib])
        lab = torch.as_tensor(lab)
        loss = ce(lx, lab[:, 0]) + ce(ly, lab[:, 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return reader


def run_probe(seeds: list[int], steps: int, readers_per: int) -> dict:
    prm = ex.Exit1M2Params(
        targets=("cells", "sites"),
        readers_per=readers_per,
        steps=steps,
        hidden=(128, 128),
        xy_formats={"x32": {"x": (32.0,), "y": (64.0, 32.0, 16.0)}},
        formats=("x32",),
    )
    rows = []
    half_rows = []
    for seed in seeds:
        print(f"  running seed {seed}...", flush=True)
        model = build_model(preset_config("v3.5"), seed)
        side = model.mec.lattice.side
        pos = model.mec.lattice.all_positions()
        with torch.no_grad():
            G_all = model.mec.encode(pos).to(torch.float32)                # (3600, 30)
            H_all = model.ca3.address(model.mec.encode(pos)).to(torch.float32)
            H_rms = float(torch.sqrt((H_all ** 2).mean()))
            H_norm = H_all / H_rms

        # 1. Baseline: CA3 h -> x32
        proj_x32, r2_x32 = ex.fit_format(H_norm, "x32", prm, side, model.cfg.d_r)
        R_x32 = ex.r_map(H_norm, proj_x32)
        wh_x32 = m4.which_half(R_x32, 32, prm, seed=seed, steps=800)

        # 2. MEC 30-D raw g
        proj_mec30 = _identity_proj(G_all.shape[1])
        R_mec30 = G_all.numpy().reshape(side, side, -1)
        wh_mec30 = m4.which_half(R_mec30, 32, prm, seed=seed, steps=800)

        # 3. MEC 16-D fixed random projection
        proj_mec16 = _random_proj(G_all.shape[1], model.cfg.d_r, seed)

        # 4. MEC fast 3 modules (periods 16, 22.6, 32 -> first 18 dims)
        G_fast = G_all[:, :18]
        proj_fast = _identity_proj(18)

        half_rows.append({
            "seed": seed, "x32_fit_r2": r2_x32,
            "x32_which_half_test": wh_x32["half_acc_test"],
            "mec30_which_half_test": wh_mec30["half_acc_test"],
        })

        for source, feat, proj in (
            ("ca3_x32", H_norm, proj_x32),
            ("mec_30d", G_all, proj_mec30),
            ("mec_16d_rand", G_all, proj_mec16),
            ("mec_fast3", G_fast, proj_fast),
        ):
            for target in prm.targets:
                tr, te = prm.region(target, "train"), prm.region(target, "test")
                for k in range(readers_per):
                    rseed = ex.reader_seed(seed, k, target)
                    reader = ex.train_reader(feat, proj, target, tr, prm, side, rseed, steps=steps)
                    rows.append({
                        "seed": seed, "source": source, "target": target, "reader": k,
                        "acc_train": ex.reader_accuracy(reader, feat, target, tr, prm, side),
                        "acc_test": ex.reader_accuracy(reader, feat, target, te, prm, side),
                    })

        # 5. MEC 30-D with explicit pairwise phase-difference features
        for target in prm.targets:
            tr, te = prm.region(target, "train"), prm.region(target, "test")
            for k in range(readers_per):
                rseed = ex.reader_seed(seed, k, target)
                reader = train_rel_reader(G_all, target, tr, prm, side, rseed, steps=steps)
                rows.append({
                    "seed": seed, "source": "mec_rel_phase", "target": target, "reader": k,
                    "acc_train": ex.reader_accuracy(reader, G_all, target, tr, prm, side),
                    "acc_test": ex.reader_accuracy(reader, G_all, target, te, prm, side),
                })

    return {"rows": rows, "which_half": half_rows}


def format_report(res: dict) -> str:
    sources = ("ca3_x32", "mec_30d", "mec_16d_rand", "mec_fast3", "mec_rel_phase")
    targets = ("cells", "sites")
    body = []
    for src in sources:
        for tgt in targets:
            sub = [r for r in res["rows"] if r["source"] == src and r["target"] == tgt]
            tr = [r["acc_train"] for r in sub]
            te = [r["acc_test"] for r in sub]
            body.append([src, tgt, f"{np.mean(tr):.4f}", f"{np.mean(te):.4f}", f"{min(te):.4f}", f"{max(te):.4f}"])
    out = [
        "=== Supp Control 2: Exit 1 cross-half displacement probe (train left half -> test right half) ===",
        table(["source", "target", "train mean", "test mean", "test min", "test max"], body),
        "",
        "=== Half-plane identifiability (which_half held-out acc; chance = 0.50) ===",
        table(["seed", "x32 fit R2", "x32 which_half", "mec_30d which_half"], [
            [str(r["seed"]), f"{r['x32_fit_r2']:.4f}", f"{r['x32_which_half_test']:.4f}",
             f"{r['mec30_which_half_test']:.4f}"] for r in res["which_half"]
        ]),
    ]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--readers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v35_exit1_mec_probe")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, vars(args), None)
    t0 = time.time()
    res = run_probe(args.seeds, args.steps, args.readers)
    rep = format_report(res)
    print(rep, flush=True)
    print(f"\ndone in {time.time() - t0:.1f} s; run directory: {run_dir}", flush=True)
    (run_dir / "results.json").write_text(json.dumps(res, default=jsonable))
    (run_dir / "report.txt").write_text(rep + "\n")


if __name__ == "__main__":
    main()
