"""M2b variant resample_items, no training: the oracles in PFC's place on the same episodes, once with the fixed E and
once with fresh per-episode object embeddings (markers kept). A1-A5 (A4 with both strategies), every L, D and region of
the config, objects from the config's training item set. The oracle reads x_rec with the episode's own embedding, so
the ceiling should not change: a drop would mean that HPC's storage or the jump depends on the particular E.

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2b_resample_check --config configs/v11/m2_train_resample.json --seeds 0 1 2

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2b_resample_check/ with run_meta.json, report.txt and results.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.m0_check import scaffold_fixed_points
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m1_check import DRIVERS, driver_name, on_nonfixed
from hpcpfc_lab.tasks.m2_train import load_train_config
from hpcpfc_lab.tasks.mixed import episode_embeddings, merge
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, rollout, score
from hpcpfc_lab.tasks.seq import make_batch, make_rng

EPISODE_KEY = 60      # SeedSequence spawn keys of this check
EMBED_KEY = 61


def check_seed(cfg, sp, items: str, seed: int, n: int, groups_per_batch: int) -> list[dict]:
    model = build_model(cfg, seed)
    fixed_pts = scaffold_fixed_points(model)
    E = model.cortex.E.detach().cpu().numpy()
    conds = []
    for di, (rule, strat) in enumerate(DRIVERS):
        for L in sp.lengths:
            for D in sp.delays:
                for ri, region in enumerate(sp.regions):
                    b = make_batch(rule, L, D, n, make_rng(seed, EPISODE_KEY, di, L, D, ri), cfg.n_items,
                                   model.mec.grid.side, sp.regions[region], sp.item_sets[items], sp.query_slack)
                    conds.append(({"driver": driver_name(rule, strat), "rule": rule, "L": L, "D": D,
                                   "region": region}, b, strat or ("compare" if rule == "A4" else None)))
    rows = []
    for ci in range(0, len(conds), groups_per_batch):
        chunk = conds[ci:ci + groups_per_batch]
        ok = {}
        for emb in ("fixed", "episode"):
            mb = merge([c[1] for c in chunk], [c[2] for c in chunk], sp.k_scale)
            if emb == "episode":
                mb.E = episode_embeddings(E, cfg.n_items, mb.B, make_rng(seed, EMBED_KEY, ci))
            with torch.no_grad():
                ro = rollout(model, MixedOraclePFC(model, mb), mb, labels=False)
            ok[emb] = score(ro, mb)["episode_correct"]
        for (meta, b, _), sl in zip(chunk, mb.slices):
            nonfixed = on_nonfixed(model, b, fixed_pts)
            row = {**meta, "seed": seed, "n": b.B, "n_nonfixed": int(nonfixed.sum()),
                   "n_differ": int((ok["fixed"][sl] != ok["episode"][sl]).sum())}
            for emb in ("fixed", "episode"):
                c = ok[emb][sl]
                row[f"acc_{emb}"] = float(c.mean())
                row[f"wrong_{emb}"] = int((~c).sum())
                row[f"wrong_{emb}_fixed_points"] = int((~c & ~nonfixed).sum())
            rows.append(row)
    return rows


def report(rows: list[dict]) -> list[str]:
    out = [f"{'driver':>12} {'conditions':>10} {'min acc fixed E':>16} {'min acc fresh E':>16} "
           f"{'wrong fixed / fresh':>20} {'on fixed points':>16} {'episodes differ':>16}"]
    for name in dict.fromkeys(r["driver"] for r in rows):
        rs = [r for r in rows if r["driver"] == name]
        out.append(f"{name:>12} {len(rs):>10} {min(r['acc_fixed'] for r in rs):>16.3f} "
                   f"{min(r['acc_episode'] for r in rs):>16.3f} "
                   f"{sum(r['wrong_fixed'] for r in rs):>9} / {sum(r['wrong_episode'] for r in rs):<8} "
                   f"{sum(r['wrong_fixed_fixed_points'] for r in rs):>7} / "
                   f"{sum(r['wrong_episode_fixed_points'] for r in rs):<6} {sum(r['n_differ'] for r in rs):>16}")
    out.append(f"episodes: {sum(r['n'] for r in rows)} per embedding setting; 'on fixed points' = wrong episodes "
               "whose every slot is a fixed point of the scaffold")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n", type=int, default=64, help="episodes per (driver, L, D, region)")
    ap.add_argument("--groups-per-batch", type=int, default=4)
    args = ap.parse_args()
    cfg, sp, tp, *_, seeds, raw = load_train_config(args.config)
    seeds = seeds if args.seeds is None else args.seeds
    run_dir = new_run_dir("v11_m2b_resample_check")
    write_run_meta(run_dir, raw, seeds[0], extra={"config_path": args.config, "seeds": seeds, "n": args.n,
                                                  "items": tp.items})
    lines, all_rows = [], []
    for seed in seeds:
        t0 = time.time()
        rows = check_seed(cfg, sp, tp.items, seed, args.n, args.groups_per_batch)
        all_rows += rows
        lines += [f"== seed {seed} ({time.time() - t0:.0f} s)", *report(rows)]
        print("\n".join(lines[-(len(report(rows)) + 1):]), flush=True)
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    (run_dir / "results.json").write_text(json.dumps({"rows": all_rows}, default=jsonable))
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
