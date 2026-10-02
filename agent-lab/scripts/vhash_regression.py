"""Print a seed-by-seed comparison of hpcpfc_lab.hpc with the as-is Vector-HaSH baseline.

Replays the notebooks with np.random.RandomState(seed) (same random stream as the
baseline run) and prints, for every quantity, the largest deviation from
tests/data/vhash_reference.json. Run from agent-lab/:

    .venv/bin/python -m scripts.vhash_regression                    # all parts, seeds 0 1 2 (~4 min)
    .venv/bin/python -m scripts.vhash_regression --parts fig2 --no-basin
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc import vhash_replay as vr
from hpcpfc_lab.hpc.config import load_config

AGENT_LAB = Path(__file__).resolve().parents[1]


def row(name: str, ours, ref, exact: bool = False) -> str:
    ours, ref = np.asarray(ours, dtype=float), np.asarray(ref, dtype=float)
    diff = float(np.max(np.abs(ours - ref))) if ours.size else 0.0
    ok = diff == 0 if exact else diff <= 1e-12
    return f"  {name:<36} max |ours - baseline| = {diff:9.2e}   {'OK' if ok else 'DIFFERS'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--parts", nargs="+", default=["fig2", "fig3", "rooms11"], choices=["fig2", "fig3", "rooms11"])
    ap.add_argument("--no-basin", action="store_true", help="skip the Fig. 2 scaffold basin and Fig. 3 cue basin")
    args = ap.parse_args()

    ref = json.loads((AGENT_LAB / "tests" / "data" / "vhash_reference.json").read_text())
    ring = load_config(AGENT_LAB / "configs" / "hpc" / "fig23_ring1d.json")
    rooms = load_config(AGENT_LAB / "configs" / "hpc" / "rooms11_2d.json")

    for seed in args.seeds:
        if "fig2" in args.parts:
            t = time.time()
            out = vr.fig2(ring, np.random.RandomState(seed), vr.Fig2Params(basin=not args.no_basin))
            r = ref["fig2"]["seeds"][seed]
            print(f"fig2 seed {seed} ({time.time() - t:.0f} s): capacity {out['capacity'].tolist()} "
                  f"(baseline {[int(c) for c in r['capacity']]})")
            print(row("err_gcpc (trained patterns)", out["err_trained"], r["err_trained"]))
            print(row("num_correct (trained patterns)", out["n_correct_trained"], r["n_correct_trained"], exact=True))
            print(row("err_gcpc (all 3600, generalization)", out["err_all"], r["err_all"]))
            print(row("num_correct (all 3600)", out["n_correct_all"], r["n_correct_all"], exact=True))
            if not args.no_basin:
                not_fixed = np.flatnonzero(out["basin_p_correct_per_pos"][0] < 1).tolist()
                print(row("basin p(correct) per noise level", out["basin_p_correct"], r["basin_p_correct"]))
                print(f"  not fixed at zero noise: {not_fixed} (baseline {r['basin_not_fixed_at_zero_noise']})")
        if "fig3" in args.parts:
            t = time.time()
            out = vr.fig3(ring, np.random.RandomState(seed), vr.Fig3Params(cue_basin=not args.no_basin))
            r = ref["fig3"]["seeds"][seed]
            print(f"fig3 seed {seed} ({time.time() - t:.0f} s)")
            for key in ("err_sensl1", "err_pc", "MI") + (() if args.no_basin else ("cue_p_correct",)):
                print(row(key, out[key], r[key]))
            print(f"  s bit error at Npatts 601/1001/2001/3401: "
                  f"{np.round(out['err_sensl1'][[3, 5, 10, 17]], 3).tolist()}")
        if "rooms11" in args.parts:
            out = vr.rooms11(rooms, np.random.RandomState(seed))
            print(f"rooms11 seed {seed}: max error g {out['err_g'].max():.1e}, p {out['err_p'].max():.1e}, "
                  f"s {out['err_s'].max():.1e}; decoded route == true route: "
                  f"{np.array_equal(out['decoded'], out['route'])}")


if __name__ == "__main__":
    main()
