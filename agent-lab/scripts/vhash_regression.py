"""Seed-by-seed comparison of hpcpfc_lab.hpc with the as-is Vector-HaSH baseline.

Replays the notebooks with np.random.RandomState(seed) (same random stream as the
baseline run) and reports, for every quantity, the largest deviation from
tests/data/vhash_reference.json. Writes a run directory
$HPC_PFC_RUNS/lab/<stamp>_vhash_numpy_regression/ with run_meta.json, report.txt
(the printed table), summary.json (deviations per seed) and outputs_seed<s>.npz.
Run from agent-lab/:

    .venv/bin/python -m scripts.vhash_regression                    # all parts, seeds 0 1 2 (~4 min)
    .venv/bin/python -m scripts.vhash_regression --parts fig2 --no-basin --no-save
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc import vhash_replay as vr
from hpcpfc_lab.hpc.config import load_config
from hpcpfc_lab.paths import new_run_dir, write_run_meta

AGENT_LAB = Path(__file__).resolve().parents[1]
REFERENCE = AGENT_LAB / "tests" / "data" / "vhash_reference.json"
CONFIGS = {"ring": AGENT_LAB / "configs" / "hpc" / "fig23_ring1d.json",
           "rooms": AGENT_LAB / "configs" / "hpc" / "rooms11_2d.json"}
FLOAT_ATOL = 1e-12


class Report:
    """Prints lines and keeps them for report.txt; collects deviations for summary.json."""

    def __init__(self):
        self.lines: list[str] = []
        self.summary: dict[str, dict] = {}

    def log(self, line: str = ""):
        print(line, flush=True)
        self.lines.append(line)

    def compare(self, part: str, seed: int, name: str, ours, ref, exact: bool = False):
        ours, ref = np.asarray(ours, dtype=float), np.asarray(ref, dtype=float)
        diff = float(np.max(np.abs(ours - ref))) if ours.size else 0.0
        ok = diff == 0 if exact else diff <= FLOAT_ATOL
        self.summary.setdefault(f"{part}_seed{seed}", {})[name] = {"max_abs_diff": diff, "match": ok, "exact": exact}
        self.log(f"  {name:<36} max |ours - baseline| = {diff:9.2e}   {'OK' if ok else 'DIFFERS'}")

    def note(self, part: str, seed: int, name: str, value):
        self.summary.setdefault(f"{part}_seed{seed}", {})[name] = value


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--parts", nargs="+", default=["fig2", "fig3", "rooms11"], choices=["fig2", "fig3", "rooms11"])
    ap.add_argument("--no-basin", action="store_true", help="skip the Fig. 2 scaffold basin and Fig. 3 cue basin")
    ap.add_argument("--no-save", action="store_true", help="only print; do not create a run directory")
    args = ap.parse_args()

    ref = json.loads(REFERENCE.read_text())
    ring, rooms = load_config(CONFIGS["ring"]), load_config(CONFIGS["rooms"])
    fig2_prm = vr.Fig2Params(basin=not args.no_basin)
    fig3_prm = vr.Fig3Params(cue_basin=not args.no_basin)
    rooms_prm = vr.Rooms11Params()

    run_dir = None
    if not args.no_save:
        run_dir = new_run_dir("vhash_numpy_regression")
        config = {"args": vars(args),
                  "model": {k: dataclasses.asdict(c) for k, c in (("ring", ring), ("rooms", rooms))},
                  "model_files": {k: str(p.relative_to(AGENT_LAB)) for k, p in CONFIGS.items()},
                  "fig2": dataclasses.asdict(fig2_prm), "fig3": dataclasses.asdict(fig3_prm),
                  "rooms11": dataclasses.asdict(rooms_prm)}
        write_run_meta(run_dir, config=config, seed=args.seeds,
                       extra={"random_stream": "np.random.RandomState(seed), notebook order",
                              "reference": str(REFERENCE.relative_to(AGENT_LAB)),
                              "reference_source": ref["_source"],
                              "numpy": np.__version__})
        print(f"run dir: {run_dir}")

    rep = Report()
    for seed in args.seeds:
        outputs: dict[str, np.ndarray] = {}
        if "fig2" in args.parts:
            t = time.time()
            out = vr.fig2(ring, np.random.RandomState(seed), fig2_prm)
            r = ref["fig2"]["seeds"][seed]
            rep.log(f"fig2 seed {seed} ({time.time() - t:.0f} s): capacity {out['capacity'].tolist()} "
                    f"(baseline {[int(c) for c in r['capacity']]})")
            rep.compare("fig2", seed, "capacity", out["capacity"], r["capacity"], exact=True)
            rep.compare("fig2", seed, "err_gcpc (trained patterns)", out["err_trained"], r["err_trained"])
            rep.compare("fig2", seed, "num_correct (trained patterns)", out["n_correct_trained"], r["n_correct_trained"], exact=True)
            rep.compare("fig2", seed, "err_gcpc (all 3600, generalization)", out["err_all"], r["err_all"])
            rep.compare("fig2", seed, "num_correct (all 3600)", out["n_correct_all"], r["n_correct_all"], exact=True)
            if not args.no_basin:
                not_fixed = np.flatnonzero(out["basin_p_correct_per_pos"][0] < 1).tolist()
                rep.compare("fig2", seed, "basin p(correct) per noise level", out["basin_p_correct"], r["basin_p_correct"])
                rep.log(f"  not fixed at zero noise: {not_fixed} (baseline {r['basin_not_fixed_at_zero_noise']})")
                rep.note("fig2", seed, "not_fixed_at_zero_noise",
                         {"ours": not_fixed, "baseline": r["basin_not_fixed_at_zero_noise"],
                          "match": not_fixed == r["basin_not_fixed_at_zero_noise"]})
            outputs.update({f"fig2_{k}": v for k, v in out.items()})
        if "fig3" in args.parts:
            t = time.time()
            out = vr.fig3(ring, np.random.RandomState(seed), fig3_prm)
            r = ref["fig3"]["seeds"][seed]
            rep.log(f"fig3 seed {seed} ({time.time() - t:.0f} s)")
            for key in ("err_sensl1", "err_pc", "MI") + (() if args.no_basin else ("cue_p_correct",)):
                rep.compare("fig3", seed, key, out[key], r[key])
            rep.log(f"  s bit error at Npatts 601/1001/2001/3401: "
                    f"{np.round(out['err_sensl1'][[3, 5, 10, 17]], 3).tolist()}")
            outputs.update({f"fig3_{k}": v for k, v in out.items()})
        if "rooms11" in args.parts:
            out = vr.rooms11(rooms, np.random.RandomState(seed), rooms_prm)
            same_route = bool(np.array_equal(out["decoded"], out["route"]))
            rep.log(f"rooms11 seed {seed}: max error g {out['err_g'].max():.1e}, p {out['err_p'].max():.1e}, "
                    f"s {out['err_s'].max():.1e}; decoded route == true route: {same_route}")
            rep.note("rooms11", seed, "max_err", {k: float(out[k].max()) for k in ("err_g", "err_p", "err_s")})
            rep.note("rooms11", seed, "decoded_equals_route", same_route)
            outputs.update({f"rooms11_{k}": v for k, v in out.items()})
        if run_dir is not None:
            np.savez_compressed(run_dir / f"outputs_seed{seed}.npz", **outputs)

    all_match = all(v["match"] for part in rep.summary.values() for v in part.values()
                    if isinstance(v, dict) and "match" in v)
    rep.log(f"all compared quantities match: {all_match}")
    if run_dir is not None:
        (run_dir / "report.txt").write_text("\n".join(rep.lines) + "\n")
        (run_dir / "summary.json").write_text(json.dumps({"all_match": all_match, **rep.summary}, indent=1))
        print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
