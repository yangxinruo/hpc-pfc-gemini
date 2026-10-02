"""Extract per-seed baseline numbers from the as-is Vector-HaSH runs into a test fixture.

Reads the notebook dumps under $HPC_PFC_RUNS/lab/ (runs listed in
handoffs/2026-10-02_vhash-baseline.md and 2026-10-02_vhash-path-integration.md)
and writes tests/data/vhash_reference.json, so the regression tests do not need
the run directories. Run once from agent-lab/:

    .venv/bin/python -m scripts.extract_vhash_reference
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hpcpfc_lab.paths import runs_root

RUNS = {
    "fig2": ["20261002-035942_vhash_fig2_seed0", "20261002-040028_vhash_fig2_seed1",
             "20261002-040114_vhash_fig2_seed2"],
    "fig2_generalization": ["20261002-040200_vhash_fig2_generalization_seed0",
                            "20261002-040246_vhash_fig2_generalization_seed1",
                            "20261002-040331_vhash_fig2_generalization_seed2"],
    "fig3": ["20261002-035942_vhash_fig3_seed0", "20261002-040814_vhash_fig3_seed1",
             "20261002-040815_vhash_fig3_seed2"],
    "rooms11": ["20261002-140949_vhash_11rooms_path_integration_seed0",
                "20261002-141028_vhash_11rooms_path_integration_seed1",
                "20261002-141037_vhash_11rooms_path_integration_seed2"],
}
OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "vhash_reference.json"


def load(run: str, cell: int) -> dict[str, np.ndarray]:
    with np.load(runs_root() / "lab" / run / "dumps" / f"cell{cell:02d}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def tolist(x) -> list:
    return np.asarray(x).tolist()


def extract() -> dict:
    ref = {"_source": {k: [f"lab/{r}" for r in v] for k, v in RUNS.items()},
           "_note": "Per-seed numbers from the as-is Vector-HaSH runs (seeds 0, 1, 2); "
                    "written by scripts/extract_vhash_reference.py.",
           "seeds": [0, 1, 2]}

    fig2 = {"seeds": []}
    for seed, (run, run_gen) in enumerate(zip(RUNS["fig2"], RUNS["fig2_generalization"])):
        c3, c4, c6 = load(run, 3), load(run, 4), load(run, 6)
        g3, g6 = load(run_gen, 3), load(run_gen, 6)
        # The generalization variant draws the same random numbers, so its basin cell is identical.
        if not np.array_equal(c6["correct_per_pat"], g6["correct_per_pat"]):
            raise RuntimeError(f"seed {seed}: basin differs between fig2 and fig2_generalization")
        basin = c6["correct_per_pat"]
        fig2["seeds"].append({
            "err_trained": tolist(c3["err_gcpc"][:, :, 0]),
            "n_correct_trained": tolist(c3["num_correct"][:, :, 0]),
            "err_all": tolist(g3["err_gcpc"][:, :, 0]),
            "n_correct_all": tolist(g3["num_correct"][:, :, 0]),
            "capacity": tolist(c4["capacity"][:, 0]),
            "basin_p_correct": tolist(basin.mean(axis=1)),
            "basin_not_fixed_at_zero_noise": tolist(np.flatnonzero(basin[0] < 1)),
        })
        if seed == 0:
            fig2.update(Np_lst=tolist(c3["Np_lst"]), Npatts_lst=tolist(c3["Npatts_lst"]),
                        n_iter=int(c3["Niter"]), basin_noise=tolist(c6["noise_vals"]),
                        basin_Np=int(c6["Np"]), basin_runs=int(c6["basin_runs"]))
    ref["fig2"] = fig2

    fig3 = {"seeds": []}
    for seed, run in enumerate(RUNS["fig3"]):
        c3, c4 = load(run, 3), load(run, 4)
        fig3["seeds"].append({
            "err_sensl1": tolist(c3["err_sensl1"][0, :, 0]),
            "err_pc": tolist(c3["err_pc"][0, :, 0]),
            "MI": tolist(c3["MI"][0, :, 0]),
            "cue_p_correct": tolist(c4["correct_per_pat"].mean(axis=1)),
        })
        if seed == 0:
            fig3.update(Npatts_lst=tolist(c3["Npatts_lst"]), Np=int(c3["Np_lst"][0]),
                        Ns=int(c3["Ns"]), n_iter=int(c3["Niter"]),
                        cue_flip=tolist(c4["noise_vals"]), cue_Npatts=int(c4["Npatts"]))
    ref["fig3"] = fig3

    rooms = {"seeds": []}
    for seed, run in enumerate(RUNS["rooms11"]):
        c19, c20 = load(run, 19), load(run, 20)
        on_route = {tuple(x) for x in c20["path_locations"]}
        rooms["seeds"].append({
            "train_score": float(c19["train_score"]),
            "max_err_g": float(c20["err_g"].max()),
            "max_err_p": float(c20["err_p"].max()),
            "max_err_s": float(c20["err_s"].max()),
            "frac_decoded_on_route": float(np.mean([tuple(x) in on_route for x in c20["decoded_path_locations"]])),
            "decoded_equals_route": bool(np.array_equal(c20["decoded_path_locations"], c20["path_locations"])),
        })
        if seed == 0:
            rooms["route"] = tolist(c20["path_locations"])
    ref["rooms11"] = rooms
    return ref


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    ref = extract()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ref, indent=1) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")
    for seed, s in enumerate(ref["fig2"]["seeds"]):
        print(f"fig2 seed {seed}: capacity {s['capacity']}, basin p(correct) at 0/1/2/3 = "
              f"{[round(s['basin_p_correct'][i], 3) for i in (0, 2, 4, 6)]}, "
              f"not fixed at zero noise: {s['basin_not_fixed_at_zero_noise']}")
    for seed, s in enumerate(ref["fig3"]["seeds"]):
        print(f"fig3 seed {seed}: s error at Npatts 601/1001/2001/3401 = "
              f"{[round(s['err_sensl1'][i], 3) for i in (3, 5, 10, 17)]}, cue basin at 0.1/0.2/0.3 = "
              f"{[round(s['cue_p_correct'][i], 3) for i in (2, 4, 6)]}")
    for seed, s in enumerate(ref["rooms11"]["seeds"]):
        print(f"rooms11 seed {seed}: {s}")


if __name__ == "__main__":
    main()
