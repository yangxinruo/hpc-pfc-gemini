"""v3.x direction 1, step 3: linear decoding of the latent variables (hpcpfc_lab.analysis.variables) from three
feature sets, cross-validated by episode, and generalization across time. Records of scripts/v3_an_record.py (set
"survey"). No training. Figures: scripts/v3_an_plot_decode.py.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_decode --records <record run dir>
    .venv/bin/python -m scripts.v3_an_decode --records <record run dir> --only main_s0 alone128_s0

Feature sets (the plan's controls, user 2026-11-18): z (the trained PFC), x (its input at the same step), untrained
(the GRU with its initial weights under the same inputs). Cross-time generalization (decoders trained on one time bin,
tested on all), for every feature set:
    study_n_seen   bins: steps since the last landmark was seen (0 .. 7)
    heading_blank  bins: steps since the last arrival (main)
    rule           bins: query step from t_act (0 .. 15)

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_decode/: run_meta.json, decode.log, results.json (scores), cross_time.npz.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.analysis import events
from hpcpfc_lab.analysis.decode import cross_time, cv_decode, score_of
from hpcpfc_lab.analysis.record import Record, load_network, record_path, untrained_z
from hpcpfc_lab.analysis.variables import variables
from hpcpfc_lab.paths import new_run_dir, write_run_meta

FEATS = ("z", "x", "untrained")
CTG = {"study_n_seen": ("study_hop", list(range(8))), "heading_blank": ("hop", list(range(1, 8))),
       "rule": ("query_step", list(range(16)))}


def ctg_bins(rec: Record, name: str) -> np.ndarray:
    if name == "study_hop":
        return events.study_hop(rec)
    if name == "hop":
        return events.steps_since(rec, events.arrived(rec))
    if name == "query_step":
        return events.query_step(rec)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--set", default="survey")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_an_decode")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rec_run = Path(args.records).expanduser().resolve()
    labels = args.only or list(json.loads((rec_run / "analysis_config.json").read_text())["networks"])
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": str(rec_run), "set": args.set, "labels": labels, "max_rows": args.max_rows,
                             "ctg": CTG}, seed=0)
    log_file = open(run_dir / "decode.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    results, ctg = {"records": str(rec_run), "set": args.set, "scores": {}}, {}
    try:
        log(f"run directory: {run_dir}")
        for label in labels:
            t0 = time.perf_counter()
            rec = Record.load(record_path(rec_run / "records", label, args.set))
            net = load_network(rec.meta["run"], label)
            F = {"z": rec.st["z"], "x": rec.st["x"], "untrained": untrained_z(rec, net)}
            groups = rec.st["ep"]
            res = results["scores"][label] = {}
            for name, v in variables(rec).items():
                res[name] = {"kind": v.kind, "control": v.control}
                for f in FEATS:
                    r = cv_decode(F[f][v.mask], v.y, groups[v.mask], v.kind, max_rows=args.max_rows)
                    res[name][f] = r
                extra = f", chance {res[name]['z']['chance']:.2f}" if v.kind == "class" else ""
                log(f"{label} {name:14s} ({res[name]['z']['n']} rows{extra}): " +
                    ", ".join(f"{f} {score_of(res[name][f]):.3f}" for f in FEATS))
                if name in CTG:
                    bname, bvals = CTG[name]
                    bins = ctg_bins(rec, bname)[v.mask]
                    for f in FEATS:
                        c = cross_time(F[f][v.mask], v.y, groups[v.mask], bins, bvals, v.kind)
                        ctg[f"{label}__{name}__{f}"] = c["matrix"]
                        ctg[f"{label}__{name}__counts"] = np.asarray(c["counts"])
                    d = np.diag(ctg[f"{label}__{name}__z"])
                    log(f"    cross-time ({bname} {bvals[0]}..{bvals[-1]}), z: diagonal "
                        f"{np.nanmean(d):.3f}, off-diagonal {np.nanmean(ctg[f'{label}__{name}__z'][~np.eye(len(d), dtype=bool)]):.3f}")
            log(f"  ({time.perf_counter() - t0:.0f} s)")
            (run_dir / "results.json").write_text(json.dumps(results))
            np.savez(run_dir / "cross_time.npz", **ctg)
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
