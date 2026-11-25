"""v3.x direction 1, step 5 (the quantitative part): is the code curved? For the variables of step 3, the linear
decoder (decode.cv_decode) against a nonlinear one (k nearest neighbours on z's top principal components), both
cross-validated by episode on the same rows. A large gap means the variable is held on a curved manifold that a
linear readout misses. UMAP / t-SNE pictures are not made here (the plan: only as illustrations, after this check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_nonlinear --records <record run dir>

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_nonlinear/: run_meta.json, nonlinear.log, results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hpcpfc_lab.analysis.decode import cv_decode, score_of, subsample
from hpcpfc_lab.analysis.record import Record, record_path
from hpcpfc_lab.analysis.variables import variables
from hpcpfc_lab.paths import new_run_dir, write_run_meta

LABELS = ("main_s0", "main_s1", "main_s2", "alone128_s0", "alone128_s1", "alone128_s2", "alone512_s0")
VARS = ("study_n_seen", "study_hop", "stage", "heading_blank", "k_left", "progress", "hop_phase", "answer_index")
N_PC, K = 30, 15


def knn_cv(F, y, groups, kind, max_rows=20000, folds=5):
    rows = subsample(len(y), groups, max_rows, 0)
    F, y, groups = np.asarray(F, dtype=np.float32)[rows], np.asarray(y)[rows], np.asarray(groups)[rows]
    pred = np.zeros(len(y), dtype=float)
    for tr, te in GroupKFold(n_splits=folds).split(F, y, groups):
        est = KNeighborsClassifier(K) if kind == "class" else KNeighborsRegressor(K)
        m = make_pipeline(StandardScaler(), PCA(min(N_PC, F.shape[1])), est).fit(F[tr], y[tr])
        pred[te] = m.predict(F[te])
    if kind == "class":
        return {"acc": float((pred == y).mean())}
    return {"r2": float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--tag", default="v3_an_nonlinear")
    args = ap.parse_args()
    rec_run = Path(args.records).expanduser().resolve()
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": str(rec_run), "labels": LABELS, "vars": VARS, "n_pc": N_PC, "k": K}, seed=0)
    log_file = open(run_dir / "nonlinear.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    out = {}
    try:
        for label in LABELS:
            rec = Record.load(record_path(rec_run / "records", label, "survey"))
            vs = variables(rec)
            out[label] = {}
            for name in VARS:
                if name not in vs:
                    continue
                v = vs[name]
                F, g = rec.st["z"][v.mask], rec.st["ep"][v.mask]
                lin = score_of(cv_decode(F, v.y, g, v.kind))
                nl = score_of(knn_cv(F, v.y, g, v.kind))
                out[label][name] = {"linear": lin, "knn": nl, "kind": v.kind}
                log(f"{label} {name:14s}: linear {lin:.3f}, kNN {nl:.3f} (gap {nl - lin:+.3f})")
            (run_dir / "results.json").write_text(json.dumps(out))
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
