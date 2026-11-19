"""v3.x direction 1, v3-M4: with the learned exit 1 (P_r), does PFC's state leave the training half's manifold in the
test half (plan step 6)? Records of scripts/v3_an_record.py (configs/v3/analysis_m4.json, set "survey": every rule
of v3-M4, both halves, the same conditions in each). No training. Figure: scripts/v3_an_plot_m4.py --region.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_m4_region --records <record run dir>

For each network and feature set (z, the input x, the untrained z under the same inputs):
    off_pc     the training-half episodes are split in two halves at random; PCA on one ("fit"), k components for 95%
               of its variance; the share of each step's variance (about the fit mean) outside those k components,
               averaged over the held-out training-half steps and over the test-half steps. Reported: both, and the
               ratio test / held-out (1: the test half lies on the training half's subspace). Per phase (study,
               delay, query) and in the query per rule group (the six old rules; B1, B3, B4)
    nn         distance from a step to its nearest neighbour among the fit steps (3000 steps drawn per group and
               20000 fit steps), median, test half over held-out training half
    region     how well a linear classifier tells the halves apart (accuracy, 5 folds by episode)
    errors     test half: does an episode's mean off_pc over its query steps predict that the episode is wrong (AUC)?
    time       off_pc ratio per step bin: the study by landmarks seen (0 .. 9), the query by steps from t_query
    position   is a test-half place read as the same place of the training half? Ridge regression of the pointer's
               cell (x within its half, i.e. x mod 32, and y) from the features on training-half steps: R^2 on held-out
               training-half episodes (5 folds) and on the test half (the decoder fitted on the whole training half).
               A drop on the test half with z still on the manifold means test-half places land on the wrong
               training-half places

The repeating r (x32) is the same in both halves to 0.4%, so for it every ratio should be about 1: a check.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_m4_region/: run_meta.json, region.log, results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from hpcpfc_lab.analysis.decode import ALPHAS, cv_decode
from hpcpfc_lab.analysis.geometry import n_for_fraction, pca
from hpcpfc_lab.analysis.record import ALL_RULES, Record, load_network, record_path, untrained_z
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route_space import SPACE_RULES

FEATS = ("z", "x", "untrained")
FRACTION = 0.95


def off_subspace(F: np.ndarray, p: dict, k: int) -> np.ndarray:
    """(n,) share of each row's squared deviation from the fit mean outside the top k components."""
    D = F.astype(np.float64) - p["mean"]
    inside = D @ p["components"][:k].T
    tot = (D ** 2).sum(1)
    return 1 - (inside ** 2).sum(1) / np.maximum(tot, 1e-12)


def position_transfer(F: np.ndarray, pos: np.ndarray, ep: np.ndarray, train: np.ndarray, test: np.ndarray,
                      rng: np.random.Generator, max_rows: int = 20000) -> dict:
    """R^2 of the pointer's (x mod 32, y) from F: held-out training-half episodes, and the test half."""
    tr = np.flatnonzero(train)
    tr = np.sort(rng.choice(tr, min(max_rows, len(tr)), replace=False))
    te = np.flatnonzero(test)
    te = np.sort(rng.choice(te, min(max_rows, len(te)), replace=False))
    Y = np.stack([pos[:, 0] % 32, pos[:, 1]], axis=1).astype(np.float64)
    r2 = lambda y, p: 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    pred = np.zeros((len(tr), 2))
    for a, b in GroupKFold(n_splits=5).split(F[tr], Y[tr], ep[tr]):
        pred[b] = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(F[tr][a], Y[tr][a]).predict(F[tr][b])
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(F[tr], Y[tr])
    held, out = r2(Y[tr], pred), r2(Y[te], m.predict(F[te]))
    return {"held_x": float(held[0]), "held_y": float(held[1]), "test_x": float(out[0]), "test_y": float(out[1])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--set", default="survey")
    ap.add_argument("--tag", default="v3_an_m4_region")
    args = ap.parse_args()
    rec_run = Path(args.records).expanduser().resolve()
    labels = list(json.loads((rec_run / "analysis_config.json").read_text())["networks"])
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": str(rec_run), "set": args.set, "labels": labels, "fraction": FRACTION},
                   seed=0)
    log_file = open(run_dir / "region.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    out = {}
    try:
        for label in labels:
            rec = Record.load(record_path(rec_run / "records", label, args.set))
            net = load_network(rec.meta["run"], label)
            F = {"z": rec.st["z"].astype(np.float32), "x": rec.st["x"].astype(np.float32),
                 "untrained": untrained_z(rec, net)}
            rng = np.random.default_rng(0)
            region = rec.per_step("region")
            ep = rec.st["ep"]
            train_eps = np.flatnonzero(rec.ep["region"] == 0)
            fit_eps = rng.choice(train_eps, len(train_eps) // 2, replace=False)
            is_fit = np.isin(ep, fit_eps)
            held = (region == 0) & ~is_fit
            test = region == 1
            phase = rec.st["phase"]
            rule = np.asarray(ALL_RULES)[rec.per_step("rule")]
            q = rec.st["t"].astype(int) - rec.per_step("t_query")
            groups = {"all": np.ones(rec.N, bool), "study": phase == 0, "delay": phase == 1, "query": phase == 2,
                      "query_old": (phase == 2) & ~np.isin(rule, SPACE_RULES),
                      "query_B": (phase == 2) & np.isin(rule, SPACE_RULES)}
            res = {}
            for f in FEATS:
                p = pca(F[f][is_fit])
                k = n_for_fraction(p["all_variance"], FRACTION)
                off = off_subspace(F[f], p, k)
                r = {"k": int(k), "off_pc": {}}
                for g, m in groups.items():
                    h, t = off[m & held].mean(), off[m & test].mean()
                    r["off_pc"][g] = {"held": float(h), "test": float(t), "ratio": float(t / h)}
                # nearest neighbours among the fit steps
                fit_rows = np.flatnonzero(is_fit)
                fit_rows = rng.choice(fit_rows, min(20000, len(fit_rows)), replace=False)
                nn = NearestNeighbors(n_neighbors=1).fit(F[f][fit_rows])
                dist = {}
                for name, m in (("held", held), ("test", test)):
                    rows = rng.choice(np.flatnonzero(m), min(3000, int(m.sum())), replace=False)
                    dist[name] = float(np.median(nn.kneighbors(F[f][rows])[0][:, 0]))
                r["nn"] = {**dist, "ratio": dist["test"] / dist["held"]}
                dec = cv_decode(F[f], region.astype(np.int64), ep, "class", max_rows=20000)
                r["region_acc"] = dec["acc"]
                # errors: test half, per-episode mean off_pc over query steps
                te_eps = np.flatnonzero(rec.ep["region"] == 1)
                qm = (phase == 2) & test
                per_ep = np.bincount(ep[qm], weights=off[qm], minlength=rec.n_ep) / np.maximum(
                    np.bincount(ep[qm], minlength=rec.n_ep), 1)
                wrong = ~rec.ep["correct"][te_eps]
                r["errors"] = {"n_wrong": int(wrong.sum()), "n": int(len(te_eps)),
                               "auc": float(roc_auc_score(wrong, per_ep[te_eps])) if 0 < wrong.sum() < len(te_eps) else None}
                # time course
                n_seen = rec.st["n_seen"].astype(int)
                tc = {"study": [], "query": []}
                for b in range(10):
                    m = (phase == 0) & (n_seen == b)
                    tc["study"].append(float(off[m & test].mean() / off[m & held].mean()) if (m & held).sum() > 20 and (m & test).sum() > 20 else None)
                for b in range(0, 40, 2):
                    m = (phase == 2) & (q >= b) & (q < b + 2)
                    tc["query"].append(float(off[m & test].mean() / off[m & held].mean()) if (m & held).sum() > 20 and (m & test).sum() > 20 else None)
                r["time"] = tc
                r["position"] = position_transfer(F[f], rec.st["pos"].astype(int), ep, region == 0, test, rng)
                res[f] = r
            res["acc"] = {"train": float(rec.ep["correct"][rec.ep["region"] == 0].mean()),
                          "test": float(rec.ep["correct"][rec.ep["region"] == 1].mean())}
            out[label] = res
            log(f"{label}: accuracy train {res['acc']['train']:.3f} / test {res['acc']['test']:.3f}; " + "; ".join(
                f"{f}: off-PC ratio {res[f]['off_pc']['all']['ratio']:.2f} (study {res[f]['off_pc']['study']['ratio']:.2f}, "
                f"query {res[f]['off_pc']['query']['ratio']:.2f}), nn ratio {res[f]['nn']['ratio']:.2f}, "
                f"halves told apart {res[f]['region_acc']:.2f}, error AUC {res[f]['errors']['auc']:.2f}, position R2 x "
                f"{res[f]['position']['held_x']:.2f} -> {res[f]['position']['test_x']:.2f}, y {res[f]['position']['held_y']:.2f}"
                f" -> {res[f]['position']['test_y']:.2f}" for f in FEATS))
            (run_dir / "results.json").write_text(json.dumps(out))
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
