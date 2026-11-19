"""v3.x direction 1, v3-M4: B4's early answers ("少跳一步就答": PFC jumps onto X and answers without going to Y) seen
from PFC's state. Records of scripts/v3_an_record.py (configs/v3/analysis_m4.json, set "b4"). No training.
Figures: scripts/v3_an_plot_m4_b4.py.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_m4_b4 --records <record run dir>

Episodes (B4: t_act jump onto X, t_act + 1 jump onto Y, t_act + 2 stay and answer):
    scripted   every command and cue as the controller's labels and the answer at t_act + 2
    early      the answer at t_act + 1, after an executed jump onto X (the controller's visited count is 1 there)
    other      the rest
The decision step is t_act + 1: z there gives the command "jump" (to Y) or "stay" (answer).

Questions:
    visited    is "Y visited" already wrong in z? A decoder of the controller's visited count (0 at t_act, 1 at
               t_act + 1, 2 at t_act + 2) is trained on scripted episodes (5 folds by episode; its held-out rate is
               the baseline) and applied to the early episodes' decision step, where the true count is 1. Reported:
               the share decoded as 2 ("believes Y visited"), and the position on the axis from the count-1 mean to
               the count-2 mean of the scripted episodes (0 = like after X, 1 = like after Y). Features z, x and the
               untrained z
    cue        what PFC's cue head points at on the early episodes' decision step (the cue is not executed there):
               Y (it "knows" where to go), X, another object, a marker
    foresee    can early be told from scripted before the decision: a balanced linear classifier (5 folds by episode)
               on the state at t_query (X shown), t_query + 1 (Y shown), t_act, t_act + 1; area under the ROC curve
    geometry   early vs scripted against L, the delay and |X - Y| (Manhattan, sites)
    inputs     which block of the input at the decision step tells early from scripted (AUC per block, as foresee)
    site       the share of early episodes by X's site (8 rows x 4 columns of the region) and by Y's row
    r_swap     causal check, one step, open loop, without noise: the decision step recomputed from the recorded
               z_{t_act} and input, with the r block replaced by exit 1's r at another site of X's column. Early
               episodes with r of row MID_ROW: the share whose command becomes "jump"; scripted episodes with X in
               rows 2 .. 5 with r of the top row (7) and of the bottom row (0): the share whose command becomes "stay"
    answers    the direction early episodes answer (east, west, north, south) and the true one, X in the top / bottom row

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_m4_b4/: run_meta.json, b4.log, results.json, arrays.npz.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import torch

from hpcpfc_lab.analysis.decode import ALPHAS
from hpcpfc_lab.analysis.record import Record, load_network, record_path, untrained_z
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.paths import new_run_dir, write_run_meta

FEATS = ("z", "x", "untrained")
KINDS = ("scripted", "early", "other")
MID_ROW = 3
N_ROWS, N_COLS = 8, 4             # sites of a region (task spec v2.0: 4 columns x 8 rows per half)


def classify(rec: Record) -> dict:
    """Per episode: kind (index in KINDS), the decision step's row, t_act's row, the answer step."""
    n = rec.n_ep
    kind = np.full(n, KINDS.index("other"))
    rows = {k: np.full(n, -1) for k in ("tq", "tq1", "ta", "ta1", "ta2")}
    for e in range(n):
        s = rec.steps_of(e)
        t_act, t_q = int(rec.ep["t_act"][e]), int(rec.ep["t_query"][e])
        cmd, lab, vis = rec.st["cmd"][s], rec.st["lab_cmd"][s], rec.st["visited"][s]
        scored = np.flatnonzero(rec.st["scored"][s])
        at = int(scored[0]) if len(scored) else -1
        start = int(rec.ep["start"][e])
        for k, t in (("tq", t_q), ("tq1", t_q + 1), ("ta", t_act), ("ta1", t_act + 1), ("ta2", t_act + 2)):
            if t < rec.ep["T"][e]:
                rows[k][e] = start + t
        if at == t_act + 2 and (cmd[t_act:at + 1] == lab[t_act:at + 1]).all():
            kind[e] = KINDS.index("scripted")
        elif at == t_act + 1 and cmd[t_act] == JUMP and vis[t_act + 1] == 1 and cmd[t_act + 1] == STAY:
            kind[e] = KINDS.index("early")
    return {"kind": kind, **rows}


def visited_decoder(F: np.ndarray, rec: Record, cl: dict, folds: int = 5) -> dict:
    """Train on scripted episodes (rows t_act, t_act + 1, t_act + 2 with counts 0, 1, 2); held-out confusion at the
    decision step; applied to the early episodes' decision step. Also the position on the count-1 -> count-2 axis."""
    scr = np.flatnonzero(cl["kind"] == KINDS.index("scripted"))
    early = np.flatnonzero(cl["kind"] == KINDS.index("early"))
    X = np.concatenate([F[cl["ta"][scr]], F[cl["ta1"][scr]], F[cl["ta2"][scr]]]).astype(np.float32)
    y = np.repeat([0, 1, 2], len(scr))
    g = np.tile(scr, 3)
    held = np.full(len(y), -1)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, g):
        m = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=ALPHAS)).fit(X[tr], y[tr])
        held[te] = m.predict(X[te])
    m = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=ALPHAS)).fit(X, y)
    pe = m.predict(F[cl["ta1"][early]].astype(np.float32)) if len(early) else np.array([])
    at1 = y == 1
    # the axis from the count-1 to the count-2 mean (scripted), in standardized units
    mu1, mu2 = X[y == 1].mean(0), X[y == 2].mean(0)
    sd = X.std(0) + 1e-6
    axis = (mu2 - mu1) / sd
    proj = lambda A: ((A - mu1) / sd) @ axis / (axis @ axis)
    return {"held_acc": float((held == y).mean()), "scripted_decision_as2": float((held[at1] == 2).mean()),
            "scripted_decision_as1": float((held[at1] == 1).mean()),
            "early_as2": float((pe == 2).mean()) if len(pe) else None,
            "early_as1": float((pe == 1).mean()) if len(pe) else None,
            "n_scripted": int(len(scr)), "n_early": int(len(early)),
            "proj_scripted_1": proj(X[y == 1]), "proj_scripted_2": proj(X[y == 2]),
            "proj_early": proj(F[cl["ta1"][early]].astype(np.float32)) if len(early) else np.array([])}


def foresee(F: np.ndarray, rec: Record, cl: dict, key: str, folds: int = 5) -> float | None:
    """AUC of telling early from scripted episodes from the state at row cl[key] (balanced, 5 folds by episode)."""
    sel = np.flatnonzero(np.isin(cl["kind"], [0, 1]) & (cl[key] >= 0))
    y = (cl["kind"][sel] == KINDS.index("early")).astype(int)
    if y.sum() < 10:
        return None
    X = F[cl[key][sel]].astype(np.float32)
    score = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, sel):
        m = make_pipeline(StandardScaler(), RidgeClassifier(alpha=100.0, class_weight="balanced")).fit(X[tr], y[tr])
        score[te] = m.decision_function(X[te])
    return float(roc_auc_score(y, score))


def block_auc(rec: Record, cl: dict, folds: int = 5) -> dict:
    """AUC of early vs scripted from each block of the input at the decision step (None: the block is constant)."""
    sel = np.flatnonzero(np.isin(cl["kind"], [0, 1]))
    y = (cl["kind"][sel] == 1).astype(int)
    if y.sum() < 10:
        return {}
    x = rec.st["x"].astype(np.float32)
    out = {}
    for name, (lo, hi) in rec.meta["x_blocks"].items():
        X = x[cl["ta1"][sel], lo:hi]
        if X.std() < 1e-6:
            out[name] = None
            continue
        sc = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=folds).split(X, y, sel):
            m = make_pipeline(StandardScaler(), RidgeClassifier(alpha=100.0, class_weight="balanced")).fit(X[tr], y[tr])
            sc[te] = m.decision_function(X[te])
        out[name] = float(roc_auc_score(y, sc))
    return out


def r_swap(rec: Record, net, cl: dict, eps: np.ndarray, row: int) -> np.ndarray:
    """The command at the decision step of episodes eps, recomputed without noise from the recorded z_{t_act} and
    input with the r block replaced by exit 1's r at (X's column, row): (n,) command indices; and without the swap."""
    lo, hi = rec.meta["x_blocks"]["r"]
    xs = rec.ep["route"][eps, rec.ep["x_slot"][eps]]
    cells = net.route.cells(np.stack([xs[:, 0], np.full(len(eps), row)], axis=1))
    with torch.no_grad():
        r = net.model.exit1(net.model.ca3.address(net.model.mec.encode(cells)))
        z_prev = torch.as_tensor(rec.st["z"][cl["ta"][eps]].astype(np.float64))
        x = torch.as_tensor(rec.st["x"][cl["ta1"][eps]].astype(np.float64))
        x2 = x.clone()
        x2[:, lo:hi] = r
        before = net.pfc.W_cmd(net.pfc.gru(x, z_prev)).argmax(-1).numpy()
        after = net.pfc.W_cmd(net.pfc.gru(x2, z_prev)).argmax(-1).numpy()
    return before, after


def site_table(rec: Record, cl: dict) -> tuple[np.ndarray, list]:
    """(N_ROWS, N_COLS) share of early episodes by X's site (column within the region); share by Y's row."""
    e = np.arange(rec.n_ep)
    xs = rec.ep["route"][e, rec.ep["x_slot"]].astype(int)
    ys = rec.ep["route"][e, rec.ep["y_slot"]].astype(int)
    col0 = xs[:, 0].min()
    early = cl["kind"] == 1
    M = np.full((N_ROWS, N_COLS), np.nan)
    for c in range(N_COLS):
        for r in range(N_ROWS):
            m = (xs[:, 0] - col0 == c) & (xs[:, 1] == r)
            if m.any():
                M[r, c] = early[m].mean()
    y_rows = [float(early[ys[:, 1] == r].mean()) if (ys[:, 1] == r).any() else None for r in range(N_ROWS)]
    return M, y_rows


def early_answers(rec: Record, cl: dict) -> dict:
    """Counts of the directions answered and the true ones (east, west, north, south), X in the top / bottom row."""
    early = np.flatnonzero(cl["kind"] == 1)
    off = rec.meta["n_items"] + 3 + 2                # tasks.route_space.answer_offsets: the DIRECTIONS block
    given = rec.st["pred"][cl["ta1"][early]].astype(int) - off
    d = rec.ep["disp"].astype(int)[early]
    along = np.abs(d[:, 0]) > np.abs(d[:, 1])
    truth = np.where(along, np.where(d[:, 0] > 0, 0, 1), np.where(d[:, 1] > 0, 2, 3))
    row = rec.ep["route"][early, rec.ep["x_slot"][early], 1]
    out = {}
    for name, m in (("top", row == N_ROWS - 1), ("bottom", row == 0), ("inside", (row > 0) & (row < N_ROWS - 1))):
        ok = m & (given >= 0) & (given < 4)
        out[name] = {"n": int(m.sum()), "given": np.bincount(given[ok], minlength=4).tolist(),
                     "truth": np.bincount(truth[m], minlength=4).tolist()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--tag", default="v3_an_m4_b4")
    args = ap.parse_args()
    rec_run = Path(args.records).expanduser().resolve()
    labels = list(json.loads((rec_run / "analysis_config.json").read_text())["networks"])
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": str(rec_run), "labels": labels}, seed=0)
    log_file = open(run_dir / "b4.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    out, arrays = {}, {}
    try:
        for label in labels:
            rec = Record.load(record_path(rec_run / "records", label, "b4"))
            net = load_network(rec.meta["run"], label)
            F = {"z": rec.st["z"], "x": rec.st["x"], "untrained": untrained_z(rec, net)}
            cl = classify(rec)
            counts = {k: int((cl["kind"] == i).sum()) for i, k in enumerate(KINDS)}
            acc = {k: float(rec.ep["correct"][cl["kind"] == i].mean()) if counts[k] else None
                   for i, k in enumerate(KINDS)}
            res = {"counts": counts, "acc": acc, "n": rec.n_ep}
            early = np.flatnonzero(cl["kind"] == 1)
            # the cue at the decision step of early episodes
            cue = rec.st["cue_slot"][cl["ta1"][early]]
            ys, xs = rec.ep["y_slot"][early], rec.ep["x_slot"][early]
            res["early_cue"] = {"Y": float((cue == ys).mean()) if len(early) else None,
                                "X": float((cue == xs).mean()) if len(early) else None,
                                "other": float(((cue != ys) & (cue != xs)).mean()) if len(early) else None}
            scr = np.flatnonzero(cl["kind"] == 0)
            res["scripted_cue_at_decision_is_Y"] = float((rec.st["cue_slot"][cl["ta1"][scr]] == rec.ep["y_slot"][scr]).mean())
            res["visited"], res["foresee"] = {}, {}
            for f in FEATS:
                v = visited_decoder(F[f], rec, cl)
                for k in ("proj_scripted_1", "proj_scripted_2", "proj_early"):
                    arrays[f"{label}__{f}__{k}"] = v.pop(k)
                res["visited"][f] = v
                res["foresee"][f] = {k: foresee(F[f], rec, cl, k) for k in ("tq", "tq1", "ta", "ta1")}
            apart = np.abs(rec.ep["disp"].astype(int)).sum(1)
            geo = {}
            for name, val in (("L", rec.ep["L"]), ("delay_index", rec.ep["delay_index"]), ("apart", apart),
                              ("shortcut", rec.ep["shortcut"].astype(int))):
                geo[name] = {int(u): {"n": int((val == u).sum()),
                                      "early_share": float((cl["kind"][val == u] == 1).mean())}
                             for u in np.unique(val)}
            res["geometry"] = geo
            res["input_blocks_auc"] = block_auc(rec, cl)
            M, y_rows = site_table(rec, cl)
            arrays[f"{label}__early_by_x_site"] = M
            res["early_by_y_row"] = y_rows
            res["early_answers"] = early_answers(rec, cl)
            sw = {}
            if len(early):
                b, a = r_swap(rec, net, cl, early, MID_ROW)
                sw["early_stay_before"] = float((b == STAY).mean())
                sw[f"early_jump_with_row{MID_ROW}"] = float((a == JUMP).mean())
            xs_row = rec.ep["route"][scr, rec.ep["x_slot"][scr], 1]
            mid = scr[(xs_row >= 2) & (xs_row <= 5)]
            for row in (N_ROWS - 1, 0):
                b, a = r_swap(rec, net, cl, mid, row)
                sw["mid_jump_before"] = float((b == JUMP).mean())
                sw[f"mid_stay_with_row{row}"] = float((a == STAY).mean())
            res["r_swap"] = sw
            arrays[f"{label}__kind"] = cl["kind"]
            out[label] = res
            v = res["visited"]
            log(f"{label}: {counts} (accuracy {acc}); held-out visited decoder z {v['z']['held_acc']:.3f}; "
                f"decision step decoded as 'Y visited': scripted {v['z']['scripted_decision_as2']:.3f}, early "
                f"{v['z']['early_as2']} (x {v['x']['early_as2']}, untrained {v['untrained']['early_as2']}); "
                f"early cue {res['early_cue']}; foresee AUC z {res['foresee']['z']}, x {res['foresee']['x']}; "
                f"input blocks {res['input_blocks_auc']}; r swap {res['r_swap']}")
            (run_dir / "results.json").write_text(json.dumps(out))
            np.savez(run_dir / "arrays.npz", **arrays)
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
