"""v3.x direction 1, step 4: activity slots (hpcpfc_lab.analysis.slots) on the records of scripts/v3_an_record.py,
set "replay" (A1 and A5, L 2 - 8, training region). No training. Figures: scripts/v3_an_plot_slots.py.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_slots --records <record run dir>

Content of route slot j (an object, 1 .. L) decoded from three feature sets (z, x of the same step, the untrained z
under the same inputs), identified among the episode's own L objects (chance 1 / L), episodes split in 5 folds:

    study_lag      study steps in the middle between two landmarks (4 steps after the last one was read): slot j at
                   lag m = (landmarks seen - 1) - j >= 0 behind the landmark just passed. The blank signal is 0.98
                   there, but x_rec still carries about 2% of the landmark just passed (the query by position is soft),
                   and x has no noise, so x decodes lag 0 perfectly: lag 0 is in the input, lags >= 1 are not
    query_start    the first step PFC drives (t_act): every object slot j, per L
    replay         the scored answer steps of A1 / A5: slot j relative to the answer due now, lag in the order of the
                   replay (+1 = the next answer, -1 = the one just given), and per (answer index, slot) for L = 4, 6
    frames         generalization across time (z only): absolute (route slot j fixed) vs relative (lag m fixed)
                   coordinates. Study: L = 8, bins = the landmark just passed (2 .. 8), only objects at lag >= 1 (lag
                   0 is in the input; absolute j = 1 .. 7, relative m = 1 .. 3). Replay: A1 and A5, L = 6, bins = the
                   answer index (1 .. 6), absolute j = 1 .. 6, relative m = -2 .. 2 in replay order (for the main
                   network lag 0 is in the input: its replay frames say nothing)
    encoding       z at t_act = sum_j A_j R_p e_j + b per L (z only), cross-validated by episode: each slot's share
                   of z's held-out variance, the held-out R^2, and the overlap of the slots' top-8 subspaces (model
                   fitted on all episodes; only meaningful for slots with a share clearly above 0)

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_slots/: run_meta.json, slots.log, results.json, matrices.npz.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.analysis import events
from hpcpfc_lab.analysis.record import Record, load_network, record_path, untrained_z
from hpcpfc_lab.analysis.slots import (content_cross_time, content_cv, episode_folds, slot_encoding_cv,
                                       subspace_overlap)
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.analysis.record import ALL_RULES as RULES

FEATS = ("z", "x", "untrained")
STUDY_HOP = 4
LAGS_STUDY = list(range(8))
LAGS_REPLAY = list(range(-4, 5))
FRAME_REPLAY_L = 6
FRAME_STUDY_L = 8
ENC_K = 8


def order_pos(slot, L, a5):
    """Position of a route slot in the replay order (A1: the slot itself; A5: L + 1 - slot)."""
    return np.where(a5, L + 1 - slot, slot)


def slot_of_pos(pos, L, a5):
    return np.where(a5, L + 1 - pos, pos)


class Rows:
    """Collects (row, episode, slot, L) tuples for one coordinate."""

    def __init__(self):
        self.r, self.e, self.s, self.L = [], [], [], []

    def add(self, rows, eps, slots, Ls):
        self.r.append(np.asarray(rows))
        self.e.append(np.asarray(eps))
        self.s.append(np.asarray(slots))
        self.L.append(np.asarray(Ls))

    def get(self):
        if not self.r:
            return None
        return tuple(np.concatenate(a).astype(np.int64) for a in (self.r, self.e, self.s, self.L))


def study_rows(rec: Record) -> dict:
    """lag -> Rows on study steps STUDY_HOP after a landmark was read (module docstring)."""
    hop = events.study_hop(rec)
    st = (rec.st["phase"] == 0) & (hop == STUDY_HOP)
    rows = np.flatnonzero(st)
    eps = rec.st["ep"][rows]
    L = rec.ep["L"][eps].astype(np.int64)
    cur = rec.st["n_seen"][rows].astype(np.int64) - 1           # slot of the landmark just passed
    out = {}
    for m in LAGS_STUDY:
        j = cur - m
        ok = (j >= 1) & (j <= L)
        b = out.setdefault(m, Rows())
        b.add(rows[ok], eps[ok], j[ok], L[ok])
    return out


def replay_rows(rec: Record):
    """Scored answer steps of the replay rules: (rows, eps, L, a5, answer index, slot due)."""
    rows = np.flatnonzero(rec.st["scored"])
    eps = rec.st["ep"][rows]
    rule = np.asarray(RULES)[rec.ep["rule"][eps]]
    keep = np.isin(rule, ("A1", "A5"))
    rows, eps, rule = rows[keep], eps[keep], rule[keep]
    L = rec.ep["L"][eps].astype(np.int64)
    a5 = rule == "A5"
    idx = events.answers_before(rec)[rows]
    keep = idx <= L + 1
    rows, eps, L, a5, idx = rows[keep], eps[keep], L[keep], a5[keep], idx[keep]
    return rows, eps, L, a5, idx


def run_network(label: str, rec: Record, F: dict, fold: np.ndarray, Rp: np.ndarray, log) -> tuple[dict, dict]:
    res, mats = {}, {}
    E = rec.ep["E_route"]
    # study: recency by lag
    sr = study_rows(rec)
    res["study_lag"] = {}
    for m, b in sr.items():
        got = b.get()
        if got is None or len(got[0]) < 50:
            continue
        r, e, s, L = got
        res["study_lag"][m] = {f: content_cv(F[f], E, r, e, s, L, fold) for f in FEATS}
    log(f"  study (hop {STUDY_HOP}) by lag, acc z / x / untrained (chance): " + "; ".join(
        f"{m}: " + "/".join(f"{v[f]['acc']:.2f}" for f in FEATS) + f" ({v['z']['chance']:.2f})"
        for m, v in res["study_lag"].items()))
    # query start: every slot, per L
    t_act = rec.ep["t_act"].astype(np.int64)
    start_rows = rec.ep["start"] + t_act
    res["query_start"] = {}
    for Lv in np.unique(rec.ep["L"]):
        eps_L = np.flatnonzero(rec.ep["L"] == Lv)
        for j in range(1, int(Lv) + 1):
            r = start_rows[eps_L]
            out = {f: content_cv(F[f], E, r, eps_L, np.full(len(r), j), np.full(len(r), int(Lv)), fold)
                   for f in FEATS}
            res["query_start"][f"L{int(Lv)}_j{j}"] = out
    log("  query start, z acc per slot: " + "; ".join(
        f"L{int(Lv)}: " + " ".join(f"{res['query_start'][f'L{int(Lv)}_j{j}']['z']['acc']:.2f}"
                                   for j in range(1, int(Lv) + 1)) for Lv in np.unique(rec.ep["L"])))
    # replay: by lag in the replay order
    rows, eps, L, a5, idx = replay_rows(rec)
    res["replay_lag"] = {}
    for m in LAGS_REPLAY:
        pos = idx + m
        j = slot_of_pos(pos, L, a5)
        ok = (j >= 1) & (j <= L) & (pos >= 0) & (pos <= L + 1)
        if ok.sum() < 50:
            continue
        res["replay_lag"][m] = {f: content_cv(F[f], E, rows[ok], eps[ok], j[ok], L[ok], fold) for f in FEATS}
    log("  replay by lag (+1 = next answer), acc z / x / untrained: " + "; ".join(
        f"{m}: " + "/".join(f"{v[f]['acc']:.2f}" for f in FEATS) for m, v in res["replay_lag"].items()))
    # replay: answer index x slot, z, A1 and A5 together in replay order, L = 4 and 6
    for Lv in (4, 6):
        M = np.full((Lv + 2, Lv), np.nan)
        for i in range(Lv + 2):
            for p in range(1, Lv + 1):
                ok = (L == Lv) & (idx == i)
                if ok.sum() < 30:
                    continue
                j = slot_of_pos(np.full(ok.sum(), p), L[ok], a5[ok])
                M[i, p - 1] = content_cv(F["z"], E, rows[ok], eps[ok], j, L[ok], fold)["acc"]
        mats[f"replay_index_by_pos_L{Lv}"] = M
    # frames: replay (A1 and A5 in replay order, L = FRAME_REPLAY_L, answer index 1 .. L)
    sel = L == FRAME_REPLAY_L
    bins_i = list(range(1, FRAME_REPLAY_L + 1))
    for frame in ("absolute", "relative"):
        coords = range(1, FRAME_REPLAY_L + 1) if frame == "absolute" else range(-2, 3)
        acc = []
        for u in coords:
            bins = []
            for i in bins_i:
                ok = sel & (idx == i)
                # absolute: route slot u (as studied); relative: lag u from the answer due, in replay order
                j = np.full(ok.sum(), u) if frame == "absolute" else slot_of_pos(idx[ok] + u, L[ok], a5[ok])
                good = (j >= 1) & (j <= L[ok])
                bins.append((rows[ok][good], eps[ok][good], j[good], L[ok][good]))
            acc.append(content_cross_time(F["z"], E, bins, fold))
        mats[f"frame_replay_{frame}"] = np.stack(acc)
    # frames: study (L = FRAME_STUDY_L, hop STUDY_HOP, bins = landmarks seen 2 .. L + 1)
    hop = events.study_hop(rec)
    st = np.flatnonzero((rec.st["phase"] == 0) & (hop == STUDY_HOP) & (rec.per_step("L") == FRAME_STUDY_L))
    st_eps = rec.st["ep"][st]
    cur = rec.st["n_seen"][st].astype(np.int64) - 1
    bins_s = list(range(2, FRAME_STUDY_L + 1))      # the landmark just passed; lag 0 (in the input) is left out
    for frame in ("absolute", "relative"):
        coords = range(1, FRAME_STUDY_L) if frame == "absolute" else range(1, 4)
        acc = []
        for u in coords:
            bins = []
            for c in bins_s:
                ok = cur == c
                j = np.full(ok.sum(), u) if frame == "absolute" else cur[ok] - u
                good = (j >= 1) & (j <= c - 1)
                bins.append((st[ok][good], st_eps[ok][good], j[good], np.full(good.sum(), FRAME_STUDY_L)))
            acc.append(content_cross_time(F["z"], E, bins, fold))
        mats[f"frame_study_{frame}"] = np.stack(acc)
    # encoding model at t_act
    res["encoding"] = {}
    for Lv in (4, 6, 8):
        eps_L = np.flatnonzero(rec.ep["L"] == Lv)
        Z = F["z"][start_rows[eps_L]].astype(np.float64)
        U = np.einsum("ejn,dn->ejd", E[eps_L, 1:Lv + 1].astype(np.float64), Rp)
        enc = slot_encoding_cv(Z, U, fold[eps_L])
        ov = subspace_overlap(enc["A"], ENC_K)
        res["encoding"][f"L{Lv}"] = {"share": enc["share"].tolist(), "r2": enc["r2"], "alpha": enc["alpha"],
                                     "random_overlap": ENC_K / Z.shape[1]}
        mats[f"encoding_overlap_L{Lv}"] = ov
    log("  encoding at t_act, slot shares of z's variance: " + "; ".join(
        f"{k}: " + " ".join(f"{s:.3f}" for s in v["share"]) + f" (held-out R2 {v['r2']:.2f})"
        for k, v in res["encoding"].items()))
    return res, mats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--set", default="replay")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_an_slots")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rec_run = Path(args.records).expanduser().resolve()
    labels = args.only or list(json.loads((rec_run / "analysis_config.json").read_text())["networks"])
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": str(rec_run), "set": args.set, "labels": labels, "study_hop": STUDY_HOP,
                             "frame_replay_L": FRAME_REPLAY_L, "frame_study_L": FRAME_STUDY_L, "enc_k": ENC_K},
                   seed=0)
    log_file = open(run_dir / "slots.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    results, mats = {"records": str(rec_run), "set": args.set, "labels": labels, "networks": {}}, {}
    try:
        log(f"run directory: {run_dir}")
        for label in labels:
            t0 = time.perf_counter()
            rec = Record.load(record_path(rec_run / "records", label, args.set))
            net = load_network(rec.meta["run"], label)
            F = {"z": rec.st["z"].astype(np.float32), "x": rec.st["x"].astype(np.float32),
                 "untrained": untrained_z(rec, net)}
            fold = episode_folds(rec.n_ep, 5, seed=0)
            Rp = net.pfc.R_p.weight.detach().numpy()
            log(f"{label}: {rec.n_ep} episodes")
            res, m = run_network(label, rec, F, fold, Rp, log)
            results["networks"][label] = res
            for k, v in m.items():
                mats[f"{label}__{k}"] = v
            log(f"  ({time.perf_counter() - t0:.0f} s)")
            (run_dir / "results.json").write_text(json.dumps(results))
            np.savez(run_dir / "matrices.npz", **mats)
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
