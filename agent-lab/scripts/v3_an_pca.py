"""v3.x direction 1, step 2: PCA, effective dimension and similarity between networks, on the records of
scripts/v3_an_record.py (set "survey"). No training. Figures: scripts/v3_an_plot_pca.py.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_pca --records <record run dir>

For every network, three feature sets over the same steps (the controls of the plan):
    z           the trained PFC's state
    untrained   the same GRU with its initial weights, driven by the same recorded inputs (record.untrained_z)
    x           PFC's input at the step
Per feature set: participation ratio, components for 90% of the variance and the spectrum, over all steps, per
phase and, in the query, per rule (main: from t_act on). For z also the number of principal components whose variance
is more than twice that of PFC's own noise along them (noise_part: two replays with different noise draws), and for
z and the untrained z the participation ratio of the noise-free covariance (cov(z) - cov(noise)). PCA of z (top 10
components) and example trajectories
(one episode per rule, L = 4, D = 20, training region) projected on z's first three components; the study's
condition means (L, landmark seen, steps since it was seen) on their own first three components.
Between networks: linear CKA and Procrustes similarity (top 10 components) on matched steps (geometry.match_steps),
at most max_rows rows drawn once per pair: every pair on the study and delay; pairs of the same kind on all their
matched steps; each network against its untrained control.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_pca/: run_meta.json, pca.log, results.json, trajectories.npz.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.analysis import events
from hpcpfc_lab.analysis.geometry import (bin_means, dimension_summary, linear_cka, match_steps, n_for_fraction,
                                          participation_ratio, pca, procrustes_similarity, project)
from hpcpfc_lab.analysis.record import Record, load_network, record_path, replay_gru, untrained_z
from hpcpfc_lab.model.mec import JUMP
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route import PHASES, RULES

EXAMPLE = {"L": 4, "delay_index": 2, "region": 0}
NOISE_SEEDS = (101, 102)


def feature_sets(rec: Record, net) -> dict:
    return {"z": rec.st["z"].astype(np.float32), "untrained": untrained_z(rec, net), "x": rec.st["x"].astype(np.float32)}


def noise_part(rec: Record, pfc) -> np.ndarray:
    """(N, n_z): the part of a GRU's state that is its own noise, estimated as (z_a - z_b) / sqrt(2) for two runs of
    the GRU `pfc` on the recorded inputs with different noise draws (for the trained network exact in the study and
    the delay, where the inputs do not depend on PFC; an approximation in the main network's query)."""
    sigma = float(rec.meta["noise_sigma"])
    a = replay_gru(pfc, rec, sigma, NOISE_SEEDS[0])
    b = replay_gru(pfc, rec, sigma, NOISE_SEEDS[1])
    return (a - b) / np.sqrt(2.0)


def signal_spectrum(F: np.ndarray, Fn: np.ndarray) -> np.ndarray:
    """Eigenvalues (descending, clipped at 0) of cov(F) - cov(Fn): the covariance of the state without its noise."""
    C = np.cov(F.astype(np.float64), rowvar=False) - np.cov(Fn.astype(np.float64), rowvar=False)
    return np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)


def signal_dims(Fz: np.ndarray, Fn: np.ndarray, ratio: float = 2.0) -> dict:
    """Principal components of z whose variance exceeds `ratio` times the noise variance along the same direction,
    and the noise's share of z's total variance."""
    p = pca(Fz)
    nv = ((Fn - Fn.mean(0)) @ p["components"].T).var(axis=0, ddof=1)
    return {"n_signal": int((p["all_variance"] > ratio * nv).sum()), "noise_share": float(nv.sum() / p["total"]),
            "noise_var_on_pcs": nv[:60].tolist()}


def dims_of(rec: Record, feats: dict, noise: dict) -> dict:
    """Dimension summaries per feature set: all steps, per phase, per rule in the query (from t_act on). For the two
    GRU states (noise[name] given) also the participation ratio of the noise-free covariance (signal_pr, signal_n90)
    and, for z, the spectrum against the noise along z's PCs (signal_dims)."""
    phase = rec.st["phase"]
    rule = rec.per_step("rule")
    acting = events.query_step(rec) >= 0
    masks = {"all": np.ones(rec.N, dtype=bool)}
    masks.update({p: phase == i for i, p in enumerate(PHASES)})
    masks.update({f"query_{r}": acting & (rule == i) for i, r in enumerate(RULES)})
    out = {}
    for name, F in feats.items():
        out[name] = {}
        for m_name, m in masks.items():
            if m.sum() > 2 * F.shape[1] and F[m].var(axis=0).sum() > 1e-8:
                d = dimension_summary(F[m])
                d["var_frac"] = d["var_frac"][:60]
                if name in noise:
                    sv = signal_spectrum(F[m], noise[name][m])
                    d.update(signal_pr=participation_ratio(sv), signal_n90=n_for_fraction(sv, 0.9),
                             noise_total=float(noise[name][m].var(axis=0, ddof=1).sum()))
                if name == "z":
                    d.update(signal_dims(F[m], noise[name][m]))
                out[name][m_name] = d
    return out


def trajectories(rec: Record, p: dict) -> dict:
    """One example episode per rule projected on z's top 3 PCs, with phase and event marks; study condition means."""
    out = {}
    for i, r in enumerate(RULES):
        m = (rec.ep["rule"] == i) & (rec.ep["L"] == EXAMPLE["L"]) & (rec.ep["delay_index"] == EXAMPLE["delay_index"]) \
            & (rec.ep["region"] == EXAMPLE["region"])
        cand = np.flatnonzero(m & rec.ep["correct"]) if (m & rec.ep["correct"]).any() else np.flatnonzero(m)
        if len(cand) == 0:
            continue
        e = int(cand[0])
        s = rec.steps_of(e)
        out[f"{r}_proj"] = project(rec.st["z"][s], p, 3)
        out[f"{r}_phase"] = rec.st["phase"][s]
        out[f"{r}_percept"] = events.study_percept(rec)[s]
        q = events.query_step(rec)[s]
        out[f"{r}_jump"] = (rec.st["cmd"][s] == JUMP) & (q >= 0)
        out[f"{r}_scored"] = rec.st["scored"][s]
        out[f"{r}_info"] = np.array([e, rec.ep["t_query"][e], rec.ep["t_act"][e], int(rec.ep["correct"][e])])
    study = rec.st["phase"] == 0
    keys = np.stack([rec.per_step("L"), rec.st["n_seen"], events.study_hop(rec)], axis=1)[study]
    uk, means = bin_means(rec.st["z"][study].astype(np.float32), keys, min_count=5)
    out["study_keys"], out["study_means_proj"] = uk, project(means, pca(means, 3), 3)     # their own PCs
    return out


def similarity(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, max_rows: int) -> dict:
    n = len(a)
    if n > max_rows:
        pick = np.sort(rng.choice(n, max_rows, replace=False))
        a, b = a[pick], b[pick]
    return {"rows": int(min(n, max_rows)), "cka": linear_cka(a, b), "procrustes10": procrustes_similarity(a, b, 10)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True, help="run directory of scripts/v3_an_record.py")
    ap.add_argument("--set", default="survey")
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_an_pca")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rec_run = Path(args.records).expanduser().resolve()
    acfg = json.loads((rec_run / "analysis_config.json").read_text())
    labels = list(acfg["networks"])
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": str(rec_run), "set": args.set, "max_rows": args.max_rows, "example": EXAMPLE},
                   seed=0)
    log_file = open(run_dir / "pca.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    results = {"records": str(rec_run), "set": args.set, "labels": labels, "dims": {}, "pairs": {}}
    traj = {}
    recs, feats = {}, {}
    try:
        log(f"run directory: {run_dir}")
        for label in labels:
            t0 = time.perf_counter()
            rec = Record.load(record_path(rec_run / "records", label, args.set))
            net = load_network(rec.meta["run"], label)
            F = feature_sets(rec, net)
            noise = {"z": noise_part(rec, net.pfc), "untrained": noise_part(rec, net.untrained_pfc())}
            results["dims"][label] = dims_of(rec, F, noise)
            p = pca(F["z"], 10)
            results.setdefault("pca", {})[label] = {"variance": p["variance"].tolist(), "total": p["total"]}
            for k, v in trajectories(rec, p).items():
                traj[f"{label}__{k}"] = v
            recs[label], feats[label] = rec, F
            d = results["dims"][label]
            log(f"{label}: PR z {d['z']['all']['pr']:.1f} (untrained {d['untrained']['all']['pr']:.1f}, x "
                f"{d['x']['all']['pr']:.1f}); noise-free PR z {d['z']['all']['signal_pr']:.1f} (untrained "
                f"{d['untrained']['all']['signal_pr']:.1f}); n90 z {d['z']['all']['n90']}; PCs above 2x the noise "
                f"{d['z']['all']['n_signal']} (noise share {d['z']['all']['noise_share']:.3f}); per phase z PR " +
                ", ".join(f"{ph} {d['z'][ph]['pr']:.1f} ({d['z'][ph]['signal_pr']:.1f} noise-free)"
                          for ph in PHASES if ph in d["z"]) +
                f"; total var z {d['z']['all']['total_var']:.2f} ({time.perf_counter() - t0:.0f} s)")
            sim = similarity(F["z"], F["untrained"], np.random.default_rng(0), args.max_rows)
            results["pairs"][f"{label}|{label}:untrained|all"] = sim
            log(f"  vs its untrained control (same inputs): CKA {sim['cka']:.3f}, Procrustes {sim['procrustes10']:.3f}")
        log("pairs (CKA, Procrustes-10):")
        for a, b in itertools.combinations(labels, 2):
            ra, rb = recs[a], recs[b]
            scopes = [("study_delay", False)]
            if ra.meta["kind"] == rb.meta["kind"]:
                scopes.append(("all", True))
            for scope, query in scopes:
                ia, ib = match_steps(ra, rb, query=query)
                rng = np.random.default_rng(zlib.crc32(f"{a}|{b}|{scope}".encode()))
                sim = similarity(feats[a]["z"][ia], feats[b]["z"][ib], rng, args.max_rows)
                simu = similarity(feats[a]["untrained"][ia], feats[b]["untrained"][ib],
                                  np.random.default_rng(1), args.max_rows)
                sim["untrained_cka"], sim["untrained_procrustes10"] = simu["cka"], simu["procrustes10"]
                sim["matched_frac"] = float(len(ia) / min(ra.N, rb.N))
                results["pairs"][f"{a}|{b}|{scope}"] = sim
                log(f"  {a} vs {b} [{scope}]: {sim['cka']:.3f}, {sim['procrustes10']:.3f} (untrained pair "
                    f"{simu['cka']:.3f}, {simu['procrustes10']:.3f}; matched {sim['matched_frac']:.2f} of the steps)")
        (run_dir / "results.json").write_text(json.dumps(results))
        np.savez(run_dir / "trajectories.npz", **traj)
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
