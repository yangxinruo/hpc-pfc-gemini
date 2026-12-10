"""A3 error analysis of one checkpoint from scripts.v35_a3_trace runs (no rollouts, no training, no figures).

Inputs: the trace run directories of one checkpoint (--pack, --natural, --baltrain, --baltest; any subset).
Prints and writes (new run directory, summary.json + decisions.json):

  errors     A3 errors by (source, suite, L, k), delay, queried environment (own = 0: studied first, 1: second) and
             k = L, with the kind of the scored stop (hpcpfc_lab.analysis.a3_stops.stop) and the pack's question IDs.
  stops      P(STAY) on the step after each jump, by landmark offset d = index - k, k and k = L (decisions()).
  extra      extra jumps (double, home, back, skip, foreign) before the stop, by error kind; whether the stop came
             after k jumps when the jumps and the landmarks disagree.
  timing     stop rate at d = 0 and d = -1 when the arrival came earlier / later than the median for that index.
  readout    ridge maps from PFC's z to the landmark index reached, the jumps made and the step, fitted on the
             training-distribution trace (--natural), tested on the others; the decoded index at the d = 0 decision
             of stopped and not-stopped episodes, and on steps where landmarks and jumps disagree.
  labels     (dual episodes of --natural) the controller's labels on the steps around its stop, used or masked under
             the run's training masks, and the labels after PFC walks past the k-th landmark.
  k_train    the training distribution of k (config lengths and train.a3_k_sampling) and the --natural draw.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hpcpfc_lab
from hpcpfc_lab.analysis import a3_stops as a3
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route_oracle import ON

ALPHAS = (1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)


def load(path: Path | None) -> list[dict]:
    if path is None:
        return []
    return pickle.loads((path / "episodes.pkl").read_bytes())


def frac(n, d):
    return dict(n=int(n), of=int(d), p=None if d == 0 else round(float(n) / d, 4))


def kind_label(st: dict) -> str:
    if st["kind"] in ("correct", "no_stop") or st["offset"] is None:
        return st["kind"]
    return f"{st['kind']}{st['offset']:+d}"


# ---- errors ---------------------------------------------------------------------------------------------------------

def error_tables(eps: list[dict], source: str) -> dict:
    rows = []
    for ep in eps:
        st = a3.stop(ep)
        rows.append(dict(id=ep.get("id"), suite=ep["suite"], L=ep["L"], k=ep["k"], delay=ep.get("delay", ep["D"]),
                         own=ep["own"], k_eq_L=ep["k"] == ep["L"], correct=ep["correct"], kind=kind_label(st),
                         n_extra=st["n_extra"]))
    out = {}
    for name, key in (("by_suite_L", lambda r: (r["suite"], r["L"])),
                      ("by_suite_L_k", lambda r: (r["suite"], r["L"], r["k"])),
                      ("by_suite_k", lambda r: (r["suite"], r["k"])),
                      ("by_suite_kband_kL", lambda r: (r["suite"], "k<=8" if r["k"] <= 8 else "k>=9",
                                                       "k=L" if r["k_eq_L"] else "k<L")),
                      ("by_suite_delay_k8", lambda r: (r["suite"], "k<=8" if r["k"] <= 8 else "k>=9", r["delay"])),
                      ("by_suite_own_k8", lambda r: (r["suite"], "k<=8" if r["k"] <= 8 else "k>=9", r["own"]))):
        g = defaultdict(list)
        for r in rows:
            g[key(r)].append(r)
        tab = {}
        for kk in sorted(g, key=str):
            rs = g[kk]
            tab["|".join(map(str, kk))] = dict(correct=sum(r["correct"] for r in rs), n=len(rs),
                                               kinds=dict(Counter(r["kind"] for r in rs if not r["correct"])))
        out[name] = tab
    if source == "pack":
        out["errors"] = [r for r in rows if not r["correct"]]
    return out


# ---- stop decisions -------------------------------------------------------------------------------------------------

def decision_rows(eps: list[dict]) -> list[dict]:
    rows = []
    for i, ep in enumerate(eps):
        for r in a3.decisions(ep):
            rows.append(dict(r, ep=i, k=ep["k"], L=ep["L"], k_eq_L=ep["k"] == ep["L"], suite=ep["suite"],
                             own=ep["own"], delay=ep.get("delay", ep["D"])))
    return rows


def stop_tables(rows: list[dict]) -> dict:
    out = defaultdict(dict)
    g = defaultdict(list)
    for r in rows:
        g[(r["suite"], r["k"], "k=L" if r["k_eq_L"] else "k<L", r["d"])].append(r)
    for (suite, k, kl, d), rs in sorted(g.items()):
        if -3 <= d <= 1:
            out[f"{suite}|k{k}|{kl}"][str(d)] = dict(frac(sum(r["stayed"] for r in rs), len(rs)),
                                                     mean_p_stay=round(float(np.mean([r["p_stay"] for r in rs])), 4))
    return dict(out)


def stop_by_kL(rows: list[dict]) -> dict:
    """P(stay) at the k-th landmark (d = 0) and one before (d = -1), by suite, k and L (first visits only)."""
    out = {}
    g = defaultdict(list)
    for r in rows:
        if r["d"] in (-1, 0) and r["cls"] in ("advance", "skip"):
            g[(r["suite"], r["k"], r["L"], r["d"])].append(r)
    for (suite, k, L, d), rs in sorted(g.items()):
        out[f"{suite}|k{k}|L{L}|d{d}"] = dict(frac(sum(r["stayed"] for r in rs), len(rs)),
                                              mean_p_stay=round(float(np.mean([r["p_stay"] for r in rs])), 4))
    return out


def after_miss(eps: list[dict]) -> dict:
    """Where episodes that did not stop at the k-th landmark (reached it by an advance) stopped, by k and k = L."""
    out = defaultdict(Counter)
    for ep in eps:
        rows = a3.decisions(ep)
        at_k = [r for r in rows if r["d"] == 0 and r["cls"] in ("advance", "skip")]
        if not at_k or at_k[0]["stayed"]:
            continue
        st = a3.stop(ep)
        out[f"{ep['suite']}|k{ep['k']}|{'k=L' if ep['k'] == ep['L'] else 'k<L'}"][kind_label(st)] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


# ---- extra jumps ----------------------------------------------------------------------------------------------------

def extra_jumps(eps: list[dict]) -> dict:
    out = defaultdict(Counter)
    agree = Counter()
    for ep in eps:
        if ep["k"] > 8:
            continue
        st = a3.stop(ep)
        lab = kind_label(st)
        o = out[lab]
        o["episodes"] += 1
        o["with_extra"] += bool(st.get("extra_before"))
        for c in st.get("extra_before", []):
            o[c] += 1
        if st["q"] is not None and st.get("extra_before"):
            # the stop came after k jumps (jumps counted) or on the k-th landmark (landmarks counted)
            agree[(lab, "stop_after_k_jumps" if st["n_jumps"] == ep["k"] else
                   "stop_after_k+1_jumps" if st["n_jumps"] == ep["k"] + 1 else
                   "stop_after_k-1_jumps" if st["n_jumps"] == ep["k"] - 1 else "other")] += 1
    return dict(by_kind={k: dict(v) for k, v in sorted(out.items())},
                jumps_vs_landmarks={"|".join(k): v for k, v in sorted(agree.items())})


# ---- timing ---------------------------------------------------------------------------------------------------------

def timing(rows: list[dict]) -> dict:
    """Stop rate at d = 0 and d = -1 on first visits, split by arrival step vs the median step for that landmark
    index (over all first-visit decisions on it): earlier / median / later."""
    first = [r for r in rows if r["cls"] == "advance"]
    med = defaultdict(list)
    for r in first:
        med[r["idx"]].append(r["q"])
    med = {i: float(np.median(v)) for i, v in med.items()}
    out = defaultdict(lambda: defaultdict(list))
    for r in first:
        if r["d"] not in (-1, 0) or r["k"] < 5:
            continue
        dq = r["q"] - med[r["idx"]]
        when = "earlier" if dq < 0 else "later" if dq > 0 else "median"
        out[f"d{r['d']}|k{r['k']}"][when].append(r["stayed"])
    res = {}
    for key, v in sorted(out.items()):
        res[key] = {w: frac(sum(x), len(x)) for w, x in v.items()}
    res["median_step_by_index"] = {str(i): m for i, m in sorted(med.items())}
    return res


# ---- readout --------------------------------------------------------------------------------------------------------

def step_matrix(eps: list[dict], max_rows: int | None = None, seed: int = 0):
    Z, idx, nj, t, k, dec, ep_i = [], [], [], [], [], [], []
    for i, ep in enumerate(eps):
        tg = a3.step_targets(ep)
        if not len(tg["t"]):
            continue
        Z.append(ep["arr"]["z"][tg["t"]].astype(np.float32))
        idx.append(tg["idx"])
        nj.append(tg["n_jumps"])
        t.append(tg["t"])
        k.append(np.full(len(tg["t"]), ep["k"]))
        dec.append(tg["decision"])
        ep_i.append(np.full(len(tg["t"]), i))
    M = dict(Z=np.concatenate(Z), idx=np.concatenate(idx), n_jumps=np.concatenate(nj), t=np.concatenate(t),
             k=np.concatenate(k), decision=np.concatenate(dec), ep=np.concatenate(ep_i))
    if max_rows is not None and len(M["t"]) > max_rows:
        sel = np.sort(np.random.default_rng(seed).choice(len(M["t"]), max_rows, replace=False))
        M = {key: v[sel] for key, v in M.items()}
    return M


def fit(Z, y):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    m.fit(Z, y)
    return m


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def readout(train_eps: list[dict], tests: dict[str, list[dict]], max_rows: int) -> dict:
    tr = step_matrix(train_eps, max_rows)
    # training-distribution steps: fit on 80 % of the episodes, report held-out R^2 on the rest
    eps_ids = np.unique(tr["ep"])
    rng = np.random.default_rng(1)
    held = np.isin(tr["ep"], rng.choice(eps_ids, len(eps_ids) // 5, replace=False))
    out = {"n_train_rows": int((~held).sum())}
    models = {}
    for name in ("idx", "n_jumps", "t", "remaining"):
        y = (tr["k"] - tr["idx"]) if name == "remaining" else tr[name]
        m = fit(tr["Z"][~held], y[~held])
        out[f"heldout_r2_{name}"] = r2(y[held], m.predict(tr["Z"][held]))
        models[name] = fit(tr["Z"], y)
        out[f"alpha_{name}"] = float(models[name][-1].alpha_)
    for tname, eps in tests.items():
        if not eps:
            continue
        te = step_matrix(eps)
        res = {}
        pred = {name: models[name].predict(te["Z"]) for name in models}
        for name in models:
            y = (te["k"] - te["idx"]) if name == "remaining" else te[name]
            res[f"r2_{name}"] = r2(y, pred[name])
            res[f"mae_{name}"] = float(np.mean(np.abs(y - pred[name])))
        # steps where landmark index and jump count disagree (extra jumps): which does the idx map follow?
        dis = te["idx"] != te["n_jumps"]
        if dis.any():
            p = pred["idx"][dis]
            res["disagree_rows"] = int(dis.sum())
            res["disagree_closer_to_idx"] = float(np.mean(np.abs(p - te["idx"][dis]) < np.abs(p - te["n_jumps"][dis])))
            res["disagree_mean_pred_minus_idx"] = float(np.mean(p - te["idx"][dis]))
            res["disagree_mean_jumps_minus_idx"] = float(np.mean(te["n_jumps"][dis] - te["idx"][dis]))
        # decoded index / remaining at the d = 0 decision (first visit), stopped vs not, by k
        dd = defaultdict(lambda: defaultdict(list))
        for i, ep in enumerate(eps):
            for r in a3.decisions(ep):
                if r["d"] in (-1, 0) and r["cls"] == "advance":
                    row = np.flatnonzero((te["ep"] == i) & (te["t"] == r["q"]))
                    if len(row):
                        key = f"k{ep['k']}|d{r['d']}|{'stay' if r['stayed'] else 'walk'}"
                        dd[key]["idx"].append(float(pred["idx"][row[0]]))
                        dd[key]["remaining"].append(float(pred["remaining"][row[0]]))
                        dd[key]["t"].append(float(pred["t"][row[0]]))
                        dd[key]["true_t"].append(float(r["q"]))
        res["at_decision"] = {key: {name: dict(n=len(v), mean=round(float(np.mean(v)), 3),
                                               sd=round(float(np.std(v)), 3)) for name, v in d.items()}
                              for key, d in sorted(dd.items())}
        # decoded index by true index on decision steps (mean, sd), for the calibration figure
        cal = {}
        for i in np.unique(te["idx"][te["decision"]]):
            sel = te["decision"] & (te["idx"] == i)
            cal[str(int(i))] = dict(n=int(sel.sum()), mean=float(pred["idx"][sel].mean()),
                                    sd=float(pred["idx"][sel].std()))
        res["calibration_idx_at_decisions"] = cal
        out[tname] = res
    return out


def decision_matrix(eps: list[dict], d_set=(-1, 0, 1)):
    """z, p_stay and labels of first-visit decisions (advance jumps) at d in d_set."""
    Z, d, k, idx, p, ep_i = [], [], [], [], [], []
    for i, ep in enumerate(eps):
        for r in a3.decisions(ep):
            if r["cls"] == "advance" and r["d"] in d_set and 1 <= r["idx"] <= ep["L"]:
                Z.append(ep["arr"]["z"][r["q"]].astype(np.float32))
                d.append(r["d"])
                k.append(ep["k"])
                idx.append(r["idx"])
                p.append(r["p_stay"])
                ep_i.append(i)
    return dict(Z=np.array(Z), d=np.array(d), k=np.array(k), idx=np.array(idx), p=np.array(p), ep=np.array(ep_i))


def auc(y, s):
    """Area under the ROC curve (ties count half); None if one class is missing."""
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=float)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return round(float(gt / (len(pos) * len(neg))), 4)


def separability(train_eps: list[dict], test_eps: list[dict]) -> dict:
    """Can a linear map of z tell the k-th arrival (d = 0) from the one before (d = -1) and after (d = +1)?
    Per k: (a) PFC's own P(stay); (b) one logistic map for all k ("is this the k-th?", as W_cmd must be);
    (c) a logistic map fitted on episodes of that k only. Fitted on train_eps, scored (AUC) on test_eps."""
    from sklearn.linear_model import LogisticRegression
    tr, te = decision_matrix(train_eps), decision_matrix(test_eps)
    out = {"n_train": int(len(tr["d"])), "n_test": int(len(te["d"]))}
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    allk = mk().fit(tr["Z"], tr["d"] == 0)
    s_all = allk.predict_proba(te["Z"])[:, 1]
    for k in sorted(set(te["k"].tolist())):
        res = {}
        for other in (-1, 1):
            sel_te = (te["k"] == k) & np.isin(te["d"], (0, other))
            if sel_te.sum() < 4:
                continue
            y = te["d"][sel_te] == 0
            row = dict(n_d0=int(y.sum()), n_other=int((~y).sum()), auc_pfc_p_stay=auc(y, te["p"][sel_te]),
                       auc_one_map_all_k=auc(y, s_all[sel_te]))
            sel_tr = (tr["k"] == k) & np.isin(tr["d"], (0, other))
            ytr = tr["d"][sel_tr] == 0
            if ytr.sum() >= 5 and (~ytr).sum() >= 5:
                perk = mk().fit(tr["Z"][sel_tr], ytr)
                row["auc_map_this_k"] = auc(y, perk.predict_proba(te["Z"][sel_te])[:, 1])
            res[f"d0_vs_d{other:+d}"] = row
        if res:
            out[f"k{k}"] = res
    return out


def count_confusion(train_eps: list[dict], test_eps: list[dict], max_idx: int = 10) -> dict:
    """Multinomial logistic map from z at first-visit decisions to the landmark index reached (1..max_idx), fitted on
    train_eps; confusion (rows: true index, columns: decoded) on test_eps."""
    from sklearn.linear_model import LogisticRegression
    tr, te = decision_matrix(train_eps, d_set=tuple(range(-12, 13))), decision_matrix(test_eps,
                                                                                    d_set=tuple(range(-12, 13)))
    keep_tr, keep_te = tr["idx"] <= max_idx, te["idx"] <= max_idx
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    m.fit(tr["Z"][keep_tr], tr["idx"][keep_tr])
    pred = m.predict(te["Z"][keep_te])
    true = te["idx"][keep_te]
    labels = sorted(set(true.tolist()) | set(pred.tolist()))
    conf = {str(t): {str(p): int(((true == t) & (pred == p)).sum()) for p in labels if ((true == t) & (pred == p)).any()}
            for t in sorted(set(true.tolist()))}
    acc = {str(t): round(float((pred[true == t] == t).mean()), 4) for t in sorted(set(true.tolist()))}
    return dict(train_classes=sorted(set(tr["idx"][keep_tr].tolist())), confusion=conf, accuracy_by_true_index=acc)


def extra_vs_errors(eps: list[dict]) -> dict:
    """k <= 8: error kinds of episodes with and without an extra jump (double, home, back, skip, foreign) before the
    first visit to the k-th landmark (or before the stop, if earlier)."""
    out = defaultdict(Counter)
    for ep in eps:
        if ep["k"] > 8:
            continue
        st = a3.stop(ep)
        js = a3.jumps(ep)
        q_k = next((j["q"] for j in js if j["cls"] == "advance" and j["cur"] == ep["k"]), None)
        q_lim = min(x for x in (q_k, st["q"], len(ep["arr"]["cmd"])) if x is not None)
        extra = any(j["cls"] not in ("start", "advance") and j["q"] < q_lim for j in js)
        for key in ("with_extra" if extra else "no_extra", f"k{ep['k']}|{'with_extra' if extra else 'no_extra'}"):
            o = out[key]
            o["episodes"] += 1
            o[kind_label(st)] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


# ---- labels ---------------------------------------------------------------------------------------------------------

def labels_around_stop(eps: list[dict], relabel_early: bool) -> dict:
    """Dual episodes only (recorded controller): the controller's stop step (first STAY label in stage ON), the labels
    two steps before and after it and whether they enter the loss; and the labels after PFC walks past.
    relabel_early: the run's config labels accepted early jumps with the executed jump (dual_train_step does this
    after the rollout, so the recorded label is the controller's walk; it is shown here as the training label)."""
    names = {JUMP: "JUMP", STAY: "STAY"}
    around = defaultdict(Counter)
    after = Counter()
    for ep in eps:
        a = dict(ep["arr"])
        if "stage_pre" not in a:
            continue
        if relabel_early:
            a["lab_cmd"] = np.where(a["early"] == 1, JUMP, a["lab_cmd"])
        stop_lab = np.flatnonzero((a["lab_cmd"] == STAY) & (a["stage_pre"] == ON))
        if not len(stop_lab):
            around["no_controller_stop"]["episodes"] += 1
            continue
        qs = int(stop_lab[0])
        for o in range(-2, 3):
            q = qs + o
            if 0 <= q < len(a["cmd"]):
                lab = names.get(int(a["lab_cmd"][q]), "move")
                masks = [m for m in ("m_spam", "m_early", "m_pend") if a[m][q]]
                around[f"{o:+d}"][f"{lab}|{'used' if a['cmd_used'][q] else 'masked:' + ','.join(masks)}"] += 1
        around["stop_step"]["pfc_" + names.get(int(a["cmd"][qs]), "move")] += 1
        if a["cmd"][qs] != STAY:
            # PFC walked past: labels until the scored stop or the end
            st = a3.stop(ep)
            q_end = st["q"] if st["q"] is not None else len(a["cmd"]) - 1
            for q in range(qs + 1, q_end + 1):
                lab = names.get(int(a["lab_cmd"][q]), "move")
                after[f"{lab}|{'used' if a['cmd_used'][q] else 'masked'}"] += 1
    return dict(around={k: dict(v) for k, v in around.items()}, after_walk_past=dict(after))


# ---- k distribution -------------------------------------------------------------------------------------------------

def k_train(eps: list[dict], lengths, sampling: str = "per_L", natural_sampling: str = "per_L") -> dict:
    """Analytic share of k (and of k = L) among A3 training episodes under the checkpoint's train.a3_k_sampling, and
    the k actually drawn in the --natural trace (drawn with natural_sampling)."""
    p = defaultdict(float)
    p_eq = {}
    if sampling == "per_L":                        # L uniform, then k ~ U(1, L)
        for L in lengths:
            for k in range(1, L + 1):
                p[k] += 1.0 / len(lengths) / L
            p_eq[L] = 1.0 / len(lengths) / L
    elif sampling == "k_first":                    # k ~ U(1, max L), then L uniform over lengths >= k
        k_max = max(lengths)
        for k in range(1, k_max + 1):
            p[k] = 1.0 / k_max
        for L in lengths:
            p_eq[L] = 1.0 / k_max / sum(1 for x in lengths if x >= L)
    else:
        raise ValueError(f"unknown a3_k_sampling {sampling!r}")
    emp = Counter(ep["k"] for ep in eps)
    kl = Counter((ep["k"], ep["L"]) for ep in eps if ep["k"] == ep["L"])
    return dict(sampling=sampling, natural_sampling=natural_sampling,
                analytic={str(k): round(v, 4) for k, v in sorted(p.items())},
                analytic_k_eq_L={str(L): round(v, 4) for L, v in p_eq.items()},
                drawn={str(k): v for k, v in sorted(emp.items())}, drawn_n=len(eps),
                drawn_k_eq_L={f"{k}": v for (k, _), v in sorted(kl.items())})


# ---- main -----------------------------------------------------------------------------------------------------------

def print_block(title, obj):
    print(f"\n==== {title} ====")
    if isinstance(obj, dict):
        for k, v in obj.items():
            print(f"  {k}: {json.dumps(v)}")
    else:
        print(obj)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="checkpoint label, e.g. early")
    for s in ("pack", "natural", "baltrain", "baltest"):
        ap.add_argument(f"--{s}", type=Path, default=None)
    ap.add_argument("--max-rows", type=int, default=60000, help="readout: training rows (subsampled)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    src = {s: load(getattr(args, s)) for s in ("pack", "natural", "baltrain", "baltest")}
    out = new_run_dir(args.tag or f"v35_a3_analyze_{args.label}")
    write_run_meta(out, {k: str(v) for k, v in vars(args).items()}, 0,
                   extra={"sys_executable": sys.executable, "hpcpfc_lab_file": hpcpfc_lab.__file__, "argv": sys.argv})
    print(out, flush=True)
    summary = dict(label=args.label, inputs={s: str(getattr(args, s)) for s in src})
    dec_all = {}
    for s, eps in src.items():
        if not eps:
            continue
        rows = decision_rows(eps)
        dec_all[s] = [{k: v for k, v in r.items()} for r in rows]
        summary[s] = dict(errors=error_tables(eps, s), stops=stop_tables(rows), stop_by_kL=stop_by_kL(rows),
                          after_miss=after_miss(eps), extra=extra_jumps(eps), timing=timing(rows),
                          extra_vs_errors=extra_vs_errors(eps))
        e = summary[s]["errors"]
        print_block(f"{s}: errors by (suite, L)", e["by_suite_L"])
        print_block(f"{s}: errors by (suite, k band, k = L)", e["by_suite_kband_kL"])
        print_block(f"{s}: errors by (suite, k)", e["by_suite_k"])
        print_block(f"{s}: errors by delay (k <= 8 / >= 9)", e["by_suite_delay_k8"])
        print_block(f"{s}: errors by queried env (own 0 = first studied)", e["by_suite_own_k8"])
        if s == "pack":
            print_block("pack: error list", {r["id"]: f"k {r['k']} L {r['L']} D {r['delay']} own {r['own']} "
                                                       f"{r['kind']} extra {r['n_extra']}" for r in e["errors"]})
        print_block(f"{s}: P(stay) at the k-th (d0) and the one before (d-1), by (suite, k, L)", summary[s]["stop_by_kL"])
        print_block(f"{s}: where episodes that walked past the k-th landmark stopped", summary[s]["after_miss"])
        print_block(f"{s}: extra jumps before the stop (k <= 8)", summary[s]["extra"])
        print_block(f"{s}: stop rate by arrival timing (k >= 5, first visits)", summary[s]["timing"])
        print_block(f"{s}: errors with / without an extra jump before the k-th landmark (k <= 8)",
                    summary[s]["extra_vs_errors"])
    if src["natural"]:
        meta = json.loads((args.natural / "run_meta.json").read_text())
        ck_meta = json.loads((Path(meta["config"]["run"]) / "run_meta.json").read_text())
        lengths = ck_meta["config"]["train"]["lengths"]
        sampling = ck_meta["config"]["train"].get("a3_k_sampling", "per_L")
        summary["k_train"] = k_train(src["natural"], lengths, sampling,
                                     meta["config"].get("a3_k_sampling") or sampling)
        print_block("training distribution of k", summary["k_train"])
        relabel = bool(meta.get("train_masks", {}).get("relabel_early_jump", False))
        summary["labels"] = labels_around_stop(src["natural"], relabel)
        print_block(f"labels around the controller's stop (natural, dual; relabel_early_jump {relabel})",
                    summary["labels"])
        summary["readout"] = readout(src["natural"], {s: src[s] for s in ("pack", "baltrain", "baltest")},
                                     args.max_rows)
        print_block("readout from z (fit on natural)", {k: v for k, v in summary["readout"].items()
                                                        if not isinstance(v, dict)})
    # separability and count confusion: fitted on the training region (k-balanced if available), tested on the others
    fit_eps = src["baltrain"] or src["natural"]
    if fit_eps:
        fit_name = "baltrain" if src["baltrain"] else "natural"
        summary["separability"], summary["count_confusion"] = {}, {}
        for s in ("baltest", "pack"):
            if src[s]:
                summary["separability"][s] = separability(fit_eps, src[s])
                summary["count_confusion"][s] = count_confusion(fit_eps, src[s])
                print_block(f"separability of the k-th arrival from z (fit {fit_name}, test {s})",
                            summary["separability"][s])
                print_block(f"decoded landmark index at decisions (fit {fit_name}, test {s})",
                            summary["count_confusion"][s])
        summary["separability_fit"] = fit_name
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "decisions.json").write_text(json.dumps(dec_all, default=str))
    print(f"\nwrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
