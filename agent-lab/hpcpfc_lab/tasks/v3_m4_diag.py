"""v3-M4: where a trained PFC's episodes of B1, B3, B4 go wrong (no training here).

PFC's own run on fresh episodes, one record per episode:

    ok        the episode is right (tasks.route_space.score)
    kind      how the run went against the scripted controller's (tasks.route_space_oracle):
                  "scripted"  every command and cue as the controller's labels and the answer on the scripted step
                              (t_act + ORACLE_STEPS - 1): PFC read r on "me", X (, Y) and nothing else
                  "early"     the answer came before the scripted step (a jump was left out)
                  "never"     no answer (no "stay" from t_act on)
                  "other"     the rest (a wrong cue, a jump too many, a late answer)
    the question's geometry (features): what a reader of r has to resolve
                  B1  adx, ady    |dx|, |dy| of X - me, in sites; head_dx, head_dy: each head right
                  B3  gap         | |X - me| - |Y - me| | (Manhattan, in sites; >= 1 for a valid question)
                      reach       the larger |dy| of X - me and Y - me (B1's dy head is weakest on the large |dy|)
                      near        the smaller of the two distances |X - me|, |Y - me|
                  B4  margin      | |dx| - |dy| | of X - Y (>= 1 for a valid question); apart: |X - Y| (Manhattan)
    shortcut  the question is one a shortcut answers (route_space.SpaceBatch.shortcut; B3: the nearer one is the
              later on the route; B4: X, Y are route neighbours; B1: never)

A wrong episode of a scripted run is a wrong reading or comparison of r; a wrong episode of another kind is a wrong
command sequence. summarize() counts both, gives the accuracy of the scripted runs against the geometry, and the
share of shortcut questions among the episodes of each kind of run.
"""

from __future__ import annotations

import numpy as np
import torch

from hpcpfc_lab.tasks.route_mixed import merge_routes, rule_delays
from hpcpfc_lab.tasks.route_rollout import loss_masks, rollout
from hpcpfc_lab.tasks.route_space import ORACLE_STEPS, SPACE_RULES, TOKEN_DIM_SPACE, SpaceBatch, make_space_batch
from hpcpfc_lab.tasks.route_space import score as space_score
from hpcpfc_lab.tasks.seq import make_rng

KINDS = ("scripted", "early", "never", "other")
DIAG_KEY = 977          # random stream of the diagnostic episodes
# the feature the scripted runs' accuracy is tabulated against, its largest bin (values above are pooled into it)
BY = {"B1": (("adx", 3), ("ady", 5)), "B3": (("gap", 4), ("reach", 5), ("near", 5)),
      "B4": (("margin", 3), ("apart", 5))}


def features(b: SpaceBatch) -> dict[str, np.ndarray]:
    """The question's geometry per episode (module docstring)."""
    d = np.abs(b.disp)
    if b.rule == "B1":
        return {"adx": d[:, 0], "ady": d[:, 1]}
    if b.rule == "B3":
        dy = np.abs(b.disp_y)
        return {"gap": np.abs(d.sum(axis=1) - dy.sum(axis=1)), "reach": np.maximum(d[:, 1], dy[:, 1]),
                "near": np.minimum(d.sum(axis=1), dy.sum(axis=1))}
    return {"margin": np.abs(d[:, 0] - d[:, 1]), "apart": d.sum(axis=1)}


def diagnose_batch(model, pfc, b: SpaceBatch, cp, E_fixed: np.ndarray, pfc_of=None) -> dict[str, np.ndarray]:
    """PFC's own run on one batch: per episode ok, kind (index in KINDS), shortcut, the features, and for B1 each
    head. pfc_of(mb): a PFC made for the batch in pfc's place (the tests' scripted controller)."""
    mb = merge_routes([b], E_fixed, TOKEN_DIM_SPACE)
    with torch.no_grad():
        ro = rollout(model, pfc if pfc_of is None else pfc_of(mb), mb, labels=True, cp=cp)
    pred2 = ro.pred2 if ro.pred2 is not None else np.full_like(ro.pred, -1)
    sc = space_score(b, ro.cmd[:b.T], np.stack([ro.pred[:b.T], pred2[:b.T]], axis=-1))
    m = loss_masks(ro, mb)
    same = ((ro.cmd == ro.lab_cmd) | ~m["cmd"]).all(axis=0) & ((ro.cue == ro.lab_cue) | ~m["cue"]).all(axis=0)
    at = sc["answer_step"]
    due = b.t_act + ORACLE_STEPS[b.rule] - 1
    kind = np.full(b.B, KINDS.index("other"))
    kind[same & (at == due)] = KINDS.index("scripted")
    kind[(at >= 0) & (at < due)] = KINDS.index("early")
    kind[at < 0] = KINDS.index("never")
    out = {"ok": sc["episode_correct"], "kind": kind, "shortcut": np.asarray(b.shortcut, dtype=bool), **features(b)}
    if b.rule == "B1":
        out.update(head_dx=sc["head_correct"][:, 0], head_dy=sc["head_correct"][:, 1])
    return out


def collect(model, pfc, c, seed: int, n: int, rules=SPACE_RULES, regions=("train", "test"), lengths=None) -> dict:
    """diagnose_batch on n fresh episodes of every (region, rule, L, delay); c: a SpaceTrainConfig. Returns
    {rule: {name: (N,) array}} with the extra columns region (index in regions), L and delay."""
    E = model.cortex.E.detach().cpu().numpy()
    rng = make_rng(seed, DIAG_KEY)
    lengths = tuple(c.train.lengths) if lengths is None else tuple(lengths)
    parts: dict[str, list] = {rule: [] for rule in rules}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + DIAG_KEY)
        for ri, region in enumerate(regions):
            for rule in rules:
                for L in lengths:
                    for delay in rule_delays(rule, c.route, c.space):
                        b = make_space_batch(rule, L, delay, n, rng, model.cfg.n_items, c.route, c.space, region,
                                             "train", E)
                        rec = diagnose_batch(model, pfc, b, c.controller, E)
                        rec.update(region=np.full(b.B, ri), L=np.full(b.B, L), delay=np.full(b.B, delay))
                        parts[rule].append(rec)
    return {rule: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]} for rule, ps in parts.items() if ps}


def _rate(x: np.ndarray) -> float | None:
    return float(np.mean(x)) if len(x) else None


def summarize(table: dict, regions=("train", "test")) -> dict:
    """Per rule and region: n, right, shortcut (the share of shortcut questions); per run kind its share of the
    episodes, its accuracy, its share of the wrong episodes and the share of shortcut questions among its episodes;
    the scripted runs' accuracy per value of each feature of BY ({"value", "n", "right"}; the last bin holds every
    larger value); for B1 each head's accuracy in the scripted runs."""
    out = {}
    for rule, t in table.items():
        out[rule] = {}
        for ri, region in enumerate(regions):
            use = t["region"] == ri
            if not use.any():
                continue
            ok, kind, short = t["ok"][use], t["kind"][use], t["shortcut"][use]
            wrong = ~ok
            e = {"n": int(use.sum()), "right": _rate(ok), "shortcut": _rate(short), "kinds": {}, "by": {}}
            for ki, name in enumerate(KINDS):
                mk = kind == ki
                e["kinds"][name] = {"share": _rate(mk), "right": _rate(ok[mk]),
                                    "of_wrong": _rate(mk[wrong]) if wrong.any() else None,
                                    "shortcut": _rate(short[mk])}
            scr = kind == KINDS.index("scripted")
            for feat, top in BY[rule]:
                v = np.minimum(t[feat][use], top)
                right = ok if rule != "B1" else t["head_dx" if feat == "adx" else "head_dy"][use]
                e["by"][feat] = [{"value": int(k), "n": int((scr & (v == k)).sum()), "right": _rate(right[scr & (v == k)])}
                                 for k in range(int(v.min()), top + 1)]
            if rule == "B1":
                e["heads"] = {"dx": _rate(t["head_dx"][use][scr]), "dy": _rate(t["head_dy"][use][scr])}
            out[rule][region] = e
    return out
