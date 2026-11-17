"""What PFC alone says when it is wrong (the control of tasks.route_alone): every scored answer of an evaluation is
placed on the episode's own route, so that a wrong answer is one of

    another object of the route      the object is still held, the wrong one is picked
    BEGIN / END                      a marker of the route
    an object that is not on it      the content itself is lost (100 objects have an embedding in every episode, the
                                     route holds L of them)
    "nothing"

This separates "PFC alone no longer holds the objects" from "it holds them and picks the wrong one", which the strict
accuracy cannot. It is a description of the answers, not a test of a mechanism.

Per (split, L, rule, delay) a matrix due_said of counts over the scored answers: row = the slot of the route the
right answer sits on (0 = BEGIN, 1 .. L the objects, L + 1 = END; row L + 2: the right answer is "nothing", B0 on an
empty site), column = the slot of the item that was said (0 .. L + 1), column L + 2 = an object that is not on the
route, column L + 3 = "nothing". The diagonal is the right answers. A3's row is k; A2's row is X's slot + 1; for B2
the matrix x_said has X's slot as its row instead.

The episodes are those of tasks.route_alone.run_alone_eval with the same arguments (drawn from rng in the same order,
same packing, same noise), so with the final evaluation's random keys the diagonal sums repeat final_eval.json.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from hpcpfc_lab.tasks.route import REPLAY_RULES, RouteParams, none_index
from hpcpfc_lab.tasks.route_alone import alone_batch, alone_rollout, n_scored
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_train import cond_chunks, delay_of, eval_groups, pack_groups

KINDS = ("right", "route_object", "marker", "off_route", "nothing")
KIND_NAME = {"right": "right", "route_object": "other object of the route", "marker": "BEGIN / END",
             "off_route": "object not on the route", "nothing": "nothing"}


def said_slot(pred: np.ndarray, tokens: np.ndarray, none: int) -> np.ndarray:
    """pred (B,) answer classes, tokens (B, L + 2) the item on each slot of the episode's route. Returns (B,) the
    column of due_said: the slot holding the said item, L + 2 for an object that is not on the route, L + 3 for
    "nothing"."""
    L = tokens.shape[1] - 2
    hit = tokens == pred[:, None]
    slot = np.where(hit.any(axis=1), hit.argmax(axis=1), L + 2)
    return np.where(pred == none, L + 3, slot)


def kind_counts(due_said: np.ndarray) -> dict[str, int]:
    """The answers of a due_said matrix (L + 3, L + 4) by kind (KINDS): right (the diagonal), another object of the
    route, a marker of the route (BEGIN / END) that is not the answer, an object that is not on the route, "nothing"
    when something was due."""
    m = np.asarray(due_said)
    L = m.shape[0] - 3
    right = int(np.trace(m[:L + 2, :L + 2]) + m[L + 2, L + 3])
    wrong = m.copy()
    wrong[np.arange(L + 2), np.arange(L + 2)] = 0
    wrong[L + 2, L + 3] = 0
    return {"right": right, "route_object": int(wrong[:, 1:L + 1].sum()),
            "marker": int(wrong[:, 0].sum() + wrong[:, L + 1].sum()), "off_route": int(wrong[:, L + 2].sum()),
            "nothing": int(wrong[:, L + 3].sum())}


def run_alone_errors(model, pfc, rp: RouteParams, conds: list[dict], counts: list[int], rng: np.random.Generator,
                     noise_seed: int, batch_max: int, chunk: int | None = None) -> list[dict]:
    """The answers of tasks.route_alone.run_alone_eval's episodes (same arguments), placed on each episode's route.
    One row per (split, L, rule, delay): n, correct (episodes with every answer right), due_said (module docstring),
    and for B2 x_said (row = X's slot)."""
    E_fixed = model.cortex.E.detach().cpu().numpy()
    none = none_index(model.cfg.n_items)
    acc = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        packs = ((lo, pack) for lo, part in cond_chunks(conds, chunk)
                 for pack in pack_groups(eval_groups(model, rp, part, counts, rng, batch_max), batch_max))
        for lo, pack in packs:
            ab = alone_batch(merge_routes([g[2] for g in pack], E_fixed))
            pred = alone_rollout(model, pfc, ab).pred
            for (ci, di, b), sl in zip(pack, ab.mb.slices):
                L = b.L
                row = acc.setdefault((lo + ci, di), {"n": 0, "correct": 0,
                                                     "due_said": np.zeros((L + 3, L + 4), dtype=np.int64),
                                                     "x_said": np.zeros((L + 2, L + 4), dtype=np.int64)})
                ok = np.ones(b.B, dtype=bool)
                for i in range(n_scored(b.rule, L)):
                    target, said = b.answers[:, i], pred[b.t_act + i, sl]
                    due, col = said_slot(target, b.tokens, none), said_slot(said, b.tokens, none)
                    if (due == L + 2).any():
                        raise ValueError(f"{b.rule} L {L}: a right answer is not on the episode's route")
                    due = np.where(due == L + 3, L + 2, due)
                    np.add.at(row["due_said"], (due, col), 1)
                    if b.rule == "B2":
                        np.add.at(row["x_said"], (b.x_slot, col), 1)
                    ok &= said == target
                row["n"] += b.B
                row["correct"] += int(ok.sum())
    rows = []
    for (ci, di), r in sorted(acc.items()):
        c = conds[ci]
        out = {"split": c["split"], "L": c["L"], "rule": c["rule"], "delay": delay_of(rp, c["rule"], di),
               "delay_index": di, "n": r["n"], "correct": r["correct"], "replay": c["rule"] in REPLAY_RULES,
               "due_said": r["due_said"].tolist()}
        if c["rule"] == "B2":
            out["x_said"] = r["x_said"].tolist()
        rows.append(out)
    return rows


# ---- pooled over runs (the dicts written by scripts/v3_alone_errors.py: "series", "rows") ---------------------------

def pooled_kinds(runs: list[dict]) -> dict:
    """{(series, rule, L): {kind: count}} over seeds and delays. Replay rules: the L object positions only (BEGIN
    and END are said right nearly always and would dilute the objects)."""
    acc = defaultdict(lambda: {k: 0 for k in KINDS})
    for run in runs:
        for r in run["rows"]:
            m = np.asarray(r["due_said"])
            if r["rule"] in REPLAY_RULES:
                m = m.copy()
                m[[0, r["L"] + 1, r["L"] + 2]] = 0
            for k, v in kind_counts(m).items():
                acc[(run["series"], r["rule"], r["L"])][k] += v
    return dict(acc)


def a3_said(runs: list[dict]) -> dict:
    """{(series, L): matrix (k = 1 .. min(L, k_max), column: said slot 1 .. L | BEGIN or END | not on the route |
    nothing)} of counts, seeds and delays pooled."""
    acc = {}
    for run in runs:
        for r in run["rows"]:
            if r["rule"] != "A3":
                continue
            m, L = np.asarray(r["due_said"]), r["L"]
            cols = np.concatenate([m[1:L + 1, 1:L + 1], (m[1:L + 1, 0] + m[1:L + 1, L + 1])[:, None],
                                   m[1:L + 1, L + 2:L + 4]], axis=1)
            key = (run["series"], L)
            acc[key] = acc.get(key, 0) + cols
    return acc

def answers_by_due(runs: list[dict], due: str = "object") -> dict:
    """{(series, rule, L): [per run: the fraction right among the answers whose right answer is `due`]}: "object" (an
    object of the route) or "marker" (BEGIN / END, which have the same embedding in every episode and need no memory
    of the route's objects); delays pooled. Runs without such answers are left out."""
    if due not in ("object", "marker"):
        raise ValueError(f"due must be 'object' or 'marker', got {due!r}")
    acc = defaultdict(dict)
    for run in runs:
        for r in run["rows"]:
            m, L = np.asarray(r["due_said"]), r["L"]
            slots = list(range(1, L + 1)) if due == "object" else [0, L + 1]
            a = acc[(run["series"], r["rule"], L)].setdefault(run["run"], [0, 0])
            a[0] += int(sum(m[i, i] for i in slots))
            a[1] += int(m[slots].sum())
    return {k: [a / n for a, n in v.values() if n > 0] for k, v in acc.items()}
