"""The latent variables decoded in step 3 (v3.x direction 1): for a record, each variable is a set of steps (mask),
a value per step and a decoder kind. Some are positive controls whose value the step's input carries by construction
(rule: the token; region and pointer position: exit 1's r), so x decodes them and the comparison z vs x is only a
check of the pipeline.

    study_n_seen   study: landmarks seen so far (0 .. L + 2)                                  both kinds
    study_hop      study: steps since the last landmark was seen (0 .. 7)                     both kinds
    region         every step: training or test half (r carries it; not in the query of PFC alone)  both kinds
    rule           query, from t_act on: the rule (the token carries it)                      both kinds
    stage          main, query: the controller's stage (on a landmark / walking / done)
    heading_blank  main, walking on a blank step (A1, A2, A3, A5): the direction held; the input carries no heading
                   there (the stored headings are read on a landmark only)
    k_left         main, A3 on a landmark or walking: k minus the landmarks reached
    progress       main, A1 / A5 on a landmark or walking: landmarks reached so far
    hop_phase      main, walking: steps since the last arrival (El-Gaby's "goal progress" between two landmarks)
    pos_x, pos_y   main, query: the pointer's cell
    answer_index   alone, replay rules, scored steps: which answer of the list is due (0 .. L + 1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.analysis import events
from hpcpfc_lab.analysis.events import ALL_RULES as RULES

ON, WALK, DONE = 1, 2, 3


@dataclass
class Variable:
    name: str
    mask: np.ndarray       # (N,) bool
    y: np.ndarray          # values on the masked steps
    kind: str              # "class" or "reg"
    control: bool = False  # a positive control (the input carries it by construction)


def variables(rec) -> dict[str, Variable]:
    st = rec.st
    rule = rec.per_step("rule")
    is_rule = lambda *names: np.isin(rule, [RULES.index(n) for n in names])
    phase = st["phase"]
    q = events.query_step(rec)
    acting = (phase == 2) & (q >= 0)
    out = {}

    def add(name, mask, y, kind, control=False):
        mask = np.asarray(mask, dtype=bool)
        if mask.sum() >= 50:
            out[name] = Variable(name, mask, np.asarray(y)[mask], kind, control)

    study = (phase == 0) & (st["t"] >= 1)
    add("study_n_seen", study, st["n_seen"].astype(np.int64), "class")
    add("study_hop", study, events.study_hop(rec), "reg")
    region_steps = np.ones(rec.N, dtype=bool) if rec.meta["kind"] == "main" else phase < 2
    add("region", region_steps, rec.per_step("region").astype(np.int64), "class", control=True)
    add("rule", acting, rule.astype(np.int64), "class", control=True)
    if rec.meta["kind"] == "main":
        stage = st["stage"]
        moving = acting & np.isin(stage, (ON, WALK)) & ~is_rule("B0")
        add("stage", acting & np.isin(stage, (ON, WALK, DONE)) & ~is_rule("B0"), stage.astype(np.int64), "class")
        add("heading_blank", acting & (stage == WALK) & (st["read_slot"] == -1) & is_rule("A1", "A2", "A3", "A5")
            & (st["head"] >= 0) & (st["head"] < 4), st["head"].astype(np.int64), "class")
        add("k_left", moving & is_rule("A3"), rec.per_step("k").astype(np.int64) - st["count"], "class")
        add("progress", moving & is_rule("A1", "A5"), st["count"].astype(np.int64), "class")
        hop = events.steps_since(rec, events.arrived(rec))
        add("hop_phase", acting & (stage == WALK) & (hop >= 1), hop, "reg")
        add("pos_x", acting, st["pos"][:, 0].astype(np.int64), "reg", control=True)
        add("pos_y", acting, st["pos"][:, 1].astype(np.int64), "reg", control=True)
    else:
        add("answer_index", st["scored"] & is_rule("A1", "A5"), events.answers_before(rec), "class")
    return out
