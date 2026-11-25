"""The control "PFC alone" of v3-M3: checks without training (tasks.route_alone), in the manner of tasks.v3_m3_check.
They separate bugs of the pipeline (targets, scored steps, loss, the lesion) from what training does.

    reads       a stand-in for PFC that is given each episode's true list (TrueListPFC) answers through the pipeline.
                It takes the timing from the token it reads (the query phase, the rule, k, d) and X from the percept
                it reads under the lesion, so the check also covers "the answer is due on a step PFC can know" and
                "X is still read". Expected: every episode right, the answer term at its floor
                log(1 + (C - 1) exp(-scale)). Control: the same stand-in speaking one step late: no episode right.
                Also reported: B0 answered from the last readout before the query instead of from the true list
                (the premise of "B0 is given away": expected about 1.0)
    lesion      what PFC is given to read and where the pointer goes, with a stand-in that issues random commands
                (moves and jumps) and cues on every step (RecordingPFC around a StubPFC). Expected on the lesioned
                model: on every query step the five readouts x_rec, r, n, a_0, v_in / v_out are exactly 0 and the
                pointer does not move; the percept still shows X on the step after the show step. Control: the same
                stand-in on the model without the lesion: the readouts are not 0 and the pointer moves
    gradients   a randomly initialized GRU PFC, one backward pass on a training batch. Expected: the GRU, R_p, R_r
                and the answer head U_y get a finite non-zero gradient; the command head W_cmd and the cue head U_c
                none; exit 1's P_r is frozen
    main        the main network's trained PFC (a finished run's final.pt) on fresh episodes: (a) intact, its own
                scoring, N_a = 16: the reference, about 1.0; (b) intact, N_a = main_n_a: per episode identical to (a)
                (the checkpoint can be used with more CA1 cells, for the longer routes); (c) under the lesion, its own
                scoring and (d) under the lesion, PFC alone's scoring: about 0 on A1, A2, A3, A5, B2 (it keeps no
                content: handoff 2026-11-15_v3-m3-ablate.md); B0 need not be 0
    timing      a few optimizer steps on fresh training batches: seconds per step

overfit_alone() (scripts/v3_alone_overfit.py) trains a fresh PFC alone on one small fixed batch with every rule until
every episode is right.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import N_COMMANDS, STAY
from hpcpfc_lab.model.pfc import PFCOut, StubPFC, onehot_logits
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route import (DIR_OFFSET, K_INDEX, PHASES, RULE_OFFSET, RULES, SHOWN_RULES, b2_questions,
                                    n_answers, none_index)
from hpcpfc_lab.tasks.route_alone import (AloneConfig, alone_batch, alone_final_eval, alone_losses, alone_rollout,
                                          alone_score, alone_train_step)
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch
from hpcpfc_lab.tasks.route_rollout import rollout
from hpcpfc_lab.tasks.route_train import (draw_batch, final_eval, load_route_train_config, make_optimizer,
                                          make_route_pfc, pooled, setup_exit1, trained_params)
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import trainable
from hpcpfc_lab.tasks.v3_m3_check import overfit_batch

CHECKS = ("reads", "lesion", "gradients", "main", "timing")
KEY = {"reads": 70, "lesion": 71, "gradients": 72, "timing": 73, "overfit": 64}     # overfit: v3_m3_check's batch
READOUTS = ("x_rec", "r", "n", "blank", "v_in", "v_out")
GIVEN_AWAY = ("B0",)        # rules the lesion does not take the answer from (module docstring of tasks.route_alone)


@dataclass(frozen=True)
class AloneCheckParams:
    """read_batches, read_batch: batches of the reads check and their size (every evaluated length, the training
    region and objects). read_scale: the stand-in's logit scale; floor_slack: the answer term must be below
    floor * (1 + floor_slack). b0_read_pass: lowest accuracy of B0 answered from the last readout that counts as
    "given away". lesion_batch: episodes of the lesion check. pointer_tol: largest change of MEC's state over a query
    step that counts as "did not move". main_final_n, main_splits: episodes per (rule, L, delay, split) and the
    splits of the main check; main_n_a: the larger number of CA1 cells; lesioned_max: highest accuracy of a rule
    (pooled over L and the splits) that counts as "about 0". timing_steps: optimizer steps of the timing check.
    overfit_*: the fixed batch (episodes per rule at L = overfit_L, delay 0, B0 one segment), the optimizer steps,
    and the pass mark: mean strict accuracy over the last overfit_tail steps >= overfit_pass."""

    read_batches: int = 4
    read_batch: int = 96
    read_scale: float = 30.0
    floor_slack: float = 0.01
    b0_read_pass: float = 0.98
    lesion_batch: int = 96
    pointer_tol: float = 1e-9
    main_final_n: int = 50
    main_splits: tuple = ("train", "test_region")
    main_n_a: int = 32
    lesioned_max: float = 0.05
    timing_steps: int = 5
    overfit_per_rule: int = 4
    overfit_L: int = 3
    overfit_steps: int = 3000
    overfit_tail: int = 100
    overfit_pass: float = 0.98

    @classmethod
    def from_dict(cls, d: dict) -> AloneCheckParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "main_splits" in kw:
            kw["main_splits"] = tuple(kw["main_splits"])
        return cls(**kw)


def build_alone_model(c: AloneConfig, seed: int, lesion: str | None = None):
    """The model of a PFC-alone run of `seed` (lesion: another value of ModelConfig.lesion, for a control)."""
    cfg = c.base.model if lesion is None else c.base.model.replace(lesion=lesion)
    model = build_model(cfg, seed)
    info = setup_exit1(model, c.base.exit1, seed)
    return model, info


def wide_batch(model, c: AloneConfig, n: int, rng: np.random.Generator) -> RouteMixedBatch:
    """n fresh episodes of the training distribution over every evaluated length (the untrained ones too)."""
    import dataclasses

    return draw_batch(model, c.base.route, dataclasses.replace(c.base.train, batch=int(n)), rng,
                      lengths=c.base.eval.lengths)


# ---- reads: the true list through the pipeline ----------------------------------------------------------------------

class TrueListPFC:
    """In PFC's place: gives the right answer of every episode from the episode's true list, as logits
    scale * one-hot, and all-zero answer logits on the steps it does not answer on.

    What it takes from its inputs, as a PFC would have to: when to speak, from the token (query steps counted from
    the first one with the query-phase bit; the rule, k and d from the token); X of A2 / B2 from the percept it reads
    on the second query step (the nearest row of the episode's embedding). What it takes from the batch: the list
    (the items in route order) and, for B2, where the landmarks are; for B0 the item on the stop site, or with
    b0_from_read what it read on the last step before the query (the item nearest to x_rec, "nothing" if the blank
    signal is at least blank_threshold).
    late: the answers come this many steps after they are due (a control)."""

    n_neurons = 0

    def __init__(self, model, mb: RouteMixedBatch, scale: float = 30.0, late: int = 0, b0_from_read: bool = False,
                 blank_threshold: float = 0.5):
        self.model, self.mb = model, mb
        self.scale, self.late, self.b0_from_read = float(scale), int(late), bool(b0_from_read)
        self.blank_threshold = float(blank_threshold)
        self.n_cls, self.none = n_answers(mb.n_items), none_index(mb.n_items)
        self.rows = [(g, i) for g in mb.groups for i in range(g.B)]
        self.q = np.zeros(mb.B, dtype=np.int64)          # query steps seen before this one
        self.x = np.full(mb.B, -1)                       # X as read from the percept
        self.before = np.full(mb.B, self.none)           # B0: what was read on the last step before the query

    def _answer(self, b: int, rule: str, j: int, tok: np.ndarray) -> int:
        g, i = self.rows[b]
        items, L = g.tokens[i], g.L
        if rule == "A1":
            return int(items[j]) if 0 <= j < L + 2 else -1
        if rule == "A5":
            return int(items[L + 1 - j]) if 0 <= j < L + 2 else -1
        if rule == "A3":
            return int(items[int(round(tok[K_INDEX] * g.prm.k_scale))]) if j == 0 else -1
        if rule == "B0":
            if j != 0:
                return -1
            if self.b0_from_read:
                return int(self.before[b])
            hit = np.flatnonzero((g.route[i] == g.walk[i, -1]).all(axis=-1))
            return int(items[hit[0]]) if len(hit) else self.none
        if j != 1:              # A2, B2: X is read on the second query step, and the answer is due there
            return -1
        slot = np.flatnonzero(items == self.x[b])
        if len(slot) != 1:
            return -1
        if rule == "A2":
            return int(items[slot[0] + 1])
        d = int(tok[DIR_OFFSET:].argmax())
        met = [q[2] for q in b2_questions(g.route[i], g.cols, g.prm.n_sites) if q[0] == slot[0] and q[1] == d]
        return int(items[met[0]]) if met else -1

    @torch.no_grad()
    def __call__(self, st, inp) -> PFCOut:
        B, dt, dev = self.mb.B, st.g.dtype, st.g.device
        tok = inp.token.detach().cpu().numpy()
        in_query = tok[:, PHASES.index("query")] > 0.5
        E = inp.E if inp.E is not None else self.model.cortex.E.unsqueeze(0).expand(B, -1, -1)
        nearest = lambda x: torch.einsum("bn,bvn->bv", x, E).argmax(dim=-1).cpu().numpy()
        seen, read = nearest(st.x_perc), nearest(st.x_rec)
        blank = st.blank.cpu().numpy()
        outside = ~in_query
        self.before[outside] = np.where(blank >= self.blank_threshold, self.none, read)[outside]
        answer = np.full(B, -1)
        for b in np.flatnonzero(in_query):
            rule = RULES[int(tok[b, RULE_OFFSET:K_INDEX].argmax())]
            if self.q[b] == 1 and rule in SHOWN_RULES:
                self.x[b] = seen[b]
            answer[b] = self._answer(int(b), rule, int(self.q[b]) - self.late, tok[b])
        self.q += in_query
        a = torch.as_tensor(answer, device=dev)
        y = torch.where((a >= 0).unsqueeze(-1), self.scale * onehot_logits(a.clamp(min=0), self.n_cls, dtype=dt),
                        torch.zeros(B, self.n_cls, dtype=dt, device=dev))
        return PFCOut(onehot_logits(torch.full((B,), STAY, device=dev), N_COMMANDS, dtype=dt),
                      torch.zeros(B, self.model.cortex.n_vocab, dtype=dt, device=dev), y)


def check_reads(model, c: AloneConfig, prm: AloneCheckParams, seed: int) -> dict:
    variants = {"true_list": {}, "b0_from_read": {"b0_from_read": True}, "one_step_late": {"late": 1}}
    tot = {v: {} for v in variants}
    worst_answer = 0.0
    for i in range(prm.read_batches):
        ab = alone_batch(wide_batch(model, c, prm.read_batch, make_rng(seed, KEY["reads"], i)))
        for name, kw in variants.items():
            ro = alone_rollout(model, TrueListPFC(model, ab.mb, prm.read_scale, **kw), ab)
            sc = alone_score(ro.pred, ab)
            if name == "true_list":
                worst_answer = max(worst_answer, float(alone_losses(ro, ab, 0.0)["answer"]))
            for g, sl in zip(ab.mb.groups, ab.mb.slices):
                t = tot[name].setdefault((g.rule, g.L), [0, 0])
                t[0] += int(sc["episode_correct"][sl].sum())
                t[1] += g.B
    floor = float(np.log1p((n_answers(model.cfg.n_items) - 1) * np.exp(-prm.read_scale)))
    per_rule = lambda v: {r: [sum(t[0] for (rule, _), t in tot[v].items() if rule == r),
                              sum(t[1] for (rule, _), t in tot[v].items() if rule == r)] for r in RULES}
    out = {v: per_rule(v) for v in variants}
    n = sum(t[1] for t in tot["true_list"].values())
    b0 = out["b0_from_read"]["B0"]
    return {"per_rule": out, "n": n, "lengths": sorted({L for _, L in tot["true_list"]}),
            "acc": sum(t[0] for t in tot["true_list"].values()) / n,
            "late_right": int(sum(t[0] for t in tot["one_step_late"].values())),
            "b0_from_read": b0[0] / b0[1] if b0[1] else None, "answer_loss": worst_answer, "floor": floor,
            "at_floor": bool(worst_answer <= floor * (1 + prm.floor_slack))}


# ---- lesion: what PFC reads, where the pointer goes -----------------------------------------------------------------

class RecordingPFC:
    """Wraps a PFC and keeps, per step, what it is given to read: the largest |value| per episode of each readout of
    HPC and of the percept, the item nearest to the percept, and MEC's state."""

    def __init__(self, pfc, model):
        self.pfc, self.model = pfc, model
        self.n_neurons = getattr(pfc, "n_neurons", 0)
        self.rec = {k: [] for k in READOUTS + ("x_perc", "seen")}
        self.g = []

    @torch.no_grad()
    def _keep(self, st, inp) -> None:
        big = lambda a: (a.abs() if a.dim() == 1 else a.abs().amax(dim=-1)).cpu().numpy()
        for k in READOUTS + ("x_perc",):
            self.rec[k].append(big(getattr(st, k)))
        E = inp.E if inp.E is not None else self.model.cortex.E.unsqueeze(0).expand(st.g.shape[0], -1, -1)
        self.rec["seen"].append(torch.einsum("bn,bvn->bv", st.x_perc, E).argmax(dim=-1).cpu().numpy())
        self.g.append(st.g.detach().clone())

    def __call__(self, st, inp) -> PFCOut:
        self._keep(st, inp)
        return self.pfc(st, inp)

    def arrays(self) -> dict:
        """name -> (T, B); "moved" (T - 1, B): the largest change of MEC's state over step t (read at t and t + 1)."""
        out = {k: np.stack(v) for k, v in self.rec.items()}
        out["moved"] = np.stack([(b - a).abs().reshape(a.shape[0], -1).amax(dim=-1).cpu().numpy()
                                 for a, b in zip(self.g[:-1], self.g[1:])])
        return out


def _lesion_run(model, mb: RouteMixedBatch, seed: int) -> dict:
    """Random commands and cues on every step of mb; what PFC was given to read and how the pointer moved."""
    dt = model.cfg.torch_dtype
    gen = torch.Generator().manual_seed(int(make_rng(seed, KEY["lesion"], 1).integers(2 ** 62)))
    cmd = torch.randn(mb.T, mb.B, N_COMMANDS, generator=gen, dtype=dt)
    cue = torch.randn(mb.T, mb.B, model.cortex.n_vocab, generator=gen, dtype=dt)
    rec = RecordingPFC(StubPFC(cmd, cue, torch.zeros(mb.T, mb.B, n_answers(mb.n_items), dtype=dt)), model)
    with torch.no_grad():
        ro = rollout(model, rec, mb, labels=False, hard=True)
    a = rec.arrays()
    q = mb.query & mb.valid                         # query steps, the show step included
    over = q[:-1] & mb.valid[1:]                    # query steps t whose effect is read at t + 1
    acted = mb.act[:-1] & mb.valid[1:]              # steps on which PFC's command would drive MEC
    out = {"n_query_steps": int(q.sum()), "n_acted_steps": int(acted.sum()),
           "max_in_query": {k: float(a[k][q].max()) for k in READOUTS},
           "max_outside": {k: float(a[k][mb.valid & ~q].max()) for k in READOUTS},
           "min_r_outside": float(a["r"][mb.valid & ~q].min()),
           "max_moved_in_query": float(a["moved"][over].max()),
           "not_stay_frac": float((ro.cmd[:-1][acted] != STAY).mean()),
           "moved_frac": float((a["moved"][acted] > 1e-6).mean())}
    shown_ok, shown_n, shown_small = 0, 0, np.inf
    for g, sl in zip(mb.groups, mb.slices):
        if g.rule in SHOWN_RULES:                   # at t_act PFC reads the percept of the show step: X
            x = g.tokens[np.arange(g.B), g.x_slot]
            shown_ok += int((a["seen"][g.t_act, sl] == x).sum())
            shown_n += g.B
            shown_small = min(shown_small, float(a["x_perc"][g.t_act, sl].min()))
    out.update(x_read=shown_ok, x_shown=shown_n, x_perc_min=shown_small)
    return out


def check_lesion(model, c: AloneConfig, prm: AloneCheckParams, seed: int) -> dict:
    mb = wide_batch(model, c, prm.lesion_batch, make_rng(seed, KEY["lesion"], 0))
    intact, _ = build_alone_model(c, seed, lesion="none")
    return {"lesioned": _lesion_run(model, mb, seed), "intact": _lesion_run(intact, mb, seed), "n": mb.B, "T": mb.T,
            "rules": sorted({g.rule for g in mb.groups}), "lengths": sorted({g.L for g in mb.groups})}


# ---- gradients ------------------------------------------------------------------------------------------------------

def check_gradients(model, c: AloneConfig, prm: AloneCheckParams, seed: int) -> dict:
    pfc = make_route_pfc(model, seed)
    ab = alone_batch(draw_batch(model, c.base.route, c.base.train, make_rng(seed, KEY["gradients"])))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        ro = alone_rollout(model, pfc, ab)
    ls = alone_losses(ro, ab, model.cfg.activity_cost)
    named = [(n, p) for n, p in trainable(model, pfc) if p.requires_grad]
    frozen = [n for n, p in trainable(model, pfc) if not p.requires_grad]
    params = [p for _, p in named]
    coef = {"answer": 1.0, "activity": model.cfg.activity_cost, "total": 1.0}
    norms = {n: {} for n, _ in named}
    for term, k in coef.items():
        grads = torch.autograd.grad(k * ls[term], params, retain_graph=True, allow_unused=True)
        for (n, _), g in zip(named, grads):
            norms[n][term] = None if g is None else float(g.norm())
    has = lambda n: norms[n]["total"] is not None and np.isfinite(norms[n]["total"]) and norms[n]["total"] > 0
    none = lambda n: norms[n]["total"] is None or norms[n]["total"] == 0
    trained = [n for n in norms if n.startswith(("pfc.gru.", "pfc.R_p.", "pfc.R_r.", "pfc.U_y."))]
    untrained = [n for n in norms if n.startswith(("pfc.W_cmd.", "pfc.U_c."))]
    sc = alone_score(ro.pred, ab)
    return {"norms": norms, "frozen": frozen, "trained": trained, "untrained": untrained,
            "other": [n for n in norms if n not in trained + untrained],
            "trained_all_nonzero": bool(trained and all(has(n) for n in trained)),
            "untrained_all_none": bool(untrained and all(none(n) for n in untrained)),
            "exit1_frozen": "hpc.exit1.weight" in frozen,
            "losses": {k: float(v.detach()) for k, v in ls.items()}, "chance_loss": float(np.log(ro.y.shape[-1])),
            "episode_acc": sc["episode_acc"], "answer_acc": sc["answer_acc"], "n": ab.mb.B, "T": ab.mb.T,
            "n_trained_params": int(sum(p.numel() for n, p in named if n in trained))}


# ---- the main network's trained PFC: more CA1 cells, and under the lesion -------------------------------------------

def main_run_dir(raw: dict, seed: int) -> Path:
    runs = raw.get("main_runs", {})
    if str(seed) not in runs:
        raise KeyError(f"the checks config names no main-network run for seed {seed} (main_runs)")
    return runs_root() / runs[str(seed)]


def check_main(c: AloneConfig, prm: AloneCheckParams, seed: int, run: Path) -> dict:
    """run: a finished run directory of scripts/v3_m3_train.py for `seed`."""
    meta = json.loads((Path(run) / "run_meta.json").read_text())
    if int(meta["seed"]) != int(seed):
        raise ValueError(f"{run} is seed {meta['seed']}, not {seed}")
    raw = copy.deepcopy(meta["config"])
    raw.setdefault("route", {})["resample_sets"] = list(c.base.route.resample_sets)
    raw["eval"]["final_n"] = int(prm.main_final_n)
    raw["eval"]["splits"] = {s: v for s, v in raw["eval"]["splits"].items() if s in prm.main_splits}

    def load(n_a: int, lesion: str):
        r = copy.deepcopy(raw)
        r.setdefault("model", {}).update(n_a=int(n_a), lesion=lesion)
        cm = load_route_train_config(r)
        model = build_model(cm.model, seed)
        setup_exit1(model, cm.exit1, seed)
        pfc = make_route_pfc(model, seed)
        ck = load_params(Path(run) / "checkpoints" / "final.pt", model, pfc)
        return cm, model, pfc, int(ck["step"])

    per_rule = lambda rows: {r: sum(x["correct"] for x in rows if x["rule"] == r)
                             / max(sum(x["n"] for x in rows if x["rule"] == r), 1) for r in RULES}
    cm_n_a = load_route_train_config(raw).model.n_a
    cm, model, pfc, step = load(cm_n_a, "none")
    intact = final_eval(model, pfc, cm, seed)["rows"]
    cm2, model2, pfc2, _ = load(prm.main_n_a, "none")
    wide = final_eval(model2, pfc2, cm2, seed)["rows"]
    same = sum(a["ok"] == b["ok"] for a, b in zip(intact, wide))
    differ = int(sum((np.asarray(a["ok"]) != np.asarray(b["ok"])).sum() for a, b in zip(intact, wide)))
    cm3, model3, pfc3, _ = load(cm_n_a, "pfc_alone")
    own = final_eval(model3, pfc3, cm3, seed)["rows"]
    alone = alone_final_eval(model3, pfc3, cm3, seed)["rows"]
    n = int(sum(r["n"] for r in intact))
    return {"run": str(run), "step": step, "n": n, "n_a": cm_n_a, "wide_n_a": prm.main_n_a,
            "splits": list(raw["eval"]["splits"]), "lengths": list(cm.eval.lengths),
            "intact": per_rule(intact), "intact_wide": per_rule(wide), "rows_same": same, "n_rows": len(intact),
            "episodes_differ": differ, "lesioned_own": per_rule(own), "lesioned_alone": per_rule(alone),
            "lesioned_by_L": {f"{rule} L{L}": a for (s, rule, L), a in sorted(pooled(alone).items())
                              if s == list(raw["eval"]["splits"])[0]},
            "intact_min": min(per_rule(intact).values()),
            "lesioned_max": max(max(v for r, v in d.items() if r not in GIVEN_AWAY)
                                for d in (per_rule(own), per_rule(alone)))}


# ---- timing ---------------------------------------------------------------------------------------------------------

def check_timing(model, c: AloneConfig, prm: AloneCheckParams, seed: int) -> dict:
    with torch.random.fork_rng(devices=[]):
        pfc = make_route_pfc(model, seed)
        opt = make_optimizer(model, pfc, c.base.train)
        rng = make_rng(seed, KEY["timing"])
        rows = []
        for _ in range(prm.timing_steps):
            mb = draw_batch(model, c.base.route, c.base.train, rng)
            t0 = time.perf_counter()
            r = alone_train_step(model, pfc, opt, mb, c.base.train.grad_clip)
            rows.append({"sec": time.perf_counter() - t0, "forward": r["t_forward"], "backward": r["t_backward"],
                         "T": r["T"], "T_full": mb.T})
    mean = lambda k: float(np.mean([r[k] for r in rows[1:] or rows]))        # the first step warms up
    return {"rows": rows, "sec_per_step": mean("sec"), "forward": mean("forward"), "backward": mean("backward"),
            "T": mean("T"), "T_full": mean("T_full"), "threads": torch.get_num_threads(), "n_z": model.cfg.n_z,
            "n_a": model.cfg.n_a}


# ---- all checks, criteria -------------------------------------------------------------------------------------------

def run_alone_checks(c: AloneConfig, prm: AloneCheckParams, seed: int, checks=CHECKS, log=print,
                     main_run: Path | None = None) -> dict:
    model, exit1 = build_alone_model(c, seed)
    out = {"exit1": exit1}
    fns = {"reads": check_reads, "lesion": check_lesion, "gradients": check_gradients, "timing": check_timing}
    for name in checks:
        t0 = time.perf_counter()
        if name == "main":
            if main_run is None:
                raise ValueError("the check 'main' needs the main network's run directory")
            out[name] = check_main(c, prm, seed, main_run)
        else:
            out[name] = fns[name](model, c, prm, seed)
        log(f"  seed {seed}: {name} done in {time.perf_counter() - t0:.0f} s")
    return out


def criteria(res: dict, prm: AloneCheckParams) -> dict:
    """Pass / fail of each criterion of one seed's results (module docstring)."""
    v = {}
    if "reads" in res:
        r = res["reads"]
        v["reads: the true list through the pipeline: every episode right"] = r["acc"] == 1.0
        v["reads: the answer term at its floor"] = r["at_floor"]
        v["reads: one step late: no episode right"] = r["late_right"] == 0
        v[f"reads: B0 from the last readout before the query >= {prm.b0_read_pass}"] = bool(
            r["b0_from_read"] is not None and r["b0_from_read"] >= prm.b0_read_pass)
    if "lesion" in res:
        les, ctl = res["lesion"]["lesioned"], res["lesion"]["intact"]
        v["lesion: the five readouts are exactly 0 on every query step"] = all(
            x == 0.0 for x in les["max_in_query"].values())
        v[f"lesion: the pointer does not move in the query (<= {prm.pointer_tol:g})"] = (
            les["max_moved_in_query"] <= prm.pointer_tol)
        v["lesion: X is read on the step after the show step"] = (les["x_shown"] > 0
                                                                 and les["x_read"] == les["x_shown"])
        v["lesion: outside the query the readouts are there (r never 0)"] = les["min_r_outside"] > 0
        v["lesion: control without the lesion: readouts not 0, the pointer moves"] = bool(
            ctl["max_in_query"]["x_rec"] > 0 and ctl["max_in_query"]["r"] > 0 and ctl["moved_frac"] > 0.5)
    if "gradients" in res:
        g = res["gradients"]
        v["gradients: GRU, R_p, R_r, U_y get a finite non-zero gradient"] = g["trained_all_nonzero"]
        v["gradients: the command and cue heads get none"] = g["untrained_all_none"]
        v["gradients: exit 1's P_r is frozen"] = g["exit1_frozen"]
        v["gradients: no other trained parameter"] = not g["other"]
    if "main" in res:
        m = res["main"]
        v["main: N_a 32 gives the same outcome on every episode as N_a 16"] = m["episodes_differ"] == 0
        v[f"main: under the lesion A1, A2, A3, A5, B2 <= {prm.lesioned_max}"] = m["lesioned_max"] <= prm.lesioned_max
    return v


# ---- overfit --------------------------------------------------------------------------------------------------------

def overfit_alone(model, c: AloneConfig, prm: AloneCheckParams, seed: int, log=print, log_every: int = 100) -> dict:
    """Train a fresh GRU PFC on the answers of one fixed batch (v3_m3_check.overfit_batch: overfit_per_rule episodes
    of every rule at L = overfit_L, delay 0, B0 one segment) for overfit_steps steps, noise and activity cost on, the
    optimizer of the training config's first phase. Returns the history and the summary."""
    pfc = make_route_pfc(model, seed)
    opt = make_optimizer(model, pfc, c.base.train)
    mb = overfit_batch(model, c.base, prm, seed)
    keys = ("total", "answer", "activity", "episode_acc", "answer_acc", "grad_norm")
    hist = {k: [] for k in keys}
    for i in range(prm.overfit_steps):
        r = alone_train_step(model, pfc, opt, mb, c.base.train.grad_clip)
        for k in keys:
            hist[k].append(r[k])
        if (i + 1) % log_every == 0 or i == 0:
            log(f"  seed {seed} step {i + 1:5d}  total {r['total']:.4f}  answer {r['answer']:.4f}  episode acc "
                f"{r['episode_acc']:.3f}  per answer {r['answer_acc']:.3f}  |grad| {r['grad_norm']:.3g}")
    acc = np.array(hist["episode_acc"])
    right = np.flatnonzero(acc == 1.0)
    tail = float(acc[-prm.overfit_tail:].mean())
    return {"history": hist, "n": mb.B, "T": alone_batch(mb).mb.T, "rules": [g.rule for g in mb.groups],
            "L": prm.overfit_L, "first_all_right": int(right[0]) + 1 if len(right) else None, "tail_acc": tail,
            "final": {k: hist[k][-1] for k in keys}, "pass": bool(tail >= prm.overfit_pass),
            "n_trained_params": int(sum(p.numel() for p in trained_params(model, pfc)))}
