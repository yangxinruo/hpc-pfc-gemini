"""v3.4-M0 checks without training on the route tasks (model spec v3.4 section 10, checks C and D).

    controller  D   the scripted controllers in PFC's place through the complete step(): the six route tasks on every
                    condition of v3-M1's ceiling (rule, L, delay, region, item set; the same random stream, so the
                    same 82 944 episodes), and B1, B3, B4 on every condition of v3-M4's ceiling (180 224 episodes).
                    Expected: every episode right. Also checked: the controller never needs more steps than the task
                    gives, never leaves its track or loses a walk; the study leaves the route's headings and items on
                    the landmarks; B1, B3, B4: the pointer is on "me", X (, Y) when PFC reads r there, and how far h
                    there is from the lattice point's h (0 with an exact jump; the fields layer's default lands 0.07
                    cells off)
    readouts    C   what PFC reads, step by step, fields layer against slot layer on the same episodes and the same
                    commands: the slot model runs the scripted controller, the fields models are given the commands
                    and cues it executed (open loop; with jump_decode "stored" the pointers are then at the same
                    places to rounding, with "centres" up to 0.07 cells apart). Every state after the study is put
                    in a bin by the pointer's distance to the nearest landmark of its route.

Every arm (model.v34_m0_check.Arm) sees the same episodes: a batch is drawn once from the first model (they share the
embedding E of the seed) and run on each.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import load_json
from hpcpfc_lab.model.mec import N_COMMANDS
from hpcpfc_lab.model.pfc import StubPFC, onehot_logits
from hpcpfc_lab.model.step import step
from hpcpfc_lab.model.v3_m0_check import codes_at
from hpcpfc_lab.model.v34_m0_check import Arm, load_arms, mem_read
from hpcpfc_lab.tasks.route import RULES, RouteBatch, RouteParams, n_answers, oracle_steps, route_headings, score
from hpcpfc_lab.tasks.route_oracle import ControllerParams, RouteOracle, RouteOraclePFC
from hpcpfc_lab.tasks.route_space import ORACLE_STEPS, SPACE_RULES, SpaceParams
from hpcpfc_lab.tasks.route_train import lattice_h
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.v3_m1_check import KEY, batch_for, conditions, controller_stats
from hpcpfc_lab.tasks.v3_m4_ceiling import CeilingParams, collect

TRACED = ("g", "x_rec", "r", "n", "blank", "v_in", "v_out")
SUMS = ("n", "blank_ref", "blank", "d_blank", "flip", "own_ref", "own", "n_cos", "cos_x", "n_both", "item_diff",
        "d_n", "d_v", "d_r")
MAXES = ("d_blank", "d_n", "d_v", "d_r", "d_g")


@dataclass(frozen=True)
class V34TaskParams:
    """n_per_condition: episodes per (rule, L, delay, region, item set) of the six route tasks (v3-M1's 64).
    control: the arm whose commands check C replays (the slot model). readout_arms: the arms compared with it.
    controller_arms: the arms the scripted controller runs on (the control included). n_bins: distance bins of check
    C, 0 .. n_bins - 2 cells and "further". blank_threshold: the READ rule's. tol_heading: allowed error of the
    headings read on the landmarks after the study. space_*: v3-M4's ceiling sizes (tasks.v3_m4_ceiling.CeilingParams);
    h_tol: its allowed |h - h of the lattice point| at a visit."""

    n_per_condition: int = 64
    control: str = "v3.3"
    readout_arms: tuple = ("v3.4 stored", "v3.4")
    controller_arms: tuple = ("v3.3", "v3.4")
    space_arms: tuple = ("v3.3", "v3.4", "v3.4 stored")
    n_bins: int = 6
    blank_threshold: float = 0.5
    tol_heading: float = 0.01
    space_train_lengths: tuple = (2, 3, 4, 6, 8)
    space_eval_lengths: tuple = (2, 3, 4, 6, 8, 12)
    space_n_train: int = 2048
    space_n_eval: int = 512
    space_batch_max: int = 512
    h_tol: float = 1e-9

    @classmethod
    def from_dict(cls, d: dict) -> V34TaskParams:
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if not k.startswith("_")}
        return cls(**kw)


def load_v34_tasks_config(path) -> tuple[list[Arm], RouteParams, SpaceParams, ControllerParams, V34TaskParams,
                                         list[int], dict]:
    raw = load_json(path)
    return (load_arms(raw, str(path)), RouteParams.from_dict(raw.get("route", {})),
            SpaceParams.from_dict(raw.get("space", {})), ControllerParams.from_dict(raw.get("controller", {})),
            V34TaskParams.from_dict(raw.get("v34_tasks", {})), [int(s) for s in raw["seeds"]], raw)


# ---- running an episode batch and keeping what PFC reads -------------------------------------------------------------

@torch.no_grad()
def trace(model, pfc, batch: RouteBatch) -> SimpleNamespace:
    """tasks.route_episode.run, also keeping what PFC reads after every step: g, x_rec, r, n, blank, v_in, v_out as
    (T, B, .) tensors; cmd, cue, pred (T, B) arrays; pos (T, B, 2) the pointer's nearest lattice point; final state."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    st = model.init_state(batch.start)
    T, B = batch.T, batch.B
    n_cls = n_answers(batch.n_items)
    cmd, cue, pred = np.full((T, B), -1), np.full((T, B), -1), np.full((T, B), -1)
    pos = np.zeros((T, B, 2), dtype=np.int64)
    kept = {k: [] for k in TRACED}
    observe = getattr(pfc, "observe", None)
    for t in range(T):
        st, out = step(model, pfc, st, batch.step_input(t, dt, dev))
        if observe is not None:
            observe(t, out)
        cmd[t] = out.cmd.argmax(dim=-1).cpu().numpy()
        cue[t] = out.cue.argmax(dim=-1).cpu().numpy()
        pos[t] = model.mec.lattice.unflatten(model.mec.decode(st.g))
        if out.y is not None:
            y = out.y[:, :n_cls]
            pred[t] = torch.where((y != 0).any(dim=-1), y.argmax(dim=-1), -1).cpu().numpy()
        for k in TRACED:
            kept[k].append(getattr(st, k))
    return SimpleNamespace(cmd=cmd, cue=cue, pred=pred, pos=pos, final=st, **{k: torch.stack(v) for k, v in kept.items()})


def replay_pfc(model, cmd: np.ndarray, cue: np.ndarray) -> StubPFC:
    """A controller that gives the recorded commands and cues (T, B) again, whatever it reads."""
    dt = model.cfg.torch_dtype
    return StubPFC(onehot_logits(torch.as_tensor(cmd), N_COMMANDS, dtype=dt),
                   onehot_logits(torch.as_tensor(cue), model.cortex.n_vocab, dtype=dt))


@torch.no_grad()
def study_ok(model, b: RouteBatch, final, tol: float) -> dict:
    """What the study left in the memory, read at the exact position of every landmark of the route (nothing is
    written after the study): its item, its entry and departure heading (the route's, to `tol`), and no departure
    heading on END. For either CA1 layer."""
    cells = b.prm.cells(b.route)                                   # (B, L + 2, 2)
    v_in, v_out = route_headings(b.route)
    dt = model.cfg.torch_dtype
    E = b.E_tensor(dt, model.cortex.E.device)
    err, items, end_out = 0.0, True, 0.0
    for l in range(b.L + 2):
        rd = mem_read(model, final.mem, codes_at(model, cells[:, l])[1])
        err = max(err, float((rd.v_in - torch.as_tensor(v_in[:, l], dtype=dt)).abs().max()),
                  float((rd.v_out - torch.as_tensor(v_out[:, l], dtype=dt)).abs().max()))
        items &= bool((model.cortex.nearest(rd.x_rec, E).numpy() == b.tokens[:, l]).all())
        if l == b.L + 1:
            end_out = float(rd.v_out.abs().max())
    return {"headings_ok": err < tol, "heading_err": err, "items_ok": items, "end_has_no_departure": end_out < tol}


# ---- check C: the readouts, bin by bin --------------------------------------------------------------------------------

class ReadoutStats:
    """Sums and maxima of the differences between two traces of the same episodes (ref: the slot model; got: a fields
    model on the same commands), over the states after the study, per distance bin; the study's states apart."""

    def __init__(self, n_bins: int, blank_threshold: float):
        self.n_bins, self.thr = n_bins, blank_threshold
        self.sums = {k: np.zeros(n_bins + 1) for k in SUMS}          # the last entry: the study phase
        self.maxes = {k: np.zeros(n_bins + 1) for k in MAXES}

    def add(self, model, b: RouteBatch, ref: SimpleNamespace, got: SimpleNamespace) -> None:
        nb = self.n_bins
        lm = b.prm.cells(b.route)                                             # (B, L + 2, 2) landmark cells
        d = np.linalg.norm(ref.pos[:, :, None, :] - lm[None], axis=-1)        # (T, B, L + 2)
        near = d.argmin(axis=-1)
        bins = np.minimum(np.rint(d.min(axis=-1)), nb - 1).astype(np.int64)
        bins[:b.n_study] = nb                                                 # the study: its own bin
        dt = model.cfg.torch_dtype
        E = b.E_tensor(dt, model.cortex.E.device)
        E = model.cortex.E.unsqueeze(0).expand(b.B, -1, -1) if E is None else E
        own = E[torch.arange(b.B)[None], torch.as_tensor(b.tokens[np.arange(b.B)[None], near])]   # (T, B, N_s)
        thr = self.thr
        num = lambda x: x.detach().cpu().numpy()
        blank_r, blank_g = num(ref.blank), num(got.blank)
        norm_r, norm_g = ref.x_rec.norm(dim=-1), got.x_rec.norm(dim=-1)
        both = num((norm_r > 0.05) & (norm_g > 0.05))
        cos = num((ref.x_rec * got.x_rec).sum(-1) / (norm_r * norm_g + 1e-12))
        read = (blank_r < thr) & (blank_g < thr)
        flat = lambda x: torch.flatten(x, 0, 1)
        item_r = num(model.cortex.nearest(flat(ref.x_rec), flat(E.unsqueeze(0).expand(b.T, -1, -1, -1)))).reshape(b.T, b.B)
        item_g = num(model.cortex.nearest(flat(got.x_rec), flat(E.unsqueeze(0).expand(b.T, -1, -1, -1)))).reshape(b.T, b.B)
        vals = {"n": np.ones_like(blank_r), "blank_ref": blank_r, "blank": blank_g, "d_blank": np.abs(blank_g - blank_r),
                "flip": ((blank_r < thr) != (blank_g < thr)).astype(float),
                "own_ref": num((ref.x_rec * own).sum(-1)), "own": num((got.x_rec * own).sum(-1)),
                "n_cos": both.astype(float), "cos_x": np.where(both, cos, 0.0),
                "n_both": read.astype(float), "item_diff": (read & (item_r != item_g)).astype(float),
                "d_n": np.abs(num(got.n - ref.n)),
                "d_v": num(torch.maximum((got.v_in - ref.v_in).abs().amax(-1), (got.v_out - ref.v_out).abs().amax(-1))),
                "d_r": num((got.r - ref.r).norm(dim=-1) / (ref.r.norm(dim=-1) + 1e-12)),
                "d_g": num((got.g - ref.g).norm(dim=-1))}
        idx = bins.ravel()
        for k in SUMS:
            self.sums[k] += np.bincount(idx, weights=vals[k].ravel(), minlength=nb + 1)
        for k in MAXES:
            np.maximum.at(self.maxes[k], idx, vals[k].ravel())

    def rows(self) -> list[dict]:
        out = []
        for i in range(self.n_bins + 1):
            s = {k: v[i] for k, v in self.sums.items()}
            n = max(s["n"], 1.0)
            label = "study" if i == self.n_bins else (f">={i}" if i == self.n_bins - 1 else str(i))
            out.append({"distance": label, "n_states": int(s["n"]), "blank_slots": s["blank_ref"] / n,
                        "blank_fields": s["blank"] / n, "own_slots": s["own_ref"] / n, "own_fields": s["own"] / n,
                        "d_blank_mean": s["d_blank"] / n, "d_blank_max": float(self.maxes["d_blank"][i]),
                        "flip_frac": s["flip"] / n,
                        "x_rec_cos_mean": s["cos_x"] / s["n_cos"] if s["n_cos"] else None,
                        "item_diff_frac": s["item_diff"] / s["n_both"] if s["n_both"] else None,
                        "n_both_read": int(s["n_both"]), "d_n_mean": s["d_n"] / n,
                        "d_n_max": float(self.maxes["d_n"][i]), "d_heading_mean": s["d_v"] / n,
                        "d_heading_max": float(self.maxes["d_v"][i]), "d_r_rel_mean": s["d_r"] / n,
                        "d_r_rel_max": float(self.maxes["d_r"][i]), "d_g_max": float(self.maxes["d_g"][i])})
        return out


# ---- checks D and C on the six route tasks ---------------------------------------------------------------------------

def run_routes(models: dict, rp: RouteParams, cp: ControllerParams, prm: V34TaskParams, seed: int, log=None) -> dict:
    """The six route tasks on every condition of v3-M1's ceiling. models: arm name -> HPCModel of this seed. Returns
    {"controller": rows per (arm, condition), "readouts": {arm: rows per distance bin}}."""
    first = next(iter(models.values()))
    ctl = [a for a in prm.controller_arms if a in models]
    cmp_arms = [a for a in prm.readout_arms if a in models and prm.control in models]
    stats = {a: ReadoutStats(prm.n_bins, prm.blank_threshold) for a in cmp_arms}
    rows = []
    for ki, rule in enumerate(RULES):
        for L, delay, ri, region, ii, items in conditions(rp, rule):
            rng = make_rng(seed, KEY["ceiling"], ki, L, delay, ri, ii)            # v3-M1's stream
            b = batch_for(first, rp, rule, L, delay, prm.n_per_condition, rng, region, items)
            traces = {}
            for name in ctl:
                model = models[name]
                orc = RouteOracle(b, model, cp)
                tr = trace(model, RouteOraclePFC(model, orc), b)
                sc = score(b, tr.cmd, tr.pred)
                traces[name] = tr
                rows.append({"arm": name, "rule": rule, "L": L, "delay": delay, "region": region, "items": items,
                             "n": b.B, "episode_acc": sc["episode_acc"], "lenient_acc": sc["lenient_acc"],
                             "n_wrong": int((~sc["episode_correct"]).sum()),
                             "oracle_steps": oracle_steps(rule, L, rp, b.cols), **controller_stats(orc),
                             **study_ok(model, b, tr.final, prm.tol_heading)})
            for name in cmp_arms:
                ref = traces[prm.control]
                stats[name].add(models[name], b, ref, trace(models[name], replay_pfc(models[name], ref.cmd, ref.cue), b))
        if log is not None:
            done = [r for r in rows if r["rule"] == rule]
            log(f"    seed {seed} {rule}: " + ", ".join(
                f"{a} {sum(r['n'] - r['n_wrong'] for r in done if r['arm'] == a)} / "
                f"{sum(r['n'] for r in done if r['arm'] == a)}" for a in ctl))
    return {"controller": rows, "readouts": {a: s.rows() for a, s in stats.items()}}


# ---- check D on B1, B3, B4 --------------------------------------------------------------------------------------------

def run_space(models: dict, rp: RouteParams, sp: SpaceParams, cp: ControllerParams, prm: V34TaskParams, seed: int,
              log=None) -> list[dict]:
    """B1, B3, B4 on every condition of v3-M4's ceiling (its collect step and its random stream), per arm."""
    cprm = CeilingParams(train_lengths=prm.space_train_lengths, eval_lengths=prm.space_eval_lengths,
                         n_train=prm.space_n_train, n_eval=prm.space_n_eval, batch_max=prm.space_batch_max,
                         h_tol=prm.h_tol)
    sets = [("pool", "train", cprm.train_lengths, cprm.n_train)] + [("eval", region, cprm.eval_lengths, cprm.n_eval)
                                                                   for region in rp.regions]
    rows = []
    for name in prm.space_arms:
        if name not in models:
            continue
        model = models[name]
        H = lattice_h(model)
        for rule in SPACE_RULES:
            for which, region, lengths, n in sets:
                chk = collect(model, H, rp, sp, cp, rule, lengths, region, n, seed, which, cprm)["check"]
                rows.append({"arm": name, "rule": rule, "set": which, "region": region, "n": chk["n"],
                             "correct": chk["correct"], "cells_right": chk["cells_right"], "h_dev": chk["h_dev"],
                             "steps_min": chk["steps"][0], "steps_max": chk["steps"][1],
                             "oracle_steps": ORACLE_STEPS[rule]})
            if log is not None:
                done = [r for r in rows if r["arm"] == name and r["rule"] == rule]
                log(f"    seed {seed} {rule} {name}: {sum(r['correct'] for r in done)} / {sum(r['n'] for r in done)} "
                    f"right, pointer on the visits {sum(r['cells_right'] for r in done)}, h dev "
                    f"{max(r['h_dev'] for r in done):.1e}")
    return rows


def run_tasks(arms: list[Arm], rp: RouteParams, sp: SpaceParams, cp: ControllerParams, prm: V34TaskParams, seed: int,
              parts=("routes", "space"), log=None) -> dict:
    models = {a.name: build_model(a.cfg, seed) for a in arms}
    out = {}
    if "routes" in parts:
        out.update(run_routes(models, rp, cp, prm, seed, log))
    if "space" in parts:
        out["space"] = run_space(models, rp, sp, cp, prm, seed, log)
    return out


def evaluate(res: dict, arm: str, prm: V34TaskParams) -> dict[str, bool]:
    """Check D's criteria for one arm and seed (check C is reported, not judged)."""
    v = {}
    rows = [r for r in res.get("controller", []) if r["arm"] == arm]
    if rows:
        v["D six route tasks: every episode right"] = all(r["n_wrong"] == 0 for r in rows)
        v["D steps <= the task's query length, never off track or lost"] = all(
            r["steps_max"] <= r["oracle_steps"] and r["unfinished"] == 0 and r["n_off"] == 0 and r["n_lost"] == 0
            and r["n_stuck"] == 0 for r in rows)
        v["D the study leaves the route's items and headings on the landmarks"] = all(
            r["headings_ok"] and r["items_ok"] and r["end_has_no_departure"] for r in rows)
    rows = [r for r in res.get("space", []) if r["arm"] == arm]
    if rows:
        v["D B1, B3, B4: every episode right, in the controller's 2 or 3 steps"] = all(
            r["correct"] == r["n"] and r["steps_min"] == r["steps_max"] == r["oracle_steps"] for r in rows)
        v["D B1, B3, B4: the pointer is on me, X, Y when PFC reads r"] = all(r["cells_right"] == r["n"] for r in rows)
    return v
