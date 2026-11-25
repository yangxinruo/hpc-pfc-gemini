"""Recording a trained PFC on a fixed set of route episodes (v3.x direction 1; no training).

A record holds, for every step of every episode, PFC's state z_t, the input x_t it read at that step, and latent
variables of the task and of the scripted controller, all aligned to z_t:

    z_t = GRU(x_t, z_{t-1}) + sigma eps_t        x_t = PFC's reading of the state after step t - 1, and the token of
                                                 step t (model.pfc.GRUPFC.read: token, R_p x_perc, R_r x_rec, r, n,
                                                 a_0, v_in, v_out; 100 numbers for v3.3)

so a latent at index t describes the situation in which PFC computes z_t: the readouts of the state after step t - 1,
the token of step t, the scripted controller's label for step t (computed from that same state), and PFC's own
outputs at step t (command, cue, answer; functions of z_t). Under the lesion "pfc_alone" x_t is what PFC actually
reads (zeros in place of the HPC readouts on query steps), while the latents about HPC (read_slot, pos) say what HPC
holds at the pointer.

Two kinds of networks, each run with its own evaluation protocol:

    "main"   the network that drives HPC (v3-M3): every step of the episode with PFC's own choices; the scripted
             controller of each group follows them (DAgger-style, as tasks.route_train.run_eval) and labels every
             step, and its internal state is recorded (stage, landmarks reached, last landmark, held direction, ...)
    "alone"  the control PFC alone (ModelConfig.lesion "pfc_alone"): tasks.route_alone's protocol, the episode cut
             after its last scored step, no controller

The episodes (EpisodeSet) come from their own random stream (make_rng(seed, SET_KEY)) and are the same for every
checkpoint: routes, rules, k, d, X and the object vectors are identical across seeds and networks; only the markers
BEGIN / END / FLOOR (rows of the seed's fixed E) differ between seeds. The packing of episodes into rollouts depends
only on the set, so with the same noise_seed a checkpoint's record is reproducible.

Storage: one .npz per (network, set), z and x as float16 (the model's own noise is sigma = 0.05, float16 rounds at
about 5e-4), latents as small integers; steps of all episodes are concatenated, episode e owns the steps
ep["start"][e] .. ep["start"][e] + ep["T"][e] (its own steps from t = 0 on; padding is not stored).

v3-M4 networks (configs with a block "space": the PFC widened to B1, B3, B4, tasks.route_space_train) are "main"
networks; their sets may hold B1, B3, B4 episodes (tasks.route_space; delays: rule_delays), recorded with their
scripted controller (tasks.route_space_oracle; "visited": how many objects of the question PFC has read), their
answer heads (pred: the first head, pred2: B1's dy head) and their score (route_space.score). Rule indices are into
ALL_RULES = the six route rules, then B1, B3, B4 (records of v3-M3 networks only use the first six).

Per-episode fields (Record.ep): see EP_DOC. Per-step fields (Record.st): see ST_DOC.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.model.step import step
from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route import PHASES, REPLAY_RULES, RULES, RouteParams, n_answers
from hpcpfc_lab.tasks.route import score as route_score
from hpcpfc_lab.tasks.route_alone import LESION, alone_batch, alone_score
from hpcpfc_lab.tasks.route_episode import decode_cells
from hpcpfc_lab.tasks.route import make_route_batch
from hpcpfc_lab.tasks.route_mixed import merge_routes, rule_delays
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_rollout import RouteGroupOracles, answer_heads, only_items
from hpcpfc_lab.tasks.route_space import SPACE_RULES, TOKEN_DIM_SPACE, SpaceBatch, SpaceParams, make_space_batch
from hpcpfc_lab.tasks.route_space import n_answers as space_n_answers
from hpcpfc_lab.tasks.route_space import score as space_score
from hpcpfc_lab.tasks.route_space_oracle import SpaceOracle
from hpcpfc_lab.tasks.route_space_train import load_space_train_config, make_space_pfc
from hpcpfc_lab.tasks.route_train import (delay_of, load_route_train_config, make_route_pfc, n_delays, pack_groups,
                                          setup_exit1)
from hpcpfc_lab.tasks.seq import make_rng

SET_KEY = 50            # random stream of an episode set (route_train uses 40 - 42, route_ablate 43)
KINDS = ("main", "alone")
REGIONS = ("train", "test")
ALL_RULES = RULES + SPACE_RULES
STAGES = ("start", "on", "walk", "done")     # tasks.route_oracle START, ON, WALK, DONE

EP_DOC = {
    "rule": "index into ALL_RULES", "L": "objects on the route", "D": "delay steps (B0: site_gap x segments)",
    "delay_index": "index of the delay (B0: of the carried segments)", "region": "index into REGIONS",
    "k": "A3's k, else 0", "d": "B2's direction index, else -1", "x_slot": "slot of X (A2, B2), else -1",
    "answer_slot": "B2: slot of the answer; B0: slot on the stop site or -1; else -1", "far": "B2: answer not X's "
    "route neighbour", "n_study": "study steps", "t_query": "first query step", "t_act": "first step driven by "
    "PFC's command", "T_full": "the episode's full length (alone: the record is cut after the last scored step)",
    "T": "recorded steps", "start": "offset of the episode's first step in the step arrays",
    "tokens": "(n_ep, L_max + 2) item of each route slot (0 = BEGIN, L + 1 = END), -1 padding",
    "route": "(n_ep, L_max + 2, 2) site indices of the route, -1 padding",
    "E_route": "(n_ep, L_max + 2, N_s) the episode's embedding of each route slot, 0 padding",
    "me": "(n_ep, 2) cell the query starts on", "correct": "strict episode score (the network's own protocol)",
    "y_slot": "B3, B4: slot of Y, else -1", "disp": "(n_ep, 2) B1, B3: X - me; B4: X - Y (sites); else 0",
    "disp_y": "(n_ep, 2) B3: Y - me, else 0", "me_slot": "B1, B3: slot on the stop site, -1 empty; B4: L + 1; else -1",
    "shortcut": "B3, B4: a question the shortcut answers (route_space.SpaceBatch.shortcut)",
    "lenient": "replay rules: immediate repeats dropped (main only; alone: = correct)",
}
ST_DOC = {
    "ep": "episode index", "t": "step", "z": "(N, n_z) PFC state z_t", "x": "(N, d_in) PFC's input at step t",
    "phase": "index into tasks.route.PHASES", "perc_slot": "route slot of the item seen at step t - 1 (in x_t), -1 "
    "none", "n_seen": "study observations PFC has read by step t (seen at steps < t)", "read_slot": "route slot of "
    "the item HPC reads at the pointer after step t - 1 (blank < 0.5), -1 blank, -2 an item not on the route",
    "pos": "(N, 2) pointer cell after step t - 1", "cmd": "command executed at step t", "cue_slot": "route slot of "
    "the executed cue", "pred": "answer class given at step t", "pred_slot": "its route slot (-1 not on the route)",
    "lab_cmd": "controller's command for step t (main; -1 elsewhere)", "lab_cue_slot": "slot of the controller's cue "
    "where it uses one, else -1", "lab_answer_slot": "slot of the controller's answer, -1 none / not on route",
    "stage": "controller stage at step t (index into STAGES; -1 before t_act, for B0 and for alone)",
    "count": "controller: landmarks reached by walking", "last_slot": "controller: slot of the last landmark "
    "reached on track", "head": "controller: held move index while walking", "off": "controller: off track",
    "pending_slot": "controller (rejoin direct): slot of the next landmark read and not jumped onto",
    "scored": "the answer of this step is scored", "target_slot": "slot of the scored answer's target (-1 none / "
    "'nothing')", "target": "class of the scored answer's target (-1 where not scored or an extra answer)",
    "right": "scored and right", "pred2": "B1: the class given on the dy head, else -1",
    "target2": "B1: the dy target on the scored step, else -1",
    "visited": "B1, B3, B4 controller: objects of the question PFC has read (0 .. 2), -1 elsewhere",
}


# ---- episode sets ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EpisodeSet:
    """n episodes per (region, L, rule, delay index); A3's k in [1, min(L, k_max)] (k_max None: [1, L]).
    delay_indices: indices into each rule's delays (rule_delays); None: all of them (B1, B3 have four)."""

    name: str
    rules: tuple
    lengths: tuple
    delay_indices: tuple | None
    regions: tuple
    n: int
    items: str = "train"
    k_max: int | None = 6
    seed: int = 0

    def __post_init__(self):
        unknown = [r for r in self.rules if r not in ALL_RULES]
        if unknown:
            raise ValueError(f"set {self.name!r}: unknown rules {unknown}; the record supports {ALL_RULES}")
        if any(r not in REGIONS for r in self.regions):
            raise ValueError(f"set {self.name!r}: regions must be among {REGIONS}")
        if self.n < 1:
            raise ValueError(f"set {self.name!r}: n >= 1")

    @classmethod
    def from_dict(cls, name: str, d: dict) -> EpisodeSet:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("rules", "lengths", "delay_indices", "regions"):
            if kw.get(k) is not None:
                kw[k] = tuple(kw[k])
        return cls(name=name, **kw)

    def conditions(self) -> list[dict]:
        """The conditions in drawing order (region, L, rule), as tasks.route_train.eval_groups takes them."""
        k_range = None if self.k_max is None else (1, int(self.k_max))
        return [{"split": reg, "L": int(L), "rule": rule, "region": reg, "items": self.items, "k_range": k_range}
                for reg in self.regions for L in self.lengths for rule in self.rules]

    def wants(self, di: int) -> bool:
        return self.delay_indices is None or di in self.delay_indices


def draw_set(model, rp: RouteParams, es: EpisodeSet, batch_max: int, sp: SpaceParams | None = None) -> list[tuple]:
    """The set's episodes: [(condition index, delay index, RouteBatch or SpaceBatch, first episode id)] in drawing
    order. For the six route rules the draws are tasks.route_train.eval_groups' (same order, same random stream);
    B1, B3, B4 use make_space_batch with their own delays (rule_delays) and sp."""
    E_fixed = model.cortex.E.detach().cpu().numpy()
    rng = make_rng(es.seed, SET_KEY)
    out, first = [], 0
    for ci, c in enumerate(es.conditions()):
        rule = c["rule"]
        n_d = len(rule_delays(rule, rp, sp)) if rule in SPACE_RULES else n_delays(rp)
        for di in range(n_d):
            left = es.n if es.wants(di) else 0
            while left > 0:
                B = min(left, batch_max)
                if rule in SPACE_RULES:
                    if sp is None:
                        raise ValueError(f"set {es.name!r} has {rule}: pass the network's SpaceParams")
                    b = make_space_batch(rule, c["L"], rule_delays(rule, rp, sp)[di], B, rng, model.cfg.n_items, rp, sp,
                                         c["region"], c["items"], E_fixed)
                else:
                    b = make_route_batch(rule, c["L"], delay_of(rp, rule, di), B, rng, model.cfg.n_items, rp,
                                         c["region"], c["items"], E_fixed, c["k_range"])
                out.append((ci, di, b, first))
                first += b.B
                left -= b.B
    return out


# ---- networks -------------------------------------------------------------------------------------------------------

@dataclass
class Network:
    """A trained checkpoint, ready to run."""

    label: str
    run: str
    kind: str                # "main" or "alone"
    seed: int
    n_z: int
    step: int
    model: object
    pfc: object
    route: RouteParams
    controller: ControllerParams
    raw: dict
    space: SpaceParams | None = None     # v3-M4 networks: the B1, B3, B4 settings; None for v3-M3

    @property
    def token_dim(self) -> int | None:
        """The token width the batches are padded to (None: the route tasks' own)."""
        return TOKEN_DIM_SPACE if self.space is not None else None

    def untrained_pfc(self):
        """The GRU PFC with this run's initial weights (make_route_pfc / make_space_pfc with the run's seed; for a
        v3-M4 run these are not the weights it started training from, which were v3-M3's trained ones)."""
        state = torch.random.get_rng_state()
        try:
            if self.space is not None:
                return make_space_pfc(self.model, self.route, self.seed)
            return make_route_pfc(self.model, self.seed)
        finally:
            torch.random.set_rng_state(state)


def run_path(run) -> Path:
    p = Path(run).expanduser()
    return p if p.is_absolute() else runs_root() / "lab" / p


def build_network(raw: dict, seed: int, label: str, run: str = "") -> Network:
    """The model and PFC of a training config (tasks.route_train's format; with model.lesion "pfc_alone" the kind is
    "alone"; with a block "space" a v3-M4 network, tasks.route_space_train's format) with PFC's initial weights. The
    torch random state is left as it was."""
    space = "space" in raw
    c = load_space_train_config(raw) if space else load_route_train_config(raw)
    if c.model.lesion not in (None, "none", LESION):
        raise ValueError(f"{run or label}: lesion {c.model.lesion!r} is not supported")
    state = torch.random.get_rng_state()
    try:
        model = build_model(c.model, seed)
        if space:     # v3-M4 (scripts/v3_m4_train_diag.py): the checkpoint holds exit 1's weight
            pfc = make_space_pfc(model, c.route, seed)
            setup_exit1(model, c.exit1, seed, load=False)
        else:
            setup_exit1(model, c.exit1, seed)
            pfc = make_route_pfc(model, seed)
    finally:
        torch.random.set_rng_state(state)
    model.eval()
    pfc.eval()
    return Network(label=label, run=run, kind="alone" if c.model.lesion == LESION else "main", seed=int(seed),
                   n_z=c.model.n_z, step=0, model=model, pfc=pfc, route=c.route, controller=c.controller, raw=raw,
                   space=c.space if space else None)


def load_network(run, label: str | None = None, checkpoint: str = "final.pt") -> Network:
    """A finished run of scripts/v3_m3_train.py or scripts/v3_m4_train.py (kind "main") or scripts/v3_alone_train.py
    (kind "alone"), with the checkpoint's parameters loaded as the evaluations of those runs do."""
    path = run_path(run)
    meta = json.loads((path / "run_meta.json").read_text())
    net = build_network(copy.deepcopy(meta["config"]), int(meta["seed"]), label or path.name, path.name)
    ck = load_params(path / "checkpoints" / checkpoint, net.model, net.pfc)
    net.step = int(ck["step"])
    return net


class Capture:
    """A PFC that records the input it reads at each call (GRUPFC.read); its outputs are the wrapped PFC's."""

    def __init__(self, pfc):
        self.pfc = pfc
        self.n_neurons = getattr(pfc, "n_neurons", 0)
        self.x = None

    def __call__(self, st, inp):
        self.x = self.pfc.read(st, inp)
        return self.pfc(st, inp)


# ---- one rollout ----------------------------------------------------------------------------------------------------

@torch.no_grad()
def run_pack(model, pfc, mb, kind: str, cp: ControllerParams) -> dict:
    """Every step of the mixed batch mb (for "alone": already cut by tasks.route_alone.alone_batch) with PFC's own
    choices. Returns (T, B, ...) numpy arrays: z, x, pos, read (item read at the pointer, -1 blank), cmd, cue, pred
    (pred2: B1's second head), and for "main" the controller's labels and its internal state (route rules: stage,
    count, last, head, off, pending as items / move indices; B1, B3, B4: visited; -1 where it has none). The answers
    are read per answer head as tasks.route_rollout.rollout does."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    T, B = mb.T, mb.B
    n_cls = n_answers(mb.n_items)
    st = model.init_state(mb.start)
    go = RouteGroupOracles(mb, model, cp) if kind == "main" else None
    hard = torch.ones(B, dtype=torch.bool, device=dev) if kind == "alone" else None
    cap = Capture(pfc)
    E = None if mb.E is None else torch.as_tensor(mb.E, dtype=dt, device=dev)
    heads = answer_heads(mb)
    plain = only_items(heads)
    rec = {k: np.full((T, B), -1, dtype=np.int64) for k in
           ("read", "cmd", "cue", "pred", "pred2", "lab_cmd", "lab_cue", "lab_answer", "stage", "count", "last",
            "head", "off", "pending", "visited")}
    rec["pos"] = np.zeros((T, B, 2), dtype=np.int64)
    z = x = None
    thr = cp.blank_threshold
    for t in range(T):
        rec["pos"][t] = decode_cells(model, st.g)
        item = model.cortex.nearest(st.x_rec, E).cpu().numpy()
        rec["read"][t] = np.where(st.blank.cpu().numpy() < thr, item, -1)
        if go is not None:
            lab = go.label(t, st)
            used = lab.cue_used
            rec["lab_cmd"][t], rec["lab_answer"][t] = lab.cmd, lab.answer
            rec["lab_cue"][t] = np.where(used, lab.cue, -1)
            for sl, orc in zip(go.slices, go.oracles):
                g = orc.batch
                if g.rule == "B0" or not g.t_act <= t < g.T:
                    continue
                if isinstance(orc, SpaceOracle):
                    rec["visited"][t, sl] = orc.visited.sum(axis=1)
                    continue
                rec["stage"][t, sl], rec["count"][t, sl] = orc.stage, orc.count
                rec["last"][t, sl], rec["head"][t, sl] = orc.last, orc.head
                rec["off"][t, sl], rec["pending"][t, sl] = orc.off.astype(np.int64), orc.pending
        inp = mb.step_input(t, dt, dev)
        if hard is not None:
            inp = dataclasses.replace(inp, hard=hard)
        st, out = step(model, cap, st, inp)
        if go is not None:
            go.observe(t, out)
        if z is None:
            z = np.zeros((T, B, out.pfc.z.shape[-1]), dtype=np.float32)
            x = np.zeros((T, B, cap.x.shape[-1]), dtype=np.float32)
        z[t], x[t] = out.pfc.z.cpu().numpy(), cap.x.cpu().numpy()
        rec["cmd"][t] = out.cmd.argmax(dim=-1).cpu().numpy()
        rec["cue"][t] = out.cue.argmax(dim=-1).cpu().numpy()
        if plain:
            y = out.pfc.y[:, :n_cls]
            rec["pred"][t] = torch.where((y != 0).any(dim=-1), y.argmax(dim=-1), -1).cpu().numpy()
        else:                           # each episode's answer within its own class block(s), as rollout()
            for lo, hi, rows, col in heads:
                part = out.pfc.y[:, lo:hi]
                got = torch.where((part != 0).any(dim=-1), part.argmax(dim=-1) + lo, -1).cpu().numpy()
                rec["pred" if col == 0 else "pred2"][t, rows] = got[rows]
    rec["z"], rec["x"] = z, x
    return rec


def main_scoring(mb, cmd: np.ndarray, pred: np.ndarray, pred2: np.ndarray | None = None) -> dict:
    """The main network's scored steps (tasks.route.score's events; route_space.score's for B1, B3, B4) per group:
    scored (T, B), target and target2 (T, B) classes (-1 for an answer beyond the target list, and target2 outside
    B1), correct / lenient (B,)."""
    T, B = cmd.shape
    scored = np.zeros((T, B), dtype=bool)
    target = np.full((T, B), -1, dtype=np.int64)
    target2 = np.full((T, B), -1, dtype=np.int64)
    correct = np.zeros(B, dtype=bool)
    lenient = np.zeros(B, dtype=bool)
    pred2 = np.full_like(pred, -1) if pred2 is None else pred2
    for g, sl in zip(mb.groups, mb.slices):
        if isinstance(g, SpaceBatch):
            sc = space_score(g, cmd[:g.T, sl], np.stack([pred[:g.T, sl], pred2[:g.T, sl]], axis=-1))
            correct[sl] = lenient[sl] = sc["episode_correct"]
            for i, b in enumerate(range(sl.start, sl.stop)):
                at = sc["answer_step"][i]
                if at >= 0:
                    scored[at, b] = True
                    target[at, b], target2[at, b] = g.answers[i, 0], g.answers[i, 1]
            continue
        sc = route_score(g, cmd[:g.T, sl], pred[:g.T, sl])
        correct[sl], lenient[sl] = sc["episode_correct"], sc["lenient_correct"]
        t0 = g.t_act
        for i, b in enumerate(range(sl.start, sl.stop)):
            want = g.answers[i, :g.n_ans[i]]
            if g.rule in REPLAY_RULES:
                steps = t0 + 1 + np.flatnonzero(cmd[t0:g.T - 1, b] == JUMP)
                scored[steps, b] = True
                n = min(len(steps), len(want))
                target[steps[:n], b] = want[:n]
            else:
                stops = np.flatnonzero(cmd[t0:g.T, b] == STAY)
                if len(stops):
                    scored[t0 + stops[0], b] = True
                    target[t0 + stops[0], b] = want[0]
    return {"scored": scored, "target": target, "target2": target2, "correct": correct, "lenient": lenient}


# ---- a record -------------------------------------------------------------------------------------------------------

@dataclass
class Record:
    """Per-episode arrays ep (EP_DOC) and per-step arrays st (ST_DOC) of one network on one episode set."""

    meta: dict
    ep: dict
    st: dict

    @property
    def n_ep(self) -> int:
        return len(self.ep["T"])

    @property
    def N(self) -> int:
        return len(self.st["ep"])

    def per_step(self, name: str) -> np.ndarray:
        """A per-episode field broadcast to the steps."""
        return self.ep[name][self.st["ep"]]

    def rule_of_step(self) -> np.ndarray:
        return np.asarray(ALL_RULES)[self.per_step("rule")]

    def steps_of(self, e: int) -> slice:
        s = int(self.ep["start"][e])
        return slice(s, s + int(self.ep["T"][e]))

    def save(self, path) -> Path:
        path = Path(path)
        np.savez(path, **{f"ep__{k}": v for k, v in self.ep.items()}, **{f"st__{k}": v for k, v in self.st.items()})
        path.with_suffix(".json").write_text(json.dumps(self.meta, indent=1))
        return path

    @classmethod
    def load(cls, path) -> Record:
        path = Path(path)
        with np.load(path) as f:
            ep = {k[4:]: f[k] for k in f.files if k.startswith("ep__")}
            st = {k[4:]: f[k] for k in f.files if k.startswith("st__")}
        return cls(meta=json.loads(path.with_suffix(".json").read_text()), ep=ep, st=st)


def _slot_lut(tokens: np.ndarray, n_cls: int) -> np.ndarray:
    """(n_cls + 1,) item class -> route slot, -2 for an item not on the route; index -1 (no item) -> -1."""
    lut = np.full(n_cls + 1, -2, dtype=np.int64)
    lut[tokens] = np.arange(len(tokens))
    lut[-1] = -1
    return lut


def record_set(net: Network, es: EpisodeSet, noise_seed: int, batch_max: int = 128, log=None) -> Record:
    """Run net on every episode of the set (its own protocol, module docstring) and collect the record."""
    model = net.model
    rp, cp = net.route, net.controller
    E_fixed = model.cortex.E.detach().cpu().numpy()
    n_cls = n_answers(model.cfg.n_items)
    n_all = n_cls if net.space is None else space_n_answers(model.cfg.n_items, rp)
    floor = n_cls - 1
    groups = draw_set(model, rp, es, batch_max, net.space)
    conds = es.conditions()
    n_ep = sum(g[2].B for g in groups)
    L_max = max(es.lengths)
    n_slot = L_max + 2
    ep_rows, st_rows = [None] * n_ep, [None] * n_ep
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(noise_seed))
        for pi, pack in enumerate(pack_groups(groups, batch_max)):
            mb = merge_routes([g[2] for g in pack], E_fixed, net.token_dim)
            if net.kind == "alone":
                ab = alone_batch(mb)
                mb = ab.mb
            rec = run_pack(model, net.pfc, mb, net.kind, cp)
            if net.kind == "alone":
                sc = alone_score(rec["pred"], ab)
                scored, target, live = ab.scored, ab.target, ab.live & mb.valid
                target2 = np.full_like(target, -1)
                correct = lenient = sc["episode_correct"]
            else:
                sc = main_scoring(mb, rec["cmd"], rec["pred"], rec["pred2"])
                scored, target, target2, live = sc["scored"], sc["target"], sc["target2"], mb.valid
                correct, lenient = sc["correct"], sc["lenient"]
            for (ci, di, g, first), sl in zip(pack, mb.slices):
                E_ep = g.E if g.E is not None else np.broadcast_to(E_fixed, (g.B,) + E_fixed.shape)
                for i in range(g.B):
                    b = sl.start + i
                    e = first + i
                    T_b = int(live[:, b].sum())
                    if not live[:T_b, b].all():
                        raise RuntimeError("the recorded steps of an episode are not contiguous from t = 0")
                    tok = g.tokens[i]
                    lut = _slot_lut(tok, n_all)
                    slot = lambda a: lut[np.asarray(a)[:T_b, b]]
                    tt = np.arange(T_b)
                    obs = mb.obs[:T_b, b]
                    prev_obs = np.concatenate([[-1], obs[:-1]])
                    seen = (obs >= 0) & (tt < g.n_study)
                    n_seen = np.concatenate([[0], np.cumsum(seen)[:-1]])
                    phase = np.where(tt < g.n_study, 0, np.where(tt < g.t_query, 1, 2))
                    tgt = target[:T_b, b]
                    tgt_slot = lut[tgt]
                    tgt_slot[tgt == floor] = -1
                    pad = lambda a, fill: np.concatenate([a, np.full((n_slot - len(a),) + a.shape[1:], fill,
                                                                     dtype=a.dtype)])
                    space = isinstance(g, SpaceBatch)
                    ep_rows[e] = {
                        "rule": ALL_RULES.index(g.rule), "L": g.L, "D": g.D, "delay_index": di,
                        "region": REGIONS.index(conds[ci]["region"]), "k": 0 if space else int(g.k[i]),
                        "d": -1 if space else int(g.d[i]), "x_slot": int(g.x_slot[i]),
                        "answer_slot": -1 if space else int(g.answer_slot[i]), "far": False if space else bool(g.far[i]),
                        "y_slot": int(g.y_slot[i]) if space else -1,
                        "disp": g.disp[i] if space else np.zeros(2, dtype=np.int64),
                        "disp_y": g.disp_y[i] if space else np.zeros(2, dtype=np.int64),
                        "me_slot": int(g.me_slot[i]) if space else -1,
                        "shortcut": bool(g.shortcut[i]) if space else False,
                        "n_study": g.n_study, "t_query": g.t_query, "t_act": g.t_act, "T_full": g.T, "T": T_b,
                        "tokens": pad(tok.astype(np.int64), -1), "route": pad(g.route[i].astype(np.int64), -1),
                        "E_route": pad(np.asarray(E_ep[i][tok], dtype=np.float32), 0.0), "me": g.me[i],
                        "correct": bool(correct[b]), "lenient": bool(lenient[b]),
                    }
                    lab_answer = rec["lab_answer"][:T_b, b]
                    las = lut[lab_answer]
                    las[lab_answer == floor] = -1
                    st_rows[e] = {
                        "t": tt, "z": rec["z"][:T_b, b], "x": rec["x"][:T_b, b], "phase": phase,
                        "perc_slot": lut[prev_obs], "n_seen": n_seen, "read_slot": slot(rec["read"]),
                        "pos": rec["pos"][:T_b, b], "cmd": rec["cmd"][:T_b, b], "cue_slot": slot(rec["cue"]),
                        "pred": rec["pred"][:T_b, b], "pred_slot": np.maximum(slot(rec["pred"]), -1),
                        "lab_cmd": rec["lab_cmd"][:T_b, b], "lab_cue_slot": slot(rec["lab_cue"]),
                        "lab_answer_slot": np.maximum(las, -1), "stage": rec["stage"][:T_b, b],
                        "count": rec["count"][:T_b, b], "last_slot": slot(rec["last"]),
                        "head": rec["head"][:T_b, b], "off": rec["off"][:T_b, b] > 0,
                        "pending_slot": slot(rec["pending"]), "scored": scored[:T_b, b], "target": tgt,
                        "target_slot": np.maximum(tgt_slot, -1),
                        "right": scored[:T_b, b] & (rec["pred"][:T_b, b] == tgt)
                        & ((target2[:T_b, b] < 0) | (rec["pred2"][:T_b, b] == target2[:T_b, b])),
                        "pred2": rec["pred2"][:T_b, b], "target2": target2[:T_b, b], "visited": rec["visited"][:T_b, b],
                    }
            if log is not None:
                log(f"  pack {pi}: {mb.B} episodes, {mb.T} steps")
    return _assemble(net, es, noise_seed, batch_max, ep_rows, st_rows)


ST_DTYPES = {"t": np.int16, "z": np.float16, "x": np.float16, "phase": np.int8, "perc_slot": np.int8,
             "n_seen": np.int8, "read_slot": np.int8, "pos": np.int8, "cmd": np.int8, "cue_slot": np.int8,
             "pred": np.int16, "pred_slot": np.int8, "lab_cmd": np.int8, "lab_cue_slot": np.int8,
             "lab_answer_slot": np.int8, "stage": np.int8, "count": np.int8, "last_slot": np.int8, "head": np.int8,
             "off": bool, "pending_slot": np.int8, "scored": bool, "target": np.int16, "target_slot": np.int8,
             "right": bool, "pred2": np.int16, "target2": np.int16, "visited": np.int8}
EP_DTYPES = {"rule": np.int8, "L": np.int8, "D": np.int16, "delay_index": np.int8, "region": np.int8, "k": np.int8,
             "d": np.int8, "x_slot": np.int8, "answer_slot": np.int8, "far": bool, "n_study": np.int16,
             "t_query": np.int16, "t_act": np.int16, "T_full": np.int16, "T": np.int32, "tokens": np.int16,
             "route": np.int8, "E_route": np.float16, "me": np.int16, "correct": bool, "lenient": bool,
             "y_slot": np.int8, "disp": np.int8, "disp_y": np.int8, "me_slot": np.int8, "shortcut": bool}


def _assemble(net: Network, es: EpisodeSet, noise_seed: int, batch_max: int, ep_rows: list, st_rows: list) -> Record:
    if any(r is None for r in ep_rows):
        raise RuntimeError("some episodes of the set were not recorded")
    ep = {k: np.asarray([r[k] for r in ep_rows]).astype(EP_DTYPES[k]) for k in ep_rows[0]}
    ep["start"] = np.concatenate([[0], np.cumsum(ep["T"])[:-1]]).astype(np.int64)
    st = {"ep": np.concatenate([np.full(r["t"].shape[0], e, dtype=np.int32) for e, r in enumerate(st_rows)])}
    for k in st_rows[0]:
        st[k] = np.concatenate([r[k] for r in st_rows]).astype(ST_DTYPES[k])
    meta = {"label": net.label, "run": net.run, "kind": net.kind, "seed": net.seed, "n_z": net.n_z, "step": net.step,
            "noise_sigma": net.model.cfg.noise_sigma, "set": dataclasses.asdict(es), "noise_seed": int(noise_seed),
            "batch_max": int(batch_max), "rules": list(ALL_RULES), "phases": list(PHASES), "regions": list(REGIONS),
            "stages": list(STAGES), "n_items": net.model.cfg.n_items, "d_in": int(st["x"].shape[1]),
            "x_blocks": x_blocks(net.model.cfg, int(st["x"].shape[1])), "ep_doc": EP_DOC, "st_doc": ST_DOC,
            "n_ep": len(ep_rows), "N": int(len(st["ep"]))}
    return Record(meta=meta, ep=ep, st=st)


def x_blocks(cfg, d_in: int) -> dict:
    """Column ranges of PFC's input x (model.pfc.GRUPFC.read with the slot memory and landmark headings)."""
    blocks, lo = {}, 0
    for name, n in (("token", d_in - 2 * cfg.d_read - cfg.d_r - cfg.n_hpc_scalars), ("x_perc", cfg.d_read),
                    ("x_rec", cfg.d_read), ("r", cfg.d_r), ("n", 1), ("blank", 1), ("v_in", 2), ("v_out", 2)):
        blocks[name] = [lo, lo + n]
        lo += n
    if lo != d_in:
        raise ValueError(f"input blocks add up to {lo}, x has {d_in} columns")
    return blocks


# ---- running a GRU on the recorded inputs ---------------------------------------------------------------------------

@torch.no_grad()
def replay_gru(pfc, rec: Record, noise_sigma: float, noise_seed: int, episodes=None, batch: int = 512) -> np.ndarray:
    """(N, n_z) float32: PFC's GRU driven by the recorded inputs x of each episode from z_0 = 0, with noise
    noise_sigma (the model's own is rec.meta["noise_sigma"]). With an untrained PFC this is the control "a network
    with the same inputs and no training". episodes: the episodes to run (None: all); other steps are NaN."""
    dt = next(pfc.parameters()).dtype
    eps = np.arange(rec.n_ep) if episodes is None else np.asarray(episodes)
    out = np.full((rec.N, pfc.cfg.n_z), np.nan, dtype=np.float32)
    gen = torch.Generator().manual_seed(int(noise_seed))
    x_all = rec.st["x"]
    for lo in range(0, len(eps), batch):
        part = eps[lo:lo + batch]
        Ts = rec.ep["T"][part]
        T = int(Ts.max())
        xs = np.zeros((T, len(part), x_all.shape[1]), dtype=np.float32)
        for j, e in enumerate(part):
            xs[:Ts[j], j] = x_all[rec.steps_of(e)]
        xs = torch.as_tensor(xs, dtype=dt)
        z = torch.zeros(len(part), pfc.cfg.n_z, dtype=dt)
        zs = np.zeros((T, len(part), pfc.cfg.n_z), dtype=np.float32)
        for t in range(T):
            z = pfc.gru(xs[t], z)
            if noise_sigma > 0:
                z = z + noise_sigma * torch.randn(z.shape, generator=gen, dtype=dt)
            zs[t] = z.numpy()
        for j, e in enumerate(part):
            out[rec.steps_of(e)] = zs[:Ts[j], j]
    return out


@torch.no_grad()
def gru_residual(pfc, rec: Record) -> np.ndarray:
    """(N, n_z): z_t - GRU(x_t, z_{t-1}) with the recorded z_{t-1} (z_{-1} = 0). With the network's own weights this
    is its noise, sigma eps_t (up to float16 rounding)."""
    dt = next(pfc.parameters()).dtype
    z = torch.as_tensor(rec.st["z"].astype(np.float32), dtype=dt)
    x = torch.as_tensor(rec.st["x"].astype(np.float32), dtype=dt)
    prev = torch.zeros_like(z)
    first = rec.st["t"] == 0
    prev[~torch.as_tensor(first)] = z[torch.as_tensor(np.flatnonzero(~first) - 1)]
    return (z - pfc.gru(x, prev)).numpy()


UNTRAINED_NOISE_KEY = 11     # noise stream of the untrained control


def untrained_z(rec: Record, net: Network | None = None) -> np.ndarray:
    """The control "same inputs, no training": the record's network's GRU with its initial weights, driven by the
    recorded inputs x, with the model's noise sigma (its own noise stream). net: the loaded network (None: loaded
    from rec.meta["run"])."""
    if net is None:
        net = load_network(rec.meta["run"], rec.meta["label"])
    return replay_gru(net.untrained_pfc(), rec, float(rec.meta["noise_sigma"]), UNTRAINED_NOISE_KEY)


# ---- the analysis config --------------------------------------------------------------------------------------------

def load_analysis_config(path) -> dict:
    """configs/v3/analysis.json: {"networks": {label: run}, "sets": {name: EpisodeSet fields}, "noise_seed",
    "batch_max", ...}. Returns the raw dict with "sets" turned into EpisodeSets (key "set_objs")."""
    raw = json.loads(Path(path).read_text())
    raw["set_objs"] = {name: EpisodeSet.from_dict(name, d) for name, d in raw["sets"].items() if not name.startswith("_")}
    return raw


def record_path(record_dir, label: str, set_name: str) -> Path:
    return Path(record_dir) / f"{label}__{set_name}.npz"
