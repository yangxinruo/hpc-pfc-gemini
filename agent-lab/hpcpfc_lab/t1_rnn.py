"""T1 first form with a trained PFC: "from where you are, go k steps in direction d; what is there?"
(docs/decisions.md, 2026-10-03, "训练的 PFC 怎样发指令、怎样训练"; the hand-set ceiling is
t1_handset_check).

World (one per seed): T0's scaffold settings, an item vocabulary of K random +-1 patterns and one room
(track / snake route). An environment is a placement of L distinct vocabulary items at the room's
route positions (t1_task.sample_placements); every trial has its own environment. HPC: pfc.bridge.

A trial (horizon T walk steps, the same for every k):
    t = 0        MEC at the exact grid state of the start; PFC receives cue + readback of CA1 there
    t = 1..T     PFC's velocity logits -> an action (teacher forcing: the correct one; closed loop:
                 PFC's argmax) -> HPC moves -> PFC receives cue + readback at the new address
    answer       logits from the state after the last readback
Correct actions: d for steps 1..k, stay afterwards, so PFC must count k itself. After step k HPC sits
at the destination and the readback shows its item. Mode retrieve, nothing in LEC (x = 0, e = -s_hat).
Cue (held for the whole trial): one-hot of d (2 in 1D, 4 in 2D) and k / k_scale.
Address readback (task.address_readback, off by default): PFC also receives MEC's grid code g_t at every readback,
full rank, appended to the cue (the cell's input weights act on it directly, at the normal learning rate). It is the
matched control of the I-query condition (t1_query), whose memory returns the address of the slot it read.

Training (supervised, teacher forcing): loss = mean cross-entropy of the velocity over all T steps
+ answer_weight * cross-entropy of the answer. Training environments: a fresh placement for every
trial (n_train_envs = None) or a fixed pool; validation and test use their own placements (separate
random streams), so every test environment is new to PFC.
Rooms (rooms.train_region, off by default; hpcpfc_lab.rooms): every training batch in a room of the training region
(a new one per batch, or one of a fixed pool), validation in rooms of the training and the test region (logged as
"val" and "val_test"); off, every trial is in the config's room. Evaluation over rooms: hpcpfc_lab.t1_rooms.

Evaluation conditions (test set; each one change from "closed"):
    teacher        HPC driven by the correct actions
    closed         HPC driven by PFC's own actions (argmax), exact path integration
    cut_readback   closed, PFC receives zeros instead of the CA1 output (every step, t = 0 included)
    cut_address    closed, PFC receives zeros instead of the address readback (only with task.address_readback)
    cut_velocity   closed, HPC ignores PFC's velocity (MEC stays at the start)
    q = ...        closed, imagined-velocity noise ("velocity" model) on every step PFC moves
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hpcpfc_lab.hpc.config import HPCConfig, config_from_dict
from hpcpfc_lab.hpc.grid import GridCode
from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.hpc.routes import unit_moves
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import random_patterns
from hpcpfc_lab.pfc.bridge import HPCBatch, Room, action_moves, ca1_tensor, move_index, stay_action
from hpcpfc_lab.pfc.rnn import PFCParams, PFCRNN
from hpcpfc_lab.rooms import RoomSchedule, RoomsParams, quick_eval_sets, validation_sets
from hpcpfc_lab.t1_handset_check import p_zero_displacement
from hpcpfc_lab.t1_task import T1Params, T1Queries, sample_placements, sample_queries

# "check": draws of no-training checks (t1_seek_check); adding it left the other streams unchanged
# (SeedSequence.spawn gives child i the same seed whatever the number of children). "rooms": the room of every
# training batch, "eval_rooms": the validation / test rooms (hpcpfc_lab.rooms); added the same way.
STREAMS = ("train", "val", "test", "noise", "torch", "check", "rooms", "eval_rooms")


# --- configuration -------------------------------------------------------------------------------

@dataclass(frozen=True)
class TaskParams:
    """n_items: vocabulary size K; k_scale: the cue gives k / k_scale (None: the largest training k);
    horizon: walk steps per trial (None: the largest k of training and test); address_readback: PFC also receives
    the grid code of HPC's current address at every readback (t1_rnn: MEC's state; t1_query: the address of the slot
    read), see the module docstring."""

    n_items: int = 256
    k_scale: float | None = None
    horizon: int | None = None
    address_readback: bool = False


@dataclass(frozen=True)
class SplitParams:
    """train_k: training step counts (None: t1.k_values, which are the test step counts);
    n_train_envs: None for a fresh placement per training trial, else a fixed pool of that size;
    n_val_envs / n_test_envs: placements of the validation / test sets (trial j uses env j mod n)."""

    train_k: tuple[int, ...] | None = None
    n_train_envs: int | None = None
    n_val_envs: int = 50
    n_test_envs: int = 200

    def __post_init__(self):
        if self.train_k is not None:
            object.__setattr__(self, "train_k", tuple(int(k) for k in self.train_k))


@dataclass(frozen=True)
class TrainParams:
    """n_per_k: training trials per k in a batch; eval_every / checkpoint_every: in optimizer steps;
    n_val_per_k: validation trials per k; torch_threads: torch.set_num_threads.

    Learning rate of the weights acting on the CA1 output directly (PFCRNN.readback_params: a learned V,
    or the cell's input weights on z with the full readback; their fan-in is 2 Ns), see readback_lr:
        lr_readback          an explicit value; overrides the rule
        lr_readback_fan_in   the rule lr * lr_readback_fan_in / fan_in (docs/decisions.md, 2026-10-03):
                             with Adam every weight moves by about lr per step, so a step changes the
                             input drive by about lr * fan_in; the rule makes these weights move like
                             weights of fan-in lr_readback_fan_in
        both None            lr, like every other weight
    """

    n_steps: int = 5000
    n_per_k: int = 16
    lr: float = 1e-3
    lr_readback: float | None = None
    lr_readback_fan_in: float | None = None
    grad_clip: float = 1.0
    answer_weight: float = 1.0
    eval_every: int = 250
    checkpoint_every: int = 1000
    n_val_per_k: int = 32
    torch_threads: int = 4


@dataclass(frozen=True)
class EvalParams:
    velocity_q: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)

    def __post_init__(self):
        object.__setattr__(self, "velocity_q", tuple(float(q) for q in self.velocity_q))


@dataclass(frozen=True)
class CheckParams:
    """No-training bridge check (t1_rnn_check): n_envs placements, tol for s_hat, noise level q."""

    n_envs: int = 20
    tol: float = 1e-9
    noise_q: float = 0.05


@dataclass(frozen=True)
class T1RNNConfig:
    hpc: HPCConfig
    t1: T1Params
    task: TaskParams = TaskParams()
    pfc: PFCParams = PFCParams()
    split: SplitParams = SplitParams()
    train: TrainParams = TrainParams()
    eval: EvalParams = EvalParams()
    check: CheckParams = CheckParams()
    rooms: RoomsParams = RoomsParams()
    seeds: tuple[int, ...] = (0,)

    @property
    def train_k(self) -> tuple[int, ...]:
        return self.split.train_k or self.t1.k_values

    @property
    def test_k(self) -> tuple[int, ...]:
        return self.t1.k_values

    @property
    def k_scale(self) -> float:
        return float(self.task.k_scale or max(self.train_k))

    @property
    def lr_readback(self) -> float:
        """Learning rate of the weights acting on the CA1 output (fan-in 2 Ns), see TrainParams."""
        return readback_lr(self.train, 2 * self.hpc.n_sensory)

    @property
    def horizon(self) -> int:
        h = self.task.horizon or max(self.train_k + self.test_k)
        if h < max(self.train_k + self.test_k):
            raise ValueError(f"horizon {h} is shorter than the largest k")
        return int(h)


def readback_lr(tp: TrainParams, fan_in: int) -> float:
    """lr_readback if given, else lr * lr_readback_fan_in / fan_in if given, else lr."""
    if tp.lr_readback is not None:
        return float(tp.lr_readback)
    if tp.lr_readback_fan_in is not None:
        return tp.lr * tp.lr_readback_fan_in / fan_in
    return tp.lr


SECTIONS = {"hpc": None, "t1": T1Params, "task": TaskParams, "pfc": PFCParams, "split": SplitParams,
            "train": TrainParams, "eval": EvalParams, "check": CheckParams}
# The rooms section (hpcpfc_lab.rooms) is honoured by this module's and t1_query's training only, so the tasks built on
# SECTIONS (t1_seek, t1_cue) do not accept it.
RNN_SECTIONS = {**SECTIONS, "rooms": RoomsParams}


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def apply_overrides(raw: dict, overrides: list[str], sections: dict = RNN_SECTIONS) -> dict:
    """Apply "section.key=value" overrides (value parsed as JSON, else a string) to a raw config."""
    raw = json.loads(json.dumps(raw))
    for item in overrides or []:
        key, _, value = item.partition("=")
        sec, _, name = key.partition(".")
        if not name or sec not in sections:
            raise ValueError(f"override must be section.key=value with a known section, got {item!r}")
        try:
            val = json.loads(value)
        except json.JSONDecodeError:
            val = value
        raw.setdefault(sec, {})[name] = val
    return raw


def config_from_raw(raw: dict, source: str = "config", sections: dict = RNN_SECTIONS,
                    config_cls: type = None) -> T1RNNConfig:
    """Build the config from raw JSON data; sections / config_cls: those of another task built on this one
    (t1_seek)."""
    config_cls = config_cls or T1RNNConfig
    unknown = {k for k in raw if not k.startswith("_")} - set(sections) - {"seeds"}
    if unknown:
        raise ValueError(f"unknown top-level keys in {source}: {sorted(unknown)}")
    cfg = config_from_dict(raw["hpc"], source=f"{source}: hpc")
    if cfg.n_sensory is None:
        raise ValueError(f"{source}: hpc.n_sensory is required")
    parts = {}
    for sec, cls in sections.items():
        if cls is None or sec not in raw:
            continue
        d = _strip(raw[sec])
        bad = set(d) - {f.name for f in fields(cls)}
        if bad:
            raise ValueError(f"unknown keys in {source}: {sec}: {sorted(bad)}")
        parts[sec] = cls(**d)
    conf = config_cls(hpc=cfg, seeds=tuple(int(s) for s in raw.get("seeds", [0])), **parts)
    if conf.task.n_items < conf.t1.box(cfg.dim).n_positions:
        raise ValueError("the vocabulary must have at least as many items as the room has positions")
    for name in ("train_region", "test_region"):
        region = getattr(conf.rooms, name)
        if region is not None and len(region) != cfg.dim:
            raise ValueError(f"{source}: rooms.{name} needs one entry per axis (dim {cfg.dim}), got {region}")
    conf.horizon  # validates
    return conf


def load_t1_rnn_config(path: str | Path, overrides: list[str] | None = None) -> tuple[T1RNNConfig, dict]:
    """Read {"hpc", "t1", "task", "pfc", "split", "train", "eval", "check", "seeds"}; returns (config, raw)."""
    raw = apply_overrides(json.loads(Path(path).read_text()), overrides or [])
    return config_from_raw(raw, str(path)), raw


# --- world and batches ---------------------------------------------------------------------------

@dataclass
class World:
    """Everything fixed for one seed: scaffold, vocabulary, room, and the seeds of the random streams."""

    conf: T1RNNConfig
    seed: int
    room: Room
    vocab: np.ndarray                                       # (Ns, K)
    streams: dict[str, np.random.SeedSequence] = field(repr=False)

    @property
    def dim(self) -> int:
        return self.conf.hpc.dim

    @property
    def n_moves(self) -> int:
        return len(unit_moves(self.dim).reshape(-1, self.dim))

    @property
    def n_actions(self) -> int:
        return len(action_moves(self.dim))

    @property
    def n_grid(self) -> int:
        return self.room.grid.n_grid

    @property
    def n_task_cue(self) -> int:
        """The question: d's one-hot and k / k_scale (T1Batch.cue)."""
        return self.n_moves + 1

    @property
    def n_cue(self) -> int:
        """The cell's cue: the question, plus the address readback (n_grid) when it is on."""
        return self.n_task_cue + (self.n_grid if self.conf.task.address_readback else 0)

    @property
    def n_ca1(self) -> int:
        return 2 * self.vocab.shape[0]

    def rng(self, stream: str) -> np.random.Generator:
        """A fresh generator for one stream (the same draws every time it is created)."""
        return np.random.default_rng(self.streams[stream])


def build_world(conf: T1RNNConfig, seed: int) -> World:
    """Random draws (default_rng(seed)): W_pg and its mask, then the vocabulary. The other streams
    (train / val / test placements and queries, noise, torch init) are children of SeedSequence(seed)."""
    cfg = conf.hpc
    rng = np.random.default_rng(seed)
    grid = GridCode(cfg.periods, cfg.dim)
    sc = Scaffold.from_config(cfg, rng)
    sc.train_hebbian(grid.all_positions())
    vocab = random_patterns(cfg.n_sensory, conf.task.n_items, rng)
    room = Room.build(sc, conf.t1.box(cfg.dim))
    streams = dict(zip(STREAMS, np.random.SeedSequence(seed).spawn(len(STREAMS))))
    return World(conf, seed, room, vocab, streams)


@dataclass
class T1Batch:
    queries: T1Queries
    env_items: np.ndarray      # (n, L) vocabulary id at each route position of trial j's environment
    answer_item: np.ndarray    # (n,) vocabulary id at the destination
    start_item: np.ndarray     # (n,) vocabulary id at the start
    dir_idx: np.ndarray        # (n,) action index of d
    targets: np.ndarray        # (T, n) correct action at each step
    cue: torch.Tensor          # (n, n_cue)

    def __len__(self) -> int:
        return len(self.answer_item)


def make_batch(world: World, k_values, n_per_k: int, rng: np.random.Generator,
               env_pool: np.ndarray | None = None, pick: str = "random") -> T1Batch:
    """n_per_k queries per k (t1_task.sample_queries), each in its own environment: a fresh placement
    (env_pool None) or one from env_pool, chosen at random (pick "random") or trial j -> env j mod n
    (pick "cycle"). Draw order: queries, then placements / picks."""
    conf, room = world.conf, world.room
    q = sample_queries(room.box, k_values, n_per_k, rng)
    n = len(q)
    if env_pool is None:
        env_items = sample_placements(n, room.n_positions, conf.task.n_items, rng)
    elif pick == "cycle":
        env_items = env_pool[np.arange(n) % len(env_pool)]
    else:
        env_items = env_pool[rng.integers(0, len(env_pool), size=n)]
    rows = np.arange(n)
    dir_idx = move_index(q.direction, world.dim)
    T = conf.horizon
    targets = np.where(np.arange(T)[:, None] < q.k[None, :], dir_idx[None, :], stay_action(world.dim))
    cue = np.zeros((n, world.n_task_cue), dtype=np.float32)
    cue[rows, dir_idx] = 1.0
    cue[:, -1] = q.k / conf.k_scale
    return T1Batch(q, env_items, env_items[rows, q.answer], env_items[rows, q.start_idx], dir_idx,
                   targets, torch.from_numpy(cue))


def env_pool(world: World, stream: str, n_envs: int) -> np.ndarray:
    """A fixed set of placements from one stream (drawn before anything else of that stream)."""
    return sample_placements(n_envs, world.room.n_positions, world.conf.task.n_items, world.rng(stream))


def eval_batch(world: World, stream: str, n_envs: int, k_values, n_per_k: int) -> T1Batch:
    """Validation / test set: n_envs placements, then the queries (trial j in env j mod n_envs)."""
    rng = world.rng(stream)
    pool = sample_placements(n_envs, world.room.n_positions, world.conf.task.n_items, rng)
    return make_batch(world, k_values, n_per_k, rng, pool, pick="cycle")


# --- policies and the rollout --------------------------------------------------------------------

class ScriptedT1:
    """A hand-written policy with PFCRNN's interface (no training), to check the rollout and the bridge:
    v = d (read from the cue) for k steps, then stay; answer = the matched filter argmax_i <vocab_i, s_hat>
    over the vocabulary (the ideal decoder of the hand-set PFC with the full readback). State: steps
    taken and the last s_hat."""

    def __init__(self, vocab: np.ndarray, n_moves: int, k_scale: float):
        self.vocab = torch.from_numpy(vocab.astype(np.float32))
        self.ns = vocab.shape[0]
        self.n_moves = n_moves
        self.k_scale = k_scale

    def init_state(self, n: int) -> dict:
        return {"t": -1, "s": None, "cue": None}

    def step(self, h: dict, cue: torch.Tensor, z: torch.Tensor) -> dict:
        return {"t": h["t"] + 1, "s": z[:, :self.ns], "cue": cue}

    def velocity_logits(self, h: dict) -> torch.Tensor:
        cue = h["cue"]
        d = cue[:, :self.n_moves].argmax(dim=1)
        k = torch.round(cue[:, self.n_moves] * self.k_scale).long()
        a = torch.where(h["t"] < k, d, torch.full_like(d, self.n_moves))
        return 10.0 * F.one_hot(a, self.n_moves + 1).float()

    def answer_logits(self, h: dict) -> torch.Tensor:
        return h["s"] @ self.vocab


def rollout(policy, world: World, batch: T1Batch, mode: str = "teacher", noise: NoiseModel | None = None,
            rng: np.random.Generator | None = None, cut_readback: bool = False, cut_velocity: bool = False,
            record: bool = False, cut_address: bool = False) -> dict:
    """Run every trial of the batch through PFC -> HPC -> PFC (see the module docstring). With
    task.address_readback the cell's cue at each readback is [cue; g_t] (g_t: MEC's grid code; zeros with cut_address).

    Returns velocity_logits (T, n, n_actions) and answer_logits (n, K) as tensors (with gradients when
    the policy has them), and numpy arrays: actions (T, n) chosen by PFC (argmax; in teacher mode
    these are not sent to HPC), sent (T, n) the actions HPC received, final_flat (n,), final_route_idx
    (n,), and with record: path_flat (T + 1, n) and s_hat_overlap (T + 1, n) = <s_hat, answer item> / Ns.
    """
    if mode not in ("teacher", "closed"):
        raise ValueError(f"mode must be 'teacher' or 'closed', got {mode!r}")
    n, T = len(batch), world.conf.horizon
    stay = stay_action(world.dim)
    hpc = HPCBatch(world.room, world.vocab, batch.env_items, noise, rng)
    out = hpc.reset(batch.queries.start)

    def readback(o):
        return torch.zeros(n, world.n_ca1) if cut_readback else ca1_tensor(o["out"])

    def cue():
        if not world.conf.task.address_readback:
            return batch.cue
        g = torch.zeros(n, world.n_grid) if cut_address else torch.from_numpy(hpc.g.T.astype(np.float32))
        return torch.cat([batch.cue, g], dim=1)

    path, overlap = [], []
    ans_pat = world.vocab[:, batch.answer_item] if record else None
    if record:
        path.append(hpc.address())
        overlap.append(np.einsum("ij,ij->j", out["s_hat"], ans_pat) / hpc.n_sensory)
    h = policy.step(policy.init_state(n), cue(), readback(out))
    v_logits, actions, sent = [], np.empty((T, n), dtype=np.int64), np.empty((T, n), dtype=np.int64)
    for t in range(T):
        lv = policy.velocity_logits(h)
        v_logits.append(lv)
        actions[t] = lv.detach().argmax(dim=1).numpy()
        a = batch.targets[t] if mode == "teacher" else actions[t]
        sent[t] = np.full(n, stay) if cut_velocity else a
        out = hpc.step(sent[t])
        if record:
            path.append(hpc.address())
            overlap.append(np.einsum("ij,ij->j", out["s_hat"], ans_pat) / hpc.n_sensory)
        h = policy.step(h, cue(), readback(out))
    res = {"velocity_logits": torch.stack(v_logits), "answer_logits": policy.answer_logits(h),
           "actions": actions, "sent": sent, "final_flat": hpc.address(), "final_route_idx": hpc.route_index()}
    if record:
        res.update(path_flat=np.stack(path), s_hat_overlap=np.stack(overlap))
    return res


def losses(res: dict, batch: T1Batch, answer_weight: float) -> dict[str, torch.Tensor]:
    vl = res["velocity_logits"]
    loss_v = F.cross_entropy(vl.reshape(-1, vl.shape[-1]), torch.from_numpy(batch.targets).reshape(-1))
    loss_a = F.cross_entropy(res["answer_logits"], torch.from_numpy(batch.answer_item))
    return {"velocity": loss_v, "answer": loss_a, "total": loss_v + answer_weight * loss_a}


def trial_metrics(world: World, batch: T1Batch, res: dict) -> dict[str, np.ndarray]:
    """Per-trial outcomes.
        answer         PFC's answer (vocabulary id)
        correct        answer == the item at the destination
        addr_ok        the final address is the destination
        step_acc       fraction of steps whose chosen action is the correct one
        n_toward       steps PFC chose d; n_other: steps it chose a move other than d (and not stay)
        count_err      n_toward - k (the counting error when n_other == 0)
        final_item     the item bound at the final address (-1 outside the room)
    """
    q = batch.queries
    answer = res["answer_logits"].detach().argmax(dim=1).numpy()
    acts = res["actions"]
    stay = stay_action(world.dim)
    n_toward = np.sum(acts == batch.dir_idx[None], axis=0)
    n_other = np.sum((acts != batch.dir_idx[None]) & (acts != stay), axis=0)
    rows = np.arange(len(batch))
    ri = res["final_route_idx"]
    final_item = np.where(ri >= 0, batch.env_items[rows, np.maximum(ri, 0)], -1)
    return {"answer": answer, "correct": answer == batch.answer_item,
            "addr_ok": res["final_flat"] == world.room.grid.flatten(q.dest),
            "step_acc": np.mean(acts == batch.targets, axis=0), "n_toward": n_toward, "n_other": n_other,
            "count_err": n_toward - q.k, "final_item": final_item}


def summarize(world: World, batch: T1Batch, m: dict, q_noise: float | None = None) -> dict:
    """Per-k and overall summary of trial_metrics."""
    k = batch.queries.k

    def row(sel):
        ok = m["addr_ok"][sel]
        clean = m["n_other"][sel] == 0
        ce = m["count_err"][sel][clean]
        r = {"n": int(sel.sum()), "acc": float(m["correct"][sel].mean()), "addr_ok": float(ok.mean()),
             "acc_given_addr_ok": float(m["correct"][sel][ok].mean()) if ok.any() else None,
             "acc_given_addr_wrong": float(m["correct"][sel][~ok].mean()) if (~ok).any() else None,
             "answer_is_final_item": float(np.mean(m["answer"][sel] == m["final_item"][sel])),
             "answer_is_start_item": float(np.mean(m["answer"][sel] == batch.start_item[sel])),
             "step_acc": float(m["step_acc"][sel].mean()), "frac_other_moves": float(1 - clean.mean()),
             "count_err_hist": {int(v): int(c) for v, c in zip(*np.unique(ce, return_counts=True))}}
        return r

    by_k = []
    for kk in np.unique(k):
        r = {"k": int(kk), **row(k == kk)}
        if q_noise is not None:
            r["p_zero"] = p_zero_displacement(int(kk), q_noise, world.dim)
        by_k.append(r)
    return {"overall": row(np.ones(len(k), dtype=bool)), "by_k": by_k}


# --- training ------------------------------------------------------------------------------------

def make_model(world: World, prm: PFCParams) -> PFCRNN:
    torch.manual_seed(int(world.streams["torch"].generate_state(1)[0]))
    return PFCRNN(prm, world.n_cue, world.n_ca1, world.n_actions, world.conf.task.n_items)


@torch.no_grad()
def quick_eval(model, world: World, batch: T1Batch) -> dict:
    """Teacher-forced and closed-loop accuracy on a batch (exact path integration)."""
    out = {}
    for mode in ("teacher", "closed"):
        res = rollout(model, world, batch, mode)
        m = trial_metrics(world, batch, res)
        out[mode] = {"acc": float(m["correct"].mean()), "addr_ok": float(m["addr_ok"].mean()),
                     "step_acc": float(m["step_acc"].mean())}
        if mode == "teacher":
            out[mode]["loss"] = {k: float(v) for k, v in losses(res, batch, world.conf.train.answer_weight).items()}
    return out


def _save(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(world: World, run_dir: Path, log=print) -> PFCRNN:
    """Supervised training with teacher forcing. Resumes from run_dir/checkpoint.pt if it exists.
    Writes train_log.jsonl (one line per evaluation) and checkpoint.pt."""
    conf, tp = world.conf, world.conf.train
    torch.set_num_threads(tp.torch_threads)
    model = make_model(world, conf.pfc)
    rb = model.readback_params()
    rest = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in rb)]
    groups = [{"params": rest}] + ([{"params": rb, "lr": readback_lr(tp, model.n_ca1)}] if rb else [])
    opt = torch.optim.Adam(groups, lr=tp.lr)
    rng = world.rng("train")
    pool = None
    if conf.split.n_train_envs is not None:
        pool = sample_placements(conf.split.n_train_envs, world.room.n_positions, conf.task.n_items, rng)
    rooms, val = training_rooms(world)
    ckpt, log_path = run_dir / "checkpoint.pt", run_dir / "train_log.jsonl"
    start, entries = 0, []
    if ckpt.exists():
        state = torch.load(ckpt, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if rooms is not None:
            rooms.rng.bit_generator.state = state["rooms_rng"]
        start = state["step"]
        entries = [e for e in (json.loads(l) for l in log_path.read_text().splitlines()) if e["step"] <= start]
        log(f"resumed from step {start}")
    log_path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    run = {"velocity": 0.0, "answer": 0.0, "step_acc": 0.0, "acc": 0.0, "n": 0}
    t0 = time.time()
    for step in range(start, tp.n_steps):
        w = world if rooms is None else rooms.next_world()
        batch = make_batch(w, conf.train_k, tp.n_per_k, rng, pool)
        res = rollout(model, w, batch, "teacher")
        ls = losses(res, batch, tp.answer_weight)
        opt.zero_grad()
        ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tp.grad_clip)
        opt.step()
        m = trial_metrics(w, batch, res)
        run["velocity"] += ls["velocity"].item()
        run["answer"] += ls["answer"].item()
        run["step_acc"] += float(m["step_acc"].mean())
        run["acc"] += float(m["correct"].mean())
        run["n"] += 1
        done = step + 1
        if done % tp.eval_every == 0 or done == tp.n_steps:
            n = max(run.pop("n"), 1)
            entry = {"step": done, "time": time.time() - t0, "train": {k: v / n for k, v in run.items()},
                     **validate(quick_eval, model, world, val)}
            entries.append(entry)
            with log_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            log(f"step {done:6d}  loss v {entry['train']['velocity']:.4f} a {entry['train']['answer']:.4f}  "
                f"train acc {entry['train']['acc']:.3f}  val teacher {entry['val']['teacher']['acc']:.3f}  "
                f"val closed {entry['val']['closed']['acc']:.3f} (addr {entry['val']['closed']['addr_ok']:.3f})"
                f"{val_test_note(entry)}  {entry['time']:.0f} s")
            run = {"velocity": 0.0, "answer": 0.0, "step_acc": 0.0, "acc": 0.0, "n": 0}
        if done % tp.checkpoint_every == 0 or done == tp.n_steps:
            _save(ckpt, {"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                         "torch_rng": torch.get_rng_state(), "step": done,
                         **({} if rooms is None else {"rooms_rng": rooms.rng.bit_generator.state})})
    return model


def training_rooms(world: World) -> tuple[RoomSchedule | None, object]:
    """(room schedule, validation set) of a training run: (None, the validation batch in the world's room) with rooms
    off; with rooms on, the schedule and {"val": [(world, batch)] per training-region room, "val_test": [...] per
    test-region room}, n_val_per_k // n_val_rooms queries per k in each room."""
    conf, tp = world.conf, world.conf.train
    if not conf.rooms.on:
        return None, eval_batch(world, "val", conf.split.n_val_envs, conf.test_k, tp.n_val_per_k)
    per_k = max(1, tp.n_val_per_k // conf.rooms.n_val_rooms)
    return RoomSchedule(world), validation_sets(
        world, lambda w: eval_batch(w, "val", conf.split.n_val_envs, conf.test_k, per_k))


def validate(quick_eval, model, world: World, val) -> dict:
    """{"val": ...} (rooms off) or {"val": ..., "val_test": ...} (averaged over the rooms of each region)."""
    if isinstance(val, dict):
        return quick_eval_sets(quick_eval, model, val)
    return {"val": quick_eval(model, world, val)}


def val_test_note(entry: dict) -> str:
    """Log suffix with the test-region validation (rooms on)."""
    if "val_test" not in entry:
        return ""
    vt = entry["val_test"]
    return f"  test region teacher {vt['teacher']['acc']:.3f} closed {vt['closed']['acc']:.3f}"


# --- final evaluation ----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(policy, world: World, record_k: int | None = None) -> tuple[dict, dict]:
    """All evaluation conditions on the test set. Returns (summary, arrays)."""
    conf = world.conf
    test = eval_batch(world, "test", conf.split.n_test_envs, conf.test_k, conf.t1.n_per_k)
    noise_seeds = world.rng("noise").integers(0, 2**63 - 1, size=len(conf.eval.velocity_q))
    conds = [("teacher", {"mode": "teacher"}), ("closed", {"mode": "closed", "record": True}),
             ("cut_readback", {"mode": "closed", "cut_readback": True}),
             ("cut_velocity", {"mode": "closed", "cut_velocity": True})]
    if conf.task.address_readback:
        conds.append(("cut_address", {"mode": "closed", "cut_address": True}))
    conds += [(f"q={q:g}", {"mode": "closed", "noise": NoiseModel("velocity", q), "rng": np.random.default_rng(s)})
              for q, s in zip(conf.eval.velocity_q, noise_seeds)]
    q = test.queries
    arrays = {"test/k": q.k, "test/start": q.start, "test/direction": q.direction,
              "test/answer_item": test.answer_item, "test/start_item": test.start_item}
    summary = {"n_test": len(test), "chance": 1.0 / world.room.n_positions, "conditions": []}
    for name, kw in conds:
        res = rollout(policy, world, test, **kw)
        m = trial_metrics(world, test, res)
        qn = kw["noise"].level if "noise" in kw else None
        summary["conditions"].append({"name": name, "q": qn, **summarize(world, test, m, qn)})
        arrays[f"{name}/correct"] = m["correct"]
        arrays[f"{name}/addr_ok"] = m["addr_ok"]
        arrays[f"{name}/count_err"] = m["count_err"]
        arrays[f"{name}/n_other"] = m["n_other"]
        if name == "closed":
            arrays["closed/actions"] = res["actions"].astype(np.int8)
            arrays["closed/path_flat"] = res["path_flat"]
            arrays["closed/s_hat_overlap"] = res["s_hat_overlap"].astype(np.float32)
    return summary, arrays


def config_dict(conf: T1RNNConfig, sections: dict = RNN_SECTIONS) -> dict:
    """The resolved configuration (defaults filled in) as plain JSON data."""
    d = {sec: asdict(getattr(conf, sec)) for sec in sections}
    d["seeds"] = list(conf.seeds)
    d["resolved"] = {"train_k": list(conf.train_k), "test_k": list(conf.test_k), "k_scale": conf.k_scale,
                     "horizon": conf.horizon, "lr_readback": conf.lr_readback}
    return d
