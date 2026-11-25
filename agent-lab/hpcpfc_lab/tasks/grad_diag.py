"""M2d: does the surrogate gradient of the answer loss point the right way? (model spec v1.2 section 8; decisions
2026-11-02 and 2026-11-04 M2a)

A4 is trained from its answer only, so whatever teaches PFC which command and cue to give has to come back through
HPC: a hard forward pass (argmax commands and cues, clean at beta_s = 20, the jump's per-module WTA) with a surrogate
backward pass (straight-through one-hots; clean's and the WTA's softmax at a backward beta). For a query step q and an
alternative k of the executed choice cur (another command; or another item of the episode's sequence as the cue):

    d_k     = dL/dc_k - dL/dc_cur     the change of the answer loss L predicted by one backward pass, to first order,
                                      when the one-hot choice c_q moves from cur towards k (the surrogate)
    Delta_k = L(k) - L(cur)           the true change: execute k at step q and run the rest of the episode

L is the per-episode answer cross-entropy (the only loss A4 has). Two versions of each:

    closed  d: the gradient training would use (later commands and cues depend on z through their straight-through
            softmax); Delta: PFC chooses its own later commands and cues
    open    d: every query command and cue is a leaf one-hot at its executed value, so later choices are fixed;
            Delta: later commands and cues are forced to the factual ones (only what PFC reads changes)

In the open graph the answer depends on c_q only through what PFC reads from HPC, so d_open splits exactly by the
readout through which the change reaches PFC (the other two readouts detached at PFC's input):

    d_open = d_open[x_rec] + d_open[r] + d_open[n]

d depends on the backward betas (ModelConfig.beta_clean_bwd for clean, beta_wta for the jump); the forward pass and
Delta do not. query_step mirrors model.step.step on query steps (no real moves, no writes) and adds forced choices,
leaf one-hots and detached readouts; tests and scripts/v11_m2d_grad_check.py check that it equals step().

Reference for surrogates on the HPC side ("secant", added 2026-11-05 after the first results): HPC exact, PFC
linearized. The open rerun with alternative k gives the true change of every readout PFC reads later; with G_s the
gradient of L with respect to the readouts after step s (open graph, so it runs through PFC only),

    d_secant_k = sum_{s >= q} G_s . (readouts_s(k) - readouts_s(cur))      (split by readout like d_open)

If d_secant does not predict Delta_open, the loss is far from linear in what PFC reads, and a surrogate of HPC's
derivative alone cannot be expected to. It is not a strict bound: it linearizes PFC at the factual readouts over the
whole (large) readout change, so an infinitesimal derivative can do better on some rows (e.g. keeping a right choice).

A probe is a batch of episodes of one (rule, L) at delay D. With perturb, one query step q* per episode executes a
wrong command (PerturbPFC's draw: uniform over the other commands, and a random item of the sequence as the cue);
reruns keep that forced choice wherever it is not the step being varied, so every step is a probe.
"""

from __future__ import annotations

import contextlib
import dataclasses
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.ca1 import compare
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, N_MOVES
from hpcpfc_lab.model.step import State, step
from hpcpfc_lab.tasks.mixed import MixedBatch, merge, resample_items
from hpcpfc_lab.tasks.oracle import positions
from hpcpfc_lab.tasks.rollout import GroupOracles
from hpcpfc_lab.tasks.seq import SeqParams, make_batch, oracle_steps

READOUTS = ("x_rec", "r", "n")
KINDS = ("cmd", "cue")
MODES = ("closed", "open")


@dataclass(frozen=True)
class Probe:
    """Episodes of one (rule, L); perturb: one wrong command per episode at a random query step."""

    rule: str
    L: int
    perturb: bool = False

    @property
    def name(self) -> str:
        return f"{self.rule}_L{self.L}" + ("_perturb" if self.perturb else "")


@dataclass(frozen=True)
class DiagParams:
    """probes: the (rule, L, perturb) batches. batch, delay, region, items: the episodes (SeqParams names);
    resample: fresh object embeddings per episode (variant resample_items, the training setting since M2b);
    k_max: A3's k <= k_max (the training range). betas_clean x betas_wta: the backward-beta grid of the closed and
    open gradients; path_betas: (beta_clean_bwd, beta_wta) pairs at which d_open is split by readout.
    tau: |Delta| above which an alternative counts as changing the loss (nats)."""

    probes: tuple = (Probe("A4", 2), Probe("A4", 4), Probe("A4", 8), Probe("A4", 16))
    batch: int = 64
    delay: int = 0
    region: str = "train"
    items: str = "all"
    resample: bool = True
    k_max: int = 8
    betas_clean: tuple = (1.0, 3.0, 10.0, 20.0)
    betas_wta: tuple = (1.0, 3.0, 10.0, 20.0, 30.0)
    path_betas: tuple = ((1.0, 1.0), (3.0, 3.0), (10.0, 10.0), (20.0, 20.0), (20.0, 30.0))
    tau: float = 0.01

    @classmethod
    def from_dict(cls, d: dict) -> DiagParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "probes" in kw:
            kw["probes"] = tuple(Probe(p["rule"], int(p["L"]), bool(p.get("perturb", False))) for p in kw["probes"])
        for k in ("betas_clean", "betas_wta"):
            if k in kw:
                kw[k] = tuple(float(b) for b in kw[k])
        if "path_betas" in kw:
            kw["path_betas"] = tuple((float(a), float(b)) for a, b in kw["path_betas"])
        return cls(**kw)


def config_key(mode: str, beta_clean: float, beta_wta: float, path: str | None = None) -> str:
    """Name of one surrogate variant, e.g. 'closed_bc3_bw30' or 'open[r]_bc1_bw1'."""
    m = mode if path is None else f"{mode}[{path}]"
    return f"{m}_bc{beta_clean:g}_bw{beta_wta:g}"


@contextlib.contextmanager
def backward_betas(model, beta_clean_bwd: float | None, beta_wta: float):
    """Temporarily set the backward betas of clean and of the jump's WTA (the forward pass does not depend on them)."""
    old = model.cfg
    model.cfg = old.replace(beta_clean_bwd=beta_clean_bwd, beta_wta=float(beta_wta))
    try:
        yield
    finally:
        model.cfg = old


def load_source(raw: dict, seed: int):
    """(model, pfc, SeqParams, source info) for one seed: built from the config's 'model' and 'seq' (which must equal
    the source run's), with the source checkpoint's parameters; then 'model_overrides' (e.g. noise off)."""
    import json

    from hpcpfc_lab.model.build import build_model
    from hpcpfc_lab.model.config import model_config_from_dict
    from hpcpfc_lab.paths import runs_root
    from hpcpfc_lab.tasks.m2_train import _strip_docs, load_params
    from hpcpfc_lab.tasks.train import make_pfc

    src_cfg = raw["source"]
    runs = {str(k): v for k, v in src_cfg["runs"].items() if not str(k).startswith("_")}
    src = runs_root() / runs[str(seed)]
    meta = json.loads((src / "run_meta.json").read_text())
    if int(meta["seed"]) != seed:
        raise ValueError(f"source run {src} has seed {meta['seed']}, not {seed}")
    for block in ("model", "seq"):
        if _strip_docs(meta["config"][block]) != _strip_docs(raw[block]):
            raise ValueError(f"source run {src} differs from this config in block {block!r}")
    over = _strip_docs(raw.get("model_overrides", {}))
    cfg = model_config_from_dict(raw["model"], "m2d").replace(**over)
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    path = src / "checkpoints" / src_cfg.get("checkpoint", "final.pt")
    ck = load_params(path, model, pfc)
    info = {"source_run": src.name, "checkpoint": str(path), "source_step": int(ck["step"]),
            "source_commit": meta["commit"], "model_overrides": over}
    return model, pfc, SeqParams.from_dict(raw["seq"]), info


# --- one query step ----------------------------------------------------------------------------------------------

def choose(logits: torch.Tensor, force=None, leaf: bool = False, value: torch.Tensor | None = None):
    """The one-hot executed for logits (B, C) and its index: argmax, or force (B,) where force >= 0.

    leaf: a leaf tensor with that value (later choices fixed; the gradient stops at it), or with `value` (B, C) instead
    (finite differences along a mix of choices). Otherwise straight-through, as model.st.st_onehot."""
    idx = logits.argmax(dim=-1)
    if force is not None:
        f = torch.as_tensor(force, dtype=torch.long, device=logits.device)
        idx = torch.where(f >= 0, f, idx)
    hard = nn.functional.one_hot(idx, logits.shape[-1]).to(logits.dtype)
    if leaf:
        return (hard if value is None else value).detach().clone().requires_grad_(True), idx
    p = torch.softmax(logits, dim=-1)
    return hard + (p - p.detach()), idx


@dataclass
class QOut:
    cmd: torch.Tensor          # (B, N_COMMANDS) one-hot used (straight-through or leaf)
    cue: torch.Tensor          # (B, V + 3)
    cmd_idx: torch.Tensor      # (B,) executed command
    cue_idx: torch.Tensor      # (B,) executed cue
    cmd_logits: torch.Tensor
    cue_logits: torch.Tensor
    y: torch.Tensor            # answer logits


def query_step(model, pfc, st: State, inp, force_cmd=None, force_cue=None, leaf: bool = False,
               detach: tuple = (), cmd_value: torch.Tensor | None = None) -> tuple[State, QOut]:
    """model.step.step for a query step (PFC drives MEC, nothing is written), with forced choices (-1 = PFC's own),
    leaf one-hots, PFC's view of the readouts in `detach` cut from the graph, and an explicit command vector."""
    cfg, mec, ca3, cortex = model.cfg, model.mec, model.ca3, model.cortex
    if cfg.lesion != "none":
        raise ValueError("query_step has no lesions")
    if bool((inp.move >= 0).any()):
        raise ValueError("query_step runs query steps only (no real moves)")
    if bool(((inp.obs >= 0) & inp.write).any()):
        raise ValueError("query_step does not write")
    seen_by_pfc = dataclasses.replace(st, **{k: getattr(st, k).detach() for k in detach}) if detach else st
    out = pfc(seen_by_pfc, inp)
    cmd, cmd_idx = choose(out.cmd_logits, force_cmd, leaf, cmd_value)
    cue, cue_idx = choose(out.cue_logits, force_cue, leaf)

    seen = inp.obs >= 0
    x_perc = cortex.perc(inp.obs, inp.E)
    x_cue = cortex.cue(cue, inp.E)
    g_move = torch.einsum("bk,bkn->bn", cmd[:, :N_MOVES], mec.all_shifts(st.g))
    u = ca3.grid_input(torch.relu(st.W_hs.read(x_cue)))
    g = g_move + cmd[:, JUMP:JUMP + 1] * mec.wta(u, cfg.beta_wta)
    h = ca3.address(g)
    s_hat = st.W_sh.read(h)
    e, n = compare(s_hat, torch.where(seen.unsqueeze(-1), x_perc, x_cue))
    x_rec = cortex.clean(s_hat, inp.E, cfg.beta_clean_bwd)
    r = model.exit1(h)
    new = State(g=g, h=h, x_perc=x_perc, x_rec=x_rec, r=r, n=n, W_sh=st.W_sh, W_hs=st.W_hs, z=out.z)
    return new, QOut(cmd, cue, cmd_idx, cue_idx, out.cmd_logits, out.cue_logits, out.y)


# --- episodes ----------------------------------------------------------------------------------------------------

def probe_batch(model, sp: SeqParams, dp: DiagParams, probe: Probe, rng: np.random.Generator) -> MixedBatch:
    """One group of fresh episodes (a MixedBatch, so the oracles and step inputs are the training ones)."""
    k_range = (1, dp.k_max) if probe.rule == "A3" else None
    b = make_batch(probe.rule, probe.L, dp.delay, dp.batch, rng, model.cfg.n_items, model.mec.grid.side,
                   sp.regions[dp.region], sp.item_sets[dp.items], sp.query_slack, k_range)
    mb = merge([b], ["compare" if probe.rule == "A4" else None], sp.k_scale)
    if dp.resample:
        resample_items(mb, model.cortex.E.detach().cpu().numpy(), rng)
    return mb


def _detached(st: State) -> State:
    fw = lambda f: type(f)(f.W.detach(), None if f.P is None else f.P.detach())
    return State(g=st.g.detach(), h=st.h.detach(), x_perc=st.x_perc.detach(), x_rec=st.x_rec.detach(),
                 r=st.r.detach(), n=st.n.detach(), W_sh=fw(st.W_sh), W_hs=fw(st.W_hs),
                 z=None if st.z is None else st.z.detach())


@torch.no_grad()
def study(model, pfc, mb: MixedBatch) -> State:
    """The state before the first query step: study and delay with step() (the gradient never needs them)."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    st = model.init_state(mb.start)
    for t in range(mb.groups[0].t_query):
        st, _ = step(model, pfc, st, mb.step_input(t, dt, dev))
    return _detached(st)


def answer_ce(mb: MixedBatch, ys: list[torch.Tensor]) -> torch.Tensor:
    """(B,) per-episode mean cross-entropy of the answer logits ys (one per query step) over the scored steps."""
    g = mb.groups[0]
    y = torch.stack(ys)
    legal = torch.as_tensor(mb.legal, device=y.device)
    y = y.masked_fill(~legal.unsqueeze(0), -torch.inf)
    tgt = mb.target[g.t_query:g.t_query + len(ys)]
    scored = torch.as_tensor(tgt >= 0, device=y.device)
    idx = torch.as_tensor(np.maximum(tgt, 0), dtype=torch.long, device=y.device)
    ce = -torch.log_softmax(y, dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    ce = torch.where(scored, ce, torch.zeros_like(ce))
    return ce.sum(dim=0) / scored.sum(dim=0).clamp(min=1)


@dataclass
class Factual:
    """PFC's own run of the query phase (with the perturbation, if any). Arrays are (T_q, B) unless noted."""

    states: list            # State before query step q, q = 0 .. T_q
    ys: list                # answer logits of each query step (detached)
    cmd: np.ndarray         # executed command
    cue: np.ndarray         # executed cue
    cmd_force: np.ndarray   # forced command (the perturbation), -1 elsewhere
    cue_force: np.ndarray
    own_cmd: np.ndarray     # PFC's own argmax command (differs from cmd at the perturbed step)
    p_cmd: np.ndarray       # (T_q, B, N_COMMANDS) PFC's softmax over commands
    p_cue: np.ndarray       # (T_q, B, V + 3)
    lab_cmd: np.ndarray     # the oracle's command for the state PFC is in (DAgger label)
    lab_cue: np.ndarray
    lab_cue_used: np.ndarray
    pos: np.ndarray         # (T_q, B, 2) MEC position after each query step
    n: np.ndarray           # CA1 mismatch after each query step
    loss: np.ndarray        # (B,) answer cross-entropy
    correct: np.ndarray     # (B,) every scored answer right
    q_star: np.ndarray      # (B,) perturbed query step, -1 = none


def _perturbation(probe: Probe, mb: MixedBatch, rng: np.random.Generator | None):
    g = mb.groups[0]
    B = g.B
    if not probe.perturb:
        return np.full(B, -1), None, None
    q_star = rng.integers(0, max(1, oracle_steps(g.rule, g.L) - 1), size=B)
    draw = rng.integers(0, N_COMMANDS - 1, size=B)              # index among the commands != PFC's own
    new_cue = g.tokens[np.arange(B), rng.integers(0, g.L + 2, size=B)]
    return q_star, draw, new_cue


@torch.no_grad()
def factual(model, pfc, mb: MixedBatch, st0: State, probe: Probe, rng: np.random.Generator | None = None) -> Factual:
    """PFC's own query phase from st0, with the oracle's labels for every state it reaches (as in training)."""
    g = mb.groups[0]
    T_q, B = g.T_q, g.B
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    q_star, draw, new_cue = _perturbation(probe, mb, rng)
    go = GroupOracles(mb, model)
    n_vocab = model.cortex.n_vocab
    rec = {k: np.full((T_q, B), -1, dtype=np.int64) for k in
           ("cmd", "cue", "cmd_force", "cue_force", "own_cmd", "lab_cmd", "lab_cue")}
    lab_used = np.zeros((T_q, B), dtype=bool)
    p_cmd, p_cue = np.zeros((T_q, B, N_COMMANDS)), np.zeros((T_q, B, n_vocab))
    pos, n = np.zeros((T_q, B, 2), dtype=np.int64), np.zeros((T_q, B))
    states, ys = [st0], []
    st = st0
    for q in range(T_q):
        t = g.t_query + q
        lab = go.label(t, st)
        inp = mb.step_input(t, dt, dev)
        hit = q_star == q
        if hit.any():
            own = pfc(st, inp).cmd_logits.argmax(dim=-1).cpu().numpy()
            rec["cmd_force"][q] = np.where(hit, np.where(draw >= own, draw + 1, draw), -1)
            rec["cue_force"][q] = np.where(hit, new_cue, -1)
        st, o = query_step(model, pfc, st, inp, rec["cmd_force"][q], rec["cue_force"][q])
        go.observe(t, SimpleNamespace(cmd=o.cmd, cue=o.cue))
        rec["cmd"][q], rec["cue"][q] = o.cmd_idx.cpu().numpy(), o.cue_idx.cpu().numpy()
        rec["own_cmd"][q] = o.cmd_logits.argmax(dim=-1).cpu().numpy()
        rec["lab_cmd"][q], rec["lab_cue"][q], lab_used[q] = lab.cmd, lab.cue, lab.cue_used
        p_cmd[q] = torch.softmax(o.cmd_logits, dim=-1).cpu().numpy()
        p_cue[q] = torch.softmax(o.cue_logits, dim=-1).cpu().numpy()
        pos[q] = positions(model, st.g)
        n[q] = st.n.cpu().numpy()
        states.append(st)
        ys.append(o.y)
    loss = answer_ce(mb, ys).cpu().numpy()
    pred = torch.stack(ys).masked_fill(~torch.as_tensor(mb.legal, device=dev).unsqueeze(0), -torch.inf).argmax(-1)
    tgt = mb.target[g.t_query:]
    right = (pred.cpu().numpy() == tgt) | (tgt < 0)
    return Factual(states=states, ys=ys, cmd=rec["cmd"], cue=rec["cue"], cmd_force=rec["cmd_force"],
                   cue_force=rec["cue_force"], own_cmd=rec["own_cmd"], p_cmd=p_cmd, p_cue=p_cue,
                   lab_cmd=rec["lab_cmd"], lab_cue=rec["lab_cue"], lab_cue_used=lab_used, pos=pos, n=n, loss=loss,
                   correct=right.all(axis=0), q_star=q_star)


# --- the true change Delta ---------------------------------------------------------------------------------------

@torch.no_grad()
def rerun(model, pfc, mb: MixedBatch, fact: Factual, q0: int, cmd_q0, cue_q0, mode: str, readouts: list | None = None):
    """(B,) answer cross-entropy when query step q0 executes cmd_q0, cue_q0 (B,) and the episode runs on:
    closed, PFC's own later choices (the perturbation kept); open, the factual later choices.
    readouts (a list): gets the State after each step q0 .. T_q - 1."""
    g = mb.groups[0]
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    st, ys = fact.states[q0], list(fact.ys[:q0])
    for q in range(q0, g.T_q):
        if q == q0:
            fc, fu = cmd_q0, cue_q0
        elif mode == "open":
            fc, fu = fact.cmd[q], fact.cue[q]
        else:
            fc, fu = fact.cmd_force[q], fact.cue_force[q]
        st, o = query_step(model, pfc, st, mb.step_input(g.t_query + q, dt, dev), fc, fu)
        ys.append(o.y)
        if readouts is not None:
            readouts.append(st)
    return answer_ce(mb, ys).cpu().numpy()


def alternatives(mb: MixedBatch, kind: str) -> np.ndarray:
    """(B, K) the alternatives of each episode: every command, or every item of its sequence (BEGIN .. END) as cue."""
    g = mb.groups[0]
    if kind == "cmd":
        return np.broadcast_to(np.arange(N_COMMANDS), (g.B, N_COMMANDS)).copy()
    return g.tokens.copy()


def true_changes(model, pfc, mb: MixedBatch, fact: Factual, kind: str, mode: str) -> np.ndarray:
    """Delta (T_q, B, K): answer loss with alternative k at step q, minus the factual loss."""
    g = mb.groups[0]
    alts = alternatives(mb, kind)
    out = np.zeros((g.T_q, g.B, alts.shape[1]))
    for q0 in range(g.T_q):
        for j in range(alts.shape[1]):
            cmd_q0 = alts[:, j] if kind == "cmd" else fact.cmd[q0]
            cue_q0 = alts[:, j] if kind == "cue" else fact.cue[q0]
            out[q0, :, j] = rerun(model, pfc, mb, fact, q0, cmd_q0, cue_q0, mode) - fact.loss
    return out


# --- the surrogate d ---------------------------------------------------------------------------------------------

def forward_query(model, pfc, mb: MixedBatch, fact: Factual, mode: str, detach: tuple = (),
                  q_value: int | None = None, cmd_value: torch.Tensor | None = None, states: list | None = None):
    """The query phase again, in the graph: closed (straight-through, the perturbation forced) or open (every
    choice a leaf at its factual value; with q_value, cmd_value is the command vector of step q_value).
    Returns the one-hots, logits and answer logits of every step (states, a list: gets the State after each step);
    checks that the trajectory is the factual one."""
    g = mb.groups[0]
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    st = fact.states[0]
    outs = []
    for q in range(g.T_q):
        if mode == "open":
            fc, fu, leaf = fact.cmd[q], fact.cue[q], True
        else:
            fc, fu, leaf = fact.cmd_force[q], fact.cue_force[q], False
        val = cmd_value if q == q_value else None
        st, o = query_step(model, pfc, st, mb.step_input(g.t_query + q, dt, dev), fc, fu, leaf, detach, val)
        if not (np.array_equal(o.cmd_idx.cpu().numpy(), fact.cmd[q])
                and np.array_equal(o.cue_idx.cpu().numpy(), fact.cue[q])):
            raise RuntimeError(f"the {mode} forward pass left the factual trajectory at query step {q}")
        outs.append(o)
        if states is not None:
            states.append(st)
    return outs


def _grads_or_zero(loss, tensors, retain: bool):
    got = torch.autograd.grad(loss, tensors, retain_graph=retain, allow_unused=True)
    return [torch.zeros_like(t) if g is None else g for g, t in zip(got, tensors)]


TRACKED = ("pfc.W_cmd.weight", "pfc.U_c.weight", "pfc.W_y.weight", "pfc.U_y.weight", "pfc.gru.weight_ih",
           "pfc.gru.weight_hh", "hpc.exit1.weight")


def surrogate(model, pfc, mb: MixedBatch, fact: Factual, mode: str, detach: tuple = (), params: dict | None = None,
              aux: bool = False) -> dict:
    """dL/dc for every query step's command and cue one-hot (L = the summed per-episode answer cross-entropy, so each
    episode's gradient is its own), (T_q, B, C). With params (name -> tensor): the gradient norms of the batch-mean
    answer loss; with aux too, those of the imitation loss of training (closed mode only)."""
    outs = forward_query(model, pfc, mb, fact, mode, detach)
    ce = answer_ce(mb, [o.y for o in outs])
    cmds, cues = [o.cmd for o in outs], [o.cue for o in outs]
    keep = params is not None
    gc = _grads_or_zero(ce.sum(), cmds + cues, retain=keep)
    T_q = len(outs)
    res = {"cmd": torch.stack(gc[:T_q]).detach().cpu().numpy(), "cue": torch.stack(gc[T_q:]).detach().cpu().numpy()}
    if keep:
        names, ten = list(params), list(params.values())
        gp = _grads_or_zero(ce.mean(), ten, retain=aux)
        res["param_norm"] = {n: float(g.norm()) for n, g in zip(names, gp)}
        if aux:
            lab_cmd = torch.as_tensor(fact.lab_cmd, device=ce.device)
            cmd_logits = torch.stack([o.cmd_logits for o in outs])
            ce_cmd = -torch.log_softmax(cmd_logits, -1).gather(-1, lab_cmd.unsqueeze(-1)).squeeze(-1).mean(dim=0)
            used = torch.as_tensor(fact.lab_cue_used, device=ce.device)
            cue_logits = torch.stack([o.cue_logits for o in outs])
            lab_cue = torch.as_tensor(fact.lab_cue, device=ce.device)
            ce_cue = -torch.log_softmax(cue_logits, -1).gather(-1, lab_cue.unsqueeze(-1)).squeeze(-1)
            cnt = used.sum(dim=0)
            has = cnt > 0
            ce_cue = (ce_cue * used).sum(dim=0)[has] / cnt[has]
            aux_loss = ce_cmd.mean() + (ce_cue.mean() if bool(has.any()) else ce_cmd.sum() * 0)
            ga = _grads_or_zero(aux_loss, ten, retain=False)
            res["aux_param_norm"] = {n: float(g.norm()) for n, g in zip(names, ga)}
    return res


def readout_grads(model, pfc, mb: MixedBatch, fact: Factual) -> dict:
    """G: dL/d(readout after query step s) in the open graph (later choices fixed, so it runs through PFC only),
    for L the summed per-episode answer cross-entropy: x_rec (T_q, B, N_s), r (T_q, B, d_r), n (T_q, B)."""
    states = []
    outs = forward_query(model, pfc, mb, fact, "open", states=states)
    ce = answer_ce(mb, [o.y for o in outs])
    ten = [getattr(st, k) for k in READOUTS for st in states]
    got = _grads_or_zero(ce.sum(), ten, retain=False)
    T_q = len(states)
    return {k: torch.stack(got[i * T_q:(i + 1) * T_q]).cpu().numpy() for i, k in enumerate(READOUTS)}


def secant(model, pfc, mb: MixedBatch, fact: Factual, kind: str, G: dict) -> dict:
    """The secant reference of the module docstring: d_secant (T_q, B, K) per readout, for every alternative of `kind`;
    the true readout changes come from open reruns (as Delta_open)."""
    g = mb.groups[0]
    alts = alternatives(mb, kind)
    out = {k: np.zeros((g.T_q, g.B, alts.shape[1])) for k in READOUTS}
    base = {k: np.stack([getattr(st, k).cpu().numpy() for st in fact.states[1:]]) for k in READOUTS}
    for q0 in range(g.T_q):
        for j in range(alts.shape[1]):
            cmd_q0 = alts[:, j] if kind == "cmd" else fact.cmd[q0]
            cue_q0 = alts[:, j] if kind == "cue" else fact.cue[q0]
            got = []
            rerun(model, pfc, mb, fact, q0, cmd_q0, cue_q0, "open", readouts=got)
            for k in READOUTS:
                new = np.stack([getattr(st, k).cpu().numpy() for st in got])
                diff = (new - base[k][q0:]) * G[k][q0:]
                out[k][q0, :, j] = diff.reshape(diff.shape[0], diff.shape[1], -1).sum(axis=(0, 2))
    return out


def edge(grad: np.ndarray, cur: np.ndarray, alts: np.ndarray) -> np.ndarray:
    """d (T_q, B, K) = grad[alternative] - grad[executed] from dL/dc (T_q, B, C), executed (T_q, B), alternatives (B, K)."""
    take = lambda idx: np.take_along_axis(grad, idx, axis=-1)
    T_q = grad.shape[0]
    return take(np.broadcast_to(alts, (T_q,) + alts.shape)) - take(cur[..., None])


def logit_grad(grad: np.ndarray, p: np.ndarray) -> np.ndarray:
    """dL/dlogits of a straight-through one-hot: softmax Jacobian p (g - p.g), from dL/dc and the softmax p."""
    return p * (grad - (p * grad).sum(axis=-1, keepdims=True))


# --- comparing d with Delta --------------------------------------------------------------------------------------

def agreement(d: np.ndarray, delta: np.ndarray, cur: np.ndarray, alts: np.ndarray, tau: float,
              rows: np.ndarray | None = None, oracle: np.ndarray | None = None) -> dict:
    """How well d predicts Delta, over probe rows (episode, step) where some alternative changes the loss by > tau.

    d, delta (N, K); cur (N,) executed index, alts (N, K) alternative indices (the executed one is excluded).
    sign:   fraction of alternatives with |Delta| > tau whose d has the sign of Delta (d = 0 counts as wrong);
            sign_nz the same over the alternatives with d != 0 (a single readout path is exactly 0 where it has no
            route, e.g. a cue's x_rec and r paths on steps without a jump), frac_d_zero the rest
    pick:   the surrogate's recommendation (the alternative with the most negative d, or the executed choice if every
            d >= 0) is within tau of the best option (the executed choice counts as Delta = 0)
    chance: the same for a uniformly random option (the executed choice or an alternative)
    pick_better / pick_keep: pick on rows where some alternative is better by > tau / where none is
    oracle (N,): the oracle's label; oracle_d / oracle_delta: the recommendation of d / the best Delta is the label."""
    valid = alts != cur[:, None]
    rel = valid & (np.abs(delta) > tau)
    use = rel.any(axis=1) if rows is None else rel.any(axis=1) & rows
    out = {"n_rows": int(use.sum()), "n_alts": int(rel[use].sum())}
    if not use.any():
        return out
    d, delta, valid, rel = d[use], delta[use], valid[use], rel[use]
    out["sign"] = float((np.sign(d[rel]) == np.sign(delta[rel])).mean())
    nz = rel & (d != 0)
    out["frac_d_zero"] = float(1 - nz.sum() / rel.sum())
    out["n_nz"] = int(nz.sum())
    out["sign_nz"] = float((np.sign(d[nz]) == np.sign(delta[nz])).mean()) if nz.any() else None
    dm = np.where(valid, d, np.inf)
    k = dm.argmin(axis=1)
    r = np.arange(len(k))
    go = dm[r, k] < 0
    rec_delta = np.where(go, delta[r, k], 0.0)
    best = np.minimum(0.0, np.where(valid, delta, np.inf).min(axis=1))
    ok = rec_delta <= best + tau
    opts = np.concatenate([np.zeros((len(k), 1)), np.where(valid, delta, np.nan)], axis=1)
    chance = np.nanmean(np.where(np.isnan(opts), np.nan, opts <= best[:, None] + tau), axis=1)
    better = best < -tau
    out.update({"pick": float(ok.mean()), "chance": float(chance.mean()), "n_better": int(better.sum()),
                "pick_better": float(ok[better].mean()) if better.any() else None,
                "chance_better": float(chance[better].mean()) if better.any() else None,
                "pick_keep": float(ok[~better].mean()) if (~better).any() else None,
                "median_abs_d": float(np.median(np.abs(d[rel]))), "median_abs_delta": float(np.median(np.abs(delta[rel])))})
    if oracle is not None:
        lab = oracle[use]
        rec = np.where(go, alts[use][r, k], cur[use])
        kb = np.where(valid, delta, np.inf).argmin(axis=1)
        best_choice = np.where(delta[r, kb] < -tau, alts[use][r, kb], cur[use])
        out["oracle_d"] = float((rec == lab).mean())
        out["oracle_delta"] = float((best_choice == lab).mean())
        dev = cur[use] != lab
        out["n_off_oracle"] = int(dev.sum())
        out["oracle_d_off"] = float((rec[dev] == lab[dev]).mean()) if dev.any() else None
        out["oracle_delta_off"] = float((best_choice[dev] == lab[dev]).mean()) if dev.any() else None
    return out


# --- one probe ---------------------------------------------------------------------------------------------------

def tracked_params(model, pfc) -> dict:
    named = {f"pfc.{n}": p for n, p in pfc.named_parameters()}
    named.update({f"hpc.{n}": p for n, p in model.named_parameters()})
    return {n: named[n] for n in TRACKED}


def run_probe(model, pfc, sp: SeqParams, dp: DiagParams, probe: Probe, rng: np.random.Generator, log=print) -> dict:
    """Everything of one probe: the factual run, Delta (closed, open) for commands and cues, d for every backward
    beta (closed, open) and the readout split of d_open at path_betas; arrays for later analysis."""
    mb = probe_batch(model, sp, dp, probe, rng)
    st0 = study(model, pfc, mb)
    fact = factual(model, pfc, mb, st0, probe, rng)
    alts = {k: alternatives(mb, k) for k in KINDS}
    cur = {"cmd": fact.cmd, "cue": fact.cue}
    arrays = {f"alts_{k}": alts[k] for k in KINDS}
    for name in ("cmd", "cue", "cmd_force", "own_cmd", "lab_cmd", "lab_cue", "lab_cue_used", "pos", "n", "loss",
                 "correct", "q_star", "p_cmd"):
        arrays[f"fact_{name}"] = getattr(fact, name)
    arrays["p_cue_cur"] = np.take_along_axis(fact.p_cue, fact.cue[..., None], axis=-1)[..., 0]
    arrays["tokens"], arrays["x_slot"], arrays["y_slot"] = mb.groups[0].tokens, mb.groups[0].x_slot, mb.groups[0].y_slot
    arrays["start"], arrays["k"] = mb.groups[0].start, mb.groups[0].k
    for kind in KINDS:
        for mode in MODES:
            arrays[f"delta_{mode}_{kind}"] = true_changes(model, pfc, mb, fact, kind, mode)
    log(f"  {probe.name}: Delta done")
    params = tracked_params(model, pfc)
    norms = {}
    for bc in dp.betas_clean:
        for bw in dp.betas_wta:
            with backward_betas(model, bc, bw):
                for mode in MODES:
                    key = config_key(mode, bc, bw)
                    closed = mode == "closed"
                    got = surrogate(model, pfc, mb, fact, mode, params=params if closed else None,
                                    aux=closed and bc == dp.betas_clean[-1] and bw == dp.betas_wta[-1])
                    for kind in KINDS:
                        arrays[f"d_{key}_{kind}"] = edge(got[kind], cur[kind], alts[kind])
                        p = fact.p_cmd if kind == "cmd" else fact.p_cue
                        arrays[f"logitgrad_{key}_{kind}"] = np.linalg.norm(logit_grad(got[kind], p), axis=-1)
                    if closed:
                        norms[key] = got["param_norm"]
                        if "aux_param_norm" in got:
                            norms["aux"] = got["aux_param_norm"]
    for bc, bw in dp.path_betas:
        with backward_betas(model, bc, bw):
            for path in READOUTS:
                key = config_key("open", bc, bw, path)
                got = surrogate(model, pfc, mb, fact, "open", detach=tuple(x for x in READOUTS if x != path))
                for kind in KINDS:
                    arrays[f"d_{key}_{kind}"] = edge(got[kind], cur[kind], alts[kind])
    G = readout_grads(model, pfc, mb, fact)
    for kind in KINDS:
        sec = secant(model, pfc, mb, fact, kind, G)
        arrays[f"d_secant_{kind}"] = sum(sec.values())
        for path in READOUTS:
            arrays[f"d_secant[{path}]_{kind}"] = sec[path]
    log(f"  {probe.name}: d done")
    return {"arrays": arrays, "param_norms": norms, "accuracy": float(fact.correct.mean()),
            "n_jump_steps": int((fact.cmd == JUMP).sum())}


def summarize(arrays: dict, dp: DiagParams, probe: Probe) -> list[dict]:
    """agreement() for every surrogate variant x kind x Delta mode (closed d with closed Delta, open d with open
    Delta), over every probe row; with the oracle's label as reference for commands."""
    rows = []
    keys = sorted({k[2:-4] for k in arrays if k.startswith("d_") and k.endswith("_cmd")})
    for key in keys:
        mode = "closed" if key.startswith("closed") else "open"
        for kind in KINDS:
            d = arrays[f"d_{key}_{kind}"]
            delta = arrays[f"delta_{mode}_{kind}"]
            cur = arrays[f"fact_{kind}"]
            alts = np.broadcast_to(arrays[f"alts_{kind}"], d.shape)
            N = d.shape[0] * d.shape[1]
            oracle = arrays["fact_lab_cmd"].reshape(N) if kind == "cmd" else None
            res = agreement(d.reshape(N, -1), delta.reshape(N, -1), cur.reshape(N), alts.reshape(N, -1), dp.tau,
                            oracle=oracle)
            lg = arrays.get(f"logitgrad_{key}_{kind}")
            rows.append({"probe": probe.name, "rule": probe.rule, "L": probe.L, "perturb": probe.perturb,
                         "variant": key, "kind": kind, **res,
                         "median_logit_grad": None if lg is None else float(np.median(lg))})
    return rows
