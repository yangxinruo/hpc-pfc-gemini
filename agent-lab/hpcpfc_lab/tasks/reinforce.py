"""REINFORCE for the commands and cues of answer-only rules (M2e: A4; model spec 8, M2d's result), and the A4
trajectory statistics (which slots PFC jumps to, how many steps it uses).

M2d found no backward beta at which the answer's gradient through HPC points to better commands or cues, so on A4
(MixedBatch.rl rows) the commands and cues are trained by REINFORCE instead (user 2026-11-05):

    forward     on query steps, the command and the cue are drawn from PFC's softmax (rollout(sample=True)); on
                every step of these rows the executed one-hots carry no straight-through gradient, so the answer
                loss still trains the answer head, the GRU and the readers, but not the commands and cues
    reward      R_b = 1 if the episode's answer is right (rollout.score), else 0
    baseline    b_L: a moving average of R over earlier batches, one per sequence length L (Baseline)
    terms       S_b = (1 / |Q_b|) sum_{t in Q_b} [log pi(cmd_t) + c_t log pi(cue_t)]
                H_b = (1 / |Q_b|) sum_{t in Q_b} [H(cmd_t)],  Hc_b = (1 / |Q_b|) sum_{t in Q_b} [c_t H(cue_t)]
                L_rl = - mean_b (R_b - b_L(b)) S_b
    loss        + rl_weight L_rl - rl_entropy_cmd mean_b H_b - rl_entropy_cue mean_b Hc_b

Q_b: b's query steps. c_t: the cue matters at step t, i.e. the command is a jump or nothing is observed (then CA1
compares s_hat with the cue and the mismatch n depends on it). The log-probabilities use the raw logits, the
distribution the choices were drawn from. Dividing by |Q_b| makes every episode weigh the same, as the other loss
terms (tasks.rollout).

M2e-cue (user 2026-11-06, after M2e's readout diagnostic: PFC walked the stretch that decides A4 but seldom cued Y
there, so CA1's mismatch did not mark Y's slot): with TrainParams.rl_cue_label > 0, on the REINFORCE rows' query
steps with nothing observed and no jump (CA1 compares the recall with the cue) the cue is trained by a cross-entropy
toward Y (cue_label_loss) instead; then c_t = the command is a jump, so L_rl keeps the commands and the jumps' cues.
"""

from __future__ import annotations

import numpy as np
import torch

from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.tasks.mixed import MixedBatch
from hpcpfc_lab.tasks.rollout import Rollout, _episode_mean, _masked_ce
from hpcpfc_lab.tasks.seq import PLUS_X, SeqBatch

STRATEGIES = ("compare", "scan_x", "scan_y", "scan_begin", "other")


class Baseline:
    """Moving average of the reward, one per key (the episode's L): v <- decay v + (1 - decay) mean(R of the batch's
    episodes with that key). A key not seen yet starts at `init` (chance, 0.5 for A4)."""

    def __init__(self, decay: float, init: float):
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"baseline decay must be in [0, 1), got {decay}")
        self.decay, self.init = float(decay), float(init)
        self.value: dict[int, float] = {}

    def get(self, keys: np.ndarray) -> np.ndarray:
        return np.array([self.value.get(int(k), self.init) for k in keys], dtype=float)

    def update(self, keys: np.ndarray, rewards: np.ndarray) -> None:
        for k in np.unique(keys):
            m = float(np.mean(rewards[keys == k]))
            v = self.value.get(int(k), self.init)
            self.value[int(k)] = self.decay * v + (1.0 - self.decay) * m

    def to_dict(self) -> dict:
        return {"decay": self.decay, "init": self.init, "value": {str(k): v for k, v in self.value.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> Baseline:
        b = cls(d["decay"], d["init"])
        b.value = {int(k): float(v) for k, v in d["value"].items()}
        return b


def episode_lengths(mb: MixedBatch) -> np.ndarray:
    """(B,) L of each episode's group (0 for room groups, which have no L)."""
    return np.concatenate([np.full(g.B, getattr(g, "L", 0)) for g in mb.groups])


def masks(ro: Rollout, mb: MixedBatch, cue_labelled: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(T, B) bool: the REINFORCE rows' query steps Q, and the steps of Q whose cue is in L_rl: where the cue matters
    (a jump, or nothing observed); with cue_labelled (M2e-cue) only the jumps."""
    if mb.rl is None:
        z = np.zeros_like(mb.valid)
        return z, z
    q = mb.query & mb.valid & mb.rl[None, :]
    jump = ro.cmd == JUMP
    return q, q & (jump if cue_labelled else (mb.obs < 0) | jump)


def cue_label_steps(ro: Rollout, mb: MixedBatch) -> np.ndarray:
    """(T, B) bool, M2e-cue: the REINFORCE rows' query steps with nothing observed and no jump."""
    q, _ = masks(ro, mb)
    return q & (mb.obs < 0) & (ro.cmd != JUMP)


def y_items(mb: MixedBatch) -> np.ndarray:
    """(B,) the object Y of each REINFORCE row (A4), -1 on the other rows."""
    out = np.full(mb.B, -1, dtype=np.int64)
    if mb.rl is None:
        return out
    for g, sl in zip(mb.groups, mb.slices):
        if not mb.rl[sl].any():
            continue
        if (g.y_slot < 0).any():
            raise ValueError(f"REINFORCE rows of rule {g.rule} have no Y to cue")
        out[sl] = g.tokens[np.arange(g.B), g.y_slot]
    return out


def cue_label_loss(ro: Rollout, mb: MixedBatch) -> dict:
    """M2e-cue: 'cue_label', the mean over the REINFORCE rows with cue_label_steps of their mean cross-entropy of the
    cue logits toward Y (over MixedBatch.cue_legal's classes if set; zero without such rows), and
    'cue_label_agree', the fraction of those steps whose executed cue is Y (None without such steps)."""
    m = cue_label_steps(ro, mb)
    tgt = np.broadcast_to(y_items(mb)[None, :], m.shape)
    logits = ro.cue_logits
    if mb.cue_legal is not None:
        logits = logits.masked_fill(~torch.as_tensor(mb.cue_legal, device=logits.device).unsqueeze(0), -torch.inf)
    per_ep, has = _episode_mean(_masked_ce(logits, tgt, m), m)
    loss = per_ep[torch.as_tensor(has, device=per_ep.device)].mean() if has.any() else logits.sum() * 0
    return {"cue_label": loss, "cue_label_agree": float((ro.cue == tgt)[m].mean()) if m.any() else None}


def _logp_entropy(logits: torch.Tensor, chosen: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    lsm = torch.log_softmax(logits, dim=-1)
    idx = torch.as_tensor(chosen, dtype=torch.long, device=logits.device).unsqueeze(-1)
    return lsm.gather(-1, idx).squeeze(-1), -(lsm.exp() * lsm).sum(dim=-1)


def episode_terms(ro: Rollout, mb: MixedBatch, cue_labelled: bool = False) -> dict:
    """Per-episode S_b, H_b, Hc_b of the module docstring ((B,) tensors) and the rows that have them ((B,) bool)."""
    q, c = masks(ro, mb, cue_labelled)
    lp_cmd, h_cmd = _logp_entropy(ro.cmd_logits, ro.cmd)
    lp_cue, h_cue = _logp_entropy(ro.cue_logits, ro.cue)
    dev, dt = ro.cmd_logits.device, ro.cmd_logits.dtype
    qt, ct = (torch.as_tensor(m, dtype=dt, device=dev) for m in (q, c))
    n = qt.sum(dim=0).clamp(min=1)
    return {"score": ((qt * lp_cmd).sum(dim=0) + (ct * lp_cue).sum(dim=0)) / n,
            "entropy_cmd": (qt * h_cmd).sum(dim=0) / n, "entropy_cue": (ct * h_cue).sum(dim=0) / n,
            "has": q.any(axis=0)}


def rl_losses(ro: Rollout, mb: MixedBatch, advantage: np.ndarray, cue_labelled: bool = False) -> dict:
    """Batch means over the REINFORCE rows: 'rl' (L_rl), 'entropy_cmd', 'entropy_cue' (tensors, zero without rows).
    cue_labelled (M2e-cue): only the jumps' cues are in L_rl and the cue entropy."""
    t = episode_terms(ro, mb, cue_labelled)
    has = torch.as_tensor(t["has"], device=ro.cmd_logits.device)
    zero = ro.cmd_logits.sum() * 0
    if not t["has"].any():
        return {"rl": zero, "entropy_cmd": zero, "entropy_cue": zero}
    adv = torch.as_tensor(advantage, dtype=ro.cmd_logits.dtype, device=ro.cmd_logits.device)
    return {"rl": -(adv * t["score"])[has].mean(), "entropy_cmd": t["entropy_cmd"][has].mean(),
            "entropy_cue": t["entropy_cue"][has].mean()}


# --- A4 trajectories ---------------------------------------------------------------------------------------------

def trajectory_stats(ro: Rollout, b: SeqBatch, sl: slice) -> dict:
    """What PFC did in the query phase of the A4 group b (rows sl of the rollout), per episode:

    n_jumps, n_moves, n_plus_x   executed jumps, moves (+-x, +-y), +x moves
    last_active                  query steps up to the last one that is not "stay" (0: PFC never acts), i.e. the
                                 number of steps PFC uses; the answer is scored at the last query step either way
    jump1, jump2                 slot where the first / second jump lands (-1: off the sequence, -2: no such jump)
    strategy                     index into STRATEGIES: a jump lands on X and one on Y (compare); else a jump lands on
                                 X / Y / BEGIN and PFC moves +x afterwards (scan_x / scan_y / scan_begin); else other
    cue_y                        fraction of the query steps with nothing observed and no jump (CA1 compares the
                                 recall with the cue) on which PFC cues Y; NaN without such steps
    """
    tq = slice(b.t_query, b.t_query + b.T_q)
    cmd = ro.cmd[tq, sl]                                   # (T_q, B)
    pos = ro.pos[tq, sl]                                   # (T_q, B, 2)
    on_row = pos[..., 1] == b.start[None, :, 1]
    off = np.mod(pos[..., 0] - b.start[None, :, 0], b.side)
    slot = np.where(on_row & (off <= b.L + 1), off, -1)    # (T_q, B)
    jump = cmd == JUMP
    acting = cmd != STAY
    steps = np.arange(1, b.T_q + 1)[:, None]
    last_active = np.where(acting, steps, 0).max(axis=0)

    B = cmd.shape[1]
    compared = (b.obs[tq] < 0) & ~jump
    n_compared = compared.sum(axis=0)
    cue_is_y = (ro.cue[tq, sl] == b.tokens[np.arange(B), b.y_slot][None, :]) & compared
    cue_y = np.where(n_compared > 0, cue_is_y.sum(axis=0) / np.maximum(n_compared, 1), np.nan)
    jump1, jump2 = np.full(B, -2), np.full(B, -2)
    landed = np.where(jump, slot, -3)                      # -3: not a jump step
    strategy = np.zeros(B, dtype=np.int64)
    plus_x = cmd == PLUS_X
    for i in range(B):
        lands = landed[:, i][jump[:, i]]
        if len(lands) > 0:
            jump1[i] = lands[0]
        if len(lands) > 1:
            jump2[i] = lands[1]
        at_x, at_y, at_0 = (np.flatnonzero(jump[:, i] & (slot[:, i] == s)) for s in (b.x_slot[i], b.y_slot[i], 0))

        def walks_after(ts):
            return len(ts) > 0 and plus_x[ts[0] + 1:, i].any()

        if len(at_x) and len(at_y):
            strategy[i] = STRATEGIES.index("compare")
        elif walks_after(at_x):
            strategy[i] = STRATEGIES.index("scan_x")
        elif walks_after(at_y):
            strategy[i] = STRATEGIES.index("scan_y")
        elif walks_after(at_0):
            strategy[i] = STRATEGIES.index("scan_begin")
        else:
            strategy[i] = STRATEGIES.index("other")
    return {"n_jumps": jump.sum(axis=0), "n_moves": (cmd < STAY).sum(axis=0), "n_plus_x": plus_x.sum(axis=0),
            "last_active": last_active, "jump1": jump1, "jump2": jump2, "strategy": strategy, "cue_y": cue_y}


def summarize_stats(stats: list[dict]) -> dict:
    """Means of the counts and the fraction of each strategy over the episodes of several groups; mean_cue_y over the
    n_cue_y episodes that have compared steps (None without any)."""
    cat = {k: np.concatenate([s[k] for s in stats]) for k in stats[0]}
    n = len(cat["strategy"])
    has = np.isfinite(cat["cue_y"])
    return {"n": n, **{f"mean_{k}": float(cat[k].mean()) for k in ("n_jumps", "n_moves", "n_plus_x", "last_active")},
            "strategy": {s: float((cat["strategy"] == i).mean()) for i, s in enumerate(STRATEGIES)},
            "mean_cue_y": float(cat["cue_y"][has].mean()) if has.any() else None, "n_cue_y": int(has.sum())}
