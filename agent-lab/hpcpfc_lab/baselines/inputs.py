"""What a baseline reads and how its answers are scored (user 2026-11-18: "the raw per-step input").

Every step t of an episode (the main network's time axis) the baseline reads

    x_t = [tau_t | e(obs_{t-1}) | onehot(move_{t-1})]          TOKEN_DIM + N_s + 5 numbers

    tau_t           the task token of step t (tasks.route: phase, rule, k / k_scale, d), as PFC reads it
    e(obs_{t-1})    the embedding of the item seen on step t - 1 (the episode's own embedding, tasks.mixed), 0 if
                    nothing was seen; BEGIN and END are the fixed marker rows
    move_{t-1}      the real move of step t - 1 (east, west, north, south, stay), 0 where PFC's command drives MEC
                    (the query from t_act on) and on step 0

The item and the move come one step late because PFC reads its readouts one step late (model.pfc: x_perc and the
headings of step t - 1 reach the GRU on step t), so on every step a baseline knows what PFC alone knows about the
world. Nothing of HPC is read (no x_rec, r, n, a_0, headings) and no absolute position: the move sequence is all a
baseline has to place the landmarks. So "test region" is the training distribution shifted by four sites, and B0 (what
is stored where I stop) is a real memory task here, not given away as for PFC alone.

Answers, loss and score are PFC alone's (tasks.route_alone): the answers start on each episode's t_act (replay rules:
one per step, L + 2 of them; single answers: one), each episode is cut after its last scored step, the loss is the mean
over episodes of the mean cross-entropy over its scored steps, and an episode is right when every scored answer is.
The answer head is bound to the episode's embedding as PFC's (y_v = beta E_v . U h): objects are drawn afresh every
episode, so an answer can only be named by its vector.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.mec import MOVES
from hpcpfc_lab.tasks.rollout import _episode_mean, _masked_ce
from hpcpfc_lab.tasks.route import TOKEN_DIM
from hpcpfc_lab.tasks.route_alone import AloneBatch
from hpcpfc_lab.tasks.route_mixed import RouteMixedBatch

N_MOVES_IN = len(MOVES)          # east, west, north, south, stay

DTYPES = {"float32": torch.float32, "float64": torch.float64}


def input_dim(n_s: int, token_dim: int = TOKEN_DIM) -> int:
    return token_dim + n_s + N_MOVES_IN


def episode_E(mb: RouteMixedBatch, E_fixed: np.ndarray) -> np.ndarray:
    """(B, V + 3, N_s): each episode's own embedding, the fixed one where the batch has none."""
    if mb.E is not None:
        return np.asarray(mb.E)
    E_fixed = np.asarray(E_fixed)
    return np.broadcast_to(E_fixed, (mb.B,) + E_fixed.shape)


def encode_inputs(mb: RouteMixedBatch, E_fixed: np.ndarray, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """The inputs x (T, B, input_dim) of the module docstring and the episodes' embeddings (B, V + 3, N_s)."""
    T, B = mb.T, mb.B
    E = episode_E(mb, E_fixed)
    obs_prev = np.full((T, B), -1, dtype=np.int64)
    obs_prev[1:] = mb.obs[:-1]
    move_prev = np.full((T, B), -1, dtype=np.int64)
    move_prev[1:] = mb.move[:-1]
    seen = obs_prev >= 0
    percept = E[np.arange(B)[None, :], np.maximum(obs_prev, 0)] * seen[..., None]          # (T, B, N_s)
    moved = (move_prev >= 0) & (move_prev < N_MOVES_IN)
    move_1h = np.zeros((T, B, N_MOVES_IN))
    tt, bb = np.nonzero(moved)
    move_1h[tt, bb, move_prev[tt, bb]] = 1.0
    x = np.concatenate([mb.token, percept, move_1h], axis=-1)
    return torch.as_tensor(x, dtype=dtype), torch.as_tensor(E, dtype=dtype)


class TiedAnswerHead(nn.Module):
    """y_v = beta E_v . U h over the V + 3 items of the episode's embedding E (PFC's tied answer head)."""

    def __init__(self, d_h: int, n_s: int, beta: float = 1.0, dtype=torch.float32):
        super().__init__()
        self.U = nn.Linear(d_h, n_s, bias=False, dtype=dtype)
        self.beta = float(beta)

    def forward(self, h: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        """h (T, B, d_h), E (B, V + 3, N_s) -> logits (T, B, V + 3)."""
        return self.beta * torch.einsum("tbn,bvn->tbv", self.U(h), E)


def answer_loss(y: torch.Tensor, ab: AloneBatch) -> torch.Tensor:
    """Mean over episodes of the mean cross-entropy over the episode's scored steps (tasks.route_alone)."""
    scored = ab.scored
    per_episode, _ = _episode_mean(_masked_ce(y, ab.target, scored), scored)
    return per_episode.mean()


def answers_given(y: torch.Tensor) -> np.ndarray:
    """The answer given on each step (T, B): the argmax over the V + 3 items."""
    return y.argmax(dim=-1).cpu().numpy()


def make_predict(net: nn.Module, E_fixed: np.ndarray, dtype=torch.float32, **kw):
    """A function AloneBatch -> the answers given (T, B), for tasks.route_alone.run_alone_eval(predict=...).
    kw go to net's forward (the DNC's number of memory slots)."""

    def predict(ab: AloneBatch) -> np.ndarray:
        was = net.training
        net.eval()
        try:
            with torch.no_grad():
                x, E = encode_inputs(ab.mb, E_fixed, dtype)
                return answers_given(net(x, E, **kw))
        finally:
            net.train(was)

    return predict
