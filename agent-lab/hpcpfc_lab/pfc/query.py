"""HPC of the I-query condition: an episodic key-value memory read by a softmax over its slots (docs/PLAN.md,
"接口条件", I-query; Zheng et al. 2025; the design confirmed with the user on 2026-10-05).

One slot per position of the environment's encoding walk: the L route positions of the room, with the same
placement of vocabulary items as the I-command bridge (pfc.bridge.HPCBatch), so both conditions store the same
episode:
    key_i   = [g_i / sqrt(M) ; s_i / sqrt(Ns)]    g_i the grid code where item s_i was experienced (M modules, one
                                                   active cell each: ||g|| = sqrt(M)); s_i the +-1 item (||s|| =
                                                   sqrt(Ns)); each part of unit norm, so the 3600 item dimensions do
                                                   not swamp the 50 grid dimensions
    value_i = [g_i ; s_i]                         the whole slot: a query by either part completes both
A read with attention weights a (n, L) returns
    g_hat = sum_i a_i g_i    (n, n_grid)   the address of what was read (the "address readback")
    s_hat = sum_i a_i s_i    (n, Ns)       the content, handed to PFC like CA1's s_hat in I-command
PFC's query q (n, n_grid + Ns) scores the slots,
    score_i = score_scale * (w_g q_g . g_i / sqrt(M) + w_s q_s . s_i / sqrt(Ns))
with (w_g, w_s) = (1, 1) for keys "grid_item" (main), (1, 0) for "grid" and (0, 1) for "item" (content-only keys,
the memory of Zheng et al.; a control). The attention is softmax(score) (soft) or the one-hot of its argmax (hard).
score_scale is a fixed gain: PFC sets the sharpness through the norm of q, so there is no separate temperature.

Everything is torch (float32) so that the scores carry gradients to the query. Slots are kept implicitly: the grid
part of the keys is shared by every trial in a room, and the item part goes through the vocabulary, (n, K) at a
time, never (n, L, Ns).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from hpcpfc_lab.pfc.bridge import Room

KEYS = ("grid_item", "grid", "item")


def key_weights(keys: str) -> tuple[float, float]:
    """(w_g, w_s) of the score for a key kind."""
    if keys not in KEYS:
        raise ValueError(f"unknown keys {keys!r}; expected one of {KEYS}")
    return {"grid_item": (1.0, 1.0), "grid": (1.0, 0.0), "item": (0.0, 1.0)}[keys]


def room_keys(room: Room) -> np.ndarray:
    """Grid codes g_i of the room's route positions, (L, n_grid): the address part of every slot."""
    return room.grid.encode(room.route).T


class QueryMemory:
    """The I-query memory for a batch of n trials, each with its own placement of the room.

    vocab (Ns, K) float32 tensor: the item vocabulary; env_items (n, L): vocabulary id bound at each route position of
    trial j's environment (as pfc.bridge.HPCBatch); keys: "grid_item", "grid" or "item"; score_scale: the fixed gain of
    the scores."""

    def __init__(self, room: Room, vocab: torch.Tensor, env_items: np.ndarray, keys: str = "grid_item",
                 score_scale: float = 1.0):
        env_items = np.asarray(env_items, dtype=np.int64)
        if env_items.ndim != 2 or env_items.shape[1] != room.n_positions:
            raise ValueError(f"env_items must be (n, {room.n_positions}), got {env_items.shape}")
        self.room = room
        self.vocab = vocab
        self.env_items = env_items
        self.ids = torch.from_numpy(env_items)
        self.keys = keys
        self.w_g, self.w_s = key_weights(keys)
        self.score_scale = float(score_scale)
        self.keys_g = torch.from_numpy(room_keys(room).astype(np.float32))      # (L, n_grid)
        self.n_modules = len(room.grid.periods)

    @property
    def n(self) -> int:
        return len(self.env_items)

    @property
    def n_grid(self) -> int:
        return self.keys_g.shape[1]

    @property
    def n_sensory(self) -> int:
        return self.vocab.shape[0]

    @property
    def n_key(self) -> int:
        """Dimension of keys and queries: n_grid + Ns."""
        return self.n_grid + self.n_sensory

    @property
    def n_slots(self) -> int:
        return self.keys_g.shape[0]

    def scores(self, q: torch.Tensor) -> torch.Tensor:
        """score_i of every slot, (n, L), for queries q (n, n_grid + Ns)."""
        out = torch.zeros(self.n, self.n_slots, dtype=q.dtype, device=q.device)
        if self.w_g:
            out = out + (q[:, :self.n_grid] @ self.keys_g.T) * (self.w_g / self.n_modules**0.5)
        if self.w_s:
            by_item = q[:, self.n_grid:] @ self.vocab                                  # (n, K)
            out = out + torch.gather(by_item, 1, self.ids) * (self.w_s / self.n_sensory**0.5)
        return self.score_scale * out

    def attention(self, scores: torch.Tensor, retrieval: str = "soft") -> torch.Tensor:
        """Attention weights (n, L): softmax of the scores, or the one-hot of their argmax (hard)."""
        if retrieval == "soft":
            return torch.softmax(scores, dim=1)
        if retrieval == "hard":
            return F.one_hot(scores.argmax(dim=1), self.n_slots).to(scores.dtype)
        raise ValueError(f"retrieval must be 'soft' or 'hard', got {retrieval!r}")

    def read(self, att: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(g_hat (n, n_grid), s_hat (n, Ns)) = sum_i a_i value_i for attention weights att (n, L)."""
        g = att @ self.keys_g
        w = torch.zeros(self.n, self.vocab.shape[1], dtype=att.dtype, device=att.device)
        w = w.scatter_add(1, self.ids, att)                       # weight of each vocabulary item (repeats sum)
        return g, w @ self.vocab.T

    def read_slots(self, slots) -> tuple[torch.Tensor, torch.Tensor]:
        """The values of one slot per trial (slots (n,) route indices), exactly: a read with one-hot attention."""
        slots = torch.as_tensor(np.asarray(slots, dtype=np.int64))
        rows = torch.arange(self.n)
        return self.keys_g[slots], self.vocab[:, self.ids[rows, slots]].T

    def item_at(self, slots) -> np.ndarray:
        """Vocabulary id stored in slot slots (n,) of each trial."""
        return self.env_items[np.arange(self.n), np.asarray(slots, dtype=np.int64)]


def vocab_tensor(vocab: np.ndarray) -> torch.Tensor:
    """The vocabulary (Ns, K) as a float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(vocab, dtype=np.float32))
