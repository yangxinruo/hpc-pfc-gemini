"""Capacity and load in externally cued recall at a single site in V3.5.

One event presents a context and optionally a symbol. A percept write occurs only
during study. At query the environment cues a context and requests a response.
The answer PFC consumes the resulting native readouts one tick after presentation.
The schedule controls the address and write phase, independently of the answer.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.pfc import GRUPFC, IdlePFC
from hpcpfc_lab.model.step import StepInput, step


def nested_model(spec, seed, copies, contexts, block_size, extra_gain_offset=0):
    """Add independent log-normal gain blocks while keeping the native reference block.

    Each block uses the native gain generator with disjoint environment IDs.
    Indexing per CA3 cell preserves every existing copy under expansion.
    """
    model = build_model(replace(spec, ca1_copies=copies), seed)
    if copies == block_size:
        return model
    reference = build_model(replace(spec, ca1_copies=block_size), seed)
    for context in range(contexts):
        blocks = [reference.env_gain(torch.tensor([context + offset * contexts
                                                   + (extra_gain_offset if offset else 0)]), 1)
                  .reshape(model.n_h, block_size)
                  for offset in range((copies + block_size - 1) // block_size)]
        model._gain_cache[context] = torch.cat(blocks, dim=1)[:, :copies].reshape(-1)
    return model


def make_model(cfg, copies):
    spec = preset_config("v3.5", phasor_side=cfg["arena_side"], n_items=cfg["n_symbols"],
                         n_z=cfg["hidden"])
    return nested_model(spec, cfg["hpc_seed"], copies, cfg["n_contexts"], cfg["train_copies"],
                        cfg.get("extra_gain_offset", 0))


@dataclass
class Episodes:
    contexts: np.ndarray
    values: np.ndarray
    order: np.ndarray
    sites: np.ndarray

    @property
    def target(self):
        return np.take_along_axis(self.values, self.order, axis=1)

    def select(self, idx):
        return Episodes(self.contexts[idx], self.values[idx], self.order[idx], self.sites[idx])


def draw(cfg, length, split):
    rng = np.random.default_rng([cfg[f"{split}_seed"], length])
    count = cfg[f"{split}_per_length"]
    if not 1 <= length <= cfg["n_contexts"]:
        raise ValueError("Length must fit the distinct public context alphabet")
    contexts = rng.random((count, cfg["n_contexts"])).argsort(axis=1)[:, :length]
    order = rng.random((count, length)).argsort(axis=1)
    sites = np.asarray(cfg[f"{split}_sites"])
    return Episodes(contexts, rng.integers(cfg["n_symbols"], size=order.shape), order,
                    sites[np.arange(count) % len(sites)])


@dataclass
class Events:
    public: torch.Tensor
    hpc: torch.Tensor
    keys: torch.Tensor

    def select(self, index):
        return Events(self.public[:, index], self.hpc[:, index], self.keys[index])


def public_inputs(model, ep, n_contexts):
    batch, length = ep.values.shape
    queries = np.take_along_axis(ep.contexts, ep.order, axis=1)
    ids = torch.from_numpy(np.concatenate((ep.contexts, queries), axis=1).T.copy())
    obs = torch.from_numpy(np.concatenate((ep.values, np.full_like(ep.values, -1)), axis=1).T.copy())
    phase = (torch.arange(2 * length) >= length).expand(batch, -1).T
    cue = torch.cat((F.one_hot(ids, n_contexts), phase.unsqueeze(-1)), dim=-1)
    public = torch.cat((cue, model.cortex.perc(obs.flatten()).reshape(2 * length, batch, -1)), dim=-1)
    return ids, obs, public.float()


@torch.no_grad()
def encode(model, ep, n_contexts):
    """The normal V3.5 percept-write and read-by-position steps with public context."""
    batch, length = ep.values.shape
    ids, obs, public = public_inputs(model, ep, n_contexts)
    state = model.init_state(ep.sites)
    idle = IdlePFC(batch, model.cfg.n_vocab, model.cfg.torch_dtype)
    signals = []
    for tick in range(2 * length):
        inp = StepInput.make(tick, batch, obs=obs[tick], move=STAY, write=tick < length, env=ids[tick])
        state, _ = step(model, idle, state, inp)
        signals.append(torch.cat((state.x_rec, state.r, state.n[:, None], state.blank[:, None],
                                  state.v_in, state.v_out), dim=1))
    return Events(public, torch.stack(signals).float(), state.mem.n_keys)


def bank(model, ep, cfg):
    chunks = [encode(model, ep.select(slice(i, i + cfg["feature_batch"])), cfg["n_contexts"])
              for i in range(0, len(ep.sites), cfg["feature_batch"])]
    return Events(torch.cat([c.public for c in chunks], dim=1),
                  torch.cat([c.hpc for c in chunks], dim=1), torch.cat([c.keys for c in chunks]))


def decoder(model, events):
    """Untrained four-way content decoder. No task labels or controller input."""
    length = len(events.public) // 2
    rec = events.hpc[length:, :, :model.n_s]
    return (rec @ model.cortex.E[:model.cfg.n_items].float().T).argmax(-1).T


class RecallPolicy(nn.Module):
    """Native GRUPFC input projections, GRUCell and tied answer head, or a pure GRU.

    Both arms receive identical public context, phase and sensory observations.
    The pure arm has no hippocampal argument or read projection in its input path.
    """

    def __init__(self, model, cfg, pure=False):
        super().__init__()
        spec = replace(model.cfg, dtype="float32")
        self.token_dim = cfg["n_contexts"] + 1
        self.n_s = model.n_s
        self.pure = pure
        self.register_buffer("alphabet", model.cortex.E[:cfg["n_symbols"]].float())
        native = GRUPFC(spec, model.cortex.E, self.token_dim, 0)
        self.percept = native.R_p
        if pure:
            public_dim = self.token_dim + spec.d_read
            budget = sum(p.numel() for m in (native.gru, native.R_r, native.U_y) for p in m.parameters())
            def cost(h):
                return 3 * h * (h + public_dim + 2) + h * self.n_s
            width = min(range(1, 3 * spec.n_z), key=lambda h: abs(cost(h) - budget))
            self.cell = nn.GRUCell(public_dim, width)
            self.answer = nn.Linear(width, self.n_s, bias=False)
        else:
            self.recall = native.R_r
            self.cell = native.gru
            self.answer = native.U_y
        self.beta = spec.head_beta

    def inputs(self, public, hpc=None):
        token, sensory = public.split((self.token_dim, self.n_s), dim=-1)
        inputs = [token, self.percept(sensory)]
        if self.pure:
            if hpc is not None:
                raise ValueError("Pure GRU only accepts public observations")
        else:
            inputs.extend((self.recall(hpc[:, :, :self.n_s]), hpc[:, :, self.n_s:]))
        return torch.cat(inputs, dim=-1)

    def advance(self, x, z, sigma):
        z = self.cell(x, z)
        if sigma:
            z = z + sigma * torch.randn_like(z)
        return z

    def report(self, states):
        return self.beta * self.answer(states) @ self.alphabet.T

    def forward(self, public, hpc=None, sigma=0.0):
        x = self.inputs(public, hpc)
        z = x.new_zeros(x.shape[1], self.cell.hidden_size)
        states = []
        for tick, row in enumerate(x.unbind()):
            z = self.advance(row, z, sigma)
            if tick >= len(x) // 2:
                states.append(z)
        return self.report(torch.stack(states))
