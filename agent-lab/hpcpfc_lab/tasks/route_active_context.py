"""Stage II-2a extension: minimal active PFC -> CA1 context selection.

Unlike task spec v2.1 (tasks.route_context), the task does NOT feed the queried environment id e_q to CA1 during the
delay or query phase:
    study 1       CA1 receives E1 (same as route_context)
    study 2       CA1 receives E2 (same as route_context)
    delay         CA1 stays in E2 (the last study environment; no premature switch to e_q)
    query         StepInput.env still holds E2 (zero leakage of e_q into CA1). Instead, the query token carries a
                  2-dim context rule one-hot [req_E1, req_E2] (TOKEN_DIM_ACTIVE_CTX = 17), and PFC outputs 2-class
                  ctx_logits (straight-through one-hot) to select between the episode's gain bank env_bank = [E1, E2].

Timing:
    At step t_query (held by real STAY for all rules including B0, so t_act = t_query + 1), PFC reads the query rule
    and emits ctx = E1 or E2; step t_query applies the selected gain to CA1 and produces the readout under e_q for
    step t_act. For A2 and B2, X is shown as obs on the same step t_query, just as in route_context.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.model.step import StepInput
from hpcpfc_lab.tasks.oracle import Labels
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_context import (
    CONTEXT_RULES,
    SCOPES,
    TOKEN_DIM_CONTEXT,
    ContextBatch,
    ContextParams,
    make_context_batch,
)
from hpcpfc_lab.tasks.route_context_oracle import ContextOracle
from hpcpfc_lab.tasks.route_cue import mask_cue
from hpcpfc_lab.tasks.route_oracle import ControllerParams

CTX_E1_INDEX = TOKEN_DIM_CONTEXT
CTX_E2_INDEX = TOKEN_DIM_CONTEXT + 1
TOKEN_DIM_ACTIVE_CTX = TOKEN_DIM_CONTEXT + 2

assert TOKEN_DIM_ACTIVE_CTX == 17


@dataclass
class ActiveContextBatch(ContextBatch):
    """Two-environment batch where PFC actively selects E1 vs E2 during query from env_bank."""

    env_bank: np.ndarray | None = None    # (B, 2) int64 [E1, E2] per episode

    @property
    def oracle_cls(self):
        return ActiveContextOracle

    @property
    def n_show(self) -> int:
        # Hold t_query for 1 step across A2, B0, and B2 so PFC's ctx output at t_query takes effect before t_act.
        return 1

    def step_input(self, t: int, dtype=torch.float64, device=None) -> StepInput:
        def ten(a, dt):
            return torch.as_tensor(a, dtype=dt, device=device)
        return StepInput(
            t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
            ten(self.token[t], dtype), torch.full((self.B,), t >= self.t_query, dtype=torch.bool, device=device),
            self.E_tensor(dtype, device), env=ten(self.env[t], torch.long),
            env_bank=None if self.env_bank is None else ten(self.env_bank, torch.long),
        )


def make_active_context_batch(rule: str, L: int, delay: int, B: int, rng: np.random.Generator, n_items: int,
                              prm: RouteParams, ctx_prm: ContextParams = ContextParams(), region: str = "train",
                              items: str = "train", env_set: str = "train", scope: str = "any",
                              E: np.ndarray | None = None, extra_slack: int = 0,
                              n_diff: int | None = None) -> ActiveContextBatch:
    """Build an ActiveContextBatch from make_context_batch without leaking e_q into StepInput.env."""
    base = make_context_batch(
        rule, L, delay, B, rng, n_items, prm, ctx_prm, region=region, items=items, env_set=env_set,
        scope=scope, E=E, extra_slack=extra_slack, n_diff=n_diff,
    )
    t_q = base.t_query
    if base.n_show == 0:
        # Insert 1 held context-switch step at t_query for B0 (move=STAY, obs=-1, write=False, query token on)
        T = base.T + 1
        obs = np.concatenate([base.obs[:t_q], np.full((1, B), -1, dtype=base.obs.dtype), base.obs[t_q:]], axis=0)
        move = np.concatenate([base.move[:t_q], np.full((1, B), STAY, dtype=base.move.dtype), base.move[t_q:]], axis=0)
        write = np.concatenate([base.write[:t_q], np.zeros((1, B), dtype=bool), base.write[t_q:]], axis=0)
        tok15 = np.concatenate([base.token[:t_q], base.token[t_q:t_q + 1], base.token[t_q:]], axis=0)
        T_q = base.T_q + 1
    else:
        T = base.T
        obs, move, write = base.obs.copy(), base.move.copy(), base.write.copy()
        tok15 = base.token.copy()
        T_q = base.T_q

    # Study 1 -> E1, Study 2 -> E2, Delay & Query -> stays in E2 (no e_q given to CA1 by the task!)
    env = np.empty((T, B), dtype=np.int64)
    env[:base.n_study1] = base.env_pair[:, 0][None, :]
    env[base.n_study1:] = base.env_pair[:, 1][None, :]

    # Append 2-dim query context rule [req_E1, req_E2]
    token = np.zeros((T, B, TOKEN_DIM_ACTIVE_CTX), dtype=np.float64)
    token[:, :, :TOKEN_DIM_CONTEXT] = tok15
    token[t_q:, ~base.query_is_e2, CTX_E1_INDEX] = 1.0
    token[t_q:, base.query_is_e2, CTX_E2_INDEX] = 1.0
    mask_cue(token, t_q, prm.cue_steps)

    return ActiveContextBatch(
        rule=base.rule, L=base.L, D=base.D, segments=base.segments, n_items=base.n_items, prm=base.prm,
        ctx_prm=base.ctx_prm, cols=base.cols, route1=base.route1, route2=base.route2, tokens1=base.tokens1,
        tokens2=base.tokens2, env_pair=base.env_pair, env_q=base.env_q, query_is_e2=base.query_is_e2,
        scope=base.scope, walk=base.walk, x_slot=base.x_slot, d=base.d, site_class=base.site_class,
        diff_scope=base.diff_scope, n_redraws=base.n_redraws, answers=base.answers, n_ans=base.n_ans,
        T_q=T_q, obs=obs, move=move, write=write, env=env, token=token, n_from_set=base.n_from_set, E=base.E,
        env_bank=base.env_pair.copy(),
    )


class ActiveContextOracle(ContextOracle):
    """Scripted controller for ActiveContextBatch: outputs ctx = E1/E2 on every query step (from t_query on)."""

    def __init__(self, batch: ActiveContextBatch, model, prm: ControllerParams = ControllerParams()):
        super().__init__(batch, model, prm)
        self.ctx_target = batch.query_is_e2.astype(np.int64)

    def label(self, t: int, rd) -> Labels | None:
        lab = super().label(t, rd)
        if lab is None:
            return None
        lab.ctx = self.ctx_target.copy()
        return lab


class OverrideCtxPFC:
    """Causal control wrapper replacing PFCOut.ctx_logits on query steps.

    mode:
        "fixed_e1"  always select E1 (slot 0)
        "fixed_e2"  always select E2 (slot 1; simulates ignoring active context control and staying in study 2)
        "flip"      invert PFC's context choice (E1 <-> E2)
    """

    MODES = ("fixed_e1", "fixed_e2", "flip")

    def __init__(self, inner, mode: str = "fixed_e2", scale: float = 10.0):
        if mode not in self.MODES:
            raise ValueError(f"unknown override mode {mode!r}; expected one of {self.MODES}")
        self.inner = inner
        self.mode = mode
        self.scale = float(scale)
        self.n_neurons = getattr(inner, "n_neurons", 0)

    def __call__(self, st, inp) -> PFCOut:
        out = self.inner(st, inp)
        if inp.query is None or not bool(inp.query.any()):
            return out
        B, dt, dev = out.cmd_logits.shape[0], out.cmd_logits.dtype, out.cmd_logits.device
        if self.mode == "fixed_e1":
            idx = torch.zeros(B, dtype=torch.long, device=dev)
        elif self.mode == "fixed_e2":
            idx = torch.ones(B, dtype=torch.long, device=dev)
        else:
            if out.ctx_logits is None:
                raise ValueError("flip mode requires inner PFC to emit ctx_logits")
            idx = 1 - out.ctx_logits.argmax(dim=-1)
        new_ctx = onehot_logits(idx, 2, scale=self.scale, dtype=dt)
        if out.ctx_logits is not None and not bool(inp.query.all()):
            new_ctx = torch.where(inp.query.unsqueeze(-1), new_ctx, out.ctx_logits)
        return PFCOut(
            out.cmd_logits, out.cue_logits, out.y, out.z, out.w_logits,
            ctx_logits=new_ctx, imit_cmd_logits=out.imit_cmd_logits,
            imit_cue_logits=out.imit_cue_logits, imit_ctx_logits=out.imit_ctx_logits,
        )

    def observe(self, t: int, out) -> None:
        obs = getattr(self.inner, "observe", None)
        if obs is not None:
            obs(t, out)


def init_active_ctx_from_checkpoint(path, model, pfc, ctx_col_std: float = 0.0) -> dict:
    """Load parameters from a v3-M3 (TOKEN_DIM=14) or context (TOKEN_DIM=15) checkpoint into an active-context
    GRUPFC (TOKEN_DIM_ACTIVE_CTX=17, W_ctx newly initialized), zero-initializing added token / blank_strict columns
    (with optional Gaussian symmetry-breaking std `ctx_col_std` on the [req_E1, req_E2] columns)."""
    from hpcpfc_lab.tasks.route import TOKEN_DIM
    from hpcpfc_lab.tasks.train import trainable

    ck = torch.load(path, weights_only=False)
    old = ck["params"]
    params = dict(trainable(model, pfc))
    unknown = sorted(set(old) - set(params))
    if unknown:
        raise KeyError(f"{path}: parameters {unknown} are not in the model")
    cfg = model.cfg
    base_non_tok = 2 * cfg.d_read + cfg.d_r + (1 + int(cfg.blank_to_pfc) + (4 if cfg.heading == "landmark" else 0))
    info = {"path": str(path), "step": int(ck["step"]), "copied": [], "widened": [],
            "new": sorted(set(params) - set(old))}
    with torch.no_grad():
        for name, value in old.items():
            p = params[name]
            if p.shape == value.shape:
                p.copy_(value)
                info["copied"].append(name)
            elif name == "pfc.gru.weight_ih" and p.shape[0] == value.shape[0] and p.shape[1] > value.shape[1]:
                old_in = value.shape[1]
                # Deduce (old_tok, old_has_strict)
                old_tok, old_non_tok = None, None
                for cand_tok in (TOKEN_DIM, TOKEN_DIM_CONTEXT, TOKEN_DIM_ACTIVE_CTX):
                    for extra_strict in (0, 1):
                        if old_in == cand_tok + base_non_tok + extra_strict:
                            old_tok, old_non_tok = cand_tok, base_non_tok + extra_strict
                            break
                    if old_tok is not None:
                        break
                if old_tok is None or pfc.token_dim < old_tok:
                    raise ValueError(f"{path}: unexpected weight_ih input dim {old_in}")
                p.zero_()
                p[:, :old_tok] = value[:, :old_tok]
                p[:, pfc.token_dim:pfc.token_dim + old_non_tok] = value[:, old_tok:old_tok + old_non_tok]
                if ctx_col_std > 0.0 and old_tok <= CTX_E1_INDEX:
                    p[:, CTX_E1_INDEX:TOKEN_DIM_ACTIVE_CTX].normal_(0.0, float(ctx_col_std))
                info["widened"].append(name)
            else:
                raise ValueError(f"{path}: {name} shape {tuple(value.shape)} incompatible with {tuple(p.shape)}")
    return info
