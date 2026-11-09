"""Configuration of the v1.1 model (model spec v1.2, appendix B).

Only the fields an implemented milestone uses are here (M0: the HPC side; M1: lesion; M2: the GRU PFC; v2-M0: the
phasor MEC of the v2.0 line, docs/PLAN.md "v2.0 探索线");
the others (exit-1 variants, velocity variants, the sequence scaffold W_vh, the write candidates) are
added when a milestone implements them.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import torch

MEC_KINDS = ("onehot", "phasor")
WRITE_RULES = ("rls", "hebb")
WTA_SCALES = ("module_mean_winner", "none")
LESIONS = ("none", "pfc_alone")
DTYPES = {"float64": torch.float64, "float32": torch.float32}


@dataclass(frozen=True)
class ModelConfig:
    """Parameters of the HPC side and its interface.

    mec:              "onehot" (v1.2, default): Vector-HaSH's one-hot modules on the torus, with the fields periods,
                      conn_prob, theta, mask, beta_wta, wta_scale; "phasor" (v2.0): the hexagonal phasor grid of
                      model.mec_phasor on the plane, with the phasor_* fields (those six one-hot fields are not used)
    periods, dim:     grid modules (2D torus, one-hot per module); lab 2D defaults
    n_h:              CA3 cells (N_h)
    conn_prob, theta: W_hg mask (Vector-HaSH's prune-with-replacement) and CA3 threshold
    n_s:              sensory cells (N_s)
    n_items:          objects in the vocabulary; BEGIN, END, FLOOR are appended (V + 3 rows of E)
    beta_clean:       inverse temperature of clean(), the modern Hopfield over the rows of E
    beta_clean_bwd:   None: clean's backward pass is the exact gradient of the forward softmax (beta_clean);
                      a number: the forward value stays clean() at beta_clean, the backward pass is the gradient of
                      clean() at this beta (straight-through style surrogate; M2d's backward-beta diagnostic)
    write_rule:       "rls" (online pseudo-inverse) or "hebb" (W <- W + y x^T / |x|^2)
    rls_delta:        RLS starts from P_0 = I / delta
    write_grad:       False: the inputs of a write are detached (spec: the first version needs no
                      gradient through writes); the writes are out of place either way
    d_r:              rank of exit 1, r = P h (learned)
    beta_wta:         inverse temperature of the softmax in the jump WTA's backward pass
    wta_scale:        "module_mean_winner": before that softmax, each module's input is divided by the
                      mean winning value over all scaffold states (agent-lab/handoffs/2026-11-01_v11-m0-hpc-torch.md);
                      "none": raw input. The forward WTA (argmax) does not depend on it.
    dtype:            "float64" (default; RLS accumulates rounding errors in float32) or "float32"
    lesion:           "none" or "pfc_alone" (spec section 6: in the query phase PFC reads x_rec = r = n = 0
                      and its commands have no effect). HPC alone is a fixed driver in place of PFC
                      (hpcpfc_lab.tasks.oracle.HPCAlonePFC), not a lesion of the model.
    blank_tau:        None: off. A number (M3 training, user 2026-11-06): READ reports BLANK where the address is
                      new, x_rec = 0 ("nothing recalled") where the address novelty nu(h) = delta h^T P h / |h|^2 of
                      W_sh (before the step's write) exceeds blank_tau (model spec 6.3; RLS only). Agent's choice
                      of the simplest form; alternatives: a BLANK marker row of E, or nu as an input of PFC.

    PFC (spec 3.7; model.pfc.GRUPFC):
    n_z:              GRU units (N_z)
    d_read:           rank of R_p (reads x_perc) and R_r (reads x_rec)
    noise_sigma:      z_t = GRU(z_{t-1}, input) + sigma eps_t, in training and evaluation; 0 switches it off
    activity_cost:    lambda_z of the loss term lambda_z mean ||z_t||^2
    tie_item_heads:   True: cue logits and item-answer logits are head_beta * E U z (bound to E, decisions
                      2026-11-02); False: plain linear heads over the V + 3 classes
    head_beta:        beta of the tied heads (U is trained, so it only sets U's scale)
    n_scale:          PFC reads n_scale * n; the default N_s makes it ||e||^2, of order 1 (two different
                      items give n = 2 / N_s)

    Phasor MEC and its CA3 (mec = "phasor"; decisions 2026-11-08):
    phasor_periods:   grid periods in cells, smallest first (default 8 .. 32, ratio sqrt 2; the planned fallback 5.7 .. 32 was
                      not needed once CA3 is 10% active, user 2026-11-08)
    phasor_side:      the square of the plane holding the lattice points (60: the 3600 points of v1.2's torus)
    phasor_active:    CA3 threshold theta = the (1 - phasor_active) quantile of W_hg g over all cells and lattice points
                      (W_hg dense Gaussian, no mask), so about this fraction of h is nonzero. Default 10% (user 2026-11-08,
                      after the v2-M0 sweep: at the planned 3% only 84% of lattice points jump back to themselves)
    phasor_ridge:     W_gh = the ridge fit of g from h over all lattice points, regularizer phasor_ridge * trace(H^T H) / N_h
    """

    mec: str = "onehot"
    periods: tuple[int, ...] = (3, 4, 5)
    dim: int = 2
    n_h: int = 400
    conn_prob: float = 0.6
    theta: float = 0.5
    mask: str = "vhash"
    n_s: int = 128
    n_items: int = 100
    beta_clean: float = 20.0
    beta_clean_bwd: float | None = None
    write_rule: str = "rls"
    rls_delta: float = 0.01
    write_grad: bool = False
    d_r: int = 16
    beta_wta: float = 30.0
    wta_scale: str = "module_mean_winner"
    dtype: str = "float64"
    lesion: str = "none"
    blank_tau: float | None = None
    n_z: int = 128
    d_read: int = 32
    noise_sigma: float = 0.05
    activity_cost: float = 1e-4
    tie_item_heads: bool = True
    head_beta: float = 1.0
    n_scale: float = 128.0
    phasor_periods: tuple[float, ...] = (8.0, 11.3, 16.0, 22.6, 32.0)
    phasor_side: int = 60
    phasor_active: float = 0.10
    phasor_ridge: float = 1e-4

    def __post_init__(self):
        object.__setattr__(self, "periods", tuple(int(p) for p in self.periods))
        object.__setattr__(self, "phasor_periods", tuple(float(p) for p in self.phasor_periods))
        if self.mec not in MEC_KINDS:
            raise ValueError(f"unknown mec {self.mec!r}; expected one of {MEC_KINDS}")
        if not self.phasor_periods or min(self.phasor_periods) <= 0:
            raise ValueError(f"phasor_periods must be positive, got {self.phasor_periods}")
        if not 0 < self.phasor_active < 1 or self.phasor_ridge < 0 or self.phasor_side < 1:
            raise ValueError("need 0 < phasor_active < 1, phasor_ridge >= 0, phasor_side >= 1")
        if self.dim != 2:
            raise ValueError(f"the v1.1 MEC is 2D, got dim {self.dim}")
        if self.write_rule not in WRITE_RULES:
            raise ValueError(f"unknown write_rule {self.write_rule!r}; expected one of {WRITE_RULES}")
        if self.wta_scale not in WTA_SCALES:
            raise ValueError(f"unknown wta_scale {self.wta_scale!r}; expected one of {WTA_SCALES}")
        if self.dtype not in DTYPES:
            raise ValueError(f"unknown dtype {self.dtype!r}; expected one of {tuple(DTYPES)}")
        if self.lesion not in LESIONS:
            raise ValueError(f"unknown lesion {self.lesion!r}; expected one of {LESIONS}")
        if self.beta_clean_bwd is not None and self.beta_clean_bwd <= 0:
            raise ValueError(f"beta_clean_bwd must be > 0 or None, got {self.beta_clean_bwd}")
        if self.blank_tau is not None and (self.write_rule != "rls" or self.blank_tau <= 0):
            raise ValueError("blank_tau needs write_rule 'rls' and a value > 0 (or None)")
        if self.noise_sigma < 0 or self.activity_cost < 0:
            raise ValueError("noise_sigma and activity_cost must be >= 0")

    @property
    def n_vocab(self) -> int:
        """Rows of E: the objects plus BEGIN, END, FLOOR."""
        return self.n_items + 3

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]

    def replace(self, **changes) -> ModelConfig:
        return dataclasses.replace(self, **changes)


def model_config_from_dict(data: dict, source: str = "config") -> ModelConfig:
    """Build a ModelConfig from a dict. Keys starting with '_' (comments) are ignored."""
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    kwargs = {k: v for k, v in data.items() if not k.startswith("_")}
    unknown = set(kwargs) - fields
    if unknown:
        raise ValueError(f"unknown model config keys in {source}: {sorted(unknown)}")
    return ModelConfig(**kwargs)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
