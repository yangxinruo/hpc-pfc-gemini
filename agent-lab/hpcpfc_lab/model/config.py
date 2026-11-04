"""Configuration of the v1.1 model (model spec v1.1, appendix B).

Only the fields M0 uses are here; the others (exit-1 variants, velocity variants, the
sequence scaffold W_vh, PFC sizes, lesions) are added when a milestone implements them.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import torch

WRITE_RULES = ("rls", "hebb")
WTA_SCALES = ("module_mean_winner", "none")
LESIONS = ("none", "pfc_alone")
DTYPES = {"float64": torch.float64, "float32": torch.float32}


@dataclass(frozen=True)
class ModelConfig:
    """Parameters of the HPC side and its interface.

    periods, dim:     grid modules (2D torus, one-hot per module); lab 2D defaults
    n_h:              CA3 cells (N_h)
    conn_prob, theta: W_hg mask (Vector-HaSH's prune-with-replacement) and CA3 threshold
    n_s:              sensory cells (N_s)
    n_items:          objects in the vocabulary; BEGIN, END, FLOOR are appended (V + 3 rows of E)
    beta_clean:       inverse temperature of clean(), the modern Hopfield over the rows of E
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
    """

    periods: tuple[int, ...] = (3, 4, 5)
    dim: int = 2
    n_h: int = 400
    conn_prob: float = 0.6
    theta: float = 0.5
    mask: str = "vhash"
    n_s: int = 128
    n_items: int = 100
    beta_clean: float = 20.0
    write_rule: str = "rls"
    rls_delta: float = 0.01
    write_grad: bool = False
    d_r: int = 16
    beta_wta: float = 30.0
    wta_scale: str = "module_mean_winner"
    dtype: str = "float64"
    lesion: str = "none"

    def __post_init__(self):
        object.__setattr__(self, "periods", tuple(int(p) for p in self.periods))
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
