"""Configuration of the minimal Vector-HaSH model."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

MASK_KINDS = ("vhash",)


@dataclass(frozen=True)
class HPCConfig:
    """Parameters of the grid / place / sensory model.

    periods:    grid period of each module (linear size; a module has period**dim cells)
    dim:        1 (ring) or 2 (torus)
    n_place:    number of place (hippocampal) cells, Np
    conn_prob:  nominal grid -> place connection probability c
    theta:      place threshold; p = ReLU(W_pg g - theta)
    n_iter:     scaffold iterations p -> g -> p during recall
    n_sensory:  number of sensory cells Ns (None: not used)
    mask:       how the sparse W_pg mask is drawn; only "vhash" (Vector-HaSH's
                prune-with-replacement, see scaffold.sparse_mask) exists so far
    """

    periods: tuple[int, ...]
    dim: int
    n_place: int
    conn_prob: float
    theta: float
    n_iter: int = 1
    n_sensory: int | None = None
    mask: str = "vhash"

    def __post_init__(self):
        object.__setattr__(self, "periods", tuple(int(p) for p in self.periods))
        if self.mask not in MASK_KINDS:
            raise ValueError(f"unknown mask kind {self.mask!r}; expected one of {MASK_KINDS}")

    def replace(self, **changes) -> HPCConfig:
        return dataclasses.replace(self, **changes)


def config_from_dict(data: dict, source: str = "config") -> HPCConfig:
    """Build an HPCConfig from a dict. Keys starting with '_' (comments) are ignored."""
    fields = {f.name for f in dataclasses.fields(HPCConfig)}
    kwargs = {k: v for k, v in data.items() if not k.startswith("_")}
    unknown = set(kwargs) - fields
    if unknown:
        raise ValueError(f"unknown config keys in {source}: {sorted(unknown)}")
    return HPCConfig(**kwargs)


def load_config(path: str | Path) -> HPCConfig:
    """Read an HPCConfig from JSON. Keys starting with '_' (comments) are ignored."""
    return config_from_dict(json.loads(Path(path).read_text()), source=str(path))
