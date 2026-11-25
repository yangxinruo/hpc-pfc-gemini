"""v3-M3 follow-up: a trained PFC evaluated with some of what it reads from HPC removed (no training).

PFC's input of a step is [token, R_p x_perc, R_r x_rec, r, n, a_0, v_in, v_out] (model.pfc). The token is the task's
and x_perc the percept; the rest is read from HPC, in five blocks (READOUTS):

    x_rec     the object recalled by position (CA1's exit 2)
    r         exit 1, r = P_r h
    n         the mismatch between the percept and what is stored at this place
    blank     a_0, the null weight of the query by position ("nothing is stored here")
    heading   v_in and v_out, the headings stored on a landmark

RemovedReadouts wraps a PFC and replaces the named blocks in the state PFC reads, at every step of an episode, in one
of two ways (MODES):

    zero      the block is 0
    shuffle   the block is the one of another episode of the batch at the same step: its statistics stay, its relation
              to this episode goes. The donor of an episode is fixed for the batch (a permutation without fixed
              points); in a batch of merged groups it can be an episode of another rule or length

Only PFC's reading changes: HPC runs as it does, PFC's commands and cues still drive it, and the state the model keeps
is untouched. With nothing removed the wrapper is the PFC itself (same numbers).

This is not "PFC alone": that PFC was trained with the readouts, so what it does without them says which of them it
relies on, not what a PFC trained without them could do.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.tasks.seq import make_rng

READOUTS = {"x_rec": ("x_rec",), "r": ("r",), "n": ("n",), "blank": ("blank",), "heading": ("v_in", "v_out")}
MODES = ("zero", "shuffle")
SHUFFLE_KEY = 43     # random stream of the donors (after route_train's 40, 41, 42)


@dataclass(frozen=True)
class Condition:
    """One evaluated condition: the blocks of READOUTS that PFC does not get, and how they are replaced."""
    name: str
    remove: tuple = ()
    mode: str = "zero"

    def __post_init__(self):
        unknown = [r for r in self.remove if r not in READOUTS]
        if unknown:
            raise ValueError(f"condition {self.name!r}: unknown readouts {unknown}; expected some of {list(READOUTS)}")
        if self.mode not in MODES:
            raise ValueError(f"condition {self.name!r}: unknown mode {self.mode!r}; expected one of {MODES}")

    @classmethod
    def from_dict(cls, d: dict) -> Condition:
        return cls(name=str(d["name"]), remove=tuple(d.get("remove", ())), mode=str(d.get("mode", "zero")))


def donors(B: int, rng: np.random.Generator) -> np.ndarray:
    """(B,) the donor episode of every episode: a permutation without fixed points (B >= 2; B = 1 gives itself)."""
    order = rng.permutation(B)
    out = np.empty(B, dtype=np.int64)
    out[order] = np.roll(order, -1)
    return out


class RemovedReadouts:
    """`pfc` reading the state with the blocks `cond.remove` replaced (module docstring). The donors of the mode
    "shuffle" are drawn once per batch size from make_rng(seed, SHUFFLE_KEY, B)."""

    def __init__(self, pfc, cond: Condition, seed: int = 0):
        self.pfc = pfc
        self.cond = cond
        self.seed = int(seed)
        self.n_neurons = getattr(pfc, "n_neurons", 0)
        self.fields = tuple(f for name in cond.remove for f in READOUTS[name])
        self._donors: dict[int, torch.Tensor] = {}

    def read_state(self, st):
        """The state PFC reads."""
        if not self.fields:
            return st
        missing = [f for f in self.fields if getattr(st, f) is None]
        if missing:
            raise ValueError(f"the state has no {missing} (they exist with the slot memory and landmark headings)")
        if self.cond.mode == "zero":
            return dataclasses.replace(st, **{f: torch.zeros_like(getattr(st, f)) for f in self.fields})
        B = st.r.shape[0]
        if B not in self._donors:
            self._donors[B] = torch.as_tensor(donors(B, make_rng(self.seed, SHUFFLE_KEY, B)), device=st.r.device)
        idx = self._donors[B]
        return dataclasses.replace(st, **{f: getattr(st, f)[idx] for f in self.fields})

    def __call__(self, st, inp):
        return self.pfc(self.read_state(st), inp)


def paired(rows: list[dict], base: list[dict]) -> list[dict]:
    """rows against the rows of the intact PFC on the same episodes (final evaluations with keep_episodes), per
    (split, L, rule): n, the two accuracies, and the episodes that changed (right -> wrong, wrong -> right)."""
    key = lambda r: (r["split"], r["L"], r["rule"], r["delay_index"])
    by_key = {key(r): r for r in base}
    acc = {}
    for r in rows:
        b = by_key.get(key(r))
        if b is None or len(b["ok"]) != len(r["ok"]):
            raise ValueError(f"no row of the same episodes for {key(r)}")
        ok, ok0 = np.asarray(r["ok"], dtype=bool), np.asarray(b["ok"], dtype=bool)
        t = acc.setdefault((r["split"], r["L"], r["rule"]), {"n": 0, "correct": 0, "base": 0, "lost": 0, "gained": 0})
        t["n"] += len(ok)
        t["correct"] += int(ok.sum())
        t["base"] += int(ok0.sum())
        t["lost"] += int((ok0 & ~ok).sum())
        t["gained"] += int((~ok0 & ok).sum())
    return [{"split": s, "L": L, "rule": rule, **t, "acc": t["correct"] / t["n"], "base_acc": t["base"] / t["n"]}
            for (s, L, rule), t in sorted(acc.items())]


def evaluation_config(source_raw: dict, ab: dict, all_splits: bool) -> dict:
    """The source run's config with the evaluation's changes of the ablation config `ab`."""
    raw = copy.deepcopy(source_raw)
    if ab.get("resample_sets") is not None:
        raw.setdefault("route", {})["resample_sets"] = list(ab["resample_sets"])
    if ab.get("final_n") is not None:
        raw["eval"]["final_n"] = int(ab["final_n"])
    if ab.get("splits") is not None and not all_splits:
        unknown = [s for s in ab["splits"] if s not in raw["eval"]["splits"]]
        if unknown:
            raise ValueError(f"splits {unknown} are not among the run's {list(raw['eval']['splits'])}")
        raw["eval"]["splits"] = {s: spec for s, spec in raw["eval"]["splits"].items() if s in ab["splits"]}
    return raw
