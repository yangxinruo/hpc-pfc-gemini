"""Hand-set PFC for T1's first form (no training): "go k steps in direction d; what is there?".

Commands: at each of the k steps, imagined velocity = d (one unit move per step, counted by the
controller), mode = retrieve, nothing in LEC (x = 0, so e = -s_hat and the answer is read from
s_hat).

Answer: an ideal decoder, not part of the model. It knows the readback of every candidate item
(the environment's items) and returns the one nearest (Euclidean) to the readback it receives:
    template_i = V^T [s_i; 0 - s_i]
With the full readback all templates have the same norm, so this is the matched filter
argmax_i <s_i, s_hat>. It stands for the best a trained PFC readout could do.

Controls (each removes one component):
    cut_velocity  the controller sends v = 0: MEC stays at the start
    cut_readback  the decoder receives zeros instead of the readback (it then always returns the
                  candidate whose template has the smallest norm)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hpcpfc_lab.interface import Command, Readback


@dataclass
class HandsetT1:
    readback: Readback
    candidates: np.ndarray                 # (Ns, L) items the answer is chosen from
    cut_velocity: bool = False
    cut_readback: bool = False
    templates: np.ndarray = field(init=False, repr=False)       # (rank, L)
    _tsq: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        S = self.candidates
        self.templates = self.readback(np.concatenate([S, -S], axis=0))
        self._tsq = np.einsum("ij,ij->j", self.templates, self.templates)

    def command(self, direction: np.ndarray) -> Command:
        """The command of every one of the k steps: v = d (or 0 with cut_velocity)."""
        v = np.zeros_like(direction) if self.cut_velocity else direction
        return Command(velocity=v, mode="retrieve", lec=None)

    def answer(self, ca1_out: np.ndarray) -> np.ndarray:
        """Index of the nearest candidate template to the readback of each column of ca1_out."""
        r = self.readback(ca1_out)
        if self.cut_readback:
            r = np.zeros_like(r)
        d2 = self._tsq[:, None] - 2 * self.templates.T @ r          # + ||r||^2, the same for every i
        return np.argmin(d2, axis=0)
