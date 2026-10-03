"""Hand-set PFCs for T1 (no training): the commands a perfect controller would send, with ideal
readouts. They stand for the best a trained PFC could do and use the interface a trained RNN will use.

HandsetT1      first form, "go k steps in direction d; what is there?"
               k steps of v = d, nothing in LEC (x = 0, so e = -s_hat); answer read from s_hat.
HandsetT1Cue   second form, variant 1 "jump by content": "from where X is, go k steps in d; what is
               there?" One pattern-completion step with X in LEC (MEC jumps to the recalled address;
               CA1 compares s_hat there with X), then k steps of v = d with LEC cleared.
HandsetT1Seek  second form, variant 2 "walk until it matches": "from here, going in d, after how many
               steps is X?" X stays in LEC as CA1's target (no pattern completion); v = d each step;
               stop at the first step whose mismatch estimate is <= theta; answer = steps taken.

Ideal readouts (not part of the model):
    answer     the candidate item (the environment's items) whose readback template
                   template_i = V^T [s_i; 0 - s_i]
               is nearest (Euclidean) to the readback received. With the full readback all templates
               have the same norm, so this is the matched filter argmax_i <s_i, s_hat>.
    mismatch   the estimate of ||e||^2 / Ns from the readback, for a known LEC content x: the readback
               expected at a perfect match is r* = V^T [x; 0], and r - r* = V^T [-e; e], so
                   mismatch = ||r - r*||^2 / (gain * 2 Ns)
               (exact for the full readback; for a random V of rank r an unbiased estimate whose
               relative spread is about sqrt(2 / r)).

Controls (each removes one component):
    HandsetT1.cut_velocity     v = 0: MEC stays at the start
    HandsetT1.cut_readback     the decoder receives zeros (it then always returns the candidate whose
                               template has the smallest norm)
    HandsetT1Cue.cut_cue       no pattern completion: MEC stays at the current position
    (variant 2's control, a target that was never stored, is set up by the check, not here)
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


def match_reference(readback: Readback, x: np.ndarray) -> np.ndarray:
    """The readback expected at a perfect match with LEC content x: r* = V^T [x; 0]."""
    return readback(np.concatenate([x, np.zeros_like(x)], axis=0))


def mismatch_estimate(readback: Readback, ca1_out: np.ndarray, x: np.ndarray | None = None,
                      ref: np.ndarray | None = None) -> np.ndarray:
    """PFC's estimate of ||e||^2 / Ns for each column, from the readback and the known LEC content x.
    ref = match_reference(readback, x) can be passed instead of x (PFC holds it while x is unchanged)."""
    if ref is None:
        ref = match_reference(readback, x)
    d = readback(ca1_out) - ref
    return np.einsum("ij,ij->j", d, d) / (readback.gain * ca1_out.shape[0])


@dataclass
class HandsetT1Cue:
    """Variant 1: jump to the landmark by content (pattern completion), then walk k steps."""

    readback: Readback
    candidates: np.ndarray                 # (Ns, L) items the answer is chosen from
    cut_cue: bool = False
    reader: HandsetT1 = field(init=False, repr=False)

    def __post_init__(self):
        self.reader = HandsetT1(self.readback, self.candidates)

    def cue_command(self, cue: np.ndarray, dim: int) -> Command:
        """The jump: X in LEC with pattern completion (cut_cue: nothing in LEC, MEC stays)."""
        v = np.zeros((cue.shape[1], dim), dtype=np.int64)
        if self.cut_cue:
            return Command(velocity=v)
        return Command(velocity=v, lec=cue, complete=True)

    def walk_command(self, direction: np.ndarray) -> Command:
        return Command(velocity=direction)

    def answer(self, ca1_out: np.ndarray) -> np.ndarray:
        return self.reader.answer(ca1_out)

    def recall_mismatch(self, ca1_out: np.ndarray, cue: np.ndarray) -> np.ndarray:
        """Mismatch between s_hat at the recalled address and the cue (~0 when recall is right)."""
        return mismatch_estimate(self.readback, ca1_out, cue)


@dataclass
class HandsetT1Seek:
    """Variant 2: walk in direction d with the target in LEC until the mismatch drops to theta."""

    readback: Readback
    theta: float = 1.0

    def command(self, direction: np.ndarray, target: np.ndarray) -> Command:
        return Command(velocity=direction, lec=target, complete=False)

    def reference(self, target: np.ndarray) -> np.ndarray:
        """r* for the target, computed once per walk (the target stays in LEC)."""
        return match_reference(self.readback, target)

    def mismatch(self, ca1_out: np.ndarray, target: np.ndarray | None = None,
                 ref: np.ndarray | None = None) -> np.ndarray:
        return mismatch_estimate(self.readback, ca1_out, target, ref)

    def arrived(self, ca1_out: np.ndarray, target: np.ndarray | None = None,
                ref: np.ndarray | None = None) -> np.ndarray:
        return self.mismatch(ca1_out, target, ref) <= self.theta
