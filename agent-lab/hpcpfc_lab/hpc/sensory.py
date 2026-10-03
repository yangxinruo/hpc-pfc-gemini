"""Sensory binding (LEC content) and recall through the scaffold.

    W_ps = P S^+    sensory -> place   (PLAN: E = H S^+)
    W_sp = S P^+    place -> sensory   (PLAN: D = S H^+)

Cue recall:     p = ReLU(W_ps s~) -> scaffold iterations -> s = sign(W_sp p)
Position recall: s^ = sign(W_sp ReLU(W_pg g - theta))  (the CA1 prediction path)

Follows FieteLab/VectorHaSH (commit c71317d, MIT): `pseudotrain_Wps`,
`pseudotrain_Wsp` in src/assoc_utils_np.py and `dynamics_gs_vectorized_patts`
in src/senstranspose_utils.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.hpc.scaffold import Rng, Scaffold, relu_threshold


def random_patterns(n_sensory: int, n_patterns: int, rng: Rng) -> np.ndarray:
    """Random +-1 items, shape (Ns, n_patterns) (Vector-HaSH: sign(randn(Ns, Npos)))."""
    return np.sign(rng.standard_normal((n_sensory, n_patterns)))


PINV_CUTOFFS = ("legacy", "rank")


def pinv(A: np.ndarray, cutoff: str = "legacy") -> np.ndarray:
    """Pseudo-inverse with an explicit cutoff for small singular values.

    "legacy": numpy's default (rcond = 1e-15 relative), as Vector-HaSH used; the
              regression tests reproduce the baseline with it.
    "rank":   max(M, N) * eps relative, the tolerance of np.linalg.matrix_rank.
              Needed when A is rank-deficient, e.g. items bound at several
              positions (aliasing): a singular value that is zero up to rounding
              (~1e-15 relative) can survive the legacy cutoff and add an arbitrary
              component to the pseudo-inverse.
    """
    if cutoff == "legacy":
        return np.linalg.pinv(A)
    if cutoff == "rank":
        return np.linalg.pinv(A, rtol=max(A.shape) * np.finfo(A.dtype).eps)
    raise ValueError(f"unknown pinv cutoff {cutoff!r}; expected one of {PINV_CUTOFFS}")


@dataclass
class SensoryBinding:
    W_ps: np.ndarray   # (Np, Ns)
    W_sp: np.ndarray   # (Ns, Np)

    @classmethod
    def fit(cls, S: np.ndarray, P: np.ndarray, cutoff: str = "legacy") -> SensoryBinding:
        """Bind items S (Ns, N) to place states P (Np, N) by pseudo-inverse (cutoff: see pinv)."""
        if S.shape[1] != P.shape[1]:
            raise ValueError(f"S and P need the same number of columns, got {S.shape} and {P.shape}")
        return cls(W_ps=P @ pinv(S, cutoff), W_sp=S @ pinv(P, cutoff))

    def place_from_sensory(self, s: np.ndarray) -> np.ndarray:
        """p = ReLU(W_ps s)."""
        return relu_threshold(self.W_ps @ s, 0.0)

    def sensory_from_place(self, p: np.ndarray) -> np.ndarray:
        """s = sign(W_sp p)."""
        return np.sign(self.W_sp @ p)


def recall_from_cue(scaffold: Scaffold, binding: SensoryBinding, s_cue: np.ndarray,
                    n_iter: int) -> dict[str, np.ndarray]:
    """Sensory cue -> place -> scaffold cleanup (n_iter >= 1) -> sensory readout."""
    p_in = binding.place_from_sensory(s_cue)
    p, g = scaffold.iterate(p_in, n_iter)
    return {"p_in": p_in, "g": g, "p": p, "s": binding.sensory_from_place(p)}


def recall_from_grid(scaffold: Scaffold, binding: SensoryBinding, g: np.ndarray) -> dict[str, np.ndarray]:
    """Grid state -> place -> predicted sensory pattern s^ = sign(W_sp p)."""
    p = scaffold.place(g)
    return {"p": p, "s": binding.sensory_from_place(p)}
