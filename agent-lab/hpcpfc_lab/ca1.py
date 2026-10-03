"""CA1 comparison layer (docs/PLAN.md, "CA1 比较层"). Nothing here learns.

CA1 compares what CA3 predicts for the current grid address with what arrives
directly from EC3 (the principle of Chen et al. 2024). The prediction comes from
path integration plus the one-shot binding, not from a trained CA3 network:

    h     = ReLU(W_pg g - theta)     CA3: index of the address g      (PLAN: h = ReLU(A g - theta))
    s_hat = W_sp h                   CA3 -> CA1: what memory says is here (PLAN: s_hat = D h)
    e     = x - s_hat                x: the input arriving through EC3
    CA1 output = [s_hat; e]

s_hat is linear (no sign): W_sp = S P^+ is already written by the binding and plays
the role of Chen's CA3 -> CA1 weights. At a bound position whose place state is in
the span of the stored ones, s_hat is exactly the stored +-1 item.

The mode (read / write, given by PFC) only decides what x is:
    encode    x = the current observation; e is a novelty signal (~0 where familiar)
    retrieve  x = the target content PFC placed in LEC; e says whether the imagined
              position holds the target (~0 on arrival)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hpcpfc_lab.hpc.episode import EpisodeMemory
from hpcpfc_lab.hpc.scaffold import Scaffold
from hpcpfc_lab.hpc.sensory import SensoryBinding


@dataclass
class CA1:
    scaffold: Scaffold
    binding: SensoryBinding

    @classmethod
    def from_memory(cls, mem: EpisodeMemory) -> CA1:
        return cls(mem.scaffold, mem.binding)

    @property
    def n_sensory(self) -> int:
        return self.binding.W_sp.shape[0]

    def predict(self, g: np.ndarray) -> np.ndarray:
        """s_hat = W_sp ReLU(W_pg g - theta), shape (Ns, n) for grid states g (Ng, n)."""
        return self.binding.W_sp @ self.scaffold.place(g)

    def compare(self, g: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
        """Prediction and error at grid state(s) g for direct input(s) x (Ns, n)."""
        s_hat = self.predict(g)
        return {"s_hat": s_hat, "e": x - s_hat}

    def output(self, g: np.ndarray, x: np.ndarray) -> np.ndarray:
        """CA1 output [s_hat; e], shape (2 Ns, n)."""
        c = self.compare(g, x)
        return np.concatenate([c["s_hat"], c["e"]], axis=0)


def error_stats(s_hat: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-column summaries of a comparison, each normalized by Ns.

    e_mse      ||x - s_hat||^2 / Ns              the CA1 error
    bit_err    fraction of cells with sign(s_hat) != x
    shat_sq    ||s_hat||^2 / Ns                  (1 for a stored +-1 item)
    shat_off   ||s_hat - sign(s_hat)||^2 / Ns    distance of s_hat from the nearest +-1 pattern;
                                                 a readout of s_hat alone (no x), used as the
                                                 no-comparison control, not part of the model
    """
    ns = s_hat.shape[0]
    x = np.broadcast_to(x, s_hat.shape)
    sq = lambda a: np.einsum("ij,ij->j", a, a) / ns
    sg = np.sign(s_hat)
    return {"e_mse": sq(x - s_hat),
            "bit_err": np.count_nonzero(sg != x, axis=0) / ns,
            "shat_sq": sq(s_hat),
            "shat_off": sq(s_hat - sg)}
