"""Neuron, plastic-synapse and parameter counts for run_meta (docs/PLAN.md, 三条护栏), kept for
later resource-matched comparisons.

Conventions:
    neurons           every state vector the model holds: S superficial (x_perc, x_cue), S deep (x_rec),
                      MEC g, CA3 h, CA1 (s_hat, e), PFC z
    plastic_synapses  entries of the fast weights written within an episode (W_sh, W_hs)
    rls_state         entries of the RLS P matrices (bookkeeping of the write rule, not synapses)
    parameters        trained by gradient across episodes: exit 1's P_r, and the PFC's (GRU, R_p, R_r, heads)
                      when it is a torch module
    fixed             buffers that never change (W_hg counted by its nonzero entries)
"""

from __future__ import annotations

from hpcpfc_lab.model.mec import N_MOVES


def model_counts(model, pfc=None) -> dict:
    cfg = model.cfg
    n_s, n_h, n_g, n_v = model.n_s, model.n_h, model.mec.n_g, model.cortex.n_vocab
    neurons = {"S_perc": n_s, "S_cue": n_s, "S_rec": n_s, "MEC": n_g, "CA3": n_h,
               "CA1_s_hat": n_s, "CA1_e": n_s, "PFC": int(getattr(pfc, "n_neurons", 0))}
    plastic = {"W_sh": n_s * n_h, "W_hs": n_h * n_s}
    rls = {"P_h": n_h * n_h, "P_s": n_s * n_s} if cfg.write_rule == "rls" else {}
    params = {name: p.numel() for name, p in model.named_parameters()}
    if hasattr(pfc, "named_parameters"):
        params.update({f"pfc.{name}": p.numel() for name, p in pfc.named_parameters()})
    fixed = {"W_hg_nonzero": int((model.ca3.W_hg != 0).sum()), "W_gh": model.ca3.W_gh.numel(),
             "E": n_v * n_s, "shift_permutations": N_MOVES}
    return {"neurons": {**neurons, "total": sum(neurons.values())},
            "plastic_synapses": {**plastic, "total": sum(plastic.values())},
            "rls_state": {**rls, "total": sum(rls.values())},
            "parameters": {**params, "total": sum(params.values())},
            "fixed": fixed}
