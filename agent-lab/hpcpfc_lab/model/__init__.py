"""The v1.1 model in torch (model spec v1.1, docs/PLAN.md "模型（v1.1 摘要）").

M0 has the HPC side only; PFC is a stub that returns given logits.

Modules:
    config       ModelConfig and JSON loading
    build        fixed weights (W_hg, W_gh) from the numpy scaffold, embedding E, the HPCModel
    mec          2D grid code: real / commanded moves (permutations), per-module WTA for jumps
    ca3          address h = relu(W_hg g - theta) and the scaffold input to MEC, W_gh h
    ca1          comparison: s_hat = W_sh h, e = x - s_hat, n = ||e||^2 / N_s
    cortex       sensory layer S: superficial (x_perc, x_cue), deep (x_rec = clean(s_hat))
    fastweights  batched one-shot writes (online RLS, Hebbian), out of place, cleared per episode
    st           straight-through one-hot for commands and cues
    pfc          PFC stub (given logits)
    step         State, StepInput and one time step of the spec's section 4
    counts       neuron, plastic-synapse and parameter counts for run_meta
    m0_check     the five M0 checks without training

Tensors put the batch on axis 0 (the numpy hpc/ package puts cells on axis 0).
The numpy package hpcpfc_lab.hpc is the reference and is not changed; build.py uses it
only to draw the fixed weights, so a seed gives the same scaffold as the lab runs.
"""
