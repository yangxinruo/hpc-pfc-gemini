"""The v1.1 model in torch (model spec v1.1, docs/PLAN.md "模型（v1.1 摘要）").

M0 has the HPC side only; PFC is a stub that returns given logits. M1 adds the pfc_alone lesion (step, config)
and the exit-1 decoding probe; the stage-A tasks and oracles are in hpcpfc_lab.tasks. M2 adds the GRU PFC
(pfc.GRUPFC, spec 3.7); its training pipeline is in hpcpfc_lab.tasks (mixed, rollout, train).
v2-M0 (the v2.0 line, docs/PLAN.md "v2.0 探索线") adds the phasor MEC behind the same step() (ModelConfig.mec).
v3-M0 (the v3.x line, docs/PLAN.md "v3.x 探索线") adds the CA1 slot layer (ModelConfig.memory), the place-cell CA3
(ca3_code) and the headings stored on landmark cells (heading); the versions' defaults are config.PRESETS.
v3.4-M0 (model spec v3.4 section 4) adds the CA1 fields layer (ModelConfig.memory = "fields") behind the same step().
v3.5.1 adds independent LEC cue and MEC jump-target identity relays to v3.5's CA1 RLS model.

Modules:
    config       ModelConfig and JSON loading
    build        fixed weights (W_hg, W_gh) from the numpy scaffold (or the phasor's), embedding E, the HPCModel
    mec          2D grid code: real / commanded moves (permutations), per-module WTA for jumps
    mec_phasor   v2.0: hexagonal phasor grid on the plane: moves rotate the phases, jumps normalize each pair
    ca3          address h = relu(W_hg g - theta) and the scaffold input to MEC, W_gh h
    ca1          comparison: s_hat = W_sh h, e = x - s_hat, n = ||e||^2 / N_s
    ca1_slots    v3.x: the CA1 slot layer, a key-value memory with one cell per binding (and its two headings)
    ca1_fields   v3.4: the CA1 fields layer, one cell per CA3 cell, a memory bound to the cells active at a place
    cortex       LEC item codes (earlier S): perception, cue embedding and cleanup. step routes the deep cue.
    fastweights  batched one-shot writes (online RLS, Hebbian), out of place, cleared per episode
    st           straight-through one-hot for commands and cues
    pfc          the GRU PFC (spec 3.7) and the stubs of M0 / M1 (given logits)
    step         State, StepInput and one time step of the spec's section 4
    counts       neuron, plastic-synapse and parameter counts for run_meta
    m0_check     the five M0 checks without training
    exit1_decode M1: can a probe read relative position from two exit-1 readouts, training -> test region
    v2_m0_check  the six v2-M0 checks, the same for the one-hot and the phasor MEC
    v3_m0_check, v3_m0_step_check, v3_m0_exit1   the v3-M0 checks without training (model spec v3.3 section 10)

Tensors put the batch on axis 0 (the numpy hpc/ package puts cells on axis 0).
The numpy package hpcpfc_lab.hpc is the reference and is not changed; build.py uses it
only to draw the fixed weights, so a seed gives the same scaffold as the lab runs.
"""
