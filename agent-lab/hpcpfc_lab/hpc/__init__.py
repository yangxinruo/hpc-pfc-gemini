"""Minimal numpy re-implementation of Vector-HaSH (Chandra et al. 2025).

Modules:
    config            HPCConfig and JSON loading
    grid              modular one-hot grid code, codebook, encode / decode, CAN cleanup
    path_integration  velocity-driven shifts of the grid state (permutation within modules)
    scaffold          grid <-> place scaffold (W_pg random, W_gp Hebbian)
    sensory           sensory binding (W_ps, W_sp by pseudo-inverse) and recall
    routes            environments (track / room) in the grid range, routes, random walks
    episode           one walk with one item per position: path integration + binding + queries
    t0_check          T0-style check without training (sweep, criteria)
    aliasing_check    one item bound at two positions: where cue recall lands
    pi_noise          noisy path integration: named noise models on module phases
    pi_noise_check    how each noise model moves the position estimate; scaffold correction
    vhash_replay      notebook experiments replayed for the regression tests

Weight names follow Vector-HaSH; in docs/PLAN.md notation
W_pg = A, W_gp = B, W_ps = E, W_sp = D.
Arrays put cells on axis 0 and samples on axis 1 (e.g. a codebook is (n_cells, n_pos)).
"""
