"""Tasks of task spec v1.0 for the v1.1 model (docs/PLAN.md "任务"), with their scripted controllers.

Modules:
    seq        stage A (pure sequences, A1-A5): batched episode generation, answer targets, scoring schedule
    oracle     the scripted controller as a state machine (labels from any state), OraclePFC, HPCAlonePFC
    episode    running a batch of episodes through model.step.step() and scoring the answers
    m1_check   the M1 checks without training (oracle ceiling, HPC alone, recovery from perturbations)
    mixed      M2: mixed batches (rules, L, D in one batch; left-aligned, padded) and the task token PFC reads
    rollout    M2: running a mixed batch with DAgger labels from the oracles, the loss, scoring
    train      M2: what is trained, one optimizer step, evaluation
    m2_check   M2a: checks without training (ceiling through the pipeline, imitation, gradients), overfit, timing

v3.x line (task spec v2.0, docs/PLAN.md "v3.x 探索线"; the model of model.config.preset_config("v3.3")):
    route          winding routes over sparse landmark sites (A1, A2, A3, A5, B0, B2): episode generation, the token,
                   scoring
    route_oracle   the scripted controllers (they read only what PFC reads), the fixed HPC-alone drivers, perturbations
    route_episode  running a batch of route episodes through model.step.step()
    v3_m1_check    the v3-M1 checks without training (ceiling, HPC alone, PFC alone, recovery, route statistics)
    route_grad     v3-M2: the gradient diagnostic of the answer loss through HPC (no PFC trained)
    route_mixed    v3-M3: mixed batches of route episodes (rules, L, delays in one batch; left-aligned, padded)
    route_rollout  v3-M3: running a mixed batch with DAgger labels from the scripted controllers, the loss, scoring
    route_train    v3-M3: what is trained (a GRU PFC from scratch; exit 1 pretrained and frozen), one optimizer step,
                   evaluation by split, the training loop with checkpoints
    v3_m3_check    v3-M3: checks without training (the pipeline against v3-M1's runner, imitation, gradients, timing)
                   and the overfit of a small fixed batch
"""
