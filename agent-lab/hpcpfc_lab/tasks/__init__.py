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
"""
