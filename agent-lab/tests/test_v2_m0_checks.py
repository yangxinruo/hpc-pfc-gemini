"""v2-M0 checks (model.v2_m0_check) on seed 0 with small sizes, for the one-hot and the phasor MEC."""

import pytest

from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.v2_m0_check import V2M0Params, evaluate, run_v2_m0

PRM = V2M0Params(pi_walkers=3, pi_steps=200, pi_loops=((1, 1, 20), (5, 3, 4)), pi_reverse=60, rls_sides=(5,),
                 rls_deltas=(1e-2, 1e-4), capacity_sides=(3, 5), capacity_rooms=2, jump_sides=(3,),
                 blank_noise_q=(0.003,), blank_noise_trials=3, jump_room_sides=(5,), jump_walk=3,
                 jump_active_sweep=(0.03, 0.1))
REF_8_32 = {"fields_per_cell": 1.45, "single_frac": 0.64, "pv_cos_d1": 0.76}


@pytest.fixture(scope="module")
def results():
    return {mec: run_v2_m0(ModelConfig(mec=mec), PRM, 0) for mec in ("onehot", "phasor")}


def test_onehot_passes_every_criterion(results):
    v = evaluate(results["onehot"], PRM, ModelConfig(), {})
    assert v and all(v.values()), {k: x for k, x in v.items() if not x}
    assert results["onehot"]["path"]["real"]["max_err"] == 0


def test_phasor_criteria(results):
    """At the 10% default every criterion holds except the CA1 mismatch at the jump target, which is not ~0 because the
    pairwise-normalized jump state lies off the code manifold (a v2-M0 finding, reported, not asserted)."""
    v = evaluate(results["phasor"], PRM, ModelConfig(mec="phasor"), {})
    for k in ("1_path_exact", "1_commanded_equals_real", "3_rls_equals_ridge", "4_blank_separable_tape_end_gap_delta_0.0001",
              "4_blank_separable_tape_end_gap_delta_0.01", "5_all_jumps_land_on_own_cell", "5_walk_after_jump_exact",
              "6_fd_matches_autograd", "6_grad_reaches_logits", "6_no_grad_in_buffers", "6_answer_correct"):
        assert v[k], k
    f = results["phasor"]["fields"]
    assert abs(f["room"]["active_frac"] - 0.10) < 0.03 and f["pv_x"][1] > f["pv_x"][3]
    sweep = results["phasor"]["jumps"]["active_sweep"]
    assert sweep[0]["frac"] < sweep[1]["frac"]          # sparser CA3, less self-consistent scaffold


def test_phasor_3pct_fields_match_scratchpad():
    """The planned 3% reproduces the 11-08 numpy scratchpad's field statistics."""
    cfg = ModelConfig(mec="phasor", phasor_active=0.03)
    assert evaluate(run_v2_m0(cfg, PRM, 0, ["fields"]), PRM, cfg, REF_8_32)["2_fields_match_reference"]


def test_phasor_gradients_larger_than_onehot(results):
    g1, g2 = results["onehot"]["gradients"]["hard"], results["phasor"]["gradients"]["hard"]
    for k in ("cmd0", "cue0", "cmd1"):
        assert g2[k]["norm"] > 100 * g1[k]["norm"]
