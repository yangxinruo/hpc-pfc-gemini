"""Program, memory, and stop conventions on native finite tapes."""

import numpy as np
import pytest

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.tasks.v35_palindrome import A, B, MARK, expected_tape, evaluate_batch, plan, word


def test_pair_marking_and_check_k_agree():
    assert expected_tape([A, B, A], 100) == [100, MARK, MARK, MARK, 101]
    assert expected_tape([A, A, B, A], 100) == [100, MARK, MARK, B, MARK, 101]
    for width in range(1, 7):
        for n in range(2 ** width):
            w = word(n, width)
            assert plan(w, 100, 8).actions[-1, 2] == 100 + (w == w[::-1])


@pytest.mark.parametrize("width,numbers", [(3, [0, 1, 5]), (4, [6, 7, 15])])
def test_native_accept_reject_and_raw_tape(width, numbers):
    model = build_model(preset_config("v3.5", pfc_write=True, blank_strict=True), 0)
    origins = [(0, 32), (2, 38), (0, 46)]
    rows, trace = evaluate_batch(model, None, origins, numbers, width, 8, 512)
    assert all(r["strict"] for r in rows)
    for i,r in enumerate(rows):
        assert np.count_nonzero(trace[:, i, 2] != 102) == 1
        assert r["final_tape"] == expected_tape(word(r["number"], width), 100)


def test_one_compiled_native_gru_runs_both_tables():
    from hpcpfc_lab.model.pfc import GRUPFC
    from hpcpfc_lab.tasks.v35_counter import execute, score_execution
    from hpcpfc_lab.tasks.v35_tape_compiler import compile_pfc

    cfg = dict(gap=8, bits=3, step_budget=256, constant_units=24, gate_bias=24, threshold_gain=16)
    model = build_model(preset_config("v3.5", pfc_write=True, noise_sigma=0), 0)
    pfc = GRUPFC(model.cfg, model.cortex.E, 15, 0)
    graph = compile_pfc(pfc, cfg)
    assert graph["transition_nodes"] + graph["transit_nodes"] == 85
    origins = [(0, 32), (2, 46)]
    run = execute(model, pfc, origins, 0, cfg)
    assert all(r["full_ok"] and r["first"] is None for r in score_execution(run, 0, cfg, 100))
    rows, _ = evaluate_batch(model, pfc, origins, [1, 5], 3, 8, 256)
    assert all(r["strict"] for r in rows)


def test_shared_stop_decoder_rejects_wrong_terminal_on_counter():
    from dataclasses import replace
    import torch

    from hpcpfc_lab.model.pfc import GRUPFC, onehot_logits
    from hpcpfc_lab.tasks.v35_counter import execute, score_execution
    from hpcpfc_lab.tasks.v35_tape_compiler import compile_pfc

    cfg = dict(gap=8, bits=3, step_budget=80, constant_units=24, gate_bias=24,
               threshold_gain=16, dual_terminal=True)
    model = build_model(preset_config("v3.5", pfc_write=True, noise_sigma=0), 0)
    pfc = GRUPFC(model.cfg, model.cortex.E, 15, 0)
    compile_pfc(pfc, cfg)
    def reject_on_halt(st, inp):
        out = pfc(st, inp)
        answer = out.y.argmax(1)
        answer = torch.where(answer == 101, 100, answer)
        return replace(out, y=onehot_logits(answer, 103))

    run = execute(model, reject_on_halt, [(2, 34)], 7, cfg)
    row, = score_execution(run, 7, cfg, 100)
    assert row["tape_ok"] and not row["halt_ok"] and not row["full_ok"]
    assert row["first"]["actual_report"] == 100
