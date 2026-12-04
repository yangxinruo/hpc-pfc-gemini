"""Regression checks for bit order, physical timing, overflow and independent scoring."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.pfc import onehot_logits
from hpcpfc_lab.model.v3_m0_step_check import ScriptPFC
from hpcpfc_lab.tasks.v35_counter import execute, integer_tape, reference, score_execution


def test_bit_order_and_clock():
    assert integer_tape(1, 4, 100, 101).tolist() == [100, 1, 0, 0, 0, 101]
    assert integer_tape(8, 4, 100, 101).tolist() == [100, 0, 0, 0, 1, 101]
    for start, first, overflow in ((0, 16, 449), (7, 64, 273), (15, None, 33)):
        actions, checks = reference(start, 4, 8)
        assert next(iter(checks), None) == first
        assert len(actions) == overflow
        assert sum(a.halt for a in actions) == 1 and actions[-1].halt


@pytest.mark.parametrize("start", [0, 7, 15])
def test_native_script_and_ablation(start):
    model = build_model(preset_config("v3.5", noise_sigma=0, pfc_write=True), 0)
    cfg = dict(bits=4, gap=8, step_budget=512)
    actions, _ = reference(start, 4, 8)
    origins = [(2, 34), (10, 42)]
    for off in (False, True):
        seq = iter(actions)
        stub = ScriptPFC(model)

        def scripted(state, inp):
            assert (inp.move == -1).all() and (inp.obs == -1).all() and not inp.write.any()
            a = next(seq)
            n = len(origins)
            stub.set(np.full(n, a.cmd), np.full(n, max(0, a.write)), np.full(n, a.write >= 0))
            label = model.cfg.n_items + (1 if a.halt else 2)
            return replace(stub(state, inp), y=onehot_logits(torch.full((n,), label), model.cortex.n_vocab))

        run = execute(model, scripted, origins, start, cfg, off)
        rows = score_execution(run, start, cfg, model.cfg.n_items)
        assert all(r["full_ok"] == (not off) and r["halt_ok"] for r in rows)
        if off:
            assert all(r["first"]["tick"] == 1 and r["writes"] == 0 for r in rows)
        else:
            assert all(r["first"] is None for r in rows)
