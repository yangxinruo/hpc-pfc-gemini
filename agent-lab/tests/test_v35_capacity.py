from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.tasks.v35_capacity import RecallPolicy, decoder, draw, encode, make_model


CFG = json.loads((Path(__file__).parents[1] / "configs/v35/paper_capacity.json").read_text())


def test_nested_cells_and_unchanged_reference():
    native = make_model(CFG, 8)
    direct = build_model(native.cfg, CFG["hpc_seed"])
    smaller, larger = (make_model(CFG, n) for n in (2, 32))
    ids = torch.tensor([0, 3, 31])
    ref = native.env_gain(ids, 3).reshape(3, native.n_h, 8)
    torch.testing.assert_close(ref.flatten(1), direct.env_gain(ids, 3))
    for model in (smaller, larger):
        r = model.cfg.ca1_copies
        torch.testing.assert_close(model.env_gain(ids, 3).reshape(3, model.n_h, r)[:, :, :min(8, r)],
                                   ref[:, :, :min(8, r)], rtol=0, atol=0)
        for layer in ("cortex", "ca3", "exit1"):
            for key, value in getattr(native, layer).state_dict().items():
                torch.testing.assert_close(getattr(model, layer).state_dict()[key], value)


def test_public_stream_and_native_policy_parity():
    cfg = dict(CFG, test_per_length=4)
    model = make_model(cfg, 8)
    ep = draw(cfg, 2, "test")
    events = encode(model, ep, cfg["n_contexts"])
    policy = RecallPolicy(model, cfg)
    pure = RecallPolicy(model, cfg, pure=True)
    clean = pure(events.public)
    assert clean.shape == (2, 4, cfg["n_symbols"])
    with pytest.raises(ValueError):
        pure(events.public, events.hpc)
    assert not events.public[2:, :, policy.token_dim:].any()
    assert set(map(tuple, ep.sites)).isdisjoint(map(tuple, cfg["train_sites"]))
    alt = encode(make_model(cfg, 32), ep, cfg["n_contexts"])
    torch.testing.assert_close(events.public, alt.public, rtol=0, atol=0)
    np.testing.assert_array_equal(decoder(model, alt), ep.target)
    ref = GRUPFC(replace(model.cfg, dtype="float32", noise_sigma=0), model.cortex.E, policy.token_dim, 0)
    for dest, src in ((ref.gru, policy.cell), (ref.R_r, policy.recall), (ref.R_p, policy.percept),
                      (ref.U_y, policy.answer)):
        dest.load_state_dict(src.state_dict())
    z = None
    actual = []
    for public, hpc in zip(events.public, events.hpc):
        rec, r, n, blank, vin, vout = hpc.split([model.n_s, model.cfg.d_r, 1, 1, 2, 2], dim=1)
        token, perc = public.split([policy.token_dim, model.n_s], dim=1)
        state = SimpleNamespace(g=r, z=z, x_perc=perc, x_rec=rec, r=r, n=n[:, 0],
                                blank=blank[:, 0], v_in=vin, v_out=vout)
        out = ref(state, SimpleNamespace(token=token))
        z = out.z
        actual.append(out.y[:, :cfg["n_symbols"]])
    torch.testing.assert_close(torch.stack(actual[2:]), policy(events.public, events.hpc))


def test_walk_uses_its_report_to_select_the_next_node():
    from scripts.v35_capacity_walk import walk

    cfg = dict(CFG, test_per_length=4)
    model = make_model(cfg, 8)
    ep = draw(cfg, 12, "test")
    events = encode(model, ep, cfg["n_contexts"])
    policy = RecallPolicy(model, cfg, pure=True)
    for port in (0, 3):
        def report(z):
            logits = z.new_zeros(len(z), 4)
            logits[:, port] = 1.0
            return logits
        policy.report = report
        nodes, reported = walk(policy, events, 4, 0)
        np.testing.assert_array_equal(nodes, np.tile([0, 4 + port, 8 + port], (4, 1)))
        assert (reported == port).all()
