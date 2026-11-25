"""The generic memory baselines without HPC (hpcpfc_lab.baselines): inputs, networks, DNC memory, training loop, on
small settings."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hpcpfc_lab.baselines.dnc import DNC, Interface, allocation_weights, content_weights, init_memory, memory_step
from hpcpfc_lab.baselines.inputs import (N_MOVES_IN, answer_loss, encode_inputs, input_dim, make_predict)
from hpcpfc_lab.baselines.train import (ScheduleParams, build_net, final_eval, load_baseline_config, load_ck,
                                        n_params, train_baseline)
from hpcpfc_lab.baselines.transformer import CausalTransformer, apply_rope, rope_angles
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import STAY
from hpcpfc_lab.tasks.route import REPLAY_RULES, TOKEN_DIM
from hpcpfc_lab.tasks.route_alone import alone_batch, alone_final_eval, load_alone_config, run_alone_eval
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_train import (FINAL_KEY, TRAIN_KEY, draw_batch, eval_conditions, eval_groups,
                                          load_route_train_config, pooled)
from hpcpfc_lab.tasks.seq import make_rng

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "v3"
VARIANTS = ("tf_abs_small", "tf_abs_large", "tf_rope_small", "tf_rope_large", "dnc_small", "dnc_large")


def small_raw() -> dict:
    """The baseline config cut down: few rules and lengths, tiny networks and evaluations, 4 + 2 steps."""
    raw = json.loads((CONFIGS / "base_train.json").read_text())
    raw["train"].update({"rules": ["A2", "B0", "A1"], "lengths": [2, 3], "batch": 6})
    raw["schedule"] = {"steps": 4, "anneal_steps": 2, "anneal_lr_scale": 0.1, "warmup": 2, "final_chunk": 2}
    raw["eval"].update({"lengths": [2, 3], "every": 3, "n": 3, "final_n": 1, "batch_max": 16,
                        "periodic_splits": ["train"]})
    raw["eval_long"] = {"lengths": [2, 3, 4]}
    raw["run"] = {"checkpoint_every": 2, "log_every": 2, "keep_every": 4}
    raw["variants"].update({
        "tf_tiny": {"arch": "transformer", "pos": "rope", "d_model": 16, "n_layers": 1, "n_heads": 2, "d_ff": 32},
        "dnc_tiny": {"arch": "dnc", "n_hidden": 8, "n_reads": 1, "word": 16, "n_slots": 8, "n_slots_long": 10}})
    return raw


@pytest.fixture(scope="module")
def model():
    return build_model(load_route_train_config(small_raw()).model, 0)


def a_batch(model, seed=0, B=12, rules=("A1", "A2", "A3", "A5", "B0", "B2"), lengths=(2, 3)):
    c = load_route_train_config(small_raw())
    tp = c.train.__class__(**{**c.train.__dict__, "rules": tuple(rules), "lengths": tuple(lengths), "batch": B})
    return draw_batch(model, c.route, tp, make_rng(seed, TRAIN_KEY))


# ---- config ---------------------------------------------------------------------------------------------------------

def test_config_blocks_are_pfc_alones():
    c = load_baseline_config(CONFIGS / "base_train.json", "tf_rope_small")
    a = load_alone_config(CONFIGS / "alone_train.json").base
    assert c.base.route == a.route and c.base.eval == a.eval and c.base.run == a.run
    assert c.base.train.__dict__ | {"lr": 0} == a.train.__dict__ | {"lr": 0}
    long = load_alone_config(CONFIGS / "alone_long.json").base
    # the final evaluation's episodes depend on everything but the periodic evaluation's spacing
    assert c.long.eval.__dict__ | {"every": 0} == long.eval.__dict__ | {"every": 0}
    assert c.long.route.__dict__ | {"lengths": 0} == long.route.__dict__ | {"lengths": 0}
    assert c.schedule.total == 28000


@pytest.mark.parametrize("variant", VARIANTS)
def test_parameters_match_the_main_network(variant):
    c = load_baseline_config(CONFIGS / "base_train.json", variant)
    target = 130054 if variant.endswith("small") else 1085446          # GRU 128 PFC; PFC alone's GRU 512
    assert abs(n_params(build_net(c, 128, 0)) / target - 1) < 0.01


def test_schedule():
    s = ScheduleParams(steps=10, anneal_steps=5, anneal_lr_scale=0.1, warmup=4)
    assert [s.lr(i, 1.0) for i in (0, 1, 3, 4, 9, 10, 14)] == pytest.approx([0.25, 0.5, 1, 1, 1, 0.1, 0.1])


def test_unknown_variant():
    with pytest.raises(KeyError):
        load_baseline_config(small_raw(), "nope")


# ---- inputs ---------------------------------------------------------------------------------------------------------

def test_inputs_are_last_steps_item_and_move(model):
    mb = a_batch(model)
    x, E = encode_inputs(mb, model.cortex.E.numpy(), torch.float64)
    T, B = mb.T, mb.B
    assert x.shape == (T, B, input_dim(128)) and E.shape == (B, 103, 128)
    n_s = 128
    tok, per, mov = x[..., :TOKEN_DIM], x[..., TOKEN_DIM:TOKEN_DIM + n_s], x[..., TOKEN_DIM + n_s:]
    assert torch.equal(tok, torch.as_tensor(mb.token))
    assert not per[0].any() and not mov[0].any()
    for t in range(1, T):
        for b in range(B):
            o, m = mb.obs[t - 1, b], mb.move[t - 1, b]
            assert torch.equal(per[t, b], E[b, o] if o >= 0 else torch.zeros(n_s, dtype=torch.float64))
            want = torch.zeros(N_MOVES_IN, dtype=torch.float64)
            if 0 <= m < N_MOVES_IN:
                want[m] = 1.0
            assert torch.equal(mov[t, b], want)
    # the query's own steps (PFC's command) carry no move; the embedding is the episode's own
    assert not mov[1:][torch.as_tensor(mb.act[:-1])].any()
    assert torch.equal(E, torch.as_tensor(mb.E))


def test_answer_step_of_a2_reads_x(model):
    mb = a_batch(model, rules=("A2", "B2"))
    ab = alone_batch(mb)
    x, E = encode_inputs(ab.mb, model.cortex.E.numpy(), torch.float64)
    for g, sl in zip(mb.groups, mb.slices):
        per = x[g.t_act, sl, TOKEN_DIM:TOKEN_DIM + 128]
        xs = E[sl][torch.arange(g.B), torch.as_tensor(g.tokens[np.arange(g.B), g.x_slot])]
        assert torch.equal(per, xs)


# ---- loss and the evaluation pipeline -------------------------------------------------------------------------------

def cheat_logits(ab, shift=0):
    T, B = ab.target.shape
    y = torch.zeros(T, B, 103, dtype=torch.float64)
    tgt = np.roll(ab.target, shift, axis=0)
    tt, bb = np.nonzero(tgt >= 0)
    y[tt, bb, tgt[tt, bb]] = 50.0
    return y


def test_loss_bounds(model):
    ab = alone_batch(a_batch(model))
    assert float(answer_loss(cheat_logits(ab), ab)) < 1e-15
    assert float(answer_loss(torch.zeros(*ab.target.shape, 103, dtype=torch.float64), ab)) == pytest.approx(np.log(103))


def test_eval_pipeline_ceiling_and_late_answers(model):
    c = load_route_train_config(small_raw())
    conds = eval_conditions(c.eval, c.route, ("A1", "A2", "A3", "A5", "B0", "B2"), c.train.k_max)
    run = lambda predict: run_alone_eval(model, None, c.route, conds, [2, 1, 1], make_rng(0, FINAL_KEY, 0), 0,
                                         c.eval.batch_max, predict=predict, chunk=3)
    right = run(lambda ab: cheat_logits(ab).argmax(-1).numpy())
    assert all(r["correct"] == r["n"] for r in right)
    late = run(lambda ab: cheat_logits(ab, shift=1).argmax(-1).numpy())
    assert all(r["correct"] == 0 for r in late)


def test_eval_episodes_are_the_main_networks(model):
    """run_alone_eval with a predictor sees exactly the episodes eval_groups draws (the main network's)."""
    c = load_route_train_config(small_raw())
    conds = eval_conditions(c.eval, c.route, ("A3", "B2"), c.train.k_max)
    seen = []

    def record(ab):
        seen.extend((g.rule, g.L, g.tokens.copy(), g.route.copy()) for g in ab.mb.groups)
        return np.zeros(ab.target.shape, dtype=np.int64)

    run_alone_eval(model, None, c.route, conds, [2, 1, 1], make_rng(0, FINAL_KEY, 0), 0, 4, predict=record)
    ref = eval_groups(model, c.route, conds, [2, 1, 1], make_rng(0, FINAL_KEY, 0), 4)
    key = lambda r: (r[0], r[1], r[2].tobytes(), r[3].tobytes())
    assert sorted(map(key, seen)) == sorted(key((g.rule, g.L, g.tokens, g.route)) for _, _, g in ref)


# ---- networks -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("net", ["sinusoidal", "rope", "dnc"])
def test_causal(net):
    torch.manual_seed(0)
    d_in = input_dim(16)
    m = (DNC(d_in, 16, 8, 2, 16, 6, dtype=torch.float64) if net == "dnc" else
         CausalTransformer(d_in, 16, 16, 2, 2, 32, net, dtype=torch.float64))
    x = torch.randn(30, 3, d_in, dtype=torch.float64)
    E = torch.randn(3, 103, 16, dtype=torch.float64)
    y = m(x, E)
    x2 = x.clone()
    x2[17:] = torch.randn_like(x2[17:])
    y2 = m(x2, E)
    assert torch.equal(y[:17], y2[:17]) and not torch.allclose(y[17:], y2[17:])
    assert y.shape == (30, 3, 103)


def test_rope_depends_on_distance_only():
    cos, sin = rope_angles(40, 8)
    q, k = torch.randn(8, dtype=torch.float64), torch.randn(8, dtype=torch.float64)
    rot = lambda v, t: apply_rope(v.expand(40, 8), cos, sin)[t]
    assert float(rot(q, 5) @ rot(k, 2)) == pytest.approx(float(rot(q, 33) @ rot(k, 30)))


def test_tied_head_names_the_episodes_items():
    """Two episodes with swapped object vectors get swapped answers from the same hidden state."""
    torch.manual_seed(0)
    m = CausalTransformer(input_dim(16), 16, 16, 1, 2, 32, "rope", dtype=torch.float64)
    x = torch.randn(5, 1, input_dim(16), dtype=torch.float64).expand(5, 2, -1)
    E = torch.randn(1, 103, 16, dtype=torch.float64).repeat(2, 1, 1)
    E[1, [3, 7]] = E[1, [7, 3]]
    y = m(x, E)
    assert torch.allclose(y[:, 0, 3], y[:, 1, 7]) and torch.allclose(y[:, 0, 7], y[:, 1, 3])


# ---- DNC memory -----------------------------------------------------------------------------------------------------

def iface(B, R, W, **kw) -> Interface:
    z = lambda *s: torch.zeros(*s, dtype=torch.float64)
    base = dict(read_keys=z(B, R, W), read_strengths=z(B, R) + 1, write_key=z(B, W), write_strength=z(B) + 1,
                erase=z(B, W) + 1, write_vector=z(B, W), free_gates=z(B, R), alloc_gate=z(B) + 1, write_gate=z(B),
                read_modes=torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64).expand(B, R, 3).clone())
    base.update(kw)
    return Interface(**base)


def test_allocation_takes_the_least_used_slot():
    u = torch.tensor([[0.9, 0.1, 0.5, 1.0]], dtype=torch.float64)
    a = allocation_weights(u)
    assert a.argmax() == 1 and float(a[0, 1]) == pytest.approx(0.9, abs=1e-5)
    assert float(a[0, 2]) == pytest.approx(0.5 * 0.1, abs=1e-5) and float(a[0, 3]) < 1e-5


def test_dnc_writes_in_order_and_follows_links():
    """Hand-set interfaces: write three orthogonal words into free slots, then find the first by content and read
    forward along the temporal links (A1), and backward from the last (A5)."""
    B, R, W, N = 1, 1, 4, 6
    words = torch.eye(W, dtype=torch.float64)[:3] * 2.0
    mem = init_memory(B, N, R, W, torch.float64)
    one = torch.ones(B, dtype=torch.float64)
    for v in words:
        mem = memory_step(mem, iface(B, R, W, write_vector=v[None], write_gate=one, alloc_gate=one))
    used = mem["M"][0].abs().sum(1) > 0.5            # allocation leaves EPS-sized traces in the other slots
    stored = mem["M"][0][used]                       # slot order follows the allocation's ties, not the writes
    assert int(used.sum()) == 3 and torch.allclose(stored[stored.argmax(1).argsort()], words, atol=1e-5)
    mode = lambda i: torch.eye(3, dtype=torch.float64)[i].expand(B, R, 3).clone()
    # content read of the first word with a sharp key
    mem = memory_step(mem, iface(B, R, W, read_keys=words[0][None, None], read_strengths=one[:, None] * 100,
                                 read_modes=mode(1)))
    got = [mem["reads"][0, 0]]
    for _ in range(2):
        mem = memory_step(mem, iface(B, R, W, read_modes=mode(2)))
        got.append(mem["reads"][0, 0])
    assert torch.allclose(torch.stack(got), words, atol=1e-6)
    back = []
    for _ in range(2):
        mem = memory_step(mem, iface(B, R, W, read_modes=mode(0)))
        back.append(mem["reads"][0, 0])
    assert torch.allclose(torch.stack(back), words[[1, 0]], atol=1e-6)


def test_dnc_slots_can_change():
    torch.manual_seed(0)
    m = DNC(input_dim(16), 16, 8, 1, 16, 6, dtype=torch.float64)
    x = torch.randn(10, 2, input_dim(16), dtype=torch.float64)
    E = torch.randn(2, 103, 16, dtype=torch.float64)
    assert m(x, E, n_slots=12).shape == (10, 2, 103)


def test_content_weights_pick_the_matching_slot():
    M = torch.eye(4, dtype=torch.float64)[None]
    w = content_weights(M, torch.tensor([[[0.0, 0, 3, 0]]], dtype=torch.float64), torch.tensor([[50.0]]))
    assert int(w.argmax()) == 2 and float(w.max()) > 0.99


# ---- training loop --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["tf_tiny", "dnc_tiny"])
def test_train_resume_equals_uninterrupted(tmp_path, variant):
    c = load_baseline_config(small_raw(), variant)
    model = build_model(c.base.model, 0)
    a = build_net(c, 128, 0)
    train_baseline(a, model, c, 0, tmp_path / "a", log=lambda s: None)
    b = build_net(c, 128, 0)
    r = train_baseline(b, model, c, 0, tmp_path / "b", log=lambda s: None, deadline=0.0)       # pauses at once
    assert r["paused"] and r["step"] == 0
    b2 = build_net(c, 128, 0)
    train_baseline(b2, model, c, 0, tmp_path / "b", resume=True, log=lambda s: None)
    for (n, p), (_, q) in zip(a.state_dict().items(), b2.state_dict().items()):
        assert torch.equal(p, q), n
    ck = load_ck(tmp_path / "a" / "checkpoints" / "final.pt", build_net(c, 128, 0))
    assert ck["step"] == 6 and ck["stop"] == "steps"
    hist = json.loads((tmp_path / "a" / "history.json").read_text())
    assert hist["lr"] == pytest.approx([c.lr * 0.5, c.lr, c.lr, c.lr, c.lr * 0.1, c.lr * 0.1])


def test_final_evaluations_rows(model):
    c = load_baseline_config(small_raw(), "dnc_tiny")
    net = build_net(c, 128, 0)
    fe = final_eval(net, model, c, 0)
    fl = final_eval(net, model, c, 0, long=True)
    assert {r["L"] for r in fe["rows"]} == {2, 3} and {r["L"] for r in fl["rows"]} == {2, 3, 4}
    assert {r["rule"] for r in fe["rows"]} == {"A1", "A2", "B0"}
    assert all("pos_right" in r for r in fe["rows"] if r["rule"] in REPLAY_RULES)


def test_long_slots_evaluation(tmp_path, monkeypatch):
    """scripts/v3_base_train.py --long-slots N on a finished DNC run: only final_eval_long_slots<N>.json, on the episodes
    of final_eval_long.json; with N = n_slots_long it repeats final_eval_long.json exactly (the slots are the only
    change)."""
    import sys
    from scripts import v3_base_train
    monkeypatch.setenv("HPC_PFC_RUNS", str(tmp_path))
    cfg = tmp_path / "base.json"
    cfg.write_text(json.dumps(small_raw()))

    def run(*a):
        monkeypatch.setattr(sys, "argv", ["v3_base_train", "--threads", "1", *a])
        v3_base_train.main()

    run("--config", str(cfg), "--variant", "dnc_tiny", "--seed", "0", "--tag", "t")
    (run_dir,) = (tmp_path / "lab").glob("*_t_s0")
    long = json.loads((run_dir / "final_eval_long.json").read_text())
    assert long["n_slots"] == 10
    for n in (8, 10):
        run("--resume", str(run_dir), "--long-slots", str(n))
        fl = json.loads((run_dir / f"final_eval_long_slots{n}.json").read_text())
        assert fl["n_slots"] == n
        key = lambda r: (r["split"], r["rule"], r["L"], r["delay"])
        assert sorted((key(r), r["n"]) for r in fl["rows"]) == sorted((key(r), r["n"]) for r in long["rows"])
        if n == 10:
            assert [r["correct"] for r in fl["rows"]] == [r["correct"] for r in long["rows"]]
            assert [r["answers_right"] for r in fl["rows"]] == [r["answers_right"] for r in long["rows"]]
    assert sorted(p.name for p in run_dir.glob("final_eval*.json")) == [
        "final_eval.json", "final_eval_long.json", "final_eval_long_slots10.json", "final_eval_long_slots8.json"]
    meta = json.loads((run_dir / "run_meta.json").read_text())
    assert meta["config"]["variants"]["dnc_tiny"]["n_slots_long"] == 10
    with pytest.raises(SystemExit):
        run("--config", str(cfg), "--variant", "dnc_tiny", "--long-slots", "8")
