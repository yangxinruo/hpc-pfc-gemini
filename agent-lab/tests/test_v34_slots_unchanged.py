"""v3.4-M0, check A: the v3.3 model's (memory "slots") outputs are bit-identical before and after the v3.4 code.

v3.4-M0 adds the CA1 fields layer (ModelConfig.memory = "fields", model.ca1_fields) behind the same step(). The
preset "v3.3" must not change. tests/test_v2_onehot_unchanged.py covers v1.2 and tests/test_v3_phasor_unchanged.py
v2.0; this module covers v3.3. The reference file tests/data/v34_slots_step_reference.npz was written by this module
at commit f9d6ef2 (lab/v3-base, before any v3.4 change to the package) with

    .venv/bin/python tests/test_v34_slots_unchanged.py --write

Per seed (0, 1, 2), preset_config("v3.3"), batch 3:

    steps    a route of 5 landmarks walked with real moves (percept writes, entry and departure headings), then 16
             query steps of random command / cue logits that mix moves and jumps, with real moves on some rows, PFC's
             write gate (step 2b) on some rows and a displacement (StepInput.drift) on some steps. Four runs of the
             query from the same study: hard forward with the gradients of a fixed loss on the logits and exit 1;
             relaxed forward; the pfc_alone lesion; a per-episode embedding (StepInput.E). Every step's state and
             diagnostics and the final memory are recorded.
    rollout  a GRU PFC (PyTorch's default init from the seed) on a mixed batch of the six route tasks through
             tasks.route_rollout.rollout with the controllers' labels: PFC's command logits, its cue logits, answer
             logits and hidden state (each as its sum and one fixed random projection over the last axis, to keep the
             file small), the executed commands and cues, the blank signal and the loss terms.

Everything is compared bit for bit when the platform and torch version match the reference's (else to 1e-12).
"""

from __future__ import annotations

import dataclasses
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, N_MOVES, STAY, move_index
from hpcpfc_lab.model.pfc import IdlePFC, StubPFC
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.tasks.route import RouteParams, make_route_batch
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_rollout import losses, rollout
from hpcpfc_lab.tasks.route_train import make_route_pfc
from hpcpfc_lab.tasks.seq import make_rng

REFERENCE = Path(__file__).parent / "data" / "v34_slots_step_reference.npz"
SEEDS = (0, 1, 2)
B, L, GAP, ORIGIN, T_QUERY = 3, 5, 8, 2, 16
STATE = ("g", "h", "x_perc", "x_rec", "r", "n", "blank", "v_in", "v_out", "new_cell")
SPECS = [("A1", 3, 5, "train", "train"), ("A2", 4, 0, "test", "test"), ("A3", 6, 20, "train", "train"),
         ("A5", 2, 0, "test", "train"), ("B0", 3, 2, "train", "test"), ("B2", 6, 5, "train", "train")]


def _env() -> dict:
    return {"machine": platform.machine(), "system": platform.system(), "torch": torch.__version__}


def _routes(rng: np.random.Generator) -> np.ndarray:
    """(B, L, 2) site indices of B routes over neighbouring sites of a 6 x 6 block (two turns each)."""
    shapes = ([(1, 0), (1, 0), (0, 1), (0, 1)], [(0, 1), (1, 0), (1, 0), (0, 1)], [(1, 0), (0, 1), (1, 0), (1, 0)])
    out = []
    for b in range(B):
        cur = rng.integers(0, 3, 2)
        route = [cur]
        for d in shapes[b]:
            cur = cur + np.array(d)
            route.append(cur)
        out.append(np.array(route))
    return np.stack(out)


def _study(model, routes: np.ndarray, items: np.ndarray, E_ep: torch.Tensor | None):
    """Walk the routes with real unit moves (GAP cells between landmarks), the write flag on; record every state."""
    pos = ORIGIN + GAP * routes
    st = model.init_state(pos[:, 0])
    idle = IdlePFC(B, model.cortex.n_vocab, model.cfg.torch_dtype)
    none = torch.full((B,), -1, dtype=torch.long)
    states = []

    def go(obs, move):
        nonlocal st
        inp = dataclasses.replace(StepInput.make(len(states), B, obs=obs, move=move, write=True), E=E_ep)
        st, _ = step(model, idle, st, inp)
        states.append(st)

    go(torch.as_tensor(items[:, 0]), STAY)
    for l in range(1, L):
        mv = torch.as_tensor([move_index(d) for d in routes[:, l] - routes[:, l - 1]])
        for k in range(GAP):
            go(torch.as_tensor(items[:, l]) if k == GAP - 1 else none, mv)
    return st, states


def _query_inputs(rng: np.random.Generator, n_vocab: int, items: np.ndarray):
    cmd = rng.standard_normal((T_QUERY, B, N_COMMANDS)) * 2.0
    cmd[:, :, JUMP] += rng.choice([0.0, 4.0], (T_QUERY, B), p=[0.6, 0.4])
    cue = rng.standard_normal((T_QUERY, B, n_vocab))
    for t in range(T_QUERY):
        for b in range(B):
            cue[t, b, items[b, rng.integers(items.shape[1])]] += 5.0     # mostly a stored item: jumps find a landmark
    gate = rng.random((T_QUERY, B)) < 0.3                                 # PFC's write (step 2b)
    w = np.stack([np.where(gate, -2.0, 2.0), np.where(gate, 2.0, -2.0)], axis=-1)
    move = np.full((T_QUERY, B), -1)
    move[3, 0] = 0                                   # one row moves for real, the others follow PFC
    move[7, :] = rng.integers(0, N_MOVES, B)         # every row moves for real
    move[9, 2] = 3
    obs = np.full((T_QUERY, B), -1)
    obs[7, 1] = items[1, 0]                          # a percept on a query step (a write where the flag is on)
    write = np.zeros((T_QUERY, B), dtype=bool)
    write[7, :] = True
    drift = np.zeros((T_QUERY, B, 2))
    drift[5] = 0.3 * rng.standard_normal((B, 2))     # a displaced commanded move
    drift[7] = 0.3 * rng.standard_normal((B, 2))     # a displaced real move
    query = np.zeros((T_QUERY, B), dtype=bool)
    query[4:, 1:] = True                             # lesion rows (run "lesion" only)
    return cmd, cue, w, move, obs, write, drift, query


def _run(model, st0, inputs, relaxed: bool, grads: bool, E_ep: torch.Tensor | None) -> dict:
    cmd, cue, w, move, obs, write, drift, query = inputs
    dt = model.cfg.torch_dtype
    cmd_l = torch.as_tensor(cmd, dtype=dt).requires_grad_(grads)
    cue_l = torch.as_tensor(cue, dtype=dt).requires_grad_(grads)
    pfc = StubPFC(cmd_l, cue_l, w_logits=torch.as_tensor(w, dtype=dt))
    model.zero_grad()
    rec = {k: [] for k in STATE + ("cmd", "cue", "x_cue", "a", "a_jump")}
    st = st0
    for t in range(T_QUERY):
        inp = StepInput(t, torch.as_tensor(obs[t]), torch.as_tensor(move[t]), torch.as_tensor(write[t]),
                        query=torch.as_tensor(query[t]), E=E_ep,
                        drift=torch.as_tensor(drift[t], dtype=dt) if drift[t].any() else None)
        st, out = step(model, pfc, st, inp, relaxed=relaxed)
        for k in STATE:
            rec[k].append(getattr(st, k))
        for k in ("cmd", "cue", "x_cue", "a"):
            rec[k].append(getattr(out, k))
        rec["a_jump"].append(out.a_jump if out.a_jump is not None else torch.full_like(out.a, np.nan))
    res = {k: torch.stack(v).detach().numpy() for k, v in rec.items()}
    res.update({f"mem_{k}": v.detach().numpy() for k, v in st.mem.tensors().items()})
    if grads:
        g = np.random.default_rng(7)
        loss = sum((torch.as_tensor(g.standard_normal(x.shape), dtype=dt) * x).sum()
                   for x in (torch.stack(rec[k]) for k in ("x_rec", "r", "n", "blank", "v_in", "v_out")))
        loss.backward()
        res.update(grad_cmd=cmd_l.grad.numpy(), grad_cue=cue_l.grad.numpy(),
                   grad_exit1=model.exit1.weight.grad.numpy())
    return res


def _steps(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([2026_11_22, seed])
    routes = _routes(rng)
    items = np.stack([rng.permutation(100)[:L] for _ in range(B)])
    out = {}
    for run, changes, relaxed, grads, own_E in (("hard", {}, False, True, False), ("relaxed", {}, True, False, False),
                                                ("lesion", {"lesion": "pfc_alone"}, False, False, False),
                                                ("episode_E", {}, False, False, True)):
        model = build_model(preset_config("v3.3", **changes), seed)
        E_ep = None
        if own_E:   # every episode has its own object rows (variant resample_items); the three markers are E's
            E_ep = model.cortex.E.unsqueeze(0).repeat(B, 1, 1)
            fresh = np.random.default_rng([5, seed]).choice([-1.0, 1.0], (B, 100, model.n_s)) / np.sqrt(model.n_s)
            E_ep[:, :100] = torch.as_tensor(fresh, dtype=E_ep.dtype)
        st0, states = _study(model, routes, items, E_ep)
        if run in ("hard", "episode_E"):
            out.update({f"{run}/study_{k}": torch.stack([getattr(s, k) for s in states]).detach().numpy()
                        for k in STATE})
        inputs = _query_inputs(np.random.default_rng([2026_11_22, seed, 1]), model.cortex.n_vocab, items)
        out.update({f"{run}/{k}": v for k, v in _run(model, st0, inputs, relaxed, grads, E_ep).items()})
    return out


def _rollout(seed: int) -> dict[str, np.ndarray]:
    model = build_model(preset_config("v3.3", n_a=16), seed)
    rp = RouteParams()
    E = model.cortex.E.numpy()
    groups = [make_route_batch(rule, n, delay, 2, make_rng(seed, 34, i), model.cfg.n_items, rp, region, items, E)
              for i, (rule, n, delay, region, items) in enumerate(SPECS)]
    mb = merge_routes(groups, E)
    pfc = make_route_pfc(model, seed)
    torch.manual_seed(1000 + seed)                   # PFC's noise
    ro = rollout(model, pfc, mb, labels=True)
    ls = losses(ro, mb, 1.0, model.cfg.activity_cost)
    out = {"cmd_logits": ro.cmd_logits.detach().numpy()}
    w = np.random.default_rng(11)
    for k, v in (("cue_logits", ro.cue_logits), ("y", ro.y), ("z", ro.z)):   # (T, B, n): kept as two projections
        v = v.detach().numpy()
        out[f"{k}_sum"] = v.sum(axis=-1)
        out[f"{k}_proj"] = v @ w.standard_normal(v.shape[-1])
    out.update(cmd=ro.cmd, cue=ro.cue, pred=ro.pred, blank=ro.blank, lab_cmd=ro.lab_cmd, lab_cue=ro.lab_cue)
    out.update({f"loss_{k}": v.detach().numpy() for k, v in ls.items()})
    return out


def run_reference(seeds=SEEDS) -> dict[str, np.ndarray]:
    """All recorded arrays, keyed 's<seed>/<part>/...'."""
    torch.set_grad_enabled(True)
    out = {}
    for seed in seeds:
        out.update({f"s{seed}/{k}": v for k, v in _steps(seed).items()})
        out.update({f"s{seed}/rollout/{k}": v for k, v in _rollout(seed).items()})
    return out


def compare(now: dict, ref) -> dict:
    """{"exact_env", "n", "n_equal", "max_abs_diff", "first_diff"}: `now` against the arrays of a loaded reference."""
    meta = {k[5:]: str(ref[k]) for k in ref.files if k.startswith("meta/")}
    exact = all(meta.get(k) == v for k, v in _env().items())
    names = sorted(k for k in ref.files if not k.startswith("meta/"))
    if sorted(now) != names:
        raise AssertionError(f"recorded arrays differ from the reference's: {sorted(set(now) ^ set(names))[:6]}")
    n_equal, worst, first = 0, 0.0, None
    for k in names:
        same = np.array_equal(now[k], ref[k], equal_nan=True)
        n_equal += int(same)
        if not same:
            first = first or k
            a, b = np.asarray(now[k], dtype=float), np.asarray(ref[k], dtype=float)
            worst = max(worst, float(np.nanmax(np.abs(a - b))) if a.shape == b.shape else float("inf"))
    return {"exact_env": exact, "n": len(names), "n_equal": n_equal, "max_abs_diff": worst, "first_diff": first,
            "reference_meta": meta}


def test_slots_step_bit_identical_to_v33():
    ref = np.load(REFERENCE, allow_pickle=False)
    res = compare(run_reference(), ref)
    if res["exact_env"]:
        assert res["n_equal"] == res["n"], f"{res['first_diff']} differs from the v3.3 reference"
    else:
        assert res["max_abs_diff"] <= 1e-12, f"{res['first_diff']} differs from the v3.3 reference"


def _write_reference():
    arrays = run_reference()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "hpcpfc_lab"], capture_output=True,
                                text=True).stdout.strip())
    meta = {**_env(), "commit": commit, "model_code_dirty": str(dirty)}
    REFERENCE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE, **arrays, **{f"meta/{k}": np.array(v) for k, v in meta.items()})
    print(f"wrote {REFERENCE} ({REFERENCE.stat().st_size / 1e3:.0f} kB), {len(arrays)} arrays, meta {meta}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python tests/test_v34_slots_unchanged.py --write")
    _write_reference()
