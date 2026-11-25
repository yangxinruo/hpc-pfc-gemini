"""v2-M0: the one-hot (v1.2) model's step() outputs are bit-identical before and after the MEC refactor.

v2-M0 moved the commanded-move and jump arithmetic of step() into MEC methods (MEC.move, MEC.jump) so that the
phasor MEC can sit behind the same step(). The reference file tests/data/v2_onehot_step_reference.npz was written by
this module at commit 2dcd866 (lab/v11-m3, before the change) with

    .venv/bin/python tests/test_v2_onehot_unchanged.py --write

The episode (seed 0, default ModelConfig, batch 3): a 4 x 4 snake study with writes, then 12 query steps of random
command / cue logits that mix moves and jumps, with real moves on some rows of some steps. Three runs from the same
study state: hard forward with gradients of a fixed loss on the logits and exit 1; relaxed forward; the pfc_alone
lesion with blank_tau. Every step's state and diagnostics are compared bit for bit when the platform and torch version
match the reference's (else to 1e-12, since another BLAS may round differently).
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.m0_check import study
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, N_MOVES
from hpcpfc_lab.model.pfc import StubPFC
from hpcpfc_lab.model.step import StepInput, step

REFERENCE = Path(__file__).parent / "data" / "v2_onehot_step_reference.npz"
B, SIDE, T_QUERY = 3, 4, 12


def _env() -> dict:
    return {"machine": platform.machine(), "system": platform.system(), "torch": torch.__version__}


def _query_inputs(rng: np.random.Generator, n_vocab: int, objs: np.ndarray):
    """Random logits (cue logits favour the studied objects, so jumps land in the room) and real moves on some rows."""
    cmd = rng.standard_normal((T_QUERY, B, N_COMMANDS)) * 2.0
    cmd[:, :, JUMP] += rng.choice([0.0, 4.0], (T_QUERY, B), p=[0.6, 0.4])
    cue = rng.standard_normal((T_QUERY, B, n_vocab))
    for t in range(T_QUERY):
        for b in range(B):
            cue[t, b, objs[b, rng.integers(objs.shape[1])]] += 5.0
    move = np.full((T_QUERY, B), -1)
    move[3, 0] = 0                                   # one row moves for real, the others follow PFC
    move[7, :] = rng.integers(0, N_MOVES, B)         # every row moves for real
    move[9, 2] = 3
    query = np.zeros((T_QUERY, B), dtype=bool)
    query[4:, 1:] = True                             # lesion rows (run "lesion" only)
    return cmd, cue, move, query


def _run(model, st0, cmd, cue, move, query, relaxed: bool, grads: bool) -> dict:
    dt = model.cfg.torch_dtype
    cmd_l = torch.as_tensor(cmd, dtype=dt).requires_grad_(grads)
    cue_l = torch.as_tensor(cue, dtype=dt).requires_grad_(grads)
    pfc = StubPFC(cmd_l, cue_l)
    model.zero_grad()
    rec = {k: [] for k in ("g", "h", "x_rec", "r", "n", "s_hat", "e", "cmd", "cue", "u")}
    st = st0
    for t in range(T_QUERY):
        inp = StepInput(t, torch.full((B,), -1), torch.as_tensor(move[t]), torch.zeros(B, dtype=torch.bool),
                        query=torch.as_tensor(query[t]))
        st, out = step(model, pfc, st, inp, relaxed=relaxed)
        for k, v in (("g", st.g), ("h", st.h), ("x_rec", st.x_rec), ("r", st.r), ("n", st.n), ("s_hat", out.s_hat),
                     ("e", out.e), ("cmd", out.cmd), ("cue", out.cue)):
            rec[k].append(v)
        rec["u"].append(out.u if out.u is not None else torch.full((B, model.mec.n_g), np.nan, dtype=dt))
    res = {k: torch.stack(v).detach().numpy() for k, v in rec.items()}
    if grads:
        w = np.random.default_rng(7)
        loss = sum((torch.as_tensor(w.standard_normal(x.shape), dtype=dt) * x).sum()
                   for x in (torch.stack(rec["x_rec"]), torch.stack(rec["r"]), torch.stack(rec["n"])))
        loss.backward()
        res.update(grad_cmd=cmd_l.grad.numpy(), grad_cue=cue_l.grad.numpy(),
                   grad_exit1=model.exit1.weight.grad.numpy())
    return res


def run_reference_episode() -> dict[str, np.ndarray]:
    """All recorded arrays of the three runs, keyed '<run>/<name>'."""
    torch.set_grad_enabled(True)
    rng = np.random.default_rng(2026_11_08)
    starts = rng.integers(0, 56, (B, 2))
    objs = np.stack([rng.permutation(100)[:SIDE * SIDE] for _ in range(B)])
    cmd, cue, move, query = _query_inputs(rng, 103, objs)
    out = {}
    for run, cfg, relaxed, grads in (("hard", ModelConfig(), False, True),
                                     ("relaxed", ModelConfig(), True, False),
                                     ("lesion", ModelConfig(lesion="pfc_alone", blank_tau=0.05), False, False)):
        model = build_model(cfg, seed=0)
        st0, tr = study(model, starts, SIDE, objs)
        if run == "hard":
            out.update({f"study/{k}": getattr(tr, k).numpy() for k in ("g", "h", "s_hat", "e")})
        out.update({f"{run}/{k}": v for k, v in _run(model, st0, cmd, cue, move, query, relaxed, grads).items()})
    return out


def test_onehot_step_bit_identical_to_v12():
    ref = np.load(REFERENCE, allow_pickle=False)
    meta = {k[5:]: str(ref[k]) for k in ref.files if k.startswith("meta/")}
    exact = all(meta.get(k) == v for k, v in _env().items())
    now = run_reference_episode()
    assert sorted(now) == sorted(k for k in ref.files if not k.startswith("meta/"))
    for k, v in now.items():
        if exact:
            assert np.array_equal(v, ref[k], equal_nan=True), f"{k} differs from the v1.2 reference"
        else:
            np.testing.assert_allclose(v, ref[k], rtol=0, atol=1e-12, equal_nan=True, err_msg=k)


def _write_reference():
    arrays = run_reference_episode()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "hpcpfc_lab"], capture_output=True,
                                text=True).stdout.strip())
    meta = {**_env(), "commit": commit, "model_code_dirty": str(dirty)}
    REFERENCE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE, **arrays, **{f"meta/{k}": np.array(v) for k, v in meta.items()})
    print(f"wrote {REFERENCE} ({REFERENCE.stat().st_size / 1e3:.0f} kB), {len(arrays)} arrays, meta {meta}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python tests/test_v2_onehot_unchanged.py --write")
    _write_reference()
