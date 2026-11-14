"""v3-M0: the v2.0 model's (phasor MEC, memory "linear") step() outputs are bit-identical before and after the v3 code.

v3-M0 adds the CA1 slot layer, the place-cell CA3 and the headings behind the same step() (ModelConfig.memory,
ca3_code, heading). The defaults of v1.2 and v2.0 must not change: tests/test_v2_onehot_unchanged.py covers v1.2, this
module covers v2.0. The reference file tests/data/v3_phasor_step_reference.npz was written by this module at commit
37385d3 (lab/v2-m0, before any v3 change) with

    .venv/bin/python tests/test_v3_phasor_unchanged.py --write

The episode is the one of test_v2_onehot_unchanged (seed 0, batch 3: a 4 x 4 snake study with writes, then 12 query
steps of random command / cue logits that mix moves and jumps, with real moves on some rows of some steps), with
ModelConfig(mec="phasor"). Three runs from the same study state: hard forward with gradients of a fixed loss on the
logits and exit 1; relaxed forward; the pfc_alone lesion with blank_tau. Every step's state and diagnostics are
compared bit for bit when the platform and torch version match the reference's (else to 1e-12).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig
from hpcpfc_lab.model.m0_check import study

sys.path.insert(0, str(Path(__file__).parent))
from test_v2_onehot_unchanged import B, SIDE, _env, _query_inputs, _run  # noqa: E402

REFERENCE = Path(__file__).parent / "data" / "v3_phasor_step_reference.npz"


def run_reference_episode() -> dict[str, np.ndarray]:
    """All recorded arrays of the three runs, keyed '<run>/<name>'."""
    torch.set_grad_enabled(True)
    rng = np.random.default_rng(2026_11_13)
    starts = rng.integers(0, 56, (B, 2))
    objs = np.stack([rng.permutation(100)[:SIDE * SIDE] for _ in range(B)])
    cmd, cue, move, query = _query_inputs(rng, 103, objs)
    out = {}
    for run, cfg, relaxed, grads in (("hard", ModelConfig(mec="phasor"), False, True),
                                     ("relaxed", ModelConfig(mec="phasor"), True, False),
                                     ("lesion", ModelConfig(mec="phasor", lesion="pfc_alone", blank_tau=0.05), False,
                                      False)):
        model = build_model(cfg, seed=0)
        st0, tr = study(model, starts, SIDE, objs)
        if run == "hard":
            out.update({f"study/{k}": getattr(tr, k).numpy() for k in ("g", "h", "s_hat", "e")})
        out.update({f"{run}/{k}": v for k, v in _run(model, st0, cmd, cue, move, query, relaxed, grads).items()})
    return out


def test_phasor_step_bit_identical_to_v20():
    ref = np.load(REFERENCE, allow_pickle=False)
    meta = {k[5:]: str(ref[k]) for k in ref.files if k.startswith("meta/")}
    exact = all(meta.get(k) == v for k, v in _env().items())
    now = run_reference_episode()
    assert sorted(now) == sorted(k for k in ref.files if not k.startswith("meta/"))
    for k, v in now.items():
        if exact:
            assert np.array_equal(v, ref[k], equal_nan=True), f"{k} differs from the v2.0 reference"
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
        sys.exit("usage: python tests/test_v3_phasor_unchanged.py --write")
    _write_reference()
