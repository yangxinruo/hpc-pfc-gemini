"""Frozen counter tests on fresh positions and counterfactual edits of fast memory."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from hpcpfc_lab.model.step import step
from hpcpfc_lab.model.v35_m0_check import _visit_env
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_counter import (
    execute, integer_tape, make_probe, prepare_tapes, query_input, reference, score_execution,
)
from scripts.v35_counter_train import evaluate, init_model


@torch.no_grad()
def edit_memory(model, pfc, cfg, spec):
    """Fork after one native increment. Preserve z, g and all cortical readouts across forks."""
    origins = spec["origins"] * spec["trials_per_origin"]
    batch = len(origins)
    bits, gap = cfg["bits"], cfg["gap"]
    begin = model.cfg.n_items
    state, paths = prepare_tapes(model, origins, 0, bits, gap)
    probe = make_probe(model, paths)
    prefix, _ = reference(0, bits, gap, increments=1)
    exact = np.ones(batch, dtype=bool)
    torch.manual_seed(spec["intervention_seed"])
    inp = query_input(model, batch)
    for a in prefix:
        state, out = step(model, pfc, state, inp)
        w = np.where(out.wrote.numpy(), out.cue.argmax(1).numpy(), -1)
        report = out.y.argmax(1).numpy()
        continuing = ~np.isin(report, [begin, begin+1]) if cfg.get("dual_terminal") else report != begin+1
        exact &= (out.cmd.argmax(1).numpy() == a.cmd) & (w == a.write) & continuing
    exact &= (probe(state) == integer_tape(1, bits, begin, begin + 1)).all(1)
    noise_state = torch.get_rng_state()
    rows = []
    for arm, item, value in (("untouched", None, 1), ("sham", 0, 1), ("flip_msb", 1, 1 + 2 ** (bits - 1))):
        fork = state
        if item is not None:
            edited, _ = _visit_env(model, state, paths[:, -2], item)
            fork = replace(state, mem=edited.mem)
        expected = integer_tape(value, bits, begin, begin + 1)
        if not (probe(fork)[exact] == expected).all():
            raise AssertionError("intervention changed the wrong tape cells")
        torch.set_rng_state(noise_state)
        run = execute(model, pfc, origins, value, cfg, prepared=(fork, paths))
        scores = score_execution(run, value, cfg, begin)
        rows.extend(dict(arm=arm, eligible=bool(exact[i]), trial=i, **s) for i,s in enumerate(scores))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v35/tape_confirm.json"))
    parser.add_argument("--bits", type=int, help="Evaluate only one configured width")
    parser.add_argument("--edit", action="store_true")
    parser.add_argument("--sigmas", type=float, nargs="+")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--suite", type=Path, help="Save an index of completed widths for this run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = json.loads(args.config.read_text())
    if args.sigmas is not None:
        spec["sigmas"] = args.sigmas
    trained = json.loads((args.checkpoint.parent / "run_meta.json").read_text())["config"]
    with args.checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    extra = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha, protocol=spec)
    if args.detach:
        suite = new_run_dir(f"v35_tape_suite_{trained['variant']}")
        write_run_meta(suite, spec, trained["model_seed"], extra=extra)
        cmd = [sys.executable, "-m", "scripts.v35_tape_confirm", "--config", str(args.config.resolve()),
               "--checkpoint", str(args.checkpoint.resolve()), "--suite", str(suite)]
        if args.sigmas is not None:
            cmd += ["--sigmas", *map(str, args.sigmas)]
        if args.bits is not None:
            cmd += ["--bits", str(args.bits)]
        if args.edit:
            parser.error("detach is only used for width suites")
        with (suite / "run.log").open("a") as log:
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        print(suite, flush=True)
        return
    model, pfc = init_model(trained, args.checkpoint)
    cfg = dict(trained, eval_origins=spec["origins"], sigmas=spec["sigmas"],
               eval_seed=spec["eval_seed"], trials_per_origin=spec["trials_per_origin"])
    cfg["dual_terminal"] = spec.get("dual_terminal", trained.get("dual_terminal", False))
    cfg["gate_conditions"] = spec.get("gate_conditions", [False, True])
    if args.edit:
        cfg["step_budget"] = len(reference(0, cfg["bits"], cfg["gap"])[0]) + spec["timeout_slack"]
        folder = new_run_dir("v35_counter_memory_edit")
        write_run_meta(folder, cfg, cfg["model_seed"], extra=extra)
        rows = edit_memory(model, pfc, cfg, spec)
        (folder / "branches.json").write_text(json.dumps(rows, indent=2))
        print(folder, flush=True)
        for arm in ("untouched", "sham", "flip_msb"):
            eligible = [r for r in rows if r["arm"] == arm and r["eligible"]]
            print(arm, sum(r["full_ok"] for r in eligible), "/", len(eligible), flush=True)
        return
    widths = spec["bits"] if args.bits is None else [args.bits]
    index = {}
    for bits in widths:
        exhaustive = spec.get("exhaustive_widths", [spec.get("exhaustive_width")])
        starts = list(range(2 ** bits)) if bits in exhaustive else [0, 2 ** (bits - 1) - 1, 2 ** bits - 1]
        cfg.update(bits=bits, starts=starts, step_budget=len(reference(0, bits, cfg["gap"])[0]) + spec["timeout_slack"])
        folder = new_run_dir(f"v35_counter_confirm_L{bits}_{trained['variant']}_s{trained['train_seed']}")
        write_run_meta(folder, cfg, cfg["model_seed"], extra=extra)
        print(folder, flush=True)
        evaluate(folder, model, pfc, cfg)
        if args.suite is not None:
            index[bits] = str(folder)
            (args.suite / "widths.json").write_text(json.dumps(index, indent=2))
    if args.suite is not None:
        (args.suite / "complete.json").write_text(json.dumps({"widths": widths}))


if __name__ == "__main__":
    main()
