"""M2d: the backward-beta diagnostic (hpcpfc_lab/tasks/grad_diag.py), no training.

For each seed (its M2c final.pt, PFC noise off) and each probe of the config (A4 at its start; A2, A3 on PFC's own
run and with one wrong command per episode): Delta (the true change of the answer loss when the command or cue of a
query step is changed and the episode rerun) and d (the change one backward pass predicts) for every backward beta,
closed and open, and d_open split by readout. summary.json has grad_diag.agreement() for every (probe, variant, kind),
the gradient norms on the trained parameters (answer loss per backward beta, and the imitation loss of training as a
reference), and what PFC does on each probe. arrays/ keeps every d and Delta for the figures (float32).

Run from agent-lab/ (one process per seed in parallel; each writes its own run directory):
    .venv/bin/python -m scripts.v11_m2d_grad_diag --config configs/v11/m2d_grad_diag.json --seeds 0
    .venv/bin/python -m scripts.v11_plot_m2d --runs <run directories>

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2d_grad_diag_s<seed>/ (or ..._grad_diag/ for several seeds).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.mec import COMMAND_NAMES, JUMP, N_COMMANDS
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks import grad_diag as gd
from hpcpfc_lab.tasks.seq import make_rng

RNG_KEY = 93   # spawn key of the probes' episodes (training used 40-42, the stop diagnostics 91-92, the checks 94)


def behavior(a: dict) -> dict:
    """What PFC does in the query phase: commands per step, the slot each jump cues, where it ends."""
    cmd, cue, tokens = a["fact_cmd"], a["fact_cue"], a["tokens"]
    T_q, B = cmd.shape
    counts = np.stack([(cmd == c).sum(axis=1) for c in range(N_COMMANDS)], axis=1)   # (T_q, N_COMMANDS)
    slot = np.full((T_q, B), -1)
    for q in range(T_q):
        hit = tokens == cue[q][:, None]
        slot[q] = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    L = tokens.shape[1] - 2
    names = {"X": a["x_slot"], "Y": a["y_slot"]}
    jumps = cmd == JUMP
    first = np.where(jumps.any(axis=0), jumps.argmax(axis=0), -1)
    first_slot = np.array([slot[q, b] if q >= 0 else -2 for b, q in enumerate(first)])
    cued = {"none": int((first < 0).sum()), "BEGIN": int((first_slot == 0).sum()),
            "END": int((first_slot == L + 1).sum()), "not in sequence": int(((first >= 0) & (first_slot == -1)).sum())}
    for k, s in names.items():
        if (s >= 0).any():
            cued[k] = int(((first >= 0) & (first_slot == s)).sum())
    side = 60
    end_slot = np.mod(a["fact_pos"][-1, :, 0] - a["start"][:, 0], side)
    on_row = a["fact_pos"][-1, :, 1] == a["start"][:, 1]
    return {"cmd_counts": counts.tolist(), "command_names": list(COMMAND_NAMES), "first_jump_q": first.tolist(),
            "first_jump_cue": cued, "n_jumps": jumps.sum(axis=0).tolist(), "end_slot": end_slot.tolist(),
            "end_on_row": on_row.tolist(), "x_slot": a["x_slot"].tolist(), "y_slot": a["y_slot"].tolist(),
            "p_cmd_executed_median": float(np.median(np.take_along_axis(a["fact_p_cmd"], cmd[..., None], -1))),
            "correct": float(a["fact_correct"].mean())}


def run_seed(raw: dict, seed: int, run_dir: Path, probes=None, log=print) -> dict:
    model, pfc, sp, info = gd.load_source(raw, seed)
    dp = gd.DiagParams.from_dict(raw["diag"])
    arr_dir = run_dir / "arrays"
    arr_dir.mkdir(exist_ok=True)
    rows, norms, behav = [], {}, {}
    for i, probe in enumerate(dp.probes):
        if probes and probe.name not in probes:
            continue
        t0 = time.perf_counter()
        res = gd.run_probe(model, pfc, sp, dp, probe, make_rng(seed, RNG_KEY, i), log=log)
        a = res["arrays"]
        rows += [{"seed": seed, **r} for r in gd.summarize(a, dp, probe)]
        norms[probe.name] = res["param_norms"]
        behav[probe.name] = behavior(a)
        np.savez_compressed(arr_dir / f"s{seed}_{probe.name}.npz",
                            **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in a.items()})
        log(f"seed {seed} {probe.name}: accuracy {res['accuracy']:.3f}, {time.perf_counter() - t0:.0f} s")
    return {"seed": seed, **info, "rows": rows, "param_norms": norms, "behavior": behav}


def report_lines(results: list[dict]) -> list[str]:
    """Closed d at beta_wta 30 for commands, and the beta grid for cues, per probe (picks right / sign)."""
    lines = []
    for r in results:
        lines.append(f"seed {r['seed']} ({r['source_run']}, step {r['source_step']})")
        by = {(x["probe"], x["variant"], x["kind"]): x for x in r["rows"]}
        for probe in r["behavior"]:
            b = r["behavior"][probe]
            lines.append(f"  {probe}: accuracy {b['correct']:.3f}; first jump cues {b['first_jump_cue']}; "
                         f"median p(executed command) {b['p_cmd_executed_median']:.3f}")
            for kind in gd.KINDS:
                cells = []
                for key in sorted({k[1] for k in by if k[0] == probe and k[2] == kind}):
                    x = by[(probe, key, kind)]
                    if "pick" in x:
                        cells.append(f"{key} pick {x['pick']:.2f} (chance {x['chance']:.2f}) sign {x['sign']:.2f}")
                lines.append(f"    {kind}: " + "; ".join(cells))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the config's seeds")
    ap.add_argument("--probes", nargs="+", default=None, help="probe names (e.g. A4_L4 A2_L8_perturb); default all")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    seeds = args.seeds if args.seeds is not None else [int(s) for s in raw["seeds"]]
    tag = "v11_m2d_grad_diag" + (f"_s{seeds[0]}" if len(seeds) == 1 else "")
    run_dir = new_run_dir(tag)
    write_run_meta(run_dir, raw, seeds[0] if len(seeds) == 1 else None,
                   extra={"config_path": args.config, "seeds": seeds, "probes": args.probes, "threads": args.threads,
                          "rng_key": RNG_KEY})
    print(f"run directory: {run_dir}", flush=True)
    log = lambda s: print(s, flush=True)
    results = [run_seed(raw, s, run_dir, args.probes, log) for s in seeds]
    (run_dir / "summary.json").write_text(json.dumps(results, default=jsonable))
    lines = report_lines(results)
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
