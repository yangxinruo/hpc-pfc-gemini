"""v3.x direction 1: how the mismatch n changes PFC's state (plan step 6; the ablation of 2026-11-15 found that the
main network relies on n, which the scripted controller never reads). Records of scripts/v3_an_record.py (set
"survey" of configs/v3/analysis.json and / or analysis_m4.json). No training. Figure: scripts/v3_an_plot_m4.py --n.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_an_n --records <record run dir> [<record run dir> ...] --only main_s0 ... x32_s0 ...

In the query PFC sees nothing, so n compares what is stored where the pointer is with PFC's own cue of the previous
step (model.step: the comparison target is x_cue where nothing is observed): n near 0 says "the pointer is on the
item I just cued". Situations of the query (route rules A1, A2, A3, A5, B2; main networks; from t_act on):

    arrived      the step after an executed jump (the pointer is on the landmark jumped to)
    walk_blank   the controller is walking and the pointer reads nothing
    walk_next    walking, the pointer reads a landmark other than the last one reached (the next one, before the jump)
    walk_last    walking, the pointer still reads the landmark just left
    stopped      the controller has stopped (DONE)

For each: the distribution of n, and a one-step intervention, open loop and without noise: z_t recomputed from the
recorded z_{t-1} and input x_t with n set to 0 or to 1 (the other inputs as recorded), against z_t recomputed with
the recorded n. Reported: how often the command changes and to what (+x, -x, +y, -y, stay, jump), how often the answer
changes (argmax over the episode's route items and markers), and |dz| relative to the typical step |z_t - z_{t-1}|.
The intervention changes one input at one step; what HPC would do with a different command is not simulated.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_an_n/: run_meta.json, n.log, results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.analysis import events
from hpcpfc_lab.analysis.record import ALL_RULES, Record, load_network, record_path
from hpcpfc_lab.paths import new_run_dir, write_run_meta

SITUATIONS = ("arrived", "walk_blank", "walk_next", "walk_last", "stopped")
COMMANDS = ("+x", "-x", "+y", "-y", "stay", "jump")
WALK, DONE = 2, 3
MAX_ROWS = 4000


def situations(rec: Record) -> dict[str, np.ndarray]:
    st = rec.st
    rule = np.asarray(ALL_RULES)[rec.per_step("rule")]
    acting = (st["phase"] == 2) & (events.query_step(rec) >= 0) & np.isin(rule, ("A1", "A2", "A3", "A5", "B2"))
    stage, read, last = st["stage"], st["read_slot"], st["last_slot"]
    walking = acting & (stage == WALK)
    return {"arrived": acting & events.arrived(rec),
            "walk_blank": walking & (read == -1) & ~events.arrived(rec),
            "walk_next": walking & (read >= 0) & (read != last) & ~events.arrived(rec),
            "walk_last": walking & (read >= 0) & (read == last) & ~events.arrived(rec),
            "stopped": acting & (stage == DONE)}


@torch.no_grad()
def intervene(net, rec: Record, rows: np.ndarray, value: float) -> dict:
    """The one-step intervention on rows (module docstring)."""
    pfc = net.pfc
    n_col = rec.meta["x_blocks"]["n"][0]
    prev = rows - 1                                  # rows are never t = 0 (the query starts after the study)
    z_prev = torch.as_tensor(rec.st["z"][prev].astype(np.float64))
    x = torch.as_tensor(rec.st["x"][rows].astype(np.float64))
    x2 = x.clone()
    x2[:, n_col] = value
    z0, z1 = pfc.gru(x, z_prev), pfc.gru(x2, z_prev)
    c0, c1 = pfc.W_cmd(z0).argmax(-1).numpy(), pfc.W_cmd(z1).argmax(-1).numpy()
    # the answer among the episode's route items (and markers): beta E_j . U_y z
    E = torch.as_tensor(rec.ep["E_route"][rec.st["ep"][rows]].astype(np.float64))      # (n, L_max + 2, N_s)
    valid = torch.as_tensor(rec.ep["tokens"][rec.st["ep"][rows]] >= 0)
    def answer(z):
        lg = torch.einsum("bn,bjn->bj", pfc.U_y(z), E)
        return torch.where(valid, lg, torch.full_like(lg, -1e9)).argmax(-1).numpy()
    a0, a1 = answer(z0), answer(z1)
    step = (torch.as_tensor(rec.st["z"][rows].astype(np.float64)) - z_prev).norm(dim=-1)
    dz = (z1 - z0).norm(dim=-1)
    trans = np.zeros((len(COMMANDS), len(COMMANDS)), dtype=int)
    np.add.at(trans, (c0, c1), 1)
    return {"n": int(len(rows)), "cmd_changed": float((c0 != c1).mean()), "answer_changed": float((a0 != a1).mean()),
            "dz_over_step": float((dz / step.clamp(min=1e-9)).median()), "transitions": trans.tolist(),
            "cmd_before": np.bincount(c0, minlength=len(COMMANDS)).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", required=True, help="record run directories")
    ap.add_argument("--only", nargs="*", default=None, help="network labels (default: every main network)")
    ap.add_argument("--set", default="survey")
    ap.add_argument("--tag", default="v3_an_n")
    args = ap.parse_args()
    jobs = []
    for r in args.records:
        run = Path(r).expanduser().resolve()
        for label, src in json.loads((run / "analysis_config.json").read_text())["networks"].items():
            if (args.only is None and not label.startswith("alone")) or (args.only and label in args.only):
                jobs.append((run, label))
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, {"records": args.records, "jobs": [j[1] for j in jobs], "set": args.set}, seed=0)
    log_file = open(run_dir / "n.log", "a")

    def log(s=""):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    out = {}
    rng = np.random.default_rng(0)
    try:
        for run, label in jobs:
            rec = Record.load(record_path(run / "records", label, args.set))
            net = load_network(rec.meta["run"], label)
            n_col = rec.meta["x_blocks"]["n"][0]
            n = rec.st["x"][:, n_col].astype(np.float32)
            res = {}
            for name, m in situations(rec).items():
                rows = np.flatnonzero(m)
                if len(rows) < 20:
                    continue
                if len(rows) > MAX_ROWS:
                    rows = np.sort(rng.choice(rows, MAX_ROWS, replace=False))
                v = n[rows]
                res[name] = {"n_mean": float(v.mean()), "n_q": np.quantile(v, [0.05, 0.5, 0.95]).tolist(),
                             "set0": intervene(net, rec, rows, 0.0), "set1": intervene(net, rec, rows, 1.0)}
                log(f"{label} {name:10s}: n mean {v.mean():.3f} (5/50/95% {np.round(res[name]['n_q'], 3).tolist()}); "
                    f"n -> 0: cmd changed {res[name]['set0']['cmd_changed']:.3f}, answer {res[name]['set0']['answer_changed']:.3f}; "
                    f"n -> 1: cmd changed {res[name]['set1']['cmd_changed']:.3f}, answer {res[name]['set1']['answer_changed']:.3f}; "
                    f"|dz| / |step| {res[name]['set1']['dz_over_step']:.2f}")
            out[label] = res
            (run_dir / "results.json").write_text(json.dumps(out))
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
