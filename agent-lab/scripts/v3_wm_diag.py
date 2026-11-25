"""Stage C, working-memory variant: first deviations from the scripted controller, in steps since the cue
(hpcpfc_lab.tasks.route_cue_diag), for trained route PFCs with and without the variant. No training.

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_wm_diag --runs <run dir> [<run dir> ...] --tag v3_wm_diag_m3

Each run is a finished run of scripts/v3_m3_train.py (its config and seed; checkpoint checkpoints/final.pt). For
every run and every cue setting in --cue (default: "none", the default token, and 1, the variant), the same episodes
(training region, training objects with fresh embeddings, A3 with k <= k_max) of each (rule, L) over the delays
(--n per (rule, L, delay)) run with PFC's own choices and the controller's labels; PFC's noise is seeded the same way
in both settings, so the outcomes pair up episode by episode. Per episode: correct (strict), since_cue, progress,
kind of the first deviation, A3's k, B2's far flag.

Writes $HPC_PFC_RUNS/lab/<stamp>_<tag>/ with run_meta.json, diag.log, diag.json ({"runs": [{run, seed, cue: {setting:
{rule: {L: {...per-episode lists}}}}}]}) and a short report. Figures: scripts/v3_wm_plot.py.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route import REPLAY_RULES, RULES, make_route_batch
from hpcpfc_lab.tasks.route_cue_diag import KINDS, first_deviations
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_rollout import rollout, score
from hpcpfc_lab.tasks.route_train import delay_of, load_route_train_config, make_route_pfc, n_delays, setup_exit1
from hpcpfc_lab.tasks.seq import make_rng

DIAG_KEY = 60


def parse_cue(s: str):
    return None if s.lower() == "none" else int(s)


def diag_run(src: Path, cues, lengths, n: int, log) -> dict:
    meta = json.loads((src / "run_meta.json").read_text())
    raw, seed = copy.deepcopy(meta["config"]), int(meta["seed"])
    raw.setdefault("route", {})["cue_steps"] = None
    c0 = load_route_train_config(raw)
    if max(lengths) + 2 > c0.model.n_a:
        raw.setdefault("model", {})["n_a"] = max(lengths) + 2
    model = build_model(load_route_train_config(raw).model, seed)
    setup_exit1(model, c0.exit1, seed)
    pfc = make_route_pfc(model, seed)
    ck = load_params(src / "checkpoints" / "final.pt", model, pfc)
    E = model.cortex.E.detach().cpu().numpy()
    k_max = c0.train.k_max
    out = {"run": src.name, "seed": seed, "step": int(ck["step"]), "cue": {}}
    for cue in cues:
        raw_c = copy.deepcopy(raw)
        raw_c["route"]["cue_steps"] = cue
        c = load_route_train_config(raw_c)
        rp = c.route
        res = {}
        t0 = time.time()
        for ri, rule in enumerate(RULES):
            for L in lengths:
                rng = make_rng(seed, DIAG_KEY, ri, L)            # the same episodes for every cue setting
                k_range = (1, k_max) if rule == "A3" else None
                groups = [make_route_batch(rule, L, delay_of(rp, rule, di), n, rng, model.cfg.n_items, rp, "train",
                                           "train", E, k_range) for di in range(n_delays(rp))]
                mb = merge_routes(groups, E)
                with torch.random.fork_rng(devices=[]), torch.no_grad():
                    torch.manual_seed(1000 * seed + 37 * ri + L)
                    ro = rollout(model, pfc, mb, labels=True, cp=c.controller, hard=True)
                sc = score(ro, mb)
                t_query = np.concatenate([np.full(g.B, g.t_query) for g in groups])
                until = None if rule in REPLAY_RULES else sc["answer_step"]
                dev = first_deviations(ro.cmd, ro.cue, ro.lab_cmd, ro.lab_cue, ro.lab_cue_used, mb.act, t_query,
                                       until)
                res.setdefault(rule, {})[str(L)] = {
                    "correct": sc["episode_correct"].tolist(), "lenient": sc["lenient_correct"].tolist(),
                    "since_cue": dev["since_cue"].tolist(), "progress": dev["progress"].tolist(),
                    "kind": list(dev["kind"]), "delay_index": np.repeat(np.arange(len(groups)), n).tolist(),
                    "k": np.concatenate([g.k for g in groups]).tolist(),
                    "far": np.concatenate([g.far for g in groups]).tolist(),
                    "T_q": [g.T_q for g in groups], "t_act_minus_t_query": [g.t_act - g.t_query for g in groups]}
        tag = "none" if cue is None else str(cue)
        out["cue"][tag] = res
        log(f"{src.name} cue {tag}: {time.time() - t0:.0f} s")
        for rule in RULES:
            accs = " ".join(f"{np.mean(res[rule][str(L)]['correct']):.3f}" for L in lengths)
            log(f"    {rule}  acc per L {list(lengths)}: {accs}")
    return out


def report(diag: dict, lengths) -> list[str]:
    lines = []
    for r in diag["runs"]:
        lines.append(f"{r['run']} (seed {r['seed']}, step {r['step']})")
        for tag, res in r["cue"].items():
            lines.append(f"  cue {tag}")
            for rule in RULES:
                acc = [np.mean(res[rule][str(L)]["correct"]) for L in lengths]
                since = np.concatenate([res[rule][str(L)]["since_cue"] for L in lengths])
                kinds = np.concatenate([res[rule][str(L)]["kind"] for L in lengths])
                off = since >= 0
                kc = {k: int((kinds == k).sum()) for k in KINDS[1:] if (kinds == k).any()}
                med = f"{np.median(since[off]):.0f}" if off.any() else "-"
                lines.append(f"    {rule}: acc {' '.join(f'{a:.3f}' for a in acc)}; deviated {off.mean():.3f}, "
                             f"median steps since cue {med}; kinds {kc}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="finished run directories of scripts/v3_m3_train.py")
    ap.add_argument("--cue", nargs="+", default=["none", "1"], help="cue settings: 'none' or an int (cue_steps)")
    ap.add_argument("--lengths", type=int, nargs="+", default=[2, 3, 4, 6, 8, 12])
    ap.add_argument("--n", type=int, default=32, help="episodes per (rule, L, delay)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_wm_diag")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cues = [parse_cue(s) for s in args.cue]

    run_dir = new_run_dir(args.tag)
    cfg = {"runs": [str(Path(r).expanduser().resolve()) for r in args.runs], "cue": args.cue,
           "lengths": args.lengths, "n": args.n, "diag_key": DIAG_KEY}
    write_run_meta(run_dir, cfg, None, extra={"threads": args.threads})
    log_file = open(run_dir / "diag.log", "a")

    def log(s):
        print(s, flush=True)
        log_file.write(s + "\n")
        log_file.flush()

    try:
        log(f"run directory: {run_dir}")
        diag = {"config": cfg, "runs": [diag_run(Path(r).expanduser().resolve(), cues, args.lengths, args.n, log)
                                        for r in args.runs]}
        (run_dir / "diag.json").write_text(json.dumps(diag, default=jsonable))
        lines = report(diag, args.lengths)
        (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
        for line in lines:
            log(line)
        log(f"done; run directory: {run_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
