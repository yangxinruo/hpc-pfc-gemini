"""T0 check without training: path integration + cue recall in one pipeline.

Run from agent-lab/:
    .venv/bin/python -m scripts.t0_walk_recall --config configs/t0/ring1d.json
    .venv/bin/python -m scripts.t0_walk_recall --config configs/t0/torus2d.json --seeds 0

Prints tables (mean +- sd over seeds) and the A / B criteria per seed, and
writes $HPC_PFC_RUNS/lab/<stamp>_t0_walk_recall_<config stem>/ with
run_meta.json, report.txt, summary.json and outputs_seed<s>.npz.
Figures: scripts/plot_t0_walk_recall.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.hpc.t0_check import evaluate, load_t0_config, run_t0
from hpcpfc_lab.paths import new_run_dir, write_run_meta


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serializable: {type(x)}")


def _stats(values) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "-"
    if all(isinstance(v, (bool, np.bool_)) for v in vals):
        return "/".join("y" if v else "n" for v in vals)
    if all(isinstance(v, (int, np.integer)) for v in vals):
        return str(vals[0]) if len(set(vals)) == 1 else "/".join(str(v) for v in vals)
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.4g}" if len(a) == 1 or a.std() == 0 else f"{a.mean():.4g}+-{a.std():.2g}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    line = lambda cells: "  ".join(c.rjust(w) for c, w in zip(cells, widths))
    return "\n".join([line(header), line(["-" * w for w in widths])] + [line(r) for r in rows])


def format_report(per_seed: dict, crit_rows: dict, cfg) -> str:
    seeds = list(per_seed)
    S = [per_seed[s] for s in seeds]
    out = [f"seeds: {seeds}  (integers are listed per seed; floats are mean+-sd over seeds)",
           f"grid: periods {cfg.periods}, dim {cfg.dim}, n_pos {S[0]['n_pos']}, Ng {S[0]['n_grid']}; "
           f"Np {cfg.n_place}, Ns {cfg.n_sensory}, c {cfg.conn_prob}, theta {cfg.theta}, n_iter {cfg.n_iter}",
           f"non-fixed points over the whole grid range: {_stats([s['n_nonfixed_all'] for s in S])}; "
           f"full laps return to start: {_stats([s['laps_return_to_start'] for s in S])}", ""]

    envs = [[s["envs"][i] for s in S] for i in range(len(S[0]["envs"]))]
    cols = [("size", "size"), ("L", "n_positions"), ("L/Np", "n_over_Np"), ("rank", "rank"), ("min_sv", "min_sv"),
            ("p2i_bit_err", "pos2item_bit_error"), ("p2i_exact", "pos2item_exact"),
            ("p2i_nearest", "pos2item_nearest_acc"), ("walk_exact", "walk_pos2item_exact"),
            ("i2p_acc", "item2pos_acc"), ("i2p_wrong", "item2pos_n_wrong"), ("nonfixed", "n_nonfixed_env"),
            ("err_dist_med", "item2pos_err_dist_median"), ("err_in_env", "item2pos_err_in_env"),
            ("i2i_bit_err", "roundtrip_bit_error")]
    out.append("== position -> item (p2i), item -> position with clean cues (i2p), item -> item (i2i)")
    out.append(_table([c[0] for c in cols], [[_stats([e[k] for e in env]) for _, k in cols] for env in envs]))
    out.append("p2i: s^ = sign(W_sp ReLU(W_pg g - theta)) along the route; walk_exact: same along a new random walk;")
    out.append("i2p: decoded position == true position; nonfixed: scaffold non-fixed points in the environment;")
    out.append("err_dist_med: median ring/torus L1 distance of wrong decodes; err_in_env: wrong decodes landing in the env.\n")

    rows = []
    for env in envs:
        for j, c in enumerate(env[0]["walk_from_cue"]):
            cs = [e["walk_from_cue"][j] for e in env]
            rows.append([str(env[0]["size"]), str(c["v"]), _stats([x["n_pairs"] for x in cs]),
                         _stats([x["acc"] for x in cs]), _stats([x["acc_fixed_start"] for x in cs]),
                         _stats([x["nearest_acc"] for x in cs])])
    out.append("== item -> walk v -> item (recall the position of a cue, shift by v, read out)")
    out.append(_table(["size", "v", "n_pairs", "exact", "exact_fixed_start", "nearest"], rows))
    out.append("exact: all bits right; nearest: the closest stored item is the one at the target.\n")

    rows = []
    for env in envs:
        if "noisy_cue" not in env[0]:
            continue
        for j, r in enumerate(env[0]["noisy_cue"]):
            rs = [e["noisy_cue"][j] for e in env]
            rows.append([str(env[0]["size"]), f"{r['flip']:.2f}"] +
                        [_stats([x[k] for x in rs]) for k in
                         ("cue_bit_flips", "full_same_as_clean", "full_item_exact", "full_nearest_acc",
                          "full_pos_acc", "ctrl_same_as_clean", "ctrl_item_exact", "ctrl_nearest_acc")])
    if rows:
        out.append("== noisy cues: full model (scaffold) vs control (s~ -> p -> s, no scaffold)")
        out.append(_table(["size", "flip", "bits_flipped", "full_same", "full_exact", "full_nearest", "full_pos",
                           "ctrl_same", "ctrl_exact", "ctrl_nearest"], rows))
        out.append("same: output identical to the clean-cue output; exact: identical to the stored item;")
        out.append("nearest: closest stored item is the right one; pos: decoded position correct.\n")
        rows = []
        for env in envs:
            for j, r in enumerate(env[0].get("noisy_cue", [])):
                rs = [e["noisy_cue"][j] for e in env]
                rows.append([str(env[0]["size"]), f"{r['flip']:.2f}"] +
                            [_stats([x[k] for x in rs]) for k in
                             ("full_n_pos_errors", "full_err_dist_median", "full_err_near_frac", "full_err_in_env",
                              "full_err_modules_mean", "full_err_one_module_frac")])
        out.append("== where wrong decodes (noisy cues, full model) land")
        out.append(_table(["size", "flip", "n_errors", "dist_median", "near_frac", "in_env",
                           "modules_wrong", "one_module"], rows))
        out.append("dist: ring/torus L1 distance to the true position; near: dist <= near_distance; "
                   "in_env: lands on another position of the environment;")
        out.append("modules_wrong: mean number of grid modules whose phase is wrong; one_module: fraction with exactly one.\n")

    if "ns_control" in S[0]:
        rows = []
        for tag in ("full", "control"):
            cs = [s["ns_control"][tag] for s in S]
            rows.append([tag, str(cs[0]["n_sensory"])] +
                        [_stats([c[k] for c in cs]) for k in
                         ("pos2item_bit_error", "pos2item_exact", "item2pos_acc", "cue_to_place_max_abs_err")])
        out.append(f"== control: only Ns changes (environment size {S[0]['ns_control']['size']}, "
                   f"L = {S[0]['ns_control']['n_positions']})")
        out.append(_table(["", "Ns", "p2i_bit_err", "p2i_exact", "i2p_acc", "|p_in - p|max"], rows) + "\n")

    out.append("== criteria (A: exact by construction; B: baseline bands)")
    first = crit_rows[seeds[0]]
    rows = []
    for i, r in enumerate(first):
        marks = []
        for s in seeds:
            p = crit_rows[s][i]["passed"]
            marks.append("n.a." if p is None else ("PASS" if p else "FAIL"))
        rows.append([r["id"], r["desc"], " ".join(marks)])
    out.append(_table(["id", "criterion", "per seed"], rows))
    for s in seeds:
        for r in crit_rows[s]:
            if r["passed"] is False:
                out.append(f"seed {s} {r['id']} FAILED: {r['desc']} ({r['detail']})")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--tag", default=None, help="run directory tag (default: t0_walk_recall_<config stem>)")
    args = ap.parse_args()

    cfg, prm, crit, seeds, raw = load_t0_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"t0_walk_recall_{Path(args.config).stem}")
    write_run_meta(run_dir, config={**raw, "config_path": args.config}, seed=seeds)
    print(f"run directory: {run_dir}")

    per_seed, crit_rows = {}, {}
    for s in seeds:
        t0 = time.time()
        summary, arrays = run_t0(cfg, prm, np.random.default_rng(s))
        per_seed[s] = summary
        crit_rows[s] = evaluate(summary, cfg, crit)
        np.savez_compressed(run_dir / f"outputs_seed{s}.npz", **arrays)
        n_fail = sum(r["passed"] is False for r in crit_rows[s])
        print(f"seed {s}: {time.time() - t0:.1f} s, {n_fail} failed criteria")

    report = format_report(per_seed, crit_rows, cfg)
    print("\n" + report)
    (run_dir / "report.txt").write_text(report + "\n")
    passed = lambda prefix: all(r["passed"] is not False for s in seeds for r in crit_rows[s]
                                if r["id"].startswith(prefix))
    result = {"config": raw, "seeds": seeds, "per_seed": {str(s): per_seed[s] for s in seeds},
              "criteria": {str(s): crit_rows[s] for s in seeds},
              "all_A_pass": passed("A"), "all_B_pass": passed("B")}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=1, default=_jsonable))
    print(f"\nall A criteria pass: {result['all_A_pass']}; all B criteria pass: {result['all_B_pass']}")
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
