"""M0 checks without training for the v1.1 HPC in torch (hpcpfc_lab.model.m0_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m0_check --config configs/v11/m0_torus2d.json
    .venv/bin/python -m scripts.v11_m0_check --config configs/v11/m0_torus2d.json --seeds 0 --checks rls jumps

Prints a report and the pass / fail of each check per seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_v11_<config stem>/ with run_meta.json (including the neuron, plastic-synapse
and parameter counts), report.txt and results.json. Figures: scripts/v11_plot_m0.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.m0_check import CHECKS, evaluate, load_m0_config, run_m0
from hpcpfc_lab.model.mec import COMMAND_NAMES
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table


def _cells(per_seed: list[dict], get) -> str:
    return stats([get(r) for r in per_seed])


def format_report(results: dict, verdicts: dict, cfg, prm) -> str:
    seeds = list(results)
    R = [results[s] for s in seeds]
    out = [f"seeds: {seeds}  (integers per seed; floats mean+-sd over seeds)",
           f"model: periods {cfg.periods}, N_h {cfg.n_h}, N_s {cfg.n_s}, V {cfg.n_items}+3, write {cfg.write_rule} "
           f"(delta {cfg.rls_delta:g}), beta_wta {cfg.beta_wta:g} on u / {cfg.wta_scale}, beta_clean {cfg.beta_clean:g}, "
           f"{cfg.dtype}; commands {COMMAND_NAMES}", ""]

    if "numpy_match" in R[0]:
        r0 = R[0]["numpy_match"]
        out.append(f"== check 1: torch vs numpy hpc/ (lab settings: N_s {r0['n_sensory']}, +-1 items, "
                   f"{prm.lab_env_size} x {prm.lab_env_size} room, L = {r0['n_bound']}); max |torch - numpy|")
        for part in ("a_numpy_binding", "b_rls"):
            keys = list(r0[part])
            out.append(f"-- {part}")
            out.append(table(["quantity", "value"], [[k, _cells(R, lambda r: r["numpy_match"][part][k])] for k in keys]))
        out.append(f"numpy's own jumps that land on the bound position: {_cells(R, lambda r: r['numpy_match']['numpy_jump_correct'])}")
        out.append("")

    if "rls" in R[0]:
        out.append("== check 2: online RLS vs one-shot solutions (max |diff| / max |reference|)")
        rows = []
        for i, r0 in enumerate(R[0]["rls"]["rows"]):
            get = lambda k: (lambda r: r["rls"]["rows"][i][k])
            rows.append([str(r0["L"]), "y" if r0["distinct"] else "n", f"{r0['delta']:g}",
                         _cells(R, get("rank_S")), _cells(R, get("ridge_sh")), _cells(R, get("ridge_hs")),
                         _cells(R, get("pinv_sh")), _cells(R, get("pinv_hs")), _cells(R, get("recall_sh"))])
        out.append(table(["L", "distinct", "delta", "rank S", "W_sh vs ridge", "W_hs vs ridge",
                          "W_sh vs pinv", "W_hs vs pinv", "max|W_sh h - E[o]|"], rows))
        out.append("")

    if "capacity" in R[0]:
        out.append(f"== check 3: recall vs number of bindings L ({prm.capacity_rooms} rooms per L and seed)")
        rows = []
        for i, r0 in enumerate(R[0]["capacity"]["recall"]):
            rows.append([r0["rule"], str(r0["L"]), _cells(R, lambda r: r["capacity"]["recall"][i]["acc"]),
                         _cells(R, lambda r: r["capacity"]["recall"][i]["n_bound_median"])])
        out.append("address -> object (objects drawn with replacement from V):")
        out.append(table(["rule", "L", "accuracy", "median n at bound"], rows))
        rows = [[r0["rule"], str(r0["L"]), _cells(R, lambda r: r["capacity"]["jump"][i]["acc"])]
                for i, r0 in enumerate(R[0]["capacity"]["jump"])]
        out.append("object -> address, jump (distinct objects):")
        out.append(table(["rule", "L", "accuracy"], rows))
        out.append("")

    if "jumps" in R[0]:
        out.append(f"== check 4: jumps through step(); non-fixed scaffold points on the torus: "
                   f"{_cells(R, lambda r: r['jumps']['n_nonfixed_torus'])}")
        # the number of rooms differs by seed (one extra room per non-fixed point), so one row per room
        rows = [[str(s), r["room"], str(r["L"]), str(r["n_wrong"]), str(r["n_nonfixed_bound"]),
                 "y" if r["wrong_is_nonfixed"] else "n", f"{r['n_target_max']:.3g}", f"{r['n_unbound_median']:.3g}"]
                for s in seeds for r in results[s]["jumps"]["rows"]]
        out.append(table(["seed", "room", "L", "wrong jumps", "non-fixed bound", "wrong = non-fixed",
                          "max n at target", "median n, unbound cue"], rows))
        out.append("")

    if "gradients" in R[0]:
        out.append("== check 5: answer loss after 'jump to X, then +x' (x_rec read out); logits t = 0, 1")
        names = list(R[0]["gradients"]["fd"])
        rows = [[k, _cells(R, lambda r: r["gradients"]["fd"][k]["rel_err"]),
                 _cells(R, lambda r: r["gradients"]["fd"][k]["max_abs_grad"]),
                 _cells(R, lambda r: r["gradients"]["hard"][k]["norm"]),
                 _cells(R, lambda r: r["gradients"]["hard_s_hat_readout_norm"][k])] for k in names]
        out.append(table(["logits", "relaxed: FD rel err", "relaxed: max |grad|", "hard: |grad| (x_rec)",
                          "hard: |grad| (s_hat)"], rows))
        out.append(f"hard |grad| of cue0 with raw jump input (wta_scale none): "
                   f"{_cells(R, lambda r: r['gradients']['raw_wta_cue0_norm'])}")
        out.append(f"parameters: {R[0]['gradients']['parameters']}; buffers: {R[0]['gradients']['buffer_names']}; "
                   f"buffers with a gradient: {R[0]['gradients']['buffers_with_grad']}")
        out.append("")

    out.append("== pass / fail")
    keys = list(verdicts[seeds[0]])
    out.append(table(["criterion"] + [f"seed {s}" for s in seeds],
                     [[k] + ["pass" if verdicts[s][k] else "FAIL" for s in seeds] for k in keys]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--checks", nargs="*", choices=list(CHECKS), help="run only these checks")
    ap.add_argument("--tag", default=None, help="run directory tag (default: v11_<config stem>)")
    args = ap.parse_args()

    cfg, prm, seeds, raw = load_m0_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"v11_{Path(args.config).stem}")
    counts = model_counts(build_model(cfg, seeds[0]))
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks or list(CHECKS),
                                               "counts": counts})
    results, verdicts = {}, {}
    for s in seeds:
        t0 = time.time()
        results[s] = run_m0(cfg, prm, s, args.checks)
        verdicts[s] = evaluate(results[s], prm)
        print(f"seed {s}: {time.time() - t0:.1f}s, {sum(verdicts[s].values())}/{len(verdicts[s])} criteria pass")
    report = format_report(results, verdicts, cfg, prm)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps({"seeds": seeds, "results": results, "verdicts": verdicts,
                                                      "counts": counts}, indent=1, default=jsonable))
    print(f"\nrun directory: {run_dir}")
    if not all(all(v.values()) for v in verdicts.values()):
        raise SystemExit("some M0 criteria failed")


if __name__ == "__main__":
    main()
