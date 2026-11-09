"""v2-M0 checks without training: the phasor MEC (v2.0) and v1.2's one-hot MEC through the same checks
(hpcpfc_lab.model.v2_m0_check).

Run from agent-lab/:
    .venv/bin/python -m scripts.v2_m0_check --config configs/v2/m0.json
    .venv/bin/python -m scripts.v2_m0_check --config configs/v2/m0.json --seeds 0 --checks blank jumps

Prints a report (one column per code; floats mean+-sd over seeds) and the pass / fail of each criterion per code and
seed, and writes $HPC_PFC_RUNS/lab/<stamp>_v2_<config stem>/ with run_meta.json (with the counts of every code),
report.txt, results.json and arrays.npz (ratemaps and the blank-detection nu maps). Figures: scripts/v2_plot_m0.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.v2_m0_check import CHECKS, evaluate, load_v2_m0_config, make_model, run_v2_m0
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table


def _row(label: str, results: dict, get, fmt=None) -> list[str]:
    """One report row: per code, the per-seed values of get(result of one seed)."""
    cells = []
    for per_seed in results.values():
        try:
            vals = [get(r) for r in per_seed.values()]
        except (KeyError, TypeError):
            cells.append("-")
            continue
        cells.append(fmt(vals) if fmt else stats(vals))
    return [label] + cells


def _sci(vals) -> str:
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.2e}" if a.std() == 0 else f"{a.mean():.2e}+-{a.std():.1e}"


def format_report(results: dict, verdicts: dict, codes, prm) -> str:
    names = list(results)
    head = ["quantity"] + names
    first = next(iter(next(iter(results.values())).values()))
    out = [f"codes: {names}", f"seeds: {list(next(iter(results.values())))}  (floats mean+-sd over seeds; "
           "integers per seed)", ""]
    for c in codes:
        m = c.cfg
        desc = (f"one-hot periods {m.periods}, theta {m.theta}, W_hg mask {m.mask} {m.conn_prob}, jump WTA beta "
                f"{m.beta_wta} / {m.wta_scale}" if m.mec == "onehot" else
                f"phasor periods {m.phasor_periods}, {m.phasor_active:.0%} active, W_gh ridge {m.phasor_ridge:g}")
        out.append(f"  {c.name}: {desc}; N_h {m.n_h}, N_s {m.n_s}, RLS delta {m.rls_delta:g}, {m.dtype}")
    out.append("")

    if "path" in first:
        out.append(f"== check 1: path integration ({prm.pi_walkers} walkers x {prm.pi_steps} steps inside the square; "
                   "max |g - encode(true position)|)")
        rows = [_row("random walk, real moves", results, lambda r: r["path"]["real"]["max_err"], _sci),
                _row("random walk, commands", results, lambda r: r["path"]["commanded"]["max_err"], _sci),
                _row("decode accuracy (min over steps)", results, lambda r: r["path"]["real"]["decode_acc"]),
                _row("real == commanded (bitwise)", results, lambda r: r["path"]["real_equals_commanded"])]
        for i, lp in enumerate(first["path"]["loops"]):
            rows.append(_row(f"loop {lp['loop']} ({lp['steps']} steps): return err", results,
                             lambda r, i=i: r["path"]["loops"][i]["return_err"], _sci))
        out += [table(head, rows), ""]

    if "fields" in first:
        out.append(f"== check 2: place fields in a {prm.room_side} x {prm.room_side} room (4-connected; "
                   "fields per cell among cells with a field)")
        rows = []
        for k in ("active_frac", "fields_per_active_cell", "single_frac", "silent_frac"):
            rows.append(_row(k, results, lambda r, k=k: r["fields"]["room"][k]))
        for k in ("active_frac", "fields_per_active_cell", "single_frac", "silent_frac"):
            rows.append(_row(f"whole square: {k}", results, lambda r, k=k: r["fields"]["square"][k]))
        rows.append(_row("active cells per position", results, lambda r: r["fields"]["active_per_position"]))
        rows.append(_row("positions with no active cell", results, lambda r: r["fields"]["silent_positions"]))
        for d in prm.pv_distances:
            rows.append(_row(f"PV cosine, d = {d} along x", results, lambda r, d=d: r["fields"]["pv_x"][d]))
        for d in prm.pv_distances[:3]:
            rows.append(_row(f"PV cosine, d = {d} along y", results, lambda r, d=d: r["fields"]["pv_y"][d]))
        refs = [c.reference for c in codes]
        rows.append(["reference: fields / single / PV d=1"] +
                    [f"{r['fields_per_cell']} / {r['single_frac']} / {r['pv_cos_d1']}" if r else "-" for r in refs])
        out += [table(head, rows), ""]

    if "memory" in first:
        out.append("== check 3: online RLS vs the one-shot ridge solution (max |diff| / max |ridge|), and recall")
        rows = []
        for i, r0 in enumerate(first["memory"]["rls"]):
            rows.append(_row(f"L {r0['L']}, delta {r0['delta']:g}: W_sh, W_hs vs ridge", results,
                             lambda r, i=i: max(r["memory"]["rls"][i]["ridge_sh"], r["memory"]["rls"][i]["ridge_hs"]),
                             _sci))
            rows.append(_row(f"L {r0['L']}, delta {r0['delta']:g}: rank H", results,
                             lambda r, i=i: r["memory"]["rls"][i]["rank_H"]))
        out += [table(head, rows), ""]
        rows = [_row(f"{r0['rule']} L {r0['L']}", results, lambda r, i=i: r["memory"]["recall"][i]["acc"])
                for i, r0 in enumerate(first["memory"]["recall"])]
        out += [f"address -> object (objects with replacement; {prm.capacity_rooms} rooms per L):",
                table(head, rows), ""]
        rows = [_row(f"{r0['rule']} L {r0['L']}", results, lambda r, i=i: r["memory"]["jump"][i]["acc"])
                for i, r0 in enumerate(first["memory"]["jump"])]
        out += ["object -> address, jump (distinct objects; decode = nearest lattice point):", table(head, rows), ""]

    if "blank" in first:
        b0 = first["blank"]
        out.append("== check 4: blank detection, nu = delta h^T P h / |h|^2 (15 x 15 room; patterns of the 11-08 check)")
        for dk in b0["exact"]:
            rows = []
            for pat, cats in b0["exact"][dk].items():
                c0 = next(iter(cats))
                rows.append(_row(f"{pat}: written max", results,
                                 lambda r, dk=dk, pat=pat, c0=c0: r["blank"]["exact"][dk][pat][c0]["written_max"], _sci))
                for cat in cats:
                    rows.append(_row(f"{pat}: blank '{cat}' min", results,
                                     lambda r, dk=dk, pat=pat, cat=cat: r["blank"]["exact"][dk][pat][cat]["blank_min"]))
            refs = [c.reference.get("blank_min") for c in codes]
            rows.append(["reference (delta 1e-4): end / gap / ring / half"] +
                        [f"{r['tape_end']} / {r['gap']} / {r['ring']} / {r['half']}" if r else "-" for r in refs])
            out += [f"-- exact addresses, delta {dk}", table(head, rows), ""]
            rows = []
            for off in b0["offset"][dk]["tape"]:
                for pat, cat in (("tape", "end"), ("gap", "gap"), ("block", "ring"), ("half", "other")):
                    rows.append(_row(f"r {off}: {pat} '{cat}': written max | blank min", results,
                                     lambda r, dk=dk, off=off, pat=pat, cat=cat: r["blank"]["offset"][dk][pat][off][cat],
                                     lambda v: f"{np.mean([x['written_max'] for x in v]):.3f} | "
                                               f"{np.mean([x['blank_min'] for x in v]):.3f} "
                                               f"({sum(x['separable'] for x in v)}/{len(v)} sep)"))
            out += [f"-- reads after a soft move with weight r on a unit move (worst direction), delta {dk}",
                    table(head, rows), ""]
            rows = []
            for q in b0["noise"][dk]["tape"]:
                for pat, cat in (("tape", "end"), ("gap", "gap"), ("block", "ring"), ("half", "other")):
                    rows.append(_row(f"q {q}: {pat} '{cat}': AUC (separable trials)", results,
                                     lambda r, dk=dk, q=q, pat=pat, cat=cat: r["blank"]["noise"][dk][pat][q][cat],
                                     lambda v: f"{np.mean([x['auc'] for x in v]):.2f} "
                                               f"({np.mean([x['separable_frac'] for x in v]):.2f})"))
            out += [f"-- v1.2 velocity noise (q per step), write snake + read snake, delta {dk}", table(head, rows), ""]

    if "jumps" in first:
        out.append("== check 5: jumps through step(), then a commanded walk")
        rows = [_row("scaffold: positions with decode(jump(W_gh h(x))) = x", results,
                     lambda r: r["jumps"]["scaffold"]["frac"]),
                _row("scaffold: median |jump - g| (L2)", results, lambda r: r["jumps"]["scaffold"]["err_median"])]
        for i, r0 in enumerate(first["jumps"]["rooms"]):
            L = r0["L"]
            g = lambda k, i=i: (lambda r: r["jumps"]["rooms"][i][k])
            rows += [_row(f"L {L}: wrong jumps", results, g("n_wrong")),
                     _row(f"L {L}: bound targets not self-consistent", results, g("n_inconsistent_bound")),
                     _row(f"L {L}: median |g_jump - g_target| (L2)", results, g("err_jump_median")),
                     _row(f"L {L}: median position error (cells, right jumps)", results, g("pos_err_median")),
                     _row(f"L {L}: median distance from the code manifold", results, g("off_manifold_median")),
                     _row(f"L {L}: median n at target (right jumps)", results, g("n_target_median"), _sci),
                     _row(f"L {L}: median n, unbound cue", results, g("n_unbound_median"), _sci),
                     _row(f"L {L}: error growth over the walk", results, g("err_growth_max"), _sci),
                     _row(f"L {L}: walk ends right | jump right", results, g("walk_right_given_jump_right"))]
        out += [table(head, rows), ""]
        for name, per_seed in results.items():
            sw = [r["jumps"].get("active_sweep") for r in per_seed.values()]
            if sw[0]:
                cells = [f"{a['active']:.0%}: {np.mean([s[j]['frac'] for s in sw]):.4f}" for j, a in enumerate(sw[0])]
                out.append(f"{name}: self-consistent fraction vs CA3 active fraction: " + ", ".join(cells))
        out.append("")

    if "gradients" in first:
        out.append("== check 6: answer loss after 'jump to X, then +x'; hard forward |grad| per logit "
                   "(x_rec read out; s_hat in brackets)")
        rows = []
        for k in ("cmd0", "cue0", "cmd1", "cue1"):
            rows.append(_row(f"{k}: |grad| hard", results, lambda r, k=k: r["gradients"]["hard"][k]["norm"], _sci))
            rows.append(_row(f"{k}: |grad| hard, s_hat readout", results,
                             lambda r, k=k: r["gradients"]["hard_s_hat_readout_norm"][k], _sci))
            rows.append(_row(f"{k}: relaxed FD rel err", results, lambda r, k=k: r["gradients"]["fd"][k]["rel_err"], _sci))
        rows.append(_row("answer correct", results, lambda r: r["gradients"]["predicted"] == r["gradients"]["answer"]))
        out += [table(head, rows), ""]

    out.append("== pass / fail (per seed)")
    keys = []
    for v in verdicts.values():
        for per_seed in v.values():
            keys += [k for k in per_seed if k not in keys]
    keys.sort(key=lambda k: k.split("_")[0])
    rows = [[k] + ["/".join("-" if k not in vs else ("pass" if vs[k] else "FAIL") for vs in verdicts[n].values())
                   for n in names] for k in keys]
    out.append(table(["criterion"] + names, rows))
    return "\n".join(out)


def split_arrays(res: dict) -> dict:
    """Pop the arrays (ratemaps, nu maps) out of one seed's results."""
    arrays = {}
    if "fields" in res:
        arrays["ratemaps"] = res["fields"].pop("ratemaps")
    if "blank" in res:
        for pat, m in res["blank"].pop("maps").items():
            arrays[f"nu_{pat}"] = m
    return arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--checks", nargs="*", choices=list(CHECKS), help="run only these checks")
    ap.add_argument("--tag", default=None, help="run directory tag (default: v2_<config stem>)")
    args = ap.parse_args()

    codes, prm, seeds, raw = load_v2_m0_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    run_dir = new_run_dir(args.tag or f"v2_{Path(args.config).stem}")
    counts = {c.name: model_counts(make_model(c.cfg, seeds[0])) for c in codes}
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks or list(CHECKS),
                                               "counts": counts})
    results, verdicts, arrays = {}, {}, {}
    for c in codes:
        results[c.name], verdicts[c.name] = {}, {}
        for s in seeds:
            t0 = time.time()
            res = run_v2_m0(c.cfg, prm, s, args.checks)
            verdicts[c.name][s] = evaluate(res, prm, c.cfg, c.reference)
            arrays.update({f"{c.name}|{s}|{k}": v for k, v in split_arrays(res).items()})
            results[c.name][s] = res
            v = verdicts[c.name][s]
            print(f"{c.name}, seed {s}: {time.time() - t0:.1f}s, {sum(v.values())}/{len(v)} criteria pass", flush=True)
    report = format_report(results, verdicts, codes, prm)
    print(report)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "results.json").write_text(json.dumps(
        {"seeds": seeds, "codes": [{"name": c.name, "model": raw_c.get("model", {}), "reference": c.reference}
                                   for c, raw_c in zip(codes, raw["codes"])],
         "results": results, "verdicts": verdicts, "counts": counts}, indent=1, default=jsonable))
    np.savez_compressed(run_dir / "arrays.npz", **arrays)
    print(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
