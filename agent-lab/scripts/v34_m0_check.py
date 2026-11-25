"""v3.4-M0 checks without training: the CA1 fields layer (memory = "fields") beside the v3.3 slot layer, model spec
v3.4 section 10. Two parts, each its own run:

    --part model   A (the v3.3 preset bit for bit against tests/data/v34_slots_step_reference.npz) and B, F, G, H, I,
                   J, K on the model alone (hpcpfc_lab.model.v34_m0_check); config configs/v34/m0.json
    --part tasks   C and D: the scripted controllers of the nine route tasks through step(), and what PFC reads
                   step by step, fields against slots (hpcpfc_lab.tasks.v34_m0_check); config configs/v34/m0_tasks.json

Run from agent-lab/:
    .venv/bin/python -m scripts.v34_m0_check --part model --config configs/v34/m0.json
    .venv/bin/python -m scripts.v34_m0_check --part tasks --config configs/v34/m0_tasks.json
    .venv/bin/python -m scripts.v34_m0_check --part model --config configs/v34/m0.json --seeds 0 --checks jumps turing

Prints what was expected (the config's "expect", written before the run), a report (one column per arm; floats
mean+-sd over seeds) and the pass / fail of each criterion per arm and seed, and writes
$HPC_PFC_RUNS/lab/<stamp>_v34_m0_<part>/ with run_meta.json, log.txt, report.txt, results.json (and arrays.npz, the
jumps' landing offsets). Figures: scripts/v34_plot_m0.py. Check E (the trained checkpoints): scripts/v34_m0_carry.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model import v34_m0_check as mc
from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.v3_m0_check import make_model
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table
from hpcpfc_lab.tasks import v34_m0_check as tc
from hpcpfc_lab.tasks.route import RULES
from hpcpfc_lab.tasks.route_space import SPACE_RULES


def check_a() -> dict:
    """Check A through the test module (the reference episodes and the comparison live in tests/)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
    import test_v34_slots_unchanged as ref

    return ref.compare(ref.run_reference(), np.load(ref.REFERENCE, allow_pickle=False))


def _cell(per_seed: dict, get) -> str:
    try:
        vals = [get(r) for r in per_seed.values()]
    except (KeyError, TypeError, IndexError, StopIteration):
        return "-"
    if vals and all(isinstance(v, str) for v in vals):
        return vals[0] if len(set(vals)) == 1 else "; ".join(vals)
    return stats(vals)


def _section(out: list, title: str, results: dict, rows: list) -> None:
    """results: arm -> seed -> result of one check; rows: (label, getter)."""
    body = [[label] + [_cell(per_seed, get) for per_seed in results.values()] for label, get in rows]
    body = [r for r in body if any(c != "-" for c in r[1:])]
    if body:
        out += [title, table(["quantity"] + list(results), body), ""]


def _row(rows: list[dict], **match):
    return next(r for r in rows if all(r[k] == v for k, v in match.items()))


def model_report(results: dict, a_res: dict | None, v3, prm) -> str:
    """results: arm -> seed -> {check: result}."""
    out = []
    if a_res is not None:
        out += ["A  the v3.3 preset against the reference written before the v3.4 code",
                f"   arrays bit-identical: {a_res['n_equal']} of {a_res['n']} (largest difference "
                f"{a_res['max_abs_diff']:.1e}; same platform and torch as the reference: {a_res['exact_env']}; "
                f"reference: {a_res['reference_meta']})", ""]
    pick = lambda name: {arm: {s: r[name] for s, r in per.items() if name in r} for arm, per in results.items()}
    w = pick("writes")
    _section(out, f"B  writes: {prm.write_len} landmarks through step(), then {prm.write_random} random rewrites", w, [
        ("first write: landmarks read back", lambda r: r["first_write_right"]),
        ("first write: 1 - cosine with the item (largest)", lambda r: 1 - r["first_write_cos_min"]),
        ("same content again: memory untouched (of 20)", lambda r: r["same_content_untouched"]),
        ("one rewrite: cosine with the new item", lambda r: r["rewrite_cos_new"]),
        ("one rewrite: cosine with the old item", lambda r: r["rewrite_cos_old"]),
        ("one rewrite: other places' synapses bit-identical", lambda r: r["rewrite_other_synapses_same"]),
        ("one rewrite: largest change of another place's readout", lambda r: r["rewrite_other_readouts_max_change"]),
        ("random rewrites: read back right (of 400)", lambda r: r["random_read_back"]),
        *[(f"all landmarks right after {m} rewrites", lambda r, m=m: r["random_all_right_after"][str(m)])
          for m in prm.write_marks],
        ("random rewrites that changed another place's synapses", lambda r: r["random_other_synapses_changed"]),
        ("largest change of another place's readout", lambda r: r["random_other_readouts_max_change"]),
        ("rewrites with the same content / memory untouched", lambda r: f"{r['random_same_content']} / "
                                                                         f"{r['random_same_content_untouched']}"),
    ])
    j = pick("jumps")
    rows = []
    for M in prm.jump_counts:
        g = lambda key: (lambda r, M=M: _row(r["rows"], M=M)[key])
        rows += [(f"{M} stored: landing distance, largest (cells)", g("dist_max")),
                 (f"{M} stored: mean offset x", lambda r, M=M: _row(r["rows"], M=M)["offset_mean"][0]),
                 (f"{M} stored: mean offset y", lambda r, M=M: _row(r["rows"], M=M)["offset_mean"][1]),
                 (f"{M} stored: sd of the offset over sites", g("offset_sd_max")),
                 (f"{M} stored: key cosine at the landing point, smallest", g("key_cos_min")),
                 (f"{M} stored: recalled pattern vs the landmark's, cosine", g("pattern_cos_min")),
                 (f"{M} stored: wrong item read", g("item_wrong")),
                 (f"{M} stored: mismatch n at the target, largest", g("n_target_max")),
                 (f"{M} stored: error of {prm.jump_walk} moves after the jump", g("walk_err_max")),
                 (f"{M} stored: unbound cues that moved the pointer", lambda r, M=M: f"{_row(r['rows'], M=M)['unbound_moved']}"
                                                                                       f" of {_row(r['rows'], M=M)['n_unbound']}"),
                 (f"{M} stored: unbound cue, largest |dg|", g("unbound_dg_max"))]
    _section(out, "F  jumps: every stored item as a cue; cues never stored", j, rows)
    _section(out, f"G  headings: {prm.heading_routes} routes of {prm.heading_len} landmarks", pick("headings"), [
        ("read on the landmark: largest error", lambda r: r["read_exact_max_err"]),
        ("read after a jump: largest error", lambda r: r["read_after_jump_max_err"]),
        ("items read right", lambda r: r["items_right"]),
        ("heading synapses bit-identical after rewrites and passes", lambda r: r["heading_synapses_unchanged"]),
        ("headings read again: largest change", lambda r: r["read_again_max_change"]),
        ("contents were overwritten", lambda r: r["contents_were_overwritten"]),
    ])
    n = pick("noise")
    conds = [c["condition"] for c in next(iter(next(iter(n.values())).values()))["rows"]] if any(n.values()) else []
    rows = []
    for c in conds:
        rows += [(f"{c}: hit", lambda r, c=c: _row(r["rows"], condition=c)["hit"]),
                 (f"{c}: blank", lambda r, c=c: _row(r["rows"], condition=c)["blank"])]
    _section(out, f"H  noise at write and at read, {prm.noise_trials} memories per condition", n, rows)
    rows = []
    for gap in prm.dense_gaps:
        g = lambda key: (lambda r, gap=gap: _row(r["rows"], gap=gap)[key])
        rows += [(f"{gap} cells apart: cosine of the read with the own item", g("read_cos_mean")),
                 (f"{gap} cells apart: right item read", g("read_item_right")),
                 (f"{gap} cells apart: jump lands within 0.5 cell", g("jump_within_half_cell")),
                 (f"{gap} cells apart: jump's distance, median", g("jump_dist_median"))]
    _section(out, f"I  denser landmarks ({prm.dense_side} x {prm.dense_side}; report only)", pick("density"), rows)
    gr = pick("gradients")
    rows = [("autograd vs finite differences, commands (relative)", lambda r: r["step"]["fd"]["cmd"]["rel_err"]),
            ("autograd vs finite differences, cues (relative)", lambda r: r["step"]["fd"]["cue"]["rel_err"]),
            ("hard forward: smallest gradient norm on a step's commands", lambda r: min(r["step"]["hard_cmd_norm"])),
            ("hard forward: answer right", lambda r: r["step"]["predicted"] == r["step"]["answer"])]
    for o in range(v3.site_gap):
        g = lambda key: (lambda r, o=o: _row(r["slope"]["rows"], offset=o)[key])
        rows += [(f"{o} cells past a landmark: predicted vs real change, cosine (smallest)", g("cos_min")),
                 (f"{o} cells past a landmark: predicted / real size, min", g("ratio_min")),
                 (f"{o} cells past a landmark: predicted / real size, max", g("ratio_max"))]
    _section(out, "J  gradients", gr, rows)
    t = pick("turing")
    rows = [("counter: increments right (of 255)", lambda r: r["counter"]["right"]),
            ("counter: halted by overflow", lambda r: r["counter"]["halted_by_overflow"]),
            ("counter: pointer lost", lambda r: r["counter"]["pointer_lost"])]
    for L in v3.tm_lengths:
        rows.append((f"palindromes L = {L}: accuracy", lambda r, L=L: _row(r["palindromes"], L=L)["acc"]))
    _section(out, "K  two Turing machines, PFC's write given by the scripted controller", t, rows)
    return "\n".join(out)


def tasks_report(results: dict, prm) -> str:
    """results: seed -> {"controller": rows, "readouts": {arm: rows}, "space": rows}."""
    out = []
    seeds = list(results)
    ctl = [a for a in prm.controller_arms if any(r["arm"] == a for res in results.values()
                                                 for r in res.get("controller", []))]
    if ctl:
        body = []
        for rule in RULES:
            cells = [rule]
            for a in ctl:
                per = []
                for s in seeds:
                    rows = [r for r in results[s]["controller"] if r["arm"] == a and r["rule"] == rule]
                    per.append(f"{sum(r['n'] - r['n_wrong'] for r in rows)}/{sum(r['n'] for r in rows)}")
                cells.append("  ".join(per))
            body.append(cells)
        tot = ["all six"]
        for a in ctl:
            tot.append("  ".join(
                f"{sum(r['n'] - r['n_wrong'] for r in results[s]['controller'] if r['arm'] == a)}/"
                f"{sum(r['n'] for r in results[s]['controller'] if r['arm'] == a)}" for s in seeds))
        out += [f"D  scripted controller, six route tasks: episodes right / run, per seed {seeds}",
                table(["rule"] + ctl, body + [tot]), ""]
        body = []
        for a in ctl:
            rows = [r for s in seeds for r in results[s]["controller"] if r["arm"] == a]
            body.append([a, str(sum(r["n_off"] for r in rows)), str(sum(r["n_lost"] for r in rows)),
                         str(sum(r["n_stuck"] for r in rows)), str(sum(r["unfinished"] for r in rows)),
                         str(sum(r["steps_max"] > r["oracle_steps"] for r in rows)),
                         f"{max(r['heading_err'] for r in rows):.2e}",
                         str(sum(not (r["headings_ok"] and r["items_ok"] and r["end_has_no_departure"]) for r in rows))])
        out += [table(["arm", "off track", "lost walks", "stuck", "unfinished", "conditions over the step budget",
                       "largest heading error after study", "conditions with a wrong study"], body), ""]
    space = [a for a in prm.space_arms if any(r["arm"] == a for res in results.values() for r in res.get("space", []))]
    if space:
        body = []
        for rule in SPACE_RULES:
            for a in space:
                rows = [r for s in seeds for r in results[s]["space"] if r["arm"] == a and r["rule"] == rule]
                per = "  ".join(f"{sum(r['correct'] for r in results[s]['space'] if r['arm'] == a and r['rule'] == rule)}/"
                                f"{sum(r['n'] for r in results[s]['space'] if r['arm'] == a and r['rule'] == rule)}"
                                for s in seeds)
                body.append([rule, a, per, f"{sum(r['cells_right'] for r in rows)}/{sum(r['n'] for r in rows)}",
                             f"{max(r['h_dev'] for r in rows):.1e}",
                             f"{min(r['steps_min'] for r in rows)}..{max(r['steps_max'] for r in rows)}"])
        out += [f"D  scripted controller, B1, B3, B4: episodes right / run, per seed {seeds}",
                table(["rule", "arm", "right / run", "pointer on me, X, Y", "largest |h - lattice point's h|",
                       "steps"], body), ""]
    cmp_arms = [a for a in prm.readout_arms if any(a in res.get("readouts", {}) for res in results.values())]
    for a in cmp_arms:
        per_seed = {s: results[s]["readouts"][a] for s in seeds if a in results[s].get("readouts", {})}
        labels = [r["distance"] for r in next(iter(per_seed.values()))]
        cols = [("states", "n_states"), ("blank slots", "blank_slots"), ("blank fields", "blank_fields"),
                ("own item: slots", "own_slots"), ("fields", "own_fields"), ("|d blank| mean", "d_blank_mean"),
                ("max", "d_blank_max"), ("'blank < 0.5' differs", "flip_frac"), ("cos of x_rec", "x_rec_cos_mean"),
                ("item differs", "item_diff_frac"), ("|d n| mean", "d_n_mean"), ("max", "d_n_max"),
                ("|d heading| mean", "d_heading_mean"), ("max", "d_heading_max"), ("|d r| / |r| mean", "d_r_rel_mean"),
                ("max", "d_r_rel_max")]
        body = []
        for i, lab in enumerate(labels):
            row = [lab]
            for _, key in cols:
                vals = [rows[i][key] for rows in per_seed.values()]
                if key == "n_states":
                    row.append(str(int(sum(vals))))
                elif key.endswith("_max"):
                    row.append("-" if any(v is None for v in vals) else f"{max(vals):.3g}")
                else:
                    row.append("-" if any(v is None for v in vals) else f"{float(np.mean(vals)):.3g}")
            body.append(row)
        out += [f"C  what PFC reads, '{a}' against '{prm.control}' on the same commands, by the pointer's distance "
                f"(cells) from the nearest landmark of the route; states after the study, and the study apart "
                f"(means over seeds {list(per_seed)}, maxima over all)",
                table(["distance"] + [c for c, _ in cols], body), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["model", "tasks"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None, help="a subset of the config's arms, by name")
    ap.add_argument("--checks", nargs="*", default=None, help="model: a subset of A " + " ".join(mc.CHECKS)
                    + "; tasks: a subset of routes space")
    ap.add_argument("--n-per-condition", type=int, default=None, help="tasks: override (smoke runs)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.part == "model":
        arms, v3, prm, seeds, raw = mc.load_v34_m0_config(args.config)
    else:
        arms, rp, sp, cp, prm, seeds, raw = tc.load_v34_tasks_config(args.config)
        if args.n_per_condition is not None:
            prm = dataclasses.replace(prm, n_per_condition=args.n_per_condition)
    seeds = seeds if args.seeds is None else args.seeds
    if args.arms is not None:
        unknown = [a for a in args.arms if a not in [x.name for x in arms]]
        if unknown:
            ap.error(f"--arms: {unknown} not in the config ({[x.name for x in arms]})")
        arms = [a for a in arms if a.name in args.arms]

    run_dir = new_run_dir(args.tag or f"v34_m0_{args.part}")
    counts = {a.name: model_counts(make_model(a.cfg, seeds[0])) for a in arms}
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "part": args.part, "threads": args.threads,
                                               "arms": {a.name: dataclasses.asdict(a.cfg) for a in arms},
                                               "counts": counts, "checks": args.checks, "params": dataclasses.asdict(prm)})
    log_file = (run_dir / "log.txt").open("a")

    def log(msg=""):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    log("expected before the run:")
    for line in raw.get("expect", []):
        log(f"  - {line}")
    for a in arms:
        log(f"arm {a.name!r}: memory {a.cfg.memory}, CA1 cells {a.cfg.ca1_cells}, jump_decode "
            f"{a.cfg.jump_decode if a.fields else '-'}, readout {a.cfg.field_readout if a.fields else '-'}; "
            f"neurons {counts[a.name]['neurons']['total']} (+ PFC), fast synapses "
            f"{counts[a.name]['plastic_synapses']['total']}; {a.note}")

    t0 = time.time()
    verdicts = {}
    if args.part == "model":
        a_res = None
        if args.checks is None or "A" in args.checks:
            a_res = check_a()
            log(f"A: {a_res['n_equal']} of {a_res['n']} arrays bit-identical to the v3.3 reference")
        want = None if args.checks is None else [c for c in args.checks if c != "A"]
        results = {a.name: {} for a in arms}
        arrays = {}
        for a in arms:
            for s in seeds:
                t1 = time.time()
                res = mc.run_checks(a, v3, prm, s, want)
                if "jumps" in res:
                    arrays[f"jump_offsets/{a.name}/s{s}"] = res["jumps"].pop("offsets")
                results[a.name][s] = res
                verdicts[(a.name, s)] = mc.evaluate(res, v3, prm, a)
                log(f"  {a.name} seed {s}: {time.time() - t1:.0f} s")
        report = model_report(results, a_res, v3, prm)
        if a_res is not None:
            verdicts[("v3.3 preset", "all")] = {"A bit-identical to the reference": a_res["n_equal"] == a_res["n"]
                                                if a_res["exact_env"] else a_res["max_abs_diff"] <= 1e-12}
        payload = {"A": a_res, "results": {a: {str(s): r for s, r in per.items()} for a, per in results.items()}}
        if arrays:
            np.savez_compressed(run_dir / "arrays.npz", **arrays)
    else:
        parts = ("routes", "space") if args.checks is None else tuple(args.checks)
        results = {}
        for s in seeds:
            t1 = time.time()
            log(f"  seed {s}:")
            results[s] = tc.run_tasks(arms, rp, sp, cp, prm, s, parts, log)
            for a in arms:
                v = tc.evaluate(results[s], a.name, prm)
                if v:
                    verdicts[(a.name, s)] = v
            log(f"  seed {s}: {time.time() - t1:.0f} s")
        report = tasks_report(results, prm)
        payload = {"results": {str(s): r for s, r in results.items()}}

    judged = {a.name: a.judged for a in arms}
    lines = ["criteria (spec section 10's suggested pass lines), per arm and seed:"]
    names = []
    for v in verdicts.values():
        names += [n for n in v if n not in names]
    for n in names:
        cells = [f"{arm} s{seed}: {'pass' if v[n] else 'FAIL'}" for (arm, seed), v in verdicts.items() if n in v]
        lines.append(f"  {n}")
        lines.append("      " + "; ".join(cells))
    failed = [(arm, seed, n) for (arm, seed), v in verdicts.items() for n, ok in v.items()
              if not ok and judged.get(arm, True)]
    lines.append(f"judged arms: {[a for a, j in judged.items() if j]}; failed criteria on judged arms: {len(failed)}")
    text = report + "\n" + "\n".join(lines) + "\n"
    log("")
    log(text)
    (run_dir / "report.txt").write_text("expected before the run:\n" + "\n".join(
        f"  - {line}" for line in raw.get("expect", [])) + "\n\n" + text)
    payload["verdicts"] = [{"arm": arm, "seed": seed, "criterion": n, "pass": bool(ok)}
                           for (arm, seed), v in verdicts.items() for n, ok in v.items()]
    (run_dir / "results.json").write_text(json.dumps(payload, default=jsonable))
    log(f"done in {time.time() - t0:.0f} s; run directory: {run_dir}")
    log_file.close()


if __name__ == "__main__":
    main()
