"""v3-M0 checks without training: the CA1 slot layer, the place-cell CA3, the v3.3 defaults and the headings on
landmark cells, with the v3.2 / v3.1 switch values and v2.0 (linear memory) as controls
(hpcpfc_lab.model.v3_m0_check and v3_m0_step_check; model spec v3.3 section 10).

Run from agent-lab/:
    .venv/bin/python -m scripts.v3_m0_check --config configs/v3/m0.json
    .venv/bin/python -m scripts.v3_m0_check --config configs/v3/m0.json --seeds 0 --codes v3.3 --checks sparse routes

Prints a report (one column per code; floats mean+-sd over seeds) and the pass / fail of each criterion per code and
seed, and writes $HPC_PFC_RUNS/lab/<stamp>_v3_<config stem>/ with run_meta.json (full config of every code and its
counts), report.txt, results.json and arrays.npz (ratemaps, a_0 maps, ...). Figures: scripts/v3_plot_m0.py. Exit 1
(check 15) is a separate entry, scripts/v3_m0_exit1.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from hpcpfc_lab.model.counts import model_counts
from hpcpfc_lab.model.v3_m0_check import STATIC_CHECKS, evaluate_static, load_v3_m0_config, make_model, run_static
from hpcpfc_lab.model.v3_m0_step_check import STEP_CHECKS, evaluate_step, run_step_checks
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable, stats, table

ALL_CHECKS = STATIC_CHECKS + STEP_CHECKS


def _cell(per_seed: dict, get, fmt=None) -> str:
    try:
        vals = [get(r) for r in per_seed.values()]
    except (KeyError, TypeError, IndexError):
        return "-"
    return fmt(vals) if fmt else stats(vals)


def _sci(vals) -> str:
    a = np.asarray(vals, dtype=float)
    return f"{a.mean():.2e}" if a.std() == 0 else f"{a.mean():.2e}+-{a.std():.1e}"


def _minmax(vals) -> str:
    a = np.asarray(vals, dtype=float)
    return f"{a.min():.3g}" if a.min() == a.max() else f"{a.min():.3g}..{a.max():.3g}"


def _section(out: list, title: str, head: list, results: dict, rows: list):
    """rows: (label, getter[, fmt]); rows with no value for any code are dropped."""
    body = []
    for label, get, *fmt in rows:
        cells = [_cell(per_seed, get, fmt[0] if fmt else None) for per_seed in results.values()]
        if any(c != "-" for c in cells):
            body.append([label] + cells)
    if body:
        out += [title, table(head, body), ""]


def format_report(results: dict, verdicts: dict, codes, prm) -> str:
    names = list(results)
    head = ["quantity"] + names
    seeds = list(next(iter(results.values())))
    out = [f"codes: {names}", f"seeds: {seeds}  (floats mean+-sd over seeds; integers per seed; a..b = min..max "
           "over seeds)", ""]
    for c in codes:
        m = c.cfg
        if m.memory == "slots":
            ca3 = (f"lattice CA3 (spacing {m.ca3_spacing:g}, offset {m.ca3_offset:g}, margin {m.ca3_margin:g}, theta "
                   f"{m.ca3_theta:g}), N_h {m.ca3_cells}" if m.ca3_code == "lattice" else
                   f"random CA3 ({m.phasor_active:.0%} active), N_h {m.n_h}")
            desc = (f"periods {m.phasor_periods}; {ca3}; slots N_a {m.n_a}, beta_h {m.slot_beta_h:g}, tau_h "
                    f"{m.slot_tau_h:g}, beta_x {m.slot_beta_x:g}, tau_x {m.slot_tau_x:g}, heading {m.heading}")
        else:
            desc = (f"periods {m.phasor_periods}; random CA3 ({m.phasor_active:.0%} active), N_h {m.n_h}; linear "
                    f"memory (RLS delta {m.rls_delta:g})")
        out.append(f"  {c.name}: {desc}; layouts {list(c.layouts)}; {'judged' if c.judged else 'control'}")
    out.append("")

    def sec(title, rows):
        _section(out, title, head, results, rows)

    sec("== 1'' keys: cosine of h / |h| between two lattice points (all 3600 points)",
        [(f"d = {d} along x: mean", lambda r, d=d: r["keys"]["along"]["x"][d]["mean"]) for d in prm.key_distances]
        + [(f"d = {d} along x: max", lambda r, d=d: r["keys"]["along"]["x"][d]["max"]) for d in prm.key_distances]
        + [(f"largest cosine, at least {d} apart", lambda r, d=d: r["keys"]["max_at_least"][d])
           for d in prm.key_distances])
    sec("== 12 place fields and coverage (all lattice points)",
        [("CA3 cells", lambda r: r["fields"]["n_cells"]),
         (f"fields per cell (above {prm.field_rel:g} of the peak)", lambda r: r["fields"]["fields_per_cell"]),
         ("most fields in one cell", lambda r: r["fields"]["fields_max"]),
         ("field radius (cells; fields not cut by the border)", lambda r: r["fields"]["radius_mean"]),
         (f"active cells per position (above {prm.active_rel:g} of the strongest): mean",
          lambda r: r["fields"]["active_mean"]),
         ("active cells per position: min", lambda r: r["fields"]["active_min"]),
         ("active cells per position: max", lambda r: r["fields"]["active_max"]),
         ("non-zero cells per position: max", lambda r: r["fields"]["nonzero_max"]),
         ("positions with no active cell", lambda r: r["fields"]["silent_positions"]),
         ("total activity, smallest / largest position", lambda r: r["fields"]["total_min_over_max"])])
    sec("== 13 gradient through CA3: d(h / |h|) / d(position), per cell of distance",
        [("smallest singular value: min over positions", lambda r: r["jacobian"]["sv_min"]),
         ("smallest singular value: median", lambda r: r["jacobian"]["sv_median"]),
         ("min(|d key / dx|, |d key / dy|): min", lambda r: r["jacobian"]["sensitivity_min"]),
         ("autograd vs finite differences: max |diff|", lambda r: r["jacobian"]["fd_max_abs_err"], _sci)])

    def sparse_rows():
        rows = []
        for i, M in enumerate(prm.sparse_counts):
            g = lambda k, i=i: (lambda r: r["sparse"]["rows"][i][k])
            rows += [(f"M = {M}: own weight on a stored site (min)", g("hit_min")),
                     (f"M = {M}: a_0 on an empty site (min)", g("blank_min")),
                     (f"M = {M}: v2.0 nu, written max", lambda r, i=i: r["sparse"]["rows"][i]["nu"]["written_max"], _sci),
                     (f"M = {M}: v2.0 nu, blank min", lambda r, i=i: r["sparse"]["rows"][i]["nu"]["blank_min"])]
            for off in prm.read_offsets:
                rows += [(f"M = {M}, read {off:g} off: own weight (min)",
                          lambda r, i=i, off=off: r["sparse"]["rows"][i]["offset"][f"{off:g}"]["hit_min"]),
                         (f"M = {M}, read {off:g} off: a_0 on empty (min)",
                          lambda r, i=i, off=off: r["sparse"]["rows"][i]["offset"][f"{off:g}"]["blank_min"])]
        return rows

    sec(f"== 1'' sites every {prm.site_gap} cells: M items stored, {prm.sparse_empty} sites held empty (check 3: read "
        "off the lattice)", sparse_rows())
    prof = []
    for k in range(prm.site_gap + 1):
        prof += [(f"{k} cells from the landmark behind: its weight", lambda r, k=k: r["sparse"]["profile"]["behind"][k]),
                 (f"{k} cells from the landmark behind: a_0", lambda r, k=k: r["sparse"]["profile"]["a0"][k])]
    for d in ("+x", "-x", "+y", "-y"):
        prof.append((f"readable (a_0 < 0.5) up to this many cells, direction {d}",
                     lambda r, d=d: r["sparse"]["profile"]["by_direction"][d]["readable_radius"]))
        for k in range(prm.site_gap // 2 + 1):
            prof.append((f"{k} cells away, direction {d}: weight (min over landmarks)",
                         lambda r, d=d, k=k: r["sparse"]["profile"]["by_direction"][d]["rows"][k]["weight_min"]))
    sec("== 1'' between two neighbouring landmarks (the largest M with empty sites)", prof)

    def dense_rows():
        rows = []
        first = next((r for per_seed in results.values() for r in per_seed.values() if "dense" in r), None)
        if first is None:
            return rows
        for pat, row in first["dense"]["patterns"].items():
            g = lambda k, pat=pat: (lambda r: r["dense"]["patterns"][pat][k])
            rows += [(f"{pat}: written cells / CA1 cells used", lambda r, pat=pat:
                      f"{r['dense']['patterns'][pat]['n_written']} / {r['dense']['patterns'][pat].get('n_cells', '-')}",
                      lambda v: v[0] if len(set(v)) == 1 else " ".join(v)),
                     (f"{pat}: own weight on a written cell (min)", g("hit_min"))]
            cats = row.get("blank", row.get("nu", {}))
            for cat in cats:
                rows += [(f"{pat}: a_0 on blank '{cat}' (min)",
                          lambda r, pat=pat, cat=cat: r["dense"]["patterns"][pat]["blank"][cat]["min"]),
                         (f"{pat}: v2.0 nu separates '{cat}' (blank min)",
                          lambda r, pat=pat, cat=cat: r["dense"]["patterns"][pat]["nu"][cat]["blank_min"])]
            for off in prm.read_offsets[:2]:
                rows.append((f"{pat}, read {off:g} off: own weight (min)",
                             lambda r, pat=pat, off=off: r["dense"]["patterns"][pat]["offset"][f"{off:g}"]["hit_min"]))
        return rows

    sec(f"== 1''' dense: every cell of a {prm.room_side} x {prm.room_side} room a landmark (v2-M0 write patterns)",
        dense_rows())
    for layout, Ls in (("sites", prm.recall_sparse), ("dense", prm.recall_dense)):
        rows = []
        for i, L in enumerate(Ls):
            g = lambda k, i=i, layout=layout: (lambda r: r[f"recall/{layout}"]["rows"][i][k])
            rows += [(f"L = {L}: nearest(x_rec) right", g("acc")), (f"L = {L}: |x_rec| (min)", g("norm_min"))]
        sec(f"== 2 write and read, {layout}", rows)
        rows = []
        for case in ("match", "other", "blank", "neighbour"):
            rows += [(f"{case}: a^b_0 min..max", lambda r, c=case, layout=layout:
                      (r[f"conj/{layout}"][c]["conj_min"], r[f"conj/{layout}"][c]["conj_max"]),
                      lambda v: f"{min(x[0] for x in v):.3g}..{max(x[1] for x in v):.3g}"),
                     (f"{case}: soft n min..max", lambda r, c=case, layout=layout:
                      (r[f"conj/{layout}"][c]["soft_min"], r[f"conj/{layout}"][c]["soft_max"]),
                      lambda v: f"{min(x[0] for x in v):.3g}..{max(x[1] for x in v):.3g}")]
        sec(f"== 9 query with both pathways on, {layout} (match: stored here; other: another content here; blank: "
            "empty place; neighbour: empty place next to one storing this content)", rows)
        sec(f"== 16 far ghosts, {layout}: a block stored, read everywhere far from it",
            [("stored / positions read", lambda r, layout=layout:
              f"{r[f'ghosts/{layout}']['n_stored']} / {r[f'ghosts/{layout}']['n_far']}",
              lambda v: v[0] if len(set(v)) == 1 else " ".join(v)),
             ("a_0 (min)", lambda r, layout=layout: r[f"ghosts/{layout}"]["blank_min"])])
    rows = []
    for i, name in enumerate(["none"] + [f"jitter {j:g} cells" for j in prm.noise_jitter]
                             + [f"phase {p:g} rad" for p in prm.noise_phase]):
        rows += [(f"{name}: hit (own cell > 0.5)", lambda r, i=i: r["noise"]["rows"][i]["hit"]),
                 (f"{name}: blank (a_0 > 0.5)", lambda r, i=i: r["noise"]["rows"][i]["blank"])]
    sec("== 14 sites, independent noise at write and at read (half of the sites written)", rows)
    rows = []
    for o in range(prm.site_gap):
        rows += [(f"{o} cells past a landmark: cosine (min)", lambda r, o=o: r["slope"]["rows"][o]["cos_min"]),
                 (f"{o} cells past a landmark: size ratio min..max", lambda r, o=o:
                  (r["slope"]["rows"][o]["ratio_min"], r["slope"]["rows"][o]["ratio_max"]),
                  lambda v: f"{min(x[0] for x in v):.3g}..{max(x[1] for x in v):.3g}"),
                 (f"{o} cells past a landmark: size of the true change", lambda r, o=o:
                  r["slope"]["rows"][o]["true_median"])]
    sec("== 19 sites: change of x_rec predicted by the gradient against really moving one cell", rows)

    for layout, sides in (("sites", prm.jump_blocks), ("dense", prm.jump_rooms)):
        rows = []
        for i, side in enumerate(sides):
            g = lambda k, i=i, layout=layout: (lambda r: r[f"jumps/{layout}"]["rows"][i][k])
            L = side * side
            rows += [(f"L = {L}: wrong jumps", g("n_wrong")),
                     (f"L = {L}: distance from the code manifold (max)", g("off_manifold_max"), _sci),
                     (f"L = {L}: n at the target (max)", g("n_target_max"), _sci),
                     (f"L = {L}: unbound cues that moved the pointer", g("unbound_moved")),
                     (f"L = {L}: |g change| on an unbound cue (max)", g("unbound_dg_max"), _sci),
                     (f"L = {L}: walk after the jump ends right", g("walk_right_given_jump_right"))]
        sec(f"== 4 jumps through step(), {layout}", rows)
        g = lambda k, layout=layout: (lambda r: r[f"overwrite/{layout}"][k])
        sec(f"== 5 overwrites through step(), {layout}: {prm.ow_len} places, {prm.ow_random} random rewrites",
            [("first rewrite read back", g("first_rewrite_read_back")),
             ("random rewrites read back right", g("read_back_right")),
             (f"places right at the end (of {prm.ow_len})", g("final_right")),
             ("rewrites that changed another cell", g("other_cells_changed"))])
        t = lambda k, layout=layout: (lambda r: r[f"turing/{layout}"]["counter"][k])
        rows = [(f"{prm.tm_bits}-bit counter: increments right (of {2 ** prm.tm_bits - 1})", t("right")),
                ("counter: machine steps", t("machine_steps"))]
        for i, L in enumerate(prm.tm_lengths):
            rows += [(f"palindromes L = {L}: right", lambda r, i=i, layout=layout:
                      r[f"turing/{layout}"]["palindromes"][i]["acc"]),
                     (f"palindromes L = {L}: machine steps (mean)", lambda r, i=i, layout=layout:
                      r[f"turing/{layout}"]["palindromes"][i]["steps_mean"])]
        sec(f"== 6 Turing machines with PFC's write, {layout}", rows)
        g = lambda k, layout=layout: (lambda r: r[f"gradients/{layout}"][k])
        rows = [("answer right", lambda r, layout=layout:
                 r[f"gradients/{layout}"]["predicted"] == r[f"gradients/{layout}"]["answer"]),
                ("relaxed forward: FD vs autograd, relative error (commands)", lambda r, layout=layout:
                 r[f"gradients/{layout}"]["fd"]["cmd"]["rel_err"], _sci),
                ("relaxed forward: FD vs autograd, relative error (cues)", lambda r, layout=layout:
                 r[f"gradients/{layout}"]["fd"]["cue"]["rel_err"], _sci),
                ("hard forward: |grad| on the jump command", lambda r, layout=layout:
                 r[f"gradients/{layout}"]["hard_cmd_norm"][0], _sci),
                ("hard forward: |grad| on the jump's cue", lambda r, layout=layout:
                 r[f"gradients/{layout}"]["hard_cue_norm"][0], _sci),
                ("hard forward: |grad| on the first move command", lambda r, layout=layout:
                 r[f"gradients/{layout}"]["hard_cmd_norm"][1], _sci),
                ("hard forward: |grad| on the last move command", lambda r, layout=layout:
                 r[f"gradients/{layout}"]["hard_cmd_norm"][-1], _sci)]
        sec(f"== 7 gradients, {layout}: jump to X, then +x ({prm.grad_walk_sites if layout == 'sites' else 1} "
            "moves), answer from x_rec", rows)
        g = lambda k, layout=layout: (lambda r: r[f"writes/{layout}"][k])
        sec(f"== 10 the three outcomes of a write, {layout}",
            [("writes (same / overwrite / allocate / flag off)", lambda r, layout=layout:
              "/".join(str(r[f"writes/{layout}"]["outcomes"][k]) for k in ("same", "overwrite", "allocate", "flag_off")),
              lambda v: v[0] if len(set(v)) == 1 else " ".join(v)),
             ("memory equals the plain rule's", g("same_as_plain_rule")),
             ("no tensor touched when the content matches", g("no_tensor_touched_on_match"))])
    sec(f"== 17 headings: {prm.heading_routes} routes of {prm.heading_len} landmarks",
        [("stored headings equal the route's (bitwise)", lambda r: r["headings"]["stored_equal_route"]),
         ("read back by jumping to each landmark: max |error|", lambda r: r["headings"]["read_max_abs_err"], _sci),
         ("unchanged after overwrites and further passes", lambda r: r["headings"]["unchanged_after_overwrites_and_passes"]),
         ("landmarks that are turns", lambda r: r["headings"]["turn_frac"]),
         ("segments along x", lambda r: r["headings"]["x_segment_frac"])])
    rows = []
    i = 0
    for L in prm.route_lengths:
        for noise in prm.route_noise:
            for mode in ("snap_forward", "snap_backward", "no_snap_forward", "no_snap_backward"):
                rows.append((f"L = {L}, noise {noise:g}: {mode.replace('_', ' ')}",
                             lambda r, i=i, mode=mode: r["routes"]["rows"][i][mode]))
            rows.append((f"L = {L}, noise {noise:g}: steps per landmark (snap, forward)",
                         lambda r, i=i: r["routes"]["rows"][i]["snap_forward_steps"]))
            i += 1
    sec(f"== 18 routes through step(): {prm.route_n} routes per row, fraction recalled in full and in order", rows)

    out.append("== pass / fail per seed (controls in brackets: measured the same way, not judged)")
    keys = []
    for v in verdicts.values():
        for per_seed in v.values():
            keys += [k for k in per_seed if k not in keys]
    judged = {c.name: c.judged for c in codes}

    def cell(name, k):
        s = "/".join("-" if k not in vs else ("pass" if vs[k] else "FAIL") for vs in verdicts[name].values())
        if set(s) <= set("-/"):
            return "-"
        return s if judged[name] else f"({s})"

    out.append(table(["criterion"] + names, [[k] + [cell(n, k) for n in names] for k in keys]))
    return "\n".join(out)


def split_arrays(res, prefix: str, arrays: dict, min_size: int = 64):
    """Move numpy arrays of at least min_size entries out of a nested result into `arrays` (keyed by their path),
    leaving "@array:<key>" in their place."""
    if isinstance(res, dict):
        for k, v in list(res.items()):
            if isinstance(v, np.ndarray) and v.size >= min_size:
                arrays[f"{prefix}|{k}"] = v
                res[k] = f"@array:{prefix}|{k}"
            else:
                split_arrays(v, f"{prefix}|{k}", arrays, min_size)
    elif isinstance(res, list):
        for i, v in enumerate(res):
            split_arrays(v, f"{prefix}|{i}", arrays, min_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    ap.add_argument("--checks", nargs="*", choices=list(ALL_CHECKS), help="run only these checks")
    ap.add_argument("--codes", nargs="*", help="run only the codes with these names")
    ap.add_argument("--tag", default=None, help="run directory tag (default: v3_<config stem>)")
    args = ap.parse_args()

    codes, prm, seeds, raw = load_v3_m0_config(args.config)
    seeds = args.seeds if args.seeds else seeds
    if args.codes:
        unknown = set(args.codes) - {c.name for c in codes}
        if unknown:
            raise SystemExit(f"unknown codes {sorted(unknown)}; the config has {[c.name for c in codes]}")
        codes = [c for c in codes if c.name in args.codes]
    run_dir = new_run_dir(args.tag or f"v3_{Path(args.config).stem}")
    counts = {c.name: model_counts(make_model(c.cfg, seeds[0])) for c in codes}
    resolved = {c.name: dataclasses.asdict(c.cfg) for c in codes}
    write_run_meta(run_dir, raw, seeds, extra={"config_path": args.config, "checks": args.checks or list(ALL_CHECKS),
                                               "codes_run": [c.name for c in codes], "model_configs": resolved,
                                               "counts": counts})
    log = (run_dir / "log.txt").open("a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    results, verdicts, arrays = {}, {}, {}
    for c in codes:
        results[c.name], verdicts[c.name] = {}, {}
        for s in seeds:
            t0 = time.time()
            res = run_static(c, prm, s, args.checks)
            t1 = time.time()
            res.update(run_step_checks(c, prm, s, args.checks))
            v = {**evaluate_static(res, prm, c), **evaluate_step(res, prm, c)}
            verdicts[c.name][s] = v
            split_arrays(res, f"{c.name}|{s}", arrays)
            results[c.name][s] = res
            failed = [k for k, ok in v.items() if not ok]
            say(f"{c.name}, seed {s}: static {t1 - t0:.0f}s, step {time.time() - t1:.0f}s, "
                f"{sum(v.values())}/{len(v)} criteria pass" + (f"; failing: {failed}" if failed else ""))
            (run_dir / "results.json").write_text(json.dumps(
                {"seeds": seeds, "codes": [{"name": k.name, "layouts": k.layouts, "judged": k.judged,
                                            "reference": k.reference, "model": resolved[k.name]} for k in codes],
                 "params": dataclasses.asdict(prm), "results": results, "verdicts": verdicts, "counts": counts},
                indent=1, default=jsonable))
            np.savez_compressed(run_dir / "arrays.npz", **arrays)
    report = format_report(results, verdicts, codes, prm)
    say(report)
    (run_dir / "report.txt").write_text(report + "\n")
    say(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
