"""v3-M4 preparation, part 1: exit 1 with an r that repeats along x with the shift between the two regions
(hpcpfc_lab.model.v3_m4_exit1; the formats and the readers are hpcpfc_lab.model.v3_m2_exit1's). Readers are trained;
PFC is not.

Run from agent-lab/ (about 15 s per reader of 12000 steps; about 10 minutes in all):
    .venv/bin/python -m scripts.v3_m4_exit1 --config configs/v3/m4_exit1.json
    .venv/bin/python -m scripts.v3_m4_exit1 --config configs/v3/m4_exit1.json --steps 300 --tag v3_m4_exit1_smoke
    .venv/bin/python -m scripts.v3_m4_exit1 --config configs/v3/m4_exit1.json --fit-only      # no readers: seconds

For every format of the config: P_r fitted by ridge regression on h over the whole square; how well the fit takes
the format (R^2, the residual in each half and at the sites of each region); how far r at (x + shift, y) is from r
at (x, y); then the readers of each target trained in the training region only and one ceiling reader trained on the
whole square, with their accuracy in both regions and, in the test region, on the pairs whose places the reader has
seen moved back by the shift. The learned P_r of v3-M2 are not run again: their rows come from m4.reference_runs.

Writes $HPC_PFC_RUNS/lab/<stamp>_v3_m4_exit1/ with run_meta.json, log.txt, report.txt, results.json (rows and
format statistics of this run and of the reference runs, summary), r_maps.npz (r at every lattice point per format,
[x, y, component]) and exit1_<format>.pt ({"weight": (d_r, N_h) acting on h itself, ...}, the file
tasks.route_train.setup_exit1 loads). Figure: scripts/v3_plot_m4.py --exit1.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np
import torch

from hpcpfc_lab.model import v3_m0_exit1 as m0
from hpcpfc_lab.model import v3_m2_exit1 as ex
from hpcpfc_lab.model import v3_m4_exit1 as m4
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable, table
from scripts.v3_m2_exit1 import load_config


def fmt(v, digits: int = 3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def format_report(summary: dict, stats: dict, prm: ex.Exit1M2Params, sources: list, shift: int) -> str:
    """One table per target: the reference sources, then this run's formats."""
    per = summary["per"]
    out = [f"exit 1, r = P_r h; readers trained in the training region only; a P_r carries over when every reader's "
           f"test accuracy >= {prm.pass_acc:g}. 'learned', 'linear', 'periodic' are v3-M2's runs; the other sources "
           f"are fitted here. shift = {shift} cells.",
           "columns: readers (test) = test-region accuracy of each reader; min; train min = lowest training-region "
           "accuracy; ceiling = the reader trained on the whole square, in the test region; seen min = lowest test "
           "accuracy on the pairs whose places, moved back by the shift, are in the training region (and their share "
           "of the test pairs); fit R2; half = RMS of r(x + shift, y) - r(x, y) over the RMS of r; new_codes "
           "(v3-M2's: distance of the test half's r to the nearest r of the training half, in cells' worth)", ""]
    for target in prm.targets:
        body = []
        for source, s in sources:
            e = per.get(f"{source}|{s}|{target}")
            if e is None:
                continue
            st = stats.get(f"{source}|{s}", {})
            seen = e.get("seen")
            body.append([source, str(s), " ".join(f"{a:.3f}" for a in e["test"]), fmt(e["test_min"]),
                         fmt(min(e["train"])), fmt(e["ceiling_test"]), "yes" if e["carries"] else "NO",
                         "-" if not seen else f"{min(seen):.3f} ({e['seen_share']:.2f})", fmt(st.get("fit_r2"), 4),
                         fmt(st.get("half_rms"), 4), fmt(st.get("new_codes"), 2)])
        out.append(f"== target {target}")
        out.append(table(["source", "seed", "readers (test)", "min", "train min", "ceiling", "carries", "seen min",
                          "fit R2", "half", "new_codes"], body))
        out.append("")
    n = len(summary["learned_seeds"])
    out.append("learned P_r of v3-M2 that carry over: " + ", ".join(f"{t}: {c}/{n}" for t, c in
                                                                    summary["n_carry"].items()))
    return "\n".join(out)


def add_seen(summary: dict, rows: list[dict]) -> None:
    """The readers' accuracies on the seen test pairs into summary["per"] (this run's rows only have them)."""
    for r in rows:
        if r["stage"] != "reader" or r.get("acc_test_seen") is None:
            continue
        e = summary["per"][f"{r['source']}|{r['p_seed']}|{r['target']}"]
        e.setdefault("seen", []).append(r["acc_test_seen"])
        e["seen_share"] = r["seen_share"]
        e.setdefault("unseen", []).append(r["acc_test_unseen"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override exit1.steps (smoke runs)")
    ap.add_argument("--targets", nargs="*", choices=list(ex.TARGETS), help="override exit1.targets")
    ap.add_argument("--fit-only", action="store_true", help="fit and describe the formats, train no reader")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="v3_m4_exit1")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg, prm, raw = load_config(args.config)
    changes = {k: v for k, v in (("steps", args.steps), ("targets", tuple(args.targets) if args.targets else None))
               if v is not None}
    prm = dataclasses.replace(prm, **changes)
    block = raw["m4"]
    shift = int(block["shift"])
    ref_dirs = [runs_root() / "lab" / name for name in block.get("reference_runs", [])]
    missing = [str(d) for d in ref_dirs if not (d / "results.json").exists()]
    if missing:
        raise SystemExit(f"m4.reference_runs without results.json: {missing}")
    run_dir = new_run_dir(args.tag)
    write_run_meta(run_dir, raw, 0, extra={"config_path": args.config, "exit1": dataclasses.asdict(prm),
                                           "model_config": dataclasses.asdict(cfg)})
    log_file = (run_dir / "log.txt").open("a")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"run directory: {run_dir}")
    log("expected before the run:")
    for line in block.get("expect", []):
        log(f"  - {line}")
    ref_rows, stats = m4.reference(ref_dirs, shift, prm)
    ref_rows = [r for r in ref_rows if r["target"] in prm.targets]
    log(f"reference: {len(ref_rows)} reader rows of {[d.name for d in ref_dirs]}")

    model = build_model(cfg, 0)
    feat, rms = m0.h_features(model)
    side = model.mec.lattice.side
    rows, maps = [], {}

    def save():
        summary = ex.summarize(ref_rows + rows, prm)
        add_seen(summary, rows)
        (run_dir / "results.json").write_text(json.dumps(
            {"exit1": dataclasses.asdict(prm), "m4": block, "rows": rows, "reference_rows": ref_rows,
             "format_stats": stats, "summary": summary}, indent=1, default=jsonable))
        return summary

    for kind in prm.formats:
        t0 = time.time()
        T = ex.format_targets(kind, prm, side, cfg.d_r).reshape(side, side, -1)
        proj, r2 = ex.fit_format(feat, kind, prm, side, cfg.d_r)
        R = ex.r_map(feat, proj)
        used = int((np.abs(T).max(axis=(0, 1)) > 0).sum())
        stats[f"{kind}|0"] = {**ex.format_stats(R, prm.cells_regions["train"][1]), "fit_r2": r2, "used": used,
                              "rms_r": float(np.sqrt((R ** 2).mean())), **m4.fit_residual(R, T, prm),
                              **m4.half_match(R, shift, prm),
                              "target_half_rms": m4.half_match(T, shift, prm)["half_rms"]}
        maps[f"{kind}_0"] = R.astype(np.float32)
        torch.save({"weight": proj.weight.detach().to(torch.float64) / rms, "code": prm.code, "format": kind,
                    "periods": prm.xy_formats.get(kind), "d_r": cfg.d_r, "fit_r2": r2,
                    "note": "ridge fit of a fixed format (measured only); acts on h"}, run_dir / f"exit1_{kind}.pt")
        log(f"{kind} ({used} of {cfg.d_r} components used): "
            + ", ".join(f"{k} {v:.4g}" for k, v in stats[f"{kind}|0"].items() if isinstance(v, float)))
        if not args.fit_only:
            rows.extend(ex.run_source(feat, proj, kind, 0, prm, side, log, extra=lambda reader, target:
                                      m4.seen_accuracy(reader, feat, target, shift, prm, side)))
        save()
        log(f"  {time.time() - t0:.0f}s")

    np.savez_compressed(run_dir / "r_maps.npz", **maps)
    summary = save()
    sources = ([("learned", s) for s in summary["learned_seeds"]]
               + [(f, 0) for f in ex.FORMATS if f"{f}|0" in stats] + [(f, 0) for f in prm.formats])
    report = format_report(summary, stats, prm, sources, shift)
    log(report)
    (run_dir / "report.txt").write_text(report + "\n")
    log(f"\nrun directory: {run_dir}")


if __name__ == "__main__":
    main()
