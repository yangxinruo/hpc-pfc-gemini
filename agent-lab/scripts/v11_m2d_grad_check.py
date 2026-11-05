"""M2d, no training: is the gradient diagnostic exact as a computation? (hpcpfc_lab/tasks/grad_diag.py)

For each seed (its M2c final.pt, PFC noise off), on small batches (config block "check"):
  a  query_step equals model.step.step: the query phase of A1-A5 run both ways from the same state gives the same
     states, answer logits and gradients of the answer loss on PFC's parameters (max |difference|; 0 = bitwise)
  b  the forward pass does not depend on the backward betas: for every (beta_clean_bwd, beta_wta) of the grid, the
     closed and open passes execute the factual commands and cues and give the factual answer logits
  c  beta_clean_bwd = the forward beta_s (20), through the surrogate code path, gives the exact gradient (None)
  d  Delta is exactly 0 where the alternative is the executed choice (closed and open, commands and cues)
  e  d_open = d_open[x_rec] + d_open[r] + d_open[n] (every path_betas pair)
  f  with the exact clean gradient (beta_clean_bwd None), d_open of a command is the derivative of the open loss along
     the edge from the executed one-hot towards the alternative (central finite differences, fd_eps)

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m2d_grad_check --config configs/v11/m2d_grad_diag.json

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m2d_grad_check/ with run_meta.json, report.txt and results.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.mec import N_COMMANDS
from hpcpfc_lab.model.step import step
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks import grad_diag as gd
from hpcpfc_lab.tasks.seq import RULES, make_rng

STATE_FIELDS = ("g", "h", "x_perc", "x_rec", "r", "n", "z")


def _maxdiff(a, b) -> float:
    return float((a.detach() - b.detach()).abs().max()) if a.numel() else 0.0


def check_step_equal(model, pfc, sp, dp, rule: str, L: int, rng) -> dict:
    """a: the query phase via step() and via query_step from the same state."""
    mb = gd.probe_batch(model, sp, dp, gd.Probe(rule, L), rng)
    g = mb.groups[0]
    st0 = gd.study(model, pfc, mb)
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    params = [p for _, p in gd.tracked_params(model, pfc).items()]
    runs = []
    for use_step in (True, False):
        st, ys, states = st0, [], []
        for q in range(g.T_q):
            inp = mb.step_input(g.t_query + q, dt, dev)
            if use_step:
                st, out = step(model, pfc, st, inp)
            else:
                st, out = gd.query_step(model, pfc, st, inp)
            ys.append(out.y)
            states.append(st)
        grads = torch.autograd.grad(gd.answer_ce(mb, ys).sum(), params, allow_unused=True)
        runs.append((states, ys, grads))
    (sa, ya, ga), (sb, yb, gb) = runs
    state_diff = max(_maxdiff(getattr(a, f), getattr(b, f)) for a, b in zip(sa, sb) for f in STATE_FIELDS)
    y_diff = max(_maxdiff(a, b) for a, b in zip(ya, yb))
    grad_diff = max(0.0 if a is None and b is None else _maxdiff(a, b) for a, b in zip(ga, gb))
    return {"rule": rule, "L": L, "state_diff": state_diff, "y_diff": y_diff, "grad_diff": grad_diff}


def check_probe(model, pfc, sp, dp, probe: gd.Probe, ck: dict, rng) -> dict:
    """b-f on one probe."""
    mb = gd.probe_batch(model, sp, dp, probe, rng)
    st0 = gd.study(model, pfc, mb)
    fact = gd.factual(model, pfc, mb, st0, probe, rng)
    out = {"probe": probe.name, "accuracy": float(fact.correct.mean())}

    # b: forward invariance over the backward-beta grid
    worst = 0.0
    for bc in dp.betas_clean:
        for bw in dp.betas_wta:
            with gd.backward_betas(model, bc, bw):
                for mode in gd.MODES:
                    outs = gd.forward_query(model, pfc, mb, fact, mode)   # raises if the trajectory differs
                    worst = max(worst, max(_maxdiff(o.y, y) for o, y in zip(outs, fact.ys)))
    out["b_forward_y_diff"] = worst

    # c: beta_clean_bwd = 20 through the surrogate path vs the exact gradient
    with gd.backward_betas(model, None, model.cfg.beta_wta):
        exact = gd.surrogate(model, pfc, mb, fact, "closed")
    with gd.backward_betas(model, model.cfg.beta_clean, model.cfg.beta_wta):
        same = gd.surrogate(model, pfc, mb, fact, "closed")
    out["c_grad_diff"] = max(float(np.abs(exact[k] - same[k]).max()) for k in gd.KINDS)

    # d: Delta at the executed choice
    d_max = 0.0
    for kind in gd.KINDS:
        alts = gd.alternatives(mb, kind)
        cur = fact.cmd if kind == "cmd" else fact.cue
        at_cur = np.broadcast_to(alts, (len(cur),) + alts.shape) == cur[..., None]
        for mode in gd.MODES:
            delta = gd.true_changes(model, pfc, mb, fact, kind, mode)
            d_max = max(d_max, float(np.abs(delta[at_cur]).max()) if at_cur.any() else 0.0)
    out["d_delta_at_executed"] = d_max

    # e: the readout split of d_open adds up
    rel = 0.0
    for bc, bw in dp.path_betas:
        with gd.backward_betas(model, bc, bw):
            tot = gd.surrogate(model, pfc, mb, fact, "open")
            parts = [gd.surrogate(model, pfc, mb, fact, "open", detach=tuple(x for x in gd.READOUTS if x != p))
                     for p in gd.READOUTS]
        for kind in gd.KINDS:
            err = np.abs(tot[kind] - sum(p[kind] for p in parts)).max()
            rel = max(rel, float(err / max(np.abs(tot[kind]).max(), 1e-300)))
    out["e_path_rel_err"] = rel

    # f: finite differences of the open loss along command edges (exact clean gradient)
    eps, tol = ck["fd_eps"], ck["fd_tol"]
    with gd.backward_betas(model, None, model.cfg.beta_wta):
        grad = gd.surrogate(model, pfc, mb, fact, "open")["cmd"]
        alts = gd.alternatives(mb, "cmd")
        d = gd.edge(grad, fact.cmd, alts)
        fd = np.zeros_like(d)
        dt = model.cfg.torch_dtype
        with torch.no_grad():
            for q in range(mb.groups[0].T_q):
                base = torch.nn.functional.one_hot(torch.as_tensor(fact.cmd[q]), N_COMMANDS).to(dt)
                for k in range(N_COMMANDS):
                    edge_dir = torch.nn.functional.one_hot(torch.full((mb.B,), k), N_COMMANDS).to(dt) - base
                    loss = []
                    for s in (1.0, -1.0):
                        outs = gd.forward_query(model, pfc, mb, fact, "open", q_value=q,
                                                cmd_value=base + s * eps * edge_dir)
                        loss.append(gd.answer_ce(mb, [o.y for o in outs]).cpu().numpy())
                    fd[q, :, k] = (loss[0] - loss[1]) / (2 * eps)
    err = np.abs(fd - d)
    ok = err <= tol * np.maximum(1.0, np.abs(d))
    out.update({"f_fd_max_err": float(err.max()), "f_fd_frac_ok": float(ok.mean()), "f_n": int(d.size),
                "f_max_abs_d": float(np.abs(d).max())})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the config's seeds")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    seeds = args.seeds if args.seeds is not None else [int(s) for s in raw["seeds"]]
    ck = {k: v for k, v in raw["check"].items() if not k.startswith("_")}
    dp = dataclasses.replace(gd.DiagParams.from_dict(raw["diag"]), batch=int(ck["batch"]))
    L = int(ck["L"])
    run_dir = new_run_dir("v11_m2d_grad_check")
    write_run_meta(run_dir, raw, None, extra={"config_path": args.config, "seeds": seeds, "threads": args.threads})
    results, lines = [], []
    for seed in seeds:
        t0 = time.perf_counter()
        model, pfc, sp, info = gd.load_source(raw, seed)
        rng = make_rng(seed, 94)
        a = [check_step_equal(model, pfc, sp, dp, rule, L, rng) for rule in RULES]
        probes = [gd.Probe("A4", L), gd.Probe("A2", L, True), gd.Probe("A3", L, True)]
        bf = [check_probe(model, pfc, sp, dp, p, ck, rng) for p in probes]
        r = {"seed": seed, **info, "a": a, "probes": bf, "seconds": time.perf_counter() - t0}
        results.append(r)
        lines.append(f"seed {seed} ({info['source_run']}, step {info['source_step']}), {r['seconds']:.0f} s")
        for x in a:
            lines.append(f"  a {x['rule']} L{x['L']}: max |diff| state {x['state_diff']:.1e}, answer logits "
                         f"{x['y_diff']:.1e}, parameter gradients {x['grad_diff']:.1e}")
        for x in bf:
            lines.append(f"  {x['probe']} (accuracy {x['accuracy']:.2f}): b forward |diff| {x['b_forward_y_diff']:.1e};"
                         f" c |exact - beta 20| {x['c_grad_diff']:.1e}; d |Delta| at executed "
                         f"{x['d_delta_at_executed']:.1e}; e path split rel err {x['e_path_rel_err']:.1e}; "
                         f"f FD: {x['f_fd_frac_ok']:.4f} of {x['f_n']} within tol, max err {x['f_fd_max_err']:.1e} "
                         f"(max |d| {x['f_max_abs_d']:.2g})")
        for line in lines[-(1 + len(a) + len(bf)):]:
            print(line, flush=True)
    passed = {
        "a query_step == step (bitwise)": all(x[k] == 0 for r in results for x in r["a"]
                                              for k in ("state_diff", "y_diff", "grad_diff")),
        "b forward independent of the backward betas (bitwise)": all(x["b_forward_y_diff"] == 0
                                                                    for r in results for x in r["probes"]),
        "c beta_clean_bwd = 20 equals the exact gradient (bitwise)": all(x["c_grad_diff"] == 0
                                                                        for r in results for x in r["probes"]),
        "d Delta = 0 at the executed choice (bitwise)": all(x["d_delta_at_executed"] == 0
                                                            for r in results for x in r["probes"]),
        "e paths add up (rel err < 1e-10)": all(x["e_path_rel_err"] < 1e-10 for r in results for x in r["probes"]),
        "f finite differences (>= 0.99 within tol)": all(x["f_fd_frac_ok"] >= 0.99 for r in results
                                                         for x in r["probes"]),
    }
    lines += [f"{'PASS' if v else 'FAIL'}: {k}" for k, v in passed.items()]
    print("\n".join(lines[-len(passed):]))
    (run_dir / "results.json").write_text(json.dumps({"results": results, "passed": passed}, default=jsonable,
                                                     indent=1))
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"run directory: {run_dir}")


if __name__ == "__main__":
    main()
