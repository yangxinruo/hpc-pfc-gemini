"""M3 training, checks before training (the ceiling first, as M2a): is the stage-B pipeline sound?

  a  rerun     stage A is unchanged: with the new code, M2e-cue's own config and seed, the first --rerun-steps steps of
               the source run (from its M2c start) and its step-0 evaluation equal its history.json / evals.json
               exactly (bit for bit, so only on the machine type the source ran on)
  b  extend    the PFC extended to stage B (new token columns, new answer rows; BLANK off) runs stage-A episodes as the
               source PFC does: the same executed commands, cues and answers, logits equal up to rounding
  c  oracle    the room oracle through the new mixed pipeline (merge, MixedOraclePFC, rollout; BLANK on) gives the
               same final answers per episode as M3's runner (run_room, RoomOraclePFC; BLANK off), on every rule, n,
               K and D_walk; and a full training batch (stage A and rooms) is all right under the oracle
  d  imitate   a PFC imitating the oracle perfectly (logits 30 x one-hot) has every loss term of a training batch at
               its floor (B1's two heads, B3 on A4's classes included)
  e  grads     from the extended checkpoint, every trained parameter gets a gradient on a training batch, the new
               GRU input columns and answer rows included
  f  overfit   a small fixed batch (stage A and rooms) is learned: loss and episode accuracy over --overfit-steps
  g  start     accuracy at step 0 on the training split: stage A with BLANK off and on, rooms with BLANK on
  h  timing    seconds per training step at --threads

Run from agent-lab/:
    .venv/bin/python -m scripts.v11_m3_train_check --config configs/v11/m3_train.json

Writes $HPC_PFC_RUNS/lab/<stamp>_v11_m3_train_check/ with run_meta.json, report.txt and results.json (figures:
scripts/v11_plot_m3_train_check.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.report import jsonable
from hpcpfc_lab.tasks.m2_train import by_condition, init_source, load_params, load_train_config
from hpcpfc_lab.tasks.m2_train import train as train_m2
from hpcpfc_lab.tasks.m3_train import (TRAIN_KEY, by_room_condition, draw_batch_ab, freeze_exit1, init_source_m3,
                                       load_extended, load_m3_train_config, load_pretrained_exit1, make_pfc_ab,
                                       n_answers_ab, periodic_eval_ab)
from hpcpfc_lab.tasks.mixed import TOKEN_DIM, TOKEN_DIM_AB, merge, sample_groups, a4_strategies
from hpcpfc_lab.tasks.reinforce import Baseline
from hpcpfc_lab.tasks.room import ROOM_RULES, make_room_batch
from hpcpfc_lab.tasks.room_episode import run_room
from hpcpfc_lab.tasks.room_oracle import RoomOracle, RoomOraclePFC
from hpcpfc_lab.tasks.rollout import MixedOraclePFC, losses, rollout, score
from hpcpfc_lab.tasks.seq import make_rng
from hpcpfc_lab.tasks.train import make_optimizer, make_pfc, train_step, trainable

CHECK_KEY = 98          # random streams of this check


def models(c, raw, blank: bool):
    """The HPC (model seed) with or without BLANK."""
    cfg = c.model if blank else c.model.replace(blank_tau=None)
    return build_model(cfg, int(raw["init"]["model_seed"]))


def extended(c, raw, seed: int, blank: bool = True):
    """The start of a training run: the source checkpoint extended, then the pretrained exit 1 (frozen) if the
    config has one."""
    model = models(c, raw, blank)
    pfc = make_pfc_ab(model, c.rooms, seed)
    load_extended(Path(init_source_m3(raw)["checkpoint"]), model, pfc)
    load_pretrained_exit1(model, c)
    freeze_exit1(model, c)
    return model, pfc


def training_batch(model, c, seed: int, key: int, scale: float = 1.0):
    tp = dataclasses.replace(c.train, lengths=c.curriculum.lengths(0))
    tp = dataclasses.replace(tp, batch=int(tp.batch * scale), rl_batch=int(tp.rl_batch * scale))
    rt = dataclasses.replace(c.rooms_train, batch=int(c.rooms_train.batch * scale))
    return draw_batch_ab(model, c.seq, c.rooms, tp, rt, make_rng(seed, CHECK_KEY, key)), tp


# --- a ---------------------------------------------------------------------------------------------------------

def check_rerun(raw: dict, n_steps: int, out_dir: Path) -> dict:
    src_dir = runs_root() / raw["init"]["run"]
    raw_s = json.loads((src_dir / "run_meta.json").read_text())["config"]
    seed = int(raw["init"]["model_seed"])
    src = init_source(raw_s, seed)
    cfg, sp, tp, cp, ep, rp, *_ = load_train_config(raw_s)
    model = build_model(cfg, seed)
    pfc = make_pfc(model, seed)
    t0 = time.perf_counter()
    train_m2(model, pfc, sp, tp, dataclasses.replace(cp, max_steps=n_steps), ep, dataclasses.replace(rp, keep_every=None),
             seed, out_dir, log=lambda s: None, init=Path(src["checkpoint"]), init_optimizer=src["optimizer"])
    hist = json.loads((out_dir / "history.json").read_text())
    evals = json.loads((out_dir / "evals.json").read_text())
    ref_h = json.loads((src_dir / "history.json").read_text())
    ref_e = json.loads((src_dir / "evals.json").read_text())
    keys = [k for k in ref_h if k != "sec"]
    diff_h = [k for k in keys if not np.array_equal(np.asarray(hist[k][:n_steps], dtype=float),
                                                    np.asarray(ref_h[k][:n_steps], dtype=float), equal_nan=True)]
    cols = ("split", "rule", "L", "D", "n", "correct", "cmd_agree")
    rows = lambda e: [tuple(r[col] for col in cols) for r in e["rows"]]
    return {"source_run": src_dir.name, "steps": n_steps, "history_differ": diff_h,
            "eval_rows": len(ref_e[0]["rows"]), "eval_differ": rows(evals[0]) != rows(ref_e[0]),
            "seconds": time.perf_counter() - t0}


# --- b ---------------------------------------------------------------------------------------------------------

def check_extend(c, raw, seed: int) -> dict:
    model = models(c, raw, blank=False)
    old = make_pfc(model, seed)
    load_params(Path(init_source_m3(raw)["checkpoint"]), model, old)
    new = make_pfc_ab(model, c.rooms, seed)
    load_extended(Path(init_source_m3(raw)["checkpoint"]), model, new)
    tp = dataclasses.replace(c.train, lengths=c.curriculum.lengths(0), rl_batch=0, batch=96)
    combos = [(r, L, D) for r in tp.rules for L in tp.lengths for D in tp.delays]
    groups = sample_groups(make_rng(seed, CHECK_KEY, 1), combos, 96, model.cfg.n_items, model.mec.grid.side, c.seq,
                           "train", "all", (1, tp.k_max))
    out = {}
    for name, pfc, td, na in (("source", old, TOKEN_DIM, None), ("extended", new, TOKEN_DIM_AB,
                                                                  n_answers_ab(c.model, c.rooms))):
        mb = merge(groups, a4_strategies(groups), c.seq.k_scale, td, na)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(seed)
            ro = rollout(model, pfc, mb, labels=True)
        out[name] = (ro, score(ro, mb))
    (ra, sa), (rb, sb) = out["source"], out["extended"]
    n_old = ra.y.shape[-1]
    return {"episodes": int(len(sa["episode_correct"])), "acc_source": sa["episode_acc"],
            "acc_extended": sb["episode_acc"], "same_cmd": bool((ra.cmd == rb.cmd).all()),
            "same_cue": bool((ra.cue == rb.cue).all()), "same_pred": bool((ra.pred == rb.pred).all()),
            "max_diff_cmd_logits": float((ra.cmd_logits - rb.cmd_logits).abs().max()),
            "max_diff_answer_logits": float((ra.y - rb.y[..., :n_old]).abs().max())}


# --- c ---------------------------------------------------------------------------------------------------------

def check_oracle(c, raw, seed: int, n_per: int) -> dict:
    m_on, m_off = models(c, raw, True), models(c, raw, False)
    rng = make_rng(seed, CHECK_KEY, 2)
    n_ans = n_answers_ab(c.model, c.rooms)
    rows, mismatched = [], 0
    for rule in ROOM_RULES:
        for n in c.rooms.sides:
            for K in (2, 8, 24):
                for D in c.rooms.walks:
                    b = make_room_batch(rule, n, K, D, n_per, rng, c.model.n_items, m_on.mec.grid.side,
                                        c.rooms.regions["train"], c.rooms.item_sets["train"], c.rooms.query_slack,
                                        c.rooms.disp_max)
                    rec = run_room(m_off, RoomOraclePFC(m_off, RoomOracle(b, m_off)), b)
                    ref = np.stack([rec.pred[-1, :, 0], rec.pred[-1, :, 1]], axis=1)
                    mb = merge([b], None, c.seq.k_scale, TOKEN_DIM_AB, n_ans)
                    with torch.no_grad():
                        ro = rollout(m_on, MixedOraclePFC(m_on, mb), mb, labels=True)
                    new = np.stack([ro.pred[-1], ro.pred2[-1]], axis=1)
                    new[:, 1] = np.where(b.target[-1, :, 1] >= 0, new[:, 1], -1)
                    same = (ref == new).all(axis=1)
                    mismatched += int((~same).sum())
                    rows.append({"rule": rule, "n": n, "K": K, "D": D, "acc": score(ro, mb)["episode_acc"],
                                 "same": float(same.mean())})
    model = m_on
    mb, _ = training_batch(model, c, seed, 3)
    with torch.no_grad():
        ro = rollout(model, MixedOraclePFC(model, mb), mb, labels=True)
    sc = score(ro, mb)
    return {"rows": rows, "mismatched": mismatched, "min_acc": min(r["acc"] for r in rows),
            "batch_acc": sc["episode_acc"], "batch_cmd_agree": sc["cmd_agree"], "batch_B": mb.B}


# --- d, e --------------------------------------------------------------------------------------------------------

def check_imitate(c, raw, seed: int) -> dict:
    model = models(c, raw, True)
    mb, _ = training_batch(model, c, seed, 4)
    with torch.no_grad():
        ro = rollout(model, MixedOraclePFC(model, mb, scale=30.0), mb, labels=True)
    lo = losses(ro, mb, 1.0, 0.0)
    return {k: float(v) for k, v in lo.items() if k != "activity"} | {"acc": score(ro, mb)["episode_acc"]}


def check_grads(c, raw, seed: int) -> dict:
    model, pfc = extended(c, raw, seed)
    mb, tp = training_batch(model, c, seed, 5)
    opt = make_optimizer(model, pfc, tp)
    for g in opt.param_groups:
        g["lr"] = 0.0
    train_step(model, pfc, opt, mb, tp, Baseline(tp.rl_baseline_decay, tp.rl_baseline_init))
    norms = {n: float(p.grad.norm()) if p.grad is not None else 0.0 for n, p in trainable(model, pfc)}
    W = dict(trainable(model, pfc))
    frozen = [n for n, p in W.items() if not p.requires_grad]
    old_tok, n_old = TOKEN_DIM, 2
    new_cols = W["pfc.gru.weight_ih"].grad[:, old_tok:TOKEN_DIM_AB]
    return {"norms": norms, "frozen": frozen, "frozen_without_grad": all(W[n].grad is None for n in frozen),
            "all_nonzero": all(v > 0 for n, v in norms.items() if n not in frozen),
            "new_token_columns": [float(new_cols[:, j].norm()) for j in range(new_cols.shape[1])],
            "new_answer_rows": float(W["pfc.W_y.weight"].grad[n_old:].norm()),
            "old_answer_rows": float(W["pfc.W_y.weight"].grad[:n_old].norm())}


# --- f ---------------------------------------------------------------------------------------------------------

def check_overfit(c, raw, seed: int, n_steps: int) -> dict:
    model, pfc = extended(c, raw, seed)
    mb, tp = training_batch(model, c, seed, 6, scale=0.25)
    tp = dataclasses.replace(tp, lr_warmup=0)
    opt = make_optimizer(model, pfc, tp)
    bl = Baseline(tp.rl_baseline_decay, tp.rl_baseline_init)
    room = np.array([g.rule in ROOM_RULES for g in mb.groups for _ in range(g.B)])
    curve = []
    for s in range(n_steps):
        r = train_step(model, pfc, opt, mb, tp, bl)
        if s % 10 == 0 or s == n_steps - 1:
            with torch.no_grad():
                ro = rollout(model, pfc, mb, labels=True)
            ok = score(ro, mb)["episode_correct"]
            curve.append({"step": s, "total": r["total"], "answer": r["answer"], "cmd": r["cmd"], "cue": r["cue"],
                          "acc_rooms": float(ok[room].mean()), "acc_a": float(ok[~room].mean())})
    return {"B": mb.B, "rooms": int(room.sum()), "curve": curve}


# --- g, h --------------------------------------------------------------------------------------------------------

def check_start(c, raw, seed: int) -> dict:
    out = {}
    for blank in (False, True):
        model, pfc = extended(c, raw, seed, blank)
        ev = periodic_eval_ab(model, pfc, c, seed, 0)
        out["blank" if blank else "no_blank"] = {
            "a": {f"{r}|{L}": a for (s, r, L), a in by_condition(ev["rows"]).items() if s == "train"},
            "b": {f"{r}|{n}|{K}": a for (s, r, n, K), a in by_room_condition(ev["room_rows"]).items() if s == "train"},
            "left": {ru: float(np.mean([r["left"] for r in ev["room_rows"] if r["rule"] == ru])) for ru in ROOM_RULES},
            "seconds": ev["seconds"]}
    return out


def check_timing(c, raw, seed: int, n_steps: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    model, pfc = extended(c, raw, seed)
    tp = dataclasses.replace(c.train, lengths=c.curriculum.lengths(0))
    opt = make_optimizer(model, pfc, tp)
    bl = Baseline(tp.rl_baseline_decay, tp.rl_baseline_init)
    rng = make_rng(seed, TRAIN_KEY)
    secs = []
    for _ in range(n_steps):
        mb = draw_batch_ab(model, c.seq, c.rooms, tp, c.rooms_train, rng)
        t0 = time.perf_counter()
        train_step(model, pfc, opt, mb, tp, bl)
        secs.append(time.perf_counter() - t0)
    return {"threads": threads, "sec_per_step": secs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0, help="training seed for b-h (the new weights' initialization)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rerun-steps", type=int, default=3)
    ap.add_argument("--oracle-n", type=int, default=32, help="episodes per (rule, n, K, D_walk) for check c")
    ap.add_argument("--overfit-steps", type=int, default=300)
    ap.add_argument("--timing-steps", type=int, default=5)
    ap.add_argument("--skip", nargs="*", default=[], choices=list("abcdefgh"), help="checks to skip")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = json.loads(Path(args.config).read_text())
    c = load_m3_train_config(raw)
    run_dir = new_run_dir("v11_m3_train_check")
    write_run_meta(run_dir, raw, args.seed, extra={"config_path": args.config, "args": vars(args)})
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    say(f"run directory: {run_dir}")
    res = {}
    steps = [("a", "rerun", lambda: check_rerun(raw, args.rerun_steps, run_dir / "rerun")),
             ("b", "extend", lambda: check_extend(c, raw, args.seed)),
             ("c", "oracle", lambda: check_oracle(c, raw, args.seed, args.oracle_n)),
             ("d", "imitate", lambda: check_imitate(c, raw, args.seed)),
             ("e", "grads", lambda: check_grads(c, raw, args.seed)),
             ("f", "overfit", lambda: check_overfit(c, raw, args.seed, args.overfit_steps)),
             ("g", "start", lambda: check_start(c, raw, args.seed)),
             ("h", "timing", lambda: check_timing(c, raw, args.seed, args.timing_steps, args.threads))]
    for key, name, fn in steps:
        if key in args.skip:
            continue
        t0 = time.perf_counter()
        res[name] = fn()
        r = res[name]
        say(f"--- {key} {name} ({time.perf_counter() - t0:.0f} s)")
        if name == "rerun":
            say(f"  {r['source_run']}: first {r['steps']} steps differ in {r['history_differ'] or 'nothing'}; "
                f"step-0 evaluation ({r['eval_rows']} rows) {'differs' if r['eval_differ'] else 'equal'}")
        elif name == "extend":
            say(f"  {r['episodes']} stage-A episodes: accuracy source {r['acc_source']:.3f} extended "
                f"{r['acc_extended']:.3f}; same commands {r['same_cmd']}, cues {r['same_cue']}, answers "
                f"{r['same_pred']}; max |logit diff| cmd {r['max_diff_cmd_logits']:.2e} answer "
                f"{r['max_diff_answer_logits']:.2e}")
        elif name == "oracle":
            say(f"  {len(r['rows'])} conditions: final answers differ from M3's runner in {r['mismatched']} episodes; "
                f"lowest accuracy {r['min_acc']:.3f}; a training batch of {r['batch_B']}: accuracy "
                f"{r['batch_acc']:.3f}, command agreement {r['batch_cmd_agree']:.3f}")
        elif name == "imitate":
            say("  " + "  ".join(f"{k} {v:.2e}" for k, v in r.items()))
        elif name == "grads":
            say(f"  every trained parameter has a gradient: {r['all_nonzero']} (frozen, without one: {r['frozen']} "
                f"{r['frozen_without_grad']}); new token columns "
                f"{np.round(r['new_token_columns'], 4).tolist()}; answer rows new {r['new_answer_rows']:.3g} "
                f"old {r['old_answer_rows']:.3g}")
        elif name == "overfit":
            for p in r["curve"][::5] + [r["curve"][-1]]:
                say(f"  step {p['step']:4d}  total {p['total']:.4f}  answer {p['answer']:.4f}  cmd {p['cmd']:.4f}  "
                    f"cue {p['cue']:.4f}  acc rooms {p['acc_rooms']:.3f}  A {p['acc_a']:.3f}")
        elif name == "start":
            for k, v in r.items():
                a = v["a"]
                say(f"  {k}: stage A min {min(a.values()):.3f} mean {np.mean(list(a.values())):.3f}; rooms per rule "
                    + "  ".join(f"{ru} {np.mean([x for kk, x in v['b'].items() if kk.startswith(ru)]):.3f}"
                                for ru in ROOM_RULES)
                    + "; left the room " + "  ".join(f"{ru} {x:.2f}" for ru, x in v["left"].items()))
        elif name == "timing":
            say(f"  {r['threads']} threads: {np.round(r['sec_per_step'], 2).tolist()} s/step")
        (run_dir / "results.json").write_text(json.dumps(res, default=jsonable))
        (run_dir / "report.txt").write_text("\n".join(lines) + "\n")
    say(f"done; run directory: {run_dir}")
    (run_dir / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
