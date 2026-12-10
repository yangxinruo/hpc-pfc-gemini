"""A3 (replay to the k-th landmark, stop, report) traces of a dual 9-task checkpoint, for the A3 diagnosis (no training).

Sources (--source):
  pack      the common development pack's A3 questions (--suites dual / single, L 4 / 8 / 12), replayed exactly as
            `scripts.v35_common_dev evaluate` does (per-question GRU noise tape, same blocks of 8). With the pack's
            ref-nine checkpoint the predictions are checked against ref-nine/predictions.jsonl.
  natural   fresh A3 batches from the checkpoint's own training distribution (train envs, train region, train items,
            its lengths, k ~ U(1, L), delays uniform; dual.draw_batch restricted to A3), global GRU noise. Used to fit
            the z readouts and as the "training distribution" error table.
  balanced  fresh dual A3 episodes with every (L, k) cell equally often (k = 1..L, delays cycled), for --split train
            (train envs / region) or test (unseen envs 16-31 in the test half-field: the development pack's split).
            The development pack is not touched.

Per episode it keeps the steps from t_act on (scripts.v35_replay_diag.episode_record: executed command / cue /
answer, controller labels and state for dual episodes, the run's training masks, MEC's position) plus the softmax of
PFC's command logits (p_cmd) and PFC's state z (float16). Writes a new run directory with the raw episodes (pickle)
and prints A3 accuracy by (suite, L) and by k. Analysis: scripts.v35_a3_analyze; figures: scripts.v35_a3_plot.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from dataclasses import replace
from itertools import groupby, islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

import hpcpfc_lab
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks import route_dual_train as dual
from hpcpfc_lab.tasks import route_rollout as rr
from hpcpfc_lab.tasks import v35_dev_questions as bank
from hpcpfc_lab.tasks.route_context import make_context_batch
from hpcpfc_lab.tasks.route_context_space import to_dual_token
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.seq import make_rng
from scripts.v35_common_dev import read_key, read_prediction, reference
from scripts.v35_replay_diag import DEFAULT_PACK, episode_record, run_traced, train_masks


def add_state(ep: dict, ro, col: int) -> None:
    """Add PFC's state z (float16) and the softmax of its command logits for the episode's own steps."""
    s = slice(ep["t_act"], ep["T"])
    ep["arr"]["z"] = ro.z[s, col].detach().float().cpu().numpy().astype(np.float16)
    ep["arr"]["p_cmd"] = torch.softmax(ro.cmd_logits[s, col].detach().float(), dim=-1).cpu().numpy().astype(np.float32)


def records(ro, mb, c, extra: list[dict]) -> list[dict]:
    """One episode record per episode of a traced rollout; extra[i] is merged into the i-th episode's record."""
    sc = rr.score(ro, mb)
    masks = train_masks(ro, mb, c.train)
    out, i = [], 0
    for gi, (g, sl) in enumerate(zip(mb.groups, mb.slices)):
        for j in range(g.B):
            ep = episode_record(ro, mb, masks, sc, gi, j, sl)
            add_state(ep, ro, sl.start + j)
            ep.update(extra[i])
            out.append(ep)
            i += 1
    return out


# ---- sources --------------------------------------------------------------------------------------------------------

def from_pack(args, model, pfc, c, check: bool) -> list[dict]:
    _, questions = read_key(args.pack)
    sel = [q for q in questions if q["suite"] in args.suites and q["rule"] == "A3" and q["L"] in args.lengths]
    ref = {}
    for line in (args.pack / "ref-nine/predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        ref[r["id"]] = r
    eps = []
    with ZipFile(args.pack / "scenes.zip") as z:
        # the same blocks as scripts.v35_replay_diag.trace_pack (suite, rule, L, pairing; 8 per block)
        blocks = (blk for _, stream in groupby(sel, key=lambda q: (q["suite"], q["rule"], q["L"], q["pairing"]))
                  for blk in iter(lambda: list(islice(stream, 8)), []))
        for blk in blocks:
            groups = [replace(g, token=to_dual_token(g.token)) for g in (bank.load_question(z, q) for q in blk)]
            mb = merge_routes(groups, token_dim=pfc.token_dim)
            ro = run_traced(model, pfc, c, mb, [q["noise_seed"] for q in blk])
            sc = rr.score(ro, mb)
            for q, g, sl in zip(blk, groups, mb.slices):
                pred = read_prediction(g, ro, sl.start, int(sc["answer_step"][sl.start]))
                if check and (pred != ref[q["id"]]["prediction"]
                              or bool(sc["episode_correct"][sl.start]) != ref[q["id"]]["correct"]):
                    raise RuntimeError(f"traced run differs from ref-nine for {q['id']}")
            extra = [dict(id=q["id"], scene=q["scene"], suite=q["suite"], delay=q["delay"], source="pack")
                     for q in blk]
            eps += records(ro, mb, c, extra)
            print(f"  pack {blk[0]['suite']} L{blk[0]['L']}: {len(eps)} episodes", flush=True)
    return eps


def from_natural(args, model, pfc, c) -> list[dict]:
    over = {} if args.a3_k_sampling is None else {"a3_k_sampling": args.a3_k_sampling}
    tp = replace(c.train, rules=("A3",), rule_weights=None, batch=args.batch, **over)
    ca = replace(c, train=tp)
    rng = make_rng(args.seed, 9, 35, 3)
    torch.manual_seed(args.seed)
    eps = []
    for b in range(args.batches):
        mb = dual.draw_batch(model, ca, rng)
        ro = run_traced(model, pfc, ca, mb, None)
        extra = []
        for gi, g in enumerate(mb.groups):
            extra += [dict(id=f"natural-b{b:03d}-g{gi:02d}-{j:03d}", suite="dual", delay=int(g.D), source="natural")
                      for j in range(g.B)]
        eps += records(ro, mb, c, extra)
        print(f"  natural batch {b + 1}/{args.batches}: {len(eps)} episodes", flush=True)
    return eps


def from_balanced(args, model, pfc, c) -> list[dict]:
    rng = make_rng(args.seed, 9, 35, 4 if args.split == "train" else 5)
    torch.manual_seed(args.seed)
    region, env_set = ("train", "train") if args.split == "train" else ("test", "test")
    E_np = model.cortex.E.detach().cpu().numpy()
    delays = dual.dual_rule_delays(c.route, c.space, "A3")
    cells = []                                  # (L, k, delay, n) groups
    for L in args.lengths:
        for k in range(1, L + 1):
            for di, delay in enumerate(delays):
                n = args.n_per_cell // len(delays) + (di < args.n_per_cell % len(delays))
                if n:
                    cells.append((L, k, delay, n))
    eps, chunk, size = [], [], 0
    for ci, cell in enumerate(cells):
        chunk.append(cell)
        size += cell[3]
        if size < args.batch and ci < len(cells) - 1:
            continue
        groups, extra = [], []
        for L, k, delay, n in chunk:
            g = make_context_batch("A3", L, delay, n, rng, model.cfg.n_items, c.route, c.context, region=region,
                                   items="train", env_set=env_set, scope="any", E=E_np, k_range=(k, k))
            groups.append(replace(g, token=to_dual_token(g.token)))
            extra += [dict(id=f"bal-{args.split}-L{L}-k{k}-D{delay}-{len(eps) + len(extra):05d}", suite="dual",
                           delay=delay, source=f"balanced_{args.split}") for _ in range(n)]
        mb = merge_routes(groups, E_np, token_dim=pfc.token_dim)
        ro = run_traced(model, pfc, c, mb, None)
        eps += records(ro, mb, c, extra)
        print(f"  balanced {args.split}: {len(eps)} episodes (last L {chunk[-1][0]}, k {chunk[-1][1]})", flush=True)
        chunk, size = [], 0
    return eps


# ---- summary --------------------------------------------------------------------------------------------------------

def print_accuracy(eps: list[dict]) -> None:
    by_l, by_k = defaultdict(list), defaultdict(list)
    for ep in eps:
        by_l[(ep["suite"], ep["L"])].append(ep["correct"])
        by_k[(ep["suite"], ep["k"])].append(ep["correct"])
    print("A3 correct by (suite, L):")
    for key in sorted(by_l):
        v = by_l[key]
        print(f"  {key}: {sum(v)}/{len(v)}")
    print("A3 correct by (suite, k):")
    for key in sorted(by_k):
        v = by_k[key]
        print(f"  {key}: {sum(v)}/{len(v)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run directory with run_meta.json and checkpoints/final.pt")
    ap.add_argument("--source", choices=("pack", "natural", "balanced"), required=True)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--suites", nargs="+", default=["dual", "single"])
    ap.add_argument("--lengths", nargs="+", type=int, default=None,
                    help="pack: 4 8 12 (default); balanced: required; natural: the config's lengths")
    ap.add_argument("--split", choices=("train", "test"), default="test", help="balanced only")
    ap.add_argument("--n-per-cell", type=int, default=24, help="balanced: episodes per (L, k)")
    ap.add_argument("--batches", type=int, default=10, help="natural: number of batches")
    ap.add_argument("--a3-k-sampling", default=None, choices=dual.A3_K_SAMPLINGS,
                    help="natural: override train.a3_k_sampling (default: the checkpoint's own), e.g. per_L to give "
                         "arms trained with different samplings the same questions")
    ap.add_argument("--batch", type=int, default=96, help="natural: batch size; balanced: episodes per rollout")
    ap.add_argument("--seed", type=int, default=0, help="task and GRU-noise seed of the fresh draws")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, pfc, c, ref = reference("nine", args.run)
    ref_ck = json.loads((args.pack / "ref-nine/reference.json").read_text())
    check = args.source == "pack" and ref["sha256"] == ref_ck["sha256"]
    if args.source == "pack" and args.lengths is None:
        args.lengths = [4, 8, 12]
    if args.source == "balanced" and not args.lengths:
        raise SystemExit("--lengths is required for --source balanced")
    tag = args.tag or f"v35_a3_trace_{args.source}" + (f"_{args.split}" if args.source == "balanced" else "")
    out = new_run_dir(tag)
    write_run_meta(out, {**vars(args), "pack": str(args.pack), "run": str(args.run)}, args.seed,
                   extra={"sys_executable": sys.executable, "hpcpfc_lab_file": hpcpfc_lab.__file__,
                          "torch": torch.__version__, "reference": ref, "checked_against_ref_nine": check,
                          "train_masks": dict(mask_early_jump=c.train.mask_early_jump,
                                              relabel_early_jump=c.train.relabel_early_jump,
                                              min_jump_blank=c.train.min_jump_blank,
                                              max_off_jump_run=c.train.max_off_jump_run),
                          "argv": sys.argv})
    print(out, flush=True)
    if args.source == "pack":
        eps = from_pack(args, model, pfc, c, check)
    elif args.source == "natural":
        eps = from_natural(args, model, pfc, c)
    else:
        eps = from_balanced(args, model, pfc, c)
    for ep in eps:
        ep["checkpoint_run"] = str(args.run)
    (out / "episodes.pkl").write_bytes(pickle.dumps(eps))
    print_accuracy(eps)
    print(f"wrote {len(eps)} episodes to {out / 'episodes.pkl'}")


if __name__ == "__main__":
    main()
