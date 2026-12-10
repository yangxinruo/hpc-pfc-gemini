"""Build or replay the common V3.5 development pack. All evaluations run on CPU."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, replace
import json
from itertools import groupby, islice
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import torch

import hpcpfc_lab
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.paths import git_state, new_run_dir, write_run_meta
from hpcpfc_lab.tasks import route_context_train as ct, route_dual_train as dual
from hpcpfc_lab.tasks import v35_dev_questions as bank
from hpcpfc_lab.tasks.m2_train import load_params
from hpcpfc_lab.tasks.route_context_space import to_dual_token
from hpcpfc_lab.tasks.route_mixed import merge_routes
from hpcpfc_lab.tasks.route_rollout import rollout, score, RouteMixedOraclePFC


@contextmanager
def episode_noise(pfc, seeds, steps):
    """Use native CPU GRU Gaussian draws with an independent generator for each episode."""
    cfg = pfc.cfg
    sigma = cfg.noise_sigma
    draws = []
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        draws.append(torch.stack([torch.randn((cfg.n_z,), generator=gen, dtype=cfg.torch_dtype)
                                  for _ in range(steps)]))
    tape = iter(torch.stack(draws, dim=1))

    def add_noise(module, inputs, z):
        return z + sigma * next(tape)

    hook = pfc.gru.register_forward_hook(add_noise)
    pfc.cfg = replace(cfg, noise_sigma=0.0)
    try:
        yield
    finally:
        hook.remove()
        pfc.cfg = cfg


def reference(kind, run):
    meta = json.loads((run / "run_meta.json").read_text())
    raw, seed = json.loads(json.dumps(meta["config"])), meta["seed"]
    if kind == "scope":
        # The archived Step 2 run predates the change of preset default to prior.
        raw.setdefault("model", {}).setdefault("content_query_gain", "off")
        c = ct.load_context_train_config(raw)
        model = build_model(c.model, seed)
        pfc = ct.make_context_pfc(model, seed)
    else:
        c = dual.load_dual_train_config(raw)
        model = build_model(c.model, seed)
        pfc = dual.make_dual_pfc(model, c.route, seed)
    ck = run / "checkpoints/final.pt"
    load_params(ck, model, pfc)
    return model.eval(), pfc.eval(), c, dict(checkpoint=str(ck), sha256=bank.hash_file(ck),
                                             model_config=asdict(c.model), seed=seed,
                                             hpcpfc_lab_file=hpcpfc_lab.__file__,
                                             code_commit=git_state()["commit"])


def eligible(q, kind):
    if kind == "nine":
        return q["suite"] in ("single", "dual")
    return q["suite"] in ("paired", "ordinary_this") or (q["suite"] == "dual" and q["rule"] in ("B0", "B2"))


def read_prediction(g, tr, row, answer_step):
    if g.rule in ("A1", "A5"):
        ts = g.t_act + 1 + np.flatnonzero(tr.cmd[g.t_act:g.T-1, row] == JUMP)
        return tr.pred[ts, row].tolist()
    if answer_step < 0:
        return []
    if g.rule == "B1":
        return [int(tr.pred[answer_step, row]), int(tr.pred2[answer_step, row])]
    return [int(tr.pred[answer_step, row])]


def _bind_model_markers(g, model):
    """Keep frozen scene object embeddings [:n_items] and bind BEGIN/END/FLOOR markers [n_items:] to model.cortex.E.

    This is a no-op when the checkpoint shares the pack's marker rows (e.g., seed 0), while allowing non-zero seed
    checkpoints to be evaluated with their own trained BEGIN/END/FLOOR embeddings.
    """
    if g.E is None:
        return g
    E_new = g.E.copy()
    n_items = g.n_items
    markers = model.cortex.E[n_items:].detach().cpu().numpy()
    if E_new.shape[1] != n_items + markers.shape[0]:
        raise ValueError(
            f"Marker count mismatch: scene has {E_new.shape[1] - n_items}, model has {markers.shape[0]}"
        )
    E_new[:, n_items:] = markers
    if hasattr(g, "_E_tensor"):
        return replace(g, E=E_new, _E_tensor=None)
    return replace(g, E=E_new)


def run_pack(z, questions, kind, model, pfc, c, scripted=False, native=False, marker_source="pack"):
    if marker_source not in ("pack", "checkpoint"):
        raise ValueError(f"Unsupported marker_source: {marker_source!r}")
    groups = [bank.load_question(z, q) for q in questions]
    if marker_source == "checkpoint":
        groups = [_bind_model_markers(g, model) for g in groups]
    if kind == "nine":
        groups = [replace(g, token=to_dual_token(g.token)) for g in groups]
    mb = merge_routes(groups, token_dim=pfc.token_dim)
    record_pos = any(q["suite"] == "paired" and q["rule"] == "B2" for q in questions)
    with torch.no_grad():
        if scripted:
            controller = RouteMixedOraclePFC(model, mb, cp=c.controller)
            tr = rollout(model, controller, mb, labels=False, record_pos=record_pos)
        elif native:
            if mb.B != 1:
                raise ValueError("Native calibration requires one question")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(questions[0]["noise_seed"])
                tr = rollout(model, pfc, mb, labels=False, record_pos=record_pos)
        else:
            with episode_noise(pfc, [q["noise_seed"] for q in questions], mb.T):
                tr = rollout(model, pfc, mb, labels=False, record_pos=record_pos)
    sc = score(tr, mb)
    rows = []
    for j, (q, g) in enumerate(zip(questions, groups)):
        t = int(sc["answer_step"][j])
        pred = read_prediction(g, tr, j, t)
        correct = pred == q["answer"]
        if correct != bool(sc["episode_correct"][j]):
            raise RuntimeError(f"Strict scoring disagrees for {q['id']}")
        result = dict(id=q["id"], scene=q["scene"], suite=q["suite"], rule=q["rule"], L=q["L"],
                      pairing=q["pairing"], scope=q["scope"], prediction=pred, correct=correct,
                      answer_step=t, valid_answer=bool(pred) and all(x >= 0 for x in pred))
        if "site_class" in q:
            result["site_class"] = q["site_class"]
        if q["suite"] == "paired" and q["rule"] == "B2" and q["scope"] == "this":
            scene = bank.scene_record(g)
            distractor = bank.map_answer(scene, "any", g.prm)[0]
            pos = next(pos for path, objs in zip(scene["routes"], scene["items"])
                       for pos, obj in zip(path, objs) if obj == distractor)
            stop = tr.pos[t, j] if t >= 0 else None
            distance = float(np.linalg.norm(stop - g.prm.cells(pos))) if stop is not None else None
            result.update(reported_distractor=pred == [distractor], stop_xy=stop.tolist() if t >= 0 else None,
                          stopped_at_distractor=distance is not None and distance <= g.prm.read_radius)
        rows.append(result)
    return rows


def summarize(rows):
    cells, pairs = defaultdict(list), defaultdict(list)
    for r in rows:
        cell = f"{r['suite']}/{r['rule']}/{r['pairing']}/{r['scope']}/L{r['L']}"
        cells[cell].append(r)
        if r["suite"] == "paired":
            pairs[r["scene"]].append(r)
    out = {c: dict(n=len(rs), correct=sum(r["correct"] for r in rs),
                   no_valid_answer=sum(not r["valid_answer"] for r in rs)) for c, rs in cells.items()}
    for ab in pairs.values():
        if {r["scope"] for r in ab} != {"any", "this"} or len(ab) != 2:
            raise ValueError("Incomplete scope pair")
        r = next(r for r in ab if r["scope"] == "this")
        label = r.get("site_class", "conflict")
        for subgroup in ("all", label):
            key = f"paired/{r['rule']}/{subgroup}/both_correct/L{r['L']}"
            total = out.setdefault(key, dict(n=0, correct=0, this_no_valid=0, this_reported_distractor=0,
                                            this_stopped_at_distractor=0))
            total["n"] += 1
            total["correct"] += int(all(v["correct"] for v in ab))
            total["this_no_valid"] += int(not r["valid_answer"])
            total["this_reported_distractor"] += int(r.get("reported_distractor", False))
            total["this_stopped_at_distractor"] += int(r.get("stopped_at_distractor", False))
    return out


def read_key(path):
    manifest = json.loads((path/"manifest.json").read_text())
    for name, checksum in manifest["files"].items():
        if bank.hash_file(path/name) != checksum:
            raise ValueError(f"Pack digest mismatch: {name}")
    questions = [json.loads(line) for line in (path/"questions.jsonl").read_text().splitlines()]
    return manifest, questions


def rescore(args):
    """Score ID-keyed answers from any model, without deserializing its weights."""
    _, key = read_key(args.pack)
    selected = [q for q in key if eligible(q, args.kind)]
    predictions = {}
    for line in args.predictions.read_text().splitlines():
        r = json.loads(line)
        if r["id"] in predictions:
            raise ValueError(f"Duplicate prediction ID: {r['id']}")
        v = r["prediction"]
        if not isinstance(v, list) or not all(type(x) is int for x in v):
            raise ValueError(f"Expected an ordered list of integer answer IDs: {r['id']}")
        predictions[r["id"]] = v
    if set(predictions) != {q["id"] for q in selected}:
        raise ValueError("Missing or extra question IDs for the selected assessment")
    cells, pairs = defaultdict(list), defaultdict(list)
    for q in selected:
        ok = predictions[q["id"]] == q["answer"]
        cell = "/".join(str(q[k]) for k in ("suite", "rule", "pairing", "scope")) + f"/L{q['L']}"
        cells[cell].append(ok)
        if q["suite"] == "paired":
            pairs[q["scene"]].append((q, ok))
    for rs in pairs.values():
        q = rs[0][0]
        if len(rs) != 2 or {r["scope"] for r, _ in rs} != {"any","this"}:
            raise ValueError(f"Incomplete pair: {q['scene']}")
        cells[f"paired/{q['rule']}/all/both_correct/L{q['L']}"].append(all(ok for _, ok in rs))
    print(json.dumps({k: dict(correct=sum(v), n=len(v)) for k,v in cells.items()}, indent=2))


def evaluate(args):
    path = args.pack
    manifest, questions = read_key(path)
    selected = [q for q in questions if eligible(q, args.kind)]
    if args.scripted:
        selected = [q for q in selected if q["suite"] == "paired"]
    marker_source = getattr(args, "marker_source", "pack")
    model, pfc, c, ref = reference(args.kind, args.run)
    ref.update(pack_digest=bank.hash_file(path/"manifest.json"), kind=args.kind, scripted=args.scripted,
               marker_source=marker_source, torch=torch.__version__, protocol=manifest["version"],
               batch_size=args.batch)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp, ZipFile(path/"scenes.zip") as z:
        dest = Path(temp)/"result"
        dest.mkdir()
        rows = []
        calibrated = set()
        # Group like tasks together; an episode's independent noise stream is invariant to ordering.
        batches = (block for _, stream in groupby(selected, key=lambda q: (q["suite"], q["rule"], q["L"], q["pairing"]))
                   for block in iter(lambda: list(islice(stream, args.batch)), []))
        for block in batches:
            got = run_pack(z, block, args.kind, model, pfc, c, args.scripted, marker_source=marker_source)
            for j, q in enumerate(block):
                check = (q["suite"], q["rule"], q["pairing"], q["scope"])
                if not args.scripted and check not in calibrated:
                    alone = run_pack(z, [q], args.kind, model, pfc, c, native=True, marker_source=marker_source)[0]
                    if got[j] != alone:
                        raise RuntimeError(f"Native single-episode replay differs: {q['id']}")
                    calibrated.add(check)
            rows.extend(got)
        (dest/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        (dest/"scores.json").write_text(json.dumps(summarize(rows), indent=2)+"\n")
        ref.update(episodes=len(rows), checked_native=len(calibrated))
        (dest/"reference.json").write_text(json.dumps(ref, indent=2, default=str)+"\n")
        dest.rename(args.output)
    print(f"{len(rows)} predictions saved to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build")
    build.add_argument("--config", type=Path, default=Path("configs/v35/dual_9task_m4_light.json"))
    ev = sub.add_parser("evaluate")
    ev.add_argument("--pack", type=Path, required=True)
    ev.add_argument("--kind", choices=("nine", "scope"), required=True)
    ev.add_argument("--run", type=Path, required=True, help="Checkpoint run with run_meta.json and checkpoints/final.pt")
    ev.add_argument("--output", type=Path, required=True, help="New output directory under an existing parent")
    ev.add_argument("--batch", type=int, default=8)
    ev.add_argument("--scripted", action="store_true", help="Calibrate all paired questions with the scope oracle")
    ev.add_argument(
        "--marker-source",
        choices=("pack", "checkpoint"),
        default="pack",
        help="Marker embeddings for BEGIN/END/FLOOR: frozen pack rows ('pack', default) or model.cortex.E ('checkpoint')",
    )
    sc = sub.add_parser("score", help="Score a complete JSONL submission of {id, prediction} rows")
    sc.add_argument("--pack", type=Path, required=True)
    sc.add_argument("--kind", choices=("nine", "scope"), required=True)
    sc.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "build":
        c = dual.load_dual_train_config(args.config)
        model = build_model(c.model, 0)
        path = new_run_dir("v35_common_dev_v1")
        print(path, flush=True)
        write_run_meta(path, json.loads(args.config.read_text()), bank.SEED)
        manifest = bank.make_pack(path, c, model.cortex.E.detach().numpy())
        print(f"{manifest['scenes']} scenes; {manifest['questions']} questions", flush=True)
    elif args.action == "score":
        rescore(args)
    else:
        if args.batch < 1 or (args.scripted and args.kind != "scope"):
            parser.error("Use a positive batch size and --kind scope for --scripted")
        evaluate(args)


if __name__ == "__main__":
    main()
