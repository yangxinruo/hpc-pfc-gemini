"""Train or evaluate a write-gated GRUPFC on the straight finite tape."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.m2_train import load_params, save_checkpoint
from hpcpfc_lab.tasks.route_write import TOKEN_DIM_WRITE
from hpcpfc_lab.tasks.v35_counter import (
    READOUTS, execute, query_input, score_execution, teacher_examples,
)


def init_model(cfg, checkpoint):
    spec = preset_config("v3.5", pfc_write=True, noise_sigma=cfg["train_sigma"])
    model = build_model(spec, cfg["model_seed"])
    pfc = GRUPFC(spec, model.cortex.E, TOKEN_DIM_WRITE, 0)
    model.exit1.requires_grad_(False)
    load_params(checkpoint, model, pfc)
    return model, pfc


def balanced_ce(logits, target, split):
    terms = [F.cross_entropy(logits[mask], target[mask]) for mask in (split, ~split) if mask.any()]
    return torch.stack(terms).mean()


def imitation_loss(model, pfc, examples, cfg):
    """BPTT through the native recurrent policy on cached teacher readouts and labels."""
    batch = len(examples)
    raw = pad_sequence([s for s, _ in examples])
    targets = pad_sequence([y for _, y in examples], padding_value=-1)
    ns = model.n_s
    fields = dict(zip(READOUTS, raw.split([ns, ns, model.cfg.d_r, 1, 1, 2, 2], dim=2), strict=True))
    inp = query_input(model, batch)
    st = SimpleNamespace(g=raw[0, :, :0], z=None)
    logits = []
    for t in range(len(raw)):
        for name, sequence in fields.items():
            signal = sequence[t]
            setattr(st, name, signal[:, 0] if name in ("n", "blank") else signal)
        out = pfc(st, inp)
        st.z = out.z
        logits.append((out.cmd_logits, out.w_logits, out.cue_logits, out.y))
    valid = targets[:, :, 0] >= 0
    cmd, gate, cue, y = (torch.stack(part)[valid] for part in zip(*logits))
    c, w, q, answer = targets[valid].unbind(1)
    halt = answer == model.cfg.n_items + 1
    return (balanced_ce(cmd, c, halt) + cfg["write_loss_weight"] * balanced_ce(gate, w, w.bool())
            + balanced_ce(cue, q, w.bool()) + balanced_ce(y, answer, halt))


def train(folder, model, pfc, cfg, resume):
    if cfg.get("ignore_exit1"):
        # Preserve all native inputs and outputs; remove only the GRU's dependence on r.
        begin_r = pfc.token_dim + 2 * model.cfg.d_read
        mask = torch.ones_like(pfc.gru.weight_ih)
        mask[:, begin_r:begin_r + model.cfg.d_r] = 0
        with torch.no_grad():
            pfc.gru.weight_ih.mul_(mask)
        pfc.gru.weight_ih.register_hook(lambda grad: grad * mask)
    examples = teacher_examples(model, cfg)
    rng = np.random.default_rng(cfg["train_seed"])
    torch.manual_seed(cfg["train_seed"])
    opt = torch.optim.Adam(pfc.parameters(), lr=cfg["lr"])
    latest = folder / "latest.pt"
    begin = 0
    if resume and latest.exists():
        ck = load_params(latest, model, pfc, opt)
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        begin = ck["step"]
    print(f"Teacher trajectories: {len(examples)}. Starting at update {begin}.", flush=True)
    for it in range(begin + 1, cfg["train_steps"] + 1):
        batch = [examples[i] for i in rng.integers(len(examples), size=cfg["batch"])]
        opt.zero_grad(set_to_none=True)
        loss = imitation_loss(model, pfc, batch, cfg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at update {it}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pfc.parameters(), cfg["grad_clip"])
        opt.step()
        if it == 1 or it % cfg["checkpoint_every"] == 0 or it == cfg["train_steps"]:
            print(f"update={it} loss={loss.item():.6f}", flush=True)
            save_checkpoint(latest, it, model, pfc, opt, rng, None)
    save_checkpoint(folder / "final.pt", cfg["train_steps"], model, pfc, opt, None, None)


def summarize(rows):
    firsts = [r["first"] for r in rows if r["first"] is not None]
    return dict(n=len(rows), terminal_ok=sum(r["terminal_ok"] for r in rows),
                full_ok=sum(r["full_ok"] for r in rows),
                first_increment_ok=(sum(r["checkpoint_ok"][0] for r in rows) if rows[0]["checkpoint_ok"] else None),
                tape_ok=sum(r["tape_ok"] for r in rows), halt_ok=sum(r["halt_ok"] for r in rows),
                expected_ticks=rows[0]["expected_ticks"], no_deviation=len(rows)-len(firsts),
                first_tick=dict(Counter(f["tick"] for f in firsts)),
                first_dx_from_lsb=dict(Counter(f["dx_from_lsb"] for f in firsts)))


def evaluate(folder, model, pfc, cfg):
    trials, summary = [], []
    origins = list(cfg["eval_origins"]) * cfg["trials_per_origin"]
    if set(map(tuple, origins)).intersection(map(tuple, cfg["train_origins"])):
        raise ValueError("test origins must be held out from counter training")
    pfc.eval()
    for sigma in cfg["sigmas"]:
        pfc.cfg = replace(pfc.cfg, noise_sigma=sigma)
        for start in cfg["starts"]:
            for no_write in (False, True):
                # Identical batch layout and Gaussian stream across starts, weights and lesions.
                torch.manual_seed(cfg["eval_seed"])
                run = execute(model, pfc, origins, start, cfg, no_write)
                rows = score_execution(run, start, cfg, model.cfg.n_items)
                info = dict(sigma=sigma, start=start, no_write=no_write)
                trials.extend({**info, "trial": i, **row} for i, row in enumerate(rows))
                cell = dict(**info, **summarize(rows))
                summary.append(cell)
                snapshots = run["snapshots"]
                ticks = sorted(snapshots)
                tapes = [snapshots[t][0] for t in ticks]
                heads = [snapshots[t][1] for t in ticks]
                np.savez_compressed(
                    folder / f"trace_sigma{sigma}_start{start}_off{int(no_write)}.npz",
                    trace=run["trace"], paths=run["paths"], checkpoint_ticks=np.asarray(ticks, dtype=int),
                    checkpoint_tapes=np.asarray(tapes, dtype=int).reshape(-1, *run["tape"].shape),
                    checkpoint_heads=np.asarray(heads, dtype=int).reshape(-1, *run["head"].shape),
                    final_tapes=run["tape"], final_heads=run["head"],
                )
                print(f"sigma={sigma} start={start} off={no_write} "
                      f"full={cell['full_ok']}/{len(rows)} terminal={cell['terminal_ok']} "
                      f"first_increment={cell['first_increment_ok']}", flush=True)
            (folder / "trials.json").write_text(json.dumps(trials))
            (folder / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v35/counter.json"))
    parser.add_argument("--run", type=Path, help="Resume an existing run using its recorded config")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.checkpoint.resolve()
    with source.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    if args.run is None:
        cfg = json.loads(args.config.read_text())
        folder = new_run_dir(f"v35_counter_{args.mode}")
        write_run_meta(folder, cfg, cfg["model_seed"], extra=dict(mode=args.mode, checkpoint=str(source),
                       checkpoint_sha256=fingerprint, torch_version=torch.__version__))
    else:
        folder = args.run
        meta = json.loads((folder / "run_meta.json").read_text())
        if meta["mode"] != args.mode or meta["checkpoint_sha256"] != fingerprint:
            raise ValueError("resume requires the original mode and source checkpoint")
        cfg = meta["config"]
    print(folder, flush=True)
    if args.detach:
        with (folder / "run.log").open("a") as log:
            worker = subprocess.Popen([sys.executable, "-m", "scripts.v35_counter_train", args.mode,
                                       "--checkpoint", str(source), "--run", str(folder)],
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
        print(f"worker={worker.pid}", flush=True)
        return
    model, pfc = init_model(cfg, source)
    if args.mode == "train":
        train(folder, model, pfc, cfg, args.run is not None)
    evaluate(folder, model, pfc, cfg)
    (folder / "complete.json").write_text(json.dumps({"mode": args.mode, "complete": True}))


if __name__ == "__main__":
    main()
