"""Run a frozen CA1 capacity by load experiment and its matched pure recurrent control."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from hpcpfc_lab.paths import new_run_dir, runs_root, write_run_meta
from hpcpfc_lab.tasks.v35_capacity import RecallPolicy, bank, decoder, draw, make_model, nested_model
from hpcpfc_lab.tasks.v35_palindrome import evaluate_batch, plan, word
from scripts.v35_counter_train import init_model


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def episodes(cfg, folder, length):
    ep = draw(cfg, length, "test")
    path = folder / f"episodes_L{length}.npz"
    if not path.exists():
        np.savez_compressed(path, contexts=ep.contexts, values=ep.values, order=ep.order, sites=ep.sites)
    else:
        with np.load(path) as data:
            for key in data.files:
                np.testing.assert_array_equal(data[key], getattr(ep, key))
    return ep


def ceiling(cfg, folder):
    checks = []
    for copies in cfg["copies"]:
        model = make_model(cfg, copies)
        for length in cfg["test_lengths"]:
            ep = episodes(cfg, folder, length)
            events = bank(model, ep, cfg)
            pred = decoder(model, events).numpy()
            correct = pred == ep.target
            np.savez_compressed(folder / f"ceiling_R{copies}_L{length}.npz", pred=pred, keys=events.keys.numpy())
            checks.append(dict(copies=copies, length=length, strict=int(correct.all(1).sum()),
                               n=len(correct), mean_keys=float(events.keys.double().mean()),
                               symbol=float(correct.mean())))
        print("ceiling", copies, [r["strict"] for r in checks if r["copies"] == copies], flush=True)
    write_json(folder / "ceiling.json", checks)


def train_one(model, cfg, folder, cache, seed, arm):
    torch.manual_seed(seed)
    pure = arm == "pure"
    policy = RecallPolicy(model, cfg, pure=pure)
    path = folder / f"{arm}_{seed}.pt"
    opt = torch.optim.Adam(policy.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng([cfg["train_seed"], seed, 1])
    losses = []
    start = 0
    if path.exists():
        ck = torch.load(path, weights_only=False)
        policy.load_state_dict(ck["weights"])
        start = ck["update"]
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["sampling"]
        torch.set_rng_state(ck["noise"])
        losses = ck["losses"]
    policy.train()
    for update in range(start + 1, cfg["updates"] + 1):
        length = int(rng.choice(cfg["train_lengths"]))
        events, answers = cache[length]
        ix = rng.integers(len(answers), size=cfg["batch"])
        logits = policy(events.public[:, ix], None if pure else events.hpc[:, ix], cfg["train_noise"])
        loss = F.cross_entropy(logits.flatten(0, 1), answers[ix].T.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
        opt.step()
        if update % cfg["save_every"] == 0 or update == cfg["updates"]:
            losses.append([update, float(loss.detach())])
            tmp = path.with_suffix(".tmp")
            torch.save(dict(weights=policy.state_dict(), optimizer=opt.state_dict(), update=update,
                            sampling=rng.bit_generator.state, noise=torch.get_rng_state(), losses=losses,
                            arm=arm, seed=seed, width=policy.cell.hidden_size,
                            parameters=sum(p.numel() for p in policy.parameters())), tmp)
            tmp.replace(path)
            print(arm, seed, update, losses[-1][1], flush=True)


def train(cfg, folder, seeds):
    model = make_model(cfg, cfg["train_copies"])
    cache = {}
    for length in cfg["train_lengths"]:
        ep = draw(cfg, length, "train")
        cache[length] = (bank(model, ep, cfg), torch.as_tensor(ep.target))
    for seed in seeds:
        for arm in ("hpc", "pure"):
            train_one(model, cfg, folder, cache, seed, arm)


@torch.no_grad()
def evaluate(cfg, folder):
    model = make_model(cfg, cfg["train_copies"])
    policies = []
    hashes = {}
    for seed in cfg["model_seeds"]:
        for arm in ("hpc", "pure"):
            path = folder / f"{arm}_{seed}.pt"
            ck = torch.load(path, weights_only=False)
            if ck["update"] != cfg["updates"]:
                raise ValueError(f"Incomplete training: {path}")
            policy = RecallPolicy(model, cfg, pure=arm == "pure")
            policy.load_state_dict(ck["weights"])
            policy.requires_grad_(False).eval()
            policies.append((arm, seed, policy))
            hashes[path.name] = digest(path)
    for copies in cfg["copies"]:
        model = make_model(cfg, copies)
        for length in cfg["test_lengths"]:
            ep = episodes(cfg, folder, length)
            events = bank(model, ep, cfg)
            with np.load(folder / f"ceiling_R{copies}_L{length}.npz") as saved:
                np.testing.assert_array_equal(saved["pred"], decoder(model, events))
            output = {}
            for arm, seed, policy in policies:
                if arm == "pure" and copies != cfg["train_copies"]:
                    continue
                for sigma in cfg["test_noise"]:
                    torch.manual_seed(cfg["test_seed"] + length * 1000 + seed)
                    hpc = None if arm == "pure" else events.hpc
                    logits = policy(events.public, hpc, sigma)
                    output[f"{arm}_{seed}_{sigma}"] = logits.argmax(2).T.numpy()
            np.savez_compressed(folder / f"answers_R{copies}_L{length}.npz", **output)
        print("evaluated copies", copies, flush=True)
    if hashes != {k: digest(folder / k) for k in hashes}:
        raise RuntimeError("A checkpoint changed during evaluation")
    write_json(folder / "frozen_hashes.json", hashes)


@torch.no_grad()
def palindrome(cfg, folder):
    pal = cfg["palindrome"]
    checkpoint = runs_root() / "lab" / pal["checkpoint"]
    base, policy = init_model(dict(train_sigma=pal["sigma"], blank_strict=True, model_seed=0), checkpoint)
    policy.eval().requires_grad_(False)
    rows = []
    for copies in pal["copies"]:
        model = nested_model(base.cfg, 0, copies, contexts=1, block_size=8)
        model.exit1.load_state_dict(base.exit1.state_dict())
        for length in pal["lengths"]:
            rng = np.random.default_rng([cfg["test_seed"], length, 3])
            pos = [i for i in range(2**length) if word(i, length) == word(i, length)[::-1]]
            neg = [i for i in range(2**length) if i not in pos]
            n = pal["trials"]
            numbers = np.ravel(np.column_stack([rng.choice(pos, n//2), rng.choice(neg, n//2)]))
            origins = [pal["origins"][i] for i in rng.integers(len(pal["origins"]), size=n)]
            cap = max(len(plan(word(i, length), base.cfg.n_items, pal["gap"]).actions)
                      for i in range(2**length)) + 32
            for i in range(0, n, pal["batch"]):
                torch.manual_seed(cfg["test_seed"] + length * 1000 + i)
                end = i + pal["batch"]
                batch, _ = evaluate_batch(model, policy, origins[i:end], numbers[i:end], length, pal["gap"], cap)
                rows.extend(dict(copies=copies, trial=i+j, **row) for j, row in enumerate(batch))
            print("palindrome", copies, length, sum(r["strict"] for r in rows[-n:]), n, flush=True)
    write_json(folder / "palindrome.json", dict(source=str(checkpoint), sha256=digest(checkpoint), trials=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["ceiling", "train", "evaluate", "palindrome"])
    parser.add_argument("--config", type=Path, default=Path("configs/v35/paper_capacity.json"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.run is None:
        if args.mode != "ceiling":
            parser.error("Start a run with the ceiling mode")
        cfg = json.loads(args.config.read_text())
        folder = new_run_dir("v35_paper_capacity")
        write_run_meta(folder, cfg, cfg["train_seed"], extra=dict(torch_version=torch.__version__))
    else:
        folder = args.run.resolve()
        cfg = json.loads((folder / "run_meta.json").read_text())["config"]
    print(folder, flush=True)
    if args.seed is not None and (args.mode != "train" or args.seed not in cfg["model_seeds"]):
        parser.error("--seed selects one configured training replication")
    if args.detach:
        command = [sys.executable, "-m", "scripts.v35_paper_capacity", args.mode, "--run", str(folder)]
        if args.seed is not None:
            command.extend(["--seed", str(args.seed)])
        with (folder / f"{args.mode}_{args.seed or 'all'}.log").open("a") as log:
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        return
    if args.mode == "train":
        if not (folder / "ceiling.json").is_file():
            raise ValueError("Run the untrained memory check before training")
        train(cfg, folder, [args.seed] if args.seed is not None else cfg["model_seeds"])
    else:
        {"ceiling": ceiling, "evaluate": evaluate, "palindrome": palindrome}[args.mode](cfg, folder)


if __name__ == "__main__":
    main()
