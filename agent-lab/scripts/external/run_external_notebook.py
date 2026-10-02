"""Execute a third-party notebook as-is and record the run.

The notebook in $HPC_PFC_EXTERNAL/<external>/ is only read, never modified.
An executed copy is built in memory from a JSON config:

- `cell_order`: which original cells to run, in which order (indices are
  0-based positions in the original notebook).
- `expected_errors`: {cell index: exception name}. These cells may raise that
  exception (e.g. a dataset that is not available); any other error stops the
  run.
- `source_replacements`: {cell index: [[old, new], ...]}. Literal text
  substitutions, each `old` must occur exactly once. Use only to flip switches
  the notebook itself documents; every substitution is recorded in run_meta.
- `dump_after`: {cell index: [variable names] or {saved name: expression}}.
  After that cell, the listed kernel variables (or expression values) are
  saved to `dumps/cellNN.npz` in the run directory.
- `env`: {name: value}. Environment variables set before the kernel starts
  (e.g. OPENBLAS_NUM_THREADS); recorded in run_meta with the other BLAS vars.

Files the notebook writes into the clone (it runs with the clone as working
directory, e.g. plt.savefig) are moved to `notebook_outputs/` in the run
directory afterwards. Do not run two notebooks that write files at the same
time: new files are attributed by comparing untracked files before and after.

Two kinds of cells are injected and marked with `"injected": true` metadata:
a setup cell (seeds numpy / random, checks the interpreter) and the dump cells.

Must be run with the external model's own interpreter, e.g. from agent-lab/:

    ~/Dev/external/vector_hash/.venv/bin/python scripts/external/run_external_notebook.py \
        --config configs/vhash_baseline/fig2.json --seed 0

Outputs go to $HPC_PFC_RUNS/lab/<YYYYMMDD-HHMMSS>_<tag>_seed<seed>/.
"""

import argparse
import base64
import copy
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

INJECTED_HEADER = "# [injected by agent-lab/scripts/external/run_external_notebook.py]\n"
BLAS_ENV_VARS = ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]


class Tee:
    """Mirror stdout into the run directory's run.log."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", buffering=1)

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def env_path(var, default):
    return Path(os.environ.get(var, default)).expanduser().resolve()


def git(args, cwd):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def repo_state(repo_dir):
    """Commit, branch, modified tracked files and untracked files of a git checkout."""
    lines = (git(["status", "--porcelain", "--untracked-files=normal"], repo_dir) or "").splitlines()
    return {
        "path": str(repo_dir),
        "commit": git(["rev-parse", "HEAD"], repo_dir),
        "branch": git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir),
        "modified": [l for l in lines if not l.startswith("??")],
        "untracked": [l[3:] for l in lines if l.startswith("??")],
    }


def setup_cell_source(seed, expected_prefix):
    return INJECTED_HEADER + "\n".join(
        [
            "import sys, random, platform",
            "import numpy",
            f"random.seed({seed})",
            f"numpy.random.seed({seed})",
            f"assert sys.prefix == {expected_prefix!r}, sys.prefix",
            "print('kernel python:', sys.executable, platform.python_version())",
            "print('numpy', numpy.__version__, '| seed', " + str(seed) + ")",
        ]
    )


def dump_cell_source(spec, out_file):
    """spec: list of variable names, or {saved name: expression evaluated in the kernel}."""
    exprs = spec if isinstance(spec, dict) else {n: n for n in spec}
    return INJECTED_HEADER + "\n".join(
        [
            "import numpy as _np_dump",
            f"_exprs = {exprs!r}",
            f"_np_dump.savez_compressed({str(out_file)!r}, "
            "**{k: _np_dump.asarray(eval(e, globals())) for k, e in _exprs.items()})",
            f"print('dumped', list(_exprs), 'to', {out_file.name!r})",
        ]
    )


def apply_replacements(source, replacements, cell_idx):
    for old, new in replacements:
        count = source.count(old)
        if count != 1:
            raise ValueError(f"cell {cell_idx}: {old!r} occurs {count} times, expected exactly 1")
        source = source.replace(old, new)
    return source


def build_notebook(original, cfg, seed, venv_prefix, dump_dir):
    nb = copy.deepcopy(original)
    cells = [nbformat.v4.new_code_cell(setup_cell_source(seed, venv_prefix), metadata={"injected": True})]
    replacements = cfg.get("source_replacements", {})
    expected_errors = cfg.get("expected_errors", {})
    dump_after = cfg.get("dump_after", {})
    for idx in cfg["cell_order"]:
        cell = copy.deepcopy(original.cells[idx])
        if cell.cell_type != "code":
            raise ValueError(f"cell {idx} is {cell.cell_type}, expected code")
        cell.outputs, cell.execution_count = [], None
        cell.metadata["source_cell"] = idx
        if str(idx) in replacements:
            cell.source = apply_replacements(cell.source, replacements[str(idx)], idx)
            cell.metadata["source_replaced"] = True
        if str(idx) in expected_errors:
            # nbclient does not stop on cells tagged `raises-exception`.
            cell.metadata.setdefault("tags", []).append("raises-exception")
        cells.append(cell)
        if str(idx) in dump_after:
            out_file = dump_dir / f"cell{idx:02d}.npz"
            cells.append(
                nbformat.v4.new_code_cell(
                    dump_cell_source(dump_after[str(idx)], out_file),
                    metadata={"injected": True, "dump_of_cell": idx},
                )
            )
    nb.cells = cells
    return nb


def error_of(cell):
    for out in cell.get("outputs", []):
        if out.get("output_type") == "error":
            return out.get("ename"), out.get("evalue")
    return None


def untracked_files(repo_dir):
    """Untracked files (one per line, directories expanded) in a git checkout, excluding .venv/."""
    # -z: no quoting of unusual paths; NUL-separated "XY path" records.
    out = git(["status", "--porcelain", "-z", "--untracked-files=all", "--", ".", ":(exclude).venv"], repo_dir) or ""
    return {rec[3:] for rec in out.split("\0") if rec.startswith("?? ")}


def move_new_outputs(model_dir, before, out_dir):
    """Move files the notebook wrote into the clone (e.g. plt.savefig) to out_dir; return their paths."""
    new = sorted(untracked_files(model_dir) - before)
    for rel in new:
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        (model_dir / rel).rename(dest)
    return new


def save_figures(nb, fig_dir):
    """Write every PNG output to fig_dir as cellNN_k.png (NN = original index)."""
    saved = []
    for cell in nb.cells:
        if "source_cell" not in cell.metadata:
            continue
        k = 0
        for out in cell.get("outputs", []):
            png = out.get("data", {}).get("image/png") if out.get("output_type") in ("display_data", "execute_result") else None
            if png:
                path = fig_dir / f"cell{cell.metadata['source_cell']:02d}_{k}.png"
                path.write_bytes(base64.b64decode(png))
                saved.append(path.name)
                k += 1
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--cell-timeout", type=int, default=None, help="seconds; overrides config")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    external_root = env_path("HPC_PFC_EXTERNAL", "~/Dev/external")
    runs_root = env_path("HPC_PFC_RUNS", "~/Dev/runs/hpc_pfc")
    model_dir = external_root / cfg["external"]
    venv_prefix = str(model_dir / ".venv")
    if sys.prefix != venv_prefix:
        sys.exit(f"run this with {venv_prefix}/bin/python (current prefix: {sys.prefix})")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = runs_root / "lab" / f"{stamp}_{cfg['tag']}_seed{args.seed}"
    dump_dir, fig_dir = run_dir / "dumps", run_dir / "figures"
    for d in (dump_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=False)
    sys.stdout = Tee(sys.stdout, run_dir / "run.log")
    print(f"run dir: {run_dir}", flush=True)

    repo_dir = Path(git(["rev-parse", "--show-toplevel"], Path(__file__).parent))
    repo = repo_state(repo_dir)
    # Untracked files count as uncommitted changes here: new scripts live there.
    dirty = bool(repo["modified"] or repo["untracked"])
    if dirty:
        (run_dir / "uncommitted.patch").write_text(git(["diff", "HEAD"], repo_dir) or "")
        print(f"WARNING: repo is dirty; untracked files are not in the patch: {repo['untracked']}", flush=True)
    external = repo_state(model_dir)
    # For the external clone only modified tracked files matter (.venv is untracked).
    external["code_modified"] = bool(external["modified"])
    if external["code_modified"]:
        print("WARNING: tracked files in the external clone are modified", flush=True)

    # Keep kernel-side caches out of the user's home directory.
    var_dir = model_dir / ".venv" / "var"
    for var, sub in (("MPLCONFIGDIR", "matplotlib"), ("IPYTHONDIR", "ipython"), ("JUPYTER_RUNTIME_DIR", "jupyter_runtime")):
        os.environ[var] = str(var_dir / sub)
        (var_dir / sub).mkdir(parents=True, exist_ok=True)
    for var, value in cfg.get("env", {}).items():
        os.environ[var] = str(value)

    original = nbformat.read(model_dir / cfg["notebook"], as_version=4)
    nb = build_notebook(original, cfg, args.seed, venv_prefix, dump_dir)
    timeout = args.cell_timeout or cfg.get("cell_timeout_s", 3600)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(model_dir)}},
        coalesce_streams=True,
        record_timing=True,
    )

    meta = {
        "status": "running",
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "command": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "seed": args.seed,
        "config_file": str(args.config),
        "config": cfg,
        "shared_task_version": None,
        "commit": repo["commit"],
        "branch": repo["branch"],
        "dirty": dirty,
        "repo": repo,
        "external": external,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "env": {k: os.environ.get(k) for k in BLAS_ENV_VARS + sorted(cfg.get("env", {}))},
        "pip_freeze": subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
        ).stdout.splitlines(),
        "cells": [],
    }
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    expected_errors = cfg.get("expected_errors", {})
    failure = None
    untracked_before = untracked_files(model_dir)
    with client.setup_kernel():
        for i, cell in enumerate(nb.cells):
            label = f"cell {cell.metadata['source_cell']:02d}" if "source_cell" in cell.metadata else (
                f"dump {cell.metadata['dump_of_cell']:02d}" if "dump_of_cell" in cell.metadata else "setup"
            )
            t0 = time.time()
            print(f"[{dt.datetime.now():%H:%M:%S}] {label} ...", flush=True)
            try:
                client.execute_cell(cell, i)
            except CellExecutionError as exc:
                failure = f"{label}: {exc.ename}: {exc.evalue}"
            elapsed = time.time() - t0
            err = error_of(cell)
            record = {"label": label, "seconds": round(elapsed, 1), "error": list(err) if err else None}
            if "source_cell" in cell.metadata and str(cell.metadata["source_cell"]) in expected_errors:
                want = expected_errors[str(cell.metadata["source_cell"])]
                record["expected_error"] = want
                if not err or err[0] != want:
                    failure = f"{label}: expected {want}, got {err}"
            meta["cells"].append(record)
            print(f"    {elapsed:7.1f}s  error={err}", flush=True)
            if failure:
                print(f"STOP: {failure}", flush=True)
                break

    nbformat.write(nb, run_dir / "executed.ipynb")
    meta["figures"] = save_figures(nb, fig_dir)
    meta["notebook_outputs"] = move_new_outputs(model_dir, untracked_before, run_dir / "notebook_outputs")
    if meta["notebook_outputs"]:
        print(f"moved files written into the clone to notebook_outputs/: {meta['notebook_outputs']}", flush=True)
    meta["external_modified_after"] = repo_state(model_dir)["modified"]
    if meta["external_modified_after"]:
        print(f"WARNING: tracked files in the clone changed: {meta['external_modified_after']}", flush=True)
    meta["dumps"] = sorted(p.name for p in dump_dir.iterdir())
    meta["status"] = "failed" if failure else "ok"
    meta["failure"] = failure
    meta["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"status: {meta['status']}  run dir: {run_dir}", flush=True)
    sys.exit(1 if failure else 0)


if __name__ == "__main__":
    main()
