"""Locations outside the repository, run directories and run_meta.json.

Rules are in docs/project_structure.md (sections 1 and 6):
- third-party models live in $HPC_PFC_EXTERNAL, results in $HPC_PFC_RUNS;
  never hard-code these locations;
- every run gets $HPC_PFC_RUNS/<area>/<YYYYMMDD-HHMMSS>_<tag>/ with a
  run_meta.json, plus uncommitted.patch when the checkout is dirty.

scripts/external/ cannot import this package (they run in a third-party
model's own environment), so they repeat a small part of this logic.
"""

import datetime as dt
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

RUNS_ENV = "HPC_PFC_RUNS"
RUNS_DEFAULT = "~/Dev/runs/hpc_pfc"
EXTERNAL_ENV = "HPC_PFC_EXTERNAL"
EXTERNAL_DEFAULT = "~/Dev/external"
COMMIT_ENV = "HPC_PFC_COMMIT"      # the commit of a code snapshot without .git (e.g. Hoffman2's code/ area)
AREA = "lab"


def _env_path(var, default):
    return Path(os.environ.get(var) or default).expanduser()


def runs_root():
    """Root for all results: $HPC_PFC_RUNS, default ~/Dev/runs/hpc_pfc."""
    return _env_path(RUNS_ENV, RUNS_DEFAULT)


def external_root():
    """Root for third-party clones: $HPC_PFC_EXTERNAL, default ~/Dev/external."""
    return _env_path(EXTERNAL_ENV, EXTERNAL_DEFAULT)


def _git(args, cwd):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {out.stderr.strip()}")
    return out.stdout


def repo_root():
    """Top level of the checkout (main directory or worktree) this file is in."""
    return Path(_git(["rev-parse", "--show-toplevel"], Path(__file__).parent).strip())


def git_state(repo=None):
    """Commit, branch and dirtiness. Untracked files count as dirty (new code lives there).
    Outside a git checkout (a code snapshot made by `git archive`, e.g. on the cluster) the commit is
    $HPC_PFC_COMMIT, the branch "(snapshot)" and the code clean; without that variable it fails."""
    try:
        repo = Path(repo) if repo is not None else repo_root()
        lines = _git(["status", "--porcelain", "--untracked-files=normal"], repo).splitlines()
    except (RuntimeError, FileNotFoundError):
        commit = os.environ.get(COMMIT_ENV)
        if not commit:
            raise
        return {"commit": commit, "branch": "(snapshot)", "dirty": False, "modified": [], "untracked": []}
    modified = [l for l in lines if not l.startswith("??")]
    untracked = [l[3:] for l in lines if l.startswith("??")]
    return {
        "commit": _git(["rev-parse", "HEAD"], repo).strip(),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo).strip(),
        "dirty": bool(modified or untracked),
        "modified": modified,
        "untracked": untracked,
    }


def new_run_dir(tag, area=AREA, now=None):
    """Create and return $HPC_PFC_RUNS/<area>/<YYYYMMDD-HHMMSS>_<tag>/ (fails if it exists)."""
    stamp = (now or dt.datetime.now()).strftime("%Y%m%d-%H%M%S")
    run_dir = runs_root() / area / f"{stamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_run_meta(run_dir, config, seed, shared_task_version=None, extra=None, repo=None):
    """Write run_dir/run_meta.json (and uncommitted.patch if dirty); return the dict.

    `shared_task_version` is the version of the shared/ task used, or None if
    the run does not use a shared task.
    """
    run_dir = Path(run_dir)
    state = git_state(repo)
    meta = {
        "commit": state["commit"],
        "branch": state["branch"],
        "dirty": state["dirty"],
        "config": config,
        "seed": seed,
        "shared_task_version": shared_task_version,
        "command": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "git": {"modified": state["modified"], "untracked": state["untracked"]},
        **(extra or {}),
    }
    if state["dirty"]:
        # Untracked files are listed in run_meta but are not part of the patch.
        (run_dir / "uncommitted.patch").write_text(_git(["diff", "HEAD"], Path(repo) if repo is not None else repo_root()))
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta
