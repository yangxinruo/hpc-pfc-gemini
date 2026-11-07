"""Tests for hpcpfc_lab.paths. Git state is tested on a throwaway repository."""

import datetime as dt
import json
import subprocess
from pathlib import Path

import pytest

from hpcpfc_lab import paths


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=repo, check=True, capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    """A git repository with one committed file."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "lab/test")
    (repo / "a.txt").write_text("a\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "init")
    return repo


def test_roots_use_env(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_ENV, str(tmp_path / "runs"))
    monkeypatch.setenv(paths.EXTERNAL_ENV, str(tmp_path / "ext"))
    assert paths.runs_root() == tmp_path / "runs"
    assert paths.external_root() == tmp_path / "ext"


def test_roots_default_when_unset_or_empty(monkeypatch):
    monkeypatch.delenv(paths.RUNS_ENV, raising=False)
    monkeypatch.setenv(paths.EXTERNAL_ENV, "")
    assert paths.runs_root() == Path(paths.RUNS_DEFAULT).expanduser()
    assert paths.external_root() == Path(paths.EXTERNAL_DEFAULT).expanduser()


def test_repo_root_contains_agent_lab():
    assert (paths.repo_root() / "agent-lab" / "hpcpfc_lab" / "paths.py").is_file()


def test_new_run_dir_layout_and_no_overwrite(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_ENV, str(tmp_path))
    now = dt.datetime(2026, 10, 2, 4, 5, 6)
    run_dir = paths.new_run_dir("demo", now=now)
    assert run_dir == tmp_path / "lab" / "20261002-040506_demo"
    assert run_dir.is_dir()
    with pytest.raises(FileExistsError):
        paths.new_run_dir("demo", now=now)


def test_git_state_clean_then_dirty(repo):
    state = paths.git_state(repo)
    assert state["branch"] == "lab/test"
    assert len(state["commit"]) == 40
    assert state["dirty"] is False

    (repo / "new.py").write_text("x = 1\n")
    state = paths.git_state(repo)
    assert state["dirty"] is True
    assert state["untracked"] == ["new.py"]

    (repo / "a.txt").write_text("changed\n")
    assert paths.git_state(repo)["modified"] == [" M a.txt"]


def test_write_run_meta_clean(repo, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    meta = paths.write_run_meta(run_dir, config={"lr": 0.1}, seed=3, repo=repo)
    on_disk = json.loads((run_dir / "run_meta.json").read_text())
    assert on_disk == meta
    for key in ("commit", "branch", "dirty", "config", "seed", "shared_task_version", "command"):
        assert key in meta
    assert meta["config"] == {"lr": 0.1} and meta["seed"] == 3 and meta["dirty"] is False
    assert not (run_dir / "uncommitted.patch").exists()


def test_write_run_meta_dirty_writes_patch(repo, tmp_path):
    (repo / "a.txt").write_text("changed\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    meta = paths.write_run_meta(run_dir, config={}, seed=0, shared_task_version="T0-v1", repo=repo)
    assert meta["dirty"] is True
    assert meta["shared_task_version"] == "T0-v1"
    assert "+changed" in (run_dir / "uncommitted.patch").read_text()


def test_git_state_of_a_snapshot(tmp_path, monkeypatch):
    """A code snapshot without .git (the cluster's code/ area): the commit comes from $HPC_PFC_COMMIT."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.delenv(paths.COMMIT_ENV, raising=False)
    with pytest.raises(RuntimeError):
        paths.git_state(tmp_path)
    monkeypatch.setenv(paths.COMMIT_ENV, "abc123")
    st = paths.git_state(tmp_path)
    assert st["commit"] == "abc123" and st["branch"] == "(snapshot)" and not st["dirty"]
