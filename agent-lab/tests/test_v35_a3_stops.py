"""hpcpfc_lab.analysis.a3_stops on hand-built A3 episodes (no model)."""
import numpy as np

from hpcpfc_lab.analysis import a3_stops as a3
from hpcpfc_lab.model.mec import JUMP, STAY

BEGIN, END = 100, 101
MOVE = 0


def episode(steps, k, L=4, correct=False):
    """steps: list of (command, cue, answer). Route tokens BEGIN, 11..10+L, END."""
    toks = [BEGIN] + [10 + i for i in range(1, L + 1)] + [END]
    cmd = np.array([s[0] for s in steps])
    cue = np.array([s[1] for s in steps])
    pred = np.array([s[2] for s in steps])
    p = np.zeros((len(steps), 6), dtype=np.float32)
    p[np.arange(len(steps)), cmd] = 1.0
    z = np.zeros((len(steps), 4), dtype=np.float16)
    return dict(k=k, L=L, own=0, tokens=[toks], correct=correct, suite="dual",
                arr=dict(cmd=cmd, cue=cue, pred=pred, p_cmd=p, z=z))


def walk(n):
    return [(MOVE, 0, -1)] * n


def test_clean_stop_on_kth():
    steps = [(JUMP, BEGIN, -1)] + walk(2) + [(JUMP, 11, -1)] + walk(2) + [(JUMP, 12, -1), (STAY, 0, 12)]
    ep = episode(steps, k=2, correct=True)
    js = a3.jumps(ep)
    assert [j["cls"] for j in js] == ["start", "advance", "advance"]
    st = a3.stop(ep)
    assert st["kind"] == "correct" and st["idx"] == 2 and st["offset"] == 0 and st["steps_after_jump"] == 1
    dec = a3.decisions(ep)
    assert [(r["idx"], r["d"], r["stayed"]) for r in dec] == [(1, -1, False), (2, 0, True)]


def test_overshoot_to_end_and_double_jump():
    steps = ([(JUMP, BEGIN, -1)] + walk(1) + [(JUMP, 11, -1), (JUMP, 11, -1)] + walk(1)
             + [(JUMP, 12, -1)] + walk(1) + [(JUMP, END, -1), (STAY, 0, END)])
    ep = episode(steps, k=2, L=2)
    assert [j["cls"] for j in a3.jumps(ep)] == ["start", "advance", "double", "advance", "advance"]
    st = a3.stop(ep)
    assert st["kind"] == "end" and st["offset"] == 1 and st["extra_before"] == ["double"]
    assert st["n_jumps"] == 4


def test_under_mid_walk_and_no_stop():
    under = episode([(JUMP, BEGIN, -1)] + walk(1) + [(JUMP, 11, -1), (STAY, 0, 11)], k=2)
    assert a3.stop(under)["kind"] == "under" and a3.stop(under)["offset"] == -1
    mid = episode([(JUMP, BEGIN, -1)] + walk(1) + [(JUMP, 11, -1)] + walk(2) + [(STAY, 0, -1)], k=2)
    assert a3.stop(mid)["kind"] == "mid_walk"
    none = episode([(JUMP, BEGIN, -1)] + walk(3) + [(JUMP, 11, -1)] + walk(3), k=2)
    st = a3.stop(none)
    assert st["kind"] == "no_stop" and st["last_idx"] == 1


def test_step_targets_and_foreign_jump():
    steps = [(JUMP, BEGIN, -1)] + walk(1) + [(JUMP, 55, -1), (JUMP, 11, -1), (STAY, 0, 11)]
    ep = episode(steps, k=1, correct=True)
    assert [j["cls"] for j in a3.jumps(ep)] == ["start", "foreign", "advance"]
    tg = a3.step_targets(ep)
    assert tg["t"].tolist() == [1, 2, 3, 4]
    assert tg["idx"].tolist() == [0, 0, 0, 1]
    assert tg["n_jumps"].tolist() == [0, 0, 1, 2]
    assert tg["decision"].tolist() == [False, False, True, True]
