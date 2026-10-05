"""No-training check of T1 variant 1 for a trained PFC (t1_cue), before any training: the bridge's LEC -> CA3
pattern completion is Vector-HaSH's cue recall on each placement, and the hand-set commands (HandsetT1Cue, as the
scripted policy t1_cue.ScriptedCue) reach the hand-set ceiling through the rollout a trained PFC uses.

Setting: t1_cue's world (= t1_rnn's: scaffold, vocabulary, room) and a test-like set of n_envs placements with
n_per_k queries per k (trial j in placement j mod n_envs), horizon T = k_max + 1. The scripted policy jumps at t = 1
with s~ in LEC, walks d for k steps, then stays; its answer is the matched filter on s_hat (full readback).

Construction checks (a failure is a bug):
    E1 bridge.HPCBatch.complete = EpisodeMemory.recall on each placement's own memory, for s~ = X, X with a fraction
       max(flip_fracs) of its signs flipped, and X projected on the top 128 principal directions: the same recalled
       address for every trial, and p_in = ReLU(W_ps s~) within tol
    E2 teacher actions, s~ = X at the jump: the bridge's address, s_hat and e equal HPCLoop's (Command(complete=True,
       lec=X), then the walk with LEC empty) at every step (<= tol); ca1_z equals ca1_tensor(ca1_output) (float32)
    E3 s~ = X, closed loop: the actions are the correct actions; the recall is right iff A is a fixed point of the
       scaffold (t1_goal_check C1; in the shipped configs every room position is one); every answer is right where
       the recall is right; teacher mode gives the same actions and answers
    E4 the same run: ||e||^2 / Ns at the jump is 0 (<= tol32) wherever the recall is right (CA1 compares s_hat = X
       with X)
    E5 cue noise f (every flip_fracs): the recalled address through the rollout equals EpisodeMemory.recall of the
       same flipped cue, and where the recall is right the jump's ||e||^2 / Ns equals 4 (flipped signs) / Ns
    E6 cut_complete (s~ in LEC, no completion): MEC stays at P through the jump, and the answer is the item at P + k d
       whenever P + k d is in the environment
    E7 cut_velocity: the answer is X wherever the recall is right (MEC stays at the recalled address A)
    E8 cut_content (LEC empty at the jump): the addresses equal cut_complete's at every step (no cue, no completion)

Reported, not checked:
    cue noise        recall and answer accuracy vs f (to compare with T0 / t1_goal_check), answers right although the
                     recall was wrong, how well the jump's ||e||^2 / Ns separates right from wrong recalls (AUC)
    content ceiling  s~ = B B^T X with B the top r_c principal directions of the vocabulary (the best a content channel
                     of rank r_c can do on average; a channel read from the RNN state has rank <= H): recall, answers,
                     ||s~ - X||^2 / Ns and the jump's ||e||^2 / Ns
    velocity noise   s~ = X: accuracy by k next to p_zero_displacement (recall is exact)
    cut_readback     the matched filter receives zeros: one constant answer

Random draws: the check set from the "test" stream (placements, then queries and current positions as
t1_cue.make_batch); one seed per cue-noise level and then one per velocity-noise level from the "check" stream.
"""

from __future__ import annotations

import numpy as np

from hpcpfc_lab.hpc.episode import scaffold_fixed_points
from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.interface import Command, HPCLoop
from hpcpfc_lab.pfc.bridge import HPCBatch, action_moves, ca1_tensor, ca1_z
from hpcpfc_lab.t1_cue import ScriptedCue, World, make_batch, rollout, summarize, trial_metrics
from hpcpfc_lab.t1_handset_check import p_zero_displacement
from hpcpfc_lab.t1_seek_check import vocab_basis
from hpcpfc_lab.t1_task import sample_placements

CHECK_DESC = {
    "E1": "bridge completion = EpisodeMemory.recall per placement (X, flipped X, rank-128 X): address, p_in",
    "E2": "teacher actions, s~ = X: bridge address, s_hat, e = HPCLoop (complete, then walk) at every step",
    "E3": "s~ = X, closed: actions = correct actions, recall right iff A is a fixed point, answer right then; teacher identical",
    "E4": "s~ = X: ||e||^2 / Ns at the jump = 0 where the recall is right",
    "E5": "cue noise: rollout recall = EpisodeMemory.recall; jump ||e||^2 / Ns = 4 flips / Ns when right",
    "E6": "cut_complete: MEC stays at P, answer = item at P + k d when in the environment",
    "E7": "cut_velocity: answer = X where the recall is right",
    "E8": "cut_content: addresses = cut_complete's at every step",
}


def check_batch(world: World):
    conf, cp = world.conf, world.conf.check
    rng = world.rng("test")
    pool = sample_placements(cp.n_envs, world.room.n_positions, conf.task.n_items, rng)
    return make_batch(world, conf.test_k, conf.t1.n_per_k, rng, pool, pick="cycle"), pool


def _memories(world: World, pool: np.ndarray) -> list:
    return [world.room.memory(world.vocab[:, items]) for items in pool]


def completion_check(world: World, batch, mems: list, cue: np.ndarray) -> tuple[bool, float, np.ndarray]:
    """E1 for one cue (Ns, n): (same addresses, max |p_in diff|, recalled flat addresses of the bridge)."""
    cp = world.conf.check
    n = len(batch)
    env_of = np.arange(n) % cp.n_envs
    hb = HPCBatch(world.room, world.vocab, batch.env_items, n_iter=world.conf.hpc.n_iter)
    hb.reset(batch.current)
    p_in = hb.place_from_lec(cue)
    flat = hb.complete(cue)
    same, dev = True, 0.0
    for e, mem in enumerate(mems):
        idx = np.flatnonzero(env_of == e)
        r = mem.recall(cue[:, idx], world.conf.hpc.n_iter)
        same &= bool(np.array_equal(r["flat"], flat[idx]))
        dev = max(dev, float(np.max(np.abs(r["p_in"] - p_in[:, idx]))))
    return same, dev, flat


def bridge_completion_walk_check(world: World, batch, mems: list) -> dict:
    """E2: teacher actions with s~ = X at the jump, LEC empty afterwards."""
    conf, cp = world.conf, world.conf.check
    T, n = conf.horizon, len(batch)
    env_of = np.arange(n) % cp.n_envs
    moves = action_moves(world.dim)
    X = world.vocab[:, batch.goal_item]
    hb = HPCBatch(world.room, world.vocab, batch.env_items, n_iter=conf.hpc.n_iter)
    outs = [hb.reset(batch.current)]
    addr = [hb.address()]
    hb.complete(X)
    o = hb.ca1_output(X)
    tensor_dev = float((ca1_z(o["s_hat"], batch.goal_pattern) - ca1_tensor(o["out"])).abs().max())
    outs.append(o)
    addr.append(hb.address())
    for t in range(1, T):
        outs.append(hb.step(batch.targets[t]))
        addr.append(hb.address())
    ok, dev = True, 0.0
    for e, mem in enumerate(mems):
        idx = np.flatnonzero(env_of == e)
        loop = HPCLoop(mem, n_iter=conf.hpc.n_iter)
        seq = [loop.reset(batch.current[idx])]
        seq.append(loop.step(Command(velocity=np.zeros((len(idx), world.dim), dtype=np.int64), lec=X[:, idx],
                                     complete=True)))
        ok &= bool(np.array_equal(loop.address(), addr[1][idx]))
        for t in range(1, T):
            seq.append(loop.step(Command(velocity=moves[batch.targets[t, idx]])))
            ok &= bool(np.array_equal(loop.address(), addr[t + 1][idx]))
        for t, o_ref in enumerate(seq):
            dev = max(dev, float(np.max(np.abs(o_ref["out"] - outs[t]["out"][:, idx]))))
    return {"E2": ok and dev <= cp.tol and tensor_dev <= 1e-6, "E2_dev": dev, "E2_tensor_dev": tensor_dev}


def _cond_row(world: World, batch, m: dict, q_noise: float | None = None) -> dict:
    s = summarize(world, batch, m, q_noise)
    keep = ("acc", "recall_ok", "recall_wrong_in_env", "recall_wrong_out_env", "addr_ok", "acc_given_recall_ok",
            "acc_given_recall_wrong", "right_despite_wrong_recall", "answer_is_final_item", "answer_is_goal",
            "answer_is_p_kd_item", "jump_e_mse_recall_ok", "jump_e_mse_recall_wrong",
            "auc_jump_e_detects_wrong_recall")
    row = {key: s["overall"].get(key) for key in keep}
    row["acc_by_k"] = [r["acc"] for r in s["by_k"]]
    if q_noise is not None:
        row["p_zero"] = [r["p_zero"] for r in s["by_k"]]
    return row


def cue_check(world: World) -> tuple[dict, dict]:
    """Run E1-E8 and the reported conditions for one world. Returns (summary, arrays)."""
    conf, cp = world.conf, world.conf.check
    batch, pool = check_batch(world)
    mems = _memories(world, pool)
    ns, n = world.vocab.shape[0], len(batch)
    q = batch.queries
    crng = world.rng("check")
    flip_seeds = crng.integers(0, 2**63 - 1, size=len(cp.flip_fracs))
    noise_seeds = crng.integers(0, 2**63 - 1, size=len(cp.velocity_q))
    X = world.vocab[:, batch.goal_item]
    basis = vocab_basis(world.vocab)
    checks, detail = {}, {}
    arrays = {"k": q.k, "goal_item": batch.goal_item, "answer_item": batch.answer_item}

    # E1: the bridge's completion against each placement's EpisodeMemory
    fmax = max(cp.flip_fracs) if cp.flip_fracs else 0.3
    flipped = np.where(np.random.default_rng(0).random(X.shape) < fmax, -X, X)
    B128 = basis[:, :min(128, basis.shape[1])]
    e1, dev1 = True, 0.0
    for cue in (X, flipped, B128 @ (B128.T @ X)):
        same, dev, _ = completion_check(world, batch, mems, cue)
        e1 &= same
        dev1 = max(dev1, dev)
    checks["E1"] = e1 and dev1 <= cp.tol
    detail["E1_dev"] = dev1

    # E2: the walk after the jump against HPCLoop
    r2 = bridge_completion_walk_check(world, batch, mems)
    checks["E2"] = r2["E2"]
    detail.update(E2_dev=r2["E2_dev"], E2_tensor_dev=r2["E2_tensor_dev"])

    def scripted(**kw):
        return ScriptedCue(world.vocab, world.dim, conf.k_scale, **kw)

    def run(pol, mode="closed", **kw):
        res = rollout(pol, world, batch, mode, record=True, **kw)
        return res, trial_metrics(world, batch, res)

    # E3, E4: exact cue
    res, m = run(scripted())
    res_t, m_t = run(scripted(), "teacher")
    fixed = scaffold_fixed_points(world.room.scaffold, world.room.grid.flatten(q.start))
    rec = m["recall_ok"]
    checks["E3"] = (bool(np.array_equal(res["actions"], batch.targets)) and bool(np.array_equal(rec, fixed))
                    and bool(m["correct"][rec].all()) and bool(np.array_equal(res_t["actions"], res["actions"]))
                    and bool(np.array_equal(m_t["answer"], m["answer"])))
    e4 = float(np.max(np.abs(m["jump_e_mse"][rec]))) if rec.any() else 0.0
    checks["E4"] = e4 <= cp.tol32
    detail["E4_max"] = e4
    detail["room_not_fixed_points"] = int(np.sum(~scaffold_fixed_points(world.room.scaffold, world.room.route_flat)))
    exact = _cond_row(world, batch, m)

    # E5 and reported: cue noise
    flips, e5, e5_dev = {}, True, 0.0
    env_of = np.arange(n) % cp.n_envs
    for f, s in zip(cp.flip_fracs, flip_seeds):
        _, m_f = run(scripted(), flip=f, flip_rng=np.random.default_rng(s))
        mask = np.random.default_rng(s).random((n, ns)) < f                     # the rollout's single draw
        cue = np.where(mask.T, -X, X)
        ref = np.empty(n, dtype=np.int64)
        for e, mem in enumerate(mems):
            idx = np.flatnonzero(env_of == e)
            ref[idx] = mem.recall(cue[:, idx], conf.hpc.n_iter)["flat"]
        e5 &= bool(np.array_equal(ref, m_f["recalled_flat"]))
        ok = m_f["recall_ok"]
        pred = 4.0 * mask.sum(axis=1) / ns
        if ok.any():
            e5_dev = max(e5_dev, float(np.max(np.abs(m_f["jump_e_mse"][ok] - pred[ok]))))
        flips[f"{f:g}"] = {"f": f, **_cond_row(world, batch, m_f)}
        arrays[f"flip/f{f:g}/recall_ok"] = ok
        arrays[f"flip/f{f:g}/correct"] = m_f["correct"]
        arrays[f"flip/f{f:g}/jump_e_mse"] = m_f["jump_e_mse"].astype(np.float32)
    checks["E5"] = e5 and e5_dev <= cp.tol32
    detail["E5_dev"] = e5_dev

    # E6, E8: no completion / no content
    res_nc, m_nc = run(scripted(), cut_complete=True)
    res_cc, m_cc = run(scripted(), cut_content=True)
    p_flat = world.room.grid.flatten(batch.current)
    in_env = m_nc["p_kd_item"] >= 0
    checks["E6"] = (bool(np.array_equal(res_nc["path_flat"][1], p_flat))
                    and bool(np.all(m_nc["answer"][in_env] == m_nc["p_kd_item"][in_env])))
    checks["E8"] = bool(np.array_equal(res_cc["path_flat"], res_nc["path_flat"]))

    # E7: no velocity
    _, m_cv = run(scripted(), cut_velocity=True)
    checks["E7"] = bool(np.all(m_cv["answer"][m_cv["recall_ok"]] == batch.goal_item[m_cv["recall_ok"]]))

    # reported: content ceiling (s~ = B B^T X)
    content = {}
    for rc in cp.content_ranks:
        B = basis[:, :rc]
        res_c, m_c = run(scripted(content="basis", basis=B))
        content[str(rc)] = {"rank": rc, "content_err": float(np.nanmean(res_c["content_err"][0])),
                            **_cond_row(world, batch, m_c)}
        arrays[f"content/c{rc}/recall_ok"] = m_c["recall_ok"]
        arrays[f"content/c{rc}/correct"] = m_c["correct"]

    # reported: velocity noise (exact cue)
    noise = {}
    for qn, s in zip(cp.velocity_q, noise_seeds):
        _, m_q = run(scripted(), noise=NoiseModel("velocity", qn), rng=np.random.default_rng(s))
        noise[f"{qn:g}"] = {"q": qn, **_cond_row(world, batch, m_q, qn)}

    # reported: cut readback
    _, m_rb = run(scripted(), cut_readback=True)
    cuts = {"cut_complete": _cond_row(world, batch, m_nc), "cut_content": _cond_row(world, batch, m_cc),
            "cut_velocity": _cond_row(world, batch, m_cv), "cut_readback": _cond_row(world, batch, m_rb)}
    cuts["cut_readback"]["n_distinct_answers"] = int(len(np.unique(m_rb["answer"])))

    summary = {"n_trials": n, "n_envs": cp.n_envs, "horizon": conf.horizon,
               "k_values": [int(k) for k in np.unique(q.k)], "checks": checks, "detail": detail, "exact": exact,
               "flip": flips, "content": content, "noise": noise, "cuts": cuts}
    return summary, arrays


def evaluate_checks(summary: dict) -> list[dict]:
    d = summary["detail"]
    details = {"E1": f"max |p_in diff| {d['E1_dev']:.2e}",
               "E2": f"max |diff| {d['E2_dev']:.2e}, torch {d['E2_tensor_dev']:.2e}",
               "E3": f"room positions that are not fixed points {d['room_not_fixed_points']}",
               "E4": f"max {d['E4_max']:.2e}", "E5": f"max |e2 - 4 flips / Ns| {d['E5_dev']:.2e}"}
    return [{"id": cid, "desc": desc, "passed": bool(summary["checks"][cid]), "detail": details.get(cid, "")}
            for cid, desc in CHECK_DESC.items()]
