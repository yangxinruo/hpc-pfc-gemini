"""No-training check of T1 variant 2 for a trained PFC (t1_seek), before any training: the bridge carries the
content channel (LEC content as CA1's comparison target), and the hand-set rule (HandsetT1Seek, as the
scripted policy t1_seek.ScriptedSeek) reaches the hand-set ceiling through the rollout a trained PFC uses.

Setting: t1_seek's world (= t1_rnn's: scaffold, vocabulary, room) and a test-like set of n_envs placements
with n_per_k present-goal queries per k and n_per_k absent-goal queries (trial j in placement j mod n_envs),
horizon T. Readbacks: full and random V of each rank (interface.Readback.random). The scripted policy places
s~ = X in LEC from the first walk step on and stops at the first step t >= 1 whose mismatch estimate is
<= theta.

Construction checks (a failure is a bug):
    D1 teacher actions, x = X from step 1: the bridge's address, s_hat and e equal HPCLoop's (Command.lec = X)
       on each placement's EpisodeMemory at every step (<= tol)
    D2 the PFC's input built in torch, ca1_z(s_hat, X), equals ca1_tensor(HPCBatch.ca1_output(X)) (float32)
    D3 full readback, s~ = X, closed loop: every present-goal trial walks d exactly k steps and then stays
       (actions = the correct actions); teacher mode gives the same actions
    D4 the same run: no absent-goal trial ever stops
    D5 the same run: the full readback's estimate equals ||e||^2 / Ns of CA1 at every step (<= tol32)
    D6 every readback: s~ = 0 with the reference V^T [X; -X] gives the same estimates at every step t >= 1
       (<= tol32; the rule does not use t = 0, where x = 0 in both) and the same actions as s~ = X with the
       reference V^T [X; 0], i.e. a PFC that knows X gains nothing from the content
       channel when CA1's comparison and the readback are linear (construction)
    D7 full readback, s~ = X, cut_velocity: no trial stops (X is never at the start)
    D8 every readback, s~ = X: every present-goal trial stops at some step in [1, k] (never late: the estimate
       is exactly 0 at the target)

Reported, not checked:
    readback ranks   outcomes by k next to t1_goal_check.p_v2_right (q = 0, f = 0); false stops on absent goals
    content ceiling  full readback, s~ = B B^T X with B the top r_c principal directions of the vocabulary (the
                     best a content channel of rank r_c can do on average; K = 256 > H = 128 bounds a channel
                     read from the RNN state at rank 128): outcomes, and ||e||^2 / Ns at the target and at the
                     positions passed before it (teacher-forced walks)
    velocity noise   full readback, s~ = X: outcomes by k next to t1_goal_check.p_first_hit_at_k
    cuts             full readback: cut_readback (the estimate becomes ||r*||^2 / (2 Ns) = 0.5 <= theta: it stops
                     at step 1), cut_content (nothing in LEC while PFC's reference assumes s~ = X)

Random draws: the check set from the "test" stream (placements, then queries as t1_seek.make_batch); the
readback matrices (ranks in order) and then one seed per velocity-noise level from the "check" stream.
"""

from __future__ import annotations

import numpy as np

from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.interface import Command, HPCLoop, Readback
from hpcpfc_lab.pfc.bridge import HPCBatch, action_moves, ca1_tensor, ca1_z
from hpcpfc_lab.t1_goal_check import p_first_hit_at_k, p_v2_right
from hpcpfc_lab.t1_seek import (SEEK_OUTCOMES, ScriptedSeek, World, e_mse_at_target, make_batch, rollout,
                                summarize, trial_metrics)
from hpcpfc_lab.t1_task import sample_placements

CHECK_DESC = {
    "D1": "teacher actions, x = X: bridge address, s_hat, e = HPCLoop (Command.lec) at every step",
    "D2": "PFC input built in torch, ca1_z(s_hat, X) = ca1_tensor(ca1_output(X)) (float32)",
    "D3": "full, s~ = X, closed: present goals walk exactly k steps then stay; teacher actions identical",
    "D4": "full, s~ = X, closed: absent goals never stop",
    "D5": "full: estimate = ||e||^2 / Ns of CA1 at every step",
    "D6": "every readback: s~ = 0 with r* = V^T[X; -X] gives the estimates and actions of s~ = X (redundancy)",
    "D7": "full, cut_velocity: no trial stops",
    "D8": "every readback, s~ = X: present goals stop within [1, k] (never late)",
}


def vocab_basis(vocab: np.ndarray) -> np.ndarray:
    """Left singular vectors of the vocabulary (Ns, K), by decreasing singular value: the first r span the
    r-dimensional subspace that keeps most of the vocabulary's energy."""
    U, _, _ = np.linalg.svd(vocab, full_matrices=False)
    return U


def check_batch(world: World):
    conf, cp = world.conf, world.conf.check
    rng = world.rng("test")
    pool = sample_placements(cp.n_envs, world.room.n_positions, conf.task.n_items, rng)
    return make_batch(world, conf.test_k, conf.t1.n_per_k, rng, pool, pick="cycle", n_absent=conf.t1.n_per_k), pool


def bridge_lec_check(world: World, batch, pool: np.ndarray) -> dict:
    """D1, D2: teacher actions, nothing in LEC at t = 0, X from step 1 on."""
    conf, room, cp = world.conf, world.room, world.conf.check
    T, n = conf.horizon, len(batch)
    env_of = np.arange(n) % cp.n_envs
    moves = action_moves(world.dim)
    X = world.vocab[:, batch.goal_item]
    X_t = batch.goal_pattern
    hb = HPCBatch(room, world.vocab, batch.env_items)
    outs = [hb.reset(batch.queries.start)]
    addr = [hb.address()]
    tensor_dev = 0.0
    for t in range(T):
        o = hb.step(batch.targets[t], lec=X)
        outs.append(o)
        addr.append(hb.address())
        tensor_dev = max(tensor_dev, float((ca1_z(o["s_hat"], X_t) - ca1_tensor(o["out"])).abs().max()))
    ok, dev = True, 0.0
    for e in range(cp.n_envs):
        idx = np.flatnonzero(env_of == e)
        loop = HPCLoop(room.memory(world.vocab[:, pool[e]]))
        o = loop.reset(batch.queries.start[idx])
        ok &= bool(np.array_equal(loop.address(), addr[0][idx]))
        dev = max(dev, float(np.max(np.abs(o["out"] - outs[0]["out"][:, idx]))))
        for t in range(T):
            o = loop.step(Command(velocity=moves[batch.targets[t, idx]], lec=X[:, idx]))
            ok &= bool(np.array_equal(loop.address(), addr[t + 1][idx]))
            dev = max(dev, float(np.max(np.abs(o["out"] - outs[t + 1]["out"][:, idx]))))
    return {"D1": ok and dev <= cp.tol, "D2": tensor_dev <= 1e-6, "D1_dev": dev, "D2_dev": tensor_dev}


def _outcome_counts(m: dict, sel: np.ndarray) -> dict:
    return {o: float(np.mean(m["outcome"][sel] == i)) for i, o in enumerate(SEEK_OUTCOMES)}


def seek_check(world: World) -> tuple[dict, dict]:
    """Run D1-D8 and the reported conditions for one world. Returns (summary, arrays)."""
    conf, cp = world.conf, world.conf.check
    if conf.pfc.content_source != "state":
        raise ValueError("the check uses variant 2A's cue layout (pfc.content_source 'state')")
    batch, pool = check_batch(world)
    ns, n = world.vocab.shape[0], len(batch)
    q, pres = batch.queries, batch.present
    ks = np.unique(q.k[pres])
    crng = world.rng("check")
    readbacks = {"full": Readback.full()}
    readbacks.update({f"r{r}": Readback.random(ns, r, crng) for r in cp.ranks})
    noise_seeds = crng.integers(0, 2**63 - 1, size=len(cp.velocity_q))
    names = list(readbacks)
    checks = bridge_lec_check(world, batch, pool)
    detail = {"D1_dev": checks.pop("D1_dev"), "D2_dev": checks.pop("D2_dev")}
    arrays = {"k": q.k, "present": pres, "goal_item": batch.goal_item}

    def scripted(rb, **kw):
        return ScriptedSeek(world.vocab, world.n_moves, rb, cp.theta, **kw)

    def run(pol, mode="closed", **kw):
        res = rollout(pol, world, batch, mode, record=True, **kw)
        return res, trial_metrics(world, batch, res)

    def outcome_row(m, rank, pred=True):
        by_k = []
        for k in ks:
            sel = pres & (q.k == k)
            r = {"k": int(k), **_outcome_counts(m, sel)}
            by_k.append(r)
        row = {"present": _outcome_counts(m, pres), "absent": _outcome_counts(m, ~pres), "by_k": by_k}
        if pred:
            row["pred_right"] = p_v2_right(ks, rank, cp.theta, 0.0, ns)
        return row

    # readbacks: s~ = X (reference V^T[s~; 0]) and the redundancy check (s~ = 0, reference V^T[X; -X])
    by_readback = {}
    d6_dev, d6_same, d8 = 0.0, True, True
    for nm, rb in readbacks.items():
        pol = scripted(rb, content="goal", reference="content")
        res, m = run(pol)
        alt_pol = scripted(rb, content="none", reference="goal")
        res_alt, m_alt = run(alt_pol)
        same = bool(np.array_equal(res["actions"], res_alt["actions"]))
        d6_same &= same
        est = np.stack(pol.last_state["est_hist"])
        est_alt = np.stack(alt_pol.last_state["est_hist"])
        d6_dev = max(d6_dev, float(np.max(np.abs(est[1:] - est_alt[1:]))))      # t = 0 is not used (x = 0)
        stop = m["answer"]
        d8 &= bool(np.all((stop[pres] >= 1) & (stop[pres] <= q.k[pres])))
        by_readback[nm] = {"rank": rb.rank, **outcome_row(m, rb.rank)}
        arrays[f"readback/{nm}/answer"] = stop.astype(np.int16)
        arrays[f"readback/{nm}/outcome"] = m["outcome"].astype(np.int8)
        if nm == "full":
            full_res, full_m, full_pol = res, m, pol
    checks["D6"] = d6_same and d6_dev <= cp.tol32
    checks["D8"] = d8
    detail["D6_max_est_dev"] = d6_dev

    # D3-D5 on the full readback's run
    tgt = batch.targets
    checks["D3"] = bool(np.array_equal(full_res["actions"][:, pres], tgt[:, pres]))
    teacher_pol = scripted(readbacks["full"], content="goal", reference="content")
    res_t, _ = run(teacher_pol, "teacher")
    checks["D3"] &= bool(np.array_equal(res_t["actions"], full_res["actions"]))
    checks["D4"] = bool(np.all(full_m["answer"][~pres] == -1))
    est = np.stack(full_pol.last_state["est_hist"])                      # (T + 1, n)
    d5 = float(np.max(np.abs(est[1:] - full_res["e_mse"][1:])))
    checks["D5"] = d5 <= cp.tol32
    detail["D5_dev"] = d5
    arrays["full/est_teacher"] = np.stack(teacher_pol.last_state["est_hist"]).astype(np.float32)

    # D7: cut velocity
    _, m_cv = run(scripted(readbacks["full"], content="goal", reference="content"), cut_velocity=True)
    checks["D7"] = bool(np.all(m_cv["answer"] == -1))

    # reported: content ceiling (full readback, s~ = B B^T X)
    basis = vocab_basis(world.vocab)
    content = {}
    for rc in cp.content_ranks:
        B = basis[:, :rc]
        _, m_c = run(scripted(readbacks["full"], content="basis", basis=B, reference="content"))
        res_ct, _ = run(scripted(readbacks["full"], content="basis", basis=B, reference="content"), "teacher")
        content[str(rc)] = {"rank": rc, **outcome_row(m_c, None, pred=False),
                            "content_err": float(np.nanmean(res_ct["content_err"])),
                            "e_mse": e_mse_at_target(res_ct["e_mse"], batch)}
        arrays[f"content/c{rc}/outcome"] = m_c["outcome"].astype(np.int8)
        arrays[f"content/c{rc}/answer"] = m_c["answer"].astype(np.int16)

    # reported: velocity noise (full readback, s~ = X)
    noise = {}
    for qn, s in zip(cp.velocity_q, noise_seeds):
        _, m_q = run(scripted(readbacks["full"], content="goal", reference="content"),
                     noise=NoiseModel("velocity", qn), rng=np.random.default_rng(s))
        row = outcome_row(m_q, None, pred=False)
        row["pred_right"] = [p_first_hit_at_k(int(k), qn, world.dim) for k in ks]
        noise[f"{qn:g}"] = {"q": qn, **row}
        arrays[f"noise/q{qn:g}/outcome"] = m_q["outcome"].astype(np.int8)

    # reported: cuts
    cuts = {}
    for name, kw in (("cut_readback", {"cut_readback": True}), ("cut_content", {"cut_content": True}),
                     ("cut_velocity", {"cut_velocity": True})):
        _, m_x = run(scripted(readbacks["full"], content="goal", reference="content"), **kw)
        cuts[name] = outcome_row(m_x, None, pred=False)
        cuts[name]["answer_hist"] = {int(v): int(c) for v, c in zip(*np.unique(m_x["answer"], return_counts=True))}

    summary = {"n_trials": n, "n_present": int(pres.sum()), "n_absent": int((~pres).sum()), "n_envs": cp.n_envs,
               "horizon": conf.horizon, "theta": cp.theta, "k_values": [int(k) for k in ks], "readbacks": names,
               "checks": checks, "detail": detail, "by_readback": by_readback, "content": content,
               "noise": noise, "cuts": cuts, "full_e_mse": e_mse_at_target(full_res["e_mse"], batch)}
    return summary, arrays


def evaluate_checks(summary: dict) -> list[dict]:
    d = summary["detail"]
    details = {"D1": f"max |diff| {d['D1_dev']:.2e}", "D2": f"max |diff| {d['D2_dev']:.2e}",
               "D5": f"max |diff| {d['D5_dev']:.2e}", "D6": f"max |estimate diff| {d['D6_max_est_dev']:.2e}"}
    return [{"id": cid, "desc": desc, "passed": bool(summary["checks"][cid]), "detail": details.get(cid, "")}
            for cid, desc in CHECK_DESC.items()]
