"""No-training check that the HPC can be stepped for a torch PFC (pfc.bridge, t1_rnn.rollout) before
any training: the bridge must reproduce interface.HPCLoop on each placement's EpisodeMemory, and a
hand-written policy must reach the hand-set ceiling through the same rollout a trained PFC uses.

Setting: t1_rnn's world (scaffold, vocabulary, room) and a test-like set of n_envs placements with the
test queries (trial j in placement j mod n_envs), horizon T, correct actions d for k steps then stay.

Construction checks (a failure is a bug):
    B1 teacher actions: at every step the bridge's address equals HPCLoop's on the placement's
       EpisodeMemory (the reference built by EpisodeMemory.encode_walk)
    B2 at every step |s_hat(bridge) - s_hat(HPCLoop)| <= tol
    B3 after the last step, the address is the destination and s_hat is the destination's vocabulary
       item (<= tol); with the stay steps, the address does not change after step k
    B4 the tensor PFC receives equals the numpy CA1 output (float32 rounding, <= 1e-6)
    B5 HandsetT1 (full readback, candidates = the vocabulary) on HPCLoop's output answers every trial
    B6 ScriptedT1 through t1_rnn.rollout, closed loop: every action correct, every address and answer
       right; teacher mode gives the same answers
    B7 cut_readback: the scripted policy's answer is the same for every trial (it gets no information)
    B8 cut_velocity: the scripted policy answers the start's item for every trial
    B9 velocity noise, one placement, the same seed: the bridge with noise_on_stay equals HPCLoop at
       every step; without it (the default) the address does not move during the stay steps

Reported, not checked: the scripted policy's accuracy under velocity noise q next to the probability
that the extra moves of k noisy steps add up to zero (as t1_handset_check).
"""

from __future__ import annotations

import numpy as np

from hpcpfc_lab.hpc.pi_noise import NoiseModel
from hpcpfc_lab.interface import Command, HPCLoop, Readback
from hpcpfc_lab.pfc.bridge import HPCBatch, action_moves, ca1_tensor
from hpcpfc_lab.pfc.handset import HandsetT1
from hpcpfc_lab.t1_handset_check import p_zero_displacement
from hpcpfc_lab.t1_rnn import ScriptedT1, World, make_batch, rollout, trial_metrics
from hpcpfc_lab.t1_task import sample_placements

CHECK_DESC = {
    "B1": "teacher actions: bridge address = HPCLoop address at every step",
    "B2": "teacher actions: |s_hat bridge - s_hat HPCLoop| <= tol at every step",
    "B3": "final address = destination, s_hat = destination item; address fixed after step k",
    "B4": "tensor given to PFC = numpy CA1 output (float32)",
    "B5": "HandsetT1 (full, vocabulary candidates) on HPCLoop answers every trial",
    "B6": "ScriptedT1 closed loop: actions, addresses, answers all right; teacher answers identical",
    "B7": "cut_readback: one constant answer",
    "B8": "cut_velocity: answer = start item for every trial",
    "B9": "noise: bridge(noise_on_stay) = HPCLoop with the same seed; default: no drift on stay",
}


def bridge_check(world: World) -> tuple[dict, dict]:
    """Run B1-B9 for one world. Returns (summary, arrays)."""
    conf, room, cp = world.conf, world.room, world.conf.check
    T = conf.horizon
    rng = world.rng("test")
    pool = sample_placements(cp.n_envs, room.n_positions, conf.task.n_items, rng)
    batch = make_batch(world, conf.test_k, conf.t1.n_per_k, rng, pool, pick="cycle")
    n = len(batch)
    env_of = np.arange(n) % cp.n_envs
    moves = action_moves(world.dim)
    q = batch.queries
    dest_flat = room.grid.flatten(q.dest)

    # bridge, teacher actions, all placements in one batch
    hpc = HPCBatch(room, world.vocab, batch.env_items)
    out = hpc.reset(q.start)
    b_addr, b_shat = [hpc.address()], [out["s_hat"]]
    tensor_dev = float(np.max(np.abs(ca1_tensor(out["out"]).numpy() - out["out"].T)))
    for t in range(T):
        out = hpc.step(batch.targets[t])
        b_addr.append(hpc.address())
        b_shat.append(out["s_hat"])
        tensor_dev = max(tensor_dev, float(np.max(np.abs(ca1_tensor(out["out"]).numpy() - out["out"].T))))
    b_addr = np.stack(b_addr)

    # reference: HPCLoop on each placement's EpisodeMemory, its trials only
    addr_ok, shat_dev, handset_ok = True, 0.0, True
    for e in range(cp.n_envs):
        idx = np.flatnonzero(env_of == e)
        mem = room.memory(world.vocab[:, pool[e]])
        loop = HPCLoop(mem)
        o = loop.reset(q.start[idx])
        addr_ok &= bool(np.array_equal(loop.address(), b_addr[0, idx]))
        shat_dev = max(shat_dev, float(np.max(np.abs(o["s_hat"] - b_shat[0][:, idx]))))
        for t in range(T):
            o = loop.step(Command(velocity=moves[batch.targets[t, idx]]))
            addr_ok &= bool(np.array_equal(loop.address(), b_addr[t + 1, idx]))
            shat_dev = max(shat_dev, float(np.max(np.abs(o["s_hat"] - b_shat[t + 1][:, idx]))))
        ans = HandsetT1(Readback.full(), world.vocab).answer(o["out"])
        handset_ok &= bool(np.array_equal(ans, batch.answer_item[idx]))

    final_dev = float(np.max(np.abs(b_shat[-1] - world.vocab[:, batch.answer_item])))
    after_k = np.arange(T + 1)[:, None] >= q.k[None, :]                 # steps k..T of each trial
    b3 = bool(np.all(b_addr[after_k] == np.broadcast_to(dest_flat, (T + 1, n))[after_k]) and final_dev <= cp.tol)

    # scripted policy through the rollout
    pol = ScriptedT1(world.vocab, world.n_moves, conf.k_scale)
    rc = rollout(pol, world, batch, "closed")
    mc = trial_metrics(world, batch, rc)
    rt = rollout(pol, world, batch, "teacher")
    mt = trial_metrics(world, batch, rt)
    b6 = bool(np.array_equal(rc["actions"], batch.targets) and mc["addr_ok"].all() and mc["correct"].all()
              and np.array_equal(mt["answer"], mc["answer"]))
    mr = trial_metrics(world, batch, rollout(pol, world, batch, "closed", cut_readback=True))
    mv = trial_metrics(world, batch, rollout(pol, world, batch, "closed", cut_velocity=True))

    # noise: one placement, the same seed for the bridge and HPCLoop
    e0 = np.flatnonzero(env_of == 0)
    noise = NoiseModel("velocity", cp.noise_q)
    seed = int(world.rng("noise").integers(0, 2**63 - 1))
    loop = HPCLoop(room.memory(world.vocab[:, pool[0]]), noise, np.random.default_rng(seed))
    hb = HPCBatch(room, world.vocab, batch.env_items[e0], noise, np.random.default_rng(seed), noise_on_stay=True)
    hd = HPCBatch(room, world.vocab, batch.env_items[e0], noise, np.random.default_rng(seed))
    loop.reset(q.start[e0])
    hb.reset(q.start[e0])
    hd.reset(q.start[e0])
    same, stay_fixed = True, True
    for t in range(T):
        loop.step(Command(velocity=moves[batch.targets[t, e0]]))
        hb.step(batch.targets[t, e0])
        before = hd.address()
        hd.step(batch.targets[t, e0])
        same &= bool(np.array_equal(loop.address(), hb.address()))
        staying = t >= q.k[e0]
        stay_fixed &= bool(np.array_equal(hd.address()[staying], before[staying]))

    checks = {"B1": addr_ok, "B2": shat_dev <= cp.tol, "B3": b3, "B4": tensor_dev <= 1e-6, "B5": handset_ok,
              "B6": b6, "B7": bool(len(np.unique(mr["answer"])) == 1),
              "B8": bool(np.array_equal(mv["answer"], batch.start_item)), "B9": same and stay_fixed}
    detail = {"B2_shat_dev": shat_dev, "B3_final_dev": final_dev, "B4_tensor_dev": tensor_dev,
              "B7_acc": float(mr["correct"].mean()), "B8_acc": float(mv["correct"].mean()),
              "B9_same": same, "B9_stay_fixed": stay_fixed}

    # reported: scripted policy under velocity noise (closed loop)
    noise_rows = []
    seeds = world.rng("noise").integers(0, 2**63 - 1, size=len(conf.eval.velocity_q) + 1)[1:]
    for qn, s in zip(conf.eval.velocity_q, seeds):
        m = trial_metrics(world, batch, rollout(pol, world, batch, "closed", NoiseModel("velocity", qn),
                                                np.random.default_rng(s)))
        for k in np.unique(q.k):
            sel = q.k == k
            noise_rows.append({"q": qn, "k": int(k), "acc": float(m["correct"][sel].mean()),
                               "addr_ok": float(m["addr_ok"][sel].mean()),
                               "p_zero": p_zero_displacement(int(k), qn, world.dim)})
    summary = {"n_trials": n, "n_envs": cp.n_envs, "horizon": T, "checks": checks, "detail": detail,
               "scripted_noise": noise_rows, "chance": 1.0 / room.n_positions}
    arrays = {"k": q.k, "answer_item": batch.answer_item, "path_flat_teacher": b_addr}
    return summary, arrays


def evaluate_checks(summary: dict) -> list[dict]:
    d = summary["detail"]
    details = {"B2": f"max |diff| {d['B2_shat_dev']:.2e}", "B3": f"final s_hat vs item {d['B3_final_dev']:.2e}",
               "B4": f"max |diff| {d['B4_tensor_dev']:.2e}", "B7": f"accuracy {d['B7_acc']:.4f}",
               "B8": f"accuracy {d['B8_acc']:.4f}",
               "B9": f"same as HPCLoop {d['B9_same']}, fixed on stay {d['B9_stay_fixed']}"}
    return [{"id": cid, "desc": desc, "passed": bool(summary["checks"][cid]), "detail": details.get(cid, "")}
            for cid, desc in CHECK_DESC.items()]
