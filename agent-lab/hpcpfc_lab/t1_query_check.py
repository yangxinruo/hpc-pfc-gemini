"""No-training checks of the I-query condition on T1's first form (t1_query): the memory stores and returns the same
episode as I-command's HPC, a hand-set query reaches the ceiling, and how much rank a hand-set query needs.

    Q1 memory      a one-hot read of slot i returns [g_i; s_i]: g_i = the grid code of route position i, s_i = the CA1
                   prediction s_hat of I-command's bridge at that address (pfc.bridge.HPCBatch); a soft read with
                   one-hot attention is the same read
    Q2 beta        the hand-set address query q = (beta / score_scale) [g_target / sqrt(M); 0] for every slot: argmax
                   right, attention on the target, and the answer of a matched filter on the soft read, against beta
                   (the target's score; slots sharing m of M modules score m / M beta)
    Q3 rank        hand-set rank-r queries B B^T g_target: which slots are the argmax of their own projected query, for
                   B = the cos / sin of the largest modules' phases ("fourier"), random orthonormal (n_random draws),
                   the keys' top-r right singular vectors ("pca"); with the attention on the target at scripted_beta
    Q4 scripted    ScriptedQuery (knows where it is from the address readback, shifts the address by d, counts k)
                   through t1_query.rollout: teacher, closed (soft, several beta), closed_hard, the cuts, and the
                   content-only memory (keys "item", the only content PFC has is the item it just read)
    Q5 new room    the scripted policy in a room of the same size elsewhere on the scaffold (check.new_room_lower)
    Q6 I-command   t1_rnn.ScriptedT1 through t1_rnn.rollout with the address readback (the matched control) on the same
                   trials, and with it cut (the scripted I-command policy does not need it)
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from hpcpfc_lab.hpc.routes import Box
from hpcpfc_lab.pfc.bridge import HPCBatch, Room
from hpcpfc_lab.pfc.query import QueryMemory, room_keys
from hpcpfc_lab.t1_query import ScriptedQuery, memory, rollout, summarize, trial_metrics, vocab_t
from hpcpfc_lab.t1_rnn import ScriptedT1, World, eval_batch
from hpcpfc_lab.t1_rnn import rollout as rnn_rollout
from hpcpfc_lab.t1_rnn import trial_metrics as rnn_trial_metrics
from hpcpfc_lab.t1_task import sample_placements


def memory_check(world: World, env_items: np.ndarray) -> dict:
    """Q1 on the check placements env_items (m, L)."""
    room, grid = world.room, world.room.grid
    m, L = env_items.shape
    mem = memory(world, env_items)
    hb = HPCBatch(room, world.vocab, env_items)
    keys = room_keys(room)
    err_g = err_s = err_soft = 0.0
    for i in range(L):
        g, s = mem.read_slots(np.full(m, i))
        ref = hb.reset(np.repeat(room.route[i:i + 1], m, axis=0))["s_hat"].T             # (m, Ns) float64
        err_g = max(err_g, float(np.max(np.abs(g.numpy() - keys[i]))))
        err_s = max(err_s, float(np.max(np.abs(s.numpy() - ref))))
        att = torch.zeros(m, L)
        att[:, i] = 1.0
        g2, s2 = mem.read(att)
        err_soft = max(err_soft, float(torch.max(torch.abs(g2 - g)).item()), float(torch.max(torch.abs(s2 - s)).item()))
    codes_ok = bool(np.array_equal(keys, grid.encode(room.route).T))
    return {"max_err_g": err_g, "max_err_s_vs_bridge": err_s, "max_err_soft_onehot": err_soft, "codes_ok": codes_ok,
            "n_slots": L, "n_envs": m}


def address_queries(world: World, targets: np.ndarray, beta: float, basis: np.ndarray | None = None) -> torch.Tensor:
    """q = (beta / score_scale) [B B^T g_target / sqrt(M); 0] for target slots (n,)."""
    g = room_keys(world.room)[targets]
    if basis is not None:
        g = g @ basis @ basis.T
    n_mod = len(world.room.grid.periods)
    q = torch.zeros(len(targets), world.n_grid + world.vocab.shape[0])
    q[:, :world.n_grid] = torch.from_numpy(g.astype(np.float32)) / n_mod**0.5
    return q * (beta / world.conf.query.score_scale)


def beta_check(world: World, env_items: np.ndarray, betas) -> list[dict]:
    """Q2: every slot of every check placement as the target of the full-rank address query."""
    m, L = env_items.shape
    targets = np.tile(np.arange(L), m)
    mem = memory(world, np.repeat(env_items, L, axis=0))
    item = mem.item_at(targets)
    out = []
    for beta in betas:
        sc = mem.scores(address_queries(world, targets, beta))
        att = torch.softmax(sc, dim=1)
        _, s = mem.read(att)
        ans = (s @ vocab_t(world)).argmax(dim=1).numpy()
        a_t = att[torch.arange(len(targets)), torch.from_numpy(targets)].numpy()
        out.append({"beta": float(beta), "argmax_ok": float(np.mean(sc.argmax(dim=1).numpy() == targets)),
                    "att_target_mean": float(a_t.mean()), "att_target_min": float(a_t.min()),
                    "answer_ok": float(np.mean(ans == item))})
    return out


def fourier_bases(world: World) -> list[tuple[int, np.ndarray]]:
    """Orthonormal bases of the cos / sin of the module phases (per axis), largest modules first: one basis per number
    of modules used, as (rank, B (n_grid, rank))."""
    grid = world.room.grid
    cols = []
    out = []
    order = np.argsort(grid.periods)[::-1]
    for mi in order:
        lam, off, size = grid.periods[mi], grid.offsets[mi], grid.module_sizes[mi]
        idx = np.arange(size)
        phases = [idx] if grid.dim == 1 else [idx // lam, idx % lam]
        for ph in phases:
            for f in (np.cos, np.sin):
                c = np.zeros(grid.n_grid)
                c[off:off + size] = f(2 * np.pi * ph / lam)
                cols.append(c)
        B = np.linalg.qr(np.stack(cols, axis=1))[0]
        out.append((B.shape[1], B))
    return out


def selectable(keys: np.ndarray, basis: np.ndarray, beta: float) -> dict:
    """Which keys (L, n_grid) are the argmax of their own rank-r query: scores beta / M (B^T g_i) . (B^T g_j)."""
    n_mod_norm = keys.sum(axis=1).mean()                        # M: one active cell per module
    kp = keys @ basis
    sc = beta * (kp @ kp.T) / n_mod_norm
    ok = sc.argmax(axis=1) == np.arange(len(keys))
    att = np.exp(sc - sc.max(axis=1, keepdims=True))
    att /= att.sum(axis=1, keepdims=True)
    return {"frac": float(ok.mean()), "att_target_mean": float(np.mean(np.diag(att)))}


def rank_check(world: World, ranks, n_random: int, beta: float, rng: np.random.Generator) -> dict:
    """Q3. The scores depend on the keys only (the item part of the query is 0), not on the placement."""
    keys = room_keys(world.room)
    n_grid = keys.shape[1]
    out = {"fourier": [], "random": [], "pca": []}
    for r, B in fourier_bases(world):
        out["fourier"].append({"rank": r, **selectable(keys, B, beta)})
    _, _, vt = np.linalg.svd(keys, full_matrices=False)
    for r in ranks:
        r = min(int(r), n_grid)
        draws = [selectable(keys, np.linalg.qr(rng.standard_normal((n_grid, r)))[0], beta) for _ in range(n_random)]
        out["random"].append({"rank": r, "frac": float(np.mean([d["frac"] for d in draws])),
                              "frac_sd": float(np.std([d["frac"] for d in draws])),
                              "att_target_mean": float(np.mean([d["att_target_mean"] for d in draws]))})
        out["pca"].append({"rank": r, **selectable(keys, vt[:r].T, beta)})
    return out


def _cond(world: World, batch, res) -> dict:
    m = trial_metrics(world, batch, res)
    s = summarize(world, batch, m)
    o = s["overall"]
    return {"acc": o["acc"], "addr_ok": o["addr_ok"], "answer_is_start_item": o["answer_is_start_item"],
            "att_final": o["att_final"], "acc_by_k": [r["acc"] for r in s["by_k"]]}


def scripted_check(world: World, batch, betas) -> dict:
    """Q4 on the check batch."""
    beta = world.conf.check.scripted_beta
    pol = ScriptedQuery(world, beta)
    out = {"k": [int(k) for k in np.unique(batch.queries.k)], "conditions": {}}
    conds = [("teacher", {"mode": "teacher"}), ("closed", {"mode": "closed"}),
             ("closed_hard", {"mode": "closed", "retrieval": "hard"}),
             ("cut_readback", {"mode": "closed", "cut_readback": True}),
             ("cut_address", {"mode": "closed", "cut_address": True}),
             ("cut_query", {"mode": "closed", "cut_query": True}),
             ("freeze_query", {"mode": "closed", "freeze_query": True})]
    mem = memory(world, batch.env_items)
    for name, kw in conds:
        out["conditions"][name] = _cond(world, batch, rollout(pol, world, batch, mem=mem, **kw))
    out["closed_by_beta"] = []
    for b in betas:
        res = rollout(ScriptedQuery(world, b), world, batch, "closed", mem=mem)
        out["closed_by_beta"].append({"beta": float(b), **_cond(world, batch, res)})
    q = world.conf.query
    item_mem = QueryMemory(world.room, vocab_t(world), batch.env_items, "item", q.score_scale)
    res = rollout(ScriptedQuery(world, beta, keys="item"), world, batch, "closed", mem=item_mem)
    out["conditions"]["keys_item"] = _cond(world, batch, res)
    for r, B in fourier_bases(world):
        res = rollout(ScriptedQuery(world, beta, basis=B), world, batch, "closed", mem=mem)
        out["conditions"][f"fourier_r{r}"] = _cond(world, batch, res)
    return out


def new_room_world(world: World, lower) -> World:
    """The same scaffold and vocabulary, a room of the same size with lower corner `lower` (route and place states
    rebuilt there)."""
    box = world.room.box
    lower = tuple(int(c) for c in lower)
    if len(lower) == 1 and box.dim == 2:
        lower = lower * 2
    room = Room.build(world.room.scaffold, Box(box.dim, box.size, lower), world.room.pinv_cutoff)
    return dataclasses.replace(world, room=room)


def icommand_check(world: World, batch) -> dict:
    """Q6: the scripted I-command policy with the address readback (and cut)."""
    pol = ScriptedT1(world.vocab, world.n_moves, world.conf.k_scale)
    out = {}
    for name, kw in (("closed", {}), ("cut_address", {"cut_address": True})):
        res = rnn_rollout(pol, world, batch, "closed", **kw)
        m = rnn_trial_metrics(world, batch, res)
        out[name] = {"acc": float(m["correct"].mean()), "addr_ok": float(m["addr_ok"].mean())}
    return out


def run_checks(world: World, log=print) -> dict:
    """All checks for one seed."""
    cc = world.conf.check
    rng = world.rng("check")
    env_items = sample_placements(cc.n_envs, world.room.n_positions, world.conf.task.n_items, rng)
    out = {"seed": world.seed, "dim": world.dim, "n_slots": world.room.n_positions, "n_grid": world.n_grid,
           "score_scale": world.conf.query.score_scale}
    out["memory"] = memory_check(world, env_items)
    log(f"Q1 memory: {out['memory']}")
    out["beta"] = beta_check(world, env_items, cc.betas)
    log("Q2 beta: " + "; ".join(f"beta {r['beta']:g}: argmax {r['argmax_ok']:.3f} att {r['att_target_mean']:.4f} "
                                f"(min {r['att_target_min']:.4f}) answer {r['answer_ok']:.3f}" for r in out["beta"]))
    out["rank"] = rank_check(world, cc.ranks, cc.n_random, cc.scripted_beta, rng)
    log("Q3 rank: fourier " + ", ".join(f"r{r['rank']} {r['frac']:.3f}" for r in out["rank"]["fourier"])
        + "; random " + ", ".join(f"r{r['rank']} {r['frac']:.3f}" for r in out["rank"]["random"])
        + "; pca " + ", ".join(f"r{r['rank']} {r['frac']:.3f}" for r in out["rank"]["pca"]))
    batch = eval_batch(world, "check", cc.n_envs, world.conf.test_k, cc.n_per_k)
    out["n_trials"] = len(batch)
    out["scripted"] = scripted_check(world, batch, cc.betas)
    log("Q4 scripted: " + "; ".join(f"{k} {v['acc']:.3f} (addr {v['addr_ok']:.3f}, start item "
                                    f"{v['answer_is_start_item']:.3f})" for k, v in out["scripted"]["conditions"].items()))
    log("Q4 closed by beta: " + "; ".join(f"beta {r['beta']:g} {r['acc']:.3f}" for r in out["scripted"]["closed_by_beta"]))
    w2 = new_room_world(world, cc.new_room_lower)
    b2 = eval_batch(w2, "check", cc.n_envs, world.conf.test_k, cc.n_per_k)
    res = rollout(ScriptedQuery(w2, cc.scripted_beta), w2, b2, "closed")
    out["new_room"] = {"lower": list(w2.room.box.lower), **_cond(w2, b2, res),
                       "same_relative_queries": bool(np.array_equal(b2.queries.start_idx, batch.queries.start_idx)
                                                     and np.array_equal(b2.queries.k, batch.queries.k))}
    log(f"Q5 new room {out['new_room']['lower']}: acc {out['new_room']['acc']:.3f} "
        f"(same relative queries: {out['new_room']['same_relative_queries']})")
    out["icommand"] = icommand_check(world, batch)
    log(f"Q6 I-command scripted with the address readback: {out['icommand']}")
    return out


def evaluate_checks(out: dict, tol32: float) -> dict[str, bool]:
    """Pass / fail of each check (one seed)."""
    c = out["scripted"]["conditions"]
    chance = 1.0 / out["n_slots"]
    return {
        "Q1 memory = bridge": out["memory"]["codes_ok"] and out["memory"]["max_err_g"] == 0.0
                              and out["memory"]["max_err_s_vs_bridge"] < tol32 and out["memory"]["max_err_soft_onehot"] < tol32,
        "Q2 full query selects every slot": all(r["argmax_ok"] == 1.0 for r in out["beta"]),
        "Q2 large beta: soft read answers right": out["beta"][-1]["answer_ok"] == 1.0,
        "Q3 fourier (all modules) selects every slot": out["rank"]["fourier"][-1]["frac"] == 1.0,
        "Q4 scripted teacher / closed / hard = 1": all(c[k]["acc"] == 1.0 for k in ("teacher", "closed", "closed_hard")),
        "Q4 freeze_query: answer = start item": c["freeze_query"]["answer_is_start_item"] == 1.0,
        "Q4 cut_readback / cut_query ~ chance": c["cut_readback"]["acc"] < 5 * chance + 0.02
                                               and c["cut_query"]["acc"] < 5 * chance + 0.02,
        "Q4 content-only keys: stays at the start": c["keys_item"]["answer_is_start_item"] == 1.0,
        "Q5 new room = 1": out["new_room"]["acc"] == 1.0,
        "Q6 I-command scripted with address readback = 1": out["icommand"]["closed"]["acc"] == 1.0
                                                           and out["icommand"]["cut_address"]["acc"] == 1.0,
    }
