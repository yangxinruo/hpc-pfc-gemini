"""v3.5-M0 no-training feasibility checks (model spec v3.5 section 8.1, plus cleanup ablation).

Checks implemented (all run through the repo's complete step() or memory modules, 3 seeds):
    A   v3.4 vs v3.4+RLS (R=1 and R=8, context off, cleanup off): step-by-step output parity
    B   RLS writes (create / skip / overwrite / 400 random rewrites) and dual form vs dense pinv
        (also comparing rls_ridge = 1e-10 vs 1e-6)
    C   Synthetic 2-environment closed-loop episode (separation, carryover, novel env C, overwrite,
        400 rewrites in B then return to A) + Supplementary Control 1 (full 103-item cleanup vs
        seen-items-only cleanup vs cleanup off) + v3.4 / delta+gain controls
    D   Key novelty nu distribution: position jitter (0..0.5 cells), post-jump offset, 1-2 cell shift,
        vs same-landmark cross-environment across m_e in {0.3, 0.5, 0.7, 1.0} (for tau_nu = 0.1 & 0.2)
    F   Content-based jumps with gains: m_e in {0.5, 0.7, 1.0} x R in {1, 8, 32} x {1 env, 2 envs} x
        jump_decode in {"centres", "stored_rls", "gain_corrected"}
    G   Noise robustness under 2-env storage: position jitter, 20% independent gain noise, and three
        forms of global gain drift (additive baseline, contrast/exponent shift, cross-env drift)
    K   Two small Turing machines (8-bit counter with 255 rewrites, palindromes L = 4, 8, 12, 16)
        with scripted write gate, logging overwrite novelty nu
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import ModelConfig, preset_config
from hpcpfc_lab.model.mec import JUMP, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import IdlePFC, PFCOut, onehot_logits
from hpcpfc_lab.model.step import HPCModel, State, StepInput, step
from hpcpfc_lab.model.v2_m0_check import refine_position
from hpcpfc_lab.model.v3_m0_check import V3M0Params, codes_at, site_positions
from hpcpfc_lab.model.v3_m0_step_check import (
    ScriptPFC,
    command,
    counter_machine,
    decode_pos,
    layout_places,
    palindrome_machine,
    place,
    random_route,
    snake_order,
    tape_path,
)

ALL_CHECKS = ("A", "B", "D", "F", "G", "C", "K")


@dataclass(frozen=True)
class V35M0Params:
    """Sizes and sweep grids for the v3.5-M0 checks."""

    seeds: tuple = (0, 1, 2)
    m_e_sweep: tuple = (0.3, 0.5, 0.7, 1.0)
    jump_m_e: tuple = (0.5, 0.7, 1.0)
    jump_R: tuple = (1, 8, 32)
    jump_M: int = 24
    write_len: int = 20
    write_random: int = 400
    context_L: int = 12
    context_rewrites_B: int = 400
    noise_trials: int = 10
    noise_jitter: tuple = (0.1, 0.25, 0.5)
    tm_bits: int = 8
    tm_lengths: tuple = (4, 8, 12, 16)
    tm_strings: int = 200

    @classmethod
    def from_dict(cls, d: dict) -> V35M0Params:
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if not k.startswith("_")}
        return cls(**kw)


# --- shared helpers ---------------------------------------------------------------------------------------------------

def _cos_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return (a * b).sum(axis=-1) / (na * nb + 1e-12)


def _two_item_share(x_hat: torch.Tensor, e_own: torch.Tensor, e_oth: torch.Tensor) -> np.ndarray:
    """Exact 2x2 least-squares ratio |alpha_oth / alpha_own| when projecting x_hat onto span(e_own, e_oth),
    removing the +-1/sqrt(N_s) random inner product between e_own and e_oth (matches spec 2.6.6)."""
    d_own = (x_hat * e_own).sum(dim=-1).numpy()
    d_oth = (x_hat * e_oth).sum(dim=-1).numpy()
    c = (e_own * e_oth).sum(dim=-1).numpy()
    denom = np.maximum(1.0 - c * c, 1e-12)
    alpha_own = (d_own - c * d_oth) / denom
    alpha_oth = (d_oth - c * d_own) / denom
    return np.abs(alpha_oth) / (np.abs(alpha_own) + 1e-12)


def _a0_strict(s: np.ndarray) -> np.ndarray:
    """Candidate strict blank signal (spec 2.7 / 5.6): 1 - sigmoid(50 * (s - 0.95))."""
    z = np.clip(50.0 * (s - 0.95), -60.0, 60.0)
    return 1.0 - 1.0 / (1.0 + np.exp(-z))


def _visit_env(model: HPCModel, st: State, pos, obs=-1, write: bool = True, env: int = 0,
               cleanup_mask: torch.Tensor | None = None, gain_mult: torch.Tensor | None = None):
    """Carry to pos (B, 2) and take one STAY step in environment `env`."""
    st = place(model, st, pos)
    B = st.g.shape[0]
    obs_t = torch.as_tensor(np.broadcast_to(np.asarray(obs), (B,)).copy(), dtype=torch.long)
    inp = StepInput.make(0, B, obs=obs_t, move=STAY, write=write, env=env)
    if cleanup_mask is not None or gain_mult is not None:
        inp = dataclasses.replace(inp, cleanup_mask=cleanup_mask, gain_mult=gain_mult)
    return step(model, IdlePFC(B, model.cortex.n_vocab, model.cfg.torch_dtype), st, inp)


def _study_route_env(model: HPCModel, v3: V3M0Params, route: np.ndarray, items: np.ndarray,
                     st: State | None = None, env: int = 0) -> State:
    """Walk a single route (L, 2) of site indices in environment `env` with real unit moves."""
    pos = v3.site_origin + v3.site_gap * route
    if st is None:
        st = model.init_state(pos[0:1], env=torch.tensor([env]))
    else:
        st = place(model, st, pos[0:1])
    idle = IdlePFC(1, model.cortex.n_vocab, model.cfg.torch_dtype)
    none = torch.tensor([-1], dtype=torch.long)
    st, _ = step(model, idle, st, StepInput.make(0, 1, obs=int(items[0]), move=STAY, write=True, env=env))
    for l in range(1, len(route)):
        mv = move_index(route[l] - route[l - 1])
        for k in range(v3.site_gap):
            obs = int(items[l]) if k == v3.site_gap - 1 else -1
            st, _ = step(model, idle, st, StepInput.make(0, 1, obs=obs, move=mv, write=True, env=env))
    return st


def _read_at_env(model: HPCModel, st: State, pos: np.ndarray, env: int = 0,
                 cue_items: np.ndarray | None = None, cleanup_mask: torch.Tensor | None = None,
                 gain_mult: torch.Tensor | None = None) -> dict:
    """Read memory at positions `pos` (N, 2) in environment `env` without moving or writing."""
    N = len(pos)
    _, h = codes_at(model, pos)
    env_t = torch.full((N,), int(env), dtype=torch.long)
    a = model.ca1_activity(h, env_t, gain_mult)
    mem = st.mem.expand(N)
    x_cue = model.cortex.E[torch.as_tensor(cue_items, dtype=torch.long)] if cue_items is not None else torch.zeros(
        N, model.n_s, dtype=h.dtype)
    rd = mem.read(a, x_cue)
    x_rec, n = model._apply_cleanup(rd, x_cue, None, cleanup_mask)
    nu = mem.novelty(a) if model.cfg.field_write == "rls" else None
    return {"x_hat": rd.x_hat, "s": rd.s, "b": rd.b, "x_rec": x_rec, "blank": rd.blank,
            "n": n, "v_in": rd.v_in, "v_out": rd.v_out, "nu": nu}


# --- Check A: RLS (R=1 and R=8, no gain, no cleanup) vs v3.4 delta ----------------------------------------------------

@torch.no_grad()
def check_A(seed: int, v3: V3M0Params) -> dict:
    """Compare v3.4 (delta) step-by-step against v3.4+RLS (R=1) and v3.4+RLS (R=8, context off, cleanup off)."""
    rng = np.random.default_rng([seed, 35, 1])
    route = random_route(rng, 10, v3.n_sites)
    items = rng.permutation(100)[:10]
    m_ref = build_model(preset_config("v3.4"), seed)
    arms = {
        "rls_R1": build_model(preset_config("v3.4", field_write="rls"), seed),
        "rls_R8_off": build_model(preset_config("v3.4", field_write="rls", ca1_copies=8), seed),
    }

    # Build a fixed sequence of study moves + query jumps/walks + post-jump PFC overwrite
    pos = v3.site_origin + v3.site_gap * route
    query_cmds = []
    # Jump to 4 landmarks, walk 2 steps after each, then jump to landmark 3 and overwrite it via PFC write gate
    for idx in (0, 3, 6, 9):
        query_cmds.append((JUMP, int(items[idx]), 0))
        query_cmds.append((move_index((1, 0)), int(items[idx]), 0))
        query_cmds.append((move_index((-1, 0)), int(items[idx]), 0))
    # Post-jump overwrite step with a fresh unused item (spec 8.1 check A allows up to 1e-3 diff here and after)
    new_item = int(np.setdiff1d(np.arange(100), items)[0])
    post_ow_start = len(query_cmds)
    query_cmds.append((JUMP, int(items[3]), 0))
    query_cmds.append((STAY, new_item, 1))
    query_cmds.append((STAY, new_item, 0))
    query_cmds.append((JUMP, new_item, 0))

    def run_one(model: HPCModel):
        st = model.init_state(pos[0:1])
        idle = IdlePFC(1, model.cortex.n_vocab, model.cfg.torch_dtype)
        study_rec = []
        st, _ = step(model, idle, st, StepInput.make(0, 1, obs=int(items[0]), move=STAY, write=True))
        study_rec.append(st)
        for l in range(1, len(route)):
            mv = move_index(route[l] - route[l - 1])
            for k in range(v3.site_gap):
                obs = int(items[l]) if k == v3.site_gap - 1 else -1
                st, _ = step(model, idle, st, StepInput.make(0, 1, obs=obs, move=mv, write=True))
                study_rec.append(st)
        pfc = ScriptPFC(model)
        query_rec = []
        for cmd_i, cue_i, gate_i in query_cmds:
            st = command(model, st, pfc.set([cmd_i], [cue_i], [bool(gate_i)]))
            query_rec.append(st)
        return study_rec, query_rec

    ref_study, ref_query = run_one(m_ref)
    fields = ("g", "h", "x_rec", "r", "n", "blank", "v_in", "v_out")
    out = {}
    for name, m in arms.items():
        st_study, st_query = run_one(m)
        max_normal = 0.0
        max_by_field = {f: 0.0 for f in fields}
        for a, b in list(zip(ref_study, st_study)) + list(zip(ref_query[:post_ow_start + 1], st_query[:post_ow_start + 1])):
            for f in fields:
                d = float((getattr(a, f) - getattr(b, f)).abs().max())
                max_normal = max(max_normal, d)
                max_by_field[f] = max(max_by_field[f], d)
        max_post_ow = 0.0
        for a, b in zip(ref_query[post_ow_start + 1:], st_query[post_ow_start + 1:]):
            for f in fields:
                d = float((getattr(a, f) - getattr(b, f)).abs().max())
                max_post_ow = max(max_post_ow, d)
        out[name] = {
            "max_diff_normal": max_normal,
            "max_diff_post_jump_overwrite": max_post_ow,
            "max_by_field_normal": max_by_field,
            "pass_normal_1e-6": max_normal <= 1e-6,
            "pass_post_ow_1e-3": max_post_ow <= 1e-3,
        }
    return out


# --- Check B: RLS writes + dual vs dense pinv (and ridge 1e-10 vs 1e-6) -----------------------------------------------

@torch.no_grad()
def check_B(seed: int, v3: V3M0Params, prm: V35M0Params) -> dict:
    """Check B: create, content-match skip, overwrite, 400 random rewrites, dual vs dense pinv (1e-10 and 1e-6)."""
    rng = np.random.default_rng([seed, 35, 2])
    out = {}
    for ridge in (1e-10, 1e-6):
        model = build_model(preset_config("v3.5", rls_ridge=ridge, item_cleanup="off"), seed)
        side = int(np.ceil(np.sqrt(prm.write_len)))
        pos = layout_places(model, v3, "sites", side, rng)[snake_order(side)][:prm.write_len]
        L = len(pos)
        items_e0 = rng.permutation(model.cfg.n_items)[:L]
        items_e1 = rng.permutation(model.cfg.n_items)[:L]

        # Study env 0 and env 1 on the SAME landmarks (tests overlapping-key RLS!)
        st = model.init_state(pos[0:1], env=torch.tensor([0]))
        for i in range(L):
            st, _ = _visit_env(model, st, pos[i:i + 1], int(items_e0[i]), write=True, env=0)
        for i in range(L):
            st, _ = _visit_env(model, st, pos[i:i + 1], int(items_e1[i]), write=True, env=1)

        # Same content again -> no tensor changed (same memory object)
        same_obj = 0
        for i in range(L):
            s2, _ = _visit_env(model, st, pos[i:i + 1], int(items_e0[i]), write=True, env=0)
            same_obj += int(s2.mem is st.mem)

        # Single overwrite + check other keys' readouts unchanged to 1e-6
        r0_e0 = _read_at_env(model, st, pos, env=0)
        r0_e1 = _read_at_env(model, st, pos, env=1)
        k0 = 4
        new_it = int((items_e0[k0] + 17) % model.cfg.n_items)
        st, _ = _visit_env(model, st, pos[k0:k0 + 1], new_it, write=True, env=0)
        items_e0[k0] = new_it
        r1_e0 = _read_at_env(model, st, pos, env=0)
        r1_e1 = _read_at_env(model, st, pos, env=1)
        others = np.arange(L) != k0
        other_change = max(
            float((r1_e0["x_hat"][others] - r0_e0["x_hat"][others]).abs().max()),
            float((r1_e1["x_hat"] - r0_e1["x_hat"]).abs().max()),
        )

        # 400 random rewrites across both environments
        n_read_ok = 0
        worst_other = other_change
        prev_e0, prev_e1 = r1_e0["x_hat"], r1_e1["x_hat"]
        for _ in range(prm.write_random):
            env_i = int(rng.integers(2))
            k = int(rng.integers(L))
            it = int(rng.integers(model.cfg.n_items))
            st, _ = _visit_env(model, st, pos[k:k + 1], it, write=True, env=env_i)
            if env_i == 0:
                items_e0[k] = it
            else:
                items_e1[k] = it
            cur_e0 = _read_at_env(model, st, pos, env=0)["x_hat"]
            cur_e1 = _read_at_env(model, st, pos, env=1)["x_hat"]
            if env_i == 0:
                n_read_ok += int(int(model.cortex.nearest(cur_e0[k:k + 1])[0]) == it)
                m = np.arange(L) != k
                worst_other = max(worst_other, float((cur_e0[m] - prev_e0[m]).abs().max()),
                                  float((cur_e1 - prev_e1).abs().max()))
            else:
                n_read_ok += int(int(model.cortex.nearest(cur_e1[k:k + 1])[0]) == it)
                m = np.arange(L) != k
                worst_other = max(worst_other, float((cur_e1[m] - prev_e1[m]).abs().max()),
                                  float((cur_e0 - prev_e0).abs().max()))
            prev_e0, prev_e1 = cur_e0, cur_e1

        # Compare final dual readouts against exact numpy dense pinv (ridge = 0 exact pinv!)
        M = int(st.mem.n_keys[0])
        K_dense = np.zeros((model.cfg.ca1_cells, M), dtype=np.float64)
        for m_i in range(M):
            idx_m = st.mem.key_idx[0, m_i].numpy()
            val_m = st.mem.key_val[0, m_i].numpy()
            np.add.at(K_dense[:, m_i], idx_m, val_m)
        Y_dense = st.mem.Y_x[0, :M].numpy().T                             # (N_s, M)
        W_pinv = Y_dense @ np.linalg.pinv(K_dense)                         # exact minimum-norm pinv
        # Evaluate on all 2L stored keys
        pinv_err = 0.0
        for env_i, dual_x in ((0, prev_e0), (1, prev_e1)):
            _, h = codes_at(model, pos)
            a = model.ca1_activity(h, torch.full((L,), env_i, dtype=torch.long)).numpy()
            k_mat = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
            ref_x = (W_pinv @ k_mat.T).T
            pinv_err = max(pinv_err, float(np.max(np.abs(dual_x.numpy() - ref_x))))

        final_all_right = int(
            (model.cortex.nearest(prev_e0).numpy() == items_e0).sum()
            + (model.cortex.nearest(prev_e1).numpy() == items_e1).sum()
        )
        out[f"ridge_{ridge:g}"] = {
            "n_keys": M,
            "expected_keys": 2 * L,
            "same_content_untouched": same_obj,
            "L": L,
            "one_rewrite_other_max_change": other_change,
            "random_rewrites": prm.write_random,
            "random_read_back_right": n_read_ok,
            "random_other_max_change": worst_other,
            "final_all_right": final_all_right,
            "final_total": 2 * L,
            "dual_vs_exact_pinv_max_err": pinv_err,
            "pass_1e-6": (final_all_right == 2 * L and same_obj == L and n_read_ok == prm.write_random
                          and worst_other <= 1e-6 and pinv_err <= 1e-6),
        }
    return out


# --- Check D: novelty threshold nu distribution -----------------------------------------------------------------------

@torch.no_grad()
def check_D(seed: int, v3: V3M0Params, prm: V35M0Params) -> dict:
    """Measure novelty nu for same-env jitter / jump-offset / 1-2 cell shift vs cross-env across m_e."""
    rng = np.random.default_rng([seed, 35, 4])
    sites = site_positions(v3)
    n_s = len(sites)
    items = rng.permutation(100)[:n_s]

    def stats(arr: np.ndarray) -> dict:
        return {
            "min": float(arr.min()),
            "p5": float(np.quantile(arr, 0.05)),
            "median": float(np.median(arr)),
            "p95": float(np.quantile(arr, 0.95)),
            "max": float(arr.max()),
            "frac_ge_0.1": float((arr >= 0.1).mean()),
            "frac_ge_0.2": float((arr >= 0.2).mean()),
        }

    rows = []
    for m_e in prm.m_e_sweep:
        model = build_model(preset_config("v3.5", context_gain_sd=float(m_e)), seed)
        # Store all 64 sites in env 0
        _, h_sites = codes_at(model, sites)
        a_e0 = model.ca1_activity(h_sites, torch.zeros(n_s, dtype=torch.long))
        mem = model.empty_fields(1)
        for i in range(n_s):
            mem, _, _ = mem.write(a_e0[i:i + 1], model.cortex.E[items[i]:items[i] + 1])

        mem_n = mem.expand(n_s)
        # Same env, exact and jittered positions
        jit_stats = {}
        for jit in (0.0, 0.067, 0.1, 0.25, 0.5):
            if jit == 0.067:
                # Fixed diagonal shift matching v3.4 jump offset (+0.048, +0.047)
                p_jit = sites + np.array([0.048, 0.047])
            elif jit == 0.0:
                p_jit = sites.astype(float)
            else:
                p_jit = sites + jit * rng.standard_normal((n_s, 2))
            _, hj = codes_at(model, p_jit)
            aj = model.ca1_activity(hj, torch.zeros(n_s, dtype=torch.long))
            jit_stats[f"jit_{jit:g}"] = stats(mem_n.novelty(aj).numpy())

        # Actual content-jump landing novelty in env 0 (via centres W_gh)
        rec = mem_n.recall(model.cortex.E[torch.as_tensor(items, dtype=torch.long)])
        g_j = model.mec.jump(mem_n.read_g(rec, model.ca1_W_gh))
        a_j = model.ca1_activity(model.ca3.address(g_j), torch.zeros(n_s, dtype=torch.long))
        jump_nu = stats(mem_n.novelty(a_j).numpy())

        # 1-cell and 2-cell shift in same env
        shift_stats = {}
        for sh in (1, 2):
            _, hs = codes_at(model, sites + np.array([sh, 0]))
            a_s = model.ca1_activity(hs, torch.zeros(n_s, dtype=torch.long))
            shift_stats[f"shift_{sh}"] = stats(mem_n.novelty(a_s).numpy())

        # Same landmarks, different env (env 1)
        a_e1 = model.ca1_activity(h_sites, torch.ones(n_s, dtype=torch.long))
        cross_nu = stats(mem_n.novelty(a_e1).numpy())

        rows.append({
            "m_e": float(m_e),
            **jit_stats,
            "actual_jump_centres": jump_nu,
            **shift_stats,
            "cross_env": cross_nu,
        })
    return {"rows": rows}


# --- Check F: content-based jumps with gains --------------------------------------------------------------------------

@torch.no_grad()
def check_F(seed: int, v3: V3M0Params, prm: V35M0Params) -> dict:
    """Content-based jump landing error across m_e, R, 1-env vs 2-env storage, and jump_decode."""
    sites = site_positions(v3)
    rows = []
    variants = (
        ("w_columns", "centres"),
        ("w_columns", "stored_rls"),
        ("w_columns", "gain_corrected"),
        ("reverse_rls", "centres"),
        ("reverse_rls", "gain_corrected"),
    )
    for m_e in prm.jump_m_e:
        for R in prm.jump_R:
            for cq, decode in variants:
                cfg = preset_config("v3.5", context_gain_sd=float(m_e), ca1_copies=int(R),
                                    content_query=cq,
                                    content_query_gain=("off" if cq == "w_columns" else "prior"),
                                    jump_decode=decode)
                model = build_model(cfg, seed)
                rng = np.random.default_rng([seed, 35, 6, int(round(m_e * 10)), R])
                M = prm.jump_M
                pos = sites[rng.permutation(len(sites))[:M]]
                items_A = rng.permutation(model.cfg.n_items)[:M]
                rest = np.setdiff1d(np.arange(model.cfg.n_items), items_A)
                items_B = rng.permutation(rest)[:M]
                unbound = np.setdiff1d(np.arange(model.cfg.n_items), np.concatenate([items_A, items_B]))[:16]

                for n_envs in (1, 2):
                    st = model.init_state(pos[0:1], env=torch.tensor([0]))
                    for i in range(M):
                        st, _ = _visit_env(model, st, pos[i:i + 1], int(items_A[i]), write=True, env=0)
                    if n_envs == 2:
                        for i in range(M):
                            st, _ = _visit_env(model, st, pos[i:i + 1], int(items_B[i]), write=True, env=1)

                    # Query all M items of env 0 (and env 1 if n_envs == 2)
                    pfc = ScriptPFC(model)
                    dists, read_ok, env_bias = [], [], []
                    g0 = model.env_gain(torch.tensor([0]), 1)[0].numpy()
                    g1 = model.env_gain(torch.tensor([1]), 1)[0].numpy()

                    env_list = [(0, items_A)] if n_envs == 1 else [(0, items_A), (1, items_B)]
                    for q_env, q_items in env_list:
                        ex = st.expand(M)
                        inp = StepInput.make(0, M, env=q_env)
                        s_j, out_j = step(model, pfc.set(np.full(M, JUMP), q_items), ex, inp)
                        p_land, _ = refine_position(model, s_j.g, decode_pos(model, s_j.g).astype(float))
                        d = np.linalg.norm(p_land - pos, axis=1)
                        dists.append(d)
                        ok = (model.cortex.nearest(s_j.x_rec).numpy() == q_items) & (s_j.blank.numpy() < 0.5)
                        read_ok.append(ok)
                        if n_envs == 2:
                            a_w = out_j.a_jump[:, 1:].numpy()
                            pref = (g0 > g1) if q_env == 0 else (g1 > g0)
                            frac = a_w[:, pref].sum(axis=1) / (a_w.sum(axis=1) + 1e-12)
                            env_bias.append(frac)

                    # Unbound cues leave pointer stationary
                    eu = st.expand(len(unbound))
                    su, ou = step(model, pfc.set(np.full(len(unbound), JUMP), unbound), eu,
                                  StepInput.make(0, len(unbound), env=0))
                    u_moved = int(np.any(decode_pos(model, su.g) != decode_pos(model, eu.g), axis=1).sum())

                    dists_all = np.concatenate(dists)
                    ok_all = np.concatenate(read_ok)
                    rows.append({
                        "m_e": float(m_e),
                        "R": int(R),
                        "n_envs": n_envs,
                        "content_query": cq,
                        "jump_decode": decode,
                        "dist_mean": float(dists_all.mean()),
                        "dist_p95": float(np.quantile(dists_all, 0.95)),
                        "dist_max": float(dists_all.max()),
                        "frac_le_0.1": float((dists_all <= 0.1).mean()),
                        "frac_le_0.5": float((dists_all <= 0.5).mean()),
                        "read_right": float(ok_all.mean()),
                        "target_env_cell_weight": float(np.concatenate(env_bias).mean()) if env_bias else None,
                        "unbound_moved": u_moved,
                    })
    return {"rows": rows}


# --- Check G: noise + 20% gain noise + global gain drift --------------------------------------------------------------

@torch.no_grad()
def check_G(seed: int, v3: V3M0Params, prm: V35M0Params) -> dict:
    """Noise robustness under 2-env storage: jitter, 20% independent gain noise, and 3 global gain drifts."""
    rng = np.random.default_rng([seed, 35, 7])
    sites = site_positions(v3)
    ij = (sites - v3.site_origin) // v3.site_gap
    # 16 shared (A & B), 16 A-only (carryover in B), 32 empty (blank)
    even = (ij.sum(axis=1) % 2 == 0)
    written_idx = np.flatnonzero(even)
    S_shared = sites[written_idx[:16]]
    S_aonly = sites[written_idx[16:]]
    S_empty = sites[~even]
    T = prm.noise_trials

    arms = [
        ("v3.5 m0.7", preset_config("v3.5", context_gain_sd=0.7)),
        ("v3.5 m0.5", preset_config("v3.5", context_gain_sd=0.5)),
        ("v3.5 m0.7 no_clean", preset_config("v3.5", context_gain_sd=0.7, item_cleanup="off")),
        ("delta+gain m0.7", preset_config("v3.5", context_gain_sd=0.7, field_write="delta",
                                          content_query="w_columns", content_query_gain="off")),
    ]

    # Conditions: (label, kind, param)
    conds = (
        [("clean", "none", 0.0)]
        + [(f"jitter {j:g}", "jitter", j) for j in prm.noise_jitter]
        + [("gain_indep 20%", "gain_indep", 0.20)]
        + [("drift_add 0.2", "drift_add", 0.20), ("drift_add 0.5", "drift_add", 0.50)]
        + [("drift_exp +0.3", "drift_exp", 0.30), ("drift_exp -0.3", "drift_exp", -0.30)]
        + [("drift_to_B 0.2", "drift_mix", 0.20), ("drift_to_B 0.35", "drift_mix", 0.35)]
    )

    rows = []
    for arm_name, cfg in arms:
        model = build_model(cfg, seed)
        E = model.cortex.E
        n_a = model.cfg.ca1_cells
        g0 = model.env_gain(torch.tensor([0]), 1)[0]
        g1 = model.env_gain(torch.tensor([1]), 1)[0]
        for label, kind, val in conds:
            hit_sh, hit_co, hit_bl = [], [], []
            shares = []
            for _ in range(T):
                perm = rng.permutation(model.cfg.n_items)
                it_sh_A, it_sh_B, it_ao_A = perm[:16], perm[16:32], perm[32:48]

                # Write with optional write jitter
                jit = val if kind == "jitter" else 0.0
                p_sh_wA = S_shared + jit * rng.standard_normal(S_shared.shape)
                p_sh_wB = S_shared + jit * rng.standard_normal(S_shared.shape)
                p_ao_wA = S_aonly + jit * rng.standard_normal(S_aonly.shape)

                mem = model.empty_fields(1)
                for p_arr, it_arr, env_i in ((p_sh_wA, it_sh_A, 0), (p_ao_wA, it_ao_A, 0), (p_sh_wB, it_sh_B, 1)):
                    _, h_w = codes_at(model, p_arr)
                    a_w = model.ca1_activity(h_w, torch.full((len(p_arr),), env_i, dtype=torch.long))
                    for k in range(len(p_arr)):
                        if model.cfg.field_write == "rls":
                            mem, _, _ = mem.write(a_w[k:k + 1], E[it_arr[k]:it_arr[k] + 1])
                        else:
                            mem, _ = mem.write(a_w[k:k + 1], E[it_arr[k]:it_arr[k] + 1])

                def eval_read(S_pts, env_i):
                    p_r = S_pts + jit * rng.standard_normal(S_pts.shape)
                    _, h_r = codes_at(model, p_r)
                    a = model.ca1_activity(h_r, torch.full((len(S_pts),), env_i, dtype=torch.long))
                    if kind == "gain_indep":
                        # 20% independent multiplicative noise per cell
                        mult = torch.as_tensor(np.clip(1.0 + val * rng.standard_normal(a.shape), 0.05, None),
                                               dtype=a.dtype)
                        a = a * mult
                    elif kind == "drift_add":
                        # Uniform additive drift on active cells (shifts ratio between low- and high-gain cells)
                        active = a > 0
                        mean_active = a[active].mean() if active.any() else 1.0
                        a = torch.where(active, (a + val * mean_active).clamp(min=0.0), a)
                    elif kind == "drift_exp":
                        # Global contrast/exponent drift: gamma -> gamma^(1 + val)
                        g_cur = g0 if env_i == 0 else g1
                        mult = (g_cur.clamp(min=1e-6) ** val).unsqueeze(0)
                        a = a * mult
                    elif kind == "drift_mix":
                        # Global drift of env gains toward the other environment
                        g_cur, g_oth = (g0, g1) if env_i == 0 else (g1, g0)
                        g_mix = (1.0 - val) * g_cur + val * g_oth
                        a = a * (g_mix / g_cur.clamp(min=1e-12)).unsqueeze(0)
                    rd = mem.expand(len(S_pts)).read(a, torch.zeros(len(S_pts), model.n_s, dtype=a.dtype))
                    x_rec, _ = model._apply_cleanup(rd, torch.zeros(len(S_pts), model.n_s, dtype=a.dtype), None, None)
                    return rd, x_rec

                # 1. Shared sites read in A and B
                for env_i, own_it, oth_it in ((0, it_sh_A, it_sh_B), (1, it_sh_B, it_sh_A)):
                    rd, xr = eval_read(S_shared, env_i)
                    ok = (rd.blank.numpy() < 0.5) & (model.cortex.nearest(xr).numpy() == own_it)
                    hit_sh.append(ok)
                    shares.append(_two_item_share(rd.x_hat, E[torch.as_tensor(own_it)], E[torch.as_tensor(oth_it)]))
                # 2. A-only sites read in B (carryover)
                rd_co, xr_co = eval_read(S_aonly, 1)
                hit_co.append((rd_co.blank.numpy() < 0.5) & (model.cortex.nearest(xr_co).numpy() == it_ao_A))
                # 3. Empty sites read in A
                rd_bl, _ = eval_read(S_empty, 0)
                hit_bl.append(rd_bl.blank.numpy() > 0.5)

            sh_arr = np.concatenate(shares)
            rows.append({
                "arm": arm_name,
                "condition": label,
                "hit_shared": float(np.concatenate(hit_sh).mean()),
                "hit_carryover": float(np.concatenate(hit_co).mean()),
                "blank_acc": float(np.concatenate(hit_bl).mean()),
                "share_median": float(np.median(sh_arr)),
                "share_p95": float(np.quantile(sh_arr, 0.95)),
            })
    return {"rows": rows}


# --- Check C: synthetic 2-env closed-loop + Supplementary Control 1 (cleanup vocab ablation) --------------------------

@torch.no_grad()
def check_C(seed: int, v3: V3M0Params, prm: V35M0Params) -> dict:
    """Check C + Supplementary Control 1 (full 103 vocab cleanup vs seen-only cleanup vs cleanup off)."""
    rng = np.random.default_rng([seed, 35, 3])
    L = prm.context_L
    # Route R1 of length L + 4: first L landmarks are shared (A & B), last 4 are A-only (for carryover)
    route_full = random_route(rng, L + 4, v3.n_sites)
    route_shared = route_full[:L]
    route_aonly = route_full[L:]
    pos_shared = v3.site_origin + v3.site_gap * route_shared
    pos_aonly = v3.site_origin + v3.site_gap * route_aonly

    perm = rng.permutation(100)
    items_A = perm[:L + 4]
    items_B = perm[L + 4:2 * L + 4]                                        # distinct items for env B on shared route
    seen_ids = np.unique(np.concatenate([items_A, items_B, [100, 101]]))   # observed items + BEGIN/END

    arm_specs = [
        ("v3.5 m0.7 full_clean", preset_config("v3.5", context_gain_sd=0.7), "all"),
        ("v3.5 m0.7 seen_clean", preset_config("v3.5", context_gain_sd=0.7), "seen"),
        ("v3.5 m0.7 no_clean", preset_config("v3.5", context_gain_sd=0.7, item_cleanup="off"), "all"),
        ("v3.5 m0.5 full_clean", preset_config("v3.5", context_gain_sd=0.5), "all"),
        ("v3.5 m0.5 seen_clean", preset_config("v3.5", context_gain_sd=0.5), "seen"),
        ("v3.5 m0.5 no_clean", preset_config("v3.5", context_gain_sd=0.5, item_cleanup="off"), "all"),
        ("delta+gain m0.7", preset_config("v3.5", context_gain_sd=0.7, field_write="delta",
                                          content_query="w_columns", content_query_gain="off"), "all"),
        ("v3.4 (no context)", preset_config("v3.4"), "all"),
    ]

    rows = []
    for name, cfg, vocab_mode in arm_specs:
        model = build_model(cfg, seed)
        E = model.cortex.E
        cmask = None
        if vocab_mode == "seen":
            cmask = torch.zeros(model.cortex.n_vocab, dtype=torch.bool)
            cmask[torch.as_tensor(seen_ids, dtype=torch.long)] = True

        # 1. Study full route in env A (0), then shared route in env B (1)
        st = _study_route_env(model, v3, route_full, items_A, st=None, env=0)
        st = _study_route_env(model, v3, route_shared, items_B, st=st, env=1)

        # Read shared landmarks in A and B (clean)
        rd_A = _read_at_env(model, st, pos_shared, env=0, cue_items=items_A[:L], cleanup_mask=cmask)
        rd_B = _read_at_env(model, st, pos_shared, env=1, cue_items=items_B, cleanup_mask=cmask)
        acc_A = float(((model.cortex.nearest(rd_A["x_rec"]).numpy() == items_A[:L]) & (rd_A["blank"].numpy() < 0.5)).mean())
        acc_B = float(((model.cortex.nearest(rd_B["x_rec"]).numpy() == items_B) & (rd_B["blank"].numpy() < 0.5)).mean())
        cos_A = float(_cos_np(rd_A["x_rec"].numpy(), E[torch.as_tensor(items_A[:L])].numpy()).mean())
        cos_B = float(_cos_np(rd_B["x_rec"].numpy(), E[torch.as_tensor(items_B)].numpy()).mean())
        share_A = _two_item_share(rd_A["x_hat"], E[torch.as_tensor(items_A[:L])], E[torch.as_tensor(items_B)])

        # 2. A-only landmarks read in B (carryover)
        rd_co = _read_at_env(model, st, pos_aonly, env=1, cue_items=items_A[L:], cleanup_mask=cmask)
        acc_co = float(((model.cortex.nearest(rd_co["x_rec"]).numpy() == items_A[L:]) & (rd_co["blank"].numpy() < 0.5)).mean())
        s_co = rd_co["s"].numpy()
        a0_own = rd_A["blank"].numpy()
        a0_strict_own = _a0_strict(rd_A["s"].numpy())
        a0_strict_co = _a0_strict(s_co)

        # 3. Novel env C (env=2) on shared landmarks
        rd_C = _read_at_env(model, st, pos_shared, env=2, cue_items=items_A[:L], cleanup_mask=cmask)
        pred_C = model.cortex.nearest(rd_C["x_rec"]).numpy()
        hit_AB_in_C = float(np.mean((pred_C == items_A[:L]) | (pred_C == items_B)))

        # 4. Stress test under 0.5-cell jitter + 20% gain noise (shows cleanup's true effect!)
        jit_pos = pos_shared + 0.5 * rng.standard_normal(pos_shared.shape)
        g_noise = torch.as_tensor(np.clip(1.0 + 0.2 * rng.standard_normal((L, model.cfg.ca1_cells)), 0.05, None),
                                  dtype=E.dtype)
        rd_An = _read_at_env(model, st, jit_pos, env=0, cue_items=items_A[:L], cleanup_mask=cmask, gain_mult=g_noise)
        acc_A_noisy = float(((model.cortex.nearest(rd_An["x_rec"]).numpy() == items_A[:L]) & (rd_An["blank"].numpy() < 0.5)).mean())
        n_match_noisy = float(rd_An["n"].mean())
        cos_A_noisy = float(_cos_np(rd_An["x_rec"].numpy(), E[torch.as_tensor(items_A[:L])].numpy()).mean())

        # 5. Same-env overwrite on landmark 0 in A, verify B untouched
        ow_item = int((items_A[0] + 41) % 100)
        st_ow, _ = _visit_env(model, st, pos_shared[0:1], ow_item, write=True, env=0)
        rd_ow_A = _read_at_env(model, st_ow, pos_shared[0:1], env=0, cue_items=np.array([ow_item]), cleanup_mask=cmask)
        rd_ow_B = _read_at_env(model, st_ow, pos_shared[0:1], env=1, cue_items=items_B[0:1], cleanup_mask=cmask)
        ow_ok = bool(int(model.cortex.nearest(rd_ow_A["x_rec"])[0]) == ow_item
                     and int(model.cortex.nearest(rd_ow_B["x_rec"])[0]) == int(items_B[0]))

        # 6. 400 random rewrites in env B, then return to env A and read all L shared landmarks
        st_400 = st
        for _ in range(prm.context_rewrites_B):
            k = int(rng.integers(L))
            it = int(rng.integers(model.cfg.n_items))
            st_400, _ = _visit_env(model, st_400, pos_shared[k:k + 1], it, write=True, env=1)
        rd_A_after400 = _read_at_env(model, st_400, pos_shared, env=0, cue_items=items_A[:L], cleanup_mask=cmask)
        acc_A_after400 = float(((model.cortex.nearest(rd_A_after400["x_rec"]).numpy() == items_A[:L])
                                & (rd_A_after400["blank"].numpy() < 0.5)).mean())

        rows.append({
            "arm": name,
            "acc_A": acc_A,
            "acc_B": acc_B,
            "acc_carryover": acc_co,
            "acc_A_after_400B": acc_A_after400,
            "ow_ok": ow_ok,
            "share_A_median": float(np.median(share_A)),
            "share_A_p95": float(np.quantile(share_A, 0.95)),
            "carryover_s_median": float(np.median(s_co)),
            "carryover_b_median": float(np.median(rd_co["b"].numpy())),
            "a0_own_median": float(np.median(a0_own)),
            "a0_co_median": float(np.median(rd_co["blank"].numpy())),
            "a0_strict_own_max": float(a0_strict_own.max()),
            "a0_strict_co_min": float(a0_strict_co.min()),
            "n_own_median": float(np.median(rd_A["n"].numpy())),
            "n_co_median": float(np.median(rd_co["n"].numpy())),
            "novel_C_s_median": float(np.median(rd_C["s"].numpy())),
            "novel_C_hit_AB": hit_AB_in_C,
            "cos_A_clean": cos_A,
            "cos_B_clean": cos_B,
            "acc_A_noisy": acc_A_noisy,
            "cos_A_noisy": cos_A_noisy,
            "n_match_noisy": n_match_noisy,
        })
    return {"rows": rows}


# --- Check K: two small Turing machines with overwrite-nu telemetry ---------------------------------------------------

def _read_tape_v35(model: HPCModel, st: State, path: np.ndarray, env: int = 0) -> np.ndarray:
    _, h = codes_at(model, path)
    B = st.g.shape[0]
    env_t = torch.full((B,), int(env), dtype=torch.long)
    out = []
    with torch.no_grad():
        for c in range(len(path)):
            a = model.ca1_activity(h[c:c + 1].expand(B, -1), env_t)
            rd = st.mem.read(a, torch.zeros(B, model.n_s, dtype=a.dtype))
            x_rec, _ = model._apply_cleanup(rd, torch.zeros(B, model.n_s, dtype=a.dtype), None, None)
            out.append(model.cortex.nearest(x_rec).numpy())
    return np.stack(out, axis=1)


def _run_tm_with_nu(model: HPCModel, tm, path: np.ndarray, stride: int, tape0: np.ndarray, head0: int,
                    max_steps: int, after=None, chunk: int = 32) -> dict:
    """run_tm adapted to record key novelty nu on every PFC write step, chunked for low memory and early exit."""
    B_all = tape0.shape[0]
    if B_all > chunk and after is None:
        parts = [_run_tm_with_nu(model, tm, path, stride, tape0[lo:lo + chunk], head0, max_steps, None, chunk)
                 for lo in range(0, B_all, chunk)]
        nu_maxs = [p["write_nu_max"] for p in parts if p["write_nu_max"] is not None]
        nk_maxs = [p["final_n_keys_max"] for p in parts if p["final_n_keys_max"] is not None]
        return {
            "st": None,
            "state": np.concatenate([p["state"] for p in parts]),
            "head": np.concatenate([p["head"] for p in parts]),
            "steps": np.concatenate([p["steps"] for p in parts]),
            "halted": np.concatenate([p["halted"] for p in parts]),
            "pointer_lost": sum(p["pointer_lost"] for p in parts),
            "write_nu_max": max(nu_maxs) if nu_maxs else None,
            "write_nu_count": sum(p["write_nu_count"] for p in parts),
            "final_n_keys_max": max(nk_maxs) if nk_maxs else None,
        }
    B, n_cells = tape0.shape
    st = model.init_state(np.tile(path[0], (B, 1)))
    for c in range(n_cells):
        st, _ = _visit_env(model, st, np.tile(path[c], (B, 1)), tape0[:, c], write=True, env=0)
    st, _ = _visit_env(model, st, np.tile(path[head0], (B, 1)), -1, write=False, env=0)
    pfc = ScriptPFC(model)
    head, state = np.full(B, head0), np.zeros(B, dtype=np.int64)
    halted = np.zeros(B, dtype=bool)
    steps = np.zeros(B, dtype=np.int64)
    lost = 0
    write_nus = []
    is_rls = model.cfg.field_write == "rls"

    for _ in range(max_steps):
        sym = model.cortex.nearest(st.x_rec).numpy()
        col = np.where(st.blank.numpy() > 0.5, len(tm.symbols), tm.col[sym])
        wr = np.where(halted, -1, tm.write[state, col])
        mv = np.where(halted, 0, tm.move[state, col])
        nx = np.where(halted, state, tm.next[state, col])
        new_head = head + mv
        off = (new_head < 0) | (new_head >= n_cells)
        nx, mv, new_head = np.where(off, tm.error, nx), np.where(off, 0, mv), np.where(off, head, new_head)
        direction = np.sign(path[new_head] - path[head])
        cmd = np.array([move_index(d) for d in direction])
        writing = wr >= 0
        if is_rls and writing.any():
            nu_now = st.mem.novelty(st.ca1_a).numpy()[writing]
            write_nus.append(nu_now)
        for k in range(stride):
            st = command(model, st, pfc.set(cmd, np.maximum(wr, 0), writing if k == 0 else np.zeros(B, bool)))
        steps += ~halted
        prev, head, state = state, new_head, nx
        lost += int(np.sum(np.any(decode_pos(model, st.g) != path[head], axis=1)))
        halted = halted | tm.halting[state]
        if after is not None:
            after(st, head, prev, state)
        if halted.all():
            break

    nu_all = np.concatenate(write_nus) if write_nus else np.array([])
    return {
        "st": st, "state": state, "head": head, "steps": steps, "halted": halted, "pointer_lost": lost,
        "write_nu_max": float(nu_all.max()) if len(nu_all) else None,
        "write_nu_count": int(len(nu_all)),
        "final_n_keys_max": int(st.mem.n_keys.max()) if is_rls else None,
    }


@torch.no_grad()
def check_K(seed: int, v3: V3M0Params, prm: V35M0Params) -> dict:
    """Check K: 8-bit binary counter + palindromes (L = 4, 8, 12, 16) under v3.5 and controls."""
    arm_specs = [
        ("v3.5 (m0.7)", preset_config("v3.5", context_gain_sd=0.7)),
        ("v3.5 (m0.5)", preset_config("v3.5", context_gain_sd=0.5)),
        ("v3.5 (ctx off, clean off)", preset_config("v3.5", context="off", item_cleanup="off")),
        ("v3.4 (delta)", preset_config("v3.4")),
    ]
    out = {}
    for arm_name, cfg in arm_specs:
        model = build_model(cfg, seed)
        nv = model.cortex.n_vocab
        # 1. 8-bit binary counter
        rng = np.random.default_rng([seed, 35, 11])
        tm, sym = counter_machine(cfg.n_items, nv)
        nb = prm.tm_bits
        path, stride = tape_path(model, v3, "sites", nb + 2, rng)
        tape0 = np.array([[sym["begin"]] + [sym["zero"]] * nb + [sym["end"]]])
        count = {"n": 0, "right": 0, "first_wrong": None}

        def after(st, head, prev, state):
            if prev[0] == 1 and state[0] == 0:
                count["n"] += 1
                bits = _read_tape_v35(model, st, path)[0, 1:1 + nb]
                ok = bool(np.all(np.isin(bits, [sym["zero"], sym["one"]]))
                          and int(np.sum((bits == sym["one"]) * 2 ** np.arange(nb))) == count["n"])
                count["right"] += int(ok)
                if not ok and count["first_wrong"] is None:
                    count["first_wrong"] = count["n"]

        res_c = _run_tm_with_nu(model, tm, path, stride, tape0, 1, max_steps=6 * 2 ** nb, after=after)
        counter = {
            "increments": 2 ** nb - 1,
            "completed": count["n"],
            "right": count["right"],
            "first_wrong": count["first_wrong"],
            "halted_by_overflow": bool(res_c["state"][0] == 2),
            "pointer_lost": res_c["pointer_lost"],
            "write_nu_max": res_c["write_nu_max"],
            "write_nu_count": res_c["write_nu_count"],
            "final_n_keys": res_c["final_n_keys_max"],
        }

        # 2. Palindromes
        tm, sym = palindrome_machine(cfg.n_items, nv)
        pal = []
        for L in prm.tm_lengths:
            rng_p = np.random.default_rng([seed, 35, 11, L])
            path_p, stride_p = tape_path(model, v3, "sites", L + 2, rng_p)
            n = prm.tm_strings
            s = rng_p.integers(0, 2, (n, L))
            mirror = np.arange(n) < n // 2
            s[mirror, L - L // 2:] = s[mirror, :L // 2][:, ::-1]
            for i in np.flatnonzero(~mirror):
                while np.array_equal(s[i], s[i, ::-1]):
                    s[i] = rng_p.integers(0, 2, L)
            truth = np.array([np.array_equal(r, r[::-1]) for r in s])
            letters = np.where(s == 0, sym["a"], sym["b"])
            tape0_p = np.concatenate([np.full((n, 1), sym["begin"]), letters, np.full((n, 1), sym["end"])], axis=1)
            res_p = _run_tm_with_nu(model, tm, path_p, stride_p, tape0_p, 0, max_steps=4 * L * L + 40)
            said = res_p["state"] == sym["accept"]
            decided = np.isin(res_p["state"], [sym["accept"], sym["reject"]])
            pal.append({
                "L": L, "n": n,
                "acc": float(np.mean(decided & (said == truth))),
                "undecided": int((~decided).sum()),
                "pointer_lost": res_p["pointer_lost"],
                "write_nu_max": res_p["write_nu_max"],
                "final_n_keys_max": res_p["final_n_keys_max"],
            })
        out[arm_name] = {"counter": counter, "palindromes": pal}
    return out
