"""v3.4-M0 checks without training, the ones on the model alone (model spec v3.4 section 10; its letters).

Every check here is written against either CA1 layer, so the v3.3 preset (memory "slots") runs beside the v3.4 one
(memory "fields") as the control. Items sit on landmark sites site_gap cells apart (v3_m0_check.V3M0Params).

    writes     B   20 landmarks through step(): the first write is read back; the same content again changes no tensor
                   (the memory object is the same one); one landmark rewritten reads the new content at once; then
                   random rewrites: the latest content is read back everywhere, the synapses of the other places do
                   not change by a bit
    jumps      F   8 - 64 of the 64 sites stored; every stored item as a cue: how far the pointer lands from its
                   landmark, the cosine of CA1's activity there with the landmark's, what is read there; every item
                   that was never stored leaves the pointer where it is
    headings   G   routes walked with real moves: the entry and departure heading read on every landmark equal the
                   route's; overwriting the contents and passing again leave them unchanged
    noise      H   independent noise at write and at read (position jitter, phase noise on each grid wave): stored
                   sites are read (not blank, right item), empty sites are blank
    density    I   landmarks 8 down to 2 cells apart (report only): what is read on each, where its jump lands
    gradients  J   "jump to X, then walk": autograd against finite differences through step() (v3_m0_step_check);
                   between two landmarks, the change of x_rec predicted by the gradient against really moving a cell
    turing     K   two small Turing machines with the memory as the tape and PFC's write (step 2b) given by the
                   scripted controller: an 8-bit binary counter, and palindromes by marking

Checks A (the v3.3 preset bit for bit), C, D (the route tasks' scripted controllers) and E (the trained checkpoints)
are in tests/test_v34_slots_unchanged.py, tasks.v34_m0_check and tasks.v34_carry.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch

from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.mec import JUMP, STAY, move_index
from hpcpfc_lab.model.pfc import IdlePFC
from hpcpfc_lab.model.step import HPCModel, State, StepInput, step
from hpcpfc_lab.model.v2_m0_check import UNIT_MOVES, refine_position, walk_inside
from hpcpfc_lab.model.v3_m0_check import V3M0Params, codes_at, make_model, site_positions
from hpcpfc_lab.model.v3_m0_step_check import (ScriptPFC, check_gradients, command, counter_machine, decode_pos,
                                               layout_places, palindrome_machine, random_route, route_headings,
                                               run_tm, snake_order, study_places, study_routes, tape_path, visit)

CHECKS = ("writes", "jumps", "headings", "noise", "density", "gradients", "turing")
LETTER = {"writes": "B", "jumps": "F", "headings": "G", "noise": "H", "density": "I", "gradients": "J",
          "turing": "K"}


@dataclass(frozen=True)
class V34M0Params:
    """Sizes and thresholds of the checks of this module (the layout and the Turing machines' sizes are V3M0Params').

    writes:   write_len landmarks, the write_first-th rewritten first, write_random random rewrites, all sites read
              back after each of write_marks rewrites
    jumps:    jump_counts items stored on as many of the sites; jump_walk commanded moves after each jump
    headings: heading_routes routes of heading_len landmarks
    noise:    noise_jitter (cells), noise_phase (rad), noise_trials memories per condition
    density:  dense_side x dense_side landmarks dense_gaps cells apart
    slope:    slope_pairs landmark pairs along each axis
    tol_*:    pass thresholds of evaluate()
    """

    write_len: int = 20
    write_first: int = 5
    write_random: int = 400
    write_marks: tuple = (20, 100, 400)
    jump_counts: tuple = (8, 16, 32, 64)
    jump_walk: int = 6
    heading_routes: int = 8
    heading_len: int = 12
    noise_jitter: tuple = (0.1, 0.25, 0.5)
    noise_phase: tuple = (0.05, 0.1, 0.2)
    noise_trials: int = 20
    dense_gaps: tuple = (8, 6, 4, 3, 2)
    dense_side: int = 5
    slope_pairs: int = 6
    tol_jump_dist: float = 0.1
    tol_jump_key: float = 0.999
    tol_heading: float = 0.01
    tol_noise: float = 0.95
    tol_fd: float = 1e-6
    tol_slope_cos: float = 0.5
    tol_slope_ratio: tuple = (0.1, 10.0)

    def __post_init__(self):
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, list):
                object.__setattr__(self, f.name, tuple(v))


@dataclass(frozen=True)
class Arm:
    """One model of the comparison. judged: its criteria count (the control is measured the same way and reported)."""

    name: str
    cfg: ModelConfig
    judged: bool = True
    note: str = ""

    @property
    def fields(self) -> bool:
        return self.cfg.memory == "fields"


def load_arms(raw: dict, source: str = "config") -> list[Arm]:
    """Arms given as {"name", "preset" (config.PRESETS), "model" (changes on top), "judged", "note"}; "model" at the
    top level is shared by all arms (applied before the preset)."""
    base = {k: v for k, v in raw.get("model", {}).items() if not k.startswith("_")}
    arms = []
    for a in raw["arms"]:
        preset = a.get("preset", "v3.4")
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r} of arm {a['name']!r} in {source}")
        cfg = model_config_from_dict({**base, **PRESETS[preset], **a.get("model", {})}, f"{source}:{a['name']}")
        arms.append(Arm(a["name"], cfg, bool(a.get("judged", True)), a.get("note", "")))
    return arms


def _params(cls, raw: dict, source: str):
    names = {f.name for f in dataclasses.fields(cls)}
    kwargs = {k: v for k, v in raw.items() if not k.startswith("_")}
    if set(kwargs) - names:
        raise ValueError(f"unknown {cls.__name__} keys in {source}: {sorted(set(kwargs) - names)}")
    return cls(**kwargs)


def load_v34_m0_config(path) -> tuple[list[Arm], V3M0Params, V34M0Params, list[int], dict]:
    raw = load_json(path)
    return (load_arms(raw, str(path)), _params(V3M0Params, raw.get("v3_m0", {}), str(path)),
            _params(V34M0Params, raw.get("v34_m0", {}), str(path)), [int(s) for s in raw["seeds"]], raw)


# --- either CA1 layer behind one interface ---------------------------------------------------------------------------

def empty_memory(model: HPCModel, batch: int):
    return model.empty_fields(batch) if model.cfg.memory == "fields" else model.empty_slots(batch)


def mem_write(model: HPCModel, mem, g: torch.Tensor, h: torch.Tensor, x: torch.Tensor, v_in: torch.Tensor | None = None):
    """A percept write of x (B, N_s) at the place with grid state g and CA3 activity h; v_in: the entry heading
    (None: no real move). Returns the new memory."""
    if model.cfg.memory == "fields":
        if v_in is None and mem.heading:
            v_in = torch.zeros(len(h), 2, dtype=h.dtype)
        return mem.write(h, x, v_in=v_in, g=g if mem.V_g is not None else None)[0]
    return mem.write(h, g, x, v_in=v_in)[0]


def mem_read(model: HPCModel, mem, h: torch.Tensor, x: torch.Tensor | None = None) -> SimpleNamespace:
    """The read by position at CA3 activity h (B, N_h): x_rec, blank, n (None without a target x), v_in, v_out."""
    if model.cfg.memory == "fields":
        rd = mem.read(h, x)
        return SimpleNamespace(x_rec=rd.x_rec, blank=rd.blank, n=rd.n, v_in=rd.v_in, v_out=rd.v_out)
    a = mem.attend(h, None)
    v_in, v_out = mem.read_heading(a) if mem.heading else (None, None)
    return SimpleNamespace(x_rec=mem.read_x(a), blank=a[:, 0], n=None if x is None else mem.mismatch(a, x),
                           v_in=v_in, v_out=v_out)


def read_sites(model: HPCModel, st: State, pos: np.ndarray) -> SimpleNamespace:
    """The read by position of a batch-1 state's memory at every position of pos (n, 2), without moving."""
    with torch.no_grad():
        return mem_read(model, st.mem.expand(len(pos)), codes_at(model, pos)[1])


def _cos(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    return ((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-12)).detach().numpy()


def other_synapses_same(model: HPCModel, a, b, h_site: torch.Tensor) -> bool:
    """After a rewrite of the content at the place h_site (N_h,): are all synapses that do not belong to that place's
    content the same bit for bit in memories a (before) and b (after)? fields: every synapse of the cells silent at
    the place, and the headings of all cells; slots: every tensor but the content of the place's own cell."""
    ta, tb = a.tensors(), b.tensors()
    if model.cfg.memory == "fields":
        silent = h_site == 0
        return all(torch.equal(ta[k][0, silent], tb[k][0, silent]) for k in ta) and all(
            tb[k] is ta[k] or torch.equal(tb[k], ta[k]) for k in ta if k not in ("K_x", "rho"))
    cell = int(a.position_match(h_site[None])[0].argmax())
    others = torch.arange(a.n_a) != cell
    return torch.equal(ta["K_x"][0, others], tb["K_x"][0, others]) and all(
        tb[k] is ta[k] or torch.equal(tb[k], ta[k]) for k in ta if k != "K_x")


# --- B: writes --------------------------------------------------------------------------------------------------------

def check_writes(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    cfg = model.cfg
    E = model.cortex.E
    rng = np.random.default_rng([seed, 34, 2])
    side = int(np.ceil(np.sqrt(prm.write_len)))
    pos = layout_places(model, v3, "sites", side, rng)[snake_order(side)][:prm.write_len]
    L = len(pos)
    content = rng.permutation(cfg.n_items)[:L]
    h_sites = codes_at(model, pos)[1]
    st = study_places(model, pos, content)
    keys = ("x_rec", "blank", "v_in", "v_out")

    def right(rd) -> np.ndarray:
        return (model.cortex.nearest(rd.x_rec).numpy() == content) & (rd.blank.numpy() < 0.5)

    def change(r_a, r_b, rows) -> float:
        return max(float((getattr(r_a, k)[rows] - getattr(r_b, k)[rows]).abs().max()) for k in keys)

    r0 = read_sites(model, st, pos)
    first = {"first_write_right": int(right(r0).sum()),
             "first_write_cos_min": float(_cos(r0.x_rec, E[torch.as_tensor(content)]).min()),
             "first_write_blank_max": float(r0.blank.max())}
    # the same content again on every landmark: nothing may change
    same_obj = sum(int(visit(model, st, pos[k:k + 1], content[k]).mem is st.mem) for k in range(L))
    # one landmark rewritten
    k0 = prm.write_first - 1
    old = int(content[k0])
    new = int((old + 1 + rng.integers(0, cfg.n_items - 1)) % cfg.n_items)
    before = st
    st = visit(model, st, pos[k0:k0 + 1], new)
    content[k0] = new
    r1 = read_sites(model, st, pos)
    others = np.arange(L) != k0
    one = {"rewrite_cos_new": float(_cos(r1.x_rec[k0:k0 + 1], E[new:new + 1])[0]),
           "rewrite_cos_old": float(_cos(r1.x_rec[k0:k0 + 1], E[old:old + 1])[0]),
           "rewrite_all_right": int(right(r1).sum()),
           "rewrite_other_readouts_max_change": change(r0, r1, others),
           "rewrite_other_synapses_same": other_synapses_same(model, before.mem, st.mem, h_sites[k0])}
    # random rewrites
    n_same = n_same_untouched = n_read_back = n_syn_changed = 0
    worst_other = 0.0
    marks = {}
    prev = r1
    for i in range(1, prm.write_random + 1):
        k, item = int(rng.integers(L)), int(rng.integers(cfg.n_items))
        before = st
        st = visit(model, st, pos[k:k + 1], item)
        if item == content[k]:
            n_same += 1
            n_same_untouched += int(st.mem is before.mem)
        content[k] = item
        rd = read_sites(model, st, pos)
        n_read_back += int(right(rd)[k])
        n_syn_changed += int(not other_synapses_same(model, before.mem, st.mem, h_sites[k]))
        worst_other = max(worst_other, change(prev, rd, np.arange(L) != k))
        prev = rd
        if i in prm.write_marks:
            marks[str(i)] = float(right(rd).mean())
    return {"L": L, **first, "same_content_untouched": same_obj, **one, "random_rewrites": prm.write_random,
            "random_read_back": n_read_back, "random_all_right_after": marks, "random_same_content": n_same,
            "random_same_content_untouched": n_same_untouched, "random_other_synapses_changed": n_syn_changed,
            "random_other_readouts_max_change": worst_other}


# --- F: jumps ---------------------------------------------------------------------------------------------------------

def check_jumps(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    cfg = model.cfg
    sites = site_positions(v3)
    side_len = model.mec.lattice.side
    rows, offsets = [], []
    for M in prm.jump_counts:
        rng = np.random.default_rng([seed, 34, 6, M])
        pos = sites[rng.permutation(len(sites))[:M]]
        items = rng.permutation(cfg.n_items)[:M]
        st = study_places(model, pos, items)
        pfc = ScriptPFC(model)
        ex = st.expand(M)
        with torch.no_grad():
            s, out = step(model, pfc.set(np.full(M, JUMP), items), ex, StepInput.make(0, M))
        p, off = refine_position(model, s.g, decode_pos(model, s.g).astype(float))
        d = p - pos
        dist = np.linalg.norm(d, axis=1)
        h_site = codes_at(model, pos)[1]
        key_cos = _cos(s.h, h_site)
        k_site = h_site / h_site.sum(dim=1, keepdim=True)
        pattern_cos = _cos(out.a_jump[:, 1:], k_site) if model.cfg.memory == "fields" else None
        item_right = (model.cortex.nearest(s.x_rec).numpy() == items) & (s.blank.numpy() < 0.5)
        # commanded moves after the jump: the displacement is exact
        wmoves, wpos = walk_inside(rng, pos, prm.jump_walk, side_len, UNIT_MOVES)
        w = s
        with torch.no_grad():
            for t in range(prm.jump_walk):
                w = command(model, w, pfc.set(wmoves[t], items))
        pw, _ = refine_position(model, w.g, decode_pos(model, w.g).astype(float))
        walk_err = np.linalg.norm((pw - p) - (wpos[-1] - pos), axis=1)
        # cues that were never stored
        unbound = np.setdiff1d(np.arange(model.cortex.n_vocab), items)
        eu = st.expand(len(unbound))
        with torch.no_grad():
            u, uo = step(model, pfc.set(np.full(len(unbound), JUMP), unbound), eu, StepInput.make(0, len(unbound)))
        stay = np.all(decode_pos(model, u.g) == decode_pos(model, eu.g), axis=1)
        rows.append({"M": M, "dist_max": float(dist.max()), "dist_mean": float(dist.mean()),
                     "offset_mean": d.mean(axis=0).tolist(), "offset_sd_max": float(d.std(axis=0).max()),
                     "off_manifold_max": float(off.max()), "key_cos_min": float(key_cos.min()),
                     "pattern_cos_min": None if pattern_cos is None else float(pattern_cos.min()),
                     "item_wrong": int((~item_right).sum()), "n_target_max": float(s.n.max()),
                     "blank_target_max": float(s.blank.max()), "walk_err_max": float(walk_err.max()),
                     "n_unbound": int(len(unbound)), "unbound_moved": int((~stay).sum()),
                     "unbound_dg_max": float((u.g - eu.g).norm(dim=1).max()),
                     "unbound_null_min": float(uo.a_jump[:, 0].min())})
        offsets.append(d)
    return {"rows": rows, "offsets": np.concatenate(offsets)}


# --- G: headings ------------------------------------------------------------------------------------------------------

def check_headings(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    cfg = model.cfg
    rng = np.random.default_rng([seed, 34, 7])
    B, L = prm.heading_routes, prm.heading_len
    routes = np.stack([random_route(rng, L, v3.n_sites) for _ in range(B)])
    items = np.stack([rng.permutation(cfg.n_items)[:L] for _ in range(B)])
    v_in, v_out = route_headings(routes)
    pos = v3.site_origin + v3.site_gap * routes
    st = study_routes(model, v3, routes, items)
    dt = cfg.torch_dtype

    def read_all(state) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        rds = [mem_read(model, state.mem, codes_at(model, pos[:, l])[1]) for l in range(L)]
        return (torch.stack([r.v_in for r in rds], dim=1), torch.stack([r.v_out for r in rds], dim=1),
                np.stack([model.cortex.nearest(r.x_rec).numpy() for r in rds], axis=1))

    with torch.no_grad():
        r_in, r_out, got = read_all(st)
        err_exact = max(float((r_in - torch.as_tensor(v_in, dtype=dt)).abs().max()),
                        float((r_out - torch.as_tensor(v_out, dtype=dt)).abs().max()))
        pfc = ScriptPFC(model)
        err_jump = 0.0
        for l in range(L):
            s = command(model, st, pfc.set(np.full(B, JUMP), items[:, l]))
            err_jump = max(err_jump, float((s.v_in - torch.as_tensor(v_in[:, l], dtype=dt)).abs().max()),
                           float((s.v_out - torch.as_tensor(v_out[:, l], dtype=dt)).abs().max()))
        # one real "stay" (not a departure), then the route walked back with real moves and the write flag on, seeing
        # other objects on every landmark; then every landmark visited once more with yet another object
        idle = IdlePFC(B, model.cortex.n_vocab, dt)
        s, _ = step(model, idle, st, StepInput.make(0, B, move=STAY, write=True))
        other = (items + 37) % cfg.n_items
        none = torch.full((B,), -1, dtype=torch.long)
        for l in range(L - 2, -1, -1):
            mv = torch.as_tensor([move_index(d) for d in routes[:, l] - routes[:, l + 1]])
            for k in range(v3.site_gap):
                obs = torch.as_tensor(other[:, l]) if k == v3.site_gap - 1 else none
                s, _ = step(model, idle, s, StepInput.make(0, B, obs=obs, move=mv, write=True))
        third = (items + 61) % cfg.n_items
        for l in rng.permutation(L):
            s = visit(model, s, pos[:, l], third[:, l])
        r_in2, r_out2, got2 = read_all(s)
    same = torch.equal(s.mem.V_in, st.mem.V_in) and torch.equal(s.mem.V_out, st.mem.V_out)
    return {"routes": B, "L": L, "read_exact_max_err": err_exact, "read_after_jump_max_err": err_jump,
            "items_right": bool((got == items).all()), "heading_synapses_unchanged": bool(same),
            "read_again_max_change": max(float((r_in2 - r_in).abs().max()), float((r_out2 - r_out).abs().max())),
            "contents_were_overwritten": bool((got2 == third).all()),
            "turn_frac": float(np.mean(np.any(v_in[:, 1:-1] != v_out[:, 1:-1], axis=-1)))}


# --- H: noise ---------------------------------------------------------------------------------------------------------

def check_noise(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    """Half of the sites written (a checkerboard), with independent noise at write and at read. A hit: the READ rule
    gives the stored item (blank < 0.5 and the nearest item is right); a blank: blank > 0.5 on an empty site."""
    rng = np.random.default_rng([seed, 34, 8])
    sites = site_positions(v3)
    ij = (sites - v3.site_origin) // v3.site_gap
    written = ij.sum(axis=1) % 2 == 0
    S_w, S_b = sites[written], sites[~written]
    T, nw, nb = prm.noise_trials, int(written.sum()), int((~written).sum())
    E = model.cortex.E
    rows = []
    conds = ([("none", 0.0, 0.0)] + [(f"jitter {j:g}", j, 0.0) for j in prm.noise_jitter]
             + [(f"phase {p:g}", 0.0, p) for p in prm.noise_phase])
    for label, jit, ph in conds:
        def noisy(S):
            pos = np.tile(S, (T, 1)) + jit * rng.standard_normal((T * len(S), 2))
            noise = ph * rng.standard_normal((T * len(S), model.mec.n_pairs)) if ph else None
            g, h = codes_at(model, pos, noise)
            return g.view(T, len(S), -1), h.view(T, len(S), -1)

        items = np.stack([rng.permutation(model.cfg.n_items)[:nw] for _ in range(T)])
        g_w, h_w = noisy(S_w)
        _, h_r = noisy(S_w)
        _, h_b = noisy(S_b)
        hit, strength, blank, b_val = np.empty((T, nw), bool), np.empty((T, nw)), np.empty((T, nb), bool), []
        with torch.no_grad():
            mem = empty_memory(model, T)
            for k in range(nw):
                mem = mem_write(model, mem, g_w[:, k], h_w[:, k], E[torch.as_tensor(items[:, k])])
            for k in range(nw):
                rd = mem_read(model, mem, h_r[:, k])
                hit[:, k] = (rd.blank.numpy() < 0.5) & (model.cortex.nearest(rd.x_rec).numpy() == items[:, k])
                strength[:, k] = 1 - rd.blank.numpy()
            for k in range(nb):
                rd = mem_read(model, mem, h_b[:, k])
                blank[:, k] = rd.blank.numpy() > 0.5
                b_val.append(rd.blank.numpy())
        rows.append({"condition": label, "jitter": jit, "phase": ph, "hit": float(hit.mean()),
                     "strength_median": float(np.median(strength)), "blank": float(blank.mean()),
                     "blank_median": float(np.median(np.stack(b_val)))})
    return {"rows": rows, "n_written": nw, "n_blank": nb}


# --- I: denser landmarks (report only) --------------------------------------------------------------------------------

def check_density(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    cfg = model.cfg
    E = model.cortex.E
    rows = []
    for gap in prm.dense_gaps:
        rng = np.random.default_rng([seed, 34, 9, gap])
        n = prm.dense_side
        lo = rng.integers(4, model.mec.lattice.side - 4 - gap * (n - 1), 2)
        xs, ys = np.meshgrid(lo[0] + gap * np.arange(n), lo[1] + gap * np.arange(n), indexing="ij")
        pos = np.stack([xs.ravel(), ys.ravel()], axis=1)
        items = rng.permutation(cfg.n_items)[:len(pos)]
        with torch.no_grad():
            st = study_places(model, pos, items)
            rd = read_sites(model, st, pos)
            s = command(model, st.expand(len(pos)), ScriptPFC(model).set(np.full(len(pos), JUMP), items))
        p, _ = refine_position(model, s.g, decode_pos(model, s.g).astype(float))
        dist = np.linalg.norm(p - pos, axis=1)
        cos = _cos(rd.x_rec, E[torch.as_tensor(items)])
        rows.append({"gap": gap, "n": int(len(pos)), "read_cos_mean": float(cos.mean()), "read_cos_min": float(cos.min()),
                     "read_item_right": float((model.cortex.nearest(rd.x_rec).numpy() == items).mean()),
                     "not_blank": float((rd.blank.numpy() < 0.5).mean()),
                     "jump_within_half_cell": float((dist < 0.5).mean()), "jump_dist_median": float(np.median(dist))})
    return {"rows": rows}


# --- J: gradients -----------------------------------------------------------------------------------------------------

def check_slope(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    """Every site but sparse_empty of them stored. At each lattice cell between two neighbouring landmarks, the change
    of x_rec predicted by its derivative along the line (one cell times d x_rec / d position) against the change
    after really moving one cell towards the next landmark (v3_m0_check.check_slope, for either CA1 layer)."""
    rng = np.random.default_rng([seed, 34, 10])
    sites = site_positions(v3)
    n = len(sites)
    stored = np.setdiff1d(np.arange(n), rng.choice(n, v3.sparse_empty, replace=False))
    items = rng.permutation(model.cfg.n_items)[:len(stored)]
    g, h = codes_at(model, sites[stored])
    mem = empty_memory(model, 1)
    with torch.no_grad():
        for i in range(len(stored)):
            mem = mem_write(model, mem, g[i:i + 1], h[i:i + 1], model.cortex.E[torch.as_tensor(items[i:i + 1])])
    have = {tuple(sites[s]) for s in stored}
    gap = v3.site_gap
    pairs = []
    for axis in range(2):
        e = np.eye(2, dtype=int)[axis]
        cand = [sites[s] for s in stored if tuple(sites[s] + gap * e) in have]
        for k in rng.permutation(len(cand))[:prm.slope_pairs]:
            pairs.append((cand[k], e))
    mec = model.mec

    def x_rec(p: torch.Tensor) -> torch.Tensor:
        phi = p @ mec.K.T + mec.offset
        code = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1).flatten(1)
        return mem_read(model, mem.expand(len(p)), model.ca3.address(code)).x_rec

    per_offset = {o: {"cos": [], "ratio": [], "true": []} for o in range(gap)}
    for start, e in pairs:
        offs = np.arange(gap)
        p = torch.as_tensor(start[None] + offs[:, None] * e[None], dtype=mec.K.dtype)
        tangent = torch.as_tensor(np.tile(e, (gap, 1)), dtype=p.dtype)
        with torch.no_grad():
            base = x_rec(p)
            true = x_rec(p + tangent) - base
        lin = torch.autograd.functional.jvp(x_rec, p, tangent)[1]
        cos = (lin * true).sum(-1) / (lin.norm(dim=-1) * true.norm(dim=-1) + 1e-12)
        ratio = lin.norm(dim=-1) / (true.norm(dim=-1) + 1e-12)
        for o in offs:
            per_offset[o]["cos"].append(float(cos[o]))
            per_offset[o]["ratio"].append(float(ratio[o]))
            per_offset[o]["true"].append(float(true[o].norm()))
    rows = [{"offset": o, "cos_min": min(v["cos"]), "cos_median": float(np.median(v["cos"])),
             "ratio_min": min(v["ratio"]), "ratio_max": max(v["ratio"]), "ratio_median": float(np.median(v["ratio"])),
             "true_median": float(np.median(v["true"]))} for o, v in per_offset.items()]
    return {"rows": rows, "n_pairs": len(pairs)}


def check_gradients_both(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    return {"step": check_gradients(model, v3, seed, "sites"), "slope": check_slope(model, v3, prm, seed)}


# --- K: two small Turing machines -------------------------------------------------------------------------------------

def read_tape(model: HPCModel, st: State, path: np.ndarray) -> np.ndarray:
    """The item stored at every tape cell, (B, n_cells), read from the memory without moving the head."""
    h = codes_at(model, path)[1]
    B = st.g.shape[0]
    with torch.no_grad():
        return np.stack([model.cortex.nearest(mem_read(model, st.mem, h[c:c + 1].expand(B, -1)).x_rec).numpy()
                         for c in range(len(path))], axis=1)


def check_turing(model: HPCModel, v3: V3M0Params, prm: V34M0Params, seed: int) -> dict:
    """v3_m0_step_check.check_turing on the "sites" layout, for either CA1 layer."""
    cfg = model.cfg
    nv = model.cortex.n_vocab
    rng = np.random.default_rng([seed, 34, 11])
    tm, sym = counter_machine(cfg.n_items, nv)
    nb = v3.tm_bits
    path, stride = tape_path(model, v3, "sites", nb + 2, rng)
    tape0 = np.array([[sym["begin"]] + [sym["zero"]] * nb + [sym["end"]]])
    count = {"n": 0, "right": 0, "first_wrong": None}

    def after(st, head, prev, state):
        if prev[0] == 1 and state[0] == 0:                    # RET -> INC: one increment is complete
            count["n"] += 1
            bits = read_tape(model, st, path)[0, 1:1 + nb]
            ok = bool(np.all(np.isin(bits, [sym["zero"], sym["one"]]))
                      and int(np.sum((bits == sym["one"]) * 2 ** np.arange(nb))) == count["n"])
            count["right"] += int(ok)
            if not ok and count["first_wrong"] is None:
                count["first_wrong"] = count["n"]

    with torch.no_grad():
        res = run_tm(model, tm, path, stride, tape0, 1, max_steps=6 * 2 ** nb, after=after)
    counter = {"increments": 2 ** nb - 1, "completed": count["n"], "right": count["right"],
               "first_wrong": count["first_wrong"], "machine_steps": int(res["steps"][0]),
               "halted_by_overflow": bool(res["state"][0] == 2), "pointer_lost": res["pointer_lost"]}
    tm, sym = palindrome_machine(cfg.n_items, nv)
    pal = []
    for L in v3.tm_lengths:
        rng = np.random.default_rng([seed, 34, 11, L])
        path, stride = tape_path(model, v3, "sites", L + 2, rng)
        n = v3.tm_strings
        s = rng.integers(0, 2, (n, L))
        mirror = np.arange(n) < n // 2
        s[mirror, L - L // 2:] = s[mirror, :L // 2][:, ::-1]
        for i in np.flatnonzero(~mirror):                     # the other half must not be palindromes
            while np.array_equal(s[i], s[i, ::-1]):
                s[i] = rng.integers(0, 2, L)
        truth = np.array([np.array_equal(r, r[::-1]) for r in s])
        letters = np.where(s == 0, sym["a"], sym["b"])
        tape0 = np.concatenate([np.full((n, 1), sym["begin"]), letters, np.full((n, 1), sym["end"])], axis=1)
        with torch.no_grad():
            res = run_tm(model, tm, path, stride, tape0, 0, max_steps=4 * L * L + 40)
        said = res["state"] == sym["accept"]
        decided = np.isin(res["state"], [sym["accept"], sym["reject"]])
        pal.append({"L": L, "n": n, "acc": float(np.mean(decided & (said == truth))),
                    "undecided": int((~decided).sum()), "steps_mean": float(res["steps"].mean()),
                    "pointer_lost": res["pointer_lost"]})
    return {"counter": counter, "palindromes": pal}


# --- all checks of this module ----------------------------------------------------------------------------------------

FNS = {"writes": check_writes, "jumps": check_jumps, "headings": check_headings, "noise": check_noise,
       "density": check_density, "gradients": check_gradients_both, "turing": check_turing}


def run_checks(arm: Arm, v3: V3M0Params, prm: V34M0Params, seed: int, checks=None) -> dict:
    """Results of the checks of this module for one arm and seed, keyed by check name."""
    torch.set_grad_enabled(True)
    model = make_model(arm.cfg, seed)
    return {name: FNS[name](model, v3, prm, seed) for name in CHECKS if checks is None or name in checks}


def evaluate(res: dict, v3: V3M0Params, prm: V34M0Params, arm: Arm) -> dict[str, bool]:
    """Pass / fail of each criterion of spec section 10 present in res (one arm, one seed). Check I is not judged."""
    out = {}
    if "writes" in res:
        r = res["writes"]
        out["B latest content read back everywhere"] = (
            r["first_write_right"] == r["L"] and r["rewrite_all_right"] == r["L"]
            and r["random_read_back"] == r["random_rewrites"]
            and all(v == 1.0 for v in r["random_all_right_after"].values()))
        out["B other places' synapses unchanged bit for bit"] = (r["rewrite_other_synapses_same"]
                                                                and r["random_other_synapses_changed"] == 0)
        out["B same content changes no tensor"] = (r["same_content_untouched"] == r["L"]
                                                  and r["random_same_content_untouched"] == r["random_same_content"])
    if "jumps" in res:
        rows = res["jumps"]["rows"]
        out[f"F lands within {prm.tol_jump_dist:g} cell of the landmark"] = all(
            r["dist_max"] <= prm.tol_jump_dist and r["item_wrong"] == 0 for r in rows)
        out[f"F key cosine at the landing point >= {prm.tol_jump_key:g}"] = all(
            r["key_cos_min"] >= prm.tol_jump_key for r in rows)
        out["F an unbound cue leaves the pointer where it is"] = all(r["unbound_moved"] == 0 for r in rows)
    if "headings" in res:
        r = res["headings"]
        out["G headings read on every landmark equal the route's"] = (
            r["read_exact_max_err"] < prm.tol_heading and r["read_after_jump_max_err"] < prm.tol_heading
            and r["items_right"])
        out["G headings unchanged by rewrites and later passes"] = (r["heading_synapses_unchanged"]
                                                                   and r["contents_were_overwritten"])
    if "noise" in res:
        rows = res["noise"]["rows"]
        out[f"H hits and blanks judged right >= {prm.tol_noise:g}"] = all(
            r["hit"] >= prm.tol_noise and r["blank"] >= prm.tol_noise for r in rows)
    if "gradients" in res:
        g, sl = res["gradients"]["step"], res["gradients"]["slope"]["rows"]
        out["J finite differences = autograd"] = all(v["rel_err"] < prm.tol_fd for v in g["fd"].values())
        out["J gradient reaches the commands"] = g["finite"] and all(v > 0 for v in g["hard_cmd_norm"])
        mid = [r for r in sl if 0 < r["offset"]]
        lo, hi = prm.tol_slope_ratio
        out["J predicted vs real one-cell change: same direction"] = all(r["cos_min"] > prm.tol_slope_cos for r in mid)
        out[f"J predicted vs real one-cell change: ratio in {lo:g} - {hi:g}"] = all(
            lo <= r["ratio_min"] and r["ratio_max"] <= hi for r in mid)
    if "turing" in res:
        c = res["turing"]["counter"]
        out["K counter: every increment right"] = c["right"] == c["increments"] == c["completed"]
        out["K palindromes: every string right"] = all(p["acc"] == 1.0 for p in res["turing"]["palindromes"])
    return out
