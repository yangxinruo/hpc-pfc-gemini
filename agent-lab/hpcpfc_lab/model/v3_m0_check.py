"""v3-M0 checks without training, part 1: the code and the memory measured directly (model spec v3.3 section 10;
the numbering is the specs': v3.1 section 9, v3.2 section 7, v3.3 section 10).

A "code" of the comparison is a ModelConfig with a name: v3.3 (the default, sparse storage), v3.3 with the dense
switch, the v3.2 and v3.1 switch values, and v2.0 (memory "linear") as controls. A check runs in one of two layouts:

    sites   items only on landmark sites, site_gap cells apart (n_sites x n_sites of them); "one tape cell = one site"
    dense   items on neighbouring lattice cells (the v2-M0 rooms and write patterns)

Checks here (slot memory unless said otherwise; v2.0 has its own measure where one exists):

    keys     1''   cosine of the CA1 key h / |h| against distance over all lattice points (any code)
    sparse   1''   sites: M items stored, some sites held empty: own weight on stored sites, a_0 on empty sites, also
                   with the read address off the lattice (check 3); the weights between two neighbouring landmarks
    dense    1'''  the v2-M0 write patterns of a room (plus a checkerboard and the full room), every cell a landmark:
                   own weight on written cells, a_0 on the blank cells next to them; reads off the lattice reported
    recall   2     write L bindings, read them back: nearest(x_rec) and |x_rec|
    conj     9     the query with both pathways on, in the four cases of the spec; soft and "conj" mismatch agree
    fields   12    fields per cell, field radius, active cells per position, silent positions (any code)
    jacobian 13    smallest singular value of d(h / |h|) / d(position) over all lattice points; autograd vs finite
                   differences (any code)
    noise    14    sites: independent noise at write and at read (position jitter, phase noise on each grid wave)
    ghosts   16    store a block, read everywhere at least ghost_min_dist away
    slope    19    sites: between two landmarks, the change of x_rec predicted by the gradient against the change
                   after really moving one cell

For v2.0 (linear memory) "sparse" and "dense" report whether the address novelty nu separates written from blank
places at exact addresses, and "recall" the RLS recall accuracy. The checks through step() are in v3_m0_step_check,
exit 1 (check 15) in v3_m0_exit1.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import ndimage

from hpcpfc_lab.model import fastweights as fwm
from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.ca1_slots import SlotMemory
from hpcpfc_lab.model.config import PRESETS, ModelConfig, load_json, model_config_from_dict
from hpcpfc_lab.model.m0_check import _room_objects
from hpcpfc_lab.model.step import HPCModel
from hpcpfc_lab.model.v2_m0_check import _nu, _P_after, blank_patterns, inside_lower

LAYOUTS = ("sites", "dense")


# --- parameters ----------------------------------------------------------------

@dataclass(frozen=True)
class V3M0Params:
    """Sizes and thresholds of the v3-M0 checks (module docstrings of v3_m0_check and v3_m0_step_check).

    Sites:  site_gap, site_origin, n_sites: landmark sites at site_origin + site_gap * i, i < n_sites, on both axes
    keys:   key_distances; tol_key_ref: allowed |mean cosine along x - reference| (the code's "reference" in the config)
    sparse: sparse_counts items stored with sparse_empty sites held empty (a count equal to all sites: none empty);
            read_offsets: read address off the lattice by this much (16 directions, worst); read_radius: a landmark must
            be readable (a_0 < 0.5, right item) up to this many cells away and not at the midpoint; profile_step: spacing
            of the saved weight profile between two landmarks
    dense:  room_side (15: the v2-M0 patterns), blank_half cells of the "half" pattern
    recall: recall_sparse, recall_dense numbers of bindings
    conj:   conj_pairs pairs of places per seed
    fields: field_rel: a field is a 4-connected region above field_rel x the cell's peak; active_rel: a cell is active
            at a position above active_rel x the position's strongest cell; n_ratemaps cells saved
    jacobian: jac_fd_eps
    noise:  noise_jitter (cells), noise_phase (rad), noise_trials
    ghosts: ghost_block sites per side stored (sites layout), ghost_min_dist, ghost_min_dist_dense
    slope:  slope_pairs landmark pairs along each axis
    Step checks (v3_m0_step_check): jump_blocks (sites per side) / jump_rooms (dense room sides), jump_walk; ow_len,
            ow_first, ow_random; tm_bits, tm_lengths, tm_strings; grad_*; wo_steps, wo_places, wo_items, wo_batch;
            route_lengths, route_n, route_noise, heading_len, heading_routes
    tol_*:  pass thresholds (evaluate() in each module)
    """

    site_gap: int = 8
    site_origin: int = 2
    n_sites: int = 8
    key_distances: tuple[int, ...] = (1, 2, 3, 4, 8, 10)
    tol_key_ref: float = 0.05
    sparse_counts: tuple[int, ...] = (8, 24, 56, 64)
    sparse_empty: int = 8
    read_offsets: tuple[float, ...] = (0.1, 0.25, 0.5)
    read_radius: int = 3
    profile_step: float = 0.25
    room_side: int = 15
    blank_half: int = 112
    recall_sparse: tuple[int, ...] = (8, 24, 48, 64)
    recall_dense: tuple[int, ...] = (25, 81, 100, 225, 400, 512)
    conj_pairs: int = 20
    field_rel: float = 0.2
    active_rel: float = 0.05
    n_ratemaps: int = 6
    jac_fd_eps: float = 1e-6
    noise_jitter: tuple[float, ...] = (0.1, 0.25, 0.5)
    noise_phase: tuple[float, ...] = (0.05, 0.1, 0.2)
    noise_trials: int = 20
    ghost_block: int = 4
    ghost_min_dist: float = 6.0
    ghost_min_dist_dense: float = 10.0
    slope_pairs: int = 6
    jump_blocks: tuple[int, ...] = (3, 5, 8)
    jump_rooms: tuple[int, ...] = (5, 9, 10)
    jump_walk: int = 6
    ow_len: int = 20
    ow_first: int = 5
    ow_random: int = 400
    tm_bits: int = 8
    tm_lengths: tuple[int, ...] = (4, 8, 12, 16)
    tm_strings: int = 200
    grad_batch: int = 2
    grad_logit_scale: float = 3.0
    grad_fd_eps: float = 1e-6
    grad_answer_beta: float = 10.0
    grad_walk_sites: int = 6
    wo_steps: int = 300
    wo_places: int = 12
    wo_items: int = 4
    wo_batch: int = 4
    route_lengths: tuple[int, ...] = (4, 8, 12, 20)
    route_n: int = 200
    route_noise: tuple[float, ...] = (0.0, 0.15, 0.3)
    heading_len: int = 12
    heading_routes: int = 8
    tol_hit_sparse: float = 0.99
    tol_blank_sparse: float = 0.95
    tol_hit_dense: float = 0.95
    tol_blank_dense: float = 0.9
    tol_xrec_norm: float = 0.95
    tol_conj_match: float = 0.05
    tol_conj_other: float = 0.95
    tol_conj_neighbour: float = 0.9
    tol_jacobian: float = 0.3
    tol_jac_fd: float = 1e-6
    tol_noise: float = 0.95
    tol_ghost: float = 0.95
    tol_ghost_dense: float = 0.9
    tol_slope_cos: float = 0.5
    tol_slope_ratio: tuple[float, float] = (0.1, 10.0)
    tol_manifold: float = 1e-6
    tol_n_target: float = 0.05
    tol_fd: float = 1e-6
    tol_route_noise: float = 0.99

    def __post_init__(self):
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, list):
                object.__setattr__(self, f.name, tuple(tuple(x) if isinstance(x, list) else x for x in v))


@dataclass(frozen=True)
class Code:
    """One code of the comparison. layouts: which layouts its checks run in; judged: criteria are evaluated (the
    controls are measured the same way and reported, not judged); reference: numbers of the specs to compare with."""

    name: str
    cfg: ModelConfig
    layouts: tuple[str, ...] = ("sites",)
    judged: bool = True
    reference: dict = field(default_factory=dict)

    @property
    def slots(self) -> bool:
        return self.cfg.memory == "slots"


def load_v3_m0_config(path) -> tuple[list[Code], V3M0Params, list[int], dict]:
    """Codes are given as {"name", "preset" (config.PRESETS), "model" (changes on top), "layouts", "judged",
    "reference"}; "model" at the top level is shared by all codes (applied before the preset)."""
    raw = load_json(path)
    base = {k: v for k, v in raw.get("model", {}).items() if not k.startswith("_")}
    codes = []
    for c in raw["codes"]:
        preset = c.get("preset", "v1.2")
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r} of code {c['name']!r} in {path}")
        cfg = model_config_from_dict({**base, **PRESETS[preset], **c.get("model", {})}, source=f"{path}:{c['name']}")
        layouts = tuple(c.get("layouts", ("sites",)))
        if any(x not in LAYOUTS for x in layouts):
            raise ValueError(f"unknown layout in {layouts} of code {c['name']!r}")
        codes.append(Code(c["name"], cfg, layouts, bool(c.get("judged", True)),
                          {k: v for k, v in c.get("reference", {}).items() if not k.startswith("_")}))
    fields_ = {f.name for f in dataclasses.fields(V3M0Params)}
    kwargs = {k: v for k, v in raw.get("v3_m0", {}).items() if not k.startswith("_")}
    unknown = set(kwargs) - fields_
    if unknown:
        raise ValueError(f"unknown v3_m0 keys in {path}: {sorted(unknown)}")
    return codes, V3M0Params(**kwargs), list(raw["seeds"]), raw


# --- helpers -------------------------------------------------------------------

def make_model(cfg: ModelConfig, seed: int) -> HPCModel:
    return build_model(cfg, seed)


def site_positions(prm: V3M0Params) -> np.ndarray:
    """(n_sites ** 2, 2) integer positions of the landmark sites, index i * n_sites + j."""
    t = prm.site_origin + prm.site_gap * np.arange(prm.n_sites)
    xs, ys = np.meshgrid(t, t, indexing="ij")
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def codes_at(model: HPCModel, pos, phase_noise: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """g (n, N_g) and h (n, N_h) at real positions pos (n, 2); phase_noise (n, n_pairs) is added to the grid phases."""
    mec = model.mec
    p = torch.as_tensor(np.asarray(pos, dtype=np.float64).reshape(-1, 2), dtype=mec.K.dtype)
    phi = p @ mec.K.T + mec.offset
    if phase_noise is not None:
        phi = phi + torch.as_tensor(phase_noise, dtype=phi.dtype)
    g = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1).flatten(1)
    return g, model.ca3.address(g)


def unit_rows(h: torch.Tensor) -> torch.Tensor:
    return h / h.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def store(model: HPCModel, g: torch.Tensor, h: torch.Tensor, x: torch.Tensor) -> tuple[SlotMemory, torch.Tensor]:
    """Write the bindings (h[b, t], g[b, t]) -> x[b, t] one after the other into cleared memories (one per batch
    element; inputs (B, n, .) or (n, .) for a single memory). Returns the memory and cells (B, n): the cell each
    write allocated, -1 where it allocated none (a no-op or an overwrite of a nearby place)."""
    if g.dim() == 2:
        g, h, x = g[None], h[None], x[None]
    mem = model.empty_slots(g.shape[0])
    cells = []
    for t in range(g.shape[1]):
        mem, c = mem.write(h[:, t], g[:, t], x[:, t])
        cells.append(c)
    return mem, torch.stack(cells, dim=1)


def read(mem: SlotMemory, h: torch.Tensor, x: torch.Tensor | None = None, gains=(1.0, 0.0), query=None,
         chunk: int = 256) -> torch.Tensor:
    """Activities (n, N_a + 1) of a batch-1 memory queried at h (n, N_h) (and contents x (n, N_s))."""
    out = []
    with torch.no_grad():
        for i in range(0, len(h), chunk):
            hs = h[i:i + chunk]
            out.append(mem.expand(len(hs)).attend(hs, None if x is None else x[i:i + chunk], gains, query))
    return torch.cat(out)


def own_weight(a: torch.Tensor, cells: torch.Tensor) -> np.ndarray:
    """a[i, 1 + cells[i]], and 0 where cells[i] < 0 (no cell was allocated for that place)."""
    w = a[torch.arange(len(a)), 1 + cells.clamp(min=0)]
    return torch.where(cells >= 0, w, torch.zeros_like(w)).numpy()


def offsets_ring(r: float, n: int = 16) -> np.ndarray:
    ang = 2 * np.pi * np.arange(n) / n
    return r * np.stack([np.cos(ang), np.sin(ang)], axis=1)


def linear_nu(model: HPCModel, h_written: torch.Tensor, h_read: torch.Tensor) -> np.ndarray:
    """Address novelty nu (v1.2 / v2.0's blank signal) at h_read after RLS writes at h_written."""
    delta = model.cfg.rls_delta
    fw = _P_after(model, h_written[None], torch.ones(1, len(h_written), dtype=torch.bool), delta)
    return _nu(fw, h_read[None], delta)[0].numpy()


def linear_recall(model: HPCModel, h: torch.Tensor, items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RLS writes h[t] -> E[items[t]] in order; returns (nearest(s_hat) at every h, |s_hat|)."""
    cfg = model.cfg
    fw = fwm.empty(1, model.n_s, model.n_h, cfg.write_rule, cfg.rls_delta, cfg.torch_dtype)
    X = model.cortex.E[torch.as_tensor(items)]
    on = torch.ones(1, dtype=torch.bool)
    for t in range(len(h)):
        fw = fwm.write(fw, h[t:t + 1], X[t:t + 1], on)
    s_hat = h @ fw.W[0].T
    return model.cortex.nearest(s_hat).numpy(), s_hat.norm(dim=1).numpy()


def separation(written: np.ndarray, blank: np.ndarray, blank_is_high: bool = True) -> dict:
    """One threshold separates the blank signal of written from blank places."""
    if not blank_is_high:
        written, blank = -written, -blank
    return {"written_max": float(written.max()), "blank_min": float(blank.min()),
            "separable": bool(blank.min() > written.max())}


# --- check 1'': keys -----------------------------------------------------------

def check_keys(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    side = model.mec.lattice.side
    pos = model.mec.lattice.all_positions()
    U = unit_rows(codes_at(model, pos)[1])
    Ug = U.view(side, side, -1)
    along = {}
    for axis, name in ((0, "x"), (1, "y")):
        along[name] = {}
        for d in prm.key_distances:
            a, b = (Ug[:-d], Ug[d:]) if axis == 0 else (Ug[:, :-d], Ug[:, d:])
            c = (a * b).sum(-1)
            along[name][d] = {"mean": float(c.mean()), "max": float(c.max()), "min": float(c.min())}
    cos = (U @ U.T).numpy()
    P = pos.astype(np.float32)
    dist = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    at_least = {d: float(cos[dist >= d].max()) for d in prm.key_distances}
    # mean cosine in rings of distance, for the figure
    edges = np.arange(0.5, 20.5, 1.0)
    ring = [float(cos[(dist >= lo) & (dist < lo + 1)].mean()) for lo in edges]
    ring_max = [float(cos[(dist >= lo) & (dist < lo + 1)].max()) for lo in edges]
    return {"along": along, "max_at_least": at_least, "ring_centres": (edges + 0.5).tolist(), "ring_mean": ring,
            "ring_max": ring_max}


# --- check 1'' (sites): hits, blanks, off-lattice reads, the profile between landmarks ---

def check_sparse(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    cfg = model.cfg
    rng = np.random.default_rng([seed, 11])
    sites = site_positions(prm)
    n = len(sites)
    empty = rng.choice(n, prm.sparse_empty, replace=False)
    rest = np.setdiff1d(np.arange(n), empty)
    g_s, h_s = codes_at(model, sites)
    rows, profile = [], None
    for M in prm.sparse_counts:
        stored = np.arange(n) if M >= n else rng.permutation(rest)[:M]
        blank = np.setdiff1d(np.arange(n), stored) if M >= n else empty
        items = rng.permutation(cfg.n_items)[:len(stored)]
        row = {"M": int(len(stored)), "n_blank": int(len(blank))}
        if cfg.memory == "slots":
            mem, cells = store(model, g_s[stored], h_s[stored], model.cortex.E[torch.as_tensor(items)])
            cells = cells[0]
            a = read(mem, h_s[stored])
            w = own_weight(a, cells)
            row.update(n_cells=int(mem.n_used[0]), hit_min=float(w.min()), hit_mean=float(w.mean()),
                       x_rec_right=float(np.mean(model.cortex.nearest(mem.expand(len(a)).read_x(a)).numpy() == items)))
            if len(blank):
                a0 = read(mem, h_s[blank])[:, 0].numpy()
                row.update(blank_min=float(a0.min()), blank_mean=float(a0.mean()))
            off = {}
            for r in prm.read_offsets:
                w_min, b_min = [], []
                for d in offsets_ring(r):
                    w_min.append(own_weight(read(mem, codes_at(model, sites[stored] + d)[1]), cells))
                    if len(blank):
                        b_min.append(read(mem, codes_at(model, sites[blank] + d)[1])[:, 0].numpy())
                w_min = np.min(w_min, axis=0)
                off[f"{r:g}"] = {"hit_min": float(w_min.min())}
                if len(blank):
                    b_min = np.min(b_min, axis=0)
                    # written places read 1 - (own weight) of blank; one threshold on a_0 separates the two
                    off[f"{r:g}"].update(blank_min=float(b_min.min()),
                                         separable=bool(b_min.min() > (1 - w_min).max()))
            row["offset"] = off
            if M == max(m for m in prm.sparse_counts if m < n):
                profile = _profile(model, prm, mem, cells, sites, stored, items)
        else:
            nu_w = linear_nu(model, h_s[stored], h_s[stored])
            row["nu"] = {"written_max": float(nu_w.max())}
            if len(blank):
                row["nu"] = separation(nu_w, linear_nu(model, h_s[stored], h_s[blank]))
        rows.append(row)
    return {"rows": rows, "profile": profile}


def _profile(model, prm, mem, cells, sites, stored, items) -> dict | None:
    """Weights between two neighbouring stored landmarks along x (every lattice cell, and a fine curve)."""
    index = {tuple(sites[s]): k for k, s in enumerate(stored)}
    gap = prm.site_gap
    pair = next(((k, index[(sites[s][0] + gap, sites[s][1])]) for k, s in enumerate(stored)
                 if (sites[s][0] + gap, sites[s][1]) in index), None)
    if pair is None:
        return None
    k0, k1 = pair
    start = sites[stored[k0]].astype(float)

    def weights(offs):
        a = read(mem, codes_at(model, start + np.stack([offs, np.zeros_like(offs)], axis=1))[1])
        x_rec = mem.expand(len(a)).read_x(a)
        return (a[:, 1 + cells[k0]].numpy(), a[:, 1 + cells[k1]].numpy(), a[:, 0].numpy(),
                model.cortex.nearest(x_rec).numpy())

    cells_off = np.arange(0, gap + 1, dtype=float)
    w0, w1, a0, dec = weights(cells_off)
    fine = np.arange(-gap / 2, 1.5 * gap + 1e-9, prm.profile_step)
    f0, f1, fa, _ = weights(fine)
    # every stored landmark read k cells away in each of the four directions (positions inside the square only):
    # the field of a CA1 cell need not be symmetric, since the CA3 centre lattice is shifted against the sites
    side = model.mec.lattice.side
    by_dir = {}
    S = sites[stored]
    for name, e in (("+x", (1, 0)), ("-x", (-1, 0)), ("+y", (0, 1)), ("-y", (0, -1))):
        rows, radius, ok = [], -1, True
        for k in range(gap // 2 + 1):
            P = S + k * np.asarray(e)
            inside = np.all((P >= 0) & (P <= side - 1), axis=1)
            a = read(mem, codes_at(model, P[inside])[1])
            w = own_weight(a, cells[torch.as_tensor(np.flatnonzero(inside))])
            a_null = a[:, 0].numpy()
            rows.append({"k": k, "weight_min": float(w.min()), "weight_mean": float(w.mean()),
                         "a0_max": float(a_null.max()), "a0_mean": float(a_null.mean())})
            ok = ok and a_null.max() < 0.5
            if ok:
                radius = k
        by_dir[name] = {"rows": rows, "readable_radius": radius}
    return {"offsets": cells_off.tolist(), "behind": w0.tolist(), "next": w1.tolist(), "a0": a0.tolist(),
            "decoded_behind": (dec == items[k0]).tolist(), "decoded_next": (dec == items[k1]).tolist(),
            "fine": {"x": fine.tolist(), "behind": f0.tolist(), "next": f1.tolist(), "a0": fa.tolist()},
            "by_direction": by_dir}


# --- check 1''' (dense): the v2-M0 write patterns ------------------------------

def dense_patterns(room: int, rng: np.random.Generator, n_half: int) -> dict:
    """The v2-M0 patterns (tape, gap, block, half) plus a checkerboard and the full room:
    name -> (written (room, room) bool, {category: mask of blank cells})."""
    pats = blank_patterns(room, rng, n_half)
    xs, ys = np.meshgrid(np.arange(room), np.arange(room), indexing="ij")
    checker = (xs + ys) % 2 == 0
    pats["checker"] = (checker, {"other": ~checker})
    pats["full"] = (np.ones((room, room), bool), {})
    return pats


def check_dense(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    cfg = model.cfg
    R = prm.room_side
    rng = np.random.default_rng([seed, 12])
    lo = inside_lower(rng, model.mec.lattice.side, R)
    pats = dense_patterns(R, rng, prm.blank_half)
    xs, ys = np.meshgrid(np.arange(R), np.arange(R), indexing="ij")
    cells_pos = np.stack([xs.ravel(), ys.ravel()], axis=1) + lo
    g_r, h_r = codes_at(model, cells_pos)
    out = {"room_lower": lo.tolist(), "patterns": {}, "maps": {}}
    for name, (written, cats) in pats.items():
        w = written.ravel()
        idx = np.flatnonzero(w)
        row = {"n_written": int(len(idx))}
        if cfg.memory == "slots":
            items = rng.integers(0, cfg.n_items, len(idx))
            mem, cells = store(model, g_r[idx], h_r[idx], model.cortex.E[torch.as_tensor(items)])
            cells = cells[0]
            a = read(mem, h_r)
            hit = own_weight(a[idx], cells)
            row.update(n_cells=int(mem.n_used[0]), hit_min=float(hit.min()), hit_mean=float(hit.mean()),
                       blank={c: {"min": float(a[m.ravel(), 0].min()), "mean": float(a[m.ravel(), 0].mean())}
                              for c, m in cats.items()})
            out["maps"][name] = a[:, 0].numpy().reshape(R, R)
            off = {}
            for r in prm.read_offsets:
                hits, blanks = [], {c: [] for c in cats}
                for d in offsets_ring(r):
                    ao = read(mem, codes_at(model, cells_pos + d)[1])
                    hits.append(own_weight(ao[idx], cells))
                    for c, m in cats.items():
                        blanks[c].append(ao[m.ravel(), 0].numpy())
                off[f"{r:g}"] = {"hit_min": float(np.min(hits)),
                                 "blank_min": {c: float(np.min(v)) for c, v in blanks.items()}}
            row["offset"] = off
        else:
            nu = linear_nu(model, h_r[idx], h_r)
            row["nu"] = {c: separation(nu[w], nu[m.ravel()]) for c, m in cats.items()}
            out["maps"][name] = nu.reshape(R, R)
        out["patterns"][name] = row
    return out


# --- check 2: write and read ---------------------------------------------------

def _snake_cells(L: int, lo: np.ndarray) -> np.ndarray:
    side = int(np.ceil(np.sqrt(L)))
    cells = [(x, y if x % 2 == 0 else side - 1 - y) for x in range(side) for y in range(side)]
    return np.asarray(cells[:L]) + lo


def check_recall(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    cfg = model.cfg
    rows = []
    for L in (prm.recall_sparse if layout == "sites" else prm.recall_dense):
        rng = np.random.default_rng([seed, 13, L, LAYOUTS.index(layout)])
        if layout == "sites":
            pos = site_positions(prm)[rng.permutation(prm.n_sites ** 2)[:L]]
        else:
            side = int(np.ceil(np.sqrt(L)))
            pos = _snake_cells(L, inside_lower(rng, model.mec.lattice.side, side))
        if L > cfg.n_a and cfg.memory == "slots":
            continue
        items = _room_objects(rng, cfg.n_items, (1, L), distinct=L <= cfg.n_items)[0]
        g, h = codes_at(model, pos)
        if cfg.memory == "slots":
            mem, cells = store(model, g, h, model.cortex.E[torch.as_tensor(items)])
            a = read(mem, h)
            x_rec = mem.expand(len(a)).read_x(a)
            pred, norm = model.cortex.nearest(x_rec).numpy(), x_rec.norm(dim=1).numpy()
            extra = {"n_cells": int(mem.n_used[0])}
        else:
            pred, norm = linear_recall(model, h, items)
            extra = {}
        rows.append({"L": int(L), "acc": float(np.mean(pred == items)), "norm_min": float(norm.min()),
                     "norm_mean": float(norm.mean()), **extra})
    return {"rows": rows}


# --- check 9: the query with both pathways on ----------------------------------

def check_conj(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    """Per pair of neighbouring places (p0, p1): item A is stored at p0 and item B at a third place. Cases:
    match (at p0, content A), other (at p0, content B), blank (at an empty place far away, content A), neighbour (at
    p1, empty, next to p0 which stores the same content A)."""
    rng = np.random.default_rng([seed, 19, LAYOUTS.index(layout)])
    side = model.mec.lattice.side
    E = model.cortex.E
    step_ = prm.site_gap if layout == "sites" else 1
    cases = {k: [] for k in ("match", "other", "blank", "neighbour")}
    soft = {k: [] for k in cases}
    for _ in range(prm.conj_pairs):
        if layout == "sites":
            s = site_positions(prm)
            i = rng.integers(0, len(s))
            p0 = s[i]
            nb = [q for q in (p0 + [step_, 0], p0 - [step_, 0], p0 + [0, step_], p0 - [0, step_])
                  if np.all((q >= prm.site_origin) & (q <= s.max()))]
            p1 = nb[rng.integers(len(nb))]
            others = [q for q in s if np.abs(q - p0).sum() > 2 * step_]
            p2, p3 = (others[k] for k in rng.choice(len(others), 2, replace=False))
        else:
            p0 = rng.integers(8, side - 8, 2)
            p1 = p0 + np.array([(1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(4)])
            p2, p3 = p0 + np.array([6, 5]), p0 - np.array([5, 6])
        A, B = rng.choice(model.cfg.n_items, 2, replace=False)
        g, h = codes_at(model, np.stack([p0, p2]))
        mem, _ = store(model, g, h, E[torch.as_tensor([A, B])])
        _, hq = codes_at(model, np.stack([p0, p0, p3, p1]))
        xq = E[torch.as_tensor([A, B, A, A])]
        ab = read(mem, hq, xq, (1.0, 1.0), "conj")[:, 0].numpy()
        ap = read(mem, hq)
        n_soft = mem.expand(4).mismatch(ap, xq).numpy()
        for k, name in enumerate(cases):
            cases[name].append(float(ab[k]))
            soft[name].append(float(n_soft[k]))
    out = {name: {"conj_min": min(v), "conj_max": max(v), "soft_min": min(soft[name]), "soft_max": max(soft[name]),
                  "same_side": bool(np.all((np.asarray(v) > 0.5) == (np.asarray(soft[name]) > 0.5))),
                  "max_abs_diff": float(np.max(np.abs(np.asarray(v) - np.asarray(soft[name]))))}
           for name, v in cases.items()}
    return out


# --- check 12: place fields and coverage ---------------------------------------

def check_fields(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    side = model.mec.lattice.side
    H = codes_at(model, model.mec.lattice.all_positions())[1].numpy().reshape(side, side, -1)
    peak_cell = H.max(axis=(0, 1))
    on = np.flatnonzero(peak_cell > 0)
    n_rel = np.array([ndimage.label(H[..., i] > prm.field_rel * peak_cell[i])[1] for i in on])
    n_any = np.array([ndimage.label(H[..., i] > 0)[1] for i in on])
    # field radius from the area above threshold, for cells whose field is not cut by the border
    area = (H[..., on] > 0).sum(axis=(0, 1))
    border = np.concatenate([H[0], H[-1], H[:, 0], H[:, -1]])[:, on].max(axis=0) > 0
    radius = np.sqrt(area[~border] / np.pi) if np.any(~border) else np.array([np.nan])
    peak_pos = H.max(axis=-1)
    active = (H > prm.active_rel * peak_pos[..., None]).sum(-1)
    nonzero = (H > 0).sum(-1)
    total = H.sum(-1)
    rng = np.random.default_rng([seed, 22])
    inner = on[~border] if np.any(~border) else on
    cells = rng.choice(inner, min(prm.n_ratemaps, len(inner)), replace=False)
    centre = np.array([side // 2, side // 2])
    out = {"n_cells": int(H.shape[-1]), "cells_with_a_field": int(len(on)),
           "fields_per_cell": float(n_rel.mean()), "fields_max": int(n_rel.max()),
           "single_frac": float(np.mean(n_rel == 1)),
           "fields_per_cell_any": float(n_any.mean()), "fields_max_any": int(n_any.max()),
           "radius_mean": float(np.nanmean(radius)), "radius_min": float(np.nanmin(radius)),
           "radius_max": float(np.nanmax(radius)),
           "active_mean": float(active.mean()), "active_min": int(active.min()), "active_max": int(active.max()),
           "nonzero_min": int(nonzero.min()), "nonzero_max": int(nonzero.max()),
           "active_frac": float(active.mean() / H.shape[-1]),
           "silent_positions": int(np.sum(nonzero == 0)), "total_min_over_max": float(total.min() / total.max()),
           "ratemap_cells": cells.tolist(), "ratemaps": H[..., cells],
           "population_at_centre": H[centre[0], centre[1]]}
    fixed_centres = getattr(model, "ca3_centres", None)
    if fixed_centres is not None:
        out["centres"] = fixed_centres
    return out


# --- check 13: the gradient through CA3 ----------------------------------------

def _key_of(model: HPCModel, p: torch.Tensor) -> torch.Tensor:
    mec = model.mec
    phi = p @ mec.K.T + mec.offset
    g = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1).flatten(1)
    h = model.ca3.address(g)
    return h / torch.sqrt((h * h).sum(dim=-1, keepdim=True) + 1e-24)


def check_jacobian(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    """J = d(h / |h|) / d(position), (N_h, 2) per lattice point: forward-mode autograd against central differences."""
    pos = torch.as_tensor(model.mec.lattice.all_positions(), dtype=model.mec.K.dtype)
    f = lambda p: _key_of(model, p)
    cols, fd = [], []
    eps = prm.jac_fd_eps
    for ax in range(2):
        e = torch.zeros_like(pos)
        e[:, ax] = 1.0
        cols.append(torch.func.jvp(f, (pos,), (e,))[1])
        with torch.no_grad():
            fd.append((f(pos + eps * e) - f(pos - eps * e)) / (2 * eps))
    J, J_fd = torch.stack(cols, dim=-1), torch.stack(fd, dim=-1)              # (n_pos, N_h, 2)
    sv = torch.linalg.svdvals(J)                                              # (n_pos, 2), descending
    col = J.norm(dim=1)                                                       # (n_pos, 2): |dkey/dx|, |dkey/dy|
    smin, sens = sv[:, 1].numpy(), col.min(dim=1).values.numpy()
    return {"sv_min": float(smin.min()), "sv_median": float(np.median(smin)),
            "sensitivity_min": float(sens.min()), "sensitivity_median": float(np.median(sens)),
            "fd_max_abs_err": float((J - J_fd).abs().max()), "sv_min_map": smin.reshape(model.mec.lattice.side, -1)}


# --- check 14: off the lattice and noise (sites) --------------------------------

def check_noise(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    """Half of the sites written (a checkerboard), with independent noise at write and at read. A hit counts when
    the place's own cell holds more than half of the weight, a blank when a_0 > 0.5 (the READ rule)."""
    rng = np.random.default_rng([seed, 24])
    sites = site_positions(prm)
    ij = (sites - prm.site_origin) // prm.site_gap
    written = (ij.sum(axis=1) % 2 == 0)
    S_w, S_b = sites[written], sites[~written]
    T, nw, nb = prm.noise_trials, int(written.sum()), int((~written).sum())
    n_pairs = model.mec.n_pairs
    E = model.cortex.E
    rows = []
    conds = ([("none", 0.0, 0.0)] + [(f"jitter {j:g}", j, 0.0) for j in prm.noise_jitter]
             + [(f"phase {p:g}", 0.0, p) for p in prm.noise_phase])
    for label, jit, ph in conds:
        def noisy(S):
            pos = np.tile(S, (T, 1)) + jit * rng.standard_normal((T * len(S), 2))
            noise = ph * rng.standard_normal((T * len(S), n_pairs)) if ph else None
            g, h = codes_at(model, pos, noise)
            return g.view(T, len(S), -1), h.view(T, len(S), -1)

        items = np.stack([rng.permutation(model.cfg.n_items)[:nw] for _ in range(T)])
        g_w, h_w = noisy(S_w)
        mem, cells = store(model, g_w, h_w, E[torch.as_tensor(items)])
        _, h_r = noisy(S_w)
        _, h_b = noisy(S_b)
        own, a0 = np.empty((T, nw)), np.empty((T, nb))
        with torch.no_grad():
            for k in range(nw):
                a = mem.attend(h_r[:, k], None)
                own[:, k] = own_weight(a, cells[:, k])
            for k in range(nb):
                a0[:, k] = mem.attend(h_b[:, k], None)[:, 0].numpy()
        rows.append({"condition": label, "jitter": jit, "phase": ph, "hit": float(np.mean(own > 0.5)),
                     "hit_median": float(np.median(own)), "blank": float(np.mean(a0 > 0.5)),
                     "blank_median": float(np.median(a0)), "cells_min": int(mem.n_used.min())})
    return {"rows": rows, "n_written": nw, "n_blank": nb}


# --- check 16: far ghosts -------------------------------------------------------

def check_ghosts(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    rng = np.random.default_rng([seed, 26, LAYOUTS.index(layout)])
    side = model.mec.lattice.side
    if layout == "sites":
        sites = site_positions(prm).reshape(prm.n_sites, prm.n_sites, 2)
        stored = sites[:prm.ghost_block, :prm.ghost_block].reshape(-1, 2)
        dmin = prm.ghost_min_dist
    else:
        lo = np.array([3, 3])
        xs, ys = np.meshgrid(np.arange(prm.room_side), np.arange(prm.room_side), indexing="ij")
        stored = np.stack([xs.ravel(), ys.ravel()], axis=1) + lo
        dmin = prm.ghost_min_dist_dense
    items = rng.integers(0, model.cfg.n_items, len(stored))
    g, h = codes_at(model, stored)
    mem, _ = store(model, g, h, model.cortex.E[torch.as_tensor(items)])
    pos = model.mec.lattice.all_positions()
    d = np.sqrt(((pos[:, None, :] - stored[None, :, :]) ** 2).sum(-1)).min(axis=1)
    far = d >= dmin
    a0 = read(mem, codes_at(model, pos)[1])[:, 0].numpy()
    return {"n_stored": int(len(stored)), "n_cells": int(mem.n_used[0]), "n_far": int(far.sum()),
            "min_dist": float(dmin), "blank_min": float(a0[far].min()), "blank_mean": float(a0[far].mean()),
            "a0_map": a0.reshape(side, side)}


# --- check 19: the gradient between two landmarks ------------------------------

def check_slope(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    """Every site but sparse_empty of them stored. At each lattice cell between two neighbouring landmarks, the change
    of x_rec predicted by its derivative along the line (one cell times d x_rec / d position) against the change after
    really moving one cell towards the next landmark."""
    rng = np.random.default_rng([seed, 29])
    sites = site_positions(prm)
    n = len(sites)
    stored = np.setdiff1d(np.arange(n), rng.choice(n, prm.sparse_empty, replace=False))
    items = rng.permutation(model.cfg.n_items)[:len(stored)]
    g, h = codes_at(model, sites[stored])
    mem, _ = store(model, g, h, model.cortex.E[torch.as_tensor(items)])
    have = {tuple(sites[s]) for s in stored}
    gap = prm.site_gap
    pairs = []
    for axis in range(2):
        e = np.eye(2, dtype=int)[axis]
        cand = [sites[s] for s in stored if tuple(sites[s] + gap * e) in have]
        for k in rng.permutation(len(cand))[:prm.slope_pairs]:
            pairs.append((cand[k], e))

    def x_rec(p: torch.Tensor) -> torch.Tensor:
        key = _key_of(model, p)
        m = mem.expand(len(p))
        return m.read_x(m.attend(key, None))

    per_offset = {o: {"cos": [], "ratio": [], "true": []} for o in range(gap)}
    for start, e in pairs:
        offs = np.arange(gap)
        p = torch.as_tensor(start[None] + offs[:, None] * e[None], dtype=model.mec.K.dtype)
        tangent = torch.as_tensor(np.tile(e, (gap, 1)), dtype=p.dtype)
        with torch.no_grad():
            base = x_rec(p)
            true = x_rec(p + tangent) - base
        lin = torch.func.jvp(x_rec, (p,), (tangent,))[1]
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


# --- all checks of this module --------------------------------------------------

ANY_CODE = ("keys", "fields", "jacobian")
SITES_ONLY = ("sparse", "noise", "slope")
DENSE_ONLY = ("dense",)
BOTH = ("recall", "conj", "ghosts")
STATIC_CHECKS = ANY_CODE + SITES_ONLY + DENSE_ONLY + BOTH


def run_static(code: Code, prm: V3M0Params, seed: int, checks=None) -> dict:
    """Results of the checks of this module for one code and seed: name -> result; layout-dependent checks are keyed
    "<name>/<layout>"."""
    torch.set_grad_enabled(True)
    model = make_model(code.cfg, seed)
    want = STATIC_CHECKS if checks is None else [c for c in STATIC_CHECKS if c in checks]
    slots = code.slots
    out = {}
    for name in want:
        if name == "keys":
            out[name] = check_keys(model, prm, seed)
        elif name == "fields":
            out[name] = check_fields(model, prm, seed)
        elif name == "jacobian":
            out[name] = check_jacobian(model, prm, seed)
        elif name == "sparse" and "sites" in code.layouts:
            out[name] = check_sparse(model, prm, seed)
        elif name == "dense" and "dense" in code.layouts:
            out[name] = check_dense(model, prm, seed)
        elif name in ("noise", "slope") and "sites" in code.layouts and slots:
            out[name] = (check_noise if name == "noise" else check_slope)(model, prm, seed)
        elif name in BOTH:
            for layout in code.layouts:
                if name == "recall":
                    out[f"{name}/{layout}"] = check_recall(model, prm, seed, layout)
                elif slots:
                    fn = check_conj if name == "conj" else check_ghosts
                    out[f"{name}/{layout}"] = fn(model, prm, seed, layout)
    return out


def evaluate_static(res: dict, prm: V3M0Params, code: Code) -> dict[str, bool]:
    """Pass / fail of each criterion present in res (one code, one seed). Criteria that compare with numbers of the
    specs need those numbers in code.reference."""
    out = {}
    ref = code.reference
    if "keys" in res and "key_cos_x" in ref:
        along = res["keys"]["along"]["x"]
        out["1''_key_cosine_matches_spec"] = all(abs(along[int(d)]["mean"] - v) <= prm.tol_key_ref
                                                 for d, v in ref["key_cos_x"].items())
    if "keys" in res and "key_max_at_least" in ref:
        most = res["keys"]["max_at_least"]
        out["1'_key_max_cosine_matches_spec"] = all(abs(most[int(d)] - v) <= prm.tol_key_ref
                                                    for d, v in ref["key_max_at_least"].items())
    if "sparse" in res and code.slots:
        rows = res["sparse"]["rows"]
        out["1''_hit_on_stored_sites"] = all(r["hit_min"] >= prm.tol_hit_sparse for r in rows)
        out["1''_blank_on_empty_sites"] = all(r["blank_min"] >= prm.tol_blank_sparse for r in rows if r["n_blank"])
        r0 = f"{min(prm.read_offsets):g}"
        out["3_blank_separable_off_lattice"] = all(r["offset"][r0]["separable"] for r in rows if r["n_blank"])
        p = res["sparse"]["profile"]
        if p is not None:
            gap, rad = prm.site_gap, prm.read_radius
            # readable = not BLANK by the READ rule (a_0 < 0.5), from every landmark, in each of the four directions
            out["1''_landmark_readable_within_radius"] = all(d["readable_radius"] >= rad
                                                             for d in p["by_direction"].values())
            out["1''_blank_midway_between_landmarks"] = bool(p["a0"][gap // 2] > 0.5)
    if "dense" in res and code.slots:
        pats = res["dense"]["patterns"]
        out["1'''_dense_hit"] = all(r["hit_min"] >= prm.tol_hit_dense for r in pats.values())
        out["1'''_dense_blank_next_to_written"] = all(b["min"] >= prm.tol_blank_dense
                                                      for r in pats.values() for b in r["blank"].values())
    for layout in LAYOUTS:
        k = f"recall/{layout}"
        if k in res:
            rows = res[k]["rows"]
            out[f"2_recall_all_right_{layout}"] = all(r["acc"] == 1.0 for r in rows)
            out[f"2_recall_norm_{layout}"] = all(r["norm_min"] >= prm.tol_xrec_norm for r in rows)
        k = f"conj/{layout}"
        if k in res:
            r = res[k]
            out[f"9_conj_four_cases_{layout}"] = (r["match"]["conj_max"] <= prm.tol_conj_match
                                                  and r["other"]["conj_min"] >= prm.tol_conj_other
                                                  and r["blank"]["conj_min"] >= prm.tol_conj_other
                                                  and r["neighbour"]["conj_min"] >= prm.tol_conj_neighbour)
            out[f"9_conj_agrees_with_soft_{layout}"] = all(r[c]["same_side"] for c in ("match", "other", "blank"))
        k = f"ghosts/{layout}"
        if k in res:
            tol = prm.tol_ghost if layout == "sites" else prm.tol_ghost_dense
            out[f"16_no_far_ghosts_{layout}"] = res[k]["blank_min"] >= tol
    if "fields" in res and "field_radius" in ref:
        r = res["fields"]
        out["12_one_field_per_cell"] = r["fields_max"] == 1
        out["12_field_radius"] = abs(r["radius_mean"] - ref["field_radius"]) <= ref.get("field_radius_tol", 0.5)
        out["12_active_cells_per_position"] = (r["active_min"] >= ref["active_min"]
                                               and r["active_max"] <= ref["active_max"])
        out["12_no_silent_position"] = r["silent_positions"] == 0
    if "jacobian" in res:
        r = res["jacobian"]
        out["13_key_jacobian_min"] = r["sv_min"] >= prm.tol_jacobian
        out["13_autograd_equals_fd"] = r["fd_max_abs_err"] <= prm.tol_jac_fd
    if "noise" in res:
        out["14_hit_and_blank_under_noise"] = all(r["hit"] >= prm.tol_noise and r["blank"] >= prm.tol_noise
                                                  for r in res["noise"]["rows"])
    if "slope" in res:
        lo, hi = prm.tol_slope_ratio
        rows = [r for r in res["slope"]["rows"] if r["offset"] > 0]            # offset 0 is the top of the field
        out["19_gradient_direction_between_landmarks"] = all(r["cos_min"] >= prm.tol_slope_cos for r in rows)
        out["19_gradient_size_between_landmarks"] = all(lo <= r["ratio_min"] and r["ratio_max"] <= hi for r in rows)
    return out
