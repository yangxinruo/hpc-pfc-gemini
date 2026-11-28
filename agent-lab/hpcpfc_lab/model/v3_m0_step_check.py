"""v3-M0 checks without training, part 2: everything here runs through the complete step() (model spec v3.3
section 10; numbering of the specs: v3.1 section 9, v3.3 section 10). Parameters: v3_m0_check.V3M0Params.

    jumps      4   every stored item as a cue jumps to its own place (decode = nearest lattice point), lands on the
                   code manifold, the mismatch n at the target is ~0; then a random commanded walk; a cue that was
                   never stored leaves the pointer where it is
    overwrite  5   ow_len places written, one rewritten, then ow_random random rewrites: the latest content is read
                   back everywhere; the synapses of the other cells do not change by a bit
    turing     6   two small Turing machines with the memory as the tape, scripted controllers, PFC's write (step 2b):
                   a tm_bits-bit binary counter (2 ** tm_bits - 1 increments) and palindromes by marking
    gradients  7   "jump to X, then walk +x", the answer read from x_rec: relaxed forward, autograd against finite
                   differences; hard forward, the size of the gradient on each logit
    writes     10  random sequences of percept writes (the same content again, another content, a new place): the
                   memory equals that of the plain rule of v3.0 ("a place that is hit is overwritten, else a cell is
                   allocated"), and a write of the content already stored changes no tensor
    headings   17  routes over the sites: every landmark's stored entry and departure heading equal the route's;
                   overwriting contents and passing again leave them unchanged
    routes     18  a scripted controller that reads nothing but the CA1 readouts (x_rec, a_0, the headings) follows
                   the route forward (departure headings) and backward (entry headings reversed), with and without
                   aligning on each landmark by a jump, with position noise on every step

Layouts as in v3_m0_check: "sites" (one tape cell = one landmark site, site_gap unit moves apart) or "dense". Places
are visited by putting MEC on a position (place(): the animal is carried there) and stepping with a real "stay"; the
routes of checks 17 and 18 are walked cell by cell with real moves. v2.0 (linear memory) runs jumps, overwrite and
gradients as a control. The random routes here are a minimal stand-in; the tasks of task spec v2.0 come in v3-M1.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from hpcpfc_lab.model.m0_check import _room_objects
from hpcpfc_lab.model.mec import JUMP, MOVES, N_COMMANDS, STAY, move_index
from hpcpfc_lab.model.pfc import IdlePFC, PFCOut, onehot_logits
from hpcpfc_lab.model.step import HPCModel, State, StepInput, step
from hpcpfc_lab.model.v2_m0_check import UNIT_MOVES, inside_lower, refine_position, walk_inside
from hpcpfc_lab.model.v3_m0_check import LAYOUTS, Code, V3M0Params, codes_at, make_model, read, site_positions

VEL = np.asarray(MOVES)                                       # (N_MOVES, 2)


# --- driving the model ---------------------------------------------------------

class ScriptPFC:
    """A controller whose output is set from outside before each step (scripted controllers)."""

    n_neurons = 0

    def __init__(self, model: HPCModel):
        self.n_vocab, self.dtype = model.cortex.n_vocab, model.cfg.torch_dtype
        self.out = None

    def set(self, cmd, cue, gate=None) -> ScriptPFC:
        """cmd (B,) command indices, cue (B,) item indices, gate (B,) bool write gate (None: PFC does not write)."""
        cmd, cue = torch.as_tensor(np.asarray(cmd)), torch.as_tensor(np.asarray(cue))
        w = None if gate is None else onehot_logits(torch.as_tensor(np.asarray(gate)).long(), 2, dtype=self.dtype)
        self.out = PFCOut(onehot_logits(cmd, N_COMMANDS, dtype=self.dtype),
                          onehot_logits(cue, self.n_vocab, dtype=self.dtype), w_logits=w)
        return self

    def __call__(self, state, inp) -> PFCOut:
        return self.out


def place(model: HPCModel, st: State, pos) -> State:
    """st with MEC put on positions pos (B, 2) (the animal is carried there; not a departure from a new landmark)."""
    g = model.mec.encode(np.asarray(pos).reshape(-1, 2))
    h = model.ca3.address(g)
    changes = {"g": g, "h": h}
    if st.new_cell is not None:
        changes["new_cell"] = torch.full_like(st.new_cell, -1)
    if st.ca1_a is not None:
        changes["ca1_a"] = model.ca1_activity(h)
    return dataclasses.replace(st, **changes)


def visit(model: HPCModel, st: State, pos, obs=-1, write: bool = True) -> State:
    """Carry to pos (B, 2) and take one step there with a real "stay": observe obs (B,) or -1, percept write on."""
    st = place(model, st, pos)
    B = st.g.shape[0]
    obs = torch.as_tensor(np.broadcast_to(np.asarray(obs), (B,)).copy(), dtype=torch.long)
    st, _ = step(model, IdlePFC(B, model.cortex.n_vocab, model.cfg.torch_dtype), st,
                 StepInput.make(0, B, obs=obs, move=STAY, write=write))
    return st


def study_places(model: HPCModel, pos: np.ndarray, items: np.ndarray) -> State:
    """Visit the places pos (n, 2) in order, observing items (B, n) (or (n,) for one episode)."""
    items = np.asarray(items).reshape(-1, len(pos))
    B = len(items)
    st = model.init_state(np.tile(pos[0], (B, 1)))
    for k, p in enumerate(pos):
        st = visit(model, st, np.tile(p, (B, 1)), items[:, k])
    return st


def command(model: HPCModel, st: State, pfc: ScriptPFC, drift: torch.Tensor | None = None) -> State:
    """One query step: no observation, no real move, PFC's command acts."""
    inp = StepInput.make(0, st.g.shape[0])
    if drift is not None:
        inp = dataclasses.replace(inp, drift=drift)
    return step(model, pfc, st, inp)[0]


def decode_pos(model: HPCModel, g: torch.Tensor) -> np.ndarray:
    return model.mec.lattice.unflatten(model.mec.decode(g))


def n_slot_units(model: HPCModel, n: torch.Tensor) -> np.ndarray:
    """The mismatch on the slot memory's scale: n itself with the slots; with the linear memory n = |e|^2 / N_s, and
    |x - x_rec|^2 ~ 2 n_slots for unit-norm contents, so n N_s / 2."""
    v = n.detach().numpy()
    return v if model.cfg.memory == "slots" else v * model.n_s / 2


def layout_places(model: HPCModel, prm: V3M0Params, layout: str, side: int, rng) -> np.ndarray:
    """side x side places with the layout's spacing at a random location: (side ** 2, 2), index i * side + j."""
    if layout == "sites":
        lo = rng.integers(0, prm.n_sites - side + 1, 2)
        t = prm.site_origin + prm.site_gap * np.arange(side)
        xs, ys = np.meshgrid(t + prm.site_gap * lo[0], t + prm.site_gap * lo[1], indexing="ij")
    else:
        lo = inside_lower(rng, model.mec.lattice.side, side)
        xs, ys = np.meshgrid(lo[0] + np.arange(side), lo[1] + np.arange(side), indexing="ij")
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def snake_order(side: int) -> np.ndarray:
    """Indices into a side x side block (i * side + j) along a snake: consecutive places are neighbours."""
    return np.array([i * side + (j if i % 2 == 0 else side - 1 - j) for i in range(side) for j in range(side)])


# --- check 4: jumps ------------------------------------------------------------

def check_jumps(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    cfg = model.cfg
    side_len = model.mec.lattice.side
    rows = []
    for side in (prm.jump_blocks if layout == "sites" else prm.jump_rooms):
        rng = np.random.default_rng([seed, 4, side, LAYOUTS.index(layout)])
        pos = layout_places(model, prm, layout, side, rng)
        L = len(pos)
        items = _room_objects(rng, cfg.n_items, (1, L), distinct=True)[0]
        st = study_places(model, pos, items)
        pfc = ScriptPFC(model)
        n_stored = int(st.mem.n_used[0]) if st.mem is not None else L
        ex = st.expand(L)
        s = command(model, ex, pfc.set(np.full(L, JUMP), items))
        right = np.all(decode_pos(model, s.g) == pos, axis=1)
        err = (s.g - model.mec.encode(pos)).norm(dim=1).detach().numpy()
        _, off = refine_position(model, s.g, decode_pos(model, s.g).astype(float))
        n_t = n_slot_units(model, s.n)
        wmoves, wpos = walk_inside(rng, pos, prm.jump_walk, side_len, UNIT_MOVES)
        w = s
        for t in range(prm.jump_walk):
            w = command(model, w, pfc.set(wmoves[t], items))
        err_w = (w.g - model.mec.encode(wpos[-1])).norm(dim=1).detach().numpy()
        walk_right = np.all(decode_pos(model, w.g) == wpos[-1], axis=1)
        unbound = np.setdiff1d(np.arange(model.cortex.n_vocab), items)
        eu = st.expand(len(unbound))
        u = command(model, eu, pfc.set(np.full(len(unbound), JUMP), unbound))
        stay = np.all(decode_pos(model, u.g) == decode_pos(model, eu.g), axis=1)
        moved = (u.g - eu.g).norm(dim=1).detach().numpy()
        rows.append({"side": side, "L": L, "n_cells": n_stored, "n_wrong": int((~right).sum()),
                     "err_jump_max": float(err.max()), "err_jump_median": float(np.median(err)),
                     "off_manifold_max": float(off.max()), "off_manifold_median": float(np.median(off)),
                     "n_target_max": float(n_t[right].max()) if right.any() else float("nan"),
                     "n_target_median": float(np.median(n_t[right])) if right.any() else float("nan"),
                     "walk_err_growth_max": float(np.abs(err_w - err).max()),
                     "walk_right_given_jump_right": float(walk_right[right].mean()) if right.any() else 0.0,
                     "n_unbound": int(len(unbound)), "unbound_moved": int((~stay).sum()),
                     "unbound_dg_max": float(moved.max()),
                     "n_unbound_cue_median": float(np.median(n_slot_units(model, u.n)))})
    return {"rows": rows}


# --- check 5: overwrites -------------------------------------------------------

def check_overwrite(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    cfg = model.cfg
    slots = cfg.memory == "slots"
    rng = np.random.default_rng([seed, 5, LAYOUTS.index(layout)])
    side = int(np.ceil(np.sqrt(prm.ow_len)))
    pos = layout_places(model, prm, layout, side, rng)[snake_order(side)][:prm.ow_len]
    L = len(pos)
    content = rng.integers(0, cfg.n_items, L)
    st = study_places(model, pos, content)

    def read_back(state, k):
        return int(model.cortex.nearest(visit(model, state, pos[k:k + 1], -1, write=False).x_rec)[0])

    def rewrite(state, k, item):
        """Returns the new state and whether any synapse of another cell changed (slots)."""
        new = visit(model, state, pos[k:k + 1], item)
        if not slots:
            return new, False
        a, b = state.mem, new.mem
        cell = int(read(a, state_h[k:k + 1])[0, 1:].argmax())
        others = torch.arange(a.n_a) != cell
        changed = not torch.equal(a.K_x[0, others], b.K_x[0, others])
        for name, t in a.tensors().items():
            if name != "K_x":
                changed |= not (b.tensors()[name] is t or torch.equal(b.tensors()[name], t))
        return new, changed

    state_h = codes_at(model, pos)[1]
    k0 = prm.ow_first - 1                                     # "rewrite the 5th cell"
    new_item = int((content[k0] + 1 + rng.integers(0, cfg.n_items - 1)) % cfg.n_items)
    st, changed = rewrite(st, k0, new_item)
    content[k0] = new_item
    first_ok = read_back(st, k0) == new_item
    all_after_first = int(np.sum([read_back(st, k) == content[k] for k in range(L)]))
    n_changed, n_readback, n_noop_same = int(changed), 0, 0
    for _ in range(prm.ow_random):
        k, item = int(rng.integers(L)), int(rng.integers(cfg.n_items))
        before = st.mem
        st, changed = rewrite(st, k, item)
        if slots and item == content[k]:
            n_noop_same += int(st.mem is before)
        content[k] = item
        n_changed += int(changed)
        n_readback += int(read_back(st, k) == item)
    final = int(np.sum([read_back(st, k) == content[k] for k in range(L)]))
    return {"L": L, "first_rewrite_read_back": bool(first_ok), "all_right_after_first": all_after_first,
            "random_rewrites": prm.ow_random, "read_back_right": n_readback, "final_right": final,
            "other_cells_changed": n_changed, "same_content_left_memory_untouched": n_noop_same,
            "n_cells": int(st.mem.n_used[0]) if slots else None}


# --- check 6: two small Turing machines ----------------------------------------

class TuringMachine:
    """A table-driven machine over symbols that are vocabulary items. table: {(state, symbol): (write, move, next)}
    with symbol a vocabulary index or "other" (any symbol without a row, or a blank read), write a vocabulary index or
    None, move in (-1, 0, +1). States are integers; 0 is the start state."""

    def __init__(self, n_states: int, symbols: list[int], table: dict, halting: set[int], n_vocab: int):
        self.symbols = list(symbols)
        ns = len(symbols)
        self.error = n_states                                  # an extra halting state for undefined transitions
        self.col = np.full(n_vocab, ns)
        self.col[self.symbols] = np.arange(ns)
        self.write = np.full((n_states + 1, ns + 1), -1)
        self.move = np.zeros((n_states + 1, ns + 1), dtype=np.int64)
        self.next = np.full((n_states + 1, ns + 1), self.error)
        for (q, s), (w, m, nx) in table.items():
            c = ns if s == "other" else self.symbols.index(s)
            self.write[q, c], self.move[q, c], self.next[q, c] = (-1 if w is None else w), m, nx
        self.halting = np.zeros(n_states + 1, dtype=bool)
        self.halting[list(halting) + [self.error]] = True


def tape_path(model: HPCModel, prm: V3M0Params, layout: str, n_cells: int, rng) -> tuple[np.ndarray, int]:
    """Positions (n_cells, 2) of the tape cells and the number of unit moves between neighbouring cells."""
    side = int(np.ceil(np.sqrt(n_cells))) if layout == "sites" else None
    if layout == "sites":
        return layout_places(model, prm, layout, side, rng)[snake_order(side)][:n_cells], prm.site_gap
    lo = inside_lower(rng, model.mec.lattice.side, n_cells)
    return np.stack([lo[0] + np.arange(n_cells), np.full(n_cells, lo[1])], axis=1), 1


def read_tape(model: HPCModel, st: State, path: np.ndarray) -> np.ndarray:
    """The item stored at every tape cell, (B, n_cells), read from the memory without moving the head."""
    h = codes_at(model, path)[1]
    B = st.g.shape[0]
    out = []
    with torch.no_grad():
        for c in range(len(path)):
            a = st.mem.attend(h[c:c + 1].expand(B, -1), None)
            out.append(model.cortex.nearest(st.mem.read_x(a)).numpy())
    return np.stack(out, axis=1)


def run_tm(model: HPCModel, tm: TuringMachine, path: np.ndarray, stride: int, tape0: np.ndarray, head0: int,
           max_steps: int, after=None) -> dict:
    """Run the machine on a batch of tapes tape0 (B, n_cells) written by percepts. One machine step = read the cell
    under the head (last step's x_rec and blank), write (PFC's write, step 2b) and move one tape cell, i.e. `stride`
    model steps: the first carries the write gate and the first unit move, the rest only move.
    after(st, head, prev_state, state) is called after every machine step."""
    B, n_cells = tape0.shape
    st = study_places(model, path, tape0)
    st = visit(model, st, np.tile(path[head0], (B, 1)), -1, write=False)          # put the head down and read
    pfc = ScriptPFC(model)
    head, state = np.full(B, head0), np.zeros(B, dtype=np.int64)
    halted = np.zeros(B, dtype=bool)
    steps = np.zeros(B, dtype=np.int64)
    lost = 0
    for _ in range(max_steps):
        sym = model.cortex.nearest(st.x_rec).numpy()
        col = np.where(st.blank.numpy() > 0.5, len(tm.symbols), tm.col[sym])
        wr = np.where(halted, -1, tm.write[state, col])
        mv = np.where(halted, 0, tm.move[state, col])
        nx = np.where(halted, state, tm.next[state, col])
        new_head = head + mv
        off = (new_head < 0) | (new_head >= n_cells)                               # running off the tape: error
        nx, mv, new_head = np.where(off, tm.error, nx), np.where(off, 0, mv), np.where(off, head, new_head)
        direction = np.sign(path[new_head] - path[head])
        cmd = np.array([move_index(d) for d in direction])
        for k in range(stride):
            st = command(model, st, pfc.set(cmd, np.maximum(wr, 0), (wr >= 0) if k == 0 else np.zeros(B, bool)))
        steps += ~halted
        prev, head, state = state, new_head, nx
        lost += int(np.sum(np.any(decode_pos(model, st.g) != path[head], axis=1)))
        halted = halted | tm.halting[state]
        if after is not None:
            after(st, head, prev, state)
        if halted.all():
            break
    return {"st": st, "state": state, "head": head, "steps": steps, "halted": halted, "pointer_lost": lost}


def counter_machine(n_items: int, n_vocab: int) -> tuple[TuringMachine, dict]:
    """Binary counter, least significant bit next to BEGIN. INC (0): on 1 write 0 and go right; on 0 write 1 and go
    left to RET; on END halt (overflow). RET (1): go left to BEGIN, then right into INC (one increment done)."""
    zero, one, begin, end = 0, 1, n_items, n_items + 1
    INC, RET, HALT = 0, 1, 2
    table = {(INC, one): (zero, +1, INC), (INC, zero): (one, -1, RET), (INC, end): (None, 0, HALT),
             (RET, begin): (None, +1, INC), (RET, zero): (None, -1, RET), (RET, one): (None, -1, RET)}
    return TuringMachine(3, [zero, one, begin, end], table, {HALT}, n_vocab), {"zero": zero, "one": one,
                                                                            "begin": begin, "end": end}


def palindrome_machine(n_items: int, n_vocab: int) -> tuple[TuringMachine, dict]:
    """Palindromes over {a, b} by marking (v1.2 spec 6.5): find the leftmost unmarked symbol, remember it in the
    state, mark it X; go right to END or the first X, step back, compare; if equal mark it and return to BEGIN.
    Reading END while searching: every symbol was paired (accept); reading the X just written: the middle (accept)."""
    a, b, X, begin, end = 2, 3, 4, n_items, n_items + 1
    FIND, HAVE_A, HAVE_B, CMP_A, CMP_B, BACK, ACCEPT, REJECT = range(8)
    table = {(FIND, begin): (None, +1, FIND), (FIND, X): (None, +1, FIND), (FIND, a): (X, +1, HAVE_A),
             (FIND, b): (X, +1, HAVE_B), (FIND, end): (None, 0, ACCEPT),
             (BACK, a): (None, -1, BACK), (BACK, b): (None, -1, BACK), (BACK, X): (None, -1, BACK),
             (BACK, begin): (None, +1, FIND)}
    for have, cmp_, c, other in ((HAVE_A, CMP_A, a, b), (HAVE_B, CMP_B, b, a)):
        table.update({(have, a): (None, +1, have), (have, b): (None, +1, have), (have, end): (None, -1, cmp_),
                      (have, X): (None, -1, cmp_), (cmp_, c): (X, -1, BACK), (cmp_, other): (None, 0, REJECT),
                      (cmp_, X): (None, 0, ACCEPT)})
    return (TuringMachine(8, [a, b, X, begin, end], table, {ACCEPT, REJECT}, n_vocab),
            {"a": a, "b": b, "begin": begin, "end": end, "accept": ACCEPT, "reject": REJECT})


def check_turing(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    cfg = model.cfg
    nv = model.cortex.n_vocab
    # binary counter
    rng = np.random.default_rng([seed, 6, LAYOUTS.index(layout)])
    tm, sym = counter_machine(cfg.n_items, nv)
    nb = prm.tm_bits
    path, stride = tape_path(model, prm, layout, nb + 2, rng)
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

    n_inc = 2 ** nb - 1
    res = run_tm(model, tm, path, stride, tape0, 1, max_steps=6 * 2 ** nb, after=after)
    counter = {"increments": n_inc, "completed": count["n"], "right": count["right"],
               "first_wrong": count["first_wrong"], "machine_steps": int(res["steps"][0]),
               "halted_by_overflow": bool(res["state"][0] == 2), "pointer_lost": res["pointer_lost"],
               "n_cells": int(res["st"].mem.n_used[0])}
    # palindromes
    tm, sym = palindrome_machine(cfg.n_items, nv)
    pal = []
    for L in prm.tm_lengths:
        rng = np.random.default_rng([seed, 6, 100 + L, LAYOUTS.index(layout)])
        path, stride = tape_path(model, prm, layout, L + 2, rng)
        n = prm.tm_strings
        s = rng.integers(0, 2, (n, L))
        mirror = np.arange(n) < n // 2
        s[mirror, L - L // 2:] = s[mirror, :L // 2][:, ::-1]
        for i in np.flatnonzero(~mirror):                     # the other half must not be palindromes
            while np.array_equal(s[i], s[i, ::-1]):
                s[i] = rng.integers(0, 2, L)
        truth = np.array([np.array_equal(r, r[::-1]) for r in s])
        letters = np.where(s == 0, sym["a"], sym["b"])
        tape0 = np.concatenate([np.full((n, 1), sym["begin"]), letters, np.full((n, 1), sym["end"])], axis=1)
        res = run_tm(model, tm, path, stride, tape0, 0, max_steps=4 * L * L + 40)
        said = res["state"] == sym["accept"]
        decided = np.isin(res["state"], [sym["accept"], sym["reject"]])
        pal.append({"L": L, "n": n, "acc": float(np.mean(decided & (said == truth))),
                    "undecided": int((~decided).sum()), "steps_mean": float(res["steps"].mean()),
                    "pointer_lost": res["pointer_lost"]})
    return {"counter": counter, "palindromes": pal}


# --- check 7: gradients --------------------------------------------------------

def _grad_setup(model: HPCModel, prm: V3M0Params, seed: int, layout: str):
    """A 3 x 3 block of places; B queries "jump to X_b, then +x n_moves times"; the answer is the item of the place
    next to X_b on the +x side. sites: n_moves = grad_walk_sites of the site_gap cells (x_rec is read on the way,
    before the landmark itself); dense: one move, onto the neighbouring cell."""
    cfg = model.cfg
    rng = np.random.default_rng([seed, 7, LAYOUTS.index(layout)])
    n_moves = prm.grad_walk_sites if layout == "sites" else 1
    pos = layout_places(model, prm, layout, 3, rng)
    items = _room_objects(rng, cfg.n_items, (1, 9), distinct=True)[0]
    st = study_places(model, pos, items)
    B = prm.grad_batch
    starts = rng.choice([i * 3 + j for i in range(2) for j in range(3)], B, replace=False)
    x, answer = items[starts], items[starts + 3]
    T, dt, s = 1 + n_moves, cfg.torch_dtype, prm.grad_logit_scale
    cmd_idx = torch.tensor([[JUMP] * B] + [[move_index((1, 0))] * B] * n_moves)
    cue_idx = torch.as_tensor(np.stack([x] + [answer] * n_moves))
    noise = torch.as_tensor(rng.standard_normal((T, B, N_COMMANDS + model.cortex.n_vocab)) * 0.3, dtype=dt)
    cmd = onehot_logits(cmd_idx, N_COMMANDS, s, dt) + noise[..., :N_COMMANDS]
    cue = onehot_logits(cue_idx, model.cortex.n_vocab, s, dt) + noise[..., N_COMMANDS:]
    # cue entries for the finite differences: the cued item and a few others per (step, episode)
    pick = np.stack([np.concatenate([[cue_idx[t, b].item()], rng.choice(model.cortex.n_vocab, 6, replace=False)])
                     for t in range(T) for b in range(B)]).reshape(T, B, -1)
    return st.expand(B), cmd, cue, torch.as_tensor(answer), pick


def _answer_loss(model: HPCModel, st0: State, cmd: torch.Tensor, cue: torch.Tensor, answer: torch.Tensor,
                 beta: float, relaxed: bool):
    from hpcpfc_lab.model.pfc import StubPFC

    pfc = StubPFC(cmd, cue)
    st = st0
    for t in range(cmd.shape[0]):
        st, _ = step(model, pfc, st, StepInput.make(t, answer.shape[0]), relaxed=relaxed)
    y = beta * st.x_rec @ model.cortex.E.T
    return torch.nn.functional.cross_entropy(y, answer), torch.argmax(y, dim=-1)


def check_gradients(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    st0, cmd0, cue0, answer, pick = _grad_setup(model, prm, seed, layout)
    beta, eps = prm.grad_answer_beta, prm.grad_fd_eps
    T, B = cmd0.shape[:2]

    def grads(relaxed):
        cmd, cue = cmd0.clone().requires_grad_(True), cue0.clone().requires_grad_(True)
        model.zero_grad()
        loss, pred = _answer_loss(model, st0, cmd, cue, answer, beta, relaxed)
        loss.backward()
        return loss.item(), pred, cmd.grad, cue.grad

    _, _, g_cmd, g_cue = grads(relaxed=True)
    fd_cmd, fd_cue = torch.zeros_like(cmd0), torch.zeros_like(cue0)
    mask_cue = torch.zeros_like(cue0, dtype=torch.bool)
    with torch.no_grad():
        f = lambda c, q: _answer_loss(model, st0, c, q, answer, beta, True)[0]
        for idx in np.ndindex(*cmd0.shape):
            d = torch.zeros_like(cmd0)
            d[idx] = eps
            fd_cmd[idx] = (f(cmd0 + d, cue0) - f(cmd0 - d, cue0)) / (2 * eps)
        for t in range(T):
            for b in range(B):
                for v in pick[t, b]:
                    d = torch.zeros_like(cue0)
                    d[t, b, v] = eps
                    fd_cue[t, b, v] = (f(cmd0, cue0 + d) - f(cmd0, cue0 - d)) / (2 * eps)
                    mask_cue[t, b, v] = True

    # errors are taken relative to the largest gradient over all logits: the cue gradients are ~1e-6 of the command
    # gradients (the query by content is saturated), below what central differences resolve
    scale = max(float(g_cmd.abs().max()), float(g_cue.abs().max()), 1e-300)

    def rel(g, fd, mask=None):
        if mask is not None:
            g, fd = g[mask], fd[mask]
        err = float((g - fd).abs().max())
        return {"max_abs_err": err, "max_abs_grad": float(fd.abs().max()), "rel_err": err / scale,
                "rel_err_own_scale": err / max(float(g.abs().max()), float(fd.abs().max()), 1e-300)}

    loss, pred, h_cmd, h_cue = grads(relaxed=False)
    buffers = sorted(n for n, b in model.named_buffers() if b.requires_grad or b.grad is not None)
    return {"n_steps": T, "answer": answer.tolist(), "predicted": pred.tolist(), "loss_hard": loss,
            "fd": {"cmd": rel(g_cmd, fd_cmd), "cue": rel(g_cue, fd_cue, mask_cue)},
            "hard_cmd_norm": [float(h_cmd[t].norm()) for t in range(T)],
            "hard_cue_norm": [float(h_cue[t].norm()) for t in range(T)],
            "finite": bool(torch.isfinite(h_cmd).all() and torch.isfinite(h_cue).all()),
            "parameters": [n for n, _ in model.named_parameters()], "buffers_with_grad": buffers}


# --- check 10: the three outcomes of a write -----------------------------------

def check_writes(model: HPCModel, prm: V3M0Params, seed: int, layout: str) -> dict:
    """Random percept writes through step() against a plain reference of v3.0's rule, per episode: the place is "hit"
    when the cosine of its key with a stored key exceeds tau_write -> that cell's content is replaced; otherwise the
    next cell is allocated. The two rules differ only when the content is already stored, where v3.1 writes nothing."""
    cfg = model.cfg
    rng = np.random.default_rng([seed, 10, LAYOUTS.index(layout)])
    side = int(np.ceil(np.sqrt(prm.wo_places)))
    pos = layout_places(model, prm, layout, side, rng)[:prm.wo_places]
    P, B, T = len(pos), prm.wo_batch, prm.wo_steps
    items = rng.permutation(cfg.n_items)[:prm.wo_items]
    E = model.cortex.E
    h_p = codes_at(model, pos)[1]
    key_p = h_p / h_p.norm(dim=1, keepdim=True)
    cos = (key_p @ key_p.T).numpy()
    ref_cells = [[] for _ in range(B)]                        # per episode: [place, item, g at the write] per cell
    st = model.init_state(np.tile(pos[0], (B, 1)))
    outcomes = {"same": 0, "overwrite": 0, "allocate": 0, "flag_off": 0}
    untouched_ok, rows_ok = True, True
    for _ in range(T):
        k = rng.integers(0, P, B)
        it = items[rng.integers(0, len(items), B)]
        flag = rng.random() < 0.9                             # the task's write flag, shared by the batch this step
        before = st.mem
        st = visit(model, st, pos[k], it, write=bool(flag))
        kinds = []
        for b in range(B):
            cells = ref_cells[b]
            if not flag:
                kinds.append("flag_off")
                continue
            hit = [c for c, cell in enumerate(cells) if cos[k[b], cell[0]] > cfg.tau_write]
            if hit:
                c = max(hit, key=lambda c: cos[k[b], cells[c][0]])
                kinds.append("same" if cells[c][1] == it[b] else "overwrite")
                cells[c][1] = int(it[b])
            else:
                kinds.append("allocate")
                cells.append([int(k[b]), int(it[b]), st.g[b].clone()])
        for kind in kinds:
            outcomes[kind] += 1
        if all(kind in ("same", "flag_off") for kind in kinds):
            untouched_ok &= st.mem is before                  # nothing to write for anyone: the same object
        for b, kind in enumerate(kinds):
            if kind in ("same", "flag_off"):                  # this episode's synapses did not change by a bit
                rows_ok &= all(torch.equal(t[b], st.mem.tensors()[name][b]) for name, t in before.tensors().items())
    mem = st.mem
    same_state = True
    key_err = 0.0
    for b in range(B):
        cells = ref_cells[b]
        n = len(cells)
        same_state &= int(mem.n_used[b]) == n and bool(mem.used[b, :n].all()) and not bool(mem.used[b, n:].any())
        pl = torch.as_tensor([c[0] for c in cells])
        same_state &= torch.equal(mem.K_x[b, :n], E[torch.as_tensor([c[1] for c in cells])])
        same_state &= torch.equal(mem.V_g[b, :n], torch.stack([c[2] for c in cells]))
        same_state &= bool(torch.all(mem.K_x[b, n:] == 0)) and bool(torch.all(mem.V_g[b, n:] == 0))
        key_err = max(key_err, float((mem.keys_dense()[b, :n] - key_p[pl]).abs().max()))
    return {"steps": T * B, "outcomes": outcomes, "same_as_plain_rule": bool(same_state), "key_max_abs_err": key_err,
            "no_tensor_touched_on_match": bool(untouched_ok and rows_ok),
            "cells_used": [int(v) for v in mem.n_used]}


# --- routes over the sites (checks 17, 18) --------------------------------------

def random_route(rng: np.random.Generator, L: int, n_side: int) -> np.ndarray:
    """A random self-avoiding walk over neighbouring sites: site indices (L, 2). (A stand-in for the task generator
    of v3-M1.)"""
    steps = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    while True:
        cur = rng.integers(0, n_side, 2)
        route, seen = [cur], {tuple(cur)}
        while len(route) < L:
            opts = [cur + s for s in steps]
            opts = [o for o in opts if 0 <= o[0] < n_side and 0 <= o[1] < n_side and tuple(o) not in seen]
            if not opts:
                break
            cur = opts[rng.integers(len(opts))]
            route.append(cur)
            seen.add(tuple(cur))
        if len(route) == L:
            return np.array(route)


def route_headings(routes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entry and departure heading of every landmark of routes (B, L, 2) of site indices: unit vectors (B, L, 2),
    0 for the entry of the first and the departure of the last."""
    d = np.diff(routes, axis=1).astype(float)
    zero = np.zeros_like(d[:, :1])
    return np.concatenate([zero, d], axis=1), np.concatenate([d, zero], axis=1)


def study_routes(model: HPCModel, prm: V3M0Params, routes: np.ndarray, items: np.ndarray) -> State:
    """Carried along the routes (B, L, 2) with real unit moves, site_gap cells between landmarks, observing
    items[b, l] on landmark l, the write flag on throughout."""
    B, L = routes.shape[:2]
    pos = prm.site_origin + prm.site_gap * routes
    st = model.init_state(pos[:, 0])
    idle = IdlePFC(B, model.cortex.n_vocab, model.cfg.torch_dtype)
    none = torch.full((B,), -1, dtype=torch.long)
    st, _ = step(model, idle, st, StepInput.make(0, B, obs=torch.as_tensor(items[:, 0]), move=STAY, write=True))
    for l in range(1, L):
        mv = torch.as_tensor([move_index(d) for d in routes[:, l] - routes[:, l - 1]])
        for k in range(prm.site_gap):
            obs = torch.as_tensor(items[:, l]) if k == prm.site_gap - 1 else none
            st, _ = step(model, idle, st, StepInput.make(0, B, obs=obs, move=mv, write=True))
    return st


def check_headings(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    cfg = model.cfg
    rng = np.random.default_rng([seed, 17])
    B, L = prm.heading_routes, prm.heading_len
    routes = np.stack([random_route(rng, L, prm.n_sites) for _ in range(B)])
    items = np.stack([rng.permutation(cfg.n_items)[:L] for _ in range(B)])
    v_in, v_out = route_headings(routes)
    st = study_routes(model, prm, routes, items)
    mem = st.mem
    dt = mem.V_in.dtype
    stored = (torch.equal(mem.V_in[:, :L], torch.as_tensor(v_in, dtype=dt))
              and torch.equal(mem.V_out[:, :L], torch.as_tensor(v_out, dtype=dt))
              and bool(torch.all(mem.V_in[:, L:] == 0)) and bool(torch.all(mem.V_out[:, L:] == 0))
              and mem.n_used.tolist() == [L] * B)
    # read back on every landmark: jump there by its item, read the two headings
    pfc = ScriptPFC(model)
    err = 0.0
    for l in range(L):
        s = command(model, st, pfc.set(np.full(B, JUMP), items[:, l]))
        err = max(err, float((s.v_in - torch.as_tensor(v_in[:, l], dtype=dt)).abs().max()),
                  float((s.v_out - torch.as_tensor(v_out[:, l], dtype=dt)).abs().max()))
    # one real "stay" (not a departure), then walk the route back with real moves and the write flag on, seeing
    # other objects on every landmark; then visit every landmark once more with yet another object
    idle = IdlePFC(B, model.cortex.n_vocab, cfg.torch_dtype)
    s, _ = step(model, idle, st, StepInput.make(0, B, move=STAY, write=True))
    other = (items + 37) % cfg.n_items
    none = torch.full((B,), -1, dtype=torch.long)
    for l in range(L - 2, -1, -1):
        mv = torch.as_tensor([move_index(d) for d in routes[:, l] - routes[:, l + 1]])
        for k in range(prm.site_gap):
            obs = torch.as_tensor(other[:, l]) if k == prm.site_gap - 1 else none
            s, _ = step(model, idle, s, StepInput.make(0, B, obs=obs, move=mv, write=True))
    pos = prm.site_origin + prm.site_gap * routes
    third = (items + 61) % cfg.n_items
    for l in rng.permutation(L):
        s = visit(model, s, pos[:, l], third[:, l])
    unchanged = (torch.equal(s.mem.V_in, mem.V_in) and torch.equal(s.mem.V_out, mem.V_out)
                 and s.mem.n_used.tolist() == [L] * B)
    contents = torch.equal(s.mem.K_x[:, :L], model.cortex.E[torch.as_tensor(third)])
    turns = float(np.mean(np.any(v_in[:, 1:-1] != v_out[:, 1:-1], axis=-1)))
    return {"routes": B, "L": L, "stored_equal_route": bool(stored), "read_max_abs_err": err,
            "unchanged_after_overwrites_and_passes": bool(unchanged), "contents_were_overwritten": bool(contents),
            "turn_frac": turns, "x_segment_frac": float(np.mean(v_out[:, :-1, 0] != 0))}


class RouteFollower:
    """Scripted controller of check 18. It reads only the CA1 readouts of the state: the item (nearest row of E to
    x_rec, when a_0 < 0.5) and the heading stored on the landmark (v_out forward, -v_in backward). Rule: jump to the
    first item; whenever an item other than the current one is read, it becomes the current landmark: (snap) jump to
    it first, which puts the pointer exactly on it; read its heading; then one cell per step along that heading. A
    heading shorter than 0.5 ends the route."""

    n_neurons = 0

    def __init__(self, model: HPCModel, start_items: np.ndarray, backward: bool, snap: bool, max_len: int):
        self.model, self.backward, self.snap = model, backward, snap
        B = len(start_items)
        self.start = np.asarray(start_items)
        self.first = True
        self.cur = np.full(B, -1)
        self.head = np.full(B, STAY)
        self.jumped = np.zeros(B, dtype=bool)
        self.done = np.zeros(B, dtype=bool)
        self.got = np.full((B, max_len + 1), -1)
        self.n_got = np.zeros(B, dtype=np.int64)
        self.steps = np.zeros(B, dtype=np.int64)
        self.dtype = model.cfg.torch_dtype

    def __call__(self, st, inp) -> PFCOut:
        B = len(self.start)
        cmd, cue = np.full(B, STAY), np.zeros(B, dtype=np.int64)
        if self.first:
            self.first = False
            cmd[:], cue[:] = JUMP, self.start
            self.jumped[:] = True
        else:
            item = np.where(st.blank.detach().numpy() < 0.5, self.model.cortex.nearest(st.x_rec).numpy(), -1)
            v = (-st.v_in if self.backward else st.v_out).detach().numpy()
            for b in np.flatnonzero(~self.done):
                if item[b] >= 0 and item[b] != self.cur[b]:
                    if self.snap and not self.jumped[b]:
                        cmd[b], cue[b] = JUMP, item[b]
                        self.jumped[b] = True
                        continue
                    self.cur[b] = item[b]
                    if self.n_got[b] < self.got.shape[1]:
                        self.got[b, self.n_got[b]] = item[b]
                    self.n_got[b] += 1
                    if np.linalg.norm(v[b]) < 0.5:
                        self.done[b] = True
                        continue
                    self.head[b] = int(np.argmax(VEL[:4] @ v[b]))
                elif self.cur[b] < 0:
                    self.done[b] = True                       # the first jump found nothing
                    continue
                cmd[b] = self.head[b]
                self.jumped[b] = False
            self.steps += ~self.done
        return PFCOut(onehot_logits(torch.as_tensor(cmd), N_COMMANDS, dtype=self.dtype),
                      onehot_logits(torch.as_tensor(cue), self.model.cortex.n_vocab, dtype=self.dtype))


def follow_routes(model: HPCModel, prm: V3M0Params, st: State, items: np.ndarray, backward: bool, snap: bool,
                  noise: float, rng: np.random.Generator) -> dict:
    """Run RouteFollower from the state after study; noise: sd (cells, per axis) of the displacement added to every
    move. Returns the fraction of routes recalled in full and in order, and the mean steps per landmark."""
    B, L = items.shape
    order = items[:, ::-1] if backward else items
    ctl = RouteFollower(model, order[:, 0], backward, snap, L)
    s = st
    for _ in range((prm.site_gap + 4) * L + 10):
        drift = torch.as_tensor(noise * rng.standard_normal((B, 2))) if noise > 0 else None
        s = command(model, s, ctl, drift)
        if ctl.done.all():
            break
    full = (ctl.n_got == L) & np.all(ctl.got[:, :L] == order, axis=1) & ctl.done
    return {"right": float(full.mean()), "steps_per_landmark": float(np.mean(ctl.steps / L)),
            "unfinished": int((~ctl.done).sum())}


def check_routes(model: HPCModel, prm: V3M0Params, seed: int) -> dict:
    cfg = model.cfg
    rows = []
    for L in prm.route_lengths:
        rng = np.random.default_rng([seed, 18, L])
        B = prm.route_n
        routes = np.stack([random_route(rng, L, prm.n_sites) for _ in range(B)])
        items = np.stack([rng.permutation(cfg.n_items)[:L] for _ in range(B)])
        st = study_routes(model, prm, routes, items)
        with torch.no_grad():
            for noise in prm.route_noise:
                row = {"L": L, "noise": noise, "n": B}
                for snap in (True, False):
                    for backward in (False, True):
                        r = follow_routes(model, prm, st, items, backward, snap, noise, rng)
                        key = f"{'snap' if snap else 'no_snap'}_{'backward' if backward else 'forward'}"
                        row[key] = r["right"]
                        row[key + "_steps"] = r["steps_per_landmark"]
                rows.append(row)
    return {"rows": rows}


# --- all checks of this module --------------------------------------------------

BY_LAYOUT = ("jumps", "overwrite", "turing", "gradients", "writes")
SLOTS_ONLY = ("turing", "writes", "headings", "routes")
STEP_CHECKS = BY_LAYOUT + ("headings", "routes")


def run_step_checks(code: Code, prm: V3M0Params, seed: int, checks=None) -> dict:
    """Results of the checks of this module for one code and seed, keyed "<name>/<layout>" or "<name>"."""
    torch.set_grad_enabled(True)
    model = make_model(code.cfg, seed)
    want = STEP_CHECKS if checks is None else [c for c in STEP_CHECKS if c in checks]
    fns = {"jumps": check_jumps, "overwrite": check_overwrite, "turing": check_turing, "gradients": check_gradients,
           "writes": check_writes}
    out = {}
    for name in want:
        if name in SLOTS_ONLY and not code.slots:
            continue
        if name in BY_LAYOUT:
            for layout in code.layouts:
                out[f"{name}/{layout}"] = fns[name](model, prm, seed, layout)
        elif "sites" in code.layouts and code.cfg.heading == "landmark":
            out[name] = (check_headings if name == "headings" else check_routes)(model, prm, seed)
    return out


def evaluate_step(res: dict, prm: V3M0Params, code: Code) -> dict[str, bool]:
    """Pass / fail of each criterion present in res (one code, one seed)."""
    out = {}
    for layout in LAYOUTS:
        k = f"jumps/{layout}"
        if k in res:
            rows = res[k]["rows"]
            out[f"4_jumps_land_on_own_place_{layout}"] = all(r["n_wrong"] == 0 for r in rows)
            out[f"4_jump_on_code_manifold_{layout}"] = all(r["off_manifold_max"] < prm.tol_manifold for r in rows)
            out[f"4_mismatch_small_at_target_{layout}"] = all(r["n_target_max"] < prm.tol_n_target for r in rows)
            out[f"4_unbound_cue_stays_{layout}"] = all(r["unbound_moved"] == 0 for r in rows)
            out[f"4_walk_after_jump_exact_{layout}"] = all(r["walk_right_given_jump_right"] == 1.0 for r in rows)
        k = f"overwrite/{layout}"
        if k in res:
            r = res[k]
            out[f"5_latest_content_read_back_{layout}"] = (r["first_rewrite_read_back"] and r["final_right"] == r["L"]
                                                           and r["all_right_after_first"] == r["L"]
                                                           and r["read_back_right"] == r["random_rewrites"])
            if code.slots:
                out[f"5_other_cells_unchanged_{layout}"] = r["other_cells_changed"] == 0
        k = f"turing/{layout}"
        if k in res:
            c = res[k]["counter"]
            out[f"6_counter_{layout}"] = c["right"] == c["increments"] and c["completed"] == c["increments"]
            out[f"6_palindromes_{layout}"] = all(p["acc"] == 1.0 for p in res[k]["palindromes"])
        k = f"gradients/{layout}"
        if k in res:
            r = res[k]
            out[f"7_fd_matches_autograd_{layout}"] = all(v["rel_err"] < prm.tol_fd for v in r["fd"].values())
            out[f"7_grad_reaches_commands_{layout}"] = r["finite"] and all(v > 0 for v in r["hard_cmd_norm"])
            out[f"7_answer_right_{layout}"] = r["predicted"] == r["answer"]
        k = f"writes/{layout}"
        if k in res:
            r = res[k]
            out[f"10_same_as_plain_rule_{layout}"] = r["same_as_plain_rule"] and r["key_max_abs_err"] < 1e-12
            out[f"10_no_tensor_touched_on_match_{layout}"] = r["no_tensor_touched_on_match"]
    if "headings" in res:
        r = res["headings"]
        out["17_headings_equal_route"] = r["stored_equal_route"] and r["read_max_abs_err"] < 0.01
        out["17_headings_never_changed"] = (r["unchanged_after_overwrites_and_passes"]
                                            and r["contents_were_overwritten"])
    if "routes" in res:
        rows = res["routes"]["rows"]
        modes = ("snap_forward", "snap_backward", "no_snap_forward", "no_snap_backward")
        out["18_routes_no_noise_all_right"] = all(r[m] == 1.0 for r in rows if r["noise"] == 0 for m in modes)
        out["18_routes_noise_aligned"] = all(r[m] >= prm.tol_route_noise for r in rows if r["noise"] > 0
                                             for m in modes[:2])
    return out
