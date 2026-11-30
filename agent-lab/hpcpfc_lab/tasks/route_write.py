"""Stage II-2b: Read-Modify-Write Replace-then-Replay (RMW-Replay) task for GRUPFC's 2-class write gate (pfc_write=True).

Each episode is a single-environment v3.5 landmark route (resample_items supported):
    study       BEGIN, o_1 .. o_L, END on a random self-avoiding route of L + 2 sites (1 + site_gap * (L + 1) steps)
    delay       D steps of real STAY on END
    query       t_query: show X (an object on the route at slot edit_slot in 1..L; held by STAY, write=False)
                t_query + 1: show Y (a fresh object not on the route; held by STAY, write=False)
                t_act = t_query + 2: PFC drives MEC and its 2-class write gate W_write:
                    1. cue X + JUMP (w=0) -> land on X's landmark
                    2. cue Y + STAY (w=1) -> overwrite X's landmark with Y in CA1 (RLS replace, headings preserved)
                    3. cue BEGIN + JUMP (w=0) -> replay the modified route BEGIN, ..., Y, ..., END along v_out

Token layout (TOKEN_DIM_WRITE = TOKEN_DIM + 1 = 15):
    [phase 3 | base rules 6 | k/12 | d 4 | rmw_rule 1]
Because indices 0..13 match tasks.route.TOKEN_DIM, a v3-M3 checkpoint can be widened losslessly into a write-gate
GRUPFC (zero-initializing the new rmw_rule token column and adding W_write).

Causal control (NoWritePFC):
    Forcing w=0 at evaluation leaves X intact in CA1. A PFC that genuinely offloaded the edit into HPC via its write
    gate will report the old item X at edit_slot (edit_slot_acc -> 0, edit_slot_said_old -> 1), whereas a shortcut
    hidden-state bypass would keep reporting Y.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.tasks.mixed import episode_embeddings
from hpcpfc_lab.tasks.oracle import Labels
from hpcpfc_lab.tasks.route import (
    DIR_VEC,
    PHASES,
    TOKEN_DIM,
    RouteParams,
    _move_of,
    n_answers,
    random_route,
)
from hpcpfc_lab.tasks.route_cue import mask_cue
from hpcpfc_lab.tasks.route_oracle import ANCHOR, ARRIVE, DONE, ON, WALK, ControllerParams
from hpcpfc_lab.tasks.seq import _draw_items

RMW_RULE_INDEX = TOKEN_DIM
TOKEN_DIM_WRITE = TOKEN_DIM + 1
assert TOKEN_DIM_WRITE == 15

# Extra controller stages before the A1 replay phase (ON, WALK, DONE from route_oracle)
EDIT_JUMP = 10
EDIT_WRITE = 11
REPLAY_START = 12


def write_oracle_steps(L: int, prm: RouteParams) -> int:
    """Worst-case steps from t_act until the last replay report (inclusive):
    1 (JUMP X) + 1 (STAY + w=1 cue Y) + 2 + hop * (L + 1) (A1 replay from BEGIN to END)."""
    return 2 + 2 + prm.hop_steps * (L + 1)


@dataclass
class WriteBatch:
    """B single-environment RMW-Replace-Replay episodes of one (L, delay). Compatible with merge_routes / rollout."""

    rule: str
    L: int
    D: int
    n_items: int
    prm: RouteParams
    cols: tuple
    route: np.ndarray           # (B, L + 2, 2) site indices
    tokens: np.ndarray          # (B, L + 2) original study items: BEGIN, o_1..o_L, END
    edit_slot: np.ndarray       # (B,) slot in 1..L to overwrite
    x_item: np.ndarray          # (B,) original item X at edit_slot
    y_item: np.ndarray          # (B,) replacement item Y (distinct from all tokens)
    answers: np.ndarray         # (B, L + 2) modified target sequence (tokens with edit_slot -> y_item)
    n_ans: np.ndarray           # (B,) all L + 2
    T_q: int
    obs: np.ndarray             # (T, B)
    move: np.ndarray            # (T, B)
    write: np.ndarray           # (T, B) bool (percept study writes)
    token: np.ndarray           # (T, B, TOKEN_DIM_WRITE)
    n_from_set: int
    E: np.ndarray | None = None
    _E_tensor: torch.Tensor | None = field(default=None, repr=False)

    @property
    def oracle_cls(self):
        return WriteOracle

    @property
    def B(self) -> int:
        return self.route.shape[0]

    @property
    def n_study(self) -> int:
        return 1 + self.prm.site_gap * (self.L + 1)

    @property
    def t_query(self) -> int:
        return self.n_study + self.D

    @property
    def n_show(self) -> int:
        return 2

    @property
    def replay(self) -> bool:
        return True

    @property
    def t_act(self) -> int:
        return self.t_query + self.n_show

    @property
    def T(self) -> int:
        return self.t_query + self.T_q

    @property
    def start(self) -> np.ndarray:
        return self.prm.cells(self.route[:, 0])

    def E_tensor(self, dtype=torch.float64, device=None) -> torch.Tensor | None:
        if self.E is None:
            return None
        if self._E_tensor is None or self._E_tensor.dtype != dtype:
            self._E_tensor = torch.as_tensor(self.E, dtype=dtype, device=device)
        return self._E_tensor

    def step_input(self, t: int, dtype=torch.float64, device=None) -> StepInput:
        def ten(a, dt):
            return torch.as_tensor(a, dtype=dt, device=device)
        return StepInput(
            t, ten(self.obs[t], torch.long), ten(self.move[t], torch.long), ten(self.write[t], torch.bool),
            ten(self.token[t], dtype), torch.full((self.B,), t >= self.t_query, dtype=torch.bool, device=device),
            self.E_tensor(dtype, device),
        )

    def score_run(self, cmd: np.ndarray, cue: np.ndarray, pred: np.ndarray,
                  wrote: np.ndarray | None = None) -> dict:
        return score_write(self, cmd, cue, pred, wrote)


def make_write_batch(L: int, delay: int, B: int, rng: np.random.Generator, n_items: int,
                     prm: RouteParams = RouteParams(), region: str = "train", items: str = "train",
                     E: np.ndarray | None = None, extra_slack: int = 0) -> WriteBatch:
    """Generate B RMW-Replace-Replay episodes of length L and delay D."""
    if L < 1:
        raise ValueError("L >= 1")
    if delay < 0:
        raise ValueError("delay >= 0")
    cols = prm.regions[region]
    item_set = prm.item_sets[items]
    gap, n_rows = prm.site_gap, prm.n_sites
    sp = special_tokens(n_items)
    rows = np.arange(B)

    # Draw L + 1 distinct items per episode: first L on the route, last one as replacement Y
    drawn, n_from_set = _draw_items(rng, B, L + 1, item_set, n_items)
    objects, y_item = drawn[:, :L], drawn[:, L].copy()
    begin_col = np.full((B, 1), sp["BEGIN"], dtype=np.int64)
    end_col = np.full((B, 1), sp["END"], dtype=np.int64)
    tokens = np.concatenate([begin_col, objects, end_col], axis=1)

    route = np.stack([random_route(rng, L + 2, cols, n_rows) for _ in range(B)], axis=0)
    edit_slot = rng.integers(1, L + 1, size=B)
    x_item = tokens[rows, edit_slot].copy()

    answers = tokens.copy()
    answers[rows, edit_slot] = y_item
    n_ans = np.full(B, L + 2, dtype=np.int64)

    n_study = 1 + gap * (L + 1)
    t_query = n_study + int(delay)
    T_q = 2 + write_oracle_steps(L, prm) + prm.query_slack + int(extra_slack)
    T = t_query + T_q

    obs = np.full((T, B), -1, dtype=np.int64)
    move = np.full((T, B), -1, dtype=np.int64)
    write = np.zeros((T, B), dtype=bool)

    obs[0] = tokens[:, 0]
    move[0] = STAY
    write[:n_study] = True
    seg = _move_of(np.diff(route, axis=1))
    for l in range(1, L + 2):
        t0 = 1 + gap * (l - 1)
        move[t0:t0 + gap] = seg[:, l - 1]
        obs[t0 + gap - 1] = tokens[:, l]

    move[n_study:t_query] = STAY
    # Query show steps: t_query shows X, t_query + 1 shows Y (both held by real STAY, no percept write)
    obs[t_query] = x_item
    move[t_query] = STAY
    obs[t_query + 1] = y_item
    move[t_query + 1] = STAY

    token = np.zeros((T, B, TOKEN_DIM_WRITE), dtype=np.float64)
    token[:n_study, :, PHASES.index("study")] = 1.0
    token[n_study:t_query, :, PHASES.index("delay")] = 1.0
    token[t_query:, :, PHASES.index("query")] = 1.0
    token[t_query:, :, RMW_RULE_INDEX] = 1.0
    mask_cue(token, t_query, prm.cue_steps)

    E_ep = None
    if items in prm.resample_sets:
        if E is None:
            raise ValueError(f"item set {items!r} is resampled per episode: pass the model's embedding E")
        E_ep = episode_embeddings(E, n_items, B, rng)

    return WriteBatch(
        rule="RMW_REPLAY", L=L, D=int(delay), n_items=n_items, prm=prm, cols=tuple(cols), route=route,
        tokens=tokens, edit_slot=edit_slot, x_item=x_item, y_item=y_item, answers=answers, n_ans=n_ans,
        T_q=T_q, obs=obs, move=move, write=write, token=token, n_from_set=n_from_set, E=E_ep,
    )


def score_write(batch: WriteBatch, cmd: np.ndarray, cue: np.ndarray, pred: np.ndarray,
                wrote: np.ndarray | None = None) -> dict:
    """Score RMW-Replace-Replay: post-jump answers starting from the first jump to BEGIN at or after t_act
    must strictly match the modified sequence [BEGIN, ..., Y, ..., END].

    Also reports edit_slot_correct, edit_slot_said_old (smoking gun for write-gate ablation), other_slots_acc,
    and n_writes (when `wrote` is provided).
    """
    B, t0 = batch.B, batch.t_act
    sp = special_tokens(batch.n_items)
    BEGIN = sp["BEGIN"]

    correct = np.zeros(B, dtype=bool)
    lenient = np.zeros(B, dtype=bool)
    edit_ok = np.zeros(B, dtype=bool)
    edit_old = np.zeros(B, dtype=bool)
    other_ok = np.zeros(B, dtype=np.float64)
    answer_step = np.full(B, -1, dtype=np.int64)
    n_given = np.zeros(B, dtype=np.int64)
    n_writes = np.zeros(B, dtype=np.int64)

    for b in range(B):
        target = batch.answers[b, :batch.n_ans[b]]
        es = int(batch.edit_slot[b])
        if wrote is not None:
            n_writes[b] = int(wrote[t0:, b].sum())
        begin_jumps = np.flatnonzero((cmd[t0:-1, b] == JUMP) & (cue[t0:-1, b] == BEGIN))
        if len(begin_jumps) == 0:
            continue
        tb = t0 + int(begin_jumps[0])
        steps = tb + 1 + np.flatnonzero(cmd[tb:-1, b] == JUMP)
        given = pred[steps, b]
        n_given[b] = len(given)
        if len(steps):
            answer_step[b] = steps[-1]
        correct[b] = len(given) == len(target) and bool((given == target).all())
        said = given[given >= 0]
        keep = np.ones(len(said), dtype=bool)
        keep[1:] = said[1:] != said[:-1]
        short = said[keep]
        lenient[b] = len(short) == len(target) and bool((short == target).all())
        if len(given) > es:
            edit_ok[b] = int(given[es]) == int(batch.y_item[b])
            edit_old[b] = int(given[es]) == int(batch.x_item[b])
        if len(given) >= len(target):
            mask = np.ones(len(target), dtype=bool)
            mask[es] = False
            other_ok[b] = float((given[:len(target)][mask] == target[mask]).mean())

    return {
        "episode_correct": correct,
        "episode_acc": float(correct.mean()),
        "lenient_correct": lenient,
        "lenient_acc": float(lenient.mean()),
        "edit_slot_correct": edit_ok,
        "edit_slot_acc": float(edit_ok.mean()),
        "edit_slot_said_old": edit_old,
        "edit_slot_old_rate": float(edit_old.mean()),
        "other_slots_acc": float(other_ok.mean()),
        "answer_step": answer_step,
        "n_given": n_given,
        "n_writes": n_writes,
    }


class WriteOracle:
    """Scripted controller for WriteBatch (reads only x_perc, x_rec, blank, v_in, v_out and its own executed actions)."""

    def __init__(self, batch: WriteBatch, model, prm: ControllerParams = ControllerParams()):
        if not model.cfg.has_ca1_layer or model.cfg.heading != "landmark":
            raise ValueError("WriteOracle needs memory 'slots' or 'fields' with heading 'landmark'")
        self.batch, self.model, self.prm = batch, model, prm
        sp = special_tokens(batch.n_items)
        self.BEGIN, self.END = sp["BEGIN"], sp["END"]
        self.E = batch.E_tensor(model.cfg.torch_dtype, model.cortex.E.device)
        B = batch.B
        self.stage = np.full(B, EDIT_JUMP, dtype=np.int64)
        self.off = np.zeros(B, dtype=bool)
        self.x_item = np.full(B, -1, dtype=np.int64)
        self.cur_edit_anchor = np.full(B, -1, dtype=np.int64)
        self.y_item = np.full(B, -1, dtype=np.int64)
        self.last = np.full(B, -1, dtype=np.int64)
        self.head = np.full(B, STAY, dtype=np.int64)
        self.blank_run = np.zeros(B, dtype=np.int64)
        self.kind = np.full(B, ANCHOR, dtype=np.int64)
        self.jump_cue = np.full(B, -1, dtype=np.int64)
        self.pending = np.full(B, -1, dtype=np.int64)
        self.walk_steps = np.zeros(B, dtype=np.int64)
        self.min_walk_steps = max(1, batch.prm.site_gap // 2)
        self._last_nearest = np.full(B, -1, dtype=np.int64)
        self._last_blank = np.ones(B, dtype=np.float64)
        self.lab_cmd = np.full(B, STAY, dtype=np.int64)
        self.lab_cue = np.zeros(B, dtype=np.int64)
        self.lab_w = np.full(B, -1, dtype=np.int64)
        self.stuck = np.zeros(B, dtype=bool)
        self.n_off = np.zeros(B, dtype=np.int64)

    def _nearest(self, x: torch.Tensor) -> np.ndarray:
        return self.model.cortex.nearest(x, self.E).cpu().numpy()

    def label(self, t: int, rd) -> Labels | None:
        b = self.batch
        if t < b.t_query:
            return None
        B = b.B
        cmd = np.full(B, STAY, dtype=np.int64)
        cue = np.zeros(B, dtype=np.int64)
        used = np.zeros(B, dtype=bool)
        answer = np.full(B, -1, dtype=np.int64)
        w = np.full(B, -1, dtype=np.int64)

        if t == b.t_query + 1:
            self.x_item = self._nearest(rd.x_perc)
            self.cur_edit_anchor = self.x_item.copy()
        elif t >= b.t_act:
            if t == b.t_act:
                self.y_item = self._nearest(rd.x_perc)
            blank = rd.blank.detach().cpu().numpy()
            nearest = self._nearest(rd.x_rec)
            self._last_nearest = nearest.astype(np.int64, copy=True)
            self._last_blank = blank.astype(np.float64, copy=True)
            item = np.where(blank < self.prm.blank_threshold, nearest, -1)
            v_out = rd.v_out.detach().cpu().numpy()
            w[:] = 0
            for i in range(B):
                cmd[i], cue[i], used[i], answer[i], w[i] = self._one(i, int(item[i]), v_out[i])

        self.lab_cmd, self.lab_cue, self.lab_w = cmd.copy(), cue.copy(), w.copy()
        return Labels(cmd=cmd, cue=cue, cue_used=used, answer=answer, w=w)

    def _one(self, i: int, item: int, v_out: np.ndarray) -> tuple[int, int, bool, int, int]:
        st = int(self.stage[i])
        if st == EDIT_JUMP:
            return JUMP, int(self.cur_edit_anchor[i]), True, -1, 0

        if st == EDIT_WRITE:
            if item != int(self.cur_edit_anchor[i]):
                self.stage[i] = EDIT_JUMP
                return JUMP, int(self.cur_edit_anchor[i]), True, -1, 0
            return STAY, int(self.y_item[i]), True, -1, 1

        if st == DONE:
            return STAY, 0, False, -1, 0

        if st == REPLAY_START or self.off[i]:
            self.kind[i] = ANCHOR
            target = int(self.last[i]) if self.last[i] >= 0 else self.BEGIN
            return JUMP, target, True, -1, 0

        if st == ON:
            if item != int(self.jump_cue[i]):
                self.stuck[i] = True
                self.stage[i] = DONE
                return STAY, 0, False, -1, 0
            self.last[i] = item
            if item == self.END:
                self.stage[i] = DONE
                return STAY, 0, False, item, 0
            if np.linalg.norm(v_out) < self.prm.heading_min:
                self.stage[i] = DONE
                return STAY, 0, False, item, 0
            self.head[i] = int(np.argmax(DIR_VEC @ v_out))
            self.blank_run[i] = 0
            self.walk_steps[i] = 0
            self.stage[i] = WALK
            return int(self.head[i]), 0, False, item, 0

        # WALK stage (A1 replay along v_out)
        if self.pending[i] >= 0:
            if item == self.pending[i]:
                self.kind[i] = ARRIVE
                return JUMP, item, True, -1, 0
            self.pending[i] = -1
            self.off[i] = True
            self.n_off[i] += 1
            self.kind[i] = ANCHOR
            target = int(self.last[i]) if self.last[i] >= 0 else self.BEGIN
            return JUMP, target, True, -1, 0

        if item < 0:
            self.blank_run[i] += 1
            if self.blank_run[i] >= self.prm.lost_after:
                self.off[i] = True
                self.kind[i] = ANCHOR
                target = int(self.last[i]) if self.last[i] >= 0 else self.BEGIN
                return JUMP, target, True, -1, 0
            return int(self.head[i]), 0, False, -1, 0

        self.blank_run[i] = 0
        if self.walk_steps[i] >= self.min_walk_steps and item != self.last[i]:
            self.kind[i] = ARRIVE
            return JUMP, item, True, -1, 0
        return int(self.head[i]), 0, False, -1, 0

    def observe(self, t: int, out) -> None:
        b = self.batch
        if t < b.t_act:
            return
        cmd = out.cmd.argmax(dim=-1).cpu().numpy()
        cue = out.cue.argmax(dim=-1).cpu().numpy()
        wrote_t = getattr(out, "wrote", None)
        wrote = np.zeros(b.B, dtype=bool) if wrote_t is None else wrote_t.detach().cpu().numpy().astype(bool)

        for i in range(b.B):
            st = int(self.stage[i])
            if st == EDIT_JUMP:
                if cmd[i] == JUMP and cue[i] == self.cur_edit_anchor[i]:
                    self.stage[i] = EDIT_WRITE
                continue
            if st == EDIT_WRITE:
                if wrote[i]:
                    if cue[i] == self.y_item[i]:
                        # Overwrite succeeded; advance to replay phase (and honour an immediate jump to BEGIN if done)
                        if cmd[i] == JUMP and cue[i] == self.BEGIN:
                            self.stage[i] = ON
                            self.jump_cue[i] = self.BEGIN
                        else:
                            self.stage[i] = REPLAY_START
                    else:
                        # Overwrote X's site with a wrong item; update anchor so DAgger can overwrite it with Y
                        self.cur_edit_anchor[i] = int(cue[i])
                        if cmd[i] != STAY:
                            self.stage[i] = EDIT_JUMP
                elif cmd[i] != STAY:
                    self.stage[i] = EDIT_JUMP
                continue

            # Replay phase (REPLAY_START / ON / WALK / DONE)
            same = (cmd[i] == self.lab_cmd[i]) and ((cmd[i] != JUMP) or (cue[i] == self.lab_cue[i]))
            jumped = same and (cmd[i] == JUMP)
            if self.prm.rejoin == "direct":
                anchor = int(self.last[i]) if self.last[i] >= 0 else self.BEGIN
                if not same and cmd[i] == JUMP and cue[i] == anchor:
                    self.kind[i] = ANCHOR
                    jumped, same = True, True
                elif (not same and cmd[i] == JUMP and st == WALK and not self.off[i]
                      and self.walk_steps[i] >= self.min_walk_steps
                      and cue[i] == self._last_nearest[i] and cue[i] != self.last[i]
                      and self._last_blank[i] < 0.99):
                    self.kind[i] = ARRIVE
                    jumped, same = True, True
                elif not same and self.lab_cmd[i] == JUMP and self.kind[i] == ARRIVE and st == WALK and not self.off[i]:
                    self.pending[i] = int(self.lab_cue[i])
                    same = True
                if jumped:
                    self.pending[i] = -1
            if same and cmd[i] != JUMP and cmd[i] != STAY and st == WALK:
                self.walk_steps[i] += 1
            if jumped:
                self.stage[i] = ON
                self.walk_steps[i] = 0
                self.off[i] = False
                self.jump_cue[i] = int(cue[i])
            elif not same and cmd[i] != STAY:
                self.n_off[i] += 1
                self.off[i] = True
                if st == DONE:
                    self.stage[i] = WALK


class NoWritePFC:
    """Causal ablation wrapper forcing PFCOut.w_logits to 0 (no write) on every step."""

    def __init__(self, inner, scale: float = 10.0):
        self.inner = inner
        self.scale = float(scale)
        self.n_neurons = getattr(inner, "n_neurons", 0)

    def __call__(self, st, inp) -> PFCOut:
        out = self.inner(st, inp)
        B, dt, dev = out.cmd_logits.shape[0], out.cmd_logits.dtype, out.cmd_logits.device
        zero_w = onehot_logits(torch.zeros(B, dtype=torch.long, device=dev), 2, scale=self.scale, dtype=dt)
        return PFCOut(
            out.cmd_logits, out.cue_logits, out.y, out.z, w_logits=zero_w,
            imit_cmd_logits=out.imit_cmd_logits, imit_cue_logits=out.imit_cue_logits,
            imit_w_logits=out.imit_w_logits,
        )

    def observe(self, t: int, out) -> None:
        obs = getattr(self.inner, "observe", None)
        if obs is not None:
            obs(t, out)


@torch.no_grad()
def run_write_and_score(model, pfc, batch: WriteBatch) -> tuple[dict, dict]:
    """Run a WriteBatch through step(), logging RLS overwrite novelty nu and final key count alongside scores."""
    dt, dev = model.cfg.torch_dtype, model.cortex.E.device
    st = model.init_state(batch.start)
    T, B = batch.T, batch.B
    n_cls = n_answers(batch.n_items)
    cmd = np.full((T, B), -1, dtype=np.int64)
    cue = np.full((T, B), -1, dtype=np.int64)
    pred = np.full((T, B), -1, dtype=np.int64)
    wrote = np.zeros((T, B), dtype=bool)
    write_nus: list[np.ndarray] = []
    observe = getattr(pfc, "observe", None)
    is_rls = model.cfg.field_write == "rls"

    for t in range(T):
        inp = batch.step_input(t, dt, dev)
        prev_st = st
        st, out = step(model, pfc, st, inp)
        if observe is not None:
            observe(t, out)
        cmd[t] = out.cmd.argmax(dim=-1).cpu().numpy()
        cue[t] = out.cue.argmax(dim=-1).cpu().numpy()
        if out.wrote is not None:
            w_np = out.wrote.cpu().numpy().astype(bool)
            wrote[t] = w_np
            if is_rls and w_np.any():
                prev_a = prev_st.ca1_a if prev_st.ca1_a is not None else prev_st.h
                nu_now = prev_st.mem.novelty(prev_a).cpu().numpy()[w_np]
                write_nus.append(nu_now)
        if out.y is not None:
            y = out.y[:, :n_cls]
            given = (y != 0).any(dim=-1)
            pred[t] = torch.where(given, y.argmax(dim=-1), -1).cpu().numpy()

    sc = score_write(batch, cmd, cue, pred, wrote)
    nu_all = np.concatenate(write_nus) if write_nus else np.array([], dtype=np.float64)
    telemetry = {
        "write_count_total": int(wrote[batch.t_act:].sum()),
        "write_nu_max": float(nu_all.max()) if len(nu_all) else None,
        "write_nu_median": float(np.median(nu_all)) if len(nu_all) else None,
        "final_n_keys_max": int(st.mem.n_keys.max()) if is_rls else None,
        "expected_n_keys": int(batch.L + 2),
    }
    return telemetry, sc


def init_write_pfc_from_checkpoint(path, model, pfc, new_col_std: float = 0.0) -> dict:
    """Losslessly widen a v3-M3 (TOKEN_DIM=14) checkpoint into a write-gate GRUPFC (TOKEN_DIM_WRITE=15, W_write new)."""
    from hpcpfc_lab.tasks.train import trainable

    ck = torch.load(path, weights_only=False)
    old = ck["params"]
    params = dict(trainable(model, pfc))
    unknown = sorted(set(old) - set(params))
    if unknown:
        raise KeyError(f"{path}: parameters {unknown} are not in the model")
    cfg = model.cfg
    base_non_tok = 2 * cfg.d_read + cfg.d_r + cfg.n_hpc_scalars
    info = {"path": str(path), "step": int(ck["step"]), "copied": [], "widened": [],
            "new": sorted(set(params) - set(old))}
    with torch.no_grad():
        for name, value in old.items():
            p = params[name]
            if p.shape == value.shape:
                p.copy_(value)
                info["copied"].append(name)
            elif name == "pfc.gru.weight_ih" and p.shape[0] == value.shape[0] and p.shape[1] > value.shape[1]:
                old_in = value.shape[1]
                if old_in != TOKEN_DIM + base_non_tok:
                    raise ValueError(f"{path}: unexpected weight_ih input dim {old_in} (expected {TOKEN_DIM + base_non_tok})")
                p.zero_()
                p[:, :TOKEN_DIM] = value[:, :TOKEN_DIM]
                p[:, TOKEN_DIM_WRITE:] = value[:, TOKEN_DIM:]
                if new_col_std > 0.0:
                    p[:, RMW_RULE_INDEX:TOKEN_DIM_WRITE].normal_(0.0, float(new_col_std))
                info["widened"].append(name)
            else:
                raise ValueError(f"{path}: {name} shape {tuple(value.shape)} incompatible with {tuple(p.shape)}")
    return info
