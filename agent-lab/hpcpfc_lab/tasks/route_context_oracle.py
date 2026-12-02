"""Scripted controller for the two-environment context route tasks (task spec v2.1, model spec v3.5 section 5.6).

Reads only what PFC reads (x_perc, x_rec, blank, blank_strict, v_in, v_out) plus its own executed commands:
    A2   same as v2.0: cue X + jump; walk along v_out to the next landmark; jump; stop and answer
    B0   "any": stay, answer read item if blank < blank_threshold else NONE
         "this": stay, answer read item if blank_strict < blank_threshold else NONE
    B2   Plan A (Stage I/II decision): cue X + jump; walk along d; skip BEGIN and END markers encountered along the
         ray without jumping (they are stored in both environments at different sites). Under "this" scope, also skip
         other-environment carryover objects (blank_strict >= blank_threshold) directly without jumping, so every
         arrival JUMP is uniformly followed by STAY & answer across A2, B2(any), and B2(this). On reading a valid
         object (not the current anchor, not a marker, not skipped, and blank_strict < blank_threshold under "this"),
         cue it, jump, stop, and answer.

Supports rejoin = "strict" and rejoin = "direct" (DAgger training labels) identically to RouteOracle.
"""

from __future__ import annotations

import numpy as np

from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.model.mec import JUMP, STAY
from hpcpfc_lab.tasks.oracle import Labels
from hpcpfc_lab.tasks.route import DIR_VEC
from hpcpfc_lab.tasks.route_context import ALL_CONTEXT_RULES, SCOPES, ContextBatch
from hpcpfc_lab.tasks.route_oracle import ANCHOR, ARRIVE, DONE, ON, START, WALK, ControllerParams


class ContextOracle:
    """Scripted controller for one ContextBatch (A1, A2, A3, A5, B0, B2 under 'any' or 'this' scope)."""

    def __init__(self, batch: ContextBatch, model, prm: ControllerParams = ControllerParams()):
        if not model.cfg.has_ca1_layer or model.cfg.heading != "landmark":
            raise ValueError("ContextOracle needs memory 'slots' or 'fields' with heading 'landmark'")
        if batch.rule not in ALL_CONTEXT_RULES:
            raise ValueError(f"ContextOracle handles {ALL_CONTEXT_RULES}, got {batch.rule!r}")
        self.batch, self.model, self.prm = batch, model, prm
        sp = special_tokens(batch.n_items)
        self.BEGIN, self.END, self.NONE = sp["BEGIN"], sp["END"], sp["FLOOR"]
        self.markers = {self.BEGIN, self.END}
        self.E = batch.E_tensor(model.cfg.torch_dtype, model.cortex.E.device)
        self.strict_id = SCOPES.index("this")
        B = batch.B
        self.stage = np.full(B, START)
        self.off = np.zeros(B, dtype=bool)
        self.x_item = np.full(B, -1)
        self.last = np.full(B, -1)
        self.head = np.full(B, STAY)
        self.count = np.zeros(B, dtype=np.int64)
        self.blank_run = np.zeros(B, dtype=np.int64)
        self.kind = np.full(B, ANCHOR)
        self.jump_cue = np.full(B, -1)
        self.held = np.full(B, -1)
        self.done_q = np.full(B, -1)
        self.lab_cmd = np.full(B, STAY)
        self.lab_cue = np.zeros(B, dtype=np.int64)
        self.skipped: list[set[int]] = [set() for _ in range(B)]
        # Number of executed moves along head since leaving the current anchor. Adjacent landmarks are site_gap (8)
        # cells apart and CA3 field radius is 4 cells, so a new landmark cannot be active before site_gap // 2 (4)
        # steps; waiting until walk_steps >= min_walk_steps filters out rare 2-cell shared-site RLS field-edge ghosts.
        self.walk_steps = np.zeros(B, dtype=np.int64)
        self.min_walk_steps = max(1, batch.prm.site_gap // 2)
        self._last_nearest = np.full(B, -1, dtype=np.int64)
        self._last_blank = np.ones(B, dtype=np.float64)
        self._last_blank_strict = np.ones(B, dtype=np.float64)
        # diagnostics
        self.reports = [[] for _ in range(B)]
        self.n_off = np.zeros(B, dtype=np.int64)
        self.pending = np.full(B, -1)
        self.n_home = np.zeros(B, dtype=np.int64)
        self.n_missed = np.zeros(B, dtype=np.int64)
        self.n_lost = np.zeros(B, dtype=np.int64)
        self.stuck = np.zeros(B, dtype=bool)
        self.n_skipped_carryover = np.zeros(B, dtype=np.int64)
        self._off_run = np.zeros(B, dtype=np.int64)
        self.off_trace = np.zeros((batch.T, B), dtype=np.int64)
        self.early_trace = np.zeros((batch.T, B), dtype=bool)
        self.pending_trace = np.zeros((batch.T, B), dtype=bool)

    def _nearest(self, x) -> np.ndarray:
        return self.model.cortex.nearest(x, self.E).cpu().numpy()

    def _start_item(self, i: int) -> int:
        rule = self.batch.rule
        if rule in ("A1", "A3"):
            return self.BEGIN
        if rule == "A5":
            return self.END
        return int(self.x_item[i])

    def _heading(self, i: int, v_in: np.ndarray, v_out: np.ndarray) -> np.ndarray:
        rule = self.batch.rule
        if rule == "A5":
            return -v_in
        if rule == "B2":
            return DIR_VEC[self.batch.d[i]].astype(float)
        return v_out

    def _finished(self, i: int, item: int) -> bool:
        rule = self.batch.rule
        if rule == "A1":
            return item == self.END
        if rule == "A5":
            return item == self.BEGIN
        if rule == "A3":
            return self.count[i] >= self.batch.k[i]
        return self.count[i] >= 1                   # A2, B2: first valid landmark reached by walking

    def label(self, t: int, rd) -> Labels | None:
        b = self.batch
        if t < b.t_query:
            return None
        B = b.B
        cmd = np.full(B, STAY)
        cue = np.zeros(B, dtype=np.int64)
        used = np.zeros(B, dtype=bool)
        answer = np.full(B, -1)
        if t >= b.t_act:
            if b.n_show and t == b.t_act:
                self.x_item = self._nearest(rd.x_perc)
            q = t - b.t_act
            blank = rd.blank.detach().cpu().numpy()
            bs_t = getattr(rd, "blank_strict", None)
            blank_strict = blank if bs_t is None else bs_t.detach().cpu().numpy()
            nearest = self._nearest(rd.x_rec)
            self._last_nearest = nearest.astype(np.int64, copy=True)
            self._last_blank = blank.astype(np.float64, copy=True)
            self._last_blank_strict = blank_strict.astype(np.float64, copy=True)
            # Own-env route-following rules (A1/A2/A3/A5) can use a stricter blank threshold (e.g. 0.15) to avoid
            # v3.5 gain-induced blank jitter at d=3 and shared-site field-edge ghosts, while B0/B2 keep blank_threshold
            # (0.5) so other-environment carryover landmarks (blank up to ~0.32) remain readable.
            use_walk_thr = self.prm.walk_blank_threshold is not None and b.rule in ("A1", "A2", "A3", "A5")
            thr = float(self.prm.walk_blank_threshold) if use_walk_thr else float(self.prm.blank_threshold)
            item = np.where(blank < thr, nearest, -1)
            v_in, v_out = rd.v_in.detach().cpu().numpy(), rd.v_out.detach().cpu().numpy()
            for i in range(B):
                cmd[i], cue[i], used[i], answer[i] = self._one(
                    i, q, int(item[i]), float(blank[i]), float(blank_strict[i]), v_in[i], v_out[i]
                )
            self._off_run = np.where(self.off, self._off_run + 1, 0)
            self.off_trace[t] = self._off_run
            self.pending_trace[t] = (self.pending >= 0) & (self.stage == WALK) & ~self.off
        self.lab_cmd, self.lab_cue = cmd.copy(), cue.copy()
        return Labels(cmd=cmd, cue=cue, cue_used=used, answer=answer)

    def _one(self, i: int, q: int, item: int, blank: float, blank_strict: float,
             v_in: np.ndarray, v_out: np.ndarray) -> tuple[int, int, bool, int]:
        rule = self.batch.rule
        is_this = int(self.batch.scope[i]) == self.strict_id

        if rule == "B0":
            b_val = blank_strict if is_this else blank
            ans = item if (item >= 0 and b_val < self.prm.blank_threshold) else self.NONE
            if self.done_q[i] < 0:
                self.done_q[i], self.held[i] = q, ans
            return STAY, 0, False, ans

        if self.stage[i] == DONE:
            return STAY, 0, False, int(self.held[i])

        if self.stage[i] == START or self.off[i]:
            self.kind[i] = ANCHOR
            target = int(self.last[i]) if self.last[i] >= 0 else self._start_item(i)
            return JUMP, target, True, -1

        if self.stage[i] == ON:
            if item != self.jump_cue[i]:
                self.stuck[i] = True
                self.stage[i], self.done_q[i] = DONE, q
                return STAY, 0, False, -1
            return self._arrive(i, q, item, blank_strict, v_in, v_out, counted=self.kind[i] == ARRIVE, is_this=is_this)

        # WALK stage
        if self.pending[i] >= 0:
            if item == self.pending[i]:
                self.kind[i] = ARRIVE
                return JUMP, item, True, -1
            self.pending[i] = -1
            self.off[i] = True
            self.n_off[i] += 1
            self.kind[i] = ANCHOR
            target = int(self.last[i]) if self.last[i] >= 0 else self._start_item(i)
            return JUMP, target, True, -1

        if item < 0:
            self.blank_run[i] += 1
            if rule != "B2" and self.blank_run[i] >= self.prm.lost_after:
                self.off[i] = True
                self.n_lost[i] += 1
                self.kind[i] = ANCHOR
                target = int(self.last[i]) if self.last[i] >= 0 else self._start_item(i)
                return JUMP, target, True, -1
            return int(self.head[i]), 0, False, -1

        self.blank_run[i] = 0
        if self.walk_steps[i] >= self.min_walk_steps and item != self.last[i]:
            if rule == "B2" and (
                item in self.markers
                or item in self.skipped[i]
                or (is_this and blank_strict >= self.prm.blank_threshold)
            ):
                # Plan A (direct-skip): skip BEGIN/END markers and, under "this" scope, high blank_strict sites
                # (other-env carryover or edge of own-env field) without jumping.
                return int(self.head[i]), 0, False, -1
            self.kind[i] = ARRIVE
            return JUMP, item, True, -1
        return int(self.head[i]), 0, False, -1

    def _arrive(self, i: int, q: int, item: int, blank_strict: float, v_in: np.ndarray, v_out: np.ndarray,
                counted: bool, is_this: bool) -> tuple[int, int, bool, int]:
        rule = self.batch.rule
        replay = self.batch.replay
        if counted:
            if rule == "B2" and is_this and blank_strict >= self.prm.blank_threshold:
                # Other-environment carryover landmark: mark skipped and keep walking along d
                self.last[i] = item
                self.reports[i].append((q, item))
                self.skipped[i].add(item)
                self.n_skipped_carryover[i] += 1
                self.head[i] = int(self.batch.d[i])
                self.blank_run[i] = 0
                self.walk_steps[i] = 0
                self.stage[i] = WALK
                return int(self.head[i]), 0, False, -1
            self.count[i] += 1

        self.last[i] = item
        self.reports[i].append((q, item))
        v = self._heading(i, v_in, v_out)
        if self._finished(i, item) or np.linalg.norm(v) < self.prm.heading_min:
            self.stage[i], self.done_q[i] = DONE, q
            self.held[i] = -1 if replay else item
            return STAY, 0, False, item
        self.head[i] = int(np.argmax(DIR_VEC @ v))
        self.blank_run[i] = 0
        self.walk_steps[i] = 0
        self.stage[i] = WALK
        return int(self.head[i]), 0, False, (item if replay else -1)

    def observe(self, t: int, out) -> None:
        b = self.batch
        if t < b.t_act or b.rule == "B0":
            return
        cmd = out.cmd.argmax(dim=-1).cpu().numpy()
        cue = out.cue.argmax(dim=-1).cpu().numpy()
        same = (cmd == self.lab_cmd) & ((cmd != JUMP) | (cue == self.lab_cue))
        jumped = same & (cmd == JUMP)
        if self.prm.rejoin == "direct":
            start = self.x_item if b.n_show else np.full(b.B, self._start_item(0))
            home = ~same & (cmd == JUMP) & (cue == np.where(self.last >= 0, self.last, start))
            self.kind[home] = ANCHOR
            self.done_q[home & (self.stage == DONE)] = -1
            self.n_home += home
            jumped, same = jumped | home, same | home
            # Early aligning jump: under v3.5 soft cleanup, x_rec already identifies the upcoming landmark before
            # blank drops below 0.5. Accept a jump onto that exact non-marker, non-skipped landmark as ARRIVE.
            early = (~same & (cmd == JUMP) & (self.stage == WALK) & ~self.off
                     & (self.walk_steps >= self.min_walk_steps)
                     & (cue == self._last_nearest) & (cue != self.last)
                     & (self._last_blank < 0.99))
            if early.any():
                for i in np.flatnonzero(early):
                    c_i = int(cue[i])
                    if b.rule == "B2" and (c_i in self.markers or c_i in self.skipped[i]):
                        early[i] = False
                self.kind[early] = ARRIVE
                self.early_trace[t, early] = True
                jumped, same = jumped | early, same | early
            # the jump onto the next landmark was asked for and not executed: ask again while still reading it
            missed = ~same & (self.lab_cmd == JUMP) & (self.kind == ARRIVE) & (self.stage == WALK) & ~self.off
            self.pending[missed] = self.lab_cue[missed]
            self.n_missed += missed & (cmd != STAY)
            same = same | missed
            self.pending[jumped] = -1
        moved = same & (cmd != JUMP) & (cmd != STAY) & (self.stage == WALK)
        self.walk_steps[moved] += 1
        self.stage[jumped] = ON
        self.walk_steps[jumped] = 0
        self.off[jumped] = False
        self.jump_cue[jumped] = cue[jumped]
        away = ~same & (cmd != STAY)
        self.n_off += away
        self.off[away] = True
        undone = away & (self.stage == DONE)
        self.stage[undone] = WALK
        self.done_q[undone] = -1
