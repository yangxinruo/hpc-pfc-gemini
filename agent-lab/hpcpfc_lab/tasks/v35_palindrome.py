"""Native V3.5 finite-tape palindrome program and independent string-based scoring."""

from dataclasses import dataclass

import numpy as np
import torch

from hpcpfc_lab.model.mec import STAY, move_index
from hpcpfc_lab.model.pfc import PFCOut, onehot_logits
from hpcpfc_lab.model.step import step
from hpcpfc_lab.model.v3_m0_step_check import decode_pos, palindrome_machine
from hpcpfc_lab.tasks.v35_counter import StopFinished, make_probe, prepare_words, query_input, readout_names

A, B, MARK = 2, 3, 4


def word(number, width):
    return [A + int(c) for c in format(number, f"0{width}b")]


def expected_tape(symbols, begin):
    """Mark outside pairs until the first mismatch, using direct string indexing."""
    tape = list(symbols)
    for lo in range((len(tape) + 1) // 2):
        hi = len(tape) - 1 - lo
        tape[lo] = MARK
        if symbols[lo] != symbols[hi]:
            break
        tape[hi] = MARK
    return [begin, *tape, begin + 1]


@dataclass
class PalPlan:
    actions: np.ndarray
    head: int


def plan(symbols, begin, gap):
    """Compile the archived Check K table to per-physical-step teacher labels."""
    tm, sp = palindrome_machine(begin, begin + 3)
    tape = [begin, *symbols, begin + 1]
    pos = state = 0
    actions = []
    for _ in range(4 * len(tape) ** 2):
        col = tm.col[tape[pos]]
        wr, move, state = (int(v[state, col]) for v in (tm.write, tm.move, tm.next))
        if wr >= 0:
            tape[pos] = wr
        if tm.halting[state]:
            accept = state == sp["accept"]
            if state not in (sp["accept"], sp["reject"]) or accept != (symbols == symbols[::-1]):
                raise ValueError("Check K disagrees with string reversal")
            if tape != expected_tape(symbols, begin):
                raise ValueError("Check K disagrees with direct pair marking")
            actions.append((STAY, -1, begin + int(accept)))
            return PalPlan(np.array(actions), pos)
        cmd = move_index((move, 0))
        actions.append((cmd, wr, begin + 2))
        actions.extend([(cmd, -1, begin + 2)] * (gap - 1))
        pos += move
        if not 0 <= pos < len(tape):
            raise ValueError("Check K moved beyond a tape marker")
    raise ValueError("Check K exceeded the palindrome step bound")


class PalTeacher:
    """An explicit scripted ceiling and training teacher. Never used by the learned policy."""

    def __init__(self, plans, begin, dtype):
        self.tick = 0
        length = max(len(p.actions) for p in plans)
        pad = np.empty((length, len(plans), 3), dtype=int)
        pad[:] = (STAY, -1, begin + 2)
        for i, p in enumerate(plans):
            pad[:len(p.actions), i] = p.actions
        self.labels = torch.as_tensor(pad)
        self.vocab = begin + 3
        self.dtype = dtype

    def __call__(self, state, inp):
        cmd, w, y = self.labels[self.tick].unbind(1)
        self.tick += 1
        def hot(idx, classes):
            return onehot_logits(idx, classes, dtype=self.dtype)
        return PFCOut(hot(cmd, 6), hot(w.clamp_min(0), self.vocab), hot(y, self.vocab),
                      w_logits=hot(w >= 0, 2))


def initial(model, origins, numbers, width, gap):
    begin = model.cfg.n_items
    words = [word(int(n), width) for n in numbers]
    tapes = np.array([[begin, *s, begin + 1] for s in words])
    st, paths = prepare_words(model, origins, tapes, gap, head=0)
    return st, paths, words


@torch.no_grad()
def teacher_data(model, cfg):
    origins = cfg["train_origins"]
    inp = query_input(model, len(origins))
    begin = model.cfg.n_items
    bank = []
    for width in cfg["pal_train_widths"]:
        for n in range(2 ** width):
            st, _, words = initial(model, origins, [n] * len(origins), width, cfg["gap"])
            p = plan(words[0], begin, cfg["gap"])
            teacher = PalTeacher([p] * len(origins), begin, model.cfg.torch_dtype)
            signals = []
            for _ in p.actions:
                signals.append(torch.cat([getattr(st, k).reshape(len(origins), -1) for k in readout_names(model)], 1))
                st, _ = step(model, teacher, st, inp)
            cmd, w, y = torch.as_tensor(p.actions).unbind(1)
            labels = torch.stack([cmd, (w >= 0).long(), w.clamp_min(0), y], 1)
            bank.extend((s, labels) for s in torch.stack(signals).unbind(1))
    return bank


@torch.no_grad()
def evaluate_batch(model, policy, origins, numbers, width, gap, cap):
    begin = model.cfg.n_items
    st, paths, words = initial(model, origins, numbers, width, gap)
    plans = [plan(w, begin, gap) for w in words]
    batch = len(origins)
    # In learned arms the plans are used exclusively by the scorer below.
    if policy is None:
        policy = PalTeacher(plans, begin, model.cfg.torch_dtype)
    stopped = StopFinished(policy, batch)
    inp = query_input(model, batch)
    trace = []
    for _ in range(cap):
        pos = decode_pos(model, st.g)
        st, out = step(model, stopped, st, inp)
        answer = out.y.argmax(1)
        halt = ((answer == begin) | (answer == begin + 1)) & ~stopped.finished
        code = torch.where(halt, answer, begin + 2).numpy()
        wr = np.where(out.wrote.numpy(), out.cue.argmax(1).numpy(), -1)
        trace.append(np.column_stack((out.cmd.argmax(1).numpy(), wr, code, pos)))
        stopped.finished |= halt
        if stopped.finished.all():
            break
    trace = np.array(trace)
    final = make_probe(model, paths)(st)
    heads = decode_pos(model, st.g)
    rows = []
    for i, (w, p) in enumerate(zip(words, plans)):
        ends = np.flatnonzero(trace[:, i, 2] != begin + 2)
        halt = int(ends[0] + 1) if len(ends) else None
        history = trace[:halt, i, :3]
        target = w == w[::-1]
        correct_answer = halt is not None and history[-1, 2] == begin + int(target)
        tape_ok = final[i].tolist() == expected_tape(w, begin)
        head_ok = np.array_equal(heads[i], paths[i, p.head])
        nsteps = min(len(history), len(p.actions))
        bad = np.flatnonzero((history[:nsteps] != p.actions[:nsteps]).any(1))
        strict = bool(correct_answer and tape_ok and head_ok and halt == len(p.actions) and not len(bad))
        rows.append(dict(number=int(numbers[i]), width=width, origin=list(map(int, origins[i])),
                         palindrome=target, answer_ok=bool(correct_answer), tape_ok=tape_ok, strict=strict,
                         halt=halt, expected_steps=len(p.actions), final_tape=final[i].tolist(),
                         final_head=heads[i].tolist(), writes=int((history[:, 1] >= 0).sum()),
                         first_bad=int(bad[0] + 1) if len(bad) else None))
    return rows, trace
