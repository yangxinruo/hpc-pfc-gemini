"""Finite binary tapes. Symbols 0 and 1 are item IDs, in physical LSB-first order."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from hpcpfc_lab.model.mec import STAY, move_index
from hpcpfc_lab.model.pfc import onehot_logits
from hpcpfc_lab.model.step import StepInput, step
from hpcpfc_lab.model.v3_m0_check import codes_at
from hpcpfc_lab.model.v3_m0_step_check import ScriptPFC, decode_pos
from hpcpfc_lab.model.v35_m0_check import _visit_env
from hpcpfc_lab.tasks.route import PHASES
from hpcpfc_lab.tasks.route_write import NoWritePFC, RMW_RULE_INDEX, TOKEN_DIM_WRITE


def integer_tape(number, bits, begin, end):
    """Encode an integer independently of the counter transition table."""
    if bits < 1 or not 0 <= number < 2 ** bits:
        raise ValueError("number must fit in the requested tape width")
    digits = [int(c) for c in format(number, f"0{bits}b")[::-1]]
    return np.array([begin, *digits, end], dtype=np.int64)


def straight_path(origin, bits, gap):
    offsets = np.arange(bits + 2) * gap
    return np.asarray(origin) + np.stack((offsets, np.zeros_like(offsets)), axis=-1)


@dataclass(frozen=True)
class Action:
    cmd: int
    write: int = -1
    halt: bool = False


def reference(start, bits, gap, increments=None):
    """Integer-derived physical schedule and completed words, indexed by 1-based tick."""
    if not 0 <= start < 2 ** bits or bits < 1 or gap < 1:
        raise ValueError("invalid tape parameters")
    right, left = move_index((1, 0)), move_index((-1, 0))
    actions, checks = [], {}

    def hop(direction, write=-1):
        actions.append(Action(direction, write))
        actions.extend([Action(direction)] * (gap - 1))

    for value in range(start, 2 ** bits):
        carries = (value ^ (value + 1)).bit_length() - 1
        for _ in range(carries):
            hop(right, 0)
        if carries == bits:
            actions.append(Action(STAY, halt=True))
            break
        hop(left, 1)
        for _ in range(carries):
            hop(left)
        hop(right)
        checks[len(actions)] = value + 1
        if increments is not None and len(checks) == increments:
            break
    return actions, checks


def query_input(model, batch):
    """Constant historical query and RMW token. Contains no episode-dependent fields."""
    token = torch.zeros(batch, TOKEN_DIM_WRITE, dtype=model.cfg.torch_dtype)
    token[:, PHASES.index("query")] = 1
    token[:, RMW_RULE_INDEX] = 1
    return StepInput.make(0, batch, token=token, query=True)


@torch.no_grad()
def prepare_tapes(model, origins, start, bits, gap):
    begin = model.cfg.n_items
    symbols = integer_tape(start, bits, begin, begin + 1)
    return prepare_words(model, origins, np.tile(symbols, (len(origins), 1)), gap, head=1)


@torch.no_grad()
def prepare_words(model, origins, words, gap, head):
    """Preload one symbol row per trial, then position the head for autonomous execution."""
    bits = words.shape[1] - 2
    paths = np.stack([straight_path(origin, bits, gap) for origin in origins])
    if paths.min() < 0 or paths.max() >= model.mec.lattice.side:
        raise ValueError("tape outside model lattice")
    state = model.init_state(paths[:, 0])
    for c, item in enumerate(words.T):
        state, _ = _visit_env(model, state, paths[:, c], item)
    state, _ = _visit_env(model, state, paths[:, head], -1, write=False)
    return state, paths


def make_probe(model, paths):
    """Private evaluation keys at every tape cell, including both markers."""
    batch, cells, _ = paths.shape
    _, h = codes_at(model, paths.reshape(-1, 2))
    a = model.ca1_activity(h, torch.zeros(len(h), dtype=torch.long))
    keys = a.reshape(batch, cells, -1)
    zero = a.new_zeros(batch, model.n_s)

    def probe(state):
        columns = []
        for key in keys.unbind(1):
            rd = state.mem.read(key, zero)
            x, _ = model._apply_cleanup(rd, zero, None, None)
            columns.append(model.cortex.nearest(x))
        return torch.stack(columns, 1).numpy()

    return probe


class StopFinished:
    """After an episode's first END answer, keep its tape and head fixed within the batch."""

    def __init__(self, inner, batch):
        self.inner = inner
        self.finished = torch.zeros(batch, dtype=torch.bool)

    def __call__(self, state, inp):
        out = self.inner(state, inp)
        if not self.finished.any():
            return out
        mask = self.finished[:, None]
        stay = torch.full_like(self.finished, STAY, dtype=torch.long)
        off = torch.zeros_like(stay)
        cmd = onehot_logits(stay, out.cmd_logits.shape[1], dtype=out.cmd_logits.dtype)
        gate = onehot_logits(off, 2, dtype=out.cmd_logits.dtype)
        return replace(out, cmd_logits=torch.where(mask, cmd, out.cmd_logits),
                       w_logits=torch.where(mask, gate, out.w_logits))


@torch.no_grad()
def execute(model, pfc, origins, start, cfg, no_write=False, prepared=None):
    """Autonomous physical steps. Reference checkpoints only schedule read-only probes."""
    bits, gap = cfg["bits"], cfg["gap"]
    batch = len(origins)
    state, paths = prepare_tapes(model, origins, start, bits, gap) if prepared is None else prepared
    probe = make_probe(model, paths)
    _, checks = reference(start, bits, gap)
    snapshots = {}
    policy = StopFinished(NoWritePFC(pfc) if no_write else pfc, batch)
    inp = query_input(model, batch)
    end = model.cfg.n_items + 1
    trace = []
    reports = []
    for tick in range(1, cfg["step_budget"] + 1):
        pos = decode_pos(model, state.g)
        state, out = step(model, policy, state, inp)
        cmd = out.cmd.argmax(1).numpy()
        write = np.where(out.wrote.numpy(), out.cue.argmax(1).numpy(), -1)
        answer = out.y.argmax(1)
        terminal = answer == end
        if cfg.get("dual_terminal"):
            terminal |= answer == end - 1
        halt = terminal & ~policy.finished
        reports.append(answer.numpy())
        trace.append(np.column_stack((cmd, write, halt.numpy(), pos)))
        policy.finished |= halt
        if tick in checks:
            snapshots[tick] = (probe(state), decode_pos(model, state.g))
        if policy.finished.all():
            break
    return dict(trace=np.array(trace), reports=np.array(reports), snapshots=snapshots, tape=probe(state),
                head=decode_pos(model, state.g), paths=paths)


def score_execution(run, start, cfg, begin):
    """Tape and halt scoring is independent of the controller and the write ablation."""
    bits, gap = cfg["bits"], cfg["gap"]
    actions, checks = reference(start, bits, gap)
    expected = np.array([(a.cmd, a.write, a.halt) for a in actions])
    final_word = integer_tape(0, bits, begin, begin + 1)
    rows = []
    for i, path in enumerate(run["paths"]):
        trace = run["trace"][:, i]
        stops = np.flatnonzero(trace[:, 2])
        halt = int(stops[0] + 1) if len(stops) else None
        observed = trace[:halt]
        count = min(len(observed), len(expected))
        deviations = np.flatnonzero((observed[:count, :3] != expected[:count]).any(1))
        first = None
        if len(deviations):
            j = int(deviations[0])
            first = dict(tick=j + 1, xy=observed[j, 3:].tolist(),
                         dx_from_lsb=int(observed[j, 3] - path[1, 0]),
                         expected=expected[j].tolist(), actual=observed[j, :3].tolist())
        checkpoints = []
        for t, number in checks.items():
            ok = False
            if t in run["snapshots"] and (halt is None or halt > t):
                tape, head = run["snapshots"][t]
                target = integer_tape(number, bits, begin, begin + 1)
                ok = np.array_equal(tape[i], target) and np.array_equal(head[i], path[1])
            checkpoints.append(bool(ok))
        tape_ok = np.array_equal(run["tape"][i], final_word)
        halt_ok = (halt == len(actions) and observed[-1, 0] == STAY and observed[-1, 1] == -1
                   and run["reports"][halt-1, i] == begin + 1
                   and np.array_equal(observed[-1, 3:], path[-1]) and np.array_equal(run["head"][i], path[-1]))
        if first is None and halt == len(actions) and run["reports"][halt-1, i] != begin + 1:
            first = dict(tick=halt, xy=observed[-1, 3:].tolist(), dx_from_lsb=int(observed[-1, 3]-path[1,0]),
                         expected_report=begin + 1, actual_report=int(run["reports"][halt-1, i]))
        joint = bool(tape_ok and halt_ok)
        rows.append(dict(start=start, origin=path[0].tolist(), ticks=len(observed), halt=halt,
                         expected_ticks=len(actions), writes=int(np.sum(observed[:, 1] >= 0)),
                         first=first, checkpoint_ok=checkpoints, final_tape=run["tape"][i].tolist(),
                         final_head=run["head"][i].tolist(), tape_ok=bool(tape_ok), halt_ok=bool(halt_ok),
                         terminal_ok=joint, full_ok=joint and all(checkpoints)))
    return rows


READOUTS = ("x_perc", "x_rec", "r", "n", "blank", "v_in", "v_out")


def readout_names(model):
    return READOUTS + (("blank_strict",) if model.cfg.blank_strict else ())


@torch.no_grad()
def teacher_examples(model, cfg):
    """Collect intact native readouts from clean two-increment teacher trajectories."""
    examples = []
    begin = model.cfg.n_items
    origins = cfg["train_origins"]
    inp = query_input(model, len(origins))
    for start in range(2 ** cfg["bits"]):
        state, _ = prepare_tapes(model, origins, start, cfg["bits"], cfg["gap"])
        actions, _ = reference(start, cfg["bits"], cfg["gap"], increments=2)
        signals, labels = [], []
        teacher = ScriptPFC(model)
        for a in actions:
            signals.append(torch.cat([getattr(state, field).reshape(len(origins), -1)
                                      for field in readout_names(model)], 1))
            labels.append([a.cmd, int(a.write >= 0), max(0, a.write), begin + (1 if a.halt else 2)])
            teacher.set(np.full(len(origins), a.cmd), np.full(len(origins), max(0, a.write)),
                        np.full(len(origins), a.write >= 0))
            state, _ = step(model, teacher, state, inp)
        signals = torch.stack(signals)
        labels = torch.tensor(labels)
        examples.extend((signals[:, i], labels) for i in range(len(origins)))
    return examples
