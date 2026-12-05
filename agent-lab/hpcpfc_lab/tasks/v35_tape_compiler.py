"""Install two bounded-tape transition tables into the native GRUCell and linear heads."""

from collections import defaultdict
from dataclasses import dataclass, field

import torch

from hpcpfc_lab.model.mec import STAY, move_index
from hpcpfc_lab.model.v3_m0_step_check import counter_machine, palindrome_machine


@dataclass
class Node:
    cmd: int
    write: int = -1
    answer: int = -1
    symbol: int | None = None
    initial: bool = False
    parents: list[int] = field(default_factory=list)


def append_machine(nodes, tm, initial_symbols, answers, gap):
    """Emit one decision node per defined transition and shared movement-delay chains."""
    incoming = defaultdict(list)
    transitions = []
    moving = defaultdict(list)
    for state in range(tm.error):
        for col, symbol in enumerate(tm.symbols):
            dest = int(tm.next[state, col])
            if dest == tm.error:
                continue
            delta = int(tm.move[state, col])
            node = Node(move_index((delta, 0)), int(tm.write[state, col]), answers.get(dest, -1),
                        symbol, state == 0 and symbol in initial_symbols)
            index = len(nodes)
            nodes.append(node)
            transitions.append((index, state))
            if tm.halting[dest]:
                if delta or dest not in answers:
                    raise ValueError("terminal transition must stay and have a defined output")
            elif delta and gap > 1:
                moving[delta, dest].append(index)
            else:
                incoming[dest].append(index)
    for (delta, dest), parents in moving.items():
        cmd = move_index((delta, 0))
        for _ in range(gap - 1):
            index = len(nodes)
            nodes.append(Node(cmd, parents=parents))
            parents = [index]
        incoming[dest].extend(parents)
    for index, state in transitions:
        nodes[index].parents = incoming[state]


@torch.no_grad()
def compile_pfc(pfc, cfg):
    """Use signed node activations and a constant population. Runtime is ordinary GRUPFC.forward."""
    begin = pfc.n_vocab - 3
    counter, _ = counter_machine(begin, pfc.n_vocab)
    pal, symbols = palindrome_machine(begin, pfc.n_vocab)
    nodes = []
    append_machine(nodes, counter, {0, 1}, {2: begin + 1}, cfg["gap"])
    append_machine(nodes, pal, {begin}, {symbols["accept"]: begin+1, symbols["reject"]: begin}, cfg["gap"])
    h = pfc.gru.hidden_size
    count = len(nodes)
    nc = cfg["constant_units"]
    if count + nc > h or nc < 1:
        raise ValueError("compiled graph and constant units exceed available GRU capacity")
    constants = slice(count, count + nc)
    alphabet = sorted({n.symbol for n in nodes if n.symbol is not None})
    if len(alphabet) > pfc.cfg.d_read or not pfc.cfg.tie_item_heads:
        raise ValueError("compiler requires an adequate sensory projection and tied item heads")
    for param in pfc.parameters():
        param.zero_()
    # Recover one coefficient per stored symbol from the ordinary sensory readback.
    pfc.R_r.weight[:len(alphabet)].copy_(torch.linalg.pinv(pfc.E[alphabet].T))
    gru, gain = pfc.gru, cfg["threshold_gain"]
    gru.bias_ih[:h] = cfg["gate_bias"]
    gru.bias_ih[h:2*h] = -cfg["gate_bias"]
    gru.bias_ih[2*h+count:2*h+count+nc] = gain
    read_start = pfc.token_dim + pfc.cfg.d_read
    for i, node in enumerate(nodes):
        row = 2*h+i
        initial = int(node.initial)
        parents = node.parents
        # Eligibility is sum((h_parent+1)/2) after initialization; at z=0 it is 'initial'.
        gru.weight_hh[row, parents] = gain / 2
        gru.weight_hh[row, constants] = gain * (len(parents)/2 - initial) / nc
        threshold = .5
        if node.symbol is not None:
            gru.weight_ih[row, read_start+alphabet.index(node.symbol)] = gain
            threshold = 1.5
        gru.bias_ih[row] = gain * (initial-threshold)

    # Choice of command from the single active node. Each membership sum has value 0 or 1.
    pfc.W_cmd.bias.fill_(-1)
    for cmd in {n.cmd for n in nodes}:
        indices = [i for i,n in enumerate(nodes) if n.cmd == cmd]
        pfc.W_cmd.weight[cmd, indices] = .5
        pfc.W_cmd.bias[cmd] = len(indices)/2
    writing = [i for i,n in enumerate(nodes) if n.write >= 0]
    pfc.W_write.weight[1, writing] = .5
    pfc.W_write.bias[1] = len(writing)/2 - .5

    def bound_head(head, classes, default):
        # Encode default plus sparse symbol overrides; constant units supply the affine offset.
        offset = pfc.E[default].clone()
        for item in sorted(set(classes) - {-1, default}):
            indices = [i for i,c in enumerate(classes) if c == item]
            direction = pfc.E[item] - pfc.E[default]
            head.weight[:, indices] = direction[:, None] / 2
            offset += direction * (len(indices)/2)
        head.weight[:, constants] = offset[:, None] / nc

    bound_head(pfc.U_c, [n.write for n in nodes], 0)
    bound_head(pfc.U_y, [n.answer for n in nodes], begin + 2)
    return dict(transition_nodes=sum(n.symbol is not None for n in nodes),
                transit_nodes=sum(n.symbol is None for n in nodes), constant_units=nc,
                unused_units=h-count-nc, alphabet=alphabet,
                max_in_degree=max(len(n.parents) for n in nodes))
