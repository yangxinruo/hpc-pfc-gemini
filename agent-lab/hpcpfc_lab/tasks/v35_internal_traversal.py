"""Labelled-graph traversal with explicit study, query and blank answer phases."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Graphs:
    triples: torch.Tensor
    sites: np.ndarray

    def select(self, index):
        return Graphs(self.triples[index], self.sites[index])


def draw_graphs(cfg, load, split):
    rng = np.random.default_rng([cfg[f"{split}_seed"], load])
    degree = cfg["edge_types"]
    count = cfg["test_graphs"] if split == "test" else cfg["graphs_per_train_load"]
    nodes, remainder = divmod(load, degree)
    if remainder or not degree < nodes <= cfg["n_symbols"]:
        raise ValueError("Graph load must admit distinct non-self nearest neighbours")
    labels = rng.random((count, cfg["n_symbols"])).argsort(1)[:, :nodes]
    points = rng.random((count, nodes, 2))
    dist = ((points[:, :, None] - points[:, None])**2).sum(3)
    neighbours = dist.argsort(2)[:, :, 1:degree+1]
    neighbours = np.take_along_axis(neighbours, rng.random(neighbours.shape).argsort(2), axis=2)
    shape = neighbours.shape
    triples = np.stack([np.broadcast_to(labels[:, :, None], shape),
                        np.broadcast_to(np.arange(degree), shape),
                        labels[np.arange(count)[:, None, None], neighbours]], axis=-1).reshape(count, load, 3)
    triples = np.take_along_axis(triples, rng.random((count, load)).argsort(1)[:, :, None], axis=1)
    sites = np.asarray(cfg[f"{split}_sites"])[np.arange(count) % len(cfg[f"{split}_sites"])]
    return Graphs(torch.from_numpy(triples), sites)


def questions(graphs, hops, degree, rng):
    """Only start and relation labels are public. Scoring follows edges separately."""
    batch, load = graphs.triples.shape[:2]
    start = graphs.triples[np.arange(batch), rng.integers(load, size=batch), 0]
    edges = torch.from_numpy(rng.integers(degree, size=(batch, hops)))
    return start, edges


def targets(graphs, start, edges):
    node = start
    answers = []
    src, relation, dest = graphs.triples.unbind(2)
    for edge in edges.T:
        match = (src == node[:, None]) & (relation == edge[:, None])
        if not (match.sum(1) == 1).all():
            raise ValueError("Query does not identify exactly one public triple")
        next_node = (match.long() * dest).sum(1)
        answers.append(torch.stack((node, edge, next_node), dim=1))
        node = next_node
    return torch.stack(answers, dim=1)


class GraphMemory:
    """Native CA1 gain keys and V3.5 RLS binding. No graph lookup table at recall."""

    @torch.no_grad()
    def __init__(self, model, graphs, cfg):
        self.model = model
        self.rows = torch.arange(len(graphs.sites))
        self.degree = cfg["edge_types"]
        h = model.ca3.address(model.mec.encode(graphs.sites))
        gain = model.env_gain(torch.arange(cfg["n_contexts"]), cfg["n_contexts"])
        self.keys = h.repeat_interleave(model.cfg.ca1_copies, dim=-1)[:, None, :] * gain[None]
        mem = model.empty_fields(len(h))
        for triples in graphs.triples.unbind(1):
            src, edge, dest = triples.unbind(1)
            a = self.keys[self.rows, src*self.degree + edge]
            mem, _, _ = mem.write(a, model.cortex.E[dest])
        self.mem = mem

    @torch.no_grad()
    def read(self, source, edge):
        key = self.keys[self.rows, source*self.degree + edge]
        blank = key.new_zeros(len(key), self.model.n_s)
        rd = self.mem.read(key, blank)
        return self.model._apply_cleanup(rd, blank, None, None)[0].float()

    def table(self):
        addresses = range(self.keys.shape[1])
        return torch.stack([self.read(torch.full_like(self.rows, a // self.degree),
                                      torch.full_like(self.rows, a % self.degree)) for a in addresses], dim=1)


def ceiling(model, memory, start, edges):
    """Scripted controller stores the public instructions and follows its own reads."""
    node = start
    trace = []
    alphabet = model.cortex.E[:model.cfg.n_items].float()
    for edge in edges.T:
        found = (memory.read(node, edge) @ alphabet.T).argmax(1)
        trace.append(torch.stack((node, edge, found), 1))
        node = found
    return torch.stack(trace, dim=1)


class TraversalPFC(nn.Module):
    """Two recurrent ticks per answer: generate a query, then integrate its readout.

    Source and edge report heads also select the CA1 context. The pure model
    uses the same timing, public input and target heads without a read channel.
    """

    def __init__(self, cfg, spec, pure=False):
        super().__init__()
        self.nodes, self.degree = cfg["n_symbols"], cfg["edge_types"]
        self.pure = pure
        # Three public fields, plus study/query/answer/read phase flags.
        self.public_dim = 2*self.nodes + self.degree + 4
        width, read_dim = cfg["hidden"], spec.d_read
        n_outputs = 2*self.nodes + self.degree + 2
        def count(h, d):
            return 3*h*(self.public_dim+d+h+2) + (h+1)*n_outputs + spec.n_s*d
        budget = count(width, read_dim)
        if pure:
            width = min(range(1, 3*width), key=lambda h: abs(count(h, 0)-budget))
            read_dim = 0
        self.cell = nn.GRUCell(self.public_dim + read_dim, width)
        self.read_proj = None if pure else nn.Linear(spec.n_s, read_dim, bias=False)
        self.source = nn.Linear(width, self.nodes)
        self.edge = nn.Linear(width, self.degree)
        self.dest = nn.Linear(width, self.nodes)
        self.stop = nn.Linear(width, 2)

    def inputs(self, phase, batch, src=None, edge=None, dst=None):
        x = self.source.weight.new_zeros(batch, self.public_dim)
        rows = torch.arange(batch)
        if src is not None:
            x[rows, src] = 1
        if edge is not None:
            x[rows, self.nodes + edge] = 1
        if dst is not None:
            x[rows, self.nodes + self.degree + dst] = 1
        x[:, self.public_dim-4+phase] = 1
        return x

    def advance(self, x, z, sigma, rec=None):
        if self.read_proj is not None:
            r = x.new_zeros(len(x), self.read_proj.out_features) if rec is None else self.read_proj(rec)
            x = torch.cat((x, r), 1)
        z = self.cell(x, z)
        return z + sigma*torch.randn_like(z) if sigma else z

    def query_state(self, triples, start, edges, sigma):
        batch = len(start)
        z = self.source.weight.new_zeros(batch, self.cell.hidden_size)
        for triple in triples.unbind(1):
            z = self.advance(self.inputs(0, batch, *triple.unbind(1)), z, sigma)
        for tick, edge in enumerate(edges.T):
            z = self.advance(self.inputs(1, batch, start if tick == 0 else None, edge), z, sigma)
        return z

    def answer(self, state, reader, budget, sigma):
        """No graph, start, query sequence, path length or target is supplied here."""
        batch = len(state)
        blank, read = (self.inputs(p, batch) for p in (2, 3))
        rows = []
        for _ in range(budget):
            state = self.advance(blank, state, sigma)
            src, edge, end = self.source(state), self.edge(state), self.stop(state)
            rec = None if reader is None else reader(src.argmax(1), edge.argmax(1))
            state = self.advance(read, state, sigma, rec)
            rows.append((src, edge, self.dest(state), end))
        return tuple(torch.stack(col, dim=1) for col in zip(*rows))


def objective(logits, target):
    *fields, ends = logits
    count = target.shape[1]
    losses = [F.cross_entropy(part[:, :count].flatten(0, 1), target[:, :, i].reshape(-1))
              for i, part in enumerate(fields)]
    losses.append((F.cross_entropy(ends[:, :count].reshape(-1, 2),
                                   torch.zeros(target.shape[0]*count, dtype=torch.long))
                   + F.cross_entropy(ends[:, count], torch.ones(len(target), dtype=torch.long)))/2)
    return sum(losses)
