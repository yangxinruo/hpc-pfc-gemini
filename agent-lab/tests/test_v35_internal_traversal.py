import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.tasks.v35_capacity import Episodes, encode, make_model
from hpcpfc_lab.tasks.v35_internal_traversal import (
    GraphMemory, TraversalPFC, ceiling, draw_graphs, questions, targets,
)


CFG = json.loads((Path(__file__).parents[1] / "configs/v35/internal_traversal.json").read_text())


def test_single_selected_read_matches_native_steps_and_script_follows_graph():
    cfg = dict(CFG, test_graphs=4)
    model = make_model(cfg, 32)
    graphs = draw_graphs(cfg, 8, "test")
    memory = GraphMemory(model, graphs, cfg)
    s, e, d = graphs.triples.unbind(2)
    ids = s*cfg["edge_types"] + e
    ep = Episodes(ids.numpy(), d.numpy(), np.tile(np.arange(8), (4, 1)), graphs.sites)
    native = encode(model, ep, cfg["n_contexts"]).hpc[8:, :, :model.n_s]
    for i in range(8):
        torch.testing.assert_close(memory.read(s[:, i], e[:, i]), native[i])
    start, edges = questions(graphs, 6, 2, np.random.default_rng(31))
    assert torch.equal(ceiling(model, memory, start, edges), targets(graphs, start, edges))


def test_blank_answer_queries_follow_model_outputs_even_for_absent_nodes():
    cfg = dict(CFG, test_graphs=2)
    model = make_model(cfg, 8)
    graphs = draw_graphs(cfg, 8, "test")
    start, edges = questions(graphs, 4, 2, np.random.default_rng(12))
    policy = TraversalPFC(cfg, model.cfg)
    z = policy.query_state(graphs.triples, start, edges, 0)
    asked = []
    def record(source, edge):
        asked.append((source.tolist(), edge.tolist()))
        return z.new_zeros(len(z), model.n_s)
    with torch.no_grad():
        policy.source.weight.zero_()
        policy.source.bias.zero_()
        policy.source.bias[15] = 9
        policy.edge.weight.zero_()
        policy.edge.bias[:] = torch.tensor([0, 9])
        policy.answer(z, record, 7, 0)
    assert asked == [([15, 15], [1, 1])]*7
