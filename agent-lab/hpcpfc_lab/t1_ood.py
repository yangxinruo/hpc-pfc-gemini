"""Out-of-distribution tests of trained T1 first-form PFCs, for both interfaces (I-command: t1_rnn; I-query: t1_query).

New room: the same scaffold and vocabulary (the same seed), a room of the same size elsewhere on the grid range; its
route, place states and (I-query) slot keys are rebuilt there. The test set is drawn from the same "test" stream, so
every trial is the training-room trial translated to the new room (same route indices, directions, k and placements).
The model is evaluated as it is, without retraining. I-command's commands are relative (velocities), so it should
transfer by construction; I-query's PFC has to name absolute addresses it never saw during training.

Held-out k and the number of training environments are training settings (split.train_k, split.n_train_envs) and run
through the ordinary training scripts.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch

from hpcpfc_lab.hpc.routes import Box
from hpcpfc_lab.pfc.bridge import Room
from hpcpfc_lab.t1_rnn import World, build_world, config_from_raw


def new_room_world(world: World, lower) -> World:
    """The same scaffold and vocabulary, a room of the same size with lower corner `lower` (route and place states
    rebuilt there)."""
    box = world.room.box
    room = Room.build(world.room.scaffold, Box(box.dim, box.size, tuple(int(c) for c in lower)),
                      world.room.pinv_cutoff)
    return dataclasses.replace(world, room=room)


def interface_of(raw: dict) -> str:
    """"query" for an I-query run (its config has a query section), else "command"."""
    return "query" if "query" in raw else "command"


def load_trained(run_dir: Path):
    """(interface, world, model) of a finished training run (config.json + model.pt)."""
    from hpcpfc_lab import t1_query, t1_rnn

    saved = json.loads((run_dir / "config.json").read_text())
    raw, seed = saved["raw"], saved["seed"]
    kind = interface_of(raw)
    if kind == "query":
        conf = t1_query.query_config_from_raw(raw, str(run_dir / "config.json"))
        world = build_world(conf, seed)
        model = t1_query.make_model(world)
    else:
        conf = config_from_raw(raw, str(run_dir / "config.json"))
        world = build_world(conf, seed)
        model = t1_rnn.make_model(world, conf.pfc)
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    model.eval()
    return kind, world, model


def evaluate_new_room(run_dir: Path, lower) -> tuple[str, dict, dict]:
    """(interface, summary, arrays) of a trained model on the test set translated to the room at `lower`."""
    from hpcpfc_lab import t1_query, t1_rnn

    kind, world, model = load_trained(run_dir)
    w2 = new_room_world(world, lower)
    evaluate = t1_query.evaluate if kind == "query" else t1_rnn.evaluate
    summary, arrays = evaluate(model, w2)
    summary["room_lower"] = list(w2.room.box.lower)
    return kind, summary, arrays
