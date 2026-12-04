"""Frozen-weight counterfactuals for the V3.5 finite-tape controller."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.step import step
from hpcpfc_lab.model.v3_m0_step_check import ScriptPFC, decode_pos
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_counter import execute, prepare_tapes, query_input, reference, score_execution
from scripts.v35_counter_train import init_model, summarize


class TranslatedReadout:
    """Diagnostic intervention on the spatial readout delivered to the PFC."""

    def __init__(self, model, pfc, shift):
        self.model, self.pfc, self.shift = model, pfc, shift

    def __call__(self, st, inp):
        if self.shift is None:
            r = torch.zeros_like(st.r)
        else:
            d = st.g.new_tensor([[0, self.shift]]).expand(len(st.g), -1)
            g = self.model.mec.displace(st.g, d)
            r = self.model.exit1(self.model.ca3.address(g))
        return self.pfc(replace(st, r=r), inp)


def diagnose(model, pfc, cfg, folder):
    pfc.cfg = replace(pfc.cfg, noise_sigma=0)
    rows = []
    for side, shift in (("train", 32), ("eval", -32)):
        origins = cfg[side + "_origins"]
        for name, policy in (("native", pfc), ("sham", TranslatedReadout(model, pfc, 0)),
                             ("translated", TranslatedReadout(model, pfc, shift)),
                             ("zero", TranslatedReadout(model, pfc, None))):
            for start in cfg["starts"]:
                run = execute(model, policy, origins, start, cfg)
                scores = score_execution(run, start, cfg, model.cfg.n_items)
                rows.append(dict(side=side, arm=name, start=start, summary=summarize(scores), trials=scores))
            print(side, name, [r["summary"]["full_ok"] for r in rows[-3:]], flush=True)
    (folder / "diagnosis.json").write_text(json.dumps(rows, indent=2))


@torch.no_grad()
def boundary_readouts(model, cfg):
    origins = cfg["train_origins"] + cfg["eval_origins"]
    batch = len(origins)
    inp = query_input(model, batch)
    teacher = ScriptPFC(model)
    rows = []
    for start in (0, 2 ** cfg["bits"] - 1):
        st, _ = prepare_tapes(model, origins, start, cfg["bits"], cfg["gap"])
        actions, _ = reference(start, cfg["bits"], cfg["gap"], increments=1)
        for tick, a in enumerate(actions, 1):
            pos = decode_pos(model, st.g)
            ids = model.cortex.nearest(st.x_rec)
            strength = st.mem.read(st.ca1_a, torch.zeros_like(st.x_rec)).s
            strict = model._blank_strict(strength)
            rows.extend(dict(start=start, tick=tick, origin=o, xy=pos[i].tolist(), symbol=int(ids[i]),
                             blank=float(st.blank[i]), strict=float(strict[i]), mismatch=float(st.n[i]))
                        for i,o in enumerate(origins))
            teacher.set(np.full(batch,a.cmd), np.full(batch,max(0,a.write)), np.full(batch,a.write >= 0))
            st, _ = step(model, teacher, st, inp)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/v35/counter.json"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    torch.set_num_threads(1)
    folder = new_run_dir("v35_tape_diagnosis")
    write_run_meta(folder, cfg, cfg["model_seed"], extra=dict(checkpoint=str(args.checkpoint.resolve()),
                   checkpoint_sha256=digest, torch_version=torch.__version__, noise_override=0, translation_y=32))
    print(folder, flush=True)
    model, pfc = init_model(cfg, args.checkpoint)
    diagnose(model, pfc, cfg, folder)
    (folder / "boundary_readouts.json").write_text(json.dumps(boundary_readouts(model, cfg)))


if __name__ == "__main__":
    main()
