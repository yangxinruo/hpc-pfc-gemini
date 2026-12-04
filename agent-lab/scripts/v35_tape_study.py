"""Frozen-weight counterfactuals for the V3.5 finite-tape controller."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch

from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_counter import execute, score_execution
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


if __name__ == "__main__":
    main()
