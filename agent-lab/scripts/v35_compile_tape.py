"""Construct a single native GRUPFC checkpoint for two finite-tape programs with no training."""

import argparse
import json
from pathlib import Path

import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.pfc import GRUPFC
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.route_write import TOKEN_DIM_WRITE
from hpcpfc_lab.tasks.train import trainable
from hpcpfc_lab.tasks.v35_tape_compiler import compile_pfc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/v35/finite_tape_compiled.json"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(1)
    spec = preset_config("v3.5", pfc_write=True, noise_sigma=cfg["train_sigma"])
    model = build_model(spec, cfg["model_seed"])
    pfc = GRUPFC(spec, model.cortex.E, TOKEN_DIM_WRITE, 0)
    info = compile_pfc(pfc, cfg)
    folder = new_run_dir("v35_tape_compiled")
    write_run_meta(folder, cfg, cfg["model_seed"], extra=dict(graph=info, updates=0, torch_version=torch.__version__))
    torch.save(dict(step=0, params={k:v.detach().clone() for k,v in trainable(model,pfc)}), folder / "final.pt")
    print(folder, info, flush=True)


if __name__ == "__main__":
    main()
