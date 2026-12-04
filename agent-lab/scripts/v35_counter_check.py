"""Cross-check the unmodified Check K executor against integer arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hpcpfc_lab.model.build import build_model
from hpcpfc_lab.model.config import preset_config
from hpcpfc_lab.model.v3_m0_check import V3M0Params
from hpcpfc_lab.model.v3_m0_step_check import counter_machine, decode_pos, tape_path
from hpcpfc_lab.model.v35_m0_check import _read_tape_v35, _run_tm_with_nu
from hpcpfc_lab.paths import new_run_dir, write_run_meta
from hpcpfc_lab.tasks.v35_counter import integer_tape, straight_path


@torch.no_grad()
def audit(model, path, gap, bits, start):
    tm, symbols = counter_machine(model.cfg.n_items, model.cortex.n_vocab)
    begin, end = symbols["begin"], symbols["end"]
    initial = integer_tape(start, bits, begin, end)[None, :]
    checks = []
    tick = 0

    def after(st, head, prev, state):
        nonlocal tick
        tick += 1
        if prev[0] == 1 and state[0] == 0:
            value = start + len(checks) + 1
            observed = _read_tape_v35(model, st, path)[0]
            ok = (np.array_equal(observed, integer_tape(value, bits, begin, end))
                  and np.array_equal(decode_pos(model, st.g)[0], path[1]))
            checks.append(dict(value=value, tick=tick, ok=bool(ok), tape=observed.tolist()))

    run = _run_tm_with_nu(model, tm, path, gap, initial, 1, 6 * 2 ** bits, after=after)
    final = _read_tape_v35(model, run["st"], path)[0]
    overflow = (bool(run["halted"][0]) and run["state"][0] == 2
                and np.array_equal(decode_pos(model, run["st"].g)[0], path[-1])
                and np.array_equal(final, integer_tape(0, bits, begin, end)))
    ok = (len(checks) == (1 << bits) - 1 - start and all(c["ok"] for c in checks)
          and overflow and run["pointer_lost"] == 0)
    return dict(bits=bits, start=start, gap=gap, path=path.tolist(), ticks=tick,
                physical_steps=tick * gap, completed=len(checks), matches=sum(c["ok"] for c in checks),
                overflow=bool(overflow), final_tape=final.tolist(), pointer_lost=run["pointer_lost"],
                writes=run["write_nu_count"], first_wrong=next((c for c in checks if not c["ok"]), None),
                pass_all=bool(ok), checkpoints=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/v35/counter.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    torch.set_num_threads(1)
    folder = new_run_dir("v35_counter_script")
    write_run_meta(folder, config, seed=config["script_seeds"])
    print(folder, flush=True)
    rows = []
    for seed in config["script_seeds"]:
        model = build_model(preset_config("v3.5", noise_sigma=0), seed)
        snake, stride = tape_path(model, V3M0Params(), "sites", 10, np.random.default_rng([seed, 35, 11]))
        cases = [("check_k", snake, stride, 8, 0)]
        bits, gap = config["bits"], config["gap"]
        straight = straight_path(config["eval_origins"][0], bits, gap)
        cases.extend(("straight", straight, gap, bits, start) for start in config["starts"])
        for layout, path, stride, width, start in cases:
            row = dict(seed=seed, layout=layout, **audit(model, path, stride, width, start))
            rows.append(row)
            print(seed, layout, start, row["matches"], row["ticks"], row["overflow"], row["pass_all"], flush=True)
        (folder / "checks.json").write_text(json.dumps(rows, indent=2))
    if not all(row["pass_all"] for row in rows):
        raise SystemExit("Counter ceiling failed")


if __name__ == "__main__":
    main()
