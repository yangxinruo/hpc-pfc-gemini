#!/bin/bash
# One-time setup of agent-lab on Hoffman2, inside an interactive compute session (installing torch is too heavy
# for a login node):
#   srun --time=01:00:00 --cpus-per-task=2 --mem=8G --pty $SHELL -l
#   bash ~/hpc_pfc/agent-lab/scripts/hoffman2/setup.sh
#
# Expects the clone at $HPCPFC_REPO (default ~/hpc_pfc). Builds agent-lab/.venv with Python 3.12 (Hoffman2's
# module; requirements.lock was frozen on macOS with 3.13, the same versions install on 3.12), the CPU-only torch
# wheel (the PyPI torch for Linux pulls the CUDA libraries, which this CPU-only, float64 workload never uses), then
# the rest of requirements.lock and the package itself, and runs the fast tests.
# Needs outbound internet from the node (PyPI, download.pytorch.org).

set -euo pipefail
REPO=${HPCPFC_REPO:-$HOME/hpc_pfc}
cd "$REPO/agent-lab"
module purge
module load python/3.12.13
python3 --version
git -C "$REPO" config core.hooksPath tools/hooks
python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
TORCH=$(grep '^torch==' requirements.lock)
.venv/bin/python -m pip install -q "$TORCH" --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -q -r requirements.lock
.venv/bin/python -m pip install -q -e . --no-deps
.venv/bin/python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'threads', torch.get_num_threads())"
.venv/bin/python -m pytest -q 2>&1 | tail -n 2
