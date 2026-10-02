# HPC–PFC Workspace

Research workspace for hippocampus–prefrontal cortex modeling.

## Structure

| Folder | Role |
|---|---|
| `core/` | Canonical implementation that I understand and maintain |
| `agent-lab/` | AI-agent-led exploration and alternative implementations |
| `external/` | Third-party repositories used for reference, reproduction, or comparison |
| `shared/` | Project-level task specifications and benchmarks shared across implementations |

## Working principles

### core/
- Main scientific implementation.
- Architecture and core modeling decisions are manually controlled.
- Agent assistance is allowed, but changes should be understood and reviewed.

### agent-lab/
- High-freedom exploration space for AI agents.
- May contain alternative architectures, experiments, agent logs, and temporary implementations.
- Code is not automatically promoted into `core/`.

### external/
- Preserve third-party repositories as independently cloned Git repositories.
- Do not treat them as part of `core`.
- Record purpose, source, tested commit, and relevant notes in `external/README.md`.

### shared/
- Common task definitions and benchmark specifications.
- Avoid placing shared model implementation code here.

## Promotion rule

Agent/external results should generally transfer into `core` as ideas, specifications,
or validated mechanisms rather than by directly merging entire implementations.

## Git

`hpc-pfc` is not a git repo, instead the subfolders are organized as git repos. The basic structure works like:

Dev/projects/
└── hpc_pfc/
    ├── core/                       # Repo A：你自己的 canonical implementation
    │   ├── .git/
    │   ├── src/
    │   ├── scripts/
    │   ├── tests/
    │   └── results/
    │
    ├── agent-lab/                  # Repo B：agent 主导探索
    │   ├── .git/
    │   ├── src/
    │   ├── experiments/
    │   ├── results/
    │   ├── agent_runs/
    │   └── AGENTS.md
    │
    ├── external/                   # Repo C/D/E...：第三方代码
    │   ├── tem/
    │   │   └── .git/
    │   ├── vector_hash/
    │   │   └── .git/
    │   └── some_hpc_model/
    │       └── .git/
    │
    ├── shared/
    │   ├── task_specs/
    │   └── benchmark_specs/
    │
    └── hpc_pfc.code-workspace
