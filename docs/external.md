# 第三方模型

clone 在 `$HPC_PFC_EXTERNAL`（默认 `~/Dev/external`）下，不进本 repo。机器可读的清单在 `tools/external_manifest.tsv`
（`tools/fetch_external.sh` 按它拉取）；新增模型时两处都要更新。

规则：不修改 clone 下来的代码；在模型自己的 `.venv` 里运行；本 repo 的代码不 import 它们。
借鉴一小段时复制过来，注释里写明来源 repo、文件、commit 和 license。

| 名字 | 来源 | 固定的 commit | license | 用途 | 状态 |
|---|---|---|---|---|---|
| `vector_hash` | https://github.com/FieteLab/VectorHaSH | `c71317d` | MIT | HPC 底座（Chandra et al. 2025）；阶段 1 先复现路径积分与回忆 | 已 clone，未运行 |
| `tem` | 待定：原版（Whittington et al. 2020）或 PyTorch 重写版，clone 前和用户确认 | — | 待查 | paper 2 的非欧结构；对照 | 未 clone |

## 记录

每个模型跑过之后，在这里补充：环境怎么建、能否跑通、遇到的坑、从中借鉴了什么。
