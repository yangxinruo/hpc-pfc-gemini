# 第三方模型

clone 在 `$HPC_PFC_EXTERNAL`（默认 `~/Dev/external`）下，不进本 repo。机器可读的清单在 `tools/external_manifest.tsv`
（`tools/fetch_external.sh` 按它拉取）；新增模型时两处都要更新。

规则：不修改 clone 下来的代码；在模型自己的 `.venv` 里运行；本 repo 的代码不 import 它们。
借鉴一小段时复制过来，注释里写明来源 repo、文件、commit 和 license。

| 名字 | 来源 | 固定的 commit | license | 用途 | 状态 |
|---|---|---|---|---|---|
| `vector_hash` | https://github.com/FieteLab/VectorHaSH | `c71317d` | MIT | HPC 底座（Chandra et al. 2025）；阶段 1 先复现路径积分与回忆 | 已原样跑通（2026-10-02）：Fig. 2–3、`Grid_place_tuning`（Fig. 1/4/6）、`11Rooms` 的路径积分部分 |
| `tem` | 待定：原版（Whittington et al. 2020）或 PyTorch 重写版，clone 前和用户确认 | — | 待查 | paper 2 的非欧结构；对照 | 未 clone |

## 记录

每个模型跑过之后，在这里补充：环境怎么建、能否跑通、遇到的坑、从中借鉴了什么。

### vector_hash（2026-10-02，`lab/vhash-baseline`）

- **环境**：用系统的 `/usr/bin/python3`（3.9.6；作者的 notebook 是 3.9.7）建 `.venv`，再在 venv 里
  `pip install "numpy==1.26.4" scipy matplotlib tqdm nbclient nbformat ipykernel`
  （得到 scipy 1.13.1、matplotlib 3.9.4、nbclient 0.10.2、ipykernel 6.31.0；完整列表在每个 run 的 `run_meta.json` 里）。
  之后为 `11Rooms` 的 `MLPClassifier` 加装了 `scikit-learn`（1.6.1，Python 3.9 能用的最后一版）。
  repo 没有 requirements 文件。`src/` 里没有用到 numpy 2 删掉的 API，但 `Grid_place_tuning` notebook 用了 `np.product`（numpy 2 已删除），所以这个 venv 固定 numpy 1.26。
- **怎么跑**：`agent-lab/scripts/external/run_external_notebook.py` + `agent-lab/configs/vhash_baseline/*.json`，
  用 nbclient 在这个 `.venv` 里执行 notebook 的副本，原文件不动。基线数字见
  `agent-lab/handoffs/2026-10-02_vhash-baseline.md`。
- **能否跑通**：`Scaffold_testing_Fig_2` 全部 cell 通过；`Full_model_testing_Fig_3` 除了需要 miniImageNet 的 cell 6、7，其余通过；
  `autoencoder_assoc_mem_Fig_3` 没跑（需要 tensorflow 和 miniImageNet）；
  `Grid_place_tuning_curves_and_additional_expts_Fig1_4_6` 全部 cell 通过（每个 kernel 约 4.6 GB 内存，约 2.5 分钟）；
  `11Rooms_11Maps_Fig_4` 的 cell 0–21（路径积分）通过，每个 seed 十几秒；cell 22–65（六边形作图、重映射统计）没跑。
- **坑**：
  - notebook 不设 seed（代码用 numpy 全局 RNG）。
  - notebook 以 clone 为当前目录运行，`Grid_place_tuning` 的 cell 19 会 `plt.savefig` 一个 PDF 到 clone 里；
    runner 现在会把运行中新出现的文件挪到 run 目录的 `notebook_outputs/`。
  - numpy 1.26 的 wheel 用 OpenBLAS，默认线程数下 `pinv` 会慢上千倍（3600×600：102 s 对 0.1 s）。
    运行时设 `OPENBLAS_NUM_THREADS=4`；已核对过不影响结果（逐位相同）。
  - Fig. 3 的 cell 4、5 用到的 `pbook/Wpg/Wgp` 定义在 cell 6 里；作者是按 `execution_count` 的顺序跑的（0,1,2,3,6/7,4,5,…），不是文档顺序。
  - Fig. 3 cell 6 的数据路径是 `../../BW_miniimagenet_…npy`，指到 clone 外面；数据要用 `miniimagenet_processing.ipynb` 另外生成。
  - Fig. 2–3 默认的 `gen_gbook([9,16,25], …)` 把 3600 个 grid 状态按中国剩余定理排成一列（"optimal / rank-ordered" 顺序），
    没有空间上的相邻关系；真正的 2D 排列是 `gen_gbook_2d`（notebook 里注释掉的 hairpin / spiral）。Fig. 2–3 不含 path integration；
    含 path integration 的是 `11Rooms_11Maps_Fig_4`、`SplitterCells`、`VectorHASH_minimal_MLP_seq_Fig_5`、`Grid_place_tuning_curves…`。
  - `train_gcpc`（place → grid）是 Hebbian（`1/Npatts · g pᵀ`）；`pseudotrain_Wsp/Wps`（sensory ↔ place）是伪逆。
  - **`Grid_place_tuning` 不含路径积分**：轨迹上的 grid 状态是按真实位置从 codebook 里查的（`gbook_loc = path_loc`；
    会让它偏移的那段循环写成了 `for t in []`）。路径积分在 `11Rooms_11Maps_Fig_4`（cell 20）、`SplitterCells`、
    `VectorHASH_minimal_MLP_seq_Fig_5` 里：`g ← W_gg g`，`W_gg` 是每个模块内的置换矩阵（`path_integration_Wgg_2d`），
    所以平移是精确的；每一步的动作由 sklearn 的 `MLPClassifier` 从 place 状态预测，需要在 venv 里装 scikit-learn。
- **借鉴了什么**（`lab/vhash-numpy-rewrite`）：
  - `agent-lab/hpcpfc_lab/hpc/` 按 `gen_gbook` / `gen_gbook_2d`、`path_integration_Wgg_2d`、`gridCAN_2d`、`nonlin`、`train_gcpc`、
    `pseudotrain_Wps/Wsp`、`dynamics_gs_vectorized_patts` 的数学重写（不是复制），docstring 里注明对应的文件和函数。
  - `agent-lab/tests/vhash_original.py`：上面这些函数**原样复制**（只删了注释），只给测试做对照，文件头写明 repo、commit、MIT。
  - `W_pg` 的稀疏 mask 沿用原写法：有放回地抽 `int((1−c)·Np·Ng)` 个位置置零，所以实际连接概率约为 `exp(−(1−c))`，不是 c
    （Fig. 2–3 的 c = 0.6 实际约 0.67；11Rooms 的 c = 0.1 实际约 0.41）。
  - `gen_gbook([9,16,25])`（Fig. 2–3）在数学上就是周期 9、16、25 的 1D 环；我们的 1D 回归用这组周期。
