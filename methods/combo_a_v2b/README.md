# combo_a_v2b：j018b（种子 3130 补齐 + OTDF-VQ 探索组）

基于修复版官方 OTDF（上游 92099c9）。登记见 research/PLAN.md 的 j018b；combo_a_v2/（j018a 的代码）保持不变。

和 combo_a_v2/src 相比，只有 5 个文件不同（tests/test_local.py 会核对）：

- `ca_agent.py`
  - `OTDFDiag`：官方 `train()` 不变，只在 `update_policy` 前加只读诊断；用于 otdf_v2、rho0_v2、otdf_p16_v2。
  - `OTDFValueOnly`（OTDF-VQ）：官方 `train()` 不变，`update_policy` 只把 batch 末尾 128 条目标行交给官方逐行加权的更新；源数据只训练 Q 和 V。
  - `OTDFCoTeach`：训练代码与 j018a 相同，只多一段只读诊断（测试会逐字核对）。
  - 自检：所有组做逐行加权自检；OTDF-VQ 另做目标切片自检，只替换源行时策略 loss 和梯度都不变，并且等于官方更新只吃目标行的结果。自检用独立的发生器或 fork_rng，不改变全局随机数。
- `ca_common.py`：`finalize_diag`、`mean_of_records`（诊断统计，纯 Python）。
- `worker_train.py`：把诊断窗口（评估间隔、`diag_window`）传给 learner；每个评估点取出诊断，并记录 Q、目标 Q、V 网络的哈希。
- `summarize.py`：写出 DIAG.json 和诊断表。冒烟判定需要预检、全部完成、保真（第一次评估与参照 run 相同）、Q/V 配对相同、诊断已记录。
- `run.sh`：日志前缀改成 `[combo_a_v2b]`。

生成任务目录：

    python methods/combo_a_v2b/build_jobs.py --only smoke   # staging/j018b_smoke/
    python methods/combo_a_v2b/build_jobs.py --only packs   # staging/j018b_<组>_s<种子>/ × 6

判定：`python analysis_tools/j018b_merge.py --repo .`（中途可加 `--partial`）。本地检查：`python methods/combo_a_v2b/tests/test_local.py`。
