# combo_a_v2：组合A，基于修复版官方 OTDF（j018）

OTDF 上游提交 92099c9（2026-11-23）把 `Policy.bc_loss` 改成 `keepdim=True`，策略 loss 从 41e2e62 的广播形式 mean(exp_adv) × mean(bc) 变成逐行 exp(β·A) 加权的 BC。j013–j017 的 OTDF 系列结果都用 41e2e62。本目录在修复版上重做组合A，combo_a/ 保持不变。登记见 research/PLAN.md 的 j017 补记六和 j018。

和 combo_a/src 相比，只有 5 个文件不同（tests/test_local.py 会核对）：

- `otdf_official/algo/OTDF.py`：上游 92099c9 的原字节（sha256 06a4c2fc…），与 41e2e62 只差 keepdim 这一行和文件末尾换行。
- `ca_common.py`：`OTDF_PY_SHA256` 换成修复版的哈希，每次导入前核对。
- `ca_agent.py`：去掉 OTDFFixedAWR。OTDFCoTeach 的选择逻辑不变，策略 loss 在选中的行上逐行加权，每一步断言各项形状。`make_agent` 对每个新 agent 自检：官方 `update_policy` 必须等于逐行加权形式，并且不同于广播形式。自检用独立的 CPU 随机数发生器，不影响全局随机数。
- `summarize.py`：没有 SynthER 组时，冒烟判定不再要求 SynthER run。
- `run.sh`：日志前缀改成 `[combo_a_v2]`。

生成任务目录：

    python methods/combo_a_v2/build_jobs.py --only smoke   # staging/j018_smoke/
    python methods/combo_a_v2/build_jobs.py --only pre     # staging/j018a_{otdfv2,otdfcv2,rho0v2}_s3129/

判定：`python analysis_tools/j018_merge.py --repo .`（中途可加 `--partial`）。本地检查：`python methods/combo_a_v2/tests/test_local.py`。
