# 组合A：OTDF + SynthER 目标数据扩增 + 双网络小损失筛选源样本

登记见 `research/PLAN.md` 的 j017 条目。研究问题与之前相同（动力学偏移下的离线跨域强化学习，D4RL medium 源数据 + 约 5000 条目标数据），代码按新方法重新设计，与 `methods/adaptive_source/` 无依赖。

## 方法

| 组 | 内容 |
|---|---|
| otdf | 官方 OTDF 原样（`src/otdf_official/algo/OTDF.py`，提交 41e2e62，运行时核对哈希），ρ80 |
| otdf_fix | 官方 OTDF，actor 的 BC 损失逐行乘各自的 exp(β·A)。官方代码 (B,1)×(B,) 广播成 (B,B)，逐行加权失效；本组只作诊断 |
| otdf_s | + SynthER：目标批次一半来自合成目标数据（每个任务、种子单独训练扩散模型，生成 100 万条） |
| otdf_c | + Co-teaching：OT 筛选后的源样本上，两个 critic 各按 TD 误差挑最小的 n_keep 条交给对方训练；V 和 actor 用平均 TD 误差最小的 n_keep 条；目标样本全用。遗忘率 0.8，前 10 万步线性爬坡 |
| otdf_sc | otdf_s + otdf_c（登记的候选；预实验中它不满足而单模块组满足时，候选按 PLAN 补记二换成单模块组） |
| otdf_p16 | 官方 OTDF，proportion 0.16（源样本条数与 otdf_c 爬坡后相同，按 OT 排名选），对照 |

## 文件（`src/` 原样复制进每个任务的 `code/`）

| 文件 | 作用 |
|---|---|
| `run.sh` | relay 调用的唯一入口：设置 MuJoCo 环境变量，运行 `launcher.py`，输出去掉主目录、用户名和主机名 |
| `launcher.py` | 预检（数据与哈希、OT 代价、环境、torch/CUDA）→ SynthER 阶段 → 训练 run；单卡最多 6 个进程，内存 75% 门槛，被外部中断或显存不足自动重跑（最多 3 次），断点续跑；最后调用 `summarize.py` |
| `worker_synther.py` | 在真实目标数据上训练 SynthER、采样、保存 `code/data/synth_*.npz`，并写诊断（记忆化程度、仿真器回放的 s′ 误差等，只作描述） |
| `worker_train.py` | 一次训练：环境 → 官方配置 → 播种（与 j014 顺序相同）→ 学习器 → 数据 → CVAE 预训练 → 100 万步，每 1 万步评估 10 回合 |
| `ca_agent.py` | 引用官方 OTDF 类；子类 `OTDFFixedAWR`、`OTDFCoTeach` |
| `ca_synther.py` | SynthER 的纯 PyTorch 移植（去掉 gin、accelerate、einops、ema_pytorch、wandb，服务器环境没有这些包） |
| `ca_buffers.py` | 与官方采样语义相同的回放缓冲（数据放在 GPU 上）；混合目标缓冲 |
| `ca_data.py` | 源数据、目标数据、OT 代价的读取与核对（[s, a, s′] 的 SHA-256 必须等于 j013c 清单） |
| `ca_env.py` | 目标环境、评估、仿真器单步回放（诊断用） |
| `summarize.py` | summary.json、RUNS.csv、CURVES.json、REPORT_ZH.md、SMOKE.json |
| `tasks.json` | 6 个筛查任务的路径、哈希、归一化、官方 OTDF 配置（由 `build_jobs.py` 生成） |

## 生成任务与本地测试

```
python methods/combo_a/build_jobs.py --only smoke              # jobs/j017_comboa_smoke/（已生成）
python methods/combo_a/build_jobs.py --only pre                # staging/j017b_*：预实验，种子 3129，4 个单卡任务包
python methods/combo_a/build_jobs.py --only expand             # staging/j017c_*：扩大筛查，种子 3130（预实验规则判定扩大后才允许生成）
python methods/combo_a/tests/test_local.py                     # 不需要 torch 的检查：3.8 语法、读法与官方循环逐元素一致、调度器（假 worker）、合并脚本、任务包结构
python analysis_tools/j017_merge.py --repo . --stage pre       # 4 个 j017b 结束后：按登记规则决定是否扩大，写 analysis/j017_pre.json
python analysis_tools/j017_merge.py --repo . --stage screen    # j017b + j017c 结束后：种子 3129–3130 的筛查结论，写 analysis/j017_screen.json
```

每个阶段 4 个单卡任务包：3 个各含一个源数据有害任务和一个有益任务 × {otdf_s, otdf_c, otdf_sc}（2 个 SynthER + 6 个训练 run），1 个是 6 个任务 × otdf（兼作与 j014 ρ80 的复现核对）。判定只用两条标准：6 任务均分高于 otdf；至少 4 个任务不低于 otdf（BC 只作参考）。otdf_fix、otdf_p16 留到确认阶段。

服务器要求：conda 环境 `offdynamics38`（Python 3.8、torch 1.11、gym 0.18.3、h5py、mujoco_py），`~/.mujoco210/mujoco210`，源数据 `~/d4rl_source_20261121/`，ODRL 目标数据（`~/odrl_target_extra_20261121/raw/` 和 `~/odrl_target_20261115.zip`），j013c 的 OT 代价文件。
