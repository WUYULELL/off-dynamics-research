# j017b_hopfootm_walkthih_s3129（pilot）

- 指标：Last5，最后 5 个评估点的均值，每点 10 回合，目标环境归一化分数。种子：[3129]。
- 预检：通过；全部完成：是。

## 各组 Last5

| 任务 | 组 | 各种子 | 均值 |
|---|---|---|---|
| hopper-kinematic-footjnt-medium | otdf_s | 3129: 39.54 | 39.54 |
| hopper-kinematic-footjnt-medium | otdf_c | 3129: 76.08 | 76.08 |
| hopper-kinematic-footjnt-medium | otdf_sc | 3129: 73.28 | 73.28 |
| walker2d-kinematic-thighjnt-hard | otdf_s | 3129: 51.32 | 51.32 |
| walker2d-kinematic-thighjnt-hard | otdf_c | 3129: 60.98 | 60.98 |
| walker2d-kinematic-thighjnt-hard | otdf_sc | 3129: 53.54 | 53.54 |

## j014 同种子参照（BC、ρ0、ρ80 = 官方 OTDF）

| 任务 | 种子 | BC | ρ0 | ρ80 |
|---|---|---|---|---|
| hopper-kinematic-footjnt-medium | 3129 | 76.25 | 77.58 | 39.18 |
| walker2d-kinematic-thighjnt-hard | 3129 | 46.95 | 42.37 | 70.66 |

## 小损失筛选（最后一个评估点所在步）

| run | 遗忘率 | 源行数 | 保留行数 | 两个 critic 选择重合 | 与 OT 前 n_keep 重合 | 源 TD | 目标 TD | 保留 TD |
|---|---|---|---|---|---|---|---|---|
| otdf_c__hopfootm__s3129 | 0.80 | 102 | 20 | 0.70 | 0.10 | 52.91 | 1.842 | 0.07959 |
| otdf_sc__hopfootm__s3129 | 0.80 | 102 | 20 | 0.60 | 0.15 | 14.11 | 0.3878 | 0.06811 |
| otdf_c__walkthih__s3129 | 0.80 | 102 | 20 | 0.50 | 0.20 | 96.8 | 1.644 | 0.3424 |
| otdf_sc__walkthih__s3129 | 0.80 | 102 | 20 | 0.55 | 0.15 | 53.22 | 5.697 | 0.4304 |

## SynthER 诊断（只作描述）

| run | 最终损失 | 记忆化比值 | 近似复制比例 | s' 误差（合成） | s' 误差（真实记录） | 奖励误差（合成） | 终止一致率 | 动作裁剪比例 |
|---|---|---|---|---|---|---|---|---|
| synther__hopfootm__s3129 | 0.1467 | 0.674 | 0.000 | 0.005 | 0.000 | 0.001 | 1.000 | 0.000 |
| synther__walkthih__s3129 | 0.1388 | 0.466 | 0.002 | 0.016 | 0.000 | 0.005 | 1.000 | 0.000 |
