# j017_comboa_smoke（smoke）

- 指标：Last5，最后 5 个评估点的均值，每点 10 回合，目标环境归一化分数。种子：[3129]。
- 预检：通过；全部完成：是。

## 各组 Last5

| 任务 | 组 | 各种子 | 均值 |
|---|---|---|---|
| hopper-kinematic-legjnt-medium | otdf | 3129: 28.30 | 28.30 |
| hopper-kinematic-legjnt-medium | otdf_fix | 3129: 25.33 | 25.33 |
| hopper-kinematic-legjnt-medium | otdf_s | 3129: 27.99 | 27.99 |
| hopper-kinematic-legjnt-medium | otdf_c | 3129: 27.57 | 27.57 |
| hopper-kinematic-legjnt-medium | otdf_sc | 3129: 20.75 | 20.75 |
| hopper-kinematic-legjnt-medium | otdf_p16 | 3129: 28.28 | 28.28 |

## 复现核对（本代码的官方 OTDF 与 j014 同种子）

| run | 本次 | j014 | 差 |
|---|---|---|---|
| otdf__hoplegm__s3129 | 28.3048 | — | — |
| fid_rho80__walklegh__s3129 | 35.1972 | 35.1972 | -0.0000 |
| fid_rho0__walklegh__s3129 | 38.9774 | 38.9774 | 0.0000 |

## 小损失筛选（最后一个评估点所在步）

| run | 遗忘率 | 源行数 | 保留行数 | 两个 critic 选择重合 | 与 OT 前 n_keep 重合 | 源 TD | 目标 TD | 保留 TD |
|---|---|---|---|---|---|---|---|---|
| otdf_c__hoplegm__s3129 | 0.80 | 102 | 20 | 0.45 | 0.30 | 3.173 | 0.401 | 0.09837 |
| otdf_sc__hoplegm__s3129 | 0.80 | 102 | 20 | 0.60 | 0.10 | 2.051 | 0.3081 | 0.05668 |

## SynthER 诊断（只作描述）

| run | 最终损失 | 记忆化比值 | 近似复制比例 | s' 误差（合成） | s' 误差（真实记录） | 奖励误差（合成） | 终止一致率 | 动作裁剪比例 |
|---|---|---|---|---|---|---|---|---|
| synther__hoplegm__s3129 | 0.2778 | 3.382 | 0.000 | 0.051 | 0.000 | 0.021 | 1.000 | 0.046 |
