# j018_smoke（smoke）

- 指标：Last5，最后 5 个评估点的均值，每点 10 回合，目标环境归一化分数。种子：[3129]。
- 预检：通过；全部完成：是。

## 各组 Last5

| 任务 | 组 | 各种子 | 均值 |
|---|---|---|---|
| hopper-kinematic-legjnt-medium | otdf_v2 | 3129: 25.33 | 25.33 |
| hopper-kinematic-legjnt-medium | otdf_c_v2 | 3129: 27.18 | 27.18 |
| hopper-kinematic-legjnt-medium | rho0_v2 | 3129: 6.18 | 6.18 |
| hopper-kinematic-legjnt-medium | otdf_p16_v2 | 3129: 24.64 | 24.64 |

## 小损失筛选（最后一个评估点所在步）

| run | 遗忘率 | 源行数 | 保留行数 | 两个 critic 选择重合 | 与 OT 前 n_keep 重合 | 源 TD | 目标 TD | 保留 TD |
|---|---|---|---|---|---|---|---|---|
| otdf_c_v2__hoplegm__s3129 | 0.80 | 102 | 20 | 0.45 | 0.30 | 3.173 | 0.401 | 0.09837 |
