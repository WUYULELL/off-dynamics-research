# j017c_otdfc_s3130（pilot）

- 指标：Last5，最后 5 个评估点的均值，每点 10 回合，目标环境归一化分数。种子：[3130]。
- 预检：通过；全部完成：是。

## 各组 Last5

| 任务 | 组 | 各种子 | 均值 |
|---|---|---|---|
| hopper-kinematic-footjnt-medium | otdf_c | 3130: 74.03 | 74.03 |
| walker2d-gravity-2.0 | otdf_c | 3130: 35.62 | 35.62 |
| walker2d-morph-leg-hard | otdf_c | 3130: 57.83 | 57.83 |
| hopper-kinematic-legjnt-medium | otdf_c | 3130: 41.30 | 41.30 |
| walker2d-kinematic-thighjnt-hard | otdf_c | 3130: 37.71 | 37.71 |
| walker2d-gravity-0.5 | otdf_c | 3130: 38.26 | 38.26 |

## j014 同种子参照（BC、ρ0、ρ80 = 官方 OTDF）

| 任务 | 种子 | BC | ρ0 | ρ80 |
|---|---|---|---|---|
| hopper-kinematic-footjnt-medium | 3130 | 75.59 | 72.97 | 68.47 |
| walker2d-gravity-2.0 | 3130 | 47.76 | 37.38 | 37.07 |
| walker2d-morph-leg-hard | 3130 | 60.36 | 57.74 | 12.46 |
| hopper-kinematic-legjnt-medium | 3130 | 41.72 | 50.56 | 42.48 |
| walker2d-kinematic-thighjnt-hard | 3130 | 39.76 | 68.95 | 59.13 |
| walker2d-gravity-0.5 | 3130 | 30.64 | 37.60 | 31.45 |

## 小损失筛选（最后一个评估点所在步）

| run | 遗忘率 | 源行数 | 保留行数 | 两个 critic 选择重合 | 与 OT 前 n_keep 重合 | 源 TD | 目标 TD | 保留 TD |
|---|---|---|---|---|---|---|---|---|
| otdf_c__hopfootm__s3130 | 0.80 | 102 | 20 | 0.65 | 0.20 | 885.5 | 1.011 | 0.4412 |
| otdf_c__walkg20__s3130 | 0.80 | 102 | 20 | 0.70 | 0.15 | 73.59 | 3.245 | 0.343 |
| otdf_c__walklegh__s3130 | 0.80 | 102 | 20 | 0.30 | 0.10 | 49.43 | 2.431 | 0.4843 |
| otdf_c__hoplegm__s3130 | 0.80 | 102 | 20 | 0.70 | 0.25 | 91.28 | 0.8802 | 0.2392 |
| otdf_c__walkthih__s3130 | 0.80 | 102 | 20 | 0.45 | 0.20 | 98.03 | 3.247 | 0.5638 |
| otdf_c__walkg05__s3130 | 0.80 | 102 | 20 | 0.55 | 0.15 | 40.27 | 1.264 | 0.4113 |
