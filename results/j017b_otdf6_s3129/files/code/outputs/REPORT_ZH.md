# j017b_otdf6_s3129（pilot）

- 指标：Last5，最后 5 个评估点的均值，每点 10 回合，目标环境归一化分数。种子：[3129]。
- 预检：通过；全部完成：是。

## 各组 Last5

| 任务 | 组 | 各种子 | 均值 |
|---|---|---|---|
| hopper-kinematic-footjnt-medium | otdf | 3129: 39.18 | 39.18 |
| walker2d-gravity-2.0 | otdf | 3129: 35.32 | 35.32 |
| walker2d-morph-leg-hard | otdf | 3129: 14.15 | 14.15 |
| hopper-kinematic-legjnt-medium | otdf | 3129: 41.99 | 41.99 |
| walker2d-kinematic-thighjnt-hard | otdf | 3129: 70.66 | 70.66 |
| walker2d-gravity-0.5 | otdf | 3129: 38.51 | 38.51 |

## j014 同种子参照（BC、ρ0、ρ80 = 官方 OTDF）

| 任务 | 种子 | BC | ρ0 | ρ80 |
|---|---|---|---|---|
| hopper-kinematic-footjnt-medium | 3129 | 76.25 | 77.58 | 39.18 |
| walker2d-gravity-2.0 | 3129 | 41.51 | 38.30 | 35.32 |
| walker2d-morph-leg-hard | 3129 | 61.54 | 57.04 | 14.15 |
| hopper-kinematic-legjnt-medium | 3129 | 40.54 | 38.91 | 41.99 |
| walker2d-kinematic-thighjnt-hard | 3129 | 46.95 | 42.37 | 70.66 |
| walker2d-gravity-0.5 | 3129 | 24.80 | 34.74 | 38.51 |

## 复现核对（本代码的官方 OTDF 与 j014 同种子）

| run | 本次 | j014 | 差 |
|---|---|---|---|
| otdf__hopfootm__s3129 | 39.1808 | 39.1808 | 0.0000 |
| otdf__walkg20__s3129 | 35.3238 | 35.3238 | 0.0000 |
| otdf__walklegh__s3129 | 14.1547 | 14.1547 | 0.0000 |
| otdf__hoplegm__s3129 | 41.9884 | 41.9884 | 0.0000 |
| otdf__walkthih__s3129 | 70.6620 | 70.6620 | 0.0000 |
| otdf__walkg05__s3129 | 38.5099 | 38.5099 | 0.0000 |
