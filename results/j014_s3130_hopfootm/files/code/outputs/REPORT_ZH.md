# j014_s3130_hopfootm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3130]；主指标 Last5。

## hopper-kinematic-footjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|72.97|0.00|73.0|878.5|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|68.47|0.00|68.5|836.1|0.00|
|ρ20T（proportion 0.2 + 分层）|75.57|0.00|75.6|910.5|0.00|
|ρ100T（proportion 1.0 + 分层）|73.23|0.00|73.2|877.2|0.00|
|ρ80T（proportion 0.8 + 分层）|76.27|0.00|76.3|923.8|0.00|
|ρ80R（proportion 0.8 + 随机分层对照）|73.89|0.00|73.9|884.4|0.00|
|BC（只用目标数据，j011 worker）|75.59|0.00|75.6|912.4|0.00|

分层：{'hopper-kinematic-footjnt-medium': {'rho20T': 0, 'rho100T': 14, 'rho80T': 14, 'rho80R': 14}}
总耗时 11.34 小时。
