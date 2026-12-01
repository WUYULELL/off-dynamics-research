# j014_s3129_hopfootm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3129]；主指标 Last5。

## hopper-kinematic-footjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|77.58|0.00|77.6|944.8|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|39.18|0.00|39.2|490.0|0.02|
|ρ20T（proportion 0.2 + 分层）|76.36|0.00|76.4|923.7|0.00|
|ρ100T（proportion 1.0 + 分层）|65.41|0.00|65.4|787.3|0.08|
|ρ80T（proportion 0.8 + 分层）|75.86|0.00|75.9|914.3|0.00|
|ρ80R（proportion 0.8 + 随机分层对照）|73.58|0.00|73.6|882.9|0.00|
|BC（只用目标数据，j011 worker）|76.25|0.00|76.3|922.4|0.00|

分层：{'hopper-kinematic-footjnt-medium': {'rho20T': 0, 'rho100T': 14, 'rho80T': 14, 'rho80R': 14}}
总耗时 11.75 小时。
