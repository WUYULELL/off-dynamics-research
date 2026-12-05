# j014_s3132_hopfootm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3132]；主指标 Last5。

## hopper-kinematic-footjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|73.79|0.00|73.8|883.5|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|53.19|0.00|53.2|648.4|0.00|
|ρ20T（proportion 0.2 + 分层）|77.40|0.00|77.4|940.6|0.00|
|ρ100T（proportion 1.0 + 分层）|69.49|0.00|69.5|828.8|0.00|
|ρ80T（proportion 0.8 + 分层）|68.01|0.00|68.0|815.0|0.00|
|ρ80R（proportion 0.8 + 随机分层对照）|77.57|0.00|77.6|937.0|0.00|
|BC（只用目标数据，j011 worker）|76.60|0.00|76.6|922.6|0.00|

分层：{'hopper-kinematic-footjnt-medium': {'rho20T': 0, 'rho100T': 14, 'rho80T': 14, 'rho80R': 14}}
总耗时 11.81 小时。
