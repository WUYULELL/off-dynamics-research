# j014_s3133_hopfootm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3133]；主指标 Last5。

## hopper-kinematic-footjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|76.03|0.00|76.0|913.3|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|47.50|0.00|47.5|569.0|0.00|
|ρ20T（proportion 0.2 + 分层）|72.44|0.00|72.4|859.9|0.00|
|ρ100T（proportion 1.0 + 分层）|72.36|0.00|72.4|857.8|0.00|
|ρ80T（proportion 0.8 + 分层）|79.65|0.00|79.6|959.3|0.00|
|ρ80R（proportion 0.8 + 随机分层对照）|76.00|0.00|76.0|914.8|0.00|
|BC（只用目标数据，j011 worker）|75.56|0.00|75.6|904.7|0.00|

分层：{'hopper-kinematic-footjnt-medium': {'rho20T': 0, 'rho100T': 14, 'rho80T': 14, 'rho80R': 14}}
总耗时 16.85 小时。
