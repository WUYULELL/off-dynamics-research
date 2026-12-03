# j014_s3131_walkthih（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3131]；主指标 Last5。

## walker2d-kinematic-thighjnt-hard

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|36.97|0.00|37.0|490.6|0.52|
|ρ80（OTDF 官方原样，proportion 0.8）|61.60|0.00|61.6|758.4|0.04|
|ρ20T（proportion 0.2 + 分层）|63.02|0.00|63.0|798.4|0.18|
|ρ100T（proportion 1.0 + 分层）|22.77|0.00|22.8|342.7|0.02|
|ρ80T（proportion 0.8 + 分层）|22.43|0.00|22.4|339.3|0.34|
|ρ80R（proportion 0.8 + 随机分层对照）|40.27|0.00|40.3|539.7|0.04|
|BC（只用目标数据，j011 worker）|58.47|0.00|58.5|757.3|0.28|

分层：{'walker2d-kinematic-thighjnt-hard': {'rho20T': 23, 'rho100T': 232, 'rho80T': 231, 'rho80R': 231}}
总耗时 10.54 小时。
