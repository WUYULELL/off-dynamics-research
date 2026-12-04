# j014_s3132_walkthih（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3132]；主指标 Last5。

## walker2d-kinematic-thighjnt-hard

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|60.87|0.00|60.9|782.5|0.24|
|ρ80（OTDF 官方原样，proportion 0.8）|59.89|0.00|59.9|762.8|0.02|
|ρ20T（proportion 0.2 + 分层）|78.31|0.00|78.3|970.0|0.00|
|ρ100T（proportion 1.0 + 分层）|64.10|0.00|64.1|791.6|0.08|
|ρ80T（proportion 0.8 + 分层）|23.43|0.00|23.4|351.4|0.12|
|ρ80R（proportion 0.8 + 随机分层对照）|48.47|0.00|48.5|614.8|0.24|
|BC（只用目标数据，j011 worker）|49.13|0.00|49.1|662.8|0.32|

分层：{'walker2d-kinematic-thighjnt-hard': {'rho20T': 23, 'rho100T': 232, 'rho80T': 231, 'rho80R': 231}}
总耗时 17.02 小时。
