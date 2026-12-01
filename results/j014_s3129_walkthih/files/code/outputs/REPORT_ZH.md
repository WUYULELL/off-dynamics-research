# j014_s3129_walkthih（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3129]；主指标 Last5。

## walker2d-kinematic-thighjnt-hard

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|42.37|0.00|42.4|547.9|0.46|
|ρ80（OTDF 官方原样，proportion 0.8）|70.66|0.00|70.7|851.3|0.00|
|ρ20T（proportion 0.2 + 分层）|48.24|0.00|48.2|621.8|0.28|
|ρ100T（proportion 1.0 + 分层）|33.25|0.00|33.2|461.8|0.08|
|ρ80T（proportion 0.8 + 分层）|35.15|0.00|35.1|493.9|0.06|
|ρ80R（proportion 0.8 + 随机分层对照）|61.71|0.00|61.7|758.5|0.00|
|BC（只用目标数据，j011 worker）|46.95|0.00|46.9|614.9|0.42|

分层：{'walker2d-kinematic-thighjnt-hard': {'rho20T': 23, 'rho100T': 232, 'rho80T': 231, 'rho80R': 231}}
总耗时 11.30 小时。
