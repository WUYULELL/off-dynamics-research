# j014_s3130_walkthih（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3130]；主指标 Last5。

## walker2d-kinematic-thighjnt-hard

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|68.95|0.00|69.0|861.1|0.12|
|ρ80（OTDF 官方原样，proportion 0.8）|59.13|0.00|59.1|717.0|0.02|
|ρ20T（proportion 0.2 + 分层）|55.05|0.00|55.1|711.2|0.14|
|ρ100T（proportion 1.0 + 分层）|30.72|0.00|30.7|433.0|0.30|
|ρ80T（proportion 0.8 + 分层）|61.30|0.00|61.3|772.1|0.22|
|ρ80R（proportion 0.8 + 随机分层对照）|49.37|0.00|49.4|638.8|0.12|
|BC（只用目标数据，j011 worker）|39.76|0.00|39.8|527.3|0.40|

分层：{'walker2d-kinematic-thighjnt-hard': {'rho20T': 23, 'rho100T': 232, 'rho80T': 231, 'rho80R': 231}}
总耗时 11.31 小时。
