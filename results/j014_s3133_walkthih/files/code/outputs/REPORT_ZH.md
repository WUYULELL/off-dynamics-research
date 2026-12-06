# j014_s3133_walkthih（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3133]；主指标 Last5。

## walker2d-kinematic-thighjnt-hard

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|34.78|0.00|34.8|464.9|0.58|
|ρ80（OTDF 官方原样，proportion 0.8）|73.13|0.00|73.1|901.8|0.00|
|ρ20T（proportion 0.2 + 分层）|46.98|0.00|47.0|605.3|0.36|
|ρ100T（proportion 1.0 + 分层）|27.82|0.00|27.8|395.5|0.20|
|ρ80T（proportion 0.8 + 分层）|30.64|0.00|30.6|419.1|0.46|
|ρ80R（proportion 0.8 + 随机分层对照）|18.56|0.00|18.6|301.1|0.16|
|BC（只用目标数据，j011 worker）|54.67|0.00|54.7|694.1|0.34|

分层：{'walker2d-kinematic-thighjnt-hard': {'rho20T': 23, 'rho100T': 232, 'rho80T': 231, 'rho80R': 231}}
总耗时 15.00 小时。
