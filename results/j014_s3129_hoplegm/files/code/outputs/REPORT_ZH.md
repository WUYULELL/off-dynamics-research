# j014_s3129_hoplegm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3129]；主指标 Last5。

## hopper-kinematic-legjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|38.91|0.00|38.9|364.7|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|41.99|0.00|42.0|402.8|0.00|
|ρ20T（proportion 0.2 + 分层）|38.24|0.00|38.2|357.1|0.00|
|ρ100T（proportion 1.0 + 分层）|39.62|0.00|39.6|376.7|0.00|
|ρ80T（proportion 0.8 + 分层）|41.30|0.00|41.3|392.4|0.00|
|ρ80R（proportion 0.8 + 随机分层对照）|37.37|0.00|37.4|350.8|0.00|
|BC（只用目标数据，j011 worker）|40.54|0.00|40.5|380.1|0.00|

分层：{'hopper-kinematic-legjnt-medium': {'rho20T': 14, 'rho100T': 284, 'rho80T': 284, 'rho80R': 284}}
总耗时 11.53 小时。
