# j014_s3130_hoplegm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3130]；主指标 Last5。

## hopper-kinematic-legjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|50.56|0.00|50.6|474.5|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|42.48|0.00|42.5|405.6|0.00|
|ρ20T（proportion 0.2 + 分层）|42.68|0.00|42.7|400.8|0.00|
|ρ100T（proportion 1.0 + 分层）|39.37|0.00|39.4|369.4|0.00|
|ρ80T（proportion 0.8 + 分层）|37.93|0.00|37.9|355.2|0.00|
|ρ80R（proportion 0.8 + 随机分层对照）|44.09|0.00|44.1|415.0|0.00|
|BC（只用目标数据，j011 worker）|41.72|0.00|41.7|390.8|0.00|

分层：{'hopper-kinematic-legjnt-medium': {'rho20T': 14, 'rho100T': 284, 'rho80T': 284, 'rho80R': 284}}
总耗时 10.78 小时。
