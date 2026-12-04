# j014_s3132_hoplegm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3132]；主指标 Last5。

## hopper-kinematic-legjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|38.21|0.00|38.2|359.4|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|39.48|0.00|39.5|373.6|0.00|
|ρ20T（proportion 0.2 + 分层）|37.83|0.00|37.8|352.3|0.00|
|ρ100T（proportion 1.0 + 分层）|43.88|0.00|43.9|413.6|0.00|
|ρ80T（proportion 0.8 + 分层）|42.12|0.00|42.1|395.2|0.00|
|ρ80R（proportion 0.8 + 随机分层对照）|45.44|0.00|45.4|428.6|0.00|
|BC（只用目标数据，j011 worker）|40.11|0.00|40.1|379.5|0.00|

分层：{'hopper-kinematic-legjnt-medium': {'rho20T': 14, 'rho100T': 284, 'rho80T': 284, 'rho80R': 284}}
总耗时 13.13 小时。
