# j014_s3131_hopfootm（描述性，不判定；判定由 analysis_tools/j014_matrix.py 在全部任务结束后按 PLAN 规则做）

种子 [3131]；主指标 Last5。

## hopper-kinematic-footjnt-medium

|组|Last5 均值|SD|各种子|回合长度|<200 步比例|
|---|---|---|---|---|---|
|ρ0（OTDF，proportion 0）|76.90|0.00|76.9|930.8|0.00|
|ρ80（OTDF 官方原样，proportion 0.8）|23.92|0.00|23.9|290.8|0.22|
|ρ20T（proportion 0.2 + 分层）|79.99|0.00|80.0|976.3|0.00|
|ρ100T（proportion 1.0 + 分层）|76.53|0.00|76.5|931.2|0.00|
|ρ80T（proportion 0.8 + 分层）|60.35|0.00|60.4|721.7|0.14|
|ρ80R（proportion 0.8 + 随机分层对照）|72.13|0.00|72.1|870.2|0.04|
|BC（只用目标数据，j011 worker）|78.11|0.00|78.1|946.4|0.00|

分层：{'hopper-kinematic-footjnt-medium': {'rho20T': 0, 'rho100T': 14, 'rho80T': 14, 'rho80R': 14}}
总耗时 11.51 小时。
