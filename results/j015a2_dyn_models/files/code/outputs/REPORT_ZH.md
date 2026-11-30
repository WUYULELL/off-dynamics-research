# j015a_dyn_models：概率动力学集成与可信步长 H*

K = 5，网络 [200, 200, 200, 200] SiLU，高斯负对数似然；源数据 200000 步 / 目标微调至多 30000 步；按轨迹 min(轨迹数, 5) 折交叉校准，0.9 分位数。

|任务|种子|轨迹数|h_max|H*(0.05)|H*(0.1)|H*(0.2)|H*(0.5)|
|---|---|---|---|---|---|---|---|
|hopper-kinematic-footjnt-medium|3129|6|1000|6|16|30|54|
|hopper-kinematic-footjnt-medium|3130|6|1000|7|19|30|59|
|hopper-kinematic-footjnt-medium|3131|6|1000|14|30|54|97|
|hopper-kinematic-footjnt-medium|3132|6|1000|6|14|26|44|
|hopper-kinematic-footjnt-medium|3133|6|1000|11|26|48|87|
|hopper-kinematic-legjnt-medium|3129|13|803|7|19|41|92|
|hopper-kinematic-legjnt-medium|3130|13|803|9|26|49|94|
|hopper-kinematic-legjnt-medium|3131|13|803|7|20|40|89|
|hopper-kinematic-legjnt-medium|3132|13|803|8|23|44|89|
|hopper-kinematic-legjnt-medium|3133|13|803|8|24|46|90|
|hopper-morph|3129|8|668|4|10|22|39|
|hopper-morph|3130|8|668|4|10|21|39|
|hopper-morph|3131|8|668|4|9|19|37|
|hopper-morph|3132|8|668|4|8|18|36|
|hopper-morph|3133|8|668|4|10|23|39|
|walker2d-gravity-0.5|3129|7|899|0|0|0|4|
|walker2d-gravity-0.5|3130|7|899|0|0|0|4|
|walker2d-gravity-0.5|3131|7|899|0|0|0|4|
|walker2d-gravity-0.5|3132|7|899|0|0|0|4|
|walker2d-gravity-0.5|3133|7|899|0|0|0|4|
|walker2d-gravity-2.0|3129|10|570|0|1|6|21|
|walker2d-gravity-2.0|3130|10|570|0|1|6|20|
|walker2d-gravity-2.0|3131|10|570|0|1|6|21|
|walker2d-gravity-2.0|3132|10|570|0|1|7|22|
|walker2d-gravity-2.0|3133|10|570|0|1|6|21|
|walker2d-kinematic-thighjnt-hard|3129|5|1000|0|0|1|5|
|walker2d-kinematic-thighjnt-hard|3130|5|1000|0|0|1|5|
|walker2d-kinematic-thighjnt-hard|3131|5|1000|0|0|1|5|
|walker2d-kinematic-thighjnt-hard|3132|5|1000|0|0|1|5|
|walker2d-kinematic-thighjnt-hard|3133|5|1000|0|0|1|5|
|walker2d-morph-leg-hard|3129|5|1000|0|0|2|10|
|walker2d-morph-leg-hard|3130|5|1000|0|0|2|11|
|walker2d-morph-leg-hard|3131|5|1000|0|0|2|10|
|walker2d-morph-leg-hard|3132|5|1000|0|0|2|10|
|walker2d-morph-leg-hard|3133|5|1000|0|0|2|10|

总耗时 12.53 小时。
