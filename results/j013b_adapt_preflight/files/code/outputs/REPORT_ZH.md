# j013_adapt_preflight：数据、OT 代价、单元测试、冒烟与吞吐预检

全部通过：否。冒烟与预检不读取、不报告回报。

## 未通过

- smoke: ['smoke_BC_hopfootm_s2999', 'smoke_BC_hoplegm_s2999', 'smoke_BC_hopmorph_s2999', 'smoke_BC_walkg05_s2999', 'smoke_BC_walkg20_s2999', 'smoke_BC_walklegh_s2999', 'smoke_BC_walkthih_s2999', 'smoke_IQLCAL_hopfootm_s2999', 'smoke_IQLCAL_hoplegm_s2999', 'smoke_rho0_hoplegm_s2999', 'smoke_rho0_hopmorph_s2999', 'smoke_rho0_walkg05_s2999', 'smoke_rho0_walkg20_s2999', 'smoke_rho0_walklegh_s2999', 'smoke_rho0_walkthih_s2999', 'smoke_rho100T_hopfootm_s2999', 'smoke_rho100T_hoplegm_s2999', 'smoke_rho100T_hopmorph_s2999', 'smoke_rho100T_walkg05_s2999', 'smoke_rho100T_walkg20_s2999', 'smoke_rho100T_walklegh_s2999', 'smoke_rho100T_walkthih_s2999', 'smoke_rho20T_hopfootm_s2999', 'smoke_rho20T_hoplegm_s2999', 'smoke_rho20T_hopmorph_s2999', 'smoke_rho20T_walkg05_s2999', 'smoke_rho20T_walkg20_s2999', 'smoke_rho20T_walklegh_s2999', 'smoke_rho20T_walkthih_s2999', 'smoke_rho80R_hoplegm_s2999', 'smoke_rho80R_hopmorph_s2999', 'smoke_rho80R_walkg05_s2999', 'smoke_rho80R_walkg20_s2999', 'smoke_rho80R_walklegh_s2999', 'smoke_rho80R_walkthih_s2999', 'smoke_rho80T_hoplegm_s2999', 'smoke_rho80T_hopmorph_s2999', 'smoke_rho80T_walkg05_s2999', 'smoke_rho80T_walkg20_s2999', 'smoke_rho80T_walklegh_s2999', 'smoke_rho80T_walkthih_s2999', 'smoke_rho80_hoplegm_s2999', 'smoke_rho80_hopmorph_s2999', 'smoke_rho80_walkg05_s2999', 'smoke_rho80_walkg20_s2999', 'smoke_rho80_walklegh_s2999', 'smoke_rho80_walkthih_s2999']

## 检查

- frozen_official：见 PREFLIGHT.json
- xml：见 PREFLIGHT.json
- data_files：passed
- arrays_match_ot_manifest：passed
- cost_length_equals_source_rows：passed
- unit_tests：passed
- smoke：FAILED
- throughput：passed
- state_restoration：passed

## OT 代价（服务器端计算）

- 状态：done；OT Python：~/conda-envs/otdf_ot/bin/python3.10；版本：{'jax': '0.4.20', 'jaxlib': '0.4.20', 'ott': '0.4.5', 'jaxopt': '?', 'h5py': '3.11.0', 'numpy': '1.26.4'}
- 并行进程：7；合计大小：29181836 字节

## 支撑统计（每个任务）

|任务|tau|tau_state|近邻层/全部源（rho=1）|rho=0.2 占源/占D_ret|rho=0.8 占源/占D_ret|OT 值|
|---|---|---|---|---|---|---|
|hopper-kinematic-footjnt-medium|0.421|0.316|0.0000|0.0000 / 0.0000|0.0000 / 0.0000|real|
|walker2d-gravity-2.0|0.918|0.683|0.0000|0.0000 / 0.0000|0.0000 / 0.0000|real|
|walker2d-morph-leg-hard|1.930|1.534|0.0000|0.0000 / 0.0000|0.0000 / 0.0000|real|
|hopper-kinematic-legjnt-medium|0.746|0.539|0.0003|0.0000 / 0.0001|0.0003 / 0.0004|real|
|walker2d-kinematic-thighjnt-hard|1.852|1.507|0.0002|0.0000 / 0.0001|0.0002 / 0.0003|real|
|walker2d-gravity-0.5|2.414|1.892|0.1072|0.0383 / 0.1916|0.1020 / 0.1276|real|
|hopper-morph|0.249|0.179|0.0000|0.0000 / 0.0001|0.0000 / 0.0000|real|

## 单元测试

- test_a_hoplegm：通过（OT 值：synthetic）
- test_a_walkthih：通过（OT 值：synthetic）
- test_b_hopfootm：通过（OT 值：synthetic）
- test_b_hoplegm：通过（OT 值：synthetic）
- test_b_hopmorph：通过（OT 值：synthetic）
- test_b_walkg05：通过（OT 值：synthetic）
- test_b_walkg20：通过（OT 值：synthetic）
- test_b_walklegh：通过（OT 值：synthetic）
- test_b_walkthih：通过（OT 值：synthetic）
- test_c_hopfootm：通过（OT 值：synthetic）
- test_c_hoplegm：通过（OT 值：synthetic）
- test_c_hopmorph：通过（OT 值：synthetic）
- test_c_walkg05：通过（OT 值：synthetic）
- test_c_walkg20：通过（OT 值：synthetic）
- test_c_walklegh：通过（OT 值：synthetic）
- test_c_walkthih：通过（OT 值：synthetic）
- test_d_hopfootm：通过（OT 值：real）
- test_d_hoplegm：通过（OT 值：real）
- test_d_hopmorph：通过（OT 值：real）
- test_d_walkg05：通过（OT 值：real）
- test_d_walkg20：通过（OT 值：real）
- test_d_walklegh：通过（OT 值：real）
- test_d_walkthih：通过（OT 值：real）
- test_layer_hoplegm：通过（OT 值：real）
- test_layer_walkthih：通过（OT 值：real）

## 冒烟

共 51 项，通过 4 项。

## 吞吐与 j014 拆分建议

- walker2d-kinematic-thighjnt-hard：6 进程同卡，100 万步 OTDF 估计 17.0 小时（上界，评估按满长回合）/ 15.9 小时（按实测回合长度）；一个 j014 任务估计 18.0 / 16.9 小时
- hopper-kinematic-legjnt-medium：6 进程同卡，100 万步 OTDF 估计 21.8 小时（上界，评估按满长回合）/ 20.9 小时（按实测回合长度）；一个 j014 任务估计 22.8 / 21.9 小时
- 建议：split every (task, seed) into two jobs that both contain rho80: A = {rho80, rho0, rho20T, BC}, B = {rho80, rho100T, rho80T, rho80R} (build_jobs.py --j014-layout split)

## 归一化对照（固定的原始回报网格，非实验回报）

- hopper-kinematic-footjnt-medium：ODRL [-26.336, 3234.3]（ODRL envs/infos.py: hopper-kinematic-footjnt-medium） vs OTDF info.py hopper [-26.336, 2842.73]；主口径：ODRL envs/infos.py (as j012a)
  原始 -100 → -2.26 / -2.57；原始 0 → 0.81 / 0.92；原始 500 → 16.14 / 18.35；原始 1000 → 31.48 / 35.77；原始 1500 → 46.81 / 53.20；原始 2000 → 62.15 / 70.63；原始 2500 → 77.48 / 88.05；原始 3000 → 92.81 / 105.48；原始 3500 → 108.15 / 122.91；原始 4000 → 123.48 / 140.34；原始 5000 → 154.15 / 175.19
- walker2d-gravity-2.0：ODRL [10.0795, 5056.44]（ODRL envs/infos.py: walker2d-gravity-2.0） vs OTDF info.py walker2d-gravity [10.0795, 5194.71]；主口径：ODRL envs/infos.py (as j012b)
  原始 -100 → -2.18 / -2.12；原始 0 → -0.20 / -0.19；原始 500 → 9.71 / 9.45；原始 1000 → 19.62 / 19.09；原始 1500 → 29.52 / 28.74；原始 2000 → 39.43 / 38.38；原始 2500 → 49.34 / 48.03；原始 3000 → 59.25 / 57.67；原始 3500 → 69.16 / 67.31；原始 4000 → 79.07 / 76.96；原始 5000 → 98.88 / 96.24
- walker2d-morph-leg-hard：ODRL [10.0795, 4592.3]（ODRL envs/infos.py: walker2d-morph-leg-hard） vs OTDF info.py walker2d-morph [10.0795, 4398.43]；主口径：ODRL envs/infos.py (as j012c)
  原始 -100 → -2.40 / -2.51；原始 0 → -0.22 / -0.23；原始 500 → 10.69 / 11.16；原始 1000 → 21.60 / 22.56；原始 1500 → 32.52 / 33.95；原始 2000 → 43.43 / 45.35；原始 2500 → 54.34 / 56.74；原始 3000 → 65.25 / 68.13；原始 3500 → 76.16 / 79.53；原始 4000 → 87.07 / 90.92；原始 5000 → 108.90 / 113.71
- hopper-kinematic-legjnt-medium：ODRL [-26.336, 3234.3]（ODRL envs/infos.py: hopper-kinematic-legjnt-medium） vs OTDF info.py hopper [-26.336, 2842.73]；主口径：ODRL envs/infos.py (as j011)
  原始 -100 → -2.26 / -2.57；原始 0 → 0.81 / 0.92；原始 500 → 16.14 / 18.35；原始 1000 → 31.48 / 35.77；原始 1500 → 46.81 / 53.20；原始 2000 → 62.15 / 70.63；原始 2500 → 77.48 / 88.05；原始 3000 → 92.81 / 105.48；原始 3500 → 108.15 / 122.91；原始 4000 → 123.48 / 140.34；原始 5000 → 154.15 / 175.19
- walker2d-kinematic-thighjnt-hard：ODRL [10.0795, 4592.3]（ODRL envs/infos.py: walker2d-kinematic-thighjnt-hard） vs OTDF info.py walker2d [10.0795, 3257.51]；主口径：ODRL envs/infos.py (as j011)
  原始 -100 → -2.40 / -3.39；原始 0 → -0.22 / -0.31；原始 500 → 10.69 / 15.09；原始 1000 → 21.60 / 30.48；原始 1500 → 32.52 / 45.88；原始 2000 → 43.43 / 61.28；原始 2500 → 54.34 / 76.67；原始 3000 → 65.25 / 92.07；原始 3500 → 76.16 / 107.47；原始 4000 → 87.07 / 122.86；原始 5000 → 108.90 / 153.66
- walker2d-gravity-0.5：ODRL [10.0795, 5194.71]（ODRL envs/infos.py: walker2d-gravity-0.5） vs OTDF info.py walker2d-gravity [10.0795, 5194.71]；主口径：ODRL envs/infos.py (as j012d)
  原始 -100 → -2.12 / -2.12；原始 0 → -0.19 / -0.19；原始 500 → 9.45 / 9.45；原始 1000 → 19.09 / 19.09；原始 1500 → 28.74 / 28.74；原始 2000 → 38.38 / 38.38；原始 2500 → 48.03 / 48.03；原始 3000 → 57.67 / 57.67；原始 3500 → 67.31 / 67.31；原始 4000 → 76.96 / 76.96；原始 5000 → 96.24 / 96.24
- hopper-morph：ODRL [-26.336, 3234.3]（ODRL hopper family reference (no hopper-morph entry in ODRL)） vs OTDF info.py hopper-morph [-26.336, 3152.75]；主口径：OTDF info.py ('hopper-morph')
  原始 -100 → -2.26 / -2.32；原始 0 → 0.81 / 0.83；原始 500 → 16.14 / 16.56；原始 1000 → 31.48 / 32.28；原始 1500 → 46.81 / 48.01；原始 2000 → 62.15 / 63.74；原始 2500 → 77.48 / 79.47；原始 3000 → 92.81 / 95.20；原始 3500 → 108.15 / 110.92；原始 4000 → 123.48 / 126.65；原始 5000 → 154.15 / 158.11

## 仿真器状态恢复检查（j016 前提）

- hopper-kinematic-footjnt-medium：最大误差 0.00e+00，通过
- walker2d-gravity-2.0：最大误差 0.00e+00，通过
- walker2d-morph-leg-hard：最大误差 0.00e+00，通过
- hopper-kinematic-legjnt-medium：最大误差 0.00e+00，通过
- walker2d-kinematic-thighjnt-hard：最大误差 0.00e+00，通过
- walker2d-gravity-0.5：最大误差 0.00e+00，通过
- hopper-morph：最大误差 0.00e+00，通过

总耗时 1.91 小时。
