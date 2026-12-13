# 一键运行套件（relay 不能用时的主要方式）

2026-12-11 起，实验室电脑连不上 GitHub，服务器那边也用不了 Claude 和 Codex。用户希望流程尽量简单：Claude 给一个压缩包和几行指令，用户上传到服务器、在自己的家目录解压，运行一次 `start.sh`，之后只用 `status.sh` 看是否全部完成；完成后再按 Claude 的指令把结果包带回来。

## 套件里有什么

| 文件 | 作用 |
|---|---|
| `start.sh` | 检查环境（tmux、nvidia-smi、conda 环境），把调度器放进 tmux 会话 `<套件名>-scheduler` 后台运行；停了以后再运行会接着跑 |
| `scheduler.sh` | 按 `plan.txt` 调度，规则见下 |
| `status.sh` | 只读：总体状态、等待原因、显卡占用、每个任务的状态和进度 |
| `stop.sh` | 只结束本套件自己的 tmux 会话（会话名以套件名开头），要输入 yes |
| `export.sh` | 打包结果；全部结束时调度器会自动运行一次 |
| `rerun.sh` | `rerun.sh <任务> [小时]`：重跑一个已结束（出错或超时）的任务，保留已完成的 run，可改时间上限；不算意外中断 |
| `config.txt` | 卡数上限、空闲标准、内存 / CPU / 磁盘门槛、nice 等级 |
| `plan.txt` | 每行：阶段、任务名、上限小时、conda 环境、沿用目录（reuse 才有） |
| `jobs/<任务>/` | 任务代码（与仓库 jobs/<任务>/ 相同）和 job.json |

## 调度规则

1. **reuse 任务**：旧结果退出码为 0，且 summary.json 显示全部完成、没有失败，就直接沿用；否则当作正式任务重跑。
2. **gate 任务（冒烟）**：先跑。退出码为 0 且 SMOKE.json 里 `"passed": true` 才开始正式任务；否则写 `state/stopped`，全部停下，`start.sh` 也拒绝重新开始。
3. **正式任务**：每个占一张空闲的卡，同时最多 `MAX_GPUS` 张，永远不会把两个任务放在同一张卡上。
   - 空闲标准默认是利用率 < 60% 且显存 < 75%（用户 12-11 选定），`EXCLUDE_GPUS` 里的卡不用。
   - 服务器可用内存、1 分钟平均负载、磁盘剩余空间不够时也等待。
   - 进程以 `nice 10` 运行，每个任务有 `timeout`（job.json 的 max_hours）。
4. **中断处理**：任务意外中断（tmux 会话没了、没有退出码）会重跑；同一个任务第 `MAX_ATTEMPTS` 次意外中断时记为失败。手动停止不计入。
5. **结束**：全部正式任务结束后，自动运行 `export.sh`，结果包放在 `exports/`，并写 `state/all_done`。

套件只在自己的目录里写文件：`state/`、`logs/`、`exports/` 和 `jobs/<任务>/code/` 下的输出。它读取服务器上已有的数据和旧任务目录，但不改它们，也不碰别人的进程和服务器配置。

结果包的内部布局与 `automation/manual/labrun.sh collect` 相同，用 `python automation/manual/import_results.py <结果包> --repo .` 导入 results/。打包时已经替换掉家目录、主机名、IP 和日志里的用户名，导入前还会再扫描一遍。

```
python automation/oneclick/make_kit.py --name <套件名> --gate <冒烟任务> --main <正式任务...> \
    --reuse <任务>=<服务器上的旧目录> --plan-text "<说明里的计划>" --estimate "<预计用时>" --out <目录>
python automation/oneclick/make_rerun_pack.py --name <包名> --kit <套件名> --job <任务> --hours <小时> --note "..." --estimate "..."
python automation/oneclick/test_oneclick.py      # 本地端到端测试（可控的假 nvidia-smi、真 tmux）
```

## 经验

- 服务器 4 张卡常被多人同时使用。j017b 的模块组任务包（6 个 run 一张卡）只有约 15 步/秒，100 万步要 21–23 小时；23 小时上限不够。以后模块组任务包的上限设为 40 小时。
