# 人工中转（relay 不能用时）

2026-12-11 起，实验室电脑连不上 GitHub，服务器那边也用不了 Claude 和 Codex，relay（automation/relay/）停用。任务改由用户人工传递：

1. Claude 在仓库里照常生成 jobs/<任务名>/，再用 `make_bundle.py` 打成一个任务包（tar.gz），在对话里发给用户。
2. 用户把任务包传到实验室电脑，再 `scp` 到服务器，按包里的《步骤说明.txt》运行 `labrun.sh`：
   - `setup` 解包并登记；
   - `status` 看显卡和任务；
   - `start 任务名 卡号` 启动；
   - `collect` 打包结果；
   - `stop 任务名` 停止。
3. 用户把 `~/labrun_results_<时间>.tar.gz` 带回来发给 Claude。Claude 用 `import_results.py` 导入 results/，再按 research/PLAN.md 的登记规则分析。

服务器上的目录、tmux 会话名和退出码文件都和 relay 一致（~/auto_jobs/<任务名>/，会话 auto_<任务名>），`labrun.sh` 内部调用的也是 relay 用的 `auto_runner.sh`。所以 relay 启动过的任务（例如 j017b_hopfootm_walkthih_s3129）也能用 `labrun.sh` 查看和取结果。`import_results.py` 会同步写 results/<任务名>/relay_status.json，relay 以后恢复时会把这些任务当作已处理，不会重复启动。

`labrun.sh` 的门槛和 relay 一样：利用率低于 60%、显存低于 75% 的卡才算空闲。选了忙的卡，或者卡上已经有我们的任务时，`labrun.sh` 会要求输入 yes 才启动。

结果包在服务器上打包时，已经把家目录换成 ~、主机名换成 `<HOST>`、本机 IP 换成 `<IP>`；日志和报告里的用户名也换成了 `<USER>`。`import_results.py` 导入前会再扫描一遍：发现家目录路径、IPv4 地址或未替换的主机名就拒绝导入。

```
python automation/manual/make_bundle.py --name <包名> --pack <要打包的任务...> --register <已在服务器上的任务...> --order "<启动顺序说明>" --out <目录>
python automation/manual/import_results.py <labrun_results_*.tar.gz> --repo .
python automation/manual/test_manual.py      # 本地端到端测试（假 nvidia-smi、真 tmux、真 auto_runner.sh）
```
