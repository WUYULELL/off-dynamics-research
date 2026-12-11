#!/usr/bin/env bash
# 停止：只结束本套件自己的调度器和任务（tmux 会话名以套件目录名开头），不碰服务器上其他任何进程。
set -uo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

running=""
for id in $(plan_ids); do [ "$(job_state "$id")" = running ] && running="$running $id"; done
echo "将停止调度器${running:+，以及正在运行的任务：$running}"
echo "正在运行的任务会被中断；以后再运行 start.sh，会接着跑没完成的部分（已经跑完的 run 会保留）。"
read -r -p "确定停止吗？输入 yes 继续：" ans
[ "$ans" = "yes" ] || { echo "没有停止。"; exit 1; }
mkdir -p "$STATE"
echo "手动停止（$(date '+%F %T')）" > "$STATE/stopped"
tmux kill-session -t "$SCHED_SESSION" 2>/dev/null
for id in $(plan_ids); do
  s=$(job_session "$id")
  if session_alive "$s"; then
    touch "$STATE/$id/user_stopped_$(job_attempt "$id")"      # 手动停止不算意外中断
    tmux kill-session -t "$s" 2>/dev/null && echo "已停止 $id"
  fi
done
echo "已停止。"
