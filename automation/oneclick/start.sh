#!/usr/bin/env bash
# 一键开始：检查环境，然后把调度器放进 tmux 会话后台运行。可以随时断开 ssh。
# 调度器停了（服务器重启、手动停止）以后再运行一次，会接着跑没完成的任务。
set -uo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

die() { echo "错误：$*" >&2; exit 2; }

for c in tmux nvidia-smi timeout nice awk sed; do
  command -v "$c" >/dev/null 2>&1 || die "服务器上找不到命令 $c"
done
for id in $(plan_ids); do
  [ -f "$JOBS/$id/code/run.sh" ] || die "缺少 jobs/$id/code/run.sh，压缩包可能没解完整"
done
session_alive "$SCHED_SESSION" && { echo "调度器已经在运行。看进度：bash $KIT/status.sh"; exit 0; }
[ -f "$STATE/all_done" ] && { echo "这批实验已经全部结束。看结果：bash $KIT/status.sh"; exit 0; }
mkdir -p "$STATE" "$LOGS" "$EXPORTS"
if [ -f "$STATE/stopped" ]; then
  if grep -q '^冒烟未通过' "$STATE/stopped"; then
    die "$(cat "$STATE/stopped")。请先把 logs/ 里的日志发给 Claude，不要重新开始。"
  fi
  echo "上次停在：$(cat "$STATE/stopped")"
  read -r -p "要接着跑没完成的任务吗？输入 yes 继续：" ans
  [ "$ans" = "yes" ] || { echo "没有开始。"; exit 1; }
  rm -f "$STATE/stopped"
fi

cs=$(conda_sh)
[ -n "$cs" ] && [ -f "$cs" ] || die "找不到 conda.sh。请这样指定：CONDA_SH=<conda 安装目录>/etc/profile.d/conda.sh bash $KIT/start.sh"
for env in $(plan_lines | awk '{print $4}' | sort -u); do
  bash -c 'source "$1" && conda activate "$2" && python -V' _ "$cs" "$env" >/dev/null 2>&1 \
    || die "conda 环境 $env 激活失败（conda.sh：$cs）"
done
echo "$cs" > "$STATE/conda_sh"

rm -f "$STATE/heartbeat"
tmux new-session -d -s "$SCHED_SESSION" "bash $(printf %q "$KIT/scheduler.sh")" || die "tmux 启动失败"
for _ in 1 2 3 4 5 6 7 8 9 10; do [ -f "$STATE/heartbeat" ] && break; sleep 1; done
[ -f "$STATE/heartbeat" ] || session_alive "$SCHED_SESSION" || die "调度器没有起来，看 $LOGS/scheduler.log"
echo "已开始。调度器在后台 tmux 会话 $SCHED_SESSION 里运行，可以直接断开 ssh。"
echo "看进度：bash $KIT/status.sh"
