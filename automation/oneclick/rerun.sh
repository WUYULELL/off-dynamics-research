#!/usr/bin/env bash
# 重跑一个已经结束（出错或超时）的任务：已经跑完的 run 会保留（launcher 发现 COMPLETED.json 就跳过），
# 只重跑没完成的 run；可以同时改这个任务的时间上限。重跑结束后会重新打包全部结果。
#   bash rerun.sh <任务名> [新的时间上限（小时）]
set -uo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

die() { echo "错误：$*" >&2; exit 2; }

id="${1:-}"
hours="${2:-}"
[ -n "$id" ] || die "用法：bash $KIT/rerun.sh <任务名> [时间上限（小时）]"
plan_ids | grep -qx "$id" || die "plan.txt 里没有 $id"
session_alive "$SCHED_SESSION" && die "调度器正在运行。请等它结束，或者先运行 stop.sh"
st=$(job_state "$id")
[ "$st" = finished ] || die "$id 现在的状态是 $st，只有已经结束的任务才能重跑"
rc=$(job_rc "$id")
a=$(job_attempt "$id")
if [ -n "$hours" ]; then
  [[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "时间上限要写成数字（小时），比如 40"
fi
echo "$id 上次（第 $a 次运行）的退出码是 $rc。"
echo "重跑时保留已经跑完的 run，只重跑没完成的${hours:+；时间上限改为 $hours 小时}。"
read -r -p "确定重跑吗？输入 yes 继续：" ans
[ "$ans" = "yes" ] || { echo "没有重跑。"; exit 1; }
if [ -n "$hours" ]; then
  awk -v id="$id" -v h="$hours" '$1 !~ /^#/ && $2 == id { $3 = h } { print }' "$KIT/plan.txt" > "$KIT/plan.txt.tmp" \
    && mv -f "$KIT/plan.txt.tmp" "$KIT/plan.txt"
fi
touch "$STATE/$id/user_stopped_$a"          # 调度器把它当作手动重跑，不算意外中断
rm -f "$STATE/$id/exit" "$STATE/all_done" "$STATE/stopped"
mkdir -p "$LOGS"
echo "[$(date '+%F %T')] 用户重跑 $id（上次第 $a 次运行，退出码 $rc${hours:+，时间上限改为 $hours 小时}）" >> "$LOGS/scheduler.log"
exec bash "$KIT/start.sh"
