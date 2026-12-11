#!/usr/bin/env bash
# 查看进度：总体状态、等待原因、显卡占用、每个任务的状态。只读，不改任何东西。
set -uo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

zh_state() {
  local id="$1" st rc a s
  st=$(job_state "$id")
  a=$(job_attempt "$id")
  case "$st" in
    reused) echo "沿用已有结果：$(cat "$STATE/$id/reused")" ;;
    running) echo "运行中：卡 $(cat "$STATE/$id/gpu" 2>/dev/null)，已运行 $(hours_between "$(cat "$STATE/$id/started_attempt$a" 2>/dev/null)") 小时" ;;
    finished)
      rc=$(job_rc "$id")
      if [ "$rc" = 0 ]; then s="已完成"; else s="已结束但出错（退出码 $rc）"; fi
      echo "$s，用时 $(hours_between "$(cat "$STATE/$id/started_attempt$a" 2>/dev/null)" "$(cat "$STATE/$id/finished_attempt$a" 2>/dev/null)") 小时" ;;
    interrupted) echo "被中断，等待重跑（已跑 $a 次）" ;;
    pending)
      if [ -f "$STATE/$id/reuse_checked" ]; then echo "等待启动（$(cat "$STATE/$id/reuse_checked")）"
      else echo "等待启动"; fi ;;
  esac
}

overall() {
  local n_main=0 n_done=0 n_bad=0 id
  if [ -f "$STATE/all_done" ]; then
    for id in $(main_ids); do [ "$(job_rc "$id")" = 0 ] || n_bad=$((n_bad + 1)); done
    if [ "$n_bad" -eq 0 ]; then echo "全部完成。结果包：$(awk '{print $2}' "$STATE/all_done")"
    else echo "全部结束，其中 $n_bad 个任务出错。结果包：$(awk '{print $2}' "$STATE/all_done")"; fi
    return
  fi
  if [ -f "$STATE/stopped" ]; then echo "已停止：$(cat "$STATE/stopped")"; return; fi
  if [ ! -f "$STATE/heartbeat" ]; then echo "还没有开始（运行 start.sh）"; return; fi
  if [ ! -f "$STATE/gate_passed" ] && [ -n "$(ids_with_phase gate)" ]; then echo "冒烟测试阶段"; return; fi
  for id in $(main_ids); do
    n_main=$((n_main + 1))
    [ "$(job_state "$id")" = finished ] && n_done=$((n_done + 1))
  done
  echo "正式实验进行中：$n_done/$n_main 个任务包已结束"
}

echo "== $KIT_NAME    $(date '+%Y-%m-%d %H:%M')"
if session_alive "$SCHED_SESSION"; then
  hb=$(cat "$STATE/heartbeat" 2>/dev/null)
  echo "调度器：运行中（最后一次检查在 $(hours_between "$hb" | awk '{printf "%.0f", $1 * 60}') 分钟前）"
else
  echo "调度器：没有在运行"
fi
echo "总体：$(overall)"
w=$(cat "$STATE/waiting" 2>/dev/null)
[ -n "$w" ] && echo "现在在等：$w"
echo "设置：最多同时 $MAX_GPUS 张卡；空闲标准 利用率<${UTIL_MAX}% 且显存<${MEM_MAX}%${EXCLUDE_GPUS:+；不用的卡：$EXCLUDE_GPUS}"

echo "== 显卡"
ours=" $(our_gpus) "
rows=$(gpu_rows)
[ -z "$rows" ] && echo "  nvidia-smi 没有输出"
while IFS=, read -r idx util used total; do
  [ -z "${idx:-}" ] && continue
  flag="忙"; gpu_is_free "$idx" "$util" "$used" "$total" && flag="空闲"
  case "$ours" in *" $idx "*) flag="$flag，正在跑我们的任务" ;; esac
  awk -v i="$idx" -v u="$util" -v m="$used" -v t="$total" -v f="$flag" 'BEGIN {
    printf "  卡 %s：利用率 %3d%%，显存 %5.1f/%5.1f GB  %s\n", i, u, m / 1024, t / 1024, f }'
done <<< "$rows"

echo "== 任务"
for id in $(plan_ids); do
  printf '  %-34s %s\n' "$id" "$(zh_state "$id")"
  if [ "$(job_state "$id")" = running ]; then
    p=$(progress_line "$JOBS/$id/code/outputs/progress.json")
    [ -n "$p" ] && echo "      $p"
  fi
done
