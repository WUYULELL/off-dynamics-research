#!/usr/bin/env bash
# 调度器：由 start.sh 放进 tmux 会话运行。按 plan.txt 依次启动任务，显卡不够就等待：
#   1. 检查 reuse 任务的旧结果能否沿用（只检查一次）；
#   2. 先跑 gate（冒烟）任务，通过后才开始正式任务；不通过就全部停下；
#   3. 正式任务每个占一张空闲的卡，最多同时占 MAX_GPUS 张；内存、CPU 负载、磁盘不够时也等待；
#   4. 任务被中断（没有退出码）时最多重跑到 MAX_ATTEMPTS 次；
#   5. 全部结束后自动打包结果（export.sh），写 state/all_done。
set -uo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
mkdir -p "$STATE" "$LOGS" "$EXPORTS"

log() { echo "[$(date '+%F %T')] $*" >> "$LOGS/scheduler.log"; }
set_wait() { printf '%s\n' "$1" > "$STATE/waiting"; }

start_job() {
  local id="$1" gpu="$2" hours env attempt maxsec cs inner log_file
  hours=$(plan_field "$id" 3); env=$(plan_field "$id" 4)
  attempt=$(( $(job_attempt "$id") + 1 ))
  maxsec=$(awk -v h="$hours" 'BEGIN { printf "%d", h * 3600 }')
  cs=$(conda_sh)
  mkdir -p "$STATE/$id"
  rm -f "$STATE/$id/exit"
  echo "$attempt" > "$STATE/$id/attempt"
  echo "$gpu" > "$STATE/$id/gpu"
  now > "$STATE/$id/started_attempt$attempt"
  inner="$STATE/$id/inner.sh"
  log_file="$LOGS/${id}_attempt$attempt.log"
  {
    echo '#!/usr/bin/env bash'
    echo "export CUDA_VISIBLE_DEVICES=$(printf %q "$gpu")"
    echo "export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
    echo "export AUTO_JOB_ID=$(printf %q "$id") AUTO_ATTEMPT=$(printf %q "$attempt")"
    echo "D=$(printf %q "$STATE/$id"); LOG=$(printf %q "$log_file"); A=$(printf %q "$attempt")"
    echo "CS=$(printf %q "$cs"); ENV_NAME=$(printf %q "$env"); CODE=$(printf %q "$JOBS/$id/code")"
    echo "MAXSEC=$(printf %q "$maxsec"); NICE_LEVEL=$(printf %q "$NICE")"
    cat <<'EOS'
finish() { echo "$1" > "$D/exit.tmp"; mv -f "$D/exit.tmp" "$D/exit"; date -Is > "$D/finished_attempt$A"; }
{
  echo "[kit] start $(date -Is) attempt=$A CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES maxsec=$MAXSEC"
  # shellcheck disable=SC1090
  source "$CS" && conda activate "$ENV_NAME" || { echo "[kit] conda activate failed"; finish 90; exit 0; }
  echo "[kit] python=$(command -v python)"
} >> "$LOG" 2>&1
cd "$CODE" || { finish 91; exit 0; }
nice -n "$NICE_LEVEL" timeout --signal=TERM --kill-after=120 "$MAXSEC" bash run.sh >> "$LOG" 2>&1
rc=$?
echo "[kit] end $(date -Is) rc=$rc" >> "$LOG"
finish "$rc"
EOS
  } > "$inner"
  tmux new-session -d -s "$(job_session "$id")" "bash $(printf %q "$inner")"
}

gate_status() {   # passed / failed:原因 / running / waiting
  local id st rc
  for id in $(ids_with_phase gate); do
    st=$(job_state "$id")
    case "$st" in
      finished)
        rc=$(job_rc "$id")
        [ "$rc" = 0 ] || { echo "failed:$id 退出码 $rc"; return; }
        if [ -f "$JOBS/$id/code/outputs/SMOKE.json" ] && ! grep -q '"passed": true' "$JOBS/$id/code/outputs/SMOKE.json"; then
          echo "failed:$id 的 SMOKE.json 显示未通过"; return
        fi ;;
      running) echo running; return ;;
      *) echo waiting; return ;;
    esac
  done
  echo passed
}

try_start_one() {   # 按顺序启动第一个可以启动的任务；启动了返回 0
  local id st n gpu need ram disk
  n=$(count_running)
  for id in "$@"; do
    st=$(job_state "$id")
    [ "$st" = pending ] || [ "$st" = interrupted ] || continue
    if [ "$n" -ge "$MAX_GPUS" ]; then set_wait "已经同时占用 $MAX_GPUS 张卡（上限），等有任务跑完"; return 1; fi
    gpu=$(pick_free_gpu) || { set_wait "没有空闲显卡（要求利用率<${UTIL_MAX}% 且显存<${MEM_MAX}%）"; return 1; }
    if [ "$(plan_field "$id" 1)" = gate ]; then need="$MIN_FREE_RAM_GB_GATE"; else need="$MIN_FREE_RAM_GB"; fi
    ram=$(free_ram_gb); ram=${ram:-0}
    [ "$ram" -ge "$need" ] || { set_wait "服务器可用内存不够（${ram} GB，需要 ${need} GB）"; return 1; }
    cpu_ok || { set_wait "服务器 CPU 负载高，等负载下来"; return 1; }
    disk=$(free_disk_gb); disk=${disk:-0}
    [ "$disk" -ge "$MIN_FREE_DISK_GB" ] || { set_wait "磁盘剩余空间不够（${disk} GB，需要 ${MIN_FREE_DISK_GB} GB）"; return 1; }
    start_job "$id" "$gpu"
    log "启动 $id：卡 $gpu，第 $(job_attempt "$id") 次"
    set_wait ""
    return 0
  done
  set_wait ""
  return 1
}

finish_all() {
  local f
  log "全部任务结束，开始打包结果"
  f=$(bash "$KIT/export.sh" 2>> "$LOGS/scheduler.log" | tail -n 1)
  echo "$(now) $f" > "$STATE/all_done"
  set_wait ""
  log "结果包：$f"
}

# ---------------------------------------------------------------- 开始
log "调度器启动（最多同时 $MAX_GPUS 张卡，空闲标准：利用率<${UTIL_MAX}% 且显存<${MEM_MAX}%）"
for id in $(ids_with_phase reuse); do
  [ -f "$STATE/$id/reused" ] || [ -f "$STATE/$id/reuse_checked" ] && continue
  mkdir -p "$STATE/$id"
  p=$(expand_home "$(plan_field "$id" 5)")
  if why=$(reuse_check "$p"); then
    echo "$p" > "$STATE/$id/reused"
    log "$id：沿用已有结果 $p"
  else
    echo "旧结果不能沿用：$why" > "$STATE/$id/reuse_checked"
    log "$id：旧结果不能沿用（$why），排进正式任务重跑"
  fi
done

while true; do
  now > "$STATE/heartbeat"
  [ -f "$STATE/stopped" ] && { log "发现停止标记，调度器退出"; exit 0; }
  [ -f "$STATE/all_done" ] && { log "已经全部结束，调度器退出"; exit 0; }
  for id in $(plan_ids); do   # 被中断的任务：没有 tmux 会话，也没有退出码
    if [ "$(job_state "$id")" = interrupted ] && [ ! -f "$STATE/$id/interrupt_seen_$(job_attempt "$id")" ]; then
      a=$(job_attempt "$id")
      touch "$STATE/$id/interrupt_seen_$a"
      if [ -f "$STATE/$id/user_stopped_$a" ]; then
        log "$id 第 $a 次运行是手动停止的，会重跑（不计入中断次数）"
        continue
      fi
      c=$(( $(cat "$STATE/$id/crashes" 2>/dev/null || echo 0) + 1 ))
      echo "$c" > "$STATE/$id/crashes"
      if [ "$c" -ge "$MAX_ATTEMPTS" ]; then
        echo 99 > "$STATE/$id/exit"; now > "$STATE/$id/finished_attempt$a"
        log "$id 第 $a 次运行被中断（第 $c 次意外中断），已到上限，记为失败（退出码 99）"
      else
        log "$id 第 $a 次运行被中断（没有退出码），会重跑"
      fi
    fi
  done
  g=$(gate_status)
  case "$g" in
    failed:*)
      echo "冒烟未通过：${g#failed:}" > "$STATE/stopped"
      set_wait ""
      log "冒烟未通过（${g#failed:}），所有正式任务都不启动，调度器退出"
      exit 0 ;;
    running)
      set_wait "冒烟测试进行中"
      sleep "$CHECK_EVERY"; continue ;;
    waiting)
      if try_start_one $(ids_with_phase gate); then sleep "$START_GAP"; else sleep "$CHECK_EVERY"; fi
      continue ;;
  esac
  [ -f "$STATE/gate_passed" ] || { now > "$STATE/gate_passed"; log "冒烟通过，开始正式任务"; }
  left=0
  for id in $(main_ids); do
    case "$(job_state "$id")" in finished) ;; *) left=$((left + 1)) ;; esac
  done
  if [ "$left" -eq 0 ]; then finish_all; exit 0; fi
  if try_start_one $(main_ids); then sleep "$START_GAP"; else sleep "$CHECK_EVERY"; fi
done
