#!/usr/bin/env bash
# 一键运行套件的公共部分，被 start.sh、scheduler.sh、status.sh、stop.sh、export.sh 引用。
# 套件只在自己的目录里写文件（state/、logs/、jobs/<任务>/code/、exports/），tmux 会话名都以套件目录名开头。
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_NAME="$(basename "$KIT")"
STATE="$KIT/state"
LOGS="$KIT/logs"
JOBS="$KIT/jobs"
EXPORTS="$KIT/exports"
PREFIX="$(printf '%s' "$KIT_NAME" | tr -c 'A-Za-z0-9_-' '_')"
SCHED_SESSION="${PREFIX}-scheduler"

# shellcheck disable=SC1091
source "$KIT/config.txt"
# 测试时可以用环境变量覆盖配置（正式运行不需要）
MAX_GPUS="${KIT_MAX_GPUS:-$MAX_GPUS}"
CHECK_EVERY="${KIT_CHECK_EVERY:-$CHECK_EVERY}"
START_GAP="${KIT_START_GAP:-$START_GAP}"
MIN_FREE_RAM_GB="${KIT_MIN_FREE_RAM_GB:-$MIN_FREE_RAM_GB}"
MIN_FREE_RAM_GB_GATE="${KIT_MIN_FREE_RAM_GB_GATE:-$MIN_FREE_RAM_GB_GATE}"
MIN_FREE_DISK_GB="${KIT_MIN_FREE_DISK_GB:-$MIN_FREE_DISK_GB}"
CPU_MARGIN="${KIT_CPU_MARGIN:-$CPU_MARGIN}"

now() { date -Is; }

plan_lines() { awk 'NF && $1 !~ /^#/' "$KIT/plan.txt"; }
plan_ids() { plan_lines | awk '{print $2}'; }
plan_field() { plan_lines | awk -v id="$1" -v f="$2" '$2 == id {print $f; exit}'; }   # 1 阶段 3 小时 4 环境 5 沿用目录
ids_with_phase() { plan_lines | awk -v p="$1" '$1 == p {print $2}'; }
expand_home() { local p="$1"; printf '%s' "${p/#\~/$HOME}"; }

job_session() { printf '%s-%s' "$PREFIX" "$1"; }
session_alive() { tmux has-session -t "$1" 2>/dev/null; }   # 任务名互不为前缀，不会误匹配

job_state() {   # reused | running | finished | interrupted | pending
  local d="$STATE/$1"
  if [ -f "$d/reused" ]; then echo reused
  elif session_alive "$(job_session "$1")"; then echo running
  elif [ -f "$d/exit" ]; then echo finished
  elif [ -f "$d/attempt" ]; then echo interrupted
  else echo pending; fi
}
job_rc() { tr -dc '0-9' < "$STATE/$1/exit" 2>/dev/null; }
job_attempt() { cat "$STATE/$1/attempt" 2>/dev/null || echo 0; }

main_ids() {   # 正式任务：main，以及旧结果不能沿用的 reuse
  local id ph
  for id in $(plan_ids); do
    ph=$(plan_field "$id" 1)
    if [ "$ph" = main ] || { [ "$ph" = reuse ] && [ ! -f "$STATE/$id/reused" ]; }; then echo "$id"; fi
  done
}

count_running() {
  local id n=0
  for id in $(plan_ids); do [ "$(job_state "$id")" = running ] && n=$((n + 1)); done
  echo "$n"
}

gpu_rows() {   # index,util,used(MiB),total(MiB)；读不出的数按"忙"处理
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | tr -d ' ' | awk -F, 'NF == 4 { for (i = 2; i <= 4; i++) if ($i !~ /^[0-9]+$/) $i = (i == 4 ? 1 : 100); print $1 "," $2 "," $3 "," $4 }'
}

our_gpus() {   # 我们正在运行的任务占用的卡
  local id
  for id in $(plan_ids); do
    [ "$(job_state "$id")" = running ] && cat "$STATE/$id/gpu" 2>/dev/null
  done | tr '\n' ' '
}

gpu_is_free() {   # $1 index $2 util $3 used $4 total
  local pct=$(( $4 > 0 ? $3 * 100 / $4 : 100 ))
  [ "$2" -lt "$UTIL_MAX" ] && [ "$pct" -lt "$MEM_MAX" ]
}

pick_free_gpu() {   # 空闲的卡里利用率最低的一张；排除我们自己在用的和 EXCLUDE_GPUS
  local ours idx util used total
  ours=" $(our_gpus) $EXCLUDE_GPUS "
  while IFS=, read -r idx util used total; do
    [ -z "${idx:-}" ] && continue
    case "$ours" in *" $idx "*) continue ;; esac
    if gpu_is_free "$idx" "$util" "$used" "$total"; then echo "$idx"; return 0; fi
  done <<< "$(gpu_rows | sort -t, -k2,2n -k3,3n)"
  return 1
}

free_ram_gb() { awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null; }
free_disk_gb() { df -Pk "$KIT" 2>/dev/null | awk 'NR == 2 {printf "%d", $4 / 1048576}'; }
cpu_ok() {   # 1 分钟平均负载 + CPU_MARGIN ≤ 核数
  local cores load
  cores=$(nproc 2>/dev/null || echo 1)
  load=$(awk '{print $1}' /proc/loadavg 2>/dev/null || echo 0)
  awk -v l="$load" -v m="$CPU_MARGIN" -v c="$cores" 'BEGIN { exit !(l + m <= c) }'
}

conda_sh() {   # 优先用 start.sh 记下的；其次 relay 以前写下的；最后常见安装位置
  if [ -n "${CONDA_SH:-}" ]; then echo "$CONDA_SH"; return; fi
  if [ -s "$STATE/conda_sh" ]; then cat "$STATE/conda_sh"; return; fi
  local f v
  for f in $(ls -t "$HOME"/auto_jobs/*/_relay/inner.sh 2>/dev/null); do
    v=$(bash -c 'source <(grep -m1 "^CONDA_SH=" "$1") 2>/dev/null; echo "${CONDA_SH:-}"' _ "$f")
    if [ -n "$v" ] && [ "$v" != "none" ] && [ -f "$v" ]; then echo "$v"; return; fi
  done
  for f in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh" /opt/conda/etc/profile.d/conda.sh; do
    [ -f "$f" ] && { echo "$f"; return; }
  done
}

hours_between() {   # 两个 date -Is 时间之间的小时数（第二个缺省为现在）
  local t0 t1
  t0=$(date -d "$1" +%s 2>/dev/null) || return 0
  if [ -n "${2:-}" ]; then t1=$(date -d "$2" +%s 2>/dev/null) || return 0; else t1=$(date +%s); fi
  awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", (b - a) / 3600 }'
}

progress_line() {   # 一行进度：各状态的 run 数，运行中 run 的平均进度
  local f="$1"
  [ -f "$f" ] || return 0
  command -v python3 >/dev/null 2>&1 || return 0
  python3 - "$f" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
runs = d.get('runs', {})
names = [('completed', '完成'), ('running', '运行中'), ('pending', '等待'), ('blocked', '受阻'), ('failed', '失败')]
count = dict((k, sum(1 for r in runs.values() if r.get('state') == k)) for k, _ in names)
parts = ['%s %d' % (zh, count[k]) for k, zh in names if count[k]]
pct = [100.0 * r['step'] / r['total'] for r in runs.values()
       if r.get('state') == 'running' and r.get('step') is not None and r.get('total')]
s = 'run 共 %d 个：%s' % (len(runs), '，'.join(parts))
if pct:
    s += '；运行中的平均进度 %.0f%%' % (sum(pct) / len(pct))
print(s)
PY
}

reuse_check() {   # 旧结果能否沿用：退出码 0、summary.json 显示全部完成且没有失败。不能沿用时输出原因
  local p="$1" rc
  [ -d "$p" ] || { echo "目录不存在"; return 1; }
  [ -f "$p/_relay/EXIT_CODE" ] || { echo "没有退出码（没跑完或被中断）"; return 1; }
  rc=$(tr -dc '0-9' < "$p/_relay/EXIT_CODE")
  [ "$rc" = 0 ] || { echo "退出码 $rc"; return 1; }
  [ -f "$p/code/outputs/summary.json" ] || { echo "没有 summary.json"; return 1; }
  grep -q '"complete": true' "$p/code/outputs/summary.json" || { echo "summary.json 显示有 run 没完成"; return 1; }
  grep -q '"failures": \[\]' "$p/code/outputs/summary.json" || { echo "summary.json 里有失败的 run"; return 1; }
  return 0
}

esc() { printf '%s' "$1" | sed 's/[][\.*^$#/]/\\&/g'; }

scrub() {   # 去掉服务器的家目录、主机名、IP；日志和报告里再去掉用户名
  local dir="$1" user host ip
  user="${USER:-$(id -un 2>/dev/null || true)}"
  host="$(hostname 2>/dev/null || true)"
  local args=(-e "s#$(esc "$HOME")#~#g")
  if [ -n "$host" ]; then
    args+=(-e "s#host=$(esc "$host")\\b#host=<HOST>#g")
    [ "${#host}" -ge 3 ] && args+=(-e "s#\\b$(esc "$host")\\b#<HOST>#g")
  fi
  for ip in $(hostname -I 2>/dev/null); do
    [[ "$ip" =~ ^[0-9.]+$ ]] && args+=(-e "s#$(esc "$ip")#<IP>#g")
  done
  find "$dir" -type f \( -name '*.json' -o -name '*.md' -o -name '*.csv' -o -name '*.txt' -o -name '*.yaml' -o -name '*.tsv' \) \
    -print0 | xargs -0 -r sed -i "${args[@]}"
  if [ "${#user}" -ge 3 ]; then
    find "$dir" -type f \( -name '*.txt' -o -name '*.md' \) -print0 | xargs -0 -r sed -i -e "s#\\b$(esc "$user")\\b#<USER>#g"
  fi
}
