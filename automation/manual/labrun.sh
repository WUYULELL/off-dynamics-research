#!/usr/bin/env bash
# labrun.sh —— relay 不能用时，在服务器上手动运行任务包（人工中转）。
# 任务目录、tmux 会话名、退出码文件都和 relay 一样（~/auto_jobs/<任务名>/，会话 auto_<任务名>），
# 解包、启动、查状态、取结果、停止都调用 relay 用的 auto_runner.sh。
#
#   bash <任务包目录>/labrun.sh setup                       解包并登记任务包里的任务（每个新任务包运行一次）
#   bash ~/auto_jobs/_manual/labrun.sh status               显卡占用，以及每个任务的状态、所在显卡、进度
#   bash ~/auto_jobs/_manual/labrun.sh start 任务名 卡号     在 tmux 里启动一个任务（一个任务包占一张卡）
#   bash ~/auto_jobs/_manual/labrun.sh collect              把结果小文件打包成 ~/labrun_results_<时间>.tar.gz
#   bash ~/auto_jobs/_manual/labrun.sh stop 任务名           停止一个正在运行的任务
set -uo pipefail

ROOT="$HOME/auto_jobs"
MAN="$ROOT/_manual"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UTIL_MAX=60          # 和 relay 的门槛一样：利用率 < 60% 且显存 < 75% 才算空闲
MEM_MAX=75
THREADS=4
CHECK_SECONDS="${LABRUN_CHECK_SECONDS:-30}"   # start 之后隔多久检查一次任务是否还活着

die() { echo "错误：$*" >&2; exit 2; }

runner() {
  if [ -f "$ROOT/_runner/auto_runner.sh" ]; then echo "$ROOT/_runner/auto_runner.sh"
  elif [ -f "$MAN/auto_runner.sh" ]; then echo "$MAN/auto_runner.sh"
  else return 1; fi
}

ids() { [ -f "$MAN/jobs.txt" ] && awk 'NF && $1 !~ /^#/ {print $1}' "$MAN/jobs.txt"; }
job_alive() { tmux has-session -t "auto_$1" 2>/dev/null; }
job_gpu() { sed -n 's/^export CUDA_VISIBLE_DEVICES=//p' "$ROOT/$1/_relay/inner.sh" 2>/dev/null | head -1 | tr -d "'\""; }
exit_code() { tr -dc '0-9' < "$ROOT/$1/_relay/EXIT_CODE" 2>/dev/null; }
gpu_rows() {   # index,util,used,total；读不出的数按"忙"处理
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | tr -d ' ' | awk -F, 'NF == 4 { for (i = 2; i <= 4; i++) if ($i !~ /^[0-9]+$/) $i = (i == 4 ? 1 : 100); print $1 "," $2 "," $3 "," $4 }'
}

ours_on_gpu() {
  local g="$1" id out=""
  for id in $(ids); do
    job_alive "$id" && [[ ",$(job_gpu "$id")," == *",$g,"* ]] && out="$out $id"
  done
  echo "$out"
}

hours_since() {   # $1 = 文件，里面是 date -Is 写的时间；输出到 $2（缺省为现在）为止的小时数
  local t0 t1
  [ -f "$1" ] || return 0
  [ -z "${2:-}" ] || [ -f "$2" ] || return 0
  t0=$(date -d "$(cat "$1" 2>/dev/null)" +%s 2>/dev/null) || return 0
  if [ -n "${2:-}" ]; then t1=$(date -d "$(cat "$2" 2>/dev/null)" +%s 2>/dev/null) || return 0; else t1=$(date +%s); fi
  awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f 小时", (b - a) / 3600 }'
}

last_attempt() { ls "$ROOT/$1/_relay"/STARTED_attempt* 2>/dev/null | sed 's/.*STARTED_attempt//' | sort -n | tail -1; }

conda_sh() {
  if [ -n "${CONDA_SH:-}" ]; then echo "$CONDA_SH"; return; fi
  local f v
  for f in $(ls -t "$ROOT"/*/_relay/inner.sh 2>/dev/null); do
    v=$(bash -c 'source <(grep -m1 "^CONDA_SH=" "$1") 2>/dev/null; echo "${CONDA_SH:-}"' _ "$f")
    if [ -n "$v" ] && [ "$v" != "none" ] && [ -f "$v" ]; then echo "$v"; return; fi
  done
  for f in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh" /opt/conda/etc/profile.d/conda.sh; do
    [ -f "$f" ] && { echo "$f"; return; }
  done
}

progress() {   # 一行进度：各状态的 run 数，运行中 run 的平均进度
  local f="$ROOT/$1/code/outputs/progress.json"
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
print(s + '（%s 更新）' % d.get('time', '?'))
PY
}

cmd_setup() {
  [ -f "$HERE/jobs.txt" ] || die "请在解开的任务包目录里运行：bash <任务包目录>/labrun.sh setup"
  command -v tmux >/dev/null 2>&1 || die "服务器上没有 tmux"
  mkdir -p "$MAN" "$ROOT/_incoming" "$ROOT/_runner" || die "无法创建 $ROOT 下的目录"
  [ "$HERE" != "$MAN" ] && cp -f "$HERE/labrun.sh" "$MAN/labrun.sh"
  cp -f "$HERE/auto_runner.sh" "$MAN/auto_runner.sh"
  [ -f "$ROOT/_runner/auto_runner.sh" ] || cp "$HERE/auto_runner.sh" "$ROOT/_runner/auto_runner.sh"
  local R; R=$(runner) || die "找不到 auto_runner.sh"
  local id hours env out
  touch "$MAN/jobs.txt"
  while read -r id hours env; do
    [ -z "${id:-}" ] && continue
    case "$id" in \#*) continue ;; esac
    if [ -d "$ROOT/$id" ]; then
      echo "$id：服务器上已有，不重新解包"
    elif [ -f "$HERE/jobs/$id.tar.gz" ]; then
      cp "$HERE/jobs/$id.tar.gz" "$ROOT/_incoming/$id.tar.gz"
      out=$(bash "$R" extract "$id" 2>&1)
      echo "$id：解包 $out"
    else
      echo "$id：任务包里没有它，服务器上也没有（请找 Claude 重新打包）"
    fi
    { grep -v "^$id " "$MAN/jobs.txt"; echo "$id ${hours:-23} ${env:-offdynamics38}"; } > "$MAN/jobs.txt.tmp"
    mv -f "$MAN/jobs.txt.tmp" "$MAN/jobs.txt"
  done < "$HERE/jobs.txt"
  echo
  echo "登记完成。以后的命令都用：bash ~/auto_jobs/_manual/labrun.sh status | start | collect | stop"
}

cmd_status() {
  local rows idx util used total pct flag ours id d st rc a p
  rows=$(gpu_rows)
  echo "== 显卡（可用 = 利用率<${UTIL_MAX}% 且显存<${MEM_MAX}%），$(date '+%Y-%m-%d %H:%M')"
  [ -z "$rows" ] && echo "  nvidia-smi 没有输出"
  while IFS=, read -r idx util used total; do
    [ -z "${idx:-}" ] && continue
    pct=$(( total > 0 ? used * 100 / total : 100 ))
    flag="忙"
    [ "$util" -lt "$UTIL_MAX" ] && [ "$pct" -lt "$MEM_MAX" ] && flag="可用"
    ours=$(ours_on_gpu "$idx")
    awk -v i="$idx" -v u="$util" -v m="$used" -v t="$total" -v p="$pct" -v f="$flag" -v o="$ours" 'BEGIN {
      printf "  卡 %s：利用率 %3d%%，显存 %5.1f/%5.1f GB（%2d%%） %s", i, u, m / 1024, t / 1024, p, f
      if (o != "") printf "，我们的任务：%s", o
      printf "\n" }'
  done <<< "$rows"
  echo "== 任务"
  [ -n "$(ids)" ] || echo "  还没有登记任务：先在任务包目录里运行 setup"
  for id in $(ids); do
    d="$ROOT/$id"
    a=$(last_attempt "$id")
    if [ ! -d "$d" ]; then
      st="未解包"
    elif job_alive "$id"; then
      st="运行中：卡 $(job_gpu "$id")，已运行 $(hours_since "$d/_relay/STARTED_attempt$a")"
    elif [ -f "$d/_relay/EXIT_CODE" ]; then
      rc=$(exit_code "$id")
      if [ "$rc" = "0" ]; then st="已结束，正常（退出码 0）"; else st="已结束，退出码 $rc（有问题：collect 后发给 Claude 看）"; fi
      [ -n "$a" ] && st="$st，用时 $(hours_since "$d/_relay/STARTED_attempt$a" "$d/_relay/FINISHED_attempt$a")"
    elif [ -n "$a" ]; then
      st="启动过，但 tmux 会话不在、也没有退出码（可能被中断）：collect 后发给 Claude 看"
    else
      st="未启动"
    fi
    printf '  %-34s %s\n' "$id" "$st"
    p=$(progress "$id")
    [ -n "$p" ] && echo "      $p"
  done
  return 0
}

cmd_start() {
  local id="${1:-}" gpu="${2:-}" again="${3:-}" line hours env row util used total pct ours ans cs a attempt maxsec R out
  [ -n "$id" ] && [ -n "$gpu" ] || die "用法：bash ~/auto_jobs/_manual/labrun.sh start 任务名 卡号"
  [[ "$gpu" =~ ^[0-9]+$ ]] || die "卡号必须是一个数字，比如 1"
  line=$(grep "^$id " "$MAN/jobs.txt" 2>/dev/null | head -1)
  [ -n "$line" ] || die "$id 没有登记：先在任务包目录里运行 setup，或用 status 看任务名"
  read -r _ hours env <<< "$line"
  [ -f "$ROOT/$id/code/run.sh" ] || die "$id 不在服务器上：先在任务包目录里运行 setup"
  job_alive "$id" && die "$id 已经在运行"
  if [ -f "$ROOT/$id/_relay/EXIT_CODE" ] && [ "$again" != "again" ]; then
    die "$id 已经跑过（退出码 $(exit_code "$id")）。确定要重跑，就在命令最后加 again"
  fi
  row=$(gpu_rows | awk -F, -v g="$gpu" '$1 == g')
  [ -n "$row" ] || die "没有 $gpu 号卡（用 status 看卡号）"
  IFS=, read -r _ util used total <<< "$row"
  pct=$(( total > 0 ? used * 100 / total : 100 ))
  ours=$(ours_on_gpu "$gpu")
  if [ "$util" -ge "$UTIL_MAX" ] || [ "$pct" -ge "$MEM_MAX" ] || [ -n "$ours" ]; then
    echo "注意：$gpu 号卡现在利用率 ${util}%、显存 ${pct}%${ours:+，上面已经有我们的任务：$ours}。"
    echo "和别的任务共用一张卡会变慢，显存也可能不够。"
    read -r -p "仍然在这张卡上启动 $id 吗？输入 yes 继续：" ans
    [ "$ans" = "yes" ] || { echo "没有启动。"; exit 1; }
  fi
  cs=$(conda_sh)
  [ -n "$cs" ] && [ -f "$cs" ] || die "找不到 conda.sh。请这样指定：CONDA_SH=<conda 安装目录>/etc/profile.d/conda.sh bash ~/auto_jobs/_manual/labrun.sh start $id $gpu"
  a=$(last_attempt "$id"); attempt=$(( ${a:-0} + 1 ))
  maxsec=$(awk -v h="$hours" 'BEGIN { printf "%d", h * 3600 }')
  R=$(runner) || die "找不到 auto_runner.sh：先在任务包目录里运行 setup"
  out=$(bash "$R" launch "$id" "$gpu" "$maxsec" "$env" "$cs" "$attempt" "$THREADS" 2>&1)
  [ "$out" = "LAUNCHED" ] || die "启动失败：$out"
  echo "已启动 $id：卡 $gpu，上限 $hours 小时，tmux 会话 auto_$id（第 $attempt 次运行）。"
  echo "${CHECK_SECONDS} 秒后检查一次……"
  sleep "$CHECK_SECONDS"
  if job_alive "$id"; then
    echo "仍在运行。可以断开 ssh，任务会继续跑；过几分钟再用 status 看进度。"
  else
    echo "任务已经停了（退出码 $(exit_code "$id")）。日志最后几行："
    tail -n 15 "$ROOT/$id/_relay/stdout_attempt$attempt.log" 2>/dev/null
    echo "请运行 collect，把结果包发给 Claude。"
  fi
}

esc() { printf '%s' "$1" | sed 's/[][\.*^$#/]/\\&/g'; }

scrub() {   # 去掉服务器的家目录、主机名、IP；日志和报告里再去掉用户名
  local dir="$1" user host ip
  user="${USER:-$(id -un 2>/dev/null || true)}"
  host="$(hostname 2>/dev/null || true)"
  local args=(-e "s#$(esc "$HOME")#~#g")
  if [ -n "$host" ]; then
    args+=(-e "s#host=$(esc "$host")\\b#host=<HOST>#g")          # auto_runner 的日志行，主机名再短也替换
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

cmd_collect() {
  local R ts name out id n=0 f
  R=$(runner) || die "找不到 auto_runner.sh：先在任务包目录里运行 setup"
  [ -n "$(ids)" ] || die "还没有登记任务：先在任务包目录里运行 setup"
  ts=$(date +%Y%m%d_%H%M%S)
  name="labrun_results_$ts"
  out="$HOME/$name"
  mkdir -p "$out" || die "无法创建 $out"
  cmd_status > "$out/STATUS.txt" 2>&1
  for id in $(ids); do
    [ -d "$ROOT/$id" ] || continue
    mkdir -p "$out/$id/files"
    if bash "$R" collect "$id" 5120 outputs > "$out/$id.tgz" 2> "$out/$id/collect_stderr.txt" \
       && tar xzf "$out/$id.tgz" -C "$out/$id/files" 2>> "$out/$id/collect_stderr.txt"; then
      n=$((n + 1))
    fi
    rm -f "$out/$id.tgz"
    if job_alive "$id"; then echo "running"
    elif [ -f "$ROOT/$id/_relay/EXIT_CODE" ]; then echo "finished $(exit_code "$id")"
    else echo "not_started"; fi > "$out/$id/STATE.txt"
    for f in "$ROOT/$id/_relay"/STARTED_attempt* "$ROOT/$id/_relay"/FINISHED_attempt*; do
      [ -f "$f" ] && cp "$f" "$out/$id/$(basename "$f").txt"
    done
    echo "$(job_gpu "$id")" > "$out/$id/GPU.txt"
  done
  scrub "$out"
  tar czf "$out.tar.gz" -C "$HOME" "$name" && rm -rf "$out"
  echo "已打包 $n 个任务的结果：~/$name.tar.gz（$(du -h "$out.tar.gz" | cut -f1)）"
  echo "在实验室电脑的 PowerShell 里下载：scp labserver:~/$name.tar.gz <本地目录>"
}

cmd_stop() {
  local id="${1:-}" ans R
  [ -n "$id" ] || die "用法：bash ~/auto_jobs/_manual/labrun.sh stop 任务名"
  job_alive "$id" || die "$id 没有在运行"
  read -r -p "确定停止 $id 吗？已经跑的部分不会保留成可用结果。输入 yes 继续：" ans
  [ "$ans" = "yes" ] || { echo "没有停止。"; exit 1; }
  R=$(runner) || die "找不到 auto_runner.sh"
  bash "$R" kill "$id"
}

case "${1:-}" in
  setup) cmd_setup ;;
  status) cmd_status ;;
  start) shift; cmd_start "$@" ;;
  collect) cmd_collect ;;
  stop) shift; cmd_stop "$@" ;;
  *)
    echo "用法："
    echo "  bash <任务包目录>/labrun.sh setup                  解包并登记任务（每个新任务包一次）"
    echo "  bash ~/auto_jobs/_manual/labrun.sh status          显卡和任务状态"
    echo "  bash ~/auto_jobs/_manual/labrun.sh start 任务名 卡号"
    echo "  bash ~/auto_jobs/_manual/labrun.sh collect         打包结果"
    echo "  bash ~/auto_jobs/_manual/labrun.sh stop 任务名"
    exit 1 ;;
esac
