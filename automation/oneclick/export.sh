#!/usr/bin/env bash
# 打包结果：每个任务的结果小文件（json/md/csv/txt/png/yaml/tsv，单个 ≤ 5 MB）、日志最后 400 行、状态，
# 去掉家目录、主机名、IP 和用户名后打成 exports/<套件名>_results_<时间>.tar.gz。随时可以运行，跑到一半也行。
# 最后一行输出结果包路径。
set -uo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

copy_small() {   # $1 源目录 $2 目标目录：保留相对路径
  [ -d "$1" ] || return 0
  mkdir -p "$2"
  (cd "$1" && find . -type f \( -name '*.json' -o -name '*.md' -o -name '*.csv' -o -name '*.txt' -o -name '*.png' \
      -o -name '*.yaml' -o -name '*.tsv' \) -size -5120k -print0 | tar cf - --null -T -) | (cd "$2" && tar xf -)
}

mkdir -p "$EXPORTS"
ts=$(date +%Y%m%d_%H%M%S)
name="${PREFIX}_results_$ts"
out="$EXPORTS/$name"
mkdir -p "$out"
bash "$KIT/status.sh" > "$out/STATUS.txt" 2>&1
cp "$LOGS/scheduler.log" "$out/SCHEDULER_LOG.txt" 2>/dev/null
for id in $(plan_ids); do
  d="$out/$id"
  mkdir -p "$d/files/_relay"
  st=$(job_state "$id")
  if [ "$st" = reused ]; then
    p=$(cat "$STATE/$id/reused")
    copy_small "$p/code/outputs" "$d/files/code/outputs"
    for f in "$p"/_relay/stdout_attempt*.log; do
      [ -f "$f" ] && tail -n 400 "$f" > "$d/files/_relay/$(basename "${f%.log}").tail.txt"
    done
    for f in "$p"/_relay/STARTED_attempt* "$p"/_relay/FINISHED_attempt*; do
      [ -f "$f" ] && cp "$f" "$d/$(basename "$f").txt"
    done
    sed -n 's/^export CUDA_VISIBLE_DEVICES=//p' "$p/_relay/inner.sh" 2>/dev/null | head -1 | tr -d "'\"" > "$d/GPU.txt"
    echo "finished $(tr -dc '0-9' < "$p/_relay/EXIT_CODE")" > "$d/STATE.txt"
    echo "沿用 $p 的已有结果" > "$d/REUSED.txt"
  else
    copy_small "$JOBS/$id/code/outputs" "$d/files/code/outputs"
    for f in "$LOGS/${id}"_attempt*.log; do
      [ -f "$f" ] || continue
      a=${f##*_attempt}; a=${a%.log}
      tail -n 400 "$f" > "$d/files/_relay/stdout_attempt$a.tail.txt"
    done
    for f in "$STATE/$id"/started_attempt* "$STATE/$id"/finished_attempt*; do
      [ -f "$f" ] || continue
      b=$(basename "$f"); b="${b/started_/STARTED_}"; b="${b/finished_/FINISHED_}"
      cp "$f" "$d/$b.txt"
    done
    cat "$STATE/$id/gpu" > "$d/GPU.txt" 2>/dev/null
    case "$st" in
      running) echo running ;;
      finished) echo "finished $(job_rc "$id")" ;;
      *) echo not_started ;;
    esac > "$d/STATE.txt"
  fi
done
scrub "$out"
tar czf "$out.tar.gz" -C "$EXPORTS" "$name" && rm -rf "$out"
echo "结果包：$out.tar.gz（$(du -h "$out.tar.gz" | cut -f1)）" >&2
echo "$out.tar.gz"
