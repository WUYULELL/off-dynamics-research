"""Build a small package that reruns one finished (failed or timed-out) job of a kit already on the server.

    python automation/oneclick/make_rerun_pack.py --name j017_rerun_20261213 --kit j017_run_20261211 \
        --job j017b_walklegh_walkg05_s3129 --hours 40 --note "..." --estimate "..." --out /tmp

The package holds rerun.sh (copied into ~/<kit>/ by go.sh), go.sh (runs `rerun.sh <job> <hours>`) and 说明.txt.
Completed runs are kept by the launcher (COMPLETED.json); only unfinished runs start again.
"""
import argparse
import io
from pathlib import Path
import re
import tarfile
import time

HERE = Path(__file__).resolve().parent
NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')

GO = """#!/usr/bin/env bash
# 把 rerun.sh 放进 ~/{KIT}/，然后重跑 {JOB}（时间上限 {HOURS} 小时）。
set -uo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
KIT="$HOME/{KIT}"
if [ ! -f "$KIT/common.sh" ] || [ ! -f "$KIT/plan.txt" ]; then
  echo "错误：找不到 $KIT（应该是之前解压的一键运行套件）" >&2
  exit 2
fi
cp -f "$HERE/rerun.sh" "$KIT/rerun.sh" && chmod +x "$KIT/rerun.sh"
exec bash "$KIT/rerun.sh" {JOB} {HOURS}
"""

STEPS = """{NAME}：补跑说明

{NOTE}

一、上传（在实验室电脑上）
1. 在 PowerShell 里把压缩包传到服务器的家目录：
   scp <压缩包所在目录>\\{NAME}.tar.gz labserver:~/
2. 登录服务器：ssh labserver

二、开始（在服务器上）
3. cd ~ && tar xzf {NAME}.tar.gz && bash ~/{NAME}/go.sh
   屏幕会问"确定重跑吗"，输入 yes。看到"已开始"就可以断开 ssh。

三、观察
4. bash ~/{KIT}/status.sh
   "总体"那一行显示"全部完成"就告诉 Claude。预计用时：{ESTIMATE}

四、结束后
5. 新的结果包同样在 ~/{KIT}/exports/ 里。下载命令和上次一样（在实验室电脑的 PowerShell 里）：
   scp "labserver:~/{KIT}/exports/*.tar.gz" D:\\j017_results\\
   把文件名里时间最新的那个发给 Claude。
"""


def add(tar, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = mode
    info.mtime = int(time.time())
    tar.addfile(info, io.BytesIO(data))


def build(name, kit, job, hours, note, estimate, out_dir):
    for x in (name, kit, job):
        if not NAME_RE.match(x):
            raise SystemExit('bad name: %s' % x)
    hours = '%g' % float(hours)
    fill = dict(NAME=name, KIT=kit, JOB=job, HOURS=hours, NOTE=note.strip(), ESTIMATE=estimate.strip())
    go = GO.format(**fill)
    steps = STEPS.format(**fill)
    out = Path(out_dir) / ('%s.tar.gz' % name)
    with tarfile.open(str(out), mode='w:gz') as tar:
        add(tar, '%s/rerun.sh' % name, (HERE / 'rerun.sh').read_bytes().replace(b'\r\n', b'\n'), 0o755)
        add(tar, '%s/go.sh' % name, go.encode('utf-8'), 0o755)
        add(tar, '%s/说明.txt' % name, steps.replace('\n', '\r\n').encode('utf-8'))
    return out, steps


def main():
    ap = argparse.ArgumentParser()
    for k in ('--name', '--kit', '--job', '--hours'):
        ap.add_argument(k, required=True)
    ap.add_argument('--note', default='')
    ap.add_argument('--estimate', default='')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    out, steps = build(a.name, a.kit, a.job, a.hours, a.note, a.estimate, a.out)
    print(steps)
    print(out)


if __name__ == '__main__':
    main()
