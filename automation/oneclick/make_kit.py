"""Build a one-click kit (see automation/oneclick/README_ZH.md): the user uploads it, runs start.sh once, watches
status.sh, and the results are packed automatically when everything has finished.

    python automation/oneclick/make_kit.py --name j017_run_20261211 --out /tmp \
        --gate j017_comboa_smoke --main j017b_otdf6_s3129 ... \
        --reuse j017b_hopfootm_walkthih_s3129=~/auto_jobs/j017b_hopfootm_walkthih_s3129 \
        --plan-text "..." --estimate "..." [--max-gpus 3]

Each job's code/ is copied from <jobs-dir>/<ID>/code (jobs/ or staging/) (CRLF -> LF for text files, mode 755 for *.sh); max_hours and
conda_env come from jobs/<ID>/job.json. plan.txt lines: <phase> <ID> <hours> <env> [<reuse path>], with phase gate
(must pass before anything else starts), main, or reuse (old result used when it finished cleanly, else run as main).
"""
import argparse
import io
import json
import os
from pathlib import Path
import re
import tarfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEXT_EXT = {'.sh', '.py', '.json', '.md', '.yaml', '.yml', '.txt', '.cfg', '.ini', '.csv'}
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
SCRIPTS = ['common.sh', 'scheduler.sh', 'start.sh', 'status.sh', 'stop.sh', 'export.sh', 'rerun.sh']


def add(tar, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = mode
    info.mtime = int(time.time())
    tar.addfile(info, io.BytesIO(data))


def add_dir_files(tar, src, prefix):
    for root, dirs, files in os.walk(str(src)):
        dirs[:] = sorted(x for x in dirs if x not in ('__pycache__', '.git'))
        for fn in sorted(files):
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, str(src)).replace('\\', '/')
            with open(full, 'rb') as f:
                data = f.read()
            if os.path.splitext(fn)[1].lower() in TEXT_EXT:
                data = data.replace(b'\r\n', b'\n')
            add(tar, prefix + rel, data, 0o755 if fn.endswith('.sh') else 0o644)


def job_info(jid, jobs_dir='jobs'):
    if not ID_RE.match(jid):
        raise SystemExit('bad job id: %s' % jid)
    p = REPO / jobs_dir / jid / 'job.json'
    if not p.is_file() or not (REPO / jobs_dir / jid / 'code' / 'run.sh').is_file():
        raise SystemExit('%s/%s is incomplete' % (jobs_dir, jid))
    job = json.loads(p.read_text(encoding='utf-8'))
    return '%g' % float(job['max_hours']), job.get('conda_env', 'offdynamics38')


def build(name, gate, main, reuse, plan_text, estimate, out_dir, max_gpus=None, jobs_dir='jobs'):
    if not ID_RE.match(name) or '.' in name:
        raise SystemExit('bad kit name: %s' % name)
    rows = []
    for phase, ids in (('gate', gate), ('main', main)):
        for jid in ids:
            hours, env = job_info(jid, jobs_dir)
            rows.append('%-6s %-34s %-5s %s' % (phase, jid, hours, env))
    for spec in reuse:
        jid, path = spec.split('=', 1)
        hours, env = job_info(jid, jobs_dir)
        if ' ' in path:
            raise SystemExit('reuse path must not contain spaces: %s' % path)
        rows.append('%-6s %-34s %-5s %-14s %s' % ('reuse', jid, hours, env, path))
    plan = ('# 阶段  任务名  上限(小时)  conda 环境  [沿用旧结果的目录]\n'
            '# gate = 先跑并且要通过；main = 正式任务；reuse = 旧结果正常跑完就沿用，否则当作 main 重跑\n'
            + '\n'.join(rows) + '\n')
    config = (HERE / 'config.txt').read_text(encoding='utf-8')
    if max_gpus is not None:
        config = re.sub(r'(?m)^MAX_GPUS=\d+', 'MAX_GPUS=%d' % int(max_gpus), config)
    cfg = dict(re.findall(r'(?m)^([A-Z_]+)=([^\s#]*)', config))
    steps = (HERE / 'KIT_STEPS_ZH.txt').read_text(encoding='utf-8')
    for k, v in (('{NAME}', name), ('{PLAN}', plan_text.rstrip('\n')), ('{ESTIMATE}', estimate),
                 ('{MAX_GPUS}', cfg['MAX_GPUS']), ('{UTIL}', cfg['UTIL_MAX']), ('{MEM}', cfg['MEM_MAX'])):
        steps = steps.replace(k, v)
    if re.search(r'\{[A-Z_]+\}', steps):
        raise SystemExit('unfilled placeholder in the instructions')
    out = Path(out_dir) / ('%s.tar.gz' % name)
    with tarfile.open(str(out), mode='w:gz') as tar:
        for s in SCRIPTS:
            add(tar, '%s/%s' % (name, s), (HERE / s).read_bytes().replace(b'\r\n', b'\n'), 0o755)
        add(tar, '%s/config.txt' % name, config.encode('utf-8'))
        add(tar, '%s/plan.txt' % name, plan.encode('utf-8'))
        add(tar, '%s/步骤说明.txt' % name, steps.replace('\n', '\r\n').encode('utf-8'))
        for jid in list(gate) + list(main) + [r.split('=', 1)[0] for r in reuse]:
            add_dir_files(tar, REPO / jobs_dir / jid / 'code', '%s/jobs/%s/code/' % (name, jid))
            add(tar, '%s/jobs/%s/job.json' % (name, jid), (REPO / jobs_dir / jid / 'job.json').read_bytes())
    return out, plan, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--gate', nargs='*', default=[])
    ap.add_argument('--main', nargs='*', default=[])
    ap.add_argument('--reuse', nargs='*', default=[], help='ID=PATH (PATH may start with ~/)')
    ap.add_argument('--plan-text', default='', help='lines for {PLAN} in the instructions')
    ap.add_argument('--estimate', default='', help='text for {ESTIMATE}')
    ap.add_argument('--max-gpus', type=int)
    ap.add_argument('--jobs-dir', default='jobs', help='repository folder that holds the job folders (jobs or staging)')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    out, plan, _ = build(a.name, a.gate, a.main, a.reuse, a.plan_text, a.estimate, a.out, a.max_gpus, a.jobs_dir)
    print(plan)
    print(out, '%.1f KB' % (out.stat().st_size / 1024.0))


if __name__ == '__main__':
    main()
