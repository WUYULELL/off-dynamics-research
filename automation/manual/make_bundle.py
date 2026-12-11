"""Build a bundle for running jobs by hand when the relay cannot reach GitHub (see automation/manual/README_ZH.md).

    python automation/manual/make_bundle.py --name j017_bundle_20261211 \
        --pack j017b_otdf6_s3129 j017b_walkg20_hoplegm_s3129 ... --register j017b_hopfootm_walkthih_s3129 \
        --order "..." --out /tmp

--pack      jobs/<ID>/code is packed into jobs/<ID>.tar.gz exactly like relay.py's pack() (entries under code/,
            CRLF -> LF for text files, mode 755 for *.sh), so the server's auto_runner.sh extract accepts it.
--register  jobs that are already on the server (started by the relay); they are only listed in jobs.txt.
The bundle (<out>/<name>.tar.gz, one top folder <name>/) holds labrun.sh, auto_runner.sh (the repository copy),
jobs.txt ("<ID> <max_hours> <conda_env>" per line), jobs/ and 步骤说明.txt (from BUNDLE_STEPS_ZH.txt).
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
TEXT_EXT = {'.sh', '.py', '.json', '.md', '.yaml', '.yml', '.txt', '.cfg', '.ini', '.csv'}   # as relay.py
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')                                       # as auto_runner.sh


def pack_code(code_dir):
    buf = io.BytesIO()
    now = int(time.time())
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for root, dirs, files in os.walk(str(code_dir)):
            dirs[:] = sorted(x for x in dirs if x not in ('__pycache__', '.git'))
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, str(code_dir)).replace('\\', '/')
                with open(full, 'rb') as f:
                    data = f.read()
                if os.path.splitext(fn)[1].lower() in TEXT_EXT:
                    data = data.replace(b'\r\n', b'\n')
                info = tarfile.TarInfo('code/' + rel)
                info.size = len(data)
                info.mode = 0o755 if fn.endswith('.sh') else 0o644
                info.mtime = now
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def add_bytes(tar, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = mode
    info.mtime = int(time.time())
    tar.addfile(info, io.BytesIO(data))


def job_line(jid):
    job = json.loads((REPO / 'jobs' / jid / 'job.json').read_text(encoding='utf-8'))
    hours = float(job['max_hours'])
    return '%s %s %s' % (jid, ('%g' % hours), job.get('conda_env', 'offdynamics38')), job


def build(name, pack, register, order, out_dir):
    for jid in pack + register:
        if not ID_RE.match(jid):
            raise SystemExit('bad job id: %s' % jid)
        if not (REPO / 'jobs' / jid / 'job.json').is_file():
            raise SystemExit('jobs/%s/job.json is missing' % jid)
    if not ID_RE.match(name):
        raise SystemExit('bad bundle name: %s' % name)
    lines, listing = [], []
    for jid in register + pack:
        line, job = job_line(jid)
        lines.append(line)
        listing.append('  %-34s %s小时  %s' % (jid, line.split()[1], '已在服务器上（relay 启动过）' if jid in register
                                                else '本包内'))
    steps = (HERE / 'BUNDLE_STEPS_ZH.txt').read_text(encoding='utf-8')
    steps = steps.replace('{BUNDLE}', name).replace('{JOBS}', '\n'.join(listing)).replace('{ORDER}', order.strip())
    out = Path(out_dir) / ('%s.tar.gz' % name)
    with tarfile.open(str(out), mode='w:gz') as tar:
        add_bytes(tar, '%s/labrun.sh' % name, (HERE / 'labrun.sh').read_bytes().replace(b'\r\n', b'\n'), 0o755)
        add_bytes(tar, '%s/auto_runner.sh' % name,
                  (REPO / 'automation/server/auto_runner.sh').read_bytes().replace(b'\r\n', b'\n'), 0o755)
        add_bytes(tar, '%s/jobs.txt' % name, ('\n'.join(lines) + '\n').encode('utf-8'))
        add_bytes(tar, '%s/步骤说明.txt' % name, steps.replace('\n', '\r\n').encode('utf-8'))   # readable in Notepad
        for jid in pack:
            add_bytes(tar, '%s/jobs/%s.tar.gz' % (name, jid), pack_code(REPO / 'jobs' / jid / 'code'))
    return out, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--pack', nargs='*', default=[])
    ap.add_argument('--register', nargs='*', default=[])
    ap.add_argument('--order', default='', help='text for {ORDER} in the instructions (which jobs to start first)')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    out, _ = build(a.name, a.pack, a.register, a.order, a.out)
    print(out, '%.1f KB' % (out.stat().st_size / 1024.0))


if __name__ == '__main__':
    main()
