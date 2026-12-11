"""Local end-to-end test of the manual transfer tools (no GPU, no server needed).

A temporary HOME, a stub nvidia-smi (cards 0 and 2 busy, 1 and 3 free), a fake conda.sh, the real tmux (own socket
directory) and the real automation/server/auto_runner.sh. Fake jobs: one that succeeds (and prints the home path,
host name, user name and IPs, which must be scrubbed), one that fails, one that keeps running, and one already left on
the "server" by the relay. Steps: make_bundle -> setup -> status -> start (free card; busy card answered yes / no;
failing job) -> status -> collect -> stop -> import_results (written, privacy scan, relay_status update).

    python automation/manual/test_manual.py
"""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import make_bundle  # noqa: E402

NVSMI = """#!/usr/bin/env bash
echo "0, 95, 30000, 49140"
echo "1, 3, 500, 49140"
echo "2, 70, 1000, 49140"
echo "3, 0, 100, 49140"
"""
RUN_OK = """#!/usr/bin/env bash
set -e
: "${CONDA_PREFIX:?conda environment not activated}"
mkdir -p outputs
ips="$(hostname -I 2>/dev/null || true)"
echo "{\\"home\\": \\"$HOME/x\\", \\"note\\": \\"host=$(hostname)\\", \\"ips\\": \\"$ips\\"}" > outputs/summary.json
echo "user $USER ran this on $(hostname) from $HOME, ips $ips" > outputs/REPORT_ZH.md
echo '{"time": "t", "runs": {"a": {"state": "completed"}, "b": {"state": "running", "step": 50, "total": 100}}}' > outputs/progress.json
echo "[fake] ok on $CUDA_VISIBLE_DEVICES"
sleep 3
"""
RUN_FAIL = """#!/usr/bin/env bash
echo "[fake] failing"; exit 3
"""
RUN_LONG = """#!/usr/bin/env bash
mkdir -p outputs; echo '{"time": "t", "runs": {"a": {"state": "running", "step": 10, "total": 100}}}' > outputs/progress.json
sleep 600
"""


def sh(cmd, env, stdin='', check=True, cwd=None):
    p = subprocess.run(cmd, input=stdin.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                       shell=isinstance(cmd, str))
    out = p.stdout.decode('utf-8', 'replace')
    if check and p.returncode != 0:
        raise AssertionError('command failed (%d): %s\n%s' % (p.returncode, cmd, out))
    return p.returncode, out


def make_job(repo, jid, run_sh, hours=1):
    d = repo / 'jobs' / jid
    (d / 'code').mkdir(parents=True)
    (d / 'code' / 'run.sh').write_text(run_sh)
    (d / 'code' / 'config.json').write_text('{"x": 1}\r\n')        # CRLF must come out as LF
    (d / 'job.json').write_text(json.dumps(dict(job_id=jid, max_hours=hours, conda_env='fakeenv', gpus=1)))


def main():
    t = Path(tempfile.mkdtemp(prefix='labrun_test_'))
    try:
        home, bin_dir, repo = t / 'home', t / 'bin', t / 'repo'
        for d in (home, bin_dir, repo / 'jobs', repo / 'results', repo / 'automation/server', t / 'tmux'):
            d.mkdir(parents=True)
        shutil.copy(str(REPO / 'automation/server/auto_runner.sh'), str(repo / 'automation/server/auto_runner.sh'))
        (bin_dir / 'nvidia-smi').write_text(NVSMI)
        os.chmod(str(bin_dir / 'nvidia-smi'), 0o755)
        conda_sh = t / 'conda' / 'etc' / 'profile.d' / 'conda.sh'
        conda_sh.parent.mkdir(parents=True)
        conda_sh.write_text('conda() { if [ "$1" = activate ]; then export CONDA_PREFIX="%s/conda/envs/$2"; fi; }\n' % t)
        env = dict(os.environ, HOME=str(home), PATH='%s:%s' % (bin_dir, os.environ['PATH']), TMUX_TMPDIR=str(t / 'tmux'),
                   LABRUN_CHECK_SECONDS='2', USER=os.environ.get('USER') or 'tester')
        env.pop('TMUX', None)

        # jobs: three in the bundle, one already on the server (left by the relay, finished, with a conda.sh path)
        make_job(repo, 'fake_ok', RUN_OK)
        make_job(repo, 'fake_fail', RUN_FAIL)
        make_job(repo, 'fake_long', RUN_LONG)
        make_job(repo, 'fake_relay', RUN_OK, hours=23)
        srv = home / 'auto_jobs' / 'fake_relay'
        shutil.copytree(str(repo / 'jobs/fake_relay/code'), str(srv / 'code'))
        (srv / '_relay').mkdir()
        (srv / '_relay' / 'inner.sh').write_text('#!/usr/bin/env bash\nJ=%s\nCONDA_SH=%s\nexport CUDA_VISIBLE_DEVICES=2\n' % (srv, conda_sh))
        (srv / '_relay' / 'STARTED_attempt1').write_text('2026-12-09T16:02:28+08:00\n')
        (srv / '_relay' / 'FINISHED_attempt1').write_text('2026-12-10T07:12:00+08:00\n')
        (srv / '_relay' / 'EXIT_CODE').write_text('0\n')
        (srv / 'code' / 'outputs').mkdir()
        (srv / 'code' / 'outputs' / 'summary.json').write_text('{"runs": [], "where": "%s/data"}' % home)
        (srv / '_relay' / 'stdout_attempt1.log').write_text('[auto_runner] start host=%s\n' % os.uname()[1])

        make_bundle.REPO = repo
        out, steps = make_bundle.build('tbundle_1', ['fake_ok', 'fake_fail', 'fake_long'], ['fake_relay'],
                                       '   先 fake_ok', str(t))
        assert '{' not in steps and 'tbundle_1' in steps and 'fake_relay' in steps
        with tarfile.open(str(out)) as tar:
            names = tar.getnames()
            inner = tar.extractfile('tbundle_1/jobs/fake_ok.tar.gz').read()
            jobs_txt = tar.extractfile('tbundle_1/jobs.txt').read().decode()
        assert 'tbundle_1/labrun.sh' in names and 'tbundle_1/jobs/fake_relay.tar.gz' not in names
        assert jobs_txt.split('\n')[0] == 'fake_relay 23 fakeenv', jobs_txt
        with tarfile.open(fileobj=io.BytesIO(inner)) as tar:
            m = tar.getmember('code/run.sh')
            assert m.mode == 0o755 and tar.extractfile('code/config.json').read() == b'{"x": 1}\n'
        sh(['tar', 'xzf', str(out), '-C', str(home)], env)

        rc, o = sh(['bash', str(home / 'tbundle_1/labrun.sh'), 'setup'], env)
        assert 'fake_ok：解包 OK' in o and 'fake_relay：服务器上已有' in o, o
        assert (home / 'auto_jobs/_manual/labrun.sh').is_file() and (home / 'auto_jobs/fake_ok/code/run.sh').is_file()
        rc, o = sh(['bash', str(home / 'tbundle_1/labrun.sh'), 'setup'], env)          # second time: nothing re-extracted
        assert 'fake_ok：服务器上已有' in o and o.count('\n') > 3, o
        assert len((home / 'auto_jobs/_manual/jobs.txt').read_text().split('\n')) == 5      # 4 ids + final newline
        L = str(home / 'auto_jobs/_manual/labrun.sh')

        rc, o = sh(['bash', L, 'status'], env)
        assert '卡 1' in o and '可用' in o and 'fake_relay' in o and '已结束，正常' in o and '未启动' in o, o

        rc, o = sh(['bash', L, 'start', 'fake_ok', '1'], env)                  # free card: no question
        assert '已启动 fake_ok' in o and 'auto_fake_ok' in o, o
        rc, o = sh(['bash', L, 'start', 'fake_long', '0'], env, stdin='no\n', check=False)    # busy card, answer no
        assert rc == 1 and '没有启动' in o, o
        rc, o = sh(['bash', L, 'start', 'fake_long', '0'], env, stdin='yes\n')                # busy card, answer yes
        assert '已启动 fake_long' in o and '仍在运行' in o, o
        rc, o = sh(['bash', L, 'start', 'fake_long', '1'], env, check=False)
        assert rc == 2 and '已经在运行' in o, o
        rc, o = sh(['bash', L, 'start', 'fake_fail', '3'], env)
        assert '任务已经停了（退出码 3）' in o and '[fake] failing' in o, o
        rc, o = sh(['bash', L, 'start', 'fake_relay', '3'], env, check=False)
        assert rc == 2 and '已经跑过' in o, o
        rc, o = sh(['bash', L, 'start', 'nope', '3'], env, check=False)
        assert rc == 2 and '没有登记' in o, o
        for _ in range(30):
            if (home / 'auto_jobs/fake_ok/_relay/EXIT_CODE').is_file():
                break
            time.sleep(0.5)
        rc, o = sh(['bash', L, 'status'], env)
        assert 'fake_long' in o and '运行中：卡 0' in o and '我们的任务： fake_long' in o, o
        assert '已结束，退出码 3' in o and 'run 共 1 个：运行中 1；运行中的平均进度 10%' in o, o
        assert o.count('已结束，正常') == 2, o

        rc, o = sh(['bash', L, 'collect'], env)
        assert '已打包 4 个任务的结果' in o, o
        bundle = sorted(home.glob('labrun_results_*.tar.gz'))[-1]
        with tarfile.open(str(bundle)) as tar:
            content = dict((m.name, tar.extractfile(m).read().decode('utf-8', 'replace')) for m in tar.getmembers() if m.isfile())
        host = os.uname()[1]
        host_pat = host if len(host) >= 3 else 'host=' + host        # labrun.sh masks short host names only after host=
        left = ['%s: %r' % (n, line[:160]) for n, c in content.items() for line in c.split('\n')
                if str(home) in line or host_pat in line]
        assert not left, 'home or host left in the bundle:\n' + '\n'.join(left[:20])
        top = bundle.name[:-len('.tar.gz')]
        assert content['%s/fake_ok/STATE.txt' % top].strip() == 'finished 0'
        assert content['%s/fake_long/STATE.txt' % top].strip() == 'running'
        assert content['%s/fake_relay/GPU.txt' % top].strip() == '2'
        assert '~/x' in content['%s/fake_ok/files/code/outputs/summary.json' % top]
        assert '<USER>' in content['%s/fake_ok/files/code/outputs/REPORT_ZH.md' % top] or len(env['USER']) < 3

        rc, o = sh(['bash', L, 'stop', 'fake_long'], env, stdin='yes\n')
        assert 'KILLED' in o, o

        # import into the temporary repository
        (repo / 'results/fake_relay').mkdir()
        (repo / 'results/fake_relay/relay_status.json').write_text(json.dumps(dict(
            job_id='fake_relay', attempts=1, state='running', history=[{'state': 'running'}])))
        imp = [sys.executable, str(HERE / 'import_results.py'), str(bundle), '--repo', str(repo)]
        rc, o = sh(imp, env)
        assert 'fake_ok' in o and '-> completed' in o and '-> failed' in o and '-> running' in o, o
        st = json.loads((repo / 'results/fake_relay/relay_status.json').read_text())
        assert st['state'] == 'completed' and st['exit_code'] == 0 and len(st['history']) == 2 and st['gpus'] == '2', st
        st = json.loads((repo / 'results/fake_fail/relay_status.json').read_text())
        assert st['state'] == 'failed' and st['exit_code'] == 3, st
        ms = json.loads((repo / 'results/fake_ok/manual_status.json').read_text())
        assert ms['state'] == 'finished' and ms['exit_code'] == 0 and ms['gpu'] == '1' and ms['attempt'] == 1, ms
        assert (repo / 'results/fake_ok/files/code/outputs/summary.json').is_file()
        assert (repo / 'results/fake_ok/files/_relay/stdout_attempt1.tail.txt').is_file()

        # a bundle that still carries a home path and an IP is refused, nothing written
        bad = t / 'labrun_results_20261211_000000.tar.gz'
        with tarfile.open(str(bad), 'w:gz') as tar:
            for name, data in (('labrun_results_20261211_000000/x_job/STATE.txt', b'finished 0'),
                               ('labrun_results_20261211_000000/x_job/files/code/outputs/a.json',
                                b'{"p": "/home/alice/data", "ip": "10.1.2.3"}')):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        rc, o = sh([sys.executable, str(HERE / 'import_results.py'), str(bad), '--repo', str(repo)], env, check=False)
        assert rc == 3 and 'home path' in o and 'IPv4' in o and not (repo / 'results/x_job').exists(), o
        print('manual transfer tools: bundle, setup, status, start (free / busy yes / busy no / failing), collect '
              '(scrubbed), stop, import (statuses, privacy scan) all ok')
    finally:
        subprocess.run(['tmux', 'kill-server'], env=dict(os.environ, TMUX_TMPDIR=str(t / 'tmux')),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(str(t), ignore_errors=True)


if __name__ == '__main__':
    main()
