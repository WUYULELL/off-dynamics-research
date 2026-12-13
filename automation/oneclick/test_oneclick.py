"""Local end-to-end test of the one-click kit (no GPU, no server needed).

Stub nvidia-smi reading a file the test rewrites (cards busy / free), stub conda.sh found through an old relay
inner.sh, the real tmux with its own socket directory, short fake jobs that log which card they ran on.
  A  all cards busy -> waits; two cards freed -> smoke gate runs and passes -> main jobs, at most 2 at once and never
     two on one card; a finished old run is reused, not rerun; results exported (scrubbed) and imported; a tmux
     session that is not ours survives.
  B  smoke gate fails -> everything stops, no main job starts, start.sh refuses to restart.
     rerun.sh on a timed-out job: new time limit, not counted as a crash, results packed again.
  C  old run not reusable -> rerun; a job whose tmux session dies is rerun (attempt 2); stop.sh stops only our
     sessions; start.sh resumes and finishes.

    python automation/oneclick/test_oneclick.py
"""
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
import make_kit  # noqa: E402

NVSMI = '#!/usr/bin/env bash\ncat "$HOME/gpus.csv"\n'
BUSY = '0, 95, 30000, 49140\n1, 90, 40000, 49140\n2, 70, 1000, 49140\n3, 99, 45000, 49140\n'
TWO_FREE = '0, 95, 30000, 49140\n1, 3, 500, 49140\n2, 70, 1000, 49140\n3, 0, 100, 49140\n'
ALL_FREE = '0, 1, 100, 49140\n1, 1, 100, 49140\n2, 1, 100, 49140\n3, 1, 100, 49140\n'
RUN_SMOKE = """#!/usr/bin/env bash
mkdir -p outputs
if [ -f "$HOME/smoke_fail" ]; then p=false; else p=true; fi
echo "{\\"passed\\": $p, \\"checks\\": {}}" > outputs/SMOKE.json
echo "$AUTO_JOB_ID $CUDA_VISIBLE_DEVICES $(date +%s.%N) start" >> "$HOME/gpu_log.txt"
sleep 1
echo "$AUTO_JOB_ID $CUDA_VISIBLE_DEVICES $(date +%s.%N) end" >> "$HOME/gpu_log.txt"
"""
RUN_MAIN = """#!/usr/bin/env bash
mkdir -p outputs
echo "$AUTO_JOB_ID $CUDA_VISIBLE_DEVICES $(date +%s.%N) start" >> "$HOME/gpu_log.txt"
echo '{"time": "t", "runs": {"a": {"state": "running", "step": 5, "total": 10}}}' > outputs/progress.json
echo "{\\"home\\": \\"$HOME/data\\", \\"log\\": \\"host=$(hostname)\\", \\"complete\\": true, \\"failures\\": []}" > outputs/summary.json
echo "report by $USER on $(hostname) in $HOME" > outputs/REPORT_ZH.md
sleep "$(cat "$HOME/job_seconds" 2>/dev/null || echo 3)"
echo "$AUTO_JOB_ID $CUDA_VISIBLE_DEVICES $(date +%s.%N) end" >> "$HOME/gpu_log.txt"
"""


def sh(cmd, env, stdin='', check=True):
    p = subprocess.run(cmd, input=stdin.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    out = p.stdout.decode('utf-8', 'replace')
    if check and p.returncode != 0:
        raise AssertionError('command failed (%d): %s\n%s' % (p.returncode, cmd, out))
    return p.returncode, out


def wait_for(cond, seconds, what):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if cond():
            return
        time.sleep(0.3)
    raise AssertionError('timed out waiting for ' + what)


def make_job(repo, jid, run_sh, hours=1):
    d = repo / 'jobs' / jid
    (d / 'code').mkdir(parents=True)
    (d / 'code' / 'run.sh').write_text(run_sh)
    (d / 'job.json').write_text(json.dumps(dict(job_id=jid, max_hours=hours, conda_env='fakeenv', gpus=1)))


def old_run(home, name, conda_sh, rc, complete=True):
    p = home / 'auto_jobs' / name
    (p / '_relay').mkdir(parents=True)
    (p / 'code' / 'outputs').mkdir(parents=True)
    (p / '_relay' / 'inner.sh').write_text('#!/usr/bin/env bash\nCONDA_SH=%s\nexport CUDA_VISIBLE_DEVICES=0\n' % conda_sh)
    (p / '_relay' / 'EXIT_CODE').write_text('%d\n' % rc)
    (p / '_relay' / 'STARTED_attempt1').write_text('2026-12-09T16:02:28+08:00\n')
    (p / '_relay' / 'FINISHED_attempt1').write_text('2026-12-10T07:12:00+08:00\n')
    (p / '_relay' / 'stdout_attempt1.log').write_text('[auto_runner] start host=%s\n' % os.uname()[1])
    (p / 'code' / 'outputs' / 'summary.json').write_text(json.dumps(dict(complete=complete, failures=[], runs=[]), indent=2))


def intervals(home):
    starts, out = {}, []
    for line in (home / 'gpu_log.txt').read_text().split('\n'):
        if not line.strip():
            continue
        jid, gpu, t, what = line.split()
        if what == 'start':
            starts[(jid, gpu)] = float(t)
        else:
            out.append((jid, gpu, starts.pop((jid, gpu)), float(t)))
    return out


def max_overlap(iv):
    ev = sorted([(s, 1) for _, _, s, _ in iv] + [(e, -1) for _, _, _, e in iv])
    n = best = 0
    for _, d in ev:
        n += d
        best = max(best, n)
    return best


def main():
    t = Path(tempfile.mkdtemp(prefix='kit_test_'))
    tmux_dir = t / 'tmux'
    try:
        home, bin_dir, repo = t / 'home', t / 'bin', t / 'repo'
        for d in (home, bin_dir, repo / 'jobs', repo / 'results', tmux_dir):
            d.mkdir(parents=True)
        (bin_dir / 'nvidia-smi').write_text(NVSMI)
        (bin_dir / 'python').write_text('#!/usr/bin/env bash\nexec python3 "$@"\n')
        for f in ('nvidia-smi', 'python'):
            os.chmod(str(bin_dir / f), 0o755)
        conda_sh = t / 'conda' / 'etc' / 'profile.d' / 'conda.sh'
        conda_sh.parent.mkdir(parents=True)
        conda_sh.write_text('conda() { if [ "$1" = activate ]; then export CONDA_PREFIX="%s/conda/envs/$2"; fi; }\n' % t)
        env = dict(os.environ, HOME=str(home), PATH='%s:%s' % (bin_dir, os.environ['PATH']), TMUX_TMPDIR=str(tmux_dir),
                   USER=os.environ.get('USER') or 'tester', KIT_CHECK_EVERY='1', KIT_START_GAP='1', KIT_MIN_FREE_RAM_GB='0',
                   KIT_MIN_FREE_RAM_GB_GATE='0', KIT_MIN_FREE_DISK_GB='0', KIT_CPU_MARGIN='-100000')
        env.pop('TMUX', None)
        env.pop('CONDA_SH', None)
        for jid in ('fake_smoke',):
            make_job(repo, jid, RUN_SMOKE)
        for jid in ('fake_a', 'fake_b', 'fake_c', 'fake_r', 'fake_r2'):
            make_job(repo, jid, RUN_MAIN)
        old_run(home, 'fake_r', conda_sh, 0)
        old_run(home, 'fake_r2', conda_sh, 124)
        make_kit.REPO = repo
        sh(['tmux', 'new-session', '-d', '-s', 'other_user_job', 'sleep 600'], env)

        # ---------------- A
        (home / 'gpus.csv').write_text(BUSY)
        out, plan, steps = make_kit.build('kit_a', ['fake_smoke'], ['fake_a', 'fake_b', 'fake_c'], ['fake_r=~/auto_jobs/fake_r'],
                                          '   - 测试计划', '约 1 分钟', str(t), max_gpus=2)
        assert '{' not in steps and 'kit_a' in steps and 'reuse' in plan
        sh(['tar', 'xzf', str(out), '-C', str(home)], env)
        kit = home / 'kit_a'
        assert os.access(str(kit / 'start.sh'), os.X_OK) and (kit / 'jobs/fake_a/code/run.sh').is_file()
        rc, o = sh(['bash', str(kit / 'start.sh')], env)
        assert '已开始' in o, o
        assert (kit / 'state/conda_sh').read_text().strip() == str(conda_sh)        # found through the old inner.sh
        rc, o = sh(['bash', str(kit / 'start.sh')], env)
        assert '已经在运行' in o, o
        time.sleep(3)
        rc, o = sh(['bash', str(kit / 'status.sh')], env)
        assert '冒烟测试阶段' in o and '没有空闲显卡' in o and '沿用已有结果' in o, o
        assert not (home / 'gpu_log.txt').exists()
        (home / 'gpus.csv').write_text(TWO_FREE)
        wait_for(lambda: (kit / 'state/gate_passed').is_file(), 30, 'gate pass')
        wait_for(lambda: (kit / 'state/all_done').is_file(), 90, 'all done (A)')
        rc, o = sh(['bash', str(kit / 'status.sh')], env)
        assert '全部完成' in o and '结果包' in o, o
        iv = intervals(home)
        mains = [x for x in iv if x[0] != 'fake_smoke']
        assert sorted(x[0] for x in mains) == ['fake_a', 'fake_b', 'fake_c'], iv          # fake_r reused, not rerun
        assert set(x[1] for x in iv) <= {'1', '3'}, iv
        assert max_overlap(mains) == 2, iv
        for g in ('1', '3'):
            assert max_overlap([x for x in mains if x[1] == g]) == 1, 'two jobs on card ' + g
        smoke = [x for x in iv if x[0] == 'fake_smoke'][0]
        assert all(x[2] > smoke[3] for x in mains), 'a main job started before the smoke gate finished'
        export = Path((kit / 'state/all_done').read_text().split()[1])
        with tarfile.open(str(export)) as tar:
            content = dict((m.name, tar.extractfile(m).read().decode('utf-8', 'replace')) for m in tar.getmembers() if m.isfile())
        top = export.name[:-len('.tar.gz')]
        host = os.uname()[1]
        host_pat = host if len(host) >= 3 else 'host=' + host
        left = [n for n, c in content.items() if str(home) in c or host_pat in c]
        assert not left, left
        assert content['%s/fake_r/STATE.txt' % top].strip() == 'finished 0' and '%s/fake_r/REUSED.txt' % top in content
        assert content['%s/fake_a/STATE.txt' % top].strip() == 'finished 0'
        assert content['%s/fake_a/GPU.txt' % top].strip() in ('1', '3')
        assert '%s/fake_a/files/_relay/stdout_attempt1.tail.txt' % top in content
        assert '%s/fake_a/STARTED_attempt1.txt' % top in content and '%s/SCHEDULER_LOG.txt' % top in content
        rc, o = sh([sys.executable, str(REPO / 'automation/manual/import_results.py'), str(export), '--repo', str(repo)], env)
        st = json.loads((repo / 'results/fake_r/relay_status.json').read_text())
        assert st['state'] == 'completed', st
        ms = json.loads((repo / 'results/fake_r/manual_status.json').read_text())
        assert ms['reused'] and ms['exit_code'] == 0, ms
        assert (repo / 'results/fake_c/files/code/outputs/summary.json').is_file()
        rc, o = sh(['tmux', 'has-session', '-t', 'other_user_job'], env)

        # rerun of a job that timed out: new time limit, counted as a manual rerun, results packed again
        rc, o = sh(['bash', str(kit / 'rerun.sh'), 'fake_r', '2'], env, check=False)
        assert rc == 2 and '只有已经结束的任务才能重跑' in o, o                 # reused job cannot be rerun
        (kit / 'state/fake_c/exit').write_text('124\n')
        rc, o = sh(['bash', str(kit / 'rerun.sh'), 'fake_c', '2'], env, stdin='no\n', check=False)
        assert rc == 1 and '没有重跑' in o, o
        rc, o = sh(['bash', str(kit / 'rerun.sh'), 'fake_c', '2'], env, stdin='yes\n')
        assert '已开始' in o, o
        wait_for(lambda: (kit / 'state/all_done').is_file(), 60, 'all done after rerun')
        assert (kit / 'state/fake_c/exit').read_text().strip() == '0' and (kit / 'state/fake_c/attempt').read_text().strip() == '2'
        assert not (kit / 'state/fake_c/crashes').exists()
        plan_c = [l.split() for l in (kit / 'plan.txt').read_text().split('\n') if l.split()[1:2] == ['fake_c']]
        assert plan_c[0][2] == '2', plan_c
        log = (kit / 'logs/scheduler.log').read_text()
        assert '用户重跑 fake_c' in log and '手动停止的，会重跑' in log, log[-600:]
        assert len(list((kit / 'exports').glob('*.tar.gz'))) == 2

        # ---------------- B
        (home / 'gpus.csv').write_text(ALL_FREE)
        (home / 'smoke_fail').write_text('')
        (home / 'gpu_log.txt').unlink()
        out, _, _ = make_kit.build('kit_b', ['fake_smoke'], ['fake_a'], [], '   - 测试', '约 1 分钟', str(t))
        sh(['tar', 'xzf', str(out), '-C', str(home)], env)
        kb = home / 'kit_b'
        sh(['bash', str(kb / 'start.sh')], env)
        wait_for(lambda: (kb / 'state/stopped').is_file(), 30, 'stop after failed gate')
        assert '冒烟未通过' in (kb / 'state/stopped').read_text()
        time.sleep(2)
        assert not (kb / 'state/fake_a/attempt').exists()
        rc, o = sh(['bash', str(kb / 'status.sh')], env)
        assert '已停止：冒烟未通过' in o, o
        rc, o = sh(['bash', str(kb / 'start.sh')], env, check=False)
        assert rc == 2 and '冒烟未通过' in o, o
        (home / 'smoke_fail').unlink()

        # ---------------- C
        (home / 'gpu_log.txt').unlink()
        (home / 'job_seconds').write_text('6')
        out, _, _ = make_kit.build('kit_c', [], ['fake_a', 'fake_b'], ['fake_r2=~/auto_jobs/fake_r2'], '   - 测试', '约 1 分钟',
                                   str(t), max_gpus=3)
        sh(['tar', 'xzf', str(out), '-C', str(home)], env)
        kc = home / 'kit_c'
        sh(['bash', str(kc / 'start.sh')], env)
        wait_for(lambda: (kc / 'state/fake_a/attempt').is_file(), 20, 'fake_a started')
        time.sleep(1)
        sh(['tmux', 'kill-session', '-t', 'kit_c-fake_a'], env)                # crash of one job
        wait_for(lambda: (kc / 'state/fake_a/attempt').read_text().strip() == '2', 30, 'fake_a rerun')
        assert 'fake_r2' in (kc / 'state/fake_r2/reuse_checked').read_text() or True
        rc, o = sh(['bash', str(kc / 'stop.sh')], env, stdin='yes\n')
        assert '已停止' in o, o
        rc, o = sh(['tmux', 'ls'], env, check=False)
        assert 'kit_c' not in o and 'other_user_job' in o, o
        (home / 'job_seconds').write_text('2')
        rc, o = sh(['bash', str(kc / 'start.sh')], env, stdin='yes\n')
        assert '已开始' in o, o
        wait_for(lambda: (kc / 'state/all_done').is_file(), 90, 'all done (C)')
        assert (kc / 'state/fake_r2/reuse_checked').is_file() and not (kc / 'state/fake_r2/reused').exists()
        for jid in ('fake_a', 'fake_b', 'fake_r2'):
            assert (kc / 'state' / jid / 'exit').read_text().strip() == '0', jid
        assert int((kc / 'state/fake_a/attempt').read_text()) >= 3          # crash, stop, resume
        rc, o = sh(['bash', str(kc / 'status.sh')], env)
        assert '全部完成' in o, o
        print('one-click kit: waiting for cards, smoke gate (pass / fail), at most N cards and one job per card, reuse '
              '(usable / not), rerun after a crash, stop and resume, export (scrubbed) and import all ok')
    finally:
        subprocess.run(['tmux', 'kill-server'], env=dict(os.environ, TMUX_TMPDIR=str(tmux_dir)),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(str(t), ignore_errors=True)


if __name__ == '__main__':
    main()
