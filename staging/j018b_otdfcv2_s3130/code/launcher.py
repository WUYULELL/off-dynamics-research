"""Entry of a combo-A job (called by run.sh). Uses only the GPU in CUDA_VISIBLE_DEVICES (set by the relay).

  1. preflight: data files and digests (source / target / OT cost), ODRL-zip extraction into code/data/,
     target environments, torch + CUDA in a subprocess -> outputs/PREFLIGHT.json (stop on failure);
  2. runs: SynthER stage per (task, seed) when a group needs synthetic data, then the training runs; at most
     max_per_gpu processes at once, one launch every launch_gap_seconds, a launch only when its memory estimate is
     at most mem_limit x MemAvailable and the GPU is below 90 % memory; runs that need synthetic data wait for
     their SynthER stage; resumable (finished runs are kept when the relay restarts the job, unfinished run
     directories are moved to runs/_archive/ and the run starts again from step 0 with the same seed);
  3. interruptions (worker killed by a signal, or CUDA out-of-memory) are retried up to external_retry_max times;
     code errors are not retried, the job ends with exit code 1 and the log tail is printed;
  4. summarize.py writes outputs/summary.json, RUNS.csv, CURVES.json, REPORT_ZH.md (and SMOKE.json for the smoke job).
"""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ca_common import CODE, DATA, OUT, RUNS, mem_available_bytes, read_json, rel, scrub, tail, utc, write_json  # noqa: E402

TERMINAL = ('completed', 'failed', 'blocked')


def log(msg):
    print('[launcher %s] %s' % (utc(), scrub(msg)), flush=True)


class Run(object):
    def __init__(self, rid, kind, task, seed, spec, needs=None):
        self.id, self.kind, self.task, self.seed, self.spec, self.needs = rid, kind, task, int(seed), spec, needs
        self.state, self.attempts, self.proc, self.logf = 'pending', 0, None, None
        self.started, self.not_before, self.note = None, 0.0, None

    @property
    def dir(self):
        return RUNS / self.id


def build_runs(cfg, spec):
    import ca_data
    runs = []
    syn_groups = [g for g in cfg['groups'] if g.get('synth')]
    for task_id in cfg['tasks']:
        short = ca_data.task_of(spec, task_id)['short']
        for seed in cfg['seeds']:
            syn_id = None
            if syn_groups:
                syn_id = 'synther__%s__s%d' % (short, seed)
                s = dict(cfg['synther'])
                s.update(npz=str(DATA / ('synth_%s_s%d.npz' % (short, seed))), ckpt=str(DATA / ('synther_%s_s%d.pt' % (short, seed))))
                runs.append(Run(syn_id, 'synther', task_id, seed, s))
            for g in cfg['groups']:
                s = dict(cfg['train'])
                s.update(group=g, seed_origin=cfg['seed_origin'])
                runs.append(Run('%s__%s__s%d' % (g['name'], short, seed), 'train', task_id, seed, s,
                                syn_id if g.get('synth') else None))
    for e in cfg.get('extra_runs', []):
        s = dict(e['train'])
        s.update(group=e['group'], seed_origin=cfg['seed_origin'])
        runs.append(Run(e['id'], 'train', e['task'], e['seed'], s))
    ids = [r.id for r in runs]
    assert len(ids) == len(set(ids)), 'duplicate run ids'
    return runs


# ----------------------------------------------------------------------------- preflight

def preflight(cfg, spec):
    import ca_data
    import ca_env
    from ca_common import sha256_file
    res = dict(time=utc(), job=cfg['job'], checks={}, all_passed=False)
    try:
        out = subprocess.run([sys.executable, '-c', 'import torch, h5py, gym, mujoco_py; '
                              'print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), gym.__version__)'],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, cwd=str(CODE))
        txt = out.stdout.decode('utf-8', 'replace').strip().splitlines()
        res['checks']['imports'] = dict(passed=out.returncode == 0 and txt[-1].split()[1:3] == ['True', '1'],
                                        output=scrub(txt[-1] if txt else ''))
    except Exception as e:
        res['checks']['imports'] = dict(passed=False, output=scrub(repr(e)))
    tasks = cfg.get('preflight_tasks') or cfg['tasks']
    robots = sorted(set(ca_data.task_of(spec, t)['robot'] for t in tasks))
    for robot in robots:
        p = ca_data.source_path(spec, robot)
        ok = p.is_file() and sha256_file(p) == spec['source'][robot]['sha256']
        res['checks']['source_%s' % robot] = dict(passed=bool(ok), file=rel(p))
    for t in tasks:
        task = ca_data.task_of(spec, t)
        c = dict(passed=False)
        try:
            ca_data.prepare_target(spec, task)
            cp = ca_data.cost_path(spec, task)
            assert cp.is_file(), 'OT cost file missing: %s (computed by j013c_adapt_preflight)' % rel(cp)
            assert sha256_file(cp) == task['cost_sha256'], 'OT cost file SHA-256 mismatch'
            _, tar, cost, _, info = ca_data.load_task(spec, task, check_files=False)
            env = ca_env.make_env(spec, task)
            env.seed(0)
            env.reset()
            env.step(env.action_space.sample() * 0.0)
            env.close()
            c.update(passed=True, **info)
        except Exception as e:
            c['error'] = scrub(repr(e))[:500]
        res['checks']['task_%s' % task['short']] = c
    res['all_passed'] = all(v.get('passed') for v in res['checks'].values())
    return res


# ----------------------------------------------------------------------------- scheduling

class Scheduler(object):
    def __init__(self, cfg, runs):
        self.cfg, self.runs = cfg, runs
        self.by_id = dict((r.id, r) for r in runs)
        self.max_procs = int(cfg['max_per_gpu'])
        self.gap = float(cfg['launch_gap_seconds'])
        self.retry_max = int(cfg['external_retry_max'])
        self.last_launch = 0.0
        self.last_status = 0.0
        self.last_progress = 0.0
        self.events = []

    def running(self):
        return [r for r in self.runs if r.state == 'running']

    def event(self, name, r, **kw):
        e = dict(time=utc(), event=name, run=r.id, attempt=r.attempts)
        e.update(kw)
        self.events.append(e)
        write_json(OUT / 'events.json', self.events)

    def archive(self, r, why):
        if r.dir.exists():
            dst = RUNS / '_archive' / ('%s__%s_%d' % (r.id, why, int(time.time())))
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(r.dir), str(dst))
            log('%s: kept the unfinished directory as %s' % (r.id, rel(dst)))

    def resume(self):
        for r in self.runs:
            if (r.dir / 'COMPLETED.json').is_file():
                r.state = 'completed'
                log('%s: already completed (kept)' % r.id)
            elif r.dir.exists():
                self.archive(r, 'restart')

    def mem_ok(self, r):
        avail = mem_available_bytes()
        if avail is None:
            return True
        need = float(self.cfg['mem_estimate_gb'][r.kind]) * (1 << 30)
        return need <= float(self.cfg['mem_limit']) * avail

    def gpu_ok(self):
        dev = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not dev or ',' in dev:
            return True
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits',
                                  '-i', dev], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
            used, total = [float(x) for x in out.stdout.decode().strip().split(',')]
            return used < 0.9 * total
        except Exception:
            return True

    def launch(self, r):
        r.dir.mkdir(parents=True, exist_ok=False)
        spec = dict(r.spec, id=r.id, task=r.task, seed=r.seed, output=str(r.dir), device='cuda')
        if r.needs:
            syn = read_json(RUNS / r.needs / 'COMPLETED.json')
            spec.update(synth_npz=str(CODE / syn['npz']), synth_sha256=syn['npz_sha256'])
        write_json(r.dir / 'spec.json', spec)
        script = 'worker_synther.py' if r.kind == 'synther' else 'worker_train.py'
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   CUBLAS_WORKSPACE_CONFIG=':4096:8')
        r.logf = open(str(r.dir / 'log.txt'), 'w')
        # same process group as the launcher: a relay timeout / kill also reaches the workers
        r.proc = subprocess.Popen([sys.executable, '-u', '-B', str(CODE / script), str(r.dir / 'spec.json')], cwd=str(CODE),
                                  stdout=r.logf, stderr=subprocess.STDOUT, env=env)
        r.state, r.started = 'running', time.time()
        self.last_launch = time.time()
        self.event('start', r, run_kind=r.kind)
        log('start %s (attempt %d, %d running)' % (r.id, r.attempts, len(self.running())))

    def finished(self, r, rc):
        if r.logf is not None:
            r.logf.close()
            r.logf = None
        r.proc = None
        if rc == 0 and (r.dir / 'COMPLETED.json').is_file():
            r.state = 'completed'
            self.event('completed', r, returncode=rc)
            log('done %s (%.1f h)' % (r.id, (time.time() - r.started) / 3600.))
            return
        tb = ''
        if (r.dir / 'FAILED.json').is_file():
            try:
                tb = read_json(r.dir / 'FAILED.json').get('traceback', '')
            except Exception:
                tb = ''
        oom = any(s in tb for s in ('CUDA out of memory', 'CUBLAS_STATUS_ALLOC_FAILED', 'CUDA error: out of memory'))
        external = (rc < 0 or rc in (137, 143)) and not tb
        if (oom or external) and r.attempts < self.retry_max:
            r.attempts += 1
            self.event('interrupted', r, returncode=rc, oom=oom)
            log('%s interrupted (rc %s%s): retry %d/%d from step 0, same seed' % (r.id, rc, ', CUDA OOM' if oom else '',
                                                                                 r.attempts, self.retry_max))
            self.archive(r, 'interrupted')
            r.state = 'pending'
            r.not_before = time.time() + (float(self.cfg.get('oom_cooldown_seconds', 300)) if oom else 30.0)
            return
        r.state = 'failed'
        r.note = 'returncode %s%s' % (rc, ' (interruption retries used up)' if (oom or external) else '')
        self.event('failed', r, returncode=rc)
        log('FAILED %s: %s; last log lines:\n%s' % (r.id, r.note, tail(r.dir / 'log.txt', 30)))

    def write_progress(self):
        state = {}
        for r in self.runs:
            e = dict(state=r.state, attempts=r.attempts)
            p = r.dir / 'progress.json'
            if r.state == 'running' and p.is_file():
                try:
                    q = read_json(p)
                    e.update(step=q.get('step'), total=q.get('total'), stage=q.get('stage'))
                except Exception:
                    pass
            if r.note:
                e['note'] = r.note
            state[r.id] = e
        write_json(OUT / 'progress.json', dict(time=utc(), runs=state))

    def status_line(self):
        counts = {}
        for r in self.runs:
            counts[r.state] = counts.get(r.state, 0) + 1
        log('status %s' % ', '.join('%s=%d' % kv for kv in sorted(counts.items())))

    def step(self):
        for r in self.running():
            rc = r.proc.poll()
            if rc is not None:
                self.finished(r, rc)
        now = time.time()
        if now - self.last_launch >= self.gap and len(self.running()) < self.max_procs:
            for r in self.runs:
                if r.state != 'pending' or now < r.not_before:
                    continue
                if r.needs:
                    dep = self.by_id[r.needs]
                    if dep.state in ('failed', 'blocked'):
                        r.state, r.note = 'blocked', 'needs %s, which did not complete' % dep.id
                        self.event('blocked', r)
                        log('blocked %s (%s)' % (r.id, r.note))
                        continue
                    if dep.state != 'completed':
                        continue
                if self.mem_ok(r) and self.gpu_ok():
                    self.launch(r)
                break
        if now - self.last_progress >= 60:
            self.write_progress()
            self.last_progress = now
        if now - self.last_status >= 600:
            self.status_line()
            self.last_status = now
        return all(r.state in TERMINAL for r in self.runs)

    def stop_all(self, signum):
        log('signal %d: stopping %d running workers' % (signum, len(self.running())))
        for r in self.running():
            try:
                r.proc.terminate()
            except Exception:
                pass
        deadline = time.time() + 60
        for r in self.running():
            try:
                r.proc.wait(timeout=max(1.0, deadline - time.time()))
            except Exception:
                try:
                    r.proc.kill()
                except Exception:
                    pass
        self.write_progress()


def main():
    cfg = read_json(CODE / 'config.json')
    for d in (OUT, RUNS, DATA):
        d.mkdir(parents=True, exist_ok=True)
    log('job %s (%s), CUDA_VISIBLE_DEVICES=%s' % (cfg['job'], cfg['kind'], os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')))
    import ca_data
    import summarize
    spec = ca_data.load_spec()
    pre = preflight(cfg, spec)
    write_json(OUT / 'PREFLIGHT.json', pre)
    if not pre['all_passed']:
        log('preflight FAILED: %s' % ', '.join(k for k, v in pre['checks'].items() if not v.get('passed')))
        summarize.write(cfg, [], pre)
        return 2
    log('preflight passed (%d checks)' % len(pre['checks']))
    runs = build_runs(cfg, spec)
    sched = Scheduler(cfg, runs)

    def on_signal(signum, frame):
        sched.stop_all(signum)
        sys.exit(128 + signum)

    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, on_signal)
    sched.resume()
    write_json(OUT / 'PLAN.json', [dict(id=r.id, kind=r.kind, task=r.task, seed=r.seed, needs=r.needs) for r in runs])
    while not sched.step():
        time.sleep(5)
    sched.write_progress()
    sched.status_line()
    summarize.write(cfg, runs, pre)
    bad = [r.id for r in runs if r.state != 'completed']
    if bad:
        log('%d run(s) did not complete: %s' % (len(bad), ', '.join(bad)))
        return 1
    log('all %d runs completed' % len(runs))
    return 0


if __name__ == '__main__':
    sys.exit(main())
