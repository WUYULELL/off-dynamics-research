"""Local checks that need no torch / MuJoCo (the GPU parts are covered by the smoke job on the server).

    python methods/combo_a/tests/test_local.py

1. every Python file parses with the Python 3.8 grammar, and no 3.9+ standard-library calls are used;
2. the vectorised loaders equal literal copies of the d4rl 1.1 qlearning_dataset loop and of the official OTDF
   call_tar_dataset loop on random data (with terminals, timeouts and (N, 1) target rewards);
3. the launcher's scheduling with fake workers: dependency on the SynthER stage, one run killed by SIGKILL and
   retried, one code error (not retried, dependants unaffected), one SynthER failure blocking its dependants,
   resume after a restart, and summarize.py on the results;
4. analysis_tools/j017_merge.py on fake summaries (complete -> verdict, incomplete -> exit code 2).
"""
import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'src'
REPO = HERE.parents[2]


def check_syntax():
    files = sorted(SRC.glob('*.py')) + [HERE.parent / 'build_jobs.py', REPO / 'analysis_tools' / 'j017_merge.py', Path(__file__)]
    bad = re.compile(r'\.removeprefix\(|\.removesuffix\(|zip\([^)]*strict=|functools\.cache\b|math\.lcm|str \| None|int \| None')
    for f in files:
        text = f.read_text(encoding='utf-8')
        ast.parse(text, filename=str(f), feature_version=(3, 8))
        for i, line in enumerate(text.splitlines(), 1):
            assert not bad.search(line), '%s:%d uses a 3.9+ feature: %s' % (f.name, i, line.strip())
        assert not re.search(r':\s*(list|dict|tuple|set)\[', text), '%s: builtin generic annotation (3.9+)' % f.name
    print('1. syntax (3.8 grammar) ok: %d files' % len(files))


def d4rl_qlearning_loop(dataset):
    """Literal copy of d4rl 1.1 qlearning_dataset (terminate_on_end=False, dataset given)."""
    N = dataset['rewards'].shape[0]
    obs_, next_obs_, action_, reward_, done_ = [], [], [], [], []
    use_timeouts = 'timeouts' in dataset
    episode_step = 0
    for i in range(N - 1):
        obs = dataset['observations'][i].astype(np.float32)
        new_obs = dataset['observations'][i + 1].astype(np.float32)
        action = dataset['actions'][i].astype(np.float32)
        reward = dataset['rewards'][i].astype(np.float32)
        done_bool = bool(dataset['terminals'][i])
        if use_timeouts:
            final_timestep = dataset['timeouts'][i]
        else:
            final_timestep = (episode_step == 1000 - 1)
        if final_timestep:
            episode_step = 0
            continue
        if done_bool or final_timestep:
            episode_step = 0
        obs_.append(obs)
        next_obs_.append(new_obs)
        action_.append(action)
        reward_.append(reward)
        done_.append(done_bool)
        episode_step += 1
    return dict(observations=np.array(obs_), actions=np.array(action_), next_observations=np.array(next_obs_),
                rewards=np.array(reward_), terminals=np.array(done_))


def otdf_target_loop(dataset):
    """Literal copy of the official OTDF call_tar_dataset loop."""
    N = dataset['rewards'].shape[0]
    obs_, next_obs_, action_, reward_, done_ = [], [], [], [], []
    for i in range(N - 1):
        obs = dataset['observations'][i].astype(np.float32)
        new_obs = dataset['observations'][i + 1].astype(np.float32)
        action = dataset['actions'][i].astype(np.float32)
        try:
            reward = dataset['rewards'][i].astype(np.float32)[0]
        except Exception:
            reward = dataset['rewards'][i].astype(np.float32)
        done_bool = bool(dataset['terminals'][i])
        obs_.append(obs)
        next_obs_.append(new_obs)
        action_.append(action)
        reward_.append(reward)
        done_.append(done_bool)
    return dict(observations=np.array(obs_), actions=np.array(action_), next_observations=np.array(next_obs_),
                rewards=np.array(reward_), terminals=np.array(done_))


def check_loaders():
    sys.path.insert(0, str(SRC))
    import ca_data
    rng = np.random.RandomState(0)
    for n, rew_shape in ((3000, None), (1501, 1)):
        raw = dict(observations=rng.randn(n, 11).astype(np.float32), actions=rng.randn(n, 3).astype(np.float32),
                   rewards=rng.randn(n).astype(np.float32), terminals=(rng.rand(n) < 0.01),
                   timeouts=(rng.rand(n) < 0.02))
        a, b = ca_data.source_from_raw(raw), d4rl_qlearning_loop(raw)
        for k in a:
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), ('source', k)
        tr = dict(raw)
        if rew_shape:
            tr['rewards'] = tr['rewards'].reshape(n, 1)
            tr['terminals'] = tr['terminals'].astype(np.float32).reshape(n, 1)
        a, b = ca_data.target_from_raw(tr), otdf_target_loop(tr)
        for k in a:
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), ('target', k)
    print('2. loaders equal the literal loops (source with timeouts, target with (N,) and (N,1) rewards)')


FAKE_WORKER = r'''
import json, os, signal, sys, time
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text())
out = Path(spec['output'])
rid = spec['id']
marker = out.parent / ('_seen_' + rid)
time.sleep(0.3)
if rid.startswith('otdf_c__') and not marker.exists():
    marker.write_text('1')
    os.kill(os.getpid(), signal.SIGKILL)
if rid.startswith('otdf_p16__') or rid.startswith('synther__walklegh'):
    (out / 'FAILED.json').write_text(json.dumps(dict(traceback='ValueError: deliberate test error')))
    print('Traceback: ValueError: deliberate test error')
    sys.exit(1)
if rid.startswith('synther__'):
    npz = Path(spec['npz']); npz.parent.mkdir(parents=True, exist_ok=True); npz.write_bytes(b'fake')
    import hashlib
    res = dict(npz=str(npz.relative_to(Path(__file__).resolve().parent)), npz_sha256=hashlib.sha256(b'fake').hexdigest(),
               final_loss=0.1, train_seconds=1.0, sample_seconds=1.0, rows_synthetic=10,
               diagnostics=dict(memorisation=dict(ratio=1.2, near_copy_fraction=0.0), clipped_action_fraction=0.0))
else:
    if spec['group'].get('synth'):
        assert spec['synth_sha256'] and Path(spec['synth_npz']).is_file()
    g = spec['group']['name']
    base = dict(otdf=40.0, otdf_fix=45.0, otdf_s=41.0, otdf_c=48.0, otdf_sc=50.0, otdf_p16=44.0).get(g, 30.0)
    res = dict(group=g, last5=base, final=base, best_point=base, length_mean_last5=900.0, steps=spec['steps'],
               train_steps_per_second=25.0, eval_seconds=10.0, curve=[[spec['steps'], base, 900.0]], wall_seconds=60.0,
               learner='fake', coteach=[dict(forget_rate=0.8, n_src=102, n_keep=20, critic_overlap=0.7, kept_in_ot_top=0.3,
                                             td_src_mean=1.0, td_tar_mean=0.5, td_kept_mean=0.4)] if spec['group'].get('coteach') else None)
(out / 'COMPLETED.json').write_text(json.dumps(res))
'''

DRIVER = r'''
import sys, time
sys.path.insert(0, '.')
import launcher, summarize, ca_data
from ca_common import CODE, read_json, OUT, RUNS, DATA
cfg = read_json(CODE / 'config.json')
for d in (OUT, RUNS, DATA):
    d.mkdir(parents=True, exist_ok=True)
spec = ca_data.load_spec()
runs = launcher.build_runs(cfg, spec)
s = launcher.Scheduler(cfg, runs)
s.resume()
t0 = time.time()
while not s.step():
    time.sleep(0.1)
    assert time.time() - t0 < 120, 'scheduler did not finish'
    assert len(s.running()) <= cfg['max_per_gpu']
summarize.write(cfg, runs, dict(all_passed=True))
print('STATES', ' '.join('%s=%s' % (r.id, r.state) for r in runs))
'''


def check_launcher():
    tmp = Path(tempfile.mkdtemp(prefix='combo_a_test_'))
    try:
        code = tmp / 'code'
        shutil.copytree(str(SRC), str(code), ignore=shutil.ignore_patterns('__pycache__'))
        for w in ('worker_train.py', 'worker_synther.py'):
            (code / w).write_text(FAKE_WORKER)
        (code / 'driver.py').write_text(DRIVER)
        sys.path.insert(0, str(HERE.parent))
        import build_jobs
        groups = json.loads(json.dumps(build_jobs.GROUPS))
        cfg = dict(job='test', kind='pilot', tasks=['walker2d-morph-leg-hard', 'hopper-kinematic-legjnt-medium'],
                   seeds=[3129], seed_origin=3129, groups=groups,
                   train=dict(steps=10, eval_every=10, eval_episodes=1, save_last=0, eval_max_steps=10),
                   synther=dict(steps=1, batch=1, lr=1e-3, width=8, depth=1, num_samples=10, sample_steps=2,
                                sample_batch=10, diag=dict(memo_samples=5, sim_samples=5)),
                   max_per_gpu=3, mem_limit=0.75, mem_estimate_gb=dict(train=0.01, synther=0.01),
                   external_retry_max=3, launch_gap_seconds=0.05, oom_cooldown_seconds=1, reference={})
        (code / 'config.json').write_text(json.dumps(cfg))
        env = dict(os.environ)
        env.pop('CUDA_VISIBLE_DEVICES', None)
        p = subprocess.run([sys.executable, 'driver.py'], cwd=str(code), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        txt = p.stdout.decode()
        assert p.returncode == 0, txt[-3000:]
        states = dict(kv.split('=') for kv in txt.strip().splitlines()[-1].split()[1:])
        hl, wl = 'hoplegm__s3129', 'walklegh__s3129'
        assert states['synther__' + hl] == 'completed' and states['synther__' + wl] == 'failed'
        assert states['otdf_s__' + hl] == 'completed' and states['otdf_sc__' + hl] == 'completed'
        assert states['otdf_s__' + wl] == 'blocked' and states['otdf_sc__' + wl] == 'blocked'
        assert states['otdf_c__' + hl] == 'completed' and states['otdf_c__' + wl] == 'completed'     # retried after SIGKILL
        assert states['otdf_p16__' + hl] == 'failed' and states['otdf__' + wl] == 'completed'
        archived = [p.name for p in (code / 'runs' / '_archive').iterdir()]
        assert sum(1 for a in archived if a.startswith('otdf_c__') and '__interrupted_' in a) == 2, archived
        summ = json.loads((code / 'outputs' / 'summary.json').read_text())
        assert summ['tasks']['hopper-kinematic-legjnt-medium']['otdf_sc']['mean'] == 50.0 and not summ['complete']
        assert (code / 'outputs' / 'REPORT_ZH.md').is_file() and (code / 'outputs' / 'RUNS.csv').is_file()
        # restart: completed runs are kept, failed ones run again (they fail again in the fake)
        p2 = subprocess.run([sys.executable, 'driver.py'], cwd=str(code), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        txt2 = p2.stdout.decode()
        assert p2.returncode == 0, txt2[-3000:]
        assert 'otdf__%s: already completed (kept)' % hl in txt2
        print('3. launcher: dependency, SIGKILL retry, code error, blocked dependants, resume, summary ok')
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)


def check_merge():
    tmp = Path(tempfile.mkdtemp(prefix='j017_merge_'))
    try:
        sys.path.insert(0, str(REPO / 'analysis_tools'))
        import j017_merge as M
        rng = np.random.RandomState(3)
        for ti, t in enumerate(M.TASKS):
            short = 't%d' % ti
            for s in M.SEEDS:
                d = tmp / 'results' / ('j017a_%s_s%s' % (short, s)) / 'files' / 'code' / 'outputs'
                d.mkdir(parents=True)
                runs = [dict(task=t, group=g, seed=int(s), last5=float(40 + 5 * i + rng.rand())) for i, g in enumerate(M.GROUPS)]
                ref = {t: {s: dict(BC=50.0, rho0=49.0, rho80=40.0)}}
                (d / 'summary.json').write_text(json.dumps(dict(runs=runs, reference=ref)))
        p = subprocess.run([sys.executable, str(REPO / 'analysis_tools' / 'j017_merge.py'), '--repo', str(tmp)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert p.returncode == 0, p.stdout.decode()[-2000:]
        out = json.loads((tmp / 'analysis' / 'j017_matrix.json').read_text())
        assert out['verdict']['screening_effective'] is True and out['verdict']['criterion_2_tasks_at_or_above_otdf'] == 6
        next(iter((tmp / 'results').glob('j017a_*'))).joinpath('files/code/outputs/summary.json').unlink()
        p = subprocess.run([sys.executable, str(REPO / 'analysis_tools' / 'j017_merge.py'), '--repo', str(tmp)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert p.returncode == 2, p.stdout.decode()[-2000:]
        print('4. merge: verdict on complete fake data, exit 2 on incomplete data')
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)


if __name__ == '__main__':
    check_syntax()
    check_loaders()
    check_launcher()
    check_merge()
    print('all local checks passed')
