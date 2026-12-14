"""Local checks that need no torch / MuJoCo (the GPU parts are covered by the smoke job on the server).

    python methods/combo_a/tests/test_local.py

1. every Python file parses with the Python 3.8 grammar, and no 3.9+ standard-library calls are used;
2. the vectorised loaders equal literal copies of the d4rl 1.1 qlearning_dataset loop and of the official OTDF
   call_tar_dataset loop on random data (with terminals, timeouts and (N, 1) target rewards);
3. the launcher's scheduling with fake workers: dependency on the SynthER stage, one run killed by SIGKILL and
   retried, one code error (not retried, dependants unaffected), one SynthER failure blocking its dependants,
   resume after a restart, and summarize.py on the results;
4. analysis_tools/j017_merge.py on fake summaries laid out like the real jobs: the three pre-experiment outcomes
   (expand with otdf_sc, expand with a single module, no expansion), the two-seed screening verdict, exit code 2 on
   a missing summary and exit code 3 when screening is asked for after a no-expansion verdict;
5. build_jobs.build_stage for both stages into a temporary folder: four single-GPU jobs each, the launcher's run list
   (two SynthER + six training runs, or six official OTDF runs), j014 references and MANIFEST hashes;
6. build_jobs.build_screen2 (PLAN amendment 4) and analysis_tools/j017c_merge.py on fake summaries;
7. build_jobs.build_confirm (PLAN amendment 5) and analysis_tools/j017d_merge.py on fake summaries.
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


def _fake_stage(root, prefix, seed, value):
    """One summary per job, laid out like build_jobs.stage_packs: three pairs x module groups, six tasks x otdf."""
    sys.path.insert(0, str(HERE.parent))
    import build_jobs
    ref = dict(BC=50.0, rho0=49.0, rho80=40.0)
    packs = [('p%d' % i, list(pair), build_jobs.MODULE_GROUPS) for i, pair in enumerate(build_jobs.PAIRS)]
    packs.append(('otdf6', [t for pair in build_jobs.PAIRS for t in pair], ['otdf']))
    for tag, tasks, groups in packs:
        d = root / 'results' / ('%s_%s_s%d' % (prefix, tag, seed)) / 'files' / 'code' / 'outputs'
        d.mkdir(parents=True)
        runs = [dict(task=t, group=g, seed=seed, last5=float(value(t, g))) for t in tasks for g in groups]
        (d / 'summary.json').write_text(json.dumps(dict(runs=runs, reference=dict((t, {str(seed): ref}) for t in tasks))))


def _merge(root, stage):
    p = subprocess.run([sys.executable, str(REPO / 'analysis_tools' / 'j017_merge.py'), '--repo', str(root), '--stage', stage],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = root / 'analysis' / ('j017_%s.json' % stage)
    return p.returncode, p.stdout.decode(), (json.loads(out.read_text()) if out.is_file() else None)


def check_merge():
    sys.path.insert(0, str(REPO / 'analysis_tools'))
    import j017_merge as M
    rng = np.random.RandomState(3)
    tmps = []
    try:
        # A: combo A ahead everywhere -> expand with otdf_sc, then an effective two-seed screening
        a = Path(tempfile.mkdtemp(prefix='j017_merge_a_'))
        tmps.append(a)
        base = dict(otdf=40.0, otdf_s=41.0, otdf_c=42.0, otdf_sc=45.0)
        _fake_stage(a, 'j017b', 3129, lambda t, g: base[g] + rng.rand())
        rc, txt, out = _merge(a, 'pre')
        assert rc == 0, txt[-2000:]
        assert out['verdict']['expand'] is True and out['verdict']['candidate'] == 'otdf_sc', out['verdict']
        assert out['six_task_mean']['j014_BC'] == 50.0 and 'criterion_3' not in json.dumps(out['verdict'])
        rc, txt, _ = _merge(a, 'screen')
        assert rc == 2 and 'INCOMPLETE' in txt, txt[-2000:]                     # j017c not there yet
        _fake_stage(a, 'j017c', 3130, lambda t, g: base[g] + rng.rand())
        rc, txt, out = _merge(a, 'screen')
        assert rc == 0, txt[-2000:]
        v = out['verdict']
        assert v['candidate'] == 'otdf_sc' and v['screening_effective'] is True, v
        assert v['criteria']['otdf_sc']['criterion_2_tasks_at_or_above_otdf'] == 6 and 'otdf_p16' in v['next']
        assert set(out['per_task'][M.TASKS[0]]['otdf']['per_seed']) == {'3129', '3130'}
        next(iter((a / 'results').glob('j017c_*'))).joinpath('files/code/outputs/summary.json').unlink()
        rc, txt, _ = _merge(a, 'screen')
        assert rc == 2, txt[-2000:]
        # B: combo A behind, co-teaching alone ahead on 5 of 6 tasks -> expand with otdf_c
        b = Path(tempfile.mkdtemp(prefix='j017_merge_b_'))
        tmps.append(b)
        vb = dict(otdf=40.0, otdf_s=39.0, otdf_sc=38.0)
        _fake_stage(b, 'j017b', 3129, lambda t, g: (35.0 if t == M.TASKS[0] else 44.0) if g == 'otdf_c' else vb[g])
        rc, txt, out = _merge(b, 'pre')
        assert rc == 0 and out['verdict']['candidate'] == 'otdf_c', txt[-2000:]
        assert out['verdict']['criteria']['otdf_c']['criterion_2_tasks_at_or_above_otdf'] == 5
        # C: nothing ahead -> no expansion; screening is then refused with exit code 3
        c = Path(tempfile.mkdtemp(prefix='j017_merge_c_'))
        tmps.append(c)
        _fake_stage(c, 'j017b', 3129, lambda t, g: 40.0 if g == 'otdf' else 39.0)
        rc, txt, out = _merge(c, 'pre')
        assert rc == 0 and out['verdict']['expand'] is False and out['verdict']['candidate'] is None, txt[-2000:]
        rc, txt, _ = _merge(c, 'screen')
        assert rc == 3, txt[-2000:]
        print('4. merge: pre-experiment outcomes (otdf_sc / single module / none), screening verdict, exit codes 2 and 3')
    finally:
        for t in tmps:
            shutil.rmtree(str(t), ignore_errors=True)


def check_build():
    tmp = Path(tempfile.mkdtemp(prefix='j017_build_'))
    try:
        sys.path.insert(0, str(HERE.parent))
        sys.path.insert(0, str(SRC))
        import build_jobs
        import launcher
        spec = build_jobs.make_tasks_json()
        ref = build_jobs.references(spec, [3129, 3130])
        for stage, seed in (('pre', 3129), ('expand', 3130)):
            dirs = build_jobs.build_stage(spec, ref, stage, str(tmp))
            assert len(dirs) == 4, dirs
            prefix = build_jobs.STAGES[stage]['prefix']
            covered = {}
            for d in dirs:
                assert d.name.startswith(prefix + '_') and d.name.endswith('_s%d' % seed), d.name
                cfg = json.loads((d / 'code' / 'config.json').read_text(encoding='utf-8'))
                job = json.loads((d / 'job.json').read_text(encoding='utf-8'))
                assert job['gpus'] == 1 and job['max_hours'] == 23.0 and job['approved_by_user'] is False
                assert cfg['seeds'] == [seed] and cfg['train']['steps'] == 1000000 and cfg['max_per_gpu'] == 6
                assert sorted(cfg['reference']) == sorted(cfg['tasks'])
                for t in cfg['tasks']:
                    assert set(cfg['reference'][t]) == {str(seed)} and set(cfg['reference'][t][str(seed)]) == {'BC', 'rho0', 'rho80'}
                runs = launcher.build_runs(cfg, spec)
                syn = [r for r in runs if r.kind == 'synther']
                train = [r for r in runs if r.kind == 'train']
                if d.name.startswith(prefix + '_otdf6_'):
                    assert [g['name'] for g in cfg['groups']] == ['otdf'] and len(syn) == 0 and len(train) == 6
                else:
                    assert [g['name'] for g in cfg['groups']] == ['otdf_s', 'otdf_c', 'otdf_sc']
                    assert len(cfg['tasks']) == 2 and len(syn) == 2 and len(train) == 6
                    effect = dict((x['id'], x['source_effect']) for x in spec['tasks'])
                    assert sorted(effect[t] for t in cfg['tasks']) == ['beneficial', 'harmful'], cfg['tasks']
                    assert sum(1 for r in train if r.needs) == 4
                for r in train:
                    covered.setdefault((r.task, r.spec['group']['name']), 0)
                    covered[(r.task, r.spec['group']['name'])] += 1
                man = json.loads((d / 'code' / 'MANIFEST.json').read_text(encoding='utf-8'))
                for rel_path, digest in man.items():
                    assert build_jobs.sha256_file(d / 'code' / rel_path) == digest, rel_path
            want = dict(((t['id'], g), 1) for t in spec['tasks'] for g in ('otdf', 'otdf_s', 'otdf_c', 'otdf_sc'))
            assert covered == want, 'each (task, core group) must appear exactly once per stage'
        print('5. build: pre and expand stages -> 4 single-GPU jobs each, 24 training cells, references and hashes ok')
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)


def check_screen2():
    """PLAN amendment 4: j017c packs and analysis_tools/j017c_merge.py."""
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(SRC))
    import build_jobs
    import launcher
    tmp = Path(tempfile.mkdtemp(prefix='j017c_'))
    try:
        spec = build_jobs.make_tasks_json()
        ref = build_jobs.references(spec, [3129, 3130])
        dirs = build_jobs.build_screen2(spec, ref, str(tmp))
        names = sorted(d.name for d in dirs)
        assert names == ['j017c_otdfc_fill_s3129', 'j017c_otdfc_s3130', 'j017c_p16_s3130'], names
        expect = dict(j017c_otdfc_s3130=(['otdf_c'], 6, 3130), j017c_p16_s3130=(['otdf_p16'], 6, 3130),
                      j017c_otdfc_fill_s3129=(['otdf_c'], 2, 3129))
        for d in dirs:
            cfg = json.loads((d / 'code' / 'config.json').read_text(encoding='utf-8'))
            job = json.loads((d / 'job.json').read_text(encoding='utf-8'))
            groups, n, seed = expect[d.name]
            assert [g['name'] for g in cfg['groups']] == groups and cfg['seeds'] == [seed] and len(cfg['tasks']) == n
            assert job['max_hours'] == 40.0 and job['gpus'] == 1 and job['approved_by_user'] is False
            assert sorted(cfg['reference']) == sorted(cfg['tasks']) and cfg['train']['steps'] == 1000000
            runs = launcher.build_runs(cfg, spec)
            assert len(runs) == n and all(r.kind == 'train' and not r.needs for r in runs)
        fill = json.loads((tmp / 'j017c_otdfc_fill_s3129' / 'code' / 'config.json').read_text(encoding='utf-8'))
        assert fill['tasks'] == ['walker2d-morph-leg-hard', 'walker2d-gravity-0.5']
        p16 = [g for g in build_jobs.GROUPS if g['name'] == 'otdf_p16'][0]
        assert p16 == dict(name='otdf_p16', proportion=0.16)
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)

    sys.path.insert(0, str(REPO / 'analysis_tools'))
    import j017c_merge as C
    root = Path(tempfile.mkdtemp(prefix='j017c_merge_'))
    try:
        ref = dict(BC=50.0, rho0=49.0, rho80=40.0)

        def write(job, rows, seed):
            d = root / 'results' / job / 'files' / 'code' / 'outputs'
            d.mkdir(parents=True)
            tasks = sorted(set(r['task'] for r in rows))
            (d / 'summary.json').write_text(json.dumps(dict(runs=rows, reference=dict((t, {seed: ref}) for t in tasks))))

        four = [C.TASKS[i] for i in (0, 1, 3, 4)]
        write('j017b_a_s3129', [dict(task=t, group=g, seed=3129, last5=50.0 if g == 'otdf_c' else 1.0)
                                for t in four for g in ('otdf_s', 'otdf_c', 'otdf_sc')], '3129')
        write('j017b_otdf6_s3129', [dict(task=t, group='otdf', seed=3129, last5=40.0) for t in C.TASKS], '3129')
        write('j017c_otdfc_fill_s3129', [dict(task=t, group='otdf_c', seed=3129, last5=30.0) for t in (C.TASKS[2], C.TASKS[5])], '3129')
        write('j017c_otdfc_s3130', [dict(task=t, group='otdf_c', seed=3130, last5=46.0) for t in C.TASKS], '3130')
        rc, txt = _run([sys.executable, str(REPO / 'analysis_tools' / 'j017c_merge.py'), '--repo', str(root)])
        assert rc == 2 and 'INCOMPLETE' in txt and 'otdf_p16' in txt, txt[-1500:]
        write('j017c_p16_s3130', [dict(task=t, group='otdf_p16', seed=3130, last5=42.0) for t in C.TASKS], '3130')
        rc, txt = _run([sys.executable, str(REPO / 'analysis_tools' / 'j017c_merge.py'), '--repo', str(root)])
        assert rc == 0, txt[-1500:]
        out = json.loads((root / 'analysis' / 'j017c_screen.json').read_text())
        v = out['verdict']
        # otdf_c means: four tasks (50+46)/2 = 48, two tasks (30+46)/2 = 38 against otdf 40 -> 4 wins, mean 44.67 > 40
        assert v['criterion_2_tasks_at_or_above_otdf'] == 4 and v['screening_passed'] is True, v
        assert abs(v['six_task_mean'] - (4 * 48.0 + 2 * 38.0) / 6) < 1e-9 and v['otdf_six_task_mean'] == 40.0
        assert abs(out['descriptive']['otdf_c_minus_otdf_p16_seed3130']['six'] - 4.0) < 1e-9
        write('j017c_dup_s3129', [dict(task=C.TASKS[2], group='otdf_c', seed=3129, last5=1.0)], '3129')
        rc, txt = _run([sys.executable, str(REPO / 'analysis_tools' / 'j017c_merge.py'), '--repo', str(root)])
        assert rc != 0 and 'found twice' in txt, txt[-800:]
        print('6. j017c: three packs (otdf_c x6 s3130, otdf_p16 x6 s3130, otdf_c x2 s3129), merge verdict, missing and duplicate cells')
    finally:
        shutil.rmtree(str(root), ignore_errors=True)


def check_confirm():
    """PLAN amendment 5: j017d packs and analysis_tools/j017d_merge.py."""
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(SRC))
    import build_jobs
    import launcher
    tmp = Path(tempfile.mkdtemp(prefix='j017d_'))
    try:
        spec = build_jobs.make_tasks_json()
        dirs = build_jobs.build_confirm(spec, str(tmp))
        assert len(dirs) == 20, len(dirs)
        assert [d.name for d in dirs[:5]] == ['j017d_otdfc_s3134', 'j017d_otdf_s3134', 'j017d_rho0_s3134', 'j017d_p16_s3134',
                                              'j017d_otdfc_s3135'], [d.name for d in dirs[:5]]
        seen = set()
        for d in dirs:
            cfg = json.loads((d / 'code' / 'config.json').read_text(encoding='utf-8'))
            job = json.loads((d / 'job.json').read_text(encoding='utf-8'))
            assert len(cfg['groups']) == 1 and len(cfg['seeds']) == 1 and len(cfg['tasks']) == 6 and cfg['reference'] == {}
            assert job['max_hours'] == 40.0 and job['gpus'] == 1 and job['approved_by_user'] is False
            g = cfg['groups'][0]
            seen.add((g['name'], cfg['seeds'][0]))
            runs = launcher.build_runs(cfg, spec)
            assert len(runs) == 6 and all(r.kind == 'train' and not r.needs for r in runs)
        assert seen == set((g, s) for g in ('otdf_c', 'otdf', 'rho0', 'otdf_p16') for s in (3134, 3135, 3136, 3137, 3138))
        rho0 = [g for g in build_jobs.GROUPS if g['name'] == 'rho0'][0]
        assert rho0 == dict(name='rho0', proportion=0.0)
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)

    sys.path.insert(0, str(REPO / 'analysis_tools'))
    import j017d_merge as D
    root = Path(tempfile.mkdtemp(prefix='j017d_merge_'))
    try:
        def value(g, t, i):
            if g == 'otdf_c':
                return 50.0 + 0.1 * i
            if g == 'otdf':
                return 40.0 if t != D.TASKS[4] else 60.0          # one task where OTDF is better
            if g == 'otdf_p16':
                return 47.0 + 0.1 * i + (0.3 if i % 2 else -0.2)
            return 50.0 + 0.1 * i + [1.0, -1.0, 1.5, -1.5, 0.2][i]   # rho0: no reliable difference

        def write(g, tag, i, seed):
            d = root / 'results' / ('j017d_%s_s%s' % (tag, seed)) / 'files' / 'code' / 'outputs'
            d.mkdir(parents=True)
            rows = [dict(task=t, group=g, seed=int(seed), last5=value(g, t, i)) for t in D.TASKS]
            (d / 'summary.json').write_text(json.dumps(dict(runs=rows, reference={})))

        tags = dict(otdf_c='otdfc', otdf='otdf', rho0='rho0', otdf_p16='p16')
        for i, seed in enumerate(D.SEEDS):
            for g in D.GROUPS:
                if (g, seed) != ('rho0', '3138'):
                    write(g, tags[g], i, seed)
        rc, txt = _run([sys.executable, str(REPO / 'analysis_tools' / 'j017d_merge.py'), '--repo', str(root)])
        assert rc == 2 and 'INCOMPLETE' in txt, txt[-800:]
        rc, txt = _run([sys.executable, str(REPO / 'analysis_tools' / 'j017d_merge.py'), '--repo', str(root), '--partial'])
        assert rc == 0 and 'PARTIAL' in txt and "'3137'" in txt and not (root / 'analysis' / 'j017d_confirm.json').exists(), txt[-800:]
        write('rho0', 'rho0', 4, '3138')
        rc, txt = _run([sys.executable, str(REPO / 'analysis_tools' / 'j017d_merge.py'), '--repo', str(root)])
        assert rc == 0, txt[-1500:]
        out = json.loads((root / 'analysis' / 'j017d_confirm.json').read_text())
        v, sec = out['verdict'], out['secondary']
        assert v['confirmed'] is True and v['criterion_2_tasks_at_or_above_otdf'] == 5, v
        assert sec['otdf_p16']['reading'] == 'otdf_c better' and sec['otdf_p16']['seeds_positive'] == 5, sec['otdf_p16']
        assert sec['rho0']['reading'] == 'no reliable difference', sec['rho0']
        assert v['selection_beyond_using_less'] is False
        d0 = sec['rho0']['per_seed_diff']['3134']
        assert abs(d0 - (-1.0)) < 1e-9, d0
        write('otdf', 'dup', 0, '3134')
        rc, txt = _run([sys.executable, str(REPO / 'analysis_tools' / 'j017d_merge.py'), '--repo', str(root)])
        assert rc != 0 and 'found twice' in txt, txt[-600:]
        print('7. j017d: 20 packs (seed x group), merge verdict, paired t readings, partial view, missing and duplicate cells')
    finally:
        shutil.rmtree(str(root), ignore_errors=True)


def _run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode('utf-8', 'replace')


if __name__ == '__main__':
    check_syntax()
    check_loaders()
    check_launcher()
    check_merge()
    check_build()
    check_screen2()
    check_confirm()
    print('all local checks passed')
