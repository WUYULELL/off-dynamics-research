"""Local checks of j018 (combo A on the fixed official OTDF), no torch needed.

    python methods/combo_a_v2/tests/test_local.py

1. The vendored algo/OTDF.py is upstream 92099c9 and differs from combo_a's 41e2e62 copy only in Policy.bc_loss
   (keepdim=True) and the final newline.
2. src/ differs from combo_a/src only in the intended files; every Python file compiles; ca_agent.py has no
   broadcasting leftovers and runs the per-row self-check in make_agent.
3. The staged folders carry the registered configs, and their code/ is src/ byte for byte (MANIFEST hashes match).
4. The smoke verdict passes without SynthER groups and still requires SynthER runs when a group uses SynthER.
5. analysis_tools/j018_merge.py applies the registered rule (pass, fail and incomplete cases) on synthetic results.
"""
import difflib
import hashlib
import json
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / 'src'
REPO = ROOT.parents[1]
OLD_SRC = REPO / 'methods/combo_a/src'
NEW_SHA = '06a4c2fc522da045e6e422d163b325fa1f9e12d4ecf4d0fd0f8ca8384bf8a51c'
OLD_SHA = 'af78c07d83abc5ca41e8e80581e788d91fa6d46f53b1078920dc5f4f88fcc898'
TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_official_file():
    new, old = SRC / 'otdf_official/algo/OTDF.py', OLD_SRC / 'otdf_official/algo/OTDF.py'
    assert sha(new) == NEW_SHA and sha(old) == OLD_SHA
    a = old.read_text(encoding='utf-8').splitlines()
    b = new.read_text(encoding='utf-8').splitlines()
    changed = [l for l in difflib.unified_diff(a, b, lineterm='', n=0) if l[:1] in '+-' and l[:3] not in ('+++', '---')]
    assert changed == ['-        return torch.sum((pred_action - action)**2, dim=1)',
                       '+        return torch.sum((pred_action - action)**2, dim=1, keepdim=True)'], changed
    assert new.read_bytes().endswith(b'\n') and not old.read_bytes().endswith(b'\n')
    print('1 official file: upstream 92099c9, only the keepdim line differs from 41e2e62')


def check_sources():
    intended = {'otdf_official/algo/OTDF.py', 'ca_common.py', 'ca_agent.py', 'summarize.py', 'run.sh'}
    files = lambda root: sorted(str(p.relative_to(root)) for p in root.rglob('*')
                                if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    assert files(SRC) == files(OLD_SRC), 'v2 src/ must hold exactly the files of combo_a/src'
    differ = set(f for f in files(SRC) if (SRC / f).read_bytes() != (OLD_SRC / f).read_bytes())
    assert differ == intended, differ
    m = re.search(r"OTDF_PY_SHA256 = '([0-9a-f]{64})'", (SRC / 'ca_common.py').read_text(encoding='utf-8'))
    assert m and m.group(1) == NEW_SHA
    agent = (SRC / 'ca_agent.py').read_text(encoding='utf-8')
    assert 'OTDFFixedAWR' not in agent and 'fixed_awr=' not in agent
    assert '.unsqueeze(1)' not in agent.split('bc = self.policy.bc_loss(state, action)')[1].split('\n')[0]
    assert 'assert exp_adv.shape == bc.shape == (n, 1)' in agent
    assert 'pi_loss = (exp_adv * bc * m_pi).sum() / cnt' in agent
    assert 'mean(exp_adv) * mean(bc)' not in agent.split('def make_agent')[0].split('class OTDFCoTeach')[1]
    assert 'info = check_per_row_policy_loss(agent, device)' in agent.split('def make_agent')[1]
    assert 'torch.Generator().manual_seed(' in agent and 'generator=gen' in agent
    tmp = Path(tempfile.mkdtemp())
    try:
        for p in sorted(SRC.rglob('*.py')):
            py_compile.compile(str(p), cfile=str(tmp / (p.name + 'c')), doraise=True)
    finally:
        shutil.rmtree(str(tmp))
    print('2 sources: only the 5 intended files differ from combo_a; all Python files compile; no broadcast leftovers')


def check_staged():
    expect = {'j018_smoke': ('smoke', ['otdf_v2', 'otdf_c_v2', 'rho0_v2', 'otdf_p16_v2'], 1, 3000, 2.0, None),
              'j018a_otdfv2_s3129': ('pilot', ['otdf_v2'], 6, 1000000, 40.0, 'j018_smoke'),
              'j018a_otdfcv2_s3129': ('pilot', ['otdf_c_v2'], 6, 1000000, 40.0, 'j018_smoke'),
              'j018a_rho0v2_s3129': ('pilot', ['rho0_v2'], 6, 1000000, 40.0, 'j018_smoke')}
    prop = dict(otdf_v2=0.8, otdf_c_v2=0.8, rho0_v2=0.0, otdf_p16_v2=0.16)
    for job, (kind, groups, ntask, steps, hours, parent) in expect.items():
        d = REPO / 'staging' / job
        c = json.loads((d / 'code/config.json').read_text(encoding='utf-8'))
        j = json.loads((d / 'job.json').read_text(encoding='utf-8'))
        assert c['kind'] == kind and [g['name'] for g in c['groups']] == groups and c['seeds'] == [3129]
        assert len(c['tasks']) == ntask and c['train']['steps'] == steps and c['reference'] == {}
        assert j['max_hours'] == hours and j['parent_job'] == parent and j['approved_by_user'] is False
        assert c['upstream_commit'] == '92099c986af4761c80d56aa960cd1664e29cc102'
        for g in c['groups']:
            assert g['proportion'] == prop[g['name']] and 'fixed_awr' not in g and not g.get('synth')
            if g['name'] == 'otdf_c_v2':
                assert g['coteach'] == dict(forget_rate=0.8, ramp_steps=1000 if kind == 'smoke' else 100000)
            else:
                assert 'coteach' not in g
        if kind == 'pilot':
            assert c['tasks'] == TASKS and c['preflight_tasks'] == TASKS
        man = json.loads((d / 'code/MANIFEST.json').read_text(encoding='utf-8'))
        for rel, h in man.items():
            assert sha(d / 'code' / rel) == h, (job, rel)
            if rel != 'config.json':
                assert (SRC / rel).read_bytes() == (d / 'code' / rel).read_bytes(), (job, rel)
        assert man['otdf_official/algo/OTDF.py'] == NEW_SHA
        src_files = set(str(p.relative_to(SRC)) for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        assert set(man) == src_files | {'config.json'}, job
    print('3 staged folders: registered configs; code/ equals src/ byte for byte (MANIFEST hashes match)')


def check_smoke_verdict():
    sys.path.insert(0, str(SRC))
    try:
        import summarize
    finally:
        sys.path.pop(0)
    s = dict(runs=[dict(run='otdf_v2__hoplegm__s3129', steps_per_second=40.0)], complete=True, synther={}, fidelity={})
    pre = dict(all_passed=True)
    cfg = dict(job='j018_smoke', groups=[dict(name='otdf_v2', proportion=0.8)], train=dict(eval_episodes=2, eval_max_steps=300),
               max_per_gpu=6, full_estimate={})
    assert summarize._smoke(cfg, s, pre)['passed'] is True
    assert summarize._smoke(cfg, dict(s, complete=False), pre)['passed'] is False
    assert summarize._smoke(cfg, s, dict(all_passed=False))['passed'] is False
    cfg_syn = dict(cfg, groups=[dict(name='otdf_s', proportion=0.8, synth=dict(ratio=0.5))])
    assert summarize._smoke(cfg_syn, s, pre)['passed'] is False
    assert summarize._smoke(cfg_syn, dict(s, synther={'x': dict(final_loss=0.1)}), pre)['passed'] is True
    print('4 smoke verdict: passes without SynthER groups, still requires SynthER runs when a group uses SynthER')


def _fake_repo(values, drop=None, incomplete=None):
    root = Path(tempfile.mkdtemp())
    (root / 'analysis').mkdir()
    for f in ('j014_matrix_merged.json', 'j017c_screen.json'):
        shutil.copy(str(REPO / 'analysis' / f), str(root / 'analysis' / f))
    jobs = dict(otdf_v2='j018a_otdfv2_s3129', otdf_c_v2='j018a_otdfcv2_s3129', rho0_v2='j018a_rho0v2_s3129')
    for g, job in jobs.items():
        rows = [dict(run='%s__%d__s3129' % (g, i), task=t, group=g, seed=3129, last5=values[g][i])
                for i, t in enumerate(TASKS) if (g, t) != drop]
        out = root / 'results' / job / 'files/code/outputs'
        out.mkdir(parents=True)
        s = dict(job=job, complete=job != incomplete, failures=[] if job != incomplete else [dict(run='x', state='failed')],
                 runs=rows)
        (out / 'summary.json').write_text(json.dumps(s), encoding='utf-8')
    return root


def _run_merge(root, *extra):
    p = subprocess.run([sys.executable, '-I', str(REPO / 'analysis_tools/j018_merge.py'), '--repo', str(root)] + list(extra),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return p.returncode, p.stdout


def check_merge():
    base = [50.0, 40.0, 30.0, 45.0, 60.0, 35.0]
    # pass: higher mean, 4 tasks at or above (two ties count as at or above)
    v = dict(otdf_v2=base, otdf_c_v2=[60.0, 40.0, 30.0, 46.0, 55.0, 34.0], rho0_v2=[70.0, 40.0, 55.0, 44.0, 50.0, 36.0])
    root = _fake_repo(v)
    try:
        rc, out = _run_merge(root)
        assert rc == 0, out
        r = json.loads((root / 'analysis/j018_pre.json').read_text(encoding='utf-8'))
        vd = r['verdict']
        assert vd['criterion1'] and vd['tasks_at_or_above'] == 4 and vd['criterion2'] and vd['continue_on_fixed_code']
        m = json.loads((REPO / 'analysis/j014_matrix_merged.json').read_text(encoding='utf-8'))['matrix']
        t0 = TASKS[0]
        row = [x for x in r['per_task'] if x['task'] == t0][0]
        assert abs(row['otdf_v2_old'] - m[t0]['rho80']['3129']['last5']) < 1e-12
        assert abs(row['otdf_v2_fix_effect'] - (50.0 - m[t0]['rho80']['3129']['last5'])) < 1e-9
        assert abs(r['differences']['otdf_v2_minus_rho0_v2']['per_task']['hopfootm'] - (50.0 - 70.0)) < 1e-12
    finally:
        shutil.rmtree(str(root))
    # fail on criterion 2: higher mean but only 3 tasks at or above
    v2 = dict(v, otdf_c_v2=[90.0, 41.0, 31.0, 44.0, 59.0, 34.0])
    root = _fake_repo(v2)
    try:
        rc, out = _run_merge(root)
        r = json.loads((root / 'analysis/j018_pre.json').read_text(encoding='utf-8'))['verdict']
        assert rc == 0 and r['criterion1'] and r['tasks_at_or_above'] == 3 and not r['continue_on_fixed_code'], out
    finally:
        shutil.rmtree(str(root))
    # fail on criterion 1: 4 tasks at or above but a lower mean
    v3 = dict(v, otdf_c_v2=[50.0, 40.0, 30.0, 45.0, 20.0, 10.0])
    root = _fake_repo(v3)
    try:
        rc, out = _run_merge(root)
        r = json.loads((root / 'analysis/j018_pre.json').read_text(encoding='utf-8'))['verdict']
        assert rc == 0 and not r['criterion1'] and r['tasks_at_or_above'] == 4 and not r['continue_on_fixed_code'], out
    finally:
        shutil.rmtree(str(root))
    # a missing cell or an incomplete job -> no verdict, exit 2; --partial still prints
    for kw in (dict(drop=('rho0_v2', TASKS[2])), dict(incomplete='j018a_otdfcv2_s3129')):
        root = _fake_repo(v, **kw)
        try:
            rc, out = _run_merge(root)
            assert rc == 2 and 'INCOMPLETE' in out and not (root / 'analysis/j018_pre.json').exists(), out
            rc, out = _run_merge(root, '--partial')
            assert rc == 0 and 'partial:' in out, out
        finally:
            shutil.rmtree(str(root))
    print('5 merge: pass, fail on either criterion, missing cell, incomplete job and --partial behave as registered')


if __name__ == '__main__':
    check_official_file()
    check_sources()
    check_staged()
    check_smoke_verdict()
    check_merge()
    print('all checks passed')
