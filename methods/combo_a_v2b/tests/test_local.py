"""Local checks of j018b (no torch needed).

    python methods/combo_a_v2b/tests/test_local.py

1. The official OTDF.py is the 92099c9 file of combo_a_v2, and src/ differs from combo_a_v2/src only in the intended
   files; every Python file compiles.
2. ca_agent.py: OTDF-VQ overrides update_policy only and hands the last n_tar rows to the official update; OTDFDiag
   overrides update_policy only; the co-teaching train() is j018a's code plus the read-only diagnostic block; the
   target-slice self-check forks the random state and uses autograd.grad.
3. worker_train.py differs from combo_a_v2 only by the diagnostic window, the flush at evaluation points and the Q/V
   digests.
4. ca_common.finalize_diag and mean_of_records compute the registered statistics.
5. The smoke verdict needs every check (fidelity, Q/V pairs, diagnostics); each failure is caught.
6. The staged folders carry the registered configs; their code/ is src/ byte for byte; the fidelity references are
   the j018a evaluations at 10k steps.
7. analysis_tools/j018b_merge.py applies rules A and B (pass, partial pass, fail, Q/V mismatch, missing cells).
"""
import difflib
import hashlib
import json
import math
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
V2 = REPO / 'methods/combo_a_v2/src'
NEW_SHA = '06a4c2fc522da045e6e422d163b325fa1f9e12d4ecf4d0fd0f8ca8384bf8a51c'
TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')


def check_sources():
    assert sha(SRC / 'otdf_official/algo/OTDF.py') == NEW_SHA == sha(V2 / 'otdf_official/algo/OTDF.py')
    assert files(SRC) == files(V2)
    differ = set(f for f in files(SRC) if (SRC / f).read_bytes() != (V2 / f).read_bytes())
    assert differ == {'ca_agent.py', 'ca_common.py', 'worker_train.py', 'summarize.py', 'run.sh'}, differ
    tmp = Path(tempfile.mkdtemp())
    try:
        for p in sorted(SRC.rglob('*.py')):
            py_compile.compile(str(p), cfile=str(tmp / (p.name + 'c')), doraise=True)
    finally:
        shutil.rmtree(str(tmp))
    print('1 sources: same official file; only the 5 intended files differ from combo_a_v2; all files compile')


def _class_body(text, name):
    start = text.index('\nclass %s(' % name)
    m = re.search(r'\n(class |def )', text[start + 1:])
    return text[start:start + 1 + m.start()] if m else text[start:]


def _method(body, name):
    start = body.index('    def %s(' % name)
    m = re.search(r'\n    def ', body[start + 1:])
    return body[start:start + 1 + m.start()] if m else body[start:]


def check_agent():
    new = (SRC / 'ca_agent.py').read_text(encoding='utf-8')
    old = (V2 / 'ca_agent.py').read_text(encoding='utf-8')
    vq = _class_body(new, 'OTDFValueOnly')
    diag = _class_body(new, 'OTDFDiag')
    assert re.findall(r'\n    def (\w+)\(', vq) == ['__init__', 'update_policy']
    assert re.findall(r'\n    def (\w+)\(', diag) == ['__init__', 'update_policy']
    assert 'return OTDF.update_policy(self, advantage_batch[-k:], state_batch[-k:], action_batch[-k:])' in vq
    assert 'k = self.n_tar' in vq and "self.n_src_expected = int(self.n_tar * float(config['proportion']))" in vq
    assert 'actor_uses_source=False' in vq and 'actor_uses_source=True' in diag
    assert 'return OTDF.update_policy(self, advantage_batch, state_batch, action_batch)' in diag
    # co-teaching: training code of j018a plus the read-only diagnostic block, nothing else
    tr_new = _method(_class_body(new, 'OTDFCoTeach'), 'train')
    tr_old = _method(_class_body(old, 'OTDFCoTeach'), 'train')
    block = ('        if self._diag_on():\n'
             '            src_rows = torch.zeros(n, 1, device=dev)\n'
             '            src_rows[:n_src] = 1.0\n'
             '            self._diag_add(adv.detach(), exp_adv, bc.detach(), src_rows * m_pi, (1.0 - src_rows) * m_pi,\n'
             '                           src_rows * (1.0 - m_pi), n)\n')
    assert tr_new.count(block) == 1
    assert tr_new.replace(block, '') == tr_old, 'co-teaching training code changed beyond the diagnostic block'
    assert _method(_class_body(new, 'OTDFCoTeach'), 'ct_stats') == _method(_class_body(old, 'OTDFCoTeach'), 'ct_stats')
    chk = new.split('def check_target_only_actor')[1].split('\ndef ')[0]
    assert 'torch.random.fork_rng(devices=devices)' in chk and 'torch.autograd.grad(' in chk
    assert chk.count('torch.manual_seed(97)') == 2 and 'for noreg in (True, False):' in chk
    assert 'ref = OTDF.update_policy(agent, adv_t, s_t, a_t)' in chk
    mk = new.split('def make_agent')[1]
    assert "elif actor == 'target_only':\n        agent = OTDFValueOnly(config, device, diag=diag)" in mk
    assert 'vq = check_target_only_actor(agent, device)' in mk
    # the per-row self-check is j018a's
    a = old.split('def check_per_row_policy_loss')[1].split('\ndef ')[0]
    b = new.split('def check_per_row_policy_loss')[1].split('\ndef ')[0]
    assert a.replace('generator. Uses its own CPU generator."""', '') .split('"""')[-1] == \
        b.split('"""')[-1], 'per-row self-check body changed'
    print('2 ca_agent: VQ and OTDFDiag override update_policy only; co-teaching train() = j018a + read-only block')


def check_worker():
    a = (V2 / 'worker_train.py').read_text(encoding='utf-8').splitlines()
    b = (SRC / 'worker_train.py').read_text(encoding='utf-8').splitlines()
    removed = [l for l in difflib.unified_diff(a, b, lineterm='', n=0) if l.startswith('-') and not l.startswith('---')]
    assert removed == ['-    agent = ca_agent.make_agent(group, config, device)',
                       '-    curve, ct_curve = [], []'], removed
    text = '\n'.join(b)
    for needle in ("diag = dict(every=int(job['eval_every']), window=int(job.get('diag_window', 1000)))",
                   'agent = ca_agent.make_agent(group, config, device, diag=diag)',
                   "e['policy_diag'] = agent.diag_flush()", "e['qv_sha256'] = qv_digest()",
                   'policy_diag=diag_curve or None, qv_digests=qv_curve, final_qv_sha256=qv_digest(),',
                   'for net in (agent.q_funcs, agent.target_q_funcs, agent.v_func):'):
        assert needle in text, needle
    # the flush and the digest sit outside the RNG-protected episode rollout and use no random numbers
    ev = text.split('    def evaluate(step):')[1].split('\n    curve,')[0]
    assert ev.index("e['policy_diag']") > ev.index('torch.cuda.set_rng_state_all')
    print('3 worker: only the diagnostic window, the flush at evaluation points and the Q/V digests were added')


def check_finalize():
    sys.path.insert(0, str(SRC))
    try:
        import ca_common
    finally:
        sys.path.pop(0)
    sums = dict(steps=4, critic_rows=920, w_share_step=1.0, wbc_share_step=2.0,
                src_rows=408, src_w=816.0, src_wbc=408.0, src_adv=40.8, src_bc=204.0, src_clamp=4,
                tar_rows=512, tar_w=256.0, tar_wbc=512.0, tar_adv=-51.2, tar_bc=1024.0, tar_clamp=0,
                unused_rows=0, unused_w=0, unused_adv=0, unused_clamp=0)
    d = ca_common.finalize_diag(sums, 10000)
    near = lambda x, y: abs(x - y) < 1e-12
    assert d['step'] == 10000 and d['window_steps'] == 4 and near(d['critic_rows_per_step'], 230)
    assert near(d['actor_src_rows_per_step'], 102) and near(d['actor_tar_rows_per_step'], 128)
    assert near(d['src_row_share'], 408 / 920.) and near(d['w_share_src'], 816 / 1072.) and near(d['w_share_src_stepmean'], 0.25)
    assert near(d['wbc_share_src'], 408 / 920.) and near(d['wbc_share_src_stepmean'], 0.5)
    assert near(d['adv_mean_src'], 0.1) and near(d['adv_mean_tar'], -0.1) and near(d['w_mean_src'], 2.0)
    assert near(d['clamp_frac_src'], 4 / 408.) and d['clamp_frac_tar'] == 0 and near(d['bc_mean_tar'], 2.0)
    assert d['unused_adv_mean_src'] is None and d['unused_src_rows_per_step'] == 0
    vq = dict(sums, src_rows=0, src_w=0, src_wbc=0, src_adv=0, src_bc=0, src_clamp=0, w_share_step=0, wbc_share_step=0,
              unused_rows=408, unused_w=816.0, unused_adv=40.8, unused_clamp=4)
    e = ca_common.finalize_diag(vq, 20000)
    assert e['src_row_share'] == 0 and e['w_share_src'] == 0 and e['adv_mean_src'] is None
    assert near(e['unused_adv_mean_src'], 0.1) and near(e['unused_w_mean_src'], 2.0)
    assert ca_common.finalize_diag(dict(sums, steps=0), 1) is None
    m = ca_common.mean_of_records([d, e, None], last=10)
    assert m['records'] == 2 and near(m['w_share_src'], (816 / 1072. + 0) / 2) and near(m['adv_mean_src'], 0.1)
    assert m['first_step'] == 10000 and m['last_step'] == 20000 and ca_common.mean_of_records([], 10) is None
    assert all(math.isfinite(v) for k, v in d.items() if isinstance(v, float))
    print('4 diagnostics: window statistics and late means computed as registered')


def check_smoke_verdict():
    sys.path.insert(0, str(SRC))
    try:
        import summarize
    finally:
        sys.path.pop(0)
    rec = dict(step=1000, w_share_src=0.3)
    s = dict(runs=[dict(run='a', steps_per_second=40.0), dict(run='b', steps_per_second=40.0)],
             extra_runs=[dict(run='fid_x')], complete=True, synther={},
             fidelity={'fid_x': dict(first_eval=1.0, reference_first_eval=1.0, difference=0.0)},
             qv_digests=dict(a=[[1000, 'h1'], [2000, 'h2']], b=[[1000, 'h1'], [2000, 'h2']]),
             policy_diag_final=dict(a=rec, b=rec, fid_x=rec))
    pre = dict(all_passed=True)
    cfg = dict(job='j018b_smoke', groups=[dict(name='otdf_v2', proportion=0.8)], max_per_gpu=6, full_estimate={},
               train=dict(eval_episodes=2, eval_max_steps=300), qv_pairs=[['a', 'b']],
               extra_runs=[dict(id='fid_x', expect_first_eval=1.0)])
    ok = summarize._smoke(cfg, s, pre)
    assert ok['passed'] is True and all(ok['checks'].values()), ok['checks']
    bad = [dict(s, complete=False),
           dict(s, fidelity={'fid_x': dict(first_eval=1.1, reference_first_eval=1.0, difference=0.1)}),
           dict(s, fidelity={}),
           dict(s, qv_digests=dict(a=[[1000, 'h1'], [2000, 'h2']], b=[[1000, 'h1'], [2000, 'X']])),
           dict(s, qv_digests=dict(a=[], b=[])),
           dict(s, policy_diag_final=dict(a=rec, b=None, fid_x=rec))]
    for x in bad:
        assert summarize._smoke(cfg, x, pre)['passed'] is False
    assert summarize._smoke(cfg, s, dict(all_passed=False))['passed'] is False
    print('5 smoke verdict: passes only with preflight, all runs, fidelity, identical Q/V pairs and diagnostics')


def check_staged():
    expect = {'j018b_vqv2_s3129': ('otdf_vq_v2', 3129), 'j018b_otdfv2_s3130': ('otdf_v2', 3130),
              'j018b_vqv2_s3130': ('otdf_vq_v2', 3130), 'j018b_otdfcv2_s3130': ('otdf_c_v2', 3130),
              'j018b_rho0v2_s3130': ('rho0_v2', 3130), 'j018b_p16v2_s3130': ('otdf_p16_v2', 3130)}
    prop = dict(otdf_v2=0.8, otdf_c_v2=0.8, rho0_v2=0.0, otdf_p16_v2=0.16, otdf_vq_v2=0.8)
    src_files = set(files(SRC))
    for job in list(expect) + ['j018b_smoke']:
        d = REPO / 'staging' / job
        c = json.loads((d / 'code/config.json').read_text(encoding='utf-8'))
        j = json.loads((d / 'job.json').read_text(encoding='utf-8'))
        man = json.loads((d / 'code/MANIFEST.json').read_text(encoding='utf-8'))
        assert set(man) == src_files | {'config.json'}, job
        for rel, h in man.items():
            assert sha(d / 'code' / rel) == h, (job, rel)
            if rel != 'config.json':
                assert (SRC / rel).read_bytes() == (d / 'code' / rel).read_bytes(), (job, rel)
        assert man['otdf_official/algo/OTDF.py'] == NEW_SHA and j['approved_by_user'] is False
        assert c['upstream_commit'] == '92099c986af4761c80d56aa960cd1664e29cc102'
        for g in c['groups'] + [e['group'] for e in c.get('extra_runs', [])]:
            assert g['proportion'] == prop[g['name']] and 'fixed_awr' not in g and not g.get('synth')
            assert (g.get('actor') == 'target_only') == (g['name'] == 'otdf_vq_v2')
            assert bool(g.get('coteach')) == (g['name'] == 'otdf_c_v2')
        if job in expect:
            gname, seed = expect[job]
            assert [g['name'] for g in c['groups']] == [gname] and c['seeds'] == [seed] and c['tasks'] == TASKS
            assert c['train'] == dict(steps=1000000, eval_every=10000, eval_episodes=10, save_last=5, eval_max_steps=1000,
                                      diag_window=1000)
            assert j['max_hours'] == 40.0 and j['parent_job'] == 'j018b_smoke'
        else:
            assert [g['name'] for g in c['groups']] == ['otdf_v2', 'otdf_c_v2', 'rho0_v2', 'otdf_p16_v2', 'otdf_vq_v2']
            assert c['train']['eval_every'] == 1000 and c['train']['diag_window'] == 100 and c['train']['steps'] == 3000
            assert c['qv_pairs'] == [['otdf_vq_v2__hoplegm__s3129', 'otdf_v2__hoplegm__s3129']]
            assert j['max_hours'] == 2.0 and j['parent_job'] is None
            assert [g for g in c['groups'] if g['name'] == 'otdf_c_v2'][0]['coteach']['ramp_steps'] == 1000
            refs = {'otdf_v2': 'j018a_otdfv2_s3129', 'otdf_c_v2': 'j018a_otdfcv2_s3129', 'rho0_v2': 'j018a_rho0v2_s3129'}
            assert len(c['extra_runs']) == 3
            for e in c['extra_runs']:
                g = e['group']['name']
                run = e['id'][len('fid_'):]
                curve = json.loads((REPO / 'results' / refs[g] / 'files/code/outputs/CURVES.json').read_text())[run]
                assert curve[0][0] == 10000 and e['expect_first_eval'] == curve[0][1] and e['seed'] == 3129
                assert e['train'] == dict(steps=10000, eval_every=10000, eval_episodes=10, save_last=0,
                                          eval_max_steps=1000, diag_window=1000)
                if g == 'otdf_c_v2':
                    assert e['group']['coteach'] == dict(forget_rate=0.8, ramp_steps=100000)
    print('6 staged folders: registered configs; code/ equals src/; fidelity references are the j018a values at 10k')


def _fake_repo(vals, qv_bad=False, drop=None):
    """vals[(group, seed)] = six Last5 values."""
    root = Path(tempfile.mkdtemp())
    jobs = {('otdf_v2', 3129): 'j018a_otdfv2_s3129', ('otdf_c_v2', 3129): 'j018a_otdfcv2_s3129',
            ('rho0_v2', 3129): 'j018a_rho0v2_s3129', ('otdf_vq_v2', 3129): 'j018b_vqv2_s3129',
            ('otdf_v2', 3130): 'j018b_otdfv2_s3130', ('otdf_vq_v2', 3130): 'j018b_vqv2_s3130',
            ('otdf_c_v2', 3130): 'j018b_otdfcv2_s3130', ('rho0_v2', 3130): 'j018b_rho0v2_s3130',
            ('otdf_p16_v2', 3130): 'j018b_p16v2_s3130'}
    for (g, seed), job in jobs.items():
        rows = []
        for i, t in enumerate(TASKS):
            if (g, seed, t) == drop:
                continue
            h = 'qv_%d_%d' % (seed, i) if g in ('otdf_v2', 'otdf_vq_v2') else 'other_%s_%d' % (g, i)
            if qv_bad and g == 'otdf_vq_v2' and seed == 3130 and i == 2:
                h = 'different'
            rows.append(dict(run='%s__%d__s%d' % (g, i, seed), task=t, group=g, seed=seed, last5=vals[(g, seed)][i],
                             final_qv_sha256=h))
        out = root / 'results' / job / 'files/code/outputs'
        out.mkdir(parents=True)
        (out / 'summary.json').write_text(json.dumps(dict(job=job, complete=True, failures=[], runs=rows,
                                                          policy_diag_late={})), encoding='utf-8')
    (root / 'analysis').mkdir()
    return root


def _merge(root, *extra):
    p = subprocess.run([sys.executable, '-I', str(REPO / 'analysis_tools/j018b_merge.py'), '--repo', str(root)] + list(extra),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return p.returncode, p.stdout


def _verdict(vals, **kw):
    root = _fake_repo(vals, **kw)
    try:
        rc, out = _merge(root)
        f = root / 'analysis/j018b_screen.json'
        return rc, out, (json.loads(f.read_text(encoding='utf-8')) if f.exists() else None)
    finally:
        shutil.rmtree(str(root))


def check_merge():
    base = [40.0, 35.0, 20.0, 40.0, 60.0, 30.0]
    v = {('otdf_v2', 3129): base, ('otdf_v2', 3130): base,
         ('rho0_v2', 3129): [75.0, 45.0, 58.0, 38.0, 55.0, 34.0], ('rho0_v2', 3130): [75.0, 45.0, 58.0, 38.0, 55.0, 34.0],
         ('otdf_c_v2', 3129): [30.0, 40.0, 36.0, 39.0, 66.0, 35.0], ('otdf_c_v2', 3130): [32.0, 40.0, 38.0, 41.0, 64.0, 33.0],
         ('otdf_vq_v2', 3129): [76.0, 46.0, 59.0, 41.0, 62.0, 35.0], ('otdf_vq_v2', 3130): [74.0, 46.0, 59.0, 41.0, 62.0, 35.0],
         ('otdf_p16_v2', 3130): [50.0, 40.0, 40.0, 40.0, 60.0, 30.0]}
    rc, out, r = _verdict(v)
    assert rc == 0, out
    assert r['rule_a']['criterion1'] and r['rule_a']['tasks_at_or_above'] == 5 and r['rule_a']['decision'].startswith('confirmation')
    assert r['rule_b']['criterion1'] and r['rule_b']['criterion2'] and r['rule_b']['criterion3']
    assert r['rule_b']['decision'].startswith('promoted') and r['qv_identity_seed3130']['identical']
    assert abs(r['differences']['vq_minus_rho0']['per_task']['hoplegm'] - 3.0) < 1e-12
    assert abs(r['differences']['p16_minus_otdf_c_seed3130']['per_task']['hopfootm'] - 18.0) < 1e-12
    # VQ beats OTDF but not rho0
    v2 = dict(v)
    v2[('otdf_vq_v2', 3129)] = v2[('otdf_vq_v2', 3130)] = [70.0, 40.0, 50.0, 41.0, 62.0, 31.0]
    rc, out, r = _verdict(v2)
    assert rc == 0 and not r['rule_b']['criterion3'] and r['rule_b']['decision'].startswith('beats OTDF'), out
    # VQ does not beat OTDF; otdf_c fails criterion 2
    v3 = dict(v)
    v3[('otdf_vq_v2', 3129)] = v3[('otdf_vq_v2', 3130)] = [39.0, 34.0, 19.0, 39.0, 59.0, 29.0]
    v3[('otdf_c_v2', 3129)] = v3[('otdf_c_v2', 3130)] = [90.0, 34.0, 19.0, 39.0, 59.0, 31.0]
    rc, out, r = _verdict(v3)
    assert rc == 0 and r['rule_b']['decision'] == 'not promoted' and r['rule_a']['criterion1'] and not r['rule_a']['criterion2']
    assert r['rule_a']['decision'] == 'stop'
    # Q/V mismatch at seed 3130 -> no verdict B
    rc, out, r = _verdict(v, qv_bad=True)
    assert rc == 0 and r['rule_b']['decision'].startswith('no verdict') and not r['qv_identity_seed3130']['identical']
    # missing cell -> exit 2, no file
    rc, out, r = _verdict(v, drop=('otdf_vq_v2', 3129, TASKS[0]))
    assert rc == 2 and 'INCOMPLETE' in out and r is None, out
    print('7 merge: rules A and B, partial pass, fail, Q/V mismatch and missing cells behave as registered')


if __name__ == '__main__':
    check_sources()
    check_agent()
    check_worker()
    check_finalize()
    check_smoke_verdict()
    check_staged()
    check_merge()
    print('all checks passed')
