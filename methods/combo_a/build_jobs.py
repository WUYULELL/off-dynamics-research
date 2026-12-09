"""Generates the combo-A study: src/tasks.json and the job folders (see research/PLAN.md, j017 entries).

    python methods/combo_a/build_jobs.py [--pilot-dest staging|jobs] [--only smoke|pilot]

* src/tasks.json is built from the repository: the six phase-2 screening tasks of methods/adaptive_source/src/tasks.json,
  the official OTDF yaml configs, and the j013c manifests (official OT cost files computed on the server, with the
  digests of the source / target [s, a, s'] rows they belong to). The cost files themselves stay on the server
  (~/auto_jobs/j013c_adapt_preflight/code/costlogs/) and are read there.
* jobs/j017_comboa_smoke/      smoke test (all 6 tasks preflighted, every group for 3k steps, SynthER for 2k steps,
                               and two 10k-step runs of the official groups compared with j014's first evaluation).
* <pilot-dest>/j017a_<task>_s<seed>/  screening, one folder per (task, seed), seeds 3129-3131: SynthER + 6 groups x 1M steps.
Every job folder gets code/ (a copy of src/ plus config.json and MANIFEST.json with file hashes) and job.json.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
SRC = HERE / 'src'
REPO = HERE.parents[1]

SEED_ORIGIN = 3129
PILOT_SEEDS = [3129, 3130, 3131]          # 2026-12-09: user asked for 3 screening seeds

GROUPS = [
    dict(name='otdf', proportion=0.8),                                         # official OTDF (paper code)
    dict(name='otdf_fix', proportion=0.8, fixed_awr=True),                     # diagnostic: per-row AWR weights
    dict(name='otdf_s', proportion=0.8, synth=dict(ratio=0.5)),                # + SynthER target upsampling
    dict(name='otdf_c', proportion=0.8, coteach=dict(forget_rate=0.8, ramp_steps=100000)),   # + co-teaching
    dict(name='otdf_sc', proportion=0.8, synth=dict(ratio=0.5),
         coteach=dict(forget_rate=0.8, ramp_steps=100000)),                    # combo A (registered candidate)
    dict(name='otdf_p16', proportion=0.16),                                    # control: same source rows, OT order
]

SYNTHER_FULL = dict(steps=100000, batch=256, lr=3e-4, width=1024, depth=6, num_samples=1000000, sample_steps=128,
                    sample_batch=100000, diag=dict(memo_samples=5000, sim_samples=1000))
TRAIN_FULL = dict(steps=1000000, eval_every=10000, eval_episodes=10, save_last=5, eval_max_steps=1000)
RUNNER = dict(max_per_gpu=6, mem_limit=0.75, mem_estimate_gb=dict(train=3.0, synther=3.5), external_retry_max=3,
              launch_gap_seconds=20, oom_cooldown_seconds=300)


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_tasks_json():
    import yaml
    old = read_json(REPO / 'methods/adaptive_source/src/tasks.json')
    outs = REPO / 'results/j013c_adapt_preflight/files/code/outputs'
    cost = read_json(outs / 'COST_MANIFEST.json')['tasks']
    prep = read_json(outs / 'PREPARED_MANIFEST.json')
    source = {}
    for robot, s in old['source'].items():
        d = prep['source'][robot]
        assert d['sha256'] == s['sha256']
        source[robot] = dict(path='~/%s/%s' % (s['server_dir'], s['file']), sha256=s['sha256'], rows=d['digest']['rows'],
                             sas_sha256=d['digest']['features_sas']['sha256'])
    tasks = []
    for t in old['tasks']:
        if not t['screening']:
            continue
        c = cost[t['id']]
        assert c['source_sas_sha256'] == source[t['robot']]['sas_sha256'] and c['source_rows'] == source[t['robot']]['rows']
        assert c['settings'] == dict(dtype='float16', cost='cosine', scale_cost='max_cost', threshold=1e-09,
                                     max_iterations=100, chunk=10000)
        cfg_path = REPO / 'methods/adaptive_source/src' / t['otdf_config']
        cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
        xml = 'assets/' + Path(t['xml']).name
        assert sha256_file(SRC / xml) == t['xml_sha256']
        tasks.append(dict(id=t['id'], short=t['short'], robot=t['robot'], source_effect=t['source_effect'],
                          target_file=t['target_file'], target_sha256=t['target_sha256'],
                          target_location=t['target_location'], target_rows=c['target_rows'],
                          target_sas_sha256=c['target_sas_sha256'], cost_file=Path(c['cost_relpath']).name,
                          cost_sha256=c['cost_sha256'], xml=xml, xml_sha256=t['xml_sha256'],
                          score_min=t['score_min'], score_max=t['score_max'], reg_weight=t['reg_weight'],
                          otdf_key=t['otdf_key'], otdf_config_file=t['otdf_config'],
                          otdf_config_sha256=sha256_file(cfg_path), otdf_config=cfg))
    assert len(tasks) == 6
    spec = dict(note='Six phase-2 screening tasks (research/PLAN.md). Source = D4RL medium-v2 (d4rl 1.1 qlearning rows); '
                     'target = ODRL 5k-step files (official OTDF call_tar_dataset rows); OT cost = official solve_ot run '
                     'by j013c_adapt_preflight on the server (float16 / cosine / max_cost / Sinkhorn 1e-9, 100 it.). '
                     'otdf_config = official yaml (commit 41e2e62). Generated by methods/combo_a/build_jobs.py.',
                source=source, robots=old['robots'], odrl_archive='~/%s' % old['odrl_archive']['file'],
                odrl_extra_raw_dir='~/%s' % old['odrl_extra_raw_dir'],
                cost_dir='~/auto_jobs/j013c_adapt_preflight/code/costlogs', tasks=tasks)
    write_json(SRC / 'tasks.json', spec)
    return spec


def references(spec):
    """j014 Last5 of BC, rho0 (OTDF code, no source) and rho80 (official OTDF) for the pilot seeds."""
    m = read_json(REPO / 'analysis/j014_matrix_merged.json')['matrix']
    out = {}
    for t in spec['tasks']:
        out[t['id']] = {}
        for seed in PILOT_SEEDS:
            out[t['id']][str(seed)] = dict((g, m[t['id']][g][str(seed)]['last5']) for g in ('BC', 'rho0', 'rho80'))
    return out


def copy_code(dst, cfg):
    if dst.exists():
        raise FileExistsError('%s exists; job folders are never overwritten' % dst)
    shutil.copytree(str(SRC), str(dst), ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'outputs', 'runs', 'data'))
    write_json(dst / 'config.json', cfg)
    files = sorted(p for p in dst.rglob('*') if p.is_file() and p.name != 'MANIFEST.json')
    write_json(dst / 'MANIFEST.json', dict((str(p.relative_to(dst)), sha256_file(p)) for p in files))


def job_json(job_id, description, hypothesis, max_hours, parent):
    return dict(job_id=job_id, description=description, hypothesis=hypothesis, gpus=1, max_hours=max_hours, retries=1,
                conda_env='offdynamics38', result_dirs=['outputs'], approved_by_user=False, created_by='claude',
                parent_job=parent)


def build_smoke(spec, ref):
    job = 'j017_comboa_smoke'
    groups = json.loads(json.dumps(GROUPS))
    for g in groups:
        if g.get('coteach'):
            g['coteach']['ramp_steps'] = 1000           # reach the final forget rate inside the short runs
    walk = 'walker2d-morph-leg-hard'
    cfg = dict(job=job, kind='smoke', tasks=['hopper-kinematic-legjnt-medium'], seeds=[3129], seed_origin=SEED_ORIGIN,
               groups=groups, train=dict(steps=3000, eval_every=3000, eval_episodes=2, save_last=1, eval_max_steps=300),
               synther=dict(steps=2000, batch=256, lr=3e-4, width=1024, depth=6, num_samples=20000, sample_steps=32,
                            sample_batch=20000, diag=dict(memo_samples=2000, sim_samples=200)),
               extra_runs=[dict(id='fid_rho80__walklegh__s3129', task=walk, seed=3129, group=dict(name='otdf', proportion=0.8),
                                train=dict(steps=10000, eval_every=10000, eval_episodes=10, save_last=0, eval_max_steps=1000),
                                expect_first_eval=35.1972),
                           dict(id='fid_rho0__walklegh__s3129', task=walk, seed=3129, group=dict(name='otdf_rho0', proportion=0.0),
                                train=dict(steps=10000, eval_every=10000, eval_episodes=10, save_last=0, eval_max_steps=1000),
                                expect_first_eval=38.9774)],
               preflight_tasks=[t['id'] for t in spec['tasks']],
               reference={},          # 3k-step runs are not compared with Last5; the fidelity runs carry their own reference
               full_estimate=dict(points=100, eval_episodes=10, vae_and_load_hours=0.15, synther_hours=0.4))
    cfg.update(json.loads(json.dumps(RUNNER)))
    cfg['launch_gap_seconds'] = 10
    cfg['oom_cooldown_seconds'] = 120
    d = REPO / 'jobs' / job
    copy_code(d / 'code', cfg)
    write_json(d / 'job.json', job_json(
        job, '组合A（OTDF + SynthER 目标数据扩增 + 双网络小损失筛选）冒烟测试：6 个任务的数据 / OT 代价 / 环境预检；'
             'hopper 腿关节上 6 组各 3000 步、SynthER 2000 步；walker 形态腿上官方 OTDF ρ80 / ρ0 各 1 万步，与 j014 同种子第一个评估点逐位核对；估计完整任务耗时。',
        '见 research/PLAN.md 的 j017_comboa_smoke 登记（通过 = 预检 + 全部 run 完成 + SynthER 数值有限）。', 2.0, None))
    return d


def build_pilot(spec, ref, dest, seeds=None):
    made = []
    for t in spec['tasks']:
        for seed in (seeds or PILOT_SEEDS):
            job = 'j017a_%s_s%d' % (t['short'], seed)
            cfg = dict(job=job, kind='pilot', tasks=[t['id']], seeds=[seed], seed_origin=SEED_ORIGIN,
                       groups=json.loads(json.dumps(GROUPS)), train=dict(TRAIN_FULL), synther=json.loads(json.dumps(SYNTHER_FULL)),
                       preflight_tasks=[t['id']], reference={t['id']: {str(seed): ref[t['id']][str(seed)]}})
            cfg.update(json.loads(json.dumps(RUNNER)))
            d = REPO / dest / job
            copy_code(d / 'code', cfg)
            write_json(d / 'job.json', job_json(
                job, '组合A筛查（research/PLAN.md j017a 登记）：%s × 种子 %d × {otdf, otdf_fix, otdf_s, otdf_c, otdf_sc, otdf_p16}；'
                     'OTDF 官方超参数（每域 128 条、ρ80、权重开启、CVAE 1 万步、100 万步、每 1 万步评估 10 回合）；SynthER 10 万步、'
                     '100 万条合成目标数据、目标批次一半来自合成数据；小损失筛选遗忘率 0.8（前 10 万步线性增加）。' % (t['id'], seed),
                '判定见 research/PLAN.md 的 j017a 登记（12 个任务全部结束后由 analysis_tools/j017_merge.py 统一判定）。',
                23.0, 'j017_comboa_smoke'))
            made.append(d)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot-dest', default='staging', choices=['staging', 'jobs'])
    ap.add_argument('--only', choices=['smoke', 'pilot'])
    ap.add_argument('--pilot-seeds', type=int, nargs='*', help='only these screening seeds (folders that exist are never rebuilt)')
    args = ap.parse_args()
    spec = make_tasks_json()
    ref = references(spec)
    if args.only in (None, 'smoke'):
        print('smoke:', build_smoke(spec, ref).relative_to(REPO))
    if args.only in (None, 'pilot'):
        for d in build_pilot(spec, ref, args.pilot_dest, args.pilot_seeds):
            print('pilot:', d.relative_to(REPO))


if __name__ == '__main__':
    main()
