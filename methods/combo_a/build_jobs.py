"""Generates the combo-A study: src/tasks.json and the job folders (see research/PLAN.md, j017 entry and amendments).

    python methods/combo_a/build_jobs.py --only smoke                     # jobs/j017_comboa_smoke/ (already generated)
    python methods/combo_a/build_jobs.py --only pre [--dest staging]      # pre-experiment j017b, seed 3129
    python methods/combo_a/build_jobs.py --only expand [--dest staging]   # (superseded by screen2) original j017c design,
                                                                          # refused until analysis/j017_pre.json says expand
    python methods/combo_a/build_jobs.py --only confirm [--dest staging]  # j017d confirmation, PLAN amendment 5:
                                                                          # seeds 3134-3138 x {otdf_c, otdf, rho0, otdf_p16}
    python methods/combo_a/build_jobs.py --only screen2 [--dest staging]  # j017c as registered in PLAN amendment 4:
                                                                          # otdf_c x6 and otdf_p16 x6 at seed 3130, otdf_c
                                                                          # on walklegh / walkg05 at seed 3129; 40 h limit

* src/tasks.json is built from the repository: the six phase-2 screening tasks of methods/adaptive_source/src/tasks.json,
  the official OTDF yaml configs, and the j013c manifests (official OT cost files computed on the server, with the
  digests of the source / target [s, a, s'] rows they belong to). The cost files themselves stay on the server
  (~/auto_jobs/j013c_adapt_preflight/code/costlogs/) and are read there.
* jobs/j017_comboa_smoke/      smoke test (all 6 tasks preflighted, every group for 3k steps, SynthER for 2k steps,
                               and two 10k-step runs of the official groups compared with j014's first evaluation).
* <dest>/j017b_*_s3129/ (pre-experiment) and <dest>/j017c_*_s3130/ (expansion): four single-GPU folders per stage.
  Three folders hold one source-harmful and one source-beneficial task x {otdf_s, otdf_c, otdf_sc} (two SynthER runs
  and six training runs); the fourth holds the six tasks x otdf (official OTDF, also the reproduction check against
  j014 rho80). The diagnostic groups otdf_fix and otdf_p16 are kept for the confirmation stage.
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

GROUPS = [
    dict(name='otdf', proportion=0.8),                                         # official OTDF (paper code)
    dict(name='otdf_fix', proportion=0.8, fixed_awr=True),                     # diagnostic: per-row AWR weights
    dict(name='otdf_s', proportion=0.8, synth=dict(ratio=0.5)),                # + SynthER target upsampling
    dict(name='otdf_c', proportion=0.8, coteach=dict(forget_rate=0.8, ramp_steps=100000)),   # + co-teaching
    dict(name='otdf_sc', proportion=0.8, synth=dict(ratio=0.5),
         coteach=dict(forget_rate=0.8, ramp_steps=100000)),                    # combo A (registered candidate)
    dict(name='otdf_p16', proportion=0.16),                                    # control: same source rows, OT order
    dict(name='rho0', proportion=0.0),                                         # control: no source data (j014 rho0)
]
MODULE_GROUPS = ['otdf_s', 'otdf_c', 'otdf_sc']
# one source-harmful and one source-beneficial task per GPU; hopper tasks are spread over two GPUs
PAIRS = [('hopper-kinematic-footjnt-medium', 'walker2d-kinematic-thighjnt-hard'),
         ('walker2d-gravity-2.0', 'hopper-kinematic-legjnt-medium'),
         ('walker2d-morph-leg-hard', 'walker2d-gravity-0.5')]
STAGES = {
    'pre': dict(prefix='j017b', seed=3129, parent='j017_comboa_smoke', title='组合A预实验',
                rule='判定见 research/PLAN.md 的 j017 登记补记二：4 个任务包全部结束后运行 '
                     'analysis_tools/j017_merge.py --stage pre，按登记规则决定是否扩大。'),
    'expand': dict(prefix='j017c', seed=3130, parent='j017b_otdf6_s3129', title='组合A扩大筛查',
                   rule='判定见 research/PLAN.md 的 j017 登记补记二：j017b、j017c 全部结束后运行 '
                        'analysis_tools/j017_merge.py --stage screen，对预实验选定的候选按两条标准判定。'),
}

# PLAN j017 amendment 4 (2026-12-13): the user skipped the rerun of the timed-out pack and chose otdf_c as the candidate
# (SynthER dropped) with the otdf_p16 control. The OTDF baseline is j014 rho80 (reproduced bit for bit in j017b).
SCREEN2 = dict(prefix='j017c', parent='j017b_otdf6_s3129', title='组合A筛查（候选 otdf_c）', max_hours=40.0,
               rule='判定见 research/PLAN.md 的 j017 登记补记四：三个任务包全部结束后运行 analysis_tools/j017c_merge.py。',
               packs=[('otdfc', 3130, ['otdf_c'], None),
                      ('p16', 3130, ['otdf_p16'], None),
                      ('otdfc_fill', 3129, ['otdf_c'], ['walker2d-morph-leg-hard', 'walker2d-gravity-0.5'])])

# PLAN j017 amendment 5 (2026-12-14): confirmation with seeds never used before; one single-GPU pack per (seed, group),
# six tasks each, started seed by seed. No j014 references exist for these seeds, so the packs carry none.
CONFIRM = dict(prefix='j017d', parent='j017c_otdfc_s3130', title='组合A确认（候选 otdf_c）', max_hours=40.0,
               seeds=[3134, 3135, 3136, 3137, 3138],
               groups=[('otdfc', 'otdf_c'), ('otdf', 'otdf'), ('rho0', 'rho0'), ('p16', 'otdf_p16')],
               rule='判定见 research/PLAN.md 的 j017 登记补记五：20 个任务包全部结束后运行 analysis_tools/j017d_merge.py。')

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


def references(spec, seeds):
    """j014 Last5 of BC, rho0 (OTDF code, no source) and rho80 (official OTDF) for the given seeds."""
    m = read_json(REPO / 'analysis/j014_matrix_merged.json')['matrix']
    out = {}
    for t in spec['tasks']:
        out[t['id']] = dict((str(seed), dict((g, m[t['id']][g][str(seed)]['last5']) for g in ('BC', 'rho0', 'rho80')))
                            for seed in seeds)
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


def group_cfg(name):
    return json.loads(json.dumps([g for g in GROUPS if g['name'] == name][0]))


def stage_packs(spec):
    """(tag, tasks, groups) for the four single-GPU folders of a stage."""
    by_id = dict((t['id'], t) for t in spec['tasks'])
    flat = [t for pair in PAIRS for t in pair]
    assert sorted(flat) == sorted(by_id), 'PAIRS must cover the six tasks exactly once'
    for a, b in PAIRS:
        assert sorted([by_id[a]['source_effect'], by_id[b]['source_effect']]) == ['beneficial', 'harmful'], (a, b)
    packs = [('_'.join(by_id[t]['short'] for t in pair), list(pair), list(MODULE_GROUPS)) for pair in PAIRS]
    packs.append(('otdf6', [t['id'] for t in spec['tasks']], ['otdf']))
    return packs


def build_stage(spec, ref, stage, dest):
    st = STAGES[stage]
    seed = st['seed']
    root = Path(dest) if Path(dest).is_absolute() else REPO / dest
    made = []
    for tag, tasks, groups in stage_packs(spec):
        job = '%s_%s_s%d' % (st['prefix'], tag, seed)
        cfg = dict(job=job, kind='pilot', stage=stage, tasks=tasks, seeds=[seed], seed_origin=SEED_ORIGIN,
                   groups=[group_cfg(g) for g in groups], train=dict(TRAIN_FULL),
                   synther=json.loads(json.dumps(SYNTHER_FULL)), preflight_tasks=list(tasks),
                   reference=dict((t, {str(seed): ref[t][str(seed)]}) for t in tasks))
        cfg.update(json.loads(json.dumps(RUNNER)))
        d = root / job
        copy_code(d / 'code', cfg)
        synth = any(group_cfg(g).get('synth') for g in groups)
        desc = '%s（research/PLAN.md j017 登记补记二）：种子 %d；%s × {%s}，%d 个训练 run%s；OTDF 官方超参数（每域 128 条、ρ80、' \
               '权重开启、CVAE 1 万步、100 万步、每 1 万步评估 10 回合）' % (
                   st['title'], seed, '、'.join(tasks), ', '.join(groups), len(tasks) * len(groups),
                   '、%d 个 SynthER run' % len(tasks) if synth else '')
        if synth:
            desc += '；SynthER 10 万步、100 万条合成目标数据、目标批次一半来自合成数据；小损失筛选遗忘率 0.8（前 10 万步线性增加）'
        else:
            desc += '；本任务包也是与 j014 ρ80 同种子 Last5 的复现核对'
        write_json(d / 'job.json', job_json(job, desc + '。', st['rule'], 23.0, st['parent']))
        made.append(d)
    return made


def build_screen2(spec, ref, dest):
    st = SCREEN2
    root = Path(dest) if Path(dest).is_absolute() else REPO / dest
    all_tasks = [t['id'] for t in spec['tasks']]
    made = []
    for tag, seed, groups, tasks in st['packs']:
        tasks = list(tasks) if tasks else list(all_tasks)
        assert set(tasks) <= set(all_tasks), tasks
        job = '%s_%s_s%d' % (st['prefix'], tag, seed)
        cfg = dict(job=job, kind='pilot', stage='screen2', tasks=tasks, seeds=[seed], seed_origin=SEED_ORIGIN,
                   groups=[group_cfg(g) for g in groups], train=dict(TRAIN_FULL),
                   synther=json.loads(json.dumps(SYNTHER_FULL)), preflight_tasks=list(tasks),
                   reference=dict((t, {str(seed): ref[t][str(seed)]}) for t in tasks))
        cfg.update(json.loads(json.dumps(RUNNER)))
        d = root / job
        copy_code(d / 'code', cfg)
        desc = '%s（research/PLAN.md j017 登记补记四）：种子 %d；%s × {%s}，%d 个训练 run；OTDF 官方超参数（每域 128 条、ρ80、' \
               '权重开启、CVAE 1 万步、100 万步、每 1 万步评估 10 回合）；小损失筛选遗忘率 0.8（前 10 万步线性增加）；' \
               'otdf_p16 只按 OT 排名保留 16%% 源样本。' % (
                   st['title'], seed, '、'.join(tasks), ', '.join(groups), len(tasks) * len(groups))
        write_json(d / 'job.json', job_json(job, desc, st['rule'], st['max_hours'], st['parent']))
        made.append(d)
    return made


def build_confirm(spec, dest):
    st = CONFIRM
    root = Path(dest) if Path(dest).is_absolute() else REPO / dest
    tasks = [t['id'] for t in spec['tasks']]
    made = []
    for seed in st['seeds']:
        for tag, gname in st['groups']:
            job = '%s_%s_s%d' % (st['prefix'], tag, seed)
            cfg = dict(job=job, kind='pilot', stage='confirm', tasks=list(tasks), seeds=[seed], seed_origin=SEED_ORIGIN,
                       groups=[group_cfg(gname)], train=dict(TRAIN_FULL), synther=json.loads(json.dumps(SYNTHER_FULL)),
                       preflight_tasks=list(tasks), reference={})
            cfg.update(json.loads(json.dumps(RUNNER)))
            d = root / job
            copy_code(d / 'code', cfg)
            what = dict(otdf_c='候选：OTDF + 小损失筛选（遗忘率 0.8，前 10 万步线性增加）', otdf='OTDF（ρ80）',
                        rho0='同一代码、源数据比例 0（不用源数据）', otdf_p16='只按 OT 排名保留 16% 源样本')[gname]
            desc = '%s（research/PLAN.md j017 登记补记五）：种子 %d；%s × 6 个任务；%s；OTDF 官方超参数（每域 128 条、权重开启、' \
                   'CVAE 1 万步、100 万步、每 1 万步评估 10 回合）。' % (st['title'], seed, gname, what)
            write_json(d / 'job.json', job_json(job, desc, st['rule'], st['max_hours'], st['parent']))
            made.append(d)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', required=True, choices=['smoke', 'pre', 'expand', 'screen2', 'confirm'])
    ap.add_argument('--dest', default='staging', choices=['staging', 'jobs'], help='where the pre / expand folders go')
    args = ap.parse_args()
    if args.only == 'expand':
        p = REPO / 'analysis' / 'j017_pre.json'
        if not p.is_file() or not read_json(p)['verdict'].get('expand'):
            raise SystemExit('refused: analysis/j017_pre.json is missing or its registered rule says not to expand '
                             '(run analysis_tools/j017_merge.py --stage pre after the four j017b jobs)')
    spec = make_tasks_json()
    ref = references(spec, sorted(s['seed'] for s in STAGES.values()))
    if args.only == 'smoke':
        print('smoke:', build_smoke(spec, ref).relative_to(REPO))
    elif args.only == 'confirm':
        for d in build_confirm(spec, args.dest):
            print('confirm: %s' % d.relative_to(REPO))
    elif args.only == 'screen2':
        for d in build_screen2(spec, ref, args.dest):
            print('screen2: %s' % d.relative_to(REPO))
    else:
        for d in build_stage(spec, ref, args.only, args.dest):
            print('%s: %s' % (args.only, d.relative_to(REPO)))


if __name__ == '__main__':
    main()
