"""Generates j018: combo A on the fixed official OTDF (upstream commit 92099c9), see research/PLAN.md (j018 entry).

    python methods/combo_a_v2/build_jobs.py --only smoke      # staging/j018_smoke/          (gate of the kit)
    python methods/combo_a_v2/build_jobs.py --only pre        # staging/j018a_<tag>_s3129/   (three single-GPU packs)

Upstream fixed the policy loss of OTDF on 2026-11-23 (Policy.bc_loss keepdim=True: each row's BC loss is weighted by its
own exp-advantage). Every OTDF-family result of j013-j017 used commit 41e2e62, where the product broadcast to (B, B).
src/ is combo_a's src/ with otdf_official/algo/OTDF.py replaced by the upstream file of 92099c9 (byte for byte),
ca_common.OTDF_PY_SHA256 updated, ca_agent.py rewritten for the (B, 1) shapes (OTDFFixedAWR removed, co-teaching policy
loss per row on the selected rows, shape asserts, a per-row self-check in make_agent) and summarize.py's smoke verdict
no longer requiring SynthER runs when no group uses SynthER. tasks.json is combo_a's (same data, same cost files).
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
UPSTREAM_COMMIT = '92099c986af4761c80d56aa960cd1664e29cc102'
OTDF_PY_SHA256 = '06a4c2fc522da045e6e422d163b325fa1f9e12d4ecf4d0fd0f8ca8384bf8a51c'   # algo/OTDF.py at 92099c9
OLD_OTDF_PY_SHA256 = 'af78c07d83abc5ca41e8e80581e788d91fa6d46f53b1078920dc5f4f88fcc898'   # algo/OTDF.py at 41e2e62

GROUPS = [
    dict(name='otdf_v2', proportion=0.8),                                          # official OTDF, fixed (92099c9)
    dict(name='otdf_c_v2', proportion=0.8, coteach=dict(forget_rate=0.8, ramp_steps=100000)),   # + co-teaching
    dict(name='rho0_v2', proportion=0.0),                                          # same code, no source data
    dict(name='otdf_p16_v2', proportion=0.16),                                     # same source rows as otdf_c_v2, OT order
]
PRE = dict(prefix='j018a', seed=3129, parent='j018_smoke', title='组合A修复版预实验', max_hours=40.0,
           packs=[('otdfv2', 'otdf_v2'), ('otdfcv2', 'otdf_c_v2'), ('rho0v2', 'rho0_v2')],
           rule='判定见 research/PLAN.md 的 j018 登记：三个任务包全部结束后运行 analysis_tools/j018_merge.py --repo .。')

SYNTHER_FULL = dict(steps=100000, batch=256, lr=3e-4, width=1024, depth=6, num_samples=1000000, sample_steps=128,
                    sample_batch=100000, diag=dict(memo_samples=5000, sim_samples=1000))      # unused: no group uses SynthER
TRAIN_FULL = dict(steps=1000000, eval_every=10000, eval_episodes=10, save_last=5, eval_max_steps=1000)
RUNNER = dict(max_per_gpu=6, mem_limit=0.75, mem_estimate_gb=dict(train=3.0, synther=3.5), external_retry_max=3,
              launch_gap_seconds=20, oom_cooldown_seconds=300)
WHAT = dict(otdf_v2='OTDF 官方修复版（上游 92099c9，ξ = 0.8）',
            otdf_c_v2='候选：修复版 OTDF + 小损失筛选（遗忘率 0.8，前 10 万步线性增加；策略 loss 在选中的行上逐行加权）',
            rho0_v2='修复版同一代码、源数据比例 0（不用源数据）',
            otdf_p16_v2='修复版 OTDF，只按 OT 排名保留 16% 源样本')


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_sources():
    """The vendored official file is upstream 92099c9, and the data spec is combo_a's."""
    assert sha256_file(SRC / 'otdf_official/algo/OTDF.py') == OTDF_PY_SHA256, 'src/otdf_official/algo/OTDF.py is not 92099c9'
    assert sha256_file(REPO / 'methods/combo_a/src/otdf_official/algo/OTDF.py') == OLD_OTDF_PY_SHA256
    assert (SRC / 'tasks.json').read_bytes() == (REPO / 'methods/combo_a/src/tasks.json').read_bytes(), \
        'tasks.json must be combo_a\'s (same data and cost files)'
    spec = read_json(SRC / 'tasks.json')
    assert len(spec['tasks']) == 6
    return spec


def group_cfg(name):
    return json.loads(json.dumps([g for g in GROUPS if g['name'] == name][0]))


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


def build_smoke(spec, dest):
    job = 'j018_smoke'
    groups = [group_cfg(g['name']) for g in GROUPS]
    for g in groups:
        if g.get('coteach'):
            g['coteach']['ramp_steps'] = 1000           # reach the final forget rate inside the short runs
    cfg = dict(job=job, kind='smoke', tasks=['hopper-kinematic-legjnt-medium'], seeds=[3129], seed_origin=SEED_ORIGIN,
               groups=groups, train=dict(steps=3000, eval_every=3000, eval_episodes=2, save_last=1, eval_max_steps=300),
               synther=json.loads(json.dumps(SYNTHER_FULL)), preflight_tasks=[t['id'] for t in spec['tasks']],
               reference={}, upstream_commit=UPSTREAM_COMMIT,
               full_estimate=dict(points=100, eval_episodes=10, vae_and_load_hours=0.15, synther_hours=0.0))
    cfg.update(json.loads(json.dumps(RUNNER)))
    cfg['launch_gap_seconds'] = 10
    cfg['oom_cooldown_seconds'] = 120
    d = (REPO / dest) / job
    copy_code(d / 'code', cfg)
    write_json(d / 'job.json', job_json(
        job, '组合A修复版（OTDF 上游 92099c9）冒烟测试：6 个任务的数据 / OT 代价 / 环境预检；hopper 腿关节 medium、种子 3129 上 '
             'otdf_v2、otdf_c_v2、rho0_v2、otdf_p16_v2 各 3000 步（小损失筛选爬坡缩短为 1000 步）。每个 run 建好 agent 后先做逐行策略 loss 自检'
             '（官方 update_policy 必须等于逐行加权形式、且不同于旧的广播形式），每一步训练都检查各项形状；估计完整任务耗时。',
        '见 research/PLAN.md 的 j018 登记（通过 = 预检 + 全部 run 完成，自检或形状检查失败时 run 失败）。', 2.0, None))
    return d


def build_pre(spec, dest):
    st = PRE
    tasks = [t['id'] for t in spec['tasks']]
    made = []
    for tag, gname in st['packs']:
        job = '%s_%s_s%d' % (st['prefix'], tag, st['seed'])
        cfg = dict(job=job, kind='pilot', stage='pre_v2', tasks=list(tasks), seeds=[st['seed']], seed_origin=SEED_ORIGIN,
                   groups=[group_cfg(gname)], train=dict(TRAIN_FULL), synther=json.loads(json.dumps(SYNTHER_FULL)),
                   preflight_tasks=list(tasks), reference={}, upstream_commit=UPSTREAM_COMMIT)
        cfg.update(json.loads(json.dumps(RUNNER)))
        d = (REPO / dest) / job
        copy_code(d / 'code', cfg)
        desc = '%s（research/PLAN.md j018 登记）：种子 %d；%s × 6 个任务；%s；OTDF 官方超参数（每域 128 条、权重开启、CVAE 1 万步、' \
               '100 万步、每 1 万步评估 10 回合）。' % (st['title'], st['seed'], gname, WHAT[gname])
        write_json(d / 'job.json', job_json(job, desc, st['rule'], st['max_hours'], st['parent']))
        made.append(d)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', required=True, choices=['smoke', 'pre'])
    ap.add_argument('--dest', default='staging', choices=['staging'])
    args = ap.parse_args()
    spec = check_sources()
    if args.only == 'smoke':
        print('smoke:', build_smoke(spec, args.dest).relative_to(REPO))
    else:
        for d in build_pre(spec, args.dest):
            print('pre: %s' % d.relative_to(REPO))


if __name__ == '__main__':
    main()
