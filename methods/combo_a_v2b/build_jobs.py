"""Generates j018b (research/PLAN.md, j018b entry): seed 3130 for the four registered groups and the exploratory
OTDF-VQ group at seeds 3129 and 3130, on the fixed official OTDF (upstream 92099c9).

    python methods/combo_a_v2b/build_jobs.py --only smoke      # staging/j018b_smoke/   (gate of the kit)
    python methods/combo_a_v2b/build_jobs.py --only packs      # staging/j018b_<tag>_s<seed>/   (six single-GPU packs)

src/ is combo_a_v2's src/ (same official OTDF.py, same tasks.json) with ca_agent.py (OTDFDiag, OTDFValueOnly, co-teaching
with diagnostics, the target-slice self-check), ca_common.py (finalize_diag, mean_of_records), worker_train.py
(diagnostic window, Q/V digests), summarize.py (DIAG.json, stricter smoke verdict) and run.sh changed.
The smoke's fidelity runs repeat three j018a runs of seed 3129 for 10k steps with the full configuration; their first
evaluation must equal the j018a value (read here from results/j018a_*/files/code/outputs/CURVES.json).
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
OTDF_PY_SHA256 = '06a4c2fc522da045e6e422d163b325fa1f9e12d4ecf4d0fd0f8ca8384bf8a51c'

GROUPS = [
    dict(name='otdf_v2', proportion=0.8),                                          # official OTDF (fixed) + diagnostics
    dict(name='otdf_c_v2', proportion=0.8, coteach=dict(forget_rate=0.8, ramp_steps=100000)),   # + co-teaching
    dict(name='rho0_v2', proportion=0.0),                                          # same code, no source data
    dict(name='otdf_p16_v2', proportion=0.16),                                     # 20 source rows by OT rank
    dict(name='otdf_vq_v2', proportion=0.8, actor='target_only'),                  # OTDF-VQ: source rows in Q/V only
]
PACKS = [('vqv2', 'otdf_vq_v2', 3129), ('otdfv2', 'otdf_v2', 3130), ('vqv2', 'otdf_vq_v2', 3130),
         ('otdfcv2', 'otdf_c_v2', 3130), ('rho0v2', 'rho0_v2', 3130), ('p16v2', 'otdf_p16_v2', 3130)]
FIDELITY = [('otdf_v2', 'walker2d-morph-leg-hard', 'walklegh', 'j018a_otdfv2_s3129'),
            ('otdf_c_v2', 'hopper-kinematic-footjnt-medium', 'hopfootm', 'j018a_otdfcv2_s3129'),
            ('rho0_v2', 'walker2d-gravity-0.5', 'walkg05', 'j018a_rho0v2_s3129')]

SYNTHER_FULL = dict(steps=100000, batch=256, lr=3e-4, width=1024, depth=6, num_samples=1000000, sample_steps=128,
                    sample_batch=100000, diag=dict(memo_samples=5000, sim_samples=1000))      # unused: no group uses SynthER
TRAIN_FULL = dict(steps=1000000, eval_every=10000, eval_episodes=10, save_last=5, eval_max_steps=1000, diag_window=1000)
RUNNER = dict(max_per_gpu=6, mem_limit=0.75, mem_estimate_gb=dict(train=3.0, synther=3.5), external_retry_max=3,
              launch_gap_seconds=20, oom_cooldown_seconds=300)
WHAT = dict(otdf_v2='OTDF 官方修复版（92099c9，ξ = 0.8）',
            otdf_c_v2='修复版 OTDF + 小损失筛选（j018 的候选）',
            rho0_v2='修复版同一代码、不用源数据',
            otdf_p16_v2='修复版 OTDF，只按 OT 排名保留 16% 源样本',
            otdf_vq_v2='OTDF-VQ（探索组）：源数据只训练 Q 和 V，策略只在 128 条目标行上做逐行优势加权回归')


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_sources():
    assert sha256_file(SRC / 'otdf_official/algo/OTDF.py') == OTDF_PY_SHA256, 'src/otdf_official/algo/OTDF.py is not 92099c9'
    assert (SRC / 'tasks.json').read_bytes() == (REPO / 'methods/combo_a_v2/src/tasks.json').read_bytes()
    spec = read_json(SRC / 'tasks.json')
    assert len(spec['tasks']) == 6
    return spec


def group_cfg(name):
    return json.loads(json.dumps([g for g in GROUPS if g['name'] == name][0]))


def fidelity_reference(job, run_id):
    """First evaluation (10k steps) of a j018a run, from the imported results."""
    curve = read_json(REPO / 'results' / job / 'files/code/outputs/CURVES.json')[run_id]
    assert curve[0][0] == 10000, (job, run_id, curve[0])
    return float(curve[0][1])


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
    job = 'j018b_smoke'
    groups = [group_cfg(g['name']) for g in GROUPS]
    for g in groups:
        if g.get('coteach'):
            g['coteach']['ramp_steps'] = 1000           # reach the final forget rate inside the short runs
    fid_train = dict(steps=10000, eval_every=10000, eval_episodes=10, save_last=0, eval_max_steps=1000, diag_window=1000)
    extra = []
    for gname, task, short, ref_job in FIDELITY:
        run = '%s__%s__s3129' % (gname, short)
        extra.append(dict(id='fid_%s' % run, group=group_cfg(gname), task=task, seed=3129, train=dict(fid_train),
                          expect_first_eval=fidelity_reference(ref_job, run),
                          reference='%s / %s, evaluation at 10000 steps' % (ref_job, run)))
    cfg = dict(job=job, kind='smoke', tasks=['hopper-kinematic-legjnt-medium'], seeds=[3129], seed_origin=SEED_ORIGIN,
               groups=groups, train=dict(steps=3000, eval_every=1000, eval_episodes=2, save_last=1, eval_max_steps=300,
                                         diag_window=100),
               synther=json.loads(json.dumps(SYNTHER_FULL)), preflight_tasks=[t['id'] for t in spec['tasks']],
               reference={}, upstream_commit=UPSTREAM_COMMIT, extra_runs=extra,
               qv_pairs=[['otdf_vq_v2__hoplegm__s3129', 'otdf_v2__hoplegm__s3129']],
               full_estimate=dict(points=100, eval_episodes=10, vae_and_load_hours=0.15, synther_hours=0.0))
    cfg.update(json.loads(json.dumps(RUNNER)))
    cfg['launch_gap_seconds'] = 10
    cfg['oom_cooldown_seconds'] = 120
    d = (REPO / dest) / job
    copy_code(d / 'code', cfg)
    write_json(d / 'job.json', job_json(
        job, 'j018b 冒烟测试：6 个任务预检；hopper 腿关节 medium、种子 3129 上 5 个组各 3000 步（每 1000 步评估，诊断窗口 100 步，'
             '小损失爬坡缩短为 1000 步）；保真：otdf_v2 / walklegh、otdf_c_v2 / hopfootm、rho0_v2 / walkg05 在种子 3129 上按正式配置各跑 1 万步，'
             '第一次评估必须与 j018a 同一 run 相同；otdf_vq_v2 与 otdf_v2 每个评估点的 Q/V 哈希必须相同；每个 run 先做逐行策略 loss 自检，'
             'OTDF-VQ 另做目标切片自检。',
        '见 research/PLAN.md 的 j018b 登记（冒烟通过 = 预检 + 全部 run 完成 + 保真 + Q/V 相同 + 诊断已记录）。', 2.0, None))
    return d


def build_packs(spec, dest):
    tasks = [t['id'] for t in spec['tasks']]
    made = []
    for tag, gname, seed in PACKS:
        job = 'j018b_%s_s%d' % (tag, seed)
        cfg = dict(job=job, kind='pilot', stage='j018b', tasks=list(tasks), seeds=[seed], seed_origin=SEED_ORIGIN,
                   groups=[group_cfg(gname)], train=dict(TRAIN_FULL), synther=json.loads(json.dumps(SYNTHER_FULL)),
                   preflight_tasks=list(tasks), reference={}, upstream_commit=UPSTREAM_COMMIT)
        cfg.update(json.loads(json.dumps(RUNNER)))
        d = (REPO / dest) / job
        copy_code(d / 'code', cfg)
        desc = 'j018b（research/PLAN.md）：种子 %d；%s × 6 个任务；%s；OTDF 官方超参数（每域 128 条、权重开启、CVAE 1 万步、100 万步、' \
               '每 1 万步评估 10 回合），每个评估点前 1000 步记录只读策略诊断。' % (seed, gname, WHAT[gname])
        write_json(d / 'job.json', job_json(job, desc, '判定见 research/PLAN.md 的 j018b 登记：全部任务包结束后运行 '
                                                       'analysis_tools/j018b_merge.py --repo .。', 40.0, 'j018b_smoke'))
        made.append(d)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', required=True, choices=['smoke', 'packs'])
    ap.add_argument('--dest', default='staging', choices=['staging'])
    args = ap.parse_args()
    spec = check_sources()
    if args.only == 'smoke':
        print('smoke:', build_smoke(spec, args.dest).relative_to(REPO))
    else:
        for d in build_packs(spec, args.dest):
            print('pack: %s' % d.relative_to(REPO))


if __name__ == '__main__':
    main()
