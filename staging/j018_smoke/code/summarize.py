"""Writes the retrieved outputs of a combo-A job: summary.json, RUNS.csv, CURVES.json, REPORT_ZH.md, and SMOKE.json
for the smoke job. Only numbers computed by the workers are used; nothing is selected by return."""
import csv

from ca_common import OUT, RUNS, mean_sd_se, read_json, utc, write_json

METRIC = 'Last5 = mean of the last five evaluation means (10 episodes each, target environment, normalised score)'


def _completed(rid):
    p = RUNS / rid / 'COMPLETED.json'
    try:
        return read_json(p) if p.is_file() else None
    except Exception:
        return None


def _fmt(x, nd=2):
    return '—' if x is None else ('%.*f' % (nd, x))


def write(cfg, runs, pre):
    extra_ids = set(e['id'] for e in cfg.get('extra_runs', []))
    rows, curves, synther, failures, coteach, extra = [], {}, {}, [], {}, []
    for r in runs:
        if r.state != 'completed':
            failures.append(dict(run=r.id, state=r.state, note=r.note, attempts=r.attempts))
            continue
        c = _completed(r.id)
        if c is None:
            failures.append(dict(run=r.id, state='completed-without-result', note=None, attempts=r.attempts))
            continue
        if r.kind == 'synther':
            synther[r.id] = dict(task=r.task, seed=r.seed, final_loss=c['final_loss'], train_seconds=c['train_seconds'],
                                 sample_seconds=c['sample_seconds'], rows_synthetic=c['rows_synthetic'],
                                 npz_sha256=c['npz_sha256'], diagnostics=c['diagnostics'])
            continue
        row = dict(run=r.id, task=r.task, seed=r.seed, group=c['group'], last5=c['last5'], final=c['final'],
                   best_point=c['best_point'], length_last5=c['length_mean_last5'], steps=c['steps'],
                   steps_per_second=c['train_steps_per_second'], eval_seconds=c['eval_seconds'],
                   points=len(c['curve']), wall_hours=c['wall_seconds'] / 3600., learner=c['learner'],
                   first_eval=c['curve'][0][1] if c['curve'] else None)
        curves[r.id] = [[p[0], p[1]] for p in c['curve']]
        if c.get('coteach'):
            coteach[r.id] = c['coteach'][-1]
        (extra if r.id in extra_ids else rows).append(row)

    table = {}
    for row in rows:
        table.setdefault(row['task'], {}).setdefault(row['group'], {})[str(row['seed'])] = row['last5']
    tasks = {}
    for t, groups in table.items():
        tasks[t] = {}
        for g, per in groups.items():
            st = mean_sd_se(list(per.values()))
            tasks[t][g] = dict(per_seed=per, mean=st['mean'], sd=st['sd'], se=st['se'], n=st['n'])

    ref = cfg.get('reference', {})
    fidelity = {}
    for row in rows:
        if row['group'] == 'otdf':
            r80 = ref.get(row['task'], {}).get(str(row['seed']), {}).get('rho80')
            fidelity[row['run']] = dict(otdf=row['last5'], j014_rho80=r80,
                                        difference=None if r80 is None else row['last5'] - r80)
    for row in extra:
        e = [x for x in cfg['extra_runs'] if x['id'] == row['run']][0]
        if 'expect_first_eval' in e:
            fidelity[row['run']] = dict(first_eval=row['first_eval'], j014_first_eval=e['expect_first_eval'],
                                        difference=row['first_eval'] - e['expect_first_eval'])

    summary = dict(job=cfg['job'], kind=cfg['kind'], time=utc(), metric=METRIC, seeds=cfg['seeds'],
                   preflight_passed=bool(pre.get('all_passed')), complete=not failures,
                   groups=[g['name'] for g in cfg['groups']], tasks=tasks, reference=ref, fidelity=fidelity,
                   coteach_final=coteach, synther=synther, failures=failures, runs=rows, extra_runs=extra)
    write_json(OUT / 'summary.json', summary)
    write_json(OUT / 'CURVES.json', curves)
    keys = ['run', 'task', 'seed', 'group', 'last5', 'final', 'best_point', 'length_last5', 'steps', 'points',
            'steps_per_second', 'eval_seconds', 'wall_hours', 'learner']
    with open(str(OUT / 'RUNS.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for row in rows + extra:
            w.writerow(row)
    _report(cfg, summary)
    if cfg['kind'] == 'smoke':
        write_json(OUT / 'SMOKE.json', _smoke(cfg, summary, pre))
    return summary


def _report(cfg, s):
    L = ['# %s（%s）' % (s['job'], s['kind']), '',
         '- 指标：Last5，最后 5 个评估点的均值，每点 10 回合，目标环境归一化分数。种子：%s。' % s['seeds'],
         '- 预检：%s；全部完成：%s。' % ('通过' if s['preflight_passed'] else '未通过', '是' if s['complete'] else '否'), '']
    if s['tasks']:
        L += ['## 各组 Last5', '', '| 任务 | 组 | 各种子 | 均值 |', '|---|---|---|---|']
        for t, groups in s['tasks'].items():
            for g in s['groups']:
                if g in groups:
                    e = groups[g]
                    L.append('| %s | %s | %s | %s |' % (t, g, ', '.join('%s: %.2f' % kv for kv in sorted(e['per_seed'].items())),
                                                       _fmt(e['mean'])))
        L.append('')
    if s['reference']:
        L += ['## j014 同种子参照（BC、ρ0、ρ80 = 官方 OTDF）', '', '| 任务 | 种子 | BC | ρ0 | ρ80 |', '|---|---|---|---|---|']
        for t, per in s['reference'].items():
            for seed, v in sorted(per.items()):
                L.append('| %s | %s | %s | %s | %s |' % (t, seed, _fmt(v.get('BC')), _fmt(v.get('rho0')), _fmt(v.get('rho80'))))
        L.append('')
    if s['fidelity']:
        L += ['## 复现核对（本代码的官方 OTDF 与 j014 同种子）', '', '| run | 本次 | j014 | 差 |', '|---|---|---|---|']
        for rid, v in s['fidelity'].items():
            mine = v.get('otdf', v.get('first_eval'))
            other = v.get('j014_rho80', v.get('j014_first_eval'))
            L.append('| %s | %s | %s | %s |' % (rid, _fmt(mine, 4), _fmt(other, 4), _fmt(v.get('difference'), 4)))
        L.append('')
    if s['coteach_final']:
        L += ['## 小损失筛选（最后一个评估点所在步）', '',
              '| run | 遗忘率 | 源行数 | 保留行数 | 两个 critic 选择重合 | 与 OT 前 n_keep 重合 | 源 TD | 目标 TD | 保留 TD |',
              '|---|---|---|---|---|---|---|---|---|']
        for rid, v in s['coteach_final'].items():
            L.append('| %s | %.2f | %d | %d | %.2f | %.2f | %.4g | %.4g | %.4g |' % (
                rid, v['forget_rate'], v['n_src'], v['n_keep'], v['critic_overlap'], v['kept_in_ot_top'],
                v['td_src_mean'], v['td_tar_mean'], v['td_kept_mean']))
        L.append('')
    if s['synther']:
        L += ['## SynthER 诊断（只作描述）', '',
              '| run | 最终损失 | 记忆化比值 | 近似复制比例 | s\' 误差（合成） | s\' 误差（真实记录） | 奖励误差（合成） | 终止一致率 | 动作裁剪比例 |',
              '|---|---|---|---|---|---|---|---|---|']
        for rid, v in s['synther'].items():
            d = v['diagnostics']
            m = d.get('memorisation', {})
            ds = d.get('dynamics_synthetic', {})
            dr = d.get('dynamics_real_recorded', {})
            L.append('| %s | %.4f | %s | %s | %s | %s | %s | %s | %s |' % (
                rid, v['final_loss'], _fmt(m.get('ratio'), 3), _fmt(m.get('near_copy_fraction'), 3),
                _fmt(ds.get('state_rmse_median'), 3), _fmt(dr.get('state_rmse_median'), 3),
                _fmt(ds.get('reward_abs_err_median'), 3), _fmt(ds.get('terminal_agreement'), 3),
                _fmt(d.get('clipped_action_fraction'), 3)))
        L.append('')
    if s['failures']:
        L += ['## 未完成的 run', '']
        for f in s['failures']:
            L.append('- %s：%s %s' % (f['run'], f['state'], f.get('note') or ''))
        L.append('')
    with open(str(OUT / 'REPORT_ZH.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L))


def _smoke(cfg, s, pre):
    """Pass/fail of the smoke job, plus a run-time estimate for the full jobs."""
    full = cfg.get('full_estimate', {})
    speeds = [r['steps_per_second'] for r in s['runs'] if r.get('steps_per_second')]
    per_point = [r['eval_seconds'] / r['points'] for r in s['runs'] if r.get('points')]
    est = None
    if speeds and per_point:
        slow = min(speeds)
        eval_scale = float(full.get('eval_episodes', 10)) / float(cfg['train']['eval_episodes']) \
            * 1000.0 / float(cfg['train'].get('eval_max_steps', 1000))
        hours = 1e6 / slow / 3600. + full.get('points', 100) * max(per_point) * eval_scale / 3600. \
            + full.get('vae_and_load_hours', 0.15) + full.get('synther_hours', 0.0)
        est = dict(slowest_steps_per_second=slow, eval_seconds_per_point_smoke=max(per_point),
                   estimated_hours_per_full_job=hours, note='concurrency in the smoke job is up to %d processes' % cfg['max_per_gpu'])
    fid = dict((k, v) for k, v in s['fidelity'].items() if 'first_eval' in v)
    synth_expected = any(g.get('synth') for g in cfg['groups'])
    checks = dict(preflight=bool(pre.get('all_passed')), all_runs_completed=bool(s['complete']),
                  synther_finite=(bool(s['synther']) and all(v['final_loss'] == v['final_loss'] for v in s['synther'].values()))
                  if synth_expected else True,
                  fidelity_bitwise=bool(fid) and all(abs(v['difference']) < 1e-3 for v in fid.values()))
    return dict(job=cfg['job'], time=utc(), checks=checks,
                passed=checks['preflight'] and checks['all_runs_completed'] and checks['synther_finite'],
                fidelity=fid, estimate=est,
                note='passed = preflight + all runs (each run starts with the per-row policy-loss self-check of '
                     'ca_agent.make_agent) + finite SynthER when SynthER runs are part of the job; fidelity_bitwise '
                     'is only reported (j018 has no bitwise reference for the fixed code)')
