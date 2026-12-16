"""Verdicts of j018b, as registered in research/PLAN.md (j018b entry, 2026-12-15, before any run).

    python analysis_tools/j018b_merge.py --repo .            # verdicts; all required cells must be present
    python analysis_tools/j018b_merge.py --repo . --partial  # descriptive table of the cells present, no verdict

Fixed official OTDF (upstream 92099c9), six screening tasks, Last5, mean over seeds 3129 and 3130 per task.
  seed 3129: otdf_v2, otdf_c_v2, rho0_v2 from j018a (results/j018a_*_s3129); otdf_vq_v2 from results/j018b_vqv2_s3129
  seed 3130: results/j018b_{otdfv2,otdfcv2,rho0v2,p16v2,vqv2}_s3130
Rule A (otdf_c_v2): (1) six-task mean > otdf_v2; (2) >= otdf_v2 on at least 4 tasks -> confirmation, else stop.
Rule B (otdf_vq_v2): (1) six-task mean > otdf_v2; (2) >= otdf_v2 on at least 4 tasks; (3) six-task mean >= rho0_v2.
  All three -> promoted to a candidate for the confirmation; (1)+(2) only -> beats OTDF but not target-only data,
  not promoted, discuss with the user; otherwise not promoted.
Validity of B: at seed 3130 the final Q/V digest of otdf_vq_v2 must equal that of otdf_v2 on every task; otherwise
  no verdict B (investigate first).
Descriptive only: VQ - rho0_v2 per task, VQ - otdf_c_v2, harmful / beneficial means, otdf_p16_v2 vs otdf_c_v2 at
  seed 3130, policy diagnostics of the j018b runs (mean of the last 10 windows). Writes analysis/j018b_screen.json.
"""
import argparse
import json
from pathlib import Path

TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']
SHORT = dict(zip(TASKS, ['hopfootm', 'walkg20', 'walklegh', 'hoplegm', 'walkthih', 'walkg05']))
HARMFUL, BENEFICIAL = TASKS[:3], TASKS[3:]
SEEDS = ['3129', '3130']
OTDF, CAND, NOSRC, P16, VQ = 'otdf_v2', 'otdf_c_v2', 'rho0_v2', 'otdf_p16_v2', 'otdf_vq_v2'
MAIN = [OTDF, CAND, NOSRC, VQ]
JOBS = ['j018a_otdfv2_s3129', 'j018a_otdfcv2_s3129', 'j018a_rho0v2_s3129', 'j018b_vqv2_s3129',
        'j018b_otdfv2_s3130', 'j018b_vqv2_s3130', 'j018b_otdfcv2_s3130', 'j018b_rho0v2_s3130', 'j018b_p16v2_s3130']
DIAG_FIELDS = ['src_row_share', 'w_share_src', 'w_share_src_stepmean', 'wbc_share_src', 'wbc_share_src_stepmean',
               'adv_mean_src', 'adv_mean_tar', 'w_mean_src', 'w_mean_tar', 'clamp_frac_src', 'clamp_frac_tar',
               'bc_mean_src', 'bc_mean_tar', 'unused_adv_mean_src', 'unused_w_mean_src', 'unused_clamp_frac_src',
               'critic_rows_per_step', 'actor_src_rows_per_step', 'actor_tar_rows_per_step']


def mean(v):
    return sum(v) / len(v)


def load(repo):
    cells, qv, diag, sources, incomplete, present = {}, {}, {}, {}, [], []
    for job in JOBS:
        f = repo / 'results' / job / 'files/code/outputs/summary.json'
        if not f.is_file():
            continue
        present.append(job)
        s = json.loads(f.read_text(encoding='utf-8'))
        if not s.get('complete') or s.get('failures'):
            incomplete.append(job)
        for row in s['runs']:
            if row.get('last5') is None:
                continue
            key = (row['task'], row['group'], str(row['seed']))
            if key in cells:
                raise ValueError('cell %s found twice (%s and %s)' % (key, sources[key], job))
            cells[key] = float(row['last5'])
            sources[key] = job
            qv[key] = row.get('final_qv_sha256')
        for rid, v in (s.get('policy_diag_late') or {}).items():
            if v:
                diag[rid] = dict((k, v.get(k)) for k in DIAG_FIELDS)
    return cells, qv, diag, sources, incomplete, present


def two_seed(cells, group, task):
    v = [cells.get((task, group, s)) for s in SEEDS]
    return None if any(x is None for x in v) else mean(v)


def criteria(cand, base, cells):
    c = [two_seed(cells, cand, t) for t in TASKS]
    b = [two_seed(cells, base, t) for t in TASKS]
    n_ge = sum(1 for x, y in zip(c, b) if x >= y)
    return dict(candidate=cand, baseline=base, six_task_mean=dict(candidate=mean(c), baseline=mean(b)),
                criterion1=mean(c) > mean(b), tasks_at_or_above=n_ge, criterion2=n_ge >= 4)


def split_means(values):
    out = {}
    for name, sel in (('six', TASKS), ('harmful', HARMFUL), ('beneficial', BENEFICIAL)):
        v = [values[t] for t in sel if values.get(t) is not None]
        out[name] = mean(v) if len(v) == len(sel) else None
    return out


def fmt(x):
    return '   -  ' if x is None else '%6.2f' % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.')
    ap.add_argument('--partial', action='store_true')
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    cells, qv, diag, sources, incomplete, present = load(repo)

    groups = MAIN + [P16]
    print('Last5, mean of seeds 3129 and 3130 (per seed in brackets); otdf_p16_v2 has seed 3130 only')
    print('%-9s' % 'task' + ''.join('%22s' % g for g in groups))
    for t in TASKS:
        line = '%-9s' % SHORT[t]
        for g in groups:
            per = [cells.get((t, g, s)) for s in SEEDS]
            m = two_seed(cells, g, t) if g != P16 else per[1]
            line += '%22s' % ('%s (%s/%s)' % (fmt(m).strip(), fmt(per[0]).strip(), fmt(per[1]).strip()))
        print(line)
    need = [(t, g, s) for t in TASKS for g in MAIN for s in SEEDS]
    missing = [k for k in need if k not in cells]
    if a.partial:
        print('partial: %d of %d required cells present; jobs present: %s; no verdict.' % (len(need) - len(missing), len(need), present))
        return
    if missing or incomplete:
        print('INCOMPLETE: %d missing cells, incomplete jobs %s; no verdict.' % (len(missing), incomplete or '-'))
        for k in missing:
            print('  missing', k)
        raise SystemExit(2)

    rule_a = criteria(CAND, OTDF, cells)
    rule_a['decision'] = 'confirmation (register first)' if rule_a['criterion1'] and rule_a['criterion2'] else 'stop'
    rule_b = criteria(VQ, OTDF, cells)
    vq6 = rule_b['six_task_mean']['candidate']
    rho6 = mean([two_seed(cells, NOSRC, t) for t in TASKS])
    rule_b.update(rho0_v2_six_task_mean=rho6, criterion3=vq6 >= rho6)
    qv_check = dict((SHORT[t], dict(vq=qv.get((t, VQ, '3130')), otdf=qv.get((t, OTDF, '3130')))) for t in TASKS)
    qv_identical = all(v['vq'] and v['vq'] == v['otdf'] for v in qv_check.values())
    if not qv_identical:
        rule_b['decision'] = 'no verdict: final Q/V digests of otdf_vq_v2 and otdf_v2 differ at seed 3130 (investigate)'
    elif rule_b['criterion1'] and rule_b['criterion2'] and rule_b['criterion3']:
        rule_b['decision'] = 'promoted to a candidate for the confirmation (register first)'
    elif rule_b['criterion1'] and rule_b['criterion2']:
        rule_b['decision'] = 'beats OTDF but not target-only data: not promoted, discuss with the user'
    else:
        rule_b['decision'] = 'not promoted'

    per_task = {}
    for t in TASKS:
        r = dict((g, two_seed(cells, g, t)) for g in MAIN)
        r['per_seed'] = dict((g, dict((s, cells.get((t, g, s))) for s in SEEDS)) for g in MAIN)
        r[P16 + '_3130'] = cells.get((t, P16, '3130'))
        r[CAND + '_3130'] = cells.get((t, CAND, '3130'))
        per_task[SHORT[t]] = r
    diffs = {}
    for name, (x, y) in (('vq_minus_rho0', (VQ, NOSRC)), ('vq_minus_otdf', (VQ, OTDF)), ('vq_minus_otdf_c', (VQ, CAND)),
                         ('otdf_c_minus_otdf', (CAND, OTDF)), ('rho0_minus_otdf', (NOSRC, OTDF))):
        per = dict((t, two_seed(cells, x, t) - two_seed(cells, y, t)) for t in TASKS)
        diffs[name] = dict(per_task=dict((SHORT[t], v) for t, v in per.items()), **split_means(per))
    p16 = dict((t, cells.get((t, P16, '3130'))) for t in TASKS)
    if all(v is not None for v in p16.values()):
        per = dict((t, p16[t] - cells[(t, CAND, '3130')]) for t in TASKS)
        diffs['p16_minus_otdf_c_seed3130'] = dict(per_task=dict((SHORT[t], v) for t, v in per.items()), **split_means(per))
    means = dict((g, split_means(dict((t, two_seed(cells, g, t)) for t in TASKS))) for g in MAIN)

    out = dict(note='j018b screening, Last5, mean of seeds 3129 and 3130; fixed official OTDF (upstream 92099c9). '
                    'Seed 3129 of otdf_v2, otdf_c_v2, rho0_v2 from j018a.',
               rule_a=rule_a, rule_b=rule_b, qv_identity_seed3130=dict(identical=qv_identical, per_task=qv_check),
               per_task=per_task, means=means, differences=diffs, diagnostics_last10=diag,
               sources=sorted(set(sources.values())))
    p = repo / 'analysis' / 'j018b_screen.json'
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for name, r in (('A', rule_a), ('B', rule_b)):
        print('rule %s: %s six-task mean %.2f vs %s %.2f -> c1 %s; at or above on %d of 6 -> c2 %s%s'
              % (name, r['candidate'], r['six_task_mean']['candidate'], r['baseline'], r['six_task_mean']['baseline'],
                 r['criterion1'], r['tasks_at_or_above'], r['criterion2'],
                 '; vs rho0_v2 %.2f -> c3 %s' % (r['rho0_v2_six_task_mean'], r['criterion3']) if name == 'B' else ''))
        print('   decision:', r['decision'])
    print('Q/V identity at seed 3130 (otdf_vq_v2 vs otdf_v2):', qv_identical)
    print('wrote', p.relative_to(repo))


if __name__ == '__main__':
    main()
