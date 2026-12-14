"""Verdict of the j018 pre-experiment, as registered in research/PLAN.md (j018 entry, 2026-12-14, before any run).

    python analysis_tools/j018_merge.py --repo .            # verdict; all 18 cells required
    python analysis_tools/j018_merge.py --repo . --partial  # descriptive table of the cells present, no verdict

Fixed official OTDF (upstream 92099c9), seed 3129, six screening tasks, Last5:
  otdf_v2    results/j018a_otdfv2_s3129/     official OTDF, xi = 0.8
  otdf_c_v2  results/j018a_otdfcv2_s3129/    candidate: + co-teaching small-loss selection
  rho0_v2    results/j018a_rho0v2_s3129/     same code, no source data
Rule: (1) six-task mean otdf_c_v2 > otdf_v2; (2) otdf_c_v2 >= otdf_v2 on at least 4 of 6 tasks. Both -> continue on the
fixed code (seed 3130, then confirmation 3134-3138, each registered first); otherwise the small-loss selection stops on
the fixed code. Descriptive only: the fix effect of each group against the pre-fix code at the same seed (j014 rho80,
j017 otdf_c, j014 rho0), otdf_v2 - rho0_v2, otdf_c_v2 - rho0_v2, harmful / beneficial means.
A cell found twice is an error; an incomplete job or a missing cell -> no verdict (exit 2). Writes analysis/j018_pre.json.
"""
import argparse
import json
from pathlib import Path

TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']
SHORT = dict(zip(TASKS, ['hopfootm', 'walkg20', 'walklegh', 'hoplegm', 'walkthih', 'walkg05']))
HARMFUL = TASKS[:3]
BENEFICIAL = TASKS[3:]
SEED = '3129'
CAND, BASE, NOSRC = 'otdf_c_v2', 'otdf_v2', 'rho0_v2'
GROUPS = [BASE, CAND, NOSRC]
JOBS = ['j018a_otdfv2_s3129', 'j018a_otdfcv2_s3129', 'j018a_rho0v2_s3129']
OLD = {BASE: 'j014 rho80', CAND: 'j017 otdf_c', NOSRC: 'j014 rho0'}


def mean(v):
    return sum(v) / len(v)


def load(repo):
    cells, sources, incomplete = {}, {}, []
    for job in JOBS:
        f = repo / 'results' / job / 'files/code/outputs/summary.json'
        if not f.is_file():
            continue
        s = json.loads(f.read_text(encoding='utf-8'))
        if not s.get('complete') or s.get('failures'):
            incomplete.append(job)
        for row in s['runs']:
            if row['group'] not in GROUPS or row.get('last5') is None:
                continue
            key = (row['task'], row['group'], str(row['seed']))
            if key in cells:
                raise ValueError('cell %s found twice (%s and %s)' % (key, sources[key], job))
            cells[key] = float(row['last5'])
            sources[key] = job
    return cells, sources, incomplete


def old_code(repo):
    """Pre-fix Last5 at seed 3129: j014 rho80 and rho0, j017 otdf_c (analysis/j017c_screen.json)."""
    m = json.loads((repo / 'analysis/j014_matrix_merged.json').read_text(encoding='utf-8'))['matrix']
    sc = json.loads((repo / 'analysis/j017c_screen.json').read_text(encoding='utf-8'))['per_task']
    out = {}
    for t in TASKS:
        out[t] = {BASE: float(m[t]['rho80'][SEED]['last5']), NOSRC: float(m[t]['rho0'][SEED]['last5']),
                  CAND: float(sc[t]['otdf_c']['per_seed'][SEED])}
    return out


def table(cells, old, tasks):
    rows = []
    for t in tasks:
        r = dict(task=t, short=SHORT[t], harmful=t in HARMFUL)
        for g in GROUPS:
            v = cells.get((t, g, SEED))
            r[g] = v
            r[g + '_old'] = old[t][g]
            r[g + '_fix_effect'] = None if v is None else v - old[t][g]
        rows.append(r)
    return rows


def group_means(rows, key):
    out = {}
    for name, sel in (('six', TASKS), ('harmful', HARMFUL), ('beneficial', BENEFICIAL)):
        v = [r[key] for r in rows if r['task'] in sel and r[key] is not None]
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
    cells, sources, incomplete = load(repo)
    old = old_code(repo)
    rows = table(cells, old, TASKS)

    print('seed %s, Last5. Columns: fixed code (92099c9) | pre-fix code (41e2e62) at the same seed' % SEED)
    print('%-9s %8s %10s %8s | %8s %10s %8s' % ('task', 'otdf_v2', 'otdf_c_v2', 'rho0_v2', 'otdf(old)', 'otdf_c(old)', 'rho0(old)'))
    for r in rows:
        print('%-9s %8s %10s %8s | %8s %10s %8s' % (r['short'], fmt(r[BASE]), fmt(r[CAND]), fmt(r[NOSRC]),
                                                    fmt(r[BASE + '_old']), fmt(r[CAND + '_old']), fmt(r[NOSRC + '_old'])))
    need = [(t, g, SEED) for t in TASKS for g in GROUPS]
    missing = [k for k in need if k not in cells]
    if a.partial:
        print('partial: %d of %d cells present; no verdict.' % (len(need) - len(missing), len(need)))
        return
    if missing or incomplete:
        print('INCOMPLETE: %d missing cells, incomplete jobs %s; no verdict.' % (len(missing), incomplete or '-'))
        for k in missing:
            print('  missing', k)
        raise SystemExit(2)

    c = [cells[(t, CAND, SEED)] for t in TASKS]
    b = [cells[(t, BASE, SEED)] for t in TASKS]
    crit1 = mean(c) > mean(b)
    n_ge = sum(1 for x, y in zip(c, b) if x >= y)
    crit2 = n_ge >= 4
    go = crit1 and crit2
    means = dict((k, group_means(rows, k)) for k in
                 [BASE, CAND, NOSRC, BASE + '_old', CAND + '_old', NOSRC + '_old',
                  BASE + '_fix_effect', CAND + '_fix_effect', NOSRC + '_fix_effect'])
    diffs = {}
    for name, (x, y) in (('otdf_c_v2_minus_otdf_v2', (CAND, BASE)), ('otdf_v2_minus_rho0_v2', (BASE, NOSRC)),
                         ('otdf_c_v2_minus_rho0_v2', (CAND, NOSRC))):
        per = dict((SHORT[t], cells[(t, x, SEED)] - cells[(t, y, SEED)]) for t in TASKS)
        diffs[name] = dict(per_task=per, six=mean(list(per.values())),
                           harmful=mean([per[SHORT[t]] for t in HARMFUL]), beneficial=mean([per[SHORT[t]] for t in BENEFICIAL]))
    verdict = dict(rule='PLAN j018: (1) six-task mean otdf_c_v2 > otdf_v2; (2) otdf_c_v2 >= otdf_v2 on >= 4 of 6 tasks',
                   six_task_mean=dict(otdf_c_v2=mean(c), otdf_v2=mean(b)), criterion1=crit1,
                   tasks_at_or_above=n_ge, criterion2=crit2, continue_on_fixed_code=go,
                   decision='continue: seed 3130, then confirmation 3134-3138 (register first)' if go
                   else 'stop: the small-loss selection does not carry over to the fixed official OTDF')
    out = dict(note='j018 pre-experiment, seed 3129, Last5; fixed official OTDF (upstream 92099c9). Old = pre-fix code '
                    '(41e2e62) at the same seed: %s.' % ', '.join('%s <- %s' % kv for kv in OLD.items()),
               verdict=verdict, per_task=rows, means=means, differences=diffs, sources=sorted(set(sources.values())))
    p = repo / 'analysis' / 'j018_pre.json'
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('six-task mean: otdf_c_v2 %.2f vs otdf_v2 %.2f -> criterion 1 %s; tasks at or above: %d of 6 -> criterion 2 %s'
          % (mean(c), mean(b), crit1, n_ge, crit2))
    print('fix effect (six-task mean, fixed - pre-fix): otdf %.2f, otdf_c %.2f, rho0 %.2f'
          % (means[BASE + '_fix_effect']['six'], means[CAND + '_fix_effect']['six'], means[NOSRC + '_fix_effect']['six']))
    print('VERDICT:', verdict['decision'])
    print('wrote', p.relative_to(repo))


if __name__ == '__main__':
    main()
