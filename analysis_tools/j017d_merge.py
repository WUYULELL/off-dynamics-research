"""Confirmation verdict for j017d, as registered in research/PLAN.md (j017 amendment 5, 2026-12-14).

    python analysis_tools/j017d_merge.py --repo .            # verdict (needs all 120 cells)
    python analysis_tools/j017d_merge.py --repo . --partial  # descriptive tables from whatever has finished, no verdict

Seeds 3134-3138 (never used before), groups otdf_c (candidate), otdf (OTDF, rho80), rho0 (no source data) and
otdf_p16 (OT order, 16% of the source rows), six tasks, Last5, from results/j017d_*/.
Main rule (unchanged from amendments 2 and 4): per task the mean over the five seeds; otdf_c against otdf:
  (1) six-task mean above otdf; (2) at least 4 of 6 tasks at or above otdf. Both -> confirmed.
Secondary rule (amendment 5): for X in {otdf_p16, rho0}, per seed d_s = six-task mean of otdf_c minus that of X;
  one-sided paired t = mean(d) / (sd(d) / sqrt(5)); t >= 2.132 (df 4, alpha 0.05) -> otdf_c better than X,
  t <= -2.132 -> worse, otherwise no reliable difference. "Selection beyond using less source data" needs
  better than both. Harmful / beneficial task groups and per-task means with standard errors are descriptive.
A cell found twice is an error; missing cells -> exit 2 (unless --partial). Writes analysis/j017d_confirm.json.
"""
import argparse
import json
import math
from pathlib import Path

TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']
SHORT = dict(zip(TASKS, ['hopfootm', 'walkg20', 'walklegh', 'hoplegm', 'walkthih', 'walkg05']))
HARMFUL = set(TASKS[:3])
SEEDS = ['3134', '3135', '3136', '3137', '3138']
GROUPS = ['otdf_c', 'otdf', 'rho0', 'otdf_p16']
CAND, BASE = 'otdf_c', 'otdf'
T_CRIT = 2.132          # one-sided t, df = 4, alpha = 0.05


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def load(repo):
    cells, sources = {}, {}
    for f in sorted((repo / 'results').glob('j017d_*/files/code/outputs/summary.json')):
        s = json.loads(f.read_text(encoding='utf-8'))
        job = f.parts[-5]
        for row in s['runs']:
            key = (row['task'], row['group'], str(row['seed']))
            if key in cells:
                raise ValueError('cell %s found twice (%s and %s)' % (key, sources[key], job))
            cells[key] = float(row['last5'])
            sources[key] = job
    return cells, sources


def paired(cells, x, seeds):
    d = [mean([cells[(t, CAND, s)] for t in TASKS]) - mean([cells[(t, x, s)] for t in TASKS]) for s in seeds]
    m, e = mean(d), sd(d) / math.sqrt(len(d)) if len(d) > 1 else float('nan')
    t = m / e if e and e > 0 else (math.copysign(float('inf'), m) if m else 0.0)
    if len(d) < len(SEEDS):
        reading = 'incomplete'
    elif t >= T_CRIT:
        reading = 'otdf_c better'
    elif t <= -T_CRIT:
        reading = 'otdf_c worse'
    else:
        reading = 'no reliable difference'
    return dict(against=x, per_seed_diff=dict(zip(seeds, d)), mean_diff=m, se=e, t=t, seeds_positive=sum(1 for v in d if v > 0),
                reading=reading)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.')
    ap.add_argument('--partial', action='store_true')
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    cells, sources = load(repo)
    missing = [(t, g, s) for t in TASKS for g in GROUPS for s in SEEDS if (t, g, s) not in cells]
    if missing and not a.partial:
        print('INCOMPLETE: %d of %d cells missing; no verdict (use --partial for descriptive tables).' % (
            len(missing), len(TASKS) * len(GROUPS) * len(SEEDS)))
        for m in missing[:40]:
            print('  missing', m)
        raise SystemExit(2)
    # seeds complete for every group and task (the partial view uses only these)
    seeds = [s for s in SEEDS if all((t, g, s) in cells for t in TASKS for g in GROUPS)]
    if not seeds:
        print('no seed is complete yet')
        raise SystemExit(2)

    per_task = {}
    for t in TASKS:
        per_task[t] = {}
        for g in GROUPS:
            v = [cells[(t, g, s)] for s in seeds]
            per_task[t][g] = dict(per_seed=dict(zip(seeds, v)), mean=mean(v), se=sd(v) / math.sqrt(len(v)) if len(v) > 1 else None)
    six = dict((g, mean([per_task[t][g]['mean'] for t in TASKS])) for g in GROUPS)
    groups_split = dict((g, dict(harmful=mean([per_task[t][g]['mean'] for t in TASKS if t in HARMFUL]),
                                 beneficial=mean([per_task[t][g]['mean'] for t in TASKS if t not in HARMFUL]))) for g in GROUPS)
    wins = sum(1 for t in TASKS if per_task[t][CAND]['mean'] >= per_task[t][BASE]['mean'])
    c1 = six[CAND] > six[BASE]
    verdict = dict(complete=not missing, seeds_used=seeds, candidate=CAND,
                   six_task_mean=six[CAND], otdf_six_task_mean=six[BASE], criterion_1_mean_above_otdf=c1,
                   criterion_2_tasks_at_or_above_otdf=wins, criterion_2_passed=wins >= 4,
                   confirmed=(bool(c1 and wins >= 4) if not missing else None))
    secondary = dict((x, paired(cells, x, seeds)) for x in ('otdf_p16', 'rho0', 'otdf'))
    sel = secondary['otdf_p16']['reading'] == 'otdf_c better' and secondary['rho0']['reading'] == 'otdf_c better'
    verdict['selection_beyond_using_less'] = sel if not missing else None
    out = dict(metric='Last5; per task the mean over seeds %s' % seeds, verdict=verdict, secondary=secondary,
               per_task=per_task, six_task_mean=six, harmful_beneficial=groups_split,
               sources=dict(('|'.join(k), v) for k, v in sources.items()))
    if not missing:
        (repo / 'analysis').mkdir(exist_ok=True)
        (repo / 'analysis' / 'j017d_confirm.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    else:
        print('PARTIAL: %d cells missing; complete seeds %s; nothing written, no verdict.' % (len(missing), seeds))
    print('| task | ' + ' | '.join(GROUPS) + ' |')
    print('|---|' + '---|' * len(GROUPS))
    for t in TASKS:
        print('| %s | %s |' % (SHORT[t], ' | '.join('%.2f' % per_task[t][g]['mean'] + (' ± %.2f' % per_task[t][g]['se'] if per_task[t][g]['se'] is not None else '')
                                                     for g in GROUPS)))
    print('| 6-task mean | %s |' % ' | '.join('%.2f' % six[g] for g in GROUPS))
    print('| harmful / beneficial | %s |' % ' | '.join('%.2f / %.2f' % (groups_split[g]['harmful'], groups_split[g]['beneficial']) for g in GROUPS))
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    for x, r in secondary.items():
        print('otdf_c - %-8s mean %+.2f  se %.2f  t %.2f  seeds>0 %d/%d  -> %s' % (x, r['mean_diff'], r['se'], r['t'],
                                                                                  r['seeds_positive'], len(seeds), r['reading']))


if __name__ == '__main__':
    main()
