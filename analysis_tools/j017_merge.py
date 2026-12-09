"""Merge the j017a screening jobs (combo A) and apply the rules registered in research/PLAN.md (j017a entry).

    python analysis_tools/j017_merge.py --repo .            # writes analysis/j017_matrix.json and prints the tables

Reads results/j017a_*/files/code/outputs/summary.json (written on the server by methods/combo_a/src/summarize.py).
A verdict is given only when every (task, seed, group) cell exists exactly once; otherwise the missing cells are
listed and the exit code is 2. BC is j014's Last5 for the same seeds (stored in each job's config / summary).
"""
import argparse
import json
import math
from pathlib import Path

TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']
HARMFUL = set(TASKS[:3])
GROUPS = ['otdf', 'otdf_fix', 'otdf_s', 'otdf_c', 'otdf_sc', 'otdf_p16']
SEEDS = ['3129', '3130', '3131']
CANDIDATE, BASELINE = 'otdf_sc', 'otdf'
DESCRIPTIVE = [('otdf_fix', 'otdf', 'per-row AWR weights (official code broadcasts them away)'),
               ('otdf_s', 'otdf', 'SynthER target upsampling'),
               ('otdf_c', 'otdf', 'co-teaching selection'),
               ('otdf_c', 'otdf_p16', 'small-loss selection vs the same number of OT-ranked source rows'),
               ('otdf_sc', 'otdf_c', 'SynthER on top of co-teaching'),
               ('otdf_sc', 'otdf_s', 'co-teaching on top of SynthER')]


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def load(repo):
    cells, refs, sources, synther, coteach = {}, {}, {}, {}, {}
    for f in sorted((repo / 'results').glob('j017a_*/files/code/outputs/summary.json')):
        s = json.loads(f.read_text(encoding='utf-8'))
        job = f.parts[-5]
        for row in s['runs']:
            key = (row['task'], row['group'], str(row['seed']))
            if key in cells:
                raise ValueError('duplicate cell %s (%s and %s)' % (key, sources[key], job))
            cells[key] = float(row['last5'])
            sources[key] = job
        for t, per in s.get('reference', {}).items():
            for seed, v in per.items():
                refs[(t, seed)] = v
        synther.update(s.get('synther', {}))
        coteach.update(s.get('coteach_final', {}))
    return cells, refs, sources, synther, coteach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.')
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    cells, refs, sources, synther, coteach = load(repo)
    missing = [(t, g, s) for t in TASKS for g in GROUPS for s in SEEDS if (t, g, s) not in cells]
    missing_ref = [(t, s) for t in TASKS for s in SEEDS if (t, s) not in refs]
    if missing or missing_ref:
        print('INCOMPLETE: %d missing cells, %d missing references; no verdict.' % (len(missing), len(missing_ref)))
        for m in missing[:50]:
            print('  missing', m)
        raise SystemExit(2)

    per_task = {}
    for t in TASKS:
        per_task[t] = {}
        for g in GROUPS:
            v = [cells[(t, g, s)] for s in SEEDS]
            per_task[t][g] = dict(per_seed=dict(zip(SEEDS, v)), mean=mean(v), sd=sd(v))
        for g in ('BC', 'rho0', 'rho80'):
            v = [refs[(t, s)][g] for s in SEEDS]
            per_task[t]['j014_' + g] = dict(per_seed=dict(zip(SEEDS, v)), mean=mean(v), sd=sd(v))
    six = dict((g, mean([per_task[t][g]['mean'] for t in TASKS])) for g in GROUPS + ['j014_BC', 'j014_rho0', 'j014_rho80'])

    cand = [per_task[t][CANDIDATE]['mean'] for t in TASKS]
    base = [per_task[t][BASELINE]['mean'] for t in TASKS]
    c1 = six[CANDIDATE] > six[BASELINE]
    wins = sum(1 for a, b in zip(cand, base) if a >= b)
    c2 = wins >= 4
    c3 = six[CANDIDATE] >= six['j014_BC']
    verdict = dict(candidate=CANDIDATE, criterion_1_mean_above_otdf=c1, criterion_2_tasks_at_or_above_otdf=wins,
                   criterion_2_passed=c2, criterion_3_mean_not_below_bc=c3,
                   screening_effective=bool(c1 and c2 and c3),
                   next='confirm with new seeds 3134-3138 (5 per task), same three criteria' if (c1 and c2 and c3)
                   else 'combo A as registered is not effective in screening; use the descriptive part to decide the next design')
    descriptive = []
    for a, b, what in DESCRIPTIVE:
        d = [per_task[t][a]['mean'] - per_task[t][b]['mean'] for t in TASKS]
        descriptive.append(dict(comparison='%s - %s' % (a, b), meaning=what, six_task_mean=mean(d),
                                harmful_mean=mean([x for t, x in zip(TASKS, d) if t in HARMFUL]),
                                beneficial_mean=mean([x for t, x in zip(TASKS, d) if t not in HARMFUL]),
                                per_task=dict(zip(TASKS, d))))
    reproduction = dict((t, dict((s, cells[(t, 'otdf', s)] - refs[(t, s)]['rho80']) for s in SEEDS)) for t in TASKS)
    out = dict(metric='Last5, seeds %s' % SEEDS, per_task=per_task, six_task_mean=six, verdict=verdict,
               descriptive=descriptive, reproduction_otdf_minus_j014_rho80=reproduction,
               synther_diagnostics=synther, coteach_final=coteach, sources=dict(('|'.join(k), v) for k, v in sources.items()))
    (repo / 'analysis').mkdir(exist_ok=True)
    (repo / 'analysis' / 'j017_matrix.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    cols = GROUPS + ['j014_BC', 'j014_rho0']
    print('| task | ' + ' | '.join(cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for t in TASKS:
        print('| %s | %s |' % (t, ' | '.join('%.2f ± %.2f' % (per_task[t][g]['mean'], per_task[t][g]['sd']) for g in cols)))
    print('| 6-task mean | %s |' % ' | '.join('%.2f' % six[g] for g in cols))
    print()
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    for d in descriptive:
        print('%-22s six %.2f  harmful %.2f  beneficial %.2f   (%s)' % (d['comparison'], d['six_task_mean'], d['harmful_mean'],
                                                                     d['beneficial_mean'], d['meaning']))


if __name__ == '__main__':
    main()
