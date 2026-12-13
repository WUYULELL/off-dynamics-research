"""Screening verdict for j017c, as registered in research/PLAN.md (j017 amendment 4, 2026-12-13).

    python analysis_tools/j017c_merge.py --repo .

Candidate otdf_c (OTDF + co-teaching small-loss selection, SynthER dropped) against OTDF on the six screening tasks,
per task the mean Last5 over seeds 3129 and 3130.
  otdf_c, seed 3129: results/j017b_*/ (four tasks) and results/j017c_otdfc_fill_s3129/ (walklegh, walkg05)
  otdf_c, seed 3130: results/j017c_otdfc_s3130/
  otdf_p16, seed 3130: results/j017c_p16_s3130/            (descriptive control: same amount of source rows, OT order)
  otdf, BC, rho0: j014 Last5 of the same seeds (summaries' reference fields; j017b reproduced j014 rho80 bit for bit)
Criteria: (1) six-task mean above otdf; (2) at least 4 of 6 tasks at or above otdf. Both -> screening passed, go to the
confirmation stage with new seeds 3134-3138. A cell found twice is an error; missing cells or references -> exit 2.
Writes analysis/j017c_screen.json.
"""
import argparse
import json
import math
from pathlib import Path

TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']
SHORT = dict(zip(TASKS, ['hopfootm', 'walkg20', 'walklegh', 'hoplegm', 'walkthih', 'walkg05']))
HARMFUL = set(TASKS[:3])
SEEDS = ['3129', '3130']
CAND, BASE, CONTROL = 'otdf_c', 'otdf', 'otdf_p16'
NEED = [(t, CAND, s) for t in TASKS for s in SEEDS] + [(t, CONTROL, '3130') for t in TASKS]
PREFIXES = ['j017b_', 'j017c_']


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def load(repo):
    cells, refs, sources = {}, {}, {}
    for prefix in PREFIXES:
        for f in sorted((repo / 'results').glob(prefix + '*/files/code/outputs/summary.json')):
            s = json.loads(f.read_text(encoding='utf-8'))
            job = f.parts[-5]
            for row in s['runs']:
                key = (row['task'], row['group'], str(row['seed']))
                if row['group'] not in (CAND, CONTROL):
                    continue
                if key in cells:
                    raise ValueError('cell %s found twice (%s and %s)' % (key, sources[key], job))
                cells[key] = float(row['last5'])
                sources[key] = job
            for t, per in s.get('reference', {}).items():
                for seed, v in per.items():
                    if (t, seed) in refs and refs[(t, seed)] != v:
                        raise ValueError('conflicting j014 references for %s seed %s (%s)' % (t, seed, job))
                    refs[(t, seed)] = v
    return cells, refs, sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.')
    repo = Path(ap.parse_args().repo).resolve()
    cells, refs, sources = load(repo)
    missing = [k for k in NEED if k not in cells]
    missing_ref = [(t, s) for t in TASKS for s in SEEDS if (t, s) not in refs]
    if missing or missing_ref:
        print('INCOMPLETE: %d missing cells, %d missing references; no verdict.' % (len(missing), len(missing_ref)))
        for m in missing + missing_ref:
            print('  missing', m)
        raise SystemExit(2)

    per_task = {}
    for t in TASKS:
        c = [cells[(t, CAND, s)] for s in SEEDS]
        b = [refs[(t, s)]['rho80'] for s in SEEDS]
        per_task[t] = dict(
            otdf_c=dict(per_seed=dict(zip(SEEDS, c)), mean=mean(c), sd=sd(c)),
            otdf=dict(per_seed=dict(zip(SEEDS, b)), mean=mean(b), sd=sd(b), source='j014 rho80'),
            otdf_p16_3130=cells[(t, CONTROL, '3130')],
            otdf_c_3130=cells[(t, CAND, '3130')],
            otdf_3130=refs[(t, '3130')]['rho80'],
            BC=mean([refs[(t, s)]['BC'] for s in SEEDS]),
            rho0=mean([refs[(t, s)]['rho0'] for s in SEEDS]))
    cand = [per_task[t]['otdf_c']['mean'] for t in TASKS]
    base = [per_task[t]['otdf']['mean'] for t in TASKS]
    wins = sum(1 for x, y in zip(cand, base) if x >= y)
    c1 = mean(cand) > mean(base)
    passed = bool(c1 and wins >= 4)
    verdict = dict(candidate=CAND, seeds=SEEDS, six_task_mean=mean(cand), otdf_six_task_mean=mean(base),
                   criterion_1_mean_above_otdf=c1, criterion_2_tasks_at_or_above_otdf=wins, criterion_2_passed=wins >= 4,
                   screening_passed=passed,
                   next=('confirmation with new seeds 3134-3138 (scale registered separately before it runs)' if passed else
                         'screening not passed; use the descriptive part to decide the next design'))

    def split(d):
        return dict(six=mean([d[t] for t in TASKS]), harmful=mean([d[t] for t in TASKS if t in HARMFUL]),
                    beneficial=mean([d[t] for t in TASKS if t not in HARMFUL]), per_task=dict((SHORT[t], d[t]) for t in TASKS))
    descriptive = dict(
        otdf_c_minus_otdf=split(dict((t, per_task[t]['otdf_c']['mean'] - per_task[t]['otdf']['mean']) for t in TASKS)),
        otdf_c_minus_otdf_p16_seed3130=split(dict((t, per_task[t]['otdf_c_3130'] - per_task[t]['otdf_p16_3130']) for t in TASKS)),
        otdf_p16_minus_otdf_seed3130=split(dict((t, per_task[t]['otdf_p16_3130'] - per_task[t]['otdf_3130']) for t in TASKS)),
        otdf_c_minus_BC=split(dict((t, per_task[t]['otdf_c']['mean'] - per_task[t]['BC']) for t in TASKS)),
        otdf_c_minus_rho0=split(dict((t, per_task[t]['otdf_c']['mean'] - per_task[t]['rho0']) for t in TASKS)))
    out = dict(metric='Last5; otdf_c and otdf averaged over seeds 3129-3130; otdf_p16 seed 3130 only',
               verdict=verdict, per_task=per_task, descriptive=descriptive,
               sources=dict(('|'.join(k), v) for k, v in sources.items()))
    (repo / 'analysis').mkdir(exist_ok=True)
    (repo / 'analysis' / 'j017c_screen.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('| task | otdf (j014) | otdf_c | otdf_p16 s3130 | BC | rho0 |')
    print('|---|---|---|---|---|---|')
    for t in TASKS:
        p = per_task[t]
        print('| %s | %.2f | %.2f ± %.2f | %.2f | %.2f | %.2f |' % (SHORT[t], p['otdf']['mean'], p['otdf_c']['mean'],
                                                                    p['otdf_c']['sd'], p['otdf_p16_3130'], p['BC'], p['rho0']))
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    for k, d in descriptive.items():
        print('%-32s six %+.2f  harmful %+.2f  beneficial %+.2f' % (k, d['six'], d['harmful'], d['beneficial']))


if __name__ == '__main__':
    main()
