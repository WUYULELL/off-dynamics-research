"""Merge the combo-A runs and apply the rules registered in research/PLAN.md (j017 entry, amendment 2 of 2026-12-09).

    python analysis_tools/j017_merge.py --repo . --stage pre      # after the four j017b jobs (seed 3129): expand or not
    python analysis_tools/j017_merge.py --repo . --stage screen   # after j017b + j017c (seeds 3129-3130): screening verdict

Reads results/<prefix>_*/files/code/outputs/summary.json (written on the server by methods/combo_a/src/summarize.py).
A verdict is given only when every (task, group, seed) cell of the stage exists exactly once and every j014 reference
exists; otherwise the gaps are listed and the exit code is 2.
Two criteria (the BC criterion was removed at the user's request before any run):
  (1) six-task mean above otdf; (2) at least 4 of the 6 tasks at or above otdf.
BC, rho0 and rho80 are j014's Last5 for the same seeds and are reported for reference only.
  pre:    otdf_sc passes both -> expand with otdf_sc; otherwise otdf_s / otdf_c passing both -> expand with that group
          (the higher six-task mean if both pass); otherwise no expansion. Writes analysis/j017_pre.json.
  screen: needs analysis/j017_pre.json with expand = true and judges its candidate on the two-seed means
          (exit code 3 when the pre-experiment said not to expand). Writes analysis/j017_screen.json.
"""
import argparse
import json
import math
from pathlib import Path

TASKS = ['hopper-kinematic-footjnt-medium', 'walker2d-gravity-2.0', 'walker2d-morph-leg-hard',
         'hopper-kinematic-legjnt-medium', 'walker2d-kinematic-thighjnt-hard', 'walker2d-gravity-0.5']
HARMFUL = set(TASKS[:3])
CORE = ['otdf', 'otdf_s', 'otdf_c', 'otdf_sc']
BASELINE = 'otdf'
PREFERENCE = ['otdf_sc', 'otdf_s', 'otdf_c']          # combo A first; single modules only if it fails
STAGES = dict(pre=dict(prefixes=['j017b'], seeds=['3129']),
              screen=dict(prefixes=['j017b', 'j017c'], seeds=['3129', '3130']))
DESCRIPTIVE = [('otdf_s', 'otdf', 'SynthER target upsampling'),
               ('otdf_c', 'otdf', 'co-teaching selection'),
               ('otdf_sc', 'otdf', 'combo A'),
               ('otdf_sc', 'otdf_c', 'SynthER on top of co-teaching'),
               ('otdf_sc', 'otdf_s', 'co-teaching on top of SynthER')]


def mean(v):
    return sum(v) / len(v)


def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def load(repo, prefixes):
    cells, refs, sources, synther, coteach = {}, {}, {}, {}, {}
    for prefix in prefixes:
        for f in sorted((repo / 'results').glob(prefix + '_*/files/code/outputs/summary.json')):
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
                    if (t, seed) in refs and refs[(t, seed)] != v:
                        raise ValueError('conflicting j014 references for %s seed %s (%s)' % (t, seed, job))
                    refs[(t, seed)] = v
            synther.update(s.get('synther', {}))
            coteach.update(s.get('coteach_final', {}))
    return cells, refs, sources, synther, coteach


def criteria(per_task, group):
    c = [per_task[t][group]['mean'] for t in TASKS]
    b = [per_task[t][BASELINE]['mean'] for t in TASKS]
    wins = sum(1 for x, y in zip(c, b) if x >= y)
    c1 = mean(c) > mean(b)
    return dict(group=group, six_task_mean=mean(c), otdf_six_task_mean=mean(b), criterion_1_mean_above_otdf=c1,
                criterion_2_tasks_at_or_above_otdf=wins, criterion_2_passed=wins >= 4, passed=bool(c1 and wins >= 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.')
    ap.add_argument('--stage', required=True, choices=sorted(STAGES))
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    st = STAGES[args.stage]
    seeds = st['seeds']
    pre = None
    if args.stage == 'screen':
        p = repo / 'analysis' / 'j017_pre.json'
        if not p.is_file():
            raise SystemExit('analysis/j017_pre.json is missing: run --stage pre first')
        pre = json.loads(p.read_text(encoding='utf-8'))['verdict']
        if not pre['expand']:
            print('The registered pre-experiment rule said not to expand (analysis/j017_pre.json); no screening verdict.')
            raise SystemExit(3)

    cells, refs, sources, synther, coteach = load(repo, st['prefixes'])
    missing = [(t, g, s) for t in TASKS for g in CORE for s in seeds if (t, g, s) not in cells]
    missing_ref = [(t, s) for t in TASKS for s in seeds if (t, s) not in refs]
    if missing or missing_ref:
        print('INCOMPLETE: %d missing cells, %d missing references; no verdict.' % (len(missing), len(missing_ref)))
        for m in missing[:50]:
            print('  missing', m)
        for m in missing_ref[:20]:
            print('  missing reference', m)
        raise SystemExit(2)

    per_task = {}
    for t in TASKS:
        per_task[t] = {}
        for g in CORE:
            v = [cells[(t, g, s)] for s in seeds]
            per_task[t][g] = dict(per_seed=dict(zip(seeds, v)), mean=mean(v), sd=sd(v))
        for g in ('BC', 'rho0', 'rho80'):
            v = [refs[(t, s)][g] for s in seeds]
            per_task[t]['j014_' + g] = dict(per_seed=dict(zip(seeds, v)), mean=mean(v), sd=sd(v))
    cols = CORE + ['j014_BC', 'j014_rho0', 'j014_rho80']
    six = dict((g, mean([per_task[t][g]['mean'] for t in TASKS])) for g in cols)
    crit = dict((g, criteria(per_task, g)) for g in PREFERENCE)

    if args.stage == 'pre':
        if crit['otdf_sc']['passed']:
            cand = 'otdf_sc'
        else:
            singles = [g for g in ('otdf_s', 'otdf_c') if crit[g]['passed']]
            cand = max(singles, key=lambda g: crit[g]['six_task_mean']) if singles else None
        verdict = dict(stage='pre', seeds=seeds, criteria=crit, expand=cand is not None, candidate=cand,
                       next=('expand: python methods/combo_a/build_jobs.py --only expand (j017c, seed 3130, same four jobs); '
                             'the screening verdict is then given on seeds 3129-3130 for %s' % cand) if cand else
                       ('no expansion: combo A as registered stops here; read the SynthER and co-teaching diagnostics '
                        'before any new design, which is registered as a new round'))
    else:
        cand = pre['candidate']
        ok = crit[cand]['passed']
        extra = 'otdf_fix and otdf_p16' if cand in ('otdf_c', 'otdf_sc') else 'otdf_fix'
        verdict = dict(stage='screen', seeds=seeds, candidate=cand, criteria=crit, screening_effective=ok,
                       next=('confirm with new seeds 3134-3138 (5 per task): %s, otdf, %s; same two criteria' % (cand, extra))
                       if ok else 'the candidate is not effective in screening; use the descriptive part to decide the next design')

    descriptive = []
    for a, b, what in DESCRIPTIVE:
        d = [per_task[t][a]['mean'] - per_task[t][b]['mean'] for t in TASKS]
        descriptive.append(dict(comparison='%s - %s' % (a, b), meaning=what, six_task_mean=mean(d),
                                harmful_mean=mean([x for t, x in zip(TASKS, d) if t in HARMFUL]),
                                beneficial_mean=mean([x for t, x in zip(TASKS, d) if t not in HARMFUL]),
                                per_task=dict(zip(TASKS, d))))
    reproduction = dict((t, dict((s, cells[(t, 'otdf', s)] - refs[(t, s)]['rho80']) for s in seeds)) for t in TASKS)
    out = dict(metric='Last5, seeds %s' % seeds, per_task=per_task, six_task_mean=six, verdict=verdict,
               descriptive=descriptive, reproduction_otdf_minus_j014_rho80=reproduction,
               synther_diagnostics=synther, coteach_final=coteach, sources=dict(('|'.join(k), v) for k, v in sources.items()))
    (repo / 'analysis').mkdir(exist_ok=True)
    name = 'j017_pre.json' if args.stage == 'pre' else 'j017_screen.json'
    (repo / 'analysis' / name).write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('| task | ' + ' | '.join(cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for t in TASKS:
        print('| %s | %s |' % (t, ' | '.join('%.2f ± %.2f' % (per_task[t][g]['mean'], per_task[t][g]['sd']) for g in cols)))
    print('| 6-task mean | %s |' % ' | '.join('%.2f' % six[g] for g in cols))
    print()
    print('max |otdf - j014 rho80| = %.4g' % max(abs(x) for per in reproduction.values() for x in per.values()))
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    for d in descriptive:
        print('%-18s six %.2f  harmful %.2f  beneficial %.2f   (%s)' % (d['comparison'], d['six_task_mean'], d['harmful_mean'],
                                                                     d['beneficial_mean'], d['meaning']))


if __name__ == '__main__':
    main()
