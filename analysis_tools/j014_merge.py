"""Merge completed J014 summaries. Run from the relay checkout after collection:
python analysis_tools/j014_merge.py --repo .
The layout contains job names only and is safe for offline policy selection.
"""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from . import j014_matrix as rules
else:
    import j014_matrix as rules

GROUPS = rules.C + ["rho80T", "rho80R"]
COLLECT = "j014r_collect"
SELECT = "j015b2_offline_select"
SIM = "j016b_sim_check"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def merge(repo):
    expected = {(t, g, s) for t in rules.TASKS for g in GROUPS for s in rules.SEEDS}
    seen, cells, scores, layout = {}, {}, {}, {}
    results = repo / "results"
    jobs = sorted(results.glob("j014_*")) + [results / COLLECT]
    for job in jobs:
        out = rules.outputs(repo, job.name)
        file = out / "summary.json"
        if not file.exists():
            continue
        data = json.loads(file.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
        if data["job"] != job.name or rules.read(out / "STATUS.json")["phase"] != "completed":
            raise ValueError("summary without matching completion: " + str(file))
        for task, groups in data["tasks"].items():
            for group, metrics in groups.items():
                for seed_text, value in metrics["per_seed"].items():
                    seed = int(seed_text)
                    key = task, group, seed
                    if key not in expected or str(seed) != seed_text:
                        raise ValueError("unexpected cell %s in %s" % (key, job.name))
                    if key in seen:
                        raise ValueError("duplicate cell %s in %s and %s" % (key, seen[key], job.name))
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError("invalid Last5 for %s in %s" % (key, job.name))
                    origin = {"source_job": job.name}
                    if job.name == COLLECT:
                        source = data["sources"]["%s|%s|%d" % key]
                        origin = {k: source[k] for k in ("source_job", "source_dir")}
                    seen[key] = job.name
                    cells.setdefault(task, {}).setdefault(group, {})[seed] = dict(last5=value, summary_job=job.name, **origin)
                    scores.setdefault(task, {}).setdefault(group, {})[seed] = value
                    layout.setdefault(rules.SHORT[task], {}).setdefault(seed_text, {})[group] = job.name
    missing = sorted(expected - set(seen))
    if missing:
        raise ValueError("%d missing cells: %s" % (len(missing), ", ".join("%s|%s|%d" % k for k in missing)))
    return cells, scores, layout


def analyze(repo, scores):
    means = {g: {t: rules.mean(scores[t][g].values()) for t in rules.TASKS} for g in GROUPS}
    fixed = {g: dict(per_task=means[g], mean6=rules.mean([means[g][t] for t in rules.SCREEN])) for g in rules.C}
    tier = rules.screening(means["rho80T"], means["rho80"], means["BC"])
    tier["above_rho80R_mean6"] = tier["mean6"] > rules.mean([means["rho80R"][t] for t in rules.SCREEN])
    tier["effective_with_rho80R"] = tier["effective"] and tier["above_rho80R_mean6"]
    report = dict(gate=rules.gate(scores), fixed_candidates=fixed, screen_tasks=rules.SCREEN, rho80T_screening=tier)
    sel, est = rules.selections(repo, SELECT)
    if sel is not None:
        eps, kappa, eps_scores, rates = rules.choose_eps_kappa(scores, sel, est)
        report.update(eps0=eps, kappa=kappa, eps0_selection=eps_scores, kappa_selection=rates,
                      selection_quality=rules.selection_quality(scores, sel))
        if eps is not None:
            chosen = {t: {} for t in rules.TASKS}
            for item in sel["selections"]:
                if (item["mode"], item["eps0"], item["kappa"]) == ("main", eps, kappa):
                    t, s = item["task"], item["seed"]
                    if s in chosen[t]:
                        raise ValueError("duplicate selection %s|%s" % (t, s))
                    chosen[t][s] = scores[t][item["selected"]][s]
            if any(set(v) != set(rules.SEEDS) for v in chosen.values()):
                raise ValueError("incomplete selection")
            selected = {t: rules.mean(v.values()) for t, v in chosen.items()}
            report.update(SEL_means=selected, SEL_mean7=rules.mean(selected.values()),
                          SEL_screening=rules.screening(selected, means["rho80"], means["BC"]))
    for short in ("hopfootm", "hoplegm"):
        job = "j014c_%s_%s" % ("a" if short == "hopfootm" else "b", short)
        file = rules.outputs(repo, job) / "summary.json"
        if file.exists():
            task = next(t for t in rules.TASKS if rules.SHORT[t] == short)
            values = rules.read(file)["tasks"][task]["IQLCAL"]["per_seed"]
            if set(values) != {str(s) for s in rules.SEEDS}:
                raise ValueError("incomplete IQL calibration: " + job)
            old = rules.old_groups(repo, task, "T")
            desc = dict(source_job=job, per_seed=values, mean=rules.mean(values.values()), sd=rules.sd(values.values()))
            if old:
                desc["minus_T"] = rules.mean([values[str(s)] - old[s] for s in rules.SEEDS])
            report.setdefault("iqlcal_descriptive", {})[task] = desc
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    cells, scores, layout = merge(args.repo)
    report = dict(matrix=cells, j014_layout=layout, **analyze(args.repo, scores))
    out = args.repo / "analysis"
    out.mkdir(exist_ok=True)
    for name, value in (("j014_matrix_merged", report), ("j014_layout", layout)):
        path = out / (name + ".json")
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)
    for name in (SELECT, SIM):
        for location in ("staging", "jobs"):
            cfg = args.repo / location / name / "code/config.json"
            if cfg.exists() and rules.read(cfg)["j014_layout"] != layout:
                raise ValueError("routing changed; regenerate %s from analysis/j014_layout.json before release" % cfg)


if __name__ == "__main__":
    main()
