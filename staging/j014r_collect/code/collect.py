"""Collect complete orphan J014 runs on the server without training or altering their source."""
import csv
import os
import shutil
import tempfile
import time
from pathlib import Path

from asrc_common import read_json, sha256_file, stats, utc, write_json
from asrc_queue import collect_evals

JOB = "j014r_collect"
COLUMNS = ("task", "group", "seed", "last5", "final", "best_point", "length_mean",
           "length_min", "fraction_under_200", "last5_raw_mean")


def require(test, message):
    if not test:
        raise ValueError(message)


def collect(root, dest):
    started = time.monotonic()
    samples, models, rows = {}, {}, []
    for base in sorted(root.glob("j014_*/code")):
        outputs = base / "outputs"
        if (outputs / "summary.json").is_file():
            continue
        directories = sorted(p for p in base.glob("runs_*/main/*") if p.is_dir())
        if not directories:
            continue
        plan = read_json(outputs / "PLAN.json")
        planned = {r["id"]: r for r in plan}
        require(len(planned) == len(plan), "duplicate PLAN ids in " + str(base))
        cfg = read_json(base / "config.json")
        for folder in directories:
            job = read_json(folder / "job.json")
            label = str(folder.relative_to(root))
            row = planned.get(job["id"])
            require(row and all(job.get(k) == v for k, v in row.items()), "job/PLAN mismatch: " + label)
            task, group, seed = (row[k] for k in ("task", "group", "seed"))
            schedule = cfg["bc" if group == "BC" else "otdf"]
            steps, every = row["steps"], schedule["eval_every"]
            require(steps == schedule["steps"] and every == job["eval_every"]
                    and job["seed_origin"] == cfg["seed_origin"] and job["save_last"] == 5,
                    "schedule mismatch: " + label)
            receipt = folder / "COMPLETED.json"
            points = range(every, steps + 1, every)
            if not all((folder / ("eval_%07d.json" % p)).is_file() for p in points):
                require(not receipt.exists(), "completed run missing evaluations: " + label)
                continue
            require(receipt.is_file(), "complete evaluation series lacks model receipt: " + label)
            key = "%s|%s|%d" % (task, group, seed)
            require(key not in models, "duplicate recovered run: " + key)
            scores = collect_evals(folder, steps, every, seed, cfg["seed_origin"])
            completed = read_json(receipt)
            rid = completed["job"]
            require((rid.get("id") if isinstance(rid, dict) else rid) == job["id"]
                    and completed["steps"] == steps, "wrong worker receipt: " + label)
            saved = sorted(completed["saved_models"], key=lambda item: item["step"])
            require([m["step"] for m in saved] == scores["last5_points"], "wrong Last5 checkpoint steps: " + label)
            origin = dict(source_job=base.parent.name, source_dir=label)
            entries = []
            for m in saved:
                source = base / m["path"] if "path" in m else Path(job["model_dir"]) / m["file"]
                source = source.resolve()
                source.relative_to((base / "outputs" / "models").resolve())
                rel = Path("models") / job["id"] / source.name
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                require(not target.exists(), "duplicate checkpoint filename: " + str(rel))
                shutil.copyfile(source, target)
                require(target.stat().st_size == m["bytes"] and sha256_file(target) == m["sha256"],
                        "checkpoint size/hash mismatch: " + label + "/" + source.name)
                entries.append(dict(step=m["step"], bytes=m["bytes"], sha256=m["sha256"],
                                    kind="bc_policy" if group == "BC" else "otdf_actor",
                                    path="outputs/" + rel.as_posix()))
            models[key] = dict(task=task, group=group, seed=seed, models=entries, **origin)
            samples.setdefault(task, {}).setdefault(group, {})[seed] = scores
            rows.append(dict(task=task, group=group, seed=seed, **scores, **origin))

    tasks = {}
    for task, groups in samples.items():
        tasks[task] = {}
        for group, seeds in groups.items():
            values = {str(s): v["last5"] for s, v in seeds.items()}
            moments = stats(list(values.values()))
            tasks[task][group] = dict(per_seed=values, mean=moments["mean"], sd=moments["sd"], se=moments["se"],
                                      final={str(s): v["final"] for s, v in seeds.items()},
                                      length_mean=stats([v["length_mean"] for v in seeds.values()])["mean"],
                                      fraction_under_200=stats([v["fraction_under_200"] for v in seeds.values()])["mean"])
    sources = {k: {n: v[n] for n in ("source_job", "source_dir")} for k, v in models.items()}
    write_json(dest / "summary.json", dict(job=JOB, tasks=tasks, seeds=sorted({v["seed"] for v in rows}),
               groups=sorted({v["group"] for v in rows}), sources=sources, metric="Last5 = mean of the last five normalized evaluation means (10 episodes each)",
               preflight=sorted({read_json(root / job / "code/outputs/STATUS.json").get("preflight", "")
                                 for job in {v["source_job"] for v in models.values()}}),
               checks=dict(plan=True, evaluation_series=True, checkpoint_hashes=True),
               elapsed_hours=(time.monotonic()-started)/3600))
    write_json(dest / "MODEL_MANIFEST.json", dict(job=JOB, note="Paths relative to this job's code/", entries=models))
    with (dest / "RUNS.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS + ("source_job", "source_dir"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(dest / "STATUS.json", dict(time=utc(), job=JOB, phase="completed", runs=len(rows)))


def main():
    if not __debug__:
        raise RuntimeError("collect_evals requires Python assertions")
    code = Path(__file__).resolve().parent
    # Publish a complete directory only after every evaluation series and checkpoint has passed.
    with tempfile.TemporaryDirectory(dir=str(code)) as tmp:
        staged = Path(tmp) / "outputs"
        staged.mkdir()
        collect(code.parent.parent, staged)
        out = code / "outputs"
        if (out / "STATUS.json").is_file() and read_json(out / "STATUS.json").get("phase") == "completed":
            if read_json(out / "MODEL_MANIFEST.json") != read_json(staged / "MODEL_MANIFEST.json"):
                raise ValueError("previous collection has a different manifest")
            for entry in read_json(out / "MODEL_MANIFEST.json")["entries"].values():
                for model in entry["models"]:
                    require(sha256_file(code / model["path"]) == model["sha256"], "published model hash mismatch")
            if ((out / "RUNS.csv").read_bytes() != (staged / "RUNS.csv").read_bytes()
                    or read_json(out / "summary.json")["tasks"] != read_json(staged / "summary.json")["tasks"]):
                raise ValueError("previous collection has different scores")
            return
        os.replace(str(staged), str(out))


if __name__ == "__main__":
    main()
