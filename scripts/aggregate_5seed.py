"""Strict paired, final-checkpoint evaluation. Historical files are never mixed in."""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.protocol import (  # noqa: E402
    DEV_SEED, EVAL_SEEDS, METHODS, OUT_ROOT, REPLICAS, TRAIN_SEEDS, VERSION,
    read_json, valid_report, valid_training,
)
from scripts.run_experiment import TASKS, plant_kwargs  # noqa: E402


def _report(path, task, seed, n, **expected):
    rep = read_json(path)
    if not valid_report(rep, task, seed, n=n, expected=expected):
        raise ValueError(f"missing, stale or invalid evaluation {path}")
    return rep


def _summary(values):
    return dict(success_mean=statistics.mean(values), success_min=min(values),
                success_std=statistics.stdev(values) if len(values) > 1 else None,
                success_per_seed=values, n_seeds=len(values))


def aggregate(root=None, tasks=None, methods=METHODS, smoke=False):
    root = Path(root or OUT_ROOT)
    if smoke:
        root = root / "smoke"
    seeds = TRAIN_SEEDS[:1] if smoke else TRAIN_SEEDS
    test = [DEV_SEED] if smoke else EVAL_SEEDS
    n = 8 if smoke else REPLICAS
    tasks = tasks or [t for t in TASKS if (root / t).is_dir()]
    if not tasks or not methods:
        raise ValueError("no experiments selected")
    summary = dict(protocol_version=VERSION, smoke=smoke, train_seeds=seeds,
                   eval_seeds=test, replicas=n, tasks={})
    lines = ["# " + ("Development check" if smoke else "Final checkpoint evaluation"), "",
             "Learned policies use the sample SD across training seeds. "
             "Baseline SD describes variation across evaluation seeds.", "",
             "| Task | Method | Mean | SD | Worst seed | Wins / losses vs default |",
             "|---|---|---:|---:|---:|---:|"]
    for task in tasks:
        folder = root / task
        kwargs = plant_kwargs(task)
        base = [_report(folder / "baselines" / "default" / f"seed_{es}" / "baseline.json",
                        task, es, n, variant="default", env_kwargs=kwargs) for es in test]
        baseline = _summary([r["success_rate"] for r in base])
        baseline["controller"] = base[0]["baseline"]
        results = {}
        summary["tasks"][task] = dict(methods=results, baselines={"default": baseline})
        budget = None
        for method in methods:
            values, wall, paired = [], [], []
            for seed in seeds:
                run_dir = folder / method / f"seed_{seed}"
                if not valid_training(run_dir, task, method, seed):
                    raise ValueError(f"invalid training artifacts {run_dir}")
                run = read_json(run_dir / "run.json")
                cfg = read_json(run_dir / "config.json")
                if budget is None:
                    budget = run["transitions"]
                if run["transitions"] != budget or cfg["env_kwargs"] != kwargs:
                    raise ValueError(f"unmatched training budget or plant in {run_dir}")
                wall.append(run["train_wall_seconds"])
                scores = []
                wins = losses = common = 0
                for es, ref in zip(test, base, strict=True):
                    rep = _report(run_dir / f"eval_seed_{es}.json", task, es, n,
                                  env_kwargs=kwargs, artifacts=run["artifacts"],
                                  experiment_meta=cfg["experiment_meta"],
                                  initial_obs_sha256=ref["initial_obs_sha256"])
                    scores.append(rep["success_rate"])
                    for a, b in zip(rep["episodes"], ref["episodes"], strict=True):
                        wins += a["success"] and not b["success"]
                        losses += b["success"] and not a["success"]
                        common += a["success"] and b["success"]
                paired.append(dict(train_seed=seed, scores=scores, wins=wins, losses=losses,
                                   both_succeed=common, delta=(wins-losses)/(len(test)*n)))
                values.append(statistics.mean(scores))
            results[method] = dict(**_summary(values), paired=paired, mean_transitions=budget,
                                   mean_train_wall_seconds=statistics.mean(wall))
        for name, stats in [(baseline["controller"], baseline), *results.items()]:
            sd = stats["success_std"]
            spread = "—" if sd is None else f"{sd:.2%}"
            pair = stats.get("paired")
            counts = ("—" if not pair else
                      f"{sum(p['wins'] for p in pair)} / {sum(p['losses'] for p in pair)}")
            lines.append(f"| {task} | {name} | {stats['success_mean']:.2%} | {spread} | "
                         f"{stats['success_min']:.2%} | {counts} |")
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    aggregate(args.out_root, args.tasks, args.methods, args.smoke)
