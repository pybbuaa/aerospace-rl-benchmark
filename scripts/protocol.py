"""Experiment identity, completion criteria and first-episode report validation."""
import hashlib
import json
import math
from pathlib import Path

VERSION = "first-episode-v2"
TRAIN_SEEDS = [11, 22, 33, 44, 55]
EVAL_SEEDS = [5011, 5022, 5033, 5044, 5055]
DEV_SEED = 733
METHODS = ["ppo_scratch", "bc_ppo", "residual_ppo"]
REPLICAS = 1024
OUT_ROOT = Path(__file__).resolve().parents[1] / "results" / "verified"


def read_json(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def artifacts(folder):
    return {name: digest(folder / name) for name in ("checkpoint.pt", "config.json")}


def training_id(task, method, seed):
    return dict(protocol_version=VERSION, task=task, method=method, seed=seed)


def valid_training(folder, task, method, seed):
    run, cfg = (read_json(folder / name) for name in ("run.json", "config.json"))
    if not (run.get("train_seed") == seed and run.get("task_name") == task
            and isinstance(cfg.get("experiment_meta"), dict)
            and training_id(task, method, seed).items() <= cfg["experiment_meta"].items()
            and cfg["experiment_meta"] == run.get("experiment_meta")
            and cfg.get("task_name") == task and cfg.get("train_seed") == seed
            and type(run.get("transitions")) is int and run["transitions"] > 0
            and run.get("algo") == "ppo" and run.get("complete") is True):
        return False
    try:
        return (folder / "checkpoint.pt").stat().st_size > 0 and run.get("artifacts") == artifacts(folder)
    except OSError:
        return False


def valid_report(rep, task, seed, *, n=REPLICAS, expected=None):
    """Require a complete cohort whose totals can be reconstructed from its rows."""
    if not isinstance(rep, dict) or n <= 0:
        return False
    required = dict(task=task, seed=seed, protocol_version=VERSION,
                    protocol="first_episode_per_replica", episodes_expected=n,
                    episodes_finished=n, num_envs=n, **(expected or {}))
    if (rep.get("complete") is not True or rep.get("quick") or rep.get("ablation")
            or any(rep.get(k) != v for k, v in required.items())):
        return False
    fingerprint = rep.get("initial_obs_sha256")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        return False
    rows = rep.get("episodes")
    if not isinstance(rows, list) or len(rows) != n:
        return False
    try:
        totals = {k: 0.0 for k in rep["metric_counts"]}
        wins, total = 0, 0.0
        for i, row in enumerate(rows):
            if (row["replica"] != i or row["complete"] is not True
                    or type(row["success"]) is not bool or not math.isfinite(row["episode_return"])):
                return False
            if row["metrics"].keys() != totals.keys():
                return False
            for key, value in row["metrics"].items():
                totals[key] += value
            wins += row["success"]
            total += row["episode_return"]
        return (wins == rep["successes"]
                and math.isclose(rep["success_rate"], wins / n, abs_tol=1e-12)
                and math.isclose(rep["mean_episode_return"], total / n, abs_tol=1e-8)
                and all(math.isfinite(v) and math.isclose(v, rep["metric_counts"][k], abs_tol=1e-8)
                        for k, v in totals.items()))
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
        return False
