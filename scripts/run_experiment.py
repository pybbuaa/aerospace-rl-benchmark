"""One fresh process per run. Use --smoke for an isolated end-to-end check."""
import argparse
import importlib
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from scripts.protocol import (  # noqa: E402
    DEV_SEED, EVAL_SEEDS, METHODS, OUT_ROOT, REPLICAS, TRAIN_SEEDS,
    read_json, training_id, valid_report, valid_training,
)

TRAIN_MODULES = {
    "quadx": "environments.multirotor.train_quadx",
    "quadx_track": "environments.multirotor.train_quadx_track",
    "fixedwing": "environments.fixedwing.train_fixedwing",
    "quadplane": "environments.vtol.train_quadplane",
    "rocket": "environments.rocket.train_rocket",
    "missile": "environments.missile.train_missile",
    "satellite": "environments.satellite.attitude_control.train_satellite",
    "transfer": "environments.satellite.orbit_transfer.train_transfer",
    "docking": "environments.satellite.rendezvous_docking.train_docking",
    "rendezvous": "environments.satellite.rendezvous_docking.train_rendezvous",
}

TASKS = ["quadx", "quadx_track", "fixedwing", "quadplane", "rocket",
         "satellite", "transfer", "docking", "rendezvous"]


def plant_kwargs(task):
    from environments import ENV_REGISTRY
    from environments.common.tiers import tier_env_kwargs

    kwargs = tier_env_kwargs(task, "T0_nominal", ENV_REGISTRY[task][0])
    if task == "rocket":
        kwargs.update(benchmark_version="v1", variation="nominal", agent_hz=40)
    return kwargs


def _train_one(task, method, seed, root, backend, smoke):
    out = root / task / method / f"seed_{seed}"
    if valid_training(out, task, method, seed):
        config = read_json(out / "config.json")
        if config["env_kwargs"] == plant_kwargs(task):
            return
    module = importlib.import_module(TRAIN_MODULES[task])
    kwargs = dict(seed=seed, out_dir=out, backend=backend, performance=backend == "gpu",
                  resume=False, clean=True, algo="ppo", env_kwargs=plant_kwargs(task),
                  experiment_meta=training_id(task, method, seed), bc_warmstart=None)
    if smoke:
        kwargs.update(num_envs=16, updates=2, num_steps_per_env=8)
    if method == "bc_ppo":
        # One consumer, so fit once in this job with the actual PPO gamma.
        recipe = dict(steps=None, epochs=100, batch_size=8192, lr=1e-3, fit_critic=True)
        if smoke:
            recipe.update(epochs=1, batch_size=512)
        kwargs["bc_warmstart"] = recipe
    elif method == "residual_ppo":
        from algorithms.baselines.baselines import build_baseline
        from algorithms.residual.residual_env import ResidualVecEnv, zero_init_policy_output

        def wrap(env):
            return ResidualVecEnv(env, build_baseline(task, env), residual_rho=0.05, task=task)

        kwargs.update(env_wrapper=wrap, runner_init_hook=zero_init_policy_output)
    module.main(**kwargs)
    if not valid_training(out, task, method, seed):
        raise RuntimeError(f"missing or inconsistent training artifacts in {out}")


def _evaluate(task, method, train_seed, seed, root, backend, smoke):
    n = 8 if smoke else REPLICAS
    if train_seed is None:
        out = root / task / "baselines" / method / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        kwargs = plant_kwargs(task)
        (out / "config.json").write_text(json.dumps(dict(env_kwargs=kwargs)), encoding="utf-8")
        filename = "baseline.json" if method == "default" else f"baseline_{method}.json"
        cmd = ["-m", "scripts.baseline_eval", task, "--domain-randomize", "saved"]
        if method != "default":
            cmd += ["--baseline", method]
        expected = dict(variant=method, env_kwargs=kwargs)
    else:
        out = root / task / method / f"seed_{train_seed}"
        if not valid_training(out, task, method, train_seed):
            raise RuntimeError(f"incomplete training in {out}")
        filename = f"eval_seed_{seed}.json"
        cmd = ["-m", "scripts.eval", task, "--report-name", filename]
        if backend == "gpu":
            cmd.append("--performance")
        expected = dict(artifacts=read_json(out / "run.json")["artifacts"],
                        experiment_meta=read_json(out / "config.json")["experiment_meta"],
                        env_kwargs=read_json(out / "config.json")["env_kwargs"])

    def ready():
        return valid_report(read_json(out / filename), task, seed, n=n, expected=expected)

    if ready():
        return
    cmd.extend(["--backend", backend, "--seed", str(seed), "--num-envs", str(n), "--out", str(out)])
    subprocess.run([sys.executable, *cmd], cwd=_ROOT, check=True, stdout=subprocess.DEVNULL)
    if not ready():
        raise RuntimeError(f"invalid evaluation {out / filename}")


def _run_job(job):
    kind, *args = job
    (_train_one if kind == "train" else _evaluate)(*args)
    return f"{kind} {args[:3]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("train", "eval", "baselines", "all"), default="all")
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--eval-seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", choices=["cpu", "gpu"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    tasks = args.tasks or (["docking"] if args.smoke else TASKS)
    seeds = args.seeds or (TRAIN_SEEDS[:1] if args.smoke else TRAIN_SEEDS)
    eval_seeds = args.eval_seeds or ([DEV_SEED] if args.smoke else EVAL_SEEDS)
    if args.workers < 1 or any(len(set(v)) != len(v) for v in (tasks, seeds, eval_seeds, args.methods)):
        parser.error("use positive worker counts and unique jobs")
    if set(seeds) & (set(eval_seeds) | set(EVAL_SEEDS)) or (args.smoke and set(eval_seeds) & set(EVAL_SEEDS)):
        parser.error("do not mix training, development, and held-out evaluation seeds")
    root = args.out_root.resolve()
    if args.smoke:
        root = root / "smoke"
    common = (root, args.backend or ("cpu" if args.smoke else "gpu"), args.smoke)
    phases = {
        "train": [("train", t, m, s, *common) for t in tasks for m in args.methods for s in seeds],
        "baselines": [("baseline", t, "default", None, e, *common) for t in tasks for e in eval_seeds],
        "eval": [("eval", t, m, s, e, *common) for t in tasks for m in args.methods
                 for s in seeds for e in eval_seeds],
    }
    for stage, jobs in phases.items():
        if args.phase not in (stage, "all"):
            continue
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            for i, msg in enumerate(pool.imap_unordered(_run_job, jobs), 1):
                print(f"{i}/{len(jobs)} {msg}", flush=True)


if __name__ == "__main__":
    main()
