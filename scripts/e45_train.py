"""Development only. Run one task and training seed per invocation."""
import argparse
import contextlib
from pathlib import Path
import torch
from algorithms.baselines.baselines import build_baseline
from algorithms.residual.residual_env import ResidualVecEnv, zero_init_policy_output
from algorithms.train_utils import run_training
from environments import ENV_REGISTRY
from scripts.protocol import valid_training, training_id

TASKS = ("docking", "rendezvous", "satellite")
SEEDS = (11, 22, 33)
ROOT = Path("results/e45_dev")
METHODS = ("residual_ppo", "ppo_scratch", "bc_ppo")


def train(task, seed):
    torch.set_num_threads(1)
    for method in METHODS:
        out = ROOT / task / str(seed) / method
        if valid_training(out, task, method, seed) and (out / "stage_0.pt").exists():
            continue
        extra = {}
        if method == "residual_ppo":
            def wrap(env):
                return ResidualVecEnv(env, build_baseline(task, env), task=task, residual_rho=0.05)
            extra.update(env_wrapper=wrap, runner_init_hook=zero_init_policy_output)
        if method == "bc_ppo":
            extra["bc_warmstart"] = dict(steps=None, epochs=12, batch_size=2048, lr=0.001,
                                         fit_critic=True, select=None)
        out.mkdir(exist_ok=True, parents=True)
        print("Training", task, seed, method, flush=True)
        with (out / "training.log").open("w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            run_training(task, ENV_REGISTRY[task][0], num_envs=128, updates=16, seed=seed,
                         backend="cpu", out_dir=out, env_kwargs={"domain_randomize": False},
                         num_steps_per_env=32, gamma=0.999, save_initial_checkpoint=True,
                         experiment_meta=training_id(task, method, seed), **extra)
        if not valid_training(out, task, method, seed):
            raise RuntimeError(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    train(args.task, args.seed)
