"""Deterministic evaluation of a trained RSL-RL checkpoint on the batched GPU envs.

Usage: python eval.py quadx|quadx_track|fixedwing|rocket|missile|quadplane|
       satellite|transfer|docking|rendezvous
Defaults: 1024 envs on GPU, seed 7, frozen deterministic policy (mean action,
no exploration noise). The env configuration used at training time
(env_kwargs) is restored from results/<task>/config.json.

Unbiased episode accounting: the loop runs until EVERY replica has completed
at least one full episode (safety-capped by --max-steps), so no in-flight
episode is dropped and a zero-success run cannot be an artifact of a too-short
window (fixed-wing episodes last up to 3600 steps).
"""

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]  # repo root
sys.path.insert(0, str(_ROOT))  # exposes environments.* and algorithms.*

import torch  # noqa: E402
from scripts.first_episode import FirstEpisodes  # noqa: E402

from environments import ENV_REGISTRY  # noqa: E402
from scripts.policy_loader import load_checkpoint_policy  # noqa: E402

ENVS = {name: cls for name, (cls, _) in ENV_REGISTRY.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vehicle", choices=list(ENVS))
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="graded check: fixed small validation cohort (64 envs, same seed "
        "and same completion criterion) writing eval_quick.json; use it during "
        "training and run the full default evaluation once at the end",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20000,
        help="safety cap on env steps while every replica finishes one episode",
    )
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--performance", action="store_true",
                        help="use a frozen CUDA policy snapshot and supported environment optimizations")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="training dir holding checkpoint.pt (default results/<vehicle>)",
    )
    parser.add_argument(
        "--report-name",
        default=None,
        help="report filename written into --out (default eval.json; --quick "
        "defaults to eval_quick.json so the graded check never overwrites a "
        "full report)",
    )
    parser.add_argument("--residual-off", action="store_true",
                        help="ablation with the learned residual disabled")
    args = parser.parse_args()
    if args.num_envs is None:
        args.num_envs = 64 if args.quick else 1024
    if args.residual_off and args.report_name is None:
        args.report_name = "eval_residual_off.json"
    if args.report_name is None:
        args.report_name = "eval_quick.json" if args.quick else "eval.json"

    out = args.out or Path(__file__).resolve().parent.parent / "results" / args.vehicle
    ckpt = out / "checkpoint.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    cfg = json.loads((out / "config.json").read_text())
    torch.manual_seed(args.seed)
    _setup_t0 = time.perf_counter()
    # restore the exact env construction used at training time
    env_kwargs = dict(cfg.get("env_kwargs") or {})
    if args.performance and args.backend == "gpu":
        # Process-global backend selection must precede the first env/scene.
        from algorithms.performance import configure_backend

        configure_backend()
    env = ENVS[args.vehicle](
        num_envs=args.num_envs, backend=args.backend, seed=args.seed, **env_kwargs
    )
    performance_paths = []
    if args.performance and args.backend == "gpu":
        from algorithms.performance import enable_environment

        performance_paths += enable_environment(env, compile_step=False, compile_aerodynamics=False)
    env, policy, tb_dir = load_checkpoint_policy(
        args.vehicle, env, ckpt, cfg, accelerate=args.performance
    )
    if hasattr(policy, "backend"):
        performance_paths.append(policy.backend + "_inference")
    if args.residual_off:
        if not cfg.get("residual"):
            parser.error("--residual-off requires a residual checkpoint")
        env.set_authority_fraction(0)

    cohort = FirstEpisodes(env)
    obs = env.get_observations()
    import hashlib

    initial_digest = hashlib.sha256(obs["policy"].detach().cpu().numpy().tobytes()).hexdigest()
    setup_seconds = time.perf_counter() - _setup_t0
    start = time.perf_counter()
    steps = 0
    with torch.no_grad():
        while steps < args.max_steps:
            actions = policy(obs)
            cohort.check_action(actions)
            obs, _, _, _, _ = env.step(actions)
            steps += 1
            cohort.update(env)
            # Completion is checked every 32 steps: the per-step stats above
            # stay device-side, and bool(seen.all()) is the only host sync.
            if steps % 32 == 0 and cohort.finished():
                break
    wall = time.perf_counter() - start

    from scripts.protocol import artifacts

    report = {
        "task": args.vehicle,
        "initial_obs_sha256": initial_digest,
        "seed": args.seed,
        "artifacts": artifacts(out),
        "checkpoint": str(ckpt),
        "env_steps": steps,
        "num_envs": args.num_envs,
        "env_kwargs": env_kwargs,
        "quick": bool(args.quick),
        "ablation": "residual_off" if args.residual_off else None,
        "setup_seconds": setup_seconds,
        "eval_wall_seconds": wall,
        "performance_paths": performance_paths,
    }
    if cfg.get("experiment_meta"):
        report["experiment_meta"] = cfg["experiment_meta"]
    if hasattr(env, "stats_snapshot"):
        key = "residual_stats" if cfg.get("residual") else "gain_schedule_stats"
        report[key] = env.stats_snapshot()
    report.update(cohort.report())
    report["benchmark"] = env.cfg.get("benchmark")
    # per-first-episode mean task metrics (touch quality etc.), from the cohort
    n = max(report["episodes_finished"], 1)
    report["task_metrics"] = {k: v / n for k, v in report["metric_counts"].items()}
    # global counters (quadx/fixedwing) cover every episode in the window
    m = max(report["episodes_completed_total"], 1)
    report["window_metrics"] = {k: v / m for k, v in report["global_metric_counts"].items()}
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    (out / args.report_name).write_text(json.dumps(report, indent=2, allow_nan=False))
    tb_dir.cleanup()
    env.close()
    if not report["complete"]:
        raise RuntimeError("Incomplete first-episode cohort; partial report saved")


if __name__ == "__main__":
    main()
