"""Evaluation of the classical (non-learned) baselines on the batched GPU envs.

Usage: python baseline_eval.py <task>
Tasks: quadx | quadx_track | fixedwing | quadplane | rocket | missile |
       satellite | transfer | docking | rendezvous
Defaults mirror eval.py: 1024 envs, seed 7, same env construction (if
results/<task>/config.json exists, its env_kwargs are restored),
same success accounting from the env's completed-episode counters.  Each
baseline reads only the 'policy' observation group.

Unbiased episode accounting: the loop runs until EVERY replica has completed
at least one full episode (safety-capped by --max-steps), so no in-flight
episode is dropped (fixed-wing episodes last up to 3600 steps).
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

from algorithms.baselines.baselines import BASELINE_VARIANTS, build_baseline  # noqa: E402
from environments import ENV_REGISTRY  # noqa: E402

ENVS = {name: cls for name, (cls, _) in ENV_REGISTRY.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vehicle", choices=list(ENVS))
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20000,
        help="safety cap on env steps while every replica finishes one episode",
    )
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out", type=Path, default=None, help="results directory (default results/<vehicle>)"
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="controller variant from BASELINE_VARIANTS (default: the task's registered baseline)",
    )
    parser.add_argument(
        "--domain-randomize",
        choices=["off", "on", "default", "saved"],
        default="off",
        help="domain randomization for the evaluation plant: 'off' = nominal "
        "plant (frozen benchmark contract, default), 'on'/'default' = the "
        "env's built-in per-episode randomization (matched-condition runs)",
    )
    parser.add_argument(
        "--num-cmgs",
        type=int,
        choices=(4, 6),
        default=None,
        help="satellite only: override num_cmgs for this evaluation",
    )
    parser.add_argument("--control", choices=["nominal", "zero", "scaled", "noise"],
                        default="nominal", help="non-learning controls in normalized action units")
    parser.add_argument("--scale", type=float, default=0.9)
    parser.add_argument("--noise-std", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.scale <= 1 or not 0 <= args.noise_std <= 1:
        parser.error("scale and noise-std must be in [0, 1]")
    if args.baseline is not None and args.baseline not in BASELINE_VARIANTS.get(args.vehicle, {}):
        parser.error(
            f"unknown baseline {args.baseline!r} for {args.vehicle}; "
            f"known: {sorted(BASELINE_VARIANTS.get(args.vehicle, {}))}"
        )

    out = args.out or Path(__file__).resolve().parent.parent / "results" / args.vehicle
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    # match eval.py's env construction when a training config is available
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    env_kwargs = dict(cfg.get("env_kwargs") or {})
    # Frozen benchmark contract: the published classical-baseline reference is
    # the NOMINAL plant (no per-episode parameter randomization).  Matched-
    # condition experiments (5-seed policy-vs-baseline) opt back in with
    # ``--domain-randomize on``.
    if args.domain_randomize == "off":
        env_kwargs["domain_randomize"] = False
    elif args.domain_randomize != "saved":
        env_kwargs["domain_randomize"] = True
    if args.num_cmgs is not None:
        if args.vehicle != "satellite":
            parser.error("--num-cmgs is only valid for the satellite task")
        env_kwargs["num_cmgs"] = args.num_cmgs
    env = ENVS[args.vehicle](
        num_envs=args.num_envs, backend=args.backend, seed=args.seed, **env_kwargs
    )
    controller = build_baseline(
        args.vehicle, env, args.baseline, design=getattr(env, "controller_design", None)
    )

    noise = torch.Generator(device=env.device).manual_seed(args.seed + 1000003)
    cohort = FirstEpisodes(env)
    obs = env.get_observations()
    import hashlib

    initial_digest = hashlib.sha256(obs["policy"].detach().cpu().numpy().tobytes()).hexdigest()
    start = time.perf_counter()
    steps = 0
    with torch.no_grad():
        while steps < args.max_steps:
            if args.control == "zero":
                actions = torch.zeros(args.num_envs, env.num_actions, device=env.device)
            else:
                actions = controller.actions(obs)
                if args.control == "scaled":
                    actions = actions * args.scale
                elif args.control == "noise":
                    jitter = torch.randn(actions.shape, generator=noise, device=env.device)
                    actions = (actions + args.noise_std * jitter).clamp(-1, 1)
            cohort.check_action(actions)
            obs, _, term, trunc, _ = env.step(actions)
            reset_buf = term | trunc
            if args.control != "zero" and hasattr(controller, "observe_applied_action"):
                controller.observe_applied_action(actions.clamp(-1, 1))
            controller.reset_idx(reset_buf)
            steps += 1
            cohort.update(env)
            # Completion is checked every 32 steps: the per-step stats above
            # stay device-side, and bool(seen.all()) is the only host sync.
            if steps % 32 == 0 and cohort.finished():
                break
    wall = time.perf_counter() - start

    report = {
        "task": args.vehicle,
        "initial_obs_sha256": initial_digest,
        "baseline": controller.name,
        "ablation": args.control if args.control != "nominal" else None,
        "scale": args.scale if args.control == "scaled" else None,
        "noise_std": args.noise_std if args.control == "noise" else None,
        "variant": args.baseline or "default",
        "controller_info": "classical, policy-observation-only",
        "env_steps": steps,
        "num_envs": args.num_envs,
        "env_kwargs": env_kwargs,
        "seed": args.seed,
        "eval_wall_seconds": wall,
    }
    report.update(cohort.report())
    report["benchmark"] = env.cfg.get("benchmark")
    # per-first-episode mean task metrics (touch quality etc.), from the cohort
    n = max(report["episodes_finished"], 1)
    report["task_metrics"] = {k: v / n for k, v in report["metric_counts"].items()}
    # global counters (quadx/fixedwing) cover every episode in the window
    m = max(report["episodes_completed_total"], 1)
    report["window_metrics"] = {k: v / m for k, v in report["global_metric_counts"].items()}
    if hasattr(controller, "config"):
        report["controller_config"] = controller.config()
    if hasattr(controller, "metrics"):
        metrics = {}
        for k, v in controller.metrics.items():
            try:
                metrics[k] = float(v.detach().cpu())
            except (AttributeError, TypeError):
                metrics[k] = v
        steps_m = max(metrics.get("steps", 0.0), 1.0)
        envsteps = steps_m * max(env.num_envs, 1)  # sums accumulate over the batch
        metrics["rate_sat_envstep_fraction"] = metrics.get("clamp_envsteps", 0.0) / envsteps
        metrics["gimbal_sat_fraction"] = metrics.get("sat_gimbal_envsteps", 0.0) / (
            envsteps * max(env.num_gimbals, 1)
        )
        metrics["mean_tau_err_norm"] = metrics.get("tau_err_norm_sum", 0.0) / envsteps
        metrics["mean_tau_err_rel"] = metrics.get("tau_err_rel_sum", 0.0) / envsteps
        metrics["mean_rate_request_norm"] = metrics.get("rate_request_norm_sum", 0.0) / envsteps
        metrics["mean_m_norm"] = metrics.get("m_norm_sum", 0.0) / envsteps
        metrics["mean_sigma_min_ratio"] = metrics.get("sigma_min_ratio_sum", 0.0) / envsteps
        report["controller_metrics"] = metrics
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    fname = "baseline.json" if args.baseline is None else f"baseline_{args.baseline}.json"
    if args.control != "nominal":
        fname = f"{Path(fname).stem}_{args.control}.json"
    (out / fname).write_text(json.dumps(report, indent=2, allow_nan=False))
    env.close()
    if not report["complete"]:
        raise RuntimeError("Incomplete first-episode cohort; partial report saved")


if __name__ == "__main__":
    main()
