"""E2: Control-Quality Telemetry & Paired Trajectory Overlays.

What this script does
---------------------
1. Iterates over trained checkpoints in `results/verified/<task>/<method>/seed_<s>/`
   (or a custom `--results-root`) and evaluates each final checkpoint
   deterministically (`deterministic=True`) on the frozen held-out seed set
   `[5011, 5022, 5033, 5044, 5055]`.
2. Records per-seed and aggregated control-quality telemetry:
     - `success_rate`, `return_mean`, `violation_rate`
     - `action_smoothness_l2`: mean ||a_t - a_{t-1}||_2 over active steps
     - `saturation_fraction`: fraction of steps with max_i |a_{t,i}| >= 0.99
     - Task-specific physical costs (`fuel_used_kg`, `miss_distance_m`,
       `visibility_fraction`, `gimbal_rate_energy`, `mean_episode_seconds`)
3. Optionally invokes `scripts/plot_diagnostics.py <task> --checkpoint <ckpt> --compare --pdf`
   for representative seeds of `rocket`, `satellite`, and `docking`, saving
   paired RL-vs-classical trajectory PDFs into `results/verified/diagnostics_compare/`.
4. Writes the unified ICML JSON artifact `results/verified/control_quality.json`.

Usage
-----
    python scripts/eval_control_quality.py --smoke-test --out /tmp/smoke_results/control_quality.json
    python scripts/eval_control_quality.py --tasks rocket satellite docking --plot-compare
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from algorithms.baselines.baselines import build_baseline
from scripts.policy_loader import load_checkpoint_policy as _load_checkpoint_policy
from environments.common.tiers import tier_env_kwargs
from scripts._icml_common import (
    ALL_10_TASKS,
    FORMAL_EVAL_SEEDS,
    FORMAL_TRAIN_SEEDS,
    aggregate_per_seed,
    build_summary_payload,
    evaluate_policy_telemetry,
    resolve_env_cls as _resolve_env_cls,
    write_json,
)

DEFAULT_METHODS = ["ppo_scratch", "bc_ppo", "residual_ppo"]
COMPARE_TASKS = ("rocket", "satellite", "docking")


def _eval_one_checkpoint(
    task: str,
    ckpt_path: Path,
    cfg: dict,
    eval_seeds: list[int],
    num_envs: int,
    backend: str,
    tier: str,
) -> dict:
    """Evaluate one checkpoint across all `eval_seeds` and average its telemetry."""
    env_cls = _resolve_env_cls(task)
    env_kw = {**cfg.get("env_kwargs", {}), **tier_env_kwargs(task, tier, env_cls)}
    per_eval = []
    for es in eval_seeds:
        torch.manual_seed(es)
        env = env_cls(num_envs=num_envs, backend=backend, seed=es, **env_kw)
        tb_dir = None
        try:
            env, policy, tb_dir = _load_checkpoint_policy(task, env, ckpt_path, cfg)
            m = evaluate_policy_telemetry(task, env, policy)
            m["eval_seed"] = int(es)
            per_eval.append(m)
        finally:
            env.close()
            if tb_dir is not None:
                tb_dir.cleanup()

    agg = aggregate_per_seed(per_eval)
    return {
        "success_rate": agg["success_rate_mean"],
        "return_mean": agg["return_mean"],
        "violation_rate": agg["violation_rate_mean"],
        "action_smoothness_l2": agg["action_smoothness_l2_mean"],
        "saturation_fraction": agg["saturation_fraction_mean"],
        "saturation_fraction_95": agg["saturation_fraction_95_mean"],
        "physical_metrics": agg["physical_metrics"],
    }


def _run_compare_pdfs(
    results_root: Path,
    out_dir: Path,
    tasks: list[str],
    methods: list[str],
    seed: int,
) -> None:
    """Generate paired RL-vs-baseline PDF overlays via `scripts/plot_diagnostics.py`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        if task not in COMPARE_TASKS:
            continue
        for method in methods:
            ckpt = results_root / task / method / f"seed_{seed}" / "checkpoint.pt"
            if not ckpt.exists():
                continue
            target_dir = out_dir / f"{task}_{method}_seed{seed}"
            cmd = [
                sys.executable,
                str(_ROOT / "scripts" / "plot_diagnostics.py"),
                task,
                "--checkpoint",
                str(ckpt),
                "--compare",
                "--pdf",
                "--out",
                str(target_dir),
            ]
            subprocess.run(cmd, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="E2: Control-quality telemetry and paired trajectory overlays."
    )
    parser.add_argument("--results-root", type=Path, default=_ROOT / "results" / "verified")
    parser.add_argument(
        "--out", type=Path, default=_ROOT / "results" / "verified" / "control_quality.json"
    )
    parser.add_argument("--tasks", nargs="*", default=ALL_10_TASKS, choices=ALL_10_TASKS)
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    parser.add_argument("--seeds", nargs="*", type=int, default=FORMAL_TRAIN_SEEDS)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=FORMAL_EVAL_SEEDS)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--tier", default="T0_nominal")
    parser.add_argument("--plot-compare", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fast end-to-end verification on docking (1 seed, 32 envs, baseline policy).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.smoke_test:
        # Verify the full telemetry & unified JSON schema path without needing pre-trained ckpts.
        task = "docking"
        env_cls = _resolve_env_cls(task)
        backend = "gpu" if torch.cuda.is_available() else "cpu"
        env = env_cls(num_envs=32, backend=backend, seed=1011, domain_randomize=False)
        try:
            ctl = build_baseline(task, env)
            m = evaluate_policy_telemetry(task, env, ctl.actions, reset_fn=ctl.reset_idx)
            m["seed"] = 11
        finally:
            env.close()
        payload = build_summary_payload(
            results={task: {"gnc_default": aggregate_per_seed([m])}},
            train_seeds=[11],
            eval_seeds=[1011],
            total_wall_seconds=time.perf_counter() - t0,
        )
        write_json(args.out, payload)
        print(f"[E2 smoke-test] OK -> {args.out}", flush=True)
        return

    results: dict[str, dict] = {}
    for task in args.tasks:
        results[task] = {}
        for method in args.methods:
            per_seed = []
            for seed in args.seeds:
                run_dir = args.results_root / task / method / f"seed_{seed}"
                ckpt = run_dir / "checkpoint.pt"
                cfg_p = run_dir / "config.json"
                if not ckpt.exists():
                    continue
                cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
                m = _eval_one_checkpoint(
                    task, ckpt, cfg, args.eval_seeds, args.num_envs, args.backend, args.tier
                )
                m["seed"] = int(seed)
                per_seed.append(m)
            if per_seed:
                results[task][method] = aggregate_per_seed(per_seed)

    if args.plot_compare and args.seeds:
        _run_compare_pdfs(
            args.results_root,
            args.results_root / "diagnostics_compare",
            args.tasks,
            args.methods,
            args.seeds[0],
        )

    payload = build_summary_payload(
        results=results,
        train_seeds=args.seeds,
        eval_seeds=args.eval_seeds,
        total_wall_seconds=time.perf_counter() - t0,
    )
    write_json(args.out, payload)
    print(f"[E2] Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
