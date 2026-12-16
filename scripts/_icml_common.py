"""Shared provenance, unified JSON schema, and control-quality evaluation helpers
for the ICML benchmark experiment suite (E1–E5).

Why this module exists
----------------------
All five ICML pipelines (E1 main 5-seed benchmark, E2 control-quality telemetry,
E3 `T1_realistic_dr` robustness recovery, E4 off-policy SAC/TD3 cross-check,
and E5 POMDP vs. MDP resource-observability ablation) must:
  1. Record identical provenance (`git_sha`, `git_dirty`, `hardware`, seeds,
     `train_wall_seconds`, `tier`, `method`, `task`) in every `run.json`.
  2. Emit the exact unified `summary.json` schema so LaTeX table generators can
     parse every deliverable with one loader.
  3. Compute deterministic control-quality metrics (`success_rate`, `return_mean`,
     `violation_rate`, `action_smoothness_l2`, `saturation_fraction`, plus
     task-specific physical costs) under the frozen held-out seed set
     `[5011, 5022, 5033, 5044, 5055]`.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from scripts.first_episode import FirstEpisodes


def resolve_env_cls(task: str):
    """Return the vectorized environment class for `task` (lazy import)."""
    if task == "quadx":
        from environments.multirotor.env import QuadXWaypointsEnv
        return QuadXWaypointsEnv
    if task == "quadx_track":
        from environments.multirotor.track_env import QuadXTrackEnv
        return QuadXTrackEnv
    if task == "fixedwing":
        from environments.fixedwing.env import FixedwingWaypointsEnv
        return FixedwingWaypointsEnv
    if task == "quadplane":
        from environments.vtol.env import QuadplaneWaypointsEnv
        return QuadplaneWaypointsEnv
    if task == "rocket":
        from environments.rocket.env import RocketLandingEnv
        return RocketLandingEnv
    if task == "missile":
        from environments.missile.env import MissileInterceptEnv
        return MissileInterceptEnv
    if task == "satellite":
        from environments.satellite.attitude_control.env import SatelliteAttitudeEnv
        return SatelliteAttitudeEnv
    if task == "transfer":
        from environments.satellite.orbit_transfer.env import LowThrustTransferEnv
        return LowThrustTransferEnv
    if task == "docking":
        from environments.satellite.rendezvous_docking.env import SpaceDockingEnv
        return SpaceDockingEnv
    if task == "rendezvous":
        from environments.satellite.rendezvous_docking.env import SpaceRendezvousEnv
        return SpaceRendezvousEnv
    raise ValueError(f"Unknown task: {task!r}")

REPO_ROOT = Path(__file__).resolve().parent.parent

# Frozen formal 5-seed protocol (never mix train and eval seeds).
from scripts.protocol import EVAL_SEEDS as FORMAL_EVAL_SEEDS
from scripts.protocol import TRAIN_SEEDS as FORMAL_TRAIN_SEEDS

ALL_10_TASKS = [
    "quadx",
    "quadx_track",
    "fixedwing",
    "quadplane",
    "rocket",
    "missile",
    "satellite",
    "transfer",
    "docking",
    "rendezvous",
]

SPACE_TASKS = ["satellite", "transfer", "docking", "rendezvous"]
ATMO_TASKS = ["quadx", "quadx_track", "fixedwing", "quadplane", "rocket", "missile"]


def git_provenance() -> tuple[str, bool]:
    """Return `(git_sha, git_dirty)` for the current repository checkout."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), text=True
        ).strip()
        return sha, bool(status)
    except Exception:
        return "unknown", True


def hardware_name() -> str:
    """Return the active GPU name (or 'CPU' if CUDA is unavailable)."""
    if torch.cuda.is_available():
        try:
            return str(torch.cuda.get_device_name(0))
        except Exception:
            return "CUDA GPU"
    return "CPU"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write formatted JSON with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def is_valid_eval_json(path: Path) -> bool:
    """Return True if `path` exists and contains a valid JSON dict with finite metrics."""
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (isinstance(data, dict) and data.get("complete") is not False
                and math.isfinite(data["success_rate"]) and 0 <= data["success_rate"] <= 1
                and data.get("episodes_finished", 1) == data.get("episodes_expected",
                                                                    data.get("episodes_finished", 1)))
    except Exception:
        return False


def build_run_provenance(
    *,
    task: str,
    method: str,
    seed: int,
    eval_seeds: list[int],
    tier: str,
    train_wall_seconds: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standardized `run.json` provenance dictionary."""
    sha, dirty = git_provenance()
    out: dict[str, Any] = {
        "git_sha": sha,
        "git_dirty": dirty,
        "hardware": hardware_name(),
        "train_wall_seconds": round(float(train_wall_seconds), 3),
        "seed": int(seed),
        "eval_seeds": [int(s) for s in eval_seeds],
        "tier": str(tier),
        "method": str(method),
        "task": str(task),
    }
    if extra:
        out.update(extra)
    return out


def aggregate_per_seed(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed evaluation dicts into the unified ICML summary block.

    Never averages across different tasks; computes `mean`, `std`, `min`, `max`
    across the provided seeds for a single `(task, method_or_condition)`.
    """
    n = len(per_seed)
    if n == 0:
        return {
            "n_seeds": 0,
            "success_rate_mean": 0.0,
            "success_rate_std": 0.0,
            "success_rate_min": 0.0,
            "success_rate_max": 0.0,
            "return_mean": 0.0,
            "return_std": 0.0,
            "violation_rate_mean": 0.0,
            "saturation_fraction_mean": 0.0,
            "saturation_fraction_95_mean": 0.0,
            "action_smoothness_l2_mean": 0.0,
            "physical_metrics": {},
            "per_seed": [],
        }

    def _arr(key: str, default: float = 0.0) -> np.ndarray:
        return np.array([float(r.get(key, default)) for r in per_seed], dtype=np.float64)

    sr = _arr("success_rate")
    ret = _arr("return_mean")
    viol = _arr("violation_rate")
    sat = _arr("saturation_fraction")
    smooth = _arr("action_smoothness_l2")

    # Aggregate any task-specific physical metrics present across seeds.
    phys_keys: set[str] = set()
    for r in per_seed:
        phys_keys.update((r.get("physical_metrics") or {}).keys())
    phys_agg: dict[str, float] = {}
    for k in sorted(phys_keys):
        vals = [
            float(r["physical_metrics"][k])
            for r in per_seed
            if k in (r.get("physical_metrics") or {})
            and math.isfinite(float(r["physical_metrics"][k]))
        ]
        if vals:
            phys_agg[k] = round(float(np.mean(vals)), 6)

    return {
        "n_seeds": n,
        "success_rate_mean": round(float(sr.mean()), 6),
        "success_rate_std": round(float(sr.std(ddof=int(sr.size > 1))), 6),
        "success_rate_min": round(float(sr.min()), 6),
        "success_rate_max": round(float(sr.max()), 6),
        "return_mean": round(float(ret.mean()), 6),
        "return_std": round(float(ret.std(ddof=int(ret.size > 1))), 6),
        "violation_rate_mean": round(float(viol.mean()), 6),
        "saturation_fraction_mean": round(float(sat.mean()), 6),
        "saturation_fraction_95_mean": round(float(_arr("saturation_fraction_95").mean()), 6),
        "action_smoothness_l2_mean": round(float(smooth.mean()), 6),
        "physical_metrics": phys_agg,
        "per_seed": per_seed,
    }


def build_summary_payload(
    *,
    results: dict[str, dict[str, Any]],
    train_seeds: list[int],
    eval_seeds: list[int],
    total_wall_seconds: float,
) -> dict[str, Any]:
    """Assemble the exact top-level `summary.json` schema required for ICML tables."""
    sha, dirty = git_provenance()
    return {
        "metadata": {
            "git_sha": sha,
            "git_dirty": dirty,
            "hardware": hardware_name(),
            "train_seeds": [int(s) for s in train_seeds],
            "eval_seeds": [int(s) for s in eval_seeds],
            "total_gpu_hours": round(float(total_wall_seconds) / 3600.0, 4),
        },
        "results": results,
    }


def _extract_physical_metrics(task: str, env: Any, state: dict[str, Any]) -> dict[str, float]:
    """Extract task-specific physical cost metrics accumulated during evaluation."""
    out: dict[str, float] = {}
    counts = state["metric_counts"]
    for key in ("fuel_used_kg", "fuel_remaining_frac", "visibility_fraction"):
        if key in counts:
            out[key] = counts[key] / env.num_envs
    if "visible_fraction" in counts:
        out["visibility_fraction"] = counts["visible_fraction"] / env.num_envs
    if task == "satellite":
        out["gimbal_rate_energy"] = float(state["rate_integral"].mean())
    elif task == "missile" and hasattr(env, "min_distance"):
        out["miss_distance_m"] = round(float(env.min_distance.mean().item()), 4)
    out["mean_episode_seconds"] = float(state["steps"].double().mean()) * env.control_dt
    return out


def evaluate_policy_telemetry(
    task: str,
    env: Any,
    act_fn: Callable[[Any], torch.Tensor],
    *,
    max_steps: int | None = None,
    reset_fn: Callable[[torch.Tensor], None] | None = None,
) -> dict[str, Any]:
    """Run deterministic first-episode evaluation and collect control-quality telemetry.

    Computes:
      - `success_rate`, `return_mean`, `violation_rate`
      - `action_smoothness_l2`: mean ||a_t - a_{t-1}||_2 over active steps
      - `saturation_fraction`: fraction of active steps with max_i |a_{t,i}| >= 0.99
      - `physical_metrics`: task-specific physical costs (fuel, miss distance, etc.)
    """
    # Auto-reset wrappers already reset their plant. Only an independent
    # controller may need the callback.
    if reset_fn is not None and reset_fn == getattr(env, "reset_idx", None):
        reset_fn = None
    cohort = FirstEpisodes(env)
    obs = env.get_observations()
    n = int(env.num_envs)
    dev = torch.device(env.device)
    cap = int(max_steps if max_steps is not None else env.max_episode_length + 16)
    steps = torch.zeros(n, dtype=torch.long, device=dev)
    violations = torch.zeros_like(cohort.seen)
    invalid = torch.zeros_like(violations)
    integral, smooth, sat99, sat95 = torch.zeros((4, n), dtype=torch.float64, device=dev)
    previous = None
    with torch.no_grad():
        for t in range(cap):
            active = ~cohort.seen
            action = act_fn(obs).to(device=dev, dtype=torch.float32)
            invalid |= active & ~action.isfinite().all(-1)
            obs, reward, term, trunc, _ = env.step(action)
            applied = getattr(env, "last_applied", None)
            if applied is None:
                applied = action.clamp(-1, 1)
            invalid |= active & (~applied.isfinite().all(-1) | ~reward.isfinite())
            peak = applied.abs().amax(-1)
            sat99 += active & (peak >= 0.99)
            sat95 += active & (peak >= 0.95)
            if previous is not None:
                smooth += torch.where(active, (applied - previous).norm(dim=-1), 0)
            previous = applied.clone()
            if task == "satellite":
                rates = applied * env.action_scale
                integral += torch.where(active, rates.square().sum(-1) * env.control_dt, 0)
            steps += active
            violations |= active & term
            cohort.update(env)
            if reset_fn is not None:
                reset_fn(term | trunc)
            if (t == 0 or (t + 1) % 32 == 0) and cohort.finished():
                break

    rep = cohort.report()
    if invalid.any():
        raise ValueError("non-finite first-episode action or reward")
    if not rep["complete"]:
        raise RuntimeError(f"incomplete first-episode cohort: {rep['episodes_finished']}/{n}")
    physical = _extract_physical_metrics(
        task, env, dict(rate_integral=integral, steps=steps, metric_counts=rep["metric_counts"])
    )
    return {
        "success_rate": rep["success_rate"],
        "return_mean": rep["mean_episode_return"],
        "violation_rate": float(violations.double().mean()),
        "action_smoothness_l2": float(smooth.sum() / (steps - 1).sum().clamp_min(1)),
        "saturation_fraction": float(sat99.sum() / steps.sum()),
        "saturation_fraction_95": float(sat95.sum() / steps.sum()),
        "episodes_finished": n,
        "physical_metrics": physical,
    }
