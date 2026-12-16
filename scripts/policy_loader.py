"""Shared deterministic checkpoint loader for evaluation and control telemetry."""
import copy
import tempfile

import torch
from rsl_rl.runners import OnPolicyRunner

from algorithms.residual.residual_env import restore_residual
from algorithms.train_utils import RslVecEnv, build_cfg


def _eval_wrapper(cfg, vehicle):
    """Wrapper recorded in config.json, or None for a plain env-action run.

    A gain-scheduling run's actor expects ``base_obs + n_gains`` and emits gain
    settings, not env actions, so evaluation MUST rebuild the same wrapper as
    training or the checkpoint cannot even be loaded.
    """
    meta = cfg.get("experiment_meta") or {}
    if meta.get("method") != "gain_scheduling":
        return None
    from experiments.gainsched.train_gainsched import make_gain_sched_wrapper

    return make_gain_sched_wrapper(
        vehicle,
        float(meta.get("gain_scale_frac", 1.0)),
        float(meta.get("smoothing", 0.0)),
    )


def load_checkpoint_policy(task, env, ckpt_path, cfg, *, accelerate=False):
    if cfg.get("task_name", task) != task:
        raise ValueError(f"checkpoint task does not match {task}")
    wrap = _eval_wrapper(cfg, task)
    if wrap is not None:
        env = wrap(env)
    env = restore_residual(env, task, cfg)
    sac = cfg.get("algo") == "flash_sac"
    train_cfg = copy.deepcopy(cfg) if sac or "actor" in cfg else build_cfg()
    distribution = train_cfg.get("actor", {}).get("distribution_cfg") or {}
    if isinstance(distribution.get("init_std"), list):
        distribution["init_std"] = torch.tensor(distribution["init_std"])
    log = tempfile.TemporaryDirectory(prefix="policy_eval_")
    try:
        runner_cls = OnPolicyRunner
        if sac:
            from algorithms.flash_sac import FlashSACRunner

            runner_cls = FlashSACRunner
        device = str(env.device)
        runner = runner_cls(RslVecEnv(env), train_cfg, log_dir=log.name, device=device)
        runner.load(str(ckpt_path), map_location=device)
        if accelerate and not sac:
            from algorithms.inference import InferencePolicy

            policy = InferencePolicy(runner.alg.actor.eval())
        else:
            policy = runner.get_inference_policy(device=device)
        return env, policy, log
    except BaseException:
        log.cleanup()
        raise
