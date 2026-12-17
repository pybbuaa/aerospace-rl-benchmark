"""E4 costs and E5 controls, paired by initial state and hidden plant parameters."""
import argparse
import csv
import hashlib
import json

import torch

from environments import make
from scripts.e45_train import ROOT, SEEDS, TASKS, build_baseline, valid_training
from scripts.first_episode import FirstEpisodes
from scripts.policy_loader import load_checkpoint_policy
from scripts.protocol import DEV_SEED, digest

N = 256
CONTROLS = ("default", "scaled", "noise", "zero")
LEARNED = ("residual_off", "residual_ppo", "bc_only", "bc_ppo", "ppo_scratch")


def fingerprint(env, task):
    names = ("inertia", "rotor_h_dyn", "target_quat", "q", "omega", "gimbal") if task == "satellite" else (
        "mass", "f_max", "isp", "p", "v", "port_dir")
    h = hashlib.sha256()
    for x in [env.obs_buf] + [getattr(env, k) for k in names]:
        h.update(torch.as_tensor(x).contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(task, arm, seed, tier, checkpoint=None, scene_seed=DEV_SEED):
    torch.manual_seed(scene_seed)
    env = make(task, N, "cpu", scene_seed, domain_randomize=tier == "T1")
    init = fingerprint(env, task)
    ctl = log = None
    model = ""
    try:
        if arm in CONTROLS:
            ctl = build_baseline(task, env)
            noise = torch.Generator().manual_seed(scene_seed + 1000003)
        else:
            method = {"bc_only": "bc_ppo", "residual_off": "residual_ppo"}.get(arm, arm)
            folder = ROOT / task / str(seed) / method
            if not valid_training(folder, task, method, seed):
                raise ValueError(f"Incomplete training in {folder}")
            cfg = json.loads((folder / "config.json").read_text())
            path = folder / ("stage_0.pt" if arm == "bc_only" else "checkpoint.pt")
            path = checkpoint or path
            model = digest(path)
            env, actor, log = load_checkpoint_policy(task, env, path, cfg)
            if arm == "residual_off":
                env.set_authority_fraction(0)
        assert fingerprint(env, task) == init
        first = FirstEpisodes(env)
        obs = env.get_observations()
        steps, sat, variation, energy, violations, distance, speed = torch.zeros((7, N), dtype=torch.float64)
        previous = None
        for _ in range(env.max_steps):
            active = ~first.seen
            if arm == "zero":
                a = torch.zeros(N, env.num_actions)
            elif ctl is not None:
                a = ctl.actions(obs)
                if arm == "scaled":
                    a = 0.9 * a
                if arm == "noise":
                    a = a + 0.05 * torch.randn(a.shape, generator=noise)
            else:
                a = actor(obs)
            first.check_action(a)
            obs, _, term, trunc, info = env.step(a)
            u = env.last_applied if arm in ("residual_ppo", "residual_off") else a.clamp(-1, 1)
            first.check_action(u)
            done = term | trunc
            if ctl is not None and arm != "zero":
                if hasattr(ctl, "observe_applied_action"):
                    ctl.observe_applied_action(u)
                ctl.reset_idx(done)
            steps += active
            sat += active & (u.abs().amax(-1) >= 0.99)
            violations += active & term
            if previous is not None:
                variation += (u - previous).norm(dim=-1) * active
            previous = u.clone()
            if task == "satellite":
                energy += active * (u.double() * env.action_scale).square().sum(-1) * env.control_dt
            end = info["terminal_observations"]["policy"]
            pos, vel = (end[:, 4:7], end[:, 7:10]) if task == "satellite" else (end[:, :3], end[:, 3:6])
            distance += torch.where(active & done, pos.norm(dim=-1), 0)
            speed += torch.where(active & done, vel.norm(dim=-1), 0)
            first.update(env)
            if first.finished():
                break
        if not first.report()["complete"]:
            raise RuntimeError("Incomplete cohort")
        cost = energy if task == "satellite" else first.metrics["fuel_used_kg"]
        data = dict(success=first.success, violation=violations, seconds=steps * env.control_dt,
                    cost=cost, saturation=sat / steps, smoothness=variation / (steps - 1).clamp_min(1),
                    terminal_error=distance, terminal_rate=speed, episode_return=first.returns)
        if not all(torch.isfinite(v).all() for v in data.values()):
            raise ValueError("Invalid metrics")
        return [dict(task=task, tier=tier, arm=arm, seed=seed, scene_seed=scene_seed, replica=i,
                     initial_hash=init, model=model, **{k: v[i].item() for k,v in data.items()})
                for i in range(N)]
    finally:
        env.close()
        if log:
            log.cleanup()


def run(task, seed):
    torch.set_num_threads(1)
    output = ROOT / task / f"eval_{seed}.csv"
    rows = []
    for tier in ("T0", "T1"):
        for arm in CONTROLS if seed == 0 else LEARNED:
            result = evaluate(task, arm, seed, tier)
            rows.extend(result)
            print(task, tier, arm, seed, sum(x["success"] for x in result), flush=True)
    with output.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    output.with_suffix(".tmp").replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("seed", type=int, choices=(0, *SEEDS))
    args = p.parse_args()
    run(args.task, args.seed)
