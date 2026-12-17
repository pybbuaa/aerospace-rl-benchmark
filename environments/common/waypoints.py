"""Shared event ordering for waypoint tasks."""

import torch

from .base_env import BaseEnv
from .dynamics import COMPUTE_DTYPE, inverse_rotate


def record_waypoint_events(env, active, bounds, capture_radius, target_count):
    """A failed control tick cannot earn a waypoint or complete the course."""
    collision = env.plant.ground_contact & active
    outside = bounds & active
    crash = collision | outside
    reached = active & ~crash & (env.new_distance < capture_radius)
    env.target_index += reached
    complete = reached & (env.target_index >= target_count)
    env._crash |= crash
    env._reach_count += reached
    env.terminated |= crash
    env.truncated |= complete
    env.collision |= collision
    env.out_of_bounds |= outside
    env.complete |= complete


def waypoint_stats(env, done):
    """Per-replica cumulative metrics and logger means for this finishing group."""
    counts = (torch.where(done, env.target_index, 0), done & env.collision,
              done & env.out_of_bounds, done & env.truncated & ~env.complete & ~env.terminated)
    totals = []
    for name, value in zip(("waypoints_reached", "crashes", "out_of_bounds", "timeouts"), counts):
        env.completed_metrics[name].add_(value)
        totals.append(value.sum())
    n = done.sum().clamp_min(1)
    return tuple(x / n for x in [(done & env.complete).sum(), *totals])


class WaypointEnv(BaseEnv):
    """Shared waypoint control loop. Subclasses define commands and vehicle dynamics."""

    def _target_delta(self, p):
        index = self.target_index.clamp_max(self.targets.shape[1] - 1)
        return self.targets.gather(1, index[:, None, None].expand(-1, 1, 3))[:, 0] - p

    def _potential(self):
        delta = self._target_delta(self.plant.state()[0])
        d = delta.norm(dim=-1) * (self.target_index < self.targets.shape[1])
        remaining = self.leg_suffix.gather(1, self.target_index[:, None]).squeeze(1)
        return -(d + remaining)

    def step(self, actions):
        self._validate_actions(actions)
        self._step_begin(self._residual_input(actions))
        for i in range(self.inner_steps):
            restore = i > 0 and bool((self.terminated | self.truncated).any())
            self._control_step(restore)
        term, trunc, done, timeouts = self._step_end()
        # Snapshot graph-owned outputs before reset or the next replay.
        term, trunc = term.clone(), trunc.clone()
        self.reset_buf = done.clone()
        self.extras["time_outs"] = timeouts.clone()
        self.extras["terminal_observations"] = self._terminal_obs_td
        if self.reset_buf.any():
            stats = self._episode_stats(self.reset_buf)
            self.extras["episode"] = dict(zip(self.episode_keys, (x.clone() for x in stats)))
            self.reset_idx(self.reset_buf, nonempty=True)
        else:
            self.extras.pop("episode", None)
        self._update_observation()
        return self.get_observations(), self.rew_buf, term, trunc, self.extras

    def _control_step(self, restore):
        active = ~(self.terminated | self.truncated)
        self.plant.clear_contacts()
        command = getattr(self, "_command", self.action)
        self.plant.controller(command, active)
        for _ in range(self.plant.physics_per_control):
            self.plant.physics_step(command, active, restore=restore)
        p, q, _, _ = self.plant.state()
        distance = inverse_rotate(q, self._target_delta(p)).norm(dim=-1)
        self.old_distance.copy_(torch.where(active, self.new_distance, self.old_distance))
        self.new_distance.copy_(torch.where(active, distance, self.new_distance))
        record_waypoint_events(self, active, p.norm(dim=-1) > self.bounds_radius,
                               self.capture_radius, self.targets.shape[1])

    def _step_end(self):
        # Build the full policy vector once, after advancing the target index.
        self._observe(None)
        self.truncated |= (self.count >= self.max_steps) & ~self.terminated
        self.reward.copy_(self._potential() - self._old_potential
                          + self.reach_bonus * self._reach_count
                          - self.crash_penalty * self._crash.to(COMPUTE_DTYPE))
        done = self.terminated | self.truncated
        self._account_step(done, self.complete)
        self._cache_terminal_observations()
        return self.terminated, self.truncated, done, self.truncated & ~self.complete & ~self.terminated

    def _episode_stats(self, done):
        return waypoint_stats(self, done)

    def get_observations(self):
        return self._observations_from_buf()

    def _observe(self, mask):
        """Refresh the internal observation buffer from plant state and waypoints."""
        p, q, v, w = self.plant.state()
        # euler(q) is intentionally not computed: no consumer of this env's
        # _observe reads rpy, and it cost an atan2/asin chain per inner step.
        vwb = inverse_rotate(q[:, None, :], torch.stack((v, w), dim=1))
        vb, wb = vwb[:, 0], vwb[:, 1]
        target_count = self.targets.shape[1]
        slots = self._slots_arange[None] + self.target_index[:, None]
        valid = slots < target_count
        indices = slots.clamp_max(target_count - 1)
        targets = self.targets.gather(1, indices[:, :, None].expand(-1, -1, 3))
        delta = (
            inverse_rotate(q[:, None, :].expand(-1, target_count, -1), targets - p[:, None, :])
            * valid[:, :, None]
        )
        if mask is not None:
            distance = delta[:, 0].norm(dim=-1)
            self.new_distance.copy_(torch.where(mask, distance, self.new_distance))
        attitude = torch.cat(
            (wb, q[:, 1:], q[:, :1], vb, p, self.action, self.plant.auxiliary()), -1
        )
        observation = torch.cat((attitude, delta.flatten(1), valid.to(COMPUTE_DTYPE)), -1)
        if mask is None:
            self._observation.copy_(observation)
        elif self._observation is None:
            self._observation = observation.clone()
        else:
            self._observation.copy_(torch.where(mask[:, None], observation, self._observation))
        return p, None, v, wb, vb

    def _update_observation(self):
        """Publish the policy observation through the configured sensor model."""
        if self.obs_buf is None:
            self.obs_buf = torch.zeros(
                self._observation.shape, device=self.device, dtype=torch.float32
            )
        self.obs_buf.copy_(self._observation)
        if self._sensor is not None:
            active = ~(self.terminated | self.truncated)
            self.obs_buf.copy_(self._sensor.apply(self.obs_buf, active))
