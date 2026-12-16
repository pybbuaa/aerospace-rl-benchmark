"""Shared event ordering for waypoint tasks."""


import torch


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
