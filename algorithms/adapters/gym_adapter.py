"""Zero-copy GPU-tensor vector adapter for external RL algorithms.

AerospaceRL environments already run `num_envs` replicas in parallel on a
single PyTorch device and return `TensorDict({"policy": (N, obs_dim)})`.
External off-policy algorithms (such as CleanRL-style SAC/TD3 in
`scripts/run_offpolicy_crosscheck.py`) expect flat `(N, obs_dim)` tensors
and a uniform `(obs, reward, terminated, truncated, info)` step API.

`GymVectorAdapter` wraps any AerospaceRL environment without copying tensors
to CPU/NumPy, keeping the entire rollout + replay-buffer pipeline on GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class BoxSpec:
    """Lightweight continuous Box space descriptor (no Gymnasium dependency)."""

    shape: tuple[int, ...]
    low: float = -1.0
    high: float = 1.0


class GymVectorAdapter:
    """Zero-copy vectorized adapter around any AerospaceRL environment.

    Parameters
    ----------
    env :
        An initialized AerospaceRL vectorized environment (e.g. `QuadXWaypointsEnv`,
        `SpaceDockingEnv`).
    as_numpy : bool, default False
        If True, convert observations/rewards/dones to NumPy arrays for CPU-based
        external libraries; set snapshot=False to borrow live tensor buffers.
    """

    def __init__(self, env: Any, *, as_numpy: bool = False, snapshot: bool = True):
        self.snapshot = snapshot
        self.env = env
        self.as_numpy = bool(as_numpy)
        self.num_envs: int = int(env.num_envs)
        self.device: torch.device = torch.device(env.device)
        self.obs_dim: int = int(env.get_observations()["policy"].shape[-1])
        self.act_dim: int = int(env.num_actions)
        self.observation_space = BoxSpec((self.obs_dim,), float("-inf"), float("inf"))
        self.action_space = BoxSpec((self.act_dim,), -1.0, 1.0)

    def _unwrap_obs(self, td: Any) -> Any:
        obs = td["policy"] if isinstance(td, dict) or hasattr(td, "keys") else td
        return self._export(obs)

    def _export(self, tensor):
        if self.as_numpy:
            return tensor.detach().to("cpu", copy=self.snapshot).numpy()
        return tensor.clone() if self.snapshot else tensor

    def reset(self) -> tuple[Any, dict[str, Any]]:
        """Reset all replicas and return `(obs, info)`."""
        self.env.reset()
        obs = self._unwrap_obs(self.env.get_observations())
        return obs, {}

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """Step all replicas with actions in `[-1, 1]` and return 5-tuple.

        Returns `(next_obs, reward, terminated, truncated, info)`.
        When a replica finishes, `info["terminal_observations"]` (if provided by
        the underlying environment) contains the pre-reset terminal observation.
        """
        if not torch.is_tensor(actions):
            actions = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        else:
            actions = actions.to(device=self.device, dtype=torch.float32)

        obs_td, rew, term, trunc, extras = self.env.step(actions)
        obs = self._unwrap_obs(obs_td)

        info: dict[str, Any] = {}
        if isinstance(extras, dict):
            if "terminal_observations" in extras:
                info["terminal_observations"] = self._unwrap_obs(
                    extras["terminal_observations"]
                )
            if "time_outs" in extras:
                info["time_outs"] = self._export(extras["time_outs"])
        return obs, self._export(rew), self._export(term), self._export(trunc), info

    def close(self) -> None:
        self.env.close()
