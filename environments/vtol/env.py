"""Quadplane-VTOL Waypoints — a tilting-body hybrid UAV task.

Vehicle: PyFlyt quadplane (H-layout 4-quad motors + fixedwing surfaces
+ forward pusher motor, ~2.35 kg total). The vehicle is simultaneously a
quadcopter (four propellers whose rate-PID mixing produces body torques
plus collective thrust, dominant at low airspeed where aerodynamic surfaces
produce negligible force) AND a fixed-wing aircraft (ailerons, h-tail,
v-tail, main wing + forward pusher, dominant at high airspeed where
lifting-surface forces scale as v^2). There is NO explicit mode switch or
velocity-gated blending in the plant or env — the physics itself enforces
authority: prop thrust is constant w.r.t. airspeed, surface lift/drag is
zero at v=0 and quickly grows as the vehicle accelerates. The agent
naturally discovers the transition regime (~3–12 m/s body +x velocity)
where both actuation paths are usable.

`aero="realistic"` adds the shared ISA/compressibility/Oswald/parasite-drag
stack, nonlinear servo rate limits, unsteady lift lag, sensor noise and a
one-step delay, propeller density scaling, a momentum-theory propeller
slipstream over the main wing (effective immersed-area fraction 0.05), rotor
linear drag/gyroscopic moments and ground effect.  The legacy default keeps
the published benchmark bit-for-bit.

Task: reach 4 waypoints sampled in a 40–75 m radius sphere at ≥25 m altitude,
starting from near-hover (z=15 m, |v| ~ 6 m/s, level). Capture radius 15 m,
out-of-bounds at |p|>120 m, 1200 steps = 30 s at 40 Hz agent rate.

Action space (8 dims):
  a0–a2: body-rate commands (p, q, r, rad/s) → rate PID → quad motor mixer
  a3:    quad collective thrust [0, 1] → same mixer, 4th channel
  a4–a6: fixed-wing surface commands, same aileron/h-tail+v-tail/dead
         mapping as FixedwingWaypointsEnv (a4=ail diff, a5=htail+vtail,
         a6=dead main wing; index_select / sign applied in plant)
  a7:    forward pusher throttle [0, 1] — directly maps to plant throttle[:, 4]
Observation: body angular rates, quaternion (x,y,z,w), body-frame linear
velocity, world position, last action, plant auxiliary (5 surfaces + 5
throttles = 10 dims), then 4 waypoints in body frame + 4 validity flags.

Reward: potential-based telescoping (same as quadx / fixedwing):
  Phi = -(distance to current target + remaining path legs)
  reward = Phi - Phi_prev + 15 * reach_count - 10 * crash
so orbiting nets zero, reaching telescopes +15 and a positive progress
component, and crashing forfeits all unrealized potential.

Implementation parallels FixedwingWaypointsEnv; every buffer is float64
physics / float32 obs, every tensor on one device, no per-replica gym
loop. See environments/common/plant.py Quadplane branch for motor mixer,
lifting surfaces, and throttle handling.
"""

import math
import torch
from environments.common.plant import TensorPlant
from environments.common.dynamics import COMPUTE_DTYPE
from algorithms.baselines.variants_quadplane import QuadplaneSE3PusherBaseline
from environments.common.residual import ResidualActionMixin
from environments.common.waypoints import WaypointEnv
from environments.common.domain_randomization import (
    realistic_ranges,
    apply_static_perturbation,
    apply_staged_domain_randomization,
    stage_domain_randomization,
    resolve_domain_randomize,
)

REACH_BONUS = 15.0
CRASH_PENALTY = 10.0
CAPTURE_RADIUS = 15.0
WAYPOINT_MIN_RADIUS = 40.0
WAYPOINT_MAX_RADIUS = 75.0
WAYPOINT_MIN_ALTITUDE = 25.0

NUM_TARGETS = 4
EPISODE_KEYS = (
    "success_rate",
    "waypoints_reached",
    "crash_rate",
    "out_of_bounds_rate",
    "timeout_rate",
)


class QuadplaneWaypointsEnv(WaypointEnv, ResidualActionMixin):
    """Quadplane VTOL waypoint-following RL environment.

    Task objective: reach a sequence of 4 waypoints sampled in a 40-75 m
    radius shell at >= 25 m altitude. The agent observes a flat float32
    tensor containing body angular velocity (3), quaternion xyzw (4), body-
    frame velocity (3), world position (3), the last physical action (8),
    plant auxiliary (10 surface + throttle dims), four waypoints in body
    frame (12), plus a 4-waypoint validity mask (4). Actions are 8-D: body
    rates roll/pitch/yaw [-pi, pi] rad/s, quad collective [0, 1], three
    fixed-wing surface commands (aileron diff, h-tail + v-tail, dead main
    wing, all [-1, 1]), and forward pusher throttle [0, 1], mapped affinely
    from raw [-1, 1]. The plant handles both multirotor (low-speed) and
    fixed-wing (high-speed) regimes naturally via physics authority.
    Termination on ground contact or |p| > 120 m; truncation at 1200 policy
    steps (30 s at 40 Hz) or when all waypoints are reached. Domain
    randomization covers thrust (0.85, 1.15) and mass (0.90, 1.10).
    """
    waypoint_min_radius = WAYPOINT_MIN_RADIUS
    bounds_radius = 120.0
    # Steady-state pitch rate-PID integral preload canceling the airframe's
    # inherent nose-up torque bias (3.2 mm CG offset behind the rotor
    # centroid).  Plant property applied on every reset; value validated
    # open-loop by the hybrid baseline tuner.
    RATE_PID_INTEGRAL_PRELOAD = (0.0, 0.0213, 0.0)
    # conventional controller: SE(3) attitude + forward pusher (default quadplane baseline)
    conventional_controller = QuadplaneSE3PusherBaseline
    PERTURBABLE_PARAMS = {
        "thrust": 1.0,
        "mass": 1.0,
        "aero": 1.0,
        "cl_alpha": 1.0,
        "cd0": 1.0,
        "stall": 1.0,
        "oswald": 1.0,
        "actuator": 1.0,
        "actuator_deadband": 1.0,
        "actuator_backlash": 1.0,
        "actuator_asymmetry": 1.0,
        "actuator_delay": 1.0,
        "sensor": 1.0,
        "cg": 1.0,
        "cg_y": 1.0,
        "cg_z": 1.0,
        "inertia": 1.0,
        "inertia_x": 1.0,
        "inertia_y": 1.0,
        "inertia_z": 1.0,
    }
    # Literature: hybrid VTOL UAVs combine multirotor hover propulsion with a
    # forward pusher/prop.  Uncertainty sits between multirotor (+/-20% thrust)
    # and fixed-wing (+/-15% thrust); mass variation from fuel/payload is
    # +/-10%.  We use +/-15% thrust and +/-10% mass.
    DEFAULT_DOMAIN_RANDOMIZE = {"thrust": (0.85, 1.15), "mass": (0.90, 1.10)}

    def __init__(
        self,
        num_envs=64,
        backend="cpu",
        seed=7,
        steady_wind=None,
        dryden=0.0,
        severity="moderate",
        residual=False,
        param_mismatch=None,
        domain_randomize=None,
        warmup_iterations=None,
        aero="legacy",
    ):
        """Initialize the Quadplane VTOL waypoints environment.

        Construct the Genesis-backed hybrid VTOL plant at 40 Hz agent / 120 Hz
        control, allocate task buffers (waypoints, reward, reset, domain-
        randomization counters), and optionally wire in a wind disturbance.
        Finalizes with a reset().
        """
        self.num_envs = num_envs
        self.task_cfg = {
            "vehicle": "quadplane",
            "num_envs": num_envs,
            "backend": backend,
            "implementation": "fully_tensorized",
            "task": "quadplane-waypoints-vtol",
        }
        self.clip_actions = 1.0
        self.plant = TensorPlant(
            "quadplane",
            num_envs,
            backend,
            seed,
            warmup_iterations=warmup_iterations,
            aero=aero,
        )
        self.device = self.plant.device
        self._sensor = None
        if self.plant.realistic:
            from environments.common.sensors import SensorModel

            self._sensor = SensorModel(
                num_envs,
                self.device,
                seed,
                gyro_sigma=0.005,
                attitude_sigma=0.005,
                velocity_sigma=0.1,
                position_sigma=0.2,
                bias_step=1e-4,
                dt=1.0 / 40.0,
            )
        self.agent_hz = 40
        self.inner_steps = int(self.plant.control_hz // self.agent_hz)  # 3
        self.max_steps = 1200
        self.max_episode_length = self.max_steps + 2
        self.num_actions = 8
        # Actions map to physical quantities via _scale_actions.
        # a0-a2: body-rate commands — same convention as quadx/fixedwing.
        # a3:    quad collective thrust [0, 1].
        # a4-a6: surface commands — same aileron/h-tail+v-tail/dead mapping as fixedwing.
        # a7:    forward pusher throttle [0, 1].
        self.action_low = torch.tensor(
            [
                -math.pi,
                -math.pi,
                -math.pi,
                0.0,  # a0..a3
                -1.0,
                -1.0,
                -1.0,
                0.0,
            ],  # a4..a7
            device=self.device,
            dtype=COMPUTE_DTYPE,
        )
        self.action_high = torch.tensor(
            [
                math.pi,
                math.pi,
                math.pi,
                1.0,  # a0..a3
                1.0,
                1.0,
                1.0,
                1.0,
            ],  # a4..a7
            device=self.device,
            dtype=COMPUTE_DTYPE,
        )

        # Buffers
        self.action = torch.zeros(
            (num_envs, self.num_actions), device=self.device, dtype=COMPUTE_DTYPE
        )
        self.reward = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self.count = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.terminated = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.truncated = self.terminated.clone()
        self.collision = self.terminated.clone()
        self.out_of_bounds = self.terminated.clone()
        self.complete = self.terminated.clone()
        self.fatal_collision = self.terminated.clone()
        self.targets = torch.zeros(
            (num_envs, NUM_TARGETS, 3), device=self.device, dtype=COMPUTE_DTYPE
        )
        self._slots_arange = torch.arange(NUM_TARGETS, device=self.device)
        self.target_index = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.leg_suffix = torch.zeros(
            (num_envs, NUM_TARGETS + 1), device=self.device, dtype=COMPUTE_DTYPE
        )
        self.old_distance = torch.full(
            (num_envs,), torch.inf, device=self.device, dtype=COMPUTE_DTYPE
        )
        self.new_distance = torch.full_like(self.old_distance, torch.inf)
        self._pid_integral_preload = torch.tensor(
            self.RATE_PID_INTEGRAL_PRELOAD, device=self.device, dtype=COMPUTE_DTYPE
        )
        # per-step accumulators (persistent so a step segment updates them in place)
        self._old_potential = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self._crash = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self._reach_count = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self._observation = None
        self.obs_buf = None
        self.rew_buf = torch.zeros(num_envs, device=self.device, dtype=torch.float32)
        self.reset_buf = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.returns = torch.zeros(num_envs, device=self.device, dtype=COMPUTE_DTYPE)
        self.completed_returns = torch.zeros_like(self.returns)
        self.completed_episodes = torch.zeros_like(self.episode_length_buf)
        self.completed_successes = torch.zeros_like(self.episode_length_buf)
        self.completed_metrics = {
            k: torch.zeros_like(self.returns)
            for k in ("waypoints_reached", "crashes", "out_of_bounds", "timeouts")
        }
        self._seed = seed
        self.extras = dict()
        self.cfg = dict(self.task_cfg)
        self.cfg["aero"] = aero
        self.cfg["realism_version"] = self.plant.realism_version
        self._init_wind(num_envs, seed, steady_wind, dryden, severity)
        self.controller_design = {}
        apply_static_perturbation(self, param_mismatch)
        self._dr_counter = 0
        default_dr = self.DEFAULT_DOMAIN_RANDOMIZE
        if self.plant.realistic:
            default_dr = realistic_ranges(default_dr)
        self._domain_randomize = resolve_domain_randomize(domain_randomize, default_dr)
        self.cfg["domain_randomize"] = (
            dict(self._domain_randomize) if self._domain_randomize else None
        )
        self.residual = residual
        self._init_residual()
        self.reset()

    def _init_wind(self, n, seed, steady_wind, dryden, severity):
        self._wind = None
        if steady_wind is not None or dryden > 0.0:
            from environments.common.disturbances import WindDisturbance

            self._wind = WindDisturbance(
                n,
                self.device,
                seed,
                steady_wind=steady_wind,
                dryden=dryden,
                severity=severity,
                dt=1.0 / self.agent_hz,
                airspeed=10.0 if self.plant.realistic else 15.0,
                reference_altitude=40.0 if self.plant.realistic else None,
                model="dryden" if self.plant.realistic else "first_order",
                shear_exponent=0.14 if self.plant.realistic else 0.0,
                time_varying=self.plant.realistic,
            )
            self.plant.wind = torch.zeros((n, 3), device=self.device, dtype=COMPUTE_DTYPE)
            self.cfg["wind"] = dict(
                steady_wind=list(steady_wind) if steady_wind is not None else None,
                dryden=dryden,
                severity=severity,
            )

    def _scale_actions(self, actions):
        """Affinely map [-1, 1] policy actions onto the physical action bounds."""
        raw = actions.to(COMPUTE_DTYPE)
        # Guard against non-finite policy outputs: NaN.clamp == NaN, so a
        # diverged actor can otherwise push NaN through the action pipeline
        # into the motor solver and crash Genesis.
        raw = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
        raw = raw.clamp(-self.clip_actions, self.clip_actions)
        return self.action_low + (raw + 1) * 0.5 * (self.action_high - self.action_low)

    episode_keys = EPISODE_KEYS
    capture_radius = CAPTURE_RADIUS
    reach_bonus = REACH_BONUS
    crash_penalty = CRASH_PENALTY

    def _step_begin(self, actions):
        """Map the action onto the plant and open the step's accumulators."""
        physical = self._scale_actions(actions)
        self.action.copy_(physical)
        if self._wind is not None:
            _p0, _, _v0, _ = self.plant.state()
            self.plant.wind.copy_(
                self._wind.step(altitude=_p0[:, 2], airspeed=_v0.norm(dim=-1))
            )
        self._old_potential.copy_(self._potential())
        self.count += 1
        self._crash.zero_()
        self._reach_count.zero_()

    def _apply_perturbation(self, name, scale):
        if name == "thrust":
            self.plant.perturb_thrust(scale)
        elif name == "mass":
            self.plant.perturb_mass(scale)
        elif name == "aero":
            self.plant.perturb_aero(scale)
        elif name == "actuator":
            self.plant.perturb_actuator(scale)
        elif name == "cl_alpha":
            self.plant.perturb_cl_alpha(scale)
        elif name == "cd0":
            self.plant.perturb_cd0(scale)
        elif name == "stall":
            self.plant.perturb_stall(scale)
        elif name == "oswald":
            self.plant.perturb_oswald(scale)
        elif name == "actuator_deadband":
            self.plant.perturb_actuator_deadband(scale)
        elif name == "actuator_backlash":
            self.plant.perturb_actuator_backlash(scale)
        elif name == "actuator_asymmetry":
            self.plant.perturb_actuator_asymmetry(scale)
        elif name == "actuator_delay":
            self.plant.perturb_actuator_delay(scale)
        elif name == "sensor":
            if self._sensor is None:
                raise KeyError("sensor perturbation requires the realistic preset")
            self._sensor.set_scale(scale)
        elif name == "cg":
            self.plant.perturb_cg(scale, axis=0)
        elif name == "cg_y":
            self.plant.perturb_cg(scale, axis=1)
        elif name == "cg_z":
            self.plant.perturb_cg(scale, axis=2)
        elif name == "inertia":
            self.plant.perturb_inertia(scale)
        elif name == "inertia_x":
            self.plant.perturb_inertia(scale, axis=0)
        elif name == "inertia_y":
            self.plant.perturb_inertia(scale, axis=1)
        elif name == "inertia_z":
            self.plant.perturb_inertia(scale, axis=2)
        else:
            raise KeyError(name)

    def reset_idx(self, envs_idx, nonempty=None):
        """Reset selected replicas; envs_idx is a device-resident boolean mask.

        ``nonempty`` (optional) states whether the mask selects any replica,
        sparing the reset warmup its host read when the caller already knows.
        """
        if self._domain_randomize:
            self._dr_counter += 1
            stage_domain_randomization(self, self._domain_randomize, self._seed, self._dr_counter)
        if nonempty is None:
            nonempty = bool(envs_idx.any())
        self._reset_replicas(envs_idx, nonempty)
        if getattr(self, "_dr_scales", None):
            self.extras["dr_scales"] = {
                name: value.detach() for name, value in self._dr_scales.items()
            }

    def _reset_replicas(self, mask, nonempty):
        """Device half of reset_idx (graph-capturable for a fixed ``nonempty``)."""
        if self._domain_randomize:
            apply_staged_domain_randomization(self, mask)
        p, q, v, w = self.plant.state()
        # Spawn: near-hover, z=15 m, level flight, ~6 m/s forward speed
        spawn = torch.zeros_like(p)
        spawn[:, 2] = 15.0
        rotation = torch.zeros_like(q)
        rotation[:, 0] = 1
        velocity = torch.zeros_like(v)
        velocity[:, 0] = 6.0  # moderate forward speed (transition regime)
        omega = torch.zeros_like(w)
        self.plant.set_state(
            torch.where(mask[:, None], spawn, p),
            torch.where(mask[:, None], rotation, q),
            torch.where(mask[:, None], velocity, v),
            torch.where(mask[:, None], omega, w),
        )
        self.count.masked_fill_(mask, 0)
        self.terminated.masked_fill_(mask, False)
        self.truncated.masked_fill_(mask, False)
        self.collision.masked_fill_(mask, False)
        self.out_of_bounds.masked_fill_(mask, False)
        self.complete.masked_fill_(mask, False)
        self.fatal_collision.masked_fill_(mask, False)
        self.action.masked_fill_(mask[:, None], 0)
        self.plant.zero(mask)
        # The airframe has a small inherent nose-up pitch torque bias from the
        # 3.2 mm CG offset behind the rotor centroid.  Pre-load the plant's
        # rate-PID pitch integral with the steady-state compensating value so
        # the bias is canceled from the first step for every controller
        # (traditional and RL alike).  This is a plant property, not a
        # controller decision, so it lives in the env reset, not the baseline.
        preload = self._pid_integral_preload
        self.plant.pid.integral.copy_(
            torch.where(mask[:, None], preload[None, :], self.plant.pid.integral)
        )
        # Waypoint polar sampling, same convention as fixedwing/quadx
        theta = self.plant.rng.uniform(NUM_TARGETS, mask) * 2 * math.pi
        phi = self.plant.rng.uniform(NUM_TARGETS, mask) * 2 * math.pi
        radius = WAYPOINT_MIN_RADIUS + self.plant.rng.uniform(NUM_TARGETS, mask) * (
            WAYPOINT_MAX_RADIUS - WAYPOINT_MIN_RADIUS
        )
        targets = torch.stack(
            (
                radius * torch.sin(phi) * torch.cos(theta),
                radius * torch.sin(phi) * torch.sin(theta),
                (radius * torch.cos(phi)).abs().clamp_min(WAYPOINT_MIN_ALTITUDE),
            ),
            -1,
        )
        self.targets.copy_(torch.where(mask[:, None, None], targets, self.targets))
        legs = (self.targets[:, 1:] - self.targets[:, :-1]).norm(dim=-1)
        ext = torch.cat(
            (legs, torch.zeros((self.num_envs, 2), device=self.device, dtype=COMPUTE_DTYPE)), -1
        )
        suffix = ext.flip(-1).cumsum(-1).flip(-1)
        self.leg_suffix.copy_(torch.where(mask[:, None], suffix, self.leg_suffix))
        self.target_index.masked_fill_(mask, 0)
        self.old_distance.masked_fill_(mask, torch.inf)
        self.new_distance.masked_fill_(mask, torch.inf)
        if self._wind is not None:
            self._wind.reset(mask)
            if self.plant.wind is not None:
                self.plant.wind.masked_fill_(mask[:, None], 0.0)
        self.plant.warmup(mask, nonempty=nonempty)
        self._observe(mask)
        if self._sensor is not None:
            self._sensor.reset(mask)
        self.episode_length_buf.masked_fill_(mask, 0)
        self.returns.masked_fill_(mask, 0)
        self._residual_reset(mask)

    def reset(self):
        """Reset every replica by delegating to reset_idx on an all-True mask."""
        mask = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self.reset_idx(mask)
        self.reset_buf = mask.clone()
        self._update_observation()
        return self.get_observations()

    def close(self):
        """Release the underlying Genesis plant and any other resources."""
        self.plant.close()
