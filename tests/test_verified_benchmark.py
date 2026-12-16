"""Physical invariants, buffer lifetimes, and paired experiment acceptance tests."""
from types import SimpleNamespace

import pytest
import torch

from algorithms.adapters import GymVectorAdapter
from algorithms.baselines.baselines import build_baseline
from algorithms.flash_sac.runner import _GPUReplayBuffer
from algorithms.gainsched.gain_sched_env import GainSchedulingVecEnv
from algorithms.residual.residual_env import ResidualVecEnv, restore_residual
from environments import ENV_REGISTRY, make
from environments.common.tiers import tier_env_kwargs
from environments.common.waypoints import record_waypoint_events
from scripts._icml_common import evaluate_policy_telemetry
from scripts.first_episode import FirstEpisodes
from scripts.protocol import EVAL_SEEDS, TRAIN_SEEDS, valid_report


def test_transfer_full_horizon_coast_and_burn():
    e = make("transfer", 3, "cpu", 731, domain_randomize=False)
    actions = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0.5, -0.5, 0.5]])
    for _ in range(e.max_steps):
        obs, r, _, _, _ = e.step(actions)
    assert r.dtype == obs["policy"].dtype == torch.float32
    assert e.completed_successes[0] == 0
    metrics = e.completed_metrics
    for key in ("perigee_raise_km", "apo_drift_km"):
        assert abs(metrics[key][0] * 1000) < 0.001
    expected = actions.double().abs().sum(-1) * (e.dt * e.max_steps * e.f_max / (e.isp * e.g0))
    torch.testing.assert_close(metrics["propellant_kg"], expected, rtol=0, atol=1e-9)


def test_cross_track_oscillator_and_constant_acceleration():
    e = make("docking", 2, "cpu", 7, domain_randomize=False)
    z, vz = e.p[:, 2].clone(), e.v[:, 2].clone()
    f = torch.zeros_like(e.p)
    f[1, 2] = 0.3
    for _ in range(100):
        e._integrate(f, torch.ones(2, dtype=torch.bool))
    phase = torch.tensor(100 * e.dt * e.n, dtype=torch.float64)
    expected = z * phase.cos() + vz * phase.sin()/e.n + f[:, 2]/e.mass*(1-phase.cos())/e.n**2
    torch.testing.assert_close(e.p[:, 2], expected, atol=1e-9, rtol=0)


def test_capture_axis_and_terminal_resources():
    e = make("docking", 2, "cpu", 17, domain_randomize=False,
             capture_half_angle_deg=15, expose_resources=True)
    e.count.fill_(e.max_steps - 1)
    e.port_dir[:] = torch.tensor([1., 0., 0.])
    e.p[:] = torch.tensor([[0.9, 0., 0.], [0., 0.9, 0.]])
    e.v.zero_()
    obs, _, term, trunc, info = e.step(torch.zeros(2, 3))
    terminal = info["terminal_observations"]["policy"]
    assert term.tolist() == [False, True] and trunc.tolist() == [True, False]
    assert e.completed_successes.tolist() == [1, 0]
    assert not info["time_outs"].any()
    assert terminal.shape == (2, 11)
    assert (terminal[:, 7] == 0).all() and (obs["policy"][:, 7] == 1).all()
    assert (terminal[:, 8] == 1).all()


def test_waypoint_priority_inactive_and_complete():
    e = SimpleNamespace(plant=SimpleNamespace(ground_contact=torch.tensor([1, 0, 0, 0]).bool()),
                        target_index=torch.full((4,), 3), new_distance=torch.zeros(4),
                        _reach_count=torch.zeros(4))
    for key in ("_crash", "collision", "out_of_bounds", "terminated", "truncated", "complete"):
        setattr(e, key, torch.zeros(4, dtype=torch.bool))
    record_waypoint_events(e, torch.tensor([1, 1, 1, 0]).bool(),
                           torch.tensor([0, 1, 0, 0]).bool(), 1, 4)
    assert e._reach_count.tolist() == [0, 0, 1, 0]
    assert e.terminated.tolist() == [True, True, False, False]
    assert e.complete.tolist() == [False, False, True, False]


@pytest.mark.parametrize("n", [4, 6])
def test_cmg_telemetry(n):
    e = make("satellite", 2, "cpu", 11, num_cmgs=n, domain_randomize=False)
    assert e.num_obs == 11 + 4*n
    e.count.fill_(e.max_steps - 1)
    action = torch.zeros(2, n)
    action[:, 0] = 1
    rep = evaluate_policy_telemetry("satellite", e, lambda obs: action, max_steps=1)
    assert rep["physical_metrics"]["mean_episode_seconds"] == 0.025
    assert rep["physical_metrics"]["gimbal_rate_energy"] == pytest.approx(0.225)


def test_gain_adapter_snapshots():
    e = make("docking", 2, "cpu", 7)
    w = GainSchedulingVecEnv(e, build_baseline("docking", e), task="docking")
    adapter = GymVectorAdapter(w, as_numpy=True)
    obs, _ = adapter.reset()
    before = obs.copy()
    assert obs.shape[1:] == w.observation_space.shape == (12,)
    assert w.action_space.shape == (w.num_actions,) == (6,)
    _, _, _, _, info = adapter.step(torch.zeros(2, 6))
    assert (before == obs).all()
    assert info["terminal_observations"].shape == obs.shape


def test_residual_reload_with_gate_and_partial_reset():
    e, other = [make("docking", 3, "cpu", 999, domain_randomize=False) for _ in range(2)]
    rho = dict(channels=[0.13, 0.1, 0.03], gate=dict(index=[0, 1, 2], near=90, soft=5))
    w = ResidualVecEnv(e, build_baseline("docking", e), task="docking",
                       residual_rho=rho, residual_squash="identity")
    w.set_authority_fraction(0.4)
    restored = restore_residual(other, "docking", dict(residual=w.checkpoint_config()))
    e.count[0] = other.count[0] = e.max_steps - 1
    for _ in range(4):
        a = torch.randn(3, 3)
        w.step(a)
        restored.step(a)
        torch.testing.assert_close(w.last_applied, restored.last_applied, atol=0, rtol=0)
        torch.testing.assert_close(w.applied_for_last_step(a), w.last_applied)


def test_replay_wrap_and_reload():
    buf, copy = [_GPUReplayBuffer(5, 1, 1, torch.device("cpu")) for _ in range(2)]
    for i in (0, 3):
        x = torch.arange(i, i+3, dtype=torch.float32)[:, None]
        buf.add_batch(x, -x, x, x + 1, x > 4)
    copy.load_state_dict(buf.state_dict())
    assert copy.ptr == 1 and copy.size == 5
    assert copy.obs.flatten().tolist() == [5, 1, 2, 3, 4]
    torch.testing.assert_close(copy.next_obs, copy.obs + 1)


def test_invalid_reports_and_actions_are_rejected():
    e = make("docking", 2, "cpu", 7, domain_randomize=False)
    first = FirstEpisodes(e)
    e.count.fill_(e.max_steps - 1)
    with pytest.raises(ValueError):
        e.step(torch.zeros(1, 3))
    e.step(torch.zeros(2, 3))
    first.update(e)
    rep = dict(first.report(), seed=7, task="docking", num_envs=2, initial_obs_sha256="a"*64)
    assert valid_report(rep, "docking", 7, n=2)
    for bad in (dict(complete=False), dict(episodes_finished=1), dict(success_rate=float("nan")),
                dict(quick=True), dict(seed=10), dict(episodes=rep["episodes"][:1])):
        assert not valid_report({**rep, **bad}, "docking", 7, n=2)
    with pytest.raises(RuntimeError):
        evaluate_policy_telemetry("docking", e, lambda obs: torch.zeros(2, 3), max_steps=1)


def test_tier_intervals_and_seed_partition():
    assert set(TRAIN_SEEDS).isdisjoint(EVAL_SEEDS)
    for task in ("quadx", "quadx_track", "fixedwing", "quadplane", "rocket",
                 "satellite", "docking", "rendezvous", "transfer"):
        cls = ENV_REGISTRY[task][0]
        t2 = tier_env_kwargs(task, "T2_ood_mismatch", cls)
        for key, (lo, hi) in cls.DEFAULT_DOMAIN_RANDOMIZE.items():
            a, b = t2["domain_randomize"][key]
            assert a < lo < hi < b
            assert b-a == pytest.approx(1.5*(hi-lo))

def test_terminal_keepout_does_not_use_reset_observation():
    from experiments.controller_priors.scripts.evaluate import _rollout

    e = make("rendezvous", 1, "cpu", 733, domain_randomize=False)
    e.p[:] = torch.tensor([0., 5.01, 0.])
    e.v[:] = torch.tensor([0., -0.02, 0.])
    e._observe(torch.tensor([True]))
    e._update_observation()
    report = _rollout("rendezvous", {}, e, method="ppo_scratch",
                      actor=lambda obs: torch.zeros(1, 3), controller=None,
                      deterministic=True, eval_seed=733, max_steps=1, dump_replicas=[0])
    row = report["rows"][0]
    assert not row["success"]
    assert row["physical"]["min_range_m"] == pytest.approx(4.99)
    assert row["physical"]["keepout_fraction"] == 1.
    assert report["trajectories"][0]["obs"][0][1] == pytest.approx(5.01)


def test_stale_training_artifacts(tmp_path):
    import json
    from scripts.protocol import training_id, valid_training, artifacts

    task, method, seed = "docking", "bc_ppo", 11
    ident = dict(task_name=task, train_seed=seed, experiment_meta=training_id(task, method, seed))
    (tmp_path / "config.json").write_text(json.dumps(ident))
    ckpt = tmp_path / "checkpoint.pt"
    ckpt.write_bytes(b"fixture")
    run = dict(**ident, complete=True, transitions=80, algo="ppo", artifacts=artifacts(tmp_path))
    (tmp_path / "run.json").write_text(json.dumps(run))
    assert valid_training(tmp_path, task, method, seed)
    ckpt.write_bytes(b"changed")
    assert not valid_training(tmp_path, task, method, seed)


def test_stm_blocks_equal_exact_transition():
    from environments.common.cwh import cwh_discrete
    e = make("rendezvous", 2, "cpu", 12, domain_randomize=False)
    c = build_baseline("rendezvous", e)
    times = torch.tensor([1., 350.], dtype=torch.float64)
    rr, rv, vr, vv = c._stm(times)
    block = torch.cat([torch.cat([rr, rv], 2), torch.cat([vr, vv], 2)], 1)
    for i, t in enumerate(times):
        exact = cwh_discrete(e.n, float(t))[0]
        torch.testing.assert_close(block[i], torch.tensor(exact), atol=1e-10, rtol=1e-11)


def test_mixed_length_telemetry_stops_at_first_reset():
    e = make("docking", 2, "cpu", 123, domain_randomize=False)
    e.count[:] = torch.tensor([e.max_steps - 1, e.max_steps - 2])
    rep = evaluate_policy_telemetry("docking", e, lambda obs: torch.ones(2, 3), max_steps=2)
    metrics = rep["physical_metrics"]
    assert metrics["mean_episode_seconds"] == 1.5
    assert metrics["fuel_used_kg"] == pytest.approx(1.5 * 3**0.5 * e.f_max / (e.g0 * e.isp))


@pytest.mark.parametrize("n,tolerance", [(4, 1e-4), (6, 1e-6)])
def test_cmg_inertial_momentum(n, tolerance):
    from scipy.spatial.transform import Rotation
    import numpy as np

    e = make("satellite", 8, "cpu", 734, num_cmgs=n, domain_randomize=False)

    def momentum():
        rot = Rotation.from_quat(e.q[:, [1, 2, 3, 0]].numpy())
        h = e.inertia * e.omega + e.rotor_h_dyn * e._rotor_axes(e.gimbal).sum(1)
        return rot.apply(h.numpy())

    initial = momentum()
    gen = torch.Generator().manual_seed(43)
    for _ in range(50):
        rates = (torch.rand((8, n), generator=gen) - 0.5) * 0.2 * e.action_scale
        e._integrate(rates, torch.ones(8, dtype=torch.bool))
    assert np.linalg.norm(momentum() - initial, axis=1).max() < tolerance
