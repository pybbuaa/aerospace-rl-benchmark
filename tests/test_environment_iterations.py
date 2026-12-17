"""Boundary conditions for the nine-task optimization pass."""
import pytest
import torch

from environments import make


@pytest.mark.parametrize("task", ["quadx", "fixedwing", "quadplane"])
def test_last_tick_capture_points_to_next_waypoint(task, monkeypatch):
    env = make(task, 2, "cpu", 733, aero="legacy", domain_randomize=False)
    try:
        # Isolate a capture on the final tick from the vehicle flight dynamics.
        env.inner_steps = 1
        plant = env.plant
        monkeypatch.setattr(plant, "controller", lambda *a: None)
        monkeypatch.setattr(plant, "physics_step", lambda *a, **kw: None)
        p = plant.state()[0]
        env.targets[:, 0] = p
        env.targets[:, 1] = p
        env.targets[:, 1, 0] += 2 * env.capture_radius
        env.target_index.zero_()
        env.count[1] = env.max_steps - 1
        obs, _, term, trunc, info = env.step(torch.zeros(2, env.num_actions))
        assert not term.any() and trunc.tolist() == [False, True]
        assert env.target_index.tolist() == [1, 0]
        current = obs["policy"][0]
        terminal = info["terminal_observations"]["policy"][1]
        for row in (current, terminal):
            assert row[-4:].tolist() == [1, 1, 1, 0]
            assert float(row[-16:-13].norm()) == pytest.approx(2 * env.capture_radius, rel=1e-5)
    finally:
        env.close()


@pytest.mark.parametrize("task", ["satellite", "transfer", "docking", "rendezvous"])
def test_space_telemetry_and_returned_masks_survive_reset(task):
    env = make(task, 3, "cpu", 733, domain_randomize=False)
    try:
        a = torch.zeros(3, env.num_actions)
        env.count[0] = env.max_steps - 1
        _, _, term, trunc, info = env.step(a)
        old = (term.clone(), trunc.clone(), info["time_outs"].clone())
        flags = (term, trunc, info["time_outs"])
        assert trunc.tolist() == [True, False, False]
        assert info["episode"]["success_rate"].item() == 0
        assert info["time_outs"][0].item() == (task != "transfer")
        env.count[1] = env.max_steps - 1
        env.step(a)
        torch.testing.assert_close(flags, old, rtol=0, atol=0)
        assert env.completed_episodes.tolist() == [1, 1, 0]
    finally:
        env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_integrator_capture_failure_falls_back_once(monkeypatch):
    from algorithms.performance import TensorGraph

    def fail(*args, **kwargs):
        raise RuntimeError("CUDA invalidated stream capture")

    state = torch.zeros(1, device="cuda")
    graph = TensorGraph(lambda x: state.add_(x), integrator=True)
    monkeypatch.setattr(torch.cuda, "graph", fail)
    with torch.no_grad():
        x = torch.ones_like(state)
        graph(x)
        graph(x)
        with pytest.warns(RuntimeWarning, match="continuing eagerly"):
            graph(x)
        graph(x)
    assert state.item() == 4 and graph.captures == 0 and graph.capture_failure
