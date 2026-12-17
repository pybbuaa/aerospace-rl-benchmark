"""Reproducible batched step timings. Run python -m scripts.benchmark_space."""
import argparse
import json
import statistics
import time

import torch

from algorithms.performance import enable_environment
from environments import make


@torch.no_grad()
def measure(task, n, mode, repeats):
    cuda = mode != "cpu"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    start = time.perf_counter()
    env = make(task, n, "gpu" if cuda else "cpu", 1011)
    try:
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        paths = enable_environment(env, compile_step=False) if mode == "graph" else []
        actions = torch.zeros((n, env.num_actions), device=env.device)

        def run(count):
            for _ in range(count):
                env.step(actions)
            sync()

        run(12)
        cold = time.perf_counter() - start
        steps = {"satellite": 12, "transfer": 6}.get(task, 60)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            run(steps)
            times.append((time.perf_counter() - start) * 1000 / steps)
        median = statistics.median(times)
        graph = env._integrate
        counters = {k: getattr(graph, k, 0) for k in ("calls", "captures", "replays")}
        print(json.dumps(dict(
            task=task, n=n, mode=mode, paths=paths, steps=steps, ms=times,
            median_ms=median, transitions_s=round(1000 * n / median),
            episodes=int(env.completed_episodes.sum()), graph=counters,
            capture_failure=getattr(graph, "capture_failure", None),
            setup_and_warmup_s=cold, peak_bytes=torch.cuda.max_memory_allocated() if cuda else None,
        )), flush=True)
        return env.obs_buf.cpu().clone()
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 1024])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for task in ("docking", "rendezvous", "satellite", "transfer"):
        for n in args.sizes:
            measure(task, n, "cpu", args.repeats)
            if torch.cuda.is_available():
                eager = measure(task, n, "gpu", args.repeats)
                graphed = measure(task, n, "graph", args.repeats)
                torch.testing.assert_close(graphed, eager, atol=0, rtol=0)
