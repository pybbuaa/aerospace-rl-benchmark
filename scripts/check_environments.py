"""Measure single-threaded CPU step latency and deterministic first-reset traces."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from environments import make

TASKS = ("quadx", "fixedwing", "quadplane", "quadx_track", "rocket",
         "satellite", "transfer", "docking", "rendezvous")


@torch.no_grad()
def probe(task):
    opts = {"benchmark_version": "v1"} if task == "rocket" else {}
    n = 16 if task in TASKS[:5] else 256
    torch.manual_seed(733)
    env = make(task, n, "cpu", 733, **opts)
    try:
        gen = torch.Generator().manual_seed(733)
        actions = torch.rand(10, n, env.num_actions, generator=gen) * 2 - 1
        trace = []
        for t, action in enumerate(actions):
            if t == 4:
                env.count[::2] = env.max_steps - 1
            obs, rew, term, trunc, info = env.step(action)
            done = term | trunc
            terminal = info["terminal_observations"]["policy"]
            trace.append(tuple(x.clone() for x in (obs["policy"], rew, term, trunc,
                         info["time_outs"], terminal[done], env.completed_successes,
                         env.completed_returns)))
        times = []
        for _ in range(5):
            start = time.perf_counter()
            for action in actions:
                env.step(action)
            times.append(1000 * (time.perf_counter()-start)/len(actions))
        return trace, dict(task=task, n=n, median_ms=statistics.median(times), samples=times)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = p.parse_args()
    if args.reference and args.output.resolve() == args.reference.resolve():
        p.error("use a separate output directory to preserve the reference")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for task in args.tasks:
        trace, result = probe(task)
        name = task + ".pt"
        if args.reference:
            ref = torch.load(args.reference / name, weights_only=True)
            for step, old in zip(trace, ref, strict=True):
                torch.testing.assert_close(step, old, rtol=0, atol=0)
            result["exact"] = True
        torch.save(trace, args.output / name)
        print(json.dumps(result), flush=True)
