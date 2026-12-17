"""Monitored BC to PPO refinement on the development split."""
import argparse
import contextlib
import csv
import json
import math
import os
import time
import sys
import traceback

import torch

from scripts.e45_eval import evaluate
from scripts.e45_train import ROOT, SEEDS, ENV_REGISTRY, run_training, training_id

TASK = "rendezvous"
RATES = {"control": 1e-3, "slow": 1e-4, "fine": 1e-5, "pinned": 1e-5}
LIVE = ROOT / "iterations"


def publish(tmp, destination):
    # A Windows reader may temporarily hold the display file open.
    for attempt in range(5):
        try:
            os.replace(tmp, destination)
            return True
        except PermissionError:
            time.sleep(0.01 * (attempt+1))
    print("Display busy, keeping the JSONL record", file=sys.stderr)
    return False


def run(label, seed):
    torch.set_num_threads(1)
    parent = LIVE / label / str(seed)
    parent.mkdir(parents=True, exist_ok=True)
    out = parent / "model"
    status = dict(label=label, seed=seed, rate=RATES[label], update=0, scores={}, history=[])
    def emit(phase, **fields):
        status.update(phase=phase, time=time.time(), **fields)
        payload = json.dumps(status, allow_nan=False)
        with (parent / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(payload + "\n")
        tmp = parent / "progress.tmp"
        tmp.write_text("window.runs.push(" + payload + ");", encoding="utf-8")
        publish(tmp, parent / "progress.js")
        print(label, seed, phase, status["update"], fields.get("loss", ""), file=sys.stderr, flush=True)

    def instrument(runner):
        update = runner.alg.update
        def monitored(*args, **kwargs):
            result = update(*args, **kwargs)
            losses = {k:float(v) for k,v in result.items()}
            rate = runner.alg.optimizer.param_groups[0]["lr"]
            if not all(map(math.isfinite, losses.values())) or not math.isclose(rate, RATES[label]):
                raise ValueError("Invalid loss or optimizer rate")
            status["history"].append(losses)
            emit("PPO", update=len(status["history"]), loss=losses)
            return result
        runner.alg.update = monitored
        return {"monitored": True}

    try:
        emit("BC")
        with (parent / "train.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            run_training(TASK, ENV_REGISTRY[TASK][0], num_envs=128, updates=16, seed=seed,
                         backend="cpu", out_dir=out, env_kwargs={"domain_randomize":False},
                         num_steps_per_env=32, gamma=0.999, save_initial_checkpoint=True,
                         learning_rate=RATES[label], runner_init_hook=instrument,
                         freeze_obs_norm=(label == "pinned"),
                         bc_warmstart=dict(steps=None,epochs=12,batch_size=2048,lr=0.001,
                                           fit_critic=True,select=None),
                         experiment_meta=training_id(TASK,"bc_ppo",seed))
        original = ROOT / TASK / str(seed) / "bc_ppo"
        def actor(path):
            return torch.load(path, weights_only=True, map_location="cpu")["actor_state_dict"]
        ref, candidate = [actor(folder / "stage_0.pt") for folder in (original, out)]
        for key in ref:
            torch.testing.assert_close(candidate[key], ref[key], rtol=0, atol=0)
        if status["update"] != 16:
            raise ValueError("Incomplete optimization")
        for tier in ("T0","T1"):
            emit("eval-"+tier)
            rows = evaluate(TASK,"bc_ppo",seed,tier,checkpoint=out/"checkpoint.pt")
            with (parent / (tier+".csv")).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            wins = [r for r in rows if r["success"]]
            status["scores"][tier] = dict(wins=len(wins), n=len(rows),
                violations=int(sum(x["violation"] for x in rows)),
                fuel=sum(x["cost"] for x in wins)/len(wins) if wins else None)
        emit("done")
    except BaseException:
        emit("failed", error=traceback.format_exc()[-650:])
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label", choices=RATES)
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    run(args.label,args.seed)
