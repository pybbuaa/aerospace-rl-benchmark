"""Reproduce development runs, verify identities, and compare candidates with the BC snapshot."""
import argparse
import csv
import json
import shutil
from scripts.e45_report import render
from pathlib import Path

import numpy as np
import torch

from scripts import e45_check, e45_eval, e45_norm, e45_refine, e45_train
from scripts.e45_eval import N, ROOT, SEEDS, TASKS, DEV_SEED, digest
from scripts.e45_summary import FIELDS, aggregate, compare, write_csv

ROUNDS = ("slow", "fine", "pinned")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def block(rows, tier, arm, seed, scene, expected):
    subset = [x for x in rows if x["tier"] == tier and x["arm"] == arm]
    if len(subset) != N:
        raise ValueError((tier, arm, seed, scene, "incomplete cohort"))
    for i, r in enumerate(subset):
        if (r["task"] != "rendezvous" or int(r["seed"]) != seed or int(r["scene_seed"]) != scene
                or int(r["replica"]) != i or r["initial_hash"] != expected):
            raise ValueError("scenario mismatch")
    data = np.array([[float(r[k]) for k in FIELDS] for r in subset])
    if not np.isfinite(data).all():
        raise ValueError("nonfinite data")
    return data


def verify_initialization():
    for seed in SEEDS:
        def load(path):
            return torch.load(path, weights_only=True, map_location="cpu")
        ref = load(ROOT / "rendezvous" / str(seed) / "bc_ppo/stage_0.pt")
        for label in ROUNDS:
            folder = ROOT / "iterations" / label / str(seed) / "model"
            start = load(folder / "stage_0.pt")
            end = load(folder / "checkpoint.pt")
            for group in ("actor_state_dict", "critic_state_dict"):
                for k, v in ref[group].items():
                    torch.testing.assert_close(start[group][k], v, rtol=0, atol=0)
                    if label == "pinned" and k.startswith("obs_normalizer."):
                        torch.testing.assert_close(end[group][k], v, rtol=0, atol=0)


def audit():
    verify_initialization()
    aggregate()
    results = []
    folder = ROOT / "rendezvous"
    for scene in (DEV_SEED, 9417):
        dev = scene == DEV_SEED
        controls = read(folder / "eval_0.csv" if dev else ROOT / "check_0.csv")
        for seed in SEEDS:
            path = folder / str(seed) / "bc_ppo"
            rows = read(folder / f"eval_{seed}.csv" if dev else ROOT / f"check_{seed}.csv")
            if dev:
                rows.extend(read(path / "norm_swap.csv"))
            for tier in ("T0", "T1"):
                expected = next(x["initial_hash"] for x in controls if x["tier"] == tier)
                base = block(controls, tier, "default", 0, scene, expected)
                bc = block(rows, tier, "bc_only", seed, scene, expected)
                labels = ["bc_only", "bc_ppo", "fine", "pinned"]
                if dev:
                    labels += ["slow", "bc_weights_final_norm", "final_weights_bc_norm"]
                for label in labels:
                    records = rows
                    if label in ROUNDS:
                        sub = ROOT / "iterations" / label / str(seed)
                        last = json.loads((sub / "events.jsonl").read_text().splitlines()[-1])
                        if last["phase"] != "done" or last["update"] != 16:
                            raise ValueError(sub)
                        records = read(sub / f"{tier}.csv") if dev else rows
                        model = digest(sub / "model/checkpoint.pt")
                        if any(x["model"] != model for x in records if dev or x["arm"] == label):
                            raise ValueError("stale checkpoint")
                    arm = "bc_ppo" if dev and label in ROUNDS else label
                    x = block(records, tier, arm, seed, scene, expected)
                    for name, ref in [("bc_only", bc), ("default", base)]:
                        results.append(dict(scene=scene, tier=tier, seed=seed, arm=label,
                                            reference=name, **compare(x, ref)))
    write_csv("E5_iterations.csv", results)
    for scene in (DEV_SEED, 9417):
        for tier in ("T0", "T1"):
            group = [r for r in results if r["scene"] == scene and r["tier"] == tier
                     and r["reference"] == "default"]
            for label in dict.fromkeys(r["arm"] for r in group):
                print(scene, tier, label, [r["success"] for r in group if r["arm"] == label])


def cycle():
    ROOT.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(Path(__file__).with_name("e45_live.html"), ROOT / "live.html")
    for task in TASKS:
        for seed in SEEDS:
            e45_train.train(task, seed)
        for seed in (0, *SEEDS):
            e45_eval.run(task, seed)
    for seed in SEEDS:
        e45_norm.swap(seed)
    for label in ROUNDS:
        for seed in SEEDS:
            e45_refine.run(label, seed)
    for seed in (0, *SEEDS):
        e45_check.check(seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the full development matrix before audit")
    if parser.parse_args().run:
        cycle()
    audit()
    render()
