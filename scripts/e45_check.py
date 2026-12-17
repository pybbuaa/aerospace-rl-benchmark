"""Independent development check of the fixed 1e-5 candidate, without tuning."""
import argparse
import csv
import torch
from scripts.e45_eval import evaluate, SEEDS, ROOT
from scripts.e45_refine import TASK, LIVE


def check(seed):
    torch.set_num_threads(1)
    rows = []
    for tier in ("T0", "T1"):
        arms = ("default",) if seed == 0 else ("bc_only", "bc_ppo", "fine", "pinned")
        for arm in arms:
            path = LIVE / arm / str(seed) / "model/checkpoint.pt" if arm in ("fine", "pinned") else None
            block = evaluate(TASK, "bc_ppo" if path else arm, seed, tier, path, scene_seed=9417)
            for row in block:
                row["arm"] = arm
            rows.extend(block)
            print(seed, tier, arm, sum(x["success"] for x in block), flush=True)
    with (ROOT / f"check_{seed}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(0, *SEEDS))
    check(p.parse_args().seed)
