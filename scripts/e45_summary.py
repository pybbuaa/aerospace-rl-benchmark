"""Validate full E4/E5 matrix. Write seedwise and paired results, never pool as independent seeds."""
import csv
import math
from collections import defaultdict

import numpy as np

from scripts.e45_eval import CONTROLS, LEARNED, DEV_SEED, N, digest
from scripts.e45_train import METHODS, ROOT, SEEDS, TASKS, valid_training
from scripts.protocol import read_json

FIELDS = ("success", "violation", "seconds", "cost", "saturation", "smoothness",
          "terminal_error", "terminal_rate", "episode_return")


def write_csv(name, data):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def load_task(task):
    groups = defaultdict(list)
    hashes = defaultdict(set)
    for seed in (0, *SEEDS):
        arms = CONTROLS if not seed else LEARNED
        paths = {}
        for arm in arms:
            method = {"bc_only": "bc_ppo", "residual_off": "residual_ppo"}.get(arm, arm)
            folder = ROOT / task / str(seed) / method
            if seed and not valid_training(folder, task, method, seed):
                raise ValueError(folder)
            name = "stage_0.pt" if arm == "bc_only" else "checkpoint.pt"
            paths[arm] = digest(folder / name) if seed else ""
        with (ROOT / task / f"eval_{seed}.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tier, arm = row["tier"], row["arm"]
                g = groups[tier, seed, arm]
                if (row["task"] != task or int(row["seed"]) != seed or tier not in ("T0", "T1")
                        or int(row["scene_seed"]) != DEV_SEED or arm not in arms
                        or row["model"] != paths[arm] or int(row["replica"]) != len(g)):
                    raise ValueError(row)
                hashes[tier].add(row["initial_hash"])
                values = [float(row[k]) for k in FIELDS]
                if (not all(map(math.isfinite, values)) or values[0] not in (0, 1)
                        or values[1] not in (0, 1) or sum(values[:2]) > 1
                        or values[2] <= 0 or values[3] < 0):
                    raise ValueError(row)
                g.append(values)
        for tier in ("T0", "T1"):
            for arm in arms:
                if len(groups[tier, seed, arm]) != N or len(hashes[tier]) != 1:
                    raise ValueError((task, tier, seed, arm))
    return {k: np.array(v) for k, v in groups.items()}


def compare(x, ref):
    a, b = x[:, 0].astype(bool), ref[:, 0].astype(bool)
    common = a & b
    result = dict(n=len(x), success=int(a.sum()), violation=int(x[:, 1].sum()),
                  timeout=int(len(x)-a.sum()-x[:, 1].sum()), wins=int((a & ~b).sum()),
                  losses=int((b & ~a).sum()), common=int(common.sum()),
                  saturation=x[:, 4].mean(), smoothness=x[:, 5].mean(),
                  failure_cost=x[~a, 3].mean() if (~a).any() else None)
    for col, label in ((2, "seconds"), (3, "cost")):
        y, z = x[common, col], ref[common, col]
        result[label] = y.mean() if len(y) else None
        result[label+"_ref"] = z.mean() if len(y) else None
        result[label+"_p95"] = np.quantile(y, 0.95) if len(y) else None
        result[label+"_delta"] = (y-z).mean() if len(y) else None
        result[label+"_pct"] = 100*(y.mean()/z.mean()-1) if len(y) and z.mean() else None
    return result


def aggregate():
    e4, e5, budgets = [], [], []
    for task in TASKS:
        groups = load_task(task)
        for seed in SEEDS:
            for method in METHODS:
                r = read_json(ROOT / task / str(seed) / method / "run.json")
                if r["transitions"] != 65536:
                    raise ValueError("Unmatched online training budget")
                budgets.append(dict(task=task, seed=seed, method=method,
                                    online=r["transitions"], expert=(r.get("bc_warmstart") or {}).get("pairs_collected",0),
                                    train_s=r["train_wall_seconds"]))
        for (tier, seed, arm), x in groups.items():
            ref = groups[tier, 0, "default"]
            if arm == "residual_off":
                np.testing.assert_allclose(x, ref, rtol=0, atol=1e-6)
            meta = dict(task=task, tier=tier, seed=seed, arm=arm)
            e4.append(dict(**meta, **compare(x, ref)))
            for control in {"residual_ppo": ("residual_off","scaled","noise"),
                            "bc_ppo": ("bc_only","ppo_scratch")}.get(arm, ()):
                other = groups[tier, seed if control in LEARNED else 0, control]
                e5.append(dict(**meta, control=control, **compare(x, other)))
    write_csv("E4.csv", e4)
    write_csv("E5.csv", e5)
    write_csv("budgets.csv", budgets)
    print(len(e4)*N, "episodes", len(e5), "contrasts", len(budgets), "training runs")


if __name__ == "__main__":
    aggregate()
